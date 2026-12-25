//! The loop nest of a flash attention, a schedule of its own.
//!
//! It walks the blocks of query rows, one *sweep* each, and in a sweep the
//! blocks of keys that its rows see. A step computes the scores of its own
//! block on the array, and the context of the block before beside the softmax
//! of the scores on the vector unit. So the first step of a sweep also ends the
//! sweep before: it adds the last context, divides by the running sum and
//! stores the output. The first step stands before the loop, the end of the
//! last sweep behind it.
//!
//! Grouped queries that share a head of the key are walked as more rows of it.
use super::index::{Index, Room, Scalar, Types};
use super::kernel::{copied, cut, given, in_dram_order, SLOT};
use crate::cost::attention::{Buffer, Part};
use crate::hardware::{ceil, gcd};
use crate::plan::{ProductUnit, Units};
use crate::planner::attention::cost_of;
use crate::planner::moves::Combined;
use crate::planner::rewrites::Draft;
use crate::program::{
    Arg, Args, Arithmetic::*, Bank, Contents, Dtype, Kernel, Memory, OpId, OpKind, Pass,
    PlannedAttention, Program, Source, Value, ValueId, TABLE_ARGUMENTS,
};
use crate::refusal::Refusal;
use std::collections::HashMap;

/// The slot of the running maximum that no step writes: what a sweep starts
/// from.
const FRESH: i64 = 2;
/// The slots of the context: the running output, and the last product.
const OUTPUT: i64 = 0;
const PRODUCT: i64 = 1;
/// The products of a step, as the plan lists them.
const SCORES: usize = 0;
const CONTEXT: usize = 1;
const RESIDUAL_SCORES: usize = 2;
const RESIDUAL_CONTEXT: usize = 3;

/// The tensors the nest brings along: the tiles of a causal mask, the scale of
/// one that holds bits, and what a running maximum starts from.
const CAUSAL_MASK: &str = "causal_mask";
const MASK_SCALE: &str = "mask_scale";
const LOWEST: &str = "max_fill";
/// A cast between floats.
const CAST: &str = "aten._to_copy.default";

/// Builds the nest of an attention. Returns its ops, which stand in the
/// kernel's place.
pub fn nest(program: &mut Program, kernel: OpId) -> Result<Vec<OpId>, Refusal> {
    let op = &mut program[kernel];
    let (layer, name) = (op.layer, op.name.clone());
    let kind = std::mem::replace(&mut op.kind, OpKind::Other);
    let OpKind::AttentionKernel(kernel, planned) = kind else {
        return Err(Refusal::invalid(format!(
            "{name} is no attention with a plan"
        )));
    };
    let read = op.operands().collect();
    let result = op.results[0];
    let mut index = Index::new(program, layer);
    let mut nest = Nest::new(&kernel, &planned, &name, read)?;
    nest.build(&mut index, result).map_err(|e| e.under(&name))?;
    Ok(index.finish(&[result]))
}

/// The indices of a step: one per batch dim, then those of its block of rows
/// and of its block of keys.
type Place = Vec<Scalar>;

/// A tensor in DRAM, and what its loads do on the way.
struct Operand {
    tensor: ValueId,
    moves: Option<Combined>,
}

/// The mask of an attention.
enum Mask {
    None,
    /// By the dims in which its blocks change: the dim and the index of a step.
    Given(Vec<(usize, usize)>),
    /// It hides the keys behind a row. `causal_mask` has a tile for each
    /// distance of a block of rows from a block of keys.
    Causal,
}

struct Nest<'a> {
    planned: &'a PlannedAttention,
    /// The arguments of the attention.
    options: &'a Args,
    /// What it multiplies the scores with.
    scale: f64,
    /// The tensors in DRAM, by the name of the argument.
    operands: HashMap<String, Operand>,
    /// By buffer of the plan.
    buffers: Vec<ValueId>,
    /// How many steps there are.
    steps: i64,
    /// The output in DRAM.
    output: ValueId,
    mask: Mask,
    /// One head of the mask serves all queries of a group.
    shared_mask: bool,
}

/// A matmul on tiles, and what the vector unit does to its result.
#[derive(Clone)]
struct Product {
    /// Its place in the plan's list.
    nth: usize,
    factors: [ValueId; 2],
    /// The block scales of both.
    scales: Option<[ValueId; 2]>,
    /// The scores are scaled and masked, the context is not.
    scaled: bool,
    mask: Option<ValueId>,
}

/// The tiles of a softmax over one block of keys.
struct Softmax {
    scores: ValueId,
    probabilities: ValueId,
    /// The running maximum before and behind the block.
    before: ValueId,
    after: ValueId,
    sum: ValueId,
    /// The block scales of quantized probabilities.
    scale: Option<ValueId>,
}

/// What adds the residual of a sweep to its output.
struct Residual {
    scores: Product,
    softmax: Softmax,
    context: Product,
}

/// How a load lands the block.
#[derive(Clone, Copy, PartialEq)]
enum Lands {
    AsRead,
    /// With its last two dims swapped.
    Transposed,
    /// With this value behind the tensor's end.
    Padded(i64),
}

impl<'a> Nest<'a> {
    fn new(
        kernel: &'a Program,
        planned: &'a PlannedAttention,
        name: &str,
        read: Vec<ValueId>,
    ) -> Result<Self, Refusal> {
        let whole = Kernel {
            name: name.to_owned(),
            body: kernel.main().clone(),
            sparse_source: None,
            sparse_reader: None,
        };
        let mut draft = Draft::new(kernel, &whole)?;
        let loads = draft.loads()?;
        let given = given(&draft.program, read);
        let inputs = &draft.program.main().inputs;
        let mut operands = HashMap::new();
        let told = |program: &Program| {
            let mut ops = program.main().order.iter().copied();
            ops.find(|&op| program[op].kind == OpKind::Attention)
                .ok_or_else(|| Refusal::invalid("a kernel without attention"))
        };
        for (argument, value) in draft.program[told(&draft.program)?].args.values() {
            let load = loads.iter().find(|load| load.value == value);
            let input = load.map_or(value, |load| load.input);
            let place = inputs.iter().position(|&v| v == input);
            let tensor = place.and_then(|place| given[place]).ok_or_else(|| {
                let reason = format!("an attention that computes its {argument} is not built");
                Refusal::unbuilt(reason)
            })?;
            let moves = load.map(|load| load.moves.clone());
            let regroups = |m: &Combined| m.copy.seen_as.is_some() || m.pieces.is_some();
            let repeats = |m: &Combined| m.repeat.iter().any(|&times| times != 1);
            if moves.as_ref().is_some_and(|m| regroups(m) || repeats(m)) {
                return Err(Refusal::unbuilt(format!(
                    "a load that repeats or regroups the {argument} of an attention is not built"
                )));
            }
            let operand = Operand { tensor, moves };
            operands.insert(argument.to_owned(), operand);
        }
        let options = &kernel[told(kernel)?].args;
        let scale = match options.get("scale") {
            Arg::Float(scale) => *scale,
            Arg::Int(scale) => *scale as f64,
            _ => 1. / (planned.request.head as f64).sqrt(),
        };
        Ok(Self {
            planned,
            options,
            scale,
            operands,
            buffers: vec![],
            steps: 0,
            output: 0,
            mask: Mask::None,
            shared_mask: false,
        })
    }

    fn build(&mut self, index: &mut Index, result: ValueId) -> Result<(), Refusal> {
        self.fold(index)?;
        self.steps = self.count_steps(index);
        self.output = match self.group() {
            1 => result,
            _ => {
                let folded = index.program.values[result].clone();
                index.program.values.push(folded);
                index.program.values.len() - 1
            }
        };
        self.allocate(index, result)?;
        let second = self.first_step(index)?;
        let ended = index.repeat(1..self.steps, second, |index, carried| {
            self.step(index, carried)
        })?;
        self.end(index, &ended)?;
        if self.output != result {
            index.show(self.output, result);
        }
        Ok(())
    }
}

/// The sizes of the walk.
impl Nest<'_> {
    /// Rows of a block of the query, and of a block of keys.
    fn rows(&self) -> i64 {
        self.planned.plan.tile[0]
    }
    fn keys(&self) -> i64 {
        self.planned.plan.tile[1]
    }
    /// The rows a head of the query has.
    fn head_rows(&self) -> i64 {
        self.planned.request.query_rows
    }
    /// How many heads of the query share one of the key.
    fn group(&self) -> i64 {
        self.planned.request.rows / self.head_rows()
    }
    /// The size of a head, and what its tiles hold on chip.
    fn head(&self) -> i64 {
        self.planned.request.head
    }
    fn padded_head(&self) -> i64 {
        self.planned.plan.head
    }
    fn pads(&self) -> bool {
        self.padded_head() != self.head()
    }
    /// The block scales of a head and of its tile. A block wider than the head
    /// is one short block.
    fn head_blocks(&self) -> Option<[i64; 2]> {
        let block = self.planned.request.block?;
        Some([self.head(), self.padded_head()].map(|head| ceil(head, block)))
    }
    fn pads_scales(&self) -> bool {
        self.head_blocks().is_some_and(|[own, tile]| own != tile)
    }
    /// Steps over the batch dims and the blocks of rows, then over those of
    /// keys.
    fn grid(&self) -> &[i64] {
        &self.planned.plan.grid
    }
    fn sweeps(&self) -> &[i64] {
        &self.grid()[..self.grid().len() - 1]
    }
    fn blocks_of_keys(&self) -> i64 {
        self.grid()[self.grid().len() - 1]
    }
    fn batch(&self) -> usize {
        self.grid().len() - 2
    }
    fn is_causal(&self) -> bool {
        matches!(self.mask, Mask::Causal)
    }
    fn is_quantized(&self) -> bool {
        self.planned.request.block.is_some()
    }

    /// Where a block of rows starts in its head.
    fn row_in_head(&self, index: &mut Index, block: Scalar) -> Scalar {
        let row = index.number(Mul, block, Scalar::Int(self.rows()));
        index.number(Mod, row, Scalar::Int(self.head_rows()))
    }

    /// The last block of keys that a block of rows sees.
    fn last_seen(&self, index: &mut Index, block: Scalar) -> Scalar {
        if !self.is_causal() {
            return Scalar::Int(self.blocks_of_keys() - 1);
        }
        let row = self.row_in_head(index, block);
        let end = index.number(Add, row, Scalar::Int(self.rows()));
        let last = index.number(Sub, end, Scalar::Int(1));
        index.number(FloorDiv, last, Scalar::Int(self.keys()))
    }

    /// How many steps there are. Rows of a causal attention have none for the
    /// blocks of keys behind them.
    fn count_steps(&self, index: &mut Index) -> i64 {
        let (batch, rows) = self.sweeps().split_at(self.batch());
        let mut seen = 0;
        for block in 0..rows.iter().product() {
            if let Scalar::Int(last) = self.last_seen(index, Scalar::Int(block)) {
                seen += last + 1;
            }
        }
        batch.iter().product::<i64>() * seen
    }

    /// Whether a product is not the array's: the vector unit and the
    /// matrix-vector unit make one dot product per element. They read the second
    /// factor with its last two dims swapped, so that the elements they add up
    /// lie next to each other.
    fn by_dots(&self, nth: usize) -> bool {
        let product = self.planned.plan.products.get(nth);
        let plan = product.and_then(|answer| answer.winner.as_ref());
        plan.is_some_and(|(_, plan)| {
            plan.passes[plan.order[0]].units.product != Some(ProductUnit::Array)
        })
    }

    /// The last two dims of a tile; the others are of one element.
    fn tile(&self, part: Part) -> [i64; 2] {
        let (rows, keys, head) = (self.rows(), self.keys(), self.padded_head());
        let residual = self.planned.request.residual_rows();
        let blocks = |elements| ceil(elements, self.planned.request.block.unwrap_or(1));
        let factor = |nth, [sums, columns]: [i64; 2]| match self.by_dots(nth) {
            true => [columns, sums],
            false => [sums, columns],
        };
        match part {
            Part::Query | Part::Context | Part::ResidualQuery | Part::ResidualContext => {
                [rows, head]
            }
            Part::Key => factor(SCORES, [head, keys]),
            Part::Value => factor(CONTEXT, [keys, head]),
            Part::QueryScale => [rows, blocks(head)],
            Part::KeyScale => factor(SCORES, [blocks(head), keys]),
            Part::ValueScale => factor(CONTEXT, [blocks(keys), head]),
            Part::Mask | Part::Scores | Part::Probabilities => [rows, keys],
            Part::ProbabilityScale => [rows, blocks(keys)],
            Part::Output => [rows, self.head()],
            Part::RunningMax
            | Part::RunningSum
            | Part::RowTemporary
            | Part::Alpha
            | Part::ResidualMax => [rows, 1],
            Part::ResidualKey => factor(RESIDUAL_SCORES, [head, residual]),
            Part::ResidualValue => factor(RESIDUAL_CONTEXT, [residual, head]),
            Part::ResidualMask | Part::ResidualScores | Part::ResidualProbabilities => {
                [rows, residual]
            }
        }
    }

    /// Whether the mask may hide a key of this block from one of its rows.
    fn hides(&self, index: &mut Index, at: &Place) -> Scalar {
        if !self.is_causal() {
            return Scalar::Bool(true);
        }
        let row = self.row_in_head(index, at[self.batch()]);
        let next = index.number(Add, at[self.batch() + 1], Scalar::Int(1));
        let end = index.number(Mul, next, Scalar::Int(self.keys()));
        let last = index.number(Sub, end, Scalar::Int(1));
        index.number(Less, row, last)
    }

    /// 1 for a block of keys behind the first of its sweep, else 0.
    fn is_later(&self, index: &mut Index, block: Scalar) -> Scalar {
        let blocks = Scalar::Int(self.blocks_of_keys());
        let most = index.number(Add, block, blocks);
        let most = index.number(Sub, most, Scalar::Int(1));
        index.number(FloorDiv, most, blocks)
    }
}

/// The buffers.
impl Nest<'_> {
    fn operand(&self, name: &str) -> Result<&Operand, Refusal> {
        let operand = self.operands.get(name);
        operand.ok_or_else(|| Refusal::invalid(format!("an attention without {name}")))
    }

    /// Views grouped queries, and a mask with a tile for each, as more rows of
    /// the key's heads. A query that its loads move is addressed where it lies.
    fn fold(&mut self, index: &mut Index) -> Result<(), Refusal> {
        if self.planned.request.causal_mask.is_some() {
            self.mask = Mask::Causal;
        }
        for name in ["query", "query_scale"] {
            if self.operands.get(name).is_some_and(|o| o.moves.is_none()) {
                self.fold_rows(index, name)?;
            }
        }
        let Some(mask) = self.operands.get("attn_mask") else {
            return Ok(());
        };
        let shape = index.program.shape(mask.tensor);
        let heads = shape.iter().rev().nth(2).copied().unwrap_or(1);
        self.shared_mask = self.group() > 1 && heads == 1;
        if !self.shared_mask {
            self.fold_rows(index, "attn_mask")?;
        }
        let shape = index.program.shape(self.operand("attn_mask")?.tensor);
        let rows = shape.len() - 2;
        let ahead = self.batch() - rows;
        let batch = (0..rows).filter(|&dim| shape[dim] != 1);
        let batch = batch.map(|dim| (dim, ahead + dim));
        let own = [(rows, self.batch()), (rows + 1, self.batch() + 1)];
        let moves = batch.chain(own).filter(|&(_, at)| self.grid()[at] > 1);
        self.mask = Mask::Given(moves.collect());
        Ok(())
    }

    /// Views the heads of a tensor's group as more rows of one head.
    fn fold_rows(&mut self, index: &mut Index, name: &str) -> Result<(), Refusal> {
        let (group, batch) = (self.group(), &self.planned.request.batch);
        let Some(operand) = self.operands.get_mut(name).filter(|_| group > 1) else {
            return Ok(());
        };
        let mut shape = index.program.shape(operand.tensor).to_vec();
        let rows = shape.len() - 2;
        shape[rows] *= group;
        shape[rows - 1] = batch[batch.len() - 1];
        operand.tensor = index.view(operand.tensor, &shape)?;
        Ok(())
    }

    /// Writes the buffers, and the maximum that a sweep starts from.
    fn allocate(&mut self, index: &mut Index, result: ValueId) -> Result<(), Refusal> {
        let planned = self.planned;
        let request = &planned.request;
        let value = index.program.values[self.operand("value")?.tensor].computed_as;
        if !self.is_quantized() && value != request.scores {
            return Err(Refusal::unbuilt(format!(
                "a softmax at torch.{} over torch.{} operands",
                request.scores.name(),
                value.name()
            )));
        }
        if let Some(stored_as) = request.causal_mask {
            self.tell_causal_mask(index, stored_as);
        }
        let result = &index.program.values[result];
        let types = Types {
            computed_as: result.computed_as,
            stored_as: result.stored_as,
        };
        let shape = [&request.batch[..], &[request.rows, request.head]].concat();
        index.allocate(self.output, shape, types);
        for (id, buffer) in planned.plan.buffers.iter().enumerate() {
            if buffer.part == Part::ResidualQuery {
                self.fold_rows(index, "query_residual")?;
                if !self.shared_mask {
                    self.fold_rows(index, "residual_mask")?;
                }
            }
            let (rank, types) = self.kept_as(index, buffer.part, types)?;
            let tile = [&vec![1; rank - 2][..], &self.tile(buffer.part)].concat();
            let group = buffer.bank_group;
            let before = planned.plan.buffers[..id].iter();
            let before = before.filter(|other| other.bank_group == group);
            let room = index.allocate_tile(Room {
                tile: &tile,
                slots: has_slots(buffer.part).then_some(buffer.slots),
                types,
                bank: group.map(|group| Bank {
                    group: group as i64,
                    place: before.count() as i64,
                }),
                spare: 0,
            });
            self.buffers.push(room);
            if buffer.part == Part::RunningMax {
                let fill = lowest(request.scores);
                let lowest = constant(index, LOWEST, &tile, types, filled_with(fill));
                let into = self.slot(index, Part::RunningMax, Scalar::Int(FRESH))?;
                copy(index, lowest, into, vec![Scalar::Int(0); rank])?;
            }
        }
        Ok(())
    }

    /// Adds the tiles of a causal mask to the operands: one for each distance
    /// between the first row of a block of the query and the first key of a
    /// block. A mask of bits has the number they stand for as its scale.
    fn tell_causal_mask(&mut self, index: &mut Index, stored_as: Dtype) {
        let computed_as = self.planned.request.scores;
        let (rows, keys) = (self.rows(), self.keys());
        let more_keys = gcd(rows, keys);
        let shape = vec![self.head_rows() / more_keys, 1, rows, keys];
        let is_bits = stored_as != computed_as;
        let hides = Contents {
            fill: if is_bits { -1. } else { lowest(computed_as) },
            more_keys: Some(more_keys),
        };
        let mut told = vec![(CAUSAL_MASK, shape, stored_as, hides)];
        if is_bits {
            let scale = filled_with(-lowest(computed_as));
            told.push((MASK_SCALE, vec![], computed_as, scale));
        }
        for (name, shape, stored_as, contents) in told {
            let types = Types {
                computed_as,
                stored_as,
            };
            let operand = Operand {
                tensor: constant(index, name, &shape, types, contents),
                moves: None,
            };
            self.operands.insert(name.to_owned(), operand);
        }
    }

    /// How many dims the tile of a buffer has, and its dtypes: those of the
    /// operand it holds a block of, or is quantized as.
    fn kept_as(&self, index: &Index, part: Part, output: Types) -> Result<(usize, Types), Refusal> {
        let scores = Types {
            computed_as: self.planned.request.scores,
            stored_as: self.planned.request.scores,
        };
        let of = match part {
            Part::Query | Part::Probabilities => "query",
            Part::Key => "key",
            Part::Value => "value",
            Part::QueryScale | Part::ProbabilityScale => "query_scale",
            Part::KeyScale => "key_scale",
            Part::ValueScale => "value_scale",
            Part::Mask if self.is_causal() => CAUSAL_MASK,
            Part::Mask => "attn_mask",
            Part::ResidualQuery => "query_residual",
            Part::ResidualKey => "key_residual",
            Part::ResidualValue | Part::ResidualProbabilities => "value_residual",
            Part::ResidualMask => "residual_mask",
            Part::Output => return Ok((self.grid().len(), output)),
            _ => return Ok((self.grid().len(), scores)),
        };
        let like = &index.program.values[self.operand(of)?.tensor];
        let is_mask = matches!(part, Part::Mask | Part::ResidualMask);
        let rank = if is_mask {
            like.shape.len()
        } else {
            self.grid().len()
        };
        let types = Types {
            computed_as: like.computed_as,
            stored_as: like.stored_as,
        };
        Ok((rank, types))
    }
}

/// The copies.
impl Nest<'_> {
    /// A buffer of the plan, with its place in the list.
    fn buffer(&self, part: Part) -> Result<(usize, &Buffer), Refusal> {
        let mut buffers = self.planned.plan.buffers.iter().enumerate();
        let found = buffers.find(|(_, buffer)| buffer.part == part);
        found.ok_or_else(|| {
            let part = part.name();
            Refusal::invalid(format!("the plan of an attention has no buffer {part}"))
        })
    }

    /// One slot of a buffer; the buffer itself when it has none.
    fn slot(&self, index: &mut Index, part: Part, slot: Scalar) -> Result<ValueId, Refusal> {
        let buffer = self.buffers[self.buffer(part)?.0];
        if !has_slots(part) {
            return Ok(buffer);
        }
        run(index, buffer, SLOT, slot, 1, Some(SLOT))
    }

    /// Where a block of so many rows starts in an operand, by its dims.
    /// `along` is the dim of the grid that counts the blocks.
    fn start(&self, index: &mut Index, at: &Place, along: usize, rows: i64) -> Vec<Scalar> {
        let grid = self.grid();
        let batch = at[..self.batch()].iter().zip(grid);
        let batch = batch.map(|(&at, &steps)| if steps > 1 { at } else { Scalar::Int(0) });
        let mut start: Vec<_> = batch.collect();
        start.push(match grid[along] {
            1 => Scalar::Int(0),
            _ => index.number(Mul, at[along], Scalar::Int(rows)),
        });
        start.push(Scalar::Int(0));
        start
    }

    /// Loads the block of an operand that starts there. An operand that its
    /// loads move is addressed in the tensor they read.
    fn load(
        &self,
        index: &mut Index,
        name: &str,
        mut into: ValueId,
        mut start: Vec<Scalar>,
        lands: Lands,
    ) -> Result<(), Refusal> {
        let operand = self.operand(name)?;
        let mut from = operand.tensor;
        if operand.moves.is_some() && self.group() > 1 && name.starts_with("query") {
            start = self.in_group(index, &start);
            let shape = index.program.shape(into);
            let (rows, columns) = (shape[shape.len() - 2], shape[shape.len() - 1]);
            if rows > self.head_rows() {
                let mut heads = shape[..shape.len() - 3].to_vec();
                heads.extend([rows / self.head_rows(), self.head_rows(), columns]);
                into = index.view(into, &heads)?;
            }
        }
        let mut order: Vec<_> = (0..start.len()).collect();
        if lands == Lands::Transposed {
            order.swap(start.len() - 2, start.len() - 1);
        }
        let mut pad = match lands {
            Lands::Padded(0) => Some((vec![0; start.len()], None)),
            Lands::Padded(value) => Some((vec![0; start.len()], Some(value as f64))),
            _ => None,
        };
        if let Some(moves) = &operand.moves {
            start = in_dram_order(Some(moves.order), start);
            if let Some(own) = moves.copy.pad {
                let before = in_dram_order(Some(moves.order), own.before.to_vec());
                pad = Some((before, Some(own.fill)));
            }
            order.iter_mut().for_each(|dim| *dim = moves.order[*dim]);
            if let Some(window) = &moves.copy.window {
                let first = window.start.iter().map(|start| Scalar::Int(start.at));
                let first: Vec<_> = first.collect();
                if pad.is_none() && window.step.iter().all(|&step| step == 1) {
                    for (start, first) in start.iter_mut().zip(first) {
                        *start = index.number(Add, *start, first);
                    }
                } else {
                    from = index.window(from, &first, &window.count, &window.step, None)?;
                }
            }
        }
        let mut args = copied(index, from, into, start);
        let moved = !order.is_sorted();
        if moved || pad.is_some() {
            let order = order.iter().map(|&dim| Arg::Int(dim as i64)).collect();
            let order = if moved { Arg::List(order) } else { Arg::None };
            args.extend([("counter", Arg::None), ("permutation", order)]);
        }
        if let Some((before, fill)) = pad {
            args.push(("padding", Arg::ints(&before)));
            args.extend(fill.map(|fill| ("value", Arg::Float(fill))));
        }
        index.write("voyager.async_load.default", Args::positional(args), vec![])?;
        Ok(())
    }

    /// Where a block of rows of grouped queries starts in the tensor that has
    /// a head for each query.
    fn in_group(&self, index: &mut Index, start: &[Scalar]) -> Vec<Scalar> {
        let rows = Scalar::Int(self.head_rows());
        let batch = self.batch();
        let mut head = index.number(FloorDiv, start[batch], rows);
        if self.grid()[batch - 1] > 1 {
            let first = index.number(Mul, start[batch - 1], Scalar::Int(self.group()));
            head = index.number(Add, first, head);
        }
        let row = index.number(Mod, start[batch], rows);
        let mut own = start.to_vec();
        (own[batch - 1], own[batch]) = (head, row);
        own
    }

    /// Loads the block of query rows of a sweep.
    fn load_query(&self, index: &mut Index, slot: Scalar, at: &Place) -> Result<(), Refusal> {
        let parts = [
            (Part::Query, "query", self.pads()),
            (Part::QueryScale, "query_scale", self.pads_scales()),
        ];
        for (part, name, pads) in parts.into_iter().take(self.operands_with_scales()) {
            let into = self.slot(index, part, slot)?;
            let start = self.start(index, at, self.batch(), self.rows());
            self.load(index, name, into, start, lands(pads))?;
        }
        Ok(())
    }

    /// The tiles of an operand: its elements and, when it is quantized, the
    /// scales of its blocks.
    fn operands_with_scales(&self) -> usize {
        1 + usize::from(self.is_quantized())
    }

    /// Loads a block of keys or values, or of their scales, into a tile. `own` is
    /// the size of its padded dim with what pads it, None when it has none.
    /// Transposed, that dim lands above rows the load leaves as they are.
    fn load_factor(
        &self,
        index: &mut Index,
        name: &str,
        mut into: ValueId,
        start: Vec<Scalar>,
        transposed: bool,
        own: Option<(i64, i64)>,
    ) -> Result<(), Refusal> {
        let lands = match transposed {
            true => Lands::Transposed,
            false => own.map_or(Lands::AsRead, |(_, zero)| Lands::Padded(zero)),
        };
        if let Some((rows, _)) = own.filter(|_| transposed) {
            into = rows_of(index, into, Scalar::Int(0), rows)?;
        }
        self.load(index, name, into, start, lands)
    }

    /// The size of a head that is padded on chip, and what pads it.
    fn own_head(&self, zero: i64) -> Option<(i64, i64)> {
        self.pads().then(|| (self.head(), zero))
    }

    /// Loads the block of keys of a step, and that of a mask that changes with
    /// it.
    fn load_key(&self, index: &mut Index, slot: Scalar, at: &Place) -> Result<(), Refusal> {
        let into = self.slot(index, Part::Key, slot)?;
        let start = self.start(index, at, self.batch() + 1, self.keys());
        let transposed = !self.by_dots(SCORES);
        let own = self.own_head(self.planned.request.key_zero);
        self.load_factor(index, "key", into, start, transposed, own)?;
        if self.is_quantized() {
            let into = self.slot(index, Part::KeyScale, slot)?;
            let start = self.start(index, at, self.batch() + 1, self.keys());
            let blocks = self.head_blocks().filter(|_| self.pads_scales());
            let own = blocks.map(|[own, _]| (own, 0));
            self.load_factor(index, "key_scale", into, start, transposed, own)?;
        }
        match self.loads_mask_once() {
            true => Ok(()),
            false => self.load_mask(index, slot, at),
        }
    }

    /// Loads the block of values of a step.
    fn load_value(&self, index: &mut Index, slot: Scalar, at: &Place) -> Result<(), Refusal> {
        let into = self.slot(index, Part::Value, slot)?;
        let start = self.start(index, at, self.batch() + 1, self.keys());
        let transposed = self.by_dots(CONTEXT);
        self.load_factor(index, "value", into, start, transposed, self.own_head(0))?;
        if self.is_quantized() {
            let blocks = self.keys() / self.planned.request.block.unwrap_or(1);
            let into = self.slot(index, Part::ValueScale, slot)?;
            let start = self.start(index, at, self.batch() + 1, blocks);
            self.load_factor(
                index,
                "value_scale",
                into,
                start,
                transposed,
                self.own_head(0),
            )?;
        }
        Ok(())
    }

    /// One block of the mask serves every step.
    fn loads_mask_once(&self) -> bool {
        matches!(self.buffer(Part::Mask), Ok((_, buffer)) if buffer.slots == 1)
    }

    /// Loads the block of the mask, if there is one, of a step.
    fn load_mask(&self, index: &mut Index, slot: Scalar, at: &Place) -> Result<(), Refusal> {
        match &self.mask {
            Mask::None => Ok(()),
            Mask::Given(moves) => {
                self.load_mask_block(index, "attn_mask", moves, Part::Mask, slot, at)
            }
            Mask::Causal => {
                let row = self.row_in_head(index, at[self.batch()]);
                let end = index.number(Add, row, Scalar::Int(self.rows()));
                let key = index.number(Mul, at[self.batch() + 1], Scalar::Int(self.keys()));
                let ahead = index.number(Sub, end, key);
                let distance = Scalar::Int(gcd(self.rows(), self.keys()));
                let tile = index.number(FloorDiv, ahead, distance);
                let tile = index.number(Sub, tile, Scalar::Int(1));
                let into = self.slot(index, Part::Mask, slot)?;
                let table = self.operand(CAUSAL_MASK)?.tensor;
                let mut start = vec![Scalar::Int(0); index.program.shape(table).len()];
                start[0] = tile;
                copy(index, table, into, start)
            }
        }
    }

    /// Loads a block of a mask in DRAM. The heads of a group read one head of a
    /// shared mask, so a tile of several heads gets its rows several times.
    fn load_mask_block(
        &self,
        index: &mut Index,
        name: &str,
        moves: &[(usize, usize)],
        part: Part,
        slot: Scalar,
        at: &Place,
    ) -> Result<(), Refusal> {
        let mask = self.operand(name)?.tensor;
        let whole = (!self.shared_mask).then(|| self.slot(index, part, slot));
        let whole = whole.transpose()?;
        let buffer = self.buffers[self.buffer(part)?.0];
        let mut counts = index.program.shape(buffer).to_vec();
        let shape = counts[SLOT + 1..].to_vec();
        let rows = shape.len() - 2;
        let held = match self.shared_mask {
            true => self.rows().min(self.head_rows()),
            false => self.rows(),
        };
        let mut start = vec![Scalar::Int(0); shape.len()];
        for &(dim, along) in moves {
            let mut block = at[along];
            if dim == rows && self.shared_mask {
                block = match self.head_rows() / self.rows() {
                    0 | 1 => Scalar::Int(0),
                    blocks => index.number(Mod, block, Scalar::Int(blocks)),
                };
            }
            let length = match dim.checked_sub(rows) {
                None => 1,
                Some(0) => held,
                Some(_) => shape[dim],
            };
            start[dim] = index.number(Mul, block, Scalar::Int(length));
        }
        if let Some(into) = whole {
            return copy(index, mask, into, start);
        }
        (counts[SLOT], counts[SLOT + 1 + rows]) = (1, held);
        let steps = vec![1; counts.len()];
        for first in (0..self.rows()).step_by(held as usize) {
            let mut starts = vec![Scalar::Int(0); counts.len()];
            starts[SLOT] = slot;
            starts[SLOT + 1 + rows] = Scalar::Int(first);
            let into = index.window(buffer, &starts, &counts, &steps, Some(SLOT))?;
            copy(index, mask, into, start.clone())?;
        }
        Ok(())
    }

    /// Loads the residual of a sweep: its keys and values whole.
    fn load_residual(&self, index: &mut Index, slot: Scalar, at: &Place) -> Result<(), Refusal> {
        let into = self.slot(index, Part::ResidualQuery, slot)?;
        let start = self.start(index, at, self.batch(), self.rows());
        self.load(index, "query_residual", into, start, lands(self.pads()))?;
        let mut whole = self.start(index, at, self.batch(), 1);
        whole[self.batch()] = Scalar::Int(0);
        let into = self.slot(index, Part::ResidualKey, slot)?;
        let transposed = !self.by_dots(RESIDUAL_SCORES);
        self.load_factor(
            index,
            "key_residual",
            into,
            whole.clone(),
            transposed,
            self.own_head(0),
        )?;
        let into = self.slot(index, Part::ResidualValue, slot)?;
        let transposed = self.by_dots(RESIDUAL_CONTEXT);
        self.load_factor(
            index,
            "value_residual",
            into,
            whole,
            transposed,
            self.own_head(0),
        )?;
        let Mask::Given(moves) = &self.mask else {
            return Err(Refusal::unbuilt(
                "a residual without a mask of its own is not built",
            ));
        };
        let along_keys = self.batch() + 1;
        let moves = moves.iter().copied().filter(|&(_, at)| at != along_keys);
        let moves: Vec<_> = moves.collect();
        self.load_mask_block(index, "residual_mask", &moves, Part::ResidualMask, slot, at)
    }

    /// Clears the rows of the key's tiles behind a padded head. The codes there
    /// stand for zero, so what the query's padding holds does not count.
    fn clear_padding(&self, index: &mut Index) -> Result<(), Refusal> {
        let has_residual = self.operands.contains_key("key_residual");
        let transposed = |nth| !self.by_dots(nth);
        let padded = [
            (Part::Key, "key_pad_rows", self.pads() && transposed(SCORES)),
            (
                Part::KeyScale,
                "key_scale_pad_rows",
                self.pads_scales() && transposed(SCORES),
            ),
            (
                Part::ResidualKey,
                "residual_key_pad_rows",
                has_residual && self.pads() && transposed(RESIDUAL_SCORES),
            ),
        ];
        for (part, name, _) in padded.into_iter().filter(|(.., pads)| *pads) {
            let mut zeros = None;
            for slot in 0..2 {
                let into = self.slot(index, part, Scalar::Int(slot))?;
                let tile = &index.program.values[into];
                let shape = tile.shape.clone();
                let types = Types {
                    computed_as: tile.computed_as,
                    stored_as: tile.stored_as,
                };
                let zero = match part {
                    Part::Key => self.planned.request.key_zero,
                    _ => 0,
                };
                let filled = filled_with(zero as f64);
                let zeros =
                    *zeros.get_or_insert_with(|| constant(index, name, &shape, types, filled));
                copy(index, zeros, into, vec![Scalar::Int(0); shape.len()])?;
            }
        }
        Ok(())
    }

    /// Stores the output of the sweep at these indices.
    fn store(&self, index: &mut Index, at: &Place) -> Result<(), Refusal> {
        let tile = self.slot(index, Part::Output, Scalar::Int(0))?;
        let start = self.start(index, at, self.batch(), self.rows());
        let args = copied(index, tile, self.output, start);
        index.write(
            "voyager.async_store.default",
            Args::positional(args),
            vec![],
        )?;
        Ok(())
    }
}

/// The passes.
impl Nest<'_> {
    /// Adds an op to a dispatch that is being written. Returns its result, which
    /// is computed as the widest of its operands.
    fn add(
        &self,
        index: &mut Index,
        ops: &mut Vec<OpId>,
        target: &str,
        args: Args,
    ) -> Result<ValueId, Refusal> {
        let kind = index.program.read_kind(target, &args)?;
        let operands = args
            .values()
            .filter(|(name, _)| !TABLE_ARGUMENTS.contains(name));
        let dtypes = operands.map(|(_, v)| index.program.values[v].computed_as);
        let dtype = dtypes.max_by_key(|dtype| dtype.bits).unwrap_or_default();
        let made = Value {
            name: String::new(),
            shape: result_shape(index.program, &kind, &args),
            computed_as: dtype,
            stored_as: dtype,
            source: Source::Input,
            memory: Memory::Unplaced,
        };
        let op = index.add(kind, target, args, vec![made]);
        ops.push(op);
        Ok(index.program[op].results[0])
    }

    /// An op on two operands, added to a dispatch.
    fn combine(
        &self,
        index: &mut Index,
        ops: &mut Vec<OpId>,
        how: &str,
        [left, right]: [ValueId; 2],
    ) -> Result<ValueId, Refusal> {
        let args = [("self", Arg::Value(left)), ("other", Arg::Value(right))];
        let mut args = Args::positional(args);
        if ["add", "sub"].contains(&how) {
            args = args.or_default("alpha", Arg::Int(1));
        }
        self.add(index, ops, &format!("aten.{how}.Tensor"), args)
    }

    /// Writes ops as one dispatch, which gives the results of the last one.
    /// `product` is the one of a step that is among them.
    fn dispatch(
        &self,
        index: &mut Index,
        ops: Vec<OpId>,
        product: Option<&Product>,
    ) -> Result<Vec<ValueId>, Refusal> {
        for &op in &ops {
            // The dispatch tells it.
            index.program[op].layer = None;
        }
        let program = &*index.program;
        let last = ops.last().map_or(&[][..], |&op| &program[op].results);
        let given = last.iter().map(|&v| Arg::Value(v)).collect();
        let made = last.iter().map(|&v| program.values[v].clone()).collect();
        let mut pass = match product {
            Some(product) => {
                self.product_pass(product.nth, ops.len() > 1, product.scales.is_some())?
            }
            None => self.vector_pass(program, &ops)?,
        };
        pass.name = match ops[..] {
            [op] => program[op].name.clone(),
            _ => "fused".to_owned(),
        };
        pass.body = index.add_body(ops, vec![], given);
        let kind = OpKind::Pass(Box::new(pass));
        let dispatch = index.add(kind, "pass", Args::default(), made);
        index.put(dispatch);
        Ok(index.program[dispatch].results.clone())
    }

    /// How a product runs, as its own plan has it. `finished` tells that the
    /// vector unit works on its result.
    fn product_pass(&self, nth: usize, finished: bool, of_blocks: bool) -> Result<Pass, Refusal> {
        let answer = &self.planned.plan.products[nth];
        let plan = answer.winner.as_ref().map(|(_, plan)| plan);
        let plan = plan.ok_or_else(|| Refusal::invalid("a product of an attention has no plan"))?;
        let pass = &plan.passes[plan.order[0]];
        let mut units = pass.units;
        units.vector |= finished;
        let is_known = self.planned.plan.array_takes_floats || !finished;
        if of_blocks && (self.rows() == 1 || !is_known) {
            // The vector unit then waits for the array too.
            units.product = None;
            units.vector = true;
        }
        Ok(Pass {
            name: String::new(),
            body: 0,
            units,
            price: pass.price,
            cut: Some(cut(plan, &answer.axes)),
            slots: plan.buffers.iter().map(|b| b.slots).max().unwrap_or(1),
            scratch: vec![],
        })
    }

    /// A pass of the vector unit, at the price of its size. One of single
    /// elements is the CPU's.
    fn vector_pass(&self, program: &Program, ops: &[OpId]) -> Result<Pass, Refusal> {
        let quantizes = |&op: &OpId| matches!(program[op].kind, OpKind::BlockQuantize { .. });
        let values = ops.iter().flat_map(|&op| {
            let read = program[op].args.values();
            let tiles = read.filter(|(name, _)| !TABLE_ARGUMENTS.contains(name));
            tiles
                .map(|(_, v)| v)
                .chain(program[op].results.iter().copied())
        });
        let largest = values.map(|v| program.values[v].elements()).max();
        let key = (largest.unwrap_or(0), ops.iter().any(quantizes));
        let prices = &self.planned.plan.cost.prices;
        let price = prices.iter().find(|(size, _)| *size == key);
        let price = price.map(|&(_, price)| price).ok_or_else(|| {
            Refusal::unbuilt(format!(
                "a vector pass of the flash attention over {} elements, which its search did not \
                 price",
                key.0
            ))
        })?;
        Ok(Pass {
            name: String::new(),
            body: 0,
            units: Units {
                vector: !ops.iter().all(|&op| program.is_scalar_work(op)),
                ..Units::default()
            },
            price,
            cut: None,
            slots: 1,
            scratch: vec![],
        })
    }

    /// Writes a dispatch of one op of the vector unit and stores its result.
    fn reduce(
        &self,
        index: &mut Index,
        how: &str,
        from: ValueId,
        into: ValueId,
    ) -> Result<(), Refusal> {
        let mut ops = vec![];
        let args = [
            ("self", Arg::Value(from)),
            ("dim", Arg::ints(&[-1])),
            ("keepdim", Arg::Bool(true)),
        ];
        self.add(index, &mut ops, how, Args::positional(args))?;
        self.finish(index, ops, into)
    }

    /// Writes ops of the vector unit as one dispatch and stores its result.
    fn finish(&self, index: &mut Index, ops: Vec<OpId>, into: ValueId) -> Result<(), Refusal> {
        let made = self.dispatch(index, ops, None)?;
        index.insert(made[0], into)
    }

    /// Writes a product into a slot of a buffer: at once on the array, or row
    /// by row on the vector unit.
    fn multiply(
        &self,
        index: &mut Index,
        product: &Product,
        into: Part,
        slot: Scalar,
    ) -> Result<(), Refusal> {
        let cost = cost_of(&self.planned.plan.products[product.nth]);
        if !cost.is_some_and(|cost| cost.by_rows) {
            let made = self.multiply_tiles(index, product, false)?;
            let into = self.slot(index, into, slot)?;
            return index.insert(made, into);
        }
        let into = self.slot(index, into, slot)?;
        let start = vec![Scalar::Int(0)];
        index.repeat(0..self.rows(), start, |index, carried| {
            let row = carried[0];
            let mut one = product.clone();
            one.factors[0] = rows_of(index, product.factors[0], row, 1)?;
            let into = rows_of(index, into, row, 1)?;
            // A mask of one row serves them all.
            let mask = product.mask.filter(|&mask| {
                let shape = index.program.shape(mask);
                shape[shape.len() - 2] == self.rows()
            });
            if let Some(mask) = mask {
                one.mask = Some(rows_of(index, mask, row, 1)?);
            }
            let made = self.multiply_tiles(index, &one, true)?;
            index.insert(made, into)?;
            Ok(vec![index.number(Add, row, Scalar::Int(1))])
        })?;
        Ok(())
    }

    /// Writes the dispatch of a product. Returns its result.
    fn multiply_tiles(
        &self,
        index: &mut Index,
        product: &Product,
        by_rows: bool,
    ) -> Result<ValueId, Refusal> {
        let mut ops = vec![];
        let decoded = |index: &mut Index, ops: &mut Vec<OpId>| {
            let mask = product.mask;
            let Some((mask, scale)) = mask.zip(self.operands.get(MASK_SCALE)) else {
                return Ok(mask);
            };
            let args = [
                ("input", Arg::Value(mask)),
                ("scale", Arg::Value(scale.tensor)),
            ];
            let target = "quantized_ops.dequantize.default";
            self.add(index, ops, target, Args::positional(args))
                .map(Some)
        };
        // Where the mask is decoded changes nothing but the order in the log.
        let early = match by_rows {
            true => None,
            false => decoded(index, &mut ops)?,
        };
        let tiles = [
            ("self", Arg::Value(product.factors[0])),
            ("other", Arg::Value(product.factors[1])),
        ];
        let mut made = match product.scales {
            None if self.by_dots(product.nth) => {
                let mut args = Args::positional(tiles);
                args.name("layout", Arg::Text("xc,kc->xk".to_owned()));
                self.add(index, &mut ops, "quantized_ops.matmul.default", args)?
            }
            None => {
                let args = Args::positional(tiles);
                self.add(index, &mut ops, "aten.matmul.default", args)?
            }
            Some([left, right]) => {
                let block = self.planned.request.block.unwrap_or(1);
                let mut args = vec![
                    ("input_scale", Arg::Value(left)),
                    ("weight_scale", Arg::Value(right)),
                    ("block_size", Arg::Int(block)),
                ];
                for name in ["input_code", "weight_code"] {
                    let code = self.operands.get(name);
                    args.extend(code.map(|code| (name, Arg::Value(code.tensor))));
                }
                let mut args = Args::positional(args).led_by(tiles);
                if self.by_dots(product.nth) {
                    args.name("layout", Arg::Text("xc,kc->xk".to_owned()));
                } else {
                    args = args.or_default("layout", Arg::Text("xc,ck->xk".to_owned()));
                }
                self.add(index, &mut ops, "quantized_ops.matmul_mx.default", args)?
            }
        };
        if product.scaled {
            let scale = ("other", Arg::Float(self.scale));
            let args = Args::positional([("self", Arg::Value(made)), scale]);
            made = self.add(index, &mut ops, "aten.mul.Tensor", args)?;
            let mask = match by_rows {
                true => decoded(index, &mut ops)?,
                false => early,
            };
            if let Some(mask) = mask {
                self.combine(index, &mut ops, "add", [made, mask])?;
            }
        }
        Ok(self.dispatch(index, ops, Some(product))?[0])
    }

    /// The tiles of a product and the block scales of both, each at its slot.
    fn factors(
        &self,
        index: &mut Index,
        parts: [Part; 2],
        scales: [Part; 2],
        slots: [Scalar; 2],
    ) -> Result<([ValueId; 2], Option<[ValueId; 2]>), Refusal> {
        let mut pick = |[left, right]: [Part; 2]| {
            let left = self.slot(index, left, slots[0])?;
            Ok::<_, Refusal>([left, self.slot(index, right, slots[1])?])
        };
        let tiles = pick(parts)?;
        let scales = self.is_quantized().then(|| pick(scales)).transpose()?;
        Ok((tiles, scales))
    }

    /// Writes the scores of a block. `sweep` and `step` are the slots of its
    /// query and of its keys.
    fn score(
        &self,
        index: &mut Index,
        sweep: Scalar,
        step: Scalar,
        masked: bool,
    ) -> Result<(), Refusal> {
        let (factors, scales) = self.factors(
            index,
            [Part::Query, Part::Key],
            [Part::QueryScale, Part::KeyScale],
            [sweep, step],
        )?;
        let slot = if self.loads_mask_once() {
            Scalar::Int(0)
        } else {
            step
        };
        let mask = match self.mask {
            Mask::None => None,
            _ => Some(self.slot(index, Part::Mask, slot)?),
        };
        let product = Product {
            nth: SCORES,
            factors,
            scales,
            scaled: true,
            mask: mask.filter(|_| masked),
        };
        self.multiply(index, &product, Part::Scores, step)
    }

    /// Where the probabilities of a block are: in place of its scores unless
    /// they have another dtype.
    fn probabilities(&self) -> Part {
        match self.is_quantized() {
            true => Part::Probabilities,
            false => Part::Scores,
        }
    }

    /// Writes the context of the block of the step before.
    fn attend(&self, index: &mut Index, before: Scalar, value: Scalar) -> Result<(), Refusal> {
        let (factors, scales) = self.factors(
            index,
            [self.probabilities(), Part::Value],
            [Part::ProbabilityScale, Part::ValueScale],
            [before, value],
        )?;
        let product = Product {
            nth: CONTEXT,
            factors,
            scales,
            scaled: false,
            mask: None,
        };
        self.multiply(index, &product, Part::Context, Scalar::Int(PRODUCT))
    }

    /// Writes the softmax of the scores of a step. `block` is that of its keys,
    /// known in front of the loop. The first of a sweep starts from the lowest
    /// maximum, and its sum from nothing.
    fn normalize(
        &self,
        index: &mut Index,
        step: Scalar,
        sweep: Scalar,
        block: Scalar,
    ) -> Result<(), Refusal> {
        let later = self.is_later(index, block);
        let fresh = index.number(Sub, Scalar::Int(1), later);
        let first = index.number(Equal, block, Scalar::Int(0));
        let further = index.number(Sub, Scalar::Int(FRESH), step);
        let further = index.number(Mul, further, fresh);
        let before = index.number(Add, step, further);
        let scores = self.slot(index, Part::Scores, step)?;
        let probabilities = self.slot(index, self.probabilities(), step)?;
        let before = self.slot(index, Part::RunningMax, before)?;
        let other = index.number(Sub, Scalar::Int(1), step);
        let after = self.slot(index, Part::RunningMax, other)?;
        let sum = self.slot(index, Part::RunningSum, sweep)?;
        let scale = match self.is_quantized() {
            true => Some(self.slot(index, Part::ProbabilityScale, step)?),
            false => None,
        };
        let tiles = Softmax {
            scores,
            probabilities,
            before,
            after,
            sum,
            scale,
        };
        self.softmax(index, &tiles, first)
    }

    /// Writes the passes of a softmax. Quantized probabilities are summed as
    /// they are before.
    fn softmax(&self, index: &mut Index, tiles: &Softmax, first: Scalar) -> Result<(), Refusal> {
        let own = Scalar::Int(0);
        let row = self.slot(index, Part::RowTemporary, own)?;
        let alpha = self.slot(index, Part::Alpha, own)?;
        self.reduce(index, "aten.amax.default", tiles.scores, row)?;
        // The larger of both, as `row + relu(before - row)`: exact when
        // `before` is the lowest number.
        let mut ops = vec![];
        let more = self.combine(index, &mut ops, "sub", [tiles.before, row])?;
        let more = Args::positional([("self", Arg::Value(more))]);
        let more = self.add(index, &mut ops, "aten.relu.default", more)?;
        self.combine(index, &mut ops, "add", [row, more])?;
        self.finish(index, ops, tiles.after)?;
        self.raise(index, [tiles.before, tiles.after], alpha)?;
        let exact = match tiles.scale {
            Some(_) => tiles.scores,
            None => tiles.probabilities,
        };
        self.raise(index, [tiles.scores, tiles.after], exact)?;
        index.either(
            first,
            |index| self.reduce(index, "aten.sum.dim_IntList", exact, tiles.sum),
            |index| {
                self.reduce(index, "aten.sum.dim_IntList", exact, row)?;
                let mut ops = vec![];
                let kept = self.combine(index, &mut ops, "mul", [alpha, tiles.sum])?;
                self.combine(index, &mut ops, "add", [kept, row])?;
                self.finish(index, ops, tiles.sum)
            },
        )?;
        match tiles.scale {
            Some(scale) => self.quantize(index, exact, [scale, tiles.probabilities]),
            None => Ok(()),
        }
    }

    /// Writes `exp(a - b)`.
    fn raise(
        &self,
        index: &mut Index,
        exponent: [ValueId; 2],
        into: ValueId,
    ) -> Result<(), Refusal> {
        let mut ops = vec![];
        let exponent = self.combine(index, &mut ops, "sub", exponent)?;
        let args = Args::positional([("self", Arg::Value(exponent))]);
        self.add(index, &mut ops, "aten.exp.default", args)?;
        self.finish(index, ops, into)
    }

    /// Quantizes probabilities as the query is, into tiles of their block
    /// scales and of their codes.
    fn quantize(
        &self,
        index: &mut Index,
        from: ValueId,
        into: [ValueId; 2],
    ) -> Result<(), Refusal> {
        let table = |name: &str| match self.operands.get(name) {
            Some(table) => Arg::Value(table.tensor),
            None => Arg::None,
        };
        let power_of_two = match self.options.get("force_scale_power_of_two") {
            Arg::None => Arg::Bool(false),
            given => given.clone(),
        };
        let args = Args::positional([
            ("self", Arg::Value(from)),
            ("qmap", table("probs_qmap")),
            ("axes", Arg::ints(&[-1])),
            ("block_size", self.options.get("block_size").clone()),
            ("quant_max", self.options.get("probs_quant_max").clone()),
            ("force_scale_power_of_two", power_of_two),
            ("scale_qmap", table("probs_scale_qmap")),
            ("output_code", table("probs_code")),
        ]);
        let target = "quantized_ops.quantize_mx.default";
        let kind = index.program.read_kind(target, &args)?;
        let made = into.map(|tile| Value {
            computed_as: self.planned.request.scores,
            source: Source::Input,
            memory: Memory::Unplaced,
            ..index.program.values[tile].clone()
        });
        let op = index.add(kind, target, args, made.to_vec());
        let made = self.dispatch(index, vec![op], None)?;
        for (made, into) in made.into_iter().zip(into) {
            index.insert(made, into)?;
        }
        Ok(())
    }

    /// The running output or the last product: the columns a head has of
    /// them.
    fn context(&self, index: &mut Index, slot: Scalar) -> Result<ValueId, Refusal> {
        let tile = self.slot(index, Part::Context, slot)?;
        self.own_columns(index, tile)
    }

    /// The columns of a tile that a padded head has itself.
    fn own_columns(&self, index: &mut Index, tile: ValueId) -> Result<ValueId, Refusal> {
        if !self.pads() {
            return Ok(tile);
        }
        let columns = index.program.shape(tile).len() - 1;
        run(index, tile, columns, Scalar::Int(0), self.head(), None)
    }

    /// Starts the running output with the first context of a sweep.
    fn start_output(&self, index: &mut Index) -> Result<(), Refusal> {
        let alpha = self.slot(index, Part::Alpha, Scalar::Int(0))?;
        let product = self.context(index, Scalar::Int(PRODUCT))?;
        let mut ops = vec![];
        self.combine(index, &mut ops, "mul", [alpha, product])?;
        let made = self.dispatch(index, ops, None)?;
        let output = self.context(index, Scalar::Int(OUTPUT))?;
        index.insert(made[0], output)
    }

    /// Adds the last context to the running output, both for the maximum they
    /// had, and scales them to the new one.
    fn grow_output(&self, index: &mut Index) -> Result<(), Refusal> {
        let output = self.context(index, Scalar::Int(OUTPUT))?;
        let product = self.context(index, Scalar::Int(PRODUCT))?;
        let alpha = self.slot(index, Part::Alpha, Scalar::Int(0))?;
        let mut ops = vec![];
        let both = self.combine(index, &mut ops, "add", [output, product])?;
        self.combine(index, &mut ops, "mul", [alpha, both])?;
        self.finish(index, ops, output)
    }

    /// Ends a sweep: adds its last context to the output, then its residual,
    /// divides by the sum and leaves the result in the output's tile.
    /// `sweep` and `step` are the slots of its sum and of its maximum. The
    /// output is in the slot `from` of the context: a sweep of one block has
    /// only the product, and `adds` nothing.
    fn end_sweep(
        &self,
        index: &mut Index,
        [sweep, step]: [Scalar; 2],
        from: Scalar,
        adds: bool,
    ) -> Result<(), Refusal> {
        let sum = self.slot(index, Part::RunningSum, sweep)?;
        let residual = match self.planned.request.residual_rows() {
            0 => None,
            _ => Some(self.residual(index, sweep, step, sum)?),
        };
        if adds {
            let output = self.context(index, Scalar::Int(OUTPUT))?;
            let product = self.context(index, Scalar::Int(PRODUCT))?;
            let mut ops = vec![];
            self.combine(index, &mut ops, "add", [output, product])?;
            self.finish(index, ops, output)?;
        }
        let mut output = self.context(index, from)?;
        if let Some(residual) = residual {
            self.add_residual(index, residual, output)?;
            output = self.context(index, Scalar::Int(OUTPUT))?;
        }
        let mut ops = vec![];
        let quotient = self.combine(index, &mut ops, "div", [output, sum])?;
        let tile = &self.buffers[self.buffer(Part::Output)?.0];
        let tile = &index.program.values[*tile];
        let (computed_as, stored_as) = (tile.computed_as, tile.stored_as);
        if computed_as != self.planned.request.scores {
            let args = Args::positional([("dtype", Arg::Dtype(computed_as))]);
            let args = args.led_by([("self", Arg::Value(quotient))]);
            let args = args.or_default("non_blocking", Arg::Bool(false));
            let cast = self.add(index, &mut ops, CAST, args)?;
            let value = &mut index.program.values[cast];
            (value.computed_as, value.stored_as) = (computed_as, stored_as);
            if let Some(&op) = ops.last() {
                index.program[op].float_cast = true;
            }
        }
        let made = self.dispatch(index, ops, None)?;
        let into = self.slot(index, Part::Output, Scalar::Int(0))?;
        index.insert(made[0], into)
    }

    /// The products and the softmax of the residual of a sweep, of tiles that
    /// are not quantized.
    fn residual(
        &self,
        index: &mut Index,
        sweep: Scalar,
        step: Scalar,
        sum: ValueId,
    ) -> Result<Residual, Refusal> {
        let before = self.slot(index, Part::RunningMax, step)?;
        let mut pick = |part| self.slot(index, part, sweep);
        let query = pick(Part::ResidualQuery)?;
        let key = pick(Part::ResidualKey)?;
        let mask = pick(Part::ResidualMask)?;
        let value = pick(Part::ResidualValue)?;
        let own = Scalar::Int(0);
        let scores = self.slot(index, Part::ResidualScores, own)?;
        let probabilities = match self.buffer(Part::ResidualProbabilities) {
            Ok(_) => self.slot(index, Part::ResidualProbabilities, own)?,
            Err(_) => scores,
        };
        Ok(Residual {
            scores: Product {
                nth: RESIDUAL_SCORES,
                factors: [query, key],
                scales: None,
                scaled: true,
                mask: Some(mask),
            },
            softmax: Softmax {
                scores,
                probabilities,
                before,
                after: self.slot(index, Part::ResidualMax, own)?,
                sum,
                scale: None,
            },
            context: Product {
                nth: RESIDUAL_CONTEXT,
                factors: [probabilities, value],
                scales: None,
                scaled: false,
                mask: None,
            },
        })
    }

    /// Adds the residual of a sweep to its output.
    fn add_residual(
        &self,
        index: &mut Index,
        residual: Residual,
        output: ValueId,
    ) -> Result<(), Refusal> {
        let own = Scalar::Int(0);
        self.multiply(index, &residual.scores, Part::ResidualScores, own)?;
        self.softmax(index, &residual.softmax, Scalar::Bool(false))?;
        self.multiply(index, &residual.context, Part::ResidualContext, own)?;
        let product = self.slot(index, Part::ResidualContext, own)?;
        let product = self.own_columns(index, product)?;
        let alpha = self.slot(index, Part::Alpha, own)?;
        let mut ops = vec![];
        let scaled = self.combine(index, &mut ops, "mul", [alpha, output])?;
        self.combine(index, &mut ops, "add", [scaled, product])?;
        let made = self.dispatch(index, ops, None)?;
        let into = self.context(index, Scalar::Int(OUTPUT))?;
        index.insert(made[0], into)
    }
}

/// The schedule.
impl Nest<'_> {
    /// The first step, with the loads the second one reads. Returns the numbers
    /// of the second: the step, its sweep and its block of keys.
    fn first_step(&self, index: &mut Index) -> Result<Vec<Scalar>, Refusal> {
        let zero = Scalar::Int(0);
        let first = vec![zero; self.grid().len()];
        // Its sweep may end with it.
        let ends = self.last_seen(index, zero) == zero;
        let mut second = coordinates(i64::from(ends), self.sweeps());
        second.push(Scalar::Int(i64::from(!ends)));
        let one = Scalar::Int(1);
        self.clear_padding(index)?;
        self.load_query(index, zero, &first)?;
        if self.loads_mask_once() {
            self.load_mask(index, zero, &first)?;
        }
        self.load_key(index, zero, &first)?;
        if self.steps > 1 {
            self.load_key(index, one, &second)?;
            if ends {
                self.load_query(index, one, &second)?;
            }
        }
        let has_residual = self.planned.request.residual_rows() > 0;
        if ends && has_residual {
            self.load_residual(index, zero, &first)?;
        }
        self.load_value(index, one, &first)?;
        let masked = self.hides(index, &first) == Scalar::Bool(true);
        self.score(index, zero, zero, masked)?;
        self.normalize(index, zero, zero, zero)?;
        Ok(vec![
            one,
            Scalar::Int(ends.into()),
            Scalar::Int(i64::from(!ends)),
        ])
    }

    /// A step of the loop. Its numbers count the step, its sweep and its block
    /// of keys. Returns those of the next.
    fn step(&self, index: &mut Index, carried: &[Scalar]) -> Result<Vec<Scalar>, Refusal> {
        let (step, sweep, block) = (carried[0], carried[1], carried[2]);
        let (zero, one, two) = (Scalar::Int(0), Scalar::Int(1), Scalar::Int(2));
        let rows = self.batch();
        let mut now = index.unravel(sweep, self.sweeps());
        now.push(block);
        let last = self.last_seen(index, now[rows]);
        let next_block = index.number(Add, block, one);
        let blocks = index.number(Add, last, one);
        let ends = index.number(FloorDiv, next_block, blocks);
        let next_sweep = index.number(Add, sweep, ends);
        // The log has it again where it is a constant.
        let blocks = index.number(Add, last, one);
        // The loop is given the op even where it always makes 0.
        let carried_on = index.compute(Mod, vec![next_block, blocks]);
        let next_block = index.number(Mod, next_block, blocks);
        let mut next = index.unravel(next_sweep, self.sweeps());
        next.push(next_block);
        // In front of the first sweep comes the last, so that it is one.
        let sweeps = Scalar::Int(self.sweeps().iter().product());
        let before = index.number(Add, sweep, sweeps);
        let before = index.number(Sub, before, one);
        let before = index.number(Mod, before, sweeps);
        let before = index.unravel(before, self.sweeps());
        let slot = index.number(Mod, step, two);
        let next_step = index.number(Add, step, one);
        let next_slot = index.number(Mod, next_step, two);

        let steps = Scalar::Int(self.steps);
        let is_more = index.number(Less, next_step, steps);
        index.when(is_more, |index| self.load_key(index, next_slot, &next))?;
        self.load_value(index, next_slot, &now)?;
        let next_sweep_slot = index.number(Mod, next_sweep, two);
        let is_last = index.number(Equal, block, last);
        let starts_another = index.number(And, is_last, is_more);
        index.when(starts_another, |index| {
            self.load_query(index, next_sweep_slot, &next)
        })?;
        let sweep_slot = index.number(Mod, sweep, two);
        let has_residual = self.planned.request.residual_rows() > 0;
        if has_residual {
            index.when(is_last, |index| self.load_residual(index, sweep_slot, &now))?;
        }

        let hides = self.hides(index, &now);
        index.either(
            hides,
            |index| self.score(index, sweep_slot, slot, true),
            |index| self.score(index, sweep_slot, slot, false),
        )?;
        let slot_before = index.number(Sub, step, one);
        let slot_before = index.number(Mod, slot_before, two);
        self.attend(index, slot_before, slot)?;
        self.normalize(index, slot, sweep_slot, block)?;

        let sweep_before = index.number(Add, sweep, one);
        let sweep_before = index.number(Mod, sweep_before, two);
        let ended = [sweep_before, slot];
        let starts = index.number(Equal, block, zero);
        let end = |index: &mut Index, adds: bool| {
            let from = if adds { OUTPUT } else { PRODUCT };
            self.end_sweep(index, ended, Scalar::Int(from), adds)?;
            self.store(index, &before)
        };
        if self.is_causal() {
            let last_before = self.last_seen(index, before[rows]);
            let had_one = index.number(Equal, last_before, zero);
            let had_one = index.number(And, starts, had_one);
            index.when(had_one, |index| end(index, false))?;
            // The log has it even where no sweep has more.
            let had_more = index.number(Greater, last_before, zero);
            let had_more = index.number(And, starts, had_more);
            index.when(had_more, |index| end(index, true))?;
        } else {
            index.when(starts, |index| end(index, self.blocks_of_keys() > 1))?;
        }

        let is_second = index.number(Equal, block, one);
        index.when(is_second, |index| self.start_output(index))?;
        let is_later = index.number(Greater, block, one);
        index.when(is_later, |index| self.grow_output(index))?;
        Ok(vec![next_step, next_sweep, carried_on])
    }

    /// Ends the last sweep behind the loop, whose results are the numbers of
    /// the step behind the last. The arithmetic stands as the log of the Python
    /// builder has it, which follows no rule here.
    fn end(&self, index: &mut Index, ended: &[Scalar]) -> Result<(), Refusal> {
        let (step, sweep, block) = (ended[0], ended[1], ended[2]);
        let (one, two) = (Scalar::Int(1), Scalar::Int(2));
        let count = self.blocks_of_keys();
        let blocks = Scalar::Int(count);
        // 1 if the last step did not end its sweep.
        let open = index.number(Add, Scalar::Int(count - 1), block);
        let open = index.number(FloorDiv, open, blocks);
        // 1 if the last sweep had a block behind its first.
        let mut had_more = Scalar::Int(0);
        let last;
        if self.is_causal() && count > 1 {
            let closed = index.number(Mul, Scalar::Int(-1), open);
            let closed = index.number(Add, one, closed);
            let before = index.number(Add, Scalar::Int(-1), sweep);
            last = index.number(Add, before, open);
            let row_block = Scalar::Int(self.grid()[self.batch()]);
            let row_block = index.number(Mod, last, row_block);
            let row = index.number(Mul, Scalar::Int(self.rows()), row_block);
            let row = index.number(Mod, row, Scalar::Int(self.head_rows()));
            let row = index.number(Add, Scalar::Int(self.rows() - 1), row);
            let seen = index.number(FloorDiv, row, Scalar::Int(self.keys()));
            let seen = index.number(Add, one, seen);
            let seen = index.number(Mul, closed, seen);
            let most = index.number(Add, Scalar::Int(count - 2), block);
            let most = index.number(Add, most, seen);
            had_more = index.number(FloorDiv, most, blocks);
        } else {
            let before = index.number(Sub, sweep, one);
            last = index.number(Add, before, open);
        }
        let at = index.unravel(last, self.sweeps());
        let slot = index.number(Mod, step, two);
        let slot_before = index.number(Sub, step, one);
        let slot_before = index.number(Mod, slot_before, two);
        let sweep_slot = index.number(Mod, last, two);
        self.attend(index, slot_before, slot)?;
        if !self.is_causal() && count > 1 {
            let closed = index.number(Sub, one, open);
            let before = index.number(Sub, block, one);
            let back = index.number(Mul, closed, blocks);
            let last_block = index.number(Add, before, back);
            let most = index.number(Add, last_block, blocks);
            let most = index.number(Sub, most, one);
            had_more = index.number(FloorDiv, most, blocks);
        }
        // A sweep of one block has its output in the product: what is added to
        // the running output is then not read.
        let from = index.number(Sub, one, had_more);
        self.end_sweep(index, [sweep_slot, slot], from, true)?;
        self.store(index, &at)
    }
}

fn lands(pads: bool) -> Lands {
    match pads {
        true => Lands::Padded(0),
        false => Lands::AsRead,
    }
}

/// Whether a buffer has a slot dim: those that a step fills for another.
fn has_slots(part: Part) -> bool {
    !matches!(
        part,
        Part::RowTemporary
            | Part::Alpha
            | Part::ResidualScores
            | Part::ResidualProbabilities
            | Part::ResidualContext
            | Part::ResidualMax
    )
}

/// The index of a step in each of some loops, the last one the fastest.
fn coordinates(mut step: i64, lengths: &[i64]) -> Place {
    let mut at = vec![Scalar::Int(0); lengths.len()];
    for (at, &length) in at.iter_mut().zip(lengths).rev() {
        *at = Scalar::Int(step % length);
        step /= length;
    }
    at
}

/// The number that a masked score gets and a running maximum starts from. It
/// leaves room for a score to be added to it.
fn lowest(scores: Dtype) -> f64 {
    let fill = (-0.7 * f64::from(f32::MAX)) as f32;
    match scores.name() {
        "float16" => -65504.,
        // Its upper half, to nearest: the bits below count from one half on.
        "bfloat16" => f32::from_bits((fill.to_bits() + (1 << 15)) >> 16 << 16).into(),
        _ => fill.into(),
    }
}

fn filled_with(fill: f64) -> Contents {
    Contents {
        fill,
        more_keys: None,
    }
}

/// A tensor that the nest brings along: no input tells of it.
fn constant(
    index: &mut Index,
    name: &str,
    shape: &[i64],
    types: Types,
    contents: Contents,
) -> ValueId {
    index.program.values.push(Value {
        name: name.to_owned(),
        shape: shape.to_vec(),
        computed_as: types.computed_as,
        stored_as: types.stored_as,
        source: Source::Weight {
            path: name.to_owned(),
            cache: false,
            element: match (shape.iter().product(), contents.more_keys) {
                (1, None) => Arg::Float(contents.fill),
                // Its one row sees its one key.
                (1, Some(_)) => Arg::Float(0.),
                _ => Arg::None,
            },
            counts_from: None,
            brought: Some(contents),
        },
        memory: match shape {
            [] => Memory::Unplaced,
            _ => Memory::Dram,
        },
    });
    index.program.values.len() - 1
}

/// Copies the block of a tensor in DRAM that starts there into a tile.
fn copy(
    index: &mut Index,
    from: ValueId,
    into: ValueId,
    start: Vec<Scalar>,
) -> Result<(), Refusal> {
    let args = Args::positional(copied(index, from, into, start));
    index.write("voyager.async_load.default", args, vec![])?;
    Ok(())
}

/// Some rows of a tile.
fn rows_of(index: &mut Index, tile: ValueId, start: Scalar, rows: i64) -> Result<ValueId, Refusal> {
    let dim = index.program.shape(tile).len() - 2;
    run(index, tile, dim, start, rows, None)
}

/// A run of a tile along one dim. `dropped` is the dim of one element that it
/// leaves out.
fn run(
    index: &mut Index,
    tile: ValueId,
    dim: usize,
    start: Scalar,
    count: i64,
    dropped: Option<usize>,
) -> Result<ValueId, Refusal> {
    let mut counts = index.program.shape(tile).to_vec();
    counts[dim] = count;
    let mut starts = vec![Scalar::Int(0); counts.len()];
    starts[dim] = start;
    let steps = vec![1; counts.len()];
    index.window(tile, &starts, &counts, &steps, dropped)
}

/// The shape of what a product, a reduction over the last dim or an elementwise
/// op makes.
fn result_shape(program: &Program, kind: &OpKind, args: &Args) -> Vec<i64> {
    let mut shapes = args.values().map(|(_, v)| program.shape(v));
    let mut shape = shapes.next().map_or(vec![], <[i64]>::to_vec);
    let columns = shape.len().saturating_sub(1);
    match kind {
        OpKind::Gemm(gemm) => {
            let mut other = shapes.next().unwrap_or(&[]).iter().rev();
            let features = other.nth(usize::from(gemm.weight_swapped));
            shape[columns] = features.copied().unwrap_or(1);
        }
        OpKind::Reduce { .. } => shape[columns] = 1,
        _ => {
            for other in shapes {
                let ahead = other.len().saturating_sub(shape.len());
                shape.splice(0..0, vec![1; ahead]);
                for (own, &other) in shape.iter_mut().rev().zip(other.iter().rev()) {
                    *own = other.max(*own);
                }
            }
        }
    }
    shape
}
