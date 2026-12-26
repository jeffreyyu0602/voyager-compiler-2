//! The loop nest of a flash attention, a schedule of its own.
//!
//! It walks the blocks of query rows, one *sweep* each, and in a sweep the
//! blocks of keys that its rows see. A step computes the scores of its own
//! block on the array, and the context of the block before beside the softmax
//! of the scores on the vector unit. So the first step of a sweep also ends the
//! sweep before: it adds the last context, divides by the running sum and
//! stores the output. The first step stands ahead of the loop, the end of the
//! last sweep behind it.
//!
//! Grouped queries that share a head of the key are walked as more rows of it.
use super::create::ints;
use super::dispatch::{dtype, held, note, width, Dispatch};
use super::parts::buffer_type;
use super::{Dtypes, Hooks, Metadata, Run};
use crate::codegen::ir::module::{
    fail, Arg, Contents, Dtype, Module, OpId, Operation, Result, Space, Type, ValueId,
};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::plan::{Mapping, Moves, Part, Price, Units};
use indexmap::IndexMap;
use std::collections::HashMap;

/// A flash attention with its plan.
pub struct Attention {
    /// It, in the kernel's region.
    pub op: OpId,
    /// Rows of a block of the query, and of the key.
    pub rows: i64,
    pub keys: i64,
    /// Steps over the batch dims, the blocks of rows and those of keys.
    pub grid: Vec<i64>,
    /// The size of a head on chip, padded to whole units of the array.
    pub head: i64,
    pub tiles: Vec<Tile>,
    /// The products of a step, by `SCORES` and the like.
    pub products: Vec<Product>,
    /// What the scores and all running values are kept in.
    pub scores: Dtype,
    /// The dtype of a mask that hides the keys behind a row, None without one.
    pub causal_mask: Option<Dtype>,
    /// What stands for zero in the key.
    pub key_zero: i64,
    /// Of its vector passes, by the elements of the largest tile and whether
    /// they quantize.
    pub prices: Vec<((i64, bool), Price)>,
    /// By the name of the argument: the tensor its loads read, from around the
    /// region, and what they do on the way.
    pub operands: HashMap<String, (ValueId, Option<Moves>)>,
}

pub struct Tile {
    pub part: Part,
    pub slots: i64,
    /// Its entry in `Banks`.
    pub bank: Option<(i64, i64)>,
}

/// How a matmul of a step runs.
pub struct Product {
    pub units: Units,
    pub mapping: Option<Mapping>,
    pub run: Run,
    /// Row by row.
    pub by_rows: bool,
    /// A dot product for each element, and not on the array: the second factor
    /// is stored with its last two dims swapped, so that the elements that are
    /// added up lie next to each other.
    pub by_dots: bool,
}

/// The slot of the running maximum that no step writes: what a sweep starts
/// from.
const FRESH: i64 = 2;
/// The slots of the context: the running output, and the last product.
const OUTPUT: Arg = Arg::Int(0);
const PRODUCT: Arg = Arg::Int(1);
const ONLY: Arg = Arg::Int(0);
/// The products of a step.
const SCORES: usize = 0;
const CONTEXT: usize = 1;
const RESIDUAL_SCORES: usize = 2;
const RESIDUAL_CONTEXT: usize = 3;

/// The tiles whose rows behind a padded head are cleared, the operand they hold
/// and the product that reads them.
const PADDED: [(Part, &str, usize); 3] = [
    (Part::Key, "key", SCORES),
    (Part::KeyScale, "key_scale", SCORES),
    (Part::ResidualKey, "key_residual", RESIDUAL_SCORES),
];

/// The tensors a nest brings along: the tiles of a causal mask, the scale of
/// one that holds bits, and what a running maximum starts from.
const CAUSAL_MASK: &str = "causal_mask";
const MASK_SCALE: &str = "mask_scale";
const LOWEST: &str = "max_fill";

pub struct Nest<'a> {
    /// Of the kernel.
    pub name: &'a str,
    pub from: &'a Module,
    pub plan: &'a Attention,
    pub hooks: &'a Hooks,
    /// The buffer of each operand, by the name of the argument, and of each
    /// tensor the nest brings along.
    pub operands: HashMap<String, ValueId>,
    /// Where the output goes.
    pub output: ValueId,
    pub tiles: HashMap<Part, ValueId>,
}

/// A step of the walk.
struct Step {
    number: Arg,
    /// Its sweep and its block of keys.
    sweep: Arg,
    block: Arg,
}

/// The index of each batch dim, of the block of rows and of the block of keys.
type Place = Vec<Arg>;

/// The tiles of a softmax over one block of keys.
struct Softmax {
    scores: ValueId,
    probabilities: ValueId,
    /// The running maximum ahead of the block and behind it.
    before: ValueId,
    after: ValueId,
    sum: ValueId,
    /// The block scales of quantized probabilities.
    scale: Option<ValueId>,
}

impl Nest<'_> {
    /// Writes the nest at the insert point.
    pub fn write(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.allocate(m, metadata)?;
        let steps = self.count_steps(m)?;
        let zero = Arg::Int(0);
        let first = Step {
            number: zero.clone(),
            sweep: zero.clone(),
            block: zero.clone(),
        };
        let place = self.place(m, &first.sweep, &first.block)?;
        self.clear_padding(m)?;
        self.load_query(m, &zero, &place)?;
        if self.loads_mask_once() {
            self.load_mask(m, &zero, &place)?;
        }
        self.load_key(m, &zero, &place)?;
        let second = self.step(m, metadata, &first, steps)?;
        m.repeat((1, steps), second, |m, number, carried| {
            let [sweep, block] = [carried[0].clone(), carried[1].clone()];
            let step = Step {
                number: number.clone(),
                sweep,
                block,
            };
            self.step(m, metadata, &step, steps)
        })?;
        // The last sweep ends with the last step.
        let step = Arg::Int(steps);
        let sweep = Arg::Int(self.sweeps().iter().product::<i64>() - 1);
        self.attend(m, metadata, &step)?;
        let had_more = self.has_more(m, &sweep)?;
        let from = if had_more == Arg::Bool(true) {
            OUTPUT
        } else {
            PRODUCT
        };
        // A sweep of one block has its output in the product: what is added to
        // the running output is then not read.
        self.end_sweep(m, metadata, &sweep, &step, from, true)?;
        let place = self.place(m, &sweep, &zero)?;
        self.store(m, &place)
    }

    /// A step. Returns the sweep and the block of keys of the next one.
    fn step(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        step: &Step,
        steps: i64,
    ) -> Result<Vec<Arg>> {
        let (zero, one) = (Arg::Int(0), Arg::Int(1));
        let now = self.place(m, &step.sweep, &step.block)?;
        let last = self.last_seen(m, &now[self.batch()])?;
        let ends = m.compare("eq", &step.block, &last)?;
        let next_sweep = m.arith(ops::ADDI, &step.sweep, &one)?;
        let next_sweep = m.select(&ends, &next_sweep, &step.sweep)?;
        let next_block = m.arith(ops::ADDI, &step.block, &one)?;
        let next_block = m.select(&ends, &zero, &next_block)?;
        let next_step = m.arith(ops::ADDI, &step.number, &one)?;
        let next_slot = turn(m, &next_step)?;
        let is_more = m.compare("slt", &next_step, &Arg::Int(steps))?;
        m.when(&is_more, |m| {
            let next = self.place(m, &next_sweep, &next_block)?;
            self.load_key(m, &next_slot, &next)
        })?;
        let starts_another = m.arith(ops::ANDI, &ends, &is_more)?;
        let load_next_query = |m: &mut Module| {
            m.when(&starts_another, |m| {
                let next = self.place(m, &next_sweep, &next_block)?;
                let slot = turn(m, &next_sweep)?;
                self.load_query(m, &slot, &next)
            })
        };
        let is_first = step.number == zero;
        if is_first {
            load_next_query(m)?;
        } else {
            self.load_value(m, &next_slot, &now)?;
            load_next_query(m)?;
        }
        let sweep_slot = turn(m, &step.sweep)?;
        if self.operands.contains_key("key_residual") {
            m.when(&ends, |m| self.load_residual(m, &sweep_slot, &now))?;
        }
        if is_first {
            self.load_value(m, &next_slot, &now)?;
        }

        let hides = self.hides(m, &now)?;
        self.score(m, metadata, step, &hides)?;
        if !is_first {
            self.attend(m, metadata, &step.number)?;
        }
        self.normalize(m, metadata, step)?;
        if is_first {
            return Ok(vec![next_sweep, next_block]);
        }
        let starts = m.compare("eq", &step.block, &zero)?;
        m.when(&starts, |m| {
            let before = m.arith(ops::SUBI, &step.sweep, &one)?;
            let place = self.place(m, &before, &zero)?;
            let had_more = self.has_more(m, &before)?;
            let mut end = |m: &mut Module, from: Arg, adds: bool| {
                self.end_sweep(m, metadata, &before, &step.number, from, adds)?;
                self.store(m, &place)
            };
            m.either(&had_more, |m, holds| match holds {
                true => end(m, OUTPUT, true),
                false => end(m, PRODUCT, false),
            })
        })?;
        let is_second = m.compare("eq", &step.block, &one)?;
        m.when(&is_second, |m| self.start_output(m, metadata))?;
        let is_later = m.compare("sgt", &step.block, &one)?;
        m.when(&is_later, |m| self.grow_output(m, metadata))?;
        Ok(vec![next_sweep, next_block])
    }
}

/// The sizes of the walk.
impl Nest<'_> {
    fn attention(&self) -> &Operation {
        &self.from[self.plan.op]
    }
    /// The shape of what the attention reads as argument `name`.
    fn shape_of(&self, name: &str) -> Result<&[i64]> {
        let attention = self.attention();
        let place = attention.target.schema().position(name);
        let by_place = place.and_then(|place| attention.args.get(place));
        match by_place.or_else(|| attention.kwargs.get(name)) {
            Some(Arg::Value(value)) => Ok(self.from[*value].typ.shape()),
            _ => fail(format!("an attention without {name}")),
        }
    }
    /// The rows a head of the query has.
    fn head_rows(&self) -> Result<i64> {
        let shape = self.shape_of("query")?;
        Ok(shape[shape.len() - 2])
    }
    /// How many heads of the query share one of the key.
    fn group(&self) -> Result<i64> {
        Ok(self.plan.grid[self.batch()] * self.plan.rows / self.head_rows()?)
    }
    /// The size of a head in DRAM.
    fn head(&self) -> Result<i64> {
        let shape = self.shape_of("query")?;
        Ok(shape[shape.len() - 1])
    }
    /// The rows of the residual of a split cache, 0 without one.
    fn residual_rows(&self) -> Result<i64> {
        if !self.operands.contains_key("key_residual") {
            return Ok(0);
        }
        let shape = self.shape_of("key_residual")?;
        Ok(shape[shape.len() - 2])
    }
    /// The elements that share a scale; None if the operands are not quantized.
    fn block(&self) -> Result<Option<i64>> {
        match self.is_quantized() {
            true => self.attention().arg("block_size"),
            false => Ok(None),
        }
    }
    fn is_quantized(&self) -> bool {
        self.operands.contains_key("query_scale")
    }
    fn batch(&self) -> usize {
        self.plan.grid.len() - 2
    }
    fn sweeps(&self) -> &[i64] {
        &self.plan.grid[..self.plan.grid.len() - 1]
    }
    fn blocks_of_keys(&self) -> i64 {
        self.plan.grid[self.plan.grid.len() - 1]
    }

    fn place(&self, m: &mut Module, sweep: &Arg, block: &Arg) -> Result<Place> {
        let mut place = m.delinearize(sweep, self.sweeps())?;
        place.push(block.clone());
        Ok(place)
    }

    /// Where a block of rows starts in its head.
    fn row_in_head(&self, m: &mut Module, block: &Arg) -> Result<Arg> {
        let row = m.arith(ops::MULI, block, &Arg::Int(self.plan.rows))?;
        m.arith(ops::REMSI, &row, &Arg::Int(self.head_rows()?))
    }

    /// The last block of keys that a block of rows sees.
    fn last_seen(&self, m: &mut Module, block: &Arg) -> Result<Arg> {
        if self.plan.causal_mask.is_none() {
            return Ok(Arg::Int(self.blocks_of_keys() - 1));
        }
        let row = self.row_in_head(m, block)?;
        let last = m.arith(ops::ADDI, &row, &Arg::Int(self.plan.rows - 1))?;
        m.arith(ops::DIVSI, &last, &Arg::Int(self.plan.keys))
    }
    /// Whether a sweep has a block of keys behind its first.
    fn has_more(&self, m: &mut Module, sweep: &Arg) -> Result<Arg> {
        let place = m.delinearize(sweep, self.sweeps())?;
        let last = self.last_seen(m, &place[self.batch()])?;
        m.compare("sgt", &last, &Arg::Int(0))
    }

    /// Rows of a causal attention have no step for the blocks of keys behind
    /// them.
    fn count_steps(&self, m: &mut Module) -> Result<i64> {
        let (batch, rows) = self.sweeps().split_at(self.batch());
        let mut seen = 0;
        for block in 0..rows.iter().product() {
            if let Arg::Int(last) = self.last_seen(m, &Arg::Int(block))? {
                seen += last + 1;
            }
        }
        Ok(batch.iter().product::<i64>() * seen)
    }

    /// Whether the mask may hide a key of this block from one of its rows.
    fn hides(&self, m: &mut Module, at: &Place) -> Result<Arg> {
        if self.plan.causal_mask.is_none() {
            return Ok(Arg::Bool(true));
        }
        let row = self.row_in_head(m, &at[self.batch()])?;
        let first = m.arith(ops::MULI, &at[self.batch() + 1], &Arg::Int(self.plan.keys))?;
        let last = m.arith(ops::ADDI, &first, &Arg::Int(self.plan.keys - 1))?;
        m.compare("slt", &row, &last)
    }

    /// The last two dims of a tile; the others are of one element.
    fn tile_size(&self, part: Part) -> Result<[i64; 2]> {
        let (rows, keys, head) = (self.plan.rows, self.plan.keys, self.plan.head);
        let residual = self.residual_rows()?;
        let block = self.block()?.unwrap_or(1);
        let blocks = |elements: i64| (elements + block - 1) / block;
        let factor = |nth: usize, [sums, columns]: [i64; 2]| match self.plan.products[nth].by_dots {
            true => [columns, sums],
            false => [sums, columns],
        };
        Ok(match part {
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
            Part::Output => [rows, self.head()?],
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
        })
    }
}

/// The buffers.
impl Nest<'_> {
    /// Writes the tiles, the tensors the nest brings along, and the maximum
    /// that a sweep starts from.
    fn allocate(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.fold_groups(m)?;
        self.bring_mask(m, metadata)?;
        for tile in &self.plan.tiles {
            let (rank, dtype, keeps) = self.kept_as(m, &metadata.dtypes, tile.part)?;
            let shape = [&vec![1; rank - 2][..], &self.tile_size(tile.part)?].concat();
            let (space, name) = (Space::Scratchpad, tile.part.name());
            let made = m.alloc(&shape, &dtype, space, tile.slots, name)?;
            note(m, &mut metadata.dtypes, made, &keeps);
            if let Some(bank) = tile.bank {
                metadata.banks.insert(m[made].name.clone(), bank);
            }
            self.tiles.insert(tile.part, made);
        }
        for (part, name, nth) in PADDED {
            if self.operands.contains_key(name)
                && self.pads(name)?
                && !self.plan.products[nth].by_dots
            {
                let tile = self.slot(m, part, &ONLY)?;
                let zero = if part == Part::Key {
                    self.plan.key_zero
                } else {
                    0
                };
                let zeros = Contents::Fill(zero as f64);
                let (typ, keeps) = (m[tile].typ.clone(), held(m, &metadata.dtypes, tile));
                let name = format!("{name}_pad_rows");
                self.bring(m, metadata, &name, &typ, &keeps, zeros)?;
            }
        }
        let into = self.slot(m, Part::RunningMax, &Arg::Int(FRESH))?;
        let start = vec![Arg::Int(0); m[into].typ.shape().len()];
        let least = Contents::Fill(lowest(&self.plan.scores));
        let typ = m[into].typ.clone();
        let scores = self.plan.scores.0.clone();
        let lowest = self.bring(m, metadata, LOWEST, &typ, &scores, least)?;
        m.load(lowest, into, start, vec![])
    }

    /// Adds the tiles of a causal mask to the operands: one for each distance
    /// between the first row of a block of the query and the first key of a
    /// block. A mask of bits has the number they stand for as its scale.
    fn bring_mask(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        let Some(dtype) = self.plan.causal_mask.clone() else {
            return Ok(());
        };
        let (rows, keys, scores) = (self.plan.rows, self.plan.keys, self.plan.scores.clone());
        let more_keys = gcd(rows, keys);
        let is_bits = dtype != scores;
        let hidden = if is_bits { -1. } else { lowest(&scores) };
        let mask = Contents::CausalMask { hidden, more_keys };
        let shape = vec![self.head_rows()? / more_keys, 1, rows, keys];
        let typ = Type::Tensor { shape, dtype };
        self.bring(m, metadata, CAUSAL_MASK, &typ, &scores.0, mask)?;
        if is_bits {
            let stands_for = Contents::Fill(-lowest(&scores));
            let typ = Type::Tensor {
                shape: vec![],
                dtype: scores.clone(),
            };
            self.bring(m, metadata, MASK_SCALE, &typ, &scores.0, stands_for)?;
        }
        Ok(())
    }

    /// Adds a tensor of this type to the module and the operands: no input
    /// tells of it.
    fn bring(
        &mut self,
        m: &mut Module,
        metadata: &mut Metadata,
        name: &str,
        typ: &Type,
        keeps: &str,
        contents: Contents,
    ) -> Result<ValueId> {
        let space = match typ.shape() {
            [] => Space::Immediate,
            _ => Space::Dram,
        };
        let path = format!("{}.{name}", self.name);
        m.add_parameter(&path, buffer_type(&typ.as_tensor(), space), Some(contents))?;
        let args = vec![Arg::Str(path)];
        let none = IndexMap::new();
        let made = m.create_node(ops::GET_ATTR, args, none, vec![], vec![], name)?;
        let made = m[made].results[0];
        note(m, &mut metadata.dtypes, made, keeps);
        self.operands.insert(name.into(), made);
        Ok(made)
    }

    /// Sees the heads of a group of queries as more rows of one head: in the
    /// output, and in what is loaded by blocks of rows. A query that its loads
    /// move is addressed where it lies.
    fn fold_groups(&mut self, m: &mut Module) -> Result<()> {
        let group = self.group()?;
        if group == 1 {
            return Ok(());
        }
        let moves = |name: &str| {
            let operand = self.plan.operands.get(name);
            operand.is_some_and(|(_, moves)| moves.is_some())
        };
        let mut folded = vec![];
        for name in ["query", "query_scale", "query_residual"] {
            folded.extend((self.operands.contains_key(name) && !moves(name)).then_some(name));
        }
        for name in ["attn_mask", "residual_mask"] {
            if self.operands.contains_key(name) && !self.shares_mask()? {
                folded.push(name);
            }
        }
        let fold = |m: &mut Module, buffer: ValueId| {
            let mut shape = m[buffer].typ.shape().to_vec();
            let rows = shape.len() - 2;
            shape[rows] *= group;
            shape[rows - 1] /= group;
            m.reshaped(buffer, &shape)
        };
        self.output = fold(m, self.output)?;
        for name in folded {
            let buffer = fold(m, self.operands[name])?;
            self.operands.insert(name.into(), buffer);
        }
        Ok(())
    }

    /// How many dims a tile has, its dtype, and the one PyTorch holds it in:
    /// those of the operand it holds a block of, or is quantized as.
    fn kept_as(&self, m: &Module, dtypes: &Dtypes, part: Part) -> Result<(usize, Dtype, String)> {
        let rank = self.plan.grid.len();
        let of = match part {
            Part::Query | Part::Probabilities => "query",
            Part::Key => "key",
            Part::Value => "value",
            Part::QueryScale | Part::ProbabilityScale => "query_scale",
            Part::KeyScale => "key_scale",
            Part::ValueScale => "value_scale",
            Part::Mask if self.plan.causal_mask.is_some() => CAUSAL_MASK,
            Part::Mask => "attn_mask",
            Part::ResidualQuery => "query_residual",
            Part::ResidualKey => "key_residual",
            Part::ResidualValue | Part::ResidualProbabilities => "value_residual",
            Part::ResidualMask => "residual_mask",
            Part::Output => {
                let output = self.output;
                return Ok((rank, dtype(&m[output].typ), held(m, dtypes, output)));
            }
            _ => return Ok((rank, self.plan.scores.clone(), self.plan.scores.0.clone())),
        };
        let like = self.operand(of)?;
        let is_mask = matches!(part, Part::Mask | Part::ResidualMask);
        let rank = if is_mask {
            m[like].typ.shape().len()
        } else {
            rank
        };
        Ok((rank, dtype(&m[like].typ), held(m, dtypes, like)))
    }

    fn operand(&self, name: &str) -> Result<ValueId> {
        match self.operands.get(name) {
            Some(&operand) => Ok(operand),
            None => fail(format!("an attention without {name}")),
        }
    }

    /// One slot of a buffer.
    fn slot(&self, m: &mut Module, part: Part, slot: &Arg) -> Result<ValueId> {
        let Some(&buffer) = self.tiles.get(&part) else {
            return fail(format!("no buffer {}", part.name()));
        };
        let found = self.plan.tiles.iter().find(|tile| tile.part == part);
        if found.is_none_or(|tile| tile.slots == 1) {
            return Ok(buffer);
        }
        let mut sizes = m[buffer].typ.shape().to_vec();
        sizes[0] = 1;
        let mut offsets = vec![Arg::Int(0); sizes.len()];
        offsets[0] = slot.clone();
        let strides = vec![1; sizes.len()];
        m.subview(buffer, offsets, &sizes, &strides, &[0])
    }
    fn slots(&self, part: Part) -> i64 {
        let mut tiles = self.plan.tiles.iter();
        let tile = tiles.find(|tile| tile.part == part);
        tile.map_or(0, |tile| tile.slots)
    }

    /// The columns of a tile that a padded head has itself.
    fn own_columns(&self, m: &mut Module, tile: ValueId) -> Result<ValueId> {
        let last = m[tile].typ.shape().len() - 1;
        m.along(tile, last, &Arg::Int(0), self.head()?)
    }
    /// The running output or the last product, the columns a head has of them.
    fn context(&self, m: &mut Module, slot: &Arg) -> Result<ValueId> {
        let tile = self.slot(m, Part::Context, slot)?;
        self.own_columns(m, tile)
    }
}

/// The copies.
impl Nest<'_> {
    /// Where a block of so many rows starts in an operand, by its dims. `along`
    /// is the dim of the grid that counts the blocks.
    fn start(&self, m: &mut Module, at: &Place, along: usize, rows: i64) -> Result<Vec<Arg>> {
        let mut start = at[..self.batch()].to_vec();
        start.push(m.arith(ops::MULI, &at[along], &Arg::Int(rows))?);
        start.push(Arg::Int(0));
        Ok(start)
    }

    /// Loads the block of an operand that starts there. `swaps`: it lands with
    /// its last two dims swapped. `pads`: with this number behind the tensor's
    /// end.
    fn load(
        &self,
        m: &mut Module,
        name: &str,
        mut into: ValueId,
        mut start: Vec<Arg>,
        swaps: bool,
        pads: Option<i64>,
    ) -> Result<()> {
        let mut from = self.operand(name)?;
        let moves = &self.plan.operands[name].1;
        let rows = start.len() - 2;
        if moves.is_some() && self.group()? > 1 && name.starts_with("query") {
            // An operand that its loads move is addressed where it lies: with a
            // head for each query of a group.
            start = self.in_group(m, &start)?;
            let shape = m[into].typ.shape().to_vec();
            let own = self.head_rows()?;
            if shape[rows] > own {
                let heads = [shape[rows] / own, own, shape[rows + 1]];
                into = m.reshaped(into, &[&shape[..rows - 1], &heads].concat())?;
            }
        }
        let rank = start.len();
        let mut order: Vec<_> = (0..rank).collect();
        if swaps {
            order.swap(rank - 2, rank - 1);
        }
        let mut pad = pads.map(|number| (vec![0; rank], number as f64));
        if let Some(moves) = moves {
            let own = moves.order.map_or(order.clone(), |order| order.to_vec());
            let in_dram = |place: usize| own[place];
            let mut there = start.clone();
            start
                .into_iter()
                .enumerate()
                .for_each(|(dim, at)| there[in_dram(dim)] = at);
            start = there;
            if let Some(own) = &moves.pad {
                let mut before = vec![0; rank];
                let ahead = own.before.iter().enumerate();
                ahead.for_each(|(dim, &n)| before[in_dram(dim)] = n);
                pad = Some((before, own.fill));
            }
            order = order.into_iter().map(in_dram).collect();
            if let Some(window) = &moves.window {
                if pad.is_none() && window.step.iter().all(|&step| step == 1) {
                    for (start, first) in start.iter_mut().zip(window.start.iter()) {
                        *start = m.arith(ops::ADDI, start, &Arg::Int(first.at))?;
                    }
                } else {
                    let first = window.start.iter().map(|start| Arg::Int(start.at));
                    let first = first.collect();
                    from = m.subview(from, first, &window.count, &window.step, &[])?;
                }
            }
        }
        let mut how = vec![];
        if !order.is_sorted() {
            let order: Vec<_> = order.iter().map(|&dim| dim as i64).collect();
            how.push(("permutation", ints(&order)));
        }
        if let Some((before, fill)) = pad {
            how.push(("padding", ints(&before)));
            how.push(("value", Arg::Float(fill)));
        }
        m.load(from, into, start, how)
    }

    /// Where a block of rows of grouped queries starts in the tensor that has a
    /// head for each query.
    fn in_group(&self, m: &mut Module, start: &[Arg]) -> Result<Vec<Arg>> {
        let (rows, batch) = (Arg::Int(self.head_rows()?), self.batch());
        let head = m.arith(ops::DIVSI, &start[batch], &rows)?;
        let first = m.arith(ops::MULI, &start[batch - 1], &Arg::Int(self.group()?))?;
        let mut own = start.to_vec();
        own[batch - 1] = m.arith(ops::ADDI, &first, &head)?;
        own[batch] = m.arith(ops::REMSI, &start[batch], &rows)?;
        Ok(own)
    }

    /// Loads the block of query rows of a sweep.
    fn load_query(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        for (part, name) in [(Part::Query, "query"), (Part::QueryScale, "query_scale")] {
            if self.tiles.contains_key(&part) {
                let into = self.slot(m, part, slot)?;
                let start = self.start(m, at, self.batch(), self.plan.rows)?;
                let pads = self.pads(name)?.then_some(0);
                self.load(m, name, into, start, false, pads)?;
            }
        }
        Ok(())
    }

    /// Whether the tiles of an operand have a head, or its block scales,
    /// padded.
    fn pads(&self, name: &str) -> Result<bool> {
        let block = match name {
            // A value has a scale for each of its columns.
            "query_scale" | "key_scale" => self.block()?.unwrap_or(1),
            _ => 1,
        };
        let blocks = |head: i64| (head + block - 1) / block;
        Ok(blocks(self.head()?) != blocks(self.plan.head))
    }

    /// Loads a block of keys or values, or of their scales, into a tile.
    /// Swapped, the padded dim lands above rows that the load leaves as they
    /// are.
    fn load_factor(
        &self,
        m: &mut Module,
        (part, name): (Part, &str),
        slot: &Arg,
        start: Vec<Arg>,
        swaps: bool,
        zero: i64,
    ) -> Result<()> {
        let mut into = self.slot(m, part, slot)?;
        let pads = self.pads(name)?;
        if pads && swaps {
            let shape = self.shape_of(name)?;
            let own = shape[shape.len() - 1];
            let rows = m[into].typ.shape().len() - 2;
            into = m.along(into, rows, &Arg::Int(0), own)?;
        }
        self.load(
            m,
            name,
            into,
            start,
            swaps,
            (pads && !swaps).then_some(zero),
        )
    }

    /// Loads the block of keys of a step, and that of a mask that changes with
    /// it.
    fn load_key(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        let swaps = !self.plan.products[SCORES].by_dots;
        let along = self.batch() + 1;
        let start = self.start(m, at, along, self.plan.keys)?;
        let zero = self.plan.key_zero;
        self.load_factor(m, (Part::Key, "key"), slot, start.clone(), swaps, zero)?;
        if self.is_quantized() {
            self.load_factor(m, (Part::KeyScale, "key_scale"), slot, start, swaps, 0)?;
        }
        match self.loads_mask_once() {
            true => Ok(()),
            false => self.load_mask(m, slot, at),
        }
    }

    /// Loads the block of values of a step.
    fn load_value(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        let swaps = self.plan.products[CONTEXT].by_dots;
        let along = self.batch() + 1;
        let start = self.start(m, at, along, self.plan.keys)?;
        self.load_factor(m, (Part::Value, "value"), slot, start, swaps, 0)?;
        if let Some(block) = self.block()? {
            let start = self.start(m, at, along, self.plan.keys / block)?;
            self.load_factor(m, (Part::ValueScale, "value_scale"), slot, start, swaps, 0)?;
        }
        Ok(())
    }

    /// One block of the mask serves every step.
    fn loads_mask_once(&self) -> bool {
        self.slots(Part::Mask) == 1
    }

    /// Loads the block of the mask, if there is one, of a step.
    fn load_mask(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        if !self.tiles.contains_key(&Part::Mask) {
            return Ok(());
        }
        if self.plan.causal_mask.is_none() {
            let along = [self.batch(), self.batch() + 1];
            return self.load_mask_block(m, (Part::Mask, "attn_mask"), slot, at, along.to_vec());
        }
        // The table has a tile for each distance of a block of rows from a
        // block of keys.
        let row = self.row_in_head(m, &at[self.batch()])?;
        let end = m.arith(ops::ADDI, &row, &Arg::Int(self.plan.rows))?;
        let key = m.arith(ops::MULI, &at[self.batch() + 1], &Arg::Int(self.plan.keys))?;
        let ahead = m.arith(ops::SUBI, &end, &key)?;
        let distance = Arg::Int(gcd(self.plan.rows, self.plan.keys));
        let tile = m.arith(ops::DIVSI, &ahead, &distance)?;
        let tile = m.arith(ops::SUBI, &tile, &Arg::Int(1))?;
        let into = self.slot(m, Part::Mask, slot)?;
        let table = self.operand(CAUSAL_MASK)?;
        let mut start = vec![Arg::Int(0); m[table].typ.shape().len()];
        start[0] = tile;
        m.load(table, into, start, vec![])
    }

    /// Loads a block of a mask in DRAM. `along` are the dims of the grid whose
    /// steps go to other rows and keys of it. The heads of a group read one
    /// head of a mask that has no other, so a tile of several heads gets its
    /// rows several times.
    fn load_mask_block(
        &self,
        m: &mut Module,
        (part, name): (Part, &str),
        slot: &Arg,
        at: &Place,
        along: Vec<usize>,
    ) -> Result<()> {
        let mask = self.operand(name)?;
        let whole = m[mask].typ.shape().to_vec();
        let rows = whole.len() - 2;
        let is_shared = self.shares_mask()?;
        let own_rows = self.head_rows()?;
        let held = if is_shared {
            self.plan.rows.min(own_rows)
        } else {
            self.plan.rows
        };
        let into = self.slot(m, part, slot)?;
        let shape = m[into].typ.shape().to_vec();
        let mut start = vec![Arg::Int(0); whole.len()];
        for (dim, start) in start.iter_mut().enumerate() {
            // The mask may lack batch dims that the grid has.
            let step = match dim.checked_sub(rows) {
                None => self.batch() + dim - rows,
                Some(place) if along.len() > place => along[place],
                Some(_) => continue,
            };
            if whole[dim] == 1 || self.plan.grid[step] == 1 {
                continue;
            }
            let mut block = at[step].clone();
            if dim == rows && is_shared {
                let blocks = (own_rows / self.plan.rows).max(1);
                block = m.arith(ops::REMSI, &block, &Arg::Int(blocks))?;
            }
            let length = match dim {
                dim if dim < rows => 1,
                dim if dim == rows => held,
                dim => shape[dim],
            };
            *start = m.arith(ops::MULI, &block, &Arg::Int(length))?;
        }
        for first in (0..self.plan.rows).step_by(held as usize) {
            let into = m.along(into, rows, &Arg::Int(first), held)?;
            m.load(mask, into, start.clone(), vec![])?;
        }
        Ok(())
    }

    /// Whether the queries of a group read one head of the mask.
    fn shares_mask(&self) -> Result<bool> {
        let shape = self.shape_of("attn_mask")?;
        let heads = shape.iter().rev().nth(2).copied().unwrap_or(1);
        Ok(self.group()? > 1 && heads == 1)
    }

    /// Loads the residual of a sweep: its keys and values whole.
    fn load_residual(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        let into = self.slot(m, Part::ResidualQuery, slot)?;
        let start = self.start(m, at, self.batch(), self.plan.rows)?;
        let pads = self.pads("query_residual")?.then_some(0);
        self.load(m, "query_residual", into, start, false, pads)?;
        let mut whole = self.start(m, at, self.batch(), 1)?;
        whole[self.batch()] = Arg::Int(0);
        let swaps = !self.plan.products[RESIDUAL_SCORES].by_dots;
        let key = (Part::ResidualKey, "key_residual");
        self.load_factor(m, key, slot, whole.clone(), swaps, 0)?;
        let swaps = self.plan.products[RESIDUAL_CONTEXT].by_dots;
        let value = (Part::ResidualValue, "value_residual");
        self.load_factor(m, value, slot, whole, swaps, 0)?;
        let mask = (Part::ResidualMask, "residual_mask");
        self.load_mask_block(m, mask, slot, at, vec![self.batch()])
    }

    /// Clears the rows of the key's tiles behind a padded head. The codes there
    /// stand for zero, so what the query's padding holds does not count.
    fn clear_padding(&self, m: &mut Module) -> Result<()> {
        for (part, name, _) in PADDED {
            let Some(&zeros) = self.operands.get(&*format!("{name}_pad_rows")) else {
                continue;
            };
            for slot in 0..self.slots(part) {
                let into = self.slot(m, part, &Arg::Int(slot))?;
                let start = vec![Arg::Int(0); m[into].typ.shape().len()];
                m.load(zeros, into, start, vec![])?;
            }
        }
        Ok(())
    }

    /// Stores the output of the sweep at these indices.
    fn store(&self, m: &mut Module, at: &Place) -> Result<()> {
        let start = self.start(m, at, self.batch(), self.plan.rows)?;
        m.store(self.tiles[&Part::Output], self.output, start, vec![])
    }
}

/// An operand of an op in a dispatch.
enum Of {
    /// The tensor of a buffer.
    Tile(ValueId),
    /// The same with its last two dims swapped.
    Swapped(ValueId),
    /// What the op at this place of the dispatch gives.
    Made(usize),
    Fixed(Arg),
}
use Of::{Fixed, Made, Swapped, Tile as Read};

/// An op of a dispatch, its operands by place and by name.
type TileOp = (Target, Vec<Of>, Vec<(&'static str, Of)>);

/// The dispatches.
impl Nest<'_> {
    /// Runs ops on the vector unit, the last of which gives what goes into
    /// `into`.
    fn compute(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        tile_ops: Vec<(Target, Vec<Of>)>,
        into: ValueId,
    ) -> Result<()> {
        let tile_ops = tile_ops.into_iter();
        let tile_ops = tile_ops
            .map(|(op, operands)| (op, operands, vec![]))
            .collect();
        self.dispatch(m, metadata, None, tile_ops, &[into])
    }

    fn dispatch(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        product: Option<&Product>,
        mut tile_ops: Vec<TileOp>,
        outs: &[ValueId],
    ) -> Result<()> {
        let vector = Units {
            vector: true,
            ..Units::default()
        };
        let units = product.map_or(vector, |product| product.units);
        let mapping = product.and_then(|product| product.mapping.as_ref());
        let mut read = vec![];
        for (_, operands, named) in &mut tile_ops {
            for operand in operands
                .iter_mut()
                .chain(named.iter_mut().map(|(_, of)| of))
            {
                if let Swapped(tile) = *operand {
                    let rank = m[tile].typ.shape().len() as i64;
                    let mut order: Vec<_> = (0..rank).collect();
                    order.swap(rank as usize - 2, rank as usize - 1);
                    let name = format!("{}_swapped", m[tile].name);
                    let args = vec![Arg::Value(tile), ints(&order)];
                    *operand = Read(m.create_view(ops::PERMUTE, args, &name)?);
                }
                if let Read(tile) = *operand {
                    read.push(tile);
                }
            }
        }
        let one = |&tile: &ValueId| m[tile].typ.shape().iter().all(|&n| n == 1);
        if product.is_none() && read.iter().chain(outs).all(one) {
            return self.compute_on_cpu(m, tile_ops, outs[0]);
        }
        let run = match product {
            Some(product) => product.run.clone(),
            None => {
                // The tables that a unit is set up with are no tiles.
                let on_chip = |tile: &&ValueId| {
                    matches!(
                        m[**tile].typ,
                        Type::Memref {
                            space: Space::Scratchpad,
                            ..
                        }
                    )
                };
                let elements = |&tile: &ValueId| m[tile].typ.shape().iter().product::<i64>();
                let tiles = read.iter().chain(outs).filter(on_chip);
                let largest = tiles.map(elements).max().unwrap_or(0);
                let quantizes = tile_ops.iter().any(|(op, ..)| *op == ops::QUANTIZE_MX);
                let mut prices = self.plan.prices.iter();
                let price = prices.find(|(size, _)| *size == (largest, quantizes));
                let Some(&(_, price)) = price else {
                    return fail(format!("a pass over {largest} elements has no price"));
                };
                Run {
                    price,
                    slots: 1,
                    tile: vec![],
                    grid: vec![],
                }
            }
        };
        let run = Dispatch {
            hooks: self.hooks,
            units,
            mapping,
            scratch: vec![],
            run,
        };
        let last = tile_ops.len() - 1;
        run.write(m, metadata, read, outs, |m, metadata, tensors| {
            let mut made: Vec<Vec<Arg>> = vec![];
            for (place, (op, operands, named)) in tile_ops.into_iter().enumerate() {
                let value = |of: Of| match of {
                    Read(tile) | Swapped(tile) => tensors[&tile].clone(),
                    Made(place) => made[place][0].clone(),
                    Fixed(arg) => arg,
                };
                let args: Vec<_> = operands.into_iter().map(value).collect();
                let named = named
                    .into_iter()
                    .map(|(name, of)| (name.to_string(), value(of)));
                let named: IndexMap<_, _> = named.collect();
                let into = if place == last { outs } else { &[] };
                made.push(self.tile_op(m, metadata, op, args, named, into)?);
            }
            Ok(made.pop().unwrap_or_default())
        })
    }

    /// Makes an op on tensors. What goes `into` a buffer has its type, anything
    /// else the widest dtype of its operands.
    fn tile_op(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        op: Target,
        args: Vec<Arg>,
        named: IndexMap<String, Arg>,
        into: &[ValueId],
    ) -> Result<Vec<Arg>> {
        let mut types: Vec<_> = into.iter().map(|&v| m[v].typ.as_tensor()).collect();
        let mut keeps: Vec<_> = into.iter().map(|&v| held(m, &metadata.dtypes, v)).collect();
        if into.is_empty() {
            let arrays: Vec<_> = args.iter().filter_map(as_value).collect();
            let widest = arrays
                .iter()
                .map(|&v| held(m, &metadata.dtypes, v))
                .max_by_key(|name| width(name));
            let dtype = widest.unwrap_or_default();
            let shape = result_shape(m, op, &arrays);
            types.push(Type::Tensor {
                shape,
                dtype: Dtype(dtype.clone()),
            });
            keeps.push(dtype);
        }
        let name = op.to_string();
        let name = name.split('.').nth(1).unwrap_or(&name).to_string();
        let made = m.create_node(op, args, named, vec![], types, &name)?;
        let results = m[made].results.clone();
        for (&result, keeps) in results.iter().zip(keeps) {
            note(m, &mut metadata.dtypes, result, &keeps);
        }
        Ok(results.into_iter().map(Arg::Value).collect())
    }

    /// Has the CPU run ops on single elements, each into the buffer of the last
    /// one's result.
    fn compute_on_cpu(&self, m: &mut Module, tile_ops: Vec<TileOp>, into: ValueId) -> Result<()> {
        for (op, operands, _) in tile_ops {
            let args = operands.into_iter().map(|of| match of {
                Read(tile) | Swapped(tile) => Arg::Value(tile),
                Made(_) => Arg::Value(into),
                Fixed(arg) => arg,
            });
            m.compute_into(op, args.collect(), IndexMap::new(), &[into], "element")?;
        }
        Ok(())
    }

    /// Writes a product into a tile: at once, or row by row.
    fn multiply(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        nth: usize,
        factors: [ValueId; 2],
        scales: Option<[ValueId; 2]>,
        mask: Option<ValueId>,
        into: ValueId,
    ) -> Result<()> {
        let product = &self.plan.products[nth];
        if !product.by_rows {
            return self.multiply_tiles(m, metadata, nth, factors, scales, mask, into);
        }
        let rows = self.plan.rows;
        let row_of = |m: &mut Module, tile: ValueId, row: &Arg| {
            let shape = m[tile].typ.shape();
            let dim = shape.len() - 2;
            // A mask of one row serves them all.
            match shape[dim] {
                1 => Ok(tile),
                _ => m.along(tile, dim, row, 1),
            }
        };
        m.repeat((0, rows), vec![], |m, row, _| {
            let factors = [row_of(m, factors[0], row)?, factors[1]];
            let into = row_of(m, into, row)?;
            let mask = mask.map(|mask| row_of(m, mask, row)).transpose()?;
            self.multiply_tiles(m, metadata, nth, factors, scales, mask, into)?;
            Ok(vec![])
        })?;
        Ok(())
    }

    fn multiply_tiles(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        nth: usize,
        [left, right]: [ValueId; 2],
        scales: Option<[ValueId; 2]>,
        mask: Option<ValueId>,
        into: ValueId,
    ) -> Result<()> {
        let product = &self.plan.products[nth];
        let second = |tile| {
            if product.by_dots {
                Swapped(tile)
            } else {
                Read(tile)
            }
        };
        let mut tile_ops: Vec<TileOp> = vec![];
        let decoded = mask.zip(self.operands.get(MASK_SCALE));
        if let Some((mask, &scale)) = decoded {
            tile_ops.push((ops::DEQUANTIZE, vec![Read(mask), Read(scale)], vec![]));
        }
        let mut named = vec![];
        if let Some([left, right]) = scales {
            named.push(("input_scale", Read(left)));
            named.push(("weight_scale", second(right)));
            let block = self.block()?.unwrap_or(1);
            named.push(("block_size", Fixed(Arg::Int(block))));
            for name in ["input_code", "weight_code"] {
                named.extend(self.operands.get(name).map(|&code| (name, Read(code))));
            }
        }
        let op = if scales.is_some() {
            ops::MATMUL_MX
        } else {
            ops::MATMUL
        };
        tile_ops.push((op, vec![Read(left), second(right)], named));
        if [SCORES, RESIDUAL_SCORES].contains(&nth) {
            let made = Made(tile_ops.len() - 1);
            let scale = Fixed(Arg::Float(self.scale()?));
            tile_ops.push((ops::MUL_SCALAR, vec![made, scale], vec![]));
            if let Some(mask) = mask {
                let made = Made(tile_ops.len() - 1);
                let mask = if decoded.is_some() {
                    Made(0)
                } else {
                    Read(mask)
                };
                tile_ops.push((ops::ADD, vec![made, mask], vec![]));
            }
        }
        self.dispatch(m, metadata, Some(product), tile_ops, &[into])
    }

    /// What the scores are multiplied with.
    fn scale(&self) -> Result<f64> {
        let scale: Option<f64> = self.attention().arg("scale")?;
        Ok(scale.unwrap_or(1. / (self.head()? as f64).sqrt()))
    }

    /// The tiles of the scales of a product, if it is quantized.
    fn scales(
        &self,
        m: &mut Module,
        parts: [Part; 2],
        slots: [&Arg; 2],
    ) -> Result<Option<[ValueId; 2]>> {
        if !self.is_quantized() {
            return Ok(None);
        }
        let left = self.slot(m, parts[0], slots[0])?;
        Ok(Some([left, self.slot(m, parts[1], slots[1])?]))
    }

    /// Writes the scores of a block, masked where the mask may hide a key.
    fn score(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        step: &Step,
        hides: &Arg,
    ) -> Result<()> {
        let (sweep, slot) = (turn(m, &step.sweep)?, turn(m, &step.number)?);
        m.either(hides, |m, hides| {
            let query = self.slot(m, Part::Query, &sweep)?;
            let factors = [query, self.slot(m, Part::Key, &slot)?];
            let scales = [Part::QueryScale, Part::KeyScale];
            let scales = self.scales(m, scales, [&sweep, &slot])?;
            let mask = match hides && self.tiles.contains_key(&Part::Mask) {
                true if self.loads_mask_once() => Some(self.slot(m, Part::Mask, &ONLY)?),
                true => Some(self.slot(m, Part::Mask, &slot)?),
                false => None,
            };
            let into = self.slot(m, Part::Scores, &slot)?;
            self.multiply(m, metadata, SCORES, factors, scales, mask, into)
        })
    }

    /// Where the probabilities of a block are: in place of its scores unless
    /// they have another dtype.
    fn probabilities(&self) -> Part {
        match self.is_quantized() {
            true => Part::Probabilities,
            false => Part::Scores,
        }
    }

    /// Writes the context of the block of the step before `step`.
    fn attend(&self, m: &mut Module, metadata: &mut Metadata, step: &Arg) -> Result<()> {
        let before = m.arith(ops::SUBI, step, &Arg::Int(1))?;
        let (before, value) = (turn(m, &before)?, turn(m, step)?);
        let left = self.slot(m, self.probabilities(), &before)?;
        let factors = [left, self.slot(m, Part::Value, &value)?];
        let scales = [Part::ProbabilityScale, Part::ValueScale];
        let scales = self.scales(m, scales, [&before, &value])?;
        let into = self.slot(m, Part::Context, &PRODUCT)?;
        self.multiply(m, metadata, CONTEXT, factors, scales, None, into)
    }

    /// Writes the softmax of the scores of a step. The first of a sweep starts
    /// from the lowest maximum, and its sum from nothing.
    fn normalize(&self, m: &mut Module, metadata: &mut Metadata, step: &Step) -> Result<()> {
        let is_first = m.compare("eq", &step.block, &Arg::Int(0))?;
        let slot = turn(m, &step.number)?;
        let next = m.arith(ops::ADDI, &step.number, &Arg::Int(1))?;
        let other = turn(m, &next)?;
        let before = m.select(&is_first, &Arg::Int(FRESH), &slot)?;
        let sweep = turn(m, &step.sweep)?;
        let tiles = Softmax {
            scores: self.slot(m, Part::Scores, &slot)?,
            probabilities: self.slot(m, self.probabilities(), &slot)?,
            before: self.slot(m, Part::RunningMax, &before)?,
            after: self.slot(m, Part::RunningMax, &other)?,
            sum: self.slot(m, Part::RunningSum, &sweep)?,
            scale: match self.is_quantized() {
                true => Some(self.slot(m, Part::ProbabilityScale, &slot)?),
                false => None,
            },
        };
        self.softmax(m, metadata, &tiles, &is_first)
    }

    /// Writes the passes of a softmax. Quantized probabilities are summed as
    /// they are before.
    fn softmax(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        tiles: &Softmax,
        is_first: &Arg,
    ) -> Result<()> {
        let row = self.tiles[&Part::RowTemporary];
        let alpha = self.tiles[&Part::Alpha];
        let &Softmax {
            scores,
            probabilities,
            before,
            after,
            sum,
            scale,
        } = tiles;
        let fold = |op, from| {
            let keep = Fixed(Arg::Bool(true));
            vec![(op, vec![Read(from), Fixed(ints(&[-1])), keep])]
        };
        self.compute(m, metadata, fold(ops::AMAX, scores), row)?;
        // The larger of both, as `row + relu(before - row)`: exact when
        // `before` is the lowest number.
        let larger = vec![
            (ops::SUB, vec![Read(before), Read(row)]),
            (ops::RELU, vec![Made(0)]),
            (ops::ADD, vec![Read(row), Made(1)]),
        ];
        self.compute(m, metadata, larger, after)?;
        let raised = |a, b| {
            let sub = (ops::SUB, vec![Read(a), Read(b)]);
            vec![sub, (ops::EXP, vec![Made(0)])]
        };
        self.compute(m, metadata, raised(before, after), alpha)?;
        let exact = if scale.is_some() {
            scores
        } else {
            probabilities
        };
        self.compute(m, metadata, raised(scores, after), exact)?;
        m.either(is_first, |m, is_first| {
            if is_first {
                return self.compute(m, metadata, fold(ops::SUM, exact), sum);
            }
            self.compute(m, metadata, fold(ops::SUM, exact), row)?;
            let kept = (ops::MUL, vec![Read(alpha), Read(sum)]);
            let grown = vec![kept, (ops::ADD, vec![Made(0), Read(row)])];
            self.compute(m, metadata, grown, sum)
        })?;
        match scale {
            Some(scale) => self.quantize(m, metadata, exact, [scale, probabilities]),
            None => Ok(()),
        }
    }

    /// Quantizes probabilities as the query is, into tiles of their block
    /// scales and of their codes.
    fn quantize(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        from: ValueId,
        into: [ValueId; 2],
    ) -> Result<()> {
        let table = |name: &str| match self.operands.get(name) {
            Some(&table) => Read(table),
            None => Fixed(Arg::None),
        };
        let attention = self.attention();
        let given = |name: &str| Fixed(attention.kwargs.get(name).cloned().unwrap_or(Arg::None));
        let power_of_two = attention.arg::<bool>("force_scale_power_of_two")?;
        let operands = vec![
            Read(from),
            table("probs_qmap"),
            Fixed(ints(&[-1])),
            given("block_size"),
            given("probs_quant_max"),
            Fixed(Arg::Bool(power_of_two)),
            table("probs_scale_qmap"),
            table("probs_code"),
        ];
        let quantize = (ops::QUANTIZE_MX, operands, vec![]);
        self.dispatch(m, metadata, None, vec![quantize], &into)
    }

    /// Starts the running output with the first context of a sweep.
    fn start_output(&self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        let (output, product) = (self.context(m, &OUTPUT)?, self.context(m, &PRODUCT)?);
        let scaled = vec![(
            ops::MUL,
            vec![Read(self.tiles[&Part::Alpha]), Read(product)],
        )];
        self.compute(m, metadata, scaled, output)
    }

    /// Adds the last context to the running output, both for the maximum they
    /// had, and scales them to the new one.
    fn grow_output(&self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        let (output, product) = (self.context(m, &OUTPUT)?, self.context(m, &PRODUCT)?);
        let both = (ops::ADD, vec![Read(output), Read(product)]);
        let scaled = (ops::MUL, vec![Read(self.tiles[&Part::Alpha]), Made(0)]);
        self.compute(m, metadata, vec![both, scaled], output)
    }

    /// Ends a sweep: adds its last context to the output, then its residual,
    /// divides by the sum and leaves the result in the output's tile. `step` is
    /// the one behind its last. The output is in the slot `from` of the
    /// context: a sweep of one block has only the product, and `adds` nothing.
    fn end_sweep(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        sweep: &Arg,
        step: &Arg,
        from: Arg,
        adds: bool,
    ) -> Result<()> {
        let sweep = turn(m, sweep)?;
        let sum = self.slot(m, Part::RunningSum, &sweep)?;
        if adds {
            let (output, product) = (self.context(m, &OUTPUT)?, self.context(m, &PRODUCT)?);
            let both = vec![(ops::ADD, vec![Read(output), Read(product)])];
            self.compute(m, metadata, both, output)?;
        }
        let mut output = self.context(m, &from)?;
        if self.operands.contains_key("key_residual") {
            let step = turn(m, step)?;
            let before = self.slot(m, Part::RunningMax, &step)?;
            output = self.add_residual(m, metadata, &sweep, before, sum, output)?;
        }
        let into = self.tiles[&Part::Output];
        let mut finished = vec![(ops::DIV, vec![Read(output), Read(sum)])];
        let dtype = held(m, &metadata.dtypes, into);
        if dtype != self.plan.scores.0 {
            finished.push((ops::CAST, vec![Made(0), Fixed(Arg::Dtype(Dtype(dtype)))]));
        }
        self.compute(m, metadata, finished, into)
    }

    /// Adds the residual of a sweep, whose tiles are not quantized, to its
    /// output. Returns where the output is then.
    fn add_residual(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        sweep: &Arg,
        before: ValueId,
        sum: ValueId,
        output: ValueId,
    ) -> Result<ValueId> {
        let mut pick = |part| self.slot(m, part, sweep);
        let queries = [pick(Part::ResidualQuery)?, pick(Part::ResidualKey)?];
        let (mask, value) = (pick(Part::ResidualMask)?, pick(Part::ResidualValue)?);
        let scores = self.tiles[&Part::ResidualScores];
        let own = self.tiles.get(&Part::ResidualProbabilities);
        let tiles = Softmax {
            scores,
            probabilities: own.copied().unwrap_or(scores),
            before,
            after: self.tiles[&Part::ResidualMax],
            sum,
            scale: None,
        };
        let product = self.tiles[&Part::ResidualContext];
        self.multiply(
            m,
            metadata,
            RESIDUAL_SCORES,
            queries,
            None,
            Some(mask),
            scores,
        )?;
        self.softmax(m, metadata, &tiles, &Arg::Bool(false))?;
        let factors = [tiles.probabilities, value];
        self.multiply(m, metadata, RESIDUAL_CONTEXT, factors, None, None, product)?;
        let product = self.own_columns(m, product)?;
        let scaled = (ops::MUL, vec![Read(self.tiles[&Part::Alpha]), Read(output)]);
        let both = vec![scaled, (ops::ADD, vec![Made(0), Read(product)])];
        let into = self.context(m, &OUTPUT)?;
        self.compute(m, metadata, both, into)?;
        Ok(into)
    }
}

/// The slot of two that a step or a sweep has.
fn turn(m: &mut Module, step: &Arg) -> Result<Arg> {
    m.arith(ops::REMSI, step, &Arg::Int(2))
}

/// The shape of what an op makes that no buffer takes: a product, or one
/// element by element.
fn result_shape(m: &Module, op: Target, operands: &[ValueId]) -> Vec<i64> {
    let shapes: Vec<_> = operands.iter().map(|&v| m[v].typ.shape()).collect();
    let mut shape = shapes[0].to_vec();
    if [ops::MATMUL, ops::MATMUL_MX].contains(&op) {
        let columns = shape.len() - 1;
        shape[columns] = shapes[1][shapes[1].len() - 1];
        return shape;
    }
    for other in &shapes[1..] {
        let added = other.len().saturating_sub(shape.len());
        shape.splice(0..0, vec![1; added]);
        for (own, &other) in shape.iter_mut().rev().zip(other.iter().rev()) {
            *own = other.max(*own);
        }
    }
    shape
}

fn as_value(arg: &Arg) -> Option<ValueId> {
    match arg {
        Arg::Value(value) => Some(*value),
        _ => None,
    }
}

/// The number that a masked score gets and a running maximum starts from. It
/// leaves room for a score to be added to it.
fn lowest(scores: &Dtype) -> f64 {
    let fill = (-0.7 * f64::from(f32::MAX)) as f32;
    match &*scores.0 {
        "float16" => -65504.,
        // Its upper half, to nearest: the bits below count from one half on.
        "bfloat16" => f32::from_bits((fill.to_bits() + (1 << 15)) >> 16 << 16).into(),
        _ => fill.into(),
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    match b {
        0 => a,
        b => gcd(b, a % b),
    }
}
