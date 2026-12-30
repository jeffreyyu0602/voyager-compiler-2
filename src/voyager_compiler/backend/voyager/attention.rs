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
use crate::codegen::bufferize::attention::{
    Gemm, Walk, CONTEXT, RESIDUAL_CONTEXT, RESIDUAL_SCORES, SCORES,
};
use crate::codegen::bufferize::create::ints;
use crate::codegen::bufferize::dispatch::{dtype, held, note, width, Dispatch};
use crate::codegen::bufferize::parts::buffer_type;
use crate::codegen::bufferize::{Dtypes, Lowering, Metadata, Run};
use crate::codegen::ir::matrix::place;
use crate::codegen::ir::module::{
    fail, Arg, Contents, Dtype, Module, Result, Space, Type, ValueId,
};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::plan::Part;
use indexmap::IndexMap;
use std::collections::HashMap;

mod backward;

/// The slot of the running maximum that no step writes: what a sweep starts
/// from.
const FRESH: i64 = 2;
/// The slots of the context: the running output, and the last GEMM's result.
const OUTPUT: Arg = Arg::Int(0);
const GEMM: Arg = Arg::Int(1);
const ONLY: Arg = Arg::Int(0);

/// The tiles whose rows behind a padded head are cleared, the operand they hold
/// and the GEMM that reads them.
const PADDED: [(Part, &str, usize); 3] = [
    (Part::Key, "key", SCORES),
    (Part::KeyScale, "key_scale", SCORES),
    (Part::ResidualKey, "key_residual", RESIDUAL_SCORES),
];

/// The operands that have a row for each query: the heads of a group are more rows of them.
const BY_ROWS: [&str; 13] = [
    "query",
    "query_scale",
    "query_residual",
    "grad",
    "output",
    "row_max",
    "row_sum",
    "query_by_rows",
    "query_by_rows_scale",
    "grad_by_features",
    "grad_by_features_scale",
    "grad_by_rows",
    "grad_by_rows_scale",
];

/// The tensors a nest brings along: the tiles of a causal mask, the scale of
/// one that holds bits, and what a running maximum starts from.
const CAUSAL_MASK: &str = "causal_mask";
const MASK_SCALE: &str = "mask_scale";
const LEAST: &str = "max_fill";

pub struct Nest<'a> {
    /// Of the kernel.
    pub name: &'a str,
    pub walk: Walk<'a>,
    pub lowering: &'a dyn Lowering,
    /// The buffer of each operand, by the name of the argument, and of each
    /// tensor the nest brings along.
    pub operands: HashMap<String, ValueId>,
    /// Where the output goes.
    pub output: ValueId,
    /// Where its further results go: the maximum and the sum of each row, of an attention
    /// that keeps them; the gradients of key and value, of a backward.
    pub further: Vec<ValueId>,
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
    /// The tile that holds the one ahead, with room for the block's own beside it.
    beside: ValueId,
    sum: ValueId,
    /// The block scales of quantized probabilities.
    scale: Option<ValueId>,
}

impl Nest<'_> {
    /// Writes the nest at the insert point.
    pub fn write(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.allocate(m, metadata)?;
        let steps = self.walk.steps()?;
        let zero = Arg::Int(0);
        let first = Step {
            number: zero.clone(),
            sweep: zero.clone(),
            block: zero.clone(),
        };
        let place = self.place(m, &first.sweep, &first.block)?;
        self.clear_padding(m)?;
        self.load_query(m, &zero, &place)?;
        if self.walk.loads_mask_once() {
            self.load_mask(m, &zero, &place)?;
        }
        if self.loads_keys_ahead() {
            self.load_key(m, &zero, &place)?;
        }
        self.load_changing_mask(m, &zero, &place)?;
        let second = self.step(m, metadata, &first, &zero, steps)?;
        let last = m.repeat((1, steps), second, |m, number, carried| {
            let [sweep, block] = [carried[0].clone(), carried[1].clone()];
            let step = Step {
                number: number.clone(),
                sweep,
                block,
            };
            // Only values that stay on chip are found by the block of the step before.
            let before = carried.get(2).unwrap_or(&zero);
            self.step(m, metadata, &step, before, steps)
        })?;
        // The last sweep ends with the last step.
        let step = Arg::Int(steps);
        let sweep = Arg::Int(self.walk.sweeps().iter().product::<i64>() - 1);
        self.attend(m, metadata, &step, last.get(2).unwrap_or(&zero))?;
        let had_more = self.has_more(m, &sweep)?;
        let from = if had_more == Arg::Bool(true) {
            OUTPUT
        } else {
            GEMM
        };
        // A sweep of one block has its output in the GEMM's result: what is added to
        // the running output is then not read.
        self.end_sweep(m, metadata, &sweep, &step, from, true)?;
        let place = self.place(m, &sweep, &zero)?;
        self.store(m, &place)?;
        self.store_statistics(m, metadata, &place, &sweep, &step)
    }

    /// A step. `before` is the block of keys of the step before it. Returns the sweep
    /// and the block of keys of the next one and, if the values stay on chip, its own
    /// block.
    fn step(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        step: &Step,
        before: &Arg,
        steps: i64,
    ) -> Result<Vec<Arg>> {
        let (zero, one) = (Arg::Int(0), Arg::Int(1));
        let now = self.place(m, &step.sweep, &step.block)?;
        let last = self.last_seen(m, &now[self.walk.batch()])?;
        let ends = m.compare("eq", &step.block, &last)?;
        let next_sweep = m.arith(ops::ADDI, &step.sweep, &one)?;
        let next_sweep = m.select(&ends, &next_sweep, &step.sweep)?;
        let next_block = m.arith(ops::ADDI, &step.block, &one)?;
        let next_block = m.select(&ends, &zero, &next_block)?;
        let next_step = m.arith(ops::ADDI, &step.number, &one)?;
        let next_slot = turn(m, &next_step)?;
        let is_more = m.compare("slt", &next_step, &Arg::Int(steps))?;
        let plan = self.walk.plan;
        m.when(&is_more, |m| {
            let next = self.place(m, &next_sweep, &next_block)?;
            if self.loads_keys_ahead() {
                let slot = slot_of(plan.holds_keys, &next_slot, &next_block);
                let is_due = self.is_due(m, plan.holds_keys, &next)?;
                m.when(&is_due, |m| self.load_key(m, &slot, &next))?;
            }
            self.load_changing_mask(m, &next_slot, &next)
        })?;
        if !self.loads_keys_ahead() {
            let is_due = self.is_due(m, true, &now)?;
            m.when(&is_due, |m| self.load_key(m, &step.block, &now))?;
        }
        // Values that stay on chip in one block wait for the context of the step
        // before, which reads the slot they go to.
        let values_wait = plan.holds_keys && self.walk.blocks_of_keys() == 1;
        let load_value = |m: &mut Module| {
            let slot = slot_of(plan.holds_keys, &next_slot, &step.block);
            let is_due = self.is_due(m, plan.holds_keys, &now)?;
            m.when(&is_due, |m| self.load_value(m, &slot, &now))
        };
        let starts_another = m.arith(ops::ANDI, &ends, &is_more)?;
        let load_next_query = |m: &mut Module| {
            m.when(&starts_another, |m| {
                let next = self.place(m, &next_sweep, &next_block)?;
                let slot = turn(m, &next_sweep)?;
                self.load_query(m, &slot, &next)
            })
        };
        let is_first = step.number == zero;
        if !is_first && !values_wait {
            load_value(m)?;
        }
        load_next_query(m)?;
        let sweep_slot = turn(m, &step.sweep)?;
        if self.operands.contains_key("key_residual") {
            m.when(&ends, |m| self.load_residual(m, &sweep_slot, &now))?;
        }
        if is_first {
            load_value(m)?;
        }

        let hides = self.hides(m, &now)?;
        self.score(m, metadata, step, &hides)?;
        if !is_first {
            self.attend(m, metadata, &step.number, before)?;
            if values_wait {
                load_value(m)?;
            }
        }
        self.normalize(m, metadata, step)?;
        let mut carried = vec![next_sweep, next_block];
        if plan.holds_keys {
            carried.push(step.block.clone());
        }
        if is_first {
            return Ok(carried);
        }
        let starts = m.compare("eq", &step.block, &zero)?;
        m.when(&starts, |m| {
            let before = m.arith(ops::SUBI, &step.sweep, &one)?;
            let place = self.place(m, &before, &zero)?;
            let had_more = self.has_more(m, &before)?;
            let mut end = |m: &mut Module, from: Arg, adds: bool| {
                self.end_sweep(m, metadata, &before, &step.number, from, adds)?;
                self.store(m, &place)?;
                self.store_statistics(m, metadata, &place, &before, &step.number)
            };
            m.either(&had_more, |m, holds| match holds {
                true => end(m, OUTPUT, true),
                false => end(m, GEMM, false),
            })
        })?;
        let is_second = m.compare("eq", &step.block, &one)?;
        m.when(&is_second, |m| self.start_output(m, metadata))?;
        let is_later = m.compare("sgt", &step.block, &one)?;
        m.when(&is_later, |m| self.grow_output(m, metadata))?;
        Ok(carried)
    }

    /// Whether a step loads its block of keys or of values: always, or, if a head's stay
    /// on chip, for the first rows of the head that see the block.
    fn is_due(&self, m: &mut Module, held: bool, at: &Place) -> Result<Arg> {
        if !held {
            return Ok(Arg::Bool(true));
        }
        let rows_of = self.walk.batch();
        let first = match self.walk.plan.causal_mask {
            Some(_) => {
                let key = m.arith(ops::MULI, &at[rows_of + 1], &Arg::Int(self.walk.plan.keys))?;
                m.arith(ops::DIVSI, &key, &Arg::Int(self.walk.plan.rows))?
            }
            None => Arg::Int(0),
        };
        m.compare("eq", &at[rows_of], &first)
    }

    /// Whether a step loads the keys of the next one beside its passes. Not into the slot
    /// that it reads itself: keys that stay on chip in one block are loaded by the first
    /// step of their head.
    fn loads_keys_ahead(&self) -> bool {
        !self.walk.plan.holds_keys || self.walk.blocks_of_keys() > 1
    }
}

/// The sizes of the walk.
impl Nest<'_> {
    fn place(&self, m: &mut Module, sweep: &Arg, block: &Arg) -> Result<Place> {
        let mut place = m.delinearize(sweep, self.walk.sweeps())?;
        place.push(block.clone());
        Ok(place)
    }

    /// Where a block of rows starts in its head.
    fn row_in_head(&self, m: &mut Module, block: &Arg) -> Result<Arg> {
        let row = m.arith(ops::MULI, block, &Arg::Int(self.walk.plan.rows))?;
        m.arith(ops::REMSI, &row, &Arg::Int(self.walk.head_rows()?))
    }

    /// The last block of keys that a block of rows sees.
    fn last_seen(&self, m: &mut Module, block: &Arg) -> Result<Arg> {
        if self.walk.plan.causal_mask.is_none() {
            return Ok(Arg::Int(self.walk.blocks_of_keys() - 1));
        }
        let row = self.row_in_head(m, block)?;
        let last = m.arith(ops::ADDI, &row, &Arg::Int(self.walk.plan.rows - 1))?;
        m.arith(ops::DIVSI, &last, &Arg::Int(self.walk.plan.keys))
    }
    /// Whether a sweep has a block of keys behind its first.
    fn has_more(&self, m: &mut Module, sweep: &Arg) -> Result<Arg> {
        let place = m.delinearize(sweep, self.walk.sweeps())?;
        let last = self.last_seen(m, &place[self.walk.batch()])?;
        m.compare("sgt", &last, &Arg::Int(0))
    }

    /// Whether the mask may hide a key of this block from one of its rows.
    fn hides(&self, m: &mut Module, at: &Place) -> Result<Arg> {
        if self.walk.plan.causal_mask.is_none() {
            return Ok(Arg::Bool(true));
        }
        let row = self.row_in_head(m, &at[self.walk.batch()])?;
        let first = m.arith(
            ops::MULI,
            &at[self.walk.batch() + 1],
            &Arg::Int(self.walk.plan.keys),
        )?;
        let last = m.arith(ops::ADDI, &first, &Arg::Int(self.walk.plan.keys - 1))?;
        m.compare("slt", &row, &last)
    }
}

/// The buffers.
impl Nest<'_> {
    /// Writes the tiles, the tensors the nest brings along, and the maximum
    /// that a sweep starts from.
    fn allocate(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.allocate_tiles(m, metadata)?;
        for (part, name, nth) in PADDED {
            if self.operands.contains_key(name)
                && self.walk.pads(name)?
                && !self.walk.plan.gemms[nth].by_dots()
            {
                let tile = self.slot(m, part, &ONLY)?;
                let zero = if part == Part::Key {
                    self.walk.plan.key_zero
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
        let least = Contents::Fill(least(&self.walk.plan.scores));
        let typ = m[into].typ.clone();
        let scores = self.walk.plan.scores.0.clone();
        let least = self.bring(m, metadata, LEAST, &typ, &scores, least)?;
        m.load(least, into, start, vec![])
    }

    /// Writes the tiles and the tensors that the nest brings along for a mask.
    fn allocate_tiles(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.fold_groups(m)?;
        self.bring_mask(m, metadata)?;
        for tile in &self.walk.plan.tiles {
            let (rank, dtype, keeps) = self.kept_as(m, &metadata.dtypes, tile.part)?;
            let shape = [&vec![1; rank - 2][..], &self.walk.tile_size(tile.part)?].concat();
            let (space, name) = (Space::Scratchpad, tile.part.name());
            let made = m.alloc(&shape, &dtype, space, tile.slots, name)?;
            note(m, &mut metadata.dtypes, made, &keeps);
            if let Some(bank) = tile.bank {
                metadata.banks.insert(m[made].name.clone(), bank);
            }
            self.tiles.insert(tile.part, made);
        }
        Ok(())
    }

    /// Adds the tiles of a causal mask to the operands: one for each distance
    /// between the first row of a block of the query and the first key of a
    /// block. A mask of bits has the number they stand for as its scale.
    fn bring_mask(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        let Some(dtype) = self.walk.plan.causal_mask.clone() else {
            return Ok(());
        };
        let (rows, keys, scores) = (
            self.walk.plan.rows,
            self.walk.plan.keys,
            self.walk.plan.scores.clone(),
        );
        let more_keys = gcd(rows, keys);
        let is_bits = dtype != scores;
        let hidden = if is_bits { -1. } else { lowest(&scores) };
        // A backward has its scores, and so its mask, as `[keys, rows]`.
        let is_swapped = self.walk.is_backward();
        let mask = Contents::CausalMask {
            hidden,
            more_keys,
            is_swapped,
        };
        // The distances take the place of a batch dim, or stand ahead.
        let batch = vec![1; self.walk.batch().saturating_sub(1)];
        let tiles = self.walk.head_rows()? / more_keys;
        let tile = if is_swapped {
            [keys, rows]
        } else {
            [rows, keys]
        };
        let shape = [&[tiles], &batch[..], &tile[..]].concat();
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
        let group = self.walk.group()?;
        if group == 1 {
            return Ok(());
        }
        let moves = |name: &str| {
            let operand = self.walk.plan.operands.get(name);
            operand.is_some_and(|(_, moves)| moves.is_some())
        };
        let mut folded = vec![];
        for name in BY_ROWS {
            folded.extend((self.operands.contains_key(name) && !moves(name)).then_some(name));
        }
        for name in ["attn_mask", "residual_mask"] {
            if self.operands.contains_key(name) && !self.walk.shares_mask()? {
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
        // The gradients of key and value have the heads of those.
        if !self.walk.is_backward() {
            for kept in &mut self.further {
                *kept = fold(m, *kept)?;
            }
        }
        for name in folded {
            let buffer = fold(m, self.operands[name])?;
            self.operands.insert(name.into(), buffer);
        }
        Ok(())
    }

    /// How many dims a tile has, its dtype, and the one PyTorch holds it in:
    /// those of the operand it holds a block of, or is quantized as.
    fn kept_as(&self, m: &Module, dtypes: &Dtypes, part: Part) -> Result<(usize, Dtype, String)> {
        let rank = self.walk.plan.grid.len();
        if part == Part::Output {
            let output = self.output;
            return Ok((rank, dtype(&m[output].typ), held(m, dtypes, output)));
        }
        let result = match part {
            Part::Statistics | Part::KeyGradient => Some(self.further[0]),
            Part::QueryGradient => Some(self.output),
            Part::ValueGradient => Some(self.further[1]),
            _ => None,
        };
        if let Some(result) = result {
            return Ok((rank, dtype(&m[result].typ), held(m, dtypes, result)));
        }
        if part == Part::Mask && self.walk.plan.causal_mask.is_some() {
            // Its table may have a dim more than its tile.
            let table = self.operand(CAUSAL_MASK)?;
            return Ok((rank, dtype(&m[table].typ), held(m, dtypes, table)));
        }
        let Some(of) = self.walk.operand_of(part) else {
            let scores = &self.walk.plan.scores;
            return Ok((rank, scores.clone(), scores.0.clone()));
        };
        let like = self.operand(of)?;
        let quantized_here = [
            Part::Probabilities,
            Part::ProbabilityScale,
            Part::ProbabilityCodes,
            Part::ErrorByRows,
            Part::ErrorByRowsScale,
            Part::ErrorByKeys,
            Part::ErrorByKeysScale,
        ];
        if self.walk.is_quantized() && quantized_here.contains(&part) {
            // Quantized from the scores.
            return Ok((rank, dtype(&m[like].typ), self.walk.plan.scores.0.clone()));
        }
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

    /// The running maximum of a slot: the first half of its tile. The other half takes
    /// the maximum of a block beside it.
    fn maximum(&self, m: &mut Module, slot: &Arg) -> Result<ValueId> {
        let tile = self.slot(m, Part::RunningMax, slot)?;
        let values = self.walk.row_values();
        if values == 1 {
            return Ok(tile);
        }
        let rows = m[tile].typ.shape().len() - 2;
        m.along(tile, rows, &Arg::Int(0), values)
    }

    /// One slot of a buffer.
    fn slot(&self, m: &mut Module, part: Part, slot: &Arg) -> Result<ValueId> {
        let Some(&buffer) = self.tiles.get(&part) else {
            return fail(format!("no buffer {}", part.name()));
        };
        let found = self.walk.plan.tiles.iter().find(|tile| tile.part == part);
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
    /// The columns of a tile that a padded head of the value has itself.
    fn own_columns(&self, m: &mut Module, tile: ValueId) -> Result<ValueId> {
        let last = m[tile].typ.shape().len() - 1;
        m.along(tile, last, &Arg::Int(0), self.walk.columns()?)
    }
    /// The values that the rows have themselves in a tile of whole vectors.
    fn own_rows(&self, m: &mut Module, tile: ValueId) -> Result<ValueId> {
        let first = m[tile].typ.shape().len() - 2;
        m.along(tile, first, &Arg::Int(0), self.walk.plan.rows)
    }
    /// The running output or the last GEMM's result.
    fn context(&self, m: &mut Module, slot: &Arg) -> Result<ValueId> {
        self.slot(m, Part::Context, slot)
    }
}

/// The copies.
impl Nest<'_> {
    /// Where a block of so many rows starts in an operand, by its dims. `along`
    /// is the dim of the grid that counts the blocks.
    fn start(&self, m: &mut Module, at: &Place, along: usize, rows: i64) -> Result<Vec<Arg>> {
        let mut start = at[..self.walk.batch()].to_vec();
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
        let moves = &self.walk.plan.operands[name].1;
        let rows = start.len() - 2;
        if moves.is_some() && self.walk.group()? > 1 && BY_ROWS.contains(&name) {
            // An operand that its loads move is addressed where it lies: with a
            // head for each query of a group.
            start = self.in_group(m, &start)?;
            let shape = m[into].typ.shape().to_vec();
            let own = self.walk.head_rows()?;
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
            if let Some(shape) = &moves.seen_as {
                from = m.reshaped(from, shape)?;
            }
            let own = moves.order.map_or((0..rank).collect(), |own| own.to_vec());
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
        let (rows, batch) = (Arg::Int(self.walk.head_rows()?), self.walk.batch());
        let head = m.arith(ops::DIVSI, &start[batch], &rows)?;
        let first = m.arith(ops::MULI, &start[batch - 1], &Arg::Int(self.walk.group()?))?;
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
                let start = self.start(m, at, self.walk.batch(), self.walk.plan.rows)?;
                let pads = self.walk.pads(name)?.then_some(0);
                self.load(m, name, into, start, false, pads)?;
            }
        }
        Ok(())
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
        let pads = self.walk.pads(name)?;
        if pads && swaps {
            let shape = self.walk.shape_of(name)?;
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

    /// Loads the block of keys of a step.
    fn load_key(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        let swaps = !self.walk.plan.gemms[SCORES].by_dots();
        let along = self.walk.batch() + 1;
        let start = self.start(m, at, along, self.walk.plan.keys)?;
        let zero = self.walk.plan.key_zero;
        self.load_factor(m, (Part::Key, "key"), slot, start.clone(), swaps, zero)?;
        if self.walk.is_quantized() {
            self.load_factor(m, (Part::KeyScale, "key_scale"), slot, start, swaps, 0)?;
        }
        Ok(())
    }

    /// Loads the block of a mask that changes with the step, if it hides a key there: no
    /// pass reads the mask of a block that hides nothing.
    fn load_changing_mask(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        if self.walk.loads_mask_once() {
            return Ok(());
        }
        let hides = self.hides(m, at)?;
        m.when(&hides, |m| self.load_mask(m, slot, at))
    }

    /// Loads the block of values of a step.
    fn load_value(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        let swaps = self.walk.plan.gemms[CONTEXT].by_dots();
        let along = self.walk.batch() + 1;
        let start = self.start(m, at, along, self.walk.plan.keys)?;
        self.load_factor(m, (Part::Value, "value"), slot, start, swaps, 0)?;
        if let Some(block) = self.walk.block()? {
            let start = self.start(m, at, along, self.walk.plan.keys / block)?;
            self.load_factor(m, (Part::ValueScale, "value_scale"), slot, start, swaps, 0)?;
        }
        Ok(())
    }

    /// Loads the block of the mask, if there is one, of a step.
    fn load_mask(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        if !self.tiles.contains_key(&Part::Mask) {
            return Ok(());
        }
        if self.walk.plan.causal_mask.is_none() {
            let along = [self.walk.batch(), self.walk.batch() + 1];
            return self.load_mask_block(m, (Part::Mask, "attn_mask"), slot, at, along.to_vec());
        }
        // The table has a tile for each distance of a block of rows from a
        // block of keys.
        let row = self.row_in_head(m, &at[self.walk.batch()])?;
        let end = m.arith(ops::ADDI, &row, &Arg::Int(self.walk.plan.rows))?;
        let key = m.arith(
            ops::MULI,
            &at[self.walk.batch() + 1],
            &Arg::Int(self.walk.plan.keys),
        )?;
        let ahead = m.arith(ops::SUBI, &end, &key)?;
        let distance = Arg::Int(gcd(self.walk.plan.rows, self.walk.plan.keys));
        let tile = m.arith(ops::DIVSI, &ahead, &distance)?;
        let tile = m.arith(ops::SUBI, &tile, &Arg::Int(1))?;
        let into = self.slot(m, Part::Mask, slot)?;
        let mut table = self.operand(CAUSAL_MASK)?;
        let mut start = vec![Arg::Int(0); m[into].typ.shape().len()];
        if self.walk.batch() == 0 {
            let mut sizes = m[table].typ.shape().to_vec();
            let mut from = vec![Arg::Int(0); sizes.len()];
            (sizes[0], from[0]) = (1, tile);
            table = m.subview(table, from, &sizes, &vec![1; sizes.len()], &[0])?;
        } else {
            start[0] = tile;
        }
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
        let is_shared = self.walk.shares_mask()?;
        let own_rows = self.walk.head_rows()?;
        let into = self.slot(m, part, slot)?;
        // A backward has the keys of its tile ahead of the rows: the load swaps them.
        let swaps = self.walk.is_backward();
        let mut shape = m[into].typ.shape().to_vec();
        let mut how = vec![];
        if swaps {
            shape.swap(rows, rows + 1);
            let mut order: Vec<i64> = (0..shape.len() as i64).collect();
            order.swap(rows, rows + 1);
            how.push(("permutation", ints(&order)));
        }
        let held = if is_shared {
            shape[rows].min(own_rows)
        } else {
            shape[rows]
        };
        let mut start = vec![Arg::Int(0); whole.len()];
        for (dim, start) in start.iter_mut().enumerate() {
            // The mask may lack batch dims that the grid has.
            let step = match dim.checked_sub(rows) {
                None => self.walk.batch() + dim - rows,
                Some(place) if along.len() > place => along[place],
                Some(_) => continue,
            };
            if whole[dim] == 1 || self.walk.plan.grid[step] == 1 {
                continue;
            }
            let mut block = at[step].clone();
            if dim == rows && is_shared {
                let blocks = (own_rows / self.walk.plan.rows).max(1);
                block = m.arith(ops::REMSI, &block, &Arg::Int(blocks))?;
            }
            let length = match dim {
                dim if dim < rows => 1,
                dim if dim == rows => held,
                dim => shape[dim],
            };
            *start = m.arith(ops::MULI, &block, &Arg::Int(length))?;
        }
        for first in (0..shape[rows]).step_by(held as usize) {
            let into = m.along(into, rows + usize::from(swaps), &Arg::Int(first), held)?;
            m.load(mask, into, start.clone(), how.clone())?;
        }
        Ok(())
    }

    /// Loads the residual of a sweep: its keys and values whole.
    fn load_residual(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        let into = self.slot(m, Part::ResidualQuery, slot)?;
        let start = self.start(m, at, self.walk.batch(), self.walk.plan.rows)?;
        let pads = self.walk.pads("query_residual")?.then_some(0);
        self.load(m, "query_residual", into, start, false, pads)?;
        let mut whole = self.start(m, at, self.walk.batch(), 1)?;
        whole[self.walk.batch()] = Arg::Int(0);
        let swaps = !self.walk.plan.gemms[RESIDUAL_SCORES].by_dots();
        let key = (Part::ResidualKey, "key_residual");
        self.load_factor(m, key, slot, whole.clone(), swaps, 0)?;
        let swaps = self.walk.plan.gemms[RESIDUAL_CONTEXT].by_dots();
        let value = (Part::ResidualValue, "value_residual");
        self.load_factor(m, value, slot, whole, swaps, 0)?;
        let mask = (Part::ResidualMask, "residual_mask");
        self.load_mask_block(m, mask, slot, at, vec![self.walk.batch()])
    }

    /// Clears the rows of the key's tiles behind a padded head. The codes there
    /// stand for zero, so what the query's padding holds does not count.
    fn clear_padding(&self, m: &mut Module) -> Result<()> {
        for (part, name, _) in PADDED {
            let Some(&zeros) = self.operands.get(&*format!("{name}_pad_rows")) else {
                continue;
            };
            for slot in 0..self.walk.slots(part) {
                let into = self.slot(m, part, &Arg::Int(slot))?;
                let start = vec![Arg::Int(0); m[into].typ.shape().len()];
                m.load(zeros, into, start, vec![])?;
            }
        }
        Ok(())
    }

    /// Stores the output of the sweep at these indices.
    fn store(&self, m: &mut Module, at: &Place) -> Result<()> {
        let start = self.start(m, at, self.walk.batch(), self.walk.plan.rows)?;
        let output = self.own_columns(m, self.tiles[&Part::Output])?;
        m.store(output, self.output, start, vec![])
    }

    /// Stores the maximum and the sum of the rows of a sweep, for the backward of the
    /// attention: from where the softmax left them or, in another dtype, behind a cast.
    /// `step` is the one behind the sweep's last.
    fn store_statistics(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        at: &Place,
        sweep: &Arg,
        step: &Arg,
    ) -> Result<()> {
        if self.further.is_empty() {
            return Ok(());
        }
        let (sweep, step) = (turn(m, sweep)?, turn(m, step)?);
        let kept = [
            self.maximum(m, &step)?,
            self.slot(m, Part::RunningSum, &sweep)?,
        ];
        let start = self.start(m, at, self.walk.batch(), self.walk.plan.rows)?;
        for (nth, (mut from, &into)) in kept.into_iter().zip(&self.further).enumerate() {
            if self.tiles.contains_key(&Part::Statistics) {
                let cast = self.slot(m, Part::Statistics, &Arg::Int(nth as i64))?;
                let dtype = Dtype(held(m, &metadata.dtypes, cast));
                let ops = vec![(ops::CAST, vec![Read(from), Fixed(Arg::Dtype(dtype))])];
                self.compute(m, metadata, ops, cast)?;
                from = cast;
            }
            let from = self.own_rows(m, from)?;
            m.store(from, into, start.clone(), vec![])?;
        }
        Ok(())
    }
}

/// An operand of an op in a dispatch.
#[derive(Clone)]
pub enum Of {
    /// The tensor of a buffer.
    Tile(ValueId),
    /// What the op at this place of the dispatch gives.
    Made(usize),
    Fixed(Arg),
}
use Of::{Fixed, Made, Tile as Read};

/// An op of a dispatch, its operands by place and by name.
pub type TileOp = (Target, Vec<Of>, Vec<(&'static str, Of)>);

/// Adds the ops that multiply two factors: a matrix op, or a mul of each row with each
/// feature's weights and a sum, as `layout.py` writes them.
///
/// * `shapes`: those of the factors.
/// * `named`: the scales of a matrix op and the like.
pub fn multiply(
    ops: &mut Vec<TileOp>,
    matrix_op: Option<Target>,
    [left, right]: [ValueId; 2],
    [rows, weight]: [&[i64]; 2],
    named: Vec<(&'static str, Of)>,
) {
    if let Some(op) = matrix_op {
        let mut factors = vec![Read(left), Read(right)];
        let is_first = |name| op.schema().position(name) == Some(0);
        if op.schema().matrix.is_some_and(|own| is_first(own.weight.0)) {
            factors.reverse();
        }
        ops.push((op, factors, named));
        return;
    }
    let (ahead, last) = rows.split_at(rows.len() - 1);
    let mut left = Read(left);
    let is_one = ahead.last() == Some(&1);
    if !is_one {
        let apart = [ahead, &[1], last].concat();
        ops.push((ops::VIEW, vec![left, Fixed(ints(&apart))], vec![]));
        left = Made(ops.len() - 1);
    }
    ops.push((ops::MUL, vec![left, Read(right)], vec![]));
    let sum = vec![Made(ops.len() - 1), Fixed(ints(&[-1]))];
    ops.push((ops::SUM, sum, vec![]));
    if is_one {
        let features = weight[weight.len() - 2];
        let made = [ahead, &[features]].concat();
        ops.push((
            ops::VIEW,
            vec![Made(ops.len() - 1), Fixed(ints(&made))],
            vec![],
        ));
    }
}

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
        self.compute_as(m, metadata, None, tile_ops, into)
    }

    /// The same, at the price of the pass `priced`, if it has one of its own.
    fn compute_as(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        priced: Option<(i64, bool)>,
        tile_ops: Vec<(Target, Vec<Of>)>,
        into: ValueId,
    ) -> Result<()> {
        let tile_ops = tile_ops.into_iter();
        let tile_ops = tile_ops
            .map(|(op, mut operands)| {
                // PyTorch takes the dtype of a cast by name only.
                let dtype = (op == ops::CAST).then(|| operands.pop()).flatten();
                (
                    op,
                    operands,
                    dtype.map(|to| ("dtype", to)).into_iter().collect(),
                )
            })
            .collect();
        self.dispatch(m, metadata, None, priced, tile_ops, &[into])
    }

    /// Writes a dispatch: of a GEMM at its own price, of a vector pass at that of the
    /// pass `priced` or, without one, of a pass over its largest tile.
    fn dispatch(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        gemm: Option<&Gemm>,
        priced: Option<(i64, bool)>,
        tile_ops: Vec<TileOp>,
        outs: &[ValueId],
    ) -> Result<()> {
        let mapping = gemm.and_then(|gemm| gemm.mapping.as_ref());
        let mut read = vec![];
        for (_, operands, named) in &tile_ops {
            for operand in operands.iter().chain(named.iter().map(|(_, of)| of)) {
                if let Read(tile) = *operand {
                    read.push(tile);
                }
            }
        }
        let one = |&tile: &ValueId| m[tile].typ.shape().iter().all(|&n| n == 1);
        if gemm.is_none() && read.iter().chain(outs).all(one) {
            return self.compute_on_cpu(m, tile_ops, outs[0]);
        }
        let run = match gemm {
            Some(gemm) => gemm.run.clone(),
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
                let key = priced.unwrap_or((largest, quantizes));
                let mut prices = self.walk.plan.prices.iter();
                let price = prices.find(|(own, _)| *own == key);
                let Some(&(_, price)) = price else {
                    return fail(format!("the pass {key:?} has no price"));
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
            lowering: self.lowering,
            mapping,
            scratch: vec![],
            run,
        };
        let last = tile_ops.len() - 1;
        run.write(m, metadata, read, outs, |m, metadata, tensors| {
            let mut made: Vec<Vec<Arg>> = vec![];
            for (place, (op, operands, named)) in tile_ops.into_iter().enumerate() {
                let value = |of: Of| match of {
                    Read(tile) => tensors[&tile].clone(),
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

    /// Makes an op on tensors. What goes `into` a buffer has its type, a cast the
    /// dtype it names, a GEMM that of the scores, in which the unit sums, and
    /// anything else the widest dtype of its operands.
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
            let dtype = match named.get("dtype") {
                Some(Arg::Dtype(to)) => to.0.clone(),
                _ if op.is_matrix() => self.walk.plan.scores.0.clone(),
                _ => widest.unwrap_or_default(),
            };
            let shape = result_shape(m, op, &args);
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
                Read(tile) => Arg::Value(tile),
                Made(_) => Arg::Value(into),
                Fixed(arg) => arg,
            });
            m.compute_into(op, args.collect(), IndexMap::new(), &[into], "element")?;
        }
        Ok(())
    }

    /// Writes a GEMM's result into a tile: at once, or row by row. The vector unit masks it in a
    /// pass of its own.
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
        let gemm = &self.walk.plan.gemms[nth];
        if let (None, Some(mask)) = (gemm.op, mask) {
            self.multiply(m, metadata, nth, factors, scales, None, into)?;
            let mut hidden = vec![];
            let added = self.mask(&mut hidden, mask);
            hidden.push((ops::ADD, vec![Read(into), added], vec![]));
            return self.dispatch(m, metadata, None, None, hidden, &[into]);
        }
        if !gemm.by_rows {
            return self.multiply_tiles(m, metadata, nth, factors, scales, mask, into);
        }
        let rows = self.walk.plan.rows;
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
            let scales = scales
                .map(|[rows, whole]| Ok([row_of(m, rows, row)?, whole]))
                .transpose()?;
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
        let gemm = &self.walk.plan.gemms[nth];
        let mut tile_ops: Vec<TileOp> = vec![];
        let mask = mask.map(|mask| self.mask(&mut tile_ops, mask));
        let mut named = vec![];
        if let Some([left, right]) = scales {
            named.push(("input_scale", Read(left)));
            named.push(("weight_scale", Read(right)));
            let block = self.walk.block()?.unwrap_or(1);
            named.push(("block_size", Fixed(Arg::Int(block))));
            for name in ["input_code", "weight_code"] {
                named.extend(self.operands.get(name).map(|&code| (name, Read(code))));
            }
        }
        let shapes = [left, right].map(|tile| m[tile].typ.shape());
        multiply(&mut tile_ops, gemm.op, [left, right], shapes, named);
        if [SCORES, RESIDUAL_SCORES].contains(&nth) {
            let made = Made(tile_ops.len() - 1);
            let scale = Fixed(Arg::Float(self.scale()?));
            tile_ops.push((ops::MUL_SCALAR, vec![made, scale], vec![]));
            if let Some(mask) = mask {
                let made = Made(tile_ops.len() - 1);
                tile_ops.push((ops::ADD, vec![made, mask], vec![]));
            }
        }
        self.dispatch(m, metadata, Some(gemm), None, tile_ops, &[into])
    }

    /// What a pass adds for a mask: its tile or, of one that holds bits, what the scale
    /// makes of it.
    fn mask(&self, tile_ops: &mut Vec<TileOp>, mask: ValueId) -> Of {
        let Some(&scale) = self.operands.get(MASK_SCALE) else {
            return Read(mask);
        };
        tile_ops.push((ops::DEQUANTIZE, vec![Read(mask), Read(scale)], vec![]));
        Made(tile_ops.len() - 1)
    }

    /// What the scores are multiplied with.
    fn scale(&self) -> Result<f64> {
        let scale: Option<f64> = self.walk.attention().arg("scale")?;
        Ok(scale.unwrap_or(1. / (self.walk.head()? as f64).sqrt()))
    }

    /// The tiles of the scales of a GEMM, if it is quantized.
    fn scales(
        &self,
        m: &mut Module,
        parts: [Part; 2],
        slots: [&Arg; 2],
    ) -> Result<Option<[ValueId; 2]>> {
        if !self.walk.is_quantized() {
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
        let key = slot_of(self.walk.plan.holds_keys, &slot, &step.block);
        m.either(hides, |m, hides| {
            let query = self.slot(m, Part::Query, &sweep)?;
            let factors = [query, self.slot(m, Part::Key, &key)?];
            let scales = [Part::QueryScale, Part::KeyScale];
            let scales = self.scales(m, scales, [&sweep, &key])?;
            let mask = match hides && self.tiles.contains_key(&Part::Mask) {
                true if self.walk.loads_mask_once() => Some(self.slot(m, Part::Mask, &ONLY)?),
                true => Some(self.slot(m, Part::Mask, &slot)?),
                false => None,
            };
            let into = self.slot(m, Part::Scores, &slot)?;
            self.multiply(m, metadata, SCORES, factors, scales, mask, into)
        })
    }

    /// Writes the context of the step before `step`, whose block of keys was `block`.
    fn attend(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        step: &Arg,
        block: &Arg,
    ) -> Result<()> {
        let before = m.arith(ops::SUBI, step, &Arg::Int(1))?;
        let (before, value) = (turn(m, &before)?, turn(m, step)?);
        let value = slot_of(self.walk.plan.holds_keys, &value, block);
        let left = self.slot(m, self.walk.probabilities(), &before)?;
        let factors = [left, self.slot(m, Part::Value, &value)?];
        let scales = [Part::ProbabilityScale, Part::ValueScale];
        let scales = self.scales(m, scales, [&before, &value])?;
        let into = self.slot(m, Part::Context, &GEMM)?;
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
            probabilities: self.slot(m, self.walk.probabilities(), &slot)?,
            before: self.maximum(m, &before)?,
            beside: self.slot(m, Part::RunningMax, &before)?,
            after: self.maximum(m, &other)?,
            sum: self.slot(m, Part::RunningSum, &sweep)?,
            scale: match self.walk.is_quantized() {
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
            beside,
            sum,
            scale,
        } = tiles;
        let fold = |op, from| {
            let keep = Fixed(Arg::Bool(true));
            (op, vec![from, Fixed(ints(&[-1])), keep])
        };
        // A fold writes the rows' own values, and so are those read that a row shares.
        let [own_row, own_after, own_sum] = {
            let mut own = |tile| self.own_rows(m, tile);
            [own(row)?, own(after)?, own(sum)?]
        };
        // The first block of a sweep has its own maximum. A later one writes its own
        // beside that so far, into the other half of its tile, and the accumulator folds
        // the two: the larger of both, exactly, whatever a mask hides. The CPU has it
        // for a single row.
        m.either(is_first, |m, is_first| {
            let maximum = vec![fold(ops::AMAX, Read(scores))];
            if is_first {
                return self.compute(m, metadata, maximum, own_after);
            }
            if self.walk.row_values() == 1 {
                self.compute(m, metadata, maximum, own_row)?;
                let larger = vec![(ops::MAXIMUM, vec![Read(before), Read(row)])];
                return self.compute(m, metadata, larger, after);
            }
            let values = self.walk.row_values();
            let rows = m[beside].typ.shape().len() - 2;
            let own = m.along(beside, rows, &Arg::Int(values), values)?;
            let own = self.own_rows(m, own)?;
            self.compute(m, metadata, maximum, own)?;
            let both = m.reshaped(beside, &[2, values])?;
            let into = m.reshaped(after, &[1, values])?;
            let keep = Fixed(Arg::Bool(true));
            let larger = vec![(ops::AMAX, vec![Read(both), Fixed(ints(&[0])), keep])];
            self.compute(m, metadata, larger, into)
        })?;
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
        let mut exponentials = raised(scores, own_after);
        let mut total = vec![fold(ops::SUM, Read(exact))];
        // Kept as the value is for their GEMM, they are summed as scores.
        let kept_as = held(m, &metadata.dtypes, exact);
        if kept_as != self.walk.plan.scores.0 {
            let cast = |from, to: &str| {
                let to = Fixed(Arg::Dtype(Dtype(to.into())));
                (ops::CAST, vec![from, to])
            };
            exponentials.push(cast(Made(1), &kept_as));
            total = vec![cast(Read(exact), &self.walk.plan.scores.0)];
            total.push(fold(ops::SUM, Made(0)));
        }
        self.compute(m, metadata, exponentials, exact)?;
        m.either(is_first, |m, is_first| {
            if is_first {
                return self.compute(m, metadata, total.clone(), own_sum);
            }
            self.compute(m, metadata, total.clone(), own_row)?;
            let kept = (ops::MUL, vec![Read(alpha), Read(sum)]);
            let grown = vec![kept, (ops::ADD, vec![Made(0), Read(row)])];
            self.compute(m, metadata, grown, sum)
        })?;
        match scale {
            Some(scale) => self.quantize(
                m,
                metadata,
                exact,
                [scale, probabilities],
                "probs",
                -1,
                None,
            ),
            None => Ok(()),
        }
    }

    /// Quantizes a tile into tiles of its block scales and of its codes, with blocks
    /// along `axis`: probabilities (`probs`) as the query is, the gradient of the scores
    /// (`error`) as the gradient of the result.
    fn quantize(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        from: ValueId,
        into: [ValueId; 2],
        kind: &str,
        axis: i64,
        priced: Option<(i64, bool)>,
    ) -> Result<()> {
        let table = |name: &str| match self.operands.get(&format!("{kind}_{name}")) {
            Some(&table) => Read(table),
            None => Fixed(Arg::None),
        };
        let attention = self.walk.attention();
        let given = |name: &str| Fixed(attention.kwargs.get(name).cloned().unwrap_or(Arg::None));
        let power_of_two = attention.arg::<bool>("force_scale_power_of_two")?;
        let operands = vec![
            Read(from),
            table("qmap"),
            Fixed(ints(&[axis])),
            given("block_size"),
            given(&format!("{kind}_quant_max")),
            Fixed(Arg::Bool(power_of_two)),
            table("scale_qmap"),
            table("code"),
        ];
        let quantize = (ops::QUANTIZE_MX, operands, vec![]);
        self.dispatch(m, metadata, None, priced, vec![quantize], &into)
    }

    /// Starts the running output with the first context of a sweep.
    fn start_output(&self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        let (output, gemm) = (self.context(m, &OUTPUT)?, self.context(m, &GEMM)?);
        let alpha = self.own_rows(m, self.tiles[&Part::Alpha])?;
        let scaled = vec![(ops::MUL, vec![Read(alpha), Read(gemm)])];
        self.compute(m, metadata, scaled, output)
    }

    /// Adds the last context to the running output, both for the maximum they
    /// had, and scales them to the new one.
    fn grow_output(&self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        let (output, gemm) = (self.context(m, &OUTPUT)?, self.context(m, &GEMM)?);
        let alpha = self.own_rows(m, self.tiles[&Part::Alpha])?;
        let both = (ops::ADD, vec![Read(output), Read(gemm)]);
        let scaled = (ops::MUL, vec![Read(alpha), Made(0)]);
        self.compute(m, metadata, vec![both, scaled], output)
    }

    /// Ends a sweep: adds its last context to the output, then its residual,
    /// divides by the sum and leaves the result in the output's tile. `step` is
    /// the one behind its last. The output is in the slot `from` of the
    /// context: a sweep of one block has only the GEMM's result, and `adds` nothing.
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
            let (output, gemm) = (self.context(m, &OUTPUT)?, self.context(m, &GEMM)?);
            let both = vec![(ops::ADD, vec![Read(output), Read(gemm)])];
            self.compute(m, metadata, both, output)?;
        }
        let mut output = self.context(m, &from)?;
        if self.operands.contains_key("key_residual") {
            let step = turn(m, step)?;
            let before = self.slot(m, Part::RunningMax, &step)?;
            output = self.add_residual(m, metadata, &sweep, before, sum, output)?;
        }
        let into = self.tiles[&Part::Output];
        let sum = self.own_rows(m, sum)?;
        let mut finished = vec![(ops::DIV, vec![Read(output), Read(sum)])];
        let dtype = held(m, &metadata.dtypes, into);
        if dtype != self.walk.plan.scores.0 {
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
        beside: ValueId,
        sum: ValueId,
        output: ValueId,
    ) -> Result<ValueId> {
        let values = self.walk.row_values();
        let before = match values {
            1 => beside,
            _ => {
                let rows = m[beside].typ.shape().len() - 2;
                m.along(beside, rows, &Arg::Int(0), values)?
            }
        };
        let mut pick = |part| self.slot(m, part, sweep);
        let queries = [pick(Part::ResidualQuery)?, pick(Part::ResidualKey)?];
        let (mask, value) = (pick(Part::ResidualMask)?, pick(Part::ResidualValue)?);
        let scores = self.tiles[&Part::ResidualScores];
        let own = self.tiles.get(&Part::ResidualProbabilities);
        let tiles = Softmax {
            scores,
            probabilities: own.copied().unwrap_or(scores),
            before,
            beside,
            after: self.tiles[&Part::ResidualMax],
            sum,
            scale: None,
        };
        let gemm = self.tiles[&Part::ResidualContext];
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
        self.multiply(m, metadata, RESIDUAL_CONTEXT, factors, None, None, gemm)?;
        let alpha = self.own_rows(m, self.tiles[&Part::Alpha])?;
        let scaled = (ops::MUL, vec![Read(alpha), Read(output)]);
        let both = vec![scaled, (ops::ADD, vec![Made(0), Read(gemm)])];
        let into = self.context(m, &OUTPUT)?;
        self.compute(m, metadata, both, into)?;
        Ok(into)
    }
}

/// The slot of a block of keys or of values in a step: its own if a head's stay on chip
/// (`held`), else the one of two that the step has by turns.
fn slot_of(held: bool, turned: &Arg, block: &Arg) -> Arg {
    match held {
        true => block.clone(),
        false => turned.clone(),
    }
}

/// The slot of two that a step or a sweep has.
fn turn(m: &mut Module, step: &Arg) -> Result<Arg> {
    m.arith(ops::REMSI, step, &Arg::Int(2))
}

/// The shape of what an op makes that no buffer takes: a view, a sum of the last dim, a
/// matmul, or an op element by element.
pub fn result_shape(m: &Module, op: Target, args: &[Arg]) -> Vec<i64> {
    let shapes = args.iter().filter_map(as_value).map(|v| m[v].typ.shape());
    let shapes: Vec<_> = shapes.collect();
    let mut shape = shapes[0].to_vec();
    if let (ops::VIEW, [_, Arg::List(sizes)]) = (op, args) {
        let size = |arg: &Arg| match arg {
            Arg::Int(size) => *size,
            _ => unreachable!("a tile has sizes that are known"),
        };
        return sizes.iter().map(size).collect();
    }
    if op == ops::SUM {
        shape.pop();
        return shape;
    }
    if let Some(own) = op.schema().matrix {
        let of = |name| shapes[op.schema().position(name).expect("an argument of the op")];
        let (rows, weight) = (of(own.input.0), of(own.weight.0));
        let features = place(own.weight.1, 'n', weight.len()).expect("a matrix");
        return [&rows[..rows.len() - 1], &[weight[features]]].concat();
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

/// What a running maximum starts from: the lowest finite number. If it started higher, a row
/// whose keys a mask of the model hides all would have a sum of zero to divide by.
fn least(scores: &Dtype) -> f64 {
    match &*scores.0 {
        "float16" => -65504.,
        "bfloat16" => f32::from_bits(f32::MIN.to_bits() >> 16 << 16).into(),
        _ => f32::MIN.into(),
    }
}

/// The number that a score gets which a causal mask hides. It leaves room for a score to be
/// added to it.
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
