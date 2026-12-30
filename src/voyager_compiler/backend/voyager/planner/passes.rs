//! From ops to passes: a walk over the ops of a kernel puts each into the trip
//! of a pass that is still open, or opens one, and makes a buffer for every
//! value that goes from pass to pass (`planner/README.md`, sections 5 and 6).
mod copies;
mod folds;
mod matrix_ops;
mod padding;
mod sparse;
mod tiles;

use super::matrix::Kernel;
use super::units::{self, Trip, Work};
use crate::backend::voyager::hardware::Hardware;
use crate::codegen::axes::Tiled;
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::{
    self, BufferId, Few, Held, Loops, Pass, PassId, PassOp, Placed, Plan, Read, Reset, TileOp,
};
use crate::codegen::planning::draft::{self, Draft, Spans};
use crate::codegen::planning::kernel::{invalid, From, Operand, Step};
use crate::codegen::planning::moves::Access;
use crate::codegen::planning::refusal::Refusal;
use std::collections::HashSet;
use std::ops::{Deref, DerefMut};

/// How far a tile does with little room. Each also has what those before it do.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Room {
    /// Each value has a tile of its own.
    Plenty,
    /// The result of the last round of a sum takes the place of the sum: a tile of its own lets
    /// the next sum begin while this one is still read. And a sum in steps is a running one: a
    /// table has a slot for each step.
    Little,
    /// The result of a pass takes the place of a tile that it is the last to read. Its bank then
    /// serves the reads and the writes.
    Least,
}

/// Makes the passes and buffers of one tile, each buffer with one slot.
///
/// A value that several ops read is computed again in the pass of each, if all of
/// them can go on there, and lies in a tile else. The rows that no fetch reads end
/// to end are padded. Only a walk over all ops tells which these are.
///
/// Gives the first kind of less room in which the tile has other passes, None if it has these
/// in all.
pub fn fill(
    kernel: &Kernel<'_>,
    hardware: &Hardware,
    tiled: &Tiled<'_>,
    room: Room,
    plan: &mut Plan,
) -> Result<Option<Room>, Refusal> {
    let (mut stored, mut short) = (HashSet::new(), vec![]);
    let mut tighter = None;
    loop {
        let draft = Draft::new(kernel, tiled, hardware, &short, plan)?;
        let mut walk = Walk {
            kernel,
            hardware,
            draft,
            stored: &stored,
            room,
            tighter,
            failed: None,
            open: vec![],
            permuted: vec![],
            summed: None,
            found: vec![],
        };
        let walked = walk.all();
        let (failed, mut found) = (walk.failed, walk.found);
        tighter = walk.tighter;
        found.retain(|axis| !short.contains(axis));
        if let Some(value) = failed {
            stored.insert(value);
        } else if found.is_empty() {
            return walked.map(|()| tighter);
        }
        short.extend(found);
    }
}

struct Walk<'a> {
    kernel: &'a Kernel<'a>,
    hardware: &'a Hardware,
    draft: Draft<'a>,
    /// The values with several readers that lie in a tile.
    stored: &'a HashSet<ValueId>,
    room: Room,
    /// The first kind of less room in which some pass would be another one.
    tighter: Option<Room>,
    /// One that has to be among them.
    failed: Option<ValueId>,
    open: Vec<Open>,
    /// The tiles that are permuted on chip, by what they are moved from.
    permuted: Vec<((From, Access), BufferId)>,
    /// The op that every round of the matrix op does behind it.
    summed: Option<OpId>,
    /// The axes whose rows no fetch can read end to end, as far as this walk has met them.
    found: Vec<usize>,
}

impl<'a> Deref for Walk<'a> {
    type Target = Draft<'a>;
    fn deref(&self) -> &Self::Target {
        &self.draft
    }
}
impl DerefMut for Walk<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.draft
    }
}

/// A pass that an op can still join.
#[derive(Clone, Copy)]
struct Open {
    draft: draft::Open,
    trip: Trip,
    /// How many ops go on from here, each in a pass of its own.
    readers: usize,
    /// Of the last round of a sum, whose ops behind it can still come.
    sum: Option<Rounds>,
}

impl Deref for Open {
    type Target = draft::Open;
    fn deref(&self) -> &Self::Target {
        &self.draft
    }
}
impl DerefMut for Open {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.draft
    }
}

/// A running sum over these loops: every step adds its part to a tile. The first `ops`
/// and `reads` of the last round do that.
#[derive(Clone, Copy)]
struct Rounds {
    loops: Loops,
    tile: BufferId,
    ops: usize,
    reads: usize,
}

impl<'a> Walk<'a> {
    fn all(&mut self) -> Result<(), Refusal> {
        let module = self.kernel.module;
        for step in &self.kernel.steps {
            self.step(step)?;
        }
        self.end_stores()?;
        padding::pad(self.draft.plan, module, self.hardware.lanes)?;
        self.add_row_tables()?;
        self.end_tiles()?;
        Ok(())
    }

    fn step(&mut self, step: &'a Step) -> Result<(), Refusal> {
        let module = self.kernel.module;
        let op = &module[step.op];
        if op.target == ops::CAT {
            return self.join(step);
        }
        self.check_blocks(step)?;
        let own = (&self.kernel.matrix_op, &self.kernel.matrix);
        if let (Some(matrix_op), Some(matrix)) = own {
            if matrix_op.op == step.op {
                return self.matrix_op(step, matrix_op, matrix);
            }
        }
        if self.summed == Some(step.op) || self.kernel.decoder == Some(step.op) {
            // The passes of the matrix op do it.
            return Ok(());
        }
        if op.target == ops::QUANTIZE_MX_OUTLIER {
            return self.pack(step);
        }
        if let Some(fold) = module.fold_of(step.op).map_err(invalid)? {
            if let Some(open) = self.fold_in_trips(step, &fold)? {
                self.check_dtypes(step)?;
                return self.go_on(open, step);
            }
        }
        let mut tiles: Vec<&Operand> = vec![];
        for operand in &step.operands {
            let is_same = |other: &&Operand| other.is_same(operand);
            if !matches!(operand.from, From::Constant(_)) && !tiles.iter().any(is_same) {
                tiles.push(operand);
            }
        }
        // The pass that is still open longest ends first; an add takes a dequantize
        // beside its stream in the same stage.
        let opened = |operand: &&Operand| {
            let value = operand.from.made();
            self.open.iter().position(|open| Some(open.value) == value)
        };
        tiles.sort_by_key(|operand| std::cmp::Reverse(opened(operand)));
        tiles.sort_by_key(|operand| self.decoded(step, operand).is_some());
        let is_beside = |walk: &Self, operand: &Operand| {
            tiles.len() > 1 && op.target == ops::SUB && walk.decoded(step, operand).is_some()
        };
        for &stream in &tiles {
            let is_free = !is_beside(self, stream);
            let Some(at) = self.joinable(step, stream).filter(|_| is_free) else {
                continue;
            };
            if self.leaves_sums(self.open[at].value) && self.is_computed_again(step) {
                continue;
            }
            let mut trip = self.open[at].trip;
            let work = units::work(module, step, stream)?;
            let Some((work, placed)) = work
                .and_then(|work| Some((trip.take(op, &work)?, work)))
                .map(|(placed, work)| (work, placed))
            else {
                continue;
            };
            let mut open = self.fork(at);
            open.narrow(&self.spans_read(stream)?)?;
            open.trip = trip;
            for other in tiles.iter().filter(|other| !other.is_same(stream)) {
                if self.decoded(step, other).is_none() {
                    self.settle_beside(step, other)?;
                }
            }
            self.shape(&mut open, stream)?;
            return self.append(open, step, stream, work, placed);
        }
        for operand in &tiles {
            if !is_beside(self, operand) {
                self.settle(operand)?;
            }
        }
        // Only the first fetch reads rows with gaps between them.
        let mut ahead = None;
        for &operand in &tiles {
            if ahead.is_none() && self.has_gaps(step, operand)? {
                ahead = Some(operand);
            }
        }
        for stream in ahead.into_iter().chain(tiles.iter().copied()) {
            if is_beside(self, stream) {
                continue;
            }
            let Some(work) = units::work(module, step, stream)? else {
                continue;
            };
            let mut trip = Trip::new();
            let Some(placed) = trip.take(op, &work) else {
                continue;
            };
            for other in tiles.iter().filter(|other| !other.is_same(stream)) {
                if !is_beside(self, other) {
                    self.settle_beside(step, other)?;
                }
            }
            let mut open = self.open_pass(trip, op.results[0]);
            // The CPU computes single elements.
            let is_one = op.results.iter().all(|&result| self.is_one(result));
            let is_fold = matches!(work, Work::Fold(_));
            self.plan.passes[open.pass].units.vector = !is_one || is_fold;
            open.last = self.read(&mut open, stream)?;
            self.repeat_beside_number(&mut open, step, &tiles)?;
            return self.append(open, step, stream, work, placed);
        }
        Err(Refusal::limit(format!(
            "no pass of the vector unit computes {} ({})",
            op.name, op.target
        )))
    }

    /// Has the fetch of a pass repeat what it reads along the dims in which only a single
    /// number is repeated, `x.sum().expand(2, 64) * y` for a `y` of one row: no fetch walks a
    /// number, and the pass writes both rows.
    fn repeat_beside_number(
        &mut self,
        open: &mut Open,
        step: &Step,
        tiles: &[&Operand],
    ) -> Result<(), Refusal> {
        if !self.is_elementwise(step) {
            return Ok(());
        }
        let all = self.sizes(&self.kernel.dims[&step.results[0]]);
        let sizes = tiles.iter().map(|operand| self.sizes(&operand.dims));
        let sizes: Vec<_> = sizes.collect();
        let is_read = |(dim, size): (usize, &i64)| {
            let behind = all.len() - dim;
            sizes.iter().any(|own| {
                let own = own.len().checked_sub(behind).map(|dim| own[dim]);
                own.unwrap_or(1) == *size
            })
        };
        if all.iter().enumerate().all(is_read) {
            return Ok(());
        }
        let Some(expand) = step.operands.iter().find_map(|operand| operand.expand) else {
            return Err(Refusal::unbuilt("rows that no operand of an op has"));
        };
        let repeat = TileOp::Resize(expand, Few::collect(all.iter().copied())?);
        self.push_one(open, repeat, &all, Placed::None)
    }

    fn open_pass(&mut self, trip: Trip, value: ValueId) -> Open {
        let draft = self.draft.open_pass(value);
        self.plan.passes[draft.pass].units.vector = true;
        Open {
            draft,
            trip,
            readers: 1,
            sum: None,
        }
    }

    /// Whether a tile has one element of a value.
    fn is_one(&self, value: ValueId) -> bool {
        let sizes = self.sizes(&self.kernel.dims[&value]);
        sizes.iter().all(|&size| size == 1)
    }

    /// The open pass that does no more so far than to dequantize a tile that a step
    /// adds or subtracts.
    fn decoded(&self, step: &Step, operand: &Operand) -> Option<usize> {
        let op = &self.kernel.module[step.op];
        let is_first = step.operands[0].is_same(operand);
        let is_sum = op.target == ops::ADD || op.target == ops::SUB && !is_first;
        if !is_sum {
            return None;
        }
        let value = operand.from.made().filter(|_| self.is_in_place(operand))?;
        let at = self.open.iter().position(|open| open.value == value)?;
        let target = |op: &PassOp| op.what.op().map(|op| self.kernel.module[op].target);
        let mut ops = self.plan.passes[self.open[at].pass].ops.iter();
        let computes = |op: &PassOp| !matches!(target(op), None | Some(ops::CAST | ops::EXPAND));
        let only = ops.clone().filter(|op| computes(op)).count() == 1;
        let is_free = self.open[at].readers == 1 && only;
        let decodes =
            ops.any(|op| op.placed == Placed::InputScale && target(op) == Some(ops::DEQUANTIZE));
        (is_free && decodes).then_some(at)
    }

    /// Has a pass do what another open one does, beside its stream.
    fn take_over(
        &mut self,
        open: &mut Open,
        at: usize,
        operand: &Operand,
    ) -> Result<plan::Operand, Refusal> {
        let other = self.open.remove(at);
        let own = self.plan.passes[other.pass].clone();
        self.plan.passes[other.pass].reset();
        let pass = &mut self.plan.passes[open.pass];
        let mut reads = vec![];
        for read in own.reads {
            let known = pass.reads.iter().position(|known| known.held == read.held);
            reads.push(known.unwrap_or_else(|| {
                pass.reads.push(read);
                pass.reads.len() - 1
            }) as u8);
        }
        let ahead = pass.ops.len() as u8;
        let shifted = |operand: plan::Operand| match operand {
            plan::Operand::Read(read) => plan::Operand::Read(reads[usize::from(read)]),
            plan::Operand::Made { op, result } => plan::Operand::Made {
                op: op + ahead,
                result,
            },
            plan::Operand::None => operand,
        };
        for mut op in own.ops {
            op.operands
                .iter_mut()
                .for_each(|operand| *operand = shifted(*operand));
            op.placed = Placed::None;
            pass.ops.push(op);
        }
        pass.loads.extend(own.loads);
        open.follows = open.follows.with(other.follows);
        open.ready = open.ready.with(other.ready);
        open.narrow(&other.spans)?;
        let before = std::mem::replace(&mut open.last, shifted(other.last));
        self.shape(open, operand)?;
        Ok(std::mem::replace(&mut open.last, before))
    }

    /// The open pass at this place, or a copy of it if other ops go on from there
    /// too.
    fn fork(&mut self, at: usize) -> Open {
        if self.open[at].readers == 1 {
            return self.open.remove(at);
        }
        self.open[at].readers -= 1;
        let own = self.plan.passes[self.open[at].pass].clone();
        let (pass, made) = self.plan.passes.add();
        *made = own;
        let mut open = self.open[at];
        (open.pass, open.readers) = (pass, 1);
        open
    }

    /// The open pass that ends with the elements a step reads, as it reads them.
    fn joinable(&self, step: &Step, stream: &Operand) -> Option<usize> {
        let value = stream.from.made()?;
        let at = self.open.iter().position(|open| open.value == value)?;
        let size = |value| {
            self.sizes(&self.kernel.dims[&value])
                .iter()
                .product::<i64>()
        };
        // One that repeats a tile of the value reads it.
        let result = self.kernel.module[step.op].results[0];
        (self.is_in_place(stream) && size(result) <= size(value)).then_some(at)
    }

    /// Whether a value is what the matrix op gives.
    fn is_matrix_op(&self, value: ValueId) -> bool {
        let op = self.kernel.matrix_op.as_ref().map(|matrix_op| matrix_op.op);
        let mut steps = self.kernel.steps.iter();
        steps.any(|step| Some(step.op) == op && step.results[0] == value)
    }

    /// Whether a value is what the matrix op gives, and another pass can read it from a tile.
    fn leaves_sums(&self, value: ValueId) -> bool {
        let stored = self.kernel.stored(value);
        self.is_matrix_op(value) && stored.is_ok_and(|stored| self.hardware.fetches(stored.name()))
    }

    /// Whether several ops read what a step and the elementwise ones behind it give in
    /// the end, and each computes it again, which none does with a matrix op.
    fn is_computed_again(&self, step: &Step) -> bool {
        let mut step = step;
        while let (&[value], true) = (&step.results[..], self.is_elementwise(step)) {
            let mut results = self.kernel.results.iter();
            if results.any(|result| result.from == From::Made(value))
                || self.stored.contains(&value)
            {
                return false;
            }
            if self
                .kernel
                .reads
                .get(&value)
                .is_some_and(|&reads| reads > 1)
            {
                return true;
            }
            let is_read = |operand: &Operand| operand.from == From::Made(value);
            let mut steps = self.kernel.steps.iter();
            let Some(reader) = steps.find(|step| step.operands.iter().any(is_read)) else {
                return false;
            };
            step = reader;
        }
        false
    }

    fn is_elementwise(&self, step: &Step) -> bool {
        units::is_elementwise(self.kernel.module[step.op].target)
    }

    /// Adds the op of a step to a pass that ends with one of its operands.
    fn append(
        &mut self,
        mut open: Open,
        step: &Step,
        stream: &Operand,
        work: Work,
        placed: Placed,
    ) -> Result<(), Refusal> {
        let op = &self.kernel.module[step.op];
        self.check_dtypes(step)?;
        let mut operands = Few::default();
        for operand in &step.operands {
            operands.push(match operand.is_same(stream) {
                true => open.last,
                false => match self.decoded(step, operand) {
                    Some(at) => self.take_over(&mut open, at, operand)?,
                    None => self.read(&mut open, operand)?,
                },
            })?;
        }
        let units = &mut self.plan.passes[open.pass].units;
        units.vector |= units.matrix_op.is_some();
        let units = *units;
        if !units.vector && !op.results.iter().all(|&result| self.is_one(result)) {
            return Err(Refusal::unbuilt("a pass of the CPU and the vector unit"));
        }
        open.value = step.results[0];
        self.note_rows(step)?;
        if let Work::Fold(fold) = work {
            open = self.fold(open, step, &fold, operands)?;
        } else {
            let sizes = match op.results.len() {
                1 => self.sizes(&self.kernel.dims[&op.results[0]]),
                _ => self.sizes(&step.operands[0].dims),
            };
            let reach = self.reach(&step.operands[0]);
            let what = match reach.is_some_and(|reach| reach.taps.padding != [0; 2]) {
                true => TileOp::Unpadded(step.op),
                false => TileOp::Op(step.op),
            };
            self.push(&mut open, what, operands, &sizes, placed)?;
            if placed == Placed::Whole {
                self.add_tables(&open, step)?;
            }
        }
        self.go_on(open, step)
    }

    /// Leaves a pass that has done a step open to the next one, or ends it. A value
    /// that others read too lies in a tile, unless each reads it on other steps, as do
    /// several results.
    fn go_on(&mut self, mut open: Open, step: &Step) -> Result<(), Refusal> {
        self.check_steps(&open, open.value)?;
        let has_loads = !self.plan.passes[open.pass].loads.is_empty();
        let is_cheap = open.trip.is_cheap() && !has_loads;
        open.readers = self.kernel.reads.get(&open.value).copied().unwrap_or(0);
        let is_split = open.sum.is_none() && !has_loads && self.is_read_by_steps(open.value)?;
        let is_apart =
            !self.stored.contains(&open.value) && (open.readers == 1 || is_cheap || is_split);
        let mut results = self.kernel.results.iter();
        let is_result = results.any(|operand| operand.from == From::Made(open.value));
        let is_stored = is_result || self.kernel.pieces.contains(&open.value);
        let goes_on = is_apart && !is_stored;
        match goes_on && self.kernel.module[step.op].results.len() == 1 {
            true => self.open.push(open),
            false => self.close(open, &step.results)?,
        }
        Ok(())
    }

    /// Whether each op that reads a value takes whole tiles of it, on steps on which no other
    /// one does: `q`, `k` and `v` of one linear whose tile has features of one of them.
    fn is_read_by_steps(&self, value: ValueId) -> Result<bool, Refusal> {
        let operands = self.kernel.steps.iter().flat_map(|step| &step.operands);
        let mut before: Vec<Spans> = vec![];
        for operand in operands.filter(|operand| operand.from == From::Made(value)) {
            let own = self.spans_read(operand)?;
            let is_apart = |other: &Spans| {
                let mut pairs = own
                    .iter()
                    .flat_map(|own| other.iter().map(move |other| (own, other)));
                pairs.any(|(own, other)| {
                    own.loops == other.loops && (own.end <= other.first || other.end <= own.first)
                })
            };
            if !self.is_in_place(operand) || !before.iter().all(is_apart) {
                return Ok(false);
            }
            before.push(own);
        }
        Ok(true)
    }

    /// Reads an operand into a pass, as an op reads it.
    fn read(&mut self, open: &mut Open, operand: &Operand) -> Result<plan::Operand, Refusal> {
        let held = match operand.from {
            From::Constant(input) => Held::Input(input),
            From::Outliers(_) => return Err(Refusal::unbuilt("outliers that no matrix op adds")),
            From::Load(load) => {
                let buffer = self.load(load)?;
                self.held(buffer)
            }
            From::Made(value) => self.held_of(value, operand)?,
        };
        if let Held::Tile(buffer, _) = held {
            // The matrix unit has fetches of its own.
            let pass = &self.plan.passes[open.pass];
            let matrix_op = self.kernel.matrix_op.as_ref().map(|matrix_op| matrix_op.op);
            let is_behind = pass.ops.iter().any(|op| op.what.op() == matrix_op);
            if pass.units.matrix_op.is_none() || is_behind {
                let name = &self.kernel.module[open.value].name;
                let stored_as = self.plan.buffers[buffer].stored_as;
                self.hardware
                    .check_fetch(name, "a tile", stored_as.name())?;
            }
        }
        self.draft.read(open, operand, held)
    }

    /// Whether the unit finds the scales of a block quantize. Along a row it takes the
    /// largest element of each vector of the array's width, not of a part of one or of
    /// several (RTL: `vector_unit/VectorPipeline.h`, `run_stage_3`).
    fn check_blocks(&self, step: &Step) -> Result<(), Refusal> {
        let op = &self.kernel.module[step.op];
        if ![ops::QUANTIZE_MX, ops::QUANTIZE_MX_OUTLIER].contains(&op.target) {
            return Ok(());
        }
        let axes: Vec<i64> = op.arg("axes").map_err(invalid)?;
        let block: i64 = op.arg("block_size").map_err(invalid)?;
        let along_row = [-1, step.operands[0].dims.len() as i64 - 1];
        let width = self.hardware.array[1];
        if axes.iter().any(|axis| along_row.contains(axis)) && block != width {
            return Err(Refusal::limit(format!(
                "{} has blocks of {block} elements; the vector unit makes one scale per {width}",
                op.name
            )));
        }
        // The scales are the last result but the codes.
        let scale = self.kernel.stored(op.results[op.results.len() - 2])?;
        if let Some(own) = self
            .hardware
            .scale_dtype()
            .filter(|&own| own != scale.name())
        {
            return Err(Refusal::limit(format!(
                "{} has scales in {}; the vector unit writes them in {own}",
                op.name,
                scale.name()
            )));
        }
        Ok(())
    }

    /// Whether the unit computes in the floats that an op reads and gives. Codes
    /// are none.
    fn check_dtypes(&self, step: &Step) -> Result<(), Refusal> {
        let op = &self.kernel.module[step.op];
        let codes = usize::from(op.target == ops::DEQUANTIZE);
        let read = step.operands.iter().skip(codes);
        let read = read.filter(|operand| !matches!(operand.from, From::Constant(_)));
        let made = match units::GIVE_CODES.contains(&op.target) {
            true => &[][..],
            false => &op.results,
        };
        for value in read
            .map(|operand| operand.value)
            .chain(made.iter().copied())
        {
            let dtype = self.kernel.held(value);
            if !self.hardware.vector_takes(dtype) && dtype != self.hardware.accumulation_dtype {
                return Err(Refusal::limit(format!(
                    "the vector unit does not compute {} in {dtype}",
                    op.name
                )));
            }
        }
        Ok(())
    }

    /// Has an operand lie in a tile: ends the pass that makes it, if that is still
    /// open, and permutes it if the op reads it in another order.
    fn settle(&mut self, operand: &Operand) -> Result<(), Refusal> {
        self.settle_made(operand)?;
        match operand.from.made().filter(|_| !self.keeps_order(operand)) {
            Some(value) => self.permute(value, operand),
            None => Ok(()),
        }
    }

    /// The same for one that another fetch than the first reads: rows with gaps between
    /// them are copied.
    fn settle_beside(&mut self, step: &Step, operand: &Operand) -> Result<(), Refusal> {
        self.settle(operand)?;
        match self.has_gaps(step, operand)? {
            true => self.copy_part(operand),
            false => Ok(()),
        }
    }

    fn settle_made(&mut self, operand: &Operand) -> Result<(), Refusal> {
        let value = operand.from.made();
        match self.open.iter().position(|open| Some(open.value) == value) {
            Some(at) => {
                let open = self.open.remove(at);
                if self.kernel.reads.get(&open.value) != Some(&1) {
                    return self.store_first(open.value);
                }
                let value = open.value;
                self.close(open, &[value])
            }
            None => match value.filter(|value| !self.tiles.contains_key(value)) {
                // The op itself goes on in the pass that made it.
                Some(value) => self.store_first(value),
                None => Ok(()),
            },
        }
    }

    /// Has the next walk put a value into a tile, since not all that read it can go on in
    /// the pass that makes it.
    fn store_first<T>(&mut self, value: ValueId) -> Result<T, Refusal> {
        self.failed = Some(value).filter(|value| !self.stored.contains(value));
        Err(Refusal::unbuilt("a value that is computed twice"))
    }

    /// Whether the tile has only so much room. If it has more, notes that with so little some
    /// pass would be another one.
    fn has_only(&mut self, room: Room) -> bool {
        if self.room < room {
            self.tighter = Some(self.tighter.map_or(room, |known| known.min(room)));
        }
        self.room >= room
    }

    /// Has a pass write what it ends with into tiles.
    fn close(&mut self, mut open: Open, values: &[ValueId]) -> Result<(), Refusal> {
        // The last round does not need the sum any more that it has read.
        let sum = open.sum.map(|rounds| rounds.tile);
        let mut over = sum.filter(|_| values.len() == 1 && self.has_only(Room::Little));
        if self.end_sum(&mut open, values)? {
            return Ok(());
        }
        if let (None, &[value]) = (over, values) {
            let place = self.read_last(open.pass, value);
            over = place.filter(|_| self.has_only(Room::Least));
        }
        let what = |nth: usize| match open.last {
            plan::Operand::Made { op, .. } if values.len() > 1 => plan::Operand::Made {
                op,
                result: nth as u8,
            },
            last => last,
        };
        let given = values.iter().enumerate();
        let given: Vec<_> = given.map(|(nth, &value)| (value, what(nth))).collect();
        self.draft.close(&mut open, &given, over)
    }

    /// A tile that a pass reads and nothing behind it does, whose place the result of the pass
    /// can take: each vector is written behind its own read, if the pass computes element by
    /// element and reads the tile once.
    fn read_last(&self, pass: PassId, result: ValueId) -> Option<BufferId> {
        let is_even = |op: &PassOp| {
            let apart = [
                Placed::Reducer,
                Placed::Accumulator,
                Placed::Whole,
                Placed::Transpose,
            ];
            !apart.contains(&op.placed)
        };
        let own = &self.plan.passes[pass];
        if own.units.matrix_op.is_some() || !own.ops.iter().all(is_even) {
            return None;
        }
        let holds = |pass: PassId, op: OpId| {
            let mut ops = self.plan.passes[pass].ops.iter();
            ops.any(|own| own.what.op() == Some(op))
        };
        // Every pass that does it has ended: one can still do it again for another reader.
        let is_done = |step: &Step| {
            let mut own = (0..self.plan.passes.len()).filter(|&own| holds(own, step.op));
            let has_ended = |own: PassId| own == pass || self.plan.order.contains(&own);
            own.clone().next().is_some() && own.all(has_ended)
        };
        let axes = |value: ValueId| -> Vec<Vec<usize>> {
            let dims = self.kernel.tile_dims(value).iter();
            dims.map(|dim| self.tiled.axes.of(dim).collect()).collect()
        };
        let is_free = |buffer: BufferId| {
            let mut values = self.tiles.iter().filter(|(_, &own)| own == buffer);
            values.all(|(&value, _)| {
                let reads = |operand: &Operand| operand.from == From::Made(value);
                let steps = self.kernel.steps.iter();
                let mut readers = steps.filter(|step| step.operands.iter().any(reads));
                axes(value) == axes(result)
                    && !self.kernel.results.iter().any(reads)
                    && !self.kernel.pieces.contains(&value)
                    && readers.all(is_done)
            })
        };
        let tiles = own.reads.iter().filter_map(|read| match read.held {
            Held::Tile(buffer, None) => Some(buffer),
            _ => None,
        });
        let is_read_once = |buffer: BufferId| {
            let of = |read: &&Read| matches!(read.held, Held::Tile(own, _) if own == buffer);
            own.reads.iter().filter(of).count() == 1
        };
        // The others that read it do so on the steps that bring another one, not on later steps
        // too.
        let is_read_as_made = |buffer: BufferId| {
            let tile = self.plan.buffers[buffer].tile;
            let loops = |all: Loops, dim: &plan::Dim| all.with(dim.loops);
            let loops = tile.iter().fold(Loops::default(), loops);
            let made = self.on(loops, self.ready[buffer], &self.spans[buffer]);
            let is_other = |pass: &&Pass| {
                let is_own = pass.writes.iter().any(|write| write.into == buffer);
                let mut tiles = pass.reads.iter().map(|read| read.held);
                !is_own && tiles.any(|held| matches!(held, Held::Tile(own, _) if own == buffer))
            };
            let passes = self.plan.order.iter().map(|&id| &self.plan.passes[id]);
            let mut others = passes.filter(is_other);
            made.is_ok_and(|made| others.all(|pass| pass.on == made))
        };
        let is_made = |buffer: BufferId| self.tiles.values().any(|&own| own == buffer);
        let mut tiles = tiles.filter(|&buffer| is_made(buffer) && is_read_once(buffer));
        tiles.find(|&buffer| is_free(buffer) && is_read_as_made(buffer))
    }
}
