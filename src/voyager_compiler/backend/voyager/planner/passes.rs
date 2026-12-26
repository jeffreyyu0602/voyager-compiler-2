//! Step 5: the ops of one tile as runs of the vector pipeline.
//!
//! An op joins the run whose value it reads while the pipeline has a place for
//! it. Otherwise that value goes to a tile on chip, and the op opens a run
//! that reads it from there.
use super::matrix::{swaps_heads, Matrix};
use super::moves::Load;
use super::rewrites::Draft;
use super::rounds::Rounds;
use super::sparse::SparseTiles;
use super::units::{
    self, broadcasts_short, permuted_read, Groups, Kind, Permuted, Pipeline, MAX_FOLD,
};
use super::Way;
use crate::backend::voyager::hardware::{ceil, Hardware};
use crate::backend::voyager::program::{reorders, OpId, OpKind, Pool, Reduction, ValueId};
use crate::backend::voyager::refusal::Refusal;
use crate::codegen::plan::*;
use std::cell::Cell;

/// What a tile on chip holds: a value of the program or, numbered behind
/// those, a part of one that only the runs make.
pub type Kept = usize;
pub type RunId = usize;

/// What two runs of one reduction hand on, a table an op keeps, or the tile of
/// a product's operand, which its own load brings.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub name: Stem,
    pub tile: Tile,
    /// The value whose dtypes it has.
    pub like: ValueId,
}

/// A slice that is read as a window of the tile it cuts.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    pub dim: usize,
    pub start: i64,
    pub step: i64,
}

/// What no tile changes about a kernel, by op or by value.
#[derive(Clone, Debug)]
pub struct Links {
    /// The ops the runs compute, in order: those no load does.
    pub computed: Vec<OpId>,
    /// Of the computed ops alone.
    pub readers: Vec<Vec<OpId>>,
    pub returned: Vec<bool>,
    pub cuts: Vec<Option<Cut>>,
    /// What the op that makes a value works on, or the value itself.
    pub sources: Vec<ValueId>,
    /// The values a copy brings: inputs, and what loads make of them.
    pub loaded: Vec<bool>,
}

impl Links {
    pub fn new(draft: &Draft, loads: &[Load], matrix: Option<&Matrix>) -> Self {
        let program = &draft.program;
        let count = program.values.len();
        let by_load = |op: &OpId| loads.iter().any(|load| load.ops.contains(op));
        let order = program.main().order.iter().copied();
        let computed: Vec<OpId> = match matrix {
            Some(matrix) => matrix.computed(),
            None => order.filter(|op| !by_load(op)).collect(),
        };
        let source = |v| program.maker(v).and_then(|op| program.source(op));
        let mut links = Self {
            sources: (0..count).map(|v| source(v).unwrap_or(v)).collect(),
            readers: vec![vec![]; count],
            returned: (0..count).map(|v| draft.returns(v)).collect(),
            cuts: vec![None; count],
            loaded: vec![false; count],
            computed,
        };
        let computed = |op: &&OpId| links.computed.contains(op);
        for &op in program.main().order.iter().filter(computed) {
            let product = matrix.filter(|matrix| matrix.op == op);
            let taken = product.iter().flat_map(|matrix| &matrix.operands);
            let taken = taken.map(|operand| operand.value);
            for value in program[op].operands().chain(taken) {
                if links.readers[value].last() != Some(&op) {
                    links.readers[value].push(op);
                }
            }
            if let OpKind::Slice { dim, start, step } = program[op].kind {
                if !program.is_view(op) {
                    links.cuts[program[op].results[0]] = Some(Cut { dim, start, step });
                }
            }
        }
        let landed = loads.iter().map(|load| load.value);
        for value in program.main().inputs.iter().copied().chain(landed) {
            links.loaded[value] = true;
        }
        links
    }
}

/// Where the operands of an item come from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Takes {
    /// They are those of an op of the kernel.
    Op(OpId),
    /// One value or part, which the run reads or holds.
    Kept(Kept),
    /// What the item before makes.
    Last,
    /// What the item before makes or, in front of all, the run reads first, and
    /// the sum of the rounds before this one.
    Sum(Kept),
}

/// An op of a run.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub what: TileOp,
    pub takes: Takes,
    pub gives: Option<Kept>,
    pub placed: Placed,
    /// The tensors it reads beside the value on the pipeline.
    pub streams: usize,
    /// The dims it is computed on, several of the tile taken as one.
    pub groups: Option<Groups>,
    /// It goes by the name of its op, unlike a product and what each of
    /// several rounds makes.
    pub named: bool,
}

/// One trip through the pipeline.
#[derive(Clone, Debug, Default)]
pub struct Run {
    /// In the order they are asked for; a part with the window that is read.
    pub reads: Vec<(Kept, Option<Window>)>,
    pub items: Vec<Item>,
    /// So many renames and casts at the end wait for an op that takes a place.
    waiting: usize,
    /// The value a dequantize scales for the add behind it, which takes both
    /// in one stage.
    scaled: Option<ValueId>,
    pub pipeline: Pipeline,
    pub on: Steps,
    /// It holds a part of a reduction that several runs compute.
    split: bool,
    /// Its last op has several results.
    several: bool,
    /// The values it ends with.
    pub gives: Vec<Kept>,
    pub tables: Vec<(Table, Kept)>,
    /// Where they go: each to a tile of its own or into a run of a cat's.
    pub writes: Vec<(Kept, Kept, Option<Window>)>,
    pub units: Units,
    /// It computes the product.
    pub multiplies: bool,
}
impl Reset for Run {
    fn reset(&mut self) {
        self.reads.clear();
        self.items.clear();
        self.gives.clear();
        self.tables.clear();
        self.writes.clear();
        self.waiting = 0;
        self.scaled = None;
        self.pipeline = Pipeline::default();
        self.on = Steps::default();
        (self.split, self.several) = (false, false);
        self.multiplies = false;
        self.units = Units {
            vector: true,
            ..Units::default()
        };
    }
}
impl Run {
    pub fn copy(&mut self, other: &Self) {
        self.reset();
        self.reads.extend_from_slice(&other.reads);
        self.items.extend_from_slice(&other.items);
        self.gives.extend_from_slice(&other.gives);
        self.tables.extend_from_slice(&other.tables);
        self.waiting = other.waiting;
        self.pipeline = other.pipeline;
        self.units = other.units;
        self.multiplies = other.multiplies;
    }
    /// Names what its last op makes.
    pub fn end_with(&mut self, kept: Kept) {
        if let Some(last) = self.items.last_mut() {
            last.gives = Some(kept);
        }
        self.waiting = 0;
        self.gives.clear();
        self.gives.push(kept);
    }
    pub fn read(&mut self, kept: Kept) {
        if !self.reads.iter().any(|&(known, _)| known == kept) {
            self.reads.push((kept, None));
        }
    }
}

/// The runs of one tile, and what they do with its values.
#[derive(Clone, Debug, Default)]
pub struct Assembly {
    pub runs: Recycled<Run>,
    /// The runs still taking ops, the oldest value first.
    pub open: Vec<RunId>,
    /// The others, in the order they ended, which is how they run.
    pub done: Vec<RunId>,
    pub parts: Vec<Part>,
    /// By value: the view it is read through, of a tile that holds its source.
    pub renames: Vec<Option<OpId>>,
    /// The runs that only rename, read by others: what each gives and reads.
    pub viewed: Vec<(ValueId, ValueId)>,
    /// The results that are views and slices of what other tiles hold, in the
    /// order they were found.
    pub stored: Vec<ValueId>,
    /// By value: the run that computes it once more for each of its readers.
    again: Vec<Option<RunId>>,
    chains: Recycled<Run>,
    /// By value: the steps on which it is there, when not on every one.
    ready: Vec<Steps>,
    /// By value: its run reads or repeats rows that are not whole vectors.
    short: Vec<bool>,
    /// By value: its tile holds the reciprocals.
    inverted: Vec<bool>,
    /// By operand of the product: the tile it is read from.
    pub operands: Vec<Kept>,
    /// The sparse matrix that a product reads or a quantize makes.
    pub sparse: Option<SparseTiles>,
    /// The runs that sum up the product, while the last of them takes ops.
    pub rounds: Option<Rounds>,
    /// The steps on which an op runs whatever it reads.
    pub on: Steps,
}

impl Assembly {
    /// The value whose tile a read comes from, below its views and slices.
    pub fn holder(&self, links: &Links, mut kept: Kept) -> Kept {
        while kept < self.renames.len()
            && (self.renames[kept].is_some() || links.cuts[kept].is_some())
        {
            kept = links.sources[kept];
        }
        kept
    }
    /// Whether a run reads or writes the tile that holds a value.
    pub fn uses(&self, links: &Links, id: RunId, kept: Kept) -> bool {
        let run = &self.runs[id];
        run.writes.iter().any(|w| w.1 == kept)
            || (run.reads.iter()).any(|&(read, _)| self.holder(links, read) == kept)
    }
    /// Whether a run writes all of a value into a tile of its own.
    pub fn is_written(&self, value: ValueId) -> bool {
        let written = |&id: &RunId| self.runs[id].writes.iter().any(|w| w.1 == value);
        self.done.iter().any(written)
    }
}

/// The place of an op in a pipeline.
pub struct Fit {
    pipeline: Pipeline,
    kind: Kind,
    placed: Placed,
    streams: usize,
    groups: Option<Groups>,
}

/// Why an op has no place.
pub enum Misfit {
    /// Nothing in the pipeline computes it.
    Kind,
    /// No fetch permutes this tile.
    Order,
    /// Its stage is taken, with so many tensors to stream.
    Stage(usize),
    /// The side fetch cannot walk its operand.
    Walk,
}

pub struct Assembler<'a> {
    pub way: &'a Way,
    pub links: &'a Links,
    pub hardware: &'a Hardware,
    pub plan: &'a Plan,
    /// By value: the part of it one step holds.
    pub tiles: &'a [Result<Tile, Refusal>],
    /// The first value asked for whose tile is refused. What a run needs is
    /// asked for in the order it is needed, which decides what is named.
    pub refused: Cell<Option<ValueId>>,
    pub at: &'a mut Assembly,
}

const TILES: &str = "(decided: fusion README, One loop per kernel, Tiles)";
const FOLD: &str = "(RTL src/Params.h, reduce_count)";
pub const WALKS: &str = "toolchain limit: a side fetch walks the op's result, its dims of one element dropped, in at most 6 dims on fetch 1 and 3 on fetch 2, and the operand in at most 3; adjacent dims fold only when every operand is whole or one element along both (toolchain/VectorOps.h broadcast_shape, set_vector_fetch_1, set_vector_fetch_2; runtime/Utils.h pad_shape_to_ndim); and a fetch repeats whole vectors of the operand only (RTL src/vector_unit/VectorFetch.h, vector_fetch_1/2_broadcast)";

impl<'a> Assembler<'a> {
    pub fn draft(&self) -> &'a Draft {
        &self.way.draft
    }
    pub fn operands(&self, op: OpId) -> impl Iterator<Item = ValueId> + 'a {
        let draft = self.draft();
        let operands = draft.program[op].operands();
        operands.filter(move |&v| !draft.is_whole(v))
    }
    pub fn results(&self, op: OpId) -> &'a [ValueId] {
        &self.draft().program[op].results
    }
    fn name(&self, value: ValueId) -> &'a str {
        &self.draft().program.values[value].name
    }
    pub fn tile(&self, value: ValueId) -> Result<&'a Tile, Refusal> {
        self.tiles[value].as_ref().map_err(Clone::clone)
    }
    /// The sizes of a tile. Those of the whole value when its tile is refused,
    /// which ends the assembly at the next `check_asked`.
    pub fn sizes(&self, kept: Kept) -> Dims {
        if let Some(Err(_)) = self.tiles.get(kept) {
            self.refused.set(self.refused.get().or(Some(kept)));
        }
        self.sizes_unasked(kept)
    }
    fn sizes_unasked(&self, kept: Kept) -> Dims {
        match self.tiles.get(kept) {
            Some(Ok(tile)) => sizes_of(tile),
            Some(Err(_)) => {
                let shape = self.draft().program.shape(kept).iter().copied();
                Few::collect(shape).unwrap_or_default()
            }
            None => sizes_of(&self.at.parts[kept - self.tiles.len()].tile),
        }
    }
    /// The refusal of the first tile asked for that has one, or else what was
    /// found with the others.
    pub fn check_asked<T>(&self, found: Result<T, Refusal>) -> Result<T, Refusal> {
        match self.refused.take() {
            Some(value) => self.tile(value).and(found),
            None => found,
        }
    }
    pub fn elements(&self, value: ValueId) -> i64 {
        self.sizes(value).iter().product()
    }

    /// Splits the kernel's ops into runs.
    pub fn assemble(&mut self) -> Result<(), Refusal> {
        let count = self.tiles.len();
        let at = &mut *self.at;
        at.runs.clear();
        at.chains.clear();
        at.open.clear();
        at.done.clear();
        at.parts.clear();
        at.renames.clear();
        at.renames.resize(count, None);
        at.viewed.clear();
        at.stored.clear();
        at.again.clear();
        at.again.resize(count, None);
        at.ready.clear();
        at.ready.resize(count, Steps::default());
        at.short.clear();
        at.short.resize(count, false);
        at.inverted.clear();
        at.inverted.resize(count, false);
        at.operands.clear();
        at.sparse = None;
        at.rounds = None;
        at.on = Steps::default();
        match &self.way.matrix {
            None => match &self.way.packer {
                Some(packer) => {
                    let packed = self.pack(packer);
                    self.check_asked(packed)?;
                }
                None => self.take(&self.links.computed)?,
            },
            Some(matrix) => {
                self.take(&matrix.before)?;
                for group in &matrix.beside {
                    self.at.on = self.steps_beside(group)?;
                    self.take(group)?;
                }
                self.at.on = Steps::default();
                let behind = self.multiply(matrix);
                let behind = self.check_asked(behind)?;
                self.take(behind)?;
                self.check_rows_apart(matrix)?;
                self.count_units(matrix);
            }
        }
        for place in 0..self.at.done.len() {
            let followed = self.follow_slices(self.at.done[place]);
            self.check_asked(followed)?;
        }
        let joined = self.check_cats();
        self.check_asked(joined)
    }

    /// Gives ops their runs, one after another, and ends those, the oldest
    /// first.
    pub fn take(&mut self, ops: &[OpId]) -> Result<(), Refusal> {
        for (place, &op) in ops.iter().enumerate() {
            let result = self.results(op)[0];
            let placed = match self.draft().program[op].kind {
                OpKind::Cat { .. } => self.join_pieces(op),
                _ if self.links.cuts[result].is_some() => Ok(()),
                _ => self.place(op, ops.get(place + 1).copied()),
            };
            self.check_asked(placed)?;
        }
        while let Some(&oldest) = self.at.open.first() {
            let ended = self.end(oldest);
            self.check_asked(ended)?;
        }
        let stored = self.check_returned_slices(ops);
        self.check_asked(stored)
    }

    /// Lets a run that works on a slice of a dim the tile cuts do so on the
    /// steps alone whose tile lies in the slice.
    fn follow_slices(&mut self, id: RunId) -> Result<(), Refusal> {
        let run = &self.at.runs[id];
        let made = run.items.iter().filter_map(|item| item.gives);
        let writes = run.writes.iter().map(|&(what, ..)| what);
        let reads = run.reads.iter().map(|&(read, _)| read);
        let values = made
            .chain(reads)
            .chain(writes)
            .filter(|&v| v < self.tiles.len());
        let mut found: Option<(usize, Steps)> = None;
        for value in values.clone() {
            let stepped = self.cut(value).is_some_and(|cut| cut.step != 1);
            self.check_window(value, stepped && !self.is_loaded(value))?;
            let Some((_, axis)) = self.way.space.moving_slice(value, self.plan) else {
                continue;
            };
            let steps = self.way.slice_steps(value, self.tiles, self.plan)?;
            if found.is_some_and(|(_, known)| known != steps) {
                return Err(Refusal::unbuilt(
                    "a pass reads runs that move with the grid on different steps; such a pass is not built",
                ));
            }
            found = Some((axis, steps));
        }
        let Some((axis, steps)) = found else {
            return Ok(());
        };
        for value in values {
            let mut entries = self.way.space.of(value).into_iter().flatten();
            let moves = entries.any(|entry| entry.axis() == Some(axis));
            if moves && self.way.space.moving_slice(value, self.plan).is_none() {
                return Err(Refusal::unbuilt(format!(
                    "a pass computes on a run that moves with the grid and on {}, which every step holds; such a pass is not built",
                    self.name(value)
                )));
            }
        }
        let run = &mut self.at.runs[id];
        for &condition in steps.iter() {
            if !run.on.contains(&condition) {
                run.on.push(condition)?;
            }
        }
        Ok(())
    }

    /// Gives one op its run. `next` is the op behind it.
    fn place(&mut self, op: OpId, next: Option<OpId>) -> Result<(), Refusal> {
        let mut taken = None;
        // Nothing can read a repeated value from a tile, so a run that only
        // repeats one is asked first.
        'open: for repeating in [true, false] {
            for id in (0..self.at.open.len()).rev() {
                let id = self.at.open[id];
                if self.only_repeats(&self.at.runs[id]) == repeating {
                    taken = self.join(id, op, next)?;
                    if taken.is_some() {
                        break 'open;
                    }
                }
            }
        }
        let id = match taken {
            Some(id) => id,
            None if self.join_finished(op) => return Ok(()),
            None => self.open(op)?,
        };
        self.end_read(op, Some(id), None)?;
        self.at.open.retain(|&other| other != id);
        self.at.open.push(id);
        self.keep_reciprocal(id);
        // A view of one of several values does not end their run.
        match self.results(op).len() < self.at.runs[id].gives.len() {
            true => Ok(()),
            false => self.end_returned(id),
        }
    }
    /// Ends a run whose values are all results.
    pub fn end_returned(&mut self, id: RunId) -> Result<(), Refusal> {
        let ended = |&v: &Kept| self.links.returned.get(v) == Some(&true);
        match self.at.runs[id].gives.iter().all(ended) {
            true => self.end(id),
            false => Ok(()),
        }
    }

    /// Ends the runs whose values an op reads from tiles, the newest first,
    /// and the one that `gave` its last ops away.
    fn end_read(
        &mut self,
        op: OpId,
        but: Option<RunId>,
        gave: Option<RunId>,
    ) -> Result<(), Refusal> {
        for place in (0..self.at.open.len()).rev() {
            let id = self.at.open[place];
            let read = |v| self.at.runs[id].gives.contains(&self.below(v));
            if Some(id) == gave || Some(id) != but && self.operands(op).any(read) {
                self.end(id)?;
            }
        }
        Ok(())
    }

    /// The value whose tile holds a slice, or the value itself.
    fn below(&self, mut value: ValueId) -> ValueId {
        while self.links.cuts[value].is_some() {
            value = self.links.sources[value];
        }
        value
    }
    /// Whether a run does nothing but repeat a tile.
    fn only_repeats(&self, run: &Run) -> bool {
        let program = &self.draft().program;
        let expands = |item: &Item| match item.takes {
            Takes::Op(op) => program[op].kind == OpKind::Expand,
            _ => false,
        };
        let sliced = |&(v, _): &(Kept, _)| self.cut(v).is_some();
        self.only_renames(run) && run.items.iter().any(expands) && !run.reads.iter().any(sliced)
    }
    fn only_renames(&self, run: &Run) -> bool {
        let renames = |item: &Item| match item.takes {
            Takes::Op(op) => self.kind(op, None) == Some(Kind::Rename),
            _ => false,
        };
        run.items.iter().all(renames)
    }
    fn cut(&self, kept: Kept) -> Option<Cut> {
        self.links.cuts.get(kept).copied().flatten()
    }
    fn reads_slice(&self, op: OpId) -> bool {
        self.operands(op).any(|v| self.cut(v).is_some())
    }
    pub fn returned(&self, value: ValueId) -> bool {
        self.links.returned[value]
    }
    /// The op that alone reads a value, which is no result.
    pub fn only_reader(&self, value: ValueId) -> Option<OpId> {
        match self.links.readers[value][..] {
            [reader] if !self.returned(value) => Some(reader),
            _ => None,
        }
    }

    /// What an op asks of the pipeline on this tile, where a permute may move
    /// nothing and a divisor may be kept as its reciprocal.
    pub fn kind(&self, op: OpId, value: Option<ValueId>) -> Option<Kind> {
        let program = &self.draft().program;
        let kind = self.draft().kind(op, value)?;
        Some(match (kind, &program[op].kind, program.source(op)) {
            (Kind::Permute, OpKind::Permute { order }, Some(source)) => {
                match reorders(order, &self.sizes(source)) {
                    true => Kind::Permute,
                    false => Kind::Rename,
                }
            }
            (Kind::Div, ..) if self.divides_by_reciprocal(op) => Kind::Mul,
            _ => kind,
        })
    }
    fn divides_by_reciprocal(&self, op: OpId) -> bool {
        let program = &self.draft().program;
        let divisor = program[op].operands().nth(1);
        matches!(program[op].kind, OpKind::Div { .. })
            && divisor.is_some_and(|by| self.at.inverted[by])
    }

    /// Lets an op flow into an open run, None when it cannot. The run that
    /// ends with its value, which is another one behind a long reduction.
    fn join(&mut self, id: RunId, op: OpId, next: Option<OpId>) -> Result<Option<RunId>, Refusal> {
        let run = &self.at.runs[id];
        if run.several {
            return Ok(self.join_result(id, op).then_some(id));
        }
        let value = run.gives[0];
        if !self.operands(op).any(|v| v == value) {
            return Ok(self.join_scaled(id, value, op, next)?.then_some(id));
        }
        let Some(fit) = self.flow(run, value, op)? else {
            return Ok(None);
        };
        if self.links.readers[value].len() > 1 {
            // The others compute the value again.
            let (chain, copy) = self.at.chains.add();
            copy.copy(run);
            self.at.again[value] = Some(chain);
        }
        self.add(id, op, fit).map(Some)
    }

    /// A view of one of several results: the run writes it viewed.
    fn join_result(&mut self, id: RunId, op: OpId) -> bool {
        let Some(source) = self.draft().program.source(op) else {
            return false;
        };
        let gives = &self.at.runs[id].gives;
        let Some(at) = gives.iter().position(|&v| v == source) else {
            return false;
        };
        let alone = self.only_reader(source) == Some(op);
        if !alone || self.kind(op, Some(source)) != Some(Kind::Rename) {
            return false;
        }
        let item = self.rename(op);
        let run = &mut self.at.runs[id];
        run.gives[at] = self.way.draft.program[op].results[0];
        run.items.push(item);
        true
    }

    /// A dequantize that only the next op reads, to add it to the value of the
    /// run: the stage scales and adds in one step.
    fn join_scaled(
        &mut self,
        id: RunId,
        value: ValueId,
        op: OpId,
        next: Option<OpId>,
    ) -> Result<bool, Refusal> {
        let program = &self.draft().program;
        let Some(source) = program.source(op) else {
            return Ok(false);
        };
        let scaled = self.results(op)[0];
        let run = &self.at.runs[id];
        let constant = self.draft().kind(op, Some(source)) == Some(Kind::Dequantize)
            && self.draft().streams(op, Some(source)) == 0;
        let known = self.at.again[source].is_some() || self.makes(run, source);
        let Some(next) = next.filter(|_| constant && !known) else {
            return Ok(false);
        };
        let adds = matches!(self.kind(next, Some(value)), Some(Kind::Add | Kind::Sub));
        let fits = adds
            && self.only_reader(scaled) == Some(next)
            && self.operands(next).any(|v| v == value)
            && self.draft().streams(next, Some(value)) == 1
            && self.reaches_result(next)
            && self.flow(run, value, next)?.is_some();
        if !fits {
            return Ok(false);
        }
        let run = &mut self.at.runs[id];
        run.read(source);
        run.scaled = Some(scaled);
        run.items.insert(
            run.items.len() - run.waiting,
            Item {
                what: TileOp::Op(op),
                takes: Takes::Op(op),
                gives: Some(scaled),
                placed: Placed::None,
                streams: 0,
                groups: None,
                named: true,
            },
        );
        Ok(true)
    }
    /// Whether what an op makes is read by one op after another up to a result.
    fn reaches_result(&self, mut op: OpId) -> bool {
        loop {
            let &[value] = self.results(op) else {
                return true;
            };
            match self.links.readers[value][..] {
                _ if self.returned(value) => return true,
                [reader] => op = reader,
                _ => return false,
            }
        }
    }

    /// Whether an item of a run gives a value.
    fn makes(&self, run: &Run, value: ValueId) -> bool {
        run.items.iter().any(|item| match item.takes {
            _ if item.gives == Some(value) => true,
            Takes::Op(op) => self.results(op).contains(&value),
            _ => false,
        })
    }

    fn is_elementwise(&self, op: OpId) -> bool {
        let kind = &self.draft().program[op].kind;
        kind.elementwise() || *kind == OpKind::Cast
    }
    /// Whether an op repeats a value along a dim of its own.
    fn repeats(&self, op: OpId, value: ValueId) -> bool {
        let given = |value| self.elements(value);
        self.is_elementwise(op) && given(value) < given(self.results(op)[0])
    }

    /// Whether the fetch of a run can repeat its tile for an op behind it.
    fn can_repeat(&self, run: &Run) -> bool {
        let holding = run.items.len() - run.waiting;
        let plain = |item: &Item| match item.takes {
            Takes::Op(_) if item.gives.is_some() && item.gives == run.scaled => true,
            Takes::Op(op) => item.streams == 0 && (self.is_elementwise(op) || self.is_view(op)),
            _ => false,
        };
        let sliced = |&(v, _): &(Kept, _)| self.cut(v).is_some();
        !run.reads.is_empty()
            && !run.reads.iter().any(sliced)
            && !run.pipeline.is_permuted()
            && !run.pipeline.is_reduced()
            && run.items[..holding].iter().all(plain)
    }
    /// A rename that repeats nothing.
    fn is_view(&self, op: OpId) -> bool {
        self.kind(op, None) == Some(Kind::Rename) && self.draft().program[op].kind != OpKind::Expand
    }

    /// The place of an op behind the value of a run, if that value needs no
    /// tile.
    fn flow(&self, run: &Run, value: ValueId, op: OpId) -> Result<Option<Fit>, Refusal> {
        if !self.flows_on(run, value, op) {
            return Ok(None);
        }
        let fit = self.fit(run, op, Some(value));
        if matches!(fit, Err(Misfit::Order)) {
            return Ok(None);
        }
        for &(read, _) in &run.reads {
            if self.cut(read).is_some() && !self.is_loaded(read) {
                self.way.slice_steps(read, self.tiles, self.plan)?;
                self.tile(read)?;
            }
        }
        let Ok(fit) = fit else {
            return Ok(None);
        };
        let made = |v: ValueId| {
            let inside = Some(v) != run.scaled && self.makes(run, v);
            v != value && (inside || self.at.again[v].is_some())
        };
        if self.reads_slice(op) || self.operands(op).any(made) {
            return Ok(None);
        }
        if matches!(fit.kind, Kind::Rename | Kind::Cast) {
            return Ok(Some(fit));
        }
        for &(read, _) in &run.reads {
            self.check_window(read, self.is_loaded(read))?;
        }
        Ok(self.streams_gaps(run, op).then_some(fit))
    }
    fn is_loaded(&self, slice: Kept) -> bool {
        self.cut(slice).is_some() && self.links.loaded[self.links.sources[slice]]
    }
    /// Refuses a slice along a dim the tile cuts, where `moves` says that no
    /// steps can stand for its window.
    fn check_window(&self, slice: Kept, moves: bool) -> Result<(), Refusal> {
        let Some(cut) = self.cut(slice).filter(|_| moves) else {
            return Ok(());
        };
        let source = self.links.sources[slice];
        let axis = self
            .way
            .space
            .of(source)
            .and_then(|entries| entries[cut.dim].axis());
        match axis {
            Some(axis) if self.sizes(source)[cut.dim] < self.draft().program.shape(source)[cut.dim] => {
                Err(Refusal::unbuilt(format!(
                    "a tile of {} cuts the dim {} is sliced along; a window that moves with the grid is not built",
                    self.plan.tile[axis],
                    self.name(source)
                )))
            }
            _ => Ok(()),
        }
    }
    /// Whether the pipeline can hand the value of a run to `op`, and to its
    /// other readers in runs of their own that compute it again.
    fn flows_on(&self, run: &Run, value: ValueId, op: OpId) -> bool {
        if self.repeats(op, value) && !self.can_repeat(run) {
            return false;
        }
        let others = self.links.readers[value].iter().filter(|&&r| r != op);
        for &reader in others {
            let kind = &self.draft().program[reader].kind;
            let moved = matches!(kind, OpKind::Cat { .. }) || self.is_cut(reader);
            let again = |v: ValueId| v != value && self.at.again[v].is_some();
            if moved
                || !run.on.is_empty()
                || run.split
                || run.multiplies
                || self.repeats(reader, value)
                || self.reads_slice(reader)
                || self.operands(reader).any(again)
                || self.fit(run, reader, Some(value)).is_err()
            {
                return false;
            }
        }
        true
    }
    fn is_cut(&self, op: OpId) -> bool {
        self.links.cuts[self.results(op)[0]].is_some()
    }

    /// The place of `op` in the pipeline of a run whose value it reads.
    pub fn fit(&self, run: &Run, op: OpId, value: Option<ValueId>) -> Result<Fit, Misfit> {
        let program = &self.draft().program;
        let kind = self.kind(op, value).ok_or(Misfit::Kind)?;
        let streams = self.draft().streams(op, value);
        let mut pipeline = run.pipeline;
        let sliced = |(read, _): (Kept, _)| self.cut(read).is_some();
        let placed = match (kind, &program[op].kind, program.source(op)) {
            (Kind::Permute, OpKind::Permute { order }, Some(source))
                if run.multiplies || self.stores_first(run, op, order, source) =>
            {
                let stores = !run.multiplies || self.writer_splits();
                let splits = stores && self.stores_split(order, &self.sizes(source));
                pipeline.permute_stored().filter(|_| splits)
            }
            (Kind::Permute, OpKind::Permute { order }, Some(source)) => {
                let sizes = self.sizes(source);
                let tiled = permuted_read(order, &sizes, self.hardware).ok_or(Misfit::Order)?;
                let rows = sizes.iter().rev().filter(|&&n| n > 1).nth(1);
                let how = match tiled {
                    false => Permuted::Rows,
                    true if rows == Some(&self.hardware.array[1]) => Permuted::Block,
                    true => Permuted::Blocks,
                };
                let others = run.reads.iter().filter(|&&(read, _)| read != source);
                match others.copied().any(sliced) || !self.permutes_window(source, tiled) {
                    true => None,
                    false => pipeline.permute(how),
                }
            }
            (Kind::Neg | Kind::Mul | Kind::Div, ..) if self.way.spares_stages => pipeline
                .scale_input(streams)
                .or_else(|| pipeline.take(kind, streams)),
            (Kind::Neg | Kind::Mul | Kind::Div, ..) if pipeline.is_activated() => None,
            (Kind::Alone, OpKind::Pool(pool), _) if self.keeps_fill(run, pool) => {
                pipeline.pool_behind_unary()
            }
            (Kind::Rsub, ..) if self.ends_on_input(op, value) => pipeline
                .take(kind, streams)
                .or_else(|| pipeline.subtract_turned(streams)),
            _ => pipeline.take(kind, streams),
        };
        let placed = placed.or_else(|| {
            let mut round = run.pipeline;
            let goes = self.way.goes_round && self.fits_round(op, value) && round.go_round();
            let placed = goes.then(|| round.take(kind, streams)).flatten()?;
            pipeline = round;
            Some(placed)
        });
        let placed = placed.ok_or(Misfit::Stage(streams))?;
        if run.pipeline.swaps_blocks() && !self.follows_blocks(op, value) {
            return Err(Misfit::Walk);
        }
        let groups = match (kind, placed) {
            (
                Kind::Add | Kind::Sub | Kind::Rsub | Kind::Mul | Kind::Div,
                Placed::Stage { fetch: Some(fetch) },
            ) => self.walk(run, op, value, fetch)?,
            _ => None,
        };
        Ok(Fit {
            pipeline,
            kind,
            placed,
            streams,
            groups,
        })
    }

    /// Whether a run computes only what leaves the fill around a pool's windows
    /// as it is: the lowest number for a maximum, 0 for a mean.
    fn keeps_fill(&self, run: &Run, pool: &Pool) -> bool {
        let program = &self.draft().program;
        let keeps = |item: &Item| match item.what {
            TileOp::Op(op) if program[op].kind == OpKind::Unary => {
                let name = program[op].symbol();
                name.starts_with("relu") || pool.max && name == "exp"
            }
            TileOp::Resize(..) | TileOp::View(_) => true,
            _ => false,
        };
        !run.items.is_empty() && run.items.iter().all(keeps)
    }

    /// Whether an op ends the kernel and reads only inputs beside `value`. Else
    /// a pass that starts with it has more stages left for what follows.
    fn ends_on_input(&self, op: OpId, value: Option<ValueId>) -> bool {
        let program = &self.draft().program;
        let mut others = program[op].operands().filter(|&v| Some(v) != value);
        others.all(|v| !self.draft().is_computed(v))
            && program.readers(self.results(op)[0]).next().is_none()
    }

    /// Whether an op can compute on the results of a fold in the same pass: one
    /// whole vector after another, with tiles of their size beside them.
    fn fits_round(&self, op: OpId, value: Option<ValueId>) -> bool {
        let Some(value) = value else {
            return false;
        };
        let results = self.elements(value);
        let same = |v: ValueId| self.elements(v) == results && self.cut(v).is_none();
        let mut beside = self.operands(op).filter(|&v| self.draft().is_stream(v));
        self.is_elementwise(op)
            && results % self.hardware.lanes == 0
            && same(self.results(op)[0])
            && beside.all(same)
    }

    /// Whether the side fetches read what `op` takes beside `value` block by
    /// block, as a swap brings it: tiles of the result's rows, whole or
    /// repeated.
    fn follows_blocks(&self, op: OpId, value: Option<ValueId>) -> bool {
        let result = self.sizes(self.results(op)[0]);
        let beside = |&v: &ValueId| Some(v) != value && self.draft().is_stream(v);
        self.operands(op).filter(beside).all(|v| {
            let sizes = self.sizes(v);
            self.cut(v).is_none() && sizes.last() == result.last()
        })
    }

    /// Whether the main fetch permutes what it reads of a tile: all of it, or a
    /// window of whole vectors. It swaps a window of columns only where its
    /// stride leads from the last block of a row to the next row.
    fn permutes_window(&self, value: ValueId, swaps: bool) -> bool {
        let Some(cut) = self.cut(value) else {
            return true;
        };
        let (sizes, lanes) = (self.sizes(value), self.hardware.array[1]);
        if cut.step != 1 || cut.dim + 1 != sizes.len() {
            return cut.step == 1;
        }
        let pitch = self.sizes(self.links.sources[value])[cut.dim];
        let width = sizes[cut.dim];
        cut.start % lanes == 0
            && width % lanes == 0
            && (!swaps || units::strides_to(width, pitch, lanes))
    }

    /// Whether this way of planning lets the writer behind the product permute.
    fn writer_splits(&self) -> bool {
        self.way.matrix.as_ref().is_some_and(|m| m.stores_split)
    }

    /// Whether a run beside the product lets the output writer permute: only a
    /// result, on the tile it reads.
    fn stores_first(&self, run: &Run, op: OpId, order: &[usize], source: ValueId) -> bool {
        self.way.matrix.is_some()
            && self.returned(self.results(op)[0])
            && self.only_renames(run)
            && self.stores_split(order, &self.sizes(source))
    }

    /// Whether the output writer stores what this permute makes of a tile. It
    /// counts the elements of one head's rows, and those of one row's heads,
    /// with 16 bits.
    fn stores_split(&self, order: &[usize], sizes: &Dims) -> bool {
        const ELEMENTS: i64 = 1 << 16;
        let Some(first) = sizes.len().checked_sub(3) else {
            return false;
        };
        let depth = sizes[first + 2];
        swaps_heads(order, sizes, self.hardware)
            && sizes[..first].iter().all(|&n| n == 1)
            && sizes[first] * depth <= ELEMENTS
            && sizes[first + 1] * depth <= ELEMENTS
    }

    /// How a side fetch walks the operand of `op` beside `value`.
    fn walk(
        &self,
        run: &Run,
        op: OpId,
        value: Option<ValueId>,
        fetch: u8,
    ) -> Result<Option<Groups>, Misfit> {
        let lanes = self.hardware.array[1];
        let mut result = self.sizes(self.results(op)[0]);
        let mut operands: Few<Dims> = Few::default();
        let mut beside = 0;
        for operand in self.operands(op) {
            let sizes = self.sizes(operand);
            if Some(operand) != value && self.draft().is_stream(operand) {
                beside = operands.len();
                // The one stride that skips the gaps repeats nothing.
                if self.gaps_of(operand).is_some() && sizes != result {
                    return Err(Misfit::Walk);
                }
            }
            operands.push(sizes).map_err(|_| Misfit::Walk)?;
        }
        let ends_short = |v: ValueId| {
            let mut open = self.at.open.iter().map(|&id| &self.at.runs[id]);
            open.any(|run| run.gives.contains(&v) && self.is_short_run(run))
        };
        let short = |v: ValueId| self.is_short(v) || self.at.short[v] || ends_short(v);
        let padded = self.operands(op).any(short)
            || run
                .reads
                .iter()
                .any(|&(v, _)| v < self.tiles.len() && short(v))
            || self.repeats_short_rows(op);
        let row = result.last().copied().unwrap_or(1);
        if padded && row % lanes != 0 {
            let whole = ceil(row, lanes) * lanes;
            for sizes in operands.iter_mut().chain([&mut result]) {
                if let Some(last) = sizes.last_mut().filter(|last| **last == row) {
                    *last = whole;
                }
            }
        }
        let vector = self.hardware.lanes;
        let groups = units::side_walk(&result, &operands, beside, fetch, vector);
        let groups = groups.map_err(|()| Misfit::Walk)?;
        if groups.is_some() && self.reads_slice(op) {
            return Err(Misfit::Walk);
        }
        Ok(groups)
    }

    /// Whether a slice is read in rows that are no whole vectors.
    fn is_short(&self, value: ValueId) -> bool {
        if self.cut(value).is_none_or(|cut| cut.step != 1) {
            return false;
        }
        let row = self.sizes(value).last().copied().unwrap_or(1);
        let run = self.gaps_of(value).map(|(_, run)| run);
        run == Some(row) && row % self.hardware.array[1] != 0
    }
    /// Whether a run reads or repeats rows that are not whole vectors.
    fn is_short_run(&self, run: &Run) -> bool {
        let reads = run.reads.iter().any(|&(read, _)| self.is_short(read));
        let repeats = |item: &Item| match item.takes {
            Takes::Op(op) => self.repeats_short_rows(op),
            _ => false,
        };
        reads || run.items.iter().any(repeats)
    }
    /// The gaps between the rows of a slice in the tile it is read from.
    fn gaps_of(&self, value: Kept) -> Option<(i64, i64)> {
        let cut = self.cut(value)?;
        let mut window = Window::along(cut.dim, cut.start, &self.sizes(value));
        window.step[cut.dim] = cut.step;
        gaps(&self.sizes(self.links.sources[value]), &window)
    }

    /// Whether an op repeats a row that only whole vectors of padding let a
    /// fetch repeat.
    fn repeats_short_rows(&self, op: OpId) -> bool {
        if !self.is_elementwise(op) {
            return false;
        }
        let result = self.sizes(self.results(op)[0]);
        self.operands(op)
            .any(|v| repeats_padded(&self.sizes(v), &result, self.hardware))
    }

    /// Whether the fetches still stream the windows with gaps that a run reads
    /// once `op` stands behind it: the main fetch any, the others by a stride.
    fn streams_gaps(&self, run: &Run, op: OpId) -> bool {
        let program = &self.draft().program;
        if run.multiplies {
            // The main fetch waits for the product.
            let beside = run.reads.iter().map(|&(kept, _)| kept);
            let mut beside = beside
                .filter(|kept| !self.at.operands.contains(kept))
                .chain(self.operands(op));
            return beside.all(|kept| self.gaps_of(kept).is_none());
        }
        let mut known: Vec<(Kept, Source)> = vec![];
        let mut gapped: Vec<Option<(i64, i64)>> = vec![];
        for &(kept, window) in &run.reads {
            known.push((kept, Source::Read(gapped.len())));
            gapped.push(match window {
                Some(window) => gaps(&self.sizes(kept), &window),
                None => self.gaps_of(kept),
            });
        }
        for value in self.operands(op).filter(|&v| self.draft().is_stream(v)) {
            if known.iter().all(|&(of, _)| of != value) && !self.makes(run, value) {
                known.push((value, Source::Read(gapped.len())));
                gapped.push(self.gaps_of(value));
            }
        }
        if gapped.iter().all(Option::is_none) {
            return true;
        }
        let find = |known: &[(Kept, Source)], kept: Kept| {
            let found = known.iter().rev().find(|(of, _)| *of == kept);
            found.map_or(Source::None, |&(_, source)| source)
        };
        let mut steps: Vec<Step> = vec![];
        let mut last = Source::Read(0);
        for (place, item) in run.items.iter().chain([&self.rename(op)]).enumerate() {
            let (role, operands): (_, Vec<Source>) = match item.takes {
                Takes::Op(op) => {
                    let operands = program[op].operands().map(|v| find(&known, v));
                    (Role::of(&program[op].kind), operands.collect())
                }
                Takes::Kept(kept) => (Role::Other, vec![find(&known, kept)]),
                Takes::Last | Takes::Sum(..) => (Role::Other, vec![last]),
            };
            let viewed = match item.what {
                TileOp::Resize(op, _) => self.kind(op, None) == Some(Kind::Rename),
                TileOp::View(_) => true,
                _ => false,
            };
            last = match operands.first() {
                Some(&source) if viewed => source,
                _ => {
                    steps.push(Step {
                        place,
                        role,
                        operands,
                    });
                    Source::Made(steps.len() - 1)
                }
            };
            known.extend(item.gives.map(|kept| (kept, last)));
        }
        let main = main_stream(&steps, |read| gapped[read].is_some());
        let lanes = self.hardware.array[1];
        gapped.iter().enumerate().all(|(read, gaps)| {
            Some(read) == main || gaps.is_none_or(|gaps| units::strides_over(gaps, lanes))
        })
    }

    fn rename(&self, op: OpId) -> Item {
        let result = self.results(op)[0];
        let kept = matches!(self.draft().program[op].kind, OpKind::Clone { .. });
        Item {
            what: match kept {
                true => TileOp::Op(op),
                false => TileOp::Resize(op, self.sizes_unasked(result)),
            },
            takes: Takes::Op(op),
            gives: Some(result),
            placed: Placed::None,
            streams: 0,
            groups: None,
            named: true,
        }
    }

    /// Puts an op where it fits. The run that then ends with its value.
    pub fn add(&mut self, id: RunId, op: OpId, fit: Fit) -> Result<RunId, Refusal> {
        let draft = self.draft();
        let results = self.results(op);
        let made: Vec<ValueId> = self
            .operands(op)
            .filter(|&v| !self.makes(&self.at.runs[id], v))
            .collect();
        if let OpKind::Pool(pool) = &draft.program[op].kind {
            self.check_halo(op, pool)?;
        }
        let run = &mut self.at.runs[id];
        made.into_iter().for_each(|v| run.read(v));
        run.pipeline = fit.pipeline;
        match fit.kind {
            Kind::Reduce | Kind::Accumulate => return self.reduce(id, op, fit.placed),
            Kind::Rename | Kind::Cast => run.waiting += 1,
            _ => {
                run.waiting = 0;
                run.scaled = None;
                if !run.on.is_empty() {
                    results.iter().for_each(|&v| self.at.ready[v] = run.on);
                }
            }
        }
        let mut item = self.rename(op);
        if fit.kind != Kind::Rename {
            item.what = match &draft.program[op].kind {
                OpKind::Div { .. } if self.divides_by_reciprocal(op) => TileOp::Multiply,
                // The load of the pool that opens a kernel pads its tile.
                OpKind::Pool(_) if self.way.opens(op) => TileOp::Unpadded(op),
                _ => TileOp::Op(op),
            };
        }
        let several = results.len() > 1;
        if several {
            item.gives = None;
        }
        item.placed = fit.placed;
        item.streams = fit.streams;
        item.groups = fit.groups;
        match fit.kind {
            Kind::Expanded => self.keep_statistics(id, op)?,
            Kind::BlockQuantize { .. } => {
                let row = self.sizes(draft.program.source(op).unwrap_or_default());
                let row = row.last().copied().unwrap_or(1);
                self.check_whole(draft.program[op].symbol(), row, self.hardware.array[1])?;
            }
            _ => {}
        }
        let run = &mut self.at.runs[id];
        run.items.push(item);
        run.several = several;
        run.gives.clear();
        run.gives.extend_from_slice(results);
        Ok(id)
    }

    /// Refuses a pool whose windows read past the tile of another op.
    fn check_halo(&self, op: OpId, pool: &Pool) -> Result<(), Refusal> {
        let program = &self.draft().program;
        let Some(source) = program.source(op).filter(|_| !self.way.opens(op)) else {
            return Ok(());
        };
        let window = &pool.window;
        for (i, dim) in pool.slides().into_iter().enumerate() {
            let taps = window.dilation[i] * (window.size[i] - 1) + 1;
            let apart = window.padding[i] == 0 && taps <= window.stride[i];
            let entry = self.way.space.of(source).map(|entries| entries[dim]);
            let Some(axis) = entry.and_then(|entry| entry.axis()) else {
                continue;
            };
            let size = self.plan.tile[axis];
            if size < self.way.space.lengths[axis] && !apart {
                return Err(Refusal::limit(format!(
                    "a tile of {size} cuts the windows of {}, which read taps of the neighbouring tile, and the fetch pads a tap outside its tile (RTL src/vector_unit/VectorFetch.h, the in_bound test of VectorFetch::send_request_0); a pool's halo on a cut tile is left for later (decided: fusion README, Special rules, Pools)",
                    program[op].symbol()
                )));
            }
        }
        Ok(())
    }

    /// A view of what a finished run wrote, when nothing else reads that: the
    /// run writes the view.
    fn join_finished(&mut self, op: OpId) -> bool {
        let Some(source) = self.draft().program.source(op) else {
            return false;
        };
        if self.kind(op, Some(source)) != Some(Kind::Rename) || self.only_reader(source) != Some(op)
        {
            return false;
        }
        let writes = |&&id: &&RunId| {
            let writes = &self.at.runs[id].writes;
            writes
                .iter()
                .any(|&(what, into, _)| (what, into) == (source, source))
        };
        let Some(&id) = self.at.done.iter().find(writes) else {
            return false;
        };
        let item = self.rename(op);
        let result = self.results(op)[0];
        let run = &mut self.at.runs[id];
        run.items.push(item);
        for (what, into, _) in run.writes.iter_mut().filter(|w| w.0 == source) {
            (*what, *into) = (result, result);
        }
        self.at.short[result] = self.at.short[source];
        true
    }

    /// Opens a run for an op whose operands lie in tiles.
    fn open(&mut self, op: OpId) -> Result<RunId, Refusal> {
        let window = self.operands(op).find(|&v| self.cut(v).is_some());
        let again = self.operands(op).find(|&v| self.at.again[v].is_some());
        let chain = again.and_then(|v| self.at.again[v]);
        let folded = |chain: RunId| {
            let mut items = self.at.chains[chain].items.iter();
            items.any(|item| item.groups.is_some())
        };
        let giver = match window.is_none() && chain.is_none_or(folded) {
            true => self.giver(op),
            false => None,
        };
        let (id, run) = self.at.runs.add();
        if let Some(chain) = chain {
            run.copy(&self.at.chains[chain]);
            // It keeps its statistics in tiles of its own.
            for (_, table) in &mut run.tables {
                self.at.parts.push(self.at.parts[*table - self.tiles.len()]);
                *table = self.tiles.len() + self.at.parts.len() - 1;
            }
        }
        if let Some(giver) = giver {
            self.hand_over(giver, id);
        }
        let streamed = self.operands(op).find(|&v| self.draft().is_stream(v));
        let value = window
            .or(again)
            .or(streamed)
            .or_else(|| self.draft().program.source(op));
        if let Some(window) = window {
            self.at.runs[id].read(window);
        }
        self.end_read(op, None, giver)?;
        let run = &self.at.runs[id];
        let fit = self.fit(run, op, value);
        let fit = fit.map_err(|misfit| self.refuse(op, misfit))?;
        let mut on = self.at.on;
        for value in self.operands(op) {
            let ready = self.at.ready[value];
            if ready.len() > on.len() {
                on = ready;
            }
        }
        self.at.runs[id].on = on;
        if !on.is_empty() {
            for &result in self.results(op) {
                self.at.ready[result] = on;
            }
        }
        let ends = self.add(id, op, fit)?;
        // A rename or cast that opens a run on a tile waits for nothing.
        if !self.at.runs[id].reads.is_empty() {
            self.at.runs[id].waiting = 0;
        }
        Ok(ends)
    }

    pub fn refuse(&self, op: OpId, misfit: Misfit) -> Refusal {
        let op_ = &self.draft().program[op];
        match misfit {
            Misfit::Kind => units::no_stage(op_),
            Misfit::Order => Refusal::limit(format!(
                "{} is a permute no fetcher reads on this tiling; {}",
                op_.name,
                units::permuted_reads()
            )),
            Misfit::Stage(streams) => units::no_place(op_, streams),
            Misfit::Walk => {
                let result = self.sizes(self.results(op)[0]);
                let operands = self.operands(op).map(|v| format!("{:?}", &*self.sizes(v)));
                let operands: Vec<String> = operands.collect();
                Refusal::limit(format!(
                    "{} on {:?} reads [{}], and no fold of its dims fits its side fetch; {WALKS}",
                    op_.name,
                    &*result,
                    operands.join(", ")
                ))
            }
        }
    }

    /// The newest open run with renames and casts at its end that only `op`
    /// reads.
    fn giver(&self, op: OpId) -> Option<RunId> {
        let gives = |&&id: &&RunId| {
            let run = &self.at.runs[id];
            let value = run.gives[0];
            run.waiting > 0
                && self.operands(op).any(|v| v == value)
                && self.only_reader(value) == Some(op)
        };
        self.at.open.iter().rev().find(gives).copied()
    }
    /// Moves the ops that wait at the end of a run to the head of another.
    fn hand_over(&mut self, from: RunId, to: RunId) {
        let giver = &mut self.at.runs[from];
        let kept = giver.items.len() - giver.waiting;
        let moved: Vec<Item> = giver.items.drain(kept..).collect();
        giver.waiting = 0;
        let program = &self.way.draft.program;
        let source = match moved[0].takes {
            Takes::Op(op) => program.source(op).filter(|&v| !self.way.draft.is_whole(v)),
            _ => None,
        };
        giver.gives.clear();
        giver.gives.extend(source);
        if kept == 0 {
            self.at.open.retain(|&id| id != from);
        }
        let run = &mut self.at.runs[to];
        source.into_iter().for_each(|v| run.read(v));
        run.waiting += moved.len();
        run.items.extend(moved);
        for item in 0..run.items.len() {
            let Takes::Op(op) = run.items[item].takes else {
                continue;
            };
            if matches!(self.way.draft.program[op].kind, OpKind::Cast) {
                run.pipeline.take(Kind::Cast, 0);
            }
        }
    }

    /// Ends a run: its values go to tiles.
    pub fn end(&mut self, id: RunId) -> Result<(), Refusal> {
        self.at.open.retain(|&other| other != id);
        if let Some(rounds) = self.at.rounds.take_if(|rounds| rounds.last == id) {
            if !self.end_rounds(rounds)? {
                return Ok(());
            }
        }
        if self.only_renames(&self.at.runs[id]) && !self.at.runs[id].reads.is_empty() {
            self.check_unrepeated(id)?;
            for item in &self.at.runs[id].items {
                if let (Some(value), Takes::Op(op)) = (item.gives, item.takes) {
                    self.at.renames[value] = Some(op);
                }
            }
            let run = &self.at.runs[id];
            let (value, source) = (run.gives[0], run.reads[0].0);
            if self.returned(value) || !self.links.readers[value].is_empty() {
                self.at.viewed.push((value, source));
            }
            return match self.returned(value) {
                true => self.check_returned_view(value),
                false => Ok(()),
            };
        }
        self.write(id, false)
    }

    /// Finds the tiles for what a run ends with. What a later round adds to
    /// stays in a tile of its own, also when a cat reads the sum.
    pub fn write(&mut self, id: RunId, adds_more: bool) -> Result<(), Refusal> {
        let short = self.is_short_run(&self.at.runs[id]);
        for give in 0..self.at.runs[id].gives.len() {
            let value = self.at.runs[id].gives[give];
            let (into, window) = match adds_more {
                true => (value, None),
                false => self.goes_to(value)?,
            };
            self.at.runs[id].writes.push((value, into, window));
            self.at.short[value] = short;
        }
        self.at.done.push(id);
        Ok(())
    }

    /// Refuses a run that only repeats a tile when a unit reads what it gives. A
    /// store can repeat one.
    fn check_unrepeated(&self, id: RunId) -> Result<(), Refusal> {
        let run = &self.at.runs[id];
        let (value, source) = (run.gives[0], run.reads[0].0);
        let program = &self.draft().program;
        let repeats = |item: &Item| match item.takes {
            Takes::Op(op) => program.is_broadcast(op),
            _ => false,
        };
        let reader = self.links.readers[value].first();
        let Some(&reader) = reader.filter(|_| run.items.iter().any(repeats)) else {
            return Ok(());
        };
        let mut kept = source;
        while self.at.renames.get(kept).copied().flatten().is_some() {
            kept = self.links.sources[kept];
        }
        if self.way.matrix.as_ref().is_some_and(|m| m.op == reader) {
            return Err(Refusal::unbuilt(format!(
                "{} reads {}, a view of {}, as a matrix-unit operand; a pass that only copies a view into a buffer is not built",
                program[reader].name,
                self.name(value),
                self.name(kept)
            )));
        }
        Err(Refusal::limit(format!(
            "{} cannot read {}, a view of {}, where it is kept; a unit reads a dense row-major tile from one base address, so it reads in place only a view that regroups the tile (RTL src/matrix_unit/InputController.h, InputController::fetcher; src/vector_unit/VectorFetch.h, VectorFetch::send_request_0/1/2)",
            program[reader].name,
            self.name(value),
            self.name(kept)
        )))
    }

    /// The tile a value goes to: its own, or that of the cat which alone reads
    /// it, where it is one run.
    pub fn goes_to(&self, value: ValueId) -> Result<(Kept, Option<Window>), Refusal> {
        let program = &self.draft().program;
        let own = Ok((value, None));
        let &[reader] = &self.links.readers[value][..] else {
            return own;
        };
        let OpKind::Cat { dim } = program[reader].kind else {
            return own;
        };
        if program[reader].operands().filter(|&v| v == value).count() > 1 {
            return own;
        }
        let cat = self.results(reader)[0];
        let held = self.sizes(cat);
        let length = program.shape(cat)[dim];
        if held[dim] != length {
            return Err(Refusal::unbuilt(format!(
                "a tile of {} cuts the {length} elements a cat joins; a piece's window that moves with the grid is not built",
                held[dim]
            )));
        }
        if held[..dim].iter().any(|&n| n != 1) {
            return Err(Refusal::limit(format!(
                "a cat's piece is no contiguous run of a tile of {}: a pass writes one dense run (RTL src/vector_unit/OutputController.h, OutputController::write_vector_address)",
                units::tuple(&held)
            )));
        }
        let mut pieces = program.pieces(reader, dim);
        let start = pieces
            .find(|&(piece, _)| piece == value)
            .map_or(0, |(_, start)| start);
        let sizes = self.sizes(value);
        let lanes = self.hardware.array[1];
        let ends = start + sizes[dim] == length;
        if !ends && sizes.iter().product::<i64>() % lanes != 0 {
            return Err(Refusal::limit(format!(
                "a pass writes {}, a cat's piece of {}, over the piece behind it: it writes whole vectors of {lanes} elements (RTL src/vector_unit/OutputController.h, OutputController::write_vector_address)",
                self.name(value),
                units::tuple(&sizes)
            )));
        }
        Ok((cat, Some(Window::along(dim, start, &sizes))))
    }

    /// Checks the pieces a cat joins on chip, each written by a run or loaded.
    fn join_pieces(&mut self, cat: OpId) -> Result<(), Refusal> {
        let draft = self.draft();
        self.end_read(cat, None, None)?;
        let joined = self.results(cat)[0];
        for piece in draft.program[cat].operands() {
            if draft.is_whole(piece) {
                return Err(Refusal::unbuilt(format!(
                    "{}: a cat piece passed whole",
                    draft.name
                )));
            }
            let written = |&id: &RunId| {
                let writes = &self.at.runs[id].writes;
                writes
                    .iter()
                    .any(|&(what, into, _)| (what, into) == (piece, joined))
            };
            let empty = draft.program.values[piece].elements() == 0;
            if !empty && !self.links.loaded[piece] && !self.at.done.iter().any(written) {
                return Err(Refusal::limit(format!(
                    "{} joins {}, which no pass writes into the cat's buffer, and a vector fetch reads one buffer from one base address per stream (RTL src/vector_unit/VectorFetch.h, vector_fetch_0/1/2_offset in VectorFetch::send_request_0/1/2)",
                    draft.program[cat].name,
                    self.name(piece)
                )));
            }
        }
        Ok(())
    }

    /// A result that renames a value, or a slice of one, is stored from the
    /// tile of that value, which an input's tile is not built for.
    fn check_returned_view(&mut self, value: ValueId) -> Result<(), Refusal> {
        let program = &self.draft().program;
        self.tile(value)?;
        let mut holder = value;
        while self.at.renames[holder].is_some() {
            holder = self.links.sources[holder];
        }
        let maker = program.maker(holder).map(|op| &program[op].kind);
        let slice = matches!(maker, Some(OpKind::Slice { .. })).then_some(holder);
        if slice.is_some() {
            holder = self.links.sources[holder];
        }
        if program.main().inputs.contains(&holder) {
            return Err(Refusal::unbuilt(format!(
                "{} renames the tile of kernel input {}; storing a result from an input's tile is not built",
                self.name(value),
                self.name(holder)
            )));
        }
        self.at.stored.push(value);
        slice.map_or(Ok(()), |slice| self.check_store_of(value, slice))
    }

    /// A slice that is a result is stored from the tile it is cut from.
    fn check_returned_slices(&mut self, ops: &[OpId]) -> Result<(), Refusal> {
        for &op in ops {
            let value = self.results(op)[0];
            if self.links.cuts[value].is_none() || !self.returned(value) {
                continue;
            }
            let source = self.links.sources[value];
            if !self.at.is_written(source) {
                return Err(Refusal::unbuilt(format!(
                    "{} returns a slice of {}, which no pass keeps in a tile; storing it from the pipeline is not built",
                    self.name(value),
                    self.name(source)
                )));
            }
            self.at.stored.push(value);
            self.check_store_of(value, value)?;
        }
        Ok(())
    }
    /// Refuses to store a slice, or a view of one, that one copy cannot read
    /// from the tile it is cut from.
    fn check_store_of(&self, value: ValueId, slice: ValueId) -> Result<(), Refusal> {
        /// The strides a copy has besides that of its dense run.
        const STORE_LEVELS: usize = 3;
        let Some(cut) = self.links.cuts[slice] else {
            return Ok(());
        };
        let count = sizes_of(self.tile(slice)?);
        let sizes = self.sizes(self.links.sources[slice]);
        if cut.start % sizes[cut.dim] != 0 {
            self.way.slice_steps(slice, self.tiles, self.plan)?;
        }
        let cuts = (0..sizes.len()).filter(|&dim| count[dim] != sizes[dim]);
        let levels = count[..cut.dim].iter().filter(|&&n| n > 1).count();
        if cut.step == 1 && cuts.count() < 2 && levels <= STORE_LEVELS {
            return Ok(());
        }
        let (what, below) = match value == slice {
            true => ("slice", self.links.sources[slice]),
            false => ("view", slice),
        };
        Err(Refusal::limit(format!(
            "the store cannot read {}, a {what} of {}, where it is kept; a store reads a window of a tile whose rows repeat a contiguous run along at most {STORE_LEVELS} strided dims (soc/emitter/DMALowering.h, lower_to_dma fits one descriptor to the bytes a copy moves; soc/emitter/DMAModel.h, DMADescriptor.levels)",
            self.name(value),
            self.name(below)
        )))
    }
    /// Some run must use a cat's tile, to load the pieces no run writes.
    fn check_cats(&self) -> Result<(), Refusal> {
        let program = &self.draft().program;
        for &op in &self.links.computed {
            let OpKind::Cat { dim } = program[op].kind else {
                continue;
            };
            let cat = self.results(op)[0];
            let loads = program[op].operands().any(|v| self.links.loaded[v]);
            if loads
                && !self
                    .at
                    .done
                    .iter()
                    .any(|&id| self.at.uses(self.links, id, cat))
            {
                return Err(Refusal::unbuilt(format!(
                    "no pass reads or writes the buffer of {}, so none carries the load of its pieces from outside the kernel; a kernel of loads only is not built",
                    self.name(cat)
                )));
            }
            for piece in program[op].operands().filter(|&v| self.links.loaded[v]) {
                self.check_piece(op, dim, piece)?;
            }
        }
        Ok(())
    }
    /// Refuses a piece whose load cannot follow a tile that cuts the joined
    /// dim.
    fn check_piece(&self, cat: OpId, dim: usize, piece: ValueId) -> Result<(), Refusal> {
        let steps = self
            .way
            .piece_steps(cat, dim, piece, self.tiles, self.plan)?;
        if steps.is_none() {
            return Ok(());
        }
        let name = self.name(piece);
        if self
            .at
            .done
            .iter()
            .any(|&id| self.at.uses(self.links, id, piece))
        {
            return Err(Refusal::unbuilt(format!(
                "a pass reads {name}, a piece of {} the grid steps along the joined dim: a tile of it in the pass's own tile map and its run of the cat differ; reading both is not built",
                self.name(self.results(cat)[0])
            )));
        }
        let load = self.way.load(piece);
        if load.is_some_and(|load| load.moves.pieces.is_some()) {
            return Err(Refusal::unbuilt(format!(
                "{name}, a cat's piece the grid steps along the joined dim, is landed through views; shifting such a load is not built"
            )));
        }
        Ok(())
    }
    /// Lets the reducer give the reciprocal of a value that only divides.
    fn keep_reciprocal(&mut self, id: RunId) {
        let run = &self.at.runs[id];
        let &[value] = &run.gives[..] else {
            return;
        };
        let program = &self.draft().program;
        let readers = &self.links.readers[value];
        let divides = |&op: &OpId| {
            let mut operands = program[op].operands();
            matches!(program[op].kind, OpKind::Div { rounded: false })
                && operands.next() != Some(value)
                && operands.next() == Some(value)
        };
        let applies = run.waiting == 0
            && run.pipeline.takes_reciprocal()
            && !self.at.inverted[value]
            && !self.returned(value)
            && !readers.is_empty()
            && readers.iter().all(divides);
        if !applies {
            return;
        }
        let run = &mut self.at.runs[id];
        run.pipeline.take(Kind::Reciprocal, 0);
        run.items.push(Item {
            what: TileOp::Reciprocal,
            takes: Takes::Last,
            gives: Some(value),
            placed: Placed::Reducer,
            streams: 0,
            groups: None,
            named: true,
        });
        self.at.inverted[value] = true;
    }

    /// Refuses rows that end inside a vector: the reducer folds what lies behind
    /// such a row too, the accumulator mixes rows that share a vector, and a
    /// block quantize makes one scale per vector.
    fn check_whole(&self, name: &str, row: i64, lanes: i64) -> Result<(), Refusal> {
        match row % lanes {
            0 => Ok(()),
            _ => Err(Refusal::limit(format!(
                "{name} works on rows of {row} elements, no whole vectors of {lanes} (RTL src/vector_unit/Reducer.h, Accumulator.h; VectorPipeline.h, run_stage_3)"
            ))),
        }
    }

    pub fn part(&mut self, name: Stem, tile: Tile, like: ValueId) -> Kept {
        self.at.parts.push(Part { name, tile, like });
        self.tiles.len() + self.at.parts.len() - 1
    }

    /// The tables a softmax or norm keeps: one vector per row it reduces, and
    /// for a layer norm the normalized tile.
    fn keep_statistics(&mut self, id: RunId, op: OpId) -> Result<(), Refusal> {
        let program = &self.draft().program;
        let source = self.operands(op).next().unwrap_or_default();
        let shape = program.shape(source);
        let (reduced, tables): (_, &[Table]) = match program[op].kind {
            OpKind::Softmax { dim, .. } => (dim..dim + 1, &[Table::Max, Table::Sum]),
            OpKind::Norm { dims, rms } => (
                shape.len() - dims..shape.len(),
                match rms {
                    true => &[Table::MeanSquare],
                    false => &[Table::Mean, Table::Variance, Table::Normalized],
                },
            ),
            _ => return Ok(()),
        };
        let name = program[op].symbol();
        let space = &self.way.space;
        let entries = space.of(source).and_then(|all| all.get(reduced.clone()));
        for entry in entries.into_iter().flatten() {
            let Some(axis) = entry.axis() else { continue };
            let (tile, length) = (self.plan.tile[axis], space.lengths[axis]);
            if tile != length {
                return Err(Refusal::limit(format!(
                    "a tile of {tile} cuts the {length} elements {name} reduces {TILES}"
                )));
            }
        }
        let sizes = self.sizes(source);
        let row: i64 = sizes[reduced.clone()].iter().product();
        let lanes = self.hardware.reducer_lanes;
        self.check_whole(name, row, lanes)?;
        if ceil(row, lanes) > MAX_FOLD {
            return Err(Refusal::limit(format!(
                "a row of {row} elements {name} reduces is over the {MAX_FOLD} vectors of {lanes} one reduce pass folds {FOLD}"
            )));
        }
        for &table in tables {
            let mut tile = Tile::default();
            for (dim, &size) in sizes.iter().enumerate() {
                let size = match table {
                    Table::Normalized => size,
                    _ if dim + 1 == reduced.end => self.hardware.lanes,
                    _ if reduced.contains(&dim) => 1,
                    _ => size,
                };
                tile.push(Dim {
                    size,
                    ..Dim::default()
                })?;
            }
            let part = self.part(Stem::Word(table.name()), tile, source);
            self.at.runs[id].tables.push((table, part));
        }
        Ok(())
    }
}

/// A reduction on its way through one run after another.
struct Fold {
    id: RunId,
    how: Reduction,
    takes: Takes,
    /// The sizes of what is on the pipeline.
    sizes: Dims,
    /// What the runs hand on is called, how often they did, and the value
    /// whose dtypes it has.
    hands: (&'static str, usize, ValueId),
}

/// One tile of a value of which every step computes a part.
struct Slots {
    /// The loops that cut a reduced dim, each with a dim of the table.
    loops: Loops,
    table: Tile,
    /// This step's part, and what the last step reads.
    written: Window,
    read: Window,
}

impl Assembler<'_> {
    /// Computes a reduction at the end of a run, which has taken it, and of as
    /// many more runs as it needs. The run that ends with the result.
    ///
    /// One run folds a limited number of vectors, so a long row is folded in
    /// groups of dims, the innermost first. Where the loops cut a reduced dim,
    /// every step leaves its part in a slot of a table, and the last step
    /// folds the slots.
    fn reduce(&mut self, id: RunId, op: OpId, placed: Placed) -> Result<RunId, Refusal> {
        let program = &self.draft().program;
        let name = program[op].symbol();
        let value = self.results(op)[0];
        let (Some(source), OpKind::Reduce { how, dims, keep }) =
            (program.source(op), &program[op].kind)
        else {
            return Err(Refusal::invalid(format!("{name} reduces nothing")));
        };
        let tile = self.tile(source)?;
        let rank = tile.len();
        let row: Dims = Few::collect(dims.iter().map(|&dim| tile[dim].size))?;
        let last = placed == Placed::Reducer;
        let lanes = self.hardware.reducer_lanes;
        let mut sizes = sizes_of(tile);
        let behind = dims.last().map_or(0, |&dim| dim + 1);
        match last {
            true => self.check_whole(name, row.iter().product(), lanes)?,
            false => {
                let kept = sizes[behind..].iter().product();
                self.check_whole(name, kept, self.hardware.array[1])?;
            }
        }
        let mut left = row.len();
        let mut cut = false;
        if last {
            sizes.truncate(rank - left);
            left = 0;
            for &length in row.iter() {
                let digits = digits(length, MAX_FOLD * lanes, lanes).ok_or_else(|| {
                    Refusal::unbuilt(format!(
                        "a row of {length} elements is over the {MAX_FOLD} vectors of {lanes} one reduce pass folds {FOLD}, and no factor of it fits one pass; a row cut otherwise is not built"
                    ))
                })?;
                cut |= digits.len() > 1;
                left += digits.len();
                for &digit in digits.iter().rev() {
                    sizes.push(digit)?;
                }
            }
        } else if row.iter().product::<i64>() > MAX_FOLD {
            return Err(Refusal::limit(format!(
                "{name} accumulates over {MAX_FOLD} vectors in one pass (RTL src/Params.h, reduce_count; src/vector_unit/Accumulator.h, Accumulator::run_accumulation); folding them over several passes is not built"
            )));
        }
        let steps = |p: &usize| self.plan.loops[*p].steps > 1;
        let split = dims.iter().flat_map(|&dim| tile[dim].loops.iter());
        let split = split.filter(steps).map(Loops::one);
        let split = split.fold(Loops::default(), Loops::with);
        if split.is_empty() && (!last || self.last_group(&sizes, left) == left) {
            let run = &mut self.at.runs[id];
            run.items.push(Item {
                what: TileOp::Op(op),
                takes: Takes::Op(op),
                gives: Some(value),
                placed,
                streams: 0,
                groups: None,
                named: true,
            });
            run.end_with(value);
            return Ok(id);
        }
        let mut fold = Fold {
            id,
            how: match how {
                Reduction::Mean => Reduction::Sum,
                how => *how,
            },
            takes: Takes::Kept(source),
            sizes,
            hands: ("row", 0, source),
        };
        if !split.is_empty() {
            if cut {
                return Err(Refusal::unbuilt(format!(
                    "{name} folds a row of {:?} on each of the steps the grid splits it over, a dim of which is over the {MAX_FOLD} vectors one reduce pass folds {FOLD}: cutting the row into digits on a split reduction is not built",
                    &*row
                )));
            }
            let group = match last {
                true => self.last_group(&sizes, left),
                false => left,
            };
            let what = TileOp::Reduce {
                how: fold.how,
                dims: match last {
                    true => Few::collect(rank - group..rank)?,
                    false => Few::collect(dims.iter().copied())?,
                },
                keep: *keep && !last,
            };
            self.push(&mut fold, what, placed);
            let mut partial = match last {
                true => *tile,
                false => *self.tile(value)?,
            };
            partial.truncate(partial.len() - if last { group } else { 0 });
            for (dim, part) in partial.iter_mut().enumerate() {
                if dims.contains(&dim) && (last || *keep) {
                    part.loops = Loops::default();
                }
            }
            left = if last { left - group } else { 0 };
            let on = self.way.slice_steps(source, self.tiles, self.plan)?;
            let slots = self.slots(&partial, split, &on)?;
            self.fold_slots(&mut fold, name, value, slots, left)?;
        } else {
            if cut {
                self.push(&mut fold, TileOp::View(sizes), Placed::None);
            }
            self.fold_rows(&mut fold, left)?;
        }
        let elements = |v: ValueId| program.values[v].elements() as f64;
        if *how == Reduction::Mean {
            let share = elements(value) / elements(source);
            self.push(&mut fold, TileOp::Scale(share), Placed::None);
        }
        let sizes = self.sizes(value);
        if fold.sizes != sizes {
            self.push(&mut fold, TileOp::View(sizes), Placed::None);
        }
        let run = &mut self.at.runs[fold.id];
        if let Some(last) = run.items.last_mut() {
            last.gives = Some(value);
        }
        run.split = true;
        run.end_with(value);
        Ok(fold.id)
    }

    /// Reduces the last dims of what is on the pipeline, `left` of them, in
    /// one run after another.
    fn fold_rows(&mut self, fold: &mut Fold, mut left: usize) -> Result<(), Refusal> {
        loop {
            let rank = fold.sizes.len();
            let group = self.last_group(&fold.sizes, left);
            let what = TileOp::Reduce {
                how: fold.how,
                dims: Few::collect(rank - group..rank)?,
                keep: false,
            };
            self.push(fold, what, Placed::Reducer);
            fold.sizes.truncate(rank - group);
            left -= group;
            if left == 0 {
                return Ok(());
            }
            let mut tile = Tile::default();
            for &size in fold.sizes.iter() {
                tile.push(Dim::whole(size))?;
            }
            self.hand_on(fold, tile);
        }
    }

    /// Leaves the part of each step in a slot of a table, and folds the slots
    /// on the last step, then the `left` last dims of a part. The rows of a part
    /// that is no whole vectors each start one, so the accumulator folds them
    /// lane by lane.
    fn fold_slots(
        &mut self,
        fold: &mut Fold,
        name: &str,
        value: ValueId,
        slots: Slots,
        left: usize,
    ) -> Result<(), Refusal> {
        self.push(fold, TileOp::View(slots.written.count), Placed::None);
        fold.hands = ("fold", 0, value);
        let table = self.part(Stem::Word("partials"), slots.table, value);
        let on = self.finish(fold.id, table, Some(slots.written));
        let (id, run) = self.at.runs.add();
        run.on = on;
        run.on.push(Condition {
            loops: slots.loops,
            test: Test::Is(self.plan.count(slots.loops) - 1),
        })?;
        run.reads.push((table, Some(slots.read)));
        self.at.ready[value] = run.on;
        fold.id = id;
        fold.takes = Takes::Kept(table);
        let mut sizes = Dims::default();
        let mut rounds = 0;
        for (dim, &length) in slots.read.count.iter().enumerate() {
            if dim >= slots.loops.iter().count() {
                sizes.push(length)?;
                continue;
            }
            let digits = digits(length, MAX_FOLD, 1).ok_or_else(|| {
                Refusal::unbuilt(format!(
                    "{name} accumulates {length} rounds, over the {MAX_FOLD} one pass folds {FOLD}, and no factor of them fits one pass; folding them otherwise is not built"
                ))
            })?;
            rounds += digits.len();
            digits.iter().try_for_each(|&n| sizes.push(n))?;
        }
        if sizes != slots.read.count {
            self.push(fold, TileOp::View(sizes), Placed::None);
        }
        fold.sizes = sizes;
        while rounds > 0 {
            let mut vectors = 1;
            let fits = |&&length: &&i64| {
                vectors *= length;
                vectors <= MAX_FOLD
            };
            let group = fold.sizes[..rounds].iter().take_while(fits).count();
            let what = TileOp::Reduce {
                how: fold.how,
                dims: Few::collect(0..group)?,
                keep: false,
            };
            self.push(fold, what, Placed::Accumulator);
            fold.sizes = Few::collect(fold.sizes[group..].iter().copied())?;
            rounds -= group;
            if rounds + left > 0 {
                let mut tile = Tile::default();
                for &size in fold.sizes.iter() {
                    tile.push(Dim::whole(size))?;
                }
                self.hand_on(fold, tile);
            }
        }
        if left > 0 {
            self.fold_rows(fold, left)?;
        }
        Ok(())
    }

    /// The table that holds this part of each step of the loops that `split` a
    /// reduction, of those steps that are `on`. A loop inside those that moves the
    /// part has all its blocks in the table, since each is folded on its own last
    /// step.
    fn slots(&self, partial: &Tile, split: Loops, on: &Steps) -> Result<Slots, Refusal> {
        let mut slots = Slots {
            loops: split,
            table: Tile::default(),
            written: Window::default(),
            read: Window::default(),
        };
        let mut push = |dim: Dim, (at, all): (Start, i64), count| {
            slots.table.push(dim)?;
            slots.written.start.push(at)?;
            slots.written.count.push(count)?;
            slots.written.step.push(1)?;
            let at = if all > 0 { Start::default() } else { at };
            slots.read.start.push(at)?;
            slots.read.count.push(all.max(count))?;
            slots.read.step.push(1)
        };
        for position in split.iter() {
            let own = Loops::one(position);
            if on.iter().any(|c| c.loops != own && c.loops.meets(own)) {
                return Err(Refusal::unbuilt(
                    "a split reduction of a slice that ends inside two loops is not built",
                ));
            }
            let rounds = self.plan.times_of(own, on);
            let at = Start {
                at: 0,
                moves: Some((position, 1)),
            };
            push(Dim::whole(rounds), (at, rounds), 1)?;
        }
        let first = split.iter().next().unwrap_or(0);
        for &dim in partial.iter() {
            let inside = |&p: &usize| p > first && self.plan.loops[p].steps > 1;
            let Some(position) = dim.loops.iter().find(inside) else {
                push(dim, (Start::default(), 0), dim.size)?;
                continue;
            };
            if dim.loops != Loops::one(position) || dim.hold != 1 || dim.wrap.is_some() {
                return Err(Refusal::unbuilt(
                    "a split reduction beside a dim whose blocks come back is not built",
                ));
            }
            let at = Start {
                at: 0,
                moves: Some((position, dim.size)),
            };
            let blocks = self.plan.loops[position].steps;
            push(Dim::whole(dim.size * blocks), (at, 0), dim.size)?;
        }
        if partial.is_empty() {
            push(Dim::whole(1), (Start::default(), 0), 1)?;
        }
        let lanes = self.hardware.array[1];
        let part = slots.written.count.iter().product::<i64>();
        if let Some(row) = slots.table.last_mut().filter(|_| part % lanes != 0) {
            row.size = ceil(row.size, lanes) * lanes;
        }
        Ok(slots)
    }

    /// How many of the last dims, at most `left`, one run folds.
    fn last_group(&self, sizes: &[i64], left: usize) -> usize {
        let mut row = 1;
        let fits = |&&length: &&i64| {
            row *= length;
            ceil(row, self.hardware.reducer_lanes) <= MAX_FOLD
        };
        sizes.iter().rev().take(left).take_while(fits).count()
    }

    fn push(&mut self, fold: &mut Fold, what: TileOp, placed: Placed) {
        let run = &mut self.at.runs[fold.id];
        if !run.pipeline.is_reduced() {
            match placed {
                Placed::Reducer => run.pipeline.take(Kind::Reduce, 0),
                Placed::Accumulator => run.pipeline.take(Kind::Accumulate, 0),
                _ => None,
            };
        }
        run.items.push(Item {
            what,
            takes: fold.takes,
            gives: None,
            placed,
            streams: 0,
            groups: None,
            named: false,
        });
        fold.takes = Takes::Last;
    }

    /// Ends the run of a reduction with a part of it in a tile, which the next
    /// run reads.
    fn hand_on(&mut self, fold: &mut Fold, tile: Tile) {
        let (word, number, like) = &mut fold.hands;
        let part = self.part(Stem::Numbered(word, *number), tile, *like);
        *number += 1;
        let on = self.finish(fold.id, part, None);
        let (id, run) = self.at.runs.add();
        run.on = on;
        run.reads.push((part, None));
        fold.id = id;
        fold.takes = Takes::Kept(part);
    }
    /// Ends a run that writes a part. The steps it runs on.
    fn finish(&mut self, id: RunId, part: Kept, window: Option<Window>) -> Steps {
        self.at.open.retain(|&other| other != id);
        self.at.done.push(id);
        let run = &mut self.at.runs[id];
        run.end_with(part);
        run.writes.push((part, part, window));
        run.on
    }
}

/// The digits of a length in which a run folds it, the innermost first: each
/// at most `most` and, if the length is, a multiple of `whole`. None when a
/// digit has no such factor.
fn digits(length: i64, most: i64, whole: i64) -> Option<Dims> {
    let mut digits = Dims::default();
    let mut rest = length;
    while rest > most {
        let fits = |parts: &i64| {
            let digit = rest / parts;
            rest % parts == 0 && (rest % whole != 0 || digit % whole == 0)
        };
        let parts = (ceil(rest, most)..=rest / 2).find(fits)?;
        digits.push(rest / parts).ok()?;
        rest = parts;
    }
    digits.push(rest).ok()?;
    Some(digits)
}

/// How far apart the rows of a window lie in a tile and how long they are, None
/// when they follow each other.
pub fn gaps(tile: &[i64], window: &Window) -> Option<(i64, i64)> {
    let stride = |dim: usize| tile[dim + 1..].iter().product::<i64>();
    if let Some(dim) = window.step.iter().position(|&step| step != 1) {
        return Some((window.step[dim] * stride(dim), stride(dim)));
    }
    let count = &window.count;
    let first = count.iter().position(|&n| n > 1)?;
    let cut = (first + 1..count.len()).find(|&dim| count[dim] != tile[dim])?;
    Some((tile[cut] * stride(cut), count[cut] * stride(cut)))
}

/// An op of a pass as the main fetch sees it; views stand for what they view.
pub struct Step {
    /// Its place among the ops, views included.
    pub place: usize,
    pub role: Role,
    pub operands: Vec<Source>,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Role {
    Dequantizes,
    /// Adds or multiplies.
    Sums,
    Other,
}
impl Role {
    pub fn of(kind: &OpKind) -> Self {
        match kind {
            OpKind::Dequantize(_) => Self::Dequantizes,
            OpKind::Add | OpKind::Mul => Self::Sums,
            _ => Self::Other,
        }
    }
}
/// Where an operand comes from: a read of the pass, one of its ops, or neither.
#[derive(Clone, Copy, PartialEq)]
pub enum Source {
    Read(usize),
    Made(usize),
    None,
}

/// The read that the main fetch streams, None when it is no read.
///
/// It streams the first operand of the pass's first op, or of an add or
/// multiply its second when only that has gaps. A dequantize in front hands
/// this to the next op of the pass, unless its value goes on alone or beside a
/// dense tile.
pub fn main_stream(steps: &[Step], has_gaps: impl Fn(usize) -> bool) -> Option<usize> {
    let gapped = |source: Source| matches!(source, Source::Read(read) if has_gaps(read));
    let mut head = steps.first()?;
    if head.role == Role::Dequantizes {
        let value = Source::Made(0);
        let mut later = steps[1..].iter();
        let next = later.find(|step| step.operands.contains(&value));
        let stays = next.is_none_or(|next| {
            if next.role != Role::Sums {
                return next.operands.first() == Some(&value);
            }
            let mut others = next.operands.iter().filter(|&&source| source != value);
            let dense = |&source: &Source| matches!(source, Source::Read(_)) && !gapped(source);
            head.operands.first().is_some_and(|&s| gapped(s)) && others.next().is_some_and(dense)
        });
        if !stays {
            head = steps.get(1)?;
        }
    }
    let (first, second) = (head.operands.first()?, head.operands.get(1));
    let second = second.filter(|&&source| head.role == Role::Sums && gapped(source));
    let stream = match second {
        Some(second) if !gapped(*first) => second,
        _ => first,
    };
    match *stream {
        Source::Read(read) => Some(read),
        _ => None,
    }
}

/// Whether a fetch repeats the rows of an operand only where each is padded to
/// whole vectors.
pub fn repeats_padded(operand: &Dims, result: &Dims, hardware: &Hardware) -> bool {
    let (&[.., own], &[.., row]) = (&operand[..], &result[..]) else {
        return false;
    };
    let padded = |sizes: &Dims| {
        let mut sizes = *sizes;
        let last = sizes.len() - 1;
        sizes[last] = ceil(row, hardware.array[1]) * hardware.array[1];
        sizes
    };
    let short = |operand: &Dims, result: &Dims| broadcasts_short(operand, result, hardware.lanes);
    own == row
        && row % hardware.array[1] != 0
        && short(operand, result)
        && !short(&padded(operand), &padded(result))
}

pub fn sizes_of(tile: &Tile) -> Dims {
    let mut sizes = Dims::default();
    for dim in tile.iter() {
        // As many as the tile has.
        let _ = sizes.push(dim.size);
    }
    sizes
}
