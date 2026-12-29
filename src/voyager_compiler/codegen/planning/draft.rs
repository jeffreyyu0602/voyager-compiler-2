//! The plan of one tile while a backend makes it: its buffers, what a pass reads of
//! them, and on which steps it runs.
use super::kernel::{From, Kernel, Load, Operand, Reach};
use super::moves::{self, Taken};
use super::refusal::Refusal;
use super::Units;
use crate::codegen::axes::{Dims, Factor, Span, Tiled};
use crate::codegen::bufferize::{loads_of, stores_of};
use crate::codegen::ir::module::{IdMap, Type, ValueId};
use crate::codegen::plan::{
    self, ceil, Buffer, BufferId, Condition, Dim, DmaCopy, End, Few, Held, Loop, Loops, PartCopy,
    PassId, PassOp, Placed, Plan, Read, RowTable, Steps, Test, Tile, TileOp, Window, Write,
};
use std::collections::HashMap;

pub struct Draft<'a> {
    pub kernel: &'a Kernel<'a>,
    pub tiled: &'a Tiled<'a>,
    pub plan: &'a mut Plan,
    pub units: &'a dyn Units,
    /// The axes whose rows are padded to whole vectors.
    pub short: &'a [usize],
    /// Where each value lies that has a tile.
    pub tiles: IdMap<ValueId, BufferId>,
    /// By load.
    pub loads: HashMap<usize, BufferId>,
    /// The loads into parts of buffers that no pass reads yet.
    pub parts: Vec<PartCopy>,
    /// The stores of parts of buffers, and the second ones of whole buffers, with
    /// the pass that has made the buffer.
    pub stores: Vec<(Option<PassId>, PartCopy)>,
    /// By buffer, the loops over whose last step alone it holds its value.
    pub ready: Vec<Loops>,
    /// By buffer, the steps that bring it a block, if not all do.
    pub spans: Vec<Spans>,
    /// By pass, the loops over whose last step alone it runs.
    pub waits: IdMap<PassId, Loops>,
    /// The part of a buffer that is not padding, if it has some.
    pub own: IdMap<BufferId, Window>,
    /// The results that no store permutes from their tile, with the pass that makes that.
    pub permuted: Vec<(usize, PassId)>,
}

pub type Spans = Few<Span>;

/// A pass while ops join it.
#[derive(Clone, Copy)]
pub struct Open {
    pub pass: PassId,
    /// What it ends with, and the value that is.
    pub last: plan::Operand,
    pub value: ValueId,
    /// The loops that bring it other elements.
    pub follows: Loops,
    /// The loops on whose last step alone it runs.
    pub ready: Loops,
    /// The steps of others on which it does.
    pub spans: Spans,
}

impl Open {
    /// Has it run only where a tile that it reads or writes has a block.
    pub fn narrow(&mut self, spans: &Spans) -> Result<(), Refusal> {
        for span in spans.iter() {
            self.follows = self.follows.with(span.loops);
            let same = |known: &&mut Span| known.loops == span.loops;
            match self.spans.iter_mut().find(same) {
                Some(known) => {
                    known.first = known.first.max(span.first);
                    known.end = known.end.min(span.end);
                    if known.first >= known.end {
                        return Err(Refusal::unbuilt("an op on tiles that no step has together"));
                    }
                }
                None => self.spans.push(*span)?,
            }
        }
        Ok(())
    }
}

impl<'a> Draft<'a> {
    /// Empties `plan` and gives it the loops of a tile.
    pub fn new(
        kernel: &'a Kernel<'a>,
        tiled: &'a Tiled<'a>,
        units: &'a dyn Units,
        short: &'a [usize],
        plan: &'a mut Plan,
    ) -> Result<Self, Refusal> {
        plan.clear();
        let size = |dim: &Vec<usize>| dim.iter().map(|&axis| tiled.size_of(axis)).product();
        plan.tile = Few::collect(kernel.shape.iter().map(size))?;
        for &(cut, steps) in &tiled.nest {
            let axis = kernel.shape.iter().position(|dim| dim.contains(&cut));
            let axis = axis.ok_or_else(|| Refusal::invalid("a loop over no dim"))?;
            plan.loops.push(Loop { axis, steps })?;
        }
        Ok(Self {
            kernel,
            tiled,
            plan,
            units,
            short,
            tiles: IdMap::default(),
            loads: HashMap::new(),
            parts: vec![],
            stores: vec![],
            ready: vec![],
            spans: vec![],
            waits: IdMap::default(),
            own: IdMap::default(),
            permuted: vec![],
        })
    }

    pub fn open_pass(&mut self, value: ValueId) -> Open {
        let (pass, _) = self.plan.passes.add();
        Open {
            pass,
            last: plan::Operand::None,
            value,
            follows: Loops::default(),
            ready: Loops::default(),
            spans: Spans::default(),
        }
    }

    /// Refuses a pass that runs on fewer steps than a value that it gives has blocks, as
    /// `y * y[:1]` does: the first row of `y` is there on the first step alone. So does
    /// `x * x.sum()`, if the sum takes several steps: it is there on the last one.
    pub fn check_steps(&self, open: &Open, value: ValueId) -> Result<(), Refusal> {
        for dim in &self.kernel.dims[&value] {
            let loops = self.tiled.loops(dim);
            if open.ready.meets(loops) {
                return Err(Refusal::unbuilt(
                    "an op of the blocks of a sum and of the sum itself",
                ));
            }
            let own = self.tiled.span(dim);
            let (first, end) = own.map_or((0, self.steps(loops)), |own| (own.first, own.end));
            let is_less =
                |span: &Span| span.loops.meets(loops) && (first < span.first || span.end < end);
            if open.spans.iter().any(is_less) {
                return Err(Refusal::unbuilt(
                    "an op of a tile and a part of another tile",
                ));
            }
        }
        Ok(())
    }

    /// Ends a pass that gives these values, each with what it is there: each goes to a
    /// tile, over the tile `over` if it can, and is stored if it is a result or a piece of one.
    pub fn close(
        &mut self,
        open: &mut Open,
        given: &[(ValueId, plan::Operand)],
        over: Option<BufferId>,
    ) -> Result<(), Refusal> {
        if given.iter().all(|(value, _)| self.is_only_stored(value)) {
            // Once is enough, also inside a loop that brings nothing new.
            let mut follows = open.follows;
            for (value, _) in given {
                let dims = &self.kernel.dims[value];
                follows = follows.with(self.tiled.loops(&dims.concat()));
                for span in self.spans_of(dims)?.iter() {
                    follows = follows.with(span.loops);
                }
            }
            let innermost = follows.iter().last().unwrap_or(0);
            let idle = (0..innermost).filter(|&position| {
                !follows.contains(position) && self.plan.loops[position].steps > 1
            });
            open.ready = idle.map(Loops::one).fold(open.ready, Loops::with);
        }
        for &(value, what) in given {
            self.write_tile(open, value, self.kernel.tile_dims(value), what, over)?;
        }
        self.end(open)?;
        for &(value, _) in given {
            self.store(value, Some(open.pass))?;
        }
        Ok(())
    }

    /// Whether nothing on chip reads a value.
    fn is_only_stored(&self, value: &ValueId) -> bool {
        let results = self.kernel.results.iter();
        let results = results.filter(|result| result.from == From::Made(*value));
        let pieces = usize::from(self.kernel.pieces.contains(value));
        self.kernel.reads.get(value) == Some(&(results.count() + pieces))
    }

    /// Has a pass write a value, which is `what` there, into a tile of its own, or over the
    /// tile `over` if that has the same place for each element.
    pub fn write_tile(
        &mut self,
        open: &mut Open,
        value: ValueId,
        dims: &Dims,
        what: plan::Operand,
        over: Option<BufferId>,
    ) -> Result<(), Refusal> {
        let (tile, own) = self.tile_for(value, dims)?;
        // Also a value that is the same on every step goes to another place.
        let loops = |all: Loops, dim: &Dim| all.with(dim.loops);
        open.follows = tile.iter().fold(open.follows, loops);
        open.narrow(&self.spans_of(dims)?)?;
        let stored_as = self.kernel.stored(value)?;
        let is_alike = |over: &BufferId| {
            let held = &self.plan.buffers[*over];
            let steps = (self.ready[*over], self.spans[*over]);
            (held.tile, held.stored_as) == (tile, stored_as) && steps == (open.ready, open.spans)
        };
        let into = match over.filter(is_alike).filter(|_| own.is_none()) {
            Some(over) => {
                // What lay there is gone.
                self.tiles.retain(|_, &mut buffer| buffer != over);
                over
            }
            None => self.add_buffer(value, tile, open.ready, open.spans)?,
        };
        self.own.extend(own.map(|own| (into, own)));
        let before = std::mem::replace(&mut open.last, what);
        let is_split = self.kernel.split.contains_key(&value);
        let is_short = own.is_some_and(|own| own.count.len() != dims.len());
        if is_split || is_short {
            let maker = self.kernel.module.maker(value);
            if maker.is_some_and(|op| self.kernel.module[op].results.len() > 1) {
                return Err(Refusal::unbuilt("other dims for one of several results"));
            }
            let sizes = self.sizes_held(into);
            self.view(open, &sizes)?;
        }
        let what = std::mem::replace(&mut open.last, before);
        let writes = &mut self.plan.passes[open.pass].writes;
        writes.push(Write::new(what, into, own));
        self.tiles.insert(value, into);
        Ok(())
    }

    /// Has the stores go with the passes that make their tiles, behind the last pass.
    pub fn end_stores(&mut self) -> Result<(), Refusal> {
        if self.plan.order.is_empty() {
            return Err(Refusal::unbuilt("a kernel that computes nothing"));
        }
        if !self.parts.is_empty() {
            return Err(Refusal::unbuilt(
                "a cat of loads that no op reads is not built",
            ));
        }
        let whole = self
            .plan
            .buffers
            .iter()
            .filter_map(|own| own.store.as_ref());
        let parts = self.stores.iter().map(|(_, part)| &part.copy);
        let stored: Vec<usize> = whole.chain(parts).map(|copy| copy.tensor).collect();
        let mut results = self.kernel.results.iter().enumerate();
        if results.any(|(nth, own)| matches!(own.from, From::Load(_)) && !stored.contains(&nth)) {
            return Err(Refusal::unbuilt(
                "a result that only moves make of an input",
            ));
        }
        for (pass, store) in std::mem::take(&mut self.stores) {
            // One of a loaded tile goes with any pass.
            let last = self.plan.order[self.plan.order.len() - 1];
            self.plan.passes[pass.unwrap_or(last)].stores.push(store);
        }
        Ok(())
    }

    /// Adds the tables of where blocks of rows start, of each input and result that is such. The
    /// loops have to take the blocks one by one.
    pub fn add_row_tables(&mut self) -> Result<(), Refusal> {
        let (kernel, module) = (self.kernel, self.kernel.module);
        let inputs = kernel.input_tables.iter().enumerate();
        let inputs = inputs.map(|(nth, rows)| (End::Input(nth), rows));
        let results = kernel.result_tables.iter().enumerate();
        let results = results.map(|(nth, rows)| (End::Result(nth), rows));
        let mut known: HashMap<usize, BufferId> = HashMap::new();
        for (end, rows) in inputs.chain(results) {
            let Some(rows) = rows else {
                continue;
            };
            let (tensor, shape) = match end {
                End::Input(nth) => (nth, module.shape(kernel.inputs[nth])),
                End::Result(nth) => (nth, module.shape(kernel.results[nth].value)),
            };
            let takes_one = |(buffer, copy): (&Buffer, &DmaCopy)| {
                copy.tensor != tensor || copy.takes_one_block(buffer, &shape[..rows.dims])
            };
            let takes_one = match end {
                End::Input(_) => loads_of(self.plan).all(takes_one),
                End::Result(_) => stores_of(self.plan).all(takes_one),
            };
            let count: i64 = rows.typ.shape().iter().product();
            if rows.dims > 0 && shape[0] != count {
                return Err(Refusal::unbuilt("blocks of rows in other dims"));
            }
            if !takes_one {
                return Err(Refusal::unbuilt("several blocks of rows at once"));
            }
            let buffer = match known.get(&rows.table) {
                Some(&buffer) => buffer,
                None => self.add_table(&rows.typ)?,
            };
            known.insert(rows.table, buffer);
            self.plan.tables.push(RowTable { end, buffer });
        }
        Ok(())
    }

    fn add_table(&mut self, typ: &Type) -> Result<BufferId, Refusal> {
        let dims = typ.shape().iter().map(|&size| Dim {
            size,
            ..Dim::default()
        });
        let (stored_as, tile) = (self.kernel.stored_as(typ)?, Few::collect(dims)?);
        let (id, buffer) = self.plan.buffers.add();
        (buffer.stored_as, buffer.tile) = (stored_as, tile);
        self.ready.push(Loops::default());
        self.spans.push(Spans::default());
        Ok(id)
    }

    /// Settles when the tiles are loaded and stored, and in which order they stand. Gives where
    /// each buffer went, None for one that nothing uses.
    pub fn end_tiles(&mut self) -> Result<Vec<Option<BufferId>>, Refusal> {
        self.time_tiles()?;
        Ok(self.plan.number_buffers())
    }

    /// Where the tile lies that an operand is read from, and the part of it that the
    /// operand is.
    pub fn held_of(&mut self, operand: &Operand) -> Result<Held, Refusal> {
        Ok(match operand.from {
            From::Constant(input) => Held::Input(input),
            From::Outliers(_) => return Err(Refusal::unbuilt("outliers that no matrix op adds")),
            From::Load(load) => {
                let buffer = self.load(load)?;
                self.held(buffer)
            }
            From::Made(value) => {
                let buffer = self.tile(value)?;
                match self.taken(operand) {
                    None => self.held(buffer),
                    Some(taken) => Held::Tile(buffer, Some(self.part(buffer, &taken)?)),
                }
            }
        })
    }

    /// Reads an operand that lies there into a pass, as an op reads it.
    pub fn read(
        &mut self,
        open: &mut Open,
        operand: &Operand,
        held: Held,
    ) -> Result<plan::Operand, Refusal> {
        let read = self.hold(open, operand, held)?;
        match operand.from {
            // A constant has no dims that a tile could cut.
            From::Constant(_) if operand.casts.is_empty() => Ok(read),
            _ => self.shaped(open, operand, read),
        }
    }

    /// Reads an operand that lies there into a pass, as it lies.
    pub fn hold(
        &mut self,
        open: &mut Open,
        operand: &Operand,
        held: Held,
    ) -> Result<plan::Operand, Refusal> {
        if let Held::Tile(buffer, _) = held {
            let tile = self.plan.buffers[buffer].tile;
            let loops = tile
                .iter()
                .fold(Loops::default(), |all, dim| all.with(dim.loops));
            open.follows = open.follows.with(loops);
            open.ready = open.ready.with(self.ready[buffer]);
            open.narrow(&self.spans[buffer])?;
            open.narrow(&self.spans_of(&operand.dims)?)?;
            open.narrow(&self.spans_read(operand)?)?;
            self.load_parts(open.pass, buffer);
        }
        let pass = &mut self.plan.passes[open.pass];
        let known = pass.reads.iter().position(|read| read.held == held);
        let at = known.unwrap_or_else(|| {
            let value = operand.casts.is_empty().then_some(operand.value);
            pass.reads.push(Read {
                value,
                held,
                padded: None,
            });
            pass.reads.len() - 1
        });
        Ok(plan::Operand::Read(at as u8))
    }

    /// What a pass has read, as an op reads the operand that it is.
    pub fn shaped(
        &mut self,
        open: &mut Open,
        operand: &Operand,
        read: plan::Operand,
    ) -> Result<plan::Operand, Refusal> {
        let before = std::mem::replace(&mut open.last, read);
        self.shape(open, operand)?;
        Ok(std::mem::replace(&mut open.last, before))
    }

    pub fn sizes(&self, dims: &Dims) -> Vec<i64> {
        dims.iter().map(|dim| self.tiled.size(dim)).collect()
    }

    /// The image of a window that a load brings.
    pub fn reach(&self, operand: &Operand) -> Option<&'a Reach> {
        match operand.from {
            From::Load(load) => self.kernel.loads[load].reach.as_ref(),
            _ => None,
        }
    }

    pub fn steps(&self, loops: Loops) -> i64 {
        self.plan.count(loops)
    }

    pub fn add_buffer(
        &mut self,
        value: ValueId,
        tile: Tile,
        ready: Loops,
        spans: Spans,
    ) -> Result<BufferId, Refusal> {
        let stored_as = self.kernel.stored(value)?;
        let (id, buffer) = self.plan.buffers.add();
        buffer.stored_as = stored_as;
        buffer.tile = tile;
        self.ready.push(ready);
        self.spans.push(spans);
        Ok(id)
    }

    /// The steps that have a block of these dims, if not all do.
    pub fn spans_of(&self, dims: &Dims) -> Result<Spans, Refusal> {
        Few::collect(dims.iter().filter_map(|dim| self.tiled.span(dim)))
    }

    /// The tile that a value lies in.
    pub fn tile(&self, value: ValueId) -> Result<BufferId, Refusal> {
        let tile = self.tiles.get(&value).copied();
        tile.ok_or_else(|| Refusal::unbuilt("a value that is read before it lies in a tile"))
    }

    /// All of a buffer but the padding.
    pub fn held(&self, buffer: BufferId) -> Held {
        Held::Tile(buffer, self.own.get(&buffer).copied())
    }

    pub fn sizes_held(&self, buffer: BufferId) -> Vec<i64> {
        match self.own.get(&buffer) {
            Some(own) => own.count.to_vec(),
            None => {
                let tile = self.plan.buffers[buffer].tile.iter();
                tile.map(|dim| dim.size).collect()
            }
        }
    }

    /// The short rows of a tile of these dims, which some fetch does not read end to
    /// end: how many axes of the innermost dim stand ahead of them, and how many
    /// elements one has. None if they are whole vectors.
    pub fn short_row(&self, dims: &Dims) -> Option<(usize, i64)> {
        let axes: Vec<usize> = self.tiled.axes.of(innermost(dims)?).collect();
        let ahead = axes.iter().rposition(|axis| self.short.contains(axis))?;
        let sizes = axes[ahead..].iter().map(|&axis| self.tiled.size_of(axis));
        let own: i64 = sizes.product();
        (own % self.units.lanes() != 0).then_some((ahead, own))
    }

    /// A tile of these dims, and the part of it that is not padding. Short rows are
    /// padded to whole vectors, each in a dim of its own: `apart` gives the dims with
    /// so many axes of the innermost one split off.
    pub fn tile_of(
        &self,
        dims: &Dims,
        apart: impl Fn(usize) -> Option<Dims>,
    ) -> Result<(Tile, Option<Window>), Refusal> {
        let tile_of = |dims: &Dims| Few::collect(dims.iter().map(|dim| self.tiled.dim(dim)));
        let Some((ahead, own)) = self.short_row(dims) else {
            return Ok((tile_of(dims)?, None));
        };
        let mut tile: Tile = match ahead {
            0 => tile_of(dims)?,
            _ => {
                let dims = apart(ahead);
                tile_of(&dims.ok_or_else(|| Refusal::unbuilt("short rows of padded ones"))?)?
            }
        };
        let held = whole(&tile)?;
        let mut rows = tile.iter_mut();
        let row = rows.rfind(|dim| dim.size == own && own > 1);
        let row = row.ok_or_else(|| Refusal::invalid("short rows in no dim"))?;
        if !row.loops.is_empty() {
            return Err(Refusal::unbuilt("short rows that a loop cuts"));
        }
        row.size = ceil(own, self.units.lanes()) * self.units.lanes();
        Ok((tile, Some(held)))
    }

    /// The same of the tile that a value lies in.
    pub fn tile_for(&self, value: ValueId, dims: &Dims) -> Result<(Tile, Option<Window>), Refusal> {
        let apart = self.kernel.apart.get(&value);
        self.tile_of(dims, |ahead| apart?.get(ahead - 1).cloned())
    }

    /// And of the one that a load brings.
    pub fn tile_loaded(&self, load: &Load) -> Result<(Tile, Option<Window>), Refusal> {
        let apart = |ahead: usize| Some(load.apart.get(ahead - 1)?.as_ref()?.factors());
        self.tile_of(&load.access.factors(), apart)
    }

    /// The part of a tile that a value is read from.
    pub fn part(&self, buffer: BufferId, taken: &[Taken]) -> Result<Window, Refusal> {
        moves::part_of(&self.sizes_held(buffer), taken)
    }

    /// What an operand takes of each dim of the tile it is read from; None for all of
    /// it. Along a dim that the loops cut, that is on the steps of `spans_read` all of
    /// a tile, or a part of a single one.
    pub fn taken(&self, operand: &Operand) -> Option<Vec<Taken>> {
        let taken = operand.taken.as_ref()?;
        let dims = self.kernel.tile_dims(operand.from.made()?);
        let here = taken.iter().zip(dims).map(|(&taken, dim)| {
            if taken.is_whole || self.tiled.loops(dim).is_empty() {
                return taken;
            }
            if self.tiled.stack(dim).is_some() {
                // A share of the part.
                let steps = self.plan.count(self.tiled.loops(dim));
                return Taken {
                    start: taken.start / steps,
                    count: taken.count / steps,
                    ..taken
                };
            }
            let size = self.tiled.size(dim);
            let last = taken.start + (taken.count - 1) * taken.step;
            if last / size > taken.start / size {
                return Taken {
                    start: 0,
                    count: size,
                    step: 1,
                    is_whole: true,
                };
            }
            Taken {
                start: taken.start % size,
                is_whole: taken.count == size,
                ..taken
            }
        });
        let here: Vec<Taken> = here.collect();
        (!here.iter().all(|taken| taken.is_whole)).then_some(here)
    }

    pub fn keeps_order(&self, operand: &Operand) -> bool {
        operand.access.here(self.tiled).keeps_order()
    }

    /// Whether an operand is all of the tile of a computed value, as it lies there.
    pub fn is_in_place(&self, operand: &Operand) -> bool {
        let access = operand.access.here(self.tiled);
        let is_all = self.taken(operand).is_none() && access.repeats_nothing();
        is_all && access.keeps_order()
    }

    /// Whether only some steps have what an operand takes of a dim.
    pub fn is_on_some_steps(&self, taken: &Taken, dim: &[Factor]) -> bool {
        let is_cut = !self.tiled.loops(dim).is_empty() && self.tiled.stack(dim).is_none();
        !taken.is_whole && is_cut
    }

    /// The steps whose tile has what an operand takes of a computed value, if not all
    /// do.
    pub fn spans_read(&self, operand: &Operand) -> Result<Spans, Refusal> {
        let (Some(taken), Some(value)) = (&operand.taken, operand.from.made()) else {
            return Ok(Spans::default());
        };
        let cut = taken.iter().zip(self.kernel.tile_dims(value));
        let cut: Vec<_> = cut
            .filter(|(taken, dim)| self.is_on_some_steps(taken, dim))
            .collect();
        let is_uneven = |&(taken, dim): &(&Taken, &Vec<Factor>)| {
            let size = self.tiled.size(dim);
            let last = taken.start + (taken.count - 1) * taken.step;
            let is_part = taken.step > 1 || taken.start % size != 0 || taken.count % size != 0;
            last / size > taken.start / size && is_part
        };
        if cut.iter().any(is_uneven) {
            return Err(Refusal::unbuilt(
                "a slice of a cut dim that is no whole tiles of it",
            ));
        }
        let cut = cut.into_iter();
        Few::collect(cut.map(|(taken, dim)| {
            let size = self.tiled.size(dim);
            // The value can itself be there on some steps only.
            let from = self.tiled.span(dim).map_or(0, |span| span.first);
            Span {
                loops: self.tiled.loops(dim),
                first: from + taken.start / size,
                end: from + (taken.start + (taken.count - 1) * taken.step) / size + 1,
            }
        }))
    }

    pub fn push(
        &mut self,
        open: &mut Open,
        what: TileOp,
        operands: Few<plan::Operand, 12>,
        sizes: &[i64],
        placed: Placed,
    ) -> Result<(), Refusal> {
        let ops = &mut self.plan.passes[open.pass].ops;
        ops.push(PassOp {
            what,
            operands,
            makes: None,
            sizes: Few::collect(sizes.iter().copied())?,
            placed,
        });
        open.last = plan::Operand::Made {
            op: ops.len() as u8 - 1,
            result: 0,
        };
        Ok(())
    }

    /// The same for an op of one operand, what the pass ends with.
    pub fn push_one(
        &mut self,
        open: &mut Open,
        what: TileOp,
        sizes: &[i64],
        placed: Placed,
    ) -> Result<(), Refusal> {
        let operands = Few::collect([open.last])?;
        self.push(open, what, operands, sizes, placed)
    }

    /// Sees what a pass ends with in these sizes.
    pub fn view(&mut self, open: &mut Open, sizes: &[i64]) -> Result<(), Refusal> {
        let own: Vec<i64> = match open.last {
            plan::Operand::Made { op, .. } => self.plan.passes[open.pass].ops[usize::from(op)]
                .sizes
                .to_vec(),
            plan::Operand::Read(read) => {
                match &self.plan.passes[open.pass].reads[usize::from(read)].held {
                    Held::Tile(_, Some(part)) => part.count.to_vec(),
                    Held::Tile(buffer, None) => {
                        let tile = self.plan.buffers[*buffer].tile.iter();
                        tile.map(|dim| dim.size).collect()
                    }
                    Held::Input(input) => self
                        .kernel
                        .module
                        .shape(self.kernel.inputs[*input])
                        .to_vec(),
                }
            }
            plan::Operand::None => vec![],
        };
        if own[..] != *sizes {
            let view = TileOp::View(Few::collect(sizes.iter().copied())?);
            self.push_one(open, view, sizes, Placed::None)?;
        }
        Ok(())
    }

    /// Has what a pass ends with be an operand as an op reads it: on the steps that have it, in
    /// its dims, with what the fetch repeats, and behind its casts.
    pub fn shape(&mut self, open: &mut Open, operand: &Operand) -> Result<(), Refusal> {
        open.narrow(&self.spans_read(operand)?)?;
        let mut sizes = self.sizes(&operand.dims);
        if let Some(reach) = self.reach(operand) {
            for side in 0..2 {
                sizes[reach.dims[side]] = reach.size(side, self.tiled);
            }
        }
        if let Some(expand) = operand.expand.filter(|_| !operand.access.repeats_nothing()) {
            // One dim for each run, of one element where it is repeated.
            let runs = operand.access.dims.iter().map(|dim| match dim.is_empty() {
                true => vec![(1, 1)],
                false => {
                    let size = |run: &moves::Run| self.tiled.size(&[run.factor]);
                    let once = |run: &moves::Run| if run.is_repeated() { 1 } else { size(run) };
                    let sizes = dim.iter().map(|run| (size(run), once(run)));
                    sizes.collect()
                }
            });
            let runs = runs.flatten().collect::<Vec<_>>();
            let [all, once]: [Vec<i64>; 2] = [
                runs.iter().map(|run| run.0).collect(),
                runs.iter().map(|run| run.1).collect(),
            ];
            self.view(open, &once)?;
            let repeat = TileOp::Resize(expand, Few::collect(all.iter().copied())?);
            self.push_one(open, repeat, &all, Placed::None)?;
        }
        self.view(open, &sizes)?;
        for &cast in &operand.casts {
            self.push_one(open, TileOp::Op(cast), &sizes, Placed::None)?;
        }
        Ok(())
    }

    /// Has the loads into parts of a buffer run ahead of the first pass that reads it.
    pub fn load_parts(&mut self, pass: PassId, buffer: BufferId) {
        for part in std::mem::take(&mut self.parts) {
            match part.buffer == buffer {
                true => self.plan.passes[pass].loads.push(part),
                false => self.parts.push(part),
            }
        }
    }

    /// Puts a pass behind the others, on the steps that bring it something new.
    pub fn end(&mut self, open: &Open) -> Result<(), Refusal> {
        let on = self.on(open.follows, open.ready, &open.spans)?;
        // One of the first step's tile and one of a sum over all steps, as `y[:1] + y.sum(0)`.
        if !open.spans.is_empty() && self.plan.times(&on) == 0 {
            return Err(Refusal::unbuilt("an op on tiles that no step has together"));
        }
        self.plan.passes[open.pass].on = on;
        self.plan.order.push(open.pass);
        self.waits.insert(open.pass, open.ready);
        Ok(())
    }

    /// The last of the steps of the loops `ready` and those of `spans`; of the loops
    /// inside all that are named, which bring nothing new, the first.
    pub fn on(&self, follows: Loops, ready: Loops, spans: &Spans) -> Result<Steps, Refusal> {
        let mut on = self.last(ready)?;
        self.within(spans, &mut on)?;
        for position in (0..self.plan.loops.len()).rev() {
            if follows.with(ready).contains(position) {
                break;
            }
            if self.plan.loops[position].steps > 1 {
                on.push(Condition {
                    loops: Loops::one(position),
                    test: Test::Is(0),
                })?;
            }
        }
        Ok(on)
    }

    /// Adds the conditions of being on these steps.
    pub fn within(&self, spans: &Spans, on: &mut Steps) -> Result<(), Refusal> {
        for &Span { loops, first, end } in spans.iter() {
            if end - first == 1 {
                let test = Test::Is(first);
                on.push(Condition { loops, test })?;
                continue;
            }
            if first > 0 {
                let test = Test::Above(first - 1);
                on.push(Condition { loops, test })?;
            }
            if end < self.steps(loops) {
                let test = Test::Below(end);
                on.push(Condition { loops, test })?;
            }
        }
        Ok(())
    }

    pub fn last(&self, loops: Loops) -> Result<Steps, Refusal> {
        let test = Test::Is(self.steps(loops) - 1);
        let last = Condition { loops, test };
        Few::collect((!loops.is_empty()).then_some(last))
    }
}

/// All of a tile.
pub fn whole(tile: &Tile) -> Result<Window, Refusal> {
    moves::window(tile.iter().map(|dim| Taken {
        start: 0,
        count: dim.size,
        step: 1,
        is_whole: true,
    }))
}

/// The innermost dim of more than one element.
pub fn innermost(dims: &Dims) -> Option<&Vec<Factor>> {
    dims.iter().rfind(|dim| !dim.is_empty())
}
