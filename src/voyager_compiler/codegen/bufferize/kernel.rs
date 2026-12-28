//! The loop nest of an ordinary kernel, as its plan asks for it.
//!
//! All follows from the step: which block a tile holds, in which slot, and what
//! is copied. Only slots that it does not tell are counted. A step loads the
//! blocks it needs, or those of the next step where a tile has a slot to spare,
//! runs its dispatches, and stores what it has finished. Where the units
//! overlap it stores what the step before has.
use super::create::ints;
use super::dispatch::{dtype, held, note};
use super::sparse::Matrix;
use super::{Allocation, Dtypes, Lowering, Metadata, Planned};
use crate::codegen::ir::module::{fail, Arg, Dtype, Error, Module, OpId, Result, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::{
    Buffer, BufferId, Condition, Dim, DmaCopy, Held, Loops, Order, Padded, PartCopy, Plan, Read,
    Start, Steps, Table, Test, Tile, Window,
};
use std::collections::HashMap;

/// A kernel whose nest is being written.
pub struct Nest<'a> {
    /// Has the kernel's region.
    pub from: &'a Module,
    /// The dtypes PyTorch holds the values of `from` in.
    pub held: &'a Dtypes,
    pub kernel: OpId,
    pub planned: &'a Planned,
    pub lowering: &'a dyn Lowering,
    /// The buffers of what the kernel reads.
    pub inputs: Vec<ValueId>,
    /// Where its results go.
    pub results: Vec<ValueId>,
    /// The sparse matrix it packs or reads.
    pub matrix: Option<Matrix>,
    /// The tiles, by buffer of the plan.
    pub tiles: Vec<ValueId>,
    /// Those that the backend has beside them.
    pub own: Vec<ValueId>,
}

/// What a step of the loop is.
#[derive(Clone)]
pub struct At {
    /// The index of each loop of the plan.
    pub loops: Vec<Arg>,
    /// How many blocks a buffer has held before the step's own, for each whose
    /// slots the indices do not tell.
    pub held: HashMap<BufferId, Arg>,
}

/// What a store sends to DRAM: a tile, or a part of one.
struct Stored<'a> {
    buffer: BufferId,
    part: Option<&'a Window>,
    copy: &'a DmaCopy,
}

/// What a load brings: all of a tile, or a part of one.
#[derive(Clone, Copy)]
enum Loaded<'a> {
    Whole(BufferId, &'a DmaCopy),
    Part(&'a PartCopy),
}

impl Loaded<'_> {
    fn buffer(self) -> BufferId {
        match self {
            Self::Whole(buffer, _) => buffer,
            Self::Part(part) => part.buffer,
        }
    }
}

impl<'a> Nest<'a> {
    pub fn plan(&self) -> &'a Plan {
        &self.planned.plan
    }

    /// Writes the nest at the insert point.
    pub fn write(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.check()?;
        self.allocate(m, metadata)?;
        self.own = self.lowering.own_tiles(self, m, metadata)?;
        self.open_matrix(m)?;
        let steps = self.plan().steps();
        let counted = self.counted();
        let none = vec![Arg::Int(0); counted.len()];
        let first = self.at(m, &Arg::Int(0), &none)?;
        for load in self.loads_in_turn(true) {
            self.load_one(m, load, &first)?;
        }
        let held = m.repeat((0, steps), none, |m, step, held| {
            self.step(m, metadata, step, held)
        })?;
        if self.plan().has_two_in_flight {
            let held = one_less(m, &held)?;
            let last = self.at(m, &Arg::Int(steps - 1), &held)?;
            self.store_tiles(m, &last)?;
        }
        self.close_matrix(m)
    }

    /// Refuses what no nest is written for.
    fn check(&self) -> Result<()> {
        let plan = self.plan();
        if plan.buffers.iter().any(|b| plan.loads_ahead(b) > 1) {
            return fail("a copy more than one step from its dispatch is not built");
        }
        Ok(())
    }

    /// A step. `held` counts the blocks that ended before it, by `counted`.
    /// Returns the counts of the next step.
    fn step(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        step: &Arg,
        held: &[Arg],
    ) -> Result<Vec<Arg>> {
        let plan = self.plan();
        let now = self.at(m, step, held)?;
        let mut held_next = vec![];
        for (buffer, held) in self.counted().into_iter().zip(held) {
            let ends = self.ends(m, buffer, step, &now)?;
            let more = m.arith(ops::ADDI, held, &Arg::Int(1))?;
            held_next.push(m.select(&ends, &more, held)?);
        }
        for load in self.loads_in_turn(false) {
            self.load_one(m, load, &now)?;
        }
        for load in self.loads_in_turn(true) {
            if !self.is_ahead(load.buffer()) {
                continue;
            }
            let next = m.arith(ops::ADDI, step, &Arg::Int(1))?;
            let is_there = m.compare("slt", &next, &Arg::Int(plan.steps()))?;
            m.when(&is_there, |m| {
                let next = self.at(m, &next, &held_next)?;
                self.load_one(m, load, &next)
            })?;
        }
        self.gather(m, metadata, &now)?;
        for &pass in &plan.order {
            let runs = self.holds(m, &plan.passes[pass].on, &now)?;
            m.when(&runs, |m| self.lowering.pass(self, m, metadata, pass, &now))?;
        }
        self.pack(m, metadata, &now)?;
        if !plan.has_two_in_flight {
            self.store_tiles(m, &now)?;
            return Ok(held_next);
        }
        let is_there = m.compare("sge", step, &Arg::Int(1))?;
        m.when(&is_there, |m| {
            let before = m.arith(ops::SUBI, step, &Arg::Int(1))?;
            // What the step before stores has ended with it.
            let held = one_less(m, held)?;
            let before = self.at(m, &before, &held)?;
            self.store_tiles(m, &before)
        })?;
        Ok(held_next)
    }
}

/// The buffers.
impl<'a> Nest<'a> {
    /// The tiles that are loaded whole, in the order a step loads them.
    fn loads(&self) -> Vec<(BufferId, &'a DmaCopy)> {
        let buffers = &self.plan().buffers;
        let loads = buffers.iter().enumerate();
        let mut loads: Vec<_> = loads
            .filter_map(|(id, buffer)| Some((id, buffer.load.as_ref()?)))
            .collect();
        loads.sort_by_key(|&(id, _)| self.plan().load_rank(id));
        loads
    }

    /// The loads that the first step finds done, or the others, in the order a step
    /// issues them: those into parts of tiles come, for each pass, before the first tile
    /// that only it or a later one reads.
    fn loads_in_turn(&self, is_early: bool) -> Vec<Loaded<'a>> {
        let plan = self.plan();
        let whole = self.loads().into_iter();
        let mut whole = whole
            .filter(|&(buffer, _)| self.starts_loaded(buffer) == is_early)
            .peekable();
        let mut loads = vec![];
        for (nth, &pass) in plan.order.iter().enumerate() {
            let parts = plan.passes[pass].loads.iter();
            let parts = parts.filter(|part| self.is_ahead(part.buffer) == is_early);
            let mut parts = parts.map(Loaded::Part).peekable();
            if parts.peek().is_none() {
                continue;
            }
            let before = &plan.order[..nth];
            let is_read = |&(buffer, _): &(BufferId, _)| {
                let mut reads = before.iter().flat_map(|&pass| &plan.passes[pass].reads);
                reads.any(|read| matches!(read.held, Held::Tile(id, _) if id == buffer))
            };
            while let Some((buffer, copy)) = whole.next_if(is_read) {
                loads.push(Loaded::Whole(buffer, copy));
            }
            loads.extend(parts);
        }
        loads.extend(whole.map(|(buffer, copy)| Loaded::Whole(buffer, copy)));
        loads
    }

    /// The stores, in the order the passes make their tiles: a result after the
    /// other, the pieces of one from the first on.
    fn stores(&self) -> Vec<Stored<'a>> {
        let plan = self.plan();
        let whole = plan.buffers.iter().enumerate();
        let whole = whole.filter_map(|(buffer, kept)| {
            let copy = kept.store.as_ref()?;
            Some(Stored {
                buffer,
                part: None,
                copy,
            })
        });
        let passes = plan
            .order
            .iter()
            .flat_map(|&pass| &plan.passes[pass].stores);
        let parts = passes.map(|store| Stored {
            buffer: store.buffer,
            part: Some(&store.part),
            copy: &store.copy,
        });
        let mut stores: Vec<_> = whole.chain(parts).collect();
        stores.sort_by_key(|store| {
            let start = store.copy.moves.place.map(|place| place.start.to_vec());
            let made_at = plan.made_at(store.buffer);
            (made_at, store.copy.tensor, start.unwrap_or_default())
        });
        stores
    }

    fn allocate(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        let plan = self.plan();
        // First those that only a sparse matrix has.
        let mut order = vec![];
        if let Some(sparse) = &plan.sparse {
            if sparse.counts.is_none() {
                order.extend([sparse.data, sparse.indices]);
            }
            order.extend(self.table(Table::Position));
            order.push(sparse.table);
        }
        order.extend(self.loads().into_iter().map(|(buffer, _)| buffer));
        let stored = self.stores().into_iter();
        order.extend(stored.filter(|s| s.part.is_none()).map(|s| s.buffer));
        let known = order.clone();
        order.extend((0..plan.buffers.len()).filter(|id| !known.contains(id)));
        let mut tiles = vec![None; plan.buffers.len()];
        for id in order {
            let buffer = &plan.buffers[id];
            if buffer.over.is_some() {
                continue;
            }
            let source = match &buffer.load {
                Some(load) => Some(self.input(load.tensor)?),
                None => None,
            };
            let name = format!("{}_tile", self.name_of(m, id, source));
            let stored = Dtype(buffer.stored_as.name().into());
            let own = self.lowering.allocation(buffer);
            let Allocation {
                shape, attributes, ..
            } = own;
            let tile = m.alloc_with(&shape, &stored, own.space, buffer.slots, attributes, &name)?;
            if let Some(group) = buffer.bank_group {
                let before = plan.buffers[..id].iter();
                let place = before.filter(|b| b.bank_group == Some(group)).count();
                let name = m[tile].name.clone();
                metadata.banks.insert(name, (group as i64, place as i64));
            }
            // PyTorch holds a copy as it holds what is copied.
            // One that a move has made it stores as a result of the kernel.
            let mut parts = plan.passes.iter().flat_map(|pass| &pass.stores);
            let part = parts.find(|part| part.buffer == id).map(|part| part.copy);
            let store = buffer.store.or(part);
            let result = store.map(|copy| self.from[self.kernel].results[copy.tensor]);
            let keeps = match (source, self.value_in(id).or(result)) {
                (Some(source), _) => held(m, &metadata.dtypes, source),
                (None, Some(value)) if dtype(&self.from[value].typ) == stored => {
                    held(self.from, self.held, value)
                }
                (None, _) => stored.0,
            };
            note(m, &mut metadata.dtypes, tile, &keeps);
            tiles[id] = Some(tile);
        }
        // One that is written over another one has the tile of that.
        for id in 0..tiles.len() {
            let mut home = id;
            while let Some(over) = plan.buffers[home].over {
                home = over;
            }
            tiles[id] = tiles[home];
        }
        let tiles: Option<_> = tiles.into_iter().collect();
        self.tiles = tiles.ok_or_else(|| Error("a tile without a buffer".into()))?;
        Ok(())
    }

    /// What a tile is called after: the tensor it holds a block of.
    fn name_of(&self, m: &Module, id: BufferId, source: Option<ValueId>) -> String {
        match (source, self.value_in(id)) {
            (Some(source), _) => m[source].name.clone(),
            (None, Some(value)) => self.from[value].name.replace('#', "_"),
            (None, None) => "partial".into(),
        }
    }

    /// The value whose block a pass writes into a buffer, or reads from one that loads
    /// fill; None for a table of partial results.
    fn value_in(&self, id: BufferId) -> Option<ValueId> {
        let mut made = self.plan().passes.iter().flat_map(|pass| {
            let into = pass.writes.iter().filter(move |write| write.into == id);
            into.filter_map(|write| self.value_of(pass, write.what))
        });
        let reads = self.plan().passes.iter().flat_map(|pass| &pass.reads);
        let held = |read: &&Read| matches!(read.held, Held::Tile(tile, _) if tile == id);
        made.next()
            .or_else(|| reads.filter(held).find_map(|read| read.value))
    }

    /// The buffer in DRAM of an input of the kernel.
    pub fn input(&self, input: usize) -> Result<ValueId> {
        match self.inputs.get(input) {
            Some(buffer) => Ok(*buffer),
            None => fail("a kernel lacks an operand"),
        }
    }

    /// Whether some loop brings a tile another block.
    fn moves(&self, buffer: BufferId) -> bool {
        let tile = &self.plan().buffers[buffer].tile;
        (0..self.plan().loops.len()).any(|at| self.plan().advance(tile, at).is_some())
    }
    /// Whether a tile is loaded one step ahead.
    fn is_ahead(&self, buffer: BufferId) -> bool {
        self.plan().loads_ahead(&self.plan().buffers[buffer]) > 0 && self.moves(buffer)
    }
    /// Whether the first step finds its block of a tile loaded.
    fn starts_loaded(&self, buffer: BufferId) -> bool {
        !self.moves(buffer) || self.is_ahead(buffer)
    }
}

/// The arithmetic on a step.
impl Nest<'_> {
    fn at(&self, m: &mut Module, step: &Arg, held: &[Arg]) -> Result<At> {
        let lengths: Vec<_> = self.plan().loops.iter().map(|l| l.steps).collect();
        Ok(At {
            loops: m.delinearize(step, &lengths)?,
            held: self
                .counted()
                .into_iter()
                .zip(held.iter().cloned())
                .collect(),
        })
    }

    /// The index of some loops together.
    pub fn index(&self, m: &mut Module, loops: Loops, at: &At) -> Result<Arg> {
        let mut index = Arg::Int(0);
        for position in loops.iter() {
            let steps = self.plan().loops[position].steps;
            index = m.arith(ops::MULI, &index, &Arg::Int(steps))?;
            index = m.arith(ops::ADDI, &index, &at.loops[position])?;
        }
        Ok(index)
    }

    /// Whether all conditions hold.
    pub fn holds(&self, m: &mut Module, steps: &Steps, at: &At) -> Result<Arg> {
        let mut all = Arg::Bool(true);
        for condition in steps.iter() {
            let index = self.index(m, condition.loops, at)?;
            let holds = match condition.test {
                Test::Is(n) => m.compare("eq", &index, &Arg::Int(n)),
                Test::Above(n) => m.compare("sgt", &index, &Arg::Int(n)),
                Test::Below(n) => m.compare("slt", &index, &Arg::Int(n)),
                Test::Starts(n) => {
                    let past = m.arith(ops::REMSI, &index, &Arg::Int(n))?;
                    m.compare("eq", &past, &Arg::Int(0))
                }
            }?;
            all = m.arith(ops::ANDI, &all, &holds)?;
        }
        Ok(all)
    }

    /// Which of its blocks a dim of a tile holds.
    fn block(&self, m: &mut Module, dim: &Dim, at: &At) -> Result<Arg> {
        if dim.stretched {
            return Ok(Arg::Int(0));
        }
        let steps = |position: usize| self.plan().loops[position].steps;
        // For so many steps of a loop the dim keeps its block.
        let stays = |position| self.plan().stays(dim, position);
        let moving = dim
            .loops
            .iter()
            .filter(|&position| stays(position) < steps(position));
        let moving: Vec<_> = moving.collect();
        let mut inner = moving.iter().skip(1);
        let block = if inner.all(|&position| steps(position) % stays(position) == 0) {
            let mut block = Arg::Int(0);
            for position in moving {
                let every = stays(position);
                block = m.arith(ops::MULI, &block, &Arg::Int(steps(position) / every))?;
                let index = m.arith(ops::DIVSI, &at.loops[position], &Arg::Int(every))?;
                block = m.arith(ops::ADDI, &block, &index)?;
            }
            block
        } else {
            let index = self.index(m, dim.loops, at)?;
            m.arith(ops::DIVSI, &index, &Arg::Int(dim.hold))?
        };
        match dim.wrap {
            Some(wrap) => m.arith(ops::REMSI, &block, &Arg::Int(wrap)),
            None => Ok(block),
        }
    }

    /// The slot that holds the block of a step. The blocks take the slots in
    /// turn, in the order the steps visit them. One that stays in its slot
    /// while the loops around it go on is visited once.
    fn slot(&self, m: &mut Module, id: BufferId, at: &At) -> Result<Arg> {
        let plan = self.plan();
        let buffer = &plan.buffers[id];
        if let Some(sparse) = plan
            .sparse
            .as_ref()
            .filter(|sparse| sparse.counts.is_none())
        {
            if [sparse.data, sparse.indices].contains(&id) {
                return self.gathered_slot(m, sparse, at);
            }
        }
        if let Some(held) = at.held.get(&id) {
            return m.arith(ops::REMSI, held, &Arg::Int(buffer.slots));
        }
        let (tile, on) = self.visits(buffer, id);
        let (mut visit, mut blocks) = (Arg::Int(0), 1);
        for (position, l) in plan.loops.iter().enumerate().rev() {
            if buffer.slots == 1 {
                break;
            }
            let every = match blocks > buffer.slots {
                true => Some(1),
                false => plan.advance(tile, position),
            };
            let Some(every) = every else {
                continue;
            };
            // The indices of this loop that have a block.
            let (mut first, mut end) = (0, l.steps);
            for condition in on.iter().filter(|c| c.loops.contains(position)) {
                match condition.test {
                    Test::Above(n) => first = first.max(n + 1),
                    Test::Below(n) => end = end.min(n),
                    // All its blocks are on one index.
                    _ => (first, end) = (0, 0),
                }
            }
            if end <= first {
                continue;
            }
            let index = m.arith(ops::SUBI, &at.loops[position], &Arg::Int(first))?;
            let index = m.arith(ops::DIVSI, &index, &Arg::Int(every))?;
            let index = m.arith(ops::MULI, &index, &Arg::Int(blocks % buffer.slots))?;
            visit = m.arith(ops::ADDI, &index, &visit)?;
            blocks *= (end - first + every - 1) / every;
        }
        match blocks <= buffer.slots {
            true => Ok(visit),
            false => m.arith(ops::REMSI, &visit, &Arg::Int(buffer.slots)),
        }
    }

    /// The buffers whose slots the indices do not tell: their blocks come on
    /// every nth step, or on a run of steps of several loops. The loop counts
    /// them.
    fn counted(&self) -> Vec<BufferId> {
        let is_told = |condition: &Condition| match condition.test {
            Test::Is(_) => true,
            Test::Above(_) | Test::Below(_) => condition.loops.iter().count() == 1,
            Test::Starts(_) => false,
        };
        let buffers = self.plan().buffers.iter().enumerate();
        let counted = buffers.filter(|&(id, buffer)| {
            buffer.slots > 1 && !self.visits(buffer, id).1.iter().all(is_told)
        });
        counted.map(|(id, _)| id).collect()
    }

    /// Whether a step is the last on the block that a buffer holds.
    fn ends(&self, m: &mut Module, id: BufferId, step: &Arg, now: &At) -> Result<Arg> {
        let (tile, on) = self.visits(&self.plan().buffers[id], id);
        let next = m.arith(ops::ADDI, step, &Arg::Int(1))?;
        let mut ends = m.compare("sge", &next, &Arg::Int(self.plan().steps()))?;
        let lengths: Vec<_> = self.plan().loops.iter().map(|l| l.steps).collect();
        let next = At {
            loops: m.delinearize(&next, &lengths)?,
            held: HashMap::new(),
        };
        for dim in tile.iter() {
            let blocks = [self.block(m, dim, now)?, self.block(m, dim, &next)?];
            let moves = m.compare("ne", &blocks[0], &blocks[1])?;
            ends = m.arith(ops::ORI, &ends, &moves)?;
        }
        let runs = self.holds(m, &on, now)?;
        m.arith(ops::ANDI, &ends, &runs)
    }

    /// The tile whose blocks take turns in the slots of a buffer, and the steps
    /// that have one.
    fn visits<'b>(&'b self, buffer: &'b Buffer, id: BufferId) -> (&'b Tile, Steps) {
        match buffer.load.as_ref().or(buffer.store.as_ref()) {
            Some(copy) => (self.tile_of(id, copy), copy.on),
            // A store of a part of it can skip blocks that a pass writes.
            None => (&buffer.tile, Steps::default()),
        }
    }
    fn tile_of<'b>(&'b self, id: BufferId, copy: &'b DmaCopy) -> &'b Tile {
        copy.tile(&self.plan().buffers[id])
    }

    /// Where the block of a copy starts, by dim of the buffer in DRAM.
    fn starts(&self, m: &mut Module, copy: &DmaCopy, tile: &Tile, at: &At) -> Result<Vec<Arg>> {
        let mut starts = vec![Arg::Int(0); tile.len()];
        for (place, dim) in tile.iter().enumerate() {
            let block = self.block(m, dim, at)?;
            let pitch = copy.moves.pitch.map_or(dim.size, |pitch| pitch[place]);
            let into = copy.moves.order.map_or(place, |order| order[place]);
            starts[into] = m.arith(ops::MULI, &block, &Arg::Int(pitch))?;
        }
        Ok(starts)
    }
}

/// The copies.
impl Nest<'_> {
    /// The tile a buffer holds on a step.
    pub fn tile(&self, m: &mut Module, id: BufferId, at: &At) -> Result<ValueId> {
        let own = &self.plan().buffers[id];
        if own.row.is_some() {
            let sizes = sizes(&own.tile);
            let row = self.row(m, id, Arg::Int(0), sizes.iter().product(), at)?;
            return m.reshaped(row, &sizes);
        }
        let slot = match own.over {
            // Over the one that the other tile has on this step.
            Some(over) => self.tile(m, over, at)?,
            None if own.slots == 1 => self.tiles[id],
            None => {
                let mut held = m[self.tiles[id]].typ.shape().to_vec();
                held[0] = 1;
                let mut offsets = vec![Arg::Int(0); held.len()];
                offsets[0] = self.slot(m, id, at)?;
                let strides = vec![1; held.len()];
                m.subview(self.tiles[id], offsets, &held, &strides, &[0])?
            }
        };
        m.reshaped(slot, &sizes(&own.tile))
    }

    /// So many elements of a tile that is held as one row.
    fn row(
        &self,
        m: &mut Module,
        id: BufferId,
        start: Arg,
        count: i64,
        at: &At,
    ) -> Result<ValueId> {
        match self.plan().buffers[id].slots {
            1 => m.subview(self.tiles[id], vec![start], &[count], &[1], &[]),
            _ => {
                let place = vec![self.slot(m, id, at)?, start];
                m.subview(self.tiles[id], place, &[1, count], &[1, 1], &[0])
            }
        }
    }

    /// What a pass reads or writes of a tile.
    pub fn region(
        &self,
        m: &mut Module,
        id: BufferId,
        part: Option<&Window>,
        padded: Option<&Padded>,
        at: &At,
    ) -> Result<ValueId> {
        let Some(padded) = padded else {
            let tile = self.tile(m, id, at)?;
            return match part {
                Some(part) => self.part(m, tile, part, at),
                None => Ok(tile),
            };
        };
        let tile = sizes(&self.plan().buffers[id].tile);
        let (outer, inner) = tile.split_at(padded.from);
        let mut starts = vec![];
        for start in part.iter().flat_map(|part| part.start.iter()) {
            starts.push(self.start(m, start, at)?);
        }
        starts.resize(tile.len(), Arg::Int(0));
        // Where the first row starts in its dims.
        let (mut first, mut stride) = (Arg::Int(0), 1);
        for (start, size) in starts.split_off(padded.from).iter().zip(inner).rev() {
            let own = m.arith(ops::MULI, start, &Arg::Int(stride))?;
            first = m.arith(ops::ADDI, &first, &own)?;
            stride *= size;
        }
        let mut counts = part.map_or(outer.to_vec(), |part| part.count[..padded.from].to_vec());
        let taken = padded.taken();
        let mut rows = [outer, &[stride]].concat();
        let from = match self.plan().room_past(id, part, padded) {
            None => {
                starts.push(first);
                self.tile(m, id, at)?
            }
            Some(_) => {
                // The rows are counted from there, so each has all of its elements.
                if padded.from == 0 {
                    rows = vec![taken];
                }
                starts.push(Arg::Int(0));
                self.row(m, id, first, rows.iter().product(), at)?
            }
        };
        let from = m.reshaped(from, &rows)?;
        counts.push(taken);
        let mut steps = vec![1; counts.len()];
        if let Some(part) = part {
            steps[..padded.from].copy_from_slice(&part.step[..padded.from]);
        }
        let region = m.subview(from, starts, &counts, &steps, &[])?;
        m.reshaped(region, &padded.sizes)
    }

    /// A part of a tile, which can move with a loop.
    pub fn part(&self, m: &mut Module, tile: ValueId, part: &Window, at: &At) -> Result<ValueId> {
        let mut offsets = vec![];
        for start in part.start.iter() {
            offsets.push(self.start(m, start, at)?);
        }
        m.subview(tile, offsets, &part.count, &part.step, &[])
    }

    fn start(&self, m: &mut Module, start: &Start, at: &At) -> Result<Arg> {
        let Some((position, by)) = start.moves else {
            return Ok(Arg::Int(start.at));
        };
        let moved = m.arith(ops::MULI, &at.loops[position], &Arg::Int(by))?;
        m.arith(ops::ADDI, &moved, &Arg::Int(start.at))
    }

    /// Loads the block of a step into its tile, if the step brings one.
    fn load_tile(&self, m: &mut Module, id: BufferId, load: &DmaCopy, at: &At) -> Result<()> {
        let plan = self.plan();
        let buffer = &plan.buffers[id];
        // One that stays is loaded once, whatever steps read it.
        let runs = match self.moves(id) {
            true => {
                let steps = plan.load_steps(buffer, load);
                self.holds(m, &steps.map_err(|e| Error(e.reason))?, at)?
            }
            false => Arg::Bool(true),
        };
        m.when(&runs, |m| {
            let mut into = self.tile(m, id, at)?;
            let tile = self.tile_of(id, load);
            if load.tile.is_some() {
                // The rest of the buffer is padding.
                let ones = vec![1; tile.len()];
                let front = vec![Arg::Int(0); tile.len()];
                into = m.subview(into, front, &sizes(tile), &ones, &[])?;
            }
            self.load(m, load, tile, into, at)
        })
    }

    fn load_one(&self, m: &mut Module, load: Loaded, at: &At) -> Result<()> {
        match load {
            Loaded::Whole(buffer, copy) => self.load_tile(m, buffer, copy, at),
            Loaded::Part(part) => self.load_part(m, part, at),
        }
    }

    /// Loads into a part of a tile what a step needs of it.
    fn load_part(&self, m: &mut Module, part: &PartCopy, at: &At) -> Result<()> {
        let runs = self.holds(m, &part.copy.on, at)?;
        m.when(&runs, |m| {
            let into = self.tile(m, part.buffer, at)?;
            let into = self.part(m, into, &part.part, at)?;
            let tile = self.tile_of(part.buffer, &part.copy);
            self.load(m, &part.copy, tile, into, at)
        })
    }

    /// Copies the block of a step into a tile, or a part of one.
    fn load(
        &self,
        m: &mut Module,
        load: &DmaCopy,
        tile: &Tile,
        mut into: ValueId,
        at: &At,
    ) -> Result<()> {
        let moves = &load.moves;
        let mut from = self.input(load.tensor)?;
        let landed = moves.landed.as_ref().unwrap_or(tile);
        into = m.reshaped(into, &sizes(landed))?;
        if let Some(shape) = moves.seen_as {
            from = m.reshaped(from, &shape)?;
        }
        let mut starts = self.starts(m, load, landed, at)?;
        let own = |window: &Window| window.step.iter().all(|&step| step == 1);
        match &moves.window {
            Some(window) if moves.pad.is_none() && own(window) => {
                for (start, first) in starts.iter_mut().zip(window.start.iter()) {
                    *start = m.arith(ops::ADDI, start, &Arg::Int(first.at))?;
                }
            }
            Some(window) => from = window_of(m, from, window)?,
            None => {}
        }
        if let Some(place) = moves.place {
            for (start, &first) in starts.iter_mut().zip(place.start.iter()) {
                *start = m.arith(ops::ADDI, start, &Arg::Int(first))?;
            }
        }
        let mut how = vec![];
        if let Some(order) = moves.order {
            how.push(("permutation", listed(&order)));
        }
        if let Some(pad) = moves.pad {
            let mut before = vec![0; pad.before.len()];
            for (place, &ahead) in pad.before.iter().enumerate() {
                before[moves.order.map_or(place, |order| order[place])] = ahead;
            }
            how.push(("padding", ints(&before)));
            how.push(("value", Arg::Float(pad.fill)));
        }
        self.lowering.load(m, from, into, starts, how)
    }

    /// Stores the tiles that a step has finished.
    fn store_tiles(&self, m: &mut Module, at: &At) -> Result<()> {
        let plan = self.plan();
        for Stored { buffer, part, copy } in self.stores() {
            let steps = plan.store_steps(&plan.buffers[buffer], copy);
            let ends = self.holds(m, &steps.map_err(|e| Error(e.reason))?, at)?;
            m.when(&ends, |m| {
                let mut from = self.tile(m, buffer, at)?;
                if let Some(part) = part {
                    from = self.part(m, from, part, at)?;
                }
                let tile = self.tile_of(buffer, copy);
                from = m.reshaped(from, &sizes(tile))?;
                let mut starts = self.starts(m, copy, tile, at)?;
                if let Some(place) = copy.moves.place {
                    for (start, &first) in starts.iter_mut().zip(place.start.iter()) {
                        *start = m.arith(ops::ADDI, start, &Arg::Int(first))?;
                    }
                }
                let order = copy
                    .moves
                    .order
                    .map(|order| ("permutation", listed(&order)));
                let mut into = self.results[copy.tensor];
                let result = self.from[self.kernel].results[copy.tensor];
                let mut whole = self.from.shape(result);
                if let Some(shape) = &copy.moves.seen_as {
                    into = m.reshaped(into, shape)?;
                    whole = shape;
                }
                let seen = m[into].typ.shape().to_vec();
                if whole != seen {
                    // The program keeps the result in the shape of a view of it.
                    let block = block_seen_as(&sizes(tile), whole, &seen);
                    let Some(block) = block else {
                        return fail("a tile that is no block of its result's buffer");
                    };
                    let shape: Vec<_> = block.iter().map(|dim| dim.size).collect();
                    from = m.reshaped(from, &shape)?;
                    starts = starts_seen_as(m, &block, &starts)?;
                }
                let how = order.into_iter().collect();
                self.lowering.store(m, from, into, starts, how)
            })?;
        }
        Ok(())
    }
}

/// A dim of a block: its size, and where it starts, if not at the front: so many
/// times the start along a dim that the block has in another shape.
pub struct SeenDim {
    pub size: i64,
    pub start: Option<(usize, i64)>,
}

/// The block of a tensor `whole` that a tile holds, in the shape `seen` of the
/// tensor. None where it is no block there: only the first of the dims that are
/// regrouped can be cut, and it must hold whole rows of the others.
pub fn block_seen_as(tile: &[i64], whole: &[i64], seen: &[i64]) -> Option<Vec<SeenDim>> {
    let mut block = vec![];
    let (mut own, mut other) = (0, 0);
    while own < whole.len() && other < seen.len() {
        let (first, shown) = (own, other);
        let (mut elements, mut wanted) = (whole[own], seen[other]);
        (own, other) = (own + 1, other + 1);
        while elements != wanted {
            if elements < wanted {
                elements *= whole.get(own)?;
                own += 1;
            } else {
                wanted *= seen.get(other)?;
                other += 1;
            }
        }
        let uncut = |&size: &i64| SeenDim { size, start: None };
        if tile[first..own] == whole[first..own] {
            block.extend(seen[shown..other].iter().map(uncut));
            continue;
        }
        let behind = first + 1..own;
        let held: i64 = whole[behind.clone()].iter().product();
        let row: i64 = seen[shown + 1..other].iter().product();
        if tile[behind.clone()] != whole[behind] || held % row != 0 {
            return None;
        }
        block.push(SeenDim {
            size: tile[first] * (held / row),
            start: Some((first, held / row)),
        });
        block.extend(seen[shown + 1..other].iter().map(uncut));
    }
    (own == whole.len() && other == seen.len()).then_some(block)
}

/// Where a block that starts at `own` in its tile's shape starts in another one.
fn starts_seen_as(m: &mut Module, block: &[SeenDim], own: &[Arg]) -> Result<Vec<Arg>> {
    let mut starts = vec![];
    for dim in block {
        starts.push(match dim.start {
            Some((from, times)) => m.arith(ops::MULI, &own[from], &Arg::Int(times))?,
            None => Arg::Int(0),
        });
    }
    Ok(starts)
}

/// The number of each count ahead of it.
fn one_less(m: &mut Module, counts: &[Arg]) -> Result<Vec<Arg>> {
    let less = counts
        .iter()
        .map(|count| m.arith(ops::SUBI, count, &Arg::Int(1)));
    less.collect()
}

/// The part of a buffer that a window shows. One element can stand for many.
fn window_of(m: &mut Module, from: ValueId, window: &Window) -> Result<ValueId> {
    let starts = window.start.iter().map(|start| Arg::Int(start.at));
    let strides: Vec<_> = window.step.iter().map(|&step| step.max(1)).collect();
    let counts = window.count.iter().zip(window.step.iter());
    let counts = counts.map(|(&count, &step)| if step == 0 { 1 } else { count });
    let own = m.subview(
        from,
        starts.collect(),
        &counts.collect::<Vec<_>>(),
        &strides,
        &[],
    )?;
    if m[own].typ.shape() == &window.count[..] {
        return Ok(own);
    }
    let name = format!("{}_repeated", m[from].name);
    m.create_view(
        ops::EXPAND,
        vec![Arg::Value(own), ints(&window.count)],
        &name,
    )
}

pub fn sizes(tile: &Tile) -> Vec<i64> {
    tile.iter().map(|dim| dim.size).collect()
}

fn listed(order: &Order) -> Arg {
    Arg::List(order.iter().map(|&dim| Arg::Int(dim as i64)).collect())
}
