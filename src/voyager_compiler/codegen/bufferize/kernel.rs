//! The loop nest of an ordinary kernel, as its plan asks for it.
//!
//! All follows from the step: which block a tile holds, in which slot, and what
//! is copied. Only slots that it does not tell are counted. A step loads the
//! blocks it needs, or those of the next step where a tile has a slot to spare,
//! runs its dispatches, and stores what it has finished. Where the units
//! overlap it stores what the step before has.
use super::create::ints;
use super::dispatch::{held, note};
use super::sparse::Matrix;
use super::{Dtypes, Hooks, Metadata, Planned};
use crate::codegen::ir::module::{fail, Arg, Dtype, Error, Module, OpId, Result, Space, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::{
    Buffer, BufferId, Condition, Dim, DmaCopy, Held, Loops, Order, Plan, Steps, Table, Test, Tile,
    Window,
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
    pub hooks: &'a Hooks,
    /// The buffers of what the kernel reads. None for an input whose loads name
    /// the one it is a run of.
    pub inputs: Vec<Option<ValueId>>,
    /// Where its results go.
    pub results: Vec<ValueId>,
    /// The sparse matrix it packs or reads.
    pub matrix: Option<Matrix>,
    /// The tiles, by buffer of the plan.
    pub tiles: Vec<ValueId>,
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

impl<'a> Nest<'a> {
    pub fn plan(&self) -> &'a Plan {
        &self.planned.plan
    }

    /// Writes the nest at the insert point.
    pub fn write(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.check()?;
        self.allocate(m, metadata)?;
        self.open_matrix(m)?;
        let steps = self.plan().steps();
        let counted = self.counted();
        let none = vec![Arg::Int(0); counted.len()];
        let first = self.at(m, &Arg::Int(0), &none)?;
        for (buffer, load) in self.loads() {
            if !self.moves(buffer) || self.is_ahead(buffer) {
                self.load_tile(m, buffer, load, &first)?;
            }
        }
        let held = m.repeat((0, steps), none, |m, step, held| {
            self.step(m, metadata, step, held)
        })?;
        if self.plan().store_lag > 0 {
            let held = one_less(m, &held)?;
            let last = self.at(m, &Arg::Int(steps - 1), &held)?;
            self.store_tiles(m, &last)?;
        }
        self.close_matrix(m)
    }

    /// Refuses what no nest is written for.
    fn check(&self) -> Result<()> {
        let plan = self.plan();
        if plan.store_lag > 1 || plan.buffers.iter().any(|b| plan.loads_ahead(b) > 1) {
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
        let loads = self.loads();
        for (place, &(buffer, load)) in loads.iter().enumerate() {
            self.load_parts(m, &loads, place, &now)?;
            if self.is_ahead(buffer) {
                let next = m.arith(ops::ADDI, step, &Arg::Int(1))?;
                let is_there = m.compare("slt", &next, &Arg::Int(plan.steps()))?;
                m.when(&is_there, |m| {
                    let next = self.at(m, &next, &held_next)?;
                    self.load_tile(m, buffer, load, &next)
                })?;
            } else if self.moves(buffer) {
                self.load_tile(m, buffer, load, &now)?;
            }
        }
        self.load_parts(m, &loads, loads.len(), &now)?;
        self.gather(m, metadata, &now)?;
        for &pass in &plan.order {
            let pass = &plan.passes[pass];
            let runs = self.holds(m, &pass.on, &now)?;
            m.when(&runs, |m| self.dispatch(m, metadata, pass, &now))?;
        }
        self.pack(m, metadata, &now)?;
        if plan.store_lag == 0 {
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
    /// The tiles that are loaded whole, in the order the kernel first takes
    /// their tensors.
    fn loads(&self) -> Vec<(BufferId, &'a DmaCopy)> {
        let buffers = self.plan().buffers.iter().enumerate();
        let mut loads: Vec<_> = buffers
            .filter_map(|(id, buffer)| Some((id, buffer.load.as_ref()?)))
            .collect();
        let inputs = &self.planned.inputs;
        let place = |tensor: usize| inputs.iter().position(|&other| other == inputs[tensor]);
        loads.sort_by_key(|(_, load)| place(load.tensor));
        loads
    }

    /// The stores: a result after the other, the pieces of one from the first
    /// on.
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
            (store.copy.tensor, start.unwrap_or_default())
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
            let source = match &buffer.load {
                Some(load) => Some(self.input(load.tensor)?),
                None => None,
            };
            let name = format!("{}_tile", self.name_of(m, id, source));
            let dtype = Dtype(buffer.stored_as.name().into());
            let shape = sizes(&buffer.tile);
            let tile = m.alloc(&shape, &dtype, Space::Scratchpad, buffer.slots, &name)?;
            if let Some(group) = buffer.bank_group {
                let before = plan.buffers[..id].iter();
                let place = before.filter(|b| b.bank_group == Some(group)).count();
                let name = m[tile].name.clone();
                metadata.banks.insert(name, (group as i64, place as i64));
            }
            // PyTorch holds a copy as it holds what is copied.
            let keeps = match source {
                Some(source) => held(m, &metadata.dtypes, source),
                None => buffer.computed_as.name().to_string(),
            };
            note(m, &mut metadata.dtypes, tile, &keeps);
            tiles[id] = Some(tile);
        }
        let tiles: Option<_> = tiles.into_iter().collect();
        self.tiles = tiles.ok_or_else(|| Error("a tile without a buffer".into()))?;
        Ok(())
    }

    /// What a tile is called after: the tensor it holds a block of.
    fn name_of(&self, m: &Module, id: BufferId, source: Option<ValueId>) -> String {
        if let Some(source) = source {
            return m[source].name.clone();
        }
        let plan = self.plan();
        let mut made = plan.passes.iter().flat_map(|pass| {
            let into = pass.writes.iter().filter(move |write| write.into == id);
            into.filter_map(|write| self.value_of(pass, write.what))
        });
        let named = made.next().map(|v| self.from[v].name.replace('#', "_"));
        named.unwrap_or_else(|| "partial".into())
    }

    /// The buffer in DRAM of an input of the kernel.
    pub fn input(&self, input: usize) -> Result<ValueId> {
        match self.inputs.get(input) {
            Some(Some(buffer)) => Ok(*buffer),
            _ => fail("a kernel lacks an operand"),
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
        if let Some(copy) = buffer.load.as_ref().or(buffer.store.as_ref()) {
            return (self.tile_of(id, copy), copy.on);
        }
        let stores = self.stores();
        let part = stores.iter().find(|store| store.buffer == id);
        let tile = part.map_or(&self.plan().buffers[id].tile, |s| self.tile_of(id, s.copy));
        (tile, Steps::default())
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
        let slots = self.plan().buffers[id].slots;
        if slots == 1 {
            return Ok(self.tiles[id]);
        }
        let mut sizes = sizes(&self.plan().buffers[id].tile);
        sizes.insert(0, 1);
        let mut offsets = vec![Arg::Int(0); sizes.len()];
        offsets[0] = self.slot(m, id, at)?;
        let strides = vec![1; sizes.len()];
        m.subview(self.tiles[id], offsets, &sizes, &strides, &[0])
    }

    /// A part of a tile, which can move with a loop.
    pub fn part(&self, m: &mut Module, tile: ValueId, part: &Window, at: &At) -> Result<ValueId> {
        let mut offsets = vec![];
        for start in part.start.iter() {
            offsets.push(match start.moves {
                None => Arg::Int(start.at),
                Some((position, by)) => {
                    let moved = m.arith(ops::MULI, &at.loops[position], &Arg::Int(by))?;
                    m.arith(ops::ADDI, &moved, &Arg::Int(start.at))?
                }
            });
        }
        m.subview(tile, offsets, &part.count, &part.step, &[])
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
            let into = self.tile(m, id, at)?;
            self.load(m, load, &buffer.tile, into, at)
        })
    }

    /// The loads into parts of tiles that stand ahead of the load at this
    /// place: those of a pass come before the first tile that only it or a
    /// later one reads.
    fn load_parts(
        &self,
        m: &mut Module,
        loads: &[(BufferId, &DmaCopy)],
        place: usize,
        at: &At,
    ) -> Result<()> {
        let plan = self.plan();
        let reads = |pass: usize, buffer| {
            let mut reads = plan.passes[pass].reads.iter();
            reads.any(|read| matches!(read.held, Held::Tile(id, _) if id == buffer))
        };
        for (nth, &pass) in plan.order.iter().enumerate() {
            let before = &plan.order[..nth];
            let waits = |(buffer, _): &(_, _)| !before.iter().any(|&pass| reads(pass, *buffer));
            if loads.iter().position(waits).unwrap_or(loads.len()) != place {
                continue;
            }
            for part in &plan.passes[pass].loads {
                let runs = self.holds(m, &part.copy.on, at)?;
                m.when(&runs, |m| {
                    let into = self.tile(m, part.buffer, at)?;
                    let into = self.part(m, into, &part.part, at)?;
                    self.load(
                        m,
                        &part.copy,
                        self.tile_of(part.buffer, &part.copy),
                        into,
                        at,
                    )
                })?;
            }
        }
        Ok(())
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
        m.load(from, into, starts, how)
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
                let into = self.results[copy.tensor];
                let whole = self.from[self.from[self.kernel].results[copy.tensor]]
                    .typ
                    .shape();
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
                m.store(from, into, starts, order.into_iter().collect())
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
