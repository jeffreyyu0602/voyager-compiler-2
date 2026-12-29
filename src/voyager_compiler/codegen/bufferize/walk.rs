//! Whether a tensor may lie where `places` tries it: a walk over the function,
//! as it would run.
//!
//! The walk keeps, for each value in the buffer in question, what has been
//! written over a part of it since it was made. An op that reads such a value,
//! or that writes what it still has to read, shows that the place is wrong.
use super::parts::{buffer_type, given_by, Replaced};
use super::places::{Place, Places};
use super::Kernel;
use crate::codegen::ir::module::{Arg, OpId, Operation, RegionId, Result, Space, Type, ValueId};
use crate::codegen::ir::{ops, views};
use crate::codegen::plan::{Buffer, Dim, DmaCopy, Plan, Tile};
use std::collections::{HashMap, HashSet};

/// What a buffer holds at a place of the function.
#[derive(Clone)]
struct Memory {
    buffer: ValueId,
    /// The ops that read or write there.
    touched: HashSet<OpId>,
    /// The values that have been made in it, each with the ones that have been
    /// written over a part of it since.
    made: HashMap<ValueId, HashSet<ValueId>>,
}

/// The elements of a buffer that a value has.
struct Room {
    buffer: ValueId,
    /// By value and dim: where a part of it starts and ends.
    cuts: Vec<(ValueId, usize, i64, i64)>,
}

impl Room {
    fn overlaps(&self, other: &Self) -> bool {
        let is_apart = |&(of, dim, start, end): &(ValueId, usize, i64, i64)| {
            let mut cuts = other.cuts.iter().filter(|cut| (cut.0, cut.1) == (of, dim));
            cuts.any(|&(_, _, first, last)| end <= first || last <= start)
        };
        self.buffer == other.buffer && !self.cuts.iter().any(is_apart)
    }
}

impl Places<'_> {
    /// Whether a value, and all that lie in it, are views of its memory. What only
    /// another view sees need not be one.
    pub fn views_fit(&self, value: ValueId) -> bool {
        let mut there = self.all_in(value).into_iter();
        let is_skipped = |value| self.is_view(value) && !self.is_read(value);
        there.all(|value| {
            let is_there = |typ: Type| self.is_reached(value, &typ);
            is_skipped(value) || self.typed(value).is_ok_and(is_there)
        })
    }

    /// Whether an op reads a value where it lies, and not only a view of it.
    pub fn is_read(&self, value: ValueId) -> bool {
        self.module[value].users.iter().any(|&user| {
            let seen = self.module[user].results.first();
            !seen.is_some_and(|seen| self.views.contains(seen))
        })
    }

    /// The type of the buffer a value lies in, or of the part of one.
    fn typed(&self, value: ValueId) -> Result<Type> {
        let Some(place) = self.places.get(&value) else {
            return Ok(buffer_type(&self.module[value].typ, Space::Dram));
        };
        if place.blocks.is_some() {
            return Ok(buffer_type(&self.module[value].typ, Space::Dram));
        }
        let whole = self.typed(place.of)?;
        let part = match &place.part {
            Some((dim, _)) => views::part(&whole, *dim, place.shape[*dim]),
            None => whole,
        };
        let part = views::reshaped(&part, &place.shape)?;
        match self.is_regrouped(value) {
            true => Ok(part),
            false => views::reshaped(&part, self.shape(value)),
        }
    }

    /// Walks the function as it would run with these places. Whether each op
    /// finds in this buffer what it reads there, and the model's state ends as it
    /// should.
    pub fn reads_right(&self, buffer: ValueId) -> bool {
        let there = self.all_in(buffer);
        let touching = there.iter().filter_map(|value| self.touching.get(value));
        let mut memory = Memory {
            buffer,
            touched: touching.flatten().copied().collect(),
            made: HashMap::new(),
        };
        let mut state = there;
        state.retain(|value| self.state.contains(value));
        for &value in &state {
            self.make(value, HashSet::new(), &mut memory);
        }
        self.walk(self.function, &mut memory)
            && state.iter().all(|&value| self.is_whole(value, &memory))
    }

    fn walk(&self, region: RegionId, memory: &mut Memory) -> bool {
        let mut ops = self.module[region].operations.iter();
        ops.all(|&op| {
            if !memory.touched.contains(&op) {
                return true;
            }
            let operation = &self.module[op];
            match operation.target {
                ops::GET_ATTR => true,
                ops::IF => self.walk_branches(operation, memory),
                ops::COPY_ => self.walk_copy(operation, memory),
                _ if operation.is_update() && self.places.contains_key(&operation.results[0]) => {
                    self.walk_update(op, memory)
                }
                _ => self.walk_op(op, memory),
            }
        })
    }

    fn walk_op(&self, op: OpId, memory: &mut Memory) -> bool {
        let operation = &self.module[op];
        if operation.results.iter().any(|v| self.views.contains(v)) {
            // Who reads the view reads the memory.
            return true;
        }
        let is_empty = [ops::EMPTY, ops::EMPTY_LIKE].contains(&operation.target);
        let reads = &self.reads[&op];
        if !is_empty && !reads.iter().all(|&v| self.is_whole(v, memory)) {
            return false;
        }
        for &result in &operation.results {
            if !is_empty {
                let room = self.room(result);
                // A cat leaves the pieces that lie in it already, and so do rows their blocks.
                let is_kept_by = [ops::CAT, ops::SCATTER_BLOCKS].contains(&operation.target);
                let keeps = |v: ValueId| {
                    let around = |v: &ValueId| self.places.get(v).map(|place| place.of);
                    let mut around = std::iter::successors(around(&v), around);
                    is_kept_by && around.any(|of| of == result)
                };
                let is_lost = |v: ValueId| !keeps(self.held_by(v)) && !self.lines_up(op, v, result);
                let mut reads = reads.iter();
                if reads.any(|&v| room.overlaps(&self.room(v)) && is_lost(v)) {
                    return false;
                }
                // A kernel stores its results in the order of its passes, step by step.
                let mut others = operation.results.iter().filter(|&&v| v != result);
                if others.any(|&v| room.overlaps(&self.room(v))) {
                    return false;
                }
                self.write_over(result, &room, keeps, memory);
            }
            self.make(result, HashSet::new(), memory);
        }
        true
    }

    /// An update in place. What it leaves of the tensor is as whole as it was.
    fn walk_update(&self, op: OpId, memory: &mut Memory) -> bool {
        let (result, reads) = (self.module[op].results[0], &self.reads[&op]);
        let (of, behind) = (self.held_by(reads[0]), &reads[1..]);
        if !behind.iter().all(|&v| self.is_whole(v, memory)) {
            return false;
        }
        let Some(mut over) = memory.made.get(&of).cloned() else {
            // It is in another buffer.
            return true;
        };
        match self.replaced.get(&op) {
            Some(part) if self.lies_there(part) => {
                // Also what it is made up of.
                for value in self.all_in(self.held_by(part.by)) {
                    over.remove(&value);
                }
            }
            part => {
                let room = part.map_or(self.room(result), |part| self.room_at(&part.place()));
                if behind.iter().any(|&v| room.overlaps(&self.room(v))) {
                    return false;
                }
                self.write_over(result, &room, |_| false, memory);
            }
        }
        self.make(result, over, memory);
        true
    }

    /// `copy_`: the model's state gets a new value.
    fn walk_copy(&self, operation: &Operation, memory: &mut Memory) -> bool {
        let [into, value] = operation.all_input_values()[..] else {
            return true;
        };
        if !self.is_whole(value, memory) {
            return false;
        }
        let (state, room) = (self.held_by(into), self.room(into));
        if !self.lies_at(value, into) {
            if room.overlaps(&self.room(value)) {
                return false;
            }
            self.write_over(into, &room, |v| v == state, memory);
        }
        if let Some(over) = memory.made.get_mut(&state) {
            over.retain(|&other| !self.room(other).overlaps(&room));
        }
        true
    }

    /// Each branch gives its values into the buffers of the results.
    fn walk_branches(&self, operation: &Operation, memory: &mut Memory) -> bool {
        let before = memory.clone();
        for &side in &operation.regions {
            let mut own = before.clone();
            if !self.walk(side, &mut own) {
                return false;
            }
            for (nth, &result) in operation.results.iter().enumerate() {
                let Ok(Some(given)) = given_by(self.module, side, nth) else {
                    continue;
                };
                if !self.is_whole(given, &own) {
                    return false;
                }
                if !self.lies_at(given, result) {
                    let room = self.room(result);
                    if room.overlaps(&self.room(given)) {
                        return false;
                    }
                    self.write_over(result, &room, |_| false, &mut own);
                }
            }
            for (value, over) in own.made {
                memory.made.entry(value).or_default().extend(over);
            }
        }
        for &result in &operation.results {
            self.write_over(result, &self.room(result), |_| false, memory);
            self.make(result, HashSet::new(), memory);
        }
        true
    }

    /// Notes that an op has made a value, and what lies over parts of it.
    fn make(&self, value: ValueId, over: HashSet<ValueId>, memory: &mut Memory) {
        if self.buffer_of(value) == memory.buffer {
            memory.made.insert(value, over);
        }
    }

    /// Notes that `value` is written into a room: what lies there too, but for
    /// the `kept`, is no longer whole.
    fn write_over(
        &self,
        value: ValueId,
        room: &Room,
        kept: impl Fn(ValueId) -> bool,
        memory: &mut Memory,
    ) {
        if room.buffer != memory.buffer {
            return;
        }
        for (&other, over) in memory.made.iter_mut() {
            if other != value && !kept(other) && room.overlaps(&self.room(other)) {
                over.insert(value);
            }
        }
    }

    /// Whether memory has the elements of a value.
    fn is_whole(&self, value: ValueId, memory: &Memory) -> bool {
        let Some(over) = memory.made.get(&self.held_by(value)) else {
            // It is in another buffer.
            return true;
        };
        let room = self.room(value);
        !over.iter().any(|&other| room.overlaps(&self.room(other)))
    }

    /// Whether what replaces a part of a tensor lies there already.
    pub fn lies_there(&self, part: &Replaced) -> bool {
        let place = self.places.get(&self.held_by(part.by));
        place.is_some_and(|place| *place == part.place())
    }

    fn room(&self, value: ValueId) -> Room {
        match self.places.get(&value) {
            Some(place) => self.room_at(place),
            None => Room {
                buffer: value,
                cuts: vec![],
            },
        }
    }
    fn room_at(&self, place: &Place) -> Room {
        let mut room = self.room(place.of);
        if let Some((dim, Arg::Int(start))) = place.part {
            // All versions of a tensor that is updated in place are one.
            let mut of = place.of;
            while let Some(around) = self.places.get(&of) {
                if around.part.is_some() || around.shape != self.shape(of) {
                    break;
                }
                of = around.of;
            }
            room.cuts.push((of, dim, start, start + place.shape[dim]));
        }
        room
    }

    /// The value in whose buffer it lies.
    pub fn buffer_of(&self, mut value: ValueId) -> ValueId {
        while let Some(place) = self.places.get(&value) {
            value = place.of;
        }
        value
    }
    /// The value whose elements `value` shows: itself unless it is a view.
    pub fn held_by(&self, mut value: ValueId) -> ValueId {
        while self.views.contains(&value) {
            value = self.places[&value].of;
        }
        value
    }
    /// Whether both have the same memory, part by part.
    pub fn lies_at(&self, value: ValueId, other: ValueId) -> bool {
        let around = |mut value: ValueId| {
            while let Some(place) = self.places.get(&value).filter(|p| p.part.is_none()) {
                value = place.of;
            }
            value
        };
        around(value) == around(other)
    }

    /// Whether a kernel that reads the memory it writes has loaded each block
    /// before it stores one there.
    fn lines_up(&self, op: OpId, read: ValueId, written: ValueId) -> bool {
        let Some(Kernel::Nest(planned)) = self.kernels.get(&op) else {
            return false;
        };
        let plan = &planned.plan;
        let result = self.module[op].results.iter().position(|&v| v == written);
        let stores = plan.buffers.iter().filter_map(|buffer| {
            let store = buffer.store.as_ref()?;
            (Some(store.tensor) == result).then_some((store.tile(buffer), store.moves))
        });
        let stores: Vec<_> = stores.collect();
        let parts = plan
            .passes
            .iter()
            .any(|pass| !pass.loads.is_empty() || !pass.stores.is_empty());
        let loads = plan.buffers.iter().filter_map(|buffer| {
            let load = buffer.load.as_ref()?;
            (planned.inputs[load.tensor] == read).then_some((load.tile(buffer), load.moves))
        });
        let loads: Vec<_> = loads.collect();
        // What no load reads is read where it lies, on every step.
        !parts
            && !loads.is_empty()
            && loads.iter().all(|&(tile, moves)| {
                let stays = (0..plan.loops.len()).all(|at| plan.advance(tile, at).is_none());
                let same = stores
                    .iter()
                    .all(|&(stored, how)| same_blocks(plan, stored, tile) && how == moves);
                stays || same && moves == Default::default()
            })
    }
}

/// Whether two tiles hold the same block on every step.
fn same_blocks(plan: &Plan, one: &Tile, other: &Tile) -> bool {
    let moves = |dim: &Dim| {
        let mut loops = dim.loops.iter();
        !dim.stretched && loops.any(|at| plan.stays(dim, at) < plan.loops[at].steps)
    };
    let alike = |(a, b): (&Dim, &Dim)| a == b || a.size == b.size && !moves(a) && !moves(b);
    one.len() == other.len() && one.iter().zip(other.iter()).all(alike)
}

/// The loads of a plan, of whole tiles and of parts, each with its buffer.
pub fn loads_of(plan: &Plan) -> impl Iterator<Item = (&Buffer, &DmaCopy)> {
    let whole = plan.buffers.iter();
    let whole = whole.filter_map(|buffer| Some((buffer, buffer.load.as_ref()?)));
    let parts = plan.passes.iter().flat_map(|pass| &pass.loads);
    whole.chain(parts.map(|load| (&plan.buffers[load.buffer], &load.copy)))
}

/// The stores of a plan, of whole tiles and of parts, each with its buffer.
pub fn stores_of(plan: &Plan) -> impl Iterator<Item = (&Buffer, &DmaCopy)> {
    let whole = plan.buffers.iter();
    let whole = whole.filter_map(|buffer| Some((buffer, buffer.store.as_ref()?)));
    let parts = plan.passes.iter().flat_map(|pass| &pass.stores);
    whole.chain(parts.map(|store| (&plan.buffers[store.buffer], &store.copy)))
}
