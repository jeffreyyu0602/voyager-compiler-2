//! The copies a plan makes between DRAM and its buffers: on which steps, of
//! how many bytes and in how many cycles. The DRAM traffic and the timeline
//! both come from this list.
use crate::hardware::{ceil, lcm, Hardware};
use crate::plan::*;
use crate::program::Dtype;
use crate::refusal::Refusal;

/// The loads of a buffer that happen together: that of its whole tile, or
/// those of its parts that go with one pass.
pub struct Load {
    pub buffer: BufferId,
    /// The steps that read a tile it has to bring.
    pub on: Steps,
    /// The tile never changes and is loaded once, before the first step.
    pub once: bool,
    /// It runs one step before the step that reads its tile.
    pub ahead: bool,
    cycles: i64,
    clipped: Option<Clipped>,
}

/// A padded load, which reads only the elements the tensor has. Each distinct
/// size of a block is priced once.
struct Clipped {
    /// The dims with short blocks. Added up over these dims, the numbers of a
    /// tile's blocks are its place in `costs`.
    dims: Vec<(Dim, Vec<usize>)>,
    /// Bytes and cycles.
    costs: Vec<(i64, i64)>,
    /// The two together over one tile of each.
    total: (i64, i64),
    tiles: i64,
}

pub struct Store {
    pub buffer: BufferId,
    pub on: Steps,
    pub cycles: i64,
    /// Which result, and where the piece starts in it.
    place: (usize, Dims),
}

/// The copies of a sparse matrix's arrays, in cycles each.
#[derive(Default)]
pub struct Packed {
    pub table: i64,
    pub data: i64,
    pub indices: i64,
    pub pointers: i64,
}

/// A loop that turns the slots of a buffer: after `every` steps, and only on
/// the steps `from..to`.
#[derive(Clone, Copy, Debug, Default)]
struct Turn {
    position: usize,
    every: i64,
    from: i64,
    to: i64,
}

pub struct Traffic {
    /// In the order the nest issues them.
    pub loads: Vec<Load>,
    pub stores: Vec<Store>,
    pub packed: Packed,
    pub bytes: i64,
    /// The cycles of all copies together.
    pub cycles: i64,
    /// Per buffer the loops that turn its slots.
    turns: Vec<Few<Turn>>,
}

impl Clipped {
    fn new(plan: &Plan, buffer: &Buffer, load: &DmaCopy, hardware: &Hardware) -> Option<Self> {
        let pad = load.moves.pad.as_ref()?;
        let tile = load.landed(buffer);
        let mut dims = vec![];
        // Elements of a tile, and how many tiles have so many.
        let mut sizes = vec![(buffer.elements(), 1)];
        for (i, (dim, (&before, &bound))) in tile
            .iter()
            .zip(pad.before.iter().zip(pad.bounds.iter()))
            .enumerate()
        {
            let pitch = load.moves.pitch.map_or(dim.size, |pitch| pitch[i]);
            let blocks = plan.blocks(dim);
            if before == 0 && (blocks - 1) * pitch + dim.size <= bound {
                continue;
            }
            let mut lengths: Vec<(i64, i64)> = vec![];
            let mut places = vec![];
            for block in 0..blocks {
                let start = block * pitch - before;
                let length = ((start + dim.size).min(bound) - start.max(0)).max(0);
                let known = lengths.iter().position(|&(l, _)| l == length);
                let place = known.unwrap_or_else(|| {
                    lengths.push((length, 0));
                    lengths.len() - 1
                });
                lengths[place].1 += 1;
                places.push(place * sizes.len());
            }
            sizes = lengths
                .iter()
                .flat_map(|&(length, count)| {
                    let size =
                        move |&(n, tiles): &(i64, i64)| (n / dim.size * length, tiles * count);
                    sizes.iter().map(size)
                })
                .collect();
            dims.push((*dim, places));
        }
        if dims.is_empty() {
            return None;
        }
        let bits = i64::from(buffer.stored_as.bits);
        let mut total = (0, 0);
        let costs = sizes
            .iter()
            .map(|&(elements, tiles)| {
                let bytes = ceil(elements * bits, 8);
                // A tile of padding alone still costs its copy.
                let cycles = hardware.transfer(bytes);
                total.0 += bytes * tiles;
                total.1 += cycles * tiles;
                (bytes, cycles)
            })
            .collect();
        Some(Self {
            costs,
            total,
            tiles: sizes.iter().map(|&(_, tiles)| tiles).sum(),
            dims,
        })
    }
}

impl Load {
    /// The bytes of a tile that is not always the same size, which tell its
    /// loads apart, and the cycles.
    pub fn moved(&self, plan: &Plan, position: &Position) -> (i64, i64) {
        let Some(clipped) = &self.clipped else {
            return (0, self.cycles);
        };
        let places = clipped.dims.iter();
        let place: usize = places
            .map(|(dim, places)| places[plan.block(dim, position) as usize])
            .sum();
        clipped.costs[place]
    }
    /// The loops along which its tiles differ in size.
    pub fn uneven(&self) -> impl Iterator<Item = usize> + '_ {
        let dims = self.clipped.iter().flat_map(|clipped| &clipped.dims);
        dims.flat_map(|(dim, _)| dim.loops.iter())
    }
}

/// The loops whose steps turn an input's slots: those on which it goes to
/// another tile, whether it has to load it or not. `load_steps` names every
/// loop that differs from this.
fn input_turns(plan: &Plan, load: &DmaCopy, on: &Steps) -> Result<Few<Turn>, Refusal> {
    let mut turns = Few::default();
    for (position, l) in plan.loops.iter().enumerate().filter(|(_, l)| l.steps > 1) {
        let alone = Loops::one(position);
        let condition = on[load.on.len()..].iter().find(|c| c.loops == alone);
        let every = match condition.map(|c| c.test) {
            None => 1,
            Some(Test::Starts(every)) => every,
            Some(_) => continue,
        };
        turns.push(Turn {
            position,
            every,
            from: 0,
            to: l.steps,
        })?;
    }
    Ok(turns)
}

/// The slots of a tile the kernel makes turn whenever it is finished, also
/// when an outer loop comes back to it. One that is stored on some steps only
/// turns only there. One that copies fill for several steps turns with its
/// block, even if that stays for all steps of its loop.
fn made_turns(plan: &Plan, buffer: &Buffer) -> Result<Few<Turn>, Refusal> {
    let mut held = buffer.tile.iter().filter(|dim| dim.hold > 1);
    let block = held.next().filter(|_| buffer.store.is_none());
    let block = block.and_then(|dim| Some((dim.loops.iter().next()?, dim.hold)));
    let moves = |&position: &usize| plan.advance(&buffer.tile, position).is_some();
    let end = match block {
        Some((position, _)) => Some(position),
        None => (0..plan.loops.len()).rev().find(moves),
    };
    let loops = plan.loops[..end.map_or(0, |innermost| innermost + 1)].iter();
    Few::collect(loops.enumerate().map(|(position, l)| {
        let mut turn = Turn {
            position,
            every: match block {
                Some((held, steps)) if held == position => steps,
                _ => 1,
            },
            from: 0,
            to: l.steps,
        };
        let on = buffer.store.iter().flat_map(|store| store.on.iter());
        for condition in on.filter(|c| c.loops == Loops::one(position)) {
            match condition.test {
                Test::Is(step) => (turn.from, turn.to) = (step, step + 1),
                Test::Above(step) => turn.from = turn.from.max(step + 1),
                Test::Below(step) => turn.to = turn.to.min(step),
                Test::Starts(_) => {}
            }
        }
        turn
    }))
}

impl Traffic {
    pub fn new(plan: &Plan, hardware: &Hardware) -> Result<Self, Refusal> {
        let mut traffic = Self {
            loads: vec![],
            stores: vec![],
            packed: Packed::default(),
            bytes: 0,
            cycles: 0,
            turns: Vec::with_capacity(plan.buffers.len()),
        };
        let mut inputs = vec![];
        for (id, buffer) in plan.buffers.iter().enumerate() {
            let turns = match &buffer.load {
                Some(load) => {
                    let on = plan.load_steps(buffer, load)?;
                    traffic.load(plan, id, load, on, hardware);
                    inputs.push(load.tensor);
                    input_turns(plan, load, &on)?
                }
                None => made_turns(plan, buffer)?,
            };
            traffic.turns.push(turns);
            if let Some(store) = &buffer.store {
                traffic.store(plan, id, None, store, hardware)?;
            }
        }
        for pass in plan.order.iter().map(|&id| &plan.passes[id]) {
            for PartCopy { buffer, part, copy } in &pass.stores {
                traffic.store(plan, *buffer, Some(part), copy, hardware)?;
            }
        }
        let mut order: Vec<_> = (0..inputs.len()).collect();
        order.sort_by_key(|&i| inputs[i]);
        let mut loads: Vec<_> = traffic.loads.drain(..).map(Some).collect();
        traffic
            .loads
            .extend(order.into_iter().filter_map(|i| loads[i].take()));
        traffic.stores.sort_by(|a, b| {
            let key = |store: &Store| (store.place.0, store.place.1.to_vec());
            key(a).cmp(&key(b))
        });
        traffic.load_parts(plan, hardware);
        if let Some(sparse) = &plan.sparse {
            traffic.pack(plan, sparse, hardware)?;
        }
        Ok(traffic)
    }

    /// Counts copies of so many elements of a dtype; the cycles of one.
    fn copy(&mut self, stored: Dtype, elements: i64, times: i64, hardware: &Hardware) -> i64 {
        let bytes = ceil(elements * i64::from(stored.bits), 8);
        self.moves(bytes, times, hardware)
    }
    fn moves(&mut self, bytes: i64, times: i64, hardware: &Hardware) -> i64 {
        let cycles = hardware.transfer(bytes);
        self.bytes += bytes * times;
        self.cycles += cycles * times;
        cycles
    }

    fn load(&mut self, plan: &Plan, id: BufferId, load: &DmaCopy, on: Steps, hardware: &Hardware) {
        let buffer = &plan.buffers[id];
        let clipped = Clipped::new(plan, buffer, load, hardware);
        let mut entry = Load {
            buffer: id,
            on,
            once: buffer.tile.iter().all(|dim| plan.blocks(dim) == 1),
            ahead: plan.loads_ahead(buffer) > 0,
            cycles: 0,
            clipped,
        };
        match &entry.clipped {
            None => {
                entry.cycles = self.copy(
                    buffer.stored_as,
                    buffer.elements(),
                    plan.times(&on),
                    hardware,
                )
            }
            Some(clipped) if load.on.is_empty() => {
                let rounds = plan.times(&on) / clipped.tiles;
                self.bytes += clipped.total.0 * rounds;
                self.cycles += clipped.total.1 * rounds;
            }
            Some(_) => {
                for at in plan.positions().filter(|at| plan.runs(&on, at)) {
                    let (bytes, cycles) = entry.moved(plan, &at);
                    self.bytes += bytes;
                    self.cycles += cycles;
                }
            }
        }
        self.loads.push(entry);
    }

    fn store(
        &mut self,
        plan: &Plan,
        id: BufferId,
        part: Option<&Window>,
        store: &DmaCopy,
        hardware: &Hardware,
    ) -> Result<(), Refusal> {
        let buffer = &plan.buffers[id];
        let on = plan.store_steps(buffer, store)?;
        let elements = elements(buffer, part);
        let stored = store.other_types.map_or(buffer.stored_as, |types| types.1);
        let cycles = self.copy(stored, elements, plan.times(&on), hardware);
        let place = store.moves.place;
        self.stores.push(Store {
            buffer: id,
            on,
            cycles,
            place: (
                store.tensor,
                place.map_or_else(Dims::default, |place| place.start),
            ),
        });
        Ok(())
    }

    /// Copies into parts of buffers go in front of the first load of a tile
    /// that no pass before theirs reads. Those of one buffer on the same steps
    /// run back to back.
    fn load_parts(&mut self, plan: &Plan, hardware: &Hardware) {
        let mut whole = std::mem::take(&mut self.loads).into_iter().peekable();
        for (at, &pass) in plan.order.iter().enumerate() {
            let parts = &plan.passes[pass].loads;
            if parts.is_empty() {
                continue;
            }
            let before = plan.order[..at].iter();
            let reads = before.flat_map(|&other| &plan.passes[other].reads);
            let read_before = |id| {
                let reads_it = |read: &Read| matches!(read.held, Held::Tile(tile, _) if tile == id);
                reads.clone().any(reads_it)
            };
            while let Some(load) = whole.next_if(|load| read_before(load.buffer)) {
                self.loads.push(load);
            }
            for (i, first) in parts.iter().enumerate() {
                let together = |other: &PartCopy| {
                    other.buffer == first.buffer && other.copy.on == first.copy.on
                };
                if parts[..i].iter().any(together) {
                    continue;
                }
                let times = plan.times(&first.copy.on);
                let buffer = &plan.buffers[first.buffer];
                let mut cycles = 0;
                for part in parts[i..].iter().filter(|&part| together(part)) {
                    let types = part.copy.other_types;
                    let stored = types.map_or(buffer.stored_as, |types| types.1);
                    cycles += self.copy(stored, part_elements(buffer, part), times, hardware);
                }
                self.loads.push(Load {
                    buffer: first.buffer,
                    on: first.copy.on,
                    once: false,
                    ahead: false,
                    cycles,
                    clipped: None,
                });
            }
        }
        self.loads.extend(whole);
    }

    /// The arrays of a sparse matrix: its entries, as many as the blocks are
    /// expected to hold, the table once, and in the kernel that makes it the
    /// pointers.
    fn pack(&mut self, plan: &Plan, sparse: &Sparse, hardware: &Hardware) -> Result<(), Refusal> {
        let copies = plan.times(&sparse.on) * sparse.blocks_per_tile;
        let mut entries = |id: BufferId| {
            let bits = i64::from(plan.buffers[id].stored_as.bits);
            let room = ceil(sparse.entries_per_block * bits, 8);
            self.moves((sparse.fill * room as f64).ceil() as i64, copies, hardware)
        };
        let (data, indices) = (entries(sparse.data), entries(sparse.indices));
        if sparse.counts.is_none() {
            // Every gather goes to the next slots.
            let gathers = (0..plan.loops.len()).filter(|&at| {
                let mut on = sparse.on.iter();
                !on.any(|condition| condition.loops.contains(at))
            });
            let turns = gathers.map(|position| Turn {
                position,
                every: 1,
                from: 0,
                to: plan.loops[position].steps,
            });
            let turns = Few::collect(turns)?;
            for id in [sparse.data, sparse.indices] {
                self.turns[id] = turns;
            }
        }
        let mut whole = |id: BufferId, times| {
            let buffer = &plan.buffers[id];
            self.copy(buffer.stored_as, buffer.elements(), times, hardware)
        };
        self.packed = Packed {
            data,
            indices,
            table: whole(sparse.table, 1),
            pointers: match sparse.counts {
                Some(_) => whole(sparse.pointers, plan.steps()),
                None => 0,
            },
        };
        Ok(())
    }

    /// The slot that holds a buffer's tile on a step.
    pub fn slot(&self, plan: &Plan, buffer: BufferId, position: &Position) -> usize {
        let slots = plan.buffers[buffer].slots;
        if slots == 1 {
            return 0;
        }
        let mut count = 0;
        let mut turning = true;
        for turn in self.turns[buffer].iter() {
            count *= ceil(turn.to - turn.from, turn.every);
            if turning {
                let step = position[turn.position];
                count += (step.clamp(turn.from, turn.to) - turn.from) / turn.every;
                turning = (turn.from..turn.to).contains(&step);
            }
        }
        (count % slots) as usize
    }
    /// After how many steps of this loop every buffer turned a whole number of
    /// times.
    pub fn turns_together(&self, position: usize) -> i64 {
        let turns = self.turns.iter().flat_map(|turns| turns.iter());
        turns
            .filter(|turn| turn.position == position)
            .fold(1, |all, turn| lcm(all, turn.every))
    }
}

/// The elements of a tile, or of a part of it.
pub fn elements(buffer: &Buffer, part: Option<&Window>) -> i64 {
    part.map_or_else(|| buffer.elements(), |part| part.count.iter().product())
}

/// The elements a copy into a part of a tile brings: those the tensor has.
fn part_elements(buffer: &Buffer, load: &PartCopy) -> i64 {
    let Some(pad) = &load.copy.moves.pad else {
        return elements(buffer, Some(&load.part));
    };
    let sizes = load.copy.landed(buffer).iter().zip(pad.bounds.iter());
    sizes.map(|(dim, &bound)| dim.size.min(bound)).product()
}
