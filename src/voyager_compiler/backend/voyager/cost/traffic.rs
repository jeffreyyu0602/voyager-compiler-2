//! The copies a plan makes between DRAM and its buffers: on which steps, of
//! how many bytes and in how many cycles. The DRAM traffic and the timeline
//! both come from this list.
use crate::backend::voyager::commands::{self, Dim as Moved, Edge};
use crate::backend::voyager::hardware::{ceil, lcm, Hardware, DMA_LOOPS};
use crate::codegen::plan::*;
use crate::codegen::planning::refusal::Refusal;

/// The load of a buffer's whole tile, or of a part of it that goes with a pass, by one command.
#[derive(Clone)]
pub struct Load {
    pub buffer: BufferId,
    /// The steps that read a tile it has to bring.
    pub on: Steps,
    /// The tile never changes and is loaded once, before the first step.
    pub once: bool,
    /// It runs one step before the step that reads its tile.
    pub ahead: bool,
    /// The tile that the CPU reads its place in DRAM from.
    pub table: Option<BufferId>,
    cycles: i64,
    clipped: Option<Clipped>,
}

/// A padded load, which reads only the elements the tensor has. Each distinct
/// size of a block is priced once.
#[derive(Clone)]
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

/// The store of a tile, or of a part of one, by one command.
#[derive(Clone)]
pub struct Store {
    pub buffer: BufferId,
    pub on: Steps,
    pub cycles: i64,
    pub table: Option<BufferId>,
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
    /// The tables of where blocks of rows start, each with the cycles of its load.
    pub tables: Vec<(BufferId, i64)>,
    pub bytes: i64,
    /// The cycles in which the data of all copies come, one copy behind the other.
    pub cycles: i64,
    /// The cycles until the first data of a copy come.
    pub latency: i64,
    /// Per buffer the loops that turn its slots.
    turns: Vec<Few<Turn>>,
}

/// The bytes and the cycles of all copies of a plan, for any choice of slots of some buffers.
/// Only the loads of these buffers' whole tiles hang on it: with one slot they can have to
/// bring a tile again.
pub struct Copied {
    /// With one slot for each of them.
    single: [i64; 2],
    /// By buffer, how much less it is with two.
    saved: Vec<(BufferId, [i64; 2])>,
}

impl Copied {
    /// Leaves these buffers with one slot.
    pub fn new(
        plan: &mut Plan,
        buffers: impl Iterator<Item = BufferId>,
        hardware: &Hardware,
    ) -> Result<Self, Refusal> {
        let mut saved = vec![];
        for id in buffers {
            plan.buffers[id].slots = 2;
            let double = Traffic::of_tile(plan, id, hardware)?;
            plan.buffers[id].slots = 1;
            let single = Traffic::of_tile(plan, id, hardware)?;
            saved.push((id, [0, 1].map(|what| single[what] - double[what])));
        }
        let single = Traffic::new(plan, hardware)?;
        Ok(Self {
            single: [single.bytes, single.cycles],
            saved,
        })
    }

    /// With the slots that the buffers have now.
    pub fn with(&self, plan: &Plan) -> [i64; 2] {
        let doubled = self.saved.iter();
        let doubled = doubled.filter(|(id, _)| plan.buffers[*id].slots > 1);
        doubled.fold(self.single, |[bytes, cycles], (_, saved)| {
            [bytes - saved[0], cycles - saved[1]]
        })
    }
}

impl Clipped {
    fn new(
        plan: &Plan,
        buffer: &Buffer,
        load: &DmaCopy,
        part: Option<&Window>,
        sizes: &[i64],
        stored: Dtype,
        hardware: &Hardware,
    ) -> Option<Self> {
        let pad = load.moves.pad.as_ref()?;
        let tile = load.landed(buffer);
        let mut dims = vec![];
        // The dims of a tile, and how many tiles have these.
        let mut sizes = vec![(sizes.to_vec(), 1)];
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
                    sizes.iter().map(move |(own, tiles): &(Vec<i64>, i64)| {
                        let mut own = own.clone();
                        own[i] = length;
                        (own, tiles * count)
                    })
                })
                .collect();
            dims.push((*dim, places));
        }
        if dims.is_empty() {
            return None;
        }
        let mut total = (0, 0);
        let costs = sizes
            .iter()
            .map(|(own, tiles)| {
                let bytes = stored.bytes(own.iter().product());
                // A tile of padding alone still costs its copy.
                let block = load.block(buffer, part, own);
                let bits = i64::from(stored.bits);
                let cycles = hardware.block_cycles(bytes, bits, &block);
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
    /// What the steps of the loops from `inner` on see of the others: two starts of a
    /// sweep of these loops that see the same load tiles of the same sizes.
    fn seen(&self, plan: &Plan, at: &Position, inner: usize, seen: &mut Vec<i64>) {
        for (dim, places) in self.clipped.iter().flat_map(|clipped| &clipped.dims) {
            let block = plan.block(dim, at);
            let is_outside = dim.loops.iter().all(|position| position < inner);
            seen.push(if is_outside {
                places[block as usize] as i64
            } else {
                block
            });
        }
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
    fn none(plan: &Plan, hardware: &Hardware) -> Self {
        Self {
            loads: vec![],
            stores: vec![],
            packed: Packed::default(),
            tables: vec![],
            bytes: 0,
            cycles: 0,
            latency: hardware.latency_cycles(),
            turns: Vec::with_capacity(plan.buffers.len()),
        }
    }

    /// The bytes and the cycles of the loads of a buffer's whole tile.
    fn of_tile(plan: &Plan, id: BufferId, hardware: &Hardware) -> Result<[i64; 2], Refusal> {
        let buffer = &plan.buffers[id];
        let mut own = Self::none(plan, hardware);
        if let Some(load) = &buffer.load {
            let on = plan.load_steps(buffer, load)?;
            own.load(plan, id, load, None, on, hardware);
        }
        Ok([own.bytes, own.cycles])
    }

    pub fn new(plan: &Plan, hardware: &Hardware) -> Result<Self, Refusal> {
        let mut traffic = Self::none(plan, hardware);
        for (id, buffer) in plan.buffers.iter().enumerate() {
            let turns = match &buffer.load {
                Some(load) => {
                    let on = plan.load_steps(buffer, load)?;
                    let entry = traffic.load(plan, id, load, None, on, hardware);
                    traffic.push_load(entry);
                    input_turns(plan, load, &on)?
                }
                None => made_turns(plan, buffer)?,
            };
            traffic.turns.push(turns);
            if let Some(store) = &buffer.store {
                traffic.store(plan, id, store, None, hardware)?;
            }
        }
        for pass in plan.order.iter().map(|&id| &plan.passes[id]) {
            for part in &pass.stores {
                traffic.store(plan, part.buffer, &part.copy, Some(&part.part), hardware)?;
            }
        }
        let rank = |load: &Load| plan.load_rank(load.buffer);
        traffic.loads.sort_by_cached_key(rank);
        traffic.stores.sort_by_cached_key(|store| {
            let (tensor, start) = &store.place;
            (plan.made_at(store.buffer), *tensor, start.to_vec())
        });
        traffic.load_parts(plan, hardware);
        for table in &plan.tables {
            let id = table.buffer;
            if traffic.tables.iter().all(|&(known, _)| known != id) {
                let buffer = &plan.buffers[id];
                let bytes = buffer.stored_as.bytes(buffer.elements());
                let cycles = traffic.moves(bytes, 1, hardware);
                traffic.tables.push((id, cycles));
            }
        }
        if let Some(sparse) = &plan.sparse {
            traffic.pack(plan, sparse, hardware)?;
        }
        Ok(traffic)
    }

    /// Counts copies of a block of these sizes; the cycles of one.
    fn copy(&mut self, block: Block, stored: Dtype, times: i64, hardware: &Hardware) -> i64 {
        let (bytes, bits) = (stored.bytes(block.elements()), i64::from(stored.bits));
        let cycles = hardware.block_cycles(bytes, bits, &block);
        self.count(bytes, cycles, times)
    }
    fn moves(&mut self, bytes: i64, times: i64, hardware: &Hardware) -> i64 {
        self.count(bytes, hardware.stream_cycles(bytes, 1), times)
    }
    fn count(&mut self, bytes: i64, cycles: i64, times: i64) -> i64 {
        self.bytes += bytes * times;
        self.cycles += cycles * times;
        cycles
    }

    /// Counts the loads of a tile, or of a part of one, on these steps: how many commands that
    /// takes, and what each does.
    fn load(
        &mut self,
        plan: &Plan,
        id: BufferId,
        load: &DmaCopy,
        part: Option<&Window>,
        on: Steps,
        hardware: &Hardware,
    ) -> (i64, Load) {
        let buffer = &plan.buffers[id];
        let stored = load.other_types.map_or(buffer.stored_as, |types| types.1);
        let (commands, sizes, block) = commands_of(plan, buffer, load, part, stored, hardware);
        let clipped = Clipped::new(plan, buffer, load, part, &sizes, stored, hardware);
        let mut entry = Load {
            buffer: id,
            on,
            once: buffer.tile.iter().all(|dim| plan.blocks(dim) == 1),
            ahead: plan.loads_ahead(buffer) > 0,
            table: plan.table_of(End::Input(load.tensor)),
            cycles: 0,
            clipped,
        };
        match &entry.clipped {
            None => {
                let times = plan.times(&on) * commands;
                let block = block.unwrap_or_else(|| load.block(buffer, part, &sizes));
                entry.cycles = self.copy(block, stored, times, hardware)
            }
            Some(clipped) if load.on.is_empty() => {
                let rounds = plan.times(&on) / clipped.tiles * commands;
                self.bytes += clipped.total.0 * rounds;
                self.cycles += clipped.total.1 * rounds;
            }
            Some(_) => {
                for at in plan.positions().filter(|at| plan.runs(&on, at)) {
                    let (bytes, cycles) = entry.moved(plan, &at);
                    self.bytes += bytes * commands;
                    self.cycles += cycles * commands;
                }
            }
        }
        (commands, entry)
    }

    /// Notes a load for each of its commands.
    fn push_load(&mut self, (commands, load): (i64, Load)) {
        let first = self.loads.len();
        self.loads.push(load);
        for _ in 1..commands {
            // The CPU reads the place in DRAM once.
            let load = Load {
                table: None,
                ..self.loads[first].clone()
            };
            self.loads.push(load);
        }
    }

    fn store(
        &mut self,
        plan: &Plan,
        id: BufferId,
        store: &DmaCopy,
        part: Option<&Window>,
        hardware: &Hardware,
    ) -> Result<(), Refusal> {
        let buffer = &plan.buffers[id];
        let on = plan.store_steps(buffer, store)?;
        let stored = store.other_types.map_or(buffer.stored_as, |types| types.1);
        let (commands, sizes, block) = commands_of(plan, buffer, store, part, stored, hardware);
        let block = block.unwrap_or_else(|| store.block(buffer, part, &sizes));
        let cycles = self.copy(block, stored, plan.times(&on) * commands, hardware);
        let place = store.moves.place;
        let entry = Store {
            buffer: id,
            on,
            cycles,
            table: plan.table_of(End::Result(store.tensor)),
            place: (
                store.tensor,
                place.map_or_else(Dims::default, |place| place.start),
            ),
        };
        for _ in 1..commands {
            self.stores.push(entry.clone());
        }
        self.stores.push(entry);
        Ok(())
    }

    /// Adds the copies into parts of buffers: those for the same step first, as the loads
    /// of whole tiles stand.
    fn load_parts(&mut self, plan: &Plan, hardware: &Hardware) {
        let whole = std::mem::take(&mut self.loads).into_iter();
        let (early, now) = whole.partition(|load| load.once || load.ahead);
        self.load_in_turn(plan, now, false, hardware);
        self.load_in_turn(plan, early, true, hardware);
    }

    /// Copies into parts of buffers go in front of the first load of a tile
    /// that no pass before theirs reads.
    fn load_in_turn(&mut self, plan: &Plan, whole: Vec<Load>, ahead: bool, hardware: &Hardware) {
        let mut whole = whole.into_iter().peekable();
        for (at, &pass) in plan.order.iter().enumerate() {
            let parts = plan.passes[pass].loads.iter();
            let mut parts = parts
                .filter(|part| plan.is_loaded_ahead(part.buffer) == ahead)
                .peekable();
            if parts.peek().is_none() {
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
            for part in parts {
                let (own, on) = (Some(&part.part), part.copy.on);
                let (commands, load) = self.load(plan, part.buffer, &part.copy, own, on, hardware);
                let load = Load {
                    once: false,
                    ahead,
                    ..load
                };
                self.push_load((commands, load));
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
            let bytes = (sparse.fill * room as f64).ceil() as i64;
            self.moves(bytes, copies, hardware)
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
            let bytes = buffer.stored_as.bytes(buffer.elements());
            self.moves(bytes, times, hardware)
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
    /// What a sweep of the loops from `inner` on sees of the others, on its first step:
    /// two that see the same load, store and take turns alike.
    pub fn seen(&self, plan: &Plan, at: &Position, inner: usize) -> Vec<i64> {
        let mut seen = vec![];
        let loads = self.loads.iter().map(|load| &load.on);
        let stores = self.stores.iter().map(|store| &store.on);
        let passes = plan.passes.iter().map(|pass| &pass.on);
        let sparse = plan.sparse.iter().map(|sparse| &sparse.on);
        let on = loads.chain(stores).chain(passes).chain(sparse);
        for condition in on.flat_map(|steps| steps.iter()) {
            let loops = condition.loops;
            if loops.iter().all(|position| position >= inner) {
                continue;
            }
            let inside = loops.iter().filter(|&position| position >= inner);
            let count: i64 = inside.map(|position| plan.loops[position].steps).product();
            let start = plan.index(loops, at);
            seen.push(match condition.test {
                Test::Is(n) | Test::Above(n) | Test::Below(n) => (n - start).clamp(-1, count),
                Test::Starts(every) => start % every,
            });
        }
        for (buffer, turns) in plan.buffers.iter().zip(&self.turns) {
            let is_seen = |turn: &Turn| turn.position < inner;
            if buffer.slots == 1 || !turns.iter().any(is_seen) {
                continue;
            }
            let (mut count, mut turning) = (0, true);
            for turn in turns.iter() {
                count *= ceil(turn.to - turn.from, turn.every);
                if turning && is_seen(turn) {
                    let step = at[turn.position];
                    count += (step.clamp(turn.from, turn.to) - turn.from) / turn.every;
                    turning = (turn.from..turn.to).contains(&step);
                }
            }
            seen.extend([count % buffer.slots, i64::from(turning)]);
        }
        for load in &self.loads {
            load.seen(plan, at, inner, &mut seen);
        }
        seen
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

/// How many commands of the DMA a copy takes (`commands::stepped`), the elements of the tile that
/// each moves by dim, and their block if that is known.
fn commands_of(
    plan: &Plan,
    buffer: &Buffer,
    copy: &DmaCopy,
    part: Option<&Window>,
    stored: Dtype,
    hardware: &Hardware,
) -> (i64, Vec<i64>, Option<Block>) {
    let tile = copy.landed(buffer);
    let mut sizes = sizes_of(tile);
    let edge = |dim: usize| {
        let Some(pad) = &copy.moves.pad else {
            return Edge::Inside;
        };
        let there = copy.moves.order.map_or(dim, |order| order[dim]);
        let first = copy.moves.place.map_or(0, |place| place.start[there]);
        let pitch = copy.moves.pitch.map_or(sizes[dim], |pitch| pitch[dim]);
        let last = first + (plan.blocks(&tile[dim]) - 1) * pitch;
        let own = [pad.before[dim], sizes[dim], pad.bounds[dim]];
        Edge::new(Some([first, last]), own)
    };
    // Most tiles have few dims, and their price has to take no time.
    let is_loop = |&dim: &usize| sizes[dim] != 1 || edge(dim) != Edge::Inside;
    if (0..sizes.len()).filter(is_loop).count() <= DMA_LOOPS {
        return (1, sizes, None);
    }
    let block = copy.block(buffer, part, &sizes);
    let mut dims: Vec<Moved> = (0..sizes.len())
        .map(|dim| Moved {
            size: sizes[dim],
            apart: [0; 2],
            edge: edge(dim),
        })
        .collect();
    let several = dims.iter_mut().filter(|dim| dim.size != 1);
    several
        .zip(block.apart())
        .for_each(|(dim, apart)| dim.apart = apart);
    let stepped = commands::stepped(dims, hardware.swaps(i64::from(stored.bits)));
    let stepped = stepped.unwrap_or_default();
    if stepped.is_empty() {
        return (1, sizes, Some(block));
    }
    let steps = stepped.into_iter();
    let steps = steps.map(|dim| std::mem::replace(&mut sizes[dim], 1));
    (steps.product(), sizes, None)
}

fn sizes_of(tile: &Tile) -> Vec<i64> {
    tile.iter().map(|dim| dim.size).collect()
}

/// The elements of a tile, or of a part of it.
pub fn elements(buffer: &Buffer, part: Option<&Window>) -> i64 {
    part.map_or_else(|| buffer.elements(), |part| part.count.iter().product())
}
