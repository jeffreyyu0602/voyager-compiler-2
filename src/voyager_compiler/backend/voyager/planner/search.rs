//! Which tile and which slots: every one is priced, the best wins
//! (`planner/README.md`, section 7).
use super::bound::Bound;
use super::matrix::Kernel;
use super::passes::{self, Room};
use crate::backend::voyager::cost::{
    matrix_op_place, read_of, Copied, Layout, Phase, Solved, Timed, Traffic,
};
use crate::backend::voyager::hardware::{Hardware, INTRA_OP_COUNTER};
use crate::codegen::axes::Tiled;
use crate::codegen::ir::module::Module;
use crate::codegen::plan::{
    BufferId, Held, Loops, Mapping, PartCopy, Pass, Plan, Position, Steps, Test,
};
use crate::codegen::planning::refusal::{Refusal, RefusalKind};
use crate::codegen::planning::tiles::{self, Best, Candidate, Candidates, Order};
use indexmap::IndexMap;
use std::cmp::{Ordering, Reverse};
use std::collections::BTreeMap;

/// The best plan so far, and why tiles have none.
pub struct Search<'a> {
    kernel: &'a Kernel<'a>,
    hardware: &'a Hardware,
    pub best: Best,
    /// Whether a buffer of the last tile had no room for a second slot.
    is_cramped: bool,
    /// The place of the tile that is priced.
    place: usize,
    bound: Bound,
    pub refused: BTreeMap<Refusal, usize>,
    /// The axes of the batch that share a weight.
    repeated: Vec<usize>,
    solved: Solved,
}

/// The tile that is tried, filled with passes for one kind of room.
#[derive(Default)]
struct Filled {
    plan: Plan,
    /// What `passes::fill` gives; None if it was not asked for yet.
    result: Option<Result<Option<Room>, Refusal>>,
}

/// By `Room`.
type FilledTile = [Filled; 3];

impl<'a> Search<'a> {
    pub fn new(
        kernel: &'a Kernel<'a>,
        hardware: &'a Hardware,
        bytes_a_cycle: f64,
    ) -> Result<Self, Refusal> {
        Ok(Self {
            kernel,
            hardware,
            best: Best::new(bytes_a_cycle),
            is_cramped: false,
            place: 0,
            bound: Bound::new(kernel)?,
            refused: BTreeMap::new(),
            repeated: kernel.repeated(),
            solved: Solved::default(),
        })
    }

    /// Prices every tile, or the given one alone.
    pub fn run(&mut self, given: Option<&[i64]>) {
        let mut candidates = vec![];
        match tiles::tiles(self.kernel, given) {
            Ok(tiles) => tiles
                .into_iter()
                .for_each(|tile| self.add_candidates(tile, &mut candidates)),
            Err(refusal) => return self.refuse(refusal),
        }
        let mut candidates = Candidates::new(candidates, &self.best);
        let mut filled = FilledTile::default();
        while let Some(candidate) = candidates.next(&self.best) {
            let Candidate {
                least, tile, order, ..
            } = &candidate;
            // The order stays that of the first bound, so that the same plan wins.
            if self
                .best
                .beats(&self.bound.sent(self.kernel, least, tile, order))
            {
                continue;
            }
            self.place = candidate.place;
            if let Err(refusal) = self.try_tile(&candidate, &mut filled) {
                self.refuse(refusal);
            }
        }
    }

    fn refuse(&mut self, refusal: Refusal) {
        *self.refused.entry(refusal).or_default() += 1;
    }

    /// Adds every order of the loops of a tile, if the matrix unit takes it.
    fn add_candidates(&mut self, tile: Vec<i64>, candidates: &mut Vec<Candidate>) {
        let kernel = self.kernel;
        if let (Some(matrix), Some(matrix_op)) = (&kernel.matrix, &kernel.matrix_op) {
            if let Err(refusal) = matrix.check(matrix_op, &kernel.sizes(&tile), self.hardware) {
                return self.refuse(refusal);
            }
        }
        for order in self.orders(&tile) {
            let least = self.bound.least(kernel, self.hardware, &tile, &order);
            candidates.push(Candidate {
                least,
                place: candidates.len(),
                tile: tile.clone(),
                order,
            });
        }
    }

    /// Every order of the loops of a tile. Elements of the batch that share a weight also
    /// step around the reduction alone: what they share is loaded once.
    fn orders(&self, tile: &[i64]) -> Vec<Vec<usize>> {
        let is_repeated = |axis: &usize| self.repeated.contains(axis);
        let mut orders = vec![];
        for order in tiles::orders(self.kernel, tile) {
            orders.push(order.all());
            let Order {
                batch,
                between,
                reduction,
            } = &order;
            let shared = batch.iter().filter(|axis| !is_repeated(axis)).count();
            let (own, repeated) = batch.split_at(shared);
            let is_inner = repeated.iter().all(is_repeated);
            if is_inner && !repeated.is_empty() && !between.is_empty() {
                orders.push([own, between, repeated, reduction].concat());
            }
        }
        orders
    }

    /// Prices a tile: of a matrix kernel with two in flight, of a vector kernel with one and
    /// with two. One that has no room, or none for a second slot of every buffer, may have it
    /// in the form that needs the least.
    fn try_tile(&mut self, candidate: &Candidate, tile: &mut FilledTile) -> Result<(), Refusal> {
        let tiled = Tiled::new(&self.kernel.axes, &candidate.tile, &candidate.order);
        tile.iter_mut().for_each(|filled| filled.result = None);
        let result = self.try_form(&tiled, self.kernel.matrix.is_some(), tile);
        let is_whole = tile[Room::Plenty as usize].plan.steps() == 1;
        if self.kernel.matrix.is_some() || is_whole {
            return result;
        }
        self.try_form(&tiled, true, tile).or(result)
    }

    /// Prices a tile in one form.
    ///
    /// * `has_two_in_flight`: the CPU sends a step while the units still work on the one before,
    ///   whose store comes a step later. So the matrix ops of two steps overlap, and a vector
    ///   kernel does not wait for its last pass at each step. Else the load of the next step
    ///   is ahead.
    fn try_form(
        &mut self,
        tiled: &Tiled,
        has_two_in_flight: bool,
        tile: &mut FilledTile,
    ) -> Result<(), Refusal> {
        self.is_cramped = false;
        let (plan, mut tighter) = self.filled(tiled, has_two_in_flight, Room::Plenty, tile)?;
        let mut tiles = plan.buffers.len();
        let mut result = self.price_passes(plan);
        let has_no_room = matches!(&result, Err(refusal) if refusal.kind == RefusalKind::Room);
        if !self.is_cramped && !has_no_room {
            return result;
        }
        for room in [Room::Little, Room::Least] {
            // It has the same passes as with more room.
            if tighter.is_none_or(|first| room < first) {
                continue;
            }
            tighter = Some(Room::Least);
            let filled = self.filled(tiled, has_two_in_flight, room, tile);
            let Some((plan, next)) = filled.ok() else {
                continue;
            };
            tighter = next;
            if plan.buffers.len() >= tiles {
                continue;
            }
            tiles = plan.buffers.len();
            self.is_cramped = false;
            let priced = self.price_passes(plan);
            let has_room = priced.is_ok() && !self.is_cramped;
            result = priced.or(result);
            if has_room {
                break;
            }
        }
        result
    }

    /// The passes of the tile for one kind of room, and what `passes::fill` says of others. How
    /// many tiles are in flight changes nothing of them, so they are made once.
    fn filled<'p>(
        &self,
        tiled: &Tiled,
        has_two_in_flight: bool,
        room: Room,
        tile: &'p mut FilledTile,
    ) -> Result<(&'p mut Plan, Option<Room>), Refusal> {
        let Filled { plan, result } = &mut tile[room as usize];
        let result = match result {
            Some(known) => {
                plan.forget_choices();
                known
            }
            None => result.insert(passes::fill(self.kernel, self.hardware, tiled, room, plan)),
        };
        let tighter = result.clone()?;
        plan.has_two_in_flight = has_two_in_flight;
        Ok((plan, tighter))
    }

    fn price_passes(&mut self, plan: &mut Plan) -> Result<(), Refusal> {
        check_counters(plan)?;
        let mappings = self.mappings(plan);
        plan.mapping = mappings.first().copied();
        if mappings.is_empty() && self.kernel.is_split() {
            return Err(Refusal::limit(
                "no block of the tile fits the array's buffers",
            ));
        }
        self.try_slots(plan, &mappings)
    }

    /// The splits of a plan's tile into blocks; none for a unit that takes it whole.
    fn mappings(&self, plan: &Plan) -> Vec<Mapping> {
        let own = (&self.kernel.matrix, &self.kernel.matrix_op);
        let ((Some(matrix), Some(matrix_op)), true) = (own, self.kernel.is_split()) else {
            return vec![];
        };
        let steps = (0..plan.tile.len()).map(|dim| plan.count(plan.loops_of(dim)));
        let steps: Vec<i64> = steps.collect();
        let places: Vec<usize> = plan.loops.iter().rev().map(|own| own.axis).collect();
        matrix.mappings(matrix_op, &plan.tile, &steps, &places, self.hardware)
    }

    fn try_slots(&mut self, plan: &mut Plan, mappings: &[Mapping]) -> Result<(), Refusal> {
        for id in 0..plan.buffers.len() {
            if is_overwritten(plan, id) {
                plan.buffers[id].slots = 2;
            }
        }
        let mut layout = Layout::new(plan, self.kernel.module, self.hardware);
        if !layout.may_fit(plan, self.hardware) {
            return Err(Refusal::room("the scratchpad's room"));
        }
        // The fewest cycles that the array works on the blocks of each split.
        let mut least = |mapping: &Mapping| {
            layout.map(mapping);
            (layout.least(plan, self.hardware), *mapping)
        };
        let mut mappings: Vec<_> = mappings.iter().map(&mut least).collect();
        mappings.sort_by_key(|&(least, _)| least);
        let mut turns = taking_turns(self.kernel.module, plan)?;
        turns.retain(|&(buffer, _)| plan.buffers[buffer].slots == 1);
        turns.sort_by_key(|&(buffer, times)| Reverse((times, layout.size(buffer))));
        let mut often: Vec<i64> = turns.iter().rev().map(|&(_, times)| times).collect();
        often.dedup();
        if often.is_empty() {
            often.push(0);
        }
        // Those that change most often come first. Of the equal ones among which not all
        // fit, as few as possible keep one slot, and every choice of so few is priced.
        for times in often {
            let of = |which: Ordering| {
                let own = turns.iter().filter(move |turn| turn.1.cmp(&times) == which);
                own.map(|&(buffer, _)| buffer).collect::<Vec<_>>()
            };
            let (equal, rarer) = (of(Ordering::Equal), of(Ordering::Less));
            for buffer in of(Ordering::Greater) {
                plan.buffers[buffer].slots = 2;
            }
            for fewer in 0..=equal.len() {
                if self.try_choices(plan, &mut layout, &mappings, &equal, &rarer, fewer)? {
                    self.is_cramped |= fewer > 0 || !rarer.is_empty();
                    return Ok(());
                }
            }
        }
        Err(Refusal::room("the scratchpad's banks"))
    }

    /// Prices every choice of so few of the `equal` that keep one slot, of alike ones the
    /// first or the last; the `rarer` take what room is left. False if none fits.
    fn try_choices(
        &mut self,
        plan: &mut Plan,
        layout: &mut Layout,
        mappings: &[(i64, Mapping)],
        equal: &[BufferId],
        rarer: &[BufferId],
        fewer: usize,
    ) -> Result<bool, Refusal> {
        // The largest leave the most room.
        give_slots(plan, equal, (1 << fewer) - 1);
        give_slots(plan, rarer, u64::MAX);
        if !layout.may_fit(plan, self.hardware) {
            return Ok(false);
        }
        give_slots(plan, equal, 0);
        let lacks = layout.lacks(plan, self.hardware);
        let groups = alike(self.kernel.module, plan, layout, equal);
        let sized = |group: Vec<usize>| (layout.size(equal[group[0]]), group);
        let groups: Vec<_> = groups.into_iter().map(sized).collect();
        let choices = choices(&groups, fewer, lacks);
        let mut copied = None;
        if choices.len() > equal.len() + rarer.len() {
            let chosen = equal.iter().chain(rarer).copied();
            copied = Some(Copied::new(plan, chosen, self.hardware)?);
        }
        let mut fits = false;
        for choice in choices {
            give_slots(plan, equal, choice);
            give_slots(plan, rarer, u64::MAX);
            for &buffer in rarer {
                plan.buffers[buffer].slots = 2;
                if !layout.may_fit(plan, self.hardware) {
                    plan.buffers[buffer].slots = 1;
                }
            }
            fits |= self.price_slots(plan, layout, mappings, copied.as_ref())?;
            // They can fit by their sizes and still find no banks.
            for &buffer in rarer.iter().rev() {
                if !fits && plan.buffers[buffer].slots == 2 {
                    plan.buffers[buffer].slots = 1;
                    fits = self.price_slots(plan, layout, mappings, copied.as_ref())?;
                }
            }
        }
        Ok(fits)
    }

    /// Prices a plan whose slots are chosen, with every split of its tile. False if its
    /// buffers find no banks.
    ///
    /// * `copied`: what it copies with these slots, if that is known.
    fn price_slots(
        &mut self,
        plan: &mut Plan,
        layout: &mut Layout,
        mappings: &[(i64, Mapping)],
        copied: Option<&Copied>,
    ) -> Result<bool, Refusal> {
        if let Some([bytes, cycles]) = copied.map(|copied| copied.with(plan)) {
            if cycles > self.limit(bytes) {
                return Ok(true);
            }
            if mappings.is_empty() && !layout.has_groups(plan, self.hardware) {
                return Ok(false);
            }
        }
        let quickest = mappings.first().map_or(0, |&(least, _)| least);
        let traffic = Traffic::new(plan, self.hardware)?;
        if traffic.cycles.max(quickest) > self.limit(traffic.bytes) {
            return Ok(true);
        }
        let mut timed = Timed::default();
        if mappings.is_empty() {
            let fits = layout.place(plan, self.hardware, &mut self.solved);
            if fits {
                self.price(plan, layout, &traffic, None, &mut timed);
            }
            return Ok(fits);
        }
        let (mut fits, mut tried) = (false, false);
        for (least, mapping) in mappings {
            // The others work longer still.
            if *least > self.limit(traffic.bytes) {
                break;
            }
            layout.map(mapping);
            plan.mapping = Some(*mapping);
            let array = layout.array_phases(plan, self.hardware);
            let limit = self.limit(traffic.bytes);
            if !layout.may_win(plan, self.hardware, &traffic, array.as_ref(), limit) {
                continue;
            }
            tried = true;
            if layout.place(plan, self.hardware, &mut self.solved) {
                fits = true;
                self.price(plan, layout, &traffic, array, &mut timed);
            }
        }
        Ok(fits || !tried)
    }

    /// The most cycles with which a plan that moves so many bytes can still win.
    fn limit(&self, bytes: i64) -> i64 {
        self.best.limit(self.place, bytes)
    }

    /// Prices a plan that has its banks and `array` for what the array asks of them.
    fn price(
        &mut self,
        plan: &mut Plan,
        layout: &Layout,
        traffic: &Traffic,
        array: Option<[Phase; 3]>,
        timed: &mut Timed,
    ) {
        let limit = self.limit(traffic.bytes);
        if !layout.price(plan, self.hardware, traffic, timed, array.as_ref(), limit) {
            return;
        }
        self.best.add(self.place, plan);
    }
}

/// The buffers whose second slot lets a copy, or another unit, work beside the
/// passes: those that are copied more than once, or that one unit writes and
/// another one reads. With each on how many steps it changes.
fn taking_turns(module: &Module, plan: &Plan) -> Result<Vec<(BufferId, i64)>, Refusal> {
    let mut twice = vec![];
    for (id, buffer) in plan.buffers.iter().enumerate() {
        let load = buffer
            .load
            .map(|load| plan.load_steps(buffer, &load))
            .transpose()?;
        let store = buffer
            .store
            .map(|store| plan.store_steps(buffer, &store))
            .transpose()?;
        let mut steps: Vec<_> = load.into_iter().chain(store).collect();
        for pass in plan.passes.iter() {
            let parts = pass.loads.iter().chain(&pass.stores);
            for part in parts.filter(|part| part.buffer == id) {
                steps.push(part.copy.on);
            }
        }
        let own = buffer.tile.iter().map(|dim| dim.loops);
        let tiles = plan.count(own.fold(Loops::default(), Loops::with));
        let is_new = tiles > 1;
        let gathered = plan.sparse.filter(|sparse| {
            sparse.counts.is_none() && [sparse.data, sparse.indices].contains(&id)
        });
        steps.extend(gathered.map(|sparse| sparse.on));
        let times = steps.iter().map(|on| plan.times(on)).max().unwrap_or(0);
        if times > 1 || is_new && is_handed_on(module, plan, id) {
            twice.push((id, times.max(tiles)));
        }
    }
    Ok(twice)
}

/// Whether a step writes the tile that the step before has left to be stored beside
/// it. The first round of a matrix op writes no tile that the last one stores.
fn is_overwritten(plan: &Plan, buffer: BufferId) -> bool {
    let own = &plan.buffers[buffer];
    let parts = |copies: fn(&Pass) -> &Vec<PartCopy>| {
        let copies = plan.passes.iter().flat_map(copies);
        let copies = copies.filter(|part| part.buffer == buffer);
        copies.map(|part| part.copy.on).collect::<Vec<_>>()
    };
    let mut stores = parts(|pass| &pass.stores);
    stores.extend(own.store.map(|store| store.on));
    let end: Position = std::array::from_fn(|p| plan.loops.get(p).map_or(0, |own| own.steps - 1));
    // Nothing comes behind the last step.
    let is_behind = |on: &Steps| plan.times(on) == 1 && plan.runs(on, &end);
    if !plan.has_two_in_flight || stores.iter().all(is_behind) {
        return false;
    }
    let mut writes = parts(|pass| &pass.loads);
    writes.extend(own.load.map(|load| load.on));
    let passes = plan.passes.iter();
    let passes = passes.filter(|pass| pass.writes.iter().any(|write| write.into == buffer));
    writes.extend(passes.map(|pass| pass.on));
    if writes.iter().map(|on| plan.times(on)).sum::<i64>() <= 1 {
        return false;
    }
    let rounds = plan.loops_of(plan.tile.len() - 1);
    let last = plan.count(rounds) - 1;
    let tests = |on: &Steps, test: &dyn Fn(Test) -> bool| {
        let mut own = on.iter().filter(|condition| condition.loops == rounds);
        own.any(|condition| test(condition.test))
    };
    let is_apart = last > 0
        && stores
            .iter()
            .all(|on| tests(on, &|test| test == Test::Is(last)))
        && writes.iter().all(|on| tests(on, &|test| !test.holds(0)));
    !is_apart
}

/// Whether one unit writes a buffer and another one reads it.
fn is_handed_on(module: &Module, plan: &Plan, buffer: BufferId) -> bool {
    // By unit, the matrix and the vector unit, whether it writes and reads it.
    let (mut writes, mut reads) = ([false; 2], [false; 2]);
    for pass in plan.passes.iter() {
        let units = pass.units;
        let is_written = pass.writes.iter().any(|write| write.into == buffer);
        writes[usize::from(units.matrix_op.is_none())] |= is_written;
        let matrix_op = matrix_op_place(module, pass).filter(|_| units.matrix_op.is_some());
        let factors = matrix_op
            .iter()
            .flat_map(|&op| pass.ops[op].operands.iter());
        let factors: Vec<_> = factors
            .filter_map(|&factor| read_of(pass, factor))
            .collect();
        for (nth, read) in pass.reads.iter().enumerate() {
            if matches!(read.held, Held::Tile(tile, _) if tile == buffer) {
                reads[usize::from(!factors.contains(&nth))] = true;
            }
        }
    }
    writes[0] && reads[1] || writes[1] && reads[0]
}

/// Gives those of some buffers whose bits are set one slot, the others two.
fn give_slots(plan: &mut Plan, buffers: &[BufferId], single: u64) {
    for (nth, &buffer) in buffers.iter().enumerate() {
        plan.buffers[buffer].slots = if single >> nth & 1 == 1 { 1 } else { 2 };
    }
}

/// The places of buffers of which any can take another one's part: they are as large and
/// copied alike, and read and written so by passes that do the same with such buffers.
/// Several quantizes side by side have such.
fn alike(module: &Module, plan: &Plan, layout: &Layout, buffers: &[BufferId]) -> Vec<Vec<usize>> {
    let looks = |id: BufferId| {
        let buffer = &plan.buffers[id];
        (
            layout.size(id),
            buffer.load.is_some(),
            buffer.store.is_some(),
        )
    };
    let mut groups: IndexMap<_, Vec<usize>> = IndexMap::new();
    for (place, &id) in buffers.iter().enumerate() {
        let mut uses = vec![];
        for pass in plan.passes.iter() {
            let reads = pass.reads.iter().map(|read| match read.held {
                Held::Tile(tile, _) => Some(tile),
                Held::Input(_) => None,
            });
            let writes = pass.writes.iter().map(|write| Some(write.into));
            let tiles: Vec<_> = reads.chain(writes).collect();
            if tiles.contains(&Some(id)) {
                let ops = pass
                    .ops
                    .iter()
                    .map(|op| Some(module[op.what.op()?].target.symbol()));
                let tiles = tiles
                    .iter()
                    .map(|&tile| (tile == Some(id), tile.map(looks)));
                uses.push((ops.collect::<Vec<_>>(), tiles.collect::<Vec<_>>()));
            }
        }
        groups.entry((looks(id), uses)).or_default().push(place);
    }
    groups.into_values().collect()
}

/// The sets of `few` places, as bits, that take the first or the last ones of each group and
/// whose sizes add up to `least`.
///
/// * `groups`: the size of each place of a group, and the places; the largest come first.
fn choices(groups: &[(i64, Vec<usize>)], few: usize, least: i64) -> Vec<u64> {
    let (mut left, mut most) = (few, 0);
    for (size, group) in groups {
        let taken = left.min(group.len());
        left -= taken;
        most += taken as i64 * size;
    }
    if left > 0 || most < least {
        return vec![];
    }
    let Some(((size, group), others)) = groups.split_last() else {
        return vec![0];
    };
    let mut sets = vec![];
    for own in 0..=few.min(group.len()) {
        let left = choices(others, few - own, least - own as i64 * size);
        let mut ends = vec![&group[..own], &group[group.len() - own..]];
        ends.dedup();
        for end in ends {
            let own_set = end.iter().fold(0, |set, place| set | 1 << place);
            sets.extend(left.iter().map(|set| set | own_set));
        }
    }
    sets
}

/// A kernel has a counter for each unit it uses, and for each buffer that is
/// loaded or stored.
fn check_counters(plan: &Plan) -> Result<(), Refusal> {
    let matrix = plan
        .passes
        .iter()
        .any(|pass| pass.units.matrix_op.is_some());
    let vector = plan.passes.iter().any(|pass| pass.units.vector);
    let loads = plan.buffers.iter().filter(|buffer| buffer.load.is_some());
    let stores = plan.buffers.iter().filter(|buffer| buffer.store.is_some());
    let parts = |loads: bool| {
        let passes = plan.passes.iter();
        let copies = passes.flat_map(|pass| if loads { &pass.loads } else { &pass.stores });
        let mut buffers: Vec<_> = copies.map(|copy| copy.buffer).collect();
        buffers.sort_unstable();
        buffers.dedup();
        buffers.len()
    };
    let units = usize::from(matrix) + usize::from(vector);
    let used = units + loads.count() + stores.count() + parts(true) + parts(false);
    match used <= INTRA_OP_COUNTER {
        true => Ok(()),
        false => Err(Refusal::limit(format!("it needs {used} counters"))),
    }
}
