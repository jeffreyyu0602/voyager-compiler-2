//! The search over the tiles of a kernel: each is planned in every way, placed
//! on chip and priced.
use super::loops::Tiling;
use super::mapping::Split;
use super::matrix::Matrix;
use super::{ways, Bench, Way};
use crate::cost::{Layout, Phase, Timed, Traffic};
use crate::hardware::Hardware;
use crate::plan::{
    BufferId, Condition, Cost, Few, Held, Loops, Mapping, Pass, Plan, Refusal, Steps, Test, Tile,
    Units,
};
use crate::program::{Kernel, Program};
use pyo3::prelude::*;

/// What a caller asks for beside the kernel.
#[derive(FromPyObject)]
pub struct Options {
    /// How much slower than the fastest a plan that moves fewer bytes may be;
    /// without it the fastest wins.
    pub tolerance: Option<f64>,
    /// The one tile to plan.
    pub pinned: Option<Pin>,
}
#[derive(FromPyObject)]
pub enum Pin {
    /// The elements of each loop a tile may cut.
    Tile(Vec<i64>),
    /// The blocks, orders and shares of a [`Mapping`], and its batch split.
    Mapped([[i64; 4]; 7], [[i64; 4]; 7], [[i64; 4]; 7], bool),
}

/// The best plan of a kernel, and why tiles have none.
pub struct Answer {
    /// None when no tile has a plan. The plan points into the program.
    pub winner: Option<(Program, Plan)>,
    /// The loops a tile may cut.
    pub axes: Vec<usize>,
    /// Each reason, and how often it was met.
    pub refused: Vec<(Refusal, usize)>,
}

pub fn search(
    program: &Program,
    kernel: &Kernel,
    hardware: &Hardware,
    options: &Options,
) -> Result<Answer, Refusal> {
    solve(ways(program, kernel, hardware)?, hardware, options)
}

/// The best plan of a kernel over its ways.
pub fn solve(
    mut ways: Vec<Way>,
    hardware: &Hardware,
    options: &Options,
) -> Result<Answer, Refusal> {
    let axes = ways[0].limits.axes.clone();
    let mut search = Search {
        ways: &ways,
        hardware,
        tolerance: options.tolerance,
        bench: Bench::default(),
        trial: Plan::default(),
        refused: vec![],
    };
    let found = match &options.pinned {
        Some(Pin::Mapped(blocks, orders, arrays, split_batch)) => search.mapped(Mapping {
            blocks: *blocks,
            orders: *orders,
            arrays: *arrays,
            split_batch: *split_batch,
        })?,
        Some(Pin::Tile(sizes)) => search.grid_tiles(Some(sizes))?,
        None if ways[0].is_mapped() => search.array_tiles()?,
        None => search.grid_tiles(None)?,
    };
    let best = found.map(|(tiling, choice)| (choice.way, search.build(&tiling, &choice)));
    let refused = search.refused;
    let winner = match best {
        Some((way, plan)) => Some((ways.swap_remove(way).draft.program, plan?)),
        None => None,
    };
    Ok(Answer {
        winner,
        axes,
        refused,
    })
}

/// The tiles that get two slots, one bit each: the next block is copied or
/// computed while a pass works on this one.
type Doubled = u64;

/// How the plan of a tile is made again.
#[derive(Clone, Copy, Debug)]
struct Choice {
    way: usize,
    /// No run writes the tile it reads.
    staging: bool,
    /// With one order.
    split: Split,
    doubled: Doubled,
    cost: Cost,
}

/// The fastest plan of a tile so far.
struct Best {
    /// The most cycles a plan may take.
    limit: i64,
    /// Which split of the tile it has, and which order. Of equals the first in
    /// this rank wins, whatever way was planned first.
    rank: (usize, usize),
    choice: Option<Choice>,
}
impl Best {
    fn below(limit: i64) -> Self {
        Self {
            limit,
            rank: (0, 0),
            choice: None,
        }
    }
    fn limit(&self, rank: (usize, usize)) -> i64 {
        match &self.choice {
            None => self.limit,
            Some(choice) => choice.cost.cycles - i64::from(rank >= self.rank),
        }
    }
    fn take(&mut self, choice: Choice, rank: (usize, usize)) {
        if choice.cost.cycles <= self.limit(rank) {
            (self.rank, self.choice) = (rank, Some(choice));
        }
    }
}

/// A tile the array runs, and the least any split of it costs: what the array
/// or the DMA works, whichever is longer.
struct Bound {
    tiling: Tiling,
    cycles: i64,
    dram_bytes: i64,
    searched: bool,
}

const SCALE_ROWS: &str = "the SpMM unit's 32-row weight-scale buffer (RTL src/spmm_unit/SpMMUnit.h, SpMMUnit's weight_scale_buffer)";

/// One search over the tiles of a kernel.
struct Search<'a> {
    ways: &'a [Way],
    hardware: &'a Hardware,
    tolerance: Option<f64>,
    bench: Bench,
    trial: Plan,
    /// Each reason, and how often it was met.
    refused: Vec<(Refusal, usize)>,
}

impl Search<'_> {
    /// The slowest a plan may be beside one of so many cycles.
    fn slowest(&self, fastest: i64) -> i64 {
        match fastest {
            i64::MAX => i64::MAX,
            _ => ((1. + self.tolerance.unwrap_or(0.)) * fastest as f64) as i64,
        }
    }

    /// The best of some plans: of those that take little more than the fastest
    /// the one that moves the fewest bytes, of these the fastest, then the
    /// first.
    fn best<'a, T>(&self, found: &'a [(T, Choice)]) -> Option<&'a (T, Choice)> {
        let fastest = found.iter().map(|(_, choice)| choice.cost.cycles).min()?;
        let limit = self.slowest(fastest);
        let close = found.iter().filter(|(_, c)| c.cost.cycles <= limit);
        close.min_by_key(|(_, choice)| match self.tolerance {
            Some(_) => (choice.cost.dram_bytes, choice.cost.cycles),
            None => (choice.cost.cycles, 0),
        })
    }

    /// The best plan of the first try that has any. Of the tiles listed only
    /// the `pinned` one, if a caller asks for it.
    fn grid_tiles(
        &mut self,
        pinned: Option<&Vec<i64>>,
    ) -> Result<Option<(Tiling, Choice)>, Refusal> {
        let way = &self.ways[0];
        let axes = &way.limits.axes;
        let asked = |tile: &[i64]| {
            pinned.is_none_or(|sizes| axes.iter().map(|&axis| &tile[axis]).eq(sizes))
        };
        for &whole_from in &way.limits.whole_from {
            let mut found = vec![];
            let mut fastest = i64::MAX;
            for sizes in way.limits.tiles(&way.space.lengths, whole_from) {
                if !asked(&sizes) {
                    continue;
                }
                for tiling in way.tilings_of(&sizes)? {
                    let limit = self.slowest(fastest);
                    if let Some(choice) = self.plan(&tiling, &[Split::WHOLE], limit) {
                        fastest = fastest.min(choice.cost.cycles);
                        found.push((tiling, choice));
                    }
                }
            }
            if let Some(best) = self.best(&found) {
                return Ok(Some(*best));
            }
        }
        Ok(None)
    }

    /// The plan of the one mapping a caller asks for.
    fn mapped(&mut self, mapping: Mapping) -> Result<Option<(Tiling, Choice)>, Refusal> {
        let way = &self.ways[0];
        let Some(matrix) = &way.matrix else {
            return Err(Refusal::invalid("a mapping of a kernel without a product"));
        };
        let tile = matrix.tile_of(&way.draft, &mapping)?;
        let splits: Vec<_> = matrix.splits(&way.draft, &tile, self.hardware).collect();
        for nest in matrix.nests(&way.draft, &way.space.lengths, &tile)? {
            let tiling = Tiling { tile, nest };
            let whole = matrix.mapping(&way.draft, &tiling, self.hardware);
            let is_own = |split: &Split| whole.map(|whole| whole.split(split)) == Some(mapping);
            let mut one_by_one = splits.iter().flat_map(Split::one_by_one);
            if let Some(split) = one_by_one.find(is_own) {
                let choice = self.plan(&tiling, &[split], i64::MAX);
                return Ok(choice.map(|choice| (tiling, choice)));
            }
        }
        Err(Refusal::invalid("a mapping no tile of the kernel has"))
    }

    /// The best plan of the tiles the array runs. Splits are tried only of a
    /// tile that may still win, those with the lowest bounds first.
    fn array_tiles(&mut self) -> Result<Option<(Tiling, Choice)>, Refusal> {
        let ways = self.ways;
        let way = &ways[0];
        let Some(matrix) = &way.matrix else {
            return Ok(None);
        };
        let mut bounds = self.bounds(way, matrix)?;
        bounds.sort_by_key(|bound| (bound.cycles, bound.dram_bytes));
        let within = 1. + self.tolerance.unwrap_or(0.);
        let mut found: Vec<(Tiling, Choice)> = vec![];
        let mut fastest = i64::MAX;
        loop {
            let chosen = self.best(&found).map(|(_, choice)| choice.cost);
            let may_win = |bound: &Bound| {
                let Some(chosen) = chosen else { return true };
                let cycles = bound.cycles as f64;
                if self.tolerance.is_none() {
                    return bound.cycles < fastest;
                }
                let saves = (bound.dram_bytes, bound.cycles) < (chosen.dram_bytes, chosen.cycles);
                cycles < chosen.cycles as f64 / within || cycles <= within * fastest as f64 && saves
            };
            let next = bounds.iter_mut().find(|b| !b.searched && may_win(b));
            let Some(next) = next else { break };
            next.searched = true;
            let limit = self.slowest(fastest);
            let splits = matrix.splits(&way.draft, &next.tiling.tile, self.hardware);
            let splits: Vec<_> = splits.collect();
            if let Some(choice) = self.plan(&next.tiling, &splits, limit) {
                fastest = fastest.min(choice.cost.cycles);
                found.push((next.tiling, choice));
            }
        }
        Ok(self.best(&found).copied())
    }

    /// The tiles of a product the array may run, each with its bound.
    fn bounds(&mut self, way: &Way, matrix: &Matrix) -> Result<Vec<Bound>, Refusal> {
        let lengths = &way.space.lengths;
        let mut bounds = vec![];
        for sizes in way.limits.tiles(lengths, None) {
            let mut splits = matrix.splits(&way.draft, &sizes, self.hardware);
            if splits.next().is_none() {
                continue;
            }
            let tile = Few::collect(sizes.iter().copied())?;
            let tries_split = matrix.tries_split_batch(&way.draft, lengths, &sizes);
            for nest in matrix.nests(&way.draft, lengths, &sizes)? {
                if nest.len() > lengths.len() && !tries_split {
                    continue;
                }
                let tiling = Tiling { tile, nest };
                let mut least: Option<(i64, i64)> = None;
                for way in 0..self.ways.len() {
                    match self.bound(way, &tiling) {
                        Ok(bound) => {
                            least = Some(least.map_or(bound, |other| other.min(bound)));
                        }
                        Err(refusal) => self.count(refusal, 1),
                    }
                }
                if let Some((cycles, dram_bytes)) = least {
                    bounds.push(Bound {
                        tiling,
                        cycles,
                        dram_bytes,
                        searched: false,
                    });
                }
            }
        }
        Ok(bounds)
    }
    fn bound(&mut self, way: usize, tiling: &Tiling) -> Result<(i64, i64), Refusal> {
        let (hardware, trial) = (self.hardware, self.trial(way, tiling, true)?);
        let fed = trial.layout.fed(hardware).unwrap_or(0);
        let copies = trial.copies;
        Ok((copies.cycles.max(fed), copies.dram_bytes))
    }

    fn count(&mut self, refusal: Refusal, times: usize) {
        if times == 0 {
            return;
        }
        let mut known = self.refused.iter_mut();
        match known.find(|(reason, _)| *reason == refusal) {
            Some((_, met)) => *met += times,
            None => self.refused.push((refusal, times)),
        }
    }

    /// The fastest plan of a tile over every way and these splits, the first
    /// of equals; None when none takes `limit` cycles or fewer. The plan of
    /// the first way is also tried with runs that write the tile they read,
    /// where it keeps such tiles apart; its refusals count nowhere.
    fn plan(&mut self, tiling: &Tiling, splits: &[Split], limit: i64) -> Option<Choice> {
        let (mut fitting, mut overfull) = (vec![], 0);
        let mut splits = splits;
        if let Some(matrix) = self.ways[0].matrix.as_ref().filter(|m| m.sparse.is_some()) {
            let overfills =
                |split: &&Split| matrix.overfills_sparse_unit(split, &tiling.tile, self.hardware);
            fitting.extend(splits.iter().filter(|split| !overfills(split)).copied());
            overfull = splits.len() - fitting.len();
            splits = &fitting;
        }
        let mut best = Best::below(limit);
        let mut kept_apart = false;
        let every = (0..self.ways.len()).map(|way| (way, true));
        for (way, staging) in every.chain([(0, false)]) {
            if !staging && !kept_apart {
                break;
            }
            let planned = self.trial(way, tiling, staging).and_then(|mut trial| {
                let mut twins = trial.plan.buffers.iter().filter(|b| b.twin_of.is_some());
                kept_apart |= way == 0 && twins.next().is_some();
                trial.place(splits, &mut best)
            });
            if !staging {
                continue;
            }
            self.count(Refusal::limit(SCALE_ROWS), overfull);
            match planned {
                Ok(cramped) => self.count(Refusal::limit("the scratchpad's banks"), cramped),
                Err(refusal) => self.count(refusal, splits.len()),
            }
        }
        best.choice
    }

    /// The plan of a tile in one way, before it is placed.
    fn trial(&mut self, way: usize, tiling: &Tiling, staging: bool) -> Result<Trial<'_>, Refusal> {
        const ONE_ROW: &str = "no pass list: the tile's matrix op is a GEMV, not on the array (the mapper's map_operation, toolchain/MapOperation.cc)";
        let (own, hardware, plan) = (&self.ways[way], self.hardware, &mut self.trial);
        own.plan_tile(tiling, hardware, staging, &mut self.bench, plan)
            .map_err(|refusal| refusal.under("no pass list"))?;
        let mapped = own.matrix.as_ref().filter(|_| own.is_mapped());
        plan.mapping = mapped.and_then(|matrix| matrix.mapping(&own.draft, tiling, hardware));
        let layout = Layout::new(plan, &own.draft.program, hardware);
        if mapped.is_some() && layout.fed(hardware).is_none() {
            return Err(Refusal::limit(ONE_ROW));
        }
        let mut slots = Slots::of(plan)?;
        if hardware.bank_bytes == 0 && plan.mapping.is_none() {
            // Without banks a grid is placed as it is or not at all.
            (slots.spare, slots.handed) = (vec![], 0);
        }
        set_slots(plan, slots.copied);
        let traffic =
            Traffic::new(plan, hardware).map_err(|refusal| refusal.under("not priced"))?;
        let copies = Cost {
            cycles: traffic.cycles,
            dram_bytes: traffic.bytes,
        };
        Ok(Trial {
            way,
            staging,
            whole: plan.mapping,
            tried: vec![(slots.copied, traffic, Timed::default())],
            slots,
            layout,
            copies,
            orders: vec![],
            always_fits: None,
            fewer: vec![],
            plan,
            hardware,
        })
    }

    /// Makes a plan again.
    fn build(&mut self, tiling: &Tiling, choice: &Choice) -> Result<Plan, Refusal> {
        if self.ways[0].is_mapped() {
            // A way that has no room for this split is counted once more.
            self.plan(tiling, &[choice.split], 0);
        }
        let mut trial = self.trial(choice.way, tiling, choice.staging)?;
        let mut best = Best::below(i64::MAX);
        trial.map(0, &choice.split, &best);
        trial.price(choice.doubled, 0, &mut best)?;
        Ok(std::mem::take(&mut self.trial))
    }
}

/// The slots the buffers of a tile may have.
#[derive(Clone, Debug)]
struct Slots {
    /// Two for each tile that is copied more than once.
    copied: Doubled,
    /// Those of `copied` that could do with one, in their order.
    spare: Vec<BufferId>,
    /// Tiles one unit computes for another, which may take a second.
    handed: Doubled,
}

fn set_slots(plan: &mut Plan, doubled: Doubled) {
    for (id, buffer) in plan.buffers.iter_mut().enumerate() {
        buffer.slots = 1 + (doubled >> id & 1) as i64;
    }
    if let Some(sparse) = plan.sparse.filter(|sparse| sparse.counts.is_none()) {
        // The blocks a gather brings turn with their pointers.
        let slots = plan.buffers[sparse.pointers].slots;
        for id in [sparse.data, sparse.indices] {
            plan.buffers[id].slots = slots;
        }
    }
}

impl Slots {
    fn of(plan: &Plan) -> Result<Self, Refusal> {
        if plan.buffers.len() > Doubled::BITS as usize {
            return Err(Refusal::unbuilt(format!(
                "a kernel of {} tiles on chip",
                plan.buffers.len()
            )));
        }
        let mut slots = Self {
            copied: 0,
            spare: vec![],
            handed: 0,
        };
        // Behind a product, stores trail the passes by a step.
        let trails = plan.store_lag > 0;
        for (id, buffer) in plan.buffers.iter().enumerate() {
            let parts = plan.passes.iter().flat_map(|pass| &pass.stores);
            let mut parts = parts.filter(|part| part.buffer == id).peekable();
            let (copies, spare) = match (&buffer.load, &buffer.store) {
                (Some(load), _) => (copies(plan, &buffer.tile, &load.on), true),
                (None, Some(store)) => {
                    let on = plan.store_steps(buffer, store)?;
                    let late = !trails || writes_late(plan, id)?;
                    (copies(plan, store.tile(buffer), &on), late)
                }
                (None, None) if !trails => (1, false),
                (None, None) if parts.peek().is_some() => {
                    let on = Steps::default();
                    let copies = parts.map(|part| copies(plan, part.copy.tile(buffer), &on));
                    (copies.max().unwrap_or(1), false)
                }
                (None, None) => {
                    slots.handed |= Doubled::from(is_handed(plan, id)) << id;
                    (1, false)
                }
            };
            if copies > 1 {
                slots.copied |= 1 << id;
                if spare {
                    slots.spare.push(id);
                }
            }
        }
        Ok(slots)
    }
}

impl Slots {
    /// With one for each tile that can do with one.
    fn least(&self) -> Doubled {
        let spare = self.spare.iter();
        spare.fold(self.copied, |all, id| all & !(1 << id))
    }
}

/// How often a tile is copied over the nest, by a copy that runs on these
/// steps.
fn copies(plan: &Plan, tile: &Tile, on: &Steps) -> i64 {
    let steps = |position: usize| plan.times_of(Loops::one(position), on);
    let mut inner = (0..plan.loops.len()).rev().filter(|&p| steps(p) > 1);
    let Some((position, every)) = inner.find_map(|p| Some((p, plan.advance(tile, p)?))) else {
        return 1;
    };
    let outer: i64 = (0..position).map(steps).product();
    outer * (steps(position) / every).max(1)
}

/// The units of the passes that write a tile, and on which steps.
fn writers(plan: &Plan, buffer: BufferId) -> impl Iterator<Item = (Units, &Steps)> {
    let writes = move |pass: &&Pass| pass.writes.iter().any(|w| w.into == buffer);
    plan.passes
        .iter()
        .filter(writes)
        .map(|pass| (pass.units, &pass.on))
}

/// Whether each block of a result comes once, stays for several steps and is
/// written on the last of them only: the block before it has left by then.
fn writes_late(plan: &Plan, buffer: BufferId) -> Result<bool, Refusal> {
    let tile = &plan.buffers[buffer].tile;
    let moves = |position: &usize| {
        let mut dims = tile.iter().filter(|dim| !dim.stretched);
        dims.any(|dim| dim.loops.contains(*position))
    };
    let stepping = (0..plan.loops.len()).filter(|&position| plan.loops[position].steps > 1);
    let held: Few<usize> = Few::collect(stepping.skip_while(moves))?;
    if held.is_empty() || held.iter().any(moves) {
        return Ok(false);
    }
    // A pass that also leaves out some blocks does not count.
    let late = |on: &Steps| {
        let last = |&position: &usize| Condition {
            loops: Loops::one(position),
            test: Test::Is(plan.loops[position].steps - 1),
        };
        on.len() == held.len() && held.iter().all(|position| on.contains(&last(position)))
    };
    let mut writers = writers(plan, buffer).peekable();
    Ok(writers.peek().is_some() && writers.all(|(_, on)| late(on)))
}

/// Whether a tile moves on and other units than those that write it read it.
fn is_handed(plan: &Plan, buffer: BufferId) -> bool {
    let tile = &plan.buffers[buffer].tile;
    let reads = |pass: &Pass| {
        let mut reads = pass.reads.iter();
        reads.any(|read| matches!(read.held, Held::Tile(id, _) if id == buffer))
    };
    let mut readers = plan.passes.iter().filter(|pass| reads(pass));
    tile.iter().any(|dim| plan.count(dim.loops) > 1)
        && readers.any(|pass| writers(plan, buffer).all(|(units, _)| units != pass.units))
}

/// Goes on to the next choice of so many of `count` things, in dictionary
/// order; false behind the last.
fn next_choice(chosen: &mut [usize], count: usize) -> bool {
    let taken = chosen.len();
    let Some(at) = (0..taken).rfind(|&at| chosen[at] < count - taken + at) else {
        return false;
    };
    chosen[at] += 1;
    for next in at + 1..taken {
        chosen[next] = chosen[next - 1] + 1;
    }
    true
}

/// A split of a tile with one order.
struct Order {
    /// Its place among the orders of the split.
    at: usize,
    split: Split,
    mapping: Option<Mapping>,
    /// The fewest cycles the array or the DMA works.
    least: i64,
    /// Counted once its tiles may fit.
    array: Option<[Phase; 3]>,
}
impl Order {
    /// Whether it may be faster than the best plan.
    fn may_win(&self, split: usize, best: &Best) -> bool {
        self.least <= best.limit((split, self.at))
    }
}

/// The plan of a tile in one way, with what all its placements share.
struct Trial<'a> {
    way: usize,
    staging: bool,
    slots: Slots,
    layout: Layout,
    /// The least its copies cost: with fewer slots some tiles load again.
    copies: Cost,
    /// The slots priced so far.
    tried: Vec<(Doubled, Traffic, Timed)>,
    /// The mapping of the tile before it is split.
    whole: Option<Mapping>,
    /// Those of the split at hand that may win.
    orders: Vec<Order>,
    /// Whether the tiles fit with the fewest slots under every split.
    always_fits: Option<bool>,
    /// The slots that may fit, by how many tiles gave one up.
    fewer: Vec<Vec<Doubled>>,
    plan: &'a mut Plan,
    hardware: &'a Hardware,
}
impl Trial<'_> {
    /// Prices the placements of every split and keeps the fastest. Returns how
    /// many splits have no room.
    fn place(&mut self, splits: &[Split], best: &mut Best) -> Result<usize, Refusal> {
        let mut cramped = 0;
        for (at, split) in splits.iter().enumerate() {
            cramped += usize::from(!self.place_split(at, split, best)?);
        }
        Ok(cramped)
    }

    fn place_split(&mut self, at: usize, split: &Split, best: &mut Best) -> Result<bool, Refusal> {
        self.map(at, split, best);
        if !self.may_win(at, best) && self.always_fits() {
            return Ok(true);
        }
        let (copied, handed) = (self.slots.copied, self.slots.handed);
        let mut fits = self.price(copied, at, best)?;
        if handed != 0 && (fits || self.whole.is_some()) {
            fits |= self.price(copied | handed, at, best)?;
        }
        let spare = self.slots.spare.len();
        if fits || spare == 0 {
            return Ok(fits);
        }
        // The fewest tiles that make room give up their second slot.
        if !self.always_fits() {
            set_slots(self.plan, self.slots.least());
            if !self.layout.place(self.plan, self.hardware) {
                return Ok(false);
            }
        }
        // A tile of the grid then tries the other slots on top of the fastest.
        let handed = if self.whole.is_some() { 0 } else { handed };
        let mut single = Best::below(i64::MAX);
        let fastest = if handed == 0 { &mut *best } else { &mut single };
        for count in 1..=spare {
            for at_doubled in 0..self.with_fewer(count).len() {
                if fits && !self.may_win(at, fastest) {
                    break;
                }
                let doubled = self.with_fewer(count)[at_doubled];
                fits |= self.price(doubled, at, fastest)?;
            }
            if fits {
                break;
            }
        }
        if let Some(choice) = single.choice {
            best.take(choice, (at, 0));
            self.price(choice.doubled | handed, at, best)?;
        }
        Ok(true)
    }

    /// Whether an order of the split at hand may be faster than the best.
    fn may_win(&self, at: usize, best: &Best) -> bool {
        self.orders.iter().any(|order| order.may_win(at, best))
    }

    fn always_fits(&mut self) -> bool {
        *self.always_fits.get_or_insert_with(|| {
            set_slots(self.plan, self.slots.least());
            self.layout.always_fits(self.plan, self.hardware)
        })
    }

    /// The slots that may fit when so many tiles give up their second one.
    fn with_fewer(&mut self, count: usize) -> &[Doubled] {
        while self.fewer.len() < count {
            let spare = &self.slots.spare;
            let mut chosen: Vec<usize> = (0..=self.fewer.len()).collect();
            let mut found = vec![];
            loop {
                let ones = chosen.iter().fold(0, |ones, &at| ones | 1 << spare[at]);
                let doubled = self.slots.copied & !ones;
                set_slots(self.plan, doubled);
                if self.layout.may_fit(self.plan, self.hardware) {
                    found.push(doubled);
                }
                if !next_choice(&mut chosen, spare.len()) {
                    break;
                }
            }
            self.fewer.push(found);
        }
        &self.fewer[count - 1]
    }

    /// Takes up the orders of a split that may be faster than the best plan.
    fn map(&mut self, at: usize, split: &Split, best: &Best) {
        self.orders.clear();
        for (order, split) in split.one_by_one().enumerate() {
            let mapping = self.whole.map(|whole| whole.split(&split));
            if let Some(mapping) = &mapping {
                self.layout.map(mapping);
            }
            let order = Order {
                at: order,
                split,
                mapping,
                least: self
                    .layout
                    .least(self.plan, self.hardware)
                    .max(self.copies.cycles),
                array: None,
            };
            if order.may_win(at, best) {
                self.orders.push(order);
            }
        }
    }

    /// Counts what the array asks of the banks, which tells more exactly how
    /// long it works.
    fn count_phases(&mut self) {
        for order in self.orders.iter_mut().filter(|order| order.array.is_none()) {
            if let Some(mapping) = &order.mapping {
                self.layout.map(mapping);
            }
            order.array = self.layout.array_phases(self.plan, self.hardware);
            if let Some(phases) = &order.array {
                let works = self.layout.array_works(phases, self.hardware);
                order.least = order.least.max(works);
            }
        }
    }

    /// Places the buffers with these slots and prices every order of the split
    /// at hand. False when they do not fit.
    fn price(&mut self, doubled: Doubled, at: usize, best: &mut Best) -> Result<bool, Refusal> {
        set_slots(self.plan, doubled);
        if !self.layout.may_fit(self.plan, self.hardware) {
            return Ok(false);
        }
        self.count_phases();
        if !self.may_win(at, best) && self.always_fits() {
            return Ok(true);
        }
        set_slots(self.plan, doubled);
        if !self.layout.place(self.plan, self.hardware) {
            return Ok(false);
        }
        let known = self.tried.iter().position(|tried| tried.0 == doubled);
        let known = match known {
            Some(known) => known,
            None => {
                let traffic = Traffic::new(self.plan, self.hardware);
                let traffic = traffic.map_err(|refusal| refusal.under("not priced"))?;
                self.tried.push((doubled, traffic, Timed::default()));
                self.tried.len() - 1
            }
        };
        let (_, traffic, timed) = &mut self.tried[known];
        for order in &self.orders {
            if !order.may_win(at, best) {
                continue;
            }
            let rank = (at, order.at);
            if let Some(mapping) = &order.mapping {
                self.layout.map(mapping);
            }
            self.plan.mapping = order.mapping;
            let (array, limit) = (order.array.as_ref(), best.limit(rank));
            let (plan, layout) = (&mut *self.plan, &self.layout);
            if layout.price(plan, self.hardware, traffic, timed, array, limit) {
                let choice = Choice {
                    way: self.way,
                    staging: self.staging,
                    split: order.split,
                    doubled,
                    cost: self.plan.cost,
                };
                best.take(choice, rank);
            }
        }
        Ok(true)
    }
}
