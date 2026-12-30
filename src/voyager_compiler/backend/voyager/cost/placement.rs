//! Greedy scratchpad placement: the two groups of buffers that share banks at
//! the least cost are merged until all fit. A group goes by the index of its
//! first buffer, so a merge retires one index and changes only the edges of
//! the group that stays.

use super::{Hardware, Phase};
use crate::backend::voyager::hardware::{ceil, tensor_alloc_bytes};
use crate::codegen::ir::module::IdMap;
use crate::codegen::plan::{BufferId, Held, Padded, Plan, Tile, Window};
use std::collections::HashMap;
type Placement = Vec<Vec<BufferId>>;

/// The placements that were found for the tiles of a kernel. Many tiles ask for the same: those
/// that have as many elements in other dims, and the same tile with one step in flight and
/// with two.
#[derive(Default)]
pub struct Solved {
    asked: Vec<Asked>,
    /// By all of `Asked`, as bits, its place there.
    known: IdMap<Vec<u64>, usize>,
}

/// All that the placements of a tile follow from but the slots of its buffers.
struct Asked {
    /// By buffer.
    sizes: Vec<i64>,
    /// How far each is read past its last slot.
    tails: Vec<i64>,
    /// By phase, the cycles it takes at least and how often it runs.
    phases: Vec<(f64, i64)>,
    /// By buffer.
    loads: Vec<Load>,
    /// By two buffers, the first one first, what they lose if they share a bank.
    costs: Vec<u64>,
    /// By the slots of the buffers.
    placements: HashMap<Vec<i64>, Option<Placement>>,
}

/// What a buffer, or a group of them, asks of the banks.
#[derive(Clone)]
struct Load {
    /// By phase, how many requests.
    requests: Vec<f64>,
    /// The phases in which it has any, as bits.
    busy: Vec<u64>,
}

/// How far a vector fetch of a window reads past each buffer's last slot. It
/// takes whole vectors from the start of every run of consecutive elements,
/// and memory planning keeps those bytes free too.
pub fn read_tails(plan: &Plan, h: &Hardware, sizes: &[i64]) -> Vec<i64> {
    let mut tails = vec![0; sizes.len()];
    let mut past = |id: BufferId, part: Option<&Window>, padded: Option<&Padded>| {
        // One held as a row has room for all that is read.
        let Some(part) = part.filter(|_| padded.is_none()) else {
            return;
        };
        let buffer = &plan.buffers[id];
        let (last, run) = last_run(plan, &buffer.tile, part);
        let bytes = tensor_alloc_bytes(
            last + ceil(run, h.lanes) * h.lanes,
            i64::from(buffer.stored_as.bits),
            (h.word_bytes > 0).then_some(h.word_bytes),
            None,
        );
        tails[id] = tails[id].max(bytes - sizes[id]);
    };
    for pass in plan.passes.iter() {
        for read in &pass.reads {
            if let Held::Tile(buffer, part) = &read.held {
                past(*buffer, part.as_ref(), read.padded.as_ref());
            }
        }
        for write in &pass.writes {
            past(write.into, write.part.as_ref(), write.padded.as_ref());
        }
    }
    tails
}

/// Where the last run of consecutive elements of a window starts in its tile,
/// at the window's last place, and its length.
fn last_run(plan: &Plan, tile: &Tile, window: &Window) -> (i64, i64) {
    let (mut last, mut run, mut pitch, mut open) = (0, 1, 1, true);
    for (i, dim) in tile.iter().enumerate().rev() {
        let (start, count, step) = (window.start[i], window.count[i], window.step[i]);
        let moved = start
            .moves
            .map_or(0, |(position, by)| (plan.loops[position].steps - 1) * by);
        last += (start.at + moved) * pitch;
        open &= count == 1 || run == pitch && step == 1;
        if open {
            run *= count;
        } else {
            last += (count - 1) * step * pitch;
        }
        pitch *= dim.size;
    }
    (last, run)
}

/// Prices that agree to six decimals tie, whatever order their terms were added
/// in. Scaling a binary float by 1e6 before rounding can move it onto a tie, so
/// the integers are scaled. Integer prices dominate here.
fn price_key(value: f64) -> u64 {
    if value.fract() == 0.0 || value >= 8589934592.0 {
        return value.to_bits();
    }
    // Above 2^33, even half a unit in the sixth decimal place is
    // smaller than half an ulp. Below it the scaled integer fits in 53 bits.
    let bits = value.to_bits();
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    let shift = 1075 - (bits >> 52);
    if shift > 74 {
        return 0;
    }
    let scaled = mantissa as u128 * 1_000_000;
    let whole = scaled >> shift;
    let half = 1u128 << (shift - 1);
    let rounded = (scaled + half - 1 + (whole & 1)) >> shift;
    (rounded as f64 / 1_000_000.0).to_bits()
}

impl Load {
    fn new(requests: Vec<f64>) -> Self {
        let bits = |requests: &[f64]| {
            let bits = requests.iter().enumerate();
            bits.fold(0, |all, (at, &own)| all | u64::from(own > 0.) << at)
        };
        Self {
            busy: requests.chunks(u64::BITS as usize).map(bits).collect(),
            requests,
        }
    }

    /// What two that share banks ask for together.
    fn with(&self, other: &Self) -> Self {
        let requests = self.requests.iter().zip(&other.requests);
        let busy = self.busy.iter().zip(&other.busy);
        Self {
            requests: requests.map(|(x, y)| x + y).collect(),
            busy: busy.map(|(x, y)| x | y).collect(),
        }
    }

    /// The cycles that two lose in these phases if they share a bank, as a price that sorts.
    fn cost(&self, other: &Self, phases: &[(f64, i64)]) -> u64 {
        let mut lost = 0.0;
        for (word, (x, y)) in self.busy.iter().zip(&other.busy).enumerate() {
            // A phase in which only one of them asks for something costs nothing.
            let mut both = x & y;
            while both != 0 {
                let at = word * u64::BITS as usize + both.trailing_zeros() as usize;
                both &= both - 1;
                let (x, y, (floor, runs)) = (self.requests[at], other.requests[at], phases[at]);
                let extra = x + y - floor.max(x).max(y);
                if extra > 0. {
                    lost += runs as f64 * extra;
                }
            }
        }
        price_key(lost)
    }
}

/// Nonnegative binary64 prices sort like their bits. Lowering merges
/// always precede non-lowering ones. The final two indices break ties in
/// the same order as the original buffer list.
type Edge = (bool, u64, i64, i64, usize, usize);

/// Some buffers that share banks.
struct Group {
    bytes: i64,
    depth: i64,
    banks: i64,
    /// The longest read past the last slot of one.
    tail: i64,
    /// Of several buffers, what they ask for together.
    load: Option<Load>,
}

/// The groups that are left. One goes by the index of its first buffer.
struct Groups<'a> {
    asked: &'a Asked,
    slots: &'a [i64],
    width: i64,
    /// Whether the cycles that a merge loses count, or only the banks.
    is_priced: bool,
    /// Whether one with a single slot may join one with two if that takes more banks.
    deepening: bool,
    /// By buffer, the group that it is in.
    of: Vec<usize>,
    all: Vec<Group>,
    left: Vec<usize>,
}

impl Groups<'_> {
    /// A slot region holds the members side by side in whole banks. A read
    /// past a member's last slot can run on into the banks behind it.
    fn banks(&self, i: usize, j: usize) -> i64 {
        let (a, b) = (&self.all[i], &self.all[j]);
        let bytes = a.bytes + b.bytes;
        let region = ceil(bytes, self.width);
        let banks = a.depth.max(b.depth) * region;
        let tail = a.tail.max(b.tail);
        if tail == 0 || bytes + tail <= region * self.width {
            return banks;
        }
        let members = (0..self.of.len()).filter(|&id| [i, j].contains(&self.of[id]));
        let mut offset = 0;
        members.fold(banks, |banks, id| {
            offset += self.asked.sizes[id];
            let last = (self.slots[id] - 1) * region;
            banks.max(last + ceil(offset + self.asked.tails[id], self.width))
        })
    }

    /// What two groups lose if they share a bank.
    fn cost(&self, i: usize, j: usize) -> u64 {
        if !self.is_priced {
            return 0;
        }
        let load = |group: usize| self.all[group].load.as_ref();
        match (load(i), load(j)) {
            (None, None) => self.asked.costs[i * self.of.len() + j],
            (one, other) => {
                let one = one.unwrap_or(&self.asked.loads[i]);
                one.cost(other.unwrap_or(&self.asked.loads[j]), &self.asked.phases)
            }
        }
    }

    /// The merge of two groups, if it is better than the `best` so far.
    fn edge(&self, i: usize, j: usize, best: Option<&Edge>) -> Option<Edge> {
        let (a, b) = (&self.all[i], &self.all[j]);
        let need = self.banks(i, j);
        if !self.deepening
            && a.depth != b.depth
            && need > if a.depth > b.depth { a.banks } else { b.banks }
        {
            return None;
        }
        let lost = need - a.banks - b.banks;
        if best.is_some_and(|best| lost >= 0 && !best.0) {
            return None;
        }
        let edge = (lost >= 0, self.cost(i, j), lost, a.bytes + b.bytes, i, j);
        best.is_none_or(|best| edge < *best).then_some(edge)
    }

    /// The best merge of a group with a later one.
    fn best(&self, i: usize) -> Option<Edge> {
        let behind = self.left.partition_point(|&group| group <= i);
        let mut best = None;
        for &j in &self.left[behind..] {
            // Most are not better, and an edge is long to copy.
            if let Some(edge) = self.edge(i, j, best.as_ref()) {
                best = Some(edge);
            }
        }
        best
    }

    /// Has group `i` take the members of group `j`, which needs `lost` banks more.
    fn merge(&mut self, i: usize, j: usize, lost: i64) {
        let load = |group: usize| {
            let own = self.all[group].load.as_ref();
            own.unwrap_or(&self.asked.loads[group])
        };
        let (a, b) = (&self.all[i], &self.all[j]);
        self.all[i] = Group {
            bytes: a.bytes + b.bytes,
            depth: a.depth.max(b.depth),
            banks: a.banks + b.banks + lost,
            tail: a.tail.max(b.tail),
            load: self.is_priced.then(|| load(i).with(load(j))),
        };
        for group in self.of.iter_mut().filter(|group| **group == j) {
            *group = i;
        }
        self.left.retain(|&group| group != j);
    }

    /// Merges them until they fit, the merge that costs least first.
    fn solve(mut self, banks: i64) -> Option<Placement> {
        let all = || self.all.iter();
        let mut need: i64 = all().map(|group| group.banks).sum();
        // Merges can only increase the amount that needs two slots.
        // If it exceeds the free space above the first slot, no later
        // merge in this order can fit. Other merge orders still run.
        let base = all().map(|group| group.bytes).sum();
        let available = (banks - ceil(base, self.width)) * self.width;
        let doubled = all().filter(|group| group.depth > 1);
        let mut deep: i64 = doubled.map(|group| group.bytes).sum();
        // Each row keeps the cheapest merge with a later buffer.
        let mut best: Vec<_> = (0..self.all.len()).map(|i| self.best(i)).collect();
        while need > banks {
            let &(_, _, lost, _, i, j) = best.iter().flatten().min()?;
            need += lost;
            let (a, b) = (&self.all[i], &self.all[j]);
            if (a.depth > 1) != (b.depth > 1) {
                deep += if a.depth == 1 { a.bytes } else { b.bytes };
                if deep > available {
                    return None;
                }
            }
            self.merge(i, j, lost);
            if need <= banks {
                break;
            }
            // A row can gain only the merged group or lose its
            // previous minimum. Rescan only when that minimum changed.
            best[j] = None;
            for &k in self.left.iter().take_while(|&&k| k < j) {
                if k == i || best[k].is_some_and(|edge| edge.5 == i || edge.5 == j) {
                    best[k] = self.best(k);
                } else if k < i {
                    let edge = self.edge(k, i, best[k].as_ref());
                    best[k] = edge.or(best[k]);
                }
            }
        }
        let mut members = vec![vec![]; self.of.len()];
        for (id, &group) in self.of.iter().enumerate() {
            members[group].push(id);
        }
        members.retain(|members| !members.is_empty());
        Some(members)
    }
}

/// Whether buffers may fit on chip if enough of them can share banks.
pub(super) fn may_fit(
    slots: impl Iterator<Item = i64> + Clone,
    sizes: &[i64],
    tails: &[i64],
    h: &Hardware,
) -> bool {
    lacks(slots, sizes, tails, h) <= 0
}

/// How many bytes are too many for buffers with these slots, if enough of them can share
/// banks; below 0 what is left.
pub(super) fn lacks(
    slots: impl Iterator<Item = i64> + Clone,
    sizes: &[i64],
    tails: &[i64],
    h: &Hardware,
) -> i64 {
    let bytes: i64 = slots.clone().zip(sizes).map(|(n, size)| n * size).sum();
    let bank = h.bank_bytes;
    if bank == 0 {
        return bytes + tails.iter().sum::<i64>() - h.scratch;
    }
    // The second slots start on a bank of their own.
    let first = ceil(sizes.iter().sum(), bank) * bank;
    let doubled = slots.zip(sizes).filter(|&(n, _)| n > 1);
    let second: i64 = doubled.map(|(_, size)| size).sum();
    (bytes - h.scratch).max(first + second - h.banks * bank)
}

/// Whether any groups of buffers that `may_fit` have enough banks, without the reads past the
/// last slots.
///
/// No groups take fewer banks than two: all buffers with two slots, and with them some of the
/// others, for what is left of their last bank; and the rest.
pub(super) fn has_groups(
    slots: impl Iterator<Item = i64> + Clone,
    sizes: &[i64],
    h: &Hardware,
) -> bool {
    let bank = h.bank_bytes;
    let with = |count: i64| {
        let own = slots.clone().zip(sizes).filter(move |&(n, _)| n == count);
        own.map(|(_, &size)| size)
    };
    let (single, double): (i64, i64) = (with(1).sum(), with(2).sum());
    let region = ceil(double, bank);
    let left = region * bank - double;
    // What the banks beside the two regions cannot hold of the others.
    let over = single - (h.banks - 2 * region) * bank;
    if over <= 0 {
        return true;
    }
    // The sums of some of the others that fit in what is left.
    let mut sums = vec![0];
    for size in with(1) {
        for nth in 0..sums.len() {
            let sum = sums[nth] + size;
            if sum <= left && !sums.contains(&sum) {
                sums.push(sum);
            }
        }
    }
    sums.iter().any(|&sum| sum >= over)
}

/// The buffers that share banks, in groups, which are none in a build without
/// banks; None when the buffers do not fit. `ask` gives the place of the tile in
/// `solved`.
pub(super) fn place(
    slots: impl Iterator<Item = i64> + Clone,
    sizes: &[i64],
    tails: &[i64],
    h: &Hardware,
    ask: impl FnOnce(&mut Solved) -> usize,
    solved: &mut Solved,
) -> Option<Placement> {
    if !may_fit(slots.clone(), sizes, tails, h) {
        return None;
    }
    if h.bank_bytes == 0 {
        return Some(vec![]);
    }
    let alone = slots.clone().zip(sizes.iter().zip(tails));
    let alone = alone.map(|(n, (&size, &tail))| banks_alone(size, tail, n, h.bank_bytes));
    if alone.sum::<i64>() <= h.banks {
        return Some((0..sizes.len()).map(|id| vec![id]).collect());
    }
    if !has_groups(slots.clone(), sizes, h) {
        return None;
    }
    let tile = ask(solved);
    solved.asked[tile].place(slots.collect(), h)
}

/// Banks of a buffer in a group of its own, with the read past its last slot.
fn banks_alone(size: i64, tail: i64, slots: i64, bank: i64) -> i64 {
    let region = ceil(size, bank);
    (slots * region).max((slots - 1) * region + ceil(size + tail, bank))
}

impl Solved {
    /// The place of a tile whose buffers have these sizes and tails. The phases tell what
    /// sharing costs.
    pub fn tile(&mut self, sizes: &[i64], tails: &[i64], phases: &[&Phase]) -> usize {
        let numbers = std::iter::once(sizes.len() as i64);
        let numbers = numbers.chain(sizes.iter().chain(tails).copied());
        let own = phases.iter().flat_map(|phase| {
            let words = phase.words.iter().map(|words| words.to_bits());
            [phase.floor.to_bits(), phase.runs as u64]
                .into_iter()
                .chain(words)
        });
        let key: Vec<u64> = numbers.map(|number| number as u64).chain(own).collect();
        *self.known.entry(key).or_insert_with(|| {
            self.asked.push(Asked::new(sizes, tails, phases));
            self.asked.len() - 1
        })
    }
}

impl Asked {
    fn new(sizes: &[i64], tails: &[i64], phases: &[&Phase]) -> Self {
        let load = |id: usize| Load::new(phases.iter().map(|phase| phase.words[id]).collect());
        let loads: Vec<Load> = (0..sizes.len()).map(load).collect();
        let phases = phases.iter().map(|phase| (phase.floor, phase.runs));
        let phases: Vec<(f64, i64)> = phases.collect();
        let costs = loads.iter().enumerate().flat_map(|(nth, one)| {
            let phases = &phases;
            let others = loads.iter().enumerate();
            others.map(move |(other, load)| match nth < other {
                true => one.cost(load, phases),
                false => 0,
            })
        });
        Self {
            costs: costs.collect(),
            sizes: sizes.to_vec(),
            tails: tails.to_vec(),
            phases,
            loads,
            placements: HashMap::new(),
        }
    }

    /// Prefer a transfer-aware merge, then allow a capacity-only merge.
    fn place(&mut self, slots: Vec<i64>, h: &Hardware) -> Option<Placement> {
        if let Some(known) = self.placements.get(&slots) {
            return known.clone();
        }
        let mut orders = [(true, true), (true, false), (false, false)].into_iter();
        let found = orders.find_map(|(is_priced, deepening)| {
            let group = |id: usize| Group {
                bytes: self.sizes[id],
                depth: slots[id],
                banks: banks_alone(self.sizes[id], self.tails[id], slots[id], h.bank_bytes),
                tail: self.tails[id],
                load: None,
            };
            let groups = Groups {
                asked: self,
                slots: &slots,
                width: h.bank_bytes,
                is_priced,
                deepening,
                of: (0..slots.len()).collect(),
                all: (0..slots.len()).map(group).collect(),
                left: (0..slots.len()).collect(),
            };
            groups.solve(h.banks)
        });
        self.placements.insert(slots, found.clone());
        found
    }
}
