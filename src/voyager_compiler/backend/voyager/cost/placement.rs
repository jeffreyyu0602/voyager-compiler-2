//! Greedy scratchpad placement: the two groups of buffers that share banks at
//! the least cost are merged until all fit. A group goes by the index of its
//! first buffer, so a merge retires one index and changes only the edges of
//! the group that stays.

use super::{Hardware, Phase};
use crate::backend::voyager::hardware::{ceil, tensor_alloc_bytes};
use crate::codegen::ir::module::IdMap;
use crate::codegen::plan::{BufferId, Held, Padded, Plan, Tile, Window};
type Placement = Vec<Vec<BufferId>>;

/// The groups that were found for the tiles of a kernel. Many tiles ask for the same: those
/// that have as many elements in other dims, and the same tile with one step in flight and
/// with two.
#[derive(Default)]
pub struct Solved {
    /// By all that the groups follow from: how many buffers, their slots, sizes and tails, and
    /// what each phase asks of them, as bits.
    known: IdMap<Vec<u64>, Option<Placement>>,
}

#[derive(Clone)]
struct Group {
    members: Vec<BufferId>,
    bytes: i64,
    depth: i64,
    banks: i64,
    loads: Vec<f64>,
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

/// Nonnegative binary64 prices sort like their bits. Lowering merges
/// always precede non-lowering ones. The final two indices break ties in
/// the same order as the original buffer list.
type Edge = (bool, u64, i64, i64, usize, usize);
struct Problem<'a> {
    phases: &'a [&'a Phase],
    width: i64,
    deepening: bool,
    /// The buffers, each in a group of its own.
    buffers: &'a [Group],
    /// How far each is read past its last slot.
    tails: Option<&'a [i64]>,
}

impl Problem<'_> {
    /// A slot region holds the members side by side in whole banks. A read
    /// past a member's last slot can run on into the banks behind it.
    fn banks(&self, a: &Group, b: &Group) -> i64 {
        let region = ceil(a.bytes + b.bytes, self.width);
        let banks = a.depth.max(b.depth) * region;
        let Some(tails) = self.tails else {
            return banks;
        };
        // Both lists are sorted.
        let (mut a, mut b) = (a.members.iter().peekable(), b.members.iter().peekable());
        let members = std::iter::from_fn(|| match (a.peek(), b.peek()) {
            (Some(x), Some(y)) if x > y => b.next(),
            (None, _) => b.next(),
            _ => a.next(),
        });
        let mut offset = 0;
        members.fold(banks, |banks, &i| {
            offset += self.buffers[i].bytes;
            let last = (self.buffers[i].depth - 1) * region;
            banks.max(last + ceil(offset + tails[i], self.width))
        })
    }

    /// The merge of two groups, if it is better than the `best` so far.
    fn edge(&self, groups: &[Group], i: usize, j: usize, best: Option<Edge>) -> Option<Edge> {
        let (a, b) = (&groups[i], &groups[j]);
        let bytes = a.bytes + b.bytes;
        let need = self.banks(a, b);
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
        let mut add = 0.0;
        for ((&x, &y), phase) in a.loads.iter().zip(&b.loads).zip(self.phases) {
            let extra = x + y - phase.floor.max(x).max(y);
            if extra > 0. {
                add += phase.runs as f64 * extra;
            }
        }
        let edge = (lost >= 0, price_key(add), lost, bytes, i, j);
        Some(edge).filter(|edge| best.is_none_or(|best| *edge < best))
    }

    fn best(&self, groups: &[Group], i: usize) -> Option<Edge> {
        let others = (i + 1..groups.len()).filter(|&j| !groups[j].members.is_empty());
        others.fold(None, |best, j| self.edge(groups, i, j, best).or(best))
    }

    fn solve(&self, mut need: i64, banks: i64) -> Option<Placement> {
        let initial = self.buffers;
        // Merges can only increase the amount that needs two slots.
        // If it exceeds the free space above the first slot, no later
        // merge in this order can fit. Other merge orders still run.
        let base: i64 = initial.iter().map(|g| g.bytes).sum();
        let available = (banks - (base + self.width - 1) / self.width) * self.width;
        let mut deep: i64 = initial
            .iter()
            .filter(|g| g.depth > 1)
            .map(|g| g.bytes)
            .sum();
        let mut groups = initial.to_vec();
        // Each row keeps the cheapest merge with a later buffer.
        let mut best: Vec<_> = (0..groups.len()).map(|i| self.best(&groups, i)).collect();
        while need > banks {
            let &(_, _, lost, bytes, i, j) = best.iter().flatten().min()?;

            need += lost;
            let (left, right) = groups.split_at_mut(j);
            let (a, b) = (&mut left[i], &mut right[0]);
            if (a.depth > 1) != (b.depth > 1) {
                deep += if a.depth == 1 { a.bytes } else { b.bytes };
                if deep > available {
                    return None;
                }
            }
            a.banks += b.banks + lost;
            a.members.append(&mut b.members);
            a.members.sort_unstable();
            a.depth = a.depth.max(b.depth);
            a.bytes = bytes;

            if need <= banks {
                break;
            }
            for (x, y) in a.loads.iter_mut().zip(&b.loads) {
                *x += y;
            }
            // A row can gain only the merged group or lose its
            // previous minimum. Rescan only when that minimum changed.
            best[j] = None;
            for k in 0..j {
                if groups[k].members.is_empty() {
                    continue;
                }
                if k == i || best[k].is_some_and(|edge| edge.5 == i || edge.5 == j) {
                    best[k] = self.best(&groups, k);
                } else if k < i {
                    best[k] = self.edge(&groups, k, i, best[k]).or(best[k]);
                }
            }
        }
        Some(
            groups
                .into_iter()
                .filter(|g| !g.members.is_empty())
                .map(|g| g.members)
                .collect(),
        )
    }
}

/// Whether buffers fit on chip, as far as their sizes tell.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Room {
    None,
    /// If enough of them can share banks.
    Shared,
    /// Each in banks of its own; without banks, side by side.
    Apart,
}
impl Room {
    pub fn of(
        slots: impl Iterator<Item = i64> + Clone,
        sizes: &[i64],
        tails: &[i64],
        h: &Hardware,
    ) -> Self {
        let bytes: i64 = slots.clone().zip(sizes).map(|(n, size)| n * size).sum();
        let bank = h.bank_bytes;
        if bank == 0 {
            let fits = bytes + tails.iter().sum::<i64>() <= h.scratch;
            return if fits { Self::Apart } else { Self::None };
        }
        // The second slots start on a bank of their own.
        let first = ceil(sizes.iter().sum(), bank) * bank;
        let doubled = slots.clone().zip(sizes).filter(|&(n, _)| n > 1);
        let second: i64 = doubled.map(|(_, size)| size).sum();
        if bytes > h.scratch || first + second > h.banks * bank {
            return Self::None;
        }
        let alone = slots.zip(sizes.iter().zip(tails));
        let alone = alone.map(|(n, (&size, &tail))| banks_alone(size, tail, n, bank));
        if alone.sum::<i64>() <= h.banks {
            Self::Apart
        } else {
            Self::Shared
        }
    }
}

/// The buffers that share banks, in groups, which are none in a build without
/// banks; None when the buffers do not fit. The phases tell what sharing costs.
pub(super) fn place<'a>(
    slots: impl Iterator<Item = i64> + Clone,
    sizes: &[i64],
    tails: &[i64],
    h: &Hardware,
    phases: impl FnOnce() -> Vec<&'a Phase>,
    solved: &mut Solved,
) -> Option<Placement> {
    match Room::of(slots.clone(), sizes, tails, h) {
        Room::None => None,
        Room::Apart if h.bank_bytes == 0 => Some(vec![]),
        Room::Apart => Some((0..sizes.len()).map(|i| vec![i]).collect()),
        Room::Shared => solved.group(slots, sizes, tails, &phases(), h),
    }
}

/// Banks of a buffer in a group of its own, with the read past its last slot.
fn banks_alone(size: i64, tail: i64, slots: i64, bank: i64) -> i64 {
    let region = ceil(size, bank);
    (slots * region).max((slots - 1) * region + ceil(size + tail, bank))
}

impl Solved {
    fn group(
        &mut self,
        slots: impl Iterator<Item = i64> + Clone,
        sizes: &[i64],
        tails: &[i64],
        phases: &[&Phase],
        h: &Hardware,
    ) -> Option<Placement> {
        let count = std::iter::once(sizes.len() as i64);
        let buffers = count.chain(slots.clone());
        let buffers = buffers.chain(sizes.iter().chain(tails).copied());
        let asked = phases.iter().flat_map(|phase| {
            let words = phase.words.iter().map(|words| words.to_bits());
            [phase.floor.to_bits(), phase.runs as u64]
                .into_iter()
                .chain(words)
        });
        let key: Vec<u64> = buffers.map(|number| number as u64).chain(asked).collect();
        if let Some(known) = self.known.get(&key) {
            return known.clone();
        }
        let groups = group(slots, sizes, tails, phases, h);
        self.known.insert(key, groups.clone());
        groups
    }
}

/// Prefer a transfer-aware merge, then allow a capacity-only merge.
fn group(
    slots: impl Iterator<Item = i64>,
    sizes: &[i64],
    tails: &[i64],
    phases: &[&Phase],
    h: &Hardware,
) -> Option<Placement> {
    let buffers = groups(slots, sizes, tails, phases, h);
    let mut orders = [(phases, true), (phases, false), (&[][..], false)].into_iter();
    orders.find_map(|(phases, deepening)| merged(&buffers, tails, phases, deepening, h))
}

/// Each buffer in a group of its own.
fn groups(
    slots: impl Iterator<Item = i64>,
    sizes: &[i64],
    tails: &[i64],
    phases: &[&Phase],
    h: &Hardware,
) -> Vec<Group> {
    slots
        .enumerate()
        .map(|(i, depth)| Group {
            members: vec![i],
            bytes: sizes[i],
            depth,
            banks: banks_alone(sizes[i], tails[i], depth, h.bank_bytes),
            loads: phases.iter().map(|p| p.words[i]).collect(),
        })
        .collect()
}

/// Merges the groups until they fit, the merge that costs least in these phases
/// first.
fn merged(
    buffers: &[Group],
    tails: &[i64],
    phases: &[&Phase],
    deepening: bool,
    h: &Hardware,
) -> Option<Placement> {
    let problem = Problem {
        phases,
        width: h.bank_bytes,
        deepening,
        buffers,
        tails: tails.iter().any(|&n| n > 0).then_some(tails),
    };
    problem.solve(buffers.iter().map(|b| b.banks).sum(), h.banks)
}
