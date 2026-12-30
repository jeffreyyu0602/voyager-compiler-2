//! Who does each move: a load, a store or the CPU (rules 1.8 to 1.13).
use super::choose::Rule;
use super::groups::{Group, Groups, KernelId};
use super::price::{Change, Prices};
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use crate::codegen::plan::Cost;
use std::collections::{BTreeMap, BTreeSet};

/// The share of its kernels' cost that a move has to save ahead of the merges: each of these
/// changes the tile, and with it what a small gain was worth.
const SAVED_AHEAD: f64 = 0.01;

/// When the moves are decided (1.9).
#[derive(Clone, Copy, PartialEq)]
pub enum Stage {
    AheadOfMerges,
    AfterMerges,
}

/// Decides for each move who does it: the loads of its readers, the store of the kernel that
/// computes the value, or the CPU.
pub fn decide<'a>(mut groups: Groups<'a>, prices: &Prices, stage: Stage) -> Groups<'a> {
    groups.put_in_order();
    let mut taker = Taker {
        groups,
        prices,
        stage,
    };
    if stage == Stage::AfterMerges {
        taker.give_all_back();
    }
    // Twice: once a store has some slices of a value, the others may pay, too.
    taker.choose_sides();
    taker.choose_sides();
    taker.load_all();
    taker.load_cats();
    taker.load_all();
    taker.store_the_rest();
    taker.groups
}

struct Taker<'a, 'p> {
    groups: Groups<'a>,
    prices: &'p Prices<'p>,
    stage: Stage,
}

impl<'a, 'p> Taker<'a, 'p> {
    /// These kernels, each with these ops instead of its own.
    fn change(&self, kernels: &[KernelId], put: Vec<Group>) -> Change<'a> {
        Change::new(&self.groups, kernels, put)
    }
    fn own_with(&self, kernel: KernelId, moves: &[OpId]) -> Group {
        [&self.groups.group(kernel)[..], moves].concat()
    }
    /// Leaves each kernel the ops it computes, the moves between them, and its slices of what is
    /// stored joined (1.1). A move that one kernel has to keep stays with all that have it: else
    /// that one would store it for the others.
    fn give_all_back(&mut self) {
        let kernels = self.groups.kernels().into_iter();
        let between = kernels.flat_map(|kernel| {
            let own = self.groups.group(kernel).iter().copied();
            let windows = own.clone().filter(|&op| self.groups.is_window(op));
            let computed: Vec<OpId> = own.filter(|&op| !self.groups.is_move(op)).collect();
            let between = self.groups.linked(&computed);
            windows.chain(between).collect::<Vec<_>>()
        });
        let mut kept: BTreeSet<OpId> = between.collect();
        loop {
            // Asked once all have given back: where the values of a kernel lie, and with it whether
            // it has a plan, depends on the moves of the others, too.
            let less = self.with_only(&kept);
            let kernels = less.groups.kernels();
            let asked: Vec<_> = kernels.iter().map(|&one| (&less.groups, one)).collect();
            let answers = self.prices.of_all(&asked).into_iter().zip(&kernels);
            let stuck = answers.filter(|(answer, _)| answer.is_err());
            let known = kept.len();
            kept.extend(stuck.flat_map(|(_, &kernel)| moves_at(&less.groups, kernel)));
            if kept.len() == known {
                self.make(less);
                break;
            }
        }
        self.groups.put_in_order();
    }
    /// All kernels with those of their ops that are among `kept`. One that would have none, or
    /// that is fixed, stays as it is.
    fn with_only(&self, kept: &BTreeSet<OpId>) -> Change<'a> {
        let (mut gone, mut put) = (vec![], vec![]);
        for kernel in self.groups.kernels() {
            let own = self.groups.group(kernel);
            let left = own.iter().copied().filter(|op| kept.contains(op));
            let left: Group = left.collect();
            if !left.is_empty() && left.len() < own.len() && !self.groups.is_fixed(kernel) {
                gone.push(kernel);
                put.push(left);
            }
        }
        self.change(&gone, put)
    }

    /// Makes the best change, against leaving everything as it is; of equal ones the last.
    /// Returns whether there was one. A kernel that is fixed takes part in none.
    fn make_best(&mut self, mut changes: Vec<Change<'a>>) -> bool {
        changes.retain(|change| !change.gone.iter().any(|&one| self.groups.is_fixed(one)));
        changes.push(Change::none(&self.groups));
        let now = changes.len() - 1;
        let best = match self.prices.rule {
            Rule::First => self.prices.best(&changes).unwrap_or(now),
            Rule::Price => {
                let costs = self.prices.costs(&changes);
                let better = |best, nth| match self.pays(costs[nth], costs[best]) {
                    true => nth,
                    false => best,
                };
                (0..now).rev().fold(now, better)
            }
        };
        if best < now {
            self.make(changes.swap_remove(best));
        }
        best < now
    }
    /// Whether an option that costs `one` pays against `than`, the CPU's copy or the best option
    /// so far: at all, and ahead of the merges by enough.
    fn pays(&self, one: Option<Cost>, than: Option<Cost>) -> bool {
        let (Some(one), Some(than)) = (one, than) else {
            return one.is_some();
        };
        let bytes_a_cycle = self.prices.bytes_a_cycle;
        let sum = |cost: Cost| cost.cycles as f64 * bytes_a_cycle + cost.dram_bytes as f64;
        match self.stage {
            Stage::AheadOfMerges => sum(one) <= sum(than) * (1.0 - SAVED_AHEAD),
            Stage::AfterMerges => one.compare(&than, bytes_a_cycle).is_lt(),
        }
    }
    /// Whether the store does a move better than the loads, or as well if several kernels read
    /// the value. Ahead of the merges it has to save traffic, as time changes with the tile.
    fn is_for_store(&self, stored: Option<Cost>, loaded: Option<Cost>, is_shared: bool) -> bool {
        let (Some(stored), Some(loaded)) = (stored, loaded) else {
            return stored.is_some();
        };
        let order = stored.compare(&loaded, self.prices.bytes_a_cycle);
        let most = loaded.dram_bytes as f64 * (1.0 - SAVED_AHEAD);
        let saves = self.stage == Stage::AfterMerges || stored.dram_bytes as f64 <= most;
        order.is_lt() && saves || is_shared && order.is_le()
    }
    fn make(&mut self, change: Change<'a>) {
        self.groups = change.groups;
        if change.gone.len() > 1 {
            // One may wait for another now, which a move in one kernel never causes.
            self.groups.put_in_order();
        }
    }

    /// Who does a move for all its readers: their loads, the store, or the CPU (1.8).
    fn choose_sides(&mut self) {
        for op in self.moves() {
            let together = self.together(op);
            if together[0] != op {
                continue;
            }
            let result = |op: OpId| self.groups.program[op].results[0];
            let chains: Vec<Vec<OpId>> =
                together.iter().map(|&op| self.chain(result(op))).collect();
            let mut loads: BTreeMap<KernelId, Vec<OpId>> = BTreeMap::new();
            let mut left: BTreeMap<KernelId, Vec<OpId>> = BTreeMap::new();
            for (&op, chain) in together.iter().zip(&chains) {
                for (reader, way) in self.ways(op) {
                    loads
                        .entry(reader)
                        .or_default()
                        .extend([&way[..], chain].concat());
                    // Behind a store the CPU can join the parts: the cat is asked on its own (1.12).
                    let is_cat = |op: &OpId| self.groups.program[*op].target == ops::CAT;
                    let way = if way.iter().any(is_cat) { vec![] } else { way };
                    left.entry(reader).or_default().extend(way);
                }
            }
            if chains[0].is_empty() || loads.is_empty() {
                continue;
            }
            let maker = self.stores(&chains[0]);
            let maker = maker.filter(|maker| !loads.contains_key(maker));
            let kernels: Vec<KernelId> = loads.keys().copied().chain(maker).collect();
            let loaded = loads
                .iter()
                .map(|(&reader, moves)| self.own_with(reader, moves));
            let loaded = loaded.chain(maker.map(|maker| self.own_with(maker, &[])));
            let loaded = self.change(&kernels, loaded.collect());
            let Some(maker) = maker else {
                // No store can do it. A copy of the CPU is only saved if all loads do.
                self.make_best(vec![loaded]);
                continue;
            };
            let moved = chains.concat();
            let stored = left.iter().map(|(&reader, way)| {
                let group = self.own_with(reader, way).into_iter();
                group.filter(|op| !moved.contains(op)).collect()
            });
            let stored = stored.chain([self.own_with(maker, &moved)]).collect();
            let changes = [self.change(&kernels, stored), loaded];
            let first = *chains[0].last().expect("a move");
            let value = self.groups.program[first].all_input_values()[0];
            let is_shared = self.kernels_behind(value).len() > 1;
            let is_hosted = moved.iter().any(|&op| self.groups.is_hosted(op));
            self.make_side(changes, is_shared, is_hosted);
        }
    }

    /// A move, or all slices of a value if nothing else reads it outside of its kernel: a store
    /// of one of them alone would write the whole value, too.
    fn together(&self, op: OpId) -> Vec<OpId> {
        let is_slice = |&op: &OpId| matches!(self.groups.move_of(op), Some(Move::Slice { .. }));
        let value = self.groups.program[op].all_input_values()[0];
        let maker = self
            .groups
            .maker(value)
            .map(|maker| self.groups.holders(maker));
        let makers: Vec<KernelId> = maker.into_iter().flatten().copied().collect();
        let is_outside = |&op: &OpId| {
            let mut holders = self.groups.holders(op).iter();
            self.groups.is_hosted(op) || holders.any(|kernel| !makers.contains(kernel))
        };
        let readers = self.groups.readers(value).iter().copied();
        let readers: Vec<OpId> = readers.filter(is_outside).collect();
        match readers.contains(&op) && readers.iter().all(is_slice) {
            true => readers,
            false => vec![op],
        }
    }

    /// The kernels that read a value, also moved, whoever does the moves.
    fn kernels_behind(&self, value: ValueId) -> BTreeSet<KernelId> {
        let readers = self.groups.readers(value).iter();
        let behind = readers.flat_map(|&reader| match self.groups.is_move(reader) {
            true => self.kernels_behind(self.groups.program[reader].results[0]),
            false => self.groups.holders(reader).iter().copied().collect(),
        });
        behind.collect()
    }

    /// The loads do a move, unless the store is better, or costs no more and several kernels
    /// read the value. What the CPU does now it keeps unless that side is better.
    fn make_side(&mut self, changes: [Change<'a>; 2], is_shared: bool, is_hosted: bool) {
        if self.prices.rule == Rule::First {
            self.make_best(changes.into());
            return;
        }
        let mut gone = changes[0].gone.iter();
        if gone.any(|&one| self.groups.is_fixed(one)) {
            return;
        }
        let [stored, loaded] = changes;
        let ways = [stored, loaded, Change::none(&self.groups)];
        let costs = self.prices.costs(&ways);
        let is_by_store = self.is_for_store(costs[0], costs[1], is_shared);
        let side = usize::from(!is_by_store);
        let is_made = match is_hosted {
            true => self.pays(costs[side], costs[2]),
            false => costs[side].is_some(),
        };
        let [stored, loaded, _] = ways;
        if is_made {
            self.make(if is_by_store { stored } else { loaded });
        }
    }

    /// Each load takes what is ahead of its kernel: all at once, as the two weights of a joined
    /// linear, or the longest chain that it can ahead of each value.
    fn load_all(&mut self) {
        let mut open: Vec<KernelId> = self.groups.kernels();
        open.reverse();
        while let Some(kernel) = open.pop() {
            let reads = self.groups.reads(kernel);
            let chains = reads.iter().map(|&value| self.chain(value));
            let chains: Vec<Vec<OpId>> = chains.filter(|chain| !chain.is_empty()).collect();
            let all: BTreeSet<OpId> = chains.concat().into_iter().collect();
            let all: Vec<OpId> = all.into_iter().collect();
            let mut tried = match chains.len() {
                0 => continue,
                1 => vec![],
                _ => vec![all],
            };
            for mut chain in chains {
                while !chain.is_empty() {
                    tried.push(chain.clone());
                    chain.pop();
                }
            }
            let taken = tried
                .into_iter()
                .find_map(|chain| self.load(kernel, &chain));
            open.extend(taken);
        }
    }

    /// Has a kernel load some moves if that is better. Gives the kernel that it is then.
    fn load(&mut self, kernel: KernelId, chain: &[OpId]) -> Option<KernelId> {
        let change = self.change(&[kernel], vec![self.own_with(kernel, chain)]);
        let new = change.new[0];
        self.make_best(vec![change]).then_some(new)
    }

    /// A move with those that make what it reads.
    fn moves_to(&self, op: OpId) -> Vec<OpId> {
        let read = self.groups.program[op].all_input_values().into_iter();
        let ahead = read.filter_map(|value| self.groups.maker(value));
        let ahead = ahead.filter(|&op| self.groups.is_move(op));
        let ahead = ahead.flat_map(|op| self.moves_to(op));
        ahead.chain([op]).collect()
    }

    /// All kernels that read a cat take it, or the first that can stores the
    /// joined value for the others (1.12). Loads that have it already are asked again.
    fn load_cats(&mut self) {
        for cat in self.moves() {
            let is_cat = self.groups.program[cat].target == ops::CAT;
            let ways = self.ways(cat);
            let joined = self.groups.program[cat].results[0];
            let mut holders = self.groups.holders(cat).iter();
            let is_stored = holders.any(|&kernel| self.groups.gives(kernel).contains(&joined));
            if !is_cat || is_stored || ways.is_empty() {
                continue;
            }
            let kernels: Vec<KernelId> = ways.iter().map(|&(reader, _)| reader).collect();
            let with = |(reader, way): &(KernelId, Vec<OpId>)| {
                self.own_with(*reader, &[&way[..], &[cat]].concat())
            };
            let ahead = self.moves_to(cat);
            let mut put = vec![ways.iter().map(with).collect::<Vec<_>>()];
            for first in ways.iter().filter(|_| ways.len() > 1) {
                let others = |way: &(KernelId, Vec<OpId>)| match way == first {
                    true => with(way),
                    false => {
                        let own = self.own_with(way.0, &way.1).into_iter();
                        own.filter(|op| !ahead.contains(op)).collect()
                    }
                };
                put.push(ways.iter().map(others).collect());
            }
            let changes = put.into_iter().map(|put| self.change(&kernels, put));
            self.make_best(changes.collect());
        }
    }

    /// The store of a kernel takes the longest chain behind it that no load took, if it can.
    fn store_the_rest(&mut self) {
        // The last move of a chain asks for those ahead of it too.
        for op in self.moves().into_iter().rev() {
            if !self.groups.is_hosted(op) {
                continue;
            }
            let chain = self.chain(self.groups.program[op].results[0]);
            if let Some(maker) = self.stores(&chain) {
                let change = self.change(&[maker], vec![self.own_with(maker, &chain)]);
                self.make_best(vec![change]);
            }
        }
    }

    /// The moves that the kernels do, and those of the CPU around them, first to last.
    fn moves(&self) -> Vec<OpId> {
        let kernels = self.groups.kernels().into_iter();
        let moves = kernels.flat_map(|kernel| moves_at(&self.groups, kernel));
        let moves: BTreeSet<OpId> = moves.collect();
        let mut moves: Vec<OpId> = moves.into_iter().collect();
        moves.sort_unstable_by_key(|&op| self.groups.place(op));
        moves
    }

    /// The moves that make a value, the last one first, up to a cat or to what a kernel
    /// or an op on the CPU gives.
    fn chain(&self, value: ValueId) -> Vec<OpId> {
        let mut chain = self.groups.moves_ahead(value);
        let is_cat = |&op: &OpId| self.groups.program[op].target == ops::CAT;
        chain.truncate(chain.iter().position(is_cat).unwrap_or(chain.len()));
        chain
    }

    /// The kernel whose store can do a chain: it computes what the chain starts from.
    fn stores(&self, chain: &[OpId]) -> Option<KernelId> {
        let first = self.groups.program[*chain.last()?].all_input_values()[0];
        let storable = chain.iter().all(|&op| {
            matches!(
                self.groups.move_of(op),
                Some(Move::Slice { .. } | Move::Permute(_))
            )
        });
        let maker = self.groups.maker(first).filter(|_| storable)?;
        self.groups.makes(maker)
    }

    /// The kernels that read what a move gives, each with the moves of the CPU on the
    /// way to it.
    fn ways(&self, op: OpId) -> Vec<(KernelId, Vec<OpId>)> {
        let mut ways: Vec<(KernelId, Vec<OpId>)> = vec![];
        let mut add = |kernel: KernelId, way: &[OpId]| match ways
            .iter_mut()
            .find(|(other, _)| *other == kernel)
        {
            Some((_, known)) => known.extend(way),
            None => ways.push((kernel, way.to_vec())),
        };
        for &reader in self.groups.readers(self.groups.program[op].results[0]) {
            for &kernel in self.groups.holders(reader) {
                add(kernel, &[]);
            }
            if self.groups.is_move(reader) && self.groups.is_hosted(reader) {
                for (kernel, mut way) in self.ways(reader) {
                    way.push(reader);
                    add(kernel, &way);
                }
            }
        }
        ways
    }
}

/// The moves that a kernel does, and those of the CPU around it.
fn moves_at(groups: &Groups, kernel: KernelId) -> Vec<OpId> {
    let held = groups.group(kernel).iter().copied();
    let held = held.filter(|&op| groups.is_move(op));
    let ahead = groups.reads(kernel).into_iter();
    let ahead = ahead.flat_map(|value| groups.moves_ahead(value));
    let behind = groups.gives(kernel).into_iter();
    let behind = behind.flat_map(|value| groups.copies_behind(value));
    held.chain(ahead).chain(behind).collect()
}
