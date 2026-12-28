//! Which moves the loads and stores of the kernels do (rules 1.8 to 1.15).
use super::groups::{Group, Groups, KernelId};
use super::price::{Change, Prices};
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use std::collections::BTreeSet;

/// Offers moves to some kernels: they get those that pay, each time against the same
/// kernels without them plus the CPU's copies.
///
/// Gives all kernels after it, and those that these have become.
pub fn take<'a>(
    groups: Groups<'a>,
    kernels: &[KernelId],
    prices: &Prices,
) -> (Groups<'a>, BTreeSet<KernelId>) {
    let mut taker = Taker {
        groups,
        kernels: kernels.iter().copied().collect(),
        prices,
    };
    taker.store_shared();
    taker.load_all();
    taker.load_cats();
    taker.load_all();
    taker.store_the_rest();
    taker.store_slices();
    (taker.groups, taker.kernels)
}

struct Taker<'a, 'p> {
    groups: Groups<'a>,
    /// Those that are offered moves.
    kernels: BTreeSet<KernelId>,
    prices: &'p Prices<'p>,
}

impl<'a> Taker<'a, '_> {
    /// These kernels, each with these ops instead of its own.
    fn change(&self, kernels: &[KernelId], put: Vec<Group>) -> Change<'a> {
        Change::new(&self.groups, kernels, put)
    }
    fn own_with(&self, kernel: KernelId, moves: &[OpId]) -> Group {
        [&self.groups.group(kernel)[..], moves].concat()
    }

    /// Makes the best change, against leaving everything as it is. Returns whether
    /// there was one. A kernel that is fixed takes part in none.
    fn make_best(&mut self, mut changes: Vec<Change<'a>>, waiting: &BTreeSet<KernelId>) -> bool {
        changes.retain(|change| !change.gone.iter().any(|&one| self.groups.is_fixed(one)));
        changes.push(Change::none(&self.groups));
        match self.prices.best(&changes, waiting) {
            Some(best) if best + 1 < changes.len() => {
                let change = changes.swap_remove(best);
                for (old, &new) in change.gone.iter().zip(&change.new) {
                    if self.kernels.remove(old) {
                        self.kernels.insert(new);
                    }
                }
                self.groups = change.groups;
                if change.gone.len() > 1 {
                    // One may wait for another now, which a move in one kernel never causes.
                    self.groups.put_in_order();
                }
                true
            }
            _ => false,
        }
    }

    /// 1.14: what several readers want moved alike, the CPU too, is stored so by the
    /// kernel that computes it, if that is cheaper than a move in the load of each.
    fn store_shared(&mut self) {
        for op in self.moves() {
            let moved = self.groups.program[op].results[0];
            let (chain, ways) = (self.chain(moved), self.ways(op));
            let several = ways.len() > 1 || ways.len() == 1 && self.groups.is_read_by_cpu(moved);
            let maker = self.stores(&chain).filter(|_| several);
            let Some(maker) = maker.filter(|maker| ways.iter().all(|(reader, _)| reader != maker))
            else {
                continue;
            };
            let kernels: Vec<KernelId> = ways.iter().map(|&(reader, _)| reader).collect();
            let kernels = [&kernels[..], &[maker]].concat();
            let loaded = ways
                .iter()
                .map(|(reader, way)| self.own_with(*reader, &[&way[..], &chain].concat()));
            let loaded = loaded.chain([self.own_with(maker, &[])]).collect();
            let stored = ways.iter().map(|(reader, way)| {
                let mut group = self.own_with(*reader, way);
                group.retain(|op| !chain.contains(op));
                group
            });
            let stored = stored.chain([self.own_with(maker, &chain)]).collect();
            let changes = [stored, loaded].map(|put| self.change(&kernels, put));
            self.make_best(changes.into(), &BTreeSet::new());
        }
    }

    /// 1.8: each load takes the longest chain ahead of it that pays.
    fn load_all(&mut self) {
        let mut open: Vec<KernelId> = self.groups.kernels();
        open.retain(|kernel| self.kernels.contains(kernel));
        open.reverse();
        while let Some(kernel) = open.pop() {
            let waiting = open.iter().copied().collect();
            let reads = self.groups.reads(kernel).into_iter();
            let changed = reads
                .filter_map(|value| self.load(kernel, value, &waiting))
                .next();
            open.extend(changed);
        }
    }

    /// Has a kernel load a chain that ends in `value`. Gives the kernel that it is then.
    fn load(
        &mut self,
        kernel: KernelId,
        value: ValueId,
        waiting: &BTreeSet<KernelId>,
    ) -> Option<KernelId> {
        let mut chain = self.chain(value);
        while !chain.is_empty() {
            let change = self.change(&[kernel], vec![self.own_with(kernel, &chain)]);
            let new = change.new[0];
            if self.make_best(vec![change], waiting) {
                return Some(new);
            }
            chain.pop();
        }
        None
    }

    /// 1.12: all kernels that read a cat take it, or the first that can stores the
    /// joined value for the others.
    fn load_cats(&mut self) {
        for cat in self.moves() {
            let is_cat = self.groups.program[cat].target == ops::CAT;
            let ways = self.ways(cat);
            if !is_cat || self.groups.makes(cat).is_some() || ways.is_empty() {
                continue;
            }
            let kernels: Vec<KernelId> = ways.iter().map(|&(reader, _)| reader).collect();
            let with = |(reader, way): &(KernelId, Vec<OpId>)| {
                self.own_with(*reader, &[&way[..], &[cat]].concat())
            };
            let mut put = vec![ways.iter().map(with).collect::<Vec<_>>()];
            for first in ways.iter().filter(|_| ways.len() > 1) {
                let others = |way: &(KernelId, Vec<OpId>)| match way == first {
                    true => with(way),
                    false => self.own_with(way.0, &way.1),
                };
                put.push(ways.iter().map(others).collect());
            }
            let changes = put.into_iter().map(|put| self.change(&kernels, put));
            self.make_best(changes.collect(), &BTreeSet::new());
        }
    }

    /// 1.13: the store of a kernel takes the longest chain behind it that no load took,
    /// if it pays.
    fn store_the_rest(&mut self) {
        // The last move of a chain asks for those ahead of it too.
        for op in self.moves().into_iter().rev() {
            if !self.groups.is_hosted(op) {
                continue;
            }
            let chain = self.chain(self.groups.program[op].results[0]);
            if let Some(maker) = self.stores(&chain) {
                let change = self.change(&[maker], vec![self.own_with(maker, &chain)]);
                self.make_best(vec![change], &BTreeSet::new());
            }
        }
    }

    /// 1.15: of a value that only slices are read of, only these are stored.
    fn store_slices(&mut self) {
        let kernels = self.kernels.iter();
        let given: Vec<_> = kernels
            .flat_map(|&kernel| self.groups.gives(kernel))
            .collect();
        for value in given {
            let slices = self.groups.readers(value).to_vec();
            let is_slice = |&op: &OpId| matches!(self.groups.move_of(op), Some(Move::Slice { .. }));
            let maker = self.groups.maker(value);
            let maker = maker.and_then(|maker| self.groups.makes(maker));
            let Some(maker) = maker.filter(|_| slices.iter().all(is_slice)) else {
                continue;
            };
            let holders = slices.iter().flat_map(|&op| self.groups.holders(op));
            let kernels: BTreeSet<KernelId> = holders.copied().chain([maker]).collect();
            let kernels: Vec<KernelId> = kernels.into_iter().collect();
            let stored = |&kernel: &KernelId| match kernel == maker {
                true => self.own_with(kernel, &slices),
                false => {
                    let mut group = self.own_with(kernel, &[]);
                    group.retain(|op| !slices.contains(op));
                    group
                }
            };
            let change = self.change(&kernels, kernels.iter().map(stored).collect());
            self.make_best(vec![change], &BTreeSet::new());
        }
    }

    /// The moves that the kernels do, and those of the CPU around them, first to last.
    fn moves(&self) -> Vec<OpId> {
        let mut moves = BTreeSet::new();
        for &kernel in &self.kernels {
            let held = self.groups.group(kernel).iter().copied();
            moves.extend(held.filter(|&op| self.groups.is_move(op)));
            for value in self.groups.reads(kernel) {
                moves.extend(self.groups.moves_ahead(value));
            }
            for value in self.groups.gives(kernel) {
                moves.extend(self.groups.copies_behind(value));
            }
        }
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
