//! Chooses the kernels of a program all at once: `ways` lists those that it could have, and
//! `cover` takes the best of them together.
use super::cover::{best, outlook, Budget, Circle, Weights, WORTH_MORE};
use super::greedy::merge_all;
use super::groups::{Group, Groups, KernelId};
use super::history::{computed, History};
use super::merges::{candidates_of, whole, Candidate};
use super::price::{Change, Prices};
use super::take::{decide, Stage};
use super::ways::{Way, Ways};
use crate::codegen::plan::Cost;
use std::collections::{BTreeSet, HashSet};

/// The share by which a choice has to be better than the last one for the ways around it to be
/// looked at too, which takes as long as all before.
const WORTH_A_ROUND: f64 = 1e-3;
/// Ways that make the choice worse by more than this share of what they cost grow no more.
const MOST_EXCESS: f64 = 0.01;
/// The solver plans at most so many times the ops that greedy planned, but so many in any case.
/// Work and not time, so that two runs make the same kernels.
const MOST_PLANNED: usize = 8;
const LEAST_PLANNED: usize = 60_000;
/// How many ways are listed at most. Beyond it those that are known have to do.
const MOST_WAYS: usize = 200_000;

/// The kernels that cost the least by the rule (5.1), and what was not done. They are never worse
/// than those that `greedy` makes, from which the search starts. If the solver's budget is used
/// up, they are the best so far.
///
/// * `first`: the kernels ahead of the merges, with their moves.
pub fn choose<'a>(first: Groups<'a>, prices: &Prices) -> (Groups<'a>, History) {
    let before = prices.planned_ops();
    let (groups, _) = merge_all(first.clone(), prices);
    let mut groups = decide(groups, prices, Stage::AfterMerges);
    let start = prices.planned_ops();
    let work = LEAST_PLANNED.max(MOST_PLANNED * (start - before));
    let weights = [prices.bytes_a_cycle, 1.];
    let budget = Budget::default();
    let mut ways = Ways::new(&first, prices);
    let mut circles = vec![];
    // Half of the work is left for what the choice shows to grow next.
    ways.limit = start + work / 2;
    grow(&mut ways, &circles, weights, &budget);
    let mut is_cut_short = ways.is_used_up();
    ways.limit = start + work;
    ways.add_kernels(&groups);
    let mut known = ways.of(&groups);
    let cost_of = |ways: &Ways, groups: &Groups| {
        let Cost { cycles, dram_bytes } = ways.cost_of(groups)?;
        Some(weights[0] * cycles as f64 + weights[1] * dram_bytes as f64)
    };
    let mut least = cost_of(&ways, &groups).unwrap_or(f64::INFINITY);
    let mut last = f64::INFINITY;
    loop {
        let Some(chosen) = best(&ways.all, &known, &mut circles, weights, &budget) else {
            is_cut_short = true;
            break;
        };
        let taken: Vec<&Way> = chosen.iter().map(|&way| &ways.all[way]).collect();
        let mut next = with_kernels(&first, &taken);
        next.put_in_order();
        // Beside the others one may store less than where it was found.
        ways.add_kernels(&next);
        known = ways.of(&next);
        let Some(cost) = cost_of(&ways, &next) else {
            // One of them cannot run there.
            is_cut_short = true;
            break;
        };
        if cost < least {
            (groups, least) = (next, cost);
        }
        if cost >= last * (1. - WORTH_A_ROUND) {
            break;
        }
        last = cost;
        ways.grow_together(&groups);
        grow(&mut ways, &circles, weights, &budget);
    }
    let mut history = tell(&first, &groups, prices);
    if is_cut_short || ways.is_used_up() || ways.all.len() > MOST_WAYS {
        history.warnings.push(format!(
            "the search for the best kernels ended early, after {} possible ones: the best by then are used",
            ways.all.len()
        ));
    }
    (groups, history)
}

/// The kernels of some ways. One of the first that is among them stays itself.
fn with_kernels<'a>(first: &Groups<'a>, chosen: &[&Way]) -> Groups<'a> {
    let kernels = chosen.iter().filter(|way| !way.on_cpu);
    let mut put: HashSet<&Group> = kernels.map(|way| &way.group).collect();
    let mut gone = first.kernels();
    gone.retain(|&kernel| !put.remove(first.group(kernel)));
    let mut put: Vec<Group> = put.into_iter().cloned().collect();
    put.sort_unstable();
    first.with(&gone, put).0
}

/// Lists more ways as long as the best choice gets better by it, each time those that the
/// promising ones grow into: those of the best choice, of the fastest and of the one with the
/// least DRAM traffic. A step towards the best one can look good for one of the two alone.
fn grow(ways: &mut Ways, circles: &[Circle], weights: Weights, budget: &Budget) {
    let questions = [weights, [1., 0.], [0., 1.]];
    let mut least = [f64::INFINITY; 3];
    loop {
        let mut excess = vec![f64::INFINITY; ways.all.len()];
        let mut is_better = false;
        for (weights, least) in questions.into_iter().zip(&mut least) {
            let Some(outlook) = outlook(&ways.all, circles, weights, budget) else {
                return;
            };
            is_better |= outlook.cost < *least * (1. - WORTH_MORE);
            *least = least.min(outlook.cost);
            for (own, new) in excess.iter_mut().zip(outlook.excess) {
                *own = own.min(new);
            }
        }
        if !is_better || ways.is_used_up() || ways.all.len() > MOST_WAYS {
            return;
        }
        ways.grow(&excess, MOST_EXCESS);
    }
}

/// What the kernels were made of, and why those that a value links are not one.
fn tell(first: &Groups, groups: &Groups, prices: &Prices) -> History {
    let mut history = History::default();
    let kernels = groups.kernels();
    let cycles = |kernel: KernelId| prices.of(first, kernel).map_or(0, |cost| cost.cycles);
    for &kernel in &kernels {
        let ops = computed(groups, kernel);
        let parts: BTreeSet<KernelId> = ops
            .iter()
            .flat_map(|&op| first.holders(op))
            .copied()
            .collect();
        if parts.len() > 1 {
            let apart = parts.into_iter().map(cycles).sum();
            history.made.push((groups.group(kernel).clone(), apart));
        }
    }
    let candidates = kernels
        .iter()
        .flat_map(|&kernel| candidates_of(groups, kernel));
    for candidate in candidates.collect::<BTreeSet<Candidate>>() {
        let ways = [whole(groups, &candidate), Change::none(groups)];
        let mut why = prices.why_not(groups, &ways[0]);
        if prices.best(&ways) == Some(0) {
            why.detail += "; but not together with the other kernels that were chosen";
        }
        history.refuse(groups, &candidate, why);
    }
    history
}
