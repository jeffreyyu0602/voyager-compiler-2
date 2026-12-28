//! Merges kernels one after another, the best of those that want the same kernel first
//! (rules 2.3, 2.17 to 2.20). A solver would replace this file and nothing else.
use super::choose::Rule;
use super::groups::{Groups, KernelId};
use super::history::{computed, History};
use super::merges::{candidates_of, neighbours, readers_of, whole, with_less, Candidate, Kernels};
use super::price::{Change, Prices};
use super::take::take;
use super::{Check, Refusal};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

/// Merges and copies until nothing is left that beats its kernels apart. Gives also what
/// was not done.
pub fn merge_all<'a>(mut groups: Groups<'a>, prices: &Prices) -> (Groups<'a>, History) {
    let mut history = History::default();
    groups.put_in_order();
    let mut open: BTreeMap<Candidate, Place> = BTreeMap::new();
    let mut changed: BTreeSet<KernelId> = groups.kernels().into_iter().collect();
    loop {
        open.retain(|candidate, _| candidate.kernels.iter().all(|&kernel| groups.has(kernel)));
        let new = changed
            .iter()
            .flat_map(|&kernel| candidates_of(&groups, kernel));
        let new: BTreeSet<Candidate> = new.collect();
        for (candidate, change) in new.iter().zip(try_all(&groups, &new, prices)) {
            match change {
                Ok(change) => {
                    let place = place(&groups, candidate, &change, prices);
                    open.insert(candidate.clone(), place);
                }
                Err(why) => history.refuse(&groups, candidate, why),
            }
        }
        let Some((first, _)) = open.iter().min_by_key(|(_, place)| *place) else {
            return (groups, history);
        };
        let first = first.clone();
        changed = match contest(&groups, &first, &open, prices) {
            Some(mut change) => {
                note(&mut history, &groups, &open, &change, prices);
                change.groups.put_in_order();
                // 2.20: also those around it are offered moves again.
                let around = neighbours(&change.groups, &change.new);
                let taken;
                (groups, taken) = take(change.groups, &around, prices);
                taken
            }
            None => {
                let whole = whole(&groups, &first);
                history.refuse(&groups, &first, prices.why_not(&groups, &whole));
                open.remove(&first);
                BTreeSet::new()
            }
        };
    }
}

/// Notes the kernels that a change makes, and the rivals that it was better than. Without
/// prices it has none: a candidate that cannot be made any more is offered anew, with the
/// kernel that took its place.
fn note(
    history: &mut History,
    groups: &Groups,
    open: &BTreeMap<Candidate, Place>,
    change: &Change,
    prices: &Prices,
) {
    let gone = change.gone.iter();
    let apart = gone.filter_map(|&kernel| prices.of(groups, kernel).ok());
    let apart = apart.map(|cost| cost.cycles).sum();
    let new = change.new.iter();
    let made = new.map(|&kernel| (change.groups.group(kernel).clone(), apart));
    history.made.extend(made);
    if prices.rule == Rule::First {
        return;
    }
    let names = change.new.iter().map(|&kernel| {
        let ops = computed(&change.groups, kernel).into_iter();
        let names = ops.map(|op| &*groups.program[op].name);
        names.collect::<Vec<_>>().join(" + ")
    });
    let chosen = names.collect::<Vec<_>>().join(", and ");
    let gone: BTreeSet<KernelId> = change.gone.iter().copied().collect();
    let is_rival = |one: &&Candidate| !one.kernels.is_disjoint(&gone) && one.kernels != gone;
    for candidate in open.keys().filter(is_rival) {
        let mut why = prices.why_not(groups, &whole(groups, candidate));
        if why.check == Check::Cost {
            why.detail += &format!("; {chosen} was chosen");
        }
        history.refuse(groups, candidate, why);
    }
}

/// Where a candidate stands among the others (2.3), the least first: whether it is a copy
/// and no price is asked (5.3), whether it is no matrix op with its readers, the DRAM
/// traffic it saves, whether it is a copy, its place in the program.
type Place = (bool, bool, Reverse<i64>, bool, Vec<(usize, usize)>);

fn place(groups: &Groups, candidate: &Candidate, change: &Change, prices: &Prices) -> Place {
    let kernels = &candidate.kernels;
    let reads_a_matrix_op = kernels.iter().any(|&kernel| {
        let mut group = groups.group(kernel).iter();
        let has_matrix_op = group.any(|&op| groups.program[op].target.is_matrix());
        let mut given = groups.gives(kernel).into_iter();
        let is_other = |other: &KernelId| *other != kernel && kernels.contains(other);
        has_matrix_op && given.any(|value| readers_of(groups, value).iter().any(is_other))
    });
    let saved = prices.saved_dram(groups, change);
    let is_copy = candidate.copied.is_some();
    (
        is_copy && prices.rule == Rule::First,
        !reads_a_matrix_op,
        Reverse(saved),
        is_copy,
        stands(groups, kernels),
    )
}

fn stands(groups: &Groups, kernels: &Kernels) -> Vec<(usize, usize)> {
    kernels.iter().map(|&kernel| groups.stand(kernel)).collect()
}

/// Each candidate as it is, or with moves given back to the CPU (2.13, 2.19) if its
/// kernels apart are better than that; why not for one that no way does better than these.
fn try_all<'a>(
    groups: &Groups<'a>,
    candidates: &BTreeSet<Candidate>,
    prices: &Prices,
) -> Vec<Result<Change<'a>, Refusal>> {
    let whole: Vec<Change> = candidates.iter().map(|one| whole(groups, one)).collect();
    prices.prepare(&whole);
    let wins = |mut ways: Vec<Change<'a>>| {
        ways.push(Change::none(groups));
        let best = prices.best(&ways, &BTreeSet::new())?;
        (best + 1 < ways.len()).then(|| ways.swap_remove(best))
    };
    let each = candidates.iter().zip(whole);
    each.map(|(candidate, whole)| {
        let less = || with_less(groups, candidate, &whole);
        let best = wins(vec![whole.clone()]).or_else(|| wins(less()));
        best.ok_or_else(|| prices.why_not(groups, &whole))
    })
    .collect()
}

/// The best way to do one of the candidates that want the same kernels as `first`, over
/// all kernels they touch (2.17); without prices of `first` alone (5.3). None if these are
/// better apart.
fn contest<'a>(
    groups: &Groups<'a>,
    first: &Candidate,
    open: &BTreeMap<Candidate, Place>,
    prices: &Prices,
) -> Option<Change<'a>> {
    let mut wanted = first.kernels.clone();
    loop {
        let rivals = open.keys().filter(|&one| match prices.rule {
            Rule::Price => !one.kernels.is_disjoint(&wanted),
            Rule::First => one == first,
        });
        let mut rivals: Vec<&Candidate> = rivals.collect();
        rivals.sort_by_key(|one| (one.copied.is_some(), stands(groups, &one.kernels)));
        let ways = rivals.into_iter().flat_map(|candidate| {
            let whole = whole(groups, candidate);
            let less = with_less(groups, candidate, &whole);
            [vec![whole], less].concat()
        });
        let mut rivals: Vec<Change> = ways.collect();
        rivals.push(Change::none(groups));
        let best = prices.best(&rivals, &BTreeSet::new())?;
        if best + 1 == rivals.len() {
            return None;
        }
        let winner = rivals.swap_remove(best);
        if winner.gone.iter().all(|kernel| wanted.contains(kernel)) {
            return Some(winner);
        }
        wanted.extend(&winner.gone);
    }
}
