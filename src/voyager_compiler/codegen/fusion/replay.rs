//! Makes the kernels that a record names, instead of searching for them (rule 9.4).
//!
//! All are put in at once, since an op that several compute is stored by none of them.
//! One that does not come out as it was recorded is taken out again, which can change
//! what the others store; so this goes on until all that are left do.
use super::check::check;
use super::commit::by_name;
use super::extract::extract;
use super::groups::{Group, Groups, KernelId};
use super::plan_table::tiling;
use super::price::{text, Made, Prices};
use super::report::{stacked, Decision, Member};
use crate::codegen::backend::Tiling;
use crate::codegen::ir::module::OpId;
use serde::Serialize;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

/// The place of DRAM among the levels of a tiling's loops.
const DRAM: usize = 3;

/// What a replay came to, as `kernels.json` lists it.
#[derive(Serialize)]
pub struct Replay {
    pub kernels: usize,
    pub replayed: usize,
    pub fallback: Vec<Fallback>,
}

/// A recorded kernel that is left to the search.
#[derive(Serialize)]
pub struct Fallback {
    pub anchor: String,
    pub reason: String,
}

/// The kernels with the recorded ones in place of those that hold their ops. They stay as
/// they are from now on (`Groups::is_fixed`).
///
/// * `members`: by op of the region, what a record calls it.
pub fn replay<'a>(
    single: Groups<'a>,
    decisions: &[Decision],
    members: &HashMap<OpId, Member>,
    prices: &Prices,
) -> (Groups<'a>, Replay) {
    let known = members.iter().map(|(&op, member)| (key(member), op));
    let known: Known = known.collect();
    let mut fallback = vec![];
    let mut left: Vec<(&Decision, Group)> = vec![];
    for decision in decisions {
        match group_of(&single, decision, &known) {
            Ok(group) => left.push((decision, group)),
            Err(reason) => fallback.push(Fallback::new(decision, reason)),
        }
    }
    loop {
        let (groups, kernels) = put(&single, &left);
        let mut made = HashMap::new();
        let mut fits = vec![];
        for (&(decision, _), &kernel) in left.iter().zip(&kernels) {
            let answer = check_kernel(&groups, kernel, decision, &known, prices, &mut made);
            fits.push(answer.is_ok());
            fallback.extend(answer.err().map(|reason| Fallback::new(decision, reason)));
        }
        if fits.iter().all(|&fits| fits) {
            let replay = Replay {
                kernels: decisions.len(),
                replayed: left.len(),
                fallback,
            };
            return (groups, replay);
        }
        let mut fits = fits.into_iter();
        left.retain(|_| fits.next() == Some(true));
    }
}

impl Fallback {
    fn new(decision: &Decision, reason: String) -> Self {
        Self {
            anchor: decision.anchor.clone(),
            reason,
        }
    }
}

/// What tells a member from others; its name is for people.
type Key<'m> = (Option<&'m str>, &'m str, usize);
/// By what a record calls them, the ops of a region.
type Known<'m> = HashMap<Key<'m>, OpId>;

fn key(member: &Member) -> Key<'_> {
    (member.scope.as_deref(), &member.target, member.index)
}

/// The ops of a recorded kernel, without its views.
fn group_of(single: &Groups, decision: &Decision, known: &Known) -> Result<Group, String> {
    if decision.tiling == Tiling::Attention {
        return Err("a flash attention is planned anew".into());
    }
    let mut group = vec![];
    for member in &decision.members {
        let Some(&op) = known.get(&key(member)) else {
            return Err(format!("the program has no {}", member.name));
        };
        if single.is_view(op) {
            continue;
        }
        if !single.is_move(op) && single.holders(op).is_empty() {
            return Err(format!("no unit computes {}", member.name));
        }
        group.push(op);
    }
    match group.is_empty() {
        true => Err("it computes nothing".into()),
        false => Ok(group),
    }
}

/// The recorded kernels, and the single ones of all ops that none of them holds.
fn put<'a>(single: &Groups<'a>, recorded: &[(&Decision, Group)]) -> (Groups<'a>, Vec<KernelId>) {
    let held = recorded.iter().flat_map(|(_, group)| group);
    let held: BTreeSet<OpId> = held.copied().collect();
    let gone = held.iter().flat_map(|&op| single.holders(op));
    let gone: BTreeSet<KernelId> = gone.copied().collect();
    // One with an op that is not recorded with the others stays, and refuses them (1.6).
    let is_covered = |&kernel: &KernelId| single.group(kernel).iter().all(|op| held.contains(op));
    let gone: Vec<KernelId> = gone.into_iter().filter(is_covered).collect();
    let put = recorded.iter().map(|(_, group)| group.clone()).collect();
    let (mut groups, kernels) = single.with(&gone, put);
    for (&kernel, (decision, _)) in kernels.iter().zip(recorded) {
        let tile = match &decision.tiling {
            Tiling::Matrix { tile_sizes, .. } | Tiling::Grid { tile_sizes, .. } => {
                Some(tile_sizes.clone())
            }
            Tiling::Attention | Tiling::Search => None,
        };
        groups.fix(kernel, tile);
    }
    (groups, kernels)
}

/// Whether a kernel comes out as it was recorded.
///
/// * `known`: by text of a kernel, how it is made: layers repeat.
fn check_kernel(
    groups: &Groups,
    kernel: KernelId,
    decision: &Decision,
    ops: &Known,
    prices: &Prices,
    known: &mut HashMap<String, Arc<Made>>,
) -> Result<(), String> {
    check(groups, kernel).map_err(|why| format!("{}: {}", why.check, why.detail))?;
    let (trial, stood) =
        extract(groups, kernel, prices.dtypes, prices.backend).map_err(|error| error.reason)?;
    let options = prices.options(groups, kernel);
    let text = text(&trial, &options);
    let made = match known.get(&text) {
        Some(made) => made.clone(),
        None => {
            let made = prices.make(&trial, &options);
            let made = Arc::new(made.map_err(|why| why.detail)?);
            known.insert(text, made.clone());
            made
        }
    };
    if stacked(groups.program, &made, &by_name(&trial, stood)) != recorded_stack(decision, ops) {
        return Err("its linears are not stacked as recorded".into());
    }
    let is_same = match (&decision.tiling, tiling(&made.planned)) {
        (Tiling::Search, _) => true,
        (
            Tiling::Grid { tile_sizes, .. },
            Tiling::Grid {
                tile_sizes: own, ..
            },
        ) => *tile_sizes == own,
        (recorded, own) => is_mapped_alike(recorded, &own),
    };
    match is_same {
        true => Ok(()),
        false => Err("the planner cuts its tile otherwise".into()),
    }
}

/// The linears that a record says are one, and how many features come by turns.
fn recorded_stack(decision: &Decision, ops: &Known) -> Option<(Vec<OpId>, Option<i64>)> {
    let stack = decision.stack.as_ref()?;
    let member = |&place: &usize| ops.get(&key(decision.members.get(place)?)).copied();
    Some((
        stack.linears.iter().filter_map(member).collect(),
        stack.block,
    ))
}

/// Whether the array runs two tiles alike. How often it steps from tile to tile follows
/// from the size of the kernel.
fn is_mapped_alike(some: &Tiling, other: &Tiling) -> bool {
    let inside = |tiling: &Tiling| match tiling.clone() {
        Tiling::Matrix {
            tile_sizes,
            mut loop_blockings,
            loop_orders,
            loop_partitionings,
            ..
        } => {
            loop_blockings
                .iter_mut()
                .for_each(|levels| levels[DRAM] = 1);
            Some((tile_sizes, loop_blockings, loop_orders, loop_partitionings))
        }
        _ => None,
    };
    inside(some).is_some() && inside(some) == inside(other)
}
