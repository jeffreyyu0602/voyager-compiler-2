//! Which kernels can be made of others: those that a value links become one (rules 2.1
//! and 2.2), or one is computed again in each that reads it (2.8). Neither an order nor
//! a price is known here.
use super::groups::{Group, Groups, KernelId};
use super::price::Change;
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use std::collections::BTreeSet;
use std::ops::Range;

/// Some kernels.
pub type Kernels = BTreeSet<KernelId>;

/// Kernels that others take the place of: one of all their ops, or one for each but the
/// one that is `copied`, which has the ops of that too.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Candidate {
    pub kernels: Kernels,
    pub copied: Option<KernelId>,
}

impl Candidate {
    /// The ops of the kernels it makes.
    pub fn groups(&self, groups: &Groups) -> Vec<Group> {
        let Some(copied) = self.copied else {
            return vec![joined(groups, &self.kernels)];
        };
        let readers = self.kernels.iter().filter(|&&kernel| kernel != copied);
        readers
            .map(|&reader| with_copy(groups, reader, copied))
            .collect()
    }
}

/// What a candidate makes of the groups.
pub fn whole<'a>(groups: &Groups<'a>, candidate: &Candidate) -> Change<'a> {
    let kernels: Vec<KernelId> = candidate.kernels.iter().copied().collect();
    Change::new(groups, &kernels, candidate.groups(groups))
}

/// The ways to merge without some moves of `whole`: without those that two of the
/// kernels read, without one of the chains, and without any.
pub fn with_less<'a>(
    groups: &Groups<'a>,
    candidate: &Candidate,
    whole: &Change,
) -> Vec<Change<'a>> {
    if candidate.copied.is_some() {
        return vec![];
    }
    let kernel = whole.new[0];
    let group = whole.groups.group(kernel);
    let mut chains = alike_as_one(groups, whole.groups.chains(kernel));
    let all = chains.concat();
    chains.push(shared_moves(groups, &candidate.kernels));
    chains.push(all);
    let mut less: Vec<Group> = vec![];
    for chain in chains {
        let left = group.iter().copied().filter(|op| !chain.contains(op));
        let left: Group = left.collect();
        if left.len() < group.len() && !less.contains(&left) {
            less.push(left);
        }
    }
    let change = |group| Change::new(groups, &whole.gone, vec![group]);
    less.into_iter().map(change).collect()
}

/// Joins the chains that read parts of one value alike, as the slices of a value that is
/// read chunk by chunk.
fn alike_as_one(groups: &Groups, chains: Vec<Vec<OpId>>) -> Vec<Vec<OpId>> {
    let program = groups.program;
    let look = |chain: &[OpId]| {
        let moves = chain.iter().map(|&op| {
            let shape = program.shape(program[op].results[0]).to_vec();
            let moved = match groups.move_of(op).cloned() {
                Some(Move::Slice { dim, step, .. }) => Some(Move::Slice {
                    dim,
                    step,
                    start: 0,
                }),
                moved => moved,
            };
            (moved, shape)
        });
        let read = chain.last().map(|&op| program[op].all_input_values());
        (read, moves.collect::<Vec<_>>())
    };
    let mut joined: Vec<(_, Vec<OpId>)> = vec![];
    for chain in chains {
        let own = look(&chain);
        match joined.iter_mut().find(|(other, _)| *other == own) {
            Some((_, ops)) => ops.extend(chain),
            None => joined.push((own, chain)),
        }
    }
    joined.into_iter().map(|(_, ops)| ops).collect()
}

/// What a kernel takes part in: its merges, and the copies of a pointwise kernel into all
/// that read it.
pub fn candidates_of(groups: &Groups, kernel: KernelId) -> BTreeSet<Candidate> {
    let merges = merges_of(groups, kernel).into_iter();
    let mut candidates: BTreeSet<Candidate> = merges
        .map(|kernels| Candidate {
            kernels,
            copied: None,
        })
        .collect();
    let read = groups.reads(kernel).into_iter();
    let mut read: Kernels = read.flat_map(|value| makers_of(groups, value)).collect();
    read.insert(kernel);
    for copied in read {
        let readers = copying_readers(groups, copied);
        candidates.extend(readers.map(|readers| Candidate {
            kernels: &readers | &Kernels::from([copied]),
            copied: Some(copied),
        }));
    }
    let is_free = |candidate: &Candidate| {
        let mut kernels = candidate.kernels.iter();
        !kernels.any(|&kernel| groups.is_fixed(kernel))
    };
    candidates.retain(is_free);
    candidates
}

/// The kernels that read a pointwise kernel, if there are several and nothing else does.
fn copying_readers(groups: &Groups, kernel: KernelId) -> Option<Kernels> {
    let mut group = groups.group(kernel).iter();
    let is_cheap = group.all(|&op| groups.is_move(op) || groups.program.is_pointwise(op));
    let given = groups.gives(kernel);
    let for_kernels = given.iter().all(|&value| !groups.is_read_by_cpu(value));
    let readers = given.iter().flat_map(|&value| readers_of(groups, value));
    let mut readers: Kernels = readers.collect();
    readers.remove(&kernel);
    (is_cheap && for_kernels && readers.len() > 1).then_some(readers)
}

/// The ops of a kernel with those of another one that it needs, and the moves between
/// them (2.9).
fn with_copy(groups: &Groups, reader: KernelId, copied: KernelId) -> Group {
    let both = [&groups.group(reader)[..], groups.group(copied)].concat();
    let linked = groups.linked(&both);
    let mut needed: BTreeSet<OpId> = BTreeSet::new();
    let mut open: Vec<OpId> = groups.group(reader).clone();
    while let Some(op) = open.pop() {
        if needed.insert(op) {
            let read = groups.program[op].all_input_values().into_iter();
            let makers = read.filter_map(|value| groups.maker(value));
            open.extend(makers.filter(|op| linked.contains(op)));
        }
    }
    needed.into_iter().collect()
}

/// The merges that a kernel takes part in. Of the kernels that compute a value, more
/// than one for a cat, and those that read it: one of each, one that computes with all
/// that read, and two that read.
fn merges_of(groups: &Groups, kernel: KernelId) -> BTreeSet<Kernels> {
    let mut merges = BTreeSet::new();
    for value in values_of(groups, kernel) {
        let makers = makers_of(groups, value);
        let mut readers = readers_of(groups, value);
        readers.retain(|reader| !makers.contains(reader));
        for &maker in &makers {
            merges.extend(readers.iter().map(|&reader| Kernels::from([maker, reader])));
            merges.insert(readers.iter().copied().chain([maker]).collect());
        }
        if readers.contains(&kernel) {
            let mut siblings = readers.clone();
            siblings.retain(|&other| read_alike(groups, value, kernel, other));
            merges.extend(siblings.iter().map(|&other| Kernels::from([kernel, other])));
        }
    }
    merges.retain(|merge| merge.len() > 1 && merge.contains(&kernel));
    merges
}

/// Some kernels, those that compute what they read, and those that read what they
/// compute.
pub fn neighbours(groups: &Groups, kernels: &[KernelId]) -> Vec<KernelId> {
    let mut near: BTreeSet<KernelId> = kernels.iter().copied().collect();
    for &kernel in kernels {
        for value in groups.reads(kernel) {
            near.extend(makers_of(groups, value));
        }
        for value in groups.gives(kernel) {
            near.extend(readers_of(groups, value));
        }
    }
    near.into_iter().collect()
}

/// The ops of one kernel instead of some: also the moves between them, and those that
/// two of them read (2.13).
fn joined(groups: &Groups, kernels: &Kernels) -> Group {
    let ops = kernels.iter().flat_map(|&kernel| groups.group(kernel));
    let mut group = groups.linked(&ops.copied().collect::<Vec<_>>());
    group.extend(shared_moves(groups, kernels));
    group
}

/// The moves of the CPU that several of the kernels read.
pub fn shared_moves(groups: &Groups, kernels: &Kernels) -> Vec<OpId> {
    let mut read = BTreeSet::new();
    let mut shared = vec![];
    for &kernel in kernels {
        let moves = groups.reads(kernel).into_iter();
        let moves: BTreeSet<OpId> = moves.flat_map(|value| groups.moves_ahead(value)).collect();
        shared.extend(moves.iter().copied().filter(|&op| !read.insert(op)));
    }
    shared
}

/// The values that link a kernel with others: those it stores, those it loads, also
/// behind the moves of the CPU, and the cats that these pieces are of.
fn values_of(groups: &Groups, kernel: KernelId) -> BTreeSet<ValueId> {
    let is_cat = |op: &OpId| groups.program[*op].target == ops::CAT;
    let mut values = BTreeSet::new();
    let mut cats: Vec<OpId> = groups
        .group(kernel)
        .iter()
        .copied()
        .filter(is_cat)
        .collect();
    for value in groups.reads(kernel) {
        values.insert(value);
        for op in groups.moves_ahead(value) {
            values.extend(groups.program[op].all_input_values());
            cats.extend(is_cat(&op).then_some(op));
        }
    }
    for value in groups.gives(kernel) {
        values.insert(value);
        let behind = groups.readers(value).iter().copied();
        cats.extend(behind.chain(groups.copies_behind(value)).filter(is_cat));
    }
    values.extend(cats.iter().map(|&cat| groups.program[cat].results[0]));
    let seen = values.iter().map(|&value| groups.ahead_of_views(value));
    let mut seen: BTreeSet<ValueId> = seen.collect();
    // One element says of no loop that it is the same. Constants link none: all layers read
    // some, and merges for one pay almost never.
    seen.retain(|&value| {
        let elements: i64 = groups.program.shape(value).iter().product();
        elements != 1 && groups.equal_to(value).is_empty()
    });
    seen
}

/// The kernels that compute a value, seen through moves that no store does.
fn makers_of(groups: &Groups, value: ValueId) -> BTreeSet<KernelId> {
    let Some(op) = groups.maker(value) else {
        return BTreeSet::new();
    };
    let holders = groups.holders(op).iter().copied();
    let mut computing = holders.filter(|&kernel| !groups.is_loaded(kernel, op));
    if let Some(kernel) = computing.next() {
        return BTreeSet::from([kernel]);
    }
    match groups.is_move(op) {
        true => {
            let operands = groups.program[op].all_input_values().into_iter();
            operands
                .flat_map(|value| makers_of(groups, value))
                .collect()
        }
        false => BTreeSet::new(),
    }
}

/// Whether two kernels read some elements of a value both. Those that read slices apart
/// from each other share no load.
fn read_alike(groups: &Groups, value: ValueId, some: KernelId, other: KernelId) -> bool {
    let readers = groups.readers(value);
    let [some, other] = [some, other].map(|kernel| {
        let ops = readers.iter().filter(move |&&op| groups.holds(kernel, op));
        let parts = ops.map(|&op| part_of(groups, op));
        parts.collect::<Vec<_>>()
    });
    // One that reads it through the CPU can read all of it.
    some.is_empty()
        || other.is_empty()
        || some
            .iter()
            .any(|some| other.iter().any(|other| overlap(some, other)))
}

/// The dim and the elements along it that a slice reads; None for another op.
fn part_of(groups: &Groups, op: OpId) -> Option<(usize, Range<i64>)> {
    let Some(&Move::Slice { dim, start, step }) = groups.move_of(op) else {
        return None;
    };
    let length = groups.program.shape(groups.program[op].results[0])[dim];
    Some((dim, start..start + length * step))
}

fn overlap(some: &Option<(usize, Range<i64>)>, other: &Option<(usize, Range<i64>)>) -> bool {
    match (some, other) {
        (Some((dim, some)), Some((along, other))) if dim == along => {
            some.start < other.end && other.start < some.end
        }
        _ => true,
    }
}

/// The kernels that read a value, also through moves of the CPU. A table is looked up,
/// so it links none.
pub fn readers_of(groups: &Groups, value: ValueId) -> BTreeSet<KernelId> {
    let moved = groups.copies_behind(value).into_iter();
    let moved = moved.map(|op| groups.program[op].results[0]);
    let values = moved.chain([value]);
    let reads = values.flat_map(|value| {
        let readers = groups.readers(value).iter().copied();
        readers.filter(move |&op| !groups.program[op].is_table(value))
    });
    reads.flat_map(|op| groups.holders(op)).copied().collect()
}
