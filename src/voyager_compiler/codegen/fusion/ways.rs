//! The kernels that a program could have, each with its price: those it starts with, and what
//! these grow into, step by step. Which of them it gets is `cover`'s to say.
use super::groups::{Group, Groups, KernelId};
use super::merges::{candidates_of, whole, with_less};
use super::price::{Change, Prices};
use super::writes::read_by;
use super::Check;
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use crate::codegen::plan::Cost;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::thread;

/// How many of the kernels with the same op grow at once. Those that read parts of a value can be
/// joined with the kernel that makes it in as many ways as there are sets of them, all alike.
const MOST_GROWN: usize = 8;
/// So many kernels grow before the work is counted again: not told by the threads, so that each
/// run ends at the same place.
const AT_A_TIME: usize = 64;

/// What one way gives and others read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Given {
    Value(ValueId),
    /// A piece of a cat of the CPU, in its place there. A kernel stores it so for nothing.
    Piece(ValueId, OpId),
}

impl Given {
    pub fn value(self) -> ValueId {
        let (Self::Value(value) | Self::Piece(value, _)) = self;
        value
    }
}

/// What can run at one point of the program: a kernel, or an op of the CPU.
pub struct Way {
    pub on_cpu: bool,
    /// The ops of a kernel, or the one of the CPU.
    pub group: Group,
    /// The ops that it computes for all that read them.
    pub computes: Vec<OpId>,
    /// Those that it computes for itself, as all others that read them do (2.8), each with an
    /// op of the first kind that reads it.
    pub copies: Vec<(OpId, OpId)>,
    /// What others make, each with an op that reads it.
    pub reads: Vec<(Given, OpId)>,
    pub gives: Vec<Given>,
    /// The ops that run behind it, since one of the two writes a buffer that the other one
    /// reads or writes.
    pub crossed: Vec<OpId>,
    pub cost: Cost,
}

/// Why one way waits for another: for a value that this one gives, or since an op of its own is
/// among those that run behind this one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Link {
    Value(ValueId),
    Op(OpId),
}

impl Way {
    /// In how many rows of the solver it is, or nearly so.
    pub fn size(&self) -> usize {
        let named = self.computes.len() + self.copies.len() + self.reads.len();
        named + self.gives.len()
    }

    /// What it waits for.
    pub fn waits(&self) -> impl Iterator<Item = Link> + '_ {
        let read = self
            .reads
            .iter()
            .map(|&(given, _)| Link::Value(given.value()));
        read.chain(self.group.iter().map(|&op| Link::Op(op)))
    }

    /// What others wait for it for.
    pub fn holds_up(&self) -> impl Iterator<Item = Link> + '_ {
        // Who reads a piece in its place waits for who gives the piece itself.
        let given = self.gives.iter().filter_map(|given| match given {
            Given::Piece(..) => None,
            _ => Some(Link::Value(given.value())),
        });
        given.chain(self.crossed.iter().map(|&op| Link::Op(op)))
    }
}

/// Where a kernel was found: among those that stand there instead of some of the first ones.
struct Place {
    gone: Vec<KernelId>,
    /// The first of them is the kernel.
    put: Vec<Group>,
}

/// A kernel, and where to look for larger ones; None for one that stays as it is (9.4).
type Found = (Name, Option<Place>, Way);

/// All kernels of a place.
struct Context<'a> {
    groups: Groups<'a>,
    /// The first ones that are not there, and those that are there instead.
    gone: Vec<KernelId>,
    put: Vec<KernelId>,
}

impl<'a> Context<'a> {
    /// The same after a change.
    fn after(&self, change: Change<'a>) -> Self {
        let is_first = |kernel: &&KernelId| !self.put.contains(kernel);
        let gone = change.gone.iter().filter(is_first).chain(&self.gone);
        let is_left = |kernel: &&KernelId| !change.gone.contains(kernel);
        let put = self.put.iter().filter(is_left).chain(&change.new);
        Self {
            gone: gone.copied().collect(),
            put: put.copied().collect(),
            groups: change.groups,
        }
    }
}

/// A group, and what it stores: both tell its price, but for outliers.
type Name = (Group, Vec<ValueId>);

pub struct Ways<'l, 'a> {
    first: &'l Groups<'a>,
    prices: &'l Prices<'l>,
    pub all: Vec<Way>,
    /// No more kernels grow once so many ops are planned (`Prices::planned_ops`).
    pub limit: usize,
    /// By way, where to look for larger ones, until that is done.
    places: Vec<Option<Place>>,
    /// By name of a kernel, which way it is.
    listed: HashMap<Name, usize>,
    /// The answers so far.
    known: RwLock<HashMap<Name, Result<Cost, Check>>>,
}

impl<'l, 'a> Ways<'l, 'a> {
    /// The CPU's ops and the moves that it can do, and the kernels as they are.
    pub fn new(first: &'l Groups<'a>, prices: &'l Prices<'l>) -> Self {
        let mut ways = Self {
            first,
            prices,
            all: vec![],
            limit: usize::MAX,
            places: vec![],
            listed: HashMap::new(),
            known: RwLock::default(),
        };
        let ops = first.ops().iter().copied().filter(|&op| !first.is_view(op));
        let on_cpu = ops.filter(|&op| first.is_move(op) || first.holders(op).is_empty());
        ways.all = on_cpu.flat_map(|op| ways.on_cpu(op)).collect();
        ways.places.resize_with(ways.all.len(), || None);
        ways.add_kernels(first);
        ways
    }

    /// Whether what may be planned is used up.
    pub fn is_used_up(&self) -> bool {
        self.prices.planned_ops() >= self.limit
    }

    /// Lists the kernels of `groups`, to look for larger ones around each as it stands there.
    pub fn add_kernels(&mut self, groups: &Groups<'a>) {
        let context = self.context(groups);
        let kernels = groups.kernels().into_iter();
        let found = kernels.filter_map(|kernel| self.found(&context, kernel));
        let found: Vec<Found> = found.collect();
        self.add(found);
    }

    /// Lists what the most promising ways grow into: around each op at most `MOST_GROWN` that
    /// have not grown yet.
    ///
    /// * `excess`: by way, how far it is from the best choice; one beyond `most` waits.
    pub fn grow(&mut self, excess: &[f64], most: f64) {
        let waits = |way: &usize| self.places[*way].is_some() && excess[*way] <= most;
        let mut open: Vec<usize> = (0..self.all.len()).filter(waits).collect();
        open.sort_by(|&some, &other| excess[some].total_cmp(&excess[other]));
        let mut grown: HashMap<OpId, usize> = HashMap::new();
        open.retain(|&way| {
            let ops = &self.all[way].computes;
            let is_next = ops
                .iter()
                .any(|op| grown.get(op).is_none_or(|&times| times < MOST_GROWN));
            for &op in ops.iter().filter(|_| is_next) {
                *grown.entry(op).or_default() += 1;
            }
            is_next
        });
        let open: Vec<Place> = open
            .iter()
            .filter_map(|&way| self.places[way].take())
            .collect();
        self.add_from(&open, |ways, place| {
            let (groups, put) = ways.first.with(&place.gone, place.put.clone());
            let (kernel, gone) = (put[0], place.gone.clone());
            ways.around(&Context { groups, gone, put }, kernel)
        });
    }

    /// Lists what `grow` finds for each of some, as long as there is work left.
    fn add_from<T: Sync>(&mut self, some: &[T], grow: impl Fn(&Self, &T) -> Vec<Found> + Sync) {
        for some in some.chunks(AT_A_TIME) {
            if self.is_used_up() {
                return;
            }
            let found = in_parallel(self.prices.threads, some, |one| grow(self, one));
            self.add(found.into_iter().flatten());
        }
    }

    /// Lists what the kernels of `groups` grow into as they stand there, one with another, and
    /// each without one of its parts, which may join another kernel.
    pub fn grow_together(&mut self, groups: &Groups<'a>) {
        let context = self.context(groups);
        self.add_from(&groups.kernels(), |ways, &kernel| {
            let parts = ways.parts(groups, kernel).into_iter();
            let apart = parts.flat_map(|part| ways.split(&context, kernel, &part));
            let mut found = ways.around(&context, kernel);
            found.extend(apart);
            found
        });
    }

    /// The parts that a kernel can do without: what one of the first kernels computes, if there
    /// is more, or a move of a load or store.
    fn parts(&self, groups: &Groups<'a>, kernel: KernelId) -> Vec<Group> {
        if groups.is_fixed(kernel) {
            return vec![];
        }
        let group = groups.group(kernel);
        let computed = without_moves(groups, group);
        let first = self.first.kernels().into_iter();
        let first = first.map(|kernel| without_moves(groups, self.first.group(kernel)));
        let first = first.filter(|part| {
            part.len() < computed.len() && part.iter().all(|op| computed.contains(op))
        });
        let inside = groups.linked(&computed);
        let moves = group.iter().filter(|op| !inside.contains(op));
        first.chain(moves.map(|&op| vec![op])).collect()
    }

    /// A kernel without a part, and what the part grows into if it computes something.
    fn split(&self, context: &Context<'a>, kernel: KernelId, part: &[OpId]) -> Vec<Found> {
        let groups = &context.groups;
        let rest = without(groups, kernel, part);
        let part = groups.group(kernel).iter().copied();
        let part: Group = part.filter(|op| !rest.contains(op)).collect();
        let is_kernel = !without_moves(groups, &part).is_empty();
        let put = [rest].into_iter().chain(is_kernel.then_some(part));
        let change = Change::new(groups, &[kernel], put.collect());
        let new = change.new.clone();
        let context = context.after(change);
        let mut found: Vec<Found> = self.found(&context, new[0]).into_iter().collect();
        found.extend(
            new[1..]
                .iter()
                .flat_map(|&part| self.around(&context, part)),
        );
        found
    }

    /// By their places, the ways that `groups` are: its kernels, and what the CPU does beside
    /// them. A kernel that is not listed is left out.
    pub fn of(&self, groups: &Groups<'a>) -> Vec<usize> {
        let kernels = groups.kernels().into_iter();
        let kernels = kernels.filter_map(|kernel| self.listed.get(&self.name(groups, kernel)));
        let runs = |way: &Way| {
            let mut pieces = way.gives.iter().filter_map(|given| match given {
                Given::Piece(piece, _) => groups.maker(*piece),
                _ => None,
            });
            way.on_cpu && groups.is_hosted(way.group[0]) && pieces.all(|op| groups.is_hosted(op))
        };
        let on_cpu = self.all.iter().enumerate().filter(|(_, way)| runs(way));
        kernels.copied().chain(on_cpu.map(|(nth, _)| nth)).collect()
    }

    /// What `groups` cost as they stand, with what the CPU does beside them. A kernel can cost
    /// more there than where it was found. None if one cannot run.
    pub fn cost_of(&self, groups: &Groups<'a>) -> Option<Cost> {
        let kernels = groups.kernels().into_iter();
        let kernels = kernels.map(|kernel| self.price(groups, kernel).ok());
        let ways = self.of(groups).into_iter().map(|way| &self.all[way]);
        let on_cpu: Cost = ways.filter(|way| way.on_cpu).map(|way| way.cost).sum();
        Some(kernels.sum::<Option<Cost>>()? + on_cpu)
    }

    fn context(&self, groups: &Groups<'a>) -> Context<'a> {
        let first: BTreeSet<KernelId> = self.first.kernels().into_iter().collect();
        let all: BTreeSet<KernelId> = groups.kernels().into_iter().collect();
        Context {
            groups: groups.clone(),
            gone: (&first - &all).into_iter().collect(),
            put: (&all - &first).into_iter().collect(),
        }
    }

    fn add(&mut self, found: impl IntoIterator<Item = Found>) {
        for (name, place, way) in found {
            if let Entry::Vacant(entry) = self.listed.entry(name) {
                entry.insert(self.all.len());
                self.all.push(way);
                self.places.push(place);
            }
        }
    }

    /// The kernels that one grows into by one step: with others, with an op of another one
    /// computed again, or with a move more.
    fn around(&self, context: &Context<'a>, kernel: KernelId) -> Vec<Found> {
        let groups = &context.groups;
        let mut found = vec![];
        if groups.is_fixed(kernel) {
            return found;
        }
        for candidate in candidates_of(groups, kernel) {
            let change = whole(groups, &candidate);
            let refused = change.new.iter();
            let refused = refused
                .filter_map(|&new| self.price(&change.groups, new).err())
                .next();
            match refused {
                None => found.extend(self.kept(context, change)),
                // No move is the reason.
                Some(Check::Cycle | Check::Membership | Check::StoredWeight) => {}
                Some(_) => {
                    let less = with_less(groups, &candidate, &change).into_iter();
                    found.extend(less.flat_map(|change| self.kept(context, change)));
                }
            }
        }
        let moved = moved(groups, kernel).into_iter();
        found.extend(moved.flat_map(|change| self.kept(context, change)));
        found
    }

    /// The kernels that a change makes, if it can run and is not slower with as much DRAM
    /// traffic as leaving things as they are: these would do in its place. A copy of the CPU
    /// that it saves counts, even if others may still need it.
    fn kept(&self, context: &Context<'a>, change: Change<'a>) -> Vec<Found> {
        let before = &context.groups;
        let after = &change.groups;
        let cost = |groups: &Groups, kernels: &[KernelId]| {
            let costs = kernels
                .iter()
                .map(|&kernel| self.price(groups, kernel).ok());
            costs.sum::<Option<Cost>>()
        };
        let moves = |groups: &Groups, kernels: &[KernelId]| -> BTreeSet<OpId> {
            let held = kernels
                .iter()
                .flat_map(|&kernel| groups.group(kernel))
                .copied();
            held.filter(|&op| groups.is_move(op)).collect()
        };
        let copied = |groups: &Groups, moves: BTreeSet<OpId>| -> Cost {
            let copied = moves.into_iter().filter(|&op| groups.is_hosted(op));
            copied.map(|op| self.prices.copy(groups, op)).sum()
        };
        let (held, holds) = (moves(before, &change.gone), moves(after, &change.new));
        let Some(new) = cost(after, &change.new) else {
            return vec![];
        };
        let new = new + copied(after, &held - &holds);
        if let Some(apart) = cost(before, &change.gone) {
            let apart = apart + copied(before, &holds - &held);
            let is_worse = new.cycles >= apart.cycles && new.dram_bytes >= apart.dram_bytes;
            if is_worse && new != apart {
                return vec![];
            }
        }
        let new = change.new.clone();
        let context = context.after(change);
        new.into_iter()
            .filter_map(|kernel| self.found(&context, kernel))
            .collect()
    }

    /// A kernel as a way, if it can run.
    fn found(&self, context: &Context<'a>, kernel: KernelId) -> Option<Found> {
        let groups = &context.groups;
        let cost = self.price(groups, kernel).ok()?;
        let group = groups.group(kernel).clone();
        let computed = group.iter().copied().filter(|&op| !groups.is_move(op));
        let (copied, computes): (Vec<OpId>, Vec<OpId>) =
            computed.partition(|&op| groups.holders(op).len() > 1);
        let last = *computes.last()?;
        let readers = |value: ValueId| {
            let readers = readers_inside(groups, kernel, value, &computes);
            // Only ops that it copies read it.
            match readers.is_empty() {
                true => BTreeSet::from([last]),
                false => readers,
            }
        };
        let copies = copied.into_iter().flat_map(|op| {
            let results = groups.program[op].results.iter().copied();
            let readers: BTreeSet<OpId> = results.flat_map(readers).collect();
            readers.into_iter().map(move |reader| (op, reader))
        });
        let name = self.name(groups, kernel);
        let (_, stored) = &name;
        let reads = self
            .made(groups.reads(kernel))
            .into_iter()
            .flat_map(|value| {
                let readers = readers(value).into_iter();
                readers.map(move |reader| (Given::Value(value), reader))
            });
        let gives = stored.iter().flat_map(|&value| {
            let cats = groups.readers(value).iter().copied();
            let cats = cats.filter(|&op| is_cat(groups, op));
            let pieces = cats.map(move |cat| Given::Piece(value, cat));
            [Given::Value(value)].into_iter().chain(pieces)
        });
        let way = Way {
            on_cpu: false,
            copies: copies.collect(),
            reads: reads.collect(),
            gives: gives.collect(),
            crossed: crossed(groups, &group),
            cost,
            group: group.clone(),
            computes: computes.clone(),
        };
        let place = (!groups.is_fixed(kernel)).then(|| {
            // One of the first ones stands for itself there.
            let others = context.put.iter().copied().filter(|&other| other != kernel);
            let is_first = !context.put.contains(&kernel);
            let put = others.map(|other| groups.group(other).clone());
            let gone = context.gone.iter().copied();
            Place {
                gone: gone.chain(is_first.then_some(kernel)).collect(),
                put: [group].into_iter().chain(put).collect(),
            }
        });
        Some((name, place, way))
    }

    /// The price of a kernel, or what refuses it. What packs or reads outliers is planned for
    /// the kernels at the other end, so its price holds for these only.
    fn price(&self, groups: &Groups, kernel: KernelId) -> Result<Cost, Check> {
        let key = (groups.group(kernel).clone(), groups.gives(kernel));
        let known = self
            .known
            .read()
            .expect("no plan panics")
            .get(&key)
            .copied();
        if let Some(known) = known.filter(|_| groups.outliers(kernel).is_none()) {
            return known;
        }
        let cost = self.prices.of(groups, kernel).map_err(|why| why.check);
        self.known
            .write()
            .expect("no plan panics")
            .insert(key, cost);
        cost
    }

    fn name(&self, groups: &Groups, kernel: KernelId) -> Name {
        (groups.group(kernel).clone(), groups.gives(kernel))
    }

    /// An op of the CPU, and of a cat also the copies of the pieces that no kernel stores into
    /// their places. What is no move runs in any case, so its price is left out.
    fn on_cpu(&self, op: OpId) -> Vec<Way> {
        let first = self.first;
        let is_move = first.is_move(op);
        let read = read_by(first.program, op).into_iter();
        let read = self.made(read.map(|value| first.ahead_of_views(value)).collect());
        let way = |reads: Vec<Given>, gives: Vec<Given>, cost: Cost| Way {
            on_cpu: true,
            group: vec![op],
            computes: if is_move { vec![] } else { vec![op] },
            copies: vec![],
            reads: reads.into_iter().map(|given| (given, op)).collect(),
            gives,
            crossed: crossed(first, &[op]),
            cost,
        };
        let results = first.program[op].results.iter();
        let results = results.map(|&value| Given::Value(value)).collect();
        if !is_cat(first, op) {
            let cost = is_move.then(|| self.prices.copy(first, op));
            let read = read.into_iter().map(Given::Value).collect();
            return vec![way(read, results, cost.unwrap_or_default())];
        }
        let mut pieces = first.program[op].all_input_values();
        pieces.retain(|&value| first.maker(value).is_some());
        let cost = |stored: &[ValueId]| {
            let backend = self.prices.backend;
            backend.host_cost(first.program, op, stored)
        };
        let all = cost(&pieces);
        let copy = |&piece: &ValueId| {
            let mut others = pieces.clone();
            others.retain(|&other| first.ahead_of_views(other) != piece);
            let cost = cost(&others);
            let more = Cost {
                cycles: cost.cycles - all.cycles,
                dram_bytes: cost.dram_bytes - all.dram_bytes,
            };
            way(
                vec![Given::Value(piece)],
                vec![Given::Piece(piece, op)],
                more,
            )
        };
        let copies: Vec<Way> = read.iter().map(copy).collect();
        let read = read.iter().map(|&piece| Given::Piece(piece, op)).collect();
        [way(read, results, all)]
            .into_iter()
            .chain(copies)
            .collect()
    }

    /// Those of some values that ops of the program make.
    fn made(&self, mut values: Vec<ValueId>) -> BTreeSet<ValueId> {
        values.retain(|&value| self.first.maker(value).is_some());
        values.into_iter().collect()
    }
}

/// `Way::crossed` of some ops.
fn crossed(groups: &Groups, ops: &[OpId]) -> Vec<OpId> {
    let behind = ops.iter().flat_map(|&op| groups.crossed(op)).copied();
    behind.filter(|op| !ops.contains(op)).collect()
}

/// The ops of a kernel that read a value, also through moves: those among `computes`.
fn readers_inside(
    groups: &Groups,
    kernel: KernelId,
    value: ValueId,
    computes: &[OpId],
) -> BTreeSet<OpId> {
    let mut readers = BTreeSet::new();
    let mut open = vec![value];
    while let Some(value) = open.pop() {
        for &op in groups
            .readers(value)
            .iter()
            .filter(|&&op| groups.holds(kernel, op))
        {
            match groups.is_move(op) {
                true => open.extend(&groups.program[op].results),
                false => readers.extend(computes.contains(&op).then_some(op)),
            }
        }
    }
    readers
}

/// A kernel with a move more: one that its load does, or one that its store does for all that
/// read it. A slice alone is read in place, for nothing, but not beside the whole value: that is
/// then loaded twice.
fn moved<'a>(groups: &Groups<'a>, kernel: KernelId) -> Vec<Change<'a>> {
    let mut changes = vec![];
    let group = groups.group(kernel);
    let reads = groups.reads(kernel);
    for &value in &reads {
        let chain = groups.moves_ahead(value);
        for (nth, _) in chain
            .iter()
            .enumerate()
            .filter(|(_, &op)| !is_slice(groups, op) || reads.contains(&source(groups, op)))
        {
            let loaded = [&group[..], &chain[..=nth]].concat();
            changes.push(Change::new(groups, &[kernel], vec![loaded]));
        }
    }
    // A cat can be stored by a kernel that computes none of it (1.12).
    let own = group.iter().copied().filter(|&op| groups.is_move(op));
    let own = own.filter(|&op| is_cat(groups, op) || !groups.is_loaded(kernel, op));
    let given = groups.gives(kernel).into_iter();
    let behind = given.flat_map(|value| groups.readers(value)).copied();
    let behind = behind.filter(|&op| groups.is_move(op) && !groups.holds(kernel, op));
    for op in own.chain(behind).collect::<BTreeSet<OpId>>() {
        store(groups, kernel, op, &[], &mut changes);
    }
    changes
}

/// Has a kernel store what a move behind `ahead` gives, for all that read it: they do the move
/// no more. Then also what the moves behind that one give.
fn store<'a>(
    groups: &Groups<'a>,
    kernel: KernelId,
    op: OpId,
    ahead: &[OpId],
    changes: &mut Vec<Change<'a>>,
) {
    let chain = [ahead, &[op]].concat();
    let others = groups.holders(op).iter().copied();
    let others: Vec<KernelId> = others.filter(|&other| other != kernel).collect();
    let is_new = !others.is_empty() || !groups.holds(kernel, op);
    let is_free = others.iter().all(|&other| !groups.is_fixed(other));
    if is_new && is_free && !is_slice(groups, op) {
        let own = [&groups.group(kernel)[..], &chain].concat();
        let less = others.iter().map(|&other| without(groups, other, &[op]));
        let put = [own].into_iter().chain(less).collect();
        changes.push(Change::new(groups, &[&[kernel], &others[..]].concat(), put));
    }
    for &behind in groups.readers(groups.program[op].results[0]) {
        if groups.is_move(behind) && !groups.holds(kernel, behind) {
            store(groups, kernel, behind, &chain, changes);
        }
    }
}

/// A kernel without some of its ops: the others that it computes, and the moves that lead to or
/// from them.
fn without(groups: &Groups, kernel: KernelId, part: &[OpId]) -> Group {
    let is_left = |op: &OpId| groups.holds(kernel, *op) && !part.contains(op);
    let mut rest = without_moves(groups, groups.group(kernel));
    rest.retain(is_left);
    let mut nth = 0;
    while let Some(&op) = rest.get(nth) {
        let op = &groups.program[op];
        let read = op.all_input_values().into_iter();
        let makers = read.filter_map(|value| groups.maker(value));
        let made = op.results.iter();
        let readers = made.flat_map(|&value| groups.readers(value)).copied();
        for near in makers.chain(readers).filter(is_left) {
            if !rest.contains(&near) {
                rest.push(near);
            }
        }
        nth += 1;
    }
    rest
}

/// The ops of a group that compute something.
fn without_moves(groups: &Groups, group: &[OpId]) -> Group {
    let ops = group.iter().copied();
    ops.filter(|&op| !groups.is_move(op)).collect()
}

fn is_cat(groups: &Groups, op: OpId) -> bool {
    groups.program[op].target == ops::CAT
}

/// What a move moves.
fn source(groups: &Groups, op: OpId) -> ValueId {
    groups.ahead_of_views(groups.program[op].all_input_values()[0])
}

fn is_slice(groups: &Groups, op: OpId) -> bool {
    matches!(groups.move_of(op), Some(Move::Slice { .. }))
}

/// What `work` gives for each item, in their order.
fn in_parallel<T: Sync, R: Send>(
    threads: usize,
    items: &[T],
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(vec![]);
    thread::scope(|scope| {
        for _ in 0..threads.min(items.len()) {
            scope.spawn(|| loop {
                let nth = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(nth) else {
                    break;
                };
                let result = work(item);
                done.lock().expect("no work panics").push((nth, result));
            });
        }
    });
    let mut done = done.into_inner().expect("no work panics");
    done.sort_unstable_by_key(|&(nth, _)| nth);
    done.into_iter().map(|(_, result)| result).collect()
}
