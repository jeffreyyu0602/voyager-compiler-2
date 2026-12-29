//! Which ops of a region each kernel holds, and what follows from that: what it
//! reads and stores, and who waits for whom.
//!
//! The program is not changed. A group says no more than which ops are in one
//! kernel, so any set of them can be asked about.
use super::earlier::Earlier;
use super::stack::are_stored_as_one;
use super::writes::{clones_to_make, crossed, read_by};
use super::{Refusal, Unwritten};
use crate::codegen::backend::Backend;
use crate::codegen::bufferize::parts::shown;
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{Arg, IdMap, IdSet, Module, OpId, RegionId, Space, Type, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::{layout_of, part, reshaped, type_of, Move};
use crate::codegen::plan::Stretch;
use indexmap::IndexMap;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// The ops of one kernel, first to last: those a unit computes, and the moves its
/// loads and stores do. An op that several kernels compute, or a move that several
/// load, is in the group of each. Views are in none.
pub type Group = Vec<OpId>;

/// Names a group for good: one whose ops change is another one.
pub type KernelId = usize;

#[derive(Clone)]
pub struct Groups<'a> {
    pub program: &'a Module,
    region: Arc<Region>,
    /// By id; None for one that is gone.
    groups: Vec<Option<Arc<Group>>>,
    /// By place of an op, the kernels that hold it, in the order they stand in.
    holders: Vec<Arc<[KernelId]>>,
    order: Arc<Order>,
    /// The kernels that stay as they are, and the tile each has to have.
    fixed: Arc<IdMap<KernelId, Option<Vec<i64>>>>,
    pub unwritten: &'a [Unwritten],
}

/// The steps of some groups in an order in which each waits for earlier ones only. It
/// still holds for the steps that are left when others have changed.
#[derive(Default)]
struct Order {
    steps: IdMap<Step, usize>,
    /// By op, the place of the last step that did it.
    ops: IdMap<OpId, usize>,
}

/// What runs at one point of the program: a kernel, or an op on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Step {
    Kernel(KernelId),
    Host(OpId),
}

/// What the region says of its ops, read once.
struct Region {
    id: RegionId,
    places: IdMap<OpId, usize>,
    /// A cat is a move too, which `Move` does not have.
    moves: IdMap<OpId, Move>,
    /// By op, those that have to run behind it because one of the two writes a
    /// buffer the other one reads or writes.
    crossed: IdMap<OpId, Vec<OpId>>,
    /// The ops that have to share a kernel (1.6), but no views.
    together: Vec<Vec<OpId>>,
    /// By constant, those with the same contents, the first of them ahead.
    equal: IdMap<ValueId, Arc<[ValueId]>>,
    /// By value, the ops that read it, also through views, or a constant with its
    /// contents.
    readers: IdMap<ValueId, Arc<[OpId]>>,
    /// The constants that earlier programs store as they are.
    stored: IdSet<ValueId>,
    /// The moves that read a constant as a window of what is stored joined (`earlier`).
    /// The load of a kernel does them: no price tells what it costs that the elements of
    /// a window lie apart, so the CPU's would look free.
    windows: IdSet<OpId>,
    /// By matrix op that reads outliers, the quantize that packs them.
    outliers: IdMap<OpId, OpId>,
    /// `Backend::block`.
    block: i64,
}

/// The operands of a linear that hold its features, which a stack joins.
pub const WEIGHTS: [&str; 3] = ["weight", "bias", "weight_scale"];

impl<'a> Groups<'a> {
    /// Every op of `region` that a unit computes, in a group of its own or with those it
    /// has to share one with.
    ///
    /// * `contents`: by path of a constant that no program writes, what tells its
    ///   contents from others'.
    pub fn new(
        program: &'a Module,
        region: RegionId,
        dtypes: &Dtypes,
        backend: &dyn Backend,
        contents: &HashMap<String, String>,
        earlier: &Earlier,
        unwritten: &'a [Unwritten],
    ) -> std::result::Result<Self, Refusal> {
        let ops = &program[region].operations;
        let mut moves = IdMap::default();
        for &op in ops {
            if let Some(what) = program.move_of(&program[op])? {
                moves.insert(op, what);
            }
        }
        for clone in clones_to_make(program, ops) {
            // The CPU makes it where it stands.
            moves.remove(&clone);
        }
        let is_view = |op: &OpId| moves.get(op) == Some(&Move::View);
        let mut together = backend.must_share(program, dtypes);
        together.retain(|together| together.iter().all(|&op| program[op].parent == region));
        together
            .iter_mut()
            .for_each(|ops| ops.retain(|op| !is_view(op)));
        let equal = equal_constants(program, ops, contents);
        let readers = readers_through_views(program, ops, &moves, &equal);
        let paths = |op: &OpId| match &program[*op].args[..] {
            [Arg::Str(path)] if program[*op].target == ops::GET_ATTR => Some(path),
            _ => None,
        };
        let reads = |known: &dyn Fn(&String) -> bool| {
            let read = ops.iter().filter(|op| paths(op).is_some_and(known));
            read.map(|&op| program[op].results[0])
                .collect::<IdSet<ValueId>>()
        };
        let mut windowed = reads(&|path| earlier.joined.iter().any(|joined| joined.path == *path));
        let mut windows = IdSet::default();
        for &op in ops {
            let what = moves.contains_key(&op) || program[op].target == ops::CAT;
            let read = program[op].all_input_values();
            if what && !read.is_empty() && read.iter().all(|value| windowed.contains(value)) {
                windowed.extend(&program[op].results);
                windows.extend((!is_view(&op)).then_some(op));
            }
        }
        let read = Region {
            stored: reads(&|path| earlier.stored.contains(path)),
            windows,
            id: region,
            places: ops.iter().enumerate().map(|(at, &op)| (op, at)).collect(),
            block: backend.block(),
            crossed: crossed(program, ops, &moves),
            together,
            equal,
            readers,
            outliers: ops
                .iter()
                .filter_map(|&op| Some((op, packer(program, op)?)))
                .collect(),
            moves,
        };
        let groups = Self {
            program,
            region: Arc::new(read),
            groups: vec![],
            holders: vec![Arc::new([]); ops.len()],
            order: Arc::default(),
            fixed: Arc::default(),
            unwritten,
        };
        let mut single = vec![];
        for &op in ops {
            let moves = groups.is_view(op) || groups.is_move(op);
            if !moves && backend.has_unit(program, dtypes, op)? {
                let read = program[op].all_input_values().into_iter();
                let ahead = read.flat_map(|value| groups.windows_ahead(value));
                single.push([op].into_iter().chain(ahead).collect());
            }
        }
        let mut groups = groups.with(&[], single).0;
        let read = groups.region.clone();
        for ops in &read.together {
            let holders = ops.iter().flat_map(|&op| groups.holders(op));
            let holders: BTreeSet<KernelId> = holders.copied().collect();
            let holders: Vec<KernelId> = holders.into_iter().collect();
            let held = holders.iter().flat_map(|&kernel| groups.group(kernel));
            let all = held.chain(ops).copied().collect();
            groups = groups.with(&holders, vec![all]).0;
        }
        Ok(groups)
    }

    /// The groups with `put` in the place of those of `out`, and their ids.
    pub fn with(&self, out: &[KernelId], put: Vec<Group>) -> (Self, Vec<KernelId>) {
        let mut after = self.clone();
        for &kernel in out {
            let group = after.groups[kernel].take().expect("it is not gone yet");
            for &op in &*group {
                let held = after.holders(op).iter().copied();
                let held = held.filter(|&holder| holder != kernel).collect();
                after.holders[self.region.places[&op]] = held;
            }
        }
        let mut ids = vec![];
        for mut group in put {
            group.sort_unstable_by_key(|&op| self.place(op));
            group.dedup();
            let kernel = after.groups.len();
            after.groups.push(Some(Arc::new(group.clone())));
            for op in group {
                let mut held = [after.holders(op), &[kernel]].concat();
                held.sort_by_key(|&holder| after.stand(holder));
                after.holders[self.region.places[&op]] = held.into();
            }
            ids.push(kernel);
        }
        (after, ids)
    }

    /// Has a kernel stay as it is, so that it takes part in nothing (9.4), with this tile
    /// if one is given.
    pub fn fix(&mut self, kernel: KernelId, tile: Option<Vec<i64>>) {
        Arc::make_mut(&mut self.fixed).insert(kernel, tile);
    }
    pub fn is_fixed(&self, kernel: KernelId) -> bool {
        self.fixed.contains_key(&kernel)
    }
    /// The tile that a kernel has to have, if there is one.
    pub fn tile_of(&self, kernel: KernelId) -> Option<&Vec<i64>> {
        self.fixed.get(&kernel)?.as_ref()
    }

    /// The kernels, in the order they stand in.
    pub fn kernels(&self) -> Vec<KernelId> {
        let mut kernels: Vec<_> = (0..self.groups.len()).collect();
        kernels.retain(|&kernel| self.has(kernel));
        kernels.sort_by_key(|&kernel| self.stand(kernel));
        kernels
    }
    /// Whether a kernel is still there.
    pub fn has(&self, kernel: KernelId) -> bool {
        self.groups[kernel].is_some()
    }
    pub fn group(&self, kernel: KernelId) -> &Group {
        self.groups[kernel].as_ref().expect("it is not gone")
    }
    pub fn shared_group(&self, kernel: KernelId) -> Arc<Group> {
        self.groups[kernel].clone().expect("it is not gone")
    }
    /// A kernel stands where its last op does; of two at one place the one that
    /// starts earlier is the first.
    pub fn stand(&self, kernel: KernelId) -> (usize, usize) {
        let group = self.group(kernel);
        let place = |op: Option<&OpId>| op.map_or(0, |&op| self.place(op));
        (place(group.last()), place(group.first()))
    }

    /// The ops of the region, first to last.
    pub fn ops(&self) -> &'a [OpId] {
        &self.program[self.region.id].operations
    }
    pub fn place(&self, op: OpId) -> usize {
        self.region.places[&op]
    }
    /// The kernels that hold an op.
    pub fn holders(&self, op: OpId) -> &[KernelId] {
        let place = self.region.places.get(&op);
        place.map_or(&[], |&place| &self.holders[place])
    }
    pub fn holds(&self, kernel: KernelId, op: OpId) -> bool {
        self.holders(op).contains(&kernel)
    }

    /// The quantize whose outliers a kernel packs, or that a matrix op of it reads.
    pub fn outliers(&self, kernel: KernelId) -> Option<OpId> {
        if self.region.outliers.is_empty() {
            return None;
        }
        let mut group = self.group(kernel).iter();
        group.find_map(|op| match self.program[*op].target {
            ops::QUANTIZE_MX_OUTLIER => Some(*op),
            _ => self.region.outliers.get(op).copied(),
        })
    }
    /// The kernels with a matrix op that reads the outliers of a quantize.
    fn outlier_readers(&self, packs: OpId) -> impl Iterator<Item = KernelId> + '_ {
        let reads = self.region.outliers.iter();
        let reads = reads.filter(move |(_, &own)| own == packs);
        reads.flat_map(|(&op, _)| self.holders(op)).copied()
    }
    /// The one of these that stands first.
    pub fn first_reader(&self, packs: OpId) -> Option<KernelId> {
        let readers = self.outlier_readers(packs);
        readers.min_by_key(|&kernel| self.stand(kernel))
    }
    /// The kernels that pack the outliers of a quantize or read them.
    pub fn with_outliers(&self, packs: OpId) -> Vec<KernelId> {
        let packers = self.holders(packs).iter().copied();
        packers.chain(self.outlier_readers(packs)).collect()
    }

    /// Whether an op gives the same elements in the same order.
    pub fn is_view(&self, op: OpId) -> bool {
        self.region.moves.get(&op) == Some(&Move::View)
    }
    /// Whether it moves elements and computes nothing.
    pub fn is_move(&self, op: OpId) -> bool {
        let moves = self.region.moves.get(&op);
        self.program[op].target == ops::CAT || moves.is_some_and(|what| *what != Move::View)
    }
    pub fn move_of(&self, op: OpId) -> Option<&Move> {
        self.region.moves.get(&op)
    }

    /// These ops with the moves that lie between them (2.2).
    pub fn linked(&self, ops: &[OpId]) -> Group {
        let mut group = ops.to_vec();
        for &op in ops {
            self.leads_to(op, ops, &mut group);
        }
        group
    }
    /// Whether moves lead from what an op gives to one of `ops`. Adds them to `group`.
    fn leads_to(&self, op: OpId, ops: &[OpId], group: &mut Group) -> bool {
        let mut leads = false;
        let results = self.program[op].results.iter();
        for &reader in results.flat_map(|&value| self.readers(value)) {
            let inside = ops.contains(&reader);
            if inside || self.is_move(reader) && self.leads_to(reader, ops, group) {
                leads = true;
                if !inside {
                    group.push(reader);
                }
            }
        }
        leads
    }

    /// What a value is a view of, or itself; of a constant the first with its contents.
    pub fn ahead_of_views(&self, value: ValueId) -> ValueId {
        match self.program.maker(value) {
            Some(op) if self.is_view(op) => {
                self.ahead_of_views(self.program[op].all_input_values()[0])
            }
            _ => self.equal_to(value).first().copied().unwrap_or(value),
        }
    }
    /// The constants with the contents of one, itself too; none for what is no constant.
    pub fn equal_to(&self, value: ValueId) -> &[ValueId] {
        self.region.equal.get(&value).map_or(&[], |equal| equal)
    }
    /// The op of the region that makes a value, seen through views.
    pub fn maker(&self, value: ValueId) -> Option<OpId> {
        let maker = self.program.maker(self.ahead_of_views(value));
        maker.filter(|op| self.region.places.contains_key(op))
    }
    /// The ops that read a value, also through views, or a constant with its contents.
    pub fn readers(&self, value: ValueId) -> &[OpId] {
        let known = self.region.readers.get(&value);
        known.map_or(&[], |readers| readers)
    }

    /// Whether the kernel makes a value itself, or a view of one it makes.
    pub fn is_inside(&self, kernel: KernelId, value: ValueId) -> bool {
        self.maker(value).is_some_and(|op| self.holds(kernel, op))
    }
    /// The values that a kernel reads from outside, in the order it first does. One it
    /// reads through views is itself among them, so that two views of it are one.
    pub fn reads(&self, kernel: KernelId) -> Vec<ValueId> {
        let mut read = vec![];
        for &op in self.group(kernel) {
            for value in self.program[op].all_input_values() {
                let value = self.ahead_of_views(value);
                if !self.is_inside(kernel, value) && !read.contains(&value) {
                    read.push(value);
                }
            }
        }
        read
    }
    /// The values that a kernel stores, in the order it makes them.
    pub fn gives(&self, kernel: KernelId) -> Vec<ValueId> {
        let made = self
            .group(kernel)
            .iter()
            .filter(|&&op| self.makes(op) == Some(kernel));
        let values = made.flat_map(|&op| &self.program[op].results).copied();
        values.filter(|&value| self.is_stored(value)).collect()
    }

    /// The cat of the CPU in whose memory a value lies, whether a kernel or the CPU makes it, and
    /// which piece of it that is: the first cat that takes all of the value, in one dtype with
    /// its other pieces, and there each view of the value is one of the memory too. The loop
    /// nests put it there (`bufferize::places`).
    ///
    /// None for the result of a linear that its kernel stores as one with others' (2.4).
    pub fn cat_of(&self, value: ValueId) -> Option<(OpId, usize)> {
        let readers = self.readers(value).iter().copied();
        let is_cat = |&op: &OpId| self.program[op].target == ops::CAT && self.is_hosted(op);
        let mut cats = readers.filter(is_cat).peekable();
        if cats.peek().is_some() && (!self.is_made_anew(value) || self.is_stored_with_others(value))
        {
            return None;
        }
        cats.find_map(|op| {
            let pieces: Vec<ValueId> = self.program[op].arg("tensors").ok()?;
            let dtype = |value: ValueId| self.program[value].typ.dtype();
            if pieces.iter().any(|&one| dtype(one) != dtype(pieces[0])) {
                return None;
            }
            let is_it = |&piece: &ValueId| self.ahead_of_views(piece) == value;
            let nth = pieces.iter().position(is_it)?;
            let whole = self.alone(self.program[op].results[0]);
            let there = self.part_of(op, nth, &whole)?;
            self.fits(value, pieces[nth], &there).then_some((op, nth))
        })
    }
    /// Whether a value is made anew, or replaces a part of one that is.
    fn is_made_anew(&self, value: ValueId) -> bool {
        self.program.maker(value).is_some_and(|op| {
            let op = &self.program[op];
            match op.is_update() {
                true => self.is_made_anew(self.ahead_of_views(op.all_input_values()[0])),
                false => op.makes_anew(),
            }
        })
    }
    /// Whether a value is the result of a linear that its kernel stores as one with others'.
    fn is_stored_with_others(&self, value: ValueId) -> bool {
        let is_matrix = |op: &OpId| self.program[*op].target.is_matrix();
        let maker = self.program.maker(value).filter(is_matrix);
        let Some(kernel) = maker.and_then(|op| self.makes(op)) else {
            return false;
        };
        let body = self.group(kernel);
        let linears: Vec<OpId> = body.iter().copied().filter(is_matrix).collect();
        let is_given = |&op: &OpId| self.is_stored(self.program[op].results[0]);
        linears.iter().all(is_given)
            && are_stored_as_one(self.program, body, &linears, self.region.block)
    }
    /// Whether a value can lie where its view `piece` lies as `there`: in its own shape, or
    /// if all that reads it goes through this view, in that one.
    fn fits(&self, value: ValueId, piece: ValueId, there: &Type) -> bool {
        match reshaped(there, self.program[value].typ.shape()) {
            Ok(there) => self.is_seen_in(value, &there),
            Err(_) => self.is_read_as(value, piece) && self.is_seen_in(piece, there),
        }
    }
    /// The type of a piece of a cat that lies as `whole`.
    fn part_of(&self, cat: OpId, nth: usize, whole: &Type) -> Option<Type> {
        let cat = &self.program[cat];
        let pieces: Vec<ValueId> = cat.arg("tensors").ok()?;
        let shape = self.program[pieces[nth]].typ.shape();
        let dim: i64 = cat.arg("dim").ok()?;
        let dim = dim.rem_euclid(shape.len() as i64) as usize;
        Some(part(whole, dim, shape[dim]))
    }
    /// Whether each view of a value that lies as `there` is a view of this memory.
    fn is_seen_in(&self, value: ValueId, there: &Type) -> bool {
        let mut views = self.program[value].users.iter().copied();
        let sees = |op: OpId| {
            let result = self.program[op].results[0];
            let seen = type_of(&self.program[op], there, &self.program[result].typ);
            matches!(seen, Ok(Some(seen)) if self.is_seen_in(result, &seen))
        };
        let is_view = |op: OpId| self.program[op].results.len() == 1 && self.is_in_place(op);
        views.all(|op| !is_view(op) || sees(op))
    }
    /// Whether all that reads a value are views that end in `view`.
    fn is_read_as(&self, value: ValueId, view: ValueId) -> bool {
        self.program[value].users.iter().all(|&op| {
            let seen = self.program[op].results.first();
            let is_end = |&seen: &ValueId| seen == view || self.is_read_as(seen, view);
            self.is_view(op) && seen.is_some_and(is_end)
        })
    }

    /// How a value that a kernel stores lies in its place: that of a piece of a cat that the
    /// CPU makes is in the cat, which can be a piece itself. None if it lies in one piece.
    pub fn longest_run(&self, value: ValueId) -> Option<Stretch> {
        let (op, nth) = self.cat_of(value)?;
        let cat = &self.program[op];
        let pieces: Vec<ValueId> = cat.arg("tensors").ok()?;
        let shape = self.program[pieces[nth]].typ.shape();
        let dim: i64 = cat.arg("dim").ok()?;
        let dim = dim.rem_euclid(shape.len() as i64) as usize;
        let whole = cat.results[0];
        let behind = |shape: &[i64]| shape[dim..].iter().product();
        let own = Stretch {
            length: behind(shape),
            pitch: behind(self.program[whole].typ.shape()),
        };
        let own = (own.length < shape.iter().product()).then_some(own);
        Stretch::nested(own, self.longest_run(whole))
    }

    /// How a value that a kernel reads lies in DRAM: a slice is read where the whole value
    /// lies. None if it lies in one piece.
    pub fn input_run(&self, value: ValueId) -> Option<Stretch> {
        let mut made = self.ahead_of_views(value);
        while let Some(op) = self.program.maker(made).filter(|&op| self.is_in_place(op)) {
            made = self.ahead_of_views(self.program[op].all_input_values()[0]);
        }
        let in_cat = self.longest_run(made);
        let typ = self.in_dram(value);
        let dims = typ.shape().iter().copied().zip(layout_of(&typ).strides);
        let mut dims: Vec<(i64, i64)> = dims.filter(|&(size, _)| size != 1).collect();
        dims.sort_by_key(|&(_, stride)| stride);
        let mut length = 1;
        let mut dims = dims.into_iter();
        let own = dims.find_map(|(size, pitch)| {
            let own = (pitch != length).then_some(Stretch { length, pitch });
            length *= size;
            own
        });
        Stretch::nested(own, in_cat)
    }
    /// Whether what an op gives is read where its operand lies: that of a view, or of a slice
    /// that no kernel stores.
    fn is_in_place(&self, op: OpId) -> bool {
        let is_shown = matches!(shown(self.program, &self.program[op]), Ok(Some(_)));
        self.is_view(op) || (is_shown && self.makes(op).is_none())
    }
    /// The type of a value in a buffer of its own.
    fn alone(&self, value: ValueId) -> Type {
        let typ = self.program[value].typ.clone();
        let Type::Tensor { shape, dtype } = typ else {
            return typ;
        };
        Type::Memref {
            shape,
            dtype,
            space: Space::Dram,
            layout: None,
        }
    }
    /// The type of a value as it lies in DRAM.
    fn in_dram(&self, value: ValueId) -> Type {
        let (typ, whole) = (&self.program[value].typ, self.alone(value));
        let Some(op) = self.program.maker(value) else {
            return whole;
        };
        if !self.is_in_place(op) {
            return whole;
        }
        let operation = &self.program[op];
        let from = self.in_dram(operation.all_input_values()[0]);
        let seen = type_of(operation, &from, typ).ok().flatten();
        seen.unwrap_or(whole)
    }

    /// The kernel whose value the others read, of those that hold an op. None for
    /// a move that only loads do: its other readers need it from the CPU. None too for a
    /// slice of a value that is stored whole, which they read in place.
    pub fn makes(&self, op: OpId) -> Option<KernelId> {
        let is_slice = matches!(self.move_of(op), Some(Move::Slice { .. }));
        if is_slice && self.is_stored_whole(self.program[op].all_input_values()[0]) {
            return None;
        }
        let mut holders = self.holders(op).iter().copied();
        holders.find(|&kernel| self.program[op].target == ops::CAT || !self.is_loaded(kernel, op))
    }
    /// Whether a load of the kernel does an op: it moves what comes from outside.
    pub fn is_loaded(&self, kernel: KernelId, op: OpId) -> bool {
        self.is_move(op)
            && self.program[op]
                .all_input_values()
                .into_iter()
                .all(|value| {
                    let maker = self.maker(value).filter(|&maker| self.holds(kernel, maker));
                    maker.is_none_or(|maker| self.is_loaded(kernel, maker))
                })
    }
    /// The ops of 1.6 that some of `group` belong to.
    pub fn together<'g>(&'g self, group: &'g [OpId]) -> impl Iterator<Item = &'g Vec<OpId>> {
        let sets = self.region.together.iter();
        sets.filter(|ops| ops.iter().any(|op| group.contains(op)))
    }

    /// The constants among what a kernel reads that its linears take as weights, biases or
    /// scales, each with whether it can be stored in another form: a bias always, the
    /// others if nothing else reads them, or only linears that stack alike (2.7).
    pub fn weights(&self, kernel: KernelId) -> Vec<(ValueId, bool)> {
        let linears = self.group(kernel).iter();
        let linears: Vec<OpId> = linears
            .copied()
            .filter(|&op| self.program.is_linear(op))
            .collect();
        let operands = linears
            .iter()
            .flat_map(|&op| self.program[op].named_values());
        let mut weights = vec![];
        for (name, mut value) in operands.filter(|(name, _)| WEIGHTS.contains(name)) {
            value = self.ahead_of_views(value);
            while let Some(op) = self.maker(value).filter(|&op| self.holds(kernel, op)) {
                let Some(&source) = self.program[op].all_input_values().first() else {
                    break;
                };
                value = self.ahead_of_views(source);
            }
            if !self.equal_to(value).is_empty() {
                let is_free = !self.region.stored.contains(&value)
                    && (self.is_read_by_one(value, kernel)
                        || self.are_stacked_alike(value, kernel, &linears));
                weights.push((value, name == "bias" || is_free));
            }
        }
        weights
    }
    /// Whether each other linear that reads a weight has the same neighbours as the stack of
    /// `linears`: on its own input, linears with the weights of all of them. An example are
    /// `q`, `k` and `v` of a model that sees several images.
    fn are_stacked_alike(&self, weight: ValueId, kernel: KernelId, linears: &[OpId]) -> bool {
        let is_linear = |op: OpId| self.program.is_linear(op) && !self.is_hosted(op);
        let weight_of = |op: OpId| {
            let mut operands = self.program[op].named_values().into_iter();
            let weight = operands.find(|(name, _)| *name == "weight");
            weight.map(|(_, value)| self.ahead_of_views(value))
        };
        let has_neighbours = |reader: OpId| {
            let input = self.program[reader].all_input_values()[0];
            let neighbours = self.readers(self.ahead_of_views(input)).iter();
            let neighbours = neighbours.filter(|&&op| is_linear(op));
            let read: HashSet<_> = neighbours.map(|&op| weight_of(op)).collect();
            linears.iter().all(|&op| read.contains(&weight_of(op)))
        };
        let others = self.readers(weight).iter().copied();
        let mut others = others.filter(|&op| self.holders(op) != [kernel]);
        linears.len() > 1 && others.all(|op| is_linear(op) && has_neighbours(op))
    }
    /// Whether one kernel reads a value and nothing else does.
    fn is_read_by_one(&self, value: ValueId, kernel: KernelId) -> bool {
        let mut readers = self.readers(value).iter().copied();
        readers.all(|op| self.holders(op) == [kernel] && !self.is_hosted(op))
    }

    /// The moves of a kernel, chain by chain: those its loads do ahead of an op, and
    /// those its store does.
    pub fn chains(&self, kernel: KernelId) -> Vec<Vec<OpId>> {
        let mut chains = vec![];
        for &op in self.group(kernel) {
            let loads = self.is_loaded(kernel, op);
            let operands = self.program[op].all_input_values().into_iter();
            if !loads {
                chains.extend(operands.map(|value| self.chain_in(kernel, value, true)));
            }
            let results = self.program[op].results.iter();
            let mut readers = results.flat_map(|&value| self.readers(value));
            if self.is_move(op) && !loads && !readers.any(|&reader| self.holds(kernel, reader)) {
                let ahead = self.chain_in(kernel, self.program[op].all_input_values()[0], false);
                chains.push([&[op], &ahead[..]].concat());
            }
        }
        let is_window = |op: &OpId| self.region.windows.contains(op);
        chains.retain(|chain| !chain.is_empty() && !chain.iter().any(is_window));
        chains
    }
    /// The moves that make a value of what is stored joined.
    fn windows_ahead(&self, value: ValueId) -> Vec<OpId> {
        let maker = self.maker(value).filter(|&op| self.is_move(op));
        let Some(op) = maker else {
            return vec![];
        };
        let operands = self.program[op].all_input_values().into_iter();
        let ahead: Vec<OpId> = operands
            .flat_map(|value| self.windows_ahead(value))
            .collect();
        match self.region.windows.contains(&op) || !ahead.is_empty() {
            true => [vec![op], ahead].concat(),
            false => vec![],
        }
    }
    /// The moves inside a kernel that make a value, all done by its loads or none.
    fn chain_in(&self, kernel: KernelId, value: ValueId, loaded: bool) -> Vec<OpId> {
        let maker = self.maker(value).filter(|&op| {
            self.holds(kernel, op) && self.is_move(op) && self.is_loaded(kernel, op) == loaded
        });
        let Some(op) = maker else {
            return vec![];
        };
        let operands = self.program[op].all_input_values().into_iter();
        let ahead = operands.flat_map(|value| self.chain_in(kernel, value, loaded));
        [op].into_iter().chain(ahead).collect()
    }

    /// Whether anyone reads a value from DRAM.
    fn is_stored(&self, value: ValueId) -> bool {
        let maker = self.maker(value);
        self.readers(value).iter().copied().any(|reader| {
            let holders = self.holders(reader);
            // One that holds the maker reads its own copy.
            let copies = |kernel: &usize| maker.is_some_and(|maker| self.holds(*kernel, maker));
            !holders.iter().all(copies) || self.is_hosted(reader)
        })
    }
    /// Whether a kernel stores a value for more than the slices that it makes itself.
    fn is_stored_whole(&self, value: ValueId) -> bool {
        let value = self.ahead_of_views(value);
        let maker = self.maker(value);
        self.readers(value).iter().copied().any(|reader| {
            let holders = self.holders(reader);
            let makes_itself =
                |kernel: &KernelId| maker.is_some_and(|maker| self.holds(*kernel, maker));
            let is_slice = matches!(self.move_of(reader), Some(Move::Slice { .. }));
            holders.is_empty()
                || !holders.iter().all(makes_itself)
                || !is_slice && self.is_hosted(reader)
        })
    }
    /// Whether the CPU runs an op: no unit computes it, or it is a move that
    /// someone reads and no kernel does for him.
    pub fn is_hosted(&self, op: OpId) -> bool {
        match self.is_move(op) {
            true => self.makes(op).is_none() && self.is_stored(self.program[op].results[0]),
            false => self.holders(op).is_empty(),
        }
    }

    /// The moves that make a value and that no store does, the last one first; of a cat
    /// also those that make its pieces.
    pub fn moves_ahead(&self, value: ValueId) -> Vec<OpId> {
        let maker = self.maker(value);
        let Some(op) = maker.filter(|&op| self.is_move(op) && self.makes(op).is_none()) else {
            return vec![];
        };
        let mut moves = vec![op];
        for operand in self.program[op].all_input_values() {
            moves.extend(self.moves_ahead(operand));
        }
        moves
    }
    /// The moves of the CPU that a value goes through.
    pub fn copies_behind(&self, value: ValueId) -> Vec<OpId> {
        let mut moves = vec![];
        for &op in self.readers(value) {
            if self.is_move(op) && self.is_hosted(op) {
                moves.push(op);
                moves.extend(self.copies_behind(self.program[op].results[0]));
            }
        }
        moves
    }

    /// Whether only kernels of `waiting` read what a move of the CPU gives.
    pub fn waits(&self, op: OpId, waiting: &BTreeSet<KernelId>) -> bool {
        let readers = self.readers(self.program[op].results[0]).iter();
        readers.copied().all(|reader| match self.is_hosted(reader) {
            true => self.is_move(reader) && self.waits(reader, waiting),
            false => self
                .holders(reader)
                .iter()
                .all(|kernel| waiting.contains(kernel)),
        })
    }

    /// Whether an op on the CPU reads a value, also moved, or the program returns it.
    pub fn is_read_by_cpu(&self, value: ValueId) -> bool {
        let readers = self.readers(value).iter().copied();
        let mut hosted = readers.filter(|&reader| self.is_hosted(reader));
        hosted.any(|reader| {
            !self.is_move(reader) || self.is_read_by_cpu(self.program[reader].results[0])
        })
    }

    /// Puts the steps in order, so that `is_behind` can tell. It has to be done again
    /// when kernels were joined. The groups have to be free of cycles.
    pub fn put_in_order(&mut self) {
        let mut order = Order::default();
        // Each with the steps that wait for it, of which those left are not placed yet.
        let mut open: Vec<(Step, Vec<Step>)> = vec![];
        let mut seen = IdSet::default();
        let mut done = vec![];
        for step in self.ops().iter().flat_map(|&op| self.steps_of(op)) {
            open.extend(seen.insert(step).then(|| (step, self.behind(step))));
            while let Some((step, behind)) = open.last_mut() {
                match behind.pop() {
                    Some(next) if seen.insert(next) => open.push((next, self.behind(next))),
                    Some(_) => {}
                    None => {
                        done.push(*step);
                        open.pop();
                    }
                }
            }
        }
        for (place, &step) in done.iter().rev().enumerate() {
            order.steps.insert(step, place);
            for &op in self.ops_of(&step) {
                order.ops.insert(op, place);
            }
        }
        self.order = Arc::new(order);
    }
    /// The last step that a kernel can wait for, by its place in the order: the steps that
    /// did its ops when they were put in order, and those it reads from now. A copy that the
    /// CPU did not make then has no place, so what it copies counts. What stands behind that
    /// step leads back to the kernel only through another new one with a later such step,
    /// which finds the same cycle.
    pub fn last_ahead(&self, kernel: KernelId) -> Option<usize> {
        let own = self.group(kernel).iter();
        let own = own.filter_map(|op| self.order.ops.get(op));
        let mut last = own.max().copied();
        let mut open = self.reads(kernel);
        while let Some(value) = open.pop() {
            let Some(op) = self.maker(value) else {
                continue;
            };
            let step = self.makes(op).map_or(Step::Host(op), Step::Kernel);
            match self.order.steps.get(&step) {
                Some(&place) => last = last.max(Some(place)),
                None if self.is_move(op) => open.extend(self.program[op].all_input_values()),
                None => {}
            }
        }
        last
    }
    /// Whether a step stands behind a place in the order.
    pub fn is_behind(&self, step: Step, place: Option<usize>) -> bool {
        let own = self.order.steps.get(&step);
        own.zip(place).is_some_and(|(own, place)| *own > place)
    }
    fn ops_of<'s>(&'s self, step: &'s Step) -> &'s [OpId] {
        match step {
            Step::Kernel(kernel) => self.group(*kernel),
            Step::Host(op) => std::slice::from_ref(op),
        }
    }

    /// The steps of the region, each once. A view is none: it is there with its source.
    pub fn steps(&self) -> BTreeSet<Step> {
        let ops = self.ops().iter().filter(|&&op| !self.is_view(op));
        ops.flat_map(|&op| self.steps_of(op)).collect()
    }
    /// As `stand`.
    pub fn stand_of(&self, step: Step) -> (usize, usize) {
        match step {
            Step::Kernel(kernel) => self.stand(kernel),
            Step::Host(op) => (self.place(op), self.place(op)),
        }
    }
    /// The kernels that hold an op, and the CPU if it runs it.
    fn steps_of(&self, op: OpId) -> impl Iterator<Item = Step> + '_ {
        let host = self.is_hosted(op).then_some(Step::Host(op));
        self.holders(op)
            .iter()
            .map(|&kernel| Step::Kernel(kernel))
            .chain(host)
    }
    /// The steps that have to run behind one, some more than once: those that read what it
    /// gives, and those that `crossed` tells.
    pub fn behind(&self, step: Step) -> Vec<Step> {
        let values = match step {
            Step::Kernel(kernel) => self.gives(kernel),
            Step::Host(op) => self.program[op].results.clone(),
        };
        let mut behind = vec![];
        for value in values {
            let maker = self.maker(value);
            let copies = |step: &Step| match step {
                Step::Kernel(kernel) => maker.is_some_and(|maker| self.holds(*kernel, maker)),
                Step::Host(_) => false,
            };
            let readers = self.readers(value).iter().copied();
            let steps = readers.flat_map(|reader| self.steps_of(reader));
            behind.extend(steps.filter(|step| !copies(step)));
        }
        let crossed = self.ops_of(&step).iter().flat_map(|&op| self.crossed(op));
        behind.extend(crossed.flat_map(|&op| self.steps_of(op)));
        behind
    }
    /// The ops that run behind an op since one of the two writes a buffer that the
    /// other one reads or writes.
    pub fn crossed(&self, op: OpId) -> &[OpId] {
        self.region.crossed.get(&op).map_or(&[], |behind| behind)
    }
}

/// The quantize that packs the outliers which an op reads.
fn packer(program: &Module, op: OpId) -> Option<OpId> {
    let named = program[op].named_values().into_iter();
    let (_, mut value) = named.clone().find(|(name, _)| *name == ops::OUTLIERS[0])?;
    loop {
        let maker = program.maker(value)?;
        if program[maker].target == ops::QUANTIZE_MX_OUTLIER {
            return Some(maker);
        }
        value = *program[maker].all_input_values().first()?;
    }
}

/// By constant among what some ops read, those of equal contents.
fn equal_constants(
    program: &Module,
    ops: &[OpId],
    contents: &HashMap<String, String>,
) -> IdMap<ValueId, Arc<[ValueId]>> {
    let mut alike: IndexMap<String, Vec<ValueId>> = IndexMap::new();
    for &op in ops
        .iter()
        .filter(|&&op| program[op].target == ops::GET_ATTR)
    {
        let (path, value) = (&program[op].args[0], program[op].results[0]);
        let known = matches!(path, Arg::Str(path) if contents.contains_key(path));
        if let (true, Arg::Str(path)) = (known, path) {
            let key = format!("{} {}", contents[path], program[value].typ);
            alike.entry(key).or_default().push(value);
        }
    }
    let classes = alike.into_values().map(Arc::<[ValueId]>::from);
    let each =
        classes.flat_map(|class| class.to_vec().into_iter().map(move |v| (v, class.clone())));
    each.collect()
}

/// `Region::readers` of all values that some ops read or make.
fn readers_through_views(
    program: &Module,
    ops: &[OpId],
    moves: &IdMap<OpId, Move>,
    equal: &IdMap<ValueId, Arc<[ValueId]>>,
) -> IdMap<ValueId, Arc<[OpId]>> {
    let mut readers: IdMap<ValueId, Vec<OpId>> = IdMap::default();
    // Last to first, so that the readers of a view are known before those of its source.
    for &op in ops.iter().rev() {
        let through = match moves.get(&op) {
            Some(Move::View) => {
                let result = program[op].results[0];
                readers.get(&result).cloned().unwrap_or_default()
            }
            _ => vec![op],
        };
        let read: BTreeSet<ValueId> = read_by(program, op).into_iter().collect();
        for value in read {
            let known = readers.entry(value).or_default();
            known.splice(..0, through.iter().copied());
        }
    }
    let mut shared: IdMap<ValueId, Arc<[OpId]>> = IdMap::default();
    for class in equal.values() {
        if !shared.contains_key(&class[0]) {
            let own = class.iter().filter_map(|value| readers.remove(value));
            let all: Arc<[OpId]> = own.flatten().collect();
            shared.extend(class.iter().map(|&value| (value, all.clone())));
        }
    }
    let others = readers.into_iter();
    shared.extend(others.map(|(value, readers)| (value, readers.into())));
    shared
}
