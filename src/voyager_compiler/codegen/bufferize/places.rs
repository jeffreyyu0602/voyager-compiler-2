//! Decides where each tensor of the function lies: in a buffer of its own, or
//! in that of another one. MLIR's one-shot bufferization.
//!
//! A place is tried, and kept if every op then still finds in memory what it
//! reads (`walk`). So there is one rule for what is allowed,
//! and none for each kind of op.
use super::kernel::{block_seen_as, sizes};
use super::parts::{given_by, place_of, reads_of, replaced, shown, Replaced};
use super::walk::{loads_of, stores_of};
use super::{Dtypes, Kernel, Kernels, Lowering, Pieces};
use crate::codegen::ir::module::{
    Arg, Module, OpId, Operation, RegionId, Result, Source, Type, ValueId,
};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::{self, has_view, Move};
use crate::codegen::plan::{Buffer, DmaCopy, End, Moves};
use std::collections::{HashMap, HashSet};

/// A value that has no buffer of its own.
#[derive(Clone, PartialEq)]
pub struct Place {
    /// It lies in the memory of this value.
    pub of: ValueId,
    /// The part of it: a dim, and where the part starts along it. None for all.
    pub part: Option<(usize, Arg)>,
    /// The shape of the part, which the value can see in another one.
    pub shape: Vec<i64>,
    /// Blocks of rows of it, by the first dim of the value: the first row of each, in a table
    /// that the program computes.
    pub blocks: Option<ValueId>,
}

impl Place {
    /// All of `of`, or a part of it, in this shape.
    pub fn new(of: ValueId, part: Option<(usize, Arg)>, shape: Vec<i64>) -> Self {
        Self {
            of,
            part,
            shape,
            blocks: None,
        }
    }
}

pub struct Places<'a> {
    pub(super) module: &'a Module,
    dtypes: &'a Dtypes,
    pub(super) kernels: &'a Kernels,
    pieces: &'a Pieces,
    lowering: &'a dyn Lowering,
    /// The loads and stores of the kernels, by what they load or store.
    copies: HashMap<ValueId, Vec<(&'a Buffer, &'a DmaCopy)>>,
    pub(super) function: RegionId,
    pub(super) places: HashMap<ValueId, Place>,
    /// The values that views give, which hold nothing themselves.
    pub(super) views: HashSet<ValueId>,
    /// The results that a kernel stores in the shape of their place, not in their
    /// own.
    regrouped: HashSet<ValueId>,
    /// By value, those that lie in it or in a part of it.
    inside: HashMap<ValueId, Vec<ValueId>>,
    /// The inputs and parameters, which hold something before the first op.
    pub(super) state: HashSet<ValueId>,
    /// By value, the ops that read or make it, and the branches around them.
    pub(super) touching: HashMap<ValueId, Vec<OpId>>,
    /// By the op, the tensors it reads.
    pub(super) reads: HashMap<OpId, Vec<ValueId>>,
    /// By the update, the part it replaces.
    pub(super) replaced: HashMap<OpId, Replaced>,
    /// By value, how many rows its buffer has behind its own, which the last blocks reach into.
    pub(super) spare: HashMap<ValueId, i64>,
}

impl<'a> Places<'a> {
    pub fn decide(
        module: &'a Module,
        dtypes: &'a Dtypes,
        kernels: &'a Kernels,
        pieces: &'a Pieces,
        lowering: &'a dyn Lowering,
        function: RegionId,
    ) -> Result<Self> {
        let mut places = Self {
            module,
            dtypes,
            kernels,
            pieces,
            lowering,
            copies: copies_of(module, kernels),
            function,
            places: HashMap::new(),
            views: HashSet::new(),
            regrouped: HashSet::new(),
            inside: HashMap::new(),
            state: module[function].arguments.iter().copied().collect(),
            touching: HashMap::new(),
            reads: HashMap::new(),
            replaced: HashMap::new(),
            spare: HashMap::new(),
        };
        let all = places.operations(function);
        for &op in &all {
            places.note(op)?;
        }
        for &op in &all {
            if places.renames(&module[op])? {
                places.see(op, None);
            }
        }
        // An update that copies a whole cache costs more than a slice that is
        // copied, so updates come first.
        for &op in &all {
            if module[op].is_update() {
                places.update(op);
            }
        }
        for &op in &all {
            let is_view = module[op].results.iter().any(|&v| places.is_view(v));
            if let Some(part) = shown(module, &module[op])?.filter(|_| !is_view) {
                places.see(op, Some(part));
            }
        }
        for &op in &all {
            match module[op].target {
                ops::GATHER_BLOCKS | ops::INDEX_SELECT => places.gather(op),
                ops::SCATTER_BLOCKS => places.scatter(op)?,
                ops::CAT => places.join(op)?,
                ops::COPY_ => places.keep(op)?,
                ops::IF => places.give(op)?,
                _ => places.keep_part(op)?,
            }
        }
        places.repeat(function, &HashMap::new(), &mut HashMap::new());
        Ok(places)
    }

    /// Notes what an op reads, makes and replaces.
    fn note(&mut self, op: OpId) -> Result<()> {
        let operation = &self.module[op];
        let reads = reads_of(self.module, op);
        let around = |op: &OpId| self.module[self.module[*op].parent].parent;
        let around: Vec<_> = std::iter::successors(Some(op), around).collect();
        for &value in reads.iter().chain(&operation.results) {
            self.touching.entry(value).or_default().extend(&around);
        }
        if operation.target == ops::GET_ATTR {
            self.state.insert(operation.results[0]);
        }
        let part = replaced(self.module, operation)?;
        self.replaced.extend(part.map(|part| (op, part)));
        self.reads.insert(op, reads);
        Ok(())
    }

    pub fn replaced(&self, op: OpId) -> Option<&Replaced> {
        self.replaced.get(&op)
    }
    pub fn get(&self, value: ValueId) -> Option<&Place> {
        self.places.get(&value)
    }
    /// Whether a value is a view, which holds nothing itself.
    pub fn is_view(&self, value: ValueId) -> bool {
        self.views.contains(&value)
    }
    /// Whether a kernel stores a result in the shape of its place.
    pub fn is_regrouped(&self, value: ValueId) -> bool {
        self.regrouped.contains(&value)
    }
    /// Whether the pieces of a cat are written into its buffer one by one: one lies
    /// there already, or the cat lies in another tensor.
    pub fn is_joined_in_place(&self, whole: ValueId) -> bool {
        let mut places = self.places.iter();
        let has_piece =
            places.any(|(v, p)| p.of == whole && p.part.is_some() && !self.views.contains(v));
        has_piece || self.places.contains_key(&whole)
    }
    /// Whether `piece` lies in the buffer of the cat `whole`, `start` elements
    /// behind its first.
    pub fn is_piece(&self, piece: ValueId, whole: ValueId, start: i64) -> bool {
        self.places.get(&self.held_by(piece)).is_some_and(|place| {
            let at = place.part.as_ref().map(|(_, at)| at);
            place.of == whole && at == Some(&Arg::Int(start))
        })
    }

    /// The operations of the function and of the branches in it, but for those
    /// inside kernels.
    pub fn operations(&self, region: RegionId) -> Vec<OpId> {
        let mut found = vec![];
        for &op in &self.module[region].operations {
            found.push(op);
            if self.module[op].target == ops::IF {
                let sides = self.module[op].regions.iter();
                found.extend(sides.flat_map(|&side| self.operations(side)));
            }
        }
        found
    }
}

/// What is tried.
impl Places<'_> {
    /// Puts a value there, if every op still reads what it should.
    fn put(&mut self, value: ValueId, place: Place) -> bool {
        let of = place.of;
        if self.lies_in(of, value) {
            return false;
        }
        self.lay(value, place);
        let fits = self.views_fit(value) && self.reads_right(self.buffer_of(value));
        if !fits {
            self.places.remove(&value);
            self.inside.get_mut(&of).and_then(Vec::pop);
        }
        fits
    }

    /// Whether a value is another one or lies in it, as what is written into itself does.
    fn lies_in(&self, mut value: ValueId, other: ValueId) -> bool {
        while let Some(place) = self.places.get(&value).filter(|_| value != other) {
            value = place.of;
        }
        value == other
    }

    fn lay(&mut self, value: ValueId, place: Place) {
        self.inside.entry(place.of).or_default().push(value);
        self.places.insert(value, place);
    }
    /// A value and all that lie in it.
    pub fn all_in(&self, value: ValueId) -> Vec<ValueId> {
        let mut all = vec![value];
        let mut next = 0;
        while next < all.len() {
            all.extend(self.inside.get(&all[next]).into_iter().flatten());
            next += 1;
        }
        all
    }

    /// Has the result of a view lie in its operand.
    fn see(&mut self, op: OpId, part: Option<(usize, Arg)>) {
        let operation = &self.module[op];
        let result = operation.results[0];
        let mut shape = self.shape(result).to_vec();
        let mut of = operation.all_input_values()[0];
        while let Some(place) = self.places.get(&of) {
            // A view of a view can lie where the one between cannot.
            if part.is_some() || !self.views.contains(&of) || place.part.is_some() {
                break;
            }
            of = place.of;
        }
        if part.is_some() && shape.len() < self.shape(of).len() {
            // A `select` leaves out its dim.
            shape.insert(part.as_ref().map_or(0, |part| part.0), 1);
        }
        self.views.insert(result);
        if !self.put(result, Place::new(of, part, shape)) {
            self.views.remove(&result);
        }
    }

    /// Has a value be a view of all of another one with the same elements.
    fn see_all(&mut self, value: ValueId, of: ValueId) {
        let shape = self.shape(value).to_vec();
        self.views.insert(value);
        if !self.put(value, Place::new(of, None, shape)) {
            self.views.remove(&value);
        }
    }

    /// Has blocks of rows that only kernels load, one a step, be a view of these rows.
    fn gather(&mut self, op: OpId) {
        let value = self.module[op].results[0];
        let Some((_, first)) = self.module.table_of_blocks(value) else {
            return;
        };
        let rows = self.module[op].all_input_values()[0];
        if self.is_changed(first) {
            return;
        }
        if !self.has_table(value) {
            return;
        }
        self.views.insert(value);
        let place = Place {
            blocks: Some(first),
            ..Place::new(rows, None, self.shape(value).to_vec())
        };
        if !self.put(value, place) {
            self.views.remove(&value);
        }
    }

    /// Has the blocks that a kernel makes, one a step, lie in the rows that they give.
    fn scatter(&mut self, op: OpId) -> Result<()> {
        let blocks = self.module[op].all_input_values()[0];
        let Some(made) = self.movable(blocks)? else {
            return Ok(());
        };
        let Some((rows, first)) = self.module.rows_given(made) else {
            return Ok(());
        };
        let is_stored = self.has_table(made) && !self.is_changed(first);
        if !is_stored || self.held(made) != self.held(rows) {
            return Ok(());
        }
        let place = Place {
            blocks: Some(first),
            ..Place::new(rows, None, self.shape(made).to_vec())
        };
        if self.put(made, place) {
            self.spare.insert(rows, self.shape(blocks)[1]);
        }
        Ok(())
    }

    /// Whether kernels move a value, or a view of it, by a table of where its blocks lie. Fusion
    /// gives that to all of them or to none.
    fn has_table(&self, value: ValueId) -> bool {
        let is_told = self.kernels.iter().any(|(&op, kernel)| {
            let Kernel::Nest(planned) = kernel else {
                return false;
            };
            let inputs = planned.inputs.iter().enumerate();
            let inputs = inputs.map(|(nth, &input)| (input, End::Input(nth)));
            let results = self.module[op].results.iter().enumerate();
            let results = results.map(|(nth, &result)| (result, End::Result(nth)));
            let mut ends = inputs.chain(results).filter(|&(own, _)| own == value);
            ends.any(|(_, end)| planned.plan.table_of(end).is_some())
        });
        let mut users = self.module[value]
            .users
            .iter()
            .map(|&user| &self.module[user]);
        is_told
            || users.any(|user| {
                let is_view = matches!(self.module.move_of(user), Ok(Some(Move::View)));
                is_view && self.has_table(user.results[0])
            })
    }

    fn is_changed(&self, value: ValueId) -> bool {
        let mut users = self.module[value].users.iter();
        users.any(|&user| self.module[user].is_update())
    }

    /// Whether an op replaces a part of its first operand where that lies.
    pub fn is_in_place(&self, op: &Operation) -> bool {
        let is_placed = op.is_update() && self.places.contains_key(&op.results[0]);
        is_placed && self.lies_at(op.results[0], op.all_input_values()[0])
    }

    /// Has a tensor with a part of it replaced lie where the tensor does.
    fn update(&mut self, op: OpId) {
        let operation = &self.module[op];
        let (result, of) = (operation.results[0], operation.all_input_values()[0]);
        let shape = self.shape(result).to_vec();
        self.put(result, Place::new(of, None, shape));
    }

    /// Has the pieces of a cat lie in it that fusion has decided to.
    fn join(&mut self, op: OpId) -> Result<()> {
        let operation = &self.module[op];
        let whole = operation.results[0];
        let pieces: Vec<ValueId> = operation.arg("tensors")?;
        let dim = place_of(operation.arg("dim")?, self.shape(whole).len());
        let alike = self.is_uniform(op)?;
        let mut start = 0;
        for (nth, piece) in pieces.into_iter().enumerate() {
            let shape = self.shape(piece).to_vec();
            let part = Some((dim, Arg::Int(start)));
            start += shape[dim];
            let is_told = alike && self.pieces.contains(&(op, nth));
            if let Some(made) = self.movable(piece)?.filter(|_| is_told) {
                let place = Place::new(whole, part, shape);
                if !self.put(made, place.clone()) && self.can_store_as(made, piece) {
                    self.regrouped.insert(made);
                    if !self.put(made, place) {
                        self.regrouped.remove(&made);
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether the pieces of a cat are stored alike, and held as it is.
    fn is_uniform(&self, cat: OpId) -> Result<bool> {
        let whole = self.module[cat].results[0];
        let pieces: Vec<ValueId> = self.module[cat].arg("tensors")?;
        Ok(pieces.iter().all(|&piece| {
            self.dtype(piece) == self.dtype(pieces[0])
                && self.held(piece) == self.held(whole)
                && self.shape(piece).len() == self.shape(whole).len()
        }))
    }

    /// Has what a kernel or a cat makes for the model's state lie there.
    fn keep(&mut self, op: OpId) -> Result<()> {
        let operation = &self.module[op];
        let (into, value) = (operation.arg("self")?, operation.arg("src")?);
        let alike = self.shape(into) == self.shape(value) && self.held(into) == self.held(value);
        if let Some(made) = self.movable(value)?.filter(|_| alike) {
            let shape = self.shape(value).to_vec();
            self.put(made, Place::new(into, None, shape));
        }
        Ok(())
    }

    /// Has what a kernel or a cat makes for a part of a tensor that is updated in
    /// place lie there.
    fn keep_part(&mut self, op: OpId) -> Result<()> {
        let Some(part) = self.replaced.get(&op) else {
            return Ok(());
        };
        if !self.is_in_place(&self.module[op]) || self.held(part.of) != self.held(part.by) {
            return Ok(());
        }
        // Rows that a kernel makes in another shape are copied there by the CPU.
        let made = self.movable(part.by)?;
        let made = made.filter(|&made| self.shape(made) == self.shape(part.by));
        if let Some(made) = made {
            let place = part.place();
            self.put(made, place);
        }
        Ok(())
    }

    /// Has a result of a `scf.if` lie in the state that both branches give a
    /// new version of; else what a kernel in a branch makes for it lie in its
    /// buffer.
    fn give(&mut self, op: OpId) -> Result<()> {
        let operation = &self.module[op];
        for (nth, &result) in operation.results.iter().enumerate() {
            let mut given = vec![];
            for &side in &operation.regions {
                given.extend(given_by(self.module, side, nth)?.map(|value| (side, value)));
            }
            let shape = self.shape(result).to_vec();
            let states = given
                .iter()
                .map(|&(side, value)| self.versions(value, side));
            let states: Vec<_> = states.collect();
            if let [one, other] = &states[..] {
                if one.last() == other.last() {
                    let copies = one.iter().chain(other).filter_map(|&v| self.copies(v));
                    for copy in copies.collect::<Vec<_>>() {
                        self.see(copy, None);
                    }
                    let of = one[one.len() - 1];
                    if self.put(result, Place::new(of, None, shape.clone())) {
                        continue;
                    }
                }
            }
            for (side, value) in given {
                let made = self.movable(value)?;
                if let Some(made) = made.filter(|_| self.is_inside(value, side)) {
                    self.put(made, Place::new(result, None, shape.clone()));
                }
            }
        }
        Ok(())
    }

    /// Has what an op computes again lie where an equal op before it has put
    /// it. `known` has the first of equal ops by their text, and `first` its
    /// value by each value that is equal to it.
    fn repeat(
        &mut self,
        region: RegionId,
        known: &HashMap<String, ValueId>,
        first: &mut HashMap<ValueId, ValueId>,
    ) {
        let mut known = known.clone();
        for &op in &self.module[region].operations {
            let operation = &self.module[op];
            if operation.target == ops::COPY_ {
                // An op that reads this state gives something else from here on.
                let state = self.held_by(operation.all_input_values()[0]);
                known.retain(|_, before| match self.module[*before].source {
                    Source::Result(op) => {
                        let mut reads = self.reads[&op].iter();
                        reads.all(|&v| self.held_by(v) != state)
                    }
                    Source::Argument(_) => true,
                });
            }
            if operation.target == ops::IF {
                for &side in &operation.regions {
                    self.repeat(side, &known, first);
                }
            }
            let is_empty = [ops::EMPTY, ops::EMPTY_LIKE].contains(&operation.target);
            let &[result] = &operation.results[..] else {
                continue;
            };
            if is_empty || !operation.regions.is_empty() {
                continue;
            }
            let (mut args, mut kwargs) = (operation.args.clone(), operation.kwargs.clone());
            for value in operation.all_input_values() {
                if let Some(&equal) = first.get(&value) {
                    let given = args.iter_mut().chain(kwargs.values_mut());
                    given.for_each(|arg| arg.replace(value, &Arg::Value(equal)));
                }
            }
            let text = format!("{} {args:?} {kwargs:?}", operation.target);
            let Some(&before) = known.get(&text) else {
                known.insert(text, result);
                continue;
            };
            first.insert(result, before);
            let is_tensor = matches!(self.module[result].typ, Type::Tensor { .. });
            let is_kept = operation.target == ops::GET_ATTR || self.places.contains_key(&result);
            if is_tensor && !is_kept {
                self.see_all(result, before);
            }
        }
    }

    /// `value`, then each value it is a copy or a newer version of, up to one
    /// from outside `side`.
    fn versions(&self, value: ValueId, side: RegionId) -> Vec<ValueId> {
        let older = |&value: &ValueId| {
            let Source::Result(op) = self.module[value].source else {
                return None;
            };
            let op = &self.module[op];
            let is_version = op.is_update() || op.target == ops::CLONE;
            (is_version && self.is_inside(value, side)).then(|| op.all_input_values()[0])
        };
        std::iter::successors(Some(value), older).collect()
    }
    /// The `clone` that makes a value.
    fn copies(&self, value: ValueId) -> Option<OpId> {
        match self.module[value].source {
            Source::Result(op) if self.module[op].target == ops::CLONE => Some(op),
            _ => None,
        }
    }
    fn is_inside(&self, value: ValueId, side: RegionId) -> bool {
        match self.module[value].source {
            Source::Result(op) => self.module[op].parent == side,
            Source::Argument(region) => region == side,
        }
    }

    /// Whether all that reads `value` are views of it that end in `view`.
    fn is_read_as(&self, value: ValueId, view: ValueId) -> bool {
        self.module[value].users.iter().all(|&user| {
            let user = &self.module[user];
            matches!(self.renames(user), Ok(true))
                && (user.results == [view] || self.is_read_as(user.results[0], view))
        })
    }

    /// Whether a kernel can store its result in the shape of `view`: that is all
    /// that reads the result, and each tile is a block in this shape too, also on chip,
    /// where a part of a tile has gaps.
    fn can_store_as(&self, made: ValueId, view: ValueId) -> bool {
        let Source::Result(op) = self.module[made].source else {
            return false;
        };
        let Some(Kernel::Nest(planned)) = self.kernels.get(&op) else {
            return false;
        };
        if !self.is_read_as(made, view) {
            return false;
        }
        let result = self.module[op].results.iter().position(|&v| v == made);
        let (whole, seen) = (self.shape(made), self.shape(view));
        let is_block = stores_of(&planned.plan).all(|(buffer, copy)| {
            let is_plain = copy.moves == Moves::default();
            let tile = sizes(copy.tile(buffer));
            Some(copy.tensor) != result || is_plain && block_seen_as(&tile, whole, seen).is_some()
        });
        let mut parts = planned.plan.passes.iter().flat_map(|pass| &pass.stores);
        is_block
            && parts.all(|store| {
                if Some(store.copy.tensor) != result {
                    return true;
                }
                let buffer = &planned.plan.buffers[store.buffer];
                let tile = sizes(store.copy.tile(buffer));
                let Some(block) = block_seen_as(&tile, whole, seen) else {
                    return true;
                };
                let block: Vec<i64> = block.iter().map(|dim| dim.size).collect();
                let held = sizes(&buffer.tile);
                let behind = |dim: usize| held[dim + 1..].iter().product::<i64>();
                let part = store.part.count.iter().zip(store.part.step.iter());
                let lies = part
                    .enumerate()
                    .map(|(dim, (&count, &step))| (count, step * behind(dim)));
                has_view(&lies.collect::<Vec<_>>(), &block)
            })
    }

    /// The result of an op that `value` is all of, if the op can write it into any buffer.
    /// None if it has been given a place.
    fn movable(&self, value: ValueId) -> Result<Option<ValueId>> {
        let mut made = value;
        while let Some(place) = self.places.get(&made) {
            let is_updated = match self.module[made].source {
                Source::Result(op) => self.is_in_place(&self.module[op]),
                Source::Argument(_) => false,
            };
            if !is_updated && !self.views.contains(&made) {
                break;
            }
            made = place.of;
        }
        let elements = |v: ValueId| self.shape(v).iter().product::<i64>();
        let Source::Result(op) = self.module[made].source else {
            return Ok(None);
        };
        let is_movable = match self.module[op].target {
            ops::CAT => self.is_uniform(op)?,
            // Its branches or its blocks lie there.
            ops::GET_ATTR | ops::IF | ops::SCATTER_BLOCKS => false,
            _ => !matches!(self.module[made].typ, Type::Index | Type::Bool),
        };
        let is_free = !self.places.contains_key(&made);
        Ok((is_movable && is_free && elements(made) == elements(value)).then_some(made))
    }
}

/// The loads and stores of the kernels, each with its tile, by what it moves.
fn copies_of<'a>(
    module: &Module,
    kernels: &'a Kernels,
) -> HashMap<ValueId, Vec<(&'a Buffer, &'a DmaCopy)>> {
    let mut copies: HashMap<_, Vec<_>> = HashMap::new();
    for (&op, kernel) in kernels {
        let Kernel::Nest(planned) = kernel else {
            continue;
        };
        for (buffer, load) in loads_of(&planned.plan) {
            let input = planned.inputs[load.tensor];
            copies.entry(input).or_default().push((buffer, load));
        }
        for (buffer, store) in stores_of(&planned.plan) {
            let result = module[op].results[store.tensor];
            copies.entry(result).or_default().push((buffer, store));
        }
    }
    copies
}

/// What the module says of a value or an op.
impl Places<'_> {
    /// The place of the blocks of rows that a value is, or is a view of.
    pub fn blocks_of(&self, mut value: ValueId) -> Option<&Place> {
        loop {
            let place = self.places.get(&value)?;
            if place.blocks.is_some() {
                return Some(place);
            }
            if !self.is_view(value) {
                return None;
            }
            value = place.of;
        }
    }

    /// The values that lie in blocks of rows.
    pub fn in_blocks(&self) -> HashSet<ValueId> {
        let placed = self.places.keys().copied();
        placed.filter(|&v| self.blocks_of(v).is_some()).collect()
    }

    /// Whether kernels load a value to know where the blocks of another one lie.
    pub fn is_table_of_blocks(&self, value: ValueId) -> bool {
        self.places
            .values()
            .any(|place| place.blocks == Some(value))
    }

    /// Whether a kernel loads or stores a value, or one that lies in it.
    pub fn is_copied(&self, value: ValueId) -> bool {
        let there = self.all_in(value);
        there.iter().any(|value| self.copies.contains_key(value))
    }

    /// Whether the kernels can load and store a value where it lies.
    pub fn is_reached(&self, value: ValueId, there: &Type) -> bool {
        let mut copies = self.copies.get(&value).into_iter().flatten();
        copies.all(|(buffer, copy)| {
            let is_seen = |shape| views::reshaped(there, shape).is_ok();
            let has_shape = copy
                .moves
                .seen_as
                .as_ref()
                .is_none_or(|shape| is_seen(shape));
            has_shape && self.lowering.reaches(buffer, copy, there)
        })
    }

    pub fn shape(&self, value: ValueId) -> &[i64] {
        self.module[value].typ.shape()
    }
    fn dtype(&self, value: ValueId) -> &str {
        match &self.module[value].typ {
            Type::Tensor { dtype, .. } | Type::Memref { dtype, .. } => &dtype.0,
            Type::Index | Type::Bool => "",
        }
    }
    /// The dtype PyTorch holds a value in.
    fn held(&self, value: ValueId) -> &str {
        let told = self.dtypes.get(&self.module[value].name);
        told.map_or(self.dtype(value), |dtype| dtype)
    }

    /// Whether an op only names its first operand anew: the result has the same
    /// elements in the same order.
    fn renames(&self, op: &Operation) -> Result<bool> {
        let (Some(&source), &[result]) = (op.all_input_values().first(), &op.results[..]) else {
            return Ok(false);
        };
        let (from, to) = (self.shape(source), self.shape(result));
        Ok(match op.target {
            ops::VIEW | ops::RESHAPE | ops::UNSQUEEZE | ops::SQUEEZE_DIM | ops::SQUEEZE_DIMS => {
                true
            }
            ops::ALIAS | ops::LIFT_FRESH_COPY => true,
            ops::PERMUTE => {
                let dims: Vec<i64> = op.arg("dims")?;
                let dims = dims.into_iter().map(|dim| place_of(dim, from.len()));
                dims.filter(|&dim| from[dim] != 1).is_sorted()
            }
            ops::SELECT_INT => from[place_of(op.arg("dim")?, from.len())] == 1,
            ops::SLICE | ops::EXPAND | ops::PAD => from == to,
            ops::CLONE => matches!(
                op.kwargs.get("memory_format"),
                Some(Arg::Str(format)) if format == "contiguous_format"
            ),
            ops::CAST => self.held(source) == self.held(result),
            ops::CAT => op.arg::<Vec<ValueId>>("tensors")?.len() == 1,
            _ => false,
        })
    }
}
