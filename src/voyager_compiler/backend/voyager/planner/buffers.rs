//! Step 6: a tile on chip for everything the runs read and write, and the
//! copies that fill and store it.
use super::loops::{Entry, Inside};
use super::matrix::Role;
use super::passes::{sizes_of, Assembly, Kept, Links, Run, RunId};
use super::rewrites::Stored;
use super::sparse::Packer;
use super::units::tuple;
use super::Way;
use crate::backend::voyager::program::{OpId, OpKind, Source, ValueId};
use crate::backend::voyager::refusal::Refusal;
use crate::codegen::plan::*;

/// When a value needs its tile: from a run, or from the copies in front of
/// them all, to a run.
#[derive(Clone, Copy, Debug, Default)]
struct Life {
    /// Its first writer and its last reader. Copies alone fill a tile whose
    /// value starts at 0, or it is a table of a run.
    start: usize,
    stop: usize,
    /// A later step reads it, so its tile is its own from start to end.
    lives_on: bool,
    /// A result is stored from its tile, which has to be a scratch tile.
    stored: bool,
    /// The copies that fill it once for several steps.
    filled: Option<usize>,
    buffer: Option<BufferId>,
    /// The part of the buffer that is this value.
    within: Option<Window>,
}

/// The pieces of a cat that copies bring.
#[derive(Clone, Copy, Debug)]
struct Pieces {
    op: OpId,
    /// The first run that needs them, which carries the copies.
    carrier: RunId,
    /// The steps on which they come, None for each one the carrier runs on.
    on: Option<Steps>,
    /// The loop that brings the next block, and on how many of its steps one
    /// stays.
    block: Option<(usize, i64)>,
}

/// What a run reads: a part of what a tile holds, seen through views.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    /// The value it is before any view, None for a part of one.
    pub value: Option<ValueId>,
    pub buffer: BufferId,
    pub window: Option<Window>,
}

/// The working lists of [`Keeper`].
#[derive(Clone, Debug, Default)]
pub struct Storage {
    lives: Vec<Life>,
    pieces: Vec<Pieces>,
    /// The output tiles, in the order of the results, then the scratch tiles.
    outputs: Vec<BufferId>,
    pub scratch: Vec<BufferId>,
}

pub struct Keeper<'a> {
    pub way: &'a Way,
    pub links: &'a Links,
    pub runs: &'a Assembly,
    /// By value: the part of it one step holds.
    pub tiles: &'a [Result<Tile, Refusal>],
    pub plan: &'a mut Plan,
    pub at: &'a mut Storage,
    /// Whether a run may not write the tile it reads.
    pub staging: bool,
}

impl<'a> Keeper<'a> {
    fn name(&self, value: ValueId) -> &'a str {
        &self.way.draft.program.values[value].name
    }
    /// The sizes of a value's tile, which was asked for before.
    pub fn sizes(&self, value: ValueId) -> Dims {
        self.tiles[value]
            .as_ref()
            .map_or_else(|_| Dims::default(), sizes_of)
    }
    pub fn tile(&self, value: ValueId) -> Result<&'a Tile, Refusal> {
        self.tiles[value].as_ref().map_err(Clone::clone)
    }
    fn tile_of(&self, kept: Kept) -> Result<&'a Tile, Refusal> {
        match kept.checked_sub(self.tiles.len()) {
            Some(part) => Ok(&self.runs.parts[part].tile),
            None => self.tile(kept),
        }
    }
    fn run(&self, place: usize) -> &'a Run {
        &self.runs.runs[self.runs.done[place]]
    }
    fn source(&self, value: ValueId) -> ValueId {
        self.links.sources[value]
    }
    fn holder(&self, kept: Kept) -> Kept {
        self.runs.holder(self.links, kept)
    }

    /// Gives every value a tile, and the tiles their copies.
    pub fn keep(&mut self) -> Result<(), Refusal> {
        self.check_views()?;
        self.at.lives.clear();
        let count = self.tiles.len() + self.runs.parts.len();
        self.at.lives.resize(count, Life::default());
        self.at.outputs.clear();
        self.at.scratch.clear();
        // A pass per run, which the copies of parts go with.
        for &run in &self.runs.done {
            let (id, pass) = self.plan.passes.add();
            pass.units = self.runs.runs[run].units;
            pass.on = self.runs.runs[run].on;
            self.plan.order.push(id);
        }
        self.plan_pieces()?;
        self.keep_inputs()?;
        self.check_windows()?;
        self.keep_results()?;
        self.find_lives();
        for place in 0..self.runs.done.len() {
            for at in 0..self.at.pieces.len() {
                let Pieces { op, carrier, .. } = self.at.pieces[at];
                if carrier == place {
                    self.keep_value(self.way.draft.program[op].results[0])?;
                }
            }
            for &(_, into, _) in &self.run(place).writes {
                self.keep_value(into)?;
            }
            for &(_, table) in &self.run(place).tables {
                if self.at.lives[table].buffer.is_none() {
                    let buffer = self.scratch(table, None)?;
                    self.at.lives[table].buffer = Some(buffer);
                }
            }
        }
        if self.staging {
            self.stage();
        }
        for at in 0..self.at.scratch.len() {
            self.follow_loops(self.at.scratch[at])?;
        }
        self.load_pieces()?;
        self.store_results()?;
        self.keep_sparse()
    }

    /// Tells how the blocks of a sparse matrix lie on chip.
    fn keep_sparse(&mut self) -> Result<(), Refusal> {
        let Some(tiles) = &self.runs.sparse else {
            return Ok(());
        };
        let held = |kept: Kept| {
            let missing = || Refusal::invalid("a sparse matrix that has no tile");
            self.buffer_of(kept).ok_or_else(missing)
        };
        self.plan.sparse = Some(Sparse {
            rows_per_block: tiles.blocks.rows,
            entries_per_block: tiles.blocks.entries,
            blocks_per_tile: tiles.blocks.count,
            fill: tiles.fill,
            data: held(tiles.data)?,
            indices: held(tiles.indices)?,
            pointers: held(tiles.pointers)?,
            table: held(tiles.table)?,
            counts: tiles.counts.map(held).transpose()?,
            on: tiles.on,
        });
        Ok(())
    }

    /// Refuses a view of a tile, or of a window of one, that no read of the
    /// tile gives.
    fn check_views(&self) -> Result<(), Refusal> {
        let mut viewed = self.runs.viewed.iter();
        viewed.try_for_each(|&(value, source)| self.check_view(value, source))
    }
    fn check_view(&self, value: ValueId, source: ValueId) -> Result<(), Refusal> {
        let (tile, from) = (self.tile(value)?, sizes_of(self.tile(source)?));
        let own = sizes_of(tile);
        // A pass reads the view as the slice's window, so it leaves the dims in
        // front of the cut one as they are. A store walks the window's rows.
        let program = &self.way.draft.program;
        let below = self.unviewed(source);
        let is_read = !self.links.readers[value].is_empty();
        let slice = program.maker(below).filter(|_| is_read);
        if let Some(OpKind::Slice { dim, .. }) = slice.map(|op| &program[op].kind) {
            let still = |dim: &Dim| self.plan.blocks(dim) == 1;
            let alike = |(a, b): (&Dim, &Dim)| a.size == b.size && (a == b || still(a) && still(b));
            let cut = &self.tile(below)?[..*dim];
            if tile.len() < cut.len() || !tile.iter().zip(cut).all(alike) {
                return Err(Refusal::unbuilt(format!(
                    "{} regroups {}, a slice read through a window of another buffer, ahead of its sliced dim; reading such a regrouped window is not built",
                    self.name(value),
                    self.name(below)
                )));
            }
        }
        if own.iter().product::<i64>() != from.iter().product::<i64>() {
            return Err(Refusal::limit(format!(
                "a tile {} of {} is no tile {} of {}, which it views, regrouped",
                super::units::tuple(&own),
                self.name(value),
                super::units::tuple(&from),
                self.name(source)
            )));
        }
        Ok(())
    }
    /// Refuses a slice of a slice that no window of one tile is.
    fn check_windows(&self) -> Result<(), Refusal> {
        for &run in &self.runs.done {
            for &(read, _) in &self.runs.runs[run].reads {
                if read < self.tiles.len() {
                    self.cut_window(self.unviewed(read))?;
                }
            }
        }
        Ok(())
    }
    /// The value below the views that a value is read through.
    fn unviewed(&self, mut value: ValueId) -> ValueId {
        while self.runs.renames[value].is_some() {
            value = self.source(value);
        }
        value
    }

    /// Finds the runs that carry the copies of a cat's pieces, and on which
    /// steps they bring them.
    fn plan_pieces(&mut self) -> Result<(), Refusal> {
        self.at.pieces.clear();
        let program = &self.way.draft.program;
        for &op in &self.links.computed {
            let OpKind::Cat { .. } = program[op].kind else {
                continue;
            };
            if !program[op].operands().any(|v| self.links.loaded[v]) {
                continue;
            }
            let cat = program[op].results[0];
            let first = self.at.pieces.len();
            for (place, &run) in self.runs.done.iter().enumerate() {
                if !self.runs.uses(self.links, run, cat) {
                    continue;
                }
                let on = self.run(place).on;
                // A run on no other steps than an earlier one finds them there.
                let mut carriers = self.at.pieces[first..].iter();
                if !carriers.any(|p| implies(&on, &self.run(p.carrier).on)) {
                    self.at.pieces.push(Pieces {
                        op,
                        carrier: place,
                        on: None,
                        block: None,
                    });
                }
            }
            let written = |&run: &RunId| self.runs.runs[run].writes.iter().any(|w| w.1 == cat);
            let alone = self.at.pieces.len() == first + 1;
            if !alone || self.runs.done.iter().any(written) {
                continue;
            }
            let once = self.once_per_block(op)?;
            let pieces = &mut self.at.pieces[first];
            if let Some((on, block)) =
                once.filter(|_| self.runs.runs[self.runs.done[pieces.carrier]].on.is_empty())
            {
                (pieces.on, pieces.block) = (Some(on), block);
            }
        }
        // One pass brings all its copies on the same steps.
        for at in 0..self.at.pieces.len() {
            let Pieces { carrier, on, .. } = self.at.pieces[at];
            let mut others = self.at.pieces.iter().filter(|p| p.carrier == carrier);
            if others.any(|other| other.on != on) {
                for pieces in self.at.pieces.iter_mut().filter(|p| p.carrier == carrier) {
                    (pieces.on, pieces.block) = (None, None);
                }
            }
        }
        Ok(())
    }
    /// The first steps of each block of a cat's pieces, and the loop that
    /// brings the next one; None when every step brings one.
    #[allow(clippy::type_complexity)]
    fn once_per_block(&self, cat: OpId) -> Result<Option<(Steps, Option<(usize, i64)>)>, Refusal> {
        let mut block: Option<(usize, i64)> = None;
        let steps = |p: usize| self.plan.loops[p].steps;
        for piece in self.way.draft.program[cat].operands() {
            let (moves, tile) = self.copy(piece)?;
            for dim in moves.landed.unwrap_or(tile).iter() {
                let mut outwards = dim.loops.iter().rev().filter(|&p| steps(p) > 1);
                let Some(inner) = outwards.next().filter(|_| !dim.stretched) else {
                    continue;
                };
                if dim.wrap.is_some() || steps(inner) % dim.hold != 0 {
                    return Ok(None);
                }
                // A block that stays for a whole loop is moved by the next one.
                let moved_by = match steps(inner) == dim.hold {
                    true => outwards.next().map(|outer| (outer, 1)),
                    false => Some((inner, dim.hold)),
                };
                let Some((inner, own)) = moved_by else {
                    continue;
                };
                block = match block {
                    Some((position, hold)) if position > inner => Some((position, hold)),
                    Some((position, hold)) if position == inner => {
                        Some((position, crate::backend::voyager::hardware::gcd(hold, own)))
                    }
                    _ => Some((inner, own)),
                };
            }
        }
        let mut on = Steps::default();
        let inside = (0..self.plan.loops.len()).rev().filter(|&p| steps(p) > 1);
        for position in inside.take_while(|&p| block.is_none_or(|(at, _)| p > at)) {
            on.push(Condition {
                loops: Loops::one(position),
                test: Test::Is(0),
            })?;
        }
        if let Some((position, hold)) = block.filter(|&(_, hold)| hold > 1) {
            on.push(Condition {
                loops: Loops::one(position),
                test: Test::Starts(hold),
            })?;
        }
        Ok((!on.is_empty()).then_some((on, block)))
    }

    /// The copy of one tile of an input, or of what a load makes of one.
    fn copy(&self, value: ValueId) -> Result<(Moves, Tile), Refusal> {
        let tile = self.tile(value)?;
        let program = &self.way.draft.program;
        let pooled = |_: &_| program.source(program.main().order[0]) == Some(value);
        if let Some(pool) = self.way.pool.filter(pooled) {
            return self.way.pool_copy(&pool, value, tile);
        }
        match self.way.load(value) {
            Some(load) => load.copy(self.way, tile, self.plan),
            None => self.way.plain_copy(value, tile),
        }
    }
    /// The input that a copy of this value reads.
    fn input_of(&self, value: ValueId) -> ValueId {
        self.way.load(value).map_or(value, |load| load.input)
    }
    /// The position of an input, and the name of a copy that makes `value` of
    /// it.
    fn copied(&self, input: ValueId, value: ValueId) -> (usize, Name) {
        let draft = &self.way.draft;
        let first = draft.first_read(input);
        let tensor = draft.piece(first).map_or(first, |piece| piece.of);
        let place = draft
            .program
            .main()
            .inputs
            .iter()
            .position(|&v| v == tensor);
        let stem = match input == value {
            true => Stem::Value(value),
            false => Stem::For(first, value),
        };
        let name = Name {
            stem,
            ..Name::default()
        };
        (place.unwrap_or_default(), name)
    }

    /// An input tile for each value that some run reads as it comes in.
    fn keep_inputs(&mut self) -> Result<(), Refusal> {
        for &run in &self.runs.done {
            for &(read, _) in &self.runs.runs[run].reads {
                let holder = self.holder(read);
                if self.links.loaded.get(holder) == Some(&true) {
                    self.at.lives[holder].stop = usize::MAX;
                }
            }
        }
        let draft = &self.way.draft;
        // The first tile that cannot be made tells the refusal: an input's, a
        // result's, then that of what a load lands.
        for &input in &draft.program.main().inputs {
            if self.at.lives[input].stop > 0 {
                self.tile(input)?;
            }
        }
        for result in &draft.results {
            if self.is_written(result.value) {
                self.tile(result.value)?;
            }
        }
        for &input in &draft.program.main().inputs {
            let loads = self.way.loads.iter().filter(|load| load.input == input);
            for value in std::iter::once(input).chain(loads.map(|load| load.value)) {
                self.keep_operands(value)?;
                if self.at.lives[value].stop > 0 {
                    self.keep_input(value)?;
                }
            }
        }
        self.read_whole_inputs();
        Ok(())
    }
    /// The tiles of the product's operands that are copied from this value.
    fn keep_operands(&mut self, value: ValueId) -> Result<(), Refusal> {
        let way = self.way;
        let operands = way.matrix.iter().flat_map(|matrix| {
            let operands = matrix.operands.iter().zip(&self.runs.operands);
            operands.map(move |(operand, &kept)| (matrix, operand, kept))
        });
        for (matrix, operand, kept) in operands {
            let from = match operand.load {
                Some(_) => operand.source(),
                None => operand.value,
            };
            if matches!(operand.role, Role::Entries | Role::Columns) {
                // The product's own pass gathers them.
                if from == value {
                    let buffer = self.scratch(kept, None)?;
                    self.at.lives[kept].buffer = Some(buffer);
                }
            } else if kept >= self.tiles.len() && from == value {
                let (moves, tile) = matrix.copy(way, operand, self.plan)?;
                let (tensor, name) = self.copied(self.input_of(value), value);
                let copy = DmaCopy {
                    tensor,
                    name,
                    moves,
                    ..DmaCopy::default()
                };
                let buffer = self.keep_copy(operand.value, copy, tile, None);
                self.at.lives[kept].buffer = Some(buffer);
            }
        }
        Ok(())
    }
    fn keep_input(&mut self, value: ValueId) -> Result<(), Refusal> {
        let (moves, tile) = self.copy(value)?;
        // What a load lands says nothing of a digit of the input's own dim.
        if let Some(load) = self.way.load(value) {
            let follows = self.way.space.of(load.input).unwrap_or_default();
            if follows
                .iter()
                .any(|entry| matches!(entry, Entry::Digit { .. }))
            {
                self.tile(load.input)?;
            }
        }
        let (tensor, name) = self.copied(self.input_of(value), value);
        // Beside a slice that the tile cuts, only the slice's steps read it.
        let on = match self.way.load(value) {
            Some(_) => Steps::default(),
            None => self.way.slice_steps(value, self.tiles, self.plan)?,
        };
        let copy = DmaCopy {
            tensor,
            name,
            moves,
            on,
            ..DmaCopy::default()
        };
        // Another read of an input that no load moves may follow other loops, as
        // long as it takes the same blocks.
        let plain = |buffer: &Buffer| {
            let load = buffer.load.map(|load| (load.tensor, load.moves));
            load == Some((tensor, Moves::default()))
        };
        let first = self.plan.buffers.iter().position(plain);
        let buffer = self.keep_copy(value, copy, tile, first);
        self.at.lives[value].buffer = Some(buffer);
        Ok(())
    }
    /// The buffer that a copy of `value` fills: a known one that an equal copy
    /// fills, or that of its `first` read when it takes the same blocks.
    fn keep_copy(
        &mut self,
        value: ValueId,
        copy: DmaCopy,
        tile: Tile,
        first: Option<BufferId>,
    ) -> BufferId {
        let typed = &self.way.draft.program.values[value];
        // A read of what a tile of another than the first read holds whole is a
        // window of that tile.
        let shape = self
            .way
            .draft
            .program
            .shape(self.way.draft.program.main().inputs[copy.tensor]);
        let sizes = tile.iter().map(|dim| dim.size);
        let whole = copy.moves == Moves::default() && sizes.eq(shape.iter().copied());
        let same = |(id, buffer): (BufferId, &Buffer)| {
            let types = (buffer.computed_as, buffer.stored_as);
            let alike = |load: DmaCopy| {
                (load.tensor, load.moves, load.on) == (copy.tensor, copy.moves, copy.on)
            };
            buffer.load.is_some_and(alike)
                && types == (typed.computed_as, typed.stored_as)
                && (buffer.tile == tile && (!whole || first == Some(id))
                    || first == Some(id) && self.moves_alike(&buffer.tile, &tile))
        };
        if let Some(known) = self.plan.buffers.iter().enumerate().position(same) {
            return known;
        }
        let (id, buffer) = self.plan.buffers.add();
        buffer.name = copy.name;
        (buffer.computed_as, buffer.stored_as) = (typed.computed_as, typed.stored_as);
        buffer.tile = tile;
        buffer.load = Some(copy);
        id
    }
    /// Whether two tiles hold the same blocks on every step.
    fn moves_alike(&self, a: &Tile, b: &Tile) -> bool {
        let still = |dim: &Dim| dim.loops.iter().all(|p| self.plan.loops[p].steps == 1);
        let same = |(a, b): (&Dim, &Dim)| a.size == b.size && (a == b || still(a) && still(b));
        a.len() == b.len() && a.iter().zip(b.iter()).all(same)
    }

    /// Lets the reads of an input that one tile holds whole read parts of it.
    fn read_whole_inputs(&mut self) {
        let program = &self.way.draft.program;
        for whole in 0..self.plan.buffers.len() {
            let buffer = &self.plan.buffers[whole];
            let Some(load) = buffer.load else { continue };
            let shape = program.shape(program.main().inputs[load.tensor]);
            let sizes = buffer.tile.iter().map(|dim| dim.size);
            let read = |life: &Life| life.buffer == Some(whole);
            if load.moves != Moves::default()
                || !sizes.eq(shape.iter().copied())
                || !self.at.lives.iter().any(read)
            {
                continue;
            }
            let kinds = (buffer.computed_as, buffer.stored_as);
            for part in 0..self.plan.buffers.len() {
                let other = &self.plan.buffers[part];
                let same =
                    |other: DmaCopy| other.tensor == load.tensor && other.moves == load.moves;
                let alike =
                    other.load.is_some_and(same) && (other.computed_as, other.stored_as) == kinds;
                if part == whole || !alike {
                    continue;
                }
                let mut window = Window::along(0, 0, &sizes_of(&other.tile));
                let mut fits = true;
                for (dim, d) in other.tile.iter().enumerate() {
                    fits &= shape[dim] % d.size == 0 && d.loops.iter().count() < 2;
                    window.start[dim].moves = d.loops.iter().next().map(|p| (p, d.size));
                }
                if fits {
                    let lives = self.at.lives.iter_mut();
                    for life in lives.filter(|life| life.buffer == Some(part)) {
                        (life.buffer, life.within) = (Some(whole), Some(window));
                    }
                }
            }
        }
    }

    /// Whether a run or a load of a piece writes a value into its tile.
    fn is_written(&self, value: ValueId) -> bool {
        let program = &self.way.draft.program;
        let mut filled = self.at.pieces.iter().map(|p| program[p.op].results[0]);
        filled.any(|cat| cat == value) || self.runs.is_written(value)
    }
    /// An output tile for each result that a run writes.
    fn keep_results(&mut self) -> Result<(), Refusal> {
        let draft = &self.way.draft;
        for (place, result) in draft.results.iter().enumerate() {
            if self.at.lives[result.value].buffer.is_some() || !self.is_written(result.value) {
                continue;
            }
            let tile = *self.tile(result.value)?;
            let typed = &draft.program.values[result.value];
            let (id, buffer) = self.plan.buffers.add();
            buffer.name = self.way.result_name(place);
            (buffer.computed_as, buffer.stored_as) = (typed.computed_as, typed.stored_as);
            buffer.tile = tile;
            self.at.lives[result.value].buffer = Some(id);
            self.at.outputs.push(id);
        }
        Ok(())
    }

    /// Finds when each value that no copy brings whole needs its tile.
    fn find_lives(&mut self) {
        let end = run_time(self.runs.done.len());
        let is_kept = |kept: Kept| self.links.loaded.get(kept) != Some(&true);
        let mut written = |kept: Kept, time: usize| {
            let life = &mut self.at.lives[kept];
            if life.start == 0 {
                life.start = time;
            }
        };
        // Nothing else may be in a tile that copies fill, from the first run on.
        for pieces in &self.at.pieces {
            written(self.way.draft.program[pieces.op].results[0], 1);
        }
        for place in 0..self.runs.done.len() {
            for &(_, into, _) in &self.runs.runs[self.runs.done[place]].writes {
                written(into, run_time(place));
            }
        }
        for place in 0..self.runs.done.len() {
            for &(read, _) in &self.run(place).reads {
                let holder = self.holder(read);
                if is_kept(holder) {
                    self.at.lives[holder].stop = run_time(place);
                }
            }
        }
        for result in &self.way.draft.results {
            let (holder, _) = self.stored_in(result.value);
            let own = holder == result.value;
            self.at.lives[holder].stop = end;
            let output = self.at.lives[holder].buffer.is_some();
            self.at.lives[holder].stored |= !own && !output;
        }
        for (at, pieces) in self.at.pieces.iter().enumerate() {
            let cat = self.way.draft.program[pieces.op].results[0];
            if pieces.on.is_some() {
                self.at.lives[cat].filled = Some(at);
            }
        }
        for kept in (0..self.at.lives.len()).filter(|&kept| is_kept(kept)) {
            if self.at.lives[kept].start == 0 {
                continue;
            }
            if self.at.lives[kept].stop == 0 {
                self.at.lives[kept].stop = end;
            }
            self.at.lives[kept].lives_on = self.lives_on(kept);
        }
    }

    /// Whether some step reads what an earlier one wrote.
    fn lives_on(&self, kept: Kept) -> bool {
        let life = &self.at.lives[kept];
        let runs = || (0..self.runs.done.len()).map(|place| (run_time(place), self.run(place)));
        let moving = |window: &Window| window.start.iter().any(|start| start.moves.is_some());
        let writers = || runs().filter(move |(_, run)| run.writes.iter().any(|w| w.1 == kept));
        let mut parts = writers().flat_map(|(_, run)| &run.writes);
        if life.filled.is_some() || parts.any(|w| w.1 == kept && w.2.as_ref().is_some_and(moving)) {
            return true;
        }
        let reads = |run: &Run| run.reads.iter().any(|&(read, _)| self.holder(read) == kept);
        let early = |(time, run): (usize, &Run)| {
            let unwritten = |(_, writer): (usize, &Run)| !implies(&run.on, &writer.on);
            time <= life.start || writers().any(unwritten)
        };
        runs().filter(|(_, run)| reads(run)).any(early)
    }

    /// The run at a time, None for copies and at the end.
    fn run_at(&self, time: usize) -> Option<&'a Run> {
        let place = time.checked_sub(run_time(0))?;
        (place < self.runs.done.len()).then(|| self.run(place))
    }
    /// Whether a run may put what it writes over a value it reads.
    fn writes_over(&self, time: usize, old: Kept) -> bool {
        let Some(run) = self.run_at(time) else {
            return false;
        };
        let part = |&(read, window): &(Kept, Option<Window>)| {
            self.holder(read) == old && (window.is_some() || self.is_sliced(read))
        };
        // A product reads its operands again after its first results.
        let again = |&read: &Kept| self.holder(read) == old;
        if run.multiplies && self.runs.operands.iter().any(again) {
            return false;
        }
        let piece = |w: &(Kept, Kept, Option<Window>)| w.2.is_some() && w.1 < self.tiles.len();
        !run.pipeline.is_permuted() && !run.writes.iter().any(piece) && !run.reads.iter().any(part)
    }
    /// Whether it does so: what copies bring for several steps has to stay.
    fn replaces(&self, time: usize, old: Kept) -> bool {
        self.at.lives[old].filled.is_none() && self.writes_over(time, old)
    }
    /// Whether a slice stands between something kept and the tile it lies in.
    fn is_sliced(&self, mut kept: Kept) -> bool {
        while kept < self.tiles.len() && self.links.cuts[kept].is_none() {
            if self.runs.renames[kept].is_none() {
                return false;
            }
            kept = self.source(kept);
        }
        kept < self.tiles.len()
    }
    /// Whether a run streams a tile, which it then may not write as well.
    fn streams(&self, time: usize) -> bool {
        let streams = |run: &Run| run.units.product.is_none() && !run.reads.is_empty();
        self.run_at(time).is_some_and(streams)
    }

    /// Finds a tile for a value: one of its shape and dtype that is free while
    /// it lives, an output tile before a scratch tile, else a new one.
    fn keep_value(&mut self, kept: Kept) -> Result<(), Refusal> {
        let life = self.at.lives[kept];
        if life.buffer.is_some() {
            return Ok(());
        }
        // A tile that lives on would stand beside the result that the run
        // which reads it last writes.

        let staged = self.staging && life.lives_on && self.streams_over(life.stop, kept);
        let written = |id: BufferId| {
            let mut lives = self.at.lives.iter();
            lives.any(|l| l.buffer == Some(id) && l.start == life.stop)
        };
        let mut twin = None;
        let mut found = None;
        for &id in self.at.outputs.iter().filter(|_| !life.stored) {
            if staged && written(id) {
                twin = twin.or(Some(id));
            } else if self.is_free(id, kept)? {
                found = Some(id);
                break;
            }
        }
        for &id in &self.at.scratch {
            if found.is_none() && self.is_free(id, kept)? {
                found = Some(id);
            }
        }
        let id = match found {
            Some(id) => id,
            None => self.scratch(kept, twin)?,
        };
        self.at.lives[kept].buffer = Some(id);
        Ok(())
    }
    fn streams_over(&self, time: usize, old: Kept) -> bool {
        self.writes_over(time, old) && self.streams(time)
    }

    fn is_free(&self, id: BufferId, kept: Kept) -> Result<bool, Refusal> {
        let buffer = &self.plan.buffers[id];
        let typed = &self.way.draft.program.values[self.like(kept)];
        let sizes = self.tile_of(kept)?.iter().map(|dim| dim.size);
        let table = |life: &Life| life.start == 0;
        if !buffer.tile.iter().map(|dim| dim.size).eq(sizes)
            || buffer.computed_as != typed.computed_as
            || buffer.stored_as.bits != typed.stored_as.bits
        {
            return Ok(false);
        }
        let new = &self.at.lives[kept];
        let clear = |(other, old): (usize, &Life)| {
            let apart =
                !new.lives_on && !old.lives_on && (new.start > old.stop || old.start > new.stop);
            !table(old)
                && (apart
                    || old.stop == new.start && self.replaces(new.start, other)
                    || new.stop == old.start && self.replaces(old.start, kept))
        };
        let inside = self.at.lives.iter().enumerate();
        Ok(inside
            .filter(|(_, life)| life.buffer == Some(id))
            .all(clear))
    }
    /// Whether no input of the kernel and no scratch tile has a name.
    pub fn is_free_name(&self, name: &Name) -> bool {
        let program = &self.way.draft.program;
        let mut inputs = program
            .main()
            .inputs
            .iter()
            .map(|&input| &program.values[input].name);
        let mut scratch = self.at.scratch.iter();
        !scratch.any(|&id| self.plan.buffers[id].name == *name)
            && !inputs.any(|input| name.is(program, input))
    }
    fn like(&self, kept: Kept) -> ValueId {
        match kept.checked_sub(self.tiles.len()) {
            Some(part) => self.runs.parts[part].like,
            None => kept,
        }
    }

    fn scratch(&mut self, kept: Kept, twin: Option<BufferId>) -> Result<BufferId, Refusal> {
        let tile = self.tile_of(kept)?;
        let typed = &self.way.draft.program.values[self.like(kept)];
        let table = |&&id: &&BufferId| {
            let mut lives = self.at.lives.iter();
            lives.any(|life| life.buffer == Some(id) && life.start == 0)
        };
        let tables = self.at.scratch.iter().filter(table).count();
        let number = self.at.scratch.len() - tables + 1;
        let stem = match kept.checked_sub(self.tiles.len()) {
            Some(part) => self.runs.parts[part].name,
            None => Stem::Numbered("s", number),
        };
        let name = Name {
            stem,
            ..Name::default()
        };
        let name = name.until(|name| self.is_free_name(name));
        let (id, buffer) = self.plan.buffers.add();
        buffer.name = name;
        (buffer.computed_as, buffer.stored_as) = (typed.computed_as, typed.stored_as);
        buffer.tile = *tile;
        buffer.twin_of = twin;
        self.at.scratch.push(id);
        Ok(id)
    }

    /// A bank serves one request a cycle, so where a run would write the tile
    /// it reads, the older value moves to a twin of the tile.
    fn stage(&mut self) {
        let outputs = self.at.outputs.iter().chain(&self.at.scratch);
        let tiles: Vec<BufferId> = outputs.copied().collect();
        for id in tiles {
            let inside = |life: &Life| life.buffer == Some(id) && life.start > 0;
            let lives = self.at.lives.iter().enumerate();
            let mut values: Vec<Kept> = lives.filter(|(_, l)| inside(l)).map(|(v, _)| v).collect();
            values.sort_by_key(|&v| self.at.lives[v].start);
            let mut twin = None;
            let mut moved = false;
            for pair in values.windows(2).rev() {
                let [old, new] = pair else { continue };
                let (life, next) = (self.at.lives[*old], self.at.lives[*new]);
                let own =
                    self.at.outputs.contains(&id) && self.links.returned.get(*old) == Some(&true);
                moved = !moved
                    && !own
                    && !life.stored
                    && life.filled.is_none()
                    && life.stop == next.start
                    && self.streams_over(next.start, *old);
                if moved {
                    let twin = *twin.get_or_insert_with(|| {
                        let of = &self.plan.buffers[id];
                        let (name, types, tile) =
                            (of.name, (of.computed_as, of.stored_as), of.tile);
                        let (new, buffer) = self.plan.buffers.add();
                        buffer.name = Name {
                            suffix: Some("stage"),
                            ..name
                        };
                        (buffer.computed_as, buffer.stored_as) = types;
                        buffer.tile = tile;
                        buffer.twin_of = Some(id);
                        self.at.scratch.push(new);
                        new
                    });
                    self.at.lives[*old].buffer = Some(twin);
                }
            }
        }
    }

    /// Tells which block of its values a scratch tile holds on each step.
    fn follow_loops(&mut self, id: BufferId) -> Result<(), Refusal> {
        let mut tile = self.plan.buffers[id].tile;
        let mut follows: Option<Option<Tile>> = None;
        let mut fresh = true;
        let mut block = None;
        for kept in 0..self.at.lives.len() {
            let life = &self.at.lives[kept];
            if life.buffer != Some(id) {
                continue;
            }
            if life.start == 0 {
                // A table of the run itself is new each time.
                for dim in tile.iter_mut() {
                    *dim = Dim::whole(dim.size);
                }
                self.plan.buffers[id].tile = tile;
                return Ok(());
            }
            if let Some(filled) = life.filled {
                (fresh, block) = (false, Some(self.at.pieces[filled].block));
                continue;
            }
            let mut writers = (0..self.runs.done.len()).map(|place| self.run(place));
            let guarded = |run: &Run| run.writes.iter().any(|w| w.1 == kept) && !run.on.is_empty();
            let loaded = self.at.pieces.iter().any(|pieces| {
                let cat = self.way.draft.program[pieces.op].results[0];
                cat == kept && !self.run(pieces.carrier).on.is_empty()
            });
            if !life.lives_on && !loaded && !writers.any(guarded) {
                continue;
            }
            fresh = false;
            let own = *self.tile_of(kept)?;
            follows = Some(match follows {
                None => Some(own),
                Some(known) => known.filter(|known| *known == own),
            });
        }
        let known = follows.flatten().filter(|_| block.is_none());
        for (place, dim) in tile.iter_mut().enumerate() {
            *dim = match known {
                Some(known) => known[place],
                None => Dim::whole(dim.size),
            };
        }
        if let Some(first) = tile.first_mut() {
            if fresh {
                let all = (0..self.plan.loops.len()).map(Loops::one);
                first.loops = all.fold(Loops::default(), Loops::with);
            } else if let Some((position, hold)) = block.flatten() {
                (first.loops, first.hold) = (Loops::one(position), hold);
            }
        }
        self.plan.buffers[id].tile = tile;
        Ok(())
    }

    /// The copies that bring a cat's pieces into its tile.
    fn load_pieces(&mut self) -> Result<(), Refusal> {
        let program = &self.way.draft.program;
        for pieces in &self.at.pieces {
            let OpKind::Cat { dim } = program[pieces.op].kind else {
                continue;
            };
            let cat = program[pieces.op].results[0];
            let Some(id) = self.at.lives[cat].buffer else {
                continue;
            };
            let run = self.run(pieces.carrier);
            for (piece, start) in program.pieces(pieces.op, dim) {
                if !self.links.loaded[piece] || program.values[piece].elements() == 0 {
                    continue;
                }
                let tile = self.tile(piece)?;
                let load = self.way.load(piece);
                if load.is_some_and(|load| load.cuts_padding(program, tile)) {
                    return Err(Refusal::unbuilt(format!(
                        "a tile of {}, a cat's piece its load pads, cuts a padded dim or is landed through views; a window load moving another part of its input per block is not built",
                        self.name(piece)
                    )));
                }
                let (mut moves, tile) = self.copy(piece)?;
                let (tensor, name) = self.copied(self.input_of(piece), piece);
                let sizes = sizes_of(self.tile(piece)?);
                let steps = self
                    .way
                    .piece_steps(pieces.op, dim, piece, self.tiles, self.plan)?;
                let mut on = pieces.on.unwrap_or(run.on);
                let mut lies = Window::along(dim, start, &sizes);
                if let Some((start, steps)) = steps {
                    // The copy counts its blocks from the cat's first.
                    steps.iter().try_for_each(|&condition| on.push(condition))?;
                    let shape: Dims = Few::collect(program.shape(piece).iter().copied())?;
                    let mut seen = shape;
                    let from = |dim: usize| moves.order.map_or(dim, |order| order[dim]);
                    (0..shape.len()).for_each(|dim| seen[from(dim)] = shape[dim]);
                    let window = moves.window.get_or_insert(Window::along(0, 0, &seen));
                    window.start[from(dim)].at -= start;
                    lies = Window::along(0, 0, &sizes);
                }
                let buffer = &self.plan.buffers[id];
                let own = &program.values[piece];
                let types = (own.computed_as, own.stored_as);
                let other = types != (buffer.computed_as, buffer.stored_as);
                self.plan.passes[pieces.carrier].loads.push(PartCopy {
                    buffer: id,
                    part: lies,
                    copy: DmaCopy {
                        tensor,
                        name,
                        moves,
                        tile: Some(tile),
                        other_types: other.then_some(types),
                        on,
                    },
                });
            }
        }
        Ok(())
    }

    /// The copies that store the results, each from its own tile or from that
    /// of the value it is a part or a view of.
    fn store_results(&mut self) -> Result<(), Refusal> {
        let way = self.way;
        let mut others = vec![];
        let filled = |kept: Kept| {
            let of = |p: &&Pieces| way.draft.program[p.op].results[0] == kept;
            self.at.pieces.iter().find(of).map(|p| p.carrier)
        };
        for (place, result) in way.draft.results.iter().enumerate() {
            let value = result.value;
            let packs = |packer: Packer| packer.packs(&way.draft, value);
            if way.packer.is_some_and(packs) {
                continue;
            }
            let (holder, piece) = self.stored_in(value);
            self.check_kept(value)?;
            let Some(id) = self.at.lives[holder].buffer else {
                return Err(Refusal::invalid(format!(
                    "{}: no pass writes result {place}, which the loop stores",
                    self.way.draft.name
                )));
            };
            let name = way.result_name(place);
            let own = holder == value && self.plan.buffers[id].name == name;
            let tile = *self.tile(value)?;
            let mut store = DmaCopy {
                tensor: result.result,
                name,
                moves: self.stored(result)?,
                ..DmaCopy::default()
            };
            let [writer, adder] = [holder, value].map(|kept| {
                let writes = |&place: &usize| self.run(place).writes.iter().any(|w| w.1 == kept);
                (0..self.runs.done.len()).rfind(writes)
            });
            // The tile that the rounds of a sum in a cat add to is stored too.
            let sum = self.at.lives[value].buffer.filter(|_| piece.is_some());
            if let (Some(id), Some(adder)) = (sum, adder) {
                let on = self.store_steps(name, &tile, &self.run(adder).on)?;
                self.plan.buffers[id].store = Some(DmaCopy { on, ..store });
            }
            if let Some(writer) = writer {
                store.on = self.store_steps(name, &tile, &self.run(writer).on)?;
            }
            if own {
                self.plan.buffers[id].store = Some(store);
                continue;
            }
            self.check_steps(value, holder, id)?;
            store.tile = Some(tile);
            let types = |v: ValueId| {
                let value = &way.draft.program.values[v];
                (value.computed_as, value.stored_as)
            };
            let buffer = &self.plan.buffers[id];
            let other = types(value) != (buffer.computed_as, buffer.stored_as);
            store.other_types = other.then_some(types(value));
            let slice = match piece {
                Some(_) => None,
                None => self.slice_of(value, holder),
            };
            let store = PartCopy {
                buffer: id,
                part: match piece {
                    Some(piece) => piece,
                    None => self.window(slice.unwrap_or(holder))?,
                },
                copy: store,
            };
            let inside = match slice {
                Some(slice) => self.inside(slice)?.map(|inside| (slice, inside)),
                None => None,
            };
            let stores = match inside {
                Some((slice, inside)) => self.store_inside(result, slice, inside, store)?,
                None => [Some(store), None],
            };
            let pass = writer.or_else(|| filled(holder));
            let found = self.runs.stored.iter().position(|&v| v == value);
            for store in stores.into_iter().flatten() {
                others.extend(pass.map(|pass| (found.filter(|_| piece.is_none()), pass, store)));
            }
        }
        // The pieces of cats are stored first.
        others.sort_by_key(|&(found, ..)| found);
        for (_, pass, store) in others {
            self.plan.passes[pass].stores.push(store);
        }
        Ok(())
    }
    /// The slice that cuts a value out of the tile that holds it.
    fn slice_of(&self, value: ValueId, holder: Kept) -> Option<ValueId> {
        let mut at = value;
        while at != holder {
            if self.links.cuts[at].is_some() {
                return Some(at);
            }
            at = self.source(at);
        }
        None
    }
    /// Where the tiles that cut the dim a slice is cut along lie in it; None
    /// when they hold the dim whole.
    fn inside(&self, slice: ValueId) -> Result<Option<Inside>, Refusal> {
        let (program, source) = (&self.way.draft.program, self.source(slice));
        let Some(cut) = self.links.cuts[slice] else {
            return Ok(None);
        };
        let along = self.tile(source)?[cut.dim];
        if along.size == program.shape(source)[cut.dim] {
            return Ok(None);
        }
        let length = program.shape(slice)[cut.dim];
        match Inside::new(&along, cut.start, length, self.plan)? {
            Some(inside) => Ok(Some(inside)),
            None => Err(self.way.cuts_slice(slice, source, self.plan)),
        }
    }

    /// The stores of a slice from tiles that cut the dim it is cut along: of
    /// the tiles that lie in it, and of the one it ends in.
    fn store_inside(
        &self,
        result: &Stored,
        slice: ValueId,
        inside: Inside,
        mut store: PartCopy,
    ) -> Result<[Option<PartCopy>; 2], Refusal> {
        let (program, value) = (&self.way.draft.program, result.value);
        let kept = self.source(slice);
        let (tile, from) = (self.tile(value)?, sizes_of(self.tile(kept)?));
        let count = |sizes: &Dims| sizes.iter().product::<i64>();
        let Some(cut) = self.links.cuts[slice] else {
            return Ok([Some(store), None]);
        };
        if count(&sizes_of(tile)) != count(&from) {
            return Err(Refusal::unbuilt(format!(
                "{}: its tile {} is no regroup of the tile {} of {} it would be stored from; such a store is not built",
                self.name(value),
                tuple(&sizes_of(tile)),
                tuple(&from),
                self.name(kept)
            )));
        }
        let size = from[cut.dim];
        let held = self.way.space.holds(program, value, (slice, cut.dim));
        let end = inside
            .end
            .map(|(on, rest)| (on, rest, held.map(|(dim, _)| tile[dim].size * rest)));
        if let Some((_, rest, run)) = end {
            if run.is_none_or(|run| run % size != 0) {
                return Err(Refusal::unbuilt(format!(
                    "{} regroups the slice's last {rest} elements into no whole rows; their store is not built",
                    self.name(value)
                )));
            }
        }
        let Some((dim, unit)) = held.filter(|(_, unit)| cut.start % unit == 0) else {
            return Err(Refusal::unbuilt(format!(
                "{} regroups a slice of {} from {} along a dim it holds no whole elements of; storing it from tiles that move with the grid is not built",
                self.name(value),
                self.name(kept),
                cut.start
            )));
        };
        let moves = &mut store.copy.moves;
        let whole = match moves.seen_as {
            Some(whole) => whole,
            None => Few::collect(program.shape(value).iter().copied())?,
        };
        let at = moves.order.map_or(dim, |order| order[dim]);
        let none = Few::collect(whole.iter().map(|_| 0))?;
        let place = moves.place.get_or_insert(Place { start: none, whole });
        place.start[at] -= cut.start / unit;
        let mut seen = whole;
        seen[at] += cut.start / unit;
        moves.seen_as = Some(seen);
        store.part.start[cut.dim] = Default::default();
        store.part.count[cut.dim] = size;
        let mut last = None;
        if let Some((on, rest, Some(run))) = end {
            let mut end = store;
            let copy = &mut end.copy;
            copy.name.suffix = Some("end");
            copy.name = copy.name.until(|name| self.is_free_name(name));
            copy.moves.pitch = Some(sizes_of(tile));
            if let Some(tile) = &mut copy.tile {
                tile[dim].size = run / size;
            }
            copy.on.push(on)?;
            end.part.count[cut.dim] = rest;
            last = Some(end);
        }
        let first = match inside.whole {
            Some(steps) => {
                steps
                    .iter()
                    .try_for_each(|&condition| store.copy.on.push(condition))?;
                Some(store)
            }
            None => None,
        };
        Ok([first, last])
    }
    /// The value whose tile a result is stored from, and where a piece that a
    /// run puts straight into its cat lies in it.
    fn stored_in(&self, value: ValueId) -> (Kept, Option<Window>) {
        let holder = self.holder(value);
        let mut writes = self
            .runs
            .done
            .iter()
            .flat_map(|&run| &self.runs.runs[run].writes);
        match writes.find(|w| w.0 == holder && w.1 != holder) {
            Some(&(_, cat, piece)) => (cat, piece),
            None => (holder, None),
        }
    }
    fn stored(&self, result: &Stored) -> Result<Moves, Refusal> {
        let mut moves = Moves::default();
        if let Some((order, shape)) = &result.order {
            moves.order = Some(Few::collect(order.iter().copied())?);
            moves.seen_as = Some(Few::collect(shape.iter().copied())?);
        }
        if let Some((dim, start, whole)) = &result.part {
            let start = (0..whole.len()).map(|d| if d == *dim { *start } else { 0 });
            moves.place = Some(Place {
                start: Few::collect(start)?,
                whole: Few::collect(whole.iter().copied())?,
            });
            if moves.seen_as.is_none() {
                let own = self.way.draft.program.shape(result.value);
                moves.seen_as = Some(Few::collect(own.iter().copied())?);
            }
        }
        Ok(moves)
    }

    /// Refuses a result that renames or cuts a tile no pass writes.
    fn check_kept(&self, value: ValueId) -> Result<(), Refusal> {
        let draft = &self.way.draft;
        let kept = |v: ValueId| self.at.lives[v].buffer.is_some() && !self.links.loaded[v];
        let mut holder = self.unviewed(value);
        if self.links.cuts[holder].is_some() {
            holder = self.source(holder);
        }
        if kept(holder) || holder == value {
            return Ok(());
        }
        if self.links.loaded[holder] {
            self.copy(holder)?;
        }
        Err(Refusal::unbuilt(format!(
            "{}: a result renames a window of the tile of {}, which is no scratch tile; a store from a kernel input's tile is not built",
            draft.name,
            self.name(holder)
        )))
    }
    /// Refuses a result stored from the tile of another one that moves
    /// otherwise.
    fn check_steps(&self, value: ValueId, holder: Kept, id: BufferId) -> Result<(), Refusal> {
        let steps = |p: &usize| self.plan.loops[*p].steps > 1;
        let moving = |tile: &Tile| {
            let loops = tile.iter().flat_map(|dim| dim.loops.iter());
            loops
                .filter(steps)
                .map(Loops::one)
                .fold(Loops::default(), Loops::with)
        };
        let output = self.at.outputs.contains(&id);
        if output && moving(self.tile(value)?) != moving(&self.plan.buffers[id].tile) {
            return Err(Refusal::unbuilt(format!(
                "{}: {} renames {}, of another result's tile stepped on other grid dims; storing it from that tile is not built",
                self.way.draft.name,
                self.name(value),
                self.name(holder)
            )));
        }
        Ok(())
    }

    /// The part of a tile that holds a slice, or all of a tile.
    fn window(&self, value: ValueId) -> Result<Window, Refusal> {
        match self.cut_window(value)? {
            (_, Some(window)) => Ok(window),
            (holder, None) => Ok(Window::along(0, 0, &sizes_of(self.tile(holder)?))),
        }
    }

    /// The part a slice of a slice of a tile is of it, and whose tile it is.
    fn cut_window(&self, slice: ValueId) -> Result<(ValueId, Option<Window>), Refusal> {
        let Some(cut) = self.links.cuts[slice] else {
            return Ok((slice, None));
        };
        let mut window = Window::along(cut.dim, cut.start, &sizes_of(self.tile(slice)?));
        window.step[cut.dim] = cut.step;
        let not_held = || {
            Refusal::unbuilt(format!(
                "{} is a window of {}, which no buffer of the kernel holds; a window of a window is not built",
                self.name(slice),
                self.name(self.source(slice))
            ))
        };
        let mut above = slice;
        let mut two_dims = false;
        loop {
            let source = self.source(above);
            if self.runs.renames[source].is_some() {
                let kept = self.unviewed(source);
                if self.links.cuts[kept].is_none() || !self.links.returned[source] {
                    return Err(not_held());
                }
                return Err(Refusal::unbuilt(format!(
                    "{} slices {}, a view of a window of {}; reading a slice of a regrouped window is not built",
                    self.name(slice),
                    self.name(source),
                    self.name(self.holder(source))
                )));
            }
            let Some(below) = self.links.cuts[source] else {
                // A second read of an input that is cut along two dims is not
                // built.
                let kind = &self.way.draft.program.values[source].source;
                if two_dims && matches!(kind, Source::SecondRead(_)) {
                    return Err(not_held());
                }
                return Ok((source, Some(window)));
            };
            self.way.slice_steps(source, self.tiles, self.plan)?;
            two_dims |= below.dim != cut.dim;
            let start = &mut window.start[below.dim];
            start.at = below.start + start.at * below.step;
            window.step[below.dim] *= below.step;
            above = source;
        }
    }

    /// What a run reads for one of its reads.
    pub fn reading(&self, kept: Kept, part: Option<Window>) -> Result<Reading, Refusal> {
        let tile = (kept < self.tiles.len()).then(|| self.unviewed(kept));
        let (holder, mut window) = match tile {
            Some(value) => {
                let (holder, cut) = self.cut_window(value)?;
                (holder, cut.or(part))
            }
            None => (kept, part),
        };
        let life = &self.at.lives[holder];
        if let Some(within) = life.within {
            let mut inside = window.unwrap_or(within);
            if window.is_some() {
                for (start, below) in inside.start.iter_mut().zip(within.start.iter()) {
                    (start.at, start.moves) = (start.at + below.at, below.moves);
                }
            }
            window = Some(inside);
        }
        let Some(buffer) = life.buffer else {
            let name = match holder < self.tiles.len() {
                true => self.name(holder),
                false => "a part",
            };
            return Err(Refusal::invalid(format!("no tile holds {name}")));
        };
        Ok(Reading {
            value: tile,
            buffer,
            window,
        })
    }
    pub fn buffer_of(&self, kept: Kept) -> Option<BufferId> {
        self.at.lives[kept].buffer
    }

    /// The conditions a store takes from the last run that writes its tile:
    /// none that the loops give it anyway.
    fn store_steps(&self, name: Name, tile: &Tile, on: &Steps) -> Result<Steps, Refusal> {
        let steps = |p: usize| self.plan.loops[p].steps;
        let moved = |p: usize| steps(p) > 1 && tile.iter().any(|dim| dim.loops.contains(p));
        let every = |p: usize| {
            let mut dims = tile.iter().filter(|dim| dim.loops.contains(p));
            dims.any(|dim| dim.loops == Loops::one(p) && dim.hold == 1 && dim.wrap.is_none())
        };
        let mut kept = Steps::default();
        let mut rest = Steps::default();
        for &condition in on.iter() {
            let mut loops = condition.loops.iter();
            match (loops.next(), loops.next()) {
                (Some(p), None) if every(p) => kept.push(condition)?,
                _ => rest.push(condition)?,
            }
        }
        let innermost = (0..self.plan.loops.len()).rfind(|&p| moved(p));
        let named = || {
            rest.iter()
                .flat_map(|c| c.loops.iter())
                .filter(|&p| steps(p) > 1)
        };
        if named().all(|p| innermost.is_none_or(|inner| p > inner)) {
            return Ok(kept);
        }
        let text = || name.text(&self.way.draft.program);
        for condition in rest.iter() {
            if condition.test != Test::Is(self.plan.count(condition.loops) - 1) {
                let dims: Vec<usize> = condition.loops.iter().collect();
                return Err(Refusal::unbuilt(format!(
                    "{}: written on grid steps other than the last along dims {dims:?}; a store waiting for them is not built",
                    text()
                )));
            }
            if condition.loops.iter().any(moved) {
                return Err(Refusal::unbuilt(format!(
                    "{}: its tile steps along a grid dim its writer runs on the last step of only; its store is not built",
                    text()
                )));
            }
            kept.push(*condition)?;
        }
        Ok(kept)
    }
}

/// The time of a run; the copies in front of them all stand at 1.
fn run_time(place: usize) -> usize {
    place + 2
}

/// Whether every step that meets some conditions meets the others too.
fn implies(on: &Steps, others: &Steps) -> bool {
    let meets = |one: &Condition, other: &Condition| {
        one == other
            || matches!(one.test, Test::Is(n) if one.loops == other.loops && other.test.holds(n))
    };
    others
        .iter()
        .all(|other| on.iter().any(|one| meets(one, other)))
}
