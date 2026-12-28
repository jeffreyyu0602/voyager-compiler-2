//! Folds, and ops that take a whole trip (`planner/README.md`, section 5).
use super::{Open, Room, Walk};
use crate::backend::voyager::cost::is_worth_a_second_trip;
use crate::backend::voyager::hardware::{ceil, MAX_FETCH_LOOP};
use crate::backend::voyager::planner::units::{self, Trip};
use crate::codegen::axes::Span;
use crate::codegen::ir::folds::{Fold, Join};
use crate::codegen::ir::ops;
use crate::codegen::plan::{
    self, BufferId, Dim, Few, Held, Loops, PassId, Placed, Read, Reduction, Start, Table, Tile,
    TileOp, Window, Write,
};
use crate::codegen::planning::draft::whole;
use crate::codegen::planning::kernel::{invalid, Step};
use crate::codegen::planning::refusal::Refusal;
use std::ops::Range;

/// What the trips and steps of a fold have each written a part of.
struct FoldTable {
    buffer: BufferId,
    /// All that they have written.
    all: Window,
    /// Its dims that are still to be folded.
    slots: Range<usize>,
}

impl Walk<'_> {
    /// Which unit folds a tile of these sizes: the reducer adds up the lanes of a
    /// vector, the accumulator keeps them. RTL: `vector_unit/{Reducer,Accumulator}.h`.
    fn place_of(&self, sizes: &[i64], fold: &Fold) -> Placed {
        let last = sizes.iter().rposition(|&size| size > 1);
        match last.is_some_and(|last| fold.dims.contains(&last)) {
            true => Placed::Reducer,
            false => Placed::Accumulator,
        }
    }

    /// Whether the ops behind a fold go on in its pass, which folds a tile of `folded`
    /// elements to `results`.
    fn goes_on(&self, pass: PassId, place: Placed, folded: &[i64], results: &[i64]) -> bool {
        let lanes = self.hardware.lanes;
        let vectors = |sizes: &[i64]| ceil(sizes.iter().product(), lanes);
        let held = self.plan.passes[pass].reads.iter().map(|read| read.held);
        let widths = held.filter_map(|held| match held {
            Held::Tile(buffer, _) => Some(self.plan.buffers[buffer].stored_as.bits),
            Held::Input(_) => None,
        });
        // A vector of the widest tile takes this long.
        let bits = lanes * widths.max().map_or(0, i64::from);
        let beats = ceil(bits, self.hardware.vector_port()).max(1);
        is_worth_a_second_trip(place, vectors(folded) * beats, vectors(results))
    }

    /// Adds a fold. One that a trip does alone leaves the pass open. Else the trip
    /// writes its part into a table, which the last step folds in a pass of its
    /// own.
    pub(super) fn fold(
        &mut self,
        mut open: Open,
        step: &Step,
        fold: &Fold,
        operands: Few<plan::Operand, 12>,
    ) -> Result<Open, Refusal> {
        let dims = &step.operands[0].dims;
        let sizes = self.sizes(dims);
        if self.vectors(&sizes, fold)? > MAX_FETCH_LOOP {
            return Err(Refusal::unbuilt("a fold in several trips behind other ops"));
        }
        let folded = fold.dims.iter().flat_map(|&dim| dims[dim].iter().copied());
        let cut = self.tiled.loops(&folded.collect::<Vec<_>>());
        if !cut.is_empty() && self.form.room >= Room::Little {
            return self.sum_in_rounds(open, step, fold, &sizes, cut);
        }
        if !cut.is_empty() {
            let table = self.fold_part(open, step, fold, &sizes, [0, 1], None)?;
            return self.fold_table(step, fold, table);
        }
        let place = self.place_of(&sizes, fold);
        let result = self.sizes(&self.kernel.dims[&step.results[0]]);
        self.push(&mut open, TileOp::Op(step.op), operands, &result, place)?;
        let goes_on = self.goes_on(open.pass, place, &sizes, &result);
        open.trip.fold(place, goes_on);
        Ok(open)
    }

    /// Has each step fold its tile and add it to the sum of the steps before.
    fn sum_in_rounds(
        &mut self,
        mut open: Open,
        step: &Step,
        fold: &Fold,
        sizes: &[i64],
        cut: Loops,
    ) -> Result<Open, Refusal> {
        let value = step.results[0];
        let dims = self.kernel.tile_dims(value);
        let kept = self.tiled.loops(&dims.concat());
        let (tile, own) = self.tile_for(value, dims)?;
        let is_inside = kept.iter().last() > cut.iter().next();
        let is_part = open.spans.iter().any(|span| cut.meets(span.loops));
        if fold.how != Join::Sum || is_inside || is_part || own.is_some() {
            return Err(Refusal::unbuilt("such a running fold"));
        }
        let place = self.place_of(sizes, fold);
        let reduce = TileOp::Reduce {
            how: Reduction::Sum,
            dims: Few::collect(fold.dims.iter().copied())?,
            keep: false,
        };
        let left = (0..sizes.len()).filter(|dim| !fold.dims.contains(dim));
        let left: Vec<i64> = left.map(|dim| sizes[dim]).collect();
        self.push_one(&mut open, reduce, &left, place)?;
        let result = self.sizes(dims);
        if left != result {
            let view = TileOp::View(Few::collect(result.iter().copied())?);
            self.push_one(&mut open, view, &result, Placed::None)?;
        }
        open.value = value;
        open.follows = open.follows.with(cut).with(kept);
        let ready = open.ready.with(cut);
        let sum = self.add_buffer(value, tile, ready, open.spans)?;
        let mut first = self.copy_of(&open)?;
        first.narrow(&Few::collect([Span {
            loops: cut,
            first: 0,
            end: 1,
        }])?)?;
        self.write_sum(&first, sum);
        self.end(&first)?;
        // There is no room for a tile of its own, whatever the second trip takes.
        open.trip.fold(place, true);
        self.add_sum(&mut open, sum)?;
        open.sum = Some(self.rounds_of(&open, cut, sum));
        open.ready = ready;
        Ok(open)
    }

    /// Folds a tile of more vectors than a trip counts: each trip a part of it
    /// into a table, the last one that. None if one trip is enough.
    pub(super) fn fold_in_trips(
        &mut self,
        step: &Step,
        fold: &Fold,
    ) -> Result<Option<Open>, Refusal> {
        let operand = &step.operands[0];
        let mut sizes = self.sizes(&operand.dims);
        let vectors = self.vectors(&sizes, fold)?;
        if vectors <= MAX_FETCH_LOOP {
            return Ok(None);
        }
        // They share the outermost dim that a trip folds.
        let mut folded = fold.dims.iter().copied();
        let shared = folded.find(|&dim| sizes[dim] > 1).unwrap_or(0);
        let is_enough = |trips: &i64| {
            sizes[shared] % trips == 0 && vectors % trips == 0 && vectors / trips <= MAX_FETCH_LOOP
        };
        let Some(trips) = (2..=sizes[shared]).find(is_enough) else {
            return Err(Refusal::unbuilt("a fold whose trips are not alike"));
        };
        let all = sizes.clone();
        sizes[shared] /= trips;
        self.settle(operand)?;
        let mut table = None;
        for trip in 0..trips {
            let mut open = self.open_pass(Trip::new(), step.results[0]);
            let read = self.read(&mut open, operand)?;
            let plan::Operand::Read(at) = read else {
                return Err(Refusal::unbuilt("a fold in several trips behind a view"));
            };
            let plan = &mut *self.draft.plan;
            let reads = &mut plan.passes[open.pass].reads;
            let Held::Tile(buffer, part @ None) = &mut reads[usize::from(at)].held else {
                return Err(Refusal::unbuilt(
                    "a fold in several trips of a part of a tile",
                ));
            };
            let tile = plan.buffers[*buffer].tile;
            if !tile.iter().map(|dim| dim.size).eq(all.iter().copied()) {
                return Err(Refusal::unbuilt("a fold in several trips of another shape"));
            }
            let mut own = whole(&tile)?;
            own.count[shared] = sizes[shared];
            own.start[shared].at = trip * sizes[shared];
            *part = Some(own);
            open.last = read;
            table = Some(self.fold_part(open, step, fold, &sizes, [trip, trips], table)?);
        }
        table
            .map(|table| self.fold_table(step, fold, table))
            .transpose()
    }

    /// Has a pass fold what it can of a tile of these sizes in one trip, and write
    /// it into the table of all trips and steps.
    fn fold_part(
        &mut self,
        mut open: Open,
        step: &Step,
        fold: &Fold,
        sizes: &[i64],
        [trip, trips]: [i64; 2],
        table: Option<FoldTable>,
    ) -> Result<FoldTable, Refusal> {
        let dims = &step.operands[0].dims;
        let folded = fold.dims.iter().flat_map(|&dim| dims[dim].iter().copied());
        let cut = self.tiled.loops(&folded.collect::<Vec<_>>());
        let reduce = TileOp::Reduce {
            how: reduction(fold)?,
            dims: Few::collect(fold.dims.iter().copied())?,
            keep: false,
        };
        let left = (0..sizes.len()).filter(|dim| !fold.dims.contains(dim));
        let left: Vec<i64> = left.map(|dim| sizes[dim]).collect();
        let place = self.place_of(sizes, fold);
        self.push_one(&mut open, reduce, &left, place)?;

        // A dim for each loop that steps what is kept inside one that cuts the fold,
        // for the trips and for each of these; then what is left. So what is folded
        // together lies together.
        let mut tile = Tile::default();
        let (mut part, mut all) = (Window::default(), Window::default());
        let mut add = |tile: &mut Tile, dim: Dim, own: (Start, i64), read: (Start, i64)| {
            for (window, (start, count)) in [(&mut part, own), (&mut all, read)] {
                window.start.push(start)?;
                window.count.push(count)?;
                window.step.push(1)?;
            }
            tile.push(dim)
        };
        let from = |at, moves| Start { at, moves };
        let outermost = cut.iter().next().unwrap_or(self.plan.loops.len());
        let kept = (0..dims.len()).filter(|dim| !fold.dims.contains(dim));
        let mut row = Dim::whole(1);
        for own in kept.map(|dim| self.tiled.dim(&dims[dim])) {
            row.size *= own.size;
            for position in own.loops.iter() {
                if position < outermost {
                    row.loops = row.loops.with(Loops::one(position));
                    continue;
                }
                // One that repeats the operand gives the same parts again.
                if !open.follows.contains(position) {
                    continue;
                }
                let steps = self.plan.loops[position].steps;
                let own = (from(0, Some((position, 1))), 1);
                add(&mut tile, Dim::whole(steps), own, own)?;
            }
        }
        let first = tile.len();
        if trips > 1 {
            let own = (from(trip, None), 1);
            add(&mut tile, Dim::whole(trips), own, (from(0, None), trips))?;
        }
        for position in cut.iter() {
            // A slice is there on some steps only.
            let mut own = open.spans.iter();
            let own = own.find(|span| span.loops == Loops::one(position));
            let [first, end] = own.map_or([0, self.plan.loops[position].steps], |own| {
                [own.first, own.end]
            });
            let steps = end - first;
            let own = (from(-first, Some((position, 1))), 1);
            add(&mut tile, Dim::whole(steps), own, (from(0, None), steps))?;
        }
        let slots = first..tile.len();
        // The unit writes what is left without a gap, in whole vectors.
        let own = (from(0, None), row.size);
        row.size = ceil(row.size, self.hardware.lanes) * self.hardware.lanes;
        add(&mut tile, row, own, own)?;
        open.follows = open.follows.with(cut);
        let ready = open.ready.with(cut);
        let table = match table {
            Some(table) => table,
            None => {
                // What the last step folds follows no loop any more.
                let spans = open.spans.iter().copied();
                let spans = spans.filter(|span| !cut.meets(span.loops));
                let spans = Few::collect(spans)?;
                FoldTable {
                    buffer: self.add_buffer(step.results[0], tile, ready, spans)?,
                    all,
                    slots,
                }
            }
        };
        let view = TileOp::View(part.count);
        self.push_one(&mut open, view, &part.count, Placed::None)?;
        self.plan.passes[open.pass]
            .writes
            .push(Write::new(open.last, table.buffer, Some(part)));
        self.end(&open)?;
        Ok(table)
    }

    /// Opens the pass that folds what all trips and steps have left.
    fn fold_table(
        &mut self,
        step: &Step,
        fold: &Fold,
        FoldTable { buffer, all, slots }: FoldTable,
    ) -> Result<Open, Refusal> {
        let value = self.kernel.module[step.op].results[0];
        let result = self.sizes(&self.kernel.dims[&value]);
        let mut open = self.open_pass(Trip::new(), value);
        open.ready = self.ready[buffer];
        open.follows = self.tiled.loops(&self.kernel.dims[&value].concat());
        open.narrow(&self.spans[buffer])?;
        let tile = self.plan.buffers[buffer].tile;
        let is_all = all
            .count
            .iter()
            .zip(tile.iter())
            .all(|(&n, dim)| n == dim.size);
        self.plan.passes[open.pass]
            .reads
            .push(Read::own(Held::Tile(buffer, (!is_all).then_some(all))));
        open.last = plan::Operand::Read(0);
        if fold.how == Join::Mean {
            // Ahead of the accumulator it takes no trip of its own.
            let dims = &step.operands[0].dims;
            let axes = fold
                .dims
                .iter()
                .flat_map(|&dim| self.tiled.axes.of(&dims[dim]));
            let count: i64 = axes.map(|axis| self.tiled.axes.axes[axis].length).product();
            let scale = TileOp::Scale(1. / count as f64);
            self.push_one(&mut open, scale, &all.count, Placed::InputScale)?;
        }
        let reduce = TileOp::Reduce {
            how: reduction(fold)?,
            dims: Few::collect(slots.clone())?,
            keep: false,
        };
        let left = [&all.count[..slots.start], &all.count[slots.end..]].concat();
        self.push_one(&mut open, reduce, &left, Placed::Accumulator)?;
        let goes_on = self.goes_on(open.pass, Placed::Accumulator, &all.count, &result);
        open.trip.fold(Placed::Accumulator, goes_on);
        if left != result {
            let sizes = Few::collect(result.iter().copied())?;
            self.push_one(&mut open, TileOp::View(sizes), &result, Placed::None)?;
        }
        if let Some(op) = self.plan.passes[open.pass].ops.last_mut() {
            op.makes = Some(value);
        }
        Ok(open)
    }

    /// How many vectors a trip folds into one result. The first fetch reads them one
    /// after the other, so the rows that it reads are whole vectors.
    fn vectors(&self, sizes: &[i64], fold: &Fold) -> Result<i64, Refusal> {
        let folded: i64 = fold.dims.iter().map(|&dim| sizes[dim]).product();
        let is_folded = |dim: &usize| sizes[*dim] == 1 || fold.dims.contains(dim);
        let is_kept = |dim: &usize| sizes[*dim] == 1 || !fold.dims.contains(dim);
        let last = (0..sizes.len()).rev();
        let (width, vector, count) = match self.place_of(sizes, fold) {
            Placed::Reducer => {
                let row = last.take_while(is_folded).map(|dim| sizes[dim]).product();
                let lanes = self.hardware.reducer_lanes;
                (row, lanes, folded / lanes)
            }
            _ => {
                let row = last.take_while(is_kept).map(|dim| sizes[dim]).product();
                (row, self.hardware.lanes, folded)
            }
        };
        let width: i64 = width;
        match width % vector {
            0 => Ok(count),
            _ => Err(Refusal::limit(format!(
                "a fold of rows of {width}, which are no whole vectors"
            ))),
        }
    }

    /// Adds the tiles that a softmax or a norm keeps for itself.
    pub(super) fn add_tables(&mut self, open: &Open, step: &Step) -> Result<(), Refusal> {
        let op = &self.kernel.module[step.op];
        if op.target.is_pool() {
            let dims = &step.operands[0].dims;
            let channels = self.tiled.size(&dims[dims.len() - 1]);
            if channels % self.hardware.lanes != 0 {
                return Err(Refusal::limit(format!(
                    "{} over {channels} channels, which are no whole vectors",
                    op.name
                )));
            }
            let is_padded = self.reach(&step.operands[0]).is_some();
            if !is_padded && !units::is_centred_pool(self.kernel.module, step.op)? {
                return Err(Refusal::limit(format!(
                    "no fetch has the windows of {} over an image on chip",
                    op.name
                )));
            }
        }
        let tables: &[Table] = match op.target {
            ops::SOFTMAX | ops::SOFTMAX_ | ops::LOG_SOFTMAX_ => &[Table::Max, Table::Sum],
            ops::LAYER_NORM => &[Table::Mean, Table::Variance, Table::Normalized],
            ops::RMS_NORM => &[Table::MeanSquare],
            _ => return Ok(()),
        };
        let sizes = self.sizes(&step.operands[0].dims);
        let folded = match op.target {
            ops::LAYER_NORM | ops::RMS_NORM => {
                let shape: Vec<i64> = op.arg("normalized_shape").map_err(invalid)?;
                shape.len()
            }
            _ => 1,
        };
        let row: i64 = sizes[sizes.len() - folded..].iter().product();
        if row % self.hardware.lanes != 0 {
            return Err(Refusal::limit(format!(
                "{} over rows of {row}, which are no whole vectors",
                op.name
            )));
        }
        for &table in tables {
            // One vector a row.
            let mut sizes = sizes.clone();
            if table != Table::Normalized {
                sizes.truncate(sizes.len() - folded);
                sizes.push(self.hardware.lanes);
            }
            let tile = Few::collect(sizes.into_iter().map(Dim::whole))?;
            let id = self.add_buffer(op.results[0], tile, Loops::default(), open.spans)?;
            self.plan.passes[open.pass].scratch.push((table, id));
        }
        Ok(())
    }
}

/// How a trip joins what the ones before it have left.
fn reduction(fold: &Fold) -> Result<Reduction, Refusal> {
    match fold.how {
        Join::Max => Ok(Reduction::Max),
        Join::Sum | Join::Mean => Ok(Reduction::Sum),
        Join::Min => Err(Refusal::limit("no unit takes a minimum")),
    }
}
