//! From ops to passes: each op is a pass of its own, but for the pointwise ops that ride
//! a matrix op and the casts, which run in the pass that makes or reads their value
//! (`planner/README.md`, sections 3 and 4).
use super::layouts::Readings;
use super::units::is_norm_down;
use crate::backend::trainium::dialect::targets;
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions;
use crate::codegen::axes::Tiled;
use crate::codegen::ir::folds::Taps;
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;

use crate::codegen::plan::{self, BufferId, Few, Placed, Plan, TileOp};
use crate::codegen::planning::draft::{Draft, Open};
use crate::codegen::planning::kernel::{invalid, From, Kernel, Operand, Step};
use crate::codegen::planning::moves::{strides, Access};
use crate::codegen::planning::refusal::Refusal;
use cats::Joined;
use std::collections::{HashMap, HashSet};

mod cats;
mod gathers;
mod matrix_ops;
mod pads;
mod reads;

/// The ops, beside a dense conv, whose tiles are maps `[batch, channels, ..]`, a channel on a
/// partition.
pub const MAPS: [Target; 6] = [
    ops::CONV1D,
    ops::CONV2D,
    ops::MAX_POOL2D,
    ops::ADAPTIVE_AVG_POOL2D,
    ops::ADAPTIVE_AVG_POOL2D_,
    ops::GROUP_NORM,
];

/// Has what reads nothing of a matrix op run ahead of it, and the rest behind.
pub fn put_matrix_op_last(kernel: &mut Kernel<'_>) {
    let Some(matrix_op) = kernel.matrix_op.as_ref().map(|matrix_op| matrix_op.op) else {
        return;
    };
    let mut known: HashSet<ValueId> = HashSet::new();
    let steps = std::mem::take(&mut kernel.steps).into_iter();
    let (mut ahead, behind): (Vec<_>, Vec<_>) = steps.partition(|step| {
        let mut read = step.operands.iter().filter_map(|read| read.from.made());
        let is_behind = step.op == matrix_op || read.any(|value| known.contains(&value));
        if is_behind {
            known.extend(&step.results);
        }
        !is_behind
    });
    ahead.extend(behind);
    kernel.steps = ahead;
}

/// Makes the passes and buffers of one tile. Gives how the passes read and write the
/// buffers, which decides how these lie.
pub fn fill(
    kernel: &Kernel<'_>,
    hardware: &Hardware,
    tiled: &Tiled<'_>,
    plan: &mut Plan,
) -> Result<Readings, Refusal> {
    let is_maps = |step: &Step| {
        let target = kernel.module[step.op].target;
        MAPS.contains(&target) || target == targets().conv2d
    };
    let mut walk = Walk {
        kernel,
        hardware,
        draft: Draft::new(kernel, tiled, hardware, &[], plan)?,
        has_maps: kernel.steps.iter().any(is_maps),
        swapped: vec![],
        done: HashSet::new(),
        rows: HashMap::new(),
        joined: HashMap::new(),
        elements: HashMap::new(),
        readings: Readings::default(),
    };
    for step in &kernel.steps {
        if !walk.done.contains(&step.op) {
            walk.step(step)?;
        }
    }
    walk.draft.end_stores()?;
    let made = &walk.draft.plan;
    let whole = made.buffers.iter().filter_map(|own| own.store.as_ref());
    let parts = made.passes.iter().flat_map(|pass| &pass.stores);
    let stored: HashSet<usize> = whole
        .chain(parts.map(|part| &part.copy))
        .map(|copy| copy.tensor)
        .collect();
    if stored.len() < kernel.results.len() {
        return Err(Refusal::unbuilt("a result that no tile is stored as"));
    }
    let went = walk.draft.end_tiles()?;
    walk.readings.renumber(&went);
    Ok(walk.readings)
}

struct Walk<'a> {
    kernel: &'a Kernel<'a>,
    hardware: &'a Hardware,
    draft: Draft<'a>,
    /// Whether its tiles are maps.
    has_maps: bool,
    /// The tiles that are swapped on chip, by what they are moved from.
    swapped: Vec<((From, Access), BufferId)>,
    /// The ops that run in the pass of another one.
    done: HashSet<OpId>,
    /// By buffer that a pass writes, how many elements lie along a partition.
    rows: HashMap<BufferId, i64>,
    /// The cats that lie in a buffer, by their op.
    joined: HashMap<OpId, Joined>,
    /// The tiles of one element that are loaded, by the input.
    elements: HashMap<usize, BufferId>,
    readings: Readings,
}

/// The ops that take all elements of a partition's row together, those of the last dim.
const RUN_ALONG_ROWS: [Target; 5] = [
    ops::SOFTMAX,
    ops::LOG_SOFTMAX_,
    ops::LAYER_NORM,
    ops::RMS_NORM,
    ops::TOPK,
];

const ONE_VALUE: &str = "a row of one value that is repeated";
const APART: &str = "windows of a part or a repeat of an image on chip";

/// A value that a pass gives, and what it is there.
type Given = (ValueId, plan::Operand);

impl<'a> Walk<'a> {
    fn step(&mut self, step: &'a Step) -> Result<(), Refusal> {
        let module = self.kernel.module;
        let target = module[step.op].target;
        if target == ops::CAT {
            return self.join(step);
        }
        if ops::GATHERS.contains(&target) {
            return self.gather(step);
        }
        let matrix_op = self.kernel.matrix_op.as_ref();
        let matrix_op = matrix_op.filter(|own| own.op == step.op);
        for operand in &step.operands {
            self.settle(operand, matrix_op.is_some())?;
        }
        if let Some(matrix_op) = matrix_op {
            return self.matrix_op(step, matrix_op);
        }
        if target == ops::CONV1D {
            self.pad_row(step)?;
        }
        let second = self.second_of(step);
        if let Some(own) = second {
            for operand in &own.operands {
                if operand.from != From::Made(step.results[0]) {
                    self.settle(operand, false)?;
                }
            }
        }
        let mut open = self.draft.open_pass(step.results[0]);
        // A pointwise op reads its operands in the dims of its result, any other in those
        // of the first.
        let seen = match instructions::is_pointwise(target) {
            true => self.sizes_of(step.results[0]),
            false => self.draft.sizes(&step.operands[0].dims),
        };
        let row = self.row_read(step, &seen)?;
        if RUN_ALONG_ROWS.contains(&target) && row > self.normalized(step, &seen)? {
            return Err(Refusal::limit(
                "an op along a dim that has only a part of a row",
            ));
        }
        let second = second.filter(|own| {
            let made = From::Made(step.results[0]);
            let is_made = |tile: &Operand| tile.from == made;
            self.one_tile(step, row).is_some() && self.one_tile(own, row).is_some_and(is_made)
        });
        let mut operands = Few::default();
        let first = self.readings.reads.len();
        for (nth, operand) in step.operands.iter().enumerate() {
            let own = self.draft.sizes(&operand.dims);
            // Each image of a batch reads the same weights.
            let by_image: Vec<i64> = seen.iter().take(1).chain(&own).copied().collect();
            // The weights of these have something for each row, or each channel.
            let (sizes, row) = match target {
                _ if nth > 0 && is_norm_down(module, step.op) => (&own[..], 1),
                ops::GROUP_NORM | ops::CONV1D | ops::CONV2D if nth > 0 => {
                    (&by_image[..], own[1..].iter().product())
                }
                _ => (&seen[..], row),
            };
            operands.push(self.read(&mut open, step.op, operand, sizes, row)?)?;
        }
        self.check_reading(step, first)?;
        self.place_pad(step, &seen, row)?;
        let results = &module[step.op].results;
        let sizes = match results.len() {
            1 => self.sizes_of(results[0]),
            _ => seen.clone(),
        };
        let what = self.on_tile(step)?;
        self.draft
            .push(&mut open, what, operands, &sizes, Placed::None)?;
        let mut given = self.given_by(step, &open);
        if let Some(own) = second {
            self.push_second(&mut open, own, &mut given[0], row)?;
        }
        let row = self.row_given(step, &seen, row)?;
        let mut rows = HashMap::new();
        for own in &mut given {
            // A cast behind can see it in other dims.
            let row = row.unwrap_or_else(|| self.last_dims(&self.sizes_of(own.0)));
            self.cast(&mut open, own)?;
            rows.insert(own.0, row);
            open.last = own.1;
            self.see_split(&mut open, own.0)?;
            own.1 = open.last;
        }
        self.close(&mut open, &given, |_, value| rows[&value])
    }

    /// Refuses what an op cannot read as this reading says, that of its first operand: a softmax,
    /// a norm or a pad one value for a whole row; a window, which steps from row to row, an
    /// image whose rows do not follow on each other in its tile.
    fn check_reading(&self, step: &Step, reading: usize) -> Result<(), Refusal> {
        let module = self.kernel.module;
        let target = module[step.op].target;
        let Some(own) = self.readings.reads.get(reading) else {
            return Ok(());
        };
        if own.is_value() && (RUN_ALONG_ROWS.contains(&target) || target == ops::PAD) {
            return Err(Refusal::unbuilt(ONE_VALUE));
        }
        let casts_numbers = |&cast: &OpId| !instructions::reads_float(module, cast);
        match module.taps(step.op).map_err(invalid)? {
            Some(_) if own.is_apart() => Err(Refusal::unbuilt(APART)),
            Some(_) if step.operands[0].casts.iter().any(casts_numbers) => Err(Refusal::limit(
                "a conv of an image that is cast as it is read",
            )),
            _ => Ok(()),
        }
    }

    /// Has a pad read its rows, of so many elements, where they lie in its result. `seen`: the
    /// sizes of its operand.
    fn place_pad(&mut self, step: &Step, seen: &[i64], row: i64) -> Result<(), Refusal> {
        let module = self.kernel.module;
        let what = module.move_of(&module[step.op]).map_err(invalid)?;
        let Some(Move::Pad { before, .. }) = what else {
            return Ok(());
        };
        let all = self.sizes_of(step.results[0]);
        let given = self.last_dims(&all);
        let ahead = strides(&all).take_while(|&step| step >= given).count();
        if let Some(reading) = self.readings.reads.last_mut() {
            let sizes = [seen, &all, &before].map(|own| &own[..ahead]);
            reading.pad(sizes, row, self.hardware.partitions)?;
        }
        Ok(())
    }

    /// The results of the op that the pass ends with, those that something reads.
    fn given_by(&self, step: &Step, open: &Open) -> Vec<Given> {
        let results = &self.kernel.module[step.op].results;
        match open.last {
            plan::Operand::Made { op, .. } if results.len() > 1 => {
                let own = results.iter().enumerate();
                let own = own.filter(|(_, value)| self.kernel.reads.contains_key(value));
                let what = |nth| plan::Operand::Made {
                    op,
                    result: nth as u8,
                };
                own.map(|(nth, &value)| (value, what(nth))).collect()
            }
            last => vec![(step.results[0], last)],
        }
    }

    /// An op, without the padding that the load of its operand did.
    fn on_tile(&self, step: &Step) -> Result<TileOp, Refusal> {
        let module = self.kernel.module;
        let pads = |taps: Taps| taps.padding != [0; 2];
        let is_row = module[step.op].target == ops::CONV1D;
        if !is_row && !module.taps(step.op).map_err(invalid)?.is_some_and(pads) {
            return Ok(TileOp::Op(step.op));
        }
        let reach = self.draft.reach(&step.operands[0]);
        match is_row || reach.is_some_and(|reach| pads(reach.taps)) {
            true => Ok(TileOp::Unpadded(step.op)),
            false => Err(Refusal::unbuilt("an image that no load pads")),
        }
    }

    /// The op that can share an instruction with one that is about to run: it alone reads what
    /// that gives, as many elements as it gives itself, and all else that it reads is there.
    fn second_of(&self, step: &Step) -> Option<&'a Step> {
        let kernel = self.kernel;
        let [made] = step.results[..] else {
            return None;
        };
        let goes = |step: &Step| instructions::goes_in_pairs(kernel.module, step.op);
        if !goes(step) || kernel.reads.get(&made) != Some(&1) {
            return None;
        }
        let is_there = |operand: &Operand| match operand.from.made() {
            Some(value) if value == made => self.draft.is_in_place(operand),
            Some(value) => self.draft.tiles.contains_key(&value),
            None => true,
        };
        let mut steps = kernel.steps.iter().filter(|own| goes(own));
        let reads = |own: &&Step| own.operands.iter().any(|own| own.from == From::Made(made));
        let sizes = self.sizes_of(made);
        steps.find(|own| {
            let is_alike = reads(own) && self.sizes_of(own.results[0]) == sizes;
            is_alike && own.operands.iter().all(is_there)
        })
    }

    /// The tile that an op reads if it reads one, and beside it numbers or one value for each
    /// `row` of elements.
    fn one_tile<'s>(&self, step: &'s Step, row: i64) -> Option<&'s Operand> {
        let steps: Vec<i64> = strides(&self.sizes_of(step.results[0])).collect();
        let is_beside = |own: &&Operand| {
            let tile = own
                .from
                .made()
                .and_then(|value| self.draft.tiles.get(&value));
            let is_alone = tile.is_none_or(|buffer| self.rows[buffer] == 1);
            let own = self.draft.sizes(&own.dims);
            let mut dims = own.iter().rev().zip(steps.iter().rev());
            let is_value = row > 1 && dims.all(|(&size, &step)| step >= row || size == 1);
            is_alone && (is_value || own.iter().all(|&size| size == 1))
        };
        let mut tiles = step.operands.iter().filter(|own| !is_beside(own));
        tiles.next().filter(|_| tiles.next().is_none())
    }

    /// Has an op run in the pass whose result it reads, and give its own instead.
    fn push_second(
        &mut self,
        open: &mut Open,
        step: &'a Step,
        given: &mut Given,
        row: i64,
    ) -> Result<(), Refusal> {
        let (value, what) = *given;
        let sizes = self.sizes_of(step.results[0]);
        let mut operands = Few::default();
        for operand in &step.operands {
            let own = match operand.from == From::Made(value) {
                true => what,
                false => self.read(open, step.op, operand, &sizes, row)?,
            };
            operands.push(own)?;
        }
        self.draft
            .push(open, TileOp::Op(step.op), operands, &sizes, Placed::None)?;
        *given = (step.results[0], open.last);
        self.done.insert(step.op);
        Ok(())
    }

    /// Has the cast that alone reads what a pass gives run in it, and give its value instead. A
    /// shift writes integers only.
    fn cast(&mut self, open: &mut Open, given: &mut Given) -> Result<(), Refusal> {
        let kernel = self.kernel;
        let (value, what) = *given;
        let maker = kernel.module.maker(value);
        if maker.is_some_and(|op| kernel.module[op].target == ops::DIV_SCALAR_MODE) {
            return Ok(());
        }
        let is_cast = |step: &&Step| {
            kernel.module[step.op].target == ops::CAST
                && step.operands[0].from == From::Made(value)
                && kernel.reads.get(&value) == Some(&1)
                && self.draft.is_in_place(&step.operands[0])
        };
        if let Some(step) = kernel.steps.iter().find(is_cast) {
            open.last = what;
            self.draft.shape(open, &step.operands[0])?;
            let sizes = self.sizes_of(step.results[0]);
            self.draft
                .push_one(open, TileOp::Op(step.op), &sizes, Placed::None)?;
            *given = (step.results[0], open.last);
            self.done.insert(step.op);
        }
        Ok(())
    }

    /// Ends a pass that gives these values. `row_of` tells how many elements of each lie
    /// along a partition.
    fn close(
        &mut self,
        open: &mut Open,
        given: &[Given],
        row_of: impl Fn(&Self, ValueId) -> i64,
    ) -> Result<(), Refusal> {
        for &(value, _) in given {
            self.draft.check_steps(open, value)?;
        }
        let is_closed = match given {
            [one] => {
                let row = row_of(self, one.0);
                self.close_piece(open, *one, row)? || self.close_padded(open, *one, row)?
            }
            _ => false,
        };
        if !is_closed {
            self.draft.close(open, given, None)?;
            for &(value, _) in given {
                let (buffer, row) = (self.draft.tiles[&value], row_of(self, value));
                self.rows.insert(buffer, row);
                self.readings.writes.push((open.pass, buffer, row));
            }
        }
        // What a store does not permute, TensorE swaps ahead of it.
        for (tensor, _) in std::mem::take(&mut self.draft.permuted) {
            let result = &self.kernel.results[tensor];
            self.settle(result, false)?;
            let last = self.draft.plan.order.last().copied();
            if let (Some(buffer), Some(pass)) = (self.tile_of(result), last) {
                self.draft.store_as_it_lies(tensor, buffer, pass)?;
            }
        }
        Ok(())
    }

    /// Has a value that a pass has just made be seen in the dims that others take parts of.
    fn see_split(&mut self, open: &mut Open, value: ValueId) -> Result<(), Refusal> {
        if self.kernel.split.contains_key(&value) {
            let sizes = self.draft.sizes(self.kernel.tile_dims(value));
            self.draft.view(open, &sizes)?;
        }
        Ok(())
    }

    fn sizes_of(&self, value: ValueId) -> Vec<i64> {
        self.draft.sizes(&self.kernel.dims[&value])
    }

    /// Where an operand lies that a pass has made or swapped.
    fn tile_of(&self, operand: &Operand) -> Option<BufferId> {
        self.swapped_tile(operand).or_else(|| {
            let value = operand.from.made()?;
            self.draft.tiles.get(&value).copied()
        })
    }
}

/// How many elements lie along a partition.
impl Walk<'_> {
    /// Of an op's operands, which it sees in these sizes: for a pointwise op or a fold as many
    /// as in a tile that a pass has made, else the last dim, or the positions of a map. Of a
    /// loaded tile that is folded over the dim ahead of the last, both lie there; but the rows
    /// of one sum count the partitions, since TensorE adds them.
    fn row_read(&self, step: &Step, sizes: &[i64]) -> Result<i64, Refusal> {
        if [ops::LAYER_NORM, ops::RMS_NORM].contains(&self.kernel.module[step.op].target) {
            return self.normalized(step, sizes);
        }
        let elements: i64 = sizes.iter().product();
        let fold = self.kernel.module.fold_of(step.op).map_err(invalid)?;
        let is_pointwise = instructions::is_pointwise(self.kernel.module[step.op].target);
        let made = step.operands.iter().find_map(|operand| {
            let buffer = self.tile_of(operand)?;
            // A slice that is repeated can come to as many.
            let is_whole = self.draft.plan.buffers[buffer].elements() == elements
                && operand.access.repeats_nothing();
            self.rows.get(&buffer).copied().filter(|_| is_whole)
        });
        if let Some(row) = made.filter(|_| is_pointwise || fold.is_some()) {
            return Ok(row);
        }
        let folded = fold.into_iter().flat_map(|fold| fold.dims);
        let first = folded.filter(|&dim| sizes[dim] > 1).min();
        // TensorE adds up no integers, but numbers that are cast to floats.
        let is_sum = [ops::SUM, ops::MEAN].contains(&self.kernel.module[step.op].target)
            && instructions::gives_float(self.kernel.module, step.op);
        let is_one_sum = |dim: usize| is_sum && sizes[..dim].iter().all(|&size| size == 1);
        Ok(match first {
            Some(dim) if dim + 2 == sizes.len() && !is_one_sum(dim) => {
                sizes[dim..].iter().product()
            }
            None if elements > 1 && self.is_read(step, elements, elements) => elements,
            None if elements > 1 && self.is_read(step, elements, 1) => 1,
            _ => self.last_dims(sizes),
        })
    }

    /// How many elements an op along the rows takes at once: a norm all of the dims that it
    /// normalizes, any other the last one.
    fn normalized(&self, step: &Step, sizes: &[i64]) -> Result<i64, Refusal> {
        let op = &self.kernel.module[step.op];
        let dims = match op.target {
            ops::LAYER_NORM | ops::RMS_NORM => {
                let own: Vec<i64> = op.arg("normalized_shape").map_err(invalid)?;
                own.len()
            }
            _ => 1,
        };
        Ok(sizes[sizes.len().saturating_sub(dims)..].iter().product())
    }

    /// Of an op's results, if it reads `row` of values of these sizes. None if each has its
    /// last dims there.
    fn row_given(&self, step: &Step, sizes: &[i64], row: i64) -> Result<Option<i64>, Refusal> {
        let module = self.kernel.module;
        let Some(fold) = module.fold_of(step.op).map_err(invalid)? else {
            let target = module[step.op].target;
            let is_kept = instructions::is_pointwise(target)
                || [ops::LAYER_NORM, ops::RMS_NORM].contains(&target);
            return Ok((is_kept || is_norm_down(module, step.op)).then_some(row));
        };
        let (mut left, mut inside) = (row, 1);
        for (dim, &size) in sizes.iter().enumerate().rev() {
            if inside < row && size > 1 {
                match fold.dims.contains(&dim) {
                    true if inside * size > row => {
                        return Err(Refusal::limit("a fold across some rows of a tile"))
                    }
                    true => left /= size,
                    // Each step of the folded dims takes one run of the row.
                    false if left < row => {
                        return Err(Refusal::unbuilt("a fold inside of a dim of the same row"))
                    }
                    false => {}
                }
            }
            inside *= size;
        }
        Ok(Some(left))
    }

    fn last_dims(&self, sizes: &[i64]) -> i64 {
        let along = match self.has_maps && sizes.len() > 2 {
            true => sizes.len() - 2,
            false => 1,
        };
        sizes[sizes.len().max(along) - along..].iter().product()
    }

    /// Whether what a pointwise op gives, so many elements, is read with so many in a row in
    /// the end: with all of them, or with one.
    fn is_read(&self, step: &Step, elements: i64, row: i64) -> bool {
        let is_pointwise =
            |step: &Step| instructions::is_pointwise(self.kernel.module[step.op].target);
        let made = From::Made(step.results[0]);
        let mut readers = self.kernel.steps.iter();
        is_pointwise(step)
            && readers.any(|reader| {
                let mut read = reader.operands.iter();
                let Some(operand) = read.find(|operand| operand.from == made) else {
                    return false;
                };
                let given: i64 = self.sizes_of(reader.results[0]).iter().product();
                let seen = self.draft.sizes(&operand.dims);
                let is_all = seen.iter().product::<i64>() == elements;
                is_all && seen.last() == Some(&row)
                    || given == elements && self.is_read(reader, elements, row)
            })
    }
}

/// How many rows sizes come to with so many elements each.
fn count_rows(sizes: &[i64], row: i64) -> i64 {
    sizes.iter().product::<i64>() / row.max(1)
}
