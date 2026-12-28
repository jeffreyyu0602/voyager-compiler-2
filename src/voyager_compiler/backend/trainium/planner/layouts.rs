//! How each tile lies on the partitions, and whether every pass finds its operands on the
//! partitions that it computes on (`planner/README.md`, section 1).
use crate::backend::trainium::cost::copies;
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions;
use crate::codegen::axes::Tiled;
use crate::codegen::ir::ops;
use crate::codegen::plan::{BufferId, Layout, Pass, PassId, Placed, Plan, Window};
use crate::codegen::planning::kernel::Kernel;
use crate::codegen::planning::moves::strides;
use crate::codegen::planning::refusal::Refusal;

/// How the passes of a plan use its buffers.
#[derive(Default)]
pub struct Readings {
    pub reads: Vec<Reading>,
    /// The pass, the buffer it writes, and how many elements lie along a partition there.
    pub writes: Vec<(PassId, BufferId, i64)>,
}

impl Readings {
    /// Follows the buffers to where they went, without those that are gone.
    pub fn renumber(&mut self, went: &[Option<BufferId>]) {
        let follow = |buffer: &mut BufferId| match went[*buffer] {
            Some(place) => {
                *buffer = place;
                true
            }
            None => false,
        };
        self.reads.retain_mut(|read| follow(&mut read.buffer));
        self.writes.retain_mut(|write| follow(&mut write.1));
    }

    /// Whether a pass reads a tile of so many elements, with `row` of them along a partition,
    /// only as it lies.
    pub fn is_in_place(&self, pass: PassId, buffer: BufferId, all: i64, row: i64) -> bool {
        let is_it = |read: &&Reading| read.pass == pass && read.buffer == buffer;
        self.reads
            .iter()
            .filter(is_it)
            .all(|read| read.is_whole(all, row))
    }
}

/// How a pass reads a tile.
pub struct Reading {
    pub pass: PassId,
    pub buffer: BufferId,
    /// The rows that the pass works on.
    pub rows: i64,
    pub runs: Vec<Run>,
    /// The first element of the tile that it reads.
    pub start: i64,
}

impl Reading {
    /// Reads a tile as it lies, with these sizes and so many elements a row.
    pub fn in_place(pass: PassId, buffer: BufferId, sizes: &[i64], row: i64) -> Self {
        let runs = sizes.iter().zip(strides(sizes));
        let runs = runs.filter(|(&count, _)| count > 1);
        Self {
            pass,
            buffer,
            rows: sizes.iter().product::<i64>() / row.max(1),
            runs: runs
                .flat_map(|(&count, step)| Run::by_rows(count, step, step, row))
                .collect(),
            start: 0,
        }
    }

    /// Reads a tile for an op of these sizes, which repeats its dims of one element.
    pub fn spread(
        pass: PassId,
        buffer: BufferId,
        tile: &[i64],
        sizes: &[i64],
        row: i64,
    ) -> Result<Self, Refusal> {
        let own = tile.iter().copied().zip(strides(tile)).rev();
        let mut own = own.chain(std::iter::repeat((1, 0)));
        let mut runs = vec![];
        for (&count, unit) in sizes.iter().zip(strides(sizes)).rev() {
            match own.next() {
                _ if count == 1 => {}
                Some((1, _)) => runs.extend(Run::by_rows(count, unit, 0, row)),
                Some((size, step)) if size == count => {
                    runs.extend(Run::by_rows(count, unit, step, row));
                }
                _ => {
                    return Err(Refusal::unbuilt(
                        "a swapped tile that is seen in other dims",
                    ))
                }
            }
        }
        runs.reverse();
        Ok(Self {
            pass,
            buffer,
            rows: sizes.iter().product::<i64>() / row.max(1),
            runs,
            start: 0,
        })
    }

    /// Reads or writes a part of a tile of these sizes, with so many of its elements a row.
    pub fn of_part(pass: PassId, buffer: BufferId, sizes: &[i64], part: &Window, row: i64) -> Self {
        let units = part.count.iter().zip(strides(&part.count));
        let there = part.step.iter().zip(strides(sizes));
        let runs = units.zip(there).filter(|((&count, _), _)| count > 1);
        let starts = part.start.iter().zip(strides(sizes));
        Self {
            pass,
            buffer,
            rows: part.count.iter().product::<i64>() / row.max(1),
            runs: runs
                .flat_map(|((&count, unit), (step, stride))| {
                    Run::by_rows(count, unit, step * stride, row)
                })
                .collect(),
            start: starts.map(|(start, stride)| start.at * stride).sum(),
        }
    }
}

impl Reading {
    /// Whether the elements of a row do not follow on each other, or a row is read again.
    pub fn is_apart(&self) -> bool {
        self.runs.iter().any(|run| run.is_split() || run.step == 0)
    }

    /// Whether it reads one value for all elements of a row.
    pub fn is_value(&self) -> bool {
        let mut along = self.runs.iter().filter(|run| run.row == 0).peekable();
        along.peek().is_some() && along.all(Run::repeats_columns)
    }

    /// Moves the rows, each of so many elements, to where a pad has them in its result: of the
    /// dims ahead of a row, the sizes `inside` and `all`, and what stands `before`. An error if
    /// one comes to another partition, on which its copy could not start.
    pub fn pad(
        &mut self,
        [inside, all, before]: [&[i64]; 3],
        row: i64,
        partitions: i64,
    ) -> Result<(), Refusal> {
        let own: Vec<i64> = strides(inside).collect();
        let padded: Vec<i64> = strides(all).collect();
        // How far apart the rows lie in the tile.
        let mut along = self.runs.iter().filter(|run| run.row > 0);
        let apart = along.next().map_or(row, |run| run.step / run.row);
        let mut stays = true;
        for run in self.runs.iter_mut().filter(|run| run.row > 0) {
            let dim = own.iter().position(|&step| run.row >= step);
            let dim = dim.expect("the last dim ahead of a row goes on by one row");
            let place = run.row / own[dim] * padded[dim];
            stays &= (place - run.row) % partitions == 0;
            run.row = place;
        }
        let rows = before.iter().zip(&padded).map(|(start, step)| start * step);
        let rows: i64 = rows.sum();
        self.start -= rows * apart;
        self.rows = all.iter().product();
        match stays && rows % partitions == 0 {
            true => Ok(()),
            false => Err(Refusal::limit("a pad that brings rows to other partitions")),
        }
    }
}

/// Elements that follow evenly on each other, for the pass and in the tile.
pub struct Run {
    pub count: i64,
    /// From one to the next: the rows of the pass, or, along a row, the columns.
    row: i64,
    column: i64,
    /// The elements of the tile; 0 for one that is read again.
    step: i64,
}

impl Run {
    /// `unit`: from one to the next for the pass, which has so many elements in a `row`.
    pub fn new(count: i64, unit: i64, step: i64, row: i64) -> Self {
        let is_row = unit >= row;
        Self {
            count,
            row: if is_row { unit / row.max(1) } else { 0 },
            column: if is_row { 0 } else { unit },
            step,
        }
    }

    /// The same, as `new` takes it, of elements that can go on past the end of a row: then
    /// those of a row are a run, and the rows another.
    pub fn by_rows(count: i64, unit: i64, step: i64, row: i64) -> Vec<Self> {
        let along = row / unit.max(1);
        let is_past = unit < row && count > along && row % unit == 0 && count % along == 0;
        match is_past {
            true => vec![
                Self::new(count / along, row, step * along, row),
                Self::new(along, unit, step, row),
            ],
            false => vec![Self::new(count, unit, step, row)],
        }
    }

    /// Whether its elements of a row lie elsewhere in the tile than for the pass.
    pub fn is_split(&self) -> bool {
        self.row == 0 && self.step != self.column
    }

    /// Whether it is one element of a row again and again.
    pub fn repeats_columns(&self) -> bool {
        self.row == 0 && self.step == 0
    }
}

/// Gives each buffer its layout: a part for each partition if `cuts` and that is possible, else
/// rows. An error if an operand is not where it is read.
pub fn settle(
    kernel: &Kernel<'_>,
    plan: &mut Plan,
    readings: &Readings,
    cuts: bool,
    hardware: &Hardware,
) -> Result<(), Refusal> {
    let partitions = hardware.partitions;
    let rows = rows_of(plan, readings);
    if cuts {
        if let Some(parts) = parts_of(plan, readings, &rows, partitions) {
            for buffer in plan.buffers.iter_mut() {
                buffer.layout = Some(match buffer.elements() {
                    1 => Layout::Rows {
                        along: 0,
                        copies: parts,
                    },
                    _ => Layout::Cut { parts },
                });
            }
            return Ok(());
        }
    }
    let mut copies = vec![1; plan.buffers.len()];
    for &pass in plan.order.iter().rev() {
        // How often it computes its rows, because others read them so.
        let writes = plan.passes[pass].writes.iter();
        let again = writes.map(|write| copies[write.into]).max().unwrap_or(1);
        if again > 1 && swaps(&plan.passes[pass]) {
            return Err(Refusal::limit(SWAPPED_ONCE));
        }
        if again > 1 && norms_groups(kernel, &plan.passes[pass]) {
            return Err(Refusal::unbuilt(
                "a group norm that is read on more partitions",
            ));
        }
        for reading in readings.reads.iter().filter(|reading| reading.pass == pass) {
            let (buffer, row) = (reading.buffer, rows[reading.buffer]);
            let held = plan.buffers[buffer].elements() / row;
            let own = reading.copies(row, held, again, partitions)?;
            copies[buffer] = copies[buffer].max(own);
        }
    }
    for ((buffer, row), copies) in plan.buffers.iter_mut().zip(rows).zip(copies) {
        if copies > 1 && buffer.load.is_some_and(|load| load.is_staged) {
            return Err(Refusal::limit(SWAPPED_ONCE));
        }
        if !matches!(buffer.layout, Some(Layout::Sums { .. })) {
            let sizes: Vec<i64> = buffer.tile.iter().map(|dim| dim.size).collect();
            let ends = (0..=sizes.len()).map(|along| sizes[sizes.len() - along..].iter().product());
            let along = ends
                .enumerate()
                .find(|(_, size): &(usize, i64)| *size == row);
            let (along, _) = along.ok_or_else(|| Refusal::unbuilt("a tile that cuts a dim"))?;
            buffer.layout = Some(Layout::Rows { along, copies });
        }
    }
    let is_copied = |buffer: BufferId| {
        let mut copies = copies::of_buffer(plan, buffer);
        copies.all(|copy| {
            let own = &plan.buffers[buffer];
            copies::is_copied(own, own.layout, copy, partitions)
        })
    };
    match (0..plan.buffers.len()).all(is_copied) {
        true => Ok(()),
        false => Err(Refusal::limit(
            "rows that no copy brings onto their partitions",
        )),
    }
}

/// TensorE writes each row on one partition.
const SWAPPED_ONCE: &str = "a swapped tile that is read on more partitions";

fn swaps(pass: &Pass) -> bool {
    pass.ops.iter().any(|op| op.placed == Placed::Transpose)
}

/// The matrix that adds up the groups has a column for each channel, not for its copies.
fn norms_groups(kernel: &Kernel<'_>, pass: &Pass) -> bool {
    let mut ops = pass.ops.iter().filter_map(|op| op.what.op());
    ops.any(|op| kernel.module[op].target == ops::GROUP_NORM)
}

/// Whether tiles can be cut into a part for each partition: if every op is pointwise, a cat, or
/// an RMS norm of a tile of one row.
pub fn can_be_cut(kernel: &Kernel<'_>, tiled: &Tiled<'_>) -> bool {
    kernel.steps.iter().all(|step| {
        let target = kernel.module[step.op].target;
        let dims = kernel.dims[&step.results[0]].iter().rev().skip(1);
        let mut rows = dims.map(|dim| tiled.size(dim));
        let is_one_row = rows.all(|size| size == 1);
        instructions::is_pointwise(target)
            || target == ops::CAT
            || target == ops::RMS_NORM && is_one_row
    })
}

/// By buffer, how many elements lie along a partition: as a pass writes them, or for a
/// loaded tile as many of its last dims as a pass reads along a row.
fn rows_of(plan: &Plan, readings: &Readings) -> Vec<i64> {
    let mut rows = vec![1; plan.buffers.len()];
    for reading in &readings.reads {
        let along = reading.runs.iter().filter(|run| run.row == 0);
        let needed = along.map(|run| run.count * run.step).max().unwrap_or(1);
        let mut row = 1;
        for dim in plan.buffers[reading.buffer].tile.iter().rev() {
            if row >= needed {
                break;
            }
            row *= dim.size;
        }
        rows[reading.buffer] = rows[reading.buffer].max(row);
    }
    for &(_, buffer, row) in &readings.writes {
        rows[buffer] = row;
    }
    rows
}

impl Reading {
    /// How often a tile, of `held` rows with so many elements each, has to lie along the
    /// partitions so that a pass, which computes its rows `again` and again, finds each
    /// element on the partition that it reads it on.
    pub fn copies(&self, row: i64, held: i64, again: i64, partitions: i64) -> Result<i64, Refusal> {
        // From one row of the pass to the next, how much farther the tile's is.
        let mut apart = vec![self.start / row];
        if again > 1 {
            apart.push(self.rows);
        }
        for run in &self.runs {
            let is_along = run.row == 0 && run.step * run.count <= row;
            if is_along {
                continue;
            }
            if run.step % row != 0 {
                return Err(Refusal::limit("a view that cuts the rows of a tile"));
            }
            apart.push(run.step / row - run.row);
        }
        let fits = |every: i64| apart.iter().all(|apart| apart % every == 0);
        if fits(partitions) {
            return Ok(1);
        }
        match partitions % held == 0 && fits(held) {
            true => Ok((partitions.min(self.rows * again) / held).max(1)),
            false => Err(Refusal::limit("an operand on other partitions")),
        }
    }

    /// How many elements of the tile it reads, or, of these, the rows.
    fn count(&self, rows_alone: bool) -> i64 {
        let runs = self.runs.iter();
        let runs = runs.filter(|run| !rows_alone || run.row > 0);
        runs.map(|run| run.count).product()
    }

    /// Whether the pass reads each row of a tile as a row of its own.
    fn keeps_rows(&self, row: i64) -> bool {
        let mut runs = self.runs.iter();
        self.start < row
            && runs.all(|run| match run.row {
                0 => run.step > 0,
                rows => run.step == rows * row,
            })
    }

    /// Whether it reads all elements of the tile as they lie.
    fn is_whole(&self, all: i64, row: i64) -> bool {
        let mut runs = self.runs.iter();
        let is_in_place = runs.all(|run| run.row > 0 || run.step == run.column);
        self.keeps_rows(row) && is_in_place && self.count(false) == all
    }
}

/// Whether each partition, which has so many elements of a tile, holds the same share of every
/// piece that a copy of its own moves: all of the dims that a piece is only a part of.
fn holds_pieces(plan: &Plan, buffer: BufferId, held: i64) -> bool {
    let sizes: Vec<i64> = plan.buffers[buffer]
        .tile
        .iter()
        .map(|dim| dim.size)
        .collect();
    let mut pieces = plan
        .passes
        .iter()
        .flat_map(|pass| pass.loads.iter().chain(&pass.stores));
    pieces.all(|piece| {
        let mut dims = piece.part.count.iter().zip(&sizes).zip(strides(&sizes));
        piece.buffer != buffer
            || dims.all(|((count, size), inner)| count == size || held % (size * inner) == 0)
    })
}

/// Into how many parts every tile can be cut, a part on each partition. In DRAM a part has
/// to be whole steps of each dim. None if they lie in rows, as what TensorE swaps does and what
/// a load pads.
fn parts_of(plan: &Plan, readings: &Readings, rows: &[i64], partitions: i64) -> Option<i64> {
    let needs_rows = |id: BufferId| {
        let mut copies = copies::of_buffer(plan, id);
        copies.any(|copy| copy.is_staged || copy.moves.pad.is_some())
    };
    if (0..plan.buffers.len()).any(needs_rows)
        || plan.order.iter().any(|&id| swaps(&plan.passes[id]))
    {
        return None;
    }
    let is_one = |buffer: BufferId| plan.buffers[buffer].elements() == 1;
    let mut read = readings.reads.iter().filter(|read| !is_one(read.buffer));
    let mut own = read.clone();
    let elements = |buffer: BufferId| plan.buffers[buffer].elements();
    let has_rows = |reading: &Reading| {
        let row = rows[reading.buffer];
        reading.keeps_rows(row) && reading.count(true) == elements(reading.buffer) / row
    };
    if !own.all(has_rows) {
        return None;
    }
    let long = || (0..plan.buffers.len()).filter(|&buffer| !is_one(buffer));
    let largest = long().map(elements).max()?;
    let is_whole = long().all(|buffer| elements(buffer) == largest)
        && read.all(|reading| reading.is_whole(largest, rows[reading.buffer]));
    let fits = |parts: &i64| {
        long().all(|buffer| {
            let own = elements(buffer);
            let layout = Some(Layout::Cut { parts: *parts });
            let mut copies = copies::of_buffer(plan, buffer);
            own % parts == 0
                && holds_pieces(plan, buffer, own / parts)
                && (is_whole || own / parts % rows[buffer] == 0)
                && copies
                    .all(|copy| copies::is_copied(&plan.buffers[buffer], layout, copy, partitions))
        })
    };
    (2..=partitions).rev().find(fits)
}
