//! How a pass reads its operands: where each element lies in the tile, and the swaps that
//! bring a tile onto other partitions (`planner/README.md`, sections 1 and 2).
use super::{count_rows, Walk};
use crate::backend::trainium::instructions;
use crate::backend::trainium::planner::layouts::{Reading, Run};
use crate::backend::trainium::planner::units::swapped;
use crate::codegen::axes::{Dims, Factor};
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::has_view;
use crate::codegen::plan::{
    self, BufferId, DmaCopy, Few, Held, Loops, Moves, Pad, Placed, Read, TileOp, Write,
};
use crate::codegen::planning::draft::Open;
use crate::codegen::planning::kernel::{invalid, From, Operand, Step};
use crate::codegen::planning::moves::{self, strides};
use crate::codegen::planning::refusal::Refusal;

/// TensorE would take some integers, such as -1, for a NaN of float32, which it does not keep.
const INTEGERS: &str = "a swap of integers";

impl Walk<'_> {
    /// Reads an operand of `reader` into a pass whose op sees it in these sizes, with `row`
    /// elements along a partition.
    pub(super) fn read(
        &mut self,
        open: &mut Open,
        reader: OpId,
        operand: &Operand,
        sizes: &[i64],
        row: i64,
    ) -> Result<plan::Operand, Refusal> {
        let swapped = self.swapped_tile(operand);
        let held = match (swapped, operand.from) {
            (Some(buffer), _) => self.draft.held(buffer),
            (_, From::Constant(input)) if !self.is_held(reader, self.kernel.inputs[input]) => {
                Held::Tile(self.load_element(input)?, None)
            }
            _ => self.draft.held_of(operand)?,
        };
        let mut is_row = false;
        if let Held::Tile(buffer, _) = held {
            let tile = self.tile_sizes(buffer);
            let named: i64 = self.draft.sizes(&operand.dims).iter().product();
            let there: i64 = tile.iter().product();
            let is_image = self.draft.reach(operand).is_some();
            let reading = match operand.from {
                _ if swapped.is_some() => Reading {
                    pass: open.pass,
                    buffer,
                    rows: count_rows(sizes, row),
                    runs: runs_of(self.held_as_read(operand), sizes, row)?,
                    start: 0,
                },
                // An image has what the windows of a tile reach.
                From::Load(_) if there > named || is_image => {
                    is_row = !is_image;
                    Reading::in_place(open.pass, buffer, &tile, self.last_dims(&tile))
                }
                _ => {
                    if let From::Load(load) = operand.from {
                        self.stage(load, buffer, row)?;
                    }
                    let (runs, start) = self.runs(operand, sizes, row)?;
                    Reading {
                        pass: open.pass,
                        buffer,
                        rows: count_rows(sizes, row),
                        runs,
                        start,
                    }
                }
            };
            self.readings.reads.push(reading);
        }
        match operand.from {
            // The row of a 1-D conv, with its padding.
            From::Load(_) if is_row => self.draft.hold(open, operand, held),
            // Its op alone does not say how often it reads one element.
            From::Constant(_) if operand.expand.is_some() => {
                let read = self.draft.hold(open, operand, held)?;
                self.draft.shaped(open, operand, read)
            }
            From::Constant(_) => {
                let read = self.draft.read(open, operand, held)?;
                let Held::Tile(buffer, _) = held else {
                    return Ok(read);
                };
                if self.tile_sizes(buffer).len() <= sizes.len() {
                    return Ok(read);
                }
                // A tile of one element has as many dims as the input, the op can have fewer.
                let before = std::mem::replace(&mut open.last, read);
                self.draft.view(open, &vec![1; sizes.len()])?;
                Ok(std::mem::replace(&mut open.last, before))
            }
            _ => self.draft.read(open, operand, held),
        }
    }

    /// Whether the instructions of `reader` hold a value: a table, or a constant of one element,
    /// for which only those of a pointwise op and the copy of a cat have a place.
    fn is_held(&self, reader: OpId, value: ValueId) -> bool {
        let module = self.kernel.module;
        let target = module[reader].target;
        let takes_numbers = instructions::is_pointwise(target) || target == ops::CAT;
        module.shape(value).iter().product::<i64>() > 1
            || takes_numbers && module.contents(value).is_some()
    }

    /// The tile of an input of one element, which is loaded once.
    fn load_element(&mut self, input: usize) -> Result<BufferId, Refusal> {
        if let Some(&buffer) = self.elements.get(&input) {
            return Ok(buffer);
        }
        let value = self.kernel.inputs[input];
        let shape = self.kernel.module.shape(value);
        let tile = Few::collect(shape.iter().map(|_| self.draft.tiled.dim(&[])))?;
        let (ready, spans) = (Loops::default(), Default::default());
        let buffer = self.draft.add_buffer(value, tile, ready, spans)?;
        self.draft.plan.buffers[buffer].load = Some(DmaCopy {
            tensor: input,
            strides: Few::collect(shape.iter().map(|_| 0))?,
            ..DmaCopy::default()
        });
        self.elements.insert(input, buffer);
        Ok(buffer)
    }

    pub(super) fn tile_sizes(&self, buffer: BufferId) -> Vec<i64> {
        let tile = self.draft.plan.buffers[buffer].tile.iter();
        tile.map(|dim| dim.size).collect()
    }

    /// Notes whether TensorE has to swap what a load brings: its runs in DRAM do not lie
    /// along the partitions then, but in the dim ahead.
    pub(super) fn stage(&mut self, load: usize, buffer: BufferId, row: i64) -> Result<(), Refusal> {
        let load = &self.kernel.loads[load];
        let here = load.access.here(self.draft.tiled);
        let tile = &mut self.draft.plan.buffers[buffer];
        let last = tile.tile.len() - 1;
        let sizes = &tile.tile;
        let runs = here.dims.iter().enumerate();
        let runs = runs.flat_map(|(dim, runs)| runs.iter().map(move |run| (dim, run)));
        let count = |run: &moves::Run| self.draft.tiled.size(&[run.factor]);
        let runs: Vec<_> = runs
            .filter(|(_, run)| run.stride > 0 || count(run) > 1)
            .collect();
        let moved = runs.iter().filter(|(_, run)| run.stride > 0);
        let Some(&(dim, first)) = moved.min_by_key(|(_, run)| run.stride) else {
            return Ok(());
        };
        // One element a partition has no run.
        if row == 1 || sizes[last].size == 1 || dim == last && first.stride == 1 {
            return Ok(());
        }
        if first.stride != 1 || dim + 1 != last {
            return Err(Refusal::limit("a load moves whole runs"));
        }
        if row > sizes[last].size {
            return Err(Refusal::limit(
                "a swap writes one row of its result on a partition",
            ));
        }
        // Rows that go on in DRAM are of one matrix, any others of several, and so are repeated
        // ones and those that a pad adds.
        let (mut inside, mut has_several) = (1, false);
        let mut rows = sizes[last - 1].size;
        for (dim, run) in runs.iter().rev().skip(1) {
            if run.stride == inside {
                inside *= count(run);
                continue;
            }
            has_several = true;
            if dim + 1 == last {
                // Such as the 96 of 4 heads of 96, which the op sees as 384.
                rows = rows.min(inside);
            }
        }
        let all: i64 = sizes.iter().take(last).map(|dim| dim.size).product();
        has_several |= sizes[..last - 1].iter().any(|dim| dim.size > 1) && inside != all;
        let is_even = |size: i64| size % self.hardware.partitions == 0;
        if has_several && !(is_even(sizes[last].size) && is_even(rows)) {
            return Err(Refusal::limit("a swap of matrices of no whole 128s"));
        }
        if instructions::is_integer(tile.stored_as.name()) {
            return Err(Refusal::limit(INTEGERS));
        }
        if let Some(load) = &mut tile.load {
            load.is_staged = true;
        }
        Ok(())
    }

    /// Where the elements of an operand, which its op sees in these sizes, lie in the tile
    /// that it is read from; and the first one of these.
    pub(super) fn runs(
        &self,
        operand: &Operand,
        sizes: &[i64],
        row: i64,
    ) -> Result<(Vec<Run>, i64), Refusal> {
        let (held, start) = match operand.from.made() {
            Some(value) => self.held_in(value, operand),
            None => (self.held_as_read(operand), 0),
        };
        Ok((runs_of(held, sizes, row)?, start))
    }

    /// The runs of each dim of an operand, with how far apart their elements lie in the tile
    /// of the value that it is moved from; and the first element.
    fn held_in(&self, value: ValueId, operand: &Operand) -> (Vec<Vec<(i64, i64)>>, i64) {
        let shape = self.kernel.tile_shape(value);
        let tile = self.draft.sizes(self.kernel.tile_dims(value));
        let step = |run: &moves::Run| {
            let mut dims = shape.iter().zip(strides(shape)).zip(strides(&tile));
            let own = dims.find(|((&size, unit), _)| (*unit..unit * size).contains(&run.stride));
            own.map_or(0, |((_, unit), step)| run.stride / unit * step)
        };
        let count = |run: &moves::Run| self.draft.tiled.size(&[run.factor]);
        let dims = operand.access.dims.iter();
        let held = dims.map(|dim| dim.iter().map(|run| (count(run), step(run))).collect());
        let taken = self.draft.taken(operand).into_iter().flatten();
        let start = taken.zip(strides(&tile));
        let start = start.map(|(taken, step)| taken.start * step).sum();
        (held.collect(), start)
    }

    /// The same for a loaded operand, whose tile has it as it is read, but for what is
    /// repeated.
    fn held_as_read(&self, operand: &Operand) -> Vec<Vec<(i64, i64)>> {
        let mut step = 1;
        let mut own = |run: &moves::Run| {
            let count = self.draft.tiled.size(&[run.factor]);
            if run.is_repeated() {
                return (count, 0);
            }
            step *= count;
            (count, step / count)
        };
        let dims = operand.access.dims.iter().rev();
        let mut held: Vec<Vec<_>> = dims
            .map(|dim| {
                let mut runs: Vec<_> = dim.iter().rev().map(&mut own).collect();
                runs.reverse();
                runs
            })
            .collect();
        held.reverse();
        held
    }

    pub(super) fn swapped_tile(&self, operand: &Operand) -> Option<BufferId> {
        let mut swapped = self.swapped.iter();
        let own =
            swapped.find(|((from, access), _)| (*from, access) == (operand.from, &operand.access));
        own.map(|&(_, buffer)| buffer)
    }

    /// Has a computed operand lie in a tile as its op reads it: swaps its last two dims in a
    /// pass, if they are the other way round. A matrix op has a column on the partitions even
    /// if it was computed as a row.
    pub(super) fn settle(&mut self, operand: &Operand, of_matrix_op: bool) -> Result<(), Refusal> {
        let Some(value) = operand.from.made() else {
            return Ok(());
        };
        let read = self.draft.sizes(&operand.dims);
        let elements: i64 = read.iter().product();
        let held = self.draft.tiles.get(&value);
        let row = held.map_or(1, |buffer| self.rows[buffer]);
        let is_row = of_matrix_op && read.last() == Some(&1) && elements > 1 && row == elements;
        let is_settled = self.draft.keeps_order(operand) && !is_row;
        if is_settled || self.swapped_tile(operand).is_some() {
            return Ok(());
        }
        let access = operand.access.here(self.draft.tiled);
        let (mut dims, mut order) = joined(access.permuted());
        if is_row {
            (dims, order) = (vec![dims.concat(), vec![]], swapped(2));
        }
        let rank = order.len();
        if rank < 2 || order != swapped(rank) {
            return Err(Refusal::limit("only a swap moves rows on chip"));
        }
        let sizes = self.draft.sizes(&dims);
        let mut from = sizes.clone();
        from.swap(rank - 2, rank - 1);
        let (rows, columns) = (from[rank - 2], from[rank - 1]);
        let is_even = |size: i64| size % self.hardware.partitions == 0;
        if rank > 2 && !(is_even(rows) && is_even(columns)) {
            return Err(Refusal::limit("a swap of matrices of no whole 128s"));
        }
        // A window takes some of the columns.
        if row != columns && (row < columns || self.draft.taken(operand).is_none()) {
            return Err(Refusal::limit(
                "a swap of other rows than those of the tile",
            ));
        }

        let mut open = self.draft.open_pass(value);
        let held = self.draft.held_of(operand)?;
        let Held::Tile(buffer, part) = held else {
            return Err(Refusal::invalid("a swap of a constant"));
        };
        let there: i64 = match &part {
            Some(part) => part.count.iter().product(),
            None => self.draft.plan.buffers[buffer].elements(),
        };
        if there != elements {
            return Err(Refusal::limit("a swap of what a tile has only a part of"));
        }
        if let Some(part) = &part {
            let own = strides(&self.tile_sizes(buffer)).collect::<Vec<_>>();
            let dims = part.count.iter().zip(part.step.iter()).zip(own);
            let dims: Vec<_> = dims
                .map(|((&count, step), own)| (count, step * own))
                .collect();
            if !has_view(&dims, &from) {
                return Err(Refusal::unbuilt("a swap of elements that lie apart"));
            }
        }
        if instructions::is_integer(self.draft.plan.buffers[buffer].stored_as.name()) {
            return Err(Refusal::limit(INTEGERS));
        }
        let reading = match &part {
            Some(part) => {
                Reading::of_part(open.pass, buffer, &self.tile_sizes(buffer), part, columns)
            }
            None => Reading::in_place(open.pass, buffer, &from, columns),
        };
        self.readings.reads.push(reading);
        let own = self.draft.plan.buffers[buffer].tile;
        let loops = |all: Loops, dim: &plan::Dim| all.with(dim.loops);
        open.follows = own.iter().fold(open.follows, loops);
        open.ready = self.draft.ready[buffer];
        open.narrow(&self.draft.spans[buffer])?;
        open.narrow(&self.draft.spans_read(operand)?)?;
        self.draft.load_parts(open.pass, buffer);
        let value_read = Some(value);
        self.draft.plan.passes[open.pass].reads.push(Read {
            value: value_read,
            held,
            padded: None,
        });
        open.last = plan::Operand::Read(0);
        self.draft.view(&mut open, &from)?;
        let permute = TileOp::Permute(Few::collect(order)?);
        self.draft
            .push_one(&mut open, permute, &sizes, Placed::Transpose)?;
        self.draft.view(&mut open, &read)?;
        let dims = &operand.dims;
        let tile: Few<plan::Dim, _> =
            Few::collect(dims.iter().map(|dim| self.draft.tiled.dim(dim)))?;
        // A tile that is read again and again is swapped for each block of the result.
        open.follows = tile.iter().fold(open.follows, loops);
        let into = self.draft.add_buffer(value, tile, open.ready, open.spans)?;
        let (what, part) = (open.last, None);
        let writes = &mut self.draft.plan.passes[open.pass].writes;
        writes.push(Write::new(what, into, part));
        self.rows.insert(into, rows);
        self.readings.writes.push((open.pass, into, rows));
        let key = (operand.from, operand.access.clone());
        self.swapped.push((key, into));
        self.draft.end(&open)
    }

    /// Has the load of a 1-D conv bring what its windows reach outside of the image too.
    pub(super) fn pad_row(&mut self, step: &Step) -> Result<(), Refusal> {
        let op = &self.kernel.module[step.op];
        let padding: Vec<i64> = op.arg("padding").map_err(invalid)?;
        let padding = padding.first().copied().unwrap_or(0);
        if padding == 0 {
            return Ok(());
        }
        let From::Load(load) = step.operands[0].from else {
            return Err(Refusal::unbuilt("a computed row that a conv pads"));
        };
        let buffer = self.draft.load(load)?;
        let own = &mut self.draft.plan.buffers[buffer];
        let last = own.tile.len() - 1;
        let load = own.load.as_mut();
        let Some(load) = load.filter(|load| load.moves == Moves::default()) else {
            return Err(Refusal::unbuilt("a row that a load moves and a conv pads"));
        };
        let mut before = Few::collect(own.tile.iter().map(|_| 0))?;
        before[last] = padding;
        let shape = self.kernel.module.shape(step.operands[0].value);
        load.moves.pad = Some(Pad {
            before,
            bounds: Few::collect(shape.iter().copied())?,
            fill: 0.,
        });
        own.tile[last].size += 2 * padding;
        Ok(())
    }
}

/// The dims of a permute and which each is of the source, with those joined that stay
/// neighbours.
fn joined((dims, order): (Dims, Vec<usize>)) -> (Dims, Vec<usize>) {
    let mut kept: Vec<(Vec<Factor>, usize)> = vec![];
    let mut last = None;
    for (dim, from) in dims.into_iter().zip(order) {
        match kept.last_mut().filter(|_| from.checked_sub(1) == last) {
            Some((own, _)) => own.extend(dim),
            None => kept.push((dim, from)),
        }
        last = Some(from);
    }
    let mut starts: Vec<usize> = kept.iter().map(|&(_, from)| from).collect();
    starts.sort_unstable();
    let place = |from| starts.partition_point(|&start| start < from);
    kept.into_iter()
        .map(|(dim, from)| (dim, place(from)))
        .unzip()
}

/// The runs of an operand that its op sees in these sizes, from those of each dim that `held`
/// has: how many elements, and how far apart they lie in its tile.
fn runs_of(held: Vec<Vec<(i64, i64)>>, sizes: &[i64], row: i64) -> Result<Vec<Run>, Refusal> {
    let mut runs = vec![];
    let mut dims = held.into_iter().rev();
    // A dim that it lacks is repeated.
    for (&size, unit) in sizes.iter().zip(strides(sizes)).rev() {
        let own = dims.next().unwrap_or_default();
        let long = || own.iter().filter(|run| run.0 > 1);
        if long().count() > 1 && long().any(|run| run.1 == 0) {
            return Err(Refusal::limit(
                "a view that joins a repeat with another dim",
            ));
        }
        let mut elements = 1;
        for &(count, step) in own.iter().rev() {
            runs.extend(Run::by_rows(count, unit * elements, step, row));
            elements *= count;
        }
        if elements == 1 {
            runs.extend(Run::by_rows(size, unit, 0, row));
        } else if elements != size {
            return Err(Refusal::unbuilt("an operand of other sizes than its op"));
        }
    }
    runs.retain(|run| run.count > 1);
    Ok(runs)
}
