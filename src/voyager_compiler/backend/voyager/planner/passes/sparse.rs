//! The sparse matrix of the outliers: packed by a quantize, in blocks of some rows and
//! a slice of the reduction, and gathered for a matrix op (`outliers.md`).
use super::{Open, Walk};
use crate::backend::voyager::planner::units::Trip;
use crate::backend::voyager::planner::Outliers;
use crate::codegen::ir::module::ValueId;
use crate::codegen::plan::{
    self, Buffer, BufferId, Condition, Dim, DmaCopy, Dtype, Few, Held, Loops, Moves, Placed, Read,
    Sparse, Start, Steps, Table, Test, TileOp, Window, Write,
};
use crate::codegen::planning::draft::{whole, Spans};
use crate::codegen::planning::kernel::{invalid, From, Operand, Step};
use crate::codegen::planning::moves::strides;
use crate::codegen::planning::refusal::Refusal;

const POINTER: &str = "int32";
const POINTER_BITS: u8 = 32;

/// How a tile is made of blocks.
struct Blocks {
    rows: i64,
    columns: i64,
    entries: i64,
    fill: f64,
    rate: f64,
}

impl Walk<'_> {
    /// The blocks of a tile of a matrix, both given as rows and elements of the
    /// reduction; its arrays have room for so many `entries`. A quantize packs a tile as
    /// one block, a matrix op reads several. The rows of a matrix op are whole blocks.
    fn blocks(
        &self,
        tile: [i64; 2],
        shape: [i64; 2],
        entries: i64,
        packs: bool,
    ) -> Result<Blocks, Refusal> {
        let known = self.kernel.outliers;
        let Outliers { rate, block } =
            known.ok_or_else(|| Refusal::invalid("nothing is known of the outliers"))?;
        let (known, reduction) = block.unwrap_or((tile[0], tile[1]));
        let (rows, all) = if packs {
            (tile[0], known)
        } else {
            (known, tile[0])
        };
        if all % rows != 0 || reduction != tile[1] {
            return Err(Refusal::limit(
                "a tile that does not fit the blocks of the other kernel",
            ));
        }
        let elements = rows * reduction;
        let entries = entries * elements / (shape[0] * shape[1]);
        Ok(Blocks {
            rows,
            columns: reduction,
            entries,
            fill: rate * elements as f64 / entries as f64,
            rate,
        })
    }

    /// One element of each dim ahead of the rows.
    fn batch(&self, rows: usize) -> Vec<Dim> {
        let dims = (0..rows).map(|dim| Dim {
            loops: self.plan.loops_of(dim),
            ..Dim::default()
        });
        dims.collect()
    }

    /// A buffer that nothing in the kernel names.
    fn table(&mut self, stored_as: Dtype, tile: &[Dim]) -> Result<BufferId, Refusal> {
        let (id, buffer) = self.plan.buffers.add();
        *buffer = Buffer {
            stored_as,
            tile: Few::collect(tile.iter().copied())?,
            ..Buffer::default()
        };
        self.ready.push(Loops::default());
        self.spans.push(Spans::default());
        Ok(id)
    }

    /// Reads an array of the outliers from what is gathered of it on chip.
    pub(super) fn read_outliers(
        &mut self,
        open: &mut Open,
        operand: &Operand,
        name: &str,
    ) -> Result<plan::Operand, Refusal> {
        if self.plan.sparse.is_none() {
            self.gather()?;
        }
        let Some(sparse) = self.plan.sparse else {
            return Err(Refusal::invalid("outliers without blocks"));
        };
        let buffer = match name {
            "A_data" => sparse.data,
            "A_indices" => sparse.indices,
            _ => sparse.pointers,
        };
        let pass = &mut self.plan.passes[open.pass];
        if !pass.scratch.contains(&(Table::Blocks, sparse.table)) {
            pass.scratch.push((Table::Blocks, sparse.table));
        }
        pass.reads.push(Read {
            value: (buffer != sparse.pointers).then_some(operand.value),
            held: Held::Tile(buffer, None),
            padded: None,
        });
        let tile = self.plan.buffers[buffer].tile;
        let loops = |all: Loops, dim: &Dim| all.with(dim.loops);
        open.follows = tile.iter().fold(open.follows, loops);
        let read = plan::Operand::Read(self.plan.passes[open.pass].reads.len() as u8 - 1);
        if buffer != sparse.pointers {
            return Ok(read);
        }
        // The slice has a dim of its own there.
        let before = std::mem::replace(&mut open.last, read);
        let sizes = tile.iter().map(|dim| dim.size);
        let mut sizes: Vec<i64> = sizes.collect();
        sizes.remove(sizes.len() - 2);
        self.view(open, &sizes)?;
        Ok(std::mem::replace(&mut open.last, before))
    }

    /// Has the blocks of a matrix op's tile gathered on chip.
    fn gather(&mut self) -> Result<(), Refusal> {
        let step = self.matrix_op_step()?;
        let mut arrays = step
            .operands
            .iter()
            .filter_map(|operand| match operand.from {
                From::Outliers(input) => Some((input, operand.value)),
                _ => None,
            });
        let (Some(data), Some(indices), Some(pointers)) =
            (arrays.next(), arrays.next(), arrays.next())
        else {
            return Err(Refusal::invalid("a sparse operand that misses an array"));
        };
        let module = self.kernel.module;
        let input = module.shape(step.operands[0].value);
        let last = self.plan.tile.len() - 1;
        let rows = last - 2;
        let shape = [input[rows], input[input.len() - 1]];
        let tile = [self.plan.tile[rows], self.plan.tile[last]];
        let entries = module.shape(data.1).last().copied().unwrap_or(0);
        let blocks = self.blocks(tile, shape, entries, false)?;
        let count = tile[0] / blocks.rows;
        let row_loops = self.plan.loops_of(rows);
        let reduction = self.plan.loops_of(last);
        let batch = self.batch(rows);
        // Every step that moves the rows or the slice gathers anew.
        let array = [&batch[..], &[Dim::whole(blocks.entries * count)]].concat();
        let stored = |value: ValueId| self.kernel.stored(value);
        let (data_type, index_type) = (stored(data.1)?, stored(indices.1)?);
        let data = self.table(data_type, &array)?;
        let indices = self.table(index_type, &array)?;
        let slice = Dim {
            loops: reduction,
            ..Dim::default()
        };
        let ends = Dim {
            loops: row_loops,
            ..Dim::whole(tile[0] + 1)
        };
        let pointer_type = stored(pointers.1)?;
        let own = [&batch[..], &[slice, ends]].concat();
        let pitch = own.iter().map(|dim| dim.size).collect::<Vec<_>>();
        let pitch = pitch[..pitch.len() - 1].iter().copied().chain([tile[0]]);
        let moves = Moves {
            pitch: Some(Few::collect(pitch)?),
            ..Moves::default()
        };
        let shape = [vec![1; rows], vec![shape[1] / tile[1], shape[0] + 1]].concat();
        let copy = DmaCopy {
            tensor: pointers.0,
            strides: Few::collect(strides(&shape))?,
            moves,
            ..DmaCopy::default()
        };
        let pointers = self.table(pointer_type, &own)?;
        self.plan.buffers[pointers].load = Some(copy);
        let table =
            self.places_of_blocks(&batch, shape[rows], (shape[rows + 1] - 1) / blocks.rows)?;
        // The rows stay while only loops inside of theirs step.
        let batch = (0..rows).map(|dim| self.plan.loops_of(dim));
        let batch = batch.fold(Loops::default(), Loops::with);
        let moved = batch.with(row_loops).with(reduction);
        let inside = moved.iter().last().map_or(0, |place| place + 1);
        let stays = (inside..self.plan.loops.len()).map(Loops::one);
        let stays = stays.fold(Loops::default(), Loops::with);
        let mut on = Steps::default();
        if !stays.is_empty() {
            let test = Test::Is(0);
            on.push(Condition { loops: stays, test })?;
        }
        self.plan.sparse = Some(Sparse {
            rows_per_block: blocks.rows,
            columns_per_block: blocks.columns,
            entries_per_block: blocks.entries,
            blocks_per_tile: count,
            fill: blocks.fill,
            outlier_rate: blocks.rate,
            data,
            indices,
            pointers,
            table,
            counts: None,
            on,
        });
        Ok(())
    }

    fn matrix_op_step(&self) -> Result<&'_ Step, Refusal> {
        let op = self.kernel.matrix_op.as_ref().map(|matrix_op| matrix_op.op);
        let mut steps = self.kernel.steps.iter();
        let step = steps.find(|step| Some(step.op) == op);
        step.ok_or_else(|| Refusal::invalid("outliers without a matrix op"))
    }

    /// The table that says where each block of each slice starts.
    fn places_of_blocks(
        &mut self,
        batch: &[Dim],
        slices: i64,
        row_blocks: i64,
    ) -> Result<BufferId, Refusal> {
        let batch = vec![Dim::default(); batch.len()];
        self.table(
            pointer(),
            &[&batch[..], &[Dim::whole(slices), Dim::whole(row_blocks)]].concat(),
        )
    }

    /// Quantizes a tile and packs its outliers, right behind those of the block before.
    /// The CPU keeps how many entries each slice has.
    pub(super) fn pack(&mut self, step: &Step) -> Result<(), Refusal> {
        let op = &self.kernel.module[step.op];
        let [data, indices, pointers, scale, codes] = step.results[..] else {
            return Err(Refusal::invalid("an outlier quantize without five results"));
        };
        let shape = self.kernel.module.shape(codes);
        let last = shape.len() - 1;
        let rows = last - 1;
        let sizes = self.sizes(&self.kernel.dims[&codes]);
        let entries = self.kernel.module.shape(data).last().copied().unwrap_or(0);
        let tile = [sizes[rows], sizes[last]];
        let blocks = self.blocks(tile, [shape[rows], shape[last]], entries, true)?;
        for operand in &step.operands {
            if !matches!(operand.from, From::Constant(_)) {
                self.settle(operand)?;
            }
        }
        let batch = self.batch(rows);
        let slices = shape[last] / sizes[last];
        let counts = [&batch[..], &[Dim::whole(slices)]].concat();
        let counts = self.table(pointer(), &counts)?;
        let steps = |dim: usize| Dim {
            loops: self.plan.loops_of(dim),
            ..Dim::default()
        };
        let all = steps(rows).loops.with(steps(last).loops);
        let block = |size: i64| -> Vec<Dim> {
            let own = Dim {
                loops: all,
                ..Dim::whole(size)
            };
            [&batch[..], &[own]].concat()
        };
        let stored = [self.kernel.stored(data)?, self.kernel.stored(indices)?];
        // The filter ends with a vector of its own.
        let lanes = self.hardware.lanes;
        let entries_tile = block((blocks.entries / lanes + 1) * lanes);
        let ends_tile = block(sizes[rows] + 1);
        let pointer_type = self.kernel.stored(pointers)?;
        let data = self.table(stored[0], &entries_tile)?;
        let indices = self.table(stored[1], &entries_tile)?;
        let pointers = self.table(pointer_type, &ends_tile)?;
        let position = [&batch[..], &[Dim::default()]].concat();
        let position = self.table(pointer(), &position)?;
        let table = self.places_of_blocks(&batch, slices, shape[rows] / sizes[rows])?;

        let mut open = self.open_pass(Trip::new(), codes);
        let mut operands = Few::default();
        for operand in &step.operands {
            operands.push(self.read(&mut open, operand)?)?;
        }
        // The number of entries that the slice has so far.
        let own = self.element_of_slice(counts, last)?;
        let pass = &mut self.plan.passes[open.pass];
        let held = Held::Tile(counts, Some(own));
        pass.reads.push(Read::own(held));
        let read = plan::Operand::Read(pass.reads.len() as u8 - 1);
        let ones = vec![1; rows + 1];
        let first = Few::collect([read])?;
        self.push(&mut open, TileOp::Scalar, first, &ones, Placed::None)?;
        operands.push(open.last)?;
        // Along the lanes its scales come in the same trip as its codes.
        let axes: Vec<i64> = op.arg("axes").map_err(invalid)?;
        let is_last = |axis: &i64| axis.rem_euclid(shape.len() as i64) == last as i64;
        let placed = match axes.iter().all(is_last) {
            true => Placed::Stage { fetch: None },
            false => Placed::Whole,
        };
        self.push(&mut open, TileOp::Pack(step.op), operands, &sizes, placed)?;
        open.follows = open.follows.with(all);
        let plan::Operand::Made { op: made, .. } = open.last else {
            return Err(Refusal::invalid("a pass that packs nothing"));
        };
        let result = |nth: usize| plan::Operand::Made {
            op: made,
            result: nth as u8,
        };
        let mut filled = whole(&self.plan.buffers[data].tile)?;
        filled.count[rows] = blocks.entries;
        let filled = Some(filled);
        let arrays = [(data, filled), (indices, filled), (pointers, None)];
        for (nth, (into, part)) in arrays.into_iter().enumerate() {
            let what = result(nth);
            self.plan.passes[open.pass]
                .writes
                .push(Write::new(what, into, part));
        }
        for (nth, value) in [(3, scale), (4, codes)] {
            let dims = self.kernel.tile_dims(value);
            self.write_tile(&mut open, value, dims, result(nth), None)?;
        }
        let pass = &mut self.plan.passes[open.pass];
        pass.scratch.push((Table::Position, position));
        pass.scratch.push((Table::Blocks, table));
        self.end(&open)?;
        for value in [scale, codes] {
            self.store(value, Some(open.pass))?;
        }

        // The last pointer is the count for the next block of the slice.
        let mut end = whole(&self.plan.buffers[pointers].tile)?;
        (end.start[rows].at, end.count[rows]) = (sizes[rows], 1);
        let mut open = self.open_pass(Trip::new(), codes);
        open.follows = all;
        let pass = &mut self.plan.passes[open.pass];
        pass.units.vector = false;
        let held = Held::Tile(pointers, Some(end));
        pass.reads.push(Read::own(held));
        let read = Few::collect([plan::Operand::Read(0)])?;
        self.push(&mut open, TileOp::Clone, read, &ones, Placed::None)?;
        self.plan.passes[open.pass]
            .writes
            .push(Write::new(open.last, counts, Some(own)));
        self.end(&open)?;
        self.plan.sparse = Some(Sparse {
            rows_per_block: blocks.rows,
            columns_per_block: blocks.columns,
            entries_per_block: blocks.entries,
            blocks_per_tile: 1,
            fill: blocks.fill,
            outlier_rate: blocks.rate,
            data,
            indices,
            pointers,
            table,
            counts: Some(counts),
            on: Steps::default(),
        });
        Ok(())
    }

    /// The place of a step's slice in a table with one element for each.
    fn element_of_slice(&self, table: BufferId, slice: usize) -> Result<Window, Refusal> {
        let mut own = whole(&self.plan.buffers[table].tile)?;
        let last = own.count.len() - 1;
        let loops = self.plan.loops_of(slice);
        let mut places = loops.iter();
        let place = places.next();
        if places.next().is_some() {
            return Err(Refusal::unbuilt("a slice of two loops"));
        }
        own.start[last] = Start {
            at: 0,
            moves: place.map(|place| (place, 1)),
        };
        own.count[last] = 1;
        Ok(own)
    }
}

fn pointer() -> Dtype {
    Dtype::new(POINTER, POINTER_BITS).unwrap_or_default()
}
