//! The DMAs of a load or a store (`nki.md`, "Copies").
use super::access::{ap, Sum, Tile};
use super::kernel::{Kernel, Place};
use crate::backend::trainium::cost::copies::{is_long, outside, parts, Inside, Rows, DMA_DIMS};
use crate::backend::trainium::dialect::PARTITIONS;
use crate::codegen::ir::module::{fail, Arg, Operation, Result, Source, Type, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::gcd;
use crate::codegen::planning::moves::strides;

/// A dim of the block that a copy moves: how many elements, and how far apart they lie in
/// the tile and in DRAM.
#[derive(Clone, Copy, Debug)]
struct Moved {
    count: i64,
    on_chip: i64,
    in_dram: i64,
}

/// The block that a copy moves.
struct Copy {
    tile: Tile,
    /// The first element, in the tile's rows one behind the other.
    first: i64,
    tensor: String,
    start: Sum,
    dims: Vec<Moved>,
    /// How many elements of each the tile has.
    sizes: Vec<i64>,
    /// The bytes of an element.
    element: i64,
    is_load: bool,
}

/// What lies inside of the tensor of a dim that a load pads.
struct Case {
    /// The offsets at which it is so.
    offsets: Vec<i64>,
    /// The elements ahead of it, and how many it has.
    ahead: i64,
    count: i64,
}

impl Kernel<'_> {
    pub fn load(&mut self, op: &Operation) -> Result<()> {
        let mut copy = self.copy_of(op, op.arg("dst")?, op.arg("src")?, true)?;
        let padding: Option<Vec<&Arg>> = op.arg("padding")?;
        let Some(padding) = padding else {
            return self.move_rows(&copy);
        };
        let fill: Option<f64> = op.arg("value")?;
        let order = order_of(op, copy.dims.len())?;
        let (offsets, tensor): (Vec<&Arg>, ValueId) = (op.arg("offsets")?, op.arg("src")?);
        let mut padded = vec![];
        for (dim, &from) in order.iter().enumerate() {
            let Arg::Int(ahead) = *padding[from] else {
                return fail("a padding that is computed");
            };
            copy.start.add(&Sum::from(-ahead), copy.dims[dim].in_dram);
            let size = self.module.shape(tensor)[from];
            let count = copy.dims[dim].count;
            let offset = self.sum(offsets[from])?;
            // From one block to the next: blocks can share elements.
            let (pitch, all) = match offsets[from] {
                Arg::Value(value) => {
                    let (most, pitch) = self.reach(*value)?;
                    (pitch, (0..=most).step_by(pitch as usize).collect())
                }
                _ => (count, vec![offset.constant]),
            };
            let mut cases: Vec<Case> = vec![];
            for own in all {
                let first = own - ahead;
                let (from, to) = (first.clamp(0, size), (first + count).clamp(0, size));
                let inside = (from - first, to - from);
                match cases
                    .iter_mut()
                    .find(|case| (case.ahead, case.count) == inside)
                {
                    Some(case) => case.offsets.push(own),
                    None => cases.push(Case {
                        offsets: vec![own],
                        ahead: inside.0,
                        count: inside.1,
                    }),
                }
            }
            if cases.len() > 1 {
                self.line(format!("assert {offset} % {pitch} == 0"));
            }
            if cases.iter().any(|case| case.count < count) {
                padded.push((dim, offset, cases));
            }
        }
        let inside: Vec<Inside> = copy.dims.iter().map(|dim| [0, dim.count]).collect();
        let fill = fill.unwrap_or(0.);
        self.load_inside(&copy, &padded, &inside, fill)
    }

    /// The largest value of an offset over all steps, and what all of them are multiples of.
    fn reach(&self, offset: ValueId) -> Result<(i64, i64)> {
        let module = self.module;
        let Some(op) = module.maker(offset).map(|op| &module[op]) else {
            let Source::Argument(region) = module[offset].source else {
                return fail("an index of no loop");
            };
            let around = module[region].parent.map(|op| &module[op]);
            return match around.filter(|op| op.target == ops::FOR) {
                Some(own) => Ok((own.arg::<i64>("upper")? - 1, 1)),
                None => fail("an index of no loop"),
            };
        };
        match (op.target, &op.args[..]) {
            (ops::MULI, [Arg::Value(index), Arg::Int(by)]) => {
                let (most, step) = self.reach(*index)?;
                Ok((most * by, step * by))
            }
            // The step behind that of an index, which a condition keeps inside of the loop.
            (ops::ADDI, [Arg::Value(index), Arg::Int(_)]) => self.reach(*index),
            (ops::ADDI, [Arg::Value(one), Arg::Value(other)]) => {
                let (one, other) = (self.reach(*one)?, self.reach(*other)?);
                Ok((one.0 + other.0, gcd(one.1, other.1)))
            }
            (ops::DELINEARIZE_INDEX, _) => {
                let basis: Vec<i64> = op.arg("basis")?;
                match op.results.iter().position(|&result| result == offset) {
                    Some(nth) => Ok((basis[nth] - 1, 1)),
                    None => fail("an index of no loop"),
                }
            }
            _ => fail("an offset that follows no loop"),
        }
    }

    /// Loads what lies inside of the tensor, behind a condition for each dim that is padded.
    fn load_inside(
        &mut self,
        copy: &Copy,
        padded: &[(usize, Sum, Vec<Case>)],
        inside: &[Inside],
        fill: f64,
    ) -> Result<()> {
        let Some(((dim, offset, cases), others)) = padded.split_first() else {
            self.fill(copy, inside, fill);
            return match copy.dims.iter().any(|dim| dim.count == 0) {
                true => Ok(()),
                false => self.move_rows(copy),
            };
        };
        for (nth, case) in cases.iter().enumerate() {
            let mut own = Copy {
                tile: copy.tile.clone(),
                tensor: copy.tensor.clone(),
                start: copy.start.clone(),
                dims: copy.dims.clone(),
                sizes: copy.sizes.clone(),
                ..*copy
            };
            let moved = &mut own.dims[*dim];
            moved.count = case.count;
            own.first += case.ahead * moved.on_chip;
            own.start.add(&Sum::from(case.ahead), moved.in_dram);
            let mut inside = inside.to_vec();
            inside[*dim] = [case.ahead, case.count];
            if cases.len() == 1 {
                return self.load_inside(&own, others, &inside, fill);
            }
            let values: Vec<_> = case.offsets.iter().map(ToString::to_string).collect();
            self.line(match nth {
                0 => format!("if {offset} in ({},):", values.join(", ")),
                _ if nth + 1 == cases.len() => "else:".into(),
                _ => format!("elif {offset} in ({},):", values.join(", ")),
            });
            self.block(|kernel| kernel.load_inside(&own, others, &inside, fill))?;
        }
        Ok(())
    }

    /// Sets what lies outside of the tensor.
    fn fill(&mut self, copy: &Copy, inside: &[Inside], fill: f64) {
        let tile = Rows {
            rows: copy.tile.rows,
            row: copy.tile.row,
            copies: copy.tile.copies,
            pitch: copy.tile.pitch,
        };
        let fill = number(fill);
        for set in outside(tile, &copy.sizes, inside, self.hardware) {
            let pattern: Vec<_> = set.dims.iter().map(|dim| (dim[0], dim[1])).collect();
            let into = ap(&copy.tile.name, &pattern, &set.first.into());
            self.line(format!(
                "nisa.memset(dst={into}, value={fill}, engine=nisa.gpsimd_engine)"
            ));
        }
    }

    /// Brings row `positions[p]` of a table to partition `p`. A position outside of it moves
    /// nothing.
    pub fn gather(&mut self, op: &Operation) -> Result<()> {
        let (tile, tensor) = self.by_position(op, op.arg("dst")?, self.place(op.arg("src")?)?)?;
        self.line(format!(
            "nisa.dma_copy(dst={tile}, src={tensor}, oob_mode=nisa.oob_mode.skip)"
        ));
        Ok(())
    }

    /// The same back.
    pub fn scatter(&mut self, op: &Operation) -> Result<()> {
        let (tile, tensor) =
            self.by_position(op, op.arg("src")?, self.place_made(op.arg("dst")?)?)?;
        self.line(format!(
            "nisa.dma_copy(dst={tensor}, src={tile}, oob_mode=nisa.oob_mode.skip)"
        ));
        Ok(())
    }

    /// A tile, and the rows of a tensor whose positions another one has: of each the block
    /// from the offsets on that the tile has.
    fn by_position(&self, op: &Operation, tile: ValueId, table: Place) -> Result<(String, String)> {
        let positions: ValueId = op.arg("positions")?;
        let sizes = self.module.shape(tile);
        let block = &sizes[sizes.len() + 1 - table.dims.len()..];
        let mut offset = table.offset;
        let offsets: Vec<&Arg> = op.arg("offsets")?;
        for (own, dim) in offsets.into_iter().zip(&table.dims[1..]) {
            offset.add(&self.sum(own)?, dim.1);
        }
        let dims = block.iter().zip(strides(block)).zip(&table.dims[1..]);
        let dims = dims.map(|((&count, on_chip), dim)| Moved {
            count,
            on_chip,
            in_dram: dim.1,
        });
        let dims = joined(dims.filter(|dim| dim.count > 1).collect());
        if 1 + dims.len() > DMA_DIMS {
            return fail("a gather of more dims than a DMA takes");
        }
        let shape = self.module.shape(table.buffer);
        let elements: i64 = shape.iter().product();
        // How far one row starts from the next: only position 0 is inside if there is one.
        let pitch = match table.dims[0] {
            (1, _) => elements,
            (_, step) => step,
        };
        if elements % pitch != 0 {
            return fail("a gather of rows that lie unevenly in their tensor");
        }
        // The positions count along the first dim of the tensor itself.
        let rows = [elements / pitch, pitch];
        let name = match shape == rows {
            true => table.name,
            false => format!("{}.reshape(({}, {pitch}))", table.name, rows[0]),
        };
        let taken = block.iter().product();
        let own = self.access(tile, sizes, taken, 1)?;
        let shape = self.module.shape(positions);
        let positions = self.access(positions, shape, 1, 1)?;
        let count = positions.count();
        if own.count() != count || count > PARTITIONS {
            return fail("a gather of more rows than partitions");
        }
        let mut on_chip = own.text(0, None)?;
        if dims.len() > 1 {
            if on_chip != own.pattern(0, &[(taken, 1)], 0)? {
                return fail("a gather into a part of each row of a tile");
            }
            let dims = dims.iter().map(|dim| (dim.count, dim.on_chip));
            on_chip = own.pattern(0, &dims.collect::<Vec<_>>(), 0)?;
        }
        let in_dram = dims.iter().map(|dim| (dim.in_dram, dim.count));
        let one = dims.is_empty().then_some((1, 1));
        let in_dram = [(pitch, count)].into_iter().chain(in_dram).chain(one);
        let in_dram = in_dram.map(|(step, count)| format!("[{step}, {count}]"));
        let tensor = format!(
            "{name}.ap(pattern=[{}], offset={offset}, vector_offset={}, indirect_dim=0)",
            in_dram.collect::<Vec<_>>().join(", "),
            positions.text(0, None)?
        );
        Ok((on_chip, tensor))
    }

    pub fn store(&mut self, op: &Operation) -> Result<()> {
        let copy = self.copy_of(op, op.arg("src")?, op.arg("dst")?, false)?;
        self.move_rows(&copy)
    }

    fn copy_of(
        &self,
        op: &Operation,
        tile: ValueId,
        tensor: ValueId,
        is_load: bool,
    ) -> Result<Copy> {
        if op.arg::<Option<Vec<&Arg>>>("count")?.is_some() {
            return fail("a copy of a part of its tile");
        }
        let on_chip = self.place(tile)?;
        let in_dram = match is_load {
            true => self.place(tensor)?,
            false => self.place_made(tensor)?,
        };
        if !on_chip.offset.terms.is_empty() {
            return fail("a copy into a window that moves");
        }
        let mut start = in_dram.offset;
        let offsets: Vec<&Arg> = op.arg("offsets")?;
        for (offset, dim) in offsets.into_iter().zip(&in_dram.dims) {
            start.add(&self.sum(offset)?, dim.1);
        }
        let whole = self.module.shape(in_dram.buffer);
        if let Some((_, step)) = start.on_chip {
            if step != whole.iter().skip(1).product::<i64>() {
                return fail("a number of the chip along another dim than the first");
            }
        }
        let order = order_of(op, on_chip.dims.len())?;
        let dims = on_chip.dims.iter().zip(order);
        let dims = dims.map(|(&(count, step), from)| Moved {
            count,
            on_chip: step,
            in_dram: in_dram.dims[from].1,
        });
        let dims: Vec<Moved> = dims.collect();
        let Type::Memref { dtype, .. } = &self.module[tile].typ else {
            return fail("a copy of a tensor");
        };
        let element = match &*dtype.0 {
            "float32" | "int32" | "int64" => 4,
            "bfloat16" | "float16" | "int16" => 2,
            _ => 1,
        };
        Ok(Copy {
            tile: self.tile(&on_chip)?,
            first: on_chip.offset.constant,
            tensor: in_dram.name,
            start,
            sizes: dims.iter().map(|dim| dim.count).collect(),
            dims,
            element,
            is_load,
        })
    }

    /// Writes the DMAs of a block: one for each run of rows with one stride, one more for
    /// those behind the last whole 128, one for each repeat of several rows; a long load in
    /// pieces.
    fn move_rows(&mut self, copy: &Copy) -> Result<()> {
        if let Some(pieces) = copy.cut_at_rows() {
            return pieces.iter().try_for_each(|piece| self.move_rows(piece));
        }
        let tile = &copy.tile;
        let (rows, columns) = copy.split()?;
        let mut run = rows.last().copied().unwrap_or(Moved {
            count: 1,
            on_chip: tile.row,
            in_dram: 0,
        });
        let mut outer = &rows[..rows.len().max(1) - 1];
        // From one block of 128 rows to the next: those that follow on each other in DRAM can
        // be blocks of the tile that lie further apart.
        let mut block = PARTITIONS * tile.row;
        if let Some((blocks, others)) = outer.split_last() {
            let is_run = blocks.in_dram == run.count * run.in_dram;
            if is_run && run.count == PARTITIONS && blocks.on_chip % block == 0 {
                (block, outer) = (blocks.on_chip, others);
                run.count *= blocks.count;
            }
        }
        if run.count > 1 && run.on_chip != tile.row {
            // Rows that lie apart on chip are copied one by one.
            outer = &rows;
            run = Moved {
                count: 1,
                on_chip: tile.row,
                in_dram: 0,
            };
        }
        let runs: i64 = outer.iter().map(|dim| dim.count).product();
        let bytes: i64 = columns.iter().map(|dim| dim.count).product::<i64>() * copy.element;
        let all = runs * run.count * bytes * tile.copies;
        // Only a load of whole blocks of rows goes in pieces.
        let is_long = copy.is_load && run.count % PARTITIONS == 0 && is_long(all);
        for nth in 0..runs {
            let (mut on_chip, mut in_dram, mut left) = (copy.first, copy.start.clone(), nth);
            for dim in outer.iter().rev() {
                let own = left % dim.count;
                left /= dim.count;
                on_chip += own * dim.on_chip;
                in_dram.add(&Sum::from(own), dim.in_dram);
            }
            let mut first = 0;
            // Those ahead of partition 0, where the others start.
            let on = on_chip / tile.row % PARTITIONS;
            let ahead = match on + run.count > PARTITIONS {
                true => (PARTITIONS - on) % PARTITIONS,
                false => 0,
            };
            if ahead > 0 {
                self.dma(copy, on_chip, &in_dram, ahead, run.in_dram, block, &columns)?;
                first = ahead;
            }
            for (times, count) in parts(run.count - ahead, bytes, is_long, self.hardware) {
                for _ in 0..if count > 0 { times } else { 0 } {
                    let at = on_chip + first / PARTITIONS * block + first % PARTITIONS * tile.row;
                    let from = in_dram.plus(first * run.in_dram);
                    self.dma(copy, at, &from, count, run.in_dram, block, &columns)?;
                    first += count;
                }
            }
        }
        Ok(())
    }

    /// One DMA, or one for each repeat of several rows. `step`: from row to row in DRAM;
    /// `block`: from one block of 128 rows to the next in the tile.
    #[allow(clippy::too_many_arguments)]
    fn dma(
        &mut self,
        copy: &Copy,
        on_chip: i64,
        in_dram: &Sum,
        count: i64,
        step: i64,
        block: i64,
        columns: &[Moved],
    ) -> Result<()> {
        let tile = &copy.tile;
        let (row, column) = (on_chip / tile.row, on_chip % tile.row);
        let first = row % PARTITIONS;
        let (repeats, count, step) = match (tile.copies, tile.rows) {
            (1, _) => (1, count, step),
            // The one row of a tile goes to all partitions at once.
            (copies, 1) => (1, copies, 0),
            (copies, _) => (copies, count, step),
        };
        let (rows, blocks) = match count <= PARTITIONS {
            true => (count, 1),
            false => (PARTITIONS, count / PARTITIONS),
        };
        if first + (repeats - 1) * tile.rows + rows > PARTITIONS {
            return fail("a copy whose rows do not start on partition 0");
        }
        for repeat in 0..repeats {
            let (mut chip, mut dram) = (vec![(tile.width(), rows)], vec![(step, rows)]);
            if blocks > 1 {
                chip.push((block / (PARTITIONS * tile.row) * tile.pitch, blocks));
                dram.push((step * PARTITIONS, blocks));
            }
            chip.extend(columns.iter().map(|dim| (dim.on_chip, dim.count)));
            dram.extend(columns.iter().map(|dim| (dim.in_dram, dim.count)));
            if chip.len() > DMA_DIMS {
                return fail("a copy of more dims than a DMA takes");
            }
            if columns.is_empty() {
                chip.push((1, 1));
                dram.push((1, 1));
            }
            let on = first + repeat * tile.rows;
            let ahead = row / PARTITIONS * tile.pitch + column;
            let offset = Sum::from(on * tile.width() + ahead);
            let chip = ap(&tile.name, &chip, &offset);
            let dram = ap(&copy.tensor, &dram, in_dram);
            self.line(match copy.is_load {
                true => format!("nisa.dma_copy(dst={chip}, src={dram})"),
                false => format!("nisa.dma_copy(dst={dram}, src={chip})"),
            });
        }
        Ok(())
    }
}

impl Copy {
    /// The copy in pieces, if a run of its elements goes over several rows of the tile and
    /// starts or ends inside one: for each run its part of the first row, the whole rows and
    /// its part of the last. Example: 5 rows of 512 as 2 of 1,280.
    fn cut_at_rows(&self) -> Option<Vec<Copy>> {
        let row = self.tile.row;
        let dims = self.dims.iter().copied().filter(|dim| dim.count > 1);
        let dims = joined(dims.collect());
        let is_over_rows = |dim: &Moved| {
            dim.on_chip < row && dim.on_chip * dim.count > row && row % dim.on_chip == 0
        };
        let at = dims.iter().position(is_over_rows)?;
        let ([outer @ .., run], inner) = dims.split_at(at + 1) else {
            return None;
        };
        let inside = row / run.on_chip;
        // It can start a few columns into the row, if these are ahead of its first step.
        let starts_whole =
            self.first % row < run.on_chip && outer.iter().all(|dim| dim.on_chip % row == 0);
        if starts_whole && run.count % inside == 0 {
            return None;
        }
        let mut pieces = vec![];
        for nth in 0..outer.iter().map(|dim| dim.count).product() {
            let (mut first, mut start, mut left) = (self.first, self.start.clone(), nth);
            for dim in outer.iter().rev() {
                first += left % dim.count * dim.on_chip;
                start.add(&Sum::from(left % dim.count), dim.in_dram);
                left /= dim.count;
            }
            let ahead = (inside - first % row / run.on_chip) % inside;
            let ahead = ahead.min(run.count);
            let whole = (run.count - ahead) / inside * inside;
            let mut done = 0;
            for count in [ahead, whole, run.count - ahead - whole] {
                if count == 0 {
                    continue;
                }
                let dims = [&[Moved { count, ..*run }], inner].concat();
                pieces.push(Copy {
                    tile: self.tile.clone(),
                    first: first + done * run.on_chip,
                    tensor: self.tensor.clone(),
                    start: start.plus(done * run.in_dram),
                    sizes: dims.iter().map(|dim| dim.count).collect(),
                    dims,
                    ..*self
                });
                done += count;
            }
        }
        Some(pieces)
    }

    /// The dims that count rows of the tile, and those that lie along one; neighbours that go
    /// on in each other are one.
    fn split(&self) -> Result<(Vec<Moved>, Vec<Moved>)> {
        let row = self.tile.row;
        let (mut rows, mut columns) = (vec![], vec![]);
        let dims = self.dims.iter().copied().filter(|dim| dim.count > 1);
        for dim in joined(dims.collect()) {
            if dim.on_chip >= row {
                rows.push(dim);
            } else if dim.on_chip * (dim.count - 1) < row {
                columns.push(dim);
            } else if row % dim.on_chip == 0 && dim.count % (row / dim.on_chip) == 0 {
                let inside = row / dim.on_chip;
                rows.push(Moved {
                    count: dim.count / inside,
                    on_chip: row,
                    in_dram: dim.in_dram * inside,
                });
                columns.push(Moved {
                    count: inside,
                    ..dim
                });
            } else {
                return fail("a copy that cuts the rows of a tile unevenly");
            }
        }
        Ok((joined(rows), joined(columns)))
    }
}

fn joined(dims: Vec<Moved>) -> Vec<Moved> {
    let mut kept: Vec<Moved> = vec![];
    for dim in dims {
        match kept.last_mut() {
            Some(outer)
                if outer.on_chip == dim.count * dim.on_chip
                    && outer.in_dram == dim.count * dim.in_dram =>
            {
                *outer = Moved {
                    count: outer.count * dim.count,
                    ..dim
                };
            }
            _ => kept.push(dim),
        }
    }
    kept
}

/// By dim of the tile, which dim of the buffer it is.
fn order_of(op: &Operation, rank: usize) -> Result<Vec<usize>> {
    let order: Option<Vec<i64>> = op.arg("permutation")?;
    Ok(match order {
        Some(order) => order.into_iter().map(|dim| dim as usize).collect(),
        None => (0..rank).collect(),
    })
}

/// A number as Python writes it.
pub fn number(number: f64) -> String {
    match number {
        _ if number.is_nan() => "float('nan')".into(),
        _ if number == f64::INFINITY => "float('inf')".into(),
        _ if number == f64::NEG_INFINITY => "-float('inf')".into(),
        _ => format!("{number:?}"),
    }
}
