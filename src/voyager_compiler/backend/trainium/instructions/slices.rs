//! The matmuls of a matrix op, and what rides on its slices (`planner/README.md`, section 3).
use super::{in_pieces, is_move, pointwise, Instruction, Own, Rate, Table, TURNS};
use crate::backend::trainium::cost::ns;
use crate::backend::trainium::hardware::{bits, Hardware};
use crate::backend::trainium::planner::is_turned;
use crate::codegen::ir::module::OpId;
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::plan::{ceil, Buffer, Dtype, Held, Layout, Operand, PassOp, TileOp, Write};
use crate::codegen::planning::kernel::{invalid, Kernel, MatrixOp};
use crate::codegen::planning::refusal::Refusal;

/// The values between riding ops: as many as are held at once, and at least two.
pub const BETWEEN: [&str; 4] = ["between_0", "between_1", "between_2", "between_3"];

/// How the tile of a matrix op is worked through: in slices of 128 rows by as many columns as
/// a bank of PSUM has.
pub struct Slices {
    /// How often the partitions hold rows.
    blocks: i64,
    partitions: i64,
    /// The rows of the tile, its columns, and those of a slice.
    rows: i64,
    columns: i64,
    width: i64,
    /// Whether the features count the rows, or the channels of a conv.
    is_turned: bool,
}

/// The columns that an op reads of a row of the result: from one on, by dim how many and how
/// far apart.
pub struct Part {
    first: i64,
    dims: Vec<(i64, i64)>,
}

/// Which of an op's columns come from so many of a row, from one on: the first and how many,
/// or None. They start at `offset` of that row and follow in it as `dims` say. None at all if
/// a run of the inner dims, which is repeated or has a dim of its own, lies in it only in part.
pub fn columns_within(
    offset: i64,
    dims: &[(i64, i64)],
    first: i64,
    count: i64,
) -> Option<Option<(i64, i64)>> {
    let (&(outer, step), inner) = dims.split_first().unwrap_or((&(1, 0), &[]));
    let inside: i64 = inner.iter().map(|dim| dim.0).product();
    let span = 1 + inner.iter().map(|dim| (dim.0 - 1) * dim.1).sum::<i64>();
    if step == 0 {
        return match (offset >= first, offset + span <= first + count) {
            (true, true) => Some(Some((0, outer * inside))),
            _ if offset >= first + count || offset + span <= first => Some(None),
            _ => None,
        };
    }
    let from = ceil((first - offset).max(0), step);
    let last = first + count - span - offset;
    let to = if last < 0 {
        0
    } else {
        (last / step + 1).min(outer)
    };
    let is_cut_ahead = from > 0 && offset + (from - 1) * step + span > first;
    let is_cut_behind = to.max(from) < outer && offset + to.max(from) * step < first + count;
    if is_cut_ahead || is_cut_behind {
        return None;
    }
    Some((to > from).then(|| (from * inside, (to - from) * inside)))
}

impl Slices {
    /// Those of the kernel's matrix op on a tile of these sizes.
    fn of_tile(kernel: &Kernel<'_>, sizes: &[i64], hardware: &Hardware) -> Result<Self, Refusal> {
        let Some(own) = &kernel.matrix_op else {
            return Err(Refusal::invalid("slices of no matrix op"));
        };
        let bank = hardware.bank_columns();
        let along = if own.window.is_some() { 2 } else { 1 };
        let (ahead, inside) = sizes.split_at(sizes.len().max(along) - along);
        let (rows, columns) = (ahead.iter().product(), inside.iter().product());
        if let ([matrices @ .., rows], None) = (ahead, own.window) {
            if matrices.iter().any(|&count| count > 1) && rows % hardware.partitions != 0 {
                return Err(Refusal::limit("matrices of no whole 128 rows in one tile"));
            }
        }
        let is_turned = own.window.is_some() || is_turned(kernel, own.op);
        let width = match (own.window, inside) {
            // Whole rows of the map.
            (Some(_), &[.., row]) => bank / row * row,
            // Whole blocks of what a view behind the op splits the features in.
            _ => match feature_block(kernel) {
                block if !is_turned && block <= bank => bank / block * block,
                _ => bank,
            },
        };
        if width == 0 {
            return Err(Refusal::limit("a row of an image that no bank holds"));
        }
        Ok(Self {
            blocks: ceil(rows, hardware.partitions),
            partitions: hardware.partitions,
            rows,
            columns,
            width: width.min(columns),
            is_turned,
        })
    }

    /// How often one instruction runs of an op that rides and gives these sizes, and on how
    /// many columns. `part`: the first column that it reads of the result, and how its own
    /// follow there.
    pub fn of(&self, sizes: &[i64], part: &Part) -> Result<Vec<(i64, i64)>, Refusal> {
        let elements: i64 = sizes.iter().product();
        let blocks = match self.is_turned {
            true => ceil(elements / self.columns, self.partitions),
            false => self.blocks,
        };
        let mut all: Vec<(i64, i64)> = vec![];
        for start in (0..self.columns).step_by(self.width as usize) {
            let count = self.width.min(self.columns - start);
            let own = columns_within(part.first, &part.dims, start, count);
            let own =
                own.ok_or_else(|| Refusal::limit("a repeated row that several slices hold"))?;
            let Some((_, columns)) = own else { continue };
            match all.iter_mut().find(|other| other.1 == columns) {
                Some(other) => other.0 += blocks,
                None => all.push((blocks, columns)),
            }
        }
        Ok(all)
    }

    /// All columns, for each time that so many elements repeat them.
    fn whole(&self, elements: i64) -> Part {
        let again = match self.is_turned {
            true => 1,
            false => (elements / self.rows / self.columns).max(1),
        };
        let dims = [(again, 0), (self.columns, 1)];
        Part {
            first: 0,
            dims: dims.into_iter().filter(|dim| dim.0 > 1).collect(),
        }
    }

    fn count(&self) -> i64 {
        self.blocks * ceil(self.columns, self.width)
    }

    /// For each tap and 128 of the reduction a matmul, and one more for a bias. In FP8 one takes
    /// two of these, as the rows of such a tile take whole 16 elements.
    fn matmuls(
        &self,
        factors: [Dtype; 2],
        taps: i64,
        reduction: i64,
        has_bias: bool,
        hardware: &Hardware,
    ) -> impl Iterator<Item = (i64, Instruction)> + '_ {
        let blocks = ceil(reduction, self.partitions);
        // Two whole blocks of one tap: other taps of an image lie no 16 elements apart.
        let pairs = match factors.iter().all(|own| own.name().starts_with("fp8")) {
            true => reduction / self.partitions / 2,
            false => 0,
        };
        let rate = match factors.iter().any(|&own| bits(own) == 32) {
            true => hardware.fp32_matmul_rate,
            false => 1.,
        };
        let single = taps * (blocks - 2 * pairs) + i64::from(has_bias);
        let speed = hardware.fp8_matmul_speedup;
        let pieces = in_pieces(self.columns, self.width).into_iter();
        pieces.flat_map(move |(pieces, columns)| {
            let times = self.blocks * pieces;
            let of_pairs = Instruction::Tensor {
                columns: 2 * columns,
                rate: speed,
            };
            let of_one = Instruction::Tensor { columns, rate };
            [(times * taps * pairs, of_pairs), (times * single, of_one)]
        })
    }
}

/// The columns of a slice of the kernel's matrix op.
pub fn slice_columns(
    kernel: &Kernel<'_>,
    sizes: &[i64],
    hardware: &Hardware,
) -> Result<i64, Refusal> {
    Ok(Slices::of_tile(kernel, sizes, hardware)?.width)
}

/// What the matmuls of a kernel's matrix op have in common on all tiles.
pub struct Matmuls {
    factors: [Dtype; 2],
    taps: i64,
    /// Whether the features of a GEMM count the rows.
    is_turned: bool,
}

impl Matmuls {
    pub fn new(kernel: &Kernel<'_>, matrix_op: &MatrixOp) -> Result<Self, Refusal> {
        let mut steps = kernel.steps.iter();
        let step = steps.find(|step| step.op == matrix_op.op);
        let step = step.ok_or_else(|| Refusal::invalid("a matrix op that is no step"))?;
        let factor = |nth: usize| kernel.stored(step.operands[nth].value);
        let taps = matrix_op.window.as_ref();
        Ok(Self {
            factors: [factor(0)?, factor(1)?],
            taps: taps.map_or(1, |taps| taps.size.iter().product()),
            is_turned: taps.is_none() && is_turned(kernel, matrix_op.op),
        })
    }

    /// How many ns they take on a step, of a tile that has so many elements of each dim of the
    /// loop, without that of a bias. None if TensorE takes no such tile.
    pub fn time(&self, kernel: &Kernel<'_>, sizes: &[i64], hardware: &Hardware) -> Option<f64> {
        let (&reduction, made) = sizes.split_last()?;
        let mut made = made.to_vec();
        if self.is_turned {
            let last = made.len() - 1;
            made.swap(last - 1, last);
        }
        let slices = Slices::of_tile(kernel, &made, hardware).ok()?;
        let all = slices.matmuls(self.factors, self.taps, reduction, false, hardware);
        Some(
            all.map(|(times, own)| times as f64 * ns(own, hardware))
                .sum(),
        )
    }
}

impl Table<'_> {
    /// Adds the matmuls of the matrix op.
    pub(super) fn multiply(&mut self, op: &PassOp, id: OpId) -> Result<Slices, Refusal> {
        let mut written = self
            .pass
            .writes
            .iter()
            .map(|write| &self.plan.buffers[write.into]);
        let is_repeated =
            |own: &Buffer| matches!(own.layout, Some(Layout::Rows { copies, .. }) if copies > 1);
        if written.any(is_repeated) {
            return Err(Refusal::unbuilt(
                "rows of a GEMM on the partitions more than once",
            ));
        }
        let (input, weight) = (self.factor(op, 0)?, self.factor(op, 1)?);
        let taps = self.kernel.module.taps(id).map_err(invalid)?;
        let slices = Slices::of_tile(self.kernel, &op.sizes, self.hardware)?;
        let (taps, reduction) = match taps {
            Some(taps) => (taps.size.iter().product::<i64>(), input.tile[1].size),
            None => (1, weight.tile[weight.tile.len() - 2].size),
        };
        let factors = [input, weight].map(|factor| factor.stored_as);
        // A bias is one more, by ones on one partition.
        let bias = match op.operands.get(2) {
            Some(Operand::None) | None => None,
            Some(_) => Some(self.factor(op, 2)?.stored_as),
        };
        for (times, own) in slices.matmuls(factors, taps, reduction, bias.is_some(), self.hardware)
        {
            self.work.add(times, own);
        }
        if let Some(dtype) = bias {
            let columns = slices.width.max(self.hardware.partitions);
            self.work.own.push(Own {
                dtype,
                ..Own::once("ones", columns)
            });
        }
        self.work.is_matrix_op = true;
        let is_sums = |buffer: &Buffer| matches!(buffer.layout, Some(Layout::Sums { .. }));
        match self.plan.buffers.iter().any(is_sums) {
            // Each slice keeps its place from the first round to the last.
            true => {
                let in_one = self.hardware.slices_in_bank(slices.count(), slices.width);
                self.work.banks = ceil(slices.count(), in_one);
            }
            false => {
                let own = Own::in_psum("sums", slices.width, TURNS);
                self.work.own.push(own);
            }
        }
        Ok(slices)
    }

    fn factor(&self, op: &PassOp, nth: usize) -> Result<&Buffer, Refusal> {
        match self.read(op.operands[nth]) {
            Some(Held::Tile(buffer, _)) => Ok(&self.plan.buffers[buffer]),
            _ => Err(Refusal::unbuilt("a matrix op of a value of one element")),
        }
    }

    /// Adds what a slice needs as it leaves PSUM: a copy if it goes to a tile itself, and own
    /// tiles between the ops that ride. Sums stay there.
    pub(super) fn leave_psum(&mut self, slices: &Slices) -> Result<(), Refusal> {
        if matches!(self.written.layout, Some(Layout::Sums { .. })) {
            return Ok(());
        }
        let riding = self.pass.ops.iter().filter_map(|op| {
            let id = op.what.op()?;
            pointwise(self.kernel.module[id].target)
        });
        let riding = riding.filter(|own| own.vector + own.scalar > 0).count();
        let riding = riding - self.work.pairs.len();
        let mut has_copies = false;
        for write in self.pass.writes.iter() {
            let Operand::Made { op, .. } = write.what else {
                continue;
            };
            has_copies |= self.is_copied(write);
            if self.is_summed(write.what) || self.is_copied(write) {
                let op = &self.pass.ops[usize::from(op)];
                for (times, columns) in slices.of(&op.sizes, &self.part_read(op, slices))? {
                    match self.work.leaves_by_scalar {
                        true => self.work.scalar(times, columns),
                        false => self.work.vector(times, columns, Rate::Single),
                    }
                }
            }
        }
        if riding > 1 || has_copies {
            let count = self.most_held().max(2);
            let Some(names) = BETWEEN.get(..count) else {
                return Err(Refusal::unbuilt("more values held between ops that ride"));
            };
            let own = names.iter().map(|name| Own::new(name, slices.width));
            self.work.own.extend(own);
        }
        Ok(())
    }

    /// How many values the ops that ride hold at once: those that go to no tile, as long as an
    /// op to come reads them.
    fn most_held(&self) -> usize {
        let ops = &self.pass.ops;
        let made_by = |operand: Operand| self.maker_of(operand);
        let mut last_read = vec![0; ops.len()];
        for (nth, op) in ops.iter().enumerate() {
            let is_view = self.is_seen_through(op);
            let read = op.operands.iter().filter_map(|&own| made_by(own));
            read.filter(|_| !is_view)
                .for_each(|own| last_read[own] = nth);
        }
        for write in self.pass.writes.iter() {
            if let Some(own) = made_by(write.what) {
                // A copy is taken out of the tile between ops.
                last_read[own] = match self.is_copied(write) {
                    true => last_read[own].max(own + 1),
                    false => 0,
                };
            }
        }
        // The first one is the matrix op, whose result is in PSUM.
        let held = |nth: usize| (1..=nth).filter(|&own| last_read[own] > nth).count();
        (1..ops.len()).map(held).max().unwrap_or(0)
    }

    /// The op that computes an operand, seen through views and casts.
    pub(super) fn maker_of(&self, mut operand: Operand) -> Option<usize> {
        loop {
            let Operand::Made { op, .. } = operand else {
                return None;
            };
            let own = &self.pass.ops[usize::from(op)];
            if !self.is_seen_through(own) {
                return Some(usize::from(op));
            }
            operand = own.operands[0];
        }
    }

    /// Whether a tile gets a copy of what an op computes that rides: if it takes only a part
    /// of that, or if another tile takes some of it too.
    pub(super) fn is_copied(&self, write: &Write) -> bool {
        let (Operand::Made { op: given, .. }, Some(made)) = (write.what, self.maker_of(write.what))
        else {
            return false;
        };
        let elements = |nth: usize| self.pass.ops[nth].sizes.iter().product::<i64>();
        let writes = self.pass.writes.iter();
        let takers = writes.filter(|other| self.maker_of(other.what) == Some(made));
        !self.is_summed(write.what)
            && (elements(usize::from(given)) < elements(made) || takers.count() > 1)
    }

    /// Whether ScalarE takes the sums out of PSUM: every op that reads them has only a number
    /// beside them, VectorE has other work in the pass, and ScalarE has none.
    pub(super) fn leaves_by_scalar(&self) -> bool {
        let ops = self.pass.ops.iter().filter_map(|op| {
            let own = pointwise(self.kernel.module[op.what.op()?].target)?;
            (own.vector + own.scalar > 0).then_some((op, own))
        });
        let mut has_other = false;
        for (op, own) in ops {
            let is_leaving = self.reads_sums(op);
            if own.scalar > 0 || is_leaving && !self.is_scale(op) {
                return false;
            }
            has_other |= !is_leaving;
        }
        has_other
    }

    /// Whether an op multiplies a tile by a number or adds one to it, which ScalarE can do.
    pub(super) fn is_scale(&self, op: &PassOp) -> bool {
        const BY_NUMBER: [Target; 3] = [ops::MUL_SCALAR, ops::DIV_SCALAR, ops::ADD_SCALAR];
        const BY_OPERAND: [Target; 3] = [ops::MUL, ops::ADD, ops::DEQUANTIZE];
        let Some(target) = op.what.op().map(|id| self.kernel.module[id].target) else {
            return false;
        };
        let is_tile =
            |operand: &&Operand| !matches!(operand, Operand::None) && !self.is_number(**operand);
        BY_NUMBER.contains(&target)
            || BY_OPERAND.contains(&target) && op.operands.iter().filter(is_tile).count() == 1
    }

    /// The columns that an op of the pass reads of the matrix op's result, or of what rides.
    pub(super) fn part_read(&self, op: &PassOp, slices: &Slices) -> Part {
        let elements: i64 = op.sizes.iter().product();
        let mut own = Some(op);
        while let Some(op) = own {
            if let TileOp::Part(part) = &op.what {
                let sizes = self.sizes(op.operands[0]);
                let mut found = Part {
                    first: 0,
                    dims: vec![],
                };
                let mut stride = 1;
                for dim in (0..sizes.len()).rev().take_while(|_| !slices.is_turned) {
                    // Those ahead count the rows.
                    if stride < slices.columns {
                        found.first += part.start[dim].at * stride;
                        let own = (part.count[dim], stride * part.step[dim]);
                        match found.dims.last_mut() {
                            _ if own.0 == 1 => {}
                            Some(inner) if inner.0 * inner.1 == own.1 => inner.0 *= own.0,
                            _ => found.dims.push(own),
                        }
                    }
                    stride *= sizes[dim];
                }
                found.dims.reverse();
                return if slices.is_turned {
                    slices.whole(elements)
                } else {
                    found
                };
            }
            // What rides runs on the columns of what it reads.
            own = op.operands.iter().find_map(|operand| match *operand {
                Operand::Made { op, .. } => Some(&self.pass.ops[usize::from(op)]),
                _ => None,
            });
        }
        slices.whole(elements)
    }

    pub(super) fn reads_sums(&self, op: &PassOp) -> bool {
        op.operands.iter().any(|&operand| self.is_summed(operand))
    }

    /// Whether the sums themselves go to a tile.
    pub(super) fn stores_sums(&self) -> bool {
        let mut writes = self.pass.writes.iter();
        writes.any(|write| self.is_summed(write.what))
    }

    /// Whether a value is what the matrix op gives, with nothing computed on it.
    fn is_summed(&self, value: Operand) -> bool {
        let Operand::Made { op, .. } = value else {
            return false;
        };
        let op = &self.pass.ops[usize::from(op)];
        match op.what.op().filter(|&id| !is_move(self.kernel.module, id)) {
            Some(id) if self.kernel.module[id].target == ops::CAST => {
                self.is_summed(op.operands[0])
            }
            Some(id) => self.kernel.module[id].target.is_matrix(),
            None => self.is_summed(op.operands[0]),
        }
    }
}

/// The elements of a block of features, if a view behind the matrix op splits them; one if
/// none does.
pub fn feature_block(kernel: &Kernel<'_>) -> i64 {
    let axes = kernel.matrix_op.iter();
    let axes = axes.flat_map(|matrix_op| kernel.shape[matrix_op.features].iter().skip(1));
    axes.map(|&axis| kernel.axes.axes[axis].length).product()
}
