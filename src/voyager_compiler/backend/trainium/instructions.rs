//! What an op becomes: the one table of its instructions and of the tiles that they need
//! for themselves (`planner/README.md`, section 4). The planner, the price and the writer read it.
use super::dialect::{targets, PSUM};
use super::hardware::{bits, Hardware};
use crate::backend::trainium::dialect::PARTITIONS;
use crate::codegen::bufferize::dispatch::{dtype, width};
use crate::codegen::ir::module::{Arg, Module, OpId, Operation, Space};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::plan::{
    ceil, Buffer, Dtype, Held, Layout, MatrixOpUnit, Operand, Pass, PassOp, Placed, Plan, TileOp,
    Units, Write,
};
use crate::codegen::planning::kernel::{invalid, Kernel};
use crate::codegen::planning::refusal::Refusal;
use slices::Slices;

pub use slices::{columns_within, feature_block, slice_columns, Matmuls, BETWEEN};

pub mod attention;
mod slices;

/// The most columns of an own tile of a pointwise op.
const OWN_COLUMNS: i64 = 4096;
/// The 128 rows that ScalarE squares at once for a norm down the partitions.
pub const SQUARED_BLOCKS: i64 = 8;
/// The values that one instruction finds of a row.
pub const FOUND_AT_ONCE: i64 = 8;
/// The banks of PSUM that take turns where nothing is summed in rounds.
pub const TURNS: i64 = 4;
/// The banks through which TensorE swaps a tile.
const SWAPPED: &str = "swapped";
const NUMBERS: &str = "numbers";
/// The ops that choose between two values.
pub const SELECTS: [Target; 4] = [
    ops::WHERE,
    ops::WHERE_SCALAR,
    ops::WHERE_SCALAR_SELF,
    ops::WHERE_SCALAR_OTHER,
];

/// One instruction, on up to 128 rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Instruction {
    /// A matmul or a swap. So many columns move, at a rate relative to that of 16 bits.
    Tensor {
        columns: i64,
        rate: f64,
    },
    /// So many elements of each partition; `columns`: its operands of one value a row.
    Vector {
        elements: i64,
        rate: Rate,
        columns: i64,
    },
    Scalar {
        elements: i64,
    },
    /// GpSimd, on 32 bits.
    Simd {
        elements: i64,
    },
}

/// How fast elements stream through VectorE (`cost.md`, "VectorE").
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rate {
    /// One tile on chip of 16 bits, which stays so.
    Quick,
    /// Two such tiles; one where 32 or 8 bits are read or written; 16 bits out of PSUM.
    Double,
    /// One tile that becomes float32.
    Widening,
    /// Any other: float32 out of PSUM, moments, folds along the row, two tiles that are not
    /// all of 16 bits, and `scalar_tensor_tensor`.
    Single,
    Reciprocal,
    /// A tile set to a number.
    Set,
    /// `bn_aggr`, by the moments that it reads.
    Aggregate,
}

impl Rate {
    /// Of one tile on chip, by its bits and those that are written.
    fn of_one(from: i64, into: i64) -> Self {
        match (from, into) {
            (16, 16) => Self::Quick,
            (..=16, 32) => Self::Widening,
            _ => Self::Double,
        }
    }

    /// Of two tiles on chip, by the bits of both and those that are written.
    fn of_two(bits: [i64; 3]) -> Self {
        match bits {
            [16, 16, 16] => Self::Double,
            _ => Self::Single,
        }
    }
}

impl Instruction {}

/// A tile that an op needs for itself, on all partitions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Own {
    /// What it holds.
    pub name: &'static str,
    pub columns: i64,
    pub slots: i64,
    pub dtype: Dtype,
    pub space: Space,
}

const fn known(name: &str, bits: u8) -> Dtype {
    match Dtype::new(name, bits) {
        Some(dtype) => dtype,
        None => panic!("a dtype with too long a name"),
    }
}
const FLOAT32: Dtype = known("float32", 32);
const BFLOAT16: Dtype = known("bfloat16", 16);
/// Positions, as VectorE finds them.
const UINT32: Dtype = known("uint32", 32);
const INT32: Dtype = known("int32", 32);

impl Own {
    /// One of float32, in which two blocks of 128 rows take turns.
    const fn new(name: &'static str, columns: i64) -> Self {
        Self {
            name,
            columns,
            slots: 2,
            dtype: FLOAT32,
            space: Space::Scratchpad,
        }
    }
    /// One that is set once and read by all blocks of rows.
    const fn once(name: &'static str, columns: i64) -> Self {
        Self {
            slots: 1,
            ..Self::new(name, columns)
        }
    }
    /// So many banks where TensorE writes, which take turns.
    const fn in_psum(name: &'static str, columns: i64, slots: i64) -> Self {
        Self {
            slots,
            space: PSUM,
            ..Self::new(name, columns)
        }
    }
    const fn of_integers(name: &'static str, columns: i64) -> Self {
        Self {
            dtype: INT32,
            ..Self::new(name, columns)
        }
    }

    /// Whether another one can lie in its place. What is set once keeps its own.
    pub fn is_like(&self, other: &Self) -> bool {
        let shape = |own: &Self| (own.columns, own.slots, own.dtype, own.space);
        // `neuronx-cc` refuses a bank of PSUM that a swap and a matmul write.
        let is_kind = (self.name == SWAPPED) == (other.name == SWAPPED);
        shape(self) == shape(other) && is_kind && (self.slots > 1 || self.name == other.name)
    }
    /// The bytes of a partition's on-chip memory that all its slots take.
    pub fn bytes(&self) -> i64 {
        match self.space {
            PSUM => 0,
            _ => self.columns * self.slots * bits(self.dtype) / 8,
        }
    }
}

/// What a pass comes to.
#[derive(Clone, Debug, Default)]
pub struct Work {
    /// Each with how often it runs.
    pub instructions: Vec<(i64, Instruction)>,
    /// The blocks of 128 x 128 that it swaps.
    pub swap: Option<Swap>,
    pub own: Vec<Own>,
    /// The banks of PSUM in which the sums of the kernel's matrix op lie.
    pub banks: i64,
    /// Whether it has the matmuls of the kernel's matrix op.
    pub is_matrix_op: bool,
    /// Whether each instruction waits for the one before.
    pub is_sequential: bool,
    /// Whether a copy brings the rows that it writes, by their positions in a table.
    pub is_gather: bool,
    /// Whether ScalarE takes the sums of the matrix op out of PSUM, not VectorE.
    pub leaves_by_scalar: bool,
    /// The ops that one instruction computes two of.
    pub pairs: Vec<Pair>,
}

impl Work {
    /// The banks of PSUM that it needs, but for swaps.
    pub fn banks(&self) -> i64 {
        let own = self.own.iter().filter(|own| own.space == PSUM);
        self.banks + own.map(|own| own.slots).sum::<i64>()
    }

    /// What the reports call its engines: TensorE the matrix unit, any other the vector unit.
    pub fn units(&self) -> Units {
        let has = |is_tensor: bool| {
            let mut own = self.instructions.iter();
            own.any(|(_, own)| matches!(own, Instruction::Tensor { .. }) == is_tensor)
        };
        let is_matrix = has(true) || self.swap.is_some();
        Units {
            matrix_op: is_matrix.then_some(MatrixOpUnit::Array),
            sparse: false,
            vector: has(false),
        }
    }

    fn tensor(&mut self, times: i64, columns: i64, rate: f64) {
        self.add(times, Instruction::Tensor { columns, rate });
    }
    fn vector(&mut self, times: i64, elements: i64, rate: Rate) {
        self.vector_by(0, times, elements, rate);
    }
    /// With so many operands of one value a row.
    fn vector_by(&mut self, columns: i64, times: i64, elements: i64, rate: Rate) {
        let own = Instruction::Vector {
            elements,
            rate,
            columns,
        };
        self.add(times, own);
    }
    fn scalar(&mut self, times: i64, elements: i64) {
        self.add(times, Instruction::Scalar { elements });
    }
    /// Adds the instructions of a swap, which has so many bytes of a bank.
    pub fn swap_in(&mut self, swap: Swap, room: i64, hardware: &Hardware) -> Result<(), Refusal> {
        if swap.held(room, hardware) < 1 {
            return Err(Refusal::limit("no bank of PSUM is free for a swap"));
        }
        for (times, own) in swap.instructions(room, hardware) {
            self.add(times, own);
        }
        Ok(())
    }
    fn add(&mut self, times: i64, instruction: Instruction) {
        if times > 0 {
            self.instructions.push((times, instruction));
        }
    }
}

/// How often an op that computes each element from one of every operand runs an
/// instruction on each 128 rows, and the own tiles of its size.
#[derive(Clone, Copy)]
struct Pointwise {
    vector: i64,
    scalar: i64,
    own: &'static [Own],
}

/// The columns of these are those of the op.
const RECIPROCAL: &[Own] = &[Own::new("reciprocal", 0)];
/// The op rounds it to BF16 before it takes the nearest number of FP8.
const SCALED: &[Own] = &[Own {
    dtype: BFLOAT16,
    ..Own::new("scaled", 0)
}];
const ANGLE: &[Own] = &[
    Own::new("angle", 0),
    Own::new("turned", 0),
    Own::of_integers("turns", 0),
];
/// Ops of which one `tensor_scalar` computes two, each with a number or one value a row beside
/// its tile.
const IN_PAIRS: [Target; 8] = [
    ops::ADD,
    ops::ADD_SCALAR,
    ops::SUB,
    ops::SUB_SCALAR,
    ops::RSUB_SCALAR,
    ops::MUL,
    ops::MUL_SCALAR,
    ops::DEQUANTIZE,
];
/// The side of a `where` that holds, in the dtype of the result.
pub const CHOSEN: &str = "chosen";
/// Of these, what ScalarE computes first of two, and what second.
const BY_SCALAR: [&[Target]; 2] = [
    &[ops::MUL, ops::MUL_SCALAR, ops::DEQUANTIZE],
    &[ops::ADD, ops::ADD_SCALAR],
];

/// Whether an op can be one of two that `tensor_scalar` computes, which it does in float32.
pub fn goes_in_pairs(module: &Module, id: OpId) -> bool {
    let op = &module[id];
    let is_float = width(&dtype(&module[op.results[0]].typ).0).is_some();
    IN_PAIRS.contains(&op.target) && is_float && !has_factor(op)
}

/// Whether a sum takes one of its operands times a number.
pub fn has_factor(op: &Operation) -> bool {
    let is_sum = [ops::ADD, ops::SUB].contains(&op.target);
    let factor = op.arg::<&Arg>("alpha").ok().filter(|_| is_sum);
    factor.is_some_and(|own| !matches!(own, Arg::Int(1)) && *own != Arg::Float(1.))
}

/// Two ops of a pass that one instruction computes.
#[derive(Clone, Debug)]
pub struct Pair {
    pub first: usize,
    pub second: usize,
    /// The casts between the two, which nothing rounds.
    pub casts: Vec<usize>,
    /// By op, which operand is the tile.
    pub data: [usize; 2],
}

/// An operand of one value a row, by its place.
const VALUES: [&str; 4] = ["value_0", "value_1", "value_2", "value_3"];

fn pointwise(op: Target) -> Option<Pointwise> {
    const NONE: &[Own] = &[];
    let (vector, scalar, own) = match op {
        ops::CAST => (0, 0, NONE),
        ops::EXP
        | ops::LOG
        | ops::SQRT
        | ops::RSQRT
        | ops::SIGMOID
        | ops::SILU
        | ops::GELU
        | ops::TANH
        | ops::RELU
        | ops::SOFTPLUS => (0, 1, NONE),
        // The reciprocal, then the multiply. To FP8, that and the clamp.
        ops::DIV => (2, 0, RECIPROCAL),
        ops::QUANTIZE => (2, 0, SCALED),
        // They come into one turn first.
        ops::SIN | ops::COS => (5, 1, ANGLE),
        ops::WHERE | ops::WHERE_SCALAR | ops::WHERE_SCALAR_SELF | ops::WHERE_SCALAR_OTHER => {
            (2, 0, NONE)
        }
        ops::ADD
        | ops::ADD_SCALAR
        | ops::SUB
        | ops::SUB_SCALAR
        | ops::RSUB_SCALAR
        | ops::MUL
        | ops::MUL_SCALAR
        | ops::DIV_SCALAR
        | ops::DIV_SCALAR_MODE
        | ops::NEG
        | ops::ABS
        | ops::RECIPROCAL
        | ops::POW_SCALAR
        | ops::DEQUANTIZE
        | ops::CLAMP
        | ops::HARDTANH
        | ops::MAXIMUM
        | ops::MINIMUM
        | ops::BITWISE_AND
        | ops::BITWISE_OR
        | ops::BITWISE_NOT
        | ops::LOGICAL_AND
        | ops::LOGICAL_OR
        | ops::LOGICAL_NOT
        | ops::EQ
        | ops::EQ_SCALAR
        | ops::NE
        | ops::NE_SCALAR
        | ops::LT
        | ops::LT_SCALAR
        | ops::LE
        | ops::LE_SCALAR
        | ops::GT
        | ops::GT_SCALAR
        | ops::GE
        | ops::GE_SCALAR => (1, 0, NONE),
        _ => return None,
    };
    Some(Pointwise {
        vector,
        scalar,
        own,
    })
}

pub fn is_pointwise(op: Target) -> bool {
    pointwise(op).is_some()
}

/// Whether an op can write its result over an operand of its shape: if it reads each element
/// for the last time as it writes the one in its place.
pub fn writes_over(op: Target) -> bool {
    match op {
        ops::RMS_NORM | ops::LAYER_NORM | ops::GROUP_NORM => true,
        ops::SOFTMAX | ops::LOG_SOFTMAX_ => true,
        _ if op == targets().rms_norm => true,
        // Theirs is written once for each side.
        ops::WHERE | ops::WHERE_SCALAR | ops::WHERE_SCALAR_SELF | ops::WHERE_SCALAR_OTHER => false,
        _ => is_pointwise(op),
    }
}

/// Whether an op gives floats.
pub fn gives_float(module: &Module, id: OpId) -> bool {
    width(&dtype(&module[module[id].results[0]].typ).0).is_some()
}

/// Whether the first operand of an op is one of the floats of PyTorch.
pub fn reads_float(module: &Module, id: OpId) -> bool {
    let read = module[id].all_input_values()[0];
    width(&dtype(&module[read].typ).0).is_some()
}

/// Whether a dtype, by its name, has whole numbers; a bool is none.
pub fn is_integer(dtype: &str) -> bool {
    dtype.starts_with("int") || dtype.starts_with("uint")
}

/// Whether an op of a pass only says how a value is seen.
pub fn is_move(module: &Module, id: OpId) -> bool {
    module[id].target != ops::PAD && matches!(module.move_of(&module[id]), Ok(Some(_)))
}

/// Whether the core computes an op. Any other runs on the host.
pub fn is_computed(op: Target) -> bool {
    const OTHERS: [Target; 19] = [
        // Depthwise ones.
        ops::CONV2D,
        ops::CONV1D,
        ops::SOFTMAX,
        ops::LOG_SOFTMAX_,
        ops::LAYER_NORM,
        ops::RMS_NORM,
        ops::GROUP_NORM,
        ops::SUM,
        ops::MEAN,
        ops::AMAX,
        ops::AMIN,
        ops::ANY,
        ops::TOPK,
        ops::PAD,
        ops::MAX_POOL2D,
        ops::ADAPTIVE_AVG_POOL2D,
        ops::ADAPTIVE_AVG_POOL2D_,
        ops::EMBEDDING,
        ops::INDEX,
    ];
    let own = targets();
    is_pointwise(op) || OTHERS.contains(&op) || [own.matmul, own.conv2d, own.rms_norm].contains(&op)
}

/// What a pass of a kernel comes to, whose buffers all have their layouts.
pub fn of(
    kernel: &Kernel<'_>,
    plan: &Plan,
    pass: &Pass,
    hardware: &Hardware,
) -> Result<Work, Refusal> {
    let written = pass.writes.first().map(|write| &plan.buffers[write.into]);
    let written = written.filter(|buffer| buffer.layout.is_some());
    let mut table = Table {
        kernel,
        plan,
        pass,
        hardware,
        written: written.ok_or_else(|| Refusal::invalid("a pass that writes no tile"))?,
        work: Work::default(),
    };
    table.fill()?;
    Ok(table.work)
}

/// So many elements in pieces, as how often and how many: the whole ones and the rest.
fn in_pieces(elements: i64, piece: i64) -> [(i64, i64); 2] {
    let rest = elements % piece;
    [(elements / piece, piece), (rest.min(1), rest)]
}

/// The instructions of one pass while they are listed.
struct Table<'a> {
    kernel: &'a Kernel<'a>,
    plan: &'a Plan,
    pass: &'a Pass,
    hardware: &'a Hardware,
    /// The tile that the pass writes.
    written: &'a Buffer,
    work: Work,
}

impl<'a> Table<'a> {
    fn fill(&mut self) -> Result<(), Refusal> {
        let module = self.kernel.module;
        let matrix_op = self.kernel.matrix_op.as_ref().map(|matrix_op| matrix_op.op);
        self.work.leaves_by_scalar = self.has_matrix() && self.leaves_by_scalar();
        self.work.pairs = self.pairs();
        let mut slices = None;
        for (nth, op) in self.pass.ops.iter().enumerate() {
            if op.placed == Placed::Transpose {
                let into = self.plan.buffers[self.pass.writes[0].into].stored_as;
                let swap = Swap::of_tile(&self.sizes(op.operands[0]), into);
                self.work.own.extend(swap.numbers());
                self.work.swap = Some(swap);
                continue;
            }
            let Some(id) = op.what.op().filter(|&id| !is_move(self.kernel.module, id)) else {
                continue;
            };
            if Some(id) == matrix_op {
                slices = Some(self.multiply(op, id)?);
            } else if let Some(own) = pointwise(module[id].target) {
                self.pointwise(nth, id, own, slices.as_ref())?;
            } else {
                self.whole_rows(op, id)?;
            }
        }
        if let Some(slices) = slices {
            self.leave_psum(&slices)?;
        } else if self.work.instructions.is_empty()
            && self.work.swap.is_none()
            && !self.work.is_gather
        {
            // Nothing but casts and views: it copies one tensor.
            let last = self.pass.ops.last().map(|op| &op.sizes[..]);
            let (blocks, row) = self.extent(last.unwrap_or_default());
            let rate = Rate::of_one(self.most_read(), self.most_written());
            self.work.vector(blocks, row, rate);
        }
        Ok(())
    }

    fn pointwise(
        &mut self,
        nth: usize,
        id: OpId,
        own: Pointwise,
        slices: Option<&Slices>,
    ) -> Result<(), Refusal> {
        let op = &self.pass.ops[nth];
        // A divide by a number or by one value a row is a multiply; a select takes either for one
        // side.
        let is_number = |operand: Operand| self.is_number(operand);
        let target = self.kernel.module[id].target;
        let is_one = |operand| is_number(operand) || self.is_value(operand);
        let all = match slices {
            Some(slices) => slices.of(&op.sizes, &self.part_read(op, slices))?,
            None => vec![self.extent(&op.sizes)],
        };
        let is_column = all.iter().all(|&(_, elements)| elements == 1);
        let own = match target {
            // Both sides are tiles or numbers then.
            target if SELECTS.contains(&target) && is_column => own,
            target if SELECTS.contains(&target) => {
                let sides = op.operands[1..].iter();
                let columns = sides.clone().filter(|&&side| self.is_value(side)).count();
                if columns > 1 || columns == 1 && !gives_float(self.kernel.module, id) {
                    let why = "a where of integers, or of two operands, of one value a row";
                    return Err(Refusal::unbuilt(why));
                }
                match sides.filter(|&&side| !is_one(side)).count() {
                    1 if gives_float(self.kernel.module, id) => Pointwise { vector: 1, ..own },
                    _ => own,
                }
            }
            ops::DIV if is_one(op.operands[1]) || self.one_row(op.operands[1], slices) => {
                Pointwise {
                    vector: 1,
                    scalar: 0,
                    own: &[],
                }
            }
            _ => own,
        };
        for (times, elements) in all {
            self.on_columns(nth, id, own, slices, times, elements);
        }
        Ok(())
    }

    /// The part that an op of a pair has in its instruction: the second one brings it.
    fn in_pair(
        &mut self,
        pair: &Pair,
        nth: usize,
        slices: Option<&Slices>,
        times: i64,
        elements: i64,
    ) {
        let [first, second] = [pair.first, pair.second].map(|nth| &self.pass.ops[nth]);
        let op = &self.pass.ops[nth];
        // The operands beside the tile, by their place in the instruction.
        let (data, place) = match nth == pair.first {
            true => (pair.data[0], 1),
            false => (pair.data[1], first.operands.len().min(2)),
        };
        let beside = op.operands.get(1 - data).copied();
        if let Some(operand) = beside.filter(|&own| self.is_other_value(own)) {
            let rows = op.sizes.iter().product::<i64>() / elements;
            match slices {
                None => self.take_value(operand, VALUES[place], times, rows),
                Some(_) => {
                    self.work.vector(times, 1, Rate::Widening);
                    self.hold(Own::new(VALUES[place], 1));
                }
            }
        }
        if nth == pair.first {
            return;
        }
        if self.work.leaves_by_scalar && self.reads_sums(first) {
            return self.work.scalar(times, elements);
        }
        let beside = [(first, pair.data[0]), (second, pair.data[1])];
        let beside = beside
            .iter()
            .filter_map(|(op, data)| op.operands.get(1 - data));
        let columns = beside.filter(|&&own| self.is_value(own)).count() as i64;
        let from = first.operands[pair.data[0]];
        let rate = match self.reads_sums(first) && !self.stores_sums() {
            true => Rate::Single,
            false => Rate::of_one(self.bits_of(from), self.bits_made(second)),
        };
        self.work.vector_by(columns, times, elements, rate);
    }

    fn has_matrix(&self) -> bool {
        let matrix_op = self.kernel.matrix_op.as_ref().map(|matrix_op| matrix_op.op);
        let mut ops = self.pass.ops.iter();
        ops.any(|op| matrix_op.is_some() && op.what.op() == matrix_op)
    }

    /// The ops of the pass that one instruction computes two of, from the first one on.
    fn pairs(&self) -> Vec<Pair> {
        let mut pairs: Vec<Pair> = vec![];
        for first in 0..self.pass.ops.len() {
            if pairs.iter().all(|pair| pair.second != first) {
                pairs.extend(self.pair_of(first));
            }
        }
        pairs
    }

    fn pair_of(&self, first: usize) -> Option<Pair> {
        let ops = &self.pass.ops;
        let made = |op: usize| Operand::Made {
            op: op as u8,
            result: 0,
        };
        let from = self.data_of(&ops[first])?;
        let (mut last, mut casts) = (first, vec![]);
        let second = loop {
            if self
                .pass
                .writes
                .iter()
                .any(|write| write.what == made(last))
            {
                return None;
            }
            let reads = |op: &PassOp| op.operands.iter().any(|&own| own == made(last));
            let mut readers = (0..ops.len()).filter(|&nth| reads(&ops[nth]));
            let (Some(reader), None) = (readers.next(), readers.next()) else {
                return None;
            };
            let target = self.kernel.module[ops[reader].what.op()?].target;
            if target != ops::CAST {
                break reader;
            }
            casts.push(reader);
            last = reader;
        };
        let into = self.data_of(&ops[second])?;
        let target = |nth: usize| ops[nth].what.op().map(|id| self.kernel.module[id].target);
        let is_leaving = self.work.leaves_by_scalar && self.reads_sums(&ops[first]);
        // ScalarE has only numbers beside a tile, and an `add` behind a `multiply`.
        let goes_by_scalar = BY_SCALAR[0].contains(&target(first)?)
            && BY_SCALAR[1].contains(&target(second)?)
            && self.is_scale(&ops[second]);
        let is_built = !is_leaving || goes_by_scalar;
        let is_same =
            ops[second].operands[into] == made(last) && ops[second].sizes == ops[first].sizes;
        (is_built && is_same).then_some(Pair {
            first,
            second,
            casts,
            data: [from, into],
        })
    }

    /// Which operand of an op is its tile, if it can be one of a pair in this layout.
    fn data_of(&self, op: &PassOp) -> Option<usize> {
        let id = op.what.op()?;
        let elements = |sizes: &[i64]| sizes.iter().product::<i64>();
        let is_smaller = |own: Operand| elements(&self.sizes(own)) < elements(&op.sizes);
        let is_beside = |own: Operand| self.is_number(own) || self.is_value(own) && is_smaller(own);
        let mut tiles = (0..op.operands.len()).filter(|&nth| !is_beside(op.operands[nth]));
        let (data, None) = (tiles.next()?, tiles.next()) else {
            return None;
        };
        goes_in_pairs(self.kernel.module, id).then_some(data)
    }

    fn is_number(&self, operand: Operand) -> bool {
        matches!(self.read(operand), Some(Held::Input(_)))
    }

    /// The same `times` over, on so many elements of each partition.
    fn on_columns(
        &mut self,
        nth: usize,
        id: OpId,
        own: Pointwise,
        slices: Option<&Slices>,
        times: i64,
        elements: i64,
    ) {
        let op = &self.pass.ops[nth];
        let mut pairs = self.work.pairs.iter();
        let pair = pairs.find(|pair| [pair.first, pair.second].contains(&nth));
        if let Some(pair) = pair.cloned() {
            return self.in_pair(&pair, nth, slices, times, elements);
        }
        let target = self.kernel.module[id].target;
        // One value a row is read in float32: any other is copied into an own tile, and of a
        // divisor the reciprocal. That of a divisor with a single row is taken once too. The
        // condition of a select is read where it lies.
        let rows = op.sizes.iter().product::<i64>() / elements;
        for (&operand, name) in op.operands.iter().zip(VALUES) {
            let is_divisor = target == ops::DIV && name == VALUES[1];
            let is_condition = SELECTS.contains(&target) && name == VALUES[0];
            let is_taken = match is_divisor {
                true => self.is_value(operand) || self.one_row(operand, slices),
                false => elements > 1 && !is_condition && self.is_other_value(operand),
            };
            let name = if is_divisor { RECIPROCAL[0].name } else { name };
            match is_taken {
                true if slices.is_none() => self.take_value(operand, name, times, rows),
                // For each slice apart.
                true => {
                    let rate = if is_divisor {
                        Rate::Reciprocal
                    } else {
                        Rate::Widening
                    };
                    self.work.vector(times, 1, rate);
                    self.hold(Own::new(name, 1));
                }
                false => {}
            }
        }
        if slices.is_none() && self.is_number_copied(id, elements) {
            self.work.vector(times, 1, Rate::Set);
            // Of the tile that it is copied into, which can have a cast of the result.
            let is_float = match self.stored_as(op) {
                Some(into) => width(into.name()).is_some(),
                None => gives_float(self.kernel.module, id),
            };
            let own = match self.bits_made(op) {
                _ if !is_float => Own::of_integers("number", 1),
                32 => Own::new("number", 1),
                _ => Own {
                    dtype: BFLOAT16,
                    ..Own::new("number", 1)
                },
            };
            self.hold(own);
        }
        if let Some(dtype) = self.converted_side(op, id, elements) {
            self.work.vector(times, elements, Rate::Single);
            self.hold(Own {
                dtype,
                ..Own::new(CHOSEN, elements)
            });
        }
        let (rate, columns) = self.rate_of(op, target, elements);
        // An own tile holds a part of a long row.
        let held = match own.own.is_empty() || slices.is_some() {
            true => elements,
            false => ceil(elements, ceil(elements, OWN_COLUMNS)),
        };
        for (count, elements) in in_pieces(elements, held) {
            let times = times * count;
            match target {
                ops::QUANTIZE => {
                    // The quotient is BF16.
                    self.work.vector_by(columns, times, elements, rate);
                    self.work.vector(times, elements, Rate::Double);
                }
                // By a tensor.
                ops::DIV if own.vector == 2 => {
                    self.work.vector(times, elements, Rate::Reciprocal);
                    self.work.vector(times, elements, Rate::Single);
                }
                ops::RECIPROCAL => self.work.vector(times, elements, Rate::Reciprocal),
                ops::SIN | ops::COS => {
                    // The angle, and in turns; less whole turns; whether that is past half of
                    // one, and less that.
                    self.work.vector(times, elements, rate);
                    self.work.vector(2 * times, elements, Rate::Double);
                    self.work.vector(2 * times, elements, Rate::Single);
                }
                _ if self.work.leaves_by_scalar && self.reads_sums(op) => {
                    self.work.scalar(times, elements);
                }
                target if SELECTS.contains(&target) && own.vector == 2 => {
                    // One side in the whole tile, then the other where it is chosen.
                    let side = op.operands.last().copied().unwrap_or_default();
                    let is_column = self.takes_select(id, elements) && self.is_value(side);
                    let is_tile = [ops::WHERE, ops::WHERE_SCALAR_SELF].contains(&target)
                        && !self.is_number(side)
                        && !is_column;
                    let first = match is_tile {
                        true => Rate::of_one(self.bits_of(side), self.bits_made(op)),
                        false => Rate::Set,
                    };
                    self.work.vector(times, elements, first);
                    // A predicated copy, but for a select of two numbers.
                    let is_copied = is_tile || !self.takes_select(id, elements);
                    let rate = if is_copied { Rate::Single } else { rate };
                    self.work.vector(times, elements, rate);
                }
                _ => {
                    let times = times * own.vector;
                    self.work.vector_by(columns, times, elements, rate);
                }
            }
            self.work.scalar(times * own.scalar, elements);
        }
        for &own in own.own {
            self.hold(Own {
                columns: held,
                ..own
            });
        }
    }

    /// Adds an own tile, or widens the one of its name: what rides reads them one op after the
    /// other.
    fn hold(&mut self, own: Own) {
        let mut others = self.work.own.iter_mut();
        match others.find(|other| other.name == own.name) {
            Some(other) => other.columns = other.columns.max(own.columns),
            None => self.work.own.push(own),
        }
    }

    /// Adds what brings an operand of one value a row into an own tile: for all blocks of 128
    /// rows at once, if the operand has a value for each of so many rows of the op. The same
    /// for a divisor of one row.
    fn take_value(&mut self, operand: Operand, name: &'static str, blocks: i64, rows: i64) {
        let elements = match self.read(operand) {
            Some(Held::Tile(buffer, _)) => self.plan.buffers[buffer].elements(),
            _ => 1,
        };
        let (times, columns) = match self.is_value(operand) {
            true if elements == rows => (1, blocks),
            true => (blocks, 1),
            false => (1, elements),
        };
        let rate = match name == RECIPROCAL[0].name {
            true => Rate::Reciprocal,
            false => Rate::of_one(self.bits_of(operand), 32),
        };
        self.work.vector(times, columns, rate);
        self.hold(Own::new(name, blocks.max(columns)));
    }

    /// Adds the instructions of an op that needs whole rows.
    fn whole_rows(&mut self, op: &PassOp, id: OpId) -> Result<(), Refusal> {
        let own = &self.kernel.module[id];
        let (blocks, row) = self.extent(&op.sizes);
        let read = self.sizes(op.operands[0]);
        let last = read.last().copied().unwrap_or(1);
        let (from, into) = (self.bits_of(op.operands[0]), self.most_written());
        let work = &mut self.work;
        match own.target {
            ops::SOFTMAX | ops::LOG_SOFTMAX_ => {
                // The maximum, exp with its sum, the reciprocal or logarithm of that, the
                // scale.
                work.vector(blocks, row, Rate::Single);
                work.scalar(blocks, row);
                if own.target == ops::LOG_SOFTMAX_ {
                    work.scalar(blocks, 1);
                    work.vector_by(2, blocks, row, Rate::of_one(from, into));
                } else {
                    work.vector(blocks, 1, Rate::Reciprocal);
                    work.vector_by(1, blocks, row, Rate::of_one(32, into));
                }
                work.own.extend([
                    Own::new("maximum", 1),
                    Own::new("sum", 1),
                    Own::new("exponentials", row),
                ]);
            }
            ops::LAYER_NORM => {
                self.root_of_moments(blocks, row);
                match op.operands.len() {
                    // Less the mean, by the factor; then by the weight.
                    1 | 2 => {
                        let rate = Rate::of_one(from, into);
                        self.work.vector_by(2, blocks, row, rate);
                        if let Some(&weight) = op.operands.get(1) {
                            let bits = [into, self.bits_of(weight), into];
                            self.work.vector(blocks, row, Rate::of_two(bits));
                        }
                    }
                    // The weight and the shift beside them.
                    _ => self.work.vector_by(1, 2 * blocks, row, Rate::Single),
                }
            }
            ops::RMS_NORM if matches!(self.written.layout, Some(Layout::Cut { .. })) => {
                // Squares and their sum, the sum over the partitions, the root of the mean, the
                // scale: each waits for the one before.
                work.scalar(1, row);
                work.tensor(1, 1, self.hardware.fp32_matmul_rate);
                work.scalar(1, 1);
                match op.operands.len() {
                    1 => work.vector_by(1, 1, row, Rate::of_one(from, into)),
                    _ => work.vector_by(1, 1, row, Rate::Single),
                }
                work.own.extend([
                    Own::new("squares", row),
                    Own::new("sum", 1),
                    Own::new("factor", 1),
                    Own::once("ones", self.hardware.partitions),
                    Own::in_psum("sums", 1, 1),
                ]);
                work.is_sequential = true;
            }
            target if target == targets().rms_norm => self.norm_down(op)?,
            ops::RMS_NORM => {
                self.root_of_moments(blocks, row);
                // The mean of the squares from the moments.
                self.work.vector_by(1, blocks, 1, Rate::Single);
                let rate = match op.operands.len() {
                    1 => Rate::of_one(from, into),
                    _ => Rate::Single,
                };
                self.work.vector_by(1, blocks, row, rate);
            }
            ops::GROUP_NORM if blocks > 1 => {
                return Err(Refusal::limit(
                    "a group norm of more channels than partitions",
                ));
            }
            ops::GROUP_NORM => {
                // The moments of each channel and the mean of its squares; the mean of both over
                // its group; from these the variance, at least 0, its root, and what scales and
                // shifts the channel at once.
                self.moments(blocks, row);
                let work = &mut self.work;
                work.vector_by(1, blocks, 1, Rate::Single);
                work.tensor(blocks, 2, self.hardware.fp32_matmul_rate);
                work.vector(blocks, 2, Rate::Single);
                work.vector_by(1, 2 * blocks, 1, Rate::Single);
                work.scalar(blocks, 1);
                let weights = op.operands.len() as i64 - 1;
                work.vector_by(1, weights * blocks, 1, Rate::Single);
                // By two values a row.
                work.vector_by(2, blocks, row, Rate::of_one(from, into));
                work.own.extend([
                    Own::new("factor", 1),
                    Own::once("groups", self.hardware.partitions),
                    Own::in_psum("sums", 2, 1),
                ]);
            }
            ops::SUM | ops::MEAN | ops::AMAX | ops::AMIN | ops::ANY => {
                self.fold(op, id, &read)?;
            }
            ops::MAX_POOL2D => {
                let taps = self.kernel.module.taps(id).map_err(invalid)?;
                let taps: i64 = taps.map_or(1, |taps| taps.size.iter().product());
                // The first one takes two taps.
                let rate = Rate::of_two([from, from, into]);
                work.vector(blocks * (taps - 1).max(1), row, rate);
            }
            ops::ADAPTIVE_AVG_POOL2D | ops::ADAPTIVE_AVG_POOL2D_ => {
                // The sum of a map, and its scale.
                let map = read[read.len() - 2..].iter().product();
                work.vector(blocks, map, Rate::Single);
                work.vector(blocks, row, Rate::of_one(32, into));
                work.own.push(Own::new("sum", 1));
            }
            ops::TOPK => {
                // A copy; then the next values of a row, which are taken out of it.
                let count: i64 = own.arg("k").map_err(invalid)?;
                let rows = read.iter().product::<i64>() / last;
                let blocks = ceil(rows, self.hardware.partitions);
                work.vector(blocks, last, Rate::of_one(from, 32));
                if last < FOUND_AT_ONCE {
                    // It takes no fewer: the lowest number stands behind them.
                    work.vector(blocks, FOUND_AT_ONCE - last, Rate::Set);
                }
                let last = last.max(FOUND_AT_ONCE);
                let times = 2 * blocks * ceil(count, FOUND_AT_ONCE);
                work.vector(times, last, Rate::Single);
                work.own.push(Own::new("scores", last));
                // Of the last ones it finds too many; and it needs the values, wanted or not.
                let rest = count % FOUND_AT_ONCE;
                let wanted = |nth: u8| {
                    let mut ops = self.pass.ops.iter();
                    let at = ops.position(|other| std::ptr::eq(other, op));
                    let read = self.pass.ops.iter().flat_map(|op| op.operands.iter());
                    let mut all = read.chain(self.pass.writes.iter().map(|write| &write.what));
                    all.any(|&own| match own {
                        Operand::Made { op, result } => {
                            Some(usize::from(op)) == at && result == nth
                        }
                        _ => false,
                    })
                };
                let tiles = [
                    (wanted(0), Own::new("values", FOUND_AT_ONCE)),
                    (
                        wanted(1),
                        Own {
                            dtype: UINT32,
                            ..Own::new("positions", FOUND_AT_ONCE)
                        },
                    ),
                ];
                for (nth, (is_wanted, own)) in tiles.into_iter().enumerate() {
                    if is_wanted && rest > 0 {
                        work.vector(blocks, rest, Rate::Double);
                    }
                    if rest > 0 && is_wanted || nth == 0 && !is_wanted {
                        work.own.push(own);
                    }
                }
            }
            ops::EMBEDDING => work.is_gather = true,
            ops::INDEX => {
                // Negative positions count from the end: a compare, and a sum with as often
                // the rows of the table.
                work.is_gather = true;
                work.vector(blocks, 1, Rate::Double);
                work.vector(blocks, 1, Rate::Single);
                if let Some(Held::Tile(positions, _)) = self.read(op.operands[1]) {
                    self.work.own.push(Own {
                        slots: 1,
                        dtype: self.plan.buffers[positions].stored_as,
                        ..Own::new("places", 1)
                    });
                }
            }
            ops::PAD => {
                // Sets the tile, then copies the value into it.
                work.vector(blocks, row, Rate::Set);
                let (blocks, _) = self.extent(&read);
                self.work.vector(blocks, last, Rate::of_one(from, into));
            }
            // Depthwise: any other conv is a matrix op.
            ops::CONV1D | ops::CONV2D => self.depthwise(op, own, blocks)?,
            _ => {
                let Operation { name, target, .. } = own;
                return Err(Refusal::unbuilt(format!(
                    "the instructions of {name} ({target})"
                )));
            }
        }
        Ok(())
    }

    /// Adds the moments of each row, and their root.
    fn root_of_moments(&mut self, blocks: i64, row: i64) {
        self.moments(blocks, row);
        self.work.scalar(blocks, 1);
        self.work.own.push(Own::new("factor", 1));
    }

    /// Adds the mean and the variance of each row: by 512 columns, then together.
    fn moments(&mut self, blocks: i64, row: i64) {
        let columns = self.hardware.bank_columns();
        for (count, elements) in in_pieces(row, columns) {
            self.work.vector(blocks * count, elements, Rate::Single);
        }
        let statistics = 6 * ceil(row, columns);
        self.work.vector(blocks, statistics, Rate::Aggregate);
        self.work
            .own
            .extend([Own::new("statistics", statistics), Own::new("moments", 2)]);
    }

    /// Adds an RMS norm down the partitions of `[.., features, columns]`: for as many
    /// columns as a bank holds the squares, their sum by ones, and the root of the mean;
    /// then the scale of each 128 rows.
    fn norm_down(&mut self, op: &PassOp) -> Result<(), Refusal> {
        let (partitions, sizes) = (self.hardware.partitions, &op.sizes);
        let features = sizes[sizes.len() - 2];
        let columns = sizes[sizes.len() - 1];
        let matrices: i64 = sizes[..sizes.len() - 2].iter().product();
        if matrices > 1 && features % partitions != 0 {
            return Err(Refusal::limit("matrices of no whole 128 rows in one tile"));
        }
        let blocks = ceil(features, partitions);
        for &weight in &op.operands[1..] {
            if self.is_other_value(weight) {
                self.take_value(weight, VALUES[1], blocks, features);
            }
        }
        let width = columns.min(self.hardware.bank_columns());
        for (pieces, columns) in in_pieces(columns, width) {
            let pieces = pieces * matrices;
            for (count, blocks) in in_pieces(blocks, SQUARED_BLOCKS) {
                self.work.scalar(pieces * count, columns * blocks);
            }
            let rate = self.hardware.fp32_matmul_rate;
            self.work.tensor(pieces * blocks, columns, rate);
            self.work.scalar(pieces, columns);
            // By the factor of its column, and the weight of its row.
            let weights = op.operands.len() as i64 - 1;
            let times = pieces * blocks;
            self.work.vector_by(weights, times, columns, Rate::Single);
        }
        self.work.own.extend([
            Own::new("squares", blocks.min(SQUARED_BLOCKS) * width),
            Own::new("factor", width),
            Own::once("ones", partitions),
            Own::in_psum("sums", width, TURNS),
        ]);
        Ok(())
    }

    /// Adds a depthwise conv: for each 128 channels and tap a matmul by a diagonal matrix of
    /// the weights, which is made on chip. The bias is added as the sums leave PSUM.
    fn depthwise(&mut self, op: &PassOp, conv: &Operation, blocks: i64) -> Result<(), Refusal> {
        let block = self.hardware.partitions;
        let weight = self.kernel.module.shape(conv.all_input_values()[1]);
        let taps: i64 = weight[2..].iter().product();
        let map = &op.sizes[2..];
        let positions: i64 = map.iter().product();
        // Whole rows of the map, or parts of the only one.
        let bank = self.hardware.bank_columns();
        let columns = match map[map.len() - 1] {
            row if row <= bank => bank / row * row,
            row if row == positions => bank,
            _ => return Err(Refusal::limit("a row of an image that no bank holds")),
        };
        let columns = columns.min(positions);
        let bits = [16, self.bits_of(op.operands[1]), 16];
        self.work.vector(blocks, block * taps, Rate::of_two(bits));
        for (pieces, columns) in in_pieces(positions, columns) {
            self.work.tensor(blocks * pieces * taps, columns, 1.);
            let biases = op.operands.len() as i64 - 2;
            let times = blocks * pieces;
            self.work.vector_by(biases, times, columns, Rate::Single);
        }
        for (&operand, name) in op.operands.iter().zip(VALUES).skip(2) {
            if self.is_other_value(operand) {
                self.take_value(operand, name, blocks, op.sizes[1]);
            }
        }
        let of_weights = |name, columns| Own {
            dtype: BFLOAT16,
            ..Own::once(name, columns)
        };
        self.work.own.extend([
            of_weights("matrices", block * taps),
            of_weights("diagonal", block),
            Own::in_psum("sums", columns, TURNS),
        ]);
        Ok(())
    }

    /// Adds a sum, a mean, a maximum or a minimum of an operand of these sizes.
    fn fold(&mut self, op: &PassOp, id: OpId, sizes: &[i64]) -> Result<(), Refusal> {
        let (from, into) = (self.bits_of(op.operands[0]), self.most_written());
        let is_wide = from == 32 || into == 32;
        let module = self.kernel.module;
        let (elements, held) = match self.read(op.operands[0]) {
            Some(Held::Tile(buffer, None)) => {
                let buffer = &self.plan.buffers[buffer];
                (buffer.elements(), row_elements(buffer))
            }
            // A window can have a part of each row.
            Some(Held::Tile(buffer, Some(part))) => {
                let along = row_dims(&self.plan.buffers[buffer]);
                let row = part.count[part.count.len() - along..].iter().product();
                (part.count.iter().product(), row)
            }
            _ => return Err(Refusal::unbuilt("a fold of a value of one element")),
        };
        let holds_floats = match self.read(op.operands[0]) {
            Some(Held::Tile(buffer, _)) => {
                let dtype = self.plan.buffers[buffer].stored_as;
                dtype.name() != "bool" && !is_integer(dtype.name())
            }
            _ => true,
        };
        let fold = module.fold_of(id).map_err(invalid)?;
        let folded = fold.map_or(vec![], |fold| fold.dims);
        // Along the partitions and along a row, how much is folded and how much is kept.
        let (mut across, mut along) = ([1, 1], [1, 1]);
        let mut inside = 1;
        for (dim, &size) in sizes.iter().enumerate().rev() {
            let side = if inside < held {
                &mut along
            } else {
                &mut across
            };
            let is_kept = !folded.contains(&dim);
            if inside < held && is_kept && size > 1 && side[0] > 1 {
                // An instruction folds one run for each value that is kept beside it.
                return Err(Refusal::unbuilt("a fold of several runs of a row"));
            }
            side[usize::from(is_kept)] *= size;
            inside *= size;
        }
        let [folded, kept] = along;
        let work = &mut self.work;
        let is_mean = module[id].target == ops::MEAN;
        let is_sum = is_mean || module[id].target == ops::SUM;
        match across {
            [1, rows] => {
                let blocks = ceil(rows, self.hardware.partitions);
                // A sum of more than two steps, and that of a mean, rounds once.
                let is_held = is_mean || (is_sum && kept > 1 && folded > 2);
                let sum = if is_held { 32 } else { into };
                match kept {
                    1 => work.vector(blocks, folded, Rate::Single),
                    // One for each step of the dim that is folded, over all behind it; the
                    // first takes two.
                    _ => {
                        work.vector(blocks, kept, Rate::of_two([from, from, sum]));
                        let others = blocks * (folded - 2).max(0);
                        work.vector(others, kept, Rate::of_two([sum, from, sum]));
                    }
                }
                if is_mean {
                    // The scale.
                    work.vector(blocks, kept, Rate::of_one(32, into));
                }
                if is_held {
                    work.own.push(Own::new("sum", kept));
                }
            }
            [rows, 1] if rows * held > elements || kept > held => {
                return Err(Refusal::unbuilt(
                    "a sum of all rows that repeats some elements",
                ));
            }
            [rows, 1] if folded == 1 && is_sum => {
                // By a column of ones, for as many columns as a bank holds; then a copy, or
                // the scale of a mean.
                let blocks = ceil(rows, self.hardware.partitions);
                let columns = kept.min(self.hardware.bank_columns());
                let rate = if is_wide {
                    self.hardware.fp32_matmul_rate
                } else {
                    1.
                };
                for (pieces, columns) in in_pieces(kept, columns) {
                    work.tensor(pieces * blocks, columns, rate);
                    work.vector(pieces, columns, Rate::Single);
                }
                let dtype = if is_wide { FLOAT32 } else { BFLOAT16 };
                work.own.extend([
                    Own {
                        dtype,
                        ..Own::once("ones", 1)
                    },
                    Own::in_psum("sums", columns, 2),
                ]);
                if !holds_floats {
                    // TensorE reads them as floats.
                    work.vector(blocks, kept, Rate::of_one(from, bits(dtype)));
                    work.own.push(Own {
                        dtype,
                        ..Own::new(NUMBERS, blocks * kept)
                    });
                }
            }
            _ => return Err(Refusal::limit("a fold across some rows of a tile")),
        }
        Ok(())
    }
}

/// What the ops of the pass read, and how it lies.
impl Table<'_> {
    /// How often the partitions hold rows of these sizes, and the elements of each.
    fn extent(&self, sizes: &[i64]) -> (i64, i64) {
        let elements: i64 = sizes.iter().product();
        match self.written.layout {
            Some(Layout::Cut { parts }) => (1, ceil(elements, parts)),
            Some(Layout::Rows { along, .. }) => {
                let row = match elements == self.written.elements() {
                    // The tile can have them in other dims.
                    true => row_elements(self.written),
                    false => sizes[sizes.len() - along.min(sizes.len())..]
                        .iter()
                        .product(),
                };
                (
                    ceil(elements / row.max(1), self.hardware.partitions),
                    row.max(1),
                )
            }
            Some(Layout::Sums { .. }) | None => (1, 1),
        }
    }

    /// Where an operand comes from, as it is or behind views and casts; None if the pass
    /// computes it.
    fn read(&self, operand: Operand) -> Option<Held> {
        match operand {
            Operand::Read(read) => Some(self.pass.reads[usize::from(read)].held),
            Operand::Made { op, .. } => {
                let op = &self.pass.ops[usize::from(op)];
                self.is_seen_through(op)
                    .then(|| self.read(op.operands[0]))?
            }
            Operand::None => None,
        }
    }

    /// Whether an op computes nothing: a view, a move or a cast.
    fn is_seen_through(&self, op: &PassOp) -> bool {
        match op.what {
            TileOp::Op(id) => {
                let target = self.kernel.module[id].target;
                is_move(self.kernel.module, id) || target == ops::CAST
            }
            TileOp::View(_) | TileOp::Permute(_) | TileOp::Part(_) => true,
            TileOp::Resize(..) => true,
            _ => false,
        }
    }

    fn sizes(&self, operand: Operand) -> Vec<i64> {
        match operand {
            Operand::Made { op, .. } => self.pass.ops[usize::from(op)].sizes.to_vec(),
            Operand::Read(read) => match &self.pass.reads[usize::from(read)].held {
                Held::Tile(_, Some(part)) => part.count.to_vec(),
                Held::Tile(buffer, None) => {
                    let tile = self.plan.buffers[*buffer].tile.iter();
                    tile.map(|dim| dim.size).collect()
                }
                Held::Input(_) => vec![1],
            },
            Operand::None => vec![],
        }
    }

    /// How fast the main instruction of a pointwise op runs on so many elements a row, and
    /// how many of its operands have one value a row.
    fn rate_of(&self, op: &PassOp, target: Target, elements: i64) -> (Rate, i64) {
        let (mut tiles, mut columns) = (vec![], 0);
        for (nth, &operand) in op.operands.iter().enumerate() {
            // Of a divisor the reciprocal is read, in float32.
            let is_divisor = target == ops::DIV && nth == 1;
            match operand {
                Operand::None => {}
                _ if self.is_number(operand) => {}
                _ if self.is_value(operand) && (is_divisor || elements > 1) => columns += 1,
                _ if is_divisor => tiles.push(32),
                _ => tiles.push(self.bits_of(operand)),
            }
        }
        // Behind these instructions follow others, from an own tile.
        let into = match target {
            ops::QUANTIZE => 16,
            ops::SIN | ops::COS => 32,
            _ => self.bits_made(op),
        };
        let rate = match tiles[..] {
            // What also goes to a tile is read there.
            _ if self.reads_sums(op) && !self.stores_sums() => Rate::Single,
            // No profile has a select: as fast as two tiles.
            _ if SELECTS.contains(&target) => match tiles.contains(&32) {
                true => Rate::Single,
                false => Rate::Double,
            },
            [one] if target == ops::POW_SCALAR => Rate::of_two([one, one, into]),
            [one] => Rate::of_one(one, into),
            [one, other] if !self.has_factor(op) => Rate::of_two([one, other, into]),
            _ => Rate::Single,
        };
        (rate, columns)
    }

    /// Whether a sum takes one of its operands times a number.
    fn has_factor(&self, op: &PassOp) -> bool {
        let own = op.what.op().map(|id| &self.kernel.module[id]);
        own.is_some_and(has_factor)
    }

    /// The bits of an operand's elements where the op reads them: those of its tile, or of
    /// the own tile between two ops, which is float32.
    fn bits_of(&self, operand: Operand) -> i64 {
        match (self.read(operand), operand) {
            (Some(Held::Tile(buffer, _)), _) => bits(self.plan.buffers[buffer].stored_as),
            (_, Operand::Made { op, .. }) => {
                let op = &self.pass.ops[usize::from(op)];
                match self.is_seen_through(op) {
                    true => self.bits_of(op.operands[0]),
                    false => self.bits_made(op),
                }
            }
            _ => 32,
        }
    }

    /// The dtype of the tile that an op's result goes to; none if it stays between ops.
    fn stored_as(&self, op: &PassOp) -> Option<Dtype> {
        let is_made_by = |mut value: Operand| loop {
            let Operand::Made { op: nth, .. } = value else {
                return false;
            };
            let own = &self.pass.ops[usize::from(nth)];
            if std::ptr::eq(own, op) {
                return true;
            }
            if !self.is_seen_through(own) {
                return false;
            }
            value = own.operands[0];
        };
        let mut writes = self.pass.writes.iter();
        let is_copied = |write: &Write| self.work.is_matrix_op && self.is_copied(write);
        let own = writes.find(|write| is_made_by(write.what) && !is_copied(write))?;
        Some(self.plan.buffers[own.into].stored_as)
    }

    /// The bits that an op writes: those of the tile that it goes to, else of an own tile.
    fn bits_made(&self, op: &PassOp) -> i64 {
        self.stored_as(op).map_or(32, bits)
    }

    /// The bits of the widest tile that the pass reads.
    fn most_read(&self) -> i64 {
        let read = self.pass.reads.iter().filter_map(|read| match read.held {
            Held::Tile(buffer, _) => Some(bits(self.plan.buffers[buffer].stored_as)),
            Held::Input(_) => None,
        });
        read.max().unwrap_or(32)
    }

    /// The same of those that it writes.
    fn most_written(&self) -> i64 {
        let written = self.pass.writes.iter();
        let written = written.map(|write| bits(self.plan.buffers[write.into].stored_as));
        written.max().unwrap_or(32)
    }

    /// Whether a `where`, on so many elements a row, can be a select: that takes no integers and,
    /// by `neuronx-cc`, no single column. Else it is a predicated copy.
    fn takes_select(&self, id: OpId, elements: i64) -> bool {
        elements > 1 && gives_float(self.kernel.module, id)
    }

    /// Whether a predicated copy brings a number: it takes what holds, from a tile.
    fn is_number_copied(&self, id: OpId, elements: i64) -> bool {
        let target = &self.kernel.module[id].target;
        [ops::WHERE_SCALAR, ops::WHERE_SCALAR_SELF].contains(target)
            && !self.takes_select(id, elements)
    }

    /// The dtype that the tile of a `where` has, if the side of it that the instruction takes
    /// from a tile has another: neither a select nor a predicated copy converts. A single
    /// column is one value a row, and copied all the same.
    fn converted_side(&self, op: &PassOp, id: OpId, elements: i64) -> Option<Dtype> {
        if !SELECTS.contains(&self.kernel.module[id].target) {
            return None;
        }
        let tile = |own: Operand| match self.read(own) {
            Some(Held::Tile(buffer, _)) if elements == 1 || !self.is_value(own) => {
                Some(&self.plan.buffers[buffer])
            }
            _ => None,
        };
        let has_yes =
            [ops::WHERE, ops::WHERE_SCALAR_OTHER].contains(&self.kernel.module[id].target);
        let yes = has_yes.then(|| tile(op.operands[1])).flatten();
        // The other side alone is copied, which converts, unless a select takes it.
        let no = op.operands.last().and_then(|&own| tile(own));
        let side = yes.or(no.filter(|_| self.takes_select(id, elements)))?;
        let into = self.stored_as(op)?;
        (side.stored_as != into).then_some(into)
    }

    /// The tile that an operand has one value a row of.
    fn value(&self, operand: Operand) -> Option<&Buffer> {
        let Some(Held::Tile(buffer, part)) = self.read(operand) else {
            return None;
        };
        let buffer = &self.plan.buffers[buffer];
        let is_rows = matches!(buffer.layout, Some(Layout::Rows { .. }));
        // Of longer rows it can be one column, and it can take some of the rows alone.
        let rows = match part {
            Some(part) => part.count[..part.count.len() - row_dims(buffer)]
                .iter()
                .product(),
            None => buffer.elements() / row_elements(buffer),
        };
        let is_one = self.sizes(operand).iter().product::<i64>() == rows;
        (is_rows && (row_elements(buffer) == 1 || is_one)).then_some(buffer)
    }

    fn is_value(&self, operand: Operand) -> bool {
        self.value(operand).is_some()
    }

    /// Whether an operand is a tile of a single row, which every partition holds.
    fn one_row(&self, operand: Operand, slices: Option<&Slices>) -> bool {
        let Some(Held::Tile(buffer, _)) = self.read(operand) else {
            return false;
        };
        let buffer = &self.plan.buffers[buffer];
        let is_rows = matches!(buffer.layout, Some(Layout::Rows { .. }));
        slices.is_none() && is_rows && row_elements(buffer) == buffer.elements()
    }

    /// Whether an operand is a tile of one value a row that is no float32.
    fn is_other_value(&self, operand: Operand) -> bool {
        let value = self.value(operand);
        value.is_some_and(|buffer| buffer.stored_as.name() != "float32")
    }
}

/// How many of the last dims of a tile in rows lie along a partition.
fn row_dims(buffer: &Buffer) -> usize {
    match buffer.layout {
        Some(Layout::Rows { along, .. }) => along,
        _ => 0,
    }
}

/// How many elements of a tile lie along a partition.
pub fn row_elements(buffer: &Buffer) -> i64 {
    if let Some(Layout::Cut { parts }) = buffer.layout {
        return buffer.elements() / parts;
    }
    let row = buffer.tile[buffer.tile.len() - row_dims(buffer)..].iter();
    row.map(|dim| dim.size).product()
}

/// The matrices whose rows and columns TensorE swaps, in blocks of 128 x 128 through PSUM.
#[derive(Clone, Copy, Debug)]
pub struct Swap {
    matrices: i64,
    /// Of the operand.
    rows: i64,
    columns: i64,
    bits: i64,
    /// TensorE would flush the 1 of a bool to 0, so it takes them as numbers of BF16.
    is_bool: bool,
}

impl Swap {
    /// The same of a tile of this dtype.
    pub fn of_tile(sizes: &[i64], dtype: Dtype) -> Self {
        match dtype.name() {
            "bool" => Self {
                is_bool: true,
                ..Self::of(sizes, 16)
            },
            _ => Self::of(sizes, bits(dtype)),
        }
    }

    /// The tile of the numbers of bools, as the operand lies.
    fn numbers(&self) -> Option<Own> {
        let blocks = self.matrices * ceil(self.rows, PARTITIONS);
        self.is_bool.then_some(Own {
            dtype: BFLOAT16,
            ..Own::new(NUMBERS, blocks * self.columns)
        })
    }

    /// The swap of the last two dims of a tile of these sizes.
    pub fn of(sizes: &[i64], bits: i64) -> Self {
        let (rows, columns) = match sizes {
            [.., rows, columns] => (*rows, *columns),
            _ => (1, sizes.iter().product()),
        };
        Self {
            matrices: sizes[..sizes.len().max(2) - 2].iter().product(),
            rows,
            columns,
            bits,
            is_bool: false,
        }
    }

    /// The blocks of 128 columns that so many bytes of a bank hold. An element of 8 bits
    /// takes 2 bytes.
    fn held(&self, room: i64, hardware: &Hardware) -> i64 {
        room / ((self.bits / 8).max(2) * hardware.partitions)
    }

    /// How many blocks one instruction copies out of PSUM: that lie along a row of the
    /// result, and of its blocks of rows.
    pub fn copied_at_once(&self, room: i64, hardware: &Hardware) -> [i64; 2] {
        let (held, along) = (
            self.held(room, hardware),
            ceil(self.rows, hardware.partitions),
        );
        [held.min(along), (held / along).max(1)]
    }

    /// Its instructions if a tile of PSUM has so many bytes.
    pub fn instructions(&self, room: i64, hardware: &Hardware) -> Vec<(i64, Instruction)> {
        let is_wide = self.bits == 32;
        let rate = if is_wide {
            hardware.fp32_transpose_rate
        } else {
            1.
        };
        let block = hardware.partitions;
        // The blocks of 128 rows of the result.
        let blocks = self.matrices * ceil(self.columns, block);
        let [along, at_once] = self.copied_at_once(room, hardware);
        let swaps = in_pieces(self.rows, block);
        let swaps =
            swaps.map(|(count, columns)| (blocks * count, Instruction::Tensor { columns, rate }));
        let mut all = swaps.to_vec();
        if self.is_bool {
            let own = Instruction::Vector {
                elements: self.columns,
                rate: Rate::of_one(8, self.bits),
                columns: 0,
            };
            all.push((self.matrices * ceil(self.rows, block), own));
        }
        for (count, blocks) in in_pieces(blocks, at_once) {
            for (pieces, columns) in in_pieces(self.rows, along * block) {
                let elements = blocks * columns;
                let own = Instruction::Vector {
                    elements,
                    // Float32 out of PSUM.
                    rate: if is_wide { Rate::Single } else { Rate::Double },
                    columns: 0,
                };
                all.push((count * pieces, own));
            }
        }
        all.retain(|own| own.0 > 0);
        all
    }

    /// The tiles of PSUM that it goes through: so many, of so many bytes.
    pub fn own(&self, room: i64, slots: i64, dtype: Dtype) -> Own {
        // Of 8 bits every second one is used.
        Own {
            dtype: if self.is_bool { BFLOAT16 } else { dtype },
            ..Own::in_psum(SWAPPED, room / (self.bits / 8), slots)
        }
    }
}
