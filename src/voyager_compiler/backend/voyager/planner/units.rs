//! The vector unit: which ops one trip through its pipeline does, and where
//! (`planner/README.md`, section 2).
use super::attention;
use super::matrix::{self, is_float, Matrix};
use crate::backend::voyager::dialect;
use crate::backend::voyager::hardware::{Hardware, MAX_POOL_PADDING};
use crate::codegen::bufferize::Dtypes;
use crate::codegen::ir::folds::{Fold, Taps};
use crate::codegen::ir::module::{Arg, Module, OpId, Operation, Type, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;
use crate::codegen::plan::{MatrixOpUnit, Placed};
use crate::codegen::planning::kernel::{invalid, From, Operand, Step};
use crate::codegen::planning::refusal::Refusal;
use crate::codegen::planning::Units;

/// The places of a trip in their order. The output stands behind the last.
const INPUT_SCALE: usize = 0;
const STAGES: [usize; 4] = [1, 2, 3, 4];
const OUTPUT: usize = 5;

/// Functions the first three stages approximate by polynomials.
const ACTIVATIONS: [Target; 11] = [
    ops::GELU,
    ops::SILU,
    ops::TANH,
    ops::SIGMOID,
    ops::HARDSIGMOID,
    ops::HARDSWISH,
    ops::HARDTANH,
    ops::LEAKY_RELU,
    ops::MISH,
    ops::SOFTPLUS,
    ops::ELU,
];

/// Other ops that compute each element from one of every operand.
const ELEMENTWISE: [Target; 20] = [
    ops::CAST,
    ops::ADD,
    ops::ADD_SCALAR,
    ops::SUB,
    ops::SUB_SCALAR,
    ops::RSUB_SCALAR,
    ops::MUL,
    ops::MUL_SCALAR,
    ops::DIV,
    ops::DIV_SCALAR,
    ops::NEG,
    ops::RECIPROCAL,
    ops::EXP,
    ops::ABS,
    ops::RELU,
    ops::SQRT,
    ops::RSQRT,
    ops::POW_SCALAR,
    ops::QUANTIZE,
    ops::DEQUANTIZE,
];

/// Ops that need whole rows or blocks, besides folds and pools.
const BY_ROWS: [Target; 7] = [
    ops::SOFTMAX,
    ops::SOFTMAX_,
    ops::LOG_SOFTMAX_,
    ops::LAYER_NORM,
    ops::RMS_NORM,
    ops::QUANTIZE_MX,
    ops::QUANTIZE_MX_OUTLIER,
];

/// Ops that give codes, and scales or a sparse matrix beside them, which are no floats
/// that the unit computes in.
pub const GIVE_CODES: [Target; 3] = [ops::QUANTIZE, ops::QUANTIZE_MX, ops::QUANTIZE_MX_OUTLIER];

/// The powers it computes: a square, and those that a reducer or a reciprocal gives.
const POWERS: [f64; 4] = [2., 0.5, -0.5, -1.];

/// The units of the chip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// The array or the matrix-vector unit.
    Matrix,
    Vector,
}

impl Units for Hardware {
    fn lanes(&self) -> i64 {
        self.lanes
    }

    fn check(&self, module: &Module, op: OpId) -> Result<(), Refusal> {
        let Operation { name, target, .. } = &module[op];
        match unit_for(module, op)? {
            Some(_) => Ok(()),
            None => Err(Refusal::limit(format!(
                "no unit computes {name} ({target})"
            ))),
        }
    }

    fn is_elementwise(&self, op: Target) -> bool {
        is_elementwise(op)
    }

    fn computes_once(&self, _op: Target) -> bool {
        false
    }

    fn is_matrix_op(&self, module: &Module, op: OpId) -> bool {
        module[op].target.is_matrix()
    }

    /// The matrix-vector unit decodes its weight itself.
    fn feeds_matrix_op(&self, module: &Module, op: OpId) -> bool {
        self.is_matrix_op(module, op) || matches!(decodes_weight(module, op), Ok(true))
    }

    /// The array pads an image of three channels under a large window.
    fn pads_image(&self, module: &Module, op: OpId) -> bool {
        Matrix::of(module, op, self).is_ok_and(|matrix| matrix.pixels.is_some())
    }

    fn loads_order(&self, _order: &[usize]) -> bool {
        true
    }

    fn stores_order(&self, _order: &[usize]) -> bool {
        true
    }

    fn permutes(&self, _typ: &Type) -> bool {
        true
    }

    fn pads_on_chip(&self) -> bool {
        false
    }

    fn joins_chains(&self) -> bool {
        false
    }
}

/// The unit that computes an op as a kernel of its own, for fusion. None for one of the
/// CPU, and for a move, which no unit computes.
pub fn unit_of(
    module: &Module,
    dtypes: &Dtypes,
    op: OpId,
    hardware: &Hardware,
) -> Result<Option<Unit>, Refusal> {
    let is_attention = attention::TARGETS.contains(&module[op].target);
    if is_attention || decodes_weight(module, op)? {
        return Ok(Some(Unit::Matrix));
    }
    let unit = unit_for(module, op)?;
    if unit != Some(Unit::Vector) {
        return Ok(unit);
    }
    let operation = &module[op];
    // The CPU computes single elements.
    let count = |value: ValueId| module.shape(value).iter().product::<i64>();
    let is_fold = module.fold_of(op).map_err(invalid)?.is_some();
    let mut made = operation.results.iter().copied();
    let is_single = made.all(|value| count(value) == 1);
    if is_single && !(is_fold && count(operation.all_input_values()[0]) > 1) {
        return Ok(None);
    }
    let is_run = (!is_inverse_root(operation)? || is_behind_reducer(module, op)?)
        && takes_dtypes(module, dtypes, op, hardware);
    Ok(unit.filter(|_| is_run))
}

/// Whether an op gives the codes of a weight that the matrix-vector unit reads, which
/// decodes them itself.
fn decodes_weight(module: &Module, op: OpId) -> Result<bool, Refusal> {
    let mut value = module[op].results.first().copied();
    if module[op].target != ops::DEQUANTIZE || value.is_none_or(|codes| is_float(module, codes)) {
        return Ok(false);
    }
    while let Some(&[reader]) = value.map(|value| &module[value].users[..]) {
        if let Some(matrix) = module.matrix(reader).map_err(invalid)? {
            let unit = dialect::unit_of(module[reader].target);
            return Ok(value == Some(matrix.weight) && unit == Some(MatrixOpUnit::MatrixVector));
        }
        if module.move_of(&module[reader]).map_err(invalid)?.is_none() {
            break;
        }
        value = module[reader].results.first().copied();
    }
    Ok(false)
}

/// Whether an op divides by a root, which only the reducer does in one op.
fn is_inverse_root(op: &Operation) -> Result<bool, Refusal> {
    Ok(match op.target {
        ops::RSQRT => true,
        ops::POW_SCALAR => exponent(op)? == -0.5,
        _ => false,
    })
}

/// Whether an op reads a fold over the last dims, as it is.
fn is_behind_reducer(module: &Module, op: OpId) -> Result<bool, Refusal> {
    let mut value = module[op].all_input_values()[0];
    while let Some(maker) = module.maker(value) {
        let read = module[maker].all_input_values();
        if let Some(fold) = module.fold_of(maker).map_err(invalid)? {
            let shape = module.shape(read[0]);
            let mut kept = (0..shape.len()).filter(|&dim| shape[dim] > 1);
            let first = fold.dims.iter().filter(|&&dim| shape[dim] > 1).min();
            return Ok(kept.all(|dim| fold.dims.contains(&dim) || first.is_none_or(|&at| dim < at)));
        }
        let is_view = module.move_of(&module[maker]).map_err(invalid)? == Some(Move::View);
        if !is_view {
            break;
        }
        value = read[0];
    }
    Ok(false)
}

/// Whether the vector unit computes in the floats of an op, and fetches the dtypes in
/// which its operands are stored. What a matrix op gives, it can decode in its pass.
fn takes_dtypes(module: &Module, dtypes: &Dtypes, op: OpId, hardware: &Hardware) -> bool {
    let operation = &module[op];
    let stored = |value: ValueId| module[value].typ.dtype().map_or("", |dtype| &dtype.0);
    let held = |value: ValueId| {
        let told = dtypes.get(&module[value].name);
        told.map_or(stored(value), |dtype| dtype)
    };
    let computes = |value: ValueId| {
        let dtype = held(value);
        hardware.vector_takes(dtype) || dtype == hardware.accumulation_dtype
    };
    let read = operation.all_input_values();
    let mut read = read
        .into_iter()
        .filter(|&value| !operation.is_table(value) && !module.is_constant(op, value));
    let is_code =
        |value| operation.target == ops::DEQUANTIZE && operation.all_input_values()[0] == value;
    let is_matrix_op = |maker: OpId| module[maker].target.is_matrix();
    let is_read = read.all(|value| {
        let is_decoded = is_code(value) && module.maker(value).is_some_and(is_matrix_op);
        let is_fetched = is_decoded || hardware.check_fetch("", "", stored(value)).is_ok();
        is_fetched && (is_code(value) || computes(value))
    });
    let gives_codes = GIVE_CODES.contains(&operation.target);
    is_read && (gives_codes || operation.results.iter().all(|&value| computes(value)))
}

/// The unit that has an op at all. A GEMM, a conv or a pool that is still PyTorch's has
/// none: `layout.py` has written each that a unit runs as the op of that.
pub(super) fn unit_for(module: &Module, op: OpId) -> Result<Option<Unit>, Refusal> {
    let operation = &module[op];
    let target = operation.target;
    if target.is_matrix() {
        return Ok(dialect::unit_of(target).map(|_| Unit::Matrix));
    }
    let is_computed = match target {
        ops::POW_SCALAR => POWERS.contains(&exponent(operation)?),
        _ if target.is_pool() => dialect::has_pool(target) && is_even_pool(module, op)?,
        // The stage that divides by a tensor is the last: no zero point fits behind it.
        ops::QUANTIZE if has_zero_point(operation)? => {
            let scale: ValueId = operation.arg("scale").map_err(invalid)?;
            module.shape(scale).iter().product::<i64>() == 1
        }
        _ if is_elementwise(target) || BY_ROWS.contains(&target) => true,
        _ => [ops::SUM, ops::MEAN, ops::AMAX].contains(&target),
    };
    Ok(is_computed.then_some(Unit::Vector))
}

/// The unit for a GEMM, a conv or a pool of PyTorch, for `layout.py`: None if only the CPU
/// computes it.
pub fn choose_unit(
    module: &Module,
    op: OpId,
    hardware: &Hardware,
) -> Result<Option<&'static str>, Refusal> {
    if module[op].target.is_pool() {
        // One whose windows differ in size has no taps.
        let is_even = is_even_pool(module, op).unwrap_or(false);
        return Ok(is_even.then_some("vector"));
    }
    let chosen = matrix::choose_unit(module, op, hardware);
    Ok(chosen.ok().map(|unit| match unit {
        Some(MatrixOpUnit::Array) => "matrix",
        Some(MatrixOpUnit::MatrixVector) => "matrix_vector",
        None => "vector",
    }))
}

pub fn is_elementwise(op: Target) -> bool {
    ELEMENTWISE.contains(&op) || is_activation(op)
}

/// Whether an op takes all stages up to the last, and the fetches of tensors.
pub fn is_activation(op: Target) -> bool {
    ACTIVATIONS.contains(&op)
}

/// What an op asks of a trip that streams one of its operands.
pub enum Work {
    /// One after the other, each in one of these places.
    Stages(Vec<Part>),
    Activation,
    Fold(Fold),
    Root {
        /// One divided by it, behind the reducer only.
        reciprocal: bool,
    },
    /// A trip of its own.
    Whole {
        /// A quantize can follow in the same trip.
        goes_on: bool,
    },
}

pub struct Part {
    places: &'static [usize],
    /// It reads a tile beside the stream.
    side: bool,
}

const ADD: &[usize] = &[1, 3];
const SCALE: &[usize] = &[INPUT_SCALE, 1, 3, 4];
const MULTIPLY: &[usize] = &[1, 3, 4];
const DEQUANTIZE: &[usize] = &[INPUT_SCALE, 1, 3];
const LAST: &[usize] = &[4];
/// `exp`, `abs`, `relu` and a root.
const FUNCTION: &[usize] = &[2];

/// What the op of a step asks when it streams the operand `stream`. None if the
/// vector unit does not compute it so.
pub fn work(module: &Module, step: &Step, stream: &Operand) -> Result<Option<Work>, Refusal> {
    let op = &module[step.op];
    let stream = step
        .operands
        .iter()
        .position(|operand| std::ptr::eq(operand, stream));
    let stream = stream.unwrap_or(0);
    let part = |places, side| Part { places, side };
    let one = |places, side| Ok(Some(Work::Stages(vec![part(places, side)])));
    // The operand of an op of two that is not streamed.
    let other = step
        .operands
        .get(1 - stream.min(1))
        .map(|operand| operand.from);
    let is_side = !matches!(other, None | Some(From::Constant(_)));
    if is_activation(op.target) {
        return Ok(Some(Work::Activation));
    }
    if let Some(fold) = module.fold_of(step.op).map_err(invalid)? {
        return Ok(Some(Work::Fold(fold)));
    }
    let whole = |goes_on| Ok(Some(Work::Whole { goes_on }));
    let root = |reciprocal| Ok(Some(Work::Root { reciprocal }));
    match op.target {
        ops::CAST => Ok(Some(Work::Stages(vec![]))),
        ops::ADD | ops::SUB | ops::ADD_SCALAR | ops::SUB_SCALAR | ops::RSUB_SCALAR => {
            let is_scaled = !is_plain_sum(op)?;
            let is_scaled_one = op.target == ops::RSUB_SCALAR || stream == 1;
            if is_scaled && is_side && !is_scaled_one {
                return Ok(None);
            }
            let is_negated = [ops::RSUB_SCALAR, ops::SUB].contains(&op.target);
            let mut parts = vec![part(ADD, is_side)];
            if is_scaled_one && (is_scaled || is_negated) {
                parts.insert(0, part(SCALE, false));
            }
            Ok(Some(Work::Stages(parts)))
        }
        ops::MUL if reads_twice(step) => one(&[3], false),
        ops::MUL if is_side => one(MULTIPLY, true),
        ops::DIV if stream == 1 => whole(false),
        ops::DIV if is_side => one(LAST, true),
        ops::MUL | ops::DIV | ops::MUL_SCALAR | ops::DIV_SCALAR | ops::NEG => one(SCALE, false),
        ops::EXP | ops::ABS | ops::RELU => one(FUNCTION, false),
        ops::POW_SCALAR => match exponent(op)? {
            2. => one(&[3], false),
            0.5 => root(false),
            -0.5 => root(true),
            -1. => whole(false),
            _ => Ok(None),
        },
        // A zero point is an add of a number: ahead of the scale of a quantize, behind
        // that of a dequantize.
        ops::QUANTIZE | ops::DEQUANTIZE if stream == 0 => match (is_side, has_zero_point(op)?) {
            (true, _) if op.target == ops::DEQUANTIZE => whole(false),
            (true, true) => Ok(None),
            (_, false) if op.target == ops::DEQUANTIZE => one(DEQUANTIZE, false),
            (_, false) => one(LAST, is_side),
            _ => Ok(Some(Work::Stages(match op.target {
                ops::QUANTIZE => vec![part(ADD, false), part(LAST, false)],
                _ => vec![part(DEQUANTIZE, false), part(ADD, false)],
            }))),
        },
        ops::QUANTIZE_MX if stream == 0 => {
            let axes: Vec<i64> = op.arg("axes").map_err(invalid)?;
            let rank = step.operands[0].dims.len() as i64;
            match axes[..] == [rank - 1] || axes[..] == [-1] {
                true => one(LAST, false),
                false => whole(false),
            }
        }
        ops::SQRT => root(false),
        ops::RSQRT => root(true),
        ops::RECIPROCAL => whole(false),
        ops::SOFTMAX | ops::SOFTMAX_ | ops::LOG_SOFTMAX_ => whole(true),
        ops::LAYER_NORM | ops::RMS_NORM if stream == 0 => whole(true),
        pool if pool.is_pool() && is_even_pool(module, step.op)? => whole(false),
        _ => Ok(None),
    }
}

/// Whether a pool scales what it joins alike in each window.
fn is_even_pool(module: &Module, op: OpId) -> Result<bool, Refusal> {
    let Some(taps) = module.taps(op).map_err(invalid)? else {
        return Ok(false);
    };
    let pool = &module[op];
    let images = module.images(op).map_err(invalid)?;
    let is_averaged_alike = match pool.target.schema().position("divisor_override") {
        Some(_) => {
            let divisor: Option<i64> = pool.arg("divisor_override").map_err(invalid)?;
            let counts_all: bool = pool.arg("count_include_pad").map_err(invalid)?;
            let is_inside = |side| rows_past(images, &taps, side) <= 2 * taps.padding[side];
            let is_padded = taps.padding != [0; 2];
            divisor.is_some() || (counts_all || !is_padded) && (0..2).all(is_inside)
        }
        None => true,
    };
    Ok(is_averaged_alike && taps.dilation == [1; 2])
}

/// Whether the fetch has the windows of a pool over an image on chip. It takes the width
/// of the image from them, and puts half of what they reach past it ahead, rounded up. RTL:
/// `vector_unit/VectorFetch.h`, `padding_x`, `offset_x`.
pub fn is_centred_pool(module: &Module, op: OpId) -> Result<bool, Refusal> {
    let Some(taps) = module.taps(op).map_err(invalid)? else {
        return Ok(false);
    };
    let images = module.images(op).map_err(invalid)?;
    Ok((0..2).all(|side| {
        let past = rows_past(images, &taps, side);
        let is_centred = (0..=MAX_POOL_PADDING).contains(&past);
        // The last rows can stay unread, but not the last columns.
        side == 0 && past < 0 && taps.padding[side] == 0
            || is_centred && (past + 1) / 2 == taps.padding[side]
    }))
}

/// How many more rows, or columns, the windows of a pool span than its image has.
fn rows_past([image, made]: [[i64; 2]; 2], taps: &Taps, side: usize) -> i64 {
    (made[side] - 1) * taps.stride[side] + taps.size[side] - image[side]
}

/// Whether both operands are the stream.
fn reads_twice(step: &Step) -> bool {
    let [one, other] = &step.operands[..] else {
        return false;
    };
    one.from == other.from && one.access == other.access && !matches!(one.from, From::Constant(_))
}

fn exponent(op: &Operation) -> Result<f64, Refusal> {
    Ok(match op.arg::<&Arg>("exponent").map_err(invalid)? {
        Arg::Int(n) => *n as f64,
        Arg::Float(x) => *x,
        _ => f64::NAN,
    })
}

fn has_zero_point(op: &Operation) -> Result<bool, Refusal> {
    let point: Option<ValueId> = op.arg("zero_point").map_err(invalid)?;
    Ok(point.is_some())
}

/// Whether an add or a subtract does not scale its other operand.
pub fn is_plain_sum(op: &Operation) -> Result<bool, Refusal> {
    let alpha: &Arg = op.arg("alpha").map_err(invalid)?;
    Ok(matches!(alpha, Arg::Int(1)) || *alpha == Arg::Float(1.))
}

/// How far a trip has come.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Behind {
    /// On its first way through the stages.
    Start,
    /// The first free one of its root, reciprocal and scale. `goes_on`: behind them its
    /// results may go through the stages.
    Reducer { next: usize, goes_on: bool },
    /// On a second trip, with the results of a fold.
    Fold,
    /// The results of a fold end the trip.
    End,
}

/// One trip through the pipeline, as far as it is taken.
#[derive(Clone, Copy, Debug)]
pub struct Trip {
    /// The first free place.
    next: usize,
    /// Whether the fetch of stage 0, and that of the last two, are taken.
    fetches: [bool; 2],
    behind: Behind,
    /// Of the ops so far.
    only_relu: bool,
    is_whole: bool,
    /// Of an activation: a pass has one.
    has_table: bool,
    /// It begins with a matrix op.
    is_matrix_op: bool,
}

impl Trip {
    pub fn new() -> Self {
        Self {
            next: INPUT_SCALE,
            fetches: [false; 2],
            behind: Behind::Start,
            only_relu: true,
            is_whole: false,
            has_table: false,
            is_matrix_op: false,
        }
    }

    /// What is left of one behind a matrix op, whose sparse part takes a stage and a fetch.
    pub fn behind_matrix_op(is_sparse: bool) -> Self {
        Self {
            next: if is_sparse { STAGES[1] } else { INPUT_SCALE },
            fetches: [is_sparse, false],
            is_matrix_op: true,
            ..Self::new()
        }
    }

    /// Adds a tile in the first free place; None if there is none.
    pub fn add_tile(&mut self) -> Option<Placed> {
        self.stages(&[Part {
            places: ADD,
            side: true,
        }])
    }

    /// Whether it computes each element from one of every operand.
    pub fn is_cheap(&self) -> bool {
        self.behind == Behind::Start && !self.is_whole && !self.is_matrix_op
    }

    /// Puts an op into the first free places; None if it has none.
    pub fn take(&mut self, op: &Operation, work: &Work) -> Option<Placed> {
        let mut trip = *self;
        let placed = match (trip.behind, work) {
            (_, Work::Stages(parts)) if parts.is_empty() => Placed::None,
            (Behind::Start, work) => trip.enter(op, work)?,
            (Behind::Reducer { goes_on, .. }, work) => {
                match (trip.follow_reducer(op, work), work) {
                    (Some(placed), _) => placed,
                    (None, Work::Stages(_) | Work::Activation | Work::Root { .. }) if goes_on => {
                        trip.behind = Behind::Fold;
                        trip.enter(op, work)?
                    }
                    _ => return None,
                }
            }
            (Behind::Fold, Work::Stages(_) | Work::Activation | Work::Root { .. }) => {
                trip.enter(op, work)?
            }
            (Behind::Fold | Behind::End, _) => return None,
        };
        trip.only_relu &= [ops::RELU, ops::CAST].contains(&op.target);
        trip.is_whole |= placed == Placed::Whole;
        *self = trip;
        Some(placed)
    }

    fn enter(&mut self, op: &Operation, work: &Work) -> Option<Placed> {
        match work {
            Work::Stages(parts) => self.stages(parts),
            Work::Activation => {
                if self.next > STAGES[0] || self.has_table {
                    return None;
                }
                self.has_table = true;
                (self.next, self.fetches) = (STAGES[3], [true; 2]);
                Some(Placed::Stage { fetch: None })
            }
            // Its value comes from behind stage 2.
            Work::Fold(_) | Work::Whole { .. } if self.is_matrix_op => None,
            Work::Fold(_) => (self.next <= STAGES[3]).then_some(Placed::None),
            Work::Whole { goes_on } => {
                let is_first = self.next == INPUT_SCALE;
                if !is_first && !(op.target.is_pool() && self.only_relu) {
                    return None;
                }
                self.next = if *goes_on { STAGES[3] } else { OUTPUT };
                self.fetches = [true; 2];
                Some(Placed::Whole)
            }
            Work::Root { reciprocal: false } => self.stages(&[Part {
                places: FUNCTION,
                side: false,
            }]),
            Work::Root { reciprocal: true } => None,
        }
    }

    fn stages(&mut self, parts: &[Part]) -> Option<Placed> {
        let mut placed = Placed::None;
        for part in parts {
            // Stage 0 has a fetch of its own; the last two share one.
            let fetch = |place: usize| usize::from(place != STAGES[0]);
            let mut free = part
                .places
                .iter()
                .copied()
                .filter(|&place| place >= self.next);
            let place = free.find(|&place| !part.side || !self.fetches[fetch(place)])?;
            if part.side {
                self.fetches[fetch(place)] = true;
            }
            self.next = place + 1;
            placed = match place {
                INPUT_SCALE => Placed::InputScale,
                _ => Placed::Stage {
                    fetch: part.side.then_some(fetch(place) as u8 + 1),
                },
            };
        }
        Some(placed)
    }

    /// Behind the reducer stand a root, a reciprocal and a scale, in this order.
    fn follow_reducer(&mut self, op: &Operation, work: &Work) -> Option<Placed> {
        let Behind::Reducer { next, .. } = &mut self.behind else {
            return None;
        };
        let (first, last) = match work {
            Work::Root { reciprocal: false } => (0, 0),
            Work::Root { reciprocal: true } => (0, 1),
            Work::Whole { .. } if op.target == ops::RECIPROCAL => (1, 1),
            Work::Stages(parts)
                if matches!(
                    parts[..],
                    [Part {
                        places: SCALE,
                        side: false,
                        ..
                    }]
                ) =>
            {
                (2, 2)
            }
            _ => return None,
        };
        if first < *next {
            return None;
        }
        *next = last + 1;
        Some(Placed::None)
    }

    /// Goes on behind a fold. `goes_on`: its results take a second trip through all stages,
    /// where a fetch goes on with the tile of the first (RTL: `vector_unit/VectorPipeline.h`).
    pub fn fold(&mut self, place: Placed, goes_on: bool) {
        self.next = INPUT_SCALE;
        self.behind = match place {
            Placed::Reducer => Behind::Reducer { next: 0, goes_on },
            _ if goes_on => Behind::Fold,
            _ => Behind::End,
        };
    }
}
