//! Which part of the vector pipeline runs an op, and what a fetch can read.
//!
//! A pass is one trip through an input scale, four stages and then the output,
//! the reducer or the accumulator. Every stage is used once and in order.
use super::matrix::unrepeated;
use super::moves::{parts_of, spread, stretched, Part, Parts};
use super::rewrites::Draft;
use crate::hardware::{ceil, Hardware, FLAT_RANK, MAX_FETCH_LOOP, SIDE_FETCH_RANK, TILED_RANK};
use crate::plan::{Dims, Few, Placed, Units};
use crate::program::{Arg, Op, OpId, OpKind, Program, Reduction, ValueId, Window};
use crate::refusal::Refusal;
use pyo3::prelude::*;

/// The most vectors one run of the reducer or the accumulator folds: they count
/// with 16 bits (README, Hardware assumptions).
pub const MAX_FOLD: i64 = (1 << 16) - 1;

/// The longest stride of a fetch, in elements: it has 8 bits (RTL
/// src/Params.h, vector_fetch_1/2_stride).
const MAX_STRIDE: i64 = (1 << 8) - 1;

/// Whether a side fetch skips the gaps of a window: its runs are one vector
/// each, and one stride leads from run to run.
pub fn strides_over(gaps: (i64, i64), lanes: i64) -> bool {
    let (pitch, run) = gaps;
    run == lanes && pitch <= MAX_STRIDE
}

/// What an op asks of the pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Nothing: the tile gets another shape, or a fetch repeats it.
    Rename,
    Cast,
    Permute,
    /// `exp`, `abs`, `relu`.
    Unary,
    Activation,
    /// A softmax or norm.
    Expanded,
    /// A reduction over the last dims, or over others.
    Reduce,
    Accumulate,
    Sqrt,
    Rsqrt,
    Reciprocal,
    Neg,
    Square,
    Add,
    Sub,
    /// The other operand minus the value on the pipeline.
    Rsub,
    Mul,
    Div,
    Dequantize,
    /// A dequantize with a zero point.
    Shifted,
    Quantize,
    /// A quantize with a zero point.
    ShiftedQuantize,
    BlockQuantize {
        along_lanes: bool,
    },
    /// Nothing else fits the pass.
    Alone,
}

impl Draft {
    /// What `op` asks of the pipeline with `value` on it; None when no stage
    /// computes it.
    pub fn kind(&self, op: OpId, value: Option<ValueId>) -> Option<Kind> {
        let program = &self.program;
        let first = program.source(op) == value;
        Some(match &program[op].kind {
            OpKind::View | OpKind::AsStrided | OpKind::Clone { .. } | OpKind::Expand => {
                Kind::Rename
            }
            OpKind::Slice { .. } if program.is_view(op) => Kind::Rename,
            OpKind::Permute { .. } => Kind::Permute,
            OpKind::Cast => Kind::Cast,
            OpKind::Unary => Kind::Unary,
            OpKind::Activation { .. } => Kind::Activation,
            OpKind::Softmax { .. } | OpKind::Norm { .. } => Kind::Expanded,
            OpKind::Reduce {
                how: Reduction::Other,
                ..
            } => return None,
            OpKind::Reduce { dims, .. } => {
                let rank = program.source(op).map_or(0, |v| program.shape(v).len());
                let last = dims.iter().copied().eq(rank - dims.len()..rank);
                match last {
                    true => Kind::Reduce,
                    false => Kind::Accumulate,
                }
            }
            OpKind::Sqrt => Kind::Sqrt,
            OpKind::Rsqrt => Kind::Rsqrt,
            OpKind::Reciprocal => Kind::Reciprocal,
            OpKind::Pow { exponent } => match *exponent {
                2. => Kind::Square,
                0.5 => Kind::Sqrt,
                -0.5 => Kind::Rsqrt,
                _ => return None,
            },
            OpKind::Neg => Kind::Neg,
            OpKind::Add => Kind::Add,
            OpKind::Sub if first => Kind::Sub,
            OpKind::Sub => Kind::Rsub,
            OpKind::Mul if self.squares(op) => Kind::Square,
            OpKind::Mul => Kind::Mul,
            OpKind::Div { rounded: true } => return None,
            OpKind::Div { .. } if first => Kind::Div,
            OpKind::Div { .. } | OpKind::Pool(_) => Kind::Alone,
            OpKind::Dequantize(_) => {
                let tensor =
                    |name| (program[op].args.get(name).id()).is_some_and(|v| self.is_stream(v));
                if tensor("scale") || tensor("zero_point") {
                    Kind::Alone
                } else if self.is_shifted(op) {
                    Kind::Shifted
                } else {
                    Kind::Dequantize
                }
            }
            OpKind::Quantize if self.is_shifted(op) => Kind::ShiftedQuantize,
            OpKind::Quantize => Kind::Quantize,
            // Its scales come without zero points.
            OpKind::BlockQuantize { affine: true, .. } => return None,
            OpKind::BlockQuantize { blocks, .. } => {
                let rank = program.source(op).map_or(0, |v| program.shape(v).len());
                Kind::BlockQuantize {
                    along_lanes: blocks.dims == [rank - 1],
                }
            }
            _ => return None,
        })
    }

    /// Whether a quantize or dequantize has a zero point.
    fn is_shifted(&self, op: OpId) -> bool {
        !matches!(
            self.program[op].args.get("zero_point"),
            Arg::None | Arg::Int(0) | Arg::Float(0.)
        )
    }

    /// Whether an op computes on what a reduction leaves.
    pub fn goes_on_behind_reduction(&self) -> bool {
        let program = &self.program;
        let computes = |v: ValueId| {
            let mut readers = program.readers(v);
            readers.any(|op| program[op].kind.elementwise() || program.is_view(op))
        };
        program.order.iter().any(|&op| {
            matches!(program[op].kind, OpKind::Reduce { .. }) && computes(program[op].results[0])
        })
    }

    /// Whether an op multiplies by a constant.
    pub fn scales_by_constant(&self) -> bool {
        self.program.order.iter().any(|&op| {
            let value = self.program.source(op);
            let scales = matches!(
                self.kind(op, value),
                Some(Kind::Neg | Kind::Mul | Kind::Div)
            );
            scales && self.streams(op, value) == 0
        })
    }

    fn squares(&self, op: OpId) -> bool {
        let mut operands = self.program[op].operands();
        operands.next() == operands.next()
    }

    /// Whether a fetch streams a value: not one element, which is a constant
    /// to the unit, nor a table.
    pub fn is_stream(&self, value: ValueId) -> bool {
        !self.is_whole(value) && self.program.values[value].elements() > 1
    }

    /// The tensors `op` reads beside `value`.
    pub fn streams(&self, op: OpId, value: Option<ValueId>) -> usize {
        if matches!(self.program[op].kind, OpKind::Norm { .. }) {
            return 0;
        }
        let operands = self.program[op].operands();
        operands
            .filter(|&v| Some(v) != value && self.is_stream(v))
            .count()
    }
}

/// How the main fetch permutes a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Permuted {
    /// It keeps whole rows, in any order. The other fetches can walk alike.
    Rows,
    /// It swaps the last two dims of one row of blocks: vectors come in the
    /// order the other fetches walk, though none of these swaps.
    Block,
    /// It swaps block by block. Another fetch follows on a tile of the swapped
    /// shape, or one that repeats whole rows of it.
    Blocks,
}

/// What of the pipeline a pass has used.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pipeline {
    /// The first stage nothing took and nothing stands behind.
    next: u8,
    /// Fetches 1 and 2, which stream the second operands.
    fetches: [bool; 2],
    /// Some op holds a place; renames and casts hold none.
    placed: bool,
    cast: bool,
    permuted: Option<Permuted>,
    /// A product feeds it, not a fetch.
    fed: bool,
    /// The output writer permutes, which only works behind ops that take one
    /// value and give one.
    stores_permuted: bool,
    /// An activation filled the one table of a pass.
    activated: bool,
    /// How often a fold sent its value back to the first stage.
    rounds: u8,
    ends: Ends,
}

/// What still fits behind the last op.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Ends {
    #[default]
    Open,
    /// Behind an activation: stage 3, times a constant or a quantize, or a
    /// reduction.
    Activation,
    /// A quantize alone.
    Quantize,
    Closed,
    /// Behind the reducer: a root, a reciprocal and a scale, in this order;
    /// the first of them that is still free.
    Reducer(u8),
    /// Behind the accumulator: constants added, then a scale.
    Accumulator(bool),
}

const STAGES: u8 = 4;

impl Pipeline {
    /// What the product of a run leaves. Dot products hold the main fetch and
    /// fetch 1. The sparse unit adds its product in the first stage, over
    /// fetch 1. A one-element scale of the product is the input scale, and the
    /// bias takes a stage behind it, as that of dot products does; None when no
    /// stage is left for the bias.
    pub fn behind_product(units: &Units, scaled: bool, biased: bool) -> Option<Self> {
        let dots = units.product.is_none();
        let mut pipeline = Self {
            fed: true,
            fetches: [dots || units.sparse, false],
            next: u8::from(units.sparse),
            ..Self::default()
        };
        if biased && (dots || scaled) {
            pipeline.stage(&[0, 2], 1)?;
        }
        // The stages of the product itself place no op, but its scale takes that
        // of the input.
        pipeline.placed = scaled;
        Some(pipeline)
    }
    pub fn is_reduced(&self) -> bool {
        matches!(self.ends, Ends::Reducer(_) | Ends::Accumulator(_))
    }
    pub fn stores_split(&self) -> bool {
        self.stores_permuted
    }
    pub fn is_permuted(&self) -> bool {
        self.permuted.is_some() || self.stores_permuted
    }
    /// Whether the main fetch swaps block by block.
    pub fn swaps_blocks(&self) -> bool {
        self.permuted == Some(Permuted::Blocks)
    }
    /// Whether nothing stands behind an activation yet.
    pub fn is_activated(&self) -> bool {
        self.ends == Ends::Activation
    }
    /// Whether the reducer can still give its reciprocal.
    pub fn takes_reciprocal(&self) -> bool {
        matches!(self.ends, Ends::Reducer(0 | 1))
    }

    /// Lets the main fetch permute.
    pub fn permute(&mut self, how: Permuted) -> Option<Placed> {
        if self.placed || self.cast || self.fed || self.permuted.is_some() {
            return None;
        }
        self.permuted = Some(how);
        Some(match how {
            Permuted::Rows => Placed::None,
            Permuted::Block | Permuted::Blocks => Placed::Transpose,
        })
    }

    /// Lets the output writer permute, once.
    pub fn permute_stored(&mut self) -> Option<Placed> {
        let first = !std::mem::replace(&mut self.stores_permuted, true);
        first.then_some(Placed::None)
    }

    /// The place of an op of this kind with so many streams, which it then
    /// holds.
    pub fn take(&mut self, kind: Kind, streams: usize) -> Option<Placed> {
        use Kind::*;
        match kind {
            Rename => return Some(Placed::None),
            Cast => {
                self.cast = true;
                return Some(Placed::None);
            }
            _ => {}
        }
        if streams > 0 && self.stores_permuted {
            return None;
        }
        let placed = match self.ends {
            Ends::Open => self.take_stage(kind, streams)?,
            Ends::Activation => match kind {
                Neg | Mul | Div | Dequantize | Quantize | BlockQuantize { along_lanes: true }
                    if streams == 0 =>
                {
                    self.ends = Ends::Closed;
                    Placed::Stage { fetch: None }
                }
                Reduce | Accumulate => self.fold(kind, streams)?,
                _ => return None,
            },
            Ends::Quantize => match kind {
                Quantize | BlockQuantize { along_lanes: true } if streams == 0 => {
                    self.ends = Ends::Closed;
                    Placed::Stage { fetch: None }
                }
                _ => return None,
            },
            Ends::Closed => return None,
            Ends::Reducer(free) => {
                let next = match kind {
                    Sqrt if free == 0 => 1,
                    Rsqrt if free == 0 => 2,
                    Reciprocal if free <= 1 => 2,
                    Mul | Div if free <= 2 && streams == 0 => 3,
                    _ => return None,
                };
                self.ends = Ends::Reducer(next);
                Placed::None
            }
            Ends::Accumulator(scaled) => {
                match kind {
                    Add | Sub if streams == 0 && !scaled => {}
                    Mul | Div if streams == 0 && !scaled => self.ends = Ends::Accumulator(true),
                    _ => return None,
                }
                Placed::None
            }
        };
        self.placed = true;
        Some(placed)
    }

    fn take_stage(&mut self, kind: Kind, streams: usize) -> Option<Placed> {
        use Kind::*;
        let empty = !self.placed;
        let alone = empty && !self.fed;
        let untouched = empty && self.next == 0;
        let stages: &[u8] = match kind {
            BlockQuantize { .. } if self.stores_permuted => return None,
            Dequantize if empty && streams == 0 => return Some(Placed::InputScale),
            // Scaled by the input scale, the zero point is an add.
            Shifted if untouched && streams == 0 => {
                self.stage(&[0], 0)?;
                return Some(Placed::InputScale);
            }
            Shifted if streams == 0 => {
                self.stage(&[0, 2], 0)?;
                &[2, 3]
            }
            // Stage 3 only multiplies, so the scale and the zero point come
            // ahead of it.
            ShiftedQuantize if streams == 0 => {
                if !(empty && !self.fed) {
                    self.stage(&[0], 0)?;
                }
                self.stage(&[2], 0)?;
                &[3]
            }
            Activation if self.next == 0 && streams == 0 && !self.activated => {
                self.activated = true;
                self.next = 3;
                self.ends = Ends::Activation;
                return Some(Placed::Stage { fetch: None });
            }
            Expanded | Alone | Reciprocal
                if alone && self.is_plain(kind) && streams <= self.fetches.len() =>
            {
                self.next = 3;
                self.ends = match kind {
                    Expanded => Ends::Quantize,
                    _ => Ends::Closed,
                };
                return Some(Placed::Whole);
            }
            Reduce | Accumulate => return self.fold(kind, streams),
            Add | Sub => &[0, 2],
            Rsub => &[0],
            Neg | Mul | Dequantize => &[0, 2, 3],
            Div if streams > 0 => &[3],
            Div => &[0, 2, 3],
            Square => &[2],
            Unary => &[1],
            Quantize => &[3],
            BlockQuantize { along_lanes } if streams == 0 && (along_lanes || alone) => &[3],
            _ => return None,
        };
        self.stage(stages, streams)
    }

    /// The input scale: it multiplies by one constant whatever comes in, ahead
    /// of the stages.
    pub fn scale_input(&mut self, streams: usize) -> Option<Placed> {
        let open = matches!(self.ends, Ends::Open) && self.next == 0;
        if !open || self.placed || streams > 0 {
            return None;
        }
        self.placed = true;
        Some(Placed::InputScale)
    }

    /// A pool behind an op of stage 1, which works ahead of the accumulator
    /// that folds the windows.
    pub fn pool_behind_unary(&mut self) -> Option<Placed> {
        let plain = !self.fed && !self.cast && !self.is_permuted();
        if !plain || !matches!(self.ends, Ends::Open) || self.next != 2 {
            return self.take(Kind::Alone, 0);
        }
        self.placed = true;
        self.ends = Ends::Closed;
        Some(Placed::Whole)
    }

    /// The value on the pipeline taken from the other operand behind stage 0,
    /// the only one that does it: stage 2 subtracts that operand and stage 3
    /// turns the sign.
    pub fn subtract_turned(&mut self, streams: usize) -> Option<Placed> {
        if !matches!(self.ends, Ends::Open) {
            return None;
        }
        let placed = self.stage(&[2], streams)?;
        self.stage(&[3], 0)?;
        Some(placed)
    }

    /// Sends the value of a fold back to the first stage. The stages are free
    /// again; the fetches go on with what they stream, and the main one has
    /// nothing more to bring. False when the pass has no instruction left.
    pub fn go_round(&mut self) -> bool {
        // One to fold, one to go on, eight in a pass (RTL src/Params.h).
        const MOST: u8 = 3;
        if !self.is_reduced() || self.stores_permuted || self.rounds == MOST {
            return false;
        }
        (self.next, self.ends) = (0, Ends::Open);
        (self.fed, self.placed) = (true, true);
        self.rounds += 1;
        true
    }

    /// The fold behind the stages, which end at stage 2 ahead of it.
    fn fold(&mut self, kind: Kind, streams: usize) -> Option<Placed> {
        let rows = matches!(self.permuted, None | Some(Permuted::Rows));
        if self.next == STAGES || streams > 0 || self.fed || self.stores_permuted || !rows {
            return None;
        }
        self.next = STAGES;
        let (ends, placed) = match kind {
            Kind::Reduce => (Ends::Reducer(0), Placed::Reducer),
            _ => (Ends::Accumulator(false), Placed::Accumulator),
        };
        self.ends = ends;
        Some(placed)
    }

    /// Whether an op that takes a pass of its own can follow the reads. A
    /// reciprocal's divisor comes through fetch 2, which walks whole rows in
    /// any order but swaps none.
    fn is_plain(&self, kind: Kind) -> bool {
        match kind {
            Kind::Reciprocal => matches!(self.permuted, None | Some(Permuted::Rows)),
            _ => !self.is_permuted(),
        }
    }

    /// The first of these stages that is free, with the fetch its second
    /// operand comes through.
    fn stage(&mut self, stages: &[u8], streams: usize) -> Option<Placed> {
        if streams > 1 {
            return None;
        }
        let fetch = |number: u8| usize::from(number > 0);
        let free =
            |&&number: &&u8| number >= self.next && (streams == 0 || !self.fetches[fetch(number)]);
        let &number = stages.iter().find(free)?;
        self.next = number + 1;
        self.placed = true;
        let streamed = streams > 0;
        self.fetches[fetch(number)] |= streamed;
        Some(Placed::Stage {
            fetch: streamed.then_some(if number > 0 { 2 } else { 1 }),
        })
    }
}

/// Whether the main fetch reads a tile of these sizes permuted: row by row
/// (`Some(false)`), or tile by tile as a swap of the last two dims.
pub fn permuted_read(order: &[usize], sizes: &[i64], hardware: &Hardware) -> Option<bool> {
    let mut long: Dims = Few::default();
    let mut moved: Few<usize> = Few::default();
    let before = |dim: usize| sizes[..dim].iter().filter(|&&n| n > 1).count();
    for (dim, &size) in sizes.iter().enumerate() {
        if size > 1 {
            long.push(size).ok()?;
        }
        if sizes[order[dim]] > 1 {
            moved.push(before(order[dim])).ok()?;
        }
    }
    let vector = |n: i64| n % hardware.array[1] == 0;
    let rank = long.len();
    if long.iter().any(|&n| n > MAX_FETCH_LOOP) || rank < 2 {
        return None;
    }
    if moved[rank - 1] == rank - 1 {
        return (rank <= FLAT_RANK && vector(long[rank - 1])).then_some(false);
    }
    let kept = moved[..rank - 2].iter().copied().eq(0..rank - 2);
    let swaps = kept && moved[rank - 2..] == [rank - 1, rank - 2];
    let packed = vector(long[rank - 2]) && swaps_width(long[rank - 1], hardware);
    (rank <= TILED_RANK && swaps && packed).then_some(true)
}

/// Whether the main fetch swaps rows of this width: it takes them in whole
/// strips, and in blocks of one vector that lie one stride apart, the last of
/// which ends the row.
fn swaps_width(width: i64, hardware: &Hardware) -> bool {
    let lanes = hardware.array[1];
    let strips = width % hardware.transpose_rows() == 0;
    width % lanes == 0 || strips && (width < lanes || strides_to(width, width, lanes))
}

/// Whether one stride of a fetch leads from block to block of a row of `width`
/// elements so that the last block ends a row of `pitch`.
pub fn strides_to(width: i64, pitch: i64, lanes: i64) -> bool {
    let between = width / lanes - 1;
    let reach = pitch - lanes;
    between > 0 && reach % between == 0 && reach / between <= MAX_STRIDE
}

/// Whether a fetch cannot repeat a value: it repeats whole vectors, or each
/// element along the last dim. The dims are given innermost first, by their
/// length and whether the value steps along them.
pub fn repeats_short(dims: impl Iterator<Item = (i64, bool)>, lanes: i64) -> bool {
    let (mut span, mut moved, mut spread) = (1, false, false);
    for (length, moves) in dims.filter(|&(length, _)| length > 1) {
        if !moves && moved && (span < lanes || !spread && span % lanes != 0) {
            return true;
        }
        spread |= !moves && !moved;
        moved |= moves;
        span *= length;
    }
    false
}

/// `repeats_short` of an operand that broadcasts to a result by its shape.
pub fn broadcasts_short(operand: &[i64], result: &[i64], lanes: i64) -> bool {
    let missing = std::iter::repeat(&1);
    let dims = result.iter().rev().zip(operand.iter().rev().chain(missing));
    repeats_short(dims.map(|(&n, &own)| (n, own > 1)), lanes)
}

/// The dims of a tile that a side fetch walks as one: the end of each group.
pub type Groups = Few<usize>;

/// How a side fetch walks an operand beside a result: which dims it takes
/// together, None for each on its own. An error when it cannot.
pub fn side_walk(
    result: &[i64],
    operands: &[Dims],
    operand: usize,
    fetch: u8,
    lanes: i64,
) -> Result<Option<Groups>, ()> {
    let most = if fetch == 1 {
        FLAT_RANK
    } else {
        SIDE_FETCH_RANK
    };
    let length = |of: &[i64], dim: usize| {
        let missing = result.len() - of.len();
        dim.checked_sub(missing).map_or(1, |dim| of[dim])
    };
    let own = &operands[operand];
    if broadcasts_short(own, result, lanes) {
        return Err(());
    }
    let mut groups: Few<(usize, i64)> = Few::default();
    for (dim, &size) in result.iter().enumerate().filter(|(_, &size)| size > 1) {
        groups.push((dim + 1, size)).map_err(|_| ())?;
    }
    let last = result.len();
    // The operand's dims in front of its first one longer than one are none.
    let walked = |groups: &[(usize, i64)]| {
        let mut start = 0;
        let starts = groups
            .iter()
            .map(|&(end, _)| std::mem::replace(&mut start, end));
        let long = starts
            .zip(groups)
            .position(|(start, &(end, _))| (start..end).any(|dim| length(own, dim) > 1));
        long.map_or(0, |first| groups.len() - first)
    };
    let mut joined = false;
    loop {
        let rank = walked(&groups);
        let over = rank > SIDE_FETCH_RANK;
        if groups.len() <= most && !over {
            break;
        }
        let first = if over { groups.len() - rank } else { 0 };
        let whole = |of: &Dims, group: usize| {
            let start = if group > 0 { groups[group - 1].0 } else { 0 };
            (start..groups[group].0).any(|dim| length(of, dim) > 1)
        };
        let mut pairs = first..groups.len() - 1;
        let fits = |at: &usize| {
            let along = operands
                .iter()
                .all(|of| whole(of, *at) == whole(of, at + 1));
            let holds_last = groups[at + 1].0 == last;
            along && (holds_last || groups[*at].1 * groups[at + 1].1 <= MAX_FETCH_LOOP)
        };
        let at = pairs.find(fits).ok_or(())?;
        let mut left: Few<(usize, i64)> = Few::default();
        for (i, &(end, size)) in groups.iter().enumerate() {
            let group = match i {
                _ if i == at => continue,
                _ if i == at + 1 => (end, size * groups[at].1),
                _ => (end, size),
            };
            left.push(group).map_err(|_| ())?;
        }
        groups = left;
        joined = true;
    }
    if !joined {
        return Ok(None);
    }
    Few::collect(groups.iter().map(|&(end, _)| end))
        .map(Some)
        .map_err(|_| ())
}

const REPEATS: &str = "repeating a run of elements that is not whole vectors, and a vector fetch reads consecutive elements per vector, repeating whole vectors only (RTL src/vector_unit/VectorFetch.h, vector_fetch_1/2_broadcast in VectorFetch::send_request_1/2; src/vector_unit/VectorOps.h, unpack_vector_data; toolchain/VectorOps.h, set_vector_fetch_2)";

/// Refuses a kernel in which a fetch would repeat part of a vector.
pub fn check_repeats(draft: &Draft, lanes: i64) -> Result<(), Refusal> {
    let program = &draft.program;
    let name = |v: ValueId| &program.values[v].name;
    let refuse = |reader: &str, value: ValueId| {
        Err(Refusal::limit(format!(
            "{reader} reads {} {REPEATS}",
            name(value)
        )))
    };
    // Not an input, nor views and slices of one.
    let is_computed = |mut value: ValueId| {
        while let Some(op) = program.maker(value) {
            let part = program.is_view(op) || matches!(program[op].kind, OpKind::Slice { .. });
            match program.source(op).filter(|_| part) {
                Some(source) => value = source,
                None => return true,
            }
        }
        false
    };
    let short = |parts: &Parts| {
        let digits = parts.iter().flatten().rev();
        repeats_short(
            digits.map(|part: &Part| (part.length, part.step != 0)),
            lanes,
        )
    };
    // A product's operand is a load's, and a load repeats what it likes.
    let ends_in_product = |mut op: OpId| {
        while program.moves_data(op) {
            let mut readers = program.readers(program[op].results[0]);
            match (readers.next(), readers.next()) {
                (Some(reader), None) => op = reader,
                _ => return false,
            }
        }
        matches!(program[op].kind, OpKind::Gemm(_) | OpKind::Conv(_))
    };
    for &expand in program.order.iter() {
        if program[expand].kind != OpKind::Expand || program.is_view(expand) {
            continue;
        }
        let source = program.source(expand).map_or(&[][..], |v| program.shape(v));
        let result = program[expand].results[0];
        let mut left = vec![(result, spread(program, expand, &parts_of(source)))];
        while let Some((value, parts)) = left.pop() {
            let Some(parts) = parts else {
                return Err(Refusal::unbuilt(format!(
                    "{}: {} regroups an expanded value inside a digit of its address map",
                    draft.name,
                    name(value)
                )));
            };
            if draft.returns(value) && short(&parts) {
                return refuse(name(value), result);
            }
            for reader in program.readers(value) {
                let op = &program[reader];
                let moves = matches!(op.kind, OpKind::Expand | OpKind::Permute { .. });
                if moves || program.is_view(reader) {
                    left.push((op.results[0], spread(program, reader, &parts)));
                    continue;
                }
                if ends_in_product(reader) {
                    continue;
                }
                let to = program.shape(op.results[0]);
                let wide = match op.kind.elementwise() {
                    true => stretched(program.shape(value), to, &parts),
                    false => None,
                };
                if short(wide.as_ref().unwrap_or(&parts)) {
                    return refuse(&op.name, result);
                }
            }
        }
    }
    for &op in program.order.iter() {
        let kind = &program[op].kind;
        if *kind == OpKind::Expand || ends_in_product(op) {
            continue;
        }
        let result = program.shape(program[op].results[0]);
        for operand in program[op].operands().filter(|&v| is_computed(v)) {
            let own = program.shape(operand);
            let fits = |(&n, &to): (&i64, &i64)| n == 1 || n == to;
            let broadcasts =
                own.len() <= result.len() && own.iter().rev().zip(result.iter().rev()).all(fits);
            if broadcasts && broadcasts_short(own, result, lanes) {
                return refuse(&program[op].name, operand);
            }
        }
    }
    Ok(())
}

const SLICE_STEPS: &str = "fetch 0 steps a slice in whole vectors along the last dim (RTL src/vector_unit/VectorFetch.h, VectorFetch::send_request_0: the slice's start and step scale the loop index; toolchain/VectorOps.h counts the last dim in vectors of OC_DIMENSION)";
pub fn permuted_reads() -> String {
    format!("fetch 0 reads a permuted tile whose dims are at most {MAX_FETCH_LOOP} and, with its dims of one element dropped, keeps the last dim (a multiple of the PE array's columns, OC_DIMENSION, rank at most 6) or swaps the last two (the first a multiple of OC_DIMENSION; the second too, or whole strips of the transposer, below OC_DIMENSION or cut by one stride of 8 bits; rank at most 3) (RTL src/vector_unit/VectorFetch.h, VectorFetch::send_request_0; toolchain/VectorOps.h, map_vector_operations)")
}

/// The ops the passes compute, without those a load does.
fn computed<'a>(draft: &'a Draft, loaded: &'a [OpId]) -> impl Iterator<Item = OpId> + 'a {
    let order = draft.program.order.iter().copied();
    order.filter(move |op| !loaded.contains(op))
}

/// Refuses a kernel with a read no fetch does: a slice that steps along the
/// lanes, or a permute of unread codes.
pub fn check_reads(draft: &Draft, loaded: &[OpId], hardware: &Hardware) -> Result<(), Refusal> {
    let program = &draft.program;
    let name = |v: ValueId| &program.values[v].name;
    let refuse =
        |op: OpId, what: String| Err(Refusal::limit(format!("{} {what}", program[op].name)));
    let is_slice = |op: &OpId| {
        matches!(program[*op].kind, OpKind::Slice { .. })
            && !program.is_view(*op)
            && !loaded.contains(op)
    };
    let product = |op: &OpId| matches!(program[*op].kind, OpKind::Gemm(_) | OpKind::Conv(_));
    for op in computed(draft, loaded).filter(|op| !product(op)) {
        for slice in program[op].operands().filter_map(|v| program.maker(v)) {
            let OpKind::Slice { dim, step, .. } = program[slice].kind else {
                continue;
            };
            let result = program[slice].results[0];
            if is_slice(&slice) && step != 1 && dim + 1 == program.shape(result).len() {
                let what = format!(
                    "reads {}, a slice of step {step} along the last dim; {SLICE_STEPS}",
                    name(result)
                );
                return refuse(op, what);
            }
        }
        let permutes = matches!(program[op].kind, OpKind::Permute { .. }) && program.moves_data(op);
        let Some(source) = program.source(op).filter(|_| permutes) else {
            continue;
        };
        let dtype = program.values[source].stored_as.name();
        hardware.check_fetch(&program[op].name, name(source), dtype)?;
    }
    Ok(())
}

/// Refuses a kernel with a permute that no tile can fetch: its moved dims are
/// whole on each.
pub fn check_permutes(draft: &Draft, loaded: &[OpId], hardware: &Hardware) -> Result<(), Refusal> {
    let program = &draft.program;
    for op in computed(draft, loaded).filter(|&op| program.moves_data(op)) {
        let (OpKind::Permute { order }, Some(source)) = (&program[op].kind, program.source(op))
        else {
            continue;
        };
        let shape = program.shape(source);
        let long = |dim: &usize| shape[*dim] > 1;
        let before: Vec<usize> = (0..shape.len()).filter(long).collect();
        let after: Vec<usize> = order.iter().copied().filter(long).collect();
        let moved = |dim: usize| {
            let place = |of: &[usize]| of.iter().position(|&d| d == dim);
            place(&before) != place(&after)
        };
        let smallest: Vec<i64> = shape
            .iter()
            .enumerate()
            .map(|(dim, &length)| match length {
                _ if moved(dim) => length,
                _ if before.last() == Some(&dim) => length.min(hardware.array[1]),
                _ => 1,
            })
            .collect();
        if permuted_read(order, &smallest, hardware).is_none() {
            let dims: Vec<usize> = after.iter().copied().filter(|&dim| moved(dim)).collect();
            return Err(Refusal::limit(format!(
                "{} permutes dims {dims:?} of {}, which every tile holds whole; {}",
                program[op].name,
                tuple(shape),
                permuted_reads()
            )));
        }
    }
    Ok(())
}

/// The refusal of an op that no stage computes.
pub fn no_stage(op: &Op) -> Refusal {
    Refusal::limit(format!(
        "no stage of the vector pipeline computes {}",
        op.symbol()
    ))
}

/// The unit makes one scale per vector.
pub fn check_blocks(draft: &Draft, hardware: &Hardware) -> Result<(), Refusal> {
    let width = hardware.array[1];
    for op in draft.program.order.iter().map(|&op| &draft.program[op]) {
        let OpKind::BlockQuantize { blocks, .. } = &op.kind else {
            continue;
        };
        if let Some(size) = blocks.size.filter(|&size| size != width) {
            return Err(Refusal::invalid(format!(
                "{}: {} blocks {size} elements, but the vector unit makes one scale per {width}",
                draft.name,
                op.symbol()
            )));
        }
    }
    Ok(())
}

/// Which unit runs an op by itself, as fusion asks it.
#[derive(IntoPyObject)]
pub struct Unit {
    unit: &'static str,
    /// Why no unit does.
    cpu_reason: Option<String>,
    /// Because of a dtype.
    unsupported_dtype: bool,
}
impl Unit {
    fn on(unit: &'static str) -> Self {
        Self {
            unit,
            cpu_reason: None,
            unsupported_dtype: false,
        }
    }
    fn host(reason: String) -> Self {
        Self {
            unit: "cpu",
            cpu_reason: Some(reason),
            unsupported_dtype: false,
        }
    }
    fn unsupported(reason: String) -> Self {
        Self {
            unsupported_dtype: true,
            ..Self::host(reason)
        }
    }
}

/// An op that is no product, as `adapter.py` tells it.
#[derive(FromPyObject)]
pub struct VectorOp<'py> {
    name: String,
    /// The dtypes its operands promote to and those of its float results.
    computed: Vec<String>,
    dequantized: Option<Dequantized>,
    /// The float dtypes a cast reads and gives.
    cast: Option<(String, String)>,
    /// The op as a kernel, for one that needs a stage.
    kernel: Option<Bound<'py, PyAny>>,
    /// The elements per row of the reduction whose result a root reads.
    reduced: Option<i64>,
}
/// What a dequantize reads and gives.
#[derive(FromPyObject)]
struct Dequantized {
    source: String,
    stored: String,
    computed: String,
    /// It reads codes, not the sums of a product.
    codes: bool,
    /// The matrix unit reads its value, and so decodes the codes itself.
    decoded_by_matrix: bool,
}

/// The unit of an op that is no product: the vector unit or the host.
pub fn vector_unit(op: &VectorOp, hardware: &Hardware) -> Unit {
    if let Some(why) = untaken_dtype(op, hardware) {
        return Unit::unsupported(why);
    }
    let Some(kernel) = &op.kernel else {
        return Unit::on("vector");
    };
    let (program, kernel) = match Program::from_fx(kernel) {
        Ok(read) => read,
        Err(why) => return Unit::host(why.reason),
    };
    let draft = Draft::new(&program, &kernel);
    let id = program.order[0];
    let source = program.source(id);
    let Some(kind) = source.and_then(|_| draft.kind(id, source)) else {
        return Unit::host(no_stage(&program[id]).reason);
    };
    let folds = |row| ceil(row, hardware.reducer_lanes) <= MAX_FOLD;
    let streams = draft.streams(id, source);
    let root = matches!(kind, Kind::Sqrt | Kind::Rsqrt) && op.reduced.is_some_and(folds);
    match root || Pipeline::default().take(kind, streams).is_some() {
        true => Unit::on("vector"),
        false => Unit::host(no_place(&program[id], streams).reason),
    }
}

/// Why the vector unit does not compute in the dtypes of an op.
fn untaken_dtype(op: &VectorOp, hardware: &Hardware) -> Option<String> {
    let (name, own) = (&op.name, &hardware.vector_dtype);
    let sums = &hardware.accumulation_dtype;
    let takes = |dtype: &str| hardware.vector_takes(dtype);
    if let Some(of) = &op.dequantized {
        let Dequantized {
            source,
            stored,
            computed,
            ..
        } = of;
        if !of.codes {
            return (stored != sums || computed != own).then(|| format!("{name} dequantizes a GEMM's {stored} result into torch.{computed}, not the accumulation dtype {sums} into the vector unit's torch.{own}"));
        }
        if !of.decoded_by_matrix && hardware.check_fetch(name, source, stored).is_err() {
            let known = names(hardware.vector_inputs.as_deref().unwrap_or_default());
            return Some(format!("{name} reads {source} in {stored}, which the vector unit decodes only in {known} (--vector_input_dtype), and no matrix op reads it"));
        }
        return (!takes(computed)).then(|| format!("{name} computes in torch.{computed}, which the vector unit's torch.{own} does not take"));
    }
    if let Some((from, to)) = &op.cast {
        if [(sums, own), (own, sums)].contains(&(from, to)) {
            return None;
        }
    }
    let other = op.computed.iter().find(|dtype| !takes(dtype))?;
    Some(format!(
        "{name} computes in torch.{other}, which the vector unit's torch.{own} does not take"
    ))
}

/// Dtype names as the refusals write them.
fn names(dtypes: &[String]) -> String {
    match dtypes {
        [one] => format!("('{one}',)"),
        _ => format!("('{}')", dtypes.join("', '")),
    }
}

/// A linear, matmul or conv, as `adapter.py` tells it.
#[derive(FromPyObject)]
pub struct MatrixOp<'py> {
    name: String,
    /// The dtype of its result, and how many bytes one takes when it is a
    /// float.
    result: String,
    result_bytes: i64,
    /// The float the unit sums in.
    accumulator: String,
    accumulator_bytes: i64,
    operands: Vec<MatrixOperand>,
    conv: bool,
    /// A conv as a kernel, for its window.
    kernel: Option<Bound<'py, PyAny>>,
    one_row: bool,
}
#[derive(FromPyObject)]
pub struct MatrixOperand {
    name: String,
    dtype: String,
    /// The dtype of its codes.
    stored: Option<String>,
    /// A dequantize the unit does itself makes it.
    decoded: bool,
    /// It is a tile on chip: the op is part of a built kernel, whose dtypes
    /// were checked.
    scratch: bool,
}

impl MatrixOperand {
    /// The dtype it is read in.
    fn read(&self) -> &str {
        self.stored.as_ref().unwrap_or(&self.dtype)
    }
    fn is_taken(&self, hardware: &Hardware) -> bool {
        self.decoded || hardware.matrix_takes(self.read(), self.stored.is_some())
    }
}

/// Why no unit computes some step of a flash attention: its softmax runs on
/// the vector unit, and each product on the array or, for floats of its dtype,
/// row by row on the vector unit. `operands` are the query, key and value, then
/// those of a split cache's residual; `scaled` ones come with block scales.
pub fn attention_refusal(
    name: &str,
    scores: &str,
    operands: &[Option<MatrixOperand>; 6],
    scaled: bool,
    hardware: &Hardware,
) -> Option<String> {
    const STEPS: [&str; 6] = [
        "Q·K^T",
        "Q·K^T",
        "P·V",
        "residual Q·K^T",
        "residual Q·K^T",
        "residual P·V",
    ];
    let own = &hardware.vector_dtype;
    if !hardware.vector_takes(scores) {
        return Some(format!("{name}: its softmax computes in torch.{scores}, which the vector unit's torch.{own} does not take: a host step inside a flash attention is not built"));
    }
    for (operand, step) in operands.iter().zip(STEPS) {
        let Some(operand) = operand else { continue };
        let by_rows = operand.stored.is_none() && hardware.vector_takes(&operand.dtype);
        if !operand.is_taken(hardware) && !by_rows {
            return Some(format!(
                "{name}: {step} reads {} in {}, which neither the matrix unit's inputs {} nor the vector unit's torch.{own} take: a host step inside a flash attention is not built",
                operand.name,
                operand.read(),
                names(hardware.matrix_inputs.as_deref().unwrap_or_default())
            ));
        }
    }
    let value = operands[2].as_ref().filter(|_| !scaled)?;
    (value.dtype != scores).then(|| {
        format!(
            "{name}: a flash attention multiplying torch.{scores} probabilities by a torch.{} value",
            value.dtype
        )
    })
}

/// The unit of a product: the array, the matrix-vector unit for one row, the
/// vector unit for one row of floats, or the host.
pub fn matrix_unit(op: &MatrixOp, hardware: &Hardware) -> Unit {
    let (name, own) = (&op.name, &hardware.vector_dtype);
    if op.result_bytes >= op.accumulator_bytes && op.result != op.accumulator {
        return Unit::host(format!(
            "{name} gives torch.{}, not the torch.{} it sums in",
            op.result, op.accumulator
        ));
    }
    let window = |kernel| untaken_window(kernel, hardware);
    if let Some(why) = op.kernel.as_ref().and_then(window) {
        return Unit::host(format!("{name} {why}"));
    }
    let quantized = op.operands.iter().any(|operand| operand.stored.is_some());
    let untaken = op.operands.iter().find(|o| !o.is_taken(hardware));
    let built = op.operands.iter().any(|operand| operand.scratch);
    let one_row = op.one_row && !op.conv;
    if (untaken.is_none() || built) && !one_row {
        return Unit::on("matrix");
    }
    if untaken.is_none() && quantized {
        return Unit::on("mvm");
    }
    let why = match untaken {
        Some(operand) => format!(
            "it reads {} in {}, not a matrix-unit input {}",
            operand.name,
            operand.read(),
            names(hardware.matrix_inputs.as_deref().unwrap_or_default())
        ),
        None => "it is an unquantized GEMV".into(),
    };
    let dtypes = op.operands.iter().map(|operand| &operand.dtype);
    let other = dtypes
        .chain([&op.result])
        .find(|dtype| !hardware.vector_takes(dtype));
    let but = match other {
        _ if op.conv => "no vector-unit form computes a conv".into(),
        _ if quantized => {
            format!("the vector unit's torch.{own} takes no quantized codes")
        }
        Some(dtype) => format!("the vector unit's torch.{own} does not take torch.{dtype}"),
        None => return Unit::on("vector"),
    };
    Unit::unsupported(format!("{name}: {why}, and {but}"))
}

/// Why the array does not compute the windows of a conv.
fn untaken_window(kernel: &Bound<'_, PyAny>, hardware: &Hardware) -> Option<String> {
    let (program, _) = Program::from_fx(kernel).ok()?;
    let op = program.order[0];
    let OpKind::Conv(conv) = program[op].kind else {
        return None;
    };
    let Window {
        size: [height, width],
        stride: [down, across],
        dilation,
        ..
    } = conv.window;
    let one_side = (height == 1) != (width == 1);
    let why = if conv.groups > 1 {
        return None;
    } else if dilation != [1, 1] {
        format!("dilates its window by {dilation:?}, and the matrix unit has no dilation (RTL src/Params.h)")
    } else if down != across {
        format!("steps ({down}, {across}), and the matrix unit has one stride for both sides (RTL src/Params.h)")
    } else if one_side && down > 1 {
        format!("steps a {height}x{width} window by {down}, and the matrix unit's input buffer drops the stride of a side of 1 when it is filled but not when it is read (RTL src/matrix_unit/InputController.h)")
    } else {
        return unrepeated(&program, op, hardware);
    };
    Some(why)
}

/// How an operand that no fetch can repeat is stored repeated instead: the
/// result's shape with the repeated dim split, the operand and what is stored
/// of it in these dims, and the dim the copies are along. None when a fetch
/// repeats it.
#[pyfunction]
pub fn stored_repeat(
    operand: Vec<i64>,
    result: Vec<i64>,
    lanes: i64,
) -> Option<(Vec<i64>, Vec<i64>, Vec<i64>, usize)> {
    if !broadcasts_short(&operand, &result, lanes) {
        return None;
    }
    // Innermost first, turned around at the end.
    let (mut split, mut viewed, mut stored) = (vec![], vec![], vec![]);
    let mut copied = 0;
    let mut run = 1;
    let missing = std::iter::repeat(&1);
    for (&length, &own) in result.iter().rev().zip(operand.iter().rev().chain(missing)) {
        let moves = viewed.iter().any(|&n| n > 1);
        let whole = run % lanes == 0;
        let copies = match own == 1 && length > 1 && moves && !whole {
            true => (1..length).find(|&k| length % k == 0 && run * k % lanes == 0),
            false => Some(1),
        };
        let copies = copies.unwrap_or(length);
        if copies > 1 {
            copied = split.len();
        }
        run *= if own == 1 { copies } else { length };
        if copies > 1 && copies < length {
            split.extend([copies, length / copies]);
            viewed.extend([1, 1]);
            stored.extend([copies, 1]);
        } else {
            split.push(length);
            viewed.push(own);
            stored.push(if copies > 1 { copies } else { own });
        }
    }
    let copied = split.len() - 1 - copied;
    for sizes in [&mut split, &mut viewed, &mut stored] {
        sizes.reverse();
    }
    Some((split, viewed, stored, copied))
}

/// The refusal of an op that no place of an empty pipeline takes.
pub fn no_place(op: &Op, streams: usize) -> Refusal {
    Refusal::limit(format!(
        "the vector pipeline has no stage for {} with {streams} tensor operands beside its input on the pass it opens",
        op.symbol()
    ))
}

/// Sizes as the refusals write them.
pub fn tuple(sizes: &[i64]) -> String {
    match sizes {
        [one] => format!("({one},)"),
        _ => {
            let sizes: Vec<String> = sizes.iter().map(i64::to_string).collect();
            format!("({})", sizes.join(", "))
        }
    }
}
