//! The program the planner and the cost model read: ops in order, the values
//! they make, and the kernels cut out of them.
//!
//! An op keeps its target and all its arguments, so a program can be printed
//! and run without PyTorch's graph. What the planner needs of the arguments is
//! read once, into [`OpKind`].
use crate::plan::{Plan, Price, Units};
use crate::planner::attention::AttentionPlan;
use crate::refusal::Refusal;
use indexmap::IndexSet;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PySlice, PyString};
use pyo3::IntoPyObjectExt;
use std::collections::HashSet;
use std::fmt;
use std::ops::{Index, IndexMut};

pub type ValueId = usize;
pub type BodyId = usize;
pub type LayerId = usize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpId(u32);

impl OpId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    ops: Vec<Op>,
    pub values: Vec<Value>,
    /// The first is the program's own. Each other one is run by an op, such as
    /// a loop.
    pub bodies: Vec<Body>,
    pub layers: Vec<Layer>,
}

/// Ops that run one after the other. They may read any value of the bodies
/// around theirs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Body {
    /// First to last.
    pub order: Vec<OpId>,
    /// What it is given each time it runs.
    pub inputs: Vec<ValueId>,
    pub results: Vec<Arg>,
}

/// The kernel that a loop nest came from, or an op of the model that is none.
#[derive(Clone, Debug, Default, PartialEq, FromPyObject)]
pub struct Layer {
    pub name: String,
    /// The PyTorch op the kernel is built around. None for the fold of a cache,
    /// several ops under a name of its own.
    pub main_op: Option<String>,
    /// Kernels with one nest have the same number.
    pub group: Option<usize>,
    /// Tells equal kernels of all programs, as twelve digits.
    pub key: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    pub kind: OpKind,
    /// The PyTorch op, as `aten.linear.default`.
    pub target: String,
    pub args: Args,
    pub results: Vec<ValueId>,
    pub name: String,
    /// The op of the kernel it is, or does a part of; None for an op that a
    /// rewrite added.
    pub of: Option<OpId>,
    /// The share of a sparse operand's elements that are not zero.
    pub outlier_rate: f64,
    /// Whether the graph's metadata tells that this is a cast between floats.
    pub float_cast: bool,
    /// None in a loop, a pass or a nest's branch: the op around it tells.
    pub layer: Option<LayerId>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    pub name: String,
    pub shape: Vec<i64>,
    /// The dtype arithmetic on the value uses.
    pub computed_as: Dtype,
    /// The dtype it has in memory: another one when the value is quantized.
    pub stored_as: Dtype,
    pub source: Source,
    pub memory: Memory,
}

/// Where a value lies once the program has loop nests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Memory {
    Dram,
    Chip,
    /// An index or a condition the CPU computes; it has no shape.
    Number,
    /// Without an address: a table a unit is set up with, what one op of a pass
    /// gives another, a tensor of one element that the CPU keeps.
    #[default]
    Unplaced,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Op(OpId),
    Input,
    /// Another read of an earlier input, with a tile of its own.
    SecondRead(ValueId),
    /// Computed from no input. `entries` holds the contents of a code table
    /// the planner looks into, and is empty for every other constant.
    Constant {
        entries: Vec<f64>,
    },
    /// A tensor the module stores.
    Weight {
        path: String,
        /// It is a buffer of the KV cache.
        cache: bool,
        /// The element of one that holds one and is no table, else None.
        element: Arg,
        /// The number its elements count up from one by one, when the op that
        /// made it says so.
        counts_from: Option<i64>,
        /// What one holds that a nest brings along, which the module does not
        /// store.
        brought: Option<Contents>,
    },
}

/// Every element is `fill`, but in the tiles of a causal mask those of the keys
/// a row sees are zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contents {
    pub fill: f64,
    /// Of a causal mask: how many more keys each tile sees than the one before.
    /// The last row of the first one sees that many.
    pub more_keys: Option<i64>,
}

/// A dtype's name and width. Held inline: values are compared by dtype in the
/// planner's inner loops.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Dtype {
    name: [u8; Self::LONGEST],
    length: u8,
    pub bits: u8,
}

/// The arguments an op was given, named as in its schema.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Args {
    given: Vec<(String, Arg)>,
    /// How many, from the first, were given by place.
    positional: usize,
    /// What the schema has for those that need not be given, where not None.
    defaults: Vec<(String, Arg)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    Value(ValueId),
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    Dtype(Dtype),
    /// A memory format, layout or device of PyTorch: its type and its name.
    Torch {
        kind: String,
        name: String,
    },
    /// Start, stop and step.
    Slice(Box<[Arg; 3]>),
    List(Vec<Arg>),
}

/// What an op does, with the arguments the planner asks for. Dims count from
/// the front.
#[derive(Clone, Debug, PartialEq)]
pub enum OpKind {
    /// Another shape for the same elements in the same order.
    View,
    /// A view that also names a result dense that was not.
    AsStrided,
    Clone {
        contiguous: bool,
    },
    Expand,
    Repeat,
    Permute {
        order: Vec<usize>,
    },
    /// One index of a dim, which the result does not have.
    Select {
        dim: usize,
    },
    Slice {
        dim: usize,
        start: i64,
        step: i64,
    },
    /// `fill` around the value; a negative side cuts elements off.
    Pad {
        before: Vec<i64>,
        after: Vec<i64>,
        fill: f64,
    },
    Cat {
        dim: usize,
    },
    Cast,
    /// `exp`, `abs`, `relu`.
    Unary,
    /// A function the vector unit approximates by polynomials.
    Activation {
        elementwise: bool,
    },
    Neg,
    Sqrt,
    Rsqrt,
    Reciprocal,
    Pow {
        exponent: f64,
    },
    Add,
    Sub,
    Mul,
    Div {
        rounded: bool,
    },
    /// Any other op that works element by element.
    Elementwise,
    Softmax {
        dim: usize,
    },
    /// Layer or RMS norm over the last `dims` dims.
    Norm {
        rms: bool,
        dims: usize,
    },
    GroupNorm,
    BatchNorm,
    Reduce {
        how: Reduction,
        dims: Vec<usize>,
        keep: bool,
    },
    Pool(Pool),
    /// A conv or pool that slides over other than two dims.
    OtherWindow,
    Quantize(Blocks),
    Dequantize(Blocks),
    BlockQuantize {
        blocks: Blocks,
        /// The largest share of the elements it may move to a sparse matrix,
        /// for a quantize that makes one.
        outliers: Option<f64>,
        /// It makes zero points too.
        affine: bool,
    },
    Gemm(Gemm),
    Conv(Conv),
    SparseProduct,
    Attention,
    /// A group of ops with its plan, until its loop nest stands in its place.
    /// Its arguments are what it reads, in the order of the kernel's inputs.
    Kernel(Box<Planned>),
    /// The same for a flash attention: the kernel, which has the moves of its
    /// operands too, and the plan.
    AttentionKernel(Box<Program>, Box<PlannedAttention>),
    /// Memory for a tensor: with slots, for that many tiles in turn.
    Buffer {
        slots: i64,
        bank: Option<Bank>,
        /// Elements behind each tile that a unit writes over.
        spare: i64,
    },
    /// A part of a buffer. Its starts are arguments, constant or computed;
    /// `dropped` are the dims of one element it leaves out.
    Window {
        sizes: Vec<i64>,
        steps: Vec<i64>,
        dropped: Vec<usize>,
    },
    /// Copies a block of DRAM into a tile.
    Load(Copy),
    /// Copies a tile into a block of DRAM.
    Store(Copy),
    /// Has the op that computes its first argument write it into the second.
    Insert,
    Pass(Box<Pass>),
    /// Its arguments are what it carries from step to step, the index first.
    Loop {
        body: BodyId,
        start: i64,
        end: i64,
        step: i64,
    },
    Branch {
        yes: BodyId,
        no: BodyId,
    },
    /// Arithmetic of the CPU on numbers.
    Number(Arithmetic),
    /// A step number into one index per loop, the last one fastest.
    Unravel {
        lengths: Vec<i64>,
    },
    /// The one element of a tensor as a number.
    ReadNumber,
    /// The CPU runs it on whole tensors.
    Host {
        /// It does arithmetic, and not only moves elements.
        computes: bool,
    },
    /// No rule plans it.
    Other,
}

/// What the planner found for a kernel. Python keeps it from the search on and
/// hands it back with the program.
#[pyclass(frozen, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    /// The kernel as the plan has it. Its results are those of the kernel.
    pub program: Program,
    pub plan: Plan,
    /// The axes a tile may cut.
    pub axes: Vec<usize>,
}

/// The same for a flash attention.
#[pyclass(frozen, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedAttention {
    pub request: Attention,
    pub plan: AttentionPlan,
}

/// The buffers of one layer that share a bank group, each at its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bank {
    pub group: i64,
    pub place: i64,
}

/// What a copy does besides moving a block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Copy {
    /// The dim of the DRAM tensor that each dim of the tile is; empty when
    /// they are the same.
    pub order: Vec<usize>,
    /// How far the tile starts ahead of the tensor along each dim, and what
    /// fills it there.
    pub pad: Vec<i64>,
    pub fill: f64,
    /// The elements moved along each dim, when they can be fewer than the
    /// tile's.
    pub count: Vec<Arg>,
    /// The share of a sparse tensor's entries that are there.
    pub filled: Option<f64>,
}

/// One dispatch: the ops its units run on a tile. The results of its body are
/// its own.
#[derive(Clone, Debug, PartialEq)]
pub struct Pass {
    /// What it is called in the IR.
    pub name: String,
    pub body: BodyId,
    pub units: Units,
    pub price: Price,
    pub cut: Option<Cut>,
    /// The most slots a buffer of the kernel has.
    pub slots: i64,
    /// The memory its units use for themselves, by the name of its argument.
    pub scratch: Vec<(String, ValueId)>,
}

/// How a unit runs its tile, for the runtime.
#[derive(Clone, Debug, PartialEq)]
pub enum Cut {
    /// The place in the order and the blocks of each loop of the array (FX, FY,
    /// OX, OY, OC, IC, ON), at each level (`plan::Mapping`).
    Mapped {
        orders: Vec<[i64; 4]>,
        blocks: Vec<[i64; 4]>,
    },
    /// The elements of a tile and the steps, by loop.
    Grid { tile: Vec<i64>, grid: Vec<i64> },
}

/// An operator on numbers, as Python computes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arithmetic {
    Add,
    Sub,
    Mul,
    FloorDiv,
    Mod,
    Equal,
    NotEqual,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    And,
    Or,
    /// The second argument if the first holds, else the third.
    Select,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Mean,
    Max,
    /// One the reducer does not compute.
    Other,
}

/// The dims a scale is given along, and how many elements share one. Without
/// `size` there is one scale per element of these dims.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Blocks {
    pub dims: Vec<usize>,
    pub size: Option<i64>,
}

/// A linear or matmul: how its last two dims are stored, and the elements of
/// the reduction that share a scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gemm {
    pub linear: bool,
    /// The input is stored `[reduction, rows]`.
    pub input_swapped: bool,
    /// The weight is stored `[features, reduction]`.
    pub weight_swapped: bool,
    /// The result is stored `[features, rows]`.
    pub result_swapped: bool,
    pub block: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conv {
    pub window: Window,
    pub groups: i64,
    pub channels_last: bool,
    pub block: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pool {
    pub max: bool,
    pub channels_last: bool,
    pub window: Window,
    /// The window follows from the size of its result.
    pub adaptive: bool,
}

/// A window over rows and columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub size: [i64; 2],
    pub stride: [i64; 2],
    pub padding: [i64; 2],
    pub dilation: [i64; 2],
}

/// A group of ops that is planned as one.
#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: String,
    /// Its inputs are all it reads, in the order the kernel takes them.
    pub body: Body,
    pub sparse_source: Option<SparseSource>,
    pub sparse_reader: Option<SparseReader>,
}

impl Kernel {
    /// Reads the kernel `extract_kernel` (`adapter.py`) took from a graph, as
    /// all of a program of its own.
    pub fn from_fx(kernel: &Bound<'_, PyAny>) -> Result<(Program, Self), Refusal> {
        let fx: FxKernel = kernel
            .extract()
            .map_err(|e| Refusal::invalid(format!("kernel: {e}")))?;
        let program = Program::from_fx(&fx.program)?;
        let source = |(rows, reduction, entries)| SparseSource {
            rows,
            reduction,
            entries,
        };
        let reader = |(slices, row_blocks)| SparseReader { slices, row_blocks };
        let kernel = Self {
            name: fx.name,
            body: program.main().clone(),
            sparse_source: fx.producer.map(source),
            sparse_reader: fx.consumer.map(reader),
        };
        Ok((program, kernel))
    }
}

/// How the kernel that made this kernel's sparse operand was cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseSource {
    pub rows: i64,
    pub reduction: i64,
    /// The entries one block of rows has room for.
    pub entries: i64,
}

/// How the kernel that reads this kernel's sparse result is cut: its slices
/// of the reduction, and the blocks of rows the matrix is packed in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseReader {
    pub slices: i64,
    pub row_blocks: i64,
}

/// The arguments that name a table of the unit, which no tile copies.
pub const TABLE_ARGUMENTS: [&str; 8] = [
    "code",
    "input_code",
    "weight_code",
    "output_code",
    "qmap",
    "input_qmap",
    "output_qmap",
    "scale_qmap",
];

/// The arguments of `quantize_mx` whose None PyTorch does not take for the
/// schema's: it keeps them.
const WITHOUT_DEFAULT: [&str; 2] = ["scale_qmap", "output_code"];

/// The arguments that name a table of another dtype's codes.
pub const CODE_TABLES: [&str; 4] = ["qmap", "input_qmap", "output_qmap", "scale_qmap"];

const ACTIVATIONS: [&str; 17] = [
    "gelu",
    "silu",
    "tanh",
    "sigmoid",
    "hardsigmoid",
    "hardswish",
    "mish",
    "softplus",
    "log_sigmoid",
    "selu",
    "celu",
    "elu",
    "hardshrink",
    "hardtanh",
    "leaky_relu",
    "softshrink",
    "threshold",
];

/// Activations the rules on elementwise ops do not cover.
const OTHER_ACTIVATIONS: [&str; 6] = [
    "selu",
    "celu",
    "log_sigmoid",
    "hardshrink",
    "softshrink",
    "threshold",
];

/// Elementwise ops without a kind of their own.
const ELEMENTWISE: [&str; 51] = [
    "acos",
    "acosh",
    "addcdiv",
    "addcmul",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "bitwise_and",
    "bitwise_not",
    "bitwise_or",
    "bitwise_xor",
    "ceil",
    "clamp",
    "cos",
    "cosh",
    "eq",
    "erf",
    "expm1",
    "floor",
    "fmod",
    "ge",
    "gt",
    "isinf",
    "isnan",
    "le",
    "lerp",
    "log",
    "log10",
    "log1p",
    "log2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "lt",
    "maximum",
    "minimum",
    "native_dropout",
    "ne",
    "remainder",
    "round",
    "rsub",
    "sign",
    "sin",
    "sinh",
    "tan",
    "trunc",
    "vmap",
    "where",
];

impl Program {
    /// Reads a graph with its kernels planned (`extract_program`), or the graph
    /// of one kernel (`extract_kernel`, `adapter.py`).
    pub fn from_fx(graph: &Bound<'_, PyAny>) -> Result<Self, Refusal> {
        let fx: FxProgram = graph
            .extract()
            .map_err(|e| Refusal::invalid(format!("graph: {e}")))?;
        let mut program = Self {
            ops: vec![],
            values: fx.values.into_iter().map(Value::from).collect(),
            bodies: vec![Body::default(); fx.bodies.len()],
            layers: fx.layers,
        };
        let mut bodies: Vec<_> = fx.bodies.into_iter().map(Some).collect();
        // By value: it stands for itself, or its op has been read.
        let stored = |value: &Value| matches!(value.source, Source::Weight { .. });
        let mut made: Vec<_> = program.values.iter().map(stored).collect();
        program.read_body(0, &mut bodies, &mut made)?;
        if let Some(v) = made.iter().position(|&made| !made) {
            return Err(Refusal::invalid(format!(
                "no op makes {}",
                program.values[v].name
            )));
        }
        Ok(program)
    }

    /// Reads the ops of a body and, behind each op, those of the bodies it
    /// runs, so that ops are numbered in the order they run.
    fn read_body(
        &mut self,
        id: BodyId,
        bodies: &mut Vec<Option<FxBody<'_>>>,
        made: &mut Vec<bool>,
    ) -> Result<(), Refusal> {
        let fx = bodies.get_mut(id).and_then(Option::take);
        let fx = fx.ok_or_else(|| Refusal::invalid(format!("no op runs body {id} alone")))?;
        for &input in &fx.inputs {
            *made.get_mut(input).ok_or_else(|| unknown(input))? = true;
        }
        self.bodies[id].inputs = fx.inputs;
        for op in fx.ops {
            let runs = op.bodies.clone();
            let name = op.name.clone();
            let results = self.append(id, op, made)?;
            for body in runs {
                self.read_body(body, bodies, made)
                    .map_err(|e| e.under(&name))?;
            }
            for v in results {
                made[v] = true;
            }
        }
        let results = fx.results.iter().flat_map(|arg| {
            let one = std::iter::once(arg).chain(arg.items());
            one.filter_map(Arg::id)
        });
        if let Some(v) = results.into_iter().find(|&v| made.get(v) != Some(&true)) {
            return Err(unknown(v));
        }
        self.bodies[id].results = fx.results;
        Ok(())
    }

    /// Adds an op behind the last one of a body, once everything it reads is
    /// `made`. Returns its results.
    fn append(
        &mut self,
        body: BodyId,
        fx: FxOp<'_>,
        made: &[bool],
    ) -> Result<Vec<ValueId>, Refusal> {
        let args = Args {
            positional: fx.positional.min(fx.args.len()),
            given: fx.args,
            defaults: fx.defaults,
        };
        let unmade = args.values().find(|&(_, v)| made.get(v) != Some(&true));
        if let Some((_, v)) = unmade {
            return Err(Refusal::invalid(format!(
                "{} reads value {v} before it is made",
                fx.name
            )));
        }
        let results: Option<Vec<_>> = fx.results.into_iter().collect();
        let results = results.ok_or_else(|| {
            Refusal::unbuilt(format!(
                "a result of {} is never read; such an op is not built",
                fx.name
            ))
        })?;
        let kind = match (fx.plan, &*fx.bodies) {
            (Some(FxPlan::Kernel(plan)), []) => OpKind::Kernel(Box::new(plan)),
            (Some(FxPlan::Attention(plan, kernel)), []) => {
                let (kernel, _) = Kernel::from_fx(&kernel)?;
                OpKind::AttentionKernel(Box::new(kernel), Box::new(plan))
            }
            (None, &[yes, no]) => OpKind::Branch { yes, no },
            (None, []) => ArgumentReader {
                op: &fx.name,
                target: &fx.target,
                args: &args,
                values: &self.values,
            }
            .kind()?,
            _ => {
                return Err(Refusal::invalid(format!(
                    "{} has no bodies that fit it",
                    fx.name
                )))
            }
        };
        let id = self.next_op();
        for &v in &results {
            if made.get(v) != Some(&false) || self.maker(v).is_some() {
                return Err(Refusal::invalid(format!(
                    "{} is not the one op that makes value {v}",
                    fx.name
                )));
            }
            self.values[v].source = Source::Op(id);
        }
        self.ops.push(Op {
            kind,
            target: fx.target,
            args,
            results: results.clone(),
            name: fx.name,
            of: Some(id),
            outlier_rate: fx.outlier_rate,
            float_cast: fx.float_cast,
            layer: fx.layer,
        });
        let on_host = fx.computes.filter(|_| !self.is_alias(id));
        let kind = &mut self[id].kind;
        if let (Some(computes), true) = (on_host, *kind != OpKind::ReadNumber) {
            *kind = OpKind::Host { computes };
        }
        self.bodies[body].order.push(id);
        Ok(results)
    }
}

impl Program {
    pub fn main(&self) -> &Body {
        &self.bodies[0]
    }
    pub fn main_mut(&mut self) -> &mut Body {
        &mut self.bodies[0]
    }

    /// A copy of a body without the rest of the program, its ops numbered from
    /// the first.
    pub fn alone(&self, body: &Body) -> Result<Self, Refusal> {
        let made = body.order.iter().flat_map(|&op| &self[op].results);
        let mut kept: Vec<ValueId> = body.inputs.iter().chain(made).copied().collect();
        kept.sort_unstable();
        let read = body.order.iter().flat_map(|&op| self[op].operands());
        let mut named = read.chain(body.results.iter().filter_map(Arg::id));
        if let Some(v) = named.find(|v| kept.binary_search(v).is_err()) {
            return Err(unknown(v));
        }
        let new = |v: ValueId| kept.partition_point(|&other| other < v);
        let all = |ids: &[ValueId]| ids.iter().map(|&v| new(v)).collect::<Vec<_>>();
        let mut values: Vec<_> = kept.iter().map(|&v| self.values[v].clone()).collect();
        for &input in &body.inputs {
            let source = &mut values[new(input)].source;
            *source = match std::mem::replace(source, Source::Input) {
                Source::Op(_) => Source::Input,
                Source::SecondRead(first) => Source::SecondRead(new(first)),
                other => other,
            };
        }
        let ops = body.order.iter().zip(0..).map(|(&old, place)| {
            let mut op = self[old].clone();
            op.results = all(&op.results);
            op.args.rename(new);
            op.of = Some(OpId(place));
            op
        });
        let ops: Vec<_> = ops.collect();
        let order: Vec<_> = (0..ops.len() as u32).map(OpId).collect();
        for (&id, op) in order.iter().zip(&ops) {
            for &result in &op.results {
                values[result].source = Source::Op(id);
            }
        }
        let mut results = body.results.clone();
        for result in &mut results {
            if let Arg::Value(v) = result {
                *v = new(*v);
            }
        }
        let inputs = all(&body.inputs);
        Ok(Self {
            ops,
            values,
            bodies: vec![Body {
                order,
                inputs,
                results,
            }],
            layers: vec![],
        })
    }

    /// Every op with the body it is in, in the order they run.
    pub fn run_order(&self) -> Vec<(BodyId, OpId)> {
        let mut order = Vec::with_capacity(self.ops.len());
        self.add_run_order(0, &mut order);
        order
    }
    fn add_run_order(&self, body: BodyId, order: &mut Vec<(BodyId, OpId)>) {
        for &op in &self.bodies[body].order {
            order.push((body, op));
            for inner in self[op].bodies() {
                self.add_run_order(inner, order);
            }
        }
    }

    /// The program's own ops with its inputs and weights where the model has
    /// them: ahead of the first reader and of every value behind.
    pub fn steps(&self) -> Vec<Step> {
        let inner: HashSet<_> = self.bodies[1..].iter().flat_map(|b| &b.inputs).collect();
        let given = |v: &ValueId| self.maker(*v).is_none() && !inner.contains(v);
        let mut given = (0..self.values.len()).filter(given).peekable();
        let mut steps = vec![];
        for &op in &self.main().order {
            let last = self.reads(op).into_iter().chain(self.last_made(op)).max();
            while let Some(v) = given.next_if(|&v| Some(v) <= last) {
                steps.push(Step::Given(v));
            }
            steps.push(Step::Op(op));
        }
        steps.extend(given.map(Step::Given));
        steps
    }

    /// The last value an op makes, in the bodies it runs too.
    fn last_made(&self, op: OpId) -> Option<ValueId> {
        let op = &self[op];
        let inner = op.bodies().map(|body| &self.bodies[body]).flat_map(|body| {
            let made = body.order.iter().filter_map(|&op| self.last_made(op));
            made.chain(body.inputs.iter().copied())
        });
        inner.chain(op.results.iter().copied()).max()
    }

    /// Numbers ops and values anew, in the order of these steps, and drops
    /// those the program has no more. A body that no op runs may list ops of
    /// the others.
    pub fn renumber(&mut self, steps: &[Step]) {
        let mut run = Numbering::default();
        for step in steps {
            match *step {
                Step::Given(v) => run.values.push(v),
                Step::Op(op) => {
                    run.main.push(op);
                    run.add(self, op);
                }
            }
        }
        let mut new = vec![ValueId::MAX; self.values.len()];
        for (id, &v) in run.values.iter().enumerate() {
            new[v] = id;
        }
        let new = |v: ValueId| new[v];
        let mut ops: Vec<_> = std::mem::take(&mut self.ops)
            .into_iter()
            .map(Some)
            .collect();
        let mut values: Vec<_> = std::mem::take(&mut self.values)
            .into_iter()
            .map(Some)
            .collect();
        self.values = run
            .values
            .iter()
            .filter_map(|&v| values[v].take())
            .collect();
        self.bodies[0].order = run.main;
        let mut places = vec![None; ops.len()];
        for old in run.ops {
            let Some(mut op) = ops[old.index()].take() else {
                continue;
            };
            let id = self.next_op();
            places[old.index()] = Some(id);
            op.rename(new);
            op.of = Some(id);
            for result in &mut op.results {
                *result = new(*result);
                self.values[*result].source = Source::Op(id);
            }
            self.ops.push(op);
        }
        for body in &mut self.bodies {
            let order = body.order.iter();
            body.order = order.filter_map(|op| places[op.index()]).collect();
            body.inputs.iter_mut().for_each(|v| *v = new(*v));
            body.results.iter_mut().for_each(|arg| arg.rename(&new));
        }
    }

    /// By value: how many ops and bodies name it.
    pub fn reader_counts(&self) -> Vec<usize> {
        let mut counts = vec![0; self.values.len()];
        let mut count = |read: IndexSet<ValueId>| read.into_iter().for_each(|v| counts[v] += 1);
        for body in &self.bodies {
            for &op in &body.order {
                count(self[op].operands().collect());
            }
            count(body.results.iter().filter_map(Arg::id).collect());
        }
        counts
    }

    /// By value: every step reads it whole, a table of a unit or a value of one
    /// element. It is configured, not copied.
    pub fn read_whole(&self) -> Vec<bool> {
        let mut whole: Vec<_> = self.values.iter().map(|v| v.elements() == 1).collect();
        for &op in self.bodies.iter().flat_map(|body| &body.order) {
            for (name, value) in self[op].args.values() {
                whole[value] |= TABLE_ARGUMENTS.contains(&name);
            }
        }
        whole
    }

    /// The values an op reads from around it, in the order it first reads them:
    /// its arguments, a pass's own memory, and what the bodies it runs read.
    pub fn reads(&self, op: OpId) -> IndexSet<ValueId> {
        let mut reads = IndexSet::new();
        self.add_reads(op, &mut HashSet::new(), &mut reads);
        reads
    }
    fn add_reads(&self, id: OpId, made: &mut HashSet<ValueId>, reads: &mut IndexSet<ValueId>) {
        let op = &self[id];
        reads.extend(op.reads().filter(|v| !made.contains(v)));
        for body in op.bodies().map(|body| &self.bodies[body]) {
            made.extend(&body.inputs);
            for &inner in &body.order {
                self.add_reads(inner, made, reads);
            }
            let results = body.results.iter().filter_map(Arg::id);
            reads.extend(results.filter(|v| !made.contains(v)));
        }
        made.extend(&op.results);
    }

    /// The value whose memory this one lies in: what a window or an alias is made
    /// from, or what an op writes in place.
    pub fn lies_in(&self, value: ValueId) -> Option<ValueId> {
        let maker = self.maker(value)?;
        let op = &self[maker];
        let window = matches!(op.kind, OpKind::Window { .. });
        if window || self.is_alias(maker) {
            return op.operands().next();
        }
        op.written_in_place()
    }

    /// How a value lies in the buffer, input or weight it is a part of.
    pub fn view(&self, value: ValueId) -> Result<View, String> {
        let shape = self.shape(value);
        let Some(source) = self.lies_in(value) else {
            return Ok(View {
                starts: vec![],
                strides: strides(shape),
            });
        };
        let mut view = self.view(source)?;
        let from = self.shape(source);
        let op = self.maker(value).map(|op| &self[op]);
        if let Some(OpKind::Window { steps, dropped, .. }) = op.map(|op| &op.kind) {
            let starts = op.map_or(&[][..], |op| op.args.get("offsets").items());
            let strides = std::mem::take(&mut view.strides);
            view.starts
                .extend(starts.iter().cloned().zip(strides.iter().copied()));
            let kept = (0..strides.len()).filter(|dim| !dropped.contains(dim));
            view.strides = kept.map(|dim| strides[dim] * steps[dim]).collect();
        } else if from != shape {
            let long = |n: &&i64| **n != 1;
            if from.iter().filter(long).eq(shape.iter().filter(long)) {
                // Dims of one element come and go.
                let old = std::mem::take(&mut view.strides);
                let mut kept = old.iter().zip(from).filter(|(_, &n)| n != 1);
                let stride = |&n: &i64| match n {
                    1 => 0,
                    _ => kept.next().map_or(0, |(&stride, _)| stride),
                };
                view.strides = shape.iter().map(stride).collect();
            } else {
                let dense = strides(from);
                let mut dims = from.iter().zip(&view.strides).zip(dense);
                if dims.any(|((&n, &stride), dense)| n != 1 && stride != dense) {
                    let name = &self.values[value].name;
                    return Err(format!("{name} reshapes a non-contiguous view"));
                }
                view.strides = strides(shape);
            }
        }
        Ok(view)
    }

    /// The ops of a pass that a unit runs.
    pub fn prims(&self, body: BodyId) -> impl Iterator<Item = OpId> + '_ {
        let order = self.bodies[body].order.iter().copied();
        order.filter(|&op| !self.is_alias(op))
    }

    /// The kernel whose nest an op is in; None for an op of the model, which is
    /// a layer by itself.
    pub fn nest_of(&self, op: OpId) -> Option<LayerId> {
        let layer = self[op].layer;
        layer.filter(|&layer| self.layers[layer].group.is_some())
    }

    /// The op that gives a dispatch its name; none for a group of ops without
    /// memory of its own.
    pub fn dispatched(&self, pass: &Pass) -> Option<OpId> {
        let mut ops = self.prims(pass.body);
        let first = ops.next()?;
        (ops.next().is_none() || !pass.scratch.is_empty()).then_some(first)
    }

    /// Whether a pass runs several ops as one.
    pub fn is_group(&self, pass: &Pass) -> bool {
        self.bodies[pass.body].order.len() > 1
    }

    /// Whether the CPU computes the op's one element from tensors of one element.
    pub fn is_scalar_work(&self, id: OpId) -> bool {
        let op = &self[id];
        let of_model = matches!(op.target.split('.').next(), Some("aten" | "quantized_ops"));
        let one = |v: ValueId| {
            let value = &self.values[v];
            value.memory == Memory::Number || value.elements() == 1
        };
        let mut results = op.results.iter();
        of_model
            && !op.results.is_empty()
            && results.all(|&v| self.values[v].memory != Memory::Number && one(v))
            && op.operands().all(one)
            && !self.is_alias(id)
            && op.written_in_place().is_none()
    }

    /// Whether an op only gives its operand another name or shape: its result
    /// lies where the operand does.
    pub fn is_alias(&self, op: OpId) -> bool {
        let op = &self[op];
        let (Some(source), Some(&result)) = (op.operands().next(), op.results.first()) else {
            return false;
        };
        let (source, result) = (&self.values[source], &self.values[result]);
        match &op.kind {
            OpKind::View | OpKind::AsStrided => true,
            OpKind::Clone { contiguous } => *contiguous,
            OpKind::Select { dim } => source.shape[*dim] == 1,
            OpKind::Permute { order } => {
                let moved = order.iter().filter(|&&dim| source.shape[dim] != 1);
                moved.is_sorted()
            }
            OpKind::Slice { start, step, .. } => {
                (*start, *step) == (0, 1) && result.shape == source.shape
            }
            OpKind::Expand => result.shape == source.shape,
            OpKind::Pad { before, after, .. } => before.iter().chain(after).all(|&n| n == 0),
            OpKind::Cat { .. } => op.operands().count() == 1,
            OpKind::Cast => result.computed_as == source.computed_as,
            _ => false,
        }
    }
}

/// An op of the program's own body, or an input or a weight between them.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    Given(ValueId),
    Op(OpId),
}

/// The ops, each with its body, and the values of a program in the order they
/// get their numbers.
#[derive(Default)]
struct Numbering {
    /// The ops of the program's own body.
    main: Vec<OpId>,
    ops: Vec<OpId>,
    values: Vec<ValueId>,
}
impl Numbering {
    fn add(&mut self, program: &Program, op: OpId) {
        self.ops.push(op);
        for inner in program[op].bodies() {
            self.values.extend(&program.bodies[inner].inputs);
            for &op in &program.bodies[inner].order {
                self.add(program, op);
            }
        }
        self.values.extend(&program[op].results);
    }
}

/// How a part of a buffer lies in it, counted in elements.
#[derive(Clone, Debug, Default)]
pub struct View {
    /// The starts of the windows, each with what one of it moves by.
    pub starts: Vec<(Arg, i64)>,
    /// How far apart neighbors along each dim are.
    pub strides: Vec<i64>,
}

/// The strides of a dense tensor.
fn strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1; shape.len()];
    for dim in (1..shape.len()).rev() {
        strides[dim - 1] = strides[dim] * shape[dim];
    }
    strides
}

/// How the planner changes a private copy of a kernel. Ids stay; an op that
/// is taken out only leaves the order.
impl Program {
    /// What a cat joins along `dim`, each with where it starts. One value may
    /// be joined several times.
    pub fn pieces(&self, cat: OpId, dim: usize) -> impl Iterator<Item = (ValueId, i64)> + '_ {
        self[cat].operands().scan(0, move |end, piece| {
            let start = *end;
            *end += self.shape(piece)[dim];
            Some((piece, start))
        })
    }
    pub fn maker(&self, value: ValueId) -> Option<OpId> {
        match self.values[value].source {
            Source::Op(op) => Some(op),
            _ => None,
        }
    }
    /// The ops that read a value, in program order.
    pub fn readers(&self, value: ValueId) -> impl Iterator<Item = OpId> + '_ {
        let reads = move |&op: &OpId| self[op].operands().any(|v| v == value);
        self.main().order.iter().copied().filter(reads)
    }
    /// Where an op stands in the order; behind every op when it left it.
    pub fn place(&self, op: OpId) -> usize {
        let order = &self.main().order;
        let place = order.iter().position(|&other| other == op);
        place.unwrap_or(order.len())
    }
    /// The id of the next op put in.
    pub fn next_op(&self) -> OpId {
        OpId(self.ops.len() as u32)
    }
    /// What an op does to the tensors it reads, also when the CPU runs it.
    pub fn kind(&self, op: OpId) -> Result<OpKind, Refusal> {
        let op = &self[op];
        ArgumentReader {
            op: &op.name,
            target: &op.target,
            args: &op.args,
            values: &self.values,
        }
        .kind()
    }
    /// Puts an op that makes `made` at this place of the order.
    pub fn insert(&mut self, place: usize, op: Op, made: Vec<Value>) -> OpId {
        let id = self.add(op, made);
        self.main_mut().order.insert(place, id);
        id
    }
    /// Adds an op that makes `made` and stands in no body yet.
    pub fn add(&mut self, mut op: Op, made: Vec<Value>) -> OpId {
        let id = self.next_op();
        let first = self.values.len();
        op.results = (first..first + made.len()).collect();
        self.values.extend(made.into_iter().map(|value| Value {
            source: Source::Op(id),
            ..value
        }));
        self.ops.push(op);
        id
    }
    /// What an op of PyTorch with these arguments does.
    pub fn read_kind(&self, target: &str, args: &Args) -> Result<OpKind, Refusal> {
        ArgumentReader {
            op: target,
            target,
            args,
            values: &self.values,
        }
        .kind()
    }
    pub fn add_input(&mut self, input: Value) -> ValueId {
        let id = self.values.len();
        self.values.push(input);
        self.main_mut().inputs.push(id);
        id
    }
}

/// What an op that computes nothing does. Zero pads and slices of everything
/// are moves here and views too.
impl Program {
    pub fn shape(&self, value: ValueId) -> &[i64] {
        &self.values[value].shape
    }
    /// The operand an op works on, which its first argument names.
    pub fn source(&self, op: OpId) -> Option<ValueId> {
        self[op].operands().next()
    }
    fn resized(&self, op: OpId) -> bool {
        let shape = |v| self.shape(v);
        self.source(op).map(shape) != self[op].results.first().map(|&v| shape(v))
    }
    pub fn moves_data(&self, op: OpId) -> bool {
        match &self[op].kind {
            OpKind::Slice { .. } | OpKind::Pad { .. } => true,
            OpKind::Permute { order } => self
                .source(op)
                .is_some_and(|source| reorders(order, self.shape(source))),
            _ => false,
        }
    }
    pub fn is_view(&self, op: OpId) -> bool {
        match &self[op].kind {
            OpKind::View => true,
            OpKind::Clone { contiguous } => *contiguous,
            OpKind::Permute { .. } => !self.moves_data(op),
            OpKind::Select { dim } => self
                .source(op)
                .is_some_and(|source| self.shape(source)[*dim] == 1),
            OpKind::Slice { .. } | OpKind::Expand => !self.resized(op),
            OpKind::Pad { before, after, .. } => before.iter().chain(after).all(|&n| n == 0),
            OpKind::Cast => self.source(op).is_some_and(|source| {
                let result = &self.values[self[op].results[0]];
                self.values[source].computed_as == result.computed_as
            }),
            _ => false,
        }
    }
    pub fn is_broadcast(&self, op: OpId) -> bool {
        matches!(self[op].kind, OpKind::Expand | OpKind::Repeat) && !self.is_view(op)
    }
    /// The dims a reduction reduces, and whether it keeps them with one
    /// element. An average pool to one element is one too, but for the pool
    /// that opens a kernel.
    pub fn reduces(&self, op: OpId) -> Option<(Vec<usize>, bool)> {
        match &self[op].kind {
            OpKind::Reduce { dims, keep, .. } => Some((dims.clone(), *keep)),
            OpKind::Pool(pool)
                if pool.adaptive && !pool.max && self.main().order.first() != Some(&op) =>
            {
                let rows = if pool.channels_last { 1 } else { 2 };
                let shape = self.shape(self[op].results[0]);
                let one = shape[rows..rows + 2] == [1, 1];
                one.then(|| (vec![rows, rows + 1], true))
            }
            _ => None,
        }
    }
    pub fn is_permute(&self, op: OpId) -> bool {
        matches!(self[op].kind, OpKind::Permute { .. })
    }
    /// A view that only adds or drops dims of one element.
    pub fn is_unit_view(&self, op: OpId) -> bool {
        let long = |v| self.shape(v).iter().filter(|&&n| n > 1);
        self.is_view(op)
            && self
                .source(op)
                .is_some_and(|source| long(source).eq(long(self[op].results[0])))
    }
}

/// Whether a permute changes the order of the dims longer than one.
pub fn reorders(order: &[usize], shape: &[i64]) -> bool {
    let long = order.iter().filter(|&&dim| shape[dim] > 1);
    !long.is_sorted()
}

impl Index<OpId> for Program {
    type Output = Op;
    fn index(&self, id: OpId) -> &Op {
        &self.ops[id.0 as usize]
    }
}

impl IndexMut<OpId> for Program {
    fn index_mut(&mut self, id: OpId) -> &mut Op {
        &mut self.ops[id.0 as usize]
    }
}

impl Value {
    pub fn elements(&self) -> i64 {
        self.shape.iter().product()
    }
}

impl Op {
    /// An op that no layer has yet and nothing names.
    pub fn new(kind: OpKind, target: &str, args: Args) -> Self {
        Self {
            kind,
            target: target.to_owned(),
            args,
            results: vec![],
            name: String::new(),
            of: None,
            outlier_rate: 0.,
            float_cast: false,
            layer: None,
        }
    }
    /// What it reads itself: its arguments, and a pass its own memory.
    pub fn reads(&self) -> impl Iterator<Item = ValueId> + '_ {
        let scratch = match &self.kind {
            OpKind::Pass(pass) => &pass.scratch[..],
            _ => &[],
        };
        self.operands().chain(scratch.iter().map(|(_, v)| *v))
    }
    /// Names other values in place of those it reads.
    pub fn rename(&mut self, new: impl Fn(ValueId) -> ValueId) {
        self.args.rename(&new);
        match &mut self.kind {
            OpKind::Load(copy) | OpKind::Store(copy) => {
                copy.count.iter_mut().for_each(|arg| arg.rename(&new));
            }
            OpKind::Pass(pass) => pass.scratch.iter_mut().for_each(|(_, v)| *v = new(*v)),
            _ => {}
        }
    }
    pub fn operands(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.args.values().map(|(_, value)| value)
    }
    /// The bodies it runs.
    pub fn bodies(&self) -> impl Iterator<Item = BodyId> {
        let bodies = match &self.kind {
            OpKind::Loop { body, .. } => [Some(*body), None],
            OpKind::Pass(pass) => [Some(pass.body), None],
            OpKind::Branch { yes, no } => [Some(*yes), Some(*no)],
            _ => [None, None],
        };
        bodies.into_iter().flatten()
    }
    /// The value it writes into and gives back, for one that has no memory of
    /// its own.
    pub fn written_in_place(&self) -> Option<ValueId> {
        let writes = matches!(self.symbol(), "copy_" | "index_put_");
        self.operands().next().filter(|_| writes)
    }
    /// Its name without the overload, as `aten::linear`.
    pub fn schema_name(&self) -> String {
        let mut parts = self.target.split('.');
        match (parts.next(), parts.next()) {
            (Some(space), Some(name)) => format!("{space}::{name}"),
            _ => self.target.clone(),
        }
    }
    /// Its name without namespace and overload, as the refusals write it.
    pub fn symbol(&self) -> &str {
        self.target.split('.').nth(1).unwrap_or(&self.target)
    }
}

impl Args {
    pub fn positional<'a>(given: impl IntoIterator<Item = (&'a str, Arg)>) -> Self {
        let given = given.into_iter().map(|(name, arg)| (name.to_owned(), arg));
        let given: Vec<_> = given.collect();
        Self {
            positional: given.len(),
            given,
            defaults: vec![],
        }
    }
    /// Tells what the schema has for an argument not given.
    pub fn or_default(mut self, name: &str, arg: Arg) -> Self {
        self.defaults.push((name.to_owned(), arg));
        self
    }
    /// Gives an argument the op already has another value.
    pub fn set(&mut self, name: &str, arg: Arg) {
        let slot = self.given.iter_mut().find(|(n, _)| n == name);
        if let Some((_, old)) = slot {
            *old = arg;
        }
    }
    /// Adds an argument behind all others: by position, unless one is given by
    /// name.
    pub fn push(&mut self, name: &str, arg: Arg) {
        self.positional += usize::from(self.positional == self.given.len());
        self.given.push((name.to_owned(), arg));
    }
    /// Gives an argument by name.
    pub fn name(&mut self, name: &str, arg: Arg) {
        self.set(name, arg.clone());
        if !self.given.iter().any(|(n, _)| n == name) {
            self.given.push((name.to_owned(), arg));
        }
    }
    /// These arguments by position, and the others behind them by name.
    pub fn led_by<const N: usize>(self, first: [(&str, Arg); N]) -> Self {
        let mut args = Self::positional(first);
        args.defaults = self.defaults;
        for (name, arg) in self.given {
            if *args.get(&name) == Arg::None && !args.given.iter().any(|(n, _)| *n == name) {
                args.given.push((name, arg));
            }
        }
        args
    }
    /// Adds an argument by name.
    pub fn push_named(&mut self, name: &str, arg: Arg) {
        self.given.push((name.to_owned(), arg));
    }
    /// Takes an argument out.
    pub fn remove(&mut self, name: &str) {
        if let Some(place) = self.given.iter().position(|(n, _)| n == name) {
            self.given.remove(place);
            self.positional -= usize::from(place < self.positional);
        }
    }
    /// Tells what the schema has for an argument that is not given.
    pub fn push_default(&mut self, name: &str, arg: Arg) {
        self.defaults.push((name.to_owned(), arg));
    }
    /// Puts an argument in place of every value the op reads, in order.
    pub fn replace_values(&mut self, mut next: impl FnMut() -> Arg) {
        let args = self.given.iter_mut().map(|(_, arg)| arg);
        for arg in args.flat_map(|arg| match arg {
            Arg::List(items) => items.iter_mut(),
            one => std::slice::from_mut(one).iter_mut(),
        }) {
            if matches!(arg, Arg::Value(_)) {
                *arg = next();
            }
        }
    }
    /// Leaves out the arguments that say what the schema has without them. By
    /// place only the last can be left out.
    pub fn without_defaults(mut self) -> Self {
        for at in (0..self.given.len()).rev() {
            let last = at + 1 == self.positional;
            if at < self.positional && !last {
                break;
            }
            let (name, arg) = &self.given[at];
            let default = self.defaults.iter().find(|(n, _)| n == name);
            let default = default.map_or(&Arg::None, |(_, arg)| arg);
            if arg != default || WITHOUT_DEFAULT.contains(&&**name) {
                continue;
            }
            self.given.remove(at);
            self.positional -= usize::from(last);
        }
        self
    }
    /// Names other values in place of those the op reads.
    pub fn rename(&mut self, new: impl Fn(ValueId) -> ValueId) {
        self.given.iter_mut().for_each(|(_, arg)| arg.rename(&new));
    }
    /// The argument of this name, `Arg::None` when it was not given.
    pub fn get(&self, name: &str) -> &Arg {
        self.given
            .iter()
            .find(|(n, _)| n == name)
            .map_or(&Arg::None, |(_, arg)| arg)
    }
    pub fn by_place(&self) -> &[(String, Arg)] {
        &self.given[..self.positional]
    }
    pub fn by_name(&self) -> &[(String, Arg)] {
        &self.given[self.positional..]
    }
    pub fn given(&self) -> &[(String, Arg)] {
        &self.given
    }
    /// All arguments, those not given with the schema's default.
    pub fn all(&self) -> impl Iterator<Item = &(String, Arg)> {
        let is_given = |name: &String| self.given.iter().any(|(n, _)| n == name);
        let left_out = self.defaults.iter().filter(move |(n, _)| !is_given(n));
        self.given.iter().chain(left_out)
    }
    /// Every value named, in order, with the argument that names it.
    pub fn values(&self) -> impl Iterator<Item = (&str, ValueId)> {
        self.given.iter().flat_map(|(name, arg)| {
            std::iter::once(arg)
                .chain(arg.items())
                .filter_map(|a| Some((name.as_str(), a.id()?)))
        })
    }
}

impl OpKind {
    pub fn is_product(&self) -> bool {
        matches!(self, Self::Gemm(_) | Self::Conv(_))
    }
    /// It does arithmetic, and not only moves elements.
    pub fn computes(&self) -> bool {
        !matches!(
            self,
            Self::View
                | Self::AsStrided
                | Self::Clone { .. }
                | Self::Expand
                | Self::Repeat
                | Self::Permute { .. }
                | Self::Select { .. }
                | Self::Slice { .. }
                | Self::Pad { .. }
                | Self::Cat { .. }
                | Self::Cast
        )
    }
    pub fn packs_outliers(&self) -> bool {
        matches!(
            self,
            Self::BlockQuantize {
                outliers: Some(_),
                ..
            }
        )
    }
    /// Each element of the result depends on one element of each operand. A
    /// cast is one only between floats, which its values tell.
    pub fn elementwise(&self) -> bool {
        matches!(
            self,
            Self::Unary
                | Self::Activation { elementwise: true }
                | Self::Neg
                | Self::Sqrt
                | Self::Rsqrt
                | Self::Reciprocal
                | Self::Pow { .. }
                | Self::Add
                | Self::Sub
                | Self::Mul
                | Self::Div { .. }
                | Self::Quantize(_)
                | Self::Dequantize(_)
                | Self::Elementwise
        )
    }
}

impl Arg {
    pub fn ints(items: &[i64]) -> Self {
        Self::List(items.iter().map(|&n| Self::Int(n)).collect())
    }
    pub fn id(&self) -> Option<ValueId> {
        match self {
            Self::Value(v) => Some(*v),
            _ => None,
        }
    }
    /// Names other values in place of those it names.
    pub fn rename(&mut self, new: &impl Fn(ValueId) -> ValueId) {
        match self {
            Self::Value(v) => *v = new(*v),
            Self::List(items) => items.iter_mut().for_each(|item| item.rename(new)),
            _ => {}
        }
    }
    pub fn items(&self) -> &[Self] {
        match self {
            Self::List(items) => items,
            _ => &[],
        }
    }
    pub fn int(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            Self::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }
    fn number(&self) -> Option<f64> {
        match self {
            Self::Float(x) => Some(*x),
            _ => self.int().map(|n| n as f64),
        }
    }
}

impl Dtype {
    const LONGEST: usize = 30;

    pub fn new(name: &str, bits: u8) -> Option<Self> {
        let mut held = [0; Self::LONGEST];
        held.get_mut(..name.len())?.copy_from_slice(name.as_bytes());
        Some(Self {
            name: held,
            length: name.len() as u8,
            bits,
        })
    }
    pub fn is_float(&self) -> bool {
        self.name().starts_with("float") || self.name().starts_with("bfloat")
    }
    pub fn name(&self) -> &str {
        std::str::from_utf8(&self.name[..usize::from(self.length)]).unwrap_or_default()
    }
}

impl fmt::Debug for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.name(), self.bits)
    }
}

fn unknown(value: ValueId) -> Refusal {
    Refusal::invalid(format!("the kernel names value {value}, which it lacks"))
}

/// A dim that may count from behind; None when there is no such dim.
fn from_front(dim: i64, rank: usize) -> Option<usize> {
    let dim = if dim < 0 { dim + rank as i64 } else { dim };
    usize::try_from(dim).ok().filter(|&d| d < rank)
}

/// The units of a dispatch, as its builder names them.
impl Arithmetic {
    /// The function of Python or PyTorch that computes each.
    const FUNCTIONS: [(&str, Self); 14] = [
        ("add", Self::Add),
        ("sub", Self::Sub),
        ("mul", Self::Mul),
        ("floordiv", Self::FloorDiv),
        ("mod", Self::Mod),
        ("eq", Self::Equal),
        ("ne", Self::NotEqual),
        ("lt", Self::Less),
        ("le", Self::LessOrEqual),
        ("gt", Self::Greater),
        ("ge", Self::GreaterOrEqual),
        ("and_", Self::And),
        ("or_", Self::Or),
        ("sym_ite", Self::Select),
    ];

    pub fn named(function: &str) -> Option<Self> {
        let mut all = Self::FUNCTIONS.iter();
        all.find(|(name, _)| *name == function).map(|(_, how)| *how)
    }
    pub fn function(self) -> &'static str {
        let mut all = Self::FUNCTIONS.iter();
        all.find(|(_, how)| *how == self)
            .map_or("", |(name, _)| name)
    }
    /// Whether it gives true or false.
    pub fn is_condition(self) -> bool {
        !matches!(
            self,
            Self::Add | Self::Sub | Self::Mul | Self::FloorDiv | Self::Mod | Self::Select
        )
    }
}

/// An op's arguments with the schema's defaults, read into its kind.
struct ArgumentReader<'a> {
    op: &'a str,
    target: &'a str,
    args: &'a Args,
    values: &'a [Value],
}

impl ArgumentReader<'_> {
    fn kind(&self) -> Result<OpKind, Refusal> {
        let (space, rest) = self.target.split_once('.').unwrap_or_default();
        let (name, overload) = rest.split_once('.').unwrap_or((rest, ""));
        let first = self.first_shape();
        let rank = first.len();
        Ok(match name {
            _ if space == "voyager" => self.memory_op(name)?,
            "" => OpKind::Number(Arithmetic::named(self.target).ok_or_else(|| {
                Refusal::unbuilt(format!("{}: arithmetic by {}", self.op, self.target))
            })?),
            "_local_scalar_dense" => OpKind::ReadNumber,
            "view" | "reshape" | "squeeze" | "unsqueeze" | "alias" | "lift_fresh_copy" => {
                OpKind::View
            }
            "as_strided" => OpKind::AsStrided,
            "clone" => OpKind::Clone {
                contiguous: matches!(
                    self.args.get("memory_format"),
                    Arg::Torch { name, .. } if name == "contiguous_format"
                ),
            },
            "expand" => OpKind::Expand,
            "repeat" => OpKind::Repeat,
            "permute" => OpKind::Permute {
                order: self.dims("dims", rank)?,
            },
            "select" => OpKind::Select {
                dim: self.dim(0, rank)?,
            },
            "slice" => self.slice(first)?,
            "constant_pad_nd" => self.pad(rank)?,
            "cat" => OpKind::Cat {
                dim: self.dim(0, rank)?,
            },
            "_to_copy" | "to" => OpKind::Cast,
            "exp" | "abs" | "relu" => OpKind::Unary,
            "neg" => OpKind::Neg,
            "sqrt" => OpKind::Sqrt,
            "rsqrt" => OpKind::Rsqrt,
            "reciprocal" => OpKind::Reciprocal,
            "pow" => match self.args.get("exponent").number() {
                Some(exponent) => OpKind::Pow { exponent },
                None => OpKind::Elementwise,
            },
            "add" => OpKind::Add,
            "sub" => OpKind::Sub,
            "mul" => OpKind::Mul,
            "div" => OpKind::Div {
                rounded: *self.args.get("rounding_mode") != Arg::None,
            },
            "softmax" | "_softmax" | "log_softmax" | "_log_softmax" => OpKind::Softmax {
                dim: self.dim(0, rank)?,
            },
            "layer_norm" | "rms_norm" => OpKind::Norm {
                rms: name == "rms_norm",
                dims: self.args.get("normalized_shape").items().len(),
            },
            "group_norm" => OpKind::GroupNorm,
            "batch_norm" => OpKind::BatchNorm,
            "sum" | "mean" | "amax" | "amin" | "any" | "prod" | "std" | "var" | "topk" => {
                self.reduce(name, rank)?
            }
            // Of two tensors they compare element by element, which no rule
            // names.
            "max" | "min" if overload != "other" => self.reduce(name, rank)?,
            "max_pool2d" | "avg_pool2d" => {
                let size = self.pair("kernel_size", None)?;
                self.pool(space, name, self.window(size, size)?)
            }
            "adaptive_avg_pool2d" => {
                let rows = rank.checked_sub(2).ok_or_else(|| self.wrong("self"))?;
                let rows = rows.saturating_sub(usize::from(space == "quantized_ops"));
                let sides = self.args.get("output_size").items().iter();
                // A side not given stays as it is.
                let sizes = first[rows..].iter().zip(sides).map(|(&length, side)| {
                    let side = side.int().unwrap_or(length);
                    length / side.max(1)
                });
                let mut size = [1, 1];
                size.iter_mut().zip(sizes).for_each(|(to, size)| *to = size);
                self.pool(space, name, self.window(size, size)?)
            }
            "avg_pool1d" | "adaptive_avg_pool1d" | "avg_pool3d" | "conv1d" | "convolution" => {
                OpKind::OtherWindow
            }
            "conv2d" | "conv2d_mx" if overload == "default" => self.conv(rank)?,
            "quantize" => OpKind::Quantize(self.blocks(rank)?),
            "dequantize" => OpKind::Dequantize(self.blocks(rank)?),
            "quantize_mx" | "quantize_affine" => OpKind::BlockQuantize {
                blocks: self.blocks(rank)?,
                outliers: None,
                affine: name == "quantize_affine",
            },
            "quantize_mx_outlier" => OpKind::BlockQuantize {
                blocks: self.blocks(rank)?,
                outliers: Some(self.number("max_pct", 0.01)?),
                affine: false,
            },
            "linear" | "linear_mx" => OpKind::Gemm(self.gemm(true)?),
            "matmul" | "matmul_mx" => OpKind::Gemm(self.gemm(false)?),
            "spmm_csr" => OpKind::SparseProduct,
            "sdpa_mx" | "scaled_dot_product_attention" => OpKind::Attention,
            _ if ACTIVATIONS.contains(&name) => OpKind::Activation {
                elementwise: !OTHER_ACTIVATIONS.contains(&name),
            },
            _ if ELEMENTWISE.contains(&name) => OpKind::Elementwise,
            _ => OpKind::Other,
        })
    }

    /// The ops of a loop nest that hold, name and move tiles.
    fn memory_op(&self, name: &str) -> Result<OpKind, Refusal> {
        let copy = || {
            let order = self.ints("permutation")?;
            Ok(Copy {
                order: order.into_iter().map(|dim| dim as usize).collect(),
                pad: self.ints("padding")?,
                fill: self.number("value", 0.)?,
                count: self.args.get("count").items().to_vec(),
                filled: None,
            })
        };
        Ok(match name {
            "alloc" => OpKind::Buffer {
                slots: self.int("num_slots", 0)?,
                bank: None,
                spare: 0,
            },
            "subview" => OpKind::Window {
                sizes: self.ints("sizes")?,
                steps: self.ints("strides")?,
                dropped: self.dims("squeeze_dim", self.first_shape().len())?,
            },
            "async_load" => OpKind::Load(copy()?),
            "async_store" => OpKind::Store(copy()?),
            "insert" => OpKind::Insert,
            "delinearize_index" => OpKind::Unravel {
                lengths: self.ints("basis")?,
            },
            _ => {
                return Err(Refusal::unbuilt(format!(
                    "{}: {} in a loop nest",
                    self.op, self.target
                )))
            }
        })
    }

    fn slice(&self, shape: &[i64]) -> Result<OpKind, Refusal> {
        let dim = self.dim(0, shape.len())?;
        let length = shape[dim];
        let start = self.int("start", 0)?;
        Ok(OpKind::Slice {
            dim,
            start: if start < 0 { start + length } else { start }.clamp(0, length),
            step: self.int("step", 1)?,
        })
    }

    /// The pads are given for the last dim first, before and after it.
    fn pad(&self, rank: usize) -> Result<OpKind, Refusal> {
        let pads = self.ints("pad")?;
        if pads.len() % 2 != 0 || pads.len() > 2 * rank {
            return Err(self.wrong("pad"));
        }
        let (mut before, mut after) = (vec![0; rank], vec![0; rank]);
        for (pair, dim) in pads.chunks(2).zip((0..rank).rev()) {
            (before[dim], after[dim]) = (pair[0], pair[1]);
        }
        Ok(OpKind::Pad {
            before,
            after,
            fill: self.number("value", 0.)?,
        })
    }

    fn reduce(&self, name: &str, rank: usize) -> Result<OpKind, Refusal> {
        let mut dims = if name == "topk" {
            vec![self.dim(-1, rank)?]
        } else {
            self.dims("dim", rank)?
        };
        if dims.is_empty() {
            dims = (0..rank).collect();
        }
        dims.sort_unstable();
        Ok(OpKind::Reduce {
            how: match name {
                "sum" => Reduction::Sum,
                "mean" => Reduction::Mean,
                "amax" => Reduction::Max,
                _ => Reduction::Other,
            },
            dims,
            // `topk` keeps its dim, with `k` elements.
            keep: name == "topk" || self.flag("keepdim", false)?,
        })
    }

    fn pool(&self, space: &str, name: &str, window: Window) -> OpKind {
        OpKind::Pool(Pool {
            max: name.starts_with("max"),
            channels_last: space == "quantized_ops",
            window,
            adaptive: name.starts_with("adaptive"),
        })
    }

    fn window(&self, size: [i64; 2], stride: [i64; 2]) -> Result<Window, Refusal> {
        Ok(Window {
            size,
            stride: self.pair("stride", Some(stride))?,
            padding: self.pair("padding", Some([0, 0]))?,
            dilation: self.pair("dilation", Some([1, 1]))?,
        })
    }

    fn conv(&self, rank: usize) -> Result<OpKind, Refusal> {
        let channels_last = match self.args.get("layout") {
            Arg::Text(layout) => layout == "nhwc",
            _ => false,
        };
        let groups = self.int("groups", 1)?;
        let &[a, b, c, d] = self.shape("weight")? else {
            return Err(self.wrong("weight"));
        };
        if rank != 4 {
            return Err(self.wrong("input"));
        }
        // A channels-last conv stores its weight that way too, a grouped one
        // does not.
        let size = if channels_last && groups == 1 {
            [a, b]
        } else {
            [c, d]
        };
        Ok(OpKind::Conv(Conv {
            window: self.window(size, [1, 1])?,
            groups,
            channels_last,
            block: self.args.get("block_size").int(),
        }))
    }

    /// The layout reads `input,weight->result`, with `x` the rows, `c` the
    /// reduction and `k` the features.
    fn gemm(&self, linear: bool) -> Result<Gemm, Refusal> {
        let layout = match self.args.get("layout") {
            Arg::Text(layout) => layout,
            _ if linear => "xc,kc->xk",
            _ => "xc,ck->xk",
        };
        let swapped = |part: Option<&str>, stored: [&str; 2]| match part {
            Some(p) if p == stored[0] => Ok(false),
            Some(p) if p == stored[1] => Ok(true),
            _ => Err(self.wrong("layout")),
        };
        let mut parts = layout.split(',').flat_map(|p| p.split("->"));
        Ok(Gemm {
            linear,
            input_swapped: swapped(parts.next(), ["xc", "cx"])?,
            weight_swapped: swapped(parts.next(), ["ck", "kc"])?,
            result_swapped: swapped(parts.next(), ["xk", "kx"])?,
            block: self.args.get("block_size").int(),
        })
    }

    fn blocks(&self, rank: usize) -> Result<Blocks, Refusal> {
        Ok(Blocks {
            dims: self.dims("axes", rank)?,
            size: self.args.get("block_size").int(),
        })
    }

    /// The shape of the first tensor it reads; empty when it reads none.
    fn first_shape(&self) -> &[i64] {
        self.args
            .values()
            .next()
            .map_or(&[], |(_, v)| &self.values[v].shape)
    }

    fn shape(&self, name: &str) -> Result<&[i64], Refusal> {
        let value = self.args.get(name).id().ok_or_else(|| self.wrong(name))?;
        Ok(&self.values[value].shape)
    }

    fn dim(&self, default: i64, rank: usize) -> Result<usize, Refusal> {
        from_front(self.int("dim", default)?, rank).ok_or_else(|| self.wrong("dim"))
    }

    fn dims(&self, name: &str, rank: usize) -> Result<Vec<usize>, Refusal> {
        self.ints(name)?
            .into_iter()
            .map(|dim| from_front(dim, rank))
            .collect::<Option<_>>()
            .ok_or_else(|| self.wrong(name))
    }

    fn pair(&self, name: &str, default: Option<[i64; 2]>) -> Result<[i64; 2], Refusal> {
        match (self.ints(name)?.as_slice(), default) {
            (&[both], _) => Ok([both, both]),
            (&[rows, columns], _) => Ok([rows, columns]),
            ([], Some(default)) => Ok(default),
            _ => Err(self.wrong(name)),
        }
    }

    /// A list of numbers; one number stands for a list of it.
    fn ints(&self, name: &str) -> Result<Vec<i64>, Refusal> {
        let arg = self.args.get(name);
        let items = match arg {
            Arg::None => &[],
            Arg::List(items) => items.as_slice(),
            one => std::slice::from_ref(one),
        };
        items
            .iter()
            .map(Arg::int)
            .collect::<Option<_>>()
            .ok_or_else(|| self.wrong(name))
    }

    fn int(&self, name: &str, default: i64) -> Result<i64, Refusal> {
        match self.args.get(name) {
            Arg::None => Ok(default),
            arg => arg.int().ok_or_else(|| self.wrong(name)),
        }
    }

    fn number(&self, name: &str, default: f64) -> Result<f64, Refusal> {
        match self.args.get(name) {
            Arg::None => Ok(default),
            arg => arg.number().ok_or_else(|| self.wrong(name)),
        }
    }

    fn flag(&self, name: &str, default: bool) -> Result<bool, Refusal> {
        Ok(self.int(name, i64::from(default))? != 0)
    }

    fn wrong(&self, argument: &str) -> Refusal {
        Refusal::invalid(format!(
            "{} ({}): the planner cannot read its {argument}: {:?}",
            self.op,
            self.target,
            self.args.get(argument)
        ))
    }
}

/// A flash attention as `Attention` (`adapter.py`) tells it: the rows of
/// grouped queries are those of one head of the key.
#[derive(Clone, Debug, PartialEq, FromPyObject)]
pub struct Attention {
    /// The batch dims of the key.
    pub batch: Vec<i64>,
    pub rows: i64,
    /// The rows a query has before its groups are folded.
    pub query_rows: i64,
    pub key_rows: i64,
    /// The size of a head.
    pub head: i64,
    /// Whether the query is stored `[head, rows]`.
    pub transposed: bool,
    /// Whether a block of rows and a head must hold whole ones of each other.
    pub whole_heads: bool,
    /// The elements of a head that share a scale, None without scales.
    pub block: Option<i64>,
    /// What stands for zero in the key: its code, where a table gives the codes
    /// their values.
    pub key_zero: i64,
    /// The dtype of a mask that hides the keys behind a row, None without one.
    pub causal_mask: Option<Dtype>,
    /// What the scores and all running values are kept in.
    pub scores: Dtype,
    pub output: Dtype,
    pub operands: AttentionOperands,
    /// How much slower than the fastest a plan that moves fewer bytes may be;
    /// without it the fastest wins.
    pub tolerance: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, FromPyObject)]
#[pyo3(from_item_all)]
pub struct AttentionOperands {
    pub query: Tensor,
    pub key: Tensor,
    pub value: Tensor,
    #[pyo3(default)]
    pub attn_mask: Option<Tensor>,
    #[pyo3(default)]
    pub query_scale: Option<Tensor>,
    #[pyo3(default)]
    pub key_scale: Option<Tensor>,
    #[pyo3(default)]
    pub value_scale: Option<Tensor>,
    /// What a cache with quantized keys and values keeps as it is.
    #[pyo3(default)]
    pub query_residual: Option<Tensor>,
    #[pyo3(default)]
    pub key_residual: Option<Tensor>,
    #[pyo3(default)]
    pub value_residual: Option<Tensor>,
    #[pyo3(default)]
    pub residual_mask: Option<Tensor>,
}

#[derive(Clone, Debug, PartialEq, FromPyObject)]
pub struct Tensor {
    pub shape: Vec<i64>,
    pub stored_as: Dtype,
    /// The elements a padded one has before it is padded.
    pub unpadded: Option<i64>,
}

impl Attention {
    /// The rows of the key in the residual of a split cache.
    pub fn residual_rows(&self) -> i64 {
        let key = self.operands.key_residual.as_ref();
        key.map_or(0, |key| key.shape[key.shape.len() - 2])
    }
    /// The dtype of probabilities that have a tile of their own: quantized
    /// ones, and those the value's dtype sets apart from the scores.
    pub fn probabilities(&self) -> Option<Dtype> {
        let value = self.operands.value.stored_as;
        match self.block {
            Some(_) => Some(self.operands.query.stored_as),
            None => (value != self.scores).then_some(value),
        }
    }
}

/// A graph as `extract_program` (`adapter.py`) hands it over.
#[derive(FromPyObject)]
struct FxProgram<'py> {
    values: Vec<FxValue>,
    bodies: Vec<FxBody<'py>>,
    #[pyo3(default)]
    layers: Vec<Layer>,
}

/// A kernel as `extract_kernel` (`adapter.py`) hands it over.
#[derive(FromPyObject)]
struct FxKernel<'py> {
    name: String,
    program: Bound<'py, PyAny>,
    producer: Option<(i64, i64, i64)>,
    consumer: Option<(i64, i64)>,
}

#[derive(FromPyObject)]
struct FxBody<'py> {
    ops: Vec<FxOp<'py>>,
    inputs: Vec<ValueId>,
    results: Vec<Arg>,
}

#[derive(FromPyObject)]
struct FxValue {
    name: String,
    shape: Vec<i64>,
    computed_as: Dtype,
    stored_as: Dtype,
    /// The earlier input this one reads again.
    #[pyo3(default)]
    reads_again: Option<ValueId>,
    /// The table entries of a constant, None for any other value.
    #[pyo3(default)]
    constant: Option<Vec<f64>>,
    /// Where the module stores it, whether it is a cache buffer, its element,
    /// and the number it counts up from (`Source::Weight`).
    #[pyo3(default)]
    weight: Option<(String, bool, Arg, Option<i64>)>,
    /// It is no tensor.
    #[pyo3(default)]
    is_number: bool,
}

#[derive(FromPyObject)]
struct FxOp<'py> {
    name: String,
    target: String,
    args: Vec<(String, Arg)>,
    positional: usize,
    /// None for a result nothing reads.
    results: Vec<Option<ValueId>>,
    #[pyo3(default)]
    outlier_rate: f64,
    #[pyo3(default)]
    float_cast: bool,
    #[pyo3(default)]
    defaults: Vec<(String, Arg)>,
    /// For an op the CPU runs unless it only renames its operand: whether it
    /// does arithmetic.
    #[pyo3(default)]
    computes: Option<bool>,
    #[pyo3(default)]
    layer: Option<LayerId>,
    /// The two sides of a condition.
    #[pyo3(default)]
    bodies: Vec<BodyId>,
    #[pyo3(default)]
    plan: Option<FxPlan<'py>>,
}

/// The plan of a kernel; an attention comes with its kernel as
/// `extract_kernel` gives it.
#[derive(FromPyObject)]
enum FxPlan<'py> {
    Kernel(Planned),
    Attention(PlannedAttention, Bound<'py, PyAny>),
}

impl From<FxValue> for Value {
    fn from(fx: FxValue) -> Self {
        let source = match (fx.reads_again, fx.constant, fx.weight) {
            (Some(input), ..) => Source::SecondRead(input),
            (None, Some(entries), _) => Source::Constant { entries },
            (None, None, Some((path, cache, element, counts_from))) => Source::Weight {
                path,
                cache,
                element,
                counts_from,
                brought: None,
            },
            (None, None, None) => Source::Input,
        };
        Self {
            name: fx.name,
            shape: fx.shape,
            computed_as: fx.computed_as,
            stored_as: fx.stored_as,
            source,
            memory: if fx.is_number {
                Memory::Number
            } else {
                Memory::Unplaced
            },
        }
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Dtype {
    type Error = PyErr;
    fn extract(x: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let (name, bits): (String, u8) = x.extract()?;
        Self::new(&name, bits)
            .ok_or_else(|| PyValueError::new_err(format!("dtype name {name} is too long")))
    }
}

/// What Python has no plain value for is told as its kind and what it names.
impl<'py> IntoPyObject<'py> for Arg {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            Self::Value(id) => ("value", id).into_bound_py_any(py),
            Self::None => Ok(py.None().into_bound(py)),
            Self::Bool(b) => b.into_bound_py_any(py),
            Self::Int(n) => n.into_bound_py_any(py),
            Self::Float(x) => x.into_bound_py_any(py),
            Self::Text(text) => text.into_bound_py_any(py),
            Self::Dtype(dtype) => ("dtype", dtype.name()).into_bound_py_any(py),
            Self::Torch { kind, name } => (kind, name).into_bound_py_any(py),
            Self::Slice(range) => {
                let [start, stop, step] = *range;
                py.get_type::<PySlice>()
                    .call1((start, stop, step))
                    .map(Bound::into_any)
            }
            Self::List(items) => items.into_bound_py_any(py),
        }
    }
}
impl<'a, 'py> FromPyObject<'a, 'py> for Arg {
    type Error = PyErr;
    fn extract(x: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(if x.is_none() {
            Self::None
        } else if x.is_instance_of::<PyBool>() {
            // Asked first, since Python's booleans are integers too.
            Self::Bool(x.extract()?)
        } else if x.is_instance_of::<PyInt>() {
            Self::Int(x.extract()?)
        } else if x.is_instance_of::<PyFloat>() {
            Self::Float(x.extract()?)
        } else if x.is_instance_of::<PyString>() {
            Self::Text(x.extract()?)
        } else if x.is_instance_of::<PyList>() {
            Self::List(x.extract()?)
        } else if x.is_instance_of::<PySlice>() {
            Self::Slice(Box::new([
                x.getattr("start")?.extract()?,
                x.getattr("stop")?.extract()?,
                x.getattr("step")?.extract()?,
            ]))
        } else if let Ok(id) = x.getattr("node_id") {
            Self::Value(id.extract()?)
        } else if let Ok(dtype) = x.getattr("dtype") {
            Self::Dtype(dtype.extract()?)
        } else if let Ok(literal) = x.getattr("literal") {
            let (kind, name) = literal.extract()?;
            Self::Torch { kind, name }
        } else {
            return Err(PyTypeError::new_err(format!(
                "an argument of type {} is not built",
                x.get_type().name()?
            )));
        })
    }
}
