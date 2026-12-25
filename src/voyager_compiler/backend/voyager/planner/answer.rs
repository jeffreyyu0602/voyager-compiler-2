//! The passes of a plan as their caller takes them: each op with a name, the
//! PyTorch op that computes it and its arguments on the tile.
use super::attention::AttentionPlan;
use super::rewrites::{name_of, Names};
use super::Answer;
use crate::plan::{
    BufferId, Dims, DmaCopy, Held, Mapping, Moves, Operand, PartCopy, Pass, PassOp, Placed, Plan,
    Price, ProductUnit, Steps, Tile, TileOp, Window,
};
use crate::program::{
    Arg, Args, Attention, Dtype, OpId, OpKind, Planned, PlannedAttention, Pool, Program, Reduction,
    ValueId,
};
use crate::refusal::Refusal;
use pyo3::prelude::*;

/// The answer to a search: its best plan, or why the kernel or its tiles have
/// none.
#[derive(IntoPyObject)]
pub struct Found {
    winner: Option<Handover>,
    /// The same plan for the builder of its nest.
    plan: Option<Planned>,
    /// Whether the kernel was refused before any tile was planned.
    never_planned: bool,
    /// The kind and the text of each reason, and how often it was met.
    refused: Vec<(&'static str, String, usize)>,
}
impl Found {
    pub fn new(planned: Result<Answer, Refusal>) -> Self {
        let told = |refusal: Refusal, times| (refusal.kind.name(), refusal.reason, times);
        match planned {
            Ok(Answer {
                winner,
                axes,
                refused,
            }) => Self {
                winner: winner
                    .as_ref()
                    .map(|(program, plan)| Handover::new(program, plan, &axes)),
                plan: winner.map(|(program, plan)| Planned {
                    program,
                    plan,
                    axes,
                }),
                never_planned: false,
                refused: refused
                    .into_iter()
                    .map(|(refusal, times)| told(refusal, times))
                    .collect(),
            },
            Err(refusal) => Self {
                winner: None,
                plan: None,
                never_planned: true,
                refused: vec![told(refusal, 1)],
            },
        }
    }
}

/// The plan of a flash attention as Python takes it.
#[derive(IntoPyObject)]
pub struct AttentionData {
    tile: [i64; 2],
    grid: Vec<i64>,
    head: i64,
    /// By name: the slots of a buffer and its bank group.
    buffers: Vec<(&'static str, i64, Option<usize>)>,
    products: Vec<Handover>,
    /// By the elements of a pass and whether it quantizes.
    prices: Vec<((i64, bool), Price)>,
    cycles: f64,
    dram_bytes: i64,
    /// The same plan for the builder of its nest.
    plan: PlannedAttention,
}
impl AttentionData {
    pub fn new(request: Attention, plan: AttentionPlan) -> Self {
        let buffers = plan.buffers.iter();
        let products = plan.products.iter().filter_map(|answer| {
            let (program, plan) = answer.winner.as_ref()?;
            Some(Handover::new(program, plan, &answer.axes))
        });
        Self {
            tile: plan.tile,
            grid: plan.grid.clone(),
            head: plan.head,
            buffers: buffers
                .map(|buffer| (buffer.part.name(), buffer.slots, buffer.bank_group))
                .collect(),
            products: products.collect(),
            prices: plan.cost.prices.clone(),
            cycles: plan.cost.cycles,
            dram_bytes: plan.cost.dram_bytes,
            plan: PlannedAttention { request, plan },
        }
    }
}

/// A plan as Python takes it, every name written out.
#[derive(IntoPyObject)]
pub struct Handover {
    /// Elements per loop a tile may cut, and how often it does.
    tile: Vec<i64>,
    grid: Vec<i64>,
    /// The steps of the nest.
    steps: Vec<i64>,
    /// The orders, blocks and shares of the array's loops, and whether a batch
    /// dim is split.
    mapping: Option<(Levels, Levels, Levels, bool)>,
    buffers: Vec<BufferData>,
    passes: Vec<PassData>,
    cycles: i64,
    dram_bytes: i64,
}
type Levels = Vec<Vec<i64>>;
#[derive(IntoPyObject)]
struct BufferData {
    name: String,
    dtype: String,
    /// The dtype in memory, when it is another one.
    logical_dtype: Option<String>,
    tile: Tile,
    slots: i64,
    group: Option<usize>,
    load: Option<CopyData>,
    store: Option<CopyData>,
}
#[derive(IntoPyObject)]
struct CopyData {
    name: String,
    /// Those of a cat's piece whose tile has others.
    dtype: Option<String>,
    logical_dtype: Option<String>,
    /// The input a load reads or the result a store writes, by position.
    tensor: usize,
    moves: Moves,
    /// Its own tile, when that is not the buffer's.
    tile: Option<Tile>,
    on: Steps,
}
#[derive(IntoPyObject)]
struct PassData {
    units: Vec<&'static str>,
    on: Steps,
    /// By name: an input passed whole, or a buffer and the part of it.
    reads: Vec<(String, Option<usize>, Option<BufferId>, Option<Window>)>,
    ops: Vec<CallData>,
    /// What is written, numbered as in the arguments, and where.
    writes: Vec<(Arg, BufferId, Option<Window>)>,
    scratch: Vec<(&'static str, BufferId)>,
    /// The copies of parts of buffers that go with it.
    loads: Vec<(BufferId, Window, CopyData)>,
    stores: Vec<(BufferId, Window, CopyData)>,
    /// None for a pass of the host.
    price: Option<Price>,
}
#[derive(IntoPyObject)]
struct CallData {
    name: String,
    /// The op of the kernel it computes, or a part of, by name.
    op: Option<String>,
    target: String,
    args: Vec<Arg>,
    kwargs: Vec<(String, Arg)>,
    parts: Vec<String>,
}

impl Handover {
    pub fn new(program: &Program, plan: &Plan, axes: &[usize]) -> Self {
        let name = |id: BufferId| plan.buffers[id].name.text(program);
        let logical =
            |computed: Dtype, stored: Dtype| (stored != computed).then(|| stored.name().to_owned());
        let copied = |copy: &DmaCopy| CopyData {
            name: copy.name.text(program),
            dtype: copy.other_types.map(|types| types.0.name().to_owned()),
            logical_dtype: copy.other_types.and_then(|types| logical(types.0, types.1)),
            tensor: copy.tensor,
            moves: copy.moves,
            tile: copy.tile,
            on: copy.on,
        };
        let parts = |copies: &[PartCopy]| {
            let one = |part: &PartCopy| (part.buffer, part.part, copied(&part.copy));
            copies.iter().map(one).collect()
        };
        let buffers = plan.buffers.iter().map(|buffer| BufferData {
            name: buffer.name.text(program),
            dtype: buffer.computed_as.name().to_owned(),
            logical_dtype: logical(buffer.computed_as, buffer.stored_as),
            tile: buffer.tile,
            slots: buffer.slots,
            group: buffer.bank_group,
            load: buffer.load.as_ref().map(copied),
            store: buffer.store.as_ref().map(copied),
        });
        let passes = plan.order.iter().map(|&id| {
            let pass = &plan.passes[id];
            let (names, calls, writes) = calls(program, pass, name);
            let reads = names.into_iter().zip(&pass.reads);
            let mut units = vec![];
            match pass.units.product {
                Some(ProductUnit::Array) => units.push("matrix"),
                Some(ProductUnit::MatrixVector) => units.push("mvm"),
                None => {}
            }
            if pass.units.sparse {
                units.push("spmm");
            }
            if pass.units.vector {
                units.push("vector");
            }
            PassData {
                price: (!units.is_empty()).then_some(pass.price),
                units,
                on: pass.on,
                reads: reads
                    .map(|(name, read)| match read.held {
                        Held::Input(input) => (name, Some(input), None, None),
                        Held::Tile(buffer, part) => (name, None, Some(buffer), part),
                    })
                    .collect(),
                ops: calls
                    .into_iter()
                    .map(|call| CallData {
                        name: call.name,
                        op: call.op.map(|id| program[id].name.clone()),
                        target: call.target.to_owned(),
                        args: call
                            .args
                            .by_place()
                            .iter()
                            .map(|(_, a)| a.clone())
                            .collect(),
                        kwargs: call.args.by_name().to_vec(),
                        parts: call.parts,
                    })
                    .collect(),
                writes: pass
                    .writes
                    .iter()
                    .zip(writes)
                    .map(|(write, what)| (what, write.into, write.part))
                    .collect(),
                scratch: pass.scratch.iter().map(|&(t, b)| (t.name(), b)).collect(),
                loads: parts(&pass.loads),
                stores: parts(&pass.stores),
            }
        });
        Self {
            tile: axes.iter().map(|&axis| plan.tile[axis]).collect(),
            grid: axes
                .iter()
                .map(|&axis| plan.count(plan.loops_of(axis)))
                .collect(),
            steps: plan.loops.iter().map(|l| l.steps).collect(),
            mapping: plan.mapping.map(|mapping| {
                let Mapping {
                    orders,
                    blocks,
                    arrays,
                    split_batch,
                } = mapping;
                let levels = |table: [[i64; 4]; 7]| table.map(|levels| levels.to_vec()).to_vec();
                (levels(orders), levels(blocks), levels(arrays), split_batch)
            }),
            buffers: buffers.collect(),
            passes: passes.collect(),
            cycles: plan.cost.cycles,
            dram_bytes: plan.cost.dram_bytes,
        }
    }
}

/// One op of a pass. A value its arguments name is numbered within the pass:
/// first what the pass reads, then what its ops make.
pub struct Call<'a> {
    pub name: String,
    /// The op of the kernel it computes, or a part of: its results are stored
    /// alike.
    pub op: Option<OpId>,
    pub target: &'a str,
    pub args: Args,
    /// The names of its results when it has several.
    pub parts: Vec<String>,
}

/// The PyTorch op that computes what an op of a pass does.
pub fn target<'a>(program: &'a Program, op: &PassOp) -> &'a str {
    match &op.what {
        TileOp::Resize(id, _) if matches!(program[*id].kind, OpKind::Permute { .. }) => {
            "aten.view.default"
        }
        TileOp::Op(id) | TileOp::Pack(id) | TileOp::Unpadded(id) | TileOp::Resize(id, _) => {
            &program[*id].target
        }
        what => built(what).map_or("", |(target, _)| target),
    }
}

/// The PyTorch op behind an op that the planner adds, and the name it asks for.
pub fn built(what: &TileOp) -> Option<(&'static str, &'static str)> {
    Some(match what {
        TileOp::Op(_) | TileOp::Pack(_) | TileOp::Unpadded(..) | TileOp::Resize(..) => return None,
        TileOp::View(_) => ("aten.view.default", "view_default"),
        TileOp::Dense(_) => ("aten.as_strided.default", "as_strided_default"),
        TileOp::Permute(_) => ("aten.permute.default", "permute_default"),
        TileOp::Reduce {
            how: Reduction::Max,
            ..
        } => ("aten.amax.default", "amax_default"),
        TileOp::Reduce { .. } => ("aten.sum.dim_IntList", "sum_dim_int_list"),
        TileOp::Add => ("aten.add.Tensor", "add_tensor"),
        TileOp::Multiply | TileOp::Scale(_) => ("aten.mul.Tensor", "mul_tensor"),
        TileOp::Reciprocal => ("aten.reciprocal.default", "reciprocal_default"),
        TileOp::Scalar => (
            "aten._local_scalar_dense.default",
            "_local_scalar_dense_default",
        ),
        TileOp::Clone => ("aten.clone.default", "clone_default"),
    })
}

/// The op of the program whose results an op of a pass makes, if it makes one's.
pub fn computed(program: &Program, op: &PassOp) -> Option<OpId> {
    match op.makes {
        Some(value) => program.maker(value),
        None => op.what.op().filter(|&id| program[id].results.len() > 1),
    }
}

/// The names in a pass: a value of the program keeps its own, what the pass
/// adds is named after the op that makes it.
struct PassNames {
    /// Of what it reads.
    reads: Vec<String>,
    ops: Vec<String>,
    /// Of the results of an op that has several.
    parts: Vec<Vec<String>>,
}
impl PassNames {
    fn new(program: &Program, pass: &Pass, buffers: impl Fn(usize) -> String) -> Self {
        let mut names = Names::default();
        let own = |v: ValueId| &*program.values[v].name;
        let reads = pass.reads.iter().map(|read| match read.held {
            Held::Tile(buffer, _) => names.take(&buffers(buffer)),
            Held::Input(input) => names.take(own(program.main().inputs[input])),
        });
        let reads = reads.collect();
        let (mut ops, mut parts) = (vec![], vec![]);
        for op in &pass.ops {
            let known = computed(program, op).map(|id| &program[id]);
            ops.push(match known {
                // A quantize that packs one slice is another op than its own.
                Some(own) if !matches!(op.what, TileOp::Pack(_)) => names.take(&own.name),
                _ => names.take(&name_of(target(program, op))),
            });
            let several = known.map(|op| &op.results[..]).filter(|r| r.len() > 1);
            let results = several.unwrap_or_default().iter();
            parts.push(results.map(|&v| names.take(own(v))).collect());
        }
        Self { reads, ops, parts }
    }
}

/// The names of the ops of a pass.
pub fn op_names(program: &Program, plan: &Plan, pass: &Pass) -> Vec<String> {
    PassNames::new(program, pass, |id| plan.buffers[id].name.text(program)).ops
}

/// The names of what a pass reads, its ops, and what it writes, numbered as in
/// their arguments.
pub fn calls<'a>(
    program: &'a Program,
    pass: &Pass,
    buffers: impl Fn(usize) -> String,
) -> (Vec<String>, Vec<Call<'a>>, Vec<Arg>) {
    let names = PassNames::new(program, pass, buffers);
    // Where the results of each op are numbered from.
    let mut firsts = vec![];
    let mut count = pass.reads.len();
    for parts in &names.parts {
        firsts.push(count);
        count += parts.len().max(1);
    }
    let number = |operand: &Operand| match *operand {
        Operand::None => Arg::None,
        Operand::Read(read) => Arg::Value(read.into()),
        Operand::Made { op, result } => Arg::Value(firsts[usize::from(op)] + usize::from(result)),
    };
    let named = names.ops.into_iter().zip(names.parts);
    let ops = pass.ops.iter().zip(named).map(|(op, (name, parts))| Call {
        name,
        op: computed(program, op)
            .or(op.what.op())
            .and_then(|id| program[id].of),
        target: target(program, op),
        args: arguments(program, op, number),
        parts,
    });
    let writes = pass.writes.iter().map(|write| number(&write.what));
    (names.reads, ops.collect(), writes.collect())
}

pub fn arguments(program: &Program, op: &PassOp, number: impl Fn(&Operand) -> Arg) -> Args {
    let ints = |sizes: &Dims| Arg::List(sizes.iter().map(|&n| Arg::Int(n)).collect());
    let mut operands = op.operands.iter().map(number);
    let mut next = || operands.next().unwrap_or(Arg::None);
    let own = |id| {
        let op: &crate::program::Op = &program[id];
        op.args.clone()
    };
    match &op.what {
        TileOp::Op(id) => {
            let mut args = own(*id);
            args.replace_values(next);
            args.without_defaults()
        }
        TileOp::Pack(id) => {
            let mut args = own(*id);
            args.replace_values(&mut next);
            args.push("indptr_offset", next());
            args
        }
        TileOp::Resize(id, sizes) => {
            if matches!(program[*id].kind, OpKind::Permute { .. }) {
                return Args::positional([("self", next()), ("size", ints(sizes))]);
            }
            let mut args = own(*id);
            args.replace_values(next);
            for name in ["size", "shape"] {
                args.set(name, ints(sizes));
            }
            args.without_defaults()
        }
        TileOp::Unpadded(id) => {
            let mut args = own(*id);
            args.replace_values(next);
            let pair = |sizes: [i64; 2]| Arg::List(sizes.map(Arg::Int).to_vec());
            if let OpKind::Conv(conv) = &program[*id].kind {
                let [input, weight, bias] =
                    ["input", "weight", "bias"].map(|name| (name, args.get(name).clone()));
                let args = args.led_by([
                    input,
                    weight,
                    bias,
                    ("stride", pair(conv.window.stride)),
                    ("padding", pair([0; 2])),
                    ("dilation", pair(conv.window.dilation)),
                    ("groups", Arg::Int(conv.groups)),
                ]);
                return args.without_defaults();
            }
            if let OpKind::Pool(Pool {
                window,
                adaptive: false,
                ..
            }) = &program[*id].kind
            {
                let stated = [
                    ("kernel_size", window.size),
                    ("stride", window.stride),
                    ("padding", [0; 2]),
                ];
                for (name, sizes) in stated {
                    match args.get(name) {
                        Arg::None => args.push(name, pair(sizes)),
                        _ => args.set(name, pair(sizes)),
                    }
                }
            }
            args.without_defaults()
        }
        TileOp::View(sizes) => Args::positional([("self", next()), ("size", ints(sizes))]),
        TileOp::Dense(sizes) => {
            let mut strides = *sizes;
            let mut stride = 1;
            for at in strides.iter_mut().rev() {
                stride *= std::mem::replace(at, stride);
            }
            Args::positional([
                ("self", next()),
                ("size", ints(sizes)),
                ("stride", ints(&strides)),
            ])
        }
        TileOp::Permute(order) => {
            let order = order.iter().map(|&dim| Arg::Int(dim as i64)).collect();
            Args::positional([("self", next()), ("dims", Arg::List(order))])
        }
        TileOp::Reduce { how, dims, keep } => {
            // The reducer folds the last dims, which are counted from the end.
            let back = match op.placed {
                Placed::Reducer => dims.iter().max().map_or(0, |last| last + 1),
                _ => 0,
            };
            let dims = dims.iter().map(|&dim| Arg::Int(dim as i64 - back as i64));
            let dims = dims.collect();
            let mut args = Args::positional([
                ("self", next()),
                ("dim", Arg::List(dims)),
                ("keepdim", Arg::Bool(*keep)),
            ]);
            // `sum` has none for its dims.
            if *how == Reduction::Max {
                args = args.or_default("dim", Arg::List(vec![]));
            }
            args.or_default("keepdim", Arg::Bool(false))
                .without_defaults()
        }
        TileOp::Add => {
            Args::positional([("self", next()), ("other", next())]).or_default("alpha", Arg::Int(1))
        }
        TileOp::Multiply => Args::positional([("self", next()), ("other", next())]),
        TileOp::Scale(by) => Args::positional([("self", next()), ("other", Arg::Float(*by))]),
        TileOp::Reciprocal | TileOp::Scalar | TileOp::Clone => Args::positional([("self", next())]),
    }
}
