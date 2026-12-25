//! Resolve names to local scalar slots once. Verification and scheduling run
//! the same control flow without reading tensors or calling into Python.
pub mod dispatch;
use crate::report::{self, calibration::Calibration, Group};
pub mod dram;
mod folding;
pub mod resources;
pub mod scalar;
use crate::{
    codegen::pb::*,
    hardware::{self, Hardware},
    memory::MemoryPlan,
    plan::Engine,
    program::{self, Arithmetic, BodyId, Memory, OpId, OpKind, Source, ValueId},
    sync::Schedule,
};
use pb_types::*;
mod pb_types {
    pub use crate::codegen::pb::{
        argument::ArgType as A, operation::OpType as Op, scalar_value::Value as V,
    };
}
use indexmap::IndexMap;
use resources::{Resources, Terms};
use scalar::{Calc, Expr, Scalar, Slot};
use std::collections::HashMap;

/// The place of an entry among `Program::nodes`.
pub type Id = usize;

pub struct Transfer {
    pub node: Id,
    pub root: ValueId,
    pub view: dram::View,
    pub shared: bool,
    pub read: bool,
    pub category: i64,
    pub post: Option<i64>,
    pub bits: i64,
    pub sizes: Vec<Slot>,
    pub offsets: Vec<Slot>,
    pub pads: Vec<i64>,
    pub fill: Option<f64>,
}
impl Transfer {
    pub fn bytes(&self, v: &[Scalar]) -> Result<i64, String> {
        let mut bits = self.bits;
        for &slot in &self.sizes {
            let n = v[slot].integer().map_err(|_| "noninteger DMA size")?;
            bits = bits.checked_mul(n).ok_or("DMA size overflow")?;
        }
        let bytes = hardware::ceil(bits, 8);
        Ok(self
            .fill
            .map_or(bytes, |f| (f * bytes as f64).ceil() as i64))
    }
}
#[derive(Default)]
pub struct Block {
    pub body: Vec<Cmd>,
    pub yields: Vec<Slot>,
}
pub struct Counted {
    pub node: Id,
    pub trips: usize,
    pub initial: Vec<Slot>,
    pub args: Vec<Slot>,
    pub results: Vec<Slot>,
    pub block: Block,
}
pub struct Branch {
    pub pred: Option<Slot>,
    pub outputs: Vec<Slot>,
    pub arms: [Block; 2],
}
pub struct Launch {
    pub node: Id,
    pub op: Id,
    pub waits: Vec<(usize, i64, Slot)>,
    pub post: i64,
}
pub enum Cmd {
    Calc(Calc),
    Loop(Counted),
    If(Branch),
    Scope(Id),
    Wait(Id, i64, Slot),
    Commit(Launch),
    Cpu(Id, i64),
    Dma(Transfer),
    Touch(Id),
}
pub struct Entry {
    pub name: String,
    pub kernel: String,
    /// The op of the program it comes from.
    pub from: OpId,
    pub loop_id: Option<Id>,
}
pub struct Program {
    pub nodes: Vec<Entry>,
    pub code: Vec<Cmd>,
    pub initial: Vec<Scalar>,
    pub access: HashMap<Id, Vec<crate::verify::Span>>,
}
struct Link<'a> {
    program: &'a program::Program,
    memory: &'a MemoryPlan,
    s: &'a Schedule,
    /// By value: how many ops and bodies name it.
    readers: Vec<usize>,
    simulate_dram: bool,
    p: Program,
    vars: Vec<HashMap<String, Slot>>,
    literals: HashMap<i64, Slot>,
    counters: HashMap<String, i64>,
    parent: Option<Id>,
    kernel: String,
}
impl Program {
    /// Links the ops of `model` with the program they come from.
    pub fn new(
        program: &program::Program,
        memory: &MemoryPlan,
        model: &Model,
        s: &Schedule,
        simulate_dram: bool,
    ) -> Result<Self, String> {
        let mut link = Link {
            program,
            memory,
            s,
            readers: program.reader_counts(),
            simulate_dram,
            p: Self {
                nodes: Vec::new(),
                code: Vec::new(),
                initial: vec![],
                access: HashMap::new(),
            },
            vars: vec![],
            literals: HashMap::new(),
            counters: HashMap::new(),
            parent: None,
            kernel: String::new(),
        };
        link.p.code = link.region(0, &model.ops, vec![], &[])?.body;
        Ok(link.p)
    }
}

/// What a tensor in DRAM counts as in the report.
const WEIGHT: i64 = 1;
const ACTIVATION: i64 = 2;
const CACHE: i64 = 3;

/// The ops that change a tensor's encoding and not what it stands for.
const QUANTIZES: [&str; 5] = [
    "quantize",
    "dequantize",
    "quantize_mx",
    "quantize_mx_outlier",
    "quantize_affine",
];

/// What a tensor holds, told by where its elements come from: ops that only
/// move or quantize them are looked through.
fn category(program: &program::Program, value: ValueId) -> i64 {
    let mut source = Some(value);
    while let Some(value) = source {
        let maker = match program.values[value].source {
            Source::Weight { cache, .. } => return if cache { CACHE } else { WEIGHT },
            Source::Op(maker) => &program[maker],
            _ => break,
        };
        let computes = matches!(maker.kind, OpKind::Host { computes: true });
        if computes && !QUANTIZES.contains(&maker.symbol()) {
            break;
        }
        source = maker.operands().next();
    }
    ACTIVATION
}

impl Link<'_> {
    fn entry(&mut self, name: &str, from: OpId) -> Id {
        let i = self.p.nodes.len();
        self.p.nodes.push(Entry {
            name: name.into(),
            from,
            loop_id: self.parent,
            kernel: self.kernel.clone(),
        });
        i
    }
    fn slot(&mut self, value: Scalar) -> Slot {
        let i = self.p.initial.len();
        self.p.initial.push(value);
        i
    }
    fn literal(&mut self, value: i64) -> Slot {
        if let Some(s) = self.literals.get(&value) {
            return *s;
        }
        let i = self.slot(Scalar::Int(value));
        self.literals.insert(value, i);
        i
    }
    fn assign(&mut self, name: &str) -> Slot {
        let s = self.slot(Scalar::Int(0));
        self.vars.last_mut().unwrap().insert(name.into(), s);
        s
    }
    fn value(&mut self, a: &ScalarValue) -> Result<Slot, String> {
        Ok(match a.value.as_ref() {
            Some(V::Node(name)) => self
                .vars
                .iter()
                .rev()
                .find_map(|s| s.get(name))
                .copied()
                .ok_or_else(|| format!("{}: unbound scalar {name}", self.kernel))?,
            Some(V::FloatValue(v)) => self.slot(Scalar::Float(*v)),
            Some(V::BoolValue(b)) => self.literal(i64::from(*b)),
            Some(V::IntValue(i)) => self.literal(*i),
            None => self.literal(0),
        })
    }
    fn counter(&mut self, b: &TensorBoxRef) -> i64 {
        let next = self.counters.len() as i64;
        *self
            .counters
            .entry(b.r#box.as_ref().unwrap().node.clone())
            .or_insert(next)
    }
    fn expr(&mut self, op: &Operation, p: &PrimOp, body: &mut Vec<Cmd>) -> Result<(), String> {
        let operator = Arithmetic::named(&p.target)
            .ok_or_else(|| format!("{}: arithmetic by {}", op.name, p.target))?;
        let names = match operator {
            Arithmetic::Select => ["b", "t", "f"],
            _ => ["input", "other", "other"],
        };
        let mut operands = [0; 3];
        for (operand, name) in operands.iter_mut().zip(names) {
            *operand = self.value(scalar_arg(p, name)?)?;
        }
        let input = Expr::Of(operator, operands);
        body.push(Cmd::Calc(Calc {
            dst: self.assign(&op.name),
            input,
        }));
        Ok(())
    }
    /// The buffer, input or weight a value lies in, when that is in DRAM.
    fn dram_root(&self, value: ValueId) -> Option<ValueId> {
        let root = self.memory.buffer[value];
        (self.program.values[root].memory == Memory::Dram).then_some(root)
    }
    fn copy(&mut self, from: OpId, id: Id, p: &PrimOp, body: &mut Vec<Cmd>) -> Result<(), String> {
        let program = self.program;
        let op = &program[from];
        let (read, copy) = match &op.kind {
            OpKind::Load(copy) => (true, copy),
            OpKind::Store(copy) => (false, copy),
            _ => return Err(format!("{} is no copy", op.name)),
        };
        let side = |name| {
            let value = op.args.get(name).id();
            value.ok_or_else(|| format!("{}: missing tensor {name}", op.name))
        };
        let (source, target) = (side("src")?, side("dst")?);
        let (outside, tile) = if read {
            (source, target)
        } else {
            (target, source)
        };
        let tile = program.shape(tile);
        let root = self.memory.buffer[outside];
        let mut extents = tile.to_vec();
        for (&dim, &extent) in copy.order.iter().zip(tile) {
            extents[dim] = extent
        }
        let mut sizes: Vec<_> = extents.iter().map(|&v| self.literal(v)).collect();
        let offsets = op.args.get("offsets").items().iter();
        let offsets = offsets
            .map(|a| self.value(&program.scalar(a)?))
            .collect::<Result<Vec<_>, String>>()?;
        let pads: Vec<_> = copy.pad.iter().copied().take(extents.len()).collect();
        for (j, &pad) in pads.iter().enumerate() {
            let dst = self.slot(Scalar::Int(0));
            let bound = program.shape(source)[j];
            body.push(Cmd::Calc(Calc {
                dst,
                input: Expr::Clip(offsets[j], pad, extents[j], bound),
            }));
            sizes[j] = dst;
        }
        if copy.filled.is_none() && pads.is_empty() {
            for (size, count) in sizes.iter_mut().zip(&copy.count) {
                let amount = self.value(&program.scalar(count)?)?;
                let dst = self.slot(Scalar::Int(0));
                body.push(Cmd::Calc(Calc {
                    dst,
                    input: Expr::Least(*size, amount),
                }));
                *size = dst;
            }
        }
        let post = Some(self.counter(tensor(p, "counter")?));
        // Only overlapping DRAM transfers and DRAMSim3 need exact addresses.
        // The analytic scheduler works directly from the transfer size.
        let shared = self.s.shared.contains(&from);
        let view = if shared || (self.simulate_dram && self.dram_root(outside).is_some()) {
            self.view(outside)?
        } else {
            dram::View::default()
        };
        body.push(Cmd::Dma(Transfer {
            view,
            shared,
            node: id,
            root,
            read,
            category: category(program, root),
            post,
            bits: i64::from(program.values[root].stored_as.bits),
            sizes,
            offsets,
            pads,
            fill: copy.filled,
        }));
        Ok(())
    }

    /// An op the CPU runs: the tensors it reads from and writes to DRAM, and the
    /// time it computes.
    fn cpu(&mut self, from: OpId, id: Id, body: &mut Vec<Cmd>) -> Result<(), String> {
        let program = self.program;
        let op = &program[from];
        let memory = self.memory;
        let bytes = |v: ValueId| {
            let value = &program.values[v];
            hardware::ceil(value.elements() * i64::from(value.stored_as.bits), 8)
        };
        let first = op.results.first().copied();
        // Of several results the first may be one nothing reads.
        let held = matches!(op.results[..], [only] if memory.held_by_cpu(program, only));
        let in_place = op.written_in_place();
        let stored = |v: ValueId| memory.stores[v].map(|(_, window)| window);
        let target = in_place.or_else(|| first.and_then(stored));
        let writes: Vec<_> = if held {
            vec![]
        } else if memory.owns_results(program, op, &self.readers) && op.results.len() > 1 {
            let read = op.results.iter().filter(|&&v| self.readers[v] > 0);
            read.map(|&v| (v, bytes(v), category(program, v))).collect()
        } else {
            let written = target.or(first).and_then(|v| self.dram_root(v));
            // An op in place writes what it is given, not all it writes into.
            let part = match op.symbol() {
                "index_put_" => op.args.get("values").id(),
                _ => in_place.or(first),
            };
            let part = part.ok_or_else(|| format!("{} writes nothing", op.name));
            let written = written.map(|root| {
                let kind = first.map_or(ACTIVATION, |v| category(program, v));
                part.map(|part| (root, bytes(part), kind))
            });
            written.into_iter().collect::<Result<_, _>>()?
        };
        let total: i64 = writes.iter().map(|(_, bytes, _)| bytes).sum();
        let mut copy = |root, len, category, read| {
            body.push(Cmd::Dma(Transfer {
                node: id,
                root,
                read,
                category,
                post: None,
                bits: 8,
                sizes: vec![self.literal(len)],
                view: dram::View::default(),
                shared: false,
                offsets: vec![],
                pads: vec![],
                fill: None,
            }));
        };
        let operands: indexmap::IndexSet<_> = match writes[..] {
            [] => Default::default(),
            _ => op.operands().filter(|&v| Some(v) != target).collect(),
        };
        for v in operands {
            let root = memory.buffer[v];
            let in_dram = program.values[root].memory == Memory::Dram;
            if in_dram && !memory.held_by_cpu(program, root) {
                copy(root, bytes(v).min(total), category(program, v), true);
            }
        }
        for (root, bytes, category) in writes {
            copy(root, bytes, category, false)
        }
        let computes = matches!(op.kind, OpKind::Host { computes: true }) || op.float_cast;
        if held || (computes && in_place.is_none()) {
            // Multi-output ops can return a small scale before the data tile.
            let sizes = op.results.iter().map(|&v| program.values[v].elements());
            let count = sizes.max().filter(|_| !held).unwrap_or(1);
            body.push(Cmd::Cpu(id, count * hardware::host_rate(op.symbol())))
        }
        Ok(())
    }
    fn commit(
        &mut self,
        from: OpId,
        node: Id,
        d: &AsyncOp,
        body: &mut Vec<Cmd>,
    ) -> Result<(), String> {
        let mut waits = vec![];
        for w in &d.waits {
            let key = self.counter(w.counter.as_ref().unwrap());
            let slot = self.value(w.threshold.as_ref().unwrap())?;
            waits.push((usize::from(w.unit == "vector"), key, slot))
        }
        let post = self.counter(d.post.as_ref().unwrap());
        let op = self.entry(&self.program[from].name, from);
        body.push(Cmd::Commit(Launch {
            node,
            op,
            waits,
            post,
        }));
        Ok(())
    }
    fn loop_body(
        &mut self,
        from: OpId,
        node: Id,
        op: &Operation,
        l: &LoopOp,
    ) -> Result<Counted, String> {
        let Some(loop_op::LoopType::ForLoop(f)) = &l.loop_type else {
            return Err("expected counted loop".into());
        };
        let OpKind::Loop {
            body: inner,
            start,
            end,
            step,
        } = self.program[from].kind
        else {
            return Err(format!("{} is no loop", op.name));
        };
        let trips = hardware::ceil(end - start, step).max(0) as usize;
        let mut initial = vec![self.literal(start)];
        let mut args = vec![self.slot(Scalar::Int(0))];
        let mut vars = vec![(f.iv.clone(), args[0])];
        for a in &f.iter_args {
            initial.push(self.value(a.initial.as_ref().unwrap())?);
            let slot = self.slot(Scalar::Int(0));
            args.push(slot);
            vars.push((a.name.clone(), slot))
        }
        let old = self.parent.replace(node);
        let region = f.body.as_ref().unwrap();
        let mut block = self.region(inner, &region.ops, vars, &region.yields)?;
        self.parent = old;
        let iv = self.slot(Scalar::Int(0));
        let step = self.literal(step);
        block.body.push(Cmd::Calc(Calc {
            dst: iv,
            input: Expr::Of(Arithmetic::Add, [args[0], step, step]),
        }));
        block.yields.insert(0, iv);
        let mut results = vec![iv];
        results.extend(op.outputs.iter().map(|x| self.assign(&x.name)));
        Ok(Counted {
            node,
            trips,
            initial,
            args,
            results,
            block,
        })
    }
    fn region(
        &mut self,
        body_id: BodyId,
        ops: &[Operation],
        vars: Vec<(String, Slot)>,
        returned: &[ScalarValue],
    ) -> Result<Block, String> {
        let program = self.program;
        let origins = self.s.origins(program, body_id);
        self.vars.push(vars.into_iter().collect());
        let mut body = vec![];
        for op in ops {
            let i = origins[&*op.name];
            let n = &program[i];
            if body_id == 0 {
                let name = n.layer.map_or(&n.name, |layer| &program.layers[layer].name);
                if &self.kernel != name {
                    self.kernel = name.clone();
                    body.push(Cmd::Scope(self.entry(name, i)));
                }
            }
            let id = self.entry(&op.name, i);
            let Some(kind) = op.op_type.as_ref() else {
                return Err(format!("{}: empty operation", op.name));
            };
            if let Op::Loop(l) = kind {
                body.push(Cmd::Loop(self.loop_body(i, id, op, l)?));
                continue;
            }
            if let Op::Cond(c) = kind {
                let tensor = |v: ValueId| program.values[v].memory != Memory::Number;
                let pred = if n.args.get("predicate").id().is_some_and(tensor) {
                    None
                } else {
                    Some(self.value(c.predicate.as_ref().unwrap())?)
                };
                let mut arms = [Block::default(), Block::default()];
                let sides = [&c.true_region, &c.false_region];
                for ((arm, side), inner) in arms.iter_mut().zip(sides).zip(n.bodies()) {
                    if let Some(side) = side {
                        *arm = self.region(inner, &side.ops, vec![], &side.yields)?;
                    }
                }
                let outputs = op.outputs.iter().map(|o| self.assign(&o.name)).collect();
                body.push(Cmd::If(Branch {
                    pred,
                    outputs,
                    arms,
                }));
                continue;
            }
            if let Op::Async(d) = kind {
                self.commit(i, id, d, &mut body)?;
            } else if let Op::Prim(p) = kind {
                match &*p.target {
                    "voyager::alloc" => continue,
                    "voyager::zeros" if op.name != n.name => continue,
                    "voyager::async_wait" => {
                        let counter = self.counter(tensor(p, "counter")?);
                        let threshold = self.value(scalar_arg(p, "threshold")?)?;
                        body.push(Cmd::Wait(id, counter, threshold));
                    }
                    "voyager::async_load" | "voyager::async_store" => {
                        self.copy(i, id, p, &mut body)?
                    }
                    "voyager::delinearize_index" => {
                        let linear = self.value(scalar_arg(p, "linear")?)?;
                        let mut stride = 1;
                        let lengths = match &n.kind {
                            OpKind::Unravel { lengths } => &lengths[..],
                            _ => &[],
                        };
                        for (o, &dim) in op.outputs.iter().zip(lengths).rev() {
                            if dim <= 0 {
                                return Err(format!("{} has an invalid index basis", n.name));
                            }
                            body.push(Cmd::Calc(Calc {
                                dst: self.assign(&o.name),
                                input: Expr::Digit(linear, stride, dim),
                            }));
                            stride *= dim;
                        }
                    }
                    "aten::_local_scalar_dense" => {
                        self.assign(&op.name);
                        body.push(Cmd::Touch(id))
                    }
                    _ if !p.target.contains("::") => self.expr(op, p, &mut body)?,
                    _ => {
                        if program.is_scalar_work(i) {
                            self.assign(&op.name);
                        }
                        self.cpu(i, id, &mut body)?
                    }
                }
            }
            if self.s.sites.contains_key(&i) && op.name == n.name || matches!(kind, Op::Async(_)) {
                let mut access = vec![];
                for p in &self.s.sites[&i].accesses {
                    for (write, v) in [(false, &p.reads), (true, &p.writes)] {
                        for a in v {
                            let slot = a.slot.as_ref().map(|x| self.value(x)).transpose()?;
                            access.push(crate::verify::Span {
                                root: a.root,
                                depth: a.slots,
                                slot,
                                write,
                                agent: p.agent,
                            });
                        }
                    }
                }
                if self.s.sites[&i].post == crate::sync::Agent::Cpu
                    && !matches!(body.last(),Some(Cmd::Cpu(k,_)|Cmd::Touch(k)) if *k==id)
                {
                    body.push(Cmd::Touch(id));
                }
                self.p.access.insert(id, access);
            }
        }
        let yields = returned
            .iter()
            .map(|s| self.value(s))
            .collect::<Result<Vec<_>, _>>()?;
        self.vars.pop();
        Ok(Block { body, yields })
    }
}

fn tensor<'a>(p: &'a PrimOp, k: &str) -> Result<&'a TensorBoxRef, String> {
    match p.kwargs.get(k).and_then(|a| a.arg_type.as_ref()) {
        Some(A::TensorBox(v)) => Ok(v),
        _ => Err(format!("{}: missing tensor {k}", p.name)),
    }
}
fn scalar_arg<'a>(p: &'a PrimOp, k: &str) -> Result<&'a ScalarValue, String> {
    match p.kwargs.get(k).and_then(|a| a.arg_type.as_ref()) {
        Some(A::Scalar(v)) => Ok(v),
        _ => Err(format!("{}: missing scalar {k}", p.name)),
    }
}
impl crate::plan::Price {
    fn terms(&self, id: Id, measured: Option<[i64; 3]>) -> Terms {
        let [fill, span, tail] = measured.unwrap_or([self.fill, self.span, self.tail]);
        let t = |n: i64| hardware::ceil(n * span, self.steps);
        Terms {
            node: id as i64,
            engine: match self.engine {
                Engine::Array => 0,
                Engine::MatrixVector => 1,
                Engine::None => -1,
            },
            spmm: self.spmm,
            vector: self.vector,
            fill,
            span,
            tail,
            skew: self.skew.min(tail),
            riding: self.riding,
            lead: t(self.lead_steps),
            first_row: t(self.first_row_steps),
            internal: self
                .internal_starts
                .iter()
                .map(|x| (x * span as f64).floor() as i64)
                .collect(),
        }
    }
}

#[derive(Default, Clone)]
pub struct LoopStats {
    pub end: i64,
    pub trips: usize,
    pub entries: usize,
    pub walked: usize,
    pub period: usize,
    pub shift: i64,
    pub skipped: usize,
}
#[derive(Clone)]
pub struct Skip {
    pub node: Id,
    pub first: usize,
    pub period: usize,
    pub repeats: usize,
    pub shift: i64,
    pub start: i64,
    pub template: std::ops::Range<usize>,
    pub delta: resources::Totals,
}
pub struct Walk<'a> {
    pub state: Resources,
    pub dram: Option<dram::Dram>,
    pub p: &'a Program,
    pub hw: &'a Hardware,
    slots: Vec<Scalar>,
    path: Vec<i64>,
    pub full: bool,
    pub details: IndexMap<Id, dispatch::Detail>,
    pub groups: HashMap<String, Group>,
    pub calibration: Calibration,
    program: &'a program::Program,
    memory: &'a MemoryPlan,
    prices: HashMap<Id, Terms>,
    ordinals: HashMap<String, usize>,
}
impl<'a> Walk<'a> {
    pub fn run(
        p: &'a Program,
        hw: &'a Hardware,
        program: &'a program::Program,
        memory: &'a MemoryPlan,
        settings: &report::Options,
    ) -> Result<Self, String> {
        let mut v = Self {
            state: Resources::new(),
            dram: match &settings.dram_library {
                Some(lib) => Some(dram::Dram::new(
                    hw.dram_sim
                        .as_deref()
                        .ok_or("missing DRAMSim3 configuration")?,
                    lib,
                )?),
                None => None,
            },
            slots: p.initial.clone(),
            path: Vec::new(),
            p,
            hw,
            full: settings.full_walk,
            details: IndexMap::new(),
            groups: report::groups(program),
            program,
            memory,
            prices: HashMap::new(),
            calibration: Calibration::read(settings.calibration.as_deref())?,
            ordinals: HashMap::new(),
        };
        v.region(&p.code)?;
        if !v.state.drained() {
            return Err("commits remain blocked on missing posts".into());
        }
        Ok(v)
    }
    fn arm(&mut self, b: &Branch, side: usize) -> Result<(), String> {
        let block = &b.arms[side];
        self.region(&block.body)?;
        for (&out, &s) in b.outputs.iter().zip(&block.yields) {
            self.slots[out] = self.slots[s]
        }
        Ok(())
    }
    fn region(&mut self, code: &[Cmd]) -> Result<(), String> {
        for cmd in code {
            match cmd {
                Cmd::Calc(c) => c.run(&mut self.slots)?,
                Cmd::If(b) => {
                    if let Some(slot) = b.pred {
                        self.arm(b, usize::from(!self.slots[slot].truth()))?
                    } else {
                        // The firmware resolves data-dependent predicates. Charge
                        // the longer arm, choosing false on ties.
                        let mut state = self.state.clone();
                        let mut values = self.slots.clone();
                        self.arm(b, 0)?;
                        std::mem::swap(&mut state, &mut self.state);
                        std::mem::swap(&mut values, &mut self.slots);
                        self.arm(b, 1)?;
                        if state.clocks[0] > self.state.clocks[0] {
                            self.state = state;
                            self.slots = values
                        }
                    }
                }
                Cmd::Scope(node) => self.state.launch(
                    *node as i64,
                    self.calibration
                        .launch(self.groups.get(&self.p.nodes[*node].kernel)),
                ),
                Cmd::Touch(_) => {}
                Cmd::Cpu(id, cycles) => self.state.cpu(*id as i64, *cycles, &self.path),
                Cmd::Dma(t) => {
                    let bytes = t.bytes(&self.slots)?;
                    let hw = self.hw;
                    let price = match &mut self.dram {
                        Some(sim) => Some({
                            let root = &self.program.values[t.root];
                            let address = match self.memory.at[t.root] {
                                Some(at) => at.start,
                                None if root.elements() == 1 => 0,
                                None => return Err(format!("{} has no DRAM address", root.name)),
                            };
                            sim.price(address, t, &self.slots, hw.frequency)?
                        }),
                        None => None,
                    };
                    let cycles = price.map_or_else(
                        || hardware::dram_cycles(bytes, hw.latency, hw.bandwidth, hw.frequency),
                        |p| p.cycles,
                    );
                    self.state.dma(t, cycles, bytes, &self.path, price);
                }
                Cmd::Wait(id, key, s) => {
                    let count = self.slots[*s]
                        .integer()
                        .map_err(|_| "nonintegral threshold")?;
                    self.state
                        .wait(*id as i64, *key, count, &self.path)
                        .map_err(|_| {
                            format!(
                                "{}: counter {key} cannot reach {count}",
                                self.p.nodes[*id].name
                            )
                        })?;
                }
                Cmd::Commit(d) => {
                    let mut waits = Vec::with_capacity(d.waits.len());
                    for &(lane, key, v) in &d.waits {
                        waits.push((
                            lane,
                            key,
                            self.slots[v]
                                .integer()
                                .map_err(|_| "invalid dispatch threshold")?,
                        ))
                    }
                    if !self.prices.contains_key(&d.op) {
                        let slot = self
                            .ordinals
                            .entry(self.p.nodes[d.op].kernel.clone())
                            .or_default();
                        let n = &self.p.nodes[d.op];
                        let OpKind::Pass(pass) = &self.program[n.from].kind else {
                            return Err(format!("{} has no dispatch price", n.name));
                        };
                        let price = &pass.price;
                        let mut detail = dispatch::Detail::new(self.program, pass, self.hw)?;
                        detail.slot = *slot;
                        let measurement = self
                            .calibration
                            .apply(&mut detail, self.groups.get(&n.kernel));
                        self.prices.insert(d.op, price.terms(d.op, measurement));
                        self.details.insert(d.op, detail);
                        *slot += 1;
                    }
                    let terms = &self.prices[&d.op];
                    self.state
                        .commit(d.node as i64, waits, d.post, terms, &self.path)
                        .map_err(|_| {
                            format!("{}: cannot issue dispatch", self.p.nodes[d.op].name)
                        })?;
                }
                Cmd::Loop(l) => self.counted_loop(l)?,
            }
        }
        Ok(())
    }
    fn counted_loop(&mut self, l: &Counted) -> Result<(), String> {
        let trips = l.trips;
        let entry = self.state.loops.entry(l.node).or_insert_with(|| LoopStats {
            trips,
            ..LoopStats::default()
        });
        entry.entries += 1;
        entry.walked += trips;
        let mut carry: Vec<_> = l.initial.iter().map(|&s| self.slots[s]).collect();
        if let Some(classes) = (!self.full)
            .then(|| folding::Classes::build(l, &self.slots, &carry))
            .flatten()
        {
            self.folded(l, &mut carry, classes)?;
        } else {
            for step in 0..l.trips {
                self.iteration(l, step, &mut carry)?
            }
        }
        for (&dest, value) in l.results.iter().zip(carry) {
            self.slots[dest] = value
        }
        self.state.loops.get_mut(&l.node).unwrap().end = self.state.clocks[0];
        Ok(())
    }
    fn iteration(&mut self, l: &Counted, i: usize, carried: &mut [Scalar]) -> Result<(), String> {
        for (&arg, &value) in l.args.iter().zip(carried.iter()) {
            self.slots[arg] = value
        }
        self.path.push(i as i64);
        self.region(&l.block.body)?;
        self.path.pop();
        for (value, &slot) in carried.iter_mut().zip(&l.block.yields) {
            *value = self.slots[slot]
        }
        Ok(())
    }
}
