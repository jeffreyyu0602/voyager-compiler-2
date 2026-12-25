//! Writes a program with loop nests as the messages of voyager_ir.proto, the
//! only form that runs, and as `model.txt`.
use crate::memory::{Allocation, MemoryPlan};
use crate::program::{Arg, BodyId, Cut, Dtype, Memory, Op, OpId, OpKind};
use crate::program::{Pass, Program, Source, ValueId, CODE_TABLES};
use crate::sync::Schedule;
use std::collections::{BTreeMap, HashMap, HashSet};

pub mod pb {
    include!(concat!(env!("OUT_DIR"), "/voyager.rs"));
}

use pb::{
    argument::ArgType as A, operation::OpType, output::ResultType as Out, scalar_value::Value as V,
    Memory as Place, *,
};

impl ScalarValue {
    pub fn index(value: i64) -> Self {
        Self {
            value: Some(V::IntValue(value)),
            r#type: 0,
        }
    }
    pub fn named(name: &str, t: i32) -> Self {
        Self {
            value: Some(V::Node(name.into())),
            r#type: t,
        }
    }
    pub fn number(&self) -> Option<i64> {
        match self.value {
            Some(V::IntValue(v)) => Some(v),
            _ => None,
        }
    }
    pub fn symbol(&self) -> Option<&str> {
        match &self.value {
            Some(V::Node(n)) => Some(n),
            _ => None,
        }
    }
}
impl From<ScalarValue> for Argument {
    fn from(s: ScalarValue) -> Self {
        Self {
            arg_type: Some(A::Scalar(s)),
        }
    }
}
impl From<TensorBoxRef> for Argument {
    fn from(t: TensorBoxRef) -> Self {
        Self {
            arg_type: Some(A::TensorBox(t)),
        }
    }
}
impl Operation {
    pub fn new(name: &str, op: OpType) -> Self {
        Self {
            name: name.into(),
            op_type: Some(op),
            ..Default::default()
        }
    }
    pub fn cpu(name: &str, target: &str, args: &[(&str, Argument)]) -> Self {
        Self::new(
            name,
            OpType::Prim(PrimOp {
                name: name.into(),
                op: "cpu".into(),
                target: target.into(),
                kwargs: args
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.clone()))
                    .collect(),
                ..Default::default()
            }),
        )
    }
    pub fn output(&mut self, name: &str, value: Out) {
        self.outputs.push(Output {
            name: name.into(),
            result_type: Some(value),
        });
    }
}

/// The type a scalar has in the IR.
fn scalar_type(dtype: &Dtype) -> i32 {
    match dtype.name() {
        "bool" => 1,
        _ if dtype.is_float() => 5,
        _ => 4,
    }
}

impl Program {
    /// The operand an alias renames, through any number of them.
    fn behind_aliases(&self, mut value: ValueId) -> ValueId {
        while let Some(maker) = self.maker(value).filter(|&op| self.is_alias(op)) {
            match self[maker].operands().next() {
                Some(source) => value = source,
                None => break,
            }
        }
        value
    }

    /// A number as the IR names it. One read from a tensor that the CPU keeps
    /// has the tensor's name.
    pub fn scalar(&self, arg: &Arg) -> Result<ScalarValue, String> {
        let value = match arg {
            Arg::Value(v) => {
                let v = self.behind_aliases(*v);
                if let Some(op) = self.maker(v).map(|op| &self[op]) {
                    let source = op.operands().next();
                    let kept = |&v: &ValueId| {
                        let maker = self.maker(v);
                        maker.is_some_and(|op| self.is_scalar_work(op))
                    };
                    if let (OpKind::ReadNumber, Some(tensor)) = (&op.kind, source.filter(kept)) {
                        return self.scalar(&Arg::Value(tensor));
                    }
                }
                let value = &self.values[v];
                let kind = scalar_type(&value.computed_as);
                return Ok(ScalarValue::named(&value.name, kind));
            }
            Arg::Bool(x) => V::BoolValue(*x),
            Arg::Int(x) => V::IntValue(*x),
            Arg::Float(x) => V::FloatValue(*x),
            Arg::None => return Ok(ScalarValue::default()),
            _ => return Err(format!("expected a scalar operand, got {arg:?}")),
        };
        Ok(ScalarValue {
            value: Some(value),
            r#type: 0,
        })
    }
}

impl MemoryPlan {
    /// Whether a value has memory that its op does not get from outside: an
    /// input, a weight, a buffer, or a result in DRAM.
    pub fn owns(&self, program: &Program, value: ValueId) -> bool {
        let Some(maker) = program.maker(value) else {
            return true;
        };
        let placed = self.at[value].is_some() && program.values[value].memory == Memory::Dram;
        placed || matches!(program[maker].kind, OpKind::Buffer { .. })
    }

    /// Whether the CPU keeps the one element in a local variable. One the
    /// program returns has a buffer instead.
    pub fn held_by_cpu(&self, program: &Program, value: ValueId) -> bool {
        let maker = program.maker(value);
        maker.is_some_and(|op| program.is_scalar_work(op)) && !self.owns(program, value)
    }

    /// Whether an op's results have memory of their own, as far as something
    /// reads them.
    pub fn owns_results(&self, program: &Program, op: &Op, readers: &[usize]) -> bool {
        let mut read = op.results.iter().filter(|&&v| readers[v] > 0).peekable();
        match op.results[..] {
            [] => false,
            [result] => self.owns(program, result),
            _ => read.peek().is_some() && read.all(|&v| self.owns(program, v)),
        }
    }
}

struct Emitter<'a> {
    program: &'a Program,
    memory: &'a MemoryPlan,
    sync: &'a Schedule,
    readers: Vec<usize>,
    /// By op: the body it is in.
    body: Vec<BodyId>,
}

/// Where an op names a tensor.
#[derive(Clone, Copy)]
struct Scope {
    body: BodyId,
    /// The body is a group of ops that one pass runs.
    grouped: bool,
}

impl Emitter<'_> {
    fn is_tensor(&self, value: ValueId) -> bool {
        self.program.values[value].memory != Memory::Number
    }
    fn owns(&self, value: ValueId) -> bool {
        self.memory.owns(self.program, value)
    }

    /// The whole tensor.
    fn tensor_box(&self, id: ValueId) -> TensorBox {
        let value = &self.program.values[id];
        let slots = match self.program.maker(id).map(|op| &self.program[op].kind) {
            Some(OpKind::Buffer { slots, .. }) => *slots,
            _ => 0,
        };
        let at = |part: fn(&Allocation) -> i64| self.memory.at[id].as_ref().map_or(0, part) as u64;
        TensorBox {
            node: value.name.clone(),
            dtype: value.stored_as.name().into(),
            shape: value.shape[usize::from(slots > 0)..].to_vec(),
            memory: Some(Place {
                level: match value.memory {
                    Memory::Dram => 4,
                    Memory::Chip => 3,
                    _ => 0,
                },
                partition: 0,
                address: at(|a| a.start),
            }),
            bank_count: (slots > 0).then_some(slots as u32),
            bank_stride_bytes: (slots > 0).then(|| at(|a| a.stride)),
        }
    }

    /// A tensor as an op names it: the buffer it lies in and which part it is.
    /// What another op of the same pass makes has only a name.
    fn reference(&self, id: ValueId, scope: Scope) -> Result<TensorBoxRef, String> {
        let program = self.program;
        let value = &program.values[id];
        let maker = program.maker(id).map(|op| (op, &program[op]));
        let in_scope = |op: OpId| self.body[op.index()] == scope.body;
        let beside = |op| scope.grouped && in_scope(op);
        let mut part = match maker {
            _ if self.owns(id) => {
                let whole = self.tensor_box(id);
                return Ok(TensorBoxRef {
                    output_shape: whole.shape.clone(),
                    r#box: Some(whole),
                    ..Default::default()
                });
            }
            Some((_, op)) if matches!(op.kind, OpKind::Window { .. }) => self
                .window(op, scope)
                .map_err(|e| format!("{}: {e}", op.name))?,
            Some((op, made)) if beside(op) && !program.is_alias(op) && made.results.len() == 1 => {
                TensorBoxRef {
                    r#box: Some(TensorBox {
                        node: made.name.clone(),
                        ..Default::default()
                    }),
                    ..Default::default()
                }
            }
            _ => {
                let stored = || self.memory.stores[id].map(|(_, window)| window);
                let part = program.lies_in(id).or_else(stored);
                let part = part.ok_or_else(|| format!("{} has no storage", value.name))?;
                self.reference(part, scope)?
            }
        };
        part.output_shape = value.shape.clone();
        if let Some(whole) = &mut part.r#box {
            whole.dtype = value.stored_as.name().into();
            // One element without dims, read from around the body.
            if value.shape.is_empty() && !maker.is_some_and(|(op, _)| in_scope(op)) {
                part.output_shape = whole.shape.clone();
            }
        }
        Ok(part)
    }

    fn window(&self, op: &Op, scope: Scope) -> Result<TensorBoxRef, String> {
        let source = op.operands().next();
        let (Some(source), OpKind::Window { sizes, steps, .. }) = (source, &op.kind) else {
            return Err("a window of nothing".into());
        };
        let mut part = self.reference(source, scope)?;
        let shape = self.program.shape(source);
        let starts = op.args.get("offsets").items().iter();
        let starts = starts
            .map(|start| self.program.scalar(start))
            .collect::<Result<Vec<_>, _>>()?;
        let whole = sizes == shape
            && starts.iter().all(|start| start.number() == Some(0))
            && steps.iter().all(|&step| step == 1);
        if whole {
            return Ok(part);
        }
        if !part.offsets.is_empty() {
            compose(&mut part, shape, &starts, sizes, steps)?;
            return Ok(part);
        }
        let from = part.r#box.get_or_insert_default();
        let slots = from.bank_count.unwrap_or(0) as i64;
        let banked = slots > 0
            && shape.first() == Some(&slots)
            && (slots > 1 || shape.len() == from.shape.len() + 1);
        from.shape = shape[usize::from(banked)..].to_vec();
        let skip = usize::from(banked && slots == 1);
        part.offsets = starts[skip..].to_vec();
        part.sizes = sizes[skip..].to_vec();
        part.strides = steps[skip..].to_vec();
        Ok(part)
    }

    /// Whether the CPU keeps a tensor's one element as a scalar.
    fn kept(&self, value: ValueId) -> bool {
        let value = self.program.behind_aliases(value);
        self.memory.held_by_cpu(self.program, value) && self.memory.stores[value].is_none()
    }

    fn argument(&self, arg: &Arg, scope: Scope) -> Result<Argument, String> {
        let tensor = |v: ValueId| self.is_tensor(v) && !self.kept(v);
        let value = match arg {
            Arg::Value(v) if tensor(*v) => A::TensorBox(self.reference(*v, scope)?),
            Arg::Text(text) => A::StrValue(text.clone()),
            Arg::Dtype(dtype) => A::StrValue(dtype.name().into()),
            Arg::Torch { name, .. } => A::StrValue(name.clone()),
            Arg::List(items) if items.iter().any(|a| a.id().is_some_and(tensor)) => {
                let part = |item: &Arg| {
                    let id = item.id();
                    id.map_or(Ok(TensorBoxRef::default()), |v| self.reference(v, scope))
                };
                let values = items.iter().map(part).collect::<Result<_, _>>()?;
                A::TensorBoxList(TensorBoxRefList { values })
            }
            Arg::List(items) => {
                let values = items.iter().map(|item| self.program.scalar(item));
                let values = values.collect::<Result<_, _>>()?;
                A::ScalarList(ScalarValueList { values })
            }
            _ => A::Scalar(self.program.scalar(arg)?),
        };
        Ok(Argument {
            arg_type: Some(value),
        })
    }
}

/// Makes a part of `t`, which has `shape`, from a part of it.
fn compose(
    t: &mut TensorBoxRef,
    shape: &[i64],
    off: &[ScalarValue],
    size: &[i64],
    stride: &[i64],
) -> Result<(), String> {
    let b = t.r#box.as_mut().unwrap();
    let banks = t.offsets.len() - b.shape.len();
    let extent: Vec<_> = std::iter::repeat_n(b.bank_count.unwrap_or_default() as i64, banks)
        .chain(b.shape.iter().copied())
        .collect();
    let (mut i, mut j) = (0, 0);
    let mut dims = Vec::new();
    while i < t.sizes.len() || j < shape.len() {
        if i < t.sizes.len() && j < shape.len() && t.sizes[i] == shape[j] {
            dims.push((
                extent[i],
                t.offsets[i].clone(),
                t.sizes[i],
                t.strides[i],
                Some(j),
            ));
            i += 1;
            j += 1;
        } else if t.sizes.get(i) == Some(&1) {
            dims.push((extent[i], t.offsets[i].clone(), 1, t.strides[i], None));
            i += 1;
        } else if shape.get(j) == Some(&1) {
            dims.push((1, ScalarValue::index(0), 1, 1, Some(j)));
            j += 1;
        } else {
            let (a, c) = (i, j);
            let err = "reshape does not preserve one strided window";
            let mut run = *t.sizes.get(i).ok_or(err)?;
            let mut wanted = *shape.get(j).ok_or(err)?;
            i += 1;
            j += 1;
            while run != wanted {
                if run < wanted {
                    run *= t.sizes.get(i).ok_or(err)?;
                    i += 1
                } else {
                    wanted *= shape.get(j).ok_or(err)?;
                    j += 1
                }
            }
            if t.strides[a..i].iter().any(|&s| s != 1)
                || (a + 1..i).any(|k| t.offsets[k].number() != Some(0) || t.sizes[k] != extent[k])
            {
                return Err(err.into());
            }
            let span: i64 = extent[a..i].iter().product();
            let start =
                t.offsets[a].number().ok_or(err)? * extent[a + 1..i].iter().product::<i64>();
            let inside = shape[c + 1..j].iter().product::<i64>();
            if inside == 0 || span % inside != 0 || start % inside != 0 {
                return Err(err.into());
            }
            dims.push((
                span / inside,
                ScalarValue::index(start / inside),
                shape[c],
                1,
                Some(c),
            ));
            for (k, &extent) in shape.iter().enumerate().take(j).skip(c + 1) {
                dims.push((extent, ScalarValue::index(0), extent, 1, Some(k)))
            }
        }
    }
    b.shape.clear();
    t.offsets.clear();
    t.sizes.clear();
    t.strides.clear();
    for (k, (extent, mut o, mut len, mut step, source)) in dims.into_iter().enumerate() {
        if k >= banks {
            b.shape.push(extent)
        }
        if let Some(j) = source {
            o = match (o.number(), off[j].number()) {
                (_, Some(0)) => o,
                (Some(0), _) if step == 1 => off[j].clone(),
                (Some(a), Some(b)) => ScalarValue::index(a + b * step),
                _ => return Err("sum of two runtime offsets cannot be encoded".into()),
            };
            len = size[j];
            step *= stride[j];
        }
        t.offsets.push(o);
        t.sizes.push(len);
        t.strides.push(step)
    }
    Ok(())
}

impl Emitter<'_> {
    fn call(&self, id: OpId, scope: Scope) -> Result<PrimOp, String> {
        let op = &self.program[id];
        let gives_tensors = op.results.first().is_some_and(|&v| self.is_tensor(v));
        let on_device = gives_tensors
            && !self.memory.owns_results(self.program, op, &self.readers)
            && !self.program.is_scalar_work(id)
            && op.written_in_place().is_none();
        let mut kwargs = BTreeMap::new();
        for (name, arg) in op.args.all() {
            let table = arg.id().is_some() && CODE_TABLES.contains(&name.as_str());
            if *arg == Arg::None || table {
                continue;
            }
            // The CPU takes a weight of one element as the number it is, but not
            // in a loop.
            let element = arg.id().and_then(|v| match &self.program.values[v].source {
                Source::Weight { element, .. } if self.memory.at[v].is_none() => Some(element),
                _ => None,
            });
            let argument =
                match element.filter(|e| scope.body == 0 && !on_device && **e != Arg::None) {
                    Some(element) => self.program.scalar(element)?.into(),
                    None => self.argument(arg, scope)?,
                };
            // The runtime reads the name PyTorch's functions give `self`.
            let name = if name == "self" { "input" } else { name };
            kwargs.insert(name.into(), argument);
        }
        if let Some(counter) = self.sync.counters.get(&id) {
            kwargs.insert("counter".into(), counter.clone().into());
        }
        Ok(PrimOp {
            name: op.name.clone(),
            target: op.schema_name(),
            op: if on_device { "call_function" } else { "cpu" }.into(),
            args: Vec::new(),
            kwargs,
        })
    }

    /// Tells `to`, the IR of `op`, where its results go.
    fn outputs(&self, op: &Op, scope: Scope, to: &mut Operation) -> Result<(), String> {
        let name = to.name.clone();
        let several = op.results.len() > 1;
        if self.memory.owns_results(self.program, op, &self.readers) {
            let read = op.results.iter().rposition(|&v| self.readers[v] > 0);
            for (k, &v) in op.results.iter().enumerate() {
                let is_read = !several || self.readers[v] > 0;
                if is_read || Some(k) < read {
                    let whole = is_read.then(|| Out::TensorBox(self.tensor_box(v)));
                    to.outputs.push(Output {
                        name: self.program.values[v].name.clone(),
                        result_type: whole,
                    });
                }
            }
            return Ok(());
        }
        if op.results.iter().all(|&v| !self.is_tensor(v)) {
            for value in op.results.iter().map(|&v| &self.program.values[v]) {
                to.output(&value.name, Out::Scalar(scalar_type(&value.computed_as)));
            }
            return Ok(());
        }
        let window = |v: ValueId| self.memory.stores[v].map(|(_, window)| window);
        let destination = |v| self.reference(v, scope).map(Out::Destination);
        if let [result] = op.results[..] {
            let value = &self.program.values[result];
            let out = if let Some(source) = op.written_in_place() {
                destination(source)?
            } else if self.kept(result) {
                Out::Scalar(scalar_type(&value.computed_as))
            } else {
                let window = window(result);
                destination(window.ok_or_else(|| format!("{}: missing destination", op.name))?)?
            };
            to.output(&name, out);
            return Ok(());
        }
        let stored = op.results.iter().rposition(|&v| window(v).is_some());
        let stored = stored.ok_or_else(|| format!("{}: missing destination", op.name))?;
        for (k, &v) in op.results[..=stored].iter().enumerate() {
            let window =
                window(v).ok_or_else(|| format!("{}: result {k} is never stored", op.name))?;
            to.output(&format!("{name}_{k}"), destination(window)?);
        }
        Ok(())
    }

    fn compute(&self, id: OpId) -> Result<Operation, String> {
        let op = &self.program[id];
        let scope = Scope {
            body: self.body[id.index()],
            grouped: false,
        };
        let mut to = match &op.kind {
            OpKind::Pass(pass) => self.pass(pass, scope)?,
            _ => Operation::new(&op.name, OpType::Prim(self.call(id, scope)?)),
        };
        self.outputs(op, scope, &mut to)?;
        Ok(to)
    }

    fn pass(&self, pass: &Pass, around: Scope) -> Result<Operation, String> {
        let prims: Vec<_> = self.program.prims(pass.body).collect();
        let scope = match prims[..] {
            [_] if pass.scratch.is_empty() => around,
            _ => Scope {
                body: pass.body,
                grouped: true,
            },
        };
        let calls = prims.iter().map(|&prim| self.call(prim, scope));
        let mut calls = calls.collect::<Result<Vec<_>, _>>()?;
        if !pass.scratch.is_empty() {
            let product = |&prim: &OpId| self.program[prim].kind.is_product();
            let place = prims.iter().position(product).unwrap_or(0);
            let call = calls.get_mut(place);
            let call = call.ok_or_else(|| format!("{}: empty scratch region", pass.name))?;
            for (name, buffer) in &pass.scratch {
                let argument = self.argument(&Arg::Value(*buffer), around)?;
                call.kwargs.insert(name.clone(), argument);
            }
        }
        let kind = match <[PrimOp; 1]>::try_from(calls) {
            Ok([call]) => OpType::Prim(call),
            Err(op_list) => OpType::Fused(PrimOpList { op_list }),
        };
        let mut to = Operation::new(&pass.name, kind);
        if let Some(Cut::Mapped { orders, blocks }) = &pass.cut {
            to.tiling = Some(tiling(&pass.name, orders, blocks)?);
        }
        Ok(to)
    }

    fn counted(&self, id: OpId, op: &Op) -> Result<Operation, String> {
        let OpKind::Loop {
            body,
            start,
            end,
            step,
        } = op.kind
        else {
            return Err(format!("{} is no loop", op.name));
        };
        let inner = &self.program.bodies[body];
        let carried = op.args.get("carried").items();
        let (Some(&index), Some(&last_index)) = (inner.inputs.first(), op.results.first()) else {
            return Err(format!("{} has no index", op.name));
        };
        if step <= 0
            || [&inner.inputs, &op.results]
                .iter()
                .any(|v| v.len() != carried.len())
        {
            return Err(format!("{} has invalid bounds", op.name));
        }
        let mut region = Region {
            ops: self.region(body)?,
            yields: vec![],
        };
        let mut iter_args = Vec::new();
        let mut outputs = Vec::new();
        let mut carry = |arg: LoopIterArg, output: &str, next: ScalarValue| {
            outputs.push(Output {
                name: output.into(),
                result_type: Some(Out::Scalar(arg.r#type)),
            });
            iter_args.push(arg);
            region.yields.push(next);
        };
        let own = |j: usize, name: &str| -> Result<_, String> {
            let input = &self.program.values[inner.inputs[j]];
            let arg = LoopIterArg {
                name: name.into(),
                r#type: scalar_type(&input.computed_as),
                initial: Some(self.program.scalar(&carried[j])?),
            };
            let next = self.program.scalar(&inner.results[j])?;
            Ok((arg, &self.program.values[op.results[j]].name, next))
        };
        for (j, &input) in inner.inputs.iter().enumerate().skip(1) {
            let (arg, output, next) = own(j, &self.program.values[input].name)?;
            carry(arg, output, next);
        }
        if let Some(control) = self.sync.control.get(&id) {
            for (k, result) in control.results.iter().enumerate() {
                let next = control.yields[0][k].clone();
                carry(control.initial[k].clone(), result, next);
            }
        }
        if self.readers[last_index] > 0 {
            let (arg, output, next) = own(0, &format!("{}_steps", op.name))?;
            carry(arg, output, next);
        }
        let for_loop = ForLoop {
            iv: self.program.values[index].name.clone(),
            start: Some(ScalarValue::index(start)),
            end: Some(ScalarValue::index(end)),
            step: Some(ScalarValue::index(step)),
            iter_args,
            body: Some(region),
        };
        let mut to = Operation::new(
            &op.name,
            OpType::Loop(LoopOp {
                loop_type: Some(loop_op::LoopType::ForLoop(for_loop)),
            }),
        );
        to.outputs = outputs;
        Ok(to)
    }

    fn conditional(&self, id: OpId, op: &Op) -> Result<Operation, String> {
        // Its sides write what they give into buffers around it.
        if let Some(&left) = op.results.first() {
            let name = &self.program.values[left].name;
            return Err(format!("{name} has no storage"));
        }
        let control = self.sync.control.get(&id);
        let mut regions = vec![];
        for (side, body) in op.bodies().enumerate() {
            regions.push(Region {
                ops: self.region(body)?,
                yields: control.map_or(vec![], |control| control.yields[side].clone()),
            });
        }
        let mut to = Operation::new(
            &op.name,
            OpType::Cond(CondOp {
                predicate: Some(self.program.scalar(op.args.get("predicate"))?),
                false_region: regions.pop(),
                true_region: regions.pop(),
            }),
        );
        for name in control.iter().flat_map(|control| &control.results) {
            to.output(name, Out::Scalar(4));
        }
        Ok(to)
    }

    fn region(&self, body: BodyId) -> Result<Vec<Operation>, String> {
        let mut ops = vec![];
        let mut commits = HashMap::new();
        for &id in &self.program.bodies[body].order {
            let op = &self.program[id];
            if let Some(before) = self.sync.before.get(&id) {
                ops.extend(before.iter().cloned())
            }
            if let Some((name, dispatch)) = self.sync.commits.get(&id) {
                let mut dispatch = dispatch.clone();
                dispatch.body = Some(Region {
                    ops: vec![self.compute(id)?],
                    yields: vec![],
                });
                // It names its windows, so it stands behind the last one.
                let stores = op.results.iter().filter_map(|&v| self.memory.stores[v]);
                let end = stores.map(|(store, _)| store).max().unwrap_or(id);
                commits.insert(end, Operation::new(name, OpType::Async(dispatch)));
            } else {
                match op.kind {
                    OpKind::Insert | OpKind::Window { .. } => {}
                    OpKind::Loop { .. } => ops.push(self.counted(id, op)?),
                    OpKind::Branch { .. } => ops.push(self.conditional(id, op)?),
                    OpKind::ReadNumber if op.operands().all(|v| self.kept(v)) => {}
                    _ if self.program.is_alias(id) => {}
                    _ => ops.push(self.compute(id)?),
                }
            }
            ops.extend(commits.remove(&id));
            if let Some(after) = self.sync.after.get(&id) {
                ops.extend(after.iter().cloned())
            }
        }
        Ok(ops)
    }

    /// The value with memory of its own that a tensor lies in or is stored to.
    fn owner(&self, mut value: ValueId) -> Result<ValueId, String> {
        while !self.owns(value) {
            let stored = || self.memory.stores[value].map(|(_, window)| window);
            let next = self.program.lies_in(value).or_else(stored);
            let name = &self.program.values[value].name;
            value = next.ok_or_else(|| format!("{name} has no storage"))?;
        }
        Ok(value)
    }
}

/// The loops of the array's two memory levels, inner first.
fn tiling(name: &str, orders: &[[i64; 4]], blocks: &[[i64; 4]]) -> Result<Tiling, String> {
    let mut tiling = Tiling {
        name: name.into(),
        ..Default::default()
    };
    for level in [1, 2] {
        let loops = || orders.iter().zip(blocks);
        let at = |place| loops().position(|(order, _)| order[level] == place);
        let loop_bounds: Vec<_> = (0..)
            .map_while(at)
            .map(|index| LoopBound {
                r#loop: index as i32,
                bound: blocks[index][level] as i32,
            })
            .collect();
        let placed = |order: &[i64; 4]| order[level] < loop_bounds.len() as i64;
        if loops().any(|(order, block)| block[level] > 1 && !placed(order)) {
            return Err(format!("{name}: invalid loop order"));
        }
        tiling.level_tilings.push(LevelTiling { loop_bounds });
    }
    Ok(tiling)
}

/// The program as the IR.
pub fn emit(program: &Program, memory: &MemoryPlan, sync: &Schedule) -> Result<Model, String> {
    let mut body = vec![0; program.run_order().len()];
    for (inner, op) in program.run_order() {
        body[op.index()] = inner;
    }
    let emitter = Emitter {
        body,
        program,
        memory,
        sync,
        readers: program.reader_counts(),
    };
    let mut model = Model {
        ops: emitter.region(0)?,
        ..Default::default()
    };
    for &input in &program.main().inputs {
        if emitter.is_tensor(input) {
            model.inputs.push(emitter.tensor_box(input));
        }
    }
    for (id, value) in program.values.iter().enumerate() {
        if matches!(value.source, Source::Weight { .. }) && memory.at[id].is_some() {
            model.parameters.push(emitter.tensor_box(id));
        }
    }
    // A scalar the program has itself stays, though nothing reads it.
    let run = program.run_order().into_iter();
    let own = run.map(|(_, op)| &*program[op].name).collect();
    prune(&mut model.ops, &mut HashSet::new(), &own);
    for result in program.main().results.iter().filter_map(Arg::id) {
        if emitter.is_tensor(result) {
            let owner = emitter.owner(result)?;
            model.outputs.push(emitter.tensor_box(owner));
        }
    }
    Ok(model)
}

// Remove unused scalar calculations and give unused loop results their
// positional SSA names. Tensor writes and both arms of a branch remain.
fn collect(s: &ScalarValue, used: &mut HashSet<String>) {
    if let Some(k) = s.symbol() {
        used.insert(k.into());
    }
}
fn read_args(p: &PrimOp, used: &mut HashSet<String>) {
    for arg in p.kwargs.values() {
        match &arg.arg_type {
            Some(A::TensorBox(t)) => t.offsets.iter().for_each(|s| collect(s, used)),
            Some(A::TensorBoxList(l)) => l
                .values
                .iter()
                .flat_map(|t| &t.offsets)
                .for_each(|s| collect(s, used)),
            Some(A::Scalar(s)) => collect(s, used),
            Some(A::ScalarList(l)) => l.values.iter().for_each(|s| collect(s, used)),
            _ => {}
        }
    }
}
fn prune(ops: &mut Vec<Operation>, used: &mut HashSet<String>, original: &HashSet<&str>) {
    for op in ops.iter_mut().rev() {
        match op.op_type.as_mut().unwrap() {
            OpType::Loop(l) => {
                let Some(loop_op::LoopType::ForLoop(f)) = &mut l.loop_type else {
                    continue;
                };
                for (j, out) in op.outputs.iter_mut().enumerate() {
                    if !used.contains(&out.name) {
                        out.name = format!("{}_{}", op.name, j + 1)
                    }
                }
                for a in &f.iter_args {
                    collect(a.initial.as_ref().unwrap(), used)
                }
                let body = f.body.as_mut().unwrap();
                let mut local = HashSet::new();
                for y in &body.yields {
                    collect(y, &mut local);
                }
                prune(&mut body.ops, &mut local, original);
                used.extend(local);
                for out in &op.outputs {
                    used.remove(&out.name);
                }
            }
            OpType::Cond(c) => {
                collect(c.predicate.as_ref().unwrap(), used);
                let take: Vec<_> = op.outputs.iter().map(|o| used.contains(&o.name)).collect();
                let mut it = take.iter();
                op.outputs.retain(|_| *it.next().unwrap());
                for region in [&mut c.true_region, &mut c.false_region]
                    .into_iter()
                    .flatten()
                {
                    let mut it = take.iter();
                    region.yields.retain(|_| *it.next().unwrap());
                    let mut local = HashSet::new();
                    for y in &region.yields {
                        collect(y, &mut local)
                    }
                    prune(&mut region.ops, &mut local, original);
                    used.extend(local);
                }
                for slot in [&mut c.true_region, &mut c.false_region] {
                    if slot
                        .as_ref()
                        .is_some_and(|r| r.ops.is_empty() && r.yields.is_empty())
                    {
                        *slot = None;
                    }
                }
                for out in &op.outputs {
                    used.remove(&out.name);
                }
            }
            OpType::Async(d) => {
                for w in &d.waits {
                    collect(w.threshold.as_ref().unwrap(), used)
                }
                prune(&mut d.body.as_mut().unwrap().ops, used, original);
            }
            OpType::Prim(p) => {
                if !p.target.contains("::")
                    && !original.contains(&*p.name)
                    && op.outputs.iter().all(|x| !used.contains(&x.name))
                {
                    op.op_type = None;
                } else {
                    for output in &op.outputs {
                        used.remove(&output.name);
                    }
                    read_args(p, used)
                }
            }
            OpType::Fused(f) => {
                for p in &f.op_list {
                    for output in &op.outputs {
                        used.remove(&output.name);
                    }
                    read_args(p, used)
                }
            }
        }
    }
    ops.retain(|o| o.op_type.is_some())
}

use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage, Kind, MapKey, Value};
use std::fmt::Write;

/// A float as Python prints it, with a sign and two digits in the exponent.
pub fn float_text(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_owned();
    }
    let text = format!("{v:?}");
    match text.split_once('e') {
        Some((digits, exponent)) => {
            format!("{digits}e{:+03}", exponent.parse::<i32>().unwrap())
        }
        None => text,
    }
}

fn print_value(out: &mut String, depth: usize, name: &str, kind: &Kind, v: &Value) {
    let indent = 2 * depth;
    match v {
        Value::Message(m) => {
            writeln!(out, "{:indent$}{name} {{", "").unwrap();
            for (field, value) in m.fields() {
                print_value(out, depth + 1, field.name(), &field.kind(), value)
            }
            writeln!(out, "{:indent$}}}", "").unwrap()
        }
        Value::List(l) => {
            for value in l {
                print_value(out, depth, name, kind, value)
            }
        }
        Value::Map(map) => {
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort_unstable();
            for key in keys {
                let MapKey::String(k) = key else {
                    unreachable!()
                };
                writeln!(out, "{:indent$}{name} {{\n{:indent$}  key: {k:?}", "", "").unwrap();
                print_value(out, depth + 1, "value", kind, &map[key]);
                writeln!(out, "{:indent$}}}", "").unwrap()
            }
        }
        x => {
            write!(out, "{:indent$}{name}: ", "").unwrap();
            match x {
                Value::EnumNumber(i) => {
                    if let Kind::Enum(e) = kind {
                        out.push_str(e.get_value(*i).unwrap().name())
                    }
                }
                Value::Bool(b) => write!(out, "{b}").unwrap(),
                Value::I64(v) => write!(out, "{v}").unwrap(),
                Value::I32(v) => write!(out, "{v}").unwrap(),
                Value::U32(v) => write!(out, "{v}").unwrap(),
                Value::U64(v) => write!(out, "{v}").unwrap(),
                Value::String(s) => write!(out, "{s:?}").unwrap(),
                Value::F64(v) => out.push_str(&float_text(*v)),
                _ => unreachable!(),
            }
            out.push('\n')
        }
    }
}
pub fn text(model: &Model) -> Result<String, String> {
    let pool =
        DescriptorPool::decode(&include_bytes!(concat!(env!("OUT_DIR"), "/voyager.bin"))[..])
            .map_err(|e| e.to_string())?;
    let descriptor = pool.get_message_by_name("voyager.Model").unwrap();
    let mut out = String::new();
    // Convert one top-level operation at a time to keep memory bounded.
    let mut one = Model {
        inputs: model.inputs.clone(),
        parameters: model.parameters.clone(),
        outputs: model.outputs.clone(),
        ops: vec![],
    };
    for op in std::iter::once(None).chain(model.ops.iter().map(Some)) {
        if let Some(op) = op {
            one.ops.push(op.clone())
        }
        let message = DynamicMessage::decode(descriptor.clone(), one.encode_to_vec().as_slice())
            .map_err(|e| e.to_string())?;
        for (field, value) in message.fields() {
            print_value(&mut out, 0, field.name(), &field.kind(), value)
        }
        one.clear();
    }
    Ok(out)
}

pub struct Layer {
    pub name: String,
    pub group: usize,
    pub first: usize,
    pub last: usize,
    pub trips: i64,
}
impl Layer {
    /// The ops of `model` that each kernel became, in order.
    pub fn all(program: &Program, model: &Model, sync: &Schedule) -> Result<Vec<Self>, String> {
        let origins = sync.origins(program, 0);
        let mut groups = HashMap::new();
        let mut seen = HashSet::new();
        let mut rows: Vec<Self> = Vec::new();
        for (i, op) in model.ops.iter().enumerate() {
            let from = &program[origins[&*op.name]];
            let Some(layer) = from.layer.map(|id| &program.layers[id]) else {
                continue;
            };
            // An op of the model that is no kernel has a row when it computes.
            let computes = matches!(from.kind, OpKind::Host { computes: true });
            if !computes && layer.group.is_none() && layer.main_op.is_some() {
                continue;
            }
            let trips = match from.kind {
                OpKind::Loop {
                    start, end, step, ..
                } if op.name == from.name => crate::hardware::ceil(end - start, step).max(1),
                _ => 1,
            };
            if let Some(row) = rows.last_mut().filter(|row| row.name == layer.name) {
                row.last = i;
                row.trips = row.trips.max(trips);
                continue;
            }
            if !seen.insert(&layer.name) {
                let name = &layer.name;
                return Err(format!("layer {name} has split instruction ranges"));
            }
            let next = groups.len();
            let alone = layer.group.is_none().then_some(&layer.name);
            rows.push(Self {
                name: layer.name.clone(),
                first: i,
                last: i,
                group: *groups.entry((layer.group, alone)).or_insert(next),
                trips,
            });
        }
        Ok(rows)
    }
}
pub fn table(m: &Model, rows: &[Layer]) -> String {
    let mut widths = [0; 5];
    let entries: Vec<_> = rows
        .iter()
        .map(|r| {
            let entry = [
                r.name.clone(),
                m.ops[r.first].name.clone(),
                m.ops[r.last].name.clone(),
                r.group.to_string(),
                r.trips.to_string(),
            ];
            for (w, e) in widths.iter_mut().zip(&entry) {
                *w = (*w).max(e.len())
            }
            entry
        })
        .collect();
    let [a, b, c, d, e] = widths;
    entries
        .into_iter()
        .map(|[n, first, last, k, t]| format!("{n:a$}  {first:b$}  {last:c$}  {k:>d$}  {t:>e$}"))
        .collect::<Vec<_>>()
        .join("\n")
}
