//! Writes a module as the messages of `voyager_ir.proto`: for each operation that
//! does something, one message.
use super::accesses::{only_names, VECTOR};
use super::hardware::ceil;
use super::protobuf::pb::{
    argument::ArgType as A, operation::OpType, output::ResultType as Out, scalar_value::Value as V,
    Memory as Place, *,
};
use crate::codegen::ir::module::{fail, Arg, Module, OpId, Operation as Op, RegionId, Result};
use crate::codegen::ir::module::{Contents, Source, Space, Type, ValueId};
use crate::codegen::ir::numbers::given_at_end;
use crate::codegen::ir::ops::{self, is_written, Argument as Declared};
use crate::codegen::ir::views::is_view;
use crate::codegen::memory::{is_left_out, Addresses};
use std::collections::BTreeMap;
use std::ops::Range;

/// The arguments that name a table of another dtype's codes, which the dtype
/// tells.
const CODE_TABLES: [&str; 4] = ["qmap", "input_qmap", "output_qmap", "scale_qmap"];

/// The type of a number in a message, by what it is.
const SCALAR_BOOL: i32 = 1;
const SCALAR_INDEX: i32 = 4;
const SCALAR_FLOAT: i32 = 5;
const SCALAR_BF16: i32 = 8;

/// Which messages of the program each operation of the function became.
pub type Messages = Vec<(OpId, Range<usize>)>;

/// The program and its messages.
pub fn emit(module: &Module, addresses: &Addresses) -> Result<(Model, Messages)> {
    let function = &module[module[module.body].operations[0]];
    let region = function.regions[0];
    let emitter = Emitter {
        module,
        body: region,
        addresses,
    };
    let mut model = Model::default();
    let mut messages = vec![];
    for &op in &module[region].operations {
        let first = model.ops.len();
        model.ops.extend(emitter.operation(op)?);
        messages.push((op, first..model.ops.len()));
    }
    for &input in &module[region].arguments {
        if module[input].typ.space().is_some() {
            model.inputs.push(emitter.tensor_box(input)?);
        }
    }
    for op in module.walk(region) {
        let is_parameter = module[op].target == ops::GET_ATTR;
        if let Some(&value) = module[op].results.first().filter(|_| is_parameter) {
            if addresses.contains_key(&value) {
                model.parameters.push(emitter.tensor_box(value)?);
            }
        }
    }
    for arg in given_at_end(module, region)? {
        if let Arg::Value(value) = arg {
            let whole = emitter.tensor_box(module.buffer(*value))?;
            model.outputs.push(whole);
        }
    }
    Ok((model, messages))
}

struct Emitter<'a> {
    module: &'a Module,
    /// The body of the program.
    body: RegionId,
    addresses: &'a Addresses,
}

impl Emitter<'_> {
    fn region(&self, region: RegionId) -> Result<Vec<Operation>> {
        let mut messages = vec![];
        for &op in &self.module[region].operations {
            messages.extend(self.operation(op)?);
        }
        Ok(messages)
    }

    /// Its message; none for one that only names something, and for a kernel those
    /// of all in it.
    fn operation(&self, op: OpId) -> Result<Vec<Operation>> {
        let operation = &self.module[op];
        let message = match operation.target {
            ops::KERNEL => {
                let messages = self.region(operation.regions[0]);
                return messages.map_err(|why| why.of_kernel(&operation.name));
            }
            ops::FOR => self.counted(operation)?,
            ops::IF => self.conditional(operation)?,
            ops::DISPATCH => self.dispatch(operation)?,
            ops::ALLOC => return Ok(self.alloc(operation)?.into_iter().collect()),
            ops::GET_ATTR | ops::SUBVIEW | ops::RETURN | ops::YIELD | ops::SCF_YIELD => {
                return Ok(vec![]);
            }
            ops::LOCAL_SCALAR_DENSE if self.is_kept(operation.arg("self")?) => return Ok(vec![]),
            target if is_view(target) => return Ok(vec![]),
            _ => self.on_cpu(op)?,
        };
        Ok(vec![message])
    }

    /// A buffer; None for a result that is left out, and for a number that the CPU
    /// keeps, which the op that computes it declares.
    fn alloc(&self, op: &Op) -> Result<Option<Operation>> {
        let buffer = op.results[0];
        let space = match self.module[buffer].typ.space() {
            Some(Space::Register) => 0,
            Some(Space::Scratchpad) => 2,
            Some(Space::Dram) if !is_left_out(self.module, buffer) => 3,
            _ => return Ok(None),
        };
        let size = op.arg::<Vec<i64>>("size")?.into_iter();
        let size = ScalarValueList {
            values: size.map(ScalarValue::index).collect(),
        };
        let whole = self.tensor_box(buffer)?;
        let kwargs = [
            ("dtype", A::StrValue(whole.dtype.clone())),
            (
                "num_slots",
                A::Scalar(ScalarValue::index(op.arg("num_slots")?)),
            ),
            ("size", A::ScalarList(size)),
            ("space", A::Scalar(ScalarValue::index(space))),
        ];
        let kwargs = kwargs.map(|(name, value)| (name, value.into()));
        let mut message = Operation::cpu(&op.name, "voyager::alloc", &kwargs);
        message.output(&op.name, Out::TensorBox(whole));
        Ok(Some(message))
    }

    /// An operation of the CPU or the DMA.
    fn on_cpu(&self, op: OpId) -> Result<Operation> {
        let operation = &self.module[op];
        let call = self.call(operation, "cpu")?;
        let mut message = Operation::new(&operation.name, OpType::Prim(call));
        let is_ours = operation.target.schema().rule.is_some();
        for &result in &operation.results {
            message.output(&self.name(result), Out::Scalar(self.scalar_type(result)));
        }
        if is_ours {
            return Ok(message);
        }
        let arguments = operation.target.schema().arguments.iter();
        let written = arguments.filter(|argument| is_written(&argument.alias));
        let written = written.map(|argument| operation.arg(&argument.name));
        let written: Vec<ValueId> = written.collect::<Result<_>>()?;
        for (nth, &buffer) in written.iter().enumerate() {
            let is_kept = self.is_kept(buffer);
            let output = match is_kept {
                _ if is_left_out(self.module, buffer) => None,
                true => Some(Out::Scalar(self.scalar_type(buffer))),
                false => Some(Out::Destination(self.reference(buffer)?)),
            };
            let name = match is_kept {
                true => self.name(buffer),
                false => result_name(&operation.name, nth, written.len()),
            };
            message.outputs.push(Output {
                name,
                result_type: output,
            });
        }
        // One that is left out only says that others follow.
        while message
            .outputs
            .pop_if(|last| last.result_type.is_none())
            .is_some()
        {}
        Ok(message)
    }

    fn dispatch(&self, op: &Op) -> Result<Operation> {
        let mut calls = vec![];
        let mut matrix_op = 0;
        for &inner in &self.module[op.regions[0]].operations {
            let inner = &self.module[inner];
            if inner.target == ops::YIELD || only_names(self.module, inner)? {
                continue;
            }
            if inner.target.is_matrix() {
                matrix_op = calls.len();
            }
            calls.push(self.call(inner, "call_function")?);
        }
        let Some(last) = calls.last() else {
            return fail(format!("{}: it runs nothing", op.name));
        };
        let name = last.name.clone();
        for (argument, buffer) in op.arg::<Vec<(&str, ValueId)>>("scratch")? {
            let buffer = self.reference(buffer)?.into();
            calls[matrix_op].kwargs.insert(argument.into(), buffer);
        }
        let kind = match <[PrimOp; 1]>::try_from(calls) {
            Ok([call]) => OpType::Prim(call),
            Err(op_list) => OpType::Fused(PrimOpList { op_list }),
        };
        let mut pass = Operation::new(&name, kind);
        pass.tiling = tiling(&name, op)?;
        let outs: Vec<ValueId> = op.arg("outs")?;
        for (nth, &out) in outs.iter().enumerate() {
            let name = result_name(&name, nth, outs.len());
            pass.output(&name, Out::Destination(self.reference(out)?));
        }
        let mut waits = vec![];
        for (unit, counter, threshold) in op.arg::<Vec<(&str, ValueId, &Arg)>>("waits")? {
            waits.push(CounterWait {
                // The matrix units start together, and wait as one.
                unit: if unit == VECTOR { VECTOR } else { "matrix" }.into(),
                counter: Some(self.reference(counter)?),
                threshold: Some(self.scalar(threshold)?),
            });
        }
        let post = op.arg::<Option<ValueId>>("post")?;
        let dispatch = AsyncOp {
            waits,
            post: post.map(|post| self.reference(post)).transpose()?,
            body: Some(Region {
                ops: vec![pass],
                yields: vec![],
            }),
        };
        Ok(Operation::new(&op.name, OpType::Async(dispatch)))
    }

    fn counted(&self, op: &Op) -> Result<Operation> {
        let body = op.regions[0];
        let arguments = &self.module[body].arguments;
        let begins: Vec<&Arg> = op.arg("init_args")?;
        let iter_args = arguments[1..].iter().zip(begins).map(|(&carried, begins)| {
            Ok(LoopIterArg {
                name: self.name(carried),
                r#type: self.scalar_type(carried),
                initial: Some(self.scalar(begins)?),
            })
        });
        let bound = |name| Ok(Some(self.scalar(op.arg(name)?)?));
        let for_loop = ForLoop {
            iv: self.name(arguments[0]),
            start: bound("lower")?,
            end: bound("upper")?,
            step: bound("step")?,
            iter_args: iter_args.collect::<Result<_>>()?,
            body: Some(self.nested(body)?),
        };
        let kind = OpType::Loop(LoopOp {
            loop_type: Some(loop_op::LoopType::ForLoop(for_loop)),
        });
        Ok(self.giving(op, kind))
    }

    fn conditional(&self, op: &Op) -> Result<Operation> {
        let otherwise = op.regions.get(1);
        let kind = OpType::Cond(CondOp {
            predicate: Some(self.scalar(op.arg("condition")?)?),
            true_region: Some(self.nested(op.regions[0])?),
            false_region: otherwise.map(|&region| self.nested(region)).transpose()?,
        });
        Ok(self.giving(op, kind))
    }

    /// A loop or a condition, which gives numbers.
    fn giving(&self, op: &Op, kind: OpType) -> Operation {
        let mut message = Operation::new(&op.name, kind);
        for &result in &op.results {
            message.output(&self.name(result), Out::Scalar(self.scalar_type(result)));
        }
        message
    }

    fn nested(&self, region: RegionId) -> Result<Region> {
        let given = given_at_end(self.module, region)?.into_iter();
        Ok(Region {
            ops: self.region(region)?,
            yields: given.map(|arg| self.scalar(arg)).collect::<Result<_>>()?,
        })
    }
}

/// One call of an op, and what it is given.
impl Emitter<'_> {
    fn call(&self, op: &Op, runs_on: &str) -> Result<PrimOp> {
        let mut kwargs = BTreeMap::new();
        for (i, argument) in op.target.schema().arguments.iter().enumerate() {
            let given = op.args.get(i).or_else(|| op.kwargs.get(&argument.name));
            let Some(arg) = given.or(argument.default.as_ref()) else {
                continue;
            };
            let is_table = CODE_TABLES.contains(&&*argument.name) && matches!(arg, Arg::Value(_));
            let is_out = op.target.schema().writes_of.is_some() && is_written(&argument.alias);
            if *arg == Arg::None || is_table || is_out {
                continue;
            }
            let (name, mut value) = self.argument(op, argument, arg)?;
            if let ("cpu", true, Arg::Value(of)) = (runs_on, op.parent == self.body, arg) {
                // The CPU takes a scale as the number it is, but not in a kernel.
                if let Some(element) = self.element(*of) {
                    value = element.into();
                }
            }
            kwargs.insert(name, value);
        }
        Ok(PrimOp {
            name: op.name.clone(),
            target: self.target(op)?,
            op: runs_on.into(),
            args: vec![],
            kwargs,
        })
    }

    /// An op as the runtime calls it: `aten::linear`. Its overload follows from
    /// the arguments.
    fn target(&self, op: &Op) -> Result<String> {
        let schema = op.target.schema();
        let name = schema.writes_of.clone();
        let name = name.unwrap_or_else(|| op.target.to_string());
        let mut parts = name.split('.');
        let (Some(space), Some(name)) = (parts.next(), parts.next()) else {
            return fail(format!("{} has no name of two parts", op.target));
        };
        Ok(match op.target {
            ops::ADDI => "add".into(),
            ops::SUBI => "sub".into(),
            ops::MULI => "mul".into(),
            ops::DIVSI => "floordiv".into(),
            ops::REMSI => "mod".into(),
            ops::ANDI => "and_".into(),
            ops::ORI => "or_".into(),
            ops::SELECT => "sym_ite".into(),
            ops::CMPI => match op.arg("predicate")? {
                "slt" => "lt".into(),
                "sle" => "le".into(),
                "sgt" => "gt".into(),
                "sge" => "ge".into(),
                same => same.into(),
            },
            // The CPU reads a number from the scratchpad.
            ops::CLONE_OUT if self.is_kept(op.arg("out")?) => "aten::_local_scalar_dense".into(),
            // It writes a part of what it is given.
            ops::INDEX_PUT_OUT if self.updates(op)? => format!("{space}::{name}_"),
            _ => format!("{space}::{name}"),
        })
    }

    /// Whether an op writes its result over its own `self`.
    fn updates(&self, op: &Op) -> Result<bool> {
        let schema = op.target.schema();
        if schema.position("self").is_none() || schema.position("out").is_none() {
            return Ok(false);
        }
        Ok(op.arg::<ValueId>("self")? == op.arg::<ValueId>("out")?)
    }

    /// An argument, by the name the runtime has for it.
    fn argument(&self, op: &Op, declared: &Declared, arg: &Arg) -> Result<(String, Argument)> {
        let is_arithmetic = op.target.to_string().starts_with("arith.");
        let name = match &*declared.name {
            "self" => "input",
            "lhs" if is_arithmetic => "input",
            "rhs" if is_arithmetic => "other",
            "condition" if is_arithmetic => "b",
            "true_value" if is_arithmetic => "t",
            "false_value" if is_arithmetic => "f",
            name => name,
        };
        let is_tensor = |arg: &Arg| match arg {
            Arg::Value(v) => !self.is_number(*v) && !self.is_kept(*v),
            _ => false,
        };
        let value = match arg {
            Arg::Value(value) if is_tensor(arg) => A::TensorBox(self.reference(*value)?),
            Arg::Str(text) => A::StrValue(text.clone()),
            Arg::Dtype(dtype) => A::StrValue(dtype.0.clone()),
            Arg::List(items) if items.iter().any(is_tensor) => {
                let values = items.iter().map(|item| match item {
                    Arg::Value(value) => self.reference(*value),
                    _ => Ok(TensorBoxRef::default()),
                });
                let values = values.collect::<Result<_>>()?;
                A::TensorBoxList(TensorBoxRefList { values })
            }
            Arg::List(items) => {
                let values = items.iter().map(|item| self.scalar(item));
                let values = values.collect::<Result<_>>()?;
                A::ScalarList(ScalarValueList { values })
            }
            _ => A::Scalar(self.scalar(arg)?),
        };
        Ok((name.into(), value.into()))
    }

    /// A number: a constant, one the CPU has computed, or a tensor of one element
    /// that it keeps.
    fn scalar(&self, arg: &Arg) -> Result<ScalarValue> {
        let value = match arg {
            Arg::Value(value) => {
                let mut value = self.outside(*value);
                if let Source::Result(op) = self.module[value].source {
                    let op = &self.module[op];
                    if op.target == ops::LOCAL_SCALAR_DENSE && self.is_kept(op.arg("self")?) {
                        value = op.arg("self")?;
                    }
                }
                value = self.module.buffer(value);
                let name = self.name(value);
                return Ok(ScalarValue::named(&name, self.scalar_type(value)));
            }
            Arg::Bool(holds) => V::BoolValue(*holds),
            Arg::Int(n) => V::IntValue(*n),
            Arg::Float(x) => V::FloatValue(*x),
            Arg::None => return Ok(ScalarValue::default()),
            other => return fail(format!("{other:?} is no number")),
        };
        Ok(ScalarValue {
            value: Some(value),
            r#type: 0,
        })
    }

    /// The number a parameter of one element holds, which has no address.
    fn element(&self, value: ValueId) -> Option<ScalarValue> {
        let Source::Result(op) = self.module[value].source else {
            return None;
        };
        let typ = &self.module[value].typ;
        let is_one = typ.shape().iter().all(|&n| n == 1);
        if self.module[op].target != ops::GET_ATTR || self.has_address(value) || !is_one {
            return None;
        }
        let path: &str = self.module[op].arg("target").ok()?;
        let number = match self.module.parameters()[path].contents? {
            Contents::Fill(number) => number,
            Contents::CountsFrom(first) => first as f64,
            Contents::ZeroAt(_) | Contents::Finite | Contents::CausalMask { .. } => return None,
        };
        let number = match self.scalar_type(value) {
            SCALAR_FLOAT | SCALAR_BF16 => V::FloatValue(number),
            SCALAR_BOOL => V::BoolValue(number != 0.),
            _ => V::IntValue(number as i64),
        };
        Some(ScalarValue {
            value: Some(number),
            r#type: 0,
        })
    }

    fn has_address(&self, value: ValueId) -> bool {
        self.addresses.contains_key(&value)
    }

    fn scalar_type(&self, value: ValueId) -> i32 {
        match &self.module[value].typ {
            Type::Bool => SCALAR_BOOL,
            Type::Index => SCALAR_INDEX,
            Type::Tensor { dtype, .. } | Type::Memref { dtype, .. } => match &*dtype.0 {
                "bool" => SCALAR_BOOL,
                "bfloat16" => SCALAR_BF16,
                name if name.contains("float") => SCALAR_FLOAT,
                _ => SCALAR_INDEX,
            },
        }
    }

    fn is_number(&self, value: ValueId) -> bool {
        matches!(self.module[value].typ, Type::Index | Type::Bool)
    }

    /// What a dispatch gives its region for one of its arguments.
    fn outside(&self, value: ValueId) -> ValueId {
        let Source::Argument(region) = self.module[value].source else {
            return value;
        };
        let place = self.module[region]
            .arguments
            .iter()
            .position(|&v| v == value);
        let around = self.module[region].parent.map(|op| &self.module[op]);
        match (place, around) {
            (Some(place), Some(op)) if op.target == ops::DISPATCH => op
                .arg::<Vec<ValueId>>("ins")
                .map_or(value, |ins| ins[place]),
            _ => value,
        }
    }

    /// Whether the CPU keeps a tensor of one element as a number.
    fn is_kept(&self, value: ValueId) -> bool {
        let buffer = self.module.buffer(self.outside(value));
        let is_made = match self.module[buffer].source {
            Source::Result(op) => self.module[op].target == ops::ALLOC,
            Source::Argument(_) => false,
        };
        is_made && self.module[buffer].typ.space() == Some(Space::Immediate)
    }

    /// The name of a value, as one word.
    fn name(&self, value: ValueId) -> String {
        self.module[value].name.replace('#', "__")
    }
}

/// What a message calls the `nth` of the results that an op writes into buffers:
/// after the op, since the buffers have names of their own.
fn result_name(op: &str, nth: usize, results: usize) -> String {
    match results {
        1 => op.to_string(),
        _ => format!("{op}_{nth}"),
    }
}

/// How an op names a tensor.
impl Emitter<'_> {
    /// A whole buffer.
    fn tensor_box(&self, buffer: ValueId) -> Result<TensorBox> {
        let value = &self.module[buffer];
        let Type::Memref {
            shape,
            dtype,
            space,
            ..
        } = &value.typ
        else {
            return fail(format!("%{} is no buffer", value.name));
        };
        let slots: i64 = match value.source {
            Source::Result(op) if self.module[op].target == ops::ALLOC => {
                self.module[op].arg("num_slots")?
            }
            _ => 0,
        };
        let at = self.addresses.get(&buffer);
        if at.is_none() && *space != Space::Immediate {
            return fail(format!("%{} has no address", value.name));
        }
        let level = match space {
            Space::Immediate => 0,
            Space::Register => 1,
            Space::Scratchpad => 3,
            Space::Dram => 4,
            Space::Own(name) => return fail(format!("Voyager has no {name}")),
        };
        Ok(TensorBox {
            node: self.name(buffer),
            dtype: dtype.0.clone(),
            shape: shape[usize::from(slots > 0)..].to_vec(),
            memory: Some(Place {
                level,
                partition: 0,
                address: at.map_or(0, |at| at.start as u64),
            }),
            bank_count: (slots > 0).then_some(slots as u32),
            bank_stride_bytes: at.filter(|_| slots > 0).map(|at| at.stride as u64),
        })
    }

    /// A tensor as an op is given it: the buffer it lies in and which part of it,
    /// or by name what an op before it in its dispatch makes.
    fn reference(&self, value: ValueId) -> Result<TensorBoxRef> {
        let module = self.module;
        let typ = &module[value].typ;
        let op = match module[value].source {
            Source::Result(op) => &module[op],
            Source::Argument(_) => {
                return match self.outside(value) {
                    outside if outside == value => self.whole(value),
                    outside => self.reference(outside),
                }
            }
        };
        let is_tile = typ.space().is_some();
        let mut part = match op.target {
            ops::ALLOC | ops::GET_ATTR => return self.whole(value),
            ops::SUBVIEW => {
                let starts: Vec<&Arg> = op.arg("offsets")?;
                let shape = module[op.arg::<ValueId>("source")?].typ.shape();
                self.window(op, shape, starts, op.arg("sizes")?, op.arg("strides")?)?
            }
            ops::SLICE | ops::SELECT_INT if is_tile => self.slice(op)?,
            ops::EXPAND if is_tile && !only_names(module, op)? => self.repeated(op)?,
            _ if only_names(module, op)? => self.reference(op.all_input_values()[0])?,
            _ if is_tile => {
                return fail(format!("{} of a buffer is not written yet", op.target));
            }
            _ if op.results.len() == 1 => TensorBoxRef {
                r#box: Some(TensorBox {
                    node: self.name(value),
                    ..Default::default()
                }),
                ..Default::default()
            },
            // One of several is read where it is written to.
            _ => {
                let gives = given_at_end(module, op.parent)?;
                let place = gives.iter().position(|arg| **arg == Arg::Value(value));
                let around = module[op.parent].parent.map(|op| &module[op]);
                match (place, around) {
                    (Some(place), Some(around)) => {
                        self.reference(around.arg::<Vec<ValueId>>("outs")?[place])?
                    }
                    _ => return fail(format!("%{} lies nowhere", module[value].name)),
                }
            }
        };
        part.output_shape = typ.shape().to_vec();
        if let (Some(whole), Type::Tensor { dtype, .. } | Type::Memref { dtype, .. }) =
            (&mut part.r#box, typ)
        {
            whole.dtype = dtype.0.clone();
        }
        Ok(part)
    }

    fn whole(&self, buffer: ValueId) -> Result<TensorBoxRef> {
        let whole = self.tensor_box(buffer)?;
        Ok(TensorBoxRef {
            output_shape: whole.shape.clone(),
            r#box: Some(whole),
            ..Default::default()
        })
    }

    /// The part of a buffer that a slice along one dim gives.
    fn slice(&self, op: &Op) -> Result<TensorBoxRef> {
        let shape = self.module[op.arg::<ValueId>("self")?].typ.shape();
        let dim = op.arg::<i64>("dim")?.rem_euclid(shape.len() as i64) as usize;
        let mut starts = vec![&Arg::Int(0); shape.len()];
        let (mut sizes, mut steps) = (shape.to_vec(), vec![1; shape.len()]);
        if op.target == ops::SELECT_INT {
            starts[dim] = op.arg("index")?;
            sizes[dim] = 1;
        } else {
            starts[dim] = op.arg::<Option<&Arg>>("start")?.unwrap_or(&Arg::Int(0));
            sizes[dim] = self.module[op.results[0]].typ.shape()[dim];
            steps[dim] = op.arg("step")?;
        }
        let from_end = matches!(starts[dim], Arg::Int(start) if *start < 0);
        if let (true, Arg::Int(start)) = (from_end, starts[dim]) {
            let start = Arg::Int(start + shape[dim]);
            starts[dim] = &start;
            return self.window(op, shape, starts, sizes, steps);
        }
        self.window(op, shape, starts, sizes, steps)
    }

    /// A buffer whose elements are read again and again along some dims: steps of
    /// 0 there.
    fn repeated(&self, op: &Op) -> Result<TensorBoxRef> {
        let sizes = self.module[op.results[0]].typ.shape();
        let from = self.module[op.arg::<ValueId>("self")?].typ.shape();
        // Dims it adds stand in front.
        let mut shape = vec![1; sizes.len() - from.len()];
        shape.extend(from);
        let repeats = shape.iter().zip(sizes).map(|(from, to)| from != to);
        let steps = repeats.map(|repeats| i64::from(!repeats)).collect();
        let starts = vec![&Arg::Int(0); sizes.len()];
        self.window(op, &shape, starts, sizes.to_vec(), steps)
    }

    /// The part of the operand of `op`, seen in `shape`, that begins at `starts`.
    fn window(
        &self,
        op: &Op,
        shape: &[i64],
        starts: Vec<&Arg>,
        sizes: Vec<i64>,
        steps: Vec<i64>,
    ) -> Result<TensorBoxRef> {
        let mut part = self.reference(op.all_input_values()[0])?;
        let starts = starts.into_iter().map(|arg| self.scalar(arg));
        let starts: Vec<_> = starts.collect::<Result<_>>()?;
        let is_whole = sizes == shape
            && starts.iter().all(|start| start.number() == Some(0))
            && steps.iter().all(|&step| step == 1);
        if is_whole {
            return Ok(part);
        }
        if !part.offsets.is_empty() {
            compose(&mut part, shape, &starts, &sizes, &steps)
                .or_else(|why| fail(format!("%{}: {why}", op.name)))?;
            return Ok(part);
        }
        if let Some(whole) = &mut part.r#box {
            // The dim of the slots is not one of its shape.
            whole.shape = shape[usize::from(whole.bank_count.is_some())..].to_vec();
        }
        part.offsets = starts;
        part.sizes = sizes;
        part.strides = steps;
        Ok(part)
    }
}

/// The loops of the array at its two levels, inner first.
fn tiling(name: &str, op: &Op) -> Result<Option<Tiling>> {
    const LOOPS: [&str; 7] = ["FX", "FY", "OX", "OY", "OC", "IC", "ON"];
    let Some(levels) = op.arg::<Option<Vec<Vec<(&str, i64)>>>>("mapping")? else {
        return Ok(None);
    };
    let mut tiling = Tiling {
        name: name.into(),
        ..Default::default()
    };
    for level in levels {
        let bounds = level.into_iter().map(|(name, bound)| {
            let Some(index) = LOOPS.iter().position(|&other| other == name) else {
                return fail(format!("{name} is no loop of the array"));
            };
            Ok(LoopBound {
                r#loop: index as i32,
                bound: bound as i32,
            })
        });
        let loop_bounds = bounds.collect::<Result<_>>()?;
        tiling.level_tilings.push(LevelTiling { loop_bounds });
    }
    Ok(Some(tiling))
}

/// Makes a part of `t`, which has `shape`, from a part of it.
fn compose(
    t: &mut TensorBoxRef,
    shape: &[i64],
    off: &[ScalarValue],
    size: &[i64],
    stride: &[i64],
) -> std::result::Result<(), String> {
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
            let is_stepped = t.strides[a..i].iter().any(|&s| s != 1);
            let span: i64 = extent[a..i].iter().product();
            let inside = shape[c + 1..j].iter().product::<i64>();
            if inside == 0 {
                return Err(err.into());
            }
            // The buffer can end inside the last row of all.
            let is_outermost = extent[banks..a.max(banks)].iter().all(|&size| size == 1);
            let is_uneven = is_stepped || span % inside != 0 && !is_outermost;
            let is_apart = is_stepped && i > a + 1
                || (a + 1..i).any(|k| t.offsets[k].number() != Some(0) || t.sizes[k] != extent[k]);
            // Such dims cannot be cut so. They stay as they are if nothing cuts them now.
            if is_apart || is_uneven && size[c + 1..j].iter().any(|&size| size != 1) {
                let is_cut =
                    |k: usize| off[k].number() != Some(0) || size[k] != shape[k] || stride[k] != 1;
                if (c..j).any(is_cut) {
                    return Err(err.into());
                }
                dims.extend((a..i).map(|k| {
                    let start = t.offsets[k].clone();
                    (extent[k], start, t.sizes[k], t.strides[k], None)
                }));
                continue;
            }
            let start =
                t.offsets[a].number().ok_or(err)? * extent[a + 1..i].iter().product::<i64>();
            if is_uneven {
                // A step along the dim takes one element of each row.
                let step = if is_stepped { t.strides[a] } else { 1 };
                let (mut own, mut row) = (start, inside);
                for k in c + 1..j {
                    row /= shape[k];
                    own += off[k].number().ok_or(err)? * row * step;
                }
                let step = inside * step;
                dims.push((span, ScalarValue::index(own), shape[c], step, Some(c)));
                continue;
            }
            dims.push((
                ceil(span, inside),
                ScalarValue::index(start / inside),
                shape[c],
                1,
                Some(c),
            ));
            // One that starts inside a row takes each row from there on: it goes past the
            // end of the dim, into the next row.
            let (mut row, mut rest) = (inside, start % inside);
            for (k, &extent) in shape.iter().enumerate().take(j).skip(c + 1) {
                row /= extent;
                let own = ScalarValue::index(rest / row);
                rest %= row;
                dims.push((extent, own, extent, 1, Some(k)))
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
