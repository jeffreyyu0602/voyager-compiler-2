//! The files of a program: `kernels.py`, `program.py` and the manifest.
//!
//! `program.py` keeps every tensor in a dict by its name. A part or view of one is written out
//! where it is used, so that it is always taken of the tensor as it is then.
use super::kernel;
use super::steps::{accesses, block_of, cut, written_by, Layers, Step};
use crate::backend::trainium::hardware::Hardware;
use crate::codegen::bufferize::Dtypes;
use crate::codegen::ir::module::{
    fail, Arg, Dtype, Module, OpId, Result, Source, Space, Type, ValueId,
};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::is_dense;
use crate::codegen::ir::PyIr;
use indexmap::IndexMap;
use pyo3::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const DOCSTRING: &str = "\"\"\"Written by the Voyager compiler: do not edit.\"\"\"\n\n";

/// The imports of a file of kernels.
const KERNELS: &str = "import nki\nimport nki.isa as nisa\nimport nki.language as nl\n";

/// `program.py` up to its first statement, behind the imports.
const HEAD: &str = r#"
aten = torch.ops.aten


def run(
    inputs,
    params,
    call_kernel,
    mark=lambda kind, *values: values,
):
    """Runs the model.

    Args:
        inputs: The model's inputs, by name.
        params: Its parameters, by name.  What the model writes, its state such
            as a KV cache or an input, is put back into these two as new
            tensors: a trace follows no write in place.
        call_kernel: ``(name, *tensors) -> results`` of a kernel.
        mark: ``(kind, *tensors) -> tensors``, called between the layers of
            the model: ``"end"`` with what a layer passes on, ``"start"`` with
            what the next takes from it.  A trace marks the layers for the
            compiler by it.

    Returns:
        The model's outputs.
    """
    t = dict(inputs, **params)
    device = next(iter(t.values())).device
"#;

/// What is written of a program.
#[pyclass(frozen, get_all, name = "NkiProgram")]
pub struct Program {
    /// The program with what the NKI kernels make as buffers of their own, and the dtypes
    /// PyTorch holds its values in.
    pub module: Py<PyIr>,
    pub dtypes: Dtypes,
    pub kernels: String,
    /// The kernels of the NKI kernels that hold several, each alone.
    pub alone: String,
    pub program: String,
    pub manifest: String,
    /// `(operation, tensor, name)`: behind the operation the tensor has the values that the
    /// manifest calls so.
    pub states: Vec<(String, String, String)>,
    /// The path in the model of each parameter, by its name.
    pub paths: HashMap<String, String>,
}

/// What `runtime/` reads of a program. A tensor that is written more than once has another
/// name for each state, `kv@1`; its first one is `kv`.
#[derive(Default, Serialize)]
struct Manifest {
    inputs: Vec<String>,
    params: Vec<String>,
    /// The parameters that the program writes.
    state: Vec<String>,
    /// The inputs that it writes, each with the name of what it holds at the end.
    written_inputs: BTreeMap<String, String>,
    /// What it writes over, of its inputs and parameters, and has not read before.
    overwritten: Vec<String>,
    outputs: Vec<String>,
    dtypes: BTreeMap<String, String>,
    shapes: BTreeMap<String, Vec<i64>>,
    steps: Vec<Call>,
}

/// A call of an NKI kernel.
#[derive(Serialize)]
struct Call {
    kernel: String,
    /// The kernels of the program in it.
    ops: Vec<String>,
    inputs: Vec<String>,
    outputs: Vec<String>,
    /// Of an output that it writes in part: the blocks it does, each where it starts and how
    /// long it is along each dim.
    written: BTreeMap<String, Vec<[Vec<i64>; 2]>>,
    /// Those that are positions of a `topk`.
    positions: Vec<String>,
    /// Its kernels alone, if it has several.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    inner: Vec<Call>,
}

/// Writes a program. `layers`: the layer of the model that an operation belongs to.
pub fn write(
    py: Python<'_>,
    module: &Module,
    dtypes: &Dtypes,
    layers: &Layers,
    hardware: &Hardware,
) -> Result<Program> {
    let (mut module, mut dtypes) = (module.clone(), dtypes.clone());
    let steps = cut(&mut module, &mut dtypes, layers)?;
    let mut writer = Writer {
        module: &module,
        hardware,
        lines: vec![],
        depth: 1,
        names: names_of(&module),
        kernels: IndexMap::new(),
        alone: IndexMap::new(),
        there: HashSet::new(),
        read: HashSet::new(),
        writes: HashMap::new(),
        written: HashMap::new(),
        manifest: Manifest::default(),
        states: vec![],
        paths: HashMap::new(),
        libraries: BTreeSet::from(["torch".into()]),
    };
    writer.function(&steps)?;
    let Writer {
        lines,
        libraries,
        kernels,
        alone,
        manifest,
        states,
        paths,
        ..
    } = writer;
    let file = |kernels: IndexMap<String, String>| {
        let kernels: Vec<_> = kernels
            .into_values()
            .map(|text| format!("\n\n{text}"))
            .collect();
        format!("{DOCSTRING}{KERNELS}{}", kernels.concat())
    };
    let manifest = serde_json::to_string_pretty(&manifest);
    let Ok(manifest) = manifest else {
        return fail("a manifest that is no JSON");
    };
    let Ok(module) = Py::new(py, PyIr(module)) else {
        return fail("a module that Python cannot hold");
    };
    let imports: String = libraries
        .iter()
        .map(|own| format!("import {own}\n"))
        .collect();
    let program = format!("{DOCSTRING}{imports}{HEAD}{}\n", lines.join("\n"));
    Ok(Program {
        module,
        dtypes,
        kernels: file(kernels),
        alone: file(alone),
        program,
        manifest,
        states,
        paths,
    })
}

/// The buffers in DRAM by their names in the program: a parameter by the first name it has
/// in the module, the same in all programs of the model (`share_weights`).
fn names_of(module: &Module) -> HashMap<ValueId, String> {
    let mut names = HashMap::new();
    let mut taken = HashSet::new();
    let function = module[module[module.body].operations[0]].regions[0];
    let given = module[function].arguments.iter().copied();
    for value in given {
        taken.insert(module[value].name.clone());
        names.insert(value, module[value].name.clone());
    }
    let all: Vec<_> = module.walk(function);
    let is = |target| move |op: &&OpId| module[**op].target == target;
    let mut parameters = HashMap::new();
    for &op in all.iter().filter(is(ops::GET_ATTR)) {
        if let Some(Arg::Str(path)) = module[op].args.first() {
            let value = module[op].results[0];
            let name = parameters.entry(path).or_insert(&module[value].name);
            taken.insert(name.to_string());
            names.insert(value, name.to_string());
        }
    }
    for &op in all.iter().filter(is(ops::ALLOC)) {
        let value = module[op].results[0];
        let mut name = module[value].name.clone();
        while !taken.insert(name.clone()) {
            name.push('_');
        }
        names.insert(value, name);
    }
    names
}

struct Writer<'a> {
    module: &'a Module,
    hardware: &'a Hardware,
    lines: Vec<String>,
    depth: usize,
    names: HashMap<ValueId, String>,
    kernels: IndexMap<String, String>,
    alone: IndexMap<String, String>,
    /// The buffers that the program has made so far, with its copies of those that it was
    /// given.
    there: HashSet<ValueId>,
    /// Those that it was given and has read.
    read: HashSet<ValueId>,
    /// How often each buffer is written in the program, and has been so far.
    writes: HashMap<ValueId, usize>,
    written: HashMap<ValueId, usize>,
    manifest: Manifest,
    states: Vec<(String, String, String)>,
    paths: HashMap<String, String>,
    /// The Python packages whose ops the program calls.
    libraries: BTreeSet<String>,
}

impl Writer<'_> {
    fn function(&mut self, steps: &[Step]) -> Result<()> {
        let module = self.module;
        let function = &module[module[module[module.body].operations[0]].regions[0]];
        for &value in &function.arguments {
            self.manifest.inputs.push(self.names[&value].clone());
        }
        self.count(steps);
        self.steps(steps)?;
        let end = &module[function.operations[function.operations.len() - 1]];
        let mut results = vec![];
        for (_, value) in end.named_values() {
            results.push(self.tensor(value)?);
            let buffer = module.buffer(value);
            let name = match buffer == value {
                true => self.state(value),
                false => module[value].name.clone(),
            };
            self.describe(&name, value);
            self.manifest.outputs.push(name);
        }
        for name in self.manifest.state.clone() {
            self.line(format!("params['{name}'] = t['{name}']"));
        }
        for &value in &function.arguments {
            if self.written.contains_key(&value) {
                let (name, last) = (self.names[&value].clone(), self.state(value));
                self.line(format!("inputs['{name}'] = t['{name}']"));
                self.manifest.written_inputs.insert(name, last);
            }
        }
        self.line(format!("return ({},)", results.join(", ")));
        Ok(())
    }

    fn line(&mut self, text: String) {
        self.lines
            .push(format!("{}{text}", "    ".repeat(self.depth)));
    }

    /// Counts how often each buffer is written.
    fn count(&mut self, steps: &[Step]) {
        for step in steps {
            match step {
                Step::Kernels(kernels) => {
                    for &kernel in kernels {
                        self.count_writes(kernel, true);
                    }
                }
                Step::Statement(op) => self.count_writes(*op, false),
                Step::Branch(_, sides) => {
                    sides.iter().for_each(|side| self.count(side));
                }
                Step::Border => {}
            }
        }
    }

    fn count_writes(&mut self, op: OpId, is_kernel: bool) {
        for buffer in self.buffers_written(op, is_kernel) {
            *self.writes.entry(buffer).or_default() += 1;
        }
    }

    fn buffers_written(&self, op: OpId, is_kernel: bool) -> Vec<ValueId> {
        let written = match is_kernel {
            true => {
                let written = accesses(self.module, op).into_iter();
                let written = written.filter(|access| access.is_write);
                written.map(|access| access.value).collect()
            }
            false => written_by(self.module, op),
        };
        let mut buffers = vec![];
        for value in written {
            let buffer = self.module.buffer(value);
            if !buffers.contains(&buffer) {
                buffers.push(buffer);
            }
        }
        buffers
    }

    /// Notes what an operation has written.
    fn note_writes(&mut self, op: OpId, is_kernel: bool) {
        for buffer in self.buffers_written(op, is_kernel) {
            *self.written.entry(buffer).or_default() += 1;
            let state = self.state(buffer);
            let operation = self.module[op].name.clone();
            let tensor = self.module[buffer].name.clone();
            self.states.push((operation, tensor, state));
        }
    }

    /// The name of what a buffer holds now. One that the program makes has its own name once
    /// it is complete, any other one before it is written.
    fn state(&mut self, buffer: ValueId) -> String {
        let name = self.names[&buffer].clone();
        let of = |counts: &HashMap<_, _>| counts.get(&buffer).copied().unwrap_or(0);
        let (now, all) = (of(&self.written), of(&self.writes));
        let first = if self.is_given(buffer) { 0 } else { all };
        let state = match now == first {
            true => name,
            false => format!("{name}@{now}"),
        };
        self.describe(&state, buffer);
        state
    }

    fn describe(&mut self, name: &str, value: ValueId) {
        if let Type::Memref { shape, dtype, .. } = &self.module[value].typ {
            let own = &mut self.manifest;
            own.shapes.insert(name.into(), shape.clone());
            own.dtypes.insert(name.into(), dtype.0.clone());
        }
    }

    /// Whether a buffer is an input or a parameter.
    fn is_given(&self, buffer: ValueId) -> bool {
        match self.module[buffer].source {
            Source::Argument(_) => true,
            Source::Result(op) => self.module[op].target == ops::GET_ATTR,
        }
    }

    fn steps(&mut self, steps: &[Step]) -> Result<()> {
        for (nth, step) in steps.iter().enumerate() {
            match step {
                Step::Kernels(kernels) => self.call(kernels)?,
                Step::Statement(op) => self.statement(*op)?,
                Step::Branch(op, _) => {
                    let name = &self.module[*op].name;
                    return fail(format!("{name}: a branch of the model"));
                }
                Step::Border => self.mark(&steps[..nth], &steps[nth + 1..]),
            }
        }
        Ok(())
    }
}

/// Kernels.
impl Writer<'_> {
    fn call(&mut self, kernels: &[OpId]) -> Result<()> {
        let module = self.module;
        let own = kernel::write(module, kernels, self.hardware)?;
        let mut given = vec![];
        let mut inputs = vec![];
        for &input in &own.inputs {
            self.read.insert(input);
            given.push(self.at_border(input)?);
            inputs.push(self.state(input));
        }
        let mut inner = vec![];
        for &kernel in kernels {
            if kernels.len() > 1 {
                let alone = kernel::write(module, &[kernel], self.hardware)?;
                let inputs = alone.inputs.iter().map(|&input| self.state(input));
                let inputs = inputs.collect();
                self.note_writes(kernel, true);
                inner.push(self.called(&alone, &[kernel], inputs)?);
                self.alone.insert(alone.name, alone.text);
            } else {
                self.note_writes(kernel, true);
            }
        }
        let results: Vec<_> = own.outputs.iter().map(|&value| self.key(value)).collect();
        let given: String = given.iter().map(|own| format!(", {own}")).collect();
        self.line(format!(
            "{}, = call_kernel('{}'{given})",
            results.join(", "),
            own.name
        ));
        for (&value, key) in own.outputs.iter().zip(results) {
            self.there.insert(value);
            // A kernel gives an int64 as int32, and a bool as a byte.
            let held = match self.dtype(value)? {
                "int64" => "torch.int64",
                "bool" => "torch.bool",
                _ => continue,
            };
            self.line(format!("{key} = {key}.to({held})"));
        }
        let mut call = self.called(&own, kernels, inputs)?;
        call.inner = inner;
        self.manifest.steps.push(call);
        self.kernels.insert(own.name, own.text);
        Ok(())
    }

    /// The call of `kernels` as one, for the manifest, once what they write is noted.
    fn called(
        &mut self,
        own: &kernel::Function,
        kernels: &[OpId],
        inputs: Vec<String>,
    ) -> Result<Call> {
        let module = self.module;
        let (mut written, mut outputs, mut positions) = (BTreeMap::new(), vec![], vec![]);
        for &output in &own.outputs {
            let state = self.state(output);
            let mut blocks = vec![];
            for &kernel in kernels {
                let stored = accesses(module, kernel).into_iter();
                let stored = stored.filter(|access| access.is_write);
                for value in stored.map(|access| access.value) {
                    if module.buffer(value) != output {
                        continue;
                    }
                    let Some(block) = block_of(module, value) else {
                        return fail("a store into a part that nobody knows");
                    };
                    let block = [block.starts, block.sizes];
                    if !blocks.contains(&block) {
                        blocks.push(block);
                    }
                }
            }
            if own.positions.contains(&output) {
                positions.push(state.clone());
            }
            if !blocks.iter().any(|block| block[1] == module.shape(output)) {
                written.insert(state.clone(), blocks);
            }
            outputs.push(state);
        }
        let ops = kernels.iter().map(|&op| module[op].name.clone());
        Ok(Call {
            kernel: own.name.clone(),
            ops: ops.collect(),
            inputs,
            outputs,
            written,
            positions,
            inner: vec![],
        })
    }

    /// A tensor as a kernel takes it.
    fn at_border(&mut self, value: ValueId) -> Result<String> {
        let tensor = self.tensor(value)?;
        let taken = match self.dtype(value)? {
            "int64" => "int32",
            "bool" => "uint8",
            "fp8_e4m3_ieee" | "fp8_e4m3" => "float8_e4m3fn",
            _ => return Ok(tensor),
        };
        Ok(format!("{tensor}.to(torch.{taken})"))
    }

    fn dtype(&self, value: ValueId) -> Result<&str> {
        match self.module[value].typ.dtype() {
            Some(dtype) => Ok(&dtype.0),
            None => fail("a number is no tensor"),
        }
    }
}

/// Statements.
impl Writer<'_> {
    fn statement(&mut self, op: OpId) -> Result<()> {
        let module = self.module;
        let own = &module[op];
        let written = written_by(module, op);
        let Some(&out) = written.first() else {
            let name = &own.name;
            return fail(format!("{name}: {} in the program", own.target));
        };
        let buffer = module.buffer(out);
        // What it does not write of a buffer stays.
        let parts = written.iter().filter(|&&out| out != module.buffer(out));
        for value in read_by(module, op).iter().chain(parts) {
            self.read.insert(module.buffer(*value));
        }
        let Some(functional) = own.target.schema().writes_of.as_deref() else {
            // It writes into its first operand itself.
            self.make(buffer)?;
            let call = self.called_op(own.target, own.args.iter(), own.kwargs.iter())?;
            self.line(call);
            self.note_writes(op, false);
            return Ok(());
        };
        let functional = Target::find(functional)?;
        let kwargs = own.kwargs.iter();
        let kwargs = kwargs.filter(|(_, arg)| !written.iter().any(|&v| **arg == Arg::Value(v)));
        let is_in_place = own.args.first() == Some(&Arg::Value(out));
        if is_in_place {
            self.make(buffer)?;
            let op = format!("{}_", functional.symbol());
            let call = self.call_text(functional, &op, own.args.iter(), kwargs)?;
            self.line(call);
        } else if written.len() > 1 {
            let op = own.target.symbol();
            let values = self.call_text(functional, op, own.args.iter(), kwargs)?;
            self.line(format!("results = {values}"));
            for (nth, &out) in written.iter().enumerate() {
                self.put(out, &format!("results[{nth}]"))?;
            }
        } else {
            let value = match own.target.schema().writes_of.as_deref() {
                Some("aten.clone") if out != buffer => self.arg(&own.args[0])?,
                // Of a view it is the form that copies.
                _ => {
                    let op = own.target.symbol();
                    // The form that writes into a buffer takes the dtype of that.
                    let has_dtype = |op: Target| op.schema().position("dtype").is_some();
                    let dtype = Arg::Dtype(Dtype(self.dtype(out)?.into()));
                    let name = "dtype".to_string();
                    let of_out = has_dtype(functional) && !has_dtype(own.target);
                    let kwargs = kwargs.chain(of_out.then_some((&name, &dtype)));
                    let value = self.call_text(functional, op, own.args.iter(), kwargs)?;
                    // PyTorch gives a copy the strides of what it was made of.
                    match own
                        .all_input_values()
                        .iter()
                        .all(|&v| is_dense(&module[v].typ))
                    {
                        true => value,
                        false => format!("{value}.contiguous()"),
                    }
                }
            };
            self.put(out, &value)?;
        }
        self.note_writes(op, false);
        Ok(())
    }

    /// Writes `value` into `out`, a buffer or a part of one.
    fn put(&mut self, out: ValueId, value: &str) -> Result<()> {
        let buffer = self.module.buffer(out);
        if out == buffer && !self.is_given(buffer) && self.there.insert(buffer) {
            let key = self.key(buffer);
            self.line(format!("{key} = {value}"));
            return Ok(());
        }
        self.make(buffer)?;
        let into = self.tensor(out)?;
        self.line(format!("{into}.copy_({value})"));
        Ok(())
    }

    /// Has the program have a buffer that it is about to write into: a new one, or a copy of
    /// what it was given.
    fn make(&mut self, buffer: ValueId) -> Result<()> {
        if !self.there.insert(buffer) {
            return Ok(());
        }
        if self.is_given(buffer) {
            let key = self.tensor(buffer)?;
            if !self.read.contains(&buffer) {
                let name = self.names[&buffer].clone();
                self.manifest.overwritten.push(name);
            }
            self.line(format!("{key} = {key}.clone()"));
            return Ok(());
        }
        let (key, shape) = (self.key(buffer), self.module.shape(buffer));
        let dtype = torch_dtype(self.dtype(buffer)?)?;
        self.line(format!(
            "{key} = torch.empty({shape:?}, dtype={dtype}, device=device)"
        ));
        Ok(())
    }

    fn key(&self, buffer: ValueId) -> String {
        format!("t['{}']", self.names[&buffer])
    }

    /// A buffer, or a part or view of one.
    fn tensor(&mut self, value: ValueId) -> Result<String> {
        let module = self.module;
        if module.buffer(value) == value {
            self.note_parameter(value);
            return Ok(self.key(value));
        }
        let Source::Result(op) = module[value].source else {
            return fail("a view that nothing makes");
        };
        let op = &module[op];
        if op.target != ops::SUBVIEW {
            return self.called_op(op.target, op.args.iter(), op.kwargs.iter());
        }
        let source = self.tensor(op.all_input_values()[0])?;
        let named = ["offsets", "sizes", "strides"].map(|name| op.arg::<Vec<i64>>(name));
        let [offsets, sizes, steps] = named;
        let (offsets, sizes, steps) = (offsets?, sizes?, steps?);
        let dropped: Vec<i64> = op.arg("squeeze_dim")?;
        let dims = offsets.iter().zip(&sizes).zip(&steps).enumerate();
        let dims = dims.map(|(dim, ((start, size), step))| match step {
            _ if dropped.contains(&(dim as i64)) => start.to_string(),
            1 => format!("{start}:{}", start + size),
            _ => format!("{start}:{}:{step}", start + (size - 1) * step + 1),
        });
        Ok(format!("{source}[{}]", dims.collect::<Vec<_>>().join(", ")))
    }

    fn note_parameter(&mut self, value: ValueId) {
        let Source::Result(op) = self.module[value].source else {
            return;
        };
        if self.module[op].target != ops::GET_ATTR {
            return;
        }
        let name = self.names[&value].clone();
        if let Some(Arg::Str(path)) = self.module[op].args.first() {
            self.paths.insert(name.clone(), path.clone());
        }
        if !self.manifest.params.contains(&name) {
            self.describe(&name, value);
            if self.writes.contains_key(&value) {
                self.manifest.state.push(name.clone());
            }
            self.manifest.params.push(name);
        }
    }

    fn called_op<'a>(
        &mut self,
        target: Target,
        args: impl Iterator<Item = &'a Arg>,
        kwargs: impl Iterator<Item = (&'a String, &'a Arg)>,
    ) -> Result<String> {
        self.call_text(target, target.symbol(), args, kwargs)
    }

    /// The call of the op `op` of PyTorch, or of a package that adds ops to it, in the overload
    /// of `target`. The host does not have those of the compiler.
    fn call_text<'a>(
        &mut self,
        target: Target,
        op: &str,
        args: impl Iterator<Item = &'a Arg>,
        kwargs: impl Iterator<Item = (&'a String, &'a Arg)>,
    ) -> Result<String> {
        let name = target.to_string();
        let parts: Vec<_> = name.split('.').collect();
        let (library, overload) = match parts[..] {
            [library, _] => (library, "default"),
            [library, _, overload] => (library, overload),
            _ => return fail(format!("the host has no {name}")),
        };
        let library = match library {
            "aten" => "aten".into(),
            "torchvision" => {
                self.libraries.insert(library.into());
                format!("torch.ops.{library}")
            }
            _ => return fail(format!("the host has no {name}")),
        };
        let mut given = args.map(|arg| self.arg(arg)).collect::<Result<Vec<_>>>()?;
        for (name, arg) in kwargs {
            given.push(format!("{name}={}", self.arg(arg)?));
        }
        Ok(format!("{library}.{op}.{overload}({})", given.join(", ")))
    }

    fn arg(&mut self, arg: &Arg) -> Result<String> {
        Ok(match arg {
            Arg::Value(value) if self.module[*value].typ.dtype().is_none() => {
                return fail("a number that the host reads");
            }
            Arg::Value(value) => self.tensor(*value)?,
            Arg::None => "None".into(),
            Arg::Bool(true) => "True".into(),
            Arg::Bool(false) => "False".into(),
            Arg::Int(n) => n.to_string(),
            Arg::Float(x) if x.is_finite() => format!("{x:?}"),
            Arg::Float(x) => format!("float('{x}')"),
            // A layout, a memory format or a device.
            Arg::Str(text) => match text.starts_with("torch.") {
                true => text.clone(),
                false => format!("'{text}'"),
            },
            Arg::Dtype(Dtype(name)) => torch_dtype(name)?,
            Arg::List(items) => {
                let items = items.iter().map(|item| self.arg(item));
                format!("[{}]", items.collect::<Result<Vec<_>>>()?.join(", "))
            }
        })
    }
}

fn torch_dtype(name: &str) -> Result<String> {
    Ok(match name {
        "fp8_e4m3_ieee" | "fp8_e4m3" => "torch.float8_e4m3fn".into(),
        "bfloat16" | "float16" | "float32" | "float64" | "int64" | "int32" | "int16" | "int8"
        | "uint8" | "bool" => format!("torch.{name}"),
        other => return fail(format!("PyTorch has no {other}")),
    })
}

/// The buffers and parts of them that an operation reads.
fn read_by(module: &Module, op: OpId) -> Vec<ValueId> {
    let schema = module[op].target.schema();
    let named = module[op].named_values().into_iter();
    let read = named.filter(|(name, _)| {
        let argument = schema.arguments.iter().find(|own| own.name == *name);
        argument.is_some_and(|own| !ops::is_written(&own.alias))
    });
    read.map(|(_, value)| value).collect()
}

/// Layers.
impl Writer<'_> {
    /// Marks the end of a layer with what later steps read of it, and the start of the next with
    /// what that takes of it.
    fn mark(&mut self, before: &[Step], behind: &[Step]) {
        let is_border = |step: &Step| matches!(step, Step::Border);
        let first = before.iter().rposition(is_border).map_or(0, |nth| nth + 1);
        let last = behind.iter().position(is_border).unwrap_or(behind.len());
        let mut made = vec![];
        for step in &before[first..] {
            for buffer in self.buffers_of(step, true) {
                // What the model keeps is written where it lies.
                if !self.is_given(buffer) && !made.contains(&buffer) {
                    made.push(buffer);
                }
            }
        }
        let returned = &self.module[self.module.body].operations[0];
        let returned = &self.module[self.module[*returned].regions[0]].operations;
        let returned = self.module[returned[returned.len() - 1]].all_input_values();
        let returned: Vec<_> = returned.iter().map(|&v| self.module.buffer(v)).collect();
        let read_by = |steps: &[Step]| -> HashSet<ValueId> {
            let read = steps.iter().flat_map(|step| self.buffers_of(step, false));
            read.collect()
        };
        let (mut later, next) = (read_by(behind), read_by(&behind[..last]));
        later.extend(&returned);
        let is_last = last == behind.len();
        let takes =
            |buffer: &ValueId| next.contains(buffer) || is_last && returned.contains(buffer);
        let ends: Vec<_> = made.iter().copied().filter(|b| later.contains(b)).collect();
        let starts: Vec<_> = ends.iter().copied().filter(takes).collect();
        for (kind, values) in [("end", ends), ("start", starts)] {
            if !values.is_empty() {
                let keys: Vec<_> = values.iter().map(|&value| self.key(value)).collect();
                let keys = keys.join(", ");
                self.line(format!("{keys}, = mark('{kind}', {keys})"));
            }
        }
    }

    /// The buffers that a step writes, or all that it reads or writes.
    fn buffers_of(&self, step: &Step, only_written: bool) -> Vec<ValueId> {
        let module = self.module;
        let mut found = vec![];
        match step {
            Step::Kernels(kernels) => {
                let all = kernels.iter().flat_map(|&kernel| accesses(module, kernel));
                let all = all.filter(|access| access.is_write || !only_written);
                found.extend(all.map(|access| module.buffer(access.value)));
            }
            Step::Statement(op) => {
                let all = match only_written {
                    true => written_by(module, *op),
                    false => module[*op].all_input_values(),
                };
                let all = all.into_iter();
                let all = all.filter(|&v| module[v].typ.space() == Some(Space::Dram));
                found.extend(all.map(|value| module.buffer(value)));
            }
            Step::Branch(_, sides) => {
                let sides = sides.iter().flatten();
                found.extend(sides.flat_map(|step| self.buffers_of(step, only_written)));
            }
            Step::Border => {}
        }
        found
    }
}
