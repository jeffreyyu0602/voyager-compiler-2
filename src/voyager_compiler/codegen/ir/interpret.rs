//! Runs a module on tensors of PyTorch, at any stage: tensors after fusion,
//! memrefs after bufferization, counters after sync.
//!
//! This walks the regions, computes every index and condition, and copies
//! blocks between buffers. PyTorch computes its own ops (`interpreter.py`), also
//! those in a dispatch, whose region runs on the tensors of its buffers.
use super::array::Array;
use super::module::{
    fail, Arg, Contents, Dtype, Module, OpId, Operation, Region, RegionId, Result, Source, Space,
    Type, Value, ValueId,
};
use super::numbers::{self, Number};
use super::ops::{self, ArgType};
use super::print;
use super::views::Move;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList};
use std::collections::{HashMap, HashSet};

/// What PyTorch does for this.
const INTERPRETER: &str = "voyager_compiler.codegen.ir.interpreter";

type Object<'py> = Bound<'py, PyAny>;

/// The dtype in which PyTorch holds a value, by the value's name, where it is
/// not the one the chip stores: codes of `int4` are held as `bfloat16`. Asked
/// for an `alloc` and for what PyTorch computes; a part or a view of an array
/// has the dtype of the array.
pub type Dtypes = HashMap<String, String>;

/// What a value is while the module runs.
#[derive(Clone)]
enum Held<'py> {
    Array(Array<'py>),
    Number(Number),
}

pub struct Interpreter<'a, 'py> {
    module: &'a Module,
    dtypes: &'a Dtypes,
    /// Whether float64 holds what bfloat16 and float32 do otherwise.
    is_wide: bool,
    /// Gives the tensor of a parameter, by its path.
    parameter: Object<'py>,
    /// `interpreter.compute`, which runs one op of PyTorch.
    compute: Object<'py>,
    /// Told each operation that has run, with its arguments and results.
    seen: Option<Object<'py>>,
    torch: Bound<'py, PyModule>,
    values: HashMap<ValueId, Held<'py>>,
    /// What nothing behind an operation reads, in the region that has it.
    done: HashMap<OpId, Vec<ValueId>>,
}

impl<'a, 'py> Interpreter<'a, 'py> {
    /// `run_in` is the region that it will run: the module's, or that of the
    /// one kernel.
    pub fn new(
        module: &'a Module,
        run_in: RegionId,
        dtypes: &'a Dtypes,
        is_wide: bool,
        parameter: Object<'py>,
        seen: Option<Object<'py>>,
    ) -> PyResult<Self> {
        let py = parameter.py();
        let mut done = HashMap::new();
        let mut regions = vec![run_in];
        while let Some(region) = regions.pop() {
            last_uses(module, region, &mut done);
            let inside = module[region].operations.iter();
            regions.extend(inside.flat_map(|&op| &module[op].regions));
        }
        Ok(Self {
            module,
            dtypes,
            is_wide,
            parameter,
            compute: py.import(INTERPRETER)?.getattr("compute")?,
            seen,
            torch: py.import("torch")?,
            values: HashMap::new(),
            done,
        })
    }

    /// Runs the module's function. Returns what it returns.
    pub fn run(&mut self, inputs: Vec<Object<'py>>) -> PyResult<Vec<Object<'py>>> {
        let function = &self.module[self.module[self.module.body].operations[0]];
        let inputs = inputs.into_iter().map(held);
        let results = self.region(function.regions[0], inputs.collect::<PyResult<_>>()?)?;
        results.iter().map(|held| self.object(held)).collect()
    }

    /// Runs the kernel `name` alone. `given` has, by name, the values that it is
    /// run on, whole buffers or parts of them; `wanted` names what is asked for.
    /// Another buffer around it is new memory.
    ///
    /// Returns what is asked for, as the kernel leaves it.
    pub fn run_kernel(
        &mut self,
        name: &str,
        given: &Bound<'py, PyDict>,
        wanted: Vec<String>,
    ) -> PyResult<Vec<Object<'py>>> {
        let module = self.module;
        let kernel = find_kernel(module, name)?;
        let named = values_of_function(module);
        let find = |name: &str| match named.get(name) {
            Some(&value) => Ok(value),
            None => fail(format!("the function has no value {name}")),
        };
        let mut parts = vec![];
        for (name, object) in given.iter() {
            let value = find(name.extract()?)?;
            let is_part = is_memref(module, value) && module.buffer(value) != value;
            match held(object)? {
                Held::Array(part) if is_part => parts.push((value, part)),
                whole => self.keep(value, whole)?,
            }
        }
        for (value, part) in parts {
            let buffer = module.buffer(value);
            if !self.values.contains_key(&buffer) && !is_parameter(module, buffer) {
                let memory = self.new_memory(buffer, part.dtype().clone())?;
                self.keep(buffer, Held::Array(memory))?;
            }
            self.reach(value)?;
            // One that nobody writes has the part already.
            if !is_parameter(module, buffer) || is_written(module, buffer) {
                part.copy_to(self.array(value)?)?;
            }
        }
        for value in reads_from_outside(module, kernel.regions[0]) {
            self.reach(value)?;
        }
        let results = self.region(kernel.regions[0], vec![])?;
        for (&result, held) in kernel.results.iter().zip(results) {
            self.keep(result, held)?;
        }
        let wanted = wanted.iter().map(|name| {
            let value = find(name)?;
            self.reach(value)?;
            self.object(&self.values[&value])
        });
        wanted.collect()
    }

    /// Has a value of the function be there for a kernel that runs alone: what is
    /// given, a part or view of it, a parameter, or a buffer. Of tensors also what
    /// moves their elements.
    fn reach(&mut self, value: ValueId) -> PyResult<()> {
        if self.values.contains_key(&value) {
            return Ok(());
        }
        let module = self.module;
        let is_view = module.buffer(value) != value;
        let held = match module[value].source {
            Source::Result(op) if is_parameter(module, value) => {
                match self.read_parameter(&module[op])? {
                    // The kernel runs on a copy of a state of the model.
                    Held::Array(state) if is_written(module, value) => {
                        let copy = state.tensor()?.call_method0("clone")?;
                        Held::Array(Array::new(copy)?)
                    }
                    held => held,
                }
            }
            Source::Result(op)
                if is_view
                    || numbers::is_arithmetic(&module[op])
                    || module.move_of(&module[op])?.is_some()
                    // A kernel that picks its rows itself is given those they are of.
                    || [ops::GATHER_BLOCKS, ops::INDEX_SELECT].contains(&module[op].target) =>
            {
                for operand in module[op].all_input_values() {
                    self.reach(operand)?;
                }
                return self.operation(&module[op]);
            }
            _ if is_memref(module, value) => {
                let memory = Held::Array(self.memory(value)?);
                self.keep(value, memory)?;
                return match reads_number(module, value) {
                    Some(region) => self.read_ahead(region),
                    None => Ok(()),
                };
            }
            // Where the model has a part of a buffer, which it reads from a tensor.
            // In new memory any place will do that all parts agree on.
            _ if module[value].typ == Type::Index => Held::Number(Number::Index(0)),
            _ => {
                let name = &module[value].name;
                return Ok(fail(format!(
                    "the kernel reads %{name}, which is not given"
                ))?);
            }
        };
        self.keep(value, held)
    }

    /// Runs the kernel in which the CPU reads a number.
    fn read_ahead(&mut self, region: RegionId) -> PyResult<()> {
        last_uses(self.module, region, &mut self.done);
        for value in reads_from_outside(self.module, region) {
            self.reach(value)?;
        }
        self.region(region, vec![])?;
        Ok(())
    }

    /// Runs a region on what it is given. Returns what its last operation, the
    /// `yield` or `return`, gives.
    fn region(&mut self, region: RegionId, given: Vec<Held<'py>>) -> PyResult<Vec<Held<'py>>> {
        let module = self.module;
        let arguments = &module[region].arguments;
        if given.len() != arguments.len() {
            let (takes, given) = (arguments.len(), given.len());
            fail(format!(
                "a region takes {takes} values, but is given {given}"
            ))?;
        }
        for (&argument, held) in arguments.iter().zip(given) {
            self.keep(argument, held)?;
        }
        for &op in &module[region].operations {
            let operation = &module[op];
            if matches!(operation.target, ops::RETURN | ops::YIELD | ops::SCF_YIELD) {
                let results = self.list(operation.arg("values")?)?;
                self.show(operation, &[])?;
                return Ok(results);
            }
            let ran = self.operation(operation);
            if let Err(error) = ran {
                // It names each operation around the one that failed.
                let line = print::line(module, operation);
                fail(format!("{line}\n{}", error.value(self.torch.py())))?;
            }
            for value in &self.done[&op] {
                self.values.remove(value);
            }
        }
        Ok(vec![])
    }

    /// Computes a `mul` and the sum that alone reads it as one GEMM, where the `mul` stands: so
    /// no product is rounded, nor is there memory for all of them. False for any other op.
    fn sum_gemm(&mut self, op: &Operation) -> PyResult<bool> {
        let module = self.module;
        let is_summed = |multiply: OpId| Ok::<_, PyErr>(module.summed_by(multiply)?);
        if op.target == ops::SUM {
            let multiply = module.maker(op.arg("self")?);
            return Ok(multiply.map(is_summed).transpose()?.flatten().is_some());
        }
        let multiply = module.maker(op.results[0]).expect("the op makes it");
        let Some(sum) = is_summed(multiply)? else {
            return Ok(false);
        };
        let sum = &module[sum];
        let factor = |name| -> PyResult<_> { self.array(op.arg(name)?)?.tensor() };
        let (x, y) = (factor("self")?, factor("other")?);
        let (keeps, dtype): (bool, _) = (sum.arg("keepdim")?, self.dtype_of(sum.results[0])?);
        let py = self.torch.py().import(INTERPRETER)?;
        let result = py.getattr("summed_gemm")?.call1((x, y, keeps, dtype))?;
        self.keep(sum.results[0], held(result)?)?;
        Ok(true)
    }

    fn operation(&mut self, op: &Operation) -> PyResult<()> {
        // Who asks to see each op is shown both.
        let can_join = self.seen.is_none() && [ops::MUL, ops::SUM].contains(&op.target);
        if can_join && self.sum_gemm(op)? {
            return Ok(());
        }
        let results = match op.target {
            ops::FOR => self.run_loop(op)?,
            ops::IF => {
                let holds = self.holds(op.arg("condition")?)?;
                match op.regions.get(usize::from(!holds)) {
                    Some(&branch) => self.region(branch, vec![])?,
                    None => vec![],
                }
            }
            ops::KERNEL => self.region(op.regions[0], vec![])?,
            ops::DISPATCH => {
                self.dispatch(op)?;
                self.raise(op.arg("post")?)?;
                vec![]
            }
            ops::GET_ATTR => vec![self.read_parameter(op)?],
            ops::ALLOC => vec![Held::Array(self.memory(op.results[0])?)],
            ops::SUBVIEW => vec![Held::Array(self.subview(op)?)],
            ops::ASYNC_LOAD => {
                self.load(op)?;
                self.raise(op.arg("counter")?)?;
                vec![]
            }
            ops::ASYNC_STORE => {
                self.store(op)?;
                self.raise(op.arg("counter")?)?;
                vec![]
            }
            ops::ASYNC_WAIT => {
                self.wait(op.arg("counter")?, op.arg("threshold")?)?;
                vec![]
            }
            ops::FILL => {
                let value = self.argument(op.arg("value")?, &ArgType::Scalar)?;
                let dst = self.array(op.arg("dst")?)?.tensor()?;
                dst.call_method1("fill_", (value,))?;
                vec![]
            }
            _ if numbers::is_arithmetic(op) => {
                let given = |arg: &Arg| match self.held(arg) {
                    Ok(Held::Number(number)) => Ok(Some(number)),
                    _ => fail("it computes with what is no number"),
                };
                let mut made = vec![];
                numbers::compute(op, given, &mut made)?;
                made.into_iter().map(Held::Number).collect()
            }
            _ => self.torch_op(op)?,
        };
        self.show(op, &results)?;
        if results.len() != op.results.len() {
            let (gives, wanted) = (results.len(), op.results.len());
            fail(format!("it gives {gives} results, not {wanted}"))?;
        }
        for (&result, held) in op.results.iter().zip(results) {
            self.keep(result, held)?;
        }
        Ok(())
    }

    /// Tells `seen` that an operation has run.
    fn show(&self, op: &Operation, results: &[Held<'py>]) -> PyResult<()> {
        let Some(seen) = &self.seen else {
            return Ok(());
        };
        let results = results.iter().map(|held| self.object(held));
        let results = results.collect::<PyResult<Vec<_>>>()?;
        let arguments = PyDict::new(seen.py());
        for (i, argument) in op.target.schema().arguments.iter().enumerate() {
            let given = op.args.get(i).or_else(|| op.kwargs.get(&argument.name));
            if let Some(arg) = given {
                arguments.set_item(&argument.name, self.argument(arg, &argument.typ)?)?;
            }
        }
        seen.call1((&op.name, op.target.to_string(), arguments, results))?;
        Ok(())
    }

    fn run_loop(&mut self, op: &Operation) -> PyResult<Vec<Held<'py>>> {
        let bounds = [op.arg("lower")?, op.arg("upper")?, op.arg("step")?];
        let [lower, upper, step] = bounds.map(|arg| self.index(arg));
        let (mut index, upper, step) = (lower?, upper?, step?);
        let mut carried = self.list(op.arg("init_args")?)?;
        while index < upper {
            carried.insert(0, Held::Number(Number::Index(index)));
            carried = self.region(op.regions[0], carried)?;
            index += step;
        }
        Ok(carried)
    }

    /// The region runs on the tensors in `ins`; what it yields is written into
    /// `outs`.
    fn dispatch(&mut self, op: &Operation) -> PyResult<()> {
        for (_, counter, reached) in op.arg::<Vec<(&str, ValueId, &Arg)>>("waits")? {
            self.wait(counter, reached)?;
        }
        self.check_order(op)?;
        let ins = op.arg::<Vec<ValueId>>("ins")?.into_iter();
        let ins = ins.map(|value| Ok(Held::Array(self.array(value)?.clone())));
        let ins = ins.collect::<PyResult<Vec<_>>>()?;
        let results = self.region(op.regions[0], ins)?;
        let outs: Vec<ValueId> = op.arg("outs")?;
        for (result, out) in results.iter().zip(outs) {
            if let Held::Array(result) = result {
                result.copy_to(self.array(out)?)?;
            }
        }
        Ok(())
    }

    /// Refuses a dispatch that reads elements where it has written others. Here it reads all
    /// before it writes; the units do both as they go. So a result can only take the place of
    /// an operand that it needs element by element.
    fn check_order(&self, op: &Operation) -> PyResult<()> {
        let region = &self.module[op.regions[0]];
        let ins = op.arg::<Vec<ValueId>>("ins")?.into_iter();
        let outs: Vec<ValueId> = op.arg("outs")?;
        for (value, &argument) in ins.zip(&region.arguments) {
            let read = self.array(value)?;
            for (nth, &out) in outs.iter().enumerate() {
                let written = self.array(out)?;
                if !read.meets(written) {
                    continue;
                }
                if !read.is_same(written) || !is_in_order(self.module, region, argument, nth)? {
                    let [read, written] = [value, out].map(|value| &self.module[value].name);
                    fail(format!("%{read} is read behind writes to %{written}"))?;
                }
            }
        }
        Ok(())
    }

    /// The tensor of a parameter: the model's, or one that holds what the module
    /// says.
    fn read_parameter(&self, op: &Operation) -> PyResult<Held<'py>> {
        let path: &str = op.arg("target")?;
        let parameter = &self.module.parameters()[path];
        let (fill, more_keys, is_swapped) = match parameter.contents {
            None | Some(Contents::CountsFrom(_) | Contents::ZeroAt(_) | Contents::Finite) => {
                return held(self.parameter.call1((path,))?)
            }
            Some(Contents::Fill(number)) => (number, None, false),
            Some(Contents::CausalMask {
                hidden,
                more_keys,
                is_swapped,
            }) => (hidden, Some(more_keys), is_swapped),
        };
        let filled = self.torch.py().import(INTERPRETER)?.getattr("filled")?;
        let dtype = self.dtype_of(op.results[0])?;
        let shape = parameter.typ.shape().to_vec();
        held(filled.call1((shape, dtype, fill, more_keys, is_swapped))?)
    }

    /// Memory for a value. Nothing has written it yet: a float reads as NaN.
    fn memory(&self, value: ValueId) -> PyResult<Array<'py>> {
        match self.dtype_of(value)? {
            Some(dtype) => self.new_memory(value, dtype),
            None => Ok(fail(format!("%{} is a number", self.module[value].name))?),
        }
    }

    fn new_memory(&self, value: ValueId, dtype: Object<'py>) -> PyResult<Array<'py>> {
        let size = self.module[value].typ.shape().to_vec();
        let kwargs = PyDict::new(self.torch.py());
        kwargs.set_item("dtype", dtype)?;
        let empty = self.torch.getattr("empty")?.call((size,), Some(&kwargs))?;
        if empty.call_method0("is_floating_point")?.extract()? {
            // The code of nothing: a NaN is no place in a table of codes.
            let is_code = self.dtypes.contains_key(&self.module[value].name);
            empty.call_method1("fill_", (if is_code { 0. } else { f64::NAN },))?;
        }
        Array::new(empty)
    }

    fn subview(&self, op: &Operation) -> PyResult<Array<'py>> {
        let mut part = self.array(op.arg("source")?)?.clone();
        let offsets: Vec<&Arg> = op.arg("offsets")?;
        let (sizes, strides): (Vec<i64>, Vec<i64>) = (op.arg("sizes")?, op.arg("strides")?);
        for (dim, offset) in offsets.into_iter().enumerate() {
            part.cut(dim, self.index(offset)?, sizes[dim], strides[dim])?;
        }
        part.squeeze(&op.arg::<Vec<i64>>("squeeze_dim")?);
        Ok(part)
    }

    fn load(&self, op: &Operation) -> PyResult<()> {
        let (mut block, tile) = (
            self.array(op.arg("src")?)?.clone(),
            self.array(op.arg("dst")?)?,
        );
        let mut landing = self.in_order_of_buffer(op, tile)?;
        let padding: Option<Vec<&Arg>> = op.arg("padding")?;
        let mut is_filled = false;
        for (dim, offset) in op.arg::<Vec<&Arg>>("offsets")?.into_iter().enumerate() {
            let mut first = self.index(offset)?;
            let mut count = landing.shape[dim];
            if let Some(padding) = &padding {
                // The block starts ahead of the buffer, and may end behind it.
                first -= self.index(padding[dim])?;
                let size = block.shape[dim];
                let inside = [first, first + count].map(|at| at.clamp(0, size));
                is_filled |= inside[1] - inside[0] < count;
                count = inside[1] - inside[0];
                // A block outside of the buffer has nothing of it.
                let ahead = if count == 0 { 0 } else { inside[0] - first };
                landing.cut(dim, ahead, count, 1)?;
                first = inside[0];
            } else if let Some(counts) = op.arg::<Option<Vec<&Arg>>>("count")? {
                count = count.min(self.index(counts[dim])?);
                landing.cut(dim, 0, count, 1)?;
            }
            block.cut(dim, first, count, 1)?;
        }
        if is_filled {
            let value: Option<f64> = op.arg("value")?;
            tile.tensor()?
                .call_method1("fill_", (value.unwrap_or(0.0),))?;
        }
        block.copy_to(&landing)
    }

    fn store(&self, op: &Operation) -> PyResult<()> {
        let (tile, mut block) = (
            self.array(op.arg("src")?)?,
            self.array(op.arg("dst")?)?.clone(),
        );
        let mut moved = self.in_order_of_buffer(op, tile)?;
        let counts: Option<Vec<&Arg>> = op.arg("count")?;
        for (dim, offset) in op.arg::<Vec<&Arg>>("offsets")?.into_iter().enumerate() {
            let mut count = moved.shape[dim];
            if let Some(counts) = &counts {
                count = count.min(self.index(counts[dim])?);
                moved.cut(dim, 0, count, 1)?;
            }
            block.cut(dim, self.index(offset)?, count, 1)?;
        }
        moved.copy_to(&block)
    }

    /// The tile of a copy with its dims in the order of the buffer: dim `i` of
    /// the tile is dim `permutation[i]` there.
    fn in_order_of_buffer(&self, op: &Operation, tile: &Array<'py>) -> PyResult<Array<'py>> {
        let mut tile = tile.clone();
        if let Some(order) = op.arg::<Option<Vec<i64>>>("permutation")? {
            let mut inverse = vec![0; order.len()];
            for (dim, &source) in order.iter().enumerate() {
                inverse[source as usize] = dim;
            }
            tile.permute(&inverse);
        }
        Ok(tile)
    }

    /// Checks that a wait holds: in the order the program is written, all it
    /// waits for has run.
    fn wait(&self, counter: ValueId, reached: &Arg) -> PyResult<()> {
        let (counted, reached) = (self.array(counter)?.number()?, self.index(reached)?);
        if counted < reached {
            let name = &self.module[counter].name;
            fail(format!(
                "it waits for %{name} to reach {reached}, which is at {counted}"
            ))?;
        }
        Ok(())
    }

    fn raise(&self, counter: Option<ValueId>) -> PyResult<()> {
        if let Some(counter) = counter {
            self.array(counter)?.tensor()?.call_method1("add_", (1,))?;
        }
        Ok(())
    }

    /// Has PyTorch compute one of its ops. One that writes into its `out` is
    /// computed as the op it comes from, whose results are copied there.
    fn torch_op(&self, op: &Operation) -> PyResult<Vec<Held<'py>>> {
        let schema = op.target.schema();
        let py = self.torch.py();
        let (args, kwargs) = (PyList::empty(py), PyDict::new(py));
        let mut outs = vec![];
        for (i, argument) in schema.arguments.iter().enumerate() {
            let name = &argument.name;
            let by_place = op.args.get(i);
            let Some(arg) = by_place.or_else(|| op.kwargs.get(name)) else {
                continue;
            };
            if schema.writes_of.is_some() && ops::is_written(&argument.alias) {
                outs.push(self.array(op.arg(name)?)?);
            } else if by_place.is_some() {
                args.append(self.argument(arg, &argument.typ)?)?;
            } else {
                kwargs.set_item(name, self.argument(arg, &argument.typ)?)?;
            }
        }
        let compute = |target: &str, dtype: Option<&Object<'py>>| {
            let results = self.compute.call1((target, args, kwargs, dtype))?;
            let results = results.try_iter()?.map(|result| held(result?));
            results.collect::<PyResult<Vec<_>>>()
        };

        if let Some(target) = &schema.writes_of {
            let results = compute(target, outs.first().map(|out| out.dtype()))?;
            for (result, out) in results.iter().zip(outs) {
                if let Held::Array(result) = result {
                    result.copy_to(out)?;
                }
            }
            return Ok(vec![]);
        }

        let mut dtypes = vec![];
        if schema
            .returns
            .iter()
            .all(|returned| returned.alias.is_none())
        {
            for &result in &op.results {
                dtypes.push(self.dtype_of(result)?);
            }
        }
        let first = dtypes.first().and_then(Option::as_ref);
        let mut results = compute(&op.target.to_string(), first)?;
        // What an op writes in place is no new value.
        let mut returned = schema.returns.iter();
        results.retain(|_| returned.next().is_none_or(|r| !ops::is_written(&r.alias)));
        for (result, wanted) in results.iter().zip(dtypes) {
            if let (Held::Array(result), Some(wanted)) = (result, wanted) {
                let gives = result.dtype();
                if !gives.is(&wanted) {
                    fail(format!("PyTorch gives {gives}, but {wanted} is told"))?;
                }
            }
        }
        Ok(results)
    }

    /// Notes what a value holds. An error if its type says otherwise.
    fn keep(&mut self, value: ValueId, held: Held<'py>) -> PyResult<()> {
        let typ = &self.module[value].typ;
        let fits = match &held {
            Held::Number(Number::Index(_)) => *typ == Type::Index,
            Held::Number(Number::Bool(_)) => *typ == Type::Bool,
            Held::Array(array) => {
                let is_array = !matches!(typ, Type::Index | Type::Bool);
                is_array && array.shape == typ.shape()
            }
        };
        if !fits {
            let gets = match &held {
                Held::Number(Number::Index(n)) => n.to_string(),
                Held::Number(Number::Bool(b)) => b.to_string(),
                Held::Array(array) => format!("an array of {:?}", array.shape),
            };
            let name = &self.module[value].name;
            fail(format!("%{name} is {typ}, but gets {gets}"))?;
        }
        self.values.insert(value, held);
        Ok(())
    }

    /// The dtype of PyTorch that holds a value; None for a number.
    fn dtype_of(&self, value: ValueId) -> PyResult<Option<Object<'py>>> {
        let Value { name, typ, .. } = &self.module[value];
        let (Type::Tensor { dtype, .. } | Type::Memref { dtype, .. }) = typ else {
            return Ok(None);
        };
        let dtype = self.dtypes.get(name).unwrap_or(&dtype.0);
        match self.torch.getattr_opt(self.held_in(dtype))? {
            None => Ok(fail(format!(
                "PyTorch has no {dtype}, and no dtype is told that holds %{name}"
            ))?),
            dtype => Ok(dtype),
        }
    }

    fn held_in<'d>(&self, dtype: &'d str) -> &'d str {
        match dtype {
            "bfloat16" | "float32" if self.is_wide => "float64",
            _ => dtype,
        }
    }

    /// What an argument stands for.
    fn held(&self, arg: &Arg) -> PyResult<Held<'py>> {
        Ok(match arg {
            Arg::Int(n) => Held::Number(Number::Index(*n)),
            Arg::Bool(b) => Held::Number(Number::Bool(*b)),
            Arg::Value(value) => match self.values.get(value) {
                Some(held) => held.clone(),
                None => fail(format!("%{} holds nothing", self.module[*value].name))?,
            },
            _ => fail("it is no value")?,
        })
    }

    fn list(&self, args: Vec<&Arg>) -> PyResult<Vec<Held<'py>>> {
        args.into_iter().map(|arg| self.held(arg)).collect()
    }

    fn index(&self, arg: &Arg) -> PyResult<i64> {
        match self.held(arg)? {
            Held::Number(number) => Ok(number.index()?),
            _ => Ok(fail("it is no index")?),
        }
    }

    fn holds(&self, arg: &Arg) -> PyResult<bool> {
        match self.held(arg)? {
            Held::Number(number) => Ok(number.holds()?),
            _ => Ok(fail("it is no condition")?),
        }
    }

    fn array(&self, value: ValueId) -> PyResult<&Array<'py>> {
        match self.values.get(&value) {
            Some(Held::Array(array)) => Ok(array),
            _ => Ok(fail(format!(
                "%{} holds no array",
                self.module[value].name
            ))?),
        }
    }

    /// An argument as PyTorch takes it.
    fn argument(&self, arg: &Arg, typ: &ArgType) -> PyResult<Object<'py>> {
        let py = self.torch.py();
        Ok(match (arg, typ) {
            (_, ArgType::Optional(typ)) => self.argument(arg, typ)?,
            (Arg::List(items), ArgType::Tuple(types)) => {
                let items = items.iter().zip(types);
                let items = items.map(|(item, typ)| self.argument(item, typ));
                PyList::new(py, items.collect::<PyResult<Vec<_>>>()?)?.into_any()
            }
            (Arg::List(items), ArgType::List(typ)) => {
                let items = items.iter().map(|item| self.argument(item, typ));
                PyList::new(py, items.collect::<PyResult<Vec<_>>>()?)?.into_any()
            }
            (Arg::Str(name), ArgType::MemoryFormat | ArgType::Layout) => {
                self.torch.getattr(&**name)?
            }
            (Arg::Dtype(Dtype(name)), _) => match self.torch.getattr_opt(self.held_in(name))? {
                Some(dtype) => dtype,
                // One that only the chip has, for `seen`.
                None => name.into_pyobject(py)?.into_any(),
            },
            (Arg::Str(text), _) => text.into_pyobject(py)?.into_any(),
            (Arg::Float(x), _) => x.into_pyobject(py)?.into_any(),
            (Arg::None | Arg::List(_), _) => py.None().into_bound(py),
            _ => self.object(&self.held(arg)?)?,
        })
    }

    fn object(&self, held: &Held<'py>) -> PyResult<Object<'py>> {
        let py = self.torch.py();
        Ok(match held {
            Held::Array(array) => array.tensor()?,
            Held::Number(Number::Index(n)) => n.into_pyobject(py)?.into_any(),
            Held::Number(Number::Bool(b)) => PyBool::new(py, *b).to_owned().into_any(),
        })
    }
}

fn held(object: Object<'_>) -> PyResult<Held<'_>> {
    // A bool is an int in Python.
    if object.is_instance_of::<PyBool>() {
        return Ok(Held::Number(Number::Bool(object.extract()?)));
    }
    if object.is_instance_of::<PyInt>() {
        return Ok(Held::Number(Number::Index(object.extract()?)));
    }
    Ok(Held::Array(Array::new(object)?))
}

pub fn find_kernel<'a>(module: &'a Module, name: &str) -> Result<&'a Operation> {
    let mut operations = module.walk(module.body).into_iter().map(|op| &module[op]);
    match operations.find(|op| op.target == ops::KERNEL && op.name == name) {
        Some(kernel) => Ok(kernel),
        None => fail(format!("the module has no kernel {name}")),
    }
}

/// The buffers around a kernel in which none of the values `known` lies, and which
/// are no parameters: the tables that say where the blocks of a sparse matrix
/// start. Returns those it reads and those it writes, by name.
pub fn block_tables(
    module: &Module,
    kernel: &str,
    known: &[String],
) -> Result<(Vec<String>, Vec<String>)> {
    let named = values_of_function(module);
    let known = known.iter().filter_map(|name| named.get(&**name));
    let known: HashSet<ValueId> = known.map(|&value| module.buffer(value)).collect();
    let region = find_kernel(module, kernel)?.regions[0];
    let mut tables: Vec<ValueId> = vec![];
    for value in reads_from_outside(module, region) {
        let buffer = module.buffer(value);
        let is_known = known.contains(&buffer) || is_parameter(module, buffer);
        let is_number = module[buffer].typ.space() == Some(Space::Immediate);
        if is_memref(module, buffer) && !is_number && !is_known && !tables.contains(&buffer) {
            tables.push(buffer);
        }
    }
    let written: HashSet<ValueId> = module
        .walk(region)
        .into_iter()
        .flat_map(|op| written_by(&module[op]))
        .map(|part| module.buffer(part))
        .collect();
    let (writes, reads): (Vec<_>, Vec<_>) = tables
        .into_iter()
        .partition(|table| written.contains(table));
    let names = |values: Vec<ValueId>| values.iter().map(|&v| module[v].name.clone()).collect();
    Ok((names(reads), names(writes)))
}

/// The values outside of kernels, by name.
fn values_of_function(module: &Module) -> HashMap<&str, ValueId> {
    let mut found = HashMap::new();
    let mut regions = vec![module.body];
    while let Some(region) = regions.pop() {
        let mut values = module[region].arguments.clone();
        for &op in &module[region].operations {
            values.extend(&module[op].results);
            if module[op].target != ops::KERNEL {
                regions.extend(&module[op].regions);
            }
        }
        let named = values.into_iter().map(|v| (&*module[v].name, v));
        found.extend(named);
    }
    found
}

/// Whether a region reads an argument element by element, and gives its `nth` result in the
/// order of these.
fn is_in_order(module: &Module, region: &Region, argument: ValueId, nth: usize) -> Result<bool> {
    let size = |value: ValueId| module.shape(value).iter().product::<i64>();
    let mut read = HashSet::from([argument]);
    let mut follows = read.clone();
    for &id in &region.operations {
        let op = &module[id];
        if op.target == ops::YIELD {
            let given: Vec<&Arg> = op.arg("values")?;
            return Ok(matches!(given[nth], Arg::Value(value) if follows.contains(value)));
        }
        let has = |values: &HashSet<ValueId>| {
            let mut inputs = op.all_input_values().into_iter();
            inputs.any(|value| values.contains(&value))
        };
        let is_view = module.move_of(op)? == Some(Move::View);
        let is_even = op
            .results
            .iter()
            .all(|&result| size(result) == size(argument));
        let is_in_order = module.is_pointwise(id) || op.target.schema().keeps_order;
        let keeps_order = is_even && (is_view || is_in_order);
        if has(&read) && !keeps_order {
            return Ok(false);
        }
        if has(&read) && is_view {
            read.extend(&op.results);
        }
        if has(&follows) && keeps_order {
            follows.extend(&op.results);
        }
    }
    Ok(false)
}

/// What an operation writes into.
fn written_by(op: &Operation) -> Vec<ValueId> {
    let arguments = op.target.schema().arguments.iter().enumerate();
    let written = arguments.filter(|(_, argument)| ops::is_written(&argument.alias));
    let given = written.filter_map(|(i, argument)| {
        let given = op.args.get(i);
        given.or_else(|| op.kwargs.get(&argument.name))
    });
    given.flat_map(|arg| arg.values()).collect()
}

/// The kernel in which the CPU reads a number that it keeps from DRAM.
fn reads_number(module: &Module, number: ValueId) -> Option<RegionId> {
    let mut users = module[number].users.iter().map(|&user| &module[user]);
    let read = users.find(|user| {
        let kernel = module[user.parent].parent;
        kernel.is_some_and(|op| module[op].target == ops::KERNEL)
            && written_by(user).contains(&number)
    });
    let is_kept = module[number].typ.space() == Some(Space::Immediate);
    read.filter(|_| is_kept).map(|read| read.parent)
}

/// Whether something writes into a buffer, or into a part of it.
fn is_written(module: &Module, buffer: ValueId) -> bool {
    module[buffer].users.iter().any(|&user| {
        let user = &module[user];
        let parts = user
            .results
            .iter()
            .filter(|&&part| module.buffer(part) != part);
        written_by(user).contains(&buffer)
            || parts.into_iter().any(|&part| is_written(module, part))
    })
}

fn is_memref(module: &Module, value: ValueId) -> bool {
    matches!(module[value].typ, Type::Memref { .. })
}

fn is_parameter(module: &Module, value: ValueId) -> bool {
    match module[value].source {
        Source::Result(op) => module[op].target == ops::GET_ATTR,
        Source::Argument(_) => false,
    }
}

/// The values that operations in `region` read and that are defined around it.
pub fn reads_from_outside(module: &Module, region: RegionId) -> Vec<ValueId> {
    let mut outside = vec![];
    for op in module.walk(region) {
        for value in module[op].all_input_values() {
            let defined_in = match module[value].source {
                Source::Result(op) => module[op].parent,
                Source::Argument(region) => region,
            };
            let mut around = std::iter::successors(Some(defined_in), |&region| {
                Some(module[module[region].parent?].parent)
            });
            if !around.any(|around| around == region) && !outside.contains(&value) {
                outside.push(value);
            }
        }
    }
    outside
}

/// Notes for each operation of `region` which of the region's own values are
/// read by it, or in it, and by nothing behind it.
fn last_uses(module: &Module, region: RegionId, done: &mut HashMap<OpId, Vec<ValueId>>) {
    let mut last = HashMap::new();
    for &op in &module[region].operations {
        for &value in &module[op].results {
            last.insert(value, op);
        }
        let inside = module[op]
            .regions
            .iter()
            .flat_map(|&inner| module.walk(inner));
        for op_inside in std::iter::once(op).chain(inside) {
            for value in module[op_inside].all_input_values() {
                last.insert(value, op);
            }
        }
        done.insert(op, vec![]);
    }
    let own = module[region]
        .operations
        .iter()
        .flat_map(|&op| &module[op].results);
    for value in own.chain(&module[region].arguments) {
        if let Some(uses) = last.get(value).and_then(|op| done.get_mut(op)) {
            uses.push(*value);
        }
    }
}
