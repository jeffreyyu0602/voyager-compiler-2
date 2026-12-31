//! The import from FX: the graph behind `transform()`, as a module of tensors.
//!
//! | In FX | Here |
//! |---|---|
//! | `placeholder`, `output` | an argument of the region, its `return` |
//! | `getitem` | one of the results |
//! | `torch.cond` | `scf.if` |
//! | `operator.add` and its like, `torch.sym_ite` | `arith` |
//! | our copy of an op of PyTorch (`COPIES`) | the op |
//!
//! The graph of a branch has inputs of its own. Here its operations read the outer
//! values they stand for.
use super::interpret::Dtypes;
use super::module::{fail, Arg, Contents, Dtype, Module, OpId, Parameter, RegionId};
use super::module::{Type, Value, ValueId};
use super::ops::{self, ArgType, Target};
use super::views;
use indexmap::IndexMap;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyString, PyTuple};
use std::collections::HashMap;

/// Our copies of PyTorch's ops, which are also told the dtype of their result: here its type
/// says it.
pub const COPIES: [&str; 3] = [
    "quantized_ops.linear",
    "quantized_ops.matmul",
    "quantized_ops.conv2d",
];
pub const OUT_DTYPE: &str = "out_dtype";

/// The elements of the largest table of codes.
const MOST_CODES: i64 = 256;

/// Python's operators on numbers: the op, and for a comparison its predicate.
const OPERATORS: &[(&str, Target, Option<&str>)] = &[
    ("add", ops::ADDI, None),
    ("sub", ops::SUBI, None),
    ("mul", ops::MULI, None),
    ("floordiv", ops::DIVSI, None),
    ("mod", ops::REMSI, None),
    ("eq", ops::CMPI, Some("eq")),
    ("ne", ops::CMPI, Some("ne")),
    ("lt", ops::CMPI, Some("slt")),
    ("le", ops::CMPI, Some("sle")),
    ("gt", ops::CMPI, Some("sgt")),
    ("ge", ops::CMPI, Some("sge")),
    ("and_", ops::ANDI, None),
    ("or_", ops::ORI, None),
    ("sym_ite", ops::SELECT, None),
];

pub type Object<'py> = Bound<'py, PyAny>;
/// By name of a value of the module, the first node that it stands for.
pub type Nodes<'py> = HashMap<String, Object<'py>>;

pub fn import_fx<'py>(model: &Object<'py>) -> PyResult<(Module, Nodes<'py>, Dtypes)> {
    let mut reader = Reader {
        module: Module::default(),
        known: HashMap::new(),
        nodes: HashMap::new(),
        dtypes: Dtypes::new(),
        node_class: model.py().import("torch.fx")?.getattr("Node")?,
    };
    let inputs = inputs(model)?;
    let mut arguments = vec![];
    for node in &inputs {
        arguments.push((name(node)?, reader.type_of(node)?));
    }
    let arguments = arguments.iter().map(|(name, typ)| (&**name, typ.clone()));
    let body = reader.module.create_region(arguments.collect());
    let values = reader.module[body].arguments.clone();
    for (node, value) in inputs.iter().zip(values) {
        reader.stand_for(node, Arg::Value(value));
        reader.note_dtype(value, &node.getattr("value")?)?;
    }
    // The reports find an op of the function by its name, which no op of a kernel
    // may take first.
    for node in nodes(model)? {
        reader.module.reserve_name(&name(&node)?);
    }
    reader.read_into(body, model, "", ops::RETURN)?;
    let called = vec![Arg::Str("model".into())];
    reader.create_node(ops::FUNC, called, vec![body], vec![], "model")?;
    Ok((reader.module, reader.nodes, reader.dtypes))
}

struct Reader<'py> {
    module: Module,
    /// What stands for each node read so far, by its address: a value or a
    /// number, or a list for a node with several results.
    known: HashMap<usize, Arg>,
    nodes: Nodes<'py>,
    dtypes: Dtypes,
    node_class: Object<'py>,
}

impl<'py> Reader<'py> {
    /// Reads the nodes of `graph` into `region`. What stands for its inputs is
    /// known.
    ///
    /// * `path`: where the model has the graph, with a dot behind it.
    /// * `end`: the op that its `output` becomes.
    fn read_into(
        &mut self,
        region: RegionId,
        graph: &Object<'py>,
        path: &str,
        end: Target,
    ) -> PyResult<()> {
        let outer = self.module.inserting_at_end(region);
        let shapes = graph.py().import("voyager_compiler.shape_prop")?;
        let states = shapes.call_method1("state_buffers", (graph,))?;
        for node in nodes(graph)? {
            if path.is_empty() {
                self.module.claim_name(&name(&node)?);
            }
            let read = match (&*op(&node)?, &*function(&node)?) {
                ("placeholder", _) => continue,
                ("get_attr", _) => self.read_parameter(&node, path, &states),
                ("output", _) => self
                    .args(&node)
                    .and_then(|mut args| self.create_end(end, args.swap_remove(0))),
                ("call_function", "getitem") => self.read_getitem(&node),
                ("call_function", "cond") => self.read_cond(graph, &node, path),
                ("call_function", _) => self.read_op(&node),
                (other, _) => error(format!("no op of a graph is a {other}")),
            };
            // The error names the node, and the kernel or branch around it.
            read.or_else(|e| error(format!("{}: {}", name(&node)?, e.value(node.py()))))?;
        }
        self.module.inserting_at(outer);
        Ok(())
    }

    /// Reads a `get_attr`. `states` has the parameters that a program of the set writes.
    fn read_parameter(
        &mut self,
        node: &Object<'py>,
        path: &str,
        states: &Object<'py>,
    ) -> PyResult<()> {
        if !node.getattr("value")?.hasattr("shape")? {
            // The graph of a branch, which is read with its `cond`.
            return Ok(());
        }
        let is_state = states.contains(node.getattr("target")?)?;
        let path = format!("{path}{}", node.getattr("target")?);
        let contents = match counts_from(node)? {
            Some(first) => Some(Contents::CountsFrom(first)),
            None => match element(node)?.filter(|_| !is_state) {
                Some(number) => Some(Contents::Fill(number)),
                None if masks_attention(node)? => is_finite(node)?.then_some(Contents::Finite),
                None => first_zero(node)?.map(Contents::ZeroAt),
            },
        };
        let typ = self.type_of(node)?;
        let parameter = Parameter {
            typ,
            contents,
            is_state,
        };
        self.module.keep_parameter(&path, parameter)?;
        let path = vec![Arg::Str(path)];
        self.read_as(node, ops::GET_ATTR, path, IndexMap::new(), vec![], vec![])?;
        Ok(())
    }

    fn read_getitem(&mut self, node: &Object<'py>) -> PyResult<()> {
        let args = self.args(node)?;
        let result = match &args[..] {
            [Arg::List(results), Arg::Int(i)] => results.get(*i as usize),
            _ => None,
        };
        match result {
            Some(result) => self.know(node, result.clone()),
            None => error("it picks what is no result"),
        }
    }

    /// An op of PyTorch or of ours, or arithmetic on numbers.
    fn read_op(&mut self, node: &Object<'py>) -> PyResult<()> {
        let target = node.getattr("target")?;
        let mut args = self.args(node)?;
        if !target.hasattr("_schema")? {
            let called = function(node)?;
            let found = OPERATORS.iter().find(|(name, ..)| *name == called);
            let Some(&(_, target, predicate)) = found else {
                return error(format!("{called} is not on the list of ops"));
            };
            if let Some(predicate) = predicate {
                args.insert(0, Arg::Str(predicate.into()));
            }
            self.read_as(node, target, args, IndexMap::new(), vec![], vec![])?;
            return Ok(());
        }

        let target = target.str()?.to_string();
        let target = target.trim_end_matches(".default");
        let mut target = match COPIES.contains(&target) {
            true => Target::find(&target.replace("quantized_ops.", "aten."))?,
            false => match Target::find(target) {
                Ok(target) => target,
                Err(_) => {
                    let ir = node.py().import("voyager_compiler.codegen.ir")?;
                    let op = ir.call_method1("host_op", (node.getattr("target")?,))?;
                    ops::add(op.extract()?)?
                }
            },
        };
        let is_number = |arg: &Arg| matches!(arg, Arg::Int(_) | Arg::Float(_));
        let mut pairs = target.schema().arguments.iter().zip(&args);
        if pairs.any(|(argument, arg)| argument.typ == ArgType::Tensor && is_number(arg)) {
            // PyTorch takes `add.Tensor(x, 2)` too, and computes `add.Scalar`.
            target = Target::find(&target.to_string().replace(".Tensor", ".Scalar"))?;
        }
        if target == ops::MEAN_OF_ALL {
            target = ops::MEAN;
            args.push(Arg::None);
        }
        let mut kwargs = self.kwargs(node)?;
        kwargs.shift_remove(OUT_DTYPE);
        self.read_as(node, target, args, kwargs, vec![], self.types_of(node)?)?;
        Ok(())
    }

    fn read_cond(&mut self, graph: &Object<'py>, node: &Object<'py>, path: &str) -> PyResult<()> {
        let args = node.getattr("args")?;
        let mut condition = self.arg(&args.get_item(0)?)?;
        if let Type::Tensor { .. } = self.module.types_of([&condition])[0] {
            // PyTorch's `cond` takes a tensor of one bool, `scf.if` a bool.
            let (item, bool) = (ops::LOCAL_SCALAR_DENSE, vec![Type::Bool]);
            let item = self.create_node(item, vec![condition], vec![], bool, "item")?;
            condition = Arg::Value(self.module[item].results[0]);
        }
        let operands = args.get_item(3)?.try_iter()?;
        let operands: Vec<_> = operands.map(|v| self.arg(&v?)).collect::<PyResult<_>>()?;
        let mut regions = vec![];
        for branch in [1, 2] {
            let target: String = args.get_item(branch)?.getattr("target")?.extract()?;
            let body = graph.call_method1("get_submodule", (&target,))?;
            self.bind(&body, operands.clone())?;
            let region = self.module.create_region(vec![]);
            self.read_into(region, &body, &format!("{path}{target}."), ops::SCF_YIELD)?;
            regions.push(region);
        }
        self.read_as(
            node,
            ops::IF,
            vec![condition],
            IndexMap::new(),
            regions,
            vec![],
        )?;
        Ok(())
    }

    /// Has the inputs of `graph` stand for the `operands` it is called with.
    fn bind(&mut self, graph: &Object<'py>, operands: Vec<Arg>) -> PyResult<()> {
        let inputs = inputs(graph)?;
        if inputs.len() != operands.len() {
            return error("its graph has other inputs");
        }
        let addresses = inputs.iter().map(address);
        self.known.extend(addresses.zip(operands));
        Ok(())
    }

    /// Makes the operation that `node` becomes, and notes its results.
    fn read_as(
        &mut self,
        node: &Object<'py>,
        target: Target,
        args: Vec<Arg>,
        kwargs: IndexMap<String, Arg>,
        regions: Vec<RegionId>,
        types: Vec<Type>,
    ) -> PyResult<OpId> {
        let module = &mut self.module;
        let made = module.create_node(target, args, kwargs, regions, types, &name(node)?)?;

        let values = match target.schema().rule {
            Some(_) => module[made].results.clone(),
            None => module.returned_values(&module[made])?,
        };
        let held = node.getattr("value")?;
        if let (&[value], false) = (&values[..], is_list(&held)) {
            self.note_dtype(value, &held)?;
            self.know(node, Arg::Value(value))?;
            return Ok(made);
        }
        for (i, &value) in values.iter().enumerate() {
            let held = held.get_item(i)?;
            if !held.is_none() {
                self.note_dtype(value, &held)?;
            }
        }
        // Each is compared with the graph by the `getitem` that picks it.
        let values = values.into_iter().map(Arg::Value).collect();
        self.known.insert(address(node), Arg::List(values));
        Ok(made)
    }

    fn stand_for(&mut self, node: &Object<'py>, stands: Arg) {
        if let Arg::Value(value) = stands {
            let name = self.module[value].name.clone();
            self.nodes.entry(name).or_insert_with(|| node.clone());
        }
        self.known.insert(address(node), stands);
    }

    /// Notes the dtype of `held`, PyTorch's tensor for `value`, where it is not
    /// the one the chip stores.
    fn note_dtype(&mut self, value: ValueId, held: &Object<'py>) -> PyResult<()> {
        let Value { name, typ, .. } = &self.module[value];
        if let Type::Tensor { dtype: stored, .. } = typ {
            let held = dtype(&held.getattr("dtype")?)?;
            if held != *stored {
                self.dtypes.insert(name.clone(), held.0);
            }
        }
        Ok(())
    }

    /// Notes what stands for `node`. An error if the graph has it with another
    /// type.
    fn know(&mut self, node: &Object<'py>, stands: Arg) -> PyResult<()> {
        let (typ, wanted) = (self.module.types_of([&stands]), self.type_of(node)?);
        self.stand_for(node, stands);
        match typ[0] == wanted {
            true => Ok(()),
            false => error(format!("it is {}, but {wanted} in the graph", typ[0])),
        }
    }

    /// Makes the `yield` or `return` of a region.
    fn create_end(&mut self, end: Target, output: Arg) -> PyResult<()> {
        let values = match output {
            Arg::List(values) => values,
            one => vec![one],
        };
        self.create_node(end, vec![Arg::List(values)], vec![], vec![], "end")?;
        Ok(())
    }

    fn create_node(
        &mut self,
        target: Target,
        args: Vec<Arg>,
        regions: Vec<RegionId>,
        types: Vec<Type>,
        name: &str,
    ) -> PyResult<OpId> {
        let made = self
            .module
            .create_node(target, args, IndexMap::new(), regions, types, name);
        Ok(made?)
    }

    /// The types of the results of `node`.
    fn types_of(&self, node: &Object<'py>) -> PyResult<Vec<Type>> {
        let value = node.getattr("value")?;
        if value.is_none() {
            return Ok(vec![]);
        }
        if !is_list(&value) {
            return Ok(vec![self.type_of(node)?]);
        }
        // Some ops tell the dtypes of their results, others leave each to the
        // `getitem` that picks it.
        let mut stored = HashMap::new();
        if let Some(dtypes) = stored_dtype(node)? {
            for (i, dtype) in dtypes.try_iter()?.enumerate() {
                stored.insert(i, dtype?);
            }
        }
        for user in node.getattr("users")?.try_iter()? {
            let user = user?;
            if let ("getitem", Some(dtype)) = (&*function(&user)?, stored_dtype(&user)?) {
                stored.insert(user.getattr("args")?.get_item(1)?.extract()?, dtype);
            }
        }
        let values = value.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let given = values.iter().find(|value| !value.is_none());
        let types = values.iter().enumerate().map(|(i, value)| match given {
            // One that the op does not give, as the gradient of an image: no
            // elements, in the dtype of the first that it gives. Nobody reads it, so
            // it gets no place (`is_left_out`).
            Some(given) if value.is_none() => Ok(Type::Tensor {
                shape: vec![0],
                dtype: dtype(&given.getattr("dtype")?)?,
            }),
            _ => typed(value, stored.remove(&i)),
        });
        types.collect()
    }

    /// The type of the one value of `node`.
    fn type_of(&self, node: &Object<'py>) -> PyResult<Type> {
        let mut typ = typed(&node.getattr("value")?, stored_dtype(node)?)?;
        if let Type::Tensor { dtype, .. } = &mut typ {
            if stored_dtype(node)?.is_none() && is_view(node)? {
                // The graph can leave out that it views quantized values.
                let operand = self.arg(&node.getattr("args")?.get_item(0)?)?;
                if let Type::Tensor { dtype: held, .. } = &self.module.types_of([&operand])[0] {
                    dtype.clone_from(held);
                }
            }
        }
        Ok(typ)
    }

    /// What `node` is given by place.
    fn args(&self, node: &Object<'py>) -> PyResult<Vec<Arg>> {
        let args = node.getattr("args")?;
        args.try_iter()?.map(|arg| self.arg(&arg?)).collect()
    }

    /// What it is given by name.
    fn kwargs(&self, node: &Object<'py>) -> PyResult<IndexMap<String, Arg>> {
        let kwargs = node.getattr("kwargs")?.call_method0("items")?;
        let kwargs = kwargs.try_iter()?.map(|item| {
            let (name, value): (String, Object<'py>) = item?.extract()?;
            Ok((name, self.arg(&value)?))
        });
        kwargs.collect()
    }

    fn arg(&self, arg: &Object<'py>) -> PyResult<Arg> {
        if arg.is_instance(&self.node_class)? {
            return match self.known.get(&address(arg)) {
                Some(stands) => Ok(stands.clone()),
                None => error(format!("it reads {arg}, which gives no value")),
            };
        }
        if is_list(arg) {
            let items = arg.try_iter()?.map(|item| self.arg(&item?));
            return Ok(Arg::List(items.collect::<PyResult<_>>()?));
        }
        Ok(match arg {
            _ if arg.is_none() => Arg::None,
            // A bool is an int in Python.
            _ if arg.is_instance_of::<PyBool>() => Arg::Bool(arg.extract()?),
            _ if arg.is_instance_of::<PyInt>() => Arg::Int(arg.extract()?),
            _ if arg.is_instance_of::<PyFloat>() => Arg::Float(arg.extract()?),
            _ if arg.is_instance_of::<PyString>() => Arg::Str(arg.extract()?),
            _ => match &*arg.get_type().name()?.to_string() {
                "dtype" => Arg::Dtype(dtype(arg)?),
                "memory_format" | "layout" | "device" => Arg::Str(dtype(arg)?.0),
                other => return error(format!("no argument is a {other}")),
            },
        })
    }
}

/// The type of a value of the graph, which the chip stores as `stored` if that
/// is another dtype than PyTorch's.
fn typed(value: &Object<'_>, stored: Option<Object<'_>>) -> PyResult<Type> {
    if value.is_instance_of::<PyBool>() {
        return Ok(Type::Bool);
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Type::Index);
    }
    if !value.hasattr("shape")? {
        let what = value.get_type().name()?;
        return error(format!(
            "no value is a {what}: there are arrays, indices and bools"
        ));
    }
    let stored = stored.filter(|stored| !stored.is_none());
    let stored = stored.map_or_else(|| value.getattr("dtype"), Ok)?;
    Ok(Type::Tensor {
        shape: value.getattr("shape")?.extract()?,
        dtype: dtype(&stored)?,
    })
}

/// Whether an op of a backend reads a parameter as its `attn_mask`.
fn masks_attention(node: &Object<'_>) -> PyResult<bool> {
    let own = crate::DIALECTS.iter().flat_map(|dialect| dialect.ops);
    let own: Vec<&str> = own.filter_map(|(op, _)| op.split('(').next()).collect();
    for user in node.getattr("users")?.try_iter()? {
        let user = user?;
        let target = user.getattr("target")?.str()?.to_string();
        if !own.contains(&target.trim_end_matches(".default")) {
            continue;
        }
        if given(&user, "attn_mask")?.is_some_and(|mask| mask.is(node)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// What a node is given as this argument; None if its op has none of that name, or the node
/// leaves it out.
fn given<'py>(node: &Object<'py>, name: &str) -> PyResult<Option<Object<'py>>> {
    let schema = node.getattr("target")?.getattr("_schema")?;
    for (place, argument) in schema.getattr("arguments")?.try_iter()?.enumerate() {
        if argument?.getattr("name")?.extract::<String>()? == name {
            let args = node.getattr("args")?;
            return match place < args.len()? {
                true => args.get_item(place).map(Some),
                false => {
                    let own = node.getattr("kwargs")?.call_method1("get", (name,))?;
                    Ok((!own.is_none()).then_some(own))
                }
            };
        }
    }
    Ok(None)
}

/// Whether all elements of a parameter are finite; false if the graph came without its
/// tensors.
fn is_finite(node: &Object<'_>) -> PyResult<bool> {
    let value = node.getattr("value")?;
    if value.get_type().name()? == "FakeTensor" || value.getattr("is_meta")?.extract()? {
        return Ok(false);
    }
    value
        .call_method0("isfinite")?
        .call_method0("all")?
        .call_method0("item")?
        .extract()
}

/// The first element that is 0 of a parameter with as few as a table of codes; None
/// if there is none, or if the graph came without its tensors.
fn first_zero(node: &Object<'_>) -> PyResult<Option<i64>> {
    let value = node.getattr("value")?;
    let elements: i64 = value.call_method0("numel")?.extract()?;
    let is_fake = value.get_type().name()? == "FakeTensor";
    if elements > MOST_CODES || is_fake || value.getattr("is_meta")?.extract()? {
        return Ok(None);
    }
    let elements: Vec<f64> = value
        .call_method0("flatten")?
        .call_method0("tolist")?
        .extract()?;
    let zero = elements.iter().position(|&element| element == 0.);
    Ok(zero.map(|place| place as i64))
}

/// The element of a parameter that has one, as a number. None for any other.
fn element(node: &Object<'_>) -> PyResult<Option<f64>> {
    let value = node.getattr("value")?;
    if value.call_method0("numel")?.extract::<i64>()? != 1 {
        return Ok(None);
    }
    // The node has a stand-in where the model stores a tensor.
    let model = node.getattr("graph")?.getattr("owning_module")?;
    let shapes = node.py().import("voyager_compiler.shape_prop")?;
    let value = shapes.call_method1("constant_value", (model, node))?;
    if value.getattr("is_meta")?.extract()? {
        // The graph came without its tensors.
        return Ok(None);
    }
    Ok(Some(value.call_method0("item")?.extract()?))
}

/// The number a folded constant counts up from one by one, as the op it was
/// computed by says; None if it does not.
fn counts_from(node: &Object<'_>) -> PyResult<Option<i64>> {
    let producer = node.getattr("meta")?.call_method1("get", ("producer",))?;
    if producer.is_none() {
        return Ok(None);
    }
    let output = producer.getattr("graph")?.call_method0("output_node")?;
    let made = output.getattr("args")?.get_item(0)?;
    let Some(target) = made.getattr_opt("target")? else {
        return Ok(None);
    };
    let args = made.getattr("args")?;
    let arg = |place: usize| -> PyResult<Option<i64>> {
        match place < args.len()? {
            true => Ok(args.get_item(place)?.extract().ok()),
            false => Ok(None),
        }
    };
    Ok(match &*target.str()?.to_string() {
        "aten.full.default" => {
            let elements: i64 = node.getattr("value")?.call_method0("numel")?.extract()?;
            arg(1)?.filter(|_| elements == 1)
        }
        "aten.arange.start_step" if arg(2)?.unwrap_or(1) == 1 => arg(0)?,
        _ => None,
    })
}

/// Whether `node` is an op that gives a view of its first argument.
fn is_view(node: &Object<'_>) -> PyResult<bool> {
    let target = node.getattr("target")?.str()?.to_string();
    let target = Target::find(target.trim_end_matches(".default"));
    Ok(target.is_ok_and(views::is_view))
}

fn stored_dtype<'py>(node: &Object<'py>) -> PyResult<Option<Object<'py>>> {
    let dtype = node.getattr("meta")?.call_method1("get", ("dtype",))?;
    Ok(Some(dtype).filter(|dtype| !dtype.is_none()))
}

/// A name, or a constant of PyTorch, by its name.
fn dtype(value: &Object<'_>) -> PyResult<Dtype> {
    let name = value.str()?.to_string();
    Ok(Dtype(name.trim_start_matches("torch.").into()))
}

fn is_list(value: &Object<'_>) -> bool {
    value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>()
}

fn nodes<'py>(graph: &Object<'py>) -> PyResult<Vec<Object<'py>>> {
    let nodes = graph.getattr("graph")?.getattr("nodes")?;
    nodes.try_iter()?.collect()
}

fn inputs<'py>(graph: &Object<'py>) -> PyResult<Vec<Object<'py>>> {
    let mut nodes = nodes(graph)?;
    nodes.retain(|node| op(node).is_ok_and(|op| op == "placeholder"));
    Ok(nodes)
}

fn op(node: &Object<'_>) -> PyResult<String> {
    node.getattr("op")?.extract()
}

fn name(node: &Object<'_>) -> PyResult<String> {
    node.getattr("name")?.extract()
}

/// The name of the function that a `call_function` calls; empty for any other
/// node.
fn function(node: &Object<'_>) -> PyResult<String> {
    let name = node.getattr("target")?.getattr_opt("__name__")?;
    name.map_or(Ok(String::new()), |name| name.extract())
}

fn address(node: &Object<'_>) -> usize {
    node.as_ptr() as usize
}

pub fn error<T>(why: impl Into<String>) -> PyResult<T> {
    Ok(fail(why)?)
}
