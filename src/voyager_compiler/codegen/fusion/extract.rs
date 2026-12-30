//! A group as a module of its own, on which it is shaped and planned.
use super::groups::{Groups, KernelId};
use super::shape::{ints, with_shape};
use crate::codegen::backend::Backend;
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{
    Arg, Contents, IdMap, Module, OpId, RegionId, Result, Type, Value, ValueId,
};
use crate::codegen::ir::ops;
use indexmap::IndexMap;
use std::collections::{BTreeMap, HashMap};

/// A module with one `voyager.kernel`. Its function takes what the kernel reads, in
/// the order of `Groups::reads`, and returns what it gives, in that of
/// `Groups::gives`. What stands beside the kernel is no part of it: views, a constant
/// that is stored in another form, a slice read in what the kernel stores.
#[derive(Clone, Default)]
pub struct Trial {
    pub module: Module,
    /// As the program's (`ir::interpret::Dtypes`).
    pub dtypes: Dtypes,
    /// By name of an input that is a constant weight, bias or scale of a linear, whether it
    /// can be stored in another form (2.7).
    pub weights: BTreeMap<String, bool>,
    /// By name of an input that is a constant, what a plan has to know of it.
    pub known: BTreeMap<String, Contents>,
    /// By name of a value, that of the value of the extracted kernel it is made for
    /// (9.5): of one that an op makes in another shape, or of a part of a stack.
    pub made_for: HashMap<String, String>,
    /// The linears that are one now.
    pub stack: Option<Stack>,
}

/// Some linears as one (2.4), or one that lies in blocks (2.6).
#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    /// The names of their results in the extracted kernel, in the order of their features.
    pub linears: Vec<String>,
    /// How many features of each come by turns; None if they follow each other.
    pub block: Option<i64>,
    /// By result of the kernel with the stack, which one it was; None for all linears in one.
    pub results: Vec<Option<usize>>,
}

/// Copies a group, with the views that its ops read through, into a module of its own. Names
/// are made anew, from those of the ops: two groups that differ in nothing else
/// have the same text.
///
/// Gives also, by value of the program, the one that stands for it.
pub fn extract(
    groups: &Groups,
    kernel: KernelId,
    dtypes: &Dtypes,
    backend: &dyn Backend,
) -> Result<(Trial, IdMap<ValueId, ValueId>)> {
    let mut writer = Writer::new(groups.program, &groups.reads(kernel));
    for &op in groups.group(kernel) {
        for constant in constants_of(groups, op) {
            let first = groups.ahead_of_views(constant);
            writer.stands.insert(constant, writer.stands[&first]);
        }
        writer.copy(op)?;
    }
    let weights = groups.weights(kernel).into_iter();
    let weights = weights.map(|(value, is_own)| {
        let name = &writer.to[writer.stands[&value]].name;
        (name.clone(), is_own)
    });
    let weights = weights.collect();
    let given = groups.gives(kernel).into_iter();
    let given = given.map(|value| writer.stands[&value]).collect();
    let given = writer.end_kernel(given)?;
    let stands = writer.stands.clone();
    let mut trial = writer.finish(given, dtypes, &HashMap::new())?;
    trial.weights = weights;
    for &op in groups.group(kernel) {
        for value in groups.program[op].all_input_values() {
            if let Some(contents) = backend.known_of(groups.program, op, value) {
                let name = &trial.module[stands[&value]].name;
                trial.known.insert(name.clone(), contents);
            }
        }
    }
    Ok((trial, stands))
}

/// The constants that an op reads, also through views.
fn constants_of(groups: &Groups, op: OpId) -> Vec<ValueId> {
    let mut constants = vec![];
    for value in groups.program[op].all_input_values() {
        match groups.program.maker(value).filter(|&op| groups.is_view(op)) {
            Some(view) => constants.extend(constants_of(groups, view)),
            None if !groups.equal_to(value).is_empty() => constants.push(value),
            None => {}
        }
    }
    constants
}

impl Trial {
    /// Has each value of an extracted kernel be made for itself.
    pub fn name_values(&mut self) {
        let function = self.module[self.module[self.module.body].operations[0]].regions[0];
        let ops = self.module.walk(function).into_iter();
        let made = ops.flat_map(|op| self.module[op].results.clone());
        let values = self.module[function].arguments.iter().copied().chain(made);
        let names = values.map(|value| self.module[value].name.clone());
        self.made_for = names.map(|name| (name.clone(), name)).collect();
    }

    /// What tells it from others: two with the same text cost the same.
    pub fn text(&self) -> String {
        let mut held: Vec<_> = self.dtypes.iter().collect();
        held.sort();
        format!("{}{held:?}{:?}{:?}", self.module, self.weights, self.known)
    }

    /// Has the known constants be parameters, of which a module can tell what they hold.
    ///
    /// * `known`: by name of a value of the extracted kernel.
    pub fn read_known(&mut self, known: &BTreeMap<String, Contents>) -> Result<()> {
        let kernel = self.kernel();
        let function = self.module[kernel].parent;
        for argument in self.module[function].arguments.clone() {
            let Value { name, typ, .. } = self.module[argument].clone();
            let made_for = self.made_for.get(&name).cloned();
            let own = made_for.as_ref().and_then(|own| known.get(own));
            let (Some(made_for), Some(&contents)) = (made_for, own) else {
                continue;
            };
            self.module.inserting_before(kernel);
            self.module.add_parameter(&name, typ, Some(contents))?;
            let (path, none) = (vec![Arg::Str(name.clone())], IndexMap::new());
            let read = self
                .module
                .create_node(ops::GET_ATTR, path, none, vec![], vec![], &name)?;
            let read = self.module[read].results[0];
            self.module.replace_all_uses_with(argument, read)?;
            let own = self.module[read].name.clone();
            if let Some(dtype) = self.dtypes.get(&name).cloned() {
                self.dtypes.insert(own.clone(), dtype);
            }
            self.made_for.insert(own, made_for);
        }
        Ok(())
    }

    /// Its one kernel.
    pub fn kernel(&self) -> OpId {
        kernel_of(&self.module)
    }
}

/// The one kernel of a module.
pub fn kernel_of(module: &Module) -> OpId {
    let mut ops = module.walk(module.body).into_iter();
    let kernel = ops.find(|&op| module[op].target == ops::KERNEL);
    kernel.expect("a trial has a kernel")
}

pub fn create_function(module: &mut Module, body: RegionId) -> Result<OpId> {
    let name = vec![Arg::Str("model".into())];
    module.create_node(
        ops::FUNC,
        name,
        IndexMap::new(),
        vec![body],
        vec![],
        "model",
    )
}

/// A `yield`, a `return` or a kernel.
pub fn create_ours(
    module: &mut Module,
    target: ops::Target,
    values: Vec<ValueId>,
    regions: Vec<RegionId>,
) -> Result<OpId> {
    let args = match target {
        ops::KERNEL => vec![],
        _ => vec![Arg::List(values.into_iter().map(Arg::Value).collect())],
    };
    module.create_node(
        target,
        args,
        IndexMap::new(),
        regions,
        vec![],
        target.symbol(),
    )
}

/// Writes a module with one kernel, of ops of another module.
pub struct Writer<'a> {
    from: &'a Module,
    pub to: Module,
    /// By value of `from`, the one in `to`.
    pub stands: IdMap<ValueId, ValueId>,
    /// By new value that stands for none, the one whose dtype it is held in.
    pub like: IdMap<ValueId, ValueId>,
    function: RegionId,
    body: RegionId,
}

impl<'a> Writer<'a> {
    /// * `inputs`: the values of `from` that the kernel gets from outside.
    pub fn new(from: &'a Module, inputs: &[ValueId]) -> Self {
        let mut to = Module::default();
        let types = inputs.iter().map(|&value| from[value].typ.clone());
        let function = to.create_region(types.map(|typ| ("input", typ)).collect());
        let arguments = to[function].arguments.iter().copied();
        let stands = inputs.iter().copied().zip(arguments).collect();
        let body = to.create_region(vec![]);
        to.inserting_at_end(body);
        Self {
            from,
            to,
            stands,
            like: IdMap::default(),
            function,
            body,
        }
    }

    /// Copies an op, and first those that make what it reads.
    pub fn copy(&mut self, op: OpId) -> Result<()> {
        let from = self.from;
        let operation = &from[op];
        for value in operation.all_input_values() {
            if !self.stands.contains_key(&value) {
                // A view of an input or between two ops of the kernel.
                self.copy(from.maker(value).expect("what is no input is made"))?;
            }
        }
        let stands = |value| Arg::Value(self.stands[&value]);
        let args = operation.args.iter().map(|arg| arg.with(&stands)).collect();
        let kwargs = operation.kwargs.iter();
        let kwargs = kwargs.map(|(name, arg)| (name.clone(), arg.with(&stands)));
        let types = operation.results.iter();
        let types = types.map(|&value| from[value].typ.clone()).collect();
        let made = self.create(operation.target, args, kwargs.collect(), types)?;
        self.stands
            .extend(operation.results.iter().copied().zip(made));
        Ok(())
    }

    /// Makes a new op of the kernel, and gives its results.
    pub fn create(
        &mut self,
        target: ops::Target,
        args: Vec<Arg>,
        kwargs: IndexMap<String, Arg>,
        types: Vec<Type>,
    ) -> Result<Vec<ValueId>> {
        let (regions, name) = (vec![], target.symbol());
        let made = self
            .to
            .create_node(target, args, kwargs, regions, types, name)?;
        Ok(self.to[made].results.clone())
    }

    /// Makes a move, held as the first value it reads.
    pub fn moved(
        &mut self,
        target: ops::Target,
        args: Vec<Arg>,
        shape: Vec<i64>,
    ) -> Result<ValueId> {
        let source = args[0].values()[0];
        let typ = with_shape(&self.to[source].typ, shape);
        let made = self.create(target, args, IndexMap::new(), vec![typ])?[0];
        self.hold_as(made, source);
        Ok(made)
    }

    /// Has a new value be held in the dtype of another one.
    fn hold_as(&mut self, made: ValueId, source: ValueId) {
        let stands = || self.stands.iter().find(|(_, &new)| new == source);
        let known = self.like.get(&source).copied();
        if let Some(old) = known.or_else(|| stands().map(|(&old, _)| old)) {
            self.like.insert(made, old);
        }
    }

    /// Zeros of the type of a value.
    pub fn zeros(&mut self, like: ValueId, shape: Vec<i64>) -> Result<ValueId> {
        let typ = with_shape(&self.to[like].typ, shape.clone());
        let dtype = typ
            .dtype()
            .map(|dtype| ("dtype".to_string(), Arg::Dtype(dtype.clone())));
        let args = vec![ints(&shape), Arg::Float(0.)];
        let made = self.create(ops::FULL, args, dtype.into_iter().collect(), vec![typ])?[0];
        self.hold_as(made, like);
        Ok(made)
    }

    /// Has the next ops stand ahead of the kernel, or in it again.
    pub fn stand_ahead(&mut self, ahead: bool) {
        self.to
            .inserting_at_end(if ahead { self.function } else { self.body });
    }

    /// Ends the kernel with what it stores, and gives its results. The next ops stand
    /// behind it.
    pub fn end_kernel(&mut self, stored: Vec<ValueId>) -> Result<Vec<ValueId>> {
        create_ours(&mut self.to, ops::YIELD, stored, vec![])?;
        self.to.inserting_at_end(self.function);
        let kernel = create_ours(&mut self.to, ops::KERNEL, vec![], vec![self.body])?;
        Ok(self.to[kernel].results.clone())
    }

    /// Ends the module with what it returns. `dtypes` and `made_for` are those of `from`.
    pub fn finish(
        self,
        returned: Vec<ValueId>,
        dtypes: &Dtypes,
        made_for: &HashMap<String, String>,
    ) -> Result<Trial> {
        let mut module = self.to;
        create_ours(&mut module, ops::RETURN, returned, vec![])?;
        module.inserting_at_end(module.body);
        create_function(&mut module, self.function)?;
        let told = |(old, new): (ValueId, ValueId), told: &HashMap<String, String>| {
            let known = told.get(&self.from[old].name)?;
            Some((module[new].name.clone(), known.clone()))
        };
        let stands = self.stands.iter().map(|(&old, &new)| (old, new));
        let like = self.like.iter().map(|(&new, &old)| (old, new));
        let held = stands.clone().chain(like);
        Ok(Trial {
            dtypes: held.filter_map(|pair| told(pair, dtypes)).collect(),
            made_for: stands.filter_map(|pair| told(pair, made_for)).collect(),
            module,
            ..Default::default()
        })
    }
}
