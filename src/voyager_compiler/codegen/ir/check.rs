//! The checker: of an operation when it is made or changed, and of the whole
//! module after each pass.
use super::module::{fail, Arg, Module, OpId, Operation, RegionId, Result, Type, Value, ValueId};
use super::ops::{self, is_written, ArgType, Return};
use super::{print, views};
use std::collections::{HashMap, HashSet};

/// The passes a module has been through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Fused,
    Bufferized,
    Synchronized,
}

/// Checks the structure of a module, each operation in it, and what may stand
/// in it at this stage.
pub fn check(module: &Module, stage: Stage) -> Result<()> {
    module.lint()?;
    check_arrays(module, module.body, stage)?;
    for op in module.walk(module.body) {
        let operation = &module[op];
        module.check_changed(operation, operation)?;
        // A graph that a pass of Python is still rewriting may have old shapes.
        if stage != Stage::Fused {
            check_broadcast(module, op)?;
        }
        let counter: Option<ValueId> = match operation.target {
            ops::ASYNC_LOAD | ops::ASYNC_STORE => operation.arg("counter")?,
            ops::DISPATCH => operation.arg("post")?,
            _ => continue,
        };
        if stage == Stage::Synchronized && counter.is_none() {
            return module.refuse(operation, "after sync it raises a counter");
        }
    }
    Ok(())
}

/// What an elementwise op gives has the shape that its operands broadcast to, which are all
/// that a unit walks.
fn check_broadcast(module: &Module, op: OpId) -> Result<()> {
    let operation = &module[op];
    let (true, &[result]) = (module.is_pointwise(op), &operation.results[..]) else {
        return Ok(());
    };
    let mut shape: Vec<i64> = vec![];
    for value in operation.all_input_values() {
        if operation.is_table(value) {
            continue;
        }
        let own = module.shape(value);
        let more = own.len().saturating_sub(shape.len());
        shape.splice(0..0, vec![1; more]);
        let ahead = shape.len() - own.len();
        for (all, &size) in shape[ahead..].iter_mut().zip(own) {
            *all = size.max(*all);
        }
    }
    match shape == module.shape(result) {
        true => Ok(()),
        false => module.refuse(operation, &format!("its operands broadcast to {shape:?}")),
    }
}

/// Before bufferization every array is a tensor. After it, tensors stand only
/// inside a dispatch.
fn check_arrays(module: &Module, region: RegionId, stage: Stage) -> Result<()> {
    for &op in &module[region].operations {
        let operation = &module[op];
        let mut values = operation.results.clone();
        if operation.target != ops::DISPATCH {
            for &inner in &operation.regions {
                values.extend(&module[inner].arguments);
                check_arrays(module, inner, stage)?;
            }
        }
        for value in values {
            let rule = match (stage, &module[value].typ) {
                (Stage::Fused, Type::Memref { .. }) => "before bufferization there are no memrefs",
                (Stage::Bufferized | Stage::Synchronized, Type::Tensor { .. }) => {
                    "after bufferization there are no tensors outside a dispatch"
                }
                _ => continue,
            };
            return module.refuse(operation, &format!("{rule}: %{}", module[value].name));
        }
    }
    Ok(())
}

impl Module {
    /// Checks an operation that is about to be made. Returns the types of its
    /// results: for an op of PyTorch those `given`.
    pub(super) fn check_new(&self, operation: &Operation, given: Vec<Type>) -> Result<Vec<Type>> {
        if operation.all_input_values().iter().any(|&v| !self.has(v)) {
            let (name, target) = (&operation.name, operation.target);
            return fail(format!("%{name} = {target}: it reads an erased value"));
        }
        let parents = std::iter::successors(Some(operation.parent), |&region| {
            Some(self[self[region].parent?].parent)
        });
        let around: Vec<_> = parents.collect();
        if operation
            .regions
            .iter()
            .any(|r| self[*r].parent.is_some() || around.contains(r))
        {
            return self.refuse(operation, "its region belongs to another operation");
        }
        let types = self.result_types(operation, given);
        types.or_else(|why| self.refuse(operation, &why.reason))
    }

    /// Checks `changed`, which is `old` with other arguments. The types of its
    /// results must stay as they are.
    pub(super) fn check_changed(&self, changed: &Operation, old: &Operation) -> Result<()> {
        let types = |values: &[ValueId]| -> Vec<Type> {
            values.iter().map(|&v| self[v].typ.clone()).collect()
        };
        let given = match changed.target.schema().rule {
            Some(_) => vec![],
            None => types(&self.returned_values(old)?),
        };
        match self.result_types(changed, given) {
            Ok(results) if results == types(&old.results) => Ok(()),
            Ok(_) => self.refuse(changed, "its results would have other types"),
            Err(why) => self.refuse(changed, &why.reason),
        }
    }

    /// Checks an operation by its schema and its rule. Returns the types of its
    /// results.
    fn result_types(&self, operation: &Operation, given: Vec<Type>) -> Result<Vec<Type>> {
        self.check_arguments(operation)?;
        let schema = operation.target.schema();
        if !schema.regions.contains(&operation.regions.len()) {
            return fail(format!("it has {} regions", operation.regions.len()));
        }
        if let Some(rule) = schema.rule {
            return match given.is_empty() {
                true => rule(self, operation),
                false => fail("it computes the types of its results"),
            };
        }
        let mut returns: Vec<_> = schema.returns.iter().collect();
        if let [Return {
            typ: ArgType::List(_),
            ..
        }] = returns[..]
        {
            // A split gives as many as it is asked for.
            returns = vec![returns[0]; given.len()];
        }
        if returns.len() != given.len() {
            let (has, given) = (returns.len(), given.len());
            return fail(format!("it has {has} results, but is given {given} types"));
        }
        let mut types = vec![];
        for (typ, returned) in given.into_iter().zip(returns) {
            let is_array = !matches!(typ, Type::Index | Type::Bool);
            let has_array = matches!(returned.typ, ArgType::Tensor | ArgType::List(_));
            if is_array != has_array {
                return fail(format!("it gives {}, not {typ}", returned.typ));
            }
            if returned.alias.is_none() && typ != typ.as_tensor() {
                return fail("only a view gives a memref, any other op writes into its out");
            }
            if !is_written(&returned.alias) {
                if returned.alias.is_some() {
                    views::check(self, operation, &typ)?;
                }
                types.push(typ);
                continue;
            }
            // What it writes is no new value, but must have room for it.
            let place = &self[written_value(operation, returned)?].typ;
            if place.as_tensor() != typ.as_tensor() {
                return fail(format!("it writes {typ} into {place}"));
            }
        }
        Ok(types)
    }

    fn check_arguments(&self, operation: &Operation) -> Result<()> {
        let arguments = &operation.target.schema().arguments;
        let by_place = arguments.iter().filter(|a| !a.kwarg_only).count();
        if operation.args.len() > by_place {
            return fail(format!("it has {by_place} arguments by place"));
        }
        let mut names = operation.kwargs.keys();
        if let Some(name) = names.find(|name| !arguments.iter().any(|a| a.name == **name)) {
            return fail(format!("it has no argument {name}"));
        }
        for (i, argument) in arguments.iter().enumerate() {
            let (name, typ) = (&argument.name, &argument.typ);
            let arg = match (operation.args.get(i), operation.kwargs.get(name)) {
                (Some(_), Some(_)) => return fail(format!("argument {name} is given twice")),
                (Some(arg), _) | (_, Some(arg)) => arg,
                _ if argument.default.is_some() => continue,
                _ => return fail(format!("argument {name} is missing")),
            };
            if !self.fits(arg, typ) {
                let given = print::typed(self, arg);
                return fail(format!("argument {name} is {typ}, not {given}"));
            }
            if let Some(check) = argument.check {
                check(self, operation)?;
            }
        }
        Ok(())
    }

    /// Whether `arg` can be given for an argument of this type.
    fn fits(&self, arg: &Arg, typ: &ArgType) -> bool {
        use ArgType::*;
        match (typ, arg) {
            (Optional(_), Arg::None) => true,
            (Optional(typ), arg) => self.fits(arg, typ),
            (List(typ), Arg::List(items)) => items.iter().all(|item| self.fits(item, typ)),
            (Tuple(types), Arg::List(items)) => {
                let mut pairs = items.iter().zip(types);
                items.len() == types.len() && pairs.all(|(item, typ)| self.fits(item, typ))
            }
            (typ, Arg::Value(value)) => match self[*value].typ {
                Type::Tensor { .. } | Type::Memref { .. } => matches!(typ, Tensor | Any),
                Type::Index => matches!(typ, SymInt | Scalar | Any),
                Type::Bool => matches!(typ, SymBool | Scalar | Any),
            },
            (typ, Arg::Int(_)) => matches!(typ, Int | SymInt | Float | Scalar | Any),
            (typ, Arg::Bool(_)) => matches!(typ, Bool | SymBool | Scalar | Any),
            (typ, Arg::Float(_)) => matches!(typ, Float | Scalar),
            (typ, Arg::Str(_)) => matches!(typ, Str | Layout | Device | MemoryFormat),
            (typ, Arg::Dtype(_)) => matches!(typ, ScalarType),
            _ => false,
        }
    }

    /// A value for each that PyTorch returns: a result, or for `Tensor(a!)` the
    /// argument the op writes.
    pub fn returned_values(&self, operation: &Operation) -> Result<Vec<ValueId>> {
        let mut results = operation.results.iter().copied();
        let mut values = vec![];
        for returned in &operation.target.schema().returns {
            match is_written(&returned.alias) {
                true => values.push(written_value(operation, returned)?),
                false => values.extend(results.next()),
            }
        }
        values.extend(results);
        Ok(values)
    }

    /// FX's `Graph.lint`: values are defined before they are used and read only
    /// inside their region, names are unique, `users` are right, and each
    /// region ends as it must.
    pub fn lint(&self) -> Result<()> {
        let mut lint = Lint {
            module: self,
            names: HashSet::new(),
            defined: vec![],
            visible: HashSet::new(),
            users: HashMap::new(),
        };
        lint.region(self.body)?;
        if self[self.body].operations.len() != 1 {
            return fail("a module holds one operation, its func.func");
        }
        for value in lint.defined {
            let readers = lint.users.remove(&value).unwrap_or_default();
            let Value { name, users, .. } = &self[value];
            let listed = |users: &[OpId]| {
                let mut names: Vec<_> = users.iter().map(|&op| &*self[op].name).collect();
                names.sort();
                names.join(", ")
            };
            if listed(users) != listed(&readers) {
                let (users, readers) = (listed(users), listed(&readers));
                return fail(format!(
                    "%{name}: its users are ({users}), but ({readers}) read it"
                ));
            }
        }
        Ok(())
    }

    /// An error that names the operation by its text.
    pub(super) fn refuse<T>(&self, operation: &Operation, rule: &str) -> Result<T> {
        fail(format!("{}: {rule}", print::line(self, operation)))
    }
}

/// The argument that `returned`, a `Tensor(a!)`, is.
fn written_value(operation: &Operation, returned: &Return) -> Result<ValueId> {
    let mut arguments = operation.target.schema().arguments.iter();
    match arguments.find(|a| a.alias == returned.alias) {
        Some(argument) => operation.arg(&argument.name),
        None => fail("it returns what it is not given"),
    }
}

/// One walk over a module, in the order it runs.
struct Lint<'a> {
    module: &'a Module,
    names: HashSet<&'a str>,
    /// Every value met so far.
    defined: Vec<ValueId>,
    /// Those of this region and the ones around it.
    visible: HashSet<ValueId>,
    users: HashMap<ValueId, Vec<OpId>>,
}

impl<'a> Lint<'a> {
    fn region(&mut self, id: RegionId) -> Result<()> {
        let module = self.module;
        let region = &module[id];
        let mut inside = region.arguments.clone();
        self.define(&region.arguments)?;
        for (i, &op) in region.operations.iter().enumerate() {
            let operation = &module[op];
            for value in operation.all_input_values() {
                if !self.visible.contains(&value) {
                    let when = match self.defined.contains(&value) {
                        true => "outside its region",
                        false => "before it is defined",
                    };
                    let name = &module[value].name;
                    return module.refuse(operation, &format!("%{name} is used {when}"));
                }
                self.users.entry(value).or_default().push(op);
            }
            let ends = matches!(operation.target, ops::RETURN | ops::YIELD | ops::SCF_YIELD);
            let is_last = i + 1 == region.operations.len() && id != module.body;
            if ends != is_last {
                return module.refuse(operation, "a yield or return ends a region, nothing else");
            }
            if (operation.target == ops::FUNC) != (id == module.body) {
                return module.refuse(operation, "func.func stands in the module, nothing else");
            }
            for &inner in &operation.regions {
                self.region(inner)?;
            }
            // A single result has its operation's name.
            if operation.results.len() != 1 {
                self.name(&operation.name)?;
            }
            self.define(&operation.results)?;
            inside.extend(&operation.results);
        }
        for value in inside {
            self.visible.remove(&value);
        }
        Ok(())
    }

    fn define(&mut self, values: &[ValueId]) -> Result<()> {
        for &value in values {
            self.name(&self.module[value].name)?;
            self.defined.push(value);
            self.visible.insert(value);
        }
        Ok(())
    }

    fn name(&mut self, name: &'a str) -> Result<()> {
        match self.names.insert(name) {
            true => Ok(()),
            false => fail(format!("%{name}: two have this name")),
        }
    }
}
