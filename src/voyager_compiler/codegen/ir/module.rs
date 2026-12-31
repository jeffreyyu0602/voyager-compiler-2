//! The structure of the IR, and the functions that edit it.
//!
//! | Here | In FX | In MLIR |
//! |---|---|---|
//! | [`Module`] | `GraphModule` | `builtin.module` |
//! | [`Operation`] | `Node` | operation |
//! | [`Region`] | `Graph` | region with one block |
//! | [`Value`] | `Node`, where it is an argument | value |
//!
//! Unlike an FX node, an operation can have several results, and can hold
//! regions, whose operations may read the values around them.
//!
//! Anyone can read a module: `module[op].target`, `module[value].users`. Only
//! the functions below change it. They have FX's names, check what they make,
//! and keep `users` right.
use super::ops::{self, Read, Target};
use super::print;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Index;

/// The model's function, and the types of what it reads with `get_attr`.
#[derive(Clone, Debug)]
pub struct Module {
    /// Holds one operation, the `func.func`.
    pub body: RegionId,
    /// Each at its id; None once it is erased.
    operations: Vec<Option<Operation>>,
    regions: Vec<Region>,
    values: Vec<Option<Value>>,
    /// The parameters and buffers of the model, among them the scales, code
    /// tables and caches, by their path.
    parameters: IndexMap<String, Parameter>,
    /// Every name given so far.
    names: HashSet<String>,
    /// By name, the last number put behind it.
    numbers: HashMap<String, usize>,
    /// Names that nobody gets until they are claimed.
    reserved: HashSet<String>,
    insert_point: InsertPoint,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    pub typ: Type,
    /// What it holds, where the module says so: that of a `memref.global` with an
    /// initial value.
    pub contents: Option<Contents>,
    /// Whether a program of its set writes it: it is no constant then.
    pub is_state: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Contents {
    /// It counts up from this number one by one.
    CountsFrom(i64),
    /// Every element is this number.
    Fill(f64),
    /// The first of its few elements that is 0: in a table of codes, the code of 0.
    ZeroAt(i64),
    /// Of the mask of a flash attention: every element is a finite number.
    Finite,
    /// Tiles of a mask, `[tiles, .., rows, keys]`, in which a row sees the keys
    /// up to its own. The last row of the first tile sees `more_keys` keys, and
    /// that of each other one so many more than the tile before. The elements of
    /// the keys it sees are 0, the others `hidden`. Swapped, a tile is `[keys, rows]`.
    CausalMask {
        hidden: f64,
        more_keys: i64,
        is_swapped: bool,
    },
}

#[derive(Clone, Debug)]
pub struct Operation {
    /// Unique in the module. A single result has the same name; several are
    /// `name#0`, `name#1`.
    pub name: String,
    pub target: Target,
    pub args: Vec<Arg>,
    pub kwargs: IndexMap<String, Arg>,
    pub regions: Vec<RegionId>,
    pub results: Vec<ValueId>,
    /// The region it is in.
    pub parent: RegionId,
}

/// Operations that run one after the other. The last one, a `yield` or
/// `return`, tells what the region gives.
#[derive(Clone, Debug, Default)]
pub struct Region {
    /// What it is given each time it runs.
    pub arguments: Vec<ValueId>,
    pub operations: Vec<OpId>,
    /// The operation it belongs to; None for the module's own, and until its
    /// operation is made.
    pub parent: Option<OpId>,
}

/// A result of an operation, or an argument of a region.
#[derive(Clone, Debug)]
pub struct Value {
    pub name: String,
    pub typ: Type,
    pub source: Source,
    /// The operations that have it among their arguments, each once.
    pub users: Vec<OpId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Result(OpId),
    Argument(RegionId),
}

/// An argument of an operation, as in FX: a value, a constant, or a list.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    Value(ValueId),
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// Also a memory format, a layout or a device, by its name.
    Str(String),
    Dtype(Dtype),
    List(Vec<Arg>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    /// An array without a place in memory.
    Tensor { shape: Vec<i64>, dtype: Dtype },
    /// A reference to a buffer, or to a part of one.
    Memref {
        shape: Vec<i64>,
        dtype: Dtype,
        space: Space,
        /// Where the elements of a part lie; None for a whole buffer.
        layout: Option<Layout>,
    },
    /// A number the CPU computes, such as a loop's step or an offset.
    Index,
    /// A condition the CPU computes.
    Bool,
}

/// The dtype the chip stores, by name: `bfloat16`, `int8`, `fp8_e4m3`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dtype(pub String);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Space {
    Dram,
    Scratchpad,
    /// Of a counter.
    Register,
    /// Of a scale or code table that a unit is set up with. It has no address.
    Immediate,
    /// One of a backend's `Dialect`, by its name there.
    Own(&'static str),
}

/// In elements of the buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub strides: Vec<i64>,
    /// None if it is computed while the program runs.
    pub offset: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OpId(u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegionId(u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(u32);

/// Tables by id. An id is a number that this compiler counts up, so a product spreads it as
/// well as a hash does that has to stand up to chosen keys, in a fraction of the time.
pub type IdMap<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;
pub type IdSet<K> = HashSet<K, BuildHasherDefault<IdHasher>>;

#[derive(Clone, Copy, Default)]
pub struct IdHasher(u64);

impl Hasher for IdHasher {
    fn write_u64(&mut self, id: u64) {
        /// 2^64 over the golden ratio, as Knuth has it.
        const SPREAD: u64 = 0x9E37_79B9_7F4A_7C15;
        let mixed = (self.0.rotate_left(5) ^ id).wrapping_mul(SPREAD);
        // A table takes its place from the lowest bits, where a product mixes least.
        self.0 = mixed ^ mixed >> 32;
    }
    fn write_u32(&mut self, id: u32) {
        self.write_u64(id.into());
    }
    fn write_usize(&mut self, id: usize) {
        self.write_u64(id as u64);
    }
    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..part.len()].copy_from_slice(part);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

impl OpId {
    /// Its place in a table with an entry for each operation.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}
impl ValueId {
    /// Its place in a table with an entry for each value.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Where `create_node` puts an operation.
#[derive(Clone, Copy, Debug)]
pub enum InsertPoint {
    Before(OpId),
    AtEnd(RegionId),
}

/// Names the operation and the rule it breaks.
#[derive(Clone, Debug)]
pub struct Error {
    pub reason: String,
    /// The kernel that cannot be written, if it is one.
    pub kernel: Option<String>,
}

impl Error {
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            kernel: None,
        }
    }
    /// The same of a kernel, unless it names one already.
    pub fn of_kernel(self, name: &str) -> Self {
        match self.kernel {
            Some(_) => self,
            None => Self {
                reason: format!("{name}: {}", self.reason),
                kernel: Some(name.to_string()),
            },
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

impl Default for Module {
    /// An empty module.
    fn default() -> Self {
        let body = RegionId(0);
        Self {
            body,
            operations: vec![],
            regions: vec![Region::default()],
            values: vec![],
            parameters: IndexMap::new(),
            names: HashSet::new(),
            numbers: HashMap::new(),
            reserved: HashSet::new(),
            insert_point: InsertPoint::AtEnd(body),
        }
    }
}

/// Making operations.
impl Module {
    /// Makes an operation at the insert point.
    ///
    /// * `regions`: from `create_region`, filled before.
    /// * `types`: of the results of a PyTorch op: those the graph has, or for a
    ///   tile the same dtypes with the tile's shapes. An op of ours computes
    ///   them and is given none.
    /// * `name`: a number is put behind it if it is taken.
    pub fn create_node(
        &mut self,
        target: Target,
        args: Vec<Arg>,
        kwargs: IndexMap<String, Arg>,
        regions: Vec<RegionId>,
        types: Vec<Type>,
        name: &str,
    ) -> Result<OpId> {
        let (parent, place) = match self.insert_point {
            InsertPoint::AtEnd(region) => (region, self[region].operations.len()),
            InsertPoint::Before(op) => (self[op].parent, self.place_of(op)),
        };
        let mut operation = Operation {
            name: name.to_string(),
            target,
            args,
            kwargs,
            regions,
            results: vec![],
            parent,
        };
        let types = self.check_new(&operation, types)?;

        let id = OpId(self.operations.len() as u32);
        operation.name = self.create_name(name);
        let single = types.len() == 1;
        for (i, typ) in types.into_iter().enumerate() {
            let mut name = operation.name.clone();
            if !single {
                name += &format!("#{i}");
            }
            let result = self.create_value(name, typ, Source::Result(id));
            operation.results.push(result);
        }
        for &region in &operation.regions {
            self.region_mut(region).parent = Some(id);
        }
        self.add_user(id, &operation);
        self.operations.push(Some(operation));
        self.region_mut(parent).operations.insert(place, id);
        Ok(id)
    }

    /// Makes an empty region with these arguments. The operation that has it is
    /// made once it is filled.
    pub fn create_region(&mut self, arguments: Vec<(&str, Type)>) -> RegionId {
        let id = RegionId(self.regions.len() as u32);
        self.regions.push(Region::default());
        for (name, typ) in arguments {
            let name = self.create_name(name);
            let argument = self.create_value(name, typ, Source::Argument(id));
            self.region_mut(id).arguments.push(argument);
        }
        id
    }

    /// Has a region be given one more value each time it runs. The operation that
    /// has the region is made anew then, with `replace_node`.
    pub fn add_argument(&mut self, region: RegionId, name: &str, typ: Type) -> ValueId {
        let name = self.create_name(name);
        let argument = self.create_value(name, typ, Source::Argument(region));
        self.region_mut(region).arguments.push(argument);
        argument
    }

    /// Adds a parameter or buffer for `get_attr` to read.
    pub fn add_parameter(
        &mut self,
        path: &str,
        typ: Type,
        contents: Option<Contents>,
    ) -> Result<()> {
        let parameter = Parameter {
            typ,
            contents,
            is_state: false,
        };
        self.keep_parameter(path, parameter)
    }

    /// Adds one with all that is known of it.
    pub fn keep_parameter(&mut self, path: &str, parameter: Parameter) -> Result<()> {
        match self.parameters.insert(path.to_string(), parameter.clone()) {
            Some(other) if other != parameter => {
                let (typ, other) = (parameter.typ, other.typ);
                fail(format!(
                    "parameter {path} is {other} and {typ}, or holds two things"
                ))
            }
            _ => Ok(()),
        }
    }

    /// Keeps a name for an operation to come: nobody gets it until it is claimed.
    pub fn reserve_name(&mut self, name: &str) {
        self.reserved.insert(name.to_string());
    }

    /// Has the next one that asks for a reserved name get it.
    pub fn claim_name(&mut self, name: &str) {
        self.reserved.remove(name);
    }

    /// Whether nobody has this name or keeps it.
    pub fn is_free_name(&self, name: &str) -> bool {
        !self.names.contains(name) && !self.reserved.contains(name)
    }

    /// Has `create_node` put operations right before `op`, in order, until
    /// another point is set. Returns the point so far, for `inserting_at`.
    pub fn inserting_before(&mut self, op: OpId) -> InsertPoint {
        self.inserting_at(InsertPoint::Before(op))
    }

    /// The same, right behind `op`.
    pub fn inserting_after(&mut self, op: OpId) -> InsertPoint {
        let region = self[op].parent;
        self.inserting_at(match self[region].operations.get(self.place_of(op) + 1) {
            Some(&next) => InsertPoint::Before(next),
            None => InsertPoint::AtEnd(region),
        })
    }

    /// The same, at the end of `region`.
    pub fn inserting_at_end(&mut self, region: RegionId) -> InsertPoint {
        self.inserting_at(InsertPoint::AtEnd(region))
    }

    pub fn inserting_at(&mut self, point: InsertPoint) -> InsertPoint {
        std::mem::replace(&mut self.insert_point, point)
    }
}

/// Editing them.
impl Module {
    /// Has every user of `old` read `new`, which must have the same type.
    /// Returns these users.
    pub fn replace_all_uses_with(&mut self, old: ValueId, new: ValueId) -> Result<Vec<OpId>> {
        let users = self[old].users.clone();
        for &user in &users {
            self.replace_input_with(user, old, Arg::Value(new))?;
        }
        Ok(users)
    }

    /// Has `op` read `new`, a value or a number, wherever it reads `old`, of the
    /// same type.
    pub fn replace_input_with(&mut self, op: OpId, old: ValueId, new: Arg) -> Result<()> {
        let typ = &self.types_of([&new])[0];
        if self[old].typ != *typ {
            let old = print::typed(self, &Arg::Value(old));
            let new = print::typed(self, &new);
            let rule = format!("a value stands for one of its type, not {new} for {old}");
            return self.refuse(&self[op], &rule);
        }
        let mut changed = self[op].clone();
        for arg in changed.args.iter_mut().chain(changed.kwargs.values_mut()) {
            arg.replace(old, &new);
        }
        self.set_arguments(op, changed)
    }

    /// Gives `op` another argument `name`. Its results must keep their types.
    pub fn update_arg(&mut self, op: OpId, name: &str, arg: Arg) -> Result<()> {
        let mut changed = self[op].clone();
        let place = changed.target.schema().position(name);
        match place.and_then(|i| changed.args.get_mut(i)) {
            Some(given) => *given = arg,
            None => drop(changed.kwargs.insert(name.to_string(), arg)),
        }
        self.set_arguments(op, changed)
    }

    /// Makes `op` anew in its place, with these arguments and regions, among them
    /// its own: for a loop or a condition whose regions now give more or less.
    /// Result `i` of the new one stands for result `stands_for[i]` of `op`, which
    /// is erased.
    pub fn replace_node(
        &mut self,
        op: OpId,
        args: Vec<Arg>,
        regions: Vec<RegionId>,
        stands_for: &[usize],
    ) -> Result<OpId> {
        let old = self[op].clone();
        for &region in &old.regions {
            self.region_mut(region).parent = None;
        }
        // The new one takes over the name.
        self.names.remove(&old.name);
        let point = self.inserting_before(op);
        let made = self.create_node(
            old.target,
            args,
            old.kwargs.clone(),
            regions,
            vec![],
            &old.name,
        );
        self.inserting_at(point);
        let new = made?;
        for (&place, new) in stands_for.iter().zip(self[new].results.clone()) {
            self.replace_all_uses_with(old.results[place], new)?;
        }
        // Its regions are those of the new one.
        let old = self.operations[op.0 as usize].as_mut().expect(ERASED);
        old.regions.clear();
        self.erase_node(op)?;
        Ok(new)
    }

    /// Moves `op` right before `next`, in its region or another. As FX's
    /// `next.prepend(op)`.
    pub fn prepend(&mut self, next: OpId, op: OpId) -> Result<()> {
        let around = |&op: &OpId| self[self[op].parent].parent;
        if std::iter::successors(Some(next), around).any(|outer| outer == op) {
            return self.refuse(&self[op], "it cannot be moved into itself");
        }
        let (from, place) = (self[op].parent, self.place_of(op));
        self.region_mut(from).operations.remove(place);
        let (to, place) = (self[next].parent, self.place_of(next));
        self.region_mut(to).operations.insert(place, op);
        let moved = self.operations[op.0 as usize].as_mut();
        moved.expect(ERASED).parent = to;
        Ok(())
    }

    /// Has a region be given a value less. An error while anything reads it. The
    /// operation that has the region is made anew then, with `replace_node`.
    pub fn erase_argument(&mut self, region: RegionId, place: usize) -> Result<()> {
        let argument = self[region].arguments[place];
        let Value { name, users, .. } = &self[argument];
        if let Some(&user) = users.first() {
            let rule = format!("it reads %{name}, which is to be erased");
            return self.refuse(&self[user], &rule);
        }
        self.region_mut(region).arguments.remove(place);
        self.values[argument.0 as usize] = None;
        Ok(())
    }

    /// Erases an operation and all inside it. An error while anything reads its
    /// results.
    pub fn erase_node(&mut self, op: OpId) -> Result<()> {
        let operation = self[op].clone();
        for &result in &operation.results {
            let Value { name, users, .. } = &self[result];
            if let Some(&user) = users.first() {
                let user = print::line(self, &self[user]);
                let rule = format!("it is not erased while %{name} is read: {user}");
                return self.refuse(&operation, &rule);
            }
        }
        for &region in &operation.regions {
            // The last one first: it may read those before it.
            for inner in self[region].operations.clone().into_iter().rev() {
                self.erase_node(inner)?;
            }
            for argument in self[region].arguments.clone() {
                self.values[argument.0 as usize] = None;
            }
        }
        self.remove_user(op, &operation);
        for &result in &operation.results {
            self.values[result.0 as usize] = None;
        }
        let place = self.place_of(op);
        self.region_mut(operation.parent).operations.remove(place);
        self.operations[op.0 as usize] = None;
        Ok(())
    }

    /// Erases every operation that only gives results nobody reads. Returns
    /// whether there was one.
    pub fn eliminate_dead_code(&mut self) -> Result<bool> {
        self.lint()?;
        let mut changed = false;
        // The last one first, so that what only it read is dead too. One that
        // holds others comes behind them.
        for op in self.walk(self.body).into_iter().rev() {
            let unread = |&v: &ValueId| self[v].users.is_empty();
            if !self.is_impure(op) && self[op].results.iter().all(unread) {
                self.erase_node(op)?;
                changed = true;
            }
        }
        Ok(changed)
    }
}

/// Reading them.
impl Module {
    pub fn parameters(&self) -> &IndexMap<String, Parameter> {
        &self.parameters
    }

    /// Every operation in `region`, each ahead of those inside it.
    pub fn walk(&self, region: RegionId) -> Vec<OpId> {
        let mut found = vec![];
        for &op in &self[region].operations {
            found.push(op);
            let inside = self[op].regions.iter();
            found.extend(inside.flat_map(|&region| self.walk(region)));
        }
        found
    }

    /// As FX's `Node.is_impure`: whether `op` does more than give results. It
    /// has none, writes into an argument, takes random numbers, which shifts
    /// the later ones, or holds an operation that does.
    pub fn is_impure(&self, op: OpId) -> bool {
        let operation = &self[op];
        let schema = operation.target.schema();
        operation.results.is_empty()
            || schema.writes()
            || schema.is_random
            || operation.regions.iter().any(|&region| {
                let inside = self[region].operations.split_last();
                inside.is_some_and(|(_end, inside)| inside.iter().any(|&op| self.is_impure(op)))
            })
    }

    /// The operation whose result `value` is; None for what a region is given.
    pub fn maker(&self, value: ValueId) -> Option<OpId> {
        match self[value].source {
            Source::Result(op) => Some(op),
            Source::Argument(_) => None,
        }
    }

    pub fn shape(&self, value: ValueId) -> &[i64] {
        self[value].typ.shape()
    }

    /// Whether `op` computes each element of its result from those at the same
    /// place of its operands, as a cast, a `quantize` and a `dequantize` do.
    pub fn is_pointwise(&self, op: OpId) -> bool {
        let target = self[op].target;
        target == ops::CAST || target.schema().is_elementwise
    }

    /// What is known of the elements of a value that `get_attr` reads.
    pub fn contents(&self, value: ValueId) -> Option<Contents> {
        let read = self.maker(value).map(|op| &self[op])?;
        match &read.args[..] {
            [Arg::Str(path)] if read.target == ops::GET_ATTR => self.parameters[path].contents,
            _ => None,
        }
    }

    /// Whether `op` holds `value` in its instruction: a table of its unit, or a
    /// value of one element.
    pub fn is_constant(&self, op: OpId, value: ValueId) -> bool {
        let is_one = self.shape(value).iter().product::<i64>() == 1;
        is_one || self[op].is_table(value)
    }

    /// Whether `op` is there, and not erased.
    pub fn has_op(&self, op: OpId) -> bool {
        matches!(self.operations.get(op.0 as usize), Some(Some(_)))
    }

    /// Whether `value` is there, and not erased.
    pub fn has(&self, value: ValueId) -> bool {
        matches!(self.values.get(value.0 as usize), Some(Some(_)))
    }

    /// The types of all values.
    pub fn types(&self) -> impl Iterator<Item = &Type> {
        self.values.iter().flatten().map(|value| &value.typ)
    }

    /// The types of values and numbers, as an op with regions compares them.
    pub fn types_of<'a>(&self, args: impl IntoIterator<Item = &'a Arg>) -> Vec<Type> {
        let types = args.into_iter().map(|arg| match arg {
            Arg::Value(value) => self[*value].typ.clone(),
            Arg::Bool(_) => Type::Bool,
            _ => Type::Index,
        });
        types.collect()
    }
}

/// What keeps the parts in agreement.
impl Module {
    /// Puts `changed`, which is `op` with other arguments, in its place.
    fn set_arguments(&mut self, op: OpId, changed: Operation) -> Result<()> {
        let old = self[op].clone();
        self.check_changed(&changed, &old)?;
        self.remove_user(op, &old);
        self.add_user(op, &changed);
        self.operations[op.0 as usize] = Some(changed);
        Ok(())
    }

    fn add_user(&mut self, op: OpId, operation: &Operation) {
        for value in operation.all_input_values() {
            self.value_mut(value).users.push(op);
        }
    }

    fn remove_user(&mut self, op: OpId, operation: &Operation) {
        for value in operation.all_input_values() {
            self.value_mut(value).users.retain(|&user| user != op);
        }
    }

    fn create_value(&mut self, name: String, typ: Type, source: Source) -> ValueId {
        self.values.push(Some(Value {
            name,
            typ,
            source,
            users: vec![],
        }));
        ValueId(self.values.len() as u32 - 1)
    }

    /// `candidate`, or with a number behind it if it is taken.
    fn create_name(&mut self, candidate: &str) -> String {
        let mut name = candidate.to_string();
        let mut number = self.numbers.get(candidate).copied().unwrap_or(0);
        while !self.is_free_name(&name) {
            number += 1;
            name = format!("{candidate}_{number}");
        }
        self.numbers.insert(candidate.to_string(), number);
        self.names.insert(name.clone());
        name
    }

    fn place_of(&self, op: OpId) -> usize {
        let mut siblings = self[self[op].parent].operations.iter();
        let place = siblings.position(|&sibling| sibling == op);
        place.expect("an operation is in its region")
    }

    fn region_mut(&mut self, region: RegionId) -> &mut Region {
        &mut self.regions[region.0 as usize]
    }

    fn value_mut(&mut self, value: ValueId) -> &mut Value {
        self.values[value.0 as usize].as_mut().expect(ERASED)
    }
}

const ERASED: &str = "it has been erased";

impl Index<OpId> for Module {
    type Output = Operation;
    fn index(&self, op: OpId) -> &Operation {
        self.operations[op.0 as usize].as_ref().expect(ERASED)
    }
}
impl Index<RegionId> for Module {
    type Output = Region;
    fn index(&self, region: RegionId) -> &Region {
        &self.regions[region.0 as usize]
    }
}
impl Index<ValueId> for Module {
    type Output = Value;
    fn index(&self, value: ValueId) -> &Value {
        self.values[value.0 as usize].as_ref().expect(ERASED)
    }
}

impl Operation {
    /// The argument `name`, or its default: `let dim: i64 = op.arg("dim")?`. An
    /// error if the op's schema has no such argument, or has it with another
    /// type than the one asked for.
    pub fn arg<'a, T: Read<'a>>(&'a self, name: &str) -> Result<T> {
        let schema = self.target.schema();
        let Some(place) = schema.position(name) else {
            return fail(format!("{} has no argument {name}", self.target));
        };
        let argument = &schema.arguments[place];
        let given = self.args.get(place).or_else(|| self.kwargs.get(name));
        let read = match given.or(argument.default.as_ref()) {
            Some(arg) => T::read(&argument.typ, arg),
            None => fail("it is missing"),
        };
        read.map_err(|why| Error::new(format!("argument {name} of {}: {why}", self.target)))
    }

    /// Whether an argument that names a table of a unit, or one of which rows are gathered,
    /// has this value.
    pub fn is_table(&self, value: ValueId) -> bool {
        if ops::GATHERS.contains(&self.target) {
            return self.all_input_values().first() == Some(&value);
        }
        let given = self.named_values().into_iter();
        given
            .filter(|&(_, given)| given == value)
            .any(|(name, _)| ops::is_table(name))
    }

    /// Every value among its arguments with the name of the argument, in order,
    /// one that is given twice too.
    pub fn named_values(&self) -> Vec<(&str, ValueId)> {
        let arguments = self.target.schema().arguments.iter();
        let by_place = arguments.map(|argument| &*argument.name).zip(&self.args);
        let by_name = self.kwargs.iter().map(|(name, arg)| (&**name, arg));
        let mut named = vec![];
        for (name, arg) in by_place.chain(by_name) {
            match arg {
                Arg::Value(value) => named.push((name, *value)),
                Arg::List(items) => named.extend(items.iter().filter_map(|item| match item {
                    Arg::Value(value) => Some((name, *value)),
                    _ => None,
                })),
                _ => {}
            }
        }
        named
    }

    /// The values among its arguments, each once.
    pub fn all_input_values(&self) -> Vec<ValueId> {
        let mut values = vec![];
        for arg in self.args.iter().chain(self.kwargs.values()) {
            arg.collect_values(&mut values);
        }
        values
    }
}

impl Arg {
    /// The values in it, each once.
    pub fn values(&self) -> Vec<ValueId> {
        let mut values = vec![];
        self.collect_values(&mut values);
        values
    }

    fn collect_values(&self, values: &mut Vec<ValueId>) {
        match self {
            Arg::Value(value) if !values.contains(value) => values.push(*value),
            Arg::List(items) => items.iter().for_each(|arg| arg.collect_values(values)),
            _ => {}
        }
    }

    /// The same with what `stands` gives in the place of each value.
    pub fn with(&self, stands: &impl Fn(ValueId) -> Arg) -> Self {
        match self {
            Arg::Value(value) => stands(*value),
            Arg::List(items) => Arg::List(items.iter().map(|arg| arg.with(stands)).collect()),
            other => other.clone(),
        }
    }

    /// Has `new` stand wherever `old` does.
    pub fn replace(&mut self, old: ValueId, new: &Arg) {
        match self {
            Arg::Value(value) if *value == old => *self = new.clone(),
            Arg::List(items) => items.iter_mut().for_each(|arg| arg.replace(old, new)),
            _ => {}
        }
    }
}

impl Type {
    /// The dims of an array; none for a number.
    pub fn shape(&self) -> &[i64] {
        match self {
            Self::Tensor { shape, .. } | Self::Memref { shape, .. } => shape,
            Self::Index | Self::Bool => &[],
        }
    }

    /// The dtype of an array's elements as the chip stores them.
    pub fn dtype(&self) -> Option<&Dtype> {
        match self {
            Self::Tensor { dtype, .. } | Self::Memref { dtype, .. } => Some(dtype),
            Self::Index | Self::Bool => None,
        }
    }

    /// The memory it lies in; None for what is no memref.
    pub fn space(&self) -> Option<Space> {
        match self {
            Self::Memref { space, .. } => Some(*space),
            _ => None,
        }
    }

    /// What a memref refers to, without its place.
    pub fn as_tensor(&self) -> Self {
        match self.clone() {
            Self::Memref { shape, dtype, .. } => Self::Tensor { shape, dtype },
            other => other,
        }
    }
}

pub fn fail<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::new(why))
}
