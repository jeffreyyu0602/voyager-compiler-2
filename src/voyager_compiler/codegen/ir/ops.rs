//! The list of ops the IR accepts, each with its schema. Nothing else can be
//! made.
//!
//! Python hands over PyTorch's part once ([`load`]): the ATen ops of
//! `codegen/aten_classifier.py` and our `quantized_ops`, with the schemas
//! PyTorch has. Ours are written below in the same notation and read by the
//! same parser.
use super::module::{fail, Arg, Dtype, Error, Result, ValueId};
use super::rules::{self, Rule};
use indexmap::IndexMap;
use std::collections::HashMap;
use std::fmt;
use std::sync::OnceLock;

/// An op, by its place in the list. [`Target::find`] and the constants below are
/// the only ways to one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Target(u16);

/// The names by which code tells ops apart: `op.target == ops::KERNEL`. A
/// constant that is not here does not compile, and [`load`] refuses one that is
/// not on the list, so no misspelled name goes unnoticed. A macro, because a
/// constant that is named but not checked would be a hole. They come first in the
/// list, in this order.
macro_rules! targets {
    ($($constant:ident = $name:literal;)*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        enum Place { $($constant),* }
        $(pub const $constant: Target = Target(Place::$constant as u16);)*
        const NAMED: &[&str] = &[$($name),*];
    };
}

targets! {
    FUNC = "func.func";
    RETURN = "func.return";
    FOR = "scf.for";
    IF = "scf.if";
    SCF_YIELD = "scf.yield";
    GET_ATTR = "get_attr";
    KERNEL = "voyager.kernel";
    DISPATCH = "voyager.dispatch";
    YIELD = "voyager.yield";
    ALLOC = "voyager.alloc";
    ASYNC_LOAD = "voyager.async_load";
    ASYNC_STORE = "voyager.async_store";
    ASYNC_WAIT = "voyager.async_wait";
    SUBVIEW = "voyager.subview";
    FILL = "voyager.fill";
    DELINEARIZE_INDEX = "voyager.delinearize_index";
    ADDI = "arith.addi";
    SUBI = "arith.subi";
    MULI = "arith.muli";
    DIVSI = "arith.divsi";
    REMSI = "arith.remsi";
    CMPI = "arith.cmpi";
    ANDI = "arith.andi";
    ORI = "arith.ori";
    SELECT = "arith.select";
    LOCAL_SCALAR_DENSE = "aten._local_scalar_dense";
    PERMUTE = "aten.permute";
    VIEW = "aten.view";
    RESHAPE = "aten.reshape";
    EXPAND = "aten.expand";
    UNSQUEEZE = "aten.unsqueeze";
    SQUEEZE_DIM = "aten.squeeze.dim";
    SQUEEZE_DIMS = "aten.squeeze.dims";
    SELECT_INT = "aten.select.int";
    SLICE = "aten.slice.Tensor";
    CLONE = "aten.clone";
    CAST = "aten._to_copy";
    ADD = "aten.add.Tensor";
    MUL = "aten.mul.Tensor";
    MUL_SCALAR = "aten.mul.Scalar";
    RECIPROCAL = "aten.reciprocal";
    AMAX = "aten.amax";
    SUM = "aten.sum.dim_IntList";
    LINEAR = "aten.linear";
    MATMUL = "aten.matmul";
    CONV2D = "aten.conv2d";
    LINEAR_MX = "quantized_ops.linear_mx";
    MATMUL_MX = "quantized_ops.matmul_mx";
    CONV2D_MX = "quantized_ops.conv2d_mx";
    ALIAS = "aten.alias";
    LIFT_FRESH_COPY = "aten.lift_fresh_copy";
    PAD = "aten.constant_pad_nd";
    CAT = "aten.cat";
    COPY_ = "aten.copy_";
    INDEX_PUT = "aten.index_put";
    INDEX_PUT_OUT = "aten.index_put.out";
    SLICE_SCATTER = "aten.slice_scatter";
    SELECT_SCATTER = "aten.select_scatter";
    ARANGE = "aten.arange.start_step";
    FULL = "aten.full";
    EMPTY = "aten.empty.memory_format";
    EMPTY_LIKE = "aten.empty_like";
    ADD_SCALAR = "aten.add.Scalar";
    SUB = "aten.sub.Tensor";
    DIV = "aten.div.Tensor";
    EXP = "aten.exp";
    RELU = "aten.relu";
    DEQUANTIZE = "quantized_ops.dequantize";
    MAX_POOL2D = "aten.max_pool2d";
    AVG_POOL2D = "aten.avg_pool2d";
    ADAPTIVE_AVG_POOL2D = "aten.adaptive_avg_pool2d";
    ADAPTIVE_AVG_POOL2D_ = "aten._adaptive_avg_pool2d";
    SPMM_CSR = "quantized_ops.spmm_csr";
    QUANTIZE_MX = "quantized_ops.quantize_mx";
}

/// The ops that a matrix unit runs: a sum over products of its operands.
pub const PRODUCTS: [Target; 6] = [LINEAR, MATMUL, CONV2D, LINEAR_MX, MATMUL_MX, CONV2D_MX];

/// Ours, after MLIR's: the schema, how many regions one can have, and its rule.
const OURS: &[(&str, &[usize], Rule)] = &[
    ("func.func(str name) -> ()", &[1], rules::func),
    ("func.return(Any[] values) -> ()", NONE, rules::no_results),
    (
        "scf.for(SymInt lower, SymInt upper, SymInt step, Any[] init_args=[]) -> Any[]",
        &[1],
        rules::scf_for,
    ),
    ("scf.if(SymBool condition) -> Any[]", &[1, 2], rules::scf_if),
    ("scf.yield(Any[] values) -> ()", NONE, rules::no_results),
    (
        "arith.addi(SymInt lhs, SymInt rhs) -> SymInt",
        NONE,
        rules::index,
    ),
    (
        "arith.subi(SymInt lhs, SymInt rhs) -> SymInt",
        NONE,
        rules::index,
    ),
    (
        "arith.muli(SymInt lhs, SymInt rhs) -> SymInt",
        NONE,
        rules::index,
    ),
    (
        "arith.divsi(SymInt lhs, SymInt rhs) -> SymInt",
        NONE,
        rules::division,
    ),
    (
        "arith.remsi(SymInt lhs, SymInt rhs) -> SymInt",
        NONE,
        rules::division,
    ),
    (
        "arith.cmpi(str predicate, SymInt lhs, SymInt rhs) -> SymBool",
        NONE,
        rules::cmpi,
    ),
    (
        "arith.andi(SymBool lhs, SymBool rhs) -> SymBool",
        NONE,
        rules::condition,
    ),
    (
        "arith.ori(SymBool lhs, SymBool rhs) -> SymBool",
        NONE,
        rules::condition,
    ),
    (
        "arith.select(SymBool condition, Any true_value, Any false_value) -> Any",
        NONE,
        rules::select,
    ),
    ("get_attr(str target) -> Tensor", NONE, rules::get_attr),
    ("voyager.kernel() -> Tensor[]", &[1], rules::kernel),
    (
        "voyager.dispatch(Tensor[] ins, Tensor(a!)[] outs, \
         (str, int)[][]? mapping=None, (str, Tensor(b!))[] scratch=[], \
         (str, Tensor, SymInt)[] waits=[], Tensor(c!)? post=None) -> ()",
        &[1],
        rules::dispatch,
    ),
    ("voyager.yield(Any[] values) -> ()", NONE, rules::no_results),
    (
        "voyager.alloc(int[] size, ScalarType dtype, str space, int num_slots=0) \
         -> Tensor",
        NONE,
        rules::alloc,
    ),
    (
        "voyager.subview(Tensor(a) source, SymInt[] offsets, int[] sizes, \
         int[] strides, int[] squeeze_dim=[]) -> Tensor(a)",
        NONE,
        rules::subview,
    ),
    (
        "voyager.async_load(Tensor src, Tensor(a!) dst, SymInt[] offsets, \
         Tensor(b!)? counter=None, int[]? permutation=None, SymInt[]? padding=None, \
         float? value=None, SymInt[]? count=None) -> ()",
        NONE,
        rules::async_load,
    ),
    (
        "voyager.async_store(Tensor src, Tensor(a!) dst, SymInt[] offsets, \
         Tensor(b!)? counter=None, SymInt[]? count=None, int[]? permutation=None) -> ()",
        NONE,
        rules::async_store,
    ),
    (
        "voyager.async_wait(Tensor counter, SymInt threshold) -> ()",
        NONE,
        rules::async_wait,
    ),
    (
        "voyager.fill(Tensor(a!) dst, Scalar value) -> ()",
        NONE,
        rules::fill,
    ),
    (
        "voyager.delinearize_index(SymInt linear, int[] basis) -> SymInt[]",
        NONE,
        rules::delinearize_index,
    ),
];
const NONE: &[usize] = &[0];

pub struct Schema {
    pub arguments: Vec<Argument>,
    pub returns: Vec<Return>,
    /// The overload that writes its results into `out`: what the op becomes
    /// when the CPU runs it on whole buffers. Of a view, that of its copying
    /// form.
    pub out: Option<String>,
    /// Of such an overload: the op whose results it writes.
    pub writes_of: Option<String>,
    pub regions: &'static [usize],
    /// Whether it takes random numbers.
    pub is_random: bool,
    /// None for an op of PyTorch: the types of its results are given with it.
    pub rule: Option<Rule>,
}

pub struct Argument {
    pub name: String,
    pub typ: ArgType,
    pub default: Option<Arg>,
    pub kwarg_only: bool,
    /// `a` of `Tensor(a)`, whose memory a result shares; `a!` of `Tensor(a!)`,
    /// which the op writes.
    pub alias: Option<String>,
}

pub struct Return {
    pub typ: ArgType,
    /// `a!` for the argument `Tensor(a!)` itself, which is no new value.
    pub alias: Option<String>,
}

/// The types of a schema. A `SymInt`, `SymBool` or `Scalar` is a constant or
/// computed by the CPU; an `int` or `bool` is a constant.
#[derive(Clone, PartialEq)]
pub enum ArgType {
    Tensor,
    Int,
    SymInt,
    Bool,
    SymBool,
    Float,
    Scalar,
    Str,
    ScalarType,
    Layout,
    Device,
    MemoryFormat,
    /// Any value, or a number.
    Any,
    Optional(Box<ArgType>),
    List(Box<ArgType>),
    Tuple(Vec<ArgType>),
}

/// How a schema writes them.
const TYPES: &[(&str, ArgType)] = &[
    ("Tensor", ArgType::Tensor),
    ("int", ArgType::Int),
    ("SymInt", ArgType::SymInt),
    ("bool", ArgType::Bool),
    ("SymBool", ArgType::SymBool),
    ("float", ArgType::Float),
    ("Scalar", ArgType::Scalar),
    ("str", ArgType::Str),
    ("ScalarType", ArgType::ScalarType),
    ("Layout", ArgType::Layout),
    ("Device", ArgType::Device),
    ("MemoryFormat", ArgType::MemoryFormat),
    ("Any", ArgType::Any),
];

static SCHEMAS: OnceLock<IndexMap<String, Schema>> = OnceLock::new();

/// Takes PyTorch's part of the list: the schema of each op, that of its `out`
/// overload if it has one, and whether it takes random numbers.
pub fn load(torch: Vec<(String, Option<String>, bool)>) -> Result<()> {
    let mut schemas = HashMap::new();
    for (op, out, is_random) in torch {
        let (name, mut schema) = parse(&op)?;
        schema.is_random = is_random;
        if let Some(out) = out {
            let (out, mut writing) = parse(&out)?;
            writing.writes_of = Some(name.clone());
            schema.out = Some(out.clone());
            schemas.insert(out, writing);
        }
        schemas.insert(name, schema);
    }
    for &(op, regions, rule) in OURS {
        let (name, mut schema) = parse(op)?;
        (schema.regions, schema.rule) = (regions, Some(rule));
        schemas.insert(name, schema);
    }
    let mut list = IndexMap::new();
    for &name in NAMED {
        let Some((name, schema)) = schemas.remove_entry(name) else {
            return fail(format!("{name} is not on the list of ops"));
        };
        list.insert(name, schema);
    }
    list.extend(schemas);
    let loaded = SCHEMAS.set(list);
    loaded.or_else(|_| fail("the list of ops has been loaded before"))
}

impl Target {
    /// The op `name`, as `aten.add.Tensor`. An error if it is not on the list.
    pub fn find(name: &str) -> Result<Self> {
        match SCHEMAS.get().and_then(|list| list.get_index_of(name)) {
            Some(place) => Ok(Self(place as u16)),
            None => fail(format!("{name} is not on the list of ops")),
        }
    }

    pub fn schema(self) -> &'static Schema {
        self.entry().1
    }

    fn entry(self) -> (&'static String, &'static Schema) {
        let list = SCHEMAS.get().expect("the list of ops is loaded");
        let entry = list.get_index(self.0.into());
        entry.expect("a target is a place in the list")
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.entry().0)
    }
}
impl fmt::Debug for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.entry().0)
    }
}

impl Schema {
    /// The place of the argument `name`.
    pub fn position(&self, name: &str) -> Option<usize> {
        self.arguments.iter().position(|a| a.name == name)
    }

    /// Whether the op writes into one of its arguments.
    pub fn writes(&self) -> bool {
        self.arguments.iter().any(|a| is_written(&a.alias))
    }
}

/// Whether an alias annotation says that the op writes there: `a!`.
pub fn is_written(alias: &Option<String>) -> bool {
    alias.as_ref().is_some_and(|alias| alias.ends_with('!'))
}

/// What `Operation::arg` can read an argument as.
pub trait Read<'a>: Sized {
    /// Reads `arg`, of an argument that the schema has with type `typ`. An
    /// error if that type is never a `Self`.
    fn read(typ: &ArgType, arg: &'a Arg) -> Result<Self>;
}

/// A constant. An error too if it is computed.
impl Read<'_> for i64 {
    fn read(typ: &ArgType, arg: &Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::Int | ArgType::SymInt, Arg::Int(n)) => Ok(*n),
            (ArgType::SymInt, _) => fail("it is computed while the program runs"),
            _ => unlike(typ, "an int"),
        }
    }
}
impl Read<'_> for f64 {
    fn read(typ: &ArgType, arg: &Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::Float, Arg::Float(x)) => Ok(*x),
            (ArgType::Float, Arg::Int(n)) => Ok(*n as f64),
            _ => unlike(typ, "a float"),
        }
    }
}
impl Read<'_> for bool {
    fn read(typ: &ArgType, arg: &Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::Bool, Arg::Bool(b)) => Ok(*b),
            _ => unlike(typ, "a bool"),
        }
    }
}
/// A number, constant or computed.
impl<'a> Read<'a> for &'a Arg {
    fn read(typ: &ArgType, arg: &'a Arg) -> Result<Self> {
        match typ {
            ArgType::SymInt | ArgType::SymBool | ArgType::Scalar | ArgType::Any => Ok(arg),
            _ => unlike(typ, "a number that can be computed"),
        }
    }
}
impl Read<'_> for ValueId {
    fn read(typ: &ArgType, arg: &Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::Tensor, Arg::Value(value)) => Ok(*value),
            _ => unlike(typ, "a tensor"),
        }
    }
}
impl<'a> Read<'a> for &'a str {
    fn read(typ: &ArgType, arg: &'a Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::Str, Arg::Str(text)) => Ok(text),
            _ => unlike(typ, "a str"),
        }
    }
}
impl<'a> Read<'a> for &'a Dtype {
    fn read(typ: &ArgType, arg: &'a Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::ScalarType, Arg::Dtype(dtype)) => Ok(dtype),
            _ => unlike(typ, "a dtype"),
        }
    }
}
impl<'a, T: Read<'a>> Read<'a> for Option<T> {
    fn read(typ: &ArgType, arg: &'a Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::Optional(_), Arg::None) => Ok(None),
            (ArgType::Optional(typ), arg) => T::read(typ, arg).map(Some),
            _ => unlike(typ, "optional"),
        }
    }
}
impl<'a, T: Read<'a>> Read<'a> for Vec<T> {
    fn read(typ: &ArgType, arg: &'a Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::List(typ), Arg::List(items)) => {
                items.iter().map(|item| T::read(typ, item)).collect()
            }
            _ => unlike(typ, "a list"),
        }
    }
}
impl<'a, A: Read<'a>, B: Read<'a>> Read<'a> for (A, B) {
    fn read(typ: &ArgType, arg: &'a Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::Tuple(types), Arg::List(items)) => match (&types[..], &items[..]) {
                ([a, b], [x, y]) => Ok((A::read(a, x)?, B::read(b, y)?)),
                _ => unlike(typ, "a pair"),
            },
            _ => unlike(typ, "a pair"),
        }
    }
}
impl<'a, A: Read<'a>, B: Read<'a>, C: Read<'a>> Read<'a> for (A, B, C) {
    fn read(typ: &ArgType, arg: &'a Arg) -> Result<Self> {
        match (typ, arg) {
            (ArgType::Tuple(types), Arg::List(items)) => match (&types[..], &items[..]) {
                ([a, b, c], [x, y, z]) => Ok((A::read(a, x)?, B::read(b, y)?, C::read(c, z)?)),
                _ => unlike(typ, "three items"),
            },
            _ => unlike(typ, "three items"),
        }
    }
}

fn unlike<T>(typ: &ArgType, wanted: &str) -> Result<T> {
    fail(format!("it is {typ}, not {wanted}"))
}

impl fmt::Display for ArgType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Optional(typ) => write!(f, "{typ}?"),
            Self::List(typ) => write!(f, "{typ}[]"),
            Self::Tuple(types) => {
                let types: Vec<_> = types.iter().map(ToString::to_string).collect();
                write!(f, "({})", types.join(", "))
            }
            simple => {
                let name = TYPES.iter().find(|(_, typ)| typ == simple);
                f.write_str(name.map_or("?", |(name, _)| name))
            }
        }
    }
}

/// Reads a schema as `str(op._schema)` writes it. Gives the op's name, as
/// `aten.add.Tensor`, too.
fn parse(text: &str) -> Result<(String, Schema)> {
    let mut parser = Parser { rest: text };
    parser.schema().map_err(|why| {
        let rest = parser.rest;
        Error(format!("schema {text}: {}, at {rest:?}", why.0))
    })
}

struct Parser<'a> {
    rest: &'a str,
}

impl<'a> Parser<'a> {
    fn schema(&mut self) -> Result<(String, Schema)> {
        let name = self.until(|c| c == '(').replace("::", ".");
        self.expect("(")?;
        let mut arguments = vec![];
        let mut kwarg_only = false;
        while !self.takes(")") {
            if self.takes("*") {
                kwarg_only = true;
            } else {
                arguments.push(self.argument(kwarg_only)?);
            }
            self.takes(",");
        }
        self.expect("->")?;
        let mut returns = vec![];
        if self.takes("(") {
            while !self.takes(")") {
                returns.push(self.returned()?);
                self.takes(",");
            }
        } else {
            returns.push(self.returned()?);
        }
        if !self.rest.is_empty() {
            return fail("something is left");
        }
        let schema = Schema {
            arguments,
            returns,
            out: None,
            writes_of: None,
            regions: NONE,
            is_random: false,
            rule: None,
        };
        Ok((name, schema))
    }

    fn argument(&mut self, kwarg_only: bool) -> Result<Argument> {
        let (mut typ, alias, length) = self.typ()?;
        let name = self.word().to_string();
        let mut default = None;
        if self.takes("=") {
            default = Some(match (&typ, self.constant()?) {
                // One number stands for each of `int[2]`.
                (ArgType::List(_), one @ Arg::Int(_)) => Arg::List(vec![one; length]),
                // PyTorch writes these two by their number.
                (ArgType::MemoryFormat, Arg::Int(0)) => Arg::Str("contiguous_format".into()),
                (ArgType::Optional(inner), Arg::Int(4)) if **inner == ArgType::ScalarType => {
                    Arg::Dtype(Dtype("int64".into()))
                }
                (_, constant) => constant,
            });
        }
        // Some of our schemas have `Tensor name=None`.
        if default == Some(Arg::None) && !matches!(typ, ArgType::Optional(_)) {
            typ = ArgType::Optional(Box::new(typ));
        }
        Ok(Argument {
            name,
            typ,
            default,
            kwarg_only,
            alias,
        })
    }

    fn returned(&mut self) -> Result<Return> {
        let (typ, alias, _) = self.typ()?;
        self.word();
        Ok(Return { typ, alias })
    }

    /// A type, with the alias annotation in it and the 2 of `int[2]`. That is
    /// no length to check: a sum over two dims is given two for its `int[1]`.
    fn typ(&mut self) -> Result<(ArgType, Option<String>, usize)> {
        let (mut alias, mut length) = (None, 0);
        let mut typ = if self.takes("(") {
            let mut types = vec![];
            while !self.takes(")") {
                let (typ, inner, _) = self.typ()?;
                types.push(typ);
                alias = alias.or(inner);
                self.takes(",");
            }
            ArgType::Tuple(types)
        } else {
            let word = self.word();
            match TYPES.iter().find(|(name, _)| *name == word) {
                Some((_, typ)) => typ.clone(),
                None => return fail(format!("{word:?} is no type")),
            }
        };
        loop {
            if self.takes("(") {
                alias = Some(self.until(|c| c == ')').to_string());
                self.expect(")")?;
            } else if self.takes("[") {
                length = self.until(|c| c == ']').parse().unwrap_or(0);
                self.expect("]")?;
                typ = ArgType::List(Box::new(typ));
            } else if self.takes("?") {
                typ = ArgType::Optional(Box::new(typ));
            } else {
                return Ok((typ, alias, length));
            }
        }
    }

    fn constant(&mut self) -> Result<Arg> {
        if self.takes("[") {
            let mut items = vec![];
            while !self.takes("]") {
                items.push(self.constant()?);
                self.takes(",");
            }
            return Ok(Arg::List(items));
        }
        if self.takes("\"") {
            let text = self.until(|c| c == '"').to_string();
            self.expect("\"")?;
            return Ok(Arg::Str(text));
        }
        let text = self.until(|c| matches!(c, ',' | ')' | ']'));
        Ok(match text {
            "None" => Arg::None,
            "True" => Arg::Bool(true),
            "False" => Arg::Bool(false),
            _ => match (text.parse(), text.parse()) {
                (Ok(n), _) => Arg::Int(n),
                (_, Ok(x)) => Arg::Float(x),
                _ => return fail(format!("{text:?} is no constant")),
            },
        })
    }

    fn word(&mut self) -> &'a str {
        self.until(|c| !c.is_alphanumeric() && c != '_')
    }

    /// The text ahead of the first character that `ends` it.
    fn until(&mut self, ends: impl Fn(char) -> bool) -> &'a str {
        let end = self.rest.find(ends).unwrap_or(self.rest.len());
        let (text, rest) = self.rest.split_at(end);
        self.rest = rest.trim_start();
        text
    }

    fn takes(&mut self, token: &str) -> bool {
        let rest = self.rest.strip_prefix(token);
        if let Some(rest) = rest {
            self.rest = rest.trim_start();
        }
        rest.is_some()
    }

    fn expect(&mut self, token: &str) -> Result<()> {
        match self.takes(token) {
            true => Ok(()),
            false => fail(format!("{token:?} is missing")),
        }
    }
}
