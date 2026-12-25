//! The bufferized FX input is immutable. All five stages use the same node IDs.
//! The only executable representation emitted by the backend is voyager_ir.proto.
use crate::memory::Allocation;
use crate::program::{Arg, ValueId as Id};
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashSet};

pub mod pb {
    include!(concat!(env!("OUT_DIR"), "/voyager.rs"));
}

#[derive(FromPyObject)]
pub enum Mapping {
    Matrix {
        order: Vec<Vec<i64>>,
        blocks: Vec<Vec<i64>>,
    },
    Vector {
        tile: Vec<i64>,
        grid: Vec<i64>,
    },
}

#[derive(FromPyObject)]
pub struct Node {
    pub name: String,
    pub target: String,
    pub inputs: Vec<Id>,
    pub args: Vec<Arg>,
    pub kwargs: BTreeMap<String, Arg>,
    pub children: Vec<usize>,
    pub scratch: indexmap::IndexMap<String, Id>,
    pub scope: Option<String>,
    pub scope_key: String,
    pub group: Option<usize>,
    pub key: String,
    pub anchor: String,
    pub kv: bool,
    pub arithmetic: bool,
    pub kernel: bool,
    pub bank: Option<i64>,
    pub position: i64,
    pub held: Option<(i64, i64)>,
    pub shape: Option<Vec<i64>>,
    pub dtype: String,
    #[pyo3(default)]
    pub logical: String,
    #[pyo3(default)]
    pub outputs: Vec<Vec<i64>>,
    pub bits: i64,
    pub space: String,
    pub scalar: Arg,
    pub scalar_type: i32,
    pub storage: u64,
    pub offset: i64,
    pub stride: Vec<i64>,
    pub result: String,
    pub components: Vec<i32>,
    pub whole: bool,
    pub nop: bool,
    pub view: bool,
    pub store: Option<Id>,
    pub compute: bool,
    pub cpu_scalar: bool,
    pub operator: bool,
    pub product: bool,
    pub extents: Vec<[i64; 3]>,
    pub units: Vec<String>,
    pub price: Option<crate::plan::Price>,
    pub slots: i64,
    pub mapping: Option<Mapping>,
    pub fill: Option<f64>,
}
impl Arg {
    fn valid_before(&self, id: Id) -> bool {
        match self {
            Self::Value(i) => *i < id,
            Self::List(args) => args.iter().all(|a| a.valid_before(id)),
            _ => true,
        }
    }
}
impl Node {
    pub fn arg(&self, i: usize) -> &Arg {
        self.args.get(i).unwrap_or(&Arg::None)
    }
    pub fn kw(&self, k: &str) -> &Arg {
        self.kwargs.get(k).unwrap_or(&Arg::None)
    }
    pub fn tensor(&self) -> bool {
        self.result == "tensor"
    }
    pub fn dims(&self) -> &[i64] {
        self.shape.as_deref().unwrap_or_default()
    }
    pub fn elements(&self) -> i64 {
        self.dims().iter().product()
    }
    pub fn depth(&self) -> i64 {
        if self.target == "voyager::alloc" {
            self.kw("num_slots").int().unwrap_or(0)
        } else {
            0
        }
    }
    /// How many tiles the buffer holds: one, or one per slot.
    pub fn tiles(&self) -> i64 {
        self.depth().max(1)
    }
    pub fn dma(&self) -> bool {
        matches!(
            &*self.target,
            "voyager::async_load" | "voyager::async_store"
        )
    }
    pub fn bindings(&self) -> impl Iterator<Item = &Arg> {
        let (first, second) = match self.target.as_str() {
            "loop" => (self.arg(0).items(), self.arg(1).items()),
            "cond" => (self.arg(1).items(), &[][..]),
            _ => (self.args.as_slice(), &[][..]),
        };
        first.iter().chain(second)
    }
}
#[derive(FromPyObject, Clone)]
pub struct Namespace {
    pub used: HashSet<String>,
    pub counts: HashMap<String, usize>,
}
#[derive(FromPyObject)]
pub struct Input {
    pub namespaces: Vec<Namespace>,
    pub nodes: Vec<Node>,
    pub regions: Vec<Vec<Id>>,
    pub used: HashSet<String>,
    pub top: i64,
}

pub struct Graph {
    pub input: Input,
    pub root: Vec<Id>,
    pub users: Vec<Vec<Id>>,
    pub binding: Vec<Option<Arg>>,
    pub memory: Vec<Option<Allocation>>,
}
impl std::ops::Deref for Graph {
    type Target = Input;
    fn deref(&self) -> &Input {
        &self.input
    }
}
impl Graph {
    pub fn new(input: Input) -> Result<Self, String> {
        let len = input.nodes.len();
        if input.regions.is_empty() || input.regions.len() != input.namespaces.len() {
            return Err("missing program region or namespace".into());
        }
        for (r, body) in input.regions.iter().enumerate() {
            if body.is_empty() || body.iter().any(|&id| id >= len) {
                return Err(format!("invalid nodes in program region {r}"));
            }
        }
        let mut g = Self {
            input,
            root: (0..len).collect(),
            users: vec![vec![]; len],
            binding: vec![None; len],
            memory: vec![None; len],
        };
        // IDs are assigned in execution order, including both branches.
        for i in 0..len {
            let n = &g.input.nodes[i];
            let children = match n.target.as_str() {
                "cond" => 2,
                "loop" | "fused" | "with_scratch" => 1,
                _ => 0,
            };
            if n.children.len() != children
                || n.children
                    .iter()
                    .any(|&r| r >= g.regions.len() || g.regions[r][0] <= i)
            {
                return Err(format!("{} has invalid child regions", n.name));
            }
            if n.inputs.iter().chain(n.scratch.values()).any(|&j| j >= i)
                || n.store.is_some_and(|j| j >= len)
                || n.args
                    .iter()
                    .chain(n.kwargs.values())
                    .any(|a| !a.valid_before(i))
            {
                return Err(format!("{} has an invalid node reference", n.name));
            }
            for &j in &n.inputs {
                g.users[j].push(i)
            }
            if let Some(src) = g.alias(i) {
                if g.nodes[src].tensor() {
                    g.bind(i, src)?;
                }
            }
            let n = &g.input.nodes[i];
            for &r in &n.children {
                let phs = g.input.regions[r]
                    .iter()
                    .filter(|&&i| g.input.nodes[i].target == "placeholder");
                for (idx, (&ph, a)) in phs.zip(n.bindings()).enumerate() {
                    if n.target != "loop" || idx >= n.arg(0).items().len() {
                        g.binding[ph] = Some(a.clone());
                    }
                    if let Some(j) = a.id().filter(|&j| g.input.nodes[j].tensor()) {
                        g.root[ph] = g.root[j];
                    }
                }
                if n.target == "loop" {
                    let out = &g.input.nodes[*g.input.regions[r].last().unwrap()];
                    for (arg, y) in n.arg(0).items().iter().zip(out.arg(0).items()) {
                        if let (Some(a), Some(b)) = (arg.id(), y.id()) {
                            if g.input.nodes[a].tensor() {
                                g.root[b] = g.root[a]
                            }
                        }
                    }
                }
            }
        }
        Ok(g)
    }
    fn bind(&mut self, id: Id, src: Id) -> Result<(), String> {
        if self.root[id] != id && self.root[id] != self.root[src] {
            return Err(format!(
                "{} names two different buffers",
                self.nodes[id].name
            ));
        }
        self.root[id] = self.root[src];
        Ok(())
    }
    pub fn alias(&self, i: Id) -> Option<Id> {
        let n = &self.nodes[i];
        if n.nop || n.target == "voyager::subview" {
            return n.arg(0).id();
        }
        if n.target == "getitem" {
            let src = n.arg(0).id()?;
            return match self.nodes[src].target.as_str() {
                "loop" => self.nodes[src]
                    .arg(0)
                    .items()
                    .get(n.arg(1).int()? as usize)?
                    .id(),
                "cond" => Some(src),
                _ => None,
            };
        }
        n.store
    }
    pub fn results(&self, r: usize) -> &[Arg] {
        let out = self.nodes[*self.regions[r].last().unwrap()].arg(0);
        match out {
            Arg::List(items) => items,
            _ => std::slice::from_ref(out),
        }
    }
}

use pb::{
    argument::ArgType as A, operation::OpType as Op, output::ResultType as Out,
    scalar_value::Value as V, *,
};
use std::collections::HashMap;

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
    pub fn new(name: &str, op: Op) -> Self {
        Self {
            name: name.into(),
            op_type: Some(op),
            ..Default::default()
        }
    }
    pub fn cpu(name: &str, target: &str, args: &[(&str, Argument)]) -> Self {
        Self::new(
            name,
            Op::Prim(PrimOp {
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

impl Graph {
    pub fn origin(&self, mut i: Id) -> Id {
        while let Some(Arg::Value(j)) = &self.binding[i] {
            i = *j
        }
        i
    }
    pub fn scalar(&self, a: &Arg) -> Result<ScalarValue, String> {
        let value = match a {
            Arg::Value(i) => {
                let n = &self.nodes[*i];
                if let Some(b) = &self.binding[*i] {
                    return self.scalar(b);
                }
                if n.nop
                    || (n.target == "aten::_local_scalar_dense"
                        && n.arg(0)
                            .id()
                            .is_some_and(|j| self.nodes[self.origin(j)].cpu_scalar))
                {
                    return self.scalar(n.arg(0));
                }
                return Ok(ScalarValue::named(&n.name, n.scalar_type));
            }
            Arg::Bool(x) => V::BoolValue(*x),
            Arg::Int(x) => V::IntValue(*x),
            Arg::Float(x) => V::FloatValue(*x),
            Arg::None => return Ok(ScalarValue::default()),
            _ => return Err(format!("expected a scalar operand, got {a:?}")),
        };
        Ok(ScalarValue {
            value: Some(value),
            r#type: 0,
        })
    }
    fn tensor_box(&self, i: Id) -> TensorBox {
        let n = &self.nodes[i];
        let depth = n.depth();
        let mem = self.memory[i];
        TensorBox {
            node: n.name.clone(),
            dtype: n.dtype.clone(),
            shape: n.dims()[usize::from(depth > 0)..].to_vec(),
            memory: Some(Memory {
                level: match &*n.space {
                    "DRAM" => 4,
                    "Scratchpad" => 3,
                    "Local" => 2,
                    "Register" => 1,
                    _ => 0,
                },
                partition: 0,
                address: mem.map_or(0, |m| m.start as u64),
            }),
            bank_count: (depth > 0).then_some(depth as u32),
            bank_stride_bytes: (depth > 0).then(|| mem.map_or(0, |m| m.stride as u64)),
        }
    }
    fn owns(&self, i: Id) -> bool {
        matches!(
            self.nodes[i].target.as_str(),
            "get_attr" | "placeholder" | "voyager::alloc"
        ) || self.memory[i].is_some_and(|_| self.nodes[i].space == "DRAM")
    }
    /// Does the CPU keep the one-element result `i` in a local variable? One
    /// the program returns has a buffer instead.
    pub fn held_by_cpu(&self, i: Id) -> bool {
        let n = &self.nodes[i];
        n.cpu_scalar && n.tensor() && !self.owns(i)
    }
    fn pick(&self, i: Id, j: usize) -> Option<Id> {
        self.users[i].iter().copied().find(|&k| {
            self.nodes[k].target == "getitem" && self.nodes[k].arg(1).int() == Some(j as i64)
        })
    }
    pub fn multi(&self, i: Id) -> bool {
        matches!(&*self.nodes[i].result, "tuple" | "indices")
            && !self.users[i].is_empty()
            && self.users[i]
                .iter()
                .all(|&u| self.nodes[u].target == "getitem" && self.owns(u))
    }
    pub fn stores(&self, id: Id) -> Vec<Id> {
        let mut stack = vec![id];
        let mut found = Vec::new();
        while let Some(i) = stack.pop() {
            for &u in &self.users[i] {
                let n = &self.nodes[u];
                if n.target == "voyager::insert" && n.arg(0).id() == Some(i) {
                    found.push(u)
                } else if n.nop || n.target == "getitem" {
                    stack.push(u)
                }
            }
        }
        found.sort_unstable();
        found
    }
}

struct Emitter<'a> {
    graph: &'a Graph,
    dest: HashMap<Id, BTreeMap<Option<usize>, Id>>,
    sync: &'a crate::sync::Schedule,
}
impl std::ops::Deref for Emitter<'_> {
    type Target = Graph;
    fn deref(&self) -> &Graph {
        self.graph
    }
}

impl Emitter<'_> {
    fn store(&mut self, i: Id, slot: Option<usize>, dst: Id) -> Result<(), String> {
        let n = &self.graph.nodes[i];
        if n.nop {
            return self.store(n.inputs[0], slot, dst);
        }
        if n.target == "getitem" {
            let src = n.inputs[0];
            let j = n.arg(1).int().ok_or("invalid result index")? as usize;
            if self.nodes[src].target == "cond" {
                for &branch in &self.graph.nodes[src].children {
                    self.store(
                        self.results(branch)
                            .get(j)
                            .ok_or("invalid conditional result index")?
                            .id()
                            .ok_or("conditional returned a literal")?,
                        slot,
                        dst,
                    )?;
                }
                return Ok(());
            }
            return self.store(src, Some(j), dst);
        }
        if n.target == "with_scratch" {
            return self.store(
                self.results(n.children[0])
                    .get(slot.unwrap_or(0))
                    .ok_or("invalid scratch result index")?
                    .id()
                    .ok_or("missing scratch result")?,
                None,
                dst,
            );
        }
        if matches!(
            &*n.target,
            "get_attr" | "placeholder" | "voyager::subview" | "voyager::alloc"
        ) {
            return Err(format!("{} cannot be stored without a copy", n.name));
        }
        if self.dest.entry(i).or_default().insert(slot, dst).is_some() {
            return Err(format!("{} has multiple destinations", n.name));
        }
        Ok(())
    }
    fn reference(&self, i: Id, internal: &[Id]) -> Result<TensorBoxRef, String> {
        let n = &self.nodes[i];
        let mut t = if internal.contains(&i) {
            TensorBoxRef {
                r#box: Some(TensorBox {
                    node: n.name.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            }
        } else if let Some(Arg::Value(j)) = &self.binding[i] {
            let mut t = self.reference(*j, internal)?;
            if t.output_shape.is_empty() {
                t.output_shape = t.r#box.as_ref().unwrap().shape.clone();
            }
            return Ok(t);
        } else if self.owns(i) {
            let b = self.tensor_box(i);
            return Ok(TensorBoxRef {
                output_shape: b.shape.clone(),
                r#box: Some(b),
                ..Default::default()
            });
        } else if n.target == "voyager::subview" {
            let src = n.inputs[0];
            let mut t = self.reference(src, internal)?;
            let shape = self.nodes[src].dims();
            let offsets = n
                .arg(1)
                .items()
                .iter()
                .map(|a| self.scalar(a))
                .collect::<Result<Vec<_>, _>>()?;
            let numbers = |pos| {
                n.arg(pos)
                    .items()
                    .iter()
                    .map(|v| {
                        v.int()
                            .ok_or_else(|| format!("{} has a nonconstant extent", n.name))
                    })
                    .collect::<Result<Vec<_>, _>>()
            };
            let sizes = numbers(2)?;
            let strides = numbers(3)?;
            if sizes != shape
                || offsets.iter().any(|x| x.number() != Some(0))
                || strides.iter().any(|&s| s != 1)
            {
                if t.offsets.is_empty() {
                    let b = t.r#box.as_mut().unwrap();
                    let slots = b.bank_count.unwrap_or(0) as i64;
                    let bank = slots > 0
                        && shape.first() == Some(&slots)
                        && (slots > 1 || shape.len() == b.shape.len() + 1);
                    b.shape = shape[usize::from(bank)..].to_vec();
                    let skip = usize::from(bank && slots == 1);
                    t.offsets = offsets[skip..].to_vec();
                    t.sizes = sizes[skip..].to_vec();
                    t.strides = strides[skip..].to_vec();
                } else {
                    compose(&mut t, shape, &offsets, &sizes, &strides)
                        .map_err(|reason| format!("{}: {reason}", n.name))?;
                }
            }
            t
        } else if n.nop {
            self.reference(n.inputs[0], internal)?
        } else if let Some(dst) = n.store {
            self.reference(dst, internal)?
        } else {
            let (src, idx) = if n.target == "getitem" {
                (n.inputs[0], n.arg(1).int().map(|j| j as usize))
            } else {
                (i, None)
            };
            let dst = self
                .dest
                .get(&src)
                .and_then(|d| d.get(&idx))
                .ok_or_else(|| format!("{} has no storage", n.name))?;
            self.reference(*dst, internal)?
        };
        t.output_shape = n.dims().to_vec();
        t.r#box.as_mut().unwrap().dtype = n.dtype.clone();
        Ok(t)
    }
    fn cpu(&self, i: Id) -> bool {
        let id = self.origin(i);
        let n = &self.nodes[id];
        if n.nop {
            return self.cpu(n.inputs[0]);
        }
        self.held_by_cpu(id) && !self.dest.contains_key(&id)
    }
    fn argument(&self, arg: &Arg, internal: &[Id]) -> Result<Argument, String> {
        let tensor = |i: Id| self.nodes[i].tensor() && !self.cpu(i);
        let value = match arg {
            Arg::Value(i) if tensor(*i) => A::TensorBox(self.reference(*i, internal)?),
            Arg::Value(i) if self.nodes[*i].result == "indices" => {
                let values = self.nodes[*i]
                    .components
                    .iter()
                    .enumerate()
                    .map(|(j, &kind)| ScalarValue::named(&self.result_name(*i, j), kind))
                    .collect();
                A::ScalarList(ScalarValueList { values })
            }
            Arg::Text(s) => A::StrValue(s.clone()),
            Arg::List(v) if v.iter().any(|a| a.id().is_some_and(tensor)) => {
                let values = v
                    .iter()
                    .map(|a| {
                        a.id().map_or_else(
                            || Ok(TensorBoxRef::default()),
                            |i| self.reference(i, internal),
                        )
                    })
                    .collect::<Result<_, _>>()?;
                A::TensorBoxList(TensorBoxRefList { values })
            }
            Arg::List(v) => A::ScalarList(ScalarValueList {
                values: v.iter().map(|x| self.scalar(x)).collect::<Result<_, _>>()?,
            }),
            _ => A::Scalar(self.scalar(arg)?),
        };
        Ok(Argument {
            arg_type: Some(value),
        })
    }
    fn result_name(&self, i: Id, j: usize) -> String {
        self.pick(i, j)
            .map(|p| self.nodes[p].name.clone())
            .unwrap_or_else(|| format!("{}_{j}", self.nodes[i].name))
    }
}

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
    fn call(&self, i: Id, internal: &[Id]) -> Result<PrimOp, String> {
        let n = &self.nodes[i];
        let device = matches!(n.result.as_str(), "tensor" | "tuple")
            && !self.owns(i)
            && !self.multi(i)
            && !n.cpu_scalar
            && n.store.is_none();
        let mut kwargs = BTreeMap::new();
        for (k, v) in &n.kwargs {
            let a = if !device
                && v.id().is_some_and(|j| {
                    self.nodes[j].target == "get_attr"
                        && self.memory[j].is_none()
                        && !matches!(self.nodes[j].scalar, Arg::None)
                }) {
                self.scalar(&self.nodes[v.id().unwrap()].scalar)?.into()
            } else {
                self.argument(v, internal)?
            };
            kwargs.insert(k.clone(), a);
        }
        if let Some(c) = self.sync.counters.get(&i) {
            kwargs.insert("counter".into(), c.clone().into());
        }
        Ok(PrimOp {
            name: n.name.clone(),
            target: n.target.clone(),
            op: if device { "call_function" } else { "cpu" }.into(),
            args: Vec::new(),
            kwargs,
        })
    }
    fn outputs(&self, i: Id, op: &mut Operation) -> Result<(), String> {
        let n = &self.nodes[i];
        if self.owns(i) {
            op.output(&n.name, Out::TensorBox(self.tensor_box(i)))
        } else if self.multi(i) {
            let count = self.users[i]
                .iter()
                .filter_map(|&j| self.nodes[j].arg(1).int())
                .max()
                .unwrap_or(-1);
            for k in 0..=count {
                if let Some(j) = self.pick(i, k as usize) {
                    op.output(&self.nodes[j].name, Out::TensorBox(self.tensor_box(j)))
                } else {
                    op.outputs.push(Output {
                        name: format!("{}_{k}", n.name),
                        result_type: None,
                    })
                }
            }
        } else if n.result == "indices" {
            for (j, &kind) in n.components.iter().enumerate() {
                op.output(&self.result_name(i, j), Out::Scalar(kind))
            }
        } else if n.result == "none" {
        } else if let Some(dst) = n.store {
            op.output(&n.name, Out::Destination(self.reference(dst, &[])?))
        } else if self.cpu(i) || n.result == "scalar" {
            op.output(&n.name, Out::Scalar(n.scalar_type))
        } else {
            let dest = self
                .dest
                .get(&i)
                .ok_or_else(|| format!("{}: missing destination", n.name))?;
            if let Some(&dst) = dest.get(&None) {
                op.output(&n.name, Out::Destination(self.reference(dst, &[])?))
            } else {
                let last = dest.keys().last().unwrap().unwrap();
                for k in 0..=last {
                    let result_type = dest
                        .get(&Some(k))
                        .map(|&dst| self.reference(dst, &[]).map(Out::Destination))
                        .transpose()?;
                    if result_type.is_none() && !n.cpu_scalar {
                        return Err(format!("{}: result {k} is never stored", n.name));
                    }
                    op.outputs.push(Output {
                        name: format!("{}_{k}", n.name),
                        result_type,
                    });
                }
            }
        }
        Ok(())
    }
    fn compute(&self, i: Id) -> Result<Operation, String> {
        let n = &self.nodes[i];
        let mut op = if n.target == "with_scratch" {
            let inner = self.regions[n.children[0]]
                .iter()
                .copied()
                .find(|&j| {
                    !matches!(
                        self.nodes[j].target.as_str(),
                        "output" | "placeholder" | "get_attr" | "getitem" | "voyager::insert"
                    ) && !self.nodes[j].nop
                })
                .ok_or_else(|| format!("{}: empty scratch region", n.name))?;
            let mut op = self.compute(inner)?;
            let prim = match op.op_type.as_mut().unwrap() {
                Op::Prim(p) => p,
                Op::Fused(group) => {
                    let pos = self
                        .primitives(i)
                        .iter()
                        .position(|&id| self.nodes[id].product)
                        .unwrap_or(0);
                    &mut group.op_list[pos]
                }
                _ => return Err(format!("{}: expected a compute operation", n.name)),
            };
            for (k, &id) in &n.scratch {
                prim.kwargs
                    .insert(k.clone(), self.argument(&Arg::Value(id), &[])?);
            }
            op
        } else {
            let kind = if n.target == "fused" {
                let chain = self.primitives(i);
                let op_list = chain
                    .iter()
                    .map(|&id| self.call(id, &chain))
                    .collect::<Result<_, _>>()?;
                Op::Fused(PrimOpList { op_list })
            } else {
                Op::Prim(self.call(i, &[])?)
            };
            let mut op = Operation::new(&n.name, kind);
            self.outputs(i, &mut op)?;
            op
        };
        if let Some(Mapping::Matrix { order, blocks }) = &n.mapping {
            let mut tiling = Tiling {
                name: op.name.clone(),
                ..Default::default()
            };
            for level in [1, 2] {
                let mut bounds = Vec::new();
                for pos in 0..order.len() {
                    let Some(index) = order.iter().position(|o| o[level] == pos as i64) else {
                        break;
                    };
                    bounds.push(LoopBound {
                        r#loop: index as i32,
                        bound: blocks[index][level] as i32,
                    });
                }
                if order
                    .iter()
                    .enumerate()
                    .any(|(j, o)| blocks[j][level] > 1 && o[level] >= bounds.len() as i64)
                {
                    return Err(format!("{}: invalid loop order", n.name));
                }
                tiling.level_tilings.push(LevelTiling {
                    loop_bounds: bounds,
                });
            }
            op.tiling = Some(tiling);
        }
        Ok(op)
    }

    fn counted(&self, i: Id) -> Result<Operation, String> {
        let n = &self.nodes[i];
        let r = n.children[0];
        let ph: Vec<_> = self.regions[r]
            .iter()
            .copied()
            .filter(|&j| self.nodes[j].target == "placeholder")
            .collect();
        let args = n.arg(0).items();
        let &[start, end, step] = n
            .extents
            .first()
            .ok_or_else(|| format!("{} has no loop extent", n.name))?;
        if n.extents.len() != 1 || step <= 0 || ph.is_empty() {
            return Err(format!("{} has invalid bounds", n.name));
        }
        let mut body = Region {
            ops: self.region(r)?,
            yields: vec![],
        };
        let mut iter_args = Vec::new();
        let mut outputs = Vec::new();
        let control = self.sync.control.get(&i);
        let extra = control.map_or(0, |v| v.results.len());
        for j in (1..args.len() + extra).chain(self.pick(i, 0).map(|_| 0)) {
            let (arg, output, y) = if j < args.len() {
                let p = &self.nodes[ph[j]];
                let name = if j == 0 {
                    format!("{}_steps", n.name)
                } else {
                    p.name.clone()
                };
                let a = LoopIterArg {
                    name,
                    r#type: p.scalar_type,
                    initial: Some(self.scalar(&args[j])?),
                };
                (a, self.result_name(i, j), self.scalar(&self.results(r)[j])?)
            } else {
                let c = control.unwrap();
                let k = j - args.len();
                (
                    c.initial[k].clone(),
                    c.results[k].clone(),
                    c.yields[0][k].clone(),
                )
            };
            outputs.push(Output {
                name: output,
                result_type: Some(Out::Scalar(arg.r#type)),
            });
            iter_args.push(arg);
            body.yields.push(y);
        }
        let f = ForLoop {
            iv: self.nodes[ph[0]].name.clone(),
            start: Some(ScalarValue::index(start)),
            end: Some(ScalarValue::index(end)),
            step: Some(ScalarValue::index(step)),
            iter_args,
            body: Some(body),
        };
        let mut op = Operation::new(
            &n.name,
            Op::Loop(LoopOp {
                loop_type: Some(loop_op::LoopType::ForLoop(f)),
            }),
        );
        op.outputs = outputs;
        Ok(op)
    }

    fn conditional(&self, i: Id) -> Result<Operation, String> {
        let n = &self.nodes[i];
        let mut outputs = Vec::new();
        let mut branches = Vec::new();
        for (b, &r) in n.children.iter().enumerate() {
            let mut yields = vec![];
            for (j, v) in self.results(r).iter().enumerate() {
                if self
                    .pick(i, j)
                    .is_some_and(|x| !self.nodes[x].tensor() && !self.users[x].is_empty())
                {
                    yields.push(self.scalar(v)?);
                    if b == 0 {
                        outputs.push(Output {
                            name: self.result_name(i, j),
                            result_type: Some(Out::Scalar(
                                v.id().map_or(4, |k| self.nodes[k].scalar_type),
                            )),
                        })
                    }
                }
            }
            if let Some(control) = self.sync.control.get(&i) {
                yields.extend(control.yields[b].iter().cloned());
                if b == 0 {
                    outputs.extend(control.results.iter().map(|name| Output {
                        name: name.clone(),
                        result_type: Some(Out::Scalar(4)),
                    }))
                }
            }
            branches.push(Region {
                ops: self.region(r)?,
                yields,
            });
        }
        let mut op = Operation::new(
            &n.name,
            Op::Cond(CondOp {
                predicate: Some(self.scalar(n.arg(0))?),
                false_region: branches.pop(),
                true_region: branches.pop(),
            }),
        );
        op.outputs = outputs;
        Ok(op)
    }

    fn region(&self, r: usize) -> Result<Vec<Operation>, String> {
        let mut ops = vec![];
        let mut commits = HashMap::new();
        for &i in &self.regions[r] {
            let n = &self.nodes[i];
            if let Some(ops_before) = self.sync.before.get(&i) {
                ops.extend(ops_before.iter().cloned())
            }
            if let Some((name, dispatch)) = self.sync.commits.get(&i) {
                let mut d = dispatch.clone();
                d.body = Some(Region {
                    ops: vec![self.compute(i)?],
                    yields: vec![],
                });
                let end = self.stores(i).last().copied().unwrap_or(i);
                commits.insert(end, Operation::new(name, Op::Async(d)));
            } else {
                match n.target.as_str() {
                    "placeholder" | "get_attr" | "output" | "voyager::insert" | "getitem"
                    | "voyager::subview" => {}
                    "loop" => ops.push(self.counted(i)?),
                    "cond" => ops.push(self.conditional(i)?),
                    "aten::_local_scalar_dense" if self.cpu(n.inputs[0]) => {}
                    _ if !n.nop => ops.push(self.compute(i)?),
                    _ => {}
                }
            }
            if let Some(op) = commits.remove(&i) {
                ops.push(op)
            }
            if let Some(ops_after) = self.sync.after.get(&i) {
                ops.extend(ops_after.iter().cloned())
            }
        }
        Ok(ops)
    }
}

impl Graph {
    pub fn emit(&self, sync: &crate::sync::Schedule) -> Result<Model, String> {
        let mut e = Emitter {
            graph: self,
            sync,
            dest: HashMap::new(),
        };
        for n in &self.nodes {
            if n.target == "voyager::insert" {
                e.store(n.inputs[0], None, n.inputs[1])?
            }
        }
        let mut model = Model::default();
        for &id in &self.regions[0] {
            let n = &self.nodes[id];
            if n.tensor() {
                if n.target == "placeholder" {
                    model.inputs.push(self.tensor_box(id))
                }
                if n.target == "get_attr" && self.memory[id].is_some() {
                    model.parameters.push(self.tensor_box(id))
                }
            }
        }
        model.ops = e.region(0)?;
        let mut used = HashSet::new();
        prune(&mut model.ops, &mut used, &self.used);
        for res in self.results(0) {
            if let Some(i) = res.id().filter(|&i| self.nodes[i].tensor()) {
                let name = e.reference(i, &[])?.r#box.unwrap().node;
                if let Some(&j) = self.regions[0]
                    .iter()
                    .find(|&&j| self.nodes[j].name == name && self.owns(j))
                {
                    model.outputs.push(self.tensor_box(j))
                }
            }
        }
        Ok(model)
    }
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
fn prune(ops: &mut Vec<Operation>, used: &mut HashSet<String>, original: &HashSet<String>) {
    for op in ops.iter_mut().rev() {
        match op.op_type.as_mut().unwrap() {
            Op::Loop(l) => {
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
            Op::Cond(c) => {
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
            Op::Async(d) => {
                for w in &d.waits {
                    collect(w.threshold.as_ref().unwrap(), used)
                }
                prune(&mut d.body.as_mut().unwrap().ops, used, original);
            }
            Op::Prim(p) => {
                if !p.target.contains("::")
                    && !original.contains(&p.name)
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
            Op::Fused(f) => {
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
impl Graph {
    pub fn origins(&self, r: usize, sync: &crate::sync::Schedule) -> HashMap<String, Id> {
        let mut origins = HashMap::new();
        for &i in &self.regions[r] {
            origins.insert(self.nodes[i].name.clone(), i);
            for seq in [sync.before.get(&i), sync.after.get(&i)]
                .into_iter()
                .flatten()
            {
                for op in seq {
                    origins.insert(op.name.clone(), i);
                }
            }
            if let Some((name, _)) = sync.commits.get(&i) {
                origins.insert(name.clone(), i);
            }
        }
        origins
    }
    pub fn layers(&self, m: &Model, sync: &crate::sync::Schedule) -> Result<Vec<Layer>, String> {
        let origins = self.origins(0, sync);
        let mut groups = HashMap::new();
        let mut seen = HashSet::new();
        let mut rows: Vec<Layer> = Vec::new();
        for (i, op) in m.ops.iter().enumerate() {
            let n = &self.nodes[origins[&op.name]];
            if n.scope.is_none() && !n.compute {
                continue;
            }
            let name = n.scope.as_ref().unwrap_or(&n.name);
            let trip = if op.name == n.name && n.target == "loop" {
                n.extents
                    .iter()
                    .map(|&[s, e, d]| crate::hardware::ceil(e - s, d).max(1))
                    .product()
            } else {
                1
            };
            if let Some(row) = rows.last_mut().filter(|x| x.name == *name) {
                row.last = i;
                row.trips = row.trips.max(trip);
                continue;
            }
            if !seen.insert(name) {
                return Err(format!("layer {name} has split instruction ranges"));
            }
            let j = groups.len();
            let group = *groups
                .entry((n.group, n.group.is_none().then_some(name)))
                .or_insert(j);
            rows.push(Layer {
                name: name.clone(),
                first: i,
                last: i,
                group,
                trips: trip,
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
