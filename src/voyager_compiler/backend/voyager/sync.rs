//! Derive counter dependencies on the bufferized graph. A slot remembers both
//! its last write (for readers) and its last access (for the next writer).
use crate::codegen::pb::{argument::ArgType as A, output::ResultType as Out};
use crate::codegen::{pb::*, Graph};
use crate::hardware::INTRA_OP_COUNTER;
use crate::program::{Arg, ValueId as Id};
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};
type S = ScalarValue;
/// Waits one unit's pass can queue.
const WAITS_PER_UNIT: usize = 16;
#[derive(Default)]
pub struct Control {
    pub initial: Vec<LoopIterArg>,
    pub yields: Vec<Vec<S>>,
    pub results: Vec<String>,
}
#[derive(Default)]
pub struct Schedule {
    pub before: HashMap<Id, Vec<Operation>>,
    pub after: HashMap<Id, Vec<Operation>>,
    pub counters: HashMap<Id, TensorBoxRef>,
    pub commits: HashMap<Id, (String, AsyncOp)>,
    pub control: HashMap<Id, Control>,
    pub sites: HashMap<Id, Site>,
    pub shared: HashSet<Id>,
}

#[derive(Clone, Copy, Hash, Eq, PartialEq, Debug)]
pub enum Agent {
    Matrix,
    Vector,
    Dma(Id, bool),
    Cpu,
}
use Agent::*;
const UNITS: [Agent; 2] = [Matrix, Vector];
impl Agent {
    fn prefix(self) -> &'static str {
        match self {
            Matrix => "mu",
            Vector => "vu",
            Dma(_, true) => "ld",
            Dma(_, false) => "st",
            Cpu => unreachable!(),
        }
    }
    pub fn unit(self) -> &'static str {
        match self {
            Matrix => "matrix",
            Vector => "vector",
            Dma(..) => "dram",
            Cpu => "cpu",
        }
    }
    fn order(self, g: &Graph) -> String {
        match self {
            Dma(i, load) => format!(
                "_Stream(buffer={}, load={})",
                g.nodes[i].name,
                if load { "True" } else { "False" }
            ),
            _ => format!("'{}'", self.unit()),
        }
    }
}
#[derive(Clone, Debug)]
pub struct Access {
    pub root: Id,
    pub slot: Option<S>,
    index: Option<Count>,
}
#[derive(Clone)]
pub struct Accesses {
    pub agent: Agent,
    pub reads: Vec<Access>,
    pub writes: Vec<Access>,
}
#[derive(Clone)]
pub struct Site {
    pub accesses: Vec<Accesses>,
    pub post: Agent,
}
impl Accesses {
    fn new(agent: Agent) -> Self {
        Self {
            agent,
            reads: vec![],
            writes: vec![],
        }
    }
    fn read(&mut self, a: Access) {
        if !self.reads.iter().any(|b| a.same(b)) {
            self.reads.push(a)
        }
    }
}
impl Access {
    fn same(&self, b: &Self) -> bool {
        self.root == b.root && self.index == b.index
    }
}
impl Graph {
    fn access(&self, mut i: Id) -> Result<Option<Access>, String> {
        let root = self.root[i];
        if self.nodes[root].space != "Scratchpad" {
            return Ok(None);
        }
        let (mut slot, mut index) = (None, None);
        if self.nodes[root].tiles() == 1 {
            slot = Some(S::index(0));
            index = Some(Number(0));
        } else {
            loop {
                i = self.origin(i);
                let n = &self.nodes[i];
                if n.target == "voyager::subview"
                    && n.arg(1).items().len() == self.nodes[root].dims().len()
                    && matches!(n.arg(4).items(), [Arg::Int(0)])
                {
                    let pick = &n.arg(1).items()[0];
                    slot = Some(self.scalar(pick)?);
                    index = pick.id().map(Scalar).or(pick.int().map(Number));
                    break;
                }
                if let Some(other) = self.alias(i) {
                    i = other
                } else {
                    break;
                }
            }
        }
        Ok(Some(Access { root, slot, index }))
    }
    fn ops(&self, i: Id, v: &mut Vec<Id>) {
        let n = &self.nodes[i];
        if matches!(n.target.as_str(), "fused" | "with_scratch") {
            for &j in &self.regions[n.children[0]] {
                let op = &self.nodes[j];
                if !matches!(op.target.as_str(), "get_attr" | "placeholder" | "output") && !op.nop {
                    self.ops(j, v)
                }
            }
        } else {
            v.push(i)
        }
    }
    pub fn primitives(&self, i: Id) -> Vec<Id> {
        let mut v = Vec::new();
        self.ops(i, &mut v);
        v
    }
    fn site(&self, i: Id) -> Result<Site, String> {
        let n = &self.nodes[i];
        if n.dma() {
            let load = n.target == "voyager::async_load";
            let src = self.access(n.inputs[0])?;
            let dst = self.access(n.inputs[1])?;
            let tile = if load { &dst } else { &src };
            let post = Dma(
                tile.as_ref()
                    .ok_or_else(|| format!("{} has no scratchpad operand", n.name))?
                    .root,
                load,
            );
            return Ok(Site {
                post,
                accesses: vec![Accesses {
                    agent: post,
                    reads: src.into_iter().collect(),
                    writes: dst.into_iter().collect(),
                }],
            });
        }
        let ops = self.primitives(i);
        let matrix = if n.units.iter().any(|u| u != "vector") {
            Some(
                ops.iter()
                    .copied()
                    .find(|&op| {
                        self.nodes[op].product || self.nodes[op].target == "quantized_ops::spmm_csr"
                    })
                    .ok_or_else(|| format!("{} has no matrix operation", n.name))?,
            )
        } else {
            None
        };
        let direct = matrix.is_some()
            && matrix == ops.last().copied()
            && !n.units.iter().any(|x| x == "spmm");
        let post = if direct { Matrix } else { Vector };
        let mut classes = [None, None];
        for id in ops {
            let k = usize::from(matrix != Some(id));
            let p = classes[k].get_or_insert_with(|| Accesses::new(UNITS[k]));
            for &input in &self.nodes[id].inputs {
                if let Some(a) = self.access(input)? {
                    p.read(a)
                }
            }
        }
        let writer = classes[usize::from(!direct)].get_or_insert_with(|| Accesses::new(post));
        for &id in n.scratch.values() {
            let a = self.access(id)?.ok_or("scratch buffer must be on chip")?;
            writer.read(a.clone());
            writer.writes.push(a);
        }
        for store in self.stores(i) {
            let a = self
                .access(self.nodes[store].inputs[1])?
                .ok_or_else(|| format!("{} writes outside the scratchpad", n.name))?;
            if !writer.writes.iter().any(|b| b.same(&a)) {
                writer.writes.push(a)
            }
        }
        Ok(Site {
            accesses: classes.into_iter().flatten().collect(),
            post,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Posts(Agent),
    Slot(bool, Agent, Id, i64, Agent),
}
use Key::*;
impl Key {
    fn order(self, g: &Graph) -> String {
        match self {
            Posts(a) => format!("posts, {}", a.order(g)),
            Slot(w, a, i, j, p) => format!(
                "{}, {}, {}, {}, {}",
                if w { "write" } else { "touch" },
                a.order(g),
                g.nodes[i].name,
                j,
                p.order(g)
            ),
        }
    }
}
/// A count of posts or the slot a step picks: a constant, or a scalar of the
/// program. The pass numbers the scalars it makes after the graph's nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Count {
    Number(i64),
    Scalar(Id),
}
use Count::*;
type State = HashMap<Key, Count>;
type Wait = (Agent, Count);
fn value(state: &State, key: Key) -> Count {
    state.get(&key).copied().unwrap_or(Number(0))
}
fn touches(p: &Accesses) -> impl Iterator<Item = (bool, &Access)> {
    p.reads
        .iter()
        .chain(&p.writes)
        .map(|a| (false, a))
        .chain(p.writes.iter().map(|a| (true, a)))
}
struct Names {
    /// The region of each node, then of each scalar the pass made.
    region: Vec<usize>,
    /// The loop or cond running each region.
    caller: Vec<Option<Id>>,
    /// The outer scalars each region already receives.
    received: Vec<HashSet<Id>>,
    made: Vec<S>,
    local: Vec<crate::codegen::Namespace>,
    used: HashSet<String>,
    next: HashMap<&'static str, usize>,
}
impl Names {
    /// The scalar `name` that region `r` computes.
    fn make(&mut self, r: usize, name: &str, kind: i32) -> Count {
        self.region.push(r);
        self.made.push(S::named(name, kind));
        Scalar(self.region.len() - 1)
    }

    /// Hand `c` to region `r` through every region between its own and `r`.
    /// Both branches of a cond receive it, and each region that does reserves
    /// its name.
    fn receive(&mut self, g: &Graph, c: Count, r: usize) {
        let Scalar(id) = c else { return };
        if self.region[id] == r || self.received[r].contains(&id) {
            return;
        }
        let Some(caller) = self.caller[r] else { return };
        self.receive(g, c, self.region[caller]);
        let name = match g.nodes.get(id) {
            Some(n) => n.name.clone(),
            None => self.made[id - g.nodes.len()].symbol().unwrap().to_owned(),
        };
        for &r in &g.nodes[caller].children {
            self.claim(r, name.clone());
            self.received[r].insert(id);
        }
    }

    // FX retains names from erased nodes, including erased slot arithmetic.
    fn claim(&mut self, r: usize, mut name: String) -> String {
        let ns = &mut self.local[r];
        if let Some((prefix, suffix)) = name.rsplit_once('_') {
            if let Ok(v) = suffix.parse::<usize>() {
                let base = prefix.to_owned();
                let tally = ns.counts.entry(base.clone()).or_default();
                if ns.used.contains(&name) {
                    while ns.used.contains(&name) {
                        *tally += 1;
                        name = format!("{base}_{tally}")
                    }
                } else {
                    *tally = v
                }
            }
        }
        ns.used.insert(name.clone());
        name
    }
    fn at(&mut self, id: Id, base: &'static str) -> String {
        let name = self.fresh(base);
        self.claim(self.region[id], name)
    }

    fn fresh(&mut self, prefix: &'static str) -> String {
        let idx = self.next.entry(prefix).or_default();
        loop {
            let name = format!("{prefix}_{idx}");
            *idx += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}
struct Layer<'a> {
    g: &'a Graph,
    s: &'a mut Schedule,
    names: &'a mut Names,
    first: Id,
    streams: HashMap<Id, Vec<Agent>>,
    copies: HashMap<Id, (Vec<Id>, bool, bool)>,
    extra: &'a [(Id, Id)],
    written: HashSet<Id>,
    changed: HashMap<Id, HashSet<Key>>,
    counters: IndexMap<Agent, TensorBoxRef>,
    waited: Vec<Vec<Wait>>,
    memo: Vec<HashMap<(&'static str, [Count; 3]), Count>>,
    late: HashMap<(Id, Agent), Count>,
}
impl Layer<'_> {
    fn explore(&mut self, order: &[Id], outer: bool) -> Result<HashSet<Key>, String> {
        let mut changed = HashSet::new();
        for &i in order {
            let n = &self.g.nodes[i];
            if n.target == "loop" || (!outer && n.target == "cond") {
                for &child in &n.children {
                    let changes = self.explore(&self.g.regions[child], false)?;
                    changed.extend(&changes);
                    if n.target == "loop" {
                        self.changed.insert(i, changes);
                    }
                }
            } else if n.dma() || !n.units.is_empty() {
                let site = self.g.site(i)?;
                let post = site.post;
                if let Dma(root, load) = post {
                    let buffer = self.g.root[n.inputs[usize::from(!load)]];
                    if self.g.nodes[buffer].space == "DRAM" {
                        let shared = self.copies.entry(buffer).or_default();
                        shared.0.push(i);
                        shared.1 |= load;
                        shared.2 |= !load;
                    }
                    let v = self.streams.entry(root).or_default();
                    if !v.contains(&post) {
                        v.push(post)
                    }
                }
                changed.insert(Posts(post));
                for p in &site.accesses {
                    for (w, a) in touches(p) {
                        if w {
                            self.written.insert(a.root);
                        }
                        for j in 0..self.g.nodes[a.root].tiles() {
                            if a.index
                                .is_none_or(|x| matches!(x, Scalar(_)) || x == Number(j))
                            {
                                changed.insert(Slot(w, p.agent, a.root, j, post));
                            }
                        }
                    }
                }
                self.s.sites.insert(i, site);
            }
        }
        Ok(changed)
    }

    fn counter(&mut self, a: Agent) -> Result<TensorBoxRef, String> {
        if let Some(c) = self.counters.get(&a) {
            return Ok(c.clone());
        }
        let slot = self.counters.len();
        if slot >= INTRA_OP_COUNTER {
            return Err(format!(
                "counter limit exceeded at {}",
                self.g.nodes[self.first].name
            ));
        }
        let name = self.names.at(self.first, a.prefix());
        let b = TensorBox {
            node: name.clone(),
            dtype: "int64".into(),
            memory: Some(Memory {
                level: 1,
                address: slot as u64,
                partition: 0,
            }),
            ..Default::default()
        };
        let c = TensorBoxRef {
            r#box: Some(b.clone()),
            ..Default::default()
        };
        let mut alloc = Operation::cpu(
            &name,
            "voyager::alloc",
            &[
                (
                    "size",
                    Argument {
                        arg_type: Some(A::ScalarList(ScalarValueList::default())),
                    },
                ),
                (
                    "dtype",
                    Argument {
                        arg_type: Some(A::StrValue("int64".into())),
                    },
                ),
                ("space", S::index(0).into()),
                ("num_slots", S::index(0).into()),
            ],
        );
        alloc.output(&name, Out::TensorBox(b));
        let reset = Operation::cpu(
            &self.names.at(self.first, "zeros"),
            "voyager::zeros",
            &[("input", c.clone().into())],
        );
        self.s
            .before
            .entry(self.first)
            .or_default()
            .extend([alloc, reset]);
        self.counters.insert(a, c.clone());
        Ok(c)
    }
    /// `c` as the program names it.
    fn text(&self, c: Count) -> Result<S, String> {
        match c {
            Number(v) => Ok(S::index(v)),
            Scalar(id) if id < self.g.nodes.len() => self.g.scalar(&Arg::Value(id)),
            Scalar(id) => Ok(self.names.made[id - self.g.nodes.len()].clone()),
        }
    }
    fn wait_op(&mut self, at: Id, (agent, count): Wait) -> Result<Operation, String> {
        let counter = self.counter(agent)?;
        let threshold = self.text(count)?;
        Ok(Operation::cpu(
            &self.names.at(at, "async_wait"),
            "voyager::async_wait",
            &[("counter", counter.into()), ("threshold", threshold.into())],
        ))
    }
    fn waited(&self, w: &Wait) -> bool {
        self.waited.iter().any(|seq| seq.contains(w))
    }
    fn cpu_wait(&mut self, at: Id, w: Wait) -> Result<(), String> {
        if !self.waited(&w) {
            let op = self.wait_op(at, w)?;
            self.s.before.entry(at).or_default().push(op);
            self.waited.last_mut().unwrap().push(w);
        }
        Ok(())
    }
    /// `target` on `args`, computed before `at`; each region computes one once.
    fn scalar(&mut self, at: Id, target: &'static str, args: &[Count]) -> Result<Count, String> {
        let mut key = (target, [Number(0); 3]);
        key.1[..args.len()].copy_from_slice(args);
        if let Some(&c) = self.memo.last().unwrap().get(&key) {
            return Ok(c);
        }
        let keys: &[&str] = if target == "sym_ite" {
            &["b", "t", "f"]
        } else {
            &["input", "other"]
        };
        let mut operands = Vec::with_capacity(args.len());
        for (&k, &c) in keys.iter().zip(args) {
            operands.push((k, self.text(c)?.into()));
        }
        let name = self.names.at(at, target);
        let mut op = Operation::cpu(&name, target, &operands);
        let kind = if target == "eq" { 1 } else { 4 };
        op.output(&name, Out::Scalar(kind));
        self.s.before.entry(at).or_default().push(op);
        let made = self.names.make(self.names.region[at], &name, kind);
        self.memo.last_mut().unwrap().insert(key, made);
        Ok(made)
    }
    fn select(
        &mut self,
        i: Id,
        slot: Count,
        j: i64,
        v: Count,
        prev: Count,
    ) -> Result<Count, String> {
        let eq = self.scalar(i, "eq", &[slot, Number(j)])?;
        if v == prev {
            Ok(v)
        } else {
            self.scalar(i, "sym_ite", &[eq, v, prev])
        }
    }
    fn receive(&mut self, i: Id, c: Count) {
        self.names.receive(self.g, c, self.names.region[i])
    }
    fn producers(&mut self, i: Id, p: &Accesses, state: &State) -> Result<Vec<Wait>, String> {
        let reads = p
            .reads
            .iter()
            .filter(|a| self.written.contains(&a.root) && !p.writes.iter().any(|b| b.same(a)))
            .map(|a| (true, a));
        let lookups: Vec<_> = reads.chain(p.writes.iter().map(|a| (false, a))).collect();
        let mut sources = vec![];
        for &(w, a) in &lookups {
            if let Some(streams) = self.streams.get(&a.root) {
                for &s in streams {
                    if s != p.agent {
                        sources.push((s, w, a))
                    }
                }
            }
        }
        for u in UNITS {
            for &(w, a) in &lookups {
                sources.push((u, w, a))
            }
        }
        let mut found = vec![];
        for (u, w, a) in sources {
            for &post in if matches!(u, Dma(..)) {
                std::slice::from_ref(&u)
            } else {
                &UNITS[..]
            } {
                let get = |j| value(state, Slot(w, u, a.root, j, post));
                let count = self.g.nodes[a.root].tiles();
                for j in 0..count {
                    self.receive(i, get(j))
                }
                let mut add = |v| {
                    if v != Number(0) && !found.contains(&(post, v)) {
                        found.push((post, v))
                    }
                };
                match a.index {
                    None => {
                        for j in 0..count {
                            add(get(j))
                        }
                    }
                    Some(Number(j)) => add(get(j)),
                    Some(slot) => {
                        self.receive(i, slot);
                        let mut v = get(count - 1);
                        for j in (0..count - 1).rev() {
                            v = self.select(i, slot, j, get(j), v)?
                        }
                        add(v)
                    }
                }
            }
        }
        Ok(found)
    }
    fn post(&mut self, i: Id, site: &Site, state: &mut State) -> Result<(), String> {
        let post = site.post;
        let old = value(state, Posts(post));
        self.receive(i, old);
        let next = match old {
            Number(v) => Number(v + 1),
            _ => self.scalar(i, "add", &[old, Number(1)])?,
        };
        state.insert(Posts(post), next);
        for p in &site.accesses {
            for (w, a) in touches(p) {
                if let Some(slot) = a.index {
                    self.receive(i, slot);
                }
                for j in 0..self.g.nodes[a.root].tiles() {
                    let key = Slot(w, p.agent, a.root, j, post);
                    let v = match a.index {
                        Some(Number(k)) if k != j => continue,
                        Some(slot @ Scalar(_)) => {
                            let old = value(state, key);
                            self.receive(i, old);
                            self.select(i, slot, j, next, old)?
                        }
                        _ => next,
                    };
                    state.insert(key, v);
                }
            }
        }
        Ok(())
    }

    fn apply(&mut self, i: Id, state: &mut State) -> Result<(), String> {
        let site = self.s.sites[&i].clone();
        let mut waits = vec![];
        for p in &site.accesses {
            let mut queued = 0;
            for w in self.producers(i, p, state)? {
                let counter = self.counter(w.0)?;
                if matches!(p.agent, Dma(..) | Cpu) {
                    self.cpu_wait(i, w)?;
                } else if !self.waited(&w) {
                    queued += 1;
                    waits.push(CounterWait {
                        unit: p.agent.unit().into(),
                        counter: Some(counter),
                        threshold: Some(self.text(w.1)?),
                    });
                }
            }
            if queued > WAITS_PER_UNIT {
                return Err(format!(
                    "{}: more than {WAITS_PER_UNIT} waits on {}",
                    self.g.nodes[i].name,
                    p.agent.unit()
                ));
            }
        }
        for &(current, prior) in self.extra {
            if current != i {
                continue;
            }
            let stream = self.s.sites[&prior].post;
            let threshold = value(state, Posts(stream));
            if threshold == Number(0) {
                return Err(format!(
                    "{} waits for a DMA stream before its first post",
                    self.g.nodes[i].name
                ));
            }
            if !self.waited(&(stream, threshold)) {
                self.late.insert((i, stream), threshold);
            }
        }
        let post = self.counter(site.post)?;
        self.post(i, &site, state)?;
        if matches!(site.post, Dma(..)) {
            self.s.counters.insert(i, post);
        } else {
            self.names.fresh("commit_body");
            let name = self.names.at(i, "commit");
            self.s.commits.insert(
                i,
                (
                    name,
                    AsyncOp {
                        waits,
                        post: Some(post),
                        body: None,
                    },
                ),
            );
        }
        Ok(())
    }
    fn walk(&mut self, order: &[Id], state: &mut State, outer: bool) -> Result<(), String> {
        self.waited.push(vec![]);
        self.memo.push(HashMap::new());
        for &i in order {
            let n = &self.g.nodes[i];
            if n.target == "loop" {
                let mut keys: Vec<_> = self
                    .changed
                    .remove(&i)
                    .unwrap_or_default()
                    .into_iter()
                    .collect();
                keys.sort_by_cached_key(|k| k.order(self.g));
                let mut control = Control::default();
                let mut body = state.clone();
                // Both FX loop regions reserve parameter names, even though
                // the counted loop emits only its body.
                for &k in &keys {
                    self.receive(i, value(state, k));
                    self.names.fresh("ordinal");
                }
                let child = n.children[0];
                for &k in &keys {
                    let name = self.names.fresh("ordinal");
                    let initial = self.text(value(state, k))?;
                    body.insert(k, self.names.make(child, &name, 4));
                    control.initial.push(LoopIterArg {
                        name,
                        r#type: 4,
                        initial: Some(initial),
                    });
                }
                self.walk(&self.g.regions[child], &mut body, false)?;
                self.leave(i, &[(child, body)], &keys, state, control)?;
            } else if n.target == "cond" && !outer {
                let mut branches = [state.clone(), state.clone()];
                for (&r, sub) in n.children.iter().zip(&mut branches) {
                    self.walk(&self.g.regions[r], sub, false)?
                }
                let mut keys: Vec<_> = branches
                    .iter()
                    .flat_map(|b| {
                        b.iter()
                            .filter(|(k, v)| **v != value(state, **k))
                            .map(|(k, _)| *k)
                    })
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                keys.sort_by_cached_key(|k| k.order(self.g));
                let [yes, no] = branches;
                let bodies = [(n.children[0], yes), (n.children[1], no)];
                self.leave(i, &bodies, &keys, state, Control::default())?;
            } else if self.s.sites.contains_key(&i) {
                self.apply(i, state)?;
            } else if n.target == "aten::_local_scalar_dense"
                || n.target == "voyager::zeros"
                || n.cpu_scalar
                || (n.compute && !n.nop && !n.operator && n.target != "voyager::insert")
            {
                let mut p = Accesses::new(Cpu);
                if n.target == "voyager::zeros" {
                    if let Some(a) = self.g.access(n.inputs[0])? {
                        p.writes.push(a)
                    }
                } else {
                    for &j in &n.inputs {
                        if let Some(a) = self.g.access(j)? {
                            p.read(a)
                        }
                    }
                    for id in std::iter::once(i)
                        .chain(self.g.stores(i).iter().map(|&j| self.g.nodes[j].inputs[1]))
                    {
                        if let Some(a) = self.g.access(id)? {
                            p.writes.push(a)
                        }
                    }
                }
                for w in self.producers(i, &p, state)? {
                    self.cpu_wait(i, w)?
                }
                if !p.reads.is_empty() || !p.writes.is_empty() {
                    self.s.sites.insert(
                        i,
                        Site {
                            accesses: vec![p],
                            post: Cpu,
                        },
                    );
                }
            }
        }
        self.waited.pop();
        self.memo.pop();
        Ok(())
    }
    /// The regions of `i` yield the counts `keys`, and what follows `i` reads
    /// them off its results.
    fn leave(
        &mut self,
        i: Id,
        bodies: &[(usize, State)],
        keys: &[Key],
        state: &mut State,
        mut control: Control,
    ) -> Result<(), String> {
        for (r, body) in bodies {
            let mut yields = Vec::with_capacity(keys.len());
            for &k in keys {
                let c = value(body, k);
                self.names.receive(self.g, c, *r);
                yields.push(self.text(c)?)
            }
            control.yields.push(yields)
        }
        for &k in keys {
            let name = self.names.at(i, "getitem");
            state.insert(k, self.names.make(self.names.region[i], &name, 4));
            control.results.push(name)
        }
        self.s.control.insert(i, control);
        Ok(())
    }
    /// The waits the replay asked for, then every counter at its total.
    fn finish(&mut self, last: Id, state: &State) -> Result<(), String> {
        for &(i, prior) in self.extra {
            let Some(stream) = self.s.sites.get(&prior).map(|site| site.post) else {
                continue;
            };
            if let Some(threshold) = self.late.remove(&(i, stream)) {
                let op = self.wait_op(i, (stream, threshold))?;
                self.s.before.entry(i).or_default().push(op);
            }
        }
        let mut agents: Vec<_> = self.counters.keys().copied().collect();
        agents.sort_by_key(|a| !matches!(a, Dma(..)));
        for a in agents {
            let total = value(state, Posts(a));
            if total != Number(0) {
                let op = self.wait_op(last, (a, total))?;
                self.s.after.entry(last).or_default().push(op);
            }
        }
        Ok(())
    }
}
impl Graph {
    pub fn synchronize(&self, extra: &[(Id, Id)]) -> Result<Schedule, String> {
        let mut s = Schedule::default();
        let mut region = vec![0; self.nodes.len()];
        let mut caller = vec![None; self.regions.len()];
        for (r, nodes) in self.regions.iter().enumerate() {
            for &i in nodes {
                region[i] = r;
                for &child in &self.nodes[i].children {
                    caller[child] = Some(i)
                }
            }
        }
        let mut names = Names {
            region,
            caller,
            received: vec![HashSet::new(); self.regions.len()],
            made: vec![],
            local: self.namespaces.clone(),
            used: self.used.clone(),
            next: HashMap::new(),
        };
        let mut regions = vec![0];
        for &i in &self.regions[0] {
            if self.nodes[i].target == "cond" {
                regions.extend(&self.nodes[i].children)
            }
        }
        for r in regions {
            let order = &self.regions[r];
            for seq in order.chunk_by(|&a, &b| self.nodes[a].scope == self.nodes[b].scope) {
                if self.nodes[seq[0]].scope.is_none()
                    || !seq.iter().any(|&i| {
                        let n = &self.nodes[i];
                        n.dma() || n.target == "loop" || !n.units.is_empty()
                    })
                {
                    continue;
                }
                let mut layer = Layer {
                    g: self,
                    s: &mut s,
                    names: &mut names,
                    first: seq[0],
                    streams: HashMap::new(),
                    copies: HashMap::new(),
                    extra,
                    written: HashSet::new(),
                    changed: HashMap::new(),
                    counters: IndexMap::new(),
                    waited: vec![],
                    memo: vec![],
                    late: HashMap::new(),
                };
                let mut state = State::new();
                layer.explore(seq, true)?;
                for (copies, reads, writes) in layer.copies.values() {
                    if *reads && *writes {
                        layer.s.shared.extend(copies);
                    }
                }
                layer.walk(seq, &mut state, true)?;
                layer.finish(*seq.last().unwrap(), &state)?;
            }
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if n.dma() && !s.counters.contains_key(&i) {
                return Err(format!("{} has no counter", n.name));
            }
        }
        Ok(s)
    }
}
