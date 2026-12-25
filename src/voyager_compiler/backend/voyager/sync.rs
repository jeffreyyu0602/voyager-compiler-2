//! Derive counter dependencies on a program with loop nests. A slot remembers
//! both its last write (for readers) and its last access (for the next writer).
use crate::codegen::pb::{argument::ArgType as A, output::ResultType as Out, Memory as Place, *};
use crate::hardware::INTRA_OP_COUNTER;
use crate::memory::MemoryPlan;
use crate::plan::Units;
use crate::program::{Arg, BodyId, Memory, OpId, OpKind, Program, ValueId};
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
    pub before: HashMap<OpId, Vec<Operation>>,
    pub after: HashMap<OpId, Vec<Operation>>,
    pub counters: HashMap<OpId, TensorBoxRef>,
    pub commits: HashMap<OpId, (String, AsyncOp)>,
    pub control: HashMap<OpId, Control>,
    pub sites: HashMap<OpId, Site>,
    pub shared: HashSet<OpId>,
}

#[derive(Clone, Copy, Hash, Eq, PartialEq, Debug)]
pub enum Agent {
    Matrix,
    Vector,
    /// The copies of a buffer: into it, or out of it.
    Dma(ValueId, bool),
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
    fn order(self, program: &Program) -> String {
        match self {
            Dma(i, load) => format!(
                "_Stream(buffer={}, load={})",
                program.values[i].name,
                if load { "True" } else { "False" }
            ),
            _ => format!("'{}'", self.unit()),
        }
    }
}
#[derive(Clone, Debug)]
pub struct Access {
    pub root: ValueId,
    /// How many slots the buffer has.
    pub slots: i64,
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
/// A program whose tensors have their places.
#[derive(Clone, Copy)]
struct Placed<'a> {
    program: &'a Program,
    memory: &'a MemoryPlan,
}
impl Placed<'_> {
    /// How many tiles a buffer holds in turn.
    fn slots(&self, buffer: ValueId) -> i64 {
        let maker = self.program.maker(buffer).map(|op| &self.program[op].kind);
        match maker {
            Some(OpKind::Buffer { slots, .. }) => (*slots).max(1),
            _ => 1,
        }
    }

    /// The buffer in the scratchpad a value lies in, and the slot when it lies
    /// in one.
    fn access(&self, value: ValueId) -> Result<Option<Access>, String> {
        let root = self.memory.buffer[value];
        if self.program.values[root].memory != Memory::Chip {
            return Ok(None);
        }
        let slots = self.slots(root);
        if slots == 1 {
            return Ok(Some(Access {
                root,
                slots,
                slot: Some(S::index(0)),
                index: Some(Number(0)),
            }));
        }
        let rank = self.program.shape(root).len();
        let mut part = Some(value);
        while let Some(value) = part {
            let maker = self.program.maker(value).map(|op| &self.program[op]);
            if let Some(OpKind::Window { sizes, dropped, .. }) = maker.map(|op| &op.kind) {
                let starts = maker.map_or(&[][..], |op| op.args.get("offsets").items());
                if let (true, [0], Some(pick)) = (sizes.len() == rank, &dropped[..], starts.first())
                {
                    return Ok(Some(Access {
                        root,
                        slots,
                        slot: Some(self.program.scalar(pick)?),
                        index: pick.id().map(Scalar).or(pick.int().map(Number)),
                    }));
                }
            }
            part = self.program.lies_in(value);
        }
        Ok(Some(Access {
            root,
            slots,
            slot: None,
            index: None,
        }))
    }

    /// The windows an op's results are stored in, in the order of the stores.
    fn windows(&self, results: &[ValueId]) -> Vec<ValueId> {
        let mut stores: Vec<_> = results
            .iter()
            .filter_map(|&v| self.memory.stores[v])
            .collect();
        stores.sort_unstable();
        stores.into_iter().map(|(_, window)| window).collect()
    }

    /// What a copy or a dispatch reads and writes, by unit; None for any other
    /// op.
    fn site(&self, id: OpId) -> Result<Option<Site>, String> {
        let op = &self.program[id];
        let pass = match &op.kind {
            OpKind::Load(_) | OpKind::Store(_) => return self.copy_site(id).map(Some),
            OpKind::Pass(pass) if pass.units != Units::default() => pass,
            _ => return Ok(None),
        };
        let prims: Vec<_> = self.program.prims(pass.body).collect();
        let matrix = if pass.units.product.is_some() || pass.units.sparse {
            let product = |&op: &OpId| {
                let kind = &self.program[op].kind;
                kind.is_product() || matches!(kind, OpKind::SparseProduct)
            };
            let matrix = prims.iter().copied().find(product);
            Some(matrix.ok_or_else(|| format!("{} has no matrix operation", op.name))?)
        } else {
            None
        };
        let direct = matrix.is_some() && matrix == prims.last().copied() && !pass.units.sparse;
        let post = if direct { Matrix } else { Vector };
        let mut classes = [None, None];
        for prim in prims {
            let k = usize::from(matrix != Some(prim));
            let accesses = classes[k].get_or_insert_with(|| Accesses::new(UNITS[k]));
            for input in self.program[prim].operands() {
                if let Some(a) = self.access(input)? {
                    accesses.read(a)
                }
            }
        }
        let writer = classes[usize::from(!direct)].get_or_insert_with(|| Accesses::new(post));
        for &(_, scratch) in &pass.scratch {
            let a = self
                .access(scratch)?
                .ok_or("scratch buffer must be on chip")?;
            writer.read(a.clone());
            writer.writes.push(a);
        }
        for window in self.windows(&op.results) {
            let a = self
                .access(window)?
                .ok_or_else(|| format!("{} writes outside the scratchpad", op.name))?;
            if !writer.writes.iter().any(|b| b.same(&a)) {
                writer.writes.push(a)
            }
        }
        Ok(Some(Site {
            accesses: classes.into_iter().flatten().collect(),
            post,
        }))
    }

    fn copy_site(&self, id: OpId) -> Result<Site, String> {
        let op = &self.program[id];
        let load = matches!(op.kind, OpKind::Load(_));
        let side = |name| match op.args.get(name).id() {
            Some(v) => self.access(v),
            None => Ok(None),
        };
        let (source, target) = (side("src")?, side("dst")?);
        let tile = if load { &target } else { &source };
        let tile = tile
            .as_ref()
            .ok_or_else(|| format!("{} has no scratchpad operand", op.name))?;
        let post = Dma(tile.root, load);
        Ok(Site {
            post,
            accesses: vec![Accesses {
                agent: post,
                reads: source.into_iter().collect(),
                writes: target.into_iter().collect(),
            }],
        })
    }

    /// What an op the CPU runs reads and writes in the scratchpad; None for one
    /// that computes nothing.
    fn cpu_site(&self, id: OpId) -> Result<Option<Accesses>, String> {
        let op = &self.program[id];
        let runs = matches!(
            op.kind,
            OpKind::ReadNumber | OpKind::Host { computes: true } | OpKind::Pass(_)
        );
        if !runs && !self.program.is_scalar_work(id) {
            return Ok(None);
        }
        let mut accesses = Accesses::new(Cpu);
        for v in self.program.reads(id) {
            if let Some(a) = self.access(v)? {
                accesses.read(a)
            }
        }
        for v in op.results.iter().copied().chain(self.windows(&op.results)) {
            if let Some(a) = self.access(v)? {
                accesses.writes.push(a)
            }
        }
        Ok(Some(accesses))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Posts(Agent),
    Slot(bool, Agent, ValueId, i64, Agent),
}
use Key::*;
impl Key {
    fn order(self, program: &Program) -> String {
        match self {
            Posts(a) => format!("posts, {}", a.order(program)),
            Slot(w, a, i, j, p) => format!(
                "{}, {}, {}, {}, {}",
                if w { "write" } else { "touch" },
                a.order(program),
                program.values[i].name,
                j,
                p.order(program)
            ),
        }
    }
}
/// A count of posts or the slot a step picks: a constant, or a scalar of the
/// program. The scalars this pass makes are numbered after the program's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Count {
    Number(i64),
    Scalar(ValueId),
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
/// The names and the scalars this pass gives.
struct Names {
    /// The number of values the program has.
    given: usize,
    made: Vec<S>,
    used: HashSet<String>,
    next: HashMap<&'static str, usize>,
}
impl Names {
    fn new(program: &Program) -> Self {
        let run = program.run_order();
        let ops = run.iter().map(|&(_, op)| &program[op].name);
        let values = program.values.iter().map(|value| &value.name);
        Self {
            given: program.values.len(),
            made: vec![],
            used: ops.chain(values).cloned().collect(),
            next: HashMap::new(),
        }
    }

    /// The scalar `name` that the CPU computes.
    fn make(&mut self, name: &str, kind: i32) -> Count {
        self.made.push(S::named(name, kind));
        Scalar(self.given + self.made.len() - 1)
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
    program: &'a Program,
    placed: Placed<'a>,
    s: &'a mut Schedule,
    names: &'a mut Names,
    first: OpId,
    streams: HashMap<ValueId, Vec<Agent>>,
    /// The copies of each DRAM tensor, whether one loads and whether one stores.
    copies: HashMap<ValueId, (Vec<OpId>, bool, bool)>,
    extra: &'a [(OpId, OpId)],
    written: HashSet<ValueId>,
    changed: HashMap<OpId, HashSet<Key>>,
    counters: IndexMap<Agent, TensorBoxRef>,
    waited: Vec<Vec<Wait>>,
    memo: Vec<HashMap<(&'static str, [Count; 3]), Count>>,
    late: HashMap<(OpId, Agent), Count>,
}
impl Layer<'_> {
    fn explore(&mut self, order: &[OpId], outer: bool) -> Result<HashSet<Key>, String> {
        let mut changed = HashSet::new();
        for &i in order {
            let op = &self.program[i];
            let looped = matches!(op.kind, OpKind::Loop { .. });
            if looped || (!outer && matches!(op.kind, OpKind::Branch { .. })) {
                for body in op.bodies() {
                    let changes = self.explore(&self.program.bodies[body].order, false)?;
                    changed.extend(&changes);
                    if looped {
                        self.changed.insert(i, changes);
                    }
                }
                continue;
            }
            let Some(site) = self.placed.site(i)? else {
                continue;
            };
            let post = site.post;
            if let Dma(root, load) = post {
                let outside = op.args.get(if load { "src" } else { "dst" }).id();
                let outside = outside.map(|v| self.placed.memory.buffer[v]);
                let in_dram = |&v: &ValueId| self.program.values[v].memory == Memory::Dram;
                if let Some(tensor) = outside.filter(in_dram) {
                    let shared = self.copies.entry(tensor).or_default();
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
                    for j in 0..a.slots {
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
                self.program[self.first].name
            ));
        }
        let name = self.names.fresh(a.prefix());
        let b = TensorBox {
            node: name.clone(),
            dtype: "int64".into(),
            memory: Some(Place {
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
            &self.names.fresh("zeros"),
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
            Scalar(id) => match id.checked_sub(self.names.given) {
                Some(made) => Ok(self.names.made[made].clone()),
                None => self.program.scalar(&Arg::Value(id)),
            },
        }
    }
    fn wait_op(&mut self, (agent, count): Wait) -> Result<Operation, String> {
        let counter = self.counter(agent)?;
        let threshold = self.text(count)?;
        Ok(Operation::cpu(
            &self.names.fresh("async_wait"),
            "voyager::async_wait",
            &[("counter", counter.into()), ("threshold", threshold.into())],
        ))
    }
    fn waited(&self, w: &Wait) -> bool {
        self.waited.iter().any(|seq| seq.contains(w))
    }
    fn cpu_wait(&mut self, at: OpId, w: Wait) -> Result<(), String> {
        if !self.waited(&w) {
            let op = self.wait_op(w)?;
            self.s.before.entry(at).or_default().push(op);
            self.waited.last_mut().unwrap().push(w);
        }
        Ok(())
    }
    /// `target` on `args`, computed before `at`; each region computes one once.
    fn scalar(&mut self, at: OpId, target: &'static str, args: &[Count]) -> Result<Count, String> {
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
        let name = self.names.fresh(target);
        let mut op = Operation::cpu(&name, target, &operands);
        let kind = if target == "eq" { 1 } else { 4 };
        op.output(&name, Out::Scalar(kind));
        self.s.before.entry(at).or_default().push(op);
        let made = self.names.make(&name, kind);
        self.memo.last_mut().unwrap().insert(key, made);
        Ok(made)
    }
    fn select(
        &mut self,
        i: OpId,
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
    fn producers(&mut self, i: OpId, p: &Accesses, state: &State) -> Result<Vec<Wait>, String> {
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
                let count = a.slots;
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
    fn post(&mut self, i: OpId, site: &Site, state: &mut State) -> Result<(), String> {
        let post = site.post;
        let old = value(state, Posts(post));
        let next = match old {
            Number(v) => Number(v + 1),
            _ => self.scalar(i, "add", &[old, Number(1)])?,
        };
        state.insert(Posts(post), next);
        for p in &site.accesses {
            for (w, a) in touches(p) {
                for j in 0..a.slots {
                    let key = Slot(w, p.agent, a.root, j, post);
                    let v = match a.index {
                        Some(Number(k)) if k != j => continue,
                        Some(slot @ Scalar(_)) => {
                            let old = value(state, key);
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

    fn apply(&mut self, i: OpId, state: &mut State) -> Result<(), String> {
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
                    self.program[i].name,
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
                    self.program[i].name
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
            let name = self.names.fresh("commit");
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
    fn walk(&mut self, order: &[OpId], state: &mut State, outer: bool) -> Result<(), String> {
        self.waited.push(vec![]);
        self.memo.push(HashMap::new());
        let program = self.program;
        for &i in order {
            match program[i].kind {
                OpKind::Loop { body: child, .. } => {
                    let changed = self.changed.remove(&i).unwrap_or_default();
                    let mut keys: Vec<_> = changed.into_iter().collect();
                    keys.sort_by_cached_key(|k| k.order(program));
                    let mut control = Control::default();
                    let mut body = state.clone();
                    for &k in &keys {
                        let name = self.names.fresh("ordinal");
                        let initial = self.text(value(state, k))?;
                        body.insert(k, self.names.make(&name, 4));
                        control.initial.push(LoopIterArg {
                            name,
                            r#type: 4,
                            initial: Some(initial),
                        });
                    }
                    self.walk(&program.bodies[child].order, &mut body, false)?;
                    self.leave(i, &[body], &keys, state, control)?;
                }
                OpKind::Branch { yes, no } if !outer => {
                    let mut branches = [state.clone(), state.clone()];
                    for (body, state) in [yes, no].into_iter().zip(&mut branches) {
                        self.walk(&program.bodies[body].order, state, false)?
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
                    keys.sort_by_cached_key(|k| k.order(program));
                    self.leave(i, &branches, &keys, state, Control::default())?;
                }
                _ if self.s.sites.contains_key(&i) => self.apply(i, state)?,
                _ => {
                    let Some(accesses) = self.placed.cpu_site(i)? else {
                        continue;
                    };
                    for w in self.producers(i, &accesses, state)? {
                        self.cpu_wait(i, w)?
                    }
                    if !accesses.reads.is_empty() || !accesses.writes.is_empty() {
                        let accesses = vec![accesses];
                        let post = Cpu;
                        self.s.sites.insert(i, Site { accesses, post });
                    }
                }
            }
        }
        self.waited.pop();
        self.memo.pop();
        Ok(())
    }
    /// The bodies of `i` yield the counts `keys`, and what follows `i` reads
    /// them off its results.
    fn leave(
        &mut self,
        i: OpId,
        bodies: &[State],
        keys: &[Key],
        state: &mut State,
        mut control: Control,
    ) -> Result<(), String> {
        for body in bodies {
            let yields = keys.iter().map(|&k| self.text(value(body, k)));
            control.yields.push(yields.collect::<Result<_, _>>()?);
        }
        for &k in keys {
            let name = self.names.fresh("getitem");
            let made = self.names.make(&name, 4);
            state.insert(k, made);
            control.results.push(name)
        }
        self.s.control.insert(i, control);
        Ok(())
    }
    /// The waits the replay asked for, then every counter at its total.
    fn finish(&mut self, last: OpId, state: &State) -> Result<(), String> {
        for &(i, prior) in self.extra {
            let Some(stream) = self.s.sites.get(&prior).map(|site| site.post) else {
                continue;
            };
            if let Some(threshold) = self.late.remove(&(i, stream)) {
                let op = self.wait_op((stream, threshold))?;
                self.s.before.entry(i).or_default().push(op);
            }
        }
        let mut agents: Vec<_> = self.counters.keys().copied().collect();
        agents.sort_by_key(|a| !matches!(a, Dma(..)));
        for a in agents {
            let total = value(state, Posts(a));
            if total != Number(0) {
                let op = self.wait_op((a, total))?;
                self.s.after.entry(last).or_default().push(op);
            }
        }
        Ok(())
    }
}
impl Schedule {
    /// Adds the counters, waits and posts of every layer. Each copy of `extra`
    /// also waits for all posts so far of the stream of the copy next to it.
    pub fn new(
        program: &Program,
        memory: &MemoryPlan,
        extra: &[(OpId, OpId)],
    ) -> Result<Self, String> {
        let mut s = Self::default();
        let mut names = Names::new(program);
        // A branch of the model has the layers of its sides in it.
        let sides = program.main().order.iter().flat_map(|&op| {
            let op = &program[op];
            let sides = matches!(op.kind, OpKind::Branch { .. }).then(|| op.bodies());
            sides.into_iter().flatten()
        });
        for body in std::iter::once(0).chain(sides) {
            let order = &program.bodies[body].order;
            for seq in order.chunk_by(|&a, &b| program[a].layer == program[b].layer) {
                let on_chip = seq.iter().any(|&op| {
                    matches!(
                        program[op].kind,
                        OpKind::Load(_) | OpKind::Store(_) | OpKind::Loop { .. } | OpKind::Pass(_)
                    )
                });
                let (Some(_), Some(&last), true) = (program[seq[0]].layer, seq.last(), on_chip)
                else {
                    continue;
                };
                let mut layer = Layer {
                    program,
                    placed: Placed { program, memory },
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
                layer.finish(last, &state)?;
            }
        }
        for (_, id) in program.run_order() {
            let op = &program[id];
            let copy = matches!(op.kind, OpKind::Load(_) | OpKind::Store(_));
            if copy && !s.counters.contains_key(&id) {
                return Err(format!("{} has no counter", op.name));
            }
        }
        Ok(s)
    }

    /// The op of the program that each op the IR has for a body comes from, by
    /// name.
    pub fn origins<'a>(&'a self, program: &'a Program, body: BodyId) -> HashMap<&'a str, OpId> {
        let mut origins = HashMap::new();
        for &id in &program.bodies[body].order {
            origins.insert(&*program[id].name, id);
            let around = [self.before.get(&id), self.after.get(&id)];
            for op in around.into_iter().flatten().flatten() {
                origins.insert(&op.name, id);
            }
            if let Some((name, _)) = self.commits.get(&id) {
                origins.insert(name, id);
            }
        }
        origins
    }
}
