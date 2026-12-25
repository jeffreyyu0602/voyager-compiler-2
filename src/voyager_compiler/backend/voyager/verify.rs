//! Every post retains its transitive dependencies until the CPU observes it.
//! The verifier executes scalar control flow. No tensor data is needed.
use crate::estimator::{
    scalar::{Scalar, Slot},
    Cmd, Id, Program, Transfer,
};
use crate::program::{OpId, ValueId};
use crate::sync::Agent;
use std::collections::{BTreeMap, HashMap};
type Clock = Vec<(i64, i64)>;

pub struct Span {
    pub root: ValueId,
    pub slot: Option<Slot>,
    pub depth: i64,
    pub write: bool,
    pub agent: Agent,
}
#[derive(Clone, Copy)]
struct Producer {
    node: Id,
    counter: i64,
    count: i64,
    copy: bool,
}

#[derive(Default, Clone)]
struct Interval {
    end: i64,
    writer: Option<Producer>,
    readers: Vec<Producer>,
}

#[derive(Clone, Default)]
struct Storage(BTreeMap<i64, Interval>);

impl Storage {
    fn split(&mut self, pos: i64) {
        if let Some((_, it)) = self.0.range_mut(..pos).next_back() {
            if it.end > pos {
                let right = it.clone();
                it.end = pos;
                self.0.insert(pos, right);
            }
        }
    }

    fn record(&mut self, start: i64, end: i64, write: bool, p: Option<Producer>) {
        self.split(start);
        self.split(end);
        let mut pos = start;
        while pos < end {
            let next = self
                .0
                .range(pos..end)
                .next()
                .map(|(&k, _)| k)
                .unwrap_or(end);
            let it = self.0.entry(pos).or_insert_with(|| Interval {
                end: next,
                ..Default::default()
            });
            if write {
                it.writer = p;
                it.readers.clear();
            } else if let Some(p) = p {
                it.readers.push(p);
            }
            pos = it.end;
        }
    }

    fn overlap(&self, start: i64, end: i64) -> impl Iterator<Item = &Interval> {
        // Include the predecessor only when it crosses the left edge.
        let first = self
            .0
            .range(..start)
            .next_back()
            .filter(|(_, it)| it.end > start);
        first
            .into_iter()
            .chain(self.0.range(start..end))
            .map(|(_, it)| it)
    }
}

fn learn(dst: &mut Clock, key: i64, count: i64) {
    if let Some((_, known)) = dst.iter_mut().find(|(k, _)| *k == key) {
        *known = (*known).max(count)
    } else {
        dst.push((key, count))
    }
}
#[derive(Default, Clone)]
struct Counter {
    posted: i64,
    seen: i64,
    history: BTreeMap<i64, Clock>,
}
#[derive(Clone, Default)]
struct State {
    v: Vec<Scalar>,
    counters: HashMap<i64, Counter>,
    storage: HashMap<ValueId, Storage>,
}
impl State {
    fn merge(&self, clock: &mut Clock, key: i64, count: i64) {
        if count <= 0 {
            return;
        }
        let counter = &self.counters[&key];
        if count <= counter.seen {
            return;
        }
        for &(k, c) in &counter.history[&count] {
            learn(clock, k, c)
        }
    }
    fn wait(&mut self, key: i64, count: i64) {
        let mut clock = Vec::new();
        self.merge(&mut clock, key, count);
        for (k, n) in clock {
            let c = &mut self.counters.get_mut(&k).unwrap();
            c.seen = c.seen.max(n);
            while c.history.first_key_value().is_some_and(|(p, _)| *p <= n) {
                c.history.pop_first();
            }
        }
    }
    fn post(&mut self, node: Id, key: i64, copy: bool, mut clock: Clock) -> Producer {
        let counter = self.counters.entry(key).or_default();
        if let Some((_, prev)) = counter.history.last_key_value() {
            for &(k, c) in prev {
                learn(&mut clock, k, c)
            }
        }
        counter.posted += 1;
        let count = counter.posted;
        learn(&mut clock, key, count);
        counter.history.insert(count, clock);
        Producer {
            node,
            counter: key,
            count,
            copy,
        }
    }
    fn covered(&self, p: Producer, waits: &[(i64, i64)], stream: Option<i64>) -> bool {
        (p.copy && stream == Some(p.counter))
            || self.counters[&p.counter].seen >= p.count
            || waits.iter().any(|&(k, c)| k == p.counter && c >= p.count)
    }
    fn threshold(&self, p: &Program, id: Id, key: i64, slot: Slot) -> Result<i64, String> {
        let count = self.v[slot]
            .integer()
            .map_err(|_| "nonintegral threshold")?;
        let posted = self.counters.get(&key).map_or(0, |c| c.posted);
        if count > posted {
            return Err(format!(
                "{} waits for counter {key} at {posted} to reach {count}",
                p.nodes[id].name
            ));
        }
        Ok(count)
    }
    fn dispatch(
        &mut self,
        p: &Program,
        id: Id,
        post: Option<i64>,
        copy: bool,
        waits: &[(usize, i64, Slot)],
        check: bool,
    ) -> Result<Option<Producer>, String> {
        let mut clocks = [Clock::new(), Clock::new()];
        for &(lane, key, s) in waits {
            self.merge(&mut clocks[lane], key, self.threshold(p, id, key, s)?);
        }
        let mut accesses = vec![];
        if check {
            for a in p.access.get(&id).into_iter().flatten() {
                let (lo, hi) = if let Some(s) = a.slot {
                    let j = self.v[s].integer().map_err(|_| "noninteger slot")?;
                    if !(0..a.depth).contains(&j) {
                        return Err(format!(
                            "{} addresses slot {j} of {}",
                            p.nodes[id].name, a.depth
                        ));
                    }
                    (j, j + 1)
                } else {
                    (0, a.depth)
                };
                let clock = &clocks[usize::from(a.agent == Agent::Vector)];
                if let Some(data) = self.storage.get(&a.root) {
                    for span in data.overlap(lo, hi) {
                        for (old, write) in span.dependencies(a.write) {
                            if !self.covered(old, clock, if copy { post } else { None }) {
                                return Err(format!("{} {} buffer {} slot {lo} without waiting for {} to {} it at post {}",
                                    p.nodes[id].name,if a.write{"writes"}else{"reads"},a.root,p.nodes[old.node].name,if write{"write"}else{"read"},old.count));
                            }
                        }
                    }
                }
                accesses.push((a.root, lo, hi, a.write));
            }
        }
        let producer = post.map(|key| {
            let [mut known, vector] = clocks;
            for (k, c) in vector {
                learn(&mut known, k, c)
            }
            self.post(id, key, copy, known)
        });
        for (root, a, b, write) in accesses {
            if write || producer.is_some() {
                self.storage
                    .entry(root)
                    .or_default()
                    .record(a, b, write, producer)
            }
        }
        Ok(producer)
    }
    fn copy(&mut self, p: &Program, t: &Transfer, audit: &mut Audit) -> Result<(), String> {
        if !t.shared {
            self.dispatch(p, t.node, t.post, true, &[], audit.check)?;
            return Ok(());
        }
        let copy = p.nodes[t.node].from;
        for i in 0..audit.waits.get(&copy).map_or(0, Vec::len) {
            let key = audit.waits[&copy][i];
            let posted = self.counters.get(&key).map_or(0, |c| c.posted);
            self.wait(key, posted);
        }
        let runs = t.runs(&self.v)?;
        let mut needed = Vec::new();
        if let Some(data) = self.storage.get(&t.root) {
            runs.each(|start, end| {
                for item in data.overlap(start, end) {
                    for (producer, _) in item.dependencies(!t.read) {
                        if !self.covered(producer, &[], t.post)
                            && !needed
                                .iter()
                                .any(|v: &Producer| v.counter == producer.counter)
                        {
                            needed.push(producer)
                        }
                    }
                }
            });
        }
        for old in needed {
            if audit.check {
                return Err(format!(
                    "{} overlaps {} in DRAM without a wait",
                    p.nodes[t.node].name, p.nodes[old.node].name
                ));
            }
            audit.order.push((copy, p.nodes[old.node].from));
            audit.waits.entry(copy).or_default().push(old.counter);
            self.wait(old.counter, self.counters[&old.counter].posted);
        }
        let producer = self.dispatch(p, t.node, t.post, true, &[], audit.check)?;
        let data = self.storage.entry(t.root).or_default();
        runs.each(|a, b| data.record(a, b, !t.read, producer));
        Ok(())
    }
    fn bind(&mut self, dest: &[Slot], src: &[Slot]) {
        for (&d, &s) in dest.iter().zip(src) {
            self.v[d] = self.v[s]
        }
    }
}
impl Interval {
    fn dependencies(&self, write: bool) -> impl Iterator<Item = (Producer, bool)> + '_ {
        self.writer.into_iter().map(|p| (p, true)).chain(
            self.readers
                .iter()
                .filter(move |_| write)
                .map(|&p| (p, false)),
        )
    }
}
struct Audit {
    check: bool,
    /// Each copy that needs a wait, with a copy of the stream it waits for.
    order: Vec<(OpId, OpId)>,
    /// The counters each such copy waits on from then on.
    waits: HashMap<OpId, Vec<i64>>,
}
impl Audit {
    // Only unresolved tensor predicates fork the state. Keep every alternative
    // through the parent continuation, including later loop iterations.
    fn region(&mut self, p: &Program, ops: &[Cmd], states: &mut Vec<State>) -> Result<(), String> {
        for op in ops {
            match op {
                Cmd::Loop(l) => {
                    for s in states.iter_mut() {
                        s.bind(&l.args, &l.initial)
                    }
                    let mut carry = Vec::with_capacity(l.args.len());
                    for step in 0..l.trips {
                        self.region(p, &l.block.body, states).map_err(|e| {
                            format!("{} iteration {step}: {e}", p.nodes[l.node].name)
                        })?;
                        for s in states.iter_mut() {
                            carry.clear();
                            carry.extend(l.block.yields.iter().map(|&i| s.v[i]));
                            for (&i, &value) in l.args.iter().zip(&carry) {
                                s.v[i] = value
                            }
                        }
                    }
                    for s in states.iter_mut() {
                        s.bind(&l.results, &l.args)
                    }
                }
                Cmd::If(b) => {
                    let arm = |this: &mut Self,
                               side: usize,
                               paths: &mut Vec<State>|
                     -> Result<(), String> {
                        let block = &b.arms[side];
                        this.region(p, &block.body, paths)?;
                        for s in paths {
                            s.bind(&b.outputs, &block.yields)
                        }
                        Ok(())
                    };
                    if let Some(slot) = b.pred {
                        let side = usize::from(!states[0].v[slot].truth());
                        if states
                            .iter()
                            .all(|s| usize::from(!s.v[slot].truth()) == side)
                        {
                            arm(self, side, states)?
                        } else {
                            let (mut yes, mut no): (Vec<_>, Vec<_>) =
                                states.drain(..).partition(|s| s.v[slot].truth());
                            arm(self, 0, &mut yes)?;
                            arm(self, 1, &mut no)?;
                            states.extend(yes);
                            states.extend(no);
                        }
                    } else {
                        let mut yes = states.clone();
                        arm(self, 0, &mut yes)?;
                        arm(self, 1, states)?;
                        states.extend(yes);
                    }
                }
                _ => {
                    for s in states.iter_mut() {
                        match op {
                            Cmd::Calc(c) => c.run(&mut s.v)?,
                            Cmd::Wait(id, key, i) => s.wait(*key, s.threshold(p, *id, *key, *i)?),
                            Cmd::Commit(d) => {
                                s.dispatch(p, d.node, Some(d.post), false, &d.waits, self.check)?;
                            }
                            Cmd::Dma(t) if t.post.is_some() => s.copy(p, t, self)?,
                            Cmd::Touch(id) | Cmd::Cpu(id, _) => {
                                s.dispatch(p, *id, None, false, &[], self.check)?;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
fn audit(p: &Program, check: bool) -> Result<Vec<(OpId, OpId)>, String> {
    let mut a = Audit {
        check,
        order: vec![],
        waits: HashMap::new(),
    };
    let mut paths = vec![State {
        v: p.initial.clone(),
        ..Default::default()
    }];
    a.region(p, &p.code, &mut paths)?;
    if check {
        for path in paths {
            for (key, c) in path.counters {
                if c.seen < c.posted {
                    return Err(format!(
                        "counter {key} ended at {}, waited only through {}",
                        c.posted, c.seen
                    ));
                }
            }
        }
    }
    Ok(a.order)
}
pub fn dram_waits(p: &Program) -> Result<Vec<(OpId, OpId)>, String> {
    audit(p, false)
}
pub fn check(p: &Program) -> Result<(), String> {
    audit(p, true).map(|_| ())
}
