//! CPU and accelerator clocks, params queues and counter dependencies.
//! Timings are shared with the reporting stage.

use super::dram::Price;
use crate::hardware::{
    CPU_SYNC_COMMAND_CYCLES, MATRIX_DEPTH, MATRIX_WRITE_CYCLES, VECTOR_DEPTH, VECTOR_WRITE_CYCLES,
};
use std::collections::{BTreeMap, VecDeque};

// Lanes 0 and 1 are the MMA and MVM engines (`Terms::engine`). A matrix pass
// may also use the SpMM params path. The two paths start together.
const SPMM: usize = 2;
const VECTOR: usize = 3;
const DRAM: usize = 4;
const CONTROL: usize = 5;
const DEPTH: [usize; 4] = [MATRIX_DEPTH, MATRIX_DEPTH, MATRIX_DEPTH, VECTOR_DEPTH];

// Offsets into `Resources::clocks`. Each matrix-class lane has two
// handshakes, followed by the vector lane's one.
const NOW: usize = 0;
const MATRIX_FREE: usize = 1;
const VECTOR_FREE: usize = 3;
const DRAM_FREE: usize = 4;
const LAST_START: usize = 5;
const QUEUE: usize = 8;
const CLOCKS: usize = QUEUE + 3 * MATRIX_DEPTH + VECTOR_DEPTH;

const WRITES: [(i64, i64); 4] = [
    MATRIX_WRITE_CYCLES,
    MATRIX_WRITE_CYCLES,
    MATRIX_WRITE_CYCLES,
    VECTOR_WRITE_CYCLES,
];

/// One dispatch's calibrated price. All offsets are already in cycles.
#[derive(Clone)]
pub struct Terms {
    pub node: i64,
    pub engine: i64,
    pub vector: bool,
    pub spmm: bool,
    pub fill: i64,
    pub span: i64,
    pub tail: i64,
    pub skew: i64,
    pub riding: i64,
    pub lead: i64,
    pub first_row: i64,
    pub internal: Vec<i64>,
}

#[derive(Clone, Copy, Default)]
pub struct Totals {
    pub bytes: [i64; 5],
    pub energy: f64,
    pub standby: f64,
    pub requests: i64,
    pub hits: i64,
}

impl Totals {
    pub fn difference(&self, start: &Self) -> Self {
        Self {
            bytes: std::array::from_fn(|i| self.bytes[i] - start.bytes[i]),
            energy: self.energy - start.energy,
            standby: self.standby - start.standby,
            requests: self.requests - start.requests,
            hits: self.hits - start.hits,
        }
    }
    pub fn advance(&mut self, delta: &Self, n: i64) {
        for (a, b) in self.bytes.iter_mut().zip(&delta.bytes) {
            *a += b * n;
        }
        self.energy += delta.energy * n as f64;
        self.standby += delta.standby * n as f64;
        self.requests += delta.requests * n;
        self.hits += delta.hits * n;
    }
}

// Relative event times distinguish different stalls of the same instruction.
// Never use a hash alone for equality when folding a period.
#[derive(Clone)]
pub struct Trace {
    pub base: i64,
    pub words: Vec<i64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Compute,
    Riding,
    Load,
    Store,
    Wait,
    Cpu,
    Configure,
    ParamsWait,
    Launch,
}

#[derive(Clone)]
pub struct Event {
    pub path: Vec<i64>,
    pub price: Option<Price>,
    pub node: i64,
    pub kind: Kind,
    pub lane: usize,
    pub start: i64,
    pub end: i64,
    pub ready: i64,
    pub done: i64,
    pub compute_start: i64,
    pub fill: i64,
    pub skew: i64,
    pub stalled: (i64, i64),
    pub bytes: i64,
    pub category: i64,
    pub sync: bool,
}

impl Event {
    fn new(node: i64, kind: Kind, lane: usize, start: i64, end: i64) -> Self {
        Self {
            path: vec![],
            price: None,
            node,
            kind,
            lane,
            start,
            end,
            ready: -1,
            done: -1,
            compute_start: -1,
            fill: 0,
            skew: 0,
            stalled: (-1, -1),
            bytes: 0,
            category: 0,
            sync: false,
        }
    }
}

/// How many parameter records a dispatch writes on each lane.
type Records = [usize; 4];

fn records(op: &Terms) -> Result<Records, ()> {
    let mut records = [0; 4];
    match op.engine {
        0 | 1 => {
            records[op.engine as usize] = 1;
            records[SPMM] = usize::from(op.spmm);
            records[VECTOR] = usize::from(op.vector);
        }
        -1 if op.vector && !op.spmm && !op.internal.is_empty() => {
            records[VECTOR] = op.internal.len();
        }
        _ => return Err(()),
    }
    Ok(records)
}

type Wait = (usize, i64, i64);
type Floors = [i64; 2];

#[derive(Clone)]
struct Pending {
    node: i64,
    waits: Vec<Wait>,
    floors: Floors,
    records: Records,
    pass: Terms,
    path: Vec<i64>,
    post: i64,
}

#[derive(Clone)]
pub struct Resources {
    pub clocks: [i64; CLOCKS],
    pub posts: BTreeMap<i64, Vec<i64>>,
    pub totals: Totals,
    pub eid: i64,
    pub trace: Option<Trace>,
    pub events: Vec<Event>,
    pub skips: Vec<super::Skip>,
    pub loops: indexmap::IndexMap<usize, super::LoopStats>,
    pending: VecDeque<Pending>,
}

impl Resources {
    pub fn new() -> Self {
        let mut clocks = [0; CLOCKS];
        clocks[QUEUE..].fill(-1);
        Self {
            clocks,
            posts: BTreeMap::new(),
            totals: Totals::default(),
            eid: 0,
            trace: None,
            events: vec![],
            skips: vec![],
            loops: indexmap::IndexMap::new(),
            pending: VecDeque::new(),
        }
    }

    pub fn drained(&self) -> bool {
        self.pending.is_empty()
    }

    pub fn launch(&mut self, node: i64, cycles: i64) {
        self.block(node, self.clocks[NOW] + cycles, &[], Kind::Launch);
    }

    fn emit(&mut self, mut e: Event, path: &[i64]) {
        self.eid += 1;
        if let Some(t) = &mut self.trace {
            let base = t.base;
            t.words.extend([
                e.node,
                e.kind as i64,
                e.lane as i64,
                e.start - base,
                e.end - base,
            ]);
            if matches!(e.kind, Kind::Compute | Kind::Riding) {
                t.words
                    .extend([e.ready - base, e.compute_start - base, e.done - base]);
            }
            if matches!(e.kind, Kind::Load | Kind::Store) {
                t.words.push(e.bytes);
            }
        }
        if e.ready < 0 {
            e.ready = e.start
        }
        if e.done < 0 {
            e.done = e.end
        }
        if e.compute_start < 0 {
            e.compute_start = e.start
        }
        e.path.extend_from_slice(path);
        self.events.push(e);
    }
    fn block(&mut self, node: i64, until: i64, path: &[i64], kind: Kind) {
        let now = self.clocks[NOW];
        if until > now {
            self.emit(Event::new(node, kind, CONTROL, now, until), path);
            self.clocks[NOW] = until;
        }
    }

    pub fn cpu(&mut self, node: i64, cycles: i64, path: &[i64]) {
        self.block(node, self.clocks[NOW] + cycles, path, Kind::Cpu);
    }

    fn write(&mut self, node: i64, lane: usize, release: i64, path: &[i64]) {
        let (first, rest) = WRITES[lane];
        self.block(node, self.clocks[NOW] + first, path, Kind::Configure);
        self.block(node, release, path, Kind::ParamsWait);
        self.block(node, self.clocks[NOW] + rest, path, Kind::Configure);
    }

    fn configure(
        &mut self,
        node: i64,
        records: &Records,
        commands: i64,
        path: &[i64],
    ) -> Result<Floors, ()> {
        let until = self.clocks[NOW] + commands * CPU_SYNC_COMMAND_CYCLES;
        self.block(node, until, path, Kind::Configure);
        let mut release = [0; 4];
        for lane in 0..4 {
            if records[lane] == 0 {
                continue;
            }
            // A parked commit has filled slots without taking a handshake.
            let parked: usize = self.pending.iter().map(|p| p.records[lane]).sum();
            if parked >= DEPTH[lane] {
                return Err(());
            }
            release[lane] = self.clocks[QUEUE + lane * MATRIX_DEPTH + parked];
        }
        for lane in 0..VECTOR {
            if records[lane] > 0 {
                self.write(node, lane, release[lane], path);
            }
        }
        let mut floors = [self.clocks[NOW]; 2];
        let passes = records[VECTOR];
        if passes > 0 {
            self.write(node, VECTOR, release[VECTOR], path);
            floors[1] = self.clocks[NOW];
            let later = (passes as i64 - 1)
                * (2 * CPU_SYNC_COMMAND_CYCLES + VECTOR_WRITE_CYCLES.0 + VECTOR_WRITE_CYCLES.1);
            self.block(node, self.clocks[NOW] + later, path, Kind::Configure);
        }
        Ok(floors)
    }

    /// Pop the lane's oldest handshake for one at `cycle`, and return it.
    fn handshake(&mut self, lane: usize, cycle: i64) -> i64 {
        let index = QUEUE + lane * MATRIX_DEPTH;
        let evicted = self.clocks[index];
        if lane != VECTOR {
            self.clocks[index] = self.clocks[index + 1];
        }
        self.clocks[index + DEPTH[lane] - 1] = cycle;
        evicted
    }

    fn matrix_start(&mut self, lane: usize, ready: i64, start: i64) {
        let handshake = ready.max(self.clocks[LAST_START + lane]);
        self.clocks[LAST_START + lane] = start;
        self.handshake(lane, handshake);
    }

    /// Run one pass. Returns when it is done, and the last handshake its
    /// vector records evicted. Nothing observes the params queues between a
    /// pass's internal launches, so they are updated as it runs.
    fn issue(&mut self, op: &Terms, floors: Floors, path: &[i64]) -> (i64, i64) {
        let mut evicted = 0;
        if op.engine == -1 {
            let ready = floors[1];
            let start = self.clocks[VECTOR_FREE].max(ready + op.fill);
            let end = start + op.span;
            self.clocks[VECTOR_FREE] = end + op.tail;
            for &offset in &op.internal {
                evicted = self.handshake(VECTOR, start + offset);
            }
            let mut pass = Event::new(op.node, Kind::Compute, VECTOR, start, end);
            pass.ready = ready;
            pass.done = end + op.tail;
            pass.compute_start = start;
            self.emit(pass, path);
            return (end + op.tail, evicted);
        }

        let lane = op.engine as usize;
        let ready = floors[0];
        let start = self.clocks[MATRIX_FREE + lane].max(ready + op.fill);
        let mut pass = Event::new(op.node, Kind::Compute, lane, start, start + op.span);
        pass.ready = ready;
        pass.compute_start = start;
        pass.fill = op.fill;
        pass.skew = op.skew;
        self.matrix_start(lane, ready, start);
        if op.spmm {
            self.matrix_start(SPMM, ready, start);
        }
        let mut rider = None;
        if op.vector {
            // The matrix can make lead cycles of progress before it
            // stalls on the vector unit. The vector unit occupies its lane
            // at the handshake but computes only after the first row arrives.
            let vector_start = floors[1].max(self.clocks[VECTOR_FREE]);
            let progress = op.span.min(op.lead).min(vector_start - start);
            let held_end = vector_start + op.span - progress;
            if held_end > pass.end {
                pass.end = held_end;
                pass.stalled = (start + progress, vector_start);
            }
            let first = vector_start.max(start + pass.skew + op.first_row);
            let end = (first + op.riding).max(pass.end + op.tail);
            self.clocks[VECTOR_FREE] = end;
            evicted = self.handshake(VECTOR, vector_start);
            let mut vector = Event::new(op.node, Kind::Riding, VECTOR, vector_start, end);
            vector.ready = floors[1];
            vector.done = end;
            vector.compute_start = first;
            rider = Some(vector);
        }
        self.clocks[MATRIX_FREE + lane] = pass.end;
        pass.done = pass.end + op.tail;
        let mut done = pass.done;
        self.emit(pass, path);
        if let Some(vector) = rider {
            done = vector.done;
            self.emit(vector, path);
        }
        (done, evicted)
    }

    fn resolved(&self, key: i64, threshold: i64) -> Option<i64> {
        if threshold < 1 {
            Some(0)
        } else {
            let index = (threshold - 1) as usize;
            self.posts.get(&key)?.get(index).copied()
        }
    }

    fn ready(&self, mut floors: Floors, waits: &[Wait]) -> Option<Floors> {
        // Posts only append. If any dependency is missing we can recompute
        // the floors from the original waits when the next post arrives.
        for &(unit, key, threshold) in waits {
            floors[unit] = floors[unit].max(self.resolved(key, threshold)?);
        }
        Some(floors)
    }

    /// Run a pass whose waits are over and post it. Returns the last handshake
    /// its vector records evicted.
    fn run(&mut self, floors: Floors, pass: &Terms, path: &[i64], post: i64) -> i64 {
        let (done, evicted) = self.issue(pass, floors, path);
        self.posts.entry(post).or_default().push(done);
        evicted
    }

    fn resolve(&mut self) {
        while let Some(mut first) = self.pending.pop_front() {
            first.waits.retain(|&(unit, key, threshold)| {
                let end = self.resolved(key, threshold);
                first.floors[unit] = first.floors[unit].max(end.unwrap_or(0));
                end.is_none()
            });
            if !first.waits.is_empty() {
                self.pending.push_front(first);
                break;
            }
            self.run(first.floors, &first.pass, &first.path, first.post);
        }
    }

    pub fn commit(
        &mut self,
        node: i64,
        waits: Vec<Wait>,
        post: i64,
        pass: &Terms,
        path: &[i64],
    ) -> Result<(), ()> {
        let records = records(pass)?;
        // One command per wait, and one for the post.
        let floors = self.configure(node, &records, waits.len() as i64 + 1, path)?;

        // A dispatch with more vector records than the queue holds waits for
        // its own last record to be taken. The matrix lanes get one each.
        let own_wait = records[VECTOR] > VECTOR_DEPTH;
        // Only copy the pass when it has to park. A commit may never pass
        // an older parked dispatch, even when all its own waits are ready.
        let first = self.pending.is_empty();
        if first {
            if let Some(ready) = self.ready(floors, &waits) {
                let evicted = self.run(ready, pass, path, post);
                if own_wait {
                    let until = evicted + VECTOR_WRITE_CYCLES.1;
                    self.block(node, until, path, Kind::ParamsWait);
                }
                return Ok(());
            }
        }
        // A parked dispatch can't free its own params path.
        if own_wait {
            return Err(());
        }
        self.pending.push_back(Pending {
            node,
            waits,
            floors,
            records,
            pass: pass.clone(),
            path: path.to_vec(),
            post,
        });
        if first {
            self.resolve();
        }
        Ok(())
    }

    pub fn wait(&mut self, node: i64, key: i64, threshold: i64, path: &[i64]) -> Result<(), ()> {
        self.resolve();
        let start = self.clocks[NOW];
        let end = start.max(self.resolved(key, threshold).ok_or(())?);
        self.emit(Event::new(node, Kind::Wait, CONTROL, start, end), path);
        self.clocks[NOW] = end;
        Ok(())
    }

    pub fn dma(
        &mut self,
        op: &super::Transfer,
        cycles: i64,
        bytes: i64,
        path: &[i64],
        price: Option<Price>,
    ) {
        let super::Transfer {
            read,
            category,
            post,
            ..
        } = *op;
        let node = op.node as i64;
        let start = self.clocks[NOW].max(self.clocks[DRAM_FREE]);
        let end = start + cycles;
        let kind = if read { Kind::Load } else { Kind::Store };
        let mut transfer = Event::new(node, kind, DRAM, start, end);
        transfer.bytes = bytes;
        transfer.category = category;
        transfer.sync = post.is_none();
        transfer.price = price;
        self.emit(transfer, path);
        self.totals.bytes[usize::from(!read)] += bytes;
        if category > 0 {
            self.totals.bytes[category as usize + 1] += bytes;
        }
        if let Some(p) = price {
            if let Some(t) = &mut self.trace {
                let [energy, standby] = [p.energy, p.standby].map(|e| e.to_bits() as i64);
                t.words.extend([energy, standby, p.requests, p.hits]);
            }
            self.totals.energy += p.energy;
            self.totals.standby += p.standby;
            self.totals.requests += p.requests;
            self.totals.hits += p.hits;
        }
        self.clocks[DRAM_FREE] = end;
        if let Some(key) = post {
            self.posts.entry(key).or_default().push(end);
            self.resolve();
        } else {
            self.clocks[NOW] = end;
        }
    }
}

// Counter histories only grow. A snapshot references immutable prefixes by
// length, avoiding a copy of every previous post at each step.
#[derive(Clone, PartialEq)]
pub struct Stamp {
    clocks: [i64; CLOCKS],
    lengths: Vec<(i64, usize)>,
    dispatches: Vec<(i64, Vec<Wait>, Floors)>,
}
pub struct Recipe {
    pub shift: i64,
    clocks: [i64; CLOCKS],
    added: Vec<usize>,
    floors: Vec<Floors>,
}

impl Resources {
    pub fn stamp(&self) -> Stamp {
        Stamp {
            clocks: self.clocks,
            lengths: self.posts.iter().map(|(&k, v)| (k, v.len())).collect(),
            dispatches: self
                .pending
                .iter()
                .map(|p| (p.node, p.waits.clone(), p.floors))
                .collect(),
        }
    }
    pub fn recipe(&self, a: &Stamp, b: &Stamp) -> Option<Recipe> {
        let shift = b.clocks[NOW] - a.clocks[NOW];
        let moving = |x: i64, y: i64| (x == y || y - x == shift).then_some(y - x);
        if a.lengths.len() != b.lengths.len() || a.dispatches.len() != b.dispatches.len() {
            return None;
        }
        let mut clocks = [0; CLOCKS];
        for (i, c) in clocks.iter_mut().enumerate() {
            *c = moving(a.clocks[i], b.clocks[i])?;
        }
        let mut added = Vec::new();
        for (&(k, n), &(l, m)) in a.lengths.iter().zip(&b.lengths) {
            let count = m.checked_sub(n)?;
            if k != l || count > n {
                return None;
            }
            let values = self.posts.get(&k)?;
            if (n..m).any(|i| values[i] - values[i - count] != shift) {
                return None;
            }
            added.push(count);
        }
        let mut floors = Vec::new();
        for ((k, u, v), (l, t, w)) in a.dispatches.iter().zip(&b.dispatches) {
            if k != l || u != t {
                return None;
            }
            floors.push([moving(v[0], w[0])?, moving(v[1], w[1])?]);
        }
        Some(Recipe {
            shift,
            clocks,
            added,
            floors,
        })
    }
    pub fn advance(&mut self, recipe: &Recipe, times: i64) {
        for (a, b) in self.clocks.iter_mut().zip(&recipe.clocks) {
            *a += b * times;
        }
        for (values, &n) in self.posts.values_mut().zip(&recipe.added) {
            if n == 0 {
                continue;
            }
            let start = values.len() - n;
            for j in 1..=times {
                for i in 0..n {
                    values.push(values[start + i] + recipe.shift * j);
                }
            }
        }
        for (p, v) in self.pending.iter_mut().zip(&recipe.floors) {
            for (a, b) in p.floors.iter_mut().zip(v) {
                *a += b * times;
            }
        }
    }
    // Verify the trial period against the extrapolated state, including
    // every newly posted counter. Exact comparisons guard the fast path.
    pub fn confirms(&self, b: &Stamp, r: &Recipe, times: i64) -> bool {
        let end = self.stamp();
        if b.lengths.len() != end.lengths.len() || b.dispatches.len() != end.dispatches.len() {
            return false;
        }
        for i in 0..CLOCKS {
            if b.clocks[i] + r.clocks[i] * times != end.clocks[i] {
                return false;
            }
        }
        for ((&(key, n), &(k, m)), &added) in b.lengths.iter().zip(&end.lengths).zip(&r.added) {
            if k != key || m != n + added * times as usize {
                return false;
            }
            let values = &self.posts[&k];
            if (m - added..m).any(|i| values[i] != values[i - added] + r.shift) {
                return false;
            }
        }
        for (((k, u, v), (l, t, w)), d) in b.dispatches.iter().zip(&end.dispatches).zip(&r.floors) {
            if k != l || u != t || (0..2).any(|i| v[i] + d[i] * times != w[i]) {
                return false;
            }
        }
        true
    }
}
