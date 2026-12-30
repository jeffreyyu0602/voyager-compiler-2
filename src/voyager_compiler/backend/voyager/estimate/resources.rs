//! What the estimator keeps while it goes through a program: the clock, when each
//! counter was raised, and the events for the reports. The rules of time are those
//! of `clock`.

use super::dram;
use super::recording::{CpuTimes, Recorder};
use super::replay::{Piece, Replay};
use crate::backend::voyager::clock::{self, Clock, Delay, Issue, Ran, Sends, CLOCKS, CPU, STORES};
use crate::backend::voyager::hardware::CPU_COPY_CYCLES;
use crate::codegen::plan::{Block, Engine, Price};
use std::collections::BTreeMap;
use std::mem::take;

// The lanes of the reports, behind those of the array, the matrix-vector unit and
// the sparse unit.
const VECTOR: usize = 3;
const DRAM: usize = 4;
const CONTROL: usize = 5;

/// A copy between DRAM and the scratchpad, or DRAM and the CPU.
#[derive(Clone)]
pub struct Copy {
    pub node: i64,
    pub read: bool,
    /// What the report counts the tensor as.
    pub category: i64,
    pub post: Option<i64>,
    /// None of one that moves a whole buffer.
    pub block: Option<Block>,
}

/// How the steps of a loop were followed.
#[derive(Default, Clone)]
pub struct LoopStats {
    pub end: i64,
    pub trips: usize,
    pub entries: usize,
    pub walked: usize,
    pub period: usize,
    pub shift: i64,
    pub skipped: usize,
}

/// Steps of a loop that were not walked: `repeats` periods of them, each as the
/// events `template`, `shift` cycles apart.
#[derive(Clone)]
pub struct Skip {
    pub node: usize,
    pub first: usize,
    pub period: usize,
    pub repeats: usize,
    pub shift: i64,
    pub start: i64,
    pub template: std::ops::Range<usize>,
    pub delta: Totals,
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
}

/// What an event waited for last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// The CPU, which had something else to do or parameters to send.
    Cpu,
    Dma,
    /// The end of this operation, which raises a counter.
    Operation(i64),
    /// The unit, which still worked on the pass before.
    PassBefore,
    /// Room in the queue of a unit.
    Queue,
    /// The operands that fill the unit.
    Fill,
    /// The first row of results of the matrix op.
    FirstRow,
    /// Room in the buffers behind the matrix op.
    Buffers,
    VectorUnit,
    /// The end of its own work.
    Work,
}

#[derive(Clone)]
pub struct Event {
    pub path: Vec<i64>,
    pub price: Option<dram::Price>,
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
    pub reason: Option<Reason>,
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
            reason: None,
        }
    }
}

/// The unit that waits (1 for the vector unit), the counter, and how often that
/// must have been raised.
pub type Wait = (usize, i64, i64);

/// When a counter was raised, and by which operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Raise {
    pub at: i64,
    pub by: i64,
}

/// A store that was handed over. A load that comes behind it may still put its end off,
/// which is when it raises its counter.
#[derive(Clone)]
struct Store {
    counter: i64,
    /// Its place among the raises of the counter.
    nth: usize,
    /// It starts when the store before is done, by the rules.
    is_queued: bool,
    /// Its place among the events, and among the copies of the recording. One in a
    /// step that was not walked has none.
    event: Option<usize>,
    copy: Option<usize>,
}

/// A dispatch that may still start later: it waits for a store under way, or was sent
/// behind such a one.
#[derive(Clone)]
struct Sent {
    runs: i64,
    waits: Vec<Wait>,
    price: Price,
    sends: Sends,
    /// When the CPU began to send it.
    start: i64,
    /// The units behind it.
    after: Clock,
    /// Its counter, and its place among the raises.
    raise: (i64, usize),
    /// The place of its first unit among the events, and of its units in the recording.
    event: usize,
    recorded: Option<[usize; 2]>,
}

#[derive(Clone)]
pub struct Resources {
    /// Whether copies take no time, not of the CPU either.
    pub copies_are_free: bool,
    pub clock: Clock,
    /// The unit of the last matrix op.
    engine: Engine,
    /// The first matrix op that ran behind one on the other matrix unit.
    pub behind_other_unit: Option<i64>,
    pub posts: BTreeMap<i64, Vec<Raise>>,
    /// Those of the kernel, in their order.
    stores: Vec<Store>,
    sent: Vec<Sent>,
    /// The units ahead of the first of these.
    before: Clock,
    /// By place, the events that turned out to be later.
    later: BTreeMap<usize, Event>,
    pub totals: Totals,
    pub eid: i64,
    pub trace: Option<Trace>,
    pub events: Vec<Event>,
    pub skips: Vec<Skip>,
    pub loops: indexmap::IndexMap<usize, LoopStats>,
    pub recorder: Recorder,
    pub replay: Option<Replay>,
}

/// The state ahead of a skip that may turn out wrong.
pub struct Checkpoint {
    pub state: Resources,
    /// By counter, the first raise that can still change, and those from it on.
    raises: Vec<(i64, usize, Vec<Raise>)>,
    events: Vec<Event>,
    skips: Vec<Skip>,
}

impl Resources {
    pub fn new() -> Self {
        Self {
            copies_are_free: false,
            clock: [0; CLOCKS],
            engine: Engine::None,
            behind_other_unit: None,
            posts: BTreeMap::new(),
            stores: vec![],
            sent: vec![],
            before: [0; CLOCKS],
            later: BTreeMap::new(),
            totals: Totals::default(),
            eid: 0,
            trace: None,
            events: vec![],
            skips: vec![],
            loops: indexmap::IndexMap::new(),
            recorder: Recorder::default(),
            replay: None,
        }
    }

    fn emit(&mut self, mut e: Event, path: &[i64]) {
        self.eid += 1;
        // Each recorded step is walked: none is like another.
        let is_recorded = self.is_recorded();
        if let Some(t) = &mut self.trace {
            let base = t.base;
            t.words.extend(is_recorded.then_some(self.eid));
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
        let now = self.clock[CPU];
        if until > now {
            self.emit(Event::new(node, kind, CONTROL, now, until), path);
            clock::wait(&mut self.clock, until);
        }
    }

    /// The CPU goes on with an operation, as late as recordings say.
    fn begin(&mut self, node: i64) {
        let cycles = self.cycles_of(node, Piece::Between, 0);
        clock::work(&mut self.clock, cycles);
    }

    pub fn cpu(&mut self, node: i64, cycles: i64, path: &[i64]) {
        if let Some([start, end]) = self.replay_work((node, path), cycles) {
            self.emit(Event::new(node, Kind::Cpu, CONTROL, start, end), path);
            return;
        }
        self.begin(node);
        let start = self.clock[CPU];
        let cycles = self.cycles_of(node, Piece::Cpu, cycles);
        self.block(node, start + cycles, path, Kind::Cpu);
        self.recorder.cpu(CpuTimes {
            work: Some([start, start + cycles]),
            ..CpuTimes::default()
        });
    }

    /// When a counter was raised for the `count`th time.
    fn raised(&self, counter: i64, count: i64) -> Option<Raise> {
        match usize::try_from(count - 1) {
            Ok(before) => self.posts.get(&counter)?.get(before).copied(),
            Err(_) => Some(Raise::default()),
        }
    }

    /// The CPU issues a dispatch. `issues` and `runs` are the nodes of what it does
    /// and of what the units do; `post` is the counter raised when it is done.
    pub fn dispatch(
        &mut self,
        [issues, runs]: [i64; 2],
        waits: &[Wait],
        post: i64,
        price: &Price,
        path: &[i64],
    ) -> Result<(), String> {
        let multiplies = price.engine != Engine::None;
        if !multiplies && (price.spmm || !price.vector) {
            return Err("no unit runs it".into());
        }
        if multiplies {
            let is_busy = self.clock[clock::MATRIX_OP] > self.clock[CPU];
            if is_busy && self.engine != price.engine {
                self.behind_other_unit.get_or_insert(runs);
            }
            self.engine = price.engine;
        }
        self.settle();
        let ready = self.ready(waits)?;
        let sends = Sends::new(price, waits.len() as i64);
        let before = self.clock;
        let mut sent = None;
        let replayed = self.replay_dispatch((runs, path), price, &sends, ready);
        let (price, ran, told) = replayed.unwrap_or_else(|| {
            self.begin(runs);
            let start = self.clock[CPU];
            let ready_at = ready.map(|raise| raise.at);
            let (price, sends) = self.recorded_price(runs, price, &sends, ready_at);
            let mut told = vec![];
            let ran = clock::dispatch(
                &mut self.clock,
                &price,
                &sends,
                ready[0].at,
                ready[1].at,
                |issue, from, until| told.push((issue, from, until)),
            );
            let recorded = self.recorder.dispatch(start, &price, &sends, &ran, &told);
            if !self.sent.is_empty() || self.waits_for_store(waits) {
                sent = Some(Sent {
                    runs,
                    waits: waits.to_vec(),
                    price,
                    sends,
                    start,
                    after: self.clock,
                    raise: (post, self.posts.get(&post).map_or(0, Vec::len)),
                    event: 0,
                    recorded,
                });
            }
            (price, ran, told)
        });
        for (issue, start, end) in told {
            let kind = match issue {
                Issue::Sends => Kind::Configure,
                Issue::IsFull => Kind::ParamsWait,
                Issue::Runs => continue,
            };
            let mut event = Event::new(issues, kind, CONTROL, start, end);
            event.reason = (kind == Kind::ParamsWait).then_some(Reason::Queue);
            self.emit(event, path);
        }
        if let Some(mut sent) = sent {
            sent.event = self.eid as usize;
            if self.sent.is_empty() {
                self.before = before;
            }
            self.sent.push(sent);
        }
        let units = units(runs, &price, &ran, ready, &before);
        for event in units {
            self.emit(event, path);
        }
        let raise = Raise {
            at: ran.done,
            by: runs,
        };
        self.posts.entry(post).or_default().push(raise);
        Ok(())
    }

    /// When what the two units of a dispatch wait for is there.
    fn ready(&self, waits: &[Wait]) -> Result<[Raise; 2], String> {
        let mut ready = [Raise::default(); 2];
        for &(unit, counter, count) in waits {
            let Some(raised) = self.raised(counter, count) else {
                return Err(format!(
                    "nothing issued yet raises counter {counter} to {count}"
                ));
            };
            if raised.at > ready[unit].at {
                ready[unit] = raised;
            }
        }
        Ok(ready)
    }

    fn waits_for_store(&self, waits: &[Wait]) -> bool {
        self.stores_under_way().any(|(store, _)| {
            let raise = (store.counter, store.nth as i64 + 1);
            let mut waits = waits.iter();
            waits.any(|&(_, counter, count)| (counter, count) == raise)
        })
    }

    /// Lets go of the dispatches that no load puts off any more.
    fn settle(&mut self) {
        while let Some(first) = self.sent.first() {
            if self.waits_for_store(&first.waits) {
                break;
            }
            self.before = first.after;
            self.sent.remove(0);
        }
    }

    /// Runs the dispatches once more that wait for a store, as its end has moved.
    fn run_again(&mut self) {
        let mut clock = self.before;
        let mut all = std::mem::take(&mut self.sent);
        for sent in &mut all {
            clock[CPU] = sent.start;
            let before = clock;
            let ready = self.ready(&sent.waits).unwrap_or_default();
            let [matrix_op, vector] = ready.map(|raise| raise.at);
            let Sent { price, sends, .. } = sent;
            let mut told = vec![];
            let ran = clock::dispatch(
                &mut clock,
                price,
                sends,
                matrix_op,
                vector,
                |issue, from, until| told.push((issue, from, until)),
            );
            sent.after = clock;
            let (counter, nth) = sent.raise;
            if let Some(raises) = self.posts.get_mut(&counter) {
                raises[nth].at = ran.done;
            }
            let units = units(sent.runs, price, &ran, ready, &before);
            self.later.extend((sent.event..).zip(units));
            if let Some(places) = sent.recorded {
                self.recorder.units_ran(places, price, &ran, &told);
            }
        }
        self.clock[clock::MATRIX_OP..].copy_from_slice(&clock[clock::MATRIX_OP..]);
        self.sent = all;
    }

    pub fn wait(&mut self, node: i64, counter: i64, count: i64, path: &[i64]) -> Result<(), ()> {
        let raise = self.raised(counter, count).ok_or(())?;
        let replayed = self.replay_wait((node, path), raise);
        let [start, end] = replayed.unwrap_or_else(|| {
            self.begin(node);
            let start = self.clock[CPU];
            clock::wait(&mut self.clock, raise.at);
            let poll = self.cycles_of(node, Piece::Poll, 0);
            clock::work(&mut self.clock, poll);
            let times = [start, self.clock[CPU]];
            self.recorder.cpu(CpuTimes {
                wait: Some((count > 0).then_some(times)),
                ..CpuTimes::default()
            });
            times
        });
        let mut event = Event::new(node, Kind::Wait, CONTROL, start, end);
        event.reason = (raise.at > start).then_some(Reason::Operation(raise.by));
        self.emit(event, path);
        Ok(())
    }

    /// Runs a copy whose first data come after so many cycles, and all in so many
    /// more. `post` is the counter it raises, None for one that the CPU waits for.
    pub fn dma(
        &mut self,
        copy: &Copy,
        [latency, stream]: [i64; 2],
        bytes: i64,
        path: &[i64],
        price: Option<dram::Price>,
    ) {
        let Copy {
            node,
            read,
            category,
            post,
            ..
        } = *copy;
        self.settle();
        let (latency, stream, handed) = match self.copies_are_free {
            true => (0, 0, 0),
            false => (latency, stream, CPU_COPY_CYCLES),
        };
        let busy = self.clock[clock::engine(read)];
        let mut place = None;
        let replayed = self.replay_copy((node, path), read, bytes, [latency, stream]);
        let is_recorded = replayed.is_some();
        let [issue, [start, end]] = replayed.unwrap_or_else(|| {
            self.begin(node);
            let from = self.clock[CPU];
            let issue = self.cycles_of(node, Piece::CopyStart, handed);
            let stream = self.stream_of(node, read, bytes, stream);
            let stores = self.clock[STORES];
            let ran = clock::copy(&mut self.clock, read, issue, latency, stream);
            if read {
                self.note_load([ran.first, ran.end]);
            }
            if let Some(delay) = ran.delay {
                let delay = self.behind_recorded(delay, stores);
                self.put_stores_off(delay);
            }
            let issue = [from, self.clock[CPU]];
            self.recorder.cpu(CpuTimes {
                copy: Some(issue),
                ..CpuTimes::default()
            });
            place = self.recorder.copy([ran.start, ran.end]);
            [issue, [ran.start, ran.end]]
        });
        let [from, until] = issue;
        self.emit(
            Event::new(node, Kind::Configure, CONTROL, from, until),
            path,
        );
        let kind = if read { Kind::Load } else { Kind::Store };
        let mut transfer = Event::new(node, kind, DRAM, start, end);
        transfer.bytes = bytes;
        transfer.category = category;
        transfer.sync = post.is_none();
        transfer.price = price;
        transfer.reason = Some(match busy > until {
            true => Reason::Dma,
            false => Reason::Cpu,
        });
        self.emit(transfer, path);
        let event = self.eid as usize - 1;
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
        let raise = Raise { at: end, by: node };
        let Some(counter) = post else {
            let waited = self.replay_wait((node, path), raise).unwrap_or_else(|| {
                let start = self.clock[CPU];
                clock::wait(&mut self.clock, end);
                [start, self.clock[CPU]]
            });
            self.recorder.cpu(CpuTimes {
                wait: Some(Some(waited)),
                ..CpuTimes::default()
            });
            return;
        };
        let raises = self.posts.entry(counter).or_default();
        if !read {
            self.stores.push(Store {
                counter,
                nth: raises.len(),
                is_queued: !is_recorded && start > until,
                event: Some(event),
                copy: place,
            });
        }
        raises.push(raise);
    }

    /// The stores from the last one back, and when each ends.
    fn last_stores(&self) -> impl Iterator<Item = (&Store, i64)> {
        let ends = |store: &Store| self.posts[&store.counter][store.nth].at;
        self.stores
            .iter()
            .rev()
            .map(move |store| (store, ends(store)))
    }

    /// Those that a load may still put off, as its data come behind the clock of the CPU.
    fn stores_under_way(&self) -> impl Iterator<Item = (&Store, i64)> {
        let now = self.clock[CPU];
        self.last_stores().take_while(move |&(_, end)| end > now)
    }

    fn put_stores_off(&mut self, delay: Delay) {
        let off = self.last_stores().take_while(|&(_, end)| end > delay.from);
        let off = off.count();
        for store in self.stores.iter().rev().take(off) {
            let raises = self.posts.get_mut(&store.counter);
            if let Some(raise) = raises.and_then(|raises| raises.get_mut(store.nth)) {
                raise.at = delay.of(raise.at);
            }
        }
        if !self.sent.is_empty() {
            self.run_again();
        }
    }

    /// The kernel is done. Tells the reports what turned out to be later.
    pub fn kernel_ends(&mut self) {
        self.sent.clear();
        for (at, event) in std::mem::take(&mut self.later) {
            let path = std::mem::take(&mut self.events[at].path);
            self.events[at] = Event { path, ..event };
        }
        let mut before = 0;
        for store in std::mem::take(&mut self.stores) {
            let end = self.posts[&store.counter][store.nth].at;
            if let Some(event) = store.event {
                let event = &mut self.events[event];
                if store.is_queued {
                    [event.start, event.ready, event.compute_start] = [before; 3];
                }
                [event.end, event.done] = [end; 2];
                let ran = [event.start, end];
                store
                    .copy
                    .iter()
                    .for_each(|&copy| self.recorder.copy_ran(copy, ran));
            }
            before = end;
        }
    }
}

/// What the units do for a dispatch. `before` is the clock ahead of it.
fn units(runs: i64, price: &Price, ran: &Ran, ready: [Raise; 2], before: &Clock) -> Vec<Event> {
    let multiplies = price.engine != Engine::None;
    let mut events = vec![];
    let why = |unit: usize| match ready[unit].at > ran.sent[unit] {
        true => Reason::Operation(ready[unit].by),
        false => Reason::Cpu,
    };
    if multiplies {
        let lane = usize::from(price.engine == Engine::MatrixVector);
        let [start, end] = ran.matrix_op;
        let mut event = Event::new(runs, Kind::Compute, lane, start, end);
        event.ready = ran.matrix_op_ready;
        event.compute_start = start;
        event.done = end + price.tail;
        event.fill = price.fill;
        event.skew = price.skew;
        if let Some([from, until]) = ran.stalled {
            event.stalled = (from, until);
        }
        event.reason = Some(
            match before[clock::MATRIX_OP] >= ran.matrix_op_ready + price.fill {
                true => Reason::PassBefore,
                false => why(0),
            },
        );
        events.push(event);
    }
    if price.vector {
        let [start, computes, end] = ran.vector;
        let kind = if multiplies {
            Kind::Riding
        } else {
            Kind::Compute
        };
        let mut event = Event::new(runs, kind, VECTOR, start, end);
        event.ready = ran.vector_ready;
        event.compute_start = computes;
        event.done = ran.done;
        event.reason = Some(
            match before[clock::VECTOR] >= ran.vector_ready + price.fill {
                true => Reason::PassBefore,
                false => why(1),
            },
        );
        events.push(event);
    }
    events
}

// Counter histories only grow, but for the ends of the stores that a load may still put
// off. A snapshot has these, and references all others by length, avoiding a copy of
// every previous post at each step.
#[derive(Clone, PartialEq)]
pub struct Stamp {
    clock: Clock,
    lengths: Vec<(i64, usize)>,
    /// By counter and place, in their order.
    open: Vec<((i64, usize), i64)>,
    /// Whether no dispatch may start later than it seems.
    is_settled: bool,
}
impl Stamp {
    /// When a counter was raised, as far as it was known then.
    fn raised(&self, posts: &BTreeMap<i64, Vec<Raise>>, counter: i64, nth: usize) -> i64 {
        let open = self.open.iter().find(|open| open.0 == (counter, nth));
        open.map_or_else(|| posts[&counter][nth].at, |open| open.1)
    }

    /// Whether the open ends are those of `before`, so many raises and cycles later.
    fn follows(&self, before: &Self, added: &BTreeMap<i64, usize>, times: i64, shift: i64) -> bool {
        let moved = before.open.iter().map(|&((counter, nth), at)| {
            let nth = nth + added[&counter] * times as usize;
            ((counter, nth), at + shift * times)
        });
        moved.eq(self.open.iter().copied())
    }
}
pub struct Recipe {
    pub shift: i64,
    clock: Clock,
    /// By counter, its raises.
    added: BTreeMap<i64, usize>,
}

impl Resources {
    pub fn stamp(&mut self) -> Stamp {
        self.settle();
        let open = self.stores_under_way();
        let open = open.map(|(store, end)| ((store.counter, store.nth), end));
        let mut open: Vec<_> = open.collect();
        open.reverse();
        Stamp {
            clock: self.clock,
            lengths: self.posts.iter().map(|(&k, v)| (k, v.len())).collect(),
            open,
            is_settled: self.sent.is_empty(),
        }
    }
    pub fn recipe(&self, a: &Stamp, b: &Stamp) -> Option<Recipe> {
        let shift = b.clock[CPU] - a.clock[CPU];
        let moving = |x: i64, y: i64| (x == y || y - x == shift).then_some(y - x);
        if a.lengths.len() != b.lengths.len() || !a.is_settled || !b.is_settled {
            return None;
        }
        let mut clock = [0; CLOCKS];
        for (i, c) in clock.iter_mut().enumerate() {
            *c = moving(a.clock[i], b.clock[i])?;
        }
        let mut added = BTreeMap::new();
        for (&(k, n), &(l, m)) in a.lengths.iter().zip(&b.lengths) {
            let count = m.checked_sub(n)?;
            if k != l || count > n {
                return None;
            }
            let at = |stamp: &Stamp, i| stamp.raised(&self.posts, k, i);
            if (n..m).any(|i| at(b, i) - at(a, i - count) != shift) {
                return None;
            }
            // Only the last steps may have open ends.
            let is_older = |&((counter, nth), _): &_| counter == k && nth < n;
            if b.open.iter().any(is_older) {
                return None;
            }
            added.insert(k, count);
        }
        if !b.follows(a, &added, 1, shift) {
            return None;
        }
        Some(Recipe {
            shift,
            clock,
            added,
        })
    }
    pub fn advance(&mut self, recipe: &Recipe, times: i64) {
        self.recorder.stop();
        let open = self.stamp().open;
        for (a, b) in self.clock.iter_mut().zip(&recipe.clock) {
            *a += b * times;
        }
        for (counter, values) in &mut self.posts {
            let n = recipe.added[counter];
            if n == 0 {
                continue;
            }
            let start = values.len() - n;
            let last = values[start..].to_vec();
            // The loads of the next steps put the open ends off, as those of these
            // steps did with the ends before.
            for i in start..start + n {
                values[i].at = values[i - n].at + recipe.shift;
            }
            let ended = values[start..].to_vec();
            for j in 1..=times {
                let raises = if j == times { &last } else { &ended };
                values.extend(raises.iter().map(|raise| Raise {
                    at: raise.at + recipe.shift * j,
                    ..*raise
                }));
            }
        }
        let open = open.into_iter().map(|((counter, nth), _)| Store {
            counter,
            nth: nth + recipe.added[&counter] * times as usize,
            is_queued: false,
            event: None,
            copy: None,
        });
        self.stores.extend(open);
    }
    /// What it takes to come back to here from a period that `recipe` skips. Events,
    /// skips and raises only grow in number, and a raise changes no more once its copy or
    /// dispatch is done: they are not copied.
    pub fn checkpoint(&mut self, recipe: &Recipe) -> Checkpoint {
        let (events, skips) = (take(&mut self.events), take(&mut self.skips));
        let posts = take(&mut self.posts);
        let state = self.clone();
        self.posts = posts;
        let stores = self.stores_under_way();
        let stores = stores.map(|(store, _)| (store.counter, store.nth));
        let sent = self.sent.iter().map(|sent| sent.raise);
        let open: Vec<(i64, usize)> = stores.chain(sent).collect();
        let raises = self.posts.iter().map(|(&counter, raises)| {
            let own = open.iter().filter(|(other, _)| *other == counter);
            let last = raises.len() - recipe.added.get(&counter).unwrap_or(&0);
            let start = own.map(|&(_, nth)| nth).fold(last, usize::min);
            (counter, start, raises[start..].to_vec())
        });
        Checkpoint {
            state,
            raises: raises.collect(),
            events,
            skips,
        }
    }

    /// Goes back to where a checkpoint was made.
    pub fn go_back(&mut self, to: Checkpoint) {
        let mut posts = take(&mut self.posts);
        posts.retain(|counter, _| to.raises.iter().any(|(own, ..)| own == counter));
        for (counter, start, raises) in to.raises {
            let own = posts.entry(counter).or_default();
            own.truncate(start);
            own.extend(raises);
        }
        *self = Self {
            posts,
            events: to.events,
            skips: to.skips,
            ..to.state
        };
    }

    /// Goes on from here, with all that was ahead of a checkpoint.
    pub fn go_on(&mut self, from: Checkpoint) {
        let (mut events, mut skips) = (from.events, from.skips);
        events.append(&mut self.events);
        skips.append(&mut self.skips);
        (self.events, self.skips) = (events, skips);
    }

    // Verify the trial period against the extrapolated state, including
    // every newly posted counter. Exact comparisons guard the fast path.
    pub fn confirms(&mut self, b: &Stamp, r: &Recipe, times: i64) -> bool {
        let end = self.stamp();
        if b.lengths.len() != end.lengths.len() || !end.is_settled {
            return false;
        }
        for i in 0..CLOCKS {
            if b.clock[i] + r.clock[i] * times != end.clock[i] {
                return false;
            }
        }
        for (&(key, n), &(k, m)) in b.lengths.iter().zip(&end.lengths) {
            if k != key {
                return false;
            }
            let added = r.added[&k];
            let skipped = added * times as usize;
            let before = |i| b.raised(&self.posts, k, i - skipped);
            if m != n + skipped
                || (m - added..m).any(|i| self.posts[&k][i].at != before(i) + r.shift * times)
            {
                return false;
            }
        }
        end.follows(b, &r.added, times, r.shift)
    }
}
