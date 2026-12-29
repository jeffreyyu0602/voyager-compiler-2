//! Walks the copies and passes of a plan in the order the nest issues them.
//! For each buffer slot the last touch and the last write on each hardware
//! counter are known. A load puts the stores under way off, so the passes that wait
//! for one run once more. The steps of a nest repeat, so each distinct step is built
//! once, and a run of steps ends as soon as every clock advances by one amount.
use super::traffic::{Load, Traffic};
use super::waits::waits_by_pass;
use super::Work;
use crate::backend::voyager::clock::{self, Ran, Sends, CLOCKS};
use crate::backend::voyager::hardware::{
    lcm, CPU_COPY_CYCLES, CPU_CYCLES_PER_ARITHMETIC_ELEMENT as HOST_ELEMENT,
};
use crate::codegen::plan::*;
use std::collections::HashMap;

// The hardware counters.
pub(super) const LOAD: usize = 0;
pub(super) const STORE: usize = 1;
pub(super) const MATRIX: usize = 2;
pub(super) const RIDING: usize = 3;
pub(super) const VEC: usize = 4;
pub(super) const COUNTERS: usize = 5;

// Every time a later step can depend on has a place: first those of the clock,
// then when the last copy or dispatch is done, then the accesses.
const END: usize = CLOCKS;
const ACCESSES: usize = END + 1;

/// The time of an access nothing has made yet. Adding cycles to it leaves
/// it far below every reachable time.
const NEVER: i64 = i64::MIN / 2;
fn reachable(time: i64) -> bool {
    time > NEVER / 2
}

/// One bit per buffer, set when its second slot is the current one.
pub(super) type Slots = u128;

/// The slot (or, before a step is known, the buffer) an access is in, the
/// counter it posts on, whether it writes.
pub(super) type Touch = (usize, usize, bool);

/// The number of the last touch or the last write of a slot on a counter.
fn last(slot: usize, write: bool, counter: usize) -> usize {
    (2 * slot + usize::from(write)) * COUNTERS + counter
}
/// A write waits for all touches of its slot, a read for the writes. Copies on
/// one stream are already in order.
fn awaited((slot, agent, write): Touch) -> impl Iterator<Item = usize> {
    let others = (0..COUNTERS).filter(move |&other| agent != other || agent >= MATRIX);
    others.map(move |other| last(slot, !write, other))
}
fn made((slot, agent, write): Touch) -> impl Iterator<Item = usize> {
    let kinds = [false, true]
        .into_iter()
        .filter(move |&kind| write || !kind);
    kinds.map(move |kind| last(slot, kind, agent))
}

/// A touch with the places of the times it waits for and of those it sets. Only
/// an access that something makes and something else waits for has a time.
#[derive(Clone, PartialEq)]
struct Access {
    slot: usize,
    loads: bool,
    vector: bool,
    waits: Few<usize, COUNTERS>,
    /// Of those, the one a store sets.
    store: Option<usize>,
    sets: Few<usize, 2>,
}
impl Access {
    fn ready(&self, times: &[i64]) -> i64 {
        self.waits
            .iter()
            .fold(NEVER, |ready, &at| ready.max(times[at]))
    }
    fn set(&self, times: &mut [i64], time: i64) {
        for &at in self.sets.iter() {
            times[at] = time;
        }
    }
}

/// What the times of a walk stand for.
#[derive(Default)]
struct Layout {
    /// By access. Only one that something makes and something else waits for has a
    /// time.
    places: Vec<Option<usize>>,
    /// How many times there are.
    times: usize,
    /// Those that stores set, and those that passes set.
    stores: Vec<usize>,
    passes: Vec<usize>,
    /// The cycles until the first data of a copy come.
    latency: i64,
}

impl Layout {
    fn new<'a>(steps: impl Iterator<Item = &'a Step>, buffers: usize, latency: i64) -> Self {
        let mut known = vec![[false; 2]; last(2 * buffers, false, 0)];
        for (action, touches) in steps.flat_map(Step::iter) {
            for &touch in touches {
                awaited(touch).for_each(|at| known[at][0] = true);
                // The CPU works in program order and posts nothing.
                if !matches!(action, Action::Host { .. }) {
                    made(touch).for_each(|at| known[at][1] = true);
                }
            }
        }
        let mut layout = Self {
            times: ACCESSES,
            latency,
            ..Self::default()
        };
        for (at, known) in known.into_iter().enumerate() {
            let place = (known == [true; 2]).then_some(layout.times);
            layout.times += usize::from(place.is_some());
            layout.places.push(place);
            match at % COUNTERS {
                LOAD => {}
                STORE => layout.stores.extend(place),
                _ => layout.passes.extend(place),
            }
        }
        layout
    }
}

/// A pass that may still start later: it waits for a store under way, or was sent behind
/// such a one.
#[derive(Clone, PartialEq)]
struct Sent {
    pass: PassId,
    price: Price,
    waits: i64,
    accesses: Vec<Access>,
}
/// When the CPU began to send it, when what its matrix op and its vector unit wait for is
/// there, and when it is done.
const SENT_TIMES: usize = 4;

/// The state of a walk.
#[derive(Clone, Default)]
pub(super) struct State {
    /// Those of the layout. If passes may still start later, the times ahead of the first
    /// of them follow, then those of each.
    times: Vec<i64>,
    sent: Vec<Sent>,
}

impl State {
    fn new(layout: &Layout) -> Self {
        let mut times = vec![0; ACCESSES];
        times.resize(layout.times, NEVER);
        Self {
            times,
            sent: vec![],
        }
    }

    /// The CPU waits for a tile, and starts a copy of it whose data come in `cycles`.
    fn copy(
        &mut self,
        layout: &Layout,
        access: &Access,
        cycles: i64,
        tell: &mut impl FnMut(PassId, &[Access], &Ran),
    ) {
        let ready = access.ready(&self.times);
        clock::wait(clock_of(&mut self.times), ready);
        self.settle(layout, tell);
        let Self { times, sent } = self;
        let clock = clock_of(times);
        let ran = clock::copy(clock, access.loads, CPU_COPY_CYCLES, layout.latency, cycles);
        times[END] = times[END].max(ran.end).max(times[clock::STORES]);
        if let Some(delay) = ran.delay {
            for &at in &layout.stores {
                times[at] = delay.of(times[at]);
            }
        }
        access.set(times, ran.end);
        if ran.delay.is_some() && !sent.is_empty() {
            self.run_again(layout);
        }
    }

    /// The CPU sends a pass, and its units run it.
    fn issue(
        &mut self,
        layout: &Layout,
        pass: PassId,
        price: &Price,
        waits: i64,
        accesses: &[Access],
        tell: &mut impl FnMut(PassId, &[Access], &Ran),
    ) {
        self.settle(layout, tell);
        let Self { times, sent } = self;
        let ready = ready(times, accesses);
        if sent.is_empty() && !waits_for_store(times, accesses) {
            tell(pass, accesses, &issue(times, price, waits, accesses, ready));
            return;
        }
        if sent.is_empty() {
            times.extend_from_within(..);
        }
        let start = times[clock::CPU];
        let ran = issue(times, price, waits, accesses, ready);
        times.extend([start, ready[0], ready[1], ran.done]);
        sent.push(Sent {
            pass,
            price: *price,
            waits,
            accesses: accesses.to_vec(),
        });
    }

    /// Runs the passes once more that wait for a store, as its end has moved.
    fn run_again(&mut self, layout: &Layout) {
        let (times, rest) = self.times.split_at_mut(layout.times);
        let (before, told) = rest.split_at_mut(layout.times);
        let cpu = times[clock::CPU];
        for at in (clock::MATRIX_OP..CLOCKS).chain(layout.passes.iter().copied()) {
            times[at] = before[at];
        }
        for (sent, told) in self.sent.iter().zip(told.chunks_exact_mut(SENT_TIMES)) {
            let [start, matrix_op, vector, done] = told else {
                unreachable!("a pass has so many times")
            };
            // The tiles of one that is done may be used again.
            if *done > cpu {
                [*matrix_op, *vector] = ready(times, &sent.accesses);
            }
            times[clock::CPU] = *start;
            let ready = [*matrix_op, *vector];
            *done = issue(times, &sent.price, sent.waits, &sent.accesses, ready).done;
        }
        times[clock::CPU] = cpu;
    }

    /// Lets go of the passes that no load puts off any more.
    fn settle(&mut self, layout: &Layout, tell: &mut impl FnMut(PassId, &[Access], &Ran)) {
        let count = layout.times;
        while let Some(first) = self.sent.first() {
            let (times, rest) = self.times.split_at_mut(count);
            let (before, told) = rest.split_at_mut(count);
            if told[3] > times[clock::CPU] && waits_for_store(times, &first.accesses) {
                break;
            }
            before[clock::CPU] = told[0];
            let ready = [told[1], told[2]];
            let ran = issue(before, &first.price, first.waits, &first.accesses, ready);
            tell(first.pass, &first.accesses, &ran);
            self.sent.remove(0);
            self.times.drain(2 * count..2 * count + SENT_TIMES);
        }
        if self.sent.is_empty() {
            self.times.truncate(count);
        }
    }
}

/// When a pass kept its units busy.
pub(super) struct Busy {
    pub pass: PassId,
    pub slots: Slots,
    pub start: i64,
    pub end: i64,
    pub riding: Option<(i64, i64)>,
}

fn clock_of(times: &mut [i64]) -> &mut clock::Clock {
    times.first_chunk_mut().expect("the clock comes first")
}

/// When what the matrix op and the vector unit of a pass wait for is there.
fn ready(times: &[i64], accesses: &[Access]) -> [i64; 2] {
    let mut ready = [NEVER; 2];
    for access in accesses {
        let ready = &mut ready[usize::from(access.vector)];
        *ready = access.ready(times).max(*ready);
    }
    ready
}

/// Whether a pass waits for a store that is not done.
fn waits_for_store(times: &[i64], accesses: &[Access]) -> bool {
    let mut stores = accesses.iter().filter_map(|access| access.store);
    stores.any(|at| times[at] > times[clock::CPU])
}

fn issue(
    times: &mut [i64],
    price: &Price,
    waits: i64,
    accesses: &[Access],
    ready: [i64; 2],
) -> Ran {
    let sends = Sends::new(price, waits);
    let [matrix_op, vector] = ready;
    let clock = clock_of(times);
    let ran = clock::dispatch(clock, price, &sends, matrix_op, vector, |_, _, _| {});
    times[END] = times[END].max(ran.done);
    for access in accesses {
        access.set(times, ran.done);
    }
    ran
}

/// The buffers a pass touches: on which counter, and whether it writes.
pub(super) fn touches(pass: &Pass, work: &Work) -> Vec<Touch> {
    let matrix_op = pass.units.matrix_op.is_some();
    let writer = if work.ends_on_matrix { MATRIX } else { VEC };
    let writes = pass.writes.iter().map(|write| write.into);
    let mut touched: Vec<_> = writes
        .chain(pass.regions().map(|(_, buffer)| buffer))
        .map(|buffer| (buffer, writer, true))
        .collect();
    let written = touched.len();
    for (i, read) in pass.reads.iter().enumerate() {
        let Held::Tile(buffer, _) = read.held else {
            continue;
        };
        let is_factor = matrix_op && work.matrix_op_reads >> i & 1 == 1;
        let on_matrix = if writer == VEC { RIDING } else { MATRIX };
        // One both units read is waited for on both.
        let readers = [
            (is_factor, on_matrix),
            (!is_factor || work.reads_behind >> i & 1 == 1, VEC),
        ];
        for (_, reader) in readers.into_iter().filter(|(reads, _)| *reads) {
            let known = |&(b, agent, write): &Touch| b == buffer && (write || agent == reader);
            if !touched.iter().any(known) {
                touched.push((buffer, reader, false));
            }
        }
    }
    touched.rotate_left(written);
    touched
}

/// The ops of a pass that the host runs, each with its cycles and the buffers that it waits
/// for: it can run while a unit still makes what a later op reads.
fn host_ops(pass: &Pass, work: &Work) -> Vec<(i64, Vec<Touch>)> {
    let read = |operand: &Operand| match operand {
        Operand::Read(nth) => match pass.reads[usize::from(*nth)].held {
            Held::Tile(buffer, _) => Some((buffer, VEC, false)),
            Held::Input(_) => None,
        },
        _ => None,
    };
    let cycles = work.host.iter().flatten();
    let ops = pass.ops.iter().zip(cycles).enumerate();
    ops.map(|(nth, (own, &cycles))| {
        let is_own = |what| matches!(what, Operand::Made { op, .. } if usize::from(op) == nth);
        let writes = pass.writes.iter().filter(|write| is_own(write.what));
        let writes = writes.map(|write| (write.into, VEC, true));
        let reads = own.operands.iter().filter_map(read);
        (cycles, reads.chain(writes).collect())
    })
    .collect()
}

// Repeats of a run to look for a steady state in, repeats of one step not
// worth looking, and runs of a loop too few to look for a period among.
const STEADY_PROBE: i64 = 4;
const CARRIED_STEP_REPEATS: i64 = 8;
const SHORT_RUNS: usize = 4;

/// What a step does, in program order.
#[derive(Clone, Copy, PartialEq)]
enum Action {
    // The CPU waits for the tile, then issues the copy. `moves` tells apart two
    // copies of a slot that take equally long.
    Copy { cycles: i64, moves: i64 },
    // The CPU waits for the tiles it reads and writes, then works.
    Host { cycles: i64 },
    Issue { pass: PassId },
}

/// How many steps a sweep has at least.
const SWEEP_STEPS: usize = 8;

/// Each action comes with the number of accesses it makes.
#[derive(Clone, PartialEq)]
struct Step<T = Touch> {
    actions: Vec<(Action, usize)>,
    touches: Vec<T>,
}
impl<T> Default for Step<T> {
    fn default() -> Self {
        Self {
            actions: vec![],
            touches: vec![],
        }
    }
}
impl<T> Step<T> {
    fn push(&mut self, (action, touches): (Action, impl IntoIterator<Item = T>)) {
        let before = self.touches.len();
        self.touches.extend(touches);
        self.actions.push((action, self.touches.len() - before));
    }
    fn iter(&self) -> impl Iterator<Item = (Action, &[T])> {
        let mut rest = &self.touches[..];
        self.actions.iter().map(move |&(action, count)| {
            let (touches, after) = rest.split_at(count);
            rest = after;
            (action, touches)
        })
    }
}

/// A sweep is a tree of runs. A node below the step count is a step, any
/// other one a list of (node, repeats).
type Node = usize;
type Runs = Vec<(Node, i64)>;

/// The distinct steps of a nest, and the runs of them it is.
pub struct Schedule {
    steps: Vec<Step<Access>>,
    prologue: Step<Access>,
    epilogue: Step<Access>,
    /// By pass, how many waits it has.
    waits: Vec<i64>,
    layout: Layout,
    runs: Vec<Runs>,
    root: Node,
}

/// A long loop repeats itself between its first and last indices. The table
/// holds two of these stretches and the tree repeats the second.
struct Span {
    /// The loop's position.
    position: usize,
    second: usize,
    chunk: usize,
    copies: usize,
    table: usize,
}

impl Span {
    /// A stretch holds whole blocks of every input and whole slot turns.
    fn new(position: usize, extent: i64, chunk: i64, whole: bool) -> Self {
        const EDGE: i64 = 3;
        let copies = (extent - 2 * EDGE) / chunk;
        if whole || copies < 3 {
            return Self {
                position,
                second: 0,
                chunk: 0,
                copies: 2,
                table: extent as usize,
            };
        }
        Self {
            position,
            second: (EDGE + chunk) as usize,
            chunk: chunk as usize,
            copies: copies as usize,
            table: (extent - (copies - 2) * chunk) as usize,
        }
    }
    fn coordinate(&self, i: usize) -> i64 {
        let skipped = if i < self.second + self.chunk {
            0
        } else {
            (self.copies - 2) * self.chunk
        };
        (i + skipped) as i64
    }
    fn stretch(&self, items: &[Node], out: &mut Vec<Node>) {
        let after = self.second + self.chunk;
        out.extend_from_slice(&items[..self.second]);
        for _ in 1..self.copies {
            out.extend_from_slice(&items[self.second..after]);
        }
        out.extend_from_slice(&items[after..]);
    }
}

fn spans(plan: &Plan, traffic: &Traffic) -> Vec<Span> {
    let mut whole = [false; MAX_LOOPS];
    let mut chunks = [1; MAX_LOOPS];
    for (position, chunk) in chunks.iter_mut().enumerate() {
        *chunk = traffic.turns_together(position);
    }
    // A test of the first or the last index holds on the same edge of every
    // table. Any other does not, nor does a load of uneven blocks.
    let copies = traffic.loads.iter().map(|load| &load.on);
    let passes = plan.passes.iter().map(|pass| &pass.on);
    let tests = copies
        .chain(traffic.stores.iter().map(|store| &store.on))
        .chain(passes.chain(plan.sparse.iter().map(|sparse| &sparse.on)))
        .flat_map(|steps| steps.iter());
    for condition in tests {
        let last = plan.count(condition.loops) - 1;
        let edge = match condition.test {
            Test::Is(n) => n == 0 || n == last,
            Test::Above(n) => n == 0 || n == last - 1,
            Test::Below(n) => n == 1 || n == last,
            Test::Starts(every) => {
                let mut loops = condition.loops.iter();
                let only = loops.next().filter(|_| loops.next().is_none());
                if let Some(position) = only {
                    chunks[position] = lcm(chunks[position], every);
                }
                only.is_some()
            }
        };
        if !edge {
            condition.loops.iter().for_each(|p| whole[p] = true);
        }
    }
    for position in traffic.loads.iter().flat_map(Load::uneven) {
        whole[position] = true;
    }
    let loops = plan.loops.iter().enumerate().filter(|(_, l)| l.steps > 1);
    loops
        .map(|(p, l)| Span::new(p, l.steps, 2 * chunks[p], whole[p]))
        .collect()
}

/// The steps of a sweep of the inner loops, which are the same whenever it finds the same
/// outside.
struct Sweep {
    /// What it sees at its first step, what the step behind it sees, and the stores that
    /// the step ahead of it has left.
    from: Vec<i64>,
    to: Vec<i64>,
    left: Vec<(Action, [Touch; 1])>,
    /// Where its steps start, and the stores it leaves itself.
    start: usize,
    leaves: Vec<(Action, [Touch; 1])>,
}

/// Goes to the next step of a table; false behind the last one.
fn advance(table: &mut [usize], spans: &[Span], position: &mut Position) -> bool {
    for (i, span) in table.iter_mut().zip(spans).rev() {
        *i += 1;
        if *i < span.table {
            position[span.position] = span.coordinate(*i);
            return true;
        }
        *i = 0;
        position[span.position] = 0;
    }
    false
}

/// The length of the shortest piece the items repeat.
fn period(items: &[Node]) -> usize {
    let mut failure = vec![0; items.len()];
    let mut k = 0;
    for i in 1..items.len() {
        while k > 0 && items[i] != items[k] {
            k = failure[k - 1]
        }
        k += usize::from(items[i] == items[k]);
        failure[i] = k
    }
    items.len() - failure.last().copied().unwrap_or(0)
}

fn encode(items: &[Node]) -> Runs {
    items
        .chunk_by(|a, b| a == b)
        .map(|run| (run[0], run.len() as i64))
        .collect()
}

/// Equal lists of runs are one node.
struct Tree {
    runs: Vec<Runs>,
    nodes: HashMap<Runs, Node>,
    steps: usize,
}

impl Tree {
    fn node(&mut self, runs: Runs) -> Node {
        let next = self.steps + self.runs.len();
        *self.nodes.entry(runs).or_insert_with_key(|runs| {
            self.runs.push(runs.clone());
            next
        })
    }

    /// Cut one loop's children between the first and the last at the period
    /// they repeat with, for example two slots taking turns.
    fn cut(&mut self, items: &[Node]) -> Node {
        let found = encode(items);
        if found.len() <= SHORT_RUNS {
            return self.node(found);
        }
        let inner = &items[1..items.len() - 1];
        let length = period(inner);
        let repeats = inner.len() / length;
        if repeats < 2 {
            return self.node(found);
        }
        let piece = self.node(encode(&inner[..length]));
        let mut runs = vec![(items[0], 1), (piece, repeats as i64)];
        runs.extend(encode(&inner[repeats * length..]));
        runs.push((items[items.len() - 1], 1));
        self.node(runs)
    }
}

impl Schedule {
    pub(super) fn new(plan: &Plan, traffic: &Traffic, works: &[Work]) -> Self {
        let spans = spans(plan, traffic);
        let slot = |buffer, at: &Position| 2 * buffer + traffic.slot(plan, buffer, at);
        let copy = |agent, slot: usize, cycles, moves| {
            let touch = (slot, agent, agent == LOAD);
            (Action::Copy { cycles, moves }, [touch])
        };
        let load = |load: &Load, at: &Position| {
            let (bytes, cycles) = load.moved(plan, at);
            copy(LOAD, slot(load.buffer, at), cycles, bytes)
        };
        // The CPU waits for the place of a copy.
        let place = |table: Option<BufferId>, at: &Position| {
            table.map(|table| (Action::Host { cycles: 0 }, [(slot(table, at), VEC, false)]))
        };
        let packed = &traffic.packed;
        let gather = plan.sparse.filter(|sparse| sparse.counts.is_none());
        let pack = plan.sparse.filter(|sparse| sparse.counts.is_some());
        let mut position = Position::default();
        // The table of a sparse matrix loads before the tiles. The addresses
        // wait for it and the row pointers, so later loads can overlap the
        // first pass.
        let mut prologue = Step::default();
        if let Some(sparse) = &gather {
            prologue.push(copy(LOAD, slot(sparse.table, &position), packed.table, 0));
        }
        for &(table, cycles) in &traffic.tables {
            prologue.push(copy(LOAD, slot(table, &position), cycles, 0));
        }
        for entry in &traffic.loads {
            if entry.once || entry.ahead && plan.runs(&entry.on, &position) {
                if let Some(read) = place(entry.table, &position) {
                    prologue.push(read);
                }
                prologue.push(load(entry, &position));
            }
        }
        let touched: Vec<_> = plan
            .passes
            .iter()
            .zip(works)
            .map(|(pass, work)| touches(pass, work))
            .collect();
        let hosted = plan.passes.iter().zip(works);
        let hosted: Vec<_> = hosted.map(|(pass, work)| host_ops(pass, work)).collect();
        let mut table = vec![0; spans.len()];
        let mut kinds = Vec::with_capacity(spans.iter().map(|s| s.table).product());
        let sweep = spans.last().map_or(1, |span| span.table);
        let mut steps: Vec<Step> = vec![];
        let mut step = Step::default();
        let mut pending = vec![];
        let mut finished = vec![];
        // Sweeps of the loops behind the first, behind the second and so on.
        let lengths = (1..spans.len()).map(|outer| {
            let inside = spans[outer..].iter();
            inside.map(|span| span.table).product::<usize>()
        });
        let lengths: Vec<_> = lengths
            .take_while(|&length| length >= SWEEP_STEPS)
            .collect();
        let mut sweeps: Vec<Vec<Sweep>> = lengths.iter().map(|_| vec![]).collect();
        // Notes what the sweeps that have come to their end leave.
        let end = |sweeps: &mut [Vec<Sweep>], steps: usize, pending: &Vec<_>| {
            for (own, length) in sweeps.iter_mut().zip(&lengths) {
                let ended = own.last_mut().filter(|own| own.start + length == steps);
                ended
                    .into_iter()
                    .for_each(|own| own.leaves.clone_from(pending));
            }
        };
        'steps: loop {
            for (level, length) in lengths.iter().enumerate() {
                let outer = level + 1;
                if table[outer..].iter().any(|&i| i != 0) {
                    continue;
                }
                let inner = spans[outer].position;
                let mut last = position;
                for (place, own) in last.iter_mut().zip(plan.loops.iter()).skip(inner) {
                    *place = own.steps - 1;
                }
                let from = traffic.seen(plan, &position, inner);
                let to = plan
                    .next(last)
                    .map_or(vec![], |at| traffic.seen(plan, &at, inner));
                let is_same =
                    |other: &&Sweep| other.from == from && other.to == to && other.left == pending;
                let Some(known) = sweeps[level].iter().find(is_same) else {
                    sweeps[level].push(Sweep {
                        from,
                        to,
                        left: pending.clone(),
                        start: kinds.len(),
                        leaves: vec![],
                    });
                    continue;
                };
                kinds.extend_from_within(known.start..known.start + length);
                pending.clone_from(&known.leaves);
                end(&mut sweeps[..level], kinds.len(), &pending);
                if !advance(&mut table[..outer], &spans, &mut position) {
                    break 'steps;
                }
                continue 'steps;
            }
            step.actions.clear();
            step.touches.clear();
            let next = plan.next(position);
            for entry in traffic.loads.iter().filter(|entry| !entry.once) {
                let reader = if entry.ahead { next } else { Some(position) };
                if let Some(at) = reader.filter(|at| plan.runs(&entry.on, at)) {
                    if let Some(read) = place(entry.table, &at) {
                        step.push(read);
                    }
                    step.push(load(entry, &at));
                }
            }
            if let Some(sparse) = gather.filter(|sparse| plan.runs(&sparse.on, &position)) {
                let addresses = [sparse.pointers, sparse.table];
                let read = addresses.map(|buffer| (slot(buffer, &position), VEC, false));
                step.push((Action::Host { cycles: 0 }, read));
                for _ in 0..sparse.blocks_per_tile {
                    for (buffer, cycles) in
                        [(sparse.data, packed.data), (sparse.indices, packed.indices)]
                    {
                        step.push(copy(LOAD, slot(buffer, &position), cycles, 0));
                    }
                }
            }
            for &pass in &plan.order {
                if !plan.runs(&plan.passes[pass].on, &position) {
                    continue;
                }
                let here =
                    |&(buffer, agent, write): &Touch| (slot(buffer, &position), agent, write);
                if works[pass].host.is_none() {
                    step.push((Action::Issue { pass }, touched[pass].iter().map(here)));
                }
                for &(cycles, ref touched) in &hosted[pass] {
                    step.push((Action::Host { cycles }, touched.iter().map(here)));
                }
            }
            if let Some(sparse) = &pack {
                // The CPU copies the last row pointer back into the running
                // count, issues the packed stores, then advances the table.
                let pointers = slot(sparse.pointers, &position);
                step.push((
                    Action::Host {
                        cycles: HOST_ELEMENT,
                    },
                    Some((pointers, VEC, false)),
                ));
                step.push(copy(STORE, pointers, packed.pointers, 0));
                step.push(copy(STORE, slot(sparse.data, &position), packed.data, 0));
                step.push(copy(
                    STORE,
                    slot(sparse.indices, &position),
                    packed.indices,
                    0,
                ));
                step.push((
                    Action::Host {
                        cycles: 2 * HOST_ELEMENT,
                    },
                    None,
                ));
            }
            for (stream, store) in traffic.stores.iter().enumerate() {
                if plan.runs(&store.on, &position) {
                    let slot = slot(store.buffer, &position);
                    finished.extend(place(store.table, &position));
                    finished.push(copy(STORE, slot, store.cycles, stream as i64));
                }
            }
            // A store that trails its pass goes out on the next step.
            if plan.has_two_in_flight {
                std::mem::swap(&mut pending, &mut finished);
            }
            finished.drain(..).for_each(|store| step.push(store));
            // Most steps repeat that of the sweep before.
            let before = kinds.len().checked_sub(sweep).map(|at| kinds[at]);
            let known = before.filter(|&kind| steps[kind] == step);
            let known = known.or_else(|| steps.iter().position(|other| *other == step));
            kinds.push(known.unwrap_or_else(|| {
                steps.push(step.clone());
                steps.len() - 1
            }));
            end(&mut sweeps, kinds.len(), &pending);
            if !advance(&mut table, &spans, &mut position) {
                break;
            }
        }
        let mut epilogue = Step::default();
        pending.into_iter().for_each(|store| epilogue.push(store));
        if let Some(sparse) = &pack {
            epilogue.push(copy(STORE, slot(sparse.table, &position), packed.table, 0));
        }

        let mut tree = Tree {
            runs: vec![],
            nodes: HashMap::new(),
            steps: steps.len(),
        };
        let mut items = vec![];
        for s in spans.iter().rev() {
            kinds = kinds
                .chunks_exact(s.table)
                .map(|children| {
                    items.clear();
                    s.stretch(children, &mut items);
                    tree.cut(&items)
                })
                .collect();
        }
        let all = steps.iter().chain([&prologue, &epilogue]);
        let layout = Layout::new(all, plan.buffers.len(), traffic.latency);
        Self {
            steps: steps
                .iter()
                .map(|step| placed(step, &layout.places))
                .collect(),
            prologue: placed(&prologue, &layout.places),
            epilogue: placed(&epilogue, &layout.places),
            waits: waits_by_pass(plan, traffic, works, &touched),
            layout,
            runs: tree.runs,
            root: kinds[0],
        }
    }
}

fn access(touch: Touch, places: &[Option<usize>]) -> Access {
    let place = |at: usize| places[at];
    // There are no more than counters, and two kinds.
    let store = awaited(touch).find(|at| at % COUNTERS == STORE);
    Access {
        slot: touch.0,
        loads: touch.1 == LOAD,
        vector: touch.1 == VEC,
        waits: Few::collect(awaited(touch).filter_map(place)).unwrap_or_default(),
        store: store.and_then(place),
        sets: Few::collect(made(touch).filter_map(place)).unwrap_or_default(),
    }
}
fn placed(step: &Step, places: &[Option<usize>]) -> Step<Access> {
    let touches = step.touches.iter();
    Step {
        actions: step.actions.clone(),
        touches: touches.map(|&touch| access(touch, places)).collect(),
    }
}

/// A traced walk records the windows of the steps it carries out. A proof
/// repeats steps to look for a steady state, and the rest of a run that has none
/// is only timed: both record no windows.
#[derive(Clone, Copy, PartialEq)]
enum Walk {
    Traced,
    Proof,
    Rest,
}

/// The cycles of work that has not been issued yet, for the units that do one
/// thing at a time.
#[derive(Clone, Copy, Default)]
struct Left {
    dma: i64,
    matrix: i64,
    vector: i64,
}
impl Left {
    /// Of a pass, how often it still runs.
    fn passes(&mut self, units: Units, span: i64, times: i64) {
        let unit = match units.matrix_op {
            Some(_) => &mut self.matrix,
            None => &mut self.vector,
        };
        *unit += span * times;
    }
    /// The work between this and a later time, done once more so many times.
    fn repeat(&mut self, before: Self, times: i64) {
        self.dma -= (before.dma - self.dma) * times;
        self.matrix -= (before.matrix - self.matrix) * times;
        self.vector -= (before.vector - self.vector) * times;
    }
}

struct Timer<'a> {
    plan: &'a Plan,
    schedule: &'a Schedule,
    /// By pass.
    prices: &'a [Price],
    state: State,
    saved: Vec<i64>,
    unsteady: Vec<(Node, i64)>,
    left: Left,
    limit: i64,
    trace: Option<&'a mut Vec<Busy>>,
}

impl Timer<'_> {
    /// None once the program is known to end after the limit.
    fn step(&mut self, step: &Step<Access>, walk: Walk) -> Option<()> {
        let Self {
            plan,
            schedule,
            prices,
            state,
            left,
            trace,
            ..
        } = self;
        let layout = &schedule.layout;
        let mut tell = |pass: PassId, accesses: &[Access], ran: &Ran| {
            let Some(windows) = trace.as_mut().filter(|_| walk == Walk::Traced) else {
                return;
            };
            let units = plan.passes[pass].units;
            let matrix = units.matrix_op.is_some();
            let [_, computes, end] = ran.vector;
            let vector = (computes, end);
            let (start, end) = if matrix { ran.matrix_op.into() } else { vector };
            windows.push(Busy {
                pass,
                start,
                end,
                slots: accesses.iter().fold(0, |slots, access| {
                    slots | ((access.slot & 1) as Slots) << (access.slot / 2)
                }),
                riding: (matrix && units.vector).then_some(vector),
            });
        };
        for (action, accesses) in step.iter() {
            match action {
                Action::Copy { cycles, .. } => {
                    left.dma -= cycles;
                    state.copy(layout, &accesses[0], cycles, &mut tell);
                }
                Action::Host { cycles } => {
                    let ready = accesses.iter().map(|access| access.ready(&state.times));
                    let ready = ready.fold(NEVER, i64::max);
                    let clock = clock_of(&mut state.times);
                    clock::wait(clock, ready);
                    clock::work(clock, cycles);
                }
                Action::Issue { pass } => {
                    let (price, waits) = (&prices[pass], schedule.waits[pass]);
                    left.passes(plan.passes[pass].units, price.span, -1);
                    state.issue(layout, pass, price, waits, accesses, &mut tell);
                }
            }
        }
        self.in_time().then_some(())
    }

    /// Whether the program may still end in time.
    fn in_time(&self) -> bool {
        let Self { state, left, .. } = self;
        let times = &state.times;
        // The DRAM moves the data of one copy at a time.
        let copied = times[clock::LOADS].max(times[clock::STORES]);
        let end = (copied + left.dma)
            .max(times[clock::MATRIX_OP] + left.matrix)
            .max(times[clock::VECTOR] + left.vector);
        times[END].max(end) <= self.limit
    }

    fn node(&mut self, node: Node, walk: Walk) -> Option<()> {
        let schedule = self.schedule;
        if let Some(actions) = schedule.steps.get(node) {
            return self.step(actions, walk);
        }
        for &(child, count) in &schedule.runs[node - schedule.steps.len()] {
            self.run(child, count, walk)?
        }
        Some(())
    }

    fn run(&mut self, node: Node, count: i64, mut walk: Walk) -> Option<()> {
        let leaf = node < self.schedule.steps.len();
        if walk != Walk::Rest && self.unsteady.contains(&(node, count)) {
            walk = Walk::Rest
        }
        if count == 1 || leaf && count <= CARRIED_STEP_REPEATS {
            for _ in 0..count {
                self.node(node, walk)?
            }
            return Some(());
        }
        let base = self.saved.len();
        for done in 1..=count {
            self.saved.truncate(base);
            self.saved.extend_from_slice(&self.state.times);
            let sent = self.state.sent.clone();
            let left = self.left;
            self.node(node, walk)?;
            if done == count {
                break;
            }
            let is_alike = sent == self.state.sent;
            let steady = is_alike.then(|| self.steady(node, base, left, walk));
            if let Some(advance) = steady.flatten() {
                self.left.repeat(left, count - done);
                let before = &self.saved[base..];
                for (now, &old) in self.state.times.iter_mut().zip(before) {
                    if reachable(*now) && *now != old {
                        *now += (count - done) * advance
                    }
                }
                break;
            }
            if done == STEADY_PROBE && walk != Walk::Rest {
                self.unsteady.push((node, count));
                walk = Walk::Rest
            }
        }
        self.saved.truncate(base);
        self.in_time().then_some(())
    }

    /// Every entry a repeat moves must move by one amount, and owe nothing
    /// to the entries it leaves alone. Each further repeat then moves the
    /// same entries by the same amount.
    fn steady(&mut self, node: Node, base: usize, before: Left, walk: Walk) -> Option<i64> {
        let mut advance = 0;
        let mut fixed = false;
        let mut both = self.saved[base..].iter().zip(&self.state.times);
        let together = both.all(|(&old, &now)| {
            if !reachable(old) || !reachable(now) {
                return reachable(old) == reachable(now);
            }
            let gap = now - old;
            if gap == 0 {
                fixed = true;
                return true;
            }
            if advance == 0 {
                advance = gap
            }
            gap > 0 && gap == advance
        });
        if !together {
            return None;
        }
        if advance == 0 || !fixed {
            return (advance > 0).then_some(advance);
        }
        let middle = self.saved.len();
        let ends = self.state.clone();
        for (now, &old) in self.state.times.iter_mut().zip(&self.saved[base..]) {
            *now = if *now == old { NEVER } else { old }
        }
        let proof = if walk == Walk::Traced {
            Walk::Proof
        } else {
            walk
        };
        let left = std::mem::replace(&mut self.left, before);
        let ended = self.node(node, proof);
        self.left = left;
        let before = self.saved[base..middle].iter();
        let mut again = self.state.times.iter().zip(before.zip(&ends.times));
        let same = ended.is_some()
            && self.state.sent == ends.sent
            && again.all(|(again, (old, now))| {
                if old == now || !reachable(*now) {
                    !reachable(*again)
                } else {
                    again == now
                }
            });
        self.state = ends;
        same.then_some(advance)
    }
}

/// The cycles of the whole nest, `i64::MAX` once they are known to pass the
/// limit. `copies` are the cycles of all copies together.
pub(super) fn latency(
    plan: &Plan,
    schedule: &Schedule,
    prices: &[Price],
    copies: i64,
    limit: i64,
    trace: Option<&mut Vec<Busy>>,
) -> i64 {
    let mut left = Left {
        dma: copies,
        ..Left::default()
    };
    for (pass, price) in plan.passes.iter().zip(prices) {
        if pass.units != Units::default() {
            left.passes(pass.units, price.span, plan.times(&pass.on));
        }
    }
    let mut timer = Timer {
        plan,
        schedule,
        prices,
        state: State::new(&schedule.layout),
        saved: vec![],
        unsteady: vec![],
        left,
        limit,
        trace,
    };
    let ended = timer
        .step(&schedule.prologue, Walk::Traced)
        .and_then(|()| timer.node(schedule.root, Walk::Traced))
        .and_then(|()| timer.step(&schedule.epilogue, Walk::Traced));
    ended.map_or(i64::MAX, |()| timer.state.times[END])
}
