//! Walks a kernel on the times of its recording. For each event the rules say, on
//! the recorded times of all that came before, when it may start: `clock` is asked,
//! nothing here knows a rule. The work that lies between the times then goes into
//! the steps behind the recording.
use super::recording::{CpuTimes, MatrixOpTimes, Recording, Span, VectorTimes};
use super::resources::{Raise, Reason, Resources};
use crate::backend::voyager::clock::{self, Clock, Delay, Issue, Ran, Sends, CLOCKS, CPU, STORES};
use crate::backend::voyager::hardware::{ceil, CPU_COPY_CYCLES};
use crate::codegen::plan::{Engine, Price};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// How much later than the rules allow an event may start: a counter goes up some
/// cycles behind the end it stands for.
const HANDSHAKE_CYCLES: i64 = 32;

const NOTHING: Sends = Sends {
    commands: 0,
    matrix_op: [0; 2],
    sparse: [0; 2],
    vector: [0; 2],
    further: 0,
};

/// A piece of the work of an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Piece {
    /// Of the CPU ahead of the operation, for none of the program.
    Between,
    /// Of the CPU behind the end of a wait.
    Poll,
    CopyStart,
    /// Of so many bytes.
    Load(i64),
    Store(i64),
    Cpu,
    /// A part of the CPU's work for a dispatch.
    Sends(usize),
    Fill,
    /// The matrix op of a pass, or a pass of the vector unit alone.
    MatrixOp,
    Vector,
    /// How long the array computes until its buffers are full.
    Ahead,
    /// Until it goes on once the vector unit has started.
    Resume,
    /// From the end of the matrix op, or of a pass of the vector unit, to its counter.
    Tail,
    Post,
    FirstRow,
    Riding,
    RidingAtMost,
    /// This run of the vector unit, of a pass that takes several.
    Run(usize),
}

impl Piece {
    pub fn name(self) -> &'static str {
        match self {
            Self::Between | Self::Poll => "the CPU's work beside",
            Self::CopyStart | Self::Sends(_) => "the CPU's work for",
            Self::Load(_) | Self::Store(_) => "the copy",
            Self::Cpu | Self::MatrixOp | Self::Vector | Self::Run(_) => "the work",
            Self::Fill => "the time to fill the unit",
            Self::Ahead => "how far the array runs ahead",
            Self::Resume => "when the array goes on",
            Self::Tail | Self::Post => "the tail",
            Self::FirstRow => "the first row",
            Self::Riding | Self::RidingAtMost => "the vector unit's part",
        }
    }

    /// The same for copies of any size.
    fn kind(self) -> Self {
        match self {
            Self::Load(_) => Self::Load(0),
            Self::Store(_) => Self::Store(0),
            other => other,
        }
    }

    pub fn copy(loads: bool, bytes: i64) -> Self {
        match loads {
            true => Self::Load(bytes),
            false => Self::Store(bytes),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Right,
    /// The hardware does not wait for something that the rules have.
    Early,
    /// The hardware waits for something that the rules do not have.
    Late,
    /// The work ahead of the event is not as estimated.
    Work,
    /// The CPU's work between two operations, which the estimator does not count.
    Between,
}

/// The recorded cycles of a piece of work, and the estimated ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    pub recorded: i64,
    pub estimated: i64,
}

/// One recorded event against the rules.
#[derive(Clone, Debug)]
pub struct Check {
    pub node: i64,
    pub path: Vec<i64>,
    pub what: &'static str,
    pub reason: Reason,
    pub release: i64,
    pub time: i64,
    pub verdict: Verdict,
}

/// A recorded kernel while it is walked.
#[derive(Clone)]
struct Kernel {
    recording: Rc<Recording>,
    /// From the times of the recording to those of the walk.
    shift: i64,
    /// How many entries of each list are behind us.
    cpu: usize,
    dma: usize,
    array: usize,
    matrix_vector: usize,
    vector: usize,
    steps: i64,
    /// Behind the steps that are given.
    is_predicting: bool,
}

/// The end of a step, or of the kernel, in cycles since the kernel began.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prediction {
    /// None for the kernel.
    pub step: Option<i64>,
    pub predicted: i64,
    pub recorded: i64,
}

/// A recorded store.
#[derive(Clone)]
struct Store {
    node: i64,
    bytes: i64,
    /// From when on its data could move until its end.
    span: Span,
    /// The cycles its data take.
    estimated: i64,
}

#[derive(Clone, Default)]
pub struct Replay {
    kernel: Option<Kernel>,
    pub checks: Vec<Check>,
    /// The work of each recorded operation, for the reports; and that of the kernel
    /// this place is in, if it is a recorded one.
    pub works: BTreeMap<(i64, Piece), Vec<Work>>,
    kernel_works: Option<BTreeMap<(i64, Piece), Vec<Work>>>,
    /// The recorded stores of the kernel, and when the data of the loads beside them
    /// move.
    stores: Vec<Store>,
    loads: Vec<Span>,
    /// The pieces that no recorded step tells, and that the latency depends on.
    pub unknown: BTreeSet<(i64, Piece)>,
    /// Of the kernel whose recording ended last.
    pub predictions: Vec<Prediction>,
    /// Why a recording is of another program.
    pub refused: Option<String>,
}

/// An operation, and the steps it runs on.
type At<'a> = (i64, &'a [i64]);

fn moved([start, end]: Span, shift: i64) -> Span {
    [start + shift, end + shift]
}

/// The least and the most work with which `end` gives the recorded end, or a work with
/// which it comes closest. `end` never falls.
fn fit(most: i64, recorded: i64, end: impl Fn(i64) -> i64) -> [i64; 2] {
    // The least work that is enough, or one more than the most.
    let least = |is_enough: &dyn Fn(i64) -> bool| {
        let (mut low, mut high) = (0, most.max(0) + 1);
        while low < high {
            let middle = (low + high) / 2;
            match is_enough(middle) {
                true => high = middle,
                false => low = middle + 1,
            }
        }
        low
    };
    let low = least(&|work| end(work) >= recorded);
    let high = least(&|work| end(work) > recorded) - 1;
    [low, high.max(low)]
}

/// A recorded dispatch while it is compared, with the work found so far.
struct Pass<'a> {
    at: At<'a>,
    /// The estimate, and the price with the work found so far.
    estimate: Price,
    price: Price,
    ran: Ran,
    sent: Sent,
    /// What the matrix op and the vector unit wait for.
    raised: [Raise; 2],
    /// When the vector unit had read the rows of the pass before.
    rows_read: i64,
    /// When they start.
    starts: [i64; 2],
}

impl Pass<'_> {
    /// What the rules say when all is sent as recorded.
    fn start(&self, mut clock: Clock) -> Ran {
        let [matrix_op, vector] = self.sent.at;
        clock[clock::MATRIX_OP_QUEUE..].fill(0);
        clock[CPU] = match self.price.engine {
            Engine::None => vector,
            _ => matrix_op,
        };
        let ready = [self.raised[0].at, self.raised[1].at.max(vector)];
        clock::dispatch(
            &mut clock,
            &self.price,
            &NOTHING,
            ready[0],
            ready[1],
            |_, _, _| {},
        )
    }

    /// What the rules say when the units start as recorded, with some other work.
    fn with(&self, change: impl Fn(&mut Price)) -> Ran {
        let mut price = self.price;
        price.fill = 0;
        change(&mut price);
        let [matrix_op, vector] = self.starts;
        let mut clock = [0; CLOCKS];
        clock[clock::MATRIX_OP] = matrix_op;
        clock[clock::VECTOR] = vector;
        clock[clock::ROWS_READ] = self.rows_read;
        clock::dispatch(
            &mut clock,
            &price,
            &NOTHING,
            matrix_op,
            vector,
            |_, _, _| {},
        )
    }

    fn why(&self, unit: usize) -> Reason {
        match self.raised[unit].at > self.sent.at[unit] {
            true => Reason::Operation(self.raised[unit].by),
            false => Reason::Cpu,
        }
    }
}

impl Resources {
    /// Whether this place is in the recorded steps of a kernel.
    pub fn is_recorded(&self) -> bool {
        let replay = self.replay.as_ref();
        replay.is_some_and(|replay| replay.kernel.is_some())
    }

    /// From here on the walk is on the times of this recording, whose first is now.
    pub fn replay_begins(&mut self, recording: Rc<Recording>) {
        let now = self.clock[CPU];
        let first = recording.cpu.iter().find_map(CpuTimes::span);
        let Some(replay) = &mut self.replay else {
            return;
        };
        replay.kernel_works = Some(BTreeMap::new());
        replay.stores.clear();
        replay.loads.clear();
        replay.kernel = first.map(|[start, _]| Kernel {
            recording,
            shift: now - start,
            cpu: 0,
            dma: 0,
            array: 0,
            matrix_vector: 0,
            vector: 0,
            steps: 0,
            is_predicting: false,
        });
    }

    /// A step of the innermost loop is walked.
    pub fn replay_step_ends(&mut self) {
        let Some(kernel) = self.recorded() else {
            return;
        };
        kernel.steps += 1;
        let steps = kernel.steps;
        let recording = kernel.recording.clone();
        self.predict(Some(steps));
        if steps == recording.iterations && steps < recording.steps {
            self.recording_ends();
        } else if let Some(kernel) = self.recorded().filter(|_| Some(steps) == recording.given) {
            kernel.is_predicting = true;
        }
    }

    /// The kernel is walked.
    pub fn replay_ends(&mut self) {
        self.predict(None);
        self.recording_ends();
        self.sample_stores();
        if let Some(replay) = &mut self.replay {
            let works = replay.kernel_works.take();
            replay.works.extend(works.into_iter().flatten());
        }
    }

    /// The last recorded event is behind us.
    fn recording_ends(&mut self) {
        let Some(kernel) = self.recorded() else {
            return;
        };
        let recording = &kernel.recording;
        let lists = [
            ("cpu", kernel.cpu, recording.cpu.len()),
            ("dma", kernel.dma, recording.dma.len()),
            ("array", kernel.array, recording.array.len()),
            (
                "matrix_vector",
                kernel.matrix_vector,
                recording.matrix_vector.len(),
            ),
            ("vector", kernel.vector, recording.vector.len()),
        ];
        // Of steps that are predicted only the entries of the CPU are counted.
        let counted = if kernel.is_predicting { 1 } else { lists.len() };
        let mut lists = lists[..counted].iter();
        let why = lists.find(|(_, walked, recorded)| walked != recorded);
        let why = why.map(|(name, walked, recorded)| {
            format!("`{name}` has {recorded} entries, the program {walked}")
        });
        let Some(replay) = &mut self.replay else {
            return;
        };
        replay.kernel = None;
        replay.refused = replay.refused.take().or(why);
    }

    /// Notes where a step ends beside where it ended in the recording.
    fn predict(&mut self, step: Option<i64>) {
        let now = self.clock[CPU];
        let Some(replay) = &mut self.replay else {
            return;
        };
        let Some(kernel) = replay.kernel.as_ref().filter(|kernel| kernel.is_predicting) else {
            return;
        };
        let entries = kernel.recording.cpu[..kernel.cpu.min(kernel.recording.cpu.len())].iter();
        let start = kernel.recording.cpu.iter().find_map(CpuTimes::span);
        let end = entries.rev().find_map(CpuTimes::span);
        if let (Some([start, _]), Some([_, end])) = (start, end) {
            replay.predictions.push(Prediction {
                step,
                predicted: now - kernel.shift - start,
                recorded: end - start,
            });
        }
    }

    /// The recorded kernel this place is in, also where its times are not given.
    fn recorded(&mut self) -> Option<&mut Kernel> {
        self.replay.as_mut()?.kernel.as_mut()
    }

    /// The one whose times the walk is on.
    fn replayed(&mut self) -> Option<&mut Kernel> {
        self.recorded().filter(|kernel| !kernel.is_predicting)
    }

    fn refuse<T>(&mut self, why: String) -> Option<T> {
        let replay = self.replay.as_mut()?;
        replay.kernel = None;
        replay.refused.get_or_insert(why);
        None
    }

    /// The next entry of the CPU, which must be a `kind`.
    fn next_cpu(
        &mut self,
        kind: &str,
        of: fn(&CpuTimes) -> Option<Span>,
    ) -> Option<(CpuTimes, Span)> {
        let kernel = self.recorded()?;
        let (at, shift) = (kernel.cpu, kernel.shift);
        kernel.cpu += 1;
        if kernel.is_predicting {
            return None;
        }
        let times = kernel.recording.cpu.get(at).map(|times| times.moved(shift));
        match times.and_then(|times| Some((of(&times)?, times))) {
            Some((span, times)) => Some((times, span)),
            None => self.refuse(format!("entry {at} of `cpu` is not the program's {kind}")),
        }
    }

    fn next_matrix_op(&mut self, engine: Engine) -> Option<MatrixOpTimes> {
        let kernel = self.replayed()?;
        let (list, next, name) = match engine {
            Engine::MatrixVector => (
                &kernel.recording.matrix_vector,
                &mut kernel.matrix_vector,
                "matrix_vector",
            ),
            _ => (&kernel.recording.array, &mut kernel.array, "array"),
        };
        let times = list.get(*next).map(|times| times.moved(kernel.shift));
        *next += 1;
        times.or_else(|| self.refuse(format!("`{name}` has fewer entries than the program")))
    }

    fn next_vector(&mut self) -> Option<VectorTimes> {
        let kernel = self.replayed()?;
        let times = kernel.recording.vector.get(kernel.vector);
        let times = times.map(|times| times.moved(kernel.shift));
        kernel.vector += 1;
        times.or_else(|| self.refuse("`vector` has fewer entries than the program".into()))
    }

    fn sample(&mut self, node: i64, piece: Piece, recorded: i64, estimated: i64) {
        let works = self
            .replay
            .as_mut()
            .and_then(|replay| replay.kernel_works.as_mut());
        if let Some(works) = works {
            let work = Work {
                recorded,
                estimated,
            };
            works.entry((node, piece)).or_default().push(work);
        }
    }

    /// The recorded cycles of a piece of work: its average, else the estimate, put
    /// right by how far off such pieces of the operation were, or of the kernel.
    fn recorded_cycles(&self, node: i64, piece: Piece, estimate: i64) -> Option<i64> {
        let works = self.replay.as_ref()?.kernel_works.as_ref()?;
        if let Some(works) = works.get(&(node, piece)) {
            return Some(average(works).round() as i64);
        }
        // Where every pass ended with its matrix op, its vector part is no longer than that.
        // This tells nothing of other operations.
        if let (Piece::Riding, Some(bounds)) = (piece, works.get(&(node, Piece::RidingAtMost))) {
            return bounds.iter().map(|work| work.recorded).min();
        }
        let alike = works
            .iter()
            .filter(|((_, other), _)| other.kind() == piece.kind());
        let own: Vec<_> = alike.clone().filter(|((of, _), _)| *of == node).collect();
        let alike = if own.is_empty() { alike.collect() } else { own };
        let alike: Vec<Work> = alike
            .into_iter()
            .flat_map(|(_, works)| works)
            .copied()
            .collect();
        if alike.is_empty() {
            return None;
        }
        let estimated: i64 = alike.iter().map(|work| work.estimated).sum();
        let recorded: i64 = alike.iter().map(|work| work.recorded).sum();
        Some(match estimated {
            0 => average(&alike).round() as i64,
            _ => (estimate as f64 * recorded as f64 / estimated as f64).round() as i64,
        })
    }

    /// The same, or the estimate where nothing is recorded.
    pub fn cycles_of(&mut self, node: i64, piece: Piece, estimate: i64) -> i64 {
        let recorded = self.recorded_cycles(node, piece, estimate);
        if recorded.is_none() && estimate > 0 {
            self.note_unknown(node, piece);
        }
        recorded.unwrap_or(estimate)
    }

    fn note_unknown(&mut self, node: i64, piece: Piece) {
        let replay = self.replay.as_mut();
        if let Some(replay) = replay.filter(|replay| replay.kernel_works.is_some()) {
            replay.unknown.insert((node, piece));
        }
    }

    /// Whether an event comes when the rules let it.
    fn compare(&mut self, at: At, what: &'static str, reason: Reason, release: i64, time: i64) {
        let verdict = match time - release {
            ..=-1 => Verdict::Early,
            0..=HANDSHAKE_CYCLES => Verdict::Right,
            _ => Verdict::Late,
        };
        self.note(at, what, reason, release, time, verdict);
    }

    /// Whether an event at the end of some work comes when the rules let it: with the
    /// estimated work, or with that which fits the recording best.
    fn compare_work(
        &mut self,
        at: At,
        what: &'static str,
        reason: Reason,
        [estimated, fitted]: [i64; 2],
        time: i64,
    ) {
        let fits = (0..=HANDSHAKE_CYCLES).contains(&(time - fitted));
        match fits && (time - estimated).abs() > HANDSHAKE_CYCLES {
            true => self.note(at, what, reason, estimated, time, Verdict::Work),
            false => self.compare(at, what, reason, fitted, time),
        }
    }

    fn note(
        &mut self,
        (node, path): At,
        what: &'static str,
        reason: Reason,
        release: i64,
        time: i64,
        verdict: Verdict,
    ) {
        if let Some(replay) = &mut self.replay {
            replay.checks.push(Check {
                node,
                path: path.to_vec(),
                what,
                reason,
                release,
                time,
                verdict,
            });
        }
    }

    /// The CPU goes on with an operation at `start`.
    fn cpu_begins(&mut self, at: At, start: i64) {
        let release = self.clock[CPU];
        let what = "the CPU goes on";
        match start - release > HANDSHAKE_CYCLES {
            true => self.note(at, what, Reason::Cpu, release, start, Verdict::Between),
            false => self.compare(at, what, Reason::Cpu, release, start),
        }
        self.sample(at.0, Piece::Between, (start - release).max(0), 0);
        self.clock[CPU] = start;
    }

    /// A wait of the CPU. Returns its times.
    pub fn replay_wait(&mut self, at: At, raise: Raise) -> Option<Span> {
        let now = self.clock[CPU];
        let of = |times: &CpuTimes| times.wait.map(|times| times.unwrap_or([0; 2]));
        let (times, span) = self.next_cpu("wait", of)?;
        if times.wait == Some(None) {
            return Some([now; 2]);
        }
        let [start, end] = span;
        self.cpu_begins(at, start);
        clock::wait(&mut self.clock, raise.at);
        let release = self.clock[CPU];
        let reason = match release > start {
            true => Reason::Operation(raise.by),
            false => Reason::Cpu,
        };
        self.compare(at, "the wait ends", reason, release, end);
        self.sample(at.0, Piece::Poll, (end - release).max(0), 0);
        self.clock[CPU] = end;
        Some([start, end])
    }

    /// Work of the CPU. Returns its times.
    pub fn replay_work(&mut self, at: At, estimate: i64) -> Option<Span> {
        let (_, [start, end]) = self.next_cpu("work", |times| times.work)?;
        self.cpu_begins(at, start);
        self.sample(at.0, Piece::Cpu, end - start, estimate);
        clock::work(&mut self.clock, end - start);
        Some([start, end])
    }

    /// A copy. Returns when the CPU starts it, and when the DMA runs it.
    pub fn replay_copy(
        &mut self,
        at: At,
        loads: bool,
        bytes: i64,
        [latency, stream]: [i64; 2],
    ) -> Option<[Span; 2]> {
        let (_, issue) = self.next_cpu("copy", |times| times.copy)?;
        let kernel = self.replayed()?;
        let times = kernel.recording.dma.get(kernel.dma).copied();
        let times = times.map(|times| moved(times, kernel.shift));
        kernel.dma += 1;
        let Some([start, end]) = times else {
            return self.refuse("`dma` has fewer entries than the program".into());
        };
        self.cpu_begins(at, issue[0]);
        let mut clock = self.clock;
        let started = clock::copy(&mut clock, loads, issue[1] - issue[0], latency, 0);
        self.clock[CPU] = clock[CPU];
        let reason = match started.start > issue[1] {
            true => Reason::Dma,
            false => Reason::Cpu,
        };
        self.compare(at, "the copy starts", reason, started.start, start);
        self.sample(at.0, Piece::CopyStart, issue[1] - issue[0], CPU_COPY_CYCLES);
        let span = [started.first, end.max(started.first)];
        if loads {
            self.sample(at.0, Piece::Load(bytes), span[1] - span[0], stream);
            self.note_load(span);
        } else if let Some(replay) = &mut self.replay {
            replay.stores.push(Store {
                node: at.0,
                bytes,
                span,
                estimated: stream,
            });
        }
        let engine = clock::engine(loads);
        self.clock[engine] = self.clock[engine].max(end);
        Some([issue, [start, end]])
    }

    /// The data of a load move in this span.
    pub fn note_load(&mut self, span: Span) {
        let is_recorded = self.replayed().is_some();
        if let Some(replay) = &mut self.replay {
            let is_beside = |store: &Store| store.span[1] > span[0];
            if is_recorded || replay.stores.last().is_some_and(is_beside) {
                replay.loads.push(span);
            }
        }
    }

    /// The cycles in which the data of a copy move that is not recorded.
    pub fn stream_of(&mut self, node: i64, loads: bool, bytes: i64, estimate: i64) -> i64 {
        if !loads {
            self.sample_stores();
        }
        self.cycles_of(node, Piece::copy(loads, bytes), estimate)
    }

    /// The work of the recorded stores: their time without that of the loads beside
    /// them. A load may still come beside one that has not ended, so such a one counts
    /// only if its operation has no other.
    fn sample_stores(&mut self) {
        let now = self.clock[CPU];
        let Some(replay) = &mut self.replay else {
            return;
        };
        let Some(works) = &mut replay.kernel_works else {
            return;
        };
        let mut found: BTreeMap<_, [Vec<Work>; 2]> = BTreeMap::new();
        for store in &replay.stores {
            let [first, end] = store.span;
            let loads = replay.loads.iter();
            let beside = loads.map(|&[from, until]| (until.min(end) - from.max(first)).max(0));
            let work = Work {
                recorded: (end - first - beside.sum::<i64>()).max(0),
                estimated: store.estimated,
            };
            let of = found.entry((store.node, Piece::Store(store.bytes)));
            of.or_default()[usize::from(end > now)].push(work);
        }
        for (of, [ended, open]) in found {
            works.insert(of, if ended.is_empty() { open } else { ended });
        }
    }

    /// What a load puts off behind the recorded stores: their ends have it in them. The
    /// last store ended at `stores` before the load.
    pub fn behind_recorded(&mut self, delay: Delay, stores: i64) -> Delay {
        let recorded = self.replay.as_ref().and_then(|replay| replay.stores.last());
        let recorded = recorded.map_or(delay.from, |store| store.span[1].max(delay.from));
        let end = delay.from + delay.cycles;
        let delay = Delay {
            from: recorded,
            cycles: (end - recorded).max(0),
        };
        self.clock[STORES] = delay.of(stores);
        delay
    }

    /// A dispatch whose units wait for `raised`. Returns its price with the recorded
    /// work, its times, and what the CPU did meanwhile.
    pub fn replay_dispatch(
        &mut self,
        at: At,
        price: &Price,
        sends: &Sends,
        raised: [Raise; 2],
    ) -> Option<(Price, Ran, Vec<(Issue, i64, i64)>)> {
        let multiplies = price.engine != Engine::None;
        let (cpu, [start, issued]) = self.next_cpu("dispatch", |times| times.dispatch)?;
        let matrix_op = match multiplies {
            true => Some(self.next_matrix_op(price.engine)?),
            false => None,
        };
        let vector = match price.vector {
            true => Some(self.next_vector()?),
            false => None,
        };
        let Some(sent) = Sent::new(&cpu, price, sends, start, issued) else {
            return self.refuse("a dispatch lacks the times of a unit's parameters".into());
        };
        self.cpu_begins(at, start);
        let recorded = parts(&sent.sends).into_iter().zip(parts(sends));
        for (i, (cycles, estimate)) in recorded.enumerate() {
            if has_part(price, i) {
                self.sample(at.0, Piece::Sends(i), cycles, estimate);
            }
        }
        let mut pass = Pass {
            at,
            estimate: *price,
            price: *price,
            ran: Ran {
                sent: sent.at,
                issued,
                ..Ran::default()
            },
            sent,
            raised,
            rows_read: self.clock[clock::ROWS_READ],
            starts: [0; 2],
        };
        self.compare_queues(&pass, start);
        if let Some(times) = &matrix_op {
            self.replay_matrix_op_start(&mut pass, times);
        }
        if let Some(times) = &vector {
            self.replay_vector_start(&mut pass, times);
        }
        if let Some(times) = &matrix_op {
            self.replay_matrix_op_end(&mut pass, times);
        }
        match (&vector, vector.as_ref().and_then(|times| times.first_row)) {
            (Some(times), Some(row)) if multiplies => self.replay_riding(&mut pass, times, row),
            (Some(times), _) => self.replay_runs(&mut pass, times),
            (None, _) => {}
        }
        clock::set(&mut self.clock, &pass.price, &pass.ran);
        if let Some(end) = vector.and_then(|times| times.end) {
            self.clock[clock::VECTOR] = end;
        }
        Some((pass.price, pass.ran, pass.sent.told(start)))
    }

    /// Whether the parameters of each unit go in once its queue has room.
    fn compare_queues(&mut self, pass: &Pass, start: i64) {
        let Pass { price, sent, .. } = pass;
        let mut told = vec![];
        let mut clock = self.clock;
        let [matrix_op, vector] = pass.raised.map(|raise| raise.at);
        let rule = clock::dispatch(
            &mut clock,
            price,
            &sent.sends,
            matrix_op,
            vector,
            |issue, from, until| told.push((issue, from, until)),
        );
        let commands = start + sent.sends.commands;
        let before = match price.engine {
            Engine::None => commands,
            _ => rule.sent[0],
        };
        let wanted = [
            commands + sent.sends.matrix_op[0],
            before + sent.sends.vector[0],
        ];
        for unit in 0..2 {
            let mut waits = told.iter().filter(|told| told.0 == Issue::IsFull);
            let room = waits.find(|told| told.1 == wanted[unit]).map(|told| told.2);
            let (release, time) = match (room, sent.held[unit]) {
                (None, None) => continue,
                (room, Some([from, until])) => (room.unwrap_or(from), until),
                (Some(room), None) => (room, sent.passed[unit]),
            };
            self.compare(pass.at, "the queue has room", Reason::Queue, release, time);
        }
    }

    fn replay_matrix_op_start(&mut self, pass: &mut Pass, times: &MatrixOpTimes) {
        let at = pass.at;
        self.compare_waits(pass, 0, "the matrix op's waits are met", times.ready);
        let estimated = pass.start(self.clock);
        let reason = match estimated.taken > estimated.matrix_op_ready {
            true => Reason::PassBefore,
            false => pass.why(0),
        };
        let what = "the unit takes the matrix op";
        self.compare(at, what, reason, estimated.taken, times.taken);
        // The time to fill the unit shows only where nothing else holds it up.
        let fill = std::mem::replace(&mut pass.price.fill, 0);
        let free = pass.start(self.clock);
        let most = (times.start - free.matrix_op_ready).max(0);
        pass.price.fill = fill.min(most);
        if times.start - free.matrix_op[0] > HANDSHAKE_CYCLES {
            pass.price.fill = most;
            self.sample(at.0, Piece::Fill, most, pass.estimate.fill);
        }
        let fitted = pass.start(self.clock);
        let reason = match free.matrix_op[0] > free.matrix_op_ready + pass.price.fill {
            true => Reason::PassBefore,
            false => Reason::Fill,
        };
        let rules = [estimated.matrix_op[0], fitted.matrix_op[0]];
        self.compare_work(at, "the matrix op starts", reason, rules, times.start);
        pass.starts[0] = times.start;
        pass.ran.matrix_op_ready = fitted.matrix_op_ready;
        pass.ran.taken = times.taken;
    }

    fn replay_vector_start(&mut self, pass: &mut Pass, times: &VectorTimes) {
        self.compare_waits(pass, 1, "the vector unit's waits are met", times.ready);
        let rule = pass.start(self.clock);
        let reason = match rule.vector[0] > rule.vector_ready {
            true => Reason::PassBefore,
            false => pass.why(1),
        };
        let what = "the vector unit starts";
        self.compare(pass.at, what, reason, rule.vector[0], times.start);
        let what = "the vector unit takes the pass";
        self.compare(pass.at, what, reason, rule.vector_taken, times.taken);
        pass.starts[1] = times.start;
        pass.ran.vector_ready = rule.vector_ready;
    }

    /// Whether the waits of a unit are met once the last counter is raised.
    fn compare_waits(&mut self, pass: &Pass, unit: usize, what: &'static str, met: Option<i64>) {
        let Raise { at, by } = pass.raised[unit];
        // One that was raised before is met when the unit gets to it.
        if let Some(met) = met.filter(|_| at > pass.sent.at[unit]) {
            self.compare(pass.at, what, Reason::Operation(by), at, met);
        }
    }

    fn replay_matrix_op_end(&mut self, pass: &mut Pass, times: &MatrixOpTimes) {
        let at = pass.at;
        let end = |span| pass.with(|price| price.span = span).matrix_op[1];
        let estimate = pass.estimate.span;
        let latency = times.end - times.start;
        // The work is what the stall leaves. One that is not known follows from how
        // far the array runs ahead by the rules, if that tells it to one percent.
        let [least, most] = fit(latency, times.end, end);
        let (span, work) = match times.hold {
            None => (latency, Some(latency)),
            Some(Some([from, until])) => {
                let work = latency - (until - from);
                (work, Some(work))
            }
            Some(None) => {
                let is_told = most - least <= (most / 100).max(1);
                (estimate.clamp(least, most), is_told.then_some(least))
            }
        };
        let fitted = match times.hold {
            Some(None) => end(span),
            _ => times.end,
        };
        let rules = [end(estimate), fitted];
        self.compare_work(at, "the matrix op ends", Reason::Work, rules, times.end);
        pass.price.span = span;
        if let Some(work) = work {
            self.sample(at.0, Piece::MatrixOp, work, estimate);
        }
        if let Some(done) = times.done {
            pass.price.tail = (done - times.end).max(0);
            self.sample(at.0, Piece::Tail, pass.price.tail, pass.estimate.tail);
        }
        let stalled = pass.with(|_| {}).stalled;
        let hold = times.hold.unwrap_or_default();
        if let Some([from, until]) = hold {
            // Rows of the pass before in the buffers tell nothing of this one.
            if from > pass.rows_read + HANDSHAKE_CYCLES {
                let estimate = lead_of(&pass.estimate);
                self.sample(at.0, Piece::Ahead, from - times.start, estimate);
            }
            let estimate = pass.estimate.resume;
            self.sample(at.0, Piece::Resume, until - pass.starts[1], estimate);
        }
        let (stops, goes_on) = ("the matrix op stands still", "the matrix op goes on");
        match (stalled, hold) {
            (Some([rule, _]), Some([from, _])) => {
                self.compare(at, stops, Reason::Buffers, rule, from);
            }
            (Some([from, until]), None) if times.hold.is_none() => {
                self.compare(at, goes_on, Reason::VectorUnit, until, from);
            }
            (None, Some([from, until])) => {
                self.compare(at, stops, Reason::Buffers, from, until);
            }
            _ => {}
        }
        if let (Some([_, rule]), Some([_, until])) = (stalled, hold) {
            self.compare(at, goes_on, Reason::VectorUnit, rule, until);
        }
        pass.ran.stalled = hold.or(stalled.filter(|_| times.hold.is_some()));
        pass.ran.matrix_op = [times.start, times.end];
        pass.ran.done = times.end + pass.price.tail;
    }

    /// The vector unit's part of a pass on both units.
    fn replay_riding(&mut self, pass: &mut Pass, times: &VectorTimes, first_row: i64) {
        let at = pass.at;
        let row = |skew| pass.with(|price| price.skew = skew).vector[1];
        let rule = row(pass.estimate.skew);
        let reason = match rule > times.start {
            true => Reason::FirstRow,
            false => Reason::VectorUnit,
        };
        let what = "the vector unit has a first row";
        self.compare(at, what, reason, rule, first_row);
        let [least, most] = fit(first_row - pass.ran.matrix_op[0], first_row, row);
        // One that was there before the vector unit tells nothing.
        if first_row - times.start > HANDSHAKE_CYCLES {
            self.sample(at.0, Piece::FirstRow, least, pass.estimate.skew);
        }
        pass.price.skew = pass.estimate.skew.clamp(least, most);
        let done = |riding| pass.with(|price| price.riding = riding).done;
        let estimate = pass.estimate.riding;
        let riding = times.done - first_row;
        let rules = [done(estimate), done(riding)];
        self.compare_work(
            at,
            "the vector unit is done",
            Reason::Work,
            rules,
            times.done,
        );
        // Of a pass that ends with its matrix op it tells the most the work can be.
        let piece = match times.done > pass.ran.done {
            true => Piece::Riding,
            false => Piece::RidingAtMost,
        };
        self.sample(at.0, piece, riding, estimate);
        pass.price.riding = riding;
        pass.ran.vector = [times.start, first_row, times.done];
        pass.ran.last_taken = times.taken;
        pass.ran.last_start = times.start;
        pass.ran.done = times.done;
    }

    /// A pass of the vector unit alone, in one or several runs.
    fn replay_runs(&mut self, pass: &mut Pass, times: &VectorTimes) {
        let node = pass.at.0;
        let end = times.end.unwrap_or(times.done);
        pass.price.span = end - times.start;
        pass.price.tail = times.done - end;
        self.sample(node, Piece::Vector, pass.price.span, pass.estimate.span);
        self.sample(node, Piece::Post, pass.price.tail, pass.estimate.tail);
        pass.ran.vector = [times.start, times.start, end];
        pass.ran.last_taken = times.taken;
        pass.ran.last_start = times.start;
        pass.ran.done = times.done;
        let [.., before, last] = times.runs[..] else {
            return;
        };
        let sent = &pass.sent;
        pass.ran.last_taken = sent.issued.max(before);
        pass.ran.last_start = last;
        // The end of a run shows where the next one starts at once, and has not waited for
        // its settings.
        let each = sent.sends.further / (times.runs.len() as i64 - 1);
        let ends = times.runs[1..].iter().copied().chain([end]);
        for (i, (&start, next)) in times.runs.iter().zip(ends).enumerate() {
            let settings = sent.at[1] + (i as i64 + 1) * each;
            let is_last = i + 1 == times.runs.len();
            if let Some(run) = pass.price.runs.get_mut(i) {
                *run = next - start;
            }
            if is_last || next > settings + HANDSHAKE_CYCLES {
                let estimate = pass.estimate.runs.get(i).copied().unwrap_or_default();
                self.sample(node, Piece::Run(i), next - start, estimate);
            }
        }
        // The CPU goes on once the last run is in the queue.
        let sent = &pass.sent;
        let mut clock = [0; CLOCKS];
        let [_, rest] = sent.sends.vector;
        clock[CPU] = sent.at[1] - rest;
        clock[clock::VECTOR] = times.start;
        let sends = Sends {
            vector: [0, rest],
            further: sent.sends.further,
            ..NOTHING
        };
        let taken = times.taken;
        let rule = clock::dispatch(&mut clock, &pass.price, &sends, 0, taken, |_, _, _| {});
        let what = "the last run is in the queue";
        self.compare(pass.at, what, Reason::Queue, rule.issued, sent.issued);
    }

    /// The price of a dispatch whose units wait until `ready`, and the CPU's work for it,
    /// with what was recorded.
    pub fn recorded_price(
        &mut self,
        node: i64,
        price: &Price,
        sends: &Sends,
        ready: [i64; 2],
    ) -> (Price, Sends) {
        let is_recorded = self
            .replay
            .as_ref()
            .is_some_and(|replay| replay.kernel_works.is_some());
        if !is_recorded {
            return (*price, *sends);
        }
        let mut parts = parts(sends);
        for (i, cycles) in parts.iter_mut().enumerate() {
            if has_part(price, i) {
                *cycles = self.cycles_of(node, Piece::Sends(i), *cycles);
            }
        }
        let [commands, a, b, c, d, e, f, further] = parts;
        let sends = Sends {
            commands,
            matrix_op: [a, b],
            sparse: [c, d],
            vector: [e, f],
            further,
        };
        let is_matrix_op = price.engine != Engine::None;
        let mut recorded = *price;
        let mut unknown = vec![];
        let mut set = |piece, field: fn(&mut Price) -> &mut i64| {
            let cycles = field(&mut recorded);
            match self.recorded_cycles(node, piece, *cycles) {
                Some(found) => *cycles = found,
                None => unknown.push((piece, field)),
            }
        };
        if is_matrix_op {
            set(Piece::Fill, |price| &mut price.fill);
            set(Piece::MatrixOp, |price| &mut price.span);
            set(Piece::Tail, |price| &mut price.tail);
            set(Piece::FirstRow, |price| &mut price.skew);
            set(Piece::Riding, |price| &mut price.riding);
            set(Piece::Resume, |price| &mut price.resume);
        } else {
            if price.runs.is_empty() {
                set(Piece::Vector, |price| &mut price.span);
            }
            set(Piece::Post, |price| &mut price.tail);
        }
        for (i, run) in recorded.runs.iter_mut().enumerate() {
            *run = self.cycles_of(node, Piece::Run(i), *run);
        }
        if !recorded.runs.is_empty() {
            recorded.span = recorded.runs.iter().sum();
        }
        // In steps of one cycle.
        recorded.first_row_steps = ceil(price.first_row_steps * recorded.span, price.steps);
        recorded.steps = recorded.span.max(1);
        let ahead = self.recorded_cycles(node, Piece::Ahead, lead_of(price));
        recorded.lead_steps = ahead.unwrap_or_else(|| {
            unknown.push((Piece::Ahead, |price| &mut price.lead_steps));
            let span = recorded.span;
            lead_of(&Price { span, ..*price })
        });
        // What is not known is named only where it changes something.
        let run = |price: &Price| {
            let [matrix_op, vector] = ready;
            clock::dispatch(
                &mut self.clock.clone(),
                price,
                &sends,
                matrix_op,
                vector,
                |_, _, _| {},
            )
        };
        let ran = run(&recorded);
        let matters = |field: fn(&mut Price) -> &mut i64| {
            [0, 2].iter().any(|times| {
                let mut other = recorded;
                *field(&mut other) *= times;
                run(&other) != ran
            })
        };
        let unknown: Vec<_> = unknown
            .into_iter()
            .filter(|(_, field)| matters(*field))
            .collect();
        for (piece, _) in unknown {
            self.note_unknown(node, piece);
        }
        (recorded, sends)
    }
}

pub fn average(works: &[Work]) -> f64 {
    let recorded: i64 = works.iter().map(|work| work.recorded).sum();
    recorded as f64 / works.len() as f64
}

/// The estimated cycles that the array computes until its buffers are full.
fn lead_of(price: &Price) -> i64 {
    ceil(price.lead_steps * price.span, price.steps).min(price.span)
}

/// Whether the CPU sends this part for such a dispatch.
fn has_part(price: &Price, part: usize) -> bool {
    match part {
        0 => true,
        1 | 2 => price.engine != Engine::None,
        3 | 4 => price.spmm,
        5 | 6 => price.vector,
        _ => !price.runs.is_empty(),
    }
}

fn parts(sends: &Sends) -> [i64; 8] {
    let Sends {
        commands,
        matrix_op: [a, b],
        sparse: [c, d],
        vector: [e, f],
        further,
    } = *sends;
    [commands, a, b, c, d, e, f, further]
}

/// What the CPU sent for a dispatch.
struct Sent {
    sends: Sends,
    /// When the parameters of the matrix op and of the vector unit are in.
    at: [i64; 2],
    /// While they had no room in the queue; and when they wanted in.
    held: [Option<Span>; 2],
    passed: [i64; 2],
    /// While those of the further runs had none.
    later_held: Vec<Span>,
    /// Of the matrix op, the sparse and the vector unit.
    spans: [Option<Span>; 3],
    issued: i64,
}

impl Sent {
    /// None if the times of a unit are missing.
    fn new(cpu: &CpuTimes, price: &Price, sends: &Sends, start: i64, issued: i64) -> Option<Self> {
        let matrix_op = match price.engine {
            Engine::None => None,
            Engine::Array => Some(cpu.array?),
            Engine::MatrixVector => Some(cpu.matrix_vector?),
        };
        let sparse = if price.spmm { Some(cpu.sparse?) } else { None };
        let vector = if price.vector {
            Some(cpu.vector?)
        } else {
            None
        };
        let held_in = |[from, until]: Span| {
            let mut full = cpu.full.iter().copied();
            full.find(|&[start, end]| start >= from && end <= until)
        };
        // Without a wait the two parts are cut as in the estimate.
        let split = |span: Option<Span>, estimate: [i64; 2]| {
            let Some([from, until]) = span else {
                return estimate;
            };
            match held_in([from, until]) {
                Some([start, end]) => [start - from, until - end],
                None => {
                    let whole = estimate.iter().sum::<i64>().max(1);
                    let first = (until - from) * estimate[0] / whole;
                    [first, until - from - first]
                }
            }
        };
        let vector_sent = vector.map_or(issued, |span| span[1]);
        let later = cpu.full.iter().filter(|span| span[0] >= vector_sent);
        let later_held: Vec<_> = later.copied().collect();
        let held: i64 = later_held.iter().map(|[from, until]| until - from).sum();
        let vector_sends = split(vector, sends.vector);
        let sends = Sends {
            commands: matrix_op.or(vector)?[0] - start,
            matrix_op: split(matrix_op, sends.matrix_op),
            sparse: split(sparse, sends.sparse),
            vector: vector_sends,
            further: issued - vector_sent - held,
        };
        Some(Self {
            sends,
            at: [sparse.or(matrix_op).map_or(0, |span| span[1]), vector_sent],
            held: [matrix_op.and_then(held_in), vector.and_then(held_in)],
            passed: [
                matrix_op.map_or(0, |span| span[0] + sends.matrix_op[0]),
                vector.map_or(0, |span| span[0] + sends.vector[0]),
            ],
            later_held,
            spans: [matrix_op, sparse, vector],
            issued,
        })
    }

    /// The same as the engine tells it.
    fn told(&self, start: i64) -> Vec<(Issue, i64, i64)> {
        let mut told = vec![(Issue::Sends, start, start + self.sends.commands)];
        let parts = [self.sends.matrix_op, self.sends.sparse, self.sends.vector];
        for (span, [first, rest]) in self.spans.iter().zip(parts) {
            if let Some([from, until]) = *span {
                told.push((Issue::Sends, from, from + first));
                told.push((Issue::IsFull, from + first, until - rest));
                told.push((Issue::Sends, until - rest, until));
            }
        }
        let mut sent = self.at[1];
        for &[from, until] in &self.later_held {
            told.push((Issue::Sends, sent, from));
            told.push((Issue::IsFull, from, until));
            sent = until;
        }
        told.push((Issue::Sends, sent, self.issued));
        told.retain(|(_, from, until)| until > from);
        told
    }
}

impl CpuTimes {
    pub fn span(&self) -> Option<Span> {
        let wait = self.wait.flatten();
        wait.or(self.copy).or(self.work).or(self.dispatch)
    }

    fn moved(&self, shift: i64) -> Self {
        let on = |span: Option<Span>| span.map(|span| moved(span, shift));
        Self {
            wait: self.wait.map(on),
            copy: on(self.copy),
            work: on(self.work),
            dispatch: on(self.dispatch),
            array: on(self.array),
            matrix_vector: on(self.matrix_vector),
            sparse: on(self.sparse),
            vector: on(self.vector),
            full: self.full.iter().map(|&span| moved(span, shift)).collect(),
        }
    }
}

impl MatrixOpTimes {
    fn moved(&self, shift: i64) -> Self {
        Self {
            ready: self.ready.map(|at| at + shift),
            taken: self.taken + shift,
            start: self.start + shift,
            end: self.end + shift,
            done: self.done.map(|at| at + shift),
            hold: self.hold.map(|hold| hold.map(|span| moved(span, shift))),
        }
    }
}

impl VectorTimes {
    fn moved(&self, shift: i64) -> Self {
        Self {
            ready: self.ready.map(|at| at + shift),
            taken: self.taken + shift,
            start: self.start + shift,
            first_row: self.first_row.map(|at| at + shift),
            runs: self.runs.iter().map(|at| at + shift).collect(),
            end: self.end.map(|at| at + shift),
            done: self.done + shift,
        }
    }
}
