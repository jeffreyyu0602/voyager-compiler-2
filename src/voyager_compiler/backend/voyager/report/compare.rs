//! A walk on recorded times beside the estimator's own.
use super::*;
use crate::backend::voyager::estimate::replay::{average, Check, Piece, Verdict, Work};
use crate::backend::voyager::estimate::resources::Reason;

/// What the workbook has of the recordings.
pub struct Recorded<'a> {
    replay: &'a Schedule<'a>,
    /// By kernel, its cycles on recorded times.
    kernels: HashMap<String, i64>,
    /// By event of the own walk, the one of the recorded steps.
    events: HashMap<usize, &'a Event>,
}

/// How far an estimate is from what was recorded, in percent.
pub fn error(estimated: f64, recorded: f64) -> Option<f64> {
    (recorded != 0.).then(|| 100. * (estimated - recorded) / recorded)
}

impl Event {
    /// While a unit is taken by a pass but cannot work on it.
    pub fn stall(&self) -> i64 {
        match self.kind {
            Kind::Riding => self.compute_start - self.start,
            _ => self.stalled.1 - self.stalled.0,
        }
    }

    /// The cycles without those.
    pub fn work(&self) -> i64 {
        self.end - self.start - self.stall()
    }
}

impl<'a> Recorded<'a> {
    pub fn new(own: &Schedule, replay: &'a Schedule<'a>) -> Self {
        let kernel_of = |node: i64| &replay.nodes[&(node as usize)].kernel;
        let checks = replay.checks().iter();
        let steps: HashSet<_> = checks.map(|check| (check.node, &check.path)).collect();
        let names: HashSet<_> = steps.iter().map(|&(node, _)| kernel_of(node)).collect();
        let rows = Table::build(replay).summary.rows.into_iter();
        let rows = rows.filter(|row| names.contains(&row.kernel));
        // The n-th of a kind on one step is the same in both walks.
        let place = |event: &Event| (event.node, event.path.clone(), event.kind as usize);
        let mut recorded: HashMap<_, Vec<_>> = HashMap::new();
        for event in &replay.state.events {
            if steps.contains(&(event.node, &event.path)) {
                recorded.entry(place(event)).or_default().push(event);
            }
        }
        let mut counts = HashMap::new();
        let mut events = HashMap::new();
        for (id, event) in own.state.events.iter().enumerate() {
            let place = place(event);
            let Some(same) = recorded.get(&place) else {
                continue;
            };
            let count = counts.entry(place).or_insert(0);
            if let Some(&event) = same.get(*count) {
                events.insert(id, event);
            }
            *count += 1;
        }
        Self {
            replay,
            kernels: rows.map(|row| (row.kernel, row.span)).collect(),
            events,
        }
    }

    pub fn latency(&self) -> i64 {
        self.replay.state.clock[CPU]
    }

    pub fn kernels(&self) -> &HashMap<String, i64> {
        &self.kernels
    }

    pub fn event(&self, id: usize) -> Option<&Event> {
        self.events.get(&id).copied()
    }

    /// The recorded work of a kind of an operation: the average, the least and the
    /// most.
    pub fn work(&self, node: usize, kind: Kind) -> Option<[f64; 3]> {
        let works = self.replay.state.replay.as_ref()?.works.iter();
        let is_work = |piece| match kind {
            Kind::Compute => matches!(piece, Piece::MatrixOp | Piece::Vector),
            Kind::Load => matches!(piece, Piece::Load(_)),
            Kind::Store => matches!(piece, Piece::Store(_)),
            Kind::Cpu => piece == Piece::Cpu,
            Kind::Configure => piece == Piece::CopyStart,
            Kind::Riding | Kind::Wait | Kind::ParamsWait => false,
        };
        let own = works.filter(|&(&(of, piece), _)| of == node as i64 && is_work(piece));
        let works: Vec<Work> = own.flat_map(|(_, works)| works).copied().collect();
        let cycles = || works.iter().map(|work| work.recorded);
        let (least, most) = (cycles().min()? as f64, cycles().max()? as f64);
        Some([average(&works), least, most])
    }

    pub fn checks(&self) -> &[Check] {
        self.replay.checks()
    }

    pub fn predictions(&self) -> &[(String, Prediction)] {
        &self.replay.predictions
    }

    /// The work that no recorded step tells, so that its estimate counts.
    fn unrecorded(&self) -> Vec<String> {
        let mut missing: IndexMap<&str, Vec<String>> = IndexMap::new();
        let replay = self.replay.state.replay.as_ref();
        for (node, piece) in replay.iter().flat_map(|replay| &replay.unknown) {
            let Entry { name, kernel, .. } = &self.replay.nodes[&(*node as usize)];
            let told = format!("{} of {name}", piece.name());
            missing.entry(kernel).or_default().push(told);
        }
        let told = |(kernel, pieces): (&str, Vec<String>)| {
            let pieces = pieces.join(", ");
            format!("{kernel}: no recorded step tells {pieces}; the estimate counts")
        };
        missing.into_iter().map(told).collect()
    }

    /// What is wrong with the recordings: the first event of each kernel that does not
    /// come when the rules let it, and what they do not tell.
    pub fn warnings(&self) -> Vec<String> {
        let mut wrong: IndexMap<&str, Vec<&Check>> = IndexMap::new();
        for check in self.checks().iter().filter(|check| check.is_wrong()) {
            let kernel = &self.replay.nodes[&(check.node as usize)].kernel;
            wrong.entry(kernel).or_default().push(check);
        }
        let told = |(kernel, checks): (&str, Vec<&Check>)| {
            let first = checks[0];
            let name = &self.replay.nodes[&(first.node as usize)].name;
            format!(
                "{kernel}: {} recorded events do not fit the rules; the first: {name} {:?}, {}, {} cycles {} than {} lets it",
                checks.len(),
                first.path,
                first.what,
                (first.time - first.release).abs(),
                if first.verdict == Verdict::Early { "sooner" } else { "later" },
                self.replay.name_of(first.reason),
            )
        };
        let wrong = wrong.into_iter().map(told);
        wrong.chain(self.unrecorded()).collect()
    }

    pub fn name_of(&self, reason: Reason) -> String {
        self.replay.name_of(reason)
    }
}

impl Check {
    fn is_wrong(&self) -> bool {
        matches!(self.verdict, Verdict::Early | Verdict::Late)
    }

    pub fn told(&self) -> &'static str {
        match self.verdict {
            Verdict::Right => "right",
            Verdict::Early => "too early",
            Verdict::Late => "too late",
            Verdict::Work => "right, its work is not as estimated",
            Verdict::Between => "known: the CPU's work between operations",
        }
    }
}

impl Schedule<'_> {
    fn checks(&self) -> &[Check] {
        self.state
            .replay
            .as_ref()
            .map_or(&[], |replay| &replay.checks)
    }

    pub fn name_of(&self, reason: Reason) -> String {
        let name = match reason {
            Reason::Cpu => "the CPU",
            Reason::Dma => "the DMA",
            Reason::Operation(node) => return self.nodes[&(node as usize)].name.clone(),
            Reason::PassBefore => "the pass before",
            Reason::Queue => "the queue",
            Reason::Fill => "its first operands",
            Reason::FirstRow => "the first row of results",
            Reason::Buffers => "full buffers",
            Reason::VectorUnit => "the vector unit",
            Reason::Work => "its own work",
        };
        name.into()
    }
}
