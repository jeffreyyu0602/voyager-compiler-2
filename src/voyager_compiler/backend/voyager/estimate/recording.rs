//! The critical times of kernels, all on one timeline: written from the estimator's
//! walk, or read from a waveform of the RTL. A list is in the order the CPU issues
//! its events. Nothing in it says what an event waits for: that is for the rules.
use crate::backend::voyager::clock::{Issue, Ran, Sends};
use crate::codegen::plan::{Engine, Price};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

const VERSION: i64 = 1;
/// The most steps of a kernel that are written.
const WRITTEN_STEPS: i64 = 8;

/// A start, and the cycle behind the end.
pub type Span = [i64; 2];

#[derive(Clone, Serialize, Deserialize)]
pub struct Recordings {
    version: i64,
    /// By name.
    pub kernels: BTreeMap<String, Recording>,
}

impl Default for Recordings {
    fn default() -> Self {
        Self {
            version: VERSION,
            kernels: BTreeMap::new(),
        }
    }
}

impl Recordings {
    pub fn read(text: &str) -> Result<Self, String> {
        let recordings: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        match recordings.version {
            VERSION => Ok(recordings),
            other => Err(format!("version {other} of a recording, not {VERSION}")),
        }
    }

    /// The recordings for the kernels of a program, whose own ones are given, and why
    /// one is not used. A kernel that has none takes that of an equal one.
    pub fn of_program(&self, own: &Self) -> (HashMap<String, Rc<Recording>>, Vec<String>) {
        let mut used = HashMap::new();
        let mut warnings = vec![];
        for (name, own) in &own.kernels {
            let named = self.kernels.get(name);
            let named = named.filter(|kernel| kernel.key.is_empty() || kernel.key == own.key);
            let mut others = self.kernels.values();
            let same = others.find(|kernel| !own.key.is_empty() && kernel.key == own.key);
            let Some(recording) = named.or(same) else {
                continue;
            };
            let is_same = |recorded: &str, own: &str| recorded.is_empty() || recorded == own;
            if is_same(&recording.shapes, &own.shapes)
                && is_same(&recording.tiling, &own.tiling)
                && recording.steps == own.steps
                && recording.iterations <= own.steps
            {
                used.insert(name.clone(), Rc::new(recording.clone()));
                continue;
            }
            let told = |kernel: &Recording| {
                format!(
                    "{} [{}] in {} steps",
                    kernel.shapes, kernel.tiling, kernel.steps
                )
            };
            warnings.push(format!(
                "{name}: its recording is of {}, the program has {}",
                told(recording),
                told(own)
            ));
        }
        if used.is_empty() && warnings.is_empty() {
            warnings.push("the recording has no kernel of this program".into());
        }
        (used, warnings)
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recording {
    /// The same for equal kernels. One without it is of the kernel of its name.
    #[serde(default)]
    pub key: String,
    #[serde(default)]
    pub shapes: String,
    #[serde(default)]
    pub tiling: String,
    /// How often the body of the innermost loop runs, and how many of these runs are
    /// recorded.
    pub steps: i64,
    pub iterations: i64,
    /// How many of these the walk is on. The others it predicts, to be compared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub given: Option<i64>,
    pub cpu: Vec<CpuTimes>,
    pub dma: Vec<Span>,
    pub array: Vec<MatrixOpTimes>,
    pub matrix_vector: Vec<MatrixOpTimes>,
    pub vector: Vec<VectorTimes>,
}

/// One thing the CPU does. A dispatch has the times of the parameters of each unit,
/// and of the waits for room in a queue.
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CpuTimes {
    /// Null when the count was already reached at the start, so that nobody looks.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "with_null"
    )]
    pub wait: Option<Option<Span>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub copy: Option<Span>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work: Option<Span>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dispatch: Option<Span>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub array: Option<Span>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matrix_vector: Option<Span>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sparse: Option<Span>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector: Option<Span>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub full: Vec<Span>,
}

/// Tells a field that is null from one that is missing.
fn with_null<'a, D: Deserializer<'a>>(value: D) -> Result<Option<Option<Span>>, D::Error> {
    Option::deserialize(value).map(Some)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixOpTimes {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready: Option<i64>,
    pub taken: i64,
    pub start: i64,
    pub end: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done: Option<i64>,
    /// Null when it is not known. Without the field the unit did not stand still.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "with_null"
    )]
    pub hold: Option<Option<Span>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VectorTimes {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready: Option<i64>,
    pub taken: i64,
    pub start: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_row: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<i64>,
    /// When the unit turns to the next pass, ahead of the counter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<i64>,
    pub done: i64,
}

/// Writes the first steps of each kernel down as they are walked.
#[derive(Clone, Default)]
pub struct Recorder {
    pub recordings: Recordings,
    kernel: Recording,
    /// Behind the last step that is written.
    is_over: bool,
    /// The lengths of the lists when it ended.
    lengths: [usize; 5],
}

impl Recorder {
    pub fn step_begins(&mut self) {
        self.is_over |= self.kernel.iterations == WRITTEN_STEPS;
    }

    pub fn step_ends(&mut self) {
        if self.is_over {
            return;
        }
        let kernel = &mut self.kernel;
        kernel.iterations += 1;
        self.lengths = [
            kernel.cpu.len(),
            kernel.dma.len(),
            kernel.array.len(),
            kernel.matrix_vector.len(),
            kernel.vector.len(),
        ];
    }

    /// The steps from here on are not walked one by one.
    pub fn stop(&mut self) {
        self.is_over = true;
    }

    /// The kernel is walked. `steps` tells how often its innermost loop ran.
    pub fn kernel_ends(&mut self, name: &str, about: Recording) {
        let mut written = std::mem::take(self);
        self.recordings = written.recordings;
        let recorded = &mut written.kernel;
        if recorded.iterations < about.steps {
            // What lies behind the last step belongs to the next one.
            let [cpu, dma, array, matrix_vector, vector] = written.lengths;
            recorded.cpu.truncate(cpu);
            recorded.dma.truncate(dma);
            recorded.array.truncate(array);
            recorded.matrix_vector.truncate(matrix_vector);
            recorded.vector.truncate(vector);
        }
        let kernel = Recording {
            steps: about.steps.max(1),
            iterations: written.kernel.iterations.max(1),
            key: about.key,
            shapes: about.shapes,
            tiling: about.tiling,
            ..written.kernel
        };
        if !kernel.cpu.is_empty() {
            self.recordings.kernels.insert(name.into(), kernel);
        }
    }

    pub fn cpu(&mut self, times: CpuTimes) {
        if !self.is_over {
            self.kernel.cpu.push(times);
        }
    }

    /// Returns its place.
    pub fn copy(&mut self, times: Span) -> Option<usize> {
        if self.is_over {
            return None;
        }
        self.kernel.dma.push(times);
        Some(self.kernel.dma.len() - 1)
    }

    /// A copy ran later than was known when it was handed over.
    pub fn copy_ran(&mut self, place: usize, times: Span) {
        if let Some(copy) = self.kernel.dma.get_mut(place) {
            *copy = times;
        }
    }

    /// A dispatch issued from `start` on. `told` is what the CPU did meanwhile.
    pub fn dispatch(
        &mut self,
        start: i64,
        price: &Price,
        sends: &Sends,
        ran: &Ran,
        told: &[(Issue, i64, i64)],
    ) -> Option<[usize; 2]> {
        if self.is_over {
            return None;
        }
        let [matrix_op, vector] = ran.sent;
        let first = start + sends.commands;
        let mut times = CpuTimes {
            dispatch: Some([start, ran.issued]),
            ..CpuTimes::default()
        };
        let sparse = if price.spmm {
            sends.sparse.iter().sum()
        } else {
            0
        };
        times.sparse = price.spmm.then_some([matrix_op - sparse, matrix_op]);
        let sent = Some([first, matrix_op - sparse]);
        match price.engine {
            Engine::Array => times.array = sent,
            Engine::MatrixVector => times.matrix_vector = sent,
            Engine::None => {}
        }
        let multiplies = price.engine != Engine::None;
        times.vector = price
            .vector
            .then_some([if multiplies { matrix_op } else { first }, vector]);
        for &(issue, from, until) in told {
            if issue == Issue::IsFull {
                times.full.push([from, until]);
            }
        }
        self.kernel.cpu.push(times);
        let matrix_ops = self.matrix_ops(price.engine).len();
        let places = [matrix_ops, self.kernel.vector.len()];
        self.units_ran(places, price, ran, told);
        Some(places)
    }

    fn matrix_ops(&mut self, engine: Engine) -> &mut Vec<MatrixOpTimes> {
        match engine {
            Engine::MatrixVector => &mut self.kernel.matrix_vector,
            _ => &mut self.kernel.array,
        }
    }

    /// When the units ran a dispatch that has these places, also once it is known better.
    pub fn units_ran(
        &mut self,
        places: [usize; 2],
        price: &Price,
        ran: &Ran,
        told: &[(Issue, i64, i64)],
    ) {
        let [matrix_op, vector] = places;
        let multiplies = price.engine != Engine::None;
        if multiplies {
            let [start, end] = ran.matrix_op;
            let times = MatrixOpTimes {
                ready: None,
                taken: ran.taken,
                start,
                end,
                done: Some(end + price.tail),
                hold: ran.stalled.map(Some),
            };
            put(self.matrix_ops(price.engine), matrix_op, times);
        }
        if price.vector {
            let [start, computes, _] = ran.vector;
            let runs = told.iter().filter(|(issue, ..)| *issue == Issue::Runs);
            let times = VectorTimes {
                ready: None,
                taken: ran.vector_taken,
                start,
                first_row: multiplies.then_some(computes),
                runs: runs.map(|&(_, start, _)| start).collect(),
                end: None,
                done: ran.done,
            };
            put(&mut self.kernel.vector, vector, times);
        }
    }
}

/// Puts an item at its place, which is no further than behind the last one.
fn put<T>(list: &mut Vec<T>, place: usize, item: T) {
    match list.get_mut(place) {
        Some(known) => *known = item,
        None => list.push(item),
    }
}
