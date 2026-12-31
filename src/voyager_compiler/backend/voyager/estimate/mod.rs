//! Predicts how long a module runs, by following it step by step. The CPU
//! issues copies and dispatches, which `clock` runs on the DMA and the units, whose
//! times are the prices of the plan.
//!
//! * `resources`: the clock, the counters and the events.
//! * `folding`: steps of a loop that repeat are walked once.
//! * `dispatch`: what the report says of a dispatch.
//! * `dram`: the time of a copy, by DRAMSim3.
//! * `recording`: the times of a kernel, for the RTL to compare with or from it.
//! * `replay`: a kernel on recorded times, each checked against the rules.
mod dispatch;
pub mod dram;
mod folding;
pub mod recording;
pub mod replay;
pub mod resources;

use super::accesses::{units_of, VECTOR};
use super::addresses::plan_memory;
use super::buffers;
use super::clock::CPU;
use super::commands;
use super::copies::{block, copied, moved, sides, Runs};
use super::hardware::{ceil, Hardware};
use super::host::{self, symbol};
use super::planner::matrix::is_float;
use super::report::{self, measurements, Entry, Schedule};
use super::synchronize::order;
use crate::codegen::bufferize::Metadata;
use crate::codegen::ir::module::{fail, Arg, Error, Module, OpId, Operation, RegionId, Result};
use crate::codegen::ir::module::{Source, Space, ValueId};
use crate::codegen::ir::numbers::{given_at_end, split, steps, Number, Numbers};
use crate::codegen::ir::ops::{self, is_written};
use crate::codegen::ir::views::{is_view, layout_of};
use crate::codegen::memory::{is_left_out, Addresses, Shared, Widths};
use crate::codegen::plan::{Price, Stretch};
use indexmap::IndexMap;
use pyo3::prelude::*;
use recording::Recording;
use replay::Replay;
use resources::{Copy, LoopStats, Resources};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// What reports say of a kernel, or of an op of the model that the CPU runs, by
/// its name in the module.
#[derive(Clone, Default, FromPyObject)]
pub struct Label {
    /// Its name in the reports.
    pub name: String,
    /// The PyTorch op it is built around.
    pub anchor: Option<String>,
    /// Kernels with one nest have the same number.
    pub group: Option<usize>,
    /// Tells equal kernels of all programs, as twelve digits; empty for one that a
    /// pass made. None for an op that is like no other.
    pub key: Option<String>,
    /// Whether an op does arithmetic, and not only moves elements.
    pub computes: bool,
    /// Whether it casts one float to another.
    pub casts: bool,
    /// The names of the ops of the model in it.
    pub ops: Vec<String>,
}

impl Label {
    /// That of an op of the model that the CPU runs.
    pub fn of_cpu(module: &Module, op: OpId) -> Self {
        let operation = &module[op];
        let is_float = |value: &ValueId| is_float(module, *value);
        let read = operation.all_input_values();
        Self {
            name: operation.name.clone(),
            anchor: Some(operation.target.to_string()),
            key: Some(String::new()),
            computes: operation.target.schema().computes,
            casts: operation.target == ops::CAST
                && read.iter().chain(&operation.results).all(is_float),
            ..Self::default()
        }
    }
}

/// What the estimator is given of a module besides its operations.
pub struct EstimateInputs<'a> {
    pub labels: HashMap<String, Label>,
    /// The parameters that are buffers of a KV cache.
    pub caches: HashSet<String>,
    pub metadata: &'a Metadata,
}

/// What a tensor in DRAM counts as in the report.
const WEIGHT: i64 = 1;
const ACTIVATION: i64 = 2;
const CACHE: i64 = 3;

/// The ops that change a tensor's encoding and not what it stands for.
const QUANTIZES: [&str; 5] = [
    "quantize",
    "dequantize",
    "quantize_mx",
    "quantize_mx_outlier",
    "quantize_affine",
];

/// Recordings, by the kernel they are for.
pub type Recorded = HashMap<String, Rc<Recording>>;

/// Schedules a module with counters. With recordings their kernels run on the
/// recorded times.
pub fn estimate<'a>(
    module: &'a Module,
    addresses: &'a Addresses,
    widths: &'a Widths,
    inputs: &'a EstimateInputs,
    hw: &'a Hardware,
    settings: &report::Options,
    recorded: Option<&Recorded>,
) -> Result<Schedule<'a>> {
    let mut walk = Walk::new(module, addresses, widths, inputs, hw, settings, recorded)?;
    walk.region(module.body)?;
    Ok(walk.schedule)
}

/// The cycles that a module of buffers with one kernel takes, and the bytes it moves from
/// and to DRAM, as `estimate` counts them once its units wait for each other.
///
/// * `copies_are_free`: whether to count the units and what the CPU sends them alone.
pub fn count(
    module: Module,
    metadata: &Metadata,
    widths: &Widths,
    hw: &Hardware,
    [read, given]: [&[Option<Stretch>]; 2],
    copies_are_free: bool,
) -> Result<(i64, i64)> {
    // The numbers of the program are simplified later, which costs it nothing.
    let (module, _) = commands::split(module, widths, hw)?;
    let module = order(module)?;
    let memory = plan_memory(&module, &metadata.banks, widths, &Shared::default(), hw)?;
    let inputs = EstimateInputs {
        labels: HashMap::new(),
        caches: HashSet::new(),
        metadata,
    };
    let options = report::Options::default();
    let addresses = &memory.addresses;
    let mut walk = Walk::new(&module, addresses, widths, &inputs, hw, &options, None)?;
    walk.folds_all = true;
    walk.schedule.state.copies_are_free = copies_are_free;
    for &function in &module[module.body].operations {
        let region = &module[module[function].regions[0]];
        let returned = region.operations.last();
        let returned = returned.map_or(vec![], |&op| module[op].all_input_values());
        let arguments = region.arguments.iter().zip(read);
        let known = arguments.chain(returned.iter().zip(given));
        let known = known.filter_map(|(&value, run)| Some((module.buffer(value), (*run)?)));
        walk.runs.extend(known);
    }
    walk.region(module.body)?;
    let state = walk.schedule.state;
    let [read, written, ..] = state.totals.bytes;
    Ok((state.clock[CPU], read + written))
}

struct Walk<'a> {
    module: &'a Module,
    addresses: &'a Addresses,
    widths: &'a Widths,
    inputs: &'a EstimateInputs<'a>,
    numbers: Numbers,
    /// The steps of the loops around this place.
    path: Vec<i64>,
    /// Whether every step of a loop is walked.
    full: bool,
    /// Whether also the steps of a loop with others in it are walked only once if they
    /// repeat. The reports cannot show that.
    folds_all: bool,
    /// How many elements lie together of a buffer that is a part of a tensor.
    runs: HashMap<ValueId, Stretch>,
    /// Those the reports have for a dispatch so far.
    names: HashSet<String>,
    prices: HashMap<OpId, Price>,
    /// The kernel this place is in, and whether it runs at each of its steps.
    kernel: String,
    in_loop: bool,
    /// Whether the loop around this place has no other in it.
    is_innermost: bool,
    /// How many steps such loops of the kernel have.
    steps: i64,
    recorded: Recorded,
    schedule: Schedule<'a>,
}

impl<'a> Walk<'a> {
    fn new(
        module: &'a Module,
        addresses: &'a Addresses,
        widths: &'a Widths,
        inputs: &'a EstimateInputs,
        hw: &'a Hardware,
        settings: &report::Options,
        recorded: Option<&Recorded>,
    ) -> Result<Self> {
        let dram = match (&settings.dram_library, &hw.dram_sim) {
            (Some(library), Some(config)) => {
                Some(dram::Dram::new(config, library).map_err(Error::new)?)
            }
            (Some(_), None) => return fail("missing DRAMSim3 configuration"),
            (None, _) => None,
        };
        let measurements = settings.measurements.as_deref().map(measurements::read);
        let mut state = Resources::new();
        state.replay = recorded.map(|_| Replay::default());
        Ok(Self {
            module,
            addresses,
            widths,
            inputs,
            numbers: Numbers::default(),
            path: vec![],
            full: settings.full_walk,
            folds_all: false,
            runs: HashMap::new(),
            names: HashSet::new(),
            prices: HashMap::new(),
            kernel: String::new(),
            in_loop: false,
            is_innermost: false,
            steps: 0,
            recorded: recorded.cloned().unwrap_or_default(),
            schedule: Schedule {
                state,
                dram,
                hw,
                nodes: HashMap::new(),
                details: IndexMap::new(),
                predictions: vec![],
                groups: report::groups(module, &inputs.labels),
                measurements: measurements
                    .transpose()
                    .map_err(Error::new)?
                    .unwrap_or_default(),
                warnings: vec![],
            },
        })
    }

    fn region(&mut self, region: RegionId) -> Result<()> {
        let module = self.module;
        for &op in &module[region].operations {
            let operation = &module[op];
            match operation.target {
                ops::FUNC => self.function(operation.regions[0])?,
                ops::KERNEL => self.nest(op)?,
                ops::FOR => self.counted(op)?,
                ops::IF => self.condition(operation)?,
                ops::DISPATCH => self.dispatch(op)?,
                ops::ASYNC_LOAD | ops::ASYNC_STORE => self.copy(op)?,
                ops::ASYNC_WAIT => self.wait(op)?,
                ops::ALLOC | ops::FILL | ops::GET_ATTR | ops::SUBVIEW => {}
                ops::RETURN | ops::YIELD | ops::SCF_YIELD => {}
                target if is_view(target) => {}
                _ if self.gives_numbers(operation) => self.numbers.compute(module, op)?,
                _ => self.on_cpu(op)?,
            }
        }
        Ok(())
    }

    /// The operations of the function, each a kernel of its own in the reports.
    fn function(&mut self, region: RegionId) -> Result<()> {
        for &op in &self.module[region].operations {
            let operation = &self.module[op];
            if !does_work(operation) {
                continue;
            }
            let label = self.inputs.labels.get(&operation.name);
            self.kernel = label.map_or(&operation.name, |label| &label.name).clone();
            self.steps = 0;
            if let Some(recording) = self.recorded.get(&self.kernel) {
                self.schedule.state.replay_begins(recording.clone());
            }
            match operation.target {
                ops::KERNEL => self.nest(op)?,
                ops::IF => self.condition(operation)?,
                _ if self.gives_numbers(operation) => self.numbers.compute(self.module, op)?,
                _ => self.on_cpu(op)?,
            }
            self.kernel_ends()?;
        }
        Ok(())
    }

    fn kernel_ends(&mut self) -> Result<()> {
        let kernel = &self.kernel;
        let Schedule {
            state,
            nodes,
            details,
            groups,
            predictions,
            ..
        } = &mut self.schedule;
        state.kernel_ends();
        state.replay_ends();
        if let Some(replay) = &mut state.replay {
            if let Some(why) = replay.refused.take() {
                return fail(format!(
                    "{kernel}: its recording is of another program: {why}"
                ));
            }
            let ends = std::mem::take(&mut replay.predictions);
            predictions.extend(ends.into_iter().map(|end| (kernel.clone(), end)));
        }
        let passes = details
            .iter()
            .filter(|(op, _)| nodes[*op].kernel == *kernel);
        let (shapes, tilings): (Vec<_>, Vec<_>) = passes
            .map(|(_, detail)| {
                let operands = [&detail.input, &detail.weight].map(String::as_str);
                let operands = operands.into_iter().filter(|shape| !shape.is_empty());
                let operands = operands.collect::<Vec<_>>().join(", ");
                (
                    format!("{operands} -> {}", detail.output),
                    detail.tiling.as_str(),
                )
            })
            .unzip();
        let tilings: Vec<_> = tilings
            .into_iter()
            .filter(|tiling| !tiling.is_empty())
            .collect();
        let about = Recording {
            key: groups
                .get(kernel)
                .map_or_else(String::new, |group| group.key.clone()),
            shapes: shapes.join("; "),
            tiling: tilings.join("; "),
            steps: self.steps,
            ..Recording::default()
        };
        state.recorder.kernel_ends(kernel, about);
        Ok(())
    }

    /// Runs a kernel. One of a single step has no loop.
    fn nest(&mut self, op: OpId) -> Result<()> {
        let region = self.module[op].regions[0];
        let inside = self.module.walk(region);
        if inside.iter().any(|&op| self.module[op].target == ops::FOR) {
            return self.region(region);
        }
        let name = self.module[op].name.clone();
        let node = self.node(op, &name) as usize;
        let stats = LoopStats {
            trips: 1,
            entries: 1,
            walked: 1,
            ..LoopStats::default()
        };
        self.schedule.state.loops.insert(node, stats);
        self.in_loop = true;
        self.region(region)?;
        self.in_loop = false;
        Ok(())
    }

    fn gives_numbers(&self, op: &Operation) -> bool {
        let is_number = |v: &ValueId| self.module[*v].typ.space().is_none();
        !op.results.is_empty() && op.results.iter().all(is_number)
    }

    /// The number an event has for an operation, which the reports call `name`.
    fn node(&mut self, op: OpId, name: &str) -> i64 {
        let entry = || Entry {
            name: name.replace('#', "_"),
            kernel: self.kernel.clone(),
            in_loop: self.in_loop,
        };
        let nodes = &mut self.schedule.nodes;
        nodes.entry(op.index()).or_insert_with(entry);
        op.index() as i64
    }

    fn condition(&mut self, op: &Operation) -> Result<()> {
        let condition = op.arg("condition")?;
        if let Some(holds) = self.numbers.get(condition)? {
            return self.branch(op, usize::from(!holds.holds()?));
        }
        if self.follows_from_position(condition)? {
            // The fold of a cache, which one step of many does.
            return self.branch(op, 1);
        }
        // Only the tensors tell. Charge the longer branch, on ties the second.
        let state = self.schedule.state.clone();
        let numbers = self.numbers.clone();
        self.branch(op, 0)?;
        let first = std::mem::replace(&mut self.schedule.state, state);
        let first_numbers = std::mem::replace(&mut self.numbers, numbers);
        self.branch(op, 1)?;
        if first.clock[CPU] > self.schedule.state.clock[CPU] {
            self.schedule.state = first;
            self.numbers = first_numbers;
        }
        Ok(())
    }

    /// Whether a number that is not known follows from nothing but numbers that the
    /// program is given, as the position in a sequence.
    fn follows_from_position(&self, number: &Arg) -> Result<bool> {
        let module = self.module;
        let mut from = number.values();
        let mut seen = HashSet::new();
        while let Some(value) = from.pop() {
            let value = module.buffer(value);
            if !seen.insert(value) {
                continue;
            }
            if module[value].typ.shape().iter().any(|&n| n != 1) {
                return Ok(false);
            }
            let maker = match module[value].source {
                Source::Argument(_) => continue,
                Source::Result(op) => op,
            };
            match module[maker].target {
                ops::GET_ATTR => {}
                ops::ALLOC => {
                    // The op of the CPU that computes it; a kernel stores its own.
                    let out = Arg::Value(value);
                    let computes = |op: &&OpId| module[**op].kwargs.get("out") == Some(&out);
                    // One that it reads comes through the scratchpad.
                    let loads = |op: &&OpId| {
                        let user = &module[**op];
                        user.target == ops::ASYNC_LOAD && user.args[1] == out
                    };
                    let mut users = module[value].users.iter();
                    match users.find(|op| computes(op) || loads(op)) {
                        Some(&op) => {
                            let read = module[op].args.iter();
                            from.extend(read.flat_map(|arg| arg.values()));
                        }
                        None => return Ok(false),
                    }
                }
                _ => from.extend(module[maker].all_input_values()),
            }
        }
        Ok(true)
    }

    fn branch(&mut self, op: &Operation, branch: usize) -> Result<()> {
        if let Some(&region) = op.regions.get(branch) {
            self.region(region)?;
            let given = given_at_end(self.module, region)?;
            self.numbers.bind(&op.results, &given)?;
        }
        Ok(())
    }

    fn counted(&mut self, op: OpId) -> Result<()> {
        let module = self.module;
        let operation = &module[op];
        let trips = steps(operation)?.count();
        let inside = module.walk(operation.regions[0]);
        let is_innermost = !inside.iter().any(|&op| module[op].target == ops::FOR);
        let outer_is_innermost = std::mem::replace(&mut self.is_innermost, is_innermost);
        self.steps += if is_innermost { trips as i64 } else { 0 };
        let outer = std::mem::replace(&mut self.in_loop, true);
        let node = self.node(op, &operation.name) as usize;
        let stats = self.schedule.state.loops.entry(node);
        let stats = stats.or_insert_with(|| LoopStats {
            trips,
            ..LoopStats::default()
        });
        stats.entries += 1;
        stats.walked += trips;
        let (_, carried) = split(&module[operation.regions[0]].arguments)?;
        let begins: Vec<&Arg> = operation.arg("init_args")?;
        self.numbers.end_last(operation)?;
        self.numbers.bind(carried, &begins)?;
        let classes = match self.full {
            true => None,
            false => {
                let posts = &self.schedule.state.posts;
                folding::Classes::of(module, operation, &self.numbers, posts, self.folds_all)?
            }
        };
        match classes {
            Some(classes) => self.folded(op, classes)?,
            None => {
                for step in 0..trips {
                    self.step(operation, step)?;
                }
            }
        }
        for (&result, &last) in operation.results.iter().zip(carried) {
            let last = self.numbers.get(&Arg::Value(last))?;
            self.numbers.set(result, last);
        }
        self.in_loop = outer;
        self.is_innermost = outer_is_innermost;
        let end = self.schedule.state.clock[CPU];
        if let Some(stats) = self.schedule.state.loops.get_mut(&node) {
            stats.end = end;
        }
        Ok(())
    }

    /// Runs the step `nth` of a loop, from the numbers it carries there.
    fn step(&mut self, op: &Operation, nth: usize) -> Result<()> {
        let body = op.regions[0];
        let (step, carried) = split(&self.module[body].arguments)?;
        let index = steps(op)?.nth(nth);
        self.numbers.set(step, index.map(Number::Index));
        if self.is_innermost {
            self.schedule.state.recorder.step_begins();
        }
        self.path.push(nth as i64);
        self.region(body)?;
        self.path.pop();
        if self.is_innermost {
            self.schedule.state.recorder.step_ends();
            self.schedule.state.replay_step_ends();
        }
        let next = given_at_end(self.module, body)?;
        self.numbers.bind(carried, &next)
    }

    fn copy(&mut self, op: OpId) -> Result<()> {
        let operation = &self.module[op];
        let (outside, _) = sides(self.module, op)?;
        let buffer = self.module.buffer(outside);
        let sizes = moved(self.module, op, &self.numbers)?;
        let bits = self.widths.of(&self.module[buffer].typ);
        let filled = self.inputs.metadata.filled.get(&operation.name).copied();
        let elements: i64 = sizes.iter().product();
        let bytes = ceil(elements * bits, 8);
        let bytes = filled.map_or(bytes, |filled| (filled * bytes as f64).ceil() as i64);
        let counter: ValueId = match operation.arg("counter")? {
            Some(counter) => counter,
            None => return fail(format!("{}: it raises no counter", operation.name)),
        };
        let copy = Copy {
            node: self.node(op, &operation.name),
            read: operation.target == ops::ASYNC_LOAD,
            category: self.category(buffer)?,
            post: Some(counter.index() as i64),
        };
        let piece = self.runs.get(&buffer).copied();
        let block = block(self.module, op, &sizes, piece)?;
        let cycles = self.schedule.hw.block_cycles(bytes, bits, &block);
        let runs = Runs::of_copy(self.module, op, &self.numbers, &sizes)?;
        // Where only a tensor tells the place, it starts the buffer.
        let runs = runs.unwrap_or(Runs {
            first: 0,
            length: elements,
            outer: vec![],
        });
        self.transfer(copy, buffer, runs, cycles, bytes, filled)
    }

    /// `cycles`: those in which all bytes come, without the latency and a simulated DRAM.
    fn transfer(
        &mut self,
        copy: Copy,
        buffer: ValueId,
        runs: Runs,
        cycles: i64,
        bytes: i64,
        filled: Option<f64>,
    ) -> Result<()> {
        let hw = self.schedule.hw;
        let bits = self.widths.of(&self.module[buffer].typ);
        let mut price = None;
        if let Some(dram) = &mut self.schedule.dram {
            let at = self.addresses.get(&buffer).map_or(0, |at| at.start);
            let charged = dram.price(at, runs, bits, copy.read, filled, hw.frequency);
            price = Some(charged.map_err(Error::new)?);
        }
        // A simulated DRAM has its own latency in the cycles.
        let cycles = match &price {
            Some(price) => [0, price.cycles],
            None => [hw.latency_cycles(), cycles],
        };
        self.schedule
            .state
            .dma(&copy, cycles, bytes, &self.path, price);
        Ok(())
    }

    fn wait(&mut self, op: OpId) -> Result<()> {
        let operation = &self.module[op];
        let counter: ValueId = operation.arg("counter")?;
        let count = self.numbers.index(operation.arg("threshold")?)?;
        let node = self.node(op, &operation.name);
        let state = &mut self.schedule.state;
        let waited = state.wait(node, counter.index() as i64, count, &self.path);
        waited.or_else(|()| {
            let (name, counter) = (&operation.name, &self.module[counter].name);
            fail(format!("{name}: %{counter} cannot reach {count}"))
        })
    }

    fn dispatch(&mut self, op: OpId) -> Result<()> {
        let module = self.module;
        let operation = &module[op];
        let mut waits = vec![];
        for (unit, counter, count) in operation.arg::<Vec<(&str, ValueId, &Arg)>>("waits")? {
            let count = self.numbers.index(count)?;
            waits.push((usize::from(unit == VECTOR), counter.index() as i64, count));
        }
        if !self.prices.contains_key(&op) {
            let name = dispatch::report_name(module, op, &self.inputs.labels)?;
            // One that a kernel has several of is numbered.
            let numbered = (1..).map(|n| format!("{name}_{n}"));
            let mut names = std::iter::once(name.clone()).chain(numbered);
            let name = names.find(|name| self.names.insert(name.clone()));
            let name = name.unwrap_or_default();
            self.node(op, &name);
            let Some(run) = self.inputs.metadata.runs.get(&operation.name) else {
                return fail(format!("{}: it has no price", operation.name));
            };
            let detail = dispatch::detail(module, op, run, self.inputs, self.schedule.hw)?;
            let own = units_of(module, op)?;
            let priced = run.price.units();
            if own != priced {
                let [own, priced] = [own, priced].map(|units| buffers::units(&units).join(" and "));
                let warning = format!("{name}: it runs on {own}, its price is for {priced}");
                self.schedule.warnings.push(warning);
            }
            self.prices.insert(op, run.price);
            self.schedule.details.insert(op.index(), detail);
        }
        let post = match operation.arg::<Option<ValueId>>("post")? {
            Some(counter) => counter.index() as i64,
            None => return fail(format!("{}: it raises no counter", operation.name)),
        };
        let nodes = [op.index() as i64; 2];
        let state = &mut self.schedule.state;
        let issued = state.dispatch(nodes, &waits, post, &self.prices[&op], &self.path);
        issued.or_else(|error| fail(format!("{}: {error}", operation.name)))
    }

    /// An op that the CPU runs on whole buffers: it reads and writes DRAM, and
    /// computes.
    fn on_cpu(&mut self, op: OpId) -> Result<()> {
        let operation = &self.module[op];
        let node = self.node(op, &operation.name);
        let (mut reads, mut written) = (vec![], vec![]);
        for (i, argument) in operation.target.schema().arguments.iter().enumerate() {
            let given = operation.args.get(i);
            let given = given.or_else(|| operation.kwargs.get(&argument.name));
            let into = match is_written(&argument.alias) {
                true => &mut written,
                false => &mut reads,
            };
            for value in given.iter().flat_map(|arg| arg.values()) {
                if !into.contains(&value) {
                    into.push(value);
                }
            }
        }
        let bytes = |value: ValueId| {
            let typ = &self.module[value].typ;
            ceil(typ.shape().iter().product::<i64>() * self.widths.of(typ), 8)
        };
        let dtype = |value: ValueId| self.module[value].typ.dtype();
        let elements = |v: &ValueId| self.module[*v].typ.shape().iter().product::<i64>();
        // A number that the CPU keeps, or puts into a part of a buffer.
        let is_whole = |v: &ValueId| self.addresses.contains_key(v);
        let is_number = reads.iter().chain(&written).all(|v| elements(v) == 1)
            && !written
                .iter()
                .any(|v| is_whole(v) && self.module[*v].typ.space() == Some(Space::Dram));
        let in_dram =
            |value: &ValueId| !is_number && self.module[*value].typ.space() == Some(Space::Dram);
        let is_update = written.iter().any(|&v| self.is_updated(operation, v));
        // One in place writes what it is given, not all that it writes into.
        let part = match operation.target.schema().position("values") {
            Some(_) if is_update => operation.arg("values")?,
            _ => written[0],
        };
        let mut writes = vec![];
        let is_stored = |v: &&ValueId| in_dram(v) && !is_left_out(self.module, **v);
        for &into in written.iter().filter(is_stored) {
            let size = if written.len() == 1 { part } else { into };
            let runs = self.runs_written(operation, into, size)?;
            writes.push((into, runs, bytes(size)));
        }
        let total: i64 = writes.iter().map(|write| write.2).sum();
        let mut sent = 0;
        if !writes.is_empty() {
            for read in reads
                .into_iter()
                .filter(|v| in_dram(v) && !written.contains(v))
            {
                let size = match host::picks(operation) || operation.is_table(read) {
                    true => bytes(read).min(total),
                    false => bytes(read),
                };
                let runs = self.runs_read(operation, read, written[0])?;
                let mut requests = runs.count();
                // A cast is no copy of the DMA.
                if host::moves(operation) && dtype(read) == dtype(written[0]) {
                    let block = copied(self.module, operation, read, written[0]);
                    let bits = self.widths.of(&self.module[read].typ);
                    let [reads, writes] = self.schedule.hw.copy_requests(bits, &block);
                    requests = reads;
                    sent += writes;
                }
                self.move_whole(node, read, runs, size, requests, true)?;
            }
        }
        for (into, runs, size) in writes {
            let requests = runs.count().max(sent);
            self.move_whole(node, into, runs, size, requests, false)?;
        }
        if is_number || self.computes(operation) && !is_update {
            let given = written.iter().map(elements).max().unwrap_or(1);
            let cycles = host::cycles(self.module, operation, given);
            self.schedule.state.cpu(node, cycles, &self.path);
        }
        Ok(())
    }

    /// How the elements lie that an op of the CPU reads of a value: a slice only those that
    /// it gives.
    fn runs_read(&self, op: &Operation, value: ValueId, given: ValueId) -> Result<Runs> {
        let typ = &self.module[value].typ;
        let mut first = self.numbers.offset(self.module, value).unwrap_or(0);
        let mut sizes = typ.shape().to_vec();
        let strides = layout_of(typ).strides;
        if symbol(op) == "slice" {
            let dim: i64 = op.arg("dim")?;
            let dim = dim.rem_euclid(sizes.len() as i64) as usize;
            let start: Option<i64> = op.arg("start")?;
            first += start.unwrap_or(0).rem_euclid(sizes[dim].max(1)) * strides[dim];
            let given = self.module[given].typ.shape();
            return Ok(Runs::of_slice(first, given, strides, dim, op.arg("step")?));
        }
        // One that is repeated lies there once.
        for (size, _) in sizes.iter_mut().zip(&strides).filter(|(_, &by)| by == 0) {
            *size = 1;
        }
        Ok(Runs::new(first, &sizes, strides))
    }

    /// How the elements lie that an op of the CPU writes, as many as `part` has. The pieces of
    /// a cat are written one after the other.
    fn runs_written(&self, op: &Operation, into: ValueId, part: ValueId) -> Result<Runs> {
        let typ = &self.module[into].typ;
        let first = self.numbers.offset(self.module, into).unwrap_or(0);
        let shape = typ.shape();
        let mut sizes = shape.to_vec();
        let mut strides = layout_of(typ).strides;
        if part != into {
            let elements = self.module[part].typ.shape().iter().product();
            (sizes, strides) = (vec![elements], vec![1]);
        } else if symbol(op) == "cat" {
            let pieces = op.arg::<Vec<ValueId>>("tensors")?.len();
            let dim = op.arg::<i64>("dim")?.rem_euclid(shape.len() as i64) as usize;
            return Ok(Runs::of_cat(first, shape, dim, pieces, pieces));
        }
        Ok(Runs::new(first, &sizes, strides))
    }

    /// Moves a whole tensor, for which the CPU waits.
    fn move_whole(
        &mut self,
        node: i64,
        value: ValueId,
        runs: Runs,
        bytes: i64,
        requests: i64,
        read: bool,
    ) -> Result<()> {
        let copy = Copy {
            node,
            read,
            category: self.category(value)?,
            post: None,
        };
        let cycles = self.schedule.hw.copy_cycles(bytes, requests);
        self.transfer(copy, self.module.buffer(value), runs, cycles, bytes, None)
    }

    /// Whether an op reads what it writes into: it changes a part of it.
    fn is_updated(&self, op: &Operation, written: ValueId) -> bool {
        let first = op
            .args
            .first()
            .and_then(|arg| arg.values().first().copied());
        first == Some(written)
    }

    fn computes(&self, op: &Operation) -> bool {
        match self.inputs.labels.get(&op.name) {
            Some(label) => label.computes || label.casts,
            None => !host::moves(op),
        }
    }

    /// What a tensor holds, told by where its elements come from: ops that only
    /// move or quantize them are looked through.
    fn category(&self, value: ValueId) -> Result<i64> {
        let module = self.module;
        let buffer = module.buffer(value);
        let Source::Result(maker) = module[buffer].source else {
            return Ok(ACTIVATION);
        };
        if module[maker].target == ops::GET_ATTR {
            let is_cache = self
                .inputs
                .caches
                .contains(module[maker].arg::<&str>("target")?);
            return Ok(if is_cache { CACHE } else { WEIGHT });
        }
        for &user in &module[buffer].users {
            let user = &module[user];
            let schema = user.target.schema();
            if schema.writes_of.is_none() || self.is_updated(user, buffer) {
                continue;
            }
            let Some(source) = user
                .args
                .first()
                .and_then(|arg| arg.values().first().copied())
            else {
                continue;
            };
            let writes_whole = user.kwargs.values().any(|arg| *arg == Arg::Value(buffer));
            let looks_through = !self.computes(user) || QUANTIZES.contains(&&*symbol(user));
            if writes_whole && looks_through {
                return self.category(source);
            }
        }
        Ok(ACTIVATION)
    }
}

/// Whether an operation of the function is one the reports have a line for.
pub fn does_work(op: &Operation) -> bool {
    let does_nothing = [
        ops::ALLOC,
        ops::GET_ATTR,
        ops::SUBVIEW,
        ops::RETURN,
        ops::LOCAL_SCALAR_DENSE,
    ];
    !does_nothing.contains(&op.target) && !is_view(op.target)
}
