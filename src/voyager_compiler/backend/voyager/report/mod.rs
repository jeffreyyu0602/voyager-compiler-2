//! The workbook and Perfetto trace consume the same schedule. Python
//! receives only the summary and per-kernel traffic used by the driver.
mod compare;
mod excel;
pub mod measurements;
mod perfetto;
use crate::backend::voyager::estimate::{does_work, Label};
use crate::backend::voyager::{
    clock::CPU,
    estimate::dram::Dram,
    estimate::replay::Prediction,
    estimate::resources::{Event, Kind, Resources, Skip},
    hardware::Hardware,
};
use crate::codegen::ir::module::{Arg, Module, Operation};
use crate::codegen::ir::ops;
use indexmap::IndexMap;
use pyo3::prelude::*;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::{DefaultHasher, Hash, Hasher},
    path::{Path, PathBuf},
};

/// A program as it was scheduled: all that the reports read.
pub struct Schedule<'a> {
    pub state: Resources,
    pub dram: Option<Dram>,
    pub hw: &'a Hardware,
    /// By the number an event has for it: what it is of.
    pub nodes: HashMap<usize, Entry>,
    /// Of each dispatch.
    pub details: IndexMap<usize, Detail>,
    /// By kernel, the ends of the steps whose recorded times were not given.
    pub predictions: Vec<(String, Prediction)>,
    /// By kernel.
    pub groups: HashMap<String, Group>,
    pub measurements: measurements::Measurements,
    /// Of dispatches whose price does not fit the program.
    pub warnings: Vec<String>,
}

#[derive(Clone)]
pub struct Entry {
    pub name: String,
    pub kernel: String,
    /// Whether it runs at each step of a kernel's loop.
    pub in_loop: bool,
}

/// What the Operations sheet says of a dispatch. It runs at its price, whatever
/// the ideal cycles are here.
pub struct Detail {
    pub kind: &'static str,
    pub units: String,
    pub input: String,
    pub weight: String,
    pub output: String,
    pub dtypes: String,
    pub tiling: String,
    pub work: i64,
    pub ideal: i64,
    pub analytic: i64,
}

const LANES: [&str; 6] = ["mma", "mvm", "spmm", "vector", "dram", "control"];
impl Event {
    fn label(&self) -> &'static str {
        match self.kind {
            Kind::Compute | Kind::Riding => "compute",
            Kind::Load => "load",
            Kind::Store => "store",
            Kind::Wait => "async_wait",
            Kind::Cpu => "cpu_op",
            Kind::Configure => "configure",
            Kind::ParamsWait => "params_wait",
        }
    }
    fn category(&self) -> &'static str {
        ["", "weight", "activation", "kv"][self.category as usize]
    }
    fn iteration(&self) -> String {
        match self.path.as_slice() {
            [] => "()".into(),
            [v] => format!("({v},)"),
            p => format!(
                "({})",
                p.iter().map(i64::to_string).collect::<Vec<_>>().join(", ")
            ),
        }
    }
}

#[derive(Default, Clone)]
pub struct Group {
    pub key: String,
    anchor: String,
    id: Option<usize>,
    instances: usize,
}
/// By name the kernels of a module, and the ops of its function that are none, each
/// with what it shares with its equals.
pub fn groups(module: &Module, labels: &HashMap<String, Label>) -> HashMap<String, Group> {
    let mut keys = vec![];
    let function = module[module.body].operations.iter();
    let regions = function.flat_map(|&op| &module[op].regions);
    let operations = regions.flat_map(|&region| &module[region].operations);
    let is_one = |op: &&Operation| does_work(op) && op.target != ops::IF;
    for operation in operations.map(|&op| &module[op]).filter(is_one) {
        let label = labels.get(&operation.name).cloned().unwrap_or(Label {
            name: operation.name.clone(),
            key: Some(String::new()),
            ..Label::default()
        });
        let key = match (label.key.clone(), label.group) {
            (None, _) => continue,
            (Some(key), _) if !key.is_empty() => key,
            (_, Some(group)) => format!("g{group}"),
            (_, None) => own_key(module, operation),
        };
        keys.push((label, key));
    }
    let mut groups = HashMap::new();
    for (label, key) in &keys {
        let group = groups.entry(key.clone()).or_insert_with(|| Group {
            key: key.clone(),
            id: label.group,
            anchor: label.anchor.clone().unwrap_or_else(|| "None".into()),
            instances: 0,
        });
        group.instances += 1;
    }
    let groups = keys
        .iter()
        .map(|(label, key)| (label.name.clone(), groups[key].clone()));
    groups.collect()
}

/// Twelve digits for an op that a pass made, the same for each that does the same
/// on operands of these types.
fn own_key(module: &Module, op: &Operation) -> String {
    let operands = op.all_input_values();
    let types: Vec<_> = operands.iter().map(|&v| &module[v].typ).collect();
    let mut args = op.args.clone();
    for (i, &operand) in operands.iter().enumerate() {
        let place = Arg::Int(i as i64);
        args.iter_mut().for_each(|arg| arg.replace(operand, &place));
    }
    let mut digits = DefaultHasher::new();
    format!("{} {args:?} {types:?}", op.target).hash(&mut digits);
    format!("{:012x}", digits.finish() >> 16)
}

#[derive(Default, Clone, serde::Serialize)]
#[pyclass(frozen, get_all, skip_from_py_object)]
pub struct Row {
    kernel: String,
    anchor: String,
    group: String,
    group_id: i64,
    #[serde(skip)]
    label: String,
    #[serde(rename = "num_shared_kernels")]
    instances: usize,
    start: i64,
    end: i64,
    #[serde(skip)]
    span: i64,
    read_bytes: i64,
    write_bytes: i64,
    #[serde(skip)]
    weight_bytes: i64,
    #[serde(skip)]
    activation_bytes: i64,
    #[serde(skip)]
    kv_bytes: i64,
    #[serde(skip)]
    cpu_cycles: i64,
    /// The cycles in which a unit computes, in which data moves, and in which either does.
    #[serde(skip)]
    busy_compute: i64,
    #[serde(skip)]
    busy_dram: i64,
    #[serde(skip)]
    busy_any: i64,
    trip_count: usize,
    walked: usize,
    skipped: usize,
    period: usize,
    repeats: usize,
    period_cycles: i64,
    compute_per_period: i64,
    dram_per_period: i64,
    ops_per_period: BTreeMap<String, f64>,
    #[serde(skip)]
    bound: String,
    #[serde(skip)]
    ops_text: String,
    analytic_per_iteration: f64,
    dram_energy_pj: f64,
    dram_requests: i64,
    dram_row_hits: i64,
}
#[derive(Clone)]
#[pyclass(frozen, get_all, skip_from_py_object)]
struct Record {
    node_name: String,
    kernel: String,
    kind: &'static str,
    resource: (&'static str,),
    start: i64,
    end: i64,
    done: i64,
    ready: i64,
    compute_start: i64,
    rides: bool,
    bytes: i64,
}
#[derive(Default, Clone)]
#[pyclass(frozen, get_all, skip_from_py_object)]
pub struct Summary {
    pub total_latency: i64,
    pub analytic_latency: i64,
    pub dram_total_pj: f64,
    pub refresh_pj: f64,
    pub background_pj: f64,
    records: Vec<Record>,
    cpu_latency: i64,
    accelerator_latency: i64,
    dram_read_bytes: i64,
    dram_write_bytes: i64,
    dram_weight_bytes: i64,
    dram_activation_bytes: i64,
    dram_kv_bytes: i64,
    busy_compute: i64,
    busy_dram: i64,
    busy_any: i64,
    groups: usize,
    measurements: usize,
    /// Of what the clock does not follow, and of recordings that do not fit.
    pub warnings: Vec<String>,
    rows: Vec<Row>,
    dram_energy_pj: f64,
    dram_standby_pj: f64,
    dram_requests: i64,
    dram_row_hits: i64,
}
fn busy(mut spans: Vec<(i64, i64)>) -> i64 {
    spans.sort_unstable();
    let (mut end, mut total) = (0, 0);
    for (a, b) in spans {
        total += (b - a.max(end)).max(0);
        end = end.max(b)
    }
    total
}
/// When the units compute, and when data moves.
#[derive(Default)]
struct Spans {
    compute: Vec<(i64, i64)>,
    dram: Vec<(i64, i64)>,
}
impl Spans {
    /// The cycles in which a unit computes, in which data moves, and in which either does.
    fn busy(self) -> [i64; 3] {
        let any = [self.compute.clone(), self.dram.clone()].concat();
        [self.compute, self.dram, any].map(busy)
    }
}
#[derive(Default)]
struct Aggregate {
    first: i64,
    eid: usize,
    count: i64,
    cycles: i64,
    read: i64,
    write: i64,
}
struct Table {
    summary: Summary,
    ops: IndexMap<String, Aggregate>,
    forms: IndexMap<String, usize>,
}
impl Table {
    fn build(w: &Schedule) -> Self {
        let state = &w.state;
        let [rd, wr, weight, activation, kv] = state.totals.bytes;
        let total = state.clock[CPU];
        let warning = state.behind_other_unit.map(|node| {
            let name = &w.nodes[&(node as usize)].name;
            format!("{name}: the array and the matrix-vector unit could work at the same time; the report has one behind the other")
        });
        let mut summary = Summary {
            total_latency: total,
            dram_read_bytes: rd,
            dram_write_bytes: wr,
            dram_weight_bytes: weight,
            dram_activation_bytes: activation,
            dram_kv_bytes: kv,
            measurements: w.measurements.len(),
            warnings: warning
                .into_iter()
                .chain(w.warnings.iter().cloned())
                .collect(),
            dram_energy_pj: state.totals.energy,
            dram_standby_pj: state.totals.standby,
            dram_requests: state.totals.requests,
            dram_row_hits: state.totals.hits,
            ..Default::default()
        };
        let mut ops = IndexMap::new();
        let mut kernels: IndexMap<&str, Vec<usize>> = IndexMap::new();
        let mut skips: HashMap<&str, Vec<&Skip>> = HashMap::new();
        let mut loops = HashMap::new();
        let mut spans: HashMap<&str, Spans> = HashMap::new();
        let mut multiplier = vec![1; state.events.len()];
        for (&i, l) in &state.loops {
            let name = w.nodes[&i].kernel.as_str();
            let main = loops.entry(name).or_insert(l);
            if main.trips < l.trips {
                *main = l
            }
        }
        let mut interval = |e: &Event, shift| {
            if e.end > e.start {
                let own = spans.entry(&w.nodes[&(e.node as usize)].kernel);
                let span = (e.start + shift, e.end + shift);
                if e.lane == 4 {
                    own.or_default().dram.push(span)
                } else if e.lane < 4 {
                    own.or_default().compute.push(span)
                }
            }
        };
        for s in &state.skips {
            skips.entry(&w.nodes[&s.node].kernel).or_default().push(s);
            for eid in s.template.clone() {
                multiplier[eid] += s.repeats as i64;
                for i in 1..=s.repeats {
                    interval(&state.events[eid], s.shift * i as i64)
                }
            }
        }
        for (eid, e) in state.events.iter().enumerate() {
            let n = &w.nodes[&(e.node as usize)];
            kernels.entry(&n.kernel).or_default().push(eid);
            interval(e, 0);
            if e.kind == Kind::Riding {
                continue;
            }
            let times = multiplier[eid];
            let key = if e.kind == Kind::Compute {
                n.name.clone()
            } else {
                format!("{}:{}", e.label(), n.name)
            };
            let a = ops.entry(key).or_insert_with(|| Aggregate {
                eid,
                first: e.start,
                ..Default::default()
            });
            a.first = a.first.min(e.start);
            a.count += times;
            a.cycles += (e.end - e.start) * times;
            if e.kind == Kind::Load {
                a.read += e.bytes * times
            } else {
                a.write += e.bytes * times
            }
            if e.kind == Kind::Cpu {
                summary.cpu_latency += (e.end - e.start) * times
            }
        }
        summary.accelerator_latency = total - summary.cpu_latency;
        let of_all = |of: fn(&Spans) -> &Vec<(i64, i64)>| spans.values().flat_map(of).copied();
        let all = Spans {
            compute: of_all(|own| &own.compute).collect(),
            dram: of_all(|own| &own.dram).collect(),
        };
        [summary.busy_compute, summary.busy_dram, summary.busy_any] = all.busy();
        if let Some(sim) = &w.dram {
            summary.background_pj = summary.dram_standby_pj
                + sim.idle((total - summary.busy_dram).max(0) as f64 / w.hw.frequency);
            summary.refresh_pj = sim.refresh(total as f64 / w.hw.frequency);
            summary.dram_total_pj =
                summary.dram_energy_pj + summary.refresh_pj + summary.background_pj;
        }
        for (kernel, records) in kernels {
            let g = w.groups.get(kernel).cloned().unwrap_or_default();
            let mut r = Row {
                kernel: kernel.into(),
                group: g.key,
                anchor: g.anchor,
                group_id: g.id.map_or(-1, |i| i as i64),
                label: g.id.map(|i| format!("g{i}")).unwrap_or_default(),
                instances: g.instances,
                start: i64::MAX,
                ..Default::default()
            };
            let own = spans.remove(kernel).unwrap_or_default();
            [r.busy_compute, r.busy_dram, r.busy_any] = own.busy();
            let mut chosen = Vec::new();
            // Of weights, activations and a KV cache.
            let mut traffic = [0; 3];
            for &i in &records {
                let e = &state.events[i];
                r.start = r.start.min(e.start);
                r.end = r.end.max(e.done);
                if e.kind == Kind::Load {
                    r.read_bytes += e.bytes
                } else {
                    r.write_bytes += e.bytes
                }
                if e.category > 0 {
                    traffic[e.category as usize - 1] += e.bytes
                }
                if e.kind == Kind::Cpu {
                    r.cpu_cycles += (e.end - e.start) * multiplier[i]
                }
                if let Some(p) = e.price {
                    r.dram_energy_pj += p.energy;
                    r.dram_requests += p.requests;
                    r.dram_row_hits += p.hits
                }
                if e.kind == Kind::Compute && w.nodes[&(e.node as usize)].in_loop {
                    chosen.push(e)
                }
            }
            if let Some(l) = loops.get(kernel) {
                r.trip_count = l.trips;
                r.walked = l.walked;
                r.skipped = l.skipped;
                r.period = l.period;
                r.period_cycles = l.shift;
            }
            let mut steps = r.walked.max(1);
            if let Some(list) = skips.get(kernel) {
                for s in list {
                    let k = s.repeats as i64;
                    r.repeats += s.repeats;
                    r.end = r.end.max(s.start + s.shift * k);
                    r.read_bytes += s.delta.bytes[0] * k;
                    r.write_bytes += s.delta.bytes[1] * k;
                    for (total, bytes) in traffic.iter_mut().zip(&s.delta.bytes[2..]) {
                        *total += bytes * k
                    }
                    r.dram_energy_pj += s.delta.energy * k as f64;
                    r.dram_requests += s.delta.requests * k;
                    r.dram_row_hits += s.delta.hits * k;
                }
                let main = list
                    .iter()
                    .rev()
                    .max_by_key(|s| s.repeats * s.period)
                    .unwrap();
                steps = main.period;
                chosen.clear();
                for e in &state.events[main.template.clone()] {
                    if e.kind == Kind::Compute {
                        r.compute_per_period += e.end - e.start;
                        chosen.push(e)
                    }
                    if matches!(e.kind, Kind::Load | Kind::Store) {
                        r.dram_per_period += e.end - e.start
                    }
                }
                if r.period_cycles != 0 {
                    r.bound = if r.compute_per_period >= r.dram_per_period {
                        "compute"
                    } else {
                        "dma"
                    }
                    .into()
                }
            }
            r.span = r.end - r.start;
            [r.weight_bytes, r.activation_bytes, r.kv_bytes] = traffic;
            let occupied = busy(chosen.iter().map(|e| (e.start, e.end)).collect()) as f64;
            let mut counts = BTreeMap::new();
            let mut analytic = 0;
            for e in chosen {
                let i = e.node as usize;
                let d = &w.details[&i];
                *counts.entry(&w.nodes[&i].name).or_insert(0usize) += 1;
                analytic += d.analytic;
            }
            r.ops_per_period = counts
                .into_iter()
                .map(|(k, v)| (k.clone(), v as f64 / steps as f64))
                .collect();
            r.ops_text = r
                .ops_per_period
                .iter()
                .map(|(k, &v)| {
                    if v == 1.0 {
                        k.to_string()
                    } else {
                        format!("{k}x{v}")
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            if analytic > 0 {
                r.analytic_per_iteration = occupied / steps as f64
            }
            summary.rows.push(r);
        }
        summary.rows.sort_by_key(|r| r.start);
        let mut forms = IndexMap::new();
        for (i, r) in summary.rows.iter().enumerate() {
            if !r.group.is_empty() && !r.ops_text.is_empty() {
                forms.entry(r.group.clone()).or_insert(i);
            }
        }
        summary.groups = forms.len();
        Self {
            summary,
            ops,
            forms,
        }
    }
}

#[derive(FromPyObject, Default)]
pub struct Options {
    pub path: Option<PathBuf>,
    #[pyo3(default)]
    pub kernel_rows: Option<(PathBuf, String)>,
    #[pyo3(default)]
    pub dram_library: Option<PathBuf>,
    #[pyo3(default)]
    pub compare_analytic: bool,
    #[pyo3(default)]
    pub measurements: Option<PathBuf>,
    /// The times of kernels in the RTL.
    #[pyo3(default)]
    pub recording: Option<PathBuf>,
    #[pyo3(default)]
    pub full_walk: bool,
    #[pyo3(default)]
    pub perfetto: bool,
    #[pyo3(default)]
    pub record_events: bool,
}
/// Writes the reports of a walk. `replay` is the same on recorded times.
pub fn finish(
    w: &Schedule,
    replay: Option<&Schedule>,
    options: &Options,
) -> Result<Summary, String> {
    let mut table = Table::build(w);
    let recorded = replay.map(|replay| compare::Recorded::new(w, replay));
    if let Some(recorded) = &recorded {
        table.summary.warnings.extend(recorded.warnings());
    }
    if let Some((path, point)) = &options.kernel_rows {
        let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let rows = &table.summary.rows;
        let data = serde_json::json!({"point": point, "frequency": w.hw.frequency, "rows": rows});
        serde_json::to_writer(std::io::BufWriter::new(file), &data).map_err(|e| e.to_string())?;
    }
    if let Some(base) = &options.path {
        let output = |ext: &str| {
            let mut path = base.as_os_str().to_owned();
            path.push(ext);
            PathBuf::from(path)
        };
        if let Some(dir) = base.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        excel::write(w, &table, recorded.as_ref(), &output(".xlsx")).map_err(|e| e.to_string())?;
        if options.perfetto {
            perfetto::write(w, &output(".perfetto.json")).map_err(|e| e.to_string())?;
            if let Some(replay) = replay {
                let path = output(".recorded.perfetto.json");
                perfetto::write(replay, &path).map_err(|e| e.to_string())?;
            }
        }
        let recordings = &w.state.recorder.recordings;
        if !recordings.kernels.is_empty() {
            let text = serde_json::to_string(recordings).map_err(|e| e.to_string())?;
            std::fs::write(output(".recording.json"), text).map_err(|e| e.to_string())?;
        }
    }
    let mut summary = table.summary;
    if options.record_events {
        summary.records = w
            .state
            .events
            .iter()
            .map(|e| {
                let n = &w.nodes[&(e.node as usize)];
                Record {
                    node_name: n.name.clone(),
                    kernel: n.kernel.clone(),
                    kind: e.label(),
                    resource: (LANES[e.lane],),
                    start: e.start,
                    end: e.end,
                    done: e.done,
                    ready: e.ready,
                    compute_start: e.compute_start,
                    rides: e.kind == Kind::Riding,
                    bytes: e.bytes,
                }
            })
            .collect();
    }
    Ok(summary)
}
