//! The workbook and Perfetto trace consume the same schedule. Python
//! receives only the summary and per-kernel traffic used by the driver.
pub mod calibration;
mod excel;
mod perfetto;
use crate::{
    estimator::{
        resources::{Event, Kind},
        Skip, Walk,
    },
    hardware::Hardware,
    program::{Op, Program},
};
use indexmap::IndexMap;
use pyo3::prelude::*;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::{DefaultHasher, Hash, Hasher},
    path::{Path, PathBuf},
};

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
            Kind::Launch => "launch",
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
/// The kernels by name, each with what it shares with its equals.
pub fn groups(program: &Program) -> HashMap<String, Group> {
    let mut kernels = HashMap::new();
    let mut groups = HashMap::new();
    let ops = program.main().order.iter().map(|&op| &program[op]);
    for (op, layer) in ops.filter_map(|op| Some((op, &program.layers[op.layer?]))) {
        if kernels.contains_key(&layer.name) {
            continue;
        }
        let key = match layer.group {
            _ if !layer.key.is_empty() => layer.key.clone(),
            Some(group) => format!("g{group}"),
            None => key_of(program, op),
        };
        kernels.insert(layer.name.clone(), key.clone());
        let group = groups.entry(key.clone()).or_insert(Group {
            key,
            id: layer.group,
            anchor: layer.main_op.clone().unwrap_or_else(|| "None".into()),
            instances: 0,
        });
        group.instances += 1;
    }
    kernels
        .into_iter()
        .map(|(name, k)| (name, groups[&k].clone()))
        .collect()
}

/// Twelve digits for an op that a rewrite made, the same for each that does the
/// same on operands of these shapes and dtypes.
fn key_of(program: &Program, op: &Op) -> String {
    let operands: Vec<_> = op.operands().collect();
    let mut args = op.args.clone();
    args.rename(|v| operands.iter().position(|&o| o == v).unwrap_or(v));
    let values = operands.iter().chain(&op.results);
    let forms = values.map(|&v| {
        let value = &program.values[v];
        (&value.shape, value.computed_as, value.stored_as)
    });
    let mut digits = DefaultHasher::new();
    format!("{} {args:?} {:?}", op.target, forms.collect::<Vec<_>>()).hash(&mut digits);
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
    calibration: String,
    measured_per_iteration: Option<f64>,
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
    calibrated: usize,
    coverage: f64,
    measurements: usize,
    /// A warning for each calibration row whose op has changed since.
    mismatches: Vec<String>,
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
    fn build(w: &Walk) -> Self {
        let state = &w.state;
        let [rd, wr, weight, activation, kv] = state.totals.bytes;
        let total = state.clocks[0];
        let mut summary = Summary {
            total_latency: total,
            dram_read_bytes: rd,
            dram_write_bytes: wr,
            dram_weight_bytes: weight,
            dram_activation_bytes: activation,
            dram_kv_bytes: kv,
            measurements: w.calibration.groups.len(),
            mismatches: w.calibration.mismatches.values().cloned().collect(),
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
        let mut compute = Vec::new();
        let mut dram = Vec::new();
        let mut multiplier = vec![1; state.events.len()];
        for (&i, l) in &state.loops {
            let name = w.p.nodes[i].kernel.as_str();
            let main = loops.entry(name).or_insert(l);
            if main.trips < l.trips {
                *main = l
            }
        }
        let mut interval = |e: &Event, shift| {
            if e.end > e.start {
                let span = (e.start + shift, e.end + shift);
                if e.lane == 4 {
                    dram.push(span)
                } else if e.lane < 4 {
                    compute.push(span)
                }
            }
        };
        for s in &state.skips {
            skips.entry(&w.p.nodes[s.node].kernel).or_default().push(s);
            for eid in s.template.clone() {
                multiplier[eid] += s.repeats as i64;
                for i in 1..=s.repeats {
                    interval(&state.events[eid], s.shift * i as i64)
                }
            }
        }
        for (eid, e) in state.events.iter().enumerate() {
            let n = &w.p.nodes[e.node as usize];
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
        summary.busy_compute = busy(compute.clone());
        summary.busy_dram = busy(dram.clone());
        compute.extend(dram);
        summary.busy_any = busy(compute);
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
            let mut chosen = Vec::new();
            for &i in &records {
                let e = &state.events[i];
                r.start = r.start.min(e.start);
                r.end = r.end.max(e.done);
                if e.kind == Kind::Load {
                    r.read_bytes += e.bytes
                } else {
                    r.write_bytes += e.bytes
                }
                if let Some(p) = e.price {
                    r.dram_energy_pj += p.energy;
                    r.dram_requests += p.requests;
                    r.dram_row_hits += p.hits
                }
                if e.kind == Kind::Compute && w.p.nodes[e.node as usize].loop_id.is_some() {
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
            let occupied = busy(chosen.iter().map(|e| (e.start, e.end)).collect()) as f64;
            let mut counts = BTreeMap::new();
            let (mut analytic, mut effective) = (0, 0);
            let mut sources = HashSet::new();
            for e in chosen {
                let i = e.node as usize;
                let d = &w.details[&i];
                *counts.entry(&w.p.nodes[i].name).or_insert(0usize) += 1;
                analytic += d.analytic;
                effective += d.measured.unwrap_or(d.analytic);
                sources.insert(if d.calibration.is_empty() {
                    "analytic"
                } else {
                    d.calibration
                });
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
            if effective > 0 {
                r.analytic_per_iteration =
                    occupied * analytic as f64 / effective as f64 / steps as f64
            }
            if sources.contains("per-pass") || sources.contains("per-op") {
                r.calibration = ["per-pass", "per-op", "analytic"]
                    .into_iter()
                    .filter(|k| sources.contains(*k))
                    .collect::<Vec<_>>()
                    .join("+");
                r.measured_per_iteration = Some(occupied / steps as f64);
                summary.calibrated += 1;
                summary.coverage += r.span as f64;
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
        summary.coverage = if total == 0 {
            0.
        } else {
            (summary.coverage / total as f64).min(1.)
        };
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
    pub calibration: Option<PathBuf>,
    #[pyo3(default)]
    pub full_walk: bool,
    #[pyo3(default)]
    pub perfetto: bool,
    #[pyo3(default)]
    pub record_events: bool,
}
pub fn finish(w: &Walk, options: &Options) -> Result<Summary, String> {
    let table = Table::build(w);
    if let Some((path, point)) = &options.kernel_rows {
        let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let data = serde_json::json!({"point":point, "rows": table.summary.rows});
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
        excel::write(w, &table, &output(".xlsx")).map_err(|e| e.to_string())?;
        if options.perfetto {
            perfetto::write(w, &output(".perfetto.json")).map_err(|e| e.to_string())?
        }
    }
    let mut summary = table.summary;
    if options.record_events {
        summary.records = w
            .state
            .events
            .iter()
            .map(|e| {
                let n = &w.p.nodes[e.node as usize];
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
