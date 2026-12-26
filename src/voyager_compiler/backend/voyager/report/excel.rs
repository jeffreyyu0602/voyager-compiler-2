//! Workbook tables, in the order the measurement scripts consume them.
use super::compare::{error, Recorded};
use super::*;
use crate::backend::voyager::protobuf::float_text;
use rust_xlsxwriter::{Format, FormatAlign, FormatBorder, Formula, Workbook, Worksheet, XlsxError};
type Result<T> = std::result::Result<T, XlsxError>;
/// Of a sheet.
const MOST_ROWS: usize = 1 << 20;
macro_rules! row {
    ($ws:expr,$r:expr,$($cell:expr),* $(,)?) => {{
        let mut c=0u16;
        $($ws.write($r,c,$cell)?;c+=1;)*
        let _=c;
    }}
}
fn sheet<'a>(
    wb: &'a mut Workbook,
    name: &str,
    headers: &[&str],
    widths: &[(u16, u32)],
) -> Result<&'a mut Worksheet> {
    let ws = wb.add_worksheet().set_name(name)?;
    let bold = Format::new().set_bold();
    for (i, &text) in headers.iter().enumerate() {
        ws.write_with_format(0, i as u16, text, &bold)?;
    }
    for &(i, width) in widths {
        ws.set_column_width(i, width)?;
    }
    Ok(ws)
}
fn summary(wb: &mut Workbook, w: &Schedule, t: &Table, recorded: Option<&Recorded>) -> Result<()> {
    let r = &t.summary;
    let state = &w.state;
    let overlap = r.busy_compute + r.busy_dram - r.busy_any;
    let mut cycles = [0; 3];
    for a in t.ops.values() {
        cycles[state.events[a.eid].lane.saturating_sub(3)] += a.cycles
    }
    let ws = sheet(
        wb,
        "Summary",
        &["Metric", "Value", "Recorded", "Error (%)"],
        &[(0, 24), (1, 16), (2, 16)],
    )?;
    if let Some(recorded) = recorded {
        let latency = recorded.latency() as f64;
        ws.write(1, 2, latency)?;
        ws.write(1, 3, error(r.total_latency as f64, latency))?;
        // The others count with their estimate.
        row!(ws, 20, "kernels_recorded", recorded.kernels().len() as f64);
        let cycles: i64 = recorded.kernels().values().sum();
        row!(ws, 21, "recorded_share", cycles as f64 / latency.max(1.));
    }
    for (i, (k, v)) in [
        ("total_latency", r.total_latency),
        ("cpu_latency", r.cpu_latency),
        ("accelerator_latency", r.accelerator_latency),
        ("compute_only_cycles", r.busy_compute - overlap),
        ("dram_only_cycles", r.busy_dram - overlap),
        ("overlap_cycles", overlap),
        ("stall_cycles", r.total_latency - r.busy_any),
        ("dram_read_bytes", r.dram_read_bytes),
        ("dram_write_bytes", r.dram_write_bytes),
        ("dram_weight_bytes", r.dram_weight_bytes),
        ("dram_activation_bytes", r.dram_activation_bytes),
        ("dram_kv_bytes", r.dram_kv_bytes),
        (
            "iterations_walked",
            state.loops.values().map(|l| l.walked as i64).sum(),
        ),
        (
            "iterations_folded",
            state.loops.values().map(|l| l.skipped as i64).sum(),
        ),
        ("events_walked", state.events.len() as i64),
        ("operations_compute_cycles", cycles[0]),
        ("operations_dram_cycles", cycles[1]),
        ("operations_wait_cycles", cycles[2]),
        ("kernels", r.rows.len() as i64),
    ]
    .into_iter()
    .enumerate()
    {
        row!(ws, i as u32 + 1, k, v as f64)
    }
    if let Some(d) = &w.dram {
        let f = w.hw.frequency;
        let ns = r.total_latency as f64 / f;
        row!(ws, 23, "dram_sim_config", d.path.as_str());
        row!(ws, 24, "dram_peak_gbps", d.peak());
        row!(
            ws,
            25,
            "dram_achieved_gbps",
            if r.busy_dram > 0 {
                (r.dram_read_bytes + r.dram_write_bytes) as f64 / (r.busy_dram as f64 / f)
            } else {
                0.
            }
        );
        row!(
            ws,
            26,
            "dram_row_hit_rate",
            r.dram_row_hits as f64 / r.dram_requests.max(1) as f64
        );
        row!(ws, 27, "dram_access_energy_mj", r.dram_energy_pj * 1e-9);
        row!(ws, 28, "dram_refresh_energy_mj", r.refresh_pj * 1e-9);
        row!(ws, 29, "dram_background_energy_mj", r.background_pj * 1e-9);
        row!(ws, 30, "dram_energy_mj", r.dram_total_pj * 1e-9);
        row!(
            ws,
            31,
            "dram_power_w",
            if ns > 0. {
                r.dram_total_pj / ns * 1e-3
            } else {
                0.
            }
        );
    }
    Ok(())
}
fn architecture(wb: &mut Workbook, h: &Hardware) -> Result<()> {
    let s = sheet(wb, "Architecture", &["Knob", "Value"], &[(0, 34), (1, 18)])?;
    let [x, y] = h.array;
    let val = |v: i64| (v > 0).then_some(v as f64);
    row!(s, 1, "-- compute --");
    row!(s, 2, "pe_rows", x as f64);
    row!(s, 3, "pe_cols", y as f64);
    row!(s, 4, "pe_macs_per_cycle", (x * y) as f64);
    row!(s, 5, "vector_lanes", val(h.lanes));
    row!(s, 6, "matrix_vector_lanes", val(h.matrix_vector_lanes));
    row!(s, 7, "frequency_ghz", h.frequency);
    row!(s, 8, "-- L1 systolic buffers (elements) --");
    row!(s, 9, "input_buffer_size", val(h.input_rows));
    row!(s, 10, "weight_buffer_size", val(h.weight_rows));
    row!(s, 11, "accum_buffer_size", val(h.accum_rows));
    row!(
        s,
        12,
        "double_buffered_accum_buffer",
        if h.double_buffered { "True" } else { "False" }
    );
    row!(s, 13, "-- L2 scratchpad --");
    row!(
        s,
        14,
        "scratchpad_size",
        h.scratchpad_size.map(|x| x as f64)
    );
    row!(s, 15, "scratchpad_offset", h.scratchpad_offset as f64);
    row!(s, 16, "usable_scratchpad_size", val(h.scratch));
    row!(
        s,
        17,
        "scratchpad_banks",
        h.scratchpad_banks.map(|x| x as f64)
    );
    row!(s, 18, "usable_scratchpad_banks", val(h.banks));
    row!(s, 19, "scratchpad_bank_bytes", val(h.bank_bytes));
    row!(s, 20, "scratchpad_word_bytes", val(h.word_bytes));
    row!(s, 21, "-- L3 DRAM --");
    row!(s, 22, "dram_size_gb", h.dram_size);
    row!(s, 23, "dram_bandwidth_gbs", h.bandwidth);
    row!(s, 24, "dram_access_latency_ns", h.latency);
    row!(s, 25, "dram_energy_per_bit_pj", h.dram_energy_per_bit);
    row!(s, 26, "-- derived --");
    row!(s, 27, "dram_bytes_per_cycle", h.bandwidth / h.frequency);
    row!(s, 28, "dram_latency_cycles", h.latency * h.frequency);
    row!(
        s,
        29,
        "dram_energy_per_byte_j",
        h.dram_energy_per_bit * 8e-12
    );
    row!(s, 30, "ns_per_cycle", 1. / h.frequency);
    Ok(())
}

fn kernels(wb: &mut Workbook, t: &Table, recorded: Option<&Recorded>) -> Result<()> {
    let ws = sheet(
        wb,
        "Kernels",
        &[
            "Kernel",
            "Anchor",
            "Key",
            "Group",
            "Start",
            "End",
            "Span",
            "Read B",
            "Write B",
            "Trip",
            "Walked",
            "Folded",
            "Period iters",
            "Periods folded",
            "Cycles/period",
            "Compute/period",
            "DMA/period",
            "Bound",
            "Ops/iteration",
            "Analytic cyc/iter",
            "Recorded span",
            "Error (%)",
        ],
        &[(0, 40), (1, 28), (2, 14), (18, 40)],
    )?;
    for (i, r) in t.summary.rows.iter().enumerate() {
        row!(
            ws,
            i as u32 + 1,
            r.kernel.as_str(),
            r.anchor.as_str(),
            r.group.as_str(),
            r.label.as_str(),
            r.start as f64,
            r.end as f64,
            r.span as f64,
            r.read_bytes as f64,
            r.write_bytes as f64,
            r.trip_count as f64,
            r.walked as f64,
            r.skipped as f64,
            r.period as f64,
            r.repeats as f64,
            r.period_cycles as f64,
            r.compute_per_period as f64,
            r.dram_per_period as f64,
            r.bound.as_str(),
            r.ops_text.as_str(),
            r.analytic_per_iteration
        );
        let span = recorded.and_then(|recorded| recorded.kernels().get(&r.kernel));
        if let Some(&span) = span {
            ws.write(i as u32 + 1, 20, span as f64)?;
            ws.write(i as u32 + 1, 21, error(r.span as f64, span as f64))?;
        }
    }
    Ok(())
}

fn operations(
    wb: &mut Workbook,
    w: &Schedule,
    t: &Table,
    recorded: Option<&Recorded>,
) -> Result<()> {
    let ws = sheet(
        wb,
        "Operations",
        &[
            "Node",
            "Kernel",
            "Op type",
            "Units",
            "Input",
            "Weight",
            "Output",
            "Tiling",
            "Dtypes",
            "Category",
            "Macs / Ops",
            "Ideal cycles",
            "Utilization",
            "Analytic cycles",
            "Invocations",
            "Total cycles",
            "Read B",
            "Write B",
            "Kernel read B",
            "Kernel write B",
            "Recorded cycles",
            "Error (%)",
            "Least recorded",
            "Most recorded",
        ],
        &[(0, 32), (1, 40), (5, 16), (6, 16)],
    )?;
    let lookup: HashMap<_, _> = t.summary.rows.iter().map(|r| (&r.kernel, r)).collect();
    let events = &w.state.events;
    let mut order = Vec::new();
    let unused = Aggregate::default();
    for (&id, d) in &w.details {
        let a = t.ops.get(&w.nodes[&id].name).unwrap_or(&unused);
        order.push((a, id, Some(d)));
    }
    for a in t
        .ops
        .values()
        .filter(|x| events[x.eid].kind != Kind::Compute)
    {
        order.push((a, events[a.eid].node as usize, None))
    }
    order.sort_by_key(|(a, _, _)| a.first);
    for (i, (a, id, d)) in order.iter().enumerate() {
        let index = i as u32 + 1;
        let n = &w.nodes[id];
        let k = lookup[&n.kernel];
        let estimated;
        if let Some(d) = d {
            estimated = d.analytic as f64;
            let util = if d.analytic != 0 {
                d.ideal as f64 / d.analytic as f64
            } else {
                1.
            };
            row!(
                ws,
                index,
                n.name.as_str(),
                n.kernel.as_str(),
                d.kind,
                d.units.as_str(),
                d.input.as_str(),
                d.weight.as_str(),
                d.output.as_str(),
                d.tiling.as_str(),
                d.dtypes.as_str(),
                "",
                d.work as f64,
                d.ideal as f64,
                util,
                d.analytic as f64
            );
        } else {
            let e = &events[a.eid];
            let label = match e.kind {
                Kind::Wait => "wait",
                Kind::Load | Kind::Store => {
                    if e.sync {
                        "materialize"
                    } else {
                        "dma"
                    }
                }
                _ => e.label(),
            };
            let ideal = ((a.read + a.write) as f64 / (w.hw.bandwidth / w.hw.frequency)).ceil();
            let value = (a.cycles as f64 / a.count as f64).round_ties_even();
            estimated = a.cycles as f64 / a.count as f64;
            let util = (a.cycles != 0 && ideal != 0.).then(|| ideal / a.cycles as f64);
            row!(
                ws,
                index,
                n.name.as_str(),
                n.kernel.as_str(),
                label,
                LANES[e.lane],
                "",
                "",
                "",
                "",
                "",
                e.category(),
                "",
                ideal,
                util,
                value
            );
        }
        for (j, v) in [
            a.count,
            a.cycles,
            a.read,
            a.write,
            k.read_bytes,
            k.write_bytes,
        ]
        .into_iter()
        .enumerate()
        {
            ws.write(index, 14 + j as u16, v as f64)?;
        }
        let kind = d.map_or_else(|| events[a.eid].kind, |_| Kind::Compute);
        let work = recorded.and_then(|recorded| recorded.work(*id, kind));
        if let Some([average, least, most]) = work {
            ws.write(index, 20, average)?;
            ws.write(index, 21, error(estimated, average))?;
            ws.write(index, 22, least)?;
            ws.write(index, 23, most)?;
        }
    }
    Ok(())
}
fn events(wb: &mut Workbook, w: &Schedule, recorded: Option<&Recorded>) -> Result<()> {
    let cpu = sheet(wb, "CPU Ops", &["Node", "Start", "Cycles"], &[])?;
    for (i, e) in w
        .state
        .events
        .iter()
        .filter(|e| e.kind == Kind::Cpu)
        .enumerate()
    {
        row!(
            cpu,
            i as u32 + 1,
            w.nodes[&(e.node as usize)].name.as_str(),
            e.start as f64,
            (e.end - e.start) as f64
        );
    }
    let ws = sheet(
        wb,
        "Events",
        &[
            "EID",
            "Node",
            "Kernel",
            "Kind",
            "Resource",
            "Iter",
            "Bytes",
            "Category",
            "Ready",
            "Start",
            "Latency",
            "End",
            "Done",
            "Stall",
            "Work",
            "Recorded start",
            "Recorded latency",
            "Recorded end",
            "Recorded stall",
            "Recorded work",
            "Latency error (%)",
            "Work error (%)",
        ],
        &[(1, 28), (2, 40), (5, 24)],
    )?;
    let mut idx = 1;
    let mut folds = w.state.skips.iter().peekable();
    for (id, e) in w.state.events.iter().enumerate() {
        if idx as usize >= MOST_ROWS {
            break;
        }
        let n = &w.nodes[&(e.node as usize)];
        row!(
            ws,
            idx,
            id as f64,
            n.name.as_str(),
            n.kernel.as_str(),
            e.label(),
            LANES[e.lane],
            e.iteration(),
            e.bytes as f64,
            e.category(),
            e.ready as f64,
            e.start as f64,
            (e.end - e.start) as f64,
            e.end as f64,
            e.done as f64,
            e.stall() as f64,
            e.work() as f64
        );
        if let Some(other) = recorded.and_then(|recorded| recorded.event(id)) {
            let latency = (other.end - other.start) as f64;
            let numbers = [
                other.start as f64,
                latency,
                other.end as f64,
                other.stall() as f64,
                other.work() as f64,
            ];
            for (i, number) in numbers.into_iter().enumerate() {
                ws.write(idx, 15 + i as u16, number)?;
            }
            ws.write(idx, 20, error((e.end - e.start) as f64, latency))?;
            ws.write(idx, 21, error(e.work() as f64, other.work() as f64))?;
        }
        idx += 1;
        while let Some(s) =
            folds.next_if(|s| s.template.end == id + 1 && (idx as usize) < MOST_ROWS)
        {
            let k = w.nodes[&s.node].kernel.as_str();
            let label = format!(
                "{}..{} ({} x {} iters)",
                s.first,
                s.first + s.period * s.repeats - 1,
                s.repeats,
                s.period
            );
            let duration = (s.shift * s.repeats as i64) as f64;
            let bytes = (s.delta.bytes[0] + s.delta.bytes[1]) * s.repeats as i64;
            let end = s.start as f64 + duration;
            row!(
                ws,
                idx,
                "",
                k,
                k,
                "fold",
                "",
                label,
                bytes as f64,
                "",
                s.start as f64,
                s.start as f64,
                duration,
                end,
                end
            );
            idx += 1;
        }
    }
    Ok(())
}

fn calibration(wb: &mut Workbook, w: &Schedule, t: &Table) -> Result<()> {
    let ws = sheet(
        wb,
        "Calibration",
        &[
            "Key",
            "Group",
            "Kernel",
            "Anchor",
            "Instances",
            "Trip",
            "Period iters",
            "Ops per iteration",
            "Analytic cyc/iter",
            "N1",
            "T1",
            "N2",
            "T2",
            "Measured cyc/iter",
            "Launch cycles",
            "Power (W)",
        ],
        &[(0, 14), (1, 8), (2, 46), (3, 30), (7, 40)],
    )?;
    let edit = Format::new()
        .set_background_color(0xFFF2CC)
        .set_border(FormatBorder::Thin);
    ws.set_freeze_panes(1, 0)?;
    for (i, (key, &pos)) in t.forms.iter().enumerate() {
        let r = &t.summary.rows[pos];
        let k = i as u32 + 1;
        let j = k + 1;
        let period = r.period.max(1);
        let n2 = (1 + period * 8usize.div_ceil(period)).min(r.trip_count.saturating_sub(1));
        let n1 = if n2 <= 1 { r.trip_count } else { 1 };
        row!(
            ws,
            k,
            key.as_str(),
            r.label.as_str(),
            r.kernel.as_str(),
            r.anchor.as_str(),
            r.instances as f64,
            r.trip_count as f64,
            period as f64,
            r.ops_text.as_str(),
            r.analytic_per_iteration
        );
        let m = w.measurements.get(key);
        if let Some(v) = m.filter(|x| x.n1 != 0.) {
            ws.write_with_format(k, 9, v.n1, &edit)?
                .write_with_format(k, 10, v.t1, &edit)?;
        } else {
            ws.write(k, 9, n1 as f64)?.write_blank(k, 10, &edit)?;
        }
        if let Some(v) = m.filter(|x| x.n1 != 0. && x.n2 != 0.) {
            ws.write_with_format(k, 11, v.n2, &edit)?
                .write_with_format(k, 12, v.t2, &edit)?;
        } else {
            if n2 > 1 {
                ws.write(k, 11, n2 as f64)?;
            } else {
                ws.write_blank(k, 11, &edit)?;
            }
            ws.write_blank(k, 12, &edit)?;
        }
        if let Some(v) = m.filter(|x| x.power != 0.) {
            ws.write_with_format(k, 15, v.power, &edit)?;
        } else {
            ws.write_blank(k, 15, &edit)?;
        }
        ws.write_formula(
            k,
            13,
            Formula::new(format!(
                r#"=IFERROR(IF(AND(M{j}<>"",L{j}<>J{j}),(M{j}-K{j})/(L{j}-J{j}),K{j}/J{j}),"")"#
            )),
        )?;
        ws.write_formula(
            k,
            14,
            Formula::new(format!(r#"=IFERROR(MAX(0,K{j}-J{j}*N{j}),"")"#)),
        )?;
    }
    Ok(())
}
#[derive(Default)]
struct Operation {
    names: Vec<String>,
    matrix: bool,
    vector: bool,
    count: i64,
    cycles: i64,
    bytes: i64,
    ideal: f64,
    power: f64,
    energy: f64,
    requests: i64,
    hits: i64,
}
fn operation_summary(wb: &mut Workbook, w: &Schedule, t: &Table) -> Result<()> {
    let mut stats = HashMap::new();
    for a in t.ops.values() {
        let i = w.state.events[a.eid].node as usize;
        let entry = stats
            .entry(&w.nodes[&i].kernel)
            .or_insert((false, false, 0.));
        if w.state.events[a.eid].kind == Kind::Compute {
            let d = &w.details[&i];
            entry.0 |= d.units != "vector";
            entry.1 |= d.units.contains("vector");
            entry.2 += d.ideal as f64 * a.count as f64;
        }
    }
    let mut groups = IndexMap::new();
    let h = w.hw;
    let mut total = Operation::default();
    for r in &t.summary.rows {
        let Some(&(matrix, vector, ideal)) = stats.get(&r.kernel) else {
            continue;
        };
        let key = if r.group.is_empty() {
            format!("{}:{}:{}", r.read_bytes, r.write_bytes, r.span)
        } else {
            r.group.clone()
        };
        let a = groups.entry(key).or_insert_with(|| Operation {
            matrix,
            vector,
            ..Default::default()
        });
        if !r.group.is_empty() || a.names.is_empty() {
            a.names.push(r.kernel.clone())
        }
        let bytes = r.read_bytes + r.write_bytes;
        let power = w.measurements.get(&r.group).map_or(0., |m| m.power);
        for x in [a, &mut total] {
            x.cycles += r.span;
            x.bytes += bytes;
            x.count += 1;
            x.power += power * r.span as f64;
            x.ideal += if vector || matrix {
                ideal
            } else {
                bytes as f64 / (h.bandwidth / h.frequency)
            };
            x.energy += r.dram_energy_pj;
            x.requests += r.dram_requests;
            x.hits += r.dram_row_hits;
        }
    }
    let ws = wb.add_worksheet().set_name("Operation Summary")?;
    let cell = Format::new().set_border(FormatBorder::Thin);
    let center = cell.clone().set_align(FormatAlign::Center);
    let bold = center.clone().set_bold();
    let f2 = cell.clone().set_num_format("0.00");
    let f3 = cell.clone().set_num_format("0.000");
    let tb = cell.clone().set_bold().set_border_top(FormatBorder::Medium);
    let t2 = tb.clone().set_num_format("0.00");
    for (j, h) in [
        "Kernel",
        "Active Units",
        "Count",
        "Latency (us)",
        "DRAM Traffic (MB)",
        "Util.",
        "Power (W)",
        "Compute Energy (mJ)",
        "DRAM Energy (mJ)",
        "Energy (mJ)",
    ]
    .iter()
    .enumerate()
    {
        ws.write_with_format(0, j as u16, *h, &bold)?;
        ws.set_column_width(
            j as u16,
            match j {
                0 => 30,
                1 => 14,
                _ => 17,
            },
        )?;
    }
    ws.set_freeze_panes(1, 0)?;
    if w.dram.is_some() {
        for (j, text) in [(10, "DRAM Power (W)"), (11, "Row-hit rate")] {
            ws.write_with_format(0, j, text, &bold)?
                .set_column_width(j, 17)?;
        }
    }
    let jpb = h.dram_energy_per_bit * 8. * 1e-12;
    let energy = float_text(jpb);
    for (i, (key, x)) in groups.iter().enumerate() {
        let r = i as u32 + 1;
        let j = r + 1;
        let mut name = x.names[..4.min(x.names.len())].join(", ");
        if x.names.len() > 4 {
            name += &format!(" (+{} more)", x.names.len() - 4)
        }
        let units = match (x.matrix, x.vector) {
            (true, true) => "MU,VU",
            (true, false) => "MU",
            (false, true) => "VU",
            _ => "DMA",
        };
        let cycles = x.cycles as f64;
        let power = x.power / cycles.max(1.);
        ws.write_with_format(r, 0, name, &cell)?
            .write_with_format(r, 1, units, &center)?
            .write_with_format(r, 2, x.count as f64, &center)?
            .write_with_format(r, 3, cycles / h.frequency / 1000., &f2)?
            .write_with_format(r, 4, x.bytes as f64 / 1e6, &f3)?
            .write_with_format(r, 5, x.ideal / cycles.max(1.), &f2)?;
        let formula = |s: String, v: f64| Formula::new(s).set_result(float_text(v));
        if let Some(idx) = t.forms.get_index_of(key) {
            ws.write_formula_with_format(
                r,
                6,
                formula(format!("='Calibration'!$P${}", idx + 2), power),
                &f3,
            )?;
        } else {
            ws.write_blank(r, 6, &f3)?;
        }
        let ce = power * cycles / h.frequency * 1e-6;
        ws.write_formula_with_format(r, 7, formula(format!("=D{j}/1000000*G{j}*1000"), ce), &f2)?;
        let de = if w.dram.is_some() {
            let standby = (t.summary.refresh_pj + t.summary.background_pj)
                / t.summary.total_latency.max(1) as f64;
            let pj = x.energy + standby * cycles;
            ws.write_with_format(r, 8, pj * 1e-9, &f2)?
                .write_with_format(r, 10, pj / cycles.max(1.) * h.frequency * 1e-3, &f3)?
                .write_with_format(r, 11, x.hits as f64 / x.requests.max(1) as f64, &f3)?;
            pj * 1e-9
        } else {
            let de = x.bytes as f64 * jpb * 1000.;
            ws.write_formula_with_format(
                r,
                8,
                formula(format!("=E{j}*1000000*{energy}*1000"), de),
                &f2,
            )?;
            de
        };
        ws.write_formula_with_format(r, 9, formula(format!("=H{j}+I{j}"), ce + de), &f2)?;
    }
    let r = groups.len() as u32 + 1;
    ws.write_with_format(
        r,
        0,
        format!("TOTAL ({} distinct operations)", groups.len()),
        &tb,
    )?
    .write_blank(r, 1, &tb)?
    .write_with_format(r, 2, total.count as f64, &tb)?
    .write_with_format(r, 3, total.cycles as f64 / h.frequency / 1000., &t2)?
    .write_with_format(r, 4, total.bytes as f64 / 1e6, &t2)?
    .write_with_format(
        r,
        5,
        total.ideal / t.summary.total_latency.max(1) as f64,
        &t2,
    )?
    .write_blank(r, 6, &tb)?;
    for col in 7..=9 {
        let l = (b'A' + col as u8) as char;
        ws.write_formula_with_format(r, col, Formula::new(format!("=SUM({l}2:{l}{r})")), &t2)?;
    }
    Ok(())
}

/// Where each step ends whose recorded times were not given.
fn predictions(wb: &mut Workbook, recorded: &Recorded) -> Result<()> {
    let ws = sheet(
        wb,
        "Prediction",
        &[
            "Kernel",
            "Step",
            "Predicted end",
            "Recorded end",
            "Error (%)",
        ],
        &[(0, 40), (2, 16), (3, 16)],
    )?;
    for (i, (kernel, end)) in recorded.predictions().iter().enumerate() {
        let step = end
            .step
            .map_or_else(|| "all".into(), |step| step.to_string());
        row!(
            ws,
            i as u32 + 1,
            kernel.as_str(),
            step,
            end.predicted as f64,
            end.recorded as f64,
            error(end.predicted as f64, end.recorded as f64)
        );
    }
    Ok(())
}

/// Each recorded event against the rules.
fn checks(wb: &mut Workbook, w: &Schedule, recorded: &Recorded) -> Result<()> {
    let ws = sheet(
        wb,
        "Recording",
        &[
            "Kernel",
            "Node",
            "Iter",
            "Event",
            "Waits for",
            "May come at",
            "Recorded",
            "Later by",
            "Verdict",
        ],
        &[(0, 40), (1, 28), (3, 30), (4, 28), (8, 38)],
    )?;
    for (i, check) in recorded.checks().iter().take(MOST_ROWS - 1).enumerate() {
        let n = &w.nodes[&(check.node as usize)];
        row!(
            ws,
            i as u32 + 1,
            n.kernel.as_str(),
            n.name.as_str(),
            format!("{:?}", check.path),
            check.what,
            recorded.name_of(check.reason),
            check.release as f64,
            check.time as f64,
            (check.time - check.release) as f64,
            check.told()
        );
    }
    Ok(())
}

pub(super) fn write(
    w: &Schedule,
    t: &Table,
    recorded: Option<&Recorded>,
    path: &Path,
) -> Result<()> {
    let mut wb = Workbook::new();
    summary(&mut wb, w, t, recorded)?;
    architecture(&mut wb, w.hw)?;
    operation_summary(&mut wb, w, t)?;
    kernels(&mut wb, t, recorded)?;
    operations(&mut wb, w, t, recorded)?;
    events(&mut wb, w, recorded)?;
    if let Some(recorded) = recorded {
        checks(&mut wb, w, recorded)?;
        if !recorded.predictions().is_empty() {
            predictions(&mut wb, recorded)?;
        }
    }
    calibration(&mut wb, w, t)?;
    wb.save(path)
}
