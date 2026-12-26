//! Stream Perfetto slices in event order, with separate tracks for overlapping matrix fills and tails.
use super::*;
use std::{
    fs::File,
    io::{self, BufWriter, Write},
};
const TRACK: [usize; 6] = [0, 4, 5, 1, 2, 3];
/// Stores lie beside loads.
const STORES: usize = 6;

pub(super) fn write(w: &Schedule, path: &Path) -> io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(br#"{"traceEvents": ["#)?;
    let mut sep = "";
    // Node names are identifiers, so no string here needs escaping.
    let mut emit = |event: std::fmt::Arguments| -> io::Result<()> {
        write!(file, "{sep}{{{event}}}")?;
        sep = ", ";
        Ok(())
    };
    let mut tracks = [
        "Matrix",
        "Vector",
        "DRAM loads",
        "Control",
        "MVM",
        "SpMM",
        "DRAM stores",
    ]
    .map(String::from)
    .to_vec();
    let mut stacked = Vec::new();
    let events = &w.state.events;
    for (lane, &tid) in TRACK[..3].iter().enumerate() {
        for kind in ["fill", "tail"] {
            let mut rows = Vec::new();
            for (eid, e) in events.iter().enumerate() {
                if e.kind != Kind::Compute || e.lane != lane {
                    continue;
                }
                let (start, end) = if kind == "fill" {
                    (e.ready, e.ready + e.fill)
                } else {
                    (e.end, e.done)
                };
                if end > start {
                    rows.push((start, end, eid))
                }
            }
            rows.sort_by_key(|r| r.0);
            let first = tracks.len();
            let mut available = vec![];
            for (start, end, eid) in rows {
                let slot = available
                    .iter()
                    .position(|&free| free <= start)
                    .unwrap_or_else(|| {
                        let slot = available.len();
                        let suffix = if slot > 0 {
                            format!(" {}", slot + 1)
                        } else {
                            String::new()
                        };
                        tracks.push(format!("{} {kind}{suffix}", tracks[tid]));
                        available.push(0);
                        slot
                    });
                available[slot] = end;
                let mut part = |label, a, b| {
                    if b > a {
                        stacked.push((eid, first + slot, label, a, b))
                    }
                };
                if kind == "fill" {
                    part("fill", start, end)
                } else {
                    let skew = start + events[eid].skew;
                    part("skew", start, skew);
                    part("drain", skew, end)
                }
            }
        }
    }
    for (tid, name) in tracks.iter().enumerate() {
        emit(format_args!(
            r#""name": "thread_name", "ph": "M", "pid": 0, "tid": {tid}, "args": {{"name": "{name}"}}"#
        ))?;
    }
    let mut slice = |eid: usize, tid: usize, part: &str, ts: i64, end: i64| {
        let r = &events[eid];
        let Entry { name, kernel, .. } = &w.nodes[&(r.node as usize)];
        let kind = r.label();
        let hold = if r.stalled.0 >= 0 {
            let (from, to) = r.stalled;
            format!(
                r#""hold_from": {from}, "hold_to": {to}, "hold_cycles": {}"#,
                to - from
            )
        } else {
            r#""hold_from": null, "hold_to": null, "hold_cycles": null"#.into()
        };
        let matrix = if r.kind == Kind::Riding {
            let m = &events[eid - 1];
            format!(
                r#", "matrix_eid": {}, "matrix_ready": {}, "matrix_start": {}, "matrix_end": {}, "matrix_done": {}"#,
                eid - 1,
                m.ready,
                m.start,
                m.end,
                m.done
            )
        } else {
            String::new()
        };
        let reason = r.reason.map_or_else(
            || "null".into(),
            |reason| format!(r#""{}""#, w.name_of(reason)),
        );
        emit(format_args!(
            r#""name": "{name} {} {part}", "cat": "{kind}", "ph": "X", "ts": {ts}, "dur": {}, "pid": 0, "tid": {tid}, "args": {{"eid": {eid}, "kind": "{kind}", "kernel": "{kernel}", "bytes": {}, "is_read": {}, "iteration": {:?}, "ready": {}, "start": {}, "end": {}, "done": {}, "rides": {}, "compute_start": {}, "fill": {}, "skew": {}, "waited_for": {reason}, {hold}, "phase": "{part}"{matrix}}}"#,
            r.iteration(),
            (end - ts).max(0),
            r.bytes,
            r.kind == Kind::Load,
            r.path,
            r.ready,
            r.start,
            r.end,
            r.done,
            r.kind == Kind::Riding,
            r.compute_start,
            r.fill,
            r.skew,
        ))
    };
    for (id, e) in events.iter().enumerate() {
        let tid = match e.kind {
            Kind::Store => STORES,
            _ => TRACK[e.lane],
        };
        if e.kind == Kind::Riding {
            if e.compute_start > e.start {
                slice(id, tid, "riding wait", e.start, e.compute_start)?
            }
            slice(id, tid, "riding", e.compute_start, e.end)?;
        } else {
            slice(
                id,
                tid,
                if e.kind == Kind::Compute && e.lane < 3 {
                    "steady"
                } else {
                    e.label()
                },
                e.start,
                e.end,
            )?
        }
    }
    for (id, tid, part, start, end) in stacked {
        slice(id, tid, part, start, end)?
    }
    for s in &w.state.skips {
        let kernel = &w.nodes[&s.node].kernel;
        emit(format_args!(
            r#""name": "{kernel} x{} periods folded", "cat": "fold", "ph": "X", "ts": {}, "dur": {}, "pid": 0, "tid": 3, "args": {{"kernel": "{kernel}", "first_step": {}, "iterations": {}, "period": {}, "repeats": {}, "cycles_per_period": {}}}"#,
            s.repeats,
            s.start,
            s.repeats as i64 * s.shift,
            s.first,
            s.period * s.repeats,
            s.period,
            s.repeats,
            s.shift,
        ))?;
    }
    file.write_all(br#"], "displayTimeUnit": "ns"}"#)?;
    file.flush()
}
