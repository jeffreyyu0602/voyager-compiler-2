//! Read a calibration workbook once. A price applies only to the
//! matching build key, first-use slot, operand shapes and mapping.
use super::*;
use crate::estimator::dispatch::Detail;
use calamine::{open_workbook_auto, Data, DataType, Reader};

#[derive(Default)]
pub struct Measured {
    pub n1: f64,
    pub t1: f64,
    pub n2: f64,
    pub t2: f64,
    pub power: f64,
    launch: i64,
}
pub const OP: &[&str] = &[
    "Key",
    "Kernel",
    "Slot",
    "Op",
    "Unit",
    "Passes",
    "Measured cycles",
    "Samples",
    "Method",
    "Source",
    "Shapes",
    "Tiling",
    "Launch cycles",
];
pub const PASS: &[&str] = &[
    "Key",
    "Kernel",
    "Slot",
    "Op",
    "Compute span",
    "Cold fill",
    "Tail",
    "Passes",
    "Source",
    "Shapes",
    "Tiling",
];
/// The columns of both that hold numbers, besides the slot. A row with text in
/// one is skipped.
const NUMBERS: &[&str] = &[
    "Passes",
    "Measured cycles",
    "Samples",
    "Launch cycles",
    "Compute span",
    "Cold fill",
    "Tail",
];
type Rows = IndexMap<(String, usize), Vec<Data>>;
#[derive(Default)]
pub struct Calibration {
    pub groups: HashMap<String, Measured>,
    pub ops: Rows,
    pub passes: Rows,
    launches: HashMap<String, i64>,
    /// The rows that priced no op of this program, each with a warning.
    pub mismatches: IndexMap<(String, usize), String>,
}

impl Calibration {
    pub fn read(path: Option<&Path>) -> Result<Self, String> {
        let mut c = Self::default();
        let Some(path) = path else { return Ok(c) };
        let mut wb = open_workbook_auto(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut found = false;
        for name in ["Calibration", "Op calibration", "Pass calibration"] {
            if !wb.sheet_names().iter().any(|s| s == name) {
                continue;
            }
            found = true;
            let table = wb.worksheet_range(name).map_err(|e| e.to_string())?;
            let mut rows = table.rows();
            let Some(headers) = rows.next() else { continue };
            for row in rows {
                let get = |key: &str| {
                    headers
                        .iter()
                        .position(|h| h == key)
                        .and_then(|i| row.get(i))
                        .unwrap_or(&Data::Empty)
                };
                let key = get("Key").to_string();
                let read = |header: &str| match get(header) {
                    Data::Empty => Ok(0.),
                    cell => cell
                        .as_f64()
                        .ok_or_else(|| format!("{name}: {header} of {key} is no number: {cell}")),
                };
                if key.is_empty() {
                    continue;
                }
                if name == "Calibration" {
                    if get("T1").is_empty() && get("Power (W)").is_empty() {
                        continue;
                    }
                    let (n1, t1) = (read("N1")?, read("T1")?);
                    let (n2, t2) = (read("N2")?, read("T2")?);
                    let launch = if n1 != 0.
                        && !get("T1").is_empty()
                        && !get("T2").is_empty()
                        && !get("N2").is_empty()
                        && n2 != n1
                    {
                        (t1 - n1 * ((t2 - t1) / (n2 - n1)))
                            .round_ties_even()
                            .max(0.) as i64
                    } else {
                        0
                    };
                    c.groups.insert(
                        key.clone(),
                        Measured {
                            n1,
                            t1,
                            n2,
                            t2,
                            launch,
                            power: read("Power (W)")?,
                        },
                    );
                    continue;
                }
                let Some(slot) = get("Slot").as_i64().and_then(|n| usize::try_from(n).ok()) else {
                    continue;
                };
                let pass = name == "Pass calibration";
                let headers = if pass { PASS } else { OP };
                if NUMBERS.iter().any(|header| read(header).is_err()) {
                    continue;
                }
                let num = |header: &str| read(header).unwrap_or(0.);
                let mut values: Vec<_> = headers.iter().map(|h| get(h).clone()).collect();
                if pass {
                    for i in 4..=6 {
                        values[i] = Data::Int(num(headers[i]).round_ties_even().max(0.) as i64)
                    }
                    if values[4].as_i64() == Some(0) {
                        continue;
                    }
                    c.passes.insert((key.clone(), slot), values);
                } else if num("Measured cycles") > 0. {
                    values[12] = Data::Int(num("Launch cycles").round_ties_even().max(0.) as i64);
                    c.ops.insert((key.clone(), slot), values);
                }
            }
        }
        if !found {
            return Err(format!("{} contains no calibration sheet", path.display()));
        }
        for ((key, _), row) in &c.ops {
            *c.launches.entry(key.clone()).or_default() += row[12].as_i64().unwrap_or(0)
        }
        Ok(c)
    }
    pub fn launch(&self, group: Option<&Group>) -> i64 {
        let Some(key) = group.map(|g| &g.key) else {
            return 0;
        };
        self.launches
            .get(key)
            .copied()
            .or_else(|| self.groups.get(key).map(|m| m.launch))
            .unwrap_or(0)
    }
    pub fn apply(&mut self, detail: &mut Detail, group: Option<&Group>) -> Option<[i64; 3]> {
        if self.passes.is_empty() && self.ops.is_empty() {
            return None;
        }
        let slot = detail.slot;
        let key = (group?.key.clone(), slot);
        let shapes = format!("{} | {} | {}", detail.input, detail.weight, detail.output);
        for (rows, shape) in [(&self.passes, 9), (&self.ops, 10)] {
            let Some(r) = rows.get(&key) else { continue };
            if (!r[shape].is_empty() && r[shape].to_string() != shapes)
                || r[shape + 1].to_string() != detail.tiling
            {
                let warning = format!(
                    "Calibration row {} slot {slot} ({}) was measured at {} [{}]; this compile has {shapes} [{}], so the row does not price the op",
                    key.0, r[3], r[shape], r[shape + 1], detail.tiling
                );
                self.mismatches.entry(key.clone()).or_insert(warning);
                continue;
            }
            if shape == 9 {
                detail.calibration = "per-pass";
                return Some([5, 4, 6].map(|i| r[i].as_i64().unwrap_or_default()));
            }
            let cycles = r[6].as_f64()?.round_ties_even().max(1.) as i64;
            detail.measured = Some(cycles);
            detail.calibration = "per-op";
            return Some([0, cycles, 0]);
        }
        None
    }
}
