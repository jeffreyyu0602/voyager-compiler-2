//! What was measured of whole kernels, from the `Calibration` sheet of a workbook:
//! the time of two numbers of steps, which give the steady state, and the power.
use super::*;
use calamine::{open_workbook_auto, Data, DataType, Reader};

const SHEET: &str = "Calibration";

pub struct Measured {
    pub n1: f64,
    pub t1: f64,
    pub n2: f64,
    pub t2: f64,
    pub power: f64,
}

/// By the key of a kernel.
pub type Measurements = HashMap<String, Measured>;

pub fn read(path: &Path) -> Result<Measurements, String> {
    let mut book = open_workbook_auto(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !book.sheet_names().iter().any(|name| name == SHEET) {
        return Err(format!("{} has no sheet {SHEET}", path.display()));
    }
    let table = book.worksheet_range(SHEET).map_err(|e| e.to_string())?;
    let mut rows = table.rows();
    let headers = rows.next().unwrap_or_default();
    let mut measurements = HashMap::new();
    for row in rows {
        let cell = |header: &str| {
            let column = headers.iter().position(|h| h == header);
            column.and_then(|i| row.get(i)).unwrap_or(&Data::Empty)
        };
        let key = cell("Key").to_string();
        let is_filled = ["T1", "Power (W)"].iter().any(|h| !cell(h).is_empty());
        if key.is_empty() || !is_filled {
            continue;
        }
        let number = |header: &str| match cell(header) {
            Data::Empty => Ok(0.),
            cell => cell
                .as_f64()
                .ok_or_else(|| format!("{SHEET}: {header} of {key} is no number: {cell}")),
        };
        let measured = Measured {
            n1: number("N1")?,
            t1: number("T1")?,
            n2: number("N2")?,
            t2: number("T2")?,
            power: number("Power (W)")?,
        };
        measurements.insert(key, measured);
    }
    Ok(measurements)
}
