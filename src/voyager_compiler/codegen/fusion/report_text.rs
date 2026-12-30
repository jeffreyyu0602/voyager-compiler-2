//! The kernels as text, for `kernels.txt` (rule 9.2).
use super::report::{HostCopies, KernelEntry};

/// Two tables, a line for each kernel and one for each of its passes, and what the host copies.
pub fn text(kernels: &[KernelEntry], copies: &HostCopies) -> String {
    let header = [
        "#",
        "kernel",
        "ops",
        "grid",
        "steps",
        "passes",
        "pred ms",
        "DRAM MB",
        "apart ms",
        "merged with next?",
    ];
    let mut rows = vec![header.map(String::from).to_vec()];
    let or_dash = |text: Option<String>| text.unwrap_or("-".into());
    for (nth, kernel) in kernels.iter().enumerate() {
        let grid: Vec<_> = kernel.plan.grid.iter().map(i64::to_string).collect();
        rows.push(vec![
            nth.to_string(),
            kernel.name.clone(),
            kernel.ops.len().to_string(),
            grid.join("x"),
            kernel.plan.steps.to_string(),
            kernel.plan.passes.len().to_string(),
            format!("{:.4}", kernel.pred_ms),
            format!("{:.3}", kernel.dram_mb),
            or_dash(kernel.apart_ms.map(|time| format!("{time:.4}"))),
            or_dash(kernel.merged_with_next.clone()),
        ]);
    }
    let header = ["#", "pass", "units", "runs when", "count", "ops"];
    let mut passes = vec![header.map(String::from).to_vec()];
    for (nth, kernel) in kernels.iter().enumerate() {
        for (place, pass) in kernel.plan.passes.iter().enumerate() {
            passes.push(vec![
                nth.to_string(),
                place.to_string(),
                pass.units.clone(),
                pass.runs_when.clone(),
                pass.count.to_string(),
                pass.ops.join(", "),
            ]);
        }
    }
    let (kernels, passes) = (table(&rows), table(&passes));
    let HostCopies {
        count,
        pred_ms,
        dram_mb,
    } = copies;
    let copies = format!("{count} copies, {pred_ms:.4} ms, {dram_mb:.3} MB");
    format!("KERNELS (program order)\n{kernels}\nPASSES\n{passes}\nHOST\n{copies}\n")
}

/// Rows with their columns below each other.
fn table(rows: &[Vec<String>]) -> String {
    let width = |column: usize| rows.iter().map(|row| row[column].chars().count()).max();
    let widths: Vec<_> = (0..rows[0].len()).map(|c| width(c).unwrap_or(0)).collect();
    let line = |row: &Vec<String>| {
        let cells = row.iter().zip(&widths);
        let cells: Vec<_> = cells
            .map(|(cell, &width)| format!("{cell:width$}"))
            .collect();
        cells.join("   ").trim_end().to_string() + "\n"
    };
    rows.iter().map(line).collect()
}
