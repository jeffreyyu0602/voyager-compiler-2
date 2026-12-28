//! Which of several options wins (rules 5.1 and 5.3).
use crate::codegen::plan::Cost;

/// What decides between options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// The least sum of traffic and time (5.1).
    Price,
    /// The first that runs and moves no more DRAM than leaving things as they are (5.3).
    First,
}

/// The place of the best of these costs, of equal ones the first (`Cost::compare`). None if
/// none of the options can run.
pub fn choose(options: &[Option<Cost>], bytes_a_cycle: f64) -> Option<usize> {
    let runs = options.iter().enumerate();
    let runs = runs.filter_map(|(nth, cost)| Some((nth, (*cost)?)));
    let best = runs.min_by(|(_, cost), (_, other)| cost.compare(other, bytes_a_cycle));
    best.map(|(nth, _)| nth)
}
