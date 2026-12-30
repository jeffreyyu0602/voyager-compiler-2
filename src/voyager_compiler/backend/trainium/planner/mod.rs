//! The planner: takes one kernel and gives its best plan, or the reasons why it has none.
//! Its rules are in `planner/README.md`.
//!
//! | Module | Step |
//! |---|---|
//! | `codegen/planning/` | moves go to the edges, what each op reads, the loops, every tile |
//! | `passes` | each op becomes a pass, or rides a matrix op |
//! | `attention` | a flash attention: its tile, room and copies |
//! | `blocks` | the experts of a layer: the matrix op of one block |
//! | `layouts` | how each tile lies on the partitions |
//! | `bound` | the least that a tile can cost |
//! | `room` | slots, on-chip memory and PSUM |
use super::cost;
use super::dialect::targets;
use super::hardware::Hardware;
use super::instructions;
use crate::codegen::axes::Tiled;
use crate::codegen::bufferize::Dtypes;
use crate::codegen::ir::module::Module;
use crate::codegen::ir::ops;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{Plan, MAX_LOOPS};
use crate::codegen::planning::edges::Edits;
use crate::codegen::planning::kernel::Kernel;
use crate::codegen::planning::planned::{self, Found, PlannedKernel, Refused};
use crate::codegen::planning::refusal::Refusal;
use crate::codegen::planning::tiles::{orders, tiles, Best, Candidate, Candidates};
use bound::Bound;
use std::collections::{BTreeMap, HashMap};

pub mod attention;
mod blocks;
mod bound;
mod layouts;
mod passes;
mod room;
mod units;

pub use passes::MAPS;
pub use room::{free_banks, own_tiles, padded_row};
pub use units::is_turned;

pub struct Options {
    /// How many bytes of DRAM traffic a cycle is worth when plans are compared
    /// (`Cost::compare`).
    pub bytes_a_cycle: f64,
    /// The elements of a tile by loop, to plan this one alone.
    pub tile: Option<Vec<i64>>,
}

/// The best plan of the one kernel in `module`, or of the one of this name.
pub fn plan(
    module: &Module,
    dtypes: &Dtypes,
    widths: &Widths,
    hardware: &Hardware,
    options: &Options,
) -> Found {
    let op = match planned::find(module) {
        Ok(op) => op,
        Err(refusal) => return planned::refused(refusal),
    };
    let body = &module[module[op].regions[0]].operations;
    let find = |target| body.iter().copied().find(|&op| module[op].target == target);
    if let Some(own) = find(targets().block_gemm) {
        return blocks::plan(module, dtypes, widths, hardware, options, [op, own]);
    }
    let backward = find(ops::ATTENTION_BACKWARD);
    let attention = find(targets().sdpa).or_else(|| find(targets().sdpa_forward));
    if let Some(own) = backward.or(attention) {
        let found = match backward {
            Some(own) => attention::backward::plan(module, widths, hardware, options, own),
            None => attention::plan(module, widths, hardware, options, own),
        };
        let planned = |(nest, cost)| PlannedKernel {
            module: module.clone(),
            dtypes: dtypes.clone(),
            made_for: HashMap::new(),
            kernel: op,
            nest,
            cost,
        };
        return match found {
            Ok((best, refused)) => (best.map(planned), refused),
            Err(refusal) => planned::refused(refusal),
        };
    }
    let plan = |cuts_cats| {
        let search = |kernel: Kernel<'_>| search(kernel, hardware, options);
        let edits = Edits {
            cuts_cats,
            repeats_ahead: true,
        };
        planned::plan(module, dtypes, widths, hardware, op, edits, search)
    };
    // A cat is joined in one buffer; only if that is refused, what is computed from it is
    // computed piece by piece.
    let (joined, mut refused) = plan(false);
    if joined.is_some() || find(ops::CAT).is_none() {
        return (joined, refused);
    }
    let (pieces, others) = plan(true);
    refused.extend(others);
    (pieces, refused)
}

/// The best plan with two slots for each tile that is copied more than once; if no tile fits so,
/// with one.
fn search(
    mut kernel: Kernel<'_>,
    hardware: &Hardware,
    options: &Options,
) -> Result<(Option<Plan>, Refused), Refusal> {
    passes::put_matrix_op_last(&mut kernel);
    units::hold_loops(&mut kernel, hardware)?;
    let (best, refused) = search_with(&kernel, hardware, options, 2)?;
    let no_room = Refusal::limit(room::NO_ROOM);
    if best.is_some() || refused.iter().all(|(why, _)| *why != no_room) {
        return Ok((best, refused));
    }
    search_with(&kernel, hardware, options, 1)
}

/// Prices every tile that fits with so many slots, with every order of its loops, and cut over
/// the partitions as well as in rows where it can be.
fn search_with(
    kernel: &Kernel<'_>,
    hardware: &Hardware,
    options: &Options,
    slots: i64,
) -> Result<(Option<Plan>, Refused), Refusal> {
    let mut best = Best::new(options.bytes_a_cycle);
    let mut refused: BTreeMap<Refusal, usize> = BTreeMap::new();
    let bound = Bound::new(kernel)?;
    let mut candidates = vec![];
    let batch = kernel
        .matrix_op
        .as_ref()
        .map_or(0, |matrix_op| matrix_op.batch);
    for tile in tiles(kernel, options.tile.as_deref())? {
        if kernel.sizes(&tile)[..batch].iter().any(|&size| size > 1) {
            // The elements of a batch step one by one.
            continue;
        }
        let axes = kernel.axes.axes.iter().zip(&tile);
        if axes.filter(|(axis, &size)| size < axis.length).count() > MAX_LOOPS {
            let refusal = Refusal::unbuilt("a tile that more loops cut than a nest has");
            *refused.entry(refusal).or_default() += 1;
            continue;
        }
        let step = bound.step(kernel, &tile, hardware);
        for order in orders(kernel, &tile) {
            let order = order.all();
            candidates.push(Candidate {
                least: bound.least(kernel, hardware, &step, &tile, &order),
                place: candidates.len(),
                tile: tile.clone(),
                order,
            });
        }
    }
    let mut plan = Plan::default();
    let mut candidates = Candidates::new(candidates, &best);
    while let Some(candidate) = candidates.next(&best) {
        let tiled = Tiled::new(&kernel.axes, &candidate.tile, &candidate.order);
        let ways: &[bool] = match layouts::can_be_cut(kernel, &tiled) {
            true => &[true, false],
            false => &[false],
        };
        for (way, &cuts) in ways.iter().enumerate() {
            let place = 2 * candidate.place + way;
            match fill(kernel, hardware, &tiled, cuts, slots, &mut plan) {
                Ok(()) if plan.cost.cycles <= best.limit(place, plan.cost.dram_bytes) => {
                    best.add(place, &plan);
                }
                Ok(()) => {}
                Err(refusal) => *refused.entry(refusal).or_default() += 1,
            }
        }
    }
    Ok((best.winner(), refused.into_iter().collect()))
}

/// Makes and prices the plan of one tile. `cuts`: each partition has an even part of it, if
/// all that reads it can.
fn fill(
    kernel: &Kernel<'_>,
    hardware: &Hardware,
    tiled: &Tiled<'_>,
    cuts: bool,
    slots: i64,
    plan: &mut Plan,
) -> Result<(), Refusal> {
    let readings = passes::fill(kernel, hardware, tiled, plan)?;
    room::give_slots(plan, slots)?;
    layouts::settle(kernel, plan, &readings, cuts, hardware)?;
    let works = plan.order.iter().map(|&pass| {
        let pass = &plan.passes[pass];
        instructions::of(kernel, plan, pass, hardware)
    });
    let works = works.collect::<Result<Vec<_>, _>>()?;
    for (&pass, work) in plan.order.iter().zip(&works) {
        plan.passes[pass].units = work.units();
    }
    room::write_over(kernel, plan, &readings)?;
    let banks = room::fit(plan, &works, hardware)?;
    plan.cost = cost::price(kernel, plan, &works, banks, hardware)?;
    Ok(())
}
