//! The planner: takes one kernel and gives its best plan, or the reasons why it
//! has none. Its rules are in `planner/README.md`.
//!
//! | Module | Step |
//! |---|---|
//! | `matrix` | the unit of the matrix op, its tiles and their splits |
//! | `units`, `passes` | the ops go into trips through the units, values between passes into buffers |
//! | `bound` | the fewest cycles that a tile can take |
//! | `search` | every tile is planned and priced, the best wins |
//! | `attention` | a flash attention: its tile, its GEMMs, and the count of its nest |
use super::hardware::Hardware;
use crate::codegen::backend::Rows;
use crate::codegen::bufferize::Dtypes;
use crate::codegen::ir::module::{Module, OpId, ValueId};
use crate::codegen::ir::views::Move;
use crate::codegen::memory::Widths;
use crate::codegen::plan::Stretch;
use crate::codegen::planning::edges::{self, Edits};
use crate::codegen::planning::planned::{self, Found};
use matrix::Kernel;
use search::Search;

pub mod attention;
mod bound;
pub mod matrix;
mod passes;
mod search;
pub mod units;

#[derive(Default)]
pub struct Options {
    /// How many bytes of DRAM traffic a cycle is worth when plans are compared
    /// (`Cost::compare`); with 0 the one with the least traffic wins.
    pub bytes_a_cycle: f64,
    /// The elements of a tile by loop, to plan this one alone; of a flash attention
    /// the rows and the keys.
    pub tile: Option<Vec<i64>>,
    /// What is known of the outliers that the kernel sets aside or adds.
    pub outliers: Option<Outliers>,
    /// Whether the mask of a causal attention holds bits.
    pub bool_mask: bool,
    /// By result, how many elements lie together where it is stored; None: all.
    pub longest_runs: Vec<Option<Stretch>>,
    /// The same by argument of the function that the kernel is in.
    pub input_runs: Vec<Option<Stretch>>,
    /// By result, and by argument, the table of where its blocks of rows start, if it is such.
    pub result_tables: Vec<Option<Rows>>,
    pub input_tables: Vec<Option<Rows>>,
    /// What is known of the attentions of the program.
    pub known: attention::UnitCycles,
}

/// The sparse matrix that a quantize packs in blocks and matrix ops read.
#[derive(Clone, Copy)]
pub struct Outliers {
    /// The share of all elements that are expected to be outliers.
    pub rate: f64,
    /// The rows and the elements of the reduction in a block, as the quantize packs them,
    /// or, for the quantize, in the tile of a matrix op that reads them. None if the other
    /// kernel has no plan yet.
    pub block: Option<(i64, i64)>,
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
    let mut region = module[module[op].regions[0]].operations.iter();
    let attention = region.find(|&&op| attention::TARGETS.contains(&module[op].target));
    if let Some(&attention) = attention {
        let (module, dtypes) = (module.clone(), dtypes.clone());
        return attention::plan(module, dtypes, widths, hardware, options, [op, attention]);
    }
    let with = |repeats_ahead| {
        let edits = Edits {
            cuts_cats: true,
            repeats_ahead,
        };
        planned::plan(module, dtypes, widths, hardware, op, edits, |mut read| {
            read.longest_runs.clone_from(&options.longest_runs);
            read.input_runs = input_runs(read.module, op, &read.inputs, options);
            read.result_tables.clone_from(&options.result_tables);
            read.input_tables = input_tables(read.module, op, &read.inputs, options);
            let kernel = Kernel::new(read, hardware, options.outliers)?;
            let mut search = Search::new(&kernel, hardware, options.bytes_a_cycle)?;
            search.run(options.tile.as_deref());
            let refused = std::mem::take(&mut search.refused).into_iter().collect();
            Ok((search.best.winner(), refused))
        })
    };
    let first = with(true);
    if !edges::repeats_computed(module, op, hardware).unwrap_or(false) {
        return first;
    }
    // Only the price tells whether the op computes each element once or several times.
    let second = with(false);
    let is_better = match (&first.0, &second.0) {
        (Some(first), Some(second)) => second
            .cost
            .compare(&first.cost, options.bytes_a_cycle)
            .is_lt(),
        (None, second) => second.is_some(),
        _ => false,
    };
    match is_better {
        true => second,
        false => first,
    }
}

/// By input of a kernel, the table of where its blocks of rows start, if it is such.
fn input_tables(
    module: &Module,
    kernel: OpId,
    inputs: &[ValueId],
    options: &Options,
) -> Vec<Option<Rows>> {
    let arguments = &module[module[kernel].parent].arguments;
    let table_of = |&input: &ValueId| {
        let value = ahead_of_views(module, input);
        let at = arguments.iter().position(|&argument| argument == value)?;
        let rows = options.input_tables.get(at).cloned().flatten()?;
        let is_kept = module
            .shape(input)
            .starts_with(&module.shape(value)[..rows.dims]);
        is_kept.then_some(rows)
    };
    inputs.iter().map(table_of).collect()
}

/// By input of a kernel, how it lies in DRAM; None: in one piece.
fn input_runs(
    module: &Module,
    kernel: OpId,
    inputs: &[ValueId],
    options: &Options,
) -> Vec<Option<Stretch>> {
    let arguments = &module[module[kernel].parent].arguments;
    let run_of = |&input: &ValueId| {
        let value = ahead_of_views(module, input);
        let at = arguments.iter().position(|&argument| argument == value)?;
        options.input_runs.get(at).copied().flatten()
    };
    inputs.iter().map(run_of).collect()
}

/// The value that an input of a kernel is, or is a view of.
fn ahead_of_views(module: &Module, mut value: ValueId) -> ValueId {
    while let Some(op) = module.maker(value) {
        let is_view = matches!(module.move_of(&module[op]), Ok(Some(Move::View)));
        let Some(&of) = module[op].all_input_values().first().filter(|_| is_view) else {
            break;
        };
        value = of;
    }
    value
}
