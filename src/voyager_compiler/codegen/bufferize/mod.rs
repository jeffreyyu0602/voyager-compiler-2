//! Bufferization: a module of tensors becomes one of buffers, in which every
//! kernel is the loop nest its plan asks for.
//!
//! * `places`: decides in which buffer each tensor of the function lies. `walk`
//!   tells whether a place is right, `parts` which part of a tensor an op means.
//! * `function`: writes the function.
//! * `kernel`, `dispatch`: the nest of a kernel.
//! * `attention`: the nest of a flash attention.
//! * `sparse`: what the nest of one with a sparse matrix has beside.
//! * `create`: short functions that make one operation each.
//! * `cleanup`: equal operations merged, dead ones erased.
use super::ir::check::{check, Stage};
use super::ir::module::{Arg, Error, Module, OpId, Result, ValueId};
use super::ir::ops::{self, Target};
use super::plan::{self, Mapping, Plan, Price, Units};
use attention::Attention;
use function::Writer;
use places::Places;
use std::collections::HashMap;

pub mod attention;
pub mod cleanup;
mod create;
mod dispatch;
mod function;
mod kernel;
mod parts;
mod places;
mod sparse;
mod walk;

/// The ops that a unit or the CPU runs on operands stored in any order of their
/// dims, and that so read and write a view of the buffer. Any other op that is
/// given a permuted tensor is given its elements moved.
const TAKE_ANY_ORDER: [Target; 11] = [
    ops::LINEAR,
    ops::MATMUL,
    ops::CONV2D,
    ops::LINEAR_MX,
    ops::MATMUL_MX,
    ops::CONV2D_MX,
    ops::SPMM_CSR,
    ops::MAX_POOL2D,
    ops::AVG_POOL2D,
    ops::ADAPTIVE_AVG_POOL2D,
    ops::ADAPTIVE_AVG_POOL2D_,
];

/// The dtype in which PyTorch holds a value, by the value's name, where it is
/// not the one the chip stores.
pub type Dtypes = HashMap<String, String>;

/// Of each buffer that shares banks: its group, whose buffers share theirs, and its
/// place among them. By the name of the buffer.
pub type Banks = HashMap<String, (i64, i64)>;

/// The units that run each dispatch, by its name.
pub type DispatchUnits = HashMap<String, Units>;

/// What is known of a module of buffers and is no argument of its operations, by
/// the names it has. Bufferization fills it, and nothing changes it after. `units`
/// and `banks` decide how the program comes out; the others serve the estimator and
/// the check of the numbers. A pass is given only the table it needs.
#[derive(Default)]
pub struct Metadata {
    pub dtypes: Dtypes,
    /// What memory planning follows: the planner chose and priced it.
    pub banks: Banks,
    /// What sync orders: which unit reads and writes what.
    pub units: DispatchUnits,
    pub runs: HashMap<String, Run>,
    /// Of a copy that moves the entries of a sparse matrix: the share of the
    /// tile they are expected to fill.
    pub filled: HashMap<String, f64>,
    /// By the name of a value of the module of tensors, that of the buffer it
    /// lies in or of its number.
    pub stands: HashMap<String, String>,
}

/// What reports say of a dispatch.
#[derive(Clone)]
pub struct Run {
    pub price: Price,
    /// The most slots a buffer of its kernel has.
    pub slots: i64,
    /// The elements of a tile and the steps, by the loops a tile may cut.
    pub tile: Vec<i64>,
    pub grid: Vec<i64>,
}

/// How each kernel of a module runs.
pub type Kernels = HashMap<OpId, Kernel>;
pub enum Kernel {
    Nest(Planned),
    Attention(Attention),
}

/// A kernel's plan, and what it names in the kernel's region.
pub struct Planned {
    pub plan: Plan,
    /// The values the region reads from outside, by the numbers the plan gives
    /// them. None for a run of another one, which its loads name.
    pub inputs: Vec<Option<ValueId>>,
    pub ops: HashMap<plan::OpId, OpId>,
    pub values: HashMap<plan::ValueId, ValueId>,
    /// The axes a tile may cut.
    pub axes: Vec<usize>,
}

/// The elements of a tile along the axes it may cut, and the steps.
pub fn tile_and_grid(plan: &Plan, axes: &[usize]) -> (Vec<i64>, Vec<i64>) {
    let tile = axes.iter().map(|&axis| plan.tile[axis]);
    let grid = axes.iter().map(|&axis| plan.count(plan.loops_of(axis)));
    (tile.collect(), grid.collect())
}

/// What only the backend knows of a dispatch.
pub struct Hooks {
    /// How the array runs a tile: the `mapping` of a `voyager.dispatch`.
    pub mapping: fn(&Mapping) -> Arg,
}

/// The module with loops and buffers, and its metadata.
pub fn bufferize(
    module: &Module,
    dtypes: &Dtypes,
    kernels: &Kernels,
    hooks: &Hooks,
) -> Result<(Module, Metadata)> {
    let function = module[module[module.body].operations[0]].regions[0];
    let mut writer = Writer {
        from: module,
        held: dtypes,
        kernels,
        hooks,
        places: Places::decide(module, dtypes, kernels, function)?,
        to: Module::default(),
        metadata: Metadata::default(),
        stands: HashMap::new(),
        slices: HashMap::new(),
        tables: HashMap::new(),
    };
    writer.write_function()?;
    let Writer {
        mut to,
        mut metadata,
        stands,
        ..
    } = writer;
    let merged = cleanup::clean(&mut to)?;
    for (old, new) in stands {
        if let Arg::Value(new) = new {
            let new = *merged.get(&new).unwrap_or(&new);
            // A part that nobody reads is gone.
            if to.has(new) {
                metadata
                    .stands
                    .insert(module[old].name.clone(), to[new].name.clone());
            }
        }
    }
    check(&to, Stage::Bufferized)?;
    Ok((to, metadata))
}

fn under(name: &str, why: Error) -> Error {
    Error(format!("{name}: {}", why.0))
}
