//! What a target decides about kernels.
use crate::codegen::bufferize::Kernel;
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{Contents, Module, OpId, Type, ValueId};
use crate::codegen::ir::ops::Target;
use crate::codegen::plan::{Cost, Stretch};
use crate::codegen::planning::refusal::Refusal;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub trait Backend: Sync {
    /// Whether a unit computes an op as a kernel; else the CPU does (1.3, 1.4).
    fn has_unit(&self, program: &Module, dtypes: &Dtypes, op: OpId) -> Result<bool, Refusal>;

    /// Whether the CPU can run an op that a unit computes, if no kernel of it has a plan.
    fn cpu_has(&self, target: Target) -> bool {
        target.schema().out.is_some()
    }

    /// The ops that have to be in one kernel, since what goes between them cannot
    /// be stored or fetched (1.6).
    fn must_share(&self, program: &Module, dtypes: &Dtypes) -> Vec<Vec<OpId>>;

    /// Refuses a kernel by the kind of its ops (2.14, 2.16). `trial` has no other
    /// kernel.
    fn may_share(&self, trial: &Module, kernel: OpId) -> Result<(), Refusal>;

    /// Whether an op works along the last dim alone: a permute behind it is not done on its
    /// operand instead (6.1). A layer norm or an RMS norm always does.
    fn runs_along_last(&self, target: Target) -> bool;

    /// What a plan has to know of a constant that `op` reads, None if nothing.
    fn known_of(&self, program: &Module, op: OpId, value: ValueId) -> Option<Contents>;

    /// The best plan of the one kernel of `trial`, or why it has none.
    ///
    /// * `dtypes`: those PyTorch holds its values in.
    fn plan(
        &self,
        trial: &Module,
        dtypes: &Dtypes,
        options: &PlanOptions,
    ) -> Result<Planned, Refusal>;

    /// How many features of each linear come by turns in a stack whose parts are read
    /// together (2.5).
    fn block(&self) -> i64;

    /// How long the CPU computes an op, and whether a unit computes its kind, only not in this
    /// form: in another dtype, or a conv of other dims.
    fn on_host(&self, _program: &Module, _op: OpId) -> (i64, bool) {
        (0, false)
    }

    /// What the CPU takes for an op that moves elements. Of a cat, `computed` has
    /// the pieces that kernels compute, which can store them into their places.
    fn host_cost(&self, program: &Module, op: OpId, computed: &[ValueId]) -> Cost;
}

/// What a plan has to keep to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlanOptions {
    /// How many bytes of DRAM traffic a cycle is worth when plans are compared.
    pub bytes_a_cycle: f64,
    /// The elements of its tile by loop.
    pub tile: Option<Vec<i64>>,
    /// Of a kernel that packs or reads the outliers of a quantize.
    pub outliers: Option<Outliers>,
    /// By result, how it lies where it is stored, if it is a piece of a tensor that another
    /// op makes.
    pub longest_runs: Vec<Option<Stretch>>,
    /// The same by input, in the order of the function's arguments, if it is a part of a tensor
    /// that is read in place.
    pub input_runs: Vec<Option<Stretch>>,
    /// By result, and by input in that order, which table says where its blocks of rows start,
    /// if it is such blocks.
    pub result_tables: Vec<Option<Rows>>,
    pub input_tables: Vec<Option<Rows>>,
}

/// The table of where blocks of rows start.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    /// Which of the tables of the kernel it is.
    pub table: usize,
    /// How many dims ahead of a block tell which it is and which row.
    pub dims: usize,
    pub typ: Type,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outliers {
    /// The share of all elements that are expected to be outliers.
    pub rate: f64,
    /// The block of the kernel at the other end, None if that is still free.
    pub block: Option<Block>,
}

/// The rows and the elements of the reduction in one block of outliers.
pub type Block = (i64, i64);

/// A kernel as it was planned, and its plan.
pub struct Planned {
    /// Holds this kernel alone, as the plan has it, in a function with the inputs and
    /// results of the one that was asked about.
    pub module: Module,
    pub dtypes: Dtypes,
    /// By name of a value that planning made anew, the one it is made for.
    pub made_for: HashMap<String, String>,
    pub nest: Kernel,
    pub cost: Cost,
}

impl Planned {
    /// The outliers that its tile packs or reads at once.
    pub fn block(&self) -> Option<Block> {
        let Kernel::Nest(nest) = &self.nest else {
            return None;
        };
        let sparse = nest.plan.sparse.as_ref()?;
        let rows = sparse.rows_per_block * sparse.blocks_per_tile;
        Some((rows, sparse.columns_per_block))
    }
}

/// How a kernel is cut, as `decisions.json` has it (9.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Tiling {
    Matrix {
        tile_sizes: Vec<i64>,
        grid: Vec<i64>,
        loop_orders: [[i64; 4]; 7],
        loop_blockings: [[i64; 4]; 7],
        loop_partitionings: [[i64; 4]; 7],
    },
    Grid {
        tile_sizes: Vec<i64>,
        grid: Vec<i64>,
    },
    Attention,
    /// Only read: the kernel is tiled by its own search.
    Search,
}
