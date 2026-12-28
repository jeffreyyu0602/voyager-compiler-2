//! The steps ahead of a backend's search, and what it gives.
use super::edges::{self, Alike, Edits};
use super::kernel::{invalid, Kernel};
use super::refusal::Refusal;
use super::Units;
use crate::codegen::bufferize::{Dtypes, Kernel as Nest, Planned};
use crate::codegen::ir::module::{Module, OpId};
use crate::codegen::ir::ops;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{Cost, Plan};
use std::collections::HashMap;

/// A kernel as it was planned, and its plan.
pub struct PlannedKernel {
    /// Holds the kernel, with its region as it was planned.
    pub module: Module,
    /// The dtypes PyTorch holds its values in.
    pub dtypes: Dtypes,
    /// By name of a value that planning made anew, the one it is made for.
    pub made_for: HashMap<String, String>,
    pub kernel: OpId,
    pub nest: Nest,
    pub cost: Cost,
}

/// Every reason why a tile has no plan, with how many tiles that is.
pub type Refused = Vec<(Refusal, usize)>;
/// The best plan of a kernel.
pub type Found = (Option<PlannedKernel>, Refused);

/// The one kernel in `module`.
pub fn find(module: &Module) -> Result<OpId, Refusal> {
    let mut kernels = module.walk(module.body).into_iter();
    let kernel = kernels.find(|&op| module[op].target == ops::KERNEL);
    kernel.ok_or_else(|| Refusal::invalid("there is no kernel"))
}

/// The best plan that `search` finds of a kernel. What it gives holds the other kernels
/// too, so that they can be planned in the module of the plan before.
pub fn plan(
    module: &Module,
    dtypes: &Dtypes,
    widths: &Widths,
    units: &dyn Units,
    op: OpId,
    edits: Edits,
    search: impl FnOnce(Kernel<'_>) -> Result<(Option<Plan>, Refused), Refusal>,
) -> Found {
    let mut module = module.clone();
    let mut alike = Alike {
        dtypes: dtypes.clone(),
        made_for: HashMap::new(),
    };
    let moved = edges::move_to_edges(&mut module, &mut alike, widths, op, units, edits);
    if let Err(error) = moved {
        return refused(invalid(error));
    }
    let Alike { dtypes, made_for } = alike;
    let kernel = match Kernel::read(&module, op, &dtypes, widths, units) {
        Ok(kernel) => kernel,
        Err(refusal) => return refused(refusal),
    };
    let (inputs, axes) = (kernel.inputs.clone(), (0..kernel.shape.len()).collect());
    let (plan, reasons) = match search(kernel) {
        Ok(found) => found,
        Err(refusal) => return refused(refusal),
    };
    let planned = plan.map(|plan| PlannedKernel {
        module,
        dtypes,
        made_for,
        kernel: op,
        cost: plan.cost,
        nest: Nest::Nest(Planned { plan, inputs, axes }),
    });
    (planned, reasons)
}

/// That a kernel has no plan, for one reason.
pub fn refused(refusal: Refusal) -> Found {
    (None, vec![(refusal, 1)])
}
