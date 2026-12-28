//! What Trainium's engines and DMAs decide of the steps that all backends share.
use crate::backend::trainium::dialect::targets;
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions;
use crate::codegen::bufferize::dispatch::dtype;
use crate::codegen::ir::folds::Taps;
use crate::codegen::ir::module::{Arg, Module, OpId, Operation, Type, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::plan::gcd;
use crate::codegen::planning::kernel::{invalid, Kernel, MatrixOp, Operand};
use crate::codegen::planning::refusal::Refusal;
use crate::codegen::planning::Units;

impl Units for Hardware {
    /// Rows have any length.
    fn lanes(&self) -> i64 {
        1
    }

    fn check(&self, module: &Module, op: OpId) -> Result<(), Refusal> {
        let Operation { name, target, .. } = &module[op];
        if !instructions::is_computed(*target) {
            return Err(Refusal::limit(format!(
                "no engine computes {name} ({target})"
            )));
        }
        let operation = &module[op];
        let is_built = match operation.target {
            ops::MAX_POOL2D => !operation.arg::<bool>("ceil_mode").map_err(invalid)?,
            ops::ADAPTIVE_AVG_POOL2D | ops::ADAPTIVE_AVG_POOL2D_ => {
                module.shape(operation.results[0]).ends_with(&[1, 1])
            }
            ops::CONV2D | ops::CONV1D => {
                let groups: i64 = operation.arg("groups").map_err(invalid)?;
                // Depthwise ones: a dense one is an op of the dialect.
                groups == module.shape(operation.results[0])[1] && reads_tiles(module, op)
            }
            target if [targets().matmul, targets().conv2d].contains(&target) => {
                reads_tiles(module, op)
            }
            // They run along a row.
            ops::SOFTMAX | ops::SOFTMAX_ | ops::LOG_SOFTMAX_ | ops::TOPK => {
                let last = module.shape(operation.results[0]).len() as i64 - 1;
                let dim: i64 = operation.arg("dim").map_err(invalid)?;
                [-1, last].contains(&dim)
            }
            // Any other power is no product.
            ops::POW_SCALAR => {
                let power = operation.arg::<&Arg>("exponent").map_err(invalid)?;
                [&Arg::Int(2), &Arg::Float(2.)].contains(&power)
            }
            // An engine casts what it reads, and only to a float.
            ops::CAST => instructions::gives_float(module, op),
            // Of whole numbers, by a power of 2 and rounded down: a shift.
            ops::DIV_SCALAR_MODE => {
                let mode: Option<&str> = operation.arg("rounding_mode").map_err(invalid)?;
                let by = match operation.arg::<&Arg>("other").map_err(invalid)? {
                    Arg::Int(by) => u64::try_from(*by).unwrap_or_default(),
                    _ => 0,
                };
                let is_shift = mode == Some("floor") && by.is_power_of_two();
                is_shift && !instructions::reads_float(module, op)
            }
            // One instruction adds a tile times a number to a tile, not to one value a row.
            ops::ADD | ops::SUB if instructions::has_factor(operation) => {
                let columns = |&value: &ValueId| module.shape(value).last().copied();
                let made = columns(&operation.results[0]);
                operation
                    .all_input_values()
                    .iter()
                    .all(|own| columns(own) == made)
            }
            // Of bools: an engine compares them with 0.
            ops::BITWISE_NOT => dtype(&module[operation.results[0]].typ).0 == "bool",
            // One tensor of positions, along the first dim.
            ops::INDEX => {
                let by: Vec<Option<ValueId>> = operation.arg("indices").map_err(invalid)?;
                matches!(by[..], [Some(_)])
            }
            _ => true,
        };
        let has_gaps = |taps: Taps| taps.dilation != [1; 2];
        match is_built && !module.taps(op).map_err(invalid)?.is_some_and(has_gaps) {
            true => Ok(()),
            false => Err(Refusal::unbuilt(format!("such a {target}"))),
        }
    }

    fn is_elementwise(&self, op: Target) -> bool {
        instructions::is_pointwise(op)
    }

    fn computes_once(&self, op: Target) -> bool {
        instructions::is_pointwise(op)
    }

    /// A depthwise conv sums over nothing but its window.
    fn is_matrix_op(&self, module: &Module, op: OpId) -> bool {
        let own = targets();
        [own.matmul, own.conv2d].contains(&module[op].target)
    }

    fn feeds_matrix_op(&self, module: &Module, op: OpId) -> bool {
        self.is_matrix_op(module, op)
    }

    fn pads_image(&self, _module: &Module, _op: OpId) -> bool {
        false
    }

    /// TensorE swaps the last two dims.
    fn loads_order(&self, order: &[usize]) -> bool {
        let last = order.len().max(2) - 2;
        self.stores_order(order) || order[last..] == [last + 1, last]
    }

    /// A DMA moves whole runs.
    fn stores_order(&self, order: &[usize]) -> bool {
        order.last().is_none_or(|last| last + 1 == order.len())
    }

    /// TensorE has no integers.
    fn permutes(&self, typ: &Type) -> bool {
        let is_whole = |name: &str| name == "bool" || instructions::is_integer(name);
        !matches!(typ, Type::Tensor { dtype, .. } if is_whole(&dtype.0))
    }

    fn pads_on_chip(&self) -> bool {
        true
    }

    fn joins_chains(&self) -> bool {
        true
    }
}

/// Whether the input and the weight of a matrix op are more than one element: TensorE takes
/// tiles only.
fn reads_tiles(module: &Module, op: OpId) -> bool {
    let mut read = module[op].all_input_values().into_iter().take(2);
    read.all(|value| module.shape(value).iter().product::<i64>() > 1)
}

/// The order of so many dims with the last two swapped.
pub fn swapped(rank: usize) -> Vec<usize> {
    (0..rank - 2).chain([rank - 1, rank - 2]).collect()
}

/// Whether an op normalizes `[.., features, tokens]` down the partitions.
pub fn is_norm_down(module: &Module, op: OpId) -> bool {
    module[op].target == targets().rms_norm
}

/// Has a tile hold all that an op folds or normalizes down, and whole 128s of what a matrix op
/// sums over and of what counts its rows, if the loop has them.
pub fn hold_loops(kernel: &mut Kernel<'_>, hardware: &Hardware) -> Result<(), Refusal> {
    for step in &kernel.steps {
        let dims = &step.operands.first().map(|operand| &operand.dims);
        let fold = kernel.module.fold_of(step.op).map_err(invalid)?;
        let held = match fold {
            Some(fold) => fold.dims,
            None if is_norm_down(kernel.module, step.op) => {
                dims.map_or(vec![], |dims| vec![dims.len() - 2])
            }
            None => vec![],
        };
        if let Some(dims) = dims {
            let folded: Vec<_> = held.iter().flat_map(|&dim| &dims[dim]).collect();
            for &factor in folded {
                for axis in kernel.axes.of(&[factor]).collect::<Vec<_>>() {
                    kernel.axes.axes[axis].whole = true;
                }
            }
        }
    }
    let Some(matrix_op) = &kernel.matrix_op else {
        return Ok(());
    };
    if let [axis, ..] = kernel.shape[matrix_op.features][..] {
        kernel.axes.axes[axis].is_stack = is_stack(kernel, matrix_op, axis);
    }
    let is_turned = matrix_op.window.is_some() || is_turned(kernel, matrix_op.op);
    let rows = match is_turned {
        true => matrix_op.features,
        false => matrix_op.features - 1,
    };
    for dim in [rows, kernel.shape.len() - 1] {
        let [outer, inner @ ..] = &kernel.shape[dim][..] else {
            continue;
        };
        let held: i64 = inner
            .iter()
            .map(|&axis| kernel.axes.axes[axis].length)
            .product();
        let axis = &mut kernel.axes.axes[*outer];
        if held * axis.length % hardware.partitions == 0 {
            axis.step = hardware.partitions / gcd(hardware.partitions, held);
        }
    }
    Ok(())
}

/// Whether all that is read of a matrix op are parts of its features, such as those of
/// linears that were stacked: a tile then has a share of each.
fn is_stack(kernel: &Kernel<'_>, matrix_op: &MatrixOp, axis: usize) -> bool {
    let result = kernel.steps.iter().find(|step| step.op == matrix_op.op);
    let Some(value) = result.map(|step| step.results[0]) else {
        return false;
    };
    let parts = kernel.axes.parts(axis);
    let mut end = 0;
    let is_next = |&(part, start): &(usize, i64)| {
        let is_next = start == end;
        end = start + kernel.axes.axes[part].length;
        is_next
    };
    let are_all = parts.iter().all(is_next) && end == kernel.axes.axes[axis].length;
    let read = kernel.steps.iter().flat_map(|step| &step.operands);
    let mut read = read
        .chain(&kernel.results)
        .filter(|operand| operand.from.made() == Some(value));
    let is_part = |operand: &Operand| {
        let own = kernel.axes.of(&operand.dims.concat()).collect::<Vec<_>>();
        parts.iter().any(|(part, _)| own.contains(part))
    };
    parts.len() > 1 && are_all && read.all(is_part)
}

/// Whether the features of a GEMM count the rows of its result.
pub fn is_turned(kernel: &Kernel<'_>, matrix_op: OpId) -> bool {
    let op = &kernel.module[matrix_op];
    op.target == targets().matmul && op.arg(ops::TRANSPOSE_OUTPUT).unwrap_or(false)
}
