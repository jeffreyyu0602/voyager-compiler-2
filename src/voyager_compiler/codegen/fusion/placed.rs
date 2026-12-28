//! The plan of a kernel for the program it is written into (rule 3.6): a plan names the
//! ops and values of the module that it was made in.
use crate::codegen::bufferize::Kernel;
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::plan::TileOp;

/// The plan, with what stands for each op and each value in the program.
pub fn placed(
    nest: &Kernel,
    op: impl Fn(OpId) -> OpId,
    value: impl Fn(ValueId) -> ValueId,
) -> Kernel {
    let mut nest = nest.clone();
    match &mut nest {
        Kernel::Nest(planned) => {
            planned.inputs.iter_mut().for_each(|own| *own = value(*own));
            for pass in planned.plan.passes.iter_mut() {
                for read in &mut pass.reads {
                    read.value = read.value.map(&value);
                }
                for tile_op in &mut pass.ops {
                    tile_op.makes = tile_op.makes.map(&value);
                    if let TileOp::Op(own)
                    | TileOp::Resize(own, _)
                    | TileOp::Unpadded(own)
                    | TileOp::Pack(own) = &mut tile_op.what
                    {
                        *own = op(*own);
                    }
                }
            }
        }
        Kernel::Attention(attention) => {
            attention.op = op(attention.op);
            let operands = attention.operands.values_mut();
            operands.for_each(|(own, _)| *own = value(*own));
        }
        Kernel::Scheduled { op: own, .. } => *own = op(*own),
    }
    nest
}
