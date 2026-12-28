//! The fewest cycles and bytes that a tile takes, known before its passes are made.
use super::matrix::Kernel;
use crate::backend::voyager::hardware::{ceil, Hardware, CPU_SIGNAL_CYCLES, VECTOR_WRITE_CYCLES};
use crate::codegen::ir::ops;
use crate::codegen::plan::Cost;
use crate::codegen::planning::kernel::From;
use crate::codegen::planning::moves::Run;
use crate::codegen::planning::refusal::Refusal;
use std::collections::HashSet;

/// The cycles in which the CPU sends a dispatch of the vector unit that waits for nothing.
const SENT_CYCLES: i64 = CPU_SIGNAL_CYCLES + VECTOR_WRITE_CYCLES[0] + VECTOR_WRITE_CYCLES[1];

/// The slots of a buffer.
const MOST_SLOTS: i64 = 2;

pub struct Bound {
    /// The bytes of each operand that is loaded, and the axes that bring it others.
    operands: Vec<(i64, Vec<usize>)>,
    /// What is copied whatever the tile: the results, and the loads of the other ops.
    others: i64,
}

impl Bound {
    pub fn new(kernel: &Kernel<'_>) -> Result<Self, Refusal> {
        let bytes = |value, elements| Ok::<_, Refusal>(kernel.stored(value)?.bytes(elements));
        let (mut operands, mut others) = (vec![], 0);
        // How much a sparse matrix takes is not known before its blocks are.
        let is_packed = |value| {
            let maker = kernel.module.maker(value);
            maker.is_some_and(|op| kernel.module[op].target == ops::QUANTIZE_MX_OUTLIER)
        };
        for result in &kernel.results {
            if is_packed(result.value) {
                continue;
            }
            others += bytes(
                result.value,
                kernel.module.shape(result.value).iter().product(),
            )?;
        }
        let matrix_op = kernel.matrix_op.as_ref().map(|matrix_op| matrix_op.op);
        let mut known = HashSet::new();
        // Those of the matrix op first: the same load can be another op's too.
        let steps = || kernel.steps.iter();
        let own = steps().filter(|step| Some(step.op) == matrix_op);
        for step in own.chain(steps().filter(|step| Some(step.op) != matrix_op)) {
            for operand in &step.operands {
                let From::Load(nth) = operand.from else {
                    continue;
                };
                if !known.insert(nth) {
                    continue;
                }
                let load = &kernel.loads[nth];
                let (mut elements, mut factors) = (1, load.access.factors());
                for (place, dim) in load.access.dims.iter().enumerate() {
                    let sides = load
                        .reach
                        .iter()
                        .flat_map(|reach| reach.dims.iter().enumerate());
                    let side = sides.clone().find(|&(_, &dim)| dim == place);
                    let (Some((side, _)), Some(reach)) = (side, &load.reach) else {
                        elements *= dim
                            .iter()
                            .filter(|run| !run.is_repeated())
                            .map(Run::own)
                            .product::<i64>();
                        continue;
                    };
                    // The windows lie on at least as many rows as there are of them.
                    factors[place].clone_from(&reach.made[side]);
                    let made: i64 = kernel
                        .axes
                        .of(&reach.made[side])
                        .map(|axis| kernel.axes.axes[axis].length)
                        .product();
                    elements *= (made - 2 * reach.taps.padding[side]).max(1);
                }
                let bytes = bytes(kernel.inputs[load.input], elements)?;
                match Some(step.op) == matrix_op {
                    true => operands.push((bytes, kernel.axes.of(&factors.concat()).collect())),
                    false => others += bytes,
                }
            }
        }
        Ok(Self { operands, others })
    }

    /// The least cost of a tile of a kernel without a matrix op, with what the CPU takes to
    /// send the steps, one dispatch of the vector unit each at least: each step computes on a
    /// block of the largest value. Where a tile has a single element the CPU can compute it.
    pub fn sent(&self, kernel: &Kernel<'_>, least: &Cost, tile: &[i64], order: &[usize]) -> Cost {
        let steps = |&axis: &usize| ceil(kernel.axes.axes[axis].length, tile[axis]);
        let is_one = tile.iter().all(|&size| size == 1);
        let dispatches = match kernel.matrix_op.is_some() || is_one {
            true => 0,
            false => order.iter().map(steps).product(),
        };
        Cost {
            cycles: least.cycles.max(dispatches * SENT_CYCLES),
            ..*least
        }
    }

    /// The least cost of a tile, of so many elements of each axis, whose loops step in
    /// this order. An operand is loaded again when a loop steps outside of its own, if
    /// these bring more blocks than it has slots.
    pub fn least(
        &self,
        kernel: &Kernel<'_>,
        hardware: &Hardware,
        tile: &[i64],
        order: &[usize],
    ) -> Cost {
        let steps = |&axis: &usize| ceil(kernel.axes.axes[axis].length, tile[axis]);
        let mut bytes = self.others;
        for (own, axes) in &self.operands {
            let (mut blocks, mut times) = (1, 1);
            for axis in order.iter().rev() {
                match axes.contains(axis) {
                    true => blocks *= steps(axis),
                    false if blocks > MOST_SLOTS => times *= steps(axis),
                    false => {}
                }
            }
            bytes += own * times;
        }
        let copies = hardware.stream_cycles(bytes, 1);
        let array = match (&kernel.matrix, &kernel.matrix_op) {
            (Some(matrix), Some(matrix_op)) if kernel.is_split() => {
                let steps: i64 = order.iter().map(steps).product();
                matrix.least(matrix_op, &kernel.sizes(tile), hardware) * steps
            }
            _ => 0,
        };
        Cost {
            cycles: copies.max(array),
            dram_bytes: bytes,
        }
    }
}
