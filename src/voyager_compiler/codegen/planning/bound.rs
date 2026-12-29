//! The fewest bytes that a tile moves, known before its passes are made.
use super::kernel::{From, Kernel};
use super::moves::Run;
use super::refusal::Refusal;
use crate::codegen::ir::ops;
use crate::codegen::plan::{ceil, Dims, Dtype, Moves};

/// The slots of a buffer.
const MOST_SLOTS: i64 = 2;

pub struct LeastTraffic {
    /// The bytes of each operand of the matrix op that is loaded, and the axes that bring it
    /// others.
    operands: Vec<(i64, Vec<usize>)>,
    /// What is copied whatever the tile: the results, and the loads of the other ops.
    others: i64,
}

impl LeastTraffic {
    /// `bytes_of`: how many bytes a copy of so many elements of a dtype moves.
    pub fn new(kernel: &Kernel<'_>, bytes_of: fn(Dtype, i64) -> i64) -> Result<Self, Refusal> {
        let bytes = |value, elements| Ok::<_, Refusal>(bytes_of(kernel.stored(value)?, elements));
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
        // Both operands of `y @ y` can be one load.
        let mut known: Vec<(usize, Dims, Moves)> = vec![];
        // Those of the matrix op first: the same load can be another op's too.
        let steps = || kernel.steps.iter();
        let own = steps().filter(|step| Some(step.op) == matrix_op);
        for step in own.chain(steps().filter(|step| Some(step.op) != matrix_op)) {
            for operand in &step.operands {
                let From::Load(nth) = operand.from else {
                    continue;
                };
                let load = &kernel.loads[nth];
                let own = (load.input, load.copy.strides, load.copy.moves);
                if known.contains(&own) {
                    continue;
                }
                known.push(own);
                let (mut elements, mut factors) = (1, load.access.factors());
                for (place, dim) in load.access.dims.iter().enumerate() {
                    let runs = dim.iter().filter(|run| !run.is_repeated());
                    let own: i64 = runs.map(Run::own).product();
                    let reach = load.reach.as_ref();
                    let side = reach.and_then(|reach| {
                        let side = reach.dims.iter().position(|&dim| dim == place)?;
                        Some((reach, side))
                    });
                    let Some((reach, side)) = side else {
                        elements *= own;
                        continue;
                    };
                    // Each window begins on a row of its own, which can be one that is padded.
                    let all: i64 = dim.iter().map(|run| run.count).product();
                    let padded = all - own + 2 * reach.taps.padding[side];
                    factors[place].clone_from(&reach.made[side]);
                    let made: i64 = kernel
                        .axes
                        .of(&reach.made[side])
                        .map(|axis| kernel.axes.axes[axis].length)
                        .product();
                    elements *= (made - padded).max(0);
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

    /// Of a tile, of so many elements of each axis, whose loops step in this order. An operand
    /// is loaded again when a loop steps outside of its own, if these bring more blocks than it
    /// has slots.
    pub fn bytes(&self, kernel: &Kernel<'_>, tile: &[i64], order: &[usize]) -> i64 {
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
        bytes
    }
}
