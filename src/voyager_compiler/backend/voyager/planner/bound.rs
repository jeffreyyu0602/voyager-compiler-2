//! The fewest cycles and bytes that a tile takes, known before its passes are made.
use super::matrix::Kernel;
use crate::backend::voyager::hardware::{ceil, Hardware, CPU_SIGNAL_CYCLES, VECTOR_WRITE_CYCLES};
use crate::codegen::plan::Cost;
use crate::codegen::planning::bound::LeastTraffic;
use crate::codegen::planning::refusal::Refusal;

/// The cycles in which the CPU sends a dispatch of the vector unit that waits for nothing.
const SENT_CYCLES: i64 = CPU_SIGNAL_CYCLES + VECTOR_WRITE_CYCLES[0] + VECTOR_WRITE_CYCLES[1];

pub struct Bound(LeastTraffic);

impl Bound {
    pub fn new(kernel: &Kernel<'_>) -> Result<Self, Refusal> {
        LeastTraffic::new(kernel, |dtype, elements| dtype.bytes(elements)).map(Self)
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
    /// this order.
    pub fn least(
        &self,
        kernel: &Kernel<'_>,
        hardware: &Hardware,
        tile: &[i64],
        order: &[usize],
    ) -> Cost {
        let bytes = self.0.bytes(kernel, tile, order);
        let copies = hardware.stream_cycles(bytes, 1);
        let array = match (&kernel.matrix, &kernel.matrix_op) {
            (Some(matrix), Some(matrix_op)) if kernel.is_split() => {
                let steps = |&axis: &usize| ceil(kernel.axes.axes[axis].length, tile[axis]);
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
