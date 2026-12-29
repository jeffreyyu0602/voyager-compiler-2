//! The least that a tile costs, known before its passes are made (`planner/README.md`,
//! section 6).
use crate::backend::trainium::hardware::{bits, Hardware};
use crate::backend::trainium::instructions::Matmuls;
use crate::codegen::plan::{ceil, Cost};
use crate::codegen::planning::bound::LeastTraffic;
use crate::codegen::planning::kernel::Kernel;
use crate::codegen::planning::refusal::Refusal;

/// A sum of the same terms in another order can be smaller by so much.
const ROUNDING: f64 = 1. - 1e-9;

pub struct Bound {
    traffic: LeastTraffic,
    matmuls: Option<Matmuls>,
}

/// What a step of a tile takes at least.
#[derive(Default)]
pub struct Step {
    /// The ns of its matmuls.
    work: f64,
    /// Whether it has one row of a GEMM.
    is_row: bool,
}

impl Bound {
    pub fn new(kernel: &Kernel<'_>) -> Result<Self, Refusal> {
        let matrix_op = kernel.matrix_op.as_ref();
        let matmuls = matrix_op.map(|matrix_op| Matmuls::new(kernel, matrix_op));
        Ok(Self {
            traffic: LeastTraffic::new(kernel, |dtype, elements| elements * bits(dtype) / 8)?,
            matmuls: matmuls.transpose()?,
        })
    }

    /// Of a tile of so many elements of each axis.
    pub fn step(&self, kernel: &Kernel<'_>, tile: &[i64], hardware: &Hardware) -> Step {
        let (Some(matmuls), Some(matrix_op)) = (&self.matmuls, &kernel.matrix_op) else {
            return Step::default();
        };
        let sizes = kernel.sizes(tile);
        let rows: i64 = sizes[matrix_op.batch..matrix_op.features].iter().product();
        Step {
            work: matmuls.time(kernel, &sizes, hardware).unwrap_or(0.),
            is_row: matrix_op.window.is_none() && rows == 1,
        }
    }

    /// The least cost of a tile with this step, whose loops step in this order: the matmuls of
    /// all steps and one copy of each tensor ahead of them or behind, or all copies.
    pub fn least(
        &self,
        kernel: &Kernel<'_>,
        hardware: &Hardware,
        step: &Step,
        tile: &[i64],
        order: &[usize],
    ) -> Cost {
        let dram_bytes = self.traffic.bytes(kernel, tile, order);
        let copies = dram_bytes as f64 / hardware.dram_bandwidth;
        let steps = |&axis: &usize| ceil(kernel.axes.axes[axis].length, tile[axis]);
        let steps = order.iter().map(steps).product::<i64>() as f64;
        let time = match step.is_row {
            // The last step begins as the weight lands, and a tile of one row is copied beside it.
            true => (step.work * (steps - 1.)).max(copies / 2.),
            false => (step.work * steps + copies / steps).max(copies),
        };
        Cost {
            cycles: hardware.cycles((time + hardware.dram_access_latency) * ROUNDING),
            dram_bytes,
        }
    }
}
