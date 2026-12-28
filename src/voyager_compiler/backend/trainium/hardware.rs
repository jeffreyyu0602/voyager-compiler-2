//! What a NeuronCore can hold and how fast it is: the numbers of `TrainiumConfig`.
use crate::codegen::plan::Dtype;
use pyo3::prelude::*;

#[derive(FromPyObject)]
pub struct Hardware {
    /// The rows that one instruction works on, one on each partition.
    pub partitions: i64,
    /// What a kernel can use of the on-chip memory of a partition, in bytes.
    pub partition_bytes: i64,
    pub psum_banks: i64,
    pub psum_bank_bytes: i64,
    /// The clock of TensorE, in GHz, and of the others.
    pub frequency: f64,
    pub vector_ghz: f64,
    pub scalar_ghz: f64,
    /// The elements of a partition that an engine takes in a cycle.
    pub vector_elements_one_16: f64,
    pub vector_elements_16: f64,
    pub vector_elements_widened: f64,
    pub vector_elements_32: f64,
    pub vector_elements_set: f64,
    pub vector_reciprocals: f64,
    /// The moments of pieces of a row that it joins in a cycle.
    pub vector_aggregated: f64,
    pub scalar_elements: f64,
    pub tensor_overhead_cycles: f64,
    /// What an instruction of VectorE alone takes beside its elements, what each operand of
    /// one value a row adds, and how long the next one runs beside it.
    pub vector_start_ns: f64,
    /// The same of one that sets a tile to a number.
    pub vector_set_ns: f64,
    pub vector_column_ns: f64,
    pub vector_overlap_ns: f64,
    pub simd_overhead_ns: f64,
    pub scalar_overhead_ns: f64,
    pub fp8_matmul_speedup: f64,
    pub fp32_matmul_rate: f64,
    pub fp32_transpose_rate: f64,
    /// In bytes a ns.
    pub dram_bandwidth: f64,
    /// From a copy's start to its first byte, in ns.
    pub dram_access_latency: f64,
    pub dma_issue_ns: f64,
    pub dma_row_overhead_bytes: f64,
    pub dma_copy_ns: f64,
    pub dma_copy_idle_ns: f64,
    pub dma_half_rate_partitions: i64,
    pub dma_store_issue_ns: f64,
}

impl Hardware {
    /// So many ns in cycles of the clock.
    pub fn cycles(&self, ns: f64) -> i64 {
        (ns * self.frequency).round() as i64
    }

    /// How many of so many slices, each of so many columns, lie side by side in a bank of PSUM:
    /// as many as fit if there are fewer banks than slices, else one.
    pub fn slices_in_bank(&self, slices: i64, columns: i64) -> i64 {
        match slices > self.psum_banks {
            true => (self.bank_columns() / columns).max(1),
            false => 1,
        }
    }

    /// The columns of one bank of PSUM, float32: the most that one matmul gives.
    pub fn bank_columns(&self) -> i64 {
        self.psum_bank_bytes / 4
    }
}

/// The bits of an element here: an int64 is held as int32, a bool as a byte.
pub fn bits(dtype: Dtype) -> i64 {
    i64::from(dtype.bits).clamp(8, 32)
}
