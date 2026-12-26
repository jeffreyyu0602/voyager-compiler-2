//! What the accelerator of a build can do: its counters, capacities, dtypes
//! and rates, and what an op costs on the host.

// SoC Voyager.scala::numCounters. EmitC.cc::kIntraOpCounter reserves
// the last counter for dispatches that implement a single operation.
pub const NUM_COUNTERS: usize = 32;
pub const INTRA_OP_COUNTER: usize = NUM_COUNTERS - 1;

/// The most steps a loop of a vector fetch may take: its counters have 16 bits
/// (README, Hardware assumptions).
pub const MAX_FETCH_LOOP: i64 = (1 << 16) - 1;
pub const SIDE_FETCH_RANK: usize = 3;
// VectorFetch::feed_data_0 fills the transpose buffer, then drains it.
const TRANSPOSE_ELEMENTS: i64 = 1024;
pub const FLAT_RANK: usize = 6;
pub const TILED_RANK: usize = 3;
pub const CPU_SYNC_COMMAND_CYCLES: i64 = 32;
// A copy has 14 registers of the DMA to write (soc/src/main/scala/VoyagerDMA.scala),
// which takes the CPU this long on the SoC RTL.
pub const CPU_COPY_CYCLES: i64 = 260;
// Sphinx: firmware/common/{voyager_params.h,run_voyager_operation.c}.
// Each MMIO record starts with a dispatch. The wrapper queue and retired
// store accept two further words when ParamsDeserializer blocks.
// MatrixVectorUnit.h can hold one output at run_accumulation
// and two more at unpack_outputs before matrix_out blocks.
pub const MVM_BUFFERED_BLOCKS: i64 = 3;
// SpMMUnit.h weight_scale_buffer has 32 rows.
pub const SPMM_SCALE_ROWS: i64 = 32;
// MatrixProcessor.h reads a partial sum in process_accumulation and writes it
// in write_back, with no check that the last write landed. A result that waits
// for the SpMM unit holds the writes up, so the reads of one sum stay this many
// steps apart, more than the 12 cycles from a read to its write.
pub const SPMM_SUM_STEPS: i64 = 16;
// SpMMUnit.h takes a cycle per outlier and one per row. A row with few of them
// waits for the CSR and the gathered weights: 12.1 cycles on the SoC RTL of
// Sphinx, 3,105 from tile to tile of 128 x 256 -> 128 with 1 % outliers.
pub const SPMM_ROW_INPUT_FLOOR: f64 = 12.;
pub const MATRIX_DEPTH: usize = 2;
pub const VECTOR_DEPTH: usize = 1;
const fn record(cycles: i64, params: i64, instructions: i64) -> [i64; 2] {
    let words = (params + 63) / 64;
    let taken = if instructions > 0 { words } else { 0 };
    let free = cycles * (1 + taken + 2) / (1 + words + (instructions + 63) / 64);
    [free, cycles - free]
}
pub const VECTOR_WRITE_CYCLES: [i64; 2] = record(1099, 925, 1887);
pub const MATRIX_WRITE_CYCLES: [i64; 2] = record(420, 1080, 0);

// Documented Voyager convention: 16-bit floats can compute on FP32.
fn unit_takes(unit: &str, value: &str) -> bool {
    unit == value || (unit == "float32" && matches!(value, "bfloat16" | "float16"))
}

// Arithmetic costs about ten scalar-core cycles per result element.
// Transcendentals call libm and take about a hundred.
pub const CPU_CYCLES_PER_ARITHMETIC_ELEMENT: i64 = 10;

pub fn host_rate(name: &str) -> i64 {
    match name {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" | "sinh" | "cosh" | "tanh"
        | "exp" | "exp2" | "expm1" | "log" | "log2" | "log10" | "log1p" | "pow" | "erf"
        | "erfc" | "sigmoid" => 100,
        _ => CPU_CYCLES_PER_ARITHMETIC_ELEMENT,
    }
}

// Sphinx SoC measurements. In-order read masters drain the outstanding
// beats on a bank change (one measured round trip).
pub const BANK_SWITCH_CYCLES: i64 = 8;

// Model estimates, not fixed RTL depths. VectorPipeline.h has four
// handshaking stages. Issue, fill and drain are charged once per dispatch.
// MatrixUnitOutputController.h and Skewer.h buffer direct writes alongside
// the vector pipeline. The combined capacity depends on the HLS schedule.
pub const VECTOR_LAUNCH_CYCLES: i64 = 32;
// A result that goes on in its pass drains the pipeline once, with no memory in
// between: 27 to 39 cycles on the RTL for each vector of results.
pub const VECTOR_ROUND_CYCLES: i64 = 32;
const DIRECT_PATH_BUFFER_ROWS: i64 = 64;

#[pyo3::pyfunction]
pub fn dram_cycles(bytes: i64, latency: f64, bandwidth: f64, frequency: f64) -> i64 {
    ((latency + bytes as f64 / bandwidth) * frequency).ceil() as i64
}

pub fn tensor_alloc_bytes(elements: i64, bits: i64, word: Option<i64>, lanes: Option<i64>) -> i64 {
    let payload = ceil(elements * bits, 8);
    let Some(word) = word else { return payload };
    let align = |n| ceil(n, word) * word;
    let Some(lanes) = lanes else {
        return align(payload);
    };
    // A masked final beat still writes all words touched by the full beat.
    let beat = ceil(lanes * bits, 8);
    align((ceil(elements, lanes) - 1) * beat + align(beat))
}

use crate::backend::voyager::refusal::Refusal;
use pyo3::prelude::*;
fn size(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    Ok(value.extract::<Option<i64>>()?.unwrap_or_default())
}
fn rate(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(value.extract::<Option<f64>>()?.unwrap_or_default())
}
fn dtype(value: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(value
        .str()?
        .to_str()?
        .trim_start_matches("torch.")
        .to_owned())
}

#[derive(FromPyObject)]
pub struct Hardware {
    #[pyo3(default)]
    pub scratchpad_size: Option<i64>,
    #[pyo3(default)]
    pub scratchpad_offset: i64,
    #[pyo3(default)]
    pub scratchpad_banks: Option<i64>,
    #[pyo3(default)]
    pub dram_size: Option<f64>,
    #[pyo3(default)]
    pub dram_energy_per_bit: f64,
    #[pyo3(default)]
    pub dram_sim: Option<String>,
    #[pyo3(attribute("pe_array_size"))]
    pub array: [i64; 2],
    /// The cycles a sum takes from one row of the array to the next.
    pub pe_latency: i64,
    #[pyo3(attribute("vector_lanes"), from_py_with = size)]
    pub lanes: i64,
    #[pyo3(from_py_with = size)]
    pub reducer_lanes: i64,
    #[pyo3(default,from_py_with=size)]
    pub accumulator_lanes: i64,
    #[pyo3(from_py_with = size)]
    pub matrix_vector_lanes: i64,
    #[pyo3(attribute("matrix_input_dtypes"))]
    pub matrix_inputs: Option<Vec<String>>,
    #[pyo3(default, attribute("vector_input_dtypes"))]
    pub vector_inputs: Option<Vec<String>>,
    #[pyo3(attribute("vector_unit_dtype"), from_py_with = dtype)]
    pub vector_dtype: String,
    #[pyo3(from_py_with = dtype)]
    pub accumulation_dtype: String,
    #[pyo3(attribute("input_buffer_size"), from_py_with = size)]
    pub input_rows: i64,
    #[pyo3(attribute("weight_buffer_size"), from_py_with = size)]
    pub weight_rows: i64,
    #[pyo3(attribute("accum_buffer_size"), from_py_with = size)]
    pub accum_rows: i64,
    #[pyo3(attribute("double_buffered_accum_buffer"))]
    pub double_buffered: bool,
    #[pyo3(attribute("usable_scratchpad_size"), from_py_with = size)]
    pub scratch: i64,
    #[pyo3(attribute("scratchpad_bank_bytes"), from_py_with = size)]
    pub bank_bytes: i64,
    #[pyo3(attribute("usable_scratchpad_banks"), from_py_with = size)]
    pub banks: i64,
    #[pyo3(attribute("scratchpad_word_bytes"), from_py_with = size)]
    pub word_bytes: i64,
    #[pyo3(from_py_with = rate)]
    pub frequency: f64,
    #[pyo3(attribute("dram_bandwidth"), from_py_with = rate)]
    pub bandwidth: f64,
    #[pyo3(attribute("dram_access_latency"), from_py_with = rate)]
    pub latency: f64,
}

pub fn ceil(n: i64, d: i64) -> i64 {
    (n + d - 1) / d
}
pub fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
pub fn lcm(a: i64, b: i64) -> i64 {
    a / gcd(a, b) * b
}

impl Hardware {
    pub fn matrix_takes(&self, dtype: &str, quantized: bool) -> bool {
        self.matrix_inputs.as_ref().is_none_or(|types| {
            types
                .iter()
                .any(|u| u == dtype || !quantized && unit_takes(u, dtype))
        })
    }
    /// Refuses to let the vector unit fetch a value stored in a dtype it does
    /// not list, for an op of any kind. A build that lists none is not checked,
    /// and every one fetches its running sums.
    pub fn check_fetch(&self, reader: &str, value: &str, stored: &str) -> Result<(), Refusal> {
        match &self.vector_inputs {
            Some(types)
                if stored != self.accumulation_dtype
                    && !types.iter().any(|known| known == stored) =>
            {
                Err(Refusal::limit(format!(
                    "{reader} fetches {value}, of {stored}; the vector unit fetches only its input dtypes ({}; --vector_input_dtype)",
                    types.join(", ")
                )))
            }
            _ => Ok(()),
        }
    }
    pub fn vector_takes(&self, dtype: &str) -> bool {
        unit_takes(&self.vector_dtype, dtype)
    }
    // Untiled programs can be emitted without a scratchpad budget.
    pub fn validate(&self) -> Result<(), Refusal> {
        for (field, value) in [
            ("array rows", self.array[0]),
            ("array columns", self.array[1]),
            ("PE latency", self.pe_latency),
            ("vector lanes", self.lanes),
            ("reducer lanes", self.reducer_lanes),
            ("matrix-vector lanes", self.matrix_vector_lanes),
        ] {
            if value <= 0 {
                return Err(Refusal::invalid(format!("{field} must be positive")));
            }
        }
        for (field, value) in [
            ("DRAM bandwidth", self.bandwidth),
            ("clock frequency", self.frequency),
        ] {
            if !value.is_finite() || value <= 0. {
                return Err(Refusal::invalid(format!(
                    "{field} must be positive and finite"
                )));
            }
        }
        if self.bank_bytes < 0 {
            return Err(Refusal::invalid("negative scratchpad bank size"));
        }
        if self.word_bytes < 0 {
            return Err(Refusal::invalid("negative scratchpad word width"));
        }
        Ok(())
    }
    pub fn allocation(&self, elements: i64, bits: i64) -> i64 {
        tensor_alloc_bytes(
            elements,
            bits,
            (self.word_bytes > 0).then_some(self.word_bytes),
            Some(self.lanes),
        )
    }
    /// The bytes of a tensor stored in whole memory words.
    pub fn stored(&self, elements: i64, bits: i64) -> i64 {
        let word = (self.word_bytes > 0).then_some(self.word_bytes);
        tensor_alloc_bytes(elements, bits, word, None)
    }
    /// The cycles until the first byte of a copy comes.
    pub fn latency_cycles(&self) -> i64 {
        dram_cycles(0, self.latency, self.bandwidth, self.frequency)
    }
    /// The cycles in which all bytes of a copy come.
    pub fn stream_cycles(&self, bytes: i64) -> i64 {
        dram_cycles(bytes, 0., self.bandwidth, self.frequency)
    }
    pub fn skew(&self) -> i64 {
        self.pe_latency * self.array[0] + self.array[1]
    }
    pub fn parks(&self, beats: i64) -> bool {
        self.double_buffered && beats > 1
    }
    pub fn direct_stall(rows: i64, burst: i64, beats: i64) -> i64 {
        ((rows - DIRECT_PATH_BUFFER_ROWS) * beats - burst).max(0)
    }
    /// The columns of the strips in which the main fetch swaps a tile, each a
    /// vector long.
    pub fn transpose_rows(&self) -> i64 {
        let pack = self.array[1];
        self.lanes.min(TRANSPOSE_ELEMENTS / pack).min(pack)
    }

    pub fn tiled_fetch_cycles(&self) -> f64 {
        let pack = self.array[1];
        let rows = self.transpose_rows();
        let bits = if self.vector_dtype == "float32" {
            32
        } else {
            16
        };
        let beats = ceil(rows * bits, self.vector_port());
        let vectors = rows * pack / self.lanes;
        (pack * beats + vectors) as f64 / vectors as f64
    }

    pub fn vector_port(&self) -> i64 {
        if self.word_bytes == 0 {
            (self.bandwidth / self.frequency).round_ties_even().max(1.) as i64 * 8
        } else {
            self.word_bytes * 8
        }
    }
    pub fn port(&self, bits: i64) -> i64 {
        if self.word_bytes == 0 {
            (self.array[0].min(self.array[1]) * bits).max(8)
        } else {
            self.word_bytes * 8
        }
    }
}
