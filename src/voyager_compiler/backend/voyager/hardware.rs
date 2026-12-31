//! What the accelerator of a build can do: its counters, capacities, dtypes
//! and rates, and what an op costs on the host.

// SoC Voyager.scala::numCounters. EmitC.cc::kIntraOpCounter reserves
// the last counter for dispatches that implement a single operation.
pub const NUM_COUNTERS: usize = 32;
pub const INTRA_OP_COUNTER: usize = NUM_COUNTERS - 1;

/// The most steps a loop of a vector fetch may take: its counters have 16 bits
/// (README, Hardware assumptions).
pub const MAX_FETCH_LOOP: i64 = (1 << 16) - 1;
/// How often in a row a vector fetch keeps some dims of a tile and repeats the
/// next ones. It has three dims in two levels, and each dim is kept or repeated as
/// a whole (`vector_unit/VectorFetch.h`, `send_request_1`): of six such groups one
/// has no place.
pub const MAX_FETCH_GROUPS: usize = 5;
/// The most elements from one vector to the next that a fetch reads each for itself:
/// its stride has 8 bits (`Params.h`).
pub const MAX_FETCH_STRIDE: i64 = (1 << 8) - 1;
/// The window under which the array reads several pixels of three channels in a row, a
/// quarter as many as it has rows, and no more than eight (`toolchain/Tiling.cc`): the first
/// of a ResNet, with this stride and padding only (`matrix_unit/InputController.h`: the
/// window buffer moves by two pixels). It packs patches of 16x16 too, which are cheaper as
/// a GEMM.
const PACKED_WINDOW: Taps = Taps {
    size: [7; 2],
    stride: [2; 2],
    padding: [3; 2],
    dilation: [1; 2],
};
pub const PIXEL_CHANNELS: i64 = 3;
pub const MOST_PIXELS: i64 = 8;
/// How many rows, and columns, the windows of a pool may reach past its image: 4 bits
/// (`VectorFetch.h`, `padding_x`).
pub const MAX_POOL_PADDING: i64 = (1 << 4) - 1;
// VectorFetch::feed_data_0 fills the transpose buffer, then drains it.
const TRANSPOSE_ELEMENTS: i64 = 1024;
pub const FLAT_RANK: usize = 6;
pub const TILED_RANK: usize = 3;
// What the CPU takes for its operations, measured on the SoC RTL, with its variables in the
// memory of the core. Between two operations lie 17 to 40 cycles, which are counted here with
// each copy and with the parameters of each unit.
const CPU_GAP_CYCLES: i64 = 26;
/// Of a copy: it writes 14 registers of the DMA (soc/src/main/scala/VoyagerDMA.scala).
pub const CPU_COPY_CYCLES: i64 = 163 + CPU_GAP_CYCLES;
/// Of a dispatch: each command to wait, the one to signal, and each address that changes with
/// the step.
pub const CPU_WAIT_CYCLES: i64 = 16;
pub const CPU_SIGNAL_CYCLES: i64 = 13;
pub const CPU_ADDRESS_CYCLES: i64 = 25;
// Sphinx: firmware/common/{voyager_params.h,run_voyager_operation.c}.
// Each MMIO record starts with a dispatch. The wrapper queue and retired
// store accept two further words when ParamsDeserializer blocks.
// MatrixVectorUnit.h can hold one output at run_accumulation
// and two more at unpack_outputs before matrix_out blocks.
pub const MVM_BUFFERED_BLOCKS: i64 = 3;
// SpMMUnit.h weight_scale_buffer has 32 rows.
pub const SPMM_SCALE_ROWS: i64 = 32;
// MatrixProcessor.h reads a partial sum in process_accumulation and writes it in
// write_back, and nothing holds the next read of the row until then. So many outputs lie
// between two sums into one row, which leaves a margin: at 0.9 ns, in the RTL simulation
// of a slow vector unit, sums get lost with 7 and none with 8, or with 18 and 19 in a
// build with block scales.
const SUM_DISTANCE: i64 = 16;
const SUM_DISTANCE_WITH_SCALES: i64 = 32;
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
pub const VECTOR_WRITE_CYCLES: [i64; 2] = record(626 + CPU_GAP_CYCLES, 925, 1887);
/// How long the CPU sends one dispatch more to the vector unit: its parameters, a
/// command to wait and one to signal.
pub const VECTOR_DISPATCH_CYCLES: i64 =
    CPU_WAIT_CYCLES + CPU_SIGNAL_CYCLES + VECTOR_WRITE_CYCLES[0] + VECTOR_WRITE_CYCLES[1];
pub const MATRIX_WRITE_CYCLES: [i64; 2] = record(234 + CPU_GAP_CYCLES, 1080, 0);

// Documented Voyager convention: 16-bit floats can compute on FP32.
fn unit_takes(unit: &str, value: &str) -> bool {
    unit == value || (unit == "float32" && matches!(value, "bfloat16" | "float16"))
}

/// The dtypes of the scales of blocks (`SCALE_DATATYPE` in `src/ArchitectureParams.h`).
const BLOCK_SCALES: [&str; 2] = ["fp8_e8m0", "fp8_e5m3"];

// Arithmetic costs about ten scalar-core cycles per result element.
// Transcendentals call libm and take about a hundred.
// The same ten stand for a product of a GEMM or a conv with its sum. That is an assumption: no
// run on the SoC has measured it.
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
// The pipeline takes a vector of results of a fold on its second trip alone: the
// stages stall for so long, on the RTL 27 to 39 cycles behind the accumulator.
pub const ACCUMULATOR_ROUND_CYCLES: i64 = 32;
pub const REDUCER_ROUND_CYCLES: i64 = 39;
// What a pass of the vector unit alone takes beside its vectors, on the SoC RTL: through
// the stages, one that ends in a fold, and one whose results go on.
pub const STAGES_PASS_CYCLES: i64 = 46;
pub const FOLD_PASS_CYCLES: i64 = 53;
pub const SECOND_TRIP_PASS_CYCLES: i64 = 33;
pub const DIRECT_PATH_BUFFER_ROWS: i64 = 64;

// The DMA sends a request for each word, or for a shorter run of data
// (`VoyagerDMA.scala`, `beatBytes`), at most one a cycle.
const DMA_WORD_BYTES: i64 = 64;
const WORD_BITS: i64 = 8 * DMA_WORD_BYTES;
// What the DMA itself needs for a request, however short. How much longer a short one takes
// hangs on the DRAM.
const REQUEST_CYCLES: i64 = 1;
/// The loops around a run that one command of the DMA has, the same in each build
/// (`VoyagerDMA.scala`, `DMADescriptor`).
pub const DMA_LOOPS: usize = 3;
// The largest block that the DMA's transpose buffers swap at once has so many rows.
const MAX_SWAPPED_ROWS: i64 = 128;

/// How many rows, and columns, of elements of so many bits they swap at once: a word of them.
fn swapped_rows(bits: i64) -> i64 {
    MAX_SWAPPED_ROWS.min(1 << (WORD_BITS / bits).ilog2())
}

fn dram_cycles(bytes: i64, latency: f64, bandwidth: f64, frequency: f64) -> i64 {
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

use crate::codegen::ir::folds::Taps;
pub use crate::codegen::plan::{ceil, gcd, lcm};
use crate::codegen::plan::{Block, Cut};
use crate::codegen::planning::refusal::Refusal;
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
    /// The widths of the elements that the DMA swaps rows and columns of; None for any.
    #[pyo3(default)]
    pub transposed_widths: Option<Vec<i64>>,
    #[pyo3(attribute("input_buffer_size"), from_py_with = size)]
    pub input_rows: i64,
    #[pyo3(attribute("weight_buffer_size"), from_py_with = size)]
    pub weight_rows: i64,
    #[pyo3(attribute("accum_buffer_size"), from_py_with = size)]
    pub accum_rows: i64,
    #[pyo3(default)]
    pub accumulation_distance: Option<i64>,
    #[pyo3(attribute("double_buffered_accum_buffer"))]
    pub double_buffered: bool,
    /// The units a build may leave out. Without the matrix-vector unit the array
    /// runs its GEMMs, without the depthwise unit the CPU its convs.
    pub has_matrix_vector_unit: bool,
    pub has_depthwise_unit: bool,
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

/// How many requests for a whole word, and for less, the DMA sends for so many rows of so many
/// elements, one `pitch` elements behind the other. It takes `side` elements of a row at once,
/// in two requests if they lie in two words.
fn requests([rows, length]: [i64; 2], pitch: i64, side: i64, bits: i64) -> [i64; 2] {
    let mut sent = [0; 2];
    let mut take = |from: i64, elements: i64, times: i64| {
        let from = from % WORD_BITS;
        match from == 0 && elements * bits == WORD_BITS {
            true => sent[0] += times,
            false => sent[1] += times * ceil(from + elements * bits, WORD_BITS),
        }
    };
    let (whole, rest) = (length / side, length % side);
    // Where in a word the rows start is the same again after so many.
    let period = (WORD_BITS / gcd(pitch * bits, WORD_BITS)).min(rows);
    for row in 0..period {
        let times = rows / period + i64::from(row < rows % period);
        let start = row * pitch * bits;
        if side * bits == WORD_BITS {
            take(start, side, times * whole);
        } else {
            (0..whole).for_each(|nth| take(start + nth * side * bits, side, times));
        }
        if rest > 0 {
            take(start + whole * side * bits, rest, times);
        }
    }
    sent
}

impl Hardware {
    pub fn matrix_takes(&self, dtype: &str, quantized: bool) -> bool {
        self.matrix_inputs.as_ref().is_none_or(|types| {
            types
                .iter()
                .any(|u| u == dtype || !quantized && unit_takes(u, dtype))
        })
    }
    /// Whether the vector unit fetches a value stored in this dtype. It takes the integer sums
    /// of the matrix unit from that alone, which casts them on their way, and from no tile
    /// (RTL: `VU_INPUT_TYPES` in `ArchitectureParams.h`, `vector_unit/VectorPipeline.h`). Sums
    /// of floats it can read. A build that lists no dtypes is not checked for others.
    pub fn fetches(&self, stored: &str) -> bool {
        let types = self.vector_inputs.as_ref();
        let is_listed = types.is_some_and(|types| types.iter().any(|known| known == stored));
        match stored == self.accumulation_dtype {
            true => is_listed || !stored.starts_with("int"),
            false => is_listed || types.is_none(),
        }
    }
    /// Refuses to let the vector unit fetch a value stored in a dtype it does
    /// not list, for an op of any kind.
    pub fn check_fetch(&self, reader: &str, value: &str, stored: &str) -> Result<(), Refusal> {
        if self.fetches(stored) {
            return Ok(());
        }
        let known = match &self.vector_inputs {
            Some(types) => format!("({}; --vector_input_dtype)", types.join(", ")),
            None => "and no integer sums".into(),
        };
        Err(Refusal::limit(format!(
            "{reader} fetches {value}, of {stored}; the vector unit fetches only its input dtypes {known}"
        )))
    }
    /// The dtype that the vector unit writes the scales of blocks in, if the build names it
    /// among those that the unit reads.
    pub fn scale_dtype(&self) -> Option<&str> {
        let known = self.vector_inputs.iter().flatten().map(String::as_str);
        known.into_iter().find(|name| BLOCK_SCALES.contains(name))
    }
    /// The fewest outputs of the array between two sums into one row of the accumulation
    /// buffer. A build that does not list what its vector unit reads can have block scales.
    pub fn sum_distance(&self) -> i64 {
        let has_scales = self.vector_inputs.is_none() || self.scale_dtype().is_some();
        self.accumulation_distance.unwrap_or(match has_scales {
            true => SUM_DISTANCE_WITH_SCALES,
            false => SUM_DISTANCE,
        })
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
    /// The most bytes that the DRAM moves in a cycle.
    pub fn dram_bytes_a_cycle(&self) -> f64 {
        self.bandwidth / self.frequency
    }
    /// The cycles until the first byte of a copy comes.
    pub fn latency_cycles(&self) -> i64 {
        dram_cycles(0, self.latency, self.bandwidth, self.frequency)
    }
    /// The cycles in which all bytes of a copy come, for which the DMA sends at least so many
    /// requests.
    pub fn stream_cycles(&self, bytes: i64, requests: i64) -> i64 {
        let cycles = dram_cycles(bytes, 0., self.bandwidth, self.frequency);
        cycles.max(REQUEST_CYCLES * requests)
    }
    /// The cycles in which a load or a store moves the bytes of a block, whose elements have so
    /// many bits. The DMA sends a request for each stretch that lies end to end on both sides,
    /// or for each word of it.
    pub fn block_cycles(&self, bytes: i64, bits: i64, block: &Block) -> i64 {
        let elements = block.elements();
        let requests = match block.cut() {
            _ if elements == 0 => 0,
            // Whole words, or a single request.
            Cut::Stretches(length) if length * bits >= WORD_BITS || length == elements => 1,
            Cut::Stretches(length) => ceil(elements, length),
            Cut::Swap { .. } if !self.swaps(bits) => elements,
            Cut::Swap {
                columns,
                rows,
                pitch,
            } => match self.swap_cycles([rows, columns], pitch, bits) {
                Some([cycles, last]) => {
                    let swaps = elements / (columns * rows);
                    return self.stream_cycles(bytes, 1).max(swaps * cycles + last);
                }
                None => elements,
            },
        };
        self.stream_cycles(bytes, requests)
    }
    /// How many requests the DMA sends to read a block, and to write it, that the CPU has it copy
    /// from DRAM to DRAM: one for each word of a stretch that lies end to end on both sides, the
    /// last one of which can be short. A swap reads the rows of its square blocks and writes their
    /// columns.
    pub fn copy_requests(&self, bits: i64, block: &Block) -> [i64; 2] {
        let elements = block.elements();
        match block.cut() {
            _ if elements == 0 => [0; 2],
            Cut::Stretches(length) => [elements / length * ceil(length * bits, WORD_BITS); 2],
            Cut::Swap {
                columns,
                rows,
                pitch,
            } if self.swaps(bits) && self.swap_cycles([rows, columns], pitch, bits).is_some() => {
                let (side, swaps) = (swapped_rows(bits), elements / (columns * rows));
                [rows * ceil(columns, side), columns * ceil(rows, side)].map(|sent| swaps * sent)
            }
            Cut::Swap { .. } => [elements; 2],
        }
    }
    /// The cycles in which the CPU's copies move so many bytes on one side, in so many requests.
    /// Each takes the DRAM as long as a whole word.
    pub fn copy_cycles(&self, bytes: i64, requests: i64) -> i64 {
        self.stream_cycles(bytes.max(requests * DMA_WORD_BYTES), requests)
    }
    /// Whether the DMA swaps rows and columns of elements of so many bits.
    pub fn swaps(&self, bits: i64) -> bool {
        let takes = self.transposed_widths.as_ref();
        takes.is_none_or(|widths| widths.contains(&bits))
    }
    /// The cycles in which the DMA swaps so many rows, of so many columns in DRAM, and those
    /// in which its transpose buffer empties. It takes square blocks, whose rows are at most a
    /// word (`VoyagerDMA.scala`, `DMARunGen`). None if the toolchain has it copy each element
    /// alone, which is faster for a few (`DMALowering.cc`, `fit`).
    fn swap_cycles(
        &self,
        [rows, columns]: [i64; 2],
        [in_dram, on_chip]: [i64; 2],
        bits: i64,
    ) -> Option<[i64; 2]> {
        let side = swapped_rows(bits);
        // A row goes into the buffer in each cycle, also one that the block does not have.
        let taken = ceil(rows, side) * ceil(columns, side) * side;
        if rows * columns < taken {
            return None;
        }
        let words = requests([rows, columns], in_dram, side, bits);
        let word = DMA_WORD_BYTES as f64 * self.frequency / self.bandwidth;
        let moved = words[0] as f64 * word + (REQUEST_CYCLES * words[1]) as f64;
        // On chip each request takes a cycle.
        let landed: i64 = requests([columns, rows], on_chip, side, bits).iter().sum();
        Some([taken.max(landed).max(moved.ceil() as i64), side])
    }
    pub fn skew(&self) -> i64 {
        self.pe_latency * self.array[0] + self.array[1]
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
            self.dram_bytes_a_cycle().round_ties_even().max(1.) as i64 * 8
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

/// The cycles of a conv whose pixels the array packs, for a result of so many images,
/// rows, columns and features, in whole tiles of 16x16. An error names what the toolchain has
/// no loops for.
pub fn replicated(
    hardware: &Hardware,
    [batch, h, w, features]: [i64; 4],
) -> std::result::Result<i64, &'static str> {
    let [ic, oc] = hardware.array;
    let column_passes = match ic {
        4 => 7,
        8 => 4,
        16 => 2,
        32 | 64 => 1,
        _ => return Err("array width"),
    };
    if batch != 1 {
        return Err("batch");
    }
    if features % 32 != 0 {
        return Err("output channels");
    }
    if h % 16 != 0 || w % 16 != 0 {
        return Err("output size");
    }
    // On larger arrays two extra cycles pop each window-buffer row.
    let row = if ic >= 16 { 18 } else { 16 };
    let cycles = (w / 16) * (h / 16) * 7 * column_passes * 16 * row;
    // Column expansion first shortens K1, then K0. Keep the same
    // refusal when either loop cannot spread its features any further.
    let mut outer = features / 32;
    let mut inner = 2;
    if oc < 16 {
        outer *= 16 / oc;
    } else {
        let mut shrink = oc / 16;
        for n in [&mut outer, &mut inner] {
            while *n > 1 && *n % 2 == 0 && shrink > 1 {
                *n /= 2;
                shrink /= 2;
            }
        }
        if shrink > 1 {
            return Err("array height");
        }
    }
    Ok(cycles * outer * inner)
}

/// Whether the array packs the pixels that a conv of one group reads.
pub fn packs_pixels(channels: i64, window: Option<Taps>) -> bool {
    channels == PIXEL_CHANNELS && window == Some(PACKED_WINDOW)
}
