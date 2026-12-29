//! The matrix units: where the one matrix op of a kernel runs, which tiles it takes,
//! and how the array splits them (`planner/README.md`, section 1).
use super::Outliers;
use crate::backend::voyager::dialect;
use crate::backend::voyager::hardware::{
    ceil, lcm, packs_pixels, replicated, Hardware, MOST_PIXELS, PIXEL_CHANNELS, SPMM_SCALE_ROWS,
};
use crate::codegen::ir::module::{Module, OpId, ValueId};
use crate::codegen::ir::ops::{self, OUTLIERS};
use crate::codegen::plan::{Mapping, MatrixOpUnit};
use crate::codegen::planning::kernel::{invalid, MatrixOp};
use crate::codegen::planning::refusal::Refusal;
use crate::codegen::planning::{self, Units};
use pyo3::prelude::*;
use std::ops::Deref;

/// The floats that PyTorch computes in.
pub const FLOATS: [&str; 4] = ["bfloat16", "float16", "float32", "float64"];
/// Its whole numbers, in which no unit multiplies. Any dtype of neither is one of codes.
const WHOLE_NUMBERS: [&str; 3] = ["int32", "int64", "bool"];
/// The most features of a tile with several rows.
const MAX_FEATURES: i64 = (1 << 16) - 1;

/// The loops of the array: the columns and rows of a window, those of the result,
/// the features, the reduction, and the batch.
const WINDOW_COLUMNS: usize = 0;
const WINDOW_ROWS: usize = 1;
const COLUMNS: usize = 2;
const ROWS: usize = 3;
const FEATURES: usize = 4;
const REDUCTION: usize = 5;
/// The levels at which they step.
const ARRAY: usize = 0;
const BLOCK: usize = 1;
const TILE: usize = 2;
const DRAM: usize = 3;
/// The place of a loop that takes no step at a level.
const NO_PLACE: i64 = 6;

/// A kernel, and what the units do with it.
pub struct Kernel<'a> {
    read: planning::kernel::Kernel<'a>,
    pub matrix: Option<Matrix>,
    /// The step that decodes the weight of the matrix-vector unit, in the pass of the
    /// matrix op.
    pub decoder: Option<OpId>,
    pub outliers: Option<Outliers>,
}

impl<'a> Deref for Kernel<'a> {
    type Target = planning::kernel::Kernel<'a>;
    fn deref(&self) -> &Self::Target {
        &self.read
    }
}

impl<'a> Kernel<'a> {
    pub fn new(
        mut read: planning::kernel::Kernel<'a>,
        hardware: &Hardware,
        outliers: Option<Outliers>,
    ) -> Result<Self, Refusal> {
        let matrix_op = read.matrix_op.as_ref();
        let matrix = matrix_op.map(|matrix_op| Matrix::of(read.module, matrix_op.op, hardware));
        let matrix = matrix.transpose()?;
        let is_depthwise = matrix.as_ref().is_some_and(|matrix| matrix.is_depthwise);
        if let (Some(matrix_op), true) = (matrix_op, is_depthwise) {
            // The toolchain lays it out itself.
            for &axis in &read.shape[matrix_op.features] {
                read.axes.axes[axis].whole = true;
            }
        }
        let own = read.matrix_op.as_ref().map(|matrix_op| matrix_op.op);
        let is_fed = |op: &OpId| hardware.feeds_matrix_op(read.module, *op);
        let mut steps = read.steps.iter().map(|step| step.op);
        Ok(Self {
            matrix,
            decoder: steps.find(|op| Some(*op) != own && is_fed(op)),
            outliers,
            read,
        })
    }

    /// Whether the array splits a tile into blocks.
    pub fn is_split(&self) -> bool {
        let matrix = self.matrix.as_ref();
        matrix.is_some_and(|matrix| matrix.unit == MatrixOpUnit::Array && !matrix.is_laid_out())
    }
}

/// How the units compute the matrix op of a kernel.
pub struct Matrix {
    pub unit: MatrixOpUnit,
    pub is_sparse: bool,
    pub is_depthwise: bool,
    /// How many pixels of an image of three channels the array reads as one row.
    pub pixels: Option<i64>,
    /// The elements of the reduction that share a scale.
    scale_block: i64,
}

impl Matrix {
    pub fn of(module: &Module, op: OpId, hardware: &Hardware) -> Result<Self, Refusal> {
        let matrix_op = &module[op];
        let unit = dialect::unit_of(matrix_op.target).ok_or_else(|| {
            Refusal::limit(format!(
                "{}: no unit runs {}",
                matrix_op.name, matrix_op.target
            ))
        })?;
        let matrix = module.matrix(op).map_err(invalid)?;
        let matrix = matrix.expect("an op that names a matrix unit");
        let window = module.taps(op).map_err(invalid)?;
        let has = |name| matrix_op.target.schema().position(name).is_some();
        let scale_block: Option<i64> = match has("block_size") {
            true => matrix_op.arg("block_size").map_err(invalid)?,
            false => None,
        };
        let is_depthwise = dialect::is_depthwise(matrix_op.target);
        let channels = module.shape(matrix.input).last().copied().unwrap_or(1);
        let is_packed = !is_depthwise && packs_pixels(channels, window);
        let pixels = (hardware.array[0] / 4).min(MOST_PIXELS);
        Ok(Self {
            unit,
            is_sparse: has(OUTLIERS[0]),
            is_depthwise,
            pixels: is_packed.then_some(pixels),
            scale_block: scale_block.unwrap_or(1),
        })
    }

    /// Whether the unit takes a tile, of so many elements of each dim of the loop.
    pub fn check(
        &self,
        matrix_op: &MatrixOp,
        tile: &[i64],
        hardware: &Hardware,
    ) -> Result<(), Refusal> {
        let [inputs, outputs] = hardware.array;
        let (features, reduction) = (tile[matrix_op.features], tile[tile.len() - 1]);
        let rows: i64 = (matrix_op.batch..tile.len() - 1)
            .filter(|&dim| dim != matrix_op.features)
            .map(|dim| tile[dim])
            .product();
        let uneven = |what: &str, size: i64, by: i64| match size % by {
            0 => Ok(()),
            _ => Err(Refusal::limit(format!("{size} {what} are not whole {by}s"))),
        };
        if tile[..matrix_op.batch].iter().any(|&size| size > 1) {
            return Err(Refusal::limit("the elements of a batch step one by one"));
        }
        if self.pixels.is_some() {
            self.check_image(matrix_op, tile, hardware)?;
        }
        if self.is_laid_out() {
            return Ok(());
        }
        uneven("features", features, outputs)?;
        let lanes = match self.unit {
            MatrixOpUnit::Array => inputs,
            MatrixOpUnit::MatrixVector => hardware.matrix_vector_lanes,
        };
        uneven(
            "elements of the reduction",
            reduction,
            lcm(lanes, self.scale_block),
        )?;
        let is_array = self.unit == MatrixOpUnit::Array;
        let is_for_other =
            hardware.has_matrix_vector_unit && matrix_op.window.is_none() && !self.is_sparse;
        if is_array && rows == 1 && is_for_other {
            return Err(Refusal::limit("the array takes no tile of one row"));
        }
        if !is_array && rows > 1 {
            return Err(Refusal::limit(
                "only the array takes a tile of several rows",
            ));
        }
        if rows > 1 && features > MAX_FEATURES {
            return Err(Refusal::limit(
                "a tile with more features than 16 bits count",
            ));
        }
        Ok(())
    }

    /// Whether the toolchain has loops for a tile of an image whose pixels the array packs.
    fn check_image(
        &self,
        matrix_op: &MatrixOp,
        tile: &[i64],
        hardware: &Hardware,
    ) -> Result<(), Refusal> {
        let (last, features) = (tile.len() - 1, matrix_op.features);
        if tile[last] != PIXEL_CHANNELS {
            return Err(Refusal::limit("the array reads whole pixels of an image"));
        }
        let mut sides = (matrix_op.batch..last).filter(|&dim| dim != features);
        let (Some(rows), Some(columns)) = (sides.next(), sides.next()) else {
            return Err(Refusal::unbuilt("an image that is not of rows and columns"));
        };
        let result = [1, tile[rows], tile[columns], tile[features]];
        replicated(hardware, result)
            .map(|_| ())
            .map_err(|what| Refusal::limit(format!("no loops for this {what} of an image")))
    }

    /// The fewest cycles that the array takes for a tile: one for each row of each block
    /// of its columns and rows, and no fewer than a weight takes to load.
    pub fn least(&self, matrix_op: &MatrixOp, tile: &[i64], hardware: &Hardware) -> i64 {
        let [inputs, outputs] = hardware.array;
        let last = tile.len() - 1;
        let inside = (matrix_op.batch..last).filter(|&dim| dim != matrix_op.features);
        let rows: i64 = inside.map(|dim| tile[dim]).product();
        let taps: i64 = matrix_op
            .window
            .map_or(1, |window| window.size.iter().product());
        rows.max(inputs) * (tile[matrix_op.features] / outputs) * (tile[last] / inputs) * taps
    }

    /// Whether the toolchain lays out the tiles itself: of a depthwise conv and of an
    /// image of three channels.
    pub fn is_laid_out(&self) -> bool {
        self.is_depthwise || self.pixels.is_some()
    }

    /// The splits of a tile into blocks that the array's buffers hold. `steps` has
    /// the steps of the loops over each dim, `places` the order of these loops, the
    /// innermost first.
    pub fn mappings(
        &self,
        matrix_op: &MatrixOp,
        tile: &[i64],
        steps: &[i64],
        places: &[usize],
        hardware: &Hardware,
    ) -> Vec<Mapping> {
        let [inputs, outputs] = hardware.array;
        let last = tile.len() - 1;
        let (features, depth) = (tile[matrix_op.features] / outputs, tile[last] / inputs);
        // By loop of the array, the dims of the loop that it steps over.
        let dims = |loop_: usize| -> Vec<usize> {
            match (loop_, matrix_op.window) {
                (COLUMNS, Some(_)) => vec![last - 1],
                (ROWS, Some(_)) => vec![last - 2],
                (COLUMNS, None) => (matrix_op.batch..matrix_op.features).collect(),
                (FEATURES, _) => vec![matrix_op.features],
                (REDUCTION, _) => vec![last],
                _ => vec![],
            }
        };
        let all = |loop_, of: &[i64]| -> i64 { dims(loop_).iter().map(|&dim| of[dim]).product() };
        let (columns, rows) = (all(COLUMNS, tile), all(ROWS, tile));
        let [window_rows, window_columns] = matrix_op.window.map_or([1; 2], |window| window.size);
        let stride = matrix_op.window.map_or(1, |window| window.stride[0]);
        let taps = window_rows * window_columns;
        // The window of a block whose weights fill more than their buffer steps row by
        // row around it.
        let steps_rows = taps * inputs > hardware.weight_rows;
        let held_rows = if steps_rows { 1 } else { window_rows };
        let mut outer = [NO_PLACE; 7];
        let mut place = 0;
        for &dim in places.iter().filter(|&&dim| steps[dim] > 1) {
            let own = (0..7).find(|&loop_| dims(loop_).contains(&dim));
            if let Some(own) = own.filter(|&own| outer[own] == NO_PLACE) {
                outer[own] = place;
                place += 1;
            }
        }
        // How many outputs lie between two sums into one row of the accumulation buffer: the
        // loops of a window lie inside those of the features.
        let apart = |[x, y, c]: [i64; 3]| match window_columns * held_rows > 1 {
            true => x * y,
            false => x * y * c,
        };
        let is_summed = taps * depth > 1;
        let mut found = vec![];
        let sizes = [columns, rows, features, depth].map(divisors);
        for &x in &sizes[0] {
            for &y in sizes[1].iter().filter(|&y| x * y <= hardware.accum_rows) {
                let kept =
                    buffered_rows(x, window_columns, stride) * buffered_rows(y, held_rows, stride);
                for &c in sizes[2]
                    .iter()
                    .filter(|&c| x * y * c <= hardware.accum_rows)
                {
                    for &k in &sizes[3] {
                        let weights = window_columns * held_rows * inputs * k * c;
                        if kept * k > hardware.input_rows || weights > hardware.weight_rows {
                            continue;
                        }
                        let scales = c * ceil(k * inputs, self.scale_block);
                        if self.is_sparse && scales > SPMM_SCALE_ROWS {
                            continue;
                        }
                        if is_summed && apart([x, y, c]) < hardware.sum_distance() {
                            continue;
                        }
                        let block = [window_columns, held_rows, x, y, c, k, 1];
                        let whole = [1, 1, columns, rows, features, depth, 1];
                        let mut mapping = Mapping {
                            blocks: [[1; 4]; 7],
                            orders: [[NO_PLACE; 4]; 7],
                            arrays: [[1; 4]; 7],
                        };
                        for loop_ in 0..7 {
                            mapping.blocks[loop_][BLOCK] = block[loop_];
                            mapping.blocks[loop_][TILE] = match loop_ {
                                WINDOW_ROWS => window_rows / held_rows,
                                WINDOW_COLUMNS => 1,
                                _ => whole[loop_] / block[loop_],
                            };
                            mapping.blocks[loop_][DRAM] = all(loop_, steps);
                            mapping.orders[loop_][DRAM] = outer[loop_];
                        }
                        (
                            mapping.arrays[FEATURES][ARRAY],
                            mapping.orders[FEATURES][ARRAY],
                        ) = (outputs, 0);
                        (
                            mapping.arrays[REDUCTION][ARRAY],
                            mapping.orders[REDUCTION][ARRAY],
                        ) = (inputs, 1);
                        let inside = [
                            COLUMNS,
                            ROWS,
                            WINDOW_COLUMNS,
                            WINDOW_ROWS,
                            FEATURES,
                            REDUCTION,
                        ];
                        let around = [WINDOW_ROWS, REDUCTION, COLUMNS, ROWS, FEATURES];
                        for (level, order) in [(BLOCK, &inside[..]), (TILE, &around[..])] {
                            let moving = |&&loop_: &&usize| mapping.blocks[loop_][level] > 1;
                            let moving: Vec<usize> = order.iter().filter(moving).copied().collect();
                            for (place, loop_) in moving.into_iter().enumerate() {
                                mapping.orders[loop_][level] = place as i64;
                            }
                        }
                        found.push(mapping);
                    }
                }
            }
        }
        found
    }
}

fn divisors(of: i64) -> Vec<i64> {
    (1..=of).filter(|size| of % size == 0).collect()
}

fn is_code(dtype: &str) -> bool {
    !FLOATS.contains(&dtype) && !WHOLE_NUMBERS.contains(&dtype)
}

fn array_takes(dtype: &str, hardware: &Hardware) -> bool {
    is_code(dtype) || FLOATS.contains(&dtype) && hardware.matrix_takes(dtype, false)
}

pub fn is_float(module: &Module, value: ValueId) -> bool {
    let dtype = module[value].typ.dtype();
    dtype.is_some_and(|dtype| FLOATS.contains(&&*dtype.0))
}

/// How many rows, or columns, of its images the array's input buffer keeps for so many
/// outputs of a block: the stride for each of them, and what the window reaches past the
/// last one, so `stride - 1` more than the windows read. Under a window of one it keeps
/// only those that are read. RTL: `matrix_unit/InputController.h`, `loop_bounds`.
#[pyfunction]
pub fn buffered_rows(outputs: i64, window: i64, stride: i64) -> i64 {
    match window {
        1 => outputs,
        _ => outputs * stride + window - 1,
    }
}

/// The stride with which the array steps a window over an `image` of so many rows and
/// columns: it has one for both, and along a dim of one window any gives the same. None if
/// the array does not run the window: one with gaps, or of two strides.
#[pyfunction]
pub fn array_stride(
    image: [i64; 2],
    window: [i64; 2],
    stride: [i64; 2],
    padding: [i64; 2],
    dilation: [i64; 2],
) -> Option<i64> {
    let is_same = |both: i64, side: usize| {
        let room = image[side] + 2 * padding[side] - window[side];
        both == stride[side] || room < both.min(stride[side])
    };
    let runs = |both: &i64| dilation == [1; 2] && (0..2).all(|side| is_same(*both, side));
    stride.into_iter().find(runs)
}

/// The unit for a GEMM or a conv of PyTorch, None for the vector unit: `layout.py` writes it
/// as the op of that unit. Refused if only the CPU computes it.
pub fn choose_unit(
    module: &Module,
    op: OpId,
    hardware: &Hardware,
) -> Result<Option<MatrixOpUnit>, Refusal> {
    let matrix_op = &module[op];
    let none = |why: &str| Err(Refusal::limit(format!("{}: {why}", matrix_op.name)));
    let Some(matrix) = module.matrix(op).map_err(invalid)? else {
        return none("it is no matrix op");
    };
    let (input, weight) = (matrix.input, matrix.weight);
    let dtype = |value: ValueId| module[value].typ.dtype().map_or("", |dtype| &dtype.0);
    if let Some(taps) = module.taps(op).map_err(invalid)? {
        let groups = matrix.groups(module);
        // RTL: one counter of channels addresses the input and the output,
        // `src/dwc_unit/DwCUnit.h`.
        let channels = [module.shape(input)[1], module.shape(weight)[0]];
        let is_depthwise = groups > 1 && channels == [groups; 2];
        if groups > 1 && !(is_depthwise && hardware.has_depthwise_unit) {
            return none("no unit takes its groups");
        }
        let &[_, _, rows, columns] = &module.shape(input)[..] else {
            return none("its image is of another rank");
        };
        let image = [rows, columns];
        return match array_stride(image, taps.size, taps.stride, taps.padding, taps.dilation) {
            None => none("the array has no such window"),
            Some(_)
                if [input, weight]
                    .iter()
                    .all(|&own| array_takes(dtype(own), hardware)) =>
            {
                Ok(Some(MatrixOpUnit::Array))
            }
            Some(_) => none("the array does not take its dtypes"),
        };
    }
    let shape = module.shape(input);
    let ahead = &shape[..shape.len() - 1];
    let rows: i64 = match [ops::LINEAR, ops::LINEAR_MX].contains(&matrix_op.target) {
        true => ahead.iter().product(),
        false => ahead.last().copied().unwrap_or(1),
    };
    let is_sparse = match matrix_op.target.schema().position(OUTLIERS[0]) {
        Some(_) => matrix_op
            .arg::<Option<ValueId>>(OUTLIERS[0])
            .map_err(invalid)?
            .is_some(),
        None => false,
    };
    let chosen = choose_gemm_unit([dtype(input), dtype(weight)], rows, is_sparse, hardware);
    chosen.map_or_else(|| none("no unit takes its dtypes"), Ok)
}

/// The same for a GEMM of so many rows, by the dtypes of the input and the weight; None if
/// no unit takes them.
pub fn choose_gemm_unit(
    dtypes: [&str; 2],
    rows: i64,
    is_sparse: bool,
    hardware: &Hardware,
) -> Option<Option<MatrixOpUnit>> {
    let is_taken = dtypes.iter().all(|dtype| array_takes(dtype, hardware));
    if is_taken && (rows > 1 || is_sparse) {
        return Some(Some(MatrixOpUnit::Array));
    }
    // Its operands have the dtypes of the array. RTL: `src/Accelerator.h`.
    if is_taken && is_code(dtypes[1]) {
        return Some(Some(match hardware.has_matrix_vector_unit {
            true => MatrixOpUnit::MatrixVector,
            false => MatrixOpUnit::Array,
        }));
    }
    let is_computed = dtypes.into_iter().all(|dtype| hardware.vector_takes(dtype));
    is_computed.then_some(None)
}
