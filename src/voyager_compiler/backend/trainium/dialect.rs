//! What Trainium adds to the IR.
//!
//! * `matmul`, `conv2d`: what TensorE runs, each operand in the one order that it reads: what
//!   is summed over lies on the partitions.
//! * `sdpa`: a flash attention, its query and key `[.., elements of a head, tokens]`.
//! * `rms_norm`: of `[.., features, tokens]` over the features, on the partitions.
//! * `block_gemm`: the experts of a model. `transform()` makes it (`ops.py`), and the loop
//!   nest of its kernel takes its place.
//! * `tensor_scalar`: two ops that the instruction of this name computes, `(data op0 operand0)
//!   op1 operand1`, each operand a number or one value a row.
//! * `select_max`, `exp_sum`, `scale_add`, `diagonal`: what one instruction does in the nest
//!   of an attention. The scores with the lowest number for the keys, from `start` on, behind
//!   the `bound` of each row, and the maximum of each row; `exp(scale * scores + bias)` and the
//!   sum of each row; `data * scale + other`; a matrix with `value` on its diagonal.
//! * `gather_load`: row `i` of the tile `dst` is the block at `offsets` of row
//!   `positions[i]` of the buffer `src`. One DMA moves them all.
//! * `scatter_store`: the same back, from the tile `src` into the buffer `dst`.
//! * `psum`: the memory beside TensorE, where it writes.
//! * `engine`: of a dispatch, the engine that runs it if another one could; of one with a
//!   GEMM or conv, the one that takes its sums out of PSUM.
//! * `copies`: how many times a tile lies along the partitions. An engine reads what lies
//!   on its own partition only.
use crate::codegen::ir::matrix::MatrixOp;
use crate::codegen::ir::module::{fail, Arg, Module, Operation, Result, Space, Type, ValueId};
use crate::codegen::ir::ops::{self, Dialect, Target};
use std::sync::OnceLock;

/// The rows that one instruction works on, each on a partition of its own.
pub const PARTITIONS: i64 = 128;

const MATMUL: &str = "trainium.matmul";
const CONV2D: &str = "trainium.conv2d";
pub const PSUM: Space = Space::Own("trainium.psum");
pub const COPIES: &str = "trainium.copies";
/// Of an `alloc` in rows: how many columns of a partition each 128 rows take, if not those of
/// a row; in PSUM the columns of a bank.
pub const COLUMNS: &str = "trainium.columns";
pub const ENGINE: &str = "trainium.engine";

/// The ops of the dialect as targets, to compare with.
pub struct Targets {
    pub matmul: Target,
    pub conv2d: Target,
    pub sdpa: Target,
    /// The attention of a training step, which gives each row's maximum and sum too.
    pub sdpa_forward: Target,
    pub rms_norm: Target,
    pub block_gemm: Target,
    pub gather_load: Target,
    pub scatter_store: Target,
    pub select_max: Target,
    pub exp_sum: Target,
    pub scale_add: Target,
    pub tensor_scalar: Target,
    pub diagonal: Target,
}

pub fn targets() -> &'static Targets {
    static TARGETS: OnceLock<Targets> = OnceLock::new();
    let find = |name| Target::find(name).expect("an op of the dialect");
    TARGETS.get_or_init(|| Targets {
        matmul: find(MATMUL),
        conv2d: find(CONV2D),
        sdpa: find("trainium.sdpa"),
        sdpa_forward: find("trainium.sdpa_forward"),
        rms_norm: find("trainium.rms_norm"),
        block_gemm: find("trainium.block_gemm"),
        gather_load: find("trainium.gather_load"),
        scatter_store: find("trainium.scatter_store"),
        select_max: find("trainium.select_max"),
        exp_sum: find("trainium.exp_sum"),
        scale_add: find("trainium.scale_add"),
        tensor_scalar: find("trainium.tensor_scalar"),
        diagonal: find("trainium.diagonal"),
    })
}

pub const DIALECT: Dialect = Dialect {
    ops: &[
        (
            "trainium.block_gemm(Tensor input, Tensor weight, Tensor block_expert, \
             Tensor block_rows, Tensor block_count) -> Tensor",
            None,
        ),
        (
            "trainium.gather_load(Tensor src, Tensor(a!) dst, SymInt[] offsets, \
             Tensor positions) -> ()",
            Some(gather_load),
        ),
        (
            "trainium.scatter_store(Tensor src, Tensor(a!) dst, SymInt[] offsets, \
             Tensor positions) -> ()",
            Some(scatter_store),
        ),
        (
            "trainium.matmul(Tensor input, Tensor weight, Tensor? bias=None, *, \
             bool transpose_output=False) -> Tensor",
            None,
        ),
        (
            "trainium.conv2d(Tensor input, Tensor weight, Tensor? bias=None, \
             SymInt[2] stride=[1, 1], SymInt[2] padding=[0, 0]) -> Tensor",
            None,
        ),
        (
            "trainium.sdpa(Tensor query, Tensor key, Tensor value, Tensor? attn_mask=None, \
             float dropout_p=0.0, bool is_causal=False, *, float? scale=None, \
             bool enable_gqa=False, bool transpose_output=False) -> Tensor",
            None,
        ),
        (
            "trainium.sdpa_forward(Tensor query, Tensor key, Tensor value, \
             Tensor? attn_mask=None, float dropout_p=0.0, bool is_causal=False, *, \
             float? scale=None, bool enable_gqa=False, bool transpose_output=False) \
             -> (Tensor, Tensor, Tensor)",
            None,
        ),
        (
            "trainium.rms_norm(Tensor input, Tensor? weight=None, float? eps=None) -> Tensor",
            None,
        ),
        (
            "trainium.select_max(Tensor scores, Tensor? bound=None, int start=0, \
             float fill=0.0) -> (Tensor, Tensor)",
            None,
        ),
        (
            "trainium.exp_sum(Tensor scores, Tensor bias, float scale, ScalarType dtype) \
             -> (Tensor, Tensor)",
            None,
        ),
        (
            "trainium.scale_add(Tensor data, Tensor scale, Tensor other) -> Tensor",
            None,
        ),
        (
            "trainium.tensor_scalar(Tensor data, Tensor? operand0, Tensor? operand1, *, \
             str op0, str op1, ScalarType dtype, float number0=0., float number1=0., \
             bool reverse0=False, bool reverse1=False) -> Tensor",
            None,
        ),
        (
            "trainium.diagonal(int size, float value, ScalarType dtype) -> Tensor",
            None,
        ),
    ],
    matrix_ops: &[
        MatrixOp {
            op: MATMUL,
            input: ("input", "kr"),
            weight: ("weight", "kn"),
            result: "rn",
        },
        MatrixOp {
            op: CONV2D,
            input: ("input", "bkhw"),
            weight: ("weight", "khwn"),
            result: "bnhw",
        },
    ],
    pools: &[],
    in_place: &[
        "trainium.scale_add",
        "trainium.tensor_scalar",
        "trainium.rms_norm",
    ],
    spaces: &[PSUM],
    attributes: &[
        (ops::ALLOC, "int trainium.copies=1", copies),
        (ops::ALLOC, "int? trainium.columns=None", columns),
        (ops::DISPATCH, "str? trainium.engine=None", engine),
    ],
};

fn gather_load(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    rows_by_position(module, op, op.arg("dst")?, op.arg("src")?)
}

fn scatter_store(module: &Module, op: &Operation) -> Result<Vec<Type>> {
    rows_by_position(module, op, op.arg("src")?, op.arg("dst")?)
}

fn rows_by_position(
    module: &Module,
    op: &Operation,
    tile: ValueId,
    buffer: ValueId,
) -> Result<Vec<Type>> {
    let positions: ValueId = op.arg("positions")?;
    let lies = [tile, positions, buffer].map(|value| module[value].typ.space());
    let on_chip = Some(Space::Scratchpad);
    if lies != [on_chip, on_chip, Some(Space::Dram)] {
        return fail(format!(
            "rows go between a buffer in dram and a tile, with their positions on chip: {lies:?}"
        ));
    }
    let elements = |shape: &[i64]| shape.iter().product::<i64>();
    let shape = module.shape(tile);
    let block = op.arg::<Vec<&Arg>>("offsets")?.len();
    let has_block = block + 1 == module.shape(buffer).len() && block < shape.len();
    let rows = shape.len().saturating_sub(block);
    if !has_block || elements(&shape[..rows]) != elements(module.shape(positions)) {
        return fail("the tile has a row for each position, offsets a number for each dim of one");
    }
    Ok(vec![])
}

fn copies(_: &Module, op: &Operation) -> Result<()> {
    let (copies, size): (i64, Vec<i64>) = (op.arg(COPIES)?, op.arg("size")?);
    let rows: i64 = size.iter().rev().skip(1).product();
    if copies < 1 || copies * rows > PARTITIONS {
        return fail(format!(
            "{copies} copies of {rows} rows do not lie on {PARTITIONS} partitions"
        ));
    }
    Ok(())
}

fn engine(_: &Module, op: &Operation) -> Result<()> {
    match op.arg(ENGINE)? {
        None | Some("gpsimd" | "scalar") => Ok(()),
        Some(other) => fail(format!("no engine {other} to choose")),
    }
}

fn columns(_: &Module, op: &Operation) -> Result<()> {
    let (columns, size): (Option<i64>, Vec<i64>) = (op.arg(COLUMNS)?, op.arg("size")?);
    match columns {
        Some(columns) if columns < 1 || size.len() != 2 => fail("a tile is rows of columns"),
        _ => Ok(()),
    }
}
