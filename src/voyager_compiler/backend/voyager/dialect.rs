//! What Voyager adds to the IR: one op for each unit that computes GEMMs, convs or pools,
//! its operands in the one order that the unit reads. `layout.py` writes them, `ops.py` has
//! what they compute. The vector unit's GEMMs are `aten.mul`, `aten.sum` and `aten.add`.
use crate::codegen::ir::folds::{Join, Pool};
use crate::codegen::ir::matrix::MatrixOp;
use crate::codegen::ir::ops::{Dialect, Target};
use crate::codegen::plan::MatrixOpUnit;

pub const MATMUL: &str = "voyager.matmul";
pub const MATMUL_MX: &str = "voyager.matmul_mx";
pub const MATVEC: &str = "voyager.matvec";
pub const MATVEC_MX: &str = "voyager.matvec_mx";
const MATMUL_MX_OUTLIER: &str = "voyager.matmul_mx_outlier";
const CONV2D: &str = "voyager.conv2d";
const CONV2D_MX: &str = "voyager.conv2d_mx";
const DW_CONV2D: &str = "voyager.dw_conv2d";
const DW_CONV2D_MX: &str = "voyager.dw_conv2d_mx";

/// On the array: `[rows, K]` by `[K, N]`.
const fn matmul(op: &'static str) -> MatrixOp {
    MatrixOp {
        op,
        input: ("input", "rk"),
        weight: ("weight", "kn"),
        result: "rn",
    }
}

/// On the matrix-vector unit: one row, by `[N, K]`.
const fn matvec(op: &'static str) -> MatrixOp {
    MatrixOp {
        op,
        input: ("input", "rk"),
        weight: ("weight", "nk"),
        result: "rn",
    }
}

/// Of maps that lie NHWC.
const fn conv(op: &'static str, weight: &'static str) -> MatrixOp {
    MatrixOp {
        op,
        input: ("input", "bhwk"),
        weight: ("weight", weight),
        result: "bhwn",
    }
}

const fn pool(op: &'static str, how: Join) -> Pool {
    let order = "hwk";
    Pool { op, how, order }
}

pub const DIALECT: Dialect = Dialect {
    ops: &[
        (
            "voyager.matmul(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor",
            None,
        ),
        (
            "voyager.matmul_mx(Tensor input, Tensor weight, Tensor? bias=None, *, \
             Tensor? input_scale=None, Tensor? weight_scale=None, int? block_size=None, \
             Tensor? input_code=None, Tensor? weight_code=None, Tensor? alpha=None) -> Tensor",
            None,
        ),
        (
            "voyager.matmul_mx_outlier(Tensor input, Tensor weight, Tensor A_data, \
             Tensor A_indices, Tensor A_indptr, Tensor? bias=None, *, \
             Tensor? input_scale=None, Tensor? weight_scale=None, int? block_size=None, \
             Tensor? input_code=None, Tensor? weight_code=None, Tensor? alpha=None) -> Tensor",
            None,
        ),
        (
            "voyager.matvec(Tensor weight, Tensor input, Tensor? bias=None) -> Tensor",
            None,
        ),
        (
            "voyager.matvec_mx(Tensor weight, Tensor input, Tensor? bias=None, *, \
             Tensor? input_scale=None, Tensor? weight_scale=None, int? block_size=None, \
             Tensor? input_code=None, Tensor? weight_code=None, Tensor? alpha=None) -> Tensor",
            None,
        ),
        (
            "voyager.conv2d(Tensor input, Tensor weight, Tensor? bias=None, \
             SymInt[2] stride=1, SymInt[2] padding=0) -> Tensor",
            None,
        ),
        (
            "voyager.conv2d_mx(Tensor input, Tensor weight, Tensor? bias=None, \
             SymInt[2] stride=1, SymInt[2] padding=0, *, \
             Tensor? input_scale=None, Tensor? weight_scale=None, int? block_size=None, \
             Tensor? input_code=None, Tensor? weight_code=None) -> Tensor",
            None,
        ),
        (
            "voyager.dw_conv2d(Tensor input, Tensor weight, Tensor? bias=None, \
             SymInt[2] stride=1, SymInt[2] padding=0) -> Tensor",
            None,
        ),
        (
            "voyager.dw_conv2d_mx(Tensor input, Tensor weight, Tensor? bias=None, \
             SymInt[2] stride=1, SymInt[2] padding=0, *, \
             Tensor? input_scale=None, Tensor? weight_scale=None, int? block_size=None, \
             Tensor? input_code=None, Tensor? weight_code=None) -> Tensor",
            None,
        ),
        (
            "voyager.max_pool2d(Tensor input, int[2] kernel_size, int[2] stride=[], \
             int[2] padding=0, int[2] dilation=1, bool ceil_mode=False) -> Tensor",
            None,
        ),
        (
            "voyager.avg_pool2d(Tensor input, int[2] kernel_size, int[2] stride=[], \
             int[2] padding=0, bool ceil_mode=False, bool count_include_pad=True, \
             int? divisor_override=None) -> Tensor",
            None,
        ),
        (
            "voyager.adaptive_avg_pool2d(Tensor input, SymInt[2] output_size) -> Tensor",
            None,
        ),
    ],
    matrix_ops: &[
        matmul(MATMUL),
        matmul(MATMUL_MX),
        matmul(MATMUL_MX_OUTLIER),
        matvec(MATVEC),
        matvec(MATVEC_MX),
        conv(CONV2D, "hwkn"),
        conv(CONV2D_MX, "hwkn"),
        conv(DW_CONV2D, "nkhw"),
        conv(DW_CONV2D_MX, "nkhw"),
    ],
    in_place: &[],
    pools: &[
        pool("voyager.max_pool2d", Join::Max),
        pool("voyager.avg_pool2d", Join::Mean),
        pool("voyager.adaptive_avg_pool2d", Join::Mean),
    ],
    spaces: &[],
    attributes: &[],
};

/// The unit that a GEMM or a conv names; None for one of PyTorch's, which the CPU runs. A
/// depthwise conv is planned and priced as if the array ran it.
pub fn unit_of(target: Target) -> Option<MatrixOpUnit> {
    match target.schema().matrix?.op {
        MATVEC | MATVEC_MX => Some(MatrixOpUnit::MatrixVector),
        MATMUL | MATMUL_MX | MATMUL_MX_OUTLIER => Some(MatrixOpUnit::Array),
        CONV2D | CONV2D_MX | DW_CONV2D | DW_CONV2D_MX => Some(MatrixOpUnit::Array),
        _ => None,
    }
}

pub fn is_depthwise(target: Target) -> bool {
    let own = target.schema().matrix.map(|own| own.op);
    matches!(own, Some(DW_CONV2D | DW_CONV2D_MX))
}

/// Whether the sparse unit adds the outliers of its input.
pub fn is_sparse(target: Target) -> bool {
    let own = target.schema().matrix;
    own.is_some_and(|own| own.op == MATMUL_MX_OUTLIER)
}

/// Whether it is a pool that the vector unit runs.
pub fn has_pool(target: Target) -> bool {
    let own = target.schema().pool;
    own.is_some_and(|own| DIALECT.pools.iter().any(|pool| pool.op == own.op))
}
