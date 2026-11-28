"""Custom operator registrations and the layouts they work in.

Importing this package defines the ``quantized_ops`` torch.library: the
decomposed quantize / dequantize / microscaling ops, plus the
hardware-layout forms of the aten operators the data-layout passes
retarget.  Import it for that side effect before referencing any
``torch.ops.quantized_ops.*`` target — the op namespace resolves lazily, so
a missing registration surfaces at call time, not at import.  The
fake-quant and calibration ops are not hardware ops; they live in
``quantization.ops``.
"""

from voyager_compiler.ops.layout import (
    DEFAULT_GEMM_LAYOUT,
    DEFAULT_TENSOR_LAYOUT,
    GEMM_LAYOUTS,
    GEMM_WEIGHT_LAYOUTS,
    GEMV_LAYOUTS,
    HWIO_TO_OIHW,
    NCHW_TO_NHWC,
    NHWC_OP_VARIANTS,
    NHWC_TO_NCHW,
    OIHW_TO_HWIO,
    TENSOR_LAYOUTS,
    is_conv2d,
    is_gemm_op,
    is_linear,
    is_matmul,
    project,
    unproject,
)
from voyager_compiler.ops.quantized import (
    EAGER_NUMERICS,
    HADAMARD_SIZE,
    QMAP_SIZE,
    calculate_mx_qparam,
    compile_like_eager,
    compiled_on_gpu,
    dequantize,
    filter_outlier,
    hadamard_rotate,
    qmap_levels,
    quantize,
    quantize_mx,
    quantize_mx_outlier,
    quantize_mx_transpose,
    quantized_ops_lib,
    repeat_per_block,
    slice_csr_tensor,
    spmm_csr,
    vmap,
)

__all__ = [
    "DEFAULT_GEMM_LAYOUT",
    "DEFAULT_TENSOR_LAYOUT",
    "EAGER_NUMERICS",
    "GEMM_LAYOUTS",
    "GEMM_WEIGHT_LAYOUTS",
    "GEMV_LAYOUTS",
    "HADAMARD_SIZE",
    "QMAP_SIZE",
    "HWIO_TO_OIHW",
    "NCHW_TO_NHWC",
    "NHWC_OP_VARIANTS",
    "NHWC_TO_NCHW",
    "OIHW_TO_HWIO",
    "TENSOR_LAYOUTS",
    "calculate_mx_qparam",
    "compile_like_eager",
    "compiled_on_gpu",
    "dequantize",
    "filter_outlier",
    "hadamard_rotate",
    "is_conv2d",
    "is_gemm_op",
    "is_linear",
    "is_matmul",
    "project",
    "qmap_levels",
    "quantize",
    "quantize_mx",
    "quantize_mx_outlier",
    "quantize_mx_transpose",
    "quantized_ops_lib",
    "repeat_per_block",
    "slice_csr_tensor",
    "spmm_csr",
    "unproject",
    "vmap",
]
