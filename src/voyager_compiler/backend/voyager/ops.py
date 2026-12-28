"""Voyager's ops in the ``voyager`` op library: one for each unit that computes
GEMMs, convs or pools.

``layout.py`` writes them. An op says which unit runs it and in which order its
operands lie. ``K`` is the dim that is summed over, ``N`` the output features;
batch dims stand in front, as in ``aten.matmul``.

| Unit | Op | Operands | Result |
|---|---|---|---|
| systolic array | ``matmul``, ``matmul_mx`` | input ``[rows, K]``, weight \
``[K, N]`` | ``[rows, N]`` |
| array and sparse unit | ``matmul_mx_outlier`` | the same, and the input's \
outliers as a CSR | the same |
| array | ``conv2d``, ``conv2d_mx`` | input NHWC, weight HWIO | NHWC |
| matrix-vector unit | ``matvec``, ``matvec_mx`` | weight ``[N, K]``, input \
``[1, K]`` | ``[1, N]`` |
| depthwise unit | ``dw_conv2d``, ``dw_conv2d_mx`` | input NHWC, weight OIHW \
| NHWC |
| vector unit | ``max_pool2d``, ``avg_pool2d``, ``adaptive_avg_pool2d`` | NHWC \
| NHWC |

A GEMM on the vector unit is ``aten.mul``, ``aten.sum`` and ``aten.add``. The
``_mx`` ops read codes with a scale for each block; a scale lies as its operand
does. ``out_dtype`` is the dtype of the result, as in ``quantized_ops.linear``.
"""

import functools

import torch

from voyager_compiler.codegen.node_info import (
    register_compute_op,
    register_matrix_op,
)
from voyager_compiler.ops import (
    HWIO_TO_OIHW,
    NCHW_TO_NHWC,
    NHWC_TO_NCHW,
)

aten = torch.ops.aten
quantized_ops = torch.ops.quantized_ops

# The library's handle must stay alive for its registrations to persist.
_LIBRARY = torch.library.Library("voyager", "FRAGMENT")

_WINDOW = "SymInt[2] stride=1, SymInt[2] padding=0"
_SCALES = (
    "Tensor? input_scale=None, Tensor? weight_scale=None, "
    "int? block_size=None, Tensor? input_code=None, Tensor? weight_code=None"
)
_OUT = "ScalarType? out_dtype=None) -> Tensor"
_SCHEMAS = (
    f"matmul(Tensor input, Tensor weight, Tensor? bias=None, *, {_OUT}",
    "matmul_mx(Tensor input, Tensor weight, Tensor? bias=None, *, "
    f"{_SCALES}, Tensor? alpha=None, {_OUT}",
    "matmul_mx_outlier(Tensor input, Tensor weight, Tensor A_data, "
    "Tensor A_indices, Tensor A_indptr, Tensor? bias=None, *, "
    f"{_SCALES}, Tensor? alpha=None, {_OUT}",
    f"matvec(Tensor weight, Tensor input, Tensor? bias=None, *, {_OUT}",
    "matvec_mx(Tensor weight, Tensor input, Tensor? bias=None, *, "
    f"{_SCALES}, Tensor? alpha=None, {_OUT}",
    "conv2d(Tensor input, Tensor weight, Tensor? bias=None, "
    f"{_WINDOW}, *, {_OUT}",
    "conv2d_mx(Tensor input, Tensor weight, Tensor? bias=None, "
    f"{_WINDOW}, *, {_SCALES}, {_OUT}",
    "dw_conv2d(Tensor input, Tensor weight, Tensor? bias=None, "
    f"{_WINDOW}, *, {_OUT}",
    "dw_conv2d_mx(Tensor input, Tensor weight, Tensor? bias=None, "
    f"{_WINDOW}, *, {_SCALES}, {_OUT}",
    "max_pool2d(Tensor input, int[2] kernel_size, int[2] stride=[], "
    "int[2] padding=0, int[2] dilation=1, bool ceil_mode=False) -> Tensor",
    "avg_pool2d(Tensor input, int[2] kernel_size, int[2] stride=[], "
    "int[2] padding=0, bool ceil_mode=False, bool count_include_pad=True, "
    "int? divisor_override=None) -> Tensor",
    "adaptive_avg_pool2d(Tensor input, SymInt[2] output_size) -> Tensor",
)
for _schema in _SCHEMAS:
    _LIBRARY.define(_schema)


def _implements(name):
    """Registers a function as what ``voyager.<name>`` computes. It calls other
    ops only, which fake tensors run too."""
    return torch.library.impl(_LIBRARY, name, "CompositeExplicitAutograd")


def _gemm(input, weight, bias, weight_order, scaled="", **options):
    """A GEMM, by the op that takes its weight in PyTorch's order.

    Args:
        input: ``[..., rows, K]``.
        weight: The weight.
        bias: ``[N]``, or None.
        weight_order: ``"kn"`` or ``"nk"``.
        scaled: ``"_mx"`` for codes with scales.
        **options: The other arguments of that op.
    """
    is_linear = weight.dim() == 2
    if weight_order != ("nk" if is_linear else "kn"):
        weight = weight.mT
        if options.get("weight_scale") is not None:
            options["weight_scale"] = options["weight_scale"].mT
    if is_linear:
        op = getattr(quantized_ops, f"linear{scaled}")
        return op(input, weight, bias, **options)
    out = getattr(quantized_ops, f"matmul{scaled}")(input, weight, **options)
    return out if bias is None else out + bias


@_implements("matmul")
def _matmul(input, weight, bias=None, *, out_dtype=None):
    return _gemm(input, weight, bias, "kn", out_dtype=out_dtype)


@_implements("matmul_mx")
def _matmul_mx(input, weight, bias=None, **options):
    return _gemm(input, weight, bias, "kn", "_mx", **options)


@_implements("matmul_mx_outlier")
def _matmul_mx_outlier(
    input, weight, A_data, A_indices, A_indptr, bias=None, **options
):
    options.update(A_data=A_data, A_indices=A_indices, A_indptr=A_indptr)
    return _gemm(input, weight, bias, "kn", "_mx", **options)


@_implements("matvec")
def _matvec(weight, input, bias=None, *, out_dtype=None):
    return _gemm(input, weight, bias, "nk", out_dtype=out_dtype)


@_implements("matvec_mx")
def _matvec_mx(weight, input, bias=None, **options):
    return _gemm(input, weight, bias, "nk", "_mx", **options)


def _conv(
    op,
    is_dense,
    input,
    weight,
    bias=None,
    stride=(1, 1),
    padding=(0, 0),
    **options,
):
    """Conv ``op``, which takes PyTorch's order, on NHWC maps: over all input
    channels (``is_dense``), or each on its own."""
    weight_dims = HWIO_TO_OIHW if is_dense else (0, 1, 2, 3)
    orders = {"input_scale": NHWC_TO_NCHW, "weight_scale": weight_dims}
    for name, dims in orders.items():
        if options.get(name) is not None:
            options[name] = options[name].permute(dims)
    out = op(
        input.permute(NHWC_TO_NCHW),
        weight.permute(weight_dims),
        bias,
        stride,
        padding,
        groups=1 if is_dense else input.shape[-1],
        **options,
    )
    return out.permute(NCHW_TO_NHWC)


for _name in ("conv2d", "conv2d_mx"):
    _op = getattr(quantized_ops, _name)
    _implements(_name)(functools.partial(_conv, _op, True))
    _implements(f"dw_{_name}")(functools.partial(_conv, _op, False))


def _pool(op, input, *args):
    """A pool of PyTorch's on an NHWC image."""
    return op(input.permute(NHWC_TO_NCHW), *args).permute(NCHW_TO_NHWC)


for _name in ("max_pool2d", "avg_pool2d", "adaptive_avg_pool2d"):
    _implements(_name)(functools.partial(_pool, getattr(aten, _name)))


voyager = torch.ops.voyager
MATMUL = voyager.matmul.default
MATMUL_MX = voyager.matmul_mx.default
MATMUL_MX_OUTLIER = voyager.matmul_mx_outlier.default
MATVEC = voyager.matvec.default
MATVEC_MX = voyager.matvec_mx.default
CONV2D = voyager.conv2d.default
CONV2D_MX = voyager.conv2d_mx.default
DW_CONV2D = voyager.dw_conv2d.default
DW_CONV2D_MX = voyager.dw_conv2d_mx.default
MAX_POOL2D = voyager.max_pool2d.default
AVG_POOL2D = voyager.avg_pool2d.default
ADAPTIVE_AVG_POOL2D = voyager.adaptive_avg_pool2d.default

for _op in (MATMUL, MATMUL_MX, MATMUL_MX_OUTLIER):
    register_matrix_op(_op, input="rk", weight="kn", result="rn")
for _op in (MATVEC, MATVEC_MX):
    register_matrix_op(_op, input="rk", weight="nk", result="rn")
for _op in (
    CONV2D,
    CONV2D_MX,
    DW_CONV2D,
    DW_CONV2D_MX,
    MAX_POOL2D,
    AVG_POOL2D,
    ADAPTIVE_AVG_POOL2D,
):
    register_compute_op(_op)
