"""The GEMMs and convs that say the dtype of their result.

``quantized_ops.linear``, ``matmul``, ``grouped_mm`` and ``conv2d`` are aten's
ops with an ``out_dtype``, which quantization needs.  ``is_conv2d``,
``is_linear``, ``is_matmul``, ``is_grouped_mm`` and ``is_gemm_op`` tell a node
of each GEMM kind under any of its targets: the aten op, its form here and its
microscaling form
(``quantized``).  A backend writes its own ops in place of them
(``Backend.transform``), each of which reads its operands in one order.

This module is a leaf (it imports only torch): the ops are registered
the moment ``quantized`` imports it, before any module that references
``torch.ops.quantized_ops.conv2d`` etc. at import time can load.
"""

import torch

NCHW_TO_NHWC = (0, 2, 3, 1)
NHWC_TO_NCHW = (0, 3, 1, 2)
OIHW_TO_HWIO = (2, 3, 1, 0)
HWIO_TO_OIHW = (3, 2, 0, 1)


# The ops join the ``quantized_ops`` namespace ``quantized.py`` owns
# (a FRAGMENT extends it; the handle must stay alive for the
# registrations to persist).
_QUANTIZED_OPS_FRAGMENT = torch.library.Library("quantized_ops", "FRAGMENT")


# aten's ``conv2d``, ``linear``, ``matmul`` and ``_grouped_mm``.  ``out_dtype``,
# when given, is the dtype the product is summed in float32 and returned in, as
# a GEMM writing an accumulator does; unset, the product is the inputs' dtype.
_QUANTIZED_OPS_FRAGMENT.define(
    "conv2d(Tensor input, Tensor weight, Tensor? bias=None, "
    "SymInt[2] stride=[1, 1], SymInt[2] padding=[0, 0], "
    "SymInt[2] dilation=[1, 1], SymInt groups=1, *, "
    "ScalarType? out_dtype=None) -> Tensor"
)
_QUANTIZED_OPS_FRAGMENT.define(
    "linear(Tensor input, Tensor weight, Tensor? bias=None, *, "
    "ScalarType? out_dtype=None) -> Tensor"
)
_QUANTIZED_OPS_FRAGMENT.define(
    "matmul(Tensor self, Tensor other, *, ScalarType? out_dtype=None) "
    "-> Tensor"
)
_QUANTIZED_OPS_FRAGMENT.define(
    "grouped_mm(Tensor input, Tensor weight, Tensor offs, *, "
    "ScalarType? out_dtype=None) -> Tensor"
)


def _summed_in_float32(aten_op, tensors, arguments, out_dtype):
    """``aten_op`` of ``tensors`` (None for a bias that is not there) and its
    other ``arguments``, computed in float32 and returned in ``out_dtype``, if
    one is given."""
    if out_dtype is None:
        return aten_op(*tensors, *arguments)
    tensors = [
        # A float64 one stays: the check of rounding computes in it.
        None if t is None else t.to(torch.promote_types(t.dtype, torch.float32))
        for t in tensors
    ]
    return aten_op(*tensors, *arguments).to(out_dtype)


@torch.library.impl(
    _QUANTIZED_OPS_FRAGMENT, "conv2d", "CompositeExplicitAutograd"
)
def _conv2d(
    input,
    weight,
    bias=None,
    stride=(1, 1),
    padding=(0, 0),
    dilation=(1, 1),
    groups=1,
    *,
    out_dtype=None,
):
    return _summed_in_float32(
        torch.ops.aten.conv2d,
        (input, weight, bias),
        (stride, padding, dilation, groups),
        out_dtype,
    )


@torch.library.impl(
    _QUANTIZED_OPS_FRAGMENT, "linear", "CompositeExplicitAutograd"
)
def _linear(input, weight, bias=None, *, out_dtype=None):
    return _summed_in_float32(
        torch.ops.aten.linear, (input, weight, bias), (), out_dtype
    )


@torch.library.impl(
    _QUANTIZED_OPS_FRAGMENT, "matmul", "CompositeExplicitAutograd"
)
def _matmul(input, other, *, out_dtype=None):
    return _summed_in_float32(
        torch.ops.aten.matmul, (input, other), (), out_dtype
    )


@torch.library.impl(
    _QUANTIZED_OPS_FRAGMENT, "grouped_mm", "CompositeExplicitAutograd"
)
def _grouped_mm(input, weight, offs, *, out_dtype=None):
    """The rows ``offs[e - 1]:offs[e]`` of ``input`` by ``weight[e]``; with one
    matrix ``weight`` those columns of ``input`` by these rows of it, a result
    for each group."""
    return _summed_in_float32(
        torch.ops.aten._grouped_mm, (input, weight), (offs,), out_dtype
    )


@torch.library.register_fake("quantized_ops::grouped_mm")
def _(input, weight, offs, *, out_dtype=None):
    # That of aten takes bfloat16 alone.
    shape = input.shape[0], weight.shape[-1]
    if weight.dim() == 2:
        # Each group is some of the reduction, and gives a matrix of its own.
        shape = offs.shape[0], *shape
    return input.new_empty(shape, dtype=out_dtype or input.dtype)


def is_conv2d(node) -> bool:
    """Whether ``node`` is a conv2d: the aten op, its form here or its
    microscaling form (``conv2d_mx``)."""
    return node.target in [
        torch.ops.aten.conv2d.default,
        torch.ops.quantized_ops.conv2d.default,
        torch.ops.quantized_ops.conv2d_mx.default,
    ]


def is_linear(node) -> bool:
    """Whether ``node`` is a linear: the aten op, its form here or its
    microscaling form (``linear_mx``)."""
    return node.target in [
        torch.ops.aten.linear.default,
        torch.ops.quantized_ops.linear.default,
        torch.ops.quantized_ops.linear_mx.default,
    ]


def is_matmul(node) -> bool:
    """Whether ``node`` is a matmul: the aten op, its form here or its
    microscaling form (``matmul_mx``)."""
    return node.target in [
        torch.ops.aten.matmul.default,
        torch.ops.quantized_ops.matmul.default,
        torch.ops.quantized_ops.matmul_mx.default,
    ]


def is_grouped_mm(node) -> bool:
    """Whether ``node`` multiplies each group of rows by a matrix of its own,
    as the experts of a mixture do: the aten op, its form here or its
    microscaling form (``grouped_mm_mx``)."""
    return node.target in [
        torch.ops.aten._grouped_mm.default,
        torch.ops.quantized_ops.grouped_mm.default,
        torch.ops.quantized_ops.grouped_mm_mx.default,
    ]


def is_gemm_op(node) -> bool:
    """Whether ``node`` is a GEMM of any kind that a unit takes as it stands: a
    conv2d, a linear or a matmul (``is_conv2d``, ``is_linear``,
    ``is_matmul``)."""
    return is_conv2d(node) or is_linear(node) or is_matmul(node)
