"""Voyager's op set, and which of its ops compute and which elementwise.

``transform()`` lowers every graph to Voyager's op set: core ATen plus the
ops kept whole (``export_utils.KEPT_OPS``, ``OPTIONAL_OPS``), with the
``copy_`` storing a buffer back and the scalar assertion a builder keeps.
An op is **compute** when it performs arithmetic -- a kernel, not data
movement -- and **elementwise** when it computes each output element from
the elements at the same position of its operands; elementwise is a subset
of compute.  The sets are written here, by class.
"""

import functools

import torch
from torch._ops import OpOverload
from torch.fx import Node

from voyager_compiler.export_utils import KEPT_OPS, OPTIONAL_OPS

# Core ATen ops computing one output element from the elements at the
# same position of their operands.
CORE_ELEMENTWISE = frozenset(
    {
        torch.ops.aten.abs.default,
        torch.ops.aten.acos.default,
        torch.ops.aten.acosh.default,
        torch.ops.aten.add.Scalar,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.asin.default,
        torch.ops.aten.asinh.default,
        torch.ops.aten.atan.default,
        torch.ops.aten.atan2.default,
        torch.ops.aten.atan2.out,
        torch.ops.aten.atanh.default,
        torch.ops.aten.bitwise_and.Scalar,
        torch.ops.aten.bitwise_and.Tensor,
        torch.ops.aten.bitwise_not.default,
        torch.ops.aten.bitwise_or.Scalar,
        torch.ops.aten.bitwise_or.Tensor,
        torch.ops.aten.bitwise_xor.Scalar,
        torch.ops.aten.bitwise_xor.Tensor,
        torch.ops.aten.ceil.default,
        torch.ops.aten.clamp.Tensor,
        torch.ops.aten.clamp.default,
        torch.ops.aten.cos.default,
        torch.ops.aten.cosh.default,
        torch.ops.aten.div.Scalar,
        torch.ops.aten.div.Scalar_mode,
        torch.ops.aten.div.Tensor,
        torch.ops.aten.div.Tensor_mode,
        torch.ops.aten.elu.default,
        torch.ops.aten.eq.Scalar,
        torch.ops.aten.eq.Tensor,
        torch.ops.aten.erf.default,
        torch.ops.aten.exp.default,
        torch.ops.aten.expm1.default,
        torch.ops.aten.floor.default,
        torch.ops.aten.fmod.Scalar,
        torch.ops.aten.fmod.Tensor,
        torch.ops.aten.ge.Scalar,
        torch.ops.aten.ge.Tensor,
        torch.ops.aten.gelu.default,
        torch.ops.aten.gt.Scalar,
        torch.ops.aten.gt.Tensor,
        torch.ops.aten.hardtanh.default,
        torch.ops.aten.isinf.default,
        torch.ops.aten.isnan.default,
        torch.ops.aten.le.Scalar,
        torch.ops.aten.le.Tensor,
        torch.ops.aten.leaky_relu.default,
        torch.ops.aten.log.default,
        torch.ops.aten.log10.default,
        torch.ops.aten.log1p.default,
        torch.ops.aten.log2.default,
        torch.ops.aten.logical_and.default,
        torch.ops.aten.logical_not.default,
        torch.ops.aten.logical_or.default,
        torch.ops.aten.logical_xor.default,
        torch.ops.aten.lt.Scalar,
        torch.ops.aten.lt.Tensor,
        torch.ops.aten.maximum.default,
        torch.ops.aten.minimum.default,
        torch.ops.aten.mul.Scalar,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.native_dropout.default,
        torch.ops.aten.ne.Scalar,
        torch.ops.aten.ne.Tensor,
        torch.ops.aten.neg.default,
        torch.ops.aten.pow.Scalar,
        torch.ops.aten.pow.Tensor_Scalar,
        torch.ops.aten.pow.Tensor_Tensor,
        torch.ops.aten.reciprocal.default,
        torch.ops.aten.relu.default,
        torch.ops.aten.remainder.Scalar,
        torch.ops.aten.remainder.Tensor,
        torch.ops.aten.round.default,
        torch.ops.aten.rsqrt.default,
        torch.ops.aten.sigmoid.default,
        torch.ops.aten.sign.default,
        torch.ops.aten.sin.default,
        torch.ops.aten.sinh.default,
        torch.ops.aten.sqrt.default,
        torch.ops.aten.sub.Scalar,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.tan.default,
        torch.ops.aten.tanh.default,
        torch.ops.aten.trunc.default,
        torch.ops.aten.where.self,
    }
)

# Core ATen ops computing otherwise: reductions, GEMMs, convolutions, pools,
# norms, scans, sorts.
CORE_COMPUTE = frozenset(
    {
        torch.ops.aten._adaptive_avg_pool2d.default,
        torch.ops.aten._adaptive_avg_pool2d_backward.default,
        torch.ops.aten._adaptive_avg_pool3d.default,
        torch.ops.aten._cdist_forward.default,
        torch.ops.aten._embedding_bag.default,
        torch.ops.aten._fft_c2r.default,
        torch.ops.aten._fft_r2c.default,
        torch.ops.aten._log_softmax.default,
        torch.ops.aten._native_batch_norm_legit.default,
        torch.ops.aten._native_batch_norm_legit.no_stats,
        torch.ops.aten._native_batch_norm_legit_no_training.default,
        torch.ops.aten._pdist_forward.default,
        torch.ops.aten._softmax.default,
        torch.ops.aten.adaptive_avg_pool1d.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.amax.default,
        torch.ops.aten.amin.default,
        torch.ops.aten.any.default,
        torch.ops.aten.any.dim,
        torch.ops.aten.any.dims,
        torch.ops.aten.argmax.default,
        torch.ops.aten.argmin.default,
        torch.ops.aten.avg_pool1d.default,
        torch.ops.aten.avg_pool2d.default,
        torch.ops.aten.avg_pool2d_backward.default,
        torch.ops.aten.avg_pool3d.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.convolution.default,
        torch.ops.aten.convolution_backward.default,
        torch.ops.aten.cumsum.default,
        torch.ops.aten.embedding_dense_backward.default,
        torch.ops.aten.grid_sampler_2d.default,
        torch.ops.aten.max.dim,
        torch.ops.aten.max_pool2d_with_indices.default,
        torch.ops.aten.max_pool2d_with_indices_backward.default,
        torch.ops.aten.max_pool3d_with_indices.default,
        torch.ops.aten.mean.default,
        torch.ops.aten.mean.dim,
        torch.ops.aten.min.dim,
        torch.ops.aten.mm.default,
        torch.ops.aten.native_group_norm.default,
        torch.ops.aten.native_group_norm_backward.default,
        torch.ops.aten.native_layer_norm.default,
        torch.ops.aten.native_layer_norm_backward.default,
        torch.ops.aten.prod.default,
        torch.ops.aten.prod.dim_int,
        torch.ops.aten.sort.default,
        torch.ops.aten.sum.dim_IntList,
        torch.ops.aten.topk.default,
        torch.ops.aten.upsample_bilinear2d.vec,
        torch.ops.aten.var.correction,
        torch.ops.aten.var.dim,
    }
)

# Core ATen ops computing nothing: views, copies, gathers, scatters,
# constant generators.
CORE_DATA_MOVEMENT = frozenset(
    {
        torch.ops.aten._local_scalar_dense.default,
        torch.ops.aten._to_copy.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.arange.start_step,
        torch.ops.aten.as_strided.default,
        torch.ops.aten.cat.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.col2im.default,
        torch.ops.aten.constant_pad_nd.default,
        torch.ops.aten.copy.default,
        torch.ops.aten.diagonal.default,
        torch.ops.aten.embedding.default,
        torch.ops.aten.empty.memory_format,
        torch.ops.aten.empty_strided.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.fill.Scalar,
        torch.ops.aten.flip.default,
        torch.ops.aten.full.default,
        torch.ops.aten.full_like.default,
        torch.ops.aten.gather.default,
        torch.ops.aten.index.Tensor,
        torch.ops.aten.index_put.default,
        torch.ops.aten.index_select.default,
        torch.ops.aten.masked_scatter.default,
        torch.ops.aten.nonzero.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.rand.default,
        torch.ops.aten.randn.default,
        torch.ops.aten.randperm.default,
        torch.ops.aten.reflection_pad1d.default,
        torch.ops.aten.reflection_pad2d.default,
        torch.ops.aten.reflection_pad3d.default,
        torch.ops.aten.repeat.default,
        torch.ops.aten.replication_pad2d.default,
        torch.ops.aten.replication_pad3d.default,
        torch.ops.aten.resize_.default,
        torch.ops.aten.scalar_tensor.default,
        torch.ops.aten.scatter.src,
        torch.ops.aten.scatter.value,
        torch.ops.aten.scatter_add.default,
        torch.ops.aten.scatter_reduce.two,
        torch.ops.aten.select.int,
        torch.ops.aten.select_scatter.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.slice_scatter.default,
        torch.ops.aten.split_with_sizes.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.sym_is_contiguous.default,
        torch.ops.aten.sym_numel.default,
        torch.ops.aten.sym_size.int,
        torch.ops.aten.sym_storage_offset.default,
        torch.ops.aten.sym_stride.int,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.upsample_nearest2d.vec,
        torch.ops.aten.view.default,
    }
)

# ``export_utils.KEPT_OPS`` and ``OPTIONAL_OPS``, by class.
KEPT_ELEMENTWISE = frozenset(
    {
        torch.ops.aten.addcdiv.default,
        torch.ops.aten.addcmul.default,
        torch.ops.aten.hardsigmoid.default,
        torch.ops.aten.hardswish.default,
        torch.ops.aten.lerp.Scalar,
        torch.ops.aten.mish.default,
        torch.ops.aten.rsub.Scalar,
        torch.ops.aten.rsub.Tensor,
        torch.ops.aten.silu.default,
        torch.ops.aten.softplus.default,
    }
)


KEPT_COMPUTE = frozenset(
    {
        torch.ops.aten._grouped_mm.default,
        torch.ops.aten.adaptive_avg_pool2d.default,
        torch.ops.aten.batch_norm.default,
        torch.ops.aten.conv1d.default,
        torch.ops.aten.conv2d.default,
        torch.ops.aten.group_norm.default,
        torch.ops.aten.histc.default,
        torch.ops.aten.layer_norm.default,
        torch.ops.aten.linear.default,
        torch.ops.aten.matmul.default,
        torch.ops.aten.max_pool2d.default,
        torch.ops.aten.min.default,
        torch.ops.aten.rms_norm.default,
        torch.ops.aten.scaled_dot_product_attention.default,
        torch.ops.aten.softmax.int,
    }
)


# Outside core ATen but in a lowered graph: the copy of a buffer's final
# contents back into it (``functionalize_buffer_writes``), and the scalar
# assertion a builder's traced nest keeps.  Neither computes.
_BUFFER_WRITE_AND_ASSERTION = frozenset(
    {
        torch.ops.aten.copy_.default,
        torch.ops.aten._assert_scalar.default,
    }
)

# The scalar ``where`` overloads ``scalarize_single_elements`` writes after
# the lowering: elementwise, outside the op set.
_SCALAR_WHERE = frozenset(
    {
        torch.ops.aten.where.ScalarOther,
        torch.ops.aten.where.ScalarSelf,
    }
)

# Our ``quantized_ops``, by name: they register when the package imports,
# after this module is read, so they are resolved on first use.
_QUANTIZED_COMPUTE_OPS = (
    "conv2d",
    "conv2d_mx",
    "gather_blocks",
    "grouped_mm",
    "grouped_mm_mx",
    "linear",
    "linear_mx",
    "matmul",
    "matmul_mx",
    "quantize_affine",
    "quantize_mx",
    "quantize_mx_outlier",
    "scatter_blocks",
    "sdpa_mx",
    "spmm_csr",
)
_QUANTIZED_ELEMENTWISE_OPS = ("dequantize", "quantize", "vmap")

# The core ATen ops and the kept ops, the ones ``transform()`` lowers to.
CORE_OPS = CORE_ELEMENTWISE | CORE_COMPUTE | CORE_DATA_MOVEMENT
_OP_SET = CORE_OPS | KEPT_OPS | OPTIONAL_OPS | _BUFFER_WRITE_AND_ASSERTION
# The namespaces whose ops are either in the op set or lowered into it: no
# torch prim is in it.
_LOWERED_NAMESPACES = ("aten", "prims")


def _quantized(names) -> set:
    """Resolve ``quantized_ops`` names, skipping any not yet registered."""
    ops = set()
    for name in names:
        packet = getattr(torch.ops.quantized_ops, name, None)
        if packet is not None:
            ops.add(packet.default)
    return ops


# A backend's own compute ops (``register_compute_op``): only its rewrites
# create them, so no set above names them.
_REGISTERED_COMPUTE_OPS = set()


def register_compute_op(op: OpOverload) -> None:
    """Class ``op``, an op of a backend's own library, as compute and not
    elementwise."""
    _REGISTERED_COMPUTE_OPS.add(op)


@functools.cache
def elementwise_ops() -> frozenset:
    """Every op that computes one output element from the elements at the same
    position of its operands."""
    return (
        CORE_ELEMENTWISE
        | KEPT_ELEMENTWISE
        | _SCALAR_WHERE
        | _quantized(_QUANTIZED_ELEMENTWISE_OPS)
    )


@functools.cache
def _compute_ops() -> frozenset:
    return (
        elementwise_ops()
        | CORE_COMPUTE
        | KEPT_COMPUTE
        | _quantized(_QUANTIZED_COMPUTE_OPS)
    )


def is_voyager_op(target) -> bool:
    """Is ``target`` an op ``transform()`` takes as it is: an op of Voyager's
    op set, or anything but an ATen op or a torch prim (a quantized op, an
    ``operator`` call, control flow)?"""
    if (
        not isinstance(target, OpOverload)
        or target.namespace not in _LOWERED_NAMESPACES
    ):
        return True
    return target in _OP_SET


def accepted_ops() -> frozenset:
    """Every op the backends take (the IR's op list, ``codegen/ir``): Voyager's
    op set, what ``scalarize_single_elements`` writes, and our
    ``quantized_ops``."""
    names = (*_QUANTIZED_COMPUTE_OPS, *_QUANTIZED_ELEMENTWISE_OPS)
    # Of two scalars, which no kernel takes.
    scalars = {torch.ops.aten.where.Scalar}
    return _OP_SET | _SCALAR_WHERE | scalars | _quantized(names)


def is_unmapped_op(target) -> bool:
    """Whether ``target`` is an op of PyTorch or of a model's library that no
    backend knows, which the CPU runs."""
    return (
        isinstance(target, OpOverload)
        and target.namespace != "quantized_ops"
        and not is_registered_op(target)
        and target not in accepted_ops()
    )


def is_registered_op(target) -> bool:
    """Whether ``target`` is a compute op of a backend's own library."""
    return target in _REGISTERED_COMPUTE_OPS


def is_compute_op(node: Node) -> bool:
    """Whether ``node`` performs arithmetic -- a kernel, not data movement."""
    target = node.target
    return target in _compute_ops() or target in _REGISTERED_COMPUTE_OPS


def is_elementwise_op(node: Node) -> bool:
    """Whether ``node`` maps one output element per input element."""
    return node.target in elementwise_ops()
