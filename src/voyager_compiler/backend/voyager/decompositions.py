"""Voyager's decomposition table: ops its vector unit computes only as a
chain of the ops it has.

The vector pipeline has an add, a subtract, a multiply, a divide, a negate,
``exp``, ``abs``, ``relu``, a square, the quantizes, the polynomial
activations (``toolchain/Common.h``'s ``vector_unit_ops`` and ``poly_ops``),
and a reducer with a sum and a maximum followed by a square root, a
reciprocal and a scale; ``stages.py`` places them.  Each entry rewrites one
op the stage table does not list into those ops, with the arithmetic of
ATen's own CPU kernel in the same order, so the result is the op's within
rounding of the intermediates, for every input, infinities included.  An
entry returns ``None`` for an instance it cannot rewrite so (a nonzero
clamp bound, a batch norm in training); that op stays unsupported, to be
tabulated or run on the CPU.  An op of several results returns one node per
result, ``None`` for a result no op reads.

What is left out, and why, is the hardware's.  The vector unit computes in
bfloat16 (``VECTOR_DATATYPE``, ``src/ArchitectureParams.h``, for every build
the CI compiles), which holds integers exactly only up to 256, so a
comparison built from subtracts and relus is wrong on the positions and
indices the graphs compare.  Only the MXNF4 build's fetch reads a mask
(``VU_INPUT_TYPES`` holds ``int1``: -1 or 0, scaled by one constant); the
others read no ``bool`` tensor, so ``where``, ``masked_fill`` and the
logical ops have no operand stream there.  A clamp at a nonzero bound has
no exact chain: a relu shifted by the bound rounds the input away beside a
large bound, and ``hardtanh``'s polynomial gives NaN on an infinite input
(``0 * inf`` in ``vepoly``, ``src/vector_unit/ApproximationUnit.h``).

Two entries break the rule, by the owner's choice.  A whole power
``x ** n`` is ``x`` itself for ``n = 1`` and a chain of multiplies by
repeated squaring above 2: ATen's own ``x * x * x`` for ``n = 3``, but
above that ATen calls ``std::pow``, which rounds once where the chain
rounds each product.  An elementwise ``maximum``, which no stage computes
and a flash attention's running max needs, is ``a + relu(b - a)``.  It is
exact where ``b`` is not above ``a``; elsewhere ``b - a`` rounds, which
loses ``b`` beside a much larger ``a``, and a ``-inf`` ``a`` gives NaN.

Beside the table, ``rewrite_for_vector_unit`` (Voyager's own rewrite of
the graph) splits a softmax the vector unit computes only over a last-dim
row a tile holds whole, and gives a layer norm without a weight a weight of
ones, which the toolchain reads.
"""

import math

import torch

from voyager_compiler.codegen.tiling import build_tiler, search_tiling
from voyager_compiler.codegen.transform import (
    decompose_unsupported_ops,
    pad_softmax_lanes,
)
from voyager_compiler.export_utils import create_getattr_from_value
from voyager_compiler.shape_prop import get_arg_value, propagate_shape

aten = torch.ops.aten

# ATen's ``lerp`` switches formula at this weight (``ATen/native/Lerp.h``):
# below it ``start + w * (end - start)``, else ``end - (end - start) *
# (1 - w)``, each exact at its end of the range.
_LERP_SWITCH = 0.5
# ATen's default Bessel correction of a variance: the sample variance.
_SAMPLE_CORRECTION = 1
# The dim a batch or group norm's channels run along (NCHW).
_CHANNEL_DIM = 1
# ``aten.group_norm``'s default epsilon.
_GROUP_NORM_EPS = 1e-5


def _rsub(node, emit):
    """``other - alpha * x``: ``-alpha * x + other``.  The vector mapper has
    no ``rsub`` (``vector_unit_ops``, ``toolchain/Common.h``)."""
    source, other = node.args[:2]
    alpha = get_arg_value(node, 2, "alpha", 1)
    if alpha == 1:
        scaled = emit(aten.neg.default, source)
    else:
        scaled = emit(aten.mul.Tensor, source, -alpha)
    return emit(aten.add.Tensor, scaled, other)


def _whole_power(node, emit):
    """``x ** n`` for a whole ``n`` other than 2, by repeated squaring:
    ``x`` itself for ``n = 1``, else the product of the squares ``x``,
    ``x^2``, ``x^4``, ... the set bits of ``n`` name, lowest first.
    ``None`` for ``n = 2``, the square a stage computes, and for an
    exponent that is not a whole number of at least 1."""
    source, exponent = node.args
    if isinstance(exponent, bool) or not isinstance(exponent, (int, float)):
        return None
    if exponent < 1 or exponent == 2 or not float(exponent).is_integer():
        return None
    remaining = int(exponent)
    square, power = source, None
    while remaining:
        if remaining & 1:
            power = (
                square
                if power is None
                else emit(aten.mul.Tensor, power, square)
            )
        remaining >>= 1
        if remaining:
            square = emit(aten.mul.Tensor, square, square)
    return power


def _addcmul(node, emit):
    """``x + value * t1 * t2``, multiplied left to right."""
    source, first, second = node.args[:3]
    value = get_arg_value(node, 3, "value", 1)
    product = first if value == 1 else emit(aten.mul.Tensor, first, value)
    product = emit(aten.mul.Tensor, product, second)
    return emit(aten.add.Tensor, source, product)


def _addcdiv(node, emit):
    """``x + value * t1 / t2``, the scale first."""
    source, numerator, denominator = node.args[:3]
    value = get_arg_value(node, 3, "value", 1)
    scaled = (
        numerator if value == 1 else emit(aten.mul.Tensor, numerator, value)
    )
    quotient = emit(aten.div.Tensor, scaled, denominator)
    return emit(aten.add.Tensor, source, quotient)


def _lerp(node, emit):
    """``start + w * (end - start)`` below ``_LERP_SWITCH``, else ``end -
    (end - start) * (1 - w)``: ATen's formula, chosen once for a scalar
    weight."""
    start, end, weight = node.args
    span = emit(aten.sub.Tensor, end, start)
    if abs(weight) < _LERP_SWITCH:
        step = emit(aten.mul.Tensor, span, weight)
        return emit(aten.add.Tensor, start, step)
    step = emit(aten.mul.Tensor, span, 1 - weight)
    return emit(aten.sub.Tensor, end, step)


def _clamp(node, emit):
    """A clamp at zero from one side: ``relu(x)`` from below, ``-relu(-x)``
    from above; ``None`` for any other bound (see the module docstring) and
    for a clamp from both sides."""
    source = node.args[0]
    low = get_arg_value(node, 1, "min", None)
    high = get_arg_value(node, 2, "max", None)
    if low == 0 and high is None:
        return emit(aten.relu.default, source)
    if low is None and high == 0:
        negated = emit(aten.neg.default, source)
        return emit(aten.neg.default, emit(aten.relu.default, negated))
    return None


def _maximum(node, emit):
    """``a + relu(b - a)``, inexact as the module docstring says: a caller
    puts second the operand that may hold a large negative fill, where the
    chain is exact."""
    first, second = node.args
    difference = emit(aten.sub.Tensor, second, first)
    return emit(aten.add.Tensor, first, emit(aten.relu.default, difference))


def _amin(node, emit):
    """``-amax(-x)``: the reducer's maximum of the negated input, negated
    back, exact as a negation is."""
    source = node.args[0]
    dims = get_arg_value(node, 1, "dim", [])
    keepdim = get_arg_value(node, 2, "keepdim", False)
    negated = emit(aten.neg.default, source)
    maximum = emit(aten.amax.default, negated, dims, keepdim)
    return emit(aten.neg.default, maximum)


def _reduced_dims(dims, rank):
    """Which dims, non-negative, does a reduction over ``dims`` fold?
    Every dim for ``None`` or an empty list, as ATen reads them."""
    if dims is None or len(dims) == 0:
        return list(range(rank))
    return [dim % rank for dim in dims]


def _centered(source, dims, emit):
    """``(x - mean(x), mean(x))`` over ``dims``, the mean keeping them."""
    mean = emit(aten.mean.dim, source, dims, True)
    return emit(aten.sub.Tensor, source, mean), mean


def _reciprocal_std(centered, dims, eps, emit):
    """``rsqrt(mean(c * c) + eps)`` over ``dims`` of a centered ``c``: the
    biased variance a norm divides by, its dims kept."""
    squares = emit(aten.mul.Tensor, centered, centered)
    variance = emit(aten.mean.dim, squares, dims, True)
    return emit(aten.rsqrt.default, emit(aten.add.Tensor, variance, eps))


def _per_channel(value, rank, emit):
    """``value`` [C] viewed to broadcast along the channels of an NCHW-like
    value of ``rank`` dims."""
    trailing = [1] * (rank - _CHANNEL_DIM - 1)
    return emit(aten.reshape.default, value, [-1, *trailing])


def _affine(normalized, weight, bias, emit):
    """``normalized * weight + bias`` per channel; a ``None`` weight or bias
    is left out."""
    rank = normalized.value.dim()
    if weight is not None:
        channels = _per_channel(weight, rank, emit)
        normalized = emit(aten.mul.Tensor, normalized, channels)
    if bias is not None:
        channels = _per_channel(bias, rank, emit)
        normalized = emit(aten.add.Tensor, normalized, channels)
    return normalized


def _var(node, emit):
    """``sum((x - mean(x))^2) / (n - correction)`` over the reduced dims,
    the two-pass variance; ``None`` when ``n - correction`` is not
    positive, where ATen's result is not finite."""
    source = node.args[0]
    dims = get_arg_value(node, 1, "dim", None)
    if node.target is aten.var.correction:
        correction = node.kwargs.get("correction")
        if correction is None:
            correction = _SAMPLE_CORRECTION
        keepdim = node.kwargs.get("keepdim", False)
    else:
        # ``var.dim(x, dim, unbiased, keepdim)``.
        unbiased = get_arg_value(node, 2, "unbiased", True)
        correction = _SAMPLE_CORRECTION if unbiased else 0
        keepdim = get_arg_value(node, 3, "keepdim", False)
    shape = source.value.shape
    dims = _reduced_dims(dims, len(shape))
    divisor = math.prod(shape[dim] for dim in dims) - correction
    if divisor <= 0:
        return None
    centered, _ = _centered(source, dims, emit)
    squares = emit(aten.mul.Tensor, centered, centered)
    total = emit(aten.sum.dim_IntList, squares, dims, keepdim)
    return emit(aten.div.Tensor, total, divisor)


def _native_layer_norm(node, emit):
    """``(x - mean) * rstd * weight + bias`` over the normalized trailing
    dims, with the mean and ``rstd`` it returns beside it."""
    source, normalized_shape, weight, bias, eps = node.args
    rank = source.value.dim()
    dims = list(range(rank - len(normalized_shape), rank))
    centered, mean = _centered(source, dims, emit)
    rstd = _reciprocal_std(centered, dims, eps, emit)
    result = emit(aten.mul.Tensor, centered, rstd)
    if weight is not None:
        result = emit(aten.mul.Tensor, result, weight)
    if bias is not None:
        result = emit(aten.add.Tensor, result, bias)
    return result, mean, rstd


def _inference_batch_norm(source, weight, bias, mean, variance, eps, emit):
    """``(x - running_mean) * rsqrt(running_var + eps) * weight + bias``,
    per channel."""
    rank = source.value.dim()
    mean = _per_channel(mean, rank, emit)
    variance = _per_channel(variance, rank, emit)
    rstd = emit(aten.rsqrt.default, emit(aten.add.Tensor, variance, eps))
    centered = emit(aten.sub.Tensor, source, mean)
    normalized = emit(aten.mul.Tensor, centered, rstd)
    return _affine(normalized, weight, bias, emit)


def _batch_norm(node, emit):
    """``aten.batch_norm`` on running statistics, as inference runs it;
    ``None`` in training, which normalizes by the batch's own statistics
    and updates the running ones."""
    source, weight, bias, mean, variance, training, _, eps = node.args[:8]
    if training:
        return None
    return _inference_batch_norm(
        source, weight, bias, mean, variance, eps, emit
    )


def _batch_norm_no_training(node, emit):
    """``_native_batch_norm_legit_no_training``'s output, the inference
    batch norm; ``None`` when a graph reads its two empty statistics."""
    if any(user.args[1] != 0 for user in node.users):
        return None
    source, weight, bias, mean, variance, _, eps = node.args
    result = _inference_batch_norm(
        source, weight, bias, mean, variance, eps, emit
    )
    return result, None, None


def _group_norm_chain(source, groups, weight, bias, eps, emit):
    """A group norm of ``source`` [N, C, *] in ``groups`` groups of
    channels: ``(result, mean, rstd)``, the statistics [N, groups]."""
    shape = list(source.value.shape)
    grouped = emit(aten.reshape.default, source, [shape[0], groups, -1])
    centered, mean = _centered(grouped, [2], emit)
    rstd = _reciprocal_std(centered, [2], eps, emit)
    normalized = emit(aten.mul.Tensor, centered, rstd)
    normalized = emit(aten.reshape.default, normalized, shape)
    result = _affine(normalized, weight, bias, emit)
    statistics = [shape[0], groups]
    mean = emit(aten.reshape.default, mean, statistics)
    rstd = emit(aten.reshape.default, rstd, statistics)
    return result, mean, rstd


def _group_norm(node, emit):
    """``aten.group_norm``'s result."""
    source, groups = node.args[:2]
    weight = get_arg_value(node, 2, "weight", None)
    bias = get_arg_value(node, 3, "bias", None)
    eps = get_arg_value(node, 4, "eps", _GROUP_NORM_EPS)
    result, _, _ = _group_norm_chain(source, groups, weight, bias, eps, emit)
    return result


def _native_group_norm(node, emit):
    """``native_group_norm``'s result, mean and ``rstd``."""
    source, weight, bias, _, _, _, groups, eps = node.args
    return _group_norm_chain(source, groups, weight, bias, eps, emit)


DECOMPOSITIONS = {
    aten.rsub.Scalar: _rsub,
    aten.rsub.Tensor: _rsub,
    aten.pow.Tensor_Scalar: _whole_power,
    aten.addcmul.default: _addcmul,
    aten.addcdiv.default: _addcdiv,
    aten.lerp.Scalar: _lerp,
    aten.clamp.default: _clamp,
    aten.maximum.default: _maximum,
    aten.amin.default: _amin,
    aten.var.dim: _var,
    aten.var.correction: _var,
    aten.native_layer_norm.default: _native_layer_norm,
    aten.batch_norm.default: _batch_norm,
    aten._native_batch_norm_legit_no_training.default: (
        _batch_norm_no_training
    ),
    aten.group_norm.default: _group_norm,
    aten.native_group_norm.default: _native_group_norm,
}


def _softmax_sweeps(node, emit):
    """A softmax or log-softmax along its dim as the toolchain's three
    passes over a row (``map_softmax``, ``toolchain/Softmax.h``), each an
    op of its own so each reduction may be split across tiles: the
    maximum, the sum of the exponentials of the row less it, then the map
    that normalizes, ``exp(x - max) / sum`` or ``x - max - log(sum)``."""
    source, dim = node.args[:2]
    maximum = emit(aten.amax.default, source, [dim], True)
    shifted = emit(aten.sub.Tensor, source, maximum)
    exponentials = emit(aten.exp.default, shifted)
    total = emit(aten.sum.dim_IntList, exponentials, [dim], True)
    if node.target is aten._log_softmax.default:
        return emit(aten.sub.Tensor, shifted, emit(aten.log.default, total))
    return emit(aten.div.Tensor, exponentials, total)


# The softmaxes ``split_unfoldable_softmaxes`` splits when the vector unit
# cannot run them as one op.
_SOFTMAXES = (aten.softmax.int, aten._log_softmax.default)


def _over_last_dim(softmax):
    """Whether ``softmax`` (one of ``_SOFTMAXES``) normalizes its input's
    last dim."""
    rank = len(softmax.args[0].shape)
    return softmax.args[1] % rank == rank - 1


def split_unfoldable_softmaxes(model, config):
    """Rewrite each softmax and log-softmax the vector unit cannot run as
    one op as its three sweeps (``_softmax_sweeps``): one over a dim other
    than the last, or one no tile of ``config``'s accelerator holds a row
    of.

    The vector unit computes a softmax as three passes over each last-dim
    row held whole in the scratchpad, each folding the row in one reduce
    pass (``toolchain/Softmax.h``).  The tile search of the softmax as a
    kernel of its own decides whether a row fits: a row the scratchpad
    cannot hold, or one over the vectors a reduce pass folds
    (``Planner.regions``), has no tiling.  Such a softmax is reduced by its
    maximum and its sum, which the search splits across tiles, then
    normalized.  Each last-dim row is first padded to whole lane groups
    (``pad_softmax_lanes``), the shape the search must hold.

    Args:
        model: The graph module, rewritten in place.
        config: The ``AcceleratorConfig``.
    """
    for node in list(model.graph.nodes):
        if node.target in _SOFTMAXES and _over_last_dim(node):
            pad_softmax_lanes(model, node, config.vector_lanes)
    tiler = build_tiler(config)
    decompose_unsupported_ops(
        model,
        dict.fromkeys(_SOFTMAXES, _softmax_sweeps),
        lambda node: (
            not _over_last_dim(node) or search_tiling(node, tiler) is None
        ),
    )


def supply_layer_norm_weights(model):
    """Give each layer norm of ``model`` that has no weight a weight of ones,
    of its normalized shape and its input's dtype.

    The toolchain's layer norm always multiplies by a weight it fetches
    (``map_layer_norm``, ``toolchain/LayerNorm.h``); only its bias is
    optional.  A product by one is exact, so the result is unchanged.

    Args:
        model: The graph module, rewritten in place.
    """
    for node in list(model.graph.nodes):
        if node.target is not aten.layer_norm.default:
            continue
        if get_arg_value(node, 2, "weight") is not None:
            continue
        source, normalized_shape = node.args[:2]
        ones = torch.ones(normalized_shape, dtype=source.value.dtype)
        with model.graph.inserting_before(node):
            weight = create_getattr_from_value(
                model, model.graph, f"{node.name}_weight", ones
            )
        propagate_shape(weight, model)
        if len(node.args) > 2:
            node.update_arg(2, weight)
        else:
            node.update_kwarg("weight", weight)


def rewrite_for_vector_unit(model, config):
    """Voyager's own rewrite of the graph (``Backend.transform``): the
    softmaxes the vector unit cannot run as one op split into sweeps
    (``split_unfoldable_softmaxes``), and every layer norm given the weight
    the toolchain reads (``supply_layer_norm_weights``).

    Args:
        model: The graph module, rewritten in place.
        config: The ``AcceleratorConfig``.
    """
    split_unfoldable_softmaxes(model, config)
    supply_layer_norm_weights(model)
