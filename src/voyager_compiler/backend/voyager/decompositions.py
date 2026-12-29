"""Voyager's decomposition table: ops its vector unit computes only as a
chain of the ops it has.

The vector pipeline has an add, a subtract, a multiply, a divide, a negate,
``exp``, ``abs``, ``relu``, ``sqrt``, a square, the quantizes, the polynomial
activations (``toolchain/Common.h``'s ``vector_unit_ops`` and ``poly_ops``),
and a reducer with a sum and a maximum followed by a square root, a
reciprocal and a scale; ``planner/units.rs`` places them.  Each entry
rewrites one op it has no stage for into those ops, with the arithmetic of
ATen's own CPU kernel in the same order, so the result is the op's within
rounding of the intermediates, for every input, infinities included.  An
entry returns ``None`` for an instance it cannot rewrite so (a batch norm
in training); that op stays unsupported, to be tabulated or run on the CPU.
An op of several results returns one node per result, ``None`` for a result
no op reads.

What is left out, and why, is the hardware's.  The vector unit computes in
bfloat16 (``VECTOR_DATATYPE``, ``src/ArchitectureParams.h``, for every build
the CI compiles), which holds integers exactly only up to 256, so a
comparison built from subtracts and relus is wrong on the positions and
indices the graphs compare.  Only the MXNF4 build's fetch reads a mask
(``VU_INPUT_TYPES`` holds ``int1``: -1 or 0, scaled by one constant); the
others read no ``bool`` tensor, so ``where``, ``masked_fill`` and the
logical ops have no operand stream there.

A clamp is ``hardtanh``, a polynomial of the vector unit, which first brings
its input to the outer bounds (``clamp_min`` and ``clamp_max`` of ``vepoly``,
``src/vector_unit/ApproximationUnit.h``), so an infinite one is exact too.

Three entries break the rule.  A clamp with one bound needs another one for
the open side, the largest finite number: an infinity there becomes that
number.  A whole power
``x ** n`` is ``x`` itself for ``n = 1`` and a chain of multiplies by
repeated squaring above 2: ATen's own ``x * x * x`` for ``n = 3``, but
above that ATen calls ``std::pow``, which rounds once where the chain
rounds each product.  An elementwise ``maximum``, which no stage computes
and a flash attention's running max needs, is ``a + relu(b - a)``.  It is
exact where ``b`` is not above ``a``; elsewhere ``b - a`` rounds, which
loses ``b`` beside a much larger ``a``, and a ``-inf`` ``a`` gives NaN.
A third does for what is not finite: a ``relu``'s backward, the one ``where``
the unit computes, multiplies the gradient by a mask of 0 and 1, so an
infinite gradient that the mask drops gives NaN.

Beside the table, ``rewrite_for_vector_unit`` (Voyager's own rewrite of
the graph) splits a softmax or norm whose row no tile holds into ops whose
reductions split across tiles, and gives a layer norm without a weight a
weight of ones, which the toolchain reads.
"""

import functools
import itertools
import math

import torch

from voyager_compiler.codegen.node_info import (
    MATRIX_OPS,
    is_elementwise_node,
    is_view,
    node_dtype_bits,
)
from voyager_compiler import _native
from voyager_compiler.backend.hooks import HOST_UNIT
from voyager_compiler.codegen import (
    ExactOnIntegers,
    decompose_unsupported_ops,
    pad_reduction_rows,
    pad_rms_norm_row,
    pad_softmax_lanes,
    values_alone,
)
from voyager_compiler.export_utils import create_getattr_from_value
from voyager_compiler.shape_prop import get_arg_value, propagate_shape

from .single_ops import VECTOR_UNIT, unit_of, waits_for_stores_alone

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
# Of the smallest normal number of bfloat16 and float32.
_INVERSE_OF_SMALLEST = 2.0**126
# ``aten.layer_norm``'s default epsilon.
_LAYER_NORM_EPS = 1e-5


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


def _scaled_sum(node, emit):
    """``x + alpha * y`` or ``x - alpha * y`` as a multiply and an add, each of
    which takes a stage; ``None`` for a plain sum, which has no unit for
    another reason."""
    source, other = node.args[:2]
    alpha = get_arg_value(node, 2, "alpha", 1)
    if alpha == 1:
        return None
    if node.target in (aten.sub.Tensor, aten.sub.Scalar):
        alpha = -alpha
    if not isinstance(other, torch.fx.Node):
        return emit(aten.add.Tensor, source, alpha * other)
    return emit(aten.add.Tensor, emit(aten.mul.Tensor, other, alpha), source)


def _inverse_root(node, emit):
    """``1 / sqrt(x)`` as its two ops.  Only the reducer has both in one, of a
    fold's results."""
    return emit(aten.reciprocal.default, emit(aten.sqrt.default, node.args[0]))


def _where(node, emit):
    """The backward of a ``relu``, ``where(y <= 0, 0, g)``: ``g`` times a mask
    that is 1 where ``y`` is positive, else 0.  ``None`` for any other."""
    condition, value, gradient = node.args
    if (
        condition.target is not aten.le.Scalar
        or condition.args[1] != 0
        or value != 0
        or not condition.args[0].value.is_floating_point()
    ):
        return None
    positive = emit(aten.relu.default, condition.args[0])
    # At least 1 for any positive number, a subnormal one too.
    for _ in range(2):
        positive = emit(aten.mul.Tensor, positive, _INVERSE_OF_SMALLEST)
    lacks = emit(aten.add.Tensor, emit(aten.neg.default, positive), 1.0)
    lacks = emit(aten.relu.default, lacks)
    mask = emit(aten.add.Tensor, emit(aten.neg.default, lacks), 1.0)
    return emit(aten.mul.Tensor, mask, gradient)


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
    """A clamp at zero from one side as ``relu(x)`` or ``-relu(-x)``, any
    other as ``hardtanh``.  A side without a bound gets the largest finite
    number, so an infinity there becomes that number.  ``None`` for bounds that
    leave nothing between them."""
    source = node.args[0]
    low = get_arg_value(node, 1, "min", None)
    high = get_arg_value(node, 2, "max", None)
    if low == 0 and high is None:
        return emit(aten.relu.default, source)
    if low is None and high == 0:
        negated = emit(aten.neg.default, source)
        return emit(aten.neg.default, emit(aten.relu.default, negated))
    largest = torch.finfo(source.value.dtype).max
    low = -largest if low is None else max(low, -largest)
    high = largest if high is None else min(high, largest)
    if low > high:
        return None
    return emit(aten.hardtanh.default, source, low, high)


def _maximum(node, emit):
    """``a + relu(b - a)``, inexact as the module docstring says: a caller
    puts second the operand that may hold a large negative fill, where the
    chain is exact."""
    first, second = node.args
    difference = emit(aten.sub.Tensor, second, first)
    return emit(aten.add.Tensor, first, emit(aten.relu.default, difference))


def _amin(node, emit):
    """``amin`` as ``_smallest``."""
    dims = get_arg_value(node, 1, "dim", [])
    keepdim = get_arg_value(node, 2, "keepdim", False)
    return _smallest(emit, node.args[0], dims, keepdim)


def _smallest(emit, source, dims, keepdim):
    """``-amax(-x)``: the reducer's maximum of the negated input, negated
    back, exact as a negation is."""
    negated = emit(aten.neg.default, source)
    maximum = emit(aten.amax.default, negated, dims, keepdim)
    return emit(aten.neg.default, maximum)


def _max_values(node, emit):
    """``max`` along a dim, whose positions nothing reads, as ``amax``."""
    return values_alone(node, functools.partial(emit, aten.amax.default))


def _min_values(node, emit):
    """``min`` along a dim, whose positions nothing reads, as ``_smallest``."""
    return values_alone(node, functools.partial(_smallest, emit))


def _pick_one(node, emit):
    """``x[i]`` by one position that is computed, as ``index_select``: a
    kernel can load what that picks from where it starts
    (``planner/experts.md``).  A negative position counts from the end.
    ``None`` for any other index."""
    source, positions = node.args
    first, *others = positions
    if (
        first is None
        or any(other is not None for other in others)
        or first.value.shape != (1,)
        or first.value.dtype not in (torch.int32, torch.int64)
    ):
        return None
    first = emit(aten.remainder.Scalar, first, source.value.shape[0])
    return emit(aten.index_select.default, source, 0, first)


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


def _reciprocal_std(values, dims, eps, emit):
    """``rsqrt(mean(v * v) + eps)`` over ``dims`` of ``values``, its dims
    kept: of centered values, the biased variance a layer norm divides by;
    of the input itself, the root mean square an RMS norm divides by."""
    squares = emit(aten.mul.Tensor, values, values)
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


def _layer_norm_chain(source, normalized_shape, weight, bias, eps, emit):
    """``(x - mean) * rstd * weight + bias`` over the normalized trailing
    dims, with the mean and ``rstd`` beside it; a ``None`` weight or bias
    is left out."""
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


def _native_layer_norm(node, emit):
    """``native_layer_norm``'s three results (``_layer_norm_chain``)."""
    return _layer_norm_chain(*node.args, emit)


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
    channels: ``(result, mean, rstd)``, the statistics [N, groups].

    The map is normalized by one value for each channel, not for each group: a
    fetch spreads a value over whole vectors only, which the channels of a
    group are not where they lie next to each other."""
    batch, channels, *sides = source.value.shape
    statistics = [batch, groups]
    # Each dim by itself, so that a load can still permute them.
    grouped_shape = [*statistics, channels // groups, *sides]
    reduced = list(range(2, len(grouped_shape)))

    def of_channels(statistic):
        size = [*statistics, channels // groups, *(1 for _ in sides)]
        repeated = emit(aten.expand.default, statistic, size)
        size = [batch, channels, *(1 for _ in sides)]
        return emit(aten.reshape.default, repeated, size)

    grouped = emit(aten.reshape.default, source, grouped_shape)
    mean = emit(aten.mean.dim, grouped, reduced, True)
    centered = emit(aten.sub.Tensor, source, of_channels(mean))
    grouped = emit(aten.reshape.default, centered, grouped_shape)
    rstd = _reciprocal_std(grouped, reduced, eps, emit)
    normalized = emit(aten.mul.Tensor, centered, of_channels(rstd))
    result = _affine(normalized, weight, bias, emit)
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


def _depthwise_conv(node, emit, config):
    """A depthwise conv that no unit runs as it stands: over one dim the
    depthwise unit runs it as a ``conv2d`` of one row, if the build has the unit
    and that takes its dtype; else the vector unit adds up its steps
    (``_sum_over_steps``).  A conv of other groups stays."""
    source, weight = node.args[:2]
    if not node.args[6:] or not (
        node.args[6] == source.value.shape[1] == weight.value.shape[0]
    ):
        return None
    if node.target is aten.conv1d.default:
        dtype = str(source.value.dtype).removeprefix("torch.")
        window = ([1, *node.args[place]] for place in (3, 5))
        kernel, (stride, dilation) = [1, weight.value.shape[2]], window
        if (
            config.has_depthwise_unit
            and dtype in config.matrix_input_dtypes
            and _native.runs_window(kernel, stride, dilation)
        ):
            result = emit(
                aten.conv2d.default,
                emit(aten.unsqueeze.default, source, 2),
                emit(aten.unsqueeze.default, weight, 2),
                node.args[2],
                stride,
                [0, *node.args[4]],
                dilation,
                node.args[6],
            )
            return emit(aten.squeeze.dim, result, 2)
    return _sum_over_steps(node, emit)


def _windows_read(conv, dim, count):
    """How many of the ``count`` windows along ``dim``, from the first on, the
    readers of ``conv`` read: fewer if each is a crop that drops the last ones,
    its bounds counted from the first."""
    ends = []
    for reader in conv.users:
        if (
            reader.target is not aten.slice.Tensor
            or get_arg_value(reader, 1, "dim", 0) % conv.value.ndim != dim
        ):
            return count
        start = get_arg_value(reader, 2, "start") or 0
        end = get_arg_value(reader, 3, "end")
        if not all(isinstance(at, int) and at >= 0 for at in (start, end)):
            return count
        ends.append(end)
    return min(count, max(ends, default=count))


def _sum_over_steps(node, emit):
    """A depthwise conv as a sum over the steps of its kernel: each multiplies
    the pixels that it meets, one row of channels each, by its row of the
    weight.  Where a step meets the padding, its pixels are filled with zeros;
    one that meets nothing else is left out.  Windows that a crop behind the
    conv drops, as that of a causal one, are not computed."""
    source, weight, bias, stride, padding, dilation, channels = node.args
    kernel = weight.value.shape[2:]
    rank, sizes = source.value.ndim, source.value.shape[2:]
    counts = [
        _windows_read(node, dim, node.value.shape[dim])
        for dim in range(2, rank)
    ]
    pixels = emit(aten.permute.default, source, [0, *range(2, rank), 1])
    weight = emit(aten.reshape.default, weight, [channels, -1])
    result = None
    for nth, step in enumerate(itertools.product(*map(range, kernel))):
        part, pads = pixels, [0, 0]
        sides = zip(step, stride, padding, dilation, sizes, counts)
        for dim, (at, by, pad, apart, size, count) in enumerate(sides, 1):
            # What the first window reads, and the windows that read a pixel.
            first = at * apart - pad
            ahead = max(0, -(first // by))
            behind = max(0, count - (size - 1 - first) // by - 1)
            if ahead + behind >= count:
                break
            start = first + ahead * by
            end = first + (count - behind - 1) * by + 1
            if (start, end, by) != (0, size, 1):
                part = emit(aten.slice.Tensor, part, dim, start, end, by)
            pads = [0, 0, ahead, behind, *pads[2:]]
        else:
            if any(pads):
                part = emit(aten.constant_pad_nd.default, part, pads)
            own = emit(aten.slice.Tensor, weight, 1, nth, nth + 1)
            own = emit(aten.reshape.default, own, [channels])
            product = emit(aten.mul.Tensor, part, own)
            if result is not None:
                product = emit(aten.add.Tensor, result, product)
            result = product
    if result is None:
        return None
    if bias is not None:
        result = emit(aten.add.Tensor, result, bias)
    return emit(
        aten.permute.default, result, [0, rank - 1, *range(1, rank - 1)]
    )


def decompositions(config):
    """``DECOMPOSITIONS`` with the convs, of which the build says what its
    units take."""
    depthwise = functools.partial(_depthwise_conv, config=config)
    convs = (aten.conv1d.default, aten.conv2d.default)
    return {**DECOMPOSITIONS, **dict.fromkeys(convs, depthwise)}


DECOMPOSITIONS = {
    aten.rsub.Scalar: _rsub,
    aten.rsub.Tensor: _rsub,
    aten.add.Tensor: _scaled_sum,
    aten.add.Scalar: _scaled_sum,
    aten.sub.Tensor: _scaled_sum,
    aten.sub.Scalar: _scaled_sum,
    aten.pow.Tensor_Scalar: _whole_power,
    aten.rsqrt.default: _inverse_root,
    # It reads a mask first, and gives a gradient exactly.
    aten.where.ScalarSelf: ExactOnIntegers(_where),
    aten.addcmul.default: _addcmul,
    aten.addcdiv.default: _addcdiv,
    aten.lerp.Scalar: _lerp,
    aten.clamp.default: _clamp,
    aten.maximum.default: _maximum,
    aten.amin.default: _amin,
    aten.max.dim: _max_values,
    aten.min.dim: _min_values,
    aten.index.Tensor: _pick_one,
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
    that normalizes, ``exp(x - max) / sum`` or ``x - max - log(sum)``.  The
    units have no logarithm: the CPU takes that of the one sum of each row."""
    source, dim = node.args[:2]
    maximum = emit(aten.amax.default, source, [dim], True)
    shifted = emit(aten.sub.Tensor, source, maximum)
    exponentials = emit(aten.exp.default, shifted)
    total = emit(aten.sum.dim_IntList, exponentials, [dim], True)
    if node.target is aten._log_softmax.default:
        return emit(aten.sub.Tensor, shifted, emit(aten.log.default, total))
    return emit(aten.div.Tensor, exponentials, total)


def _layer_norm_sweeps(node, emit, ones_weights, lanes):
    """A layer norm as its mean, the mean square of the centered row and
    the map that normalizes (``_layer_norm_chain``), each reduction an op
    of its own so it may be split across tiles.  A weight of
    ``ones_weights`` (``supply_layer_norm_weights``) is left out: its
    product is exact.  Over a row of other than whole ``lanes`` it is the RMS
    norm of the centered row, which ``pad_rms_norm_row`` pads."""
    source, normalized_shape = node.args[:2]
    weight = get_arg_value(node, 2, "weight")
    if weight in ones_weights:
        weight = None
    bias = get_arg_value(node, 3, "bias")
    eps = get_arg_value(node, 4, "eps", _LAYER_NORM_EPS)
    if math.prod(normalized_shape) % lanes:
        rank = source.value.dim()
        dims = list(range(rank - len(normalized_shape), rank))
        centered, _ = _centered(source, dims, emit)
        result = emit(
            aten.rms_norm.default, centered, normalized_shape, weight, eps
        )
        if bias is None:
            return result
        return emit(aten.add.Tensor, result, bias)
    result, _, _ = _layer_norm_chain(
        source, normalized_shape, weight, bias, eps, emit
    )
    return result


def _rms_norm_sweeps(node, emit):
    """An RMS norm as its mean square, then ``x * rsqrt(mean_square + eps)
    * weight``, the reduction an op of its own so it may be split across
    tiles.  A ``None`` eps is ATen's: the machine epsilon of the float type
    it computes in, float32 for a 16-bit input."""
    source, normalized_shape = node.args[:2]
    weight = get_arg_value(node, 2, "weight")
    eps = get_arg_value(node, 3, "eps")
    if eps is None:
        dtype = torch.promote_types(source.value.dtype, torch.float32)
        eps = torch.finfo(dtype).eps
    rank = source.value.dim()
    dims = list(range(rank - len(normalized_shape), rank))
    rstd = _reciprocal_std(source, dims, eps, emit)
    result = emit(aten.mul.Tensor, source, rstd)
    if weight is not None:
        result = emit(aten.mul.Tensor, result, weight)
    return result


def _reduction_pieces(node, emit, lanes):
    """A sum, mean or maximum over one dim as the same reduction of two
    pieces of the dim, then of their two partials: the first piece the
    longest run of ``lanes`` times a power of two elements, which cuts into
    tiles of whole lane groups, each round count a power of two, the second
    the rest.  A mean is the sum scaled by one over the dim's length.
    ``None`` for a reduction over several dims, or one no such cut
    shortens."""
    source = node.args[0]
    dims = get_arg_value(node, 1, "dim")
    if dims is None or len(dims) != 1:
        return None
    dim = dims[0] % source.value.dim()
    extent = source.value.shape[dim]
    vectors = extent // lanes
    if vectors == 0:
        return None
    cut = lanes << (vectors.bit_length() - 1)
    if cut == extent:
        return None
    keepdim = get_arg_value(node, 2, "keepdim", False)
    dtype = node.kwargs.get("dtype")
    kwargs = {} if dtype is None else {"dtype": dtype}
    reducer = (
        aten.amax.default
        if node.target is aten.amax.default
        else aten.sum.dim_IntList
    )
    partials = [
        emit(
            reducer,
            emit(aten.slice.Tensor, source, dim, start, end),
            [dim],
            True,
            **kwargs,
        )
        for start, end in ((0, cut), (cut, extent))
    ]
    joined = emit(aten.cat.default, partials, dim)
    result = emit(reducer, joined, [dim], keepdim, **kwargs)
    if node.target is aten.mean.dim:
        result = emit(aten.mul.Tensor, result, 1 / extent)
    return result


_QUANTIZES = (
    torch.ops.quantized_ops.quantize.default,
    torch.ops.quantized_ops.quantize_mx.default,
)
# The reductions the vector unit folds a row with, which a softmax or norm
# is split into; one no tile holds is cut into pieces of its dim.
_REDUCTIONS = (aten.sum.dim_IntList, aten.mean.dim, aten.amax.default)
# Those that fold every dim, and the same with the dims told.
_FULL_REDUCTIONS = {
    aten.sum.default: aten.sum.dim_IntList,
    aten.mean.default: aten.mean.dim,
}


def _over_last_dim(row_op):
    """Whether ``row_op``, a softmax, a norm or a reduction, reduces its
    input's last dim as its split requires: a norm's normalized dims
    always end with it, and a reduction's pieces may be of any dim."""
    if row_op.target is not aten.softmax.int:
        return True
    rank = len(row_op.args[0].shape)
    return row_op.args[1] % rank == rank - 1


def _folds_nothing(reduction):
    """Whether ``reduction`` folds only dims of one element."""
    shape = reduction.args[0].shape
    dims = _reduced_dims(get_arg_value(reduction, 1, "dim"), len(shape))
    return all(shape[dim] == 1 for dim in dims)


def _view_as_folded(model, reduction):
    """Put a view in place of ``reduction``, which folds nothing."""
    with model.graph.inserting_before(reduction):
        view = model.graph.call_function(
            aten.reshape.default, (reduction.args[0], list(reduction.shape))
        )
    propagate_shape(view)
    view.meta["dtype"] = reduction.meta.get("dtype")
    reduction.replace_all_uses_with(view)
    model.graph.erase_node(reduction)


def _is_stored_as_it_is(node):
    """Whether ``node`` is a softmax whose result is not quantized behind it.

    Such a softmax holds the tile it writes for all of its launches, so each
    step waits for the store of the one before when the scratchpad has room
    for one tile of the result alone; split into sweeps, only the last one
    waits. A tile of several rows would be a smaller one instead, and a
    quantize behind the softmax leaves a smaller result.
    """
    if node.target is not aten.softmax.int:
        return False
    return not all(user.target in _QUANTIZES for user in node.users)


def _readers_through(value, passes):
    """Every op that reads ``value``, itself or through ops ``passes``
    accepts."""
    left, readers = [value], {}
    while left:
        for user in left.pop().users:
            if user not in readers:
                readers[user] = None
                if passes(user):
                    left.append(user)
    return readers


def _moves(op):
    return is_view(op) or op.target is aten.permute.default


def _is_read_in_pieces(node, config):
    """Whether softmax ``node``'s result runs elementwise into a microscaling
    quantize of a GEMM that no tile computes on whole rows of it.

    Split into sweeps, the last one joins that GEMM's kernel and is computed
    piece by piece of the row; whole, the result is stored and loaded again.
    """
    if node.target is not aten.softmax.int:
        return False
    # With whole rows the GEMM holds the other factor of one array of them, in
    # two slots.
    beside = 2 * node.shape[-1] * config.pe_array_size[1]
    pointwise = _readers_through(
        node, lambda op: _moves(op) or is_elementwise_node(op)
    )
    for quantize in pointwise:
        if quantize.target is not torch.ops.quantized_ops.quantize_mx.default:
            continue
        # Its results are the scales and the codes.
        for codes in [user for user in quantize.users if user.args[1] == 1]:
            fits = beside * node_dtype_bits(codes) / 8 <= config.scratchpad_size
            readers = _readers_through(codes, _moves)
            if not fits and any(op.target in MATRIX_OPS for op in readers):
                return True
    return False


def _graph_modules(model):
    """``model`` and the graphs of the branches it holds."""
    modules = list(model.modules())
    return [m for m in modules if isinstance(m, torch.fx.GraphModule)]


def split_unfoldable_row_reductions(model, config, ones_weights):
    """Rewrite each softmax, log-softmax, layer norm, RMS norm, sum, mean
    and maximum the vector unit cannot run as one op into ops it can: a
    softmax over a dim other than the last, or an op no tile of
    ``config``'s accelerator holds.

    The vector unit computes each as passes over a last-dim row held whole
    in the scratchpad, each folding the row in one reduce pass
    (``toolchain/Softmax.h``, ``LayerNorm.h``, ``RMSNorm.h``).  A softmax
    whose steps would wait for each other's stores is split too
    (``_is_stored_as_it_is``), and one that a GEMM reads in pieces of its row
    (``_is_read_in_pieces``).  The planner decides whether a row fits, with
    the op as a kernel of its own: a row the scratchpad cannot hold, or one
    over the vectors a reduce pass folds, has no plan.  Such an op is
    rewritten into its
    reductions (a softmax's maximum and sum of exponentials, a layer norm's
    mean and variance, an RMS norm's mean square), which the search splits
    across tiles, and the elementwise map that normalizes.  Each softmax's
    last-dim row is first padded to whole lane groups
    (``pad_softmax_lanes``), and each reduction's (``pad_reduction_rows``), the
    shape the search must hold.  An op the CPU runs, such as one in a dtype the
    vector unit does not take, stays as it is.

    A reduction over one dim the search cuts into no tiles (a last dim not
    whole lane groups that no tile holds whole, a count of rounds or of
    vectors with no factor one pass folds) is the reduction of two pieces
    of the dim and of their partials (``_reduction_pieces``).  Each op the
    rewrites make is judged in turn, until none is rewritten.

    Args:
        model: The graph module, rewritten in place.
        config: The ``AcceleratorConfig``.
        ones_weights: The weights of ones ``supply_layer_norm_weights``
            gave the layer norms that had none, so each norm is judged as
            the toolchain runs it; a split norm leaves its weight out, and
            the weight is dropped.
    """

    def on_vector_unit(node):
        return unit_of(node, config).unit == VECTOR_UNIT

    def on_unit(node):
        return unit_of(node, config).unit != HOST_UNIT

    for module in _graph_modules(model):
        for node in list(module.graph.nodes):
            if node.target in _FULL_REDUCTIONS and len(node.args[0].shape) > 0:
                node.target = _FULL_REDUCTIONS[node.target]
                node.args = (node.args[0], [*range(len(node.args[0].shape))])
            if node.target is aten.softmax.int and _over_last_dim(node):
                if on_vector_unit(node):
                    pad_softmax_lanes(module, node, config.vector_lanes)
            elif node.target in _REDUCTIONS and _folds_nothing(node):
                _view_as_folded(module, node)
    softmaxes = (aten.softmax.int, aten._log_softmax.default)
    sweeps = dict.fromkeys(softmaxes, _softmax_sweeps)
    sweeps[aten.layer_norm.default] = functools.partial(
        _layer_norm_sweeps,
        ones_weights=ones_weights,
        lanes=config.reducer_lanes,
    )
    sweeps[aten.rms_norm.default] = _rms_norm_sweeps
    pieces = functools.partial(_reduction_pieces, lanes=config.vector_lanes)
    sweeps.update(dict.fromkeys(_REDUCTIONS, pieces))
    judged = set()

    def unfoldable(node):
        if node in judged:
            return False
        judged.add(node)
        if node.target is aten._log_softmax.default:
            return True
        module = node.graph.owning_module
        if _over_last_dim(node) and not on_vector_unit(node):
            return False
        if node.target in _REDUCTIONS:
            pad_reduction_rows(
                module,
                node,
                config.vector_lanes,
                config.reducer_lanes,
                on_unit,
            )
        elif node.target is aten.rms_norm.default:
            pad_rms_norm_row(module, node, config.reducer_lanes, on_unit)
        if not _over_last_dim(node):
            return True
        waits = waits_for_stores_alone(node, config)
        return (
            waits is None
            or (waits and _is_stored_as_it_is(node))
            or _is_read_in_pieces(node, config)
        )

    # A walk that rewrites nothing judges no new op.
    while True:
        count = len(judged)
        decompose_unsupported_ops(model, sweeps, unfoldable)
        if len(judged) == count:
            break
    for weight in ones_weights:
        if not weight.users:
            model.graph.erase_node(weight)
            delattr(model, weight.target)
    model.recompile()


def supply_layer_norm_weights(model):
    """Give each layer norm of ``model`` that has no weight a weight of ones,
    of its normalized shape and its input's dtype.

    The toolchain's layer norm always multiplies by a weight it fetches
    (``map_layer_norm``, ``toolchain/LayerNorm.h``); only its bias is
    optional.  A product by one is exact, so the result is unchanged.

    Args:
        model: The graph module, rewritten in place.

    Returns:
        The ``get_attr`` nodes of the weights it made.
    """
    weights = []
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
        weights.append(weight)
    return weights


_SPMM_CSR = torch.ops.quantized_ops.spmm_csr.default


def refuse_lone_spmm(model):
    """Refuse an ``spmm_csr`` no GEMM took in as its CSR operands
    (``fold_spmm_into_gemms``): the SpMM unit runs only beside the systolic
    array's GEMM, adding its result into the GEMM's sums
    (``map_matrix_operation``, ``toolchain/MatrixOps.h``).

    Raises:
        NotImplementedError: ``model`` holds such an ``spmm_csr``.
    """
    for spmm in model.graph.find_nodes(op="call_function", target=_SPMM_CSR):
        raise NotImplementedError(
            f"{spmm.name}: an spmm_csr not added to an MX GEMM on its "
            "weight; the SpMM unit runs only beside the systolic array's "
            "GEMM (map_matrix_operation, toolchain/MatrixOps.h)"
        )


def rewrite_for_vector_unit(model, config):
    """Voyager's own rewrite of the graph (``Backend.transform``): an
    ``spmm_csr`` left apart from a GEMM refused (``refuse_lone_spmm``),
    every layer norm given the weight the toolchain reads
    (``supply_layer_norm_weights``), then the softmaxes and norms the
    vector unit cannot run as one op split into sweeps
    (``split_unfoldable_row_reductions``), also in the branches of a
    ``cond``.

    Args:
        model: The graph module, rewritten in place.
        config: The ``AcceleratorConfig``.
    """
    refuse_lone_spmm(model)
    ones_weights = supply_layer_norm_weights(model)
    split_unfoldable_row_reductions(model, config, ones_weights)
