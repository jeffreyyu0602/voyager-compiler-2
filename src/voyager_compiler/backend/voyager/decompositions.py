"""Voyager's decomposition table: ops its vector unit computes only as a
chain of the ops it has.

The vector pipeline has an add, a subtract, a multiply, a divide, a negate,
``exp``, ``abs``, ``relu``, a square, the quantizes, the polynomial
activations (``toolchain/Common.h``'s ``vector_unit_ops`` and ``poly_ops``),
and a reducer with a sum and a maximum followed by a square root, a
reciprocal and a scale; ``planner/units.rs`` places them.  Each entry
rewrites one op it has no stage for into those ops, with the arithmetic of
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
the graph) splits a softmax or norm whose row no tile holds into ops whose
reductions split across tiles, gives a layer norm without a weight a
weight of ones, which the toolchain reads, and has an op read a broadcast
operand no fetch repeats stored repeated to whole vectors.
"""

import functools
import math
from dataclasses import dataclass

import torch

from voyager_compiler._native import stored_repeat
from voyager_compiler.codegen.node_info import (
    is_elementwise_node,
    is_view,
    is_window,
    node_dtype_bits,
)
from voyager_compiler.codegen.tiling import build_tiler, search_tiling
from voyager_compiler.codegen.transform import (
    decompose_unsupported_ops,
    pad_reduction_rows,
    pad_rms_norm_row,
    pad_softmax_lanes,
)
from voyager_compiler.export_utils import create_getattr_from_value
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.shape_prop import get_arg_value, propagate_shape

from .adapter import VECTOR_UNIT, unit_of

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


_SOFTMAXES = (
    aten.softmax.int,
    aten._softmax.default,
    aten._log_softmax.default,
)
_QUANTIZES = (
    torch.ops.quantized_ops.quantize.default,
    torch.ops.quantized_ops.quantize_mx.default,
)
# The reductions the vector unit folds a row with, which a softmax or norm
# is split into; one no tile holds is cut into pieces of its dim.
_REDUCTIONS = (aten.sum.dim_IntList, aten.mean.dim, aten.amax.default)


def _over_last_dim(row_op):
    """Whether ``row_op``, a softmax, a norm or a reduction, reduces its
    input's last dim as its split requires: a norm's normalized dims
    always end with it, and a reduction's pieces may be of any dim."""
    if row_op.target not in _SOFTMAXES:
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


def _waits_for_stores(node, found):
    """Whether each step of softmax ``node``, tiled as ``found``, waits until
    the row before it is stored.

    A softmax holds the tile it writes for all of its launches, so it does
    when the scratchpad has room for one tile of the result alone; split into
    sweeps, only the last one waits. A tile of several rows would be a smaller
    one instead, and a quantize behind the softmax leaves a smaller result.
    """
    if node.target not in _SOFTMAXES or math.prod(found.grid) == 1:
        return False
    (result,) = found.passes[-1].out_specs
    one_row = math.prod(result.tile_sizes[:-1]) == 1
    quantized = all(user.target in _QUANTIZES for user in node.users)
    return one_row and found.placement.slots[result.name] == 1 and not quantized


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
    if node.target not in _SOFTMAXES:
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
            if not fits and any(
                map(is_gemm_op, _readers_through(codes, _moves))
            ):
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
    (``_waits_for_stores``), and one that a GEMM reads in pieces of its row
    (``_is_read_in_pieces``).  The tile
    search of the op as a kernel of its own decides whether a row fits: a
    row the scratchpad cannot hold, or one over the vectors a reduce pass
    folds (``Planner.regions``, from the build's ``reduce_count`` and
    ``reducer_lanes``), has no tiling.  Such an op is rewritten into its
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

    for module in _graph_modules(model):
        for node in list(module.graph.nodes):
            if node.target in _SOFTMAXES and _over_last_dim(node):
                if on_vector_unit(node):
                    pad_softmax_lanes(module, node, config.vector_lanes)
            elif node.target in _REDUCTIONS and _folds_nothing(node):
                _view_as_folded(module, node)
    sweeps = dict.fromkeys(_SOFTMAXES, _softmax_sweeps)
    sweeps[aten.layer_norm.default] = functools.partial(
        _layer_norm_sweeps,
        ones_weights=ones_weights,
        lanes=config.reducer_lanes,
    )
    sweeps[aten.rms_norm.default] = _rms_norm_sweeps
    pieces = functools.partial(_reduction_pieces, lanes=config.vector_lanes)
    sweeps.update(dict.fromkeys(_REDUCTIONS, pieces))
    tiler = build_tiler(config)
    judged = set()

    def unfoldable(node):
        if node in judged:
            return False
        judged.add(node)
        module = node.graph.owning_module
        if _over_last_dim(node) and not on_vector_unit(node):
            return False
        if node.target in _REDUCTIONS:
            pad_reduction_rows(
                module,
                node,
                config.vector_lanes,
                config.reducer_lanes,
                on_vector_unit,
            )
        elif node.target is aten.rms_norm.default:
            pad_rms_norm_row(module, node, config.reducer_lanes, on_vector_unit)
        if not _over_last_dim(node):
            return True
        found = search_tiling(node, tiler)
        return (
            found is None
            or _waits_for_stores(node, found)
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
    array's GEMM, adding its product into the GEMM's sums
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


# The ops whose tensor operand a vector fetch reads beside the stream,
# with broadcasting.
_SIDE_BROADCAST_OPS = (
    aten.add.Tensor,
    aten.sub.Tensor,
    aten.mul.Tensor,
    aten.div.Tensor,
)


def store_short_row_repeats(model, config):
    """Have each vector op read a broadcast operand a fetch cannot repeat
    stored repeated to whole vectors (``stored_repeat``).

    A fetch repeats whole vectors of consecutive elements, so an
    operand broadcast across a dim with a run of moving elements inside it
    that is not whole vectors is read wrong.  The op then reads the
    operand through an ``expand`` to the copies that make the run whole
    vectors, the op's operands and result viewed with the dim split: for
    ``x [4, 32] * s [32]`` over 64 lanes, ``x`` viewed ``[2, 2, 32]`` times
    ``s`` expanded to ``[1, 2, 32]``, viewed back to ``[4, 32]``.  The
    expand repeats a short run itself, so it is stored before the kernel
    that reads it and priced as a copy.

    Args:
        model: The graph module, rewritten in place.
        config: The ``AcceleratorConfig``; a vector holds its
            ``vector_lanes`` elements.
    """
    graph = model.graph
    # One stored repeat per source and shape, read by every op needing it.
    repeats = {}
    for node in list(graph.nodes):
        if node.target not in _SIDE_BROADCAST_OPS:
            continue
        if unit_of(node, config).unit != VECTOR_UNIT:
            continue
        shape = tuple(node.value.shape)
        for operand in node.args[:2]:
            if not isinstance(operand, torch.fx.Node):
                continue
            source = operand
            if source.target is aten.expand.default:
                source = source.args[0]
            value = getattr(source, "value", None)
            if not isinstance(value, torch.Tensor) or value.numel() == 1:
                continue
            plan = stored_repeat(tuple(value.shape), shape, config.vector_lanes)
            if plan is not None:
                _read_stored_repeat(model, node, operand, source, plan, repeats)
                break
    graph.lint()
    model.recompile()


@dataclass(frozen=True)
class StoredRepeatRead:
    """How an op reads a stored repeat (``store_short_row_repeats``), kept
    in its ``meta["stored_repeat"]`` so a kernel can read the broadcast
    again (``read_repeats_on_padded_rows``).

    Attributes:
        position: The argument that is the stored repeat.
        stored: The stored repeat's shape with the split dims, unfolded.
        viewed: The broadcast operand's shape in those dims: a dim where it
            is smaller than ``stored`` holds the stored copies.
        operand: The broadcast operand's shape, aligned to ``shape``'s rank.
        shape: The op's result before the split.
    """

    position: int
    stored: tuple
    viewed: tuple
    operand: tuple
    shape: tuple


def read_repeats_on_padded_rows(group):
    """Have each op of the fused ``group`` that reads a stored repeat
    (``StoredRepeatRead``) beside an operand regrouped from a window of a
    value the group computes read its operands as traced instead: the
    window and the stored repeat's first copy, broadcast.  Regrouping a
    window of another buffer is not built (``PassPlanner.
    _read_views_in_place``); a pass reads such a window in rows padded to
    whole vectors, where a fetch repeats the broadcast operand's padded
    row as a whole vector (``plan.vector._pad_rows``), so the plain
    broadcast is read right.  The stored repeat is still read, its first
    copy only.  Voyager's ``NormalizationConfig.restate``.

    Args:
        group: The group's ``GraphModule``, rewritten in place.
    """
    graph = group.graph
    changed = False
    for node in list(graph.nodes):
        read = node.meta.get("stored_repeat")
        if read is None:
            continue
        regrouped = {
            index: argument
            for index, argument in enumerate(node.args)
            if index != read.position and isinstance(argument, torch.fx.Node)
        }
        if not all(
            argument.target is aten.reshape.default
            for argument in regrouped.values()
        ) or not any(
            is_window(argument.args[0])
            and argument.args[0].args[0].op != "placeholder"
            for argument in regrouped.values()
        ):
            continue
        repeat = node.args[read.position]
        run = _first_copy_run(read, tuple(repeat.shape))
        if run is None:
            continue

        def made(target, args):
            new = graph.call_function(target, args)
            new.meta["dtype"] = node.meta.get("dtype")
            propagate_shape(new, group)
            return new

        with graph.inserting_before(node):
            source = _repeated_in_group(repeat)
            if source is None:
                # The first copy, a slice of the input its load takes.
                source = made(aten.slice.Tensor, (repeat, -1, 0, run))
            copy = made(aten.reshape.default, (source, list(read.operand)))
            args = list(node.args)
            args[read.position] = copy
            for index, argument in regrouped.items():
                args[index] = argument.args[0]
            plain = made(node.target, tuple(args))
            viewed = made(aten.reshape.default, (plain, list(node.shape)))
        node.replace_all_uses_with(viewed)
        graph.erase_node(node)
        for argument in regrouped.values():
            if not argument.users:
                graph.erase_node(argument)
        changed = True
    if changed:
        graph.eliminate_dead_code()
        graph.lint()
        group.recompile()


def _repeated_in_group(repeat):
    """The value the stored repeat ``repeat`` repeats, when the group
    computes the repeat from it through views and one ``expand``
    (``_read_stored_repeat``); ``None`` otherwise."""
    node, expands = repeat, 0
    while is_view(node) or node.target is aten.expand.default:
        expands += node.target is aten.expand.default
        node = node.args[0]
    return node if expands == 1 else None


def _first_copy_run(read, repeat_shape):
    """How many elements from the start of the stored repeat of ``read``
    (``StoredRepeatRead``), stored as ``repeat_shape``, hold its first
    copy along its last dim: the copies along one dim, every dim outside
    it of one element, so the first copy is the run that starts the stored
    repeat.  ``None`` for another layout."""
    copied = [
        dim
        for dim, (kept, stored) in enumerate(zip(read.viewed, read.stored))
        if kept != stored
    ]
    if (
        len(copied) != 1
        or math.prod(read.stored[: copied[0]]) != 1
        or math.prod(repeat_shape[:-1]) != 1
    ):
        return None
    return math.prod(read.stored[copied[0] + 1 :])


def _regrouped_from(node):
    """The value ``node`` regroups through views alone (``is_view``), which
    keep its elements in row-major order: two nodes of one shape that
    regroup one value hold the same elements."""
    while isinstance(node, torch.fx.Node) and is_view(node):
        node = node.args[0]
    return node


def _read_stored_repeat(model, node, operand, source, plan, repeats):
    """Have ``node`` read ``operand``, a broadcast of ``source``, through
    the stored repeat ``plan`` (``stored_repeat``): it computes on
    the split dims, and its readers read it viewed back.  ``repeats`` holds
    the stored repeats made so far by the value the source regroups
    (``_regrouped_from``) and shape: an op reading one already made reads
    it, so the repeat is stored once and its readers share it."""
    graph = model.graph
    split, viewed, stored, copied = plan
    shape = list(node.value.shape)

    def make(target, args, like):
        made = graph.call_function(target, args)
        propagate_shape(made, model)
        made.meta["dtype"] = like.meta.get("dtype")
        return made

    def in_split(value_shape):
        # The value's dims in the split dims: a split dim of one element
        # stays one element in both its parts.
        aligned = [1] * (len(shape) - len(value_shape)) + list(value_shape)
        sizes, position = [], 0
        for size, full in zip(aligned, shape):
            parts = []
            product = 1
            while product < full or not parts:
                parts.append(split[position])
                product *= split[position]
                position += 1
            sizes += parts if size == full else [1] * len(parts)
        return sizes

    tensors = [
        argument
        for argument in node.args
        if argument is not operand
        and isinstance(getattr(argument, "value", None), torch.Tensor)
    ]
    shapes = [in_split(tuple(t.value.shape)) for t in tensors] + [stored]
    # A split adds a dim; the stored run and what reads it beside it then
    # fold into one dim when every operand is whole or one element along
    # all of them, so the op has no more dims than it had.
    folds = len(split) > len(shape) and all(
        all(d == 1 for d in s[copied:]) or s[copied:] == split[copied:]
        for s in shapes
    )

    def fold(sizes):
        if not folds:
            return sizes
        return sizes[:copied] + [math.prod(sizes[copied:])]

    with graph.inserting_before(node):
        args = []
        for argument in node.args:
            if argument is operand:
                key = (
                    _regrouped_from(source),
                    tuple(source.value.shape),
                    tuple(viewed),
                    tuple(fold(stored)),
                )
                if key not in repeats:
                    viewed_source = make(
                        aten.reshape.default, (source, viewed), source
                    )
                    expanded = make(
                        aten.expand.default, (viewed_source, stored), source
                    )
                    if fold(stored) != stored:
                        expanded = make(
                            aten.reshape.default,
                            (expanded, fold(stored)),
                            source,
                        )
                    repeats[key] = expanded
                args.append(repeats[key])
            elif argument in tensors:
                sizes = fold(in_split(tuple(argument.value.shape)))
                args.append(
                    make(aten.reshape.default, (argument, sizes), argument)
                )
            else:
                args.append(argument)
    node.args = tuple(args)
    node.meta["stored_repeat"] = StoredRepeatRead(
        list(node.args).index(repeats[key]),
        tuple(stored),
        tuple(viewed),
        (1,) * (len(shape) - source.value.dim()) + tuple(source.value.shape),
        tuple(shape),
    )
    propagate_shape(node, model)
    with graph.inserting_after(node):
        result = make(aten.reshape.default, (node, shape), node)
    node.replace_all_uses_with(result, delete_user_cb=lambda u: u is not result)
    if operand.target is aten.expand.default and not operand.users:
        graph.erase_node(operand)


def rewrite_for_vector_unit(model, config):
    """Voyager's own rewrite of the graph (``Backend.transform``): an
    ``spmm_csr`` left apart from a GEMM refused (``refuse_lone_spmm``),
    every layer norm given the weight the toolchain reads
    (``supply_layer_norm_weights``), then the softmaxes and norms the
    vector unit cannot run as one op split into sweeps
    (``split_unfoldable_row_reductions``), and each broadcast operand no
    fetch repeats read stored repeated to whole vectors
    (``store_short_row_repeats``). The branches of a ``cond`` are rewritten
    alike.

    Args:
        model: The graph module, rewritten in place.
        config: The ``AcceleratorConfig``.
    """
    refuse_lone_spmm(model)
    ones_weights = supply_layer_norm_weights(model)
    split_unfoldable_row_reductions(model, config, ones_weights)
    for module in _graph_modules(model):
        store_short_row_repeats(module, config)
        module.recompile()
