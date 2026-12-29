"""Trainium's decomposition table: ops no engine computes as they stand,
rewritten into ops one does (``Backend.decompositions``).

No engine scans along a tile, so a floating-point ``cumsum`` is TensorE's
matmul by a triangular matrix of ones: ``y[..., i] = sum_{j <= i} x[...,
j]``, the scanned dim moved last, a scan longer than ``MAX_MATMUL_SCAN``
in blocks of that length whose totals are scanned again and added.
TensorE accumulates the products in float32 PSUM and rounds the sum once,
where a scan rounds every partial sum.  A cumsum casting integer values
to an integer dtype (transformers' expert offsets), or counting boolean
flags (a padding mask's positions), scans in float32, exact below
``2**24``.  Every other ``cumsum`` runs on the CPU.

An ``index`` by constant index tensors over its source's leading dims
(a mask function's ``mask[batch, kv]``) reads its source's rows at
constant flat positions: a view of them when the positions are one run,
else one gather by those positions (row DMAs, or the one-hot matmul of
narrow rows below).

No engine bins values either, so a ``histc`` of integers cast to floating
point, one bin per integer of ``[min, max]``, is a one-hot ``eq`` of each
value against the bins' integers, summed over the values: exact, as every
bin counts 0/1 terms in float32.

No DMA adds rows it scatters at repeated positions, so an accumulating
``index_put`` -- an embedding's gradient, its rows summed at repeated ids
-- is a one-hot matmul: ``self + eq(p[:, None], 0..N-1)^T @ rows``,
TensorE summing the rows of each position in float32 PSUM.
A ``_grouped_mm`` (transformers' grouped experts) runs as a
``block_gemm``: its offsets become a schedule of blocks of rows, each one
expert's, computed exactly in float32 on the engines, and the kernel runs
as many blocks as the schedule says, so an expert with no rows has no
block and its weights are not read.

No engine casts a float to a boolean as torch does: an engine's conversion
truncates, so 0.3 would be false.  Such a cast is ``x != 0``, true for any
nonzero value, NaN included.

A ``max`` or ``min`` along a dim whose positions nothing reads is an
``amax`` or ``amin``, exact in any dtype; another ``max`` over a dim
dropping it is the ``max`` keeping it, which VectorE selects, and a view
of each result without the dim.

Which rewrite takes an op, and why, is decided once (``rewritten.
rewrite_of``): the table's one rule builds the chain that decision names
(``RULES``).

An ``addmm`` (lowering an LSTM to core ATen writes its gates so, after the
export rewrote the GEMMs) is rewritten as the export rewrites one, the
GEMM ``export_utils._product`` picks: a ``linear`` with its bias, or the
GEMM and an ``add``, which TensorE computes.

The writer squares a tile; a ``pow`` to a whole power from 3 is a chain
of squares and multiplies, squaring left to right over the power's bits;
to 1 its input, to 0 ones, and to 1/2 or -1/2 ScalarE's ``sqrt`` or
``rsqrt``.

The core-ATen lowering of ``cumprod`` writes a running product as an
``L x L`` masked product (L times the elements, its operand read broadcast
along the rows); a running product of ``exp(w)`` is ``exp(cumsum(w))``,
the cumsum TensorE's matmul by a triangle of ones in float32 PSUM.

A group norm of rows (``[N, C]``, rwkv7's per-head norm) is a layer norm
of each row's groups (``[N, G, C / G]``), then the per-channel affine: the
same moments, so the same values.
"""

import functools
import math
import operator
from dataclasses import dataclass

import torch

from voyager_compiler.codegen import ExactOnIntegers, values_alone
from voyager_compiler.export_utils import _product, create_getattr_from_value
from voyager_compiler.shape_prop import (
    constant_value,
    get_arg_value,
    set_node_value,
)

from .hardware import PARTITIONS
from .ops import BLOCK_GEMM
from .rewritten import (
    IDENTITY_POWER,
    SQUARE_POWER,
    ZERO_POWER,
    constant_index_positions,
    narrow_rows,
    positions_run,
    rewrite_of,
    running_product_of_exp,
    warn_of_host,
    whole_power,
)

aten = torch.ops.aten

# The longest scan a matmul by a triangular matrix replaces: the matrix
# grows with the square of the length (2048 -> 8 MiB in BF16).  A longer
# scan is cut into blocks of this length.
MAX_MATMUL_SCAN = 2048
# How many compares a pick by two digits has to save: it takes two kernels
# more than one by a whole one-hot matrix, about the time of so many.
LEAST_SAVED_COMPARES = 1 << 21
# Ops whose result holds integers when their operands do: views, casts,
# copies, sums and products.
INTEGER_PRESERVING = frozenset(
    {
        aten.reshape.default,
        aten.view.default,
        aten.permute.default,
        aten.slice.Tensor,
        aten.unsqueeze.default,
        aten.squeeze.dim,
        aten.expand.default,
        aten.clone.default,
        aten._to_copy.default,
        aten.constant_pad_nd.default,
        aten.matmul.default,
        aten.mm.default,
        aten.add.Tensor,
        aten.sub.Tensor,
        aten.mul.Tensor,
        aten.sum.dim_IntList,
        aten.cumsum.default,
    }
)
# The ops of ``INTEGER_PRESERVING`` whose number operands are values, not
# dims or sizes.
ARITHMETIC = frozenset(
    {
        aten.add.Tensor,
        aten.sub.Tensor,
        aten.mul.Tensor,
        aten.constant_pad_nd.default,
    }
)
# The ops making a tensor of zeros, and those making one of a value.
ZEROS = (aten.zeros.default, aten.new_zeros.default, aten.zeros_like.default)
FULLS = (aten.full.default, aten.new_full.default, aten.full_like.default)
# The ops between a ``topk``'s positions and the keys a ``sort`` takes:
# views and casts, which keep the positions' bound.
KEY_VIEWS = frozenset(
    {
        aten.reshape.default,
        aten.view.default,
        aten.flatten.using_ints,
        aten.clone.default,
        aten.to.dtype,
        aten._to_copy.default,
    }
)
# The ops writing values at indices (``inv[perm] = arange``).
INDEX_PUTS = (aten.index_put.default, aten.index_put_.default)
# ``_grouped_mm``'s arguments after its two matrices, in order.
GROUPED_MM_OPTIONS = ("offs", "bias", "out_dtype")
# The most rows a ``_grouped_mm`` block holds: a partition's worth, the
# rows of one GEMM.
BLOCK_ROWS = PARTITIONS
# ``histc``'s arguments after its input, in order, with their defaults.
HISTC_DEFAULTS = {"bins": 100, "min": 0, "max": 0}
# The casts a ``histc``'s integer input reaches it through.
CASTS = (aten._to_copy.default,)


def _cumsum(node, emit):
    """How does TensorE compute ``cumsum(x, dim, dtype)``?  As a scan of
    ``x`` along ``dim`` moved last (``_scan_last``).  A cumsum of integers
    or booleans, or one casting to an integer dtype, scans ``x`` in float32
    (TensorE multiplies no integers) and casts the sums back: exact when
    ``x`` holds integers (``_holds_integers``) and every partial sum is
    below ``2**24`` in magnitude, which ``hardware.unit_of`` checks of an
    integer ``x`` (``counts_flags``).

    Raises:
        NotImplementedError: the cumsum casts its result to an integer
            dtype from values the graph does not show to be integers.
    """
    source, dim = node.args[:2]
    value = source.value
    dtype = node.value.dtype
    casts = dtype != value.dtype
    if not dtype.is_floating_point and casts and not _holds_integers(source):
        raise NotImplementedError(
            f"{node.name}: a cumsum casting {value.dtype} to {dtype}: a scan "
            "in float32 does not cut each value to an integer first"
        )
    in_float32 = casts or not value.is_floating_point()
    if in_float32 and value.dtype != torch.float32:
        source = emit(aten._to_copy.default, source, dtype=torch.float32)
    rank = value.dim()
    dim %= rank
    last = rank - 1
    order = list(range(rank))
    order[dim], order[last] = last, dim
    if rank == 1:
        # A matmul takes a row as a matrix of one row.
        row = emit(aten.reshape.default, source, [1, value.numel()])
        scanned = emit(aten.reshape.default, _scan_last(node, row, emit), [-1])
    elif dim == last:
        scanned = _scan_last(node, source, emit)
    else:
        moved = emit(aten.permute.default, source, order)
        scanned = _scan_last(node, moved, emit)
        scanned = emit(aten.permute.default, scanned, order)
    if in_float32 and dtype != torch.float32:
        return emit(aten._to_copy.default, scanned, dtype=dtype)
    return scanned


def _scan_last(node, source, emit):
    """How does TensorE scan ``source`` along its last dim, of length L,
    for ``node``?  Up to ``MAX_MATMUL_SCAN`` as ``source @ U``, ``U`` the
    upper-triangular ones (``U[j, i] = 1`` for ``j <= i``) in its dtype.
    Longer, in blocks of ``MAX_MATMUL_SCAN`` (the last padded with zeros):
    each block scanned by ``U``, then each block's total (its scan's last
    element) scanned across the blocks by the strictly upper-triangular
    ones and added to the block's elements.  A non-finite element turns
    the sums before it to NaN (``0 * inf``), where a scan leaves them
    finite.

    Raises:
        NotImplementedError: L needs more than ``MAX_MATMUL_SCAN`` blocks.
    """
    value = source.value
    length = value.shape[-1]
    if length <= MAX_MATMUL_SCAN:
        upper = _triangle(node, "prefix_ones", length, value.dtype, 0)
        return emit(aten.matmul.default, source, upper)
    blocks = math.ceil(length / MAX_MATMUL_SCAN)
    if blocks > MAX_MATMUL_SCAN:
        raise NotImplementedError(
            f"{node.name}: a cumsum over {length} elements: Trainium scans "
            f"at most {MAX_MATMUL_SCAN} blocks of {MAX_MATMUL_SCAN}"
        )
    padded = blocks * MAX_MATMUL_SCAN
    lead = list(value.shape[:-1])
    rows = math.prod(lead)
    if padded != length:
        source = emit(
            aten.constant_pad_nd.default, source, [0, padded - length], 0.0
        )
    # Every block is a row of one matrix, so the triangle is read once.
    split = emit(aten.reshape.default, source, [rows * blocks, MAX_MATMUL_SCAN])
    upper = _triangle(node, "prefix_ones", MAX_MATMUL_SCAN, value.dtype, 0)
    within = emit(aten.matmul.default, split, upper)
    end = MAX_MATMUL_SCAN
    totals = emit(aten.slice.Tensor, within, 1, end - 1, end)
    totals = emit(aten.reshape.default, totals, [rows, blocks])
    strict = _triangle(node, "block_ones", blocks, value.dtype, 1)
    offsets = emit(aten.matmul.default, totals, strict)
    offsets = emit(aten.reshape.default, offsets, [rows * blocks, 1])
    scanned = emit(aten.add.Tensor, within, offsets)
    scanned = emit(aten.reshape.default, scanned, lead + [padded])
    if padded == length:
        return scanned
    return emit(aten.slice.Tensor, scanned, len(lead), 0, length)


def _triangle(node, suffix, size, dtype, diagonal):
    """A constant of ``node``'s graph named after it with ``suffix``: the
    ``size`` x ``size`` ones on and above the ``diagonal``-th diagonal
    (``torch.triu``), in ``dtype``."""
    ones = torch.ones(size, size, dtype=dtype).triu(diagonal)
    return _constant(node, suffix, ones)


def _constant(node, suffix, value):
    """``value`` as a constant of ``node``'s graph, named after ``node``
    with ``suffix``, ahead of it."""
    graph = node.graph
    with graph.inserting_before(node):
        constant = create_getattr_from_value(
            graph.owning_module, graph, f"{node.name}_{suffix}", value
        )
    set_node_value(constant, value)
    return constant


def _holds_integers(node):
    """Does the graph show that ``node`` holds only integers?  True for a
    value of a non-floating-point dtype, a ``histc``'s counts, a constant
    whose values are integers, and the result of an op of
    ``INTEGER_PRESERVING`` whose tensor operands all hold integers and
    whose number operands are integers; false otherwise."""
    value = node.value
    if isinstance(value, torch.Tensor) and not value.is_floating_point():
        return True
    if node.op == "get_attr":
        constant = constant_value(node.graph.owning_module, node)
        return bool(torch.equal(constant, constant.round()))
    if node.op != "call_function":
        return False
    if node.target is aten.histc.default:
        return True
    if node.target not in INTEGER_PRESERVING:
        return False
    arguments = [*node.args, *node.kwargs.values()]
    operands = [a for a in arguments if isinstance(a, torch.fx.Node)]
    numbers = [
        a
        for a in arguments
        if isinstance(a, float) and node.target in ARITHMETIC
    ]
    return all(float(n).is_integer() for n in numbers) and all(
        _holds_integers(operand) for operand in operands
    )


def _max_values(node, emit):
    """``max`` along a dim whose positions nothing reads
    (``positions_read``) as the ``amax`` over the dim, which VectorE reduces
    exactly for any dtype."""
    amax = functools.partial(emit, aten.amax.default)
    return values_alone(node, amax)


def _max_keeping_dim(node, emit):
    """``max`` over a dim that drops it, as the ``max`` keeping it (the
    select ``max8`` makes, ``hardware.SELECTS``) and a view of each result
    without the dim; ``None`` for one keeping it already.

    Args:
        node: The ``max.dim``.
        emit: The decomposition's op maker.
    """
    source, dim = node.args[0], node.args[1]
    if get_arg_value(node, 2, "keepdim", False):
        return None
    kept = emit(aten.max.dim, source, dim, True)
    return tuple(
        emit(aten.reshape.default, emit(operator.getitem, kept, i), shape)
        for i, shape in enumerate(list(v.shape) for v in node.value)
    )


def _sorted_topk(node, emit):
    """``topk`` with ``sorted=False`` as the sorted one: an unsorted
    topk's order is unspecified, and the select (``max8``) makes the
    sorted order, largest first, so the graph states the order the
    hardware writes."""
    source, k = node.args[:2]
    dim = get_arg_value(node, 2, "dim", -1)
    largest = get_arg_value(node, 3, "largest", True)
    kept = emit(aten.topk.default, source, k, dim, largest, True)
    return tuple(emit(operator.getitem, kept, i) for i in range(2))


def _vector_matmul(node, emit):
    """A batched matmul contracting a few elements
    (``rewritten.small_batched_matmul``) as the sum of products:
    ``a [.., M, K]`` broadcast to ``[.., M, K, N]`` times ``b [.., K, N]``,
    summed over ``K``."""
    a, b = node.args[:2]
    product = emit(
        aten.mul.Tensor,
        emit(aten.unsqueeze.default, a, -1),
        emit(aten.unsqueeze.default, b, -3),
    )
    return emit(aten.sum.dim_IntList, product, [-2])


def _min_values(node, emit):
    """``min`` along a dim whose positions nothing reads
    (``positions_read``) as the ``amin`` over the dim, which VectorE reduces
    exactly for any dtype."""
    amin = functools.partial(emit, aten.amin.default)
    return values_alone(node, amin)


def _histc(node, emit):
    """How do one-hot sums compute ``histc(x, bins, min, max)`` of integer
    values, ``x`` an integer tensor cast to floating point, one bin per
    integer of ``[min, max]``?  As ``ones @ eq(x[:, None], levels)`` in
    ``x``'s dtype, ``levels`` the integers ``min..max`` and ``ones`` a row
    of ones, both constants of the graph.  Each value lands in the bin of
    its integer (``histc``'s bin of width ``(max - min) / bins`` holds
    exactly one integer), and a value outside ``[min, max]`` in none.

    Raises:
        NotImplementedError: ``x`` is not cast from an integer tensor, or
            ``bins`` is not ``max - min + 1``.
    """
    source = node.args[0]
    options = {**HISTC_DEFAULTS, **dict(zip(HISTC_DEFAULTS, node.args[1:]))}
    bins, low, high = options["bins"], options["min"], options["max"]
    cast = source.op == "call_function" and source.target in CASTS
    if not cast or source.args[0].value.is_floating_point():
        raise NotImplementedError(
            f"{node.name}: a histc of values not cast from an integer "
            "tensor: Trainium bins only integers, one per bin"
        )
    if bins != high - low + 1 or low != int(low):
        raise NotImplementedError(
            f"{node.name}: a histc of {bins} bins over [{low}, {high}]: "
            "Trainium bins only integers, one per bin"
        )
    value = source.value
    levels = torch.arange(int(low), int(high) + 1, dtype=value.dtype)
    flat = emit(aten.reshape.default, source, [-1, 1])
    hits = emit(aten.eq.Tensor, flat, _constant(node, "levels", levels))
    one_hot = emit(aten._to_copy.default, hits, dtype=value.dtype)
    # A sum across rows is a matmul by a row of ones on TensorE: no other
    # engine reduces across the partitions.
    ones = torch.ones(1, value.numel(), dtype=value.dtype)
    counts = emit(aten.matmul.default, _constant(node, "ones", ones), one_hot)
    return emit(aten.reshape.default, counts, [bins])


def _zeros(node):
    """Whether ``node`` makes a tensor of zeros: ``zeros``, ``new_zeros``,
    ``zeros_like``, or a ``full`` / ``new_full`` / ``full_like`` of 0, or
    is a folded constant one of those made (its ``producer`` graph's one
    call), judged by the call, never by the constant's contents."""
    producer = node.meta.get("producer") if node.op == "get_attr" else None
    if isinstance(producer, torch.fx.GraphModule):
        (output,) = producer.graph.find_nodes(op="output")
        node = output.args[0]
        if not isinstance(node, torch.fx.Node):
            return False
    if node.op != "call_function":
        return False
    if node.target in ZEROS:
        return True
    if node.target in FULLS:
        value = node.args[1] if len(node.args) > 1 else None
        return value == 0
    return False


def _accumulate_rows(node, emit):
    """How does TensorE compute an accumulating ``index_put(self, [p],
    rows, accumulate=True)`` along the first dim of ``self``, ``N`` rows
    long?  As ``self + one_hot^T @ rows``, ``one_hot = eq(p[:, None],
    levels)`` in ``rows``'s dtype, ``levels`` the constant ``0..N-1``: each
    row lands at its position, the rows of a repeated position summed in
    float32 PSUM, rounded once.  A negative position counts from the end
    (``p + N`` where ``p < 0``), as torch does; one outside ``[-N, N)``
    lands nowhere.  ``self`` made of zeros (an embedding's gradient) is
    not added.  ``None`` for a replacing ``index_put``, which the index
    kernels scatter.

    Raises:
        NotImplementedError: An accumulating ``index_put`` along another
            dim than the first, by several index tensors or by a boolean
            mask, or of rows broadcast to the written block.
    """
    destination, indices, rows = node.args[:3]
    accumulate = node.args[3] if len(node.args) > 3 else False
    if not accumulate:
        return None
    if len(indices) != 1 or indices[0] is None:
        raise NotImplementedError(
            f"{node.name}: an accumulating index_put along another dim than "
            "the first or by several index tensors is not lowered on "
            "Trainium"
        )
    (positions,) = indices
    count, *row = destination.value.shape
    if positions.value.dtype == torch.bool or list(rows.value.shape) != [
        *positions.value.shape,
        *row,
    ]:
        raise NotImplementedError(
            f"{node.name}: an accumulating index_put by a boolean mask or of "
            "rows broadcast to the written block is not lowered on Trainium"
        )
    levels = torch.arange(count, dtype=positions.value.dtype)
    flat = emit(aten.reshape.default, positions, [-1, 1])
    negative = emit(aten.lt.Scalar, flat, 0)
    shift = emit(aten.mul.Scalar, negative, count)
    wrapped = emit(aten.add.Tensor, flat, shift)
    hits = emit(aten.eq.Tensor, wrapped, _constant(node, "levels", levels))
    one_hot = emit(aten._to_copy.default, hits, dtype=rows.value.dtype)
    width = math.prod(row)
    summed = emit(
        aten.matmul.default,
        emit(aten.permute.default, one_hot, [1, 0]),
        emit(aten.reshape.default, rows, [-1, width]),
    )
    summed = emit(aten.reshape.default, summed, [count, *row])
    if summed.value.dtype != destination.value.dtype:
        summed = emit(
            aten._to_copy.default, summed, dtype=destination.value.dtype
        )
    if _zeros(destination):
        # An embedding's gradient starts from zeros: no table to add to.
        return summed
    return emit(aten.add.Tensor, destination, summed)


def _sort(node, emit):
    """How does a counting sort compute ``sort(keys)``, ascending, of 1-D
    integer keys below a bound R the graph shows (``_key_bound``)?  In
    float32 on VectorE and TensorE, every value an integer below ``2**24``,
    so exactly, and stable (equal keys keep their order).  With S keys, an
    expert per partition and a key per column:

    - ``O[e, s] = (keys[s] == e)``, ``counts[e] = sum_s O[e, s]``,
      ``ends = Ls @ counts + counts`` (``Ls`` the strictly lower ones);
    - ``pos[s] = sum_e O[e, s] * (ends[e] - counts[e] + scan(O)[e, s] -
      1)``, key s's place in the sorted order, a matmul by a row of ones;
    - ``values[j] = sum_e (ends[e] <= j)``, the sorted keys from the counts
      alone;
    - ``perm[j] = sum_s (pos[s] == j) * s``, a matmul whose one-hot operand
      is built tile by tile as it is read (``_inverse``).

    The one neighbour the rule looks at: an ``index_put`` writing
    ``arange(S)`` at ``perm`` (the inverse permutation) is ``pos``, which
    its readers read instead.

    Raises:
        NotImplementedError: the keys are not 1-D, are sorted descending,
            or have no bound the graph shows.
    """
    keys = node.args[0]
    dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else -1)
    descending = node.kwargs.get(
        "descending", node.args[2] if len(node.args) > 2 else False
    )
    value = keys.value
    bound = _key_bound(keys)
    if value.dim() != 1 or descending or bound is None:
        raise NotImplementedError(
            f"{node.name}: a sort of {tuple(value.shape)} keys along dim "
            f"{dim}, descending {descending}, bound {bound}: Trainium "
            "sorts only 1-D integer keys ascending below a bound the graph "
            "shows (the positions of a topk)"
        )
    length = value.numel()
    f32 = torch.float32
    levels = torch.arange(bound, dtype=f32).reshape(bound, 1)
    slots = torch.arange(length, dtype=f32)
    row = emit(
        aten.reshape.default,
        emit(aten._to_copy.default, keys, dtype=f32),
        [1, -1],
    )
    hits = emit(aten.eq.Tensor, _constant(node, "levels", levels), row)
    one_hot = emit(aten._to_copy.default, hits, dtype=f32)
    counts = emit(aten.sum.dim_IntList, one_hot, [1], True)
    strictly_lower = torch.ones(bound, bound, dtype=f32).tril(-1)
    below = emit(
        aten.matmul.default,
        _constant(node, "below_ones", strictly_lower),
        counts,
    )
    ends = emit(aten.add.Tensor, below, counts)
    # scan(O)[e, s] - 1 counts the equal keys ahead of s where O is one.
    ahead = emit(aten.sub.Tensor, _scan_last(node, one_hot, emit), 1.0)
    places = emit(aten.add.Tensor, ahead, below)
    chosen = emit(aten.mul.Tensor, one_hot, places)
    ones = torch.ones(1, bound, dtype=f32)
    pos = emit(aten.matmul.default, _constant(node, "ones", ones), chosen)
    passed = emit(aten.le.Tensor, ends, _constant(node, "slots_row", slots))
    sorted_keys = emit(
        aten.matmul.default,
        _constant(node, "experts_ones", ones),
        emit(aten._to_copy.default, passed, dtype=f32),
    )
    perm = _inverse(node, pos, slots, emit)
    positions = emit(
        aten._to_copy.default,
        emit(aten.reshape.default, pos, [-1]),
        dtype=value.dtype,
    )
    _read_inverse_as(node, positions)
    return (
        emit(
            aten._to_copy.default,
            emit(aten.reshape.default, sorted_keys, [-1]),
            dtype=value.dtype,
        ),
        emit(
            aten._to_copy.default,
            emit(aten.reshape.default, perm, [-1]),
            dtype=value.dtype,
        ),
    )


def _inverse(node, places, slots, emit):
    """The permutation that ``places`` ``[1, S]`` is the inverse of:
    ``perm[places[s]] = s``, for the sort ``node``; ``slots`` are 0 to S-1.

    Of many it is ``perm[q, r] = sum_s high[q, s] * s * low[r, s]``, a matmul
    by the one-hot matrices of the digits of each place."""
    length = len(slots)
    f32 = torch.float32
    base = _digit_base(length, length)
    if base is None:
        column = _constant(node, "slots", slots.reshape(length, 1))
        placed = emit(aten.eq.Tensor, column, places)
        placed = emit(aten._to_copy.default, placed, dtype=f32)
        return emit(aten.matmul.default, placed, column)
    high, low = _digit_one_hots(node, places, length, base, 0, emit)
    high = emit(aten._to_copy.default, high, dtype=f32)
    high = emit(aten.mul.Tensor, high, _constant(node, "slots_row", slots))
    low = emit(aten._to_copy.default, low, dtype=f32)
    low = emit(aten.permute.default, low, [1, 0])
    perm = emit(aten.matmul.default, high, low)
    perm = emit(aten.reshape.default, perm, [-1])
    return emit(aten.slice.Tensor, perm, 0, 0, length)


def _key_bound(keys):
    """What bound R does the graph show ``keys`` are below?  The size of the
    dim a ``topk`` selects along, when ``keys`` are its positions through
    views and casts (``KEY_VIEWS``); ``None`` otherwise."""
    node = keys
    while node.op == "call_function" and node.target in KEY_VIEWS:
        node = node.args[0]
    is_positions = (
        node.op == "call_function"
        and node.target is operator.getitem
        and node.args[1] == 1
        and node.args[0].target is aten.topk.default
    )
    if not is_positions:
        return None
    top_k = node.args[0]
    dim = top_k.kwargs.get("dim", top_k.args[2] if len(top_k.args) > 2 else -1)
    return top_k.args[0].value.shape[dim]


def _read_inverse_as(sort, positions):
    """Point the readers of each ``index_put(x, [perm], arange(S))`` of
    ``sort``'s ``perm`` -- the inverse permutation, which writes every
    element of ``x`` -- at ``positions``, and drop it."""
    perms = [
        user
        for user in sort.users
        if user.target is operator.getitem and user.args[1] == 1
    ]
    length = positions.value.numel()
    for perm in perms:
        for user in list(perm.users):
            if not _writes_inverse(user, perm, length):
                continue
            user.replace_all_uses_with(positions)
            user.graph.erase_node(user)


def _writes_inverse(node, perm, length):
    """Is ``node`` an ``index_put`` writing ``arange(length)`` at ``perm``,
    whole and without accumulating?"""
    if node.target not in INDEX_PUTS:
        return False
    destination, indices, values = node.args[:3]
    accumulate = node.args[3] if len(node.args) > 3 else False
    if accumulate or list(indices) != [perm] or values.op != "get_attr":
        return False
    written = constant_value(node.graph.owning_module, values)
    return destination.value.shape == (length,) and torch.equal(
        written, torch.arange(length, dtype=written.dtype)
    )


def _constant_index(node, emit):
    """How does ``source[i0, i1, ...]``, every index a constant tensor over
    the source's leading dims, read the source?  As its rows ``[M,
    *rest]`` over the indexed dims, at the flat positions
    (``hardware.constant_index_positions``): a view of them when the
    positions are one run (``hardware.positions_run``) -- a slice, a
    reshape to the moving dims and an expand along the repeated ones --
    else a gather by one constant index tensor: a one-hot matmul for
    narrow rows (``hardware.narrow_rows``, exact as ``_narrow_gather``
    says), row DMAs for others.  The view and the row DMAs move the values
    exactly."""
    source, indices = node.args[:2]
    positions = constant_index_positions(node)
    shape = source.value.shape
    rest = list(shape[len(indices) :])
    rows = emit(aten.reshape.default, source, [-1, *rest])
    run = positions_run(positions)
    if run is None:
        index = _constant(node, "positions", positions)
        if narrow_rows(rows.value):
            return _one_hot_rows(node, rows, index, emit)
        return emit(aten.index.Tensor, rows, [index])
    start, steps = run
    sizes = list(positions.shape)
    moved = [n if step else 1 for n, step in zip(sizes, steps)]
    rows = emit(aten.slice.Tensor, rows, 0, start, start + math.prod(moved))
    view = emit(aten.reshape.default, rows, [*moved, *rest])
    if moved == sizes:
        return view
    return emit(aten.expand.default, view, [*sizes, *rest])


def _narrow_gather(node, emit):
    """How does a one-hot matmul compute ``source[index]``, the rows of
    ``source`` along dim 0 that integer ``index`` picks (narrow ones,
    ``hardware.is_narrow_gather``)?  As ``_one_hot_rows``."""
    source, (index,) = node.args[:2]
    return _one_hot_rows(node, source, index, emit)


def _one_hot_rows(node, source, index, emit):
    """``source[index]`` as a one-hot matmul, for ``node``: ``one_hot[m,
    n] = (wrap(index[m]) == n)``, ``wrap(i) = i + N * (i < 0)`` over N
    rows, in float32 compares; then ``one_hot @ rows`` in the source's
    dtype, each result a product by one summed with zeros: exact for any
    index below ``2**24`` and a 16-bit source; a float32 source's rows round
    as TensorE's float32 matmul does.

    Many single numbers are picked by the two digits of their position
    (``_digit_one_hots``): the high one picks a block of them, by a matmul as
    above, the low one a number of the block, by a sum of products."""
    value = source.value
    count = value.shape[0]
    f32 = torch.float32
    column = emit(aten.reshape.default, index, [-1, 1])
    column = emit(aten._to_copy.default, column, dtype=f32)
    negative = emit(
        aten._to_copy.default, emit(aten.lt.Scalar, column, 0.0), dtype=f32
    )
    wrapped = emit(
        aten.add.Tensor, column, emit(aten.mul.Tensor, negative, float(count))
    )
    shape = list(index.value.shape) + list(value.shape[1:])
    base = _digit_base(count, index.value.numel())
    if value.numel() > count or base is None:
        levels = torch.arange(count, dtype=f32)
        hits = emit(aten.eq.Tensor, wrapped, _constant(node, "levels", levels))
        one_hot = emit(aten._to_copy.default, hits, dtype=value.dtype)
        rows = emit(aten.reshape.default, source, [count, -1])
        picked = emit(aten.matmul.default, one_hot, rows)
        return emit(aten.reshape.default, picked, shape)
    high, low = _digit_one_hots(node, wrapped, count, base, 1, emit)
    blocks = high.value.shape[1]
    numbers = emit(aten.reshape.default, source, [count])
    if blocks * base != count:
        padding = [0, blocks * base - count]
        numbers = emit(aten.constant_pad_nd.default, numbers, padding, 0.0)
    numbers = emit(aten.reshape.default, numbers, [blocks, base])
    high = emit(aten._to_copy.default, high, dtype=value.dtype)
    block = emit(aten.matmul.default, high, numbers)
    low = emit(aten._to_copy.default, low, dtype=value.dtype)
    picked = emit(aten.mul.Tensor, block, low)
    picked = emit(aten.sum.dim_IntList, picked, [1], True)
    return emit(aten.reshape.default, picked, shape)


def _digit_base(count, picks):
    """The base of the two digits by which ``picks`` numbers are picked out of
    ``count``, or ``None`` if one compare of each pick with each position is
    as fast.  Both digits have about ``sqrt(count)`` values, and take three
    compares, products and sums for each."""
    base = 2 ** round(math.log2(count) / 2)
    saved = count - 3 * math.ceil(count / base) - 3 * base
    return base if picks * saved >= LEAST_SAVED_COMPARES else None


def _digit_one_hots(node, places, count, base, dim, emit):
    """The one-hot matrices of the two digits, to ``base``, of positions.

    Args:
        node: The op that they are for.
        places: Whole numbers below ``count`` in float32, of two dims.
        count: How many positions there are.
        base: Of the digits, a power of two.
        dim: The dim of ``places`` of one element, along which the digits lie.
        emit: As a decomposition gets it.

    Returns:
        That of the high digit and that of the low one, in bool.
    """
    f32 = torch.float32

    def levels(suffix, values):
        shape = [-1, 1] if dim == 0 else [1, -1]
        return _constant(node, suffix, values.to(f32).reshape(shape))

    # As many blocks of rows as start at or ahead of a position.
    starts = torch.arange(0, count, base)
    passed = emit(aten.ge.Tensor, places, levels("block_starts", starts))
    passed = emit(aten._to_copy.default, passed, dtype=f32)
    digit = emit(aten.sum.dim_IntList, passed, [dim], True)
    digit = emit(aten.sub.Tensor, digit, 1.0)
    blocks = levels("blocks", torch.arange(len(starts)))
    high = emit(aten.eq.Tensor, digit, blocks)
    ahead = emit(aten.mul.Tensor, digit, float(base))
    inside = emit(aten.sub.Tensor, places, ahead)
    low = emit(aten.eq.Tensor, inside, levels("rows", torch.arange(base)))
    return high, low


def _grouped_mm(node, emit):
    """How do blocks of rows compute ``_grouped_mm(x, w, offs)``?  Expert
    ``e``'s rows ``offs[e - 1]:offs[e]`` of ``x`` ``[S, K]`` times ``w[e]``
    ``[K, N]`` is a ``block_gemm`` over the blocks ``_block_schedule``
    makes of the offsets.

    The contraction and the output features are not padded: the block's
    product unrolls each by its largest divisor up to the array's side, so
    the experts' weights, the bulk of the kernel's DRAM traffic, move no
    padding.

    Every row is routed -- ``offs[-1] == S``, as transformers' grouped path
    guarantees: its offsets count every routed id, each an expert's -- so
    the blocks name every row once; a row no block names would be left as
    the device finds it (zero in ``block_gemm``'s reference).

    Raises:
        NotImplementedError: no ``offs``, a bias, an output dtype other
            than the input's, or operands other than a 2-D input by 3-D
            weights (a 2-D ``x`` by 2-D ``w``, offsets along the
            contraction, is a training graph's weight gradient).
    """
    x, weight = node.args[:2]
    named = dict(zip(GROUPED_MM_OPTIONS, node.args[2:]))
    named.update(node.kwargs)
    offs = named.get("offs")
    out_dtype = named.get("out_dtype")
    if (
        offs is None
        or named.get("bias") is not None
        or out_dtype not in (None, x.value.dtype)
        or x.value.dim() != 2
        or weight.value.dim() != 3
    ):
        raise NotImplementedError(
            f"{node.name}: a _grouped_mm of {list(x.value.shape)} by "
            f"{list(weight.value.shape)}, offs {offs is not None}, bias "
            f"{named.get('bias') is not None}, out_dtype {out_dtype}: "
            "Trainium lowers only a 2-D input by 3-D weights at offsets, "
            "with no bias, in the input's dtype"
        )
    int32 = torch.int32

    def as_int32(value):
        return emit(
            aten._to_copy.default,
            emit(aten.reshape.default, value, [-1]),
            dtype=int32,
        )

    schedule = _block_schedule(node, offs, x.value.shape[0], emit)
    return emit(
        BLOCK_GEMM,
        x,
        weight,
        as_int32(schedule.expert),
        emit(aten._to_copy.default, schedule.rows, dtype=int32),
        as_int32(schedule.count),
    )


@dataclass(frozen=True)
class BlockSchedule:
    """The blocks of rows a ``_grouped_mm`` runs, each one expert's, as
    float32 nodes holding integers (``_block_schedule``).

    Attributes:
        expert: ``[B, 1]``: each block's expert, ``E`` past the last
            block.
        rows: ``[B, Bm]``: each block's rows, ``S`` naming no row.
        count: ``[1, 1]``: the blocks that run.
    """

    expert: object
    rows: object
    count: object


def _block_schedule(node, offs, rows, emit):
    """Which blocks of rows does a ``_grouped_mm`` of ``rows`` rows at
    offsets ``offs`` (``[E]``) run?  Blocks of ``Bm = min(BLOCK_ROWS,
    rows)`` rows, each one expert's: expert ``e`` owns ``n_e = ceil(count_e
    / Bm)`` blocks, so an expert with no rows owns none.  At most ``B =
    ceil(S / Bm) + E`` blocks exist.  The schedule is computed in float32
    on the engines, every value an integer below ``2**24``, so exactly,
    with an expert per partition (``[E, 1]``) and a block per partition
    (``[B, 1]``), every sum across the partitions a matmul:

    - ``ends = offs``, ``starts[e] = ends[e - 1]`` (a matmul by the
      subdiagonal ones), ``counts = ends - starts``;
    - ``n_e = sum_j (counts_e > j * Bm)`` over ``j < ceil(S / Bm)``, and
      ``block_ends = L @ n`` (``L`` the lower ones, diagonal included);
    - ``expert[b] = sum_e (block_ends_e <= b)``, the expert owning block
      ``b`` (``E`` past the last block), and ``one_hot[b, e] = (expert[b]
      == e)``;
    - block ``b``'s rows ``first[b] + i`` for ``i < Bm``, ``first = one_hot
      @ (starts - (block_ends - n) * Bm) + b * Bm``, each at or past
      ``one_hot @ ends`` set to ``S`` (no row);
    - ``count = sum_e n_e``, the blocks that run.

    Returns:
        The ``BlockSchedule``.
    """
    experts = offs.value.shape[0]
    block = min(BLOCK_ROWS, rows)
    thresholds = math.ceil(rows / block)
    blocks = thresholds + experts
    f32 = torch.float32

    def constant(suffix, value):
        return _constant(node, suffix, value.to(f32))

    ends = emit(
        aten.reshape.default,
        emit(aten._to_copy.default, offs, dtype=f32),
        [-1, 1],
    )
    subdiagonal = torch.ones(experts, experts).tril(-1).triu(-1)
    starts = emit(aten.matmul.default, constant("previous", subdiagonal), ends)
    counts = emit(aten.sub.Tensor, ends, starts)
    levels = torch.arange(thresholds).reshape(1, -1) * block
    above = emit(aten.gt.Tensor, counts, constant("thresholds", levels))
    owned = emit(
        aten.sum.dim_IntList,
        emit(aten._to_copy.default, above, dtype=f32),
        [1],
        True,
    )
    lower = torch.ones(experts, experts).tril()
    block_ends = emit(aten.matmul.default, constant("lower", lower), owned)
    slots = torch.arange(blocks)
    done = emit(
        aten.le.Tensor, block_ends, constant("slots", slots.reshape(1, -1))
    )
    done = emit(
        aten.permute.default,
        emit(aten._to_copy.default, done, dtype=f32),
        [1, 0],
    )
    ones = torch.ones(experts, 1)
    expert = emit(aten.matmul.default, done, constant("ones", ones))
    hits = emit(
        aten.eq.Tensor,
        expert,
        constant("experts", torch.arange(experts).reshape(1, -1)),
    )
    one_hot = emit(aten._to_copy.default, hits, dtype=f32)
    first_blocks = emit(aten.sub.Tensor, block_ends, owned)
    base = emit(
        aten.sub.Tensor, starts, emit(aten.mul.Tensor, first_blocks, block)
    )
    block_starts = constant("block_starts", slots.reshape(-1, 1) * block)
    first = emit(
        aten.add.Tensor,
        emit(aten.matmul.default, one_hot, base),
        block_starts,
    )
    end = emit(aten.matmul.default, one_hot, ends)
    lanes = constant("lanes", torch.arange(block).reshape(1, -1))
    indices = emit(aten.add.Tensor, first, lanes)
    kept = emit(
        aten._to_copy.default, emit(aten.lt.Tensor, indices, end), dtype=f32
    )
    past = emit(
        aten._to_copy.default, emit(aten.ge.Tensor, indices, end), dtype=f32
    )
    indices = emit(
        aten.add.Tensor,
        emit(aten.mul.Tensor, indices, kept),
        emit(aten.mul.Tensor, past, float(rows)),
    )
    count = emit(
        aten.matmul.default, constant("count_ones", ones.reshape(1, -1)), owned
    )
    return BlockSchedule(expert, indices, count)


def _nonzero(node, emit):
    """How does VectorE cast floats to booleans, as torch does: ``x != 0``."""
    return emit(aten.ne.Scalar, node.args[0], 0)


def _single_op_attention(node, emit):
    """An attention as its scores, their softmax and its product with the
    value.  A causal one gets the mask that says so."""
    query, key, value = node.args[:3]
    mask = get_arg_value(node, 3, "attn_mask", None)
    rank = key.value.dim()
    order = [*range(rank - 2), rank - 1, rank - 2]
    scores = emit(
        aten.matmul.default, query, emit(aten.permute.default, key, order)
    )
    scale = get_arg_value(node, 6, "scale", None)
    if scale is None:
        scale = query.value.shape[-1] ** -0.5
    scores = emit(aten.mul.Tensor, scores, scale)
    if get_arg_value(node, 5, "is_causal", False):
        rows, keys = scores.value.shape[-2:]
        lowest = torch.finfo(scores.value.dtype).min
        ahead = torch.full((rows, keys), lowest, dtype=scores.value.dtype)
        mask = _constant(node, "causal", ahead.triu(1))
    if mask is not None:
        scores = emit(aten.add.Tensor, scores, mask)
    return emit(aten.matmul.default, emit(aten.softmax.int, scores, -1), value)


def _addmm(node, emit):
    """How does TensorE compute ``addmm``, ``beta * addend + alpha * (a @
    b)``?  As the export rewrites one: the GEMM ``_product`` picks -- a
    ``linear`` when ``b`` is a constant transposed, else a ``matmul`` --
    taking the addend as its bias when it is a vector of the model and
    both factors are 1, else the GEMM, a ``mul`` by each factor other than
    1 and an ``add`` (a zero ``beta`` drops the addend).  Returns the op
    giving the result."""
    addend, a, b = node.args
    beta = node.kwargs.get("beta", 1)
    alpha = node.kwargs.get("alpha", 1)
    op, args = _product(node, a, b)
    if (
        op is aten.linear.default
        and addend.op == "get_attr"
        and addend.value.dim() == 1
        and beta == alpha == 1
    ):
        return emit(op, *args, addend)
    result = emit(op, *args)
    if alpha != 1:
        result = emit(aten.mul.Tensor, result, alpha)
    if beta == 0:
        return result
    if beta != 1:
        addend = emit(aten.mul.Tensor, addend, beta)
    return emit(aten.add.Tensor, result, addend)


def _pow(node, emit):
    """How do the engines compute ``pow(x, p)`` of a number ``p``?  ``x^1``
    is ``x`` itself, no op; ``x^0`` ones of ``x``'s shape and dtype (torch's
    ``0 ** 0`` is 1); a whole power from 3 squares and multiplies, squaring
    left to right over its bits (``x^5 = (x^2)^2 * x``), each square a
    ``pow(., 2)`` the writer squares, each product rounded to the result's
    dtype (torch's ``pow`` rounds once).  ``rewritten.rewrite_of`` takes no
    square, which the writer computes, and refuses any other exponent.
    """
    source, exponent = node.args
    if exponent == IDENTITY_POWER:
        return source
    if exponent == ZERO_POWER:
        return emit(aten.full_like.default, source, 1.0)
    result = source
    for bit in bin(whole_power(exponent))[3:]:
        result = emit(aten.pow.Tensor_Scalar, result, SQUARE_POWER)
        if bit == "1":
            result = emit(aten.mul.Tensor, result, source)
    return result


def _running_product_of_exp(node, emit):
    """How do the engines compute the running product of ``exp(w)`` that
    ``node`` holds in the lowered form ``running_product_of_exp`` matches?
    As ``exp(cumsum(w))``: ``w`` through the views ``exp(w)`` reaches the
    product through, its inserted dim dropped, scanned along its last dim
    (``_scan_last``), exponentiated, and viewed as ``node``'s result: one
    rounding of the sum and one of the exponential, where the product
    rounds once per factor."""
    exp, views = running_product_of_exp(node)
    value = exp.args[0]
    for view in views:
        value = emit(view.target, value, *view.args[1:])
    value = emit(aten.squeeze.dim, value, -2)
    if value.value.shape[-1] > 1:
        value = _scan_last(node, value, emit)
    result = emit(aten.exp.default, value)
    shape = list(node.value.shape)
    if list(result.value.shape) != shape:
        result = emit(aten.reshape.default, result, shape)
    return result


def _group_norm_rows(node, emit):
    """How does a row op compute ``group_norm(x, G, weight, bias, eps)`` of
    ``x`` ``[N, C]``?  As ``layer_norm`` over the last dim of ``x`` viewed
    ``[N, G, C / G]``, viewed back, times ``weight`` plus ``bias`` (each
    if given), which broadcast along the rows.  ``None`` for an input with
    spatial dims (``is_row_group_norm``), which this rule leaves."""
    x, groups = node.args[:2]
    weight, bias, eps = (list(node.args[2:5]) + [None, None, 1e-5])[:3]
    rows, channels = x.value.shape
    grouped = emit(aten.view.default, x, [rows, groups, channels // groups])
    normed = emit(
        aten.layer_norm.default, grouped, [channels // groups], None, None, eps
    )
    result = emit(aten.view.default, normed, [rows, channels])
    if weight is not None:
        result = emit(aten.mul.Tensor, result, weight)
    if bias is not None:
        result = emit(aten.add.Tensor, result, bias)
    return result


# The chain each rewrite ``rewritten.rewrite_of`` names is built by.
RULES = {
    "cumsum": _cumsum,
    "histc": _histc,
    "sort": _sort,
    "constant_index": _constant_index,
    "narrow_gather": _narrow_gather,
    "grouped_mm": _grouped_mm,
    "nonzero": _nonzero,
    "accumulate_rows": _accumulate_rows,
    "max_values": _max_values,
    "max_keeping_dim": _max_keeping_dim,
    "min_values": _min_values,
    "addmm": _addmm,
    "sorted_topk": _sorted_topk,
    "vector_matmul": _vector_matmul,
    "pow": _pow,
    "running_product_of_exp": _running_product_of_exp,
    "group_norm_rows": _group_norm_rows,
    "single_op_attention": _single_op_attention,
}


def _rewrite(node, emit):
    """The chain of the rewrite ``rewritten.rewrite_of`` decides for
    ``node``, built by its rule (``RULES``); ``None`` for an op it leaves,
    or of integer operands its rule does not compute exactly.  Every
    entry of the table is marked ``ExactOnIntegers``: the decision says
    which integer ops a rule takes.  An op that its rule has not built stays
    for the CPU, with a warning; index arithmetic belongs there anyway."""
    rewrite = rewrite_of(node)
    if rewrite is None:
        return None
    is_float = node.args[0].value.is_floating_point()
    if rewrite.rule is None:
        if is_float:
            warn_of_host(node, rewrite.reason)
        return None
    if not rewrite.integers and not is_float:
        return None
    try:
        return RULES[rewrite.rule](node, emit)
    except NotImplementedError as why:
        warn_of_host(node, why)
        return None


DECOMPOSITIONS = {
    target: ExactOnIntegers(_rewrite)
    for target in (
        aten.cumsum.default,
        aten.histc.default,
        aten.sort.default,
        aten.sort.stable,
        aten.index.Tensor,
        aten._grouped_mm.default,
        aten._to_copy.default,
        aten.index_put.default,
        torch.ops.prims.convert_element_type.default,
        aten.max.dim,
        aten.min.dim,
        aten.addmm.default,
        aten.topk.default,
        aten.matmul.default,
        aten.bmm.default,
        torch.ops.quantized_ops.matmul.default,
        aten.pow.Tensor_Scalar,
        aten.prod.dim_int,
        aten.group_norm.default,
        aten.scaled_dot_product_attention.default,
    )
}
