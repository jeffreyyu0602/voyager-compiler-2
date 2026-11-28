"""A kernel's loop space: its grid axes, and which axis each dim follows.

``Tile`` is one tiling of a kernel by grid axis.  ``assign_axes`` says which
grid axis each dim of each value follows, so a value's tile under any tiling
is arithmetic (``tile_shape``).
"""

import operator
from dataclasses import dataclass

from voyager_compiler.codegen.iteration_space import AddressMap
from voyager_compiler.codegen.node_info import (
    BLOCK_QUANTIZE_OP_NAMES,
    CHANNEL_DIM,
    PERMUTE_OP_NAMES,
    SAME_DIMS_OP_NAMES,
    VIEW_OP_NAMES,
    ancestors,
    group_norm_groups,
    is_channels_last,
    is_depthwise_conv1d,
    is_elementwise_node,
    is_pooling,
    is_reduction,
    is_window,
    keeps_dims,
    op_name,
    permutation,
    reads_kmajor,
    reduced_dims,
    weight_is_ck,
    writes_transposed,
)
from voyager_compiler.codegen.tiling.runtime_model import (
    CannotFuse,
)
from voyager_compiler.ops import is_conv2d
from voyager_compiler.ops.layout import NCHW_TO_NHWC, project
from voyager_compiler.shape_prop import get_arg_value


@dataclass(frozen=True)
class Tile:
    """One tiling of a kernel, by grid axis.

    Attributes:
        extents: Each axis's untiled extent.
        sizes: Each axis's tile.
        grid_dims: Where each axis sits in the grid index, ``None`` for an
            axis the grid does not step.
        grid: The grid: tiles per grid dim.
    """

    extents: tuple
    sizes: tuple
    grid_dims: tuple
    grid: tuple

    def count(self, axis):
        """Tiles along ``axis``."""
        grid_dim = self.grid_dims[axis]
        return 1 if grid_dim is None else self.grid[grid_dim]


# Ops that regroup the dims of their operand and keep its element order.
_REGROUP_OP_NAMES = VIEW_OP_NAMES | {"squeeze", "unsqueeze"}
# Norms that keep their input's dims and read every other tensor operand
# one element per channel (``CHANNEL_DIM``): a group norm, whose tiles also
# hold whole groups (``group_norm_groups``), and an eval batch norm.
_CHANNEL_NORM_OP_NAMES = frozenset({"group_norm", "batch_norm"})
# Ops besides the elementwise, same-dims and block-quantize ones whose
# result dims line up with their operands' by broadcasting: an ``expand``
# broadcasts its operand (``_expand_source_axes`` walks it back so), and each
# piece of a ``cat`` follows the cat's axes, its run of the joined dim
# included, which the planners hold whole.
_BROADCAST_OP_NAMES = frozenset({"expand", "cat"})
# The pools no pool planner takes, by how many trailing dims each pools.
_UNPLANNED_POOL_DIMS = {
    "avg_pool1d": 1,
    "adaptive_avg_pool1d": 1,
    "avg_pool3d": 3,
}
# Ops no planner cuts along the dims they slide a window over: those pools,
# and a conv the matrix planners do not take (``conv1d``, a generic
# ``convolution``).  Their leading dims follow the loop axes
# (``_free_leading_dims``); every other dim is held whole.
_WINDOWED_WHOLE_OP_NAMES = frozenset(
    {"conv1d", "convolution", *_UNPLANNED_POOL_DIMS}
)


def _free_leading_dims(kernel, op):
    """How many leading dims of ``_WINDOWED_WHOLE_OP_NAMES`` op ``op`` may a
    tile cut?  A pool's every dim ahead of the pooled ones; a conv's batch
    when its input has one (the weight's rank), and its channels too when
    it is depthwise (``is_depthwise_conv1d``)."""
    name = op_name(op)
    if name in _UNPLANNED_POOL_DIMS:
        return len(kernel.shapes[op]) - _UNPLANNED_POOL_DIMS[name]
    input_rank = len(kernel.shapes[op.args[0]])
    batched = input_rank == len(kernel.shapes[op.args[1]])
    return int(batched) + int(is_depthwise_conv1d(op, kernel.shapes))


def held_whole_reason(kernel):
    """Which op of ``kernel`` holds dims whole that no tiling may cut, and
    which?  A sentence naming the first ``_WINDOWED_WHOLE_OP_NAMES`` op and
    the dims its tiles may cut, or ``None`` when the kernel has none."""
    for op in kernel.ops:
        name = op_name(op)
        if name not in _WINDOWED_WHOLE_OP_NAMES:
            continue
        if name in _UNPLANNED_POOL_DIMS:
            return f"{op.name} ({name}) is held whole along the dims it pools"
        cut = "its batch"
        if is_depthwise_conv1d(op, kernel.shapes):
            cut = "its batch and channels (depthwise)"
        return (
            f"{op.name} ({name}) is held whole apart from {cut}; cutting "
            "the positions its windows slide over is not built"
        )
    return None


def _tensor_operands(kernel, op):
    """Which operands of ``op`` are kernel values a tile is cut from?"""
    return [
        a
        for a in op.all_input_nodes
        if a in kernel.shapes and a not in kernel.whole
    ]


def _assign_channel_norm_axes(kernel, norm, axes, whole_axes):
    """Which axes do the values of ``_CHANNEL_NORM_OP_NAMES`` op ``norm``
    follow (``assign_axes``)?  Its input and its result take each other's
    axes, every other tensor operand follows the channel axis (read again
    when it already follows another), and a group norm's spatial axes are
    held whole.

    Raises:
        NotImplementedError: A training batch norm, which reduces its batch
            and spatial dims.
    """
    if op_name(norm) == "batch_norm" and get_arg_value(norm, 5, "training"):
        raise NotImplementedError(
            f"{norm.name}: a training batch_norm reduces its batch and "
            "spatial dims, which no rule here holds whole"
        )
    source = norm.args[0]
    if source not in axes:
        axes[source] = axes[norm]
    channel_axis = axes[source][CHANNEL_DIM]
    for operand in _tensor_operands(kernel, norm):
        if operand is source:
            continue
        _read_with(kernel, norm, operand, (channel_axis,), axes, whole_axes)
    for value in kernel.values_of(norm):
        axes.setdefault(value, axes[source])
    if op_name(norm) == "group_norm":
        _, spatial = group_norm_groups(norm, kernel.shapes[source])
        whole_axes.update(
            axes[source][d] for d in spatial if axes[source][d] is not None
        )


def _read_with(kernel, op, operand, wanted, axes, whole_axes):
    """Have ``op`` read ``operand`` following the axes ``wanted``: give
    them to it when it has none, or have ``op`` read it made again when it
    is tiled otherwise, the values the copy is made from following."""
    if operand not in axes:
        axes[operand] = wanted
        return
    if operand in kernel.whole or _same_tile_map(
        kernel.shapes[operand], axes[operand], wanted
    ):
        return
    again = kernel.read_again(operand, [op])
    axes[again] = wanted
    seed_axes_backward(
        kernel, again, ancestors(again) | {again}, axes, whole_axes
    )


def _assign_windowed_whole_axes(kernel, op, axes, whole_axes):
    """Which axes do the values of ``_WINDOWED_WHOLE_OP_NAMES`` op ``op``
    follow (``assign_axes``)?  The leading dims its tiles may cut
    (``_free_leading_dims``) follow the axes of its input's or its
    result's, whichever has them, and every other dim of its input and
    result is held whole.  Its weight and bias are read whole, but for a
    depthwise conv's, which follow the channel axis.

    Raises:
        NotImplementedError: The weight or bias already follows other axes:
            an op ahead of it in the kernel reads or makes it under another
            tile map.
    """
    free = _free_leading_dims(kernel, op)
    source = op.args[0]
    if op in axes:
        result_axes = axes[op]
    else:
        lead = axes[source][:free]
        result_axes = lead + (None,) * (len(kernel.shapes[op]) - free)
        axes[op] = result_axes
    rank = len(kernel.shapes[source])
    source_axes = axes.setdefault(
        source, result_axes[:free] + (None,) * (rank - free)
    )
    whole_axes.update(
        axis
        for axis in result_axes[free:] + source_axes[free:]
        if axis is not None
    )
    channel_axis = None
    if is_depthwise_conv1d(op, kernel.shapes):
        channel_axis = result_axes[-2]
    for operand in _tensor_operands(kernel, op):
        if operand is source:
            continue
        operand_rank = len(kernel.shapes[operand])
        wanted = (channel_axis,) + (None,) * (operand_rank - 1)
        if axes.setdefault(operand, wanted) != wanted:
            raise NotImplementedError(
                f"{op.name}: {op_name(op)} reads {operand.name} whole, but "
                "an op ahead of it in the kernel tiles it"
            )


def _aligns_by_broadcast(op):
    """Does ``op``'s result take its operands' dims right-aligned by
    broadcasting, each dim the axis of an operand not 1 there?  So does an
    elementwise op, an op that keeps its first operand's dims, a block
    quantize, one of ``_BROADCAST_OP_NAMES``, and a pool, whose operand
    follows it dim for dim, its tile scaled by the window stride
    (``tile_shape``)."""
    name = op_name(op)
    return (
        is_elementwise_node(op)
        or name in SAME_DIMS_OP_NAMES
        or name in BLOCK_QUANTIZE_OP_NAMES
        or name in _BROADCAST_OP_NAMES
        or is_pooling(op)
    )


@dataclass(frozen=True)
class MatrixAxes:
    """A GEMM's or a conv's loop axes, and the axes its operands and result
    follow, from the layout facts of the op (``matrix_axes``).

    Attributes:
        batch: The batch axes: a GEMM's leading dims, a conv's batch.
        m: A GEMM's rows; ``None`` for a conv.
        n: The output features (a conv's output channels).
        k: The reduction (a conv's input channels).
        y: A conv's output rows; ``None`` for a GEMM.
        x: A conv's output columns; ``None`` for a GEMM.
        activation: The axes of the op's first operand.
        weight: The axes of its second operand; ``None`` for a conv,
            whose weight holds its kernel window whole.
        result: The axes of its result.
    """

    batch: tuple
    m: object
    n: int
    k: int
    y: object
    x: object
    activation: tuple
    weight: object
    result: tuple


def _batched(shape, batch, trailing):
    """The axes of a GEMM operand of ``shape``: its leading dims
    right-aligned onto the batch axes, then its two matrix dims."""
    lead = len(shape) - len(trailing)
    return tuple(batch[len(batch) - lead :]) + tuple(trailing)


def matrix_axes(anchor, shapes):
    """Which loop axes does the GEMM or conv ``anchor`` run over, and which
    of them does each of its operands and its result follow?

    A GEMM's axes are its batch dims, then the rows, the output features
    and the reduction; its activation is read rows-first or K-major
    (``reads_kmajor``), its weight stored ``[N, K]`` or ``[K, N]``
    (``weight_is_ck``) and its result written as is or transposed
    (``writes_transposed``).  A conv's axes are batch, output channels,
    output rows, output columns and input channels, its activation and
    result channels-last when the data-layout pass made it so.  Every
    backend starts from these.

    Args:
        anchor: The GEMM or conv.
        shapes: Each value's untiled shape (``KernelGraph.shapes``).
    """
    if is_conv2d(anchor):
        batch, n, y, x, k = range(5)
        dims = NCHW_TO_NHWC if is_channels_last(anchor) else None
        return MatrixAxes(
            batch=(batch,),
            m=None,
            n=n,
            k=k,
            y=y,
            x=x,
            activation=tuple(project((batch, k, y, x), dims)),
            weight=None,
            result=tuple(project((batch, n, y, x), dims)),
        )
    batch_rank = len(shapes[anchor]) - 2
    batch = tuple(range(batch_rank))
    m, n, k = (batch_rank + i for i in range(3))
    rows_first = (k, m) if reads_kmajor(anchor) else (m, k)
    weight_dims = (k, n) if weight_is_ck(anchor) else (n, k)
    result_dims = (n, m) if writes_transposed(anchor) else (m, n)
    return MatrixAxes(
        batch=batch,
        m=m,
        n=n,
        k=k,
        y=None,
        x=None,
        activation=_batched(shapes[anchor.args[0]], batch, rows_first),
        weight=_batched(shapes[anchor.args[1]], batch, weight_dims),
        result=batch + result_dims,
    )


def gemm_batch_and_rows(anchor):
    """What batch does GEMM ``anchor`` loop over, and how many rows does
    each batch element hold?  ``(batch, rows)``: the extents of the batch
    axes and of the row axis of its loop space (``matrix_axes``), read off
    its result, each batch element one tile of the builder's loop."""
    shapes = {
        node: tuple(node.value.shape) for node in (anchor, *anchor.args[:2])
    }
    axes = matrix_axes(anchor, shapes)
    result = shapes[anchor]
    batch = tuple(result[axes.result.index(axis)] for axis in axes.batch)
    return batch, result[axes.result.index(axes.m)]


def align_axes(shape, reference):
    """``shape``'s dims right-aligned onto the axes ``reference``: each dim
    takes the axis of the dim it broadcasts against.  A value of more dims
    than ``reference`` holds its extra leading dims whole: no axis steps
    them, so every tile holds all of them."""
    offset = len(reference) - len(shape)
    return tuple(
        reference[offset + d] if offset + d >= 0 else None
        for d in range(len(shape))
    )


def view_axes(in_shape, in_axes, out_shape, whole_axes):
    """The axes of a view, as ``out_shape``, of a value of ``in_shape``
    whose dims follow ``in_axes``.

    Read off the view's address map (``AddressMap``): each dim of the view
    is a run of digits of the value's dims.  A dim whose outermost digit is
    the outermost part of a dim that follows an axis follows that axis (and
    holds one element per block of it, or several per step, when its
    extent differs: ``tile_shape``).  A dim that starts with an inner part
    of a dim -- the head features ``k % 128`` of a ``k`` split into heads
    -- is held whole, its axis's tile being whole blocks of it
    (``PassPlanner.axis_multiples``).  A dim that merges dims of several
    axes follows the outermost one's, and the axes of the dims merged
    inside it go to ``whole_axes``: a tiling that cuts one would cut the
    merged dim into runs that are not contiguous, so the search skips it.

    Args:
        in_shape: The value's shape.
        in_axes: Its dims' axes.
        out_shape: The view's shape.
        whole_axes: The axes a tiling must hold whole; extended in place.
    """
    # Each dim of the value gets strides of its own, spaced so no two dims'
    # digits merge into one: every digit of the view then names the dim it
    # reads, and whether it is that dim's outermost part.
    spans, span = [], 1
    for size in reversed(in_shape):
        spans.append(span)
        span *= 2 * size
    spans.reverse()
    try:
        view = AddressMap(
            tuple(((size, step),) for size, step in zip(in_shape, spans))
        ).reshape(out_shape)
    except ValueError:
        # The view cuts a dim at no multiple of another's extent: no dim of
        # it follows one axis, so it is held whole, and so are its axes.
        whole_axes |= set(in_axes) - {None}
        return (None,) * len(out_shape)

    def source_dim(stride):
        """The dim of the value a digit of ``stride`` reads along."""
        return next(
            d
            for d, size in enumerate(in_shape)
            if size > 1 and spans[d] <= stride < spans[d] * size
        )

    out_axes = []
    for digits in view.dims:
        parts = [(radix, stride) for radix, stride in digits if radix > 1]
        if not parts:
            out_axes.append(None)
            continue
        sources = [source_dim(stride) for _, stride in parts]
        radix, stride = parts[0]
        first = sources[0]
        outermost = radix * stride == spans[first] * in_shape[first]
        axis = in_axes[first] if outermost else None
        out_axes.append(axis)
        merged = {in_axes[d] for d in sources[1:]} - {None, axis}
        if not outermost and in_axes[first] is not None and sources[1:]:
            # An inner part of a dim, then other dims: the part's run is
            # contiguous only when its axis is held whole.
            merged.add(in_axes[first])
        whole_axes |= merged
    return tuple(out_axes)


def _expand_source_axes(source_shape, value_axes):
    """The axes of an ``expand``'s operand of ``source_shape`` whose result
    follows ``value_axes``: right-aligned, a broadcast dim held whole."""
    offset = len(value_axes) - len(source_shape)
    return tuple(
        None if size == 1 else value_axes[offset + d]
        for d, size in enumerate(source_shape)
    )


def _is_regroup(kernel, op, name):
    """Does ``op``, named ``name``, only regroup its operand's dims: a
    view, a squeeze, an unsqueeze, or a ``select`` of a dim of one
    (``is_nop``), which drops that dim?"""
    if name in _REGROUP_OP_NAMES:
        return True
    if name != "select":
        return False
    shape = kernel.shapes[op.args[0]]
    return shape[op.args[1] % len(shape)] == 1


def seed_axes_backward(kernel, value, ops, axes, whole_axes):
    """Give the values ``ops`` compute ``value`` from, and the kernel
    inputs they read, the axes ``value``'s known axes imply.

    The walk goes back from ``value`` through the ops of ``ops`` that keep
    or regroup dims: a view (``view_axes``), a permute (its inverse), an
    expand (a broadcast dim held whole), a pool (its windows' taps), a
    reduction (a reduced dim held whole), a window (its operand dim for
    dim), a cat (each piece its axes), and
    an op that keeps its operand's
    dims element for element -- an elementwise op, a cast, a quantize or a
    decode, a block quantize's data result -- whose operands right-align
    onto it, a broadcast dim held whole.  It stops at any other op, at a
    value of more dims than the one it reads, and at a value that already
    has the axes it implies.  A value it reaches that already follows
    other axes is read with two tile maps: the op on this path reads it
    made again (``KernelGraph.read_again``), and the copy takes the axes,
    so a caller holding a list of the kernel's ops reads it again.  This
    is how a matrix op's operand axes reach the kernel inputs its prologue
    reads, whatever their rank.

    Args:
        kernel: The :class:`KernelGraph`.
        value: A value whose axes ``axes`` holds.
        ops: The ops the walk may cross; the copies it makes are crossed
            too.
        axes: ``{value: axes}``; extended in place.
        whole_axes: The axes a tiling must hold whole; extended in place.
    """
    allowed = set(ops)
    stack = [value]
    while stack:
        value = stack.pop()
        op = value
        if value.target is operator.getitem:
            op = value.args[0]
            data = op.args[0] if op.args else None
            if kernel.shapes.get(data) != kernel.shapes[value]:
                # A value per block, not the op's data result.
                continue
        if op not in allowed:
            continue
        name = op_name(op)
        value_axes = axes[value]
        if _is_regroup(kernel, op, name):
            source = op.args[0]
            found = {
                source: view_axes(
                    kernel.shapes[value],
                    value_axes,
                    kernel.shapes[source],
                    whole_axes,
                )
            }
        elif name in PERMUTE_OP_NAMES:
            source = op.args[0]
            order = permutation(op, len(value_axes))
            source_axes = [None] * len(value_axes)
            for position, dim in enumerate(order):
                source_axes[dim] = value_axes[position]
            found = {source: tuple(source_axes)}
        elif name == "expand":
            source = op.args[0]
            found = {
                source: _expand_source_axes(kernel.shapes[source], value_axes)
            }
        elif is_pooling(op):
            # A tile of windows reads their taps: the operand follows the
            # pool's axes dim for dim, its tile scaled by the window
            # stride (``tile_shape``), as when a pool opens a kernel
            # (``PoolPassPlanner``).  Whether a cut tile holds every tap
            # is checked once the tile is known.
            found = {op.args[0]: value_axes}
        elif is_reduction(op):
            found = {op.args[0]: _reduction_source_axes(kernel, op, value_axes)}
        elif is_window(op):
            # A window's operand is longer along the windowed dim and
            # follows the window's axes dim for dim, as the forward walk
            # gives it (``assign_axes``).
            found = {op.args[0]: value_axes}
        elif name == "cat":
            # Each piece follows the cat's axes, its run of the joined dim
            # included, as the forward walk aligns them (``assign_axes``).
            found = {
                piece: align_axes(kernel.shapes[piece], value_axes)
                for piece in op.args[0]
                if piece in kernel.shapes and piece not in kernel.whole
            }
        elif (
            is_elementwise_node(op)
            or name in SAME_DIMS_OP_NAMES - {"slice"}
            or name in BLOCK_QUANTIZE_OP_NAMES
        ):
            found = {
                operand: _expand_source_axes(kernel.shapes[operand], value_axes)
                for operand in op.all_input_nodes
                if operand in kernel.shapes
                and operand not in kernel.whole
                and len(kernel.shapes[operand]) <= len(value_axes)
            }
        else:
            continue
        for source, source_axes in found.items():
            if source in axes:
                if _same_tile_map(
                    kernel.shapes[source], axes[source], source_axes
                ):
                    continue
                # Read with a second tile map: this path reads the value
                # made again, which follows its own axes.
                source = kernel.read_again(source, [op])
                allowed |= ancestors(source) | {source}
            axes[source] = source_axes
            stack.append(source)


def _reduction_source_axes(kernel, reduction, value_axes):
    """The axes of ``reduction``'s operand whose result follows
    ``value_axes``: each kept dim its result dim's axis, each reduced dim
    held whole, so every tile reduces it in full."""
    source = reduction.args[0]
    rank = len(kernel.shapes[source])
    reduced = set(reduced_dims(reduction, rank))
    if keeps_dims(reduction):
        return tuple(
            None if d in reduced else value_axes[d] for d in range(rank)
        )
    kept = iter(value_axes)
    return tuple(None if d in reduced else next(kept) for d in range(rank))


def _same_tile_map(shape, axes, other):
    """Whether a value of ``shape`` following ``axes`` is tiled as one
    following ``other``: the same axis on every dim longer than 1."""
    return all(
        size == 1 or first == second
        for size, first, second in zip(shape, axes, other)
    )


def assign_axes(kernel, ops, axes, whole_axes):
    """Record in ``axes`` which grid axis each dim of each value ``ops``
    make follows, and each of their inputs that has none yet.  A value that
    already has axes keeps them.

    Axes travel only along links: an op gives a value axes when it reads or
    makes a value that has them, by its own rule, forward from an operand
    to its results and the operands it combines with it, or back from a
    result to its operands (``seed_axes_backward``).  The pieces of one
    result of a kernel cut at its cat (``split_at_cat``) follow one
    another, as the pieces of a cat follow the cat.  The walk starts from
    the values ``axes`` holds -- the kernel's anchor (``loop_anchors``),
    or a matrix op's operands and result -- and takes, each step, the
    first op of ``ops`` links reach for every dim of its result
    (``_covered``).  Only when none is does an op links reach in part take
    its axes, a dim no link names held whole: the first such op in the
    order of ``ops``, so which of two such ops names a dim follows graph
    order.  No value takes axes from its position.

    Args:
        kernel: The :class:`KernelGraph`.
        ops: The ops to walk, in graph order.
        axes: ``{value: (axis | None, ...)}``, one entry per dim; ``None``
            is a dim held whole.  Holds the values the walk starts from;
            extended in place.
        whole_axes: The axes a tiling must hold whole (``view_axes``, and
            an axis an op shrinks to one block); extended in place.

    Raises:
        CannotFuse: An op that no link reaches from the values the walk
            starts from: a merge whose parts share no value with a tile
            map, which is not built.
        RuntimeError: An operand of a walked op left without axes, a gap
            in the rules here.
        NotImplementedError: An op with tensor operands whose dims no rule
            here maps onto the loop axes: aligning it by broadcasting could
            cut a dim it reduces.
    """
    pending = list(ops)
    while pending:
        op = next((op for op in pending if _covered(kernel, op, axes)), None)
        if op is None and _link_result_pieces(kernel, axes):
            continue
        if op is None:
            # No op is reached in full: one reached in part takes its axes,
            # each dim of its result no link names held whole.
            op = next(
                (op for op in pending if _reached(kernel, op, axes)), None
            )
        if op is None:
            raise CannotFuse(
                f"{kernel.node.name}: no op links {pending[0].name} to a "
                "value that has loop axes, so nothing says which axis its "
                "dims follow",
                not_built=True,
            )
        pending.remove(op)
        for value in kernel.values_of(op):
            if value in axes:
                seed_axes_backward(
                    kernel, value, [op, *pending], axes, whole_axes
                )
        unlabelled = [a for a in _tensor_operands(kernel, op) if a not in axes]
        _assign_op_axes(kernel, op, axes, whole_axes)
        # The op named the dims of an operand computed by ops still to
        # walk: they take their axes back from it.
        for operand in unlabelled:
            if operand in axes:
                seed_axes_backward(kernel, operand, pending, axes, whole_axes)
    for op in ops:
        for operand in _tensor_operands(kernel, op):
            if operand not in axes:
                raise RuntimeError(
                    f"{kernel.node.name}: {op.name} was walked but its "
                    f"operand {operand.name} has no axes; every op's rule "
                    "gives each operand axes"
                )


def _reached(kernel, op, axes):
    """Whether a link reaches ``op`` (``assign_axes``): every value it
    makes has axes, or an operand its rule reads the dims of does -- for
    a channel norm or a windowed op, its input or its result."""
    results = kernel.values_of(op)
    if results and all(value in axes for value in results):
        return True
    name = op_name(op)
    if name in _CHANNEL_NORM_OP_NAMES or name in _WINDOWED_WHOLE_OP_NAMES:
        return op.args[0] in axes or op in axes
    return any(operand in axes for operand in _tensor_operands(kernel, op))


def _covered(kernel, op, axes):
    """Whether links reach ``op`` (``_reached``) for every dim of its
    result: an op whose result dims line up with its operands' by
    broadcasting (a cat aside) needs operands with axes that hold each of
    its result's dims longer than 1 at full length.  A dim of 1 an operand
    broadcasts, or the new dim of an expand, names no axis for it."""
    if not _reached(kernel, op, axes):
        return False
    results = kernel.values_of(op)
    if all(value in axes for value in results):
        return True
    if op_name(op) == "cat" or not _aligns_by_broadcast(op):
        return True
    known = [a for a in _tensor_operands(kernel, op) if a in axes]
    widest = max(results, key=lambda value: len(kernel.shapes[value]))
    shape = kernel.shapes[widest]
    return all(
        size == 1 or any(_spans(kernel.shapes[a], shape, d) for a in known)
        for d, size in enumerate(shape)
    )


def _spans(shape, target, dim):
    """Does a value of ``shape``, lined up from the last dim against one of
    ``target``, hold ``target``'s dim ``dim`` at its full length?"""
    offset = len(target) - len(shape)
    return dim >= offset and shape[dim - offset] == target[dim]


def _link_result_pieces(kernel, axes):
    """Give each piece of a result (``KernelGraph.result_pieces``) that has
    no axes the axes of a piece of the same result that has them; whether
    any piece took axes so."""
    labelled = {}
    for piece, (position, offsets, _) in kernel.result_pieces.items():
        if offsets is not None and piece in axes:
            labelled.setdefault(position, axes[piece])
    linked = False
    for piece, (position, offsets, _) in kernel.result_pieces.items():
        if offsets is None or piece in axes or position not in labelled:
            continue
        axes[piece] = labelled[position]
        linked = True
    return linked


def _assign_op_axes(kernel, op, axes, whole_axes):
    """Record in ``axes`` the axes of the values ``op`` makes, and of each
    of its operands that has none yet, from the operands or results that
    have them (``assign_axes``)."""
    name = op_name(op)
    operands = _tensor_operands(kernel, op)
    has_rule = (
        _is_regroup(kernel, op, name)
        or name in PERMUTE_OP_NAMES
        or name in _CHANNEL_NORM_OP_NAMES
        or name in _WINDOWED_WHOLE_OP_NAMES
        or is_reduction(op)
        or _aligns_by_broadcast(op)
    )
    if operands and not has_rule:
        raise NotImplementedError(
            f"{op.name}: no rule maps the dims of {name} ({op.target}) "
            "onto a kernel's loop axes"
        )
    results = kernel.values_of(op)
    # Both ahead of the skip below: a matrix op's backward walk gives an
    # op in its prologue only its result's axes.
    if name in _CHANNEL_NORM_OP_NAMES:
        _assign_channel_norm_axes(kernel, op, axes, whole_axes)
        return
    if name in _WINDOWED_WHOLE_OP_NAMES:
        _assign_windowed_whole_axes(kernel, op, axes, whole_axes)
        return
    if results and all(value in axes for value in results):
        # The backward walk stops at a window, whose operand is longer
        # than its result along the windowed dim: the operand follows
        # the window's axes dim for dim, as when the window is met
        # first.
        source = op.args[0] if is_window(op) else None
        if source in kernel.shapes and source not in axes:
            axes[source] = axes[op]
        return
    known = [a for a in operands if a in axes]
    if _is_regroup(kernel, op, name):
        source = op.args[0]
        axes[op] = view_axes(
            kernel.shapes[source],
            axes[source],
            kernel.shapes[op],
            whole_axes,
        )
        return
    if name in PERMUTE_OP_NAMES:
        source = op.args[0]
        order = permutation(op, len(kernel.shapes[source]))
        axes[op] = tuple(axes[source][d] for d in order)
        return
    if is_reduction(op):
        source = op.args[0]
        rank = len(kernel.shapes[source])
        dropped = set(reduced_dims(op, rank))
        if keeps_dims(op):
            reduced = tuple(
                None if d in dropped else axes[source][d] for d in range(rank)
            )
        else:
            reduced = tuple(
                axes[source][d] for d in range(rank) if d not in dropped
            )
        # A ``max`` / ``min`` along a dim returns its values and their
        # indices, both of the reduced shape.
        for value in results:
            axes[value] = reduced
        return
    # Every other op is aligned by broadcasting: its widest operand's
    # axes, each dim taking the axis of whichever operand is not 1 there,
    # unless another dim already follows that axis: one axis stepping two
    # dims would cut diagonal blocks, so the dim is held whole and the
    # operand that steps it is read again.
    widest = max(known, key=lambda a: len(kernel.shapes[a]))
    reference = list(axes[widest])
    for other in known:
        shape = kernel.shapes[other]
        offset = len(reference) - len(shape)
        for d, size in enumerate(shape):
            axis = axes[other][d]
            if (
                size != 1
                and reference[offset + d] is None
                and axis not in reference
            ):
                reference[offset + d] = axis
    for operand in operands:
        # An earlier reader may tile an operand otherwise (it is read
        # again whole behind a reduction, say): this op then reads it made
        # again, with the tile map its other operands have.
        aligned = align_axes(kernel.shapes[operand], reference)
        _read_with(kernel, op, operand, aligned, axes, whole_axes)
    for value in results:
        axes[value] = align_axes(kernel.shapes[value], reference)
    if name in BLOCK_QUANTIZE_OP_NAMES:
        _hold_single_blocks(kernel, op, results, axes, whole_axes)


def _hold_single_blocks(kernel, quantize, results, axes, whole_axes):
    """Hold whole each axis a block quantize ``quantize`` blocks in a
    single block: its scale holds one element there, for the whole axis.
    Unlike a dim of one an operand broadcasts, that element is not the same
    for every tile, so no tiling may step the axis.  Only a result of the
    input's rank has the input's dims (an outlier CSR's arrays do not)."""
    source = quantize.args[0]
    shape = kernel.shapes[source]
    rank = len(shape)
    blocked = {axis % rank for axis in get_arg_value(quantize, 2, "axes")}
    for value in results:
        if len(kernel.shapes[value]) != rank:
            continue
        for dim in blocked:
            axis = axes[value][dim]
            if (
                axis is not None
                and kernel.shapes[value][dim] == 1
                and shape[dim] > 1
            ):
                whole_axes.add(axis)


def tile_shape(shape, value_axes, extents, tiles, what="a value"):
    """The tile of a value of ``shape`` whose dims follow ``value_axes``.

    A dim as long as its axis takes the axis's tile, a dim of 1 stays 1, and
    a dim that holds one element per block of the axis (a block scale) or
    several per step of it (a head split into its features) scales with the
    tile.

    Args:
        shape: The value's untiled shape.
        value_axes: Its dims' axes (``assign_axes``).
        extents: Each axis's untiled extent.
        tiles: Each axis's tile.
        what: The value, for the error.

    Raises:
        CannotFuse: A tile that cuts a block of the value.
    """
    tile = []
    for size, axis in zip(shape, value_axes):
        if axis is None or size == 1:
            tile.append(size)
            continue
        scaled = size * tiles[axis]
        if scaled % extents[axis]:
            raise CannotFuse(
                f"a tile of {tiles[axis]} along an axis of {extents[axis]} "
                f"cuts a block of {what} ({size} along it) (decided: fusion "
                "README, One loop per kernel, Tiles)"
            )
        tile.append(scaled // extents[axis])
    return tuple(tile)
