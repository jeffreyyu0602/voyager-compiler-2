"""Voyager's vector pipeline as a pass is assembled: which stage each op
takes and which input stream each operand arrives on.

One fixed pipeline, each stage on or off, in this order::

    input scale -> stage 0: add, mul, sub, poly, mac
                -> stage 1: abs, exp, relu
                -> stage 2: add, mul, sqr, poly, mac
                -> stage 3: mul, div, quantize_mx, quantize_mx_outlier

The input scale multiplies the input by one constant (``vdequantize`` with
``vector_dq_scale`` in ``VectorPipeline::router``).  The first three stages
may end in the reducer (a reduction of the last dims: sum or max, then
square root, reciprocal and a constant scale, ``Reducer::run``) or the
accumulator (of leading dims: sum or max, no post-op,
``Accumulator::run_accumulation``).  A divide ahead of the last stage is a
multiply by a constant's reciprocal.  ``Pipeline.take`` places one op after
the ops already placed, or refuses it; an op that is refused starts a new
pass.  The stage contents are the RTL's: the ``op0_*`` to ``op3_*`` codes
of ``VectorInstructions`` (``src/Params.h``) and ``VectorPipeline::run_stage_0``
to ``run_stage_3`` (``src/vector_unit/VectorPipeline.h``).  What the first
stream's read may do is its fetcher's (``VectorFetch::send_request_0``,
``src/vector_unit/VectorFetch.h``).
"""

import copy
import math

import torch
from torch.fx import Node

from voyager_compiler.codegen.iteration_space import AddressMap
from voyager_compiler.codegen.node_info import (
    CAST_OPS,
    PERMUTE_OP_NAMES,
    is_data_move,
    is_pooling,
    is_view,
    is_window,
    last_two_swapped,
    op_name,
    permutation,
    reduced_dims,
)
from voyager_compiler.codegen.tiling import CannotFuse, read_kernel
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.shape_prop import get_arg_value

# The stages, in pipeline order.
FIRST_ARITHMETIC, UNARY, SECOND_ARITHMETIC, LAST, FULL = range(5)

_UNARY_OPS = frozenset({"exp", "abs", "relu"})
# An activation is a polynomial over both arithmetic stages, so nothing
# shares them with it (``toolchain/Common.h``'s ``poly_ops``).
ACTIVATION_OPS = frozenset(
    {
        "gelu",
        "silu",
        "elu",
        "tanh",
        "sigmoid",
        "hardsigmoid",
        "hardswish",
        "mish",
        "softplus",
        "log_sigmoid",
        "selu",
        "celu",
        "hardshrink",
        "hardtanh",
        "leaky_relu",
        "softshrink",
        "threshold",
    }
)
# The ops the toolchain expands into several hardware passes of its own.
EXPANDED_OPS = frozenset(
    {
        "softmax",
        "_softmax",
        "log_softmax",
        "_log_softmax",
        "layer_norm",
        "rms_norm",
    }
)
# What follows the reducer in its own launch: the reducer's post-ops run in
# the fixed order square root, reciprocal, constant scale, so each op is the
# ``(first, next free)`` positions it takes.  The accumulator has no square
# root and no reciprocal (``src/vector_unit/Accumulator.h``).
_SQUARE_ROOT, _RECIPROCAL, _SCALE, _NO_POST_OP = range(4)
_AFTER_REDUCER = {
    "sqrt": (_SQUARE_ROOT, _RECIPROCAL),
    "rsqrt": (_SQUARE_ROOT, _SCALE),
    "reciprocal": (_RECIPROCAL, _SCALE),
}
# The powers the reducer's post-ops compute: a square root, and a square
# root then a reciprocal (``Reducer::run``, ``src/vector_unit/Reducer.h``).
_ROOT_POWERS = {0.5: "sqrt", -0.5: "rsqrt"}
# One reduce pass folds at most this many vectors into one value:
# ``reduce_count`` is 10 bits (``src/Params.h``).  The reducer, which folds
# a row, counts vectors of ``config.reducer_lanes`` elements
# (``map_reducer_op``, ``toolchain/Reduction.h``); the accumulator, which
# folds leading dims lane by lane, counts one vector per reduced element
# whatever its width (``Accumulator::run_accumulation``,
# ``src/vector_unit/Accumulator.h``).
REDUCE_LIMIT = 1023
# The microscaling quantizes, which make one scale per block.
BLOCK_QUANTIZE_OPS = frozenset({"quantize_mx", "quantize_mx_outlier"})
# Shape ops that never move an element.
_RENAME_OPS = frozenset(
    {
        "view",
        "reshape",
        "squeeze",
        "unsqueeze",
        "clone",
        "expand",
        "as_strided",
    }
)
# The shape ops whose address map a value keeps through
# (``short_row_repeat``): they regroup its digits, an expand adds zero-stride
# ones.
_REGROUP_OPS = frozenset(
    {
        "view",
        "reshape",
        "squeeze",
        "unsqueeze",
        "clone",
    }
)
# The reductions the reducer has: a sum and a maximum (``reduce_op``'s
# ``radd`` and ``rmax``, ``src/Params.h``), a mean being a sum the
# post-op scales.  It has no minimum, variance or product.
REDUCER_OPS = frozenset({"sum", "mean", "amax"})
# A minimum over dims: neither the reducer nor the accumulator has one, so
# no stage computes it.
_MINIMUM_REDUCTIONS = frozenset(
    {
        torch.ops.aten.amin.default,
        torch.ops.aten.min.default,
        torch.ops.aten.min.dim,
    }
)
# The stage rules of a reduction: of the last dims, which the reducer folds,
# and of any other dims, which the accumulator folds.
REDUCE, ACCUMULATE = "reduce", "accumulate"
REDUCE_KINDS = (REDUCE, ACCUMULATE)
# The stage rules of a permute the first stream's fetch reads: one whose
# vectors the operand streams follow, and one fetch 0's tiled mode reads in
# tile order, beside which no operand stream runs (``Pipeline``).
_FETCH_PERMUTE_KINDS = ("permute", "tiled_permute")
# The stage rules that take no stage: a cast and the relayouts.
_UNSTAGED_KINDS = ("cast", "rename", "store_permute") + _FETCH_PERMUTE_KINDS
# The stage rules of the ops that may follow a head split the writer stores
# (``"store_permute"``) on its pass, reading no tensor operand: those that
# make one element of each element the stream carries.  The output
# controller computes each beat's address from its loop counters alone, so
# it splits whatever the pipeline delivers (``write_vector_address``,
# ``src/vector_unit/OutputController.h`` lines 247-279).  But fetches 1 and
# 2 read an operand densely in the stream's order, not the split one
# (``VectorFetch::send_request_1``, ``src/vector_unit/VectorFetch.h`` lines
# 521-525), a reduction's output runs other loops, and a microscaling
# quantize's scales are written with no head split
# (``OutputController::write_scale_address``, lines 410-439).
_BEHIND_STORE_PERMUTE = frozenset(
    {
        "unary",
        "activation",
        "add",
        "sub",
        "rsub",
        "neg",
        "mul",
        "div",
        "square",
        "dequantize",
        "shifted_dequantize",
        "quantize",
    }
)
# The stage rule of an op no stage computes: a minimum over dims, or an op
# no row of the table lists (``cos``, ``where``, ``le``, ...).  The control
# CPU runs it (``vector_refusal``).
UNPLACED = "unplaced"


def reduces_trailing_dims(kernel, op):
    """Does the reduction ``op`` fold the last dims of its operand?  The
    reducer folds those; a reduction of any other dims is the
    accumulator's."""
    rank = len(kernel.shapes[op.args[0]])
    dims = reduced_dims(op, rank)
    return dims == list(range(rank - len(dims), rank))


# Fetch 0's two ways of reading a tile permuted
# (``VectorFetch::send_request_0``, ``src/vector_unit/VectorFetch.h``): flat
# mode (``has_permute``) reorders whole vectors of the last dim, tiled mode
# (``has_transpose``) swaps the last two dims.
FLAT, TILED = "flat", "tiled"
# The toolchain's loop limit, which it checks on every dim of a permuted
# read's source (``map_vector_operations``, ``toolchain/VectorOps.h``).  The
# same for every build: a literal ``constexpr`` outside any configuration
# ``#if`` (``MAX_VECTOR_LOOP_VALUE = (1 << 11) - 1``, ``toolchain/Common.h``
# line 19).
MAX_FETCH_LOOP = (1 << 11) - 1
# Flat mode walks at most six dims (``pad_shape_to_ndim(input_shape, 6)``,
# ``toolchain/VectorOps.h`` line 220; the RTL's six fetch loops,
# ``vector_fetch_0_permute_dims[6]``, ``src/Params.h`` line 921); tiled mode
# squeezes the source to three (``pad_shape_to_ndim(input_shape, 3)``,
# ``toolchain/VectorOps.h`` line 357).  Both literals, the same for every
# build.
FLAT_RANK_LIMIT = 6
TILED_DIMS_LIMIT = 3
# The dims fetches 1 and 2 walk for an op's tensor operand beside the
# stream (``bind_side_operand``, ``toolchain/VectorOps.h``):
# ``broadcast_shape`` drops the dims of one element of the op's result
# from the result and both operands (lines 22-50); the operand, its leading
# ones squeezed, is padded to 3 dims on either fetch (lines 63, 110), the
# result to 6 on fetch 1 (line 82) and to 3 on fetch 2 (line 132), and
# ``pad_shape_to_ndim`` throws on more (``runtime/Utils.h`` lines 43-46).
# Literals, the same for every build.
SIDE_OPERAND_RANK_LIMIT = 3
SIDE_FETCH_RESULT_RANK_LIMIT = {1: 6, 2: 3}
# The stage rules whose tensor operand ``bind_side_operand`` broadcasts
# against the stream; a quantize's tensor scale is bound another way.
SIDE_BROADCAST_KINDS = frozenset({"add", "sub", "rsub", "mul", "div"})


def squeezed_permute(order, sizes):
    """How does a vector pass spell the permute ``order`` of a tile of
    ``sizes``: on the tile with its dims of one element dropped, the
    permute of a view to the dims longer than one element
    (``plan.vector.Planner._pass``)?

    For example a tile ``[1, 640, 1, 64]`` permuted by ``[0, 2, 3, 1]`` is
    the ``[640, 64]`` tile permuted by ``[1, 0]``.

    Args:
        order: The source dim each result dim takes.
        sizes: The source tile.

    Returns:
        ``(sizes, order)``: the source tile's dims longer than one element,
        in order, and the order the permute takes them in.
    """
    kept = [dim for dim, size in enumerate(sizes) if size > 1]
    squeezed_order = [kept.index(dim) for dim in order if sizes[dim] > 1]
    return [sizes[dim] for dim in kept], squeezed_order


def fetch_mode(order, sizes, pack):
    """In which mode does the first stream's fetcher read a tile of
    ``sizes`` permuted as ``order``, spelled on the tile with its dims of
    one element dropped (``squeezed_permute``)?  ``None`` when it cannot.

    Every dim of the source is at most ``MAX_FETCH_LOOP`` elements.  On the
    squeezed tile, flat mode keeps the last dim last, a multiple of
    ``pack``, at a rank of at most ``FLAT_RANK_LIMIT`` (``has_permute``:
    one vector per index).  Tiled mode is exactly a swap of the last two
    dims, both multiples of ``pack``, at a rank of at most
    ``TILED_DIMS_LIMIT`` (``has_transpose``).  The mapper's
    ``map_vector_operations`` (``toolchain/VectorOps.h``) refuses any
    other, judging the dims as the pass writes them.

    Args:
        order: The source dim each result dim takes, a permute that moves
            elements (``moved_dims``).
        sizes: The source tile.
        pack: The elements of the last dim one fetch request walks: the
            build's ``OC_DIMENSION``, ``AcceleratorConfig.pe_array_size[1]``
            (``toolchain/VectorOps.h`` lines 330 and 362).

    Returns:
        ``FLAT``, ``TILED`` or ``None``.
    """
    if any(size > MAX_FETCH_LOOP for size in sizes):
        return None
    sizes, order = squeezed_permute(order, sizes)
    rank = len(sizes)
    if order[-1] == rank - 1:
        if sizes[-1] % pack or rank > FLAT_RANK_LIMIT:
            return None
        return FLAT
    if order != last_two_swapped(rank):
        return None
    if rank > TILED_DIMS_LIMIT or sizes[-1] % pack or sizes[-2] % pack:
        return None
    return TILED


def side_fetch_groups(result, operands, side, fetch):
    """How does side fetch ``fetch`` walk an op of tile ``result`` whose
    operand ``side`` it reads: the result's dims longer than one element,
    grouped so the fetch's limits hold?

    The fetch walks the result and the side operand with the dims of one
    element of the result dropped and the operand's leading ones squeezed:
    at most ``SIDE_FETCH_RESULT_RANK_LIMIT[fetch]`` and
    ``SIDE_OPERAND_RANK_LIMIT`` dims.  Two adjacent dims fold into one when
    every operand is whole along both or one element along both, and the
    fold is at most ``MAX_FETCH_LOOP`` elements unless it holds the last
    dim, which the fetch walks in vectors.  Only the folds the limits need
    are taken: inside the side operand's dims while it is over its limit,
    the outermost first, a fold holding the last dim last.  For example a
    result ``[16, 2, 32, 64]`` beside ``[32, 64]`` on fetch 2 is walked as
    ``[32, 32, 64]``.

    Args:
        result: The op's tile.
        operands: The tiles of the op's tensor operands, ``side`` among
            them.
        side: The position in ``operands`` of the operand the fetch reads.
        fetch: 1 or 2.

    Returns:
        The groups of dims of ``result``, in order, one dim each when the
        fetch walks the shapes as they are; ``None`` when no fold meets the
        limits.
    """
    rank = len(result)
    aligned = [(1,) * (rank - len(shape)) + tuple(shape) for shape in operands]
    groups = [[dim] for dim in range(rank) if result[dim] > 1]

    def foldable(merged):
        if any(len({shape[d] == 1 for d in merged}) > 1 for shape in aligned):
            return False
        return (
            rank - 1 in merged
            or math.prod(result[d] for d in merged) <= MAX_FETCH_LOOP
        )

    while True:
        sizes = [math.prod(aligned[side][d] for d in g) for g in groups]
        spanned = next((i for i, s in enumerate(sizes) if s > 1), len(sizes))
        over_result = len(groups) > SIDE_FETCH_RESULT_RANK_LIMIT[fetch]
        over_side = len(groups) - spanned > SIDE_OPERAND_RANK_LIMIT
        if not (over_result or over_side):
            return groups
        # A fold inside the side operand's dims shortens both walks.
        candidates = [
            index
            for index in range(spanned if over_side else 0, len(groups) - 1)
            if foldable(groups[index] + groups[index + 1])
        ]
        if not candidates:
            return None
        outer = [i for i in candidates if rank - 1 not in groups[i + 1]]
        index = (outer or candidates)[0]
        groups[index : index + 2] = [groups[index] + groups[index + 1]]


def short_row_repeat(kernel, lanes):
    """Which ``expand`` of ``kernel`` would a vector fetch have to read
    repeating a run of elements that is not whole vectors, and which op
    reads it so?

    A fetch reads ``lanes`` consecutive elements per vector, and a
    broadcast sets a loop's stride to 0, so whole vectors repeat
    (``vector_fetch_{1,2}_broadcast`` in ``VectorFetch::send_request_1`` /
    ``send_request_2``, ``src/vector_unit/VectorFetch.h``); the toolchain
    walks the last dim in packs of ``OC_DIMENSION`` elements
    (``set_vector_fetch_2``, ``toolchain/VectorOps.h``).  A value
    broadcast along the last dim, one element spread over consecutive
    lanes, is read whatever the last dim's width (an assumption about the
    hardware, ``backend/voyager/README.md``).  An expand read through the
    shape ops behind it is refused when what its reader reads, row-major,
    repeats a run that moves and is not whole vectors
    (``_repeats_short_run``); such an expand is stored before the kernel
    (``decompositions.store_short_row_repeats`` makes the stored repeats).
    A matrix op reads its operands through DMA, not a vector fetch.
    ``None`` when no expand is read so.

    Args:
        kernel: The ``KernelGraph``.
        lanes: The elements one vector holds.

    Returns:
        ``(expand, reader)``: the expand, and the op (or kernel result)
        reading it so.
    """
    for expand in kernel.graph.nodes:
        if expand.op != "call_function" or op_name(expand) != "expand":
            continue
        source = expand.args[0]
        start = AddressMap.arange(kernel.shapes[source])
        pending = [(expand, start.expand(kernel.shapes[expand]))]
        while pending:
            value, address = pending.pop()
            if value in kernel.results and _repeats_short_run(address, lanes):
                return expand, value
            for reader in kernel.readers(value):
                name = op_name(reader)
                if name == "expand":
                    shape = kernel.shapes[reader]
                    pending.append((reader, address.expand(shape)))
                elif name in _REGROUP_OPS:
                    pending.append(
                        (reader, _regrouped(address, reader, kernel))
                    )
                elif name in PERMUTE_OP_NAMES:
                    order = permutation(reader, len(address.dims))
                    pending.append((reader, address.permute(order)))
                elif _loaded_by_matrix_op(kernel, reader) or is_gemm_op(reader):
                    continue
                elif _repeats_short_run(address, lanes):
                    return expand, reader
    return _mixed_read_back(kernel, lanes)


def _loaded_by_matrix_op(kernel, move):
    """Whether ``move``, a data move, and the moves, permutes and views
    behind it, each read by the next alone, end in a matrix op: the
    operand's DMA load does them, reading a repeat ahead of them by block
    index, not a vector fetch."""
    node = move
    while (
        is_data_move(node)
        or op_name(node) in _REGROUP_OPS
        or op_name(node) in PERMUTE_OP_NAMES
    ):
        readers = kernel.readers(node)
        if node in kernel.results or len(readers) != 1:
            return False
        node = readers[0]
    return node is not move and is_gemm_op(node)


def _mixed_read_back(kernel, lanes):
    """Which value the kernel computes would a vector op read broadcast
    repeating a run of its elements that is not whole vectors, and which
    op reads it so?

    A value broadcast along the last dim, one element over consecutive
    lanes, is read (``short_row_repeat``); no fetch repeats a run of
    elements that is not whole vectors.  An expand is no such reader:
    ``short_row_repeat`` follows its readers.  A kernel input, or a view or
    window of one, is not a value the kernel computes: its load lands it.
    ``None`` when no op reads a value so.
    """
    for reader in kernel.ops:
        if (
            is_gemm_op(reader)
            or op_name(reader) == "expand"
            or reader not in kernel.shapes
        ):
            continue
        shape = kernel.shapes[reader]
        for value in reader.all_input_nodes:
            source = value
            while is_view(source) or is_window(source):
                source = source.args[0]
            if source.op == "placeholder" or value not in kernel.shapes:
                continue
            own = kernel.shapes[value]
            if own == shape or len(own) > len(shape):
                continue
            aligned = (1,) * (len(shape) - len(own)) + tuple(own)
            try:
                address = AddressMap.arange(aligned).expand(shape)
            except ValueError:
                continue
            if _repeats_short_run(address, lanes):
                return value, reader
    return None


def stored_repeat(source, shape, lanes):
    """How is ``source``, an operand an elementwise op broadcasts to its
    result ``shape``, stored so a vector fetch reads it?

    A fetch reads ``lanes`` consecutive elements per vector and repeats
    whole vectors only, so a broadcast dim with a run of moving elements
    inside it that is not whole vectors is read wrong
    (``_repeats_short_run``).  The operand is then stored repeated along
    that dim, the innermost such, only as many times as make the run whole
    vectors: the dim splits into ``(size / k, k)`` and the ``k`` copies are
    stored, ``k`` the fewest that divide it.  When none does, the whole
    dim is stored and the next such dim outward is judged on the longer
    run.  For example ``[32]`` broadcast to ``[4, 32]`` over 64 lanes is
    stored as ``[2, 32]``, read beside the result viewed ``[2, 2, 32]``.

    Args:
        source: The operand's shape.
        shape: The op's result.
        lanes: The elements one vector holds.

    Returns:
        ``None`` when the fetch reads the broadcast as it is; else
        ``(split, viewed, stored, copied)``: the result's shape with the
        split dim, the operand's shape in those dims, the shape stored, and
        the first of the split dims the stored copies span, which with the
        dims inside it hold the stored run.
    """
    rank = len(shape)
    source = (1,) * (rank - len(source)) + tuple(source)
    address = AddressMap.arange(source).expand(shape)
    if not _repeats_short_run(address, lanes):
        return None
    split, viewed, stored = [], [], []
    run, moving, whole, copied = 1, False, False, 0
    for size, kept in reversed(list(zip(shape, source))):
        repeat = 1
        if kept == 1 and size > 1 and moving and not whole:
            # The fewest copies making the run whole vectors.
            repeat = next(
                (
                    k
                    for k in range(1, size + 1)
                    if size % k == 0 and run * k % lanes == 0
                ),
                size,
            )
            whole = run * repeat % lanes == 0
        if 1 < repeat < size:
            split[:0], viewed[:0] = [size // repeat, repeat], [1, 1]
            stored[:0] = [1, repeat]
        else:
            split.insert(0, size)
            viewed.insert(0, kept)
            stored.insert(0, max(kept, repeat))
        if repeat > 1:
            copied = len(split) - (1 if repeat < size else 0)
        run *= size
        moving |= kept > 1
    return split, viewed, stored, len(split) - copied


def _repeats_short_run(address, lanes):
    """Does a fetch reading ``address`` repeat a run of moving elements
    that is not whole vectors of ``lanes``: a zero-stride digit outside a
    moving one, the elements inside it fewer than ``lanes`` or, when no
    element inside spreads over lanes, no multiple of them?  A vector then
    holds the end of one copy and the start of the next.  A zero-stride
    digit inside every moving one spreads each element over consecutive
    lanes, a broadcast along the last dim, which is read (an assumption
    about the hardware, ``backend/voyager/README.md``)."""
    spanned, moves, spreads = 1, False, False
    for radix, stride in reversed([d for dim in address.dims for d in dim]):
        if radix > 1:
            if (
                stride == 0
                and moves
                and (spanned < lanes or not spreads and spanned % lanes)
            ):
                return True
            spreads |= stride == 0 and not moves
            moves |= stride != 0
        spanned *= radix
    return False


def _regrouped(address, reshape, kernel):
    """``address`` read through the shape op ``reshape``.

    Raises:
        CannotFuse: The reshape regroups an expanded value at a boundary
            inside a digit, which no address map states.
    """
    try:
        return address.reshape(kernel.shapes[reshape])
    except ValueError as error:
        raise CannotFuse(
            f"{kernel.node.name}: {reshape.name} regroups an expanded value "
            "inside a digit of its address map",
            not_built=True,
        ) from error


def classify(kernel, op, stream):
    """How ``op`` uses the pipeline when the value on it is ``stream``.

    Args:
        kernel: The ``KernelGraph`` holding ``op``.
        op: The op to place.
        stream: The value flowing through the pipeline, one of ``op``'s
            operands; ``None`` for an op that opens a pass, whose first
            tensor operand is then the stream.

    Returns:
        ``(kind, side)``: ``kind`` names the stage rule (``"add"``,
        ``"sub"``, ``"rsub"`` for an operand minus the stream, ``"neg"``,
        ``"mul"``, ``"div"``, ``"square"``, ``"unary"``, ``"activation"``,
        ``"dequantize"`` for one that only scales, ``"shifted_dequantize"``
        for one with a zero point too, ``"quantize"``, ``"quantize_mx"``,
        ``"reduce"``
        for a reduction of the last dims and ``"accumulate"`` for one of
        any other dims, ``"sqrt"`` / ``"rsqrt"`` / ``"reciprocal"`` (a
        power of 1/2 or -1/2 is the first two), ``"expanded"``,
        ``"cast"``, ``"rename"``, ``"permute"``, ``"alone"`` for an op the
        table runs in a pass of its own, or
        ``UNPLACED`` for one no stage computes; a planner may also place a
        ``"store_permute"`` or a ``"tiled_permute"``, judging a permute on
        its tile) and ``side`` is how many tensor operands arrive
        beside the stream.  A one-element operand is an immediate of the
        instruction, never a fetched stream, so ``side`` leaves it out.
    """
    name = op_name(op)
    tensors = [
        a
        for a in op.all_input_nodes
        if a in kernel.shapes and a not in kernel.whole
    ]
    if stream is None:
        stream = tensors[0] if tensors else None
    side = len(
        [
            a
            for a in tensors
            if a is not stream and math.prod(kernel.shapes[a]) > 1
        ]
    )
    first = op.args[0] if op.args else None

    if name in _UNARY_OPS:
        return "unary", side
    if name in ACTIVATION_OPS:
        return "activation", side
    if name in EXPANDED_OPS:
        # A norm's weight and bias are parameters its own passes read, not
        # streams beside the pipeline's value.
        return "expanded", 0
    if op.target in _MINIMUM_REDUCTIONS:
        return UNPLACED, side
    if name in REDUCER_OPS:
        trailing = reduces_trailing_dims(kernel, op)
        return (REDUCE if trailing else ACCUMULATE), side
    if name in _AFTER_REDUCER:
        return name, side
    if name in _RENAME_OPS:
        return "rename", side
    if name in PERMUTE_OP_NAMES:
        return "permute", side
    if op.target in CAST_OPS:
        return "cast", side
    if name == "neg":
        return "neg", side
    if name == "pow":
        exponent = op.args[1] if len(op.args) > 1 else None
        if exponent == 2:
            return "square", side
        if exponent in _ROOT_POWERS:
            return _ROOT_POWERS[exponent], side
        # No stage raises to another power: a whole power is a chain of
        # multiplies (``decompositions``), any other the control CPU's.
        return UNPLACED, side
    if name == "mul" and len(op.args) > 1 and op.args[0] is op.args[1]:
        return "square", 0
    if name in ("add", "mul"):
        return name, side
    if name == "sub":
        return ("sub" if first is stream else "rsub"), side
    if name == "div":
        # No stage rounds a quotient (``vector_unit_ops``,
        # ``toolchain/Common.h``): a floor or truncating division
        # (``floor_divide`` lowers to one) is the CPU's.
        if op.kwargs.get("rounding_mode") is not None:
            return UNPLACED, side
        return ("div" if first is stream else "alone"), side
    if name == "dequantize":
        # A blocked scale or zero point takes operand streams, which no
        # other op then has.  The input scale ahead of the first stage only
        # multiplies (``src/vector_unit/VectorOps.h``, ``vdequantize``), so
        # a nonzero zero point takes a stage of its own.
        if side:
            return "alone", side
        zero_point = get_arg_value(op, 2, "zero_point", None)
        if zero_point is None or _is_constant_zero(kernel, zero_point):
            return "dequantize", side
        return "shifted_dequantize", side
    if name == "quantize":
        return "quantize", side
    if name in BLOCK_QUANTIZE_OPS:
        return "quantize_mx", side
    if is_pooling(op):
        # Its fetch reads the windows (fetch 0's tiled mode in
        # ``VectorFetch::send_request_0``) and no op rides it, as the mapper
        # emits a pool (``map_pool2d``, ``toolchain/Pooling.h``).
        return "alone", side
    return UNPLACED, side


def _is_constant_zero(kernel, value):
    """Is ``value`` a constant the kernel is passed whole that holds zero?
    ``False`` for a value computed at run time, a one-element one passed
    whole included: lowering reads no activation's contents."""
    if not kernel.whole.get(value):
        return False
    return not bool(value.value.any())


def vector_refusal(op, reducer_lanes):
    """Why can no pass of the vector pipeline compute ``op``, a whole op
    planned on its own?  ``None`` when a pass can: the refusal of a pass
    ``op`` opens on a free pipeline (``opening_refusal``), or a square root
    the reducer takes behind its reduction (``rides_reducer``).  A
    relayout is judged on each tiling by the planner, which refuses one no
    fetcher reads.  ``reducer_lanes`` is the elements one reduce step
    folds (``AcceleratorConfig.reducer_lanes``)."""
    kernel = read_kernel(op)
    (alone,) = kernel.ops
    kind, side = classify(kernel, alone, None)
    if kind in _ROOT_POWERS.values() and rides_reducer(op, reducer_lanes):
        # Fusion puts it behind the reduction, among the reducer's
        # post-ops.
        return None
    return opening_refusal(kernel, alone, kind, side, Pipeline())


def rides_reducer(op, reducer_lanes):
    """Does square root ``op`` (``sqrt``, ``rsqrt`` or a power of 1/2 or
    -1/2) follow a reduction the reducer takes it behind?  The reduction
    folds the last dims, a row one reduce pass folds whole
    (``REDUCE_LIMIT`` steps of ``reducer_lanes`` elements), and ``op``
    reads its result through shape ops alone, which nothing else reads:
    the reducer computes the root as a post-op of the reduction's own pass
    (``Reducer::run``).  Otherwise no stage computes it."""
    value = op.args[0]
    while (
        isinstance(value, Node)
        and len(value.users) == 1
        and op_name(value) in _RENAME_OPS
    ):
        value = value.args[0]
    if not isinstance(value, Node) or len(value.users) != 1:
        return False
    if op_name(value) not in REDUCER_OPS:
        return False
    kernel = read_kernel(value)
    (reduction,) = kernel.ops
    if not reduces_trailing_dims(kernel, reduction):
        return False
    source = kernel.shapes[reduction.args[0]]
    row = math.prod(source[d] for d in reduced_dims(reduction, len(source)))
    return math.ceil(row / reducer_lanes) <= REDUCE_LIMIT


def opening_refusal(kernel, op, kind, side, pipeline):
    """Why can ``op`` of ``kernel``, stage rule ``kind`` with ``side`` tensor
    operands beside its input, not open a pass whose pipeline is
    ``pipeline``?  ``None`` when it can, its stage then taken.

    An ``UNPLACED`` op has no stage, so the control CPU runs it outside
    every kernel; any other op is refused when the stage rule places it
    nowhere on ``pipeline``.  A reduction opens its pass on the reducer or
    the accumulator, which the planner folds (``Planner.reduce``).
    """
    name = op_name(op)
    if kind == UNPLACED:
        return f"no stage of the vector pipeline computes {name}"
    if kind in REDUCE_KINDS:
        return None
    if pipeline.take(kind, side, blocks_along_last_axis(kernel, op), op):
        return None
    return (
        f"the vector pipeline has no stage for {name} with {side} tensor "
        "operands beside its input on the pass it opens"
    )


def blocks_along_last_axis(kernel, op):
    """Whether ``op`` groups no scales across the stream: ``True`` unless it
    is a block quantize (``quantize_mx``, ``quantize_mx_outlier``) whose
    scales group along an axis other than the last, the one the stream runs
    along."""
    if op_name(op) not in BLOCK_QUANTIZE_OPS:
        return True
    rank = len(kernel.shapes[op.args[0]])
    axes = get_arg_value(op, 2, "axes")
    return all(axis % rank == rank - 1 for axis in axes)


class Pipeline:
    """The stages and streams still free in the pass being assembled.

    Attributes:
        stage: The first stage an op may still take; ``FULL`` when none.
        side_at_first: An operand stream may feed the first arithmetic
            stage (fetch 1).
        side_at_later: An operand stream may feed the second arithmetic
            stage or the last one (fetch 2 feeds one of them).
        tensor_at_first: The first arithmetic stage takes a tensor operand;
            off behind a dot product, whose weight holds fetch 1.
        reads_buffer: The pipeline's value is fetched from a buffer, not
            streamed from a producing unit, so its read may permute, an
            op that needs the whole pipeline may open the pass and a
            reduction may end it.
        placed: Ops placed so far.
        converted: A cast is placed.
        permuted: The first stream's read permutes, so only stage ops
            follow.
        store_permuted: A producing unit's writer stores the value split
            into heads (a ``"store_permute"``), so only ops of
            ``_BEHIND_STORE_PERMUTE`` reading no tensor operand follow.
        sliced: The first stream is read through a window of its buffer;
            the planner sets it.
        reduced: The value left the pipeline through the reducer or the
            accumulator.
        accumulated: It left through the accumulator.
        after_reducer: The first reducer post-op that may still follow.
        expanded: An expanded op holds every stage but the quantize.
        quantize_only: An activation holds the whole middle, so only a
            quantize may still follow.
        dequantized: The scale ahead of the first stage is taken.
        side_fetch: The side fetch (1 or 2) of the operand beside the
            stream of the op placed last; ``None`` when it read none.
        side_fetches: Each op placed with its tensor operand broadcast
            against the stream (``SIDE_BROADCAST_KINDS``) on a pass reading
            a buffer -> the side fetch that reads the operand, whose shapes
            the toolchain walks (``side_fetch_groups``).
    """

    def __init__(
        self,
        stage=FIRST_ARITHMETIC,
        side_at_first=True,
        side_at_later=True,
        tensor_at_first=True,
        reads_buffer=True,
    ):
        self.stage = stage
        self.side_at_first = side_at_first
        self.side_at_later = side_at_later
        self.tensor_at_first = tensor_at_first
        self.reads_buffer = reads_buffer
        self.placed = 0
        self.converted = False
        self.permuted = False
        self.store_permuted = False
        self.sliced = False
        self.reduced = False
        self.accumulated = False
        self.after_reducer = _SQUARE_ROOT
        self.expanded = False
        self.quantize_only = False
        self.dequantized = False
        self.side_fetch = None
        self.side_fetches = {}

    def fork(self):
        """A copy to try an op on."""
        return copy.copy(self)

    def _arithmetic(self, stages, side):
        """Take the first of ``stages`` still free, with ``side`` operand
        streams (0 or 1) beside the pipeline value."""
        for stage in stages:
            if stage < self.stage:
                continue
            if side and stage == FIRST_ARITHMETIC:
                if not (self.side_at_first and self.tensor_at_first):
                    continue
                self.side_at_first = False
            elif side:
                if not self.side_at_later:
                    continue
                self.side_at_later = False
            if side:
                self.side_fetch = 1 if stage == FIRST_ARITHMETIC else 2
            self.stage = stage + 1
            return True
        return False

    def take(self, kind, side, last_axis_blocks=True, op=None):
        """Place one op, or refuse it and leave the pipeline unchanged.

        Args:
            kind: The op's stage rule (``classify``).
            side: Tensor operands arriving beside the pipeline value.
            last_axis_blocks: A ``quantize_mx`` whose scales group along
                the last axis.
            op: The op placed, whose side fetch ``side_fetches`` records;
                ``None`` records none.

        Returns:
            Whether the op was placed.
        """
        trial = self.fork()
        trial.side_fetch = None
        if not trial._place(kind, side, last_axis_blocks):
            return False
        # A cast or a relayout takes no stage.
        if kind not in _UNSTAGED_KINDS:
            trial.placed += 1
        if (
            op is not None
            and trial.side_fetch is not None
            and trial.reads_buffer
            and kind in SIDE_BROADCAST_KINDS
        ):
            # A new dict: a fork shares the one it was copied from.
            trial.side_fetches = {**trial.side_fetches, op: trial.side_fetch}
        self.__dict__.update(trial.__dict__)
        return True

    def reserve(self, kind, side):
        """Take the stage a part of the producing unit's own op needs (its
        product scale, its bias), like ``take`` but placing no op: the
        ops behind it see the stage taken, not an op ahead of them.

        Args:
            kind: The part's stage rule (``"mul"``, ``"add"``).
            side: Tensor operands it reads beside the pipeline value.

        Returns:
            Whether a stage was free for it.
        """
        trial = self.fork()
        if not trial._place(kind, side, True):
            return False
        self.__dict__.update(trial.__dict__)
        return True

    def _place(self, kind, side, last_axis_blocks):
        if kind == "rename":
            return True
        if kind == "cast":
            self.converted = True
            return True
        if kind in _FETCH_PERMUTE_KINDS:
            return self._place_permute(kind)
        if self.permuted and kind in REDUCE_KINDS + ("alone", "expanded"):
            # The mapper reads a permute only at the head of a vector op
            # whose stages follow (``map_vector_operations``,
            # ``toolchain/VectorOps.h``): no reduction and no op the table
            # runs alone.
            return False
        if kind == "store_permute":
            # A pass reading a buffer stores a result split as its first op;
            # a producing unit's writer stores its value split, once.
            if self.reads_buffer:
                return not self.placed
            if self.store_permuted:
                return False
            self.store_permuted = True
            return True
        if self.store_permuted and (side or kind not in _BEHIND_STORE_PERMUTE):
            return False
        if self.reduced:
            return self._place_after_reducer(kind, side)
        if kind in _AFTER_REDUCER:
            # Away from the reducer, only a reciprocal has a stage: the
            # last stage divides the immediate 1 by the value
            # (``VectorPipeline::run_stage_3``), the pipeline to itself.
            # The only square root is the reducer's (``Reducer::run``), so
            # the control CPU takes one that follows no reduction.
            if kind != "reciprocal":
                return False
            kind = "alone"
        if self.expanded:
            # The softmax and norm mappers have no scale pass, so only a
            # quantize along the stream follows them.
            return (
                kind in ("quantize", "quantize_mx")
                and side == 0
                and last_axis_blocks
                and self._arithmetic((LAST,), 0)
            )
        if side > 1 and kind != "alone":
            return False
        if self.quantize_only and kind not in ("quantize", "quantize_mx"):
            return False
        first, second, last = FIRST_ARITHMETIC, SECOND_ARITHMETIC, LAST
        if kind in ("dequantize", "shifted_dequantize"):
            if kind == "shifted_dequantize":
                # The zero point is subtracted at an arithmetic stage, ahead
                # of the scale when the scale takes a stage too.
                if not self._arithmetic((first, second), 0):
                    return False
            if self.placed or self.dequantized:
                return self._arithmetic((first, second, last), 0)
            self.dequantized = True
            return True
        if kind in ("add", "sub"):
            # The second arithmetic stage subtracts a tensor as a
            # multiply-add with the immediate -1 (``op2_mac`` in
            # ``VectorPipeline::run_stage_2``,
            # ``src/vector_unit/VectorPipeline.h``).
            return self._arithmetic((first, second), side)
        if kind == "neg":
            # A multiply by the immediate -1 at any arithmetic stage.
            return self._arithmetic((first, second, last), 0)
        if kind == "rsub":
            # Behind the input scale ``s``, a constant minus the stream is
            # the input scale taken as ``-s`` and the constant added at the
            # first stage: the input scale is a field of its own
            # (``vector_dq_scale``), apart from the first stage's immediate
            # (``immediate0``; ``VectorPipeline::router``).
            return self._arithmetic((first,), side)
        if kind == "mul":
            return self._arithmetic((first, second, last), side)
        if kind == "div":
            # Only the last stage has a reciprocal; a constant divides as a
            # multiply by its reciprocal.
            stages = (last,) if side else (first, second, last)
            return self._arithmetic(stages, side)
        if kind == "square":
            # Only the second arithmetic stage squares: the first has no
            # square and cannot hand one stream to both its operands.
            return self._arithmetic((second,), 0)
        if kind == "unary":
            return self._arithmetic((UNARY,), 0)
        if kind == "activation":
            if self.stage > FIRST_ARITHMETIC or side:
                return False
            self.stage = LAST
            self.quantize_only = True
            # The polynomial writes its constant term over the last stage's
            # fetched operand (the ``op0_poly`` branch of
            # ``VectorPipeline::router``, ``src/vector_unit/VectorPipeline.h``),
            # so a tensor operand there opens a new pass.
            self.side_at_later = False
            return True
        if kind == "quantize":
            return side <= 1 and self._arithmetic((last,), side)
        if kind == "quantize_mx":
            # Scales that group along another axis take a pass of their own
            # that reads the tile from memory, so nothing precedes them.
            if side or not (
                last_axis_blocks or (self.reads_buffer and not self.placed)
            ):
                return False
            return self._arithmetic((last,), 0)
        if kind in REDUCE_KINDS:
            # The last stage runs only on the way to the output.  A value a
            # producing unit streams (a matrix op's result) is never
            # reduced on its pass: the reduction is a vector pass of its
            # own, which reads the value from scratch.
            if self.stage > LAST or side or not self.reads_buffer:
                return False
            self.reduced = True
            self.accumulated = kind == ACCUMULATE
            return True
        if kind == "expanded":
            if self.placed or side or not self.reads_buffer:
                return False
            self.expanded = True
            self.stage = LAST
            return True
        if kind == "alone":
            # The op holds the pipeline by itself, its operands on all
            # three streams at most.
            if self.placed or not self.reads_buffer or side > 2:
                return False
            self.stage = FULL
            return True
        return False

    def _place_permute(self, kind):
        """A permute the first stream's fetch reads: only it permutes, it
        slices or permutes one read, never both, and the permute is the
        first op of the pass, no cast ahead of it.  Fetch 0's tiled mode
        delivers vectors in tile order while fetches 1 and 2 deliver them
        row-major, so a ``"tiled_permute"`` leaves no operand stream (RTL
        ``VectorFetch::send_request_0`` to ``send_request_2``,
        ``src/vector_unit/VectorFetch.h``).

        Returns:
            Whether the permute was placed.
        """
        if not self.reads_buffer or self.placed or self.sliced:
            return False
        if self.converted or self.permuted:
            return False
        self.permuted = True
        if kind == "tiled_permute":
            self.side_at_first = False
            self.side_at_later = False
        return True

    def _place_after_reducer(self, kind, side):
        """An op behind the reducer: a square root, a reciprocal (``rsqrt``
        is both), then one constant scale, in that order; the reducer has
        no add (``src/vector_unit/Reducer.h``).  Behind the accumulator a
        constant shift, then the scale: its result re-enters the pipeline,
        whose arithmetic stages add and multiply, and it has no square root
        and no reciprocal (``src/vector_unit/Accumulator.h``)."""
        if side:
            return False
        if kind in _AFTER_REDUCER:
            if self.accumulated:
                return False
            first, following = _AFTER_REDUCER[kind]
            if first < self.after_reducer:
                return False
            self.after_reducer = following
            return True
        if kind in ("mul", "div"):
            if self.after_reducer > _SCALE:
                return False
            self.after_reducer = _NO_POST_OP
            return True
        return (
            kind in ("add", "sub")
            and self.accumulated
            and self.after_reducer == _SQUARE_ROOT
        )
