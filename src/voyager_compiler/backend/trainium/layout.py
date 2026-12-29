"""Trainium's own graph rewrites and layouts, which its ``Backend`` runs
from ``transform()`` (``Backend.transform``): ``transform_layouts`` runs
them in order and names each.
"""

import functools
import itertools
import logging
import math
import operator
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.codegen.node_info import (
    REDUCTION_OP_NAMES,
    SOFTMAX_OPS,
    index_write,
    keeps_dims,
    last_two_swapped,
    op_name,
    quant_param_arg_nodes,
    reduced_dims,
    swaps_last_two_dims,
    written_buffer,
)
from voyager_compiler.codegen import (
    RESULT,
    STORED_AS,
    DimOrder,
    constant_view,
    deduplicate_nodes,
)
from voyager_compiler.export_utils import (
    create_getattr_from_value,
    derived_producer,
)
from voyager_compiler.ops import is_conv2d, is_linear, is_matmul
from voyager_compiler.shape_prop import (
    STATE_LAYOUTS,
    constant_value,
    fetch_attr,
    get_arg_value,
    propagate_shape,
    set_node_value,
    state_buffers,
)

from .rewritten import EXACT_FLOAT32, warn_of_host
from .hardware import PARTITIONS, SELECT_ROW_MAX, SELECTS, TOP_K
from .ops import (
    CONV2D,
    CONV_WEIGHT_DIMS,
    MATMUL,
    TRN_RMS_NORM,
    TRN_SDPA,
)

logger = logging.getLogger(__name__)

aten = torch.ops.aten
quantized_ops = torch.ops.quantized_ops

SDPA = aten.scaled_dot_product_attention.default
# A select, its sides tensors or numbers.
PAD = aten.constant_pad_nd.default
QUANTIZE = quantized_ops.quantize.default
FLOAT32 = torch.float32
LEAST_FLOAT32 = torch.finfo(FLOAT32).min
# The slots a kernel holds each of a row op's rows in: one loading or
# storing while the other computes.
ROW_SLOTS = 2
# From how many elements on a reduction of few rows is spread over the
# partitions (``_spread_chunk``): the fold of so many on one takes as long as
# the kernel that it can cost more.
SPREAD_ROW = 2400
# The fewest elements of a chunk then: a fold of fewer takes no less time.
SHORTEST_CHUNK = 64
# The reductions a row too long for a partition is reduced in chunks of
# (``split_long_rows``): each combines its chunks' results by itself.
CHUNKED_REDUCTIONS = frozenset(
    {
        aten.sum.dim_IntList,
        aten.mean.dim,
        aten.amax.default,
        aten.amin.default,
    }
)
# The reductions of every element, which name no dim, by the one that does.
REDUCTIONS_OF_ALL = {
    aten.sum.default: aten.sum.dim_IntList,
    aten.mean.default: aten.mean.dim,
    aten.max.default: aten.amax.default,
    aten.min.default: aten.amin.default,
}
# Those of them that add their elements, which a low-precision row adds in
# float32.
SUMMING_REDUCTIONS = frozenset({aten.sum.dim_IntList, aten.mean.dim})
# The fewest of each chunk's largest a select cut into chunks keeps
# (``_select_in_chunks``).
SELECTED_PER_CHUNK = 2
# The arguments of a quantize after its input and scale that make it more
# than one scale per tensor: a zero point, axes, a block size, an output
# table and a seed.
QUANTIZE_EXTRAS = (2, 3, 4, 6, 7)
# The GEMMs a model comes with, which TensorE runs as ``MATMUL``.
LINEARS = frozenset({aten.linear.default, quantized_ops.linear.default})
GEMMS = LINEARS | {aten.matmul.default, quantized_ops.matmul.default}
VIEW_OPS = {
    aten.view.default,
    aten.reshape.default,
    aten.unsqueeze.default,
}
MOVE_OPS = {aten.permute.default}
SAME_LAYOUT_OPS = {aten.clone.default}
SHAPE_OPS = VIEW_OPS | MOVE_OPS | SAME_LAYOUT_OPS | {aten.expand.default}
DIM_OPS = {aten.slice.Tensor, aten.cat.default}
RMS_NORM = aten.rms_norm.default
AGNOSTIC_OPS = SHAPE_OPS | DIM_OPS | {RMS_NORM}
# The ops whose output's layout follows their first input's; so does a
# cache write's (``index_write``).
SINGLE_INPUT_OPS = SHAPE_OPS | {aten.slice.Tensor, RMS_NORM}

# The side of the square blocks a relayout transposes.
BLOCK = 128

Perm = Tuple[int, ...]
# One layout change: (consumer, operand, operand's perm, perm wanted).
Relayout = Tuple[Node, Node, Perm, Perm]


def _identity(rank: int) -> Perm:
    return tuple(range(rank))


def _swapped(rank: int) -> Perm:
    """The last two dims swapped; a tensor of rank below 2 has one order."""
    perm = list(range(rank))
    if rank >= 2:
        perm[-2], perm[-1] = perm[-1], perm[-2]
    return tuple(perm)


def _norm_layout(norm: Node, perm: Perm) -> Optional[str]:
    """How an RMS norm runs on its input stored in ``perm``: ``"row"`` when
    the normalized dims stay innermost in order, ``"kmajor"`` when the one
    normalized dim lies second-last, on the partitions
    (``trainium.rms_norm``), and ``None`` when neither holds.  Leading dims
    may lie in any order: they are batch."""
    rank = len(perm)
    count = len(norm.args[1])
    if perm[rank - count :] == tuple(range(rank - count, rank)):
        return "row"
    if count == 1 and perm[-2] == rank - 1:
        return "kmajor"
    return None


def _is_tensor(node) -> bool:
    return isinstance(node, Node) and isinstance(
        getattr(node, "value", None), torch.Tensor
    )


def _innermost(shape, perm: Perm) -> Optional[int]:
    """The logical axis stored innermost under ``perm``, unit axes skipped."""
    return next((a for a in reversed(perm) if shape[a] > 1), None)


def transposed_blocks(shape, src: Perm, dst: Perm) -> int:
    """The 128 x 128 blocks a relayout of a tensor of logical ``shape`` from
    physical perm ``src`` to ``dst`` transposes: none when the innermost
    non-unit axis stays innermost (a row reorder), else the blocks of the
    two axes that trade the free dim."""
    old, new = _innermost(shape, src), _innermost(shape, dst)
    if old == new:
        return 0
    cols, rows = shape[old], shape[new]
    batch = math.prod(shape) // (rows * cols)
    return batch * math.ceil(rows / BLOCK) * math.ceil(cols / BLOCK)


def _data_fraction(node: Node) -> float:
    """The share of ``node``'s elements that are distinct data: below 1 for
    a view of an ``expand`` (GQA's repeated K and V heads)."""
    fraction = 1.0
    while node.op == "call_function" and node.target in SHAPE_OPS:
        src = node.args[0]
        if node.target is aten.expand.default:
            fraction *= src.value.numel() / node.value.numel()
        node = src
    return fraction


def _strides(shape) -> List[int]:
    """How far apart two neighbours along each axis of a row-major tensor of
    ``shape`` lie."""
    return [math.prod(shape[axis + 1 :]) for axis in range(len(shape))]


def _view_perm(
    node: Node, perm: Perm, shapes: Dict[Node, tuple]
) -> Optional[Perm]:
    """The perm of a view's output when its input is stored in ``perm`` and
    the view is applied to that physical tensor, or ``None`` when no
    reshape of it holds the view's elements.  A unit axis can lie anywhere:
    it follows the axis before it."""
    in_shape, out_shape = shapes[node.args[0]], shapes[node]
    in_strides = _strides(in_shape)
    # No two non-unit axes share a stride, so the elements tell their order.
    axis_at = {
        stride: axis
        for axis, stride in enumerate(_strides(out_shape))
        if out_shape[axis] > 1
    }
    # The evenly spaced runs of the stored elements, innermost first.
    runs = []
    for axis in reversed(perm):
        if in_shape[axis] == 1:
            continue
        start, end = in_strides[axis], in_strides[axis] * in_shape[axis]
        if runs and runs[-1][1] == start:
            start = runs.pop()[0]
        runs.append((start, end))
    out_perm = []
    for stride, end in reversed(runs):
        axes = []
        while stride < end:
            if stride not in axis_at:
                return None
            axes.append(axis_at[stride])
            stride *= out_shape[axes[-1]]
        if stride != end:
            return None
        out_perm += reversed(axes)
    for axis, size in enumerate(out_shape):
        if size == 1:
            place = out_perm.index(axis - 1) + 1 if axis else 0
            out_perm.insert(place, axis)
    return tuple(out_perm)


def _nearest_order(src: Perm, runs: List[Perm]) -> Perm:
    """The order of the axes of ``src`` that moves the fewest of them, the
    first such one, when each of ``runs`` keeps its axes in order with no axis
    of another run between them and the last run stays last.  An axis in no
    run can lie anywhere."""

    @functools.cache
    def nearest(begun: Perm, runs: Tuple[Perm, ...], free: Perm):
        left = len(begun) + sum(map(len, runs)) + len(free)
        if not left:
            return 0, ()
        steps = [
            (axis, begun, runs, free[:i] + free[i + 1 :])
            for i, axis in enumerate(free)
        ]
        if begun:
            steps.append((begun[0], begun[1:], runs, free))
        else:
            for i in range(max(len(runs) - 1, min(len(runs), 1))):
                run, others = runs[i], runs[:i] + runs[i + 1 :]
                steps.append((run[0], run[1:], others, free))
        orders = []
        for axis, *rest in steps:
            moved, order = nearest(*rest)
            moved += axis != src[len(src) - left]
            orders.append((moved, (axis, *order)))
        return min(orders)

    free = set(src).difference(*runs)
    return nearest((), tuple(runs), tuple(sorted(free)))[1]


def _reordered_view(
    node: Node, src: Perm, shapes: Dict[Node, tuple]
) -> Optional[Tuple[Perm, Perm]]:
    """``(input perm, output perm)`` of a view whose input, stored in
    ``src``, no reshape holds the view's elements of (``_view_perm``), when
    a row reorder of the input -- a relayout keeping its innermost axis,
    which transposes no block -- makes one hold them: of those, the one
    storing the view's output K-major, then the one moving the fewest
    axes.  A batch of K-major ``[tokens, hidden]`` matrices stored
    ``[batch, hidden, tokens]`` is read as one ``[hidden, batch *
    tokens]`` so.  ``None`` when no row reorder does."""
    in_shape, out_shape = shapes[node.args[0]], shapes[node]
    out_strides = _strides(out_shape)
    starts = {s for s, size in zip(out_strides, out_shape) if size > 1}
    # The axes that stay together, by the output axis they start at: a
    # reshape needs an axis no output axis starts at next to the one inside it.
    runs, inner = {}, ()
    for axis in reversed(range(len(in_shape))):
        if in_shape[axis] == 1:
            continue
        stride = _strides(in_shape)[axis]
        if stride in starts:
            start, inner = stride, ()
        inner = (axis, *inner)
        runs[start] = inner
    innermost = _innermost(in_shape, src)
    last = next((run for run in runs.values() if run[-1] == innermost), None)
    if last is None:
        return None
    kmajor = _swapped(len(out_shape))
    ordered = [
        runs[out_strides[axis]]
        for axis in kmajor
        if out_shape[axis] > 1 and out_strides[axis] in runs
    ]
    if ordered[-1] == last:
        reorder = _nearest_order(src, [tuple(itertools.chain(*ordered))])
        if _view_perm(node, reorder, shapes) == kmajor:
            return reorder, kmajor
    others = [run for run in runs.values() if run != last]
    reorder = _nearest_order(src, [*others, last])
    return reorder, _view_perm(node, reorder, shapes)


def _on_partitions(dim: int, perm: Perm) -> bool:
    """Whether logical ``dim`` lands on the partition axis, the physical
    second-last one."""
    return perm.index(dim % len(perm)) == len(perm) - 2


def _move_dims(node: Node, rank: int) -> Perm:
    """The input dim each output dim of a ``permute`` takes."""
    return tuple(d % rank for d in node.args[1])


def _cat_dim(cat: Node) -> int:
    return cat.args[1] if len(cat.args) > 1 else 0


def _slice_bounds(node: Node) -> Optional[Tuple[int, int, int]]:
    """``(dim, start, end)`` of a unit-step ``slice``, ``dim`` and ``end``
    resolved against its input, or ``None`` for another op."""
    if node.op != "call_function" or node.target is not aten.slice.Tensor:
        return None
    shape = node.args[0].value.shape
    defaults = [0, None, None, 1]
    dim, start, end, step = list(node.args[1:]) + defaults[len(node.args) - 1 :]
    if step != 1:
        return None
    dim %= len(shape)
    end = shape[dim] if end is None else min(end, shape[dim])
    return dim, start or 0, end


def _rotated_half(cat: Node) -> Optional[Node]:
    """The tensor ``x`` a ``cat`` rotates by half along its dim -- RoPE's
    ``cat([-x[h:], x[:h]])`` of a dim of ``2h`` -- or ``None``."""
    pieces = cat.args[0]
    if len(pieces) != 2 or pieces[0].target is not aten.neg.default:
        return None
    upper, lower = pieces[0].args[0], pieces[1]
    upper_bounds, lower_bounds = _slice_bounds(upper), _slice_bounds(lower)
    if upper_bounds is None or lower_bounds is None:
        return None
    x = lower.args[0]
    if upper.args[0] is not x:
        return None
    dim = _cat_dim(cat) % x.value.ndim
    size = x.value.shape[dim]
    half = size // 2
    if size % 2 or upper_bounds != (dim, half, size):
        return None
    return x if lower_bounds == (dim, 0, half) else None


def _cache_writes(graph) -> Set[Node]:
    """The cache writes (``index_write``) into the contents of a
    ``get_attr`` buffer that only cache writes read, which can store it in
    either layout; the copy of its contents back at the graph's end reads
    nothing."""
    readers: Dict[str, List[Node]] = {}
    for node in graph.nodes:
        if node.op == "get_attr":
            readers.setdefault(node.target, []).extend(
                u
                for u in node.users
                if not (u.target is aten.copy_.default and u.args[0] is node)
            )
    writes = set()
    for target, users in readers.items():
        if users and all(
            index_write(u) is not None
            and index_write(u)[0].op == "get_attr"
            and getattr(written_buffer(u), "target", None) == target
            for u in users
        ):
            writes.update(users)
    return writes


def _writes_back(user: Node, node: Node) -> bool:
    """Is ``user`` the copy of cache write ``node`` back into the buffer it
    writes (``copy_(buffer, node)``, a functionalized in-place write)?"""
    write = index_write(node)
    return (
        write is not None
        and user.target is aten.copy_.default
        and user.args[0] is write[0]
        and user.args[1] is node
    )


def _kept_kmajor(island: "_Island", kept: Set[Perm]) -> bool:
    """Whether ``island``, writing buffers an earlier program of its set
    stored in ``kept`` (``STATE_LAYOUTS``), is stored K-major, as they are.

    Raises:
        NotImplementedError: The buffers are stored in other layouts than
            one row-major or K-major orientation.
    """
    if len(kept) == 1:
        (perm,) = kept
        if perm == _identity(len(perm)):
            return False
        if perm == _swapped(len(perm)):
            return True
    raise NotImplementedError(
        f"island {island.nodes[0].name} writes buffers stored {sorted(kept)}"
    )


class _Island:
    """A set of nodes stored in one orientation, planned before rewriting.

    Attributes:
        nodes: The members, in graph order.
        carries: Whether the plan carries one orientation through the
            island's views and moves, which then store nothing new.
        perms: Each member's physical perm under the plan.
        relayouts: The layout changes the plan needs.
    """

    def __init__(self, nodes: List[Node]):
        self.nodes = nodes
        self.carries = False
        self.perms: Dict[Node, Perm] = {}
        self.relayouts: List[Relayout] = []


def _extend(perm: Perm, rank: int) -> Perm:
    """``perm`` of a broadcast operand, ranked up to ``rank`` with leading
    size-1 axes."""
    lead = rank - len(perm)
    return _identity(lead) + tuple(a + lead for a in perm)


def _kmajor_operands(op: Node) -> tuple:
    """The operands that TensorE reads K-major: a GEMM's activation, an
    attention's query and key."""
    return op.args[:2] if op.target is SDPA else op.args[:1]


def _read_in_two_orders(model: GraphModule, op: Node) -> None:
    """Has ``op`` read a view of a value that it reads K-major and row-major,
    as an attention its query that is the value too: then each value has one
    order for each op."""
    transposed = _kmajor_operands(op)
    for place, arg in enumerate(op.args[len(transposed) :], len(transposed)):
        if not isinstance(arg, Node) or arg not in transposed:
            continue
        with model.graph.inserting_before(op):
            view = model.graph.call_function(
                aten.view.default, (arg, list(arg.value.shape))
            )
        view.meta["dtype"] = arg.meta.get("dtype")
        propagate_shape(view, model)
        op.update_arg(place, view)


def _demands(node: Node, perm: Perm, kmajor_ops: Set[Node]) -> List[Relayout]:
    """The relayouts ``node``'s readers need of it, stored in ``perm``, when
    each reads it in its own layout: one of ``kmajor_ops`` its
    ``_kmajor_operands`` K-major, the copy of a cache write
    back into its buffer none (the buffer is stored as the write is),
    anything else row-major."""
    rank = len(perm)
    relayouts = []
    for user in node.users:
        if _writes_back(user, node):
            continue
        if user in kmajor_ops and any(
            a is node for a in _kmajor_operands(user)
        ):
            dst = _swapped(rank)
        else:
            dst = _identity(rank)
        if dst != perm:
            relayouts.append((user, node, perm, dst))
    return relayouts


def _plan_carried(
    island: _Island,
    members: Dict[Node, _Island],
    shapes: Dict[Node, tuple],
    kmajor_ops: Set[Node],
    orient: Callable[[int], Perm],
) -> Tuple[Dict[Node, Perm], List[Relayout]]:
    """The perms and relayouts of storing ``island`` in the orientation
    ``orient`` gives for a rank, ``_swapped`` (K-major) or ``_identity``: its
    GEMMs write it so, its views and moves carry their input's storage, and
    an input from outside enters so.  A ``cat`` across the partitions that
    is no rotate-half, or an op the storage cannot express, reads its input
    row-major."""
    perms: Dict[Node, Perm] = {}
    relayouts: List[Relayout] = []

    def perm_of(arg: Node) -> Perm:
        if members.get(arg) is island:
            return perms[arg]
        return _identity(arg.value.ndim)

    def need(node, arg, src, dst):
        if relayouts and relayouts[-1][:2] == (node, arg):
            # A second move of one operand goes on from the first: they are one.
            src = relayouts.pop()[2]
        if src != dst:
            relayouts.append((node, arg, src, dst))

    for node in island.nodes:
        rank = len(shapes[node])
        if node in kmajor_ops:
            perms[node] = orient(rank)
            continue

        # The first piece of a ``cat``; a ``pow`` can have a number ahead.
        data = node.all_input_nodes[0]
        src = perm_of(data)
        single = (
            node.target in SINGLE_INPUT_OPS or index_write(node) is not None
        )
        if single and members.get(data) is not island:
            # An input from outside enters in the island's orientation.
            need(node, data, src, orient(len(src)))
            src = orient(len(src))

        out = None
        if node.target in SAME_LAYOUT_OPS | {aten.expand.default}:
            out = _extend(src, rank)
        elif node.target in VIEW_OPS:
            out = _view_perm(node, src, shapes)
            reordered = None if out else _reordered_view(node, src, shapes)
            if reordered is not None:
                reorder, out = reordered
                need(node, data, src, reorder)
        elif node.target in MOVE_OPS:
            moved = _move_dims(node, rank)
            out = tuple(moved.index(a) for a in src)
        elif node.target is aten.slice.Tensor:
            out = src
        elif index_write(node) is not None:
            # The buffer is stored in ``out`` once, so only what the write
            # stores into it is relaid every step.
            out = src
            source = index_write(node)[3]
            need(node, source, perm_of(source), _stored_perm(node, out))
        elif node.target is aten.cat.default:
            out = src
            if _on_partitions(_cat_dim(node), src) and not _rotated_half(node):
                out = _identity(rank)
            for arg in node.args[0]:
                need(node, arg, perm_of(arg), out)
        elif node.target is RMS_NORM:
            out = src if _norm_layout(node, src) else None
        else:  # elementwise
            # A quantization table is indexed by value, not position, so it
            # is read as it is.
            tables = quant_param_arg_nodes(node)
            tensors = [
                a for a in node.args if _is_tensor(a) and a not in tables
            ]
            full = [
                a
                for a in tensors
                if members.get(a) is island and shapes[a] == shapes[node]
            ]
            out = perms[full[0]] if full else orient(rank)
            for arg in tensors:
                if arg.value.numel() > 1:
                    need(node, arg, _extend(perm_of(arg), rank), out)
            perms[node] = out
            continue

        if out is None:
            need(node, data, src, _identity(len(src)))
            out = _identity(rank)
        perms[node] = out

    for node in island.nodes:
        relayouts += [
            r
            for r in _demands(node, perms[node], kmajor_ops)
            if members.get(r[0]) is not island or r[0] in kmajor_ops
        ]
    return perms, relayouts


def _plan_row(
    island: _Island, kmajor_ops: Set[Node]
) -> Tuple[Dict[Node, Perm], List[Relayout]]:
    """The perms and relayouts of leaving ``island`` as it is: each GEMM
    reading a member as its activation takes it transposed."""
    perms = {n: _identity(n.value.ndim) for n in island.nodes}
    relayouts = [
        r for n in island.nodes for r in _demands(n, perms[n], kmajor_ops)
    ]
    return perms, relayouts


def _moved_blocks(island: _Island, shapes: Dict[Node, tuple]) -> float:
    """The blocks the moves of ``island`` transpose when it is left as it
    is: each stores its input in a new order, standalone or fused into the
    GEMM reading it (a ``Kᵀ``)."""
    blocks = 0.0
    for node in island.nodes:
        if node.target not in MOVE_OPS:
            continue
        data = node.args[0]
        rank = len(shapes[data])
        dims = _move_dims(node, rank)
        moved = transposed_blocks(shapes[data], _identity(rank), dims)
        blocks += moved * _data_fraction(data)
    return blocks


def _cost(relayouts: List[Relayout], shapes: Dict[Node, tuple]) -> float:
    """The transposed blocks of ``relayouts``, each operand and target perm
    once, constants free."""
    seen = {}
    for _, arg, src, dst in relayouts:
        if arg.op == "get_attr":
            continue
        shape = (1,) * (len(dst) - len(shapes[arg])) + shapes[arg]
        blocks = transposed_blocks(shape, src, dst) * _data_fraction(arg)
        seen[(arg, dst)] = blocks
    return sum(seen.values())


def _stored_perm(write: Node, perm: Perm) -> Perm:
    """The physical perm cache write ``write`` stores its value in when its
    buffer is stored in ``perm``: the buffer's perm over the value's dims,
    the buffer's last ones, as ``index_put`` broadcasts a value of fewer
    dims.

    Raises:
        NotImplementedError: ``perm`` moves a dim the value lacks.
    """
    lead = len(perm) - index_write(write)[3].value.ndim
    if tuple(perm[:lead]) != tuple(range(lead)):
        raise NotImplementedError(
            f"{write.name}: a buffer stored {perm} written from a value of "
            f"{len(perm) - lead} dims"
        )
    return tuple(axis - lead for axis in perm[lead:])


def _resolve_writes(
    relayouts: List[Relayout],
    writes: Set[Node],
    perms: Dict[Node, Perm],
    shapes: Dict[Node, tuple],
) -> List[Relayout]:
    """``relayouts`` with each cache write's relayout restated by ``perms``,
    the decided layouts (row-major where absent): the write stores its source
    in the buffer's layout, and drops out where the two agree."""
    resolved = []
    for consumer, arg, src, dst in relayouts:
        if consumer in writes and arg is index_write(consumer)[3]:
            src = perms.get(arg, _identity(len(shapes[arg])))
            buffer_perm = perms.get(consumer, _identity(len(shapes[consumer])))
            dst = _stored_perm(consumer, buffer_perm)
            if src == dst:
                continue
        resolved.append((consumer, arg, src, dst))
    return resolved


def _islands(
    model: GraphModule, kmajor_ops: Set[Node], writes: Set[Node]
) -> List[_Island]:
    """The graph's islands: the outputs of ``kmajor_ops``, of the cache
    ``writes`` and of layout-agnostic ops over activations of rank 2 or
    more, joined along agnostic consumers.  A cache write joins no island
    through what it stores, which is relaid on its way in, and the writes
    into one buffer share an island."""
    parent: Dict[Node, Node] = {}

    def find(n):
        while parent[n] is not n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for node in model.graph.nodes:
        if node.op != "call_function" or not _is_tensor(node):
            continue
        if node.value.ndim < 2:
            continue
        activations = [a for a in node.all_input_nodes if a.op != "get_attr"]
        if node in kmajor_ops or node in writes:
            parent[node] = node
        elif node.target in AGNOSTIC_OPS or is_elementwise_op(node):
            if not activations:
                continue
            parent[node] = node
            for arg in activations:
                if arg in parent:
                    parent[find(arg)] = find(node)

    buffers: Dict[str, Node] = {}
    for node in [n for n in writes if n in parent]:
        first = buffers.setdefault(written_buffer(node).target, node)
        parent[find(node)] = find(first)

    # The members reading one outside tensor share its relayout, so they
    # share an orientation; a K-major op or a cache write relays it on its own.
    for node in model.graph.nodes:
        if node in parent or node.op == "get_attr":
            continue
        readers = [
            u
            for u in node.users
            if u in parent and u not in kmajor_ops and u not in writes
        ]
        for user in readers[1:]:
            parent[find(user)] = find(readers[0])

    groups: Dict[Node, List[Node]] = {}
    for node in model.graph.nodes:
        if node in parent:
            groups.setdefault(find(node), []).append(node)
    return [_Island(nodes) for nodes in groups.values()]


def _insert_relayout(
    model: GraphModule,
    arg: Node,
    src: Perm,
    dst: Perm,
    shape: tuple,
) -> Node:
    """``arg``, stored in ``src``, stored in ``dst`` instead: ranked up
    first if it broadcasts, a reshape when only unit axes move, else a
    permute.  A constant the permute moves is read through a view asking
    for it stored so (``constant_view``); one only reshaped is read as it
    is stored, so every program reading it holds the one tensor."""
    graph = model.graph
    lead = len(dst) - len(shape)
    full = (1,) * lead + shape
    phys = tuple(full[a] for a in src)
    dims = tuple(src.index(a) for a in dst)
    only_units_move = [a for a in src if full[a] > 1] == [
        a for a in dst if full[a] > 1
    ]
    if arg.op == "get_attr" and not only_units_move:
        return constant_view(model, arg, phys, dims, arg.name + "_kmajor")

    def moved(source, target, how):
        with graph.inserting_after(source):
            node = graph.call_function(target, (source, how))
        node.meta["dtype"] = arg.meta.get("dtype")
        return node

    if only_units_move:
        return moved(arg, aten.reshape.default, tuple(full[a] for a in dst))
    view = moved(arg, aten.reshape.default, phys) if lead else arg
    return moved(view, aten.permute.default, dims)


def _relay_buffer(model: GraphModule, target: str, src: Perm, dst: Perm):
    """Store buffer ``target``, stored in ``src``, in ``dst`` instead."""
    value = fetch_attr(model, target)
    owner, _, name = target.rpartition(".")
    module = model.get_submodule(owner) if owner else model
    dims = tuple(src.index(a) for a in dst)
    setattr(module, name, value.permute(dims).contiguous())


def _rewrite(
    model: GraphModule, node: Node, perm: Perm, shapes: Dict[Node, tuple]
) -> None:
    """Restate a carried island member's args for its output stored in
    ``perm``."""
    rank = len(perm)
    out_shape = shapes[node]
    if node.target in VIEW_OPS:
        node.target = aten.reshape.default
        node.args = (node.args[0], [out_shape[a] for a in perm])
    elif node.target is aten.expand.default:
        node.args = (node.args[0], [out_shape[a] for a in perm])
    elif node.target in DIM_OPS:
        dim = perm.index(_cat_dim(node) % rank)
        node.args = (node.args[0], dim, *node.args[2:])
    elif (write := index_write(node)) is not None:
        _, dim, index, _ = write
        node.update_arg(1, [None] * perm.index(dim) + [index])
    elif node.target is RMS_NORM and _norm_layout(node, perm) == "kmajor":
        _, _, weight, eps = (list(node.args) + [None, None])[:4]
        if weight is not None:
            # The weight scales the normalized dim, now the second-last.
            with model.graph.inserting_after(weight):
                weight = create_getattr_from_value(
                    model,
                    model.graph,
                    weight.name + "_kmajor",
                    weight.value.reshape(-1, 1),
                    derived_producer(weight, torch.reshape, (-1, 1)),
                )
        node.target = TRN_RMS_NORM
        node.args = (node.args[0], weight, eps)


def _rotation(size: int, dtype: torch.dtype) -> torch.Tensor:
    """The signed permutation ``R`` whose ``Rᵀ x`` rotates the ``size``
    rows of ``x`` by half: ``cat([-x[h:], x[:h]])``."""
    half = size // 2
    rotation = torch.zeros(size, size, dtype=dtype)
    rows = torch.arange(half)
    rotation[rows + half, rows] = -1
    rotation[rows, rows + half] = 1
    return rotation


def _rotate_by_matmul(graph, cat: Node, x: Node, rotation: Node) -> None:
    """Replace ``cat``, the rotate-half of K-major ``x`` across its
    partitions, by ``rotationᵀ x`` (``_rotation``)."""
    with graph.inserting_before(cat):
        matmul = graph.call_function(
            MATMUL, (x, rotation), {"transpose_output": True}
        )
    matmul.meta["dtype"] = cat.meta.get("dtype")
    cat.replace_all_uses_with(matmul)
    neg, lower = cat.args[0]
    upper = neg.args[0]
    for node in (cat, neg, upper, lower):
        if not node.users:
            graph.erase_node(node)


def _contraction_major(model: GraphModule, weight: Node) -> Node:
    """The weight ``[out, in]`` of a linear read ``[in, out]``: a constant
    through a view asking for it stored so (``constant_view``), a value that
    is a transpose already as what it transposes, any other through a
    permute."""
    read = constant_weight(weight)
    dims = last_two_swapped(len(weight.shape))
    if read is not None and read[0].target not in state_buffers(model):
        constant, shape, held = read
        name = f"{constant.name}_ck"
        dims = tuple(held[axis] for axis in dims)
        return constant_view(model, constant, shape, dims, name)
    if swaps_last_two_dims(weight):
        return weight.args[0]
    with model.graph.inserting_after(weight):
        turned = model.graph.call_function(
            aten.permute.default, (weight, list(dims))
        )
    turned.meta["dtype"] = weight.meta.get("dtype")
    propagate_shape(turned, model)
    return turned


def _write_matmul(gemm: Node, activation: Node, transposed: bool) -> None:
    """Make GEMM ``gemm``, its weight contraction-major already, the
    ``MATMUL`` it is, reading ``activation`` K-major, its result
    ``transposed`` or not."""
    bias = None
    if gemm.target in LINEARS:
        bias = get_arg_value(gemm, 2, "bias", None)
    out_dtype = gemm.kwargs.get("out_dtype")
    gemm.target = MATMUL
    gemm.args = (activation, gemm.args[1]) + (() if bias is None else (bias,))
    gemm.kwargs = {
        **({"transpose_output": True} if transposed else {}),
        **({} if out_dtype is None else {"out_dtype": out_dtype}),
    }


def write_tensor_ops(model: GraphModule, kmajor: bool) -> GraphModule:
    """Write each GEMM, attention and RMS norm over the partitions as the op
    of Trainium that runs it, and store the activations K-major wherever that
    transposes fewer blocks.

    TensorE contracts over the SBUF partitions, so a GEMM reads its activation
    and its weight with the contraction ahead: ``MATMUL``, ``[K, M]`` and
    ``[K, N]``.  A weight is stored so (``decide_stored_layouts``) or turned;
    for the activations this pass decides.  It splits the graph into islands
    -- the GEMM outputs and the layout-agnostic ops joined to them
    (elementwise ops, views, moves, ``expand``, ``slice``, ``cat``, RMS
    norms) -- and stores each island in one of three ways: as it is; K-major,
    its GEMM outputs' last two dims swapped; or as its GEMMs write it,
    unswapped.  The latter two are carried through its views and moves, which
    then move nothing.  It takes the way that transposes fewest 128 x 128
    blocks, in moves and where the island meets a reader that wants the other
    layout.  A GEMM writes its output in its island's orientation, ``[M, N]``,
    or ``[N, M]`` with
    ``transpose_output``.  So does every attention, ``trainium.sdpa``:
    TensorE contracts the head dim of ``Q Kᵀ`` over the partitions, so it
    reads its query and key K-major, ``[..., head_dim, tokens]``, and its
    value and mask as they are.  It writes a transposed output by transposing
    each output tile once, as many blocks as the relayout that output saves,
    so the plan counts neither.  A KV cache write (``index_write``) into a
    buffer only cache writes read keeps the buffer in its island's
    orientation: the buffer is relaid once, in place under its own name, and
    each step relays only what it writes, so a decode step's key cache is
    stored ``[..., head_dim, positions]`` for ``Q Kᵀ`` to read as it is.
    A buffer an earlier program of the set stored keeps that orientation
    (``meta[STATE_LAYOUTS]``), and the pass records there the orientation of
    each buffer it writes, for the programs after it.  Where a layout still
    changes, an ``aten.permute`` does it.  The graph
    computes the physical tensors, so it stays executable.

    Two ops reduce or move data across the partitions of a K-major tensor, and
    both run on TensorE: an RMS norm whose normalized dim lies on the
    partitions -- the hidden dim, or a head's -- becomes ``trainium.rms_norm``
    (a ones-matmul sums the squares), and RoPE's rotate-half
    -- ``cat([-x2, x1])`` of the two halves of the head dim -- becomes a
    ``matmul`` by a signed permutation.  An activation of a single row or
    column -- a matrix-vector product, an outer product -- has the same bytes
    either way and is only viewed K-major.

    Args:
        model: The graph, its GEMMs as PyTorch has them; rewritten in place.
        kmajor: False stores every island as it is.

    Returns:
        ``model``.

    Raises:
        NotImplementedError: A state buffer an earlier program stored in
            another order is read here other than through cache writes.
    """
    graph = model.graph
    gemms = [
        n
        for n in graph.nodes
        if n.target in GEMMS
        and min(a.value.ndim for a in n.args[:2]) > 1
        and not _has_single_element(n)
    ]
    for gemm in gemms:
        if gemm.target in LINEARS:
            gemm.update_arg(1, _contraction_major(model, gemm.args[1]))
    # Each GEMM was padded on its own: those reading one value padded alike
    # are to share its relayout.
    merged = deduplicate_nodes(model)
    gemms = [gemm for gemm in gemms if gemm not in merged]
    for op in [n for n in graph.nodes if n.target is SDPA or n in gemms]:
        _read_in_two_orders(model, op)
    shapes = {n: tuple(n.value.shape) for n in graph.nodes if _is_tensor(n)}
    # A set of nodes in the graph's order.
    kmajor_ops = dict.fromkeys(
        n
        for n in graph.nodes
        if n.target is SDPA or (n in gemms and min(shapes[n.args[0]][-2:]) > 1)
    )
    writes = _cache_writes(graph)
    islands = _islands(model, kmajor_ops, writes)
    members = {n: island for island in islands for n in island.nodes}

    # A cache write joins its buffer's island but not its source's, so the
    # buffers' islands are decided first, and every island prices each write
    # it takes part in by the layouts already decided, whether or not its
    # plan relays the write's source.
    decided: Dict[Node, Perm] = {}
    sources = {write: index_write(write)[3] for write in writes}
    # A buffer a program of the set lowered before stored keeps its layout;
    # the program's records name buffers this graph may not hold.
    attrs = {n.target for n in graph.nodes if n.op == "get_attr"}
    stored = {
        target: perm
        for target, perm in (model.meta.get(STATE_LAYOUTS) or {}).items()
        if target in attrs
    }
    cache_written = {index_write(write)[0].target for write in writes}
    for target, perm in stored.items():
        if target not in cache_written and perm != _identity(len(perm)):
            raise NotImplementedError(
                f"{target}: a state buffer an earlier program stored "
                f"{perm}, read here other than through cache writes"
            )
    for island in sorted(islands, key=lambda i: writes.isdisjoint(i.nodes)):
        plans = [_plan_row(island, kmajor_ops)]
        # The next program expects a buffer in one of the first two.
        holds_buffer = not writes.isdisjoint(island.nodes)
        for orient in (_swapped,) if holds_buffer else (_swapped, _identity):
            plans.append(
                _plan_carried(island, members, shapes, kmajor_ops, orient)
            )
        crossings = [
            (write, source, None, None)
            for write, source in sources.items()
            if island in (members.get(write), members.get(source))
        ]
        costs = [
            _cost(
                _resolve_writes(
                    relayouts + crossings, writes, decided | perms, shapes
                ),
                shapes,
            )
            for perms, relayouts in plans
        ]
        costs[0] += _moved_blocks(island, shapes)
        chosen = costs.index(min(costs)) if kmajor else 0
        kept = {
            stored[target]
            for write in writes.intersection(island.nodes)
            if (target := index_write(write)[0].target) in stored
        }
        if kept:
            chosen = int(_kept_kmajor(island, kept))
        island.carries = chosen > 0
        island.perms, island.relayouts = plans[chosen]
        if island.carries:
            decided |= island.perms
        logger.debug(
            f"island {island.nodes[0].name} ({len(island.nodes)} nodes): "
            f"as it is, K-major, as written: {costs}, takes {chosen}"
        )

    perms = {
        n: p
        for island in islands
        if island.carries
        for n, p in island.perms.items()
    }
    # For the programs of the set lowered after this one.
    model.meta[STATE_LAYOUTS] = {
        **stored,
        **{
            index_write(write)[0].target: perms.get(
                write, _identity(len(shapes[write]))
            )
            for write in writes
        },
    }
    # A rotate-half across the partitions of a carried island: the cat,
    # the tensor it rotates and the partitions' extent, read before the
    # rewrite restates them.
    rotations = [
        (n, x, shapes[x][_cat_dim(n) % len(shapes[x])])
        for n in perms
        if n.target is aten.cat.default
        and _on_partitions(_cat_dim(n), perms[n])
        and (x := _rotated_half(n)) is not None
    ]

    relayouts = [
        relayout
        for island in islands
        for relayout in _resolve_writes(island.relayouts, writes, perms, shapes)
    ]

    # One fed by a fixed op (softmax, the embedding) reads it transposed.
    for node in [n for n in graph.nodes if n in kmajor_ops]:
        for arg in _kmajor_operands(node):
            if arg not in members:
                rank = len(shapes[arg])
                relayouts.append((node, arg, _identity(rank), _swapped(rank)))

    # A single row or column has the same bytes in either order, so a GEMM
    # reads one through a view: of what it is stored as.
    single = {
        gemm: (gemm.args[0], shapes[gemm.args[0]])
        for gemm in gemms
        if gemm not in kmajor_ops
    }
    made = {}
    relaid_buffers = set()
    for consumer, arg, src, dst in relayouts:
        if consumer in writes and arg is consumer.args[0]:
            # A buffer is relaid in place, under its own name, once.
            if arg.target not in relaid_buffers:
                _relay_buffer(model, arg.target, src, dst)
                relaid_buffers.add(arg.target)
            continue
        if (arg, dst) not in made:
            made[(arg, dst)] = _insert_relayout(
                model, arg, src, dst, shapes[arg]
            )
        consumer.replace_input_with(arg, made[(arg, dst)])

    # A move in a carried island stores nothing new: its readers read the
    # physical tensor it moves.
    moved = {}
    for node in list(perms):
        if node.target in MOVE_OPS:
            moved[node] = node.args[0]
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)
        elif node not in kmajor_ops:
            _rewrite(model, node, perms[node], shapes)

    for node in kmajor_ops:
        if node.target is SDPA:
            transposed = perms.get(node) == _swapped(len(shapes[node]))
            node.target = TRN_SDPA
            node.kwargs = {**node.kwargs, "transpose_output": transposed}
    for gemm in gemms:
        activation = gemm.args[0]
        if gemm in single:
            arg, shape = single[gemm]
            wanted = [*shape[:-2], shape[-1], shape[-2]]
            stored_as = perms.get(arg, _identity(len(shape)))
            if [shape[axis] for axis in stored_as] == wanted:
                while arg in moved:
                    arg = moved[arg]
                activation = arg
            else:
                with graph.inserting_before(gemm):
                    activation = graph.call_function(
                        aten.reshape.default, (activation, wanted)
                    )
        transposed = perms.get(gemm) == _swapped(len(shapes[gemm]))
        _write_matmul(gemm, activation, transposed)

    # The tables go ahead of every op: ``rotations`` follows the islands,
    # not the graph, so a later cat's matmul may come first.
    first_op = next(n for n in graph.nodes if n.op != "placeholder")
    tables = {}
    for cat, x, size in rotations:
        while x in moved:
            x = moved[x]
        key = (size, cat.value.dtype)
        if key not in tables:
            with graph.inserting_before(first_op):
                tables[key] = create_getattr_from_value(
                    model, graph, "rotate_half", _rotation(*key)
                )
        _rotate_by_matmul(graph, cat, x, tables[key])

    for node in graph.nodes:
        if node.op in ("call_function", "get_attr"):
            propagate_shape(node, model)

    graph.lint()
    model.recompile()
    return model


def constant_weight(node: Node) -> Optional[Tuple[Node, tuple, tuple]]:
    """Which constant does ``node`` read, and in which form: ``(constant,
    shape, dims)``, the constant regrouped to ``shape`` and permuted by
    ``dims``.  ``node`` is the constant's ``get_attr`` itself, read as it
    is, or the end of a ``constant_view`` of it (``conv1d_as_conv2d``'s).
    ``None`` when ``node`` is neither."""
    if node.op == "get_attr":
        return node, tuple(node.shape), tuple(range(len(node.shape)))
    if STORED_AS not in node.meta:
        return None
    dims = tuple(node.args[1])
    source = node.args[0]
    if STORED_AS in source.meta:
        # The view's regrouping ``reshape``.
        return source.args[0], tuple(source.args[1]), dims
    return source, tuple(source.shape), dims


def _regrouped_constant(weight: Node) -> Optional[Node]:
    """The constant ``weight`` reads when it reads it in its stored order,
    only regrouped (``constant_weight`` with no permute), so any regrouping
    of ``weight`` is one of the constant; ``None`` otherwise."""
    read = constant_weight(weight)
    if read is None or read[2] != tuple(range(len(read[2]))):
        return None
    return read[0]


def _has_single_element(op: Node) -> bool:
    """Whether the input or the weight of a GEMM or a conv is one element:
    TensorE takes tiles only, so the op stays PyTorch's."""
    return min(operand.value.numel() for operand in op.args[:2]) == 1


def write_convs(model: GraphModule) -> GraphModule:
    """Write each dense conv as ``CONV2D``, whose weight is ``[in, kH, kW,
    out]``: read through a view of the constant (``constant_view``) that asks
    for it stored so, a tile of it lands with the input channels each tap
    contracts on the partitions, every tap's output channels beside them.  A
    depthwise conv keeps its op and weight: its taps run per channel.  So does
    a conv of a weight that the model computes, which the CPU runs.
    """
    graph = model.graph
    for conv in list(graph.nodes):
        if not is_conv2d(conv) or get_arg_value(conv, 6, "groups", 1) != 1:
            continue
        if _has_single_element(conv):
            continue
        if _pair(get_arg_value(conv, 5, "dilation", 1)) != (1, 1):
            logger.warning(f"{conv.name}: a dilated conv is not built")
            continue
        read = constant_weight(conv.args[1])
        if read is None:
            warn_of_host(conv, "its weight is no constant of the model")
            continue
        constant, shape, held = read
        weight = constant_view(
            model,
            constant,
            shape,
            tuple(held[axis] for axis in CONV_WEIGHT_DIMS),
            f"{constant.name}_ihwo",
        )
        out_dtype = conv.kwargs.get("out_dtype")
        conv.args = (
            conv.args[0],
            weight,
            get_arg_value(conv, 2, "bias", None),
            list(_pair(get_arg_value(conv, 3, "stride", 1))),
            list(_pair(get_arg_value(conv, 4, "padding", 0))),
        )
        conv.kwargs = {} if out_dtype is None else {"out_dtype": out_dtype}
        conv.target = CONV2D
        propagate_shape(conv, model)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return model


def warn_of_grouped_convs(model: GraphModule) -> GraphModule:
    """Warn of each grouped ``conv1d`` or ``conv2d`` that is not depthwise:
    one group per channel, as many output channels as input ones.  VectorE
    runs a depthwise conv (``hardware.is_depthwise``), the CPU any other
    grouped one."""
    for conv in model.graph.nodes:
        if conv.op != "call_function" or conv.target not in (
            aten.conv1d.default,
            aten.conv2d.default,
            quantized_ops.conv2d.default,
        ):
            continue
        groups = get_arg_value(conv, 6, "groups", 1)
        if groups == 1:
            continue
        # The channels are the input's dim ahead of its positions.
        channel_dim = -2 if conv.target is aten.conv1d.default else -3
        channels = conv.args[0].shape[channel_dim]
        if not groups == channels == conv.args[1].shape[0]:
            warn_of_host(conv, f"a conv of {groups} groups, not depthwise")
    return model


def conv1d_as_conv2d(model: GraphModule) -> GraphModule:
    """Restate each dense ``conv1d`` as the ``conv2d`` of one row it is, so
    TensorE runs it as a dense conv: its input and result viewed with a row
    dim of 1, its weight read ``[out, in, 1, kernel]`` through a view of the
    constant (``constant_view``).  A depthwise ``conv1d`` stays one: VectorE
    runs its taps (``hardware.is_depthwise``).  So does one of a weight that
    the model computes, which the CPU runs."""
    graph = model.graph
    for conv in list(graph.nodes):
        if conv.target is not aten.conv1d.default:
            continue
        if get_arg_value(conv, 6, "groups", 1) != 1:
            continue
        source, weight = conv.args[:2]
        constant = _regrouped_constant(weight)
        if constant is None:
            warn_of_host(conv, "its weight is no constant read as stored")
            continue
        shape = (*weight.shape[:2], 1, weight.shape[2])
        row_weight = constant_view(
            model,
            constant,
            shape,
            tuple(range(len(shape))),
            constant.name + "_row",
        )
        # A row of one: stride and dilation 1, no padding, along it.
        arguments = [
            [along, get_arg_value(conv, position, keyword, [default])[0]]
            for position, keyword, default, along in (
                (3, "stride", 1, 1),
                (4, "padding", 0, 0),
                (5, "dilation", 1, 1),
            )
        ]
        with graph.inserting_before(conv):
            row = graph.call_function(aten.unsqueeze.default, (source, 2))
            conv2d = graph.call_function(
                aten.conv2d.default,
                (
                    row,
                    row_weight,
                    get_arg_value(conv, 2, "bias", None),
                    *arguments,
                ),
            )
            result = graph.call_function(aten.squeeze.dim, (conv2d, 2))
        row.meta["dtype"] = source.meta.get("dtype")
        for node in (conv2d, result):
            node.meta["dtype"] = conv.meta.get("dtype")
        for node in (row, conv2d, result):
            propagate_shape(node, model)
        conv.replace_all_uses_with(result)
        graph.erase_node(conv)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return model


def patch_convs_as_gemms(model: GraphModule) -> GraphModule:
    """Restate each dense conv whose windows tile its input -- stride its
    kernel, no padding or dilation, its input rows and columns whole
    windows (a vision transformer's patch embedding) -- as the GEMM it is:
    its input regrouped ``[batch, positions, in * kH * kW]`` by a view, a
    permute and a view, which its load moves, then a ``linear`` by its
    weight read ``[out, in * kH * kW]`` through a view of the constant
    (``constant_view``), adding its bias, its result's channels moved
    first and viewed back as the conv's result.  One of a weight that the
    model computes stays a conv."""
    graph = model.graph
    for conv in list(graph.nodes):
        if conv.target is not aten.conv2d.default:
            continue
        kernel = tuple(conv.args[1].shape[2:])
        stride = _pair(get_arg_value(conv, 3, "stride", 1))
        padding = _pair(get_arg_value(conv, 4, "padding", 0))
        dilation = _pair(get_arg_value(conv, 5, "dilation", 1))
        batch, channels, height, width = conv.args[0].shape
        if (
            get_arg_value(conv, 6, "groups", 1) != 1
            or kernel == (1, 1)
            or stride != kernel
            or any(padding)
            or dilation != (1, 1)
            or height % kernel[0]
            or width % kernel[1]
        ):
            continue
        source, weight = conv.args[:2]
        constant = _regrouped_constant(weight)
        if constant is None:
            # ``write_convs`` tells.
            continue
        kernel_h, kernel_w = kernel
        rows, cols = height // kernel_h, width // kernel_w
        depth = channels * kernel_h * kernel_w
        stored = constant_view(
            model,
            constant,
            (weight.shape[0], depth),
            (0, 1),
            f"{constant.name}_patches",
        )
        dtype = source.meta.get("dtype")
        with graph.inserting_before(conv):
            windows = graph.call_function(
                aten.reshape.default,
                (source, [batch, channels, rows, kernel_h, cols, kernel_w]),
            )
            patches = graph.call_function(
                aten.permute.default, (windows, [0, 2, 4, 1, 3, 5])
            )
            columns = graph.call_function(
                aten.reshape.default, (patches, [batch, rows * cols, depth])
            )
            product = graph.call_function(
                quantized_ops.linear.default,
                (columns, stored, get_arg_value(conv, 2, "bias", None)),
            )
            channels_first = graph.call_function(
                aten.permute.default, (product, [0, 2, 1])
            )
            result = graph.call_function(
                aten.reshape.default, (channels_first, list(conv.shape))
            )
        moved = (windows, patches, columns)
        made = (product, channels_first, result)
        for node in moved:
            node.meta["dtype"] = dtype
        for node in made:
            node.meta["dtype"] = conv.meta.get("dtype")
        for node in moved + made:
            propagate_shape(node, model)
        conv.replace_all_uses_with(result)
        graph.erase_node(conv)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return model


def fold_kernel_rows(model: GraphModule) -> GraphModule:
    """Restate each dense conv whose kernel rows fit the partitions with its
    input channels (an image's stem: 3 channels, 7 rows) as the conv of one
    kernel row it is over its input folded along the kernel rows: TensorE
    then contracts each kernel column over every row and channel at once,
    a matmul per kernel column rather than per tap.

    The input is padded and, per kernel row ``a``, its rows ``a * dilation
    + oh * stride`` of every output row ``oh`` taken; stacked behind each
    channel, ``[batch, channels * kH, out rows, padded columns]``, they are
    the input of a conv of kernel ``(1, kW)``, stride ``(1, sW)`` and no
    padding by the weight read ``[out, in * kH, 1, kW]`` through a view of
    the constant (``constant_view``).  The fold is host work: the padded
    input through HBM once more, ``kH`` times its rows.

    A conv whose weight is no constant of the model keeps its kernel rows.
    """
    graph = model.graph
    for conv in list(graph.nodes):
        if conv.target is not aten.conv2d.default:
            continue
        source, weight = conv.args[:2]
        out_channels, channels, kernel_h, kernel_w = weight.shape
        constant = _regrouped_constant(weight)
        if (
            get_arg_value(conv, 6, "groups", 1) != 1
            or kernel_h == 1
            or channels * kernel_h > PARTITIONS
            or constant is None
        ):
            continue
        stride_h, stride_w = _pair(get_arg_value(conv, 3, "stride", 1))
        pad_h, pad_w = _pair(get_arg_value(conv, 4, "padding", 0))
        dilation_h, dilation_w = _pair(get_arg_value(conv, 5, "dilation", 1))
        out_rows = conv.shape[2]
        span = (out_rows - 1) * stride_h + 1
        folded_weight = constant_view(
            model,
            constant,
            (out_channels, channels * kernel_h, 1, kernel_w),
            (0, 1, 2, 3),
            constant.name + "_rows",
        )
        dtype = source.meta.get("dtype")
        made = []
        with graph.inserting_before(conv):
            padded = graph.call_function(
                aten.constant_pad_nd.default,
                (source, [pad_w, pad_w, pad_h, pad_h], 0.0),
            )
            made.append(padded)
            rows = []
            for a in range(kernel_h):
                start = a * dilation_h
                row = graph.call_function(
                    aten.slice.Tensor,
                    (padded, 2, start, start + span, stride_h),
                )
                lifted = graph.call_function(aten.unsqueeze.default, (row, 2))
                made += [row, lifted]
                rows.append(lifted)
            stacked = graph.call_function(aten.cat.default, (rows, 2))
            batch, _, _, width = source.shape
            folded = graph.call_function(
                aten.reshape.default,
                (
                    stacked,
                    [batch, channels * kernel_h, out_rows, width + 2 * pad_w],
                ),
            )
            made += [stacked, folded]
            restated = graph.call_function(
                aten.conv2d.default,
                (
                    folded,
                    folded_weight,
                    get_arg_value(conv, 2, "bias", None),
                    [1, stride_w],
                    [0, 0],
                    [1, dilation_w],
                ),
            )
        for node in made:
            node.meta["dtype"] = dtype
        restated.meta["dtype"] = conv.meta.get("dtype")
        for node in made + [restated]:
            propagate_shape(node, model)
        conv.replace_all_uses_with(restated)
        graph.erase_node(conv)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return model


def spatial_means_as_pools(model: GraphModule) -> GraphModule:
    """Restate each mean of a feature map ``[batch, channels, rows,
    columns]`` over its rows and columns as the global average pool it is
    (``adaptive_avg_pool2d`` to one position, viewed as the mean's shape),
    which a kernel computes with the map's channels on the partitions
    (``hardware.holds_channels_on_partitions``)."""
    graph = model.graph
    for mean in list(graph.nodes):
        if mean.target is not aten.mean.dim:
            continue
        source = mean.args[0]
        rank = len(source.shape)
        dims = get_arg_value(mean, 1, "dim", None)
        if (
            rank != 4
            or dims is None
            or sorted(d % rank for d in dims) != [2, 3]
            or mean.kwargs.get("dtype") is not None
        ):
            continue
        with graph.inserting_before(mean):
            pool = graph.call_function(
                aten.adaptive_avg_pool2d.default, (source, [1, 1])
            )
            result = graph.call_function(
                aten.reshape.default, (pool, list(mean.shape))
            )
        for node in (pool, result):
            node.meta["dtype"] = mean.meta.get("dtype")
            propagate_shape(node, model)
        mean.replace_all_uses_with(result)
        graph.erase_node(mean)
    graph.lint()
    model.recompile()
    return model


def _quantized_fill(
    model: GraphModule, quantize: Node, fill
) -> Optional[float]:
    """The value per-tensor quantize ``quantize`` makes of the number
    ``fill``, computed by the op itself; None for a quantize of more than
    one constant scale per tensor."""
    args = list(quantize.args) + [None] * (8 - len(quantize.args))
    if any(args[i] is not None for i in QUANTIZE_EXTRAS):
        return None
    scale, table = args[1], args[5]
    constants = []
    for arg in (scale, table):
        if arg is None:
            constants.append(None)
            continue
        if not isinstance(arg, Node) or arg.op != "get_attr":
            return None
        value = constant_value(model, arg)
        if isinstance(value, FakeTensor):
            return None
        constants.append(value)
    if constants[0].numel() != 1:
        return None
    source = quantize.args[0].value
    number = torch.full((1,), fill, dtype=source.dtype, device=source.device)
    made = QUANTIZE(number, constants[0], qmap=constants[1])
    return made.item()


def pads_after_quantizes(model: GraphModule) -> GraphModule:
    """Move a constant pad below each per-tensor quantize reading it:
    ``quantize(pad(x, v))`` becomes ``pad(quantize(x), quantize(v))``,
    exact, since a quantize treats each element alone.  The pad then ends
    its kernel's chain, which the writer builds as a fill and a window
    (nemotron-asr's FP8 subsampling: a width pad, then the depthwise
    conv's input quantize); a pad read elsewhere too is kept for those
    readers."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.target is not QUANTIZE:
            continue
        pad = node.args[0]
        if not isinstance(pad, Node) or pad.target is not PAD:
            continue
        fill = get_arg_value(pad, 2, "value", 0.0)
        made = _quantized_fill(model, node, fill)
        if made is None:
            continue
        node.replace_input_with(pad, pad.args[0])
        propagate_shape(node, model)
        with graph.inserting_after(node):
            moved = graph.call_function(PAD, (node, pad.args[1], made))
        node.replace_all_uses_with(moved, lambda user: user is not moved)
        moved.meta["dtype"] = node.meta.get("dtype")
        propagate_shape(moved, model)
        if not pad.users:
            graph.erase_node(pad)
    graph.lint()
    model.recompile()
    return model


def longest_row(node: Node, partition_bytes: int) -> int:
    """How many elements may one row of row op ``node`` -- a softmax or a
    reduction over the last dim, which holds its row whole on its
    partition -- take, of a partition's ``partition_bytes``?  As many as its
    tiles fit: a reduction's input in its slots (its result is one column); a
    softmax's input, its result and its float32 exponentials, each in its
    slots; a select's input and its float32 row with the values found
    replaced, each in its slots, and no more than ``max8`` reads
    (``SELECT_ROW_MAX``).  ``transform()`` asks it before any tile search,
    since cutting a row changes the graph the search sees."""
    row_bytes = node.args[0].value.dtype.itemsize
    if node.target in SOFTMAX_OPS:
        row_bytes += node.value.dtype.itemsize + FLOAT32.itemsize
    if node.target in SELECTS:
        row_bytes += FLOAT32.itemsize
    longest = partition_bytes // (ROW_SLOTS * row_bytes)
    return min(longest, SELECT_ROW_MAX) if node.target in SELECTS else longest


def _row_chunk(node: Node, cols: int, longest: int) -> int:
    """How many elements does each chunk of a row of ``cols`` elements take
    when row op ``node`` holds at most ``longest`` of them at once?  The
    largest divisor of ``cols`` up to ``longest``.

    Raises:
        NotImplementedError: The chunks are more than ``longest``, so a
            row of the chunks' results is too long as well.
    """
    chunk = next(d for d in range(longest, 0, -1) if cols % d == 0)
    if cols // chunk > longest:
        raise NotImplementedError(
            f"{node.name}: a row of {cols} elements, which no chunk of at "
            f"most {longest} elements cuts into at most {longest} chunks"
        )
    return chunk


def _spread_chunk(rows: int, cols: int, longest: int) -> Optional[int]:
    """How many elements does each chunk take when a reduction of ``rows``
    rows of ``cols`` elements, fewer than there are partitions, is spread
    over these?  The smallest divisor of ``cols`` with which no partition has
    two chunks; ``None`` if that is a whole row, or more than ``longest``, or
    if the rows are too short for it to pay (``SPREAD_ROW``)."""
    if cols < SPREAD_ROW:
        return None
    share = max(-(-rows * cols // PARTITIONS), SHORTEST_CHUNK)
    chunk = next((d for d in range(share, cols) if cols % d == 0), None)
    return chunk if chunk is not None and chunk <= longest else None


def _chunk_emitter(model: GraphModule, node: Node):
    """``emit(target, *args, **kwargs)``: a node inserted before ``node``,
    with ``node``'s meta but its own value."""

    def emit(target, *args, **kwargs):
        with model.graph.inserting_before(node):
            made = model.graph.call_function(target, args, kwargs)
        made.meta.update(
            {k: v for k, v in node.meta.items() if k not in ("val", "dtype")}
        )
        propagate_shape(made, model)
        return made

    return emit


def _reduce_in_chunks(node: Node, chunk: int, emit) -> Node:
    """Reduction ``node`` over the last dim of its input, each ``chunk``
    elements of a row reduced first, then the chunks' results: a mean of
    equal chunks is the mean of their means.  A sum or mean given a
    ``dtype`` converts its row to it first; one of a lower-precision float
    row runs in float32 and rounds its result once to its dtype, as
    torch's does."""
    source = node.args[0]
    *lead, cols = source.shape
    count = cols // chunk
    rows = emit(aten.reshape.default, source, [*lead, count, chunk])
    wanted = node.kwargs.get("dtype")
    if wanted is not None:
        # A sum or mean given a dtype converts its input to it first.
        rows = emit(aten._to_copy.default, rows, dtype=wanted)
    stored = rows.value.dtype
    if (
        node.target in SUMMING_REDUCTIONS
        and stored.is_floating_point
        and stored != FLOAT32
    ):
        rows = emit(aten._to_copy.default, rows, dtype=FLOAT32)
    partial = emit(node.target, rows, [-1], True)
    partial = emit(aten.reshape.default, partial, [*lead, count])
    result = emit(node.target, partial, [-1], keeps_dims(node))
    if result.value.dtype != node.value.dtype:
        result = emit(aten._to_copy.default, result, dtype=node.value.dtype)
    return result


def _softmax_in_chunks(node: Node, chunk: int, emit) -> Node:
    """Softmax or log-softmax ``node`` over the last dim of its input, each
    ``chunk`` elements of a row at once, in float32: one pass over the row
    takes each chunk's max ``m_c`` and sum of ``exp(x - m_c)`` ``l_c``
    (ScalarE's ``activation`` summing as it writes); the row's max is ``M =
    max m_c`` and its sum ``L = sum_c l_c exp(m_c - M)``; a second pass
    writes ``exp(x - M) / L``, or ``x - (M + log L)``.  A low-precision row
    is read as it is stored, each op taking it with a float32 operand
    widening it, as a cast to float32 would.

    Raises:
        NotImplementedError: A softmax of a half-precision input into
            float32 (``half_to_float``).
    """
    source = node.args[0]
    # ``softmax.int`` takes a dtype there, ``_log_softmax`` ``half_to_float``.
    if node.target is aten._log_softmax.default and node.args[2]:
        raise NotImplementedError(
            f"{node.name}: a softmax of a half-precision row into float32"
        )
    *lead, cols = source.shape
    count = cols // chunk
    dtype = node.value.dtype
    rows = emit(aten.reshape.default, source, [*lead, count, chunk])
    # A max is exact in any dtype.
    tops = emit(aten.amax.default, rows, [-1], True)
    if source.value.dtype != FLOAT32:
        tops = emit(aten._to_copy.default, tops, dtype=FLOAT32)
    # A chunk of -inf alone (a masked span) takes the least float32 as its
    # max, so its exponentials and its weight in the row's sum are 0, not
    # NaN.
    tops = emit(aten.clamp.default, tops, LEAST_FLOAT32)
    shifted = emit(aten.add.Tensor, rows, emit(aten.mul.Tensor, tops, -1.0))
    exps = emit(aten.exp.default, shifted)
    sums = emit(aten.sum.dim_IntList, exps, [-1], True)
    sums = emit(aten.reshape.default, sums, [*lead, count])
    tops = emit(aten.reshape.default, tops, [*lead, count])
    top = emit(aten.amax.default, tops, [-1], True)
    scales = emit(aten.exp.default, emit(aten.sub.Tensor, tops, top))
    total = emit(
        aten.sum.dim_IntList, emit(aten.mul.Tensor, sums, scales), [-1], True
    )
    if node.target is aten._log_softmax.default:
        shift = emit(aten.add.Tensor, top, emit(aten.log.default, total))
        result = emit(aten.sub.Tensor, source, shift)
    else:
        exps = emit(aten.exp.default, emit(aten.sub.Tensor, source, top))
        result = emit(aten.div.Tensor, exps, total)
    if dtype != FLOAT32:
        result = emit(aten._to_copy.default, result, dtype=dtype)
    return result


def _selects_largest_along_last(node: Node, rank: int) -> bool:
    """Whether select ``node`` takes the largest of each row along the last
    dim of its input of ``rank`` dims, a ``max`` keeping that dim."""
    if node.target is TOP_K:
        dim = get_arg_value(node, 2, "dim", -1)
        largest = get_arg_value(node, 3, "largest", True)
        return largest and dim % rank == rank - 1
    dim = get_arg_value(node, 1, "dim")
    return get_arg_value(node, 2, "keepdim", False) and dim % rank == rank - 1


def _select_in_chunks(model: GraphModule, node: Node, chunk: int, emit):
    """Select ``node`` -- the ``k`` largest of each row of its input along
    the last dim (a ``topk``, or a ``max`` keeping the dim, ``k`` 1) -- of
    its row cut into chunks of ``chunk`` elements: each chunk's largest,
    ``k`` and at least ``SELECTED_PER_CHUNK`` (``max8`` finds 8 a round
    anyway), their positions moved by the chunk's first, then the ``k``
    largest of the chunks' winners.  The winners lie a chunk to a row; at
    least two a chunk make their regrouping into one row merge two dims,
    which the kernel graph cannot fold into the select as a select along
    another dim.  Each final value's position is picked from the winners'
    by a one-hot sum in float32, exact for a row of at most
    ``EXACT_FLOAT32`` elements: ``sum_j (pick == j) * position_j``.

    Returns:
        ``(values, positions)``, nodes standing for the select's results.

    Raises:
        NotImplementedError: A chunk holds fewer than ``k`` elements, the
            chunks' winners make a row longer than a chunk, or the row is
            longer than float32 counts its positions exactly.
    """
    source = node.args[0]
    *lead, cols = source.shape
    count = cols // chunk
    k = node.args[1] if node.target is TOP_K else 1
    kept = max(k, SELECTED_PER_CHUNK)
    if kept > chunk or count * kept > chunk:
        raise NotImplementedError(
            f"{node.name}: a select of {k} of {cols} elements, whose chunks "
            f"of {chunk} or their {count * kept} winners no select holds"
        )
    if cols > EXACT_FLOAT32:
        raise NotImplementedError(
            f"{node.name}: a select along a row of {cols} elements, whose "
            "positions float32 does not hold exactly"
        )

    def select(value):
        if node.target is TOP_K:
            return emit(TOP_K, value, k, -1)
        return emit(aten.max.dim, value, -1, True)

    rows = emit(aten.reshape.default, source, [*lead, count, chunk])
    found = emit(TOP_K, rows, kept, -1)
    values = emit(operator.getitem, found, 0)
    positions = emit(operator.getitem, found, 1)
    graph = model.graph
    with graph.inserting_before(node):
        starts = create_getattr_from_value(
            model,
            graph,
            f"{node.name}_chunk_starts",
            (torch.arange(count) * chunk).view(count, 1),
        )
        levels = create_getattr_from_value(
            model,
            graph,
            f"{node.name}_winner_levels",
            torch.arange(count * kept, dtype=FLOAT32),
        )
    for constant in (starts, levels):
        propagate_shape(constant, model)
    positions = emit(aten.add.Tensor, positions, starts)
    values = emit(aten.reshape.default, values, [*lead, count * kept])
    positions = emit(aten.reshape.default, positions, [*lead, count * kept])
    final = select(values)
    picked = emit(operator.getitem, final, 1)
    picked = emit(aten._to_copy.default, picked, dtype=FLOAT32)
    hits = emit(
        aten.eq.Tensor, emit(aten.unsqueeze.default, picked, -1), levels
    )
    hits = emit(aten._to_copy.default, hits, dtype=FLOAT32)
    winners = emit(aten._to_copy.default, positions, dtype=FLOAT32)
    weighted = emit(
        aten.mul.Tensor, hits, emit(aten.unsqueeze.default, winners, -2)
    )
    chosen = emit(aten.sum.dim_IntList, weighted, [-1])
    chosen = emit(aten._to_copy.default, chosen, dtype=torch.int64)
    return emit(operator.getitem, final, 0), chosen


EXTREMES = (aten.amax.default, aten.amin.default, aten.any.dim)


def swap_long_columns(model: GraphModule, partition_bytes: int) -> None:
    """Restate each ``amax``, ``amin`` and ``any`` over dims ahead of the last
    one as one along the last dim, if these dims and the last one are more than
    a partition of ``partition_bytes`` holds (``longest_row``): ``amax(x, 0)``
    of ``[4096, 197]`` is ``amax(x.t(), -1)``.  A sum stays, since TensorE adds
    up any number of rows."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.target not in EXTREMES:
            continue
        source = node.args[0]
        shape = list(source.shape)
        folded = reduced_dims(node, len(shape))
        kept = [dim for dim in range(len(shape)) if dim not in folded]
        elements = math.prod(shape[dim] for dim in folded)
        if (
            not kept
            or kept[-1] != len(shape) - 1
            or elements * shape[-1] <= longest_row(node, partition_bytes)
        ):
            continue
        emit = _chunk_emitter(model, node)
        rows = emit(aten.permute.default, source, kept + list(folded))
        sizes = [shape[dim] for dim in kept] + [elements]
        rows = emit(aten.reshape.default, rows, sizes)
        rows.meta["dtype"] = source.meta.get("dtype")
        takes_one = node.target is aten.any.dim
        made = emit(node.target, rows, -1 if takes_one else [-1])
        result = emit(aten.reshape.default, made, list(node.shape))
        for own_node in (made, result):
            own_node.meta["dtype"] = node.meta.get("dtype")
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def gather_large_members_by_row(
    model: GraphModule, partition_bytes: int
) -> None:
    """Write each pick of members of a stack that no partition holds as a gather
    of their rows: member ``m`` of ``[E, R, C]`` is ``R`` rows, from ``m * R``
    on, of ``[E * R, C]``.  Few long rows are cut, so that each partition gets a
    part (``_spread_chunk``)."""
    graph = model.graph
    for node in graph.find_nodes(op="call_function", target=aten.index.Tensor):
        source, positions = node.args[:2]
        if len(positions) != 1 or positions[0].value.dim() != 1:
            continue
        members, elements = len(source.value), source.value[0].numel()
        longest = partition_bytes // (ROW_SLOTS * source.value.element_size())
        if elements <= longest:
            continue
        cols = source.shape[-1]
        cols = _spread_chunk(elements // cols, cols, longest) or cols
        if cols > longest:
            continue
        rows = elements // cols
        emit = _chunk_emitter(model, node)
        place = positions[0]
        with graph.inserting_before(node):
            numbers = create_getattr_from_value(
                model, graph, f"{node.name}_rows", torch.arange(rows)
            )
        set_node_value(numbers, torch.arange(rows))
        # One counted from the end too.
        place = emit(aten.remainder.Scalar, place, members)
        start = emit(aten.mul.Scalar, place, rows)
        start = emit(aten.unsqueeze.default, start, 1)
        places = emit(aten.add.Tensor, start, numbers)
        places = emit(aten.reshape.default, places, [-1])
        table = emit(aten.reshape.default, source, [members * rows, cols])
        gathered = emit(aten.index.Tensor, table, [places])
        result = emit(aten.reshape.default, gathered, list(node.shape))
        for made in (table, gathered, result):
            made.meta["dtype"] = source.meta.get("dtype")
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def pad_undivided_gathers(model: GraphModule, partition_bytes: int) -> None:
    """Pad the positions of each gather of rows that would have a row or a few
    in a step: the rows are more than the partitions hold, and no part of them
    from one a partition on divides their number, as for 3,463, a prime.  The
    first row is gathered again up to whole ``PARTITIONS``, and cropped."""
    graph = model.graph
    for node in graph.find_nodes(op="call_function", target=aten.index.Tensor):
        source, positions = node.args[:2]
        if len(positions) != 1 or positions[0].value.dim() != 1:
            continue
        count, *row = node.shape
        row_bytes = math.prod(row) * source.value.dtype.itemsize
        held = PARTITIONS * (partition_bytes // (ROW_SLOTS * row_bytes))
        if count <= held:
            continue
        if any(count % rows == 0 for rows in range(PARTITIONS, held + 1)):
            continue
        emit = _chunk_emitter(model, node)
        padding = [0, -count % PARTITIONS]
        padded = emit(aten.constant_pad_nd.default, positions[0], padding, 0)
        result = emit(aten.index.Tensor, source, [padded])
        result.meta["dtype"] = node.meta.get("dtype")
        result = emit(aten.slice.Tensor, result, 0, 0, count)
        result.meta["dtype"] = node.meta.get("dtype")
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def pad_undivided_softmaxes(model: GraphModule, partition_bytes: int) -> None:
    """Pad each row of a softmax that ``split_long_rows`` could cut into chunks
    of a few elements only, as its length has no other divisors: 51,866, the
    vocabulary of Whisper, is twice a prime.  Up to whole ``PARTITIONS`` it
    gets the least number, whose share is zero, and the result is cropped."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.target not in SOFTMAX_OPS:
            continue
        source, dim = node.args[0], node.args[1]
        rank, cols = source.value.dim(), source.shape[-1]
        longest = longest_row(node, partition_bytes)
        if dim % rank != rank - 1 or cols <= longest:
            continue
        if any(cols % chunk == 0 for chunk in range(PARTITIONS, longest + 1)):
            continue
        emit = _chunk_emitter(model, node)
        padding = [0, -cols % PARTITIONS]
        padded = emit(aten.constant_pad_nd.default, source, padding, -math.inf)
        result = emit(node.target, padded, *node.args[1:], **node.kwargs)
        result = emit(aten.slice.Tensor, result, rank - 1, 0, cols)
        result.meta["dtype"] = node.meta.get("dtype")
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def split_long_rows(model: GraphModule, partition_bytes: int) -> GraphModule:
    """Restate each reduction over the last dim (a sum, mean, max or min,
    ``CHUNKED_REDUCTIONS``) and each softmax or log-softmax whose rows are
    longer than a partition of ``partition_bytes`` holds (``longest_row``)
    -- a language model's loss over its vocabulary -- over its rows cut
    into equal chunks of at most that many (``_row_chunk``), and a reduction
    of few rows over chunks for all partitions (``_spread_chunk``): it
    reduces each chunk, then the chunks' results (``_reduce_in_chunks``);
    a softmax reads its row twice and writes it once
    (``_softmax_in_chunks``); a select of the largest along the last dim
    selects in each chunk, then among the chunks' winners
    (``_select_in_chunks``).  A row op holds its row whole on its
    partition, which a longer row outgrows."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.op != "call_function" or not _is_tensor(node.args[0]):
            continue
        if node.target in SOFTMAX_OPS:
            rewrite = _softmax_in_chunks
        elif node.target in CHUNKED_REDUCTIONS:
            rewrite = _reduce_in_chunks
        elif node.target in SELECTS:
            rewrite = functools.partial(_select_in_chunks, model)
        else:
            continue
        shape = tuple(node.args[0].shape)
        rank = len(shape)
        longest = longest_row(node, partition_bytes)
        if not shape:
            continue
        chunk = None
        if node.target in CHUNKED_REDUCTIONS:
            chunk = _spread_chunk(math.prod(shape[:-1]), shape[-1], longest)
        if chunk is None and shape[-1] <= longest:
            continue
        if node.target in SOFTMAX_OPS:
            last = node.args[1] % rank == rank - 1
        elif node.target in SELECTS:
            last = _selects_largest_along_last(node, rank)
        else:
            last = reduced_dims(node, rank) == [rank - 1]
        if not last:
            continue
        try:
            chunk = chunk or _row_chunk(node, shape[-1], longest)
            result = rewrite(node, chunk, _chunk_emitter(model, node))
        except NotImplementedError as why:
            # Fusion finds no plan for it, and says that the CPU runs it.
            logger.info(why)
            continue
        if isinstance(result, tuple):
            for user in list(node.users):
                user.replace_all_uses_with(result[user.args[1]])
                graph.erase_node(user)
            graph.erase_node(node)
            continue
        result.meta["dtype"] = node.meta.get("dtype")
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()
    return model


def split_large_group_norms(model: GraphModule, partition_bytes: int) -> None:
    """Restate each group norm that no tile holds as reductions and a scale
    and shift of each channel.  Its kernel has a channel on each partition,
    so a group of more channels than there are does not fit, nor one whose
    positions are longer than a partition of ``partition_bytes`` holds
    (``longest_row``)."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.target is not aten.group_norm.default:
            continue
        source, groups = node.args[:2]
        batch, channels, *positions = source.shape
        if channels // groups <= PARTITIONS and math.prod(
            positions
        ) <= longest_row(node, partition_bytes):
            continue
        result = _group_norm_by_reductions(node, _chunk_emitter(model, node))
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def _group_norm_by_reductions(node: Node, emit) -> Node:
    """Group norm ``node`` in float32, rounded once to its dtype: the mean
    and the mean of the squares of each group, then each channel less its
    group's mean, by the inverse root of the variance."""
    source, groups = node.args[:2]
    weight, bias = (
        get_arg_value(node, n, name) for n, name in ((2, "weight"), (3, "bias"))
    )
    eps = get_arg_value(node, 4, "eps", 1e-5)
    batch, channels, *positions = source.shape
    ones = [1] * len(positions)

    def of_channels(value):
        """One value a group as one a channel."""
        value = emit(aten.reshape.default, value, [batch, groups, 1])
        value = emit(
            aten.expand.default, value, [batch, groups, channels // groups]
        )
        return emit(aten.reshape.default, value, [batch, channels, *ones])

    wide = emit(aten._to_copy.default, source, dtype=FLOAT32)
    rows = emit(aten.reshape.default, wide, [batch, groups, -1])
    mean = emit(aten.mean.dim, rows, [-1], True)
    squares = emit(aten.mul.Tensor, rows, rows)
    squares = emit(aten.mean.dim, squares, [-1], True)
    variance = emit(aten.sub.Tensor, squares, emit(aten.mul.Tensor, mean, mean))
    # Rounded, that of equal values can lie below zero.
    variance = emit(aten.clamp.default, variance, 0)
    scale = emit(aten.rsqrt.default, emit(aten.add.Scalar, variance, eps))
    result = emit(aten.sub.Tensor, wide, of_channels(mean))
    result = emit(aten.mul.Tensor, result, of_channels(scale))
    for target, value in (aten.mul.Tensor, weight), (aten.add.Tensor, bias):
        if value is not None:
            value = emit(aten.reshape.default, value, [1, channels, *ones])
            result = emit(target, result, value)
    result = emit(aten._to_copy.default, result, dtype=node.value.dtype)
    result.meta["dtype"] = node.meta.get("dtype")
    return result


def name_folded_dims(model: GraphModule) -> None:
    """Restate each reduction of every element (``x.mean()``) as the one
    that names all dims."""
    graph = model.graph
    for node in list(graph.nodes):
        named = REDUCTIONS_OF_ALL.get(node.target, node.target)
        if (
            named not in CHUNKED_REDUCTIONS
            or not node.args[0].shape
            or named is node.target
            and get_arg_value(node, 1, "dim", None)
        ):
            continue
        dims = list(range(len(node.args[0].shape)))
        kwargs = {k: v for k, v in node.kwargs.items() if k != "dim"}
        with graph.inserting_before(node):
            result = graph.call_function(
                named, (node.args[0], dims, *node.args[2:]), kwargs
            )
            result.meta.update(node.meta)
            propagate_shape(result, model)
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def keep_reduced_dims(model: GraphModule) -> GraphModule:
    """Restate each reduction that drops the dims it reduces (a sum, mean,
    max, min, product or ``any`` with ``keepdim`` false) as the one keeping
    them, at size 1, viewed as the result without them: VectorE writes one
    value per row of its operand, so the kept dims lay the result out as it
    is computed, and the view moves no element in HBM."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is SDPA:
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is None or op_name(node) not in REDUCTION_OP_NAMES:
            continue
        names = [a.name for a in schema.arguments]
        if "keepdim" not in names or "dim" not in names or keeps_dims(node):
            continue
        dims = get_arg_value(node, names.index("dim"), "dim", None)
        if dims is None or dims == []:
            continue
        args, kwargs = list(node.args), dict(node.kwargs)
        position = names.index("keepdim")
        if position < len(args):
            args[position] = True
        else:
            kwargs["keepdim"] = True
        shape = list(node.value.shape)
        with graph.inserting_before(node):
            kept = graph.call_function(node.target, tuple(args), kwargs)
            kept.meta.update(node.meta)
            propagate_shape(kept, model)
            view = graph.call_function(aten.view.default, (kept, shape))
            view.meta.update(node.meta)
            propagate_shape(view, model)
        node.replace_all_uses_with(view)
        graph.erase_node(node)
    graph.lint()
    model.recompile()
    return model


def join_folded_dims(model: GraphModule) -> GraphModule:
    """Restate each reduction over dims that no kernel folds as they lie as
    one over a single dim: these joined, right ahead of the last dim, or in
    its place if it is one of them.  A kernel folds the last dim, the last
    two if one is ahead of them, or the one ahead of the last; ``amax(x, 0)``
    of ``[3, 197, 512]`` is one over dim 1 of ``[197, 3, 512]``, which its
    load permutes."""
    graph = model.graph
    for node in list(graph.nodes):
        if (
            node.op != "call_function"
            or node.target is SDPA
            or op_name(node) not in REDUCTION_OP_NAMES
            or not keeps_dims(node)
        ):
            continue
        source = node.args[0]
        shape = list(source.shape)
        folded = reduced_dims(node, len(shape))
        long = [dim for dim, size in enumerate(shape) if size > 1]
        own = [dim for dim in long if dim in folded]
        is_last = own == long[-len(own) :]
        if (
            not own
            or own == long[-2:-1]
            or is_last
            and (len(own) == 1 or len(own) == 2 < len(long))
        ):
            continue
        last = [dim for dim in long[-1:] if dim not in own]
        lead = [d for d in range(len(shape)) if d not in own + last]
        emit = _chunk_emitter(model, node)
        rows = emit(aten.permute.default, source, lead + own + last)
        sizes = [shape[dim] for dim in lead]
        sizes.append(math.prod(shape[dim] for dim in own))
        sizes += [shape[dim] for dim in last]
        rows = emit(aten.reshape.default, rows, sizes)
        rows.meta["dtype"] = source.meta.get("dtype")
        dim = len(lead)
        takes_one = isinstance(get_arg_value(node, 1, "dim"), int)
        others = {
            name: value
            for name, value in node.kwargs.items()
            if name not in ("dim", "keepdim")
        }
        made = emit(
            node.target, rows, dim if takes_one else [dim], True, **others
        )
        result = emit(aten.reshape.default, made, list(node.shape))
        for own_node in (made, result):
            own_node.meta["dtype"] = node.meta.get("dtype")
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()
    return model


def float64_as_float32(model: GraphModule) -> None:
    """Store every float64 constant of ``model`` as float32: no Trainium
    engine holds float64, so the values the graph computes from one (a
    timestep embedding's frequencies times a time) run in float32, each
    constant rounded once to float32.  Every read of one constant takes its
    one copy, and the ops after it take their new dtypes.

    Raises:
        NotImplementedError: A float64 buffer holds state
            (``state_buffers``), which a compile-time copy would cut off
            from its writes.
    """
    graph = model.graph
    state = state_buffers(model)
    copies = {}
    for node in list(graph.nodes):
        value = getattr(node, "value", None)
        if node.op != "get_attr" or not isinstance(value, torch.Tensor):
            continue
        if value.dtype != torch.float64:
            continue
        if node.target in state:
            raise NotImplementedError(
                f"{node.target}: float64 state, which no Trainium engine "
                "holds"
            )
        if node.target not in copies:
            narrow = constant_value(model, node).to(torch.float32)
            with graph.inserting_before(node):
                new = create_getattr_from_value(
                    model, graph, f"{node.name}_float32", narrow
                )
            set_node_value(new, narrow)
            new.meta["dtype"] = node.meta.get("dtype")
            copies[node.target] = new
        node.replace_all_uses_with(copies[node.target])
        graph.erase_node(node)
    if not copies:
        return
    for node in graph.nodes:
        if node.op == "call_function":
            propagate_shape(node, model)
    graph.lint()
    model.recompile()


def bound_attention_masks(model: GraphModule) -> None:
    """Raise what an attention's mask adds to the lowest number that stays
    finite, in place.  The kernel adds the mask ahead of the scale, so
    divided by it, in float32: minus infinity in a row whose keys are all
    masked would give NaN, where the row has equal probabilities."""
    graph, state, bounded = model.graph, state_buffers(model), {}
    for node in graph.find_nodes(op="call_function", target=SDPA):
        mask = get_arg_value(node, 3, "attn_mask", None)
        if mask is None or not mask.value.is_floating_point():
            continue
        width = node.args[0].value.shape[-1]
        scale = get_arg_value(node, 6, "scale", None) or width**-0.5
        lowest = torch.finfo(torch.bfloat16).min * min(scale, 1.0)
        is_constant = mask.op == "get_attr" and mask.target not in state
        value = constant_value(model, mask) if is_constant else None
        if is_constant and value.numel() and value.min() >= lowest:
            continue
        if (mask, lowest) not in bounded:
            with graph.inserting_after(mask):
                if is_constant:
                    made = create_getattr_from_value(
                        model,
                        graph,
                        f"{mask.name}_bounded",
                        value.clamp(min=lowest),
                    )
                else:
                    made = graph.call_function(
                        aten.clamp.default, (mask, lowest)
                    )
            propagate_shape(made, model)
            made.meta["dtype"] = mask.meta.get("dtype")
            bounded[mask, lowest] = made
        node.replace_input_with(mask, bounded[mask, lowest])
    if bounded:
        graph.eliminate_dead_code()
        graph.lint()
        model.recompile()


def _group_swap(dims: Perm) -> Optional[Tuple[int, int, int]]:
    """``(lead, cut, rank)`` when permute ``dims`` keeps its first ``lead``
    dims and swaps the two groups of source dims ``lead:cut`` and
    ``cut:rank``, each kept in order, its innermost dim moving: the swap of
    the last two dims of the source regrouped to ``[..., A, B]``.  None for
    any other permute and for one that is that swap already."""
    rank = len(dims)
    lead = 0
    while lead < rank and dims[lead] == lead:
        lead += 1
    rest = dims[lead:]
    if len(rest) < 2:
        return None
    cut = rest[0]
    expected = list(range(cut, rank)) + list(range(lead, cut))
    if list(rest) != expected or cut == lead:
        return None
    if rank - lead == 2:
        return None
    return lead, cut, rank


def permutes_as_swaps(model: GraphModule) -> GraphModule:
    """Restate each permute that swaps two groups of dims and moves the
    innermost one (a feature map's ``(0, 2, 3, 1)`` to channels-last, or
    back) as a regrouping view, a swap of the last two dims and a view
    to its shape: the swap is the relayout TensorE runs in a kernel
    (``plan.base``), where the permute as written moves more than two dims
    of a tile and stays a host statement."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.target is not aten.permute.default or STORED_AS in node.meta:
            # A constant's view asking for its stored form is the layout
            # decision's (``decide_stored_layouts``), not a relayout.
            continue
        dims = tuple(d % len(node.args[1]) for d in node.args[1])
        swap = _group_swap(dims)
        if swap is None:
            continue
        lead, cut, rank = swap
        source = node.args[0]
        shape = list(source.value.shape)
        grouped = shape[:lead] + [
            math.prod(shape[lead:cut]),
            math.prod(shape[cut:rank]),
        ]
        with graph.inserting_before(node):
            regrouped = graph.call_function(
                aten.reshape.default, (source, grouped)
            )
            propagate_shape(regrouped, model)
            swapped = graph.call_function(
                aten.permute.default, (regrouped, _swapped(len(grouped)))
            )
            propagate_shape(swapped, model)
            view = graph.call_function(
                aten.reshape.default, (swapped, list(node.value.shape))
            )
            propagate_shape(view, model)
        for new in (regrouped, swapped, view):
            new.meta["dtype"] = node.meta.get("dtype")
        node.replace_all_uses_with(view)
        graph.erase_node(node)
    graph.lint()
    model.recompile()
    return model


def _last_dim(node: Node, dim) -> bool:
    """Whether ``dim`` of ``node``'s value is its last."""
    rank = node.value.dim()
    return isinstance(dim, int) and dim % rank == rank - 1


def _softmax_of_cat(cat: Node):
    """``(softmax, slices)`` when ``cat`` joins two pieces along the last
    dim, the second one column wide, a softmax over that dim reads it (or
    ``cat - amax(cat)``), and the softmax is read only through slices
    keeping the first piece's columns; else None (``fold_softmax_cats``)."""
    pieces, dim = cat.args[0], _cat_dim(cat)
    if len(pieces) != 2 or not _last_dim(cat, dim):
        return None
    if pieces[1].value.shape[-1] != 1:
        return None
    users = list(cat.users)
    softmax = users[0] if len(users) == 1 else None
    if len(users) == 2:
        amax = next((u for u in users if u.target is aten.amax.default), None)
        sub = next((u for u in users if u.target is aten.sub.Tensor), None)
        if (
            amax is None
            or sub is None
            or sub.args != (cat, amax)
            or list(amax.args[1]) not in ([-1], [cat.value.dim() - 1])
            or not (len(amax.args) > 2 and amax.args[2])
            or len(sub.users) != 1
        ):
            return None
        softmax = next(iter(sub.users))
    if softmax is None or softmax.target is not aten.softmax.int:
        return None
    # The dtype of its result must be the input's.
    dtype = get_arg_value(softmax, 2, "dtype", None)
    if dtype not in (None, softmax.args[0].value.dtype):
        return None
    if not _last_dim(softmax, softmax.args[1]):
        return None
    width, total = pieces[0].value.shape[-1], cat.value.shape[-1]
    slices = list(softmax.users)
    for read in slices:
        if read.target is not aten.slice.Tensor:
            return None
        start, end = (list(read.args[2:4]) + [0, total])[:2]
        end = end + total if end < 0 else min(end, total)
        if (
            not _last_dim(softmax, read.args[1])
            or (start, end) != (0, width)
            or (len(read.args) > 4 and read.args[4] != 1)
        ):
            return None
    return softmax, slices


def fold_softmax_cats(model: GraphModule) -> GraphModule:
    """Restate a softmax over ``cat([x, y])`` along its last dim, ``y`` one
    column, read back only on ``x``'s columns (gpt-oss's attention sinks:
    one more logit per row, dropped after the softmax), without the cat:
    with ``m`` the larger of ``y`` and the row's maximum of ``x``, the
    result is ``exp(x - m)`` over the row's sum of ``exp(x - m)`` plus
    ``exp(y - m)``.  A cat is no Trainium kernel's op, so the cat stayed a
    host statement copying every score; the restated ops are row ops and
    elementwise ops one kernel runs."""
    graph = model.graph

    def call(target, *args):
        node = graph.call_function(target, args)
        propagate_shape(node, model)
        return node

    for cat in list(graph.nodes):
        if cat.target is not aten.cat.default:
            continue
        found = _softmax_of_cat(cat)
        if found is None:
            continue
        softmax, slices = found
        x, y = cat.args[0]
        with graph.inserting_before(softmax):
            # With a = max(x) and d = y - a along the rows, the larger
            # maximum is a + relu(d): x - m = (x - a) - relu(d) and
            # y - m = d - relu(d), each operand read once.
            peak = call(aten.amax.default, x, [-1], True)
            gap = call(aten.sub.Tensor, y, peak)
            lift = call(aten.relu.default, gap)
            numerator = call(
                aten.exp.default,
                call(aten.sub.Tensor, call(aten.sub.Tensor, x, peak), lift),
            )
            extra = call(aten.exp.default, call(aten.sub.Tensor, gap, lift))
            total = call(
                aten.add.Tensor,
                call(aten.sum.dim_IntList, numerator, [-1], True),
                extra,
            )
            result = call(aten.div.Tensor, numerator, total)
        for read in slices:
            read.replace_all_uses_with(result)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return model


def _cat_pieces(node: Node) -> Optional[List[Node]]:
    """The pieces ``node`` joins along its last dim, in order: a ``cat``'s,
    or the values a chain of ``slice_scatter``s writes over the whole last
    dim of a base it then fully overwrites (HF's ``new_empty`` filled part
    by part); None for any other node."""
    width = node.value.shape[-1]
    if node.target is aten.cat.default:
        dim = _cat_dim(node)
        return list(node.args[0]) if _last_dim(node, dim) else None
    spans = []
    while node.target is aten.slice_scatter.default:
        base, piece, dim, start, end = (list(node.args) + [0, 0, None])[:5]
        step = node.args[5] if len(node.args) > 5 else 1
        if not _last_dim(base, dim) or step != 1:
            return None
        end = width if end is None or end > width else end
        if end - start != piece.value.shape[-1]:
            return None
        spans.append((start, end, piece))
        node = base
    spans.sort(key=lambda span: span[0])
    if not spans or spans[0][0] != 0 or spans[-1][1] != width:
        return None
    if any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
        return None
    return [piece for _, _, piece in spans]


def _unpadded_contraction(activation: Node, weight: Node):
    """A matmul's operands without the zero padding of their contraction
    that ``pad_matrix_op_dimensions`` added (the activation's last dim and
    the weight's second-last, padded alike at their ends); the operands as
    they are when not padded so."""
    pad = aten.constant_pad_nd.default
    if activation.target is not pad or weight.target is not pad:
        return activation, weight
    a_pad, w_pad = list(activation.args[1]), list(weight.args[1])
    fills = [n.args[2] if len(n.args) > 2 else 0 for n in (activation, weight)]
    if (
        len(a_pad) != 2
        or a_pad[0] != 0
        or w_pad != [0, 0, 0, a_pad[1]]
        or any(fill != 0 for fill in fills)
    ):
        return activation, weight
    return activation.args[0], weight.args[0]


def _piece_product(call, window, piece, rank):
    """``window @ pieceᵀ`` (``split_matmuls_over_cats``); a 4-d piece
    expanded from one head, read by a window of one row per head, as one
    matmul of the heads' rows by the piece: ``[b, h, 1, k] @ [b, 1, k, n]``
    computed as ``[b, 1, h, k] @ [b, 1, k, n]``."""
    shared = (
        rank == 4
        and piece.target is aten.expand.default
        and piece.args[0].value.shape[1] == 1
        and window.value.shape[2] == 1
    )
    if not shared:
        turned = call(aten.permute.default, piece, last_two_swapped(rank))
        return call(aten.matmul.default, window, turned)
    batch, heads, _, depth = window.value.shape
    rows = call(aten.reshape.default, window, [batch, 1, heads, depth])
    source = piece.args[0]
    turned = call(aten.permute.default, source, last_two_swapped(rank))
    product = call(aten.matmul.default, rows, turned)
    return call(
        aten.reshape.default,
        product,
        [batch, heads, 1, product.value.shape[-1]],
    )


def split_matmuls_over_cats(model: GraphModule) -> GraphModule:
    """Restate a matmul of one row per head (a decode step's query) whose
    weight is the transpose of pieces joined along the contraction
    (``_cat_pieces``: MLA's key, its no-rotary part and its shared rotary
    part) as the sum of one matmul per piece, each reading the
    activation's window of the piece's contraction (the contraction's
    padding to the PE array dropped: each piece is padded by its own
    load).  A piece shared by every head (an ``expand`` of one head) is one
    matmul of the heads' rows by it.  The joined key is no Trainium
    kernel's op (a cat, a ``slice_scatter``), so it was built on the host,
    copying every key; with many rows per head the extra matmul and the
    add of the scores cost more than that copy, so the matmul stays."""
    graph = model.graph

    def call(target, *args):
        node = graph.call_function(target, args)
        propagate_shape(node, model)
        return node

    for matmul in list(graph.nodes):
        if matmul.target is not aten.matmul.default:
            continue
        activation, weight = _unpadded_contraction(*matmul.args[:2])
        if not swaps_last_two_dims(weight):
            continue
        if activation.value.shape[-2] != 1:
            # Each piece is a matmul of its own and an add of the scores:
            # cheaper than the host's copy only for one row per head.
            continue
        pieces = _cat_pieces(weight.args[0])
        if pieces is None or len(pieces) < 2:
            continue
        rank = len(weight.args[0].value.shape)
        with graph.inserting_before(matmul):
            total, start = None, 0
            for piece in pieces:
                width = piece.value.shape[-1]
                window = call(
                    aten.slice.Tensor, activation, -1, start, start + width
                )
                product = _piece_product(call, window, piece, rank)
                total = (
                    product
                    if total is None
                    else call(aten.add.Tensor, total, product)
                )
                start += width
        matmul.replace_all_uses_with(total)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return model


def casts_as_products(model: GraphModule) -> GraphModule:
    """Restate each cast of an integer or boolean tensor to a float type
    that only GEMMs read as the tensor times one (float32, as torch
    promotes it), cast on to the target type when that is narrower: a
    product is an engine's op, which a kernel runs and fusion joins to its
    producer or reader, while a cast from an integer type is no compute op
    and stayed a host statement (the one-hot masks the counting sort and
    the routers multiply).  Exact for integers below ``2**24``, as every
    value an engine holds is."""
    graph = model.graph
    for cast in list(graph.nodes):
        if cast.target is not aten._to_copy.default:
            continue
        source = cast.args[0]
        value, result = getattr(source, "value", None), cast.value
        if not isinstance(value, torch.Tensor) or value.numel() <= 1:
            continue
        if value.dtype.is_floating_point or not result.dtype.is_floating_point:
            continue
        if set(cast.kwargs) - {"dtype"}:
            continue
        if not all(is_linear(u) or is_matmul(u) for u in cast.users):
            # A product feeding a chain of vector ops (a reduction of the
            # mask) is not one the writer builds yet.
            continue
        with graph.inserting_before(cast):
            product = graph.call_function(aten.mul.Tensor, (source, 1.0))
            propagate_shape(product, model)
            if result.dtype != torch.float32:
                product = graph.call_function(
                    aten._to_copy.default, (product,), {"dtype": result.dtype}
                )
                propagate_shape(product, model)
        cast.replace_all_uses_with(product)
        graph.erase_node(cast)
    graph.lint()
    model.recompile()
    return model


# What each of the last dims of an op's operands and result is: ``k`` is
# contracted, ``n`` the output features, ``m`` rows; a query's and a key's
# tokens relate to nothing.
_DIM_ROLES = {
    MATMUL: {(0,): "km", (1,): "kn", RESULT: "mn"},
    TRN_SDPA: {(0,): "k ", (1,): "k "},
}


def dim_order_relation(node: Node, key, order: DimOrder) -> Optional[dict]:
    """Relates the dim orders of the operands of an op that TensorE runs.

    Trainium's ``Backend.dim_order_relation``. An order of the contraction on
    one operand ends there when the other holds the same order; one of a
    GEMM's rows or features goes on in its result.

    Args:
        node: The op the order reaches.
        key: The operand key the order arrives on, or ``RESULT``.
        order: The order of that operand.

    Returns:
        The order that each other operand, and the result, must hold; None
        for an op, operand or dim that takes no order.
    """
    roles = dict(_DIM_ROLES.get(node.target, {}))
    if roles and node.kwargs.get("transpose_output") and RESULT in roles:
        roles[RESULT] = roles[RESULT][::-1]
    bias = get_arg_value(node, 2, "bias", None) if RESULT in roles else None
    if bias is not None:
        roles[(2,)] = "n"

    def rank_of(place):
        value = node if place == RESULT else node.args[place[0]]
        return len(value.value.shape)

    if key not in roles:
        return None
    behind = rank_of(key) - 1 - order.dim
    role = roles[key][::-1][behind : behind + 1]
    if not role.strip():
        return None
    relation = {RESULT: None}
    for place, held in roles.items():
        if place != key and role in held:
            dim = rank_of(place) - len(held) + held.index(role)
            relation[place] = DimOrder(dim, order.order)
    return relation


def transform_layouts(
    model: GraphModule, kmajor: bool, partition_bytes: int
) -> GraphModule:
    """Trainium's ``Backend.transform``: its float64 constants stored as
    float32, the values of an attention's mask kept finite
    (``bound_attention_masks``), a pad moved below the quantize reading it, a
    softmax over a cat read back on its first piece restated without the cat, a
    decode step's matmul by a transposed joined key a sum over its pieces, a
    cast of an integer tensor read only by GEMMs a product by one, a maximum
    down long columns one along the last dim (``swap_long_columns``), a pick of
    large matrices one of their rows (``gather_large_members_by_row``), a gather
    of rows padded if a tile would hold a few (``pad_undivided_gathers``), a
    group norm that no tile holds one by reductions
    (``split_large_group_norms``), every reduction naming and keeping its
    reduced dims, these joined right ahead of the last dim or in its place
    (``join_folded_dims``), its reductions and softmaxes over rows longer than a
    partition of ``partition_bytes`` holds over chunks of them
    (``split_long_rows``), a softmax padded for it if its length has no divisors
    (``pad_undivided_softmaxes``), every dense ``conv1d`` a ``conv2d`` of one
    row, every conv whose windows tile its input a GEMM, every mean of a map
    over its positions a global average pool, a stem's kernel rows folded onto
    its channels, every dense conv and GEMM written as the op of Trainium that
    runs it, its operands contraction-major (``write_convs``,
    ``write_tensor_ops``), given ``kmajor``
    (``TrainiumConfig.kmajor_activations``) also the activations between them,
    and each permute swapping two groups of dims a swap of the last two
    (``permutes_as_swaps``)."""
    float64_as_float32(model)
    bound_attention_masks(model)
    pads_after_quantizes(model)
    fold_softmax_cats(model)
    split_matmuls_over_cats(model)
    casts_as_products(model)
    swap_long_columns(model, partition_bytes)
    gather_large_members_by_row(model, partition_bytes)
    pad_undivided_gathers(model, partition_bytes)
    split_large_group_norms(model, partition_bytes)
    name_folded_dims(model)
    keep_reduced_dims(model)
    join_folded_dims(model)
    pad_undivided_softmaxes(model, partition_bytes)
    split_long_rows(model, partition_bytes)
    warn_of_grouped_convs(model)
    conv1d_as_conv2d(model)
    patch_convs_as_gemms(model)
    spatial_means_as_pools(model)
    fold_kernel_rows(model)
    write_convs(model)
    write_tensor_ops(model, kmajor)
    permutes_as_swaps(model)
    return model
