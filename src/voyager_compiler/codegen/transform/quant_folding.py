"""Fold quantize / dequantize nodes into the ops around them.

This module holds the passes that place quantization in a graph.

- ``split_kv_cache`` runs on an exported graph before quantization.  It splits
  each KV cache ``residual_lengths`` names into the completed, block-aligned
  chunks (which the quantizer then sees as one tensor) and a small
  full-precision residual holding the chunk being filled.  The decode's
  attention reads both, and a prefill writes both.
- ``fuse_quantize_dequantize_with_producer`` runs inside ``transform()`` over an
  already-quantized graph and puts each quantize where it costs least.  It moves
  a quantize up across the data-movement ops feeding it, to sit right after the
  op that produces its input: the producer and the quantize then form one
  kernel, and the narrow value is what goes through DRAM and the moves.  It
  folds one (a ``quantize_mx``, a group-wise ``quantize_affine`` or a per-tensor
  ``quantize``) into a KV cache write, recording the stored format
  (``CacheFormat``).  It collapses a ``get_attr -> dequantize -> layout ops ->
  quantize`` chain into a single ``dequantize`` with pre-multiplied scales.
- ``store_prompt_chunks`` then makes a prefill graph fill the decode graph's
  cache buffers in those formats.
- ``move_folds_out`` moves a decode graph's folds out, for a caller that runs
  them after each step and replays the step itself.

The passes that run on a quantized graph work purely on the ``quantized_ops``
schema and FX, not on the quantizer that produced the graph.
"""

import copy
import logging
import math
import operator
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import map_arg

from voyager_compiler.codegen.aten_classifier import is_compute_op
from voyager_compiler.codegen.node_info import (
    QUANTIZE_FAMILY_OPS,
    _BROADCAST_OPS,
    contents_readers,
    index_write,
    is_nop,
    is_reshape_op,
    written_back,
    written_buffer,
    written_contents,
)
from voyager_compiler.codegen.subgraph import get_new_node_name_with_prefix
from voyager_compiler.codegen.transform.buffer_writes import (
    functionalize_buffer_writes,
    index_put_along,
    write_back,
)
from voyager_compiler.codegen.transform.padding import zero_code
from voyager_compiler.export_utils import (
    WHOLE_CACHE_OP,
    create_getattr_from_value,
    derived_producer,
)
from voyager_compiler.ops import is_gemm_op, repeat_per_block
from voyager_compiler.shape_prop import (
    FULL_PRECISION_STATE,
    STATE_LAYOUTS,
    constant_value,
    fake_like,
    fetch_attr,
    get_arg_value,
    kv_caches,
    propagate_shape,
    recorded_fake_mode,
    set_node_value,
)

logger = logging.getLogger(__name__)

__all__ = [
    "CacheFormat",
    "fuse_quantize_dequantize_with_producer",
    "quantizes_kv_cache",
    "scale_by_reciprocals_ahead_of_quantizes",
    "split_kv_cache",
    "split_token_blocked_caches",
    "store_prompt_chunks",
]


_SLICE = torch.ops.aten.slice.Tensor
_EXPAND = torch.ops.aten.expand.default
_UNSQUEEZE = torch.ops.aten.unsqueeze.default
_RESHAPE = torch.ops.aten.reshape.default
_TO_COPY = torch.ops.aten._to_copy.default
_MATMUL = torch.ops.aten.matmul.default
_COND = torch.ops.higher_order.cond
_SDPA = torch.ops.aten.scaled_dot_product_attention.default
_SDPA_MX = torch.ops.quantized_ops.sdpa_mx.default
_ATTENTION_OPS = (_SDPA, _SDPA_MX)
_DEQUANTIZE = torch.ops.quantized_ops.dequantize.default
_QUANTIZE = torch.ops.quantized_ops.quantize.default
_QUANTIZE_MX = torch.ops.quantized_ops.quantize_mx.default
_QUANTIZE_AFFINE = torch.ops.quantized_ops.quantize_affine.default
_QUANTIZE_MX_OUTLIER = torch.ops.quantized_ops.quantize_mx_outlier.default

_CACHE_READ_OPS = (
    _SLICE,
    torch.ops.aten.select.int,
    _EXPAND,
    torch.ops.aten.repeat.default,
)

# Ops that regroup dims without moving an element: they preserve row-major
# order, so a quantize can be moved over one even when it cuts across the axis
# the quantize blocks along -- as long as the blocks come out the same
# (``_blocks_survive_regroup``).  These are also the only ops whose size
# argument ``_replay_relayout`` knows how to rebuild for the scale.
_REGROUP_OPS = (_RESHAPE, torch.ops.aten.view.default)

_REPEAT_OPS = (_UNSQUEEZE, _EXPAND, *_REGROUP_OPS)

_SQUEEZES = (torch.ops.aten.squeeze.dim, torch.ops.aten.squeeze.dims)

# The relayout ops that keep a part of their input.
_CUTS = (_SLICE, torch.ops.aten.select.int)

_PAD = torch.ops.aten.constant_pad_nd.default

# The data-movement ops a quantize may be moved across (``_map_block_axes``),
# called relayout ops here: ops that re-address a tensor's elements without
# changing any, and the slices, selects and repeats a cache or GQA read takes of
# them.
_RELAYOUT_OPS = (
    *_REPEAT_OPS,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.permute.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.lift_fresh_copy.default,
    _SLICE,
    torch.ops.aten.select.int,
    torch.ops.aten.repeat.default,
)

# A cat joins several producers, so a quantize moved over one is copied onto
# each of its inputs: every producer stores its piece narrow and the cat joins
# pieces that are already quantized.
_FORK_OPS = (torch.ops.aten.cat.default,)

# A dynamic quantize returns its qparams beside the value, the value last:
# ``quantize_mx`` gives ``(scale, value)``, ``quantize_affine`` ``(scale,
# zero_point, value)``.  The value inherits the relayout ops the quantize was
# moved over; each qparam gets a replayed copy of them.  A cache baked through
# one becomes a buffer per output, named ``<cache>_<suffix>``.
_OUTPUT_NAMES = {
    _QUANTIZE_MX: ("scale", "full"),
    _QUANTIZE_AFFINE: ("scale", "zero_point", "full"),
}

# ``node.meta`` key on a split cache's write-back: how the residual's
# attention joins the main cache's (see ``_fold_chunk``).
RESIDUAL_JOIN = "residual_join"


def _is_relayout(node) -> bool:
    """Does ``node`` only re-address one tensor?  ``split_kv_cache`` walks
    the export graph, before any lowering, so a ``transpose`` counts too."""
    return (
        isinstance(node, Node)
        and (
            is_nop(node)
            or is_reshape_op(node)
            or node.target is torch.ops.aten.transpose.int
            or node.target in _CACHE_READ_OPS
        )
        and len(node.all_input_nodes) == 1
    )


def _on_meta(node: Node):
    """``(input, output)`` of ``node``'s op run on an empty contiguous input
    of its input's shape, on the ``meta`` device."""
    x = torch.empty(_shape_of(node.args[0]), device="meta")
    return x, node.target(x, *node.args[1:], **node.kwargs)


def _map_block_axes(
    node: Node, axes, block_size: Optional[int], from_output=True
) -> Optional[Tuple[int, ...]]:
    """Map a blocked quantization's axes across op ``node``.

    The quantization groups ``block_size`` consecutive elements along each of
    ``axes`` (one size for all; ``None`` means one group per index, as per
    channel).  With ``from_output``, ``axes`` are on ``node``'s output and are
    mapped to its input; otherwise the reverse.  The block size itself does
    not change.  A reshape may regroup a blocked dim when its size on both
    sides is a multiple of ``block_size``; a slice may cut one, mapping to the
    output only, when it starts and ends on block boundaries.

    Returns:
        The mapped axes, counted from the end (-1 is the last dim), or None if
        ``node`` splits a block.
    """
    if node.target not in _RELAYOUT_OPS or len(node.all_input_nodes) != 1:
        return None
    # On a contiguous input, a dim carried whole keeps its size and stride.
    x, y = _on_meta(node)
    src, dst = (y, x) if from_output else (x, y)
    block = block_size or 1
    restated = []
    for a in axes:
        size, stride = src.shape[a], src.stride(a)
        dims = [
            d
            for d in range(dst.ndim)
            if dst.stride(d) == stride and (dst.shape[d] > 1) == (size > 1)
        ]
        if not dims:
            if size == 1:
                continue
            return None
        d = dims[0]
        sizes = sorted((size, dst.shape[d]))
        if sizes[0] != sizes[1]:
            start = y.storage_offset() // stride
            regrouped = (
                node.target in _REGROUP_OPS
                and block_size is not None
                and sizes[0] % block_size == 0
                and sizes[1] % block_size == 0
            )
            cut = (
                not from_output
                and node.target is _SLICE
                and d == a % src.ndim
                and start % block == 0
                and (sizes[0] % block == 0 or start + sizes[0] == sizes[1])
            )
            if not (regrouped or cut):
                return None
        restated.append(d - dst.ndim)
    if block_size is not None and axes and not restated:
        # Each element is a block of its own there, which no axis can say.
        return None
    return tuple(restated)


def _depends_on_blocks_alone(quantize: Node) -> bool:
    """Whether each code of ``quantize`` depends on its own block alone, so
    that the codes of a part of a value are that part of the value's codes.
    Not with a seed: a code then hangs on its place in the value too."""
    seed = get_arg_value(quantize, 8, "seed")
    return quantize.target is _QUANTIZE_MX and seed is None


def _adds_blocks_of_zeros(node: Node, axes) -> bool:
    """Whether ``node`` is a pad with zeros along none of the block ``axes``."""
    if node.target is not _PAD or get_arg_value(node, 2, "value", 0):
        return False
    pads, rank = node.args[1], len(_shape_of(node))
    # A pair for each dim, the last dim first.
    padded = {rank - 1 - at // 2 for at, count in enumerate(pads) if count}
    return min(pads) >= 0 and padded.isdisjoint(a % rank for a in axes)


def _covers_its_part(node: Node) -> bool:
    """Whether a quantize moved above relayout ``node`` still quantizes only
    the elements it did below it.

    Not when ``node`` is a cut (``_CUTS``) of a value another op reads: above
    it the quantize would cover the parts the other readers take too.  A KV
    cache is the exception (a write into a buffer, ``_writes_buffer``, or a
    split cache, ``_is_split_cache``): a quantize reaching it is baked into
    the cache write and quantizes only the tokens written.
    """
    source = node.args[0]
    return (
        node.target not in _CUTS
        or len(source.users) == 1
        or _writes_buffer(source)
        or _is_split_cache(node.graph, source)
    )


def _moves_above(src, axes: Tuple[int, ...], block_size: Optional[int]):
    """Walk up from ``src`` over the relayout ops a quantize may be moved
    across: ops that keep the blocks along ``axes`` whole
    (``_map_block_axes``), have no other reader and leave the quantize
    covering its own part of their input (``_covers_its_part``).

    Returns ``(src, path, src_axes)``: the first node not crossed, the ops
    crossed (nearest the start first) and the block axes at ``src``.
    """
    path = []
    while len(src.users) == 1:
        above = _map_block_axes(src, axes, block_size)
        if above is None or not _covers_its_part(src):
            break
        path.append(src)
        src, axes = src.args[0], above
    return src, path, axes


def _move_behind(src: Node, values) -> Node:
    """Moves ``values``, and what they are computed from, right behind ``src``
    if they stand further behind it.

    Returns:
        The last node moved, or ``src``.
    """
    moving, pending = set(), list(values)
    while pending:
        node = pending.pop()
        if node > src and node not in moving:
            moving.add(node)
            pending.extend(node.all_input_nodes)
    last = src
    for node in sorted(moving):
        last.append(node)
        last = node
    return last


def _copy_quantize_after(model: GraphModule, node: Node, src: Node, axes):
    """A copy of quantize ``node`` reading ``src``, inserted behind it.  A
    training step computes its scale, which may stand further behind."""

    graph = model.graph
    remap = {node.args[0]: src}
    others = [n for n in node.all_input_nodes if n not in remap]
    read = [value for n in others for value in n.all_input_nodes]
    with graph.inserting_before(_move_behind(src, read).next):
        for n in node.all_input_nodes:
            if n not in remap:
                remap[n] = graph.node_copy(n)
        new = graph.node_copy(node, lambda n: remap[n])

    if node.target is _QUANTIZE_MX:
        args = list(new.args)
        args[2] = list(axes)
        new.args = tuple(args)

    # ``src`` keeps its value; it may be a placeholder, which runs nothing.
    for n in [*remap.values(), new]:
        if n is not src:
            propagate_shape(n, model)
    # Export's record of the operands the op was traced on
    # (``eager_input_vals``, fake tensors no deepcopy takes) is not the
    # copy's, which reads ``src``.
    new.meta = {
        k: copy.deepcopy(v)
        for k, v in node.meta.items()
        if k not in ("val", "eager_input_vals")
    }
    # A fake tensor is cloned, not deep-copied; a quantize that returns its
    # qparams beside the value records one per output.
    val = node.meta.get("val")
    if isinstance(val, (tuple, list)):
        new.meta["val"] = tuple(v.clone() for v in val)
    elif val is not None:
        new.meta["val"] = val.clone()
    return new


def _replay_relayout(
    graph: Graph, node: Node, src: Node, extents: dict
) -> Node:
    """Copy relayout ``node`` onto ``src``, resized to ``extents``.

    ``extents`` maps an axis of ``node``'s output to its extent on ``src``.  A
    reshape or view restates its shape with them, and so does a squeeze, as a
    reshape, since it would also drop a dim ``src`` holds one block of.
    An expand names only the dims it grows (``-1`` keeps one), so it needs
    none.  A pad adds scales of 1, which a target can hold.
    """
    new = graph.node_copy(node, lambda n: src if n is node.args[0] else n)
    if node.target is _PAD:
        new.args = (src, node.args[1], 1)
    out_shape = _shape_of(node)
    in_shape = _shape_of(node.args[0])
    if node.target in _REGROUP_OPS or node.target in _SQUEEZES:
        shape = list(out_shape)
        for a, extent in extents.items():
            shape[a] = extent
        new.target = _RESHAPE if node.target in _SQUEEZES else node.target
        new.args = (src, shape)
    elif node.target is _EXPAND:
        lead = len(out_shape) - len(in_shape)
        new.args = (
            src,
            [
                o if k < lead or o != in_shape[k - lead] else -1
                for k, o in enumerate(out_shape)
            ],
        )
    return new


def _replay_path(model, src, path, axes, block_size: int, dtype) -> Node:
    """``src``, a per-block qparam, carried through relayouts ``path``
    (oldest first; ``axes`` are the block axes at its end).  A block axis
    takes its extent over ``block_size``, rounded up, as
    ``_reshape_to_blocks`` pads a partial block.
    """
    axes_at = [axes]  # at each relayout's output
    for n in reversed(path[1:]):
        axes_at.insert(0, _map_block_axes(n, axes_at[0], block_size))
    for n, n_axes in zip(path, axes_at):
        shape = _shape_of(n)
        extents = {a: -(-shape[a] // block_size) for a in n_axes}
        src = _replay_relayout(model.graph, n, src, extents)
        _typed(model, src, dtype)
    return src


def _annotate(path, source: Node) -> None:
    """The relayout ops now sit *below* the quantize, so they carry the dtype of
    the tensor that flows through them -- or none at all, once a dequantize has
    put it back in the clear.  ``source`` is that tensor: the quantize itself,
    or, for a multi-output one, the single output the path was rewired onto (not
    the op, whose ``dtype`` is the pair it returns).
    """
    is_dequantize = source.target is _DEQUANTIZE
    for n in path:
        if is_dequantize:
            n.meta.pop("dtype", None)
        else:
            n.meta["dtype"] = source.meta.get("dtype", None)


def _move_quantize_to_producers(model: GraphModule, node: Node) -> List[Node]:
    """Move a per-tensor quantize up to the op that produces its input.

    It crosses the relayout ops feeding it.  The producer and the quantize then
    form one kernel, and the narrow value is what goes through DRAM and the
    relayout ops.  A ``cat`` on the way up forks the walk (``_FORK_OPS``): the
    quantize is copied onto each input, and the cat joins pieces that are
    already quantized.

    Returns:
        The copies of ``node`` it put in its place, empty if it moved none.
    """
    graph = model.graph
    on_path, copies = [], []
    todo = [(node.args[0], node)]  # (tensor to move over, the node reading it)

    while todo:
        start, reader = todo.pop()
        src, path, _ = _moves_above(start, (), None)
        on_path.extend(path)
        if path:
            reader = path[-1]

        if src.target in _FORK_OPS and len(src.users) == 1:
            on_path.append(src)
            todo.extend((a, src) for a in src.all_input_nodes)
            continue

        if not path and reader is node:
            continue  # already sitting on its producer

        new = _copy_quantize_after(model, node, src, ())
        reader.replace_input_with(src, new)
        copies.append(new)

    if not copies:
        return copies
    for n in sorted(dict.fromkeys(on_path)):
        propagate_shape(n, model)
    _annotate(on_path, node)
    node.replace_all_uses_with(node.args[0])
    graph.erase_node(node)
    return copies


def _writes_buffer(node) -> bool:
    """Whether ``node`` writes positions into contents that end up in a
    module buffer (``index_write``, ``written_buffer``)."""
    if not isinstance(node, Node) or index_write(node) is None:
        return False
    buffer = written_buffer(node)
    return buffer is not None and buffer.op == "get_attr"


def _cache_write_below(node: Node):
    """``(write, prelude)`` for the KV-cache write ``node`` quantizes, or
    ``(None, [])``.  ``prelude`` is the ops between them, nearest ``node``
    first: a ``pad`` widening the cache to the array.  They apply to the cache
    as a whole, so they can be applied to the buffer and to the token written
    into it instead of to every position, every step.  Not a pad along the
    positions, which would move them."""
    prelude = []
    curr = node.args[0]
    while (
        isinstance(curr, Node)
        and curr.target is torch.ops.aten.constant_pad_nd.default
    ):
        prelude.append(curr)
        curr = curr.args[0]

    if not _writes_buffer(curr):
        return None, []
    # ``F.pad`` counts the dims from the last one.
    written_dim = index_write(curr)[1]
    pair = 2 * (len(_shape_of(curr)) - 1 - written_dim)
    if any(any(op.args[1][pair : pair + 2]) for op in prelude):
        return None, []
    return curr, prelude


def _value_of(node: Node):
    """``node``'s tensor, ``ShapeProp``'s value or, on a graph fresh from
    export, the fake value export stamped."""
    value = getattr(node, "value", None)
    if not isinstance(value, torch.Tensor):
        value = node.meta["val"]
    return value


def _shape_of(node: Node):
    """``node``'s tensor shape (see ``_value_of``)."""
    return tuple(_value_of(node).shape)


def _typed(model: GraphModule, node: Node, dtype) -> Node:
    """``node``, typed ``dtype`` and shape-propagated through ``model``."""
    node.meta["dtype"] = dtype
    propagate_shape(node, model)
    return node


def _map_dim_to_output(node: Node, dim: int) -> Optional[int]:
    """Map input dim ``dim`` of op ``node`` to the output dim that holds it.

    A dim merged with inner dims maps to the merged dim; a dim split into
    several maps to the first of them.  A slice over the full range keeps it.

    Returns:
        The output dim, counted from the start, or None if ``node`` removes
        ``dim`` (squeeze, select), cuts it (a slice along it) or merges it as
        an inner factor.
    """
    if len(node.all_input_nodes) != 1:
        return None
    # On a contiguous input a dim spans stride x size elements, and so does
    # the output dim holding it, alone or as its outer factor.
    x, y = _on_meta(node)
    extent = x.stride(dim) * x.shape[dim]
    for d in range(y.ndim):
        if y.shape[d] > 1 and y.stride(d) * y.shape[d] == extent:
            return d
    return None


def _attention_cone(idx: Node):
    """``(relayouts, consumer)``: the relayout ops from cache write ``idx``
    down to the one op that reads the cache -- an ``aten.matmul`` as its
    right operand, or an attention node as its key or value -- in graph
    order; ``(None, None)`` if the write reaches anything else."""
    relayouts, frontier, consumers, seen = [], [idx], [], {idx}
    while frontier:
        for user in contents_readers(frontier.pop()):
            if user in seen:
                continue
            seen.add(user)
            if user.target is _MATMUL or user.target in _ATTENTION_OPS:
                consumers.append(user)
            elif _is_relayout(user):
                relayouts.append(user)
                frontier.append(user)
            else:
                return None, None
    if len(consumers) != 1:
        return None, None
    consumer = consumers[0]
    operands = consumer.args[1:3] if consumer.target is not _MATMUL else ()
    operands = operands or (consumer.args[1],)
    if not any(a in seen for a in operands):
        return None, None
    return sorted(relayouts), consumer


def _stamp_fake(node: Node, fake_mode, like: Optional[Node] = None) -> None:
    """Give a node built after export the metadata export would have stamped.

    ``meta["val"]`` is the op run on its operands' fake values, under the
    graph's own fake mode; the quantizer's annotation and observer insertion
    read it.  With ``like``, the node also takes the module scope ``like`` was
    traced from, so the quantizer's scope- and order-based filters see it
    beside ``like``.
    """
    for key in ("nn_module_stack", "source_fn_stack"):
        if like is not None and key in like.meta:
            node.meta[key] = like.meta[key]
    if node.op == "get_attr":
        value = fetch_attr(node.graph.owning_module, node.target)
        node.meta["val"] = fake_mode.from_tensor(value, static_shapes=True)
        return

    def load(a):
        return map_arg(a, lambda n: n.meta["val"])

    with fake_mode:
        node.meta["val"] = node.target(*load(node.args), **load(node.kwargs))


def _fold_chunk(model, cache, dim, idx, offsets, pred, after, join, stamp):
    """After the attention reads the main cache, copy the residual into it on
    the step that completes a chunk.  Spelled without a branch, as a
    write-back of the residual or of what the chunk already holds, so the
    graph stays plain tensor ops; the lowering makes it a conditional.

    Args:
        model: The graph module.
        cache: The main cache's ``get_attr``.
        dim: The cache's position axis.
        idx: The residual write, whose value is the residual buffer.
        offsets: The chunk's positions in the cache.
        pred: Whether this step completes the chunk.
        after: The node that reads the main cache; the fold follows it.
        join: How the residual's attention joins the main cache's:
            ``"scores"`` replacing a window of scores, ``"sum"`` adding to
            the output, None for an attention op that joins them itself.
            Kept on the write-back as ``meta[RESIDUAL_JOIN]``.
        stamp: Gives a new node its value (see ``_split_one_cache``).
    """
    graph = model.graph
    with graph.inserting_before(after.next):
        handle = graph.get_attr(cache.target)
        stamp(handle)
        window = graph.call_function(
            torch.ops.aten.index_select.default, (handle, dim, offsets)
        )
        folded = graph.call_function(
            torch.ops.aten.where.self, (pred, idx, window)
        )
        fold = index_put_along(graph, handle, dim, offsets, folded)
        for n in (window, folded, fold):
            stamp(n, idx)
        fold.meta[RESIDUAL_JOIN] = join
    stamp(write_back(model, handle, fold))


def _additive_mask(graph, mask, dtype, stamp):
    """What the attention kernel adds to its scores for ``mask``, in ``dtype``
    and finite: for a bool mask zero where it keeps and the dtype's minimum
    elsewhere, for an additive one what it holds, raised to that minimum."""
    aten, lowest = torch.ops.aten, torch.finfo(dtype).min
    if _value_of(mask).dtype == torch.bool:
        zeros = graph.call_function(
            aten.full_like.default, (mask, 0), {"dtype": dtype}
        )
        dropped = graph.call_function(aten.logical_not.default, (mask,))
        filled = graph.call_function(
            aten.where.ScalarSelf, (dropped, lowest, zeros)
        )
        made = [zeros, dropped, filled]
    else:
        made = [graph.call_function(aten.clamp.default, (mask, lowest))]
        if _value_of(mask).dtype != dtype:
            made.append(
                graph.call_function(_TO_COPY, (made[0],), {"dtype": dtype})
            )
    for n in made:
        stamp(n)
    return made[-1]


def _full_precision(node: Node) -> Node:
    """``node``, or the input of the ``quantize_mx`` whose output it is: an
    attention operand in full precision."""
    if node.target is operator.getitem and node.args[0].target is _QUANTIZE_MX:
        return node.args[0].args[0]
    return node


def _split_attention_operand(
    model, node, cache, idx, reader, index, relayouts, offsets, stamp
):
    """Hand attention ``node`` the residual of the cache it reads as its key
    or value: the cache enters at ``reader.args[index]`` -- the attention
    itself before quantization, the operand's ``quantize_mx`` after it --
    which becomes a view of the cache buffer.  A GQA repeat between the two
    is dropped for ``enable_gqa``, so the kernel folds the head group; a
    view rather than the buffer itself, so the quantizer's convert sees an
    activation and emits the dynamic quantize the fold pass bakes into the
    cache, not a parameter it would quantize once.  The residual write
    ``idx`` goes onto the ``sdpa_mx`` node as ``key_residual`` /
    ``value_residual``.  The first cache split makes the node an
    ``sdpa_mx`` with the query in full precision as ``query_residual`` and
    its masks: the main mask with the chunk's window dropped, and
    ``residual_mask``, the window's own slice.  Both are additive
    (``_additive_mask``).  The residual operands are positional, as the
    quantizer requires.

    Returns:
        The attention node, rebuilt.

    Raises:
        ValueError: Relayouts other than a GQA repeat sit between the cache
            and the attention.
    """
    graph = model.graph
    operand = reader.args[index]
    position = next(
        i
        for i in (1, 2)
        if node.args[i] is operand
        or node.args[i] in relayouts
        or (
            node.args[i].target is operator.getitem
            and node.args[i].args[0] is reader
        )
    )
    residual_position = position + 6  # query_residual leads at 6
    kwargs = dict(node.kwargs)
    if operand is not cache:
        # ``repeat_kv``: unsqueeze -> expand -> reshape, multiplying the
        # head dim and nothing else, head ``h`` reading KV head ``h // g``.
        b, hkv, *rest = _shape_of(cache)
        b_out, heads, *rest_out = _shape_of(operand)
        if (
            any(n.target not in _REPEAT_OPS for n in relayouts)
            or (b_out, rest_out) != (b, rest)
            or heads % hkv
        ):
            raise ValueError(
                f"{cache.target}: {operand} between the cache and {node} is "
                "not a GQA repeat"
            )
        kwargs["enable_gqa"] = True
    with graph.inserting_before(reader):
        view = graph.call_function(
            torch.ops.aten.reshape.default, (cache, list(_shape_of(cache)))
        )
        stamp(view, node)
    reader.update_arg(index, view)
    if reader is not node:
        stamp(reader)
        for user in reader.users:
            stamp(user)
    args = list(node.args)
    if len(args) > 6 and args[6] is not None:
        args[residual_position] = idx
        node.args = tuple(args)
        node.kwargs = kwargs
        stamp(node)
        return node

    query = _full_precision(args[0])
    dtype = _value_of(query).dtype
    mask = get_arg_value(node, 3, "attn_mask", None)
    is_causal = get_arg_value(node, 5, "is_causal", False)
    with graph.inserting_before(node):
        # The residual reads the query unquantized: a view of its own, so
        # the observer the quantizer puts on the query does not cover it.
        residual_query = graph.call_function(
            torch.ops.aten.reshape.default, (query, list(_shape_of(query)))
        )
        stamp(residual_query, node)
        rows, keys = _shape_of(query)[-2], _shape_of(cache)[-2]
        if mask is None:
            mask = graph.call_function(
                torch.ops.aten.full.default,
                ([1, 1, rows, keys], True),
                {"dtype": torch.bool, "device": _value_of(query).device},
            )
            stamp(mask)
            if is_causal:
                mask = graph.call_function(torch.ops.aten.tril.default, (mask,))
                stamp(mask)
        elif _shape_of(mask)[-1] != keys:
            # One element for all keys, of which the window is a part.
            mask = graph.call_function(
                torch.ops.aten.expand.default,
                (mask, [*_shape_of(mask)[:-1], keys]),
            )
            stamp(mask)
        # The mask with the chunk's window dropped, in core ATen.
        mask_dtype = _value_of(mask).dtype
        hidden = False if mask_dtype == torch.bool else torch.finfo(dtype).min
        dropped = graph.call_function(
            torch.ops.aten.full.default,
            ([], hidden),
            {"dtype": mask_dtype, "device": _value_of(query).device},
        )
        stamp(dropped)
        main = index_put_along(
            graph, mask, len(_shape_of(mask)) - 1, offsets, dropped
        )
        window = graph.call_function(
            torch.ops.aten.index_select.default, (mask, -1, offsets)
        )
        stamp(main)
        stamp(window)
        main = _additive_mask(graph, main, dtype, stamp)
        window = _additive_mask(graph, window, dtype, stamp)
        # (query, key, value, attn_mask, dropout_p, is_causal, then the
        # residual's query, key, value and mask)
        dropout_p = get_arg_value(node, 4, "dropout_p", 0.0)
        args = args[:3] + [main, dropout_p, False, residual_query]
        args += [None, None]
        args.append(window)
        args[residual_position] = idx
        kwargs.pop("dropout_p", None)
        kwargs.pop("is_causal", None)
        if node.target is _SDPA_MX:
            # After quantization the node is ``sdpa_mx`` already.
            node.args, node.kwargs = tuple(args), kwargs
            stamp(node)
            return node
        new = graph.call_function(_SDPA_MX, tuple(args), kwargs)
        stamp(new, node)
        new.meta[WHOLE_CACHE_OP] = node.target
    node.replace_all_uses_with(new)
    graph.erase_node(node)
    return new


def _split_prompt_write(
    model: GraphModule, idx: Node, residual_length: int, fake_mode
) -> None:
    """Split a prompt's cache write ``idx``, which nothing reads (see
    ``split_kv_cache``): the whole chunks of the prompt go to the main
    cache from position 0, the tail to the residual from slot 0, the
    prompt's length read off the written tensor so the split holds under
    a dynamic length."""
    graph = model.graph
    _, dim, _, token = index_write(idx)
    cache = written_buffer(idx)
    length = residual_length
    contents = fetch_attr(model, cache.target)
    if contents.shape[dim] % length:
        raise ValueError(
            f"{cache.target}: {contents.shape[dim]} positions is not a "
            f"multiple of the residual length {length}"
        )
    device = {"dtype": torch.int64, "device": contents.device}
    with graph.inserting_before(idx):
        residual_attr = create_getattr_from_value(
            model,
            graph,
            f"{cache.target}_residual",
            torch.zeros_like(contents.narrow(dim, 0, length)),
        )
        _stamp_fake(residual_attr, fake_mode)
        total = graph.call_function(torch.ops.aten.sym_size.int, (token, dim))
        chunks = graph.call_function(operator.floordiv, (total, length))
        done = graph.call_function(operator.mul, (chunks, length))
        tail = graph.call_function(operator.sub, (total, done))
        head = graph.call_function(_SLICE, (token, dim, 0, done))
        rest = graph.call_function(_SLICE, (token, dim, done, total))
        positions = graph.call_function(
            torch.ops.aten.arange.start_step, (0, done), device
        )
        slots = graph.call_function(
            torch.ops.aten.arange.start_step, (0, tail), device
        )
        tail_write = index_put_along(graph, residual_attr, dim, slots, rest)
        for n in (total, chunks, done, tail, head, rest, positions, slots):
            _stamp_fake(n, fake_mode, idx)
        _stamp_fake(tail_write, fake_mode, idx)
    _stamp_fake(write_back(model, residual_attr, tail_write), fake_mode)
    idx.update_arg(1, [None] * dim + [positions])
    idx.update_arg(2, head)
    _stamp_fake(idx, fake_mode)
    logger.info(
        f"Split the prompt's write of {cache.target}: whole {length}-position "
        "chunks to the cache, the tail to the residual"
    )


def _split_one_cache(
    model: GraphModule,
    idx: Node,
    residual_length: int,
    readers,
    stamp,
    context_len: Optional[int],
) -> Node:
    """Split the cache written by ``idx`` (see ``split_kv_cache`` and
    ``split_token_blocked_caches``).

    Every reader of the cache gets the residual's half beside the main
    cache's: a cache that keys and values share is read by two attention
    matmuls, each joining the residual its own way.  The chunk fold
    follows the last of them.

    Args:
        model: The graph module.
        idx: The cache write.
        residual_length: Positions per chunk.
        readers: Each reader of the cache, as ``(relayouts, consumer,
            reader, index)``: the relayout ops from ``idx`` down to where
            the cache enters ``consumer`` in full precision, in graph
            order; the attention matmul or attention node reading the
            cache; the node the cache enters at ``reader.args[index]``
            (``consumer`` itself before quantization, the operand's
            ``quantize_mx`` after it); and that argument's position.  An
            attention node reads the cache alone.
        stamp: ``stamp(node, like=None)`` gives a node built here its value
            (and with ``like``, ``like``'s module scope): from the fake mode
            on a graph fresh from export, by shape propagation on one
            already propagated.
        context_len: Positions written in the cache, the tail of which
            moves into the residual; None leaves the cache's contents as
            they are and the residual empty.

    Returns:
        The node joining the two halves of the first reader's attention.

    Raises:
        ValueError: The cache is not a whole number of residuals long, a
            step writes more positions than the residual holds, or the
            position axis does not reach a matmul's output or reduction
            axis.
        NotImplementedError: An attention node reads the cache beside
            another reader.
    """
    graph = model.graph
    cache, dim, index_arg, _ = index_write(idx)
    if written_buffer(idx) is not cache:
        raise NotImplementedError(
            f"{written_buffer(idx).target}: a step's write over contents "
            "other than the cache's own (a refill before it) is not split"
        )
    length = residual_length
    attention = any(r[1].target in _ATTENTION_OPS for r in readers)
    if attention and len(readers) > 1:
        raise NotImplementedError(
            f"{cache.target}: read by an attention node and by "
            f"{len(readers) - 1} other reader(s): such a cache is not split"
        )

    # Follow the written axis down to each matmul's right operand: reaching
    # its last dim makes the residual's scores replace a window of the main
    # scores; reaching the reduction dim makes them add.  An attention node
    # takes the residual as operands and joins it itself.
    joins = []
    for relayouts, consumer, reader, index in readers:
        if attention:
            break
        operand = reader.args[index]
        axis_of = {idx: dim}
        for n in relayouts:
            src = next(a for a in n.all_input_nodes if a in axis_of)
            axis_of[n] = _map_dim_to_output(n, axis_of[src])
            if axis_of[n] is None:
                raise ValueError(
                    f"{cache.target}: {n} loses the cache's position axis"
                )
        weight_rank = len(_shape_of(operand))
        if axis_of[operand] == weight_rank - 1:
            join = "scores"
        elif axis_of[operand] == weight_rank - 2:
            join = "sum"
        else:
            raise ValueError(
                f"{cache.target}: position axis {axis_of[operand]} of the "
                "attention matmul's operand is neither its output nor its "
                "reduction axis"
            )
        joins.append((relayouts, consumer, operand, axis_of, join))

    # Split the contents: completed chunks stay, zeros above them; the tail
    # moves into the residual buffer.
    contents = fetch_attr(model, cache.target)
    cache_len = contents.shape[dim]
    if cache_len % length:
        raise ValueError(
            f"{cache.target}: {cache_len} positions is not a multiple of "
            f"the residual length {length}"
        )
    residual = torch.zeros_like(contents.narrow(dim, 0, length))
    if context_len is not None:
        done = context_len // length * length
        if context_len > done:
            residual.narrow(dim, 0, context_len - done).copy_(
                contents.narrow(dim, done, context_len - done)
            )
        contents.narrow(dim, done, cache_len - done).zero_()

    # The write lands in the residual at ``p mod R``; the attention's main
    # half reads the cache buffer directly.  The residual keeps the cache's
    # name as its prefix, which is what a traffic report files it under.
    # A step writing several positions (a speculative-decoding verification)
    # fills consecutive slots from its first position's and completes the
    # chunk when its last position lands on slot ``R - 1``; it must not
    # cross a chunk boundary.
    tokens = _shape_of(index_arg)[0]
    if tokens > length:
        raise ValueError(
            f"{cache.target}: a step writes {tokens} positions, more than "
            f"the {length}-slot residual holds"
        )
    device = _value_of(index_arg).device
    with graph.inserting_before(idx):
        residual_attr = create_getattr_from_value(
            model, graph, f"{cache.target}_residual", residual
        )
        stamp(residual_attr)
        new_nodes = []
        first = index_arg
        if tokens > 1:
            first = graph.call_function(
                torch.ops.aten.select.int, (index_arg, 0, 0)
            )
            new_nodes.append(first)
        slot = graph.call_function(
            torch.ops.aten.remainder.Scalar, (first, length)
        )
        chunk = graph.call_function(
            torch.ops.aten.div.Tensor_mode,
            (first, length),
            {"rounding_mode": "floor"},
        )
        base = graph.call_function(torch.ops.aten.mul.Tensor, (chunk, length))
        arange = graph.call_function(
            torch.ops.aten.arange.start_step,
            (0, length),
            {"dtype": torch.int64, "device": device},
        )
        offsets = graph.call_function(torch.ops.aten.add.Tensor, (base, arange))
        new_nodes += [slot, chunk, base, arange, offsets]
        slots = last = slot
        if tokens > 1:
            steps = graph.call_function(
                torch.ops.aten.arange.start_step,
                (0, tokens),
                {"dtype": torch.int64, "device": device},
            )
            slots = graph.call_function(
                torch.ops.aten.add.Tensor, (slot, steps)
            )
            last = graph.call_function(
                torch.ops.aten.add.Tensor, (slot, tokens - 1)
            )
            new_nodes += [steps, slots, last]
        pred = graph.call_function(torch.ops.aten.eq.Scalar, (last, length - 1))
        new_nodes.append(pred)
        for n in new_nodes:
            stamp(n, idx)
    # The write now fills the residual, which the end of the graph copies
    # back; the cache's own contents are what its readers read.
    back = written_back(graph, cache.target)
    idx.replace_all_uses_with(cache, delete_user_cb=lambda u: u is not back)
    idx.update_arg(0, residual_attr)
    idx.update_arg(1, [None] * dim + [slots])
    stamp(idx)
    back.update_arg(0, residual_attr)
    stamp(back)

    if attention:
        ((relayouts, consumer, reader, index),) = readers
        joined = _split_attention_operand(
            model,
            consumer,
            cache,
            idx,
            reader,
            index,
            relayouts,
            offsets,
            stamp,
        )
        _fold_chunk(model, cache, dim, idx, offsets, pred, joined, None, stamp)
        logger.info(
            f"Split {cache.target} into {length}-position chunks and a "
            "residual; the attention takes the residual as an operand"
        )
        return joined

    joined = [
        _join_residual(model, cache, idx, length, offsets, stamp, *join)
        for join in joins
    ]
    # The fold follows every read of the main cache.  The prompt store
    # zeroes the stored buffers past its chunks when a reader adds the
    # residual's values to the main cache's.
    order = {n: i for i, n in enumerate(graph.nodes)}
    last = max(joined, key=order.__getitem__)
    kinds = {join[-1] for join in joins}
    kind = "sum" if "sum" in kinds else "scores"
    _fold_chunk(model, cache, dim, idx, offsets, pred, last, kind, stamp)
    logger.info(
        f"Split {cache.target} into {length}-position chunks and a residual, "
        f"which {len(joins)} reader(s) join to the main attention "
        f"({', '.join(sorted(kinds))})"
    )
    return joined[0]


def _join_residual(
    model,
    cache,
    idx,
    length,
    offsets,
    stamp,
    relayouts,
    consumer,
    operand,
    axis_of,
    join,
):
    """Give attention matmul ``consumer`` the residual's half of the cache it
    reads: the same relayouts and matmul over the residual's ``length``
    positions, in full precision, right after the main matmul (so the
    quantizer counts them main, residual, main, residual within the layer),
    whose scores replace a window of the main scores (``join`` "scores")
    or whose output adds to the main one ("sum").  The main half reads the
    cache (``cache``, its ``get_attr``) where it read the write ``idx``,
    which now fills the residual; a matmul that read the write directly
    (no relayout: multi-head attention's values) keeps it.

    Returns:
        The node joining the two halves, which ``consumer``'s readers now
        read.
    """
    graph = model.graph
    remap = {cache: idx, idx: idx}
    lhs = _full_precision(consumer.args[0])
    with graph.inserting_before(consumer.next):
        for n in relayouts:
            remap[n] = _replay_relayout(
                graph, n, remap[n.args[0]], {axis_of[n]: length}
            )
            stamp(remap[n])
        if join == "sum":
            lhs = graph.call_function(
                torch.ops.aten.index_select.default, (lhs, -1, offsets)
            )
            stamp(lhs, consumer)
        if consumer.target is _MATMUL:
            residual_matmul = graph.node_copy(
                consumer, lambda a: remap.get(a, a)
            )
            residual_matmul.args = (lhs, remap[operand])
            stamp(residual_matmul)
        else:
            # Named as the copy of the unquantized matmul is.
            residual_matmul = graph.create_node(
                "call_function", _MATMUL, (lhs, remap[operand]), name="matmul"
            )
            stamp(residual_matmul, consumer)
        if join == "scores":
            joined = index_put_along(
                graph,
                consumer,
                len(_shape_of(consumer)) - 1,
                offsets,
                residual_matmul,
            )
        else:
            joined = graph.call_function(
                torch.ops.aten.add.Tensor, (consumer, residual_matmul)
            )
        stamp(joined, consumer)
    consumer.replace_all_uses_with(
        joined, delete_user_cb=lambda u: u is not joined
    )
    return joined


def quantizes_kv_cache(model: GraphModule, quantizer) -> bool:
    """Whether ``quantizer`` quantizes the attention's read of a KV cache,
    the condition for ``split_kv_cache``: only a cache stored quantized
    needs a full-precision residual.

    Annotates ``model`` and clears the annotations again; a cache is read
    quantized when an operand that views it -- through its write and
    single-operand relayouts such as a transpose or the GQA repeat -- takes
    a spec.

    Args:
        model: Decode graph from ``convert_and_export_with_cache``, its
            caches not yet split.
        quantizer: The quantizer ``prepare_pt2e`` will annotate ``model``
            with.

    Returns:
        True when a cache operand of an attention op is quantized.
    """
    quantizer.annotate(model)
    annotations = [
        n.meta.pop("quantization_annotation")
        for n in model.graph.nodes
        if "quantization_annotation" in n.meta
    ]
    caches = kv_caches(model)
    for annotation in annotations:
        for operand, qspec in annotation.input_qspec_map.items():
            if qspec is None:
                continue
            # A cache is what its write writes, and the input of each
            # relayout.
            while True:
                if (written := written_contents(operand)) is not None:
                    operand = written
                elif len(operand.all_input_nodes) == 1:
                    operand = operand.all_input_nodes[0]
                else:
                    break
            if operand.op == "get_attr" and operand.target in caches:
                return True
    return False


def split_kv_cache(
    model: GraphModule, residual_length: int, context_len: int
) -> int:
    """Split each KV cache of an exported graph into its completed chunks
    and a full-precision residual.

    The main cache buffer keeps only whole chunks of ``residual_length``
    positions, zeros above them; a residual buffer of ``residual_length``
    slots, in the cache's dtype, holds the chunk being filled, the token at
    position ``p`` in slot ``p mod residual_length``.

    In a decode graph the attention reads both: the residual's scores
    replace the main scores at the chunk's positions (``q @ K^T``) and its
    values add to the main ones (``P @ V``, over the same window of ``P``).
    After the attention has read the cache, chunk ``p // residual_length``
    of the main cache is rewritten: with the residual on the step that
    fills its last slot, with what it already holds otherwise.  A quantizer
    then annotates the main cache's read and leaves the residual alone; the
    lowering turns the rewrite into a conditional store of the quantized
    chunk.  Each node the split adds or retargets records in
    ``meta[WHOLE_CACHE_OP]`` the op it stands for in the unsplit graph,
    None for one added.  A step may write several consecutive positions --
    a speculative-decoding verification step -- at most ``residual_length``
    of them and never across a chunk boundary: they take consecutive
    residual slots and the chunk completes when the last one lands on its
    last slot.

    In a prefill graph whose attention reads the fresh keys and values, the
    cache write has no reader and is a prompt's, from position 0: its whole
    chunks go to the main cache and its tail to the residual's first slots.

    Args:
        model: The exported graph, its cache buffers loaded with
            ``context_len`` positions; rewritten in place.
        residual_length: Positions per chunk, a multiple of the quantizer's
            block size along the sequence.
        context_len: Positions already written in each cache.

    Returns:
        The number of caches split.

    Raises:
        ValueError: A cache is not a multiple of ``residual_length`` long,
            a read write does not reach a single attention matmul, or a
            step writes more positions than the residual holds.
    """
    graph = model.graph
    fake_mode = recorded_fake_mode(graph)
    # Its cache writes in the functional form ``transform()`` gives every
    # write, which the split code reads and writes.
    functionalize_buffer_writes(model)
    caches = kv_caches(model)

    def stamp(node, like=None):
        _stamp_fake(node, fake_mode, like)

    count = 0
    for idx in list(graph.nodes):
        if not _writes_buffer(idx) or idx.args[0].target not in caches:
            continue
        before = set(graph.nodes)
        if contents_readers(idx):
            relayouts, consumer = _attention_cone(idx)
            if consumer is None:
                raise ValueError(
                    f"{idx.args[0].target}: the cache write does not reach a "
                    "single attention matmul or attention node through "
                    "relayout ops"
                )
            if consumer.target in _ATTENTION_OPS:
                index = next(
                    i
                    for i in (1, 2)
                    if consumer.args[i] is idx or consumer.args[i] in relayouts
                )
            else:
                index = 1
            _split_one_cache(
                model,
                idx,
                residual_length,
                [(relayouts, consumer, consumer, index)],
                stamp,
                context_len,
            )
        else:
            _split_prompt_write(model, idx, residual_length, fake_mode)
        for n in graph.nodes:
            if n not in before:
                n.meta.setdefault(WHOLE_CACHE_OP, None)
        count += 1
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return count


def main_cache_reads(gm):
    """The reads of a split decode graph's main KV caches.

    Every KV cache (``kv_caches``) is written.  A split cache's main
    buffer is written only by the fold of a completed chunk, an
    ``index_put`` of a ``where``, and read apart from it; a residual,
    like an unsplit cache, takes each step's tokens straight from its
    write, and is no main cache.

    Returns:
        ``(reads, folded)``: ``(get_attr node, "key" or "value")`` of each
        read of a main cache, and the targets of the caches a fold writes,
        empty for a graph not split.
    """
    caches = kv_caches(gm)
    direct, folded, reads = set(), set(), []
    for node in gm.graph.nodes:
        if node.op != "get_attr" or node.target not in caches:
            continue
        writes = [
            user
            for user in node.users
            if _writes_buffer(user) and index_write(user)[0] is node
        ]
        for write in writes:
            if index_write(write)[3].target is torch.ops.aten.where.self:
                folded.add(node.target)
            else:
                direct.add(node.target)
        if not writes:
            reads.append((node, caches[node.target]))
    return [(n, kind) for n, kind in reads if n.target not in direct], folded


def _quantized_cache_read(caches, codes: Node):
    """``(write, quantize, relayouts)`` when ``codes``, an attention operand,
    is the output of a ``quantize_mx`` reading a write of a KV cache, one
    of ``caches`` (``kv_caches``), through relayouts (``_moves_above``,
    nearest the quantize first); else None."""
    if codes.target is not operator.getitem:
        return None
    q = codes.args[0]
    if q.target is not _QUANTIZE_MX:
        return None
    src, path, _ = _moves_above(q.args[0], tuple(q.args[2]), q.args[3])
    if not _writes_buffer(src) or written_buffer(src).target not in caches:
        return None
    return src, q, path


def _token_blocked(write: Node, q: Node) -> bool:
    """Whether ``q``'s blocks run along the positions ``write`` writes, more
    of them than a step writes, so a token lands mid-block."""
    rank = len(_shape_of(write))
    _, _, axes = _moves_above(q.args[0], tuple(q.args[2]), q.args[3])
    _, dim, index, _ = index_write(write)
    tokens = _shape_of(index)[0]
    return any(a % rank == dim for a in axes) and tokens < q.args[3]


def _stays_full_precision(model: GraphModule, cache: Node) -> bool:
    """Whether no pass may store ``cache`` quantized (``share_state``)."""
    return cache.target in model.meta.get(FULL_PRECISION_STATE, ())


def split_token_blocked_caches(model: GraphModule, lanes: int) -> int:
    """Split each KV cache of a quantized decode graph whose quantize needs
    whole blocks of positions into its completed chunks and a full-precision
    residual, as ``split_kv_cache`` splits a cache before quantization.

    A cache written a few positions at a time and read through a
    microscaling quantize whose blocks run along the positions cannot be
    stored quantized as it is written: a token lands mid-block.  Such a
    cache gets a residual of the lcm of ``lanes`` and every such read's
    block size, so each read's blocks tile it, and under flash attention,
    which takes one window for both, the layer's other cache splits with
    it.  Every attention read of the cache -- both matmuls, when keys and
    values share one cache -- reads the main cache through its quantize, as
    before, and the residual in full precision; the chunk's masked
    write-back follows the last of them, for
    ``fuse_quantize_dequantize_with_producer`` to make the cache write.  A
    graph already split, or whose writes fill whole blocks (a prompt), is
    left as it is.  The main cache keeps its contents; the residual starts
    empty.

    Args:
        model: Converted graph, shape-propagated; rewritten in place.
        lanes: The vector lanes, which a residual is a multiple of.

    Returns:
        The number of caches split.

    Raises:
        ValueError: As ``split_kv_cache`` raises.
        NotImplementedError: A split cache is also read other than through
            a microscaling attention operand, or by a flash attention
            beside another reader.
    """
    graph = model.graph
    caches = kv_caches(model)
    # Every quantized read of a cache write, by the write: ``(consumer,
    # quantize, relayouts)``.
    reads_of = {}
    found = {}
    for consumer in list(graph.nodes):
        if consumer.target is _SDPA_MX:
            operands = consumer.args[1:3]
        elif consumer.target is torch.ops.quantized_ops.matmul_mx.default:
            operands = consumer.args[1:2]
        else:
            continue
        reads = [_quantized_cache_read(caches, a) for a in operands]
        reads = [
            read
            for read in reads
            if read is not None
            and not _stays_full_precision(model, written_buffer(read[0]))
        ]
        for write, q, path in reads:
            reads_of.setdefault(write, []).append((consumer, q, path))
        blocked = [
            q.args[3]
            for write, q, _ in reads
            if not hasattr(model, f"{written_buffer(write).target}_residual")
            and _token_blocked(write, q)
        ]
        if not blocked:
            continue
        length = math.lcm(*blocked, lanes)
        # Flash attention splits a layer's key and value caches together.
        # A cache read by several consumers takes a residual that suits
        # every read.
        for write, _, _ in (
            reads if consumer.target is _SDPA_MX else reads[:1]
        ):
            found[write] = math.lcm(found.get(write, 1), length)

    def stamp(node, like=None):
        for key in ("nn_module_stack", "source_fn_stack"):
            if like is not None and key in like.meta:
                node.meta[key] = like.meta[key]
        propagate_shape(node, model)

    # A flash attention node is rebuilt by the split of its first cache.
    rebuilt = {}
    for write, length in found.items():
        readers = reads_of[write]
        served = {path[-1] if path else q for _, q, path in readers}
        for user in contents_readers(write):
            if user not in served:
                raise NotImplementedError(
                    f"{written_buffer(write).target}: {user.name} reads the "
                    "cache other than through a microscaling attention "
                    "operand, which a split cache cannot hand its residual"
                )
        joined = _split_one_cache(
            model,
            write,
            length,
            [
                (list(reversed(path)), rebuilt.get(consumer, consumer), q, 0)
                for consumer, q, path in readers
            ],
            stamp,
            None,
        )
        rebuilt[readers[0][0]] = joined
    if found:
        graph.eliminate_dead_code()
        graph.lint()
        model.recompile()
    return len(found)


def _same_quantize(model: GraphModule, a: Node, b: Node) -> bool:
    """Whether quantizes ``a`` and ``b`` give one result from one input: the
    same op and stored dtype, and every other argument of the same value (a
    constant scale, zero point or table compared by its contents)."""
    return a.args[0] is b.args[0] and _same_arguments(model, a, b, 1)


def _same_arguments(model: GraphModule, a: Node, b: Node, first: int) -> bool:
    """Whether quantizes ``a`` and ``b`` are the same op with the same stored
    dtype and the same arguments from position ``first`` on."""
    if a.target is not b.target or a.meta.get("dtype") != b.meta.get("dtype"):
        return False
    if len(a.args) != len(b.args) or a.kwargs.keys() != b.kwargs.keys():
        return False
    pairs = [*zip(a.args[first:], b.args[first:])]
    pairs += [(a.kwargs[key], b.kwargs[key]) for key in a.kwargs]
    for x, y in pairs:
        if x is y:
            continue
        constants = all(
            isinstance(v, Node) and v.op == "get_attr" for v in (x, y)
        )
        if not constants:
            if isinstance(x, Node) or isinstance(y, Node) or x != y:
                return False
            continue
        x_value, y_value = constant_value(model, x), constant_value(model, y)
        if x_value.dtype != y_value.dtype or x_value.shape != y_value.shape:
            return False
        # A table holds NaN codes, which equal each other here.
        if not torch.allclose(x_value, y_value, rtol=0, atol=0, equal_nan=True):
            return False
    return True


def _pick_each_output_once(node: Node) -> None:
    """Merges the ``getitem`` readers of ``node`` that take the same output, as
    another quantize merged into it leaves, into the first one."""
    if node.target not in _OUTPUT_NAMES:
        return
    first = {}
    for pick in sorted(node.users):
        kept = first.setdefault(pick.args[1], pick)
        if kept is not pick:
            pick.replace_all_uses_with(kept)
            node.graph.erase_node(pick)


def _has_scale_for_each(node: Node, dim: int) -> bool:
    """Whether quantize ``node`` has a scale or a zero point with several
    numbers along ``dim`` of its input: one for each position of a cache,
    which a token or a chunk written into the cache does not have."""
    rank = len(_shape_of(node.args[0]))
    for qparam in node.args[1:3]:
        if not isinstance(qparam, Node):
            continue
        along = dim % rank - rank + len(_shape_of(qparam))
        if along >= 0 and _shape_of(qparam)[along] > 1:
            return True
    return False


def _fold_quantize_into_cache(
    model: GraphModule, node: Node, formats: dict
) -> Optional[Node]:
    """Fold a quantize over a KV cache write into the cache itself.

    The write puts one token in; the quantize then sweeps all of it, every
    step.  Since each token's blocks are its own, quantizing at write time is
    the same arithmetic -- so the buffer is baked already quantized and the
    quantize moves onto the token the write carries.  The quantize returns its
    qparams beside the value, so the one cache buffer becomes one per output
    (``_OUTPUT_NAMES``), each with its own write.  A ``pad`` above the write
    folds in the same way: the buffer is baked wide, and only the token still
    pays for it.

    Only when the blocked axis is not the one the write indexes.  Otherwise a
    token lands mid-block and its block's qparams depend on tokens not yet
    written -- that is what ``split_kv_cache``'s residual is for.  A plain
    ``quantize`` with a constant scale folds whatever its axes, but one with
    a scale for each position stays, as the token has none of its own.  The
    stored format is recorded in ``formats`` by cache name
    (``CacheFormat``), for a prefill to fill the cache alike.

    Only when the quantize is the write's one reader, too.  The folded
    cache holds this quantize's outputs alone, and its full-precision
    contents are written no more.  A second quantize of the same value that
    is this one -- the same op, every argument of the same value -- is
    merged into it first, so keys and values sharing one cache, quantized
    alike, read one stored cache.  Any other reader of the write (a
    quantize that differs) still needs the full-precision contents, so
    such a cache stays as it is.

    Returns:
        The quantize the token now takes, or ``None`` if nothing folded.

    Raises:
        NotImplementedError: The write lands on contents other than the
            cache's own (a refill before it), which the bake would miss.
    """

    graph = model.graph
    idx, prelude = _cache_write_below(node)
    if idx is None:
        return None
    for other in list(node.args[0].users):
        if other is not node and _same_quantize(model, other, node):
            other.replace_all_uses_with(node)
            graph.erase_node(other)
            _pick_each_output_once(node)
    chain = [idx, *reversed(prelude), node]
    if any(
        contents_readers(value) != [reader]
        for value, reader in zip(chain, chain[1:])
    ):
        logger.debug(
            f"Skip folding {node}: the cache write has another reader."
        )
        return None

    plain = node.target is _QUANTIZE
    if plain:
        names, outs = ("full",), {0: node}
        blocked = get_arg_value(node, 3, "axes") or ()
    else:
        if any(u.target is not operator.getitem for u in node.users):
            return None
        names = _OUTPUT_NAMES[node.target]
        outs = {u.args[1]: u for u in node.users}
        blocked = node.args[2]

    rank = len(node.args[0].value.shape)
    base, dim, positions, token = index_write(idx)
    cache = written_buffer(idx)
    if base is not cache:
        raise NotImplementedError(
            f"{cache.target}: a quantized cache write over contents other "
            f"than the cache's own ({base.name}, a refill before it) is not "
            "folded into the cache"
        )
    if _stays_full_precision(model, cache):
        logger.debug(f"Skip folding {node}: several programs read the cache.")
        return None
    if any(a % rank == dim for a in blocked):
        # Blocked along the written axis a token lands mid-block, so the
        # cache cannot be baked whole.
        logger.debug(f"Skip folding {node}: blocked along the written axis.")
        return None
    if plain and _has_scale_for_each(node, dim):
        logger.warning(
            f"{node}: not folded into {cache.target}: it has a scale for each "
            "position, and the token is not quantized by that of its own yet"
        )
        return None

    q_args = node.args[1:]

    # Bake the cache: the same pad + quantize, run once, on its contents.
    baked = fetch_attr(model, cache.target)
    for op in reversed(prelude):
        baked = _run(model, op, baked)
    baked_outputs = _run(model, node, baked)
    if plain:
        baked_outputs = (baked_outputs,)

    with graph.inserting_before(node):
        buffers = {
            i: create_getattr_from_value(
                model, graph, f"{cache.target}_{name}", baked_outputs[i]
            )
            for i, name in enumerate(names)
        }
        for buffer in buffers.values():
            propagate_shape(buffer, model)

        # The token pays for the pad and the quantize now, in its own right.
        for op in reversed(prelude):
            token = graph.call_function(op.target, (token, *op.args[1:]))
            propagate_shape(token, model)

        new_q = graph.call_function(node.target, (token, *q_args), node.kwargs)
        new_q.meta = {
            k: copy.deepcopy(v) if k != "val" else v
            for k, v in node.meta.items()
            if k != "val"
        }
        propagate_shape(new_q, model)

    # One write per output, into the buffer that now holds it.
    for i, old in outs.items():
        with graph.inserting_before(node):
            part = new_q
            if not plain:
                part = graph.call_function(operator.getitem, (new_q, i))
                _typed(model, part, old.meta.get("dtype", None))
            written = index_put_along(graph, buffers[i], dim, positions, part)
            _typed(model, written, old.meta.get("dtype", None))
        buffers[i].meta["dtype"] = old.meta.get("dtype", None)
        old.replace_all_uses_with(written)
        write_back(model, buffers[i], written)
    if not prelude:
        formats[cache.target] = [
            CacheFormat(
                cache=cache.target,
                dim=dim,
                op=node.target,
                args=tuple(q_args),
                dtype=node.meta.get("dtype"),
                part_dtypes={
                    i: old.meta.get("dtype") for i, old in outs.items()
                },
                buffers=buffers,
                scale_qmap=None,
                zero_tail=False,
                residual=None,
                residual_buffer=None,
                branch=None,
            )
        ]

    # The cache is written no more: its copy back goes, then the cone of
    # the old write, users first.
    graph.erase_node(written_back(graph, cache.target))
    for n in dict.fromkeys([*outs.values(), node, *prelude, idx, base]):
        if not n.users:
            graph.erase_node(n)
    return new_q


class _FoldBranch:
    """The branches of a split cache's fold, lowered to a ``torch.cond``:
    the decode emitter of ``_store_chunk``.

    On a chunk-completing step the ``true`` branch quantizes the residual
    and writes the outputs into the baked cache buffers' contents at the
    chunk's own entries; the ``false`` branch leaves them as they are.
    Both take the same operands, positionally: a top-level node the
    ``true`` branch reads gets a placeholder in each (``placeholder``).
    Both return the written buffers' contents, which the top-level graph
    copies back into the buffers (``write_back``).  Nodes are built in the
    ``true`` graph ahead of its output and shape-propagated as they are
    made.
    """

    def __init__(self, model: GraphModule, cache: str, chunk_index: Node):
        self.model = model
        self.cache = cache
        self.chunk_index = chunk_index
        self.operands = []
        self.placeholders = {}
        self.offsets = {}
        self.cond = None
        self.true = GraphModule(torch.nn.Module(), Graph())
        self.false = GraphModule(torch.nn.Module(), Graph())
        self.outputs = [g.graph.output((0,)) for g in (self.true, self.false)]
        # Each written buffer's contents in the ``true`` branch.
        self.contents = {}
        self.last_placeholder = [None, None]
        self.handles = []
        for prefix, branch in (
            ("true_graph", self.true),
            ("false_graph", self.false),
        ):
            name = get_new_node_name_with_prefix(prefix)(model)
            setattr(model, name, branch)
            self.handles.append(name)

    @property
    def graph(self) -> Graph:
        return self.true.graph

    def placeholder(self, node: Node) -> Node:
        """``node``, a top-level node, as the ``true`` branch reads it."""
        if node not in self.placeholders:
            self.operands.append(node)
            made = []
            for k, branch in enumerate((self.true, self.false)):
                anchor = self.last_placeholder[k]
                with (
                    branch.graph.inserting_after(anchor)
                    if anchor is not None
                    else branch.graph.inserting_before(self.outputs[k])
                ):
                    made.append(branch.graph.placeholder(node.name))
                made[k].meta["dtype"] = node.meta.get("dtype")
                set_node_value(made[k], node.value)
                self.last_placeholder[k] = made[k]
            self.placeholders[node] = made
        return self.placeholders[node][0]

    def arguments(self, args) -> tuple:
        """``args`` as the branch takes them: a top-level node becomes its
        placeholder, anything else passes as is."""
        return tuple(
            self.placeholder(a) if isinstance(a, Node) else a for a in args
        )

    def quantized(self, fmt, chunk: Node) -> Optional[Node]:
        """None: the residual is quantized by the fold alone."""
        return None

    def call(self, target, args, dtype=None, kwargs=None) -> Node:
        """A node computed in the ``true`` branch, stamped with its value."""
        with self.graph.inserting_before(self.outputs[0]):
            node = self.graph.call_function(target, args, kwargs)
        return _typed(self.true, node, dtype)

    def store(self, source: Node, buffer: Node, axis: int) -> Node:
        """Write ``source``, a chunk-sized branch value, into the contents
        of ``buffer``, a baked cache buffer, at the chunk's own entries
        along ``axis``: the ``span`` entries from ``chunk_index * span``,
        ``span`` being the entries a chunk covers there."""
        span = source.value.shape[axis]
        if span not in self.offsets:
            start = self.call(
                operator.mul, (self.placeholder(self.chunk_index), span)
            )
            end = self.call(operator.add, (start, span))
            self.offsets[span] = self.call(
                torch.ops.aten.arange.start_step,
                (start, end, 1),
                dtype=None,
                kwargs={
                    "dtype": torch.int64,
                    # The buffer itself: ShapeProp's value may be a copy
                    # elsewhere.
                    "device": fetch_attr(self.model, buffer.target).device,
                },
            )
        base = self.contents.get(buffer) or self.placeholder(buffer)
        with self.graph.inserting_before(self.outputs[0]):
            written = index_put_along(
                self.graph, base, axis, self.offsets[span], source
            )
        self.contents[buffer] = _typed(
            self.true, written, buffer.meta.get("dtype")
        )
        return written

    def place(self, predicate, before: Node) -> None:
        """Put the ``cond`` running the branches on ``predicate`` into the
        top-level graph, before ``before``."""
        graph = self.model.graph
        with graph.inserting_before(before):
            handles = [graph.get_attr(name) for name in self.handles]
            for handle in handles:
                propagate_shape(handle, self.model)
            self.cond = graph.call_function(_COND, (predicate, *handles, ()))
        # Scoped like a bufferized nest, so its branch nodes get model-wide
        # unique names and it lands in the layer table as the cache's fold.
        self.cond.meta["scope"] = (f"{self.cache}_fold", None)
        set_node_value(self.cond, (0,))
        self.bind()

    def bind(self) -> None:
        """Hand the ``cond`` the operands the branches take now, dropping
        a placeholder nothing reads any more."""
        for node, made in list(self.placeholders.items()):
            if made[0].users:
                continue
            for k, branch in enumerate((self.true, self.false)):
                if self.last_placeholder[k] is made[k]:
                    self.last_placeholder[k] = made[k].prev
                    if self.last_placeholder[k].op != "placeholder":
                        self.last_placeholder[k] = None
                branch.graph.erase_node(made[k])
            del self.placeholders[node]
            self.operands.remove(node)
        self.cond.args = (*self.cond.args[:3], tuple(self.operands))
        if self.contents:
            self.return_contents()

    def return_contents(self) -> None:
        """Make both branches return the written buffers' contents -- the
        ``true`` branch's writes, the ``false`` branch's placeholders as
        they came in -- and the top-level graph copy each back into its
        buffer."""
        buffers = list(self.contents)
        self.outputs[0].args = (tuple(self.contents[b] for b in buffers),)
        self.outputs[1].args = (
            tuple(self.placeholders[b][1] for b in buffers),
        )
        values = tuple(self.contents[b].value for b in buffers)
        set_node_value(self.cond, values)
        graph = self.model.graph
        last = self.cond
        for k, buffer in enumerate(buffers):
            with graph.inserting_after(last):
                contents = graph.call_function(operator.getitem, (self.cond, k))
            contents.meta["dtype"] = buffer.meta.get("dtype")
            set_node_value(contents, values[k])
            write_back(self.model, buffer, contents)
            last = contents


@dataclass
class _Reencode:
    """How a stored chunk is re-encoded for the fused dequantize the
    attention reads (``_fold_reencode``): the chunk is dequantized by
    ``dequantize`` with ``dequantize_args`` after its codes and qparams,
    re-encoded by ``quantize`` with ``quantize_args`` after its input, and
    its fused scale -- the affine scale over the block scale, rounded
    through the format's ``scale_qmap`` with ``unit`` as the scale --
    zero point and block scale, the last repeated per column along
    ``column`` unless None, are stored into ``buffers``.
    """

    dequantize: object
    dequantize_args: tuple
    quantize: object
    quantize_args: tuple
    dtype: tuple
    unit: Optional[Node]
    column: Optional[int]
    buffers: List[Node]


@dataclass
class CacheFormat:
    """How a split KV cache stores a chunk quantized: the description both
    the decode graph's fold and the prefill's prompt store emit their ops
    from (``_store_chunk``).  A cache is stored in one format per distinct
    quantized read of it (``meta["cache_formats"]`` lists them by cache);
    the formats of one cache share its residual and fold.

    ``op`` quantizes a full-precision chunk with ``args`` after its input,
    returning ``dtype``; ``buffers`` are the baked buffers each output
    index is stored into, by its ``part_dtypes``; ``scale_qmap`` the table
    its scale rounds through, or None; ``reencode`` how the attention's
    fused read changes the stored qparams, or None.  ``zero_tail`` says the
    attention adds the residual's values to the main cache's, so a prompt
    must zero the main buffers past its chunks.  ``residual`` is the decode
    graph's residual write, ``residual_buffer`` the buffer it is written
    into, read when the decode graph's ops are compiled away (a prefill
    lowered after the decode is compiled), and ``branch`` its fold's
    emitter; all None for a cache quantized as it is written, with no
    residual.
    """

    cache: str
    dim: int
    op: object
    args: tuple
    dtype: object
    part_dtypes: Dict[int, object]
    buffers: Dict[int, Node]
    scale_qmap: Optional[Node]
    zero_tail: bool
    residual: Optional[Node]
    residual_buffer: Optional[Node]
    branch: Optional[_FoldBranch]
    reencode: Optional[_Reencode] = None

    def __deepcopy__(self, memo):
        # It names nodes of the graph it was read from; a copy of that graph
        # shares the description rather than copying those nodes.
        return self


def _fold_write(graph: Graph, target: str) -> Optional[Node]:
    """The masked write-back ``split_kv_cache`` left on cache ``target``:
    ``index_put(cache, [.., offsets], where(pred, residual, window))``."""
    for n in graph.nodes:
        if not _writes_buffer(n):
            continue
        _, _, _, value = index_write(n)
        cache = written_buffer(n)
        if (
            cache.target == target
            and isinstance(value, Node)
            and value.target is torch.ops.aten.where.self
        ):
            return n
    return None


def _is_split_cache(graph: Graph, node) -> bool:
    """Whether ``node`` reads a main KV cache ``split_kv_cache`` left a fold
    on -- the buffer a dynamic quantize on the read folds into."""
    return (
        isinstance(node, Node)
        and node.op == "get_attr"
        and _fold_write(graph, node.target) is not None
    )


def _fold_quantize_into_split_cache(
    model: GraphModule, node: Node, folds: dict
) -> bool:
    """Fold a quantize (``quantize_affine``, ``quantize_mx`` or a plain
    ``quantize``) over a split KV cache into the cache.

    The quantize sweeps the whole main cache every step, though only whole,
    block-aligned chunks are ever written into it.  So the buffer is baked
    quantized once, into one buffer per quantize output
    (``<cache>_scale`` [/ ``_zero_point``] / ``_full``; a plain quantize has
    its codes alone, ``_full``), the read path takes those, and the fold's
    ``cond`` quantizes the residual instead -- ``R`` positions, on the
    completing step only -- storing its outputs into the baked buffers at
    the chunk's entries.  The chunk's blocks are its own because ``R`` is a
    multiple of the block size, and a plain quantize's scale is a constant,
    so this is the arithmetic the sweep did, on the chunk alone.

    A cache read through several quantizes -- keys and values sharing one
    cache, blocked along different axes -- is stored in each one's format,
    by one fold: the formats share its ``cond`` and residual, and the
    masked write-back of the full-precision cache goes once no read of the
    main cache is left.

    Returns:
        ``True`` if ``node`` read a split cache and was folded.

    Raises:
        ValueError: The residual is not a whole number of blocks long.
        RuntimeError: The main cache already holds data where this step's
            fold lands, i.e. the graph was run past a fold before
            ``transform``.
    """
    graph = model.graph
    cache = node.args[0]
    if not isinstance(cache, Node) or cache.op != "get_attr":
        return False
    write = _fold_write(graph, cache.target)
    if write is None:
        return False
    # A plain quantize returns its codes alone; the others return their
    # qparams beside the value, each read through a getitem.
    plain = node.target is _QUANTIZE
    if plain:
        names, outs = ("full",), {0: node}
    else:
        if any(u.target is not operator.getitem for u in node.users):
            return False
        names = _OUTPUT_NAMES[node.target]
        outs = {u.args[1]: u for u in node.users}

    _, dim, offsets, folded = index_write(write)
    if plain and _has_scale_for_each(node, dim):
        logger.warning(
            f"{node}: not folded into {cache.target}: it has a scale for each "
            "position, and a chunk is not quantized by those of its own yet"
        )
        return False
    residual = folded.args[1]
    length = residual.value.shape[dim]
    block_size = get_arg_value(node, 4, "block_size") if plain else node.args[3]
    if block_size is not None and length % block_size:
        raise ValueError(
            f"{cache.target}: a {length}-position residual is not a whole "
            f"number of {block_size}-wide blocks"
        )
    # The offsets are real only when folded from a constant; in a fake
    # propagation nothing has run the graph past a fold, so there is
    # nothing to check.
    contents = fetch_attr(model, cache.target)
    chunk = (
        constant_value(model, offsets)
        if isinstance(offsets, Node) and offsets.op == "get_attr"
        else offsets.value
    )
    if not isinstance(chunk, FakeTensor):
        chunk = chunk.to(contents.device)
        if contents.index_select(dim, chunk).abs().sum() != 0:
            raise RuntimeError(
                f"{cache.target} already holds data at the chunk this step "
                "folds: the graph was run past a fold before transform"
            )

    baked = _run(model, node, contents)
    if plain:
        baked = (baked,)
    with graph.inserting_before(node):
        buffers = {
            i: create_getattr_from_value(
                model, graph, f"{cache.target}_{name}", baked[i]
            )
            for i, name in enumerate(names)
        }
    for i, old in outs.items():
        _typed(model, buffers[i], old.meta.get("dtype"))
        old.replace_all_uses_with(buffers[i])

    # A cache read in two formats (keys and values sharing it) folds once
    # per format, into one fold: each format's buffers take the completed
    # chunk on the same steps.
    shared = next((f for f in folds.values() if f.cache == cache.target), None)
    if shared is not None:
        branch = shared.branch
    else:
        branch = _new_fold_branch(model, cache, write, offsets, folded, length)
    fold = CacheFormat(
        cache=cache.target,
        dim=dim,
        op=node.target,
        args=tuple(node.args[1:]),
        dtype=node.meta.get("dtype"),
        part_dtypes={i: outs[i].meta.get("dtype") for i in outs},
        buffers=buffers,
        scale_qmap=(
            get_arg_value(node, 6, "scale_qmap")
            if node.target is _QUANTIZE_AFFINE
            else None
        ),
        zero_tail=write.meta.get(RESIDUAL_JOIN) == "sum",
        residual=residual,
        residual_buffer=written_buffer(residual),
        branch=branch,
    )
    folds[buffers[len(names) - 1].target] = fold

    # The main cache is written no more once nothing reads it: no op but
    # the fold's own reads the cache, through any ``get_attr`` of it, and
    # none but the copy storing the write-back at the end of the graph
    # reads the write-back.  Then the write-back goes, with its own reads
    # -- the ``where``, the window it selects from the cache, the handles
    # on the cache -- and that copy, then the quantize and its outputs.
    handle = write.args[0]
    # The copy may name the cache through another ``get_attr`` than the
    # handle (a later functionalization names a buffer by the first one it
    # meets), so it is found by the buffer it stores into.
    stored = written_back(graph, cache.target)
    own = {write, folded, folded.args[2], node, stored}
    reads = [
        user
        for read in graph.find_nodes(op="get_attr", target=cache.target)
        for user in read.users
        if user not in own
    ]
    reads += [user for user in write.users if user is not stored]
    if not reads:
        if stored is None or stored.args[1] is not write:
            raise NotImplementedError(
                f"{cache.target}: the end of the graph does not store the "
                "fold's write-back into the cache"
            )
        dead = (
            folded,
            folded.args[2],
            handle,
            stored.args[0],
            *outs.values(),
            node,
        )
        graph.erase_node(stored)
        graph.erase_node(write)
        for n in dict.fromkeys(dead):
            if not n.users:
                graph.erase_node(n)
    else:
        for n in (*outs.values(), node):
            if not n.users:
                graph.erase_node(n)
    logger.info(
        f"Folded {cache.target}: baked quantized, {length}-position chunks "
        "quantized on their fold"
    )
    return True


def _new_fold_branch(model, cache, write, offsets, folded, length):
    """The branch of split cache ``cache``'s fold, placed on the step that
    completes a chunk: the chunk index and the completing-step predicate,
    computed as control-processor scalars from the masked write-back
    ``write`` of ``folded``, ``where(pred, residual, window)``, at
    ``offsets``, ``length`` positions a chunk."""
    graph = model.graph

    # The chunk index and the completing-step predicate as control-
    # processor scalars.  ``scalarize_single_elements`` has usually
    # already made the offsets an ``arange`` from ``c * R``; otherwise
    # the chunk index is read out, as the predicate is.
    with graph.inserting_before(write):
        if offsets.target is torch.ops.aten.arange.start_step:
            chunk_index = graph.call_function(
                operator.floordiv, (offsets.args[0], length)
            )
            new_nodes = (chunk_index,)
        else:
            first = graph.call_function(_SLICE, (offsets, 0, 0, 1))
            chunk_tensor = graph.call_function(
                torch.ops.aten.div.Tensor_mode,
                (first, length),
                {"rounding_mode": "floor"},
            )
            chunk_index = graph.call_function(
                torch.ops.aten._local_scalar_dense.default, (chunk_tensor,)
            )
            new_nodes = (first, chunk_tensor, chunk_index)
        predicate = graph.call_function(
            torch.ops.aten._local_scalar_dense.default, (folded.args[0],)
        )
        new_nodes = (*new_nodes, predicate)
        for n in new_nodes:
            propagate_shape(n, model)

    branch = _FoldBranch(model, cache.target, chunk_index)
    branch.place(predicate, before=write)
    return branch


def _move_mx_quantize_to_producer(
    model: GraphModule, node: Node, folds: dict
) -> Optional[Node]:
    """Move a ``quantize_mx`` up to the op that produces its input.

    It crosses the relayout ops feeding it.  Those ops change no element, so
    quantizing above them is the same arithmetic.  It pays in three ways: the
    producer and the quantize form one kernel when the producer holds whole
    blocks, so the narrow value is what goes through DRAM and the relayout
    ops; above a broadcast fewer elements are quantized; and a quantize that
    lands on a KV cache is baked into the cache write.  The walk halts at an
    op it may not cross (``_moves_above``), and the quantize stays where none
    of the three applies.

    The op returns its qparams beside the value (``_OUTPUT_NAMES``): the value
    keeps the relayout ops it was moved over and each qparam gets a replayed
    copy of them.  It is never forked over a ``cat``, which can move the axis
    the blocks run along.

    A cache a plain quantize was folded into (``folds``) still counts as that
    quantize, a place to move to.

    Returns:
        The quantize moved above the relayouts, or None if it stays.
    """

    graph = model.graph
    if any(u.target is not operator.getitem for u in node.users):
        return None
    outs = {u.args[1]: u for u in node.users}
    value_index = len(_OUTPUT_NAMES[node.target]) - 1
    if value_index not in outs:
        return None

    block_size = node.args[3]
    src, path, src_axes = _moves_above(node.args[0], node.args[2], block_size)
    if not path:
        return None

    # The move is kept only where it pays: onto a compute op (one kernel),
    # across a broadcast (fewer elements quantized), or onto a KV cache (baked).
    # A block axis holding a partial block is padded between the compute op
    # and the quantize, which no kernel holds, so the two stay apart.
    # TODO: this check is not robust; kernel fusion, which prices a grouping,
    # should decide it.
    shape = _shape_of(src)
    joins_producer = is_compute_op(src) and all(
        shape[axis] % block_size == 0 for axis in src_axes
    )
    fold = folds.get(src.target)
    if (
        not joins_producer
        and not any(n.target in _BROADCAST_OPS for n in path)
        and not _is_split_cache(graph, src)
        and (fold is None or fold.op is not _QUANTIZE)
    ):
        logger.debug(f"Skip moving {node}: the move pays nowhere.")
        return None

    new = _copy_quantize_after(model, node, src, src_axes)

    def unpack(i: int) -> Node:
        """Output ``i`` of the moved quantize.  ``quantize_mx``'s ``dtype`` is
        the *pair* it returns, so each output takes its own element of it -- the
        one the ``getitem`` it replaces carried."""
        out = graph.call_function(operator.getitem, (new, i))
        return _typed(model, out, outs[i].meta.get("dtype", None))

    # The value keeps the relayout ops it was moved over: rewire them onto it.
    with graph.inserting_before(path[-1]):
        value = unpack(value_index)
    path[-1].replace_input_with(src, value)
    for n in reversed(path):
        propagate_shape(n, model)
    _annotate(path, outs[value_index])
    outs[value_index].replace_all_uses_with(path[0])

    # A qparam is one element per block, so it needs its own copy of them.
    for i, old in outs.items():
        if i == value_index:
            continue
        with graph.inserting_before(node):
            cur = _replay_path(
                model,
                unpack(i),
                path[::-1],
                node.args[2],
                block_size,
                old.meta.get("dtype", None),
            )
        old.replace_all_uses_with(cur)

    return new


def _run(model: GraphModule, node: Node, *args):
    """``node``'s op on real tensors: ``args`` in place of its leading
    operands, the rest read from the buffers they name."""

    def load(a):
        return map_arg(a, lambda n: fetch_attr(model, n.target))

    return node.target(
        *args, *load(node.args[len(args) :]), **load(node.kwargs)
    )


def _per_block(t, axes, block_size):
    """One entry of ``t`` per block of ``block_size`` along each of
    ``axes``.  When ``block_size`` is ``None``, one entry per channel
    along ``axes`` (size 1 along the other dims), or a single entry when
    there are none."""
    if block_size is None:
        if not axes:
            return t.reshape(-1)[0]
        return t[
            tuple(slice(None) if a in axes else slice(1) for a in range(t.ndim))
        ]
    return t[
        tuple(
            slice(None, None, block_size) if a in axes else slice(None)
            for a in range(t.ndim)
        )
    ]


def _stored(model: GraphModule, prefix: str, value, dtype) -> Node:
    """A ``get_attr`` of a new buffer holding ``value``, typed ``dtype``."""
    node = create_getattr_from_value(
        model, model.graph, prefix, value.contiguous()
    )
    return _typed(model, node, dtype)


def _gqa_repeat(path):
    """``(head axis, group)`` of a GQA ``repeat_kv`` on ``path``, the head
    axis in ``q``'s input layout: an ``expand`` broadcasting one dim
    ``group`` times, which a later relayout merges into the dim before it.
    ``None`` without one."""
    for k, n in enumerate(path):
        if n.target is not _EXPAND:
            continue
        sizes = zip(_shape_of(n.args[0]), _shape_of(n))
        grown = [i for i, (a, b) in enumerate(sizes) if a != b]
        if len(grown) != 1 or grown[0] == 0:
            return None
        head = grown[0] - 1
        for m in path[k + 1 :]:
            head = _map_dim_to_output(m, head)
            if head is None:
                return None
        return head, _shape_of(n)[grown[0]]
    return None


def _stored_per_kv_head(model, prefix, value, dtype, gqa) -> Node:
    """``value`` stored as a buffer, as the graph reads it.  When it repeats
    exactly over each group of ``gqa = (head axis, group)`` heads, it is
    stored once per KV head and broadcast back by
    ``unsqueeze -> expand -> reshape``."""
    if (
        gqa is not None
        and value.ndim > gqa[0]
        and value.shape[gqa[0]] % gqa[1] == 0
    ):
        head, group = gqa
        grouped = value.unflatten(head, (-1, group))
        base = grouped.narrow(head + 1, 0, 1)
        if torch.equal(grouped, base.expand_as(grouped)):
            node = _stored(model, prefix, base.squeeze(head + 1), dtype)
            for target, arg in (
                (_UNSQUEEZE, head + 1),
                (_EXPAND, list(grouped.shape)),
                (_RESHAPE, list(value.shape)),
            ):
                node = model.graph.call_function(target, (node, arg))
                _typed(model, node, dtype)
            return node
    return _stored(model, prefix, value, dtype)


def _fold_reencode(model, fold, d, q, axes, column, buffers) -> None:
    """Make split-cache ``fold`` store its chunk as the fused pair reads it.

    The chunk's affine scale and zero point are no longer stored as they
    are.  The chunk is dequantized like ``d``, re-encoded like ``q`` along
    ``axes`` (cache layout), and ``buffers`` -- the fused scale, zero point
    and block scale ``get_attr`` -- take the chunk's fused scale (the
    affine scale over the block scale, rounded through ``fold.scale_qmap``
    when there is one), its zero point, and its block scale, repeated per
    column along ``column`` unless that is ``None``.
    """
    unit = None
    if fold.scale_qmap is not None:
        with model.graph.inserting_before(fold.branch.cond):
            unit = _stored(
                model,
                f"{fold.cache}_unit_scale",
                fetch_attr(model, buffers[0].target).new_ones(1),
                None,
            )
    fold.reencode = _Reencode(
        dequantize=d.target,
        dequantize_args=tuple(d.args[3:]),
        quantize=q.target,
        quantize_args=(q.args[1], axes, *q.args[3:]),
        dtype=q.meta["dtype"],
        unit=unit,
        column=column,
        buffers=list(buffers),
    )


def _repeat(emit, x: Node, axis: int, block_size: int, dtype):
    """``x``, a value of ``emit``, with each entry repeated ``block_size``
    times along ``axis``."""
    shape = list(x.value.shape)
    shape[axis] *= block_size
    sizes = [-1] * (len(shape) + 1)
    sizes[axis + 1] = block_size
    x = emit.call(_UNSQUEEZE, (x, axis + 1), dtype)
    x = emit.call(_EXPAND, (x, sizes), dtype)
    return emit.call(_RESHAPE, (x, shape), dtype)


def _store_chunk(fmt: CacheFormat, emit, chunk: Node) -> None:
    """Emit through ``emit`` the ops storing ``chunk``, a full-precision run
    of whole chunks of ``fmt.cache``, into the stored buffers.

    ``emit`` is the decode fold's ``_FoldBranch``, where ``chunk`` is the
    residual and the stores land at the completing chunk's entries, or a
    prefill's ``_PromptStore``, where ``chunk`` is the prompt's whole
    chunks and the stores land from entry 0.  Both take ``call(target,
    args, dtype)``, ``arguments(args)`` for the format's constants,
    ``quantized(fmt, chunk)`` for a quantize of the chunk the graph has
    already, and ``store(source, buffer, axis)``.  The chunk is quantized
    by the format's op unless the graph quantizes it so already -- the
    attention's own quantize of the fresh keys or values, whose outputs
    then feed the stores too; without a re-encode its outputs are stored
    as they are, with one the codes are stored and the re-encoded qparams
    follow (``_Reencode``).
    """
    quantized = emit.quantized(fmt, chunk)
    if quantized is None:
        quantized = emit.call(
            fmt.op, (chunk, *emit.arguments(fmt.args)), dtype=fmt.dtype
        )
    if fmt.op is _QUANTIZE:
        parts = {0: quantized}
    else:
        outs = {
            u.args[1]: u
            for u in quantized.users
            if u.target is operator.getitem
        }
        parts = {
            i: outs.get(i) or emit.call(operator.getitem, (quantized, i), dtype)
            for i, dtype in sorted(fmt.part_dtypes.items())
        }
    if fmt.reencode is None:
        for i, part in parts.items():
            emit.store(part, fmt.buffers[i], fmt.dim)
        return
    re = fmt.reencode
    scale, zero_point, codes = (parts[i] for i in range(3))
    emit.store(codes, fmt.buffers[2], fmt.dim)
    decoded = emit.call(
        re.dequantize,
        (codes, scale, zero_point, *emit.arguments(re.dequantize_args)),
    )
    reencoded = emit.call(
        re.quantize, (decoded, *emit.arguments(re.quantize_args)), re.dtype
    )
    block_size = re.quantize_args[2]
    scale_dtype = re.dtype[0]
    block_scale = emit.call(operator.getitem, (reencoded, 0), scale_dtype)
    # Divide by broadcasting: each blocked axis of the affine scale splits
    # into (blocks, block_size) and the block scale's into (blocks, 1).
    scale_shape = list(scale.value.shape)
    split_scale_shape = []
    split_block_shape = []
    for axis, (size, blocks) in enumerate(
        zip(scale_shape, block_scale.value.shape)
    ):
        if size == blocks:
            split_scale_shape.append(size)
            split_block_shape.append(blocks)
            continue
        if size != blocks * block_size:
            raise NotImplementedError(
                f"{fmt.cache}: axis {axis} of the affine scale has {size} "
                f"entries, not {blocks} whole blocks of {block_size}"
            )
        split_scale_shape += [blocks, block_size]
        split_block_shape += [blocks, 1]
    fused_dtype = re.buffers[0].meta["dtype"]
    split_scale = emit.call(
        _RESHAPE, (scale, split_scale_shape), scale.meta.get("dtype")
    )
    split_block_scale = emit.call(
        _RESHAPE, (block_scale, split_block_shape), scale_dtype
    )
    fused = emit.call(
        torch.ops.aten.div.Tensor,
        (split_scale, split_block_scale),
        fused_dtype,
    )
    fused = emit.call(_RESHAPE, (fused, scale_shape), fused_dtype)
    if fmt.scale_qmap is not None:
        fused = emit.call(
            _QUANTIZE,
            (
                fused,
                *emit.arguments((re.unit, None, None, None, fmt.scale_qmap)),
            ),
            fused_dtype,
        )
    if re.column is not None:
        block_scale = _repeat(
            emit, block_scale, re.column, block_size, scale_dtype
        )
    for source, buffer in zip((fused, zero_point, block_scale), re.buffers):
        emit.store(source, buffer, fmt.dim)


class _PromptStore:
    """The prefill emitter of ``_store_chunk``: its ops go at the top level
    of the prefill graph before ``before``, the stores into the decode
    graph's own buffers, registered on the prefill module under the decode
    graph's names so both programs hold one tensor.  A constant of the
    decode graph becomes the prefill's own copy.  Values are stamped fake,
    so no store executed during shape propagation reaches a buffer.

    Args:
        model: The prefill graph module.
        before: The node the emitted ops go before.
    """

    def __init__(self, model: GraphModule, before: Node) -> None:
        self.model = model
        self.before = before
        self.constants = {}
        self.buffers = {}
        # Each written buffer's contents, by name.
        self.contents = {}
        self.offsets = {}

    def constant(
        self, prefix: str, value: torch.Tensor, dtype=None, producer=None
    ) -> Node:
        """``value`` as a new buffer of the prefill, named after ``prefix``;
        ``producer``, a graph computing it, is kept on the node."""
        with self.model.graph.inserting_before(self.before):
            node = create_getattr_from_value(
                self.model, self.model.graph, prefix, value, producer
            )
        node.meta["dtype"] = dtype
        set_node_value(node, fake_like(fetch_attr(self.model, node.target)))
        return node

    def placeholder(self, node: Node) -> Node:
        """``node``, a constant of the decode graph, as a copy of its own."""
        if node not in self.constants:
            value = fetch_attr(node.graph.owning_module, node.target)
            self.constants[node] = self.constant(node.target, value)
        return self.constants[node]

    def arguments(self, args) -> tuple:
        return tuple(
            self.placeholder(a) if isinstance(a, Node) else a for a in args
        )

    def _same(self, mine, theirs) -> bool:
        """Whether an argument of the prefill's op equals one of the format's:
        a literal, or a constant of equal contents."""
        if isinstance(mine, Node) != isinstance(theirs, Node):
            return False
        if not isinstance(mine, Node):
            return mine == theirs
        if mine.op != "get_attr" or theirs.op != "get_attr":
            return False
        a = fetch_attr(self.model, mine.target)
        b = fetch_attr(theirs.graph.owning_module, theirs.target)
        # Bit for bit: a lookup table holds NaN entries.
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.shape == b.shape
            and a.dtype == b.dtype
            and torch.equal(
                a.contiguous().reshape(-1).view(torch.uint8),
                b.contiguous().reshape(-1).view(torch.uint8),
            )
        )

    def quantized(self, fmt, chunk: Node) -> Optional[Node]:
        """The prefill's own quantize of ``chunk`` by the format's op with
        the format's settings -- its attention's -- or None.  The stores go
        after it and after its outputs read so far.  A quantize blocked
        along the positions is not reused: fused into the GEMM producing
        ``chunk``, its scale tile of a partial last token tile is not yet
        stored right, so the store quantizes the chunk itself."""
        if fmt.op is _QUANTIZE_MX:
            rank = chunk.value.ndim
            if any(a % rank == fmt.dim for a in fmt.args[1]):
                return None
        for user in chunk.users:
            if (
                user.target is fmt.op
                and len(user.args) == len(fmt.args) + 1
                and all(map(self._same, user.args[1:], fmt.args))
            ):
                last = user
                for out in user.users:
                    if out.target is operator.getitem and last < out:
                        last = out
                if self.before < last:
                    self.before = last.next
                return user
        return None

    def call(self, target, args, dtype=None, kwargs=None) -> Node:
        with self.model.graph.inserting_before(self.before):
            node = self.model.graph.call_function(target, args, kwargs)
        return _typed(self.model, node, dtype)

    def store(self, source: Node, buffer: Node, axis: int, start=0) -> Node:
        """Write ``source`` into the contents of the decode graph's
        ``buffer`` from entry ``start`` along ``axis``, which the end of the
        prefill copies back into the buffer.  A buffer the decode graph's
        backend stores in another order (``meta[STATE_LAYOUTS]``, which the
        program gives the prefill) is held as a view of it in its logical
        order, the order the prefill writes it in until its backend lays it
        out alike.

        Raises:
            ValueError: The prefill holds another tensor under the
                buffer's name.
        """
        name = buffer.target
        if name not in self.buffers:
            tensor = fetch_attr(buffer.graph.owning_module, name)
            layout = (self.model.meta.get(STATE_LAYOUTS) or {}).get(name)
            dims = range(tensor.dim())
            if layout is not None and tuple(layout) != tuple(dims):
                tensor = tensor.permute([tuple(layout).index(d) for d in dims])
            if not hasattr(self.model, name):
                self.model.register_buffer(name, tensor)
            elif getattr(self.model, name) is not tensor:
                raise ValueError(
                    f"the prefill graph holds a {name} of its own, which "
                    "the decode graph's stored cache cannot take over"
                )
            with self.model.graph.inserting_before(self.before):
                self.buffers[name] = self.model.graph.get_attr(name)
            self.buffers[name].meta["dtype"] = buffer.meta.get("dtype")
            set_node_value(self.buffers[name], fake_like(tensor))
        span = source.value.shape[axis]
        if (start, span) not in self.offsets:
            device = source.value.device
            # The positions' arange, which a pass reads instead of the values.
            arange = Graph()
            arange.output(
                arange.call_function(
                    torch.ops.aten.arange.start_step,
                    (start, start + span),
                    {"device": device},
                )
            )
            self.offsets[start, span] = self.constant(
                "prompt_positions",
                torch.arange(start, start + span, device=device),
                producer=GraphModule(torch.nn.Module(), arange),
            )
        if name not in self.contents:
            # A write the prefill made already comes first.
            back = written_back(self.model.graph, name)
            self.contents[name] = (
                self.buffers[name] if back is None else back.args[1]
            )
        base = self.contents[name]
        with self.model.graph.inserting_before(self.before):
            written = index_put_along(
                self.model.graph, base, axis, self.offsets[start, span], source
            )
        self.contents[name] = _typed(
            self.model, written, buffer.meta.get("dtype")
        )
        write_back(self.model, self.buffers[name], written)
        return written


def store_prompt_chunks(
    model: GraphModule, cache_formats: Mapping[str, List[CacheFormat]]
) -> GraphModule:
    """Make a prefill graph write its prompt's whole chunks into the decode
    graph's stored cache buffers, in the decode graph's own formats.

    The prefill writes each main cache in full precision at the constant
    positions ``0 .. n``: the prompt's whole chunks when ``split_kv_cache``
    split it, which wrote the tail into the residual, else the whole
    prompt.  For each cache named in ``cache_formats`` (the decode graph's
    ``meta["cache_formats"]``), that write is replaced by each of its
    formats' quantize-and-store ops over the prompt's whole chunks
    (``_store_chunk`` through a ``_PromptStore``) -- a cache that keys and
    values share is stored in two -- so the prefill holds the decode
    graph's buffers and fills them as the decode's own fold would; a tail
    past them goes into the decode graph's residual, which the formats
    share.  Where a format says so (``zero_tail``), every buffer it stores
    holds an empty cache past the chunks, up to the cache's end
    (``_empty_fill``).  A write of no positions -- the chunks of a prompt
    shorter than one, or the tail of a prompt of whole chunks -- is
    dropped.

    Args:
        model: The transformed prefill graph, rewritten in place.
        cache_formats: The decode graph's cache formats by cache name, the
            formats each cache is stored in.

    Returns:
        ``model``.

    Raises:
        ValueError: A main cache is not written, or not at the constant
            positions ``0 .. n``.
    """
    graph = model.graph
    writes = {
        written_buffer(n).target: n
        for n in graph.nodes
        if _writes_buffer(n) and written_buffer(n).target in cache_formats
    }
    for name, fmts in cache_formats.items():
        if name not in writes:
            raise ValueError(
                f"the prefill graph does not write {name} in full precision: "
                "a prompt attends its own keys and values and writes them "
                "at the positions 0 .. n (causal_lm_stages)"
            )
        write = writes[name]
        base, _, positions_node, prompt = index_write(write)
        positions = positions_node
        if positions.op == "get_attr":
            positions = constant_value(model, positions)
        count = positions.numel() if isinstance(positions, torch.Tensor) else 0
        if not (
            isinstance(positions, torch.Tensor)
            and torch.equal(positions, torch.arange(count).to(positions))
        ):
            raise ValueError(
                f"{name}: a prompt is written at the constant positions "
                f"0 .. n, not {positions_node}"
            )
        # The cache is no longer written: its copy back goes first.
        graph.erase_node(written_back(graph, name))
        emit = _PromptStore(model, write)
        done = count
        # The formats of one cache share its residual and position axis.
        first = fmts[0]
        if first.residual is not None:
            residual = first.residual_buffer
            chunk = residual.value.shape[first.dim]
            done = count // chunk * chunk
            if done < count:
                emit.store(
                    emit.call(_SLICE, (prompt, first.dim, done, count)),
                    residual,
                    first.dim,
                )
                prompt = emit.call(_SLICE, (prompt, first.dim, 0, done))
        for fmt in fmts:
            if done:
                _store_chunk(fmt, emit, prompt)
            if not fmt.zero_tail:
                continue
            length = fetch_attr(model, name).shape[fmt.dim]
            for buffer in _stored_buffers(fmt):
                tensor = fetch_attr(buffer.graph.owning_module, buffer.target)
                entries = tensor.shape[fmt.dim]
                start = entries * done // length
                if start < entries:
                    tail = tensor.narrow(fmt.dim, start, entries - start)
                    # 0 for every format but codes read through a table.
                    empty = emit.constant(
                        "zeros",
                        torch.full_like(tail, _empty_fill(buffer)),
                        buffer.meta.get("dtype"),
                    )
                    emit.store(empty, buffer, fmt.dim, start)
        for n in (write, positions_node, base):
            if not n.users:
                graph.erase_node(n)
    for n in list(graph.nodes):
        if _writes_buffer(n) and index_write(n)[3].value.numel() == 0:
            # A write of no positions leaves the contents as they were.
            base = index_write(n)[0]
            buffer = written_buffer(n)
            n.replace_all_uses_with(base)
            graph.erase_node(n)
            back = written_back(graph, buffer.target)
            source = None if back is None else back.args[1]
            if source is not None and source.target == buffer.target:
                # The buffer's contents, copied back into it.
                graph.erase_node(back)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return model


def _qparams_in_input_layout(model, d, q, path, axes, block_size):
    """The fused pair's qparams in ``q``'s input layout.

    Both scales are spread over every element, carried through ``path``
    (``d``'s relayouts to ``q``, nearest ``d`` first) and divided; the fused
    scale and zero point keep one entry per ``axes`` group.

    Returns:
        ``({"scale": ..., ["zero_point": ...]}, q's scale)``, or ``None``
        when a fused qparam is not constant over its groups.
    """
    codes = fetch_attr(model, d.args[0].target)

    def carried(t):
        """``t``, a tensor over the codes' elements, in q's input layout."""
        for n in path:
            t = _run(model, n, t)
        return t

    def spread(t, like):
        """Per-block ``t`` repeated over the elements of ``like``."""
        if block_size is None:
            return t.expand(like.shape)
        return repeat_per_block(t, like, block_size)

    x = carried(_run(model, d, codes))
    if q.target is _QUANTIZE_MX:
        block_scale = _run(model, q, x)[0]
    else:
        block_scale = fetch_attr(model, get_arg_value(q, 1, "scale").target)
    scale = fetch_attr(model, d.args[1].target)
    full = {"scale": carried(spread(scale, codes)) / spread(block_scale, x)}
    zero_point = get_arg_value(d, 2, "zero_point")
    if zero_point is not None:
        zero_point = fetch_attr(model, zero_point.target)
        full["zero_point"] = carried(spread(zero_point, codes))
    qparams = {k: _per_block(v, axes, block_size) for k, v in full.items()}
    if any(not torch.equal(spread(qparams[k], x), v) for k, v in full.items()):
        return None
    return qparams, block_scale


def _qparams_in_cache_layout(model, d, q, fold, q_axes, block_size):
    """The fused pair's qparams in split-cache layout, ``q`` re-encoding the
    cache on its own blocks: the affine scale over the block scale, rounded
    through ``fold.scale_qmap`` when there is one, and ``d``'s zero point.

    Returns:
        ``(qparams, block scale, q's axes, q's last blocked axis)``, the
        axes in cache layout.

    Raises:
        RuntimeError: The relayouts from the cache to ``q`` cut its blocks.
    """
    src, _, cache_axes = _moves_above(
        q.args[0], tuple(sorted(q_axes)), block_size
    )
    if src is not d:
        raise RuntimeError(f"{fold.cache}: the relayouts to {q} cut its blocks")
    codes, scale, zero_point = (fetch_attr(model, n.target) for n in d.args[:3])
    rank = codes.ndim
    column = cache_axes[-1] % rank
    cache_axes = sorted(a % rank for a in cache_axes)
    qmap = fetch_attr(model, q.args[1].target)
    decoded = _run(model, d, codes)
    block_scale = _run(model, q, decoded, qmap, cache_axes)[0]
    fused = scale / repeat_per_block(block_scale, scale, block_size)
    if fold.scale_qmap is not None:
        table = fetch_attr(model, fold.scale_qmap.target)
        fused = _QUANTIZE(fused, fused.new_ones(1), qmap=table)
    qparams = {"scale": fused, "zero_point": zero_point}
    return qparams, block_scale, cache_axes, column


def _fuse_pair(model: GraphModule, q: Node, folds: dict) -> bool:
    """Fuse quantize ``q`` with the dequantize of a stored tensor it reads,
    through relayouts, into one dequantize, when the two can be.

    A quantize with a zero point of its own is left alone.  Over a split
    cache's baked codes (``folds``), a plain quantize fuses with a plain
    fold, whose scale is constant, and a ``quantize_mx`` with an affine fold,
    which it then extends; no other pair over a fold does.

    A broadcast qparam (GQA's ``repeat_kv``) is stored once per KV head rather
    than once per query head, with the repeat put back as graph ops: a smaller
    buffer for a longer graph, which pays off because the GEMM folds the repeat
    into its tile addressing instead of copying.

    A chain reading a split KV cache's baked codes (``folds``, keyed by the
    codes buffer's target) gets the same fused dequantize, with three
    differences.  Its qparams are kept in cache layout, like the codes --
    the block scale taken on the cache's own blocks, the group scale and
    zero point as the cache holds them -- with the relayouts to the GEMM
    put back into the graph on the qparams, so the fold can store a chunk's
    qparams as its quantize returns them.  Its fused scale and zero point
    take the affine qparams' dtype, the fused scale rounded through the
    affine scale's table when there is one, since the fold stores a run-time
    quotient into that buffer.  And the cache's fold is extended to store
    the chunk's block scale, fused scale and zero point beside its codes
    (``_fold_reencode``).

    Returns:
        Whether it fused ``q``.
    """
    path, d = [], q.args[0]
    while len(d.users) == 1 and _map_block_axes(d, (), None) is not None:
        path.insert(0, d)
        d = d.args[0]
    mx = q.target is _QUANTIZE_MX
    if (
        d.target is not _DEQUANTIZE
        or d.args[0].op != "get_attr"
        or len(d.users) != 1
        or any(
            n.op != "get_attr"
            for n in d.all_input_nodes + q.all_input_nodes[1:]
        )
    ):
        return False
    if not mx and get_arg_value(q, 2, "zero_point") is not None:
        logger.warning(
            f"Not fusing {d} into {q}: a quantize with its own zero point is "
            "not supported yet"
        )
        return False
    block_size = get_arg_value(d, 4, "block_size") or 1
    q_block_size = q.args[3] if mx else get_arg_value(q, 4, "block_size")
    if block_size != (q_block_size or 1):
        return False
    # One element per block is no blocking at all.
    block_size = block_size if block_size > 1 else None

    # The axes each side groups along, in q's input layout; the fused
    # dequantize groups along those both do.
    codes_node, scale_node = d.args[0], d.args[1]
    codes = fetch_attr(model, codes_node.target)
    rank = len(_shape_of(q.args[0]))
    q_axes = q.args[2] if mx else get_arg_value(q, 3, "axes")
    q_axes = {a % rank for a in q_axes or ()}
    d_axes = get_arg_value(d, 3, "axes") or ()
    for n in path:
        d_axes = _map_block_axes(n, d_axes, block_size, from_output=False)
        if d_axes is None:
            return False
    d_axes = {a % rank for a in d_axes}
    # One side's groups must nest in the other's, or the fused scale would
    # be one per element; a size-1 axis groups nothing either way.
    wide = {a for a, size in enumerate(_shape_of(q.args[0])) if size > 1}
    if not (q_axes & wide <= d_axes or d_axes & wide <= q_axes):
        return False
    axes = tuple(sorted(q_axes & d_axes))

    fold = folds.get(codes_node.target)
    if fold is not None and fold.op is _QUANTIZE and not mx:
        fold = None
    elif fold is not None and not (fold.op is _QUANTIZE_AFFINE and mx):
        logger.warning(
            f"Not fusing {d} into {q}: fusing with a {fold.op} cache write is "
            "not supported yet"
        )
        return False
    if fold is None:
        found = _qparams_in_input_layout(model, d, q, path, axes, block_size)
        if found is None:
            return False
        qparams, block_scale = found
        column, width = rank - 1, _shape_of(q.args[0])[-1]
    else:
        qparams, block_scale, cache_axes, column = _qparams_in_cache_layout(
            model, d, q, fold, q_axes, block_size
        )
        width = codes.shape[column]

    # A GEMM takes its weight scale one entry per output column.
    outs = {u.args[1]: u for u in q.users} if mx else {}
    columns = (
        0 in outs
        and rank - 1 in q_axes
        and any(is_gemm_op(u) for u in outs[0].users)
    )
    if columns:
        block_scale = block_scale.repeat_interleave(block_size, column)
        block_scale = block_scale.narrow(column, 0, width)

    graph = model.graph
    gqa = _gqa_repeat(path)
    attrs = []

    def read(name, value, dtype, grid):
        """``value`` stored as ``<codes>_<name>``, as q's input layout reads
        it; ``grid`` are its per-block axes there."""
        prefix = f"{codes_node.target}_{name}"
        if fold is None:
            return _stored_per_kv_head(model, prefix, value, dtype, gqa)
        attrs.append(_stored(model, prefix, value, dtype))
        return _replay_path(model, attrs[-1], path, grid, block_size, dtype)

    d.replace_all_uses_with(codes_node)
    for n in path:
        n.meta["dtype"] = codes_node.meta.get("dtype")
    dtype = scale_node.meta.get("dtype")
    with graph.inserting_before(q):
        scale_read = read("scale", qparams["scale"], dtype, axes)
        zp_read = None
        if "zero_point" in qparams:
            zp_read = read("zero_point", qparams["zero_point"], dtype, axes)
        qmap = graph.node_copy(q.args[1] if mx else get_arg_value(q, 5, "qmap"))
        new = graph.call_function(
            _DEQUANTIZE,
            (q.args[0], scale_read, zp_read, axes, block_size, None, qmap),
        )
        new.meta["dtype"] = q.meta["dtype"][1] if mx else q.meta["dtype"]
        propagate_shape(qmap, model)
        propagate_shape(new, model)
        if 0 in outs:
            grid = tuple(q_axes - {rank - 1} if columns else q_axes)
            scale_dtype = outs[0].meta.get("dtype")
            outs[0].replace_all_uses_with(
                read("scale", block_scale, scale_dtype, grid)
            )

    if not mx:
        q.replace_all_uses_with(new)
        graph.erase_node(q)
    elif 1 in outs:
        outs[1].replace_all_uses_with(new)
    if fold is not None:
        column = column if columns else None
        _fold_reencode(model, fold, d, q, cache_axes, column, attrs)
    graph.erase_node(d)
    return True


def _quantize_of_part(cut: Node) -> Optional[Node]:
    """The per-tensor or block-scaled quantize that alone reads ``cut``,
    through relayouts with one reader each; None if anything else reads a
    part of it."""
    node = cut
    while len(node.users) == 1:
        (reader,) = node.users
        is_quantize = reader.target in (_QUANTIZE, _QUANTIZE_MX)
        if is_quantize and reader.args[0] is node:
            return reader
        if not _is_relayout(reader):
            return None
        node = reader
    return None


def _scales_of_cuts(model: GraphModule, node: Node):
    """The scale of each element of the value that quantize ``node``'s cut
    reads, and the quantizes that it stands for.

    All readers of that value have to be cuts that together keep each element
    once, each read by a quantize like ``node``: a per-tensor one with a
    constant number as its scale, or a block-scaled one, which computes its
    scales (zero here), whose blocks lie along the same axes of the value
    for all, so that none crosses a cut.  Cuts whose quantizes depend on
    their blocks alone may overlap.  None otherwise.

    Returns:
        ``(value, scales, quantizes, axes_at)``, the last the block axes
        behind the value and behind each op between it and a quantize.
    """
    blocked = node.target is _QUANTIZE_MX
    axes, block_size = (node.args[2], node.args[3]) if blocked else ((), None)
    cut, _, _ = _moves_above(node.args[0], axes, block_size)
    if cut.target not in _CUTS:
        return None
    value = cut.args[0]
    shape = _shape_of(value)
    positions = torch.arange(math.prod(shape)).reshape(shape)
    # The numbers of the scales' own constants, in their dtype: a target
    # takes its reciprocals from these, as it does from one number.
    held_in = _value_of(value if blocked else node.args[1]).dtype
    scales = torch.zeros(shape, dtype=held_in).flatten()
    count, quantizes = torch.zeros(scales.shape), []
    axes_at = {} if blocked else {value: ()}
    first = 1 if blocked else 2
    for reader in value.users:
        quantize = reader.target in _CUTS and _quantize_of_part(reader)
        if not quantize or not _same_arguments(model, quantize, node, first):
            return None
        kept = reader.target(positions, *reader.args[1:]).flatten()
        count[kept] += 1
        quantizes.append(quantize)
        if blocked:
            above, at = quantize.args[0], axes
            while at is not None and above is not value:
                axes_at[above] = at
                at = _map_block_axes(above, at, block_size)
                above = above.args[0]
            parts = all(u.target is operator.getitem for u in quantize.users)
            if at is None or axes_at.setdefault(value, at) != at or not parts:
                return None
            continue
        scale = quantize.args[1]
        if scale.op != "get_attr" or _value_of(scale).numel() != 1:
            return None
        scales[kept] = constant_value(model, scale).to(scales)
    may_overlap = _depends_on_blocks_alone(node)
    if (count < 1).any() or (count > 1).any() and not may_overlap:
        return None
    return value, scales.reshape(shape), quantizes, axes_at


def _places_at_producers(
    value: Node,
    scales,
    places,
    axes_at,
    block_size,
    may_cross_pads,
    reader=None,
    crossed=(),
) -> bool:
    """Find where the quantize of ``value``, whose elements have ``scales``,
    stands: above the relayouts that keep each element once, and on each
    piece of a cat on the way.  One with blocks of ``block_size`` (None for
    a per-tensor one) stays below a relayout or a cat that splits a block,
    and goes above the pads that add blocks of zeros if ``may_cross_pads``;
    ``axes_at`` has the block axes behind ``value`` and takes those behind
    each op above it.  ``reader`` and ``crossed`` are the cat that reads
    ``value`` as a piece and the ops crossed down to it; without a reader
    ``value`` is the one that the cuts read, all of which are rewired.

    Appends ``(producer, reader, scales, crossed)`` to ``places`` for each
    one: the op that reads the producer, and the ops crossed.  False if a
    row of the value itself has several scales, which no unit reads; it
    stays below a relayout above which a row would have several.
    """
    src, crossed = value, list(crossed)
    while reader is None or len(src.users) == 1:
        if src.target in _FORK_OPS:
            pieces, dim = src.args[0], get_arg_value(src, 1, "dim", 0)
            sizes = [_shape_of(p)[dim] for p in pieces]
            # No block may lie across a seam of the cat.
            on_block_axis = dim % scales.ndim - scales.ndim in axes_at[src]
            if on_block_axis and any(size % block_size for size in sizes):
                break
            axes_at.update(dict.fromkeys(pieces, axes_at[src]))
            below = places, axes_at, block_size, may_cross_pads
            parts = zip(pieces, scales.split(sizes, dim))
            return all(
                _places_at_producers(*part, *below, src, [*crossed, src])
                for part in parts
            )
        if may_cross_pads and _adds_blocks_of_zeros(src, axes_at[src]):
            crossed.append(src)
            reader, src = src, src.args[0]
            axes_at[src] = axes_at[reader]
            # Those of blocks are not known yet.
            scales = torch.zeros(_shape_of(src), dtype=scales.dtype)
            continue
        axes_above = _map_block_axes(src, axes_at[src], block_size)
        if axes_above is None or not _covers_its_part(src):
            break
        above = _shape_of(src.args[0])
        positions = torch.arange(math.prod(above)).reshape(above)
        kept = src.target(positions, *src.args[1:], **src.kwargs).flatten()
        if (
            kept.numel() != positions.numel()
            or kept.unique().numel() != kept.numel()
        ):
            break
        moved = torch.empty_like(scales.flatten())
        moved[kept] = scales.flatten()
        moved = moved.reshape(above)
        if (moved != moved[..., :1]).any():
            break
        scales, reader = moved, src
        crossed.append(src)
        src = src.args[0]
        axes_at[src] = axes_above
    if (scales != scales[..., :1]).any():
        return False
    places.append((src, reader, scales[..., :1].contiguous(), crossed))
    return True


def _join_quantizes_of_cuts(model: GraphModule, node: Node) -> List[Node]:
    """One quantize of a whole value in place of the quantizes of its cuts.

    ``node`` is a quantize behind a cut of a value whose readers are all such
    cuts (``_scales_of_cuts``).  The value is quantized where it is made
    (``_places_at_producers``) and the cuts read the result: a per-tensor
    quantize with a scale for each row, or a number if all are equal; a
    block-scaled one by one op, whose scales reach each reader through a
    copy of the ops between the two.

    Returns:
        The quantizes that it put in their place, empty if it joined none.
    """
    found = _scales_of_cuts(model, node)
    if found is None:
        return []
    value, scales, quantizes, axes_at = found
    blocked = node.target is _QUANTIZE_MX
    block_size = node.args[3] if blocked else None
    places, graph = [], model.graph
    may_cross_pads = _depends_on_blocks_alone(node)
    below = axes_at, block_size, may_cross_pads
    if not _places_at_producers(value, scales, places, *below):
        return []
    readers, moved, copies = list(value.users), [], []
    scale = node.args[1]
    # What the cuts read, and the block scales that go with each value.
    codes, block_scales = node, {}
    dtypes = {u.args[1]: u.meta.get("dtype") for u in node.users}
    for src, reader, rows, crossed in places:
        # The dims behind which the scale does not change are one long row:
        # heads of 72 with one scale are a row of 16 * 72.
        first = rows.dim() - 1
        while first > 0 and (rows == rows.narrow(first - 1, 0, 1)).all():
            rows = rows.narrow(first - 1, 0, 1)
            first -= 1
        rows = rows.flatten(first) if first > 0 else rows.flatten()[0]
        if not blocked:
            with graph.inserting_before(node):
                stored = _stored(model, f"{scale.target}_rows", rows, None)
            stored.meta["dtype"] = scale.meta.get("dtype")
            # The copy is made with the scales as they lie at the producer.
            node.args = (node.args[0], stored, *node.args[2:])
        shape, quantized = list(_shape_of(src)), src
        is_regrouped = 0 < first < len(shape) - 1
        if is_regrouped:
            with graph.inserting_after(src):
                quantized = graph.call_function(
                    _RESHAPE, (src, [*shape[:first], math.prod(shape[first:])])
                )
            propagate_shape(quantized, model)
        new = _copy_quantize_after(model, node, quantized, axes_at[src])
        copies.append(new)
        if not blocked and _value_of(new).dtype != _value_of(src).dtype:
            # A tensor of scales in more bits widens the quotient, which one
            # number does not: the codes are those of the value's dtype.
            with graph.inserting_after(new):
                new = graph.call_function(
                    _TO_COPY, (new,), {"dtype": _value_of(src).dtype}
                )
            propagate_shape(new, model)
            moved.append(new)
        if blocked:
            with graph.inserting_after(new):
                codes = graph.call_function(operator.getitem, (new, 1))
                piece = graph.call_function(operator.getitem, (new, 0))
            new = _typed(model, codes, dtypes.get(1))
            block_scales[new] = _typed(model, piece, dtypes.get(0))
        if is_regrouped:
            with graph.inserting_after(new):
                new = graph.call_function(_RESHAPE, (new, shape))
            moved.append(new)
        for own in [reader] if reader is not None else readers:
            own.replace_input_with(src, new)
        moved.extend(crossed)
    _pad_with_code_of_zero(model, moved, node)
    for quantize in quantizes:
        above = quantize.args[0]
        while above not in readers:
            moved.append(above)
            above = above.args[0]
        moved.append(above)
    for relayout in sorted(dict.fromkeys(moved)):
        propagate_shape(relayout, model)
        if not blocked:
            continue
        # One scale a block: each op is copied in that size onto the scales.
        size = _shape_of(relayout)
        with graph.inserting_before(relayout):
            if relayout.target in _FORK_OPS:
                twin = graph.node_copy(relayout, lambda p: block_scales[p])
            else:
                twin = _replay_relayout(
                    graph,
                    relayout,
                    block_scales[relayout.args[0]],
                    {a: -(-size[a] // block_size) for a in axes_at[relayout]},
                )
        block_scales[relayout] = _typed(model, twin, dtypes.get(0))
    _annotate(moved, codes)
    for quantize in quantizes:
        behind = quantize.args[0]
        for part in list(quantize.users) if blocked else ():
            part.replace_all_uses_with(
                block_scales[behind] if part.args[1] == 0 else behind
            )
            graph.erase_node(part)
        quantize.replace_all_uses_with(behind)
        graph.erase_node(quantize)
    return copies


def _pad_with_code_of_zero(model: GraphModule, path, quantize: Node) -> None:
    """Has the pads of ``path``, which now read the codes of ``quantize``, add
    the code of 0."""
    code = zero_code(model, get_arg_value(quantize, 7, "output_code"))
    for node in path:
        if node.target is _PAD:
            node.args = (*node.args[:2], code)


def _read_codes_of_whole_values(model: GraphModule) -> None:
    """Drop the block-scaled quantizes of cuts of a value that is quantized
    alike as a whole: the cut of its codes and scales is the same."""
    graph = model.graph
    for node in list(graph.find_nodes(op="call_function", target=_QUANTIZE_MX)):
        cut, axes, block_size = node.args[0], node.args[2], node.args[3]
        parts = [u for u in node.users if u.target is operator.getitem]
        if (
            cut.target not in _CUTS
            or not _depends_on_blocks_alone(node)
            or len(parts) != len(node.users)
        ):
            continue
        value, rank = cut.args[0], len(_shape_of(cut.args[0]))
        axes_above = _map_block_axes(cut, axes, block_size)
        whole = next(
            (
                other
                for other in value.users
                if axes_above is not None
                and _same_arguments(model, other, node, 3)
                and other.args[0] is value
                and {a % rank for a in other.args[2]}
                == {a % rank for a in axes_above}
            ),
            None,
        )
        if whole is None:
            continue
        # A reader of the cut can stand ahead of it.
        _move_behind(value, [whole])
        for part in parts:
            with graph.inserting_before(whole.next):
                result = graph.call_function(
                    operator.getitem, (whole, part.args[1])
                )
                own = graph.call_function(
                    cut.target, (result, *cut.args[1:]), cut.kwargs
                )
            for new in (result, own):
                _typed(model, new, part.meta.get("dtype"))
            part.replace_all_uses_with(own)
            graph.erase_node(part)
        graph.erase_node(node)


def _reciprocals_producer(scale: Node, dtype) -> GraphModule:
    """A producer of ``1 / scale`` for constant ``scale``: taken in float64
    and rounded once to ``dtype``."""
    producer = derived_producer(scale, _TO_COPY, dtype=torch.float64)
    graph = producer.graph
    (end,) = graph.find_nodes(op="output")
    with graph.inserting_before(end):
        exact = graph.call_function(torch.ops.aten.reciprocal.default, end.args)
        rounded = graph.call_function(_TO_COPY, (exact,), {"dtype": dtype})
    end.args = (rounded,)
    producer.recompile()
    return producer


def scale_by_reciprocals_ahead_of_quantizes(
    model: GraphModule, dtype=None
) -> GraphModule:
    """Write each quantize by a constant tensor of scales as a product with
    their reciprocals and a quantize by 1.

    A target scales by one number with a product by its reciprocal, which the
    compiler takes; by a tensor it has to do the same, so that a quantize of
    the cuts of a value gives the codes that their own quantizes gave.  The
    reciprocals are a constant computed from the scales (``meta["producer"]``):
    ``1 / s`` in float64, rounded once.

    Args:
        model: The graph, shape-propagated, rewritten in place.
        dtype: The dtype in which the target holds the reciprocal of one
            number; None for that of the value it scales.  The product is
            rounded to the value's dtype.

    Returns:
        ``model``.
    """
    graph = model.graph
    for node in list(graph.nodes):
        if node.target is not _QUANTIZE:
            continue
        value, scale = node.args[:2]
        if not isinstance(scale, Node) or scale.op != "get_attr":
            continue
        scales = constant_value(model, scale)
        if scales.numel() == 1:
            continue
        own = _value_of(value).dtype
        held_in = dtype or own
        producer = _reciprocals_producer(scale, held_in)
        with graph.inserting_before(node):
            by = create_getattr_from_value(
                model, graph, f"{scale.target}_reciprocal", producer(), producer
            )
            one = create_getattr_from_value(
                model,
                graph,
                f"{scale.target}_one",
                torch.ones((), dtype=scales.dtype),
            )
            scaled = graph.call_function(torch.ops.aten.mul.Tensor, (value, by))
            made = [by, one, scaled]
            if held_in != own:
                scaled = graph.call_function(
                    _TO_COPY, (scaled,), {"dtype": own}
                )
                made.append(scaled)
        for constant in (by, one):
            constant.meta["dtype"] = scale.meta.get("dtype")
        node.args = (scaled, one, *node.args[2:])
        for new in (*made, node):
            propagate_shape(new, model)
        # By one number the codes have the value's dtype: a cast to it, which
        # stood behind a quantize by scales in more bits, has nothing to do.
        for reader in list(node.users):
            if reader.target is _TO_COPY and reader.kwargs == {"dtype": own}:
                reader.replace_all_uses_with(node)
                graph.erase_node(reader)
    graph.lint()
    model.recompile()
    return model


def fuse_quantize_dequantize_with_producer(model: GraphModule):
    """Put each quantize where it costs least in the graph.

    A quantize ends up baked into a KV cache write, merged with a stored
    tensor's dequantize, or right after the op that produces its input.

    Each one is visited once, in graph order, and the first step that applies
    is taken:

    1. Cache write: a quantize on a KV cache moves into the cache write, so the
       cache is stored quantized and only new tokens are quantized at run time
       (``_fold_quantize_into_split_cache``, ``_fold_quantize_into_cache``,
       the latter only for the write's one reader, quantizes alike merged);
       the formats each stored cache is stored in are left in
       ``meta["cache_formats"]``, by cache.
    2. Pair fusion: a quantize that reads a stored tensor's dequantize,
       through shape-only ops, becomes one dequantize with the combined scale
       (``_fuse_pair``).
    3. Move: the quantize moves up across data-movement ops to sit right after
       the op that computed its input, so the two form one kernel and the narrow
       value is what goes through DRAM and the moves
       (``_move_mx_quantize_to_producer`` for a blocked quantize,
       ``_move_quantize_to_producers`` for a per-tensor one, which is also
       copied onto each input of a cat).  If it then sits on a KV cache, step 1
       applies.

    A blocked or per-channel plain quantize and ``quantize_mx_outlier`` stay
    where they are.

    Args:
        model: The graph module to rewrite in place.

    Returns:
        ``model``, rewritten in place.
    """
    graph = model.graph
    # A dead reader would stop the walks below.
    graph.eliminate_dead_code()
    # The split caches' folds, by codes buffer, and every stored cache's
    # format, by cache.
    folds, formats = {}, {}
    for node in list(graph.nodes):
        # A cache fold merges a later quantize that is the same as the one
        # it folds, erasing it from the graph but not from this list.
        if node._erased or node.target not in QUANTIZE_FAMILY_OPS:
            continue
        if node.target is _QUANTIZE_AFFINE:
            if _fold_quantize_into_split_cache(model, node, folds):
                continue
            # Folded into a cache written token by token, the quantize moves
            # onto the token and is moved up from there.
            node = _fold_quantize_into_cache(model, node, formats) or node
        elif node.target in (_QUANTIZE, _QUANTIZE_MX):
            if _fuse_pair(model, node, folds):
                continue
        elif node.target is _QUANTIZE_MX_OUTLIER:
            # The sparse quantize's CSR outputs have no relayout replay; it
            # stays where the quantizer put it.
            continue

        if node.target in _OUTPUT_NAMES:
            quantizes = _join_quantizes_of_cuts(model, node) or [
                _move_mx_quantize_to_producer(model, node, folds) or node
            ]
        elif (
            get_arg_value(node, 3, "axes")
            or (get_arg_value(node, 4, "block_size") or 1) > 1
        ):
            # A blocked or per-channel plain quantize would need the same
            # axis bookkeeping as quantize_mx, which it does not have; only
            # per-tensor is moved.
            quantizes = [node]
        else:
            quantizes = (
                _join_quantizes_of_cuts(model, node)
                or _move_quantize_to_producers(model, node)
                or [node]
            )
        for quantize in quantizes:
            if quantize.target in (_QUANTIZE_MX, _QUANTIZE):
                if not _fold_quantize_into_split_cache(model, quantize, folds):
                    _fold_quantize_into_cache(model, quantize, formats)

    _read_codes_of_whole_values(model)

    # Each split cache's fold, now that its formats are final: one branch
    # stores the completed chunk in every format the cache is read in.
    branches = {}
    for fmt in folds.values():
        branch = fmt.branch
        _store_chunk(fmt, branch, branch.placeholder(fmt.residual))
        branches[id(branch)] = branch
        formats.setdefault(fmt.cache, []).append(fmt)
    for branch in branches.values():
        branch.bind()
    model.meta["cache_formats"] = formats

    graph.lint()
    graph.eliminate_dead_code()
    model.recompile()

    return model


def format_buffers(fmt: CacheFormat) -> set:
    """The targets of all buffers that a cache in format ``fmt`` is kept in,
    that of its open block too."""
    buffers = [*_stored_buffers(fmt), fmt.residual_buffer]
    return {buffer.target for buffer in buffers if buffer is not None}


def _stored_buffers(fmt: CacheFormat) -> List[Node]:
    """The buffers the attention reads a cache stored in ``fmt`` from:
    the codes and qparams, or with a re-encode the codes and the re-encoded
    qparams."""
    if fmt.reencode is None:
        return list(fmt.buffers.values())
    return [fmt.buffers[2], *fmt.reencode.buffers]


def _code_table(buffer: Node) -> Optional[Node]:
    """The code table a GEMM reads ``buffer`` through, as its input or
    weight operand reached by single-input views; None when no GEMM reads
    it as codes (a scale it takes as a keyword is no operand)."""
    reached = [buffer]
    while reached:
        node = reached.pop()
        for user in node.users:
            if is_gemm_op(user):
                if user.args[0] is node:
                    return user.kwargs.get("input_code")
                if user.args[1] is node:
                    return user.kwargs.get("weight_code")
                continue
            if len(user.all_input_nodes) == 1:
                reached.append(user)
    return None


def _empty_fill(buffer: Node) -> int:
    """What stored-cache ``buffer`` holds where no chunk was folded: the
    code of 0 (``zero_code``, as padding fills codes) of the table a GEMM
    reads it through, else 0, since a scale or zero point of 0 decodes any
    code to 0."""
    owner = buffer.graph.owning_module
    return zero_code(owner, _code_table(buffer))


def empty_cache_fills(model: GraphModule) -> Dict[str, int]:
    """What each buffer a transformed decode graph stores its split caches
    in holds for an empty cache, by target (``_empty_fill``).  So filled, a
    stored cache reads 0 wherever no chunk was folded, as the attention's
    sum over the main cache and the residual requires.  Empty for a graph
    that stores no cache."""
    return {
        buffer.target: _empty_fill(buffer)
        for fmts in (model.meta.get("cache_formats") or {}).values()
        for fmt in fmts
        for buffer in _stored_buffers(fmt)
    }


def move_folds_out(model: GraphModule) -> Optional[Callable[[int], None]]:
    """Move each split cache's fold out of a transformed decode graph, so
    every step runs the same ops, as a replayed CUDA graph needs.

    The decode graph then writes each token into its residual and attends,
    and never folds.  The returned function, called with a step's cache
    position right after the step, runs the fold of each cache whose chunk
    that position completes -- the branch its ``cond`` ran: it quantizes
    the residual and stores it as that chunk of the stored cache.

    Args:
        model: Decode graph ``transform`` lowered; rewritten in place.

    Returns:
        The function, or None when the graph folds no cache.

    Raises:
        ValueError: A fold reads a tensor the step computes other than its
            residual write.
    """
    graph = model.graph
    # (residual length, branch, operands, buffers), None standing for the
    # chunk index; ``buffers`` take the branch's results.
    folds = []
    for cond in [n for n in graph.nodes if n.target is _COND]:
        length = None
        operands = []
        for node in cond.args[3]:
            # The residual write the step made: the fold reads its buffer.
            if _writes_buffer(node):
                _, dim, _, _ = index_write(node)
                residual = fetch_attr(model, written_buffer(node).target)
                length = residual.shape[dim]
                operands.append(residual)
            elif node.op == "get_attr":
                operands.append(fetch_attr(model, node.target))
            elif not isinstance(node.value, torch.Tensor):
                operands.append(None)
            else:
                raise ValueError(
                    f"the fold of {cond.name} reads {node.name}, which the "
                    "decode step computes"
                )
        if length is None:
            raise ValueError(f"the fold of {cond.name} reads no residual")
        branch = fetch_attr(model, cond.args[1].target)
        # Each result the end of the graph copies back into a buffer.
        buffers = []
        for contents in sorted(cond.users, key=lambda u: u.args[1]):
            (back,) = contents.users
            buffers.append(fetch_attr(model, back.args[0].target))
            graph.erase_node(back)
            graph.erase_node(contents)
        folds.append((length, branch, operands, buffers))
        graph.erase_node(cond)
    if not folds:
        return None
    graph.eliminate_dead_code()
    model.delete_all_unused_submodules()
    model.recompile()

    def run(position: int) -> None:
        for length, branch, operands, buffers in folds:
            if position % length == length - 1:
                chunk = position // length
                results = branch(*(chunk if o is None else o for o in operands))
                for buffer, contents in zip(buffers, results):
                    buffer.copy_(contents)

    return run
