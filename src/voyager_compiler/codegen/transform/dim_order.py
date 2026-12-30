"""Reorder a dim's elements at their producers so a stepped read of it is a
contiguous one.

A read of every ``k``-th element along a dim (``x[..., ::2]``, an interleaved
rotary's pairs, or ``x.unflatten(-1, (-1, 2))[..., 0]``, the same read through
a view of pairs, which is restated as that slice) is a gather: its elements
are not adjacent in memory.  So are the writes of a ``stack(..., -1)``.  When
every op between the producers of ``x`` and that read leaves the elements of
the dim where they are, the producers can write the dim in another order at no
cost, each step's elements side by side.  For a head of 8 features, the
projection writes ``x0 x2 x4 x6 x1 x3 x5 x7``, so ``x[..., ::2]`` becomes
``x[..., :4]`` and ``x[..., 1::2]`` becomes ``x[..., 4:]``.  The features of a
result that lies turned are its rows, and are written so too.
``Program.transform`` runs it for a target whose units cannot read such a
gather (``Backend.reads_stepped_last_dim``).

The rule.  A new order of one dim (``DimOrder``) is taken by a group of
values, grown from the source of the stepped reads, or from a stack.  Each op
touching a value of the group relates its operands' and result's orders:

- an elementwise op, a norm over the dim and a softmax carry the order to
  every operand and result along that dim (an operand broadcast along it
  takes none);
- a reshape, permute, expand, cat, slice or pad of step 1 carries it to the
  dim the elements land in, when the order can be stated there; an op that
  reads or writes some positions of one dim carries it on the others;
- a reduction over the dim ends it, and so does a stepped slice the order
  turns contiguous, which becomes that contiguous slice;
- a GEMM ends it on the contracted dim when both operands carry the same
  order, and carries an operand's output dim to the result's; a flash
  attention and a product by groups of rows do the same;
- a block quantize carries it to its codes.  Its scales stay as they are if
  every block keeps its elements; an order that mixes blocks is tried again
  within each block (``x0 x2 x1 x3  x4 x6 x5 x7`` for blocks of 4), and a
  stepped slice then reads one run of every block;
- a ``cond`` carries it into its branches and out of them;
- a backend's own op relates the orders as the backend says
  (``Backend.dim_order_relation``);
- a write into a state buffer (a KV cache) carries it to the buffer, so to
  every program of the set that reads or writes the buffer.

An operand that must be read in the order but is no value of the group is
picked anew where that moves no single element (``_pick``): a constant at
compile time (a weight's rows, a norm's weight), an interleave of pieces
(``stack(..., -1).flatten(-2)``) as their ``cat``, each element repeated ``k``
times (``repeat_interleave``) as ``k`` copies side by side, a ``cat`` as one of
such picks of its pieces, and views of all these.  An elementwise op on them is
made anew only if nothing else reads it, and for all positions at once: another
reader would leave the old op beside the new one, computed twice.  Any other op,
a program input or output, or a dim whose order cannot be stated stops the
group, and its programs stay as they are.
"""

import itertools
import logging
import math
import operator
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.codegen.transform.data_layout import (
    STORED_AS,
    drop_constant,
)
from voyager_compiler.codegen.node_info import (
    MATRIX_OPS,
    MatrixOp,
    is_window,
    permutation,
    window_start,
    window_step,
)
from voyager_compiler.export_utils import (
    create_getattr_from_value,
    derived_producer,
)
from voyager_compiler.shape_prop import (
    fetch_attr,
    get_arg_value,
    propagate_shape,
    state_buffers,
)

logger = logging.getLogger(__name__)

__all__ = ["RESULT", "DimOrder", "reorder_stepped_reads", "reordered_tensor"]

aten = torch.ops.aten
quantized_ops = torch.ops.quantized_ops

_COND = torch.ops.higher_order.cond
_RESULT = "result"
# The key a relation (``_relate``, ``Backend.dim_order_relation``) states
# the result's order under; an operand's is its position or keyword.
RESULT = _RESULT
_VIEWS = (
    aten.reshape.default,
    aten.view.default,
    aten._unsafe_view.default,
    aten.unsqueeze.default,
    aten.squeeze.dim,
    aten.squeeze.dims,
    aten.squeeze.default,
)
_PERMUTES = (aten.permute.default, aten.transpose.int)
_EXPAND = aten.expand.default
# Copies that keep each element where it is, beside the classifier's
# elementwise ops.
_COPIES = (aten.clone.default, aten._to_copy.default, aten.alias.default)
_SOFTMAXES = (aten.softmax.int, aten._log_softmax.default)
_REDUCTIONS = (
    aten.sum.dim_IntList,
    aten.mean.dim,
    aten.amax.default,
    aten.amin.default,
)
_NORMS = (aten.rms_norm.default, aten.layer_norm.default)
# How PyTorch's GEMMs, which read the input first and then the weight, store
# their operands.
_LINEAR = MatrixOp(input="rk", weight="nk", result="rn")
_MATMUL = MatrixOp(input="rk", weight="kn", result="rn")
_GEMMS = {
    aten.mm.default: _MATMUL,
    aten.bmm.default: _MATMUL,
    aten.matmul.default: _MATMUL,
    aten.linear.default: _LINEAR,
    quantized_ops.linear.default: _LINEAR,
    quantized_ops.matmul.default: _MATMUL,
}
# A value is not picked anew from more parts than this: each is an op of its own
# for the kernels to be planned with.
_MOST_PARTS = 64
# The operands of a flash attention by position, with the letters of a GEMM and
# ``t`` for the keys; the last three are the chunk of a split cache.
_ATTENTIONS = (
    aten.scaled_dot_product_attention.default,
    quantized_ops.sdpa_mx.default,
)
_ATTENTION_OPERANDS = {
    (0,): "rk",
    (1,): "tk",
    (2,): "tn",
    (6,): "rk",
    (7,): "tk",
    (8,): "tn",
}
# Moves of whole rows, or of blocks of them: how many dims the source has for
# the rows, and the result.
_ROW_MOVES = {
    aten.index_select.default: (1, 1),
    quantized_ops.gather_blocks.default: (1, 2),
    quantized_ops.scatter_blocks.default: (2, 1),
}
# The operands a quantize or dequantize combines elementwise; its tables
# (a ``qmap`` of one entry per bit pattern) are read per element value.
_QUANTIZE_OPERANDS = {
    quantized_ops.quantize.default: ("input", "scale", "zero_point"),
    quantized_ops.dequantize.default: ("input", "scale", "zero_point"),
    quantized_ops.vmap.default: ("self",),
}


@dataclass(frozen=True)
class DimOrder:
    """The order a value holds dim ``dim`` in: position ``i`` holds the
    element the model's own layout has at ``order[i]``."""

    dim: int
    order: Tuple[int, ...]


class _Stop(Exception):
    """A value of the group is read or written where no order can be
    taken; the message says where.  ``block`` is set if an order that keeps
    the elements of each block of that many together could be."""

    def __init__(self, why, block=None):
        super().__init__(why)
        self.block = block


def reordered_tensor(tensor, dim, order):
    """``tensor`` with dim ``dim`` in ``order`` (``DimOrder``).  A
    shape-only stand-in, whose values a producer computes later, stays a
    stand-in of the same shape."""
    if isinstance(tensor, FakeTensor):
        return tensor.clone()
    index = torch.tensor(order, dtype=torch.long, device=tensor.device)
    return tensor.index_select(dim, index)


def _order(dim, order) -> Optional[DimOrder]:
    """``DimOrder(dim, order)``, or None when ``order`` keeps every element
    in place."""
    order = tuple(order)
    if order == tuple(range(len(order))):
        return None
    return DimOrder(dim, order)


def _within_blocks(order: DimOrder, block) -> Optional[DimOrder]:
    """``order`` with the elements of each block of ``block`` in the block."""
    return _order(order.dim, sorted(order.order, key=lambda i: i // block))


def _is_tensor(node) -> bool:
    return isinstance(getattr(node, "value", None), torch.Tensor)


def _shape(node) -> Tuple[int, ...]:
    if not _is_tensor(node):
        raise _Stop(f"{node}: no single tensor")
    return tuple(node.value.shape)


def _deinterleaved(step: int, count: int) -> Tuple[int, ...]:
    """The order that puts ``count`` groups of ``step`` interleaved
    elements as ``step`` runs of ``count``: run ``r`` holds element ``r``
    of each group."""
    return tuple(j * step + r for r in range(step) for j in range(count))


def _aligned(order: Optional[DimOrder], source, target):
    """``order`` of a value of shape ``source`` stated on a value of shape
    ``target`` that it broadcasts with, dims aligned from the right; None
    where ``target`` broadcasts along the dim."""
    if order is None:
        return None
    dim = order.dim + len(target) - len(source)
    if dim < 0 or target[dim] == 1:
        return None
    if target[dim] != source[order.dim]:
        raise _Stop(f"sizes {source} and {target} do not broadcast")
    return DimOrder(dim, order.order)


def _regrouped(order: Optional[DimOrder], source, target):
    """``order`` of a value of shape ``source`` stated on the same elements
    regrouped to shape ``target``.  The dim keeps its inner stride: it is
    a dim of ``target`` as it is, or the inner part of one (the order
    repeats over its outer part), or it is split, its order repeating over
    the split's outer part.

    Raises:
        _Stop: The order is no order of one dim of ``target``.
    """
    if order is None:
        return None
    size, inner = source[order.dim], math.prod(source[order.dim + 1 :])
    dims = [
        d
        for d in range(len(target))
        if target[d] > 1 and math.prod(target[d + 1 :]) == inner
    ]
    if not dims:
        raise _Stop(f"no dim of {target} holds dim {order.dim} of {source}")
    dim = dims[-1]
    length = target[dim]
    if length == size:
        return DimOrder(dim, order.order)
    if length % size == 0:
        merged = range(length // size)
        return DimOrder(
            dim, tuple(b * size + i for b in merged for i in order.order)
        )
    if size % length == 0:
        first = order.order[:length]
        repeated = tuple(
            b * length + i for b in range(size // length) for i in first
        )
        if sorted(first) != list(range(length)) or repeated != order.order:
            raise _Stop(f"{target} splits the order of {source}")
        return _order(dim, first)
    raise _Stop(f"{target} regroups dim {order.dim} of {source}")


def _keys(node: Node):
    """``(key, operand)`` for each node ``node`` reads, a key saying where:
    ``(position,)``, ``(position, index)`` in a list, or a keyword."""
    for position, arg in enumerate(node.args):
        if isinstance(arg, Node):
            yield (position,), arg
        elif isinstance(arg, (list, tuple)):
            for index, item in enumerate(arg):
                if isinstance(item, Node):
                    yield (position, index), item
    for name, arg in node.kwargs.items():
        if isinstance(arg, Node):
            yield name, arg


def _set_operand(node: Node, key, value: Node) -> None:
    """Point ``node``'s operand at ``key`` (``_keys``) at ``value``."""
    if isinstance(key, str):
        node.update_kwarg(key, value)
        return
    args = list(node.args)
    if len(key) == 1:
        args[key[0]] = value
    else:
        items = list(args[key[0]])
        items[key[1]] = value
        args[key[0]] = items
    node.args = tuple(args)


def _schema_key(node: Node, name: str):
    """The key (``_keys``) of ``node``'s argument ``name``, positional or
    keyword."""
    for position, argument in enumerate(node.target._schema.arguments):
        if argument.name == name:
            return (position,) if position < len(node.args) else name
    raise KeyError(name)


def _operand(node: Node, key):
    """``node``'s operand at ``key`` (``_keys``), or None."""
    if isinstance(key, str):
        return node.kwargs.get(key)
    arg = node.args[key[0]] if key[0] < len(node.args) else None
    return arg[key[1]] if len(key) == 2 else arg


def _elementwise(node, key, order, keys):
    """Orders of an op combining operands ``keys`` element by element,
    from operand (or result) ``key``'s ``order``."""
    out = _shape(node)
    known = out if key == _RESULT else _shape(_operand(node, key))
    result = _aligned(order, known, out)
    orders = {_RESULT: result}
    for each, operand in _keys(node):
        orders[each] = (
            _aligned(result, out, _shape(operand)) if each in keys else None
        )
    return orders


def _reduced_dims(node, rank):
    dims = get_arg_value(node, 1, "dim")
    if not dims:
        return set(range(rank))
    dims = [dims] if isinstance(dims, int) else dims
    return {d % rank for d in dims}


def _reduction(node, key, order):
    """A sum, mean, amax or amin: the order ends on a reduced dim."""
    rank = len(_shape(node.args[0]))
    dims = _reduced_dims(node, rank)
    keepdim = get_arg_value(node, 2, "keepdim", False)
    kept = [d for d in range(rank) if keepdim or d not in dims]
    if key == _RESULT:
        dim = kept[order.dim] if not keepdim else order.dim
        return {(0,): DimOrder(dim, order.order)}
    if order.dim in dims:
        return {_RESULT: None}
    return {_RESULT: DimOrder(kept.index(order.dim), order.order)}


def _slice_bounds(node):
    """``(dim, start, end, step)`` of slice ``node``, clamped to its
    operand."""
    shape = _shape(node.args[0])
    dim = get_arg_value(node, 1, "dim", 0) % len(shape)
    start = window_start(node, shape[dim])
    end = get_arg_value(node, 3, "end", None)
    end = shape[dim] if end is None else end
    end = end + shape[dim] if end < 0 else end
    return dim, start, max(start, min(end, shape[dim])), window_step(node)


def _segment(order: DimOrder, start, end):
    """The order of positions ``start`` to ``end`` of ``order``'s dim, which
    must hold its own elements."""
    piece = order.order[start:end]
    if sorted(piece) != list(range(start, end)):
        raise _Stop(f"positions {start}:{end} mix with others")
    return _order(order.dim, [i - start for i in piece])


def _slice(node, key, order):
    """A slice of step 1, or a stepped one from its result."""
    dim, start, end, step = _slice_bounds(node)
    if order.dim != dim:
        return {_RESULT: order} if key != _RESULT else {(0,): order}
    if step != 1:
        raise _Stop(f"{node.name}: a stepped slice of a reordered result")
    if key != _RESULT:
        return {_RESULT: _segment(order, start, end)}
    size = _shape(node.args[0])[dim]
    inside = [start + i for i in order.order]
    return {(0,): _order(dim, [*range(start), *inside, *range(end, size)])}


def _runs(places) -> List[range]:
    """``places`` cut into runs of even steps."""
    runs, start = [], 0
    while start < len(places):
        end = start + 1
        step = places[end] - places[start] if end < len(places) else 1
        while end < len(places) and places[end] - places[end - 1] == step > 0:
            end += 1
        step = step if end > start + 1 else 1
        runs.append(range(places[start], places[end - 1] + 1, step))
        start = end
    return runs


def _contiguous_window(node, order: DimOrder):
    """``(start, length, pitch)`` of the runs in which the elements that
    stepped slice ``node`` reads lie in its operand held in ``order``: one
    run, or one in every ``pitch`` elements.

    Raises:
        _Stop: Its elements do not lie side by side, in order.
    """
    dim, start, end, step = _slice_bounds(node)
    places = {element: place for place, element in enumerate(order.order)}
    runs = _runs([places[i] for i in range(start, end, step)])
    first, size = runs[0], len(places)
    pitch = size // len(runs)
    even = [
        range(at, at + len(first)) for at in range(first.start, size, pitch)
    ]
    is_one_of_equal_parts = first.start % len(first) == pitch % len(first) == 0
    if runs != even or len(runs) > 1 and not is_one_of_equal_parts:
        raise _Stop(f"{node.name}: its elements are not side by side")
    return first.start, len(first), pitch


def _cat(node, key, order):
    """A cat: along another dim every piece takes the order; along its own
    dim each piece its part of it."""
    pieces = node.args[0]
    rank = len(_shape(node))
    dim = get_arg_value(node, 1, "dim", 0) % rank
    if order.dim != dim:
        orders = {(0, i): order for i in range(len(pieces))}
        orders[_RESULT] = order
        return orders
    sizes = [_shape(p)[dim] for p in pieces]
    offsets = [sum(sizes[:i]) for i in range(len(pieces))]
    if key == _RESULT:
        return {
            (0, i): _segment(order, offsets[i], offsets[i] + sizes[i])
            for i in range(len(pieces))
        }
    index = key[1]
    whole = list(range(sum(sizes)))
    whole[offsets[index] : offsets[index] + sizes[index]] = [
        offsets[index] + i for i in order.order
    ]
    return {_RESULT: _order(dim, whole)}


def _pad(node, key, order):
    """A ``constant_pad_nd``: the padding keeps its place."""
    pads = node.args[1]
    rank = len(_shape(node))
    side = 2 * (rank - 1 - order.dim)
    before, after = (pads[side], pads[side + 1]) if side < len(pads) else (0, 0)
    if before < 0 or after < 0:
        raise _Stop(f"{node.name} crops the reordered dim")
    if key == _RESULT:
        return {(0,): _segment(order, before, len(order.order) - after)}
    size = len(order.order)
    inside = [before + i for i in order.order]
    tail = range(before + size, before + size + after)
    return {_RESULT: _order(order.dim, [*range(before), *inside, *tail])}


def _norm(node, key, order):
    """An RMS or layer norm: the order passes through, and its weight and
    bias take it when the dim is a normalized one."""
    rank = len(_shape(node))
    normalized = len(node.args[1])
    affine = None
    if order.dim >= rank - normalized:
        affine = DimOrder(order.dim - rank + normalized, order.order)
    orders = {_RESULT: order, (0,): order}
    for name in ("weight", "bias"):
        if any(a.name == name for a in node.target._schema.arguments):
            orders[_schema_key(node, name)] = affine
    return orders


def _gemm_roles(node):
    """Each operand's and the result's dim roles, by key: a letter of
    ``MatrixOp`` or ``("b", i)``, batch dim ``i`` counted from the
    innermost.  A dim of block scales that has one for a block of the operand's
    elements is ``"block"``."""
    stored = MATRIX_OPS.get(node.target)
    scales = "input_scale", "weight_scale"
    if node.target in _ATTENTIONS:
        scales = "query_scale", "key_scale", "value_scale"
        operands, result = _ATTENTION_OPERANDS, "rn"
    elif stored is not None:
        keys = _schema_key(node, "input"), _schema_key(node, "weight")
        operands, result = dict(zip(keys, stored)), stored.result
    else:
        stored = _GEMMS[node.target]
        operands, result = dict(zip([(0,), (1,)], stored)), stored.result
    roles = {}
    for key, letters in [*operands.items(), (_RESULT, result)]:
        value = node if key == _RESULT else _operand(node, key)
        if value is None:
            continue
        batch = len(_shape(value)) - len(letters)
        if batch < 0:
            raise _Stop(f"{node.name}: a GEMM of a vector")
        roles[key] = [("b", batch - 1 - d) for d in range(batch)]
        roles[key] += list(letters)
    for name, key in zip(scales, operands):
        if isinstance(node.kwargs.get(name), Node):
            blocked = "k" if "k" in roles[key] else "t"
            roles[name] = [r if r != blocked else "block" for r in roles[key]]
    if any(a.name == "bias" for a in node.target._schema.arguments):
        key = _schema_key(node, "bias")
        if _operand(node, key) is not None:
            roles[key] = ["n"]
    return roles


def _gemm(node, key, order):
    """A GEMM: the contraction ends the order when both operands carry it;
    rows, output features and batch dims carry it to the result.  All of an
    attention but the features has a place of its own, in the mask."""
    roles = _gemm_roles(node)
    if key not in roles:
        raise _Stop(f"{node.name}: an order of operand {key}")
    role = roles[key][order.dim]
    is_placed = node.target in _ATTENTIONS
    if role == "block" or is_placed and role not in ("k", "n"):
        raise _Stop(f"{node.name}: an order of {role}")
    block = node.kwargs.get("block_size")
    if role == "k" and block is not None:
        if _within_blocks(order, block) != order:
            raise _Stop(f"{node.name}: a GEMM over mixed blocks", block)
    codes = (node.kwargs.get(name) for name in ("input_code", "weight_code"))
    if any(code is not None and len(_shape(code)) > 1 for code in codes):
        raise _Stop(f"{node.name}: a codebook for each group of elements")
    orders = {}
    for each, dims in roles.items():
        orders[each] = None
        if role in dims:
            dim = dims.index(role)
            operand = node if each == _RESULT else _operand(node, each)
            if _shape(operand)[dim] != 1:
                orders[each] = DimOrder(dim, order.order)
    return orders


def _block_quantize(node, key, order):
    """A quantize in blocks, or its scales or codes: the codes hold the order
    of the input, and so do the scales, but along the dim of the blocks."""
    is_part = node.target is operator.getitem
    quantize = node.args[0] if is_part else node
    if quantize.target is not quantized_ops.quantize_mx.default:
        raise _Stop(f"{node.name}: a part of {quantize.target}")
    value, _, axes, block = quantize.args[:4]
    if key not in (_RESULT, (0,)) or any(
        len(_shape(table)) > 1 for table in quantize.all_input_nodes[1:]
    ):
        raise _Stop(f"{node.name}: a quantize by rows")
    if order.dim not in [axis % len(_shape(value)) for axis in axes]:
        return {_RESULT: order, (0,): order}
    if _within_blocks(order, block) != order:
        raise _Stop(f"{node.name}: a quantize over mixed blocks", block)
    is_scale = is_part and node.args[1] == 0
    if is_scale and key == _RESULT:
        raise _Stop(f"{node.name}: an order of the blocks")
    return {_RESULT: None if is_scale else order, (0,): order}


def _indexed(node, key, order):
    """A read, or a write of values, at positions of one dim: the other dims
    carry the order between the buffer, the values and the result."""
    is_write = node.target is aten.index_put.default
    if key not in (_RESULT, (0,)) and not (is_write and key == (2,)):
        raise _Stop(f"{node.name}: reordered positions")
    out = _shape(node)
    indices = node.args[1]
    placed = [d for d, index in enumerate(indices) if index is not None]
    known = out if key == _RESULT else _shape(_operand(node, key))
    orders = {each: None for each in (_RESULT, *dict(_keys(node)))}
    result = _aligned(order, known, out)
    if result is None:
        return orders
    if (
        len(placed) != 1
        or len(_shape(indices[placed[0]])) != 1
        or result.dim == placed[0]
    ):
        raise _Stop(f"{node.name}: positions along the reordered dim")
    orders[_RESULT] = orders[(0,)] = result
    if is_write:
        orders[(2,)] = _aligned(result, out, _shape(node.args[2]))
    return orders


def _row_move(node, key, order):
    """A move of whole rows carries an order of any dim behind these."""
    source, result = _ROW_MOVES[node.target]
    if key == _RESULT:
        source, result = result, source
    selects = node.target is aten.index_select.default
    if key not in ((0,), _RESULT) or order.dim < source:
        raise _Stop(f"{node.name}: an order of the rows")
    if selects and node.args[1] != 0:
        raise _Stop(f"{node.name}: a selection of other elements than rows")
    orders = {each: None for each in (_RESULT, *dict(_keys(node)))}
    other = (0,) if key == _RESULT else _RESULT
    orders[key] = order
    orders[other] = DimOrder(order.dim - source + result, order.order)
    return orders


def _quantize_keys(node: Node) -> set:
    """The keys (``_keys``) of the operands quantize, dequantize or vmap
    ``node`` combines elementwise (``_QUANTIZE_OPERANDS``)."""
    return {_schema_key(node, n) for n in _QUANTIZE_OPERANDS[node.target]}


def _relate(node: Node, key, order: DimOrder, relation=None) -> dict:
    """The order each operand and the result of ``node`` must hold, by key
    (``_keys``, ``_RESULT``), when operand (or result) ``key`` holds
    ``order``; None for the model's own.  An op of no rule here is related
    by ``relation`` (``Backend.dim_order_relation``) when it knows it.

    Raises:
        _Stop: ``node`` cannot take the order there.
    """
    target = node.target
    if node.op != "call_function":
        raise _Stop(f"{node.name}: a {node.op}")
    if target in _VIEWS:
        source, out = _shape(node.args[0]), _shape(node)
        if key == _RESULT:
            return {(0,): _regrouped(order, out, source)}
        return {_RESULT: _regrouped(order, source, out)}
    if target in _PERMUTES:
        dims = permutation(node, len(_shape(node)))
        if key == _RESULT:
            return {(0,): DimOrder(dims[order.dim], order.order)}
        return {_RESULT: DimOrder(dims.index(order.dim), order.order)}
    if target is _EXPAND:
        source, out = _shape(node.args[0]), _shape(node)
        if key == _RESULT:
            return {(0,): _aligned(order, out, source)}
        return {_RESULT: _aligned(order, source, out)}
    if target is aten.slice.Tensor:
        return _slice(node, key, order)
    if target is aten.cat.default:
        return _cat(node, key, order)
    if target is aten.constant_pad_nd.default:
        return _pad(node, key, order)
    if target in _REDUCTIONS:
        return _reduction(node, key, order)
    if target in _NORMS:
        return _norm(node, key, order)
    if target in _SOFTMAXES:
        return {_RESULT: order, (0,): order}
    if target in _GEMMS or target in MATRIX_OPS or target in _ATTENTIONS:
        return _gemm(node, key, order)
    if target in (aten.index.Tensor, aten.index_put.default):
        return _indexed(node, key, order)
    if target in _ROW_MOVES:
        return _row_move(node, key, order)
    if target in (quantized_ops.quantize_mx.default, operator.getitem):
        return _block_quantize(node, key, order)
    if target is aten.copy_.default:
        return _elementwise(node, key, order, {(0,), (1,)})
    if target in _QUANTIZE_OPERANDS:
        # A block's scale, or a codebook row per head or channel group,
        # ties elements to their places.
        tables = [o for k, o in _keys(node) if k not in _quantize_keys(node)]
        if get_arg_value(node, 4, "block_size") is not None or any(
            len(_shape(t)) > 1 for t in tables
        ):
            raise _Stop(f"{node.name}: a quantize by blocks or rows")
        return _elementwise(node, key, order, _quantize_keys(node))
    if target in _COPIES or is_elementwise_op(node):
        return _elementwise(node, key, order, {k for k, _ in _keys(node)})
    related = relation(node, key, order) if relation is not None else None
    if related is not None:
        return related
    raise _Stop(f"{node.name}: {target} takes no order")


def _stepped_dim(node: Node) -> Optional[int]:
    """The dim of its operand of which ``node``, a slice, reads every ``k``-th
    element (``k > 1``); None if it reads neighbours."""
    if not is_window(node) or window_step(node) == 1:
        return None
    shape = _shape(node.args[0])
    dim = get_arg_value(node, 1, "dim", 0) % len(shape)
    return dim if shape[dim] > 1 else None


def _is_stack(node: Node) -> bool:
    """Whether ``node`` interleaves different pieces."""
    pieces = _interleaved(node)
    return pieces is not None and len(set(pieces)) > 1


def _seed_order(source: Node, dim: int) -> DimOrder:
    """The order of ``source``'s ``dim`` that puts the elements each of the
    slices stepping along it reads side by side: the slices' picks in turn, by
    start, over the span they cover, the other elements of the span after
    them, and every element outside it in place.  A stack has its pieces side
    by side."""
    shape = _shape(source)
    size = shape[dim]
    if dim == len(shape) - 1 and _is_stack(source):
        step = len(_interleaved(source))
        return DimOrder(dim, _deinterleaved(step, size // step))
    picks = sorted(
        list(range(*_slice_bounds(user)[1:]))
        for user in source.users
        if _stepped_dim(user) == dim
    )
    picked = [i for pick in picks for i in pick]
    if len(set(picked)) != len(picked):
        raise _Stop(f"{source.name}: its stepped slices overlap")
    low, high = min(picked), max(picked) + 1
    rest = [i for i in range(low, high) if i not in set(picked)]
    order = [*range(low), *picked, *rest, *range(high, size)]
    return DimOrder(dim, tuple(order))


def _interleaved(node: Node) -> Optional[Sequence[Node]]:
    """The pieces, each ``[..., n, 1]``, that ``node`` interleaves along its
    last dim (``torch.stack(pieces, -1).flatten(-2)``), one as often as it is
    repeated (``repeat_interleave``: an expand of a new dim, a clone and a
    reshape); None for any other node."""
    if node.op != "call_function" or node.target not in _VIEWS:
        return None
    joined = node.args[0]
    if not _is_tensor(node) or not _is_tensor(joined) or joined.value.ndim < 2:
        return None
    *outer, count = _shape(joined)
    if count == 1 or _shape(node) != (*outer[:-1], outer[-1] * count):
        return None
    while joined.target in _COPIES:
        joined = joined.args[0]
    if joined.target is aten.cat.default:
        pieces = joined.args[0]
    elif joined.target is aten.expand.default:
        pieces = [joined.args[0]] * count
    else:
        return None
    is_piece = [_shape(piece) == (*outer, 1) for piece in pieces]
    return pieces if all(is_piece) else None


def _new(node: Node, target, *args, **kwargs) -> Node:
    """An op ahead of ``node``, or behind its last operand if that is ``node``
    or reads it, with the dtype of ``node`` and its shape propagated."""
    with node.graph.inserting_before(node):
        new = node.graph.call_function(target, args, kwargs)
    last = max(new.all_input_nodes)
    if last > new:
        last.append(new)
    propagate_shape(new, node.graph.owning_module)
    new.meta["dtype"] = node.meta.get("dtype")
    return new


def _pick(
    node: Node, dim, places, stateful, may_part
) -> Optional[Callable[[], Node]]:
    """What makes the elements of ``node`` at ``places`` of dim ``dim``, or None
    if single elements would have to move for it.

    A constant is picked at compile time.  An op that hands the order on is
    made anew on the picks of its operands, one that computes only if nothing
    else reads it.  Else each run of ``places`` is picked for itself: in an
    interleave of ``k`` pieces every ``k``-th element is one of them, a cat
    has a part in some of its pieces, and a run of neighbours is a slice.

    Args:
        node: A value that a group reads and does not hold.
        dim: The dim.
        places: The positions, all of the dim in another order or some.
        stateful: Each program's state buffers, which no pick may stand for.
        may_part: The target's ``Backend.may_part``.
    """
    if not _is_tensor(node):
        return None
    shape = _shape(node)
    order = DimOrder(dim, tuple(places))
    if _order(dim, places) is None and len(places) == shape[dim]:
        return lambda: node
    if node.op == "get_attr":
        module = node.graph.owning_module
        if node.target in stateful.get(module, ()):
            return None
        return lambda: _picked_constant(node, order)
    if node.op != "call_function":
        return None
    computes = node.target in _COPIES or is_elementwise_op(node)
    is_free = all(may_part(operand, node) for operand in node.all_input_nodes)
    is_move = node.target in (*_VIEWS, *_PERMUTES, _EXPAND, aten.cat.default)
    if is_free and (is_move or computes and len(node.users) == 1):
        parts = _picked_operands(node, order, stateful, may_part)
        if parts is not None:
            return lambda: _made_on(node, order, parts)
    pieces = _interleaved(node) if dim == len(shape) - 1 else None
    if pieces:
        return _picked_pieces(node, pieces, places)
    runs = _runs(places)
    parts = _own_places(node, dim, places)
    if parts is not None:
        parts = [
            _pick(piece, dim, own, stateful, may_part) for piece, own in parts
        ]
    elif len(runs) > _MOST_PARTS:
        return None
    elif len(runs) > 1:
        parts = [_pick(node, dim, run, stateful, may_part) for run in runs]
    elif runs[0].step == 1:
        args = node, dim, runs[0].start, runs[0].stop
        return lambda: _new(node, aten.slice.Tensor, *args)
    else:
        return None
    if None in parts:
        return None
    return lambda: _new(node, aten.cat.default, [p() for p in parts], dim)


def _own_places(node: Node, dim, places):
    """Each piece of a cat along ``dim`` with the ``places`` that are its own,
    counted from its start; None for any other node, or if the places of a
    piece do not follow each other."""
    if node.target is not aten.cat.default:
        return None
    along = get_arg_value(node, 1, "dim", 0) % len(_shape(node))
    if along != dim:
        return None
    parts, start, left = [], 0, list(places)
    for piece in node.args[0]:
        end = start + _shape(piece)[dim]
        own = list(itertools.takewhile(lambda i: start <= i < end, left))
        if own:
            parts.append((piece, [i - start for i in own]))
        left, start = left[len(own) :], end
    return None if left else parts


def _picked_pieces(node: Node, pieces, places):
    """``_pick`` of ``node``, which interleaves ``pieces`` (``_interleaved``):
    the cat of a run of neighbours of a piece for each run of ``places``.
    Runs that come again in every block, ``x0 x1 y0 y1 | x2 x3 y2 y3`` of
    ``x`` and ``y``, are cut from the pieces seen as ``[..., blocks, 2]``, so
    that their number does not grow with the blocks."""
    count, runs = len(pieces), _runs(places)
    if any(run.step != count for run in runs):
        return None
    *outer, size = _shape(node)
    size //= count
    each = next(
        n for n in range(1, len(runs) + 1) if _come_again(runs, n, count * size)
    )
    if each > _MOST_PARTS:
        return None
    blocks = len(runs) // each
    # What a block has of each piece.
    own = (runs[each].start - runs[0].start) // count if blocks > 1 else size
    first = runs[0].start // count // own

    def pick():
        parts = []
        for run in runs[:each]:
            shape = [*outer, size // own, own] if blocks > 1 else [*outer, size]
            part = _new(
                node, aten.reshape.default, pieces[run.start % count], shape
            )
            start = run.start // count % own
            windows = {len(shape) - 1: (start, start + len(run))}
            if blocks > 1:
                windows[len(shape) - 2] = first, first + blocks
            for dim, (begin, end) in windows.items():
                if end - begin < shape[dim]:
                    part = _new(node, aten.slice.Tensor, part, dim, begin, end)
            parts.append(part)
        if each > 1:
            part = _new(node, aten.cat.default, parts, len(shape) - 1)
        if blocks > 1:
            shape = [*outer, len(places)]
            part = _new(node, aten.reshape.default, part, shape)
        return part

    return pick


def _come_again(runs, each: int, size: int) -> bool:
    """Whether ``runs`` are the same ``each`` runs in every block of a row of
    ``size``, which has whole blocks."""
    if len(runs) % each or len(runs) == each:
        return len(runs) == each
    block = runs[each].start - runs[0].start
    begin = runs[0].start // block * block if block > 0 else 0
    return (
        block > 0
        and size % block == 0
        and all(begin <= r.start < r.stop <= begin + block for r in runs[:each])
        and all(
            (late.start - run.start, len(late)) == (block, len(run))
            for run, late in zip(runs, runs[each:])
        )
    )


def _picked_constant(node: Node, order: DimOrder) -> Node:
    module, places = node.graph.owning_module, list(order.order)
    with node.graph.inserting_after(node):
        new = create_getattr_from_value(
            module,
            node.graph,
            node.target + "_reordered",
            reordered_tensor(
                fetch_attr(module, node.target), order.dim, places
            ),
            derived_producer(node, reordered_tensor, order.dim, places),
        )
    propagate_shape(new, module)
    new.meta["dtype"] = node.meta.get("dtype")
    return new


def _picked_operands(node: Node, order: DimOrder, stateful, may_part):
    """The picks (``_pick``) of the operands on which ``node`` gives its
    elements in ``order``, by key; None if one cannot be had."""
    try:
        needed = _relate(node, _RESULT, order)
    except _Stop:
        return None
    parts = {
        key: _pick(_operand(node, key), own.dim, own.order, stateful, may_part)
        for key, own in needed.items()
        if key != _RESULT and own is not None
    }
    return None if None in parts.values() else parts


def _made_on(node: Node, order: DimOrder, parts) -> Node:
    """``node`` made anew with the operands ``parts`` (``_picked_operands``)."""
    shape = list(_shape(node))
    if not parts and len(order.order) == shape[order.dim]:
        # It is the same in any order: broadcast along the dim.
        return node
    target, args = node.target, node.args
    if target in _VIEWS or target is _EXPAND:
        if len(order.order) != shape[order.dim]:
            shape[order.dim] = len(order.order)
            target = _EXPAND if target is _EXPAND else aten.reshape.default
            args = args[0], shape
    operands = {key: make() for key, make in parts.items()}
    with node.graph.inserting_before(node):
        new = node.graph.call_function(target, args, node.kwargs)
    for key, operand in operands.items():
        _set_operand(new, key, operand)
    propagate_shape(new, node.graph.owning_module)
    new.meta["dtype"] = node.meta.get("dtype")
    # A view asking for a constant in a stored form asks for the reordered
    # constant in that form (``decide_stored_layouts``).
    if STORED_AS in node.meta:
        new.meta[STORED_AS] = node.meta[STORED_AS] + "_reordered"
    return new


def _same_values(graphs) -> Dict[Node, List[Node]]:
    """By node, those on the other side of a ``cond`` that stand for the same
    value: an operand and the input of a branch, a branch's result and the
    ``getitem`` that reads it."""
    same = {}

    def link(outside, inside):
        if isinstance(outside, Node) and isinstance(inside, Node):
            same.setdefault(outside, []).append(inside)
            same.setdefault(inside, []).append(outside)

    for module in [part for graph in graphs for part in graph.modules()]:
        if not isinstance(module, GraphModule):
            continue
        for cond in module.graph.find_nodes(op="call_function", target=_COND):
            for branch in cond.args[1:3]:
                inside = fetch_attr(module, branch.target).graph
                inputs = inside.find_nodes(op="placeholder")
                for operand, given in zip(cond.args[3], inputs):
                    link(operand, given)
                results = inside.output_node().args[0]
                same.update((r, []) for r in results if r not in same)
                for part in cond.users:
                    link(part, results[part.args[1]])
    return same


class _Group:
    """The values that take one dim order together, grown from a seed over
    the programs of a set (``reorder_stepped_reads``).

    Attributes:
        orders: Each value of the group -> the order it is computed in.
        states: Each state buffer of the group, by tensor id -> its order.
        copies: ``(reader, key)`` -> ``(operand, order, pick)``: an operand
            read in an order that ``pick`` makes (``_pick``).
        remade: The stack a group is grown from -> what makes it in the order.
        windows: Each stepped slice the order turns contiguous -> the
            window it becomes (``_contiguous_window``).
        same: What stands for the same value (``_same_values``).
        passed: The nodes of the pair reads restated as stepped slices
            (``_restate_pair_reads``), unread until restored or erased,
            which the group passes by.
    """

    def __init__(
        self, holders, stateful, decided, may_part, relation=None, passed=()
    ):
        self.holders = holders
        self.stateful = stateful
        self.decided = decided
        self.may_part = may_part
        self.relation = relation
        self.passed = passed
        # The groups before have rewritten the programs.
        self.same = _same_values(stateful)
        self.orders: Dict[Node, DimOrder] = {}
        self.states: Dict[int, DimOrder] = {}
        self.copies = {}
        self.remade = {}
        self.windows = {}
        self.queue = []

    def grow(self, seed: Node, order: DimOrder) -> None:
        """Take ``seed`` in ``order``, then every value the rule ties to it.

        Raises:
            _Stop: The rule meets an op, input or output that takes no
                order.
        """
        self.take(seed, order)
        while self.queue:
            self.visit(self.queue.pop())

    def is_in_branch(self, node: Node) -> bool:
        """Whether ``node`` is an input or a result of a ``cond``'s branch."""
        is_of_program = node.graph.owning_module in self.stateful
        return node in self.same and not is_of_program

    def take(self, node: Node, order: Optional[DimOrder]) -> None:
        """Make ``node`` a value of the group, computed in ``order``; None
        asks for the model's order."""
        if order is None:
            if node in self.orders:
                raise _Stop(f"{node.name} is read in the model's order")
            return
        if node in self.orders:
            if self.orders[node] != order:
                raise _Stop(f"{node.name} is asked two orders")
            return
        if node.op == "placeholder" and not self.is_in_branch(node):
            raise _Stop(f"{node.name}: a program input")
        if node.op == "get_attr":
            self.take_state(node, order)
            return
        self.orders[node] = order
        self.queue.append(node)

    def take_state(self, node: Node, order: DimOrder) -> None:
        """Take the state buffer ``node`` reads in ``order``, in every
        program that holds it."""
        module = node.graph.owning_module
        if node.target not in self.stateful.get(module, ()):
            raise _Stop(f"{node.name}: a constant asked an order")
        tensor = id(fetch_attr(module, node.target))
        if self.decided is not None and self.decided.get(tensor) != order:
            raise _Stop(f"{node.name}: its order was decided otherwise")
        self.states[tensor] = order
        for holder in self.holders[tensor]:
            self.orders[holder] = order
            self.queue.append(holder)

    def read(self, reader: Node, key, operand: Node, order) -> None:
        """Have ``reader`` read ``operand`` (at ``key``) in ``order``: as a
        value of the group, or as a pick (``_pick``)."""
        if not isinstance(operand, Node):
            return
        pick = None
        if (
            order is not None
            and operand not in self.orders
            and self.may_part(operand, reader)
        ):
            pick = _pick(
                operand, order.dim, order.order, self.stateful, self.may_part
            )
        if pick is None:
            self.take(operand, order)
        else:
            self.copies[(reader, key)] = (operand, order, pick)

    def visit(self, node: Node) -> None:
        """Relate ``node``, a value of the group, to its producer's operands
        and to its readers."""
        order = self.orders[node]
        for other in self.same.get(node, ()):
            self.take(other, order)
        is_of_cond = (
            node.target is operator.getitem and node.args[0].target is _COND
        )
        if (
            node.op == "call_function"
            and not is_of_cond
            and node not in self.remade
        ):
            related = _relate(node, _RESULT, order, self.relation)
            for key, needed in related.items():
                if key != _RESULT:
                    self.read(node, key, _operand(node, key), needed)
        for user in node.users:
            if user in self.passed or user.target is _COND:
                continue
            if user.op == "output":
                if not self.is_in_branch(node):
                    raise _Stop(f"{node.name}: a program output")
                continue
            for key, operand in _keys(user):
                if operand is not node:
                    continue
                if (
                    key == (0,)
                    and is_window(user)
                    and window_step(user) > 1
                    and _slice_bounds(user)[0] == order.dim
                ):
                    self.windows[user] = _contiguous_window(user, order)
                    self.take(user, None)
                    continue
                related = _relate(user, key, order, self.relation)
                for each, needed in related.items():
                    if each == _RESULT:
                        self.take(user, needed)
                    elif each != key:
                        self.read(user, each, _operand(user, each), needed)


def _erase_unread(nodes, stateful) -> None:
    """Erase each of ``nodes`` that nothing reads any more, and what only
    it read; a constant no node reads leaves its graph module
    (``drop_constant``).  A state buffer (``stateful``) stays."""
    pending, erased = list(nodes), set()
    while pending:
        node = pending.pop()
        # A node read through several copies is listed once for each.
        if (
            node in erased
            or node.users
            or node.op not in ("call_function", "get_attr")
        ):
            continue
        module = node.graph.owning_module
        if node.op == "get_attr" and node.target in stateful.get(module, ()):
            continue
        operands = node.all_input_nodes
        node.graph.erase_node(node)
        erased.add(node)
        if node.op == "get_attr":
            drop_constant(module, node.target)
        pending.extend(operands)


def _read_window(node: Node, start, length, pitch) -> None:
    """Have stepped slice ``node`` read ``length`` elements from ``start`` on,
    in every ``pitch`` elements of the dim it steps along."""
    source, dim = node.args[0], _slice_bounds(node)[0]
    shape = _shape(source)
    if pitch == shape[dim]:
        node.args = (source, dim, start, start + length)
        return
    runs = [shape[dim] // pitch, pitch // length, length]
    blocks = [*shape[:dim], *runs, *shape[dim + 1 :]]
    nth = start // length
    source = _new(node, aten.reshape.default, source, blocks)
    source = _new(node, aten.slice.Tensor, source, dim + 1, nth, nth + 1)
    node.target = aten.reshape.default
    node.args = (source, list(_shape(node)))


def _apply(group: _Group) -> None:
    """Rewrite the programs to compute ``group`` in its order: its stepped
    slices read their contiguous windows, its operands are read through
    their picks, and each state buffer's contents are reordered."""
    for node, window in group.windows.items():
        _read_window(node, *window)
    made, replaced = {}, []
    for (reader, key), (operand, order, pick) in group.copies.items():
        if (operand, order) not in made:
            made[(operand, order)] = pick()
        _set_operand(reader, key, made[(operand, order)])
        replaced.append(operand)
    for stack, pick in group.remade.items():
        stack.replace_all_uses_with(pick())
        replaced.append(stack)
    _erase_unread(replaced, group.stateful)
    for tensor, order in group.states.items():
        holder = group.holders[tensor][0]
        value = fetch_attr(holder.graph.owning_module, holder.target)
        value.copy_(reordered_tensor(value, order.dim, list(order.order)))


def _pair_read(node: Node):
    """``(x, start, step)`` when ``node`` reads element ``start`` of each
    group of ``step`` of ``x``'s last dim through a view of the groups
    (``x.unflatten(-1, (-1, step))[..., start]``): a ``select`` of the
    view's last dim, or the ``squeeze`` of a one-wide ``slice`` of it;
    else None."""
    if node.op != "call_function":
        return None
    if node.target is aten.select.int:
        view, dim, start = node.args
    elif node.target in (aten.squeeze.dim, aten.squeeze.dims):
        dims = node.args[1]
        dims = list(dims) if isinstance(dims, (list, tuple)) else [dims]
        window = node.args[0]
        if (
            len(dims) != 1
            or not isinstance(window, Node)
            or not is_window(window)
            or window_step(window) != 1
        ):
            return None
        view = window.args[0]
        dim, start, end, _ = _slice_bounds(window)
        if end != start + 1 or dims[0] % len(_shape(view)) != dim:
            return None
    else:
        return None
    if not isinstance(view, Node) or view.target not in _VIEWS:
        return None
    x = view.args[0]
    if not isinstance(x, Node) or not isinstance(
        getattr(x, "value", None), torch.Tensor
    ):
        return None
    viewed, shape = _shape(view), _shape(x)
    step = viewed[-1]
    rank = len(viewed)
    if (
        dim % rank != rank - 1
        or step < 2
        or viewed[:-2] != shape[:-1]
        or viewed[-2] * step != shape[-1]
    ):
        return None
    return x, start % step, step


def _restate_pair_reads(graphs) -> list:
    """Restate each pair read (``_pair_read``) of ``graphs`` as the stepped
    slice of its operand that reads the same elements, the seed form;
    ``(slice, read, chain)`` for each: the read, left in place unread to
    restore one the order does not make contiguous
    (``_restore_pair_reads``), and its chain of nodes from the operand,
    which a group passes by (``_Group.passed``)."""
    restated = []
    for graph in graphs:
        for node in list(graph.graph.nodes):
            found = _pair_read(node)
            if found is None:
                continue
            x, start, step = found
            chain, link = [], node
            while link is not x:
                chain.append(link)
                link = link.args[0]
            with graph.graph.inserting_before(node):
                stepped = graph.graph.call_function(
                    aten.slice.Tensor,
                    (x, len(_shape(x)) - 1, start, _shape(x)[-1], step),
                )
            propagate_shape(stepped, graph)
            stepped.meta["dtype"] = node.meta.get("dtype")
            node.replace_all_uses_with(stepped)
            restated.append((stepped, node, chain))
    return restated


def _restore_pair_reads(restated, stateful, ordered) -> None:
    """Put back each pair read (``_restate_pair_reads``) whose stepped slice
    still steps and holds no order (``ordered``, the values of the groups
    applied), and erase the others: a group passes a read by, so only its
    stepped slice reads an operand in the group's order."""
    for stepped, read, _ in restated:
        if _stepped_dim(stepped) is not None and stepped not in ordered:
            stepped.replace_all_uses_with(read)
            stepped.graph.erase_node(stepped)
    _erase_unread([read for _, read, _ in restated], stateful)


def reorder_stepped_reads(
    graphs: Sequence[GraphModule],
    decided: Optional[dict],
    may_part: Callable[[Node, Node], bool],
    relation=None,
) -> Dict[int, DimOrder]:
    """Rewrite ``graphs``, the programs of one set, in place so each value
    read by slices stepping along a dim is computed in the order that makes
    those slices contiguous, when the module docstring's rule holds for the
    group of values that order spreads to.

    Args:
        graphs: The lowered programs.
        decided: The state buffers' orders a call over the set's first
            programs returned, for programs lowered later, which take a
            state in exactly that order; None for that first call.
        may_part: The target's ``Backend.may_part``.
        relation: The target's relation of its own ops' orders
            (``Backend.dim_order_relation``); None for a target that has
            none.

    Returns:
        The order of each state buffer a group reordered, by tensor id.

    Raises:
        NotImplementedError: A program lowered later reads a state buffer
            the set reordered, but no group of it takes that order.
    """
    # The state buffers each program holds, and each one's readers by
    # tensor, in every program.
    stateful = {graph: state_buffers(graph) for graph in graphs}
    holders = {}
    for graph in graphs:
        for node in graph.graph.find_nodes(op="get_attr"):
            if node.target in stateful[graph]:
                tensor = id(fetch_attr(graph, node.target))
                holders.setdefault(tensor, []).append(node)
    restated = _restate_pair_reads(graphs)
    # A chain node another op still reads (a view a non-pair read takes)
    # is not passed by: the group must visit that reader.
    passed = {node for _, read, chain in restated for node in chain}
    while any(not set(node.users) <= passed for node in passed):
        passed = {node for node in passed if set(node.users) <= passed}
    states, ordered = {}, set()
    tried = set()

    def grown(seed, order):
        """The group of ``seed`` in ``order``, or, where a block stops that, in
        the order that keeps the elements of each block."""
        group = _Group(holders, stateful, decided, may_part, relation, passed)
        try:
            if _is_stack(seed):
                pick = _pick(seed, order.dim, order.order, stateful, may_part)
                if pick is not None:
                    group.remade[seed] = pick
            group.grow(seed, order)
        except _Stop as stop:
            inside = stop.block and _within_blocks(order, stop.block)
            if not inside or inside == order:
                raise
            return grown(seed, inside)
        return group

    for graph in graphs:
        for node in list(graph.graph.nodes):
            # An erased node has no reader.
            if not node.users:
                continue
            dim = _stepped_dim(node)
            if dim is not None:
                source = node.args[0]
            elif _is_stack(node):
                source, dim = node, len(_shape(node)) - 1
            else:
                continue
            if (source, dim) in tried:
                continue
            tried.add((source, dim))
            try:
                order = _seed_order(source, dim)
                if _order(order.dim, order.order) is None:
                    # A dim of one element, or steps that lie so already.
                    continue
                group = grown(source, order)
            except _Stop as stop:
                logger.info(f"{source.name} keeps its order: {stop}")
                continue
            logger.info(
                f"{source.name}: {len(group.orders)} values reordered, "
                f"{len(group.windows)} stepped slices made contiguous"
            )
            _apply(group)
            states.update(group.states)
            ordered.update(group.orders)
    _restore_pair_reads(restated, stateful, ordered)
    if decided is not None:
        missed = [t for t, order in decided.items() if t in holders]
        missed = [t for t in missed if t not in states]
        if missed:
            raise NotImplementedError(
                "a program lowered later reads a reordered state buffer in "
                "the model's order"
            )
    for graph in graphs:
        graph.graph.lint()
        for part in graph.modules():
            if isinstance(part, GraphModule):
                part.recompile()
    return states
