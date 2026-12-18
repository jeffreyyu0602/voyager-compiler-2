"""Reorder a dim's elements at their producers so a stepped read of it is a
contiguous one.

A read of every ``k``-th element along a tensor's last dim (``x[..., ::2]``,
an interleaved rotary's pairs, or ``x.unflatten(-1, (-1, 2))[..., 0]``, the
same read through a view of pairs, which is restated as that slice) is a
gather: its elements are not adjacent in memory.  When every op between the
producers of ``x`` and that read leaves the elements of the dim where they
are, the producers can write the dim in another order at no cost, each
step's elements side by side.  For a head of 8 features, the projection
writes ``x0 x2 x4 x6 x1 x3 x5 x7``, so
``x[..., ::2]`` becomes ``x[..., :4]`` and ``x[..., 1::2]`` becomes
``x[..., 4:]``.  ``Program.transform`` runs it for a target whose units
cannot read such a gather (``Backend.reads_stepped_last_dim``).

The rule.  A new order of one dim (``DimOrder``) is taken by a group of
values, grown from the source of the stepped reads.  Each op touching a
value of the group relates its operands' and result's orders:

- an elementwise op, a norm over the dim and a softmax carry the order to
  every operand and result along that dim (an operand broadcast along it
  takes none);
- a reshape, permute, expand, cat, slice or pad of step 1 carries it to the
  dim the elements land in, when the order can be stated there;
- a reduction over the dim ends it, and so does a stepped slice the order
  turns contiguous, which becomes that contiguous slice;
- a GEMM ends it on the contracted dim when both operands carry the same
  order, and carries an operand's output dim to the result's;
- a backend's own op relates the orders as the backend says
  (``Backend.dim_order_relation``), e.g. an attention ending it on the
  head dim its query and key contract;
- a write into a state buffer (a KV cache) carries it to the buffer, so to
  every program of the set that reads or writes the buffer.

An operand that must be read in the order but is no value of the group is
read through a copy made at no cost: a constant reordered at compile time
(a weight's rows, a norm's weight), or views of one, or an interleave of
pieces (``stack(..., -1).flatten(-2)``), whose reordered form is their
``cat``, or each element repeated ``k`` times (``repeat_interleave``),
whose reordered form is ``k`` copies side by side.  Any other op, a program
input or output, or a dim whose order cannot be stated stops the group, and
its programs stay as they are.
"""

import logging
import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.codegen.transform.data_layout import (
    STORED_AS,
    drop_constant,
)
from voyager_compiler.codegen.node_info import (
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
# Copies that keep each element where it is, beside the classifier's
# elementwise ops.
_COPIES = (aten.clone.default, aten._to_copy.default, aten.alias.default)
_SOFTMAXES = (
    aten._softmax.default,
    aten.softmax.int,
    aten._log_softmax.default,
)
_REDUCTIONS = (
    aten.sum.dim_IntList,
    aten.mean.dim,
    aten.amax.default,
    aten.amin.default,
)
_NORMS = (aten.rms_norm.default, aten.layer_norm.default)
# The layout each GEMM computes in when it names none (``ops/layout.py``).
_GEMM_LAYOUTS = {
    aten.mm.default: "xc,ck->xk",
    aten.bmm.default: "xc,ck->xk",
    aten.matmul.default: "xc,ck->xk",
    aten.linear.default: "xc,kc->xk",
    quantized_ops.linear.default: "xc,kc->xk",
    quantized_ops.matmul.default: "xc,ck->xk",
}
_LINEARS = (aten.linear.default, quantized_ops.linear.default)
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
    taken; the message says where."""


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


def _shape(node) -> Tuple[int, ...]:
    value = getattr(node, "value", None)
    if not isinstance(value, torch.Tensor):
        raise _Stop(f"{node}: no single tensor")
    return tuple(value.shape)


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
    if target[dim] != len(order.order):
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


def _contiguous_window(node, order: DimOrder):
    """``(start, end)`` of the step-1 slice that reads what stepped slice
    ``node`` reads, from its operand held in ``order``.

    Raises:
        _Stop: Its elements do not lie side by side, in order.
    """
    dim, start, end, step = _slice_bounds(node)
    picked = range(start, end, step)
    places = [order.order.index(i) for i in picked]
    if places != list(range(places[0], places[0] + len(places))):
        raise _Stop(f"{node.name}: its elements are not side by side")
    return places[0], places[0] + len(places)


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
    """Each GEMM operand's and the result's dim roles, by key: ``"x"``
    (rows), ``"c"`` (contraction), ``"k"`` (output features) or ``("b",
    i)``, batch dim ``i`` counted from the innermost."""
    layout = node.kwargs.get("layout", _GEMM_LAYOUTS[node.target])
    operands, output = layout.split("->")
    activation, weight = operands.split(",")
    roles = {}
    for key, letters in (((0,), activation), ((1,), weight)):
        rank = len(_shape(_operand(node, key)))
        if rank < 2:
            raise _Stop(f"{node.name}: a GEMM of a vector")
        roles[key] = [("b", rank - 3 - d) for d in range(rank - 2)]
        roles[key] += list(letters)
    rank = len(_shape(node))
    roles[_RESULT] = [("b", rank - 3 - d) for d in range(rank - 2)]
    roles[_RESULT] += list(output)
    if node.target in _LINEARS:
        bias = get_arg_value(node, 2, "bias")
        if bias is not None:
            roles[_schema_key(node, "bias")] = ["k"]
    return roles


def _gemm(node, key, order):
    """A GEMM: the contraction ends the order when both operands carry it;
    rows, output features and batch dims carry it to the result."""
    roles = _gemm_roles(node)
    role = roles[key][order.dim]
    orders = {}
    for each, dims in roles.items():
        orders[each] = None
        if role in dims:
            dim = dims.index(role)
            operand = node if each == _RESULT else _operand(node, each)
            if _shape(operand)[dim] != 1:
                orders[each] = DimOrder(dim, order.order)
    return orders


def _index_put(node, key, order):
    """A write of values into positions of one dim: the other dims carry
    the order between the buffer, the values and the result."""
    if key not in (_RESULT, (0,), (2,)):
        raise _Stop(f"{node.name} writes at reordered positions")
    out = _shape(node)
    indices = node.args[1]
    written = [d for d, index in enumerate(indices) if index is not None]
    known = out if key in (_RESULT, (0,)) else _shape(node.args[2])
    result = _aligned(order, known, out)
    if (
        len(written) != 1
        or len(_shape(indices[written[0]])) != 1
        or result.dim == written[0]
    ):
        raise _Stop(f"{node.name} writes along the reordered dim")
    orders = {each: None for each, _ in _keys(node)}
    orders[_RESULT] = orders[(0,)] = result
    orders[(2,)] = _aligned(result, out, _shape(node.args[2]))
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
    if target is aten.expand.default:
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
    if target in _GEMM_LAYOUTS:
        return _gemm(node, key, order)
    if target is aten.index_put.default:
        return _index_put(node, key, order)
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


def _stepped_last_dim_slice(node: Node) -> bool:
    """Whether ``node`` reads every ``k``-th element (``k > 1``) of its
    operand's last dim."""
    if not is_window(node) or window_step(node) == 1:
        return False
    rank = len(_shape(node.args[0]))
    return get_arg_value(node, 1, "dim", 0) % rank == rank - 1


def _seed_order(source: Node) -> DimOrder:
    """The order of ``source``'s last dim that puts the elements each of
    its stepped slices reads side by side: the slices' picks in turn, by
    start, over the span they cover, the other elements of the span after
    them, and every element outside it in place."""
    size = _shape(source)[-1]
    picks = sorted(
        list(range(*_slice_bounds(user)[1:]))
        for user in source.users
        if _stepped_last_dim_slice(user)
    )
    picked = [i for pick in picks for i in pick]
    if len(set(picked)) != len(picked):
        raise _Stop(f"{source.name}: its stepped slices overlap")
    low, high = min(picked), max(picked) + 1
    rest = [i for i in range(low, high) if i not in set(picked)]
    order = [*range(low), *picked, *rest, *range(high, size)]
    return DimOrder(len(_shape(source)) - 1, tuple(order))


def _interleaved_pieces(node: Node, order: DimOrder):
    """The pieces whose interleave ``node`` is, in order, when ``order``
    puts them side by side: ``node`` regroups a ``cat`` along a last dim
    of size one each (``torch.stack(pieces, -1).flatten(-2)``)."""
    if node.target not in _VIEWS or order.dim != len(_shape(node)) - 1:
        return None
    joined = node.args[0]
    if joined.target is not aten.cat.default:
        return None
    shape = _shape(joined)
    pieces = joined.args[0]
    if (
        get_arg_value(joined, 1, "dim", 0) % len(shape) != len(shape) - 1
        or any(_shape(p)[-1] != 1 for p in pieces)
        or _shape(node) != (*shape[:-2], shape[-2] * shape[-1])
        or order.order != _deinterleaved(shape[-1], shape[-2])
    ):
        return None
    return pieces


def _repeated_source(node: Node, order: DimOrder):
    """``(source, k)`` when ``node`` repeats each element of ``source``'s
    last dim ``k`` times (``repeat_interleave``: an unsqueeze, an expand of
    the new dim, a clone and a reshape) and ``order`` puts the repeats
    side by side."""
    if node.target not in _VIEWS or order.dim != len(_shape(node)) - 1:
        return None
    expanded = node.args[0]
    if expanded.target is aten.clone.default:
        expanded = expanded.args[0]
    if expanded.target is not aten.expand.default:
        return None
    unsqueezed = expanded.args[0]
    shape = _shape(expanded)
    if (
        unsqueezed.target is not aten.unsqueeze.default
        or _shape(unsqueezed) != (*shape[:-1], 1)
        or _shape(node) != (*shape[:-2], shape[-2] * shape[-1])
        or order.order != _deinterleaved(shape[-1], shape[-2])
    ):
        return None
    source = unsqueezed.args[0]
    if _shape(source) != shape[:-1]:
        return None
    return source, shape[-1]


class _Group:
    """The values that take one dim order together, grown from a seed over
    the programs of a set (``reorder_stepped_reads``).

    Attributes:
        orders: Each value of the group -> the order it is computed in.
        states: Each state buffer of the group, by tensor id -> its order.
        copies: ``(reader, key)`` -> ``(operand, order)``: an operand read
            in an order through a copy made at no cost.
        windows: Each stepped slice the order turns contiguous -> the
            bounds of that contiguous slice.
        passed: The nodes of the pair reads restated as stepped slices
            (``_restate_pair_reads``), unread until restored or erased,
            which the group passes by.
    """

    def __init__(self, holders, stateful, decided, relation=None, passed=()):
        self.holders = holders
        self.stateful = stateful
        self.decided = decided
        self.relation = relation
        self.passed = passed
        self.orders: Dict[Node, DimOrder] = {}
        self.states: Dict[int, DimOrder] = {}
        self.copies = {}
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
        if node.op == "placeholder":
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
        if node.target not in self.stateful[module]:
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
        value of the group, or through a copy made at no cost."""
        if not isinstance(operand, Node):
            return
        if order is None or operand in self.orders:
            self.take(operand, order)
        elif _free_copy(operand, order, self.stateful) is not None:
            self.copies[(reader, key)] = (operand, order)
        else:
            self.take(operand, order)

    def visit(self, node: Node) -> None:
        """Relate ``node``, a value of the group, to its producer's operands
        and to its readers."""
        order = self.orders[node]
        if node.op == "call_function":
            related = _relate(node, _RESULT, order, self.relation)
            for key, needed in related.items():
                if key != _RESULT:
                    self.read(node, key, _operand(node, key), needed)
        for user in node.users:
            if user in self.passed:
                continue
            if user.op == "output":
                raise _Stop(f"{node.name}: a program output")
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


def _free_copy(node: Node, order: DimOrder, stateful):
    """How ``node`` is read in ``order`` at no cost, or None: ``"node"``
    (it is the same in any order: broadcast along the dim),
    ``"constant"``, ``"view"`` (a view of such an operand), ``"pieces"``
    (an interleave, ``_interleaved_pieces``) or ``"repeats"``
    (``_repeated_source``).  ``stateful`` holds each program's state
    buffers, which no copy may stand for."""
    if node.op == "get_attr":
        module = node.graph.owning_module
        value = fetch_attr(module, node.target)
        if isinstance(value, torch.Tensor) and node.target not in (
            stateful[module]
        ):
            return "constant"
        return None
    if node.op != "call_function":
        return None
    if _interleaved_pieces(node, order) is not None:
        return "pieces"
    if _repeated_source(node, order) is not None:
        return "repeats"
    if node.target in _VIEWS + _PERMUTES + (aten.expand.default,):
        try:
            needed = _relate(node, _RESULT, order)[(0,)]
        except _Stop:
            return None
        if needed is None:
            return "node"
        if _free_copy(node.args[0], needed, stateful) is not None:
            return "view"
    return None


class _Copier:
    """Builds the copies a group reads operands through
    (``_free_copy``), each once."""

    def __init__(self, stateful):
        self.stateful = stateful
        self.made = {}

    def copy(self, node: Node, order: DimOrder) -> Node:
        if (node, order) not in self.made:
            self.made[(node, order)] = self._make(node, order)
        return self.made[(node, order)]

    def _make(self, node: Node, order: DimOrder) -> Node:
        kind = _free_copy(node, order, self.stateful)
        module = node.graph.owning_module
        graph = node.graph
        if kind == "node":
            return node
        if kind == "constant":
            value = fetch_attr(module, node.target)
            order_list = list(order.order)
            with graph.inserting_after(node):
                new = create_getattr_from_value(
                    module,
                    graph,
                    node.target + "_reordered",
                    reordered_tensor(value, order.dim, order_list),
                    derived_producer(
                        node, reordered_tensor, order.dim, order_list
                    ),
                )
        elif kind == "view":
            needed = _relate(node, _RESULT, order)[(0,)]
            source = self.copy(node.args[0], needed)
            with graph.inserting_before(node):
                new = graph.call_function(
                    node.target, (source, *node.args[1:]), node.kwargs
                )
            # A view asking for a constant in a stored form asks for the
            # reordered constant in that form (``decide_stored_layouts``).
            if STORED_AS in node.meta:
                new.meta[STORED_AS] = node.meta[STORED_AS] + "_reordered"
        else:
            if kind == "pieces":
                pieces = [
                    (
                        p.args[0]
                        if p.target is aten.unsqueeze.default
                        and _shape(p.args[0]) == _shape(p)[:-1]
                        else self._squeezed(p)
                    )
                    for p in _interleaved_pieces(node, order)
                ]
            else:
                source, count = _repeated_source(node, order)
                pieces = [source] * count
            with graph.inserting_before(node):
                new = graph.call_function(aten.cat.default, (pieces, order.dim))
        propagate_shape(new, module)
        new.meta["dtype"] = node.meta.get("dtype")
        return new

    @staticmethod
    def _squeezed(piece: Node) -> Node:
        """``piece`` without its last dim of one element."""
        with piece.graph.inserting_after(piece):
            new = piece.graph.call_function(
                aten.reshape.default, (piece, list(_shape(piece)[:-1]))
            )
        propagate_shape(new, piece.graph.owning_module)
        new.meta["dtype"] = piece.meta.get("dtype")
        return new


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
        if node.op == "get_attr" and node.target in stateful[module]:
            continue
        operands = node.all_input_nodes
        node.graph.erase_node(node)
        erased.add(node)
        if node.op == "get_attr":
            drop_constant(module, node.target)
        pending.extend(operands)


def _apply(group: _Group) -> None:
    """Rewrite the programs to compute ``group`` in its order: its stepped
    slices read their contiguous windows, its operands are read through
    their copies, and each state buffer's contents are reordered."""
    for node, (start, end) in group.windows.items():
        node.args = (node.args[0], node.args[1], start, end)
    copier = _Copier(group.stateful)
    replaced = []
    for (reader, key), (operand, order) in group.copies.items():
        _set_operand(reader, key, copier.copy(operand, order))
        replaced.append(operand)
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
        if window_step(stepped) > 1 and stepped not in ordered:
            stepped.replace_all_uses_with(read)
            stepped.graph.erase_node(stepped)
    _erase_unread([read for _, read, _ in restated], stateful)


def reorder_stepped_reads(
    graphs: Sequence[GraphModule],
    decided: Optional[dict],
    relation=None,
) -> Dict[int, DimOrder]:
    """Rewrite ``graphs``, the programs of one set, in place so each value
    read by slices stepping along its last dim is computed in the order
    that makes those slices contiguous, when the module docstring's rule
    holds for the group of values that order spreads to.

    Args:
        graphs: The lowered programs.
        decided: The state buffers' orders a call over the set's first
            programs returned, for programs lowered later, which take a
            state in exactly that order; None for that first call.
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
    for graph in graphs:
        for node in list(graph.graph.nodes):
            if node.graph is None or not _stepped_last_dim_slice(node):
                continue
            source = node.args[0]
            if source in tried:
                continue
            tried.add(source)
            group = _Group(holders, stateful, decided, relation, passed)
            try:
                group.grow(source, _seed_order(source))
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
        graph.recompile()
    return states
