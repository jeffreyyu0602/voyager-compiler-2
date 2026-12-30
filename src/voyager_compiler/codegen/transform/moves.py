"""Restate the moves of a graph so that loads can do them early: repeats and
selects as views around an expand or a slice, and each slice ahead of the ops
that would compute what it drops."""

import math
from dataclasses import dataclass, replace
from typing import Callable

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.node_info import (
    commutes_with_views,
    is_per_tensor_qdq,
    is_reduction,
    is_scalar_work,
    is_top_k,
    is_view,
    is_window,
    reduced_dims,
    window_start,
    window_step,
)
from voyager_compiler.shape_prop import get_arg_value, propagate_shape

__all__ = ["move_slices_up", "restate_repeats_and_selects"]

aten = torch.ops.aten

# The views that name the shape of their result.
_NAME_THEIR_SHAPE = (
    aten.reshape.default,
    aten.view.default,
    aten.expand.default,
)
_NORMS = (aten.rms_norm.default, aten.layer_norm.default)
_SOFTMAXES = (
    aten.softmax.int,
    aten.log_softmax.int,
    aten._log_softmax.default,
)


def restate_repeats_and_selects(model: GraphModule) -> GraphModule:
    """Have a ``repeat`` be an ``expand`` between two reshapes, and a
    ``select`` a ``slice`` of one element ahead of a reshape, so that every
    move is one of the few a load does.

    A ``select`` the CPU computes a scalar from stays.

    Args:
        model: The graph, shape-propagated, rewritten in place.

    Returns:
        ``model``.
    """
    for node in list(model.graph.nodes):
        if node.target is aten.repeat.default:
            steps = _repeat_steps(node)
        elif node.target is aten.select.int and not is_scalar_work(node):
            steps = _select_steps(node)
        else:
            continue
        value = node.args[0]
        for target, *args in steps:
            value = _insert(model, node, target, (value, *args))
        node.replace_all_uses_with(value)
        model.graph.erase_node(node)
    model.graph.lint()
    model.recompile()
    return model


def _repeat_steps(node: Node) -> list:
    """The ops that copy as the ``repeat`` ``node`` does: each dim that is
    repeated gets a dim of one element ahead of it, which is expanded."""
    counts = list(node.args[1])
    source = node.args[0].shape
    source = [1] * (len(counts) - len(source)) + list(source)
    apart, copied = [], []
    for count, size in zip(counts, source):
        if count != 1:
            apart.append(1)
            copied.append(count)
        apart.append(size)
        copied.append(size)
    return [
        (aten.reshape.default, apart),
        (aten.expand.default, copied),
        (aten.reshape.default, list(node.shape)),
    ]


def _select_steps(node: Node) -> list:
    """The slice of one element and the view that drops its dim; of a dim of
    one element the view alone."""
    source, dim, index = node.args
    view = (aten.reshape.default, list(node.shape))
    size = source.shape[dim]
    if size == 1:
        return [view]
    index %= size
    return [(aten.slice.Tensor, dim, index, index + 1), view]


@dataclass(frozen=True)
class _Window:
    """The elements ``start``, ``start + step``, .. below ``end`` of a dim."""

    dim: int
    start: int
    end: int
    step: int

    @property
    def size(self) -> int:
        return len(range(self.start, self.end, self.step))


def move_slices_up(
    model: GraphModule, may_part: Callable[[Node, Node], bool]
) -> GraphModule:
    """Move each slice ahead of the ops its input is computed with, so that
    only what is read is computed: ``norm(x + r)[:, -1:]`` becomes
    ``norm(x[:, -1:] + r[:, -1:])``.

    A slice passes pointwise ops, norms and reductions over other dims, and
    views, up to an input, a constant or a value with several readers; behind
    a norm or a reduction it may end anywhere, but not between two ops that
    ``may_part`` keeps together.  It stays where it is if one of the values it
    comes to is none of these.  It runs ahead of the passes that pad: a crop of
    theirs would undo the pad.

    Args:
        model: The graph, shape-propagated, rewritten in place.
        may_part: The target's ``Backend.may_part``.

    Returns:
        ``model``.
    """
    for node in list(model.graph.nodes):
        window = _window_of(node)
        if window is None or not _ahead(node.args[0], window, may_part):
            continue
        if _may_end_ahead(node.args[0], window, may_part, passed_fold=False):
            cut = _cut(model, node.args[0], window, may_part)
            node.replace_all_uses_with(cut)
            model.graph.erase_node(node)
    model.graph.lint()
    model.recompile()
    return model


def _window_of(node: Node):
    """What a slice with literal bounds reads; None for any other op."""
    if not is_window(node):
        return None
    dim = get_arg_value(node, 1, "dim", 0)
    end = get_arg_value(node, 3, "end")
    if any(isinstance(bound, Node) for bound in (*node.args[1:], end)):
        return None
    dim %= len(node.args[0].shape)
    size, step = node.args[0].shape[dim], window_step(node)
    start = window_start(node, size)
    return _Window(dim, start, start + node.shape[dim] * step, step)


def _is_end(value: Node) -> bool:
    """Whether a slice of ``value`` is one of a stored value: an input, a
    constant, one with several readers, or a slice of these."""
    return (
        value.op != "call_function"
        or len(value.users) > 1
        or (is_window(value) and _is_end(value.args[0]))
    )


def _may_end_ahead(value: Node, window: _Window, may_part, passed_fold) -> bool:
    """Whether a slice of ``value`` comes to a place to end at on each way
    up; ``passed_fold`` tells that it has passed a norm or a reduction."""
    if _is_end(value):
        return True
    operands = _ahead(value, window, may_part)
    if operands is None:
        return passed_fold
    passed_fold |= _folded(value) is not None
    return all(
        _may_end_ahead(operand, cut, may_part, passed_fold)
        for operand, cut in operands.items()
    )


def _cut(model: GraphModule, value: Node, window: _Window, may_part) -> Node:
    """What ``window`` reads of ``value``, sliced as early as it can be."""
    operands = None if _is_end(value) else _ahead(value, window, may_part)
    if operands is None:
        bounds = (window.dim, window.start, window.end, window.step)
        ahead_of = value.next
        while ahead_of.op in ("placeholder", "get_attr"):
            ahead_of = ahead_of.next
        return _insert(model, ahead_of, aten.slice.Tensor, (value, *bounds))
    for operand, cut in operands.items():
        value.replace_input_with(operand, _cut(model, operand, cut, may_part))
    if value.target in _NAME_THEIR_SHAPE:
        shape = list(value.shape)
        shape[window.dim] = window.size
        value.update_arg(1, shape)
    propagate_shape(value, model)
    return value


def _ahead(value: Node, window: _Window, may_part):
    """The window of each operand that ``value``'s op needs to compute
    ``window`` of its result alone, without the operands it needs whole; None
    if a slice does not pass the op."""
    if _is_end(value) or not all(
        may_part(operand, value) for operand in value.all_input_nodes
    ):
        return None
    source = value.args[0]
    if is_view(value):
        return _ahead_of_view(source, value, window)
    if commutes_with_views(value):
        return _ahead_of_pointwise(value, window)
    if is_per_tensor_qdq(value):
        return {source: window}
    folded = _folded(value)
    if folded is None:
        return None
    rank = len(source.shape)
    kept = [dim for dim in range(rank) if dim not in folded]
    dim = window.dim if rank == len(value.shape) else kept[window.dim]
    return {source: replace(window, dim=dim)} if dim in kept else None


def _ahead_of_view(source: Node, view: Node, window: _Window):
    """The dim of ``source`` that holds the one of ``window``, or of which it
    is the outermost part: rows 4 to 8 of ``[16, 64]`` seen from
    ``[1024]`` are the elements 256 to 512."""
    before = math.prod(view.shape[: window.dim])
    size = view.shape[window.dim]
    for dim, whole in enumerate(source.shape):
        if (
            math.prod(source.shape[:dim]) != before
            or whole % size
            or whole == 1
        ):
            continue
        inner = whole // size
        if inner > 1 and window.step > 1:
            return None
        start, end = window.start * inner, window.end * inner
        return {source: _Window(dim, start, end, window.step)}
    return None


def _ahead_of_pointwise(op: Node, window: _Window) -> dict:
    """The operands that vary along the dim of ``window``."""
    operands = {}
    for operand in op.all_input_nodes:
        dim = window.dim - len(op.shape) + len(operand.shape)
        if dim >= 0 and operand.shape[dim] != 1:
            operands[operand] = replace(window, dim=dim)
    return operands


def _folded(op: Node):
    """The dims of its input that a norm, softmax or reduction reads whole
    for one element; None for any other op."""
    if op.target in _NORMS:
        rank = len(op.args[0].shape)
        return list(range(rank - len(op.args[1]), rank))
    if op.target in _SOFTMAXES:
        return [op.args[1] % len(op.args[0].shape)]
    one_result = isinstance(op.value, torch.Tensor)
    if is_reduction(op) and one_result and not is_top_k(op):
        return reduced_dims(op, len(op.args[0].shape))
    return None


def _insert(model: GraphModule, ahead_of: Node, target, args) -> Node:
    """A new op ahead of another one, on values stored as its input is."""
    with model.graph.inserting_before(ahead_of):
        made = model.graph.call_function(target, args)
    propagate_shape(made, model)
    made.meta["dtype"] = args[0].meta.get("dtype")
    return made
