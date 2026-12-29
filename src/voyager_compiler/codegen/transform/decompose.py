"""Rewrite an op no unit computes into ops the target's units do.

A target's decomposition table (``Backend.decompositions``) maps an op to
how its units compute it as a chain of ops they have.  Each op of the graph
that no unit computes as it stands and that the table names is replaced by
its chain; an op the table rewrites only in some instances keeps the
others.  ``transform()`` rewrites the model's ops, and a builder that
writes ops of its own, the flash attention's, rewrites its kernel's.  A
table rewrites floating-point arithmetic only: an integer op is index
arithmetic, which a chain of float ops would round.  A rule whose chain
computes integers exactly (``ExactOnIntegers``) rewrites integer ops too.
What is left is tabulated (``fold_constant_generators``) or run on the
control CPU.
"""

import operator
from dataclasses import dataclass
from typing import Callable

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.node_info import nested_graph_modules
from voyager_compiler.shape_prop import get_arg_value, propagate_shape

# Meta a chain's ops do not inherit from the op they replace: the value is
# their own, and the stored dtype is the result's only.
_OWN_META = ("val", "dtype")


@dataclass(frozen=True)
class ExactOnIntegers:
    """A table rule whose chain computes integer operands exactly (one-hot
    compares, float32 sums of integers below ``2**24``), so it rewrites an
    op of integer operands too.

    Attributes:
        rule: ``rule(node, emit)``, as any table entry.
    """

    rule: Callable

    def __call__(self, node, emit):
        return self.rule(node, emit)


def decompose_unsupported_ops(model: GraphModule, decompositions, unsupported):
    """Replace each floating-point op of ``model`` no unit computes by the
    chain the target's table gives it, when the table gives one, and an op
    of integer operands when its rule is ``ExactOnIntegers``; the ops of
    each ``cond`` branch and ``while_loop`` body too.

    Args:
        model: The graph module, rewritten in place.
        decompositions: The target's ``Backend.decompositions``: op ->
            ``entry(node, emit)``, which builds the chain with ``emit(target,
            *args, **kwargs)`` and returns its result -- for an op of several
            results, a tuple of one node per result, ``None`` for a result
            no op reads; for an identity, the operand itself, which keeps
            its own meta -- or returns ``None``, building nothing, for an
            instance it does not rewrite.
        unsupported: Whether no unit computes an op as it stands: in a
            model graph, whether ``Backend.unit_of`` gives a
            ``cpu_reason``; in a built kernel, whose builder places every
            op on a unit, true for each op, the table naming only ops its
            units lack.
    """
    for graph_module in list(nested_graph_modules(model)):
        _decompose_graph(graph_module, decompositions, unsupported)


def _decompose_graph(model: GraphModule, decompositions, unsupported):
    """``decompose_unsupported_ops`` on the ops of ``model``'s own graph,
    not those of its branches."""
    graph = model.graph
    for node in list(graph.nodes):
        # A rule can take a neighbour along.
        if node._erased or node.target not in decompositions:
            continue
        rule = decompositions[node.target]
        # A rule rewrites an op of integer operands only when its chain
        # computes them exactly.
        rewritable = _reads_floating_point(node) or isinstance(
            rule, ExactOnIntegers
        )
        if not rewritable or not unsupported(node):
            continue

        def emit(target, *args, op=node, **kwargs):
            with graph.inserting_before(op):
                made = graph.call_function(target, args, kwargs)
            made.meta.update(
                {k: v for k, v in op.meta.items() if k not in _OWN_META}
            )
            propagate_shape(made, model)
            return made

        _narrow_operands(node, emit)
        result = rule(node, emit)
        if result is None:
            continue
        if isinstance(result, tuple):
            _replace_results(node, result)
        else:
            if result not in node.all_input_nodes:
                result.meta["dtype"] = node.meta.get("dtype")
            node.replace_all_uses_with(result)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def _narrow_operands(node: Node, emit) -> None:
    """Have ``node`` read what is wider than its input through a cast, if its
    result has the input's dtype.

    PyTorch takes a norm's float32 weights beside a 16-bit input and gives 16
    bits; the chain of its steps would give float32."""
    value = node.value
    result = value[0] if isinstance(value, (tuple, list)) else value
    source = getattr(node.args[0], "value", None)
    if getattr(source, "dtype", None) != result.dtype:
        return
    for operand in node.all_input_nodes:
        held = operand.value
        if (
            isinstance(held, torch.Tensor)
            and held.is_floating_point()
            and held.ndim
            and torch.promote_types(held.dtype, result.dtype) != result.dtype
        ):
            cast = emit(
                torch.ops.aten._to_copy.default, operand, dtype=result.dtype
            )
            node.replace_input_with(operand, cast)


def _reads_floating_point(node: Node) -> bool:
    """Is ``node``'s first operand a floating-point tensor?"""
    source = node.args[0] if node.args else None
    value = getattr(source, "value", None)
    return isinstance(value, torch.Tensor) and value.is_floating_point()


def _replace_results(node: Node, results: tuple):
    """Point each ``getitem`` of multi-result ``node`` at its own result's
    node of the chain, and drop the ``getitem``.

    Raises:
        ValueError: a result some op reads has no node in ``results``, or
            ``node`` is read other than through ``getitem``.
    """
    for user in list(node.users):
        if user.target is not operator.getitem:
            raise ValueError(
                f"{node.name}: {user.name} reads its results other than "
                "through getitem"
            )
        replacement = results[user.args[1]]
        if replacement is None:
            raise ValueError(
                f"{node.name}: its decomposition gives no result "
                f"{user.args[1]}, which {user.name} reads"
            )
        replacement.meta["dtype"] = user.meta.get("dtype")
        user.replace_all_uses_with(replacement)
        node.graph.erase_node(user)


def positions_read(select) -> bool:
    """Does an op read the positions (the second result) of ``select``, a
    ``max`` or ``min`` along a dim?"""
    return any(
        user.target is operator.getitem and user.args[1] == 1
        for user in select.users
    )


def values_alone(node, reduction):
    """A ``max`` or ``min`` along a dim as the ``reduction`` (``amax``,
    ``amin``) over it, which has no positions.

    Args:
        node: The ``max.dim`` or ``min.dim``.
        reduction: Makes the node of the values from the source, the dims and
            ``keepdim``.

    Returns:
        The values and ``None`` for the positions; ``None`` if an op reads
        these.
    """
    if positions_read(node):
        return None
    source, dim = node.args[:2]
    keepdim = get_arg_value(node, 2, "keepdim", False)
    return reduction(source, [dim], keepdim), None
