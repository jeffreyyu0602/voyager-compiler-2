"""Lower a graph to Voyager's op set: core ATen plus the kept ops.

``transform()`` starts here.  Each ATen op outside core ATen and
``KEPT_OPS`` is replaced, in place, by the core ATen ops torch's default
decomposition table traces it into (``lowering_decompositions``), or, for
an op that table leaves whole, torch's reference decomposition of it
(``torch._decomp.decomposition_table``: a ``linalg_vector_norm`` becomes a
``pow``, a ``sum`` and a ``pow``); a transpose becomes a ``permute``, a
``.to`` a ``_to_copy`` and a ``view`` a ``reshape``, so the lowered graph
runs whatever the memory layout of its values.  An op that becomes a
single op keeps its node, with its name and metadata; the ops before it in
its decomposition are inserted ahead of it.  An op that writes in place is
left as it is.  Every other node -- quantized ops, ``operator`` calls,
control flow -- is not ATen and is kept.
"""

import torch
from torch._decomp import decomposition_table as reference_decompositions
from torch.fx import GraphModule

from voyager_compiler.codegen.aten_classifier import is_voyager_op
from voyager_compiler.export_utils import (
    decompose_node,
    lowering_decompositions,
)
from voyager_compiler.shape_prop import fetch_attr

_VIEW = torch.ops.aten.view.default
_RESHAPE = torch.ops.aten.reshape.default


def lower_to_core_aten(model: GraphModule) -> None:
    """Decompose each op of ``model`` outside Voyager's op set
    (``is_voyager_op``) into core ATen, in place, the ops of each graph a
    higher-order op takes (a ``cond`` branch, a ``while_loop`` body) too.

    Args:
        model: The graph module, its nodes' values propagated
            (``ShapeProp``); rewritten in place.

    Raises:
        ValueError: An op has no decomposition into Voyager's op set.
    """
    table = lowering_decompositions()
    _lower(model, table)


def _outside_op_set(graph) -> list:
    """The ``call_function`` nodes of ``graph`` outside Voyager's op set."""
    return [
        node
        for node in graph.nodes
        if node.op == "call_function" and not is_voyager_op(node.target)
    ]


def _lower(model: GraphModule, table: dict) -> None:
    """``lower_to_core_aten`` with ``table``, the decomposition table of
    this one lowering (``lowering_decompositions`` makes a new one each
    call).  The reference decomposition of each op that needs one is added
    to it, so a later decomposition that holds the op traces it the same
    way."""
    graph = model.graph
    for node in list(graph.nodes):
        # A higher-order op's graph operands (a ``cond``'s branches, a
        # ``while_loop``'s body) hold ops of their own.
        for operand in node.all_input_nodes:
            if operand.op != "get_attr":
                continue
            subgraph = fetch_attr(model, operand.target)
            if isinstance(subgraph, GraphModule):
                _lower(subgraph, table)
    # A decomposition may itself hold an op outside the op set, which the
    # next round lowers; a round that lowers nothing ends the loop.
    pending = _outside_op_set(graph)
    while pending:
        for node in pending:
            target = node.target
            by_reference = (
                target not in table and target in reference_decompositions
            )
            if by_reference:
                table[target] = reference_decompositions[target]
            before = set(graph.nodes)
            decompose_node(model, node, table)
            if by_reference and any(
                getattr(made.target, "namespace", None) == "prims"
                for made in graph.nodes
                if made not in before or made is node
            ):
                # The reference bottoms out in a torch prim where ATen has
                # no op for it: the op has no lowering into the op set.
                raise ValueError(
                    f"transform: {target} is not in Voyager's op set "
                    "(core ATen + kept ops)"
                )
        left = _outside_op_set(graph)
        if {n.target for n in left} >= {n.target for n in pending}:
            break
        pending = left
    # A ``view`` is legal only for the memory layout its operand had when
    # the model was traced, which no pass keeps and the accelerator does
    # not have: every one becomes the ``reshape`` of the same values.
    for node in graph.find_nodes(op="call_function", target=_VIEW):
        node.target = _RESHAPE
    for node in graph.nodes:
        if node.op == "call_function" and not is_voyager_op(node.target):
            raise ValueError(
                f"transform: {node.target} is not in Voyager's op set "
                "(core ATen + kept ops)"
            )
    graph.lint()
    model.recompile()
