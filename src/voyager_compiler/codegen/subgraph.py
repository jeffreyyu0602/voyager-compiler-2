"""Moving code between FX graphs.

Outlining -- lift a run of nodes into a submodule and call it -- and its
inverse, splicing an exported ``GraphModule`` back into a parent graph in
place of a node.  Plus the naming rules both directions use.
"""

import operator
from typing import Dict, List, Optional

import torch
from torch.fx import Graph, GraphModule, Node
from transformers.utils.import_utils import is_torch_greater_or_equal

from voyager_compiler.codegen.aten_classifier import is_registered_op
from voyager_compiler.codegen.node_info import (
    NORM_OPS,
    kernel_inputs,
    swaps_last_two_dims,
)
from voyager_compiler.export_utils import create_getattr_from_value
from voyager_compiler.shape_prop import (
    fetch_attr,
    get_arg_value,
    propagate_shape,
)


def copy_graph_module(
    gm: GraphModule, remap: Optional[Dict[Node, Node]] = None
) -> GraphModule:
    """An independent-graph copy of ``gm`` (recursively for child
    GraphModules) that preserves each node's ``meta`` and ``.value`` and shares
    the constant params / buffers — WITHOUT recompiling ``forward``.

    The body stays runnable: ``node_copy`` preserves node names, so the shared
    (already-compiled) ``forward`` works on the copied graph — we skip only the
    *recompile*, which ``deepcopy`` and the ``.graph`` setter both force.  But a
    shared body *object* breaks per-site meta (e.g. scratchpad Segments stamped
    on its nodes), so each splice needs its own node objects; this gives them
    cheaply.

    ``object.__new__`` (not ``gm.__class__.__new__``) is required: fx's
    ``GraphModule.__new__`` mints a fresh ``forward``-less subclass each call,
    whereas we want to keep ``gm``'s class (which carries the compiled
    ``forward``).
    """
    if remap is None:
        remap = {}

    new = object.__new__(gm.__class__)
    new.__dict__ = dict(gm.__dict__)  # share params / buffers / forward code
    new._modules = {
        k: copy_graph_module(v, remap) if isinstance(v, GraphModule) else v
        for k, v in gm._modules.items()
    }
    new_graph = Graph()
    for n in gm.graph.nodes:
        c = new_graph.node_copy(n, lambda x: remap[x])
        remap[n] = c
        if (val := getattr(n, "value", None)) is not None:
            c.value, c.shape = val, getattr(n, "shape", None)
    new._graph = new_graph

    return new


# Stamped on a placeholder of an exported nest: the position, among the
# replaced node's inputs (``kernel_inputs``), of the operand it stands for.
# Set at export, before unused placeholders are erased, so a splice binds
# each remaining placeholder to its own operand.
KERNEL_INPUT = "kernel_input"


def placeholder_operands(replacement, source):
    """Which operand of ``source`` does each placeholder of ``replacement``
    stand for?  A placeholder stamped with ``KERNEL_INPUT`` stands for the
    operand at that position of ``source``'s inputs (``kernel_inputs``).  When
    none is stamped, the placeholders stand for the operands in order, and any
    placeholder past the last operand stands for ``None`` (an optional operand
    the call leaves out).

    Raises:
        ValueError: Only some placeholders are stamped, or one names a
            position ``source`` has no operand at.
    """
    placeholders = [n for n in replacement.graph.nodes if n.op == "placeholder"]
    operands = kernel_inputs(source)
    stamped = [p for p in placeholders if KERNEL_INPUT in p.meta]
    if not stamped:
        padded = operands + [None] * (len(placeholders) - len(operands))
        return dict(zip(placeholders, padded))
    if len(stamped) != len(placeholders):
        raise ValueError(
            f"{source.name}: only {len(stamped)} of the {len(placeholders)} "
            f"placeholders of its replacement name the operand they stand for"
        )
    bound = {}
    for placeholder in placeholders:
        position = placeholder.meta[KERNEL_INPUT]
        if position >= len(operands):
            raise ValueError(
                f"{source.name}: placeholder {placeholder.name} stands for "
                f"operand {position}, but the node has {len(operands)}"
            )
        bound[placeholder] = operands[position]
    return bound


def replace_node_with_graph_module(
    model: GraphModule,
    source: Node,
    replacement: GraphModule,
    value_remap=None,
    propagate: bool = True,
) -> List[Node]:
    """Copy ``replacement`` (an exported subgraph) into ``model`` just before
    ``source``, binding each placeholder to the operand of ``source`` it
    stands for (``placeholder_operands``); return the output value node(s).

    ``propagate`` re-runs ``propagate_shape`` on each copied node to recover its
    shape / value.  Pass ``False`` when ``replacement`` is already
    shape-propagated and its placeholder shapes match this site (e.g. a cached
    bufferized nest): the precomputed value is carried over instead, which
    avoids re-executing the whole tiled ``while_loop`` per splice and the
    O(N^2) ``named_modules`` rescans ``propagate_shape`` does each call.
    """
    graph = model.graph
    taken = _taken_names(model)
    if value_remap is None:
        value_remap = {}

    bound = placeholder_operands(replacement, source)
    output = None

    for n in list(replacement.graph.nodes):
        if n.op == "placeholder":
            value_remap[n] = bound[n]
            continue
        if n.op == "output":
            output = n.args[0]
            if len(output) == 1:
                source.replace_all_uses_with(value_remap[output[0]])
            else:
                for user in list(source.users):
                    assert user.target == operator.getitem
                    idx = user.args[1]
                    user.replace_all_uses_with(value_remap[output[idx]])
            continue
        with graph.inserting_before(source):
            if n.op == "get_attr":
                attr = fetch_attr(replacement, n.target)
                if isinstance(attr, GraphModule):
                    # cond / body subgraph of a while_loop: register an
                    # independent copy (shared body objects would collide when
                    # later passes stamp per-site meta on their nodes).
                    name = _fresh_name(n.target, taken)
                    setattr(model, name, copy_graph_module(attr))
                    value_remap[n] = graph.create_node("get_attr", name)
                else:
                    value_remap[n] = create_getattr_from_value(
                        model, graph, n.target, attr, n.meta.get("producer")
                    )
                    if "dtype" in n.meta:
                        # The same tensor keeps its logical dtype (a
                        # kernel's int1 mask table).
                        value_remap[n].meta["dtype"] = n.meta["dtype"]
            elif n.op == "call_module":
                # A fused compute submodule (the attention builders run
                # _fuse_passes, leaving top-level fused call_modules): register
                # an independent copy under a fresh name, like a body subgraph,
                # and retarget the copied call at it.
                sub = fetch_attr(replacement, n.target)
                name = _fresh_name(n.target, taken)
                setattr(model, name, copy_graph_module(sub))
                new = graph.node_copy(n, lambda x: value_remap[x])
                new.target = name
                value_remap[n] = new
            else:
                value_remap[n] = graph.node_copy(n, lambda n: value_remap[n])
            taken.add(value_remap[n].name)
            if propagate:
                propagate_shape(value_remap[n], model)

    return [value_remap[n] for n in output]


OP_PARAM_ARG_INDEX = {
    torch.ops.aten.conv2d.default: 1,
    torch.ops.aten.linear.default: 1,
    torch.ops.quantized_ops.conv2d.default: 1,
    torch.ops.quantized_ops.conv2d_mx.default: 1,
    torch.ops.quantized_ops.linear.default: 1,
    torch.ops.quantized_ops.linear_mx.default: 1,
    **dict.fromkeys(NORM_OPS, 2),
}


def _weight_position(node: Node) -> Optional[int]:
    """Which argument of ``node`` is the weight it is named after: of a conv, a
    linear, a norm, or a backend's own op that has one."""
    if is_registered_op(node.target):
        names = [a.name for a in node.target._schema.arguments]
        return names.index("weight") if "weight" in names else None
    return OP_PARAM_ARG_INDEX.get(node.target)


def get_unique_node_name(node: Node):
    """
    Generate a unique and meaningful name for the node based on its parameter.
    """
    if (pos := _weight_position(node)) is not None:
        # A norm without an affine has no weight to name it by.
        weight_node = get_arg_value(node, pos, "weight")
        # There are cases where weights are sliced, or read through the
        # transpose a weight's load fuses. Trace up to find the get_attr node
        # and use the parameter name
        while isinstance(weight_node, Node):
            if not (
                weight_node.target == torch.ops.aten.slice.Tensor
                or swaps_last_two_dims(weight_node)
            ):
                break
            weight_node = weight_node.args[0]

        if isinstance(weight_node, Node) and weight_node.op == "get_attr":
            name, is_weight, _ = weight_node.name.partition("_weight")
            # A backend's matmul also reads constants that are no module's.
            if is_weight or not is_registered_op(node.target):
                return name

    return node.name


def _taken_names(module: GraphModule) -> set:
    """Names a fresh node or submodule of ``module`` must avoid.

    These are its graph's node names plus its direct child module names. A
    fresh name never contains a dot, so deeper submodules cannot clash.
    """
    taken = {n.name for n in module.graph.nodes}
    taken.update(k for k, m in module._modules.items() if m is not None)
    return taken


def _fresh_name(prefix: str, taken: set) -> str:
    """Picks the first of ``prefix``, ``prefix_1``, ``prefix_2``, ... not taken.

    Dots in ``prefix`` become underscores first.

    Args:
        prefix: Base name, e.g. a node target.
        taken: Names already in use; updated with the result.

    Returns:
        The picked name.
    """
    prefix = prefix.replace(".", "_")
    name, i = prefix, 0
    while name in taken:
        i += 1
        name = f"{prefix}_{i}"
    taken.add(name)
    return name


def get_new_node_name_with_prefix(prefix: str):
    """
    Generate a new attribute name with a given prefix that is not already used
    in the module's graph.
    """

    def get_new_node_name(module: torch.nn.Module):
        return _fresh_name(prefix, _taken_names(module))

    return get_new_node_name


def rename_nodes_with_param_names(model: GraphModule):
    if not is_torch_greater_or_equal("2.5"):
        return
    graph = model.graph
    for node in list(graph.nodes):
        if _weight_position(node) is None:
            continue
        name = get_unique_node_name(node)
        if name != node.name:
            node.name = get_new_node_name_with_prefix(name)(model)
    graph.lint()
    model.recompile()
