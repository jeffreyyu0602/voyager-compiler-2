import logging
import operator
import weakref
from typing import Dict, List, Optional, Set, Tuple

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.codegen.node_info import (
    AXES_ARG_INDEX_MAP,
    QUANTIZE_FAMILY_OPS,
    is_depthwise_conv,
    is_fully_connected,
    is_nop,
    is_reshape_op,
    quant_param_arg_nodes,
    set_gemm_layout,
    last_two_swapped,
    swaps_last_two_dims,
)
from voyager_compiler.codegen.transform.rewrites import deduplicate_nodes
from voyager_compiler.export_utils import (
    create_getattr_from_value,
    derived_producer,
)
from voyager_compiler.ops import is_conv2d, is_linear, is_matmul
from voyager_compiler.ops.layout import (
    GEMM_WEIGHT_LAYOUTS,
    NCHW_TO_NHWC,
    NHWC_OP_VARIANTS,
    NHWC_TO_NCHW,
    OIHW_TO_HWIO,
)
from voyager_compiler.shape_prop import (
    fetch_attr,
    get_arg_value,
    propagate_shape,
    state_buffers,
)

logger = logging.getLogger(__name__)

__all__ = [
    "eliminate_reshape_with_no_effect",
    "normalize_conv2d_layout",
    "normalize_gemm_weight_layout",
]


def extract_conv2d_graph(
    model: GraphModule, start: Node, visited: Set[Node]
) -> List[Node]:
    """
    Depth-first worklist traversal over both consumers (users) and
    producers (input nodes), restricted to reshape/elementwise/transpose
    /indexing/quantization ops that are considered fusable.
    """

    # ``slice`` / ``cat`` are what L2 tiling emits when it splits a conv along
    # the reduction dim and concatenates the partial outputs.  Both preserve
    # rank and carry an int ``dim`` at args[1], so their layout can be remapped
    # (see ``_rewrite_node_args_for_layout``).  ``stack`` (adds a dim),
    # ``select`` (drops a dim) and ``index`` (args[1] is not a dim) must stay
    # out of the island.
    ALLOW_LIST_OPS = {
        torch.ops.aten.constant_pad_nd.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.cat.default,
        torch.ops.quantized_ops.quantize_mx.default,
        torch.ops.aten.conv2d.default,
        torch.ops.quantized_ops.conv2d_mx.default,
    }

    def should_traverse(node: Node) -> bool:
        # Only include reshape if the input is a 4D tensor
        if is_reshape_op(node):
            return len(node.shape) == 4

        if node.target == operator.getitem:
            src = node.args[0]
            return src.target == torch.ops.quantized_ops.quantize_mx.default

        return (
            node.target in NHWC_OP_VARIANTS
            or node.target in ALLOW_LIST_OPS
            or is_elementwise_op(node)
        )

    stack = [start]
    nodes_in_graph = set()

    while stack:
        node = stack.pop()

        if node in visited:
            continue

        visited.add(node)
        nodes_in_graph.add(node)

        adjacent_nodes = list(node.users) + list(node.all_input_nodes)

        for n in adjacent_nodes:
            if n not in visited and should_traverse(n):
                stack.append(n)

    node_to_idx = {n: i for i, n in enumerate(model.graph.nodes)}
    return sorted(nodes_in_graph, key=lambda n: node_to_idx[n])


def remap_pad_after_permute(
    pad: Tuple[int, ...], dims: Tuple[int, ...], ndim: int
) -> Tuple[int, ...]:
    """
    Remap padding after permuting a tensor.

    Args:
        pad: Original pad tuple as in F.pad (starts from last dim).
        dims: Permutation dimensions.
        ndim: Number of dimensions in the original tensor.

    Returns:
        Tuple[int, ...]: New pad tuple corresponding to permuted tensor.
    """
    # number of padded dimensions
    k = len(pad) // 2
    assert k <= ndim, "Pad dimensions exceed tensor dimensions"

    # original padded dims (from last to first)
    original_padded_dims = list(range(ndim - k, ndim))

    dim_to_new_index = {d: dims.index(d) for d in range(ndim)}

    new_pad_pairs = {i: (0, 0) for i in range(ndim)}

    # Assign padding for dimensions that were originally padded
    for i, orig_dim in enumerate(reversed(original_padded_dims)):
        left = pad[2 * i]
        right = pad[2 * i + 1]
        new_pad_pairs[dim_to_new_index[orig_dim]] = (left, right)

    # Collect pads in reverse order (last-first)
    new_pad = []
    for i in sorted(new_pad_pairs.keys(), reverse=True):
        new_pad.extend(new_pad_pairs[i])

    return tuple(new_pad)


def _reads_as_data(reader: Node, node: Node) -> bool:
    """Whether ``reader``, an op of the quantize family, takes ``node`` as the
    tensor it re-encodes rather than as a scale or zero point."""
    return reader.target in QUANTIZE_FAMILY_OPS and reader.args[0] is node


def _conv_weighted_by(node: Node) -> Optional[Node]:
    """Which conv takes ``node``'s value as its weight or weight scale through
    the quantize-family ops that re-encode it (and the ``getitem`` picking a
    result of one)?  ``None`` when the value reaches no conv's weight that
    way."""
    stack = [node]
    while stack:
        value = stack.pop()
        for user in value.users:
            if is_conv2d(user) and value in (
                get_arg_value(user, 1, "weight"),
                user.kwargs.get("weight_scale"),
            ):
                return user
            if _reads_as_data(user, value) or (
                user.target is operator.getitem
                and user.args[0].target in QUANTIZE_FAMILY_OPS
            ):
                stack.append(user)
    return None


def _permute_inputs(
    node: Node, model: GraphModule, nhwc_nodes: List[Node]
) -> Optional[Node]:
    """Bring one input of the NHWC group into that layout, and return the node
    whose value it left stale for the caller to restamp.

    A conv's weight (or weight scale), read directly or through the quantize
    ops that re-encode it, and a 4-D constant an aten op reads or a quantize
    re-encodes for a conv's activation are relaid once, into a buffer of
    their own, and a 4-D activation goes through a permute.  An operand the
    group's elementwise ops broadcast onto its activations (a per-channel
    scale ``[C, 1, 1]``, a spatial mask ``[1, 1, H, W]``) is ranked up to
    4-D first, and a constant one is relaid once too."""
    graph = model.graph

    # Case A: Input is a weight (Parameter) or weight scale, read by the
    # conv or by the quantize ops that re-encode it for the conv.
    conv = None
    if node.op == "get_attr":
        conv = next((n for n in node.users if is_conv2d(n)), None)
        if conv is None:
            conv = _conv_weighted_by(node)
        elif node not in [
            get_arg_value(conv, 1, "weight"),
            conv.kwargs.get("weight_scale"),
        ]:
            return None
    if conv is not None:
        if is_depthwise_conv(conv):
            return None

        # A buffer of its own: the weight is the model's, which the other
        # programs of a set read in its own layout.
        logger.debug(f"Relaying {conv} parameter: {node}")
        with graph.inserting_after(node):
            relaid = create_getattr_from_value(
                model,
                graph,
                node.name + "_hwio",
                relaid_tensor(node.value, node.shape, OIHW_TO_HWIO),
                derived_producer(node, relaid_tensor, node.shape, OIHW_TO_HWIO),
            )
        relaid.meta["dtype"] = node.meta.get("dtype")
        relaid.meta["dims"] = OIHW_TO_HWIO
        for reader in list(node.users):
            if reader in nhwc_nodes and (
                is_conv2d(reader) or _reads_as_data(reader, node)
            ):
                reader.replace_input_with(node, relaid)
        return relaid

    # Case B: an activation flowing into the group from outside, or a
    # broadcast operand of its aten elementwise ops (a quantize's scales
    # follow its axis argument instead)
    readers = [u for u in node.users if u in nhwc_nodes]
    rank = len(node.shape)
    broadcast = (
        0 < rank <= 4
        and node.value.numel() > 1
        and all(
            is_elementwise_op(u) and u.target.namespace == "aten"
            for u in readers
        )
    )
    constant = node.op == "get_attr" and node.target not in state_buffers(model)
    # A 4-D constant read as an activation (a causal conv's zero left
    # context, joined by a ``cat``, or re-encoded by the quantize ahead of
    # it) is relaid like one; a quantize's scales follow its axis argument
    # instead.
    activation = rank == 4 and (
        not constant
        or all(
            u.target.namespace == "aten" or _reads_as_data(u, node)
            for u in readers
        )
    )
    if not broadcast and not activation:
        return None

    full = (1,) * (4 - rank) + tuple(node.shape)
    logger.debug(f"Relaying {node} {full} with dims {NCHW_TO_NHWC}")
    with graph.inserting_after(node):
        if constant:
            relaid = create_getattr_from_value(
                model,
                graph,
                node.name + "_nhwc",
                relaid_tensor(node.value, full, NCHW_TO_NHWC),
                derived_producer(node, relaid_tensor, full, NCHW_TO_NHWC),
            )
        else:
            view = node
            if rank < 4:
                view = graph.call_function(
                    torch.ops.aten.reshape.default, (node, full)
                )
                view.meta["dtype"] = node.meta.get("dtype")
                propagate_shape(view, model)
            relaid = graph.call_function(
                torch.ops.aten.permute.default, (view, NCHW_TO_NHWC)
            )
            relaid.meta["dtype"] = node.meta.get("dtype")

    relaid.meta["dims"] = NCHW_TO_NHWC
    for user in readers:
        user.replace_input_with(node, relaid)
    return relaid


def _rewrite_node_args_for_layout(node: Node) -> None:
    input_dims = node.all_input_nodes[0].meta.get("dims")
    node.meta["dims"] = input_dims

    args = tuple(node.args)

    if node.target == torch.ops.aten.constant_pad_nd.default:
        pad = remap_pad_after_permute(args[1], input_dims, node.value.ndim)
        node.update_arg(1, pad)

    if node.target in (torch.ops.aten.slice.Tensor, torch.ops.aten.cat.default):
        dim = get_arg_value(node, 1, "dim", 0)
        if dim < 0:
            dim = dim + len(input_dims)
        node.update_arg(1, input_dims.index(dim))

    if is_reshape_op(node):
        # Both sides of the permute are relaid: result dim ``i`` now holds
        # the original result's dim ``input_dims[i]``, which the permute
        # took from a source dim now at ``input_dims.index`` of it.
        dims = [d + max(input_dims) + 1 if d < 0 else d for d in args[1]]
        dims = tuple(input_dims.index(dims[d]) for d in input_dims)
        node.update_arg(1, dims)

    idx = AXES_ARG_INDEX_MAP.get(node.target)
    if idx is not None and idx < len(args) and args[idx] is not None:
        axes = [a + len(input_dims) if a < 0 else a for a in args[idx]]
        axes = tuple(input_dims.index(a) for a in axes)
        node.update_arg(idx, axes)

    if node.target in NHWC_OP_VARIANTS:
        node.target = NHWC_OP_VARIANTS[node.target]
    elif is_conv2d(node):
        # aten.conv2d takes no layout, so it runs as its quantized_ops twin.
        if node.target is torch.ops.aten.conv2d.default:
            node.target = torch.ops.quantized_ops.conv2d.default
        node.kwargs = {**node.kwargs, "layout": "nhwc"}


def normalize_conv2d_layout(model: GraphModule):
    graph = model.graph
    visited: Set[Node] = set()
    touched: Set[Node] = set()

    for node in list(graph.nodes):
        if node in visited or (
            node.target not in NHWC_OP_VARIANTS and not is_conv2d(node)
        ):
            continue

        # The connected group of nodes that can share the NHWC layout
        nhwc_nodes = extract_conv2d_graph(model, node, visited)
        touched.update(nhwc_nodes)

        for n in nhwc_nodes:
            for input_node in list(n.all_input_nodes):
                if input_node in nhwc_nodes or "dims" in input_node.meta:
                    continue

                stale = _permute_inputs(input_node, model, nhwc_nodes)
                if stale is not None:
                    touched.add(stale)

            for user in list(n.users.keys()):
                if user in nhwc_nodes or "dims" in user.meta:
                    continue

                logger.debug(
                    f"Insert permute before {user} with dims (0, 3, 1, 2)"
                )
                with graph.inserting_before(user):
                    permute_node = graph.call_function(
                        torch.ops.aten.permute.default, (n, NHWC_TO_NCHW)
                    )
                permute_node.meta["dtype"] = n.meta.get("dtype")
                user.replace_input_with(n, permute_node)
                touched.add(permute_node)

            _rewrite_node_args_for_layout(n)

    # Restamp what moved, in graph (topological) order
    for node in graph.nodes:
        if node in touched:
            propagate_shape(node, model)

    graph.lint()
    model.recompile()
    eliminate_reshape_with_no_effect(model)
    return model


def eliminate_reshape_with_no_effect(model: GraphModule):
    """Replace each run of reshapes and permutes that leaves every element
    where it was by one ``reshape``.  A run is replayed on a tensor of
    element indices.

    Args:
        model: The graph, its values propagated; rewritten in place.

    Returns:
        ``model``.
    """
    deleted_nodes = set()
    for node in list(model.graph.nodes):
        if not is_reshape_op(node) or node in deleted_nodes:
            continue

        curr_node = node
        input_node = node.all_input_nodes[0]

        group = []
        while len(curr_node.users) == 1 and (
            is_reshape_op(curr_node) or is_nop(curr_node)
        ):
            group.append(curr_node)
            curr_node = next(iter(curr_node.users))

        val = input_node.value
        orig_x = torch.arange(val.numel(), dtype=torch.int32)

        x = orig_x.reshape(val.shape)

        last_valid_idx = -1

        for i, gn in enumerate(group):
            args = torch.fx.graph.map_arg(gn.args, lambda n: x)
            x = gn.target(*args, **gn.kwargs)

            if torch.equal(x.reshape(-1), orig_x):
                last_valid_idx = i

        del group[last_valid_idx + 1 :]

        if len(group) <= 1:
            continue

        logger.debug(f"Eliminating reshape group: {[n.name for n in group]}")

        output_shape = group[-1].value.shape

        with model.graph.inserting_before(node):
            reshape_node = model.graph.call_function(
                torch.ops.aten.reshape.default,
                (input_node, output_shape),
            )

        propagate_shape(reshape_node)
        reshape_node.meta["dtype"] = group[-1].meta.get("dtype")

        group[-1].replace_all_uses_with(reshape_node)

        for n in reversed(group):
            model.graph.erase_node(n)
            deleted_nodes.add(n)

    model.graph.lint()
    model.graph.eliminate_dead_code()
    model.recompile()
    return model


ALLOWED_UPSTREAM_OPS: Set[any] = {
    torch.ops.aten.select.int,
    torch.ops.aten.constant_pad_nd.default,
    torch.ops.quantized_ops.dequantize.default,
    torch.ops.quantized_ops.quantize.default,
    torch.ops.quantized_ops.quantize_mx.default,
}


def find_upstream_transpose_or_param(
    node: torch.fx.Node,
) -> Optional[List[torch.fx.Node]]:
    """Walk upstream from a transpose, along its single data operand, to
    another transpose or a constant param.  Returns the linear chain
    ``[node, ..., anchor]`` (nearest ``node`` first), or ``None``.

    A relayout op's non-data inputs are quantization tables
    (``quant_param_arg_nodes``) and are excluded; a node left with more than
    one input is a merge, not a relayout, so the walk stops -- keeping the
    result the single chain the eliminators consume."""
    if not swaps_last_two_dims(node):
        return None

    chain = [node]
    curr = node.args[0]
    while isinstance(curr, Node):
        if swaps_last_two_dims(curr) or curr.op == "get_attr":
            return chain + [curr]

        if not (curr.target in ALLOWED_UPSTREAM_OPS or is_nop(curr)):
            return None

        data_inputs = [
            i
            for i in curr.all_input_nodes
            if i not in quant_param_arg_nodes(curr)
        ]
        if len(data_inputs) != 1:
            return None

        chain.append(curr)
        curr = data_inputs[0]

    return None


def _transpose_op(arg: Node, model: GraphModule) -> Node:
    """``arg`` read through a ``transpose(-2, -1)`` inserted after it, which
    a GEMM reading it fuses into its load."""
    with model.graph.inserting_after(arg):
        transposed = model.graph.call_function(
            torch.ops.aten.permute.default,
            (arg, last_two_swapped(arg.value.ndim)),
        )
    transposed.meta["dtype"] = arg.meta.get("dtype")
    propagate_shape(transposed, model)
    return transposed


def _read_transposed(arg: Node, model: GraphModule) -> Node:
    """``arg`` transposed without a copy: a transpose of the last two dims is
    undone, anything else goes through a transpose op."""
    if swaps_last_two_dims(arg):
        return arg.args[0]
    return _transpose_op(arg, model)


def _insert_transposed_input(arg: Node, model: GraphModule):
    """``arg`` transposed: a transpose of the last two dims is undone, a
    constant is transposed once, into a buffer of its own, and a computed
    tensor, or a buffer the graph writes (a KV cache, whose transposed copy
    would go stale), goes through a transpose op.  A linear's weight never
    comes here (``_process_linear_node``)."""
    if (
        swaps_last_two_dims(arg)
        or arg.op != "get_attr"
        or arg.target in state_buffers(model)
    ):
        return _read_transposed(arg, model)
    value = fetch_attr(model, arg.target)
    with model.graph.inserting_after(arg):
        # A view of the constant, unless it shares a larger storage, which
        # saving the view would write out whole.
        transposed = create_getattr_from_value(
            model,
            model.graph,
            arg.name + "_T",
            value.mT,
            derived_producer(
                arg,
                torch.ops.aten.permute.default,
                last_two_swapped(value.ndim),
            ),
            copy=value.untyped_storage().nbytes() != value.nbytes,
        )
    transposed.meta["dtype"] = arg.meta.get("dtype")
    propagate_shape(transposed, model)
    return transposed


def _remap_dim_args_after_transpose(node: Node) -> None:
    """Restate a node's dim-referencing arg after a cancelling
    ``transpose(-2, -1)`` around it is removed: a quantize's blocked ``axes``
    through the inverse permutation, or a ``pad``'s pairs by swapping the last
    two dims (pad is last-dim-first, so a last-dim-only pad grows a zero pair
    for the second-last first)."""
    if (index := AXES_ARG_INDEX_MAP.get(node.target)) is not None:
        rank = len(node.shape)
        swap = {rank - 2: rank - 1, rank - 1: rank - 2}
        axes = (a % rank for a in node.args[index])
        node.update_arg(index, tuple(swap.get(a, a) for a in axes))
    elif node.target is torch.ops.aten.constant_pad_nd.default:
        pad = list(get_arg_value(node, 1, "pad"))
        while len(pad) < 4:
            pad.append(0)
        pad[0:2], pad[2:4] = pad[2:4], pad[0:2]
        node.update_arg(1, tuple(pad))


def eliminate_canceling_transposes(
    model: GraphModule,
    chain: List[Node],
    transposed_nodes: Dict[Node, Node],
) -> bool:
    """
    Optimizes a chain like [select_3, select_2, quantize_default_1, transpose_3]
    when there's a matching matmul-side transpose (user of chain[0]).

    Steps:
      1. Check if the two transposes cancel (considering selects).
      2. If yes, detach intermediate nodes and remove the redundant transpose.

    Returns:
        bool: True if optimization was applied, else False.
    """
    graph = model.graph

    up_t = chain[0]
    down_t = chain[-1]
    if not swaps_last_two_dims(up_t):
        return False

    # Ensure selects are on first dimension only
    selects = [n for n in chain if n.target == torch.ops.aten.select.int]
    rank = len(up_t.shape)
    if rank < len(selects) + 2 or any(n.args[1] != 0 for n in selects):
        return False

    # We don't need to duplicate the upstream transpose node
    chain = _duplicate_shared_nodes(graph, chain[1:])

    # Rewrite graph to remove cancelling transposes
    for n in chain:
        for arg in n.all_input_nodes:
            if arg == up_t:
                n.replace_input_with(up_t, up_t.args[0])
                continue
            if arg in chain or arg.value.ndim < 2:
                continue
            if arg not in transposed_nodes:
                transposed_nodes[arg] = _insert_transposed_input(arg, model)
            n.replace_input_with(arg, transposed_nodes[arg])
        _remap_dim_args_after_transpose(n)
        propagate_shape(n, model)

    down_t.replace_all_uses_with(down_t.args[0])
    graph.erase_node(down_t)

    if not up_t.users:
        graph.erase_node(up_t)

    logger.info(f"Eliminated redundant transposes: {up_t} and {down_t}")

    return True


def fold_transpose_into_constant(
    model: GraphModule,
    chain: List[Node],
    transposed_nodes: Dict[Node, Node],
) -> bool:
    graph = model.graph

    attr_node = chain[0]
    down_t = chain[-1]
    if attr_node.op != "get_attr" or attr_node.target in state_buffers(model):
        return False

    # Ensure selects are on first dimension only
    selects = [n for n in chain if n.target == torch.ops.aten.select.int]
    rank = len(attr_node.shape)
    if rank < len(selects) + 2 or any(n.args[1] != 0 for n in selects):
        return False

    # We don't need to duplicate the transpose node
    chain = _duplicate_shared_nodes(model.graph, chain[1:])

    for n in chain:
        for arg in n.all_input_nodes:
            if arg in chain or arg.value.ndim < 2:
                continue
            if arg not in transposed_nodes:
                transposed_nodes[arg] = _insert_transposed_input(arg, model)
            n.replace_input_with(arg, transposed_nodes[arg])
        _remap_dim_args_after_transpose(n)
        propagate_shape(n, model)

    down_t.replace_all_uses_with(down_t.args[0])
    graph.erase_node(down_t)

    if not attr_node.users:
        graph.erase_node(attr_node)

    logger.info(f"Folded {down_t} into constant: {attr_node}")

    return True


def _duplicate_shared_nodes(
    graph: torch.fx.Graph, nodes: List[Node]
) -> List[Node]:
    """
    Ensures that nodes in the given list are independent by duplicating any
    node that has multiple users.

    This function processes the given list of nodes in topological order,
    identifying any node with multiple users. If such a node exists, it is
    duplicated so that all nodes in the list can be grouped together without
    affecting other nodes in the DAG.

    Args:
        graph (torch.fx.Graph): The FX graph being processed.
        nodes (List[Node]): A list of nodes to check for shared usage.

    Returns:
        List[Node]: A new list where shared nodes have been duplicated.
    """
    nodes_order = {node: idx for idx, node in enumerate(graph.nodes)}
    nodes = sorted(nodes, key=lambda n: nodes_order[n])

    for i in reversed(range(len(nodes) - 1)):
        node, next_node = nodes[i], nodes[i + 1]

        if len(node.users) == 1:
            continue

        with graph.inserting_before(next_node):
            new_node = graph.node_copy(node, lambda n: n)
        propagate_shape(new_node)

        next_node.replace_input_with(node, new_node)
        nodes[i] = new_node

    return nodes


def _insert_transpose_op(
    model: GraphModule, node: Node, user: Node, transposed_nodes: dict
) -> Optional[List[Node]]:
    """Inserts a transpose operation before the user node.

    A ``dequantize`` on the way in decodes element by element, so it is the same
    tensor either side of it -- but the transpose goes *above* it, because a
    decode the GEMM reads through is one it folds into its own fetch, where one
    it reads from is an op with a buffer of its own.  Its scale and zero point
    turn with it, and the axes it blocks along are restated.
    """
    # The legacy path splits the heads before the decode, so the GEMM's operand
    # arrives through a chain of ``select``s on the leading dims.
    chain = [node]
    while chain[-1].target == torch.ops.aten.select.int:
        chain.append(chain[-1].args[0])

    dq = chain[-1]
    selects = [n for n in chain if n.target == torch.ops.aten.select.int]
    if dq.target != torch.ops.quantized_ops.dequantize.default or any(
        n.args[1] != 0 for n in selects
    ):
        dq = None
    else:
        # Every head shares the decode, so give this GEMM one of its own to
        # turn; once all of them are turned the copies are identical again and
        # ``deduplicate_nodes`` folds them back.
        chain = _duplicate_shared_nodes(model.graph, chain)
        dq = chain[0]

    # Transpose what the decode reads, or what the GEMM reads if there is none.
    src, consumer = (dq.args[0], dq) if dq is not None else (node, user)

    with model.graph.inserting_before(consumer):
        new_node = model.graph.call_function(
            torch.ops.aten.permute.default,
            (src, last_two_swapped(src.value.ndim)),
        )

    new_node.meta["dtype"] = src.meta.get("dtype")
    propagate_shape(new_node, model)
    consumer.replace_input_with(src, new_node)

    if dq is not None:
        for arg in list(dq.all_input_nodes):
            if arg is new_node or arg.value.ndim < 2:
                continue
            if arg not in transposed_nodes:
                transposed_nodes[arg] = _insert_transposed_input(arg, model)
            dq.replace_input_with(arg, transposed_nodes[arg])
        _remap_dim_args_after_transpose(dq)
        # The decode -- and every select over it -- now hands on a transposed
        # tensor, which is the one the GEMM wanted.
        for n in chain:
            propagate_shape(n, model)

    path = find_upstream_transpose_or_param(new_node)
    if path is None or len(path) < 2:
        return

    node_order = {n: i for i, n in enumerate(model.graph.nodes)}
    path = sorted(path, key=lambda n: node_order[n])

    eliminate_canceling_transposes(model, path, transposed_nodes)
    fold_transpose_into_constant(model, path, transposed_nodes)


def _node_layout(node: Node, gemm_weight: str, gemv_weight: str) -> str:
    """The target weight layout of ``node``'s class: matrix-vector
    (fully-connected / batch-1) nodes follow ``gemv_weight``, matrix-matrix
    nodes ``gemm_weight``."""
    return gemv_weight if is_fully_connected(node) else gemm_weight


def _process_linear_node(model: GraphModule, node: Node) -> None:
    """Point a linear at its weight transposed, read through a transpose that
    fuses into the weight's load, and state the CK read in its ``layout``.
    The weight's scales turn with it.  The caller decides which nodes to
    flip."""
    logger.info(f"Transposing weight for linear node {node.name}")

    weight_node = node.args[1]
    transposed = _read_transposed(weight_node, model)
    node.replace_input_with(weight_node, transposed)

    if (scale_node := node.kwargs.get("weight_scale")) is not None:
        node.replace_input_with(scale_node, _read_transposed(scale_node, model))

    # Mark mx / spmm_csr users as consuming a CK-stored weight.
    for user in list(transposed.users):
        if user.target == torch.ops.quantized_ops.linear_mx.default:
            set_gemm_layout(user, weight="ck")
        elif user.target == torch.ops.quantized_ops.spmm_csr.default:
            user.kwargs = {**user.kwargs, "weight_layout": "ck"}

    if node.target == torch.ops.aten.linear.default:
        node.target = torch.ops.quantized_ops.linear.default
    # A linear typed with an ``out_dtype`` is the twin already.
    if node.target == torch.ops.quantized_ops.linear.default:
        set_gemm_layout(node, weight="ck")


# The ``[in, out]`` copy ``_store_ck`` made of each ``[out, in]`` weight
# tensor, by the source's ``id`` with a reference to it that tells a reused
# ``id`` apart, so every program of a model storing one tensor stores one
# copy.
_CK_COPIES: Dict[int, Tuple[weakref.ref, torch.Tensor]] = {}


def _store_ck(model: GraphModule, node: Node) -> None:
    """Store constant ``node`` -- a linear's ``[out, in]`` weight or its block
    scales -- ``[in, out]``, and read it back through a transpose, so every
    user still sees ``[out, in]``.  The transposed tensor is made once per
    source tensor (``_CK_COPIES``) and registered as it is, so the programs
    of one model hold one object."""
    value = fetch_attr(model, node.target)
    source, transposed = _CK_COPIES.get(id(value), (None, None))
    if source is None or source() is not value:
        transposed = value.detach().mT.contiguous()
        # The entry goes with its source.
        forget = lambda _, key=id(value): _CK_COPIES.pop(key, None)
        _CK_COPIES[id(value)] = (weakref.ref(value, forget), transposed)
    with model.graph.inserting_after(node):
        stored = create_getattr_from_value(
            model,
            model.graph,
            node.target + "_ck",
            transposed,
            derived_producer(
                node,
                torch.ops.aten.permute.default,
                last_two_swapped(value.ndim),
            ),
            copy=False,
        )
    stored.meta["dtype"] = node.meta.get("dtype")
    propagate_shape(stored, model)
    read = _transpose_op(stored, model)
    node.replace_all_uses_with(read)
    model.graph.erase_node(node)


def _process_matmul_node(
    model: GraphModule, node: Node, transposed_nodes: dict
) -> None:
    """Flip a matmul's CK-native right operand storage to KC and state that
    in its ``layout``.  The caller decides which nodes to flip."""
    logger.info(f"Transposing weight for matmul node {node.name}")

    weight_node = node.args[1]
    _insert_transpose_op(model, weight_node, node, transposed_nodes)

    if (scale_node := node.kwargs.get("weight_scale")) is not None:
        _insert_transpose_op(model, scale_node, node, transposed_nodes)

    if node.target == torch.ops.aten.matmul.default:
        node.target = torch.ops.quantized_ops.matmul.default
    set_gemm_layout(node, weight="kc")


def normalize_gemm_weight_layout(
    model: GraphModule,
    gemm_weight: str,
    gemv_weight: str,
    weight_layout: str,
) -> GraphModule:
    """Store every linear weight as ``weight_layout`` says and read every
    GEMM right operand (weight) in one layout per operation class:
    matrix-matrix nodes ``gemm_weight``, matrix-vector (fully-connected /
    batch-1) nodes ``gemv_weight``; each is ``"kc"`` ([out, contraction])
    or ``"ck"`` ([contraction, out]).

    A linear's constant weight and its scales are stored once, as
    ``weight_layout`` (``_store_ck``); a linear reading the other layout
    reads it through a transpose that fuses into its load, never a copy of
    its own.  ``aten.linear`` is KC-native and ``aten.matmul`` CK-native, so
    exactly the nodes whose class reads the other layout are flipped, and
    say so in their ``layout`` argument: an aten op is retargeted to the
    ``quantized_ops`` GEMM of its name, which takes one.  A matmul's
    constant operand is not a model weight and still gets a transposed
    copy.  Eager execution stays correct in every configuration with no
    global patching.
    """
    assert gemm_weight in GEMM_WEIGHT_LAYOUTS, gemm_weight
    assert gemv_weight in GEMM_WEIGHT_LAYOUTS, gemv_weight
    assert weight_layout in GEMM_WEIGHT_LAYOUTS, weight_layout

    if weight_layout == "ck":
        written = state_buffers(model)
        # In graph order, so the stored copies are named the same each run.
        stored = {}
        for node in model.graph.nodes:
            if not is_linear(node):
                continue
            for operand in (node.args[1], node.kwargs.get("weight_scale")):
                if (
                    isinstance(operand, Node)
                    and operand.op == "get_attr"
                    and operand.target not in written
                ):
                    stored[operand] = None
        for node in stored:
            _store_ck(model, node)

    transposed_nodes = {}

    for node in list(model.graph.nodes):
        # A node is flipped exactly when its class's target layout differs
        # from the op's native one (linear: KC, matmul: CK).
        if is_linear(node):
            if _node_layout(node, gemm_weight, gemv_weight) == "ck":
                _process_linear_node(model, node)
        elif is_matmul(node):
            if _node_layout(node, gemm_weight, gemv_weight) == "kc":
                _process_matmul_node(model, node, transposed_nodes)

    deduplicate_nodes(model)

    model.graph.lint()
    model.recompile()
    return model


def relaid_tensor(t: torch.Tensor, shape, dims) -> torch.Tensor:
    """``t`` viewed at ``shape``, then permuted by ``dims``."""
    return t.reshape(shape).permute(dims)
