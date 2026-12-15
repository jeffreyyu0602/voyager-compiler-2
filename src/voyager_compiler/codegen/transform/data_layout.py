"""The data-layout passes and the decision of how each constant is stored.

The passes state the layout each op reads: NHWC feature maps with HWIO conv
weights (``normalize_conv2d_layout``), each GEMM's weight in its class's
layout (``normalize_gemm_weight_layout``).  They rearrange no constant: an
op reading a constant in another form reads it through a view
(``constant_view``), and ``decide_stored_layouts`` then decides, from every
op reading it across the stages of a program, the one form each constant
is stored in.
"""

import logging
import operator
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.codegen.node_info import (
    AXES_ARG_INDEX_MAP,
    QUANTIZE_FAMILY_OPS,
    commutes_with_views,
    is_depthwise_conv,
    is_fully_connected,
    is_nop,
    is_per_tensor_qdq,
    is_reshape_op,
    quant_param_arg_nodes,
    set_gemm_layout,
    last_two_swapped,
    swaps_last_two_dims,
)
from voyager_compiler.codegen.shared_weights import StoredWeights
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
    "STORED_AS",
    "constant_view",
    "decide_stored_layouts",
    "eliminate_reshape_with_no_effect",
    "normalize_conv2d_layout",
    "normalize_gemm_weight_layout",
]

# The ``meta`` key of a view a layout pass reads a constant through: the
# name the constant takes stored in the view's form (``constant_view``).
STORED_AS = "stored_as"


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
        # The group holds 4-D tensors: a value of another rank (a conv's
        # bias, an operand broadcast onto a feature map's trailing dims)
        # stays outside it, and ``_permute_inputs`` relays it where a
        # group op reads it.
        value = getattr(node, "value", None)
        if isinstance(value, torch.Tensor) and value.ndim != 4:
            return False
        if is_reshape_op(node):
            return True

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


def _conv_weighted_by(node: Node, nhwc_nodes: Set[Node]) -> Optional[Node]:
    """Which conv takes ``node``'s value as its weight or weight scale:
    directly, through the quantize-family ops that re-encode it (and the
    ``getitem`` picking a result of one), or through the ops of the NHWC
    group (``nhwc_nodes``) that compute the weight from it (an elementwise
    op, a pad)?  ``None`` when the value reaches no conv's weight that
    way."""
    stack = [node]
    seen = {node}
    while stack:
        value = stack.pop()
        for user in value.users:
            if is_conv2d(user):
                if value in (
                    get_arg_value(user, 1, "weight"),
                    user.kwargs.get("weight_scale"),
                ):
                    return user
                continue
            carries = (
                _reads_as_data(user, value)
                or (
                    user.target is operator.getitem
                    and user.args[0].target in QUANTIZE_FAMILY_OPS
                )
                or (
                    user in nhwc_nodes
                    and user.target not in QUANTIZE_FAMILY_OPS
                )
            )
            if carries and user not in seen:
                seen.add(user)
                stack.append(user)
    return None


def _permute_inputs(
    node: Node, model: GraphModule, nhwc_nodes: Set[Node]
) -> Optional[Node]:
    """Bring one input of the NHWC group into that layout, and return the node
    whose value it left stale for the caller to restamp.

    A value a dense conv takes as its weight (or weight scale), directly or
    through the ops that re-encode it or compute the weight from it, is
    relaid OIHW to HWIO; a grouped conv's stays OIHW.  Any other 4-D value an
    aten op reads or a quantize re-encodes for a conv's activation is relaid
    NCHW to NHWC.  A constant is read through a view of it
    (``constant_view``), any other value through a permute.  An operand the
    group's elementwise ops broadcast onto its tensors (a per-channel scale
    ``[C, 1, 1]``, a spatial mask ``[1, 1, H, W]``) is ranked up to 4-D
    first."""
    graph = model.graph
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

    # A constant a conv reads directly but not as its weight (its bias)
    # keeps its form.
    direct_conv = next((n for n in node.users if is_conv2d(n)), None)
    if node.op == "get_attr" and direct_conv is not None:
        if node not in [
            get_arg_value(direct_conv, 1, "weight"),
            direct_conv.kwargs.get("weight_scale"),
        ]:
            return None
    conv = _conv_weighted_by(node, nhwc_nodes)
    if conv is not None:
        if is_depthwise_conv(conv) or not (rank == 4 or broadcast):
            return None
        dims, suffix = OIHW_TO_HWIO, "_hwio"
    else:
        # A 4-D constant read as an activation (a causal conv's zero left
        # context, joined by a ``cat``, or re-encoded by the quantize ahead
        # of it) is relaid like one; a quantize's scales follow its axis
        # argument instead.
        activation = rank == 4 and (
            not constant
            or all(
                u.target.namespace == "aten" or _reads_as_data(u, node)
                for u in readers
            )
        )
        if not broadcast and not activation:
            return None
        dims, suffix = NCHW_TO_NHWC, "_nhwc"

    full = (1,) * (4 - rank) + tuple(node.shape)
    logger.debug(f"Relaying {node} {full} with dims {dims}")
    if constant:
        relaid = constant_view(model, node, full, dims, node.name + suffix)
    else:
        # Each new node goes right after its own input, so the reshape
        # stands ahead of the permute that reads it.
        relaid = node
        steps = [(torch.ops.aten.permute.default, dims)]
        if rank < 4:
            steps.insert(0, (torch.ops.aten.reshape.default, full))
        for target, arg in steps:
            with graph.inserting_after(relaid):
                relaid = graph.call_function(target, (relaid, arg))
            relaid.meta["dtype"] = node.meta.get("dtype")
            propagate_shape(relaid, model)

    relaid.meta["dims"] = dims
    for user in readers:
        user.replace_input_with(node, relaid)
    return relaid


def _rewrite_node_args_for_layout(node: Node) -> None:
    # The node holds its tensor as its relaid inputs do; with none relaid
    # (a grouped conv's weight, computed in the group), its arguments stand.
    input_dims = next(
        (
            n.meta["dims"]
            for n in node.all_input_nodes
            if n.meta.get("dims") is not None
        ),
        None,
    )
    node.meta["dims"] = input_dims

    if node.target in NHWC_OP_VARIANTS:
        node.target = NHWC_OP_VARIANTS[node.target]
    elif is_conv2d(node):
        # aten.conv2d takes no layout, so it runs as its quantized_ops twin.
        if node.target is torch.ops.aten.conv2d.default:
            node.target = torch.ops.quantized_ops.conv2d.default
        node.kwargs = {**node.kwargs, "layout": "nhwc"}

    if input_dims is None:
        return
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
        group = set(nhwc_nodes)
        touched.update(nhwc_nodes)

        for n in nhwc_nodes:
            for input_node in list(n.all_input_nodes):
                if input_node in nhwc_nodes or "dims" in input_node.meta:
                    continue

                stale = _permute_inputs(input_node, model, group)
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


def _elementwise_operand(node: Node, rank: int) -> Optional[Node]:
    """Which operand does ``node`` compute each result element from, the
    operand's element at the same position alone, when it holds the
    run's tensor of rank ``rank``?  Its one operand of more than one
    element, when ``node`` is an ATen pointwise op (``commutes_with_views``)
    whose other operands each hold one element in at most ``rank`` dims, so
    they broadcast onto any layout of that tensor alike, or a per-tensor
    quantize or dequantize (``is_per_tensor_qdq``).  None for any other op,
    and for one whose other operands hold more than one element, which it
    reads by position."""
    if not isinstance(getattr(node, "value", None), torch.Tensor):
        return None
    if is_per_tensor_qdq(node):
        return node.args[0]
    if not commutes_with_views(node):
        return None
    operands = [n for n in node.all_input_nodes if n.value.numel() > 1]
    if len(operands) != 1 or any(
        n.value.ndim > rank
        for n in node.all_input_nodes
        if n is not operands[0]
    ):
        return None
    return operands[0]


def _run_from(node: Node, rank: int) -> List[Node]:
    """The run of ops that starts at ``node``, a ``permute``: each next op
    is the one reader of the op before it, and is a ``permute``, an op that
    moves no element (``is_nop``) or one computing each element from its
    operand's element alone (``_elementwise_operand``).  Only the run's last
    op may have other readers."""
    run = [node]
    while len(run[-1].users) == 1:
        reader = next(iter(run[-1].users))
        if not (
            is_reshape_op(reader)
            or is_nop(reader)
            or _elementwise_operand(reader, rank) is run[-1]
        ):
            break
        run.append(reader)
    return run


def eliminate_reshape_with_no_effect(model: GraphModule):
    """Replace each run of reshapes and permutes that leaves every element
    where it was by one ``reshape``, taking the elementwise ops on the run
    onto its input.

    A run starts at a ``permute`` (``_run_from``) and may pass through ops
    that compute each element from their operand's element alone
    (``_elementwise_operand``), which move no element.  Its other ops are
    replayed on a tensor of element indices, and the longest start of the
    run after which every index is where it was is replaced: its
    elementwise ops read the run's input in order, and a ``reshape`` to the
    shape the run ends at follows the last of them when the shapes differ.

    Args:
        model: The graph, its values propagated; rewritten in place.

    Returns:
        ``model``.
    """
    graph = model.graph
    deleted_nodes = set()
    for node in list(graph.nodes):
        if not is_reshape_op(node) or node in deleted_nodes:
            continue
        # A view of a constant asks for the constant stored in its form.
        if STORED_AS in node.meta:
            continue

        input_node = node.all_input_nodes[0]
        group = _run_from(node, input_node.value.ndim)
        if len(group) <= 1:
            continue

        orig_x = torch.arange(input_node.value.numel(), dtype=torch.int32)
        x = orig_x.reshape(input_node.value.shape)
        last_valid_idx = -1
        for i, gn in enumerate(group):
            if is_reshape_op(gn) or is_nop(gn):
                args = torch.fx.graph.map_arg(gn.args, lambda n: x)
                x = gn.target(*args, **gn.kwargs)
            if torch.equal(x.reshape(-1), orig_x):
                last_valid_idx = i
        del group[last_valid_idx + 1 :]

        if len(group) <= 1:
            continue

        logger.debug(f"Eliminating reshape group: {[n.name for n in group]}")

        last = group[-1]
        output_shape = last.value.shape
        readers = list(last.users)
        result = input_node
        moves = []
        for previous, gn in zip([input_node, *group], group):
            if is_reshape_op(gn) or is_nop(gn):
                moves.append(gn)
                continue
            gn.replace_input_with(previous, result)
            propagate_shape(gn, model)
            result = gn

        if result.value.shape != output_shape:
            # An input read before the run starts may be a placeholder,
            # which every op follows.
            anchor = (
                graph.inserting_before(node)
                if result is input_node
                else graph.inserting_after(result)
            )
            with anchor:
                reshape_node = graph.call_function(
                    torch.ops.aten.reshape.default, (result, output_shape)
                )
            propagate_shape(reshape_node)
            reshape_node.meta["dtype"] = last.meta.get("dtype")
            result = reshape_node

        for reader in readers:
            reader.replace_input_with(last, result)

        for n in reversed(moves):
            graph.erase_node(n)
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


# The keyword each reshape names its shape by.
RESHAPE_SHAPE_KEYWORD = {
    torch.ops.aten.reshape.default: "shape",
    torch.ops.aten.view.default: "size",
}

# The shape-only ops that name no dim and no size: each hands its input on
# element for element.
DIMLESS_NOPS = (
    torch.ops.aten.alias.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.lift_fresh_copy.default,
    torch.ops.aten._to_copy.default,
)


def _keeps_last_two_dims(node: Node) -> bool:
    """Does ``node``, an op that moves no element (``is_nop``), hand its
    input's last two dims on as its result's last two?  Such an op computes
    its result with those dims swapped from an input with them swapped, a
    reshape once its shape is restated (``_remap_dim_args_after_transpose``).

    A ``reshape`` or ``view`` does when the last two sizes are the same on
    both sides; a ``squeeze`` or ``unsqueeze`` when every dim it names is
    ahead of them; an op naming no dim and no size always.  False for an op
    that is no ``is_nop``, and for any other one naming dims or sizes
    (``as_strided``, a slice of the whole tensor, an ``expand`` to the same
    shape), whose restating is not built."""
    if not is_nop(node):
        return False
    source, result = node.args[0].value, node.value
    if node.target in RESHAPE_SHAPE_KEYWORD:
        return (
            source.ndim >= 2
            and result.ndim >= 2
            and source.shape[-2:] == result.shape[-2:]
        )
    dim = get_arg_value(node, 1, "dim")
    if node.target is torch.ops.aten.unsqueeze.default:
        return dim % result.ndim < result.ndim - 2
    if node.target is torch.ops.aten.squeeze.dim:
        return dim % source.ndim < source.ndim - 2
    if node.target is torch.ops.aten.squeeze.dims:
        return all(d % source.ndim < source.ndim - 2 for d in dim)
    return node.target in DIMLESS_NOPS


def _every_result_read_transposed(node: Node) -> bool:
    """Whether every result of ``node`` is read only through transposes.

    Each reader of ``node`` must be a result pick (``getitem``) whose own
    readers all swap the last two dims, so that turning ``node`` cancels
    all of them at once."""
    return all(
        pick.target is operator.getitem
        and pick.users
        and all(swaps_last_two_dims(reader) for reader in pick.users)
        for pick in node.users
    )


def find_upstream_transpose_or_param(
    node: torch.fx.Node,
) -> Optional[List[torch.fx.Node]]:
    """Walk upstream from a transpose, along its single data operand, to
    another transpose or a constant param.  Returns the linear chain
    ``[node, ..., anchor]`` (nearest ``node`` first), or ``None``.

    A relayout op's non-data inputs are quantization tables
    (``quant_param_arg_nodes``) and are excluded; a node left with more than
    one input is a merge, not a relayout, so the walk stops -- keeping the
    result the single chain ``cancel_transposes`` consumes.  The walk steps
    from a result pick (``getitem``) to the op with several results only
    when every one of its results is read only through a transpose
    (``_every_result_read_transposed``); it stops otherwise.  It steps
    through an op that moves no element (a reshape, a squeeze) only when
    the op keeps the last two dims (``_keeps_last_two_dims``): any other
    does not compute its result transposed from a transposed input."""
    if not swaps_last_two_dims(node):
        return None

    chain = [node]
    curr = node.args[0]
    while isinstance(curr, Node):
        if swaps_last_two_dims(curr) or curr.op == "get_attr":
            return chain + [curr]

        if curr.target is operator.getitem:
            if not _every_result_read_transposed(curr.args[0]):
                return None
            chain.append(curr)
            curr = curr.args[0]
            continue

        if not (
            curr.target in ALLOWED_UPSTREAM_OPS or _keeps_last_two_dims(curr)
        ):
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


def _is_constant(node: Node, model: GraphModule) -> bool:
    """Whether ``node`` reads a constant of ``model``: a ``get_attr`` of a
    buffer no program writes."""
    return node.op == "get_attr" and node.target not in state_buffers(model)


def _insert_transposed_input(arg: Node, model: GraphModule):
    """``arg`` transposed: a transpose of the last two dims is undone, a
    constant is read through a view asking for it stored transposed
    (``constant_view``), and a computed tensor, or a buffer the graph writes
    (a KV cache), goes through a transpose op.  A linear's weight never
    comes here (``_process_linear_node``)."""
    if swaps_last_two_dims(arg) or not _is_constant(arg, model):
        return _read_transposed(arg, model)
    rank = len(arg.shape)
    return constant_view(
        model, arg, arg.shape, last_two_swapped(rank), arg.name + "_T"
    )


def _restate_arg(node: Node, index: int, keyword: str, value) -> None:
    """Write ``value`` to the argument ``node`` passes at position ``index``
    or, when it passes fewer, as ``keyword``."""
    if len(node.args) > index:
        node.update_arg(index, value)
    else:
        node.update_kwarg(keyword, value)


def _remap_dim_args_after_transpose(node: Node) -> None:
    """Restate a node's dim-referencing arg after a cancelling
    ``transpose(-2, -1)`` around it is removed: a quantize's blocked ``axes``
    through the inverse permutation, a ``pad``'s pairs by swapping the last
    two dims (pad is last-dim-first, so a last-dim-only pad grows a zero pair
    for the second-last first), or a ``reshape`` or ``view``'s shape by
    swapping its last two sizes (it keeps the last two dims,
    ``_keeps_last_two_dims``)."""
    if (index := AXES_ARG_INDEX_MAP.get(node.target)) is not None:
        named = get_arg_value(node, index, "axes")
        # A per-tensor quantize names no axes.
        if named is None:
            return
        # The axes index the quantized input; a quantize with several
        # results records one shape per result, not the input's.
        rank = node.args[0].value.ndim
        swap = {rank - 2: rank - 1, rank - 1: rank - 2}
        axes = tuple(swap.get(a % rank, a % rank) for a in named)
        _restate_arg(node, index, "axes", axes)
    elif node.target is torch.ops.aten.constant_pad_nd.default:
        pad = list(get_arg_value(node, 1, "pad"))
        while len(pad) < 4:
            pad.append(0)
        pad[0:2], pad[2:4] = pad[2:4], pad[0:2]
        _restate_arg(node, 1, "pad", tuple(pad))
    elif (keyword := RESHAPE_SHAPE_KEYWORD.get(node.target)) is not None:
        shape = list(get_arg_value(node, 1, keyword))
        shape[-2:] = shape[-1], shape[-2]
        _restate_arg(node, 1, keyword, shape)


def _table_turned(table: Node, model: GraphModule) -> Node:
    """How does a quantize read its region-grid lookup table ``table``
    (``[*counts, k]``, one count per input axis, ``encode``) once its
    input has the last two dims swapped?  A grid leaving both of those axes
    whole serves their elements alike and is returned as it is; any other
    is read with those two counts swapped: a constant through a view
    (``constant_view``), a computed table through a ``permute``."""
    shape = table.shape
    if shape[-3] == shape[-2] == 1:
        return table
    rank = len(shape)
    dims = [*range(rank - 3), rank - 2, rank - 3, rank - 1]
    if _is_constant(table, model):
        name = table.name + "_regions_T"
        return constant_view(model, table, shape, dims, name)
    with model.graph.inserting_after(table):
        turned = model.graph.call_function(
            torch.ops.aten.permute.default, (table, dims)
        )
    turned.meta["dtype"] = table.meta.get("dtype")
    propagate_shape(turned, model)
    return turned


def _turn_node(
    node: Node,
    model: GraphModule,
    transposed_nodes: Dict[Node, Node],
    swapped_operands: Set[Node],
) -> None:
    """How must ``node`` read its operands to compute its result with the
    last two dims swapped?  Rewrites it so: every operand of rank 2 or more
    not in ``swapped_operands`` is read transposed, a lookup table as
    ``_table_turned`` reads it, and the dims ``node`` names are restated.

    Args:
        node: The node, rewritten in place.
        model: The graph holding it.
        transposed_nodes: Each operand already read transposed, mapped to
            its transposed form; extended with those this call adds.
        swapped_operands: Operands that already arrive swapped.
    """
    tables = quant_param_arg_nodes(node)
    for arg in node.all_input_nodes:
        if arg in swapped_operands or arg.value.ndim < 2:
            continue
        if arg in tables:
            node.replace_input_with(arg, _table_turned(arg, model))
            continue
        if arg not in transposed_nodes:
            transposed_nodes[arg] = _insert_transposed_input(arg, model)
        node.replace_input_with(arg, transposed_nodes[arg])
    _remap_dim_args_after_transpose(node)


def cancel_transposes(
    model: GraphModule,
    path: List[Node],
    transposed_nodes: Dict[Node, Node],
) -> None:
    """Cancel the transpose ending ``path`` against the anchor starting it.

    ``path`` is ``find_upstream_transpose_or_param``'s chain in graph order,
    ``[anchor, *ops, transpose]``.  The anchor is another transpose of the
    last two dims, or a constant, read through a view asking for it stored
    transposed (``constant_view``).  Each op between them is rewritten to
    compute its result transposed: it reads the anchor's input, its other
    operands of rank 2 or more read transposed, and the dims it names are
    restated; an op that another reader shares is first duplicated for the
    path.  When the path passes through a result pick (``getitem``), the
    op with several results turns once, for all its readers, and every
    transpose reading one of its results is removed.  Nothing changes when
    the anchor is a buffer the graph writes or another program of its set
    writes, or when a ``select`` on the path picks a dim other than the
    leading one.

    Args:
        model: The graph, rewritten in place.
        path: The chain from the anchor to the transpose, in graph order.
        transposed_nodes: Each operand already read transposed, mapped to
            its transposed form; extended with those this call adds.
    """
    anchor = path[0]
    if not (swaps_last_two_dims(anchor) or _is_constant(anchor, model)):
        return

    selects = [n for n in path if n.target == torch.ops.aten.select.int]
    rank = len(anchor.shape)
    if rank < len(selects) + 2 or any(
        get_arg_value(n, 1, "dim") != 0 for n in selects
    ):
        return

    graph = model.graph
    # A pick is read only through transposes, so the walk meets it just
    # below the transpose it started from, or not at all.
    if path[-2].target is operator.getitem:
        picks = list(path[-2].args[0].users)
        transposes = [reader for pick in picks for reader in pick.users]
        # The op with several results ends the list, so it is never
        # duplicated: every one of its readers turns with it.
        turned = _duplicate_shared_nodes(graph, path[1:-2])
    else:
        picks = []
        transposes = [path[-1]]
        turned = _duplicate_shared_nodes(graph, path[1:])

    swapped = set(turned)
    for n in turned:
        _turn_node(n, model, transposed_nodes, swapped)
        propagate_shape(n, model)

    for pick in picks:
        propagate_shape(pick, model)

    erased = set(transposes)
    for transpose in transposes:
        transpose.replace_all_uses_with(transpose.args[0])
        graph.erase_node(transpose)

    if not anchor.users:
        graph.erase_node(anchor)
        erased.add(anchor)

    # A turned node or pick now holds what its transposed form held, and
    # an erased node can no longer be read.
    stale = erased | set(turned) | set(picks)
    for operand, transposed in list(transposed_nodes.items()):
        if operand in stale or transposed in stale:
            del transposed_nodes[operand]

    logger.info(f"Cancelled {transposes} against {anchor}")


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
        get_arg_value(n, 1, "dim") != 0 for n in selects
    ):
        dq = None
    else:
        # Every head shares the decode, so give this GEMM one of its own to
        # turn; once all of them are turned the copies are identical again and
        # ``deduplicate_nodes`` folds them back.  The GEMM ends the list so
        # that the operand it reads is copied too when another op reads it.
        chain = _duplicate_shared_nodes(model.graph, [*chain, user])[:-1]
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
        _turn_node(dq, model, transposed_nodes, {new_node})
        # The decode -- and every select over it -- now hands on a transposed
        # tensor, which is the one the GEMM wanted.
        for n in chain:
            propagate_shape(n, model)

    path = find_upstream_transpose_or_param(new_node)
    if path is None or len(path) < 2:
        return

    node_order = {n: i for i, n in enumerate(model.graph.nodes)}
    path = sorted(path, key=lambda n: node_order[n])

    cancel_transposes(model, path, transposed_nodes)


def _node_layout(node: Node, gemm_weight: str, gemv_weight: str) -> str:
    """The target weight layout of ``node``'s class: matrix-vector
    (fully-connected / batch-1) nodes follow ``gemv_weight``, matrix-matrix
    nodes ``gemm_weight``."""
    return gemv_weight if is_fully_connected(node) else gemm_weight


def _linear_weight_transposed(operand: Node, model: GraphModule) -> Node:
    """A linear's weight or weight scale ``operand`` transposed: a constant
    through a view asking for it stored ``[in, out]`` (``constant_view``),
    anything else as ``_read_transposed`` reads it."""
    if swaps_last_two_dims(operand) or not _is_constant(operand, model):
        return _read_transposed(operand, model)
    rank = len(operand.shape)
    # A GEMM reads its weight through a transpose its load does, so it may
    # keep reading through this view.
    return constant_view(
        model,
        operand,
        operand.shape,
        last_two_swapped(rank),
        operand.target + "_ck",
        named_after_constant=False,
    )


def _process_linear_node(model: GraphModule, node: Node) -> None:
    """Point a linear at its weight transposed, and state the CK read in its
    ``layout``.  The weight's scales turn with it.  The caller decides which
    nodes to flip."""
    logger.info(f"Transposing weight for linear node {node.name}")

    weight_node = node.args[1]
    transposed = _linear_weight_transposed(weight_node, model)
    node.replace_input_with(weight_node, transposed)

    if (scale_node := node.kwargs.get("weight_scale")) is not None:
        node.replace_input_with(
            scale_node, _linear_weight_transposed(scale_node, model)
        )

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
) -> GraphModule:
    """Read every GEMM right operand (weight) in one layout per operation
    class: matrix-matrix nodes ``gemm_weight``, matrix-vector
    (fully-connected / batch-1) nodes ``gemv_weight``; each is ``"kc"``
    ([out, contraction]) or ``"ck"`` ([contraction, out]).

    ``aten.linear`` is KC-native and ``aten.matmul`` CK-native, so exactly
    the nodes whose class reads the other layout are flipped, and say so in
    their ``layout`` argument: an aten op is retargeted to the
    ``quantized_ops`` GEMM of its name, which takes one.  A flipped node
    reads a constant weight, or its scales, through a view asking for it
    stored flipped (``constant_view``); how it is stored is decided later,
    from all its readers (``decide_stored_layouts``).  Eager execution
    stays correct in every configuration with no global patching.
    """
    assert gemm_weight in GEMM_WEIGHT_LAYOUTS, gemm_weight
    assert gemv_weight in GEMM_WEIGHT_LAYOUTS, gemv_weight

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


# ---------------------------------------------------------------------------
# The stored layout of each constant
# ---------------------------------------------------------------------------


def constant_view(
    model: GraphModule,
    constant: Node,
    shape,
    dims,
    name: str,
    named_after_constant: bool = True,
) -> Node:
    """``constant`` read in another form, which ``decide_stored_layouts``
    later stores it in or leaves to the reader: a ``reshape`` to ``shape``
    when that differs from its own (a rank-up), then a ``permute`` by
    ``dims``, each marked ``STORED_AS`` ``name``, the name the constant
    stored in this form takes.

    Args:
        model: The graph module holding ``constant``.
        constant: A constant's ``get_attr``.
        shape: The shape it is regrouped to before the permute.
        dims: The permute's dims.
        name: The name of the constant stored in this form.
        named_after_constant: Name the view's nodes after ``name``
            (``<name>_reshape``, ``<name>_permute``), so they take no name
            from the graph's own reshapes and permutes; False gives them
            the names a ``permute`` op of the graph takes, for a view the
            reader may keep reading through.

    Returns:
        The ``permute``.
    """
    graph = model.graph
    view = constant
    steps = []
    if tuple(shape) != tuple(constant.shape):
        steps.append((torch.ops.aten.reshape.default, list(shape), "reshape"))
    steps.append((torch.ops.aten.permute.default, list(dims), "permute"))
    for target, arg, kind in steps:
        node_name = f"{name}_{kind}" if named_after_constant else None
        with graph.inserting_after(view):
            view = graph.create_node(
                "call_function", target, (view, arg), name=node_name
            )
        view.meta["dtype"] = constant.meta.get("dtype")
        view.meta[STORED_AS] = name
        propagate_shape(view, model)
    return view


class _Reader:
    """An op reading a constant of a graph, and how.

    Attributes:
        graph: The graph module.
        constant: The constant's ``get_attr``.
        view: The last view of a ``constant_view`` the op reads it through;
            None when it reads the constant as it is.
        form: The form the op reads: ``(shape, dims)`` of that view, None
            for the constant as it is.
        op: The reading op.
        kind: ``"gemv"`` or ``"gemm"`` for a matrix-vector or matrix-matrix
            GEMM reading the constant as its weight or the weight's scale,
            which transposes it in its load; None for any other op.
    """

    def __init__(self, graph, constant, view, op):
        self.graph = graph
        self.constant = constant
        self.view = view
        self.op = op
        self.form = None if view is None else _view_form(constant, view)
        operand = constant if view is None else view
        self.kind = None
        if (is_linear(op) or is_matmul(op)) and operand is not op.args[0]:
            weight = get_arg_value(op, 1, "weight")
            if operand is weight or op.kwargs.get("weight_scale") is operand:
                self.kind = "gemv" if is_fully_connected(op) else "gemm"


def _view_form(constant: Node, view: Node):
    """``(shape, dims)`` of the ``constant_view`` ending at ``view``."""
    shape = tuple(constant.shape)
    if view.args[0] is not constant:
        shape = tuple(view.args[0].args[1])
    return shape, tuple(view.args[1])


def _readers(graph: GraphModule, constant: Node) -> List[_Reader]:
    """Every op of ``graph`` reading ``constant``, through a
    ``constant_view`` or as it is."""
    readers = []
    pending = [(constant, None)]
    while pending:
        node, view = pending.pop()
        for user in list(node.users):
            if STORED_AS in user.meta:
                pending.append((user, user))
            else:
                readers.append(_Reader(graph, constant, view, user))
    return readers


def _stored_form(readers: List[_Reader]):
    """The form a constant is stored in, from what ``readers`` read: the
    one form every reader reads; else, where the matrix-vector GEMMs read
    one form and the matrix-matrix ones another, the matrix-vector GEMMs';
    else the constant as it is (None)."""
    forms = {reader.form for reader in readers}
    if len(forms) == 1:
        return next(iter(forms))
    gemv = {reader.form for reader in readers if reader.kind == "gemv"}
    gemm = {reader.form for reader in readers if reader.kind == "gemm"}
    if len(gemv) == 1 and len(gemm) == 1 and gemv != gemm:
        return next(iter(gemv))
    return None


def _relative_dims(stored, wanted, rank: int) -> Optional[Tuple[int, ...]]:
    """The permute that turns a constant stored in form ``stored`` into
    form ``wanted``, for two forms that only permute it; None when either
    regroups it."""
    identity = tuple(range(rank))
    held = identity if stored is None else stored[1]
    want = identity if wanted is None else wanted[1]
    if len(held) != rank or len(want) != rank:
        return None
    return tuple(held.index(axis) for axis in want)


def decide_stored_layouts(
    graphs: Sequence[GraphModule],
    stored: StoredWeights,
    transposing_loads: bool,
) -> None:
    """Decide how each constant of ``graphs`` is stored, from the forms all
    the ops reading it ask for (``constant_view``), and store it so, once,
    in place.

    A constant is the same tensor in every graph that holds it
    (``StoredWeights.constant_key``).  It is stored in the form every op
    reading it reads; where matrix-vector GEMMs read one form and
    matrix-matrix GEMMs another, in the matrix-vector GEMMs' form; else as
    it is.  An op reading the form stored reads it as it is; under
    ``transposing_loads``, a GEMM reading another form as its weight or the
    weight's scale reads the stored tensor through a transpose of its last
    two dims, which its load does; any other op reads a copy of its own
    form, made once.  A constant the program decided before
    (``StoredWeights.layouts``) keeps its form, so a graph lowered later
    stores nothing anew.  State buffers keep their form.

    Args:
        graphs: The graphs of one program, each lowered up to the layout
            decision; rewritten in place.
        stored: The program's record, whose ``layouts`` takes each
            constant's form.
        transposing_loads: The target's GEMM loads may transpose a weight
            (``Backend.transposing_weight_loads``); False gives each GEMM
            reading a form not stored a copy of its own form.
    """
    groups: Dict[object, list] = {}
    for graph in graphs:
        written = state_buffers(graph)
        for node in list(graph.graph.find_nodes(op="get_attr")):
            value = fetch_attr(graph, node.target)
            if node.target in written or not isinstance(value, torch.Tensor):
                continue
            key = stored.constant_key(graph, node)
            groups.setdefault(node if key is None else key, []).append(
                (graph, node)
            )
    for key, constants in groups.items():
        readers = [r for g, node in constants for r in _readers(g, node)]
        if key in stored.layouts:
            form = stored.layouts[key]
        else:
            form = _stored_form(readers)
            if not isinstance(key, Node):
                stored.layouts[key] = form
        _store(readers, form, stored, transposing_loads)
        _erase_unread(readers)
    for graph in graphs:
        graph.graph.lint()
        graph.recompile()


def _store(
    readers: List[_Reader],
    form,
    stored: StoredWeights,
    transposing_loads: bool,
) -> None:
    """Point each of ``readers``, the readers of one constant, at it
    stored in ``form`` (``decide_stored_layouts``, which says what
    ``transposing_loads`` means).  A form the program holds already
    (``StoredWeights.held_tensor``) is that tensor; any other is made
    once."""
    copies = {}
    held = {}

    def holder(reader, wanted):
        """The node of ``reader``'s graph holding the constant in form
        ``wanted``, made once per graph and constant."""
        constant = reader.constant
        if wanted is None:
            return constant
        node = held.get((constant, wanted))
        if node is not None:
            return node
        graph = reader.graph
        producer = derived_producer(constant, relaid_tensor, *wanted)
        if wanted not in copies:
            copies[wanted] = stored.held_tensor(producer)
        if copies[wanted] is None:
            value = fetch_attr(graph, constant.target)
            copies[wanted] = relaid_tensor(value, *wanted).contiguous()
        names = [r.view.meta[STORED_AS] for r in readers if r.form == wanted]
        with graph.graph.inserting_after(constant):
            node = create_getattr_from_value(
                graph,
                graph.graph,
                names[0] if names else constant.name + "_stored",
                copies[wanted],
                producer,
                copy=False,
            )
        node.meta["dtype"] = constant.meta.get("dtype")
        propagate_shape(node, graph)
        held[(constant, wanted)] = node
        return node

    transposes = {}
    for reader in readers:
        operand = reader.constant if reader.view is None else reader.view
        rank = len(reader.constant.shape)
        dims = _relative_dims(form, reader.form, rank)
        if reader.form == form:
            source = holder(reader, form)
        elif (
            reader.kind is None
            or not transposing_loads
            or dims != tuple(last_two_swapped(rank))
        ):
            source = holder(reader, reader.form)
        elif form is None:
            # The constant stays as it is: the GEMM reads it through the
            # view it asked for, which its load transposes.
            for node in _view_nodes(reader):
                node.meta.pop(STORED_AS, None)
            continue
        else:
            stored_node = holder(reader, form)
            source = transposes.get(stored_node)
            if source is None:
                graph = reader.graph
                with graph.graph.inserting_after(stored_node):
                    source = graph.graph.call_function(
                        torch.ops.aten.permute.default, (stored_node, dims)
                    )
                source.meta["dtype"] = stored_node.meta.get("dtype")
                propagate_shape(source, graph)
                transposes[stored_node] = source
        reader.op.replace_input_with(operand, source)


def _view_nodes(reader: _Reader) -> List[Node]:
    """The nodes of the ``constant_view`` ``reader`` reads through, the
    last first."""
    nodes = [reader.view]
    while nodes[-1].args[0] is not reader.constant:
        nodes.append(nodes[-1].args[0])
    return nodes


def _erase_unread(readers: List[_Reader]) -> None:
    """Erase the views and constants of ``readers`` no op reads any more,
    and drop a constant no ``get_attr`` of its graph reads from the graph
    module (``drop_constant``)."""
    erased = set()
    for reader in readers:
        nodes = [] if reader.view is None else _view_nodes(reader)
        for node in [*nodes, reader.constant]:
            if node not in erased and not node.users:
                reader.graph.graph.erase_node(node)
                erased.add(node)
        if reader.constant in erased:
            drop_constant(reader.graph, reader.constant.target)


def drop_constant(graph: GraphModule, target: str) -> None:
    """Delete ``graph``'s attribute ``target`` once no ``get_attr`` reads
    it, with each module on its path it leaves empty, so the graph holds
    the tensor no more and the module's name is free again for the nodes
    named after it (``rename_nodes_with_param_names``)."""
    if graph.graph.find_nodes(op="get_attr", target=target):
        return
    path, _, name = target.rpartition(".")
    owner = graph.get_submodule(path)
    delattr(owner, name)
    while path and _holds_nothing(graph.get_submodule(path)):
        path, _, name = path.rpartition(".")
        delattr(graph.get_submodule(path), name)


def _holds_nothing(module: torch.nn.Module) -> bool:
    """Whether ``module`` holds no parameter, buffer or submodule."""
    return not (module._parameters or module._buffers or module._modules)
