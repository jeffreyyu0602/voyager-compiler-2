"""Voyager's layout pass: every GEMM, conv and pool becomes the op of the unit
that runs it, its operands in the order that this op reads (``ops.py``).

1. The planner tells the unit of each (``single_ops.unit_of``). An op that the
   CPU runs stays PyTorch's.
2. Convs and pools read and write NHWC maps, and so do the ops between them.
   Permutes stand where another op reads such a map or makes one.
3. A GEMM whose weight lies the other way round reads it turned: a constant is
   stored so (``constant_view``, ``decide_stored_layouts``), a value that is
   computed goes through a permute, which cancels with one of the model's.
4. A GEMM of the vector unit becomes a product of each row with each feature's
   weights, summed over the last dim, and an add if it has a bias.
"""

import logging
import operator
from typing import Dict, List, Optional, Tuple

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.codegen.node_info import (
    AXES_ARG_INDEX_MAP,
    QUANTIZE_FAMILY_OPS,
    is_nop,
    is_reshape_op,
    last_two_swapped,
    quant_param_arg_nodes,
    swaps_last_two_dims,
)
from voyager_compiler.backend.hooks import HOST_UNIT
from voyager_compiler.codegen import (
    constant_view,
    deduplicate_nodes,
    eliminate_reshape_with_no_effect,
)
from voyager_compiler.export_utils import create_getattr_from_value
from voyager_compiler.ops import (
    NCHW_TO_NHWC,
    OIHW_TO_HWIO,
    is_conv2d,
    is_gemm_op,
    is_linear,
)
from voyager_compiler.shape_prop import (
    get_arg_value,
    kv_cache_buffers,
    propagate_shape,
    state_buffers,
)

from . import ops
from .single_ops import MATRIX_VECTOR_UNIT, VECTOR_UNIT, unit_of

logger = logging.getLogger(__name__)

# ``GraphModule.meta`` key: the buffers that hold a KV cache, for the reports.
KV_CACHES = "kv_caches"

aten = torch.ops.aten
quantized_ops = torch.ops.quantized_ops

_POOLS = {
    aten.max_pool2d.default: ops.MAX_POOL2D,
    aten.avg_pool2d.default: ops.AVG_POOL2D,
    aten.adaptive_avg_pool2d.default: ops.ADAPTIVE_AVG_POOL2D,
    aten._adaptive_avg_pool2d.default: ops.ADAPTIVE_AVG_POOL2D,
}
# The ops with codes and their scales as operands.
_SCALED_OPS = (
    quantized_ops.conv2d_mx.default,
    quantized_ops.linear_mx.default,
    quantized_ops.matmul_mx.default,
)
_OUTLIERS = ("A_data", "A_indices", "A_indptr")


def write_unit_ops(model: GraphModule, config) -> None:
    """Write each GEMM, conv and pool of ``model``, also in the branches of a
    ``cond``, as the op of the unit that runs it.

    Args:
        model: The graph, its values propagated, rewritten in place.
        config: The ``AcceleratorConfig``.
    """
    # Told by the matmuls that read them, which are gone behind this pass.
    model.meta[KV_CACHES] = kv_cache_buffers(model)
    for module in list(model.modules()):
        if not isinstance(module, GraphModule):
            continue
        _write_out_pools(module)
        units = _units(module, config)
        windows = [n for n in units if n.target in _POOLS or is_conv2d(n)]
        _write_maps_channels_last(module, windows)
        turned = {}
        for node in list(module.graph.nodes):
            if node in units and node not in windows:
                _write_gemm(module, node, units[node], turned)
        deduplicate_nodes(module)
        module.graph.lint()
        module.recompile()


def _units(model, config) -> Dict[Node, str]:
    """The unit of every GEMM, conv and pool that one runs."""
    units = {}
    for node in model.graph.nodes:
        if is_gemm_op(node) or node.target in _POOLS:
            unit = unit_of(node, config).unit
            if unit != HOST_UNIT:
                units[node] = unit
    return units


def _call(model, target, *args) -> Node:
    """An op at the place where nodes are inserted, its shape propagated."""
    node = model.graph.call_function(target, args)
    propagate_shape(node, model)
    return node


def _permuted(value: Node, model: GraphModule, dims) -> Node:
    """``value`` read through a permute right behind it."""
    with model.graph.inserting_after(value):
        permute = _call(model, aten.permute.default, value, dims)
    permute.meta["dtype"] = value.meta.get("dtype")
    return permute


def _is_constant(node: Node, model: GraphModule) -> bool:
    """Whether ``node`` is a buffer that no program writes."""
    return node.op == "get_attr" and node.target not in state_buffers(model)


# --------------------------------------------------------------------------
# Convs and pools
# --------------------------------------------------------------------------


def _write_maps_channels_last(model, windows) -> None:
    """Have the convs and pools ``windows``, and the ops connected to them,
    work on NHWC maps, and write the convs and pools as Voyager's ops."""
    visited = set()
    # The order each value lies in, for one that no longer lies as in PyTorch.
    orders = {}
    touched = set()
    for start in windows:
        if start in visited:
            continue
        group = _connected_maps(model, start, windows, visited)
        touched.update(group)
        for node in group:
            for operand in list(node.all_input_nodes):
                if operand not in group and operand not in orders:
                    _relay_operand(operand, model, group, orders)
        for node in group:
            _restate_dims(node, orders)
            for reader in list(node.users):
                if reader in group or node not in orders:
                    continue
                # Back into the order of PyTorch: a weight lies in another
                # order than a map.
                order = orders[node]
                back = tuple(order.index(dim) for dim in range(len(order)))
                with model.graph.inserting_before(reader):
                    permute = model.graph.call_function(
                        aten.permute.default, (node, back)
                    )
                permute.meta["dtype"] = node.meta.get("dtype")
                reader.replace_input_with(node, permute)
                touched.add(permute)
            if node.target in _POOLS:
                node.target = _POOLS[node.target]
            elif is_conv2d(node):
                _write_conv(model, node)
    for node in model.graph.nodes:
        if node in touched or node in orders:
            propagate_shape(node, model)
    eliminate_reshape_with_no_effect(model)


def _connected_maps(model, start, windows, visited) -> List[Node]:
    """The ops connected to the conv or pool ``start`` that work on NHWC maps
    as well as on NCHW ones, in the graph's order: pointwise ops, moves and
    quantizes of 4-D values, and the convs and pools of ``windows``.

    A value of another rank, such as a bias, stays outside: where an op of the
    group reads it, ``_relay_operand`` turns it.
    """
    moves = (
        aten.constant_pad_nd.default,
        aten.slice.Tensor,
        aten.cat.default,
        quantized_ops.quantize_mx.default,
    )

    def joins(node):
        value = getattr(node, "value", None)
        if isinstance(value, torch.Tensor) and value.ndim != 4:
            return False
        if node.target is operator.getitem:
            return node.args[0].target is quantized_ops.quantize_mx.default
        return (
            node in windows
            or node.target in moves
            or is_reshape_op(node)
            or is_elementwise_op(node)
        )

    left, group = [start], set()
    while left:
        node = left.pop()
        if node in visited:
            continue
        visited.add(node)
        group.add(node)
        left.extend(filter(joins, [*node.users, *node.all_input_nodes]))
    return [node for node in model.graph.nodes if node in group]


def _conv_weighted_by(node: Node, group) -> Optional[Node]:
    """The conv of ``group`` that takes ``node``'s value as its weight or the
    weight's scale: directly, through the quantizes that encode it, or through
    ops of the group that compute the weight from it."""
    left, seen = [node], {node}
    while left:
        value = left.pop()
        for user in value.users:
            if user in group and is_conv2d(user):
                weight = get_arg_value(user, 1, "weight")
                if value in (weight, user.kwargs.get("weight_scale")):
                    return user
                continue
            is_encoded = _reads_as_data(user, value) or (
                user.target is operator.getitem
                and user.args[0].target in QUANTIZE_FAMILY_OPS
            )
            is_computed = (
                user in group and user.target not in QUANTIZE_FAMILY_OPS
            )
            if (is_encoded or is_computed) and user not in seen:
                seen.add(user)
                left.append(user)
    return None


def _reads_as_data(reader: Node, node: Node) -> bool:
    """Whether ``reader`` is a quantize or dequantize of ``node``, which may
    also be a scale or a zero point of it."""
    return reader.target in QUANTIZE_FAMILY_OPS and reader.args[0] is node


def _relay_operand(node, model, group, orders) -> None:
    """Have the ops of ``group`` read ``node``, which is none of them, in their
    order: a dense conv's weight and its scale HWIO, another map NHWC.

    A constant is read through a view (``constant_view``), another value
    through a permute. An operand that pointwise ops broadcast onto their maps,
    such as a scale ``[C, 1, 1]``, gets four dims first. A bias, a depthwise
    conv's weight and a quantize's tables stay as they are.

    Args:
        node: The value.
        model: The graph.
        group: The connected ops (``_connected_maps``).
        orders: The order each turned value lies in, extended here.
    """
    readers = [user for user in node.users if user in group]
    rank = len(node.shape)
    is_broadcast = (
        0 < rank <= 4
        and node.value.numel() > 1
        and all(
            is_elementwise_op(u) and u.target.namespace == "aten"
            for u in readers
        )
    )
    conv = _conv_weighted_by(node, group)
    if conv is not None:
        if get_arg_value(conv, 6, "groups", 1) != 1:
            return
        dims, suffix = OIHW_TO_HWIO, "_hwio"
    elif node.op == "get_attr" and any(is_conv2d(u) for u in readers):
        return
    else:
        dims, suffix = NCHW_TO_NHWC, "_nhwc"
    is_map = rank == 4 and (
        conv is not None
        or not _is_constant(node, model)
        or all(
            u.target.namespace == "aten" or _reads_as_data(u, node)
            for u in readers
        )
    )
    if not (is_broadcast or is_map):
        return

    full = (1,) * (4 - rank) + tuple(node.shape)
    if _is_constant(node, model):
        relaid = constant_view(model, node, full, dims, node.name + suffix)
    else:
        relaid = node
        if rank < 4:
            with model.graph.inserting_after(relaid):
                relaid = _call(model, aten.reshape.default, relaid, full)
            relaid.meta["dtype"] = node.meta.get("dtype")
        relaid = _permuted(relaid, model, dims)
    orders[relaid] = dims
    for reader in readers:
        reader.replace_input_with(node, relaid)


def _restate_dims(node: Node, orders) -> None:
    """Restate the dims that ``node`` names in the order of its operands, which
    is that of its result too."""
    dims = next((orders[n] for n in node.all_input_nodes if n in orders), None)
    if dims is None:
        # A depthwise conv's weight that the group computes.
        return
    orders[node] = dims
    rank = len(dims)
    if node.target is aten.constant_pad_nd.default:
        node.update_arg(1, _permuted_pad(node.args[1], dims))
    elif node.target in (aten.slice.Tensor, aten.cat.default):
        dim = get_arg_value(node, 1, "dim", 0)
        node.update_arg(1, dims.index(dim % rank))
    elif is_reshape_op(node):
        # Dim ``i`` of the result held the source's dim ``taken[i]``.
        taken = [d % rank for d in node.args[1]]
        node.update_arg(1, tuple(dims.index(taken[d]) for d in dims))
    index = AXES_ARG_INDEX_MAP.get(node.target, len(node.args))
    if index < len(node.args) and node.args[index] is not None:
        axes = [dims.index(axis % rank) for axis in node.args[index]]
        node.update_arg(index, tuple(axes))


def _permuted_pad(pad, dims: Tuple[int, ...]) -> Tuple[int, ...]:
    """The padding of a permuted tensor, in ``F.pad``'s order: a pair for each
    dim, the last dim's first."""
    pairs = [tuple(pad[i : i + 2]) for i in range(0, len(pad), 2)]
    pairs += [(0, 0)] * (len(dims) - len(pairs))
    by_dim = pairs[::-1]
    return tuple(p for dim in reversed(dims) for p in by_dim[dim])


def _write_conv(model, conv: Node) -> None:
    """Write ``conv``, its maps NHWC already, as the array's op or, when each
    channel is a group of its own, as the depthwise unit's.

    The depthwise unit reads a bias in any case, for which it has no switch
    (RTL ``src/dwc_unit/DwCUnit.h``, ``weight_bias_addr_gen``), so a conv
    without one gets zeros.
    """
    input, weight, bias, stride, padding, _, groups = (
        get_arg_value(conv, position, name, default)
        for position, (name, default) in enumerate(
            (
                ("input", None),
                ("weight", None),
                ("bias", None),
                ("stride", (1, 1)),
                ("padding", (0, 0)),
                ("dilation", (1, 1)),
                ("groups", 1),
            )
        )
    )
    is_scaled = conv.target in _SCALED_OPS
    if groups == 1:
        conv.target = ops.CONV2D_MX if is_scaled else ops.CONV2D
    else:
        conv.target = ops.DW_CONV2D_MX if is_scaled else ops.DW_CONV2D
        if bias is None:
            bias = _zero_bias(model, conv, groups)
    conv.args = (input, weight, bias, stride, padding)
    named = ("bias", "stride", "padding", "dilation", "groups")
    conv.kwargs = {k: v for k, v in conv.kwargs.items() if k not in named}


def _write_out_pools(model) -> None:
    """Give each pool its stride, which is by default its window, and each
    average pool one divisor for all its windows, as the vector unit has.

    The divisors differ at a padding that is not counted, or at a window that
    ends outside. Such a pool sums, and a table divides."""
    for pool in list(model.graph.nodes):
        is_average = pool.target is aten.avg_pool2d.default
        if not is_average and pool.target is not aten.max_pool2d.default:
            continue
        size = get_arg_value(pool, 1, "kernel_size")
        stride = get_arg_value(pool, 2, "stride") or size
        padding = get_arg_value(pool, 3, "padding", [0, 0])
        ceil_mode = get_arg_value(
            pool, 4 if is_average else 5, "ceil_mode", False
        )
        if not is_average:
            dilation = get_arg_value(pool, 4, "dilation", [1, 1])
            window = (size, stride, padding, dilation, ceil_mode)
            pool.args, pool.kwargs = (pool.args[0], *window), {}
            continue
        window = (size, stride, padding, ceil_mode)
        image = pool.args[0].value
        ones = torch.ones(1, 1, *image.shape[-2:])
        averages = pool.target(ones, *pool.args[1:], **pool.kwargs)
        sums = pool.target(ones, *window, divisor_override=1)
        divisors = (sums / averages).round()
        is_alike = bool((divisors == divisors[0, 0, 0, 0]).all())
        divisor = int(divisors[0, 0, 0, 0]) if is_alike else 1
        pool.args, pool.kwargs = (pool.args[0], *window, True, divisor), {}
        propagate_shape(pool, model)
        if not is_alike:
            _scale_behind(model, pool, 1 / divisors)


def _scale_behind(model, pool: Node, table: torch.Tensor) -> None:
    """Multiply what ``pool`` gives by a constant table."""
    with model.graph.inserting_after(pool):
        scale = create_getattr_from_value(
            model,
            model.graph,
            f"{pool.name}_scale",
            table.to(pool.value.dtype),
        )
    with model.graph.inserting_after(scale):
        scaled = model.graph.call_function(aten.mul.Tensor, (pool, scale))
    for node in (scale, scaled):
        node.meta["dtype"] = pool.meta.get("dtype")
        propagate_shape(node, model)
    pool.replace_all_uses_with(
        scaled, delete_user_cb=lambda user: user is not scaled
    )


def _zero_bias(model, conv: Node, channels: int) -> Node:
    zeros = torch.zeros(channels, dtype=conv.value.dtype)
    with model.graph.inserting_before(conv):
        bias = create_getattr_from_value(
            model, model.graph, f"{conv.name}_bias", zeros
        )
    bias.meta["dtype"] = conv.meta.get("dtype")
    propagate_shape(bias, model)
    return bias


# --------------------------------------------------------------------------
# GEMMs
# --------------------------------------------------------------------------


def _write_gemm(model, gemm: Node, unit: str, turned) -> None:
    """Write ``gemm`` as the op of ``unit``. The array reads a weight ``[K,
    N]``, the other units ``[N, K]``.

    Args:
        model: The graph.
        gemm: A linear, whose weight is ``[N, K]``, or a matmul.
        unit: The unit that runs it.
        turned: Each value read turned so far, by the value; extended here.
    """
    is_scaled = gemm.target in _SCALED_OPS
    on_array = unit not in (MATRIX_VECTOR_UNIT, VECTOR_UNIT)
    if unit == VECTOR_UNIT and is_scaled:
        logger.warning(
            "%s: a GEMM with block scales stays on the CPU, as none is built "
            "from products and sums",
            gemm,
        )
        return
    if is_linear(gemm) == on_array:
        _turn_weight(model, gemm.args[1], gemm, turned)
        scale = gemm.kwargs.get("weight_scale")
        if scale is not None:
            _turn_weight(model, scale, gemm, turned)
    input, weight = gemm.args[:2]
    bias = get_arg_value(gemm, 2, "bias") if is_linear(gemm) else None
    if unit == VECTOR_UNIT:
        _write_vector_unit_gemm(model, gemm, input, weight, bias)
        return
    options = dict(gemm.kwargs)
    options.pop("bias", None)
    outliers = [options.pop(name, None) for name in _OUTLIERS]
    if outliers[0] is not None:
        gemm.target = ops.MATMUL_MX_OUTLIER
        operands = (input, weight, *outliers)
    elif on_array:
        gemm.target = ops.MATMUL_MX if is_scaled else ops.MATMUL
        operands = (input, weight)
    else:
        gemm.target = ops.MATVEC_MX if is_scaled else ops.MATVEC
        operands = (weight, input)
    gemm.args = operands if bias is None else (*operands, bias)
    gemm.kwargs = options


def _write_vector_unit_gemm(model, gemm, input, weight, bias) -> None:
    """Write ``gemm`` as products of its rows with each feature's weights,
    summed over ``K``, plus ``bias``. The last op keeps the GEMM's name.

    One row ``[..., 1, K]`` is repeated along the features of the weight
    ``[..., N, K]``, and a view gives the result its row. Several rows ``[...,
    rows, K]`` need a dim of their own beside the features: ``[..., rows, 1,
    K]`` times ``[..., 1, N, K]``.
    """
    reshape = aten.reshape.default
    *ahead, rows, reduction = input.shape
    out_dtype = gemm.kwargs.get("out_dtype")
    with model.graph.inserting_before(gemm):
        if rows > 1:
            shape = [*ahead, rows, 1, reduction]
            input = _call(model, reshape, input, shape)
        if rows > 1 and len(weight.shape) > 2:
            *batch, features, _ = weight.shape
            shape = [*batch, 1, features, reduction]
            weight = _call(model, reshape, weight, shape)
        result = _call(model, aten.mul.Tensor, input, weight)
        result = _call(model, aten.sum.dim_IntList, result, [-1])
        if out_dtype is not None:
            result.kwargs = {"dtype": out_dtype}
            propagate_shape(result, model)
        if bias is not None:
            result = _call(model, aten.add.Tensor, result, bias)
    if rows == 1:
        gemm.target = reshape
        gemm.args, gemm.kwargs = (result, list(gemm.shape)), {}
        return
    gemm.target, gemm.args = result.target, result.args
    gemm.kwargs = dict(result.kwargs)
    model.graph.erase_node(result)


# --------------------------------------------------------------------------
# Weights that lie the other way round
# --------------------------------------------------------------------------

# Ops that compute their result with the last two dims swapped from an operand
# with them swapped, once the dims they name are restated.
_PASS_A_SWAP = {
    aten.select.int,
    aten.constant_pad_nd.default,
    quantized_ops.dequantize.default,
    quantized_ops.quantize.default,
    quantized_ops.quantize_mx.default,
}
# The keyword by which each reshape names its shape.
_SHAPE_KEYWORDS = {
    aten.reshape.default: "shape",
    aten.view.default: "size",
}
# Ops that hand on every element and name no dim and no size.
_COPIES = (
    aten.alias.default,
    aten.clone.default,
    aten.lift_fresh_copy.default,
    aten._to_copy.default,
)


def _turn_weight(model, weight: Node, gemm: Node, turned) -> None:
    """Have ``gemm`` read ``weight``, or its scale, with the last two dims
    swapped.

    A swap that makes it is undone. A linear reads a constant through a view
    that asks for it stored so. Any other goes through a permute, which for a
    matmul moves up as far as it can (``_move_swap_up``).
    """
    rank = len(weight.shape)
    if not is_linear(gemm):
        _swap_ahead_of(model, weight, gemm, turned)
    elif _is_constant(weight, model):
        view = constant_view(
            model,
            weight,
            weight.shape,
            last_two_swapped(rank),
            weight.target + "_ck",
            # The load may keep the view, as any permute of the graph.
            named_after_constant=False,
        )
        gemm.replace_input_with(weight, view)
    else:
        gemm.replace_input_with(weight, _swapped(weight, model))


def _swapped(value: Node, model) -> Node:
    """``value`` with the last two dims swapped: what it swaps itself, a
    constant stored so, else a permute of it."""
    if swaps_last_two_dims(value):
        return value.args[0]
    dims = last_two_swapped(len(value.shape))
    if _is_constant(value, model):
        name = value.name + "_T"
        return constant_view(model, value, value.shape, dims, name)
    return _permuted(value, model, dims)


def _swap_ahead_of(model, value: Node, reader: Node, turned) -> None:
    """Have ``reader`` read ``value`` through a permute that swaps the last two
    dims, and move that up.

    The permute stands ahead of a ``dequantize`` that makes the value, also
    behind selects of a leading dim: the reader's kernel then decodes what it
    loads, with no buffer in between.
    """
    chain = [value]
    while chain[-1].target is aten.select.int:
        chain.append(chain[-1].args[0])
    decoder = None
    if chain[-1].target is quantized_ops.dequantize.default and all(
        get_arg_value(select, 1, "dim") == 0 for select in chain[:-1]
    ):
        # Each reader turns a decoder of its own. Once all are turned, the
        # copies are alike and become one again.
        chain = _own_copies(model.graph, [*chain, reader])[:-1]
        decoder = chain[0]
    if decoder is not None:
        value, reader = decoder.args[0], decoder
    with model.graph.inserting_before(reader):
        dims = last_two_swapped(value.value.ndim)
        permute = _call(model, aten.permute.default, value, dims)
    permute.meta["dtype"] = value.meta.get("dtype")
    reader.replace_input_with(value, permute)
    if decoder is not None:
        _turn_op(decoder, model, turned, {permute})
        for node in chain:
            propagate_shape(node, model)
    _move_swap_up(model, permute, turned)


def _path_up(swap: Node) -> Optional[List[Node]]:
    """The ops from the permute ``swap`` up to another swap of the last two
    dims or to a constant, both included, the nearest first; None if an op
    between them does not pass a swap on (``_PASS_A_SWAP``,
    ``_keeps_last_two_dims``) or reads two values.

    An op with several results passes one if each of them is read only through
    swaps, which then all go.
    """
    path, value = [swap], swap.args[0]
    while isinstance(value, Node):
        path.append(value)
        if swaps_last_two_dims(value) or value.op == "get_attr":
            return path
        if value.target is operator.getitem:
            value = value.args[0]
            if not _is_read_swapped(value):
                return None
            continue
        if value.target not in _PASS_A_SWAP and not _keeps_last_two_dims(value):
            return None
        tables = quant_param_arg_nodes(value)
        read = [n for n in value.all_input_nodes if n not in tables]
        if len(read) != 1:
            return None
        value = read[0]
    return None


def _is_read_swapped(node: Node) -> bool:
    """Whether every result of ``node`` is read only through swaps of the last
    two dims."""
    return all(
        result.target is operator.getitem
        and result.users
        and all(swaps_last_two_dims(reader) for reader in result.users)
        for result in node.users
    )


def _keeps_last_two_dims(node: Node) -> bool:
    """Whether ``node`` moves no element and hands the last two dims of its
    operand on as those of its result, in a way that can be restated."""
    if not is_nop(node):
        return False
    source, result = node.args[0].value, node.value
    if node.target in _SHAPE_KEYWORDS:
        return (
            source.ndim >= 2
            and result.ndim >= 2
            and source.shape[-2:] == result.shape[-2:]
        )
    dim = get_arg_value(node, 1, "dim")
    if node.target is aten.unsqueeze.default:
        return dim % result.ndim < result.ndim - 2
    if node.target is aten.squeeze.dim:
        return dim % source.ndim < source.ndim - 2
    if node.target is aten.squeeze.dims:
        return all(d % source.ndim < source.ndim - 2 for d in dim)
    return node.target in _COPIES


def _move_swap_up(model, swap: Node, turned) -> None:
    """Drop the permute ``swap`` where the ops above it can compute their
    results swapped (``_path_up``).

    At the top stands another swap, which goes too, or a constant, which is
    then stored swapped. The other operands of the ops between are read
    swapped. An op that others read too is copied first; one with several
    results turns once, for all who read them.

    Args:
        model: The graph, rewritten in place.
        swap: The permute.
        turned: Each value read swapped so far, by the value; extended here.
    """
    path = _path_up(swap)
    if path is None:
        return
    top = path[-1]
    if not (swaps_last_two_dims(top) or _is_constant(top, model)):
        return
    selects = [n for n in path if n.target is aten.select.int]
    if len(top.shape) < len(selects) + 2 or any(
        get_arg_value(select, 1, "dim") != 0 for select in selects
    ):
        return

    below = path[-2::-1]
    results, swaps = [], [swap]
    if path[1].target is operator.getitem:
        results = list(path[1].args[0].users)
        swaps = [reader for result in results for reader in result.users]
        below = below[:-2]
    below = _own_copies(model.graph, below)
    arrives_swapped = set(below)
    for node in below:
        _turn_op(node, model, turned, arrives_swapped)
        propagate_shape(node, model)
    for result in results:
        propagate_shape(result, model)
    for gone in swaps:
        gone.replace_all_uses_with(gone.args[0])
        model.graph.erase_node(gone)
    stale = {*swaps, *below, *results}
    if not top.users:
        model.graph.erase_node(top)
        stale.add(top)
    # What these held swapped, they now hold themselves.
    for value, swapped in list(turned.items()):
        if value in stale or swapped in stale:
            del turned[value]


def _own_copies(graph, nodes: List[Node]) -> List[Node]:
    """``nodes``, a chain in which each reads the one ahead of it, in the
    graph's order, with a copy in place of each but the last that has other
    readers too."""
    order = {node: place for place, node in enumerate(graph.nodes)}
    nodes = sorted(nodes, key=order.__getitem__)
    for place in reversed(range(len(nodes) - 1)):
        node, reader = nodes[place : place + 2]
        if len(node.users) == 1:
            continue
        with graph.inserting_before(reader):
            nodes[place] = graph.node_copy(node, lambda n: n)
        propagate_shape(nodes[place])
        reader.replace_input_with(node, nodes[place])
    return nodes


def _turn_op(node: Node, model, turned, arrives_swapped) -> None:
    """Have ``node`` compute its result with the last two dims swapped: it
    reads each operand of two dims or more swapped, but those that arrive so,
    and the dims it names are restated."""
    tables = quant_param_arg_nodes(node)
    for operand in node.all_input_nodes:
        if operand in arrives_swapped or operand.value.ndim < 2:
            continue
        if operand in tables:
            node.replace_input_with(operand, _swapped_table(operand, model))
            continue
        if operand not in turned:
            turned[operand] = _swapped(operand, model)
        node.replace_input_with(operand, turned[operand])

    index = AXES_ARG_INDEX_MAP.get(node.target)
    if index is not None:
        axes = get_arg_value(node, index, "axes")
        if axes is not None:
            # They are the operand's: an op of several results has no shape.
            dims = last_two_swapped(node.args[0].value.ndim)
            axes = tuple(dims[axis] for axis in axes)
            _restate(node, index, "axes", axes)
    elif node.target is aten.constant_pad_nd.default:
        pad = (*get_arg_value(node, 1, "pad"), 0, 0)
        pad = (*pad[2:4], *pad[:2], *pad[4:-2])
        _restate(node, 1, "pad", pad)
    elif node.target in _SHAPE_KEYWORDS:
        keyword = _SHAPE_KEYWORDS[node.target]
        *ahead, rows, columns = get_arg_value(node, 1, keyword)
        _restate(node, 1, keyword, [*ahead, columns, rows])


def _restate(node: Node, index: int, keyword: str, value) -> None:
    """Change an argument that ``node`` passes by place or by name."""
    if len(node.args) > index:
        node.update_arg(index, value)
    else:
        node.update_kwarg(keyword, value)


def _swapped_table(table: Node, model) -> Node:
    """The lookup table of a quantize whose operand has the last two dims
    swapped. It holds a row of entries for each region of the operand, by its
    dims, ``[*counts, k]``: one with a single region along both stays."""
    shape = table.shape
    if shape[-3] == shape[-2] == 1:
        return table
    rank = len(shape)
    dims = [*range(rank - 3), rank - 2, rank - 3, rank - 1]
    if _is_constant(table, model):
        name = table.name + "_regions_T"
        return constant_view(model, table, shape, dims, name)
    return _permuted(table, model, dims)
