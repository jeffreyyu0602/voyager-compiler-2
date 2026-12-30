import logging
import math
import operator
import re
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils._pytree import tree_flatten
from torch.fx import Graph, GraphModule, Interpreter, Node
from torch.fx.node import map_aggregate, map_arg
from torch.fx.passes.utils.matcher_utils import InternalMatch, SubgraphMatcher
from torchao.quantization.pt2e.utils import _get_aten_graph_module_for_pattern
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.aten_classifier import (
    CORE_ELEMENTWISE,
    KEPT_ELEMENTWISE,
    is_elementwise_op,
    is_unmapped_op,
)
from voyager_compiler.codegen.node_info import (
    nested_graph_modules,
    CAST_OPS,
    FLASH_ATTENTION_OPS,
    is_broadcast_op,
    is_float_cast,
    is_nop,
    is_per_tensor_qdq,
    is_prunable_op,
    is_relayout_op,
    is_view,
    moves_only_unit_dims,
    op_name,
    out_of_place,
    permutation,
    placeholder_nodes,
    repeated_dims,
)
from voyager_compiler.codegen.subgraph import replace_node_with_graph_module
from voyager_compiler.codegen.transform.attention_training import (
    GRADIENT,
    backwards_of,
    result_at,
)
from voyager_compiler.export_utils import (
    convert_scalar_args_to_attrs,
    create_getattr_from_value,
    get_aten_graph_module,
)
from voyager_compiler.ops import is_gemm_op, is_linear, is_matmul
from voyager_compiler.shape_prop import (
    OWNER,
    RUN_TIME_WEIGHT_QUANTIZE,
    VALUE_DEPENDENT_SHAPE,
    ShapeProp,
    constant_value,
    fake_like,
    fetch_attr,
    get_arg_value,
    materialized_values,
    propagate_shape,
    run_op,
    set_node_value,
    state_buffers,
    viewed_root,
    written_operands,
)

logger = logging.getLogger(__name__)


__all__ = [
    "deduplicate_nodes",
    "match_and_fuse_rms_norm",
    "fuse_rms_norms",
    "replace_conv2d_with_im2col",
    "replace_unrun_convs",
    "extract_input_preprocessor",
    "fold_constant_generators",
    "tabulate_unsupported_ops",
    "specialize_symbolic_sizes",
    "remove_fp32_casts",
    "remove_prunable_ops",
    "slice_split_pieces",
    "remove_zero_attention_mask",
    "normalize_attention_operands",
    "write_out_small_attentions",
    "reshape_vector_activations",
    "read_expands_unexpanded",
    "write_out_attentions",
]


class WrapperModule(torch.nn.Module):
    """Wrap a callable in a ``Module`` so it can be exported."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def deduplicate_nodes(model: GraphModule):
    """Collapse identical nodes — same op, target, args and kwargs — into one.
    A write in place (``written_operands``) is never collapsed, nor is a
    relayout (``is_relayout_op``): it computes nothing, and a GEMM folds a
    relayout chain only it reads into its load (``load_moves``), which a
    chain shared with another reader would no longer be.

    Args:
        model: Graph module to rewrite in place.

    Returns:
        A mapping from each erased node to the node that replaced it.
    """
    seen = {}
    mapping = {}
    graph = model.graph

    for node in list(graph.nodes):
        # Two equal writes are two: another write may land between them.
        if (
            node.op in ("placeholder", "output")
            or written_operands(node)
            or is_relayout_op(node)
        ):
            continue

        key = (
            node.op,
            node.target,
            tuple(node.args),
            frozenset(node.kwargs.items()),
        )

        if key in seen:
            orig = seen[key]
            node.replace_all_uses_with(orig)
            graph.erase_node(node)
            mapping[node] = orig
        else:
            seen[key] = node

    for old, new in mapping.items():
        logger.debug(f"Deduplicated {old} to {new}")

    graph.lint()
    model.recompile()
    return mapping


# The views a clone may read a computed value through and still copy it as
# stored: regroupings of its elements.
_REGROUPING_VIEWS = {
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.unsqueeze.default,
}
# The ops beneath a clone's views that keep it: moves, a clone, a repeat, a
# window and a join, whose result the clone lays out anew.
_LAID_OUT_ANEW = {
    torch.ops.aten.permute.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.cat.default,
}
_WHERES = (
    torch.ops.aten.where.self,
    torch.ops.aten.where.ScalarSelf,
    torch.ops.aten.where.ScalarOther,
    torch.ops.aten.where.Scalar,
)


def clamp_slice_ends(model: GraphModule) -> GraphModule:
    """Write each slice's end past its dim (which torch allows) as the dim's
    size: the same window, so a pass reading a slice reads its true end."""
    for node in model.graph.nodes:
        if node.target is not torch.ops.aten.slice.Tensor:
            continue
        dim = get_arg_value(node, 1, "dim", 0)
        end = get_arg_value(node, 3, "end", None)
        size = node.args[0].shape[dim]
        if not isinstance(end, int) or end <= size:
            continue
        if len(node.args) > 3:
            node.update_arg(3, size)
        else:
            node.update_kwarg("end", size)
    model.recompile()
    return model


def drop_contiguous_clones(model: GraphModule) -> GraphModule:
    """Read each ``clone`` of a computed value regrouped only by views
    (``_REGROUPING_VIEWS``) as that value: on a target every computed value
    is a fresh contiguous buffer, and the graph is functional, so neither is
    written after and the clone only copied the data (a lowered
    ``einsum``'s ``contiguous()``).  A clone reading through a permute, an
    expand or a slice stays (it lays the data out anew), and so does one of
    a model input, a constant, a state buffer or an in-place write: a write
    to the buffer after it would change what the clone holds.  So does one
    whose source's recorded value is not contiguous (an elementwise op on
    permuted operands keeps their layout): later passes view the values as
    recorded, and a view of the clone's readers would not fit it."""
    graph = model.graph
    for clone in list(graph.nodes):
        if clone.target is not torch.ops.aten.clone.default:
            continue
        if clone.kwargs.get("memory_format") not in (
            None,
            torch.contiguous_format,
        ):
            continue
        source = clone.args[0]
        value = getattr(source, "value", None)
        if not isinstance(value, torch.Tensor) or not value.is_contiguous():
            continue
        root = source
        while root.op == "call_function" and root.target in _REGROUPING_VIEWS:
            root = root.args[0]
        if (
            root.op != "call_function"
            or root.target in _LAID_OUT_ANEW
            or getattr(root.target, "_schema", None) is None
            or root.target._schema.is_mutable
        ):
            continue
        clone.replace_all_uses_with(source)
        graph.erase_node(clone)
    graph.lint()
    model.recompile()
    return model


def fold_constant_selects(model: GraphModule) -> GraphModule:
    """Replace each ``where`` whose condition is a constant of the model
    holding one value throughout (rwkv7's decode cumprod of one element,
    ``where(ones(1, 1), x, 1)``) by the side it picks, expanded to the
    result's shape if it broadcasts and cast to its dtype: exact, and no
    instruction."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.target not in _WHERES:
            continue
        condition = node.args[0]
        if not isinstance(condition, Node) or condition.op != "get_attr":
            continue
        value = constant_value(model, condition)
        if isinstance(value, FakeTensor) or value.numel() == 0:
            continue
        held = bool(value.flatten()[0])
        if not bool((value.bool() == held).all()):
            continue
        side = node.args[1] if held else node.args[2]
        shape = list(node.value.shape)
        dtype = node.value.dtype
        with graph.inserting_before(node):
            if not isinstance(side, Node):
                side = graph.call_function(
                    torch.ops.aten.full.default,
                    (shape, side),
                    {"dtype": dtype},
                )
                propagate_shape(side, model)
            if list(side.value.shape) != shape:
                side = graph.call_function(
                    torch.ops.aten.expand.default, (side, shape)
                )
                propagate_shape(side, model)
            if side.value.dtype != dtype:
                side = graph.call_function(
                    torch.ops.aten._to_copy.default, (side,), {"dtype": dtype}
                )
                propagate_shape(side, model)
        node.replace_all_uses_with(side)
        graph.erase_node(node)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return model


def remove_prunable_ops(model: GraphModule) -> None:
    """Delete identity ops — a full ``slice``, an ``expand`` to its input's
    shape, a pad of zero width, a same-dtype ``_to_copy`` (see
    ``is_prunable_op``) — by rewiring each to its input, and each attention
    nothing reads.  They survive fusion (identity ops have users, so
    dead-code elimination skips them; an attention is tagged
    nondeterministic for its dropout, so it skips that too); dropping them
    shrinks the graph every later pass must walk.
    """
    graph = model.graph
    removed = 0
    for n in list(graph.nodes):
        if is_prunable_op(n):
            n.replace_all_uses_with(n.all_input_nodes[0])
            graph.erase_node(n)
            removed += 1
    dead = [
        n
        for n in graph.nodes
        if n.target in FLASH_ATTENTION_OPS and not n.users
    ]
    for n in dead:
        graph.erase_node(n)
    if dead:
        # The operands only the attention read.
        graph.eliminate_dead_code()
        removed += len(dead)
    if removed:
        graph.lint()
        model.recompile()
    logger.debug("[transform] removed %d prunable ops", removed)


_FOLDS = (
    torch.ops.aten.sum.dim_IntList,
    torch.ops.aten.mean.dim,
    torch.ops.aten.prod.dim_int,
    torch.ops.aten.amax.default,
    torch.ops.aten.amin.default,
)


def drop_folds_of_one_element(model: GraphModule) -> None:
    """Replace each sum, mean, product, maximum or minimum over dims of one
    element by its operand, reshaped if these dims go.  One that also casts
    stays."""
    graph = model.graph
    for node in list(graph.nodes):
        if node.target not in _FOLDS:
            continue
        source = node.args[0]
        if (
            source.value.dtype != node.value.dtype
            or source.value.numel() != node.value.numel()
        ):
            continue
        if source.value.shape != node.value.shape:
            with graph.inserting_before(node):
                source = graph.call_function(
                    torch.ops.aten.reshape.default,
                    (source, list(node.value.shape)),
                )
            propagate_shape(source, model)
        node.replace_all_uses_with(source)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


_SPLIT = torch.ops.aten.split_with_sizes.default
_SLICE = torch.ops.aten.slice.Tensor


def slice_split_pieces(
    model: GraphModule, may_part: Callable[[Node, Node], bool]
) -> None:
    """Rewrite each piece of a ``split_with_sizes`` (a ``chunk``, a
    ``split``), read through its ``getitem``, as the ``slice`` of the
    split's operand it is: its extent along the split dim, starting at the
    sum of the extents ahead of it.  A piece is then a data move like any
    slice, which its reader's load does (op fusion) or which is a window of
    the operand.

    A linear's result cut into equal pieces along its features (the last
    dim) through a per-tensor dequantize (``is_per_tensor_qdq``) the split
    alone reads has each piece cut from the linear's result and then
    dequantized, which a per-tensor dequantize allows, as it computes each
    element from its input's element alone: the linear is then read by
    slices alone, as it must be to stack its pieces (op fusion).
    Any other dequantize stays whole, so the GEMM it reads may apply it to
    each partial sum along K.

    Args:
        model: The graph module, rewritten in place.
        may_part: The target's ``Backend.may_part``.
    """
    graph = model.graph
    for split in graph.find_nodes(op="call_function", target=_SPLIT):
        source = split.args[0]
        dim = get_arg_value(split, 2, "dim", 0) % source.value.dim()
        extents = [piece.shape[dim] for piece in split.value]
        dequantize = None
        if (
            source.target is _DEQUANTIZE
            and is_per_tensor_qdq(source)
            and len(source.users) == 1
            and isinstance(source.args[0], Node)
            and is_linear(source.args[0])
            and may_part(source.args[0], source)
            and dim == source.value.dim() - 1
            and len(set(extents)) == 1
        ):
            dequantize, source = source, source.args[0]
        for piece in list(split.users):
            index = piece.args[1] % len(extents)
            start = sum(extents[:index])
            with graph.inserting_before(piece):
                window = graph.call_function(
                    _SLICE, (source, dim, start, start + extents[index])
                )
                if dequantize is None:
                    window.meta = dict(piece.meta)
                    cut = window
                else:
                    if "dtype" in source.meta:
                        window.meta["dtype"] = source.meta["dtype"]
                    propagate_shape(window)
                    cut = graph.call_function(
                        _DEQUANTIZE,
                        (window, *dequantize.args[1:]),
                        dict(dequantize.kwargs),
                    )
                    cut.meta = dict(piece.meta)
            propagate_shape(cut)
            piece.replace_all_uses_with(cut)
            graph.erase_node(piece)
        graph.erase_node(split)
        if dequantize is not None:
            graph.erase_node(dequantize)
    graph.lint()
    model.recompile()


def match_and_fuse_rms_norm(
    model: GraphModule,
    rms_norm: torch.nn.Module,
    example_input,
    convert_scalars_to_attrs=False,
):
    """Fuse each decomposed RMSNorm in ``model`` into one ``aten.rms_norm``.

    The pattern is ``rms_norm`` traced to ATen; literals must match, so a
    match carries the module's eps, which the fused op takes.  The fused
    op's weight is what the pattern scales the normalized input by: the
    ``weight`` itself, or an expression of it (Gemma's ``1 + weight``) cast
    to the input's dtype, which constant folding later collapses.

    Args:
        model: The graph to rewrite.
        rms_norm: An RMSNorm module of the model (e.g. ``LlamaRMSNorm``),
            with a ``weight`` and a ``variance_epsilon`` or ``eps``.
        example_input: Inputs to trace ``rms_norm`` with.
        convert_scalars_to_attrs: Turn the pattern's scalars into attributes
            before matching.
    """
    original_graph = model.graph

    pattern = get_aten_graph_module(rms_norm, example_input)
    if convert_scalars_to_attrs:
        convert_scalar_args_to_attrs(pattern)
    pattern_graph = pattern.graph

    matcher = SubgraphMatcher(
        pattern_graph,
        match_output=False,
        match_placeholder=False,
        remove_overlapping_matches=True,
        ignore_literals=False,
    )
    _matches: List[InternalMatch] = matcher.match(original_graph)
    logger.info(f"Found {len(_matches)} matches")

    # The scale is the operand of the last multiply that descends from the
    # weight; the other operand is the normalized input.
    from_weight = set()
    scale = None
    for n in pattern_graph.nodes:
        if n.target == "weight" or from_weight & set(n.all_input_nodes):
            from_weight.add(n)
        if n.target is torch.ops.aten.mul.Tensor:
            weighted = [a for a in n.args if a in from_weight]
            if len(weighted) == 1:
                scale = weighted[0]
    x = next(n for n in pattern_graph.nodes if n.op == "placeholder")
    cast = scale.meta["val"].dtype != x.meta["val"].dtype
    eps = getattr(rms_norm, "variance_epsilon", None) or rms_norm.eps

    for match in _matches:
        input_node = match.placeholder_nodes[0]
        output_node = match.returning_nodes[0]
        input_val = input_node.meta["val"]
        weight = match.nodes_map[scale]
        with original_graph.inserting_before(output_node):
            if cast:
                weight = original_graph.call_function(
                    torch.ops.aten.to.dtype, (weight, input_val.dtype)
                )
                propagate_shape(weight, model)
            new_node = original_graph.call_function(
                torch.ops.aten.rms_norm.default,
                (input_node, [input_val.shape[-1]], weight, eps),
            )

        output_node.replace_all_uses_with(new_node)
        original_graph.erase_node(output_node)

        new_node.meta = output_node.meta

    original_graph.lint()
    original_graph.eliminate_dead_code()
    model.recompile()


def _maker(node, *targets):
    """The op that makes ``node``, casts between floats skipped, if it is one
    of ``targets`` and nothing else reads what it gives; else None."""
    while isinstance(node, Node) and len(node.users) == 1:
        if node.target in targets:
            return node
        if not is_float_cast(node):
            return None
        node = node.args[0]
    return None


def _uncast(node):
    """What ``node`` is a cast between floats of, else ``node``."""
    while is_float_cast(node):
        node = node.args[0]
    return node


def _normalized_shape(source, factor):
    """``(normalized shape, eps)`` if ``factor`` is
    ``rsqrt(mean(source ** 2) + eps)`` over the last dims, else None."""
    root = _maker(factor, torch.ops.aten.rsqrt.default)
    if root is None:
        return None
    shifted = _maker(
        root.args[0],
        torch.ops.aten.add.Tensor,
        torch.ops.aten.add.Scalar,
    )
    if shifted is None or isinstance(shifted.args[1], Node):
        return None
    mean = _maker(shifted.args[0], torch.ops.aten.mean.dim)
    if mean is None or not get_arg_value(mean, 2, "keepdim", False):
        return None
    square = _maker(mean.args[0], torch.ops.aten.pow.Tensor_Scalar)
    if square is None or square.args[1] != 2:
        return None
    if _uncast(square.args[0]) is not _uncast(source):
        return None
    shape = source.value.shape
    dims = sorted(dim % len(shape) for dim in mean.args[1])
    if not dims or dims != list(range(len(shape) - len(dims), len(shape))):
        return None
    return list(shape[-len(dims) :]), shifted.args[1]


def _scale_behind(product, shape):
    """``(multiply, scale)`` if all that reads ``product`` is a multiply with
    a stored tensor of ``shape``, else None."""
    if len(product.users) != 1:
        return None
    (reader,) = product.users
    if reader.target is not torch.ops.aten.mul.Tensor:
        return None
    scale = next((arg for arg in reader.args if arg is not product), None)
    if not isinstance(scale, Node) or _uncast(scale).op != "get_attr":
        return None
    if [*scale.shape] != shape or reader.value.dtype != product.value.dtype:
        return None
    return reader, scale


def fuse_rms_norms(model: GraphModule) -> None:
    """Write each ``x * (mean(x ** 2) + eps) ** -0.5`` over the last dims of
    ``x`` as one ``aten.rms_norm``, with the stored tensor that scales it as
    its weight, also with casts between floats in it.  One whose parts
    something else reads stays, such as a training step's, whose backward
    reads them."""
    graph = model.graph
    for product in graph.find_nodes(
        op="call_function", target=torch.ops.aten.mul.Tensor
    ):
        for source, factor in (product.args, product.args[::-1]):
            if not (isinstance(source, Node) and isinstance(factor, Node)):
                continue
            found = _normalized_shape(source, factor)
            if found is None or source.value.dtype != product.value.dtype:
                continue
            shape, eps = found
            last, scale = _scale_behind(product, shape) or (product, None)
            with graph.inserting_before(last):
                norm = graph.call_function(
                    torch.ops.aten.rms_norm.default, (source, shape, scale, eps)
                )
            propagate_shape(norm, model)
            last.replace_all_uses_with(norm)
            break
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()


def _get_im2col_gemm_pattern(
    output_shape: Tuple[int],
    stride: Union[int, Tuple[int]] = 1,
    padding: Union[int, Tuple[int]] = 0,
    dilation: Union[int, Tuple[int]] = 1,
    groups: int = 1,
):

    def _im2col_gemm_pattern(
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor = None,
    ) -> Tuple[torch.Tensor]:
        inp_unf = F.unfold(input, weight.shape[-2:], dilation, padding, stride)
        wt = weight.reshape(weight.size(0), -1)
        out_unf = F.linear(inp_unf.transpose(-1, -2), wt, bias)
        out = out_unf.transpose(-1, -2).view(*output_shape)
        return out

    def _grouped_pattern(input, weight, bias=None):
        patches = F.unfold(input, weight.shape[-2:], dilation, padding, stride)
        patches = patches.view(output_shape[0], groups, -1, patches.shape[-1])
        by_group = weight.reshape(groups, weight.shape[0] // groups, -1)
        out = patches.transpose(-1, -2) @ by_group.transpose(-1, -2)
        out = out.transpose(-1, -2).reshape(*output_shape)
        return out if bias is None else out + bias.view(-1, 1, 1)

    return WrapperModule(
        _im2col_gemm_pattern if groups == 1 else _grouped_pattern
    )


def _shape(node: Node):
    """The shape that capture or propagation recorded; None for none."""
    if node.meta and "val" in node.meta:
        return node.meta["val"].shape
    return getattr(node, "shape", None)


def _dtype(model: GraphModule, node: Node) -> torch.dtype:
    if node.op == "get_attr":
        return fetch_attr(model, node.target).dtype
    if node.meta and "val" in node.meta:
        return node.meta["val"].dtype
    return node.value.dtype


def _im2col_gemm(model: GraphModule, node: Node, stores_weight: bool) -> None:
    """Rewrite the conv2d ``node`` into im2col and a GEMM, one for each group.

    The weight of a GEMM of one group is the conv's, reshaped to
    ``[out, in x kh x kw]``: by the graph, or, with ``stores_weight``, once if
    it is a parameter, which then takes no gradient.  The chain of single-input
    elementwise ops the conv's output alone feeds moves ahead of the reshape
    back to the conv's layout, onto the GEMM's output, so it can ride the GEMM.
    """
    graph = model.graph
    elementwise = CORE_ELEMENTWISE | KEPT_ELEMENTWISE
    input_node, weight_node = node.args[:2]
    bias_node = get_arg_value(node, 2, "bias")
    stride, padding, dilation = (
        get_arg_value(node, 3, "stride", 1),
        get_arg_value(node, 4, "padding", 0),
        get_arg_value(node, 5, "dilation", 1),
    )
    input_shape, weight_shape = _shape(input_node), _shape(weight_node)
    output_shape = _shape(node)
    logger.info(f"Replacing Conv2d node {node} with Im2col + GEMM")

    # The pattern is traced on operands of the conv's own dtypes, so each
    # op it brings computes in the model's dtype as the conv did.
    _example_inputs = (
        torch.randn(input_shape, dtype=_dtype(model, input_node)),
        torch.randn(weight_shape, dtype=_dtype(model, weight_node)),
        (
            torch.randn((weight_shape[0],), dtype=_dtype(model, bias_node))
            if bias_node is not None
            else None
        ),
    )

    groups = get_arg_value(node, 6, "groups", 1)
    match_pattern = _get_im2col_gemm_pattern(
        output_shape, _pair(stride), _pair(padding), _pair(dilation), groups
    )
    match_pattern = _get_aten_graph_module_for_pattern(
        match_pattern,
        _example_inputs,
    )

    val_maps = {}
    output = replace_node_with_graph_module(
        model, node, match_pattern, val_maps
    )[0]
    graph.erase_node(node)
    if groups > 1:
        return

    # The pattern's bias stands for nothing where the conv has none.
    made = [n for n in val_maps.values() if n is not None]
    linear_node = next(filter(is_gemm_op, made))
    if stores_weight and weight_node.op == "get_attr":
        # Fold the weight's view into a reshaped copy of the parameter.
        view_node = linear_node.args[1]
        assert is_view(view_node)

        val = fetch_attr(model, weight_node.target).detach()
        val = val.reshape(val.size(0), -1)

        with graph.inserting_before(view_node):
            new_weight = create_getattr_from_value(
                model, graph, f"{weight_node.target}_im2col", val
            )

        propagate_shape(new_weight, model)
        view_node.replace_all_uses_with(new_weight)

    # The chain moves while each op reads nothing but the one before it
    # (another operand is in the conv's layout) and each op but the last
    # has one reader; the last one's readers read the result back in the
    # conv's layout.  The graph is not lowered to Voyager's op set yet,
    # so an activation may still be in place (``relu_``): classify its
    # out-of-place twin.
    chain = []
    last = output
    while len(last.users) == 1:
        user = next(iter(last.users))
        if (
            out_of_place(user.target) not in elementwise
            or len(user.all_input_nodes) != 1
        ):
            break
        chain.append(user)
        last = user

    if not chain:
        return

    last.replace_all_uses_with(output)
    linear_node.replace_all_uses_with(last)
    chain[0].replace_input_with(output, linear_node)
    for n in reversed(chain):
        linear_node.append(n)


def replace_conv2d_with_im2col(
    model: GraphModule, pe_array_size: Tuple[int, int]
):
    """Rewrite each single-group conv2d of ``model`` that reads fewer input
    channels than the PE array has rows into im2col and a GEMM.

    The matrix unit unrolls a conv's input channels, its reduction, over the
    array's rows (``pe_array_size[0]``; its columns take the output
    channels), so a conv with fewer input channels leaves rows idle, while
    the GEMM reduces over ``channels x kernel height x kernel width``.  A
    grouped conv is kept: its groups' GEMMs are no one ``linear``.  So is a
    conv whose input or output shape is not recorded.

    Args:
        model: The export graph module, before quantization; rewritten in
            place.
        pe_array_size: The PE array's ``(rows, columns)``.

    Returns:
        ``model``.
    """
    return _replace_convs(
        model,
        lambda conv: get_arg_value(conv, 6, "groups", 1) == 1
        and _shape(conv.args[0])[1] < pe_array_size[0],
        stores_weight=True,
    )


def replace_unrun_convs(model: GraphModule, runs_conv) -> GraphModule:
    """The same for each conv2d that the target's array does not run, one of
    several groups too.  A parameter stays the GEMM's weight, so that a training
    step reaches it.

    Args:
        model: The export graph module, before quantization; rewritten in
            place.
        runs_conv: The target's ``Backend.runs_conv``.

    Returns:
        ``model``.
    """
    return _replace_convs(
        model, lambda conv: not runs_conv(conv), stores_weight=False
    )


def _replace_convs(
    model: GraphModule, is_chosen, stores_weight: bool
) -> GraphModule:
    """``_im2col_gemm`` for each conv2d that ``is_chosen``."""
    for node in list(model.graph.nodes):
        if (
            node.target is torch.ops.aten.conv2d.default
            and _shape(node.args[0]) is not None
            and _shape(node) is not None
            and is_chosen(node)
        ):
            _im2col_gemm(model, node, stores_weight)
    model.graph.eliminate_dead_code()
    model.graph.lint()
    model.recompile()
    return model


def extract_input_preprocessor(model: GraphModule, input_name=None):
    """
    Extract the input preprocessing operations from the given FX GraphModule
    and create a separate GraphModule.

    Args:
        model (GraphModule): The FX graph module to transform.
        input_name: Target of the placeholder to peel preprocessing from.
            Defaults to the first placeholder (the activation input); pass
            e.g. ``"attention_mask"`` to extract that input's quantize.

    Returns:
        GraphModule: The transformed FX graph module with the input
            preprocessor extracted.
    """
    placeholder = next(
        iter(
            n
            for n in model.graph.nodes
            if n.op == "placeholder"
            and (input_name is None or n.target == input_name)
        )
    )
    preprocess_nodes = [placeholder]

    user = next(iter(placeholder.users))

    while is_nop(user) or user.target in [
        torch.ops.aten.permute.default,
        torch.ops.aten.im2col.default,
        torch.ops.aten.constant_pad_nd.default,
        torch.ops.quantized_ops.quantize.default,
    ]:
        preprocess_nodes.extend(
            n for n in user.all_input_nodes if n not in preprocess_nodes
        )
        preprocess_nodes.append(user)
        user = next(iter(user.users))

    m = torch.nn.Module()

    new_graph = torch.fx.Graph()
    value_remap = {}
    for node in preprocess_nodes:
        if node.op == "placeholder":
            value_remap[node] = new_graph.placeholder(node.name)
        else:
            value_remap[node] = new_graph.node_copy(
                node, lambda n: value_remap[n]
            )

            if node.op == "get_attr":
                param = fetch_attr(model, node.target)
                m.register_buffer(node.target, param)
    new_graph.output(value_remap[preprocess_nodes[-1]])
    new_graph.lint()
    new_graph.print_tabular()

    with model.graph.inserting_before(placeholder):
        new_placeholder = model.graph.placeholder(
            f"{placeholder.name}_preprocess"
        )
    preprocess_nodes[-1].replace_all_uses_with(new_placeholder)

    new_placeholder.meta["dtype"] = preprocess_nodes[-1].meta.get("dtype")
    set_node_value(new_placeholder, preprocess_nodes[-1].value)

    model.graph.lint()
    model.graph.eliminate_dead_code()
    # Placeholder node needs to be manually erased
    model.graph.erase_node(placeholder)
    model.recompile()
    return model, GraphModule(m, new_graph)


# The size queries a dynamic-shape export inserts for a dimension it does
# not know at trace time.
_SIZE_QUERIES = (
    torch.ops.aten.sym_size.int,
    torch.ops.aten.sym_stride.int,
    torch.ops.aten.sym_numel.default,
)


def specialize_symbolic_sizes(model: GraphModule):
    """Replace every size the graph reads at run time by the example's.

    A graph exported with a dynamic dimension queries that dimension
    (``sym_size.int``) and passes the result to ``arange`` and to ``view`` /
    ``reshape`` / ``expand`` shape lists.  The lowering plans for one shape,
    the example's, which shape propagation has just recorded as the query's
    ``.value``; this pass writes that value into every user as a literal and
    erases the query, so the graph reads as a static export.  Scalar
    arithmetic on such sizes (an ``operator.mul`` on SymInts) is specialized
    the same way once its operands are all literals.  A graph with no size
    query is left as it is; a node's ``meta["val"]`` keeps the symbolic
    shape export gave it.

    Args:
        model: The graph module to rewrite in place, shape-propagated on
            concrete inputs.
    """
    graph = model.graph
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target not in _SIZE_QUERIES and node.all_input_nodes:
            continue
        if not isinstance(node.value, (int, float)):
            continue
        node.replace_all_uses_with(node.value)
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def drop_empty_cat_operands(model: GraphModule):
    """Remove from each ``cat`` the operands it joins nothing from.

    An operand that holds no element adds nothing to the result: one of no
    extent along the joined dim (a slice that ends where it starts, as the
    tokens before the first of a one-token step), or the 1-D tensor of shape
    ``(0,)`` ``torch.cat`` skips beside tensors of another rank (a cache
    that starts as ``torch.tensor([])``).  Each ``cat`` whose result is not
    1-D drops such operands, and one left with a single operand is replaced
    by it, so no buffer is filled with a copy of that operand.  A ``cat``
    whose result's dtype a dropped operand alone gives, one that joins only
    empty operands, and a 1-D ``cat`` are left as they are.

    Args:
        model: The graph module to rewrite in place, shape-propagated.
    """
    graph = model.graph
    for node in list(graph.nodes):
        if node.target is not torch.ops.aten.cat.default:
            continue
        if len(node.shape) == 1:
            continue
        operands = list(node.args[0])
        joined = [o for o in operands if 0 not in tuple(o.shape)]
        if not joined or len(joined) == len(operands):
            continue
        if any(o.value.dtype != node.value.dtype for o in joined):
            continue
        if len(joined) == 1:
            node.replace_all_uses_with(joined[0])
            graph.erase_node(node)
        else:
            node.update_arg(0, joined)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()


def _cat_dim(node: Node) -> int:
    """The dim ``node``, a ``cat``, joins along, counted from the front."""
    return get_arg_value(node, 1, "dim", 0) % len(node.shape)


def cast_cat_pieces(model: GraphModule) -> None:
    """Cast each piece of a ``cat`` that has another dtype than the ``cat`` to
    that dtype, as the ``cat`` does without saying so.  A kernel then runs the
    cast like any other, and no copy of a piece has to change its dtype.

    Args:
        model: The graph, shape-propagated; rewritten in place.
    """
    graph = model.graph
    for node in graph.find_nodes(
        op="call_function", target=torch.ops.aten.cat.default
    ):
        dtype = node.value.dtype
        pieces = []
        for piece in node.args[0]:
            if piece.value.dtype != dtype:
                with graph.inserting_before(node):
                    piece = graph.call_function(
                        torch.ops.aten._to_copy.default,
                        (piece,),
                        {"dtype": dtype},
                    )
                propagate_shape(piece, model)
            pieces.append(piece)
        if pieces != list(node.args[0]):
            node.update_arg(0, pieces)
    graph.lint()
    model.recompile()


def flatten_nested_cats(model: GraphModule) -> None:
    """Join the pieces of each ``cat`` that is a piece of another ``cat``
    along the same dim straight into the outer one.

    ``cat([a, cat([b, c])])`` becomes ``cat([a, b, c])``, so whatever takes
    the outer cat's pieces (a kernel's load, a pass writing into the cat's
    buffer) meets the leaf pieces.  An inner cat other ops read stays for
    them.  An inner cat whose pieces' dtype differs from the outer cat's is
    kept as a piece: joining its pieces would change the dtype they are
    promoted to.

    Args:
        model: The graph, shape-propagated; rewritten in place.
    """
    graph = model.graph
    inner_cats = set()
    for node in graph.find_nodes(
        op="call_function", target=torch.ops.aten.cat.default
    ):
        dim = _cat_dim(node)
        pieces = []
        for piece in node.args[0]:
            if (
                piece.target is torch.ops.aten.cat.default
                and len(piece.shape) == len(node.shape)
                and _cat_dim(piece) == dim
                and all(
                    p.value.dtype == node.value.dtype for p in piece.args[0]
                )
            ):
                pieces.extend(piece.args[0])
                inner_cats.add(piece)
            else:
                pieces.append(piece)
        if len(pieces) != len(node.args[0]):
            node.update_arg(0, pieces)
    if not inner_cats:
        return
    for cat in inner_cats:
        if not cat.users:
            graph.erase_node(cat)
    graph.lint()
    model.recompile()


def _written_in_place(node: Node) -> bool:
    """Whether an op writes ``node``'s tensor in place, directly or through
    a view of it."""
    frontier = [node]
    while frontier:
        name = frontier.pop()
        for user in name.users:
            if name in written_operands(user):
                return True
            if viewed_root(user) is not user and user.args[0] is name:
                frontier.append(user)
    return False


# ``meta`` key of a producer graph's node: the model node it stands for.
_ORIGIN = "producer_origin"


def _producer_graph(node: Node, producers: Dict[Node, Graph]) -> Graph:
    """The graph computing ``node``'s constant from the model's own buffers:
    ``node`` over its inputs, each a ``get_attr`` of an original buffer or
    the copied-in producer of a constant this pass folded earlier."""
    graph = Graph()
    remap = {}
    # Two inputs folded from one earlier constant each carry its producer:
    # a node is copied once, by the model node it stands for
    # (``_ORIGIN``), or a chain of constants would grow with every path
    # through it.
    made = {}
    for inp in node.all_input_nodes:
        src = producers.get(inp)
        if src is None:
            origin = ("get_attr", inp.target)
            if origin not in made:
                made[origin] = graph.get_attr(inp.target)
                made[origin].meta[_ORIGIN] = origin
                if OWNER in inp.meta:
                    made[origin].meta[OWNER] = inp.meta[OWNER]
            remap[inp] = made[origin]
            continue
        local = {}
        for n in src.nodes:
            if n.op == "output":
                remap[inp] = local[n.args[0]]
                break
            origin = n.meta.get(_ORIGIN)
            if origin is None or origin not in made:
                copy = graph.node_copy(n, lambda x: local[x])
                if origin is not None:
                    made[origin] = copy
                local[n] = copy
            else:
                local[n] = made[origin]
    result = graph.node_copy(node, lambda x: remap[x])
    result.meta[_ORIGIN] = ("node", node.name)
    graph.output(result)
    return graph


# What each result of a weight's quantize holds, in order, by op name: its
# folded constants are named for it as convert names a linear's stored
# weight (``_scale``, ``_zero_point``, ``_<codes dtype>``).
_QUANTIZE_RESULTS = {
    "quantize_mx": ("scale", "codes"),
    "quantize_affine": ("scale", "zero_point", "codes"),
}


def _folded_name(node: Node, inputs: List[Node], results: dict) -> str:
    """The name of the constant ``node`` folds to: its first input's, with
    ``_folded``.  A result of an op of several results is named after the
    op's first input; a quantize's results by what each holds
    (``_QUANTIZE_RESULTS``)."""
    source = inputs[0] if inputs else None
    suffix = "_folded"
    if node.target is operator.getitem and source in results:
        op, index = source, node.args[1]
        source = op.all_input_nodes[0] if op.all_input_nodes else None
        roles = _QUANTIZE_RESULTS.get(op_name(op), ())
        role = roles[index] if index < len(roles) else None
        if role == "codes" and isinstance(node.meta.get("dtype"), str):
            suffix = "_" + node.meta["dtype"]
        elif role in ("scale", "zero_point"):
            suffix = "_" + role
    name = "const" if source is None else str(source.target)
    return re.sub(r"_folded(_\d+)?$", "", name) + suffix


# Ops that give their first operand with a part of it replaced or added to.
_UPDATES = (
    torch.ops.aten.index_put.default,
    torch.ops.aten.select_scatter.default,
    torch.ops.aten.slice_scatter.default,
)


def _is_filled_in(node) -> bool:
    """Whether ``node`` is a ``full`` that only updates start from, as an
    embedding's gradient from zeros: it is filled where they write, where a
    constant would be stored and copied there."""
    return node.target is torch.ops.aten.full.default and all(
        user.target in _UPDATES and node not in user.args[1:]
        for user in node.users
    )


def fold_constant_generators(model: GraphModule, unit_of=None):
    """Constant-fold ``call_function`` nodes whose inputs are all constants:
    input-free generators (``arange`` / ``zeros`` / …) and, transitively, any op
    fed only by already-folded constants — so a whole constant subgraph (e.g.
    RoPE's ``arange -> … -> cos/sin`` position setup) collapses to one
    ``get_attr`` buffer and is not lowered or scheduled as a compute op.

    Walking in program order, a node is constant iff every FX-Node input is a
    ``get_attr`` (an initial buffer or one this pass just created) that the
    graph never writes, and nothing writes the node's own value in place.  A
    ``full_like`` reads only its input's shape, so it becomes a ``full`` of
    that shape first.  A constant is evaluated by the shape-propagation
    rule: real when it descends from parameters alone, a fake stand-in when
    it descends from a generator, as a causal mask does.  Either way the
    chain that produced it is kept on the new ``get_attr`` node as
    ``meta['producer']``, a graph over the model's own buffers, so a real
    run can compute the tensor when it needs it.  A buffer this pass created
    is deleted as soon as its last reader folds; its producer lives on
    inside its readers'.  An op of several results (a block quantize of a
    weight read through a view or a cast) folds one result at a time, where
    a ``getitem`` picks it (``_folded_name``).  A dequantize is kept, and
    so is a quantize ``convert_pt2e`` left on a weight it quantizes every
    run (``RUN_TIME_WEIGHT_QUANTIZE``).

    An ``expand`` stays too, as its copies would have to be stored, and so
    does what a unit computes from it, and a ``full`` that only updates start
    from (``_is_filled_in``).  An op that no unit computes is folded behind them
    all the same: the angles of a grid's positions, say, whose cosines the CPU
    would take in every run.

    Args:
        model: The graph to fold, in place.
        unit_of: The target's ``Backend.unit_of``; None folds nothing behind
            an ``expand``.

    Returns:
        The ``get_attr`` nodes left that the graph never writes.
    """
    graph = model.graph
    # A buffer a program of the set writes -- a KV cache, or a ``cond``
    # operand -- is not a constant: what reads it must run every step.
    written = state_buffers(model)
    constants = {
        n for n in graph.nodes if n.op == "get_attr" and n.target not in written
    }
    # A constant an earlier call folded is computed by its own producer, so
    # one folded from it here chains that producer, not its stand-in.
    producers: Dict[Node, Graph] = {
        n: n.meta["producer"].graph
        for n in constants
        if n.meta.get("producer") is not None
    }

    # An op of several results whose inputs are all constants -> its
    # results, computed once; each is folded where a ``getitem`` picks it.
    results: Dict[Node, tuple] = {}
    # The expands and the ops behind them that stay: constant, but not stored.
    spread = set()

    def resolve(n: Node):
        if n in results:
            return results[n]
        return fetch_attr(model, n.target)

    def drop_unread(n: Node):
        """Erase ``n``, a constant this pass made, once nothing reads it,
        and so in turn each such constant it read."""
        if n not in producers or n.users:
            return
        inputs = n.all_input_nodes
        if n.op == "get_attr":
            delattr(model, n.target)
        graph.erase_node(n)
        del producers[n]
        constants.discard(n)
        results.pop(n, None)
        for inp in inputs:
            drop_unread(inp)

    for node in list(graph.nodes):
        if node.target is torch.ops.aten.full_like.default:
            value = node.value
            with graph.inserting_before(node):
                full = graph.call_function(
                    torch.ops.aten.full.default,
                    (list(value.shape), node.args[1]),
                    {"dtype": value.dtype, "device": value.device},
                )
            propagate_shape(full, model)
            node.replace_all_uses_with(full)
            graph.erase_node(node)
            node = full
        if node.op != "call_function" or any(
            inp not in constants for inp in node.all_input_nodes
        ):
            continue
        # Folding a dequantize offsets the benefit of quantizing the params.
        if node.target is torch.ops.quantized_ops.dequantize.default:
            continue
        # A weight convert left to run time stays quantized at run time.
        if node.meta.get(RUN_TIME_WEIGHT_QUANTIZE):
            continue
        value = getattr(node, "value", None)
        if isinstance(value, (tuple, list)):
            if node.users and all(
                user.target is operator.getitem for user in node.users
            ):
                producer = _producer_graph(node, producers)
                try:
                    results[node] = run_op(
                        node.target,
                        map_arg(node.args, resolve),
                        map_arg(node.kwargs, resolve),
                    )
                except VALUE_DEPENDENT_SHAPE:
                    results[node] = GraphModule(model, producer)()
                producers[node] = producer
                constants.add(node)
            continue
        if not isinstance(value, torch.Tensor):
            continue
        # A value written in place changes every run: folded, the write
        # would accumulate in the buffer that holds it.
        if _written_in_place(node):
            continue
        args = map_arg(node.args, resolve)
        kwargs = map_arg(node.kwargs, resolve)
        inputs = node.all_input_nodes
        # Folding a real expand materializes the replication it stands for,
        # which bufferization would otherwise absorb into indexing; one that
        # only fills in ``-1`` dims is a view of its input and folds through.
        is_spread = (
            node.target is torch.ops.aten.expand.default
            and node.value.shape != node.args[0].value.shape
        ) or _is_filled_in(node)
        if is_spread or not spread.isdisjoint(inputs):
            if unit_of is None:
                continue
            is_spread = is_spread or is_view(node)
            if is_spread or not unit_of(node).unsupported:
                results[node] = run_op(node.target, args, kwargs)
                producers[node] = _producer_graph(node, producers)
                constants.add(node)
                spread.add(node)
                continue
        producer = _producer_graph(node, producers)
        try:
            const = run_op(node.target, args, kwargs)
        except VALUE_DEPENDENT_SHAPE:
            # A stand-in has no values to size the result by (a boolean
            # mask's ``index``): the constant is computed now.
            const = GraphModule(model, producer)()
        prefix = _folded_name(node, inputs, results)
        with graph.inserting_before(node):
            attr = create_getattr_from_value(
                model, graph, prefix, const, GraphModule(model, producer)
            )
        attr.meta["dtype"] = node.meta.get("dtype")
        set_node_value(attr, const)
        node.replace_all_uses_with(attr)
        graph.erase_node(node)
        constants.add(attr)
        producers[attr] = producer
        for inp in inputs:
            drop_unread(inp)

    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()
    return constants - spread


def tabulate_unsupported_ops(model: GraphModule, unit_of):
    """Fold constants (``fold_constant_generators``), then fold each op no
    unit computes (``OpUnit.unsupported``) that is a function of one free
    integer with a known range (``_FreeInteger``), such as a decode step's
    position, over that integer: computed for every value in the range
    into a constant table whose row ``v - low`` is the op's result at
    ``v``, which the program reads in its place (``_read_row``).  Ops are
    taken in program order, so a later op may be computed from an earlier
    one's table.  An op whose table would hold over ``MAX_TABLE_BYTES`` is
    left to the CPU, as are a carried integer, an integer op and scalar
    work (``OpUnit.unsupported``): index arithmetic and one-element ops
    are the control CPU's own work, which a table would only slow.

    Args:
        model: The graph to fold, in place.
        unit_of: The target's ``Backend.unit_of``.
    """
    constants = fold_constant_generators(model, unit_of)
    free = _FreeInteger(model, constants)
    # A node the fold left though it reads only constants is no function
    # of an integer.
    for node in model.graph.nodes:
        if node.op != "call_function" or not constants.issuperset(
            node.all_input_nodes
        ):
            free.track(node)
    free.tabulate(unit_of)
    model.graph.eliminate_dead_code()
    model.recompile()


# The largest table made for one op; an op whose table would be larger is
# left to the CPU.
MAX_TABLE_BYTES = 1 << 20
# How many rows of a table one run computes.
ROWS_AT_ONCE = 2048
# Ops whose result holds values of their first operand, rearranged or a
# subset of them: when every element of the operand equals one value, so
# does every element of the result.
_VALUE_KEEPING_OPS = frozenset(
    {
        "view",
        "reshape",
        "unsqueeze",
        "squeeze",
        "expand",
        "permute",
        "clone",
        "alias",
        "lift_fresh_copy",
        "select",
        "slice",
        "_local_scalar_dense",
    }
)
# The integers a cast keeps an integer's value in.
_WIDE_INTEGERS = (torch.int32, torch.int64)
# Ops whose operand indexes a buffer dim: the position of the buffer, of
# the dim and of the index among their arguments.  Not ``embedding``: a
# token has a range too, but a table of what follows from it would hold a
# row for each word of the vocabulary.
_INDEXING_OPS = {
    "index_select": (0, 1, 2),
    "gather": (0, 1, 2),
    "select": (0, 1, 2),
}
# The core ATen ``arange``, which starts at its first argument.
_ARANGE = torch.ops.aten.arange.start_step
_INDEX_SELECT = torch.ops.aten.index_select.default
_RESHAPE = torch.ops.aten.reshape.default
_ADD = torch.ops.aten.add.Tensor
_FULL = torch.ops.aten.full.default


class _FreeInteger:
    """The nodes of a graph that are functions of one free integer, and the
    tables ``fold_constant_generators`` folds them into.

    A node *carries* a root's value when every element of it equals that
    one value plus a constant offset: a one-element integer that carries no
    earlier node's value is a root, and a view, an integer cast, a scalar
    read, a ``full``, a ``copy_`` of a carried value and an add of a
    one-valued constant carry it on (``_carried_on``).  A node is a
    function of a root when it carries the root's value or every operand is
    a constant or a function of that root.  The root's range is read off
    the graph (``_value_ranges``): an integer indexing a buffer dim of
    ``n`` elements lies in that dim, and the bound is carried back to the
    root through the monotone integer arithmetic between them.

    Attributes:
        model: The graph module.
        constants: The ``get_attr`` nodes the graph never writes, as the
            fold walk leaves them.
        carried: Each node carrying a root's value -> ``(root, offset)``.
        roots: Each node ``track`` found a function of one root -> the
            root.
        tables: Each read of a table -> ``(table, low)``: its value at
            ``v`` is row ``v - low``.
    """

    def __init__(self, model, constants):
        self.model = model
        self.constants = constants
        self.carried = {}
        self.roots = {}
        self.tables = {}

    def constant(self, node):
        """The real tensor of constant ``node``."""
        return constant_value(self.model, node)

    def track(self, node):
        """Record the root ``node`` is a function of, if any.  Called in
        program order on each node the fold walk does not fold, after the
        constants it reads are folded.  A value written in place, directly
        or through a view, is no function of its operands alone: a table
        of it, or of a reader of it, would miss the write."""
        if _written_in_place(node):
            return
        value = getattr(node, "value", None)
        if node not in self.constants and _is_integer(value):
            found = _carried_on(
                node, self.carried, self.constants, self.constant
            )
            numel = value.numel() if isinstance(value, torch.Tensor) else 1
            if found is None and numel == 1 and node.op != "get_attr":
                found = (node, 0)
            if found is not None:
                self.carried[node] = found
                self.roots[node] = found[0]
                return
        root = _root_of(node, self.roots, self.constants)
        if root is not None:
            self.roots[node] = root

    def tabulate(self, unit_of):
        """Replace each tracked op that no unit computes and whose root has
        a known range by a read of its table, integer ops and ops of
        several results (a ``chunk``, a ``split``) excepted, which are left
        where they run; refuse such an op inside a ``cond`` branch.

        Raises:
            NotImplementedError: An op of a ``cond`` branch is a function
                of a bounded root that no unit computes: tabulating inside
                a branch is not built.
        """
        graph = self.model.graph
        ranges = _value_ranges(
            graph, self.carried, self.constants, self.constant
        )
        for op in list(graph.nodes):
            if op.target is torch.ops.higher_order.cond:
                self._refuse_in_branches(op, ranges, unit_of)
            root = self.roots.get(op)
            if root not in ranges or op in self.carried:
                continue
            # An integer op is index arithmetic, the CPU's own work.
            if _is_integer(op.value) or not unit_of(op).unsupported:
                continue
            low, high = ranges[root]
            result = op.value
            # An op of several results is not converted; its readers may be.
            if not isinstance(result, torch.Tensor):
                continue
            table_bytes = (high - low) * result.numel() * result.element_size()
            if table_bytes > MAX_TABLE_BYTES:
                continue
            batches = torch.arange(low, high).split(ROWS_AT_ONCE)
            rows = torch.cat([self.rows_at(op, batch) for batch in batches])
            with graph.inserting_before(op):
                attr = create_getattr_from_value(
                    self.model, graph, f"{op.name}_table", rows
                )
            attr.meta["dtype"] = op.meta.get("dtype")
            propagate_shape(attr, self.model)
            self.constants.add(attr)
            read = _read_row(self.model, op, attr, root, low)
            self.roots[read] = root
            self.tables[read] = (attr, low)

    def _refuse_in_branches(self, cond, ranges, unit_of):
        """Raise when an op of a branch of ``cond`` is a function of a root
        in ``ranges`` that no unit computes (``tabulate``)."""
        operands = cond.args[3] if len(cond.args) > 3 else ()
        for branch in cond.args[1:3]:
            branch_module = getattr(self.model, branch.target)
            roots = {
                placeholder: self.roots[operand]
                for placeholder, operand in zip(
                    placeholder_nodes(branch_module), operands
                )
                if operand in self.roots
            }
            for op in branch_module.graph.nodes:
                root = _root_of(op, roots, self.constants)
                if root is None:
                    continue
                roots[op] = root
                if (
                    root in ranges
                    and not _is_integer(getattr(op, "value", None))
                    and unit_of(op).unsupported
                ):
                    raise NotImplementedError(
                        f"{op.name} in {cond.name}'s branch {branch.target} "
                        f"is a function of {root.name} that no unit "
                        "computes: tabulating inside a cond branch is not "
                        "built"
                    )

    def rows_at(self, node, values):
        """What ``node`` holds when its root holds each of ``values``,
        stacked: in one batched run, or one by one when an op on the way
        takes the value as a number, which a batch has none of."""
        if self.takes_number(node):
            rows = [self.value_at(node, v, {}) for v in values.tolist()]
            return torch.stack(rows)
        return torch.func.vmap(lambda v: self.value_at(node, v, {}))(values)

    def takes_number(self, node):
        """Whether an op between ``node`` and its root reads the root's value
        as a Python number, such as a slice's start."""
        pending, seen = [node], set()
        while pending:
            node = pending.pop()
            if node in self.carried:
                if not isinstance(node.value, torch.Tensor):
                    return True
            elif not (
                node in seen or node in self.constants or node in self.tables
            ):
                seen.add(node)
                pending += node.all_input_nodes
        return False

    def value_at(self, node, value, computed):
        """What ``node`` holds when its root holds ``value``, each op run as
        the fold runs it (``run_op``) on real tensors.

        Args:
            node: A node ``track`` found a function of one root, or a
                constant.
            value: The root's value, a number or a one-element tensor.
            computed: The nodes already computed at ``value`` -> what they
                hold; filled in.
        """
        if node in computed:
            return computed[node]
        if node in self.tables:
            table, low = self.tables[node]
            result = self.constant(table)[value - low]
        elif node in self.constants:
            result = self.constant(node)
        elif node in self.carried:
            result = _filled(node, value + self.carried[node][1])
        else:
            args, kwargs = map_arg(
                (node.args, node.kwargs),
                lambda a: self.value_at(a, value, computed),
            )
            with materialized_values():
                result = run_op(node.target, args, kwargs)
        computed[node] = result
        return result


def _root_of(node, roots, constants):
    """The root every non-constant operand of ``node`` is a function of
    (``roots``); ``None`` when ``node`` is no ``call_function``, writes in
    place, reads only constants, or reads a value of no root or of two."""
    if node.op != "call_function":
        return None
    schema = getattr(node.target, "_schema", None)
    if schema is not None and schema.is_mutable:
        return None
    found = {
        roots.get(operand)
        for operand in node.all_input_nodes
        if operand not in constants
    }
    if len(found) != 1 or None in found:
        return None
    return found.pop()


def _is_integer(value) -> bool:
    """Is ``value`` an integer tensor or a Python integer?"""
    if isinstance(value, torch.Tensor):
        return not value.is_floating_point() and value.dtype != torch.bool
    return isinstance(value, int) and not isinstance(value, bool)


def _integer_bounds(argument, constants, values):
    """The smallest and largest value of ``argument``, an integer literal or
    a constant ``get_attr`` (``values`` gives its tensor); ``None`` for
    anything else."""
    if isinstance(argument, Node):
        if argument not in constants:
            return None
        argument = values(argument)
    if not _is_integer(argument):
        return None
    if not isinstance(argument, torch.Tensor):
        return argument, argument
    if argument.numel() == 0:
        return None
    return int(argument.min()), int(argument.max())


def _added_constant(node, constants, values):
    """``(operand, constant bounds)`` when ``node`` adds an integer constant
    to ``operand`` (``operand + c`` or ``c + operand``) or subtracts one
    from it (``operand - c``, bounds negated); ``None`` otherwise."""
    if node.op != "call_function" or len(node.args) < 2:
        return None
    name = op_name(node)
    if name not in ("add", "sub") or node.kwargs.get("alpha", 1) != 1:
        return None
    first, second = node.args[:2]
    pairs = [(first, second)]
    if name == "add":
        pairs.append((second, first))
    for operand, other in pairs:
        if not isinstance(operand, Node) or operand in constants:
            continue
        bounds = _integer_bounds(other, constants, values)
        if bounds is None:
            continue
        if name == "sub":
            bounds = (-bounds[1], -bounds[0])
        return operand, bounds
    return None


def _carried_on(node, carried, constants, values):
    """``(root, offset)`` of the value ``node`` carries on from an operand
    (``_FreeInteger``), or ``None``."""
    if node.op != "call_function" or not node.args:
        return None
    name = op_name(node)
    source = node.args[0]
    if name == "copy" or node.target is _FULL:
        source = node.args[1]
    wide = getattr(node.value, "dtype", torch.int64) in _WIDE_INTEGERS
    if source in carried and (
        name in _VALUE_KEEPING_OPS
        or (wide and (node.target in CAST_OPS or name == "copy"))
        or node.target is _FULL
    ):
        return carried[source]
    added = _added_constant(node, constants, values)
    if added is None or added[0] not in carried:
        return None
    (low, high), (root, offset) = added[1], carried[added[0]]
    return (root, offset + low) if low == high else None


def _index_bounds(node):
    """``[(index, low, high)]``: each operand of ``node`` that indexes a
    buffer dim, with the inclusive bounds its values lie in.  A ``select``
    or ``index_put`` index may count from the end."""
    name = op_name(node)
    if name == "index_put":
        shape = node.args[0].value.shape
        return [
            (index, -shape[dim], shape[dim] - 1)
            for dim, index in enumerate(node.args[1])
            if isinstance(index, Node)
        ]
    if name not in _INDEXING_OPS:
        return []
    buffer, dim, position = _INDEXING_OPS[name]
    index = node.args[position]
    if not isinstance(index, Node):
        return []
    size = node.args[buffer].value.shape[node.args[dim]]
    low = -size if name == "select" else 0
    return [(index, low, size - 1)]


def _value_ranges(graph, carried, constants, values) -> dict:
    """Each root of ``carried`` whose value an index bounds -> its half-open
    range ``(low, high)``: the bounds of every index carried back to it
    (``_bound_back``), intersected."""
    bounds = {}
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        for index, low, high in _index_bounds(node):
            found = _bound_back(index, low, high, carried, constants, values)
            if found is None:
                continue
            root, low, high = found
            if root in bounds:
                low = max(low, bounds[root][0])
                high = min(high, bounds[root][1])
            bounds[root] = (low, high)
    return {
        root: (low, high + 1)
        for root, (low, high) in bounds.items()
        if low <= high
    }


def _bound_back(index, low, high, carried, constants, values):
    """The inclusive bounds ``[low, high]`` of ``index``'s values, carried
    back to the root value it is computed from: ``(root, low, high)``, or
    ``None`` when no monotone integer arithmetic leads to ``index`` from a
    carried value.

    Each step undoes one op (``_undo``): an add of a constant (one that
    holds several values, an ``arange`` of offsets, bounds by its smallest
    and largest), a subtract, a multiply or a floor-divide by a positive
    constant, an ``arange`` of step 1 from its start; a view and an integer
    cast keep the bounds.  Each operand undone to holds one value in every
    element, so the bounds hold for it whole.
    """
    node = index
    while True:
        if node in carried:
            root, offset = carried[node]
            node, low, high = root, low - offset, high - offset
        undone = _undo(node, low, high, constants, values)
        if undone is None or not _one_valued(undone[0], carried):
            # A bound on some values of an operand bounds no others; a
            # root no step undoes is bounded itself.
            return (node, low, high) if node in carried else None
        node, low, high = undone


def _one_valued(node, carried) -> bool:
    """Does every element of ``node`` hold one value?"""
    if node in carried:
        return True
    value = getattr(node, "value", None)
    return not isinstance(value, torch.Tensor) or value.numel() == 1


def _undo(node, low, high, constants, values):
    """``(operand, low, high)``: the bounds of ``node``'s non-constant
    operand that keep ``node``'s values in ``[low, high]``, for a view, an
    integer cast, an ``arange`` of step 1 (its start), an add or subtract of
    a constant, or a multiply or floor-divide by a positive one; ``None``
    for any other node."""
    if not isinstance(node, Node) or node.op != "call_function":
        return None
    if not node.args:
        return None
    name = op_name(node)
    if name in _VALUE_KEEPING_OPS or node.target in CAST_OPS:
        return node.args[0], low, high
    if node.target is _ARANGE and get_arg_value(node, 2, "step", 1) == 1:
        # ``start .. start + n - 1``: bounded at both ends.
        count = node.value.numel()
        return node.args[0], low, high - (count - 1)
    added = _added_constant(node, constants, values)
    if added is not None:
        operand, (smallest, largest) = added
        return operand, low - smallest, high - largest
    if len(node.args) < 2 or not isinstance(node.args[0], Node):
        return None
    factor = _integer_bounds(node.args[1], constants, values)
    if factor is None or factor[0] != factor[1] or factor[0] <= 0:
        return None
    factor = factor[0]
    if name == "mul":
        return node.args[0], math.ceil(low / factor), high // factor
    floor_divide = name == "floordiv" or (
        name == "div" and node.kwargs.get("rounding_mode") == "floor"
    )
    if floor_divide:
        return node.args[0], low * factor, high * factor + factor - 1
    return None


def _filled(leaf, value):
    """A real stand-in for ``leaf`` every element of which is ``value``."""
    example = leaf.value
    if not isinstance(example, torch.Tensor):
        return value
    value = torch.as_tensor(value, dtype=example.dtype)
    return value.expand(example.shape)


def _read_row(model, op, table, root, low):
    """Replace ``op`` by the row of ``table`` the root value selects, row
    ``root - low``, read by an ``index_select`` and viewed as ``op``'s
    result.

    Args:
        model: The graph module.
        op: The tabulated op, erased.
        table: The table's ``get_attr``.
        root: The one-element node holding the value.
        low: The value row 0 holds the result at.

    Returns:
        The read, in ``op``'s shape.
    """
    graph = model.graph
    made = []
    with graph.inserting_before(op):
        index = root
        if not isinstance(root.value, torch.Tensor):
            index = graph.call_function(_FULL, ([1], root))
            made.append(index)
        elif root.value.dim() != 1:
            index = graph.call_function(_RESHAPE, (root, [1]))
            made.append(index)
        if low != 0:
            index = graph.call_function(_ADD, (index, -low))
            made.append(index)
        row = graph.call_function(_INDEX_SELECT, (table, 0, index))
        read = graph.call_function(_RESHAPE, (row, list(op.value.shape)))
    for node in made + [row, read]:
        propagate_shape(node, model)
    row.meta["dtype"] = read.meta["dtype"] = op.meta.get("dtype")
    op.replace_all_uses_with(read)
    graph.erase_node(op)
    return read


def remove_zero_attention_mask(model: GraphModule, example_inputs):
    """Drop additive attention masks that are provably all-zero.

    Eager attention in transformers materializes ``add(scores, mask)`` where
    ``mask = where(valid, 0.0, min_value)``.  For bidirectional models with no
    padding (e.g. ViT) every position is valid, so the mask is identically
    zero and the add is a no-op.  The mask is evaluated on ``example_inputs``
    and an add is bypassed only when its mask operand is in fact all zero;
    dead-code elimination then removes the mask-building chain.  Masks that
    are not all zero (e.g. real causal masks) are left untouched.
    """
    masks = {}

    class _Capture(Interpreter):
        def run_node(self, n):
            out = super().run_node(n)
            if n.op == "call_function" and "where" in str(n.target):
                masks[n] = out
            return out

    _Capture(model).run(*example_inputs)

    removed = 0
    for mask_node, value in masks.items():
        # Guard: only drop the add when the mask is genuinely all zero.
        if not isinstance(value, torch.Tensor) or not bool((value == 0).all()):
            continue
        for add_node in list(mask_node.users):
            if add_node.target != torch.ops.aten.add.Tensor:
                continue
            others = [a for a in add_node.args if a is not mask_node]
            if len(others) != 1:
                continue
            add_node.replace_all_uses_with(others[0])
            model.graph.erase_node(add_node)
            removed += 1

    logger.info(f"Removed {removed} zero attention-mask add(s)")
    model.graph.eliminate_dead_code()
    model.graph.lint()
    model.recompile()
    return model


_SDPA = torch.ops.aten.scaled_dot_product_attention.default
_SDPA_MX = torch.ops.quantized_ops.sdpa_mx.default


def _repeated_heads(node: Node):
    """``(x, g)`` when ``node`` is ``repeat_kv`` of ``x`` -- ``unsqueeze(x,
    2)``, an ``expand`` of the new dim to ``g`` and a ``reshape`` of ``[b,
    h, s, d]`` to ``[b, h·g, s, d]``, with or without the ``clone`` that a
    training step traces ahead of it -- else ``None``."""
    if node.target not in (
        torch.ops.aten.reshape.default,
        torch.ops.aten.view.default,
    ):
        return None
    expand = node.args[0]
    if expand.target is torch.ops.aten.clone.default:
        expand = expand.args[0]
    if expand.target is not torch.ops.aten.expand.default:
        return None
    unsqueeze = expand.args[0]
    if (
        unsqueeze.target is not torch.ops.aten.unsqueeze.default
        or unsqueeze.args[1] != 2
    ):
        return None
    x = unsqueeze.args[0]
    if x.value.ndim != 4:
        return None
    b, h, s, d = x.value.shape
    g = expand.value.shape[2]
    expanded, repeated = tuple(expand.value.shape), tuple(node.value.shape)
    if expanded != (b, h, g, s, d) or repeated != (b, h * g, s, d):
        return None
    return x, g


# Ops behind which a mask holds only numbers that it held ahead of them.
_MASK_MOVES = (
    torch.ops.aten._to_copy.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.slice.Tensor,
)


# Ops that build a mask out of others.
_MASK_OPS = (
    torch.ops.aten.add.Tensor,
    torch.ops.aten.cat.default,
    torch.ops.aten.mul.Tensor,
    torch.ops.aten.where.self,
)


def _made_from(node: Node) -> set:
    """``node`` and every node that it is computed from."""
    seen, pending = set(), [node]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(node.all_input_nodes)
    return seen


def _may_be_below(model: GraphModule, value: Node, lowest: float) -> bool:
    """Whether an additive mask ``value`` can hold a number below ``lowest``,
    such as minus infinity: a stored one that does, a graph input, or a value
    that takes such a number over.  What any other op computes is finite."""
    if not value.value.is_floating_point():
        return False
    if value.op == "placeholder":
        return True
    if value.op == "get_attr":
        return bool((constant_value(model, value) < lowest).any())
    numbers = tree_flatten((value.args, value.kwargs))[0]
    if any(isinstance(n, float) and n < lowest for n in numbers):
        return True
    passes_on = value.target in (*_MASK_MOVES, *_MASK_OPS) or is_view(value)
    return passes_on and any(
        _may_be_below(model, operand, lowest)
        for operand in value.all_input_nodes
    )


def _bound_at_source(
    model: GraphModule, reader: Node, value: Node, lowest: float
) -> bool:
    """Raise to ``lowest`` what ``reader`` reads of ``value`` below it, in the
    constants that the numbers come from: a mask's own, or one that a
    ``where`` picks, also behind moves.

    Returns:
        False if an op would have to do it.
    """
    if not _may_be_below(model, value, lowest):
        return True
    if value.op == "get_attr" and value.target not in state_buffers(model):
        bounded = constant_value(model, value).clamp(min=lowest)
        with model.graph.inserting_before(reader):
            constant = create_getattr_from_value(
                model, model.graph, "attention_mask_value", bounded
            )
        propagate_shape(constant, model)
        reader.replace_input_with(value, constant)
        return True
    if len(value.users) > 1:
        return False
    if value.target is torch.ops.aten.where.self:
        sources = value.args[1:]
    elif value.target in _MASK_MOVES or is_view(value):
        sources = value.args[:1]
    else:
        return False
    return all([_bound_at_source(model, value, own, lowest) for own in sources])


def _finite_mask(model: GraphModule, node: Node, mask: Node) -> Node:
    """What attention ``node`` adds to its scores for ``mask``, in the dtype of
    its output and finite: the lowest number of that dtype where a bool mask
    hides a key or an additive one holds less.  The kernels subtract a row's
    maximum, which would be infinite too if the mask hides every key of the
    row."""
    graph, dtype = model.graph, node.value.dtype
    lowest = torch.finfo(dtype).min
    made = []
    if mask.value.dtype == torch.bool:
        with graph.inserting_before(node):
            fills = {"attention_zero": 0, "attention_lowest": lowest}
            made += [
                create_getattr_from_value(
                    model, graph, name, torch.tensor(fill, dtype=dtype)
                )
                for name, fill in fills.items()
            ]
            made.append(
                graph.call_function(torch.ops.aten.where.self, (mask, *made))
            )
    else:
        is_bounded = _bound_at_source(model, node, mask, lowest)
        mask = get_arg_value(node, 3, "attn_mask")
        with graph.inserting_before(node):
            if not is_bounded:
                made.append(
                    graph.call_function(
                        torch.ops.aten.clamp.default, (mask, lowest)
                    )
                )
            if mask.value.dtype != dtype:
                held = made[-1] if made else mask
                made.append(
                    graph.call_function(_CASTS[0], (held,), {"dtype": dtype})
                )
    for one in made:
        propagate_shape(one, model)
    return made[-1] if made else mask


def _is_causal(model: GraphModule, mask: Node) -> bool:
    """Whether the constant ``mask`` of an attention is the causal one: for as
    many queries as keys, the same for every head, 0 where a query's own key or
    one ahead of it stands, and minus infinity or the lowest number of its
    dtype behind.  One that hides a padded token too is not."""
    origins, state = _made_from(mask), state_buffers(model)
    if any(
        n.op == "placeholder" or n.op == "get_attr" and n.target in state
        for n in origins
    ):
        return False
    *heads, rows, keys = mask.value.shape
    if rows != keys or rows == 1 or mask.value.dtype == torch.bool:
        return False
    with materialized_values():
        value = ShapeProp(model).computed_from_constants(mask)
    value = value.reshape(-1, rows, keys)
    seen = torch.ones(rows, keys, dtype=torch.bool).tril()
    hidden = value[:, ~seen]
    lowest = torch.finfo(value.dtype).min
    return bool(
        (value[:, seen] == 0).all()
        and (hidden.isneginf() | (hidden == lowest)).all()
    )


def _clear_hidden_rows(
    model: GraphModule, node: Node, mask: Node
) -> Optional[Node]:
    """Have attention ``node`` give zeros, as PyTorch does, in the rows whose
    keys ``mask`` hides all, by False or by minus infinity; the kernels give
    the mean of the values there.  A constant mask says which rows these are.
    One that an input decides is asked in the graph, for an attention of a
    training step alone: its backward gives gradients for the rows as the
    kernel computes them.  A backward of ``node`` goes on reading what the
    kernel gives.

    Returns:
        The factor of each row, 0 for a hidden one; None if no row is hidden,
        or none is known to be.
    """
    graph, dtype = model.graph, node.value.dtype
    origins, state = _made_from(mask), state_buffers(model)
    is_constant = not any(
        n.op == "placeholder" or n.op == "get_attr" and n.target in state
        for n in origins
    )
    if is_constant:
        with materialized_values():
            value = ShapeProp(model).computed_from_constants(mask)
        hides = ~value if value.dtype == torch.bool else value.isneginf()
        hidden = hides.all(-1, keepdim=True)
        if not hidden.any():
            return None
        with graph.inserting_before(node):
            seen = create_getattr_from_value(
                model, graph, "attention_seen_rows", (~hidden).to(dtype)
            )
        made = [seen]
    elif backwards_of(node):
        aten = torch.ops.aten
        with graph.inserting_before(node):
            if mask.value.dtype == torch.bool:
                shown = graph.call_function(
                    _CASTS[0], (mask,), {"dtype": dtype}
                )
                most = graph.call_function(
                    aten.amax.default, (shown, [-1], True)
                )
                made = [shown, most]
            else:
                most = graph.call_function(
                    aten.amax.default, (mask, [-1], True)
                )
                is_seen = graph.call_function(
                    aten.gt.Scalar, (most, float("-inf"))
                )
                made = [most, is_seen]
                made.append(
                    graph.call_function(_CASTS[0], (is_seen,), {"dtype": dtype})
                )
        seen = made[-1]
    else:
        return None
    with graph.inserting_after(node):
        cleared = graph.call_function(torch.ops.aten.mul.Tensor, (node, seen))
    for one in (*made, cleared):
        propagate_shape(one, model)
    kept = [cleared, *backwards_of(node)]
    node.replace_all_uses_with(cleared, lambda user: user not in kept)
    return seen


def _set_argument(node: Node, position: int, name: str, value) -> None:
    """Give ``node`` its argument ``name``, which it takes at ``position`` or
    by name, as ``value``."""
    if len(node.args) > position:
        node.update_arg(position, value)
    else:
        node.update_kwarg(name, value)


def _summed_over_group(gradient: Optional[Node], group: int):
    """The ``reshape`` that splits the heads of ``gradient``, that of a
    repeated key or value, into groups of ``group``, and the ``sum`` over each
    group, as the backward of ``_repeated_heads`` is traced.

    Returns:
        The two nodes; an empty tuple if nothing reads the gradient; None if
        it is read otherwise.
    """
    if gradient is None or not gradient.users:
        return ()
    if len(gradient.users) != 1:
        return None
    (split,) = gradient.users
    b, heads, s, d = gradient.value.shape
    if (
        split.target
        not in (torch.ops.aten.reshape.default, torch.ops.aten.view.default)
        or tuple(split.value.shape) != (b, heads // group, group, s, d)
        or len(split.users) != 1
    ):
        return None
    (total,) = split.users
    if total.target is not torch.ops.aten.sum.dim_IntList or list(
        total.args[1]
    ) != [2]:
        return None
    return split, total


def _follow_attention(
    model: GraphModule, attention: Node, backward: Node, before, seen
) -> None:
    """Hand ``backward``, the ``sdpa_backward`` of ``attention``, the operands
    that ``normalize_attention_operands`` gave the attention.

    A key and value read unrepeated: the backward then gives the gradients of
    their own heads, which are the sums over each group that the graph takes of
    the repeated ones.  If it does not take just these sums, the backward keeps
    its repeated key and value.  The attention's mask.  Rows that are cleared
    behind the attention: their gradient is cleared ahead of the backward.

    Args:
        model: The graph, rewritten in place.
        attention: The attention, its operands normalized.
        backward: Its backward.
        before: The key, the value and the mask that the attention read.
        seen: ``_clear_hidden_rows``'s factor of the attention's rows, or None.
    """
    graph = model.graph
    key, value, mask = before
    repeated = backward.args[1:3]
    is_grouped = attention.args[1] is not key and repeated == (key, value)
    if is_grouped:
        group = key.value.shape[-3] // attention.args[1].value.shape[-3]
        sums = [
            _summed_over_group(result_at(backward, index), group)
            for index in (1, 2)
        ]
        is_grouped = None not in sums
        if not is_grouped:
            logger.warning(
                "%s: the gradients of its repeated key and value are not just "
                "summed over each group, so it reads them repeated",
                backward,
            )
    if is_grouped:
        for position in (1, 2):
            backward.update_arg(position, attention.args[position])
        backward.update_kwarg("enable_gqa", True)
    final = get_arg_value(attention, 3, "attn_mask", None)
    if mask is not None and backward.args[3] is mask:
        backward.update_arg(3, final)
        backward.update_arg(5, get_arg_value(attention, 5, "is_causal", False))
    if seen is not None:
        with graph.inserting_before(backward):
            cleared = graph.call_function(
                torch.ops.aten.mul.Tensor, (backward.args[GRADIENT], seen)
            )
        propagate_shape(cleared, model)
        backward.update_arg(GRADIENT, cleared)
    propagate_shape(backward, model)
    if not is_grouped:
        return
    for index, found in zip((1, 2), sums):
        if not found:
            continue
        split, total = found
        gradient = result_at(backward, index)
        propagate_shape(gradient, model)
        with graph.inserting_before(total):
            grouped = graph.call_function(
                torch.ops.aten.reshape.default,
                (gradient, list(total.value.shape)),
            )
        propagate_shape(grouped, model)
        total.replace_all_uses_with(grouped)
        graph.erase_node(total)
        graph.erase_node(split)
    for repeat in repeated:
        while not repeat.users:
            source = repeat.args[0]
            graph.erase_node(repeat)
            repeat = source


def normalize_attention_operands(model: GraphModule) -> GraphModule:
    """Hand each ``scaled_dot_product_attention`` and ``sdpa_mx`` its
    operands as the flash attention kernel takes them.

    A ``scaled_dot_product_attention`` key and value whose heads a GQA repeat
    (``_repeated_heads``) multiplies by the same group are read unrepeated
    under ``enable_gqa``, so the kernel folds each group of query heads onto
    its KV head.  An ``attn_mask`` of either op becomes an additive, finite one
    in the dtype of the attention's output (``_finite_mask``), and the rows
    that one hides whole are cleared (``_clear_hidden_rows``).  A mask of one
    row for each head of a group is repeated along the rows, among which the
    kernel counts the heads.  A constant mask that is the causal one
    (``_is_causal``) becomes ``is_causal``.  An ``sdpa_backward`` of the
    attention reads the operands that the attention then reads
    (``_follow_attention``).

    Args:
        model: The graph, rewritten in place.

    Returns:
        ``model``.
    """
    graph = model.graph
    changed = False
    for node in [n for n in graph.nodes if n.target in (_SDPA, _SDPA_MX)]:
        backwards = backwards_of(node)
        before = *node.args[1:3], get_arg_value(node, 3, "attn_mask", None)
        seen = None
        repeats = [_repeated_heads(a) for a in node.args[1:3]]
        if (
            node.target is _SDPA
            and not node.kwargs.get("enable_gqa", False)
            and None not in repeats
            and repeats[0][1] == repeats[1][1]
        ):
            for position, (x, _) in zip((1, 2), repeats):
                repeat = node.args[position]
                node.update_arg(position, x)
                while not repeat.users and repeat is not x:
                    source = repeat.args[0]
                    graph.erase_node(repeat)
                    repeat = source
            node.update_kwarg("enable_gqa", True)
            changed = True
        mask = get_arg_value(node, 3, "attn_mask", None)
        has_residual = node.kwargs.get("key_residual") is not None or (
            len(node.args) > 7 and node.args[7] is not None
        )
        if (
            isinstance(mask, Node)
            and not has_residual
            and _is_causal(model, mask)
        ):
            # The kernels skip the keys behind a row then.
            _set_argument(node, 3, "attn_mask", None)
            _set_argument(node, 5, "is_causal", True)
            mask, changed = None, True
        if isinstance(mask, Node):
            seen = _clear_hidden_rows(model, node, mask)
            finite = _finite_mask(model, node, mask)
            changed = True
            node.replace_input_with(get_arg_value(node, 3, "attn_mask"), finite)
            mask = finite
        if isinstance(mask, Node) and mask.value.dim() >= 3:
            query, key = node.args[0].value.shape, node.args[1].value.shape
            *_, heads, rows, keys = mask.value.shape
            if heads > 1 and rows < query[-2] and key[-3] < query[-3]:
                size = [*mask.value.shape[:-2], query[-2], keys]
                with graph.inserting_before(node):
                    repeated = graph.call_function(
                        torch.ops.aten.expand.default, (mask, size)
                    )
                propagate_shape(repeated, model)
                repeated.meta["dtype"] = mask.meta.get("dtype")
                node.replace_input_with(mask, repeated)
                changed = True
        for backward in backwards:
            _follow_attention(model, node, backward, before, seen)
            changed = True
    if changed:
        graph.lint()
        model.recompile()
    return model


def write_out_small_attentions(model: GraphModule, takes_attention) -> None:
    """Write each attention that gives the array too little work out as the
    products that a vector unit sums: those of a query and a key make a score,
    those of the probabilities and the values the result.  Its backward is
    written out with it, as the products of the same probabilities.

    The array takes the queries of one set of keys in a step, however few they
    are, and the vector unit those of many sets.  An attention of 100,096
    windows with one query and 25 keys each would take as many steps.

    Args:
        model: The graph, rewritten in place, its attentions as
            ``normalize_attention_operands`` leaves them.
        takes_attention: The target's ``Backend.takes_attention``.
    """
    for node in list(model.graph.nodes):
        if node.target not in (_SDPA, _SDPA_MX) or takes_attention(node):
            continue
        is_causal = get_arg_value(node, 5, "is_causal", False)
        has_open_block = get_arg_value(node, 7, "key_residual") is not None
        if is_causal or has_open_block or any(map(node.kwargs.get, _CODEBOOKS)):
            logger.warning(
                f"{node} is too small for the array and stays there: its "
                f"causal mask, codebooks or open block are not written out"
            )
            continue
        logger.info(f"Writing {node} out as products")
        result, shares = _products_of_attention(model, node)
        for backward in backwards_of(node):
            _products_of_backward(model, node, backward, shares)
        node.replace_all_uses_with(result)
        model.graph.erase_node(node)
    model.graph.eliminate_dead_code()
    model.graph.lint()
    model.recompile()


_CODEBOOKS = ("input_code", "weight_code")


def _products_of_attention(model: GraphModule, node: Node):
    """The result of attention ``node``, computed ahead of it by products and
    sums, and its probabilities as ``[sets.., rows, keys, 1]``."""
    aten = torch.ops.aten

    def insert(target, *args):
        with model.graph.inserting_before(node):
            made = model.graph.call_function(target, args)
        propagate_shape(made, model)
        return made

    operands = []
    # By operand, the axis along which its products are summed and its blocks
    # lie.
    axes = {"query": -1, "key": -1, "value": -2}
    for operand, (scale, axis) in zip(node.args[:3], axes.items()):
        if node.target is _SDPA_MX:
            scale, block = (
                node.kwargs[f"{scale}_scale"],
                node.kwargs["block_size"],
            )
            dequantize = torch.ops.quantized_ops.dequantize.default
            operand = insert(dequantize, operand, scale, None, (axis,), block)
        operands.append(operand)
    query, key, value = operands

    *_, keys, size = key.shape
    sets = list(key.shape[:-2])
    rows = math.prod(query.shape[:-1]) // math.prod(sets)
    query = insert(aten.reshape.default, query, [*sets, rows, 1, size])
    key = insert(aten.reshape.default, key, [*sets, 1, keys, size])
    scores = insert(
        aten.sum.dim_IntList, insert(aten.mul.Tensor, query, key), [-1]
    )
    shape = [*node.args[0].shape[:-1], keys]
    scores = insert(aten.reshape.default, scores, shape)
    scale = node.kwargs.get("scale") or size**-0.5
    scores = insert(aten.mul.Scalar, scores, scale)
    mask = get_arg_value(node, 3, "attn_mask", None)
    if mask is not None:
        scores = insert(aten.add.Tensor, scores, mask)
    shares = insert(aten.softmax.int, scores, -1)
    shares = insert(aten.reshape.default, shares, [*sets, rows, keys, 1])
    value = insert(aten.reshape.default, value, [*sets, 1, keys, -1])
    result = insert(
        aten.sum.dim_IntList, insert(aten.mul.Tensor, shares, value), [-2]
    )
    return insert(aten.reshape.default, result, list(node.shape)), shares


def _products_of_backward(
    model: GraphModule, attention: Node, backward: Node, shares: Node
) -> None:
    """Have the readers of ``backward``, the ``sdpa_backward`` of
    ``attention``, read gradients computed ahead of it by products and sums
    with the attention's probabilities ``shares``, and erase it."""
    aten = torch.ops.aten

    def insert(target, *args):
        with model.graph.inserting_before(backward):
            made = model.graph.call_function(target, args)
        propagate_shape(made, model)
        return made

    def summed(a, b, dim):
        return insert(
            aten.sum.dim_IntList, insert(aten.mul.Tensor, a, b), [dim]
        )

    query, key, value = attention.args[:3]
    gradient = backward.args[GRADIENT]
    *sets, keys, size = key.shape
    rows = math.prod(query.shape[:-1]) // math.prod(sets)
    by_rows = [*sets, rows, 1, -1]
    by_keys = [*sets, 1, keys, -1]
    gradient = insert(aten.reshape.default, gradient, by_rows)
    output = insert(aten.reshape.default, attention, by_rows)
    by_score = summed(
        gradient, insert(aten.reshape.default, value, by_keys), -1
    )
    by_row = summed(gradient, output, -1)
    by_product = insert(aten.sub.Tensor, by_score, by_row)
    by_product = insert(
        aten.reshape.default, by_product, [*sets, rows, keys, 1]
    )
    by_product = insert(aten.mul.Tensor, shares, by_product)
    scale = attention.kwargs.get("scale") or size**-0.5
    by_product = insert(aten.mul.Scalar, by_product, scale)
    gradients = (
        summed(by_product, insert(aten.reshape.default, key, by_keys), -2),
        summed(by_product, insert(aten.reshape.default, query, by_rows), -3),
        summed(shares, gradient, -3),
    )
    for index, (made, operand) in enumerate(
        zip(gradients, (query, key, value))
    ):
        result = result_at(backward, index)
        if result is not None:
            made = insert(aten.reshape.default, made, list(operand.shape))
            result.replace_all_uses_with(made)
            model.graph.erase_node(result)
    model.graph.erase_node(backward)


def write_out_attentions(model: GraphModule, takes_attention) -> None:
    """Write each ``scaled_dot_product_attention`` as its two matmuls and the
    softmax between them, so that a quantizer whose scheme has no fused
    attention gives the products the scheme of any matmul.  A causal or a bool
    mask becomes an additive one (``normalize_attention_operands``).

    Args:
        model: The graph, rewritten in place, before it is annotated.
        takes_attention: The target's ``Backend.takes_attention``.  One that
            the array does not take stays, for ``write_out_small_attentions``.
    """
    graph, aten = model.graph, torch.ops.aten
    attentions = graph.find_nodes(op="call_function", target=_SDPA)
    if not attentions:
        return
    inputs = graph.find_nodes(op="placeholder")
    ShapeProp(model).propagate(*(fake_like(n.meta["val"]) for n in inputs))
    normalize_attention_operands(model)

    for node in attentions:
        sizes = [size for n in node.args[:2] for size in n.shape]
        # The number of tokens can be a symbol still.
        is_known = all(isinstance(size, int) for size in sizes)
        if is_known and not takes_attention(node):
            continue

        def call(target, *args, **kwargs):
            with graph.inserting_before(node):
                called = graph.call_function(target, args, kwargs)
            propagate_shape(called, model)
            called.meta["nn_module_stack"] = node.meta.get("nn_module_stack")
            called.meta["val"] = called.value
            return called

        query, key, value = node.args[:3]
        mask = get_arg_value(node, 3, "attn_mask")
        if get_arg_value(node, 5, "is_causal", False):
            sizes = [call(aten.sym_size.int, n, -2) for n in (query, key)]
            dtype = node.value.dtype
            lowest = torch.finfo(dtype).min
            hidden = call(aten.full.default, sizes, lowest, dtype=dtype)
            mask = call(aten.triu.default, hidden, 1)
        if get_arg_value(node, 7, "enable_gqa", False):
            repeats = query.shape[-3] // key.shape[-3]
            key, value = (
                call(aten.repeat_interleave.self_int, n, repeats, -3)
                for n in (key, value)
            )
        scale = get_arg_value(node, 6, "scale")
        if scale is None:
            scale = query.shape[-1] ** -0.5
        turned = call(aten.transpose.int, key, -1, -2)
        product = call(aten.matmul.default, query, turned)
        scores = call(aten.mul.Scalar, product, scale)
        if mask is not None:
            scores = call(aten.add.Tensor, scores, mask)
        shares = call(aten.softmax.int, scores, -1)
        node.replace_all_uses_with(call(aten.matmul.default, shares, value))
        graph.erase_node(node)
    graph.lint()
    model.recompile()


def _matrix_shape(node: Node, position: int, shape) -> Optional[List[int]]:
    """The shape GEMM ``node`` reads a tensor of ``shape`` at operand
    ``position`` (0, the activation, or 1) in as a matrix, or ``None`` when
    it reads it as it is; the operand's microscaling scale, which has its
    leading dims, is read alike.  A 1-D tensor of ``K`` elements is one row
    ``[1, K]`` as the activation and one column ``[K, 1]`` as a matmul's
    second operand.  An activation of a GEMM whose second operand is 2-D,
    which no batch dim pairs with, holds rows along all its leading dims:
    when one ahead of the last of them holds more than one element, it is
    read ``[rows, K]``."""
    shape = list(shape)
    if len(shape) == 1:
        return [1, shape[0]] if position == 0 else [shape[0], 1]
    leading = shape[:-1]
    if (
        position == 0
        and node.args[1].value.dim() == 2
        and math.prod(leading[:-1]) > 1
    ):
        return [math.prod(leading), shape[-1]]
    return None


def _join_rows_ahead(model: GraphModule, quantize: Node, size) -> None:
    """Have ``quantize_mx_outlier`` node ``quantize`` read its input as one
    matrix of shape ``size``.  Its table of outliers counts the rows of each
    matrix, so no reshape behind it joins them; only GEMMs read it."""
    input = quantize.args[0]
    with model.graph.inserting_before(quantize):
        joined = model.graph.call_function(
            torch.ops.aten.reshape.default, (input, size)
        )
    joined.meta["dtype"] = input.meta.get("dtype")
    quantize.update_arg(0, joined)
    for node in (joined, quantize, *quantize.users):
        propagate_shape(node, model)


def reshape_vector_activations(model: GraphModule) -> GraphModule:
    """Read each linear's and matmul's operands as matrices.

    An operand ``_matrix_shape`` restates (a 1-D operand, an activation
    whose rows span several dims) is reshaped to its matrix shape, with its
    microscaling scale (``input_scale``, ``weight_scale``) along, and the
    result is reshaped back to its own shape.  Every matrix op thus reaches
    the planners with one row dim and one column dim beside its batch.  An
    activation whose outliers are set aside is reshaped ahead of its quantize,
    for all GEMMs that read it.

    Args:
        model: The graph, rewritten in place.

    Returns:
        ``model``.
    """
    graph = model.graph
    changed = False
    reshape = torch.ops.aten.reshape.default
    # Each operand's position and its scale's keyword.
    operands = ((0, "input_scale"), (1, "weight_scale"))
    shapes = {
        node: list(node.value.shape)
        for node in graph.nodes
        if is_linear(node) or is_matmul(node)
    }
    for node, shape in shapes.items():
        for position, scale_key in operands:
            operand = node.args[position]
            joined = _matrix_shape(node, position, operand.value.shape)
            if joined is None:
                continue
            if position == 0 and node.kwargs.get("A_data") is not None:
                _join_rows_ahead(model, operand.args[0], joined)
                continue
            scale = node.kwargs.get(scale_key)
            for tensor in (operand, scale):
                # A scale of one element per tensor is read as it is.
                if tensor is None or tensor.value.dim() == 0:
                    continue
                size = _matrix_shape(node, position, tensor.value.shape)
                with graph.inserting_before(node):
                    made = graph.call_function(reshape, (tensor, size))
                propagate_shape(made, model)
                made.meta["dtype"] = tensor.meta.get("dtype")
                if tensor is operand:
                    node.update_arg(position, made)
                else:
                    node.update_kwarg(scale_key, made)
        propagate_shape(node, model)
        if list(node.value.shape) == shape:
            continue
        with graph.inserting_after(node):
            result = graph.call_function(reshape, (node, shape))
        node.replace_all_uses_with(result, lambda user: user is not result)
        propagate_shape(result, model)
        result.meta["dtype"] = node.meta.get("dtype")
        changed = True
    if changed:
        graph.lint()
        model.recompile()
    return model


# Ops that cast a tensor to another dtype.
_CASTS = (torch.ops.aten._to_copy.default,)
# It adds up in float32 also what it reads in 16 bits.
_VAR_MEAN = torch.ops.aten.var_mean.correction

_HALF = (torch.bfloat16, torch.float16)
# Ops of an angle, which the control CPU computes. Rounded to 16 bits, an angle
# of 1,000 rad is off by up to 2.
_ANGLE_OPS = (torch.ops.aten.sin.default, torch.ops.aten.cos.default)


def _vector_fetch_broadcasts(source, shape, lanes) -> bool:
    """Whether a vector fetch reads ``source`` broadcast to ``shape``: it
    is one element (an immediate), or no run of elements it keeps is
    repeated inside one vector of ``lanes`` elements.  Whole vectors repeat
    (``vector_fetch_{1,2}_broadcast`` in ``VectorFetch::send_request_1`` /
    ``send_request_2``, ``src/vector_unit/VectorFetch.h``), and one element
    spreads over consecutive lanes, a broadcast along the last dim (an
    assumption about the hardware, ``backend/voyager/README.md``)."""
    if source.numel() == 1:
        return True
    kept_sizes = (1,) * (len(shape) - source.ndim) + tuple(source.shape)
    spanned, keeps = 1, False
    for size, kept in reversed(list(zip(shape, kept_sizes))):
        if spanned >= lanes:
            break
        if size > 1:
            if kept == 1 and keeps:
                return False
            keeps |= kept != 1
        spanned *= size
    return True


_EXPAND = torch.ops.aten.expand.default
_QUANTIZE = torch.ops.quantized_ops.quantize.default
_DEQUANTIZE = torch.ops.quantized_ops.dequantize.default
_QUANTIZE_MX = torch.ops.quantized_ops.quantize_mx.default
# Ops that take a part of their input along one dim: the position of their
# ``dim`` argument.
_CUTS = {
    torch.ops.aten.slice.Tensor: 1,
    torch.ops.aten.select.int: 1,
    torch.ops.aten.split.Tensor: 2,
    torch.ops.aten.split_with_sizes.default: 2,
}
# The operands through which a GEMM reads its activation's outliers as a
# CSR.
_GEMM_CSR_OPERANDS = ("A_data", "A_indices", "A_indptr")
# Each quantize op's stochastic rounding seed and codebooks, by position
# and name: a codebook of more than one dim holds a row per head or per
# group of channels.
_QUANTIZE_OPERANDS = {
    _QUANTIZE: ((7, "seed"), ((5, "qmap"), (6, "output_code"))),
    _DEQUANTIZE: (None, ((5, "input_qmap"), (6, "output_qmap"))),
    _QUANTIZE_MX: (
        (8, "seed"),
        ((1, "qmap"), (6, "scale_qmap"), (7, "output_code")),
    ),
}


def _row_operands(node):
    """Which operands ``node`` computes its result from row by row: a copy
    of their rows along a dim gives a copy of the result's.

    Returns:
        ``(keys, whole)``: the operands' positions or keyword names, the
        op's main input first, and the dims of the main input each result
        element reads in full (a GEMM's contraction, a quantize's blocks,
        the dim a cut takes a part of), along which a copy is not one of
        the result's.  None for any other op, for a GEMM that reads the
        activation's outliers as a CSR, and for a quantize that rounds
        stochastically or reads a codebook of more than one dim.  A reshape or
        a permute is no such op: it computes nothing on the copies, and a
        GEMM's load reads a repeat through the views behind an expand (GQA's
        ``unsqueeze -> expand -> reshape``, ``load_moves``).
    """
    target = node.target
    if is_linear(node) or is_matmul(node):
        if any(node.kwargs.get(key) is not None for key in _GEMM_CSR_OPERANDS):
            return None
        return (0, "input_scale"), {-1}
    if target in _QUANTIZE_OPERANDS:
        seed, codebooks = _QUANTIZE_OPERANDS[target]
        if seed is not None and get_arg_value(node, *seed) is not None:
            return None
        for key in codebooks:
            codebook = get_arg_value(node, *key)
            if isinstance(codebook, Node) and codebook.value.ndim > 1:
                return None
        if target is _QUANTIZE_MX:
            return (0,), set(node.args[2])
        # Without blocks a scale broadcasts as an elementwise operand.
        if get_arg_value(node, 4, "block_size") is None:
            return (0, 1, 2), set()
        return (0, 1, 2), set(get_arg_value(node, 3, "axes"))
    if target in _CUTS:
        return (0,), {get_arg_value(node, _CUTS[target], "dim", 0)}
    return None


def _operand(node, key):
    """``node``'s operand at position or keyword ``key``; None when it is
    not given."""
    if isinstance(key, str):
        return node.kwargs.get(key)
    return node.args[key] if key < len(node.args) else None


def _set_operand(node, key, value):
    """Make ``value`` ``node``'s operand at position or keyword ``key``."""
    if isinstance(key, str):
        node.update_kwarg(key, value)
    else:
        node.update_arg(key, value)


def _copied_dims(expand):
    """The dims along which ``expand`` copies its source, as a set; None for
    an expand that adds dims to its source."""
    source, shape = expand.args[0].value.shape, expand.value.shape
    if len(source) != len(shape):
        return None
    return {dim for dim, (s, o) in enumerate(zip(source, shape)) if s != o}


def _compute_on_sources(model, node) -> bool:
    """Run ``node``, an op of ``_row_operands`` reading an ``expand`` as its
    main input, on the expand's source, and expand its results instead.

    It does so when every other row operand is an expand copying the same
    dims, which it reads unexpanded too, or holds one element along each of
    them, and none of them is a dim ``node`` reads whole, so each result
    is the same along those dims.

    Returns:
        Whether ``node`` was rewritten.
    """
    rows = _row_operands(node)
    if rows is None:
        return False
    keys, whole = rows
    main = node.args[0]
    if not isinstance(main, Node) or main.target is not _EXPAND:
        return False
    copied = _copied_dims(main)
    rank = main.value.ndim
    if not copied or copied & {dim % rank for dim in whole}:
        return False
    sources = {}
    for key in keys:
        operand = _operand(node, key)
        if not isinstance(operand, Node):
            continue
        if operand.target is _EXPAND and _copied_dims(operand) == copied:
            sources[key] = operand.args[0]
            continue
        shape = operand.value.shape
        lead = rank - len(shape)
        if any(dim >= lead and shape[dim - lead] != 1 for dim in copied):
            return False
    multiple = isinstance(node.value, (tuple, list))
    results = list(node.users) if multiple else [node]
    if multiple and any(r.target is not operator.getitem for r in results):
        return False
    original_args, original_kwargs = node.args, node.kwargs
    originals = {result: result.value for result in [node, *results]}
    for key, source in sources.items():
        _set_operand(node, key, source)
    for changed in dict.fromkeys([node, *results]):
        propagate_shape(changed, model)
    # Each result must hold one element where it held copies and keep every
    # other dim: an operand ``_row_operands`` does not list may vary along a
    # copied dim (a matmul's other operand along a batch dim), and the
    # result then holds no copies.
    for result in results:
        new, old = result.value.shape, originals[result].shape
        if (
            len(new) != len(old)
            or new == old
            or any(n not in (o, 1) for n, o in zip(new, old))
        ):
            node.args, node.kwargs = original_args, original_kwargs
            for changed, value in originals.items():
                set_node_value(changed, value)
            return False
    graph = model.graph
    for result in results:
        with graph.inserting_after(result):
            expanded = graph.call_function(
                _EXPAND, (result, list(originals[result].shape))
            )
        propagate_shape(expanded, model)
        # The copies are stored as their source is (a quantized result's
        # codes), which the traced value's dtype does not say.
        expanded.meta["dtype"] = result.meta.get("dtype")
        result.replace_all_uses_with(
            expanded, delete_user_cb=lambda user: user is not expanded
        )
    return True


_PERMUTE = torch.ops.aten.permute.default
_CLONE = torch.ops.aten.clone.default
_UNSQUEEZE = torch.ops.aten.unsqueeze.default


def permute_ahead_of_repeats(model: GraphModule) -> GraphModule:
    """Have each permute of a repeat permute the repeat's source instead,
    the repeat then done on the permuted value: ``transpose(
    repeat_interleave(x, 2, dim=2), 1, 2)`` becomes ``repeat_interleave(
    transpose(x, 1, 2), 2, dim=1)``, the same elements in the same order.

    A repeat is the longest run of views, broadcasts and copies, each read
    by the next alone, that only repeats one dim of its source
    (``repeated_dims``), as ``repeat_interleave`` decomposes (GQA's
    unsqueeze, expand, clone, reshape); it is made again as an unsqueeze,
    an expand and a reshape of the permuted source.  So moved, the permute
    stands right behind the moves ahead of the repeat, which a load does
    with them, and the repeat stays a broadcast its reader's fetch reads:
    no unit permutes the copies.  A permute of dims of one element moves no
    data and stays; so does one of a run read by another op, or of a run
    that repeats several dims.

    Args:
        model: The graph, shape-propagated, rewritten in place.

    Returns:
        ``model``.
    """
    graph = model.graph
    for permute in list(graph.nodes):
        if permute.target is not _PERMUTE or moves_only_unit_dims(permute):
            continue
        run, node = [], permute.args[0]
        while (
            node.op == "call_function"
            and (
                is_view(node) or is_broadcast_op(node) or node.target is _CLONE
            )
            and len(node.users) == 1
        ):
            run.insert(0, node)
            node = node.args[0]
        found = next(
            (
                (start, repeat)
                for start in range(len(run))
                if any(map(is_broadcast_op, run[start:]))
                and (repeat := repeated_dims(run[start].args[0], run[start:]))
            ),
            None,
        )
        if found is None:
            continue
        start, repeat = found
        source = run[start].args[0]
        order = permutation(permute, len(repeat))
        count = max(repeat)
        dim = order.index(repeat.index(count))
        shape = [source.value.shape[d] for d in order]
        with graph.inserting_before(permute):
            moved = graph.call_function(_PERMUTE, (source, order))
            unsqueezed = graph.call_function(_UNSQUEEZE, (moved, dim + 1))
            copies = shape[: dim + 1] + [count] + shape[dim + 1 :]
            expanded = graph.call_function(_EXPAND, (unsqueezed, copies))
            repeated = graph.call_function(
                _RESHAPE, (expanded, list(permute.value.shape))
            )
        for made in (moved, unsqueezed, expanded, repeated):
            propagate_shape(made, model)
            # Stored as the value they move is (a quantized value's codes).
            made.meta["dtype"] = source.meta.get("dtype")
        permute.replace_all_uses_with(repeated)
        for dead in [permute, *reversed(run)]:
            if not dead.users:
                graph.erase_node(dead)
    graph.lint()
    model.recompile()
    return model


def read_expands_unexpanded(model: GraphModule, lanes: int) -> GraphModule:
    """Have each op that gives the same result on every copy an ``expand``
    makes compute on the expand's source, and each elementwise ATen op read
    an ``expand`` operand as its source, which the op broadcasts itself, so
    that no unit computes on copies or loads the expanded tensor.

    An elementwise operand is read so when a vector fetch reads the
    broadcast (``_vector_fetch_broadcasts``) and the op's result keeps its
    dtype; an expand that repeats a run narrower than a vector stays.
    When no other operand gives the result its shape, the op runs on the
    sources and its result is expanded instead, for its readers to read
    unexpanded in turn: ``expand(c) / n`` of one element ``c`` computes
    ``c / n`` once.  A GEMM, a quantize or dequantize, or a slice, select or
    split reading an expand along dims it does not read whole runs on the
    source likewise (``_compute_on_sources``): ``linear(expand(v))`` of one
    row ``v`` is ``expand(linear(v))``.  The expand so moves down to the
    first op that mixes in a tensor varying along its copies, or to the
    graph's output.

    Args:
        model: The graph, shape-propagated, rewritten in place.
        lanes: The elements one vector holds; 1 for a target without
            vectors.

    Returns:
        ``model``.
    """
    graph = model.graph
    unexpanded = 0
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if _compute_on_sources(model, node):
            unexpanded += 1
            continue
        # An ATen op broadcasts its operands; a quantized op's or a prim's
        # operand shapes carry meaning of their own.
        if getattr(
            node.target, "namespace", None
        ) != "aten" or not is_elementwise_op(node):
            continue
        original = node.value
        if not isinstance(original, torch.Tensor):
            continue
        args = tuple(
            (
                operand.args[0]
                if isinstance(operand, Node)
                and operand.target is torch.ops.aten.expand.default
                and isinstance(
                    getattr(operand.args[0], "value", None), torch.Tensor
                )
                and _vector_fetch_broadcasts(
                    operand.args[0].value, original.shape, lanes
                )
                else operand
            )
            for operand in node.args
        )
        if args == node.args:
            continue
        original_args = node.args
        node.args = args
        propagate_shape(node, model)
        if node.value.dtype != original.dtype:
            node.args = original_args
            set_node_value(node, original)
            continue
        unexpanded += 1
        if node.value.shape == original.shape:
            continue
        with graph.inserting_after(node):
            result = graph.call_function(
                torch.ops.aten.expand.default, (node, list(original.shape))
            )
        propagate_shape(result, model)
        result.meta["dtype"] = node.meta.get("dtype")
        node.replace_all_uses_with(
            result, delete_user_cb=lambda user: user is not result
        )
    for node in list(graph.nodes):
        if node.target is torch.ops.aten.expand.default and not node.users:
            graph.erase_node(node)
    graph.lint()
    model.recompile()
    logger.info(f"[transform] {unexpanded} ops read an expand unexpanded")
    return model


def remove_fp32_casts(model: torch.fx.GraphModule):
    """Compute in 16-bit float where the model casts up to float32.

    For an accelerator with no float32 datapath: a ``softmax`` asked for a
    float32 result gives it in its input's dtype, and a cast of a bfloat16
    or float16 tensor to float32 is dropped, so what reads it computes in
    the narrower dtype -- or, when an op writes its result in place, made a
    ``clone``, so the write stays off the cast's source.  A float32 tensor
    that then meets a 16-bit one is made in 16-bit too, back through
    whatever built it from constants and integers -- a ``full``, a cast of
    integers -- or it would carry the computation back to float32: a loss's
    gradient starts as one, and an embedding's backward accumulates into
    one.  A float32 buffer or graph input that meets a 16-bit tensor is
    stored as it is and read through a cast to 16-bit, one cast per op
    reading it.  What is computed from numbers and integers alone is computed
    in float32 even so, as the compile does that, and rounded where an op of
    the program reads it: the positions between which a resize interpolates
    are too close together for 16 bits.  An op that no backend knows and the
    model computes in float32, but for a ``var_mean``, whose sums are float32
    anyway, computes in float32 between casts.  What only sines and cosines
    read, their angle, stays in float32, and a 16-bit tensor meets their
    results through a cast too.  The casts back down then convert nothing, and
    ``remove_prunable_ops`` drops them.  Float32 that meets no 16-bit tensor
    -- a float32 buffer, or RoPE's frequencies made from integers -- stays
    float32, as does a 0-d tensor, which does not decide the dtype of what it
    meets.  An op with several results (a ``quantize_mx``'s scale and data) is
    run on fake operands of their new dtypes, and each result takes the dtype
    it then has.

    Args:
        model: The graph to rewrite in place.

    Returns:
        ``model``.
    """
    graph = model.graph
    # The dtype a node computes in once the casts are gone, where that is
    # not the one it was traced with.
    narrowed = {}

    def value(node):
        return getattr(node, "value", node.meta.get("val"))

    def has_results(node):
        """Whether ``node`` is an op with several results, which its
        ``getitem`` readers pick."""
        return isinstance(node.target, torch._ops.OpOverload) and isinstance(
            value(node), (tuple, list)
        )

    def picks_a_result(node):
        """Whether ``node`` is a ``getitem`` picking a result of an op
        with several results."""
        return node.target is operator.getitem and has_results(node.args[0])

    def dtype(node):
        """The dtype ``node`` computes in; for an op with several results,
        float32 while any of them is float32 as traced."""
        if node in narrowed:
            return narrowed[node]
        if has_results(node):
            results = [getattr(r, "dtype", None) for r in value(node)]
            return torch.float32 if torch.float32 in results else None
        return getattr(value(node), "dtype", None)

    def floats(node):
        return [
            a
            for a in node.all_input_nodes
            if dtype(a) is not None and dtype(a).is_floating_point
        ]

    def compute_in(node, half):
        """Record that ``node`` computes in ``half``.  A float literal it
        takes, itself or through a 0-d tensor its type promotion converts
        to ``half``, that lies past ``half``'s range is written as the
        largest finite value of its sign: a mask's ``finfo(float32).min``
        fill stays the most negative number, where ``half`` would round it
        to ``-inf``."""
        narrowed[node] = half
        limit = torch.finfo(half).max

        def fit(arg):
            if (
                isinstance(arg, float)
                and math.isfinite(arg)
                and abs(arg) > limit
            ):
                return math.copysign(limit, arg)
            return arg

        literal_holders = [node] + [
            operand
            for operand in floats(node)
            if operand.op == "call_function" and not value(operand).ndim
        ]
        for holder in literal_holders:
            holder.args = map_aggregate(holder.args, fit)
            holder.kwargs = map_aggregate(holder.kwargs, fit)

    def take_result_dtypes(node):
        """Record the dtype of each result of ``node``, an op with several
        results, on the ``getitem`` picking it: the dtype the op gives on
        fake operands of their dtypes now."""

        def operand(arg):
            fake = fake_like(value(arg))
            return fake.to(narrowed[arg]) if arg in narrowed else fake

        results = run_op(
            node.target,
            map_arg(node.args, operand),
            map_arg(node.kwargs, operand),
        )
        for pick in node.users:
            result = results[pick.args[1]]
            if isinstance(result, torch.Tensor):
                narrowed[pick] = result.dtype

    def narrow(node, half):
        """Build ``node``, a float32 tensor, in ``half``: a cast or a
        generator through its dtype argument, a result of an op with several
        results through that op, any other op from its operands, back to
        the graph's inputs."""
        stack = [node]
        with_results = []
        while stack:
            node = stack.pop()
            if node.op != "call_function" or dtype(node) != torch.float32:
                continue
            if picks_a_result(node):
                stack.append(node.args[0])
                continue
            compute_in(node, half)
            if has_results(node):
                with_results.append(node)
            if node in constants:
                # Its own operands stay as they are, a sine's angle whole.
                stack.extend(
                    a for a in floats(node) if a.target not in _ANGLE_OPS
                )
            elif "dtype" in node.kwargs:
                node.update_kwarg("dtype", half)
            elif node.target in _CASTS:
                node.update_arg(1, half)
            else:
                read_buffers_in(node, half)
                stack.extend(floats(node))
        order = {n: i for i, n in enumerate(graph.nodes)}
        for node in sorted(with_results, key=order.__getitem__):
            take_result_dtypes(node)

    def read_buffers_in(node, half):
        """Read each float32 buffer, graph input, sine or cosine ``node``
        takes through a cast to ``half``: it is stored or computed as it is,
        and the op reading it beside a 16-bit tensor computes in ``half``.
        An operand ``node`` writes in place stays itself: the write lands in
        the buffer."""
        written = written_operands(node)
        for buffer in floats(node):
            if (
                buffer.op not in ("get_attr", "placeholder")
                and buffer.target not in _ANGLE_OPS
            ):
                continue
            if buffer in written:
                continue
            if dtype(buffer) != torch.float32:
                continue
            if not value(buffer).ndim:
                continue
            with graph.inserting_before(node):
                cast = graph.call_function(
                    _CASTS[0], (buffer,), {"dtype": half}
                )
            cast.meta = dict(buffer.meta)
            set_node_value(cast, value(buffer).to(half))
            narrowed[cast] = half
            node.replace_input_with(buffer, cast)

    def keep_in_float32(node):
        """Compute ``node``, an op of the control CPU, in float32 between
        casts: its 16-bit operands are cast up and its results are cast back
        down to their dtype."""
        halves = {dtype(a) for a in floats(node)} & set(_HALF)
        if len(halves) != 1:
            return
        (half,) = halves
        for operand in floats(node):
            if dtype(operand) != half:
                continue
            with graph.inserting_before(node):
                up = graph.call_function(
                    _CASTS[0], (operand,), {"dtype": torch.float32}
                )
            up.meta = dict(node.meta)
            node.replace_input_with(operand, up)
        results = list(node.users) if has_results(node) else [node]
        for result in results:
            if value(result).dtype != torch.float32:
                continue
            with graph.inserting_after(result):
                down = graph.call_function(
                    _CASTS[0], (result,), {"dtype": half}
                )
            down.meta = dict(result.meta)
            narrowed[down] = half
            result.replace_all_uses_with(down, lambda user: user is not down)

    # What is computed from numbers, integers and float32 buffers alone.
    constants = set()
    state = state_buffers(model)
    for node in graph.nodes:
        is_computed = (
            node.op == "call_function"
            and constants.issuperset(node.all_input_nodes)
            and not _written_in_place(node)
        )
        is_stored = node.op == "get_attr" and node.target not in state
        if (is_computed or is_stored) and dtype(node) not in _HALF:
            constants.add(node)

    # Sines, cosines and what leads to nothing else.
    angles = set()
    for node in reversed(graph.nodes):
        if (
            node.op == "call_function"
            and dtype(node) == torch.float32
            and (
                node.target in _ANGLE_OPS
                or node.users
                and all(user in angles for user in node.users)
            )
        ):
            angles.add(node)

    for node in list(graph.nodes):
        if node in angles:
            continue
        if node.target == torch.ops.aten.softmax.int:
            node.args = node.args[:2]
            narrowed[node] = dtype(node.args[0])
            continue
        if (
            is_unmapped_op(node.target)
            and node not in constants
            and node.target is not _VAR_MEAN
            and dtype(node) == torch.float32
        ):
            keep_in_float32(node)
            continue
        if (
            node.target in _CASTS
            and get_arg_value(node, 1, "dtype") == torch.float32
            and dtype(node.args[0]) in _HALF
        ):
            source = node.args[0]
            if _written_in_place(node):
                # The cast made a copy that is then written; a copy it stays,
                # or the write would land in its source.
                with graph.inserting_before(node):
                    source = graph.call_function(
                        torch.ops.aten.clone.default, (source,)
                    )
                source.meta = dict(node.meta)
                narrowed[source] = dtype(node.args[0])
            node.replace_all_uses_with(source)
            graph.erase_node(node)
            continue
        if picks_a_result(node):
            # Its dtype is recorded with its op's (``take_result_dtypes``).
            continue
        if dtype(node) != torch.float32 or "dtype" in node.kwargs:
            continue
        inputs = [a for a in floats(node) if value(a).ndim]
        half = {dtype(a) for a in inputs} & set(_HALF)
        if len(half) != 1:
            continue
        (half,) = half
        if node not in constants:
            read_buffers_in(node, half)
        inputs = [a for a in floats(node) if value(a).ndim]
        for a in inputs:
            if node not in constants or a.target not in _ANGLE_OPS:
                narrow(a, half)
        if node in constants or all(dtype(a) == half for a in inputs):
            compute_in(node, half)
        if has_results(node):
            take_result_dtypes(node)

    for node in list(graph.nodes):
        if node not in constants or node not in narrowed or has_results(node):
            continue
        readers = [
            user
            for user in node.users
            if user not in constants and user not in angles
        ]
        if not readers:
            continue
        half = narrowed[node]
        with graph.inserting_after(node):
            if "dtype" in node.kwargs:
                rounded = graph.node_copy(node, lambda source: source)
                rounded.update_kwarg("dtype", half)
            else:
                rounded = graph.call_function(
                    _CASTS[0], (node,), {"dtype": half}
                )
        rounded.meta = dict(node.meta)
        set_node_value(rounded, value(node).to(half))
        for reader in readers:
            reader.replace_input_with(node, rounded)
        if not node.users:
            graph.erase_node(node)

    graph.lint()
    model.recompile()
    return model


_SPMM_CSR = torch.ops.quantized_ops.spmm_csr.default
_QUANTIZE_MX_OUTLIER = torch.ops.quantized_ops.quantize_mx_outlier.default


def _traced_dtype(node):
    """The dtype of ``node``'s traced value: its ``ShapeProp`` value, else
    the export's ``meta["val"]``, all a ``cond`` branch's op holds before
    the branches are propagated."""
    value = getattr(node, "value", None)
    return (node.meta["val"] if value is None else value).dtype


def _gemm_beside(spmm):
    """The MX linear ``spmm``'s product alone is added to, reading the same
    weight as ``spmm`` (codes, scales, codebook, block) and in the sum's
    dtype, whose CSR operands are free; ``None`` when there is none."""
    if len(spmm.users) != 1:
        return None
    (add,) = spmm.users
    if add.target is not torch.ops.aten.add.Tensor or len(add.args) != 2:
        return None
    gemm = next((a for a in add.args if a is not spmm), None)
    if (
        not isinstance(gemm, Node)
        or gemm.target is not torch.ops.quantized_ops.linear_mx.default
        or len(gemm.users) != 1
        or gemm.kwargs.get("A_data") is not None
        or _traced_dtype(gemm) != _traced_dtype(add)
    ):
        return None
    weight = (
        gemm.args[1],
        gemm.kwargs.get("weight_scale"),
        gemm.kwargs.get("weight_code"),
        gemm.kwargs.get("block_size"),
    )
    read = (
        spmm.args[3],
        get_arg_value(spmm, 4, "B_scale"),
        get_arg_value(spmm, 5, "B_code"),
        get_arg_value(spmm, 6, "block_size"),
    )
    return gemm if weight == read else None


def fold_spmm_into_gemms(model: GraphModule) -> GraphModule:
    """Fold each ``spmm_csr`` whose product is added to an MX GEMM's on the
    same weight into that GEMM's CSR operands (``A_data``, ``A_indices``,
    ``A_indptr``): the form quantization makes when the GEMM is quantized
    after its activation's outliers is the one GEMM op that adds the
    outlier product into its own sums and rounds once.  The GEMM takes the
    ``outlier_rate`` calibration recorded on the ``quantize_mx_outlier``
    the CSR comes from, when it has one.  Any other ``spmm_csr`` stays as
    it is.  The ops of each ``cond`` branch and ``while_loop`` graph are
    folded too.

    Args:
        model: The graph, rewritten in place.

    Returns:
        ``model``.
    """
    for graph_module in list(nested_graph_modules(model)):
        _fold_spmm_in_graph(graph_module)
    return model


def _fold_spmm_in_graph(model: GraphModule) -> None:
    """``fold_spmm_into_gemms`` on the ops of ``model``'s own graph, not
    those of its branches."""
    graph = model.graph
    folded = False
    for spmm in graph.find_nodes(op="call_function", target=_SPMM_CSR):
        gemm = _gemm_beside(spmm)
        data, indices, indptr = spmm.args[:3]
        if (
            gemm is None
            or data.target is not operator.getitem
            or data.args[0].target is not _QUANTIZE_MX_OUTLIER
        ):
            continue
        gemm.kwargs = {
            **gemm.kwargs,
            "A_data": data,
            "A_indices": indices,
            "A_indptr": indptr,
        }
        rate = data.args[0].meta.get("outlier_rate")
        if rate is not None:
            gemm.meta["outlier_rate"] = rate
        (add,) = spmm.users
        add.replace_all_uses_with(gemm)
        graph.erase_node(add)
        graph.erase_node(spmm)
        folded = True
    if folded:
        graph.lint()
        model.recompile()
