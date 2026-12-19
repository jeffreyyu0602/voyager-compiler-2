import logging
import math
import operator
from dataclasses import dataclass
from typing import Iterator, Mapping, NamedTuple, Optional, Tuple

import torch
from torch.fx import GraphModule, Node

# Re-exported: both predicates read the op classes ``aten_classifier``
# writes down, and are imported from here across codegen.
from voyager_compiler.codegen.aten_classifier import (  # noqa: F401
    is_compute_op,
    is_elementwise_op,
    register_compute_op,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op, is_linear, is_matmul
from voyager_compiler.ops.layout import (
    LINEAR_LAYOUT,
    MATMUL_LAYOUT,
    NHWC_OP_VARIANTS,
    GemmLayout,
)
from voyager_compiler.quantization import QuantizedDtype, parse_dtype
from voyager_compiler.shape_prop import (
    FUNCTIONAL_WRITES,
    get_arg_value,
    written_operands,
)

logger = logging.getLogger(__name__)

aten = torch.ops.aten

# Sentinel ``aten.slice`` uses for ``end`` to mean "to the end of the dim".
INT64_MAX = torch.iinfo(torch.int64).max

# Arg names of the quantization lookup tables the quantized_ops
# quantize / dequantize / quantize_mx family takes.
QMAP_PARAMS = {"qmap", "scale_qmap", "input_qmap", "output_qmap"}
CODEBOOK_PARAMS = {"code", "input_code", "weight_code", "output_code"}
QUANT_PARAMS = QMAP_PARAMS | CODEBOOK_PARAMS

# The kwargs holding the MX scale and code table of each operand a matrix op
# reads, by position: a GEMM's input and weight, an attention's query, key
# and value.  A plain attention, and a split cache's residual operands,
# have none.
_GEMM_OPERAND_KWARGS = {
    0: ("input_scale", "input_code"),
    1: ("weight_scale", "weight_code"),
}
_OPERAND_KWARGS = {
    torch.ops.aten.scaled_dot_product_attention.default: {},
    torch.ops.quantized_ops.sdpa_mx.default: {
        0: ("query_scale", "input_code"),
        1: ("key_scale", "weight_code"),
        2: ("value_scale", "weight_code"),
    },
}


class AttentionLayout(NamedTuple):
    """How a flash attention stores its operands.

    Attributes:
        reads_kmajor: Its query and key are stored ``[..., head_dim,
            tokens]``.
        writes_transposed: Its output is stored ``[..., head_dim,
            tokens]``.
    """

    reads_kmajor: bool
    writes_transposed: bool


def _row_major(node: Node) -> AttentionLayout:
    """The layout of an attention storing every operand as aten's."""
    return AttentionLayout(False, False)


# The flash attentions, each with how a node of it stores its operands:
# aten's, its microscaling twin, and a backend's own
# (``register_flash_attention``).
FLASH_ATTENTION_OPS = {
    torch.ops.aten.scaled_dot_product_attention.default: _row_major,
    torch.ops.quantized_ops.sdpa_mx.default: _row_major,
}
# A backend's own norms (``register_norm``).
REGISTERED_NORM_OPS = set()


def register_flash_attention(op, layout) -> None:
    """Register ``op``, an op of a backend's own library, as a flash
    attention the shared passes group and tile as aten's, a node of it
    storing its operands as ``layout(node)`` (``AttentionLayout``) says."""
    register_compute_op(op)
    FLASH_ATTENTION_OPS[op] = layout


def register_norm(op) -> None:
    """Register ``op``, an op of a backend's own library, as a norm: a
    compute op whose result keeps its input's dims and that anchors a
    kernel as aten's norms do."""
    register_compute_op(op)
    REGISTERED_NORM_OPS.add(op)


# Positional arg holding the axes a quantize blocks along, per op.
AXES_ARG_INDEX_MAP = {
    torch.ops.quantized_ops.dequantize.default: 3,
    torch.ops.quantized_ops.quantize.default: 3,
    torch.ops.quantized_ops.quantize_mx.default: 2,
    torch.ops.quantized_ops.quantize_mx_outlier.default: 2,
    torch.ops.quantized_ops.quantize_affine.default: 2,
}

# The dynamic quantizes: each computes its qparams in the kernel and returns
# a tuple -- qparams first, value last -- read through one ``getitem`` per
# output.
DYNAMIC_QUANTIZE_OPS = frozenset(
    {
        torch.ops.quantized_ops.quantize_mx.default,
        torch.ops.quantized_ops.quantize_mx_outlier.default,
        torch.ops.quantized_ops.quantize_affine.default,
    }
)

# The calibrated quantize and dequantize, which take their qparams as
# operands.
CALIBRATED_QDQ_OPS = frozenset(
    {
        torch.ops.quantized_ops.quantize.default,
        torch.ops.quantized_ops.dequantize.default,
    }
)
# The whole quantize family: ops that re-encode a tensor -- change its dtype
# and qparams -- rather than combine it with another.
QUANTIZE_FAMILY_OPS = DYNAMIC_QUANTIZE_OPS | CALIBRATED_QDQ_OPS

# The layer norms, RMS norms and softmaxes, in every form a graph spells
# them: the model's op and the one a training graph's decomposition leaves.
# A log-softmax reduces and stages like a softmax.
LAYER_NORM_OPS = frozenset(
    {
        torch.ops.aten.layer_norm.default,
        torch.ops.aten.native_layer_norm.default,
    }
)
RMS_NORM_OPS = frozenset({torch.ops.aten.rms_norm.default})
NORM_OPS = LAYER_NORM_OPS | RMS_NORM_OPS
SOFTMAX_OPS = frozenset(
    {
        torch.ops.aten.softmax.int,
        torch.ops.aten._softmax.default,
        torch.ops.aten._log_softmax.default,
    }
)


# --------------------------------------------------------------------------
# Graph walking
# --------------------------------------------------------------------------


def out_of_place(target):
    """The out-of-place overload of an in-place aten op (``add_.Tensor``
    -> ``add.Tensor``); ``target`` itself when it is no in-place op or has
    no such twin."""
    if not isinstance(target, torch._ops.OpOverload):
        return target
    namespace, _, name = target._schema.name.partition("::")
    if not name.endswith("_") or name.startswith("_"):
        return target
    packet = getattr(getattr(torch.ops, namespace, None), name[:-1], None)
    if packet is None:
        return target
    return getattr(packet, target._overloadname, target)


def get_anchor_node(node):
    """The compute anchor of ``node``: for a fused ``call_module`` (its
    submodule in ``node.meta['submodule']``, set at fusion), the flash
    attention or GEMM/conv/pool/pointwise op inside the submodule (``None``
    if it has none); for any other node, ``node`` itself.
    """
    if node.op != "call_module":
        return node
    submod = node.meta.get("submodule")
    if not isinstance(submod, GraphModule):
        return None
    anchor_node = None
    for n in submod.graph.nodes:
        if is_gemm_op(n) or n.target in FLASH_ATTENTION_OPS:
            return n
        if n.op == "call_function" and (
            anchor_node is None
            or anchor_node.target == torch.ops.quantized_ops.dequantize.default
        ):
            anchor_node = n
    return anchor_node


def bound_operands(node, submod) -> dict:
    """Each ``submod`` placeholder -> the operand ``node`` binds to it.

    A call site binds operands to its region's placeholders positionally --
    the invariant emit resolves every reference by -- so the parent operand
    a placeholder stands for is derived from the call, never cached on the
    placeholder's meta (a cached pointer goes stale the moment a rewire
    replaces the operand).  ``submod`` is the graph object the caller walks
    (``node.meta['submodule']`` for a fused call), so the map's keys are the
    very placeholder objects the caller holds; ``None`` -> an empty map, the
    identity for a bare op whose operands are already top-level.
    """
    if not isinstance(submod, GraphModule):
        return {}
    placeholders = [n for n in submod.graph.nodes if n.op == "placeholder"]
    # By position: a call may pass one operand to several placeholders.
    return dict(zip(placeholders, node.args))


def is_computed_from_no_input(node: Node) -> bool:
    """Does the model compute ``node`` from no graph input (no placeholder
    among ``node`` and its ``ancestors``)?"""
    return not any(a.op == "placeholder" for a in ancestors(node) | {node})


def ancestors(node: Node) -> set:
    """Every transitive input node of ``node`` (its operand prelude): for a
    matmul ``Q @ Kᵀ`` this is the operand placeholders *and* the ``transpose``
    that builds ``Kᵀ``, so a pre-anchor relayout is not mistaken for a fused
    post-op."""
    if node is None:
        return set()
    result = set()
    stack = list(node.all_input_nodes)
    while stack:
        current = stack.pop()
        if current in result:
            continue
        result.add(current)
        stack.extend(current.all_input_nodes)
    return result


def quant_param_arg_nodes(node: Node, params: set = QUANT_PARAMS) -> set:
    """Tensor args of ``node`` that are quantization lookup tables, identified
    by schema arg name so positions need not be hardcoded.  ``params`` selects
    the family — ``QMAP_PARAMS``, ``CODEBOOK_PARAMS``, or both (the default)."""
    result = set()
    if getattr(node.target, "namespace", None) != "quantized_ops":
        return result
    for i, arg in enumerate(node.target._schema.arguments):
        if arg.name not in params:
            continue
        val = get_arg_value(node, i, arg.name)
        if isinstance(val, Node):
            result.add(val)
    return result


def require_allocation(node: torch.fx.Node) -> bool:
    """Whether ``node`` needs storage allocated for it.

    Three kinds do not, because they are programmed into the instruction that
    reads them rather than fetched from an address: a quantization lookup
    table, a non-tensor value, and a single-element parameter.
    """
    for user in node.users:
        gm = user.meta.get("submodule")
        bound = bound_operands(user, gm)
        for op in gm.graph.nodes if gm is not None else [user]:
            params = quant_param_arg_nodes(op)
            if any(bound.get(p, p) is node for p in params):
                return False

    if (val := getattr(node, "value", None)) is None:
        return True

    if not isinstance(val, torch.Tensor):
        return False

    if node.op in ["placeholder", "get_attr"] and val.numel() == 1:
        return False

    return True


# --------------------------------------------------------------------------
# Op-kind predicates
# --------------------------------------------------------------------------


def is_depthwise_conv(node: Node) -> bool:
    return is_conv2d(node) and get_arg_value(node, 6, "groups", 1) != 1


def is_channels_last(node: Node) -> bool:
    """Does ``node`` read and write its activations channels-last (NHWC):
    a conv whose ``layout`` argument is ``"nhwc"``, or a pool's NHWC twin
    (``NHWC_OP_VARIANTS``), as the data-layout pass makes them?"""
    if is_conv2d(node):
        return node.kwargs.get("layout") == "nhwc"
    return node.target in NHWC_OP_VARIANTS.values()


def result_dtypes(node: Node, count: int) -> list:
    """What dtype is each of ``node``'s ``count`` results stored in?

    A multi-output op with no dtype of its own keeps its results' stored
    dtypes on the ``getitem`` picks of them.

    Returns:
        One entry per result: a dtype name, or ``None`` for a result
        stored in the dtype it computes in.
    """
    dtypes = node.meta.get("dtype")
    if isinstance(dtypes, (tuple, list)):
        return list(dtypes)
    if dtypes is None and count > 1:
        picked = {
            user.args[1]: user.meta.get("dtype")
            for user in node.users
            if user.target is operator.getitem
        }
        return [picked.get(position) for position in range(count)]
    return [dtypes] * count


def conv_reduction_dims(conv: Node) -> tuple:
    """What does one output element of ``conv`` reduce over?

    Returns:
        ``(channels, kernel height, kernel width)``: the input channels of
        one group and the kernel window.  A depthwise conv's weight stays
        ``[K, C, kh, kw]`` under the ``nhwc`` layout; any other conv's is
        ``[kh, kw, C, K]`` there.
    """
    weight = conv.args[1].shape
    if is_channels_last(conv) and not is_depthwise_conv(conv):
        kernel_h, kernel_w, channels = weight[0], weight[1], weight[2]
    else:
        channels, kernel_h, kernel_w = weight[1], weight[2], weight[3]
    return channels, kernel_h, kernel_w


def gemm_layout(node: Node) -> GemmLayout:
    """How GEMM ``node`` stores its operands and result: its ``layout``
    argument, or, for an aten op, which takes none, the layout it computes
    in."""
    native = MATMUL_LAYOUT if is_matmul(node) else LINEAR_LAYOUT
    return GemmLayout.parse(node.kwargs.get("layout", native))


def set_gemm_layout(node: Node, **parts: str) -> None:
    """Restate GEMM ``node``'s ``layout`` argument with ``parts`` -- its
    ``activation``, ``weight`` or ``output`` layout -- replaced."""
    layout = gemm_layout(node)._replace(**parts)
    node.kwargs = {**node.kwargs, "layout": str(layout)}


def reads_kmajor(node: Node) -> bool:
    """Whether GEMM ``node`` stores its activation K-major, ``[..., K, M]``
    (``gemm_layout``), or attention ``node`` its query and key ``[...,
    head_dim, tokens]`` (its ``AttentionLayout``)."""
    layout = FLASH_ATTENTION_OPS.get(node.target)
    if layout is not None:
        return layout(node).reads_kmajor
    gemm = is_linear(node) or is_matmul(node)
    return gemm and gemm_layout(node).activation == "cx"


def query_kmajor(node: Node) -> bool:
    """Whether attention ``node`` stores its query K-major over more than
    one token: a K-major query of one token holds a row-major one's bytes,
    and is read as one."""
    return reads_kmajor(node) and node.args[0].shape[-1] > 1


def writes_transposed(node: Node) -> bool:
    """Whether GEMM or attention ``node`` stores its output with its last two
    dims swapped, ``[..., N, M]`` (a GEMM's ``gemm_layout``, an
    attention's ``AttentionLayout``)."""
    layout = FLASH_ATTENTION_OPS.get(node.target)
    if layout is not None:
        return layout(node).writes_transposed
    gemm = is_linear(node) or is_matmul(node)
    return gemm and gemm_layout(node).output == "kx"


def _logical(shape, swapped: bool) -> tuple:
    """``shape`` with its last two dims swapped back when ``swapped``."""
    shape = tuple(shape)
    return shape[:-2] + shape[:-3:-1] if swapped else shape


def gemm_input_shape(node: Node) -> tuple:
    """GEMM ``node``'s activation shape in logical ``[..., M, K]`` order,
    however it is stored (``reads_kmajor``)."""
    return _logical(node.args[0].shape, reads_kmajor(node))


def gemm_output_shape(node: Node) -> tuple:
    """GEMM ``node``'s output shape in logical ``[..., M, N]`` order,
    however it is stored (``writes_transposed``)."""
    return _logical(node.shape, writes_transposed(node))


def attention_shapes(node: Node) -> Tuple[tuple, tuple, tuple]:
    """Attention ``node``'s query, key and output shapes in logical
    ``[..., tokens, head_dim]`` order, however they are stored
    (``reads_kmajor``, ``writes_transposed``)."""
    kmajor = reads_kmajor(node)
    return (
        _logical(node.args[0].shape, kmajor),
        _logical(node.args[1].shape, kmajor),
        _logical(node.shape, writes_transposed(node)),
    )


def is_bmm(node: Node) -> bool:
    if is_matmul(node):
        input_shape = node.args[0].shape
        other_shape = node.args[1].shape
        return len(input_shape) > 2 or len(other_shape) > 2
    return False


def is_fully_connected(node: Node) -> bool:
    if is_linear(node):
        input_shape = gemm_input_shape(node)
        return all(s == 1 for s in input_shape[:-1])

    if is_matmul(node):
        input_shape = gemm_input_shape(node)
        if is_bmm(node):
            return input_shape[-2] == 1
        else:
            return all(s == 1 for s in input_shape[:-1])

    return False


def operand_kwargs(node: Node, position: int):
    """Which kwargs of matrix op ``node`` hold the MX scale and the code
    table of its operand ``position`` (a GEMM's input 0 or weight 1, an
    attention's query 0, key 1 or value 2)?  A pair of names, each None
    for an operand that takes none (a plain attention's, a split cache's
    residual)."""
    kwargs = _OPERAND_KWARGS.get(node.target, _GEMM_OPERAND_KWARGS)
    return kwargs.get(position, (None, None))


def is_pooling(node: Node) -> bool:
    return node.target in [
        # Core Aten IR
        aten._adaptive_avg_pool2d,
        aten._adaptive_avg_pool3d,
        aten.adaptive_avg_pool1d,
        aten.avg_pool1d,
        aten.avg_pool2d,
        aten.avg_pool3d,
        aten.max_pool2d_with_indices,
        aten.max_pool3d_with_indices,
        # export_for_training IR
        aten.adaptive_avg_pool2d.default,
        aten.avg_pool2d.default,
        aten.max_pool2d.default,
        # NHWC variants (after the data-layout transform)
        torch.ops.quantized_ops.max_pool2d.default,
        torch.ops.quantized_ops.avg_pool2d.default,
        torch.ops.quantized_ops.adaptive_avg_pool2d.default,
        torch.ops.quantized_ops._adaptive_avg_pool2d.default,
    ]


def is_reshape_op(node: Node) -> bool:
    """Is ``node`` a ``permute``?"""
    return node.target == torch.ops.aten.permute.default


def moves_only_unit_dims(node: Node) -> bool:
    """Is ``node`` a ``permute`` that leaves every element where it was:
    one that moves only dims of extent 1 (``[1, 1, 32, 64, 1]`` permuted
    to ``[1, 1, 1, 32, 64]``)?"""
    if node.target != torch.ops.aten.permute.default:
        return False
    shape = getattr(node.args[0], "shape", None)
    if shape is None:
        return False
    rank = len(shape)
    order = [d % rank for d in node.args[1] if shape[d] != 1]
    return order == sorted(order)


def is_prunable_op(node: Node) -> bool:
    """Operations that can be safely deleted from fx.Graph."""
    if node.target == torch.ops.aten.alias.default:
        return True

    # A slice from 0 to the end of the input tensor; a negative start counts
    # from the end, so ``x[:, -1:]`` of a single row is one too.
    if node.target == torch.ops.aten.slice.Tensor:
        dim = get_arg_value(node, 1, "dim", 0)
        start = get_arg_value(node, 2, "start")
        end = get_arg_value(node, 3, "end")
        step = get_arg_value(node, 4, "step", 1)
        if start is not None and start < 0 and hasattr(node.args[0], "shape"):
            start = max(start + node.args[0].shape[dim], 0)
        if start is not None and start != 0 or step != 1:
            return False
        if end is not None and hasattr(node.args[0], "shape"):
            return end >= node.args[0].shape[dim]
        return (start is None and end is None) or end == INT64_MAX

    # An expand at its input's rank to its input's own sizes, each written
    # out or as -1: one of more dims (``expand(x, [1, -1, -1])`` of a 2-D
    # ``x``) adds a dim.
    if node.target == torch.ops.aten.expand.default:
        inp = node.args[0]
        val = getattr(inp, "value", inp.meta.get("val"))
        return (
            isinstance(val, torch.Tensor)
            and len(node.args[1]) == val.dim()
            and all(
                x == -1 or x == size for x, size in zip(node.args[1], val.shape)
            )
        )

    # A pad of zero width on every side keeps its input as it is.
    if node.target in (aten.constant_pad_nd.default, aten.pad.default):
        return not any(node.args[1])

    # A cat of one tensor joins nothing: it is that tensor.
    if node.target == aten.cat.default:
        return len(node.args[0]) == 1

    # A same-dtype cast is a pure pass-through.
    if node.target == torch.ops.aten._to_copy.default:
        dtype = get_arg_value(node, 1, "dtype")
        inp = node.args[0]
        val = getattr(inp, "value", inp.meta.get("val"))
        return isinstance(val, torch.Tensor) and dtype == val.dtype

    return False


def is_nop(node: Node) -> bool:
    """
    The following operations do not require any computation nor handling
    on the memory placement side. Generate a NOP instruction for these ops
    to keep the compute graph intact.  A permute that moves only dims of
    one element (``moves_only_unit_dims``) is one: it renames dims and
    leaves every element where it was, as a reshape does.
    """
    if is_prunable_op(node) or moves_only_unit_dims(node):
        return True

    # A select operation that selects the entire tensor
    if node.target == torch.ops.aten.select.int:
        shape = getattr(node.args[0], "shape", None)
        return shape is not None and shape[node.args[1]] == 1

    # A clone to the contiguous format, core ATen's ``contiguous``, copies
    # nothing on the accelerator: layout is logical, and a DMA reads through
    # any strides.  The FX graph keeps it only to stay executable.
    if node.target == torch.ops.aten.clone.default:
        return node.kwargs.get("memory_format") == torch.contiguous_format

    return node.target in [
        torch.ops.aten.as_strided.default,
        torch.ops.aten.lift_fresh_copy.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.view.default,
    ]


def is_aliasing_op(node: Node) -> bool:
    """``node`` is a second name for its input's bytes under a different shape
    — a ``view`` / ``reshape`` / ``squeeze`` / ``unsqueeze`` / size-1 ``select``
    that regroups or drops dims, computing nothing.  Such a node sitting
    *between* two fused compute stages breaks the single-iteration-space
    assumption and is relocated to the fused module's boundary by the
    iteration-space normalizer (see ``iteration_space.py``).  A nop
    that also preserves the shape (same in/out) can stay inside the fused
    chain.
    """
    if not is_nop(node):
        return False
    inp = node.args[0]
    return (
        hasattr(node, "shape")
        and hasattr(inp, "shape")
        and tuple(node.shape) != tuple(inp.shape)
    )


# --------------------------------------------------------------------------
# Buffers and compute in a bufferized graph, as the passes after
# bufferization read it.  The ``voyager.*`` ops are looked up at call time:
# they are registered by ``bufferize.ops``, which imports this module.
# --------------------------------------------------------------------------

_WHILE_LOOP = torch.ops.higher_order.while_loop
_COND = torch.ops.higher_order.cond


def placeholder_nodes(gm: GraphModule) -> list:
    """The placeholders of ``gm``, in order."""
    return [n for n in gm.graph.nodes if n.op == "placeholder"]


# The ops whose graph operands hold ops of their own: a cond's branches, a
# while_loop's condition and body.
CONTROL_FLOW_OPS = (
    torch.ops.higher_order.cond,
    torch.ops.higher_order.while_loop,
)


def nested_graph_modules(model: GraphModule) -> Iterator[GraphModule]:
    """Yield ``model``, then every ``cond`` branch and ``while_loop``
    graph under it, at any depth."""
    yield model
    for node in model.graph.nodes:
        if node.target not in CONTROL_FLOW_OPS:
            continue
        for branch in node.args:
            if isinstance(branch, Node) and branch.op == "get_attr":
                yield from nested_graph_modules(getattr(model, branch.target))


def subgraph_module(gm: GraphModule, target) -> Optional[GraphModule]:
    """Which GraphModule of ``gm`` does ``target`` name: a loop body, a cond
    branch or a fused submodule?  ``None`` if it names no GraphModule."""
    try:
        sub = gm.get_submodule(str(target))
    except AttributeError:
        return None
    return sub if isinstance(sub, GraphModule) else None


def produces_tensor(node: Node) -> bool:
    """Does ``node`` yield a tensor (or a tuple holding one), as opposed to
    an index, counter or SymInt from loop-counter arithmetic, which carries
    no memory space?"""
    return _holds_tensor(node.meta.get("val", getattr(node, "value", None)))


def _holds_tensor(value) -> bool:
    """Is ``value`` a tensor, or a tuple or list holding one?"""
    if isinstance(value, (tuple, list)):
        return any(isinstance(e, torch.Tensor) for e in value)
    return isinstance(value, torch.Tensor)


# The ops that convert a tensor to another dtype in a lowered graph: the
# ``_to_copy`` an exported model's ``to``, and a training graph's
# ``prims.convert_element_type`` (``lowering_decompositions``), become.
CAST_OPS = frozenset({aten._to_copy.default})


def is_float_cast(node: Node) -> bool:
    """Is ``node`` a cast that converts one floating-point dtype into
    another, such as float32 to bfloat16?  A kernel converts its result as
    it writes it, so such a cast is an elementwise op like any other.  A
    cast to or from an integer or bool dtype (an index, a mask) is not one,
    and neither is a cast that keeps the dtype (``is_prunable_op``)."""
    if node.op != "call_function" or node.target not in CAST_OPS:
        return False
    source = node.args[0] if node.args else None
    if not isinstance(source, Node):
        return False
    source_value = getattr(source, "value", source.meta.get("val"))
    result_value = getattr(node, "value", node.meta.get("val"))
    if not isinstance(source_value, torch.Tensor):
        return False
    if not isinstance(result_value, torch.Tensor):
        return False
    return (
        source_value.dtype.is_floating_point
        and result_value.dtype.is_floating_point
        and source_value.dtype != result_value.dtype
    )


def is_elementwise_node(node: Node) -> bool:
    """Does ``node`` compute one result element from the elements at the
    same position of its operands: an elementwise op (``is_elementwise_op``)
    or a cast between floating-point dtypes (``is_float_cast``)?"""
    return is_elementwise_op(node) or is_float_cast(node)


def is_compute_node(node: Node) -> bool:
    """Is ``node`` a tile-compute op subject to the destination-passing rule:
    one that yields a tensor and performs arithmetic?  A fused
    ``call_module`` is one compute op.

    ``is_compute_op`` is an allowlist of ATen and quantized ops, so the
    memory, control-flow and counter primitives around a kernel -- the
    buffer producer ``alloc``, the ``zeros`` / ``ones`` fills, the
    ``insert`` store, the async DMA and its ``async_wait``, the index
    arithmetic (``increment_indices`` / ``delinearize_index``), the slot-read
    ``select`` and the multi-output ``getitem`` -- are all excluded by not
    being in it.
    """
    if not produces_tensor(node):
        return False
    return node.op == "call_module" or is_compute_op(node)


def kernel_inputs(node: Node) -> list:
    """The values kernel ``node`` takes, one per input it reads, in order: a
    group's ``call_module`` one per argument, as its submodule's placeholders
    stand for them (it may take a value twice, read at two tile maps); a bare op
    its distinct operands (``all_input_nodes``)."""
    if node.op != "call_module":
        return list(node.all_input_nodes)
    inputs = []
    torch.fx.map_arg(node.args, inputs.append)
    return inputs


def is_kernel_node(node: Node) -> bool:
    """Is ``node``, in a graph not yet bufferized, an op that runs as a
    kernel or inside one: a compute node, or a cast between floating-point
    dtypes (``is_float_cast``)?  Inside a bufferized nest such a cast is not
    a compute node of its own: it rides the store of the op that produces
    its operand.
    """
    return is_compute_node(node) or is_float_cast(node)


def owns_storage(node: Node) -> bool:
    """Is ``node`` a buffer rather than a name for one: a model input, a
    weight, an explicit ``voyager.alloc``, or a tensor the host materializes
    outside the accelerator (a ``pad`` to the hardware unrolling, a slice, a
    cast), which the memory plan gives an address like any other DRAM
    buffer?"""
    if node.op in ("placeholder", "get_attr"):
        return True
    if node.op != "call_function":
        return False
    return (
        node.target is torch.ops.voyager.alloc.default or "memory" in node.meta
    )


def is_scalar_work(op: Node, values: Optional[Mapping] = None) -> bool:
    """Is ``op`` a scalar compute op: a model op (an ``aten`` or
    ``quantized_ops`` one) whose result and every tensor operand hold one
    element, wherever they live -- DRAM, a scratchpad tile, another such
    op's result?  The CPU runs it, in a kernel's nest too, and it is not
    bufferized.  ``False`` for a view (``is_nop``) and for a store
    (``store_destination``), which moves data.

    Args:
        op: The node.
        values: What each node holds, for a graph whose nodes' own values
            are not what they compute (a pass's ops carry their whole op's);
            ``None`` reads each node's ``meta["val"]`` (else ``value``).
    """
    if op.op != "call_function" or is_nop(op):
        return False
    if getattr(op.target, "namespace", None) not in ("aten", "quantized_ops"):
        return False
    if store_destination(op) is not None:
        return False

    def value_of(node):
        if values is not None:
            return values.get(node)
        return node.meta.get("val", getattr(node, "value", None))

    result = value_of(op)
    results = list(result) if isinstance(result, (tuple, list)) else [result]
    operands = [value_of(n) for n in op.all_input_nodes]
    tensors = results + [v for v in operands if _holds_tensor(v)]
    return all(isinstance(v, torch.Tensor) and v.numel() == 1 for v in tensors)


def held_by_cpu(node) -> bool:
    """Is ``node`` a scalar compute op's result (``is_scalar_work``) that
    owns no storage (``owns_storage``, as one the program returns does),
    which the CPU holds in a local variable and the IR names as a scalar?
    ``False`` for an op of several results (a ``topk``): each result picked
    from it (``getitem``) is stored in a buffer of its own."""
    value = getattr(node, "meta", {}).get("val", getattr(node, "value", None))
    return (
        isinstance(node, Node)
        and is_scalar_work(node)
        and not isinstance(value, (tuple, list))
        and not owns_storage(node)
    )


# The in-place writes a bufferized graph stores into the buffer they name:
# ``transform()`` makes every write functional, copying a buffer's final
# contents back with a ``copy_`` (``functionalize_buffer_writes``), and
# bufferization folds a scatter into a buffer back into one of these.
STORE_OPS = (aten.copy_.default, aten.index_put_.default)


def index_write(node: Node) -> Optional[Tuple[Node, int, Node, Node]]:
    """What does ``node`` write, when it is an ``index_put`` (or its store,
    ``index_put_``) that indexes one dim and takes every other whole,
    replacing (not accumulating): ``(base, dim, index, value)``, ``value``
    landing at positions ``index`` along ``dim`` of ``base``'s contents?
    ``None`` for any other node."""
    if node.op != "call_function" or node.target not in (
        aten.index_put.default,
        aten.index_put_.default,
    ):
        return None
    base, indices, value, *rest = node.args
    accumulate = rest[0] if rest else node.kwargs.get("accumulate", False)
    named = [
        (dim, index) for dim, index in enumerate(indices) if index is not None
    ]
    if accumulate or len(named) != 1:
        return None
    ((dim, index),) = named
    return base, dim, index, value


def written_contents(node: Node) -> Optional[Node]:
    """Whose contents does ``node`` write: the operand an in-place ATen op
    writes (``written_operands``), or the input a functional write
    (``FUNCTIONAL_WRITES``) replaces part of?  ``None`` for any other
    node."""
    if node.op != "call_function":
        return None
    if node.target in FUNCTIONAL_WRITES:
        return node.args[0]
    written = written_operands(node)
    return written[0] if len(written) == 1 else None


def written_buffer(node: Node) -> Optional[Node]:
    """Which buffer or input do ``node``'s contents end up in: the one the
    graph's end copies them back into (``written_back``), following the
    functional writes of them (``FUNCTIONAL_WRITES``)?  ``None`` for a
    value no buffer takes."""
    while True:
        for user in node.users:
            if (
                user.target is aten.copy_.default
                and user.args[1] is node
                and user.args[0].op in ("get_attr", "placeholder")
            ):
                return user.args[0]
        writes = [
            user
            for user in node.users
            if user.target in FUNCTIONAL_WRITES and user.args[0] is node
        ]
        if len(writes) != 1:
            return None
        (node,) = writes


def contents_readers(node: Node) -> list:
    """Which nodes read value ``node``, other than a ``copy_`` storing it
    back into a buffer at the graph's end (``written_back``)?"""
    return [
        user
        for user in node.users
        if not (user.target is aten.copy_.default and user.args[1] is node)
    ]


def written_back(graph, target: str) -> Optional[Node]:
    """Which ``copy_`` stores buffer ``target``'s final contents back into it
    at the end of ``graph`` (``functionalize_buffer_writes``)?  ``None``
    when the graph does not write it."""
    for node in graph.find_nodes(op="call_function", target=aten.copy_.default):
        destination = node.args[0]
        if (
            destination.op in ("get_attr", "placeholder")
            and destination.target == target
        ):
            return node
    return None


def store_destination(node: Node) -> Optional[Node]:
    """Which name of a buffer does ``node`` write and return, when it is a
    store (``STORE_OPS``)?  ``None`` for any other node."""
    if node.op == "call_function" and node.target in STORE_OPS:
        return node.args[0]
    return None


def results_own_storage(node: Node) -> bool:
    """Does ``node``, an op of several results, write each into a buffer of
    its own: is every reader of it the pick of one result (``getitem``)
    that owns its storage (``owns_storage``)?  Such is an op the CPU
    computes on DRAM; ``False`` for an op of one result."""
    value = getattr(node, "value", None)
    return (
        isinstance(value, (tuple, list))
        and bool(node.users)
        and all(
            user.target is operator.getitem and owns_storage(user)
            for user in node.users
        )
    )


def viewed_buffer(node: Node) -> Optional[Node]:
    """Which buffer's bytes does ``node`` name?  ``None`` when ``node``
    writes bytes of its own.

    Some nodes allocate nothing: they are a second name for a buffer that
    already exists, and so take its space rather than a space of their own.

      * a ``voyager.subview`` -- a window onto a buffer (the slot a step
        reads);
      * a NOP (``reshape``, ``view``, a same-dtype ``to``) -- the same bytes;
      * ``getitem`` of a ``while_loop`` -- the loop wrote the carried buffer
        in place, so its result *is* that buffer;
      * ``getitem`` of a ``cond`` -- the ``cond``, which computes into the
        destination its ``insert`` names and so owns no space either;
      * a store (``copy_`` / ``index_put_``) the control processor runs --
        the destination it writes and returns.

    Everything else writes a tensor of its own and owns it -- including an
    ``aten.select`` that reads a sub-tensor (a *slot* is a ``subview``, so a
    select here is a model slicing a tensor) and a ``to.dtype`` that really
    converts.
    """
    if node.target is torch.ops.voyager.subview.default or is_nop(node):
        return node.args[0]

    if (destination := store_destination(node)) is not None:
        return destination

    if node.target is operator.getitem:
        src, index = node.args[0], node.args[1]
        if src.target is _WHILE_LOOP:
            carried = list(src.args[2])
            if index < len(carried):
                return carried[index]
        if src.target is _COND:
            return src
    return None


def names_before_write(name: Node, write: Optional[Node] = None) -> list:
    """Which nodes name the contents ``name`` names before ``write``?

    ``name`` (with every ``get_attr`` of its target, when it is one) and each
    node reached from those, other than ``write``, that names the same bytes: a
    view of one (``viewed_buffer``: a window, a nop, a store's result) or a
    functional write of one (``FUNCTIONAL_WRITES``), whose result is those bytes
    updated in place where bufferization stores it.  A name reached only through
    ``write`` holds its update.
    """
    starts = [name]
    if name.op == "get_attr":
        starts = list(name.graph.find_nodes(op="get_attr", target=name.target))
    names, frontier = dict.fromkeys(starts), list(starts)
    while frontier:
        node = frontier.pop()
        for user in node.users:
            if user is write or user in names:
                continue
            if viewed_buffer(user) is node or (
                user.target in FUNCTIONAL_WRITES and user.args[0] is node
            ):
                names[user] = None
                frontier.append(user)
    return list(names)


def reads_before_write(name: Node, write: Optional[Node] = None) -> list:
    """Which nodes read the contents ``name`` names before ``write``
    (``names_before_write``)?  Each node other than ``write`` that takes one of
    those names as an operand, except a view of it and a store into it; a
    functional write of one reads it, as it copies it wherever it is not
    stored in place."""
    names = names_before_write(name, write)
    named = set(names)
    reads = {}
    for node in names:
        for user in node.users:
            if user is write or store_destination(user) is node:
                continue
            if user in named and user.target not in FUNCTIONAL_WRITES:
                continue
            reads[user] = None
    return list(reads)


def passed_whole(node: Node, codebooks: set) -> bool:
    """Is ``node`` an operand handed to its op whole rather than tiled into a
    slot, and so exempt from the Scratchpad rule: a codebook / qmap (a
    *param*, which carries no space at all), or a scalar (one element, in
    DRAM or a local variable of the CPU)?  A builder loads neither."""
    if node in codebooks:
        return True
    val = node.meta.get("val", getattr(node, "value", None))
    return isinstance(val, torch.Tensor) and val.numel() == 1


# --------------------------------------------------------------------------
# Op kinds by short name (``op_name``), as the pass planners read a kernel
# --------------------------------------------------------------------------

# Ops that return their first operand's dims unchanged: a reduction of a
# whole row inside one op, a quantize, a decode, a cast.
SAME_DIMS_OP_NAMES = frozenset(
    {
        "softmax",
        "_softmax",
        "log_softmax",
        "_log_softmax",
        "layer_norm",
        "rms_norm",
        "quantize",
        "dequantize",
        "_to_copy",
        "clone",
        "slice",
        "constant_pad_nd",
    }
)
# Ops whose results are ``(scales, codes, ...)`` of their first operand.
BLOCK_QUANTIZE_OP_NAMES = frozenset(
    {"quantize_mx", "quantize_mx_outlier", "quantize_affine"}
)
# Ops that fold dims of their first operand into fewer values.  ``max`` and
# ``min`` do so only in their ``default`` and ``dim`` overloads
# (``is_reduction``); their other overloads are elementwise.
REDUCTION_OP_NAMES = frozenset(
    {"sum", "mean", "amax", "amin", "any", "var", "std", "prod"}
)
_SELECTING_REDUCTION_NAMES = frozenset({"max", "min"})
# Ops keeping the k largest or smallest values along a dim, which stays,
# at k.
_TOP_K_NAMES = frozenset({"topk"})
_ADAPTIVE_AVERAGE_POOL_NAMES = frozenset(
    {"adaptive_avg_pool2d", "_adaptive_avg_pool2d"}
)
VIEW_OP_NAMES = frozenset({"view", "reshape"})
PERMUTE_OP_NAMES = frozenset({"permute"})


def op_name(node):
    """The short name of a ``call_function`` node's op, an in-place op's
    without its underscore: ``add`` for ``aten.add_.Tensor``."""
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return getattr(node.target, "__name__", str(node.target))
    name = schema.name.split("::")[-1]
    if name.endswith("_") and not name.startswith("_"):
        return name[:-1]
    return name


def is_data_move(node):
    """Is ``node`` a data move a DMA load can do as it copies (fusion
    README, Layout ops): a slice (a step per dim included), a permute that
    moves elements, or a constant pad?  A permute of dims of one element
    only is a view and no move."""
    if node.op != "call_function":
        return False
    if node.target in (aten.slice.Tensor, aten.constant_pad_nd.default):
        return True
    return node.target is aten.permute.default and not moves_only_unit_dims(
        node
    )


def is_view(node):
    """Whether ``node`` only regroups or renames its operand's elements: a
    view, a reshape, a squeeze, a permute of dims of one element
    (``is_nop``); no ``as_strided``, which may move them."""
    if node.op != "call_function":
        return False
    if node.target is aten.as_strided.default:
        return False
    return is_nop(node)


def commutes_with_views(node):
    """Does ``node`` commute with a view that moves or picks elements (a
    permute, a view or reshape, a slice, an expand), so the view may be
    taken through it onto its operands?  An ATen pointwise op does: each
    result element reads the elements at its position of operands that
    broadcast by position.  A ``quantized_ops`` op does not: it reads block
    scales and codebooks, which a view would misplace."""
    return (
        is_elementwise_node(node)
        and getattr(node.target, "namespace", None) == "aten"
    )


def is_per_tensor_qdq(node: Node) -> bool:
    """Is ``node`` a quantize or a dequantize every element of which reads
    its input's element at its own position and nothing positional else:
    one scale and at most one zero point of one element, no block, and no
    seed (a seeded, stochastic rounding draws per position)?  Its lookup
    tables are indexed by value, not by position."""
    if node.op != "call_function" or node.target not in (
        torch.ops.quantized_ops.quantize.default,
        torch.ops.quantized_ops.dequantize.default,
    ):
        return False
    scale = get_arg_value(node, 1, "scale")
    zero_point = get_arg_value(node, 2, "zero_point")
    return (
        all(
            not isinstance(value, Node) or math.prod(value.shape) == 1
            for value in (scale, zero_point)
        )
        and get_arg_value(node, 3, "axes") is None
        and get_arg_value(node, 4, "block_size") is None
        and get_arg_value(node, 7, "seed") is None
    )


def is_window(node):
    """Whether ``node`` only reads a run of one dim of its operand, every
    ``window_step``-th element of it: a ``slice``, which a pass reads as a
    window of the operand's buffer."""
    return node.op == "call_function" and node.target is aten.slice.Tensor


def is_read_in_place(node):
    """Whether a reader reads the ``slice`` ``node`` where it lies in its
    operand's buffer, as a window of it, rather than from a copy: a slice of
    step 1 with literal bounds, one run of the buffer or equal runs a fixed
    pitch apart, which a load reads by address and the runtime resolves for
    a host op (``resolve_window``, runtime/GraphUtils.cc).  View lowering
    folds it into a ``voyager.subview`` (``lower_views``), unless a write
    lands in the buffer before a read of it."""
    if not is_window(node) or window_step(node) != 1:
        return False
    bounds = (get_arg_value(node, 2, "start"), get_arg_value(node, 3, "end"))
    return not any(isinstance(bound, Node) for bound in bounds)


def composed_window_offset(carried, offset, stride):
    """Where along a dim does a window start that sits at ``offset`` of a
    window starting at ``carried`` with step ``stride``, as one value?  An
    ``int`` is a literal; anything else is a value computed at run time (a
    node, or the scalar a reference names).  ``None`` when no one value
    says it: both start at run time, or one starting at run time meets a
    step or a nonzero literal start."""
    if isinstance(carried, int) and isinstance(offset, int):
        return carried + offset * stride
    if not isinstance(offset, int) and carried == 0 and stride == 1:
        return offset
    if isinstance(offset, int) and offset == 0:
        return carried
    return None


class PresentedDim(NamedTuple):
    """One dim of a window stated over a buffer's presented dims: the
    dim's extent in the presentation, the window's offset, size and step
    along it, and the dim of the window's source it stands for (``None``
    for a dim the source does not present: one the window squeezes, or a
    unit dim it takes one element of)."""

    extent: int
    offset: object
    size: int
    stride: int
    source_dim: Optional[int]


def presented_window(extents, window, squeezed, shape) -> Optional[list]:
    """A window over a buffer of ``extents`` as ``PresentedDim``s over the
    buffer presented so that the window's dims are ``shape``, the dims a
    view of the window regroups it into; ``None`` when no presentation of
    the buffer makes the regrouped region one window of it.

    A window dim the view keeps is kept.  Window dims the view merges or
    splits are one run of the buffer only when every one but the first
    spans its whole extent at step 1; the run splits into the view's dims
    when its length and its start are whole multiples of the inner dims'
    span, and the buffer is presented with the run's dims so split.

    Args:
        extents: The buffer's dims the window indexes.
        window: The window's ``(offsets, sizes, strides)``, one entry per
            dim of ``extents``; an offset that is no ``int`` is known only
            at run time.
        squeezed: The window dims its result drops.
        shape: The dims the view presents the window's result at.
    """
    offsets, sizes, strides = (list(arg) for arg in window)
    kept = [d for d in range(len(sizes)) if d not in squeezed]
    dims = []
    i = j = 0

    def carry(d, source_dim):
        dims.append(
            PresentedDim(
                extents[d], offsets[d], sizes[d], strides[d], source_dim
            )
        )

    position = 0
    while i < len(kept) or j < len(shape):
        d = kept[i] if i < len(kept) else None
        # The squeezed dims ahead of ``d`` stay in place.
        while position < len(sizes) and (d is None or position < d):
            if position in squeezed:
                carry(position, None)
            position += 1
        if d is not None and j < len(shape) and sizes[d] == shape[j]:
            carry(d, j)
            i, j, position = i + 1, j + 1, d + 1
            continue
        if d is not None and sizes[d] == 1:
            carry(d, None)
            i, position = i + 1, d + 1
            continue
        if j < len(shape) and shape[j] == 1:
            dims.append(PresentedDim(1, 0, 1, 1, j))
            j += 1
            continue
        if d is None or j >= len(shape):
            return None
        # The fewest window dims and view dims of one element count.
        i_end, j_end = i + 1, j + 1
        run, wanted = sizes[d], shape[j]
        while run != wanted:
            if run < wanted and i_end < len(kept):
                run *= sizes[kept[i_end]]
                i_end += 1
            elif wanted < run and j_end < len(shape):
                wanted *= shape[j_end]
                j_end += 1
            else:
                return None
        merged = kept[i:i_end]
        if merged != list(range(merged[0], merged[-1] + 1)):
            return None
        if any(strides[m] != 1 for m in merged) or not isinstance(
            offsets[d], int
        ):
            return None
        if any(offsets[m] != 0 or sizes[m] != extents[m] for m in merged[1:]):
            return None
        span = math.prod(extents[m] for m in merged)
        start = offsets[d] * math.prod(extents[m] for m in merged[1:])
        inner = math.prod(shape[j + 1 : j_end])
        if span % inner or start % inner:
            return None
        dims.append(PresentedDim(span // inner, start // inner, shape[j], 1, j))
        for k in range(j + 1, j_end):
            dims.append(PresentedDim(shape[k], 0, shape[k], 1, k))
        i, j, position = i_end, j_end, merged[-1] + 1
    while position < len(sizes):
        if position in squeezed:
            carry(position, None)
        position += 1
    return dims


def window_step(node):
    """How many elements apart along its dim does the window ``node``
    (``is_window``) read?  1 for a contiguous run."""
    return get_arg_value(node, 4, "step", 1)


def window_start(node, extent):
    """Where along its dim does the window ``node`` (``is_window``) start,
    counted from 0 on a dim of ``extent`` elements?  A negative start counts
    from the end, and a start past either end is clamped to it, as
    ``aten.slice`` reads it."""
    start = get_arg_value(node, 2, "start", 0) or 0
    if start < 0:
        start += extent
    return max(0, min(start, extent))


def permutation(node, rank):
    """The dim order a ``permute`` / ``transpose`` ``node`` applies."""
    if op_name(node) == "permute":
        return [d % rank for d in get_arg_value(node, 1, "dims")]
    first = get_arg_value(node, 1, "dim0") % rank
    second = get_arg_value(node, 2, "dim1") % rank
    order = list(range(rank))
    order[first], order[second] = order[second], order[first]
    return order


def inverse_permutation(order):
    """The dim order that undoes a permute by ``order``: entry ``d`` is
    where dim ``d`` of the permute's source lands in its result."""
    inverse = [0] * len(order)
    for position, dim in enumerate(order):
        inverse[dim] = position
    return inverse


def moved_dims(order, sizes):
    """Which dims of a value of ``sizes`` does a permute by ``order`` take
    out of order?  The dims longer than one element whose place among such
    dims changes, in the permute's result order; empty when it moves no
    element (it reorders dims of one element only).

    Args:
        order: The source dim each result dim takes (``permutation``).
        sizes: The source's sizes: a whole value's, or a tile's.
    """
    kept = [dim for dim in order if sizes[dim] > 1]
    return [dim for dim, place in zip(kept, sorted(kept)) if dim != place]


def is_global_pool(node):
    """Whether ``node`` is an adaptive average pool to a 1x1 output: a mean
    over its operand's spatial dims, which keeps them at size 1."""
    if op_name(node) not in _ADAPTIVE_AVERAGE_POOL_NAMES:
        return False
    return all(size == 1 for size in get_arg_value(node, 1, "output_size"))


def is_reduction(node):
    """Whether ``node`` folds dims of its first operand into fewer values:
    a sum, mean, amax, amin, any, var, std or prod, a ``max`` / ``min`` over
    a dim or over every element, a ``topk`` (its dim kept, at k) or a global
    average pool (``is_global_pool``).  The one classifier the pass
    planners and the normalizer share."""
    if node.op != "call_function":
        return False
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return False
    name = op_name(node)
    if name in REDUCTION_OP_NAMES or is_top_k(node) or is_global_pool(node):
        return True
    return name in _SELECTING_REDUCTION_NAMES and schema.overload_name in (
        "",
        "dim",
    )


def is_top_k(node):
    """Whether ``node`` keeps the k largest or smallest values along a dim
    (``topk``), a reduction whose dim stays, at k."""
    return node.op == "call_function" and op_name(node) in _TOP_K_NAMES


def _schema_argument(node, name, default):
    """Argument ``name`` of ``node``, found by its op's schema, so an
    overload that moves it (``var.correction``'s keyword-only ``keepdim``,
    ``var.dim``'s ``unbiased`` ahead of it) is read right; ``default`` when
    the op has no such argument or the call leaves it out."""
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return default
    for position, argument in enumerate(schema.arguments):
        if argument.name != name:
            continue
        if argument.kwarg_only:
            return node.kwargs.get(name, default)
        return get_arg_value(node, position, name, default)
    return default


def reduction_dims_as_written(node):
    """The dims reduction ``node`` names, as written (negative ones
    counting from the end), a global pool's spatial dims; empty for a
    reduction over every dim."""
    if is_global_pool(node):
        # The spatial dims: the last two, or the two ahead of the channels
        # for the channels-last twin the data-layout pass makes.
        return (-3, -2) if is_channels_last(node) else (-2, -1)
    # ``topk`` names one dim, the last when the call leaves it out.
    dims = _schema_argument(node, "dim", -1 if is_top_k(node) else None)
    if dims is None or isinstance(dims, bool):
        return ()
    if isinstance(dims, int):
        return (dims,)
    return tuple(dims)


def reduced_dims(node, rank):
    """The dims reduction ``node`` reduces, as sorted non-negative indices;
    every dim when it names none."""
    dims = reduction_dims_as_written(node)
    if not dims:
        return list(range(rank))
    return sorted(d % rank for d in dims)


def keeps_dims(node):
    """Whether a reduction ``node`` keeps its reduced dims, at size 1 (as a
    global pool does) or, a ``topk``'s, at k."""
    if is_global_pool(node) or is_top_k(node):
        return True
    return bool(_schema_argument(node, "keepdim", False))


# The dim of a group or batch norm's input that holds its channels.
CHANNEL_DIM = 1


def group_norm_groups(node, shape):
    """Which elements does group norm ``node`` normalize together, on an
    input of ``shape``?  ``(channels per group, spatial dims)``: each run of
    that many channels along ``CHANNEL_DIM`` is normalized over its channels
    and every spatial dim, so a tile holds the spatial dims whole and the
    channels in whole groups."""
    num_groups = get_arg_value(node, 1, "num_groups")
    channels = shape[CHANNEL_DIM]
    spatial = list(range(CHANNEL_DIM + 1, len(shape)))
    return channels // num_groups, spatial


# Where a conv takes its group count.
CONV_GROUPS_ARG = 6


def conv_channel_dim(node):
    """Which dim of conv ``node``'s input and result its channels are: the
    one ahead of its positions, -2 for a ``conv1d``, -3 for a
    ``conv2d``."""
    return -2 if op_name(node) == "conv1d" else -3


def is_windowed_depthwise_conv(node, shapes):
    """Is ``node`` a depthwise ``conv1d`` or channels-first ``conv2d``: one
    group per channel, as many output channels as input ones?  Its channels
    are then independent, so a tile may cut them.  ``shapes`` gives each
    operand's shape."""
    if op_name(node) not in ("conv1d", "conv2d") or is_channels_last(node):
        return False
    channels = shapes[node.args[0]][conv_channel_dim(node)]
    groups = get_arg_value(node, CONV_GROUPS_ARG, "groups", 1)
    return groups == channels == shapes[node.args[1]][0]


# --------------------------------------------------------------------------
# Operand transforms
# --------------------------------------------------------------------------


_BROADCAST_OPS = (
    torch.ops.aten.expand.default,
    torch.ops.aten.repeat.default,
)


def _tensor_value(node):
    """``node``'s traced tensor, or ``None`` — a multi-output op holds a tuple,
    which none of the addressing below can read."""
    if not isinstance(node, Node):
        return None
    value = getattr(node, "value", None)
    return value if isinstance(value, torch.Tensor) else None


def is_relayout_op(node: Node) -> bool:
    """A node that only re-addresses a single tensor: it shares elements or
    moves them, but computes none, so an index map replays through it exactly.
    """
    return (
        node.op == "call_function"
        and (
            is_nop(node) or is_reshape_op(node) or node.target in _BROADCAST_OPS
        )
        and len(node.all_input_nodes) == 1
    )


def _repeat_through(source: Node, ops, out: torch.Tensor):
    """Do ``ops``, applied to ``source``, amount to nothing more than repeating
    one of its dims?  If so, by how much: ``(1, 4, 1)`` says dim 1 was repeated
    4x and nothing else changed.  ``None`` if they do anything else.

    Proved by running the ops rather than by recognizing them, so it does not
    matter which ops they are.  Number the elements of ``source`` 0, 1, 2, ...
    and push *that* through ``ops``; the result says, for every position of
    ``out``, which element of ``source`` it reads.  Compare it against
    ``repeat_interleave``, which is what a pure repeat reads.  Equal everywhere
    => the ops only share elements along ``dim``, and the consumer can read
    ``index // factor`` of ``source`` instead of a materialized copy.

    Example: ``source`` ``[[0, 1, 2], [3, 4, 5]]`` through GQA's
    ``unsqueeze -> expand -> reshape`` gives ``[[0, 1, 2], [0, 1, 2],
    [3, 4, 5], [3, 4, 5]]`` — element for element what a repeat of 2 on dim 0
    gives, so: ``(2, 1)``.

    The shape checks up front are what make ``dim`` and ``factor`` well defined
    (with two dims growing there is no single repeat to compare against), and
    they reject most candidates before building a tensor.
    """
    value = _tensor_value(source)
    if value is None:
        return None
    shape = tuple(value.shape)
    out_shape = tuple(out.shape)
    if len(shape) != len(out_shape):
        return None

    grown = [d for d, (a, b) in enumerate(zip(shape, out_shape)) if a != b]
    if len(grown) != 1:
        return None
    dim = grown[0]
    factor, remainder = divmod(out_shape[dim], shape[dim])
    if remainder or factor < 2:
        return None

    seed = torch.arange(math.prod(shape)).reshape(shape)
    index = seed
    for n in ops:
        index = n.target(
            *(index if a is n.args[0] else a for a in n.args), **n.kwargs
        )
    if not torch.equal(index, seed.repeat_interleave(factor, dim=dim)):
        return None

    repeat = [1] * len(shape)
    repeat[dim] = factor
    return tuple(repeat)


def repeated_dims(source: Node, ops):
    """How much do ``ops``, applied to ``source`` one after another, repeat
    its dims?  ``(1, 4, 1)`` when they repeat dim 1 four times, each element
    ``i`` of it read as ``i // 4`` (``_repeat_through``); ``None`` when they
    do anything else."""
    out = _tensor_value(ops[-1])
    if out is None:
        return None
    return _repeat_through(source, ops, out)


def is_broadcast_op(node: Node) -> bool:
    """Whether ``node`` is an ``expand`` or a ``repeat``, which share or copy
    its operand's elements along a dim."""
    return node.op == "call_function" and node.target in _BROADCAST_OPS


@dataclass(frozen=True)
class Interleave:
    """Where a window of interleaved blocks reads its source: along source
    dim ``dim``, features come in groups of ``count`` blocks of ``block``,
    and the window holds block ``index`` of each group, so its feature
    ``f`` is the source's ``(f // block) * count * block + index * block +
    f % block``."""

    dim: int
    block: int
    count: int
    index: int


def interleaved_window_steps(shape, interleave: "Interleave", size: int):
    """The views that read part ``interleave.index`` (``size`` features) of
    a tensor of ``shape`` whose parts interleave along ``interleave.dim``:
    the view of that dim as ``[groups, count * block]``, the slice of the
    part's block of each group, and the reshape back.  Returns each as
    ``(target, arguments after the operand)``, in order.
    A later program reads the part through these views, which its load
    does (``load_moves``)."""
    dim = interleave.dim % len(shape)
    block, count = interleave.block, interleave.count
    shape = list(shape)
    groups = shape[:dim] + [shape[dim] // (count * block), count * block]
    groups += shape[dim + 1 :]
    span = interleave.index * block, (interleave.index + 1) * block
    whole = shape[:dim] + [size] + shape[dim + 1 :]
    return [
        (torch.ops.aten.view.default, (groups,)),
        (torch.ops.aten.slice.Tensor, (dim + 1, *span)),
        (torch.ops.aten.reshape.default, (whole,)),
    ]


def last_two_swapped(rank: int) -> list:
    """The ``permute`` dims of a ``rank``-d tensor's last two dims swapped,
    the transpose a GEMM operand is read through."""
    return [*range(rank - 2), rank - 1, rank - 2]


def swaps_last_two_dims(node: Node) -> bool:
    """Whether ``node`` transposes its input's last two dims — the ``Kᵀ`` an
    attention ``Q @ Kᵀ`` leaves on its weight."""
    if node.op != "call_function":
        return False
    src = node.args[0]
    if (value := _tensor_value(src)) is None:
        return False
    return node.target is torch.ops.aten.permute.default and [
        d % value.ndim for d in node.args[1]
    ] == last_two_swapped(value.ndim)


def weight_is_ck(node: Node) -> bool:
    """Whether GEMM ``node``'s right operand is physically stored
    ``[contraction, out]`` (``gemm_layout``)."""
    return gemm_layout(node).weight == "ck"


def weight_transforms(node: Node, repeated=None):
    """The transforms fused onto a GEMM weight, and the operand beneath them.

    An attention ``Q @ Kᵀ`` fuses ``K.transpose(-2, -1)`` onto the weight, and
    GQA the repeat that turns 8 KV heads into 32.  Neither is emitted:
    ``transposed`` folds into the DMA (the fetch swaps its last two dims and
    ``async_load`` ``.mT``s the tile into the bank), ``repeat`` into the
    block offset (``grid_index // repeat[d]`` blocks in, so four query heads
    share one KV tile).  A repeat is the load's (``repeated_loads``).

    A ``dequantize`` -- a KIVI KV cache, packed in DRAM -- does *not* fold into
    the addressing, because it computes: it comes back for the builder to run on
    the fetched tile, which is what lets the cache stay packed all the way into
    the bank.

    Only transforms over an external operand — a placeholder, i.e. something
    the fused submodule is handed rather than computes — count; anything else
    comes back unchanged.

    Args:
        node: The GEMM's operand.
        repeated: The values a kernel input's load repeats, its last two
            dims then swapped or not -> ``(input, swapped, repeat)``
            (``repeated_loads``); None for none.

    Returns:
        ``(node, transposed, repeat, dequant)``: the operand the
        transforms read, followed by the transforms themselves.
    """
    inner = node
    dequant = None
    if inner.target is torch.ops.quantized_ops.dequantize.default:
        dequant = inner
        inner = inner.args[0]

    if repeated and inner in repeated:
        source, swapped, repeat = repeated[inner]
        return source, swapped, repeat, dequant

    # A ``Kᵀ`` sits under the decode, never over it (``_insert_transpose_op``
    # hoists it there).  The decode is none the wiser: the tile the fetch
    # transposes into the bank is the one it was written against.
    transposed = swaps_last_two_dims(inner)
    if transposed:
        inner = inner.args[0]

    if inner.op == "placeholder":
        return inner, transposed, None, dequant

    return node, False, None, None


def activation_transforms(node: Node):
    """The transpose fused onto a GEMM activation, and the operand beneath it.

    A weight gradient ``dYᵀ @ X`` fuses ``dY.transpose(-2, -1)`` onto its
    activation, and the transpose folds into the DMA as a weight's does.
    Only a transpose over an external operand -- a placeholder -- counts.

    Returns:
        ``(node, transposed)``: the operand the transpose reads, and whether
        there is one.
    """
    if swaps_last_two_dims(node) and node.args[0].op == "placeholder":
        return node.args[0], True
    return node, False


# --------------------------------------------------------------------------
# Dtype access
# --------------------------------------------------------------------------


def stored_bytes(node):
    """Bytes ``node``'s tensors take in DRAM, from their shapes and stored
    dtypes (``result_dtypes``)."""
    value = getattr(node, "value", None)
    values = value if isinstance(value, (tuple, list)) else [value]
    total = 0
    for tensor, dtype in zip(values, result_dtypes(node, len(values))):
        if isinstance(tensor, torch.Tensor):
            total += math.ceil(
                tensor.numel() * dtype_byte_size(dtype or tensor.dtype)
            )
    return total


def dtype_byte_size(dtype):
    """Bytes occupied by one element of ``dtype`` (fractional for sub-byte).

    Serves both a ``torch.dtype`` and this project's dtype names, a
    ``torch.`` prefix aside (``dtypes.parse_dtype``): a quantized dtype
    takes its own width (``int4``, ``fp8_e4m3``, ``posit8_1``, a lookup
    table its index's), a PyTorch dtype its item size, a boolean one bit.

    Args:
        dtype: A ``torch.dtype`` or a dtype name.

    Returns:
        Element size in bytes; below one for sub-byte formats.

    Raises:
        ValueError: ``dtype`` names no dtype.
    """
    parsed = parse_dtype(str(dtype).removeprefix("torch."))
    if parsed == torch.bool:
        return 1 / 8
    if isinstance(parsed, QuantizedDtype):
        return parsed.bits / 8.0
    return float(parsed.itemsize)


def get_dtype_width(dtype) -> int:
    """Element width in bits, derived from the canonical ``dtype_byte_size``
    so the dtype-name parsing lives in exactly one place."""
    return round(dtype_byte_size(dtype) * 8)


def node_dtype_bits(node, default: Optional[int] = None):
    """Element width in bits of ``node``'s tensor, read from the graph.

    Prefers the compiler's tracked storage dtype (``meta['dtype']``, e.g. an
    NF4 weight) over the traced tensor dtype.  A multi-output node --
    ``quantize_mx`` gives ``(scale, quantized)`` -- carries one tracked dtype
    per output and gives one width per output in that order; every other node
    gives a single width.

    Args:
        node: The FX node to size, or ``None`` for an absent operand.
        default: Width to return when there is no node to size; omit to raise.

    Returns:
        The element width in bits, or one per output for a multi-output node.

    Raises:
        ValueError: If ``node`` is not an FX node and ``default`` is ``None``.
    """
    if not isinstance(node, Node):
        if default is None:
            raise ValueError(f"node {node} has no dtype to size the operand")
        return default

    dtype = node.meta.get("dtype")
    value = getattr(node, "value", None)
    if value is None:
        value = node.meta.get("val")

    if isinstance(dtype, (list, tuple)):
        # One tracked dtype per output; a ``None`` entry is an output left at
        # the dtype it was traced with.
        return [
            get_dtype_width(d if d is not None else v.dtype)
            for d, v in zip(dtype, value)
        ]
    if dtype is not None:
        return get_dtype_width(dtype)
    if isinstance(value, (list, tuple)):
        return [get_dtype_width(v.dtype) for v in value]
    return get_dtype_width(value.dtype)


# --------------------------------------------------------------------------
# Shape and tiling geometry
# --------------------------------------------------------------------------


def reshape_preserves_full_blocks(
    input_shape: tuple[int, ...],
    input_axis: int,
    output_shape: tuple[int, ...],
    output_axis: int,
    group_size: int,
) -> bool:
    if math.prod(input_shape) != math.prod(output_shape):
        return False

    if group_size == 1:
        return True

    input_minor = math.prod(input_shape[input_axis + 1 :])
    output_minor = math.prod(output_shape[output_axis + 1 :])

    return (
        input_minor == output_minor
        and input_shape[input_axis] % group_size == 0
        and output_shape[output_axis] % group_size == 0
    )


def tensor_alloc_bytes(numel, dtype, bank_width, vector_lanes=None):
    """Bytes one on-chip tensor of ``numel`` ``dtype`` elements occupies.

    The store path writes whole beats of ``vector_lanes`` values as whole
    ``bank_width``-byte words, and masks neither end: a tensor is charged the
    beats it takes to cover ``numel``, not the bytes its elements occupy, and
    a beat whose payload is not a whole number of words (a sub-byte dtype)
    also writes past its own end.  Both overshoots are reserved here --
    otherwise they land on the next buffer -- and the total is aligned to
    ``bank_width``.

    Charging beats rather than elements only matters when ``numel`` is not a
    whole number of them: a tile always is, but a CSR row-pointer or nonzero
    capacity need not be, and one of those is charged a whole beat for its
    handful of entries.  The tile search and the memory planner both size
    through here, so a tile the search accepts is a tile the planner can
    place.

    Args:
        numel: Element count of the tensor (or of one bank of a banked one).
        dtype: Its logical dtype (``meta['dtype']`` when quantized).
        bank_width: Allocation alignment and store-word width, bytes;
            ``None`` disables the alignment and the tail slack.
        vector_lanes: Store-beat width, elements; ``None`` charges the
            payload alone (a DRAM tensor, written byte-exact by the DMA).
    """

    def _align_size(size):
        if bank_width is None:
            return size
        return (size + bank_width - 1) // bank_width * bank_width

    size = math.ceil(numel * dtype_byte_size(dtype))
    if vector_lanes is not None and bank_width is not None:
        beat = math.ceil(vector_lanes * dtype_byte_size(dtype))
        beats = math.ceil(numel / vector_lanes)
        size = (beats - 1) * beat + _align_size(beat)
    return int(_align_size(size))


def window_read_tail(
    shape, strides, first, dtype, allocated, bank_width, vector_lanes
):
    """Bytes a vector fetch of a strided window of an on-chip buffer reads
    past the buffer's ``allocated`` bytes (``tensor_alloc_bytes``).

    The fetch reads each run of consecutive elements as whole vectors of
    ``vector_lanes`` from the run's first element, so a run that starts
    inside a vector or is no whole number of them is read up to
    ``vector_lanes - 1`` elements past its end (half of each row of a
    rotary, read as padded rows); the read ends on a whole word.  The tile
    search and the memory planner both count it through here, so a tiling
    the search fits leaves room for every such read below the scratchpad's
    top.

    Args:
        shape: The window's shape.
        strides: Its strides, in elements of the buffer.
        first: Its first element's position in the buffer.
        dtype: The buffer's logical dtype (``meta['dtype']`` when
            quantized).
        allocated: The buffer's bytes.
        bank_width: Store-word width, bytes.
        vector_lanes: Elements in a vector.
    """
    run = 1
    outer = len(shape)
    for dim in reversed(range(len(shape))):
        if shape[dim] != 1 and strides[dim] != run:
            break
        run *= shape[dim]
        outer = dim
    last_run = first + sum(
        (shape[dim] - 1) * strides[dim] for dim in range(outer)
    )
    end = last_run + math.ceil(run / vector_lanes) * vector_lanes
    return max(0, tensor_alloc_bytes(end, dtype, bank_width) - allocated)


# --- outlier CSR producers and consumers -------------------------------------


def csr_quantize_node(node):
    """The ``quantize_mx_outlier`` ``node`` lowers, or ``None``.

    A bare node is its own; a fused ``call_module`` carries it as an op of
    its submodule.
    """
    target = torch.ops.quantized_ops.quantize_mx_outlier.default
    if node.op == "call_function" and node.target is target:
        return node
    if node.op != "call_module":
        return None
    submod = node.meta.get("submodule")
    if not isinstance(submod, GraphModule):
        return None
    return next(
        (
            n
            for n in submod.graph.nodes
            if n.op == "call_function" and n.target is target
        ),
        None,
    )


def csr_consumers(producer):
    """The GEMMs that consume the outlier CSR ``producer`` emits.

    Each is the bare ``linear_mx`` / ``matmul_mx`` or the fused
    ``call_module`` around one, reached from the producer's ``getitem``
    results through any nop view in between (the reshape between a decoder
    layer and ``lm_head``).
    """
    found = []
    for use in producer.users:
        if use.target is not operator.getitem:
            continue
        stack = list(use.users)
        while stack:
            user = stack.pop()
            if is_nop(user):
                stack.extend(user.users)
                continue
            anchor = get_anchor_node(user)
            if anchor is None or not is_gemm_op(anchor):
                continue
            if anchor.kwargs.get("A_indptr") is None or user in found:
                continue
            found.append(user)
    return found
