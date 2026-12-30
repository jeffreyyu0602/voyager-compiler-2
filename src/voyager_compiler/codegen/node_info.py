import itertools
import logging
import math
from typing import Iterator, List, Mapping, NamedTuple, Optional, Tuple

import torch
from torch.fx import GraphModule, Node

# Re-exported: both predicates read the op classes ``aten_classifier``
# writes down, and are imported from here across codegen.
from voyager_compiler.codegen.aten_classifier import (  # noqa: F401
    is_compute_op,
    is_elementwise_op,
    register_compute_op,
)
from voyager_compiler.ops import is_conv2d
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
    torch.ops.quantized_ops.sdpa_forward.default: {},
    torch.ops.quantized_ops.sdpa_backward.default: {},
    torch.ops.quantized_ops.sdpa_mx.default: {
        0: ("query_scale", "input_code"),
        1: ("key_scale", "weight_code"),
        2: ("value_scale", "weight_code"),
    },
}


# The flash attentions: aten's, its microscaling twin, and a backend's own
# (``register_flash_attention``).
FLASH_ATTENTION_OPS = {
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.quantized_ops.sdpa_mx.default,
}


def register_flash_attention(op) -> None:
    """Register ``op``, an op of a backend's own library, as a flash
    attention."""
    register_compute_op(op)
    FLASH_ATTENTION_OPS.add(op)


class MatrixOp(NamedTuple):
    """How a GEMM of a backend's own library stores its operands: a letter for
    each of the last two dims, the outermost first. ``k`` is summed over, ``n``
    the output features, ``r`` the rows."""

    input: str
    weight: str
    result: str


# A backend's own GEMMs (``register_matrix_op``).
MATRIX_OPS = {}


def register_matrix_op(op, input: str, weight: str, result: str) -> None:
    """Register ``op``, an op of a backend's own library with the operands
    ``input``, ``weight`` and maybe ``weight_scale`` and ``bias``, as a GEMM
    whose load may swap the last two dims of the weight and its scale.  The
    orders are as ``MatrixOp`` has them."""
    register_compute_op(op)
    MATRIX_OPS[op] = MatrixOp(input, weight, result)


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
    if getattr(node.target, "namespace", None) not in (
        "quantized_ops",
        "voyager",
    ):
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
    """Whether each channel of a conv is a group of its own, and gives one."""
    groups = _groups(node)
    if groups == 1:
        return False
    return {node.args[0].shape[-3], node.shape[-3]} == {groups}


def is_grouped_conv(node: Node) -> bool:
    """Whether a conv has groups of several channels, or that give several:
    no unit takes these."""
    return _groups(node) != 1 and not is_depthwise_conv(node)


def _groups(node: Node) -> int:
    return get_arg_value(node, 6, "groups", 1) if is_conv2d(node) else 1


def operand_kwargs(node: Node, position: int):
    """Which kwargs of matrix op ``node`` hold the MX scale and the code
    table of its operand ``position`` (a GEMM's input 0 or weight 1, an
    attention's query 0, key 1 or value 2)?  A pair of names, each None
    for an operand that takes none (a plain attention's, a split cache's
    residual)."""
    kwargs = _OPERAND_KWARGS.get(node.target, _GEMM_OPERAND_KWARGS)
    return kwargs.get(position, (None, None))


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


# --------------------------------------------------------------------------
# Buffers, writes and control flow in a graph.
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


def ops_to_softmax(gemm: Node) -> list:
    """The ops from what reads ``gemm``'s result on to a softmax of its rows,
    that one too, each of which computes a row from the same row of its
    operands; an empty list if there is no such softmax."""
    ops, op = [], gemm
    while len(op.users) == 1:
        (op,) = op.users
        ops.append(op)
        last = len(gemm.shape) - 1
        if op.target is torch.ops.aten.softmax.int:
            return ops if op.args[1] % (last + 1) == last else []
        cuts_columns = (
            op.target is torch.ops.aten.slice.Tensor
            and op.args[1] % (last + 1) == last
        )
        keeps_rows = (
            is_elementwise_node(op)
            and op.shape[:-1] == gemm.shape[:-1]
            and all(n.value.is_floating_point() for n in op.all_input_nodes)
        )
        if not cuts_columns and not keeps_rows:
            return []
    return []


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


# The in-place writes into the buffer they name.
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


# The ops that compute an element from its whole row.
_NORMS = (
    torch.ops.aten.layer_norm.default,
    torch.ops.aten.rms_norm.default,
)


def whole_row_dims(node) -> int:
    """How many last dims a norm or a softmax takes whole, 0 for any other op
    or another dim."""
    if node.target in _NORMS:
        return len(node.args[1])
    if node.target is torch.ops.aten.softmax.int:
        return int(node.args[1] % len(node.shape) == len(node.shape) - 1)
    return 0


def divisors(size) -> List[int]:
    """The numbers that ``size`` is a multiple of, from 1 on."""
    return [d for d in range(1, size + 1) if size % d == 0]


def largest_block(sizes, most) -> int:
    """The most rows, ``most`` at the most, that equal blocks of dims of
    ``sizes`` rows can have; 0 if ``most`` is less than one."""
    blocks = map(math.prod, itertools.product(*map(divisors, sizes)))
    return max((block for block in blocks if block <= most), default=0)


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
        # The spatial dims.
        return (-2, -1)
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


# --------------------------------------------------------------------------
# Dtype access
# --------------------------------------------------------------------------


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


# --- outlier CSR producers and consumers -------------------------------------
