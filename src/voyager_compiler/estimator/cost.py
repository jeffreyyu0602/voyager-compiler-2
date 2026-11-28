"""What each compute dispatch of the bufferized program costs, and the DRAM
bytes of a tile.

A dispatch's price is the one its kernel's search gave the pass it runs,
which bufferization stamped on it (``DispatchStamp``): the estimator reads
it and prices no pass itself.  Its ideal cycles -- the op's work at the
unit's peak rate -- are reported beside it as its utilization.  DRAM bytes
apply to the copies only (``insert`` is zero-time DPS bookkeeping);
byte counts use the physical storage dtype via ``dtype_byte_size``
(sub-byte / quantized aware), so packed formats report their real
footprint.
"""

import math
from typing import Tuple

import torch
from torch.fx import Node

# Reporting estimates with Voyager's formulas for now; they are to be made
# backend-general.
from voyager_compiler.backend.voyager.cost.pricing import (
    ConvPass,
    matrix_pass_cycles,
)
from voyager_compiler.codegen.bufferize.utils import DISPATCH_META
from voyager_compiler.codegen.node_info import (
    conv_reduction_dims,
    dtype_byte_size,
    get_anchor_node,
    is_fully_connected,
    is_pooling,
    subgraph_module,
)
from voyager_compiler.codegen.tiling import Loop, MappingPoint
from voyager_compiler.estimator.model import OpInfo
from voyager_compiler.hardware_config import AcceleratorConfig
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import get_arg_value

# The mapping levels a nest is told apart by: L1 and L2, the levels the IR's
# ``Tiling`` records (level 0 is the PE).
_NEST_LEVELS = (1, 2)
_WITH_SCRATCH = torch.ops.higher_order.with_scratch


def _val(node):
    """The node's propagated tensor value: ``.value`` at the top level, or the
    exported ``meta['val']`` inside loop / cond bodies (mirrors codegen).

    For a multi-output node whose value is a tuple (e.g. ``quantize_mx`` ->
    ``(scale, quantized)``), return its largest tensor — the quantized tile,
    not the small per-block scale — so it is sized like the op it represents."""
    if not isinstance(node, Node):
        return None
    for v in (getattr(node, "value", None), node.meta.get("val")):
        if isinstance(v, torch.Tensor):
            return v
        if isinstance(v, (tuple, list)):
            tensors = [t for t in v if isinstance(t, torch.Tensor)]
            if tensors:
                return max(tensors, key=lambda t: t.numel())
    return None


def _shape(node) -> Tuple[int, ...]:
    """Every node ``_shape`` is asked about is a node of interest (an anchor, a
    tile buffer, a DMA operand) that must carry a shape, so a missing value is
    an error, not a silent ``None`` (``_val`` already reduces a multi-output
    node to its representative tensor)."""
    v = _val(node)
    if v is None:
        raise ValueError(f"{node} has no shape (a sized value is required)")
    return tuple(int(d) for d in v.shape)


def _dtype(node):
    """Logical (quantized) dtype string if present, else the physical dtype."""
    dt = node.meta.get("dtype") if isinstance(node, Node) else None
    if dt is not None:
        return dt
    return _val(node).dtype


def _dtypes(out_node, *in_nodes) -> str:
    """``in,...->out`` logical dtypes, for the op's calibration signature."""
    ins = ",".join(str(_dtype(n)) for n in in_nodes if isinstance(n, Node))
    return f"{ins}->{_dtype(out_node)}"


# --------------------------------------------------------------------------
# DRAM traffic
# --------------------------------------------------------------------------


def tile_bytes(buffer_node: Node, sizes) -> int:
    """Physical bytes of a ``sizes`` tile of ``buffer_node`` (rounded up; a
    sub-byte dtype gives a fractional bytes-per-element)."""
    n = math.prod(sizes)
    return math.ceil(n * dtype_byte_size(_dtype(buffer_node)))


def pool_taps(anchor) -> int:
    """Input lane groups a pool fetches per output group: its window's taps
    (``map_pool2d`` in ``toolchain/Pooling.h`` runs the fetch
    ``reduce_count = kH * kW`` times per output).  An adaptive pool's
    window is its input over its output."""
    if "adaptive" in str(anchor.target):
        return math.prod(anchor.args[0].shape) // math.prod(anchor.shape)
    kernel = get_arg_value(anchor, 1, "kernel_size")
    kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
    return kh * kw


# --------------------------------------------------------------------------
# Tiling
# --------------------------------------------------------------------------


def tiling_text(node: Node) -> str:
    """The tiling the search chose for dispatch ``node``
    (``DispatchStamp.tiling``), as the Operations sheet's and the Op
    calibration sheet's ``Tiling`` cell: its buffers' most slots, then a
    matrix op's L1 and L2 loops with a blocking above 1 in loop order
    (``slots 1; L1 OX128 IC8; L2 OC8 OX2``), or a grid's tile sizes and
    counts.  Blank for a dispatch that runs no matrix op."""
    stamp = node.meta[DISPATCH_META]
    if stamp.tiling is None:
        return ""
    parts = [f"slots {stamp.slots}"]
    mapping = stamp.tiling
    if isinstance(mapping, MappingPoint):
        for level in _NEST_LEVELS:
            ranked = sorted(
                Loop, key=lambda loop: mapping.loop_orders[loop][level]
            )
            loops = [
                f"{loop.name}{mapping.loop_blockings[loop][level]}"
                for loop in ranked
                if mapping.loop_blockings[loop][level] > 1
            ]
            parts.append(" ".join([f"L{level}", *loops]))
    else:
        tile = "x".join(str(t) for t in mapping.tile_sizes)
        grid = "x".join(str(g) for g in mapping.grid)
        parts.append(f"tile {tile} grid {grid}")
    return "; ".join(parts)


# --------------------------------------------------------------------------
# Compute cycles
# --------------------------------------------------------------------------


def conv_pass(conv: Node) -> ConvPass:
    """The ``ConvPass`` of ``conv``, read off its own shapes, which a built
    kernel gives its tile."""
    channels, kernel_h, kernel_w = conv_reduction_dims(conv)
    output = _shape(conv)
    if conv.kwargs.get("layout") == "nhwc":
        batch, out_h, out_w, features = output
    else:
        batch, features, out_h, out_w = output
    return ConvPass(
        channels=channels,
        groups=get_arg_value(conv, 6, "groups", 1),
        kernel=(kernel_h, kernel_w),
        batch=batch,
        output=(out_h, out_w),
        features=features,
    )


def _anchor(node: Node) -> Node:
    """The op whose shapes dispatch ``node`` is reported by: a fused
    module's or a ``with_scratch`` region's GEMM / conv / pool / pointwise
    op (``get_anchor_node``), else ``node`` itself."""
    if node.op != "call_function" or node.target is not _WITH_SCRATCH:
        return get_anchor_node(node)
    region = subgraph_module(node.graph.owning_module, node.args[0].target)
    ops = [
        n
        for n in region.graph.nodes
        if n.op in ("call_function", "call_module")
    ]
    gemm = next((n for n in ops if is_gemm_op(get_anchor_node(n))), None)
    return get_anchor_node(gemm if gemm is not None else ops[-1])


def op_info(node: Node, cost: AcceleratorConfig) -> OpInfo:
    """What dispatch ``node`` costs: the price its builder stamped
    (``DispatchStamp.price``, the search's ``PassTerms`` of the pass it
    runs), and its ideal (100%-utilization) cycles, reported beside it.  A
    GEMM's ideal uses the ``unroll[0]*unroll[1]`` systolic throughput, a
    conv the array's rate for it (``pricing.matrix_pass_cycles``), a
    fully-connected GEMM the lanes of its unit (the matrix-vector unit's,
    or the vector unit's for a dot product), any other op the
    ``unroll[1]`` lane count.

    All shapes come from the *anchor* -- the real GEMM/conv/vector op
    (``_anchor``).  Its inner nodes are shape-propagated at fusion, so
    ``anchor.args[i]`` is unambiguously the i-th operand (a fused
    wrapper's args may interleave scales / codes / bias).

    Args:
        node: The dispatch.
        cost: The ``AcceleratorConfig``.

    Raises:
        NotImplementedError: Its builder stamped it with no price, so
            nothing says what it costs.
    """
    stamp = node.meta[DISPATCH_META]
    if stamp.price is None:
        raise NotImplementedError(
            f"{node.name}: a dispatch its builder stamped with no price"
        )
    anchor = _anchor(node)
    out = _shape(anchor)

    if is_conv2d(anchor):
        macs = math.prod(out) * math.prod(conv_reduction_dims(anchor))
        ideal = matrix_pass_cycles(macs, cost.pe_array_size, conv_pass(anchor))
        detail = {
            "macs": macs,
            "input": _shape(anchor.args[0]),
            "weight": _shape(anchor.args[1]),
            "output": out,
            "dtypes": _dtypes(anchor, anchor.args[0], anchor.args[1]),
            "tiling": tiling_text(node),
        }
        return OpInfo(node.name, "conv", ideal, detail, stamp.price)

    if is_gemm_op(anchor):
        # MACs = prod(out) * K; each output element costs K = in[-1] MACs
        # (folds batch dims; works for linear / matmul / bmm).
        inp = _shape(anchor.args[0])
        macs = math.prod(out) * inp[-1]
        divisor = max(1, cost.pe_array_size[0] * cost.pe_array_size[1])
        if is_fully_connected(anchor):
            divisor = (
                cost.matrix_vector_lanes
                if stamp.price.engine == "mvm"
                else cost.vector_lanes
            )
        detail = {
            "macs": macs,
            "input": inp,
            "weight": _shape(anchor.args[1]),
            "output": out,
            "dtypes": _dtypes(anchor, anchor.args[0], anchor.args[1]),
            "tiling": tiling_text(node),
        }
        ideal = math.ceil(macs / divisor)
        return OpInfo(node.name, "gemm", ideal, detail, stamp.price)

    # Vector op: work is the larger of input / output element count -- a
    # reduction reads its whole input to make a smaller output.  Use the
    # anchor's primary input (all_input_nodes[0]) to skip qmap / codebook
    # operands.
    in_nodes = anchor.all_input_nodes
    in_shape = _shape(in_nodes[0]) if in_nodes else ()
    ops = max(math.prod(out), math.prod(in_shape))
    if is_pooling(anchor):
        # A pool's work is one fetched lane group per window tap and output.
        ops = math.prod(out) * pool_taps(anchor)
    detail = {
        "ops": ops,
        "input": in_shape,
        "output": out,
        "dtypes": _dtypes(anchor, *in_nodes[:1]),
        "tiling": tiling_text(node),
    }
    ideal = math.ceil(ops / max(1, cost.vector_lanes))
    return OpInfo(node.name, "vector", ideal, detail, stamp.price)
