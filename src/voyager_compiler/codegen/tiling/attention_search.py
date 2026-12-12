"""The tile search of a flash attention.

``tile_attention`` is op fusion's entry: it folds a grouped-query attention
into plain attention (``plan_gqa_fold``), decides the kernel's accumulator
and causal-mask dtypes, and has ``attention_op_tiling`` search it -- that
enumerates the query / key tile lengths, keeps those the backend's model
fits on chip, maps each one's products -- bare 2-D GEMMs of the tile shapes
-- through the GEMM search (``get_tiling``) and prices every candidate over
its products' results.  ``attention_operand_shapes`` gives each operand's
on-chip tile under a candidate.
"""

import logging
import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import torch
from torch.fx import Node

from voyager_compiler.codegen.node_info import (
    FLASH_ATTENTION_OPS,
    attention_shapes,
    query_kmajor,
)
from voyager_compiler.codegen.tiling.kernel_graph import load_moves, read_kernel
from voyager_compiler.codegen.tiling.matrix_search import prefetch_tilings
from voyager_compiler.codegen.tiling.runtime_model import (
    AttentionTiling,
    CannotFuse,
    GridTiling,
    Loop,
    TileConstraint,
    TileResult,
    pad_head,
    pick,
)
from voyager_compiler.codegen.tiling.tiler import search_tiling
from voyager_compiler.hardware_config import float_accumulator
from voyager_compiler.codegen.tiling.traversal import tile_counts
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.shape_prop import get_arg_value, set_node_value

logger = logging.getLogger(__name__)

# The dtype of an ``is_causal`` kernel's mask table under ``bool_mask``: int1
# codes (0 keeps, -1 drops) a per-tensor scale turns into the fill.
INT1_MASK = "int1"
# The optional positional operands of a flash attention, by position.
_OPTIONAL_OPERANDS = {
    3: "attn_mask",
    6: "query_residual",
    7: "key_residual",
    8: "value_residual",
    9: "residual_mask",
}
# The operands whose block loads do data moves (``attention_loads``): the
# query, key and value and, under microscaling, their block scales.
_MOVED_OPERANDS = (
    "query",
    "key",
    "value",
    "query_scale",
    "key_scale",
    "value_scale",
)


@dataclass
class GqaFoldPlan:
    """How a grouped-query attention folds into plain MHA: the ``g_head`` query
    heads sharing a KV head become ``g_head`` extra query rows (``Sq ->
    g_head*Sq``), so K/V read once per KV head and reuse across the group.
    ``g_head == 1`` is the non-GQA no-op (shapes unchanged).  A mask with
    one head the group shares (``mask_broadcast``) is not folded: folded
    query row ``r`` reads its row ``r % sq_orig``."""

    g_head: int
    sq_orig: int
    kbatch: Tuple[int, ...]  # the folded batch = the KV heads
    sq_eff: int  # folded query length = g_head * Sq
    q_fold_shape: Tuple[int, ...]
    out_fold_shape: Tuple[int, ...]  # the pipeline's (folded) output
    out_unfold_shape: Tuple[int, ...]  # the SDPA node's real output
    mask_broadcast: bool
    # A per-query-head mask's folded shape; ``None`` when nothing folds.
    mask_fold_shape: Optional[Tuple[int, ...]]


def plan_gqa_fold(q, k, v, mask, out_shape, num_q_blocks):
    """Plan the GQA fold for an SDPA whose Q/K/V are ``[*batch, seq, d]``.

    Args:
        q, k, v: The query, key and value shapes, in logical order.
        mask: The explicit mask's shape, ``None`` without one.
        out_shape: The output's shape as stored.
        num_q_blocks: The query block count the folded rows must divide.

    Returns:
        A :class:`GqaFoldPlan`, or ``None`` when unfoldable: a grouped
        non-head batch dim, a query length the block count can't divide, or
        a mask head layout other than per-query-head / broadcast.
    """
    batch = tuple(q[:-2])
    kbatch = tuple(k[:-2])
    nb = len(batch)
    if kbatch != tuple(v[:-2]) or len(kbatch) != nb:
        return None
    group = []
    for qs, ks in zip(batch, kbatch):
        if ks == 0 or qs % ks:
            return None
        group.append(qs // ks)
    if any(g != 1 for g in group[:-1]):
        return None  # only the last batch dim (heads) may be grouped
    g_head = group[-1] if group else 1

    sq, d = q[-2], q[-1]
    sq_eff = g_head * sq
    if sq_eff % num_q_blocks:
        return None
    q_fold_shape = kbatch + (sq_eff, d)

    mask_broadcast = False
    mask_fold_shape = None
    if mask is not None and g_head > 1:
        mb = tuple(mask[:-2])
        m_skv = mask[-1]
        m_head = mb[-1] if mb else 1
        if m_head == batch[-1]:
            # A per-query-head mask reshapes like q, keeping its own batch
            # dims, which may broadcast over the query's.
            mask_fold_shape = mb[:-1] + kbatch[-1:] + (sq_eff, m_skv)
        elif m_head == 1:
            mask_broadcast = True
        else:
            return None
    return GqaFoldPlan(
        g_head=g_head,
        sq_orig=sq,
        kbatch=kbatch,
        sq_eff=sq_eff,
        q_fold_shape=q_fold_shape,
        out_fold_shape=kbatch + (sq_eff, d),
        out_unfold_shape=tuple(out_shape),
        mask_broadcast=mask_broadcast,
        mask_fold_shape=mask_fold_shape,
    )


def _product_node(name, out_dtype, left, right, block_size, scales, codes):
    """A bare 2-D product ``left @ right`` as a node of its own graph, for
    the mapping search: placeholders carrying the operands' tile shapes and
    the logical dtypes of the nodes the tiles are cut from.

    Args:
        name: The node's name, for the search's logging.
        out_dtype: The product's torch dtype.
        left: ``(shape, source)`` -- the tile shape and the FX node it is
            cut from, whose dtype it takes.  Likewise ``right``.
        block_size: The MX block, or ``None`` for an unquantized product.
        scales: Under MX, the ``(shape, source)`` of each operand's block
            scales, left then right.
        codes: Under MX, the two codebook nodes, left then right, each
            ``None`` for a format without one (``fp4``).
    """
    graph = torch.fx.Graph()

    def placeholder(label, source, shape=None):
        ph = graph.placeholder(f"{name}_{label}")
        shape = tuple(source.value.shape) if shape is None else shape
        set_node_value(ph, torch.empty(shape, dtype=source.value.dtype))
        ph.meta["dtype"] = source.meta.get("dtype")
        return ph

    a = placeholder("a", left[1], left[0])
    b = placeholder("b", right[1], right[0])
    if block_size is None:
        node = graph.call_function(
            torch.ops.aten.matmul.default, (a, b), name=name
        )
    else:
        (a_scale, b_scale), (a_code, b_code) = scales, codes
        kwargs = {
            "input_scale": placeholder("a_scale", a_scale[1], a_scale[0]),
            "weight_scale": placeholder("b_scale", b_scale[1], b_scale[0]),
            "block_size": block_size,
        }
        for label, code in (("input_code", a_code), ("weight_code", b_code)):
            if code is not None:
                kwargs[label] = placeholder(label, code)
        node = graph.call_function(
            torch.ops.quantized_ops.matmul_mx.default, (a, b), kwargs, name=name
        )
    set_node_value(
        node, torch.empty((left[0][0], right[0][1]), dtype=out_dtype)
    )
    return node


def _attention_products(node, tq, tkv, head_pad):
    """The two products a ``(tq, tkv)`` attention tile runs, as bare 2-D
    GEMM nodes of the tile shapes (``_product_node``): ``"scores"``, the
    query tile times the transposed key tile, and ``"context"``, the
    probabilities times the value tile.  The probabilities take the query's
    dtype and scales, as the kernel quantizes them so.  The products hold
    the head at ``head_pad`` (``pad_head``), the kernel's tile width."""
    query, key, value = node.args[0], node.args[1], node.args[2]
    block_size = node.kwargs.get("block_size")
    out_dtype = node.value.dtype
    kw = node.kwargs
    if block_size is None:
        codes = scores_scales = context_scales = ()
    else:
        codes = (kw.get("input_code"), kw.get("weight_code"))
        # A block wider than the head is one truncated block.
        head_blocks = math.ceil(head_pad / block_size)
        scores_scales = (
            ((tq, head_blocks), kw["query_scale"]),
            ((head_blocks, tkv), kw["key_scale"]),
        )
        context_scales = (
            ((tq, tkv // block_size), kw["query_scale"]),
            ((tkv // block_size, head_pad), kw["value_scale"]),
        )
    scores = _product_node(
        f"attention_scores_{tq}x{tkv}",
        out_dtype,
        ((tq, head_pad), query),
        ((head_pad, tkv), key),
        block_size,
        scores_scales,
        codes,
    )
    context = _product_node(
        f"attention_context_{tq}x{tkv}",
        out_dtype,
        ((tq, tkv), query),
        ((tkv, head_pad), value),
        block_size,
        context_scales,
        codes,
    )
    products = {"scores": scores, "context": context}
    residual = get_arg_value(node, 7, "key_residual", None)
    if residual is not None:
        # The split cache's residual: plain products over its R positions,
        # the probabilities at the residual query's dtype.
        length = residual.value.shape[-2]
        query_residual = get_arg_value(node, 6, "query_residual")
        products["residual_scores"] = _product_node(
            f"attention_residual_scores_{tq}x{length}",
            out_dtype,
            ((tq, head_pad), query_residual),
            ((head_pad, length), residual),
            None,
            (),
            (),
        )
        products["residual_context"] = _product_node(
            f"attention_residual_context_{tq}x{length}",
            out_dtype,
            ((tq, length), query_residual),
            ((length, head_pad), get_arg_value(node, 8, "value_residual")),
            None,
            (),
            (),
        )
    return products


def get_tiling(node, tiler):
    """``(counts, l3_order)`` (``tile_counts``) for a bare GEMM ``node``,
    which is stamped with its ``TileResult``; ``counts`` is ``None`` for a
    node that is not a matrix op or that no tiling fits.  The
    flash-attention search maps its two products through here."""
    if not is_gemm_op(node):
        return None, None
    result = search_tiling(node, tiler)
    if result is None:
        return None, None
    node.meta["tile_result"] = result
    return tile_counts(node, result.tiling)


def _product_result(product, tiler):
    """The ``TileResult`` ``get_tiling`` stamps on ``product`` -- a mapping,
    or a grid tiling for a product its unit runs one row at a time (a GEMV,
    ``search_grid_kernel``) -- or ``None`` unless it maps as the one
    on-chip tile ``attention_op_tiling`` pins it to, or as that tile's rows
    one by one, each dispatched in turn inside the kernel's step."""
    counts, _ = get_tiling(product, tiler)
    if counts is None:
        return None
    result = product.meta["tile_result"]
    # ``tile_counts`` of a 2-D product: its rows, output features, then
    # reduction.
    rows, features, reduction = counts
    if features != 1 or reduction != 1:
        return None
    if rows != 1 and not (
        isinstance(result.tiling, GridTiling)
        and result.tiling.tile_sizes[0] == 1
    ):
        return None
    return result


def _divisors_descending(n):
    return [d for d in range(n, 0, -1) if n % d == 0]


def attention_op_tiling(node, op, tiler, *, sq_eff, kv_batch, mask_broadcast):
    """The best tiling of a flash-attention node, as its ``TileResult``.

    Enumerates the query / key tile lengths that divide the (GQA-folded)
    query rows and the key rows in multiples of ``op.space.unit`` -- a query
    tile within one head when it is causal or its query K-major over its
    tokens (``query_kmajor``), whose heads' tokens are not contiguous, and
    within one head or spanning whole heads when the group shares its mask
    (``mask_broadcast``), whose rows it reads per head --
    keeps those ``op`` fits on chip, maps each one's products
    (``_attention_products``, the head padded by ``pad_head``) through
    ``get_tiling`` -- so identical shapes share one search, run
    concurrently by ``prefetch_tilings`` -- prices each candidate with
    ``op.cost`` over its products' results, and keeps the ``pick`` under
    the tiler's ``runtime_tolerance``.  The winner's tiling holds each
    product's result (``products``), for the builder to copy onto the
    kernels that run them.

    Args:
        node: The attention node to tile.
        op: Its ``OpModel`` (``RuntimeModel.prepare_attention``).
        tiler: The ``Tiler``.
        sq_eff: Query rows after the GQA fold (``plan_gqa_fold``).
        kv_batch: The key / value batch dims, which lead the loop grid.
        mask_broadcast: The fold's heads share the mask's rows
            (``GqaFoldPlan.mask_broadcast``).

    Returns:
        The winning ``TileResult``; its tiling holds no dtypes yet
        (``tile_attention`` adds them).

    Raises:
        RuntimeError: when no tiling of the operands fits the scratchpad, or
            no tiling's products map on chip.
    """
    query, key, _ = attention_shapes(node)
    sq, head_dim = query[-2:]
    skv = key[-2]
    # Under MX the query and key block along head_dim, the value and the
    # probabilities along the keys, so a key tile holds whole blocks.
    block_size = node.kwargs.get("block_size")
    logger.info(f"Running L2 tiling for attention: {node}")

    unit = op.space.unit
    head_pad = pad_head(head_dim, op.space)
    # Under the GQA fold a query tile must not straddle a head when it is
    # causal (``attention_kv_last``) or K-major over its tokens.
    per_head = get_arg_value(node, 5, "is_causal", False) or query_kmajor(node)
    candidates = []  # (tiling, placement)
    for tq in _divisors_descending(sq_eff):
        if tq % unit and tq != sq_eff:
            continue
        if per_head and sq % tq:
            continue
        if mask_broadcast and sq % tq and tq % sq:
            continue
        for tkv in _divisors_descending(skv):
            if tkv % unit and tkv != skv:
                continue
            if block_size is not None and tkv % block_size:
                continue
            tiling = AttentionTiling(
                tile_sizes=(tq, tkv),
                grid=tuple(kv_batch) + (sq_eff // tq, skv // tkv),
                head_pad=head_pad,
            )
            placement = op.fit(tiling)
            if placement is None:
                continue
            candidates.append((tiling, placement))
    if not candidates:
        raise RuntimeError(
            f"{node}: no tiling of its operands fits the scratchpad"
        )

    products = {
        tiling.tile_sizes: _attention_products(
            node, *tiling.tile_sizes, head_pad
        )
        for tiling, _ in candidates
    }
    # The kernel holds each product's operands whole on chip, so its L2 tile
    # is pinned to the product and the search maps only the L1 / PE levels.
    for pair in products.values():
        for product in pair.values():
            m, k = product.args[0].value.shape
            n = product.args[1].value.shape[-1]
            tiler.constraints[product] = TileConstraint(
                exact=((Loop.IC, k), (Loop.OC, n), (Loop.OX, m))
            )
    prefetch_tilings(
        [
            (product, tiler.model.prepare(product))
            for pair in products.values()
            for product in pair.values()
        ],
        tiler,
    )

    scored = []
    for tiling, placement in candidates:
        results = {
            name: _product_result(product, tiler)
            for name, product in products[tiling.tile_sizes].items()
        }
        if any(result is None for result in results.values()):
            continue
        tiling = replace(tiling, products=results)
        cost = op.price(tiling, placement)
        if cost is None:
            continue
        scored.append(TileResult(tiling, placement, cost))
        logger.info(
            "[tiling] %s: %d x %d -> %.0f cycles, %.1f MB",
            node.name,
            *tiling.tile_sizes,
            cost.latency,
            cost.dram_bytes / 1e6,
        )
    if not scored:
        raise RuntimeError(f"{node}: no tiling of its products maps on chip")

    return pick(scored, tiler.runtime_tolerance)


def attention_scores_dtype(node, config):
    """Which dtype do flash-attention ``node``'s scores take on ``config``'s
    build?  Its two products are GEMMs, so the scores and the output it
    sums are in the accumulation float, and its softmax and running sums
    compute in what they consume, that dtype too; under an integer
    accumulation, dequantized into the product, the attention's result
    dtype.

    Args:
        node: The attention node.
        config: The build's config: its ``accumulation_dtype``.
    """
    accumulator = float_accumulator(config.accumulation_dtype)
    return accumulator or node.value.dtype


def attention_operands(node):
    """Each tensor operand of flash-attention ``node``, by the name the op
    takes it under: ``query``, ``key`` and ``value``, an optional
    positional one by its position's name (``attn_mask``, the residual's)
    and a keyword one by its keyword (the block scales and codebooks)."""
    operands = {
        "query": node.args[0],
        "key": node.args[1],
        "value": node.args[2],
    }
    for position, name in _OPTIONAL_OPERANDS.items():
        operand = get_arg_value(node, position, name, None)
        if isinstance(operand, Node):
            operands[name] = operand
    operands.update(
        (name, operand)
        for name, operand in node.kwargs.items()
        if isinstance(operand, Node)
    )
    return operands


def attention_loads(node):
    """How does flash-attention kernel ``node`` load each operand?

    ``node`` is the attention, or the call of a group holding it and the
    data moves op fusion gave its loads (``fuse_kernels``).  Each chain of
    moves on an operand is one copy of a kernel input (``load_moves``),
    which the operand's block loads do as they copy: a permute and a window
    of the query, the key, the value and, under microscaling, their block
    scales.

    Returns:
        ``(attention, loads)``: the attention op, in the group's kernel
        graph (``read_kernel``) for a group, so its operands are the values
        it reads; and each operand's name (``attention_operands``) ->
        ``(position, move)``: the kernel input it is loaded from, by its
        position among ``kernel_inputs(node)``, and the ``LoadMove`` its
        loads do, ``None`` for a plain load.

    Raises:
        CannotFuse: A move no load of the attention does: on another
            operand, a pad, a repeat, a view behind the moves, or on the
            query a grouped-query attention folds into its rows.
    """
    if node.op != "call_module":
        inputs = node.all_input_nodes
        return node, {
            name: (inputs.index(operand), None)
            for name, operand in attention_operands(node).items()
        }
    kernel = read_kernel(node)
    attention = next(
        op for op in kernel.graph.nodes if op.target in FLASH_ATTENTION_OPS
    )
    moves = load_moves(kernel)
    query, key, _ = attention_shapes(attention)
    loads = {}
    for name, operand in attention_operands(attention).items():
        move = moves.get(operand)
        source = operand if move is None else move.source
        if source.op != "placeholder":
            raise CannotFuse(
                f"{attention.name} reads {operand.name}, which its kernel "
                "computes; a flash attention's kernel only loads"
            )
        if move is not None:
            unbuilt = _unbuilt_move(name, move, query[:-2] != key[:-2])
            if unbuilt is not None:
                raise CannotFuse(
                    f"{attention.name}'s {name} through "
                    f"{', '.join(n.name for n in move.nodes)}: {unbuilt}; "
                    "a flash attention's load doing it is not built",
                    not_built=True,
                )
        source = kernel.input_reads.get(source, source)
        loads[name] = (kernel.inputs.index(source), move)
    return attention, loads


def _unbuilt_move(name, move, folded):
    """Why the block loads of flash-attention operand ``name`` do not do
    ``move`` (a ``LoadMove``), or ``None`` when they do.  ``folded``: the
    attention folds its query heads into rows (``plan_gqa_fold``), which
    reshapes the query and its scales."""
    if name not in _MOVED_OPERANDS:
        return f"the {name}'s loads do no data move"
    if folded and name.startswith("query"):
        return "the query of a grouped-query attention is folded"
    if move.pad is not None:
        return "a pad"
    if move.repeat is not None:
        return "a repeat"
    if move.landed is not None:
        return "a view behind the moves"
    return None


def tile_attention(node, tiler):
    """What is flash-attention kernel ``node``'s tiling, as op fusion
    stamps it?

    Folds a grouped-query attention into plain attention
    (``plan_gqa_fold``) and searches the folded kernel
    (``attention_op_tiling``).  The data moves its loads do
    (``attention_loads``) change none of its tiles, so the search reads the
    attention op, its operands as it reads them.  The kernel's scores,
    softmax state and output sums are in ``attention_scores_dtype``; an
    ``is_causal`` kernel's mask table is int1 codes plus a scale under its
    ``bool_mask``, else the additive fill at that dtype.

    Args:
        node: The attention node, or the call of its group with the moves
            its loads do.
        tiler: The ``Tiler``.

    Returns:
        The ``TileResult``, its ``grid`` the tiling's: the key / value
        batch dims, then the query and key block counts.

    Raises:
        CannotFuse: A move no load of the attention does
            (``attention_loads``).
        NotImplementedError: Q, K and V of different ranks, or below 2, or
            a grouped-query layout that does not fold (``plan_gqa_fold``).
        RuntimeError: No tiling fits (``attention_op_tiling``).
    """
    node, _ = attention_loads(node)
    model = tiler.model
    query, key, _ = attention_shapes(node)
    value = tuple(node.args[2].value.shape)
    if len(query) < 2 or not len(query) == len(key) == len(value):
        raise NotImplementedError(
            f"{node.name}: a flash attention over Q, K, V of ranks "
            f"{len(query)}, {len(key)}, {len(value)}"
        )
    mask = get_arg_value(node, 3, "attn_mask", None)
    mask_shape = tuple(mask.value.shape) if isinstance(mask, Node) else None
    plan = plan_gqa_fold(query, key, value, mask_shape, node.value.shape, 1)
    if plan is None:
        raise NotImplementedError(
            f"{node.name}: a grouped-query layout that does not fold into "
            "plain attention"
        )
    acc_dtype = attention_scores_dtype(node, model.config)
    mask_dtype = None
    if get_arg_value(node, 5, "is_causal", False):
        mask_dtype = INT1_MASK if model.bool_mask else acc_dtype
    op = model.prepare_attention(node, acc_dtype, model.bool_mask)
    result = attention_op_tiling(
        node,
        op,
        tiler,
        sq_eff=plan.sq_eff,
        kv_batch=plan.kbatch,
        mask_broadcast=plan.mask_broadcast,
    )
    tiling = replace(result.tiling, acc_dtype=acc_dtype, mask_dtype=mask_dtype)
    return replace(result, tiling=tiling, grid=tuple(tiling.grid))


def attention_operand_shapes(node, tiling):
    """Each operand of a flash-attention ``node`` -> its FA3 SRAM tile under
    ``tiling``, an ``AttentionTiling`` of query / key tile lengths ``(tq,
    tkv)``, by the role the operand plays (the op's argument name, and
    ``"output"`` for ``node``'s result): the query, the (transposed) key,
    the value, the output, the mask when there is one, under MX each
    operand's block scales, and a split cache's residual operands.  A
    role, not the operand's node, names a tile: one node may be both the
    key and the value, each read as a tile of its own."""
    tq, tkv = tiling.tile_sizes
    query = node.args[0]
    head_dim = query.value.shape[-1]
    tiles = {
        "query": (tq, head_dim),
        "key": (head_dim, tkv),
        "value": (tkv, head_dim),
        "output": (tq, head_dim),
    }
    mask = get_arg_value(node, 3, "attn_mask", None)
    if isinstance(mask, Node):
        tiles["attn_mask"] = (tq, tkv)
    block_size = node.kwargs.get("block_size")
    if block_size is not None:
        # A block wider than the head is one truncated block; along the
        # keys the tile is a whole number of blocks.
        head_blocks = math.ceil(head_dim / block_size)
        tiles["query_scale"] = (tq, head_blocks)
        tiles["key_scale"] = (head_blocks, tkv)
        tiles["value_scale"] = (tkv // block_size, head_dim)
    residual = get_arg_value(node, 7, "key_residual", None)
    if residual is not None:
        # The split cache's residual (``bufferize/attention.py``): its R
        # positions whole, K transposed like the main key's.
        length = residual.value.shape[-2]
        tiles["query_residual"] = (tq, head_dim)
        tiles["key_residual"] = (head_dim, length)
        tiles["value_residual"] = (length, head_dim)
        tiles["residual_mask"] = (tq, length)
    return tiles
