"""Trainium's flash-attention op model, ``TrainiumAttention``: the walk of
a K-major flash attention (``sdpa_kmajor``) under a tiling
(``attention_walk``), the buffers its kernel holds (``buffers``) and its
price, all three read off the schedule ``TrainiumFlashAttention``
(``bufferize/attention.py``) builds from that walk.
"""

import math
from collections import Counter
from dataclasses import dataclass

import torch
from torch._subclasses.fake_tensor import FakeTensor

from voyager_compiler.codegen.node_info import (
    PERMUTE_OP_NAMES,
    attention_shapes,
    node_dtype_bits,
    op_name,
    permutation,
    query_kmajor,
    writes_transposed,
)
from voyager_compiler.codegen.tiling import Cost, OpModel
from voyager_compiler.shape_prop import (
    constant_value,
    get_arg_value,
    state_buffers,
)

from ..hardware import (
    LOCAL,
    PARTITIONS,
    PSUM_LIMIT,
    SBUF_LIMIT,
    SRAM,
    TrainiumPlacement,
    fits_psum,
    half_bank_blocks,
    sbuf_placed_bytes,
    widest_bits,
)
from ..plan.chunks import F32

# The engine of the bias ``-scale·max``, a column between VectorE's
# evictions and ScalarE's exponentials: GpSimd, idle beside them.
BIAS_ENGINE = "gpsimd"
# The engine of every pass but the exponentials, the bias and the TensorE
# products: VectorE, which reads PSUM.
ALU_ENGINE = "vector"


def mask_rows(node):
    """Does attention ``node``'s explicit mask hold a row per query token
    (``[1, 1 or heads, tokens, keys]``), which each query tile loads with its
    query, rather than one row every query reads (``[*batch of 1, 1,
    keys]``)?  False without a mask.

    Raises:
        NotImplementedError: A mask of another shape, or a mask beside a
            causal one.
    """
    mask = get_arg_value(node, 3, "attn_mask", None)
    if mask is None:
        return False
    shape = tuple(mask.value.shape)
    if get_arg_value(node, 5, "is_causal", False):
        raise NotImplementedError(
            f"{node.name}: a mask of {shape} beside a causal one"
        )
    if math.prod(shape[:-1]) == 1:
        return False
    q_shape, _, _ = attention_shapes(node)
    heads, sq = q_shape[-3], q_shape[-2]
    if len(shape) != 4 or shape[0] != 1 or shape[1] not in (1, heads):
        raise NotImplementedError(f"{node.name}: a mask of {shape}")
    if shape[2] != sq or not query_kmajor(node):
        raise NotImplementedError(f"{node.name}: a mask of {shape}")
    return True


def mask_on_tensor(node):
    """Does attention ``node`` add its mask of a row per query
    (``mask_rows``) on TensorE: an identity matmul of the mask's rows, scaled
    by the scores' reciprocal scale, accumulated into the scores in PSUM, so
    the scores leave PSUM in one pass with their row max?  Only for a
    bfloat16 mask and a scale whose reciprocal bfloat16 holds exactly, so
    the sum is the mask exactly, and only for a constant mask whose scaled
    values are finite in float32 (``_finite_constant``): the matmul also
    multiplies each mask value by the identity's zeros, and 0 x inf is NaN.
    Any other mask is added as the scores leave PSUM, then their row max
    taken in a second pass."""
    if not mask_rows(node):
        return False
    mask = get_arg_value(node, 3, "attn_mask", None)
    if mask.value.dtype != torch.bfloat16:
        return False
    reciprocal = mask_scale(node)
    return reciprocal is not None and _finite_constant(mask, reciprocal)


def _finite_constant(mask, reciprocal):
    """Is ``mask`` a constant -- a ``get_attr`` that no program writes --
    whose values times ``reciprocal`` are all finite in float32?  A mask
    computed at run time is never known finite."""
    if mask.op != "get_attr":
        return False
    module = mask.graph.owning_module
    if mask.target in state_buffers(module):
        return False
    value = constant_value(module, mask)
    if isinstance(value, FakeTensor):
        return False
    return bool(torch.isfinite(value.float() * reciprocal).all())


def mask_scale(node):
    """The reciprocal of attention ``node``'s scale, by which its identity
    matmul scales the mask, when bfloat16 holds it exactly; else None."""
    q_shape, _, _ = attention_shapes(node)
    head_dim = q_shape[-1]
    scale = node.kwargs.get("scale") or 1.0 / math.sqrt(head_dim)
    reciprocal = 1.0 / scale
    held = torch.tensor(reciprocal, dtype=torch.bfloat16).item()
    return reciprocal if held == reciprocal else None


@dataclass(frozen=True)
class AttentionUnit:
    """One 128-row block of one query tile against one key tile: the
    kernel's unit of work, a QKᵀ, a softmax and a P·V.

    Attributes:
        pos: The query tile's place among the tiles one iteration walks
            (``AttentionWalk.inner``).
        kv: The key tile.
        block: The 128-row block of the query tile.
        key_start: The key tile's first key.
        width: The keys of the key tile the block computes: all of them,
            or under ``is_causal`` those up to the 128-key block holding
            its last row's key.
        first: The block's first key tile: it starts the softmax state.
        last: The block's last key tile: it finishes the block's output.
        tile_first: The query tile's first unit: it loads the tile.
        tile_last: The query tile's last unit: it stores the output.
    """

    pos: int
    kv: int
    block: int
    key_start: int
    width: int
    first: bool
    last: bool
    tile_first: bool
    tile_last: bool


@dataclass(frozen=True)
class AttentionWalk:
    """How ``TrainiumFlashAttention`` walks a tiling.

    The query tiles -- each key / value head's, the head group folded into
    the query rows -- run ``inner`` at a time, one iteration of the
    kernel's loop each: under ``is_causal`` every query tile of one query
    head, so that each tile's causal widths are known as the kernel is
    built, else one tile.  An iteration runs ``units``, each 128-row block
    of each of its query tiles against each key tile the block attends.

    Attributes:
        tq: Rows of a query tile.
        tkv: Keys of a key tile.
        rows: Rows of a 128-row block: ``min(tq, 128)``.
        row_blocks: 128-row blocks of a query tile.
        kv_blocks: Key tiles of the sequence.
        tiles: Query tiles of the kernel.
        inner: Query tiles an iteration walks.
        units: The units of one iteration, in the order it runs them.
    """

    tq: int
    tkv: int
    rows: int
    row_blocks: int
    kv_blocks: int
    tiles: int
    inner: int
    units: tuple

    @property
    def iterations(self):
        """The iterations of the kernel's loop."""
        return self.tiles // self.inner


def attention_walk(grid, tile_sizes, sq, causal):
    """The ``AttentionWalk`` of an attention over ``sq`` query tokens a
    head, tiled ``tile_sizes`` (``(tq, tkv)``) into ``grid`` (the key /
    value batch dims, then the query and key tile counts); ``causal`` for
    an ``is_causal`` one."""
    tq, tkv = tile_sizes
    rows, row_blocks = min(tq, PARTITIONS), math.ceil(tq / PARTITIONS)
    kv_blocks = grid[-1]
    inner = sq // tq if causal else 1
    units = []
    for pos in range(inner):
        tile_units = []
        for kv in range(kv_blocks):
            for block in range(row_blocks):
                width, last = tkv, kv_blocks - 1
                if causal:
                    q_row = pos * tq + block * PARTITIONS
                    keys = q_row + rows - kv * tkv
                    if keys <= 0:
                        continue
                    width = min(tkv, math.ceil(keys / PARTITIONS) * PARTITIONS)
                    # A row past the last key sees every key.
                    last = min((q_row + rows - 1) // tkv, kv_blocks - 1)
                tile_units.append((kv, block, width, kv == 0, kv == last))
        for i, (kv, block, width, first, last) in enumerate(tile_units):
            units.append(
                AttentionUnit(
                    pos=pos,
                    kv=kv,
                    block=block,
                    key_start=kv * tkv,
                    width=width,
                    first=first,
                    last=last,
                    tile_first=i == 0,
                    tile_last=i == len(tile_units) - 1,
                )
            )
    return AttentionWalk(
        tq=tq,
        tkv=tkv,
        rows=rows,
        row_blocks=row_blocks,
        kv_blocks=kv_blocks,
        tiles=math.prod(grid[:-1]),
        inner=inner,
        units=tuple(units),
    )


def spans(width, size):
    """``(first, count)`` of each piece of ``size`` of a unit's first
    ``width`` keys: the keys of a PSUM bank of scores, or of a group of
    128-key blocks of P transposed side by side into one PSUM tile."""
    return [(lo, min(size, width - lo)) for lo in range(0, width, size)]


def load_order(operand):
    """The order the data moves an attention in a kernel's graph
    (``read_kernel``, a graph of no module) reads ``operand`` through (the
    chain from a kernel input, ``attention_loads``) put the input's dims
    in: dim ``i`` of the operand holds dim ``order[i]`` of the input.
    ``None`` for a bare attention's operand, loaded as it is."""
    if operand.graph.owning_module is not None:
        return None
    node, chain = operand, []
    while node.op == "call_function":
        chain.insert(0, node)
        node = node.args[0]
    order = list(range(len(operand.value.shape)))
    for move in chain:
        if op_name(move) in PERMUTE_OP_NAMES:
            order = [order[d] for d in permutation(move, len(order))]
    return order


def transposed_load(order) -> bool:
    """Whether a load through ``order`` (``load_order``) swaps the input's
    last dim into the tile's second last, its last the input's rows: the
    tile as stored, rows of the input's last dim, lands in a staging tile
    by DMA and TensorE transposes it into place (a token-major query or key
    read as ``Qᵀ`` / ``Kᵀ``)."""
    if order is None:
        return False
    last = len(order) - 1
    return order[-2] == last and order[-1] != last


def element_load(order) -> bool:
    """Whether a load through ``order`` (``load_order``) puts another dim
    of the input last: it moves single elements."""
    return order is not None and order[-1] != len(order) - 1


class TrainiumAttention(OpModel):
    """A K-major flash attention (``sdpa_kmajor``) under ``TrainiumModel``:
    the buffers of its kernel (``TrainiumFlashAttention``) and its runtime.

    A unit (``AttentionUnit``) runs, on its 128-row block: QKᵀ into PSUM,
    one matmul per bank of 512 keys and 128 rows of the head, accumulating;
    the scores evicted into SBUF a bank at a time on VectorE with their
    row max -- under ``is_causal`` dropping the keys past each row
    (``range_select``), with an explicit mask the mask added and the
    scores scaled, the row max then a pass of its own -- and over several
    banks the banks' max; past the block's first key tile the running
    max; the bias on GpSimd; the exponentials with their row sum on
    ScalarE, past the first tile alpha too, and the running sum
    on VectorE.  Then P transposed on TensorE a 128-key block at a time
    into PSUM tiles of half a bank, each copied into Pᵀ on VectorE, P·V
    into PSUM, and on VectorE the output: ``o = pv`` at the first tile,
    ``o = o·alpha + pv`` past it, and at the last ``o / l`` into the
    output tile (``pv / l`` from PSUM for a block of one key tile).  A
    token-major query or key read through moves is loaded as stored and
    transposed on TensorE (``transposed_load``): a query tile's at its
    first unit, a key head's spread over the iterations.  An
    output stored transposed is transposed on TensorE a 128-row block at a
    time and copied out of PSUM on VectorE; a one-token query (a decode
    step's, not ``query_kmajor``) is loaded as rows and transposed
    likewise.  The kernel issues a unit's QKᵀ before the P·V of the unit
    before, so the engines overlap across units.

    Judged in the parent, so it keeps its node.

    Attributes:
        node: The attention node.
        model: The ``TrainiumModel``.
        space: ``TrainiumModel.attention_space``.
        key: ``None``: an attention search shares no result.
        head_dim: The head.
        sq: Query tokens of a head.
        skv: Keys of the sequence.
        bits: ``(query, key, value, output)`` element widths.
        mask_bits: The width of an explicit mask, 0 without one.
        mask_rows: The mask holds a row per query token (``mask_rows``).
        mask_on_tensor: The mask is added on TensorE (``mask_on_tensor``).
        vector_mask: The mask is added as the scores leave PSUM.
        causal: Each query sees the keys up to its own.
        query_kmajor: The query is stored ``[head_dim, tokens]`` over more
            than one token (``query_kmajor``).
        transposed_output: The output is stored ``[head_dim, tokens]``
            (``writes_transposed``).
        dtypes: ``(query, key, value, output, mask)`` element types, the
            mask's ``None`` without one.
    """

    key = None

    def __init__(self, node, model, acc_dtype, bool_mask):
        """``acc_dtype`` and ``bool_mask`` are the contract's
        (``RuntimeModel.prepare_attention``): the kernel keeps its scores
        and softmax state in float32 and makes its causal mask on chip."""
        self.node = node
        self.model = model
        self.space = model.attention_space
        query, key, value = node.args[0], node.args[1], node.args[2]
        q_shape, k_shape, _ = attention_shapes(node)
        self.sq, self.head_dim = q_shape[-2:]
        self.skv = k_shape[-2]
        self.bits = tuple(widest_bits(n) for n in (query, key, value, node))
        self.causal = bool(get_arg_value(node, 5, "is_causal", False))
        mask = get_arg_value(node, 3, "attn_mask", None)
        self.mask_bits = node_dtype_bits(mask, 0)
        self.mask_rows = mask_rows(node)
        self.mask_on_tensor = mask_on_tensor(node)
        self.vector_mask = bool(self.mask_bits) and not self.mask_on_tensor
        self.query_kmajor = query_kmajor(node)
        self.transposed_output = writes_transposed(node)
        orders = [load_order(operand) for operand in (query, key, value)]
        # The query and key loaded as stored and transposed on TensorE
        # (``transposed_load``), the key only beside a query of its type,
        # which shares its PSUM box; a one-token query is loaded as rows.
        q_staged = transposed_load(orders[0]) and self.sq > 1
        k_staged = transposed_load(orders[1]) and (
            not q_staged or query.value.dtype == key.value.dtype
        )
        self.staged = (q_staged, k_staged)
        # The operands whose loads move single elements (``element_load``).
        self.element_loads = tuple(
            element_load(order) and not staged
            for order, staged in zip(orders, (*self.staged, False))
        )
        self.dtypes = (
            query.value.dtype,
            key.value.dtype,
            value.value.dtype,
            node.value.dtype,
            None if mask is None else mask.value.dtype,
        )

    def walk(self, tiling):
        """The kernel's ``AttentionWalk`` under ``tiling``."""
        return attention_walk(
            tiling.grid, tiling.tile_sizes, self.sq, self.causal
        )

    def buffers(self, tiling):
        """Every buffer the kernel allocates under ``tiling``
        (``TrainiumPlacement.buffers``), by the role the builder names it
        by.

        In SBUF: ``q``, the query tile per query-tile parity (``[1, 1,
        head_dim, tq]``), and a one-token query's rows as stored
        (``q_rows``); ``k`` and ``v``, a key / value head's keys and values
        whole, per head parity; an explicit mask's row (``mask``), or for a
        mask of a row per query its query tile's rows per query-tile
        parity, and added on TensorE the scaled identity ``ident``; under
        ``is_causal`` each query row's position in its head (``bounds``, a
        column per 128 rows); per unit parity the scores ``s``, P ``p`` at
        V's type and Pᵀ ``pt``; over several banks of unmasked scores their
        row maxima (``bank_max``); the softmax state, a float32 column per
        query row: ``m`` and ``bias``, and over several key tiles ``alpha``
        and ``row_sum``, per key-tile parity, and ``l`` per query-tile
        parity; over several key tiles the output sums ``o``; the output
        tile ``out`` per query-tile parity, or for an output stored
        transposed its rows (``out``) and ``out_t`` per query-tile parity.
        In PSUM: per unit parity the scores (``s_psum``, a slot per bank),
        P's transposes (``pt_psum``) and P·V (``pv``); Oᵀ (``out_t_psum``);
        and a one-token query's Qᵀ per query-tile parity (``q_t_psum``).
        A query or key loaded as stored (``transposed_load``) lands in its
        staging tile (``q_stage`` ``[1, 1, tq, head_dim]``, ``k_stage``
        ``[1, 1, skv, head_dim]``) and is transposed through two tiles of
        half a bank (``stage_psum``)."""
        config = self.model.config
        tq, tkv = tiling.tile_sizes
        d, skv = self.head_dim, self.skv
        q_dtype, k_dtype, v_dtype, out_dtype, mask_dtype = self.dtypes
        q_bits, k_bits, v_bits, out_bits = self.bits
        walk = self.walk(tiling)
        rows = walk.rows
        banks = spans(tkv, config.moving_free_max)
        (_, group), *_ = spans(tkv, self._group_keys())
        column = (tq, 1)
        state_slots = min(2, walk.kv_blocks)
        buffers = [
            ("q", (1, 1, d, tq), q_dtype, q_bits, 2, SRAM),
            ("k", (1, 1, d, skv), k_dtype, k_bits, 2, SRAM),
            ("v", (1, 1, skv, d), v_dtype, v_bits, 2, SRAM),
            ("s", (rows, tkv), F32, 32, 2, SRAM),
            ("p", (rows, tkv), v_dtype, v_bits, 2, SRAM),
            ("pt", (tkv, rows), v_dtype, v_bits, 2, SRAM),
            ("m", column, F32, 32, state_slots, SRAM),
            ("bias", column, F32, 32, state_slots, SRAM),
            ("l", column, F32, 32, 2, SRAM),
            ("s_psum", (rows, banks[0][1]), F32, 32, 2 * len(banks), LOCAL),
            ("pt_psum", (group, rows), v_dtype, v_bits, 2, LOCAL),
            ("pv", (rows, d), F32, 32, 2, LOCAL),
        ]
        if self.mask_rows:
            shape = (1, 1, tq, skv)
            buffers.append(("mask", shape, mask_dtype, self.mask_bits, 2, SRAM))
            if self.mask_on_tensor:
                shape = (rows, rows)
                buffers.append(("ident", shape, mask_dtype, 16, 1, SRAM))
        elif self.mask_bits:
            shape = (1, 1, 1, skv)
            buffers.append(("mask", shape, mask_dtype, self.mask_bits, 1, SRAM))
        if self.causal:
            shape = (PARTITIONS, math.ceil(self.sq / PARTITIONS))
            buffers.append(("bounds", shape, F32, 32, 1, SRAM))
        if len(banks) > 1 and not self.vector_mask:
            shape = (rows, len(banks))
            buffers.append(("bank_max", shape, F32, 32, 1, SRAM))
        if walk.kv_blocks > 1:
            buffers += [
                ("alpha", column, F32, 32, 2, SRAM),
                ("row_sum", column, F32, 32, 2, SRAM),
                ("o", (tq, d), F32, 32, 1, SRAM),
            ]
        if self.transposed_output:
            buffers += [
                ("out", (tq, d), out_dtype, out_bits, 1, SRAM),
                ("out_t", (1, 1, d, tq), out_dtype, out_bits, 2, SRAM),
                ("out_t_psum", (d, tq), out_dtype, out_bits, 1, LOCAL),
            ]
        else:
            shape = (1, 1, tq, d) if self.query_kmajor else (1, tq, 1, d)
            buffers.append(("out", shape, out_dtype, out_bits, 2, SRAM))
        if not self.query_kmajor:
            buffers += [
                ("q_rows", (1, tq, 1, d), q_dtype, q_bits, 1, SRAM),
                ("q_t_psum", (d, tq), q_dtype, q_bits, 2, LOCAL),
            ]
        q_staged, k_staged = self.staged
        if q_staged:
            buffers.append(("q_stage", (1, 1, tq, d), q_dtype, q_bits, 1, SRAM))
        if k_staged:
            shape = (1, 1, skv, d)
            buffers.append(("k_stage", shape, k_dtype, k_bits, 1, SRAM))
        if q_staged or k_staged:
            dtype, bits = (q_dtype, q_bits) if q_staged else (k_dtype, k_bits)
            width = half_bank_blocks(config, bits) * PARTITIONS
            shape = (PARTITIONS, width)
            buffers.append(("stage_psum", shape, dtype, bits, 2, LOCAL))
        return tuple(buffers)

    def _group_keys(self):
        """The keys of P TensorE transposes side by side into one PSUM tile
        of half a bank (``half_bank_blocks``), for one copy to move out."""
        v_bits = self.bits[2]
        return half_bank_blocks(self.model.config, v_bits) * PARTITIONS

    def fit(self, tiling):
        """The kernel's ``TrainiumPlacement`` under ``tiling``, its buffers
        (``buffers``), when they fit PSUM and SBUF, else ``None``, the
        limit recorded (``OpModel.refuse``)."""
        config = self.model.config
        buffers = self.buffers(tiling)
        if not fits_psum(config, buffers, ()):
            return self.refuse(PSUM_LIMIT)
        sbuf = sbuf_placed_bytes(config, buffers, ())
        if sbuf > config.usable_scratchpad_size:
            return self.refuse(SBUF_LIMIT)
        return TrainiumPlacement(buffers=buffers)

    def _unit_busy(self, walk, unit):
        """``unit``'s ``(busy, scores, chain, back)``: each engine's busy
        time on its instructions; its QKᵀ's; its softmax's chain -- the
        eviction, the bias and the exponentials, each waiting on the one
        before; and its back half's, P's transposes and copies, P·V and the
        output's passes."""
        model = self.model
        config = model.config
        d, rows, width = self.head_dim, walk.rows, unit.width
        q_bits, _, v_bits, out_bits = self.bits

        def tensor_ns(widths):
            """TensorE instructions moving ``widths`` columns each."""
            overhead = config.tensor_overhead_cycles
            return sum(c + overhead for c in widths) / config.frequency

        def ns(engine, cols, bits=32):
            return model.engine_ns(engine, cols, bits)

        banks = spans(width, config.moving_free_max)
        blocks = math.ceil(width / PARTITIONS)
        # QKᵀ contracts over the head a 128-row run at a time, and a
        # transpose moves 128 of the head's columns.
        head_runs = math.ceil(d / PARTITIONS)
        bank_ns = tensor_ns([keys for _, keys in banks])
        scores = head_runs * bank_ns
        if self.mask_on_tensor:
            # The identity matmul adding the mask's rows to each bank.
            scores += bank_ns
        evict = sum(ns(ALU_ENGINE, keys) for _, keys in banks)
        if self.vector_mask:
            evict += ns(ALU_ENGINE, width)
        elif len(banks) > 1:
            evict += ns(ALU_ENGINE, len(banks))
        if not unit.first:
            evict += ns(ALU_ENGINE, 1)
        bias, exps = ns(BIAS_ENGINE, 1), ns("scalar", width)
        products = tensor_ns([rows] * blocks + [d] * blocks)
        copies = sum(
            ns(ALU_ENGINE, keys // PARTITIONS * rows, v_bits)
            for _, keys in spans(width, self._group_keys())
        )
        output = 0.0 if unit.first and unit.last else ns(ALU_ENGINE, d)
        if unit.last:
            output += ns(ALU_ENGINE, 1) + ns(ALU_ENGINE, d)
        busy = Counter(
            # The exponentials, and the read-out of their row sums, an
            # instruction of its own.
            tensor=scores + products,
            scalar=exps + ns("scalar", 0),
            **{ALU_ENGINE: evict + copies + output, BIAS_ENGINE: bias},
        )
        if not unit.first:
            # alpha on ScalarE and the running sum on VectorE.
            busy["scalar"] += ns("scalar", 1)
            busy[ALU_ENGINE] += ns(ALU_ENGINE, 1)
        if unit.tile_first and (not self.query_kmajor or self.staged[0]):
            # The one-token query's rows, or a query loaded as stored,
            # transposed, copied out of PSUM.
            busy["tensor"] += tensor_ns([rows] * walk.row_blocks * head_runs)
            busy[ALU_ENGINE] += ns(ALU_ENGINE, walk.tq, q_bits)
        back = products + copies + output
        if unit.tile_last:
            # The output store's issue, on ScalarE's queue.
            busy["scalar"] += config.dma_store_issue_ns
            if self.transposed_output:
                transposes = tensor_ns([rows] * walk.row_blocks * head_runs)
                copy = ns(ALU_ENGINE, walk.tq, out_bits)
                busy["tensor"] += transposes
                busy[ALU_ENGINE] += copy
                back += transposes + copy
        return busy, scores, evict + bias + exps, back

    def cost(self, tiling, placement, bound=math.inf):
        """The attention in TensorE cycles, and its DRAM bytes.  Each unit
        costs its busiest engine, at least its softmax's chain
        (``_unit_busy``); the first unit's front half and the last one's
        back half run beside no other unit.  The query and output tiles'
        DMAs, once per query tile, the key and value heads', once per head,
        and the mask's, once, overlap the compute around them
        (``sweep_ns``); a mask of a row per query loads with each query
        tile.  ``placement`` and ``bound`` are the contract's:
        the price is always exact."""
        model = self.model
        config = model.config
        walk = self.walk(tiling)
        d, skv, tq = self.head_dim, self.skv, walk.tq
        q_bits, k_bits, v_bits, out_bits = self.bits
        iteration = 0.0
        for unit in walk.units:
            busy, _, chain, _ = self._unit_busy(walk, unit)
            iteration += max(*busy.values(), chain)
        _, scores, chain, _ = self._unit_busy(walk, walk.units[0])
        *_, back = self._unit_busy(walk, walk.units[-1])

        kv_heads = math.prod(tiling.grid[:-2])
        if self.staged[1]:
            # Each key head loaded as stored, transposed and copied out of
            # PSUM once, the work spread over the iterations.
            head_runs = math.ceil(d / PARTITIONS)
            blocks = math.ceil(skv / PARTITIONS) * head_runs
            overhead = config.tensor_overhead_cycles
            transposes = blocks * (PARTITIONS + overhead) / config.frequency
            copies = head_runs * model.engine_ns(ALU_ENGINE, skv, k_bits)
            head_ns = max(transposes, copies)
            iteration += head_ns * kv_heads / walk.iterations
        moves = [
            ((d, tq) if self.transposed_output else (tq, d), out_bits),
            (
                (
                    (d, tq)
                    if self.query_kmajor and not self.staged[0]
                    else (tq, d)
                ),
                q_bits,
            ),
            ((skv, d) if self.staged[1] else (d, skv), k_bits),
            ((skv, d), v_bits),
        ]
        counts = [walk.tiles, walk.tiles, kv_heads, kv_heads]
        if self.mask_rows:
            moves.append(((tq, skv), self.mask_bits))
            counts.append(walk.tiles)
        elif self.mask_bits:
            moves.append(((PARTITIONS, skv), self.mask_bits))
            counts.append(1)
        # A load moving single elements moves each as a row of its own.
        elements = (False, *self.element_loads) + (False,) * (len(moves) - 4)
        dmas = [
            (
                model.dma_ns(
                    *((math.prod(tile), 1) if one else tile), bits, load=i > 0
                ),
                n,
            )
            for i, ((tile, bits), n, one) in enumerate(
                zip(moves, counts, elements)
            )
        ]
        latency = model.sweep_ns(dmas, walk.tiles, iteration / walk.inner)
        latency += scores + chain + back
        traffic = sum(
            n * math.ceil(math.prod(tile) * bits / 8)
            for (tile, bits), n in zip(moves, counts)
        )
        return model.with_taken_copies(
            Cost(latency * config.frequency, traffic), self.node
        )
