"""Trainium's flash-attention op model, ``TrainiumAttention``: the fit and
cost of a K-major flash attention (``sdpa_kmajor``), from the SBUF buffers
and PSUM boxes of the kernel its builder writes (``TrainiumFlashAttention``,
``bufferize/attention.py``) and the scratch regions the translator computes
its last steps in (``attention_scratch``).
"""

import math
from collections import Counter

import torch

from voyager_compiler.codegen.node_info import (
    attention_shapes,
    get_dtype_width,
    node_dtype_bits,
    query_kmajor,
    writes_transposed,
)
from voyager_compiler.codegen.tiling import (
    Cost,
    OpModel,
    attention_crosses,
    attention_kv_last,
    attention_mask_dyn,
)
from voyager_compiler.shape_prop import get_arg_value

from ..hardware import (
    LOCAL,
    PSUM_LIMIT,
    ROW_PASS_BITS,
    SBUF_LIMIT,
    SRAM,
    TrainiumPlacement,
    extents,
    fits_psum,
    half_bank_blocks,
    sbuf_bytes,
    sbuf_placed_bytes,
    widest_bits,
)
from ..plan.chunks import DIV, F32, chain_tiles, scratch_regions

# The op groups the translator computes [F] and [E] in, each with its
# scratch regions (``attention_scratch``).
RESCALE_GROUP, FINALIZE_GROUP = "rescale", "finalize"


def attention_scratch(head):
    """The scratch regions of ``TrainiumFlashAttention``'s kernel of head
    ``head``: [F]'s ``o + pv`` before the scaling by alpha, a float32 column
    (``RESCALE_GROUP``), and [E]'s reciprocals of ``l``, a float32 column
    (``FINALIZE_GROUP``)."""
    rescale = (
        (torch.ops.aten.add.Tensor, ("tile", "tile")),
        (torch.ops.aten.mul.Tensor, ("column32", "value")),
    )
    finalize = ((DIV, ("tile", "column32")),)
    return scratch_regions(
        RESCALE_GROUP, chain_tiles(rescale, head)
    ) + scratch_regions(FINALIZE_GROUP, chain_tiles(finalize, head))


class TrainiumAttention(OpModel):
    """A K-major flash attention (``sdpa_kmajor``) under ``TrainiumModel``:
    the SBUF buffers and PSUM boxes of its kernel
    (``TrainiumFlashAttention``), and its runtime.

    A step runs on its query tile 128 rows at a time.  TensorE runs QKᵀ, the
    query tile stationary and the key tile moving 512 columns at a time,
    accumulates the mask onto it in PSUM by an identity matmul on a step that
    adds one -- under ``is_causal`` only a pair crossing the diagonal
    (``attention_crosses``) -- transposes P one 128-key block at a time and runs
    P·V, each Pᵀ block stationary and the value moving.  Per 128 rows VectorE
    evicts the scores scaled with their row max a PSUM bank at a time, takes
    the banks' max over several and ``-max(M, R)``; ScalarE takes the
    exponentials with their row sum and the sum's read-out.  Pᵀ's copies out
    of PSUM, half a bank per copy, go to VectorE or ScalarE as the step
    compile places them, which balances the two.  Over every 128 rows'
    columns at once VectorE takes alpha's exponent, ``M`` and ``l = alpha·l +
    rowsum`` and ScalarE alpha.  A step past a sweep's first rescales the
    output, ``o = alpha·(o + pv)``, in two VectorE passes, P·V's result read
    from PSUM.  A sweep's first finalizes the tile before it, ``o += pv``
    and ``o / l`` on VectorE, then, for an output stored transposed, Oᵀ's
    TensorE transposes and their copies out of PSUM; its resets of m, l and
    o are GpSimd fills, short beside a step, so they are not charged.  Every
    pass over the scores or the output reads float32.  A query of one token (not
    ``query_kmajor``, a decode step's) lands row-major, its tile spanning the
    head group's rows, and a sweep's first transposes it on TensorE and copies
    it out of PSUM.

    Judged in the parent, so it keeps its node.

    Attributes:
        node: The attention node.
        model: The ``TrainiumModel``.
        space: ``TrainiumModel.attention_space``.
        key: ``None``: an attention search shares no result.
        head_dim: The head.
        bits: ``(query, key, value, output)`` element widths.
        acc_bits: The width of the softmax state, the scores and the output
            accumulator.
        mask_bits: The width of the mask tiles: the causal table's -- int1
            codes under ``bool_mask``, else the additive fill at the
            accumulation dtype -- or an explicit mask's; 0 without one.
        mask_batch: An explicit mask's batch dims, else ``None``.
        own_probs: The softmax runs at a dtype other than V's, so P has a
            buffer of its own at V's.
        causal: Only the pairs up to each query tile's last row are steps.
        query_kmajor: The query is stored ``[head_dim, tokens]`` over more
            than one token (``query_kmajor``).
        transposed_output: The output is stored ``[head_dim, tokens]``
            (``writes_transposed``).
        dtypes: ``(query, value, output)`` element types.
        acc_dtype: The type of the scores, ``o`` and the identity.
    """

    key = None

    def __init__(self, node, model, acc_dtype, bool_mask):
        self.node = node
        self.model = model
        self.space = model.attention_space
        query, key, value = node.args[0], node.args[1], node.args[2]
        self.head_dim = attention_shapes(node)[0][-1]
        self.bits = tuple(widest_bits(n) for n in (query, key, value, node))
        self.acc_bits = get_dtype_width(acc_dtype)
        self.causal = get_arg_value(node, 5, "is_causal", False)
        self.mask_batch = None
        if self.causal:
            self.mask_bits = 1 if bool_mask else self.acc_bits
        else:
            mask = get_arg_value(node, 3, "attn_mask", None)
            self.mask_bits = node_dtype_bits(mask, 0)
            if mask is not None:
                self.mask_batch = tuple(mask.shape[:-2])
        self.own_probs = acc_dtype != value.value.dtype
        self.query_kmajor = query_kmajor(node)
        self.transposed_output = writes_transposed(node)
        self.dtypes = (query.value.dtype, value.value.dtype, node.value.dtype)
        self.acc_dtype = acc_dtype

    def _mask_once(self, grid):
        """Whether the kernel loads an explicit mask once under ``grid``: the
        walk moves through none of its dims (``attention_mask_dyn``)."""
        if self.mask_batch is None:
            return False
        return not attention_mask_dyn(self.mask_batch, grid)

    def _out_tile(self, tq):
        """The output tile as stored, rows on the partitions."""
        d = self.head_dim
        return (d, tq) if self.transposed_output else (tq, d)

    def buffers(self, tiling):
        """The buffers ``TrainiumFlashAttention`` allocates beside the shared
        FA3 kernel's streams under ``tiling`` (``TrainiumPlacement.buffers``),
        by the role it names them by.

        In SBUF: the softmax state as float32 columns ``[rows, blocks]``
        (``m``, the running sum ``l`` per sweep parity, the row max or sum
        ``row_tmp``, ``alpha``, and per step parity the ``bias``, alpha's
        exponent ``delta`` and ``decayed``, alpha·l); ``o``; the scores
        ``s_buf`` per step parity, and P's own buffer ``p_buf`` when the
        softmax runs at a dtype other than V's; over several banks, their
        row maxima ``bank_max`` per step parity; the ``identity`` a mask is
        added through; Pᵀ (``probs_t``), two slots; a one-token query's
        tile as stored (``q_rows``) per sweep parity; and the finished tile
        an output stored transposed is transposed from (``out_rows``).  In
        PSUM: per step parity, a whole bank of scores per 128 query rows and
        512 key columns (``scores``) and P·V's result per 128 query rows
        (``context``); P's transposes, two tiles of half a bank of 128-key
        blocks (``transposes``); Oᵀ for an output stored transposed
        (``output_t``); and Qᵀ per sweep parity for a one-token query
        (``query_t``)."""
        config = self.model.config
        p, free = config.partitions, config.moving_free_max
        tq, tkv = tiling.tile_sizes
        d = self.head_dim
        q_dtype, v_dtype, out_dtype = self.dtypes
        q_bits, _, v_bits, out_bits = self.bits
        acc, acc_bits = self.acc_dtype, self.acc_bits
        unit = (1,) * (len(tiling.grid) - 2)
        rows, blocks = min(tq, p), math.ceil(tq / p)
        banks = math.ceil(tkv / free)
        keys = min(tkv, half_bank_blocks(config, v_bits) * p)
        columns = (*unit, rows, blocks)
        buffers = [
            ("m", columns, F32, 32, 1, SRAM),
            ("l", columns, F32, 32, 2, SRAM),
            ("o", (*unit, tq, d), acc, acc_bits, 1, SRAM),
            ("s_buf", (*unit, tq, tkv), acc, acc_bits, 2, SRAM),
        ]
        if self.own_probs:
            shape = (*unit, tq, tkv)
            buffers.append(("p_buf", shape, v_dtype, v_bits, 2, SRAM))
        buffers += [
            (role, columns, F32, 32, slots, SRAM)
            for role, slots in (
                ("row_tmp", 1),
                ("alpha", 1),
                ("bias", 2),
                ("delta", 2),
                ("decayed", 2),
            )
        ]
        if banks > 1:
            buffers.append(("bank_max", (rows, banks), F32, 32, 2, SRAM))
        if self.mask_bits:
            buffers.append(("identity", (p, p), acc, acc_bits, 1, SRAM))
        buffers.append(("probs_t", (tkv, rows), v_dtype, v_bits, 2, SRAM))
        if not self.query_kmajor:
            shape = (*unit, tq, d)
            buffers.append(("q_rows", shape, q_dtype, q_bits, 2, SRAM))
        buffers += [
            ("scores", (rows, free), F32, 32, 2 * blocks * banks, LOCAL),
            ("context", (rows, d), F32, 32, 2 * blocks, LOCAL),
            ("transposes", (keys, rows), v_dtype, v_bits, 2, LOCAL),
        ]
        if self.transposed_output:
            shape = (*unit, tq, d)
            buffers.append(("out_rows", shape, out_dtype, out_bits, 1, SRAM))
            shape = (d, tq)
            buffers.append(("output_t", shape, out_dtype, out_bits, 1, LOCAL))
        if not self.query_kmajor:
            buffers.append(("query_t", (d, tq), q_dtype, q_bits, 2, LOCAL))
        return tuple(buffers)

    def fit(self, tiling):
        """The kernel's ``TrainiumPlacement`` under ``tiling`` -- its
        buffers (``buffers``) and the regions the translator computes [E]
        and [F] in (``attention_scratch``) -- when they fit PSUM and SBUF,
        else ``None``, the limit recorded (``OpModel.refuse``).

        SBUF holds the shared FA3 kernel's streams as the memory plan places
        them -- two slots each of the Qᵀ, Kᵀ, V and mask tiles, one of a
        mask loaded once (``_mask_once``) and one of the output tile --
        beside the placement's.
        """
        config = self.model.config
        p = config.partitions
        tq, tkv = tiling.tile_sizes
        d = self.head_dim
        q_bits, k_bits, v_bits, out_bits = self.bits
        buffers, scratch = self.buffers(tiling), attention_scratch(d)
        if not fits_psum(config, buffers, scratch):
            return self.refuse(PSUM_LIMIT)
        needed = (
            2 * sbuf_bytes(d, tq, q_bits, p)
            + 2 * sbuf_bytes(d, tkv, k_bits, p)
            + 2 * sbuf_bytes(tkv, d, v_bits, p)
            + sbuf_bytes(*self._out_tile(tq), out_bits, p)
            + sbuf_placed_bytes(config, buffers, scratch)
        )
        if self.mask_bits:
            slots = 1 if self._mask_once(tiling.grid) else 2
            needed += slots * sbuf_bytes(tq, tkv, self.mask_bits, p)
        if needed > config.usable_scratchpad_size:
            return self.refuse(SBUF_LIMIT)
        return TrainiumPlacement(buffers=buffers, scratch=scratch)

    def cost(self, tiling, placement, bound=math.inf):
        """The attention in TensorE cycles, and its DRAM bytes: each step
        costs its busiest engine, a sweep's first its finalize too, and the
        key, value and mask tiles' DMAs on every step -- a mask loaded once
        (``_mask_once``) once -- and the query and output tiles' once per
        sweep overlap the compute around them (``sweep_ns``).  A step takes
        at least its softmax's chain: a 128-row block's passes, each waiting
        on the one before, then the columns' passes, which wait on every
        block's.  Only the other blocks' passes and the other engines' work
        run beside the chain, so a step of one block -- a decode step's --
        takes the whole chain.  ``placement`` and ``bound`` are the
        contract's: the price is always exact."""
        model = self.model
        config = model.config
        p, free = config.partitions, config.moving_free_max
        tq, tkv = tiling.tile_sizes
        d = self.head_dim
        q_bits, k_bits, v_bits, out_bits = self.bits
        grid = tiling.grid
        sweeps = math.prod(grid[:-1])
        if self.causal:
            sq = attention_shapes(self.node)[0][-2]
            pairs = [
                (q, kv)
                for q in range(grid[-2])
                for kv in range(attention_kv_last(q, tq, tkv, sq) + 1)
            ]
            steps = math.prod(grid[:-2]) * len(pairs)
            masked = math.prod(grid[:-2]) * sum(
                attention_crosses(q, kv, tq, tkv, sq) for q, kv in pairs
            )
        else:
            steps = math.prod(grid)
            masked = steps if self.mask_bits else 0
        rows = extents(tq, p)

        def tensor_ns(widths):
            """TensorE instructions moving ``widths`` columns each."""
            overhead = config.tensor_overhead_cycles
            return sum(w + overhead for w in widths) / config.frequency

        def copies_ns(engine, blocks, cols, dtype, per_copy):
            """``blocks`` transposed blocks of ``cols`` columns of ``dtype``
            copied out of PSUM, ``per_copy`` to a copy."""
            bits = 8 * dtype.itemsize
            return sum(
                model.engine_ns(engine, n * cols, bits)
                for n in extents(blocks, per_copy)
            )

        def passes(engines, cols):
            return model.passes_busy(
                [(e, 1.0, ROW_PASS_BITS) for e in engines], tq, cols
            )

        def balanced(busy):
            """``busy`` with the step's copies out of PSUM, which the step
            compile places on VectorE or ScalarE, split between the two
            so the busier one is least busy."""
            vector, scalar = busy["vector"], busy["scalar"]
            to_scalar = min(max(0.0, (vector + copies - scalar) / 2), copies)
            return busy + Counter(vector=copies - to_scalar, scalar=to_scalar)

        def engine_ns(engine, cols):
            return model.engine_ns(engine, cols, ROW_PASS_BITS)

        kv_blocks, head_blocks = math.ceil(tkv / p), math.ceil(d / p)
        step = Counter()
        # The moving columns of QKᵀ's matmuls, P's transposes and P·V's, and
        # on a masked step's share the mask's identity matmuls.
        step["tensor"] = tensor_ns(
            len(rows) * head_blocks * extents(tkv, free)
            + kv_blocks * rows
            + len(rows) * kv_blocks * extents(d, free)
        )
        step["tensor"] += (
            masked / steps * tensor_ns(len(rows) * extents(tkv, free))
        )
        # Per 128 rows: the scores evicted scaled with their row max a bank
        # at a time, over several banks the banks' max, and -max(M, R) on
        # VectorE; the exponentials with their row sum, and the sum's
        # read-out, on ScalarE.  Then over the columns of every 128 rows,
        # alpha's exponent, M and l's two on VectorE and alpha on ScalarE.
        banks = extents(tkv, free)
        block = Counter(
            vector=sum(engine_ns("vector", w) for w in banks)
            + (engine_ns("vector", len(banks)) if len(banks) > 1 else 0.0)
            + engine_ns("vector", 1),
            scalar=engine_ns("scalar", tkv) + engine_ns("scalar", 1),
        )
        columns = Counter(
            vector=4 * engine_ns("vector", len(rows)),
            scalar=engine_ns("scalar", len(rows)),
        )
        step.update({e: len(rows) * ns for e, ns in block.items()})
        step.update(columns)
        # Each pass waits on the one before: a block's, and the columns'
        # on every block's.  Only another block's passes run beside them.
        chain = sum(block.values()) + sum(columns.values())
        q_dtype, v_dtype, out_dtype = self.dtypes
        copies = sum(
            copies_ns(
                "scalar",
                kv_blocks,
                r,
                v_dtype,
                half_bank_blocks(config, v_bits),
            )
            for r in rows
        )
        # The output stores' issue, on ScalarE's queue.
        step["scalar"] += model.store_issue_ns(sweeps, steps)
        rescale = step + passes(("vector",) * 2, d)
        boundary = step + passes(("vector",) * 2, d)
        if self.transposed_output:
            boundary["tensor"] += head_blocks * tensor_ns(rows)
            boundary["vector"] += head_blocks * copies_ns(
                "vector", len(rows), min(tq, p), out_dtype, len(rows)
            )
        if not self.query_kmajor:
            # The query's transposes, one copy out of PSUM.
            boundary["tensor"] += head_blocks * tensor_ns(rows)
            boundary["vector"] += head_blocks * copies_ns(
                "vector", len(rows), min(tq, p), q_dtype, len(rows)
            )
        interior = max(*balanced(rescale).values(), chain)
        boundary_ns = max(*balanced(boundary).values(), chain)

        out_tile = self._out_tile(tq)
        moves = [
            (out_tile, out_bits, sweeps),
            ((d, tq) if self.query_kmajor else (tq, d), q_bits, sweeps),
            ((d, tkv), k_bits, steps),
            ((tkv, d), v_bits, steps),
        ]
        if self.mask_bits:
            loads = 1 if self._mask_once(grid) else steps
            moves.append(((tq, tkv), self.mask_bits, loads))
        dmas = [
            (model.dma_ns(*tile, bits, load=i > 0), n)
            for i, (tile, bits, n) in enumerate(moves)
        ]
        latency = model.sweep_ns(dmas, steps, interior)
        latency += sweeps * (boundary_ns - interior)
        traffic = sum(
            n * math.ceil(math.prod(tile) * bits / 8) for tile, bits, n in moves
        )
        return Cost(latency * config.frequency, traffic)
