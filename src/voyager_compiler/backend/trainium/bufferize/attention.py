"""Trainium's flash-attention builder, ``TrainiumFlashAttention``: the
shared FA3 schedule (``codegen/bufferize/attention.py``) with each step
written out as the NeuronCore runs it, so the translator only translates.

A K-major flash attention (``sdpa_kmajor``) keeps the shared walk and DMA
streams; ``TrainiumFlashAttention`` replaces its buffers and steps.  Its
query and key are stored ``[*batch, head_dim, tokens]``, so their tiles ``Qᵀ``
and ``Kᵀ`` are plain DMAs of the blocks QKᵀ reads.  Under the GQA fold the query
is viewed ``[*kv_batch, g_head·head_dim, tokens]``, a Q tile one head's
``head_dim`` rows by ``tq`` of its tokens, so ``tq`` divides the query length.
A query of one token -- a decode step's -- holds a row-major query's bytes, so
it folds like one, a Q tile spanning the head group's rows.  Given
``transpose_output`` the output is stored ``[*batch, head_dim, tokens]``, cut
like the query.  A Q tile is cut into blocks of 128 rows (the partitions) and
its scores into PSUM banks of 512 float32 columns, each a slot of a ``Local``
box, the boxes the tile search placed (``TrainiumAttention``,
``cost/attention.py``):

- [A] per block and bank: QKᵀ into the bank, then on a step that adds a
  mask the mask added onto it there by a matmul through an identity
  (``matmul_accumulate``), the identity scaled by ``1 / scale`` and made on
  chip by the first such step (``scaled_identity``).
- [D] per block: the scores copied out of PSUM into the SBUF scores scaled,
  with each row's max (``tensor_scalar_reduce``) -- a bank at a time into a
  column each, then their max, when the scores span several banks -- the
  bias ``-max(m, row max)`` (``tensor_scalar``) and the exponentials in
  place with each row's sum (``activation_reduce``).  Then, over every
  block's columns at once, alpha, ``m`` and ``l``.  A per-row value is held
  in float32 columns ``[128, blocks]``, column ``b`` block ``b``'s, the type
  and layout the engines take a per-row scalar in.
- [B] per block: P transposed on TensorE into PSUM a group of 128-key blocks
  at a time, each group copied out into Pᵀ in SBUF, then P·V into the
  block's PSUM slot.
- [E] per block: P·V landed into ``o``, then ``o / l`` into the output tile,
  transposed on TensorE through PSUM when the output is stored transposed.
- [F] per block: ``o = alpha·(o + pv)``, P·V read from PSUM.

A one-token query (a decode step's) lands as stored and is transposed on
TensorE into Qᵀ through PSUM at its load.  The kernel's ops are plain aten
and ``quantized_ops`` ops; where the builder writes several as one
instruction (a form of ``patterns``), it records the instruction on them
(``instruction_record``), and they are outlined into one op carrying it.
"""

import functools
import math

import torch
from torch.fx import traceback as fx_traceback

from voyager_compiler.codegen.bufferize.attention import (
    MASK_FILL,
    FA3Pipeline,
    build_attention_fa3,
)
from voyager_compiler.codegen.bufferize.ops import with_scratch
from voyager_compiler.codegen.bufferize.pipeline import get_slot
from voyager_compiler.codegen.bufferize.utils import (
    BuildContext,
    instruction_record,
    outline_dps_ops,
    outline_instructions,
)
from voyager_compiler.codegen.node_info import (
    query_kmajor,
    writes_transposed,
)

from ..cost.attention import FINALIZE_GROUP, RESCALE_GROUP
from ..hardware import (
    PARTITIONS,
    SDPA_KMAJOR,
)
from ..patterns import (
    ACTIVATION_REDUCE_FORM,
    MATMUL_ACCUMULATE_FORM,
    SCALED_IDENTITY_FORM,
    TENSOR_SCALAR_FORM,
    TENSOR_SCALAR_REDUCE_CAST_FORM,
    TENSOR_SCALAR_REDUCE_FORM,
)
from ..plan.chunks import group_regions
from .gemm import alloc_placed, window

voyager = torch.ops.voyager


# The instructions the kernel writes as one op each, their ops keyed by
# what they compute: [A]'s identity of ``1 / scale`` and the mask added
# through it, [D]'s scores scaled out of PSUM with their row max (cast to
# the scores' type, or not), the bias ``-max(m, row max)``, and the
# exponentials with their row sums.
SCALED_IDENTITY = SCALED_IDENTITY_FORM.instruction(("eye", "scaled"))
MASK_ADD = MATMUL_ACCUMULATE_FORM.instruction(("mask_product", "masked"))
SCALED_SCORES_CAST = TENSOR_SCALAR_REDUCE_CAST_FORM.instruction(
    ("scaled", "cast", "row_max")
)
SCALED_SCORES = TENSOR_SCALAR_REDUCE_FORM.instruction(("scaled", "row_max"))
BIAS = TENSOR_SCALAR_FORM.instruction(("largest", "negated"))
EXPONENTIALS = ACTIVATION_REDUCE_FORM.instruction(("shifted", "exp", "sums"))


# A GEMM into PSUM whose activation is stored contraction-major, ``[K, M]``:
# its product summed and returned in float32.
KMAJOR_MATMUL = functools.partial(
    torch.ops.quantized_ops.matmul.default,
    layout="cx,ck->xk",
    out_dtype=torch.float32,
)


def _op_of(instruction, op):
    """Trace the ops inside as op ``op`` of ``instruction``
    (``instruction_record``)."""
    return fx_traceback.annotate(instruction_record(instruction, op))


def _block(tile, starts, sizes):
    """The ``sizes`` window at ``starts`` of ``tile``'s last two dims, its
    leading dims (of one element each) dropped."""
    lead = tile.dim() - 2
    return window(
        tile, [0] * lead + list(starts), [1] * lead + list(sizes), range(lead)
    )


class TrainiumFlashAttention(FA3Pipeline):
    """The FA3 schedule as a NeuronCore runs it (module docstring).

    Attributes:
        query_kmajor: The query is stored ``[head_dim, tokens]`` over more
            than one token; a one-token query is read as the row-major one
            it equals.
        transpose_output: The output is stored ``[head_dim, tokens]``.
        rows: Query rows of a block, at most the partitions.
        blocks: Blocks of a Q tile.
        banks: ``(column, columns)`` of each PSUM bank the scores of a block
            span.
        groups: ``(start, stop)`` of each group of keys P's transposes put
            side by side in a PSUM tile.
        shapes: The shape of each buffer the tile search placed, by role
            (``TrainiumAttention.buffers``).
    """

    ops = (SDPA_KMAJOR,)
    runs_mapped_products = False
    # The NeuronCore updates ``m``, ``l`` and ``o`` in place, so each Q tile
    # starts from reset state (``_reset``).
    zeroes_state = True

    def __init__(self, *, query_kmajor, transpose_output, **kwargs):
        super().__init__(**kwargs)
        if self.mask_scaled:
            raise NotImplementedError("an int1 causal table on Trainium")
        if (query_kmajor or transpose_output) and self.sq_orig % self.tq:
            raise ValueError(
                f"a {self.tq}-row query tile straddles a head of "
                f"{self.sq_orig} rows under a K-major query or output"
            )
        self.query_kmajor = query_kmajor
        self.transpose_output = transpose_output
        # The K-major query and output fold the head group's rows, a
        # one-token query its row-major bytes (module docstring).
        folded = (*self.grid[:-2], self.g_head * self.d, self.sq_orig)
        self.fold_query = self.g_head > 1 or not query_kmajor
        if query_kmajor:
            self.q_fold_shape = folded
        self.q_tile = (self.d, self.tq)
        if transpose_output:
            self.out_shape = folded
            self.out_tile = (self.d, self.tq)
        self.rows = min(self.tq, PARTITIONS)
        self.blocks = math.ceil(self.tq / PARTITIONS)
        self.shapes = {
            role: shape for role, shape, *_ in self.placement.buffers
        }
        width = self.shapes["scores"][-1]
        self.banks = [
            (j, min(width, self.tkv - j)) for j in range(0, self.tkv, width)
        ]
        # The identity a mask is added through holds 1 / scale at the
        # accumulation dtype, the mask's (``_matmul_qk``).
        self.inverse_scale = torch.tensor(
            1 / self.scale, dtype=self.acc_dtype
        ).item()
        depth = self.shapes["transposes"][0]
        self.groups = [
            (lo, min(self.tkv, lo + depth)) for lo in range(0, self.tkv, depth)
        ]

    @staticmethod
    def logical_operands(query, key):
        """The query and key as ``aten.scaled_dot_product_attention``
        reads them, from their K-major storage."""
        return query.mT, key.mT

    @staticmethod
    def fuse_ops(gm):
        """Outline the ops of each instruction the kernel wrote into one op
        carrying it (``outline_instructions``), and every other chain
        ending in a store into one op."""
        outline_instructions(gm)
        outline_dps_ops(gm)

    def _column(self, buf, block):
        """Block ``block``'s column of the per-row values ``buf``."""
        return _block(buf, (0, block), (self.rows, 1))

    def _rows_of(self, tile, block, cols):
        """Block ``block``'s rows of ``tile``, its first ``cols`` columns."""
        return _block(tile, (block * PARTITIONS, 0), (self.rows, cols))

    def _alloc_state(self, b):
        """Allocate into ``b`` the buffers the tile search placed, each as
        the attribute its role names (``TrainiumAttention.buffers``) -- P is
        the scores themselves unless it has a buffer of its own -- and the
        regions the translator computes [E] and [F] in, by name."""
        for role, shape, dtype, _, slots, space in self.placement.buffers:
            setattr(b, role, alloc_placed(shape, dtype, slots, space))
        if "p_buf" not in self.shapes:
            b.p_buf = b.s_buf
        b.identity_made = False
        b.scratch = {
            name: alloc_placed(*placed)
            for name, *placed in self.placement.scratch
        }

    def _query_address(self, coords, kmajor, tile):
        """Where does the query tile at ``coords``, whose last two dims are
        ``tile``, start in the folded query, or in the output, which is cut
        like it?  The element offset along each dim.  Stored ``[*kv_batch,
        g_head·d, sq]`` when ``kmajor``, the tile's head in its group is
        the block row and the tile within the head the block column
        (module docstring)."""
        if not kmajor:
            return self._block_address(
                coords, self.gq, self.grid[self.gq], tile[0]
            )
        offsets = self._block_address(coords, self.gq, 1, tile[0])
        q, per_head = coords[self.gq], self.sq_orig // self.tq
        rows, cols = tile
        if self.g_head > 1:
            head = q // per_head
            offsets[self.nb] = head if rows == 1 else head * rows
        if per_head > 1:
            column = q % per_head if self.g_head > 1 else q
            offsets[self.nb + 1] = column if cols == 1 else column * cols
        return offsets

    def _load_query(self, src, slots, slot, coords, tile):
        """DMA the query ``src``'s ``tile`` at ``coords`` into
        ``slots[slot]``, as stored (``FA3Pipeline._load_sweep``)."""
        voyager.async_load(
            src,
            get_slot(slots, slot),
            self._query_address(coords, self.query_kmajor, tile),
        )

    def _load_key(self, b, slot, coords):
        """DMA the key block at ``coords`` into Kᵀ slot ``slot`` as stored,
        ``[*batch, d, seq]``: its sequence dim follows the head's.  ``b``
        holds the buffers (``_alloc_state``)."""
        offsets = self._block_address(coords, self.gkv, 1, self.tkv)
        if self.grid[self.gkv] > 1:
            index, tkv = coords[self.gkv], self.tkv
            offsets[self.nb + 1] = index if tkv == 1 else index * tkv
        voyager.async_load(b.k, get_slot(b.k_slots, slot), offsets)

    def _store_out(self, tile, out, coords):
        """DMA the finished output ``tile`` of the sweep at ``coords`` into
        ``out``, cut like the query when stored transposed
        (``_query_address``)."""
        offsets = self._query_address(
            coords, self.transpose_output, tuple(tile.shape[-2:])
        )
        voyager.async_store(tile, out, offsets)

    def _load_q(self, b, slot, coords):
        """DMA the query tile of the sweep at ``coords`` into slot
        ``slot``: a K-major query's block as stored, a one-token query's
        into ``q_rows`` as stored, then transposed on TensorE into PSUM and
        copied out into Qᵀ."""
        tq, d = self.tq, self.d
        if self.query_kmajor:
            self._load_query(b.q, b.q_slots, slot, coords, (d, tq))
            return
        self._load_query(b.q, b.q_rows, slot, coords, (tq, d))
        stored = _block(get_slot(b.q_rows, slot), (0, 0), (tq, d))
        transposed = get_slot(b.query_t, slot)
        voyager.insert(torch.transpose(stored, 0, 1), transposed)
        q_t = _block(get_slot(b.q_slots, slot), (0, 0), (d, tq))
        voyager.insert(transposed.clone(), q_t)

    def _matmul_qk(self, b, operands, slot, masked=True):
        """[A]: per block and bank, QKᵀ into the scores' bank of step
        parity ``slot``, then, when the step adds a mask, the mask added
        onto it there by a matmul through an identity of ``1 / scale``
        (``inverse_scale``) -- the scores are scaled when evicted,
        so the mask is added about once, within its rounding, and the fill
        dropping a key overflows float32 to -inf there.  The first step
        adding a mask makes the identity.

        Args:
            b: The buffers (``_alloc_state``).
            operands: The Qᵀ and Kᵀ tiles, then the mask tile if any.
            slot: The step's parity.
            masked: The step adds the mask (``FA3Pipeline._crosses``).
        """
        adds_mask = masked and self.has_mask
        make_identity = adds_mask and not b.identity_made
        if make_identity:
            b.identity_made = True
        identity = [b.identity] if adds_mask else []
        rows, d = self.rows, self.d

        def body(q, k, *args):
            *tiles, scores, slot = args
            mask, ident = tiles if adds_mask else (None, None)
            for block in range(self.blocks):
                q_block = _block(q, (0, block * PARTITIONS), (d, rows))
                for i, (j, w) in enumerate(self.banks):
                    bank = self._bank(scores, slot, block, i)
                    bank = _block(bank, (0, 0), (rows, w))
                    k_cols = _block(k, (0, j), (d, w))
                    voyager.insert(KMAJOR_MATMUL(q_block, k_cols), bank)
                    if not adds_mask:
                        continue
                    if make_identity and block == i == 0:
                        with _op_of(SCALED_IDENTITY, "eye"):
                            eye = torch.eye(PARTITIONS, dtype=ident.dtype)
                        with _op_of(SCALED_IDENTITY, "scaled"):
                            scaled = eye * self.inverse_scale
                        voyager.insert(scaled, ident)
                    stationary = _block(ident, (0, 0), (rows, rows))
                    moving = _block(mask, (block * PARTITIONS, j), (rows, w))
                    with _op_of(MASK_ADD, "mask_product"):
                        added = KMAJOR_MATMUL(stationary, moving)
                    with _op_of(MASK_ADD, "masked"):
                        masked = added + bank
                    voyager.insert(masked, bank)

        body(*operands, *identity, b.scores, slot)

    def _reset(self, b, sweep_slot):
        """[C]: the running max and sum a new Q tile starts from, ``m`` and
        ``l``'s slot of sweep parity ``sweep_slot``: the NeuronCore updates
        ``m`` in place (``_softmax_step``).  ``b`` holds the buffers
        (``_alloc_state``)."""
        l = get_slot(b.l, sweep_slot)
        voyager.insert(torch.full_like(b.m, MASK_FILL), b.m)
        voyager.insert(torch.zeros_like(l), l)

    def _softmax_step(self, b, slot, sweep_slot, probs, kv):
        """[D] on the scores of step parity ``slot`` (module docstring),
        into the running sum of sweep parity ``sweep_slot``.  ``b`` holds
        the buffers (``_alloc_state``); ``probs`` is the contract's, ``None``: P
        is not quantized, and ``kv`` the contract's too: ``m`` is updated in
        place, reset by ``_reset``."""
        scores, probs_tile = get_slot(b.s_buf, slot), get_slot(b.p_buf, slot)
        bias = get_slot(b.bias, slot)
        for block in range(self.blocks):
            row_max = self._column(b.row_tmp, block)
            if len(self.banks) > 1:
                bank_max = get_slot(b.bank_max, slot)
            for i, (j, w) in enumerate(self.banks):
                bank = _block(
                    self._bank(b.scores, slot, block, i), (0, 0), (self.rows, w)
                )
                scaled, largest = self._scaled_scores(bank, scores.dtype)
                voyager.insert(
                    scaled,
                    _block(scores, (block * PARTITIONS, j), (self.rows, w)),
                )
                if len(self.banks) > 1:
                    voyager.insert(
                        largest, _block(bank_max, (0, i), (self.rows, 1))
                    )
                else:
                    voyager.insert(largest, row_max)
            if len(self.banks) > 1:
                voyager.insert(
                    torch.amax(bank_max, dim=-1, keepdim=True), row_max
                )
            column = self._column(bias, block)
            running_max = self._column(b.m, block)
            with _op_of(BIAS, "largest"):
                largest = torch.maximum(running_max, row_max)
            with _op_of(BIAS, "negated"):
                negated = largest * -1.0
            voyager.insert(negated, column)
            block_scores = self._rows_of(scores, block, self.tkv)
            with _op_of(EXPONENTIALS, "shifted"):
                shifted = block_scores + column
            with _op_of(EXPONENTIALS, "exp"):
                exps = torch.exp(shifted)
            with _op_of(EXPONENTIALS, "sums"):
                sums = torch.sum(exps, dim=-1, keepdim=True)
            voyager.insert(exps, self._rows_of(probs_tile, block, self.tkv))
            voyager.insert(sums, row_max)
        # Over every block's columns at once: alpha = exp(m - max(m, row
        # max)), m = max(m, row max) and l = alpha·l + row sum.
        delta, decayed = get_slot(b.delta, slot), get_slot(b.decayed, slot)
        total = get_slot(b.l, sweep_slot)
        voyager.insert(b.m + bias, delta)
        voyager.insert(torch.exp(delta), b.alpha)
        voyager.insert(bias * -1.0, b.m)
        voyager.insert(b.alpha * total, decayed)
        voyager.insert(decayed + b.row_tmp, total)

    def _scaled_scores(self, bank, dtype):
        """The scores in PSUM ``bank`` scaled by ``scale``, in ``dtype``,
        and each row's max of them: one ``tensor_scalar_reduce``, which
        casts as it stores when ``dtype`` is not the bank's."""
        cast = dtype != bank.dtype
        instruction = SCALED_SCORES_CAST if cast else SCALED_SCORES
        with _op_of(instruction, "scaled"):
            scaled = bank * self.scale
        if cast:
            with _op_of(instruction, "cast"):
                scaled = scaled.to(dtype)
        with _op_of(instruction, "row_max"):
            largest = torch.amax(scaled, dim=-1, keepdim=True)
        return scaled, largest

    def _matmul_pv(self, b, operands, slot):
        """[B]: per block, P transposed on TensorE into PSUM a group of keys at
        a time, each group copied out into Pᵀ, then P·V into the block's PSUM
        slot of step parity ``slot``.  ``b`` holds the buffers
        (``_alloc_state``) and ``operands`` are the P and V tiles."""
        rows, d, tkv = self.rows, self.d, self.tkv
        groups = len(self.groups)

        def body(p, v, probs_t, transposes, context, slot):
            values = _block(v, (0, 0), (tkv, d))
            for block in range(self.blocks):
                # Consecutive blocks, of this step and the next, rotate
                # through Pᵀ's slots and the transposes' tiles.
                order = slot * self.blocks + block
                kmajor = get_slot(probs_t, order % 2)
                probs = self._rows_of(p, block, tkv)
                for g, (lo, hi) in enumerate(self.groups):
                    tile = get_slot(transposes, (order * groups + g) % 2)
                    tile = _block(tile, (0, 0), (hi - lo, rows))
                    keys = _block(probs, (0, lo), (rows, hi - lo))
                    voyager.insert(torch.transpose(keys, 0, 1), tile)
                    voyager.insert(
                        tile.clone(), _block(kmajor, (lo, 0), (hi - lo, rows))
                    )
                result = self._context(context, slot, block)
                voyager.insert(KMAJOR_MATMUL(kmajor, values), result)

        body(*operands, b.probs_t, b.transposes, b.context, slot)

    def _bank(self, scores, slot, block, i):
        """Block ``block``'s bank ``i`` of the PSUM ``scores``, of step
        parity ``slot``."""
        index = (slot * self.blocks + block) * len(self.banks) + i
        return get_slot(scores, index)

    def _context(self, context, slot, block):
        """Block ``block``'s P·V in the PSUM ``context``, of step parity
        ``slot``."""
        return get_slot(context, slot * self.blocks + block)

    def _opv(self, b, slot):
        """The running output ``o``: P·V stays in PSUM (``_context``), so
        ``slot`` is the contract's, always 0 here (``zeroes_state``)."""
        return b.o

    def _land_pv(self, b, slot):
        """[E]'s first part: add each block of a Q tile's last P·V into
        ``o`` from PSUM.  ``b`` holds the buffers (``_alloc_state``);
        ``slot`` is the parity of the step whose P it multiplied."""
        for block in range(self.blocks):
            o = self._rows_of(b.o, block, self.d)
            voyager.insert(o + self._context(b.context, slot, block), o)

    def _accumulate_pv(self, b, slot):
        """[F]: per block, ``o = alpha·(o + pv)``, P·V read from PSUM,
        beside its ``rescale`` scratch.  ``b`` holds the buffers
        (``_alloc_state``); ``slot`` is the parity of the step whose P it
        multiplied."""
        scratch = group_regions(b.scratch, RESCALE_GROUP)
        for block in range(self.blocks):
            o = self._rows_of(b.o, block, self.d)
            alpha = self._column(b.alpha, block)
            context = self._context(b.context, slot, block)
            rescaled = with_scratch(
                lambda o, alpha, pv: alpha * (o + pv),
                [o, alpha, context],
                scratch,
            )
            voyager.insert(rescaled, o)

    def _finalize(self, b, l, o):
        """Per block, ``o / l`` into the output tile, stored at its dtype,
        beside its ``finalize`` scratch; under ``transpose_output`` into
        ``out_rows`` first, then transposed on TensorE into PSUM and copied out
        into the output slot.  ``b`` holds the buffers (``_alloc_state``) and
        ``l`` is the tile's running sum; ``o`` is the contract's, always
        ``b.o`` here (``zeroes_state``)."""
        out = get_slot(b.out_slots, 0)
        rows = b.out_rows if self.transpose_output else out
        scratch = group_regions(b.scratch, FINALIZE_GROUP)
        for block in range(self.blocks):
            o = self._rows_of(b.o, block, self.d)
            finished = with_scratch(
                lambda o, l: o / l, [o, self._column(l, block)], scratch
            )
            voyager.insert(finished, self._rows_of(rows, block, self.d))
        if not self.transpose_output:
            return
        tq, d = self.tq, self.d
        transposed = b.output_t
        voyager.insert(
            torch.transpose(_block(rows, (0, 0), (tq, d)), 0, 1), transposed
        )
        voyager.insert(transposed.clone(), _block(out, (0, 0), (d, tq)))


def build_attention(
    node: torch.fx.Node, ctx: BuildContext
) -> torch.fx.GraphModule:
    """Trainium's builder of a K-major flash attention: the shared FA3
    builder run with ``TrainiumFlashAttention``, whose trace keeps the
    instruction each op records while node meta is preserved."""
    with fx_traceback.preserve_node_meta():
        return build_attention_fa3(
            node,
            ctx,
            pipeline=TrainiumFlashAttention,
            query_kmajor=query_kmajor(node),
            transpose_output=writes_transposed(node),
        )
