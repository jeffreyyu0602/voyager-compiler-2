"""Trainium's flash attention: its own schedule of a K-major attention
(``sdpa_kmajor``), written on the shared nest primitives
(``voyager.alloc`` / ``async_load`` / ``insert`` / ``while_loop`` /
``cond``) and read by the NKI writer (``emit.py``).

The query and key are stored ``[*batch, head_dim, tokens]`` and the value
``[*batch, tokens, head_dim]``.  The tile search's grid (``tile_attention``)
gives the query tiles -- each key / value head's, the head group folded
into the query rows -- and the key tiles each walks.  One loop runs the
query tiles, ``AttentionWalk.inner`` an iteration (under ``is_causal`` a
query head's, so every tile's causal widths are known as the kernel is
built), each iteration the same units (``AttentionUnit``): a 128-row block
of a query tile against one key tile.  A unit runs:

- QKᵀ into PSUM, a bank of 512 keys per matmul (one per 128 rows of a
  longer head, accumulating), over the keys the block attends
  (``AttentionUnit.width``: under ``is_causal`` up to the 128-key block
  holding its last row's key);
- the scores out of PSUM into SBUF with each row's max, a bank at a time:
  under ``is_causal`` dropping the keys past each row (``range_select``
  against each row's position, ``bounds``, made once by ``iota``); with an
  explicit mask, scaled and the mask added, so the exponentials take no
  scale, then the row max: one row added to every query's scores
  (``[*batch of 1, 1, keys]``), or a row per query (``[1, 1 or heads,
  tokens, keys]``), its query tile's rows loaded with the tile.  A
  constant bfloat16 mask of a row per query, finite, whose scale's
  reciprocal bfloat16 holds (``mask_on_tensor``) is instead added in PSUM,
  by an identity matmul of the block's mask rows scaled by that reciprocal
  after each bank's QKᵀ, and the scores leave PSUM as unmasked ones;
- the softmax: the running max, the bias ``-scale·max`` and the
  exponentials ``exp(scale·s + bias)`` with their row sum.  The block's
  first key tile starts the state from its own; a later one rescales it by
  ``alpha = exp(scale·m + bias)``;
- then, as the next unit's QKᵀ runs, P transposed on TensorE into PSUM,
  the 128-key blocks of half a bank side by side and copied out in one
  copy, and P·V into PSUM; the output ``o = pv`` at the first key tile, ``o
  = o·alpha + pv`` past it, and ``o / l`` into the output tile at the last
  (``pv / l`` for a block of one key tile).

A query tile's output is stored after its last unit; an output stored
transposed (``transpose_output``, ``[*batch, head_dim, tokens]``) is first
transposed on TensorE through PSUM, a 128-row block at a time.  A query of
one token per head (a decode step's, ``query_kmajor`` false) is loaded as
rows, one per head of the group, and transposed on TensorE into its tile;
its output is stored the same way, a row per head.  Each query tile's
``Qᵀ`` is loaded as the tile before starts, each key / value head's ``Kᵀ``
and ``V`` whole as the iteration before starts.  Every buffer is the one
the tiling placed (``TrainiumAttention.buffers``), laid out ``ROWS``
(``layouts.py``) but a mask's one row, ``REPLICATED``.  Each instruction's
ops carry its record (``layouts.instruction``): the form the writer emits
them as.
"""

import math

import torch
from torch._higher_order_ops.while_loop import while_loop
from torch.fx import traceback as fx_traceback

from voyager_compiler.codegen.bufferize.ops import oracle_disabled
from voyager_compiler.codegen.bufferize.pipeline import get_slot
from voyager_compiler.codegen.bufferize.utils import (
    BuildContext,
    _finalize_exported_gm,
    _lenient_verifier,
    nest_operands,
    outline_dps_ops,
)
from voyager_compiler.codegen.node_info import kernel_inputs
from voyager_compiler.codegen.tiling import attention_loads
from voyager_compiler.export_utils import export_model
from voyager_compiler.shape_prop import ShapeProp, get_arg_value

from ..cost.attention import (
    ALU_ENGINE,
    BIAS_ENGINE,
    attention_walk,
    mask_on_tensor,
    mask_rows,
    mask_scale,
    spans,
)
from ..hardware import PARTITIONS
from ..ops import EXP_SUM, SELECT_MAX
from .gemm import transpose_through
from ..forms import OP_CLASS, builds
from ..tile_layouts import REPLICATED, ROWS
from .layouts import instruction, layout, stamp_layouts

voyager = torch.ops.voyager
# The score a dropped key takes, its exponential 0: float32's lowest, the
# only fill ``range_select`` takes.
FILL = torch.finfo(torch.float32).min
# The GEMM into PSUM of two contraction-major operands, ``[K, M]`` and
# ``[K, N]``, summed in float32.
KMAJOR_MATMUL = torch.ops.quantized_ops.matmul.default
# The engines the ALU passes and the bias run on, as NKI names them.
ALU = f"{ALU_ENGINE}_engine"
BIAS = f"{BIAS_ENGINE}_engine"
# The staging tile of each operand loaded as stored and transposed on
# TensorE (``cost.attention.transposed_load``), and the turn its transposes
# start on in the PSUM box they share.
STAGES = {"query": ("q_stage", 0), "key": ("k_stage", 1)}


def _matmul(stationary, moving):
    return KMAJOR_MATMUL(
        stationary, moving, layout="cx,ck->xk", out_dtype=torch.float32
    )


def _window(tile, starts, sizes):
    """The ``sizes`` window of ``tile``'s last dims at ``starts``, its
    leading dims (of one element each) dropped."""
    lead = tile.dim() - len(sizes)
    return voyager.subview(
        tile,
        [0] * lead + list(starts),
        [1] * lead + list(sizes),
        [1] * tile.dim(),
        squeeze_dim=list(range(lead)),
    )


def _parity(iteration, count, index):
    """The parity of the ``index``-th of the ``count`` things each
    iteration of the loop runs, counted over the whole loop: a slot of a
    buffer of two."""
    if count % 2 == 0:
        return index % 2
    return (iteration * count + index) % 2


def _noop():
    return 0


class TrainiumFlashAttention(torch.nn.Module):
    """The schedule (module docstring), traced whole by ``torch.export``.

    Args:
        walk: The ``AttentionWalk`` of the tiling.
        buffers: The tiling's buffers (``TrainiumAttention.buffers``).
        q_blocks: Query tiles per key / value head, its head group's heads
            folded into the rows.
        head_dim: The head: QKᵀ contracts over it a 128-row run at a time,
            and it is P·V's moving free dim, at most a PSUM bank of float32
            (``build_attention``).
        sq: Query tokens of a head.
        g_head: Query heads per key / value head.
        scale: The scores' scale.
        out_shape: The output's, ``[batch, heads, sq, head_dim]``, or
            ``[batch, heads, head_dim, sq]`` stored transposed; a batch's
            heads are walked one after another, as one element's.
        out_dtype: The output's dtype.
        transposed: The output is stored transposed.
        causal: Each query sees the keys up to its own; else every key.
        masked: An explicit mask is added to the scores.
        mask_rows: The mask holds a row per query token, ``[1, mask_heads,
            tokens, keys]``; else one row every query reads.
        mask_heads: The mask's heads: 1, or every query head's own.
        mask_scale: The reciprocal scale the identity matmul adding the
            mask in PSUM scales it by (``mask_on_tensor``); ``None`` adds
            it as the scores leave PSUM.
        operand_index: Each operand's position among the kernel's inputs,
            by its name (``attention_loads``).
        moves: The ``LoadMove`` each of the query, key and value is read
            through, by name; ``None`` for a plain load.
        heads: The heads of each operand, by name: a block's head counts
            the batch's heads one after another.
    """

    def __init__(
        self,
        *,
        walk,
        buffers,
        q_blocks,
        head_dim,
        sq,
        g_head,
        scale,
        out_shape,
        out_dtype,
        transposed,
        causal,
        masked,
        mask_rows,
        mask_heads,
        mask_scale,
        operand_index,
        moves,
        heads,
    ):
        super().__init__()
        tq, tkv = walk.tq, walk.tkv
        rows_ok = tq % PARTITIONS == 0 or tq < PARTITIONS
        if not rows_ok or tkv % PARTITIONS or (sq % tq and sq != 1):
            raise NotImplementedError(
                f"a {tq} x {tkv} attention tile over {sq} tokens"
            )
        if sq == 1 and (transposed or causal):
            raise NotImplementedError(
                "a one-token query's causal or transposed attention"
            )
        self.walk, self.placed = walk, buffers
        self.q_blocks, self.d = q_blocks, head_dim
        self.g_head, self.scale = g_head, scale
        self.out_shape, self.out_dtype = tuple(out_shape), out_dtype
        self.transposed, self.causal = transposed, causal
        self.masked, self.mask_rows = masked, mask_rows
        self.mask_heads, self.mask_scale = mask_heads, mask_scale
        self.operand_index, self.moves, self.heads = operand_index, moves, heads
        # The mask is added as the scores leave PSUM, not on TensorE.
        self.vector_mask = masked and mask_scale is None
        self.one_token = sq == 1
        if self.one_token and moves.get("query") is not None:
            raise NotImplementedError("a one-token query read through moves")
        self.per_head = max(1, sq // tq)
        by_role = {
            role: (shape, slots) for role, shape, *_, slots, _ in buffers
        }
        # The keys of a bank of scores, the banks of one unit's, and the
        # keys of P transposed into one PSUM tile, as the tiling placed
        # them.
        (_, self.bank), score_slots = by_role["s_psum"]
        self.banks = score_slots // 2
        (self.group, _), _ = by_role["pt_psum"]
        # A score masked as it leaves PSUM is scaled there.
        self.exp_scale = 1.0 if self.vector_mask else scale

    def _alloc(self):
        """Every buffer the tiling placed, by role: a mask's one row, which
        every query row reads, held whole on every partition."""
        allocs = {}
        for role, shape, dtype, _, slots, space in self.placed:
            replicated = role == "mask" and not self.mask_rows
            buffer_layout = REPLICATED if replicated else ROWS
            with layout(buffer_layout):
                allocs[role] = voyager.alloc(list(shape), dtype, space, slots)
        return allocs

    def _load(self, b, name, src, dst, offsets):
        """DMA the block of operand ``name`` at ``offsets`` -- ``[0, head,
        row, column]``, the batch's heads counted one after another --
        from ``src`` into ``dst``, of the buffers ``b``.  An operand read
        through data moves (``moves``) is loaded from the kernel input the
        moves read: the block's offsets, in the operand's ``[batch, head,
        row, column]``, each go to the input dim the moves' permutation
        puts there, the tile lands through that permutation, a pad among
        the moves pads the block, and a window shifts the offsets (a
        stepped one is a ``voyager.subview`` of the input).  One the tiling
        stages (``STAGES``) lands as stored, its last two dims swapped
        back, in its staging tile, and TensorE transposes it into ``dst``
        (``transpose_through``)."""
        move = self.moves.get(name)
        if move is None:
            voyager.async_load(src, dst, offsets)
            return
        role, turn = STAGES.get(name, (None, 0))
        if role not in b:
            self._moved_load(move, name, src, dst, offsets, swap=False)
            return
        stage = get_slot(b[role], 0)
        swapped = [*offsets[:-2], offsets[-1], offsets[-2]]
        self._moved_load(move, name, src, stage, swapped, swap=True)
        transpose_through(stage, dst, b["stage_psum"], turn)

    def _moved_load(self, move, name, src, dst, offsets, swap):
        """``_load``'s DMA of operand ``name`` read through ``move``, its
        tile's last two dims swapped when ``swap``."""
        _, head, *rest = offsets
        heads = self.heads[name]
        moved = [head // heads, head % heads, *rest]
        order = list(move.permutation or range(len(moved)))
        pad = list(move.pad) if move.pad is not None else None
        if swap:
            order[-2:] = order[:-3:-1]
            if pad is not None:
                pad[-2:] = pad[:-3:-1]
        stored = [0] * len(moved)
        for dim, offset in zip(order, moved):
            stored[dim] = offset
        padding, value = None, None
        if pad is not None:
            padding = [0] * len(moved)
            for dim, before in zip(order, pad):
                padding[dim] = before
            value = move.pad_value
        if move.region is not None:
            start, sizes, steps = move.region
            if padding is None and all(step == 1 for step in steps):
                stored = [o if s == 0 else o + s for o, s in zip(stored, start)]
            else:
                src = voyager.subview(
                    src, list(start), list(sizes), list(steps)
                )
        permutation = order if order != sorted(order) else None
        lead = len(moved) - dst.dim()
        voyager.async_load(
            src,
            dst.view([1] * lead + list(dst.shape)),
            stored,
            permutation=permutation,
            padding=padding,
            value=value,
        )

    def _tile_coords(self, tile):
        """``(head, first query token)`` of query tile ``tile``, and the
        key / value head it reads."""
        head_kv, block = tile // self.q_blocks, tile % self.q_blocks
        if self.one_token:
            # The tile's rows are heads of the group.
            return head_kv * self.g_head + block * self.walk.tq, 0, head_kv
        head = head_kv * self.g_head + block // self.per_head
        return head, (block % self.per_head) * self.walk.tq, head_kv

    def _block(self, tile, block):
        """Row block ``block`` of ``tile``, a slot of a ``[tq, cols]``
        buffer."""
        rows = self.walk.rows
        return _window(tile, (block * PARTITIONS, 0), (rows, tile.shape[-1]))

    def _load_query(self, b, q, mask, tile):
        """Query tile ``tile``'s ``Qᵀ`` into its slot, with its rows of a
        mask of a row per query: a one-token query's rows (``q`` read ``[1,
        heads, 1, head_dim]``) transposed on TensorE through PSUM."""
        slot = tile % 2
        head, q_start, _ = self._tile_coords(tile)
        if self.mask_rows:
            mask_head = head if self.mask_heads > 1 else 0
            voyager.async_load(
                mask, get_slot(b["mask"], slot), [0, mask_head, q_start, 0]
            )
        if not self.one_token:
            self._load(
                b, "query", q, get_slot(b["q"], slot), [0, head, 0, q_start]
            )
            return 0
        rows = get_slot(b["q_rows"], 0)
        voyager.async_load(q, rows, [0, head, 0, 0])
        through = get_slot(b["q_t_psum"], slot)
        for r in range(self.walk.row_blocks):
            block = self._head_rows(rows, r)
            columns = _window(
                through, (0, r * PARTITIONS), (self.d, self.walk.rows)
            )
            voyager.insert(torch.transpose(block, 0, 1), columns)
        query = _window(get_slot(b["q"], slot), (0, 0), (self.d, self.walk.tq))
        with instruction("copy", engine=ALU):
            value = through.clone()
        voyager.insert(value, query)
        return 0

    def _head_rows(self, tile, block):
        """Row block ``block`` of a ``[1, tq, 1, d]`` slot: ``[rows, d]``,
        a row per head."""
        return voyager.subview(
            tile,
            [0, block * PARTITIONS, 0, 0],
            [1, self.walk.rows, 1, self.d],
            [1, 1, 1, 1],
            squeeze_dim=[0, 2],
        )

    def _load_heads(self, b, k, v, head_kv):
        """Key / value head ``head_kv``'s ``Kᵀ`` and ``V`` into its slots."""
        slot = head_kv % 2
        self._load(b, "key", k, get_slot(b["k"], slot), [0, head_kv, 0, 0])
        self._load(b, "value", v, get_slot(b["v"], slot), [0, head_kv, 0, 0])
        return 0

    def _scores(self, b, it, u, unit):
        """Unit ``u`` of iteration ``it``: QKᵀ of its block into PSUM, a
        bank of keys per matmul."""
        walk = self.walk
        tile = it * walk.inner + unit.pos
        _, _, head_kv = self._tile_coords(tile)
        parity = _parity(it, len(walk.units), u)
        query = _window(
            get_slot(b["q"], tile % 2),
            (0, unit.block * PARTITIONS),
            (self.d, walk.rows),
        )
        keys = get_slot(b["k"], head_kv % 2)
        for i, (lo, count) in enumerate(spans(unit.width, self.bank)):
            key = _window(keys, (0, unit.key_start + lo), (self.d, count))
            bank = get_slot(b["s_psum"], parity * self.banks + i)
            dst = _window(bank, (0, 0), (walk.rows, count))
            voyager.insert(_matmul(query, key), dst)
            if self.mask_scale is not None:
                ident = get_slot(b["ident"], 0)
                mask = self._mask_window(
                    b, it, unit, unit.key_start + lo, count
                )
                voyager.insert(dst + _matmul(ident, mask), dst)

    def _evict(self, b, it, u, unit, row_max):
        """The scores of unit ``u`` of iteration ``it`` out of PSUM into
        ``s`` with each row's max into ``row_max`` (module docstring)."""
        walk = self.walk
        parity = _parity(it, len(walk.units), u)
        scores = get_slot(b["s"], parity)
        banks = spans(unit.width, self.bank)
        q_row = unit.pos * walk.tq + unit.block * PARTITIONS
        for i, (lo, count) in enumerate(banks):
            bank = get_slot(b["s_psum"], parity * self.banks + i)
            src = _window(bank, (0, 0), (walk.rows, count))
            dst = _window(scores, (0, lo), (walk.rows, count))
            start = unit.key_start + lo
            if self.vector_mask:
                mask = self._mask_window(b, it, unit, start, count)
                with instruction(
                    "scalar_tensor_tensor",
                    op0="multiply",
                    operand0=self.scale,
                    op1="add",
                ):
                    value = src * self.scale + mask
                voyager.insert(value, dst)
                continue
            top = row_max
            if len(banks) > 1:
                top = _window(
                    get_slot(b["bank_max"], 0), (0, i), (walk.rows, 1)
                )
            if self.causal:
                bound = _window(
                    get_slot(b["bounds"], 0),
                    (0, q_row // PARTITIONS),
                    (walk.rows, 1),
                )
                with instruction("range_select", start=start, fill=FILL):
                    value, peak = SELECT_MAX(src, bound, start, FILL)
            else:
                with instruction("tensor_scalar_reduce"):
                    value, peak = SELECT_MAX(src)
            voyager.insert(value, dst)
            voyager.insert(peak, top)
        if self.vector_mask:
            whole = _window(scores, (0, 0), (walk.rows, unit.width))
            with instruction("tensor_reduce", op="maximum"):
                voyager.insert(torch.amax(whole, -1, keepdim=True), row_max)
        elif len(banks) > 1:
            maxima = _window(
                get_slot(b["bank_max"], 0), (0, 0), (walk.rows, len(banks))
            )
            with instruction("tensor_reduce", op="maximum"):
                voyager.insert(torch.amax(maxima, -1, keepdim=True), row_max)

    def _mask_window(self, b, it, unit, start, count):
        """The mask's ``count`` keys from ``start`` that unit ``unit`` of
        iteration ``it`` adds: its block's rows of its query tile's, or the
        one row."""
        if not self.mask_rows:
            return _window(get_slot(b["mask"], 0), (0, start), (1, count))
        tile = it * self.walk.inner + unit.pos
        slot = get_slot(b["mask"], tile % 2)
        rows = _window(slot, (0, 0), (self.walk.tq, slot.shape[-1]))
        return _window(
            rows, (unit.block * PARTITIONS, start), (self.walk.rows, count)
        )

    def _softmax(self, b, it, u, unit):
        """Unit ``u`` of iteration ``it``: the scores evicted, the running
        max and the bias, the exponentials into ``p`` with their row sum,
        past the block's first key tile alpha and the running sum."""
        walk = self.walk
        scale = self.exp_scale
        tile = it * walk.inner + unit.pos
        parity = _parity(it, len(walk.units), u)
        kv_slot, before = unit.kv % 2, (unit.kv - 1) % 2
        m = self._block(get_slot(b["m"], kv_slot), unit.block)
        self._evict(b, it, u, unit, m)
        if not unit.first:
            m_before = self._block(get_slot(b["m"], before), unit.block)
            with instruction("tensor_tensor", op="maximum"):
                voyager.insert(torch.maximum(m, m_before), m)
        bias = self._block(get_slot(b["bias"], kv_slot), unit.block)
        with instruction(
            "tensor_scalar", op0="multiply", operand0=-scale, engine=BIAS
        ):
            voyager.insert(m * -scale, bias)
        if not unit.first:
            alpha = self._block(get_slot(b["alpha"], kv_slot), unit.block)
            with instruction("activation", func="exp", scale=scale):
                voyager.insert(torch.exp(m_before * scale + bias), alpha)
        l = self._block(get_slot(b["l"], tile % 2), unit.block)
        sums = l
        if not unit.first:
            sums = self._block(get_slot(b["row_sum"], kv_slot), unit.block)
        scores = _window(
            get_slot(b["s"], parity), (0, 0), (walk.rows, unit.width)
        )
        probs = _window(
            get_slot(b["p"], parity), (0, 0), (walk.rows, unit.width)
        )
        with instruction("activation_reduce", func="exp", scale=scale):
            value, total = EXP_SUM(scores, bias, scale, probs.dtype)
        voyager.insert(value, probs)
        voyager.insert(total, sums)
        if not unit.first:
            with instruction("scalar_tensor_tensor", op0="multiply", op1="add"):
                voyager.insert(l * alpha + sums, l)

    def _context(self, b, out, it, u, unit):
        """Unit ``u`` of iteration ``it``'s back half: Pᵀ through PSUM, P·V
        into PSUM and the output; after its query tile's last unit, the
        tile stored."""
        walk = self.walk
        tile = it * walk.inner + unit.pos
        head, q_start, head_kv = self._tile_coords(tile)
        parity = _parity(it, len(walk.units), u)
        probs = get_slot(b["p"], parity)
        probs_t = get_slot(b["pt"], parity)
        for g, (lo, count) in enumerate(spans(unit.width, self.group)):
            through = _window(
                get_slot(b["pt_psum"], (parity + g) % 2),
                (0, 0),
                (count, walk.rows),
            )
            keys = _window(probs, (0, lo), (walk.rows, count))
            voyager.insert(torch.transpose(keys, 0, 1), through)
            with instruction("tensor_copy", engine=ALU):
                value = through.clone()
            voyager.insert(value, _window(probs_t, (lo, 0), (count, walk.rows)))
        values = _window(
            get_slot(b["v"], head_kv % 2),
            (unit.key_start, 0),
            (unit.width, self.d),
        )
        stationary = _window(probs_t, (0, 0), (unit.width, walk.rows))
        pv = get_slot(b["pv"], parity)
        voyager.insert(_matmul(stationary, values), pv)
        sums = pv
        if not (unit.first and unit.last):
            o = self._block(get_slot(b["o"], 0), unit.block)
            if unit.first:
                with instruction("copy", engine=ALU):
                    voyager.insert(pv.clone(), o)
            else:
                alpha = self._block(
                    get_slot(b["alpha"], unit.kv % 2), unit.block
                )
                with instruction(
                    "scalar_tensor_tensor", op0="multiply", op1="add"
                ):
                    voyager.insert(o * alpha + pv, o)
            sums = o
        if unit.last:
            l = self._block(get_slot(b["l"], tile % 2), unit.block)
            # No engine's ALU divides: the sums times the row sums'
            # reciprocals, made on VectorE in place.
            with instruction("reciprocal"):
                voyager.insert(torch.reciprocal(l), l)
            with instruction("tensor_scalar", op0="multiply", engine=ALU):
                value = (sums * l).to(self.out_dtype)
            voyager.insert(value, self._out_rows(b, tile, unit.block))
        if not unit.tile_last:
            return
        if self.transposed:
            self._store_transposed(b, out, tile, head, q_start)
        else:
            voyager.async_store(
                get_slot(b["out"], tile % 2), out, [0, head, q_start, 0]
            )

    def _out_rows(self, b, tile, block):
        """Row block ``block`` of query tile ``tile``'s output rows."""
        if self.transposed:
            return self._block(get_slot(b["out"], 0), block)
        slot = get_slot(b["out"], tile % 2)
        if self.one_token:
            return self._head_rows(slot, block)
        return self._block(_window(slot, (0, 0), (self.walk.tq, self.d)), block)

    def _store_transposed(self, b, out, tile, head, q_start):
        """Store query tile ``tile``'s output transposed, ``[head_dim,
        tq]``: each 128-row block transposed on TensorE into its columns of
        a PSUM tile, copied out whole and stored."""
        walk = self.walk
        through = get_slot(b["out_t_psum"], 0)
        rows = get_slot(b["out"], 0)
        for r in range(walk.row_blocks):
            columns = _window(through, (0, r * PARTITIONS), (self.d, walk.rows))
            voyager.insert(torch.transpose(self._block(rows, r), 0, 1), columns)
        out_t = get_slot(b["out_t"], tile % 2)
        whole = _window(out_t, (0, 0), (self.d, walk.tq))
        with instruction("copy", engine=ALU):
            value = through.clone()
        voyager.insert(value, whole)
        voyager.async_store(out_t, out, [0, head, 0, q_start])

    def _make_identity(self, b):
        """The identity the mask's rows are matmulled by, scaled by
        ``mask_scale``."""
        ident = get_slot(b["ident"], 0)
        with instruction("identity", scale=self.mask_scale):
            value = torch.eye(ident.shape[0], dtype=ident.dtype)
            value = value * self.mask_scale
        voyager.insert(value, ident)

    def _make_bounds(self, b):
        """Each row's position in its head, ``128 c + p`` at column ``c``
        of partition ``p`` (``iota``)."""
        bounds = get_slot(b["bounds"], 0)
        cols = bounds.shape[-1]
        with instruction("iota"):
            positions = torch.arange(cols * PARTITIONS, dtype=torch.float32)
            value = positions.reshape(cols, PARTITIONS).t()
        voyager.insert(value, bounds)

    def forward(self, *operands):
        walk = self.walk
        units, last = walk.units, len(walk.units) - 1
        index = self.operand_index
        q, k, v = (operands[index[n]] for n in ("query", "key", "value"))
        mask = operands[index["attn_mask"]] if "attn_mask" in index else None
        # A batch's heads one after another, as the heads of one element:
        # the same bytes.  An operand read through moves is loaded from
        # the input they read, its blocks addressed in it (``_load``).
        q, k, v = (
            (
                t
                if self.moves.get(n) is not None
                else t.reshape(1, -1, *t.shape[2:])
            )
            for n, t in zip(("query", "key", "value"), (q, k, v))
        )
        if self.one_token:
            # The heads' one-token queries, a row each: the same bytes.
            q = q.reshape(1, q.shape[1], 1, self.d)
        b = self._alloc()
        batch, *shape = self.out_shape
        out = voyager.alloc([1, batch * shape[0], *shape[1:]], self.out_dtype)
        if self.masked and not self.mask_rows:
            voyager.async_load(mask, get_slot(b["mask"], 0), [0, 0, 0, 0])
        if self.causal:
            self._make_bounds(b)
        if self.mask_scale is not None:
            self._make_identity(b)
        self._load_heads(b, k, v, 0)
        self._load_query(b, q, mask, 0)

        def cond_fn(it):
            return it < walk.iterations

        def body_fn(it):
            def back_before():
                # The back half of the iteration before's last unit.
                self._context(b, out, it - 1, last, units[last])
                return 0

            for u, unit in enumerate(units):
                tile = it * walk.inner + unit.pos
                self._scores(b, it, u, unit)
                if u > 0:
                    self._context(b, out, it, u - 1, units[u - 1])
                else:
                    torch.cond(it > 0, back_before, _noop)
                    self._prefetch_heads(b, k, v, it)
                if unit.tile_first:
                    nxt = tile + 1
                    torch.cond(
                        nxt < walk.tiles,
                        lambda nxt=nxt: self._load_query(b, q, mask, nxt),
                        _noop,
                    )
                self._softmax(b, it, u, unit)
            return (it + 1,)

        while_loop(cond_fn, body_fn, (0,))
        self._context(b, out, walk.iterations - 1, last, units[last])
        return out.reshape(self.out_shape)

    def _prefetch_heads(self, b, k, v, it):
        """The next key / value head's ``Kᵀ`` and ``V`` when iteration
        ``it + 1`` starts one."""
        nxt = (it + 1) * self.walk.inner
        starts = (nxt < self.walk.tiles) & (nxt % self.q_blocks == 0)
        torch.cond(
            starts,
            lambda: self._load_heads(b, k, v, nxt // self.q_blocks),
            _noop,
        )


@builds(OP_CLASS, "sdpa_kmajor")
def build_attention(
    node: torch.fx.Node, ctx: BuildContext
) -> torch.fx.GraphModule:
    """Trainium's builder of a K-major flash attention (``sdpa_kmajor``),
    causal or with an explicit mask (``mask_rows``): the schedule of
    ``TrainiumFlashAttention`` at the tile search's tiling, in the buffers
    it placed.

    Raises:
        NotImplementedError: A mask ``mask_rows`` does not take, a head
            wider than one P·V matmul's moving free dim (a PSUM bank of
            float32), or a tile the schedule does not build.
    """
    group, (node, loads) = node, attention_loads(node)
    q_node, k_node, v_node = node.args[:3]
    mask_node = get_arg_value(node, 3, "attn_mask", None)
    causal = bool(get_arg_value(node, 5, "is_causal", False))
    per_query = mask_rows(node)
    q, k, v = (n.value for n in (q_node, k_node, v_node))
    if q.dim() != 4:
        raise NotImplementedError(f"{node.name}: a query of {q.shape}")
    head_dim, sq = q.shape[-2:]
    if head_dim > ctx.config.moving_free_max:
        raise NotImplementedError(f"{node.name}: a head of {head_dim}")
    scale = node.kwargs.get("scale") or 1.0 / math.sqrt(head_dim)
    result = group.meta["tile_result"]
    *_, q_blocks, _ = result.grid
    tile_sizes = result.tiling.tile_sizes
    pattern = TrainiumFlashAttention(
        walk=attention_walk(result.grid, tile_sizes, sq, causal),
        buffers=result.placement.buffers,
        q_blocks=q_blocks,
        head_dim=head_dim,
        sq=sq,
        g_head=q.shape[1] // k.shape[1],
        scale=float(scale),
        out_shape=node.value.shape,
        out_dtype=node.value.dtype,
        transposed=bool(node.kwargs.get("transpose_output")),
        causal=causal,
        masked=mask_node is not None,
        mask_rows=per_query,
        mask_heads=mask_node.value.shape[1] if per_query else 1,
        mask_scale=mask_scale(node) if mask_on_tensor(node) else None,
        operand_index={name: position for name, (position, _) in loads.items()},
        moves={name: move for name, (_, move) in loads.items()},
        heads={
            name: operand.value.shape[1]
            for name, operand in zip(("query", "key", "value"), node.args[:3])
        },
    )
    # ``forward`` takes the kernel's inputs, each operand from its position
    # (``attention_loads``).
    inputs = tuple(n.value.clone() for n in kernel_inputs(group))
    with _lenient_verifier(), fx_traceback.preserve_node_meta():
        gm = export_model(pattern, inputs)
    gm = _finalize_exported_gm(gm)
    for loop in gm.graph.nodes:
        if loop.target is torch.ops.higher_order.while_loop:
            loop.meta["loop_extents"] = [(0, pattern.walk.iterations, 1)]
    with oracle_disabled():
        ShapeProp(gm, recurse=True).propagate(*nest_operands(gm, inputs))
    # Each instruction of several ops becomes one op storing its result.
    outline_dps_ops(gm)
    return stamp_layouts(gm, ROWS)
