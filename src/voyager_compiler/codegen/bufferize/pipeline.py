"""Unified Pallas-``pallas_call``-style kernel scheduler.

One scheduler subsuming the pointwise / pooling / GEMM bufferization builders:
given a ``kernel``, a ``grid``, and per-operand ``InputSpec`` / ``OutputSpec``
block specs, it emits a single rolled ``while_loop`` over the flattened grid.

Spec-driven for tile addressing, mutate-style for compute (Pallas ``out_ref``
semantics): each grid step loads every tiled input's current block into its SRAM
slot, calls ``kernel(grid_index, *in_slots, *out_slots)`` which writes each
output SRAM slot, then stores each out slot to DRAM.
"""

import functools
import itertools
import math
import operator
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from torch._higher_order_ops.while_loop import while_loop
from torch.fx import traceback as fx_traceback

from voyager_compiler.codegen.bufferize.ops import (
    MemoryLevel,
    oracle_disabled,
    with_scratch,
)
from voyager_compiler.codegen.bufferize.utils import (
    DISPATCH_META,
    DispatchStamp,
    _finalize_exported_gm,
    _lenient_verifier,
    _tag_loop_extents,
    dispatch_nodes,
    dispatch_units,
    effect_cond,
    nest_operands,
    outline_dps_ops,
    voyager,
)
from voyager_compiler.codegen.node_info import (
    inverse_permutation,
    is_kernel_node,
    kernel_inputs,
    is_nop,
    subgraph_module,
)
from voyager_compiler.codegen.tiling import (
    InputSpec,
    OutputSpec,
    ScratchSpec,
    Window,
    entry_steps,
    held_blocks,
    kernel_buffers,
    kernel_store_lag,
    read_kernel,
    revisit_guards,
    scratch_slot_moves,
    scratch_steps_per_block,
    shared_output,
    window_load_guards,
    window_load_positions,
    window_loaded_inputs,
    window_stored_outputs,
)
from voyager_compiler.export_utils import export_model
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.shape_prop import ShapeProp

_SRAM = int(MemoryLevel.SRAM)
_WITH_SCRATCH = torch.ops.higher_order.with_scratch


def spec_tiled_dims(spec, grid):
    """``(d, g, r)`` for each operand dim of ``spec`` that is dynamically
    indexed, once per tiled grid dim ``g`` (``grid > 1``) that moves its
    block (``entry_steps``), outermost first, unless it is broadcast.
    Whole / broadcast / ``None``-mapped dims stay at block 0 and are left
    out.  ``r`` is how many consecutive steps of ``g`` read the *same*
    block — 1 unless the operand repeats over ``g`` (a GQA head, say).
    """
    bcast = getattr(spec, "is_broadcast", None)
    rep = getattr(spec, "repeat", None)
    for d, entry in enumerate(spec.index_map):
        if bcast is not None and bcast[d]:
            continue
        held = rep[d] if rep is not None else 1
        for g, r in entry_steps(entry, held, grid):
            if grid[g] > 1:
                yield d, g, r


def block_address(spec, grid, grid_index):
    """Where does ``spec``'s tile at ``grid_index`` start in the buffer it
    is copied from or to?  The element offset along each dim: the block
    index along each dim the grid moves (a dim it repeats over advancing
    every ``r``-th step, one following several grid dims their blocks
    flattened, one that wraps starting again after ``wrap`` blocks) times
    the step between blocks (``spec.strides``, the tile when ``None``),
    and 0 along the rest."""
    pitches = spec.strides or spec.tile_sizes
    wraps = getattr(spec, "wrap", None) or (None,) * len(spec.index_map)
    indices = [None] * len(spec.index_map)
    for d, g, r in spec_tiled_dims(spec, grid):
        block = grid_index[g] if r == 1 else grid_index[g] // r
        if indices[d] is not None:
            block = indices[d] * (grid[g] // r) + block
        indices[d] = block
    offsets = [0] * len(spec.index_map)
    for d, index in enumerate(indices):
        if index is None:
            continue
        if wraps[d] is not None:
            index = index % wraps[d]
        offsets[d] = index if pitches[d] == 1 else index * pitches[d]
    return offsets


def _load_block(copy, src, dst, spec, grid, grid_index):
    """Copy the block of input ``spec`` at ``grid_index`` from ``src``, the
    input in DRAM, into ``dst`` with ``copy`` (``voyager.async_load`` or a
    builder's own load), carrying the input halo (``strides`` / ``pad`` /
    ``pad_value``).  A piece of an input is loaded from its window of it
    (``region``): the offsets shift by the window's start, or, for a window
    that steps or a padded load, index it as a ``voyager.subview`` of
    ``src``.  A tile
    holding the input's dims in another order is named by its block in the
    input's own dims, which the DMA lands through its ``permutation``.  A
    tile its views regroup (``InputSpec.landed``) is loaded as the landed
    tile, into ``dst`` viewed in the landed tile's shape, and from ``src``
    viewed as the load reads it (``source_shape``)."""
    if spec.landed is not None:
        spec = spec.landed
        dst = dst.view(list(spec.tile_sizes))
    if spec.source_shape is not None:
        src = src.view(list(spec.source_shape))
    offsets = block_address(spec, grid, grid_index)
    pad = spec.pad
    if spec.permutation is not None:
        # Tile dim ``i`` holds input dim ``permutation[i]``.
        inverse = inverse_permutation(spec.permutation)
        offsets = [offsets[i] for i in inverse]
        if pad is not None:
            pad = [pad[i] for i in inverse]
    if spec.region is not None:
        start, sizes, steps = spec.region
        if pad is None and all(step == 1 for step in steps):
            offsets = _shifted(offsets, start)
        else:
            # A padded load fills what lies outside the window, not what
            # lies outside the whole input, so it reads the window alone.
            src = voyager.subview(src, list(start), list(sizes), list(steps))
    permutation = spec.permutation
    copy(
        src,
        dst,
        offsets,
        permutation=None if permutation is None else list(permutation),
        padding=None if pad is None else list(pad),
        value=spec.pad_value,
    )


def _shifted(offsets, shift):
    """``offsets`` moved by ``shift`` along each dim, adding only where the
    shift is not 0 (a 0 shift emits no ``add``)."""
    return [o if s == 0 else o + s for o, s in zip(offsets, shift)]


def _slot_of(ordinal, num_slots):
    """Which of a buffer's ``num_slots`` slots does its tile ``ordinal``
    take: ``ordinal % num_slots``, or slot 0 of a single-slot buffer, which
    leaves the control processor nothing to compute."""
    return 0 if num_slots == 1 else ordinal % num_slots


@dataclass
class _Window:
    """The ``num_slots``-dependent slice of a grid step's context: the current
    read slot and the depth-``D`` prefetch window (``D = num_slots - 1``).  One
    per distinct buffer count in use, so operands sharing a depth share these
    nodes (the uniform case emits exactly one window — an unchanged graph).
    """

    cur_slot: object
    fetch_idx: object
    prev_edge: object
    has_fetch: object
    first: object


@dataclass
class _StepCtx:
    """Per-grid-step values computed once in ``body_fn`` and shared by every
    operand's scheduler.  The count-independent indices (``cur`` / ``next`` /
    ``prev`` / ``last``) are shared directly; the count-dependent slot and
    prefetch window live in ``windows`` keyed by buffer count, so a reader takes
    ``windows[self.num_slots]`` for its own depth.  Nothing is recomputed inside
    a scheduler — that would duplicate the traced ``delinearize_index`` nodes.
    """

    step: object
    cur: object
    next: object
    prev: object
    last: object
    windows: dict  # num_slots -> _Window


def get_slot(buf, slot):
    """One slot of a pipelined buffer (``[num_slots, *tile]``), as an explicit
    ``voyager.subview``: offset ``slot`` along the slot dim, the whole tile
    along the rest, and the slot dim dropped — it is not a tensor dim.  ``slot``
    may be a runtime value (``step % num_slots``).

    Said with ``buf[slot]`` this would be an ``aten.select``, indistinguishable
    from a model slicing a tensor — and the two mean opposite things: a slot
    pick renames storage (it folds into the operand's ``TensorBoxRef``, as the
    window that reference makes), while a slice reads bytes of its own.
    """
    shape = list(buf.shape)
    offsets = [slot] + [0] * (len(shape) - 1)
    sizes = [1] + shape[1:]
    strides = [1] * len(shape)
    return voyager.subview(buf, offsets, sizes, strides, squeeze_dim=[0])


class _BufferedRef:
    """Per-operand software-pipeline scheduler (Pallas ``BufferedRef``).

    Owns one tiled input's or one output's *window* — its ``num_slots``-deep
    SRAM ``slots`` — plus the state machine that drives it: slot selection,
    copy predicates, prologue priming, and producer / consumer / store
    cursor advancement.  It emits no synchronization: the sync pass derives
    every wait on the copies it issues.

    It holds **no mutable runtime state**: each method takes the loop-carried
    counter as a plain argument and returns the updated SymInt (the live cursors
    live in the ``while_loop`` operands), so the scheduler stays exportable.
    """

    _IN = "in"
    _OUT = "out"

    def __init__(
        self,
        kind,
        spec,
        grid,
        num_slots,
        slots,
        lag,
        load=None,
        source_slot=None,
        store=None,
    ):
        self.kind = kind
        self.spec = spec
        self.grid = grid
        self.ndim = len(grid)
        self.num_steps = math.prod(grid)
        self.num_slots = num_slots
        # Prefetch distance (blocks ahead): one slot holds the block in use,
        # and a lagged kernel keeps one more for the dispatch still in flight.
        self.D = max(0, num_slots - 1 - lag)
        self.slots = slots  # SRAM window: [num_slots, *tile_sizes]
        # An input keeping the blocks its sweep comes back to in its slots
        # (``held_blocks``) loads and reads the slot its grid index names,
        # with no cursor; ``None`` for any other buffer.
        self.held = held_blocks(spec, grid, num_slots)
        # The copy issuing this input's tile in place of the DMA
        # (``KernelExtension.loads``), its buffers bound; ``None`` for the
        # DMA.
        self.load = load
        # The copy issuing this output's tile store in place of the DMA
        # (``KernelExtension.stores``), its buffers bound; ``None`` for the
        # DMA.
        self.store = store
        # An output stored from a window of a scratch tile
        # (``OutputSpec.stored_from``) has ``slots`` that tile's buffer.
        # When the tile turns through its ``num_slots`` slots with the
        # output's tiles (``PipelinedKernel._source_tile``), the store reads
        # the slot of the tile it stores, as from an output's own slots;
        # otherwise ``source_slot`` is the one slot it reads (``None`` for a
        # buffer of one slot).
        self.stored_from = getattr(spec, "stored_from", None)
        self.source_slot = source_slot
        # An output stored from another output's tile (``shared_output``)
        # has ``slots`` that output's and moves through them with it; its
        # tile names that tile in its own shape.
        self.tile_view = None
        shared = shared_output(spec)
        if shared is not None and (
            tuple(self.stored_from.sizes) == tuple(shared.tile_sizes)
            or math.prod(self.stored_from.sizes) == math.prod(shared.tile_sizes)
            and not any(self.stored_from.offsets)
        ):
            # The whole tile, renamed; a window of it is read as one.
            self.stored_from = None
            self.tile_view = list(spec.tile_sizes)
        # An output whose tile is complete only on the steps its writer
        # runs on (``OutputSpec.guards``) is stored on those alone; an
        # input read on some steps alone (``InputSpec.guards``) is loaded
        # and read on those alone.
        self.guards = getattr(spec, "guards", ())
        # An output whose tiles an outer loop revisits is stored on its
        # last visit alone (``revisit_guards``); its slots still turn on
        # every finished tile.
        self.revisits = ()
        if kind == self._OUT:
            self.revisits = revisit_guards(spec, grid)

    def _block(self, coord, r):
        """The block index a grid coord addresses: every ``r``-th step advances
        it, so a repeated operand re-reads one tile ``r`` times."""
        return coord if r == 1 else coord // r

    def _indices_differ(self, cur, next):
        """Whether this operand's tile block changes between grid points ``cur``
        and ``next`` — the load / store change predicate.

        A chained ``|`` of ``SymBool``s over the tiled (non-broadcast) dims — no
        Python ``any`` short-circuit (would data-dependent-guard inside the
        traced loop), no mixed-radix arithmetic.  Seeded with the first term
        (not ``False``) to avoid a redundant ``False | ...`` node.
        """
        differ = None
        for _, g, r in spec_tiled_dims(self.spec, self.grid):
            term = self._block(cur[g], r) != self._block(next[g], r)
            differ = term if differ is None else (differ | term)
        return False if differ is None else differ

    def _innermost_tiled_dim(self):
        """The fastest-varying tiled grid dim (last dim with extent > 1, whose
        coord advances every step in row-major order); ``None`` if none.
        """
        tiled = [g for g in range(self.ndim) if self.grid[g] > 1]
        return tiled[-1] if tiled else None

    def _single_block(self):
        """Whether the whole sweep reads one block of this operand — every
        tiled dim's block count (``ceil(grid[g] / r)``) collapses to one.
        The fit gives such a buffer one slot: it has no next tile to hold.
        """
        return all(
            self.grid[g] <= r
            for _, g, r in spec_tiled_dims(self.spec, self.grid)
        )

    def _advances_every_step(self):
        """Whether this operand's tile block changes on every grid step (it
        spans the innermost tiled, non-broadcast dim).  Known at build time:
        when True the DMA is emitted unconditionally — no ``torch.cond`` guard,
        no counter ``sym_ite``.  A dim it *repeats* over advances only every
        ``r``-th step, so it does not qualify, nor does an output stored on
        the steps its ``guards`` hold only.
        """
        inner = self._innermost_tiled_dim()
        if inner is None or self.guards:
            return False
        return any(
            g == inner and r == 1
            for _, g, r in spec_tiled_dims(self.spec, self.grid)
        )

    def _follows_cursor(self):
        """Whether this input's loads and reads take their slots from a
        load and a read cursor: its block neither changes on every step
        nor is held (``held``)."""
        return self.held is None and not self._advances_every_step()

    def _unravel(self, flat):
        """The row-major grid coords of flat index ``flat`` as plain Python
        ints — the build-time counterpart of ``voyager.delinearize_index``, used
        for the static prologue positions so their block dedup is a Python
        ``if`` (no ``torch.cond``).
        """
        out = [0] * self.ndim
        for d in range(self.ndim - 1, -1, -1):
            flat, out[d] = divmod(flat, self.grid[d])
        return tuple(out)

    def _load_tile(self, src, slot, grid_idx):
        """Async-DMA ``src``'s tile at ``grid_idx`` into SRAM slot ``slot``
        through the moves its load does (``_load_block``).  An input with a
        load of its own (``KernelExtension.loads``) issues the copy
        itself."""
        copy = voyager.async_load
        if self.load is not None:
            copy = functools.partial(self.load, slot)
        _load_block(
            copy,
            src,
            get_slot(self.slots, slot),
            self.spec,
            self.grid,
            grid_idx,
        )

    def _finishes(self, ctx):
        """Whether this output's tile is complete after step ``ctx.cur``:
        the next step addresses another tile of it, or this is the last
        step, and its writer ran on this step (``guards``)."""
        finished = self._indices_differ(ctx.cur, ctx.next) | ctx.last
        return self._and_guards(finished, ctx.cur)

    def _counts_tile(self, ctx):
        """Whether the store counter advances after step ``ctx.cur``: the
        tile finishes (``_finishes``). For a scratch tile or a shared output,
        every store follows the same slots even when its guards skip some
        blocks. Check the spec because renaming a whole tile clears
        ``self.stored_from`` without giving the store its own slots."""
        if self.spec.stored_from is None or self.num_slots == 1:
            return self._finishes(ctx)
        return self._indices_differ(ctx.cur, ctx.next) | ctx.last

    def _and_guards(self, condition, grid_index):
        """``condition`` and, for a buffer with ``guards``, their holding
        at ``grid_index``."""
        holds = _guard_holds(self.guards, self.grid, grid_index)
        if holds is True:
            return condition
        if holds is False:
            return False
        return holds if condition is True else condition & holds

    def _on_last_visit(self, condition, grid_index):
        """``condition`` and, for an output whose tiles an outer loop
        revisits, ``grid_index`` being on the last visit
        (``revisit_guards``), the only one stored."""
        holds = _guard_holds(self.revisits, self.grid, grid_index)
        if holds is True:
            return condition
        if holds is False:
            return False
        return holds if condition is True else condition & holds

    def _stored_tile(self, slot):
        """The tile a store reads: the output slot ``slot``, or for a
        result stored from a window of a scratch tile or of another
        output's tile that window, renamed to the result's tile: of slot
        ``slot`` of the other output's slots, or of the scratch's when it
        turns through several with the output's tiles, else of the
        scratch's one slot (``source_slot``)."""
        if self.stored_from is None:
            return self._slot_tile(slot)
        source = self.slots
        # An output's slots keep their slot dim even when there is one.
        if self.num_slots > 1 or shared_output(self.spec) is not None:
            source = get_slot(source, slot)
        elif self.source_slot is not None:
            source = get_slot(source, self.source_slot)
        window = self.stored_from
        run = voyager.subview(
            source,
            list(window.offsets),
            list(window.sizes),
            [1] * len(window.sizes),
        )
        return run.view(list(self.spec.tile_sizes))

    def _store_tile(self, src, dst, grid_idx):
        """Async-DMA SRAM tile ``src`` -> ``dst``'s block at ``grid_idx``; a
        piece of a result goes to its run of ``dst``.  A tile holding the
        result's dims in another order is named by its block in the
        result's own dims, which the DMA writes through its
        ``permutation``.  An output with a store of its own
        (``KernelExtension.stores``) issues the copy itself."""
        spec = self.spec
        offsets = block_address(spec, self.grid, grid_idx)
        permutation = spec.permutation
        if permutation is not None:
            # Tile dim ``i`` holds result dim ``permutation[i]``.
            inverse = inverse_permutation(permutation)
            offsets = [offsets[i] for i in inverse]
        # A piece's offsets count the result's own dims.
        if spec.offsets is not None:
            offsets = _shifted(offsets, spec.offsets)
        if self.store is not None:
            self.store(src, dst, offsets, permutation=permutation)
            return
        if permutation is None:
            voyager.async_store(src, dst, offsets)
            return
        voyager.async_store(src, dst, offsets, permutation=list(permutation))

    def prime_prologue(self, src):
        """Prime the first ``D`` logical positions from DRAM ``src``,
        deduplicating reused blocks (positions are static concrete coords, so
        the dedup is a Python ``if``).  A single-block operand primes its one
        block even at ``D == 0`` — the slot is never overwritten, and priming
        here keeps the load off the loop body's critical path.  A held input
        (``held``) primes the positions that load their block, each into the
        slot its grid index names.  Return the number of copies issued, the
        seed of the input's copy cursor.
        """
        num_copies = 0
        prev_idx = None
        for p in range(min(self.D, self.num_steps) or self._single_block()):
            idx = self._unravel(p)
            if self.held is not None:
                loads, slot = self.held.loads_at(idx), self.held.slot(idx)
            else:
                loads = p == 0 or self._indices_differ(prev_idx, idx)
                if not self._single_block():
                    loads = self._and_guards(loads, idx)
                slot = num_copies % self.num_slots
            if loads:
                self._load_tile(src, slot, idx)
                num_copies += 1
            prev_idx = idx
        return num_copies

    def copy_in(self, ctx, src, load_count):
        """Phase 1 — prefetch the block ``D`` steps ahead of DRAM ``src`` into
        ``copy_slot``.  An always-advance input copies on every step that has
        a block left to fetch (``has_fetch``), its slot following the step,
        and carries no cursor (``load_count`` ``None``); a held one
        (``held``) copies a block on its first step in its sweep, into the
        slot its grid index names, and carries none either; a guarded one
        copies only when a new block enters the window edge, its slot
        following its cursor.  Returns the copy cursor ``load_count``
        advanced by this step's copy.
        """
        if self.D == 0 and self._single_block():
            # The prologue primed the operand's only block.
            return load_count
        nb = self.num_slots
        w = ctx.windows[nb]
        has_fetch = w.has_fetch if self.D > 0 else True
        if self.held is not None:
            copy_slot = self.held.slot(w.fetch_idx)
            loads = self.held.loads_at(w.fetch_idx)
            should_copy = loads if has_fetch is True else has_fetch & loads
            next_count = None
        elif self._advances_every_step():
            copy_slot = _slot_of(ctx.step + self.D, nb)
            should_copy = has_fetch
            next_count = None
        else:
            copy_slot = _slot_of(load_count, nb)
            differ = self._indices_differ(w.prev_edge, w.fetch_idx)
            # No prefetch-ahead (``D == 0``): copy on the first step or a
            # block change (no prologue primes the first block).  Otherwise
            # prefetch-gated.
            should_copy = (
                (w.first | differ) if self.D == 0 else (has_fetch & differ)
            )
            should_copy = self._and_guards(should_copy, w.fetch_idx)
            next_count = torch.sym_ite(should_copy, load_count + 1, load_count)
        effect_cond(
            should_copy,
            lambda: self._load_tile(src, copy_slot, w.fetch_idx),
        )
        return next_count

    def read_slot(self, ctx, wait_count):
        """Phase 2 — the tile of the block this step reads: an always-advance
        input reads block ``step``, a held one the slot its grid index names,
        a reused input the block its consumer cursor names.
        """
        if self.held is not None:
            rs = self.held.slot(ctx.cur)
        elif self._advances_every_step():
            rs = ctx.windows[self.num_slots].cur_slot
        else:
            rs = _slot_of(wait_count, self.num_slots)
        return get_slot(self.slots, rs)

    def advance_consumer(self, ctx, wait_count):
        """Phase 6 (guarded inputs) — the current block is done when it changes
        next step or this is the last step; advance the consumer cursor.
        """
        finished = ctx.last | self._indices_differ(ctx.cur, ctx.next)
        # A block is read only on the steps it is loaded on.
        finished = self._and_guards(finished, ctx.cur)
        if finished is False:
            return wait_count
        return torch.sym_ite(finished, wait_count + 1, wait_count)

    def write_slot(self, store_count):
        """Phase 3 — the slot this tile is written into: the output tile's
        ordinal ``store_count`` modulo the slots; for an output stored from
        a window of a scratch tile, that window of the slot.
        """
        slot = _slot_of(store_count, self.num_slots)
        if self.stored_from is not None:
            return self._stored_tile(slot)
        return self._slot_tile(slot)

    def _slot_tile(self, slot):
        """The tile in slot ``slot``, in this output's own shape."""
        tile = get_slot(self.slots, slot)
        return tile if self.tile_view is None else tile.view(self.tile_view)

    def copy_out(self, ctx, dst, store_count, out_slot):
        """Phase 5 (``lag == 0``) — store the completed output tile
        ``out_slot`` to DRAM ``dst`` and return the advanced store counter.
        Unconditional when the output advances every step; otherwise
        store-in-cond so a reduction writes once per output tile (when its
        block completes or on the last step).  A tile an outer loop
        revisits is stored on its last visit only.
        """
        if self._advances_every_step():
            should_store = self._on_last_visit(True, ctx.cur)
            if should_store is True:
                self._store_tile(out_slot, dst, ctx.cur)
            else:
                effect_cond(
                    should_store,
                    lambda: self._store_tile(out_slot, dst, ctx.cur),
                )
            return store_count + 1
        effect_cond(
            self._on_last_visit(self._finishes(ctx), ctx.cur),
            lambda: self._store_tile(out_slot, dst, ctx.cur),
        )
        return torch.sym_ite(
            self._counts_tile(ctx), store_count + 1, store_count
        )

    def store_lagged(self, ctx, dst, store_count):
        """Phase 5 (``lag == 1``) — store the tile that finished on the
        previous step, from the slot one behind the tile being computed
        (``(store_count - 1) % num_slots``), and return the advanced count.
        Nothing is stored on step 0; a held output stores only on its own
        block boundary.  Flat conds — a ``SymBool`` predicate cannot be
        captured into an outer cond's operands, so ``step >= 1`` folds into
        the store predicate.
        """
        slot = _slot_of(store_count - 1, self.num_slots)
        if self._advances_every_step():
            should_store = ctx.step >= 1
            next_count = store_count + 1
        else:
            should_store = self._and_guards(
                (ctx.step >= 1) & self._indices_differ(ctx.prev, ctx.cur),
                ctx.prev,
            )
            next_count = torch.sym_ite(
                self._counts_tile(ctx), store_count + 1, store_count
            )
        effect_cond(
            self._on_last_visit(should_store, ctx.prev),
            lambda: self._store_tile(self._stored_tile(slot), dst, ctx.prev),
        )
        return next_count


def _input_pieces(entry):
    """The specs of one kernel input's entry in a scheduler's ``in_specs``:
    none for an input passed whole (``None``), its spec, or the specs of
    the pieces it is loaded in."""
    if entry is None:
        return ()
    if isinstance(entry, (tuple, list)):
        return tuple(entry)
    return (entry,)


class PipelinedKernel(torch.nn.Module):
    """Spec-driven, mutate-style kernel scheduler (see module docstring).

    ``kernel(grid_index, *in_slots, *out_slots, *scratch)`` is the per-tile
    compute; it writes each output SRAM slot (via ``voyager.insert``) rather
    than returning a value.  A ``None`` input spec is a whole / scalar /
    codebook operand, passed through un-tiled.  A tuple of specs is an
    input loaded in pieces, one slot each.  An output stored from a window
    of a scratch tile (``OutputSpec.stored_from``) has no slot: the kernel
    does not write it, and its store reads that window.  Each buffer's slot
    count is its spec's ``num_slots``, which ``build_kernel`` copies from
    the kernel's placement.

    ``lag`` is how many steps a tile's store trails its compute.  At ``lag ==
    0`` each step loads, computes and stores its own tile.  At ``lag == 1``
    step ``i`` issues tile ``i``'s compute and then stores tile ``i - 1``, so
    two dispatches overlap; the inputs prefetch one slot less to leave room
    for the dispatch still in flight, and an epilogue stores the last tile.

    ``window_loads`` issues each step's copies of kernel inputs straight
    into windows of buffers (``Pass.loads``): ``{position: loader}``, each
    loader taking the kernel's operands in DRAM, then its arguments, and
    running ahead of the step's
    tile load of input ``position`` (in load order), or behind every tile
    load for a position past the last (``window_load_positions``).
    ``loads`` issues an input's tile copy in place of the DMA
    (``KernelExtension.loads``), by the input buffer's name, and ``stores``
    an output's tile store (``KernelExtension.stores``), by the output
    buffer's name.
    Every compute op is emitted inline and every copy bare; the sync pass
    dispatches the ops and derives every wait.

    This class owns orchestration only — buffer allocation, the FX
    ``while_loop`` construction, the compute-kernel invocation, and global grid
    traversal (the per-step delinearized indices).  Each operand's per-reference
    state machine lives in a ``_BufferedRef``; ``forward`` drives them in phase
    order, threading each operand's DRAM buffer in per call (Pallas style).
    """

    def __init__(
        self,
        kernel: Callable,
        grid: Tuple[int, ...],
        in_specs: List[Optional[InputSpec]],
        out_specs: List[OutputSpec],
        scratch_specs: Sequence[ScratchSpec] = (),
        lag: int = 0,
        window_loads: Optional[dict] = None,
        loads: Optional[dict] = None,
        stores: Optional[dict] = None,
    ):
        super().__init__()
        if lag not in (0, 1):
            raise ValueError("lag must be 0 or 1")
        unslotted = [
            spec.name
            for entry in in_specs
            for spec in _input_pieces(entry)
            if spec.num_slots is None
        ] + [
            spec.name
            for spec in out_specs
            if spec.stored_from is None and spec.num_slots is None
        ]
        if unslotted:
            raise ValueError(f"buffers with no slot count: {unslotted}")
        self.kernel = kernel
        self.window_loads = window_loads or {}
        self.loads = loads or {}
        self.stores = stores or {}
        self.grid = grid
        self.in_specs = in_specs
        self.out_specs = out_specs
        # Persistent, unbuffered, non-DMA SRAM refs (e.g. a reduction
        # accumulator); appended after the input/output refs in the kernel call.
        self.scratch_specs = tuple(scratch_specs)
        self.lag = lag
        self.ndim = len(self.grid)
        self.num_steps = math.prod(self.grid)
        # The position of the first output stored from a window of each
        # scratch tile, by the tile's name.
        self.stored_from_scratch = {}
        for position, spec in enumerate(out_specs):
            if spec.stored_from is not None and shared_output(spec) is None:
                name = spec.stored_from.spec.name
                self.stored_from_scratch.setdefault(name, position)

    def _scratch_counts(self):
        """Each scratch tile's slot count."""
        return [spec.num_slots for spec in self.scratch_specs]

    def _slot_count_of(self, name):
        """The slot count of scratch tile ``name``; 1 for a name no scratch
        tile of the loop's has."""
        return next(
            (s.num_slots for s in self.scratch_specs if s.name == name), 1
        )

    def _scratch_slot(self, spec, buf, count, step, store_counts):
        """The slot of scratch ``buf`` (``count`` slots) this step's passes
        use.  A tile whose slot moves (``scratch_slot_moves``) takes that
        of the result stored from a window of it, whose store reads the
        slots in turn (``_source_tile``); else that of the block its
        ``index_map`` names at ``step``, the block ordinal advancing when
        the block changes, as an input's or an output's slot does, or with
        no ``index_map`` the output tile's.  Otherwise a tile with an
        ``index_map`` stays in its first slot, and one without is handed
        whole: every slot."""
        if count == 1:
            return buf
        if not scratch_slot_moves(spec, self.grid, self.lag):
            return buf if spec.index_map is None else get_slot(buf, 0)
        position = self.stored_from_scratch.get(spec.name)
        if position is not None:
            return get_slot(buf, store_counts[position] % count)
        if spec.index_map is None:
            return get_slot(buf, store_counts[0] % count)
        period = scratch_steps_per_block(spec, self.grid)
        return get_slot(buf, (step // period) % count)

    def _step_ctx(self, step, distinct_counts):
        """The per-step index context: delinearized ``cur`` / ``next`` /
        ``prev`` / ``last`` plus one prefetch window per distinct buffer count.
        An operand of depth ``count`` reads slot ``step % count`` and prefetches
        ``d`` blocks ahead (``prev_edge`` is the block one before the window
        edge).  ``d`` is ``count - 1 - lag``: a lagged kernel consumes a tile
        a step later, so it prefetches one fewer block to keep slot reuse
        WAR-safe.  ``d`` therefore matches each input ref's ``self.D``.
        """
        cur = voyager.delinearize_index(step, self.grid)
        nxt = voyager.delinearize_index(step + 1, self.grid)
        prev = voyager.delinearize_index(step - 1, self.grid)
        last = step + 1 >= self.num_steps
        windows = {}
        for count in distinct_counts:
            d = max(0, count - 1 - self.lag)
            cur_slot = _slot_of(step, count)
            fetch_step = step + d
            has_fetch = fetch_step < self.num_steps
            first = None
            if d == 0:
                first = step == 0
                fetch_idx = cur
                prev_edge = prev
            elif d == 1:
                fetch_idx, prev_edge = nxt, cur
            else:
                fetch_idx = voyager.delinearize_index(fetch_step, self.grid)
                prev_edge = voyager.delinearize_index(fetch_step - 1, self.grid)
            windows[count] = _Window(
                cur_slot, fetch_idx, prev_edge, has_fetch, first
            )
        return _StepCtx(step, cur, nxt, prev, last, windows)

    def _allocate(self, inputs):
        """Build the shared per-``forward`` allocation: DRAM output buffers, the
        tiled ``(input, spec)`` pairs, each input/output operand's buffer count,
        and one pipelined ``_BufferedRef`` scheduler per operand, plus scratch
        SRAM.  Returns them as a tuple ``(out_bufs, tiled, in_counts,
        out_counts, in_refs, out_refs, scratch_bufs)``."""
        # One DRAM tensor per output; the pieces of one result share one,
        # each stored to its run of it (``_BufferedRef._store_tile``).  Each
        # records the dtype its elements are stored in (``_stamp_pass_meta``).
        results, out_bufs, pieced = [], [], {}
        for s in self.out_specs:
            stored = fx_traceback.annotate({_STORED_DTYPE: s.logical_dtype})
            if s.offsets is None:
                with stored:
                    out_bufs.append(voyager.alloc(s.shape, s.dtype))
                results.append(out_bufs[-1])
                continue
            if s.result not in pieced:
                with stored:
                    pieced[s.result] = voyager.alloc(s.whole, s.dtype)
                results.append(pieced[s.result])
            out_bufs.append(pieced[s.result])
        # Each tiled input with its spec; a piece of an input is loaded
        # from its run of it (``_BufferedRef._load_tile``).
        tiled = [
            (inp, s)
            for inp, entry in zip(inputs, self.in_specs)
            for s in _input_pieces(entry)
        ]
        in_counts = [s.num_slots for _, s in tiled]
        # An output stored from a window of a scratch tile has no slots; one
        # stored from another output's tile has that output's.
        names = [s.name for s in self.out_specs]

        def holder(s):
            return names.index(shared_output(s).name)

        out_counts = [
            (
                self._source_slots(s)
                if s.stored_from is not None and shared_output(s) is None
                else s.num_slots
            )
            for s in self.out_specs
        ]
        out_counts = [
            out_counts[holder(s)] if shared_output(s) is not None else count
            for s, count in zip(self.out_specs, out_counts)
        ]
        # One SRAM slot alloc per operand, inputs then outputs.
        in_slots = [
            voyager.alloc(s.tile_sizes, inp.dtype, _SRAM, num_slots=c)
            for (inp, s), c in zip(tiled, in_counts)
        ]
        out_slots = [
            (
                None
                if s.stored_from is not None
                else voyager.alloc(s.tile_sizes, s.dtype, _SRAM, num_slots=c)
            )
            for s, c in zip(self.out_specs, out_counts)
        ]
        out_slots = [
            out_slots[holder(s)] if shared_output(s) is not None else slots
            for s, slots in zip(self.out_specs, out_slots)
        ]
        # Scratch tiles.  One of several slots allocates slotted like any
        # pipelined buffer; a plain one keeps the unslotted alloc.
        scratch_bufs = tuple(
            (
                voyager.alloc(s.shape, s.dtype, s.space, num_slots=count)
                if count > 1
                else voyager.alloc(s.shape, s.dtype, s.space)
            )
            for s, count in zip(self.scratch_specs, self._scratch_counts())
        )
        # What an extension's load copies through: scratch tiles it picks
        # by name.
        named_scratch = {
            s.name: buf for s, buf in zip(self.scratch_specs, scratch_bufs)
        }
        loads = []
        for _, s in tiled:
            load = self.loads.get(s.name)
            if load is not None:
                copy, buffers = load
                load = functools.partial(copy, buffers(named_scratch))
            loads.append(load)
        # Per-operand schedulers: each owns its SRAM window (slot).
        in_refs = [
            _BufferedRef(
                _BufferedRef._IN,
                s,
                self.grid,
                c,
                slots,
                self.lag,
                load=load,
            )
            for (inp, s), c, slots, load in zip(
                tiled, in_counts, in_slots, loads
            )
        ]
        out_refs = []
        for s, c, slots in zip(self.out_specs, out_counts, out_slots):
            source_slot = None
            if s.stored_from is not None and shared_output(s) is None:
                slots, source_slot = self._source_tile(s, named_scratch)
            store = self.stores.get(s.name)
            if store is not None:
                copy, buffers = store
                store = functools.partial(copy, buffers(named_scratch))
            out_refs.append(
                _BufferedRef(
                    _BufferedRef._OUT,
                    s,
                    self.grid,
                    c,
                    slots,
                    self.lag,
                    source_slot=source_slot,
                    store=store,
                )
            )
        return (
            results,
            out_bufs,
            tiled,
            in_counts,
            out_counts,
            in_refs,
            out_refs,
            scratch_bufs,
        )

    def _source_slots(self, spec):
        """How many slots of the scratch tile output ``spec`` is stored from
        a window of (``OutputSpec.stored_from``) does its store turn
        through?  All of them when the sweep moves the tile between them
        (``scratch_slot_moves``): the tile then takes the slot of the tile
        of the first result stored from it (``_scratch_slot``), so each
        store reads the slot its tile was computed in, as from an output's
        own slots.  Else 1.  The results stored from one tile are windows
        of it, so they finish their tiles on the same steps."""
        holder = spec.stored_from.spec
        count = self._slot_count_of(holder.name)
        if count == 1 or not scratch_slot_moves(holder, self.grid, self.lag):
            return 1
        return count

    def _source_tile(self, spec, named_scratch):
        """``(buffer, slot)`` of the scratch tile output ``spec`` is stored
        from a window of (``OutputSpec.stored_from``): the slot is ``None``
        for a buffer of one slot or one the store turns through
        (``_source_slots``), else the one the sweep keeps the tile in.

        Raises:
            NotImplementedError: The tile is no scratch tile of the loop's,
                or it has several slots the kernel picks among, which a
                store from it does not follow.
        """
        holder = spec.stored_from.spec
        if holder.name not in named_scratch:
            raise NotImplementedError(
                f"{spec.name} is stored from {holder.name}, which is no "
                "scratch tile the loop allocates"
            )
        buffer = named_scratch[holder.name]
        count = self._slot_count_of(holder.name)
        if count == 1 or self._source_slots(spec) > 1:
            return buffer, None
        if holder.index_map is None:
            raise NotImplementedError(
                f"{spec.name} is stored from {holder.name}, whose {count} "
                "slots the kernel is handed whole to pick from: a store "
                "from a slot the kernel picks is not built"
            )
        return buffer, 0

    def forward(self, *inputs):
        return self.sweep(self._allocate(inputs), inputs)

    def sweep(self, allocated, inputs):
        """The kernel's sweep over its grid on the buffers ``allocated``
        (``_allocate``'s) for ``inputs``: the prologue's loads, the rolled
        ``while_loop`` over the steps and the epilogue's stores; returns
        the results.  A wrapper running the sweep inside a loop of its own
        allocates once and sweeps on every trip."""
        (
            results,
            out_bufs,
            tiled,
            in_counts,
            out_counts,
            in_refs,
            out_refs,
            scratch_bufs,
        ) = allocated
        num_outputs = len(out_refs)
        slotted_out_counts = [
            count
            for count, spec in zip(out_counts, self.out_specs)
            if spec.stored_from is None
        ]
        distinct_counts = list(dict.fromkeys(in_counts + slotted_out_counts))

        # Prologue: prime the first ``D`` logical positions per input,
        # deduplicating reused blocks.  Its copy count seeds a guarded
        # input's producer cursor.
        init_copy_in = []
        for i, (inp, spec) in enumerate(tiled):
            ref = in_refs[i]
            c = ref.prime_prologue(inp)
            if ref._follows_cursor():
                init_copy_in.append(c)

        def cond_fn(step, load_counts, wait_counts, store_counts):
            return step < self.num_steps

        def body_fn(step, load_counts, wait_counts, store_counts):
            ctx = self._step_ctx(step, distinct_counts)

            def step_slots():
                """This step's ``(input slots, output slots, kernel
                arguments)``."""
                # READ-IN: each input's slot for this step.  ``None``-spec
                # operands pass through in kernel order.
                in_slots, i, g = [], 0, 0
                for inp, entry in zip(inputs, self.in_specs):
                    if entry is None:
                        in_slots.append(inp)
                        continue
                    for _ in _input_pieces(entry):
                        ref = in_refs[i]
                        if not ref._follows_cursor():
                            in_slots.append(ref.read_slot(ctx, None))
                        else:
                            in_slots.append(ref.read_slot(ctx, wait_counts[g]))
                            g += 1
                        i += 1

                # WRITE-OUT: each output's slot for this tile.
                out_slots = [
                    out_refs[i].write_slot(store_counts[i])
                    for i in range(num_outputs)
                ]

                # A multi-slot scratch moves to its next slot as its spec
                # says (``ScratchSpec.index_map``): when its block changes,
                # as an input does, or in a lagged kernel with the output
                # tile's ordinal, like the out slots; otherwise the kernel
                # is handed every slot and picks the one each of its ops
                # uses.
                scratch_slots = [
                    self._scratch_slot(spec, buf, count, step, store_counts)
                    for spec, buf, count in zip(
                        self.scratch_specs,
                        scratch_bufs,
                        self._scratch_counts(),
                    )
                ]

                # An output stored from a window of a scratch tile is
                # written by no pass.  Scratch refs follow the input/output
                # args (Pallas's *index, *inputs, *outputs, *scratch
                # convention).
                written_slots = [
                    slot
                    for slot, spec in zip(out_slots, self.out_specs)
                    if spec.stored_from is None
                ]
                arguments = (*in_slots, *written_slots, *scratch_slots)
                return out_slots, arguments

            # The window loads copy into this step's slots, so a kernel
            # with any picks its slots ahead of the copy-in.
            slots = step_slots() if self.window_loads else None

            # 1. COPY-IN: prefetch each input, advancing a guarded input's
            #    producer cursor (in ``tiled`` order), each window load at
            #    its place among them.
            next_load_counts = []
            g = 0
            for i, (inp, _) in enumerate(tiled):
                if i in self.window_loads:
                    self.window_loads[i](ctx.cur, inputs, *slots[1])
                ref = in_refs[i]
                if ref._follows_cursor():
                    next_load_counts.append(
                        ref.copy_in(ctx, inp, load_counts[g])
                    )
                    g += 1
                else:
                    ref.copy_in(ctx, inp, None)
            if len(tiled) in self.window_loads:
                self.window_loads[len(tiled)](ctx.cur, inputs, *slots[1])

            # 2. This step's slots (READ-IN, WRITE-OUT, scratch).
            out_slots, arguments = slots or step_slots()

            # 3. KERNEL (mutate-style: writes the output slots).
            self.kernel(ctx.cur, *arguments)

            # 4. STORE: this step's completed tile (``lag == 0``), or the
            #    tile that finished on the previous step (``lag == 1``);
            #    advance the store counter.
            next_store_counts = []
            for i in range(num_outputs):
                ref = out_refs[i]
                if self.lag:
                    count = ref.store_lagged(ctx, out_bufs[i], store_counts[i])
                else:
                    count = ref.copy_out(
                        ctx, out_bufs[i], store_counts[i], out_slots[i]
                    )
                next_store_counts.append(count)

            # 5. Consumer advance (guarded inputs), in ``tiled`` order.
            next_wait_counts, g = [], 0
            for in_ref in in_refs:
                if not in_ref._follows_cursor():
                    continue
                next_wait_counts.append(
                    in_ref.advance_consumer(ctx, wait_counts[g])
                )
                g += 1

            return (
                step + 1,
                tuple(next_load_counts),
                tuple(next_wait_counts),
                tuple(next_store_counts),
            )

        init = (
            0,
            # producer cursors, one per guarded input (prologue copy count)
            tuple(init_copy_in),
            # consumer cursors, one per guarded input (start at block 0)
            (0,) * len(init_copy_in),
            # store counters
            (0,) * num_outputs,
        )
        final = while_loop(cond_fn, body_fn, init)
        # The epilogue reads the steps run and the store counters from what
        # the loop returns.
        steps, final_store_counts = final[0], final[3]

        # Epilogue.  A lagged kernel still has to store the last step's
        # tile (the last step always completes one), unless the output's
        # guards (``OutputSpec.guards``) leave that step out.
        if self.lag and self.num_steps >= 1 and num_outputs:
            coord = voyager.delinearize_index(steps - 1, self.grid)
            last = out_refs[0]._unravel(self.num_steps - 1)
            for i in range(num_outputs):
                ref = out_refs[i]
                if _guard_holds(ref.guards, self.grid, last) is False:
                    continue
                slot = _slot_of(final_store_counts[i] - 1, ref.num_slots)
                ref._store_tile(ref._stored_tile(slot), out_bufs[i], coord)

        return results[0] if len(results) == 1 else tuple(results)


def stamp_bank_groups(gm, bank_groups):
    """Order-zip the gm's SRAM slot allocs with ``bank_groups`` (one
    ``(group, position)`` entry per alloc, ``None`` = loose) and stamp
    ``meta["bank_group"]`` and ``meta["bank_group_position"]`` on each
    grouped one for the memory planner, which lays a group's members out
    in position order."""
    allocs = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function"
        and n.target is voyager.alloc.default
        and len(n.args) > 2
        and n.args[2] == _SRAM
    ]
    if len(allocs) != len(bank_groups):
        raise RuntimeError(
            f"{len(allocs)} SRAM allocs vs {len(bank_groups)} bank-group "
            "entries: the allocation order no longer matches"
        )
    for alloc, entry in zip(allocs, bank_groups):
        if entry is not None:
            group, position = entry
            alloc.meta["bank_group"] = group
            alloc.meta["bank_group_position"] = position


def _regroup_strided_values(gm):
    """Turns the views of a nest into reshapes, which take a strided tensor
    too."""
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if node.target is torch.ops.aten.view.default:
                node.target = torch.ops.aten.reshape.default
        module.recompile()


def build_pipelined_buffers(
    kernel: Callable,
    grid: Tuple[int, ...],
    in_specs: List[Optional[InputSpec]],
    out_specs: List[OutputSpec],
    inputs: Tuple[torch.Tensor, ...],
    *,
    scratch_specs: Sequence[ScratchSpec] = (),
    lag: int = 0,
    kwargs: Optional[dict] = None,
    wrapper: Optional[Callable] = None,
    bank_groups: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
    window_loads: Optional[dict] = None,
    loads: Optional[dict] = None,
    stores: Optional[dict] = None,
) -> torch.fx.GraphModule:
    """Build the bufferized FX graph (a single rolled ``while_loop`` over
    ``voyager.*`` primitives) for ``kernel`` over ``grid``, its stores
    ``lag`` steps behind its compute, its ``window_loads`` among each
    step's tile loads, its inputs' own ``loads`` and its outputs' own
    ``stores`` (``PipelinedKernel``), and stamp its scratchpad
    allocs with ``bank_groups`` (``stamp_bank_groups``).
    """
    pattern = PipelinedKernel(
        kernel,
        grid,
        in_specs,
        out_specs,
        scratch_specs=scratch_specs,
        lag=lag,
        window_loads=window_loads,
        loads=loads,
        stores=stores,
    )
    num_steps = pattern.num_steps
    if wrapper is not None:
        pattern = wrapper(pattern)
    # DRAM holds every input dense, also one that is a strided view here.
    dense = tuple(
        value.contiguous() if isinstance(value, torch.Tensor) else value
        for value in inputs
    )
    with _lenient_verifier():
        gm = export_model(pattern, dense, kwargs=kwargs)
    gm = _finalize_exported_gm(gm)
    if any(value is not given for value, given in zip(dense, inputs)):
        _regroup_strided_values(gm)
    if bank_groups is not None:
        stamp_bank_groups(gm, bank_groups)
    _tag_loop_extents(gm, [[(0, num_steps, 1)]])
    # Stamp a concrete-offset ``.value`` on every node (incl. loop / cond
    # bodies) so the tail re-fusion's ShapeProp never sees export's symbolic
    # ``step % num_slots`` tile offset.
    with oracle_disabled():
        ShapeProp(gm, recurse=True).propagate(*nest_operands(gm, inputs))
    return gm


# ---------------------------------------------------------------------------
# Kernel builders
#
# Each takes a kernel -- a bare compute op or a merged group -- that grouping
# stamped with its ``TileResult`` and returns the bufferized ``GraphModule``
# that replaces it: one rolled ``while_loop`` whose body runs the kernel's
# pass list.  The passes, the grid, the buffers and their slots are the
# stamped result's.
# ---------------------------------------------------------------------------


# What the trace records on every node an op of a pass makes
# (``node.meta["custom"]``): which pass of the kernel's list ran it, and the
# dtype its result is stored in, ``None`` for the dtype it computes in.
_PASS_INDEX = "pass_index"
_PASS_OP = "pass_op"
_STORED_DTYPE = "stored_dtype"
# Stamped while a nest is built on every node an op of a pass traced to,
# and on the module the ops of one pass are outlined into: the ``Pass``, from
# which the nest's dispatches are stamped (``DISPATCH_META``).  It does not
# outlive the build.
_PASS_META = "pass"
# Stamped on each scratchpad alloc whose spec names the dtype its elements
# are stored in: that dtype, which no copy into the buffer may change
# (``propagate_logical_dtypes``).
SPEC_DTYPE_META = "spec_dtype"
# Stamped on each scratchpad alloc: the name its pass list gives the buffer,
# by which a backend's builder states what it decided of the buffer.
BUFFER_META = "buffer"


def pass_op_record(index, name, dtype):
    """What the trace records on every node made for one op of a pass
    (``torch.fx.traceback.annotate``).

    Args:
        index: The pass's position in its kernel's list.
        name: The op's name in the pass's graph.
        dtype: The dtype the traced node's result is stored in
            (``meta["dtype"]`` of the pass's op), one per result for a
            multi-output op; ``None`` for the dtype it computes in.
    """
    if isinstance(dtype, list):
        dtype = tuple(dtype)
    return {_PASS_INDEX: index, _PASS_OP: name, _STORED_DTYPE: dtype}


def pass_steps(graph, index, computed=()):
    """Pass graph ``graph`` as plain steps the kernel function replays under
    tracing, which may read no FX node: one ``(target, args, kwargs,
    annotation)`` per op, each argument ``("value", position)`` for the
    result of an earlier step or placeholder, ``("list", [...])`` for a
    list of arguments, else ``("constant", value)``; then the positions of
    the results.

    Args:
        graph: The ``Pass.graph``.
        index: The pass's position in its kernel's list, recorded on every
            node its ops trace to.
        computed: The names of the placeholders standing for a value an op
            of the pass computes outside ``graph`` (a backend's matmul
            whose product the graph's ops ride), which the pass may write
            through views alone.

    Raises:
        RuntimeError: The pass writes a value none of its ops computes, a
            bug of the backend's planner.
    """
    position = {}

    def template(argument):
        if isinstance(argument, torch.fx.Node):
            return ("value", position[argument])
        if isinstance(argument, (list, tuple)):
            return ("list", [template(a) for a in argument])
        return ("constant", argument)

    steps = []
    results = None
    for node in graph.nodes:
        if node.op == "placeholder":
            position[node] = len(position)
        elif node.op == "call_function":
            position[node] = len(position)
            record = pass_op_record(index, node.name, node.meta.get("dtype"))
            steps.append(
                (
                    node.target,
                    [template(a) for a in node.args],
                    {k: template(v) for k, v in node.kwargs.items()},
                    record,
                )
            )
        elif node.op == "output":
            results = template(node.args[0])
            returned = node.args[0]
            for item in (
                returned if isinstance(returned, (list, tuple)) else [returned]
            ):
                source = item
                while source.op == "call_function" and is_nop(source):
                    source = source.args[0]
                if source.op == "placeholder" and source.name not in computed:
                    # The planner gives no pass to a value no op computes.
                    raise RuntimeError(
                        f"pass {index} writes {item.name}, which no op of "
                        "it computes"
                    )
    return steps, results


def _fill(template, values):
    """A step's argument ``template`` with each ``("value", position)``
    replaced by the tile or result at that position."""
    kind, payload = template
    if kind == "value":
        return values[payload]
    if kind == "list":
        return [_fill(item, values) for item in payload]
    return payload


def run_steps(steps, results, operands):
    """Replay a pass's steps (``pass_steps``) on ``operands``, each op
    traced under its annotation, and return the pass's results.  A view is
    replayed as the reshape it is: a view merging a dim a tile repeats (an
    expand's zero stride) with another has no strides to alias."""
    values = list(operands)
    for target, arguments, keywords, annotation in steps:
        if target is torch.ops.aten.view.default:
            target = torch.ops.aten.reshape.default
        with fx_traceback.annotate(annotation):
            values.append(
                target(
                    *[_fill(a, values) for a in arguments],
                    **{k: _fill(v, values) for k, v in keywords.items()},
                )
            )
    return _fill(results, values)


def _stamp_pass_meta(gm, passes, grid):
    """Turn what the trace recorded on the nest's nodes into their meta,
    keeping in ``meta["custom"]`` any key the trace recorded beside its own
    (a backend's instruction record):
    ``meta[_PASS_META]``, the ``Pass`` that ran the op, and
    ``meta["dtype"]``, the dtype the op's result is stored in, read from
    the kernel op it was built from.  A ``getitem`` takes its element of a
    multi-output op's dtypes.  A DRAM result buffer records no pass, only
    the dtype its elements are stored in (``PipelinedKernel._allocate``).

    Raises:
        ValueError: An op of a pass that runs on some grid step left no
            node carrying its record, so the dtype its result is stored in
            would be lost.
    """
    found = set()
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if node.op != "call_function":
                continue
            # A backend's own keys (an instruction record) stay for its
            # emitter; this pass's are taken off.
            custom = node.meta.pop("custom", None) or {}
            record = {
                key: custom.pop(key)
                for key in (_PASS_INDEX, _PASS_OP, _STORED_DTYPE)
                if key in custom
            }
            if custom:
                node.meta["custom"] = custom
            if _PASS_INDEX not in record:
                if record.get(_STORED_DTYPE) is not None:
                    node.meta["dtype"] = record[_STORED_DTYPE]
                continue
            kernel_pass = passes[record[_PASS_INDEX]]
            node.meta[_PASS_META] = kernel_pass
            found.add((record[_PASS_INDEX], record[_PASS_OP]))
            dtype = record[_STORED_DTYPE]
            if node.target is operator.getitem and isinstance(dtype, tuple):
                dtype = dtype[node.args[1]]
            if dtype is not None:
                node.meta["dtype"] = dtype
    for index, kernel_pass in enumerate(passes):
        if not _runs_on_some_step(kernel_pass.guards, grid):
            continue
        for node in kernel_pass.graph.nodes:
            if node.op != "call_function" or node.target is operator.getitem:
                continue
            # A view or a broadcast stores nothing: a builder may read its
            # input through it without tracing it (a transpose of a
            # repeated head).
            if is_nop(node) or node.target is torch.ops.aten.expand.default:
                continue
            if (index, node.name) not in found:
                raise ValueError(
                    f"pass {index}: {node.name} ({node.target}) left no "
                    "node in the built nest that records the kernel op it "
                    "came from, so the dtype its result is stored in is "
                    "unknown"
                )


def _runs_on_some_step(guards, grid):
    """Does a pass with ``guards`` run on any step of ``grid``?  Each
    combination of the indices of the dims the guards name is tried, the
    other dims held at 0, which the guards do not read."""
    named = sorted(
        {
            d
            for dim, _, _ in guards
            for d in (dim if isinstance(dim, tuple) else (dim,))
        }
    )
    grid_index = [0] * len(grid)
    for indices in itertools.product(*(range(grid[d]) for d in named)):
        for d, index in zip(named, indices):
            grid_index[d] = index
        if _guard_holds(guards, grid, grid_index):
            return True
    return False


def _guard_holds(guards, grid, grid_index):
    """Whether a pass's ``guards`` hold on ``grid_index``: a Python bool
    when the grid decides it, else the traced predicate, the AND of each
    guard's ``cond_fn(index, value)``."""
    holds = True
    for dim, value, cond_fn in guards:
        if isinstance(dim, tuple):
            # The flattened index over the dims, row-major.
            index, extent = 0, 1
            for d in reversed(dim):
                index = index + grid_index[d] * extent
                extent *= grid[d]
        else:
            index, extent = grid_index[dim], grid[dim]
        # Over a single step the index is the constant 0, so the guard is
        # decided here rather than traced.
        term = cond_fn(0 if extent == 1 else index, value)
        if term is False:
            return False
        if term is not True:
            holds = term if holds is True else (holds & term)
    return holds


def _tile_of(entry, tiles, grid_index):
    """The tile a pass's spec entry names: the kernel input passed whole,
    the buffer's slot, or the window of it at ``grid_index``."""
    if isinstance(entry, int):
        return tiles[entry]
    if not isinstance(entry, Window):
        return tiles[entry.name]
    offsets = [
        (
            offset
            if isinstance(offset, int)
            else grid_index[offset[0]] * offset[1]
        )
        for offset in entry.offsets
    ]
    steps = list(entry.steps or (1,) * len(entry.sizes))
    slot = tiles[entry.spec.name]
    return voyager.subview(slot, offsets, list(entry.sizes), steps, [])


@dataclass
class KernelExtension:
    """What an op-specific builder adds to the shared loop: the sparse
    gather ahead of a step's passes, the packed CSR store behind them, a
    backend's own instructions for one pass.

    Attributes:
        buffers: The scratchpad buffers of the kernel's pass list that the
            extension allocates itself, from their declared specs, and
            that no op of a pass is handed.
        wrapper: ``PipelinedKernel -> Module``: the module that allocates
            ``buffers`` around the loop; ``None`` without any.
        before: ``(grid_index, tiles) -> None``, run ahead of a step's
            passes; it may add the tiles its own buffers hold to
            ``tiles``, by name.  ``None`` for none.
        after: ``(grid_index, tiles) -> None``, run behind a step's
            passes.  ``None`` for none.
        loads: ``{input buffer name: (load, buffers)}``: how the backend
            copies that input's tile in place of ``voyager.async_load``.
            ``buffers`` is called once before the loop with the kernel's
            scratch tiles by name and returns what ``load`` copies
            through; ``load`` is called with that, the slot, then
            ``async_load``'s arguments.
        stores: ``{output buffer name: (store, buffers)}``: how the backend
            copies that output's tile out in place of
            ``voyager.async_store``, ``buffers`` as for ``loads``; ``store``
            is called with that, then ``async_store``'s source, destination,
            offsets and ``permutation``.
        runs: ``{pass index: (grid_index, tiles) -> None}``: how the
            backend writes that pass as its hardware runs it, in place of
            one op per node of the pass's graph.  Each op it traces carries
            the record of the pass op it stands for (``pass_op_record``).
    """

    buffers: tuple = ()
    wrapper: Optional[Callable] = None
    before: Optional[Callable] = None
    after: Optional[Callable] = None
    loads: dict = field(default_factory=dict)
    stores: dict = field(default_factory=dict)
    runs: dict = field(default_factory=dict)


def _kernel_function(
    passes,
    grid,
    in_specs,
    out_specs,
    scratch_specs,
    input_names,
    extension=None,
):
    """The two functions ``PipelinedKernel`` calls each grid step.

    The kernel function runs every pass of ``passes`` whose guards hold,
    in order: its graph on the tiles its ``in_specs`` name, each result
    inserted into the tile its ``out_specs`` name.  A window loader copies
    the kernel inputs some of those passes carry into their windows of
    their buffers (``Pass.loads``), from the input in DRAM whether or not
    a pass also reads it as a tile; it takes the kernel's operands, then
    the kernel function's arguments.

    Args:
        passes: The kernel's ``Pass`` tuple.
        grid: The grid.
        in_specs: One entry per kernel input: its spec, the specs of the
            pieces it is loaded in, or ``None`` for an input passed whole.
        out_specs: The output specs, in the order their slots arrive.
        scratch_specs: The scratch specs, in the order theirs arrive.
        input_names: Each kernel input's name, in input order: what an
            ``InputSpec`` of ``Pass.loads`` names its input by.
        extension: An op-specific builder's ``KernelExtension``, or
            ``None``.

    Returns:
        ``(kernel, window_loads)``; ``window_loads`` maps each place among
        a step's tile loads (``window_load_positions``) to the loader of
        the passes whose window loads go there.
    """
    own = {spec.name for spec in extension.buffers} if extension else set()
    replays = [pass_steps(p.graph, index) for index, p in enumerate(passes)]
    # The slots arrive one per whole input and per piece of a tiled one.
    names, position_of = [], {}
    for position, entry in enumerate(in_specs):
        position_of[position] = len(names)
        names += [spec.name for spec in _input_pieces(entry)] or [None]
    names += [spec.name for spec in out_specs]
    names += [spec.name for spec in scratch_specs]

    custom = extension.runs if extension is not None else {}

    # Each input loaded into a window -> its position, where the kernel
    # is handed the input in DRAM.
    loaded_at = {}
    for _, spec, _ in window_loaded_inputs(passes):
        loaded_at[spec.name] = input_names.index(spec.source or spec.name)

    def load(spec, window, inputs, tiles, grid_index):
        """Copy the tile of the kernel input ``spec`` names at
        ``grid_index`` into ``window``, from the input in DRAM (``inputs``,
        the kernel's operands), through the moves its load does
        (``_load_block``)."""
        _load_block(
            voyager.async_load,
            inputs[loaded_at[spec.name]],
            _tile_of(window, tiles, grid_index),
            spec,
            grid,
            grid_index,
        )

    def run(index, kernel_pass, replay, tiles, grid_index):
        if index in custom:
            custom[index](grid_index, tiles)
            return
        operands = [
            _tile_of(entry, tiles, grid_index) for entry in kernel_pass.in_specs
        ]
        regions = {
            key: tiles[spec.name]
            for key, spec in kernel_pass.scratch
            if spec.name not in own
        }
        steps, returned = replay
        results = with_scratch(
            lambda *tiles: run_steps(steps, returned, tiles),
            operands,
            regions,
        )
        if not isinstance(results, (tuple, list)):
            results = (results,)
        for value, entry in zip(results, kernel_pass.out_specs):
            tile = _tile_of(entry, tiles, grid_index)
            if tuple(value.shape) != tuple(tile.shape):
                # A pass computing its result with the tile's dims folded
                # (a backend's fetch walk) writes the tile viewed so.
                tile = tile.view(value.shape)
            voyager.insert(value, tile)

    def named(slots):
        """``slots``, the kernel function's arguments: a kernel input by
        its position, a buffer by its name."""
        tiles = {
            position: slots[index] for position, index in position_of.items()
        }
        for name, slot in zip(names, slots):
            if name is not None:
                tiles[name] = slot
        return tiles

    def on_steps_of(guards, grid_index, action):
        """Run ``action`` when ``guards`` hold at ``grid_index``."""
        holds = _guard_holds(guards, grid, grid_index)
        if holds is True:
            action()
        elif holds is not False:
            effect_cond(holds, action)

    def load_windows(carriers, grid_index, inputs, *slots):
        """Issue the window loads of the passes ``carriers`` on the steps
        they run on (``window_load_guards``) at ``grid_index``, from
        ``inputs``, the kernel's operands in DRAM."""
        tiles = named(slots)
        for kernel_pass in carriers:
            for spec, window in kernel_pass.loads:
                on_steps_of(
                    window_load_guards(kernel_pass, spec),
                    grid_index,
                    functools.partial(
                        load, spec, window, inputs, tiles, grid_index
                    ),
                )

    tiled = [spec.name for entry in in_specs for spec in _input_pieces(entry)]
    carriers_at = {}
    for index, position in window_load_positions(passes, tiled).items():
        carriers_at.setdefault(position, []).append(passes[index])
    window_loads = {
        position: functools.partial(load_windows, carriers)
        for position, carriers in carriers_at.items()
    }

    def kernel(grid_index, *slots):
        tiles = named(slots)
        if extension is not None and extension.before is not None:
            extension.before(grid_index, tiles)
        for index, (kernel_pass, replay) in enumerate(zip(passes, replays)):
            on_steps_of(
                kernel_pass.guards,
                grid_index,
                functools.partial(
                    run, index, kernel_pass, replay, tiles, grid_index
                ),
            )
        if extension is not None and extension.after is not None:
            extension.after(grid_index, tiles)

    return kernel, window_loads


def bank_group_of(placement):
    """Each buffer's bank group and its position in the group's layout
    order, by name; empty when the placement groups nothing."""
    return {
        name: (index, position)
        for index, group in enumerate(placement.groups or ())
        for position, name in enumerate(group)
    }


def _stamp_scratchpad_allocs(gm, declared):
    """Stamp each of the nest's scratchpad allocs with the dtype its
    declared buffer's elements are stored in, after checking that they are
    exactly the kernel's declared buffers, in allocation order, by shape
    and dtype: a buffer the pass list does not name would escape the fit.

    Each alloc gets its buffer's name (``BUFFER_META``).  An alloc whose
    spec has a stored dtype gets it (``meta["dtype"]`` and
    ``SPEC_DTYPE_META``), so every view of the buffer has that dtype whether
    the nest takes the view before or after its first write; a copy of
    another dtype into it raises (``propagate_logical_dtypes``).

    Raises:
        ValueError: The allocs are not the declared buffers.
    """
    allocs = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function"
        and n.target is voyager.alloc.default
        and len(n.args) > 2
        and n.args[2] == _SRAM
    ]
    found = [(tuple(n.args[0]), n.args[1]) for n in allocs]
    wanted = [(tuple(spec.tile_sizes), spec.dtype) for spec in declared]
    if found != wanted:
        names = [spec.name for spec in declared]
        raise ValueError(
            f"the nest allocates scratchpad buffers {found}, but its pass "
            f"list declares {list(zip(names, wanted))}"
        )
    for alloc, spec in zip(allocs, declared):
        alloc.meta[BUFFER_META] = spec.name
        if spec.logical_dtype is not None:
            alloc.meta["dtype"] = spec.logical_dtype
            alloc.meta[SPEC_DTYPE_META] = spec.logical_dtype


def build_kernel(node, ctx, extension=None):
    """The bufferized nest of kernel ``node``, built from the pass list
    grouping stamped on it (``meta["tile_result"]``) over the grid stamped
    beside it.

    The buffers are the list's (``kernel_buffers``): each input tile is
    loaded from the kernel input its spec is named after, each output tile
    stored to its result, and each scratch tile allocated once, all at the
    slot counts and in the bank groups of the result's placement.  A
    result stored from a window of a scratch tile
    (``window_stored_outputs``) is stored from that window.

    Args:
        node: The kernel.
        ctx: The build settings.
        extension: An op-specific builder's ``KernelExtension``: the
            buffers it allocates itself and the code it runs around each
            step's passes; ``None`` for a kernel that is its pass list.

    Raises:
        ValueError: The kernel has no stamped result, or the nest allocates
            a scratchpad buffer its list does not declare.
    """
    result = node.meta.get("tile_result")
    if result is None or not result.passes:
        raise ValueError(f"{node.name}: no pass list was stamped on it")
    passes, placement, grid = result.passes, result.placement, result.grid
    lag = kernel_store_lag(ctx.config, read_kernel(node).ops)
    buffers = kernel_buffers(passes)
    submodule = node.meta.get("submodule")
    if submodule is not None:
        placeholders = [
            n.name for n in submodule.graph.nodes if n.op == "placeholder"
        ]
    else:
        placeholders = [f"in{i}" for i in range(len(node.all_input_nodes))]
    # Each kernel input's tiles: one buffer named after it, or the pieces
    # it is loaded in, each naming it as its source.
    loads = {}
    for spec in buffers:
        if isinstance(spec, InputSpec):
            loads.setdefault(spec.source or spec.name, []).append(spec)
    in_specs = []
    for name in placeholders:
        pieces = loads.get(name, [])
        in_specs.append(
            tuple(pieces) if len(pieces) > 1 else (pieces or [None])[0]
        )
    stored = [spec for spec in buffers if isinstance(spec, OutputSpec)]
    out_specs = sorted(
        stored + list(window_stored_outputs(passes)),
        key=lambda spec: (spec.result, spec.offsets or ()),
    )
    own = list(extension.buffers) if extension is not None else []
    own_names = {spec.name for spec in own}
    scratch_specs = [
        spec
        for spec in buffers
        if isinstance(spec, ScratchSpec) and spec.name not in own_names
    ]
    inputs = tuple(n.value.clone() for n in kernel_inputs(node))
    written = [spec for spec in out_specs if spec.stored_from is None]
    declared_dma = [
        spec for entry in in_specs for spec in _input_pieces(entry)
    ] + written

    kernel, window_loads = _kernel_function(
        passes, grid, in_specs, written, scratch_specs, placeholders, extension
    )
    # The extension's module allocates its buffers ahead of the loop's.
    declared = own + declared_dma
    declared += [s for s in scratch_specs if s.space == _SRAM]
    group_of = bank_group_of(placement)

    def slotted(spec):
        """``spec`` with the slot count the placement gives its buffer."""
        return replace(spec, num_slots=placement.slots[spec.name])

    # The scheduler reads each buffer's slot count off its spec: copies of
    # the specs carry the placement's, the pass list's own stay unchanged.
    slotted_inputs = []
    for entry in in_specs:
        if isinstance(entry, tuple):
            entry = tuple(slotted(piece) for piece in entry)
        elif entry is not None:
            entry = slotted(entry)
        slotted_inputs.append(entry)
    # The trace keeps each op's annotation only while node meta is
    # preserved.
    with fx_traceback.preserve_node_meta():
        gm = build_pipelined_buffers(
            kernel,
            tuple(grid),
            slotted_inputs,
            [
                spec if spec.stored_from is not None else slotted(spec)
                for spec in out_specs
            ],
            inputs,
            scratch_specs=[slotted(spec) for spec in scratch_specs],
            lag=lag,
            bank_groups=[group_of.get(spec.name) for spec in declared],
            wrapper=extension.wrapper if extension is not None else None,
            window_loads=window_loads,
            loads=extension.loads if extension is not None else None,
            stores=extension.stores if extension is not None else None,
        )
    _stamp_pass_meta(gm, passes, grid)
    _stamp_scratchpad_allocs(gm, declared)
    outline_dps_ops(gm)
    _stamp_outlined_passes(gm)
    _stamp_dispatches(gm, result, ctx.unit_of)
    return gm


def _stamp_outlined_passes(gm) -> None:
    """Give each module the ops of one pass were outlined into the
    ``Pass`` its ops carry (``_PASS_META``).

    Raises:
        ValueError: A module's ops carry more than one pass.
    """
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        named = dict(module.named_modules())
        for node in module.graph.nodes:
            if node.op != "call_module":
                continue
            inner = named.get(node.target)
            if not isinstance(inner, torch.fx.GraphModule):
                continue
            stamped = {
                id(n.meta[_PASS_META]): n.meta[_PASS_META]
                for n in inner.graph.nodes
                if _PASS_META in n.meta
            }
            if len(stamped) > 1:
                raise ValueError(
                    f"{node.target}: the outliner put the ops of "
                    f"{len(stamped)} passes in one module"
                )
            if stamped:
                (node.meta[_PASS_META],) = stamped.values()


def _stamp_dispatches(gm, result, unit_of) -> None:
    """Stamp each dispatch of the nest just built (``dispatch_nodes``) with
    its ``DispatchStamp``, read off the pass it runs (``_PASS_META``, on a
    ``with_scratch`` region's ops) and the kernel's search ``result``: the
    pass's units and its price (``Cost.passes``), and on a dispatch running
    a GEMM the kernel's tiling; then drop every ``_PASS_META``, which no
    pass after bufferization reads.

    A dispatch the builder writes beside the passes (a backend's load
    through a transpose) takes its ops' units (``dispatch_units``) and no
    price; only a kernel whose search priced no pass may have one.

    Raises:
        ValueError: A dispatch runs no pass of the list of a kernel whose
            passes the search priced, or the search priced the kernel's
            passes but not the one it runs.
    """
    index_of = {id(p): i for i, p in enumerate(result.passes)}
    prices = dict(result.cost.passes) if result.cost is not None else {}
    slots = max(result.placement.slots.values(), default=1)
    # An op the planner computes in a pass on a unit is a dispatch of it:
    # the planner placed each pass by the dtype rules; a pass the CPU runs
    # records no units.
    dispatches = list(
        dispatch_nodes(
            gm,
            unit_of,
            lambda node: is_kernel_node(node)
            and bool(getattr(node.meta.get(_PASS_META), "units", ())),
        )
    )
    for node, owner in dispatches:
        kernel_pass = node.meta.get(_PASS_META)
        if node.target is _WITH_SCRATCH:
            region = subgraph_module(owner, node.args[0].target)
            kernel_pass = next(
                (
                    n.meta[_PASS_META]
                    for n in region.graph.nodes
                    if _PASS_META in n.meta
                ),
                None,
            )
        if id(kernel_pass) not in index_of:
            # A dispatch the builder writes beside the passes, such as a
            # load through a transpose: its ops' units, no price.
            if prices:
                raise ValueError(
                    f"{node.name}: a dispatch of the nest runs no pass of "
                    "its kernel's list, which the search priced"
                )
            units = dispatch_units(node, owner, unit_of)
            node.meta[DISPATCH_META] = DispatchStamp(units, None)
            continue
        index = index_of[id(kernel_pass)]
        if prices and index not in prices:
            raise ValueError(
                f"{node.name}: the search priced its kernel's passes but "
                f"not pass {index}, which it runs"
            )
        # A dispatch running the kernel's GEMM carries its tiling.
        tiling = ()
        if any(is_gemm_op(n) for n in kernel_pass.graph.nodes):
            tiling = (result.tiling, slots)
        node.meta[DISPATCH_META] = DispatchStamp(
            kernel_pass.units, prices.get(index), *tiling
        )
    for module in gm.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.nodes:
                node.meta.pop(_PASS_META, None)
