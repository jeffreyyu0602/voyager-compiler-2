"""
``voyager`` torch.library namespace: explicit bufferization / memory primitives.

These are intentionally distinct from ``quantized_ops`` so that compiler memory
semantics (logical storage objects, DMA tile loads/stores) are not confused
with model tensor semantics.  They are emitted by the bufferization lowering
pass and consumed by the loop-aware code generator.

Primitives
----------
``voyager.alloc(size, dtype)``       the one op that declares storage: a DRAM
                                     buffer or an on-chip tile.
``voyager.subview(src, o, s, st)``   strided window onto a buffer (a slot).
``voyager.insert(src, dst)``         destination-passing compute-result write.
``voyager.async_load(...)``          tile DMA from DRAM at element offsets, or
``voyager.async_store(...)``         to it.
``voyager.delinearize_index(...)``   linear loop counter -> multi-dim index.
``with_scratch(subgraph, ...)``      an op beside the on-chip regions its
                                     kernel keeps (a higher-order op).
"""

from contextlib import contextmanager
from typing import Optional, Tuple

import torch
from torch._higher_order_ops.base_hop import (
    BaseHOP,
    FunctionWithNoFreeVars,
)
from torch.library import Library, impl

from voyager_compiler.codegen.node_info import inverse_permutation
from voyager_compiler.codegen.tiling import MemoryLevel

# "DEF" creates/owns the namespace.  Keep a module-level handle alive.
voyager_lib = Library("voyager", "DEF")


# ---------------------------------------------------------------------------
# Software pipelining.
#
# ``alloc`` takes a ``num_slots`` count.  ``num_slots == 0`` is an
# unpipelined storage object: the tensor has exactly ``size``.  ``num_slots >=
# 1`` prepends a slot dimension (``[num_slots, *size]``), so ``size`` stays the
# payload of *one* slot and ``buf[slot]`` reads/writes a slot.  The distinction
# matters to the code generator: a slot dimension is not a tensor dimension —
# it is serialized as ``TensorBox.bank_count`` / ``bank_stride_bytes``, and the
# slot a step picks is the leading offset of the operand's window.  A
# single-slot buffer (``num_slots == 1``) still keeps its dimension, so
# ``buf[0]`` addresses it uniformly.
# ---------------------------------------------------------------------------
UNPIPELINED = 0


def _pipelined_size(size, num_slots: int):
    return list(size) if num_slots == UNPIPELINED else [num_slots] + list(size)


# ---------------------------------------------------------------------------
# voyager.alloc — logical storage object (output / staging buffer or on-chip
# tile).  ``space`` is a ``MemoryLevel`` (int): which level of the hierarchy it
# lives in — ``DRAM`` (default: output / staging) or ``SRAM`` (an on-chip
# scratchpad tile, e.g. a software-pipeline ping-pong slot the DMA fills).
# Eager allocation is space-agnostic (a plain tensor); the level is metadata
# the planner / codegen read.
# ---------------------------------------------------------------------------
# ``space`` default 3 == ``MemoryLevel.DRAM``.
voyager_lib.define(
    "alloc(SymInt[] size, ScalarType dtype, int space=3, int num_slots=0) "
    "-> Tensor"
)


@impl(voyager_lib, "alloc", "CompositeExplicitAutograd")
def alloc(
    size: Tuple[int, ...],
    dtype: torch.dtype,
    space: int = MemoryLevel.DRAM,
    num_slots: int = UNPIPELINED,
) -> torch.Tensor:
    size = _pipelined_size(size, num_slots)
    if dtype.is_floating_point:
        return torch.randn(size).to(dtype)
    return torch.zeros(size, dtype=dtype)


@torch.library.register_fake("voyager::alloc")
def _alloc_fake(
    size: Tuple[int, ...],
    dtype: torch.dtype,
    space: int = MemoryLevel.DRAM,
    num_slots: int = UNPIPELINED,
) -> torch.Tensor:
    return torch.empty(_pipelined_size(size, num_slots), dtype=dtype)


# ---------------------------------------------------------------------------
# voyager.subview — a strided window onto a buffer, after MLIR's memref.subview:
# ``offsets`` / ``sizes`` / ``strides`` all carry one entry per *source* dim.
# ``squeeze_dim`` names the windowed dims to drop from the result (each of size
# 1), which is how memref.subview reduces rank — a slot dim is not a tensor dim,
# so a slot pick drops it.  It names no storage of its own; the code generator
# folds it into the operand's ``TensorBoxRef``: the window that reference makes
# onto the buffer.
#
# It must return a genuine *view*: a slot is a write destination
# (``insert(src, slot)``), and the FX graph stays executable, so a copy
# would land the write in a throwaway tensor.  ``as_strided`` gives the view and
# keeps the result's shape static -- only its storage offset is dynamic, which
# is what lets the slot index (``step % num_slots``) stay a runtime value.
# ---------------------------------------------------------------------------
voyager_lib.define(
    "subview(Tensor(a) source, SymInt[] offsets, SymInt[] sizes, "
    "SymInt[] strides, int[] squeeze_dim=[]) -> Tensor(a)"
)


def _subview(
    source: torch.Tensor,
    offsets: Tuple[int, ...],
    sizes: Tuple[int, ...],
    strides: Tuple[int, ...],
    squeeze_dim: Tuple[int, ...] = (),
) -> torch.Tensor:
    window = [source.stride(d) * s for d, s in enumerate(strides)]
    offset = source.storage_offset() + sum(
        o * source.stride(d) for d, o in enumerate(offsets)
    )
    kept = [d for d in range(len(sizes)) if d not in squeeze_dim]
    return torch.as_strided(
        source,
        [sizes[d] for d in kept],
        [window[d] for d in kept],
        offset,
    )


impl(voyager_lib, "subview", "CompositeExplicitAutograd")(_subview)
torch.library.register_fake("voyager::subview")(_subview)
_SUBVIEW = torch.ops.voyager.subview.default


voyager_lib.define("insert(Tensor src, Tensor(a!) dst) -> ()")


@impl(voyager_lib, "insert", "CompositeExplicitAutograd")
def insert(src: torch.Tensor, dst: torch.Tensor) -> None:
    dst.copy_(src)


@torch.library.register_fake("voyager::insert")
def _insert_fake(src: torch.Tensor, dst: torch.Tensor) -> None:
    return None


# ---------------------------------------------------------------------------
# voyager.async_load / voyager.async_store — the asynchronous DMAs, after
# MLIR's vector.transfer_read / transfer_write.
#
# ``async_load(src, dst, offsets)`` copies the block of DRAM buffer ``src``
# starting at element ``offsets`` (one per dim of ``src``, 0 along a dim no
# loop walks) into on-chip tile ``dst``; ``async_store(src, dst, offsets)``
# copies tile ``src`` into the block of ``dst`` at ``offsets``.  The block is
# the tile's shape, read back through the copy's ``permutation`` (below).  Both
# **return nothing** and declare ``dst`` **mutable** (``Tensor(a!)``) so the
# graph keeps their order.
#
# A copy may move its block as it copies it, every list one entry per dim of
# its DRAM buffer:
#
# - ``permutation`` (a load or a store): the tile is
#   ``block.permute(permutation)`` (``None``: the block as it is), so along
#   dim ``i`` the tile is as long as the block along ``permutation[i]``; a
#   store writes each tile element where the block holds it;
# - ``padding`` (a load): the block starts that many elements before ``offsets`` along
#   each dim, and may run past the source's end: the load reads the part
#   inside the source and fills the rest of its tile with ``value`` (0 when
#   ``None``).
#
# A load that reads every k-th element reads it through its source: a stepped
# ``voyager.subview`` window.
#
# ``count`` (default: the whole tile) is how much of the block actually moves,
# a leading region of both the block and the tile, and may be a runtime
# scalar: a variable-length payload keeps a fixed, statically-sized home.
# ---------------------------------------------------------------------------
voyager_lib.define(
    "async_load(Tensor src, Tensor(a!) dst, SymInt[] offsets, "
    "int[]? permutation=None, SymInt[]? padding=None, float? value=None, "
    "SymInt[]? count=None) -> ()"
)
voyager_lib.define(
    "async_store(Tensor src, Tensor(a!) dst, SymInt[] offsets, "
    "SymInt[]? count=None, int[]? permutation=None) -> ()"
)


def block_extent(tile_shape, permutation=None):
    """How many elements does a copy's block read along each dim of the
    buffer it indexes?  The tile's shape, read back through the copy's
    ``permutation`` (``async_load``): the block is as long along
    ``permutation[i]`` as the tile is along dim ``i``."""
    extent = list(tile_shape)
    if permutation is None:
        return extent
    for tile_dim, source_dim in enumerate(permutation):
        extent[source_dim] = tile_shape[tile_dim]
    return extent


def _clamp(value, low, high):
    """``value`` clamped to ``[low, high]``: an int, or a tensor of them."""
    if isinstance(value, torch.Tensor):
        return value.clamp(low, high)
    return max(low, min(value, high))


def padded_load_block(offsets, sizes, pad, extents):
    """Which part of a padded load's block lies inside its source?

    A padded ``async_load`` names a block that starts ``pad`` elements
    before ``offsets`` and may run past the source's end; it reads only
    the part inside the source and fills the rest of its tile on chip.
    Each argument holds one entry per dim; an offset may be a tensor of
    them (one per loop iteration), and the result then holds tensors.

    Args:
        offsets: The block's offset along each dim, before ``pad``.
        sizes: The block's extent along each dim.
        pad: The low padding along each dim.
        extents: The source's extent along each dim.

    Returns:
        ``(starts, moved)``: the first source element the copy reads and
        how many it reads, along each dim.
    """
    starts, moved = [], []
    for offset, size, padding, extent in zip(offsets, sizes, pad, extents):
        first = offset - padding
        low = _clamp(first, 0, extent)
        starts.append(low)
        moved.append(_clamp(first + size, 0, extent) - low)
    return starts, moved


def copy_block(
    buffer, tile, offsets, permutation=None, padding=None, count=None
):
    """Which memory does a copy between DRAM ``buffer`` and on-chip
    ``tile`` move, the block at ``offsets`` of ``buffer``?

    The block meets ``tile`` through the copy's ``permutation``
    (``async_load``).  A padded load moves only the part of its block inside
    ``buffer`` (``padded_load_block``) and fills the rest of its tile; a
    ``count`` cuts the block and the tile to their leading region (a copy that
    permutes dims moves its whole tile).  The arguments are the copy's own.

    Returns:
        ``(block, landing)``: the view of ``buffer`` the copy moves, in
        ``buffer``'s dim order, and the view of ``tile`` the moved data
        occupies, in that order too.

    Raises:
        ValueError: ``offsets`` or the tile does not have one entry per dim
            of ``buffer``.
    """
    extent = block_extent(tile.shape, permutation)
    if not len(offsets) == len(extent) == buffer.dim():
        raise ValueError(
            f"a copy between a {list(buffer.shape)} buffer and a "
            f"{list(tile.shape)} tile at {len(offsets)} offsets: the "
            "offsets and the tile need one entry per dim of the buffer"
        )
    if permutation is not None:
        # The tile seen in the buffer's dim order.
        tile = tile.permute(inverse_permutation(permutation))
    if padding is not None:
        starts, moved = padded_load_block(
            offsets, extent, padding, buffer.shape
        )
        block, landing = [], []
        for start, size, offset, low in zip(starts, moved, offsets, padding):
            block.append(slice(start, start + size))
            into = start - (offset - low)
            landing.append(slice(into, into + size))
        return buffer[tuple(block)], tile[tuple(landing)]
    block = buffer[
        tuple(slice(o, o + size) for o, size in zip(offsets, extent))
    ]
    if permutation is not None or count is None:
        return block, tile
    payload = tuple(slice(0, size) for size in count)
    return block[payload], tile[payload]


# Whether a loop body runs once by itself (``one_iteration_alone``).
_iteration_is_alone = False


@contextmanager
def one_iteration_alone():
    """In this scope a loop body may run for one step out of context, as
    ShapeProp runs it for the shapes: a copy whose block then lies outside its
    DRAM buffer moves nothing."""
    global _iteration_is_alone
    before = _iteration_is_alone
    _iteration_is_alone = True
    try:
        yield
    finally:
        _iteration_is_alone = before


def _outside_buffer(block, landing):
    """Whether a copy moves nothing because its block lies outside its DRAM
    buffer, which only a loop body run for one step alone makes
    (``one_iteration_alone``): a copy a guard leaves off that step, or a lagged
    kernel's last store at the walk's step count."""
    return _iteration_is_alone and block.shape != landing.shape


@impl(voyager_lib, "async_load", "CompositeExplicitAutograd")
def async_load(
    src: torch.Tensor,
    dst: torch.Tensor,
    offsets: Tuple[int, ...],
    permutation: Optional[Tuple[int, ...]] = None,
    padding: Optional[Tuple[int, ...]] = None,
    value: Optional[float] = None,
    count: Optional[Tuple[int, ...]] = None,
) -> None:
    block, landing = copy_block(src, dst, offsets, permutation, padding, count)
    if _outside_buffer(block, landing):
        return
    if padding is not None:
        dst.fill_(0 if value is None else value)
    landing.copy_(block)


@torch.library.register_fake("voyager::async_load")
def _async_load_fake(
    src: torch.Tensor,
    dst: torch.Tensor,
    offsets: Tuple[int, ...],
    permutation: Optional[Tuple[int, ...]] = None,
    padding: Optional[Tuple[int, ...]] = None,
    value: Optional[float] = None,
    count: Optional[Tuple[int, ...]] = None,
) -> None:
    return None


@impl(voyager_lib, "async_store", "CompositeExplicitAutograd")
def async_store(
    src: torch.Tensor,
    dst: torch.Tensor,
    offsets: Tuple[int, ...],
    count: Optional[Tuple[int, ...]] = None,
    permutation: Optional[Tuple[int, ...]] = None,
) -> None:
    block, landing = copy_block(dst, src, offsets, permutation, count=count)
    if _outside_buffer(block, landing):
        return
    block.copy_(landing)


@torch.library.register_fake("voyager::async_store")
def _async_store_fake(
    src: torch.Tensor,
    dst: torch.Tensor,
    offsets: Tuple[int, ...],
    count: Optional[Tuple[int, ...]] = None,
    permutation: Optional[Tuple[int, ...]] = None,
) -> None:
    return None


# The two DMAs, which the passes reading a copy's addressing take together.
COPY_OPS = (
    torch.ops.voyager.async_load.default,
    torch.ops.voyager.async_store.default,
)


# ---------------------------------------------------------------------------
# voyager.delinearize_index — recover a multi-dim tile index from a single
# linear index and a per-dimension ``basis`` (the tile counts), mirroring
# MLIR's ``affine.delinearize_index``.  A flattened (software-pipelined) loop
# carries just a *single* counter — a real ``for`` induction variable — and
# delinearizes it each iteration for addressing, instead of carrying the whole
# multi-dim index as loop state.  Row-major: ``linear = d0*(b1*…*bn) + … + dn``
# with ``0 <= di < basis[i]``.
# ---------------------------------------------------------------------------
voyager_lib.define(
    "delinearize_index(SymInt linear, SymInt[] basis) -> SymInt[]"
)


def _delinearize(linear: int, basis: Tuple[int, ...]) -> Tuple[int, ...]:
    out = [0] * len(basis)
    for d in range(len(basis) - 1, -1, -1):
        out[d] = linear % basis[d]
        linear = linear // basis[d]
    return tuple(out)


@impl(voyager_lib, "delinearize_index", "CompositeExplicitAutograd")
def delinearize_index(linear: int, basis: Tuple[int, ...]) -> Tuple[int, ...]:
    return _delinearize(linear, basis)


@torch.library.register_fake("voyager::delinearize_index")
def _delinearize_index_fake(
    linear: int, basis: Tuple[int, ...]
) -> Tuple[int, ...]:
    return _delinearize(linear, basis)


# ---------------------------------------------------------------------------
# with_scratch — an op's computation beside the on-chip regions its backend
# kernel keeps that no FX node names.
#
# ``subgraph(*operands)`` is the op, bare or a fused group; ``scratch`` maps
# each region's name to its buffer.  Nothing reads or writes the regions in
# FX, so eager and ShapeProp run the subgraph alone; the node naming them is
# what tells memory planning to keep them live across the op and the emitter
# to hand them to it.
#
# It takes a *subgraph* (a traceable callable / ``GraphModule``), so it is a
# ``HigherOrderOperator`` (via ``BaseHOP``), not a schema-based
# ``torch.library`` op, exactly like ``torch.cond``.  It survives tracing as one
# ``call_function`` node whose first argument is the traced ``GraphModule`` it
# calls, and lives in the ``higher_order`` namespace.
# ---------------------------------------------------------------------------
class ScratchOp(BaseHOP):
    def __init__(self) -> None:
        super().__init__("with_scratch")

    def __call__(self, subgraph, *operands, scratch):
        if not isinstance(
            subgraph, (torch.fx.GraphModule, FunctionWithNoFreeVars)
        ):
            subgraph = FunctionWithNoFreeVars(subgraph)
        return super().__call__(subgraph, *operands, scratch=scratch)


scratch_hop = ScratchOp()


def with_scratch(subgraph, operands, scratch):
    """Run ``subgraph(*operands)`` beside the regions ``scratch`` names.

    With no region it is the plain call, so an op whose backend keeps none
    traces exactly as it would unwrapped.  Otherwise it traces to one
    ``scratch_hop`` node over the traced subgraph; in a fused group the
    regions belong to its anchor.

    Args:
        subgraph: The op's computation, a callable or ``GraphModule``.
        operands: Its tensor operands, an explicit list.
        scratch: ``{name: buffer}``, one entry per region.

    Returns:
        ``subgraph(*operands)``.
    """
    if not scratch:
        return subgraph(*operands)
    return scratch_hop(subgraph, *operands, scratch=scratch)
