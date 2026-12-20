"""The grid tile search: vector, GEMV and pool kernels.

Each such kernel is cut into a grid of tiles, one dim at a time
(``get_valid_tiling``), under its model's ``GridLimits``: dims kept whole,
whole quantization blocks, the MHA head, a constraint's pins.  The backend's
``OpModel`` judges each candidate (``RuntimeModel.prepare``): ``fit`` places
it on chip, at the least extra bank sharing it needs (``Placement.tier``),
and ``cost`` prices it.  The candidates at the lowest tier compete, and the
winner is returned as a ``TileResult``.
"""

import functools
import itertools
import logging
import math
from typing import Generator, Optional, Tuple

from voyager_compiler.codegen.tiling.runtime_model import (
    GridTiling,
    TileResult,
    pick,
)

logger = logging.getLogger(__name__)

__all__ = ["grid_lists", "search_grid_kernel"]


@functools.lru_cache(maxsize=512)
def _divisors(extent):
    """Divisors largest first, shared by all axes of this extent."""
    if extent < 1:
        return ()
    small, large = [], []
    for size in range(1, math.isqrt(extent) + 1):
        other, left = divmod(extent, size)
        if not left:
            small.append(size)
            if other != size:
                large.append(other)
    return (*large, *reversed(small))


def get_valid_tiling(
    input_shape: Tuple[int, ...],
    multiple_of: Optional[Tuple[int, ...]] = None,
    order: Optional[Tuple[int, ...]] = None,
    last_dim: Optional[int] = None,
    pinned: Optional[dict] = None,
    exhaustive: bool = False,
    largest: Optional[dict] = None,
) -> Generator[Tuple[Tuple[int, ...], Tuple[int, ...]], None, None]:
    """Yield tile shapes from the full shape downwards.

    Reduces one dimension at a time to its next valid size, in ``order``,
    leaving the dimensions already reduced at their smallest; ``exhaustive``
    instead yields every combination of valid sizes.  A size is valid when it
    divides the dimension and is a multiple of ``multiple_of``.

    Args:
        input_shape: The shape being tiled.
        multiple_of: Required tile multiple per dim, right-aligned to the shape
            and padded with 1s (1 is free).
        order: Dim indices to reduce, first reduced first; default is left to
            right.
        last_dim: Dims from here onwards stay at full size.
        pinned: ``{dim: size}`` tiles held at one size while the other dims
            reduce; nothing is yielded when a pinned size is not valid.
        exhaustive: Yield the whole grid of valid sizes, ignoring ``order``.
        largest: ``{dim: size}`` the most a tile holds along a dim; nothing
            is yielded when no valid size of a dim is within it.

    Yields:
        ``(tile_shape, tiling_factors)``, largest tile first.

    Raises:
        ValueError: A dimension of ``input_shape`` is empty.
    """
    ndim = len(input_shape)

    def resolve(i):
        return i + ndim if i < 0 else i

    fixed = (
        set(range(resolve(last_dim), ndim)) if last_dim is not None else set()
    )
    traversal = [resolve(i) for i in order] if order else list(range(ndim))

    multiples = list(multiple_of) if multiple_of else []
    multiples = [1] * (ndim - len(multiples)) + multiples

    # Valid tile sizes per dim, largest first.  A fixed dim has only one.
    sizes = {}
    for dim, extent in enumerate(input_shape):
        if extent == 0:
            raise ValueError(f"dim {dim} of {input_shape} has no elements")
        if dim in fixed:
            sizes[dim] = [extent]
            continue
        valid = [s for s in _divisors(extent) if s % multiples[dim] == 0]
        if not valid:
            logger.warning(
                f"No valid tiling for dim {dim} (size={extent}, "
                f"multiple_of={multiples[dim]}); keeping full size."
            )
            valid = [extent]
        sizes[dim] = valid
    for dim, size in (pinned or {}).items():
        dim = resolve(dim)
        if input_shape[dim] % size or size % multiples[dim]:
            return
        sizes[dim] = [size]
    for dim, bound in (largest or {}).items():
        dim = resolve(dim)
        sizes[dim] = [size for size in sizes[dim] if size <= bound]
        if not sizes[dim]:
            return

    if exhaustive:
        for tile in itertools.product(*(sizes[dim] for dim in range(ndim))):
            yield tile, tuple(e // t for e, t in zip(input_shape, tile))
        return

    tile = [sizes[dim][0] for dim in range(ndim)]

    def current():
        return tuple(tile), tuple(e // t for e, t in zip(input_shape, tile))

    yield current()
    for dim in traversal:
        for size in sizes[dim][1:]:  # a fixed dim has nothing left to give
            tile[dim] = size
            yield current()


def _search_grid(op, full_shape, tolerance, **limits):
    """The winning tiling of ``full_shape`` as a ``TileResult``, or ``None``
    when no tiling fits on chip.

    An unranked space (``GridSpace.ranked``) is not priced: it walks
    ``get_valid_tiling`` keeping the tilings ``op`` fits at the lowest tier
    seen -- the fewest merges that cost cycles any of them needs -- and
    takes the first of them along the walk, the largest.  A ranked one
    walks every combination of sizes, since a larger tile is not always a
    faster one, prices every tiling that fits, its bank sharing included,
    and takes the ``pick``.

    Args:
        op: The op's ``OpModel``; its ``space`` is a ``GridSpace``.
        full_shape: The shape being tiled.
        tolerance: The tiler's runtime tolerance (``pick``).
        **limits: ``get_valid_tiling``'s ``multiple_of``, ``order``,
            ``last_dim``, ``pinned`` and ``largest``: the builders' rules.
    """
    ranked = op.space.ranked
    tier, kept = math.inf, []  # the lowest tier seen, its fits in order
    for tile_sizes, grid in get_valid_tiling(
        full_shape, exhaustive=ranked, **limits
    ):
        tiling = GridTiling(tile_sizes, grid)
        placement = op.fit(tiling)
        if placement is None:
            continue
        if ranked:
            kept.append((tiling, placement))
            continue
        if placement.tier > tier:
            continue
        if placement.tier < tier:
            tier, kept = placement.tier, []
        kept.append((tiling, placement))
        if tier == 0:
            break
    if not kept:
        return None
    if not ranked:
        tiling, placement = kept[0]
        return TileResult(tiling, placement, cost=None)
    # A tiling the model cannot price is left out (``OpModel.price``).
    priced = [
        TileResult(tiling, placement, cost)
        for tiling, placement in kept
        if (cost := op.price(tiling, placement)) is not None
    ]
    if not priced:
        return None
    return pick(priced, tolerance)


def search_grid_kernel(op, tolerance):
    """The tiling of a kernel the backend gave a ``GridSpace``: a vector
    kernel over the dims of its widest value, a matrix-vector GEMM over
    ``(rows, reduction, output features)``, a pool over ``(N, H_out,
    W_out, C)`` or ``(N, C)``.

    Each of the model's ``whole_from`` choices is searched in turn until
    one admits a tiling.

    Args:
        op: The kernel's ``OpModel``; its ``space`` is a ``GridSpace`` and
            its ``limits`` a ``GridLimits``.
        tolerance: The tiler's runtime tolerance (``pick``).

    Returns:
        The winner as a ``TileResult``, ``None`` when no tiling of its
        buffers fits the scratchpad.
    """
    limits = op.limits
    for whole_from in limits.whole_from:
        result = _search_grid(
            op,
            limits.shape,
            tolerance,
            multiple_of=limits.multiple_of,
            last_dim=whole_from,
            order=limits.order,
            pinned=limits.pinned,
            largest=limits.largest,
        )
        if result is not None:
            return result
    return None


def grid_lists(op, tiling):
    """Whether the grid search of a kernel whose model is ``op`` lists
    ``tiling``: its tile sizes are valid ones of the model's
    ``GridLimits`` under one of its ``whole_from`` choices
    (``get_valid_tiling``), and its grid holds the tiles that cover the
    limits' shape."""
    limits = op.limits
    return any(
        tiling == GridTiling(tile_sizes, grid)
        for whole_from in limits.whole_from
        for tile_sizes, grid in get_valid_tiling(
            limits.shape,
            multiple_of=limits.multiple_of,
            last_dim=whole_from,
            pinned=limits.pinned,
            exhaustive=True,
            largest=limits.largest,
        )
    )
