"""The tile search of a GEMM / conv kernel.

The backend's runtime model prepares each kernel (``RuntimeModel.prepare``):
one it maps onto a ``MatrixSpace`` is searched here (``_run_search``),
several at once in forked workers (``prefetch_tilings``).
``matrix_op_tiling`` returns the winner; grouping (``fuse_kernels``) is its
caller, through ``search_tiling``.

A tiling splits each loop of the anchor's ``MatrixLayer``
(``matrix_layer``) over the PE array, the array's buffers (L1), the
scratchpad (L2) and DRAM (L3), and orders the loops of each level.  The
search lists the *pairs* -- a scratchpad tile and a DRAM loop order -- and
asks the model what no tiling of a pair can beat (``OpModel.bound``); the
L1 / L2 loop orders of a pair are priced only when one of them could win.
"""

import functools
import gc
import itertools
import logging
import math
import multiprocessing
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass


from voyager_compiler.codegen.node_info import (
    get_anchor_node,
    is_channels_last,
    weight_is_ck,
)
from voyager_compiler.codegen.tiling.grid_search import get_valid_tiling
from voyager_compiler.codegen.tiling.loop_space import gemm_batch_and_rows
from voyager_compiler.codegen.tiling.runtime_model import (
    Loop,
    MappingPoint,
    MatrixSpace,
    TileConstraint,
    TileResult,
    pick,
)
from voyager_compiler.codegen.tiling.traversal import total_extent
from voyager_compiler.ops import is_conv2d
from voyager_compiler.ops.layout import (
    NCHW_TO_NHWC,
    OIHW_TO_HWIO,
    unproject,
)

logger = logging.getLogger(__name__)

# Workers of the pool the matrix searches run in, unless the environment's
# VOYAGER_TILING_JOBS says otherwise.
DEFAULT_TILING_JOBS = 8


@dataclass(frozen=True)
class MatrixLayer:
    """The loop extents of a GEMM / conv, a GEMM read as a 1x1 conv.

    Attributes:
        nifm: Input channels: the reduction.
        nofm: Output channels: the output features.
        wofm: Output width; a GEMM's rows.
        hofm: Output height.
        wfil: Filter width.
        hfil: Filter height.
    """

    nifm: int
    nofm: int
    wofm: int
    hofm: int
    wfil: int
    hfil: int

    @property
    def sizes(self):
        """Each loop's extent, by loop id (``Loop``); one image."""
        return (
            self.wfil,
            self.hfil,
            self.wofm,
            self.hofm,
            self.nofm,
            self.nifm,
            1,
        )


def matrix_layer(anchor):
    """The ``MatrixLayer`` of a GEMM / conv ``anchor``, from its current
    (pre-tiling) shapes.  A GEMM is a 1x1 conv: its rows ride the output
    width, its leading dims a batch left to the builder."""
    weight_shape = anchor.args[1].shape
    transposed = is_channels_last(anchor)

    if is_conv2d(anchor):
        w_dims = OIHW_TO_HWIO if transposed else None
        in_dims = NCHW_TO_NHWC if transposed else None
        out_channels, in_channels, kH, kW = unproject(weight_shape, w_dims)
        _, _, height, width = unproject(anchor.shape, in_dims)
    else:
        # The rows alone: the dims ahead of them are the batch the builder
        # loops the mapping over.
        _, width = gemm_batch_and_rows(anchor)

        if weight_is_ck(anchor):
            in_channels, out_channels = weight_shape[-2:]
        else:
            out_channels, in_channels = weight_shape[-2:]

        kH = kW = height = 1

    return MatrixLayer(
        nifm=in_channels,
        nofm=out_channels,
        wofm=width,
        hofm=height,
        wfil=kW,
        hfil=kH,
    )


@dataclass
class _Search:
    """One GEMM / conv's search, prepared and ready to run.

    Every step that reads the FX node happened while it was built, so
    ``_run_search`` needs only the plain values ``op`` holds.  It must stay
    that way: ``prefetch_tilings`` runs it in a forked worker, where
    dispatching a torch op deadlocks.

    Attributes:
        name: The anchor node's name, for logging.
        op: The anchor's ``OpModel``; its ``space`` is a ``MatrixSpace``.
        layer: The ``MatrixLayer`` to map.
        constraint: The ``TileConstraint`` the search runs under (the
            model's own), or ``None``.
        tolerance: The tiler's runtime tolerance (``pick``).
    """

    name: str
    op: object
    layer: object
    constraint: object
    tolerance: float

    @property
    def key(self):
        """What the result depends on, which keys the tiler's cache: the
        op's key and the constraint."""
        return self.op.key, self.constraint


def _prepare_search(node, op, tiler):
    """The search of matrix kernel ``node``, whose model ``op`` the
    backend prepared, ready to run in a worker.

    The search runs under the model's own constraint -- the blocks and
    heads a tile must hold whole -- and the tile a flash attention pins its
    product to (``Tiler.constraints``), which key its result apart from a
    free search's.

    Args:
        node: The kernel: a GEMM / conv, bare or a merged group.
        op: Its ``OpModel``; its ``space`` is a ``MatrixSpace``.
        tiler: The ``Tiler``.
    """
    anchor = get_anchor_node(node)
    layer = op.layer(anchor) or matrix_layer(anchor)
    logger.info(
        f"[tiling] {anchor.name}: "
        f"IC={layer.nifm} OC={layer.nofm} "
        f"H={layer.hofm} W={layer.wofm} "
        f"kH={layer.hfil} kW={layer.wfil} | "
        f"bs={anchor.kwargs.get('block_size')}"
    )
    constraint = op.constraint
    pinned = tiler.constraints.get(anchor)
    if pinned is not None:
        multiple = constraint.multiple if constraint is not None else ()
        constraint = TileConstraint(exact=pinned.exact, multiple=multiple)
    return _Search(anchor.name, op, layer, constraint, tiler.runtime_tolerance)


# The loops a tile is cut along, in the order the tile enumeration takes
# their extents.  The kernel window (FX, FY) is never cut: it is whole in
# the L1 tile.
_CUT_LOOPS = (Loop.OX, Loop.OY, Loop.OC, Loop.IC, Loop.ON)
_LEVELS = 4


class NoTilingFitsError(RuntimeError):
    """The search found no tiling that fits on chip."""


@dataclass(frozen=True)
class _TileMappings:
    """What the mappings of one scratchpad tile share.

    Attributes:
        blockings: The tile's steps, ``[loop][level]`` (``_blockings``).
        partitionings: The array's, ``[loop][level]`` (``_partitionings``).
        lower_orders: The orders the loops of each level below DRAM may
            take.
    """

    blockings: list
    partitionings: list
    lower_orders: tuple

    def tilings(self, l3_order, split_batch):
        """Yield the mapping of each choice of lower orders."""
        for orders in itertools.product(*self.lower_orders):
            yield MappingPoint(
                list(zip(*orders, l3_order)),
                list(self.blockings),
                list(self.partitionings),
                split_batch,
            )


@dataclass(frozen=True)
class _Pair:
    """One scratchpad tile and DRAM loop order of a search.  Its tilings
    differ in the L1 / L2 loop orders.

    Attributes:
        mappings: The scratchpad tile's ``_TileMappings``.
        l3_order: The DRAM level's loop order (``_level_orders``).
        split_batch: Its tilings' ``MappingPoint.split_batch``.
        floor: A latency none of its tilings beats (``OpModel.bound``).
        dram_bytes: DRAM bytes none of its tilings moves fewer than;
            ``None`` when the model does not say.
    """

    mappings: _TileMappings
    l3_order: tuple
    split_batch: bool
    floor: float
    dram_bytes: float | None

    def tilings(self):
        return self.mappings.tilings(self.l3_order, self.split_batch)


@functools.lru_cache(maxsize=None)
def _level_orders(present, pinned):
    """Which orders may the loops of one level take?

    Args:
        present: The loops the level blocks or unrolls, ascending.
        pinned: ``((loop, rank), ...)``: the rank a loop holds when it is
            present (``MatrixSpace.pinned_orders`` of the level).

    Returns:
        The orders, each a rank per loop id, 0 the innermost; a loop absent
        from the level takes ``len(Loop) - 1``, as the builders read it.
    """
    orders = []
    for ranks in itertools.permutations(range(len(present))):
        order = [len(Loop) - 1] * len(Loop)
        for loop, rank in zip(present, ranks):
            order[loop] = rank
        if all(
            order[loop] == (rank if rank >= 0 else len(present) + rank)
            for loop, rank in pinned
            if loop in present
        ):
            orders.append(tuple(order))
    return tuple(orders)


def _orders_of(space, blockings, partitionings, level):
    """The orders ``space`` allows the loops of ``level`` under
    ``blockings`` and ``partitionings``, each ``[loop][level]``."""
    present = tuple(
        loop
        for loop in range(len(Loop))
        if blockings[loop][level] != 1 or partitionings[loop][level] != 1
    )
    pinned = tuple(
        (loop, rank)
        for loop, pinned_level, rank in space.pinned_orders
        if pinned_level == level
    )
    return _level_orders(present, pinned)


def _partitionings(space):
    """Each loop's unrolling per level: the PE array unrolls the reduction
    and the output features, and no other level unrolls a loop."""
    unrolled = dict(zip((Loop.IC, Loop.OC), space.array))
    return [
        (unrolled.get(loop, 1),) + (1,) * (_LEVELS - 1)
        for loop in range(len(Loop))
    ]


def _blockings(layer, tile, grid):
    """The blockings, ``[loop][level]``, of the scratchpad tile ``tile``
    over DRAM grid ``grid``.  The kernel window steps at L1, any other loop
    at the scratchpad and DRAM; no loop steps on the PE array."""
    blockings = [None] * len(Loop)
    blockings[Loop.FX] = (1, layer.wfil, 1, 1)
    blockings[Loop.FY] = (1, layer.hfil, 1, 1)
    for loop, l2_steps, l3_steps in zip(_CUT_LOOPS, tile, grid):
        blockings[loop] = (1, 1, l2_steps, l3_steps)
    return blockings


def _pairs(search):
    """The pairs of ``search``, each bounded by its model, the least floor
    first and the fewest bytes among equal floors.  Each tile and DRAM
    loop order is listed once per batch split the op takes
    (``OpModel.batch_splits``).

    A pair whose blockings take no loop order, or that has no pass list
    (``OpModel.bound``), is left out; so is every pair when the PE array's
    width does not divide a loop it unrolls.
    """
    op, layer, constraint = search.op, search.layer, search.constraint
    space = op.space
    unrolled = dict(zip((Loop.IC, Loop.OC), space.array))
    extents = dict(zip(range(len(Loop)), layer.sizes))
    if any(extents[loop] % width for loop, width in unrolled.items()):
        return []
    above_array = tuple(
        extents[loop] // unrolled.get(loop, 1) for loop in _CUT_LOOPS
    )
    partitionings = _partitionings(space)

    def tile_extent(tile, loop):
        """Elements of ``loop`` the scratchpad tile ``tile`` holds."""
        if loop not in _CUT_LOOPS:
            return extents[loop]
        return tile[_CUT_LOOPS.index(loop)] * unrolled.get(loop, 1)

    pairs = []
    for tile, grid in get_valid_tiling(above_array):
        if constraint is not None and not constraint.allows(
            functools.partial(tile_extent, tile)
        ):
            continue
        blockings = _blockings(layer, tile, grid)
        *lower_orders, l3_orders = (
            _orders_of(space, blockings, partitionings, level)
            for level in range(_LEVELS)
        )
        if not all(lower_orders):
            continue
        mappings = _TileMappings(blockings, partitionings, tuple(lower_orders))
        for l3_order, split in itertools.product(l3_orders, op.batch_splits):
            bound = op.bound(next(mappings.tilings(l3_order, split)))
            if bound is None:
                continue
            pairs.append(
                _Pair(
                    mappings,
                    l3_order,
                    split,
                    bound.latency,
                    bound.dram_bytes,
                )
            )
    pairs.sort(key=lambda pair: (pair.floor, pair.dram_bytes or 0))
    return pairs


def _search_pair(search, pair, threshold):
    """What is the fastest tiling of ``pair``?

    Its tilings share one fit.  One the model cannot price is left out
    (``OpModel.price``), and pricing can stop as soon as a tiling is known to
    exceed ``threshold`` or the pair's fastest so far.

    Returns:
        ``(result, priced)``: the fastest as a ``TileResult``, the first
        found of equally fast ones, or ``None`` when no tiling of the pair
        fits and can be priced or none is within ``threshold``; and how many
        tilings were priced.

    Raises:
        RuntimeError: A tiling of the pair beats the pair's floor or moves
            fewer DRAM bytes than the pair's, which ``OpModel.bound``
            rules out.
    """
    op = search.op
    fastest, placement, priced = None, None, 0
    for tiling in pair.tilings():
        if placement is None:
            placement = op.fit(tiling)
        if placement is None:
            break
        bound = threshold
        if fastest is not None:
            bound = min(bound, fastest.cost.latency)
        cost = op.price(tiling, placement, bound)
        if cost is None:
            continue
        priced += 1
        moves_fewer_bytes = (
            pair.dram_bytes is not None and cost.dram_bytes < pair.dram_bytes
        )
        if cost.latency < pair.floor or moves_fewer_bytes:
            raise RuntimeError(
                f"{search.name}: a tiling prices {cost.latency} cycles "
                f"and {cost.dram_bytes} DRAM bytes, outside its pair's "
                f"bound of {pair.floor} and {pair.dram_bytes}"
            )
        # A price above the bound is not exact.
        if cost.latency > bound:
            continue
        if fastest is None or cost.latency < fastest.cost.latency:
            fastest = TileResult(tiling, placement, cost)
    return fastest, priced


def _matters(pair, best, chosen, tolerance):
    """Could searching ``pair`` change the winner (``pick``)?

    Under a ``tolerance``: it could put the winner so far outside the
    tolerance when one of its tilings may be that much faster, and it could
    win when one of its tilings may be within the tolerance of the fastest
    and it moves fewer bytes than the winner so far, or the same bytes
    faster.  Under latency alone: when one of its tilings may be faster
    than the fastest so far.

    Args:
        pair: An unsearched ``_Pair``.
        best: The fastest latency found so far.
        chosen: The winner among the pairs searched so far, ``None``
            before the first that fits.
        tolerance: The tiler's runtime tolerance (``pick``).
    """
    if chosen is None:
        return True
    if tolerance is None:
        return pair.floor < best
    if pair.floor < chosen.cost.latency / (1 + tolerance):
        return True
    if pair.floor > best * (1 + tolerance):
        return False
    if pair.dram_bytes is None:
        return True
    if pair.dram_bytes == chosen.cost.dram_bytes:
        return pair.floor < chosen.cost.latency
    return pair.dram_bytes < chosen.cost.dram_bytes


def _run_search(search):
    """The ``MappingPoint`` that wins ``search`` (``pick``).

    Searches the pairs in order of their floor, each only while it could
    still change the winner (``_matters``).  No tiling of a pair beats its
    floor, so when no unsearched pair matters, none holds the winner and
    none is fast enough to put the winner outside the tolerance of the
    fastest tiling.

    Dispatches no torch op, so it is safe in a forked worker
    (:class:`_Search`).

    Raises:
        ValueError: The space does not pin the reduction innermost at L3.
        NoTilingFitsError: No tiling fits on chip.
    """
    op, tolerance = search.op, search.tolerance
    # The builders accumulate a split reduction across consecutive grid
    # steps, so the space has to pin IC innermost at L3.
    if (Loop.IC, _LEVELS - 1, 0) not in op.space.pinned_orders:
        raise ValueError(
            f"{search.name}: the space does not pin the L3 reduction "
            "innermost, so the builders could not emit its nest"
        )
    pending = _pairs(search)
    listed = len(pending)
    results, chosen, best, priced = [], None, math.inf, 0
    while True:
        index = next(
            (
                index
                for index, pair in enumerate(pending)
                if _matters(pair, best, chosen, tolerance)
            ),
            None,
        )
        if index is None:
            break
        threshold = best if tolerance is None else best * (1 + tolerance)
        result, count = _search_pair(search, pending.pop(index), threshold)
        priced += count
        if result is None:
            continue
        results.append(result)
        best = min(best, result.cost.latency)
        chosen = pick(results, tolerance)
    if chosen is None:
        raise NoTilingFitsError(f"{search.name}: no tiling fits on chip")
    logger.info(
        "[tiling] %s: searched %d of %d pairs, priced %d tilings; fastest "
        "%.0f cycles, chosen %.0f cycles and %.0f DRAM bytes; turned down: "
        "%s",
        search.name,
        listed - len(pending),
        listed,
        priced,
        best,
        chosen.cost.latency,
        chosen.cost.dram_bytes,
        dict(op.refused or {}),
    )
    return chosen.tiling


def _finish_search(search, mapping):
    """``search``'s winning ``mapping`` as a ``TileResult``, finished in the
    parent: the mapping, its placement and its cost."""
    op = search.op
    placement = op.fit(mapping)
    cost = op.cost(mapping, placement)

    blockings = mapping.loop_blockings
    for level in (1, 2, 3):
        logger.info(
            f"[tiling] {search.name} L{level} tiles: "
            f"IC={blockings[Loop.IC][level]} OC={blockings[Loop.OC][level]} "
            f"OX={blockings[Loop.OX][level]} OY={blockings[Loop.OY][level]} "
            f"ON={blockings[Loop.ON][level]}"
        )
    logger.info(f"[tiling] {search.name} estimated runtime: {cost.latency}")
    return TileResult(mapping, placement, cost)


# Prepared in the parent before forking; a worker reads its job by index so
# only the index crosses the process boundary (the searches are inherited).
_PREFETCH_JOBS = []


def _run_prefetch_job(index):
    """Run one prefetched search in a forked worker.  Returns ``(ok, found)``
    so a failure leaves the entry uncached and is re-raised by the serial path,
    where it carries its normal traceback; a search no tiling of which fits
    finished, with its ``NoTilingFits``."""
    search = _PREFETCH_JOBS[index]
    try:
        return True, _run_search(search)
    except NoTilingFitsError:
        return True, NoTilingFits(dict(search.op.refused or {}))
    except Exception:
        return False, None


@dataclass(frozen=True)
class NoTilingFits:
    """A search that finished and found no tiling that fits, as a worker
    hands it back and the tiling cache keeps it.

    Attributes:
        refused: ``{limit: tilings}`` its model's ``fit`` turned down
            (``OpModel.refused``).
    """

    refused: dict


def _search_in_pool(searches):
    """Run ``searches`` concurrently in forked workers and wait for all.

    Only the search is forked out; each :class:`_Search` was prepared in the
    parent, and a worker reads its own from what it inherited rather than
    having it marshalled.  No search has a time limit: a hung worker is a
    bug to fix, not a case to time out.

    Returns:
        One ``_run_search`` result per search, in order --
        ``NoTilingFits`` for one nothing fits, ``None`` for one that
        raised or whose worker died.
    """
    global _PREFETCH_JOBS

    if not searches:
        return []
    _PREFETCH_JOBS = searches
    # Capped: the runner already forks per design point, so an uncapped
    # pool multiplies to jobs x cpu_count.  VOYAGER_TILING_JOBS overrides.
    workers = min(
        len(searches),
        int(os.environ.get("VOYAGER_TILING_JOBS", DEFAULT_TILING_JOBS)),
        os.cpu_count() or 1,
    )
    # Keep the parent heap out of the workers' GC so fork stays copy-on-write.
    gc.freeze()
    results = [None] * len(searches)
    try:
        # An executor, not ``multiprocessing.Pool``: a worker the OS kills
        # (out of memory) fails its job here, where a Pool would wait for
        # that job forever.
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            pending = [
                pool.submit(_run_prefetch_job, index)
                for index in range(len(searches))
            ]
            for index, job in enumerate(pending):
                try:
                    results[index] = job.result()
                except Exception as e:  # its worker died
                    logger.warning("[tiling] prefetched search failed (%s)", e)
    except Exception as e:
        logger.warning(
            "[tiling] parallel prefetch failed (%s); going serial", e
        )
    finally:
        gc.unfreeze()
        _PREFETCH_JOBS = []
    return [r[1] if r is not None and r[0] else None for r in results]


def prefetch_tilings(kernels, tiler):
    """Map every matrix kernel up front, concurrently, into
    ``tiler.cache``.

    The kernels are read here, in the parent (see :class:`_Search`); only
    the searches go to the pool (``_search_in_pool``).  A search that
    raised, or whose worker died, is left for ``matrix_op_tiling``,
    which runs it serially; one no tiling fits is cached as its
    ``NoTilingFits``.

    Args:
        kernels: ``(node, op)`` pairs: each kernel and the ``OpModel`` its
            backend prepared for it; a pair whose space is no
            ``MatrixSpace`` is skipped.
        tiler: The ``Tiler``.
    """
    jobs = {}
    for node, op in kernels:
        if not isinstance(op.space, MatrixSpace):
            continue
        search = _prepare_search(node, op, tiler)
        if search.key not in tiler.cache:
            jobs[search.key] = search

    if len(jobs) < 2:
        return

    keys = list(jobs)
    searches = [jobs[k] for k in keys]
    start = time.perf_counter()
    results = _search_in_pool(searches)

    cached = 0
    for key, search, found in zip(keys, searches, results):
        if found is None:
            continue
        if isinstance(found, NoTilingFits):
            tiler.cache[key] = found
            cached += 1
            continue
        try:
            tiler.cache[key] = _finish_search(search, found)
        except Exception:  # redone, and re-raised, by the serial path
            continue
        cached += 1
    logger.info(
        "[tiling] prefetched %d/%d mappings in %.2fs",
        cached,
        len(searches),
        time.perf_counter() - start,
    )
    if cached < len(searches):
        logger.warning(
            "[tiling] %d search(es) raised or lost their worker; going serial",
            len(searches) - cached,
        )


def matrix_op_tiling(node, op, tiler):
    """The tiling the matrix search picks for matrix kernel ``node``.

    Each search is cached by its key, so kernels with equal lists share
    one, a search nothing fits included; a cache hit keeps the cached
    mapping, placed and priced by this kernel's own model, whose buffers
    carry its own names.

    Args:
        node: The kernel: a GEMM / conv, bare or a merged group.
        op: Its ``OpModel``; its ``space`` is a ``MatrixSpace``.
        tiler: The ``Tiler``.

    Returns:
        The winner as a ``TileResult``, ``None`` when no tiling fits.
    """
    search = _prepare_search(node, op, tiler)
    if search.key in tiler.cache:
        cached = tiler.cache[search.key]
        if isinstance(cached, NoTilingFits):
            # The search ran on another model of an equal list, or in a
            # worker: this model reports its refusals.
            op.refused = Counter(cached.refused)
            return None
        return _finish_search(search, cached.tiling)
    logger.info("[tiling] %s: running the matrix search", search.name)
    start = time.perf_counter()
    try:
        mapping = _run_search(search)
    except NoTilingFitsError:
        tiler.cache[search.key] = NoTilingFits(dict(op.refused or {}))
        return None
    result = _finish_search(search, mapping)
    logger.info(
        "[tiling] %s: the matrix search took %.2fs",
        search.name,
        time.perf_counter() - start,
    )
    tiler.cache[search.key] = result
    return result


def matrix_lists(node, op, tiler, tiling):
    """Whether the matrix search of kernel ``node``, whose model is
    ``op``, lists ``tiling``: a ``MappingPoint`` that unrolls the loops
    the PE array does, whose blockings and partitionings through DRAM
    make each loop's extent in the anchor's ``MatrixLayer``, whose
    scratchpad tile meets the search's constraint and whose batch split the
    model takes (``OpModel.batch_splits``)."""
    if not isinstance(tiling, MappingPoint):
        return False
    search = _prepare_search(node, op, tiler)
    unrolled = [tuple(p) for p in tiling.loop_partitionings]
    covers = unrolled == _partitionings(op.space) and all(
        total_extent(tiling, loop, _LEVELS - 1) == extent
        for loop, extent in enumerate(search.layer.sizes)
    )
    allowed = search.constraint is None or search.constraint.allows(
        functools.partial(total_extent, tiling, level=_LEVELS - 2)
    )
    return covers and allowed and tiling.split_batch in op.batch_splits
