"""How a kernel's tile grid is walked, for the planners and cost models that
count by it.

The GEMM / conv builders emit the L3 grid in the mapping's loop order
(``l3_order``, ``tile_counts``) and load an operand only when its block
changes, whatever hardware runs the kernel, so every runtime model counts
tiles, steps and fetches the same way; a batched GEMM's builder wraps the
mapping in a batch loop (``gemm_batch``, ``batch_loads``).  A pass list's
buffer is loaded once per run of steps that address one tile of it
(``buffer_transfers``), and a pass runs on the steps its guards hold
(``guarded_steps``).  The flash-attention builder ends a causal query
block's key loop at ``attention_kv_last``, adds the causal mask where
``attention_crosses`` says and loads an explicit mask's tile along
``attention_mask_dyn``, so a model counts its steps, masked steps and mask
loads by them too.
"""

import itertools
import math
import operator

from voyager_compiler.codegen.tiling.loop_space import gemm_batch_and_rows
from voyager_compiler.codegen.tiling.pass_list import OutputSpec, entry_steps
from voyager_compiler.codegen.tiling.runtime_model import (
    GridTiling,
    Loop,
)
from voyager_compiler.ops import is_conv2d

# The L3 loops each operand's tile spans.  A tile advances only when one of
# them turns, so an operand whose every entry is a single L3 step reads one
# tile for the whole sweep.
INPUT_DIMS = (Loop.OX, Loop.OY, Loop.IC, Loop.ON)
WEIGHT_DIMS = (Loop.OC, Loop.IC, Loop.FX, Loop.FY)

# The non-reduction L3 loops a builder's grid may permute, outermost to
# innermost, in the order it emits when nothing says otherwise.  The reduction
# is always innermost (the kernels accumulate in place) and the gemm batch dims
# are always outermost, so neither appears here.
GEMM_L3_ORDER = ("M", "N")
CONV_L3_ORDER = ("K", "Y", "X")

# The mapping loop each of those tags maps onto.  A gemm is modelled as a
# 1x1 conv, so M rides on OX and N on OC.
_GEMM_LOOP = {"M": Loop.OX, "N": Loop.OC}
_CONV_LOOP = {"K": Loop.OC, "Y": Loop.OY, "X": Loop.OX}


def tile_extent(mapping, loop, level):
    """Elements along ``loop`` in one tile at ``level``: the blockings
    through that level times the PE-array partition."""
    extent = mapping.loop_partitionings[loop][0]
    for blocking in mapping.loop_blockings[loop][1 : level + 1]:
        extent *= blocking
    return extent


def total_extent(mapping, loop, level):
    """Elements along ``loop`` in one tile at ``level``: the loop's
    blockings times its partitionings through ``level``.  Unlike
    ``tile_extent`` it does not depend on how L0 splits into steps and
    copies."""
    blockings = mapping.loop_blockings[loop][: level + 1]
    partitionings = mapping.loop_partitionings[loop][: level + 1]
    return math.prod(blockings) * math.prod(partitionings)


def l3_steps(mapping):
    """Total L3 (DRAM) grid steps, the IC reduction included: with IC
    innermost at L3 the grid is ``(output tiles) x num_k``, one input and
    weight load each.  Stores are ``num_k`` times fewer.
    """
    blockings = mapping.loop_blockings
    steps = 1
    for i in range(len(Loop)):
        steps *= blockings[i][3]
    return steps


def l3_loads(mapping, dims):
    """How many times an operand spanning ``dims`` is fetched over the
    sweep.

    Order the nest outermost to innermost and let ``p`` be the position of
    the innermost loop the operand spans.  Every loop inside ``p`` re-reads
    the tile that is already there, so the operand is fetched once per
    iteration of the loops at or outside ``p``.  Ranks come off the mapping
    (``loop_orders[d][3]``, 0 = innermost), the same order the builders
    emit, so the two cannot disagree.

    A loop that is empty at L3 carries the sentinel rank and a blocking of
    1, so it can only ever multiply in as 1 -- including the case where the
    operand spans nothing tiled, which correctly gives a single fetch.
    """
    orders, blockings = mapping.loop_orders, mapping.loop_blockings
    innermost = min(orders[d][3] for d in dims)
    steps = 1
    for d in range(len(Loop)):
        if orders[d][3] >= innermost:
            steps *= blockings[d][3]
    return steps


def batch_loads(mapping, dims, batch, held_loads):
    """Fetches of an operand spanning ``dims`` over the whole sweep, the
    ``batch`` loop the builder wraps the mapping in included.

    Diced inside a batch step, the operand re-reads in full on every one: the
    next step restarts the sequence, so its first block differs from the last
    one loaded and the guard never fires.  Held whole, the tile survives into
    the next step and only a change of block costs -- ``held_loads`` of them
    over the batch (``buffer_transfers`` over the batch loop), which is fewer
    than ``batch`` for an operand a group shares and 1 for one they all
    share.
    """
    per_step = l3_loads(mapping, dims) if dims else 1
    return per_step * (batch if per_step > 1 else held_loads)


def l3_order(mapping, conv):
    """The non-reduction grid dims of a GEMM, or of a conv when ``conv``,
    in the L3 loop order ``mapping`` chose, outermost first.

    ``loop_orders[d][3]`` counts from the innermost (0), so sorting descending
    puts the outermost first, which is how the builders read a grid.  A loop
    that is empty at L3 carries the ``len(Loop) - 1`` sentinel rather
    than a real rank, so ordering it would be meaningless -- those tags keep
    their canonical slot and only the genuinely tiled ones are permuted.  A
    size-1 grid dim is inert anyway: the scheduler skips it when it looks for
    the innermost tiled dim.
    """
    canonical = CONV_L3_ORDER if conv else GEMM_L3_ORDER
    loop_of = _CONV_LOOP if conv else _GEMM_LOOP
    orders, blockings = mapping.loop_orders, mapping.loop_blockings
    tiled = [t for t in canonical if blockings[loop_of[t]][3] > 1]
    ranked = iter(sorted(tiled, key=lambda t: -orders[loop_of[t]][3]))
    return tuple(next(ranked) if t in tiled else t for t in canonical)


def tile_counts(node, tiling):
    """``(counts, l3_order)`` of a GEMM / conv ``node`` cut as ``tiling``.

    ``counts`` holds the per-dim tile counts: conv -> ``(n_y, n_x, n_k,
    n_c)``; gemm -> ``(batch.., n_m, n_n, n_k)``, the reduction count last
    and each leading batch dim one tile per element.  ``l3_order`` permutes
    the non-reduction grid dims, outermost to innermost; ``None`` asks for
    the canonical order.

    Args:
        node: The matrix op.
        tiling: Its ``MappingPoint``, or the ``GridTiling`` of a
            matrix-vector GEMM over ``(rows, reduction, features)``.
    """
    conv = is_conv2d(node)
    if isinstance(tiling, GridTiling):
        batch_dims, _ = gemm_batch_and_rows(node)
        n_m, n_k, n_n = tiling.grid
        return batch_dims + (n_m, n_n, n_k), None
    blockings = tiling.loop_blockings  # [loop][3]: the loop's DRAM tiles
    if conv:
        loops = (Loop.OY, Loop.OX, Loop.OC, Loop.IC)
        return tuple(blockings[loop][3] for loop in loops), l3_order(
            tiling, conv
        )
    loops = (Loop.OX, Loop.OC, Loop.IC)
    batch_dims, _ = gemm_batch_and_rows(node)
    counts = batch_dims + tuple(blockings[loop][3] for loop in loops)
    return counts, l3_order(tiling, conv)


def gemm_batch(anchor):
    """Batch elements the builder loops a GEMM ``anchor`` over, outside its
    mapping: every dim of its result ahead of the rows and the features,
    the batch axes of its loop space (``matrix_axes``); 1 for a conv, whose
    mapping holds its images."""
    if is_conv2d(anchor):
        return 1
    batch, _ = gemm_batch_and_rows(anchor)
    return math.prod(batch)


def block_transfers(spans, grid):
    """DMAs an operand issues over the whole grid.

    Every load is guarded on the tile's block index changing
    (``_BufferedRef.copy_in``), so the operand is fetched once per *run* of
    steps addressing the same tile.  The innermost dim it is diced by sets that
    run: every dim inner to it re-reads the tile, and so does a dim it merely
    repeats over.  Diced by nothing, it is read once and held.
    """
    tiled = [g for g in spans if grid[g] > 1]
    if not tiled:
        return 1
    inner = max(tiled)
    return math.prod(grid[:inner]) * max(1, grid[inner] // spans[inner])


def _stepped_dims(spec, grid):
    """The grid dims of more than one step the blocks of ``spec`` follow,
    over all its dims (``entry_steps``)."""
    repeat = getattr(spec, "repeat", None) or (1,) * len(spec.index_map)
    return [
        g
        for entry, held in zip(spec.index_map, repeat)
        for g, _ in entry_steps(entry, held, grid)
        if grid[g] > 1
    ]


def _guard_dims(guards):
    """The grid dims ``Pass.guards`` name."""
    return {
        d
        for dim, _, _ in guards
        for d in (dim if isinstance(dim, tuple) else (dim,))
    }


def store_guards(spec, guards, grid):
    """Which guards must a step meet for output ``spec``'s tile, written by
    a pass with ``guards``, to be stored on it?

    A tile is stored on the step it finishes on, after which the next step
    addresses another tile of it or none (``_BufferedRef.copy_out``).
    When every dim the guards name is inner to every dim the tile steps
    along, the steps of one tile are one run, which the pass writes in and
    whose last step stores it: ``()``.  Otherwise each guard must hold on
    the last step along its dims only, none of which the tile steps along
    (a chain beside a matrix op, ``PassPlanner.beside_guards``): the tile
    finishes on such a step, and the store waits for ``guards``.

    Args:
        spec: The output's ``OutputSpec``.
        guards: The ``Pass.guards`` of the last pass writing its tile.
        grid: The kernel's grid.

    Raises:
        NotImplementedError: A guard holds on other steps than the last
            along its dims, or the tile steps along a dim one names: a
            tile that finishes on a step its pass does not run on, whose
            store is not built.
    """
    stepped = _stepped_dims(spec, grid)
    guarded = [d for d in _guard_dims(guards) if grid[d] > 1]
    if all(d > g for d in guarded for g in stepped):
        return ()
    for dim, value, cond_fn in guards:
        dims = dim if isinstance(dim, tuple) else (dim,)
        steps = math.prod(grid[d] for d in dims)
        if cond_fn is not operator.eq or value != steps - 1:
            raise NotImplementedError(
                f"{spec.name}: written on grid steps other than the last "
                f"along dims {dims}; a store waiting for them is not built"
            )
    if set(guarded) & set(stepped):
        raise NotImplementedError(
            f"{spec.name}: its tile steps along a grid dim its writer runs "
            "on the last step of only; its store is not built"
        )
    return tuple(guards)


def revisit_guards(spec, grid):
    """On which of the steps output ``spec``'s tile finishes on is it
    stored, beyond its ``guards``?

    A grid dim the tile does not step along, outer to one it does, comes
    back to each tile after the others (a quantized input of a matrix op,
    which every tile of output features reads): each visit writes the tile
    whole, and only the last one's is stored.

    Returns:
        ``Pass.guards``-style ``(dim, last index, operator.eq)`` for each
        such dim of more than one step; ``()`` when there is none.
    """
    stepped = _stepped_dims(spec, grid)
    return tuple(
        (d, grid[d] - 1, operator.eq)
        for d in range(max(stepped, default=0))
        if grid[d] > 1 and d not in stepped
    )


def buffer_transfers(spec, grid):
    """DMAs buffer ``spec`` makes over the whole ``grid``: one per run of
    steps that address the same tile of it.  An output stored only on the
    last step along the dims its ``guards`` name (``store_guards``), or
    the dims that revisit its tiles (``revisit_guards``), is stored once
    per run of the grid with those dims held there."""
    guarded = _guard_dims(getattr(spec, "guards", ()))
    if isinstance(spec, OutputSpec):
        guarded |= _guard_dims(revisit_guards(spec, grid))
    grid = tuple(1 if d in guarded else size for d, size in enumerate(grid))
    repeat = getattr(spec, "repeat", None) or (1,) * len(spec.index_map)
    broadcast = getattr(spec, "is_broadcast", None) or (False,) * len(
        spec.index_map
    )
    spans = {
        grid_dim: held
        for entry, repeat_of, skipped in zip(spec.index_map, repeat, broadcast)
        if not skipped
        for grid_dim, held in entry_steps(entry, repeat_of, grid)
    }
    return block_transfers(spans, grid)


def guarded_steps(guards, grid):
    """On how many steps of ``grid`` does a pass with ``guards`` run?

    Args:
        guards: The pass's ``Pass.guards``: ``(dim, value, cond_fn)``, the
            dim a grid position or a tuple of them, tested by its
            row-major flattened index.
        grid: The kernel's grid, tiles per grid dim.
    """

    def dims_of(dim):
        return dim if isinstance(dim, tuple) else (dim,)

    guarded = sorted({d for dim, _, _ in guards for d in dims_of(dim)})
    held = 0
    for values in itertools.product(*(range(grid[d]) for d in guarded)):
        index = dict(zip(guarded, values))
        flat = {}
        for dim, _, _ in guards:
            position = 0
            for d in dims_of(dim):
                position = position * grid[d] + index[d]
            flat[dim] = position
        held += all(cond_fn(flat[dim], value) for dim, value, cond_fn in guards)
    unguarded = math.prod(grid) // math.prod(grid[d] for d in guarded)
    return unguarded * held


def step_classes(dmas, steps):
    """``(cycles, count)`` per class of step, grouped by what reloads on it.

    A DMA issued ``t`` times over ``steps`` steps lands every ``steps // t`` of
    them, so what a step owes is whatever happens to recur on it.  Those
    periods nest -- each is a suffix-product of the grid times a repeat on a
    batch dim -- so the longest one dividing a step fixes what it owes and the
    class sizes come out by subtraction.  Non-nested periods (a repeat
    somewhere other than a batch dim) have no such structure and are counted
    directly.

    Cheapest class first, and the classes always cover every step: a DMA that
    recurs on all of them may be absent, and then the steps nothing lands on
    are a class of their own owing nothing.

    Args:
        dmas: ``(cycles, transfers)`` per operand over the whole sweep.
        steps: Steps to spread them over.

    Returns:
        ``(cycles, count)`` pairs whose counts sum to ``steps``.
    """
    by_period = {1: 0.0}
    for cycles, transfers in dmas:
        period = steps // transfers
        by_period[period] = by_period.get(period, 0.0) + cycles

    periods = sorted(by_period)
    if any(b % a for a, b in zip(periods, periods[1:])):
        counts = {}
        for s in range(steps):
            owed = sum(c for p, c in by_period.items() if s % p == 0)
            counts[owed] = counts.get(owed, 0) + 1
        return sorted(counts.items())

    classes, owed = [], 0.0
    for j, period in enumerate(periods):
        owed += by_period[period]
        inner = steps // periods[j + 1] if j + 1 < len(periods) else 0
        classes.append((owed, steps // period - inner))
    return classes


def sweep_cycles(dmas, steps, compute):
    """Cycles a double-buffered sweep of ``steps`` grid steps takes.

    A guarded load makes the DRAM stream uneven, so ``step_classes`` sorts the
    steps by what reloads on each.  The two engines run concurrently, so a step
    costs whichever of them is busier.  Comparing the *totals* instead would
    let the DRAM idle of a cheap step pay for the load of an expensive one, and
    no amount of buffering can move time backwards like that.

    A tile is loaded while its predecessor computes, so the two engines are
    offset by a step and the ends do not line up: the first load overlaps
    nothing, the step computing tile 0 has no store to make yet, the one
    computing the last tile has no load left to issue, and the last store
    waits on it.  Those four are priced on their own, in place of the two
    steps the per-step charge would have spent on them.

    Args:
        dmas: ``(cycles, transfers)`` per operand over the whole grid, the
            output store first.
        steps: Grid steps the sweep runs.
        compute: Cycles one tile costs the compute engine.

    Returns:
        Cycles the sweep takes, the exposed ends included.
    """
    store = dmas[0][0]
    prologue = sum(cycles for cycles, _ in dmas[1:])
    if steps == 1:
        return prologue + compute + store

    total = sum(
        count * max(owed, compute) for owed, count in step_classes(dmas, steps)
    )

    # ``recur`` is what a step past the first reloads, ``held`` the same without
    # the store; the test is the period ``step_classes`` bucketed them under,
    # so the slots it priced and the ones unbooked below cancel exactly.
    recur = sum(c for c, t in dmas if steps // t == 1)
    held = sum(c for c, t in dmas[1:] if steps // t == 1)
    return (
        total
        - max(prologue + store, compute)  # step 0 is the prologue: no compute
        - max(recur, compute)  # step 1 has no prior tile to store
        + prologue  # prologue fetch, overlapping nothing
        + max(held, compute)  # compute tile 0 while tile 1 loads; no store
        + max(store, compute)  # compute the last tile; no load left to issue
        + store  # the last store, once that compute ends
    )


def attention_kv_last(q_block, tq, tkv, sq):
    """The last key block a causal query block attends: the one holding
    the key of its last row.  The rows of query block ``q_block`` sit at
    ``(q_block * tq) % sq`` within their head of ``sq`` rows (the GQA fold
    stacks heads along the rows, a block never straddling one).
    ``q_block`` may be a loop's SymInt."""
    return ((q_block * tq) % sq + tq - 1) // tkv


def attention_crosses(q_block, kv_block, tq, tkv, sq):
    """Whether the causal mask can drop a key of the pair of query block
    ``q_block`` and key block ``kv_block``: the block's last key lies past
    the query block's first row, placed as in ``attention_kv_last``.
    Either block may be a loop's SymInt."""
    return (q_block * tq) % sq < (kv_block + 1) * tkv - 1


def attention_mask_dyn(mask_batch, grid):
    """The dims along which the flash-attention walk moves through a mask.

    A batch dim of more than one block the explicit mask does not broadcast
    along (aligned from the right), then the query and key dims when cut into
    more than one block.  With none, every step reads the same mask tile,
    which the kernel loads once into one slot.

    Args:
        mask_batch: The mask's batch dims.  Under the GQA fold the builder
            passes the folded mask's, which it addresses; the unfolded
            mask's give the same dims along the grid.
        grid: The walk's grid: the key / value batch dims, then the query
            and key block counts.

    Returns:
        The dims as ``(mask dim, grid dim)`` pairs.
    """
    nb = len(grid) - 2
    off = nb - len(mask_batch)
    dyn = [
        (j, off + j)
        for j, size in enumerate(mask_batch)
        if size != 1 and grid[off + j] > 1
    ]
    if grid[-2] > 1:
        dyn.append((len(mask_batch), nb))
    if grid[-1] > 1:
        dyn.append((len(mask_batch) + 1, nb + 1))
    return dyn
