"""Trainium's vector kernels' pass lists: ``TrainiumVectorPlanner``, the
kernel of vector ops, and ``TrainiumPoolPlanner``, the one a max pool
opens, on the rule ``TrainiumPlanner`` (``base.py``) holds.  A kernel
around a matmul is in ``gemm.py``.
"""

import math
from dataclasses import dataclass

import torch

from voyager_compiler.codegen.node_info import (
    PERMUTE_OP_NAMES,
    is_nop,
    moved_dims,
    op_name,
    permutation,
    swaps_last_two_dims,
)
from voyager_compiler.codegen.tiling import (
    CannotFuse,
    Draft,
    GridLimits,
    GridTiling,
    PoolPassPlanner,
    Tile,
    assign_axes,
)

from ..hardware import (
    LOCAL,
    PARTITIONS,
    RMS_NORM_KMAJOR,
    ROW_OPS,
    SRAM,
    rows_cols,
)
from .base import OP_GROUP, TrainiumPlanner, as_regions
from .chunks import (
    F32,
    group_ops,
    group_tiles,
    scratch_regions,
    spread_partitions,
)

# The op group the translator names a pool pass's scratch regions by.
POOL_GROUP = "pool"
# Ops the translator runs alone, never cut across the partitions
# (``translate.Kernel._compute``).
NOT_FLAT = ("amax", "sum", "eye", "quantize_mx", "rms_norm_kmajor")
# The short names (``op_name``) of the ops that reduce each row of their
# input.
ROW_OP_NAMES = frozenset(op._schema.name.split("::")[-1] for op in ROW_OPS)


def may_cut_across_partitions(names):
    """May a kernel's tiles be cut across the partitions (``Layout.spread``
    in the translator)?  The planner (``TrainiumVectorPlanner.flat``) and
    the translator (``translate.Kernel._spread_ops``) both ask this, then
    which ops are cut so (``spread_ops``).

    Args:
        names: The short names (``op_name``) of the kernel's ops, in order,
            the views among them left out: the IR folds a view into the
            references of the ops around it.

    Returns:
        Whether no op of ``NOT_FLAT`` is among them, and no row op unless
        an RMS norm is the only op.
    """
    if any(name in NOT_FLAT for name in names):
        return False
    if not any(name in ROW_OP_NAMES for name in names):
        return True
    return list(names) == ["rms_norm"]


@dataclass(frozen=True)
class SpreadUse:
    """What ``spread_ops`` reads of one compute op of a kernel; the
    translator's ``OpUse`` carries the same fields.

    Attributes:
        flat: The op can run on its result cut across the partitions.
        rows: The buffers it holds as rows of its result.
        touched: Every on-chip buffer it reads or writes.
    """

    flat: bool
    rows: frozenset
    touched: frozenset


def spread_ops(uses, held):
    """Which ops of a kernel that may be cut across the partitions
    (``may_cut_across_partitions``) run on rows so cut: the flat ones
    (``flat``) whose rows no other op touches and none of ``held`` is --
    an op that cannot run so holds its rows against the flat ops sharing
    them, until none is left out.  The one rule the planner
    (``TrainiumVectorPlanner.row_parts``) and the translator
    (``translate.Kernel._spread_ops``) lay a kernel out by.

    Args:
        uses: Each compute op's ``SpreadUse`` (or ``OpUse``).
        held: The buffers whose rows stay on the partitions whatever the
            ops: those held on one partition and those TensorE reads.

    Returns:
        The uses of the ops that run on rows cut across the partitions.
    """
    spread = [use for use in uses if use.flat]
    while True:
        blocked = set(held)
        for use in uses:
            if use not in spread:
                blocked |= use.touched
        kept = [use for use in spread if not use.rows & blocked]
        if len(kept) == len(spread):
            return spread
        spread = kept


def rms_norm_spread_tiles(free):
    """The tiles the translator computes an RMS norm of a row cut ``free``
    elements to a partition in (``translate.Kernel._rms_norm_spread``): a
    float32 ones tile and the PSUM column the partitions' total lands in,
    the squares, each partition's sum and the rstd."""
    return {
        ("one", PARTITIONS, F32, 1, SRAM),
        ("acc", 1, F32, 2, LOCAL),
        ("sq", free, F32, 2, SRAM),
        ("ss", 1, F32, 2, SRAM),
        ("rs", 1, F32, 2, SRAM),
    }


class TrainiumVectorPlanner(TrainiumPlanner):
    """A kernel of vector ops.  Its grid tiles its loop space
    (``KernelGraph.loop_shape``).

    Attributes:
        shape: The extents the grid tiles.
        row_op: The target of the kernel's row op (a norm, a softmax), or
            ``None``.
        flat: The translator may cut a tile of the kernel across the
            partitions (``row_parts``): its ops are elementwise, or it is
            an RMS norm alone (on one row).
        stored_inputs: The kernel's stored inputs (a lookup table is not
            one), read only for a ``flat`` kernel.
        inputs: Their shapes.
        kmajor: The kernel's K-major RMS norm, or ``None``.
    """

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        ops = kernel.ops
        self.refuse_views_across_partitions(ops)
        self.shape = kernel.loop_shape
        for anchor in kernel.loop_anchors:
            self.axes[anchor] = tuple(range(len(self.shape)))
        assign_axes(kernel, ops, self.axes, self.whole_axes)
        self.row_op = next(
            (op.target for op in ops if op.target in ROW_OPS), None
        )
        self.flat = may_cut_across_partitions(
            [op_name(op) for op in ops if not is_nop(op)]
        )
        if self.flat:
            self._refuse_permutes_cut_across_partitions(ops)
        self.stored_inputs = [
            placeholder
            for placeholder in kernel.inputs
            if self.flat and placeholder not in kernel.whole
        ]
        self.inputs = [
            tuple(kernel.shapes[placeholder])
            for placeholder in self.stored_inputs
        ]
        self.kmajor = next(
            (op for op in ops if op.target is RMS_NORM_KMAJOR), None
        )

    def _refuse_permutes_cut_across_partitions(self, ops):
        """Refuse a permute among ``ops`` that moves elements of its value
        off TensorE (no swap of the last two dims) in a ``flat`` kernel:
        the translator cuts such a kernel's tiles row-major across the
        partitions (``Layout.spread``), where any reorder moves elements
        across them, which no Trainium pass does.

        Raises:
            CannotFuse: Such a permute is among ``ops``.
        """
        for op in ops:
            if op_name(op) not in PERMUTE_OP_NAMES or swaps_last_two_dims(op):
                continue
            sizes = self.kernel.shapes[op.args[0]]
            if moved_dims(permutation(op, len(sizes)), sizes):
                raise CannotFuse(
                    f"{op.name} reorders the elements of a kernel of "
                    "elementwise ops, whose tiles the translator cuts across "
                    "the partitions; laying such a kernel out in rows is not "
                    "built",
                    not_built=True,
                )

    def tile(self, tiling):
        if not isinstance(tiling, GridTiling):
            raise TypeError(f"a vector kernel is cut by a grid, not {tiling}")
        return Tile(
            tuple(self.shape),
            tuple(tiling.tile_sizes),
            tuple(range(len(self.shape))),
            tuple(tiling.grid),
        )

    def drafts(self, tile):
        return self.instruction_drafts(self.kernel.ops, tile)

    def grid_limits(self, lanes):
        """What the grid search may cut the kernel into: tiles of whole
        blocks, and every dim from the outermost one a row op, a reduction
        or a relayout needs whole kept whole.  A K-major RMS norm holds only
        the rows it normalizes whole, by their multiple, and leaves its
        columns free: the translator normalizes its tile 512 columns at a
        time (``rms_norm_kmajor_tiles``).  A kernel of elementwise ops keeps
        its rows whole when a tiling that does so fits."""
        rank = len(self.shape)
        multiples = list(self.axis_multiples(self.shape))
        held = None
        for op in self.kernel.ops:
            # An op whose first argument is a constant holds no dim whole.
            source = op.args[0] if op.args else None
            source_axes = ()
            if isinstance(source, torch.fx.Node):
                source_axes = self.axes.get(source, ())
            dims = self.reduced(op)
            if op_name(op) in PERMUTE_OP_NAMES:
                sizes = self.kernel.shapes[source]
                dims = moved_dims(permutation(op, len(sizes)), sizes)
            for dim in dims:
                axis = source_axes[dim]
                if axis is None:
                    continue
                if op.target is RMS_NORM_KMAJOR:
                    multiples[axis] = self.shape[axis]
                    continue
                held = axis if held is None else min(held, axis)
        if held is not None:
            whole_from = (held,)
        elif self.kmajor is not None:
            whole_from = (None,)
        else:
            whole_from = (rank - 1, None)
        return GridLimits(tuple(self.shape), tuple(multiples), whole_from)

    def row_parts(self, out_tile):
        """``(parts, spread)`` for an output tile ``out_tile``: the
        partitions the translator lays the kernel's tiles on, and whether it
        cuts them across them.  A flat kernel -- an RMS norm only on one
        row -- cuts its tiles evenly across the most partitions it can
        (``spread_partitions``), an operand of one element copied onto each;
        any other puts its rows on the partitions, an operand of fewer rows
        copied onto each partition its rows take.  A flat kernel spreads
        only when each stored input's tile -- its shape cut to ``out_tile``,
        a broadcast dim staying 1 -- is the output tile's size or one
        element."""
        rows, cols = rows_cols(out_tile)
        size = rows * cols
        parts = spread_partitions(size)
        uses = self._spread_uses(out_tile, size) if self.flat else []
        # The planner knows of no buffer held on one partition or read by
        # TensorE, and prices a kernel spread only when every op is.
        flat = self.flat and len(spread_ops(uses, held=())) == len(uses)
        if flat and (rows == 1 or self.row_op is None) and parts > 1:
            return parts, True
        return min(rows, PARTITIONS), False

    def _spread_uses(self, out_tile, size):
        """The ``SpreadUse`` of each of the kernel's ops but its views, for
        an output tile ``out_tile`` of ``size`` elements: flat when each
        stored input it reads (through views) has a tile -- its shape cut
        to ``out_tile``, a broadcast dim staying 1 -- of ``size`` elements
        or one; holding its result and those inputs as rows."""
        stored = {
            placeholder: shape
            for placeholder, shape in zip(self.stored_inputs, self.inputs)
        }
        uses = []
        for op in self.kernel.ops:
            if is_nop(op):
                continue
            sources = set()
            for operand in op.all_input_nodes:
                while is_nop(operand) and operand.all_input_nodes:
                    operand = operand.all_input_nodes[0]
                sources.add(operand)
            tiles = {
                source: math.prod(
                    min(d, t)
                    for d, t in zip(stored[source][::-1], out_tile[::-1])
                )
                for source in sources
                if source in stored
            }
            uses.append(
                SpreadUse(
                    all(t in (1, size) for t in tiles.values()),
                    frozenset({op.name, *(s.name for s in tiles)}),
                    frozenset({op.name, *(s.name for s in sources)}),
                )
            )
        return uses

    def regions(self, group, tile):
        """``TrainiumPlanner.regions``, laid out as ``row_parts`` says: on
        a tile cut across the partitions, an RMS norm's of a row so cut
        (``rms_norm_spread_tiles``) or the instruction's over ``row_parts``
        elements to a partition."""
        out_tile = self.tile_of(self.kernel.results[-1], tile)
        parts, spread = self.row_parts(out_tile)
        if not spread:
            return super().regions(group, tile)
        self.keep_rows_whole(group, tile)
        cols = math.prod(out_tile) // parts
        if self.row_op is not None:
            tiles = rms_norm_spread_tiles(cols)
        else:
            tiles = group_tiles(group_ops(group), cols)
        return as_regions(scratch_regions(OP_GROUP, tiles))


class TrainiumPoolPlanner(PoolPassPlanner, TrainiumPlanner):
    """A kernel that opens with an NCHW 2-D max pool: one output row on
    each partition, the ops behind it later instructions on its output
    tile."""

    def drafts(self, tile):
        pool = self.pool
        source = pool.args[0]
        draft = Draft(steps=[pool], reads=[source], units=("vector",))
        draft.writes.append((pool, pool))
        # The two tiles the translator takes each strip's vertical max in.
        in_cols = self.spec_of_input(source, tile).tile_sizes[-1]
        vertical = {("pv", in_cols, self.kernel.dtypes[source], 2, SRAM)}
        draft.regions = as_regions(scratch_regions(POOL_GROUP, vertical))
        return [draft] + self.instruction_drafts(self.later_ops, tile)
