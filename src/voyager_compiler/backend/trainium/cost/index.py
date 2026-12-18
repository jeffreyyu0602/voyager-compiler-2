"""Trainium's gathers: the fit and cost of a kernel of one gather
(``TrainiumGather``), built by ``bufferize/index.py`` from its pass list
(``plan/index.py``).

A step loads its block of positions, one to a partition; an ``index``
counts its negative positions from the end in three VectorE instructions
on that column (``(p < 0)``, times the rows, added to ``p``); the indirect
DMA then moves one row of the table per position into the output tile,
and the tile is stored.
"""

import math

from voyager_compiler.codegen.tiling import (
    NO_PASS_LIST,
    CannotFuse,
    Cost,
    OpModel,
    slotted_transfers,
)

from ..hardware import (
    layout_rows_cols,
    moved_bytes,
    place,
    spec_bits,
    transfer_bytes,
)

# The VectorE instructions counting a step's negative positions from the
# end of the rows: a compare, a multiply and an add, each over one column.
WRAP_INSTRUCTIONS = 3
# A position's element width on chip: an int32.
POSITION_BITS = 32
# A column of shifts, as VectorE computes it: float32.
SHIFT_BITS = 32


class TrainiumGather(OpModel):
    """A kernel of one gather: each step loads its positions, moves the
    rows they name into its output tile and stores the tile.

    Attributes:
        node: The kernel.
        make_passes: Its ``TrainiumGatherPlanner``.
        model: The ``TrainiumModel``.
        space: ``TrainiumModel.grid_space``.
        key: ``None``: a grid search is not shared.
        limits: What the grid search may cut it into.
    """

    key = None

    def __init__(self, node, planner, model):
        self.node = node
        self.make_passes = planner
        self.model = model
        self.space = model.grid_space
        self.limits = planner.grid_limits(self.space.lanes)

    def fit(self, tiling):
        """The kernel's ``TrainiumPlacement`` under ``tiling`` (``place``);
        ``None`` when the tiling has no pass list or its buffers do not
        fit, the reason recorded (``OpModel.refuse``)."""
        try:
            plan = self.make_passes.plan(tiling)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        return place(self, plan)

    def cost(self, tiling, placement, bound=math.inf):
        """The tile sweep in TensorE cycles, and its DRAM bytes: per step
        the positions' load, the wrap's instructions, the indirect DMA of
        one row per position and the store.  The gather waits on the
        positions and the store on the gather, so a step's DMAs run one
        after another.  ``placement`` and ``bound`` are the contract's: the
        price is always exact."""
        model = self.model
        planner = self.make_passes
        (gather,) = planner(tiling)
        grid = planner.tile(tiling).grid
        positions = next(s for s in gather.in_specs if not isinstance(s, int))
        (out,) = gather.out_specs
        count = math.prod(positions.tile_sizes)
        cols = math.prod(out.tile_sizes) // count
        # The positions as the fit laid them out, one to a partition; the
        # gathered rows and the stored tile each a row per position.
        positions_load = [
            (
                *layout_rows_cols(positions, placement.plan.layouts),
                POSITION_BITS,
                1,
            )
        ]
        rows = [(count, cols, spec_bits(out), 1)]
        step = model.transfer_ns(positions_load, True)
        if planner.wraps:
            step += WRAP_INSTRUCTIONS * model.engine_ns("vector", 1, SHIFT_BITS)
        step += 2 * model.transfer_ns(rows, False)
        steps = math.prod(grid)
        latency = steps * step + model.config.dram_access_latency
        moves = [
            (spec, slotted_transfers(spec, grid, placement.slots[spec.name]))
            for spec in (positions, out)
        ]
        transfers = {positions.name: positions_load, out.name: rows}
        moved = moved_bytes(moves, lambda spec, _: transfers[spec.name])
        gathered = steps * transfer_bytes(rows)
        frequency = model.config.frequency
        return model.with_taken_copies(
            Cost(latency * frequency, moved + gathered), self.node
        )
