"""The pass list of a gather Trainium moves itself
(``config.is_kernel_move``): the rows of a table at positions
(``embedding``, ``index``).

It is one pass on the DMA queues over a grid of row blocks: a step loads a
block of positions, one to a partition, gathers the rows they name from
the table in HBM into an SBUF tile by an indirect DMA and stores the tile.
An ``index`` counts a negative position from the end of the rows, as torch
does, in VectorE instructions on the positions tile before its DMA; an
``embedding`` takes no negative position.
"""

import torch
from torch.fx import Graph

from voyager_compiler.codegen.tiling import (
    CannotFuse,
    GridLimits,
    GridTiling,
    InputSpec,
    OutputSpec,
    Pass,
    ScratchSpec,
    Tile,
)

from ..hardware import PARTITIONS
from .record import KernelPlan

EMBEDDING = torch.ops.aten.embedding.default
INDEX = torch.ops.aten.index.Tensor
GATHERS = (EMBEDDING, INDEX)
# The unit a pass of DMAs alone runs on, as the kernel table names it.
DMA_UNIT = "dma"
# The scratch tile a step counts its negative positions from the end
# through: the rows each position moves by, in float32.
SHIFT = "shift"
# The rows the float32 shift of the wrap counts exactly: every integer
# below 2**24 is a float32.
MAX_WRAP_ROWS = 2**24


def gathered_table(op):
    """``(table, positions)`` of gather ``op``: the tensor whose leading
    dim's rows it reads and the positions it reads them at.

    Raises:
        NotImplementedError: An ``index`` by several index tensors, or by
            one along another dim than the first, or by a boolean mask.
    """
    if op.target is EMBEDDING:
        return op.args[0], op.args[1]
    table, indices = op.args[:2]
    if len(indices) != 1 or indices[0] is None:
        raise NotImplementedError(
            f"{op.name}: an index by several index tensors or along a dim "
            "other than the first is not lowered on Trainium"
        )
    (positions,) = indices
    if positions.value.dtype == torch.bool:
        raise NotImplementedError(
            f"{op.name}: an index by a boolean mask is not lowered on Trainium"
        )
    return table, positions


class TrainiumIndexPlanner:
    """What a kernel of one index op shares: its one op, its grid and its
    tile.

    Attributes:
        kernel: The ``KernelGraph``.
        config: The ``TrainiumConfig``.
        op: The index op.
        extents: The dims the grid tiles.
        wraps: The op counts a negative position from the end of the rows
            (an ``index``; torch rejects one in an ``embedding``).
    """

    def __init__(self, kernel, config):
        if len(kernel.ops) != 1:
            raise CannotFuse(
                "an op beside an index op in its kernel", not_built=True
            )
        self.kernel = kernel
        self.config = config
        (self.op,) = kernel.ops
        self.wraps = self.op.target is not EMBEDDING

    def tiling_key(self, tiling):
        """What the list of ``tiling`` depends on: the whole grid tiling."""
        return tiling

    def tile(self, tiling):
        """``tiling`` as a ``Tile``, every extent a grid dim."""
        if not isinstance(tiling, GridTiling):
            raise TypeError(f"an index op is cut by a grid, not {tiling}")
        return Tile(
            self.extents,
            tuple(tiling.tile_sizes),
            tuple(range(len(self.extents))),
            tuple(tiling.grid),
        )

    def __call__(self, tiling):
        """The kernel's one pass under ``tiling``.

        Raises:
            CannotFuse: ``tiling`` has no pass list.
        """
        return (self._pass(self.tile(tiling)),)

    def plan(self, tiling):
        """The ``KernelPlan`` of ``tiling``: its one pass, no form.

        Raises:
            CannotFuse: ``tiling`` has no pass list.
        """
        return KernelPlan(
            passes=self(tiling), grid=tuple(tiling.grid), forms=(None,)
        )

    def _graph(self):
        """The pass's graph: the op on one placeholder per kernel input."""
        graph = Graph()
        env = {
            p: graph.placeholder(self.kernel.names[p])
            for p in self.kernel.inputs
        }
        graph.output(graph.node_copy(self.op, env.__getitem__))
        return graph

    def check_wrap_exact(self, rows):
        """Raise unless the wrap counts negative positions from the end of
        ``rows`` rows exactly, its shift a float32 (``MAX_WRAP_ROWS``); an
        op that does not wrap passes.

        Raises:
            NotImplementedError: The op wraps over ``MAX_WRAP_ROWS`` rows
                or more.
        """
        if self.wraps and rows >= MAX_WRAP_ROWS:
            raise NotImplementedError(
                f"{self.op.name}: an index along a dim of "
                f"{rows} rows, {MAX_WRAP_ROWS} or more, is not lowered on "
                "Trainium: its negative positions are counted from the end "
                "in float32"
            )

    def wrap_regions(self, count):
        """``Pass.scratch`` of a step of ``count`` positions: when the op
        counts a negative position from the end, the column of the rows
        each position moves by, in float32, as an engine takes a per-row
        operand (exact below 2**24 rows); else none."""
        if not self.wraps:
            return ()
        shift = ScratchSpec((count, 1), torch.float32, name=SHIFT)
        return ((SHIFT, shift),)

    def positions_spec(self, positions, sizes, grid_dims):
        """The tile of the positions, ``sizes`` of them along grid dims
        ``grid_dims``, one position to a partition (the builder lays it out
        so)."""
        kernel = self.kernel
        return InputSpec(
            tuple(sizes),
            tuple(grid_dims),
            (False,) * len(sizes),
            name=kernel.names[positions],
            dtype=kernel.dtypes[positions],
            logical_dtype=kernel.logical[positions],
        )


class TrainiumGatherPlanner(TrainiumIndexPlanner):
    """A kernel of one gather, ``embedding`` or ``index``: the rows of the
    table's leading dim at a block of positions per step.

    The grid steps the positions' dims, then the dims of a table row; a
    step takes at most a partition's worth of positions along their last
    dim and one along each other, and a row whole, or a block of its
    columns when a row is one dim.

    Attributes:
        table: The table's placeholder, which the kernel reads whole.
        positions: The positions' placeholder.
        lead: The positions' dims.
        row: The dims of a table row.
    """

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        table, positions = gathered_table(self.op)
        self.table, self.positions = table, positions
        self.lead = tuple(kernel.shapes[positions])
        self.row = tuple(kernel.shapes[table][1:])
        if not self.lead:
            raise NotImplementedError(
                f"{self.op.name}: a gather at one 0-d position is not "
                "lowered on Trainium"
            )
        self.extents = self.lead + self.row
        self.check_wrap_exact(kernel.shapes[table][0])

    def grid_limits(self, lanes):
        """What the grid search may cut the kernel into: one position along
        each positions dim but the last, at most a partition's worth along
        the last, and a row whole unless it is one dim.

        Args:
            lanes: The grid space's lanes; unused.
        """
        lead = len(self.lead)
        largest = {d: 1 for d in range(lead - 1)}
        largest[lead - 1] = PARTITIONS
        whole_from = (None,) if len(self.row) == 1 else (lead,)
        return GridLimits(
            self.extents,
            (1,) * len(self.extents),
            whole_from=whole_from,
            largest=largest,
        )

    def _pass(self, tile):
        kernel, op = self.kernel, self.op
        lead = len(self.lead)
        sizes = tile.sizes
        positions = self.positions_spec(
            self.positions, sizes[:lead], range(lead)
        )
        out = OutputSpec(
            kernel.shapes[op],
            tuple(sizes),
            tuple(range(len(sizes))),
            kernel.dtypes[op],
            name="out",
            result=0,
            logical_dtype=kernel.logical[op],
        )
        in_specs = tuple(
            kernel.inputs.index(self.table) if p is self.table else positions
            for p in kernel.inputs
        )
        return Pass(
            self._graph(),
            in_specs,
            (out,),
            units=(DMA_UNIT,),
            scratch=self.wrap_regions(sizes[lead - 1]),
        )
