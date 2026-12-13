"""Trainium's vector ops and pools: the fit and cost of a kernel of vector
ops (``TrainiumVector``) and of one an NCHW 2-D max pool opens
(``TrainiumPool``), both built by the shared builders from their pass
lists (``plan/vector.py``).

- A vector op makes its passes over the tile 128 rows at a time, on ScalarE
  for a transcendental and on VectorE otherwise; a K-major RMS norm squares
  its blocks on ScalarE, sums them across the partitions on TensorE and
  scales them on VectorE, 512 columns at a time (``rms_norm_kmajor_busy``).
- A vector kernel lays its tile out as the writer does
  (``TrainiumVectorPlanner.row_parts``): a flat one -- elementwise ops whose
  operands are each the result's size or one element, or an RMS norm alone
  on one row -- cuts the tile in row-major order across the partitions and
  runs on every one, a norm summing its partitions' squares by a
  ones-matmul (``rms_norm_spread_busy``); any other puts its rows on the
  partitions, an operand of fewer rows copied onto each partition the op's
  rows take, row ``p % rows`` onto partition ``p``.  An engine reads an
  operand on the partition it writes, so a tiling whose operand rows do not
  lie there (``on_reading_partitions``) does not fit.
- A 2-D max pool puts one output row on each partition: partition ``p``
  holds the ``kH`` input rows output row ``p`` reads side by side on its
  free axis, loaded as one strip, and VectorE takes ``kH - 1`` vertical
  then ``kW - 1`` horizontal maxes.
"""

import math
from collections import Counter

import numpy as np
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.tiling import (
    NO_PASS_LIST,
    CannotFuse,
    Cost,
    InputSpec,
    OpModel,
    OutputSpec,
    buffer_transfers,
    kernel_buffers,
)
from voyager_compiler.shape_prop import get_arg_value

from ..hardware import (
    PARTITIONS,
    QUANTIZE_MX,
    ROW_OPS,
    ROW_PASS_BITS,
    computes,
    extents,
    moved_bytes,
    mx_tiles,
    pass_ops,
    place,
    rows_cols,
    spec_bits,
    target_engines,
)
from ..ops import RMS_NORM_KMAJOR
from ..patterns import pass_form
from ..plan.base import SQUARE_BLOCKS

# The limits only a vector or pool kernel's ``fit`` turns a tiling down for
# (``OpModel.refuse``).
READING_PARTITIONS_LIMIT = (
    "an operand's rows on the partitions of the output rows reading them"
)
POOL_ROWS_LIMIT = "a max pool's output rows on the partitions"


def rms_norm_kmajor_busy(model, rows, cols, hidden):
    """Each engine's busy time on a K-major RMS norm of a ``rows x cols``
    tile, ``rows`` stacking blocks of ``hidden``, the normalized dim, on
    the partitions.  Per ``hidden`` rows and 512 columns: ScalarE squares
    ``SQUARE_BLOCKS`` 128-row blocks an instruction, TensorE sums them
    across the partitions by a ones-matmul per block accumulating into
    PSUM, VectorE takes the mean square plus ``eps`` and ScalarE its
    ``rsqrt``, then VectorE scales each block by it and the weight.
    VectorE first copies the weight to float32 columns, once."""
    config = model.config
    blocks = math.ceil(hidden / config.partitions)
    busy = Counter()
    for w in extents(cols, config.moving_free_max):
        for n in extents(blocks, SQUARE_BLOCKS):
            busy["scalar"] += model.engine_ns("scalar", n * w, 32)
        busy["tensor"] += (
            blocks * (w + config.tensor_overhead_cycles) / config.frequency
        )
        busy["vector"] += model.engine_ns("vector", w, 32)
        busy["scalar"] += model.engine_ns("scalar", w, 32)
        busy["vector"] += blocks * model.engine_ns("vector", w, ROW_PASS_BITS)
    lead = math.ceil(rows / hidden)
    busy = Counter({engine: lead * ns for engine, ns in busy.items()})
    busy["vector"] += model.engine_ns("vector", blocks, 32)
    return busy


def rms_norm_spread_busy(model, free):
    """Each engine's busy time on an RMS norm of a row cut ``free`` elements
    to a partition: ScalarE squares each partition's elements, summing
    them on the way, TensorE totals the sums onto every partition by a
    ones-matmul, VectorE takes the mean square plus ``eps``, ScalarE its
    rsqrt, and VectorE scales the row by it and the weight.  Each waits on
    the one before."""
    config = model.config
    return Counter(
        {
            "scalar": model.engine_ns("scalar", free, ROW_PASS_BITS)
            + model.engine_ns("scalar", 1, ROW_PASS_BITS),
            "tensor": (1 + config.tensor_overhead_cycles) / config.frequency,
            "vector": model.engine_ns("vector", 1, ROW_PASS_BITS)
            + model.engine_ns("vector", free, ROW_PASS_BITS),
        }
    )


def on_reading_partitions(tile, out_tile):
    """Whether each row of an operand's ``tile`` lies on the partition of
    every row of the output tile ``out_tile`` of the vector op reading it, as
    the writer lays it out: a tile of fewer rows than the partitions
    the output takes copied onto each, row ``p % rows`` onto partition
    ``p`` (the writer's ``REPLICATED`` layout), any other with row ``j`` on
    partition ``j % 128``.  Only a tile broadcast along the output's rows
    can miss."""
    rows, out_rows = rows_cols(tile)[0], rows_cols(out_tile)[0]
    if rows == 1 or rows >= out_rows:
        return True
    index = np.arange(rows).reshape(tile[:-1])
    reads = np.broadcast_to(index, out_tile[:-1]).ravel()
    partitions = np.arange(out_rows) % PARTITIONS
    return np.array_equal(reads % PARTITIONS, partitions % rows)


def _input_reads(planner, tile):
    """``(operand tile, reader tile)`` of each read of a kernel input: the
    tile of the value an op reads -- the input, or the input through the
    relayouts between them -- and the tile of the op's result."""
    kernel = planner.kernel
    reads = []
    pending = [p for p in kernel.inputs if p not in kernel.whole]
    while pending:
        value = pending.pop()
        for reader in kernel.readers(value):
            if not computes(reader):
                pending.append(reader)
                continue
            result = kernel.values_of(reader)[-1]
            reads.append(
                (planner.tile_of(value, tile), planner.tile_of(result, tile))
            )
    return reads


def _moves(passes, grid):
    """``(spec, transfers)`` of each buffer the sweep of ``grid`` moves
    for a kernel with pass list ``passes``, the results first."""
    moved = [
        spec
        for spec in kernel_buffers(passes)
        if isinstance(spec, (InputSpec, OutputSpec))
    ]
    moved.sort(key=lambda spec: isinstance(spec, InputSpec))
    return [(spec, buffer_transfers(spec, grid)) for spec in moved]


def _output_tile(passes):
    """The tile of the last result of a kernel with pass list
    ``passes``."""
    outputs = [
        spec for spec in kernel_buffers(passes) if isinstance(spec, OutputSpec)
    ]
    return tuple(max(outputs, key=lambda spec: spec.result).tile_sizes)


class TrainiumVector(OpModel):
    """A kernel of vector ops: each step makes the instructions of its
    pass list over the tile.

    Attributes:
        node: The kernel.
        make_passes: Its ``TrainiumVectorPlanner``.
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

    def layout(self, tiling):
        """``(parts, spread)`` the kernel's tiles lie as under ``tiling``
        (``TrainiumVectorPlanner.row_parts``)."""
        out_tile = _output_tile(self.make_passes(tiling))
        return self.make_passes.row_parts(out_tile)

    def fit(self, tiling):
        """The kernel's ``TrainiumPlacement`` under ``tiling`` (``place``),
        its tiles laid out as ``layout`` says; ``None`` when the tiling has
        no pass list, its buffers do not fit, or a kernel input's rows do
        not lie on the partitions of the output rows of the op reading them
        (``on_reading_partitions``), the reason recorded
        (``OpModel.refuse``)."""
        planner = self.make_passes
        try:
            passes = planner(tiling)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        tile = planner.tile(tiling)
        if not all(
            on_reading_partitions(tuple(read), tuple(reader))
            for read, reader in _input_reads(planner, tile)
        ):
            return self.refuse(READING_PARTITIONS_LIMIT)
        parts, spread = planner.row_parts(_output_tile(passes))
        grid = tile.grid
        return place(self, passes, grid, parts, spread)

    def busy(self, passes, rows, cols, spread):
        """Each engine's busy time on one step of ``passes`` over a ``rows
        x cols`` tile, and whether its instructions run one after another:
        an RMS norm of a row cut across the partitions
        (``rms_norm_spread_busy``).  Any other op makes its engines' passes
        over the share of the tile's columns its pass's tiles cover, at its
        pass's widest element; a ``quantize_mx`` is priced by
        ``quantize_mx_busy``, a K-major RMS norm by ``rms_norm_kmajor_busy``,
        and a pass whose ops are one instruction (``patterns.pass_form``) as
        one pass of its engine; a transpose on TensorE is priced by
        ``TrainiumModel.transpose_busy``."""
        model = self.model
        ops = [op for kernel_pass in passes for op in pass_ops(kernel_pass)]
        if spread and any(op.target in ROW_OPS for op in ops):
            return rms_norm_spread_busy(model, cols), True
        full = max(
            math.prod(spec.tile_sizes) for spec in kernel_buffers(passes)
        )
        priced = []
        busy = Counter()
        for kernel_pass in passes:
            busy.update(model.transpose_busy(kernel_pass))
            entries = [
                getattr(entry, "spec", entry)
                for entry in kernel_pass.in_specs + kernel_pass.out_specs
                if not isinstance(entry, int)
            ]
            share = max(math.prod(spec.tile_sizes) for spec in entries) / full
            bits = max(spec_bits(spec) for spec in entries)
            if pass_form(kernel_pass) is not None:
                # The ops are one instruction, a pass of its engine.
                (engine,) = kernel_pass.units
                priced.append((engine, share, bits))
                continue
            for op in pass_ops(kernel_pass):
                if op.target is QUANTIZE_MX:
                    busy.update(model.quantize_mx_busy(rows, cols))
                elif op.target is RMS_NORM_KMAJOR:
                    hidden = entries[0].tile_sizes[-2]
                    busy.update(rms_norm_kmajor_busy(model, rows, cols, hidden))
                elif computes(op):
                    width = bits
                    if op.target in ROW_OPS:
                        width = max(bits, ROW_PASS_BITS)
                    priced += [
                        (engine, share, width)
                        for engine in target_engines(op.target)
                    ]
        busy.update(model.passes_busy(priced, rows, cols))
        return busy, False

    def cost(self, tiling, placement, bound=math.inf):
        """The tile sweep in TensorE cycles, and its DRAM bytes, the tile
        laid out as ``layout`` says.  ``placement`` and ``bound`` are the
        contract's: the price is always exact."""
        model = self.model
        planner = self.make_passes
        passes = planner(tiling)
        grid = planner.tile(tiling).grid
        moves = _moves(passes, grid)
        rows, cols = max(
            (rows_cols(spec.tile_sizes) for spec, _ in moves), key=math.prod
        )
        parts, spread = planner.row_parts(_output_tile(passes))
        if spread:
            rows, cols = parts, rows * cols // parts
        steps = math.prod(grid)
        stores = sum(
            count for spec, count in moves if isinstance(spec, OutputSpec)
        )
        busy, in_turn = self.busy(passes, rows, cols, spread)
        busy["scalar"] += model.store_issue_ns(stores, steps)
        compute = sum(busy.values()) if in_turn else max(busy.values())
        mx = mx_tiles(passes)
        shapes = planner.kernel_shapes

        def dma_ns(spec, load):
            full = shapes[spec.name] if load else spec.shape
            cut = spread and math.prod(spec.tile_sizes) > 1
            return model.buffer_dma_ns(spec, full, mx, load, parts, cut)

        store = sum(
            dma_ns(spec, False)
            for spec, _ in moves
            if isinstance(spec, OutputSpec)
        )
        dmas = [(store, moves[0][1])] + [
            (dma_ns(spec, True), count)
            for spec, count in moves
            if isinstance(spec, InputSpec)
        ]
        latency = model.sweep_ns(dmas, steps, compute)
        return Cost(latency * model.config.frequency, moved_bytes(moves))


class TrainiumPool(OpModel):
    """A kernel an NCHW 2-D max pool opens, one output row per partition:
    partition ``p`` holds output row ``p``'s ``kH`` input rows side by
    side, so a tile has at most a partition's worth of output rows.

    Attributes:
        node: The kernel.
        make_passes: Its ``TrainiumPoolPlanner``.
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

    def _strips(self, passes):
        """``(rows, cols, in_cols, kernel, bits)`` of the pool's pass, the
        first of ``passes``: the output tile as rows and columns, the
        halo's columns, ``(kH, kW)`` and the element width."""
        pool_pass = passes[0]
        (pool,) = pass_ops(pool_pass)
        halo, output = pool_pass.in_specs[0], pool_pass.out_specs[0]
        rows, cols = rows_cols(output.tile_sizes)
        kernel = _pair(get_arg_value(pool, 1, "kernel_size"))
        bits = max(spec_bits(halo), spec_bits(output))
        return rows, cols, halo.tile_sizes[-1], kernel, bits

    def fit(self, tiling):
        """The kernel's ``TrainiumPlacement`` under ``tiling`` (``place``)
        when it has a pass list, the output rows fit the partitions and its
        buffers fit, its input laid out as strips (``kH`` input rows per
        output row), else ``None``, the reason recorded
        (``OpModel.refuse``)."""
        try:
            passes = self.make_passes(tiling)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        rows, _, in_cols, (kh, _), _ = self._strips(passes)
        if rows > self.model.config.partitions:
            return self.refuse(POOL_ROWS_LIMIT)
        grid = self.make_passes.tile(tiling).grid
        halo = passes[0].in_specs[0].name
        return place(self, passes, grid, strips={halo: (rows, kh * in_cols)})

    def cost(self, tiling, placement, bound=math.inf):
        """The tile sweep in TensorE cycles, and its DRAM bytes: each step
        loads its strips, takes the pool's maxes, runs the instructions
        behind it and stores its output tile.  ``placement`` and ``bound``
        are the contract's: the price is always exact."""
        model = self.model
        passes = self.make_passes(tiling)
        grid = self.make_passes.tile(tiling).grid
        rows, cols, in_cols, (kh, kw), bits = self._strips(passes)
        steps = math.prod(grid)
        busy = Counter()
        busy["vector"] += (kh - 1) * model.engine_ns("vector", in_cols, bits)
        busy["vector"] += (kw - 1) * model.engine_ns("vector", cols, bits)
        behind = [
            (engine, 1.0, bits)
            for kernel_pass in passes[1:]
            for op in pass_ops(kernel_pass)
            if computes(op)
            for engine in target_engines(op.target)
        ]
        busy.update(model.passes_busy(behind, rows, cols))
        moves = _moves(passes, grid)
        dmas = [
            (
                model.dma_ns(
                    rows * (kh if isinstance(spec, InputSpec) else 1),
                    spec.tile_sizes[-1],
                    spec_bits(spec),
                ),
                count,
            )
            for spec, count in moves
        ]
        latency = model.sweep_ns(dmas, steps, max(busy.values()))
        return Cost(latency * model.config.frequency, moved_bytes(moves))
