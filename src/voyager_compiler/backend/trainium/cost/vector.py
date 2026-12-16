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
- A depthwise conv and a pool lie with their channels on the partitions,
  a ``conv2d``'s and a pool's feature maps with their positions flattened
  beside them (``channel_layouts``); VectorE runs one instruction per tap of
  the window (``windowed_busy``).
"""

import math
from collections import Counter

import numpy as np
import torch
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.tiling import (
    NO_PASS_LIST,
    CannotFuse,
    Cost,
    InputSpec,
    OpModel,
    OutputSpec,
    kernel_buffers,
    slotted_transfers,
    window_loaded_inputs,
)
from voyager_compiler.codegen.node_info import (
    is_pooling,
    kernel_inputs,
    op_name,
)
from voyager_compiler.shape_prop import get_arg_value

from ..hardware import (
    IMMEDIATE,
    PARTITIONS,
    QUANTIZE_MX,
    ROW_OPS,
    ROW_PASS_BITS,
    channel_layouts,
    computes,
    copied_tiles,
    extents,
    held_bits,
    is_depthwise,
    is_group_norm,
    layout_rows_cols,
    moved_bytes,
    mx_tiles,
    pass_ops,
    place,
    row_groups,
    rows_cols,
    spec_bits,
    sums_rows,
    target_engines,
    transfer_bytes,
)
from ..ops import RMS_NORM_KMAJOR
from ..patterns import pass_form
from ..plan.base import SQUARE_BLOCKS
from ..plan.chunks import CHUNK_FREE, STATS_FREE, position_pieces

MAX_POOL2D = torch.ops.aten.max_pool2d.default
EXPAND = torch.ops.aten.expand.default

# The limits only a vector or pool kernel's ``fit`` turns a tiling down for
# (``OpModel.refuse``).
READING_PARTITIONS_LIMIT = (
    "an operand's rows on the partitions of the output rows reading them"
)
ROW_RUNS_LIMIT = "rows past 128 moved in blocks crossing a run of 128"


def cuts_rows_mid_row(tile):
    """Does a ``tile`` laid out in rows hold more than 128 rows whose rows
    per element of its outermost row dim neither divide 128 nor are whole
    runs of 128?  Moved from rows not one HBM stride apart, the writer
    moves such a tile an element of that dim at a time, or as its whole
    runs and the rows after them cut on that dim (``_split_partial_run``),
    and an element's rows then cross a run of 128 partitions."""
    rows, _ = rows_cols(tile)
    if rows <= PARTITIONS:
        return False
    outer = next(n for n in tile[:-1] if n > 1)
    inner = rows // outer
    return PARTITIONS % inner != 0 and inner % PARTITIONS != 0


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


def _windowed_op(kernel_pass):
    """The depthwise conv or pool pass ``kernel_pass`` runs, or ``None``."""
    return next(
        (
            op
            for op in pass_ops(kernel_pass)
            if is_depthwise(op) or is_pooling(op)
        ),
        None,
    )


def windowed_busy(model, kernel_pass):
    """Each engine's busy time on one step of ``kernel_pass``, a depthwise
    conv's or a pool's (``_windowed_op``), as the writer runs it, its
    channels on the partitions: per run of 128 channels a fill of its
    padded input, then for a depthwise conv the diagonal weights made
    (an identity, then one VectorE instruction for every tap), and per
    slice of output positions of a PSUM bank
    one matmul per tap streaming the slice, and its eviction adding the
    bias; for a max pool one VectorE instruction per tap but the first and
    chunk of output positions (``position_pieces``); for a global average
    pool one sum of each channel and its scaling."""
    config = model.config
    op = _windowed_op(kernel_pass)
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    read = {
        node: getattr(spec, "spec", spec)
        for node, spec in zip(placeholders, kernel_pass.in_specs)
    }
    source = op.args[0]
    # A pad the input's load writes is a view of the loaded tile.
    while source not in read:
        source = source.args[0]
    source = read[source]
    result = kernel_pass.out_specs[0]
    result = getattr(result, "spec", result)
    out = tuple(result.tile_sizes)
    spatial = 1 if op_name(op) == "conv1d" else 2
    positions = out[-spatial:]
    halo = tuple(source.tile_sizes)
    bits = max(spec_bits(source), spec_bits(result))
    inner = math.prod(positions[1:])
    busy = Counter()
    if getattr(source, "pad", None) is not None:
        busy["vector"] += model.engine_ns(
            "vector", math.prod(halo[-spatial:]), bits
        )
    if is_depthwise(op):
        taps = math.prod(read[op.args[1]].tile_sizes[-spatial:])
        p, free = config.partitions, config.moving_free_max
        busy["gpsimd"] += model.engine_ns("vector", p, 32)
        busy["vector"] += model.engine_ns("vector", p, 32)
        busy["vector"] += model.engine_ns(
            "vector", taps * p, spec_bits(read[op.args[1]])
        )
        if get_arg_value(op, 2, "bias", None) is not None:
            busy["vector"] += model.engine_ns("vector", 1, 32)
        for _, count in position_pieces(positions, free):
            width = count * inner
            busy["tensor"] += (
                taps
                * (width + config.tensor_overhead_cycles)
                / config.frequency
            )
            busy["vector"] += model.engine_ns("vector", width, 32)
    elif op.target is MAX_POOL2D:
        taps = math.prod(_pair(get_arg_value(op, 1, "kernel_size")))
        for _, count in position_pieces(positions):
            busy["vector"] += max(1, taps - 1) * model.engine_ns(
                "vector", count * inner, bits
            )
    else:
        busy["vector"] += model.engine_ns("vector", math.prod(halo[-2:]), bits)
        busy["vector"] += model.engine_ns("vector", 1, 32)
    chunks = math.ceil(math.prod(out[:-spatial]) / PARTITIONS)
    return Counter({engine: chunks * ns for engine, ns in busy.items()})


def _group_norm(kernel_pass):
    """The group norm of feature maps ``kernel_pass`` makes, or ``None``."""
    return next((op for op in pass_ops(kernel_pass) if is_group_norm(op)), None)


def group_norm_busy(model, kernel_pass):
    """Each engine's busy time on one step of ``kernel_pass``, a group
    norm's, as the writer runs it on one image of at most 128 channels:
    each channel's statistics (a ``bn_stats`` per 512 positions, a
    ``bn_aggr``), the group membership (an ``iota``, two compares), the
    matrix averaging each group's channels and the groups' moments by two
    matmuls, each copied out of PSUM, a few instructions on the channels'
    columns (the mean square, the rstd, the scale and the shift), then
    one ``tensor_scalar`` per 2048 positions normalizing them."""
    config = model.config
    # The norm is its pass's one op: its result is the tile it normalizes.
    source = kernel_pass.out_specs[0]
    source = getattr(source, "spec", source)
    sizes = tuple(source.tile_sizes)
    channels, positions = sizes[1], math.prod(sizes[2:])
    bits = spec_bits(source)
    vector = model.engine_ns
    busy = Counter()
    for width in extents(positions, STATS_FREE):
        busy["vector"] += vector("vector", width, ROW_PASS_BITS)
    pieces = math.ceil(positions / STATS_FREE)
    busy["vector"] += vector("vector", 6 * pieces, ROW_PASS_BITS)
    busy["gpsimd"] += vector("vector", channels, 32)
    # The two compares and the matrix's copy, over the channels' columns.
    busy["vector"] += 3 * vector("vector", channels, 32)
    for moving in (channels, 2):
        busy["tensor"] += (
            moving + config.tensor_overhead_cycles
        ) / config.frequency
    # The mean square, the moments' copy, the variance and its eps, the
    # scale and the shift; the rsqrt on ScalarE.
    busy["vector"] += 6 * vector("vector", 2, 32)
    busy["scalar"] += vector("scalar", 1, 32)
    for width in extents(positions, CHUNK_FREE):
        busy["vector"] += vector("vector", width, bits)
    return busy


def _sums_rows(kernel_pass):
    """Whether ``kernel_pass`` sums every row of a tile it reads
    (``sums_rows``)."""
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    read = {
        node: getattr(spec, "spec", spec)
        for node, spec in zip(placeholders, kernel_pass.in_specs)
    }
    return any(
        op.args[0] in read
        and not isinstance(read[op.args[0]], int)
        and sums_rows(op, tuple(read[op.args[0]].tile_sizes))
        for op in pass_ops(kernel_pass)
    )


def row_sum_busy(model, kernel_pass):
    """Each engine's busy time on one step of ``kernel_pass``, a sum of every
    row of its input tile (``sums_rows``), as the writer runs it: per PSUM
    bank of columns a matmul of a ones column per run of 128 rows,
    streaming the run's columns, then a copy of the summed row out of
    PSUM."""
    config = model.config
    source = next(
        getattr(entry, "spec", entry)
        for entry in kernel_pass.in_specs
        if not isinstance(entry, int)
    )
    rows, cols = rows_cols(source.tile_sizes)
    runs = math.ceil(rows / config.partitions)
    busy = Counter()
    for width in extents(cols, config.moving_free_max):
        busy["tensor"] += (
            runs * (width + config.tensor_overhead_cycles) / config.frequency
        )
        busy["vector"] += model.engine_ns("vector", width, 32)
    return busy


def _row_groups(kernel_pass):
    """``(group, spec)`` when ``kernel_pass`` reduces groups of rows of a
    tile its kernel computes (``row_groups``; a loaded tile's is a block
    sum), the groups' size and the tile's spec; else ``None``."""
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    read = {
        node: getattr(spec, "spec", spec)
        for node, spec in zip(placeholders, kernel_pass.in_specs)
    }
    for op in pass_ops(kernel_pass):
        spec = read.get(op.args[0])
        if spec is None or isinstance(spec, (int, InputSpec)):
            continue
        sizes = tuple(spec.tile_sizes)
        group = row_groups(op, sizes)
        if group is not None and not sums_rows(op, sizes):
            return group, spec
    return None


def group_reduce_busy(model, group, spec):
    """Each engine's busy time on one step of a pass reducing groups of
    ``group`` rows of the tile of ``spec``, as the writer runs it
    (``KernelWriter.group_reduce``): per 128 columns, a TensorE transpose
    and a VectorE ``tensor_reduce`` of its PSUM per 128-row run, then per
    128 result rows a float32 transpose back and a copy out of PSUM."""
    config = model.config
    rows, cols = rows_cols(spec.tile_sizes)
    bits = spec_bits(spec)
    rate = config.fp32_transpose_rate if bits > 16 else 1
    overhead = config.tensor_overhead_cycles
    busy = Counter()
    for width in extents(cols, config.partitions):
        for length in extents(rows, config.partitions):
            busy["tensor"] += (length / rate + overhead) / config.frequency
            busy["vector"] += model.engine_ns("vector", length, bits)
        for count in extents(rows // group, config.partitions):
            busy["tensor"] += (
                count / config.fp32_transpose_rate + overhead
            ) / config.frequency
            busy["vector"] += model.engine_ns("vector", width, 32)
    return busy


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
    try:
        reads = np.broadcast_to(index, out_tile[:-1]).ravel()
    except ValueError:
        # Rows regrouped past a broadcast: no partition holds them.
        return False
    partitions = np.arange(out_rows) % PARTITIONS
    return np.array_equal(reads % PARTITIONS, partitions % rows)


def on_channel_partitions(tile, out_tile):
    """Whether each row of an operand's ``tile`` lies on the partition of
    the output tile ``out_tile`` reading it, in a kernel whose feature maps
    lie with their channels on the partitions (``channel_layouts``): a map
    of the output's tile, or a value of one element per channel (or one in
    all) broadcast along the positions, which lies as a column of one value
    per channel."""
    tile = (1,) * (len(out_tile) - len(tile)) + tuple(tile)
    if tile == tuple(out_tile):
        return True
    return math.prod(tile[2:]) == 1 and tile[0] == 1


def _computed_reads(planner, tile):
    """``(value tile, reader tile)`` of each read of a value the kernel
    computes by an elementwise op, as ``_input_reads`` lists a kernel
    input's."""
    kernel = planner.kernel
    made = [
        value
        for op in kernel.ops
        if computes(op)
        for value in kernel.values_of(op)
    ]
    return _reads(planner, tile, made)


def _input_reads(planner, tile):
    """``(operand tile, reader tile)`` of each read of a kernel input by an
    elementwise op (``_reads``)."""
    kernel = planner.kernel
    inputs = [p for p in kernel.inputs if p not in kernel.whole]
    return _reads(planner, tile, inputs)


def _reads(planner, tile, values):
    """``(operand tile, reader tile)`` of each read of ``values`` by an
    elementwise op: the tile on chip the op reads -- the value's, or that of
    the value through the relayouts between them; past an ``expand``, the
    tile it broadcasts, whatever views follow -- and the tile of the op's
    result.  A depthwise conv and a group norm read their operands by their
    own rule."""
    kernel = planner.kernel
    reads = []
    pending = [(value, value, False) for value in values]
    while pending:
        value, held, expanded = pending.pop()
        for reader in kernel.readers(value):
            if not computes(reader):
                past = expanded or reader.target is EXPAND
                pending.append((reader, held if past else reader, past))
                continue
            if is_depthwise(reader) or is_group_norm(reader):
                # Its per-channel operands lie as columns.
                continue
            result = kernel.values_of(reader)[-1]
            reads.append(
                (planner.tile_of(held, tile), planner.tile_of(result, tile))
            )
    return reads


def _moves(passes, grid, slots):
    """``(spec, transfers)`` of each buffer the sweep of ``grid`` moves
    for a kernel with pass list ``passes``, its buffers at ``slots`` slots
    each by name (``slotted_transfers``), the results first; then each
    kernel input loaded into a window of a buffer (a cat's piece,
    ``window_loaded_inputs``), once per block of its own."""
    moved = [
        spec
        for spec in kernel_buffers(passes)
        if isinstance(spec, (InputSpec, OutputSpec))
    ]
    moved.sort(key=lambda spec: isinstance(spec, InputSpec))
    moves = [
        (spec, slotted_transfers(spec, grid, slots[spec.name]))
        for spec in moved
    ]
    moves += [
        (spec, slotted_transfers(spec, grid, 1))
        for _, spec, _ in window_loaded_inputs(passes)
    ]
    return moves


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
        planner = self.make_passes
        return planner.row_parts(planner.tile(tiling))

    def fit(self, tiling):
        """The kernel's ``TrainiumPlacement`` under ``tiling`` (``place``),
        its tiles laid out as ``layout`` says; ``None`` when the tiling has
        no pass list, its buffers do not fit, the rows of a kernel input or
        of a value it computes do not lie on the partitions of the output
        rows of the op reading them (``on_reading_partitions``), or a tile
        it moves in rows the writer would cut mid-row (``cuts_rows_mid_row``,
        rows not one HBM stride apart), the reason recorded
        (``OpModel.refuse``)."""
        planner = self.make_passes
        try:
            passes = planner(tiling)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        tile = planner.tile(tiling)
        on_partitions = on_reading_partitions
        if planner.channels_first:
            on_partitions = on_channel_partitions
        if not all(
            on_partitions(tuple(read), tuple(reader))
            for read, reader in _input_reads(planner, tile)
        ):
            return self.refuse(READING_PARTITIONS_LIMIT)
        if not planner.channels_first and not all(
            on_reading_partitions(tuple(read), tuple(reader))
            for read, reader in _computed_reads(planner, tile)
        ):
            return self.refuse(READING_PARTITIONS_LIMIT, not_built=True)
        parts, spread = planner.row_parts(tile)
        grid = tile.grid
        # A tile laid with its channels on the partitions moves by its own
        # rule (``channel_transfer``).
        try:
            layouts = channel_layouts(passes)
        except CannotFuse as refusal:
            return self.refuse(refusal.reason, refusal.not_built)
        if not spread and any(
            tuple(spec.tile_sizes) not in layouts
            and cuts_rows_mid_row(tuple(spec.tile_sizes))
            and not planner.rows_one_stride_apart(spec)
            for spec in kernel_buffers(passes)
            if isinstance(spec, (InputSpec, OutputSpec))
        ):
            return self.refuse(ROW_RUNS_LIMIT)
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
            if _windowed_op(kernel_pass) is not None:
                busy.update(windowed_busy(model, kernel_pass))
                continue
            if _sums_rows(kernel_pass):
                busy.update(row_sum_busy(model, kernel_pass))
                continue
            grouped = _row_groups(kernel_pass)
            if grouped is not None:
                busy.update(group_reduce_busy(model, *grouped))
                continue
            if _group_norm(kernel_pass) is not None:
                busy.update(group_norm_busy(model, kernel_pass))
                continue
            busy.update(model.transpose_busy(kernel_pass))
            entries = [
                getattr(entry, "spec", entry)
                for entry in kernel_pass.in_specs + kernel_pass.out_specs
                if not isinstance(entry, int)
            ]
            share = max(math.prod(spec.tile_sizes) for spec in entries) / full
            bits = max(spec_bits(spec) for spec in entries)
            names = {op_name(op) for op in pass_ops(kernel_pass)}
            if names == {"slice"}:
                # A pass of slices alone copies a window into the buffer it
                # writes, a cat's piece (``KernelWriter`` ``tensor_copy``).
                priced.append(("vector", share, bits))
                continue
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
        moves = _moves(passes, grid, placement.slots)
        layouts = channel_layouts(passes)
        rows, cols = max(
            (layout_rows_cols(spec.tile_sizes, layouts) for spec, _ in moves),
            key=math.prod,
        )
        parts, spread = planner.row_parts(planner.tile(tiling))
        if spread:
            rows, cols = parts, rows * cols // parts
        steps = math.prod(grid)
        stores = sum(
            count * model.store_copies(spec)
            for spec, count in moves
            if isinstance(spec, OutputSpec)
        )
        busy, in_turn = self.busy(passes, rows, cols, spread)
        busy["scalar"] += model.store_issue_ns(stores, steps)
        compute = sum(busy.values()) if in_turn else max(busy.values())
        transfer = self.transfer(tiling)
        store = sum(
            model.transfer_ns(transfer(spec, False), False)
            for spec, _ in moves
            if isinstance(spec, OutputSpec)
        )
        dmas = [(store, moves[0][1])] + [
            (model.transfer_ns(transfer(spec, True), True), count)
            for spec, count in moves
            if isinstance(spec, InputSpec)
        ]
        scalars = self.scalar_loads(passes)
        if scalars:
            dmas.append((model.transfer_ns(scalars, True), 1))
        latency = model.sweep_ns(dmas, steps, compute)
        moved = moved_bytes(moves, transfer) + transfer_bytes(scalars)
        return model.with_taken_copies(
            Cost(latency * model.config.frequency, moved), self.node
        )

    def scalar_loads(self, passes):
        """The kernel's loads of its one-element HBM operands, as
        ``TrainiumModel.buffer_transfer`` describes them: each loaded once
        onto every partition, before the sweep, as the writer does
        (``KernelWriter._scalar_column``); a constant the instructions take
        as an immediate (``IMMEDIATE``) is not loaded."""
        inputs = kernel_inputs(self.node)
        scalars = {
            entry
            for kernel_pass in passes
            for entry in kernel_pass.in_specs
            if isinstance(entry, int)
            and inputs[entry].value.numel() == 1
            and IMMEDIATE not in inputs[entry].meta
        }
        return [
            (PARTITIONS, 1, held_bits(inputs[entry].value.dtype), 1)
            for entry in sorted(scalars)
        ]

    def transfer(self, tiling):
        """``transfer(spec, load)``: one transfer of a buffer the sweep of
        ``tiling`` moves (``TrainiumModel.buffer_transfer``), the tiles laid
        out as ``layout`` says, a tile read beside tiles of more rows copied
        onto their partitions (``copied_tiles``)."""
        model = self.model
        planner = self.make_passes
        passes = planner(tiling)
        layouts = channel_layouts(passes)
        mx = mx_tiles(passes)
        shapes = planner.kernel_shapes
        parts, spread = planner.row_parts(planner.tile(tiling))
        copies = copied_tiles(passes, parts if spread else None)

        grid = planner.tile(tiling).grid

        def transfer(spec, load):
            shape = tuple(spec.tile_sizes)
            cut = parts if spread and math.prod(shape) > 1 else None
            if not load:
                if shape in layouts:
                    return model.channel_transfer(spec, layouts)
                return model.buffer_transfer(
                    spec, spec.shape, mx, load, spread=cut
                )
            # A load that moves its input (named after the input and the
            # moved value) lands the tile of the moved value
            # (``InputSpec.landed``), read from the input as stored.
            full = shapes.get(spec.name) or shapes[spec.source]
            if shape in layouts:
                return model.channel_transfer(spec, layouts, full, grid)
            copied = copies.get(shape, 1)
            return model.buffer_transfer(
                spec.landed or spec, full, mx, load, copied, cut, grid
            )

        return transfer


class TrainiumPool(OpModel):
    """A kernel an NCHW 2-D max pool or a global average pool opens, its
    feature maps laid with their channels on the partitions and their
    positions flattened beside them (``channel_layouts``).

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

    def fit(self, tiling):
        """The kernel's ``TrainiumPlacement`` under ``tiling`` (``place``)
        when it has a pass list and its buffers fit, else ``None``, the
        reason recorded (``OpModel.refuse``)."""
        try:
            passes = self.make_passes(tiling)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        return place(self, passes, self.make_passes.tile(tiling).grid)

    def cost(self, tiling, placement, bound=math.inf):
        """The tile sweep in TensorE cycles, and its DRAM bytes: each step
        loads its input's halo, runs the pool (``windowed_busy``) and the
        instructions behind it, and stores its output tile.  ``placement``
        and ``bound`` are the contract's: the price is always exact."""
        model = self.model
        passes = self.make_passes(tiling)
        grid = self.make_passes.tile(tiling).grid
        layouts = channel_layouts(passes)
        output = passes[0].out_specs[0]
        output = getattr(output, "spec", output)
        rows, cols = layout_rows_cols(output.tile_sizes, layouts)
        bits = spec_bits(output)
        steps = math.prod(grid)
        busy = windowed_busy(model, passes[0])
        behind = [
            (engine, 1.0, bits)
            for kernel_pass in passes[1:]
            for op in pass_ops(kernel_pass)
            if computes(op)
            for engine in target_engines(op.target)
        ]
        busy.update(model.passes_busy(behind, rows, cols))
        moves = _moves(passes, grid, placement.slots)
        stores = sum(
            count for spec, count in moves if isinstance(spec, OutputSpec)
        )
        busy["scalar"] += model.store_issue_ns(stores, steps)

        shapes = self.make_passes.kernel_shapes

        def transfer(spec, load):
            if tuple(spec.tile_sizes) in layouts:
                if not load:
                    return model.channel_transfer(spec, layouts)
                return model.channel_transfer(
                    spec, layouts, shapes[spec.name], grid
                )
            rows, cols = rows_cols(spec.tile_sizes)
            return [(rows, cols, spec_bits(spec), 1)]

        store = sum(
            model.transfer_ns(transfer(spec, False), False)
            for spec, _ in moves
            if isinstance(spec, OutputSpec)
        )
        dmas = [(store, moves[0][1])] + [
            (model.transfer_ns(transfer(spec, True), True), count)
            for spec, count in moves
            if isinstance(spec, InputSpec)
        ]
        latency = model.sweep_ns(dmas, steps, max(busy.values()))
        return model.with_taken_copies(
            Cost(
                latency * model.config.frequency, moved_bytes(moves, transfer)
            ),
            self.node,
        )
