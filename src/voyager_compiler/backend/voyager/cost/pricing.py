"""What a Voyager kernel's passes cost, priced from its pass list.

Each pass by the unit that runs it, from what it streams (``pass_streams``
on the vector or matrix-vector unit, ``array_pass_streams`` for a pass on
the systolic array no mapping tiled) priced on the bank layout
(``pass_cycles``), each DMA (``hardware_config.dram_cycles``), and where
a vector half riding a matrix pass meets it (``riding_feeds``).  The tile
search's models time a kernel's program from these terms
(``step_program``) and give each pass its terms (``Cost.passes``), which
the reporting estimator times as stamped on the pass's dispatch.
"""

import functools
import itertools
import math
import operator
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.bufferize.ops import padded_load_block
from voyager_compiler.codegen.node_info import (
    PERMUTE_OP_NAMES,
    VIEW_OP_NAMES,
    get_dtype_width,
    is_nop,
    is_relayout_op,
    moved_dims,
    node_dtype_bits,
    op_name,
    permutation,
    reduced_dims,
    require_allocation,
    tensor_alloc_bytes,
    weight_transforms,
    window_read_tail,
)
from voyager_compiler.codegen.tiling import (
    CannotFuse,
    Loop,
    ScratchSpec,
    Window,
    entry_steps,
    kernel_buffers,
    scratch_slot_moves,
    window_of,
    window_stored_outputs,
)
from voyager_compiler.hardware_config import dram_cycles
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.ops.layout import (
    NCHW_TO_NHWC,
    NHWC_OP_VARIANTS,
    unproject,
)
from voyager_compiler.shape_prop import get_arg_value

from ..banks import (
    Phase,
    Stream,
    phase_cycles,
    planned_bank_shares,
    slot_layouts,
)
from ..stages import REDUCER_OPS, TILED, fetch_mode
from ..units import MATRIX, MVM, PE_LATENCY, VECTOR_UNIT

# Cycles a pass costs the vector unit whatever it holds: params, instruction
# issue and pipeline fill/drain.  Fixed per pass, so a tile too small to
# amortise it is dominated by overhead.  A vector half riding the systolic
# array pays it too: its first row still fills the pipeline before its
# first store, and its last store drains before its done.
KERNEL_LAUNCH_OVERHEAD = 64

# The elements fetch 0's transpose buffer holds: its rows are
# ``min(VECTOR_UNIT_WIDTH, 1024 / OC_DIMENSION, OC_DIMENSION)``.  The same
# for every build: a literal in the RTL (``MAX_BUFSIZE``,
# ``src/vector_unit/VectorFetch.h`` line 14) and in the toolchain
# (``BUFSIZE``, ``toolchain/VectorOps.h`` line 175), outside any
# configuration ``#if``.
_TRANSPOSE_BUFFER_ELEMENTS = 1024


def tiled_fetch_cycles(config):
    """How many cycles does fetch 0 take per output vector in tiled mode?

    The fetch fills its transpose buffer, then drains it, one after the
    other (``VectorFetch::feed_data_0``, ``src/vector_unit/VectorFetch.h``).
    With ``C`` the build's ``OC_DIMENSION`` (``pe_array_size[1]``) and
    ``B`` the buffer's rows (``_TRANSPOSE_BUFFER_ELEMENTS``), the fill reads
    ``C`` source rows of ``B`` elements, one request each, in the beats of
    a scratchpad bank port that ``B`` values of the vector unit's dtype
    take (``vector_fetch_0_num_beats``, ``toolchain/VectorOps.h``), whatever
    dtype the permute reads (``plan.vector.permutable_dtypes``), and the
    drain pushes ``B * C / vector_lanes`` vectors, one a cycle.  On
    Sphinx (``C`` = 64 lanes, bf16, a 32-byte port): 64 reads and 16 drain
    cycles per 16 vectors, 5 cycles a vector, as the RTL ran it.

    Args:
        config: The ``AcceleratorConfig``.
    """
    pack = config.pe_array_size[1]
    lanes = config.vector_lanes
    rows = min(lanes, _TRANSPOSE_BUFFER_ELEMENTS // pack, pack)
    row_bytes = rows * get_dtype_width(config.vector_unit_dtype) / 8
    beats = math.ceil(row_bytes / config.scratchpad_bytes_per_cycle)
    vectors = rows * pack // lanes
    return (pack * beats + vectors) / vectors


# Cycles a read stream loses each time consecutive requests move to another
# scratchpad bank.  The SoC's read masters take their responses in order, so
# the fabric holds a request to a new bank until every outstanding response
# from the previous one has returned -- one round trip, measured 8 cycles on
# the Sphinx SoC (requests resume once the in-flight beats drain).
BANK_SWITCH_CYCLES = 8

# The internal passes the toolchain runs for an expanded op
# (``toolchain/LayerNorm.h``, ``toolchain/RMSNorm.h``,
# ``toolchain/Softmax.h``), each as what its fetches read and what it
# writes: ``INPUT`` is every read of the kernel pass that is no parameter of
# the op, ``WEIGHT`` and ``BIAS`` the op's parameters, ``OUTPUT`` the
# pass's results, and any other key the region of that key the planner
# keeps between internal passes (``Pass.scratch``): a statistic of one
# value per row, or the layer norm's normalized tile.
INPUT, WEIGHT, BIAS, OUTPUT = "input", "weight", "bias", "output"
_LAYER_NORM = (
    ((INPUT,), "mean"),
    ((INPUT, "mean"), "variance"),
    ((INPUT, "mean", "variance"), "normalized"),
    (("normalized", WEIGHT, BIAS), OUTPUT),
)
_RMS_NORM = (
    ((INPUT,), "mean_square"),
    ((INPUT, "mean_square", WEIGHT), OUTPUT),
)
_SOFTMAX = (
    ((INPUT,), "max"),
    ((INPUT, "max"), "sum"),
    ((INPUT, "max", "sum"), OUTPUT),
)
# A ``quantize_mx`` that groups its scales along another axis than the last
# first reduces each block's maximum into its scales in a pass of its own,
# which the quantize pass reads back (``push_mx_scale_pass``); that pass
# writes only the codes.
SCALES, CODES = "scales", "codes"
_MX_SCALE_PASS = (((INPUT,), SCALES), ((INPUT, SCALES), CODES))
_INTERNAL_STREAMS = {
    "softmax": _SOFTMAX,
    "_softmax": _SOFTMAX,
    "log_softmax": _SOFTMAX,
    "_log_softmax": _SOFTMAX,
    "layer_norm": _LAYER_NORM,
    "rms_norm": _RMS_NORM,
}
# Where each expanded op takes the parameters its last internal pass
# fetches, as ``(key, argument position)``; the key is also the argument's
# keyword.
_PARAMETERS = {
    "layer_norm": ((WEIGHT, 2), (BIAS, 3)),
    "rms_norm": ((WEIGHT, 2),),
}
# What an internal pass writes that is not a tile: one value per row, or
# one MX scale per block.
_NOT_TILES = frozenset(
    {"mean", "variance", "mean_square", "max", "sum", SCALES}
)
_GEMM_OPS = frozenset(
    {"linear", "matmul", "linear_mx", "matmul_mx", "conv2d", "conv2d_mx"}
)
_POOL_OPS = frozenset(
    {
        "max_pool2d",
        "avg_pool2d",
        "adaptive_avg_pool2d",
        "_adaptive_avg_pool2d",
    }
)
MATRIX_UNITS = frozenset({MATRIX, MVM})
# The mapping levels of a nest, L1 and L2 (level 0 is the PE).
_L1, _L2 = 1, 2
# The loops a partial sum is reduced over: an output is final only once they
# have all run.
_REDUCTION_LOOPS = (Loop.FX, Loop.FY, Loop.IC)
# Accumulator banks a double-buffered accumulator alternates between.
DOUBLE_BUFFERED_BANKS = 2


def record_writes(record_bits: int, beat: int) -> float:
    """Write cycles per record of ``record_bits`` on a ``beat``-byte bus,
    averaged over the alignment cycle: one per beat-sized word, two where
    the record starts mid-beat and the bus splits the word."""
    nbytes = math.ceil(record_bits / 8)
    words = math.ceil(nbytes / beat)
    period = math.lcm(nbytes, beat) // nbytes
    split = sum(1 for g in range(period) if (g * nbytes) % beat)
    return words * (period + split) / period


def bank_walk(ranges, bank_size):
    """Scratchpad bank switches a read stream makes walking ``ranges``, byte
    ``(lo, hi)`` pairs in fetch order: one whenever a range starts in a bank
    other than the one the previous range ended in, plus the boundaries a
    range straddles.  Returns ``(switches, first bank, last bank)``."""
    switches = 0
    first = last = None
    for lo, hi in ranges:
        lo_bank, hi_bank = int(lo // bank_size), int((hi - 1) // bank_size)
        switches += hi_bank - lo_bank
        if last is not None and lo_bank != last:
            switches += 1
        if first is None:
            first = lo_bank
        last = hi_bank
    return switches, first, last


@functools.lru_cache(maxsize=16384)
def strided_bank_walk(loops, width, bank_size, offset=0):
    """Bank walk of an affine request nest, without expanding every fetch.

    ``loops`` contains ``(count, byte_stride)`` pairs, outermost first;
    each leaf fetches ``width`` bytes. Preserve rewinds, broadcasts and
    strides that skip banks. A monotone nest can collapse to one range
    only when consecutive requests cannot skip an entire bank. Cache the
    summaries because tiling candidates repeatedly use the same geometry.
    """
    span = width
    monotone = True
    for count, stride in reversed(loops):
        if count > 1:
            monotone &= span <= stride < span + bank_size
            span += (count - 1) * stride
    first = int(offset // bank_size)
    last = int((offset + span - 1) // bank_size)
    if first == last or monotone:
        return last - first, first, last

    count, stride = loops[0]
    if stride == 0:
        switches, first, last = strided_bank_walk(
            loops[1:], width, bank_size, offset
        )
        return count * switches + (count - 1) * (first != last), first, last

    switches = 0
    first = last = None
    for i in range(count):
        inner, start, end = strided_bank_walk(
            loops[1:], width, bank_size, offset + i * stride
        )
        switches += inner + (last is not None and last != start)
        if first is None:
            first = start
        last = end
    return switches, first, last


@functools.lru_cache(maxsize=65536)
def strided_range_bytes(loops, width, low, high, offset=0):
    """How many bytes of an affine request nest's fetches lie in the byte
    range ``[low, high)``?

    ``loops`` holds ``(count, byte_stride)`` pairs, outermost first, with
    non-negative strides; each leaf fetches ``width`` bytes, the first from
    byte ``offset``.  A fetch made twice (a zero stride) counts twice.
    Only the sub-nests straddling an end of the range are expanded.
    Cached: a tile search walks the same geometry many times.
    """
    span = width + sum((count - 1) * stride for count, stride in loops)
    if offset >= high or offset + span <= low:
        return 0.0
    if low <= offset and offset + span <= high:
        return float(width * math.prod(count for count, _ in loops))
    if not loops:
        return float(min(high, offset + width) - max(low, offset))
    count, stride = loops[0]
    if stride == 0:
        return count * strided_range_bytes(loops[1:], width, low, high, offset)
    return sum(
        strided_range_bytes(loops[1:], width, low, high, offset + i * stride)
        for i in range(count)
    )


def _bits(spec):
    """Bits one element of buffer ``spec`` takes on chip."""
    return get_dtype_width(spec.logical_dtype or spec.dtype)


def _sizes(entry):
    """The sizes a pass reads or writes through spec entry ``entry``."""
    spec, window = window_of(entry)
    return tuple(window.sizes if window else spec.tile_sizes)


def _elements(entry):
    """Elements a pass reads or writes through spec entry ``entry``."""
    return math.prod(_sizes(entry))


def _walked(entry, columns):
    """Elements a vector pass walks through spec entry ``entry``: a window
    cutting rows of other than whole vectors of ``columns`` (the build's
    ``OC_DIMENSION``) off its buffer's rows walks each row as whole
    vectors (``Planner._pad_rows``)."""
    spec, window = window_of(entry)
    sizes = _sizes(entry)
    if window is None or not sizes or sizes[-1] == spec.tile_sizes[-1]:
        return math.prod(sizes)
    return math.prod(sizes[:-1]) * math.ceil(sizes[-1] / columns) * columns


def _ops(kernel_pass):
    """The ops of a pass, by name, ``getitem``s left out."""
    return [
        op_name(node)
        for node in kernel_pass.graph.nodes
        if node.op == "call_function" and op_name(node) != "getitem"
    ]


def _tiles(kernel_pass):
    """The spec entries of a pass that name a buffer: its reads, a whole
    operand left out, then its writes."""
    reads = [e for e in kernel_pass.in_specs if not isinstance(e, int)]
    return reads, list(kernel_pass.out_specs)


def _expanded_op(kernel_pass):
    """Which op of ``kernel_pass`` does the toolchain run in internal
    passes of its own, and what is their table (``_INTERNAL_STREAMS``,
    ``_MX_SCALE_PASS``)?  ``(None, None)`` when the pass is one hardware
    pass."""
    for node in kernel_pass.graph.nodes:
        if node.op != "call_function":
            continue
        name = op_name(node)
        if name in _INTERNAL_STREAMS:
            return node, _INTERNAL_STREAMS[name]
        if name == "quantize_mx":
            # The toolchain names the block axis on the quantize's operand
            # (``needs_mx_scale_pass``, ``toolchain/Common.h``).
            rank = _value_rank(kernel_pass, node.args[0])
            axes = get_arg_value(node, 2, "axes")
            if any(axis % rank != rank - 1 for axis in axes):
                return node, _MX_SCALE_PASS
    return None, None


def internal_passes(kernel_pass):
    """The hardware passes the vector unit runs for ``kernel_pass``, each as
    whether it writes a tile: an expanded op's own (three for a softmax,
    four for a layer norm, two for an RMS norm), a scale pass ahead of a
    ``quantize_mx`` that groups its scales along another axis than the
    last, and one for anything else, which writes nothing when the pass
    ends in the reducer."""
    _, table = _expanded_op(kernel_pass)
    if table is not None:
        return tuple(written not in _NOT_TILES for _, written in table)
    names = _ops(kernel_pass)
    if names and names[-1] in REDUCER_OPS:
        return (False,)
    return (True,)


def _ends_in_accumulator(kernel_pass):
    """Does ``kernel_pass``, which ends in a reduction, fold its operand's
    leading dims, on the accumulator, rather than its last dims, on the
    reducer (``stages.reduces_trailing_dims``)?"""
    last = [
        node
        for node in kernel_pass.graph.nodes
        if node.op == "call_function" and op_name(node) != "getitem"
    ][-1]
    rank = _value_rank(kernel_pass, last.args[0])
    dims = reduced_dims(last, rank)
    return dims != list(range(rank - len(dims), rank))


def _placeholder_entry(kernel_pass, operand):
    """Which spec entry of ``kernel_pass`` does graph value ``operand``
    read, through views?  ``None`` for one no placeholder holds."""
    while isinstance(operand, torch.fx.Node) and is_nop(operand):
        operand = operand.args[0]
    if not isinstance(operand, torch.fx.Node) or operand.op != "placeholder":
        return None
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    return kernel_pass.in_specs[placeholders.index(operand)]


def _value_tile(kernel_pass, value):
    """The tile sizes of graph value ``value`` of ``kernel_pass``: its
    spec entry's for a placeholder, the shape a view names (its restated
    tile) for a view; ``None`` for any other value."""
    if value.op == "placeholder":
        placeholders = [
            n for n in kernel_pass.graph.nodes if n.op == "placeholder"
        ]
        return _sizes(kernel_pass.in_specs[placeholders.index(value)])
    if op_name(value) in VIEW_OP_NAMES:
        return tuple(value.args[1])
    return None


def _value_rank(kernel_pass, value):
    """The rank of graph value ``value`` of ``kernel_pass``: its tile's
    (``_value_tile``), none for a kernel input passed whole, and for an op
    the pass computes its widest operand's, which its result keeps."""
    if value.op == "placeholder":
        placeholders = [
            n for n in kernel_pass.graph.nodes if n.op == "placeholder"
        ]
        if isinstance(kernel_pass.in_specs[placeholders.index(value)], int):
            return 0
    sizes = _value_tile(kernel_pass, value)
    if sizes is not None:
        return len(sizes)
    return max(
        _value_rank(kernel_pass, operand) for operand in value.all_input_nodes
    )


def reads_tiled(kernel_pass, config):
    """Does fetch 0 of vector pass ``kernel_pass`` read in tiled mode: is
    the pass's first op, behind views, a permute that moves elements and
    that fetch 0 reads swapping the last two dims (``stages.fetch_mode``)?
    """
    for node in kernel_pass.graph.nodes:
        if node.op != "call_function" or op_name(node) in VIEW_OP_NAMES:
            continue
        if op_name(node) not in PERMUTE_OP_NAMES:
            return False
        sizes = _value_tile(kernel_pass, node.args[0])
        if sizes is None:
            return False
        order = permutation(node, len(sizes))
        return bool(moved_dims(order, sizes)) and (
            fetch_mode(order, sizes, config.pe_array_size[1]) == TILED
        )
    return False


def vector_pass_phases(kernel_pass, config):
    """What does each internal pass of vector pass ``kernel_pass`` stream?

    Over the pass's lane groups of ``vector_lanes`` values (a row of other
    than whole vectors walked as whole vectors, ``_walked``), a fetch makes
    the bus beats a lane group of its operand takes, again for every lane
    group (a broadcast operand is fetched anew per lane group), except an
    operand of one value per row, which is fetched once per row.  A
    statistic region is read and written once per row; the data output
    takes ``record_writes`` per lane group, each MX block scale it writes
    (``_block_scales``) one access, and any other result its bytes over
    the bus.  Which internal pass reads and writes what follows the
    toolchain (``_INTERNAL_STREAMS``, ``_MX_SCALE_PASS``); any other pass
    is one internal pass that reads every operand and writes every result,
    or, ending in a reduction, one value per row of the reducer's, or the
    accumulator's result (of leading dims) in ``record_writes`` per lane
    group of it.

    An internal pass's own cycles are its lane groups at the unit's rate: a
    lane group costs the greater of its read cycles, the bus beats its
    widest operand streamed per lane group is fetched in or fetch 0's
    tiled-mode rate (``reads_tiled``), and its write cycles at one
    scratchpad bank port (``lane_group_cycles``); a pass that writes no
    tile (a reduction, a statistic) runs at the read rate.

    Args:
        kernel_pass: A ``Pass`` the vector unit runs alone.
        config: The ``AcceleratorConfig``.

    Returns:
        One ``Phase`` per internal pass (``internal_passes``), in order.
    """
    reads, writes = _tiles(kernel_pass)
    lanes = config.vector_lanes
    beat = max(1, round(config.scratchpad_bytes_per_cycle))
    entries = reads + writes
    columns = config.pe_array_size[1]
    elements = max((_walked(entry, columns) for entry in entries), default=0)
    groups = math.ceil(elements / lanes)
    widest = max(entries, key=_elements, default=None)
    row = _sizes(widest)[-1] if widest is not None and _sizes(widest) else 1
    # A one-element read (a carried count) is fetched once, not per lane
    # group, so it sets no lane group's read rate.
    streamed = [entry for entry in reads if _elements(entry) > 1]
    read_bits = max(
        (_bits(window_of(entry)[0]) for entry in streamed), default=0
    )
    values = max(writes, key=_elements) if writes else None
    scales = _block_scales(kernel_pass, writes, values)
    # Any other result (a CSR's values, indices and row pointers) leaves as
    # a stream of its own bytes, not a write per lane group.
    others = [e for e in writes if e is not values and e not in scales]
    write_bits = _bits(window_of(values)[0]) if values else 0
    read_cycles, write_cycles = lane_group_cycles(
        read_bits,
        write_bits,
        len(scales),
        reads_tiled(kernel_pass, config),
        config,
    )

    def phase(writes_tile, reads, written):
        # ``reads`` and ``written``: (buffer, beats) of each fetch and store.
        # A store into a tile the pass also fetches meets the fetch on one
        # bank port at once (``Planner.stages_in_place``): the two take
        # turns, one stream of both's beats, so the pass runs at half rate.
        fetched = [[buffer, beats] for buffer, beats in reads]
        first_fetch = {}
        for stream in fetched:
            first_fetch.setdefault(stream[0], stream)
        stored = []
        for buffer, beats in written:
            if buffer in first_fetch:
                first_fetch[buffer][1] += beats
            else:
                stored.append([buffer, beats])
        streams = tuple(Stream(b, n) for b, n in fetched + stored)
        own = groups * max(read_cycles, write_cycles if writes_tile else 0.0)
        return Phase(streams, own)

    def fetches(entry):
        if row > 1 and _sizes(entry) and _sizes(entry)[-1] == 1:
            # Broadcast along the innermost loop: fetched once per row.
            return _elements(entry)
        spec = window_of(entry)[0]
        return groups * math.ceil(lanes * _bits(spec) / 8 / beat)

    def stores(entry):
        return groups * record_writes(lanes * _bits(window_of(entry)[0]), beat)

    def accumulated(entry):
        # The accumulator pushes one vector of lanes per value it folds
        # (``Accumulator::run_accumulation``), which the output controller
        # writes whole (``VectorUnit::send_outputs``).
        vectors = math.ceil(_elements(entry) / lanes)
        return vectors * record_writes(lanes * _bits(window_of(entry)[0]), beat)

    def name(entry):
        return window_of(entry)[0].name

    def streamed(entry):
        bits = _elements(entry) * _bits(window_of(entry)[0])
        return math.ceil(bits / 8 / beat)

    other_writes = [(name(e), streamed(e)) for e in others]
    op, table = _expanded_op(kernel_pass)
    if table is None:
        fetched = [(name(e), fetches(e)) for e in reads]
        if internal_passes(kernel_pass) == (False,):
            if _ends_in_accumulator(kernel_pass):
                written = [(name(e), accumulated(e)) for e in writes]
            else:
                written = [(name(e), _elements(e)) for e in writes]
            return (phase(False, fetched, written),)
        written = [(name(values), stores(values))] if values else []
        written += [(name(e), _elements(e)) for e in scales]
        return (phase(True, fetched, written + other_writes),)

    parameters = {}
    for key, position in _PARAMETERS.get(op_name(op), ()):
        argument = get_arg_value(op, position, key, None)
        entry = _placeholder_entry(kernel_pass, argument)
        if entry is not None and not isinstance(entry, int):
            parameters[key] = entry
    inputs = [e for e in reads if e not in parameters.values()]
    regions = dict(kernel_pass.scratch)

    def statistics(region):
        # A statistic region holds its value across a lane group.
        if region is None:
            return elements // max(row, 1)
        return math.prod(region.tile_sizes) // lanes

    def read_streams(key):
        if key == INPUT:
            return [(name(e), fetches(e)) for e in inputs]
        if key in parameters:
            return [(name(parameters[key]), fetches(parameters[key]))]
        if key == SCALES:
            return [(name(e), fetches(e)) for e in scales]
        region = regions.get(key)
        buffer = region.name if region is not None else f"{op.name}.{key}"
        if key in _NOT_TILES:
            return [(buffer, statistics(region))]
        bits = _bits(region) if region is not None else _bits(values)
        beats = math.ceil(lanes * bits / 8 / beat)
        return [(buffer, groups * beats)]

    def written_streams(key):
        if key == OUTPUT:
            out = [(name(values), stores(values))]
            return (
                out + [(name(e), _elements(e)) for e in scales] + other_writes
            )
        if key == CODES:
            return [(name(values), stores(values))] + other_writes
        if key == SCALES:
            return [(name(e), _elements(e)) for e in scales]
        region = regions.get(key)
        buffer = region.name if region is not None else f"{op.name}.{key}"
        if key in _NOT_TILES:
            return [(buffer, statistics(region))]
        bits = _bits(region) if region is not None else _bits(values)
        return [(buffer, groups * record_writes(lanes * bits, beat))]

    return tuple(
        phase(
            written not in _NOT_TILES,
            [s for key in read_keys for s in read_streams(key)],
            written_streams(written),
        )
        for read_keys, written in table
    )


def _block_scales(kernel_pass, writes, values):
    """Which of ``writes``, the results of ``kernel_pass`` beside its data
    result ``values``, are block scales: one per block of ``values``,
    shaped as ``values`` with each dim the same or shrunk by a block size
    one of the pass's ops takes (its ``block_size`` argument)?"""
    block_sizes = set()
    for node in kernel_pass.graph.nodes:
        schema = getattr(node.target, "_schema", None)
        if node.op != "call_function" or schema is None:
            continue
        names = [argument.name for argument in schema.arguments]
        if "block_size" in names:
            position = names.index("block_size")
            size = get_arg_value(node, position, "block_size")
            if size:
                block_sizes.add(size)
    data = _sizes(values) if values is not None else ()
    scales = []
    for entry in writes:
        sizes = _sizes(entry)
        if entry is values or len(sizes) != len(data) or sizes == data:
            continue
        if all(
            d == s or any(d == s * b for b in block_sizes)
            for d, s in zip(data, sizes)
        ):
            scales.append(entry)
    return scales


def lane_group_cycles(read_bits, write_bits, scale_writes, tiled, config):
    """How many cycles does one lane group of a vector pass take at the
    unit's own rate?  ``(read cycles, write cycles)``: the bus beats its
    widest operand of ``read_bits`` is fetched in, at one scratchpad bank
    port, or when fetch 0 reads in tiled mode (``tiled``) its
    ``tiled_fetch_cycles`` if more; and the writes of its data of
    ``write_bits`` (split by the bus where a record ends mid-beat) plus
    one per block scale, ``scale_writes`` of them; ``write_bits`` 0 for a
    pass that writes no tile."""
    lanes = config.vector_lanes
    bytes_per_cycle = config.scratchpad_bytes_per_cycle
    beat = max(1, round(bytes_per_cycle))
    read_cycles = math.ceil(lanes * read_bits / 8 / bytes_per_cycle)
    if tiled:
        read_cycles = max(read_cycles, tiled_fetch_cycles(config))
    write_cycles = 0.0
    if write_bits:
        write_cycles = record_writes(lanes * write_bits, beat) + scale_writes
    return read_cycles, write_cycles


def internal_pass_starts(kernel_pass, streams, layouts):
    """When does each internal pass of ``kernel_pass`` start, as a fraction
    of the pass's run, averaged over the slot layouts ``layouts`` it meets
    (``placement_layouts``)?  Each internal pass is a launch of its own,
    with parameters of its own, and runs its phase of ``streams`` (the
    pass's ``pass_streams``) on each layout (``banks.phase_cycles``).
    ``(0.0,)`` for a pass the vector unit runs as one launch: a GEMV, a
    pool, or a pass on another unit too."""
    names = set(_ops(kernel_pass))
    if set(kernel_pass.units) != {"vector"} or names & (_GEMM_OPS | _POOL_OPS):
        return (0.0,)
    per_layout = [
        [phase_cycles(phase, shares) for phase in streams.phases]
        for shares in layouts
    ]
    cycles = [
        sum(column) / len(per_layout) + KERNEL_LAUNCH_OVERHEAD
        for column in zip(*per_layout)
    ]
    total = sum(cycles)
    starts, elapsed = [], 0.0
    for internal in cycles:
        starts.append(elapsed / total)
        elapsed += internal
    return tuple(starts)


def _element_strides(shape):
    """Element strides of a contiguous tensor of ``shape``, per dimension."""
    return tuple(math.prod(shape[dim + 1 :]) for dim in range(len(shape)))


def _pool_window(node, in_hw, out_hw):
    """``(kernel, stride, dilation)`` pairs of pool ``node`` whose input and
    output span ``in_hw`` and ``out_hw``.  An adaptive pool's window and
    stride are its input extent over its output's."""
    if "adaptive" in op_name(node):
        kernel = (in_hw[0] // out_hw[0], in_hw[1] // out_hw[1])
        return kernel, kernel, (1, 1)
    kernel = _pair(get_arg_value(node, 1, "kernel_size"))
    stride = get_arg_value(node, 2, "stride", [])
    stride = _pair(stride) if stride else kernel
    dilation = (1, 1)
    if "max_pool" in op_name(node):
        dilation = _pair(get_arg_value(node, 4, "dilation", 1))
    return kernel, stride, dilation


def _pool_output_rows_columns(pool, in_hw):
    """The output rows and columns pool ``pool`` makes of a tile of
    ``in_hw`` rows and columns: an adaptive pool's output size, else what
    its windows cover, with the padding its own op names (none when a halo
    load pads).  Read off the op, not the tile its pass writes, which a
    view behind the pool may name in another shape."""
    if "adaptive" in op_name(pool):
        return tuple(_pair(get_arg_value(pool, 1, "output_size")))
    kernel, stride, dilation = _pool_window(pool, in_hw, None)
    padding = _pair(get_arg_value(pool, 3, "padding", 0))
    return tuple(
        (size + 2 * pad - step * (taps - 1) - 1) // jump + 1
        for size, pad, step, taps, jump in zip(
            in_hw, padding, dilation, kernel, stride
        )
    )


def _pool_fetch_ranges(tile, strides, out_hw, window, chunk, bits):
    """Byte ranges a pool tile's fetches read, in the order the vector unit
    issues them: output position, then channel chunk, then the window row by
    row.  ``tile`` and ``strides`` are per logical ``(N, C, H, W)`` axis, the
    strides in elements of the tile's own layout.  A chunk is one read where
    channels are innermost (NHWC, the layout the hardware runs); in any
    other layout its channels are read one by one."""
    batch, channels, _, _ = tile
    s_n, s_c, s_h, s_w = strides
    h_out, w_out = out_hw
    (kh, kw), (sh, sw), (dh, dw) = window
    for n, oy, ox, c0, ky, kx in itertools.product(
        range(batch),
        range(h_out),
        range(w_out),
        range(0, channels, chunk),
        range(kh),
        range(kw),
    ):
        y = oy * sh + ky * dh
        x = ox * sw + kx * dw
        first = n * s_n + c0 * s_c + y * s_h + x * s_w
        width = min(chunk, channels - c0)
        if s_c == 1:
            reads = [(first, width)]
        else:
            reads = [(first + c * s_c, 1) for c in range(width)]
        for element, count in reads:
            lo = element * bits // 8
            yield lo, lo + math.ceil(count * bits / 8)


@functools.lru_cache(maxsize=None)
def _pool_bank_switches(tile, strides, out_hw, window, chunk, bits, bank_size):
    """Bank switches of ``_pool_fetch_ranges``, cached: the tiling search
    and the report price the same tile geometries again and again."""
    ranges = _pool_fetch_ranges(tile, strides, out_hw, window, chunk, bits)
    switches, _, _ = bank_walk(ranges, bank_size)
    return switches


def pool_pass_streams(kernel_pass, config):
    """What does a pool's pass stream?  One lane group fetched per window
    tap and output group, its own cycles those fetches plus the bank
    switches of a window that straddles a bank boundary -- a
    ``BANK_SWITCH_CYCLES`` round trip less the fetch's beats after its
    first -- and its output leaving per lane group on a port of its own
    behind the fetch; one launch."""
    pool = next(
        node
        for node in kernel_pass.graph.nodes
        if node.op == "call_function" and op_name(node) in _POOL_OPS
    )
    reads, writes = _tiles(kernel_pass)
    halo, out = reads[0], writes[0]
    # The pool may read a window of its buffer: it fetches the window's
    # elements at the buffer's strides.
    buffer = window_of(halo)[0]
    nhwc = pool.target in NHWC_OP_VARIANTS.values()
    dims = NCHW_TO_NHWC if nhwc else None
    in_tile = _sizes(halo)
    strides = _element_strides(tuple(buffer.tile_sizes))
    operand = pool.args[0]
    if op_name(operand) in VIEW_OP_NAMES:
        # The pool reads another unit's tile through a view, a GEMM's
        # ``[1, rows * columns, C]`` as rows and columns; the pass graph
        # states the view at the tile (``PassPlanner.restate``).  Fetch 0's
        # tiled mode addresses ``y * X * K + x * K + k``
        # (``VectorFetch::send_request_0``, mode 1), the bytes of the
        # row-major tile, so the view moves nothing.
        in_tile = tuple(operand.args[1])
        strides = _element_strides(in_tile)
    tile = unproject(in_tile, dims)
    out_hw = _pool_output_rows_columns(pool, tile[2:])
    window = _pool_window(pool, tile[2:], out_hw)
    (kh, kw), _, _ = window
    lanes = config.vector_lanes
    bits = _bits(buffer)
    bytes_per_cycle = config.scratchpad_bytes_per_cycle
    groups = math.ceil(_elements(out) * kh * kw / lanes)
    per_group = math.ceil(lanes * bits / 8 / bytes_per_cycle)
    beat = max(1, round(bytes_per_cycle))
    switch_cycles = 0
    if config.scratchpad_bank_bytes:
        chunk = config.accumulator_lanes
        switches = _pool_bank_switches(
            tile,
            unproject(strides, dims),
            out_hw,
            window,
            chunk,
            bits,
            config.scratchpad_bank_bytes,
        )
        fetch_beats = math.ceil(chunk * bits / 8 / beat)
        switch_cycles = switches * max(1, BANK_SWITCH_CYCLES + 1 - fetch_beats)
    out_groups = math.ceil(_elements(out) / lanes)
    streams = (
        Stream(buffer.name, groups * per_group),
        Stream(
            window_of(out)[0].name,
            out_groups * record_writes(lanes * _bits(window_of(out)[0]), beat),
        ),
    )
    own = groups * per_group + switch_cycles
    return PassStreams((Phase(streams, own),), 1)


def gemv_operands(kernel_pass):
    """What does a matrix-vector GEMM's pass compute: ``(output features,
    reduction, bits a weight element is fetched at)``?  Its first read is
    the activation, its second the weight tile."""
    reads, _ = _tiles(kernel_pass)
    activation, weight = reads[0], reads[1]
    reduction = window_of(activation)[0].tile_sizes[-1]
    features = _elements(weight) // reduction
    return features, reduction, _bits(window_of(weight)[0])


@dataclass(frozen=True)
class PassStreams:
    """What one pass streams: its phases, which run one after another, and
    the launches it pays beside them.

    Attributes:
        phases: Its ``banks.Phase``s.
        launches: Its ``KERNEL_LAUNCH_OVERHEAD``s.
    """

    phases: tuple
    launches: int


def matrix_operand_entries(kernel_pass):
    """Which spec entry does each operand of ``kernel_pass``'s matrix op
    stream from, by the planner's role name?

    An operand is traced back through views to a placeholder: the input
    (``x``), the weight (``w``), the block scales and the bias.  A weight a
    riding dequantize decodes (a KIVI cache) is read through it: its codes
    are the weight.

    Returns:
        ``{role: entry}`` of each operand read from a buffer; an operand a
        computing op makes, a whole kernel input and a lookup table are
        left out.  Empty for a pass with no matrix op.
    """
    anchor = next((n for n in kernel_pass.graph.nodes if is_gemm_op(n)), None)
    if anchor is None:
        return {}
    operands = {
        "x": anchor.args[0],
        "w": anchor.args[1],
        "input_scale": anchor.kwargs.get("input_scale"),
        "weight_scale": anchor.kwargs.get("weight_scale"),
        "bias": get_arg_value(anchor, 2, "bias", None),
    }
    dequantize = weight_transforms(anchor.args[1])[3]
    if dequantize is not None:
        operands["w"] = dequantize.args[0]
    entries = {}
    for role, operand in operands.items():
        entry = _placeholder_entry(kernel_pass, operand)
        if entry is not None and not isinstance(entry, int):
            entries[role] = entry
    return entries


def request_beats(elements, bits, beat):
    """How many beats of ``beat`` bytes do ``elements`` of ``bits`` take in
    one request?"""
    return math.ceil(elements * bits / 8 / beat)


def gemv_pass_streams(kernel_pass, config):
    """What does a matrix-vector GEMM's pass stream, on the matrix-vector
    unit or, for a dot product, on the vector unit?

    The unit fetches each output's reduction in chunks of its width, one
    weight request a chunk (``gemv_cycles``, its own cycles).  Beside the
    weight, the streams at its rate: on the matrix-vector unit each weight
    request brings a weight scale request (``fetch_weights``,
    ``src/matrix_vector_unit/MatrixVectorUnit.h``); on the vector unit the
    input is fetched anew beside each weight chunk
    (``map_matrix_vector_multiply``, ``toolchain/MatrixVectorMultiply.h``)
    and the outputs are written per lane group.  A request takes the beats
    its bytes span.  Every other tile the pass reads moves once, a floor:
    the matrix-vector unit fetches its input and scales once per chunk of a
    block of ``pe_array_size[0]`` outputs and its bias once per block, far
    below the weight's rate.

    On the vector unit, a pass whose reduced outputs go back through the
    pipeline (``_refeeds_reduced_outputs``) runs one config loop per output
    lane group, and the dispatcher issues each loop's instructions again
    (``VectorUnit::send_instructions``, ``src/vector_unit/VectorUnit.h``):
    one more launch per lane-group boundary.

    Args:
        kernel_pass: The pass (``gemv_operands``).
        config: The ``AcceleratorConfig``.
    """
    features, reduction, bits = gemv_operands(kernel_pass)
    beat = max(1, round(config.scratchpad_bytes_per_cycle))
    on_mvm = MVM in kernel_pass.units
    lanes = config.matrix_vector_lanes if on_mvm else config.vector_lanes
    weight_requests = features * math.ceil(reduction / lanes)
    reads, writes = _tiles(kernel_pass)
    activation, weight = reads[0], reads[1]
    # Elements per weight request of each buffer read at the weight's rate.
    per_request = {window_of(weight)[0].name: lanes}
    launches = 1
    streams = []
    if on_mvm:
        weight_scale = matrix_operand_entries(kernel_pass).get("weight_scale")
        if weight_scale is not None:
            anchor = next(n for n in kernel_pass.graph.nodes if is_gemm_op(n))
            block = anchor.kwargs.get("block_size") or 1
            per_request[window_of(weight_scale)[0].name] = math.ceil(
                lanes / block
            )
    else:
        per_request[window_of(activation)[0].name] = lanes
        groups = math.ceil(features / lanes)
        streams += [
            Stream(
                window_of(entry)[0].name,
                groups
                * record_writes(lanes * _bits(window_of(entry)[0]), beat),
            )
            for entry in writes
        ]
        if _refeeds_reduced_outputs(kernel_pass):
            launches += groups - 1
    for entry in reads:
        spec = window_of(entry)[0]
        if spec.name in per_request:
            per_request_beats = request_beats(
                per_request[spec.name], _bits(spec), beat
            )
            beats = weight_requests * per_request_beats
        else:
            beats = request_beats(_elements(entry), _bits(spec), beat)
        streams.append(Stream(spec.name, beats))
    own = gemv_cycles(features, reduction, bits, lanes, config)
    return PassStreams((Phase(tuple(streams), own),), launches)


def _refeeds_reduced_outputs(kernel_pass):
    """Does a vector-unit GEMV pass send its reduced outputs back through
    the vector pipeline?  It does when the GEMM has a bias or an op that is
    no relayout follows it in the pass: the mapper then adds a third
    instruction that takes the reducer's outputs (``has_vector_pipeline``,
    ``inst[2]`` in ``map_matrix_vector_multiply``,
    ``toolchain/MatrixVectorMultiply.h``); otherwise the reducer writes
    them to memory."""
    nodes = [
        node
        for node in kernel_pass.graph.nodes
        if node.op == "call_function" and op_name(node) != "getitem"
    ]
    position = next(
        index for index, node in enumerate(nodes) if op_name(node) in _GEMM_OPS
    )
    anchor = nodes[position]
    if (
        op_name(anchor) in ("linear", "linear_mx")
        and get_arg_value(anchor, 2, "bias") is not None
    ):
        return True
    return any(not is_relayout_op(node) for node in nodes[position + 1 :])


# Finished output blocks the matrix-vector unit holds while the vector unit
# does not take them (``src/matrix_vector_unit/MatrixVectorUnit.h``): one at
# ``run_accumulation``'s blocked push into ``accumulation_out``, and two in
# ``unpack_outputs``, whose II=1 loop pops the next block while the one
# before waits at its push into ``matrix_out`` (a ``Combinational`` channel,
# no storage: ``matrix_vector_unit_data`` in ``src/Accelerator.h``).  The
# unit's MACs then stall.  On the RTL (llama decode o_proj, tile 0) the
# weight stream stops after 405 beats: 3 blocks of 128, plus the 21 beats
# the MAC pipeline holds.
MVU_BUFFERED_OUTPUT_BLOCKS = 3


def mvm_riding_cycles(kernel_pass, config, shares=None):
    """How many vector-unit cycles do the ops riding a pass on the
    matrix-vector unit take?

    The unit hands its outputs to the vector unit over ``matrix_out``, one
    vector of ``vector_lanes`` values per cycle, touching no bank
    (``MatrixVectorUnit::unpack_outputs``), and the vector unit writes them
    out, as the unit has no store of its own.  So the riding ops take a
    cycle per output vector, or their own scratchpad accesses on the
    busiest bank when that is more (``banks.phase_cycles``): each operand
    only they read, fetched per lane group, the output written per lane
    group and each MX scale it writes one access, summed per bank as
    ``shares`` lays the buffers out (the rule ``RuntimeCalculator`` prices
    the array's riding half by).

    Args:
        kernel_pass: A pass on the matrix-vector and vector units.
        config: The ``AcceleratorConfig``.
        shares: Where its buffers lie in the banks for the slot it runs
            in; ``None`` when nothing shares a bank.
    """
    features, _, _ = gemv_operands(kernel_pass)
    lanes = config.vector_lanes
    beat = max(1, round(config.scratchpad_bytes_per_cycle))
    groups = math.ceil(features / lanes)
    nodes = list(kernel_pass.graph.nodes)
    anchor = next(
        n for n in nodes if n.op == "call_function" and op_name(n) in _GEMM_OPS
    )
    riding_reads = []
    for node in nodes[nodes.index(anchor) + 1 :]:
        if node.op != "call_function":
            continue
        for operand in node.all_input_nodes:
            entry = _placeholder_entry(kernel_pass, operand)
            if entry is None or isinstance(entry, int):
                continue
            if entry not in riding_reads:
                riding_reads.append(entry)
    streams = [
        Stream(
            window_of(entry)[0].name,
            groups * math.ceil(lanes * _bits(window_of(entry)[0]) / 8 / beat),
        )
        for entry in riding_reads
    ]
    _, writes = _tiles(kernel_pass)
    if writes:
        values = max(writes, key=_elements)
        spec = window_of(values)[0]
        streams.append(
            Stream(spec.name, groups * record_writes(lanes * _bits(spec), beat))
        )
        streams += [
            Stream(window_of(e)[0].name, _elements(e))
            for e in writes
            if e is not values
        ]
    return math.ceil(phase_cycles(Phase(tuple(streams), groups), shares))


def gemv_cycles(features, reduction, bits, lanes, config):
    """How many cycles does a matrix-vector GEMM of ``features`` outputs
    over a ``reduction`` take on a unit ``lanes`` wide, its weight elements
    fetched at ``bits``?

    The unit fetches each output's reduction in chunks of its width, the
    last one whole even when the reduction ends inside it: the
    matrix-vector unit zeroes the lanes past the end
    (``MatrixVectorUnit::fetch_weights`` / ``process_inputs``,
    ``src/matrix_vector_unit/MatrixVectorUnit.h``), and the vector unit
    runs whole lane groups only (``map_matrix_vector_multiply``,
    ``toolchain/MatrixVectorMultiply.h``).  A chunk costs the bus beats its
    weights are fetched in (a 2-bit KIVI cache: one beat per 128 elements),
    plus ``BANK_SWITCH_CYCLES`` for each bank switch of the weight walk
    (one ``lanes`` chunk of every row of a ``pe_array_size[0]``-row block
    before the next chunk; the weight tile starts on a bank, where the
    planner puts it); its launch is not counted."""
    bytes_per_cycle = config.scratchpad_bytes_per_cycle
    groups = features * math.ceil(reduction / lanes)
    per_group = math.ceil(lanes * bits / 8 / bytes_per_cycle)
    switch_cycles = 0
    if config.scratchpad_bank_bytes:
        switches = _gemv_weight_switches(
            features,
            math.ceil(reduction / lanes),
            reduction * bits / 8,
            lanes * bits / 8,
            config.pe_array_size[0],
            config.scratchpad_bank_bytes,
        )
        switch_cycles = BANK_SWITCH_CYCLES * switches
    return groups * per_group + switch_cycles


@functools.lru_cache(maxsize=4096)
def _gemv_weight_switches(
    features, chunks, row_bytes, chunk_bytes, block, bank
):
    """How many bank switches does a GEMV's weight walk make?  It reads
    ``chunks`` chunks of ``chunk_bytes`` per row of ``row_bytes``, one chunk
    of every row of a ``block``-row block before the next chunk, block
    after block over ``features`` rows.  Walked as two affine nests, the
    whole blocks and the last partial one (``strided_bank_walk``), when
    every address is a whole byte, which both walks then compute exactly;
    else range by range.  Cached: the search meets the same weight tiles
    again and again."""
    if not (float(row_bytes).is_integer() and float(chunk_bytes).is_integer()):
        ranges = []
        for start in range(0, features, block):
            for column in range(chunks):
                for row in range(start, min(start + block, features)):
                    low = row * row_bytes + column * chunk_bytes
                    ranges.append((low, low + chunk_bytes))
        return bank_walk(ranges, bank)[0]
    whole, rest = divmod(features, block)
    walks = []
    if whole:
        loops = ((whole, block * row_bytes), (chunks, chunk_bytes))
        walks.append(
            strided_bank_walk(loops + ((block, row_bytes),), chunk_bytes, bank)
        )
    if rest:
        loops = ((chunks, chunk_bytes), (rest, row_bytes))
        offset = whole * block * row_bytes
        walks.append(strided_bank_walk(loops, chunk_bytes, bank, offset))
    switches = sum(walk[0] for walk in walks)
    if len(walks) == 2:
        switches += walks[0][2] != walks[1][1]
    return switches


def pass_streams(kernel_pass, config):
    """What does ``kernel_pass`` stream on the vector or the matrix-vector
    unit (its ``PassStreams``)?  A GEMV's (``gemv_pass_streams``), a pool's
    (``pool_pass_streams``), or any other pass's internal passes, a launch
    each (``vector_pass_phases``).  ``None`` for a pass with no unit.

    Raises:
        ValueError: The pass runs on the systolic array, whose model
            prices it (``array_pass_streams`` for a pass no mapping tiled).
    """
    units = set(kernel_pass.units)
    if not units:
        return None
    names = set(_ops(kernel_pass))
    if MATRIX in units:
        raise ValueError("a matrix pass is priced by the array's model")
    if names & _GEMM_OPS:
        return gemv_pass_streams(kernel_pass, config)
    if names & _POOL_OPS:
        return pool_pass_streams(kernel_pass, config)
    phases = vector_pass_phases(kernel_pass, config)
    return PassStreams(phases, len(phases))


@functools.lru_cache(maxsize=65536)
def dispatch_shares(groups, sizes, slot_counts, bank_bytes, slots):
    """Where does each buffer lie in the banks for one dispatch, which
    names the slot of each buffer it accesses?  Each buffer in the slot the
    dispatch names it in (``banks.planned_bank_shares`` of that slot); one
    it names in several slots, in every slot (``None``) or not at all,
    spread evenly over those slots or over all of its own.  Cached: a
    program's dispatches name few distinct sets of slots, and the returned
    layout is shared and must not be changed.

    Args:
        groups: ``Placement.groups``.
        sizes: ``(name, bytes)`` of one slot of each buffer.
        slot_counts: ``(name, slot count)`` of each buffer.
        bank_bytes: Bytes of a scratchpad bank.
        slots: ``(buffer, slot)`` of each buffer slot the dispatch
            accesses, as ``ProgramTimer.step`` records it.

    Returns:
        ``{buffer: ((bank, share), ...)}``, for ``banks.bank_loads``.
    """
    named = {}
    for buffer, slot in slots:
        named.setdefault(buffer, set()).add(slot)
    shares = {}
    for buffer, count in slot_counts:
        taken = named.get(buffer, {None})
        regions = range(count) if None in taken else sorted(taken)
        pairs = []
        for slot in regions:
            layout = planned_bank_shares(
                groups, sizes, slot_counts, bank_bytes, slot
            )
            pairs += [
                (bank, share / len(regions))
                for bank, share in layout.get(buffer, ())
            ]
        shares[buffer] = tuple(pairs)
    return shares


def meets_beside(groups, vector_buffers, matrix_buffers):
    """Can a vector pass or a riding half meet a matrix-class pass in the
    banks?  Only when a bank group holds a buffer the first streams and one
    the second streams, since groups never share a bank.

    Args:
        groups: ``Placement.groups``.
        vector_buffers: The buffers the vector passes and riding halves
            stream.
        matrix_buffers: The buffers the matrix-class passes stream.
    """
    return any(
        vector_buffers.intersection(group)
        and matrix_buffers.intersection(group)
        for group in groups
    )


def beside_lost(windows, vector_loads, matrix_loads):
    """How many cycles do a kernel's vector passes, riding halves and
    matrix-class passes lose to the banks they share while its program
    runs them side by side?

    Every overlap of an internal pass of a vector pass, or of a riding
    half, with a matrix-class pass is read off the program's compute
    windows.  Each of the two lays its buffers in the banks in the slots
    its dispatch names (``dispatch_shares``).  Over an overlap the bank
    serves both units' beats there at their own pace, one beat a cycle
    (``banks.phase_cycles``): the beats beyond the overlap's length on its
    busiest bank both share delay both.  A matrix-class pass's streams
    carry the traffic of the ops riding it (the running sum, the finished
    tile) on its own layout, so a riding half does not meet its own pass,
    and meets another only on buffers it does not stream itself.

    Args:
        windows: ``(key, start, end)`` of each compute window the
            program's timer read (``ProgramTimer.latency``), ``key`` the
            dispatch's ``(pass index, riding, slots)``; a riding half's
            window follows its own matrix-class pass's.
        vector_loads: Called with the key of a window: the ``{bank:
            beats}`` of each internal pass of a vector pass, or of a riding
            half, over that window and the fractions of it each starts at;
            ``None`` for any other window or one that meets no matrix-class
            pass.
        matrix_loads: Called with the key of a window and whether a riding
            half meets it: a matrix-class pass's ``{bank: beats}`` over that
            window, those a riding half meets; ``None`` for any other
            window.

    Returns:
        ``{(pass index, riding): (cycles lost, windows read)}`` of each
        pass or riding half that lost any; empty when none did.
    """
    matrix = [
        (position, key, start, end)
        for position, (key, start, end) in enumerate(windows)
        if not key[1] and end > start and matrix_loads(key, False) is not None
    ]
    if not matrix:
        return {}
    matrix_starts = np.array([start for _, _, start, _ in matrix])
    matrix_ends = np.array([end for _, _, _, end in matrix])
    read = {}
    for key, _, _ in windows:
        read[key[:2]] = read.get(key[:2], 0) + 1
    lost_of = {}
    for position, (key, start, end) in enumerate(windows):
        found = vector_loads(key)
        if found is None:
            continue
        loads, starts = found
        bounds = [start + f * (end - start) for f in starts] + [end]
        for k, vector_beats in enumerate(loads):
            low, high = bounds[k], bounds[k + 1]
            if high <= low:
                continue
            # A program has hundreds of windows and a pass overlaps a few:
            # they are picked at once, in window order.
            overlaps = np.minimum(high, matrix_ends) - np.maximum(
                low, matrix_starts
            )
            for found_at in np.flatnonzero(overlaps > 0).tolist():
                at, other, matrix_start, matrix_end = matrix[found_at]
                if key[1] and at == position - 1:
                    continue
                beats = matrix_loads(other, key[1])
                rate = max(
                    (
                        vector_beats[bank] / (high - low)
                        + beats[bank] / (matrix_end - matrix_start)
                        for bank in vector_beats.keys() & beats
                    ),
                    default=0.0,
                )
                lost = max(0.0, rate - 1.0) * float(overlaps[found_at])
                if not lost:
                    continue
                for charged in (key[:2], other[:2]):
                    lost_of[charged] = lost_of.get(charged, 0.0) + lost
    return {part: (lost, read[part]) for part, lost in lost_of.items()}


def pass_cycles(streams, shares):
    """Cycles one run of a pass with ``PassStreams`` ``streams`` takes:
    its phases priced on the layout ``shares`` (``banks.phase_cycles``),
    one after another, plus its launches; 0 for a pass with no unit
    (``None``).

    Args:
        streams: The pass's ``PassStreams``, or ``None``.
        shares: Where the kernel's buffers lie in the banks in the slot the
            pass runs in; ``None`` when nothing shares a bank.
    """
    if streams is None:
        return 0.0
    cycles = sum(phase_cycles(phase, shares) for phase in streams.phases)
    return math.ceil(cycles) + streams.launches * KERNEL_LAUNCH_OVERHEAD


def tile_bytes(spec, config):
    """How many bytes does one slot of buffer ``spec`` take on chip?  Sized
    the way the planner allocates it (``tensor_alloc_bytes``)."""
    return tensor_alloc_bytes(
        math.prod(spec.tile_sizes),
        spec.logical_dtype or spec.dtype,
        config.scratchpad_word_bytes,
        config.vector_lanes,
    )


def window_read_tails(passes, grid, config):
    """How many bytes past one slot of each buffer does a vector fetch of a
    window of it read (``node_info.window_read_tail``)?

    Every window a pass reads or writes counts, at its last offset on
    ``grid``; a window a DMA loads into or stores from (``Pass.loads``,
    ``Pass.stores``) is moved byte-exact.  A read past the buffer lands on
    the scratchpad's next bytes, so the fit reserves it beyond the
    buffer's last slot, as the memory planner places it.

    Args:
        passes: The kernel's pass list.
        grid: Its grid.
        config: The ``AcceleratorConfig``.

    Returns:
        ``{name: bytes}`` of each buffer read past.
    """
    tails = {}
    for kernel_pass in passes:
        for entry in (*kernel_pass.in_specs, *kernel_pass.out_specs):
            if not isinstance(entry, Window):
                continue
            spec = entry.spec
            dense = [
                math.prod(spec.tile_sizes[dim + 1 :])
                for dim in range(len(spec.tile_sizes))
            ]
            steps = entry.steps or (1,) * len(entry.sizes)
            last_offsets = [
                (
                    offset
                    if isinstance(offset, int)
                    else (grid[offset[0]] - 1) * offset[1]
                )
                for offset in entry.offsets
            ]
            tail = window_read_tail(
                entry.sizes,
                [pitch * step for pitch, step in zip(dense, steps)],
                sum(o * pitch for o, pitch in zip(last_offsets, dense)),
                spec.logical_dtype or spec.dtype,
                tile_bytes(spec, config),
                config.scratchpad_word_bytes,
                config.vector_lanes,
            )
            if tail:
                tails[spec.name] = max(tails.get(spec.name, 0), tail)
    return tails


def placement_layouts(passes, placement, config):
    """Which bank layouts does a pass of a kernel with pass list ``passes``
    meet over the slots of ``placement`` (``banks.slot_layouts``)?
    ``(None,)`` when the placement groups nothing or the scratchpad has no
    banks."""
    if not placement.groups or not config.scratchpad_bank_bytes:
        return (None,)
    sizes = tuple(
        (spec.name, tile_bytes(spec, config)) for spec in kernel_buffers(passes)
    )
    return slot_layouts(
        placement.groups,
        sizes,
        tuple(placement.slots.items()),
        config.scratchpad_bank_bytes,
    )


def mean_pass_cycles(streams, layouts):
    """How many cycles does one run of a pass with ``PassStreams``
    ``streams`` take, averaged over the slot layouts ``layouts`` it meets
    in turn (``placement_layouts``)?  ``layouts`` is ``(None,)`` when
    nothing shares a bank."""
    cycles = [pass_cycles(streams, shares) for shares in layouts]
    return cycles[0] if len(cycles) == 1 else sum(cycles) / len(cycles)


def _value_of(node):
    """Graph value ``node``'s traced value: ``.value`` at the top level,
    ``meta["val"]`` inside a loop body or fused module."""
    value = getattr(node, "value", None)
    return node.meta.get("val") if value is None else value


def _bits_of(node):
    """Bits of the widest result of graph value ``node``."""
    bits = node_dtype_bits(node)
    return max(bits) if isinstance(bits, list) else bits


def riding_ops_cycles(
    elements, operand_bits, data_bits, scale_count, other_beats, config
):
    """How many vector-unit cycles do the ops riding a matrix op take in
    one pass, priced without a bank layout?

    The array's rows reach the vector unit one per cycle over the matrix
    unit's output and touch no bank, so the riding ops take a cycle per
    row (a vector of ``pe_array_size[1]`` values), or their own
    scratchpad accesses when one stream of them is busier: each operand
    they fetch per lane group, the data result written, each block scale
    one write per lane group, or any other result's own bytes.

    Args:
        elements: Elements of the matrix op's result.
        operand_bits: Element bits of each distinct on-chip operand the
            riding ops read.
        data_bits: Element bits of the data result.
        scale_count: How many results are block scales
            (``_block_scales``).
        other_beats: The bus beats of each other result.
        config: The ``AcceleratorConfig``.
    """
    lanes = config.vector_lanes
    beat = max(1, round(config.scratchpad_bytes_per_cycle))
    groups = math.ceil(elements / lanes)
    streams = [math.ceil(elements / config.pe_array_size[1])]
    streams += [
        groups * math.ceil(lanes * bits / 8 / beat) for bits in operand_bits
    ]
    # One scale write per lane group, as ``lane_group_cycles`` has it.
    streams.append(groups * scale_count)
    streams.append(groups * record_writes(lanes * data_bits, beat))
    streams += other_beats
    return math.ceil(max(streams))


def pass_riding_cycles(kernel_pass, config):
    """The ``riding_ops_cycles`` arguments of the ops riding the matrix op
    of pass ``kernel_pass`` -- a pass on the array with a vector half:
    the elements of the matrix op's result, the bits of each distinct
    operand the ops after it read that needs an allocation, the bits of
    the pass's largest result, how many of the others are block scales
    (``_block_scales``) and the bus beats of the rest.
    The riding ops are elementwise over the matrix op's result tile, so its
    elements are those of the largest result the pass writes.

    Returns:
        ``(elements, operand_bits, data_bits, scale_count, other_beats)``.

    Raises:
        ValueError: The pass has no matrix op.
    """
    nodes = list(kernel_pass.graph.nodes)
    anchor = next((n for n in nodes if is_gemm_op(n)), None)
    if anchor is None:
        raise ValueError("a riding vector half needs a matrix op to ride")
    placeholders = [n for n in nodes if n.op == "placeholder"]
    entry_of = dict(zip(placeholders, kernel_pass.in_specs))
    # Each operand the riding ops read counts once, however many
    # placeholders stand for it.
    operand_bits = {}
    for op in nodes[nodes.index(anchor) + 1 :]:
        for operand in op.all_input_nodes:
            if operand not in entry_of or not require_allocation(operand):
                continue
            entry = entry_of[operand]
            if isinstance(entry, int):
                # A kernel input passed whole is held on chip unless it is
                # a single element (``require_allocation`` of the input).
                value = _value_of(operand)
                if value is not None and value.numel() > 1:
                    operand_bits[("input", entry)] = _bits_of(operand)
                continue
            spec, window = window_of(entry)
            key = (spec.name, None if window is None else repr(window))
            operand_bits[key] = _bits(spec)
    writes = list(kernel_pass.out_specs)
    values = max(writes, key=_elements)
    scales = _block_scales(kernel_pass, writes, values)
    beat = max(1, round(config.scratchpad_bytes_per_cycle))
    other_beats = [
        math.ceil(_elements(e) * _bits(window_of(e)[0]) / 8 / beat)
        for e in writes
        if e is not values and e not in scales
    ]
    # The pass's graph holds the kernel's whole values: the matrix op's
    # result tile is the tile its riding ops write, elementwise.
    return (
        _elements(values),
        list(operand_bits.values()),
        _bits(window_of(values)[0]),
        len(scales),
        other_beats,
    )


def _indices_holding(conditions, extent):
    """How many indices of ``range(extent)`` meet every ``(value,
    cond_fn)`` of ``conditions``, each ``cond_fn(index, value)``.

    Raises:
        ValueError: A ``cond_fn`` other than ``operator.eq``,
            ``operator.gt`` and ``operator.lt``.
    """
    low, high = 0, extent - 1
    for value, cond_fn in conditions:
        if cond_fn is operator.eq:
            low, high = max(low, value), min(high, value)
        elif cond_fn is operator.gt:
            low = max(low, value + 1)
        elif cond_fn is operator.lt:
            high = min(high, value - 1)
        else:
            raise ValueError(f"a guard comparing by {cond_fn}")
    return max(0, high - low + 1)


def runs_per_sweep(kernel_pass, grid):
    """Grid steps ``kernel_pass`` runs on over the whole ``grid``: per set
    of grid dims a guard names (one dim, or the flattened index of
    several), the indices meeting its conditions, times the extent of the
    dims no guard names.

    Raises:
        CannotFuse: Guards on overlapping sets of grid dims, which are not
            priced.
    """
    by_dims = {}
    for dim, value, cond_fn in kernel_pass.guards:
        dims = dim if isinstance(dim, tuple) else (dim,)
        by_dims.setdefault(dims, []).append((value, cond_fn))
    named = [d for dims in by_dims for d in dims]
    if len(named) != len(set(named)):
        raise CannotFuse(
            "a pass guarded on overlapping sets of grid dims", not_built=True
        )
    count = math.prod(
        extent for dim, extent in enumerate(grid) if dim not in named
    )
    for dims, conditions in by_dims.items():
        extent = math.prod(grid[d] for d in dims)
        count *= _indices_holding(conditions, extent)
    return count


def accumulator_block(mapping):
    """How many row feeds into the array fill one accumulator bank before
    it is handed to the vector unit, and how many output rows does it hold?

    A bank holds one output block from its first write until the block is
    final.  With the whole reduction inside L1, the block is the L1 loops
    inside the L1 output-column loop (``OC``), or the whole L1 nest when
    ``OC`` is not tiled at L1 or a reduction loop (``IC``, ``FX``, ``FY``)
    runs outside it.  With the reduction also swept at L2, the block is
    final only after its last sweep: the whole L1 nest, repeated over the
    L2 loops at or inside the outermost L2 reduction loop.  A row feed is
    one input row into the array; an output row is one accumulator entry,
    a row of one PE-array-wide column group.

    Args:
        mapping: The mapping of one grid step.

    Returns:
        ``(row feeds, output rows)`` of one block.
    """
    blockings, orders = mapping.loop_blockings, mapping.loop_orders
    l1_loops = [loop for loop in range(len(Loop)) if blockings[loop][_L1] > 1]
    l2_loops = []
    l2_reductions = [
        loop for loop in _REDUCTION_LOOPS if blockings[loop][_L2] > 1
    ]
    if l2_reductions:
        outermost = max(orders[loop][_L2] for loop in l2_reductions)
        l2_loops = [
            loop
            for loop in range(len(Loop))
            if blockings[loop][_L2] > 1 and orders[loop][_L2] <= outermost
        ]
    elif Loop.OC in l1_loops:
        # A lower order is an inner loop.
        inside = [
            loop
            for loop in l1_loops
            if orders[loop][_L1] < orders[Loop.OC][_L1]
        ]
        l1_reductions = [loop for loop in l1_loops if loop in _REDUCTION_LOOPS]
        if all(loop in inside for loop in l1_reductions):
            l1_loops = inside
    feeds = math.prod(blockings[loop][_L1] for loop in l1_loops)
    feeds *= math.prod(blockings[loop][_L2] for loop in l2_loops)
    rows = math.prod(
        blockings[loop][_L1]
        for loop in l1_loops
        if loop not in _REDUCTION_LOOPS
    )
    rows *= math.prod(
        blockings[loop][_L2]
        for loop in l2_loops
        if loop not in _REDUCTION_LOOPS
    )
    return feeds, rows


def mapping_step_feeds(mapping):
    """How many row feeds into the array does one grid step of ``mapping``
    take?  Every loop's L1 and L2 blockings multiplied."""
    return math.prod(
        mapping.loop_blockings[loop][_L1] * mapping.loop_blockings[loop][_L2]
        for loop in range(len(Loop))
    )


def riding_feeds(
    reduction_sweeps, block_rows, parked, double_buffered_accum_buffer
):
    """Where does a vector half riding a pass on the systolic array meet
    it, in the pass's row feeds?

    An output block -- what one accumulator bank holds until it is final
    -- is ``K`` reduction sweeps of ``R`` row feeds, ``R`` its output rows.
    Its first row is final after all ``K x R`` feeds when the block parks,
    after ``(K - 1) x R`` on the direct path, where a row leaves at its
    last reduction sweep.  The array runs one block per accumulator bank
    ahead of the vector unit.

    Args:
        reduction_sweeps: ``K``.
        block_rows: ``R``.
        parked: The finished block parks (``PassTiming.parked``).
        double_buffered_accum_buffer: The accumulator has two banks.

    Returns:
        ``(first row feeds, lead feeds)``: the feeds before the first final
        row and the feeds the array runs before the vector unit must take
        the half.
    """
    banks = DOUBLE_BUFFERED_BANKS if double_buffered_accum_buffer else 1
    first_row_sweeps = reduction_sweeps if parked else reduction_sweeps - 1
    return (
        first_row_sweeps * block_rows,
        banks * reduction_sweeps * block_rows,
    )


def output_vector_beats(vector_bits, scale_bits, riding_bits, port):
    """How many bus beats does the vector unit spend on one finished output
    vector?  Its store of ``vector_bits``, one more when ``scale_bits`` of
    block scales leave beside it on a requester of their own, or the read
    of a riding operand's ``riding_bits`` (one per operand) when that takes
    more; ``port`` is the bits a bank's port moves per beat."""
    beats = math.ceil(vector_bits / port)
    if scale_bits:
        beats += 1
    for bits in riding_bits:
        beats = max(beats, math.ceil(bits / port))
    return beats


def tile_parks(double_buffered_accum_buffer, vector_bits, riding_bits, port):
    """Does a finished output tile park in an accumulator bank for the
    vector unit to read out?  Only with a second bank, and only when its
    tail moves more than a bus word per vector on some port -- the output
    vector's ``vector_bits`` or a riding operand's ``riding_bits`` -- (the
    toolchain's ``should_use_direct_path``); else its rows ride the pass on
    the direct path."""
    widest = max((vector_bits, *riding_bits))
    return double_buffered_accum_buffer and widest > port


def parked_drain(vectors, beats, riding_pace):
    """How long does a parked tile of ``vectors`` output vectors take to
    drain once the array is done with it?  At the riding half's
    ``riding_pace`` per vector when ops ride the pass, else at its
    ``beats`` per vector (``output_vector_beats``)."""
    return vectors * (beats if riding_pace is None else riding_pace)


def systolic_skew(pe_array_size):
    """How many cycles after its last row enters the systolic array of
    ``pe_array_size`` ``(rows, columns)`` does its last output leave it?
    The input skew, ``PE_LATENCY`` per row, then the output skew, a cycle
    per column."""
    rows, columns = pe_array_size
    return rows * PE_LATENCY + columns


def array_pass_extent(reduction, positions, features, pe_array_size):
    """How many reduction sweeps does each output row of a pass on the
    systolic array take, and how many output rows does the pass make?

    The array spreads the output features over its columns, so an output
    row is one output position's ``pe_array_size[1]`` features, and each
    output's reduction over its rows, a sweep one feed of
    ``pe_array_size[0]`` of its products.

    Args:
        reduction: Products one output sums: a GEMM's reduction, a conv's
            channels of one group times its kernel taps.
        positions: Output positions: a GEMM's rows, a conv's pixels.
        features: Output features (channels) at each position.
        pe_array_size: The array's ``(rows, columns)``.

    Returns:
        ``(reduction sweeps, output rows)``.
    """
    array_rows, array_columns = pe_array_size
    sweeps = math.ceil(reduction / array_rows)
    return sweeps, positions * math.ceil(features / array_columns)


@dataclass(frozen=True)
class ConvPass:
    """What a conv's pass on the systolic array runs over.

    Attributes:
        channels: Input channels of one group in the pass's tile.
        groups: The conv's groups.
        kernel: ``(rows, columns)`` of its window.
        batch: Images in the tile.
        output: ``(rows, columns)`` of the tile's output.
        features: Output channels in the tile.
    """

    channels: int
    groups: int
    kernel: tuple
    batch: int
    output: tuple
    features: int


def matrix_pass_cycles(macs, pe_array_size, conv):
    """How many cycles does a pass on the systolic array that no mapping
    tiled -- a conv built whole -- take, one feed of its rows a cycle?

    A conv fills the array's rows only up to the input channels of one
    group, so it makes ``columns x min(rows, channels)`` useful MACs a
    cycle (a depthwise conv ``columns``), except the two 3-channel convs
    the toolchain runs with input replication (``replicated_conv_cycles``),
    which take the cycles of its tiling.

    Args:
        macs: The pass's multiply-accumulates.
        pe_array_size: The array's ``(rows, columns)``.
        conv: The conv's ``ConvPass``.

    Raises:
        NotImplementedError: A replicated conv the toolchain refuses
            (``replicated_conv_cycles``).
    """
    array_rows, array_columns = pe_array_size
    replicated = replicated_conv_cycles(conv, pe_array_size)
    if replicated is not None:
        return replicated
    return math.ceil(macs / (array_columns * min(array_rows, conv.channels)))


# Input channels of an image network's first conv.
IMAGE_CHANNELS = 3
# The image convs the toolchain runs with input replication
# (``get_conv2d_tiling``, ``toolchain/Tiling.cc``): the matrix unit packs
# neighbouring input columns into the array's rows
# (``InputController::packing_factor``,
# ``src/matrix_unit/InputController.h``).  Keyed by kernel window: per
# array row count, the resnet stem's 7x7 kernel-column passes and the vit
# patch conv's kernel columns unrolled into one feed.
RESNET_STEM_KERNEL = (7, 7)
VIT_PATCH_KERNEL = (16, 16)
RESNET_STEM_COLUMN_PASSES = {4: 7, 8: 4, 16: 2, 32: 1, 64: 1}
VIT_PATCH_COLUMN_UNROLL = {4: 1, 8: 2, 16: 4, 32: 8, 64: 8}
# The output-feature block the toolchain's replication tilings count in;
# the array's columns scale the feature loops from it.
REPLICATION_FEATURE_BLOCK = 32
REPLICATION_COLUMN_BASE = 16
# The side of the resnet stem's output tile in its replication tiling.
REPLICATION_OUTPUT_TILE = 16
# Output rows the vit patch conv's replication tiling holds at its inner
# level (``Y0``); the outer level (``Y1``) steps the rest of the rows.
VIT_PATCH_INNER_ROWS = 2
# The inner feature loop (``K0``) of a replication tiling before the
# array's columns shrink it (``_replication_feature_loops``).
REPLICATION_INNER_FEATURES = 2
# Cycles the matrix unit's window buffer spends per output row of the
# resnet stem's replication tiling only popping input words, beside the
# row's feeds: its x loop runs two iterations past the row's feeds, which
# push nothing to the array (``InputController::window_buffer``,
# ``src/matrix_unit/InputController.h``).  The loop runs on 16, 32 and 64
# array rows; fewer rows take the paths that push on every pop.
WINDOW_BUFFER_ROW_POPS = 2
WINDOW_BUFFER_ARRAY_ROWS = (16, 32, 64)


def is_replicated(conv):
    """Does the toolchain run ``conv``, a ``ConvPass``, with input
    replication: a single-group 3-channel conv with the resnet stem's 7x7
    window or the vit patch conv's 16x16 one (``get_conv2d_tiling``,
    ``toolchain/Tiling.cc``)?"""
    return (
        conv.channels == IMAGE_CHANNELS
        and conv.groups == 1
        and conv.kernel in (RESNET_STEM_KERNEL, VIT_PATCH_KERNEL)
    )


def replicated_conv_cycles(conv, pe_array_size):
    """How many cycles does the array take over the toolchain's replication
    tiling of ``conv``, or ``None`` when ``conv`` is no shape it replicates?

    A conv the compiler builds whole carries no mapping, so the toolchain
    tiles it itself (``get_tiling``), and for a single-group 3-channel
    conv with the resnet stem's 7x7 window or the vit patch conv's 16x16
    one it takes a hard-coded replication tiling (``get_conv2d_tiling``,
    ``toolchain/Tiling.cc``).  The array takes one feed a cycle per
    iteration of its two loop levels, whose product this is, and on 16 to
    64 array rows each 16-feed output row of the resnet stem also takes
    ``WINDOW_BUFFER_ROW_POPS`` cycles of the window buffer's; the column
    adjustments the toolchain makes for fewer than 16 rows move a factor
    between the levels and leave it unchanged.  The resnet stem's loops are
    ``(out columns / 16, out rows / 16, features / 32)`` over ``(2, 7,
    column passes, 16, 16)``; the vit patch conv's ``(out rows / 2,
    features / 32, 16)`` over ``(2, kernel columns / unroll, 2, out
    columns)``: the general form of the toolchain's tiling, which hard-codes
    the 224-pixel image's 14x14 output, as the matrix unit's generic
    replication takes any loop bounds (``InputController``'s address
    generation, ``src/matrix_unit/InputController.h``, ``X = X1 * IX0``,
    ``Y = Y1 * IY0``).  The feature loops then scale by ``16 / columns``:
    an array narrower than 16 multiplies the outer one, a wider one halves
    the outer and then the inner while each stays even.

    Args:
        conv: The conv's ``ConvPass``.
        pe_array_size: The array's ``(rows, columns)``.

    Raises:
        NotImplementedError: A batch of more than one image, which the
            tiling has no loop for; an array the toolchain has no
            replication tiling for; output features, or a resnet stem's
            output sides, the tiling's blocks do not divide; or columns
            the feature loops cannot absorb, where the toolchain exits.  A
            vit patch conv's rows come in pairs (``conv_tile_limits``).
    """
    if not is_replicated(conv):
        return None
    array_rows, array_columns = pe_array_size
    table = (
        RESNET_STEM_COLUMN_PASSES
        if conv.kernel == RESNET_STEM_KERNEL
        else VIT_PATCH_COLUMN_UNROLL
    )
    if array_rows not in table:
        raise NotImplementedError(
            f"the toolchain has no replication tiling for {array_rows} array "
            "rows (toolchain/Tiling.cc get_conv2d_tiling)"
        )
    if conv.batch != 1:
        raise NotImplementedError(
            f"a replicated conv over {conv.batch} images: the toolchain's "
            "replication tiling has no batch loop"
        )
    if conv.features % REPLICATION_FEATURE_BLOCK:
        raise NotImplementedError(
            f"a replicated conv of {conv.features} output features: the "
            f"toolchain's replication tiling covers whole blocks of "
            f"{REPLICATION_FEATURE_BLOCK} (toolchain/Tiling.cc "
            "get_conv2d_tiling)"
        )
    if conv.kernel == RESNET_STEM_KERNEL and any(
        side % REPLICATION_OUTPUT_TILE for side in conv.output
    ):
        raise NotImplementedError(
            f"a replicated resnet stem of {conv.output} outputs: the "
            "toolchain's replication tiling covers whole "
            f"{REPLICATION_OUTPUT_TILE}x{REPLICATION_OUTPUT_TILE} tiles "
            "(toolchain/Tiling.cc get_conv2d_tiling)"
        )
    # The loop bounds of ``Tiling.cc``'s tilings but the feature loops,
    # ``K1`` outer and ``K0`` inner (2): the resnet stem's
    # ``{{X1, Y1, K1, 1, 1, 1}, {1, 2, 7, fx, 16, 16}}``, the vit patch
    # conv's ``{{Y1, 1, k1, 1, fy, 1}, {1, 2, 1, fx / unroll, 2, X0}}``,
    # ``Y1`` its output rows over 2 and ``X0`` its output columns.
    if conv.kernel == RESNET_STEM_KERNEL:
        out_rows, out_columns = conv.output
        outer = (out_columns // REPLICATION_OUTPUT_TILE) * (
            out_rows // REPLICATION_OUTPUT_TILE
        )
        row_cycles = REPLICATION_OUTPUT_TILE
        if array_rows in WINDOW_BUFFER_ARRAY_ROWS:
            row_cycles += WINDOW_BUFFER_ROW_POPS
        inner = 7 * table[array_rows] * REPLICATION_OUTPUT_TILE * row_cycles
    else:
        out_rows, out_columns = conv.output
        outer = out_rows // VIT_PATCH_INNER_ROWS * conv.kernel[0]
        inner = (
            conv.kernel[1]
            // table[array_rows]
            * VIT_PATCH_INNER_ROWS
            * out_columns
        )
    outer_features, inner_features = _replication_feature_loops(
        conv, array_columns
    )
    return outer * outer_features * inner * inner_features


@dataclass(frozen=True)
class ConvTileLimits:
    """What a grid tile of a conv built with no mapping may hold.

    Attributes:
        multiples: The multiples its output rows, output columns and
            output features take.
        widest: The most output columns a tile may hold; ``None`` for no
            bound.
    """

    multiples: tuple
    widest: int | None


def conv_tile_limits(conv, stride, config):
    """What may a grid tile of ``conv``, a conv built with no mapping, hold
    (``ConvTileLimits``)?

    A conv the toolchain replicates takes its replication tiling's blocks:
    the resnet stem whole 16x16 output tiles, the vit patch conv pairs of
    output rows (``VIT_PATCH_INNER_ROWS``, the tiling's inner rows), and
    features whole ``REPLICATION_FEATURE_BLOCK`` blocks of the array's
    columns.  The vit patch conv's inner level holds a whole row of the
    tile's patches, so its columns are bounded by the matrix unit's two
    buffers: the input buffer bank takes the inner level's input words,
    its rows by ``IX0 >> fx_unrolling`` words of a row of patches
    (``InputController::writer``, the address ``y0 * y_stride + x0 * C1 +
    c1``, ``src/matrix_unit/InputController.h``, ``C1`` being 1: the
    tiling's inner channel loop is 1 and the toolchain packs no more
    channels than that loop holds, ``get_packing_factor``,
    ``toolchain/Common.h``; one bank of ``config.input_buffer_size``
    words, ``DoubleBuffer.h``), and the
    accumulation buffer the inner level's outputs, its rows by its
    columns by the inner feature loop at its widest (``x0 * y0 * k0``,
    ``config.accum_buffer_size`` entries).  The resnet stem's inner level
    is a fixed 16x16 tile.  Any other conv takes features in whole array
    columns.

    Args:
        conv: The conv's ``ConvPass``, whole.
        stride: Its stride along its output columns.
        config: The ``AcceleratorConfig``.

    Raises:
        NotImplementedError: A replicated vit patch conv of an odd number
            of output rows, which its tiling's row pairs do not cover, or a
            replication tiling of the array's rows the toolchain lacks.
        ValueError: A replicated vit patch conv on a config that gives no
            input or accumulation buffer size to bound its tile by.
    """
    array_rows, array_columns = config.pe_array_size
    if not is_replicated(conv):
        return ConvTileLimits((1, 1, array_columns), None)
    features = math.lcm(REPLICATION_FEATURE_BLOCK, array_columns)
    if conv.kernel == RESNET_STEM_KERNEL:
        side = REPLICATION_OUTPUT_TILE
        return ConvTileLimits((side, side, features), None)
    if conv.output[0] % VIT_PATCH_INNER_ROWS:
        raise NotImplementedError(
            f"a replicated vit patch conv of {conv.output} outputs: its "
            f"replication tiling holds output rows in pairs "
            f"({VIT_PATCH_INNER_ROWS} at its inner level, toolchain/Tiling.cc "
            "get_conv2d_tiling)"
        )
    if array_rows not in VIT_PATCH_COLUMN_UNROLL:
        raise NotImplementedError(
            f"the toolchain has no replication tiling for {array_rows} array "
            "rows (toolchain/Tiling.cc get_conv2d_tiling)"
        )
    buffers = (config.input_buffer_size, config.accum_buffer_size)
    if None in buffers:
        raise ValueError(
            "a replicated vit patch conv's tile is bounded by the matrix "
            "unit's input and accumulation buffers, but the config gives "
            f"input_buffer_size={buffers[0]}, accum_buffer_size={buffers[1]}"
        )
    unroll = VIT_PATCH_COLUMN_UNROLL[array_rows]
    input_words = VIT_PATCH_INNER_ROWS * stride // unroll
    accumulated = VIT_PATCH_INNER_ROWS * REPLICATION_INNER_FEATURES
    widest = min(
        config.input_buffer_size // input_words,
        config.accum_buffer_size // accumulated,
    )
    return ConvTileLimits((VIT_PATCH_INNER_ROWS, 1, features), widest)


def _replication_feature_loops(conv, array_columns):
    """What are the outer and inner feature loops, ``(K1, K0)``, of the
    toolchain's replication tiling of ``conv`` on ``array_columns`` array
    columns (``get_conv2d_tiling``, ``toolchain/Tiling.cc``)?
    ``features / 32`` blocks outer and 2 inner, scaled by ``16 / columns``:
    an array narrower than 16 multiplies the outer loop, a wider one halves
    the outer and then the inner while each stays even.

    Raises:
        NotImplementedError: Columns the feature loops cannot absorb,
            where the toolchain exits.
    """
    outer_features = conv.features // REPLICATION_FEATURE_BLOCK
    inner_features = REPLICATION_INNER_FEATURES
    if array_columns < REPLICATION_COLUMN_BASE:
        outer_features *= REPLICATION_COLUMN_BASE // array_columns
        return outer_features, inner_features
    shrink = array_columns // REPLICATION_COLUMN_BASE
    while outer_features > 1 and outer_features % 2 == 0 and shrink > 1:
        outer_features //= 2
        shrink //= 2
    while inner_features > 1 and inner_features % 2 == 0 and shrink > 1:
        inner_features //= 2
        shrink //= 2
    if shrink > 1:
        raise NotImplementedError(
            f"{conv.features} features on {array_columns} array columns: "
            "the toolchain's replication tiling cannot spread them "
            "(toolchain/Tiling.cc: OC_DIMENSION is not a multiple of 16)"
        )
    return outer_features, inner_features


def scratchpad_port_bits(config, input_width):
    """How many bits does a scratchpad bank's port move per cycle?

    A bank moves one word per cycle, ``scratchpad_word_bytes`` bytes: a port
    the hardware fixes, not one that widens with the element.  Without a
    word size the port is one input row per cycle: the ``min(unroll)``
    elements of ``input_width`` bits the array's narrow side consumes.
    """
    if config.scratchpad_word_bytes:
        return config.scratchpad_word_bytes * 8
    return min(config.pe_array_size) * input_width


def resnet_stem_ramps(conv, pe_array_size, weight_bits, port):
    """What does the array spend beside its steady feeds over the
    toolchain's replication tiling of the resnet stem ``conv``, and how
    many output vectors does its last output tile hold?  ``(fill, skew,
    tile vectors)``; ``None`` when ``conv`` is no resnet stem it replicates
    (``replicated_conv_cycles`` prices the feeds).

    - ``fill``: the first weight tile, written whole into a bank of the
      weight buffer before the array reads it (``DoubleBuffer.h``
      ``mem_run``: writes until ``last``, then reads), one row of
      ``columns`` weights per ``port``-bit beat, then pushed into the
      array a row a cycle (``MatrixProcessor::push_weights``).  The
      fetcher writes one row per iteration of ``weight_addr_loops[1]``
      (``WeightController::fetcher``), which the toolchain sets to the
      window's 7 rows and 7 columns, the 3 channels and the inner feature
      loop ``K0`` on every array (``toolchain/MatrixOps.h``); an array of
      8 or 16 rows splits the columns over passes by zero rows its reader
      makes from the ``0xFFFF`` address, which are never written.  Later
      tiles load behind the array's feeds.
    - ``skew``: the systolic array's (``systolic_skew``).
    - the last output tile: ``16 x 16`` vectors of ``columns`` features,
      which the tail drains once the array is done with them; earlier
      tiles drain behind the next tile's feeds.

    Args:
        conv: The conv's ``ConvPass``.
        pe_array_size: The array's ``(rows, columns)``.
        weight_bits: Bits of a weight.
        port: Bits a scratchpad bank's port moves per cycle
            (``scratchpad_port_bits``).
    """
    if not is_replicated(conv) or conv.kernel != RESNET_STEM_KERNEL:
        return None
    array_rows, array_columns = pe_array_size
    _, inner_features = _replication_feature_loops(conv, array_columns)
    tile_rows = math.prod(conv.kernel) * IMAGE_CHANNELS * inner_features
    row_beats = math.ceil(array_columns * weight_bits / port)
    fill = tile_rows * row_beats + array_rows
    skew = systolic_skew(pe_array_size)
    return fill, skew, REPLICATION_OUTPUT_TILE**2


def array_pass_streams(kernel_pass, feeds, conv, config):
    """What does a pass on the systolic array that no mapping tiled -- a
    conv built whole -- stream over its ``feeds`` row feeds
    (``matrix_pass_cycles``), its own cycles?

    Each feed fetches one input row: the array's rows, or a conv's input
    channels of one group when fewer and the toolchain does not replicate
    the input (``replicated_conv_cycles``), in the beats its bytes span; an
    input block scale is delivered one per bus word, however narrow.  Every
    other operand and every result moves its tile once, a floor, since the
    toolchain tiles the pass itself and may fetch a tile again.

    Args:
        kernel_pass: The pass on the array.
        feeds: Its row feeds.
        conv: Its conv's ``ConvPass``.
        config: The ``AcceleratorConfig``.

    Returns:
        Its ``PassStreams``: one phase, no launch.
    """
    beat = max(1, round(config.scratchpad_bytes_per_cycle))
    rows = config.pe_array_size[0]
    feed_elements = rows
    if replicated_conv_cycles(conv, config.pe_array_size) is None:
        feed_elements = min(rows, conv.channels)
    anchor = next(n for n in kernel_pass.graph.nodes if is_gemm_op(n))
    scale_block = anchor.kwargs.get("block_size") or 1
    streams = []
    for role, entry in matrix_operand_entries(kernel_pass).items():
        spec = window_of(entry)[0]
        if role == "x":
            beats = feeds * request_beats(feed_elements, _bits(spec), beat)
        elif role == "input_scale":
            beats = math.ceil(feeds * feed_elements / scale_block)
        else:
            beats = request_beats(_elements(entry), _bits(spec), beat)
        streams.append(Stream(spec.name, beats))
    streams += [
        Stream(
            window_of(entry)[0].name,
            request_beats(_elements(entry), _bits(window_of(entry)[0]), beat),
        )
        for entry in kernel_pass.out_specs
    ]
    return PassStreams((Phase(tuple(streams), feeds),), 0)


def second_slot_candidates(passes, grid, lag):
    """Which scratch tiles of a kernel with pass list ``passes`` may a
    second slot help?

    A tile qualifies when three things hold.  A pass on other units than
    its writer's reads it, so the writer can fill one slot while the
    reader drains the other.  The built sweep moves it between slots
    (``scratch_slot_moves``).  No result is stored from it: such a tile
    takes the result's slots (``grid.stored_source_slots``).

    Args:
        passes: The kernel's ``Pass`` tuple.
        grid: The kernel's grid.
        lag: Steps the kernel's stores trail its compute.

    Returns:
        The names of the qualifying tiles, in ``kernel_buffers`` order.
    """
    stored_from = {
        spec.stored_from.spec.name for spec in window_stored_outputs(passes)
    }
    writers, readers = {}, {}
    for kernel_pass in passes:
        for entry in kernel_pass.out_specs:
            spec = getattr(entry, "spec", entry)
            writers.setdefault(spec.name, set()).add(kernel_pass.units)
        for entry in kernel_pass.in_specs:
            if not isinstance(entry, int):
                spec = getattr(entry, "spec", entry)
                readers.setdefault(spec.name, set()).add(kernel_pass.units)
    return tuple(
        spec.name
        for spec in kernel_buffers(passes)
        if isinstance(spec, ScratchSpec)
        and readers.get(spec.name, set()) - writers.get(spec.name, set())
        and scratch_slot_moves(spec, grid, lag)
        and spec.name not in stored_from
    )


def landed_spec(spec):
    """The spec of the tile ``spec``'s load lands: its ``landed`` spec,
    when views regroup that tile (``InputSpec.landed``), which holds the
    load's pad; else ``spec``."""
    return getattr(spec, "landed", None) or spec


def is_padded(spec):
    """Is ``spec`` a padded load, whose DMAs move only the part of their
    block inside the source?"""
    return getattr(landed_spec(spec), "pad", None) is not None


def transfer_bytes(spec, block=None):
    """How many bytes does one DMA of a tile of ``spec`` move?

    A padded load reads only the part of its block inside its source
    (``padded_load_block``), so its bytes depend on which block it loads.

    Args:
        spec: The buffer's spec.
        block: For a padded load, the tile's block index along each of
            ``spec``'s dims; ignored for any other buffer.

    Raises:
        ValueError: ``spec`` is a padded load and ``block`` is ``None``.
    """
    spec = landed_spec(spec)
    sizes = spec.tile_sizes
    if is_padded(spec):
        if block is None:
            raise ValueError(f"padded load {spec.name}: which block is moved?")
        strides = spec.strides or spec.tile_sizes
        offsets = [index * stride for index, stride in zip(block, strides)]
        _, sizes = padded_load_block(offsets, sizes, spec.pad, spec.bounds)
    return math.ceil(math.prod(sizes) * _bits(spec) / 8)


def window_load_bytes(spec):
    """How many bytes does one window load of ``spec`` move
    (``Pass.loads``)?  A padded one holds each padded dim whole
    (``PassPlanner._window_load_move_spec``), so every load moves its
    first block's bytes."""
    if is_padded(spec):
        return transfer_bytes(spec, (0,) * len(spec.tile_sizes))
    return transfer_bytes(spec)


def transfer_cycles(spec, config, block=None):
    """How many cycles does the DRAM take to move one tile of ``spec``
    (``dram_cycles`` of its ``transfer_bytes``)?  ``block`` is
    ``transfer_bytes``'."""
    return dram_cycles(transfer_bytes(spec, block), config)


def padded_block_index(spec, steps, grid):
    """Per grid step, the block index along each dim of the tile padded
    load ``spec`` lands (``landed_spec``), one row per step: a dim the grid
    does not move (unmapped or broadcast) at 0, a dim held still for
    ``repeat`` steps moving once per run of them, a dim following several
    grid dims at their blocks flattened (``entry_steps``), and a dim
    holding a digit of its grid dim (a tile its views split,
    ``InputSpec.wrap``) wrapping after its block count.  The one rule the
    sweep's DMA bytes (``swept_transfers``) and the step program's
    per-step loads read.

    Args:
        spec: The padded load's spec.
        steps: The grid index of each step, one row per step and one
            column per grid dim.
        grid: The kernel's grid.
    """
    spec = landed_spec(spec)
    rank = len(spec.index_map)
    repeat = spec.repeat or (1,) * rank
    wrap = spec.wrap or (None,) * rank
    broadcast = spec.is_broadcast or (False,) * rank
    columns = []
    for entry, held, limit, skipped in zip(
        spec.index_map, repeat, wrap, broadcast
    ):
        column = np.zeros(len(steps), dtype=np.int64)
        for grid_dim, every in (
            () if skipped else entry_steps(entry, held, grid)
        ):
            column = column * (grid[grid_dim] // every)
            column = column + steps[:, grid_dim] // every
        columns.append(column if limit is None else column % limit)
    return np.stack(columns, axis=1)


def padded_blocks(spec, grid):
    """Each block index ``grid`` loads of padded load ``spec``, once: the
    ``padded_block_index`` of every step along the grid dims it reads, on
    which its ``guards`` hold (an input loaded on some steps alone)."""
    landed = landed_spec(spec)
    guards = tuple(getattr(spec, "guards", ()))
    named = [d if isinstance(d, tuple) else (d,) for d, _, _ in guards]
    read = sorted(
        {
            d
            for entry, held in zip(
                landed.index_map,
                landed.repeat or (1,) * len(landed.index_map),
            )
            for d, _ in entry_steps(entry, held, grid)
        }
        | {d for dims in named for d in dims}
    )
    steps = np.zeros((1, len(grid)), dtype=np.int64)
    if read:
        along = np.indices([grid[d] for d in read]).reshape(len(read), -1)
        steps = np.zeros((along.shape[1], len(grid)), dtype=np.int64)
        steps[:, read] = along.T
    for dims, (_, value, cond_fn) in zip(named, guards):
        position = np.zeros(len(steps), dtype=np.int64)
        for d in dims:
            position = position * grid[d] + steps[:, d]
        steps = steps[cond_fn(position, value)]
    blocks = np.unique(padded_block_index(spec, steps, grid), axis=0)
    return [tuple(map(int, block)) for block in blocks]


@dataclass(frozen=True)
class PaddedSweep:
    """A Cartesian grid of clipped blocks of an input load.

    Attributes:
        blocks: Number of distinct block indices, including empty blocks.
        bits: Element width times the lengths of all constant dimensions.
        varying: For each other dimension, its grid axis and the valid
            length at each index along that axis, in step order.
    """

    blocks: int
    bits: int
    varying: tuple

    def sizes(self):
        """Yield (bytes per DMA, number of blocks) over one sweep."""
        if not self.varying:
            yield math.ceil(self.bits / 8), self.blocks
            return
        # Before each axis is expanded, each count still includes every
        # index along it equally often, even for empty blocks.
        counts = Counter({self.bits: self.blocks})
        for _, lengths in self.varying:
            products = Counter()
            for length, repeats in Counter(lengths).items():
                for bits, count in counts.items():
                    products[bits * length] += count // len(lengths) * repeats
            counts = products
        for bits, count in counts.items():
            yield math.ceil(bits / 8), count

    def moved_bytes(self, index):
        """The bytes of each step, preserving the timer's step order."""
        if not self.varying:
            return np.full(len(index), math.ceil(self.bits / 8), dtype=np.int64)
        bits = np.full(len(index), self.bits, dtype=np.int64)
        for dim, lengths in self.varying:
            bits *= np.asarray(lengths, dtype=np.int64)[index[:, dim]]
        return (bits + 7) // 8


def padded_sweep(spec, grid):
    """Factor a padded load into independent axes, when possible.

    Each distinct moving axis visits every block along it exactly once.
    A broadcast or unmapped axis stays at zero. For guarded, coupled or
    repeated reads use the general block indexer instead.
    """
    load = landed_spec(spec)
    if (
        getattr(spec, "guards", ())
        or any(r != 1 for r in load.repeat or ())
        or any(w is not None for w in load.wrap or ())
        or not load.index_map
    ):
        return None
    bits = _bits(load)
    # The step array uses int64. Keep the original floating-point ceil
    # for sizes that cannot be represented exactly as doubles.
    if bits <= 0 or bits * math.prod(load.tile_sizes) >= 2**53:
        return None
    broadcast = load.is_broadcast or (False,) * len(load.index_map)
    strides = load.strides or load.tile_sizes
    seen, varying = set(), []
    blocks = 1
    for dim, held, size, stride, pad, bound in zip(
        load.index_map,
        broadcast,
        load.tile_sizes,
        strides,
        load.pad,
        load.bounds,
    ):
        count = 1
        if dim is not None and not held:
            if type(dim) is not int or not 0 <= dim < len(grid) or dim in seen:
                return None
            seen.add(dim)
            count = grid[dim]
            blocks *= count
        # Even zero low padding can clip the last block at the high end.
        if (
            stride >= 0
            and pad <= 0
            and (count - 1) * stride - pad + size <= bound
        ):
            bits *= size
            continue
        lengths = tuple(
            padded_load_block([i * stride], [size], [pad], [bound])[1][0]
            for i in range(count)
        )
        if len(set(lengths)) == 1:
            bits *= lengths[0]
        else:
            varying.append((dim, lengths))
    return PaddedSweep(blocks, bits, tuple(varying))


def swept_transfers(spec, transfers, grid, config):
    """``(bytes, DRAM cycles)`` of ``transfers`` DMAs of buffer ``spec``
    over ``grid``.

    A padded load's DMAs differ by block (``transfer_bytes``); the grid
    loads every block equally often, so ``transfers`` is a whole number of
    passes over them (``padded_blocks``).

    Raises:
        CannotFuse: A padded load whose ``transfers`` do not load every
            block equally often, which is not priced.
    """
    if not is_padded(spec):
        size = transfer_bytes(spec)
        return transfers * size, transfers * dram_cycles(size, config)
    sweep = padded_sweep(spec, grid)
    if sweep is None:
        blocks = padded_blocks(spec, grid)
        count = len(blocks)
        sizes = ((transfer_bytes(spec, block), 1) for block in blocks)
    else:
        count = sweep.blocks
        sizes = sweep.sizes()
    passes, left = divmod(transfers, count)
    if left:
        raise CannotFuse(
            f"padded load {spec.name}: {transfers} DMAs over "
            f"{count} blocks load them unequally",
            not_built=True,
        )
    n_bytes = cycles = 0
    for size, copies in sizes:
        n_bytes += size * copies
        cycles += dram_cycles(size, config) * copies
    return passes * n_bytes, passes * cycles


# Cycles the SoC's control CPU, one in-order Rocket core
# (``SphinxConfigs.scala:45``), spends per result element of an op it
# computes itself: estimates, not measurements.  An elementwise arithmetic
# op (a compare, a select, a multiply-add) loads its operands, widens them,
# computes, narrows and stores, about ten instructions on a single-issue
# core; a transcendental is a libm call of about a hundred.
CPU_CYCLES_PER_ARITHMETIC_ELEMENT = 10
CPU_CYCLES_PER_TRANSCENDENTAL_ELEMENT = 100
_TRANSCENDENTAL_OPS = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "pow",
        "erf",
        "erfc",
        "sigmoid",
    }
)


def cpu_op_cycles(op, elements: int) -> int:
    """How many cycles does the control CPU take to compute ``elements``
    result elements of ``op`` itself?  Each at the cycles of its op's
    class, transcendental or arithmetic.  The estimator holds the CPU for
    them, and the tile search prices a pass the CPU runs at them."""
    per_element = (
        CPU_CYCLES_PER_TRANSCENDENTAL_ELEMENT
        if op_name(op) in _TRANSCENDENTAL_OPS
        else CPU_CYCLES_PER_ARITHMETIC_ELEMENT
    )
    return elements * per_element


def host_pass_cycles(kernel_pass) -> int:
    """How many cycles does the control CPU take to run ``kernel_pass``, a
    pass no unit runs?  Each of its ops at ``cpu_op_cycles`` over the
    elements of the tile the pass writes: one for a pass of scalar compute
    ops, a whole tile for a split-K add of partials in a dtype the vector
    unit does not take.  The CPU works on the scratchpad tiles in place,
    and no bus or DRAM traffic of it is priced."""
    elements = max(_elements(entry) for entry in kernel_pass.out_specs)
    return sum(
        cpu_op_cycles(op, elements)
        for op in kernel_pass.graph.nodes
        if op.op == "call_function" and not is_nop(op)
    )


# Cycles the SoC's control CPU spends on the firmware calls that configure
# the units, measured on the Sphinx SoC RTL.  A call is a run of 64-bit MMIO
# writes of about 23 cycles each, so these hold for Sphinx's records (their
# widths below) on its Rocket core and bus only.
# A vector pass's record: its dispatch write, then its params and its
# instruction words, read with the core's cycle counter around the two calls
# (2026_12_09_12_03_16 in the compiler's SoC tree: 1144, less the 45 cycles
# a read costs).  b2's commit trace (2026_12_09_13_41_02) agrees: 1088 and
# 1097.
CPU_VECTOR_PASS_CYCLES = 1099
# A matrix-class pass's record: its dispatch write and its params words (465
# less a read's 45; b2's trace: 423).  The matrix-vector and SpMM units take
# a record of the same width through the same call
# (run_voyager_operation.c), not measured apart.
CPU_MATRIX_PASS_CYCLES = 420
# A sync wait or post: one MMIO write and its call.  The mean of the 32 sync
# commands the two runs above issue, each from the previous call's return to
# its own: 12 in 404 cycles (two runs of six, 263 and 231 less a read's 45
# each) and 20 in 632 (b2's commits of 8, 5 and 7: 263, 152 and 217; 23 to
# 51 each).
CPU_SYNC_COMMAND_CYCLES = 32
# Sphinx's records in 64-bit words (``voyager_params.h``, generated per
# build from the widths of ``src/Params.h``): a vector pass's params (925
# bits) and instructions (1887 bits), a matrix-class pass's params (1080).
VECTOR_PARAMS_WORDS = 15
VECTOR_INSTRUCTION_WORDS = 30
MATRIX_PARAMS_WORDS = 17
# Words of a record the CPU writes past a unit's blocked deserializer: one
# in the wrapper's one-word queue (``Queue(UInt(64.W), 1)``,
# ``soc/src/main/scala/Voyager.scala``) and one whose store the core has
# retired onto the bus (the vector record's 17th word retires at the normal
# pace and its 18th stalls, 2026_12_09_14_20_30).
WORDS_PAST_DESERIALIZER = 2


def held_passes(unit: str) -> int:
    """How many whole passes does ``unit``'s params path hold that have not
    taken their start handshake?  A matrix-class unit holds two: one at its
    dispatch thread's start handshake (``send_params``) and one in its
    deserializer, blocked handing it over.  The vector unit holds one, at
    ``send_instructions``' handshake; its deserializer blocks after taking
    the next record's params words (``record_write_cycles``).  Every Voyager
    build is built so (``ParamsDeserializer.h``, ``MatrixUnit.h``,
    ``VectorUnit.h``)."""
    return 1 if unit == VECTOR_UNIT else 2


def record_write_cycles(unit: str) -> tuple:
    """How long does the CPU take to write one pass's record to ``unit``,
    split where it stalls while the unit's params path is full
    (``held_passes``)?  The CPU writes the dispatch word and the first
    words freely: those the unit's deserializer takes before it blocks (a
    vector record's params words; none of a matrix-class record, whose
    deserializer holds a whole one) and ``WORDS_PAST_DESERIALIZER``.  The
    next word waits for the oldest held pass's start handshake: on the
    Sphinx SoC RTL a vector record's 18th word retires 25 cycles after it,
    one write's time.  Each write takes an equal share of the record's
    measured cycles.

    Args:
        unit: The unit the record configures: ``"vector"`` or a
            matrix-class unit.

    Returns:
        ``(free, rest)``: the cycles of the part written freely and of the
        rest, which follows the oldest held pass's start handshake.
    """
    if unit == VECTOR_UNIT:
        cycles = CPU_VECTOR_PASS_CYCLES
        words = VECTOR_PARAMS_WORDS + VECTOR_INSTRUCTION_WORDS
        taken = VECTOR_PARAMS_WORDS
    else:
        cycles, words, taken = CPU_MATRIX_PASS_CYCLES, MATRIX_PARAMS_WORDS, 0
    free_writes = 1 + taken + WORDS_PAST_DESERIALIZER
    free = cycles * free_writes // (1 + words)
    return free, cycles - free
