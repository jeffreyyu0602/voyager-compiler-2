"""What Trainium's op files share.

``TrainiumPlacement``, the SBUF and PSUM bytes of the buffers a kernel is
placed (``fits_psum``, ``sbuf_placed_bytes``), the scratch regions the
writer computes an op group in (``scratch_regions``), the engines of an
op's passes, the facts of the MX layout, and what every Trainium op model
reads off a kernel's pass list: its MX tiles (``mx_tiles``), the ops each
pass runs (``pass_ops``) and the placement of its buffers (``place``).
"""

import math
import operator
from dataclasses import dataclass, field

import numpy as np
import torch

from voyager_compiler.codegen.node_info import (
    LAYER_NORM_OPS,
    NORM_OPS,
    RMS_NORM_OPS,
    SOFTMAX_OPS,
    get_dtype_width,
    index_write,
    is_compute_op,
    kernel_inputs,
    is_nop,
    is_pooling,
    is_reduction,
    is_scalar_work,
    node_dtype_bits,
    op_name,
    reduced_dims,
    writes_transposed,
)
from voyager_compiler.codegen.tiling import (
    HOST_UNIT,
    CannotFuse,
    PING_PONG_SLOTS,
    InputSpec,
    MemoryLevel,
    OpUnit,
    Placement,
    ScratchSpec,
    buffer_transfers,
    kernel_buffers,
    window_of,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.quantization.dtypes import MinifloatDtype
from voyager_compiler.shape_prop import get_arg_value, viewed_root

from .forms import entry_of
from .ops import BLOCK_GEMM, CONTRACTION_MAJOR_CONV, RMS_NORM_KMAJOR
from .rewritten import rewrite_reason
from .tile_layouts import REPLICATED, Replicated, Split, Spread

# The gathers: rows of a table moved by positions read at run time.
EMBEDDING = torch.ops.aten.embedding.default
INDEX = torch.ops.aten.index.Tensor
GATHERS = (EMBEDDING, INDEX)
# SBUF partitions: TensorE's rows, the same on every core.
PARTITIONS = 128
# The bytes an instruction's PSUM access starts on a multiple of
# (neuronx-cc's verifier).
PSUM_ALIGN = 4
# The writes of a computed value into a window of a buffer, which
# bufferization makes the computing kernel's store (``_scattered_into``),
# and the ops making a buffer it may write into.
SCATTERS = (
    torch.ops.aten.slice_scatter.default,
    torch.ops.aten.select_scatter.default,
)
EMPTY = (torch.ops.aten.empty.memory_format, torch.ops.aten.empty_like.default)
# A state write: a value copied into a buffer, which bufferization makes the
# computing kernel's store into it (``view_lowering._fold_copy``).
COPY = torch.ops.aten.copy_.default
# The bits of each type NKI holds in another than its own, on chip and in
# HBM (``writer.NL_DTYPES``): a bool as a uint8, an int64 as an int32.
HELD_BITS = {torch.bool: 8, torch.int64: 32}
# neuronx-cc takes a ``double_row`` matmul operand ``[128, 2, X]`` only with
# its two 128-row chunks a multiple of this many elements apart.
DOUBLE_ROW_STEP = 16
# The largest step of an access pattern's free dim: neuronx-cc holds it in an
# int16.
AP_STEP_MAX = 2**15 - 1
# ``Node.meta`` key of a one-element floating constant no program writes:
# its value, which every instruction reading it takes as an immediate
# operand, so no kernel loads it (``layout.mark_immediates``).
IMMEDIATE = "trainium_immediate"
# Bytes of each SBUF partition a kernel leaves free for the loads of the
# kernels after it, which the step compile starts under it: without them
# the step spills tiles of both.
HOISTED_SBUF = 48 << 10
# The memory levels a kernel's buffers are placed in: SBUF and PSUM.
SRAM, LOCAL = int(MemoryLevel.SRAM), int(MemoryLevel.LOCAL)

# The limits a model's ``fit`` turns a tiling down for (``OpModel.refuse``),
# as the grouping log names them.
PSUM_LIMIT = "PSUM's banks"
SBUF_LIMIT = "SBUF's usable bytes"
MX_TILE_LIMIT = (
    "an MX tile the writer lowers: a GEMM contracting whole "
    "512-element chunks, a quantize_mx writing whole chunks or quadrants"
)

QUANTIZE_MX = torch.ops.quantized_ops.quantize_mx.default
MX_GEMMS = (
    torch.ops.quantized_ops.linear_mx.default,
    torch.ops.quantized_ops.matmul_mx.default,
)

# An MX word packs this many consecutive contraction elements
# (``float8_e4m3fn_x4``), so one ``nc_matmul_mx`` contracts the partitions
# times as many: 512 on 128 partitions.
MX_PACK = 4
# Trn3's MX block, 8 partitions of 4 elements.
MX_BLOCK = 32
# A quadrant of 32 partitions holds 4 blocks, whose scales ``nc_matmul_mx``
# reads off the quadrant's first 4 partitions: a scale tile moves in one DMA
# of 4 rows per quadrant.
QUADRANT = 32
QUADRANT_SCALES = QUADRANT * MX_PACK // MX_BLOCK
# The MX arrays of a GEMM's operands by role: the axis they contract along
# (the activation's last, the K-major weight's first) and whether they are
# scales.
MX_ROLES = {
    "input": (-1, False),
    "input_scale": (-1, True),
    "weight": (-2, False),
    "weight_scale": (-2, True),
}

# Ops ScalarE evaluates through its activation table; VectorE runs every
# other arithmetic op.
SCALAR_OPS = frozenset(
    (
        torch.ops.aten.exp.default,
        torch.ops.aten.log.default,
        torch.ops.aten.sigmoid.default,
        torch.ops.aten.silu.default,
        torch.ops.aten.gelu.default,
        torch.ops.aten.tanh.default,
        torch.ops.aten.sqrt.default,
        torch.ops.aten.rsqrt.default,
        torch.ops.aten.relu.default,
        torch.ops.aten.softplus.default,
    )
)

# The engines of the passes a softmax makes over its rows: the row maximum
# (VectorE), the exponentials and their sum (ScalarE), the scaling by the
# sum's reciprocal (VectorE).  A row op's passes move one element a cycle
# whatever its input's width: a reduction does, and its other passes hold
# float32 (``ROW_PASS_BITS``).  A layer norm makes three VectorE passes: its
# rows' moments, then ``(x - mean) * weight`` and ``* rstd + bias``, or with
# one affine operand the normalization and that operand.  A norm without an
# affine makes two, so it is priced one pass high.  An RMS norm makes two:
# its rows' moments, then ``x * rstd * weight``; a K-major one is left to
# ``rms_norm_kmajor_busy`` in ``cost/vector.py``.
SOFTMAX_PASSES = ("vector", "scalar", "vector")
LAYER_NORM_PASSES = ("vector", "vector", "vector")
RMS_NORM_PASSES = ("vector", "vector")
# A quantize makes two VectorE passes: the quotient by the scale's
# reciprocal, then its clamp to the format, rounded as it is written.
QUANTIZE_PASSES = ("vector", "vector")

# The ops selecting each row's largest values and their positions with
# ``max8``: a ``topk`` and a ``max`` over a dim keeping it, a ``topk`` of
# one.
TOP_K = torch.ops.aten.topk.default
MAX_DIM = torch.ops.aten.max.dim
SELECTS = (TOP_K, MAX_DIM)
# The largest values of a row VectorE's ``max8`` finds at once: a select
# keeps this many per round.
SELECT_WIDTH = 8
# The most elements of a row ``max8`` reads.
SELECT_ROW_MAX = 16384
# The passes a select makes over its rows each round, both on VectorE:
# ``max8`` finds each row's largest values, ``nc_match_replace8`` their
# positions.
TOP_K_PASSES = ("vector", "vector")

# The ops that reduce each row of their input, so a tile holds whole rows.
ROW_OPS = NORM_OPS | SOFTMAX_OPS
ROW_PASS_BITS = 32


def hbm_rows(shape, sizes):
    """``(rows, stride)`` of each run of rows of the ``sizes`` window of an
    HBM tensor of ``shape``, its leading dims: row dims one stride walks,
    the outer one's a whole multiple of the inner one's, are one run."""
    strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
    runs = moved_row_runs(sizes[:-1], strides[:-1])
    return [] if runs == [(1, 0)] else runs


def moved_row_runs(sizes, strides):
    """``(count, stride)`` of each run of a tile's rows one HBM stride walks,
    outermost first, for a tile whose row dims are ``sizes`` and whose HBM
    strides are ``strides`` (each row dim's, in the tile's order, as a
    load's permutation lands it): consecutive row dims whose strides chain
    are one run."""
    merged = []
    for count, stride in reversed(
        [(n, s) for n, s in zip(sizes, strides) if n > 1]
    ):
        if merged and stride == merged[0][1] * merged[0][0]:
            merged[0] = (count * merged[0][0], merged[0][1])
        else:
            merged.insert(0, (count, stride))
    return merged or [(1, 0)]


def sbuf_bytes(rows, cols, bits, partitions):
    """SBUF a ``rows x cols`` tile of ``bits``-wide elements takes: its rows
    spread over the partitions, each partition holding a whole row block."""
    row_bytes = math.ceil(cols * bits / 8)
    return partitions * math.ceil(rows / partitions) * row_bytes


# The PSUM tiles a GEMM's matmul results rotate through, and those a
# transposing load's blocks and the writer's single-block transposes
# rotate through.
ACCUMULATORS = 4
TRANSPOSE_TILES = 4


def run_pieces(first, rows):
    """``(start, count)`` of each ``dma_copy`` moving rows ``first`` to
    ``first + rows`` of an on-chip tile: from the start of a block of 128
    rows, its whole blocks in one and the rows after them in another; from
    inside a block, one per block it touches.  The writer cuts a moved run
    of rows so (``KernelWriter``), and the cost model counts its copies so
    (``TrainiumModel.buffer_transfer``)."""
    if first % PARTITIONS:
        pieces = []
        for start in range(rows):
            if start == 0 or (first + start) % PARTITIONS == 0:
                pieces.append([start, 0])
            pieces[-1][1] += 1
        return [tuple(piece) for piece in pieces]
    whole = rows // PARTITIONS * PARTITIONS
    return [
        (start, count)
        for start, count in ((0, whole), (whole, rows - whole))
        if count
    ]


def psum_run_cols(rows, cols, bits):
    """The elements a run of 128 rows of a PSUM slot of ``rows x cols``
    elements of ``bits`` takes per partition: ``cols``, padded to a
    ``PSUM_ALIGN`` boundary when the slot holds several runs, where an
    instruction's PSUM access must start.  The planner (``psum_bytes``) and
    the writer (``writer.Tile``) lay a slot out by it."""
    if rows <= PARTITIONS:
        return cols
    align = max(1, PSUM_ALIGN // max(bits // 8, 1))
    return math.ceil(cols / align) * align


def psum_bytes(config, buffers):
    """PSUM bytes per partition ``buffers`` take, ``(shape, bits, slots)``
    each: rows on the partitions, each run's columns as ``psum_run_cols``
    lays them, an element of under 16 bits two bytes apart, as TensorE
    writes an 8-bit transpose."""
    total = 0
    for shape, bits, slots in buffers:
        rows, cols = rows_cols(shape)
        blocks = math.ceil(rows / config.partitions)
        run = psum_run_cols(rows, cols, bits)
        total += slots * blocks * run * max(bits, 16) // 8
    return total


def footprints(buffers, scratch):
    """``(shape, bits, slots, space)`` of each of ``buffers``
    (``TrainiumPlacement.buffers``) and ``scratch``
    (``TrainiumPlacement.scratch``), a buffer's element width the stored
    one."""
    return [
        (shape, bits, slots, space)
        for _, shape, _, bits, slots, space in buffers
    ] + [
        (shape, 8 * dtype.itemsize, slots, space)
        for _, shape, dtype, slots, space in scratch
    ]


def fits_psum(config, buffers, scratch):
    """Whether a kernel's ``buffers`` and ``scratch`` in PSUM fit the core
    (``footprints``), each slot within a bank, or a slot of several runs
    of 128 rows (a pair of an interleaved stack's parts, ``run_groups``)
    one whole bank a run: the writer holds a PSUM tile as one array per
    bank, and an access lies within one."""
    psum = [
        (shape, bits, slots)
        for shape, bits, slots, space in footprints(buffers, scratch)
        if space == LOCAL
    ]
    for shape, bits, _ in psum:
        slot = psum_bytes(config, [(shape, bits, 1)])
        if slot <= config.psum_bank_bytes:
            continue
        run = psum_bytes(config, [((1, rows_cols(shape)[1]), bits, 1)])
        if run != config.psum_bank_bytes:
            return False
    return psum_bytes(config, psum) <= config.psum_bytes


def sbuf_placed_bytes(config, buffers, scratch):
    """SBUF bytes a kernel's ``buffers`` and ``scratch`` in SBUF take
    (``footprints``)."""
    p = config.partitions
    return sum(
        slots * sbuf_bytes(*rows_cols(shape), bits, p)
        for shape, bits, slots, space in footprints(buffers, scratch)
        if space == SRAM
    )


def half_bank_blocks(config, bits):
    """The 128-row blocks of ``bits``-wide elements TensorE transposes side
    by side into a PSUM tile of half a bank, so two such tiles share a
    bank: one copy moves them all out of PSUM.  An 8-bit transpose writes
    every other element, so an element takes 16 bits at least."""
    block = config.partitions * max(bits, 16) // 8
    return max(1, config.psum_bank_bytes // 2 // block)


@dataclass(frozen=True)
class TrainiumPlacement(Placement):
    """A tiling's placement on a NeuronCore: beside what every backend
    places, every buffer a flash attention's builder allocates and the
    regions the ops of a pass list compute in.

    Attributes:
        buffers: Every buffer a flash attention's builder allocates, at
            every level -- its operands' and output's SBUF tiles, the SBUF
            tiles beside them and the PSUM boxes its matmuls and transposes
            write: ``(role, shape, dtype, bits, slots, space)`` each,
            ``dtype`` the one it is allocated at, ``bits`` the width it is
            stored at (8 for FP8 values the graph carries in bfloat16),
            ``space`` the ``MemoryLevel``.  Empty for a kernel built from a
            pass list, whose buffers the list names.
        scratch: The regions an op of a pass list computes in beside its
            operands, SBUF tiles and PSUM boxes: ``(name, shape, dtype,
            slots, space)`` each, its pass list's (``Pass.scratch``), as
            placed.
        spread_parts: The partitions a kernel of vector ops cuts its tiles
            across, row-major (``TrainiumVectorPlanner.row_parts``);
            ``None`` for a kernel whose tiles keep their rows on the
            partitions.
        plan: The ``KernelPlan`` of the tiling a kernel of a pass list was
            fitted under, which the cost and the builders read; ``None``
            for a flash attention.
    """

    buffers: tuple = ()
    scratch: tuple = ()
    spread_parts: int | None = None
    plan: object = field(default=None, compare=False, repr=False)


def target_engines(target):
    """The engines of the passes an op of ``target`` makes over its tile, in
    order."""
    if target in SOFTMAX_OPS:
        return SOFTMAX_PASSES
    if target in LAYER_NORM_OPS:
        return LAYER_NORM_PASSES
    if target in RMS_NORM_OPS:
        return RMS_NORM_PASSES
    if target is torch.ops.quantized_ops.quantize.default:
        return QUANTIZE_PASSES
    if target in SELECTS:
        return TOP_K_PASSES
    return ("scalar" if target in SCALAR_OPS else "vector",)


# The sums whose blocks of a tile VectorE adds, and with them the
# reductions whose blocks it combines (``sums_blocks``).
BLOCK_ADDS = (torch.ops.aten.sum.dim_IntList, torch.ops.aten.mean.dim)
BLOCK_SUMS = BLOCK_ADDS + (
    torch.ops.aten.amax.default,
    torch.ops.aten.amin.default,
)


def sums_blocks(op, rank):
    """Whether ``op`` sums, averages, maxes or mins its operand, of ``rank``
    dims, over its second-last dim alone, kept or dropped: the writer lays
    such a loaded operand out with that dim and the last on the free axis
    (``Split``) and combines the blocks of columns
    (``KernelWriter.block_sum``); the rows it reduces lie on other
    partitions as a tile's rows lie (``ROWS``), where no engine but TensorE
    adds them."""
    if op.target not in BLOCK_SUMS or rank < 3:
        return False
    dims = [d % rank for d in get_arg_value(op, 1, "dim", None) or ()]
    return dims == [rank - 2]


def select_k(op):
    """How many of each row's largest values select ``op`` (``SELECTS``)
    keeps: a ``topk``'s ``k``, a ``max``'s one."""
    return op.args[1] if op.target is TOP_K else 1


def unit_of(op):
    """Which engine runs ``op``, Trainium's ``Backend.unit_of``: the host
    program for scalar work (``is_scalar_work``), no engine (``HOST_UNIT``
    with a ``cpu_reason``) for an op ``transform()`` rewrites into ops
    engines compute (``rewritten.rewrite_reason``) or one that computes and
    that no writer or builder builds (``forms.entry_of``), TensorE for a GEMM, a
    ``block_gemm`` or a depthwise conv, else the engine of the op's first
    pass over its tile (``target_engines``); an engine computes every other
    op.  The planner records each pass's engines in ``Pass.units`` itself:
    one instruction form runs on its own engine, and a transpose may go
    through TensorE.

    Raises:
        NotImplementedError: ``op`` is one no engine computes and no
            rewrite takes (``rewrite_reason``).
    """
    if is_scalar_work(op):
        reason = f"{op.name} is scalar work: the host computes one element"
        return OpUnit(HOST_UNIT, reason, scalar_work=True)
    reason = rewrite_reason(op)
    if reason is not None:
        return OpUnit(HOST_UNIT, reason)
    if computes(op) and entry_of(op) is None:
        reason = (
            f"{op.name}: no Trainium writer or builder builds "
            f"{op_name(op)} (no entry in forms.py)"
        )
        return OpUnit(HOST_UNIT, reason)
    if is_gemm_op(op) or is_depthwise(op) or op.target is BLOCK_GEMM:
        return OpUnit("tensor")
    return OpUnit(target_engines(op.target)[0])


def pass_engines(targets):
    """The engine of each pass ops of ``targets`` make over a tile, in order;
    a ``quantize_mx`` is left to ``quantize_mx_busy`` and a K-major RMS norm
    to ``rms_norm_kmajor_busy``."""
    return tuple(
        engine
        for target in targets
        if target not in (QUANTIZE_MX, RMS_NORM_KMAJOR)
        for engine in target_engines(target)
    )


def extents(n, size):
    """The extents of ``n`` cut into pieces of at most ``size``."""
    return [min(size, n - start) for start in range(0, n, size)]


def stored_fp8(stored):
    """The 8-bit float format of a tensor stored as ``stored`` (its
    ``meta["dtype"]``, a buffer's ``logical_dtype``), or ``None`` when it is
    stored otherwise."""
    if not isinstance(stored, str):
        return None
    fmt = MinifloatDtype.parse(stored)
    return fmt if fmt is not None and fmt.bits == 8 else None


def takes_double_row(operands):
    """Whether TensorE's ``double_row`` mode multiplies a matmul's
    ``operands``, ``(stored, layout)`` each -- how it is stored
    (``stored_fp8``) and laid out (``tile_layouts``): both 8-bit floats, in
    rows or ``Split``, neither copied onto more partitions nor cut across
    them.  The cost model prices a matmul by it and the writer writes one
    by it."""
    return all(
        stored_fp8(stored) is not None
        and not isinstance(layout, (Replicated, Spread))
        and layout != REPLICATED
        for stored, layout in operands
    )


def pair_distance(steps):
    """Chunks apart the two 128-deep chunks of a ``double_row`` matmul are,
    its operand tiles holding consecutive chunks ``steps`` elements apart:
    the fewest that put each operand's pair a multiple of
    ``DOUBLE_ROW_STEP`` elements apart, ``None`` when a pair that far apart
    is more than ``AP_STEP_MAX`` elements apart."""
    distance = max(
        DOUBLE_ROW_STEP // math.gcd(s, DOUBLE_ROW_STEP) for s in steps
    )
    if max(abs(s) for s in steps) * distance > AP_STEP_MAX:
        return None
    return distance


def contraction_runs(depth, distance):
    """The 128-deep chunks, ``(start, stop)``, each ``nc_matmul`` contracts
    along a contraction of ``depth``: given a ``distance`` (FP8 operands,
    ``pair_distance``), one ``double_row`` matmul per chunk of the first
    half of each whole block of ``2 * distance`` chunks, with the chunk
    ``distance`` after it; every other chunk, and every chunk without a
    ``distance``, alone."""
    chunks = [
        (lo, min(depth, lo + PARTITIONS)) for lo in range(0, depth, PARTITIONS)
    ]
    if distance is None:
        return [[c] for c in chunks]
    block = 2 * distance
    paired = depth // (block * PARTITIONS) * block
    pairs = [
        [chunks[b + c], chunks[b + c + distance]]
        for b in range(0, paired, block)
        for c in range(distance)
    ]
    return pairs + [[c] for c in chunks[paired:]]


def rows_cols(shape):
    """A tile shape as ``(rows, cols)``: its last dim is free, and every
    leading dim stacks onto the partitions."""
    if not shape:
        return 1, 1
    return math.prod(shape[:-1]), shape[-1]


def row_step(rows, cols, views):
    """Rows of a matmul's result ``[rows, cols]`` one slice evicts: 128, or
    when an op riding it views its rows split, ``[..., group, cols]``
    (``views``: the shapes the riding views give the result), the most
    whole groups 128 holds, so each slice's rows are a box of the view;
    a group longer than 128, its largest divisor that is not."""
    step = PARTITIONS
    for shape in views:
        if len(shape) < 2 or shape[-1] != cols or math.prod(shape[:-1]) != rows:
            continue
        group = shape[-2]
        if group <= step:
            step = step // group * group
        else:
            step = max(d for d in range(1, step + 1) if group % d == 0)
    return step


# The end ``aten.slice`` takes for its input's end (INT64_MAX).
SLICE_TO_END = torch.iinfo(torch.int64).max


def run_groups(rows, cols, views):
    """How many runs of 128 rows of a matmul's result ``[rows, cols]``, its
    features on the partitions, one eviction reads together: a riding view
    of it as ``[..., blocks, block, cols]`` (an interleaved stacked
    linear's parts, ``block`` rows a pair of parts) with ``block`` whole
    runs of more than one, the runs of each block; else 1.  ``views``: the
    shapes the riding views give the result."""
    for shape in views:
        if len(shape) < 3 or shape[-1] != cols:
            continue
        block = shape[-2]
        if shape[-3] * block != rows:
            continue
        if block > PARTITIONS and block % PARTITIONS == 0:
            return block // PARTITIONS
    return 1


# The convs Trainium's ``transform`` leaves only depthwise ones as
# (``is_depthwise``).
DEPTHWISE_CONVS = (torch.ops.aten.conv1d.default, torch.ops.aten.conv2d.default)


def output_slices(rows, cols, free):
    """``(row, rows)`` of each slice of an output tile of ``rows`` rows of
    ``cols`` positions: as many whole rows as a PSUM bank of ``free``
    columns holds, so a slice's input windows are one access pattern of
    rows and columns."""
    per = max(1, free // cols)
    return [(row, min(per, rows - row)) for row in range(0, rows, per)]


def is_depthwise(op):
    """Whether ``op`` is a depthwise ``conv1d`` or ``conv2d``: TensorE runs
    it in a kernel of vector ops, its channels on the partitions, one
    matmul by a diagonal of weights per tap of its window
    (``KernelWriter.depthwise``).  Trainium's ``transform`` leaves no
    grouped conv but depthwise ones (``layout.refuse_grouped_convs``) and
    has every dense one read its weight contraction-major
    (``CONTRACTION_MAJOR_CONV``, ``layout.store_conv_weights``), so any
    other conv -- an aten one, or a ``quantized_ops.conv2d`` of a quantized
    graph -- is depthwise, whatever group count a tile of its channels
    restates it with (one for a tile of one channel)."""
    if op.op != "call_function":
        return False
    if op.target in DEPTHWISE_CONVS:
        return True
    return is_conv2d(op) and op.kwargs.get("layout") != CONTRACTION_MAJOR_CONV


# The reductions TensorE sums over a tile's rows (``sums_rows``).
ROW_SUMS = ("sum", "mean")


def sums_rows(op, shape):
    """Whether reduction ``op`` of an input of ``shape`` sums, or averages,
    every row of the input's tile into one (``rows_cols``): it reduces every
    leading dim longer than 1 and not the last.  TensorE sums such rows by a
    matmul of a ones column (``KernelWriter.row_sum``); VectorE sums along
    a row only.  A sum over the second-last dim alone is a block sum's
    (``sums_blocks``), whose operand lies with that dim on the free axis."""
    if op.op != "call_function" or op_name(op) not in ROW_SUMS:
        return False
    if not is_reduction(op) or len(shape) < 2:
        return False
    if sums_blocks(op, len(shape)):
        return False
    dims = set(reduced_dims(op, len(shape)))
    lead = {d for d in range(len(shape) - 1) if shape[d] > 1}
    return bool(lead) and lead <= dims and len(shape) - 1 not in dims


# The reductions the writer takes over groups of a tile's rows
# (``row_groups``).
ROW_GROUP_REDUCTIONS = ("sum", "mean", "amax", "amin")


def row_groups(op, shape):
    """How many consecutive rows of a tile of ``shape`` in rows
    (``rows_cols``) reduction ``op`` reduces into each row of its result,
    or ``None``: it reduces a block of dims ending at the second-last (the
    dims of 1 inside it aside) and not the last, and its groups of rows
    divide the 128 partitions, so each 128-row run holds whole groups.  The
    writer reduces such groups of a tile its kernel computes by moving each
    run's rows onto the free axis on TensorE (``KernelWriter.group_reduce``)."""
    if op.op != "call_function" or op_name(op) not in ROW_GROUP_REDUCTIONS:
        return None
    rank = len(shape)
    if not is_reduction(op) or rank < 2:
        return None
    dims = [d for d in reduced_dims(op, rank) if shape[d] > 1]
    if not dims or rank - 1 in dims:
        return None
    block = [d for d in range(dims[0], rank - 1) if shape[d] > 1]
    if dims != block:
        return None
    group = math.prod(shape[d] for d in block)
    return group if PARTITIONS % group == 0 else None


def is_group_norm(op):
    """Whether ``op`` is a group norm: of feature maps ``[batch, channels,
    rows, columns]``, the only ones its planner builds."""
    return op_name(op) == "group_norm"


def holds_channels_on_partitions(op):
    """Whether ``op`` computes on feature maps that lie with their channels
    on the partitions and their positions flattened on the free dim
    (``split_layouts``): a depthwise ``conv2d``, a max pool or an average
    pool, which slide a 2-D window over them, or a group norm of them,
    which reduces each channel's positions."""
    if is_pooling(op) or is_group_norm(op):
        return True
    return is_depthwise(op) and op_name(op) == "conv2d"


def _widened_tiles(kernel_pass):
    """``{buffer name: Split(lead)}`` of the buffers of a matmul's pass one
    dim longer than the matmul's result, when the ops riding it read the
    result in an interleaved stacked linear's parts (``[.., 2F]`` viewed as
    ``[.., F / g, 2g]``, ``_is_part_window``) or broadcast along a new dim
    (``post[..., 4, 1] * out[..., None, :]``, a tile holding more elements
    than the result's).  Each lies with the result's rows on the
    partitions and the rest beside them, as the result does."""
    ops = pass_ops(kernel_pass)
    gemms = [op for op in ops if is_gemm_op(op)]
    if not gemms:
        return {}
    gemm = gemms[0]
    if writes_transposed(gemm):
        # Its features lie on the partitions: a part's blocks are runs of
        # them, laid in rows as they are.
        return {}
    read = pass_reads(kernel_pass)
    operands = [read.get(arg) for arg in gemm.args[:2]]
    if not all(hasattr(spec, "tile_sizes") for spec in operands):
        return {}
    rank = max(len(spec.tile_sizes) for spec in operands)
    activation, weight = (tuple(spec.tile_sizes) for spec in operands)
    # The result tile's elements: the activation's rows by the weight's
    # columns.
    result = math.prod(activation) * weight[-1] // weight[-2]
    wider = [
        entry
        for entry in [*kernel_pass.in_specs, *kernel_pass.out_specs]
        if len(getattr(entry, "tile_sizes", ()) or ()) == rank + 1
    ]
    parts = any(_is_part_window(op, gemm) for op in ops)
    broadcast = any(math.prod(entry.tile_sizes) > result for entry in wider)
    if not parts and not broadcast:
        return {}
    return {window_of(entry)[0].name: Split(rank - 1) for entry in wider}


def _is_part_window(op, gemm):
    """Whether ``op`` is a window of the last dim of a view splitting the
    last dim of ``gemm``'s result (or of the sum a split reduction adds it
    to) into blocks: one part of an interleaved stacked linear."""
    if op_name(op) != "slice" or not isinstance(op.args[0], torch.fx.Node):
        return False
    view = op.args[0]
    if view.op != "call_function" or op_name(view) not in ("view", "reshape"):
        return False
    source = view.args[0]
    return source is gemm or (
        source.target is torch.ops.aten.add.Tensor
        and gemm in source.all_input_nodes
    )


def split_layouts(passes):
    """``{buffer name: Split(lead)}`` of each buffer of a kernel with pass
    list ``passes`` whose tile does not lie in rows (``rows_cols``) but with
    its first ``lead`` dims on the partitions and the others flattened
    beside them (``tile_layouts.Split``), decided for the buffer itself:

    - in a kernel of a conv2d (dense or depthwise) or a pool, each buffer of
      a 4-D tile, a feature map ``[batch, channels, rows, columns]`` or a
      depthwise conv's weight ``[channels, 1, kH, kW]``, with lead 2, but a
      dense conv's weight, stored ``[in, kH, kW, out]``, with lead 1;
    - the bias of a depthwise conv and the weight and bias of a group
      norm, one value per channel, with lead 1, a column the op reads on
      every partition;
    - in a matmul's pass whose ops behind the matmul view its result with
      one dim more (an interleaved stacked linear's parts, a result read
      broadcast along a new dim), each buffer of that rank it reads or
      writes, the result's rows on the partitions and the rest beside them
      (``_widened_tiles``);
    - a loaded tile a sum over its second-last dim reads (``sums_blocks``),
      that dim and the last on the free axis, so VectorE adds its blocks of
      columns (a tile the kernel computes stays in rows: such a sum of it
      reduces groups of its rows, ``KernelWriter.group_reduce``);
    - a gather's positions, one to a partition (lead its rank);
    - and each buffer a pass of no TensorE op reads or writes beside one so
      laid out, of its tile shape: the pass computes elementwise on its
      tiles of one shape, which lie alike.

    Raises:
        CannotFuse: A per-channel operand is no kernel input tile of one
            dim: a form the compiler does not build (``not_built``), which a
            fusion trial or a tiling may reach.
    """
    ops = [op for kernel_pass in passes for op in pass_ops(kernel_pass)]
    buffers = kernel_buffers(passes)
    layouts = {}
    if any(holds_channels_on_partitions(op) or is_conv2d(op) for op in ops):
        layouts = {
            spec.name: Split(2)
            for spec in buffers
            if len(getattr(spec, "tile_sizes", ()) or ()) == 4
        }
    for kernel_pass in passes:
        read = pass_reads(kernel_pass)
        layouts.update(_widened_tiles(kernel_pass))
        source = kernel_pass.in_specs[0] if kernel_pass.in_specs else None
        for op in pass_ops(kernel_pass):
            if is_conv2d(op) and not is_depthwise(op):
                layouts[window_of(read[op.args[1]])[0].name] = Split(1)
                continue
            if op.target in GATHERS:
                # The positions: the one buffer the gather's pass loads (its
                # table stays in HBM, a kernel input passed whole).
                positions = next(
                    window_of(entry)[0]
                    for entry in kernel_pass.in_specs
                    if not isinstance(entry, int)
                )
                layouts[positions.name] = Split(len(positions.tile_sizes))
                continue
            sizes = getattr(source, "tile_sizes", None)
            if (
                isinstance(window_of(source)[0], InputSpec)
                and sizes is not None
                and sums_blocks(op, len(sizes))
            ):
                layouts[window_of(source)[0].name] = Split(len(sizes) - 2)
                continue
            if is_depthwise(op):
                columns = [get_arg_value(op, 2, "bias", None)]
            elif is_group_norm(op):
                columns = [
                    get_arg_value(op, 2, "weight", None),
                    get_arg_value(op, 3, "bias", None),
                ]
            else:
                continue
            for column in columns:
                if column is None:
                    continue
                spec = read.get(column)
                shape = tuple(getattr(spec, "tile_sizes", ()) or ())
                if len(shape) != 1:
                    raise CannotFuse(
                        f"{op.name}: a per-channel operand {shape} that is "
                        "no kernel input of one dim",
                        not_built=True,
                    )
                layouts[window_of(spec)[0].name] = Split(1)
    return _laid_alike(passes, layouts)


def _laid_alike(passes, layouts):
    """``layouts`` (by buffer name) with each buffer a pass of no TensorE op
    reads or writes beside a buffer of its tile shape that ``layouts`` lays
    out laid out as that one, repeated until nothing changes
    (``split_layouts``)."""
    groups = []
    for kernel_pass in passes:
        if any(is_gemm_op(op) for op in pass_ops(kernel_pass)):
            continue
        if STAGED_TRANSPOSES in dict(kernel_pass.scratch):
            continue
        specs = [
            window_of(entry)[0]
            for entry in (*kernel_pass.in_specs, *kernel_pass.out_specs)
            if not isinstance(entry, int)
        ]
        by_shape = {}
        for spec in specs:
            by_shape.setdefault(tuple(spec.tile_sizes), set()).add(spec.name)
        groups += [names for names in by_shape.values() if len(names) > 1]
    changed = True
    while changed:
        changed = False
        for names in groups:
            laid = [layouts[name] for name in names if name in layouts]
            if not laid:
                continue
            for name in names - set(layouts):
                layouts[name] = laid[0]
                changed = True
    return layouts


def tensor_operands(passes):
    """Names of the buffers of a kernel with pass list ``passes`` that only
    TensorE reads, on their own partitions: a matmul's operands and the
    source of a pass TensorE transposes a tile in (``STAGED_TRANSPOSES``),
    reached through views alone."""
    on_tensor, elsewhere = set(), set()
    for kernel_pass in passes:
        transposes = STAGED_TRANSPOSES in dict(kernel_pass.scratch)
        for node, entry in pass_reads(kernel_pass).items():
            spec, _ = window_of(entry)
            if isinstance(spec, int):
                continue
            readers, pending = [], list(node.users)
            while pending:
                user = pending.pop()
                if user.op == "call_function" and is_nop(user):
                    pending += list(user.users)
                else:
                    readers.append(user)
            tensor_only = transposes or all(
                user.op == "call_function" and is_gemm_op(user)
                for user in readers
            )
            (on_tensor if tensor_only else elsewhere).add(spec.name)
    return on_tensor - elsewhere


def _broadcasts(shape, other):
    """Whether a tensor of ``shape`` broadcasts to ``other``."""
    try:
        return torch.broadcast_shapes(shape, other) == torch.Size(other)
    except RuntimeError:
        return False


def copied_tiles(passes, spread_parts=None):
    """Buffer name -> partitions of each buffer of a kernel with pass list
    ``passes`` the writer copies onto more partitions than its rows take
    (``layouts.Replicated``): an engine reads an operand on the partitions
    it computes on.

    Of the buffers an engine reads -- all but the scratch regions, the
    buffers only TensorE reads (``tensor_operands``) and a transposing
    load's staging (``MatmulRound.staged_loads``) -- a tile of one row (or
    one element) is copied onto the kernel's partitions, its tiles' most
    rows, at most 128, and a tile of several rows onto the most rows, at
    most 128, of the tiles of more rows it broadcasts to.  In a kernel whose
    tiles are cut across ``spread_parts`` partitions, each buffer of one
    element is copied onto those.
    """
    buffers = kernel_buffers(passes)
    if spread_parts is not None:
        return {
            spec.name: spread_parts
            for spec in buffers
            if math.prod(spec.tile_sizes) == 1
        }
    held = tensor_operands(passes) | {
        spec.name for kernel_pass in passes for _, spec in kernel_pass.scratch
    }
    engine = [spec for spec in buffers if spec.name not in held]
    shapes = {tuple(spec.tile_sizes) for spec in engine}
    most = max((rows_cols(shape)[0] for shape in shapes), default=1)
    copies = {}
    for spec in engine:
        shape = tuple(spec.tile_sizes)
        rows = rows_cols(shape)[0]
        if rows == 1:
            parts = most
        else:
            parts = max(
                (
                    rows_cols(other)[0]
                    for other in shapes
                    if rows_cols(other)[0] > rows and _broadcasts(shape, other)
                ),
                default=0,
            )
        parts = min(parts, PARTITIONS)
        if rows < parts:
            copies[spec.name] = parts
    return copies


def layout_rows_cols(spec, layouts):
    """Buffer ``spec``'s tile as ``(rows, cols)`` as it lies on chip: its
    first ``lead`` dims on the partitions when ``layouts`` (by buffer name,
    ``split_layouts`` or ``KernelPlan.layouts``) lays it ``Split``, else
    in rows (``rows_cols``)."""
    shape = tuple(spec.tile_sizes)
    layout = layouts.get(spec.name)
    if not isinstance(layout, Split):
        return rows_cols(shape)
    return math.prod(shape[: layout.lead]), math.prod(shape[layout.lead :])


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


def row_partition(row, span=PARTITIONS):
    """The partition row ``row`` of an on-chip tile lies on (``rows_cols``):
    the rows go round ``span`` partitions, row ``j`` on partition
    ``j % span``, ``j // span`` the block it is in."""
    return row % span


def widest_bits(node):
    """The widest element among ``node``'s outputs."""
    bits = node_dtype_bits(node)
    return max(bits) if isinstance(bits, list) else bits


def held_bits(dtype):
    """The width NKI holds an element of ``dtype`` at (``HELD_BITS``)."""
    return HELD_BITS.get(dtype) or get_dtype_width(dtype)


def spec_bits(spec):
    """The width a buffer of a pass list stores its elements at, as NKI
    holds them (``held_bits``)."""
    if spec.logical_dtype is None:
        return held_bits(spec.dtype)
    return get_dtype_width(spec.logical_dtype)


def _scattered_into(write, value):
    """The buffer write ``write`` makes the store of ``value`` into, when
    bufferization makes it the store of the kernel computing ``value``: a
    ``slice_scatter`` / ``select_scatter`` of it, a ``copy_`` of it (a
    state write), or an ``index_put`` of it at constant positions (a
    runtime position stays the program's own write); else ``None``."""
    if write.target in SCATTERS + (COPY,) and write.args[1] is value:
        base = write.args[0]
    else:
        indexed = index_write(write)
        if indexed is None or indexed[3] is not value:
            return None
        base, _, index, _ = indexed
        if index.op != "get_attr":
            return None
    while isinstance(base, torch.fx.Node) and base.target in SCATTERS:
        base = base.args[0]
    root = viewed_root(base)
    if root.op in ("placeholder", "get_attr") or root.target in EMPTY:
        return root
    return None


def taken_tensors(node):
    """The tensors kernel ``node`` stores a result into without making
    them, as ``(value, window)``: each buffer -- an input, a weight or
    state, or an ``empty`` the program makes -- a result of it, through
    views, is written into (``_scattered_into``), which bufferization makes
    the kernel's store into a window of that buffer.  ``window`` is the
    view of a meta tensor laid out as the buffer that the write stores
    into, which the kernel returns alone for the program to copy in
    (``KernelWriter._retarget``); ``None`` for a write into no one window,
    or one the kernel also reads an element of (its sweep's loads then run
    beside its stores, for which the writer copies the tensor whole), for
    which the kernel copies the tensor whole into a result of its own at its
    start (``KernelWriter._write_into_argument``)."""
    results = [node] + [u for u in node.users if u.target is operator.getitem]
    taken = {}
    for result in results:
        pending = [(result, user) for user in result.users]
        while pending:
            value, user = pending.pop()
            if user.op != "call_function":
                continue
            if is_nop(user):
                pending += [(user, reader) for reader in user.users]
                continue
            root = _scattered_into(user, value)
            if root is None:
                continue
            window = _scattered_window(user, root)
            if window is not None and _reads_window(node, root, window):
                window = None
            taken[root] = (root.value, window)
    return list(taken.values())


def _reads_window(node, root, window):
    """Whether kernel ``node`` reads an element of ``window`` (a view of a
    meta tensor laid out as buffer ``root``'s value): through an input
    naming ``root``'s storage whose view of it is no box apart from the
    window (``_box``)."""
    stored = _box(window)
    for value in kernel_inputs(node):
        if viewed_root(value) is not root:
            continue
        read = _box(_meta_view(value, root))
        if read is None or stored is None:
            return True
        if all(
            read_start < stored_stop and stored_start < read_stop
            for (read_start, read_stop), (stored_start, stored_stop) in zip(
                read, stored
            )
        ):
            return True
    return False


def _box(view):
    """``[(start, stop)]`` per dim of the dense tensor meta view ``view``
    names a box of, from its root's strides (``view._base``); ``None`` when
    its elements are no box (a dim stepping by no one dim's stride, or
    running past that dim's end)."""
    base = view._base if view._base is not None else view
    dims = sorted(
        (d for d in range(base.dim()) if base.shape[d] > 1),
        key=lambda d: -base.stride(d),
    )
    offset, box = view.storage_offset(), [(0, 1)] * base.dim()
    for d in dims:
        start, offset = divmod(offset, base.stride(d))
        box[d] = (start, start + 1)
    if offset:
        return None
    by_stride = {base.stride(d): d for d in dims}
    spanned = set()
    for size, stride in zip(view.shape, view.stride()):
        if size == 1:
            continue
        d = by_stride.get(stride)
        if d is None or d in spanned or box[d][0] + size > base.shape[d]:
            return None
        spanned.add(d)
        box[d] = (box[d][0], box[d][0] + size)
    return box


def _meta_view(value, root):
    """``value``, a view of buffer ``root``, replayed through its views on
    a meta tensor laid out as ``root``'s value."""
    if value is root:
        tensor = root.value
        return torch.empty_strided(
            tensor.shape, tensor.stride(), dtype=tensor.dtype, device="meta"
        )
    source = _meta_view(value.args[0], root)
    return value.target(source, *value.args[1:], **value.kwargs)


def _scattered_window(write, root):
    """The window of buffer ``root`` that write ``write`` stores into, as
    a view of a meta tensor laid out as ``root``'s value: a
    ``slice_scatter`` or ``select_scatter`` of step one, a ``copy_`` into
    a view of it, or an ``index_put`` at a constant ascending run of
    positions (which bufferization makes a store into the window there);
    else ``None`` (a ``copy_`` into the whole buffer, which the kernel
    stores into as the tensor, not through a window)."""
    if write.target is COPY:
        base = write.args[0]
        return None if base is root else _meta_view(base, root)
    if write.target in SCATTERS:
        base = write.args[0]
    else:
        base, dim, index, value = index_write(write)
        start = _constant_run_start(index, value.value.shape[dim])
        if start is None:
            return None
        end = start + value.value.shape[dim]
    while base.target in SCATTERS:
        base = base.args[0]
    viewed = _meta_view(base, root)
    if write.target not in SCATTERS:
        dim %= viewed.dim()
        return viewed[(slice(None),) * dim + (slice(start, end),)]
    dim = get_arg_value(write, 2, "dim", 0)
    if write.target is torch.ops.aten.select_scatter.default:
        return viewed.select(dim, get_arg_value(write, 3, "index"))
    start = get_arg_value(write, 3, "start", None)
    end = get_arg_value(write, 4, "end", None)
    if get_arg_value(write, 5, "step", 1) != 1:
        return None
    return viewed[(slice(None),) * (dim % viewed.dim()) + (slice(start, end),)]


def _constant_run_start(index, length):
    """The first position of constant positions ``index`` (a ``get_attr``)
    when they are ``length`` consecutive ascending ones, judged as
    bufferization judges them (``view_lowering._run_start``): by the call
    computing the constant, an ``arange`` of step one or a ``full`` naming
    one position; else ``None``."""
    producer = index.meta.get("producer")
    if not isinstance(producer, torch.fx.GraphModule):
        return None
    (output,) = producer.graph.find_nodes(op="output")
    call = output.args[0]
    if not isinstance(call, torch.fx.Node) or call.op != "call_function":
        return None
    if call.target is torch.ops.aten.full.default and length == 1:
        start = call.args[1]
    elif call.target is torch.ops.aten.arange.start_step:
        start, end = call.args[:2]
        step = call.args[2] if len(call.args) > 2 else 1
        if step != 1 or end - start != length:
            return None
    else:
        return None
    return start if isinstance(start, int) and start >= 0 else None


# The relayouts a chain of the writer's only re-maps elements through.
CHAIN_RELAYOUTS = (torch.ops.aten.permute.default, torch.ops.aten.view.default)


def _mx_extents(shape, axis, block):
    """``(depth, other)`` of an MX tile ``shape``: the contraction it spans
    along ``axis``, whose elements each stand for ``block`` (32 for a scale
    tile, 1 for codes), and its elements along every other dim."""
    return shape[axis] * block, math.prod(shape) // shape[axis]


def whole_chunks(depth, partitions):
    """Whether an MX GEMM contracting ``depth`` runs whole 512-element
    chunks, one ``nc_matmul_mx`` each."""
    return depth > 0 and depth % (partitions * MX_PACK) == 0


def quantizable(extent, partitions):
    """Whether ``quantize_mx`` writes ``extent`` contraction elements in
    place: whole chunks, or whole quadrants inside one chunk (an attention
    head's 128)."""
    chunk = partitions * MX_PACK
    return (
        extent > 0
        and extent % (QUADRANT * MX_PACK) == 0
        and (extent % chunk == 0 or chunk % extent == 0)
    )


def pass_reads(kernel_pass):
    """What each placeholder of ``kernel_pass``'s graph reads: its
    ``in_specs`` entry, by placeholder."""
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    return dict(zip(placeholders, kernel_pass.in_specs))


def pass_ops(kernel_pass):
    """The ops pass ``kernel_pass`` of a pass list runs, in order."""
    return [
        node
        for node in kernel_pass.graph.nodes
        if node.op == "call_function" and node.target is not operator.getitem
    ]


# The key of the PSUM tiles of a pass transposing a tile on TensorE, and
# the stem of their box's name.
STAGED_TRANSPOSES = "staged_transposes"
# A transposing load's PSUM box, the activation's and the weight's, and
# its staging slots, each by the scratch key its pass names it by.
ACTIVATION_LOAD = "activation_load"
WEIGHT_LOAD = "weight_load"
LOAD_STAGING = {
    ACTIVATION_LOAD: "activation_staging",
    WEIGHT_LOAD: "weight_staging",
}


def computes(op):
    """Whether ``op`` does arithmetic an engine runs: a view, a relayout or
    a cast only re-maps the elements another instruction reads."""
    return not (
        is_nop(op) or op.target in CHAIN_RELAYOUTS or not is_compute_op(op)
    )


def op_engines(op):
    """The engines of the instructions ``op`` runs, in order: none for an
    op that does not compute, TensorE's transposes and VectorE for a
    ``quantize_mx``, all three for a K-major RMS norm, TensorE's taps and
    VectorE's diagonals and evictions for a depthwise conv."""
    if not computes(op):
        return ()
    if op.target is QUANTIZE_MX:
        return ("tensor", "vector")
    if op.target is RMS_NORM_KMAJOR:
        return ("scalar", "tensor", "vector")
    if is_depthwise(op):
        return ("tensor", "vector")
    return target_engines(op.target)


def mx_tiles(passes):
    """The MX tiles of a kernel with pass list ``passes``: buffer name ->
    ``(depth, other, scales, result)``, the contraction it spans, its
    elements along every other dim, whether it holds scales, and whether a
    ``quantize_mx`` of the kernel writes it rather than an MX GEMM reads
    it.

    A GEMM on MX operands loads its activation and weight codes and their
    scales, contracting along the activation's last dim and the weight's
    first (K-major); a ``quantize_mx`` stores scales and codes, quantized
    along its last dim, both sized by the codes' extents: a tile narrower
    than a block has no scale column at all.
    """
    tiles = {}
    for kernel_pass in passes:
        nodes = list(kernel_pass.graph.nodes)
        read = pass_reads(kernel_pass)
        returned = next(n for n in nodes if n.op == "output").args[0]
        if not isinstance(returned, (tuple, list)):
            returned = [returned]
        written = dict(zip(returned, kernel_pass.out_specs))
        for node in nodes:
            if node.target in MX_GEMMS:
                operands = {
                    "input": node.args[0],
                    "weight": node.args[1],
                    "input_scale": node.kwargs.get("input_scale"),
                    "weight_scale": node.kwargs.get("weight_scale"),
                }
                for role, operand in operands.items():
                    spec = read.get(operand)
                    if spec is None:
                        continue
                    axis, scales = MX_ROLES[role]
                    block = MX_BLOCK if scales else 1
                    extents = _mx_extents(spec.tile_sizes, axis, block)
                    tiles[spec.name] = (*extents, scales, False)
            if node.target is QUANTIZE_MX:
                items = {
                    user.args[1]: written[user]
                    for user in node.users
                    if user in written
                }
                if len(items) != 2:
                    continue
                extents = _mx_extents(items[1].tile_sizes, -1, 1)
                tiles[items[0].name] = (*extents, True, True)
                tiles[items[1].name] = (*extents, False, True)
    return tiles


def moved_tile(spec, grid=None, full=None, lead=None):
    """The extents of the block a transfer of buffer ``spec`` moves: its
    tile (the landed one, for a load that moves its input), but a padded
    load moves only the part of each block inside its tensor
    (``InputSpec.bounds``, else ``full``) and fills the rest on chip
    (``KernelWriter._padded_load``): each dim from ``lead`` on (the last,
    by default) clamped to the tensor, averaged over the blocks the sweep
    of ``grid`` loads.

    Args:
        spec: The buffer's spec.
        grid: The sweep's grid; ``None`` for a store.
        full: The shape of the tensor the tile is cut from.
        lead: The tile's dims on the partitions, never clamped.
    """
    spec = getattr(spec, "landed", None) or spec
    tile = tuple(spec.tile_sizes)
    pad = getattr(spec, "pad", None)
    if grid is None or not pad or not any(pad):
        return tile
    bounds = spec.bounds or full
    steps = spec.strides or tile
    lead = len(tile) - 1 if lead is None else lead
    extents = list(tile)
    for d in range(lead, len(tile)):
        axis = spec.index_map[d]
        blocks = grid[axis] if axis is not None and axis >= 0 else 1
        inside = 0
        for block in range(blocks):
            start = block * steps[d] - pad[d]
            end = min(start + tile[d], bounds[d])
            inside += max(0, end - max(start, 0))
        extents[d] = inside / blocks
    return tuple(extents)


def transfer_bytes(transfer):
    """HBM bytes one transfer of a tile moves: ``transfer`` -- the
    ``(rows, cols, bits, count)`` runs of its ``dma_copy`` instructions, as
    ``TrainiumModel.buffer_transfer`` describes them and
    ``TrainiumModel.transfer_ns`` prices them -- each moving ``rows`` rows
    of ``cols`` ``bits``-wide elements."""
    return sum(
        rows * math.ceil(cols * bits / 8) for rows, cols, bits, _ in transfer
    )


def moved_bytes(moves, transfer):
    """HBM bytes ``moves`` -- ``(buffer spec, transfers)`` -- carry, each
    transfer of a buffer what ``transfer(spec, load)`` describes
    (``transfer_bytes``), a buffer a load when it is a kernel input."""
    return sum(
        count * transfer_bytes(transfer(spec, isinstance(spec, InputSpec)))
        for spec, count in moves
    )


def buffer_layouts(passes, splits, spread_parts=None):
    """Each buffer of pass list ``passes`` laid out otherwise than in rows,
    by name (``KernelPlan.layouts``): in a kernel whose tiles are cut
    across ``spread_parts`` partitions, ``Spread`` for one of a tile's size
    and for the tiles of its rows and fewer columns (a cat's pieces along
    the last dim, cut so too), ``Replicated`` for one copied onto more
    partitions (``copied_tiles``); in any other kernel ``Replicated`` for a
    copied one, and the ``Split`` that ``splits`` names it by."""
    buffers = kernel_buffers(passes)
    regions = {
        spec.name for kernel_pass in passes for _, spec in kernel_pass.scratch
    }
    copies = copied_tiles(passes, spread_parts)
    if spread_parts is not None:
        shapes = [
            tuple(spec.tile_sizes)
            for spec in buffers
            if spec.name not in regions
        ]
        largest = max(shapes, key=math.prod)
        pieces = {
            shape
            for shape in shapes
            if len(shape) == len(largest)
            and shape[:-1] == largest[:-1]
            and shape[-1] < largest[-1]
        }
    layouts = {}
    for spec in buffers:
        shape = tuple(spec.tile_sizes)
        if spread_parts is not None and (
            math.prod(shape) == math.prod(largest) or shape in pieces
        ):
            layouts[spec.name] = Spread(spread_parts)
        elif spec.name in copies:
            layouts[spec.name] = Replicated(copies[spec.name])
        if spread_parts is None and spec.name in splits:
            layouts[spec.name] = splits[spec.name]
    return layouts


def place(op_model, plan, parts=None, spread=False):
    """The ``TrainiumPlacement`` of a kernel's buffers, as the pass list of
    its ``KernelPlan`` ``plan`` names them, carrying ``plan`` with each
    buffer's layout (``buffer_layouts``); or ``None`` when they do not fit
    the core, the limit they break recorded on ``op_model``
    (``OpModel.refuse``).

    Every buffer the DMA moves takes the slots the bufferizer gives it: two
    for one the sweep moves more than once, one for one it moves once and
    holds.  The staging slots of an operand loaded transposed take that
    operand's count, and any other buffer of the list no DMA moves the
    tiles its region is made of (its spec's).  The writer must lower
    each MX tile -- a GEMM's operands contract whole chunks
    (``whole_chunks``), a ``quantize_mx``'s results are ``quantizable`` --
    the PSUM boxes must fit PSUM, each slot within a bank (``fits_psum``),
    and everything else SBUF.

    Args:
        op_model: The kernel's ``OpModel``; its ``model`` is the
            ``TrainiumModel``.
        plan: The kernel's ``KernelPlan`` under the tiling.
        parts: The partitions the kernel's tiles lie on
            (``TrainiumVector.row_parts``); ``None`` for rows on the
            partitions.
        spread: The tiles are cut across ``parts``.

    A buffer ``split_layouts`` names lies ``Split``, sized so, in a kernel
    whose tiles keep their rows on the partitions.
    """
    model = op_model.model
    config = model.config
    p = config.partitions
    passes, grid = plan.passes, plan.grid
    mx = mx_tiles(passes)
    for depth, _, _, result in mx.values():
        lowerable = quantizable(depth, p) if result else whole_chunks(depth, p)
        if not lowerable:
            return op_model.refuse(MX_TILE_LIMIT)
    regions = {
        spec.name for kernel_pass in passes for _, spec in kernel_pass.scratch
    }
    buffers = kernel_buffers(passes)
    try:
        layouts = split_layouts(passes)
    except CannotFuse as refusal:
        return op_model.refuse(refusal.reason, refusal.not_built)
    # A kernel cut across the partitions lays no tile ``Split``.
    if spread:
        layouts = {}
    # The staging of an operand TensorE transposes on load
    # (``MatmulRound.staged_loads``) holds a tile per slot of the operand.
    staged = {}
    if plan.matmul is not None:
        staged = {
            load.staging.name: load.operand
            for matmul_round in plan.matmul.rounds
            for load in matmul_round.staged_loads
        }

    def moved_slots(spec):
        if buffer_transfers(spec, grid) > 1:
            return PING_PONG_SLOTS
        return 1

    scratch, slots, needed = [], {}, 0
    for spec in buffers:
        shape = tuple(spec.tile_sizes)
        if spec.name in regions:
            count = spec.num_slots
            if spec.name in staged:
                count = moved_slots(staged[spec.name])
            slots[spec.name] = count
            scratch.append((spec.name, shape, spec.dtype, count, spec.space))
            if spec.space == SRAM:
                needed += count * sbuf_bytes(
                    *rows_cols(shape), spec_bits(spec), p
                )
            continue
        if isinstance(spec, ScratchSpec):
            count = spec.num_slots
        else:
            count = moved_slots(spec)
        slots[spec.name] = count
        cut = spread and math.prod(shape) > 1
        if spec.name in layouts:
            rows, cols = layout_rows_cols(spec, layouts)
            needed += count * sbuf_bytes(rows, cols, spec_bits(spec), p)
        else:
            needed += count * model.buffer_sbuf(spec, mx, parts or 1, cut)
    scratch = tuple(sorted(scratch, key=lambda region: region[0]))
    if not fits_psum(config, (), scratch):
        return op_model.refuse(PSUM_LIMIT)
    if needed > config.usable_scratchpad_size:
        return op_model.refuse(SBUF_LIMIT)
    spread_parts = parts if spread else None
    return TrainiumPlacement(
        slots=slots,
        scratch=scratch,
        spread_parts=spread_parts,
        plan=plan.with_layouts(buffer_layouts(passes, layouts, spread_parts)),
    )
