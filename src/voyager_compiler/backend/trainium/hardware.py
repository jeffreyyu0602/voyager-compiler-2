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
from dataclasses import dataclass

import torch

from voyager_compiler.codegen.node_info import (
    LAYER_NORM_OPS,
    NORM_OPS,
    RMS_NORM_OPS,
    SOFTMAX_OPS,
    get_dtype_width,
    is_compute_op,
    is_nop,
    is_scalar_work,
    node_dtype_bits,
)
from voyager_compiler.codegen.tiling import (
    HOST_UNIT,
    PING_PONG_SLOTS,
    MemoryLevel,
    OpUnit,
    Placement,
    ScratchSpec,
    buffer_transfers,
    kernel_buffers,
)
from voyager_compiler.ops import is_gemm_op

from .ops import RMS_NORM_KMAJOR

# SBUF partitions: TensorE's rows, the same on every core.
PARTITIONS = 128
# neuronx-cc takes a ``double_row`` matmul operand ``[128, 2, X]`` only with
# its two 128-row chunks a multiple of this many elements apart.
DOUBLE_ROW_STEP = 16
# The largest step of an access pattern's free dim: neuronx-cc holds it in an
# int16.
AP_STEP_MAX = 2**15 - 1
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

# The ops that reduce each row of their input, so a tile holds whole rows.
ROW_OPS = NORM_OPS | SOFTMAX_OPS
ROW_PASS_BITS = 32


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


def psum_bytes(config, buffers):
    """PSUM bytes per partition ``buffers`` take, ``(shape, bits, slots)``
    each: rows on the partitions, an element of under 16 bits two bytes
    apart, as TensorE writes an 8-bit transpose."""
    total = 0
    for shape, bits, slots in buffers:
        rows, cols = rows_cols(shape)
        blocks = math.ceil(rows / config.partitions)
        total += slots * blocks * cols * max(bits, 16) // 8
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
    """Whether a kernel's ``buffers`` and ``scratch`` in PSUM fit the core,
    each slot within a bank (``footprints``)."""
    psum = [
        (shape, bits, slots)
        for shape, bits, slots, space in footprints(buffers, scratch)
        if space == LOCAL
    ]
    if any(
        psum_bytes(config, [(shape, bits, 1)]) > config.psum_bank_bytes
        for shape, bits, _ in psum
    ):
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
    """

    buffers: tuple = ()
    scratch: tuple = ()
    spread_parts: int | None = None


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
    return ("scalar" if target in SCALAR_OPS else "vector",)


def unit_of(op):
    """Which engine runs ``op``, Trainium's ``Backend.unit_of``: the host
    program for scalar work (``is_scalar_work``), TensorE for a GEMM, else
    the engine of the op's first pass over its tile (``target_engines``);
    an engine computes every other op.  The planner records each pass's
    engines in ``Pass.units`` itself: one instruction form runs on its own
    engine, and a transpose may go through TensorE."""
    if is_scalar_work(op):
        reason = f"{op.name} is scalar work: the host computes one element"
        return OpUnit(HOST_UNIT, reason, scalar_work=True)
    if is_gemm_op(op):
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


def row_partition(row, span=PARTITIONS):
    """The partition row ``row`` of an on-chip tile lies on (``rows_cols``):
    the rows go round ``span`` partitions, row ``j`` on partition
    ``j % span``, ``j // span`` the block it is in."""
    return row % span


def widest_bits(node):
    """The widest element among ``node``'s outputs."""
    bits = node_dtype_bits(node)
    return max(bits) if isinstance(bits, list) else bits


def spec_bits(spec):
    """The width a buffer of a pass list stores its elements at."""
    return get_dtype_width(spec.logical_dtype or spec.dtype)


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


def pass_ops(kernel_pass):
    """The ops pass ``kernel_pass`` of a pass list runs, in order."""
    return [
        node
        for node in kernel_pass.graph.nodes
        if node.op == "call_function" and node.target is not operator.getitem
    ]


# A transposing load's PSUM box, the activation's and the weight's, and
# its staging slots, each by the scratch key its pass names it by.
ACTIVATION_LOAD = "activation_load"
WEIGHT_LOAD = "weight_load"
LOAD_STAGING = {
    ACTIVATION_LOAD: "activation_staging",
    WEIGHT_LOAD: "weight_staging",
}


def staged_loads(kernel_pass):
    """Which inputs of ``kernel_pass`` does TensorE transpose as they load?
    ``(input spec, staging spec, PSUM box spec)`` of each operand of the
    pass's matmul whose staging slots and PSUM box the planner gave the
    pass (``TrainiumGemmPlanner``'s load regions): the DMA lands its tile
    as stored into the staging, then TensorE transposes it through the box
    into its slot.  Empty for a pass with no matmul or no such load."""
    regions = dict(kernel_pass.scratch)
    gemms = [op for op in pass_ops(kernel_pass) if is_gemm_op(op)]
    if not gemms:
        return []
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    found = []
    for position, role in enumerate((ACTIVATION_LOAD, WEIGHT_LOAD)):
        staging = regions.get(LOAD_STAGING[role])
        if staging is None:
            continue
        operand = gemms[0].args[position]
        while operand.op != "placeholder":
            operand = operand.args[0]
        spec = kernel_pass.in_specs[placeholders.index(operand)]
        found.append((getattr(spec, "spec", spec), staging, regions[role]))
    return found


def computes(op):
    """Whether ``op`` does arithmetic an engine runs: a view, a relayout or
    a cast only re-maps the elements another instruction reads."""
    return not (
        is_nop(op) or op.target in CHAIN_RELAYOUTS or not is_compute_op(op)
    )


def op_engines(op):
    """The engines of the instructions ``op`` runs, in order: none for an
    op that does not compute, TensorE's transposes and VectorE for a
    ``quantize_mx``, all three for a K-major RMS norm."""
    if not computes(op):
        return ()
    if op.target is QUANTIZE_MX:
        return ("tensor", "vector")
    if op.target is RMS_NORM_KMAJOR:
        return ("scalar", "tensor", "vector")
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
        placeholders = [n for n in nodes if n.op == "placeholder"]
        read = dict(zip(placeholders, kernel_pass.in_specs))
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


def moved_bytes(moves):
    """DRAM bytes ``moves`` -- ``(buffer spec, transfers)`` -- carry."""
    return sum(
        count * math.ceil(math.prod(spec.tile_sizes) * spec_bits(spec) / 8)
        for spec, count in moves
    )


def place(op_model, passes, grid, parts=None, spread=False, strips=None):
    """The ``TrainiumPlacement`` of a kernel's buffers, as its pass list
    ``passes`` names them, or ``None`` when they do not fit the core, the
    limit they break recorded on ``op_model`` (``OpModel.refuse``).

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
        passes: The kernel's pass list under the tiling.
        grid: The tiling's grid.
        parts: The partitions the kernel's tiles lie on
            (``TrainiumVector.row_parts``); ``None`` for rows on the
            partitions.
        spread: The tiles are cut across ``parts``.
        strips: ``{buffer name: (rows, cols)}`` of a buffer the writer
            lays out in other rows than its tile's: a max pool's input,
            each output row's ``kH`` input rows side by side on its
            partition.  ``None`` for none.
    """
    model = op_model.model
    config = model.config
    p = config.partitions
    mx = mx_tiles(passes)
    for depth, _, _, result in mx.values():
        lowerable = quantizable(depth, p) if result else whole_chunks(depth, p)
        if not lowerable:
            return op_model.refuse(MX_TILE_LIMIT)
    regions = {
        spec.name for kernel_pass in passes for _, spec in kernel_pass.scratch
    }
    buffers = kernel_buffers(passes)
    # The staging of an operand TensorE transposes on load
    # (``staged_loads``) holds a tile per slot of the operand.
    staged = {
        staging.name: spec
        for kernel_pass in passes
        for spec, staging, _ in staged_loads(kernel_pass)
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
        if strips and spec.name in strips:
            rows, cols = strips[spec.name]
            needed += count * sbuf_bytes(rows, cols, spec_bits(spec), p)
        else:
            needed += count * model.buffer_sbuf(spec, mx, parts or 1, cut)
    scratch = tuple(sorted(scratch, key=lambda region: region[0]))
    if not fits_psum(config, (), scratch):
        return op_model.refuse(PSUM_LIMIT)
    if needed > config.usable_scratchpad_size:
        return op_model.refuse(SBUF_LIMIT)
    return TrainiumPlacement(
        slots=slots, scratch=scratch, spread_parts=parts if spread else None
    )
