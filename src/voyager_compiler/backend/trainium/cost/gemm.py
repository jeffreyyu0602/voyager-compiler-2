"""Trainium's GEMM op models: the fit and cost of a kernel around a matmul
(``TrainiumGemm``) and around a matrix-vector one (``TrainiumGemv``).  The
builder writing the matmul's pass is ``bufferize/gemm.py``'s ``build_gemm``.

Both read the kernel's pass list (``plan/gemm.py``): the fit places the
buffers the list names, and the cost prices the ops each pass holds.

A GEMM step ``[rows, depth] x [depth, cols]`` transposes its activation tile
on TensorE one 128 x 128 block at a time and copies the blocks out of PSUM
half a bank at a time (``half_bank_blocks``), runs one ``nc_matmul`` per row
chunk, contraction chunk and moving-operand slice into PSUM, and evicts each
finished slice to SBUF (``gemm_step_busy``); a reduction split over steps
keeps its running sum in PSUM across them.  An activation that lands
K-major needs no transposes, and a K-major GEMM writing its output
transposed (layout ``"cx,ck->kx"``) holds ``cols`` on the PSUM partitions:
the weight is stationary and the activation moves.  An MX GEMM step runs one
``nc_matmul_mx`` per 512-K chunk with no transposes.
"""

import math
import operator
from collections import Counter
from dataclasses import replace

import torch
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.node_info import (
    attention_shapes,
    get_anchor_node,
    is_fully_connected,
    is_kernel_node,
    writes_transposed,
)
from voyager_compiler.codegen.tiling import (
    NO_PASS_LIST,
    CannotFuse,
    Cost,
    InputSpec,
    Loop,
    MatrixLayer,
    OpModel,
    OutputSpec,
    ScratchSpec,
    buffer_transfers,
    guarded_steps,
    kernel_buffers,
    matrix_layer,
    slotted_transfers,
)
from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import get_arg_value

from ..hardware import (
    ACTIVATION_LOAD,
    MX_GEMMS,
    MX_PACK,
    PARTITIONS,
    QUANTIZE_MX,
    WEIGHT_LOAD,
    channel_layouts,
    copied_tiles,
    computes,
    contraction_runs,
    extents,
    half_bank_blocks,
    moved_bytes,
    mx_tiles,
    output_slices,
    pair_distance,
    pass_engines,
    pass_ops,
    place,
    rows_cols,
    spec_bits,
    transfer_bytes,
)
from ..ops import RMS_NORM_KMAJOR, SDPA_KMAJOR
from .vector import rms_norm_kmajor_busy

# The buffers the matmul's pass names beside its operands, by the key
# Trainium's GEMM builder reads them under (``Pass.scratch``): the slices'
# PSUM tiles, and a row-major activation's transposition tiles in PSUM and
# the SBUF tile they are copied into.
RESULTS = "results"
# The op a round of a split reduction adds its product to the sum by.
ACCUMULATE = torch.ops.aten.add.Tensor
TRANSPOSES = "transposes"
TRANSPOSED = "transposed"
# The bits of an entry of a block loop's tables: its block count, each
# block's row positions and its expert.
BLOCK_TABLE_BITS = 32
# The standard deviations either side of a binomial's mean that
# ``expected_blocks`` sums its probabilities over.
BINOMIAL_SPAN = 12
# The op groups the writer computes the matmul's pass in, each with its
# scratch regions: the riding ops' chain on each slice, and a slice's
# product on the step adding the bias.
EVICT_GROUP, PRODUCT_GROUP = "evict", "product"


def first_load_exposed(node):
    """Whether kernel ``node``'s first loads wait in the open rather than
    run under the kernel before it (``TrainiumModel.sweep_ns``).  The step
    compile starts a kernel's loads under a matrix-matrix GEMM or a flash
    attention of several queries before it, which leave the DMA idle, the
    pieces of an activation as that kernel writes them.  After a vector op
    -- a norm, whose output a GEMM reads whole -- or a matrix-vector GEMM or
    attention, which keep the DMA busy, and first in the graph they find
    nothing to overlap.

    ``node`` is judged where it stands in its graph, and the detached copy
    of a group grouping tries (``meta["trial_of"]``, the model's nodes it
    stands for) where its first member stands.  An elementwise op alone
    reading a matrix-matrix GEMM's result (an epilogue grouping gives that
    GEMM) is no kernel before it: it joins the GEMM, which is.
    """
    members = node.meta.get("trial_of") or (node,)
    before = members[0].prev
    while before.op != "root" and (
        not is_kernel_node(before) or before in members or _joins_gemm(before)
    ):
        before = before.prev
    if before.op == "root":
        return True
    anchor = get_anchor_node(before) or before
    if anchor.target is SDPA_KMAJOR:
        return attention_shapes(anchor)[2][-2] == 1
    return not is_gemm_op(anchor) or is_fully_connected(anchor)


def _joins_gemm(node):
    """Whether ``node`` is a bare elementwise op reading the result of a
    matrix-matrix GEMM that only it reads: an epilogue of that GEMM, which
    grouping gives the GEMM's kernel."""
    if node.op != "call_function" or not is_elementwise_op(node):
        return False
    return any(
        is_gemm_op(operand)
        and not is_fully_connected(operand)
        and set(operand.users) == {node}
        for operand in node.all_input_nodes
    )


def gemm_step_busy(
    model,
    rows,
    depth,
    cols,
    bits,
    weight_k_major,
    tail_engines=(),
    tail_quantizes_mx=False,
    num_k=1,
    mx=False,
    prologue=(),
    act_k_major=False,
    *,
    tail_copies,
    store_issue=0.0,
    distance,
):
    """Each engine's busy time on one GEMM step, ``[rows, depth] x [depth,
    cols]``.

    TensorE transposes each 128 x 128 block of an activation stored
    ``[rows, depth]`` -- and of a weight stored ``[cols, depth]`` -- and
    multiplies the activation into PSUM one moving slice at a time; VectorE
    copies the transposed blocks out of PSUM, an activation's half a bank
    of them at a time (``half_bank_blocks``, a short last block alone) and
    a weight's one at a time, and evicts the finished slices.  Given a
    ``distance``, the matmuls contract two 128-deep chunks that many apart
    in one ``double_row`` matmul at ``fp8_matmul_speedup`` times the 16-bit
    rate, a chunk left unpaired at the 16-bit rate (``contraction_runs``).
    FP32 operands multiply at ``fp32_matmul_rate`` of the 16-bit rate and
    transpose at ``fp32_transpose_rate``.  MX operands are stored
    contraction-major, so they need no transposes, and each
    ``nc_matmul_mx`` contracts 512.  The tail's passes run over an output
    tile once its reduction ends, so each of its ``num_k`` steps carries a
    share of them; they read the result in PSUM or the float32 scratch
    tiles after it, so they run at 32-bit width.  The prologue's passes, and
    those beside the matmul, run over the activation tile, each on its
    share of the steps.  A reduction split over steps keeps its running sum
    in PSUM (its ``RESULTS`` tiles), so an output tile is read out of PSUM
    once: by the tail's first pass, or by a copy when no op rides the
    matmul.

    Args:
        model: The ``TrainiumModel``.
        rows: Rows of the activation and output tiles.
        depth: The contraction.
        cols: Columns of the weight and output tiles.
        bits: ``(activation, weight, output)`` element widths.
        weight_k_major: The weight tile lands ``[depth, cols]``, the
            contraction on the partitions.
        tail_engines: ``(engine, share)`` of each pass the tail's
            arithmetic makes, in order (``tail_passes``): its engine and the
            elements it computes per element of the output tile.
        tail_quantizes_mx: The tail runs a ``quantize_mx``.
        num_k: Steps of the reduction.
        mx: The operands are MX.
        prologue: ``(engine, share)`` of each pass the arithmetic ahead of
            the matmul and beside it makes over an activation tile, in
            order (``pass_engines``), ``share`` the fraction of the steps
            it runs on.
        act_k_major: The activation tile lands ``[depth, rows]``, the
            contraction on the partitions.
        tail_copies: Each finished slice is copied out of PSUM: no op rides
            the matmul.
        store_issue: ScalarE's time issuing the step's share of the output
            stores (``TrainiumModel.store_issue_ns``).
        distance: Chunks apart the step's matmuls pair them, ``None`` for
            none.
    """
    config = model.config
    act_bits, weight_bits, _ = bits
    overhead = config.tensor_overhead_cycles
    widths = extents(cols, config.moving_free_max)
    tensor_cycles = 0.0
    busy = Counter()
    doubles = 0
    if mx:
        rate = 1.0
        singles = math.ceil(depth / (config.partitions * MX_PACK))
        transposes = []
    else:
        width = max(act_bits, weight_bits)
        rate = 1.0 if width <= 16 else config.fp32_matmul_rate
        depth_chunks = math.ceil(depth / config.partitions)
        runs = contraction_runs(depth, distance)
        doubles = sum(len(chunks) == 2 for chunks in runs)
        singles = len(runs) - doubles
        transposes = []
        if not act_k_major:
            per_copy = half_bank_blocks(config, act_bits)
            transposes += [
                (r, act_bits, per_copy)
                for r in extents(rows, config.partitions)
            ]
        if not weight_k_major:
            transposes += [
                (c, weight_bits, 1) for c in extents(cols, config.partitions)
            ]
    whole, short = divmod(depth, config.partitions)
    for extent, element_bits, per_copy in transposes:
        if element_bits > 16:
            extent_cycles = extent / config.fp32_transpose_rate
        else:
            extent_cycles = extent
        tensor_cycles += depth_chunks * (extent_cycles + overhead)
        copies = extents(whole, per_copy) + [1] * (short > 0)
        busy["vector"] += sum(
            model.engine_ns("vector", n * extent, element_bits) for n in copies
        )
    evictions = 1 / num_k if tail_copies else 0
    for _ in extents(rows, config.pe_array_size[1]):
        tensor_cycles += singles * sum(w / rate + overhead for w in widths)
        tensor_cycles += doubles * sum(
            2 * w / config.fp8_matmul_speedup + overhead for w in widths
        )
        busy["vector"] += evictions * sum(
            model.engine_ns("vector", w, 32) for w in widths
        )
    busy["tensor"] = tensor_cycles / config.frequency
    tail = [(e, share, 32) for e, share in tail_engines]
    tail_busy = model.passes_busy(tail, rows, cols)
    if tail_quantizes_mx:
        tail_busy.update(model.quantize_mx_busy(rows, cols))
    for engine, ns in tail_busy.items():
        busy[engine] += ns / num_k
    prologue = [(e, share, act_bits) for e, share in prologue]
    busy.update(model.passes_busy(prologue, rows, depth))
    busy["scalar"] += store_issue
    return busy


def tail_passes(ops, shares):
    """``(engine, share)`` of each pass the arithmetic of ``ops`` -- ops of
    a pass list behind its matmul, in order -- makes over the output tile
    (``pass_engines``), ``share`` the elements its instructions run on per
    element of the matmul's result (``TrainiumMatrixPlanner.tail_shares``,
    by op name in ``shares``); an op a pass restates under another name
    (a copy the pass list makes) runs on the whole tile."""
    return [
        (engine, shares.get(op.name, 1.0))
        for op in ops
        for engine in pass_engines([op.target])
    ]


def kmajor_norm_busy(model, kernel_pass):
    """Each engine's busy time on one step of ``kernel_pass`` when it runs a
    K-major RMS norm (``rms_norm_kmajor_busy``, over its output tile, whose
    second-last dim is the hidden dim it normalizes), else none."""
    if not any(op.target is RMS_NORM_KMAJOR for op in pass_ops(kernel_pass)):
        return Counter()
    output = kernel_pass.out_specs[0]
    tile = tuple(getattr(output, "spec", output).tile_sizes)
    return rms_norm_kmajor_busy(model, *rows_cols(tile), tile[-2])


def matmul_passes(passes):
    """Which passes of ``passes`` hold the kernel's matmul?  ``(index,
    pass, matmul)`` of each, in order: one for a reduction of one step, one
    per kind of round for a split one, the last finishing the sum.

    Raises:
        ValueError: No pass holds one.
    """
    found = [
        (index, kernel_pass, node)
        for index, kernel_pass in enumerate(passes)
        for node in pass_ops(kernel_pass)
        if is_gemm_op(node)
    ]
    if not found:
        raise ValueError("the pass list of a kernel around a matmul holds none")
    return found


def running_sum(kernel_pass, anchor):
    """Which op of ``kernel_pass`` adds the product of its matmul
    ``anchor`` to the sum PSUM keeps?  The add of the product and the
    pass's read of its ``RESULTS`` box; ``None`` when the pass reads no
    sum, so its product starts one or is the whole result."""
    box = dict(kernel_pass.scratch)[RESULTS]
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    kept = {
        placeholder
        for placeholder, entry in zip(placeholders, kernel_pass.in_specs)
        if isinstance(entry, ScratchSpec) and entry == box
    }
    for user in anchor.users:
        if user.target is ACCUMULATE and kept & set(user.all_input_nodes):
            return user
    return None


def riding_ops(kernel_pass, anchor):
    """The ops of ``kernel_pass`` that ride the result of its matmul
    ``anchor`` out of PSUM: those behind the matmul, and behind the add to
    the running sum when the pass has one."""
    ops = pass_ops(kernel_pass)
    head = running_sum(kernel_pass, anchor) or anchor
    return ops[ops.index(head) + 1 :]


def reduction_rounds(passes):
    """How many grid steps does the matmul of ``passes`` reduce over?  One
    more than the index its finishing pass is guarded to, 1 for a pass
    that runs every step."""
    _, finishing, _ = matmul_passes(passes)[-1]
    last = [
        value
        for _, value, cond_fn in finishing.guards
        if cond_fn is operator.eq
    ]
    return last[0] + 1 if last else 1


def operand_entries(kernel_pass, anchor):
    """What the matmul ``anchor`` of ``kernel_pass`` reads each operand
    from, by role (``"x"``, ``"w"``, ``"bias"``, ``"input_scale"``,
    ``"weight_scale"``): the ``in_specs`` entry of its placeholder."""
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    read = dict(zip(placeholders, kernel_pass.in_specs))
    operands = {
        "x": anchor.args[0],
        "w": anchor.args[1],
        "bias": get_arg_value(anchor, 2, "bias", None),
        "input_scale": anchor.kwargs.get("input_scale"),
        "weight_scale": anchor.kwargs.get("weight_scale"),
    }
    return {
        role: read[operand]
        for role, operand in operands.items()
        if operand in read
    }


class TrainiumMatmul(OpModel):
    """A kernel around a matmul under ``TrainiumModel``: the fit and the
    cost ``TrainiumGemm`` and ``TrainiumGemv`` share, both read off the
    kernel's pass list.

    Attributes:
        node: The kernel.
        make_passes: Its ``TrainiumMatrixPlanner``.
        model: The ``TrainiumModel``, which prices each step.
        mx: The matmul's operands are MX.
        out_transposed: The output tile is stored ``[cols, rows]``, its
            columns on the partitions (``writes_transposed``).
        first_load_exposed: Its first loads overlap no kernel before it
            (``first_load_exposed``).
    """

    def __init__(self, node, planner, model):
        self.node = node
        self.make_passes = planner
        self.model = model
        anchor = planner.anchor
        self.mx = anchor.target in MX_GEMMS
        self.out_transposed = writes_transposed(anchor)
        self.first_load_exposed = first_load_exposed(node)

    def fit(self, tiling):
        """The kernel's ``TrainiumPlacement`` under ``tiling`` (``place``):
        every buffer its pass list names, the operands' and results' tiles
        in their pipeline slots, in SBUF and PSUM; ``None`` when the tiling
        has no pass list or its buffers do not fit, the reason recorded
        (``OpModel.refuse``)."""
        try:
            passes = self.make_passes(tiling)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        return place(self, passes, self.make_passes.tile(tiling).grid)

    def step_busy(self, tiling):
        """Each engine's busy time on one step of ``tiling``
        (``gemm_step_busy``), read off its pass list: the matmul's pass --
        its transposes when the list gives it transposition tiles or a
        transposing load's box, its matmuls, its evictions -- the passes
        ahead of it on the activation tile, every step, and the ops riding
        it and behind it on the output tile, once its reduction ends; a
        pass TensorE transposes a tile in by
        ``TrainiumModel.transpose_busy``.

        A transposed output holds ``cols`` on the PSUM partitions, so the
        step runs ``[cols, depth] x [depth, rows]``, the weight and the
        activation trading places.

        Args:
            tiling: The tiling.
        """
        if is_conv2d(self.make_passes.anchor):
            return self.conv_step_busy(tiling)
        model = self.model
        planner = self.make_passes
        passes = planner(tiling)
        tile = planner.tile(tiling)
        rows, depth, cols = planner.matmul_tile(tile)
        rounds = matmul_passes(passes)
        opening = rounds[0][0]
        index, kernel_pass, anchor = rounds[-1]
        entries = operand_entries(kernel_pass, anchor)
        placed = {key for key, _ in kernel_pass.scratch}
        outputs = [
            spec
            for spec in kernel_buffers(passes)
            if isinstance(spec, OutputSpec)
        ]
        bits = (
            spec_bits(entries["x"]),
            spec_bits(entries["w"]),
            max(spec_bits(spec) for spec in outputs),
        )
        # The matmuls read the activation ``[depth, rows]`` when it lands
        # K-major, else TensorE's transposes of it ``[depth, 128]``.
        act_step = min(PARTITIONS, rows) if TRANSPOSES in placed else rows
        distance = None
        if max(bits[:2]) <= 8:
            distance = pair_distance((act_step, cols))
        act_k_major = not placed & {TRANSPOSES, ACTIVATION_LOAD}
        weight_k_major = WEIGHT_LOAD not in placed
        if self.out_transposed:
            rows, cols = cols, rows
            bits = (bits[1], bits[0], bits[2])
            act_k_major, weight_k_major = weight_k_major, act_k_major
        riding = riding_ops(kernel_pass, anchor)
        steps = math.prod(tile.grid)
        # The passes ahead of the matmul's, each on its share of the steps:
        # every step for the prologue, fewer for a chain beside it.
        shares = [guarded_steps(p.guards, tile.grid) / steps for p in passes]
        ahead = [
            (engine, shares[position])
            for position, p in enumerate(passes[:opening])
            for engine in pass_engines(
                op.target for op in pass_ops(p) if computes(op)
            )
        ]
        behind = [
            op
            for op in riding
            + [op for p in passes[index + 1 :] for op in pass_ops(p)]
            if computes(op)
        ]
        num_k = reduction_rounds(passes)
        stores = sum(
            buffer_transfers(spec, tile.grid) * model.store_copies(spec)
            for spec in outputs
        )
        store_issue = model.store_issue_ns(stores, steps)
        busy = gemm_step_busy(
            model,
            rows,
            depth,
            cols,
            bits,
            weight_k_major,
            tail_engines=tail_passes(behind, planner.tail_shares),
            tail_quantizes_mx=any(op.target is QUANTIZE_MX for op in behind),
            num_k=num_k,
            mx=self.mx,
            prologue=ahead,
            act_k_major=act_k_major,
            tail_copies=not any(computes(op) for op in riding),
            store_issue=store_issue,
            distance=distance,
        )
        # TensorE's transposes and a K-major RMS norm of a tile ahead run
        # on the pass's steps, behind once the reduction ends.
        for position, other in enumerate(passes):
            share = shares[position] if position < opening else 1 / num_k
            extra = model.transpose_busy(other) + kmajor_norm_busy(model, other)
            for engine, ns in extra.items():
                busy[engine] += share * ns
        return busy

    def conv_step_busy(self, tiling):
        """Each engine's busy time on one step of a dense conv
        (``TrainiumConvPlanner``), as ``ConvSteps`` and the writer run it:
        per 128 output channels and slice of whole output rows of the tile
        (``output_slices``), a bias matmul
        (when the conv has one, after a ones row is set) and one matmul per
        tap of the window and 128 input channels, each streaming the row's
        positions; each slice evicted by a copy, or by the ops riding the
        conv once its reduction ends, and the ops behind it; a padded
        input tile set to its fill before its load.

        Args:
            tiling: The tiling.
        """
        model, planner = self.model, self.make_passes
        config = model.config
        passes = planner(tiling)
        tile = planner.tile(tiling)
        sizes = tile.sizes
        rows, cols = sizes[planner.y_axis], sizes[planner.x_axis]
        channels, features = sizes[planner.k_axis], sizes[planner.n_axis]
        (kernel_h, kernel_w), (stride_h, stride_w), padding, dilation = (
            planner.geometry
        )
        index, kernel_pass, anchor = matmul_passes(passes)[-1]
        entries = operand_entries(kernel_pass, anchor)
        act_bits = spec_bits(entries["x"])
        width = max(act_bits, spec_bits(entries["w"]))
        rate = 1.0 if width <= 16 else config.fp32_matmul_rate
        overhead = config.tensor_overhead_cycles
        chunks = math.ceil(features / config.partitions)
        widths = [
            count * cols
            for _, count in output_slices(rows, cols, config.moving_free_max)
        ]
        matmuls = kernel_h * kernel_w * math.ceil(channels / config.partitions)
        busy = Counter()
        cycles = sum(matmuls * (width / rate + overhead) for width in widths)
        if "bias" in entries:
            cycles += sum(width + overhead for width in widths)
            busy["vector"] += chunks * sum(
                model.engine_ns("vector", width, 16) for width in widths
            )
        busy["tensor"] = chunks * cycles / config.frequency
        num_k = reduction_rounds(passes)
        riding = riding_ops(kernel_pass, anchor)
        behind = [
            op
            for op in riding
            + [op for p in passes[index + 1 :] for op in pass_ops(p)]
            if computes(op)
        ]
        if not any(computes(op) for op in riding):
            busy["vector"] += chunks * sum(
                model.engine_ns("vector", width, 32) / num_k for width in widths
            )
        # The ops behind evict each slice as it lands.
        tail = [(e, 1.0, 32) for e in pass_engines(op.target for op in behind)]
        for width in widths:
            for engine, ns in model.passes_busy(tail, features, width).items():
                busy[engine] += ns / num_k
        if any(padding):
            halo_h = (rows - 1) * stride_h + dilation[0] * (kernel_h - 1) + 1
            halo_w = (cols - 1) * stride_w + dilation[1] * (kernel_w - 1) + 1
            busy["vector"] += math.ceil(
                channels / config.partitions
            ) * model.engine_ns("vector", halo_h * halo_w, act_bits)
        outputs = [
            spec
            for spec in kernel_buffers(passes)
            if isinstance(spec, OutputSpec)
        ]
        stores = sum(
            buffer_transfers(spec, tile.grid) * model.store_copies(spec)
            for spec in outputs
        )
        busy["scalar"] += model.store_issue_ns(stores, math.prod(tile.grid))
        return busy

    def taken(self, cost):
        """``cost`` with the kernel's taken copies
        (``TrainiumModel.with_taken_copies``)."""
        return self.model.with_taken_copies(cost, self.node)

    def moves(self, tiling, slots):
        """``(spec, transfers)`` of each buffer the sweep of ``tiling``
        moves, its buffers at ``slots`` slots each by name
        (``slotted_transfers``), the results first."""
        planner = self.make_passes
        grid = planner.tile(tiling).grid
        moved = [
            spec
            for spec in kernel_buffers(planner(tiling))
            if isinstance(spec, (InputSpec, OutputSpec))
        ]
        moved.sort(key=lambda spec: isinstance(spec, InputSpec))
        return [
            (spec, slotted_transfers(spec, grid, slots[spec.name]))
            for spec in moved
        ]

    def transfer(self, tiling):
        """``transfer(spec, load)``: one transfer of a buffer the sweep of
        ``tiling`` moves (``TrainiumModel.buffer_transfer``), a tile read
        beside tiles of more rows copied onto their partitions
        (``copied_tiles``)."""
        model = self.model
        passes = self.make_passes(tiling)
        mx = mx_tiles(passes)
        layouts = channel_layouts(passes)
        copies = copied_tiles(passes)
        shapes = self.make_passes.kernel_shapes

        grid = self.make_passes.tile(tiling).grid

        def transfer(spec, load):
            if not load:
                if tuple(spec.tile_sizes) in layouts:
                    return model.channel_transfer(spec, layouts)
                return model.buffer_transfer(spec, spec.shape, mx, load)
            # A load that moves its input (named after the input and the
            # moved value) lands the tile of the moved value
            # (``InputSpec.landed``), read from the input as stored.
            full = shapes.get(spec.name) or shapes[spec.source]
            if tuple(spec.tile_sizes) in layouts:
                return model.channel_transfer(spec, layouts, full, grid)
            copied = copies.get(tuple(spec.tile_sizes), 1)
            return model.buffer_transfer(
                spec.landed or spec, full, mx, load, copied, grid=grid
            )

        return transfer

    def dmas(self, tiling, moves):
        """``(ns, transfers)`` per buffer of ``moves`` as
        ``TrainiumModel.sweep_ns`` takes them: the results' stores as one,
        first, then each load (``transfer``)."""
        model = self.model
        transfer = self.transfer(tiling)
        stores = [
            (model.transfer_ns(transfer(spec, False), False), count)
            for spec, count in moves
            if isinstance(spec, OutputSpec)
        ]
        loads = [
            (model.transfer_ns(transfer(spec, True), True), count)
            for spec, count in moves
            if isinstance(spec, InputSpec)
        ]
        return [(sum(ns for ns, _ in stores), stores[0][1])] + loads


class TrainiumGemm(TrainiumMatmul):
    """A GEMM under ``TrainiumModel``: the SBUF fit of each tile the
    matrix search tries and the runtime of each mapping it finds.

    Attributes:
        space: ``TrainiumModel.matrix_space``, its array unrolling the
            contraction and the output features by the greatest common
            divisor of each extent and the array's side: the builder cuts
            each step into the array's instructions itself, so channels
            narrower than 128, or not a whole number of 128, map unpadded.
        key: What the search is cached under: the kernel's ops and values
            (``KernelGraph.signature``), whether its first loads are exposed
            and what a running sum accumulates in.
        constraint: The ``TileConstraint`` the search runs under.
        batch_splits: Both for a GEMM with a grouped batch dim
            (``TrainiumMatrixPlanner.batch_group``), so the search prices
            its grid split into groups too.
    """

    def __init__(self, node, planner, model):
        super().__init__(node, planner, model)
        anchor = get_anchor_node(node)
        extents = (self.layer(anchor) or matrix_layer(anchor)).sizes
        self.space = replace(
            model.matrix_space,
            array=tuple(
                math.gcd(extents[loop], side)
                for loop, side in zip(
                    (Loop.IC, Loop.OC), model.matrix_space.array
                )
            ),
        )
        self.key = (
            planner.kernel.signature(),
            self.first_load_exposed,
        )
        self.constraint = planner.constraint()
        if planner.batch_group is not None:
            self.batch_splits = (False, True)

    def layer(self, anchor):
        """A dense conv's ``MatrixLayer``, its weight stored ``[in, kH, kW,
        out]`` (``layout.store_conv_weights``); a GEMM's that of the
        planner's matmul, which may compute a window of ``anchor``'s output
        features alone (``plan.gemm.narrow_to_windows``)."""
        if not is_conv2d(anchor):
            return matrix_layer(self.make_passes.anchor)
        in_channels, kernel_h, kernel_w, out_channels = anchor.args[1].shape
        _, _, height, width = anchor.shape
        stride_h, stride_w = _pair(get_arg_value(anchor, 3, "stride", 1))
        return MatrixLayer(
            nifm=in_channels,
            nofm=out_channels,
            wofm=width,
            hofm=height,
            wfil=kernel_w,
            hfil=kernel_h,
            wstd=stride_w,
            hstd=stride_h,
        )

    def cost(self, mapping, placement, bound=math.inf):
        """The whole GEMM in TensorE cycles -- its sweep, each step's
        compute overlapping the DMAs of the operands that change, its first
        loads paid only when exposed (``first_load_exposed``) -- and its
        DRAM bytes.  ``placement`` and ``bound`` are the contract's: the
        price is always exact."""
        model = self.model
        frequency = model.config.frequency
        moves = self.moves(mapping, placement.slots)
        steps = math.prod(self.make_passes.tile(mapping).grid)
        compute = max(self.step_busy(mapping).values())
        latency = model.sweep_ns(
            self.dmas(mapping, moves),
            steps,
            compute,
            self.first_load_exposed,
            held=True,
        )
        return self.taken(
            Cost(
                latency * frequency, moved_bytes(moves, self.transfer(mapping))
            )
        )


class TrainiumGemv(TrainiumMatmul):
    """A matrix-vector GEMM: an ``(X, C, K)`` tile is a GEMM step of ``X``
    rows contracting ``C`` into ``K`` columns.

    Attributes:
        space: ``TrainiumModel.grid_space``.
        key: ``None``: a grid search is not shared.
        limits: What the grid search may cut it into.
    """

    key = None

    def __init__(self, node, planner, model):
        super().__init__(node, planner, model)
        self.space = model.grid_space
        self.limits = planner.grid_limits(self.space.lanes)

    def cost(self, tiling, placement, bound=math.inf):
        """The tile sweep in TensorE cycles, and its DRAM bytes, its first
        loads paid only when exposed (``first_load_exposed``).  The weight
        stream has a DMA queue to itself: the step compile moves the
        one-row activation and output tiles on queues of their own
        (``TrainiumModel.sweep_ns``'s ``apart``).  A step reads its weight
        tile piece by piece as the pieces land, so once the last lands it
        has left the matmuls that piece feeds and the output tile's
        evictions, each slice's after its last matmul.  ``placement`` and
        ``bound`` are the contract's: the price is always exact."""
        model = self.model
        config = model.config
        planner = self.make_passes
        passes = planner(tiling)
        tile = planner.tile(tiling)
        rows, _, cols = planner.matmul_tile(tile)
        mx = mx_tiles(passes)
        moves = self.moves(tiling, placement.slots)
        busy = self.step_busy(tiling)
        dmas = self.dmas(tiling, moves)
        # The results' stores are one entry, then one per load.
        loads = [spec for spec, _ in moves if isinstance(spec, InputSpec)]
        stores = [spec for spec, _ in moves if isinstance(spec, OutputSpec)]
        apart = {
            position + 1
            for position, spec in enumerate(loads)
            if rows_cols(spec.tile_sizes)[0] == 1
        }
        if all(rows_cols(spec.tile_sizes)[0] == 1 for spec in stores):
            apart.add(0)
        if len(apart) == len(dmas):
            # One-row tiles alone share one queue.
            apart = set()
        # The weight: the largest tile the steps load, on the shared queue
        # unless every load is a one-row tile.
        shared = [
            spec
            for position, spec in enumerate(loads)
            if position + 1 not in apart
        ]
        weight = max(
            shared or loads, key=lambda spec: math.prod(spec.tile_sizes)
        )
        share = 1.0
        if weight.name not in mx:
            share = model.last_piece_share(
                *rows_cols(weight.tile_sizes), spec_bits(weight)
            )
        widths = extents(cols, config.moving_free_max)
        row_chunks = math.ceil(rows / config.partitions)
        slices = row_chunks * len(widths)
        index, kernel_pass, anchor = matmul_passes(passes)[-1]
        behind = riding_ops(kernel_pass, anchor)
        behind += [op for p in passes[index + 1 :] for op in pass_ops(p)]
        behind = [op for op in behind if computes(op)]
        tail_engines = tail_passes(behind, planner.tail_shares)
        if tail_engines:
            tail = [(e, share, 32) for e, share in tail_engines]
            finish = max(model.passes_busy(tail, rows, cols).values())
        else:
            finish = row_chunks * sum(
                model.engine_ns("vector", w, 32) for w in widths
            )
        if any(op.target is QUANTIZE_MX for op in behind):
            finish += max(model.quantize_mx_busy(rows, cols).values())
        for other in passes[index + 1 :]:
            finish += max(kmajor_norm_busy(model, other).values(), default=0)
        last = max(share * busy["tensor"], finish - finish / slices)
        latency = model.sweep_ns(
            dmas,
            math.prod(tile.grid),
            max(busy.values()),
            self.first_load_exposed,
            apart,
            last + finish / slices,
            held=True,
        )
        return self.taken(
            Cost(
                latency * config.frequency,
                moved_bytes(moves, self.transfer(tiling)),
            )
        )


def expected_blocks(rows, experts, block):
    """How many blocks of ``block`` rows a ``block_gemm`` of ``rows`` rows
    over ``experts`` experts is expected to run: each expert runs
    ``ceil(n / block)`` blocks of the ``n`` rows routed to it, ``n`` drawn
    as though each row picked its expert at random (binomial, ``1 /
    experts``), and no fewer than when the routing spreads the rows evenly
    -- ``min(rows, experts)`` experts, each ``ceil(rows / min(rows,
    experts))`` rows -- since a token's rows go to distinct experts."""
    active = min(rows, experts)
    even = active * math.ceil(math.ceil(rows / active) / block)
    if experts == 1:
        return even
    p = 1 / experts
    mean = rows * p
    # The binomial's mass beyond BINOMIAL_SPAN deviations is negligible.
    reach = BINOMIAL_SPAN * math.sqrt(mean * (1 - p)) + 1
    low = max(0, math.floor(mean - reach))
    high = min(rows, math.ceil(mean + reach))
    log_choose = math.lgamma(rows + 1)
    expected = sum(
        math.exp(
            log_choose
            - math.lgamma(n + 1)
            - math.lgamma(rows - n + 1)
            + n * math.log(p)
            + (rows - n) * math.log1p(-p)
        )
        * math.ceil(n / block)
        for n in range(low, high + 1)
    )
    return max(even, experts * expected)


class BlockLoop:
    """What a ``block_gemm`` kernel adds to its block's product's price
    (``TrainiumBlockGemm``, ``TrainiumBlockGemv``): the product's sweep run
    once per block the routing is expected to run (``expected_blocks``),
    each block's first loads exposed, as no block prefetches the next, and
    the reads of the block loop's tiles: the block count once, and each
    block's row positions and expert, which its loads wait on.  A block
    moves its expert's weights whole, but only the rows routed to it: the
    rows' loads and stores skip a block's unused positions, so they move
    each of the kernel's rows once.

    Attributes:
        trips: The blocks the kernel is expected to run.
        rows: The kernel's rows.
    """

    def _block_loop(self, planner):
        op = planner.op
        x, weight, _, rows = op.args[:4]
        self.rows = x.value.shape[0]
        self.trips = expected_blocks(
            self.rows, weight.value.shape[0], rows.value.shape[-1]
        )
        self.first_load_exposed = True

    def taken(self, cost):
        """A block's ``cost`` as it is: the kernel's taken copies are added
        once, to its whole cost (``blocks_cost``)."""
        return cost

    def weight_bytes(self, tiling, placement):
        """The HBM bytes a block's sweep under ``tiling`` moves of its
        expert's weights."""
        weight = self.make_passes.sources["w"].name
        transfer = self.transfer(tiling)
        return sum(
            count * transfer_bytes(transfer(spec, True))
            for spec, count in self.moves(tiling, placement.slots)
            if spec.name == weight
        )

    def blocks_cost(self, block, weights):
        """The kernel's ``Cost``, its block's product priced ``block``, of
        which ``weights`` bytes are its expert's weights."""
        model = self.model
        table = [(1, 1, BLOCK_TABLE_BITS, 1)]
        rows = [(self.make_passes.block, 1, BLOCK_TABLE_BITS, 1)]
        reads = model.transfer_ns(table, False) + self.trips * (
            model.transfer_ns(rows + table, False)
        )
        read_bytes = transfer_bytes(table) + self.trips * transfer_bytes(
            rows + table
        )
        routed = (
            (block.dram_bytes - weights) * self.rows / self.make_passes.block
        )
        return model.with_taken_copies(
            Cost(
                self.trips * block.latency + reads * model.config.frequency,
                self.trips * weights + routed + read_bytes,
            ),
            self.node,
        )


def largest_divisor(extent, most):
    """The largest divisor of ``extent`` no greater than ``most``."""
    return max(d for d in range(1, min(extent, most) + 1) if extent % d == 0)


class TrainiumBlockGemm(BlockLoop, TrainiumGemm):
    """A ``block_gemm`` whose block's product the matrix search maps.  The
    experts' weights are not padded (``decompositions._grouped_mm``), so
    the search's array unrolls the contraction and the output features by
    the largest divisor of each up to the array's side: a tile holds whole
    multiples of it, and the matmuls contract and make up to 128 of each,
    a tile's last run of the partitions shorter when 128 does not divide
    it."""

    def __init__(self, node, planner, model):
        super().__init__(node, planner, model)
        self._block_loop(planner)
        self.key = (*self.key, self.trips)
        _, depth, features = planner.op.args[1].value.shape
        self.space = replace(
            self.space,
            array=tuple(
                largest_divisor(extent, side)
                for extent, side in zip(
                    (depth, features), model.matrix_space.array
                )
            ),
        )

    def layer(self, anchor):
        """The block's product's ``MatrixLayer``: the search maps it, not
        the ``block_gemm`` ``anchor``."""
        return matrix_layer(self.make_passes.anchor)

    def cost(self, mapping, placement, bound=math.inf):
        """``TrainiumGemm.cost`` of a block, run ``trips`` times
        (``BlockLoop.blocks_cost``)."""
        return self.blocks_cost(
            super().cost(mapping, placement, bound),
            self.weight_bytes(mapping, placement),
        )


class TrainiumBlockGemv(BlockLoop, TrainiumGemv):
    """A ``block_gemm`` whose block's product is a matrix-vector GEMM, which
    the grid search tiles."""

    def __init__(self, node, planner, model):
        super().__init__(node, planner, model)
        self._block_loop(planner)

    def cost(self, tiling, placement, bound=math.inf):
        """``TrainiumGemv.cost`` of a block, run ``trips`` times
        (``BlockLoop.blocks_cost``)."""
        return self.blocks_cost(
            super().cost(tiling, placement, bound),
            self.weight_bytes(tiling, placement),
        )
