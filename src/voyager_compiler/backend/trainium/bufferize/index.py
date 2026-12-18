"""Trainium's builders of the kernels that move rows by positions: a
gather (``build_gather``) and a ``block_gemm`` (``build_block_gemm``).

A gather's one pass runs on the shared loop (``KernelExtension.runs``):
an ``index`` counts the step's negative positions from the end of the
table's rows on VectorE -- ``shift = (p < 0)``, ``shift *= rows``, ``p +=
shift`` -- then ``trainium.gather_load`` moves the rows the positions name
into the output tile, which the loop stores.

A ``block_gemm`` runs its block's product (``plan/block_gemm.py``) on the
shared loop once per block, on a device loop to the block count the
kernel reads at run time (``BlockLoop``): before the loop the count is
loaded, and each trip loads its block's row positions and expert, then
sweeps the product.  The product's row tile is gathered from the input
rows the positions name (``trainium.gather_load``), its weight tile read
from its expert's weights (``trainium.offset_load``) and its result tile
scattered to the result rows the positions name
(``trainium.scatter_store``).  Every row of the result is named by one
block (``decompositions._grouped_mm``), so the kernel writes each once.
"""

import math

import torch
from torch.fx import traceback as fx_traceback
from torch._higher_order_ops.while_loop import while_loop

from voyager_compiler.codegen.bufferize import (
    KernelExtension,
    build_kernel,
    pass_op_record,
)
from voyager_compiler.codegen.node_info import kernel_inputs
from voyager_compiler.codegen.tiling import InputSpec, MemoryLevel, OutputSpec

from ..ops import GATHER_LOAD, OFFSET_LOAD, SCATTER_STORE
from ..plan.block_gemm import BLOCK_COUNT, BLOCK_EXPERT, BLOCK_ROWS
from ..plan.index import INDEX, SHIFT
from .gemm import build_gemm
from ..tile_layouts import Split
from ..forms import OP_CLASS, builds
from .layouts import LAYOUT_META, instruction, stamp_plan_layouts

voyager = torch.ops.voyager
SRAM = int(MemoryLevel.SRAM)


def _count_from_end(positions, shift, rows):
    """Count each negative position of the ``positions`` tile from the end
    of ``rows`` rows, in place, through the float32 column ``shift``:
    ``shift = (p < 0) * rows``, ``p += shift``, three VectorE
    instructions."""
    flat = positions.view(positions.numel(), 1)
    with instruction("tensor_scalar", op0="less", operand0=0):
        negative = (flat < 0).to(torch.float32)
    voyager.insert(negative, shift)
    with instruction("tensor_scalar", op0="multiply", operand0=float(rows)):
        moved = shift * float(rows)
    voyager.insert(moved, shift)
    with instruction("tensor_tensor", op="add"):
        wrapped = (flat + shift).to(positions.dtype)
    voyager.insert(wrapped, flat)


@builds(OP_CLASS, "embedding", "index")
def build_gather(node, ctx):
    """Trainium's builder of a gather kernel: the shared loop over its one
    pass, written as the module docstring says; the positions tile laid
    out one position to a partition."""
    result = node.meta["tile_result"]
    (gather,) = result.passes
    table = next(e for e in gather.in_specs if isinstance(e, int))
    positions = next(e for e in gather.in_specs if isinstance(e, InputSpec))
    (out,) = gather.out_specs
    rows = kernel_inputs(node)[table].value.shape[0]
    wraps = node.target is INDEX
    lead = len(positions.tile_sizes)
    (op,) = [n for n in gather.graph.nodes if n.op == "call_function"]
    record = pass_op_record(0, op.name, op.meta.get("dtype"))

    def run(grid_index, tiles):
        offsets = [
            grid_index[d] * out.tile_sizes[d]
            for d in range(lead, len(out.tile_sizes))
        ]
        with fx_traceback.annotate(record):
            if wraps:
                _count_from_end(tiles[positions.name], tiles[SHIFT], rows)
            GATHER_LOAD(
                tiles[table], tiles[out.name], offsets, tiles[positions.name]
            )

    gm = build_kernel(node, ctx, KernelExtension(runs={0: run}))
    stamp_plan_layouts(gm, result.placement.plan)
    return stamp_columns(gm, {tuple(positions.tile_sizes)})


def stamp_columns(gm, shapes):
    """State ``Split(rank)`` -- one row per element -- on each top-level
    integer on-chip buffer of ``gm`` whose slot shape ``shapes`` names: the
    positions tiles, one position to a partition."""
    for alloc in gm.graph.nodes:
        if alloc.target is not voyager.alloc.default or len(alloc.args) < 3:
            continue
        shape = tuple(alloc.args[0])
        integer = not alloc.args[1].is_floating_point
        if alloc.args[2] == SRAM and shape in shapes and integer:
            alloc.meta[LAYOUT_META] = Split(len(shape))
    return gm


class BlockLoop(torch.nn.Module):
    """The ``block_gemm`` kernel around its block's product's loop
    (``PipelinedKernel``): the block loop's tiles allocated once, the
    product's buffers once, and the product swept once per block on a
    device loop to the block count.

    Args:
        loop: The product's ``PipelinedKernel``.
        tables: The block loop's tiles' specs, by name, in the order they
            are allocated.
    """

    def __init__(self, loop, tables):
        super().__init__()
        self.loop = loop
        self.tables = tables

    def forward(self, x, weight, experts, rows, count):
        allocated = {
            name: voyager.alloc(spec.shape, spec.dtype, SRAM)
            for name, spec in self.tables.items()
        }
        self.block_rows = allocated[BLOCK_ROWS]
        self.block_expert = allocated[BLOCK_EXPERT]
        trips = allocated[BLOCK_COUNT]
        voyager.async_load(count, trips, [0])
        inputs = (x, weight, experts, rows, count)
        buffers = self.loop._allocate(inputs)
        results = buffers[0]

        def cond_fn(block):
            return trips[0] > block

        def body_fn(block):
            voyager.async_load(rows, self.block_rows, [block, 0])
            voyager.async_load(experts, self.block_expert, [block])
            self.loop.sweep(buffers, inputs)
            return block + 1

        while_loop(cond_fn, body_fn, (0,))
        return results[0]


@builds(OP_CLASS, "block_gemm")
def build_block_gemm(node, ctx):
    """Trainium's builder of a ``block_gemm`` kernel (module docstring):
    the product's GEMM as ``build_gemm`` writes it, inside ``BlockLoop``,
    its row tile gathered, its weight tile read from the block's expert
    and its result tile scattered; the device loop's extent tagged with no
    end (a count read at run time, which the writer runs as a device loop)
    and the product's sweep with its steps."""
    result = node.meta["tile_result"]
    model = ctx.config.runtime_model()
    tables = model.select_instructions(node).tables
    (out,) = [
        spec
        for p in result.passes
        for spec in p.out_specs
        if isinstance(spec, OutputSpec)
    ]
    holder = []

    def wrapper(loop):
        holder.append(BlockLoop(loop, tables))
        return holder[0]

    def owner(_):
        return holder[0]

    def gather_rows(block, slot, src, dst, offsets, **_):
        GATHER_LOAD(src, dst, list(offsets[1:]), block.block_rows)

    def expert_weights(block, slot, src, dst, offsets, **_):
        OFFSET_LOAD(src, dst, list(offsets), block.block_expert)

    def scatter_rows(block, src, dst, offsets, **_):
        SCATTER_STORE(src, dst, list(offsets[1:]), block.block_rows)

    # The block's product loads its row tile from the input ``x`` and its
    # weight tile from the experts' weights.
    operands = result.placement.plan.matmul.finishing.operands
    rows, weight = operands["x"].name, operands["w"].name
    extension = KernelExtension(
        buffers=tuple(tables.values()),
        wrapper=wrapper,
        loads={rows: (gather_rows, owner), weight: (expert_weights, owner)},
        stores={out.name: (scatter_rows, owner)},
    )
    gm = build_gemm(node, ctx, extension)
    stamp_columns(gm, {tuple(tables[BLOCK_ROWS].shape)})
    steps = math.prod(result.grid)
    (device,) = [
        n
        for n in gm.graph.nodes
        if n.target is torch.ops.higher_order.while_loop
    ]
    device.meta["loop_extents"] = [(0, None, 1)]
    body = getattr(gm, device.args[1].target)
    for sweep in body.graph.nodes:
        if sweep.target is torch.ops.higher_order.while_loop:
            sweep.meta["loop_extents"] = [(0, steps, 1)]
    return gm
