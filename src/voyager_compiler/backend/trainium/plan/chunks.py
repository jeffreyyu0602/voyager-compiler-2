"""How the writer cuts a Trainium kernel's ops into chunks, and the
scratch tiles each chunk computes in.

A planner groups a pass's ops as the writer runs them -- a chain of
elementwise ops (``chain_ops``), a row op and the chains around it
(``group_ops``) -- and declares the tiles each group computes in
(``chain_tiles``, ``group_tiles``) as the pass's scratch regions
(``scratch_regions``), which the writer and the builders read back by
name.
"""

import math

import torch

from voyager_compiler.codegen.node_info import SOFTMAX_OPS

from ..hardware import (
    LOCAL,
    MX_PACK,
    PARTITIONS,
    QUANTIZE_MX,
    ROW_OPS,
    SRAM,
    TRANSPOSE_TILES,
    computes,
    extents,
    widest_bits,
)

# The ops the writer's chains run with tiles of their own
# (``KernelWriter._apply``).
DIV = torch.ops.aten.div.Tensor
WHERE = (
    torch.ops.aten.where.self,
    torch.ops.aten.where.ScalarSelf,
    torch.ops.aten.where.ScalarOther,
    torch.ops.aten.where.Scalar,
)
QUANTIZE = torch.ops.quantized_ops.quantize.default
SINES = (torch.ops.aten.sin.default, torch.ops.aten.cos.default)
# Columns of one vector instruction's chunk and elements per partition one
# ``bn_stats`` takes, as the writer cuts its ops.
CHUNK_FREE = 2048
STATS_FREE = 512
F32, BF16 = torch.float32, torch.bfloat16
# A column of one value per row, ``[128, 1]`` float32: a scalar read from
# DRAM, a column read as another type, a reciprocal.
SCALAR_COLUMNS = ("sc", 1, F32, 2, SRAM)


def spread_partitions(cols):
    """The partitions a flat row of ``cols`` elements is cut across: the
    most, up to 128, that cut it evenly (``Tile.spread`` in the writer)."""
    return max(p for p in range(1, PARTITIONS + 1) if cols % p == 0)


def scratch_name(kind, cols):
    """The name of an op's scratch tile of ``kind``, ``[128, cols]``, after
    its op group's prefix (``scratch_regions``); the writer reads the
    tile by it."""
    return f"{kind}_{cols}"


def scratch_regions(group, tiles):
    """``tiles`` -- ``(kind, columns, dtype, slots, space)`` each, a tile
    ``[128, columns]`` -- as the scratch regions of an op group ``group``
    (``Pass.scratch``, ``TrainiumPlacement.scratch``), each named
    ``"<group>.<kind>_<columns>"``."""
    return tuple(
        sorted(
            (
                f"{group}.{scratch_name(kind, cols)}",
                (PARTITIONS, cols),
                dtype,
                slots,
                space,
            )
            for kind, cols, dtype, slots, space in tiles
        )
    )


def group_regions(regions, group):
    """The entries of ``regions`` -- name -> region -- of the op group
    ``group``, by name (``scratch_regions``)."""
    return {
        name: region
        for name, region in regions.items()
        if name.startswith(f"{group}.")
    }


def chain_ops(ops):
    """``(target, operand kinds)`` of each op of ``ops`` -- the FX nodes of
    one chain the writer runs, in order -- that computes: an operand
    another op of ``ops`` computes is a ``"value"``, one of a single
    element a ``"scalar"`` the kernel reads from DRAM, one value per row of
    a wider result a ``"column"`` (``"column32"`` stored in float32), any
    other a ``"tile"``.  A view, a relayout or a cast computes nothing."""
    chain = []
    for op in ops:
        if not computes(op):
            continue
        kinds = []
        for arg in op.args:
            if not isinstance(arg, torch.fx.Node):
                continue
            if arg in ops:
                kinds.append("value")
            elif arg.value.numel() == 1:
                kinds.append("scalar")
            elif arg.shape[-1] == 1 and op.shape[-1] > 1:
                kinds.append("column32" if widest_bits(arg) == 32 else "column")
            else:
                kinds.append("tile")
        chain.append((op.target, tuple(kinds)))
    return tuple(chain)


def chain_tiles(chain, width):
    """The tiles the writer computes ``chain`` (``chain_ops``) in, on
    128-row chunks ``width`` wide (``KernelWriter._chain``), as
    ``(kind, columns, dtype, slots, space)``: a float32 pair for each result
    before the chain's last, bfloat16 for the one a ``quantize_mx`` reads,
    which also stages its transposes in SBUF and PSUM; columns for a
    scalar, a column of another type or a reciprocal of one; a float32 pair
    for a reciprocal of a tile or a ``where``'s terms; a bfloat16 pair for
    a quantized quotient and an int32 pair for a sine's turns."""
    tiles = set()
    targets = [target for target, _ in chain]
    for i, (target, kinds) in enumerate(chain):
        if target is QUANTIZE_MX:
            tiles |= {
                ("q", width, BF16, 2, SRAM),
                ("qs", MX_PACK * PARTITIONS, BF16, 2, SRAM),
                ("tp", PARTITIONS, BF16, TRANSPOSE_TILES, LOCAL),
            }
            continue
        if i < len(chain) - 1:
            quantized = targets[i + 1] is QUANTIZE_MX
            kind, dtype = ("q", BF16) if quantized else ("t", F32)
            tiles.add((kind, width, dtype, 2, SRAM))
        if {"scalar", "column"} & set(kinds):
            tiles.add(SCALAR_COLUMNS)
        if target in (DIV, QUANTIZE) and len(kinds) > 1:
            # The reciprocal of the divisor or scale; a constant's is taken
            # as the kernel is written.
            if kinds[1] in ("tile", "value"):
                tiles.add(("t", width, F32, 2, SRAM))
            else:
                tiles.add(SCALAR_COLUMNS)
        if target is QUANTIZE:
            tiles.add(("qt", width, BF16, 2, SRAM))
        if target in WHERE:
            tiles.add(("t", width, F32, 2, SRAM))
            if kinds[0] not in ("tile", "value"):
                tiles.add(SCALAR_COLUMNS)
        if target in SINES:
            tiles |= {
                ("t", width, F32, 2, SRAM),
                ("k", width, torch.int32, 2, SRAM),
            }
    return tiles


def row_op_tiles(target, cols, post):
    """The tiles the writer computes a row op of ``target`` in, over
    rows ``cols`` wide (``KernelWriter._row_op``), its result read by
    the chain ``post`` (``chain_ops``) if any: a norm's statistics or a
    softmax's columns and float32 exponentials, and the float32 result the
    chain after it reads, with that chain's."""
    if target in SOFTMAX_OPS:
        tiles = {
            ("mx", 1, F32, 2, SRAM),
            ("sm", 1, F32, 2, SRAM),
            ("t", cols, F32, 2, SRAM),
        }
    else:
        pieces = math.ceil(cols / STATS_FREE)
        tiles = {
            ("st", 6 * pieces, F32, 2, SRAM),
            ("mv", 2, F32, 2, SRAM),
            ("rs", 1, F32, 2, SRAM),
        }
    if post:
        tiles |= {("rw", cols, F32, 2, SRAM)} | chain_tiles(post, cols)
    return tiles


def group_tiles(group, cols):
    """The tiles the writer computes ``group`` (``group_ops``) in, over
    rows ``cols`` wide: its chain's before its row op, if any, run 2048
    columns at a time (``chain_tiles``), and its row op's
    (``row_op_tiles``)."""
    chain, row_op, post = group
    tiles = set()
    for width in extents(cols, CHUNK_FREE):
        tiles |= chain_tiles(chain, width)
    if row_op is not None:
        tiles |= row_op_tiles(row_op, cols, post)
    return tiles


def group_ops(ops):
    """``(chain, row op, post)`` of the FX nodes ``ops`` a group runs, in
    order: the chain (``chain_ops``) before its row op -- all of them
    without one -- the row op's target, or ``None``, and the chain after
    it."""
    row = next((i for i, op in enumerate(ops) if op.target in ROW_OPS), None)
    if row is None:
        return chain_ops(ops), None, ()
    return chain_ops(ops[:row]), ops[row].target, chain_ops(ops[row + 1 :])
