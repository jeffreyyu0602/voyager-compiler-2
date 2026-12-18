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

from ..forms import TENSOR_SCALAR_FORM, entry_of

from ..hardware import (
    LOCAL,
    MX_PACK,
    PARTITIONS,
    QUANTIZE_MX,
    ROW_OPS,
    SELECT_WIDTH,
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
# The statistics one ``bn_stats`` writes per chunk of ``STATS_FREE``.
STATS_PER_CHUNK = 6
F32, BF16 = torch.float32, torch.bfloat16
# The operand kinds (``chain_ops``) the writer reads as a tile.
TILES = ("tile", "value")
# A column of one value per row, ``[128, 1]`` float32: a scalar read from
# DRAM, a column read as another type, a reciprocal.
SCALAR_COLUMNS = ("sc", 1, F32, 2, SRAM)


def position_pieces(positions, free=CHUNK_FREE):
    """``(start, count)`` along the first of ``positions`` -- the position
    dims of a feature map whose channels lie on the partitions, its
    positions flattened beside them -- of each chunk one instruction
    covers: whole runs of the dims after the first, as many as hold
    ``free`` elements, at least one."""
    inner = math.prod(positions[1:])
    per = max(1, free // inner)
    first = positions[0]
    return [(lo, min(per, first - lo)) for lo in range(0, first, per)]


def position_widths(positions, free=CHUNK_FREE):
    """The columns of each chunk of ``position_pieces``, each width once."""
    inner = math.prod(positions[1:])
    pieces = position_pieces(positions, free)
    return sorted({count * inner for _, count in pieces})


def window_blocks(shape, tile):
    """``(block, inner)`` of a ``tile`` window of a row-major tensor of
    ``shape``: the elements of each of its runs contiguous in memory (its
    trailing dims from its last cut one) and the size of the window's
    innermost dim longer than 1 ahead of them (``None`` when none is)."""
    cut = max((d for d in range(len(shape)) if tile[d] != shape[d]), default=0)
    outer = [tile[d] for d in range(cut) if tile[d] > 1]
    return math.prod(tile[cut:]), (outer[-1] if outer else None)


def spread_partitions(cols, block=None, inner=None, runs=()):
    """The partitions a flat tile of ``cols`` elements is cut across
    (``Tile.spread`` in the writer): the most, up to 128, that cut it
    evenly into runs one DMA access pattern each moves from HBM -- part of
    one contiguous block of ``block`` elements, or whole blocks consecutive
    along the window's innermost other dim of ``inner`` elements
    (``window_blocks``); ``block`` ``None``: the tile is one block -- and
    part of, or whole ones of, each of ``runs``, the lengths a contiguous
    HBM run of the kernel's other tiles may have.  1 when no count does
    (the writer then raises naming the window)."""
    block = block or cols

    def moved_whole(parts):
        free = cols // parts
        if not all(r % free == 0 or free % r == 0 for r in runs):
            return False
        if block % free == 0:
            return True
        return free % block == 0 and inner and inner % (free // block) == 0

    fits = [
        p for p in range(1, PARTITIONS + 1) if cols % p == 0 and moved_whole(p)
    ]
    return max(fits, default=1)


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
    a wider result, or the column a ``tensor_scalar`` reads per row (an
    ALU op's second operand, ``TENSOR_SCALAR_FORM``), a ``"column"``
    (``"column32"`` stored in float32), any other a ``"tile"``.  A view, a
    relayout or a cast computes nothing."""
    chain = []
    for op in ops:
        if not computes(op):
            continue
        kinds = []
        per_row = TENSOR_SCALAR_FORM.matchers[0].matches(op)
        for position, arg in enumerate(op.args):
            if not isinstance(arg, torch.fx.Node):
                continue
            # The writer reads through the views between (``_fold``).
            while arg in ops and not computes(arg) and arg.all_input_nodes:
                arg = arg.all_input_nodes[0]
            if arg in ops:
                kinds.append("value")
            elif arg.value.numel() == 1:
                kinds.append("scalar")
            elif arg.shape[-1] == 1 and (
                op.shape[-1] > 1 or (per_row and position == 1)
            ):
                kinds.append("column32" if widest_bits(arg) == 32 else "column")
            else:
                kinds.append("tile")
        chain.append((op.target, tuple(kinds)))
    return tuple(chain)


def scalar_column_tiles(kinds):
    """The float32 column an op with operands of ``kinds`` (``chain_ops``)
    is written with: an engine reads a per-row operand -- a scalar, or a
    column of another type -- in float32, copied there first."""
    if {"scalar", "column"} & set(kinds):
        return {SCALAR_COLUMNS}
    return set()


def _held_while_written(op, kinds):
    """The float32 values the writer holds while it writes ``op``, of
    operands of ``kinds`` (``chain_ops``), beside its operands and result:
    what its registry entry holds (``forms.Entry.holds``: a sine's two, a
    division's reciprocal), a division's only when it divides by a tile
    (a constant's or a column's is no float32 tile)."""
    entry = entry_of(op)
    if entry is None:
        return 0
    if op.target is DIV and (len(kinds) < 2 or kinds[1] not in TILES):
        return 0
    return entry.holds


def values_held(ops):
    """The most float32 values the writer holds at once running the FX ops
    ``ops`` as one chain (``KernelWriter._chain``): each computed value but
    the last, from the instruction writing it to its last reader, its slot
    taken before the instruction's operands are released, and what each op
    holds while written (``_held_while_written``)."""
    computing = [op for op in ops if computes(op)]
    kinds = [kinds for _, kinds in chain_ops(ops)]

    def computed(op):
        """The computed values ``op`` reads, through views."""
        found = set()
        for node in op.all_input_nodes:
            while node in ops and not computes(node) and node.all_input_nodes:
                node = node.all_input_nodes[0]
            if node in computing:
                found.add(node)
        return found

    last_read = {}
    for position, op in enumerate(computing):
        for value in computed(op):
            last_read[value] = position
    held, most = set(), 0
    for position, op in enumerate(computing):
        result = position < len(computing) - 1
        extra = _held_while_written(op, kinds[position])
        most = max(most, len(held) + result + extra)
        if result:
            held.add(op)
        held -= {v for v in computed(op) if last_read.get(v) == position}
    return most


def chain_tiles(ops, width):
    """The tiles the writer computes the chain of FX ops ``ops`` in, on
    128-row chunks ``width`` wide (``KernelWriter._chain``), as
    ``(kind, columns, dtype, slots, space)``: float32 slots for each result
    before the chain's last, a pair or the most values it holds at once
    (``values_held``), bfloat16 for the one a ``quantize_mx`` reads,
    which also stages its transposes in SBUF and PSUM; columns for a
    scalar, a column of another type or a reciprocal of one; a float32 pair
    for a reciprocal of a tile or a ``where``'s terms; a bfloat16 pair for
    a quantized quotient and an int32 pair for a sine's turns."""
    chain = chain_ops(ops)
    values = max(2, values_held(ops))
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
            if quantized:
                tiles.add(("q", width, BF16, 2, SRAM))
            else:
                tiles.add(("t", width, F32, values, SRAM))
        tiles |= scalar_column_tiles(kinds)
        if target in (DIV, QUANTIZE) and len(kinds) > 1:
            # The reciprocal of the divisor or scale; a constant's is taken
            # as the kernel is written.
            if kinds[1] in ("tile", "value"):
                tiles.add(("t", width, F32, values, SRAM))
            else:
                tiles.add(SCALAR_COLUMNS)
        if target is QUANTIZE:
            tiles.add(("qt", width, BF16, 2, SRAM))
        if target in WHERE:
            tiles.add(("t", width, F32, values, SRAM))
            if kinds[0] not in ("tile", "value"):
                tiles.add(SCALAR_COLUMNS)
        if target in SINES:
            tiles |= {
                ("t", width, F32, values, SRAM),
                ("k", width, torch.int32, 2, SRAM),
            }
    return tiles


def row_op_tiles(target, cols, post):
    """The tiles the writer computes a row op of ``target`` in, over
    rows ``cols`` wide (``KernelWriter._row_op``), its result read by
    the chain of FX ops ``post`` if any: a norm's statistics or a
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
            ("st", STATS_PER_CHUNK * pieces, F32, 2, SRAM),
            ("mv", 2, F32, 2, SRAM),
            ("rs", 1, F32, 2, SRAM),
        }
    if chain_ops(post):
        tiles |= {("rw", cols, F32, 2, SRAM)} | chain_tiles(post, cols)
    return tiles


def select_tiles(k, cols):
    """The tiles the writer selects the ``k`` largest of rows ``cols`` wide
    in (``KernelWriter.top_k``): the values ``max8`` finds and their
    positions, ``SELECT_WIDTH`` a round, and the row with the values found
    replaced, which the next round reads, in two slots."""
    # Each round of ``max8`` and ``nc_match_replace8`` finds SELECT_WIDTH.
    selected = SELECT_WIDTH * math.ceil(k / SELECT_WIDTH)
    return {
        ("v8", selected, F32, 1, SRAM),
        ("i8", selected, torch.uint32, 1, SRAM),
        ("w", max(cols, SELECT_WIDTH), F32, 2, SRAM),
    }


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
    order: the ops of the chain before its row op -- all of them without
    one -- the row op's target, or ``None``, and the ops of the chain after
    it."""
    row = next((i for i, op in enumerate(ops) if op.target in ROW_OPS), None)
    if row is None:
        return list(ops), None, []
    return list(ops[:row]), ops[row].target, list(ops[row + 1 :])
