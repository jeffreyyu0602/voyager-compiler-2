"""Trainium's GEMM builder: ``build_gemm`` writes the matmul's pass of a
kernel as TensorE runs it and runs every other pass as the shared loop
does; ``build_vector`` builds a kernel of vector ops or one a max pool
opens.

The matmul's pass is written out as the instructions run it, so the NKI
writer (``emit.py``) decides nothing.  The output tile, as PSUM holds it,
is cut into slices of at most 128 rows (the partitions) and 512 columns (a
bank of float32), and each slice is one GEMM writing PSUM, a ``Local``
box, its product summed in float32 (``out_dtype``).  Every buffer the pass
uses, in SBUF and PSUM, is one its ``Pass.scratch`` names, which the shared
loop allocates as placed:

- With the reduction in one step, the slices' GEMMs write the
  ``ACCUMULATORS`` rotating PSUM tiles in turn, and each slice is evicted at
  once: the ops riding the pass run on it (``SliceTail``), or a copy, write
  the pass's results from PSUM.
- With the reduction split over steps, the list holds one pass per kind of
  round and the output tile's sum stays in PSUM, a bank per slice: the
  first round's GEMMs write it, each later pass reads it and adds to it
  (the ``matmul_accumulate`` its pass records, written one per slice),
  and the pass that does not write it
  back, the last round's, evicts each slice at once, or, when its result
  is the sum itself (the riding ops compute and move nothing), every slice
  after the step's GEMMs.
- A row-major activation is transposed on TensorE 128 rows at a time: its
  blocks of 128 columns, as many as a transposition tile holds, side by
  side into that PSUM tile, which is copied out whole into an SBUF tile the
  slices' GEMMs read contraction-major.
- A pass transposing a finished tile's last two dims runs on TensorE
  through PSUM (``TensorTranspose``, ``transpose_through``).
- An operand stored transposed is loaded as stored into a staging tile and
  transposed on TensorE through PSUM into its slot where the pipeline loads
  it (``load_transposed``, the kernel's ``KernelExtension.loads``).

Every chain of compute ending in a store becomes one op
(``outline_dps_ops``): a slice's GEMM and its add to the sum PSUM keeps are
one, TensorE's ``matmul_accumulate``.

The kernel is traced, and dynamo, which traces a reduction's conditions,
reads no FX node and runs no numpy: what a slice reads and writes is worked
out when the steps are built.
"""

import functools
import itertools
import math
import operator
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.fx import traceback as fx_traceback

from voyager_compiler.codegen.bufferize import (
    KernelExtension,
    build_kernel,
    get_slot,
    pass_op_record,
    pass_steps,
    run_steps,
    with_scratch,
)
from voyager_compiler.codegen.node_info import (
    VIEW_OP_NAMES,
    gemm_layout,
    is_nop,
    op_name,
    writes_transposed,
)
from voyager_compiler.codegen.subgraph import create_and_insert_subgraph
from voyager_compiler.codegen.tiling import OutputSpec, Window, window_of
from voyager_compiler.ops import is_conv2d
from voyager_compiler.shape_prop import get_arg_value

from ..cost.gemm import (
    EVICT_GROUP,
    PRODUCT_GROUP,
    RESULTS,
    TRANSPOSED,
    TRANSPOSES,
)
from ..hardware import (
    MX_GEMMS,
    is_depthwise,
    STAGED_TRANSPOSES,
    computes,
    pass_ops,
    pass_reads,
    SLICE_TO_END,
    row_step,
    run_groups,
)
from ..plan.chunks import group_regions
from ..forms import (
    ACTIVATION_REDUCE,
    ALU_OPS,
    TENSOR_SCALAR,
    TENSOR_SCALAR_REDUCE,
    builds,
)
from .layouts import instruction, stamp_plan_layouts

voyager = torch.ops.voyager
WITH_SCRATCH = torch.ops.higher_order.with_scratch


# The GEMM op a GEMM's slices call instead of its own: a row-major
# activation is transposed into a contraction-major tile, which
# ``aten.matmul`` cannot say it reads.
SLICE_OPS = {
    torch.ops.aten.matmul.default: torch.ops.quantized_ops.matmul.default
}
# The relayouts a slice's riding ops re-map its region through.
RELAYOUTS = (torch.ops.aten.permute.default,)
_VIEW = torch.ops.aten.view.default
# The no-ops that keep their input's shape and values, which ride a matmul as
# their input does.
_KEPT_NOPS = (
    torch.ops.aten._to_copy.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.alias.default,
)
_SLICE = torch.ops.aten.slice.Tensor
# The ops a slice's tail traces that return a view of their input.
_ALIASING = (_SLICE, _VIEW, torch.ops.aten.alias.default)


def window(tensor, starts, sizes, squeeze=()):
    """The ``sizes`` window of ``tensor`` at ``starts``, the dims ``squeeze``
    dropped."""
    return voyager.subview(
        tensor,
        list(starts),
        list(sizes),
        [1] * len(starts),
        squeeze_dim=list(squeeze),
    )


def _region_window(tensor, region):
    """The window of ``tensor`` that ``region`` -- ``(start, size)`` per
    dim -- names."""
    return window(tensor, [s for s, _ in region], [n for _, n in region])


def _matrix(tile, coords, starts, sizes):
    """The ``sizes`` window at ``starts`` of ``tile``'s last two dims in the
    output tile's batch element ``coords`` (a broadcast dim at 0), its batch
    dims dropped."""
    lead = tile.dim() - 2
    batch = [
        c if n > 1 else 0
        for c, n in zip(coords[len(coords) - lead :], tile.shape[:lead])
    ]
    return window(
        tile, batch + list(starts), [1] * lead + list(sizes), range(lead)
    )


def _operand_region(shape, region):
    """The region of a tile of ``shape`` an op reads over ``region``, a
    region of a shape the tile broadcasts to: its dims right-aligned on it,
    a dim of 1 whole."""
    lead = len(region) - len(shape)
    return tuple(
        (0, 1) if n == 1 else region[lead + d] for d, n in enumerate(shape)
    )


def _aligned(tile, region):
    """``tile``'s window over ``region`` (``_operand_region``)."""
    return _region_window(tile, _operand_region(tile.shape, region))


def _reshaped(region, shape, new_shape):
    """``region`` -- ``(start, size)`` per dim of ``shape`` -- as a region of
    ``new_shape``, the same elements in row-major order.

    Raises:
        NotImplementedError: The elements are no box of ``new_shape``.
    """
    starts, sizes = zip(*region)
    box = np.indices(sizes).reshape(len(sizes), -1) + np.array(starts)[:, None]
    coords = np.unravel_index(np.ravel_multi_index(box, shape), new_shape)
    low = [int(c.min()) for c in coords]
    high = [int(c.max()) + 1 for c in coords]
    if math.prod(h - lo for lo, h in zip(low, high)) != box.shape[1]:
        raise NotImplementedError(f"a slice of {shape} viewed as {new_shape}")
    return tuple((lo, h - lo) for lo, h in zip(low, high))


def _spec_shape(entry):
    """The tile shape a pass's spec ``entry`` names -- a buffer's tile, or a
    ``Window``'s sizes -- ``None`` for a kernel input passed whole."""
    if isinstance(entry, Window):
        return tuple(entry.sizes)
    sizes = getattr(entry, "tile_sizes", None)
    return None if sizes is None else tuple(sizes)


def _broadcast(region, shape, widths):
    """The region and tile-wide shape of an elementwise op reading the
    slice ``region`` of a value of ``shape`` beside operands of the
    tile-wide shapes ``widths`` (``None`` for an unknown one): the
    broadcast of the shapes, each dim the value holds one element of and
    the result more read whole (an epilogue reading the matmul's result
    broadcast along a new dim, ``broadcast_epilogues``)."""
    known = [tuple(shape)] + [tuple(w) for w in widths if w is not None]
    result = tuple(torch.broadcast_shapes(*known))
    lead = len(result) - len(shape)
    widened = []
    for d, size in enumerate(result):
        if d < lead or (shape[d - lead] == 1 and size > 1):
            widened.append((0, size))
        else:
            widened.append(region[d - lead])
    return tuple(widened), result


def _slice_window(node):
    """``(dim, start, end, step)`` of slice ``node``, ``end`` ``None`` for
    its input's end."""
    arguments = list(node.args[1:])
    defaults = [0, None, None, 1]
    dim, start, end, step = arguments + defaults[len(arguments) :]
    if end is not None and end >= SLICE_TO_END:
        end = None
    return dim, start or 0, end, step


def _sliced(node, region, shape, extent):
    """What slice ``node`` gives of the slice ``region`` -- ``(start,
    size)`` per dim -- of its input of tile-wide ``shape``: its region of
    its own tile-wide result, that result's shape, and ``(dim, start,
    end)`` of the slice on the region's values, its step after them when
    it is not 1; or ``None`` when ``region`` holds none of the slice's
    elements (a part of a stack one after another the eviction slice does
    not reach).  The slice keeps those of its elements ``region`` holds,
    every ``step``-th from its start: an eviction slice before a crop's end
    (``plan.gemm.crop_windows``, ``_cropped_region``) lies inside its
    window.  A part of a stack one after another is stated over the
    stack's untiled ``extent`` along its dim (``MatmulPlan.stack``): a tile
    of the stack holds each part's share of its features side by side, in
    order, as its gathering load lands them (``load_parts``), so the window
    is scaled to the tile; any other slice (``extent`` ``None``) is stated
    over the tile.

    Raises:
        NotImplementedError: A stepped window scaled to a tile, or a tile
            holding no whole number of the window's elements.
    """
    dim, start, end, step = _slice_window(node)
    dim %= len(shape)
    if extent is None:
        extent = shape[dim]
    end = extent if end is None else min(end, extent)
    if extent != shape[dim]:
        if (
            step != 1
            or (start * shape[dim]) % extent
            or (end * shape[dim]) % extent
        ):
            raise NotImplementedError(
                f"{node.name}: a window [{start}, {end}) step {step} of "
                f"{extent} that a tile of {shape[dim]} does not hold in "
                "whole elements"
            )
        start = start * shape[dim] // extent
        end = end * shape[dim] // extent
    low, size = region[dim]
    kept_low, kept_end = max(low, start), min(low + size, end)
    # The first element the slice keeps from ``kept_low`` on, and how many.
    first = start + -(-(kept_low - start) // step) * step
    count = -(-(kept_end - first) // step)
    if count < 1:
        return None
    cut = list(region)
    cut[dim] = ((first - start) // step, count)
    sliced = list(shape)
    sliced[dim] = -(-(end - start) // step)
    window = (dim, first - low, kept_end - low)
    return tuple(cut), tuple(sliced), window + ((step,) if step != 1 else ())


def load_parts(stack, slot, src, dst, offsets, **copy):
    """Load the tile of a stack one after another's operand (its weight or
    bias, ``KernelExtension.loads``) gathered from each part: a tile
    holding ``tile`` of the stack's features holds each part's share of
    them side by side, in order -- at step ``n`` part ``i``'s features
    ``start_i + n * share_i`` on -- so the ops riding the matmul read each
    part as one window of the tile (``SliceTail``).  One DMA per part.

    Args:
        stack: ``(parts, extent)`` (``MatmulPlan.stack``).
        slot: The operand's slot (unused: ``dst`` is it).
        src: The operand in DRAM, its last dim the stack's features.
        dst: The slot's tile.
        offsets: Where the tile starts in ``src``, per dim of ``src``.
        **copy: The rest of ``voyager.async_load``'s arguments.

    Raises:
        NotImplementedError: The load moves its tile (a permutation or a
            pad).
    """
    if copy.get("permutation") is not None or copy.get("padding") is not None:
        raise NotImplementedError("a gathered stack load that moves its tile")
    parts, extent = stack
    tile = dst.shape[-1]
    lead = list(offsets[:-1])
    step = offsets[-1] // tile
    column = 0
    for start, end in parts:
        share = (end - start) * tile // extent
        piece = window(
            dst,
            [0] * (dst.dim() - 1) + [column],
            list(dst.shape[:-1]) + [share],
        )
        voyager.async_load(src, piece, lead + [start + step * share])
        column += share


def _stack_buffers(stack, scratch):
    """``load_parts``' bound argument, ``stack`` (it takes no scratch)."""
    return stack


def _cropped_region(behind, returned, crops, region):
    """``(crop, region)``: the crop among ``behind`` (the ops behind the
    matmul) of the matmul's result the planner found (``crops``, each
    crop's end by op, ``MatmulPlan.crops``) that ends inside the eviction
    slice ``region`` of the result tile, and the part of ``region`` before
    its end; ``(None, region)`` when no crop ends inside it.  Every value
    the ops return then lies behind the crop, so the ops run on the kept
    columns alone.

    Raises:
        NotImplementedError: Two crops end in ``region``, or a value
            returned does not lie behind the crop.
    """
    low, size = region[-1]
    ends = [
        (node, crops[node])
        for node in behind
        if node in crops and low < crops[node] < low + size
    ]
    if not ends:
        return None, region
    if len(ends) > 1:
        raise NotImplementedError(
            f"{ends[0][0].name}: two crops end in one eviction slice"
        )
    crop, end = ends[0]
    behind_crop = {crop}
    for node in behind:
        if any(n in behind_crop for n in node.all_input_nodes):
            behind_crop.add(node)
    outside = [n for n in returned if n not in behind_crop]
    if outside:
        raise NotImplementedError(
            f"{outside[0].name}: a result beside the crop {crop.name}"
        )
    return crop, (*region[:-1], (low, end - low))


def _scales_region(quantize, region):
    """The region of the scales ``quantize_mx`` node ``quantize`` gives on
    the slice ``region`` of its input: a block of the last dim an element.

    Raises:
        NotImplementedError: The slice cuts a block.
    """
    block = get_arg_value(quantize, 3, "block_size")
    *lead, (start, size) = region
    if start % block or size % block:
        raise NotImplementedError(f"{quantize.name}: part of a block")
    return (*lead, (start // block, size // block))


def _permuted(node, values):
    """``values``, one per dim of the tile relayout ``node`` reads, in the
    order of the dims of its result."""
    rank = len(values)
    if node.target is torch.ops.aten.permute.default:
        order = [d % rank for d in node.args[1]]
    else:
        order = list(range(rank))
        first, second = (d % rank for d in node.args[1:3])
        order[first], order[second] = order[second], order[first]
    return tuple(values[d] for d in order)


def transpose_through(source, dst, local, ordinal, copies=None):
    """Transpose the last two dims of tile ``source`` into ``dst`` on TensorE
    through the PSUM box ``local``, ``[tiles, partitions, width]``: per
    element of their leading dims and 128 of its columns, its rows ``width``
    at a time (128-row blocks side by side) into the next of ``local``'s
    tiles, then copied out of it into ``dst``.  Call ``ordinal`` of a
    sequence starts on the tile after the previous call's, so consecutive
    calls rotate through the tiles.

    ``copies`` maps each element of ``source``'s leading dims to those of
    ``dst``'s that hold its transpose (a key head repeated for several query
    heads, ``leading_copies``): each matrix is transposed once and copied
    out into each; ``None`` for one each, the same leading dims."""
    count, parts, width = local.shape
    *lead, rows, cols = source.shape
    *out_lead, _, _ = dst.shape
    if copies is None:
        copies = {
            coords: [coords]
            for coords in itertools.product(*(range(n) for n in lead))
        }
    runs = [
        (coords, j, i)
        for coords in copies
        for j in range(0, cols, parts)
        for i in range(0, rows, width)
    ]
    for n, (coords, j, i) in enumerate(runs):
        c, r = min(parts, cols - j), min(width, rows - i)
        tile = get_slot(local, (ordinal * len(runs) + n) % count)
        tile = window(tile, (0, 0), (c, r))
        block = window(
            source, [*coords, i, j], [1] * len(lead) + [r, c], range(len(lead))
        )
        voyager.insert(torch.transpose(block, 0, 1), tile)
        for held in copies[coords]:
            out = window(
                dst,
                [*held, j, i],
                [1] * len(out_lead) + [c, r],
                range(len(out_lead)),
            )
            voyager.insert(tile.clone(), out)


def leading_copies(views, shape):
    """Which elements of the leading dims of a value made from a tile of
    ``shape`` through ``views`` -- ops that keep its last two dims, a GQA
    repeat of heads -- hold each of the tile's matrices: ``{tile coords:
    [value coords, ...]}``, read off the views applied to the tile's element
    numbers.

    Raises:
        NotImplementedError: A matrix of the value is no matrix of the
            tile.
    """
    numbers = torch.arange(math.prod(shape)).reshape(shape)
    value = numbers
    for view in views:
        value = view.target(value, *view.args[1:], **view.kwargs)
    *lead, rows, cols = shape
    *out_lead, _, _ = value.shape
    matrix = torch.arange(rows)[:, None] * cols + torch.arange(cols)
    copies = {}
    for coords in itertools.product(*(range(n) for n in out_lead)):
        block = value[coords]
        start = int(block[0, 0])
        if start % (rows * cols) or not torch.equal(block, start + matrix):
            raise NotImplementedError(
                f"{views[-1].name}: a view of {shape} that moves a matrix"
            )
        held = np.unravel_index(start // (rows * cols), lead) if lead else ()
        copies.setdefault(tuple(int(c) for c in held), []).append(coords)
    return copies


def transposed_load_buffers(staging, psum, scratch):
    """The buffers ``load_transposed`` copies an operand's tile through
    (``KernelExtension.loads``): the count and the slots of the tile as
    stored, ``staging``, and the PSUM box ``psum``, each the scratch tile
    the kernel's pass list names it by.  The count is the placement's,
    read off the tile allocated: one slot is allocated with no slot dim.

    Args:
        staging: The staging slots' spec.
        psum: The PSUM box's spec.
        scratch: The kernel's scratch tiles, by name.
    """
    slots = scratch[staging.name]
    slotted = len(slots.shape) > len(staging.shape)
    return slots.shape[0] if slotted else 1, slots, scratch[psum.name]


def load_transposed(buffers, slot, src, dst, offsets, **copy):
    """Load an operand stored transposed into its slot ``dst``
    (``KernelExtension.loads``): its tile with the last two dims swapped
    back into staging slot ``slot`` by DMA -- the tile as stored, or
    through the reorder of the input's rows its load does (MLA's ``Kᵀ``,
    ``plan.gemm.row_reorder_load``) -- then TensorE transposing it into
    ``dst`` through the PSUM box (``transpose_through``).  NKI orders the
    transpose behind the DMA by their dependence.

    Args:
        buffers: ``transposed_load_buffers``'.
        slot: The operand's slot.
        src: The operand in DRAM.
        dst: The slot's tile.
        offsets: Where the tile starts in ``src``, per dim of ``src``.
        **copy: The rest of ``voyager.async_load``'s arguments; its
            ``permutation`` (dim ``i`` of ``dst`` holds dim
            ``permutation[i]`` of ``src``) keeps ``src``'s last dim in the
            staging tile's last dim.
    """
    order = tuple(copy.pop("permutation"))
    staged_order = order[:-2] + (order[-1], order[-2])
    sizes = list(dst.shape[:-2]) + [dst.shape[-1], dst.shape[-2]]
    slots, staging, psum = buffers
    if slots > 1:
        stage = get_slot(staging.view(slots, *sizes), slot)
    else:
        stage = staging.view(sizes)
    if staged_order != tuple(sorted(staged_order)):
        copy["permutation"] = list(staged_order)
    voyager.async_load(src, stage, offsets, **copy)
    transpose_through(stage, dst, psum, slot)


@dataclass(frozen=True)
class SliceTail:
    """The ops riding a matmul's pass, run on one slice of its output
    tile.

    Attributes:
        steps: The ops on the slice as ``pass_steps`` spells them: the
            slice's product, then the operands, in; its views at the
            slice's sizes, every other op as it is.
        returned: The positions of the values among the steps' results,
            the product's and its views' left out.
        copied: The positions among the values the slice writes of the
            product itself, which the steps do not return (a subgraph may
            not return its input): ``_evict`` copies it out of PSUM.
        viewed: The positions among them of the values that only view the
            product, which the steps do not return either.
        views: ``(steps, positions)`` of those views, as ``pass_steps``
            spells them, the product in.
        present: The positions among the pass's values of those the slice
            writes: all but a part of a stack one after another the slice
            does not reach (``_sliced``).
        operands: ``(in_specs entry, region)`` of each operand the ops
            read, in the order ``steps`` take them: the region of its tile
            the slice reads, ``None`` for one passed whole.
        results: The region of its destination tile each value lands in.
    """

    steps: list
    returned: tuple
    copied: tuple
    viewed: tuple
    views: tuple
    present: tuple
    operands: tuple
    results: tuple

    @classmethod
    def build(cls, kernel_pass, index, head, acc_shape, region, matmul):
        """The ``SliceTail`` of the ops behind ``head`` in ``kernel_pass``
        on the slice ``region`` -- ``(start, size)`` per dim -- of the
        matmul's result tile ``acc_shape``, the kernel's ``MatmulPlan``
        ``matmul`` saying which slices are crops and parts of a stack.

        Every value carries its region of the tile-wide value its op
        computes: an elementwise op its first computed input's, which each
        operand it takes is read over (``_aligned``); a view its input's
        re-mapped (``_reshaped``); a relayout its input's permuted; the
        scales ``quantize_mx`` gives its input's, a block of the last dim
        to an element (``_scales_region``).

        Args:
            kernel_pass: The matmul's pass.
            index: Its position in the kernel's list.
            head: The op whose result PSUM holds: its matmul, or the add
                of the product to the running sum.
            acc_shape: The matmul's result tile, as PSUM holds it.
            region: The slice.
            matmul: The kernel's ``MatmulPlan``.

        Raises:
            NotImplementedError: An op reads no value the pass computes,
                the slice reads an operand over two regions, it cuts a
                block of ``quantize_mx``'s, or a view is no ``view``.
        """
        nodes = list(kernel_pass.graph.nodes)
        entries = dict(
            zip(
                (n for n in nodes if n.op == "placeholder"),
                kernel_pass.in_specs,
            )
        )
        returned = next(n for n in nodes if n.op == "output").args[0]
        if not isinstance(returned, (tuple, list)):
            returned = [returned]
        graph = torch.fx.Graph()
        product = graph.placeholder("product")
        behind = nodes[nodes.index(head) + 1 :]
        crops = {nodes[at]: end for at, end in matmul.crops.items()}
        crop, region = _cropped_region(behind, returned, crops, region)
        remap = {head: product}
        if crop is not None:
            # The ops run on the columns the crop keeps alone.
            kept = region[-1][1]
            narrowed = graph.call_function(
                _SLICE, (product, len(region) - 1, 0, kept)
            )
            narrowed.meta = dict(crop.meta)
            remap[head] = narrowed
        regions, shapes = {head: region}, {head: tuple(acc_shape)}
        operands = {}

        def tile_of(node):
            if node not in remap:
                # Placeholders lead the graph, in the order ``run`` takes
                # its tiles (``pass_steps``).
                first_op = next(
                    (n for n in graph.nodes if n.op != "placeholder"), None
                )
                if first_op is None:
                    remap[node] = graph.placeholder(node.name)
                else:
                    with graph.inserting_before(first_op):
                        remap[node] = graph.placeholder(node.name)
                operands[node] = None
            return remap[node]

        # The values of parts the slice does not reach (``_sliced``).
        absent = set()
        for node in behind:
            if node.op != "call_function":
                continue
            if absent & set(node.all_input_nodes):
                absent.add(node)
                continue
            computed = [n for n in node.all_input_nodes if n in regions]
            if not computed:
                raise NotImplementedError(f"{node.name}: reads no slice")
            source = computed[0]
            if node.target is operator.getitem:
                regions[node], shapes[node] = regions[source], shapes[source]
                if node.args[1] == 0:
                    regions[node] = _scales_region(source, regions[source])
                remap[node] = graph.node_copy(node, tile_of)
                continue
            if op_name(node) == "slice":
                extent = None
                if nodes.index(node) in matmul.stack_windows:
                    extent = matmul.stack[1]
                sliced = _sliced(node, regions[source], shapes[source], extent)
                if sliced is None:
                    absent.add(node)
                    continue
                regions[node], shapes[node], cut = sliced
                window_node = graph.call_function(_SLICE, (remap[source], *cut))
                window_node.name, window_node.meta = node.name, dict(node.meta)
                remap[node] = window_node
                continue
            if is_nop(node) and node.target in _KEPT_NOPS:
                # A cast to its own dtype (left by ``transform``'s removal of
                # float32 casts) passes its value on as it is.
                regions[node], shapes[node] = regions[source], shapes[source]
                remap[node] = graph.node_copy(node, tile_of)
                continue
            if is_nop(node):
                if op_name(node) not in VIEW_OP_NAMES:
                    raise NotImplementedError(
                        f"{node.name}: a {op_name(node)} riding a matmul"
                    )
                shapes[node] = tuple(node.args[1])
                regions[node] = _reshaped(
                    regions[source], shapes[source], shapes[node]
                )
                sizes = [size for _, size in regions[node]]
                view = graph.call_function(_VIEW, (remap[source], sizes))
                view.name, view.meta = node.name, dict(node.meta)
                remap[node] = view
                continue
            if node.target in RELAYOUTS:
                regions[node] = _permuted(node, regions[source])
                shapes[node] = _permuted(node, shapes[source])
            else:
                widths = [
                    shapes.get(n) or _spec_shape(entries.get(n))
                    for n in node.all_input_nodes
                ]
                regions[node], shapes[node] = _broadcast(
                    regions[source], shapes[source], widths
                )
                for operand in node.all_input_nodes:
                    if operand.op != "placeholder":
                        continue
                    tile_of(operand)
                    if isinstance(entries[operand], int):
                        # Passed whole: every op reads all of it.
                        continue
                    # The parts of a stack one after another the slice
                    # holds each have their own region; an operand they
                    # broadcast is read over one window of its tile.
                    shape = _spec_shape(entries[operand])
                    read = operands[operand] or regions[node]
                    region_read = _operand_region(shape, regions[node])
                    if _operand_region(shape, read) != region_read:
                        raise NotImplementedError(
                            f"{operand.name}: two regions"
                        )
                    operands[operand] = read
            remap[node] = graph.node_copy(node, tile_of)
        present = tuple(p for p, n in enumerate(returned) if n not in absent)
        returned = [returned[p] for p in present]
        copied = tuple(p for p, n in enumerate(returned) if n is head)
        # A value that only views the product is traced apart from the
        # steps, which may run beside scratch (``with_scratch``), whose
        # subgraph may not return a view of its input.
        viewed, chains = [], set()
        for p, n in enumerate(returned):
            node, chain = remap[n], []
            while node.target in _ALIASING:
                chain.append(node)
                node = node.args[0]
            if n is not head and node is product:
                viewed.append(p)
                chains.update(chain)
        views = torch.fx.Graph()
        copies = {product: views.placeholder(product.name)}
        for node in graph.nodes:
            if node in chains:
                copies[node] = views.node_copy(node, copies.__getitem__)
        views.output(tuple(copies[remap[returned[p]]] for p in viewed))
        graph.output(
            tuple(
                remap[n]
                for p, n in enumerate(returned)
                if n is not head and p not in viewed
            )
        )
        for node in reversed(list(graph.nodes)):
            if node in chains and not node.users:
                graph.erase_node(node)
        # The ops may only view the product, which the matmul computes.
        steps, positions = pass_steps(graph, index, computed=(product.name,))
        return cls(
            steps,
            positions,
            copied,
            tuple(viewed),
            pass_steps(views, index, computed=(product.name,)),
            present,
            tuple(
                (
                    entries[operand],
                    None if isinstance(entries[operand], int) else read,
                )
                for operand, read in operands.items()
            ),
            tuple(regions[n] for n in returned),
        )

    def run(self, *tiles):
        """The values of the ops on the slice's product and operand
        ``tiles``."""
        return run_steps(self.steps, self.returned, tiles)

    def values(self, product, compute, copy):
        """The values the slice writes, in order: the views of the product
        (``viewed``), the steps' values and copies of the product itself
        (``copied``), traced in that order.

        Args:
            product: The slice's product.
            compute: Gives the steps' values (``run`` on the product and
                the operand tiles, beside the eviction's scratch); called
                only when the steps return a value.
            copy: Gives the product copied out of PSUM.
        """
        values = dict(zip(self.viewed, run_steps(*self.views, [product])))
        computed = [
            p
            for p in range(len(self.results))
            if p not in values and p not in self.copied
        ]
        if computed:
            values.update(zip(computed, compute()))
        for position in self.copied:
            values[position] = copy()
        return [values[p] for p in range(len(self.results))]


def _entry_tile(entry, tiles, grid_index=None):
    """The tile a pass's spec ``entry`` names among a step's ``tiles``: a
    kernel input passed whole by its position, a buffer by its name, or the
    window of a buffer a ``Window`` names at step ``grid_index`` (an op
    riding a K-major matmul reading its activation's tile, ``SliceTail``)."""
    if isinstance(entry, int):
        return tiles[entry]
    if not isinstance(entry, Window):
        return tiles[entry.name]
    offsets = [
        offset if isinstance(offset, int) else grid_index[offset[0]] * offset[1]
        for offset in entry.offsets
    ]
    steps = list(entry.steps or (1,) * len(entry.sizes))
    slot = tiles[entry.spec.name]
    return voyager.subview(slot, offsets, list(entry.sizes), steps, [])


def _step_number(grid_index, grid):
    """The position of step ``grid_index`` in the sweep of ``grid``."""
    step = 0
    for coord, extent in zip(grid_index, grid):
        step = step * extent + coord
    return step


class GemmSteps:
    """A pass holding a matmul as TensorE runs it: what the shared loop
    calls, on the grid steps the pass's guards name, in place of the
    pass's graph (``KernelExtension.runs``).  Its round of the kernel's
    plan (``MatmulRound``) decides what a step does: a round that adds its
    products to the sum PSUM keeps, and one that keeps it for a later
    round, evicting nothing.  The views riding the kernel's eviction of
    the result decide the slices of every round alike (``row_step``,
    ``run_groups``, ``MatmulPlan.evict_width``), so each round sums a
    slice in the same PSUM bank.

    Attributes:
        kernel_pass: The matmul's pass.
        index: Its position in the kernel's list.
        grid: The grid the kernel sweeps, the reduction innermost.
        nodes: The pass's nodes, in order.
        anchor: The pass's matmul.
        entries: What the matmul reads each operand from, by role
            (``MatmulRound.operands``).
        op: The GEMM op each slice calls.
        kwargs: The GEMM's arguments other than tensors, with each slice's
            ``layout``: the GEMM's own, or ``"cx,ck->xk"`` reading a
            transposed row-major activation.
        mx: The GEMM's operands are MX.
        scratch: The buffers the pass names beside its operands, by key
            (``Pass.scratch``).
        transposes: The PSUM box a row-major activation is transposed into,
            else ``None``.
        groups: ``(start, stop)`` of each run of the contraction a
            transposition tile holds: as many whole 128-deep blocks as fit,
            a short last block alone.
        out_transposed: The matmul stores its result ``[cols, rows]``.
        acc_shape: The matmul's result tile, as PSUM holds it.
        depth: The contraction of one step.
        row_chunks: ``(batch coordinates, row, rows)`` of each 128 rows of
            the result tile as PSUM holds it (the output's columns when it
            is stored transposed), in order.
        columns: ``(column, columns)`` of each run of 512 of its columns.
        tails: The ``SliceTail`` of each slice, by ``(row chunk, column
            run)``; empty when no op rides the pass.
        accumulates: The pass adds each product to the sum PSUM keeps
            (``MatmulRound.accumulates``).
        keeps: The pass leaves its result in PSUM for a later round
            (``MatmulRound.keeps``), evicting nothing.
        split: The pass is a round of a reduction split over grid steps.
        copies: The riding ops compute nothing: a slice is copied out of
            PSUM.
        deferred: The riding ops compute and move nothing: a split
            reduction's last round evicts the slices after all its GEMMs.
        results: The PSUM box the slices' GEMMs write.
        product_record: What the trace records on a slice's GEMM: the
            pass's matmul, its product stored as PSUM holds it.
        accumulate_record: What it records on a slice's add of its
            product to the sum, TensorE's ``matmul_accumulate`` with the
            GEMM: the pass's add; ``None`` unless the pass
            ``accumulates``.
        copy_record: What it records on a slice's copy out of PSUM: the
            pass's matmul, stored in its dtype.
        group: The row chunks one eviction reads together (``run_groups``).
    """

    # A conv's steps (``ConvSteps``) evict each chunk alone.
    group = 1

    def __init__(self, kernel_pass, matmul_round, matmul, config, grid):
        """Read the steps of ``kernel_pass`` off the kernel's plan.

        Args:
            kernel_pass: The matmul's pass.
            matmul_round: Its ``MatmulRound``.
            matmul: The kernel's ``MatmulPlan``.
            config: The ``TrainiumConfig``; taken for ``ConvSteps``, which
                cuts its slices by it.
            grid: The grid the kernel sweeps.
        """
        riding = self._read_round(kernel_pass, matmul_round, grid)
        anchor = self.anchor
        self.transposes = None
        if matmul.transposes_activation:
            self.transposes = self.scratch[TRANSPOSES]
        self.out_transposed = writes_transposed(anchor)
        if self.transposes is not None and self.out_transposed:
            raise NotImplementedError(f"{anchor}: a row-major transposed GEMM")
        self.op = SLICE_OPS.get(anchor.target, anchor.target)
        self.mx = anchor.target in MX_GEMMS
        if self.mx and self.out_transposed:
            raise NotImplementedError(f"{anchor}: a transposed MX GEMM")
        layout = "cx,ck->xk" if self.transposes else str(gemm_layout(anchor))
        self.kwargs["layout"] = layout

        self.depth = self.entries["w"].tile_sizes[-2]
        self.acc_shape = matmul.result_tile
        *batch, rows, cols = self.acc_shape
        views = matmul.evict_views
        p = row_step(rows, cols, views)
        # Row chunks one eviction reads together: a pair of an interleaved
        # stack's parts, one run of the partitions each, of a result with
        # its features on the partitions.
        self.group = 1
        if self.out_transposed:
            self.group = run_groups(rows, cols, views)
        free = matmul.evict_width
        self.row_chunks = [
            (tuple(int(c) for c in np.unravel_index(e, batch)), i, r)
            for e in range(math.prod(batch))
            for i, r in ((i, min(p, rows - i)) for i in range(0, rows, p))
        ]
        self.columns = [(j, min(free, cols - j)) for j in range(0, cols, free)]
        regions = {}
        if riding and not self.keeps:
            for c in range(0, len(self.row_chunks), self.group):
                coords, i, r = self._evicted_rows(c)
                for t, (j, w) in enumerate(self.columns):
                    lead = tuple((x, 1) for x in coords)
                    regions[c, t] = lead + ((i, r), (j, w))
        self._build_tails(matmul_round, matmul, regions)
        if self.transposes is not None:
            # The runs of the contraction the activation is transposed in.
            per_tile = self.transposes.shape[0] // p
            whole = self.depth // p * p
            self.groups = [
                (lo, min(whole, lo + per_tile * p))
                for lo in range(0, whole, per_tile * p)
            ]
            if self.depth % p:
                self.groups.append((whole, self.depth))

    def _read_round(self, kernel_pass, matmul_round, grid):
        """Read what the steps of any matmul's round take off its
        ``MatmulRound``: the pass and its nodes by name, the matmul, its
        operands and other arguments, what the trace records on its ops,
        its scratch and its PSUM results, whether it adds to or keeps the
        sum.

        Returns:
            The ops riding the round's eviction, as its pass holds them.
        """
        index = matmul_round.index
        self.kernel_pass, self.index, self.grid = kernel_pass, index, grid
        self.nodes = list(kernel_pass.graph.nodes)
        self.anchor = anchor = self.nodes[matmul_round.anchor]
        self.entries = matmul_round.operands
        self.accumulates = matmul_round.accumulates
        self.product_record = pass_op_record(index, anchor.name, None)
        self.accumulate_record = None
        if self.accumulates:
            self.accumulate_record = pass_op_record(
                index, self.nodes[matmul_round.head].name, None
            )
        self.copy_record = pass_op_record(
            index, anchor.name, anchor.meta.get("dtype")
        )
        self.scratch = dict(kernel_pass.scratch)
        self.kwargs = {
            k: v
            for k, v in anchor.kwargs.items()
            if not isinstance(v, torch.fx.Node)
        }
        # Each slice's product lands in a PSUM tile, summed in its dtype.
        self.results = self.scratch[RESULTS]
        self.kwargs["out_dtype"] = self.results.dtype
        self.keeps = matmul_round.keeps
        self.split = self.accumulates or self.keeps
        riding = [self.nodes[at] for at in matmul_round.riding]
        self.copies = not any(computes(op) for op in riding)
        self.deferred = self.split and all(is_nop(op) for op in riding)
        return riding

    def _build_tails(self, matmul_round, matmul, regions):
        """``tails``: the ``SliceTail`` of each eviction slice ``regions``
        names, by ``(row chunk, column run)``, of the round's result tile
        ``acc_shape``."""
        head = self.nodes[matmul_round.head]
        self.tails = {
            key: SliceTail.build(
                self.kernel_pass,
                self.index,
                head,
                self.acc_shape,
                region,
                matmul,
            )
            for key, region in regions.items()
        }

    def run(self, grid_index, tiles):
        """One step of the pass, called with the step's grid coordinates
        and its tiles, by buffer name: per row chunk, the activation
        transposed when row-major and the slices' GEMMs into PSUM --
        written, or added to the sum it keeps (``accumulates``) -- and
        the evictions, unless the pass ``keeps`` the sum."""
        step = _step_number(grid_index, self.grid)
        boxes = {key: tiles[spec.name] for key, spec in self.scratch.items()}
        outs = [
            _entry_tile(entry, tiles) for entry in self.kernel_pass.out_specs
        ]
        weight = _entry_tile(self.entries["w"], tiles)
        activation = _entry_tile(self.entries["x"], tiles)
        evict = not self.keeps and not self.deferred
        for c, chunk in enumerate(self.row_chunks):
            source = activation
            if self.transposes is not None:
                source = self._transposed(activation, boxes, step, c)
            for t, (j, w) in enumerate(self.columns):
                psum = self._psum(boxes, step, c, t)
                product = self._product(
                    tiles, boxes, source, weight, chunk, j, w
                )
                if self.accumulates:
                    with fx_traceback.annotate(self.accumulate_record):
                        product = product + psum
                voyager.insert(product, psum)
                if evict and c % self.group == self.group - 1:
                    first = c - self.group + 1
                    held = self._psum(boxes, step, first, t, whole=True)
                    self._evict(tiles, outs, boxes, held, first, t, grid_index)
        if self.deferred and not self.keeps:
            for c in range(0, len(self.row_chunks), self.group):
                for t in range(len(self.columns)):
                    psum = self._psum(boxes, step, c, t, whole=True)
                    self._evict(tiles, outs, boxes, psum, c, t, grid_index)

    def _evicted_rows(self, c):
        """``(batch coordinates, row, rows)`` one eviction from row chunk
        ``c`` reads: the chunk, or the group of ``group`` chunks it
        starts."""
        coords, i, _ = self.row_chunks[c]
        last = self.row_chunks[c + self.group - 1]
        return coords, i, last[1] + last[2] - i

    def _psum(self, boxes, step, c, t, whole=False):
        """The PSUM tile slice ``t`` of row chunk ``c`` writes: its bank of a
        split reduction's sum, or the next of the rotating accumulators.  A
        group of chunks one eviction reads (``group``) shares one tile, a
        run of its partitions each; ``whole`` gives the group's rows from
        chunk ``c``, the group's first."""
        slices = len(self.row_chunks) // self.group * len(self.columns)
        index = c // self.group * len(self.columns) + t
        if not self.split:
            index = (step * slices + index) % self.results.num_slots
        cols = self.columns[t][1]
        # One bank is allocated unslotted (``PipelinedKernel._allocate``).
        tile = boxes[RESULTS]
        if self.results.num_slots > 1:
            tile = get_slot(tile, index)
        if whole:
            _, _, rows = self._evicted_rows(c)
            return window(tile, (0, 0), (rows, cols))
        start = c % self.group * self.row_chunks[0][2]
        return window(tile, (start, 0), (self.row_chunks[c][2], cols))

    def _product(self, tiles, boxes, activation, weight, chunk, j, w):
        """The GEMM of one slice, ``chunk``'s rows and columns ``j .. j +
        w``: of the transposed row-major activation, or of the part of the
        activation tile the slice reads, by the weight's; with the bias the
        pass's matmul reads, beside its ``product`` scratch in ``boxes``.
        The traced op records the pass's matmul, its product stored as
        PSUM holds it."""
        coords, i, r = chunk
        depth = self.depth
        kwargs = dict(self.kwargs)
        for name in ("input_scale", "weight_scale"):
            if name in self.entries:
                kwargs[name] = _entry_tile(self.entries[name], tiles)
        if self.transposes is not None:
            act = activation
            weight = _matrix(weight, coords, (0, j), (depth, w))
        elif self.out_transposed:
            act = _matrix(activation, coords, (0, j), (depth, w))
            weight = _matrix(weight, coords, (0, i), (depth, r))
        elif self.mx:
            # An MX activation keeps its rows, its scales a column per
            # block of the contraction, a weight's a row per block.
            blocks = depth // kwargs["block_size"]
            act = _matrix(activation, coords, (i, 0), (r, depth))
            weight = _matrix(weight, coords, (0, j), (depth, w))
            kwargs["input_scale"] = _matrix(
                kwargs["input_scale"], coords, (i, 0), (r, blocks)
            )
            kwargs["weight_scale"] = _matrix(
                kwargs["weight_scale"], coords, (0, j), (blocks, w)
            )
        else:
            act = _matrix(activation, coords, (0, i), (depth, r))
            weight = _matrix(weight, coords, (0, j), (depth, w))
        record = self.product_record
        if "bias" not in self.entries:
            with fx_traceback.annotate(record):
                return self.op(act, weight, **kwargs)
        start, size = (i, r) if self.out_transposed else (j, w)
        bias = _entry_tile(self.entries["bias"], tiles)
        bias = window(bias, (start,), (size,))

        def biased(act, weight, bias):
            with fx_traceback.annotate(record):
                return self.op(act, weight, bias, **kwargs)

        return self._beside_scratch(
            PRODUCT_GROUP, biased, [act, weight, bias], boxes
        )

    def _transposed(self, activation, boxes, step, c):
        """Row chunk ``c`` of the row-major ``activation`` tile transposed:
        its 128 rows, a group of blocks at a time into the next
        transposition tile in PSUM, each tile copied out whole into the
        SBUF tile returned ``[contraction, rows]``."""
        coords, i, r = self.row_chunks[c]
        depth = self.depth
        ordinal = step * len(self.row_chunks) + c
        source = _matrix(activation, coords, (i, 0), (r, depth))
        slots = self.scratch[TRANSPOSED].num_slots
        at = get_slot(boxes[TRANSPOSED], ordinal % slots)
        for g, (lo, hi) in enumerate(self.groups):
            tile = (ordinal * len(self.groups) + g) % self.transposes.num_slots
            psum = window(
                get_slot(boxes[TRANSPOSES], tile), (0, 0), (hi - lo, r)
            )
            block = window(source, (0, lo), (r, hi - lo))
            voyager.insert(torch.transpose(block, 0, 1), psum)
            voyager.insert(psum.clone(), window(at, (lo, 0), (hi - lo, r)))
        return window(at, (0, 0), (depth, r))

    def _evict(self, tiles, outs, boxes, psum, c, t, grid_index):
        """Evict slice ``t`` of row chunk ``c`` -- of the group of chunks it
        starts (``group``) -- from ``psum`` on step ``grid_index``: through
        the ops riding the pass (``tails``), or copied, into the tiles the
        pass writes.  A copy records the pass's matmul, whose result it
        stores."""
        coords, i, r = self._evicted_rows(c)
        j, w = self.columns[t]
        value = psum
        if self.copies:
            with fx_traceback.annotate(self.copy_record):
                value = psum.clone()
        value = value.view([1] * len(coords) + [r, w])
        results = [(value, tuple((x, 1) for x in coords) + ((i, r), (j, w)))]
        if self.tails:
            tail = self.tails[c, t]
            windows = [
                (
                    _entry_tile(entry, tiles, grid_index)
                    if region is None
                    else _aligned(_entry_tile(entry, tiles, grid_index), region)
                )
                for entry, region in tail.operands
            ]

            def copy():
                # The product the pass also writes as it is: a copy out of
                # PSUM, as a pass with no op riding it.
                with fx_traceback.annotate(self.copy_record):
                    return psum.clone().view(value.shape)

            compute = functools.partial(
                self._beside_scratch,
                EVICT_GROUP,
                tail.run,
                [value, *windows],
                boxes,
            )
            evicted = tail.values(value, compute, copy)
            results = zip(evicted, tail.results)
            outs = [outs[p] for p in tail.present]
        for (result, region), out in zip(results, outs):
            voyager.insert(result, _region_window(out, region))

    def _beside_scratch(self, group, compute, operands, boxes):
        """``compute(*operands)`` beside the scratch regions in ``boxes`` of
        the op group ``group``, handed to it by name (``with_scratch``);
        bare when the group has none."""
        named = {
            name: boxes[name] for name in group_regions(self.scratch, group)
        }
        if not named:
            return compute(*operands)
        return with_scratch(compute, operands, named)


class TensorTranspose:
    """A pass transposing a tile's last two dims, as TensorE runs it
    through PSUM (``transpose_through``): what the shared loop calls each
    step in place of the pass's graph.  The trace reads no FX node, so what
    the pass names is read when this is made.

    Attributes:
        source: The name of the buffer the pass reads, whole.
        destination: The name of the buffer it writes.
        written: ``(offsets, sizes)`` of the window of it the pass writes (a
            joined cat's piece, ``plan.base._join_on_chip``), ``None`` for
            all of it.
        box: The name of its PSUM box (``STAGED_TRANSPOSES``).
        record: What the trace records on each op, the pass's transpose
            (``pass_op_record``).
        grid: The grid the kernel sweeps.
    """

    def __init__(self, kernel_pass, index, grid):
        *views, transpose = pass_ops(kernel_pass)
        (source,) = kernel_pass.in_specs
        destination, written = window_of(kernel_pass.out_specs[0])
        self.source, self.destination = source.name, destination.name
        self.written = None
        if written is not None:
            self.written = (tuple(written.offsets), tuple(written.sizes))
        # The views the transpose reads its input through (a repeat of key
        # heads): each matrix of the input transposed once, copied out to
        # every head holding it.
        self.copies = None
        if views:
            self.copies = leading_copies(views, tuple(source.tile_sizes))
        self.box = dict(kernel_pass.scratch)[STAGED_TRANSPOSES].name
        self.record = pass_op_record(
            index, transpose.name, transpose.meta.get("dtype")
        )
        self.grid = grid

    def run(self, grid_index, tiles):
        """One step of the pass, its tiles by buffer name."""
        destination = tiles[self.destination]
        if self.written is not None:
            destination = window(destination, *self.written)
        with fx_traceback.annotate(self.record):
            transpose_through(
                tiles[self.source],
                destination,
                tiles[self.box],
                _step_number(grid_index, self.grid),
                self.copies,
            )


# The Trainium op each two-result form is traced as (``FormPass``), by the
# form's name.
FORM_OPS = {
    ACTIVATION_REDUCE: torch.ops.trainium.exp_sum.default,
    TENSOR_SCALAR_REDUCE: torch.ops.trainium.scalar_reduce.default,
}


class FormPass:
    """A pass whose ops are one instruction (``KernelPlan.forms``):
    ``tensor_scalar`` (``(x op0 column) op1 constant``), ``activation_reduce``
    (``exp(x + column)`` and each row's sum of it) or ``tensor_scalar_reduce``
    (``x op constant``, cast or not, and each row's max or sum of it).  It is
    traced under the form's instruction record (``layouts.instruction``),
    its operands in the form's role order, so the writer writes it by the
    form's method: ``tensor_scalar`` as its two ops, a two-result form as the
    one Trainium op it is (``FORM_OPS``), the stored value and the reduction
    each on an alias of its result.  Each of the pass's ops is recorded on a
    node of the trace (``pass_op_record``).

    Raises:
        NotImplementedError: An operand or a result of the form is read or
            written through a view.
    """

    def __init__(self, kernel_pass, index, form):
        chain = [op for op in pass_ops(kernel_pass) if not is_nop(op)]
        first, last = chain[0], chain[-1]
        results = [last] if form == TENSOR_SCALAR else [chain[-2], last]
        reads = pass_reads(kernel_pass)
        output = next(n for n in kernel_pass.graph.nodes if n.op == "output")
        returned = output.args[0]
        if not isinstance(returned, (list, tuple)):
            returned = [returned]
        written = dict(zip(returned, kernel_pass.out_specs))
        if first.args[0] not in reads or not set(results) <= set(written):
            raise NotImplementedError(
                f"{first.name}: a {form} reading or writing through a view"
            )
        self.data = reads[first.args[0]]
        self.results = [written[op] for op in results]
        self.form, self.column = form, None
        if form != TENSOR_SCALAR_REDUCE:
            self.column = reads[first.args[1]]
        if form == TENSOR_SCALAR:
            self.ops = (first.target, last.target)
            operand = last.args[1]
            self.params = {
                "op0": ALU_OPS[op_name(first)],
                "op1": ALU_OPS[op_name(last)],
                "operand1": operand,
            }
            self.arguments = (operand,)
        elif form == ACTIVATION_REDUCE:
            dtype = window_of(self.results[0])[0].dtype
            self.ops = (FORM_OPS[form],)
            self.arguments = (1.0, dtype)
            self.params = {"func": op_name(results[0]), "scale": 1.0}
        else:
            dtype = window_of(self.results[0])[0].dtype
            self.ops = (FORM_OPS[form],)
            operand = first.args[1]
            self.arguments = (op_name(first), operand, dtype, op_name(last))
            self.params = {
                "op0": op_name(first),
                "operand0": operand,
                "reduce_op": op_name(last),
            }
        self.records = [
            pass_op_record(index, op.name, op.meta.get("dtype"))
            for op in (first, *results)
        ]

    def run(self, grid_index, tiles):
        """One step of the pass, its tiles by buffer name."""
        operands = [_entry_tile(self.data, tiles, grid_index)]
        if self.column is not None:
            operands.append(_entry_tile(self.column, tiles, grid_index))
        dsts = [_entry_tile(r, tiles, grid_index) for r in self.results]
        made, *kept = self.records
        with instruction(self.form, **self.params):
            if self.form == TENSOR_SCALAR:
                first, last = self.ops
                with fx_traceback.annotate(made):
                    value = first(*operands)
                with fx_traceback.annotate(kept[0]):
                    value = last(value, *self.arguments)
                voyager.insert(value, dsts[0])
                return
            (op,) = self.ops
            with fx_traceback.annotate(made):
                results = op(*operands, *self.arguments)
        # Each result's op of the pass is recorded on an alias of it: the
        # trace makes the results' getitems as it calls the op.
        for result, record, dst in zip(results, kept, dsts):
            with fx_traceback.annotate(record):
                voyager.insert(torch.ops.aten.alias.default(result), dst)


def pass_runs(plan):
    """``KernelExtension.runs`` every Trainium builder installs for the
    passes of ``plan`` it writes as its hardware runs them, by position: a
    transpose on TensorE (``TensorTranspose``) and a pass that is one
    instruction (``FormPass``)."""
    runs = {
        position: TensorTranspose(kernel_pass, position, plan.grid).run
        for position, kernel_pass in enumerate(plan.passes)
        if STAGED_TRANSPOSES in dict(kernel_pass.scratch)
    }
    for position, (kernel_pass, form) in enumerate(
        zip(plan.passes, plan.forms)
    ):
        if form is not None:
            runs[position] = FormPass(kernel_pass, position, form).run
    return runs


def build_vector(node, ctx):
    """Trainium's builder of a kernel of vector ops or one a pool opens:
    the shared loop over its pass list, the passes ``pass_runs`` writes as
    it writes them, each buffer laid out as the fit decided
    (``KernelPlan.layouts``)."""
    result = node.meta["tile_result"]
    plan = result.placement.plan
    runs = pass_runs(plan)
    gm = build_kernel(node, ctx, extension=KernelExtension(runs=runs))
    return stamp_plan_layouts(gm, plan)


def _cropped_store(extents, tiles, _, src, dst, offsets, permutation=None):
    """``voyager.async_store`` of tile ``src`` to ``dst`` at ``offsets``,
    each dim of ``extents`` (its extent, by dim) cut to the elements before
    that extent: the whole tile but in the last block along the dim, which
    holds the tail ``extent % tile``."""
    count = list(tiles)
    for d, extent in extents.items():
        tile = tiles[d]
        inside = offsets[d] + tile <= extent
        count[d] = torch.sym_ite(inside, tile, extent % tile)
    voyager.async_store(src, dst, offsets, count=count)


def cropped_stores(passes, grid):
    """``KernelExtension.stores`` of each output of ``passes`` whose tiles
    run past its end along a dim (a crop of a matmul's result,
    ``plan.gemm.crop_windows``), for a kernel swept over ``grid``: each
    tile stored but for its part past the end (``_cropped_store``).

    Raises:
        NotImplementedError: Such an output is a piece of a result, stored
            through a permutation, or tiled along the cut dim by more than
            one grid dim or by a block wholly past its end.
    """
    stores = {}
    for kernel_pass in passes:
        for spec in kernel_pass.out_specs:
            if not isinstance(spec, OutputSpec) or spec.name in stores:
                continue
            # ``shape`` is in the result's dim order, the tile in its own.
            order = spec.permutation or range(len(spec.tile_sizes))
            extents = {
                d: spec.shape[dim]
                for d, (dim, tile) in enumerate(zip(order, spec.tile_sizes))
                if spec.shape[dim] % tile
            }
            if not extents:
                continue
            if spec.offsets is not None or spec.permutation is not None:
                raise NotImplementedError(
                    f"{spec.name}: a piece or a permuted store cut at its end"
                )
            for d, extent in extents.items():
                g = spec.index_map[d]
                tile = spec.tile_sizes[d]
                if not isinstance(g, int) or (grid[g] - 1) * tile >= extent:
                    raise NotImplementedError(
                        f"{spec.name}: dim {d} of {extent} cut by tiles of "
                        f"{tile} the grid does not step one by one"
                    )
            store = functools.partial(
                _cropped_store, extents, tuple(spec.tile_sizes)
            )
            stores[spec.name] = (store, lambda tiles: None)
    return stores


@builds(
    "linear",
    "matmul",
    "conv2d",
    "linear_mx",
    "matmul_mx",
    accepts=lambda op: not is_depthwise(op),
)
def build_gemm(node, ctx, extension=None):
    """Trainium's builder of a kernel around a matmul: the shared loop over
    its pass list, each pass holding the matmul written as ``GemmSteps``
    writes it and the passes ``pass_runs`` writes as it writes them, an
    operand TensorE transposes as it loads loaded by ``load_transposed``
    (``MatmulRound.staged_loads``), each buffer laid out as the fit decided
    (``KernelPlan.layouts``).

    Args:
        node: The kernel.
        ctx: The build settings.
        extension: What a builder around the GEMM adds to the loop (a
            ``block_gemm``'s, ``bufferize/index.py``): its buffers,
            wrapper and own loads and stores; ``None`` for none.

    Raises:
        NotImplementedError: ``extension`` loads an operand TensorE
            transposes as it loads.
    """
    result = node.meta["tile_result"]
    passes, grid = result.passes, result.grid
    config = ctx.config
    # Deferred: ``conv`` builds on this module's ``GemmSteps``.
    from .conv import ConvSteps

    matmul = result.placement.plan.matmul
    runs = pass_runs(result.placement.plan)
    loads = {}
    for matmul_round in matmul.rounds:
        kernel_pass = passes[matmul_round.index]
        anchor = list(kernel_pass.graph.nodes)[matmul_round.anchor]
        steps = ConvSteps if is_conv2d(anchor) else GemmSteps
        runs[matmul_round.index] = steps(
            kernel_pass, matmul_round, matmul, config, grid
        ).run
        for staged in matmul_round.staged_loads:
            buffers = functools.partial(
                transposed_load_buffers, staged.staging, staged.box
            )
            loads[staged.operand.name] = (load_transposed, buffers)
    # The weight-side operands of a stack one after another tiled over its
    # features are gathered from each part.
    stack = matmul.stack
    entries = matmul.finishing.operands if stack is not None else {}
    for role in ("w", "bias", "weight_scale"):
        spec = entries.get(role)
        if not hasattr(spec, "tile_sizes"):
            continue
        # A tile holding the parts whole, or one value for the whole tensor
        # (a scale per tensor), is loaded as it is.
        if spec.tile_sizes[-1] == 1 or spec.tile_sizes[-1] >= stack[1]:
            continue
        if spec.name in loads:
            raise NotImplementedError(
                f"{node.name}: {spec.name} gathered from a stack's parts and "
                "transposed by TensorE as it loads"
            )
        buffers = functools.partial(_stack_buffers, stack)
        loads[spec.name] = (load_parts, buffers)
    stores = cropped_stores(passes, grid)
    if extension is not None:
        both = set(loads) & set(extension.loads)
        if both:
            raise NotImplementedError(
                f"{node.name}: {sorted(both)} loaded by its builder and "
                "transposed by TensorE as it loads"
            )
        if set(stores) & set(extension.stores):
            raise NotImplementedError(
                f"{node.name}: {sorted(stores)} stored by its builder and "
                "cut at their end"
            )
        loads.update(extension.loads)
        stores.update(extension.stores)
        extension = replace(extension, loads=loads, stores=stores, runs=runs)
    else:
        extension = KernelExtension(loads=loads, stores=stores, runs=runs)
    gm = build_kernel(node, ctx, extension)
    stamp_plan_layouts(gm, result.placement.plan)
    outline_tail_results(gm)
    return gm


def _inline_fused(gm):
    """Inline each fused op (``call_module``) of ``gm``'s graph, at every
    depth; returns the graph's compute nodes then, in order."""
    graph = gm.graph
    while True:
        fused = next((n for n in graph.nodes if n.op == "call_module"), None)
        if fused is None:
            break
        sub = getattr(gm, fused.target)
        placeholders = [n for n in sub.graph.nodes if n.op == "placeholder"]
        env = dict(zip(placeholders, fused.args))
        result = None
        with graph.inserting_before(fused):
            for n in sub.graph.nodes:
                if n.op == "placeholder":
                    continue
                if n.op == "output":
                    result = env[n.args[0]]
                    continue
                if n.op == "call_module":
                    setattr(gm, n.target, getattr(sub, n.target))
                env[n] = graph.node_copy(n, env.__getitem__)
                if hasattr(n, "value"):
                    env[n].value = n.value
        fused.replace_all_uses_with(result)
        graph.erase_node(fused)
    return [n for n in graph.nodes if n.op == "call_function"]


def outline_tail_results(gm):
    """Outline each region (``with_scratch``) of ``gm``, and of every graph
    it holds, in which an op reads a value another op of the region
    computes -- a slice's tail of several results, one made from another,
    or a value two results are made from (a dequantize two adds read) --
    into one op of the region's results, so each result a compute op makes
    reaches only its store (the destination-passing rule bufferization
    checks)."""
    for module in list(gm.modules()):
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in list(module.graph.nodes):
            if node.target is not WITH_SCRATCH:
                continue
            body = getattr(module, node.args[0].target)
            ops = [
                n
                for n in body.graph.nodes
                if n.op in ("call_function", "call_module")
            ]
            output = next(n for n in body.graph.nodes if n.op == "output")
            if not any(user in ops for op in ops for user in op.users):
                continue
            ops = _inline_fused(body)
            returned = [r for r in output.all_input_nodes if r in ops]
            create_and_insert_subgraph(ops, body, results=returned)
            body.graph.lint()
            body.recompile()
