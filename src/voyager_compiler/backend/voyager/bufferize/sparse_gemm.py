"""A GEMM whose activation carries an outlier CSR.

``linear_mx`` / ``matmul_mx`` fuse a dense low-precision matmul with a sparse
high-precision correction, and the engine takes **one** CSR per call covering
exactly the dense tile's rows. The producer, though, emits its CSR per
``(row block, K slice)`` and packs the blocks end to end (see
``quantize_mx_outlier``), so a row tile spanning ``R`` row blocks finds its
correction in ``R`` runs scattered through that stream. The consumer therefore
concatenates them on chip before the call.

That concatenation is a valid CSR without re-indexing anything. Column indices
are already local to ``tk``, so a block's columns lie in ``[0, tk)`` whichever
rows they came from, and stacking blocks that share a ``k`` just extends the
row list. The row pointers need no work either: the producer wrote them in
slice coordinates, so the tile's pointer range is a contiguous window of one
array, and the engine subtracts ``indptr[0]`` itself. Placing block ``j``'s
data at ``p[j*rows] - p[0]`` is exactly what makes those pointers address it.

Everything else is the kernel's pass list on the shared loop: this module
only adds the gather ahead of each step's passes (``_SparseGather``), into
the staging tiles the pass list declares and the matrix op reads.
"""

import math

import torch
from torch._higher_order_ops.while_loop import while_loop

from voyager_compiler.codegen.csr import (
    BLOCK_TABLE,
    GATHERED_DATA,
    GATHERED_INDICES,
    PRODUCER_META,
    gather_step,
)
from voyager_compiler.codegen.node_info import (
    activation_transforms,
    get_anchor_node,
    is_nop,
    weight_transforms,
)
from voyager_compiler.codegen.bufferize import (
    BuildContext,
    KernelExtension,
    MemoryLevel,
    build_kernel,
    get_slot,
)
from voyager_compiler.codegen.bufferize.utils import (
    _tag_loop_extents,
    effect_cond,
    stamp_csr_fill,
    voyager,
)
from voyager_compiler.codegen.tiling import kernel_buffers
from voyager_compiler.shape_prop import set_node_value

from .quantize_mx_outlier import (
    CsrBuffers,
    CsrGeometry,
    as_symint,
    base_table_shape,
    pointer_entry,
    tag_base_table,
)

_SRAM = int(MemoryLevel.SRAM)
# The buffers of the pass list this builder allocates: the gathered values
# and column indices, and the table of block positions.
_OWN_BUFFERS = (GATHERED_DATA, GATHERED_INDICES, BLOCK_TABLE)


class _SparseGather(torch.nn.Module):
    """The shared loop of a sparse GEMM with its CSR gather.

    The loop runs the kernel's pass list.  This module allocates the
    staging tiles the matrix op reads its outliers from and the on-chip
    copy of the producer's block table, from their declared specs, and
    fills the staging tiles ahead of each step's passes (``gather``): a
    block's source address comes from the table, indexed by ``(K slice,
    row block)``.

    Which steps gather and which staging slot each fills are
    ``csr.gather_step``'s: a whole-K sweep gathers a row tile once and
    reads it from its staging slot for the rest of the row tile; any other
    sweep gathers per step.  Each gather fills the next staging slot, so it
    overlaps the SpMM reading the slot before it; the sync pass derives the
    waits.

    Args:
        loop: The ``PipelinedKernel``.
        geom: The CSR's geometry, as this consumer's pass list gives it.
        specs: The pass list's buffers, by name.
        grid: The grid.
        grid_dims: Where the rows and the reduction sit in the grid.
        tile_m: Rows of one row tile.
        operands: The kernel input positions of the raw ``A_data`` and
            ``A_indices`` and the name of the ``A_indptr`` tile.
        gather_slots: Slots of the staging tiles.
    """

    def __init__(
        self, loop, geom, specs, grid, grid_dims, tile_m, operands, gather_slots
    ):
        super().__init__()
        self.loop = loop
        self.geom = geom
        self.specs = specs
        self.grid = grid
        self.grid_m, self.grid_k = grid_dims
        self.tile_m = tile_m
        self.data, self.indices, self.pointers = operands
        self.gather_slots = gather_slots
        self.R = tile_m // geom.rows

    def _gather_rolled(self, idx, tiles, gather):
        """Gather a row tile's ``R`` blocks, in a ``while_loop`` over them.

        Unrolled this would be ``R`` copies of the same block fetch, one
        per row block; the loop spells it once.  The pointer tile's first
        entry, which every block subtracts, is picked before the loop.  A
        trip reads both of its own block's bounds rather than carrying the
        boundary it shares with the next one, so the loop carries nothing
        but its index, at one extra scalar read per block.

        Args:
            idx: The grid coordinate.
            tiles: The step's tiles: a kernel input by its position, a
                buffer by its name.
            gather: The ``(data, indices)`` staging slot the blocks land in.
        """
        g, bufs = self.geom, self._bufs
        nb, ones = g.nb, g.ones
        bidx = [idx[i] for i in range(nb)]
        m_c, k = idx[self.grid_m], idx[self.grid_k]

        p = tiles[self.pointers].reshape(ones + (self.tile_m + 1,))
        lo = as_symint(pointer_entry(p, 0, nb, ones))
        pairs = (
            (tiles[self.data], gather[0]),
            (tiles[self.indices], gather[1]),
        )

        def cond_fn(j):
            return j < self.R

        def body_fn(j):
            entry = voyager.subview(
                bufs.base_table,
                [0] * g.dropped + bidx + [k, m_c * self.R + j],
                (1,) * g.dropped + ones + (1, 1),
                (1,) * (g.dropped + nb + 2),
                [],
            )
            at = as_symint(entry)
            torch._check(at >= 0)
            at_j = as_symint(pointer_entry(p, j * g.rows, nb, ones))
            start = at_j - lo
            torch._check(start >= 0)
            count = (
                as_symint(pointer_entry(p, (j + 1) * g.rows, nb, ones)) - at_j
            )
            torch._check(count >= 0)

            for b, (src, dst) in enumerate(pairs):
                window = voyager.subview(
                    dst,
                    [0] * nb + [start],
                    ones + (g.budget,),
                    (1,) * (nb + 1),
                    [],
                )
                voyager.async_load(
                    src, window, bidx + [at], count=[1] * nb + [count]
                )
            return (j + 1,)

        # An unused ``while_loop`` is pruned, taking the body's copies with
        # it, so the trip count has to be consumed.
        (j_end,) = while_loop(cond_fn, body_fn, (0,))
        torch._check(j_end >= 0)

    def gather(self, idx, tiles):
        """Gather the step's row tile into its staging slot, on the steps
        that gather (``csr.gather_step``), and hand the slot to the step's
        passes under the staging tiles' names."""
        gathers, slot = gather_step(
            idx, self.grid, self.grid_m, self.grid_k, self.gather_slots
        )
        gather = (self._bufs.gather_data, self._bufs.gather_indices)
        if self.gather_slots > 1:
            gather = tuple(get_slot(tile, slot) for tile in gather)
        if gathers is True:
            self._gather_rolled(idx, tiles, gather)
        else:
            effect_cond(
                gathers, lambda: self._gather_rolled(idx, tiles, gather)
            )
        tiles[GATHERED_DATA], tiles[GATHERED_INDICES] = gather

    def forward(self, *inputs):
        """Allocate the buffers this builder owns, in the order the pass
        list declares them, then run the loop."""
        bufs = CsrBuffers()
        g = self.geom
        # Names the producer's table rather than adding one:
        # ``merge_base_tables`` collapses the group onto its alloc.
        bufs.base_table_dram = voyager.alloc(base_table_shape(g), torch.int32)
        data, indices, table = (self.specs[name] for name in _OWN_BUFFERS)
        slots = self.gather_slots if self.gather_slots > 1 else 0
        bufs.gather_data = voyager.alloc(
            data.shape, data.dtype, _SRAM, num_slots=slots
        )
        bufs.gather_indices = voyager.alloc(
            indices.shape, indices.dtype, _SRAM, num_slots=slots
        )
        bufs.base_table = voyager.alloc(table.shape, table.dtype, _SRAM)
        self._bufs = bufs
        # The gather reads the table's scalars to address its copies, so the
        # whole table lands on chip before the loop runs.
        voyager.async_load(
            bufs.base_table_dram,
            bufs.base_table,
            [0] * len(base_table_shape(g)),
        )
        return self.loop(*inputs)


def _producer_result(operand):
    """The producer's result a CSR ``operand`` is read from, through any
    nop view in between."""
    while is_nop(operand) and operand.all_input_nodes:
        operand = operand.all_input_nodes[0]
    return operand


def _retarget_pointer_view(pointers, slices) -> None:
    """Let a CSR's row pointers reach a lower-rank consumer without losing
    their slicing.

    A reshape can sit between producer and consumer — the boundary between a
    decoder layer and ``lm_head`` drops the leading batch dim — and it carries
    no meta of its own. Dropping the batch dim is what the consumer wants;
    flattening the K-slice axis away with it is not, since the pointer array
    holds one array per slice. So the pointer view is retargeted to keep that
    axis.

    Args:
        pointers: The consumer's ``A_indptr`` operand.
        slices: The CSR's K slices.
    """
    if not is_nop(pointers):
        return
    source = _producer_result(pointers)
    value = getattr(pointers, "value", None)
    if (
        value is None
        or value.dtype != torch.int32
        or value.shape[-1] != source.value.shape[-1]
        or value.ndim >= source.value.ndim
    ):
        return
    shape = list(value.shape[:-1]) + [slices, value.shape[-1]]
    pointers.args = (pointers.args[0], shape)
    set_node_value(pointers, source.value.reshape(shape))


def build_sparse_gemm(
    node: torch.fx.Node, ctx: BuildContext
) -> torch.fx.GraphModule:
    """Bufferize a GEMM whose activation carries an outlier CSR, from its
    pass list, adding the gather of each row tile's blocks.

    Args:
        node: The sparse ``linear_mx`` / ``matmul_mx``, bare or merged.
        ctx: The ``BuildContext``.

    Returns:
        The bufferized gm.

    Raises:
        ValueError: The GEMM's pass list cuts the CSR against its blocks:
            its row tile is not a whole number of them.
        NotImplementedError: The CSR is a program input, not a result of
            the program's ``quantize_mx_outlier``.
    """
    anchor = get_anchor_node(node)
    result = node.meta["tile_result"]
    specs = {spec.name: spec for spec in kernel_buffers(result.passes)}
    # The raw CSR arrays are kernel inputs passed whole; the pointer tile
    # is a buffer of the list.
    submodule = node.meta.get("submodule")
    if submodule is not None:
        names = [n for n in submodule.graph.nodes if n.op == "placeholder"]
    else:
        names = list(node.all_input_nodes)
    position = {operand: index for index, operand in enumerate(names)}
    data, indices, pointers_source = (
        weight_transforms(anchor.kwargs[name])[0]
        for name in ("A_data", "A_indices", "A_indptr")
    )
    pointer_name = (
        pointers_source.name
        if submodule is not None
        else f"in{position[pointers_source]}"
    )
    # The row tile, the K tile and their grid dims are the pass list's: the
    # pointer tile holds a row tile's pointers plus one, stepped along K
    # then the rows, and the activation's tile holds one K tile.
    pointer_spec = specs[pointer_name]
    grid_k, grid_m = pointer_spec.index_map[-2:]
    rows = pointer_spec.tile_sizes[-1] - 1
    activation = activation_transforms(anchor.args[0])[0]
    activation_name = (
        activation.name
        if submodule is not None
        else f"in{position[activation]}"
    )
    activation_spec = specs[activation_name]
    tile_k = activation_spec.tile_sizes[activation_spec.index_map.index(grid_k)]
    # The CSR's blocks are the list's too: the table of block positions is
    # ``(*batch, K slices, row blocks)``, and a row tile gathers its blocks'
    # entries into the staging tile.
    *_, slices, row_blocks = specs[BLOCK_TABLE].shape
    pointers = node.all_input_nodes[position[pointers_source]]
    if PRODUCER_META not in _producer_result(pointers).meta:
        raise NotImplementedError(
            f"{node.name}: its outlier CSR is no result of a "
            "quantize_mx_outlier of the program (a program input); the SpMM "
            "unit reads the CSR as the blocks that op stores, and a load of "
            "a CSR of the whole matrix into blocks is not built"
        )
    # A reshape between the producer and this consumer keeps the CSR's
    # slicing.
    _retarget_pointer_view(pointers, slices)
    produced = _producer_result(pointers).value
    M = pointers.value.shape[-1] - 1
    if M % row_blocks or rows % (M // row_blocks):
        raise ValueError(
            f"{node.name}: row tile {rows} is not a whole number of the "
            f"CSR's {row_blocks} row blocks over {M} rows"
        )
    block_rows = M // row_blocks
    gathered = specs[GATHERED_DATA].tile_sizes[-1]
    budget = gathered * block_rows // rows
    # A reshape on the way in may have dropped batch dims the producer had;
    # the consumer indexes only the ones it still sees.
    batch = tuple(pointers.value.shape[:-2])
    geom = CsrGeometry(
        batch=batch,
        M=M,
        K=slices * tile_k,
        rows=block_rows,
        tk=tile_k,
        budget=budget,
        dropped=produced.ndim - pointers.value.ndim,
    )
    holder = []
    slots = result.placement.slots

    def wrapper(loop):
        holder.append(
            _SparseGather(
                loop,
                geom,
                specs,
                loop.grid,
                (grid_m, grid_k),
                rows,
                (position[data], position[indices], pointer_name),
                slots[GATHERED_DATA],
            )
        )
        return holder[0]

    extension = KernelExtension(
        buffers=tuple(specs[name] for name in _OWN_BUFFERS),
        wrapper=wrapper,
        before=lambda idx, tiles: holder[0].gather(idx, tiles),
    )
    gm = build_kernel(node, ctx, extension)
    # The rolled gather nests a second ``while_loop`` inside the step,
    # over the row blocks it concatenates.
    steps = math.prod(holder[0].grid)
    _tag_loop_extents(gm, [[(0, steps, 1)], [(0, holder[0].R, 1)]])
    tag_base_table(
        gm,
        _producer_result(pointers).meta[PRODUCER_META],
        base_table_shape(geom),
    )
    # A gather moves a block's own count, at the occupancy the calibrated
    # outlier rate gives the block's budget.
    stamp_csr_fill(gm, geom.fill(anchor.meta["outlier_rate"]))
    return gm
