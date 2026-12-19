"""The pass list of a kernel that ends in ``quantize_mx_outlier``.

The op splits an activation into quantized inliers and a CSR of outliers,
and the SpMM unit that consumes the CSR cannot offset column indices, so
the quantize runs once per ``(row block, K slice)``: the grid is the batch
dims, the row blocks and the K slices.  The ops ahead of the quantize -- a
norm, a softmax, pointwise ops -- need the whole row, so they run on the
row block's first K slice into a scratch tile every slice step then windows.
"""

import operator

import torch

from voyager_compiler.codegen.csr import (
    BLOCK_TABLE,
    CSR_DATA_BUFFER,
    CSR_INDICES_BUFFER,
    CSR_INDPTR_BUFFER,
    STREAM_POSITION,
)
from voyager_compiler.codegen.node_info import (
    op_name,
)
from voyager_compiler.codegen.tiling import (
    LINKED_RESULTS_META,
    CannotFuse,
    GridLimits,
    InputSpec,
    ScratchSpec,
    assign_axes,
    kernel_buffers,
    load_moves,
    reduction_rounds,
)
from voyager_compiler.shape_prop import get_arg_value

from ..stages import Pipeline
from .vector import (
    Call,
    Draft,
    Planner,
    Tile,
    Token,
    refuse_unfetchable_reads,
)

_LOCAL_SCALAR = torch.ops.aten._local_scalar_dense.default
_CLONE = torch.ops.aten.clone.default

# The outlier CSR's row pointers and column indices.
_INDEX_DTYPE = torch.int32
# Where ``quantize_mx_outlier``'s ``max_pct`` sits in its schema, which also
# holds its default.
_MAX_PCT_ARG = 9
# The results of ``quantize_mx_outlier``, in order.
DATA, INDICES, INDPTR, SCALE, INLIERS = range(5)


def _buffer(result, name):
    """The buffer named ``name`` of the kernel whose ``TileResult`` is
    ``result``."""
    (spec,) = [s for s in kernel_buffers(result.passes) if s.name == name]
    return spec


def csr_block(producer):
    """``(rows, K slice, entries)`` of one block of an outlier CSR, read off
    its producer's ``TileResult``: the rows and columns of its tile and the
    entries of its data buffer."""
    *_, rows, width = producer.tiling.tile_sizes
    return rows, width, _buffer(producer, CSR_DATA_BUFFER).tile_sizes[-1]


def csr_cut(consumer, rows, reduction):
    """``(row tile, K tile)`` a CSR consumer was tiled at, read off its
    ``TileResult``'s table of block positions, ``(*batch, K slices, row
    blocks)``: a consumer tiled before its producer takes each row tile as
    one block (``MatrixPlanner.csr_geometry``).

    Args:
        consumer: The consumer's ``TileResult``, tiled with no producer
            linked to it.
        rows: The CSR's rows, the consumer's activation's.
        reduction: Its columns, the consumer's reduction.
    """
    *_, slices, row_tiles = _buffer(consumer, BLOCK_TABLE).shape
    return rows // row_tiles, reduction // slices


class OutlierPlanner(Planner):
    """A kernel whose last op is ``quantize_mx_outlier``.

    Attributes:
        quantize: The quantize.
        prefix: The ops ahead of it, in order.
        nnz, pos, table: The keys of the three values the sweep carries:
            each K slice's outlier count, the position in the packed
            stream and each block's position in it.
        data, indices, indptr: The keys of the staging tiles the packed
            CSR is stored from.
    """

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        if load_moves(kernel):
            raise CannotFuse(
                "a data move on an input of an outlier quantize's kernel; "
                "its load is not built",
                not_built=True,
            )
        refuse_unfetchable_reads(kernel, kernel.ops[:-1], config, ())
        ops = kernel.ops
        self.quantize = ops[-1]
        quantize = self.quantize
        activation = quantize.args[0]
        self.shape = kernel.shapes[activation]
        rank = len(self.shape)
        if rank < 2:
            raise NotImplementedError(
                f"{kernel.node.name}: a {rank}-D activation has no rows to "
                "sweep"
            )
        for op in ops[:-1]:
            name = op_name(op)
            if "softmax" in name:
                dim = get_arg_value(op, 1, "dim", -1) % rank
                if dim != rank - 1:
                    # The sweep cuts the rows, which such a softmax needs
                    # whole: the two stay kernels of their own.  A sweep
                    # holding them whole is a case the planner lacks.
                    raise CannotFuse(
                        f"a softmax along dim {dim} ahead of an outlier "
                        "quantize, whose sweep keeps only the last dim whole",
                        not_built=True,
                    )
        # The quantize's activation has the loop space's dims.
        self.axes[activation] = tuple(range(rank))
        assign_axes(kernel, ops, self.axes, self.whole_axes)
        # The walk makes a value again for a reader that tiles it otherwise
        # (``KernelGraph.read_again``): the prefix is read after it, with
        # the copies.
        self.prefix = [op for op in kernel.ops if op is not quantize]
        self.hold_reductions_whole(self.prefix)
        self.results = kernel.values_of(quantize)
        self.nnz, self.pos = Token("nnz"), Token(STREAM_POSITION)
        self.table = Token(BLOCK_TABLE)
        self.data = Token(CSR_DATA_BUFFER)
        self.indices = Token(CSR_INDICES_BUFFER)
        self.indptr = Token(CSR_INDPTR_BUFFER)
        # How the CSR's consumer cuts it, read off the consumer's result op
        # fusion links to the kernel: its row tile and its K tile, the K
        # slice.  A CSR nothing consumes is one slice of the whole of K.
        consumer = kernel.node.meta.get(LINKED_RESULTS_META, {}).get("consumer")
        if consumer is None:
            self.consumer_row_tile = None
            self.slice_width = self.shape[-1]
        else:
            self.consumer_row_tile, self.slice_width = csr_cut(
                consumer, *self.shape[-2:]
            )
        self.normed = activation if self.prefix else None

    def dma_streams(self):
        """``Planner.dma_streams``, with the store of the table of block
        positions, which the builder copies out once the sweep ends.  The
        CSR's three arrays, which it stores from staging tiles, are kernel
        results."""
        return super().dma_streams() + 1

    def grid_limits(self, lanes):
        """The grid: each batch dim one element, the rows in blocks, and K
        in slices of the consumer's K tile (the whole of K, or a width
        set by hand, for a CSR nothing consumes), each a whole number of
        microscaling blocks."""
        node = self.kernel.node
        rank = len(self.shape)
        block = get_arg_value(self.quantize, 3, "block_size")
        slice_width = self.slice_width
        if self.shape[-1] % slice_width or slice_width % block:
            raise ValueError(
                f"{node.name}: K slice {slice_width} must divide "
                f"K={self.shape[-1]} and hold whole microscaling blocks of "
                f"{block}"
            )
        pinned = {dim: 1 for dim in range(rank - 2)}
        pinned[rank - 1] = slice_width
        return GridLimits(self.shape, (1,) * rank, pinned=pinned)

    def tile(self, tiling):
        rank = len(self.shape)
        row_tile = self.consumer_row_tile
        rows = tiling.tile_sizes[-2]
        if row_tile is not None and row_tile % rows:
            raise CannotFuse(
                f"a row block of {rows} does not divide the consumer's row "
                f"tile of {row_tile}, which gathers whole blocks of the CSR "
                "(decided: Voyager README, Outlier GEMMs)"
            )
        return Tile(
            tuple(self.shape),
            tuple(tiling.tile_sizes),
            tuple(range(rank)),
            tuple(tiling.grid),
        )

    def geometry(self, tile):
        """``(rows, slice width, budget, per-call max_pct)`` of a tiling:
        the nonzeros one block may hold is its share of the declared
        stream, and the op is called with the fraction that pads a block
        to exactly that many entries and leaves its outliers past them in
        the inliers.

        Raises:
            CannotFuse: A block has room for no entry, which the CSR store
                is not built for (it stages and stores a block's entries
                in tiles of the budget's size); a larger block may have.
        """
        rows, width = tile.sizes[-2], tile.sizes[-1]
        argument = self.quantize.target._schema.arguments[_MAX_PCT_ARG]
        max_pct = get_arg_value(
            self.quantize, _MAX_PCT_ARG, argument.name, argument.default_value
        )
        budget = int(rows * width * max_pct)
        if budget == 0:
            raise CannotFuse(
                f"a {rows}-row CSR block of a {width}-wide K slice has room "
                f"for no outlier entry at max_pct={max_pct}; the CSR store "
                "stages and stores a block's entries in tiles of that size",
                not_built=True,
            )
        return rows, width, budget, max_pct

    def spec_of_input(self, placeholder, tile):
        spec = self.input_spec(placeholder, tile)
        if not self.prefix:
            return spec
        # The ops ahead of the quantize read whole rows: K is not stepped.
        rank = len(self.shape)
        k_dim = tile.grid_dims[rank - 1]
        shape = self.kernel.shapes[placeholder]
        sizes, index_map = list(spec.tile_sizes), list(spec.index_map)
        for dim, grid_dim in enumerate(spec.index_map):
            if grid_dim == k_dim:
                sizes[dim], index_map[dim] = shape[dim], None
        return InputSpec(
            tuple(sizes),
            tuple(index_map),
            spec.is_broadcast,
            name=spec.name,
            dtype=spec.dtype,
            logical_dtype=spec.logical_dtype,
        )

    def drafts(self, tile):
        kernel, quantize = self.kernel, self.quantize
        rank = len(self.shape)
        batch = rank - 2
        ones = (1,) * batch
        rows, width, budget, max_pct = self.geometry(tile)
        k_dim = tile.grid_dims[rank - 1]
        slices = tile.grid[k_dim]
        blocks = tile.grid[tile.grid_dims[rank - 2]]
        batch_grid = tuple(tile.grid[:batch])

        drafts = []
        if self.prefix:
            # The prefix sees whole rows, on the block's first K slice.
            whole = Tile(
                tile.extents,
                tile.sizes[:-1] + (self.shape[-1],),
                tile.grid_dims[:-1] + (None,),
                tile.grid,
            )
            # The prefix's values hold whole rows, which no K slice steps:
            # they are filled on each block's first round.
            first = reduction_rounds((k_dim,), tile).first if slices > 1 else ()
            self._prefix_tile = whole
            drafts = self.schedule(self.prefix, whole, guards=first)

        # The op is called with the fraction that pads its block to exactly
        # ``budget`` entries.
        fraction = max_pct
        if budget != int(rows * width * max_pct):
            fraction = (budget + 0.5) / (rows * width)
        arguments = list(quantize.args) + [None] * (11 - len(quantize.args))
        arguments[2] = list(get_arg_value(quantize, 2, "axes"))
        arguments[9] = fraction
        offset = Token("offset")
        arguments[10] = offset
        produced = Token("csr")
        steps = [
            Call(_LOCAL_SCALAR, (self.nnz,), {}, offset),
            Call(quantize.target, tuple(arguments), {}, produced, quantize),
        ]
        items = [Token(f"result{i}") for i in range(len(self.results))]
        for index, item in enumerate(items):
            steps.append(
                Call(
                    operator.getitem,
                    (produced, index),
                    {},
                    item,
                    self.results[index],
                )
            )
        draft = Draft(steps=steps, stream=Pipeline())
        draft.stream.take("alone", 0)
        activation = quantize.args[0]
        draft.reads = [activation, self.nnz]
        nnz_window = (
            tuple((dim, 1) for dim in range(batch)) + ((k_dim, 1),),
            ones + (1,),
        )
        draft.windows[self.nnz] = nnz_window
        if self.prefix:
            draft.windows[activation] = (
                (0,) * (rank - 1) + ((k_dim, width),),
                ones + (rows, width),
            )
        draft.writes = [
            (items[DATA], self.data),
            (items[INDICES], self.indices),
            (items[INDPTR], self.indptr),
            (items[SCALE], self.results[SCALE]),
            (items[INLIERS], self.results[INLIERS]),
        ]
        self._row_shapes.update(
            {
                self.data: (ones + (budget,), kernel.dtypes[self.results[0]]),
                self.indices: (ones + (budget,), _INDEX_DTYPE),
                self.indptr: (ones + (rows + 1,), _INDEX_DTYPE),
                self.nnz: (batch_grid + (slices,), _INDEX_DTYPE),
            }
        )
        draft.regions = (
            (
                STREAM_POSITION,
                ScratchSpec(
                    batch_grid + (1,), _INDEX_DTYPE, name=STREAM_POSITION
                ),
            ),
            (
                BLOCK_TABLE,
                ScratchSpec(
                    batch_grid + (slices, blocks),
                    _INDEX_DTYPE,
                    name=BLOCK_TABLE,
                ),
            ),
        )
        # The block's last row pointer is its K slice's count so far, which
        # the slice's next block reads as its offset.  An op's result has one
        # destination, so a pass of its own copies it out of the pointers'
        # tile.
        moved = Token("count")
        count = Draft(
            steps=[Call(_CLONE, (self.indptr,), {}, moved)],
            reads=[self.indptr],
            writes=[(moved, self.nnz)],
            stream=Pipeline(),
        )
        count.windows[self.indptr] = ((0,) * batch + (rows,), ones + (1,))
        count.windows[self.nnz] = nnz_window
        return drafts + [draft, count]

    def fixed_buffers(self, tile):
        """The slices' outlier counts: a scratch buffer the quantize pass
        reads and the pass behind it writes, its K slice's count each
        step."""
        shape, dtype = self._row_shapes[self.nnz]
        return {self.nnz: ScratchSpec(tuple(shape), dtype, name="nnz")}

    def tile_of(self, value, tile):
        if self.prefix and value not in self.results:
            # The prefix's values are whole rows, kept for every K slice.
            return super().tile_of(value, self._prefix_tile)
        return super().tile_of(value, tile)

    def index_map(self, value, tile):
        if self.prefix and value not in self.results:
            # Whole rows: no K slice steps them.
            return super().index_map(value, self._prefix_tile)
        return super().index_map(value, tile)

    def spec_of_output(self, result, tile):
        """The scales and the inliers are stored as tiles; the CSR's three
        arrays have none, the builder storing the packed stream from its
        staging tiles."""
        position = self.kernel.results.index(result)
        if position in (DATA, INDICES, INDPTR):
            return None
        return self.output_spec(result, tile)
