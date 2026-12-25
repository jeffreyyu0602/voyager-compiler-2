"""Trainium's runtime and fit model, ``TrainiumModel``.

What grouping and the shared tile search ask about one NeuronCore, answered
from its ``TrainiumConfig``.  A tile lives in SBUF with its rows on the
partitions and its last dim free.  ``TrainiumModel.select_instructions`` gives a
kernel its pass list (``plan/``), ``can_fuse`` says whether two kernels may
share one, and why not, and ``prepare`` hands the kernel to its op class,
whose fit places the buffers the list names and whose cost prices the ops
its passes hold the way the builders and the writer run them:
``TrainiumGemm`` and ``TrainiumGemv`` (``cost/gemm.py``),
``TrainiumAttention`` (``cost/attention.py``), ``TrainiumVector`` and
``TrainiumPool`` (``cost/vector.py``).  The model prices what they share:

- one VectorE or ScalarE instruction, an op's passes over a tile, a
  transpose on TensorE through PSUM and a ``quantize_mx``, which
  transposes its tile on TensorE 128 columns at a time before quantizing
  each chunk;
- a DMA, which moves a tile in as few ``dma_copy`` instructions as access
  patterns walk (``_dma_count``), a load of ``STREAM_BYTES`` or more in one
  per piece of its 128-row blocks (``stream_blocks``): each copy the longer
  of its issue and its rows' bytes, packet overhead included, at the core's
  DMA bandwidth -- half of it for a copy within half the partitions --
  plus the rings' time between copies; a store issues from ScalarE's queue;
  a vector op's tile lies as the writer lays it out
  (``TrainiumVector``);
- an MX (microscaling) tile, stored contraction-major: 4 consecutive
  contraction elements per 32-bit word, a 512-element chunk per 128
  partitions, chunks side by side on the free dim, and one E8M0 scale byte
  per 32 elements in a tile of the same layout, filled only on each
  quadrant's first 4 partitions;
- a sweep: the engines run concurrently, so a step costs its busiest
  engine, and its slots' refills overlap the compute around it, each with
  its first copy's issue to spare (``sweep_ns``); a kernel's first loads
  overlap the kernel before it unless they are exposed
  (``cost.gemm.first_load_exposed``); a GEMV's one-row tiles move beside its
  weight stream, and its last step's compute runs behind the last piece
  of its weight tile (``TrainiumGemv.cost``).

Times are nanoseconds here and TensorE cycles to the search.
"""

import math
from dataclasses import replace
from collections import Counter

import torch

from voyager_compiler.codegen.node_info import (
    inverse_permutation,
    is_data_move,
    is_fully_connected,
    is_pooling,
    is_view,
    op_name,
    reads_kmajor,
    swaps_last_two_dims,
)
from voyager_compiler.codegen.tiling import (
    AttentionSpace,
    CannotFuse,
    Cost,
    GridSpace,
    Loop,
    MatrixSpace,
    RuntimeModel,
    Tiler,
    load_moves_through_cats,
    pick,
    read_kernel,
    search_tiling,
    split_at_cat,
    step_classes,
    store_moves,
    window_of,
)
from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import get_arg_value, set_node_value

from .cost import (
    TrainiumAttention,
    TrainiumBlockGemm,
    TrainiumBlockGemv,
    TrainiumGather,
    TrainiumGemm,
    TrainiumGemv,
    TrainiumPool,
    TrainiumVector,
)
from .cost.host import contiguous_run, host_copy_moves, move_ns
from .hardware import (
    HOISTED_SBUF,
    MX_PACK,
    QUADRANT,
    QUADRANT_SCALES,
    STAGED_TRANSPOSES,
    extents,
    half_bank_blocks,
    hbm_rows,
    held_bits,
    is_depthwise,
    moved_tile,
    rows_cols,
    run_pieces,
    sbuf_bytes,
    BLOCK_ADDS,
    spec_bits,
    sums_blocks,
    taken_tensors,
    transfer_bytes,
)
from .ops import BLOCK_GEMM, SDPA_KMAJOR
from .plan import (
    TrainiumBlockGemmPlanner,
    TrainiumConvPlanner,
    TrainiumGatherPlanner,
    TrainiumMatrixPlanner,
    TrainiumPoolPlanner,
    TrainiumVectorPlanner,
)
from .plan.gemm import narrow_to_windows
from .hardware import GATHERS

MAX_POOL2D = torch.ops.aten.max_pool2d.default
PERMUTE = torch.ops.aten.permute.default
TO_COPY = torch.ops.aten._to_copy.default
# The names of a 2-D adaptive average pool's ops.
ADAPTIVE_AVG_POOLS = ("adaptive_avg_pool2d", "_adaptive_avg_pool2d")
QUANTIZE_MX_OUTLIER = torch.ops.quantized_ops.quantize_mx_outlier.default
# The ops that write into a buffer the model keeps: a cache store.
_COPY_OPS = frozenset({"index_put", "copy"})
# Nanoseconds per second: a host move's time is recorded in seconds.
NS_PER_S = 1e9


def _lowered_pool(pool, shapes):
    """Whether Trainium lowers pool ``pool`` (``TrainiumPoolPlanner``): an
    NCHW 2-D max pool, rounding its output size down, or an average pool
    of each whole feature map (``adaptive_avg_pool2d`` to 1 x 1).
    ``shapes`` gives each value's shape."""
    if pool.target is MAX_POOL2D:
        return not get_arg_value(pool, 5, "ceil_mode", False)
    if op_name(pool) in ADAPTIVE_AVG_POOLS:
        return tuple(shapes[pool][-2:]) == (1, 1)
    return False


def _transposed_behind(kernel, cat):
    """Whether ``cat``, through moves and views each read by the next alone,
    is read by a permute moving its operand's last dim: a load doing that
    permute on a piece lands single elements, or each piece is transposed
    on TensorE on its own, so the cat is joined first and its tile
    transposed once."""
    node = cat
    while True:
        readers = kernel.readers(node)
        if len(readers) != 1:
            return False
        node = readers[0]
        if not (is_data_move(node) or is_view(node)):
            return False
        if node.target is PERMUTE and is_data_move(node):
            order = list(node.args[1])
            if order[-1] % len(order) != len(order) - 1:
                return True


def _cast_before_transpose(kernel, transpose):
    """Move ``transpose``, a swap of an integer tile's last two dims, behind
    its readers, each an elementwise op or a cast of it alone (its other
    operands constants) that computes floats -- the cast of a GEMM's
    prologue -- so that they compute on the tile as stored and TensorE,
    which takes no integers, transposes their floats.  ``kernel`` is
    rewritten in place.

    Raises:
        CannotFuse: A reader is no such op, or a kernel result: not built.
    """
    graph = kernel.graph
    source, order = transpose.args
    readers = list(transpose.users)
    for reader in readers:
        if (
            reader in kernel.results
            or not (is_elementwise_op(reader) or reader.target is TO_COPY)
            or reader.all_input_nodes != [transpose]
            or not kernel.dtypes[reader].is_floating_point
        ):
            raise CannotFuse(
                f"{transpose.name} transposes a tile of "
                f"{kernel.dtypes[source]} on TensorE, which takes "
                "floating-point tiles only",
                not_built=True,
            )
    for reader in readers:
        reader.replace_input_with(transpose, source)
        value = reader.value
        set_node_value(reader, value.transpose(-2, -1).contiguous())
        kernel.shapes[reader] = tuple(reader.value.shape)
        with graph.inserting_after(reader):
            moved = graph.call_function(transpose.target, (reader, order))
        set_node_value(moved, value)
        kernel.shapes[moved] = tuple(value.shape)
        kernel.dtypes[moved] = value.dtype
        kernel.logical[moved] = kernel.logical.get(reader)
        reader.replace_all_uses_with(
            moved, delete_user_cb=lambda u: u is not moved
        )
    for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
        facts.pop(transpose, None)
    graph.erase_node(transpose)


def _kernel_ops(node):
    """The ops kernel ``node`` holds: a merged group's, or the bare op."""
    submodule = node.meta.get("submodule")
    if submodule is None:
        return [node]
    return [n for n in submodule.graph.nodes if n.op == "call_function"]


# A load of at least ``STREAM_BYTES`` moves in pieces of whole 128-row
# blocks: each piece the fewest blocks that hold ``PIECE_BYTES``, the last
# one the blocks left over, so an op reading a block waits for its piece
# alone; a shorter load lasts about a transfer's fixed latency.
STREAM_BYTES = 1 << 20
PIECE_BYTES = 256 << 10


def stream_blocks(blocks, block_bytes):
    """The 128-row blocks, ``block_bytes`` each, that one ``dma_copy`` of a
    load of ``blocks`` moves: all of them, or for a load of
    ``STREAM_BYTES`` or more the fewest that hold ``PIECE_BYTES``."""
    if blocks * block_bytes >= STREAM_BYTES:
        return math.ceil(PIECE_BYTES / block_bytes)
    return blocks


def _dma_count(tile, full):
    """``dma_copy`` instructions the writer moves a ``tile`` of a tensor
    ``full`` in (``KernelWriter._move``): one per element of the outer
    runs of rows when its rows are several runs one stride walks no
    further (``hbm_rows``), each run of rows in its pieces from the tile's
    first row (``run_pieces``)."""
    full = (1,) * (len(tile) - len(full)) + tuple(full)[-len(tile) :]
    runs = hbm_rows(full, tile)
    if not runs:
        return 1
    *outer, (rows, _) = runs
    return math.prod(count for count, _ in outer) * len(run_pieces(0, rows))


class TrainiumModel(RuntimeModel):
    """One NeuronCore: TensorE, VectorE and ScalarE beside SBUF and PSUM,
    and DMA to HBM.

    NKI places SBUF and PSUM buffers itself, so a tiling that fits takes a
    ``TrainiumPlacement`` of the buffers its kernel computes in, at no
    address.

    Attributes:
        matrix_space: How a GEMM is mapped: a 128 x 128 array, SBUF as one
            byte pool and HBM.  L1 holds no tile of its own -- the GEMM
            builder cuts each step into instructions itself -- so its
            blockings are pinned to 1 and the search maps the PE partition,
            the SBUF tile and the HBM grid.  The reduction stays innermost at
            L3, where the builders accumulate it.
        grid_space: How a vector op or a matrix-vector GEMM is cut: lanes of
            1, since a tile's rows go on the partitions and its last dim is
            free, and every tiling that fits is priced.
        attention_space: How a flash attention is cut: query and key tiles
            in whole partitions, the head unpadded, since it lies on the
            partitions QKᵀ contracts over or is P·V's moving free dim.

    Every search and every merge takes, among the tilings within the
    runtime tolerance of the fastest, the one moving the fewest DRAM bytes
    (``bytes_break_ties``, the shared default): each op model counts the
    bytes its kernel's DMAs move.
    """

    # A DMA lands a tile from any access pattern of HBM, so a load does a
    # kernel input's slices, permutes and pads, and a store writes its tile
    # through the permutes behind it (``KernelWriter._dma``), each priced by
    # the copies its access pattern takes (``dma_ns``).
    moving_loads = True
    moving_stores = True
    # The GEMM builder evicts a result read broadcast along a new dim
    # (``bufferize.gemm.SliceTail``, ``hardware.split_layouts``).
    broadcast_epilogues = True

    def __init__(self, config):
        super().__init__(config)
        self.matrix_space = MatrixSpace(
            array=config.pe_array_size,
            l1_capacity=None,
            pinned_orders=((Loop.OC, 0, 0), (Loop.IC, 0, 1), (Loop.IC, 3, 0)),
        )
        self.grid_space = GridSpace(lanes=1, ranked=True)
        # The attention kernel holds the head as it is and never reads the
        # padded head (``AttentionTiling.head_pad``): only the products the
        # shared search maps take it, and a product maps only when the
        # partitions divide its head.
        self.attention_space = AttentionSpace(
            unit=config.partitions, head_multiple=config.partitions
        )

    def prepare(self, node):
        """Kernel ``node``'s model, around its pass list
        (``select_instructions``): a ``TrainiumGemm`` for a kernel around a
        matmul, a ``TrainiumGemv`` for one around a matrix-vector matmul,
        which the grid search tiles, a ``TrainiumPool`` for one a pool
        opens and a ``TrainiumVector`` for a kernel of vector ops.  A
        kernel of vector ops whose cat may move to its results or be joined
        on chip takes the form whose best tiling is the cheaper
        (``_cheaper_form``).

        Raises:
            NotImplementedError: ``node`` holds a pool that does not lower
                to Trainium (``select_instructions``).
        """
        op = self._model_of(node, self.select_instructions(node))
        if not isinstance(op, TrainiumVector) or not getattr(
            op.make_passes, "split_cat", False
        ):
            return op
        try:
            joined = self.select_instructions(node, split=False)
        except CannotFuse:
            return op
        if not isinstance(joined, TrainiumVectorPlanner):
            return op
        return self._cheaper_form(node, op, TrainiumVector(node, joined, self))

    def _cheaper_form(self, node, split, joined):
        """Which of kernel ``node``'s models, its cat moved to its results
        (``split``) or joined on chip (``joined``), has the cheaper best
        tiling (``pick``): the split one on a tie, or when the joined one
        fits none."""
        tiler = Tiler(self, self.runtime_tolerance)
        results = []
        for op in (split, joined):
            try:
                result = search_tiling(node, tiler, op)
            except CannotFuse:
                result = None
            if result is not None:
                results.append((result, op))
        if not results:
            return split
        best = pick([result for result, _ in results], tiler.runtime_tolerance)
        return next(op for result, op in results if result is best)

    def _model_of(self, node, planner):
        """Kernel ``node``'s model around ``planner`` (``prepare``)."""
        if isinstance(planner, TrainiumGatherPlanner):
            return TrainiumGather(node, planner, self)
        if isinstance(planner, TrainiumBlockGemmPlanner):
            if is_fully_connected(planner.anchor):
                return TrainiumBlockGemv(node, planner, self)
            return TrainiumBlockGemm(node, planner, self)
        if isinstance(planner, TrainiumPoolPlanner):
            return TrainiumPool(node, planner, self)
        if not isinstance(planner, TrainiumMatrixPlanner):
            return TrainiumVector(node, planner, self)
        if is_fully_connected(planner.anchor):
            return TrainiumGemv(node, planner, self)
        return TrainiumGemm(node, planner, self)

    def select_instructions(self, node, split=True):
        """Kernel ``node``'s planner, by what produces its values: a
        dense conv's (``TrainiumConvPlanner``), a matmul's
        (``TrainiumMatrixPlanner``), a pool's (``TrainiumPoolPlanner``),
        else a vector kernel's (``TrainiumVectorPlanner``), a depthwise
        conv's among them.  Its cat moves to its results (``split_at_cat``)
        when it can, unless not ``split``; the planner says whether it did
        (``split_cat``).

        Raises:
            NotImplementedError: ``node`` holds a pool other than an NCHW
                max pool or a global average pool, or an outlier CSR (a
                ``quantize_mx_outlier`` or a GEMM reading one), which do
                not lower to Trainium.
            CannotFuse: ``node`` holds a ``cat`` that does not move to
                its results (``split_at_cat``), a ``slice`` no load or pass
                of its planner takes (``taken_slices``), or a view moving
                elements across the partitions
                (``refuse_views_across_partitions``): a merge the compiler
                does not build; or a transpose of an integer tile read
                otherwise than cast to floats (``_cast_before_transpose``).
        """
        kernel = read_kernel(node)
        ops = kernel.ops
        split_cat = False
        if any(op.target in GATHERS for op in ops):
            return TrainiumGatherPlanner(kernel, self.config)
        if any(op.target is BLOCK_GEMM for op in ops):
            return TrainiumBlockGemmPlanner(kernel, self.config)
        if any(op_name(op) == "cat" for op in ops):
            # The cat moves to the kernel's results: each piece is computed
            # on its operands' pieces, each loaded from its run of its
            # input with the moves behind the cat, and stored to its run of
            # the result (``split_at_cat``).  A cat a transpose reads keeps
            # the moves behind it (``_transposed_behind``).
            cats = [op for op in ops if op_name(op) == "cat"]
            if not any(_transposed_behind(kernel, cat) for cat in cats):
                kernel = load_moves_through_cats(kernel)
            moved = split_at_cat(kernel) if split else None
            split_cat = moved is not None
            kernel = moved or kernel
            ops = kernel.ops
        arguments = (kernel, self.config)
        # A cat no split moved is joined on chip by a kernel of vector ops
        # or ahead of a matmul (``TrainiumPlanner._join_on_chip``); a conv
        # or pool kernel leaves it to the host.
        joined = any(op_name(op) == "cat" for op in ops)
        # The store DMA writes a tile through the permutes that keep its
        # last dim (``stores_permutation``); any other stays a pass op.
        store_moves(kernel, self.stores_permutation)
        for op in ops:
            if is_pooling(op) and not _lowered_pool(op, kernel.shapes):
                raise NotImplementedError(f"{op}: not lowered on Trainium")
            # Voyager's SpMM builders read and write an outlier CSR;
            # Trainium has none.
            if (
                op.target is QUANTIZE_MX_OUTLIER
                or op.kwargs.get("A_indptr") is not None
            ):
                raise NotImplementedError(
                    f"{op}: an outlier CSR is not lowered on Trainium"
                )
        if any(is_gemm_op(op) for op in ops):
            kernel = narrow_to_windows(kernel)
            ops = kernel.ops
        dense = [op for op in ops if is_gemm_op(op) and not is_depthwise(op)]
        conv = any(is_conv2d(op) for op in dense)
        if joined and (conv or is_pooling(ops[0])):
            raise CannotFuse(
                "a cat joined on chip in a conv or pool kernel",
                not_built=True,
            )
        if conv:
            planner_class = TrainiumConvPlanner
        elif dense:
            planner_class = TrainiumMatrixPlanner
        elif is_pooling(ops[0]):
            planner_class = TrainiumPoolPlanner
        else:
            planner_class = TrainiumVectorPlanner
        planner = planner_class(*arguments)
        # TensorE transposes, as it multiplies, floating-point tiles only:
        # an integer tile no load moves is cast before it is transposed.
        loaded = {n for move in planner.load_moves.values() for n in move.nodes}
        integer_transposes = [
            op
            for op in kernel.ops
            if swaps_last_two_dims(op)
            and op not in loaded
            and kernel.logical.get(op.args[0]) is None
            and not kernel.dtypes[op.args[0]].is_floating_point
        ]
        if integer_transposes:
            for op in integer_transposes:
                _cast_before_transpose(kernel, op)
            planner = planner_class(*arguments)
        # A slice no load or pass of the planner's takes would be an op of a
        # pass, which no instruction computes.
        taken = planner.taken_slices
        if any(op_name(op) == "slice" and op not in taken for op in kernel.ops):
            raise CannotFuse(
                "a slice no load of the kernel takes", not_built=True
            )
        planner.split_cat = split_cat
        return planner

    def stores_permutation(self, permutation):
        """Whether the store DMA writes a tile through ``permutation``: when
        it keeps the last dim last, each row of the tile a run of the
        result.  One moving the last dim would store single elements; it
        stays a pass op, a swap of the last two dims a TensorE transpose
        (``moves_elements``)."""
        return permutation[-1] == len(permutation) - 1

    def interleave_block(self):
        """The partitions, ``config.partitions`` (128): a stacked linear's
        parts interleave in blocks of 128 features.  A result with its
        features on the free axis holds a block of each part side by side
        in each PSUM bank, which the eviction reads apart with a stepped
        access pattern; one stored transposed (``"kx"``, its features on
        the partitions) holds each part's block as one run of the
        partitions, the two runs of a pair in one PSUM tile
        (``bufferize.gemm.GemmSteps``), so the ops riding the eviction read
        both on the same partitions."""
        return self.config.partitions

    def host_copy_cost(self, node, kernel_result):
        """What host op ``node`` costs as the host program's moves are
        priced in ``predicted.json`` (``cost.host``, ``host_copy_moves``):
        their time at TensorE's clock, and the bytes they move.
        ``kernel_result`` is not read: every piece of a cat is copied, a
        kernel's too."""
        moves = host_copy_moves(self, node)
        seconds = sum(move["s"] for move in moves)
        return Cost(
            seconds * NS_PER_S * self.config.frequency,
            sum(move["bytes"] for move in moves),
        )

    def can_fuse(self, producer, consumer):
        """May two kernels share a group on one NeuronCore, and if not,
        why?

        A flash attention and a copy into a cache share with nothing, as
        the fusion design decides, and nothing joins a max pool, whose
        tile holds one output row to a partition (the backend's README,
        "A 2-D max pool").  Any other pair may share: a chain of
        instructions writes each intermediate to SBUF, and the ops behind a
        matmul ride its result out of PSUM.

        Returns:
            ``(True, "")`` when the pair may share a group, else
            ``(False, reason)``.
        """
        ops = _kernel_ops(producer) + _kernel_ops(consumer)
        if any(op.target is SDPA_KMAJOR for op in ops):
            return False, (
                "a flash attention joins no group; it is tiled on its own "
                "(decided: fusion README, Special rules, Attention)"
            )
        if any(is_pooling(op) for op in ops):
            return False, (
                "a max pool joins no group: its tile holds one output row "
                "to a partition (Trainium README, a 2-D max pool)"
            )
        if any(op.target in GATHERS or op.target is BLOCK_GEMM for op in ops):
            return False, (
                "a gather or a block_gemm joins no group: it moves rows by "
                "positions read at run time (Trainium README, Index ops)"
            )
        if any(
            op.target in BLOCK_ADDS and sums_blocks(op, len(op.args[0].shape))
            for op in ops
        ):
            return False, (
                "a sum over a second-last dim joins no group: it reads its "
                "operand loaded with that dim on the free axis"
            )
        if any(op_name(op) in _COPY_OPS for op in ops):
            return False, (
                "a copy into a cache joins no group; it computes nothing "
                "(decided: fusion README, Special rules, Cache writes)"
            )
        return True, ""

    def prepare_attention(self, node, acc_dtype, bool_mask, read_extents):
        """A ``TrainiumAttention`` for the flash-attention ``node``.

        The query, key and value loads do the data moves fusion gives
        them (``attention_loads``), each priced by the runs it moves
        (``TrainiumAttention``); ``read_extents`` is the interface's: a
        padded load is priced as a whole one.

        Raises:
            NotImplementedError: ``node`` is not K-major (``sdpa_kmajor``):
                a row-major or MX attention does not lower to Trainium.
        """
        if not reads_kmajor(node):
            raise NotImplementedError(f"{node}: not lowered on Trainium")
        return TrainiumAttention(node, self, acc_dtype, bool_mask)

    def engine_ns(self, engine, elements, bits):
        """One instruction on ``engine`` over ``elements`` per partition, its
        widest operand ``bits`` wide."""
        config = self.config
        if engine == "scalar":
            rate, ghz = config.scalar_elements, config.scalar_ghz
            fixed = config.scalar_overhead_ns
        else:
            rate = (
                config.vector_elements_16
                if bits <= 16
                else config.vector_elements_32
            )
            ghz, fixed = config.vector_ghz, config.vector_overhead_ns
        return math.ceil(elements / rate) / ghz + fixed

    def dma_ns(self, rows, cols, bits, count=1, load=False):
        """A ``rows x cols`` tile of ``bits``-wide elements moved in
        ``count`` ``dma_copy`` instructions; a ``load`` moved in one is cut
        into one per piece of its 128-row blocks (``stream_blocks``).  The
        rings move a copy's rows while the next copy issues, so each copy
        takes the longer of its issue and its rows' bytes, packet overhead
        included, at the core's DMA bandwidth -- half of it for a copy on
        ``dma_half_rate_partitions`` partitions or fewer -- plus the rings'
        time between copies: ``dma_copy_ns``, and ``dma_copy_idle_ns`` for a
        copy no longer than its issue, falling off in proportion as it is
        longer."""
        config = self.config
        row_bytes = math.ceil(cols * bits / 8)
        parts = min(rows, config.partitions)
        if load and count == 1:
            blocks = math.ceil(rows / parts)
            count = math.ceil(blocks / stream_blocks(blocks, parts * row_bytes))
        bandwidth = config.dram_bandwidth
        if parts <= config.dma_half_rate_partitions:
            bandwidth /= 2
        moved = rows * (row_bytes + config.dma_row_overhead_bytes)
        issue = config.dma_issue_ns
        copy = moved / bandwidth / count
        idle = config.dma_copy_idle_ns * min(1.0, issue / copy)
        return count * max(issue, copy + config.dma_copy_ns + idle)

    def store_issue_ns(self, stores, steps):
        """ScalarE's time per step issuing ``stores`` output stores over a
        sweep of ``steps`` steps: the step compile issues a store's
        ``dma_copy`` from ScalarE's queue, ``dma_store_issue_ns`` each,
        while a load's issue takes a queue of its own (``dma_ns``).  The
        last store's issue is the sweep's end (``sweep_ns``)."""
        return self.config.dma_store_issue_ns * (stores - 1) / steps

    def _mx_layout(self, depth, other):
        """``(partitions, words)`` of an MX tile contracting ``depth`` beside
        ``other`` elements: a word per 4 contraction elements, the first 512
        on the partitions and every further chunk of 512 beside them."""
        p = self.config.partitions
        chunks = math.ceil(depth / (p * MX_PACK))
        return min(p, math.ceil(depth / MX_PACK)), chunks * other

    def mx_sbuf(self, depth, other, scales):
        """SBUF bytes of an MX codes tile, or of its ``scales``: one byte per
        word's place, though only each quadrant's first 4 partitions hold
        one."""
        partitions, words = self._mx_layout(depth, other)
        bits = 8 if scales else 32
        return sbuf_bytes(partitions, words, bits, self.config.partitions)

    def buffer_sbuf(self, spec, mx, parts=1, spread=False):
        """SBUF bytes of one slot of the buffer ``spec`` of a pass list:
        its rows on the partitions -- cut evenly across ``parts`` of them
        when ``spread`` (``TrainiumVectorPlanner.row_parts``) -- or the MX
        layout ``mx`` (``mx_tiles``) gives it."""
        if spec.name in mx:
            depth, other, scales, _ = mx[spec.name]
            return self.mx_sbuf(depth, other, scales)
        rows, cols = rows_cols(spec.tile_sizes)
        if spread:
            rows, cols = parts, rows * cols // parts
        return sbuf_bytes(rows, cols, spec_bits(spec), self.config.partitions)

    def buffer_transfer(
        self, spec, full, mx, load, copies=1, spread=None, grid=None
    ):
        """One transfer of the tile of buffer ``spec`` of a pass list, a
        ``load`` or a store, as the writer moves it: ``(rows, cols, bits,
        count)`` per run of ``count`` ``dma_copy`` instructions moving
        ``rows`` rows of ``cols`` ``bits``-wide elements, which
        ``transfer_ns`` prices and ``hardware.transfer_bytes`` counts.

        An MX tile moves its codes in one ``dma_copy`` and its scales in
        one per quadrant.  A load moves a tile as stored, before it lands
        transposed, a padded load its in-bounds block (``moved_tile``).  A
        tile cut evenly across ``spread`` partitions moves in one
        ``dma_copy``; a load copied onto ``copies`` partitions, more than
        its rows (``hardware.copied_tiles``), reads its one row onto each in
        one ``dma_copy``, or its several rows in one per copy, row ``p %
        rows`` onto partition ``p`` (the writer's ``Replicated`` layout);
        any other moves in its ``dma_copy`` instructions (``_dma_count``).

        Args:
            spec: The buffer's spec.
            full: The shape of the tensor the tile is cut from.
            mx: The kernel's MX tiles (``mx_tiles``).
            load: The transfer is a load.
            copies: The partitions a load's copies fill.
            spread: The partitions the tile is cut across; ``None`` for a
                tile in rows.
            grid: The sweep's grid, which places a padded load's blocks.
        """
        if spec.name in mx:
            depth, other, scales, _ = mx[spec.name]
            partitions, words = self._mx_layout(depth, other)
            if not scales:
                return [(partitions, words, 32, 1)]
            quadrants = math.ceil(partitions / QUADRANT)
            return [(QUADRANT_SCALES, words, 8, 1)] * quadrants
        tile = moved_tile(spec, grid if load else None, full)
        order = getattr(spec, "permutation", None)
        if order is not None:
            # The tile as stored: dim ``d`` of the input is tile dim
            # ``inverse[d]``.
            tile = tuple(tile[i] for i in inverse_permutation(order))
        rows, cols = rows_cols(tile)
        bits = spec_bits(spec)
        if spread is not None:
            return [(spread, rows * cols // spread, bits, 1)]
        if load and rows < copies:
            if rows == 1:
                return [(copies, cols, bits, 1)]
            return [
                (min(rows, copies - start), cols, bits, 1)
                for start in range(0, copies, rows)
            ]
        count = _dma_count(tile, full)
        return [(rows, cols, bits, count)]

    def channel_transfer(self, spec, lead, full=None, grid=None):
        """``buffer_transfer`` of the tile of buffer ``spec`` that lies with
        its first ``lead`` dims on the partitions (``layouts.Split``): one
        ``dma_copy`` of its whole runs of 128 rows and one of the rows after
        them, as the writer moves it; a padded load, given its tensor's
        shape ``full`` and the sweep's ``grid``, its in-bounds blocks
        (``moved_tile``)."""
        tile = moved_tile(spec, grid, full, lead)
        rows, cols = math.prod(tile[:lead]), math.prod(tile[lead:])
        return [(rows, cols, spec_bits(spec), len(run_pieces(0, rows)))]

    def with_taken_copies(self, cost, node):
        """``cost`` of kernel ``node`` with the copies of the tensors it
        stores into without making them (``taken_tensors``): a window the
        kernel returns alone, the program's copy of it into the tensor,
        priced as the host program's moves are (``move_ns``); any other
        tensor, moved whole at the kernel's start in one HBM-to-HBM
        ``dma_copy`` of one row, and the result copied back whole by the
        program (``HostMoves.written_back``).  Each copy's bytes are read
        and written."""
        ns = moved = 0
        for value, window in taken_tensors(node):
            bits = held_bits(value.dtype)
            if window is not None:
                run = contiguous_run(window)
                ns += move_ns(self, window.numel(), bits, run)[1]
                moved += 2 * math.ceil(window.numel() * bits / 8)
                continue
            copy = [(1, value.numel(), bits, 1)]
            ns += self.transfer_ns(copy, False)
            ns += move_ns(self, value.numel(), bits, value.numel())[1]
            moved += 4 * transfer_bytes(copy)
        if not ns:
            return cost
        return replace(
            cost,
            latency=cost.latency + ns * self.config.frequency,
            dram_bytes=cost.dram_bytes + moved,
        )

    def transfer_ns(self, transfer, load):
        """The time of one transfer of a tile, a ``load`` or a store:
        ``transfer`` (``buffer_transfer``), each run's ``dma_ns``."""
        return sum(
            self.dma_ns(rows, cols, bits, count, load)
            for rows, cols, bits, count in transfer
        )

    def quantize_mx_busy(self, rows, cols):
        """Each engine's busy time quantizing a ``rows x cols`` tile, rows on
        the partitions, to MX along its columns: per 128 rows and 512
        columns, TensorE transposes every 4th column into PSUM 4 times,
        VectorE copies each out into a staging tile and runs one
        ``quantize_mx`` over it."""
        config = self.config
        overhead = config.tensor_overhead_cycles
        chunks = math.ceil(cols / (config.partitions * MX_PACK))
        busy = Counter()
        for r in extents(rows, config.partitions):
            transposes = MX_PACK * chunks
            busy["tensor"] += transposes * (r + overhead) / config.frequency
            busy["vector"] += transposes * self.engine_ns("vector", r, 16)
            busy["vector"] += chunks * self.engine_ns("vector", MX_PACK * r, 16)
        return busy

    def transpose_busy(self, kernel_pass):
        """Each engine's busy time on one step of ``kernel_pass`` when
        TensorE transposes a tile's last two dims in it (its scratch holds
        ``STAGED_TRANSPOSES``, ``bufferize.gemm.transpose_through``), else
        none: per element of the tile's leading dims and 128 of its
        columns, a transpose per 128 of its rows, at
        ``fp32_transpose_rate`` for 32-bit elements, then a VectorE copy
        out of PSUM per half a bank of them (``half_bank_blocks``) into
        each element of the result's leading dims holding it
        (``transposes_busy``)."""
        if STAGED_TRANSPOSES not in dict(kernel_pass.scratch):
            return Counter()
        config = self.config
        (source,) = kernel_pass.in_specs
        # The destination may be a window of a buffer (a joined cat's).
        buffer, window = window_of(kernel_pass.out_specs[0])
        destination = window.sizes if window else buffer.tile_sizes
        bits = spec_bits(source)
        lead = source.tile_sizes[:-2]
        # A matrix the pass reads through views repeating it (a key head
        # for several query heads) is transposed once and copied out to
        # each (``bufferize.gemm.leading_copies``).
        held = math.prod(destination[:-2]) / max(1, math.prod(lead))
        width = half_bank_blocks(config, bits) * config.partitions
        return self.transposes_busy(source.tile_sizes, bits, width, held)

    def transposes_busy(self, sizes, bits, width, held=1.0):
        """Each engine's busy time transposing the last two dims of a tile
        of ``sizes`` on TensorE through PSUM
        (``bufferize.gemm.transpose_through``): per element of its leading
        dims and 128 of its columns, a transpose per 128 of its rows, at
        ``fp32_transpose_rate`` for 32-bit elements, then a VectorE copy out
        of PSUM per ``width`` of its rows into each of ``held`` destinations.
        """
        config = self.config
        *lead, rows, cols = sizes
        runs = math.prod(lead) * math.ceil(cols / config.partitions)
        rate = config.fp32_transpose_rate if bits > 16 else 1
        tensor = sum(
            r / rate + config.tensor_overhead_cycles
            for r in extents(rows, config.partitions)
        )
        copies = sum(
            self.engine_ns("vector", r, bits) for r in extents(rows, width)
        )
        return Counter(
            {
                "tensor": runs * tensor / config.frequency,
                "vector": runs * held * copies,
            }
        )

    def passes_busy(self, passes, rows, cols):
        """Each engine's busy time making ``passes`` -- ``(engine, share,
        bits)`` -- over a ``rows x cols`` tile, 128 rows per instruction."""
        row_chunks = math.ceil(rows / self.config.partitions)
        busy = Counter()
        for engine, share, bits in passes:
            elements = math.ceil(cols * share)
            busy[engine] += row_chunks * self.engine_ns(engine, elements, bits)
        return busy

    def step_ns(self, owed, compute, refill):
        """A double-buffered step of ``compute`` that reloads ``owed`` of
        DMA.  A slot's refill starts as the step before it frees the slot
        and moves no row for ``refill`` after, so it hides under the step's
        compute only with that latency to spare: the step takes ``compute``
        up to ``compute - refill`` of DMA, ``owed`` from ``compute + refill``
        on, when the queue runs ahead of the compute, and the mean of the
        two and the latency between."""
        if not owed:
            return compute
        return max(compute, owed, (compute + owed + refill) / 2)

    def last_piece_share(self, rows, cols, bits):
        """The share of a load of a ``rows x cols`` tile of ``bits``-wide
        elements that its last ``dma_copy`` moves (``stream_blocks``): what
        an op reading the tile as its pieces land has left once the last
        one does."""
        p = self.config.partitions
        blocks = math.ceil(rows / p)
        per = stream_blocks(blocks, p * math.ceil(cols * bits / 8))
        return (blocks - (math.ceil(blocks / per) - 1) * per) / blocks

    def sweep_ns(
        self,
        dmas,
        steps,
        compute,
        first_load=True,
        apart=(),
        last=None,
        held=False,
        stores=1,
    ):
        """A double-buffered sweep of ``steps`` grid steps of ``compute``
        each, moving ``dmas`` -- ``(ns, transfers)`` per buffer, the first
        ``stores`` the outputs' stores.  ``step_classes`` sorts the steps
        by what each reloads, each priced by ``step_ns``, and the ends are
        priced on their own: the first loads overlap no compute of the
        kernel's, the first compute stores nothing and the last loads
        nothing, and the last store waits on it.  The first loads and the
        first DMA's latency are paid when ``first_load``; else the loads run
        under the kernel before (``cost.gemm.first_load_exposed``) for as
        long as the DMA takes to fill the SBUF a kernel leaves them
        (``HOISTED_SBUF``), and only the rest is paid.  The kernel's fixed
        cost comes on top.

        ``apart`` holds the positions in ``dmas`` of the buffers that move
        on DMA queues of their own (a GEMV's one-row activation and output,
        ``TrainiumGemv.cost``): the steps owe only the others, the first
        loads take the longer of the two queues, and the sweep lasts at
        least as long as their transfers.  ``last`` is the compute a step
        has left once its last load lands, when it reads its tiles piece by
        piece as they land (``TrainiumGemv.cost``): a sweep the DMA binds
        ends that compute and ``dram_access_latency`` after its last load
        lands, one the compute binds ends a whole step's compute later, and
        one in between ends as much later as the compute falls behind the
        loads.

        A slot's refill issues its first copy (``dma_issue_ns``) when the
        step reading the slot frees it.  ``held`` is a step whose matmuls
        read the tiles it reloads until its compute ends (a GEMM's), so the
        refill's rows also start to move only ``dram_access_latency`` after
        that; otherwise the issue alone counts.  The stores' ends sum
        every store, each stored at the end of the sweep."""
        config = self.config
        latency = config.dram_access_latency
        refill = config.dma_issue_ns + (latency if held else 0.0)
        store = sum(ns for ns, _ in dmas[:stores])
        queue = [
            (0.0 if i in apart else ns, t) for i, (ns, t) in enumerate(dmas)
        ]
        queued_store = sum(ns for ns, _ in queue[:stores])
        loads = sum(ns for ns, _ in queue[stores:])
        first = max(
            loads,
            sum(
                ns
                for i, (ns, _) in enumerate(dmas)
                if i >= stores and i in apart
            ),
        )
        fixed = config.kernel_overhead_ns
        if first_load:
            fixed += first + latency
        else:
            hoisted = config.partitions * HOISTED_SBUF / config.dram_bandwidth
            fixed += max(0.0, first - hoisted)
        if steps == 1:
            return fixed + compute + store
        total = sum(
            count * self.step_ns(owed, compute, refill)
            for owed, count in step_classes(queue, steps)
        )
        # What a step past the first reloads, and the same without the
        # stores.
        recur = sum(ns for ns, t in queue if steps // t == 1)
        recur_loads = sum(ns for ns, t in queue[stores:] if steps // t == 1)
        if last is None:
            end = self.step_ns(queued_store, compute, refill)
        else:
            end = max(last + latency, min(compute, 2 * compute - recur_loads))
        sweep = (
            total
            - self.step_ns(loads + queued_store, compute, refill)
            - self.step_ns(recur, compute, refill)
            + self.step_ns(recur_loads, compute, refill)
            + end
            + store
            + fixed
        )
        if not apart:
            return sweep
        beside = sum(ns * t for i, (ns, t) in enumerate(dmas) if i in apart)
        return max(sweep, beside + latency)
