"""Voyager's runtime and capacity model, ``VoyagerModel``.

What the shared tile search and grouping ask about a Voyager accelerator,
answered from its ``AcceleratorConfig``.  ``select_instructions`` gives each
kernel its pass list (``plan/``) and ``can_fuse`` says whether two kernels
may share one, and why not.  ``prepare`` builds a kernel's model around that
list: a GEMM / conv is a ``VoyagerGemm`` (``cost/gemm.py``), mapped onto the
PE array's memory hierarchy, its buffers packed into scratchpad banks and
a tiling priced by the ``RuntimeCalculator``; any other kernel is a
``VoyagerGrid`` (``cost/grid.py``).  ``VoyagerAttention``
(``cost/attention.py``) fits and prices a flash attention.
"""

import math
import operator

import torch

from voyager_compiler.codegen.node_info import (
    csr_quantize_node,
    is_data_move,
    is_kernel_node,
    is_nop,
    is_pooling,
    is_read_in_place,
    is_view,
    op_name,
    stored_bytes,
)
from voyager_compiler.codegen.tiling import (
    AttentionSpace,
    CannotFuse,
    Cost,
    GridSpace,
    Loop,
    MatrixSpace,
    RuntimeModel,
    kernel_store_lag,
    matrix_layer,
    load_moves_through_cats,
    quantize_after_loaded_transposes,
    read_kernel,
    split_at_cat,
    store_moves,
)
from voyager_compiler.hardware_config import dram_cycles
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import get_arg_value

from .cost import PassListChoice, VoyagerAttention, VoyagerGemm, VoyagerGrid
from .cost.pricing import IMAGE_CHANNELS, internal_passes
from .decompositions import read_repeats_on_padded_rows
from .plan import MatrixPlanner, OutlierPlanner, PoolPlanner, VectorPlanner
from .stages import BLOCK_QUANTIZE_OPS, EXPANDED_OPS, short_row_repeat
from .units import (
    MVM,
    NUM_COUNTERS,
    VECTOR_UNIT,
    attention_step_refusal,
    unit_of,
)

_OUTLIER_QUANTIZE = "quantize_mx_outlier"
# The quantized flash attention, which quantizes its probabilities itself.
_SDPA_MX = torch.ops.quantized_ops.sdpa_mx.default
# The softmaxes and norms, which are never a matrix op's prologue: the ops
# the toolchain expands and the group norm.
_ROW_OPS = EXPANDED_OPS | {"group_norm"}
# The counters the sync pass may hand one kernel: every one but
# ``INTRA_OP_COUNTER``.
DMA_COUNTERS = NUM_COUNTERS - 1


def _ops_of(kernel):
    """The ops kernel ``kernel`` holds: itself, or a merged group's."""
    if kernel.op != "call_module":
        return [kernel]
    submodule = kernel.meta["submodule"]
    return [n for n in submodule.graph.nodes if n.op == "call_function"]


def _feeds_matrix_op(producer, consumer):
    """Does a value kernel ``producer`` computes reach an operand of
    ``consumer``'s matrix op, directly, through views or through other ops
    of ``consumer``?  Both are read as the model nodes they stand for: a
    bare op, or the nodes a merged group's trial copies
    (``meta["trial_of"]``).  A sibling reading only the same inputs does
    not reach it."""
    sources = set(producer.meta.get("trial_of") or (producer,))
    members = set(consumer.meta.get("trial_of") or (consumer,))
    stack = [op for op in members if is_gemm_op(op)]
    seen = set(stack)
    while stack:
        node = stack.pop()
        for operand in node.all_input_nodes:
            if operand in sources:
                return True
            if operand in seen:
                continue
            seen.add(operand)
            if operand in members or not is_kernel_node(operand):
                stack.append(operand)
    return False


# Nodes that read no value out of a group when nothing reads them: the
# pick of one result, and a broadcast (``_read_outside``).
_PASS_THROUGHS = (
    operator.getitem,
    torch.ops.aten.expand.default,
    torch.ops.aten.repeat.default,
)


def _read_outside(producer, consumer):
    """Is a value kernel ``producer`` computes read by anything but
    ``consumer``: another kernel, the program's output or a host op (a
    cache write), directly or through views and data moves?  Both are read
    as the model nodes they stand for (``_feeds_matrix_op``); a view or
    move nothing reads is no reader, as the fusion driver stores no value
    for one (``_unread_view``)."""
    sources = set(producer.meta.get("trial_of") or (producer,))
    members = set(consumer.meta.get("trial_of") or (consumer,))
    stack = [user for node in sources for user in node.users]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen or node in sources or node in members:
            continue
        seen.add(node)
        if node.op == "output" or is_kernel_node(node):
            return True
        if not node.users and not (
            is_view(node) or is_data_move(node) or node.target in _PASS_THROUGHS
        ):
            return True
        stack.extend(node.users)
    return False


# The loop orders a GEMM / conv's nest is pinned to, as ``MatrixSpace``
# reads them.  The array unrolls the output features inside the reduction.
# At L1 the reduction is outermost and the window loops are pinned to
# FY > FX > OY > OX: OX / OY innermost is never slower -- the L1 sweep costs
# ``max(loading, reused_tile) * remaining``, monotone in the reused tile --
# and the arrangement of the loops above them ties on runtime.  FX=2 / FY=3
# assumes a square kernel; a non-square model may prefer them swapped.  The
# reduction is innermost at L2 and L3, where the builders accumulate it.
_PINNED_ORDERS = (
    (Loop.OC, 0, 0),
    (Loop.IC, 0, 1),
    (Loop.OX, 1, 0),
    (Loop.OY, 1, 1),
    (Loop.FX, 1, 2),
    (Loop.FY, 1, 3),
    (Loop.IC, 1, -1),
    (Loop.IC, 2, 0),
    (Loop.IC, 3, 0),
)


def _matrix_space(config):
    """The space a GEMM / conv's tilings are listed in: the PE array, a
    tile in the array's buffers, a scratchpad tile and the DRAM grid, in
    the loop orders ``_PINNED_ORDERS`` pins.

    The array's buffers are slot arrays: one fixed-width slot per element
    (the widest dtype of a mixed-precision design), ``input_buffer_size``,
    ``accum_buffer_size`` and ``weight_buffer_size`` rows of the array's
    width, so an L1 tile is sized in elements whatever its dtype.  The
    scratchpad tile is sized by ``VoyagerGemm.fit``, exactly the way
    ``plan_memory`` allocates it.
    """
    ic_dim, oc_dim = config.pe_array_size
    return MatrixSpace(
        array=(ic_dim, oc_dim),
        l1_capacity=(
            config.input_buffer_size * ic_dim,
            config.accum_buffer_size * oc_dim,
            config.weight_buffer_size * oc_dim,
        ),
        pinned_orders=_PINNED_ORDERS,
    )


def _check_short_row_repeats(kernel, lanes):
    """Check that no vector op of ``kernel`` reads an expand repeating a
    run of elements that is not whole vectors (``stages.short_row_repeat``):
    such an expand is stored before the kernel.

    Raises:
        CannotFuse: Naming the expand and its reader.
    """
    repeat = short_row_repeat(kernel, lanes)
    if repeat is None:
        return
    expand, reader = repeat
    raise CannotFuse(
        f"{reader.name} reads {expand.name} repeating a run of elements that "
        "is not whole vectors, and a vector fetch reads "
        "consecutive elements per vector, repeating whole vectors only (RTL "
        "src/vector_unit/VectorFetch.h, vector_fetch_1/2_broadcast in "
        "VectorFetch::send_request_1/2; src/vector_unit/VectorOps.h, "
        "unpack_vector_data; toolchain/VectorOps.h, set_vector_fetch_2)"
    )


class VoyagerModel(RuntimeModel):
    """A Voyager accelerator: a weight-stationary PE array behind a banked
    scratchpad, a vector unit ``config.vector_lanes`` wide, one DRAM
    channel.

    Attributes:
        matrix_space: The tilings a GEMM / conv on the PE array is mapped
            onto (``_matrix_space``).
        grid_space: A vector op's, a GEMV's, a pool's or a conv's built
            whole tilings: whole lane groups of the vector unit, priced
            when DRAM has a bandwidth to price their transfers at, else
            the largest that fits.
        attention_space: A flash attention's: query and key tiles in
            multiples of the wider PE-array dim, the head padded to a
            multiple of both, since the scores product contracts over it and
            the context product emits it.
    """

    # A load lands its block in any dim order, from any run of its source with a
    # step per dim, padded (``voyager.async_load``); it is priced as a plain
    # load of the bytes it moves (decided: owner).
    moving_loads = True
    # A store writes its tile through any permutation of its block
    # (``voyager.async_store``), priced as a plain store of its bytes.
    moving_stores = True
    # An op reading the anchor's result broadcast opens a vector pass that
    # reads it through a repeating fetch (``Planner.reads_broadcast``).
    broadcast_epilogues = True
    # An op reading a stored repeat beside a window of a value the group
    # computes reads the broadcast on padded rows.
    restate_group = staticmethod(read_repeats_on_padded_rows)

    def __init__(self, config):
        super().__init__(config)
        self.matrix_space = _matrix_space(config)
        ranked = config.dram_bandwidth is not None
        self.grid_space = GridSpace(config.vector_lanes, ranked=ranked)
        self.attention_space = AttentionSpace(
            unit=max(config.pe_array_size),
            head_multiple=math.lcm(*config.pe_array_size),
        )

    def prepare(self, node):
        """Kernel ``node``'s model, around its pass list
        (``select_instructions``): a GEMM / conv mapped onto the PE array is a
        ``VoyagerGemm``; a GEMM on the matrix-vector or the vector unit
        (``unit_of``), a conv built with no mapping (a depthwise one, or one
        over three input channels, an image network's first layer), a pool
        and any other kernel are a ``VoyagerGrid`` over the vector unit's
        lanes.  Such a grid kernel whose cat moved to its results is a
        ``PassListChoice`` of that model and the one of the kernel joining the
        cat on chip instead (``_joined_planner``).  A matrix kernel with a
        head split behind its matrix op that a writer may store
        (``MatrixPlanner.splits_heads``) is a ``PassListChoice`` of that model
        over two planners: one whose matrix pass's writer may store the
        split, one that leaves it to a vector pass
        (``MatrixPlanner.writer_splits``).  Every kernel is also offered its
        first planner's list writing in place what that one stages
        (``Planner.staged``)."""
        planner = self.select_instructions(node)
        in_place = self.select_instructions(node)
        in_place.staged = False
        if not isinstance(planner, MatrixPlanner):
            models = [VoyagerGrid(planner, self.grid_space, self.config)]
            joined = self._joined_planner(node, planner)
            if joined is not None:
                models.append(VoyagerGrid(joined, self.grid_space, self.config))
            models.append(VoyagerGrid(in_place, self.grid_space, self.config))
            return PassListChoice(models, quiet=1)
        models = [self._matrix_model(node, planner)]
        if any(planner.splits_heads(op) for op in planner.tail):
            plain = MatrixPlanner(
                planner.kernel, self.config, writer_splits=False
            )
            models.append(self._matrix_model(node, plain))
        models.append(self._matrix_model(node, in_place))
        return PassListChoice(models, quiet=1)

    def _joined_planner(self, node, planner):
        """The planner of kernel ``node`` joining its cat on chip, its
        pieces loaded into or written to their windows of one buffer, when
        ``planner`` plans it with the cat moved to its results
        (``split_at_cat``); ``None`` when it does not, or when the joined
        kernel has no pass list.  Neither form is faster on every kernel: the
        split runs the ops behind the cat once per piece, the join holds the
        whole joined dim in each tile."""
        if not planner.kernel.result_pieces:
            return None
        kernel = load_moves_through_cats(read_kernel(node))
        store_moves(kernel, self.stores_permutation)
        try:
            joined = type(planner)(kernel, self.config)
            self._check_counters(joined)
        except CannotFuse:
            return None
        return joined

    def _matrix_model(self, node, planner):
        """The model of matrix kernel ``node`` around ``planner``'s lists
        (``prepare``)."""
        config = self.config
        lag = kernel_store_lag(config, planner.kernel.ops)
        anchor = planner.anchor
        if unit_of(anchor, config).unit in (MVM, VECTOR_UNIT):
            return VoyagerGrid(planner, self.grid_space, config, lag)
        if is_conv2d(anchor) and self._built_whole(anchor):
            return VoyagerGrid(planner, self.grid_space, config, lag)
        return VoyagerGemm.from_planner(node, planner, self)

    def _built_whole(self, conv):
        """Whether ``conv`` is built with no mapping, the toolchain tiling
        each tile of its grid itself (``MatrixPlanner.grid_limits``): a
        depthwise conv, whose channels are no dense reduction, or one over
        ``IMAGE_CHANNELS`` input channels."""
        grouped = get_arg_value(conv, 6, "groups", 1) != 1
        return grouped or matrix_layer(conv).nifm == IMAGE_CHANNELS

    def select_instructions(self, node):
        """Kernel ``node``'s planner, by the unit that produces its values:
        a matrix op's (``MatrixPlanner``), a pool's (``PoolPlanner``), an
        outlier quantize's row sweep (``OutlierPlanner``), else the vector
        unit's own (``VectorPlanner``).  An MX quantize of a loaded input
        whose scales and codes are both transposed quantizes the input as
        its load lands it transposed
        (``quantize_after_loaded_transposes``).  The vector unit writes
        densely, so
        a vector or pool kernel holding a ``cat`` is planned with the cat
        moved to its results, each piece a buffer of its own
        (``split_at_cat``; ``prepare`` offers the joined form beside it);
        one whose cats cannot move there joins each cat in a buffer its
        pieces are written into, or for a piece that is a kernel input
        loaded into (``Planner._piece_window``).
        A pool that opens no kernel is a vector pass of its own on a tile
        another pass wrote, on the tilings whose tile holds every tap its
        windows read (``Planner._check_pool_taps``).

        Raises:
            CannotFuse: A ``cat`` beside an outlier quantize, which the
                compiler does not build; a vector op reading an expand
                that repeats a run that is not whole vectors, which no
                fetch reads (``stages.short_row_repeat``); or a kernel needing
                more counters than the sync pass has (``_check_counters``).
            NotImplementedError: A microscaling quantize blocks other than
                one matrix-unit output row (``_check_block_sizes``).
        """
        # No unit permutes an MX quantize's scales (RTL
        # src/vector_unit/VectorFetch.h, OutputController.h), so a quantize
        # whose results are transposed quantizes its load's transpose.
        kernel = quantize_after_loaded_transposes(read_kernel(node))
        _check_short_row_repeats(kernel, self.config.vector_lanes)
        ops = kernel.ops
        joined = any(op_name(op) == "cat" for op in ops)
        if any(is_gemm_op(op) for op in ops):
            planner = MatrixPlanner
        elif op_name(ops[-1]) == _OUTLIER_QUANTIZE:
            planner = OutlierPlanner
        elif is_pooling(ops[0]):
            planner = PoolPlanner
        else:
            planner = VectorPlanner
        if joined and planner is OutlierPlanner:
            raise CannotFuse("a cat beside an outlier quantize", not_built=True)
        if joined:
            kernel = load_moves_through_cats(kernel)
            kernel = split_at_cat(kernel) or kernel
        # The store DMA writes a tile through the permutes behind it.
        store_moves(kernel, self.stores_permutation)
        made = planner(kernel, self.config)
        self._check_counters(made)
        self._check_block_sizes(kernel)
        return made

    def _check_block_sizes(self, kernel):
        """Check that each microscaling quantize in ``kernel`` blocks one
        matrix-unit output row: the vector unit's last stage makes one scale
        per ``OC_DIMENSION`` elements, ``pe_array_size[1]``
        (``calculate_mx_scale`` in ``VectorPipeline::run_stage_3``,
        ``src/vector_unit/VectorPipeline.h``, one vector or, under
        ``MX_SPLIT_MODE``, several).

        Raises:
            NotImplementedError: A quantize blocks another size.
        """
        width = self.config.pe_array_size[1]
        for op in kernel.ops:
            if op_name(op) not in BLOCK_QUANTIZE_OPS:
                continue
            block = get_arg_value(op, 3, "block_size")
            if block != width:
                raise NotImplementedError(
                    f"{kernel.node.name}: {op_name(op)} blocks {block} "
                    f"elements, but the vector unit makes one scale per "
                    f"{width}"
                )

    def _check_counters(self, planner):
        """Check that the sync pass has a counter for every stream of the
        kernel ``planner`` plans: one per DMA stream
        (``Planner.dma_streams``), one for the vector unit, and one for the
        matrix-class units (matrix, MVM, SpMM, DwC), which share one.  The
        count is fixed by the kernel's structure, so it is made once per
        kernel, not per tiling.

        Raises:
            CannotFuse: The kernel needs more than ``DMA_COUNTERS``.
        """
        matrix_units = 1 if isinstance(planner, MatrixPlanner) else 0
        needed = planner.dma_streams() + 1 + matrix_units
        if needed > DMA_COUNTERS:
            raise CannotFuse(
                f"{needed} counters, more than the sync pass's "
                f"{DMA_COUNTERS} ({NUM_COUNTERS} in the RTL, "
                "soc/src/main/scala/Voyager.scala numCounters; one kept by "
                "the compiler)"
            )

    def host_copy_cost(self, node):
        """What host op ``node`` costs as the estimator charges a DRAM copy
        (``estimator.interpret``, ``_copy_traffic``): nothing for a view in
        DRAM (``is_nop``) or a slice read in place (``is_read_in_place``);
        else each tensor input read, a read capped at the result's size,
        and the result written, one synchronous DMA each, each DMA's cycles
        (``dram_cycles``) and bytes summed."""
        if is_nop(node) or is_read_in_place(node):
            return Cost(0, 0)
        written = stored_bytes(node)
        sizes = [written] + [
            min(stored_bytes(source), written)
            for source in node.all_input_nodes
        ]
        sizes = [size for size in sizes if size]
        return Cost(
            sum(dram_cycles(size, self.config) for size in sizes), sum(sizes)
        )

    def internal_passes(self, kernel_pass):
        """The launches of the vector pipeline the toolchain runs for
        ``kernel_pass`` (``pricing.internal_passes``)."""
        return len(internal_passes(kernel_pass))

    def interleave_block(self):
        """One lane group, ``config.vector_lanes`` features: a vector pass
        reads each linear's features of a stacked tile as a window of
        whole lane groups (a tile's last dim is whole lane groups)."""
        return self.config.vector_lanes

    def can_fuse(self, producer, consumer):
        """May two kernels share a group on Voyager, and if not, why?

        Every rule here is one the fusion design decides, and its reason
        cites the section.  An outlier quantize never joins a matrix op,
        whose tiling it would restrict, and ends its group: only its results
        leave it, whichever side of the pair holds it.  A softmax or a norm
        is never a matrix op's prologue, and a conv wider than one tap takes
        no prologue; the side without the matrix op, in either order, is a
        prologue only when its value reaches the matrix op
        (``_feeds_matrix_op``), so a sibling beside it is judged alike in
        either graph order.

        Returns:
            ``(True, "")`` when the pair may share a group, else
            ``(False, reason)``.
        """
        first, second = _ops_of(producer), _ops_of(consumer)
        names = {op_name(op) for op in first + second}
        matrix = [any(is_gemm_op(op) for op in ops) for ops in (first, second)]
        if _OUTLIER_QUANTIZE in names and any(matrix):
            return False, (
                "an outlier quantize never joins a matrix op, whose tiling "
                "it would restrict (decided: fusion README, Special rules, "
                "quantize_mx_outlier)"
            )
        # Only the quantize's results leave its group: no kernel follows
        # it, and a kernel ahead of it joins only if nothing else reads it.
        if csr_quantize_node(producer) is not None or (
            csr_quantize_node(consumer) is not None
            and _read_outside(producer, consumer)
        ):
            return False, (
                "an outlier quantize ends its group (decided: fusion "
                "README, Special rules, quantize_mx_outlier)"
            )
        if matrix[0] == matrix[1]:
            return True, ""
        # The side without the matrix op is its prologue whichever comes
        # first: a replayed record may join them in either order.
        prologue, anchored = (
            (producer, consumer) if matrix[1] else (consumer, producer)
        )
        if not _feeds_matrix_op(prologue, anchored):
            return True, ""
        expanded = sorted({op_name(op) for op in _ops_of(prologue)} & _ROW_OPS)
        if expanded:
            return False, (
                f"{expanded[0]} is never the prologue of a matrix op "
                "(decided: fusion README, Fusion Pattern, An anchor with a "
                "prologue and an epilogue)"
            )
        anchor = next(op for op in _ops_of(anchored) if is_gemm_op(op))
        if is_conv2d(anchor):
            layer = matrix_layer(anchor)
            if layer.hfil * layer.wfil > 1:
                return False, (
                    "a conv wider than one tap takes no prologue (decided: "
                    "fusion README, Fusion Pattern, An anchor with a "
                    "prologue and an epilogue)"
                )
        return True, ""

    def prepare_attention(self, node, acc_dtype, bool_mask, read_extents):
        """A ``VoyagerAttention`` for the flash-attention ``node``, its
        padded operands' loads reading ``read_extents``.

        Raises:
            NotImplementedError: A step of the attention no unit runs
                under the dtype rules (``attention_step_refusal``), or an
                unquantized attention whose scores' dtype is not its
                value's: its P@V would multiply operands of two dtypes,
                which the kernel does not build (it never casts P to the
                value's dtype).
        """
        refusal = attention_step_refusal(node, acc_dtype, self.config)
        if refusal is not None:
            raise NotImplementedError(refusal)
        value = node.args[2].value.dtype
        if node.target is not _SDPA_MX and acc_dtype != value:
            raise NotImplementedError(
                f"{node.name}: a flash attention multiplying {acc_dtype} "
                f"probabilities by a {value} value"
            )
        return VoyagerAttention(
            node,
            self.attention_space,
            self.config,
            acc_dtype,
            bool_mask,
            read_extents,
        )
