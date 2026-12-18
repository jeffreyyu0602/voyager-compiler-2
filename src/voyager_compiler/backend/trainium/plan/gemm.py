"""The pass list of a Trainium kernel around a matmul.

One matmul writes at most 128 rows by 512 columns into PSUM, so a tile's
result arrives in pieces and an instruction moves each piece to SBUF.  The
matmul's pass is the matmul with the elementwise ops that ride that move;
the first op needing a whole row (a norm, a softmax) starts a pass of its
own on the tile in SBUF, under the last-K-step guard, and so does every op
behind it.  The ops ahead of the matmul are instructions on its operand's
tile, each a pass of its own, every step.

A reduction split over grid steps is one matmul pass per kind of round: the
first writes its product to PSUM, each later one adds its product to the
sum PSUM keeps, and the last also runs the riding ops on the sum.

The matmul's pass names every buffer its instructions use beside its
operands (``Pass.scratch``): the PSUM tiles its products land in, the tiles
a row-major activation is transposed through, the staging of an operand
loaded transposed and the regions the riding ops compute in.
"""

import functools
import math
import operator
from dataclasses import replace

import torch

from voyager_compiler.codegen.node_info import (
    activation_transforms,
    ancestors,
    gemm_layout,
    get_dtype_width,
    is_data_move,
    is_elementwise_node,
    last_two_swapped,
    op_name,
    reads_kmajor,
    swaps_last_two_dims,
    weight_transforms,
    window_step,
    writes_transposed,
)
from voyager_compiler.codegen.tiling import (
    Call,
    CannotFuse,
    GEMM_L3_ORDER,
    GridLimits,
    GridTiling,
    InputSpec,
    Loop,
    ScratchSpec,
    Tile,
    TileConstraint,
    Token,
    assign_axes,
    load_moves,
    matrix_axes,
    matrix_op_sides,
    repeated_loads,
    seed_axes_backward,
    guard,
    l3_order,
    total_extent,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import get_arg_value, set_node_value

from ..cost.gemm import (
    ACCUMULATE,
    EVICT_GROUP,
    PRODUCT_GROUP,
    RESULTS,
    TRANSPOSED,
    TRANSPOSES,
)
from .base import TrainiumPlanner, as_regions
from .record import (
    CROP,
    STACK_PART,
    STEPPED_EVICTION,
    MatmulPlan,
    MatmulRound,
    StagedLoad,
)
from ..hardware import (
    ACCUMULATORS,
    ACTIVATION_LOAD,
    LOAD_STAGING,
    LOCAL,
    MX_GEMMS,
    PARTITIONS,
    QUANTIZE_MX,
    ROW_OPS,
    SRAM,
    TRANSPOSE_TILES,
    WEIGHT_LOAD,
    computes,
    extents,
    half_bank_blocks,
    op_engines,
    pass_ops,
    pass_reads,
    psum_bytes,
    row_groups,
    row_step,
    run_groups,
    rows_cols,
    spec_bits,
    sums_rows,
)
from ..ops import RMS_NORM_KMAJOR
from .chunks import F32, chain_tiles, scratch_regions
from .vector import plain_move, row_major

_SCALE_KWARGS = ("input_scale", "weight_scale")
# The role of each operand a load may transpose, by the matmul's operand.
_LOAD_ROLES = {"x": ACTIVATION_LOAD, "w": WEIGHT_LOAD}
# The SBUF tiles a GEMM step transposes its row-major activation into rotate
# through this many slots.
ACTIVATION_SLOTS = 2


def lands_on_tensor_engine(elements, rows):
    """Whether a tile loaded transposed, ``elements`` elements of ``rows``
    stored rows each, is transposed by TensorE after a load as stored:
    TensorE reads a block from partition 0 only, so the rows of a tile of
    several elements must fill whole 128-row runs; else the DMA transposes
    it, element by element."""
    return elements == 1 or rows % PARTITIONS == 0


def _splits_last_dim(op):
    """Whether view ``op`` cuts its input's last dim into several dims
    (``[.., 768]`` as ``[.., 8, 96]``), which the writer cannot read a
    tile through."""
    if op_name(op) not in ("view", "reshape"):
        return False
    before = op.args[0].value.shape
    after = op.value.shape
    return len(before) > 0 and len(after) > 0 and after[-1] < before[-1]


def part_windows(ops):
    """The slices among ``ops`` that read one part of a stacked linear's
    result, the matmul among ``ops``: a window of its features (the last
    dim, or the second-last of a result stored transposed, ``"kx"``), of
    the result itself for parts stacked one after another, or of a view
    splitting the features into blocks (``[.., 2F]`` as ``[.., F / g,
    2g]``) for interleaved ones: a window of unit step."""
    found = set()
    for op in ops:
        if op_name(op) != "slice" or window_step(op) != 1:
            continue
        source = op.args[0]
        if source.op != "call_function":
            continue
        rank = len(source.value.shape)
        dim = op.args[1] % rank
        if is_gemm_op(source) and source in ops:
            if dim == _feature_dim(source) % rank:
                found.add(op)
            continue
        if op_name(source) not in ("view", "reshape"):
            continue
        gemm = source.args[0]
        if not is_gemm_op(gemm) or gemm not in ops:
            continue
        before = tuple(gemm.value.shape)
        after = tuple(source.value.shape)
        feature = _feature_dim(gemm) % len(before)
        split = (
            len(after) == len(before) + 1
            and after[:feature] == before[:feature]
            and after[feature + 2 :] == before[feature + 1 :]
            and after[feature] * after[feature + 1] == before[feature]
        )
        if split and dim == feature + 1:
            found.add(op)
    return found


def _feature_dim(gemm):
    """The dim of ``gemm``'s result that holds its output features: the
    last, or the second-last of one stored transposed."""
    return -2 if writes_transposed(gemm) else -1


def narrow_to_windows(kernel):
    """Rewrite in place each matmul of ``kernel`` whose result is read, alone
    and through elementwise ops alone, by a window of its output features
    not from the first one (a chunk of a fused projection): the matmul
    computes that window alone, its weight cut to it, a window the
    weight's load takes (``row_reorder_load``), and the ops behind it run
    on the window.  The other operands of those ops hold one element along
    the output features or do not run along them (a scale, a codebook).
    A bias is cut to the window too, its load taking the window.  Not
    narrowed: a crop from the first feature (``crop_windows``), a matmul
    with MX scales, or a weight or bias no kernel input holds.

    Returns:
        ``kernel``.
    """
    for window in [op for op in kernel.ops if op_name(op) == "slice"]:
        chain = _window_chain(kernel, window)
        if chain is not None:
            _narrow(kernel, window, chain)
    return kernel


def _window_chain(kernel, window):
    """``[matmul, ops behind it...]`` that ``window`` narrows
    (``narrow_to_windows``), or ``None``."""
    shapes = kernel.shapes
    rank = len(shapes[window])
    source = window.args[0]
    full = shapes[source][-1]
    start = get_arg_value(window, 2, "start", None) or 0
    end = min(get_arg_value(window, 3, "end", None) or full, full)
    if (
        get_arg_value(window, 1, "dim", 0) % rank != rank - 1
        or get_arg_value(window, 4, "step", 1) != 1
        or start <= 0
        or start >= end
    ):
        return None
    chain, node = [], source
    while not is_gemm_op(node):
        if node not in kernel.ops or not is_elementwise_node(node):
            return None
        if any(
            operand is not node.args[0]
            and shapes.get(operand, ())[-1:] == (full,)
            for operand in node.all_input_nodes
        ):
            return None
        chain.insert(0, node)
        node = node.args[0]
    chain.insert(0, node)
    if any(
        len(kernel.readers(value)) != 1 or value in kernel.results
        for value in chain
    ):
        return None
    matmul = node
    layout = gemm_layout(matmul)
    weight = matmul.args[1]
    if (
        is_conv2d(matmul)
        or layout.output != "xk"
        or any(hasattr(matmul.kwargs.get(k), "op") for k in _SCALE_KWARGS)
        or weight.op != "placeholder"
        or weight in kernel.whole
        or not _windowable_bias(kernel, matmul)
    ):
        return None
    return chain


def _windowable_bias(kernel, matmul):
    """Whether ``matmul`` has no bias, or one per output feature held by a
    kernel input, which a window of it is loaded from."""
    bias = get_arg_value(matmul, 2, "bias", None)
    if bias is None:
        return True
    return (
        bias.op == "placeholder"
        and bias not in kernel.whole
        and len(kernel.shapes[bias]) == 1
        and len(kernel.readers(bias)) == 1
    )


def _narrow(kernel, window, chain):
    """Narrow ``chain`` (``_window_chain``) to ``window``'s features."""
    shapes = kernel.shapes
    full = shapes[window.args[0]][-1]
    start = get_arg_value(window, 2, "start", None)
    end = min(get_arg_value(window, 3, "end", None) or full, full)
    matmul, weight = chain[0], chain[0].args[1]
    dim = len(shapes[weight]) - (1 if gemm_layout(matmul).weight == "ck" else 2)
    with kernel.graph.inserting_before(matmul):
        cut = kernel.graph.call_function(
            torch.ops.aten.slice.Tensor, (weight, dim, start, end)
        )
    _record_narrowed(kernel, cut, weight, dim, start, end)
    matmul.replace_input_with(weight, cut)
    bias = get_arg_value(matmul, 2, "bias", None)
    if bias is not None:
        with kernel.graph.inserting_before(matmul):
            bias_cut = kernel.graph.call_function(
                torch.ops.aten.slice.Tensor, (bias, -1, start, end)
            )
        _record_narrowed(kernel, bias_cut, bias, -1, start, end)
        matmul.replace_input_with(bias, bias_cut)
    for value in chain:
        _record_narrowed(kernel, value, value, -1, start, end)
    window.replace_all_uses_with(chain[-1])
    kernel.results = [
        chain[-1] if result is window else result for result in kernel.results
    ]
    kernel.graph.erase_node(window)
    for table in (shapes, kernel.dtypes, kernel.logical):
        table.pop(window, None)


def _record_narrowed(kernel, node, source, dim, start, end):
    """Record ``node`` as ``source``'s value narrowed to ``[start, end)``
    along ``dim``, of ``source``'s element and stored types."""
    value = source.value.narrow(dim, start, end - start)
    set_node_value(node, value)
    logical = kernel.logical.get(source)
    if logical is not None:
        node.meta["dtype"] = logical
    kernel.shapes[node] = tuple(value.shape)
    kernel.dtypes[node] = value.dtype
    kernel.logical[node] = logical


def crop_windows(ops):
    """The slices among ``ops`` that crop the last dim of a matmul's result
    among them, or of a value of its shape that rides it (output features
    padded to the PE array, then cut back): from its first column, at unit
    steps, the one reader of the value, so no op reads the columns cut off.
    The riding ops read the columns of each slice PSUM holds that the crop
    keeps (``bufferize.gemm.SliceTail``), and a tile past the crop's end is
    stored cut (``bufferize.gemm.cropped_stores``)."""
    results = {tuple(op.value.shape) for op in ops if is_gemm_op(op)}
    found = set()
    for op in ops:
        source = op.args[0]
        if op_name(op) != "slice" or source not in ops:
            continue
        if len(source.users) != 1:
            continue
        shape = tuple(source.value.shape)
        dim = get_arg_value(op, 1, "dim", 0)
        start = get_arg_value(op, 2, "start", None)
        step = get_arg_value(op, 4, "step", 1)
        if (
            shape in results
            and dim % len(shape) == len(shape) - 1
            and not start
            and step == 1
        ):
            found.add(op)
    return found


def _stepped_slice(op):
    """Whether ``op`` is a slice with a step."""
    return op_name(op) == "slice" and get_arg_value(op, 4, "step", 1) != 1


def _steps_last_dim(op):
    """Whether slice ``op`` runs along its input's last dim."""
    rank = len(op.args[0].value.shape)
    return get_arg_value(op, 1, "dim", 0) % rank == rank - 1


def _repeats(operand, source):
    """Whether the views between ``source`` and the matmul ``operand`` read
    from it repeat it along a dim (an ``expand``, a GQA head read for
    several query heads)."""
    node = operand
    while node is not source:
        if node.target is torch.ops.aten.expand.default:
            return True
        node = node.args[0]
    return False


def row_reorder_load(move, kernel) -> bool:
    """Whether load ``move`` (``LoadMove``) only reorders and windows (at
    unit steps) the rows of its input, keeping its last dim in place: one
    access pattern of whole runs of the input lands it (a matmul operand
    read so, ``TrainiumMatrixPlanner``), and views behind the moves
    only regroup its leading dims in order (``plan.vector.row_major``); a
    load viewing the input in other dims (``source_shape``) is not built.
    The moved value may also swap its last two dims (a ``Kᵀ``): the DMA
    lands the tile before the swap in whole runs, and TensorE transposes it
    (``bufferize.gemm.load_transposed``)."""
    viewed = kernel.shapes[move.source]
    rank = len(viewed)
    order = move.permutation or tuple(range(rank))
    if not plain_move(move) or rank - 1 not in order[-2:]:
        return False
    # A pad stays the prologue's op: a padded load would memset its whole
    # tile every step.
    if move.pad is not None:
        return False
    if not move.viewed:
        return True
    window = move.region[1] if move.region is not None else viewed
    landed = tuple(window[d] for d in order)
    value = tuple(kernel.shapes[move.nodes[-1]])
    return landed[-2:] == value[-2:] and row_major(move.pieces, landed)


def stack_spans(kernel, anchor):
    """``(spans, extent)`` of the stack one after another whose parts the
    ops behind ``anchor``, the kernel's matmul, read apart: each part's
    ``(start, end)`` along the result's features, in order, its end clamped
    to the features (torch allows a slice to end past its dim), and the
    features; ``None`` unless two or more windows of the features
    (``part_windows``) follow one another from the first feature to the
    last.  The one reading of a stack's parts the planner, the cost and the
    builder share."""
    spans = _feature_windows(kernel, anchor)
    extent = kernel.shapes[anchor][_feature_dim(anchor)]
    starts = [start for start, _ in spans]
    if (
        len(spans) < 2
        or starts != [0] + [end for _, end in spans[:-1]]
        or spans[-1][1] != extent
    ):
        return None
    return tuple(spans), extent


def _feature_windows(kernel, anchor):
    """``(start, end)`` of each window of the features of ``anchor``'s
    result the kernel reads (``part_windows``), sorted, its end clamped to
    the features."""
    extent = kernel.shapes[anchor][_feature_dim(anchor)]
    windows = []
    for window in part_windows(kernel.ops):
        if window.args[0] is not anchor:
            continue
        start = get_arg_value(window, 2, "start", 0) or 0
        end = get_arg_value(window, 3, "end", None)
        windows.append((start, extent if end is None else min(end, extent)))
    return sorted(windows)


def _matmul_rounds(passes):
    """``(index, pass, matmul)`` of each pass of ``passes`` holding the
    kernel's matmul, in order.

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


def _keeps_sum(kernel_pass):
    """Whether ``kernel_pass``, holding a matmul, writes its result back to
    its ``RESULTS`` box, for a later round to add to."""
    box = dict(kernel_pass.scratch)[RESULTS]
    return any(
        isinstance(entry, ScratchSpec) and entry == box
        for entry in kernel_pass.out_specs
    )


def _running_sum(kernel_pass, anchor):
    """The op of ``kernel_pass`` that adds the product of its matmul
    ``anchor`` to the sum PSUM keeps, the pass reading its ``RESULTS``
    box; ``None`` when the pass reads no sum."""
    box = dict(kernel_pass.scratch)[RESULTS]
    kept = {
        placeholder
        for placeholder, entry in pass_reads(kernel_pass).items()
        if isinstance(entry, ScratchSpec) and entry == box
    }
    for user in anchor.users:
        if user.target is ACCUMULATE and kept & set(user.all_input_nodes):
            return user
    return None


def _operand_entries(kernel_pass, anchor):
    """The ``in_specs`` entry each operand of ``kernel_pass``'s matmul
    ``anchor`` reads, by role."""
    read = pass_reads(kernel_pass)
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


def _staged_loads(kernel_pass, anchor):
    """The ``StagedLoad`` of each operand of ``kernel_pass``'s matmul
    ``anchor`` whose staging slots and PSUM box the planner gave the pass
    (``_load_regions``)."""
    regions = dict(kernel_pass.scratch)
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    found = []
    for position, role in enumerate((ACTIVATION_LOAD, WEIGHT_LOAD)):
        staging = regions.get(LOAD_STAGING[role])
        if staging is None:
            continue
        operand = anchor.args[position]
        while operand.op != "placeholder":
            operand = operand.args[0]
        spec = kernel_pass.in_specs[placeholders.index(operand)]
        found.append(
            StagedLoad(getattr(spec, "spec", spec), staging, regions[role])
        )
    return tuple(found)


def _riding(kernel_pass, anchor):
    """The ops of ``kernel_pass`` riding the result of its matmul
    ``anchor`` out of PSUM: those behind the matmul, or behind the add to
    the running sum when the pass has one."""
    ops = pass_ops(kernel_pass)
    head = _running_sum(kernel_pass, anchor) or anchor
    return ops[ops.index(head) + 1 :]


def _matmul_round(index, kernel_pass, anchor):
    """The ``MatmulRound`` of ``kernel_pass``, at ``index``, holding the
    matmul ``anchor``."""
    head = _running_sum(kernel_pass, anchor)
    position = {node: at for at, node in enumerate(kernel_pass.graph.nodes)}
    return MatmulRound(
        index=index,
        anchor=position[anchor],
        head=position[head or anchor],
        accumulates=head is not None,
        keeps=_keeps_sum(kernel_pass),
        riding=tuple(position[op] for op in _riding(kernel_pass, anchor)),
        operands=_operand_entries(kernel_pass, anchor),
        staged_loads=_staged_loads(kernel_pass, anchor),
    )


def _evict_width(free, riding, cols):
    """The columns of each slice evicted from a result ``cols`` wide: the
    most, up to ``free`` (a PSUM bank of float32), that hold whole blocks
    of the last dim each view of ``riding`` (the ops riding the eviction)
    splits the result's last dim into, so each slice is a box of every
    value they make; ``free`` when none splits it, or when a block is wider
    than ``free``."""
    block = 1
    for op in riding:
        if op_name(op) not in ("view", "reshape", "_unsafe_view"):
            continue
        inner = list(op.args[1])[-1]
        if 0 < inner < cols and cols % inner == 0:
            block = math.lcm(block, inner)
    if block > free:
        return free
    return free // block * block


class TrainiumMatrixPlanner(TrainiumPlanner):
    """A kernel whose values a matmul produces.

    Attributes:
        anchor: The matmul.
        mx: Its operands are MX.
        sources: The buffer each operand of the matmul is read from, by
            role (``"x"``, ``"w"``, ``"bias"``, a scale keyword), beneath
            the views a load folds in.
        transposed: Whether a role's load swaps its tile's last two dims.
        repeat: The grid steps a role's dims hold one tile for.
        prologue: The ops that compute its operands, in order.
        beside: The chains of ops beside it, on its operands' tiles
            (``matrix_op_sides``), each in order.
        riding: The ops behind it that run as the move out of PSUM.
        later: The ops behind those, each an instruction on the tile in
            SBUF.
        batch_group: ``(batch axis, group size)`` of the batch dim the grid
            may split into groups (``MappingPoint.split_batch``), or
            ``None``.
        tail_shares: Each op behind the matmul, by name -> the elements its
            instructions run on per element of the matmul's result
            (``_tail_shares``).
    """

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        ops = kernel.ops
        self.anchor = next(op for op in ops if is_gemm_op(op))
        anchor = self.anchor
        if gemm_layout(anchor).weight != "ck":
            raise NotImplementedError(
                f"{anchor}: a weight stored {gemm_layout(anchor)}"
            )
        self.mx = anchor.target in MX_GEMMS
        self._read_operands()
        upstream = self._upstream()
        self.prologue = [
            op for op in ops if op in upstream and op not in self.absorbed
        ]
        rest = [
            op
            for op in ops
            if op not in upstream
            and op is not anchor
            and op not in self.absorbed
        ]
        # The matmul's activation is loaded laid out for TensorE, its
        # reduction dim on the partitions, which no op behind or beside the
        # matmul reads in rows: such ops read a load of their own.
        activation = self.sources["x"]
        readers = [op for op in rest if activation in op.all_input_nodes]
        if (
            readers
            and activation.op == "placeholder"
            and activation not in kernel.whole
        ):
            kernel.read_again(activation, readers)
        self._refuse_what_is_not_built(rest)
        # A view a load folds in is the DMA's access pattern, free.  The
        # views reading a stacked linear's parts apart regroup each slice
        # the builder evicts within its own rows (``_parts_chain``).
        parts = self._parts_chain()
        self.refuse_views_across_partitions(
            self.prologue + [op for op in rest if op not in parts]
        )
        gemm_count = sum(1 for op in ops if is_gemm_op(op))
        rest = self._assign_axes()
        if sum(1 for op in kernel.ops if is_gemm_op(op)) > gemm_count:
            # A value behind the matmul read with two tile maps is made
            # again (``read_again``), and so was the matmul it comes from:
            # a second matmul, which the plan does not build.
            raise CannotFuse(
                "the matmul's result read with two tile maps, so the matmul "
                "made again",
                not_built=True,
            )
        tail, self.beside = matrix_op_sides(
            kernel,
            anchor,
            rest,
            upstream | self.absorbed,
            self.axes,
            self.k_axis,
        )
        self.riding = self._riding(tail)
        self.later = tail[len(self.riding) :]
        stepped = [op for op in self.later if _stepped_slice(op)]
        if stepped:
            # The eviction reads a stepped window of the PSUM tile
            # (``writer.View.step``); an op after it reads computed tiles.
            raise CannotFuse(
                f"{stepped[0].name}: a slice with a step of the matmul's "
                "result not riding its eviction, which no pass builds yet",
                not_built=True,
            )
        if any(
            _splits_last_dim(op) or op_name(op) == "slice" for op in self.later
        ):
            raise CannotFuse(
                "a view cutting the last dim of a tile the kernel computes, "
                "or a window of it, not riding the eviction",
                not_built=True,
            )
        # A part's tile lies with the result's rows on the partitions and
        # its blocks beside them (``hardware.channel_layouts``); an op
        # needing whole rows reads its rows on the partitions.
        part_ranks = {len(self.kernel.shapes[view]) for view in parts}
        if any(
            (
                op.target in ROW_OPS
                or op.target is RMS_NORM_KMAJOR
                or self.reduced(op)
            )
            and len(self.kernel.shapes[op.args[0]]) in part_ranks
            for op in self.later
        ):
            raise CannotFuse(
                "a row op or a reduction over a stacked linear's part, its "
                "blocks beside the rows",
                not_built=True,
            )
        self.batch_group = self._grouped_batch()
        self.tail_shares = self._tail_shares()
        self.stack = stack_spans(kernel, anchor)
        self.stack_windows = set()
        if self.stack is not None:
            self.stack_windows = {
                window
                for window in part_windows(kernel.ops)
                if window.args[0] is anchor
            }

    # ------------------------------------------------------------------
    # Reading the kernel
    # ------------------------------------------------------------------

    def _read_operands(self):
        """Find the buffer each operand of the matmul is read from, beneath
        the views a load folds in: a transpose (the load swaps the tile's
        last two dims) and a repeat (several grid steps read one tile,
        ``repeated_loads``).  A dequantize on the weight is an instruction
        ahead of the matmul."""
        anchor = self.anchor
        repeated = repeated_loads(load_moves(self.kernel))
        self.sources, self.transposed, self.repeat = {}, {}, {}
        self.absorbed = set()

        activation, transposed = activation_transforms(anchor.args[0])
        if anchor.args[0] in self.kernel.results:
            # The kernel also returns the operand: a pass of its own writes
            # it into the result's tile, which the matmul then reads.
            activation, transposed = anchor.args[0], False
        self._absorb(anchor.args[0], activation)
        self.sources["x"] = activation
        self.transposed["x"] = transposed
        if not transposed:
            self._read_moved_activation(activation)

        weight, transposed, repeat, dequantize = weight_transforms(
            anchor.args[1], repeated
        )
        if dequantize is not None:
            if transposed or repeat:
                raise CannotFuse(
                    "a dequantize ahead of a matmul over a transposed or "
                    "repeated weight",
                    not_built=True,
                )
            weight = anchor.args[1]
        # A weight computed from a kernel input by moves its load can do
        # (a kernel input itself is loaded, transposed or not, as it is).
        moved = (
            weight.op != "placeholder"
            and not repeat
            and dequantize is None
            and self._read_moved_weight(anchor.args[1])
        )
        if moved:
            # The load lands the matmul's operand, its last two dims swapped
            # too (``row_reorder_load``).
            weight, transposed = anchor.args[1], False
        self._absorb(anchor.args[1], weight)
        self.sources["w"] = weight
        self.transposed["w"] = transposed
        self.repeat["w"] = repeat

        bias = get_arg_value(anchor, 2, "bias", None)
        if hasattr(bias, "op"):
            if bias.op != "placeholder":
                self._read_moved_bias(bias)
            self.sources["bias"] = bias
        for name in _SCALE_KWARGS:
            value = anchor.kwargs.get(name)
            if not hasattr(value, "op"):
                continue
            source, flipped, repeat, _ = weight_transforms(value, repeated)
            self._absorb(value, source)
            self.sources[name] = source
            self.transposed[name] = flipped
            self.repeat[name] = repeat
        self.role_of = {source: role for role, source in self.sources.items()}
        if len(self.role_of) != len(self.sources):
            raise CannotFuse(
                "one buffer read as two operands of a matmul", not_built=True
            )
        returned = self.absorbed & set(self.kernel.results)
        if returned:
            names = ", ".join(sorted(node.name for node in returned))
            raise CannotFuse(
                f"{names}: a view a load folds in that the kernel also "
                "returns, which no pass writes",
                not_built=True,
            )

    def _tail_shares(self):
        """Each op behind the matmul, by name -> the elements its
        instructions run on per element of the matmul's result: an op on
        a part of a stacked linear's result (behind a ``part_windows``
        slice), or one whose result is larger (read broadcast along a new
        dim), its result's share; any other op the whole tile."""
        shapes = self.kernel.shapes
        whole = math.prod(shapes[self.anchor])
        ops = self.kernel.ops
        parted = set(part_windows(ops)) | crop_windows(ops)
        shares = {}
        for op in self.riding + self.later:
            if parted & set(op.all_input_nodes):
                parted.add(op)
            # An op of several results (a select's values and positions)
            # makes each of its values.
            size = max(
                math.prod(shapes[value]) for value in self.kernel.values_of(op)
            )
            share = 1.0
            if op in parted or size > whole:
                share = size / whole
            shares[op.name] = share
        return shares

    def _grouped_batch(self):
        """Which batch dim may the grid split into groups, and how many
        elements is a group (``MappingPoint.split_batch``)?  A dim an
        operand's load repeats over by a group (a GQA key or value, one
        head read for a group of query heads): walking a group's elements
        inside the output tiles keeps that operand's tile, and the tile of
        an input broadcast over the dim (a mask), for the whole group.

        Returns:
            ``(axis, group size)``, or ``None`` when no dim is such.
        """
        nb = self.batch_rank
        for repeat in filter(None, self.repeat.values()):
            lead = len(repeat) - 2
            for position, count in enumerate(repeat[:lead]):
                if count > 1:
                    return nb - lead + position, count
        return None

    def _read_moved_activation(self, activation):
        """Have the activation's load do the moves and the views between a
        kernel input and the matmul's ``activation`` (``load_moves``): for
        a K-major matmul a permute keeping the input's last dim last
        followed by any views -- each element stays in its row's column, so
        one access pattern lands ``[2, 640, 256]`` read as ``[640, 512]``,
        a batch of K-major token blocks side by side --; else a row reorder
        (``row_reorder_load``): a window, a pad, views of the leading dims,
        the last two dims then swapped or not, TensorE transposing a
        swapped tile as it loads.  Any other chain stays the prologue's."""
        move = load_moves(self.kernel).get(activation)
        if (
            move is None
            or self.mx
            or set(move.nodes) & set(self.kernel.results)
        ):
            # A moved value the kernel also returns stays a pass of the
            # prologue, which writes it into the result's tile.
            return
        rank = len(self.kernel.shapes[move.source])
        regrouped = (
            reads_kmajor(self.anchor)
            and move.permutation is not None
            and move.permutation[-1] == rank - 1
            and move.region is None
            and move.pad is None
            and move.repeat is None
            and move.source_shape is None
            and not any(map(is_data_move, move.views))
        )
        if not regrouped and not row_reorder_load(move, self.kernel):
            return
        self.load_moves = {activation: move}
        self.absorbed |= set(move.nodes)

    def _read_moved_weight(self, weight):
        """Have the weight's load do the moves between a kernel input and
        ``weight``, the matmul's operand (``load_moves``), when they keep
        the input's last dim in place -- a window and a reorder of the
        rows, as a head-major view of a token-major GEMM result is (MLA's
        V) -- then at most swap the last two dims (MLA's ``Kᵀ``), and do
        nothing else (``row_reorder_load``): each row of the tile the DMA
        lands is a run of the input, so one access pattern lands it, and
        TensorE does the swap.  Any other chain stays the prologue's.
        Returns whether the load does them."""
        move = load_moves(self.kernel).get(weight)
        if move is None or self.mx or not row_reorder_load(move, self.kernel):
            return False
        self.load_moves = {**self.load_moves, weight: move}
        self.absorbed |= set(move.nodes)
        return True

    def _read_moved_bias(self, bias):
        """Have the bias's load do a unit-step window of a kernel input,
        ``bias`` (a window of output features, ``narrow_to_windows``); any
        other chain stays the prologue's."""
        move = load_moves(self.kernel).get(bias)
        if (
            move is None
            or self.mx
            or move.views
            or move.permutation is not None
            or move.pad is not None
            or move.repeat is not None
            or move.region is None
            or any(step != 1 for step in move.region[2])
        ):
            return
        self.load_moves = {**self.load_moves, bias: move}
        self.absorbed |= set(move.nodes)

    def _upstream(self):
        """The values the matmul's operands are computed from, the kernel
        inputs among them, and the operands themselves."""
        upstream = set()
        for source in self.sources.values():
            upstream |= ancestors(source) | {source}
        return upstream

    def _absorb(self, argument, source):
        """Record the view ops between ``source`` and the operand
        ``argument`` as folded into the load."""
        node = argument
        while node is not source:
            self.absorbed.add(node)
            node = node.args[0]

    def _refuse_what_is_not_built(self, rest):
        """Refuse a prologue on an MX activation, which the plan leaves for
        later, and the merges the hardware allows and the builder does not
        make: a prologue input also read by an op of ``rest`` (the ops
        behind and beside the matmul), and a prologue value a load would
        have to transpose or repeat."""
        kernel = self.kernel
        if self.prologue and self.mx:
            raise CannotFuse(
                "a prologue on an MX activation (decided: Trainium README, "
                "How the IR becomes NKI)"
            )
        read_ahead = {
            operand
            for op in self.prologue
            for operand in op.all_input_nodes
            if operand.op == "placeholder" and operand not in kernel.whole
        }
        read_behind = {operand for op in rest for operand in op.all_input_nodes}
        if read_ahead & read_behind:
            raise CannotFuse(
                "a prologue input also read after the matmul", not_built=True
            )
        for move in load_moves(kernel).values():
            if move.pad is not None and move.repeat is not None:
                # A load padding a tile it also repeats over grid steps
                # (a GQA head padded to the array): the planner gives the
                # pad back to the host, as a load of a repeat does not pad.
                raise CannotFuse(
                    "a load that pads a tile it repeats", not_built=True
                )
        operands = {"x": self.anchor.args[0], "w": self.anchor.args[1]}
        for role, source in self.sources.items():
            if source.op != "placeholder" and self.transposed.get(role):
                raise CannotFuse(
                    "a computed operand a load would transpose",
                    not_built=True,
                )
            if source.op != "placeholder" and _repeats(
                operands.get(role, source), source
            ):
                # A load repeats a tile over grid steps by its access
                # pattern; a computed tile has no load to repeat it.
                raise CannotFuse(
                    "a computed operand read repeated (a GQA head)",
                    not_built=True,
                )

    def _assign_axes(self):
        """Name the grid axes -- the batch dims, then the rows, the output
        features and the reduction -- and say which each operand, the
        matmul's result and every value around it follows: the matmul's
        own from its layout (``matrix_axes``), its operands' carried back
        through the prologue, then every other value from its ops, those
        behind and beside the matmul in one walk.

        Returns:
            The ops behind and beside the matmul, among them the copy of a
            prologue value made again for them (``seed_axes_backward``).
        """
        anchor, kernel = self.anchor, self.kernel
        found = matrix_axes(anchor, kernel.shapes)
        self.batch_rank = len(found.batch)
        self.m_axis, self.n_axis, self.k_axis = found.m, found.n, found.k
        self.axes[anchor.args[0]] = found.activation
        self.axes[anchor.args[1]] = found.weight
        self.axes[anchor] = found.result
        operands = list(anchor.args[:2])
        # A bias read through a window its load takes runs along the
        # output features (``_read_moved_bias``).
        bias = self.sources.get("bias")
        if bias in self.load_moves:
            self.axes[bias] = (found.n,)
            operands.append(bias)
        # Through the views a load folds in too, which give the kernel
        # input under them axes for any other op that reads it.
        crossed = [*self.prologue, *self.absorbed]
        for operand in operands:
            seed_axes_backward(
                kernel, operand, crossed, self.axes, self.whole_axes
            )
        # A value read with two tile maps was made again on the way.
        upstream = self._upstream()
        self.prologue = [
            op
            for op in kernel.ops
            if op in upstream and op not in self.absorbed
        ]

        def rest():
            return [
                op
                for op in kernel.ops
                if op not in upstream
                and op is not anchor
                and op not in self.absorbed
            ]

        assign_axes(kernel, self.prologue, self.axes, self.whole_axes)
        assign_axes(kernel, rest(), self.axes, self.whole_axes)
        # The walk makes a prologue value again for an op behind or beside
        # the matmul that reads it with another tile map: the copy is
        # computed there too.
        return rest()

    def _riding(self, tail):
        """The ops of ``tail`` that run as the move out of PSUM: the
        elementwise ops and views from its head, each reading a value the
        pass makes, up to the first op that combines parts of a stack one
        after another that different evictions read, that needs a whole row,
        a reduction, or a swap of the result's last two dims that the next
        op does not undo, which TensorE transposes in a pass of its own, a
        view cutting the result's last dim (``_splits_last_dim``), or a
        slice stepping along another dim than the last. A ``quantize_mx``
        rides when its blocks lie along the free dim, the result's last."""
        kernel = self.kernel
        made = {self.anchor}
        riding = []
        undoing = None
        # The parts of a stack one after another (windows of the result
        # along its features) each op reads; a result wider than one
        # eviction leaves PSUM a part at a time.
        windows = [
            window
            for window in part_windows(kernel.ops)
            if window.args[0] is self.anchor
        ]
        evicted = self.config.moving_free_max
        if writes_transposed(self.anchor):
            evicted = self.config.partitions
        extent = kernel.shapes[self.anchor][_feature_dim(self.anchor)]
        reached = {window: {window} for window in windows}
        for position, op in enumerate(tail):
            last = position == len(tail) - 1
            if not any(operand in made for operand in op.all_input_nodes):
                break
            parts = set().union(
                *(reached.get(node, set()) for node in op.all_input_nodes)
            )
            if len(parts) > 1 and extent > evicted:
                # It combines parts different evictions read: it runs on
                # the evicted result, after the move out of PSUM.
                break
            if parts:
                reached[op] = parts
            if op.target in ROW_OPS or op.target is RMS_NORM_KMAJOR:
                break
            if self.reduced(op):
                break
            if _splits_last_dim(op) and not self._parts_view(op):
                # The writer holds a tile's last dim on the free axis.
                break
            if _stepped_slice(op) and not _steps_last_dim(op):
                # A stepped window is one of a tile's last dim alone
                # (``writer.View.step``).
                break
            if swaps_last_two_dims(op):
                # A swap rides only when the next op undoes it: the move
                # out of PSUM keeps each element on its partition.
                if undoing is not None and op.args[0] is undoing:
                    undoing = None
                elif (
                    not last
                    and swaps_last_two_dims(tail[position + 1])
                    and tail[position + 1].args[0] is op
                ):
                    undoing = op
                else:
                    break
            if op.target is QUANTIZE_MX:
                rank = len(kernel.shapes[op.args[0]])
                blocked = {axis % rank for axis in get_arg_value(op, 2, "axes")}
                if not last or blocked != {rank - 1}:
                    break
            riding.append(op)
            made |= set(kernel.values_of(op))
        return riding

    @functools.cached_property
    def slice_kinds(self):
        """``TrainiumPlanner.slice_kinds``, and the windows of the matmul's
        result: a part of a stacked linear's (``part_windows``), a crop
        (``crop_windows``) and, for a GEMM's eviction alone, a stepped
        window riding it (``bufferize.gemm._sliced``)."""
        kinds = dict(super().slice_kinds)
        ops = self.kernel.ops
        kinds.update(dict.fromkeys(part_windows(ops), STACK_PART))
        kinds.update(dict.fromkeys(crop_windows(ops), CROP))
        # A conv's or a block GEMM's eviction reads no stepped window.
        if type(self) is TrainiumMatrixPlanner:
            kinds.update(
                dict.fromkeys(
                    (op for op in self.riding if _stepped_slice(op)),
                    STEPPED_EVICTION,
                )
            )
        return kinds

    def window_is_run(self, window):
        """``PassPlanner.window_is_run``: not a part of a stack one after
        another (``stack_windows``): a tile cutting the stack's features
        holds each part's share of them side by side
        (``bufferize.gemm.load_parts``), so a part returned bare is tiled
        as an op on it is, its share of each tile."""
        return window not in self.stack_windows

    def _refuse_parts_across_runs(self, tile):
        """Refuse a tiling of a stack one after another (a window of the
        matmul's result along its features, read apart) that its tile
        cannot hold as the gathering load lands it (``load_parts``): each
        part's share of the tile's features side by side, so each share
        must be whole elements, a weight read without moves, and, of a
        result stored transposed (``"kx"``, the features on the
        partitions), each share starting on a run of the partitions' first:
        the part's own tile starts on partition 0, and no engine moves
        values across the partitions.

        Raises:
            CannotFuse: Such a tiling.
        """
        windows = _feature_windows(self.kernel, self.anchor)
        if not windows:
            return
        extent = self.kernel.shapes[self.anchor][_feature_dim(self.anchor)]
        rows = tile.sizes[self.n_axis]
        if rows == extent:
            shares = [end - start for start, end in windows]
        else:
            if self.anchor.args[1] in self.load_moves or self.transposed.get(
                "w"
            ):
                raise CannotFuse(
                    "a stack one after another tiled over its features, its "
                    "weight read through moves",
                    not_built=True,
                )
            if self.stack is None:
                raise CannotFuse(
                    "a tile holding a share of windows of a matmul's "
                    "result that are no stack one after another",
                    not_built=True,
                )
            if any((end - start) * rows % extent for start, end in windows):
                raise CannotFuse(
                    "a tile holding no whole share of each part of a stack "
                    "one after another",
                    not_built=True,
                )
            shares = [(end - start) * rows // extent for start, end in windows]
        if not writes_transposed(self.anchor):
            return
        first = 0
        for share in shares:
            if first % self.config.partitions:
                raise CannotFuse(
                    f"a part from row {first} of a tile with its features "
                    "on the partitions",
                    not_built=True,
                )
            first += share

    def _parts_chain(self):
        """The views reading a stacked linear's parts apart: each view of
        the matmul's result into its parts' blocks (``_parts_view``), the
        windows of it (``part_windows``) and each view of a window."""
        windows = part_windows(self.kernel.ops)
        chain = {window.args[0] for window in windows}
        chain = {view for view in chain if self._parts_view(view)}
        windows = {window for window in windows if window.args[0] in chain}
        merged = {
            reader
            for window in windows
            for reader in self.kernel.readers(window)
            if op_name(reader) in ("view", "reshape")
        }
        return chain | windows | merged

    def _parts_view(self, view):
        """Whether ``view`` splits the matmul's result's last dim into the
        blocks of a stacked linear's interleaved parts, read only one part
        at a time (``part_windows``), and a PSUM bank's columns hold whole
        blocks: each slice the builder evicts then holds every part's
        block, a run of its columns each."""
        block = self.kernel.shapes[view][-1]
        readers = self.kernel.readers(view)
        windows = part_windows(self.kernel.ops)
        return (
            view.args[0] is self.anchor
            and self.config.moving_free_max % block == 0
            and bool(readers)
            and all(reader in windows for reader in readers)
        )

    # ------------------------------------------------------------------
    # Tilings
    # ------------------------------------------------------------------

    def axis_multiples(self, extents, windowed=()):
        """``PassPlanner.axis_multiples``, and the reduction's tile holds
        whole microscaling blocks of the matrix op's operands, whose scales
        hold one element per block."""
        multiples = super().axis_multiples(extents, windowed)
        block = self.anchor.kwargs.get("block_size") or 1
        multiples[self.k_axis] = math.lcm(multiples[self.k_axis], block)
        return multiples

    def tiling_key(self, tiling):
        if isinstance(tiling, GridTiling):
            return tiling
        loops = (Loop.OX, Loop.OC, Loop.IC)
        return (
            tuple(total_extent(tiling, loop, 2) for loop in loops),
            tuple(tiling.loop_blockings[loop][3] for loop in loops),
            self._l3_order(tiling),
            tiling.split_batch,
        )

    def _l3_order(self, mapping):
        """The order ``mapping`` loops the rows and the output features in,
        outermost first; the canonical one before the search has ordered
        them."""
        if mapping.loop_orders is None:
            return GEMM_L3_ORDER
        return l3_order(mapping, False)

    def extents(self):
        """The untiled ``(batch dims, rows, output features, reduction)``."""
        anchor, kernel = self.anchor, self.kernel
        batch = kernel.shapes[anchor][: self.batch_rank]
        activation = kernel.shapes[anchor.args[0]]
        rows, reduction = activation[-2:]
        if reads_kmajor(anchor):
            reduction, rows = activation[-2:]
        logical = kernel.shapes[anchor][-2:]
        features = logical[0] if writes_transposed(anchor) else logical[1]
        return tuple(batch), rows, features, reduction

    def grid_limits(self, lanes):
        """What the grid search may cut a matrix-vector kernel into:
        ``(rows, reduction, output features)``, each tile whole blocks."""
        batch, rows, features, reduction = self.extents()
        multiples = self.axis_multiples(batch + (rows, features, reduction))
        m, n, k = self.m_axis, self.n_axis, self.k_axis
        return GridLimits(
            (rows, reduction, features),
            (multiples[m], multiples[k], multiples[n]),
        )

    def constraint(self):
        """The ``TileConstraint`` the matrix search runs under: each loop's
        tile a whole number of the blocks its values hold."""
        batch, rows, features, reduction = self.extents()
        multiples = self.axis_multiples(batch + (rows, features, reduction))
        loops = {
            self.m_axis: Loop.OX,
            self.n_axis: Loop.OC,
            self.k_axis: Loop.IC,
        }
        pairs = tuple(
            sorted(
                (loop, multiples[axis])
                for axis, loop in loops.items()
                if multiples[axis] > 1
            )
        )
        return TileConstraint(multiple=pairs) if pairs else None

    def tile(self, tiling):
        """The kernel's tile: each batch dim one element at a time, then
        the rows, the output features and the reduction, as a grid over
        ``(rows, reduction, features)`` or a matrix mapping cuts them.  A
        mapping splitting the batch (``MappingPoint.split_batch``) walks
        the elements of a group of the grouped batch dim
        (``batch_group``) between the output tiles and the reduction, the
        dim's grid index their group's and theirs flattened."""
        batch, rows, features, reduction = self.extents()
        nb = self.batch_rank
        split = False
        if isinstance(tiling, GridTiling):
            tile_m, tile_k, tile_n = tiling.tile_sizes
            order = GEMM_L3_ORDER
        else:
            tile_m = total_extent(tiling, Loop.OX, 2)
            tile_n = total_extent(tiling, Loop.OC, 2)
            tile_k = total_extent(tiling, Loop.IC, 2)
            order = self._l3_order(tiling)
            split = tiling.split_batch
        counts = {"M": rows // tile_m, "N": features // tile_n}
        batch_grid, batch_dims, group = tuple(batch), tuple(range(nb)), ()
        if split:
            axis, size = self.batch_group
            batch_grid = (
                batch_grid[:axis]
                + (batch[axis] // size,)
                + batch_grid[axis + 1 :]
            )
            batch_dims = (
                batch_dims[:axis] + ((axis, nb + 2),) + batch_dims[axis + 1 :]
            )
            group = (size,)
        grid = (
            batch_grid
            + tuple(counts[d] for d in order)
            + group
            + (reduction // tile_k,)
        )
        grid_m, grid_n = (nb + order.index(d) for d in GEMM_L3_ORDER)
        return Tile(
            batch + (rows, features, reduction),
            (1,) * nb + (tile_m, tile_n, tile_k),
            batch_dims + (grid_m, grid_n, nb + 2 + len(group)),
            grid,
        )

    def matmul_tile(self, tile):
        """``(rows, reduction, output features)`` of one step's matmul."""
        return tuple(
            tile.sizes[axis] for axis in (self.m_axis, self.k_axis, self.n_axis)
        )

    # ------------------------------------------------------------------
    # The operands' tiles
    # ------------------------------------------------------------------

    def lands_as_vector(self, tile):
        """Whether a row-major activation lands K-major as the vector it
        is, by DMA and with no transpose: a one-row tile loaded from
        DRAM."""
        if self.mx or reads_kmajor(self.anchor):
            return False
        rows = tile.sizes[self.m_axis]
        return rows == 1 and self.sources["x"].op == "placeholder"

    def needs_transposes(self, tile):
        """Whether TensorE transposes the activation tile ahead of the
        matmuls: a row-major one that does not land as a vector."""
        if self.mx or reads_kmajor(self.anchor):
            return False
        return not self.lands_as_vector(tile)

    def spec_of_input(self, placeholder, tile):
        """The tile spec of kernel input ``placeholder``: a matmul operand's
        (``_operand_spec``), else the shared one; an input tiled as the
        matmul's result though narrower (``tile_of``) is loaded padded at
        no offset, its last block clipped to the input (``bounds``)."""
        role = self.role_of.get(placeholder)
        if role is not None:
            return self._operand_spec(placeholder, role, tile)
        spec = self.input_spec(placeholder, tile)
        aligned = self.crop_aligned
        if placeholder not in aligned or tile.count(self.n_axis) == 1:
            return spec
        shape = tuple(self.kernel.shapes[placeholder])
        return replace(spec, pad=(0,) * len(shape), pad_value=0.0, bounds=shape)

    def _operand_spec(self, placeholder, role, tile):
        """The tile of one operand of the matmul: its batch dims one
        element each, broadcast where it has one for many, and its matrix
        dims in the order the matmul reads them."""
        anchor, kernel = self.anchor, self.kernel
        m, n, k = self.m_axis, self.n_axis, self.k_axis
        block = anchor.kwargs.get("block_size") or 1
        sizes = {axis: tile.sizes[axis] for axis in (m, n, k)}
        transposed = self.transposed.get(role, False)
        if role == "bias":
            dims = (n,)
        elif role == "x" and self.mx:
            # An MX activation keeps its rows on the partitions.
            dims = (m, k)
        elif role == "x":
            dims = (k, m) if reads_kmajor(anchor) else (m, k)
            if self.lands_as_vector(tile):
                dims, transposed = (k, m), not transposed
        elif role == "input_scale":
            dims = (m, k)
            sizes[k] //= block
        elif role == "weight_scale":
            dims = (k, n)
            sizes[k] //= block
        else:
            dims = (k, n)
        trailing = tuple(sizes[axis] for axis in dims)

        shape = kernel.shapes[placeholder]
        lead = len(shape) - len(trailing)
        nb = self.batch_rank
        batch_dims = tuple(range(nb - lead, nb))
        broadcast = tuple(
            shape[i] == 1 and tile.extents[axis] != 1
            for i, axis in enumerate(batch_dims)
        )
        spec = InputSpec(
            (1,) * lead + trailing,
            tuple(tile.grid_dims[axis] for axis in batch_dims + dims),
            broadcast + (False,) * len(trailing),
            name=kernel.names[placeholder],
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )
        if transposed:
            spec.permutation = tuple(last_two_swapped(len(spec.tile_sizes)))
        spec.repeat = self.repeat.get(role)
        return spec

    # ------------------------------------------------------------------
    # Passes
    # ------------------------------------------------------------------

    def _begin(self):
        super()._begin()
        # The running sum of a split reduction, and the PSUM box it is
        # kept in.
        self._sum, self._sum_box = Token(RESULTS), None

    def fixed_buffers(self, tile):
        fixed = super().fixed_buffers(tile)
        if self._sum_box is not None:
            fixed[self._sum] = self._sum_box
        return fixed

    def record(self, drafts, passes, tile):
        """``TrainiumPlanner.record``, and the ``MatmulPlan`` of the matmul's
        passes: each round's ops and operands as its pass names them, how
        each operand lands, the stack, the crops and, for a GEMM, the
        result tile and the eviction width."""
        plan = super().record(drafts, passes, tile)
        found = _matmul_rounds(passes)
        rounds = tuple(
            _matmul_round(index, kernel_pass, anchor)
            for index, kernel_pass, anchor in found
        )
        _, finishing, _ = found[-1]
        placed = {key for key, _ in finishing.scratch}
        steps = [
            value
            for _, value, cond_fn in finishing.guards
            if cond_fn is operator.eq
        ]
        transposes = TRANSPOSES in placed
        result_tile = evict_width = None
        views = ()
        if not is_conv2d(self.anchor):
            result_tile = self._result_tile(rounds[-1], transposes)
            # Every round slices the result as the finishing one does, so
            # each slice sums in the same PSUM bank.
            riding = [
                op
                for _, kernel_pass, anchor in found
                for op in _riding(kernel_pass, anchor)
            ]
            views = tuple(
                tuple(op.args[1])
                for op in riding
                if op_name(op) in ("view", "reshape")
            )
            evict_width = _evict_width(
                self.config.moving_free_max, riding, result_tile[-1]
            )
        # The finishing round's pass holds the ops riding the eviction, each
        # under its kernel op's name.
        position = {
            node.name: at for at, node in enumerate(finishing.graph.nodes)
        }
        crops = {}
        for crop in crop_windows(self.kernel.ops):
            end = get_arg_value(crop, 3, "end", None)
            if end is not None and crop.name in position:
                crops[position[crop.name]] = end
        matmul = MatmulPlan(
            rounds=rounds,
            reduction_steps=steps[0] + 1 if steps else 1,
            transposes_activation=transposes,
            stack=self.stack,
            stack_windows=tuple(
                sorted(
                    position[window.name]
                    for window in self.stack_windows
                    if window.name in position
                )
            ),
            crops=crops,
            result_tile=result_tile,
            evict_views=views,
            evict_width=evict_width,
        )
        return replace(plan, matmul=matmul)

    def _result_tile(self, finishing, transposes):
        """The matmul's result tile as PSUM holds it, read off the operand
        tiles of the ``finishing`` round: ``[rows, cols]`` behind the batch
        dims, ``[cols, rows]`` when stored transposed; the rows the
        activation's last dim when it lands K-major (``transposes`` false,
        not MX), else its second-last."""
        weight = finishing.operands["w"].tile_sizes
        activation = finishing.operands["x"].tile_sizes
        kmajor = not self.mx and not transposes
        rows = activation[-1] if kmajor else activation[-2]
        batch = (1,) * max(len(weight) - 2, len(activation) - 2)
        cols = weight[-1]
        if writes_transposed(self.anchor):
            return batch + (cols, rows)
        return batch + (rows, cols)

    def drafts(self, tile):
        self._refuse_row_broadcast_prologue(tile)
        self._refuse_parts_across_runs(tile)
        self._refuse_activation_read_across_contraction(tile)
        k_dim = tile.grid_dims[self.k_axis]
        rounds = tile.grid[k_dim]
        last = (guard(k_dim, rounds - 1, operator.eq),) if rounds > 1 else ()
        ops = [
            *self.prologue,
            *self.later,
            *(op for c in self.beside for op in c),
        ]
        cats = [op for op in ops if op_name(op) == "cat"]
        ahead = [op for op in self.prologue if op not in cats]
        drafts = self._drafts(tile, k_dim, rounds, last, ahead)
        # A cat ahead of, behind or beside the matmul is the buffer its
        # pieces are written and loaded into (``_join_on_chip``).
        for cat in cats:
            self._join_on_chip(cat, drafts, tile)
        return drafts

    def _drafts(self, tile, k_dim, rounds, last, ahead):
        """``drafts``' passes, the prologue's ops ``ahead`` of the matmul
        and the ops beside and behind it, but their cats."""
        prologue = self.instruction_drafts(ahead, tile)
        for chain in self.beside:
            guards = self.beside_guards(chain, tile)
            chain = [op for op in chain if op_name(op) != "cat"]
            prologue += self.instruction_drafts(chain, tile, guards=guards)
        later = [op for op in self.later if op_name(op) != "cat"]
        later = self.instruction_drafts(later, tile, guards=last)
        others = [
            spec for draft in prologue + later for _, spec in draft.regions
        ]
        regions = self._matmul_regions(tile, rounds > 1, others)
        finish = self._round_draft(tile, last, regions, rounds == 1, True)
        if rounds == 1:
            return prologue + [finish] + later
        self._sum_box = dict(regions)[RESULTS]
        first = (guard(k_dim, 0, operator.eq),)
        between = (
            guard(k_dim, 0, operator.gt),
            guard(k_dim, rounds - 1, operator.lt),
        )
        matmuls = [self._round_draft(tile, first, regions, True, False)]
        if rounds > 2:
            matmuls.append(
                self._round_draft(tile, between, regions, False, False)
            )
        return prologue + matmuls + [finish] + later

    def _refuse_activation_read_across_contraction(self, tile):
        """Refuse a ``tile`` cutting the contraction of a matmul storing its
        result transposed (``"cx,ck->kx"``) when an op riding it reads the
        matmul's own activation (``x + rot(x)``): the op reads it from the
        activation's tile, a window of it per tile of the output features
        (``bufferize.gemm.SliceTail``), which only a tile holding the whole
        contraction has.

        Raises:
            CannotFuse: ``tile`` makes such a read.
        """
        if not writes_transposed(self.anchor):
            return
        kernel, activation = self.kernel, self.sources["x"]
        reads = any(
            kernel.input_reads.get(operand, operand) is activation
            for op in self.riding
            for operand in op.all_input_nodes
        )
        held = tile.sizes[self.k_axis] == tile.extents[self.k_axis]
        if reads and not held:
            raise CannotFuse(
                "an op riding a matmul stored transposed reads its "
                "activation under a tile cutting the contraction",
                not_built=True,
            )

    def _refuse_row_broadcast_prologue(self, tile):
        """Refuse a ``tile`` under which a prologue op reads a kernel input
        of several rows broadcast along more rows of its result (lfm3's
        per-head gate ``[heads, 1, T]`` times the ``[heads, D, T]``
        attention output): the GEMM kernel's tiles lie on their own rows,
        and VectorE reads an operand on the partitions it computes on.  A
        kernel of vector ops reads such an operand at another tiling.

        Raises:
            CannotFuse: ``tile`` makes such a read.
        """
        kernel = self.kernel
        for op in self.prologue:
            if not computes(op):
                continue
            result = kernel.values_of(op)[-1]
            out_rows = rows_cols(self.tile_of(result, tile))[0]
            for operand in op.all_input_nodes:
                if operand.op != "placeholder" or operand in kernel.whole:
                    continue
                rows = rows_cols(self.tile_of(operand, tile))[0]
                if 1 < rows < out_rows:
                    raise CannotFuse(
                        f"{op.name} reads {operand.name} broadcast along the "
                        "rows of a GEMM's prologue; not built",
                        not_built=True,
                    )

    @functools.cached_property
    def crop_aligned(self):
        """The values tiled along the output features as the matmul's
        result is, though narrower (``tile_of``): each crop of the result
        (``crop_windows``), the values behind it of the crop's width, and
        the kernel inputs of that width they read, loaded plain, by the dim
        holding the features.  An input of the crop's width that a load
        moves is ``None``: no tile of it is built.  Found once, the first
        time a tiling asks, after the planner assigned the axes."""
        kernel = self.kernel
        found = {}
        for crop in crop_windows(kernel.ops):
            width = kernel.shapes[crop][-1]
            behind, frontier = {crop}, [crop]
            while frontier:
                for user in frontier.pop().users:
                    if user in kernel.ops and user not in behind:
                        behind.add(user)
                        frontier.append(user)
            operands = {
                operand
                for op in behind
                for operand in op.all_input_nodes
                if operand.op == "placeholder" and operand not in kernel.whole
            }
            for value in behind | operands:
                shape = kernel.shapes.get(value)
                axes = self.axes.get(value)
                if not shape or shape[-1] != width or axes[-1] != self.n_axis:
                    continue
                plain = (
                    value.op != "placeholder" or value not in self.load_moves
                )
                found[value] = len(shape) - 1 if plain else None
        return found

    def tile_of(self, value, tile):
        """``PassPlanner.tile_of``; under a tile cutting the output
        features, a value tiled as the matmul's result is (``crop_aligned``)
        takes the result's tile along them, so each tile of a crop is the
        result's tile at the same columns; the last runs past the crop's
        end, stored cut (``bufferize.gemm.cropped_stores``) and loaded
        clipped to the input (``spec_of_input``).

        Raises:
            CannotFuse: Such a value is an input a load moves, whose cut
                load is not built.
        """
        aligned = self.crop_aligned
        if value not in aligned or tile.count(self.n_axis) == 1:
            return super().tile_of(value, tile)
        dim = aligned[value]
        if dim is None:
            raise CannotFuse(
                f"{value.name}: an input of a crop's width its load moves, "
                "tiled past its end",
                not_built=True,
            )
        held = []
        for d, (size, axis) in enumerate(
            zip(self.kernel.shapes[value], self.axes[value])
        ):
            if d == dim:
                held.append(tile.sizes[self.n_axis])
            elif axis is None or size == 1 or not isinstance(axis, int):
                held.append(size)
            else:
                held.append(size * tile.sizes[axis] // tile.extents[axis])
        return tuple(held)

    def _round_draft(self, tile, guards, regions, starts, finishes):
        """The pass of the reduction's rounds that ``guards`` name: the
        matmul, the add of its product to the sum PSUM keeps unless the
        round ``starts`` the sum -- the two one ``matmul_accumulate``,
        which the pass records -- and, on the round that ``finishes`` it,
        the ops riding the result out of PSUM.  A round that does not
        finish the sum writes it back to PSUM.

        Args:
            tile: The tiling.
            guards: The grid steps of the rounds.
            regions: The matmul's regions (``_matmul_regions``).
            starts: The rounds hold the reduction's first.
            finishes: The rounds hold its last.
        """
        anchor = self.anchor
        riding = self.riding if finishes else []
        draft = self._instruction([anchor] + riding, tile, guards)
        roles = self.role_of_argument
        draft.reads = [
            self.sources[roles[value]] if value in roles else value
            for value in draft.reads
        ]
        kept = anchor
        if not starts:
            # Only the round that starts the sum adds the bias.
            arguments, kwargs = self.restate(anchor, tile)
            kwargs.pop("bias", None)
            bias = self.sources.get("bias")
            read_behind = {
                operand for op in riding for operand in op.all_input_nodes
            }
            if bias not in read_behind:
                draft.reads = [v for v in draft.reads if v is not bias]
            draft.read(self._sum)
            product = Token("product")
            kept = anchor if finishes else Token("sum")
            draft.steps[:1] = [
                Call(
                    anchor.target,
                    self.unbiased(arguments),
                    kwargs,
                    product,
                    anchor,
                ),
                Call(ACCUMULATE, (product, self._sum), {}, kept),
            ]
            # TensorE adds each product to the sum as it writes it (its
            # ``matmul_accumulate``): a K-major or MX matmul with no bias,
            # as these rounds' are.
        engines = tuple(
            dict.fromkeys(e for op in riding for e in op_engines(op))
        )
        if finishes:
            draft.units = ("tensor",) + (engines or ("vector",))
        else:
            draft.writes = [(kept, self._sum)]
            draft.units = ("tensor",)
        # The matmuls read their operands while the pieces are moved out.
        draft.in_place = False
        draft.regions = regions
        return draft

    def unbiased(self, arguments):
        """The matmul's ``arguments`` (``restate``'s) without its bias, as a
        round of a split reduction after the first calls it: its
        operands."""
        return tuple(arguments[:2])

    @functools.cached_property
    def role_of_argument(self):
        """Each tensor argument of the matmul -> its role."""
        anchor = self.anchor
        arguments = {anchor.args[0]: "x", anchor.args[1]: "w"}
        for name in _SCALE_KWARGS:
            value = anchor.kwargs.get(name)
            if hasattr(value, "op"):
                arguments[value] = name
        return arguments

    def regions(self, group, tile):
        """``TrainiumPlanner.regions``; the matmul's pass names its own
        (``_matmul_regions``).

        Raises:
            CannotFuse: A pass after the matmul's sums every row of a tile,
                or reduces groups of rows of a value the kernel computes
                (``row_groups``), which only a vector kernel builds (on
                TensorE).
        """
        if self.anchor in group:
            return ()
        shapes = self.kernel.shapes
        for op in group:
            if op not in shapes:
                continue
            if sums_rows(op, shapes[op.args[0]]):
                raise CannotFuse(
                    f"{op.name}: a sum of every row in a GEMM's kernel",
                    not_built=True,
                )
            if op.args[0].op != "placeholder" and row_groups(
                op, shapes[op.args[0]]
            ):
                raise CannotFuse(
                    f"{op.name}: a reduction of groups of rows in a GEMM's "
                    "kernel",
                    not_built=True,
                )
        return super().regions(group, tile)

    def _matmul_regions(self, tile, split, others):
        """The buffers the matmul's instructions use beside its operands,
        as ``Draft.regions``.

        In PSUM: ``results``, the products -- a split reduction's running
        sum on a bank per 128 rows and 512 columns, else ``ACCUMULATORS``
        rotating tiles as wide as the columns, up to a bank (a whole bank
        when the activation lands K-major, whose slices may run over the
        rows); ``transposes``, a row-major activation's TensorE transposes,
        two tiles of half a bank, its blocks of 128 contraction columns
        stacked; and the box of each transposing load TensorE runs
        (``lands_on_tensor_engine``): ``TRANSPOSE_TILES`` tiles of as many
        128-row blocks side by side as an even share of what the others
        leave holds, up to a bank.

        In SBUF: a row-major activation's ``transposed`` tile ``[depth,
        128]``; each such load's staging slots, the tile as stored; the
        regions the riding ops compute in on each 512-column slice; and,
        with a bias, a ones row of a slice's columns, which a slice's first
        matmul adds the bias by.

        Raises:
            CannotFuse: A transposing load's share of PSUM holds no block,
                or a riding view's slices (``row_step``) of a result of
                more rows than the partitions cross a run of them.
        """
        kernel, config, anchor = self.kernel, self.config, self.anchor
        p, free = config.partitions, config.moving_free_max
        rows, depth, cols = self.matmul_tile(tile)
        psum_rows, psum_cols = rows, cols
        if writes_transposed(anchor):
            psum_rows, psum_cols = cols, rows
        transposes = self.needs_transposes(tile)

        # The riding ops run on a slice's columns, or, behind a stacked
        # linear's parts view, on a part's share of them; a result stored
        # transposed holds its parts in runs of rows, each on all of the
        # slice's columns.  A tile of a stack one after another holds each
        # part's share of its columns side by side (``load_parts``), so a
        # slice holds a run of a part up to that share, or the whole slice.
        shapes = kernel.shapes
        shares = {1}
        if not writes_transposed(anchor):
            shares = {
                math.prod(shapes[op]) / math.prod(shapes[anchor])
                for op in self.riding
                if computes(op)
            } or {1}
        one_after_another = bool(self.stack_windows)
        evict = set()
        for width in extents(psum_cols, free):
            for share in shares:
                cols = math.ceil(width * share)
                if one_after_another:
                    cols = min(width, math.ceil(psum_cols * share))
                evict |= chain_tiles(self.riding, cols)
        ones = set()
        bias = self.sources.get("bias")
        if bias is not None:
            ones = {("one", free, kernel.dtypes[bias], 1, SRAM)}
        regions = list(
            as_regions(
                scratch_regions(EVICT_GROUP, evict)
                + scratch_regions(PRODUCT_GROUP, ones)
            )
        )

        views = [
            tuple(self.tile_of(op, tile))
            for op in self.riding
            if op_name(op) in ("view", "reshape")
        ]
        step = row_step(psum_rows, psum_cols, views)
        if psum_rows > p and p % step:
            # A slice from row ``step`` on would lie across two runs of the
            # partitions in the SBUF tiles it is written to.
            raise CannotFuse(
                f"{anchor.name}: slices of {step} rows of a riding view "
                f"over {psum_rows} rows, crossing runs of {p} partitions",
                not_built=True,
            )
        # A pair of an interleaved stack's parts, a run of the partitions
        # each, is evicted from one PSUM tile (``run_groups``).
        group = 1
        if writes_transposed(anchor):
            group = run_groups(psum_rows, psum_cols, views)
        if split:
            banks = math.ceil(psum_rows / step) * math.ceil(psum_cols / free)
            results = ScratchSpec(
                (p * group, free), F32, banks // group, LOCAL, RESULTS
            )
        else:
            width = min(psum_cols, free) if transposes else free
            # As many banks as one-run accumulators take.
            results = ScratchSpec(
                (p * group, width),
                F32,
                max(1, ACCUMULATORS // group),
                LOCAL,
                RESULTS,
            )
        regions.append((RESULTS, results))
        if transposes:
            source = self.sources["x"]
            dtype, logical = kernel.dtypes[source], kernel.logical[source]
            bits = get_dtype_width(logical or dtype)
            blocks = half_bank_blocks(config, bits)
            regions += [
                (
                    TRANSPOSES,
                    ScratchSpec(
                        (blocks * p, p), dtype, 2, LOCAL, TRANSPOSES, logical
                    ),
                ),
                (
                    TRANSPOSED,
                    ScratchSpec(
                        (depth, min(p, rows)),
                        dtype,
                        ACTIVATION_SLOTS,
                        SRAM,
                        TRANSPOSED,
                        logical,
                    ),
                ),
            ]
        return tuple(regions) + self._load_regions(tile, regions, others)

    def _load_regions(self, tile, regions, others):
        """The staging slots and the PSUM box of each operand a load
        transposes on TensorE, which the builder finds by their keys
        (``MatmulRound.staged_loads``).

        Args:
            tile: The tiling.
            regions: The matmul's other regions.
            others: The regions of the kernel's other passes.
        """
        config = self.config
        p = config.partitions
        loads = []
        for role, load_role in _LOAD_ROLES.items():
            source = self.sources[role]
            if source in self.load_moves:
                spec = self.load_move_spec(source, tile)
            elif source.op == "placeholder":
                spec = self._operand_spec(source, role, tile)
            else:
                continue
            order = spec.permutation
            if order is not None and order[-1] != len(order) - 1:
                loads.append((load_role, role, spec))
        if not loads:
            return ()
        boxes = [spec for _, spec in regions] + list(others)
        used = [
            (spec.shape, 8 * spec.dtype.itemsize, spec.num_slots)
            for spec in boxes
            if spec.space == LOCAL
        ]
        share = (config.psum_bytes - psum_bytes(config, used)) // len(loads)
        found = []
        for load_role, role, spec in loads:
            landed = tuple(spec.tile_sizes)
            if self.mx or not lands_on_tensor_engine(
                math.prod(landed[:-2]), landed[-1]
            ):
                # The DMA transposes it: an MX tile into the layout the
                # matmul reads, any other element by element.
                continue
            bits = spec_bits(spec)
            block = p * max(bits, 16) // 8
            blocks = (
                min(config.psum_bank_bytes, share // TRANSPOSE_TILES) // block
            )
            if blocks < 1:
                raise CannotFuse(
                    "PSUM holds no block of an operand loaded transposed "
                    f"(Trn2 PSUM: {config.psum_banks} banks of "
                    f"{config.psum_bank_bytes} bytes a partition, "
                    "TrainiumConfig)"
                )
            stored = landed[:-2] + (landed[-1], landed[-2])
            # ``place`` gives the staging the operand's slots.
            staging = ScratchSpec(
                stored,
                spec.dtype,
                space=SRAM,
                name=LOAD_STAGING[load_role],
                logical_dtype=spec.logical_dtype,
            )
            box = ScratchSpec(
                (p, blocks * p),
                spec.dtype,
                TRANSPOSE_TILES,
                LOCAL,
                load_role,
                spec.logical_dtype,
            )
            found += [(staging.name, staging), (box.name, box)]
        return tuple(found)

    def restate(self, op, tile):
        if op is not self.anchor:
            return super().restate(op, tile)
        # The matmul reads its operands' buffers, beneath the views their
        # loads fold in.
        anchor = self.anchor
        arguments = [self.sources["x"], self.sources["w"]]
        if len(anchor.args) > 2:
            arguments.append(self.sources.get("bias", anchor.args[2]))
        kwargs = dict(anchor.kwargs)
        for name in _SCALE_KWARGS + ("bias",):
            if name in kwargs and name in self.sources:
                kwargs[name] = self.sources[name]
        if self.lands_as_vector(tile):
            layout = gemm_layout(anchor)
            kwargs["layout"] = str(layout._replace(activation="cx"))
        return tuple(arguments), kwargs
