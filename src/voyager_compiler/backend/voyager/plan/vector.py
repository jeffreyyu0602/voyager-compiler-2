"""Voyager's pass lists: how a kernel splits into hardware passes.

A ``Planner`` holds what every Voyager kernel shares -- how a chain of ops
splits into launches of the vector pipeline (``stages``) and how a
reduction folds -- on top of the shared ``PassPlanner``, which keeps each
value that crosses passes and turns a draft into a ``Pass``.
``VectorPlanner`` is the kernel with no producing unit ahead of the vector
unit, ``PoolPlanner`` the one a pool opens.  The matrix-class kernels are
in ``matrix.py``.
"""

import math
import operator
from dataclasses import dataclass, field, replace

import torch

from voyager_compiler.codegen.node_info import (
    PERMUTE_OP_NAMES,
    group_norm_groups,
    is_elementwise_node,
    is_nop,
    is_pooling,
    is_reduction,
    is_scalar_work,
    is_view,
    is_window,
    window_step,
    keeps_dims,
    moved_dims,
    op_name,
    permutation,
    reduced_dims,
)
from voyager_compiler.codegen.tiling import (
    AxisDigit,
    Call,
    CannotFuse,
    Draft as PassDraft,
    GridLimits,
    GridTiling,
    InputSpec,
    PassPlanner,
    PoolPassPlanner,
    ScratchSpec,
    Tile,
    Token,
    Window,
    assign_axes,
    pool_window,
    kernel_buffers,
    load_moves,
    reduction_rounds,
    window_of,
)
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.ops.layout import NHWC_OP_VARIANTS
from voyager_compiler.quantization import stored_dtype_name
from voyager_compiler.shape_prop import get_arg_value
from ..stages import (
    ACCUMULATE,
    FLAT_RANK_LIMIT,
    FULL,
    MAX_FETCH_LOOP,
    REDUCE,
    REDUCE_KINDS,
    REDUCE_LIMIT,
    REDUCER_OPS,
    SIDE_FETCH_RESULT_RANK_LIMIT,
    SIDE_OPERAND_RANK_LIMIT,
    TILED,
    TILED_DIMS_LIMIT,
    Pipeline,
    blocks_along_last_axis,
    classify,
    fetch_mode,
    opening_refusal,
    reduces_trailing_dims,
    side_fetch_groups,
    squeezed_permute,
    stored_repeat,
)
from ..units import MATRIX, MVM, unit_of

VECTOR = ("vector",)
HOST = ()


# The regions a mapper reads off its op: one value per row, then the
# tile-sized ones (``toolchain/Softmax.h``, ``toolchain/LayerNorm.h``,
# ``toolchain/RMSNorm.h``).
_REGIONS = {
    "softmax": (("max", "sum"), ()),
    "_softmax": (("max", "sum"), ()),
    "log_softmax": (("max", "sum"), ()),
    "_log_softmax": (("max", "sum"), ()),
    "layer_norm": (("mean", "variance"), ("normalized",)),
    "rms_norm": (("mean_square",), ()),
}

# Composite quantization ops can run many meta operations to infer one
# tile. Only reuse metadata for these functional, shape-driven overloads.
_TILE_META_OPS = {
    "quantized_ops::calculate_mx_qparam",
    "quantized_ops::quantize",
    "quantized_ops::dequantize",
    "quantized_ops::quantize_mx",
    "quantized_ops::dequantize_mx",
    "quantized_ops::quantize_mx_transpose",
    "quantized_ops::linear_mx",
    "quantized_ops::matmul_mx",
}


def _tile_arg(value):
    """The metadata of a plain meta tensor or a typed constant argument."""
    if type(value) is torch.Tensor:
        if (
            value.is_meta
            and value.layout == torch.strided
            and not value.requires_grad
            and not value.is_conj()
            and not value.is_neg()
            and not value.storage_offset()
        ):
            return value.shape, value.stride(), value.dtype
    elif type(value) in (bool, int, float, str, torch.dtype, type(None)):
        return type(value), value
    elif isinstance(value, (tuple, list)) and all(
        type(i) is int for i in value
    ):
        return type(value), tuple(value)
    return None


_MUL = torch.ops.aten.mul.Tensor
_SUM = torch.ops.aten.sum.dim_IntList
_VIEW = torch.ops.aten.view.default
_PERMUTE = torch.ops.aten.permute.default
_RECIPROCAL = torch.ops.aten.reciprocal.default
# What a vector pass reads in place: the first fetch stream alone slices or
# permutes, never both, along one dim; the other streams read dense blocks.
_FETCH_LIMIT = (
    "only fetch stream 0 slices, it slices or permutes a read, not both, "
    "and it slices one dim (RTL src/vector_unit/VectorFetch.h, "
    "VectorFetch::send_request_0: has_permute or else has_slicing, one "
    "vector_fetch_0_slice_dim)"
)
# What fetches 1 and 2 walk (``stages.side_fetch_groups``).
_SIDE_FETCH_LIMIT = (
    f"toolchain limit: a side fetch walks the op's result, its dims of one "
    f"element dropped, in at most {SIDE_FETCH_RESULT_RANK_LIMIT[1]} dims on "
    f"fetch 1 and {SIDE_FETCH_RESULT_RANK_LIMIT[2]} on fetch 2, and the "
    f"operand in at most {SIDE_OPERAND_RANK_LIMIT}; adjacent dims fold only "
    "when every operand is whole or one element along both "
    "(toolchain/VectorOps.h broadcast_shape, set_vector_fetch_1, "
    "set_vector_fetch_2; runtime/Utils.h pad_shape_to_ndim); and a fetch "
    "repeats whole vectors of the operand only (RTL "
    "src/vector_unit/VectorFetch.h, vector_fetch_1/2_broadcast)"
)
# Fetch 0's slice steps its loop along the sliced dim, and along the last dim
# that loop counts whole vectors.
_LAST_DIM_STEP_LIMIT = (
    "fetch 0 steps a slice in whole vectors along the last dim (RTL "
    "src/vector_unit/VectorFetch.h, VectorFetch::send_request_0: the "
    "slice's start and step scale the loop index; toolchain/VectorOps.h "
    "counts the last dim in vectors of OC_DIMENSION)"
)
# Which reads of a pass walk a pitched window (``_pitched_run``): fetch 0 of
# a vector pass that pools nothing alone.
_PITCHED_FETCH_LIMIT = (
    "only fetch 0 of a vector pass that pools nothing reads a pitched "
    "window. Hardware limit: fetches 1 and 2 have no slice fields and walk "
    "dense rows whose strides are running products of one 8-bit "
    "vector_fetch_1/2_stride, so they skip part of a row only when its run "
    "is one vector (RTL src/vector_unit/VectorFetch.h:170-171, 256-266, "
    "480-516; src/Params.h vector_fetch_1/2_stride); the toolchain refuses "
    "even that one (toolchain/VectorOps.h:52-56, 99-103). Toolchain limit: "
    "a pool reads its input as dense rows (toolchain/Pooling.h sets no "
    "fetch 0 window), and fetch 0 streams the "
    "first op's first operand, or an add's or a mul's second when only that "
    "one is pitched (toolchain/Common.h:972-990)"
)
# Fetch 0 walks a pitched window's rows a whole number of vectors apart.
_PITCHED_RUN_LIMIT = (
    "hardware limit: fetch 0 steps its rows in whole vectors of "
    "OC_DIMENSION lanes, so a pitched window's pitch is whole vectors (RTL "
    "src/vector_unit/VectorFetch.h:170-171, 256-266)"
)
# The toolchain fetches a pitched window as a slice of its rows.
_PITCHED_START_LIMIT = (
    "toolchain limit: fetch 0 reads a pitched window as a run within each "
    "of its rows (toolchain/Common.h, set_fetch_0_window)"
)
# What a vector pass reading or writing rows of other than whole vectors
# does (``Planner._pad_rows``).
_PADDED_ROWS_LIMIT = (
    "a vector pass walks a row of other than whole vectors of OC_DIMENSION "
    "lanes as whole vectors: the lanes past the row hold the elements "
    "behind it, and the output writes whole vectors (Voyager runs "
    "half_probe2 and half_rotary_padded, compiler-hw-ws/README.md), so such "
    "a pass computes elementwise on rows of one length and writes rows "
    "padded to whole vectors"
)
# The ops the toolchain may stream either operand of
# (``is_commutative``, ``toolchain/Common.h``).
_COMMUTATIVE_OP_NAMES = frozenset({"add", "add_", "mul", "mul_"})
# What fetch 0 reads permuted (``stages.fetch_mode``).
_PERMUTE_FETCH_LIMIT = (
    f"fetch 0 reads a permuted tile whose dims are at most {MAX_FETCH_LOOP} "
    "and, with its dims of one element dropped, keeps the last dim (a "
    "multiple of the PE array's columns, OC_DIMENSION, rank at most "
    f"{FLAT_RANK_LIMIT}) or swaps the last two (both multiples of "
    f"OC_DIMENSION, rank at most {TILED_DIMS_LIMIT}) (RTL "
    "src/vector_unit/VectorFetch.h, VectorFetch::send_request_0; "
    "toolchain/VectorOps.h, map_vector_operations)"
)
# The dtypes a permute inside a fused kernel reads on Voyager
# (``permutable_dtypes``).
_PERMUTE_DTYPE_LIMIT = (
    "a permute or transpose runs only on a value of a dtype the build uses: "
    "its vector unit's dtype, one of its matrix input dtypes, or the scale "
    "dtype of an MX input of one"
)
# The MX quantizes: their last two results are the block scales and the
# codes.
_MX_QUANTIZE_OP_NAMES = frozenset({"quantize_mx", "quantize_mx_outlier"})
# What a unit's read takes in place: a dense row-major tile from one base
# address, so a view of the tile that only regroups it.
_REGROUP_LIMIT = (
    "a unit reads a dense row-major tile from one base address, so it "
    "reads in place only a view that regroups the tile (RTL "
    "src/matrix_unit/InputController.h, InputController::fetcher; "
    "src/vector_unit/VectorFetch.h, VectorFetch::send_request_0/1/2)"
)
# The strided levels around the contiguous run of one DMA descriptor, each
# with its own source and destination stride (soc/emitter/DMAModel.h,
# ``DMADescriptor.levels``; soc/src/main/scala/VoyagerDMA.scala,
# ``DMADescriptor.count``).
DMA_LEVELS = 3
# What a store reads in place: one DMA descriptor's moves.
_STORE_LIMIT = (
    "a store reads a window of a tile whose rows repeat a contiguous run "
    f"along at most {DMA_LEVELS} strided dims (soc/emitter/DMALowering.h, "
    "lower_to_dma fits one descriptor to the bytes a copy moves; "
    "soc/emitter/DMAModel.h, DMADescriptor.levels)"
)


def refuse_read_through_copy(kernel, reason, not_built=False):
    """Refuse ``kernel``, a pass or a store of which cannot read a value
    where it is kept: the merge that formed it has no pass list.  No pass
    copies the value into a buffer the read reaches.

    Such a value only arises inside a merge: a bare kernel loads its
    inputs by DMA, which cuts any run of a tensor.

    Args:
        kernel: The ``KernelGraph``.
        reason: Which value, and the limit its read meets.
        not_built: The limit is the compiler's, which builds no pass that
            only copies, rather than the hardware's.

    Raises:
        CannotFuse: ``kernel`` is a merged group.
        NotImplementedError: ``kernel`` is a bare op, which should never
            meet a fetch limit.
    """
    if kernel.node.op != "call_module":
        raise NotImplementedError(
            f"{kernel.node.name}: a bare kernel that cannot read a value "
            f"where it is kept: {reason}"
        )
    raise CannotFuse(reason, not_built=not_built)


def refuse_unfetchable_reads(kernel, ops, config, loaded):
    """Check that each op of ``ops`` reads its slices and permutes where
    they are kept.

    Only fetch stream 0 slices or permutes, and it slices or permutes a
    read, never both (``_FETCH_LIMIT``).  So an op may read one slice, and a
    permute may read a slice only when it moves no element of it.  A
    slice's step counts the fetch's loop along its dim, which along the
    last dim walks whole vectors (``_LAST_DIM_STEP_LIMIT``), so a slice
    stepping elements of the last dim is no fetch.  A permute that moves
    elements reads a value of a dtype the build uses
    (``permutable_dtypes``); which tiles it reads permuted is the planner's
    (``Planner.permute_kind``).

    Args:
        kernel: The ``KernelGraph``.
        ops: The kernel's ops that run as vector passes.
        config: The ``AcceleratorConfig``: its ``vector_unit_dtype`` and
            ``matrix_input_dtypes``.
        loaded: The values a kernel input's load moves
            (``PassPlanner.load_moves``): their slices are the load's, no
            fetch's.

    Raises:
        CannotFuse: An op reads two slices, a slice steps along the last
            dim, a permute moves the elements of a slice, or a permute
            moves elements of a dtype the build does not use
            (``refuse_read_through_copy``).
    """
    for op in ops:
        slices = [
            a for a in op.all_input_nodes if is_window(a) and a not in loaded
        ]
        if len(slices) > 1:
            refuse_read_through_copy(
                kernel,
                f"{op.name} reads two slices, "
                f"{slices[0].name} and {slices[1].name}; {_FETCH_LIMIT}",
            )
        for window in slices:
            rank = len(kernel.shapes[window])
            dim = get_arg_value(window, 1, "dim", 0) % rank
            if window_step(window) != 1 and dim == rank - 1:
                refuse_read_through_copy(
                    kernel,
                    f"{op.name} reads {window.name}, a slice of step "
                    f"{window_step(window)} along the last dim; "
                    f"{_LAST_DIM_STEP_LIMIT}",
                )
        if op_name(op) not in PERMUTE_OP_NAMES:
            continue
        source = op.args[0]
        sizes = kernel.shapes[source]
        if not moved_dims(permutation(op, len(sizes)), sizes):
            continue
        if slices:
            refuse_read_through_copy(
                kernel,
                f"{op.name} permutes the slice {slices[0].name}; "
                f"{_FETCH_LIMIT}",
            )
        dtype = _stored_dtype(kernel, source)
        allowed = permutable_dtypes(kernel, config)
        if dtype not in allowed:
            refuse_read_through_copy(
                kernel,
                f"{op.name} permutes {source.name}, of {dtype}; "
                f"{_PERMUTE_DTYPE_LIMIT} ({', '.join(sorted(allowed))})",
            )


def permutable_dtypes(kernel, config):
    """Which dtypes may a permute inside ``kernel`` read: the dtypes the
    build uses?

    The vector unit's dtype, each matrix input dtype
    (``AcceleratorConfig.matrix_input_dtypes``) by the name its values are
    stored in (``stored_dtype_name``: a lookup table's ``int<I>`` indices),
    and the block scale dtype of each MX quantize of ``kernel`` whose codes
    are stored in one of those matrix input dtypes, as its quantization
    spec set it.

    Args:
        kernel: The ``KernelGraph``.
        config: The ``AcceleratorConfig``.

    Returns:
        The set of dtype names (``bfloat16``, ``fp4_e2m1``, ``fp8_e8m0``).
    """
    matrix_inputs = {
        stored_dtype_name(name) for name in config.matrix_input_dtypes
    }
    vector_dtype = str(config.vector_unit_dtype).removeprefix("torch.")
    dtypes = matrix_inputs | {vector_dtype}
    for op in kernel.ops:
        if op_name(op) not in _MX_QUANTIZE_OP_NAMES:
            continue
        *_, scales, codes = kernel.values_of(op)
        if _stored_dtype(kernel, codes) in matrix_inputs:
            dtypes.add(_stored_dtype(kernel, scales))
    return dtypes


def _stored_dtype(kernel, value):
    """The name of the dtype ``kernel`` stores tensor ``value`` in: its
    quantized dtype, else its element type's (``bfloat16``)."""
    dtype = kernel.logical.get(value) or str(kernel.dtypes[value])
    return dtype.removeprefix("torch.")


def _is_contiguous_run(sizes, shape):
    """Whether a window of ``sizes`` cut from a row-major buffer of
    ``shape`` is one contiguous run of it: dims of one element, then at
    most one partial dim, then whole dims."""
    rank = len(shape)
    partial = next(
        (d for d in range(rank) if sizes[d] not in (1, shape[d])), None
    )
    if partial is None:
        cut = [d for d in range(rank) if sizes[d] != shape[d]]
        partial = cut[-1] if cut else 0
    return all(sizes[d] == 1 for d in range(partial)) and all(
        sizes[d] == shape[d] for d in range(partial + 1, rank)
    )


def _pitched_run(window):
    """``(pitch, run, starts)`` of ``window``, a :class:`Window` of a
    buffer, when a read walks it as runs a fixed pitch apart, as the
    runtime reads a ``voyager.subview`` (``window_pitch`` and
    ``window_run``, ``runtime/GraphUtils.cc``); ``None`` for a contiguous
    window.  ``pitch`` and ``run`` count elements; ``starts`` holds, per
    dim, the elements its offset moves the window's start by, a grid-stepped
    offset's by its step.

    A window stepping a dim is runs of the dims behind it, the step times
    that apart.  Else its one partial dim behind its outermost dim of more
    than one element (the dims behind it whole) is runs of that dim's
    elements times the dims behind it, the dim's extent times that apart.
    """
    return _pitched_run_in(
        window.spec.tile_sizes, window.offsets, window.sizes, window.steps
    )


def _pitched_run_in(dims, offsets, sizes, steps):
    """``_pitched_run`` of the window of ``offsets``, ``sizes`` and
    ``steps`` (``None`` when contiguous) of a tile of ``dims``."""
    strides = [math.prod(dims[d + 1 :]) for d in range(len(dims))]
    starts = [
        (o if isinstance(o, int) else o[1]) * stride
        for o, stride in zip(offsets, strides)
    ]
    steps = steps or (1,) * len(dims)
    stepped = [d for d, step in enumerate(steps) if step != 1]
    if stepped:
        stride = strides[stepped[0]]
        return steps[stepped[0]] * stride, stride, starts
    outer = next((d for d, size in enumerate(sizes) if size > 1), len(dims))
    partial = next(
        (d for d in range(outer + 1, len(dims)) if sizes[d] != dims[d]),
        None,
    )
    if partial is None:
        return None
    stride = strides[partial]
    return dims[partial] * stride, sizes[partial] * stride, starts


def _row_run(entry, lanes):
    """The run of each row a pass's spec entry ``entry`` reads or writes
    when it is a window cutting runs of other than whole vectors of
    ``lanes`` off its buffer's rows (``_pitched_run``); ``None`` for any
    other entry."""
    spec, window = window_of(entry)
    if window is None or isinstance(spec, int):
        return None
    found = _pitched_run(window)
    if found is None:
        return None
    _, run, _ = found
    return run if run % lanes and run == window.sizes[-1] else None


def _padded_rows(window, lanes):
    """Whether ``window`` is the start of each row of its buffer, the rest
    of the row padding its run up to whole vectors of ``lanes``: a vector
    fetch reads it as the buffer's dense rows."""
    run = _row_run(window, lanes)
    if run is None or any(step != 1 for step in window.steps or ()):
        return False
    width = window.spec.tile_sizes[-1]
    return window.offsets[-1] == 0 and width == math.ceil(run / lanes) * lanes


def _padded_row_shape(shape, row, width):
    """``shape`` with its last dim, when it is ``row`` long, padded to
    ``width``."""
    shape = tuple(shape)
    return shape[:-1] + (width,) if shape[-1:] == (row,) else shape


def _repeats_rows_padded(side, result, columns, lanes):
    """Whether a fetch of ``lanes`` elements a vector reads ``side``, an
    operand broadcast to ``result`` along a leading dim, right only on rows
    padded to whole vectors of ``columns`` (``_PADDED_ROWS_LIMIT``):
    ``result``'s rows are not whole vectors, ``side`` holds the whole row,
    and on the dense rows the fetch would repeat a run that is not whole
    vectors (``stored_repeat``) while on padded rows it repeats whole
    vectors."""
    row = result[-1] if result else 1
    aligned = (1,) * (len(result) - len(side)) + tuple(side)
    if (
        not row % columns
        or aligned[-1] != row
        or not all(s in (1, r) for s, r in zip(aligned, result))
        or stored_repeat(side, result, lanes) is None
    ):
        return False
    width = math.ceil(row / columns) * columns
    return (
        stored_repeat(
            _padded_row_shape(side, row, width),
            _padded_row_shape(result, row, width),
            lanes,
        )
        is None
    )


def _fetch_0_read(ops, pitched):
    """Which read does the toolchain stream through fetch 0 on a vector
    pass of ``ops``, its ops in order, views left out: ``(op, operand)``.

    The first op's first operand (``pipeline_head``,
    ``toolchain/VectorOps.h``), past a first dequantize that a later op
    reads beside its pipeline: an add or a mul as either operand, another
    op as other than its first (``is_side_operand_dequantize``,
    ``toolchain/Common.h``).  A dequantize of a value in ``pitched`` that
    an add or a mul reads beside another operand from memory, not in
    ``pitched``, stays the head: fetch 0 streams the window and the other
    operand arrives on a side fetch (compiler-hw-ws
    ``patches/pitched_dequantize_on_fetch_0.diff``).  Of an add or a mul,
    its second operand when only that one is in ``pitched``
    (``pipeline_operand_key``, ``toolchain/Common.h``).
    """
    head = ops[0]
    for later in ops[1:] if op_name(head) == "dequantize" else ():
        reads = [_through_views(a) for a in later.args]
        if head not in reads:
            continue
        commutative = op_name(later) in _COMMUTATIVE_OP_NAMES
        others = [r for r in reads[:2] if r is not head]
        streams_window = (
            commutative
            and _through_views(head.args[0]) in pitched
            and len(others) == 1
            and isinstance(others[0], torch.fx.Node)
            and others[0] not in pitched
            and others[0] not in ops
        )
        if not streams_window and (commutative or reads[0] is not head):
            head = ops[1]
        break
    operands = [_through_views(a) for a in head.args[:2]] or [None]
    if (
        op_name(head) in _COMMUTATIVE_OP_NAMES
        and len(operands) == 2
        and operands[1] in pitched
        and operands[0] not in pitched
    ):
        return head, operands[1]
    return head, operands[0]


def _through_views(value):
    """The value ``value`` views, through every view between."""
    while isinstance(value, torch.fx.Node) and is_view(value):
        value = value.args[0]
    return value


@dataclass(eq=False)
class Draft(PassDraft):
    """A pass before its buffers are chosen; the vector unit runs it unless
    its planner says otherwise.

    Attributes:
        folds: Each op whose side fetch walks its operands with dims folded
            -> the groups of its tile's dims (``stages.side_fetch_groups``).
    """

    units: tuple = VECTOR
    folds: dict = field(default_factory=dict)


@dataclass(eq=False)
class OpenPass:
    """A pass whose result is still on its pipeline: no buffer holds it.

    Attributes:
        draft: The pass.
        value: The value on its pipeline.
        deferred: The relayouts behind the pass's ops that take no stage,
            ``value`` the last of them: they wait for a reader, which they
            go with, or end the pass.
    """

    draft: Draft
    value: object
    deferred: list = field(default_factory=list)


class Planner(PassPlanner):
    """A Voyager kernel's pass list as a function of its tiling: how a
    chain of ops splits into launches of the vector pipeline, and how a
    reduction folds.

    Attributes:
        staged: A vector pass writing over the value it reads writes another
            tile instead (``stages_in_place``); off, it writes the tile it
            reads.
    """

    staged = True
    # The shared builder runs a pass on some grid steps alone
    # (``bufferize.pipeline``), its inputs loaded on those steps alone.
    reads_moving_windows = True

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        self._tile_metadata = {}

    def _passes(self, drafts, tile):
        """The shared ``_passes``, each cat's pieces from outside the
        kernel first loaded into the cat's buffer by the first pass that
        reads or writes it (``_load_outside_pieces``), and each pass then
        split so that its scalar compute ops (``is_scalar_work`` on the
        tiles they compute) form passes of their own, which hold no unit:
        the CPU runs them.  A value one part hands the next is kept in a
        scratch tile of its own."""
        self._load_outside_pieces(drafts, tile)
        passes = super()._passes(drafts, tile)
        self._refuse_pitched_permutes(drafts, tile)
        made = list(kernel_buffers(passes))
        # Scalar splitting and both padding checks inspect the same tile.
        # A split creates new passes, each with its own graph and entries.
        # Keep this cache local to this tile, before any rewrites for padding.
        inferred = {}

        def tile_data(kernel_pass):
            graph = kernel_pass.graph
            key = (graph, id(kernel_pass.in_specs))
            if key not in inferred:
                placeholders = [n for n in graph.nodes if n.op == "placeholder"]
                entries = dict(zip(placeholders, kernel_pass.in_specs))
                inferred[key] = (entries, self._tile_values(graph, entries))
            return inferred[key]

        passes = tuple(
            part
            for kernel_pass in passes
            for part in self._split_scalar_work(
                kernel_pass, tile, made, tile_data
            )
        )
        passes = self._pad_rows(passes, tile_data)
        self._refuse_unfetchable_windows(passes)
        return passes

    def _pass(self, draft, buffers, tile, stores, load_guards):
        """What ``Pass`` does ``draft`` make, each permute that moves
        elements on a vector pass spelled on its tile with the dims of one
        element dropped (``_squeezed_steps``)?

        On a vector pass fetch 0 reads every such permute, and the mapper
        judges it on the dims as the pass writes them
        (``map_vector_operations``, ``toolchain/VectorOps.h``), which is
        the spelling ``stages.fetch_mode`` judges.  A producing unit's pass
        (a matrix-class unit's) keeps its permutes as written: its writer
        stores them (``MatrixPlanner.permute_kind``).
        """
        if tuple(draft.units) != VECTOR:
            return super()._pass(draft, buffers, tile, stores, load_guards)
        steps = []
        for step in draft.steps:
            if (
                isinstance(step, torch.fx.Node)
                and op_name(step) in PERMUTE_OP_NAMES
                and self.moves_elements(step, tile)
            ):
                steps += self._squeezed_steps(step, tile)
            elif step in draft.folds:
                steps += self._folded_steps(step, draft.folds[step], tile)
            else:
                steps.append(step)
        steps += self._folded_result(draft, buffers, tile)
        squeezed = replace(draft, steps=steps)
        return super()._pass(squeezed, buffers, tile, stores, load_guards)

    def _squeezed_steps(self, permute, tile):
        """Which steps spell ``permute`` on ``tile`` with the dims of one
        element dropped (``stages.squeezed_permute``)?  A view of its
        source's tile to the dims longer than one element, the permute of
        those, and a view to its result's tile, the last naming its result
        by ``permute``; the emitter folds the first view into the permute's
        operand and the second into its destination.  ``[permute]`` itself
        when its source's tile has no dim of one element."""
        source = permute.args[0]
        sizes = self.tile_of(source, tile)
        squeezed, order = squeezed_permute(
            permutation(permute, len(sizes)), sizes
        )
        if len(squeezed) == len(sizes):
            return [permute]
        viewed, permuted = Token(f"{source.name}_squeezed"), Token("permuted")
        return [
            Call(_VIEW, (source, squeezed), {}, viewed),
            Call(_PERMUTE, (viewed, order), {}, permuted, permute),
            Call(
                _VIEW,
                (permuted, list(self.tile_of(permute, tile))),
                {},
                permute,
                permute,
            ),
        ]

    def _folded_steps(self, op, groups, tile):
        """Which steps spell ``op`` with its tile's dims folded into
        ``groups``, as its side fetch walks it (``Draft.folds``)?  A view of
        each tensor operand's tile to the groups, the op on those, and a
        view back to its tile naming its result by ``op``; the emitter
        folds the views into the op's operands."""
        kernel = self.kernel
        result = self.tile_of(op, tile)
        restated = self.restate(op, tile)
        args, kwargs, target = op.args, op.kwargs, op.target
        if restated is not None:
            args, kwargs = restated[:2]
            target = restated[2] if len(restated) > 2 else target
        steps, folded = [], {}
        for operand in op.all_input_nodes:
            if operand not in kernel.shapes or operand in kernel.whole:
                continue
            shape = self.tile_of(operand, tile)
            aligned = (1,) * (len(result) - len(shape)) + tuple(shape)
            sizes = [math.prod(aligned[dim] for dim in g) for g in groups]
            folded[operand] = Token(f"{operand.name}_folded")
            steps.append(Call(_VIEW, (operand, sizes), {}, folded[operand]))

        def swap(argument):
            if isinstance(argument, torch.fx.Node):
                return folded.get(argument, argument)
            return argument

        value = Token(f"{op.name}_folded")
        args = tuple(swap(argument) for argument in args)
        kwargs = {key: swap(argument) for key, argument in kwargs.items()}
        steps.append(Call(target, args, kwargs, value, op))
        steps.append(Call(_VIEW, (value, list(result)), {}, op, op))
        return steps

    def _folded_result(self, draft, buffers, tile):
        """Which step writes ``draft``'s result as its first fetch walks
        it?  When a folded op streams the pass's first fetch (no op of the
        pass computes the operand it streams), the mapper walks fetch 0 at
        that op's folded shapes, and it walks the output and sets fetch 0's
        broadcasts dim by dim against them (``map_vector_operations``,
        ``toolchain/VectorOps.h``): the pass writes its result viewed at the
        op's groups.  A reduction's pass walks both as counts of vectors
        (``map_reducer_op``, ``toolchain/Reduction.h``) and needs none.

        Returns:
            ``[]``, or the view of the result naming it.

        Raises:
            CannotFuse: The pass writes another tile than the op's, several
                results, or a window of a buffer.
        """
        head = next(
            (op for op in draft.folds if self._streams_fetch_0(op, draft)),
            None,
        )
        if head is None or draft.stream.reduced:
            return []
        groups = draft.folds[head]
        shape = self.tile_of(head, tile)
        written = [value for value, _ in draft.writes]
        if (
            len(written) != 1
            or isinstance(written[0], Token)
            or self.tile_of(written[0], tile) != shape
            or isinstance(
                self._entry(draft.writes[0][1], draft, buffers), Window
            )
        ):
            raise CannotFuse(
                f"{head.name} streams the first fetch of its pass folded "
                f"for its side fetch, and the pass writes other than one "
                f"dense tile of its {list(shape)}; "
                f"{_SIDE_FETCH_LIMIT}"
            )
        sizes = [math.prod(shape[dim] for dim in g) for g in groups]
        (value,) = written
        return [Call(_VIEW, (value, sizes), {}, value, value)]

    def _streams_fetch_0(self, op, draft):
        """Whether ``op`` streams the first fetch of ``draft``: no step
        ahead of it computes one of its operands, a view or the dequantize
        scaling its side operand (``_scales_side_operand``) being no
        computation."""
        made = set()
        for step in draft.steps:
            if step is op:
                break
            if isinstance(step, Call):
                made.add(step.value)
            elif not is_view(step) and step not in self._side_dequantized:
                made.add(step)
        return not any(
            _through_views(operand) in made for operand in op.all_input_nodes
        )

    def _take(self, draft, op, stream, kind, side, tile):
        """Place ``op`` on ``draft``'s pipeline behind ``stream`` when a
        stage takes it and its side fetch walks its operands, folded if
        need be (``_side_fetch_fold``), which ``Draft.folds`` records.

        Returns:
            Whether the op was placed.
        """
        trial = draft.stream.fork()
        last_axis = blocks_along_last_axis(self.kernel, op)
        if not trial.take(kind, side, last_axis, op):
            return False
        groups = self._side_fetch_fold(op, stream, trial, tile, draft.reads)
        if groups is None:
            return False
        draft.stream.__dict__.update(trial.__dict__)
        if groups:
            draft.folds[op] = groups
        return True

    def _side_fetch_fold(self, op, stream, pipeline, tile, reads=()):
        """How does the side fetch reading ``op``'s tensor operand beside
        ``stream`` group its tile's dims (``stages.side_fetch_groups``),
        ``op`` just placed on ``pipeline``?  On a pass walking rows of
        other than whole vectors (``_short_rows``), or when ``op`` reads an
        operand broadcast across such rows (``_broadcasts_rows``), the
        fetch walks every tile's rows padded to whole vectors
        (``_pad_rows``).

        Args:
            op: The op.
            stream: The operand on the pipeline; ``None`` for the first
                tensor operand of an op opening its pass.
            pipeline: The ``Pipeline`` holding ``op``.
            tile: The tiling.
            reads: What the pass reads beside ``op``'s operands.

        Returns:
            The groups when the fetch walks the shapes folded; ``[]`` when
            it walks them as they are or reads no operand of ``op``.
            ``None`` when the fetch would repeat a run of the operand that
            is not whole vectors (``stages.stored_repeat``), when no fold
            meets its limits, or when one is needed on an operand read
            through a slice, whose window no view regroups.
        """
        fetch = pipeline.side_fetches.get(op)
        if fetch is None:
            return []
        kernel = self.kernel
        operands = [
            a
            for a in op.all_input_nodes
            if a in kernel.shapes and a not in kernel.whole
        ]
        if stream is None:
            stream = operands[0]
        side = next(
            a
            for a in operands
            if a is not stream and math.prod(kernel.shapes[a]) > 1
        )
        result = tuple(self.tile_of(op, tile))
        shapes = [tuple(self.tile_of(a, tile)) for a in operands]
        columns = self.config.pe_array_size[1]
        if result[-1] % columns and (
            self._short_rows([*reads, *op.all_input_nodes], tile)
            or self._broadcasts_rows(op, tile)
        ):
            row = result[-1]
            width = math.ceil(row / columns) * columns
            result, *shapes = (
                _padded_row_shape(shape, row, width)
                for shape in (result, *shapes)
            )
        side_tile = shapes[operands.index(side)]
        aligned = (1,) * (len(result) - len(side_tile)) + tuple(side_tile)
        broadcast = all(s in (1, r) for s, r in zip(aligned, result))
        if broadcast and stored_repeat(
            side_tile, result, self.config.vector_lanes
        ):
            # The tile cuts the run the operand was stored repeated for.
            return None
        groups = side_fetch_groups(result, shapes, operands.index(side), fetch)
        if groups is None:
            return None
        if all(len(group) == 1 for group in groups):
            return []
        if any(self.fetched_window(a) for a in operands):
            return None
        return groups

    def _broadcasts_rows(self, op, tile):
        """Whether elementwise ``op`` reads an operand broadcast across the
        rows of its tile that a fetch reads right only on rows padded to
        whole vectors (``_repeats_rows_padded``): its pass then walks
        padded rows (``_pad_rows``)."""
        if not isinstance(op, torch.fx.Node) or not is_elementwise_node(op):
            return False
        kernel = self.kernel
        result = tuple(self.tile_of(op, tile))
        return any(
            _repeats_rows_padded(
                tuple(self.tile_of(operand, tile)),
                result,
                self.config.pe_array_size[1],
                self.config.vector_lanes,
            )
            for operand in op.all_input_nodes
            if operand in kernel.shapes and operand not in kernel.whole
        )

    def _short_rows(self, reads, tile):
        """Whether a pass reading ``reads`` walks rows of other than whole
        vectors of ``OC_DIMENSION`` lanes as whole vectors (``_pad_rows``):
        it reads a slice cutting such runs off the rows of its buffer's tile
        (``_row_run``), or a value such a pass wrote."""
        columns = self.config.pe_array_size[1]
        for read in map(_through_views, reads):
            if not isinstance(read, torch.fx.Node):
                continue
            if read in self._row_padded:
                return True
            if (
                not self.fetched_window(read)
                or window_step(read) != 1
                or read not in self.axes
                or read.args[0] not in self.axes
            ):
                continue
            dims = tuple(self.tile_of(read.args[0], tile))
            sizes = tuple(self.tile_of(read, tile))
            origin = (0,) * len(dims)
            window = Window(ScratchSpec(dims, None), origin, sizes)
            if len(sizes) == len(dims) and _row_run(window, columns):
                return True
        return False

    def _refuse_pitched_permutes(self, drafts, tile):
        """Refuse a tiling on which a permute that moves elements reads its
        tile as a window of a whole input's buffer that is no contiguous
        run of it (``_window_reads_of_whole_inputs``): fetch 0 reads a
        permute from a dense buffer, a whole one or a contiguous run, never
        a pitched window (``toolchain/VectorOps.h``,
        ``map_vector_operations``).

        Raises:
            CannotFuse: Such a permute is on one of ``drafts``.
        """
        for draft in drafts:
            for step in draft.steps:
                if not isinstance(step, torch.fx.Node):
                    continue
                if op_name(step) not in PERMUTE_OP_NAMES:
                    continue
                window = draft.windows.get(step.args[0])
                if window is None or not self.moves_elements(step, tile):
                    continue
                _, sizes = window
                shape = self.kernel.shapes[step.args[0]]
                if not _is_contiguous_run(sizes, shape):
                    raise CannotFuse(
                        f"{step.name} permutes a pitched window of "
                        f"{step.args[0].name}; fetch 0 reads a permute "
                        "from a whole buffer or a contiguous run of it"
                    )

    def _refuse_unfetchable_windows(self, passes):
        """Refuse a tiling on which the vector unit reads a pitched window
        (``_pitched_run``) that the toolchain or the hardware does not
        fetch: on other than fetch 0 of a vector pass that pools nothing
        (``_PITCHED_FETCH_LIMIT``), a pitch of other than whole vectors of
        the build's ``OC_DIMENSION`` lanes (``_PITCHED_RUN_LIMIT``), or a
        run spanning rows (``_PITCHED_START_LIMIT``).  Fetch 0 reads a run
        starting inside a vector, or of other than whole vectors, from its
        first element as whole vectors (``_pad_rows``); rows padded to
        whole vectors (``_padded_rows``) are dense rows to every fetch.  A
        GEMM's operands are its own unit's reads.

        Raises:
            CannotFuse: Such a read is on one of ``passes``.
        """
        lanes = self.config.pe_array_size[1]
        for kernel_pass in passes:
            if VECTOR[0] not in kernel_pass.units:
                continue
            graph = kernel_pass.graph
            placeholders = [n for n in graph.nodes if n.op == "placeholder"]
            pitched = {
                placeholder: entry
                for placeholder, entry in zip(
                    placeholders, kernel_pass.in_specs
                )
                if isinstance(entry, Window) and _pitched_run(entry)
            }
            if not pitched:
                continue
            ops = [
                n
                for n in graph.nodes
                if n.op == "call_function" and not is_view(n)
            ]
            # A norm, a softmax and a reduction fetch a pitched window
            # through fetch 0's slice fields too (toolchain/LayerNorm.h,
            # RMSNorm.h, Softmax.h, Reduction.h: set_fetch_0_window).
            windowed = tuple(kernel_pass.units) == VECTOR and not any(
                is_pooling(op) for op in ops
            )
            streamed = _fetch_0_read(ops, pitched) if windowed and ops else None
            for placeholder, window in pitched.items():
                if _padded_rows(window, lanes):
                    continue
                readers = [
                    op
                    for op in ops
                    for a in (*op.args, *op.kwargs.values())
                    if _through_views(a) is placeholder
                ]
                if all(is_gemm_op(op) for op in readers):
                    continue
                read = (
                    f"{readers[0].name} reads a pitched window of "
                    f"{window.spec.name} ({window.sizes} of "
                    f"{window.spec.tile_sizes})"
                )
                if len(readers) > 1 or streamed != (readers[0], placeholder):
                    raise CannotFuse(f"{read}; {_PITCHED_FETCH_LIMIT}")
                pitch, run, _ = _pitched_run(window)
                if pitch % lanes:
                    raise CannotFuse(f"{read}; {_PITCHED_RUN_LIMIT}")
                if run != window.sizes[-1]:
                    raise CannotFuse(f"{read}; {_PITCHED_START_LIMIT}")

    def _pad_rows(self, passes, tile_data):
        """``passes`` with each buffer a row-padded pass reads or writes
        whole held in rows padded to whole vectors of ``OC_DIMENSION``
        lanes (``_PADDED_ROWS_LIMIT``).

        A vector pass is row-padded when it reads or writes a window cutting
        runs of other than whole vectors off its buffer's rows
        (``_row_run``), when an op of it reads an operand broadcast across
        such rows (``_broadcasts_rows_in``), or when it reads or writes a
        buffer padded here.  Each buffer such a pass reads or writes whole,
        its rows of other than whole vectors, is padded, and every pass
        naming it names the window of its rows instead, until no pass is
        added.  A scratch tile grows; a kernel input's tile is loaded into
        its padded rows, the load filling the rest (``InputSpec.pad``); a
        result's tile gives way to a scratch tile of padded rows the result
        is stored from (``OutputSpec.stored_from``) after the last pass
        writing it.

        Raises:
            CannotFuse: A row-padded pass does other than compute
                elementwise on rows of one length, writes a window of a
                buffer it does not pad, or a unit other than the vector
                unit computes on a padded buffer.
        """
        lanes = self.config.pe_array_size[1]

        def tiles(kernel_pass):
            entries = (*kernel_pass.in_specs, *kernel_pass.out_specs)
            return [e for e in entries if not isinstance(e, int)]

        padded_passes = {
            index
            for index, kernel_pass in enumerate(passes)
            if tuple(kernel_pass.units) == VECTOR
            and (
                any(_row_run(e, lanes) for e in tiles(kernel_pass))
                or self._broadcasts_rows_in(kernel_pass, lanes, tile_data)
            )
        }
        padded = {}
        grown = bool(padded_passes)
        while grown:
            grown = False
            for index in sorted(padded_passes):
                for spec, window in map(window_of, tiles(passes[index])):
                    if (
                        window is None
                        and spec.tile_sizes
                        and spec.tile_sizes[-1] % lanes
                        and spec.name not in padded
                    ):
                        padded[spec.name] = spec
                        grown = True
            for index, kernel_pass in enumerate(passes):
                if index in padded_passes or not any(
                    window_of(e)[0].name in padded for e in tiles(kernel_pass)
                ):
                    continue
                if tuple(kernel_pass.units) == VECTOR:
                    padded_passes.add(index)
                    grown = True
                elif kernel_pass.units:
                    raise CannotFuse(
                        f"{self.kernel.node.name}: a pass of "
                        f"{kernel_pass.units} computes on a buffer held in "
                        "rows padded to whole vectors; such a pass is not "
                        "built",
                        not_built=True,
                    )
        for index in sorted(padded_passes):
            self._check_padded_pass(passes[index], padded, lanes, tile_data)
        if not padded:
            return passes

        rows, stores = {}, {}
        made = list(kernel_buffers(passes))
        for name, spec in padded.items():
            width = math.ceil(spec.tile_sizes[-1] / lanes) * lanes
            if isinstance(spec, ScratchSpec):
                rows[name] = replace(spec, shape=spec.shape[:-1] + (width,))
            elif isinstance(spec, InputSpec):
                rows[name] = self._padded_load(spec, width)
            else:
                rows[name] = ScratchSpec(
                    tuple(spec.tile_sizes[:-1]) + (width,),
                    spec.dtype,
                    name=self.made_name(f"{name}_rows", made),
                    logical_dtype=spec.logical_dtype,
                    index_map=spec.index_map,
                    repeat=spec.repeat,
                )
                made.append(rows[name])
                # A cat's result is written by the passes computing it or
                # loading its pieces into it (``_load_outside_pieces``).
                writer = max(
                    index
                    for index, kernel_pass in enumerate(passes)
                    if any(
                        window_of(e)[0].name == name
                        for e in kernel_pass.out_specs
                    )
                    or any(
                        window_of(window)[0].name == name
                        for _, window in kernel_pass.loads
                    )
                )
                origin = (0,) * len(spec.tile_sizes)
                stored = Window(rows[name], origin, tuple(spec.tile_sizes))
                stores.setdefault(writer, []).append(
                    replace(spec, stored_from=stored)
                )

        def in_rows(entry):
            spec, window = window_of(entry)
            if isinstance(spec, int) or spec.name not in rows:
                return entry
            if window is not None:
                return replace(window, spec=rows[spec.name])
            origin = (0,) * len(spec.tile_sizes)
            return Window(rows[spec.name], origin, tuple(spec.tile_sizes))

        return tuple(
            replace(
                kernel_pass,
                in_specs=tuple(map(in_rows, kernel_pass.in_specs)),
                out_specs=tuple(map(in_rows, kernel_pass.out_specs)),
                stores=tuple(
                    replace(spec, stored_from=in_rows(spec.stored_from))
                    for spec in kernel_pass.stores
                )
                + tuple(stores.get(index, ())),
                loads=tuple(
                    (spec, in_rows(window))
                    for spec, window in kernel_pass.loads
                ),
            )
            for index, kernel_pass in enumerate(passes)
        )

    def _broadcasts_rows_in(self, kernel_pass, lanes, tile_data):
        """Whether an elementwise op of ``kernel_pass`` reads an operand
        broadcast across rows of its tile that a fetch reads right only on
        rows padded to whole vectors of ``lanes`` columns
        (``_repeats_rows_padded``, ``_broadcasts_rows``)."""
        graph = kernel_pass.graph
        entry_of, values = tile_data(kernel_pass)
        for node in graph.nodes:
            result = values.get(node)
            if not is_elementwise_node(node) or not isinstance(
                result, torch.Tensor
            ):
                continue
            for operand in node.all_input_nodes:
                value = values.get(operand)
                if (
                    not isinstance(entry_of.get(operand), int)
                    and isinstance(value, torch.Tensor)
                    and value.dim()
                    and _repeats_rows_padded(
                        tuple(value.shape),
                        tuple(result.shape),
                        lanes,
                        self.config.vector_lanes,
                    )
                ):
                    return True
        return False

    def _check_padded_pass(self, kernel_pass, padded, lanes, tile_data):
        """Check that row-padded pass ``kernel_pass`` (``_pad_rows``)
        computes elementwise on rows of one length and writes no window of
        a buffer outside ``padded``, the buffers ``_pad_rows`` pads, by
        name.

        Raises:
            CannotFuse: It does not (``_PADDED_ROWS_LIMIT``).
        """
        entry_of, values = tile_data(kernel_pass)
        runs = set()
        for node, value in values.items():
            # A kernel input passed whole (a dequantize's lookup table) is
            # an operand of the instruction, not a stream of rows.
            if isinstance(entry_of.get(node), int):
                continue
            if not isinstance(value, torch.Tensor) or value.numel() <= 1:
                continue
            if (
                node.op == "call_function"
                and not is_view(node)
                and not is_elementwise_node(node)
            ):
                raise CannotFuse(
                    f"{node.name} computes on rows of other than whole "
                    f"vectors, not elementwise; {_PADDED_ROWS_LIMIT}"
                )
            runs.add(value.shape[-1] if value.dim() else 1)
        if len(runs) > 1:
            raise CannotFuse(
                f"a pass computes on rows of {sorted(runs)} elements, not "
                f"whole vectors; {_PADDED_ROWS_LIMIT}"
            )
        for entry in kernel_pass.out_specs:
            spec, window = window_of(entry)
            if window is not None and not (
                spec.name in padded or _padded_rows(window, lanes)
            ):
                raise CannotFuse(
                    f"a pass writes {window.sizes} into {spec.name}'s "
                    f"{spec.tile_sizes}; {_PADDED_ROWS_LIMIT}"
                )

    def _padded_load(self, spec, width):
        """Kernel input tile ``spec`` held in rows ``width`` long: its load
        reads each row whole and fills the rest (``InputSpec.pad``).  The
        row is the landed tile's dim holding the input's last dim, any dim
        after it of one element (a permutation that puts a dim of one
        element after the row lands the row's elements as they are).

        Raises:
            CannotFuse: The tile holds part of its input's rows, or its
                load already pads or moves the last dim, which such a
                load is not built for.
        """
        loaded = spec.landed or spec
        names = {name: node for node, name in self.kernel.names.items()}
        source = names.get(loaded.source or loaded.name)
        # A piece of an input is loaded from its window alone (``region``,
        # ``pipeline._load_block``).
        extents = (
            loaded.region[1]
            if loaded.region is not None
            else loaded.source_shape or self.kernel.shapes.get(source, ())
        )
        order = loaded.permutation or tuple(range(len(extents)))
        bounds = tuple(extents[d] for d in order)
        sizes = loaded.tile_sizes
        row = order.index(len(extents) - 1) if bounds else 0
        if (
            not bounds
            or loaded.pad is not None
            or any(size != 1 for size in sizes[row + 1 :])
            or bounds[row] != sizes[row]
            or spec.tile_sizes[-1] != sizes[row]
        ):
            raise CannotFuse(
                f"{spec.name}: a load of part of its input's rows into rows "
                "padded to whole vectors is not built",
                not_built=True,
            )
        rank = len(sizes)
        rows = replace(
            loaded,
            tile_sizes=sizes[:row] + (width,) + sizes[row + 1 :],
            pad=(0,) * rank,
            bounds=bounds,
            pad_value=0.0,
        )
        if spec.landed is None:
            return rows
        return replace(
            spec,
            tile_sizes=tuple(spec.tile_sizes[:-1]) + (width,),
            landed=rows,
        )

    def _split_scalar_work(self, kernel_pass, tile, made, tile_data):
        """``kernel_pass`` as consecutive passes, each a run of its ops
        that are all scalar compute ops (no unit) or all not (the pass's
        units); a view or a result pick joins the run of the value it
        reads, or of its first reader.  ``made`` holds the kernel's
        buffers, the new scratch tiles appended.  A pass of a matrix-class
        unit is left whole: its GEMM's tiles hold many elements, and its
        GEMM does not run on the tile shapes alone (a conv's halo, an MX
        scale tile of fewer channels than a block)."""
        if tuple(kernel_pass.units) != VECTOR:
            return (kernel_pass,)
        graph = kernel_pass.graph
        entry_of, values = tile_data(kernel_pass)
        ops = [n for n in graph.nodes if n.op == "call_function"]
        on_cpu = {}
        for op in ops:
            if not (is_nop(op) or op.target is operator.getitem):
                on_cpu[op] = is_scalar_work(op, values)
            elif op.args[0] in on_cpu:
                on_cpu[op] = on_cpu[op.args[0]]
        # A view of a placeholder joins the run of its first reader.
        for op in reversed(ops):
            if op not in on_cpu:
                readers = [user for user in op.users if user in on_cpu]
                on_cpu[op] = bool(readers) and on_cpu[readers[0]]
        if not any(on_cpu.values()):
            return (kernel_pass,)
        if all(on_cpu.values()):
            return (replace(kernel_pass, units=HOST),)

        run_of, runs = {}, []
        for op in ops:
            if not runs or on_cpu[runs[-1][-1]] != on_cpu[op]:
                runs.append([])
            runs[-1].append(op)
            run_of[op] = len(runs) - 1
        handed = {}
        for op in ops:
            if any(
                run_of.get(user, run_of[op]) != run_of[op] for user in op.users
            ):
                handed[op] = self._handed_tile(op, values[op], tile, made)
        (results,) = [n for n in graph.nodes if n.op == "output"][0].args
        results = results if isinstance(results, (tuple, list)) else (results,)
        written = dict(zip(results, kernel_pass.out_specs))

        parts = []
        for index, run in enumerate(runs):
            part = torch.fx.Graph()
            env = {}
            inputs = [
                n
                for n in (*entry_of, *handed)
                if run_of.get(n) != index
                and any(run_of.get(user) == index for user in n.users)
            ]
            for value in inputs:
                env[value] = part.placeholder(value.name)
                env[value].meta = dict(value.meta)
            for op in run:
                env[op] = part.node_copy(op, env.__getitem__)
            outputs = [r for r in results if run_of.get(r) == index]
            outputs += [op for op in run if op in handed]
            outputs = list(dict.fromkeys(outputs))
            part.output(
                tuple(env[o] for o in outputs)
                if len(outputs) > 1
                else env[outputs[0]]
            )
            on_unit = not on_cpu[run[0]]
            parts.append(
                replace(
                    kernel_pass,
                    graph=part,
                    in_specs=tuple(
                        entry_of[v] if v in entry_of else handed[v]
                        for v in inputs
                    ),
                    out_specs=tuple(
                        written[o] if o in written else handed[o]
                        for o in outputs
                    ),
                    units=kernel_pass.units if on_unit else HOST,
                    scratch=kernel_pass.scratch if on_unit else (),
                    stores=kernel_pass.stores if index == len(runs) - 1 else (),
                    loads=kernel_pass.loads if index == 0 else (),
                )
            )
        return tuple(parts)

    def _quantized_tile(self, target, args, kwargs):
        """Reuse just output metadata within this planner. Different orders
        and passes still build their own graph, guards and buffers."""
        signature = tuple(_tile_arg(v) for v in (*args, *kwargs.values()))
        if None in signature:
            return target(*args, **kwargs)
        key = target, tuple(kwargs), signature, torch.get_default_dtype()
        known = self._tile_metadata.get(key)
        if known is not None:
            packed, specs = known
            outputs = tuple(
                torch.empty_strided(shape, stride, dtype=dtype, device="meta")
                for shape, stride, dtype in specs
            )
            return outputs if packed else outputs[0]

        result = target(*args, **kwargs)
        packed = type(result) is tuple
        outputs = result if packed else (result,)
        if all(type(v) is torch.Tensor for v in outputs):
            specs = tuple(_tile_arg(v) for v in outputs)
            if None not in specs:
                self._tile_metadata[key] = packed, specs
        return result

    def _tile_values(self, graph, entry_of):
        """What each node of a pass's ``graph`` computes on one tile, as a
        meta tensor: its placeholders hold their entries' tiles
        (``entry_of``), a kernel input passed whole its whole shape.  An op
        yielding a scalar, which a meta tensor cannot give, holds 0."""
        kernel = self.kernel
        values = {}
        for node in graph.nodes:
            if node.op == "placeholder":
                entry = entry_of[node]
                if isinstance(entry, int):
                    value = kernel.inputs[entry]
                    shape, dtype = kernel.shapes[value], kernel.dtypes[value]
                else:
                    spec, window = window_of(entry)
                    shape = window.sizes if window else spec.tile_sizes
                    dtype = spec.dtype or torch.float32
                values[node] = torch.empty(shape, dtype=dtype, device="meta")
            elif node.op == "call_function":
                returns = getattr(node.target, "_schema", None)
                if returns is not None and not all(
                    isinstance(r.type, torch.TensorType)
                    for r in returns.returns
                ):
                    values[node] = 0
                    continue
                args, kwargs = torch.fx.node.map_arg(
                    (node.args, node.kwargs), values.__getitem__
                )
                # A cast naming its device would copy out of the meta tile.
                if "device" in kwargs:
                    kwargs = {**kwargs, "device": torch.device("meta")}
                # Only the shape counts here, and a view of a repeated tile
                # (an expand's zero strides) merging the repeat into another
                # dim has no strides: it is taken as the reshape it is.
                target = (
                    torch.ops.aten.reshape.default
                    if node.target is _VIEW
                    else node.target
                )
                if (
                    returns is not None
                    and returns.name in _TILE_META_OPS
                    and not returns.overload_name
                ):
                    values[node] = self._quantized_tile(target, args, kwargs)
                else:
                    values[node] = target(*args, **kwargs)
        return values

    def _handed_tile(self, op, value, tile, made):
        """The scratch tile ``op``'s ``value`` is kept in between two parts
        of a split pass, written and read within each grid step."""
        rank = len(value.shape)
        every_step = (tuple(range(len(tile.grid))) or None,)
        logical = op.meta.get("dtype")
        spec = ScratchSpec(
            tuple(value.shape),
            value.dtype,
            name=self.made_name(op.name, made),
            logical_dtype=logical if isinstance(logical, str) else None,
            index_map=every_step + (None,) * (rank - 1) if rank else None,
        )
        made.append(spec)
        return spec

    def hold_reductions_whole(self, ops):
        """Hold whole the axes a reduction of ``ops`` reduces along when no
        tiling may split them.

        That is so for a reduction no unit carries across tiles: the
        reducer has a sum and a maximum only (``reduce_op``'s ``radd`` and
        ``rmax``, ``src/Params.h``), so
        a minimum, a variance or a product is a pass of its own on tiles
        that hold its dims whole.  It is so too for a reduction whose
        result meets, in an op computed from it, a value whose tile steps
        along one of those axes (an RMS norm's ``x * rsqrt(mean(x**2))``):
        a split reduction's result is finished on its last round only
        (``_split_reduction``), when that value's tile is the last round's
        block alone, so the blocks of the earlier rounds never meet it.
        """
        kernel = self.kernel
        for op in ops:
            if not is_reduction(op):
                continue
            source = op.args[0]
            rank = len(kernel.shapes[source])
            reduced = {self.axes[source][dim] for dim in reduced_dims(op, rank)}
            reduced.discard(None)
            carried = op_name(op) in REDUCER_OPS
            if carried and not self._meets_values_along(op, reduced):
                continue
            self.whole_axes |= reduced

    def _meets_values_along(self, reduction, axes):
        """Whether an op computed from ``reduction``'s result also reads a
        value that is not, whose tile steps along one of ``axes``."""
        kernel = self.kernel
        computed = set(kernel.values_of(reduction))
        pending = list(computed)
        readers = []
        while pending:
            for reader in kernel.readers(pending.pop()):
                if reader in readers:
                    continue
                readers.append(reader)
                made = kernel.values_of(reader)
                computed.update(made)
                pending.extend(made)
        return any(
            set(self.axes.get(operand, ())) & axes
            for reader in readers
            for operand in reader.all_input_nodes
            if operand not in computed
        )

    def dma_streams(self):
        """How many DMA streams does the sync pass give the kernel?

        A store per kernel result, and a load per kernel input an op reads (a
        lookup table or a constant one-element value, passed whole, is none),
        with one more per load that moves the input (``load_moves``) and per
        slice of an input, which a tile cutting the sliced dim loads as a run of
        its own.  The count is fixed by the kernel's structure: it is the most
        any tiling of it needs.
        """
        kernel = self.kernel
        streams = len(kernel.results)
        moved = {move.nodes[0] for move in self.load_moves.values()}
        for placeholder in kernel.inputs:
            if placeholder in kernel.whole:
                continue
            readers = self.tile_readers(placeholder)
            # A load that moves the input, and a slice a tile cutting the
            # sliced dim loads as a run of its own, are each a stream.
            apart = sum(
                1 for reader in readers if reader in moved or is_window(reader)
            )
            streams += apart + (apart < len(readers))
        return streams

    def tile_readers(self, placeholder):
        """The ops that read kernel input ``placeholder`` from its own
        tile, or from a slice of it."""
        return self.kernel.readers(placeholder)

    def fetched_window(self, value):
        """Is ``value`` a slice fetch 0 reads as a window of the buffer of
        what it slices: a slice no load moves (``load_moves``)?"""
        return is_window(value) and value not in self.load_moves

    def _begin(self):
        super()._begin()
        # The values a later pass computes again instead of reading, and
        # the divisors kept as their reciprocals.
        self._recomputed, self._inverted = {}, set()
        # The regions made so far: two ops of one kernel keep the same
        # statistic (a q and a k norm), each under a name of its own.
        self._regions_made = []
        # The guards of the rounds each value is ready on, when narrower
        # than every step of its chain: a split reduction's result on its
        # last round, and what is computed from it.
        self._ready_after = {}
        # Each result of a multi-output op whose pass writes it through
        # the relayouts that only read it -> the last of them.
        self._result_views = {}
        # The cat pieces a pass wrote through a window of the cat's buffer.
        self._windowed_pieces = set()
        # Each cat -> ``(piece, position)`` of its pieces that are kernel
        # inputs, which a load puts into their windows of the cat's buffer
        # (``_load_outside_pieces``).
        self._outside_pieces = {}
        # Each such piece the grid steps along the joined dim -> ``(dim,
        # start, guards)`` (``_outside_piece_window``).
        self._moving_pieces = {}
        # Each value a finished pass writes to its own buffer -> that pass.
        self._writer_of = {}
        # The passes that only renamed a value its readers and the store
        # then read where the renamed value is kept
        # (``_read_renamed_in_place``): none is built.
        self._read_in_place = set()
        # The dequantizes an add's stage mac applies to the codes it
        # fetches (``_scales_side_operand``): their input is the buffer.
        self._side_dequantized = set()
        # The values a pass walking short rows as whole vectors writes
        # (``_short_rows``).
        self._row_padded = set()

    def stages_in_place(self, draft):
        """A pass of the vector pipeline never writes the tile it reads: a
        bank serves one request beat a cycle on one port (``banks.py``),
        so a pass reading and writing one bank runs at half its lane rate.
        An in-place chain alternates between two tiles in different banks
        instead (ping-pong staging, ``PassPlanner._stage_in_place``), unless
        the planner is not ``staged``: the pass then writes the tile it
        reads, which the bank model prices at half rate."""
        return (
            self.staged and draft.units == VECTOR and draft.stream is not None
        )

    def regions(self, op, tile):
        """The regions an expanded ``op`` keeps between its internal
        passes, as ``Draft.regions``: a statistic is one value per row,
        held across a lane group, and a tile-sized region the whole tile.

        Raises:
            CannotFuse: ``tile`` cuts a dim the op reduces; a row op is not
                split along its normalized dim, which the fusion design
                leaves for later.  Or a row is over the ``REDUCE_LIMIT``
                vectors of ``config.reducer_lanes`` one reduce pass folds,
                each of the toolchain's passes reducing the whole row
                (``reduce_count``, 10 bits, ``src/Params.h``;
                ``toolchain/Softmax.h``, ``LayerNorm.h``, ``RMSNorm.h``).
        """
        name = op_name(op)
        if name not in _REGIONS:
            return ()
        source = op.args[0]
        rank = len(self.kernel.shapes[source])
        if "softmax" in name:
            reduced = {get_arg_value(op, 1, "dim", -1) % rank}
        else:
            normalized = get_arg_value(op, 1, "normalized_shape") or ()
            reduced = set(range(rank - len(normalized), rank))
        for dim in reduced:
            axis = self.axes[source][dim]
            if axis is not None and tile.count(axis) > 1:
                raise CannotFuse(
                    f"a tile of {tile.sizes[axis]} cuts the "
                    f"{tile.extents[axis]} elements {name} reduces (decided: "
                    "fusion README, One loop per kernel, Tiles)"
                )
        whole = self.tile_of(source, tile)
        row = math.prod(whole[dim] for dim in reduced)
        lanes = self.config.reducer_lanes
        if math.ceil(row / lanes) > REDUCE_LIMIT:
            raise CannotFuse(
                f"a row of {row} elements {name} reduces is over the "
                f"{REDUCE_LIMIT} vectors of {lanes} one reduce pass folds "
                "(RTL src/Params.h, reduce_count)"
            )
        statistic = list(whole)
        for dim in reduced:
            statistic[dim] = 1
        statistic[max(reduced)] = self.config.vector_lanes
        dtype = self.kernel.dtypes[source]
        statistics, tiles = _REGIONS[name]
        shapes = [(key, tuple(statistic)) for key in statistics]
        shapes += [(key, whole) for key in tiles]
        regions = []
        for key, shape in shapes:
            region_name = self.made_name(key, self._regions_made)
            spec = ScratchSpec(shape, dtype, name=region_name)
            self._regions_made.append(spec)
            regions.append((key, spec))
        return tuple(regions)

    # ------------------------------------------------------------------
    # Splitting a chain into launches of the vector pipeline
    # ------------------------------------------------------------------

    def classify(self, op, stream, tile, pipeline=None):
        """``stages.classify`` of ``op``, a relayout judged on the tile and
        on ``pipeline``, the ``Pipeline`` of the pass it would join, if
        any: only a pass that reads no buffer has a producing unit whose
        writer may store it (``permute_kind``)."""
        kind, side = classify(self.kernel, op, stream)
        if kind == "permute":
            writer = pipeline is not None and not pipeline.reads_buffer
            kind = self.permute_kind(op, tile, writer)
        if kind == "div" and op.args[1] in self._inverted:
            # The divisor is kept as its reciprocal.
            kind = "mul"
        return kind, side

    def permute_kind(self, op, tile, writer=False):
        """Which stage rule does the ``permute`` / ``transpose`` ``op``
        take on ``tile``?  ``writer`` says the op would join a producing
        unit's pass, whose writer may store it; unused here, as only a
        matrix-class unit's writer does (``MatrixPlanner.permute_kind``).

        ``"rename"`` when it only moves dims of one element.  When the
        first stream's fetcher reads the tile permuted so
        (``stages.fetch_mode``; its dtype is checked once,
        ``refuse_unfetchable_reads``): ``"tiled_permute"`` in tiled mode on a
        source of other than ``pe_array_size[1]`` rows (the build's
        ``OC_DIMENSION``) once its dims of one element are dropped
        (``squeezed_permute``), whose vectors no operand stream follows
        (``Pipeline``), else ``"permute"``.  Otherwise ``"alone"``: no
        fetcher reads it.

        Tiled mode reads ``OC_DIMENSION`` source rows per block and the
        blocks along the rows innermost (``map_vector_operations``,
        ``toolchain/VectorOps.h``; ``VectorFetch::feed_data_0``,
        ``src/vector_unit/VectorFetch.h``), so its vectors come row-major,
        as fetches 1 and 2 deliver theirs, only when the source has one
        block of rows.
        """
        if not self.moves_elements(op, tile):
            return "rename"
        pack = self.config.pe_array_size[1]
        sizes = self.tile_of(op.args[0], tile)
        order = permutation(op, len(sizes))
        mode = fetch_mode(order, sizes, pack)
        if mode is None:
            return "alone"
        squeezed, _ = squeezed_permute(order, sizes)
        if mode == TILED and squeezed[-2] != pack:
            return "tiled_permute"
        return "permute"

    def schedule(self, ops, tile, draft=None, value=None, guards=()):
        """Split ``ops`` into passes by the pipeline's stage rule.

        A pass stays open while its result is on the pipeline.  Each op
        joins the newest open pass that takes it (``_join``): it reads the
        value on that pipeline, the value needs no buffer, and a stage and
        a stream are free for it; an op none takes opens a pass
        (``_open``).  A pass ends, writing its result, at once when the
        result needs a buffer whichever op reads it (``_needs_buffer``),
        else when an op reads the result from a buffer, and at the end of
        the walk.  A relayout that takes no stage goes with the op that
        reads it, and a slice of a kernel input is the window its reader
        reads the input's tile through: only the first stream's fetch
        slices, so the op that reads a slice opens a pass on it.  A pass
        the pipeline cannot run -- an op no stage rule places on the pass
        it opens, a permute no fetcher reads on this tiling, an op no
        stage computes -- has no list, which ``CannotFuse`` says.

        Args:
            ops: The ops, in graph order.
            tile: The tiling.
            draft: A pass already open that the ops may join -- a
                producing unit's, its ``stream`` set -- or ``None``.
            value: The value on that pass's pipeline.
            guards: The guards of every pass opened here.

        Returns:
            The passes in the order they ended, each behind the passes
            whose results it reads; none that only renamed a value its
            readers and the store read where it is kept.
        """
        # The open passes, the oldest result first, and the ended ones.
        open_passes, ended = [], []
        returned_windows = []

        def end(open_pass):
            # The relayouts still waiting stay in the pass they followed.
            open_pass.draft.steps += open_pass.deferred
            self._write(open_pass.draft, open_pass.value, tile)
            open_passes.remove(open_pass)
            ended.append(open_pass.draft)

        def hold(open_pass):
            # Its result is the newest.  A reduction kept as its reciprocal
            # is decided now, before an op reading it from a buffer is
            # placed on another open pass.
            open_passes.append(open_pass)
            self._keep_reciprocal(open_pass.draft, open_pass.value)
            if self._needs_buffer(open_pass.value, open_pass.draft):
                end(open_pass)

        if draft is not None:
            hold(OpenPass(draft, value))
        for op in ops:
            if op.target is operator.getitem:
                continue
            if is_window(op):
                # A window is the read of the op that takes it; one the
                # kernel returns is stored once its value is kept.
                if op in self.kernel.results:
                    returned_windows.append(op)
                continue
            if is_pooling(op):
                self._check_pool_taps(op, tile)
            # The open passes whose results the op reads, itself or
            # through a slice, the newest first.
            operands = set()
            for operand in op.all_input_nodes:
                while self.fetched_window(operand):
                    operand = operand.args[0]
                operands.add(operand)
            read = [
                open_pass
                for open_pass in reversed(open_passes)
                if operands.intersection(self._written(open_pass.value))
            ]
            if op_name(op) == "cat":
                # A cat is the buffer its pieces are written into
                # (``_write``); a piece on a pipeline ends its pass there.
                for open_pass in read:
                    end(open_pass)
                self._check_pieces_written(op)
                continue
            if self._rename_written(op, tile):
                continue
            window = next(
                (a for a in op.all_input_nodes if self.fetched_window(a)), None
            )
            taker = None
            # A pass that only expands a buffer's value cannot end: its
            # readers would read the expansion where the buffer keeps it,
            # which no fetch does (``_read_renamed_in_place``).  The op
            # tries it first, so the pass's fetch repeats the value for it.
            candidates = sorted(
                reversed(open_passes),
                key=lambda open_pass: not self._only_expands(open_pass, tile),
            )
            for open_pass in candidates:
                if self._takes_unstaged(op, ops, open_pass, tile):
                    taker = open_pass
                    break
                if self._join(op, open_pass, window, ended, tile, guards):
                    taker = open_pass
                    break
            opens = taker is None
            if opens:
                again = [o for o in op.all_input_nodes if o in self._recomputed]
                head = self._head_relayouts(op, read, again, window, tile)
            # Every other value the op reads, it reads from a buffer.
            for open_pass in read:
                if open_pass is not taker:
                    end(open_pass)
            if opens:
                taker = self._open(op, head, again, window, ended, tile, guards)
            else:
                open_passes.remove(taker)
            hold(taker)
        for open_pass in list(open_passes):
            end(open_pass)
        for window in returned_windows:
            self._store_returned_window(window, ended, tile)
        return [d for d in ended if d not in self._read_in_place]

    def _only_expands(self, open_pass, tile):
        """Whether ``open_pass`` has computed nothing and its first fetch
        repeats the buffer it reads: its steps move no element, one at
        least an expand, and its stream neither permutes nor slices (the
        toolchain sets ``vector_fetch_0_broadcast`` only on such a read,
        ``map_vector_operations`` in ``toolchain/VectorOps.h``)."""
        stream = open_pass.draft.stream
        steps = open_pass.draft.steps + open_pass.deferred
        if stream is None or not stream.reads_buffer:
            return False
        if stream.permuted or stream.sliced:
            return False
        return any(op_name(step) == "expand" for step in steps) and all(
            isinstance(step, torch.fx.Node)
            and self.classify(step, None, tile)[0] == "rename"
            for step in steps
        )

    def reads_broadcast(self, op, value, tile):
        """Does elementwise ``op`` read ``value`` broadcast onto its larger
        tile, each element at several positions?  Every step of a pipeline
        pops one vector of its input stream for one output vector
        (``VectorPipeline::run``, ``src/vector_unit/VectorPipeline.h``;
        ``write_vector_output``, ``src/vector_unit/OutputController.h``), so
        such an op takes ``value`` on a pipeline only when the pass's first
        fetch repeats it (``_fetch_broadcasts``).  Else it reads ``value``
        from a buffer, through a fetch whose address steps by 0 along the
        broadcast dims (``vector_fetch_0_mode`` 2,
        ``src/vector_unit/VectorFetch.h``).  A value that only views or
        expands a one-element kernel input is no stream: that element is an
        operand the instruction carries (``KernelGraph.whole``)."""
        if not is_elementwise_node(op):
            return False
        source = value
        while is_view(source) or op_name(source) == "expand":
            source = source.args[0]
        kernel = self.kernel
        if source in kernel.whole and math.prod(kernel.shapes[source]) == 1:
            return False
        return math.prod(self.tile_of(value, tile)) < math.prod(
            self.tile_of(op, tile)
        )

    def _fetch_broadcasts(self, draft):
        """Does ``draft`` run whole at a broadcasting reader's larger tile?
        It does when the vector unit runs it alone, its stream is a buffer
        read that neither permutes, slices nor reduces, and it has written
        nothing and computed only elementwise ops and views, none reading a
        tensor beside the pipeline's value (``classify``): its first fetch
        then repeats each element along the broadcast dims
        (``vector_fetch_0_broadcast``, ``src/vector_unit/VectorFetch.h``;
        the toolchain sets them from the fused op's input and output shapes,
        ``toolchain/VectorOps.h``) and every op is computed at each
        position.  The pass then reads no more than the reader's pass would
        read back from a buffer, and saves writing it.  An op with an
        operand stream would read that stream again at each repeat, so its
        value is written instead.  A dequantize the pass holds as the scale
        of the next op's operand (``_scales_side_operand``) is no such op:
        that op's stage fetches the operand at its own tile."""
        stream = draft.stream
        if not (
            draft.units == VECTOR
            and stream.reads_buffer
            and not (stream.permuted or stream.sliced or stream.reduced)
            and not draft.writes
        ):
            return False
        value = None
        for step in draft.steps:
            if step in self._side_dequantized:
                continue
            if (
                not isinstance(step, torch.fx.Node)
                or not (is_elementwise_node(step) or is_view(step))
                or classify(self.kernel, step, value)[1]
            ):
                return False
            value = step
        return True

    def _needs_buffer(self, value, draft):
        """Must ``draft`` write ``value``, the value on its pipeline,
        whichever op reads it?  It must when the pass streams nothing on
        (a host pass), when no op names the value (a token), and when the
        kernel returns every result of it: a kernel result is stored."""
        if draft.stream is None or not isinstance(value, torch.fx.Node):
            return True
        results = self.kernel.results
        return all(made in results for made in self.kernel.values_of(value))

    def _written(self, value):
        """The values a pass writes when it ends with ``value`` on its
        pipeline, as the ops that read them name them: ``value``, each
        result of a multi-output one, and for a result a relayout renamed
        (``_result_renamed``) that relayout."""
        return [
            self._result_views.get(result, result)
            for result in self.kernel.values_of(value)
        ]

    def _takes_unstaged(self, op, ops, open_pass, tile):
        """Does ``open_pass`` take ``op`` as an op that needs no stage of
        its own: a relayout its pass writes a result through
        (``_result_renamed``), or the scale of the operand the next op
        adds (``_scales_side_operand``)?  When so the op is placed on the
        pass, whose value stays on its pipeline."""
        draft, value = open_pass.draft, open_pass.value
        renamed = self._result_renamed(op, value, tile)
        if renamed is not None:
            # It moves no element, so the pass that computes the result
            # writes it through the relayout.
            draft.steps.append(op)
            self._result_views[renamed] = op
            return True
        if self._scales_side_operand(
            op, ops, value, draft, open_pass.deferred, tile
        ):
            self._side_dequantized.add(op)
            draft.steps.append(op)
            draft.read(op.args[0])
            return True
        return False

    def _join(self, op, open_pass, window, ended, tile, guards):
        """Does ``open_pass`` take ``op`` behind the value on its pipeline?
        When so, ``op`` is placed on it.

        It does when ``op`` reads that value, the value may stay on the
        pipeline (``_flows_on``), and the op is a relayout that takes no
        stage, which then waits for its reader (``OpenPass.deferred``); a
        reduction the pass has a way to (``reduce``); or an op whose
        other operands are in buffers, none a slice, with a stage and a
        stream free.  The op's result is then the value on the pipeline,
        and a value other ops read too is theirs to compute again
        (``_recomputed``).  A permute no fetcher reads on this tiling
        (``permute_kind``'s ``"alone"``) joins no pass, as it opens none.

        Args:
            op: The op.
            open_pass: The open pass.
            window: The slice ``op`` reads, or ``None``.
            ended: The passes ended so far; the passes of a reduction
                ahead of the one holding its result are added.
            tile: The tiling.
            guards: The guards of the passes the walk opens.

        Returns:
            Whether the pass took ``op``.
        """
        kernel = self.kernel
        draft, value = open_pass.draft, open_pass.value
        deferred = open_pass.deferred
        if value not in op.all_input_nodes:
            return False
        if not self._flows_on(value, op, draft, deferred, tile):
            return False
        kind, side = self.classify(op, value, tile, draft.stream)
        if op_name(op) in PERMUTE_OP_NAMES and kind == "alone":
            # No fetcher reads it on any pass: opening one says why.
            return False
        if self._moves_window_off_fetch_0(draft, deferred, op, tile):
            return False
        # What computes the value, for its other readers.
        ahead = (draft.steps + deferred, list(draft.reads))
        reduced = None
        if kind in REDUCE_KINDS:
            reduced = self.reduce(op, tile, draft, deferred, draft.guards)
        if kind in ("rename", "cast"):
            deferred.append(op)
        elif reduced is not None:
            ended.extend(reduced[:-1])
            open_pass.draft, open_pass.deferred = reduced[-1], []
        elif (
            # A slice beside the pipeline's value would arrive on a fetch
            # that reads dense blocks only.
            window is None
            and self._operands_kept(op, value, draft, deferred)
            and self._take(draft, op, value, kind, side, tile)
        ):
            draft.steps += deferred + [op]
            self._note_moves(draft, deferred + [op], tile)
            if draft.guards != tuple(guards):
                # Ready only on the rounds the pass runs on.
                for item in kernel.values_of(op):
                    self._ready_after[item] = draft.guards
            self._read_operands(draft, op, value)
            draft.regions += self.regions(op, tile)
            open_pass.deferred = []
        else:
            return False
        open_pass.value = op
        if len(kernel.readers(value)) > 1:
            # No buffer holds the value: its other readers compute it
            # again (``_flows_on``).
            self._recomputed[value] = ahead
        return True

    def _moves_window_off_fetch_0(self, draft, deferred, op, tile):
        """Would ``op`` joining ``draft``, a pass whose fetch 0 streams a
        pitched window (``_pitched_run``), have fetch 0 stream another read
        (``_fetch_0_read``), leaving the window to a side fetch, which reads
        none (``_PITCHED_FETCH_LIMIT``)?  ``op`` then opens a pass of its
        own, which reads what the window's pass writes."""
        pitched = {
            read
            for read in draft.reads
            if isinstance(read, torch.fx.Node)
            and self.fetched_window(read)
            and self._pitched_window(read, tile)
        }
        if not pitched:
            return False
        ops = [
            step
            for step in draft.steps + deferred
            if isinstance(step, torch.fx.Node) and not is_view(step)
        ]
        if not ops:
            return False
        return _fetch_0_read(ops, pitched) != _fetch_0_read([*ops, op], pitched)

    def _pitched_window(self, window, tile):
        """Whether a read walks the slice ``window`` of the tile of what it
        slices as runs a pitch apart (``_pitched_run``)."""
        source = window.args[0]
        offsets, sizes, steps = self.slice_window(window, source, tile)
        return (
            _pitched_run_in(self.tile_of(source, tile), offsets, sizes, steps)
            is not None
        )

    def _head_relayouts(self, op, read, again, window, tile):
        """Which relayouts waiting on an open pass go to the head of the
        pass ``op`` opens?

        Those of the newest pass of ``read`` whose last relayout ``op``
        alone reads, when the kernel does not return it, ``op`` reads no
        slice and a new pass can open with them (``_heads_a_pass``); that
        pass then holds the value ahead of them, which it writes.  Other
        relayouts stay in the pass they followed: those that end in a
        kernel result, whose tile their pass stores, or in a value
        several passes read, and those no new pass can open with.

        Args:
            op: The op opening a pass.
            read: The open passes whose results ``op`` reads, the newest
                first.
            again: The operands of ``op`` its pass computes again
                (``_recomputed``).
            window: The slice ``op`` reads, or ``None``.
            tile: The tiling.

        Returns:
            The relayouts, in order; an empty list when none goes with
            ``op``.
        """
        if window is not None:
            return []
        kernel = self.kernel
        for open_pass in read:
            relayouts = open_pass.deferred
            if (
                relayouts
                and set(kernel.readers(relayouts[-1])) == {op}
                and relayouts[-1] not in kernel.results
                and self._heads_a_pass(relayouts, again, tile)
            ):
                open_pass.value, open_pass.deferred = relayouts[0].args[0], []
                return relayouts
        return []

    def _open(self, op, head, again, window, ended, tile, guards):
        """Open a pass with ``op``, which no open pass took and whose
        operands are in buffers.

        Args:
            op: The op.
            head: The relayouts ``op`` reads that open the pass ahead of
                it (``_head_relayouts``).
            again: The operands of ``op`` no buffer holds: the pass
                computes the first again at its head (``_recomputed``).
            window: The slice ``op`` reads, which the pass opens on, or
                ``None``.
            ended: The passes ended so far; the passes of a reduction
                ahead of the one holding its result are added.
            tile: The tiling.
            guards: The guards of the passes the walk opens.

        Returns:
            The ``OpenPass`` holding ``op``'s result.

        Raises:
            CannotFuse: The pipeline cannot run a pass that opens with
                ``op``: a permute no fetcher reads on this tiling, or an
                op no stage rule places (``opening_refusal``).
        """
        kernel = self.kernel
        draft = Draft(guards=self._guards_after(op, guards), stream=Pipeline())
        if head:
            draft.read(head[0].args[0])
        stream = None
        if again:
            # The op reads a value no buffer holds: its pass computes
            # the value again at its head.
            stream = again[0]
            chain, reads = self._recomputed[stream]
            draft.steps += chain
            draft.reads += reads
            folds = self._replay(chain, draft.stream, tile)
            if folds is None:
                # ``_flows_on`` replayed the chain on a free pipeline too.
                raise RuntimeError(
                    f"{kernel.node.name}: the ops computing {stream.name} "
                    "no longer fit the pass that computes it again"
                )
            draft.folds.update(folds)
            # A norm or softmax computed again keeps its own regions.
            for step in chain:
                draft.regions += self.regions(step, tile)
        if window is not None:
            if again:
                # ``_flows_on`` keeps a value a slice's reader reads in
                # a buffer.
                raise RuntimeError(
                    f"{kernel.node.name}: {op_name(op)} reads a slice "
                    "beside a value its pass computes again"
                )
            # Only the first stream's fetch slices.
            stream = window
            draft.read(window)
            draft.stream.sliced = True
        kind, side = self.classify(op, stream, tile)
        if kind in REDUCE_KINDS:
            # An operand the pass computes at its head -- the relayouts
            # there, or the value it computes again -- has no buffer: the
            # pass reads what that head reads instead.
            draft.steps += head
            if op.args[0] not in draft.steps:
                draft.read(op.args[0])
            reduced = self.reduce(op, tile, draft, [], draft.guards)
            ended.extend(reduced[:-1])
            return OpenPass(reduced[-1], op)
        for relayout in head:
            draft.stream.take(*self.classify(relayout, None, tile))
        if op_name(op) in PERMUTE_OP_NAMES and kind == "alone":
            raise CannotFuse(
                f"{op.name} is a permute no fetcher reads on this "
                f"tiling; {_PERMUTE_FETCH_LIMIT}"
            )
        refusal = opening_refusal(kernel, op, kind, side, draft.stream)
        if refusal is not None:
            if again:
                raise RuntimeError(
                    f"{kernel.node.name}: {op_name(op)} no longer opens "
                    f"the pass that computes its operand again: {refusal}"
                )
            raise CannotFuse(refusal)
        folds = self._side_fetch_fold(
            op, stream, draft.stream, tile, draft.reads
        )
        if folds is None:
            shapes = [
                list(self.tile_of(a, tile))
                for a in op.all_input_nodes
                if a in kernel.shapes
            ]
            raise CannotFuse(
                f"{op.name} on {list(self.tile_of(op, tile))} reads "
                f"{shapes}, and no fold of its dims fits its side fetch; "
                f"{_SIDE_FETCH_LIMIT}"
            )
        if folds:
            draft.folds[op] = folds
        draft.steps += head + [op]
        self._note_moves(draft, head + [op], tile)
        self._read_operands(draft, op, stream)
        draft.regions += self.regions(op, tile)
        return OpenPass(draft, op)

    def _store_returned_window(self, window, drafts, tile):
        """Store kernel result ``window``, a slice of a value the kernel
        computes, from the tile a pass keeps that value in, reading the
        window where it is kept (``_store_from``).

        Args:
            window: The returned slice.
            drafts: The passes scheduled so far.
            tile: The tiling.

        Raises:
            CannotFuse: No pass keeps the sliced value in a tile, or the
                window is strided, which the store does not read in one
                run (``refuse_read_through_copy``).
        """
        kept = window.args[0]
        if not any(
            value is kept for draft in drafts for _, value in draft.writes
        ):
            raise CannotFuse(
                f"{window.name} returns a slice of {kept.name}, which no "
                "pass keeps in a tile; storing it from the pipeline is not "
                "built",
                not_built=True,
            )
        if not self._store_from(window, window, tile):
            refuse_read_through_copy(
                self.kernel,
                f"the store cannot read {window.name}, a slice of "
                f"{kept.name}, where it is kept; {_STORE_LIMIT}",
            )

    def _rename_written(self, op, tile):
        """Have the finished pass that wrote ``op``'s operand write ``op``
        instead, when ``op`` is a relayout that moves no element and the
        operand's only reader, and the kernel does not return the operand:
        a view needs no pass of its own.  The pass is a vector pass; a
        producing unit's keeps its steps.

        Returns:
            Whether the pass took ``op``.
        """
        kernel = self.kernel
        source = op.args[0] if op.args else None
        if not isinstance(source, torch.fx.Node):
            return False
        writer = self._writer_of.get(source)
        if writer is None or (source, source) not in writer.writes:
            return False
        if set(writer.units) - set(VECTOR):
            # A producing unit's pass counts the steps behind its own as
            # ops riding it (``MatrixPlanner._finish_units``).
            return False
        if source in kernel.results or kernel.readers(source) != [op]:
            return False
        if self.classify(op, source, tile)[0] != "rename":
            return False
        writer.steps.append(op)
        writer.writes[writer.writes.index((source, source))] = (op, op)
        del self._writer_of[source]
        self._writer_of[op] = writer
        return True

    def _check_pool_taps(self, pool, tile):
        """Check that ``tile`` holds every tap the windows of ``pool`` read,
        a pool reading the tile another pass of the kernel wrote.

        The pool's fetch takes a tap outside the tile it reads for padding
        (the ``in_bound`` test of fetch 0's tiled mode in
        ``VectorFetch::send_request_0`` and the ``is_maxpool`` fill in
        ``VectorFetch::feed_data_0``, ``src/vector_unit/VectorFetch.h``), so
        along a dim the grid cuts a
        window may neither pad nor reach into the next tile: the windows
        must be disjoint, as when the stride covers the window, and the tile
        whole strides (``tile_shape``).  A dim the tile holds whole pads at
        the tensor's own edges.

        Raises:
            CannotFuse: A window that reads taps of a neighbouring tile (a
                halo); the search takes another tiling.
        """
        source = pool.args[0]
        rank = len(self.kernel.shapes[source])
        channels_last = pool.target in NHWC_OP_VARIANTS.values()
        spatial = (
            (rank - 3, rank - 2) if channels_last else (rank - 2, rank - 1)
        )
        window, stride, padding, dilation = pool_window(
            pool, self.kernel.shapes
        )
        for dim, k, s, p, d in zip(spatial, window, stride, padding, dilation):
            axis = self.axes[source][dim]
            if axis is None or tile.count(axis) == 1:
                continue
            if p == 0 and d * (k - 1) + 1 <= s:
                continue
            raise CannotFuse(
                f"a tile of {tile.sizes[axis]} cuts the windows of "
                f"{op_name(pool)}, which read taps of the neighbouring tile, "
                "and the fetch pads a tap outside its tile (RTL src/"
                "vector_unit/VectorFetch.h, the in_bound test of "
                "VectorFetch::send_request_0); a pool's halo on "
                "a cut tile is left for later (decided: fusion README, "
                "Special rules, Pools)"
            )

    def _result_renamed(self, op, value, tile):
        """Which result of ``value``, the multi-output op on the open
        pass, does ``op`` relayout without moving an element, as the only
        reader of the result (or of a relayout of it already taken)?

        Returns:
            The result, or ``None`` when ``value`` makes one value, the op
            reads none of its results, moves elements, or the value it
            reads is a kernel result or has other readers.
        """
        kernel = self.kernel
        if value is None or isinstance(value, Token) or value in kernel.shapes:
            return None
        source = op.args[0] if op.args else None
        for result in kernel.values_of(value):
            if self._result_views.get(result, result) is not source:
                continue
            if source in kernel.results or kernel.readers(source) != [op]:
                return None
            kind, _ = self.classify(op, source, tile)
            return result if kind == "rename" else None
        return None

    def _guards_after(self, op, guards):
        """The guards of a pass ``op`` opens: those of the rounds its
        operands are ready on (``_ready_after``), the narrowest, else
        ``guards``.  The ops behind a split reduction run on its last
        round, and so does what reads them."""
        found = [
            self._ready_after[operand]
            for operand in op.all_input_nodes
            if operand in self._ready_after
        ]
        chosen = max(found + [tuple(guards)], key=len)
        for value in self.kernel.values_of(op):
            if chosen != tuple(guards):
                self._ready_after[value] = chosen
        return chosen

    def _heads_a_pass(self, relayouts, again, tile):
        """Whether a new pass can open with ``relayouts``, after computing
        again the value of ``again``'s first entry when the op it opens for
        reads one (``_recomputed``)."""
        pipeline = Pipeline()
        if again:
            chain, _ = self._recomputed[again[0]]
            if not self._replay(chain, pipeline, tile):
                return False
        return all(
            pipeline.take(*self.classify(relayout, None, tile))
            for relayout in relayouts
        )

    def _note_moves(self, draft, ops, tile):
        """Mark ``draft`` as no pass that writes over a buffer it reads
        when ``ops`` hold a permute that moves elements of its tile: the
        fetch reads the tile in another order than the store writes it."""
        if any(
            op_name(op) in PERMUTE_OP_NAMES and self.moves_elements(op, tile)
            for op in ops
        ):
            draft.in_place = False

    def _replay(self, chain, pipeline, tile):
        """Place the ops of ``chain``, one pass's ops in order, on
        ``pipeline``.

        Returns:
            The folds of the ops whose side fetches walk them folded
            (``Draft.folds``); ``None`` when an op takes no stage or no
            fold lets its side fetch walk it (``_side_fetch_fold``).
        """
        stream, folds, reads = None, {}, []
        for step in chain:
            kind, side = self.classify(step, stream, tile)
            if not pipeline.take(kind, side, op=step):
                return None
            groups = self._side_fetch_fold(step, stream, pipeline, tile, reads)
            reads += step.all_input_nodes
            if groups is None:
                return None
            if groups:
                folds[step] = groups
            stream = step
        return folds

    def _flows_on(self, value, op, draft, deferred, tile):
        """Whether ``value`` may stay on the open pass's pipeline for
        ``op`` and take no buffer.

        It may not when its pass must write it whichever op reads it
        (``_needs_buffer``), nor when another reader reads it broadcast
        (``reads_broadcast``), or ``op`` does and the pass's first fetch
        cannot repeat it (``_fetch_broadcasts``).  Else it may when ``op`` is
        its only reader.  Read by several ops, it is computed again at the
        head of each other reader's pass when its ops and that reader fit
        one pipeline, as the toolchain's own softmax and layer norm do; a
        reader it does not fit, or whose pass already computes another of
        its operands again, makes it a buffer.
        """
        kernel = self.kernel
        if self._needs_buffer(value, draft):
            return False
        broadcast = self.reads_broadcast(op, value, tile)
        if broadcast and not self._fetch_broadcasts(draft):
            return False
        readers = kernel.readers(value)
        if len(readers) == 1:
            return True
        if any(op_name(reader) == "cat" for reader in readers):
            # The piece takes a buffer, which the cat cannot join
            # (``_check_pieces_written``).
            return False
        chain = draft.steps + deferred
        if (
            draft.guards
            or not draft.stream.reads_buffer
            or any(isinstance(step, Call) for step in chain)
        ):
            return False
        for reader in readers:
            if reader is op:
                continue
            if self.reads_broadcast(reader, value, tile):
                return False
            if any(self.fetched_window(a) for a in reader.all_input_nodes):
                # The reader's pass opens on the slice it reads.
                return False
            if any(
                operand is not value and operand in self._recomputed
                for operand in reader.all_input_nodes
            ):
                # The reader's pass computes another operand again at its
                # head, and its pipeline carries one value.
                return False
            pipeline = Pipeline()
            last_axis = blocks_along_last_axis(kernel, reader)
            kind, side = self.classify(reader, value, tile)
            if not (
                self._replay(chain, pipeline, tile) is not None
                and pipeline.take(kind, side, last_axis, reader)
                and self._side_fetch_fold(
                    reader,
                    value,
                    pipeline,
                    tile,
                    [a for step in chain for a in step.all_input_nodes],
                )
                is not None
            ):
                return False
        return True

    def _scales_side_operand(self, op, ops, value, draft, deferred, tile):
        """Does the open pass take ``op``, a per-tensor dequantize of a
        buffer, as the scale of the operand the next op adds to the
        pipeline's ``value``?  The add's stage multiplies the fetched
        codes by the scale on the way in (``op0_mac`` / ``op2_mac``:
        ``src0 + immediate * src1``, ``VectorPipeline::run_stage_0`` /
        ``run_stage_2``, ``src/vector_unit/VectorPipeline.h``), so the
        dequantize takes no stage.  Only when the add's result then flows
        on, one reader at a time, to a kernel result: a value several ops
        read is stored, and its readers keep their passes."""
        kernel = self.kernel
        if draft is None or op_name(op) != "dequantize":
            return False
        if value in op.all_input_nodes or op in kernel.results:
            return False
        if classify(kernel, op, None) != ("dequantize", 0):
            return False
        readers = kernel.readers(op)
        following = ops[ops.index(op) + 1 :]
        if readers != following[:1]:
            return False
        (consumer,) = readers
        if value not in consumer.all_input_nodes:
            return False
        kind, side = self.classify(consumer, value, tile)
        if kind not in ("add", "sub") or side != 1:
            return False
        if not self._flows_on(value, consumer, draft, deferred, tile):
            return False
        chain = consumer
        while chain not in kernel.results:
            after = kernel.readers(chain)
            if after and all(r.target is operator.getitem for r in after):
                # A multi-output op: its results are the kernel's.
                break
            if len(after) != 1:
                return False
            (chain,) = after
        return draft.stream.fork().take(kind, side)

    def _operands_kept(self, op, value, draft, deferred):
        """Whether every operand of ``op`` beside the pipeline's ``value``
        is in a buffer: a kernel input, or a value an earlier pass
        wrote."""
        inside = set(draft.steps) | set(deferred) | set(self._recomputed)
        inside -= self._side_dequantized
        return all(
            operand not in inside
            for operand in op.all_input_nodes
            if operand is not value
        )

    def _read_operands(self, draft, op, value):
        """Record the buffers ``op`` reads beside the pipeline's
        ``value``."""
        made = {
            step.value if isinstance(step, Call) else step
            for step in draft.steps
        }
        for operand in op.all_input_nodes:
            source = operand
            if source.target is operator.getitem and source.args[0] in made:
                continue
            if source is value or source in made:
                continue
            if source in self.kernel.whole or source not in self.kernel.shapes:
                continue
            draft.read(source)

    def _keep_reciprocal(self, draft, value):
        """Keep ``value``, the reduction ``draft`` ends with, as its
        reciprocal when every op reading it divides by it and the reducer
        has a reciprocal stage left: each divide is then a multiply stage
        (``classify``), and the pass writes the reciprocal.  No op joins
        such a pass after the reduction, as none streams a divisor, so the
        reciprocal is the pass's last step."""
        kernel = self.kernel
        if not isinstance(value, torch.fx.Node) or value in self._inverted:
            return
        readers = kernel.readers(value)
        divides = readers and all(
            op_name(r) == "div"
            and r.args[1] is value
            and r.args[0] is not value
            for r in readers
        )
        if (
            divides
            and value not in kernel.results
            and draft.stream is not None
            and draft.stream.reduced
            and draft.stream.take("reciprocal", 0)
        ):
            inverse = Token("reciprocal")
            draft.steps.append(Call(_RECIPROCAL, (value,), {}, inverse))
            draft.writes.append((inverse, value))
            self._inverted.add(value)

    def _write(self, draft, value, tile):
        """End ``draft`` under ``tile``: it writes ``value``, each result
        of it for a multi-output op, a cat's piece into its window of the
        cat's buffer.  A pass that only renames a value writes nothing, and
        is dropped: its readers and the store read the value where the
        value it renames is kept (``_read_renamed_in_place``).

        Raises:
            CannotFuse: As ``_read_renamed_in_place``.
        """
        if value is None or draft.writes:
            return
        kernel = self.kernel
        if self._moves_only(draft, tile):
            # The pass computes nothing: its value is read where the value
            # it renames is kept, or refused.
            self._read_renamed_in_place(draft, value, tile)
            self._read_in_place.add(draft)
            return
        if self._short_rows(draft.reads, tile) or any(
            self._broadcasts_rows(step, tile) for step in draft.steps
        ):
            self._row_padded.update(self._written(value))
        for written in self._written(value):
            cat = self._cat_written_by(written, tile)
            if cat is None:
                draft.writes.append((written, written))
                self._writer_of[written] = draft
                continue
            window = self._piece_window(cat, written, tile)
            # A pass writes one dense run: its output address is one base
            # offset plus a dense index of its loop counters, with no
            # stride (``OutputController::write_vector_address``,
            # ``src/vector_unit/OutputController.h:170-318``).  So the
            # tile holds one element of every dim ahead of the joined one.
            held = self.tile_of(cat, tile)
            dim = get_arg_value(cat, 1, "dim", 0) % len(held)
            if math.prod(held[:dim]) != 1:
                raise CannotFuse(
                    "a cat's piece is no contiguous run of a tile of "
                    f"{held}: a pass writes one dense run (RTL src/vector_unit"
                    "/OutputController.h, OutputController::"
                    "write_vector_address)"
                )
            draft.writes.append((written, cat))
            draft.windows[cat] = window
            # The window is part of the buffer, never what the pass reads.
            draft.in_place = False
            self._windowed_pieces.add(written)
            if written in kernel.results:
                # Stored from its run of the cat's tile (``stored_window``).
                self.window_stores[written] = cat

    def _read_renamed_in_place(self, draft, value, tile):
        """Have the readers of ``value`` and its store read it where the one
        value ``draft`` reads is kept, ``draft`` only renaming that value
        into ``value``: record a reader's read in ``view_reads``, the
        store's in ``window_stores``.

        A reader in the kernel reads it so when the renames only regroup
        the value: views, and permutes that move no element of the tile.
        The regrouped tile is the same bytes at the same addresses, and
        every unit reads a dense tile from one base address: the matrix
        unit (``InputController::fetcher``, ``src/matrix_unit/
        InputController.h``: one ``input_offset`` plus the row-major index
        of its loop counters), and each fetch stream of the vector unit
        (``VectorFetch::send_request_0/1/2``, ``src/vector_unit/
        VectorFetch.h``: its ``vector_fetch_*_offset`` plus the index of
        its loop counters).  A kernel result is stored from the kept
        value's tile when the store reads it in one run (``_store_from``).

        Raises:
            NotImplementedError: ``draft`` reads no one kernel value.
            CannotFuse: A reader in the kernel reads a rename that is no
                regroup (an expand), or the store cannot read the result
                where it is kept (``refuse_read_through_copy``); or as
                ``_store_from``.
        """
        kernel = self.kernel
        if len(draft.reads) != 1 or not isinstance(
            draft.reads[0], torch.fx.Node
        ):
            raise NotImplementedError(
                f"{kernel.node.name}: a pass that only renames "
                f"{value.name} reads {draft.reads}, not one kernel value"
            )
        (source,) = draft.reads
        views = list(draft.steps)
        if source in self.view_reads:
            # The value it renames is itself read where its source is kept.
            source, ahead = self.view_reads[source]
            views = ahead + views
        readers = kernel.readers(value)
        regroups = all(
            is_view(step) or op_name(step) in PERMUTE_OP_NAMES for step in views
        )
        if (
            readers
            and not regroups
            and all(
                unit_of(r, self.config).unit in (MATRIX, MVM) for r in readers
            )
        ):
            # The vector fetch's limits do not apply to a matrix-class
            # unit's operand.
            refuse_read_through_copy(
                kernel,
                f"{readers[0].name} reads {value.name}, a view of "
                f"{source.name}, as a matrix-unit operand; a pass that only "
                "copies a view into a buffer is not built",
                not_built=True,
            )
        if readers and not regroups:
            refuse_read_through_copy(
                kernel,
                f"{readers[0].name} cannot read {value.name}, a view of "
                f"{source.name}, where it is kept; {_REGROUP_LIMIT}",
            )
        if value in kernel.results and not self._store_from(
            value, source, tile
        ):
            refuse_read_through_copy(
                kernel,
                f"the store cannot read {value.name}, a view of "
                f"{source.name}, where it is kept; {_STORE_LIMIT}",
            )
        if readers:
            self.view_reads[value] = (source, views)

    def _store_from(self, value, source, tile):
        """Can the store read kernel result ``value`` from ``source``, the
        kernel value or window of one it names, where that value is kept?
        When so, record the store (``window_stores``).

        It cannot when a builder stores the result from a tile of its own
        (``spec_of_output`` is ``None``), or no one DMA descriptor reads the
        window (``lower_to_dma``, ``soc/emitter/DMALowering.h``, fits a
        descriptor to the bytes a copy moves): it is a stepped slice, it
        cuts the kept tile along more than one dim, or the run it cuts
        repeats along more dims than the descriptor's strided levels
        (``DMA_LEVELS``).

        A value another result is kept in is stored from that result's
        tile, at each of its stores (``PassPlanner._check_shared_store``).

        Raises:
            CannotFuse: The value is a kernel input; a store from an
                input's tile is not built.
        """
        if self.spec_of_output(value, tile) is None:
            return False
        kept = source.args[0] if is_window(source) else source
        if kept.op == "placeholder":
            raise CannotFuse(
                f"{value.name} renames the tile of kernel input "
                f"{kept.name}; storing a result from an input's tile is not "
                "built",
                not_built=True,
            )
        if is_window(source) and window_step(source) != 1:
            # A stepped slice, whose elements no run of the tile holds.
            return False
        kept_tile = tuple(self.tile_of(kept, tile))
        sizes = kept_tile
        if is_window(source) and (
            self.moving_window(source, kept, tile) is None
        ):
            sizes = tuple(self.slice_window(source, kept, tile)[1])
        cut = next(
            (dim for dim, size in enumerate(sizes) if size != kept_tile[dim]),
            None,
        )
        if cut is not None and (
            sum(size > 1 for size in sizes[:cut]) > DMA_LEVELS
            or sizes[cut + 1 :] != kept_tile[cut + 1 :]
        ):
            # Cut along several dims, or repeating its run along more
            # dims than a descriptor's levels.
            return False
        self.window_stores[value] = source
        return True

    def _moves_only(self, draft, tile):
        """Whether ``draft``, a vector pass, holds only relayouts that move
        no element of the tile it reads: no op of it computes its result.
        A pass that reads no tile spreads the one-element value its
        instruction carries (``KernelGraph.whole``) over its tile, so it
        computes its result and writes it."""
        if draft.stream is None or not draft.steps or not draft.reads:
            return False
        return all(
            isinstance(step, torch.fx.Node)
            and self.classify(step, None, tile)[0] == "rename"
            for step in draft.steps
        )

    # ------------------------------------------------------------------
    # A cat joined on chip
    # ------------------------------------------------------------------

    def _cat_written_by(self, piece, tile):
        """The cat whose buffer the pass computing ``piece`` writes it into,
        through a window, under ``tile``: the cat is the piece's only reader
        in the kernel and takes it once.  A piece the kernel returns is then
        stored from that window (``stored_window``), unless a builder
        stores it from a tile of its own.  ``None`` otherwise, when the
        piece has a buffer of its own (``_check_pieces_written``)."""
        if isinstance(piece, Token):
            return None
        readers = self.kernel.readers(piece)
        if len(readers) != 1 or op_name(readers[0]) != "cat":
            return None
        cat = readers[0]
        if cat.args[0].count(piece) != 1:
            return None
        if (
            piece in self.kernel.results
            and self.spec_of_output(piece, tile) is None
        ):
            return None
        return cat

    def stored_window(self, result, source, tile):
        """``PassPlanner.stored_window``; a piece of ``source``, a cat
        whose buffer its pass writes it into (``_cat_written_by``), is
        stored from its run of the cat's tile (``_piece_window``)."""
        if self._cat_written_by(result, tile) is source:
            return self._piece_window(source, result, tile)
        return super().stored_window(result, source, tile)

    def _piece_window(self, cat, piece, tile, position=None):
        """``(offsets, sizes)`` of the window of ``cat``'s buffer that its
        piece ``piece`` (the one at ``position`` when given) fills: a run
        of the joined dim, strided by every dim ahead of it the tile holds
        more than one element of.

        Raises:
            CannotFuse: ``tile`` cuts the dim the cat joins along, a window
                moving with the grid that the planner does not build.
        """
        kernel = self.kernel
        pieces = cat.args[0]
        if position is None:
            position = pieces.index(piece)
        rank = len(kernel.shapes[cat])
        dim = get_arg_value(cat, 1, "dim", 0) % rank
        held = self.tile_of(cat, tile)
        if held[dim] != kernel.shapes[cat][dim]:
            raise CannotFuse(
                f"a tile of {held[dim]} cuts the {kernel.shapes[cat][dim]} "
                "elements a cat joins; a piece's window that moves with the "
                "grid is not built",
                not_built=True,
            )
        offsets = [0] * rank
        offsets[dim] = sum(kernel.shapes[p][dim] for p in pieces[:position])
        return tuple(offsets), self.tile_of(piece, tile)

    def _outside_piece_window(self, cat, piece, position, tile):
        """The window of ``cat``'s buffer that ``piece``, the one at
        ``position`` and a kernel input or moved by its load, is loaded
        into (``_load_outside_pieces``): its run of the joined dim
        (``_piece_window``) when the tile holds that dim whole.  A tile
        that cuts it where the pieces meet holds a run of one piece on
        each step, which the piece is loaded into whole, from its own
        offset, on the steps whose run lies in it (``_moving_pieces``,
        ``_loaded_spec``).

        Raises:
            CannotFuse: The tile cuts the joined dim inside a piece, so a
                tile would hold runs of two pieces, which is not built.
        """
        kernel = self.kernel
        held = self.tile_of(cat, tile)
        dim = get_arg_value(cat, 1, "dim", 0) % len(held)
        full = kernel.shapes[cat][dim]
        if held[dim] == full:
            return self._piece_window(cat, piece, tile, position)
        size = held[dim]
        start = sum(kernel.shapes[p][dim] for p in cat.args[0][:position])
        end = start + kernel.shapes[piece][dim]
        axis = self.axes[cat][dim]
        grid_dim = None if axis is None else tile.grid_dims[axis]
        if (
            start % size
            or end % size
            or not isinstance(grid_dim, int)
            or self.axes[piece][dim] != axis
        ):
            raise CannotFuse(
                f"a tile of {size} cuts the {full} elements a cat joins "
                f"inside its piece {piece.name}; a tile holding runs of two "
                "pieces is not built",
                not_built=True,
            )
        first, last = start // size, end // size
        guards = []
        if first > 0:
            guards.append((grid_dim, first - 1, operator.gt))
        if last < tile.grid[grid_dim]:
            guards.append((grid_dim, last, operator.lt))
        self._moving_pieces[piece] = (dim, start, tuple(guards))
        return (0,) * len(held), held

    def _loaded_spec(self, placeholder, tile):
        """``PassPlanner._loaded_spec``; a cat's piece the grid steps along
        the joined dim (``_outside_piece_window``) is cut from its input
        ``start`` elements early along that dim, so the step whose run of
        the cat starts there loads its first block, and is loaded only on
        the steps whose run lies in it (``InputSpec.guards``).

        Raises:
            CannotFuse: The piece's load lands its tile through views
                (``InputSpec.landed``), whose dims the shift would have to
                follow, which is not built.
        """
        spec = super()._loaded_spec(placeholder, tile)
        moving = self._moving_pieces.get(placeholder)
        if moving is None:
            return spec
        dim, start, guards = moving
        if spec.landed is not None or spec.source_shape is not None:
            raise CannotFuse(
                f"{placeholder.name}, a cat's piece the grid steps along the "
                "joined dim, is landed through views; shifting such a load "
                "is not built",
                not_built=True,
            )
        source = dim if spec.permutation is None else spec.permutation[dim]
        rank = len(spec.tile_sizes)
        if spec.region is None:
            offsets, sizes = [0] * rank, list(self.kernel.shapes[placeholder])
            if spec.permutation is not None:
                sizes = [0] * rank
                for tile_dim, input_dim in enumerate(spec.permutation):
                    sizes[input_dim] = self.kernel.shapes[placeholder][tile_dim]
            steps = (1,) * rank
        else:
            offsets, sizes, steps = map(list, spec.region)
        offsets[source] -= start
        return replace(
            spec,
            region=(tuple(offsets), tuple(sizes), tuple(steps)),
            guards=guards,
        )

    def _check_pieces_written(self, cat):
        """Check that each piece of ``cat`` lands in the cat's buffer, so
        the ops behind read the cat where it is kept: a pass wrote a piece
        the kernel computes there, and a load puts a piece that is a
        kernel input, or one moved by its load (``load_moves``), there
        (``_load_outside_pieces``), strided or not.

        Raises:
            CannotFuse: A piece neither lands there -- a value with a
                buffer of its own (``_cat_written_by``; a split reduction's
                result, which its combine pass writes), or a slice of a
                kernel input: the cat's reader would fetch two buffers as
                one tile, and a fetch stream reads one buffer from one base
                address; or a piece passed whole, which is not built.
        """
        kernel = self.kernel
        for position, piece in enumerate(cat.args[0]):
            if piece in kernel.whole:
                raise CannotFuse(
                    f"{kernel.node.name}: a cat piece passed whole",
                    not_built=True,
                )
            if piece in self._windowed_pieces:
                continue
            if 0 in kernel.shapes[piece]:
                # An empty piece holds nothing to land in the buffer.
                continue
            if piece.op == "placeholder" or piece in self.load_moves:
                pieces = self._outside_pieces.setdefault(cat, [])
                pieces.append((piece, position))
                continue
            refuse_read_through_copy(
                kernel,
                f"{cat.name} joins {piece.name}, which no pass writes into "
                "the cat's buffer, and a vector fetch reads one buffer from "
                "one base address per stream (RTL src/vector_unit/"
                "VectorFetch.h, vector_fetch_0/1/2_offset in "
                "VectorFetch::send_request_0/1/2)",
            )

    @staticmethod
    def _read_buffer(value):
        """The value whose buffer a pass reads when it reads ``value``:
        beneath the windows, views and permutes a read folds in."""
        while value.op == "call_function" and (
            is_window(value)
            or is_view(value)
            or op_name(value) in PERMUTE_OP_NAMES
        ):
            value = value.args[0]
        return value

    def _load_outside_pieces(self, drafts, tile):
        """Have the passes that read or write each cat's buffer load the
        cat's pieces that are kernel inputs into their windows of it
        (``Draft.loads``), before they run, by the shared carrier rule
        (``carry_outside_loads``).  A pass reads the cat's buffer also
        through the views and permutes its read folds in (``_read_buffer``):
        a matrix op reads its operand so.  A DMA writes any window, strided
        or not, so the window is the piece's run of the joined dim in every
        row of the cat's tile.

        A piece a pass also reads keeps a tile of its own
        (``PassPlanner._passes``), which follows the piece's axes as the
        pass's other values do (``tile_shape``), not the run of the joined
        dim the cat's tile holds.  The two agree only on a tile holding the
        joined dim whole.

        Raises:
            CannotFuse: No pass reads or writes the cat's buffer, so no
                pass would carry the load, which is not built; a pass also
                reads a piece the grid steps along the joined dim, whose
                tile is then read under two tile maps, which is not built;
                or as ``_piece_window``.
        """
        # A pass reading a view in place reads the value it regroups
        # (``_read_views_in_place``).
        read = {
            self.view_reads.get(value, (value,))[0]
            for draft in drafts
            for value in draft.reads
        }
        for cat, pieces in self._outside_pieces.items():
            # A pass also reads values of its own making (``Token``s), which
            # are no window of the cat.
            touching = [
                draft
                for draft in drafts
                if any(kept is cat for _, kept in draft.writes)
                or any(
                    not isinstance(value, Token)
                    and self._read_buffer(value) is cat
                    for value in draft.reads
                )
            ]
            if not touching:
                raise CannotFuse(
                    f"no pass reads or writes the buffer of {cat.name}, "
                    "so none carries the load of its pieces from outside "
                    "the kernel; a kernel of loads only is not built",
                    not_built=True,
                )
            windows = [
                (piece, self._outside_piece_window(cat, piece, position, tile))
                for piece, position in pieces
            ]
            for piece, _ in pieces:
                if piece in self._moving_pieces and piece in read:
                    raise CannotFuse(
                        f"a pass reads {piece.name}, a piece of {cat.name} "
                        "the grid steps along the joined dim: a tile of it "
                        "in the pass's own tile map and its run of the cat "
                        "differ; reading both is not built",
                        not_built=True,
                    )
            self.carry_outside_loads(cat, windows, touching)

    # ------------------------------------------------------------------
    # Reductions
    # ------------------------------------------------------------------

    def _reduce_groups(self, sizes):
        """The reduced dims of a tile, innermost first, grouped into the
        fewest reduce passes: trailing dims merge while the merged row
        stays within ``REDUCE_LIMIT`` reducer vectors, each
        ``config.reducer_lanes`` elements.

        Args:
            sizes: The reduced dims' tile sizes, outermost first.

        Returns:
            How many trailing dims each pass reduces, the first pass
            first.

        Raises:
            CannotFuse: One dim alone is over the limit, which a pass may
                fold no more of (``reduce_count``, ``src/Params.h``); a
                tile's row is cut into dims that fit first
                (``_row_digits``).
        """
        lanes = self.config.reducer_lanes
        groups, remaining = [], list(sizes)
        while remaining:
            taken, row = 0, 1
            while remaining[: len(remaining) - taken]:
                size = remaining[len(remaining) - taken - 1]
                if math.ceil(row * size / lanes) > REDUCE_LIMIT:
                    break
                row *= size
                taken += 1
            if not taken:
                raise CannotFuse(
                    f"a row of {remaining[-1]} elements is over the "
                    f"{REDUCE_LIMIT} vectors of {lanes} one reduce pass folds "
                    "(RTL src/Params.h, reduce_count); folding it over "
                    "several reduce passes is not built"
                )
            groups.append(taken)
            remaining = remaining[: len(remaining) - taken]
        return groups

    def _row_digits(self, sizes):
        """The reduced dims of a tile, ``sizes`` outermost first, with each
        dim over the ``REDUCE_LIMIT`` vectors of ``config.reducer_lanes``
        one reduce pass folds cut into digits that fit: the innermost digit
        is the dim's largest factor that fits (whole vectors, when the dim
        is), and the rest is cut again while it does not.  A tile holds a
        reduced dim contiguously, so the cut is a view of the tile, and
        each digit is folded by a reduce pass (``_reduce_groups``).

        Raises:
            CannotFuse: A dim with no factor but 1 that fits, which no view
                cuts into rows a pass folds; that is not built.
        """
        lanes = self.config.reducer_lanes
        widest = REDUCE_LIMIT * lanes
        digits = []
        for size in sizes:
            inner = []
            while size > widest:
                factor = max(
                    (
                        f
                        for d in range(1, math.isqrt(size) + 1)
                        if size % d == 0
                        for f in (d, size // d)
                        if f <= widest and (size % lanes or f % lanes == 0)
                    ),
                    default=1,
                )
                if factor == 1:
                    raise CannotFuse(
                        f"a row of {size} elements is over the "
                        f"{REDUCE_LIMIT} vectors of {lanes} one reduce pass "
                        "folds (RTL src/Params.h, reduce_count), and no "
                        "factor of it fits one pass; a row cut otherwise is "
                        "not built",
                        not_built=True,
                    )
                inner.insert(0, factor)
                size //= factor
            digits += [size, *inner]
        return digits

    def reduce(self, op, tile, draft, deferred, guards):
        """End the open pass ``draft`` in the reduction ``op``.

        A reduction over dims a tile holds whole is one reduce pass per
        group of trailing dims (``_reduce_groups``), each reading the row
        values the one before wrote; a dim longer than one pass folds is
        first cut into digits that fit (``_row_digits``), a view of the
        tile.  One whose dims the grid splits folds
        its first group on every step, writing the step's partials to a
        slot of their own, and folds the slots on the last step
        (``_split_reduction``).

        Args:
            op: The ``sum`` / ``mean`` / ``amax``.
            tile: The tiling.
            draft: The open pass, reading ``op``'s operand.
            deferred: Relayouts waiting to join ``draft`` ahead of ``op``.
            guards: The guards of the kernel's passes around ``op``.

        Returns:
            The passes: ``draft`` first, the pass holding ``op``'s result
            last; ``None`` when the pipeline has no way to the reducer
            left, so the caller opens a pass for ``op``.

        Raises:
            CannotFuse: The reduction has no list under ``tile``.
        """
        kernel = self.kernel
        name = op_name(op)
        trailing = reduces_trailing_dims(kernel, op)
        kind = REDUCE if trailing else ACCUMULATE
        if not draft.stream.fork().take(kind, 0):
            return None
        source = op.args[0]
        rank = len(kernel.shapes[source])
        dims = reduced_dims(op, rank)
        source_tile = self.tile_of(source, tile)
        source_axes = self.axes[source]
        split = [
            source_axes[d]
            for d in dims
            if source_axes[d] is not None and tile.count(source_axes[d]) > 1
        ]
        if trailing:
            sizes = [source_tile[d] for d in dims]
            # The dims a pass reads the tile's row as: a reduced dim one
            # pass cannot fold is cut into digits, a view of the tile.
            shape = list(source_tile[: rank - len(dims)])
            shape += self._row_digits(sizes)
            cut = len(shape) != rank
            if cut and split:
                raise CannotFuse(
                    f"{name} folds a row of {sizes} on each of the steps the "
                    "grid splits it over, a dim of which is over the "
                    f"{REDUCE_LIMIT} vectors one reduce pass folds (RTL "
                    "src/Params.h, reduce_count): cutting the row into "
                    "digits on a split reduction is not built",
                    not_built=True,
                )
            groups = self._reduce_groups(shape[rank - len(dims) :])
        else:
            # A reduction of leading dims is the accumulator's: it folds
            # one accumulator vector per reduced element, so its count
            # does not depend on the accumulator's width.
            if math.prod(source_tile[d] for d in dims) > REDUCE_LIMIT:
                raise CannotFuse(
                    f"{name} accumulates over {REDUCE_LIMIT} vectors in one "
                    "pass (RTL src/Params.h, reduce_count; src/vector_unit/"
                    "Accumulator.h, Accumulator::run_accumulation); folding "
                    "them over several passes is not built"
                )
            groups = [len(dims)]
        if split:
            # A round folds the first group alone; the later groups fold
            # with the rounds' partials (``_split_reduction``).
            groups = groups[:1]
        whole_op = len(groups) == 1 and not split
        elements = math.prod(kernel.shapes[source][d] for d in dims)

        draft.steps += deferred
        drafts = [draft]
        value, remaining = source, list(dims)
        if trailing and cut:
            value = Token("digits")
            draft.steps.append(Call(_VIEW, (source, shape), {}, value))
        reducer = op.target if name == "amax" else _SUM
        for position, count in enumerate(groups):
            last = position == len(groups) - 1
            if position:
                draft = Draft(guards=tuple(guards), stream=Pipeline())
                draft.read(value)
                drafts.append(draft)
            draft.stream.take(kind, 0)
            if whole_op:
                draft.steps.append(op)
                return drafts
            group = remaining[len(remaining) - count :]
            remaining = remaining[: len(remaining) - count]
            if trailing:
                # Each pass reduces the trailing dims of what it reads.
                group = list(range(-count, 0))
            row = Token(f"row{position}")
            keep = keeps_dims(op) and not trailing
            draft.steps.append(Call(reducer, (value, group, keep), {}, row))
            if not last:
                # Only a reduction of trailing dims folds over several
                # passes, each dropping the dims it reduced.
                draft.writes.append((row, row))
                shape = shape[: len(shape) - count]
                self._row_shapes[row] = (tuple(shape), kernel.dtypes[source])
            value = row
        last_draft = drafts[-1]
        scale = 1.0 / elements if name == "mean" else None
        if split:
            return drafts + self._split_reduction(
                op, tile, last_draft, value, split, remaining, scale, guards
            )
        # Several passes over one tile: the last ends in the result, a mean
        # scaled behind the reducer, in the shape the op gives it.
        if scale is not None:
            value = Token("mean")
            last_draft.steps.append(
                Call(_MUL, (last_draft.steps[-1].value, scale), {}, value)
            )
        if keeps_dims(op) and trailing:
            shape = list(self.tile_of(op, tile))
            last_draft.steps.append(
                Call(_VIEW, (last_draft.steps[-1].value, shape), {}, value)
            )
        # Later ops name the result by the op's node.
        last_draft.steps[-1].value = op
        last_draft.steps[-1].source = op
        return drafts

    def _split_reduction(
        self, op, tile, draft, value, split, deferred, scale, guards
    ):
        """The passes that carry a reduction across the tiles its dims are
        split over.

        ``draft`` folds one tile's elements into ``value``, the round's
        partial: every reduced dim but ``deferred``.  The reducer and the
        accumulator restart for every value they make (RTL
        ``src/vector_unit/Reducer.h``, ``VectorReducer::run``;
        ``src/vector_unit/Accumulator.h``), so no launch carries a running
        value from one round to the next: each round writes its partial to
        a slot of its own in a scratch buffer of one slot per round
        (``reduction_rounds`` over the grid dims the reduced dims step
        along, under ``guards``), and the last round folds the slots and
        the ``deferred`` dims into the result (``_combine_slots``).  A dim
        of the result that steps inside the reduction is held whole in the
        buffer, each step using the window of its block.  The ops that read
        the result run on the last round (``_guards_after``).

        Args:
            op: The reduction.
            tile: The tiling.
            draft: The pass that makes ``value``, on every round.
            value: The round's partial.
            split: The grid axes the reduced dims step along.
            deferred: The reduced dims of ``op``'s operand the round leaves
                in its partial, outermost first.
            scale: The mean's factor, else ``None``.
            guards: The guards of the kernel's passes around ``op``.
        """
        kernel = self.kernel
        source = op.args[0]
        rank = len(kernel.shapes[source])
        dims = reduced_dims(op, rank)
        folded = set(dims) - set(deferred)
        keep = keeps_dims(op) and not reduces_trailing_dims(kernel, op)
        partial = tuple(
            1 if d in folded else size
            for d, size in enumerate(self.tile_of(source, tile))
            if keep or d not in folded
        )
        # The partial's dims ahead of the deferred ones are the result's.
        kept = len(partial) - len(deferred)
        op_axes = self.axes[op]
        if any(
            axis is not None and isinstance(tile.grid_dims[axis], tuple)
            for axis in (*split, *op_axes[:kept])
        ):
            raise CannotFuse(
                f"{op.name}: a reduction the grid splits, in a kernel whose "
                "grid splits a batch dim around it (a GEMM's split batch); "
                "its partials' slots are not built",
                not_built=True,
            )
        reduced = sorted({tile.grid_dims[axis] for axis in split})
        rounds = reduction_rounds(reduced, tile)
        # The result's dims that step inside the reduction.
        inner = [
            d
            for d, axis in enumerate(op_axes[:kept])
            if axis is not None
            and tile.count(axis) > 1
            and tile.grid_dims[axis] > reduced[0]
        ]
        slots = tuple(tile.grid[g] for g in reduced)
        held, offsets = list(partial), [0] * len(partial)
        for d in inner:
            axis = op_axes[d]
            held[d] = partial[d] * tile.count(axis)
            offsets[d] = (tile.grid_dims[axis], partial[d])
        partials = Token("partials")
        self._row_shapes[partials] = (slots + tuple(held), kernel.dtypes[op])
        self.token_axes[partials] = (None,) * len(slots) + tuple(
            None if d in inner or d >= kept else op_axes[d]
            for d in range(len(partial))
        )
        slot = Token("slot")
        draft.steps.append(
            Call(_VIEW, (value, [1] * len(slots) + list(partial)), {}, slot)
        )
        draft.writes.append((slot, partials))
        draft.windows[partials] = (
            tuple((g, 1) for g in reduced) + tuple(offsets),
            (1,) * len(slots) + partial,
        )
        window = ((0,) * len(slots) + tuple(offsets), slots + partial)
        last = tuple(guards) + rounds.last
        self._ready_after[op] = last
        return self._combine_slots(
            op, tile, partials, window, len(slots), kept, scale, last
        )

    @staticmethod
    def _slot_digits(name, slots):
        """The accumulate passes that fold a split reduction's round slots,
        ``slots`` the buffer's slot dims outermost first.  The accumulator
        folds one vector per slot and at most ``REDUCE_LIMIT`` in a pass
        (``reduce_count``, ``src/Params.h``), so a slot dim over it is cut
        into digits, its largest factor that fits outermost and the rest
        cut again while it does not, and each pass folds the leading
        digits while their slots fit: 1024 slots are 512 x 2, folded to 2
        and then to 1.

        Args:
            name: The reduction's op name, for the refusal.
            slots: The slot dims' sizes.

        Returns:
            The slot dims as digits, outermost first, and how many leading
            digits each pass folds, the first pass first.

        Raises:
            CannotFuse: A slot dim with no factor but 1 that fits, which no
                view cuts into digits a pass folds; that is not built.
        """
        digits = []
        for size in slots:
            while size > REDUCE_LIMIT:
                factor = max(
                    (
                        f
                        for d in range(1, math.isqrt(size) + 1)
                        if size % d == 0
                        for f in (d, size // d)
                        if f <= REDUCE_LIMIT
                    ),
                    default=1,
                )
                if factor == 1:
                    raise CannotFuse(
                        f"{name} accumulates {size} rounds, over the "
                        f"{REDUCE_LIMIT} one pass folds (RTL src/Params.h, "
                        "reduce_count), and no factor of them fits one "
                        "pass; folding them otherwise is not built",
                        not_built=True,
                    )
                digits.append(factor)
                size //= factor
            digits.append(size)
        counts, folded, count = [], 1, 0
        for digit in digits:
            if count and folded * digit > REDUCE_LIMIT:
                counts.append(count)
                folded, count = 1, 0
            folded *= digit
            count += 1
        counts.append(count)
        return digits, counts

    def _combine_slots(
        self, op, tile, partials, window, slot_dims, kept, scale, guards
    ):
        """The passes that fold the round slots of a split reduction into
        its result, on its last round.

        With no element of the result in the buffer's window (a reduction
        to one value per block), every dim of the window is folded by
        trailing reduces, grouped as one tile's are (``_reduce_groups``):
        one launch while the slots fit ``REDUCE_LIMIT`` reducer vectors.
        Otherwise the accumulator folds the slot dims first, over as many
        passes as ``reduce_count`` takes (``_slot_digits``), then reduces
        fold the partial's deferred dims, its dims from ``kept`` on.

        Args:
            op: The reduction.
            tile: The tiling.
            partials: The buffer of the round slots.
            window: ``(offsets, sizes)`` of it the step's block reads.
            slot_dims: How many leading dims of the buffer index the slots.
            kept: How many leading dims of a slot are the result's.
            scale: The mean's factor, else ``None``.
            guards: The last round's guards.

        Raises:
            CannotFuse: A slot dim cannot be cut into digits the
                accumulator folds (``_slot_digits``).
        """
        name = op_name(op)
        reducer = op.target if name == "amax" else _SUM
        sizes = list(window[1])
        if math.prod(sizes[slot_dims : slot_dims + kept]) == 1:
            folds = [(REDUCE, count) for count in self._reduce_groups(sizes)]
        else:
            digits, counts = self._slot_digits(name, sizes[:slot_dims])
            folds = [(ACCUMULATE, count) for count in counts]
            deferred = sizes[slot_dims + kept :]
            if deferred:
                groups = self._reduce_groups(deferred)
                folds += [(REDUCE, count) for count in groups]
        drafts, value = [], partials
        for position, (kind, count) in enumerate(folds):
            draft = Draft(guards=guards, stream=Pipeline())
            draft.stream.take(kind, 0)
            draft.read(value)
            if value is partials:
                draft.windows[partials] = window
                if kind == ACCUMULATE and digits != sizes[:slot_dims]:
                    # The slots are whole in the buffer, so cutting their
                    # dims into digits is a view of it.
                    sizes = digits + sizes[slot_dims:]
                    value = Token("slot_digits")
                    draft.steps.append(
                        Call(_VIEW, (partials, sizes), {}, value)
                    )
            group = (
                list(range(count))
                if kind == ACCUMULATE
                else list(range(-count, 0))
            )
            row = Token(f"fold{position}")
            draft.steps.append(Call(reducer, (value, group, False), {}, row))
            sizes = sizes[count:] if kind == ACCUMULATE else sizes[:-count]
            if position < len(folds) - 1:
                draft.writes.append((row, row))
                self._row_shapes[row] = (
                    tuple(sizes),
                    self.kernel.dtypes[op],
                )
            drafts.append(draft)
            value = row
        last = drafts[-1]
        if scale is not None:
            scaled = Token("mean")
            last.steps.append(Call(_MUL, (value, scale), {}, scaled))
            value = scaled
        op_tile = list(self.tile_of(op, tile))
        if sizes != op_tile:
            shaped = Token("result")
            last.steps.append(Call(_VIEW, (value, op_tile), {}, shaped))
        # Later ops name the result by the op's node: the last round's pass
        # may take them on, and writes what it ends with.
        last.steps[-1].value = op
        last.steps[-1].source = op
        return drafts

    def restate(self, op, tile):
        if (
            op_name(op) == "div"
            and len(op.args) > 1
            and op.args[1] in self._inverted
        ):
            # The divisor is kept as its reciprocal.
            return tuple(op.args), dict(op.kwargs), _MUL
        return super().restate(op, tile)


class VectorPlanner(Planner):
    """A kernel of vector ops: a chain, a row reduction, a reduction to one
    value.  Its grid tiles its loop space (``KernelGraph.loop_shape``)."""

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        self.load_moves = load_moves(kernel)
        refuse_unfetchable_reads(kernel, self.computed, config, self.load_moves)
        self.shape = kernel.loop_shape
        for anchor in kernel.loop_anchors:
            self.axes[anchor] = tuple(range(len(self.shape)))
        # Each part of a dim the views on a load's path split holds the
        # digit of its axis.
        load_views = {
            view for move in self.load_moves.values() for view in move.views
        }
        assign_axes(
            kernel,
            kernel.ops,
            self.axes,
            self.whole_axes,
            load_views=load_views,
        )
        self.hold_reductions_whole(self.computed)
        for op in self.computed:
            if op_name(op) in PERMUTE_OP_NAMES:
                self._refuse_unfetched_permute(op)

    @property
    def computed(self):
        """The kernel's ops its passes compute, in order: all but the data
        moves its inputs' loads do (``load_moves``), and with each value
        ``assign_axes`` made again for a reader (``KernelGraph.read_again``)."""
        moves = {n for move in self.load_moves.values() for n in move.nodes}
        return [op for op in self.kernel.ops if op not in moves]

    def _refuse_unfetched_permute(self, op):
        """Refuse the kernel when fetch 0 reads permute ``op`` on no tile.

        Every tile holds the dims a permute moves whole (``grid_limits``),
        so the permute is judged (``stages.fetch_mode``) on the tile that
        holds those whole and every other dim at its fewest elements: one,
        or for the last dim longer than one element the fetch's pack of
        ``pe_array_size[1]`` elements.  A permute that fails there fails
        on every tile: a larger tile only adds dims longer than one element
        that the permute keeps in place, or makes that last dim longer, and
        neither turns a refused spelling into a fetched one.

        Raises:
            CannotFuse: Fetch 0 reads the permute on no tile
                (``refuse_read_through_copy``).
        """
        sizes = self.kernel.shapes[op.args[0]]
        order = permutation(op, len(sizes))
        moved = moved_dims(order, sizes)
        if not moved:
            return
        pack = self.config.pe_array_size[1]
        fewest = [size if dim in moved else 1 for dim, size in enumerate(sizes)]
        last = max(dim for dim, size in enumerate(sizes) if size > 1)
        if last not in moved:
            fewest[last] = min(sizes[last], pack)
        if fetch_mode(order, fewest, pack) is None:
            refuse_read_through_copy(
                self.kernel,
                f"{op.name} permutes dims {moved} of {tuple(sizes)}, which "
                f"every tile holds whole; {_PERMUTE_FETCH_LIMIT}",
            )

    def tile(self, tiling):
        if not isinstance(tiling, GridTiling):
            raise TypeError(f"a vector kernel is cut by a grid, not {tiling}")
        return Tile(
            tuple(self.shape),
            tuple(tiling.tile_sizes),
            tuple(range(len(self.shape))),
            tuple(tiling.grid),
        )

    def drafts(self, tile):
        return self.schedule(self.computed, tile)

    def grid_limits(self, lanes):
        """What the grid search may cut the kernel into: tiles of whole
        blocks, the last dim in whole lane groups, and every dim from the
        one a softmax, a norm (a group norm's spatial dims), a minimum, a
        permute or a cat needs whole kept whole.  A kernel of elementwise
        ops keeps its rows whole when a tiling that does so fits; one that
        reduces splits any dim.

        Raises:
            RuntimeError: An op reads a value of the kernel that is not
                passed whole and has no loop axes.
        """
        kernel = self.kernel
        rank = len(self.shape)
        multiples = self.axis_multiples(self.shape)
        # The vector unit reads each value its passes compute on in lanes
        # along the value's last dim: that dim's axis is cut in whole lane
        # groups, of lanes times its step when the dim holds a digit of the
        # axis (``AxisDigit``).  A load that permutes lands a tile whose last
        # dim is not the input's, so the input's last axis is no such axis
        # then.
        for op in self.computed:
            for value in (*op.all_input_nodes, op):
                value_axes = self.axes.get(value)
                if (
                    value_axes
                    and value_axes[-1] is not None
                    and kernel.shapes[value][-1] > 1
                ):
                    entry = value_axes[-1]
                    axis, group = entry, lanes
                    if isinstance(entry, AxisDigit):
                        axis, group = entry.axis, lanes * entry.step
                    multiples[axis] = math.lcm(multiples[axis], group)
        held, reduces = None, False
        # A load does each move of ``load_moves`` on any block it reads.
        for op in self.computed:
            name = op_name(op)
            source = op.args[0] if op.args else None
            # An op whose first argument is a constant, or a value the
            # kernel passes whole (a one-element value or a lookup table,
            # ``KernelGraph.whole``), holds no dim whole: no tile cuts that
            # argument.  Every other value has axes (``assign_axes``).
            source_axes = ()
            if isinstance(source, torch.fx.Node) and source not in kernel.whole:
                if source not in self.axes:
                    raise RuntimeError(
                        f"{kernel.node.name}: {op.name} reads {source.name}, "
                        "which no loop axes were assigned"
                    )
                source_axes = self.axes[source]
            if name == "cat":
                # Its pieces fill runs of the joined dim, which a tile holds
                # whole (``_piece_window``).
                source_axes = self.axes[op]
                dims = [get_arg_value(op, 1, "dim", 0)]
            elif "softmax" in name:
                dims = [get_arg_value(op, 1, "dim", -1)]
            elif name in ("layer_norm", "rms_norm"):
                normalized = get_arg_value(op, 1, "normalized_shape") or ()
                dims = list(range(-len(normalized), 0))
            elif name == "group_norm":
                # Its channels are cut in whole groups (``axis_multiples``).
                _, dims = group_norm_groups(op, kernel.shapes[source])
            elif is_reduction(op) and name not in REDUCER_OPS:
                # No unit carries a running minimum, variance or product
                # across tiles: the op's pass reads its dims whole.
                dims = reduced_dims(op, len(source_axes))
            elif is_window(op):
                # A window is a fixed run of its tile.
                dims = [get_arg_value(op, 1, "dim", 0)]
            elif name in PERMUTE_OP_NAMES:
                sizes = kernel.shapes[source]
                dims = moved_dims(permutation(op, len(sizes)), sizes)
            else:
                reduces |= name in REDUCER_OPS
                continue
            if not source_axes:
                # A constant, whole or 0-d argument: no axis steps it.
                continue
            for dim in dims:
                axis = source_axes[dim]
                if axis is not None:
                    held = axis if held is None else min(held, axis)
        if held is not None:
            whole_from = (held,)
        elif reduces:
            whole_from = (None,)
        else:
            whole_from = (rank - 1, None)
        return GridLimits(tuple(self.shape), tuple(multiples), whole_from)


class PoolPlanner(PoolPassPlanner, Planner):
    """A kernel that opens with a 2-D pool.  The pool holds the vector unit
    and no op rides it, so the other ops are later passes, those behind it
    on its output tile."""

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        if load_moves(kernel):
            raise CannotFuse(
                "a data move on an input of a kernel a pool opens; its load "
                "is not built",
                not_built=True,
            )
        refuse_unfetchable_reads(kernel, kernel.ops, config, ())
        self.hold_reductions_whole(self.later_ops)

    def grid_limits(self, lanes):
        """The shared pool limits, channels cut in whole lane groups:
        Voyager's pool mapper counts them so (``map_pool2d`` in
        ``toolchain/Pooling.h``: the fetch stride, the output loop and the
        instruction loop count)."""
        multiples = self.axis_multiples(self.extents, (self.pool.args[0],))
        multiples[3] = math.lcm(multiples[3], lanes)
        return self.pool_limits(multiples)

    def drafts(self, tile):
        pool = self.pool
        draft = Draft(steps=[pool], reads=[pool.args[0]], stream=Pipeline())
        # No op rides a pool.
        draft.stream.stage = FULL
        draft.stream.placed = 1
        return self.schedule(self.later_ops, tile, draft, pool)
