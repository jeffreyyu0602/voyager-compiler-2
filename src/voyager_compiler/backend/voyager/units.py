"""Which Voyager unit runs an op: ``unit_of``, Voyager's ``Backend.unit_of``;
and the SoC's counters the sync pass hands out.

The unit names are the ones Voyager's planners record in ``Pass.units``:
the systolic array (``MATRIX``), the matrix-vector unit (``MVM``), the
SpMM unit (``SPMM``) and the vector unit (``VECTOR_UNIT``); ``HOST_UNIT``
is the control CPU.  The rules are the Voyager toolchain's: the mapper's
(``map_operation``, ``toolchain/MapOperation.cc``) for a GEMM, and the
vector pipeline's (``stages.vector_refusal``, the refusal the vector
planner gives an op opening a pass) and the owner's dtype rule
(``_dtype_refusal``): each op goes to its unit when that unit takes the
op's dtype, else the CPU runs it.  The vector unit takes its own dtype
(``AcceleratorConfig.vector_unit_dtype``) and, when that is float32, the
16-bit floats (``unit_takes``).  No unit computes one element: scalar work
(``is_scalar_work``) is the CPU's.  A clone between DRAM buffers is a data
transfer, also the CPU's.
"""

from typing import Optional, Tuple

import torch
from torch._prims_common import (
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    elementwise_dtypes,
)
from torch.fx import Graph, Node

from voyager_compiler.codegen.node_info import (
    commutes_with_views,
    is_data_move,
    is_float_cast,
    is_fully_connected,
    is_kernel_node,
    is_nop,
    is_pooling,
    is_relayout_op,
    is_scalar_work,
    op_name,
    operand_kwargs,
    permutation,
    produces_tensor,
)
from voyager_compiler.codegen.tiling import (
    HOST_UNIT,
    FusionGroup,
    MemoryLevel,
    OpUnit,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import get_arg_value
from voyager_compiler.hardware_config import (
    float_accumulator,
    integer_accumulation,
)
from voyager_compiler.quantization import parse_dtype

from .stages import vector_refusal

MATRIX, MVM, SPMM, VECTOR_UNIT = "matrix", "mvm", "spmm", "vector"

# The SoC's hardware counters (``numCounters`` in
# ``soc/src/main/scala/Voyager.scala``), ids ``0 .. NUM_COUNTERS - 1``.
NUM_COUNTERS = 32
# The id kept out of the compiler's assignment: the SoC emitter orders the
# passes inside one op on it (pass ``n`` posts it, pass ``n + 1`` waits),
# since only the mapper knows how an op splits into passes.
INTRA_OP_COUNTER = NUM_COUNTERS - 1
# Waits one unit's pass can queue.
WAITS_PER_UNIT = 16
# Cycles one PE of the systolic array holds a value before handing it on:
# a partial sum takes two cycles per row going down the Sphinx SoC RTL's
# array (row 0 to row 63 of one column: 126 cycles).
PE_LATENCY = 2
# The IR names of the matrix-class units' counter and the vector unit's.
MATRIX_COUNTER, VECTOR_COUNTER = "mu", "vu"

_SPMM_CSR = torch.ops.quantized_ops.spmm_csr.default
_PERMUTE = torch.ops.aten.permute.default
_QUANTIZE = torch.ops.quantized_ops.quantize.default
_DEQUANTIZES = (
    torch.ops.quantized_ops.dequantize.default,
    torch.ops.quantized_ops.dequantize_mx.default,
)
# A flash attention's split-cache residual operands, by position.
_RESIDUALS = {6: "query_residual", 7: "key_residual", 8: "value_residual"}
# The floats a unit computing in a wider float takes too: bfloat16 and
# float16 run on float32 hardware, not the reverse.
_NARROWER_FLOATS = {torch.float32: (torch.bfloat16, torch.float16)}
# The ops a planner of their own plans, never a vector pass: the flash
# attentions (the attention search), the outlier quantize's row sweep and
# the SpMM.
_FLASH_ATTENTIONS = (
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.quantized_ops.sdpa_mx.default,
    torch.ops.quantized_ops.sdpa_kmajor.default,
)
_OWN_PLANNER_OPS = (
    *_FLASH_ATTENTIONS,
    torch.ops.quantized_ops.quantize_mx_outlier.default,
    _SPMM_CSR,
)
# The positions of a GEMM's or a conv's input and weight.  The rest (a
# bias, scales, a codebook) are tables the op reads as they are stored.
_GEMM_OPERANDS = (0, 1)
# The destination-passing store of a built nest (IR rule 2), and its
# buffers and their views.
_INSERT = torch.ops.voyager.insert.default
_ALLOC = torch.ops.voyager.alloc.default
_SUBVIEW = torch.ops.voyager.subview.default
_CLONE = torch.ops.aten.clone.default
# The namespaces of the model's own ops; the others (the ``voyager`` buffer
# primitives, the higher-order ops, ``getitem``) compute nothing.
_MODEL_OP_NAMESPACES = ("aten", "quantized_ops")


def unit_of(op: Node, config, rows=None) -> OpUnit:
    """Which Voyager unit runs ``op``, as the op stands in its graph?

    The CPU (``HOST_UNIT``) runs scalar work (``is_scalar_work``,
    ``OpUnit.scalar_work``), in a kernel's nest too, a clone of anything
    but a scratchpad tile, which moves data between DRAM buffers, and an op
    no unit computes, saying why (``OpUnit.cpu_reason``).  A clone of a
    scratchpad tile (as bufferization placed it) is the vector unit's.
    The SpMM unit runs an ``spmm_csr``.  A conv runs on the systolic
    array.  A grouped or depthwise conv is emitted as a matrix-unit conv
    too, but no unit of today's SoC runs it: the toolchain maps it only
    onto the depthwise-conv unit (``toolchain/MatrixOps.h:207-213``), which
    is built under ``SUPPORT_DWC`` alone (``src/ArchitectureParams.h:338``),
    holds a 3x3 kernel only (``DWC_KERNEL_DIM``, ``:350``) and is not among
    the SoC's units (``soc/src/main/scala/Voyager.scala:606``); it is a
    proposed unit feature.  A GEMM, a conv too, runs on the CPU when its
    result is a float other than the one it accumulates in and no narrower
    (``_gemm_float``).  Any other GEMM whose operands the matrix unit
    takes (``matrix_unit_takes``) runs by its activation's rows, as the
    mapper reads the dispatched op (``is_fc_layer``,
    ``runtime/GraphUtils.h``): more than one row, and a conv, on the
    systolic array; a GEMV (one row) on the matrix-vector unit when an
    operand is quantized.  An unquantized GEMV, and a GEMM the matrix unit
    does not take, run as dot products on the vector unit, one row per
    dispatch (the planner tiles its rows one at a time), when it takes
    their dtypes; else, and for a conv, which no dot product computes, on
    the CPU.  A whole op has one row when ``is_fully_connected``: a
    linear's leading dims all fold into its rows, while a batched matmul's
    batch dims are stepped one element at a time.  Every other op runs on
    the vector unit when a vector pass computes it, else on the CPU
    (``_cpu_reason``).

    Args:
        op: The op; a whole op before tiling, a tile op in a built nest.
        config: The build's ``AcceleratorConfig``: its
            ``vector_unit_dtype``, ``accumulation_dtype``,
            ``matrix_input_dtypes`` and ``vector_input_dtypes``.
        rows: The activation rows of the tile a GEMM runs on, for a planner
            pricing a tiling the graph does not hold yet; ``None`` reads
            them off ``op``'s activation.  Ignored for any other op.

    Returns:
        The unit, one of ``MATRIX``, ``MVM``, ``SPMM``, ``VECTOR_UNIT`` and
        ``HOST_UNIT``.
    """
    if is_scalar_work(op):
        reason = f"{op.name} is scalar work: no unit computes one element"
        return OpUnit(HOST_UNIT, reason, scalar_work=True)
    if op.target is _CLONE and _space(op.args[0]) != "Scratchpad":
        return OpUnit(HOST_UNIT)
    if op.target is _SPMM_CSR:
        return OpUnit(SPMM)
    if not is_gemm_op(op):
        reason, by_dtype = _cpu_reason(op, config)
        if reason is not None:
            return OpUnit(HOST_UNIT, reason, unsupported_dtype=by_dtype)
        return OpUnit(VECTOR_UNIT)
    result = _value(op).dtype
    accumulator = _gemm_float(config)
    if (
        result.is_floating_point
        and result != accumulator
        and result.itemsize >= accumulator.itemsize
    ):
        reason = f"{op.name} gives {result}, not the {accumulator} it sums in"
        return OpUnit(HOST_UNIT, reason)
    operands = [op.args[i] for i in _GEMM_OPERANDS]
    if _value(operands[0]) is None:
        raise ValueError(f"{op.name}: its activation holds no tensor")
    one_row = not is_conv2d(op) and (
        is_fully_connected(op) if rows is None else rows == 1
    )
    # A GEMM's tile in a built nest reads buffers its builder placed: the
    # whole GEMM was placed.
    if not one_row and any(_is_nest_buffer(n) for n in operands):
        return OpUnit(MATRIX)
    refused = next(
        (p for p in _GEMM_OPERANDS if not matrix_unit_takes(op, p, config)),
        None,
    )
    if refused is None and not one_row:
        return OpUnit(MATRIX)
    quantized = any(isinstance(n.meta.get("dtype"), str) for n in operands)
    if refused is None and quantized:
        return OpUnit(MVM)
    why = "it is an unquantized GEMV"
    if refused is not None:
        why = (
            f"it reads {op.args[refused].name} in "
            f"{_matrix_input_name(op, refused)}, not a matrix-unit input "
            f"{config.matrix_input_dtypes}"
        )
    if is_conv2d(op):
        reason = f"{op.name}: {why}, and no vector-unit form computes a conv"
        return OpUnit(HOST_UNIT, reason, unsupported_dtype=True)
    if quantized:
        reason = (
            f"{op.name}: {why}, and the vector unit's "
            f"{config.vector_unit_dtype} takes no quantized codes"
        )
        return OpUnit(HOST_UNIT, reason, unsupported_dtype=True)
    for dtype in [_value(n).dtype for n in operands] + [_value(op).dtype]:
        if not vector_unit_takes(dtype, config):
            reason = (
                f"{op.name}: {why}, and the vector unit's "
                f"{config.vector_unit_dtype} does not take {dtype}"
            )
            return OpUnit(HOST_UNIT, reason, unsupported_dtype=True)
    return OpUnit(VECTOR_UNIT)


def _cpu_reason(op: Node, config):
    """Why does no unit of ``config``'s Voyager build compute ``op``, an op
    other than a GEMM, as it stands in its graph, and is the reason its
    dtype?  ``(reason, by_dtype)``; the reason is ``None`` when a unit
    does, and for a node that computes nothing: one yielding no tensor, a
    view (``is_nop``), or a node other than a model op
    (``_MODEL_OP_NAMESPACES``) or a cast.

    A flash attention runs on the units with no check: the user builds it
    (``--attn_implementation sdpa``) only when all of it runs there.  Any
    other op runs on the CPU when the vector unit does not take its dtype
    (``_dtype_refusal``), a tile op of a built nest included.  Past that, a
    pool and an op a planner of its own plans (the outlier quantize, the
    SpMM) have a unit; a tile op of a built nest,
    stored into its buffer by ``voyager.insert``, runs where its builder
    placed it; any other op, data movement included, runs on the vector
    unit only when a vector pass computes it (``stages.vector_refusal``).
    """
    if op.op != "call_function" or not produces_tensor(op) or is_nop(op):
        return None, False
    namespace = getattr(op.target, "namespace", None)
    if namespace not in _MODEL_OP_NAMESPACES and not is_kernel_node(op):
        return None, False
    if op.target in _FLASH_ATTENTIONS:
        # Built only when the user asks for it (``--attn_implementation
        # sdpa``), who does so only when all of it runs on the units.
        return None, False
    reason = _dtype_refusal(op, config)
    if reason is not None:
        return reason, True
    if is_pooling(op) or op.target in _OWN_PLANNER_OPS:
        return None, False
    if any(user.target is _INSERT for user in op.users):
        return None, False
    if not any(produces_tensor(operand) for operand in op.all_input_nodes):
        # A constant generator (``full``, ``arange``): no tensor streams
        # into the pipeline.
        return f"no stage of the vector pipeline computes {op_name(op)}", False
    return vector_refusal(op, config.reducer_lanes), False


def unit_takes(unit_dtype: torch.dtype, dtype) -> bool:
    """Does a unit computing in ``unit_dtype`` compute in ``dtype``: the same
    dtype, or a 16-bit float on float32 hardware (``_NARROWER_FLOATS``)?"""
    return dtype == unit_dtype or dtype in _NARROWER_FLOATS.get(unit_dtype, ())


def vector_unit_takes(dtype, config) -> bool:
    """Does the vector unit of ``config``'s build compute in ``dtype``
    (``unit_takes`` on its ``vector_unit_dtype``)?"""
    return unit_takes(config.vector_unit_dtype, dtype)


def _dtype_refusal(op: Node, config):
    """Why does the vector unit of ``config``'s build not compute ``op``, an
    op other than a GEMM, for its dtype?  ``None`` when it does
    (``vector_unit_takes``), and for a dequantize on a GEMM's input side.

    An ATen op computes in PyTorch's type promotion over its tensor
    operands, so a 0-d tensor beside a dimensioned one does not count, and
    gives its float results in their own dtypes: the vector unit must take
    each, so an integer op, a cast to or from a float it does not take and
    float32 arithmetic on a bfloat16 build run on the CPU, but for a cast
    between the accumulation dtype and the vector unit's, either way, which
    the vector unit runs: it reads and writes the accumulation dtype too.
    A dequantize on a GEMM's output side runs on the vector unit only from
    the accumulation dtype to the vector unit's (its stage 0).  One on an
    input side (``_reads_codes``) runs with the op that reads it, unless the
    vector unit cannot decode its codes (``_undecodable_codes``) and no
    matrix op reads it (``_decoding_path``), whose fetch would decode
    them.  Any other ``quantized_ops`` op, a quantize included, is placed by
    its first operand's dtype: the rest are its scales and tables.
    """
    if op.target in _DEQUANTIZES and _reads_codes(op, config):
        if _undecodable_codes(op, config) and _decoding_path(op) is None:
            return (
                f"{op.name} reads {op.args[0].name} in "
                f"{op.args[0].meta['dtype']}, which the vector unit decodes "
                f"only in {config.vector_input_dtypes} "
                "(--vector_input_dtype), and no matrix op reads it"
            )
        return None
    if op.target in _DEQUANTIZES:
        source = _dtype_name(op.args[0])
        result = _value(op).dtype
        if (
            source == config.accumulation_dtype
            and result == config.vector_unit_dtype
        ):
            return None
        return (
            f"{op.name} dequantizes a GEMM's {source} result into {result}, "
            f"not the accumulation dtype {config.accumulation_dtype} into "
            f"the vector unit's {config.vector_unit_dtype}"
        )
    if is_float_cast(op):
        ends = {_dtype_name(op.args[0]), _dtype_name(op)}
        if ends == {config.accumulation_dtype, _vector_dtype_name(config)}:
            return None
    if getattr(op.target, "namespace", None) == "quantized_ops":
        computed = [_value(op.args[0]).dtype]
    else:
        computed = _computed_dtypes(op)
    for dtype in computed:
        if not vector_unit_takes(dtype, config):
            return (
                f"{op.name} computes in {dtype}, which the vector unit's "
                f"{config.vector_unit_dtype} does not take"
            )
    return None


def fusion_groups(graph: Graph, config) -> Tuple[FusionGroup, ...]:
    """Which nodes of ``graph`` must or may share one kernel on
    ``config``'s build?  Voyager's ``Backend.fusion_groups``, in program
    order; empty when there are none.

    Mandatory groups, as the hardware cannot pass the value between their
    ops through memory:

    - a GEMM whose result is the build's integer accumulation dtype
      (``integer_accumulation``) with each op reading it through views
      (``is_nop``): the hardware cannot write that integer to memory;
    - an input-side dequantize (``_reads_codes``) of codes the vector unit
      cannot decode (``_undecodable_codes``) with the matrix op whose fetch
      decodes them and the moves between (``_decoding_path``).

    The head split, ``GEMM -> epilogue -> views -> head permute``
    (``_stored_head_split``), is a group fusion may leave apart: its store
    permutes the heads through the output controller's address, so the
    permute costs no pass, and when the kernel cannot take it the permute
    is a data move like any other.

    Args:
        graph: A graph before grouping.
        config: The build's ``AcceleratorConfig``: its
            ``accumulation_dtype``, ``vector_input_dtypes`` and
            ``pe_array_size``.
    """
    accumulation = integer_accumulation(config.accumulation_dtype)
    groups = []
    for op in graph.nodes:
        for operand in op.all_input_nodes:
            views = []
            while is_nop(operand) and operand.all_input_nodes:
                views.insert(0, operand)
                operand = operand.all_input_nodes[0]
            if (
                accumulation is not None
                and is_gemm_op(operand)
                and operand.meta.get("dtype") == accumulation
            ):
                groups.append(FusionGroup((operand, *views, op), True))
        if (
            op.target in _DEQUANTIZES
            and _reads_codes(op, config)
            and _undecodable_codes(op, config)
        ):
            path = _decoding_path(op)
            if path is not None:
                groups.append(FusionGroup(tuple(path), True))
        chain = _stored_head_split(op, config)
        if chain is not None:
            groups.append(FusionGroup(tuple(chain), False))
    return tuple(groups)


def _stored_head_split(permute: Node, config) -> Optional[list]:
    """The chain ``GEMM -> epilogue -> views -> permute`` (the epilogue ops,
    ``_is_head_split_epilogue``, optional, each reading the one ahead as
    its first operand) whose ``permute`` the output controller does as the
    GEMM's result is stored: a head split, its two dims ahead of the last
    swapped, the head (the last dim) a power of two and a whole number of
    ``OC_DIMENSION`` beats (``MatrixPlanner.permute_kind``), and each node
    ahead of the permute read by the next alone.  ``None`` when
    ``permute`` ends no such chain, or only renames dims of one element (a
    single token's heads), which is no data move.

    The output controller permutes by address alone: its
    ``transpose_for_scores`` computes the head-split address from its loop
    counters (``src/vector_unit/OutputController.h:272-279``), while the
    data it writes is the vector pipeline's output element by element
    (``VectorUnit.h:215, 400-409, 239``; ``OutputController.h:150-155``).
    So any op the pipeline computes per element may stand ahead of it.

    Returns:
        The chain's nodes, the GEMM first.
    """
    if not is_data_move(permute) or permute.target is not _PERMUTE:
        return None
    value = _value(permute.args[0])
    if value is None:
        return None
    shape = value.shape
    rank = len(shape)
    head_split = list(range(rank))
    if rank < 3:
        return None
    head_split[-3], head_split[-2] = rank - 2, rank - 3
    head = shape[-1]
    if (
        permutation(permute, rank) != head_split
        or head & (head - 1)
        or head % config.pe_array_size[1]
    ):
        return None
    chain, node = [permute], permute.args[0]
    while is_nop(node) and len(node.users) == 1:
        chain.insert(0, node)
        node = node.args[0]
    while _is_head_split_epilogue(node) and len(node.users) == 1:
        chain.insert(0, node)
        node = node.args[0]
    if not is_gemm_op(node) or is_conv2d(node) or len(node.users) != 1:
        return None
    return [node] + chain


def _is_head_split_epilogue(op: Node) -> bool:
    """Does ``op`` keep each element of the GEMM result it reads where it
    is, so the output controller may permute the heads after it: a
    dequantize, a per-tensor quantize (one scale element, no block, no
    seed), or an ATen pointwise op (``commutes_with_views``)."""
    if op.op != "call_function":
        return False
    if op.target in _DEQUANTIZES or commutes_with_views(op):
        return True
    if op.target is not _QUANTIZE:
        return False
    scale = get_arg_value(op, 1, "scale")
    return (
        get_arg_value(op, 4, "block_size") is None
        and get_arg_value(op, 7, "seed") is None
        and (not isinstance(scale, Node) or _value(scale).numel() == 1)
    )


def _undecodable_codes(op: Node, config) -> bool:
    """Does input-side dequantize ``op`` (``_reads_codes``) read codes in a
    dtype the vector unit of ``config``'s build cannot decode: one its
    ``vector_input_dtypes`` does not list?  False for a build listing none,
    whose vector unit is taken to decode every dtype."""
    listed = config.vector_input_dtypes
    return listed is not None and op.args[0].meta["dtype"] not in listed


def _decoding_path(op: Node) -> Optional[list]:
    """The nodes from dequantize ``op`` to the GEMM whose fetch decodes the
    codes it reads: the first GEMM, in program order, that reads ``op``'s
    value through relayouts (``is_relayout_op``: views, repeats) and data
    moves (``is_data_move``: transposes), which a matrix op's load folds
    into its addressing (``weight_transforms``), with the nodes on its way;
    ``None`` when no GEMM reads it so."""
    order = {node: i for i, node in enumerate(op.graph.nodes)}
    found, pending = None, [[op, user] for user in op.users]
    while pending:
        path = pending.pop()
        user = path[-1]
        if is_relayout_op(user) or is_data_move(user):
            pending.extend(path + [reader] for reader in user.users)
        elif is_gemm_op(user) and (
            found is None or order[user] < order[found[-1]]
        ):
            found = path
    return found


def _computed_dtypes(op: Node) -> list:
    """The dtypes ATen op ``op`` computes in: PyTorch's type promotion over
    its tensor operands, and each of its float results'."""
    operands = [_value(n) for n in op.all_input_nodes]
    operands = [value for value in operands if value is not None]
    computed = []
    if operands:
        _, promoted = elementwise_dtypes(
            *operands,
            type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
        )
        computed.append(promoted)
    result = getattr(op, "value", None)
    if result is None:
        result = op.meta.get("val")
    results = result if isinstance(result, (tuple, list)) else [result]
    computed += [
        r.dtype
        for r in results
        if isinstance(r, torch.Tensor) and r.dtype.is_floating_point
    ]
    return computed


def attention_step_refusal(op: Node, scores_dtype, config):
    """Which step of flash attention ``op`` runs on no unit of ``config``'s
    build?  ``None`` when every step maps.

    Its softmax steps run on the vector unit in the scores' dtype
    (``scores_dtype``), which it must take.  Each product -- Q·K^T, P·V
    and a split cache's residual pair -- runs on the matrix unit when it
    takes the product's operands (``matrix_unit_takes``), else as one-row
    dot products on the vector unit when that takes them: floats of its
    dtype.  A step no unit takes would run on the host inside the kernel,
    which the builder does not build.

    Args:
        op: The attention node.
        scores_dtype: The dtype its scores and sums are in
            (``attention_scores_dtype``).
        config: The build's ``AcceleratorConfig``.
    """
    if not vector_unit_takes(scores_dtype, config):
        return (
            f"{op.name}: its softmax computes in {scores_dtype}, which the "
            f"vector unit's {config.vector_unit_dtype} does not take: a host "
            "step inside a flash attention is not built"
        )
    steps = list(enumerate(("Q·K^T", "Q·K^T", "P·V")))
    steps += [
        (p, f"residual {step}")
        for p, step in ((6, "Q·K^T"), (7, "Q·K^T"), (8, "P·V"))
        if isinstance(get_arg_value(op, p, _RESIDUALS[p], None), Node)
    ]
    for position, step in steps:
        if matrix_unit_takes(op, position, config):
            continue
        operand = _operand(op, position)
        quantized = isinstance(operand.meta.get("dtype"), str)
        if not quantized and vector_unit_takes(_value(operand).dtype, config):
            continue
        return (
            f"{op.name}: {step} reads {operand.name} in "
            f"{_matrix_input_name(op, position)}, which neither the matrix "
            f"unit's inputs {config.matrix_input_dtypes} nor the vector "
            f"unit's {config.vector_unit_dtype} take: a host step inside a "
            "flash attention is not built"
        )
    return None


def matrix_unit_takes(op: Node, position: int, config) -> bool:
    """Does the matrix unit of ``config``'s build take operand ``position``
    of matrix op ``op`` (a GEMM's input 0 or weight 1, an attention's query
    0, key 1 or value 2)?  A quantized operand is taken when the build lists
    the dtype it is quantized to (``_matrix_input_name``) among its input
    dtypes (``AcceleratorConfig.matrix_input_dtypes``); a float one when a
    listed float takes it (``unit_takes``: a 16-bit float where float32 is
    listed too).  A value an input-side dequantize gives (``_reads_codes``)
    is taken unchecked."""
    operand = _operand(op, position)
    if operand.target in _DEQUANTIZES and _reads_codes(operand, config):
        return True
    if isinstance(operand.meta.get("dtype"), str):
        return _matrix_input_name(op, position) in config.matrix_input_dtypes
    return _matrix_takes_float(_value(operand).dtype, config)


def _matrix_input_name(op: Node, position: int) -> str:
    """The name of the dtype operand ``position`` of matrix op ``op`` holds,
    as ``--activation`` and ``--weight`` name it.  Codes ``op`` reads
    through a code table (the operand's code kwarg, ``operand_kwargs``) are
    a lookup table's ``lut<I>_to_<E>``: ``int<I>`` indices (their
    ``meta["dtype"]``) into entries of dtype ``E`` (the table's
    ``meta["dtype"]``), or a bare ``lut<I>`` when the table holds floats.
    Any other operand's is ``_dtype_name``, as is that of a tile a nest's
    builder made, which carries its value only.

    Raises:
        ValueError: The code table carries neither an entry dtype nor a
            tensor, so its entries' dtype is unknown.
    """
    operand = _operand(op, position)
    code = op.kwargs.get(operand_kwargs(op, position)[1])
    stored = operand.meta.get("dtype")
    if code is None or not isinstance(stored, str):
        return _dtype_name(operand)
    index_bits = parse_dtype(stored).bits
    entry = code.meta.get("dtype")
    if isinstance(entry, str):
        return f"lut{index_bits}_to_{entry}"
    if _value(code) is None:
        raise ValueError(
            f"{op.name}: code table {code.name} of {operand.name} names no "
            f"entry dtype and holds no tensor"
        )
    return f"lut{index_bits}"


def _operand(op: Node, position: int) -> Node:
    """Operand ``position`` of matrix op ``op``, given by position or, for
    a flash attention's residual, by name (``_RESIDUALS``)."""
    return get_arg_value(op, position, _RESIDUALS.get(position))


def _matrix_takes_float(dtype: torch.dtype, config) -> bool:
    """Does the matrix unit of ``config``'s build take inputs of float
    ``dtype`` (``matrix_unit_takes``)?"""
    floats = [getattr(torch, name, None) for name in config.matrix_input_dtypes]
    return any(
        isinstance(f, torch.dtype) and unit_takes(f, dtype) for f in floats
    )


def _vector_dtype_name(config) -> str:
    """The name of the vector unit's dtype, as ``accumulation_dtype`` names
    its own (``bfloat16``)."""
    return str(config.vector_unit_dtype).removeprefix("torch.")


def _reads_codes(op: Node, config) -> bool:
    """Is dequantize ``op`` on an input side: does it read codes of a
    quantized dtype (an fp8 residual, a 1-bit mask, a 2-bit cache) rather
    than a GEMM's result, which is typed in the accumulation dtype (an
    integer one's name in ``meta["dtype"]``, a float one's as the tensor's
    dtype)?  Told by dtype, as the GEMM's result reaches the dequantize as
    a buffer once the GEMM is bufferized."""
    dtype = op.args[0].meta.get("dtype")
    return isinstance(dtype, str) and dtype != config.accumulation_dtype


def _dtype_name(node: Node) -> str:
    """The name of the dtype ``node`` holds: its quantized ``meta["dtype"]``
    when it has one (``int24``), else its tensor's (``bfloat16``)."""
    dtype = node.meta.get("dtype")
    if isinstance(dtype, str):
        return dtype
    return str(_value(node).dtype).removeprefix("torch.")


def _gemm_float(config) -> torch.dtype:
    """Which float does a GEMM of ``config``'s build accumulate in?  Its
    accumulation dtype when that is a float; else, an integer accumulator
    whose sum is dequantized onto the vector unit, the vector unit's."""
    accumulator = float_accumulator(config.accumulation_dtype)
    return accumulator or config.vector_unit_dtype


def reduction_width(op: Node, mvm_lanes: int, config) -> int:
    """The width GEMM ``op``'s reduction pads to a multiple of for its
    unit (``unit_of`` on ``config``'s build):
    ``mvm_lanes`` on the matrix-vector unit, which fetches each
    output's reduction in chunks of its width and zeroes the lanes past
    the end (``MatrixVectorUnit::fetch_weights`` / ``process_inputs``,
    ``src/matrix_vector_unit/MatrixVectorUnit.h``), so a partial chunk
    costs a whole one; else 1."""
    return mvm_lanes if unit_of(op, config).unit == MVM else 1


def _is_nest_buffer(node: Node) -> bool:
    """Is ``node`` an on-chip buffer of a built nest, which only a tile op
    reads: a view (``voyager.subview``) a builder made, unless of an
    ``alloc`` in DRAM, or an ``alloc`` not in DRAM?  A whole op, bufferized
    or not, reads DRAM, and a fused kernel's op reads its placeholders,
    which carry the operands' dtypes."""
    viewed = node
    while viewed.target is _SUBVIEW:
        viewed = viewed.args[0]
    if viewed.target is _ALLOC:
        level = get_arg_value(viewed, 2, "space", int(MemoryLevel.DRAM))
        return level != int(MemoryLevel.DRAM)
    return viewed is not node


def _space(node):
    """The memory ``node`` lives in, as bufferization annotated it; ``None``
    before, and for a value that is no node."""
    return node.meta.get("space") if isinstance(node, Node) else None


def _value(node):
    """The tensor ``node`` holds (``value``, else the exported
    ``meta["val"]``); ``None`` for a non-node or no tensor."""
    if not isinstance(node, Node):
        return None
    value = getattr(node, "value", None)
    if not isinstance(value, torch.Tensor):
        value = node.meta.get("val")
    return value if isinstance(value, torch.Tensor) else None
