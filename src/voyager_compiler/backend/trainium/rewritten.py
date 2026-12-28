"""Which ops ``transform()`` rewrites for Trainium, and why
(``decompositions.py`` has the rewrites).

No engine scans, bins, sorts or sums rows a DMA scatters at repeated
positions, so ``rewrite_reason`` names each op Trainium's decomposition
table rewrites into ops an engine runs; ``hardware.unit_of`` gives such an
op no engine, so the shared pass rewrites it.  The predicates here are
also what the rewrites ask of the op they take.
"""

import logging
import math
import operator
from dataclasses import dataclass
from typing import Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import Node

from voyager_compiler.shape_prop import constant_value, get_arg_value

logger = logging.getLogger(__name__)

CUMSUM = torch.ops.aten.cumsum.default
HISTC = torch.ops.aten.histc.default
SORTS = (torch.ops.aten.sort.default, torch.ops.aten.sort.stable)
# The casts a running count of boolean flags reaches its ``cumsum``
# through.
FLAG_CASTS = (torch.ops.aten.to.dtype, torch.ops.aten._to_copy.default)
# The casts a cast of floats to booleans is one of.
CASTS = (
    torch.ops.aten._to_copy.default,
    torch.ops.prims.convert_element_type.default,
)
# Every integer below this is a float32, so float32 counts, compares and
# sums of positions and rows below it exactly (the rewrites' one-hot
# compares, a chunked select's positions, a gather's wrap shift).
EXACT_FLOAT32 = 2**24
GROUPED_MM = torch.ops.aten._grouped_mm.default
INDEX = torch.ops.aten.index.Tensor
# The widest row of a source a gather picks by a one-hot matmul rather
# than by row DMAs: a DMA costs about 1.1 us per row whatever its width,
# the one-hot a compare and a matmul per element of its rows.
NARROW_ROW_BYTES = 512
INDEX_PUT = torch.ops.aten.index_put.default
ADDMM = torch.ops.aten.addmm.default
POW = torch.ops.aten.pow.Tensor_Scalar
SOLVE_TRIANGULAR = torch.ops.aten.linalg_solve_triangular.default
# The lowest whole power the engines raise to: a square.
SQUARE_POWER = 2
# The powers below the square, which need no arithmetic: x^1 is x, x^0
# ones (torch's ``0 ** 0`` is 1).
IDENTITY_POWER, ZERO_POWER = 1, 0
# The powers ScalarE's activation table computes, as the op computing each.
ROOT_POWERS = {
    0.5: torch.ops.aten.sqrt.default,
    -0.5: torch.ops.aten.rsqrt.default,
}
MAX_DIM = torch.ops.aten.max.dim
MIN_DIM = torch.ops.aten.min.dim
TOPK = torch.ops.aten.topk.default
BATCHED_MATMULS = (
    torch.ops.aten.matmul.default,
    torch.ops.aten.bmm.default,
    torch.ops.quantized_ops.matmul.default,
)
# The widest contraction a batched matmul runs as multiply-adds on VectorE
# rather than on TensorE, which contracts over the partitions and pads a
# contraction to 128 of them: each batch a matmul of its own.
VECTOR_CONTRACTION_MAX = 8


GROUP_NORM = torch.ops.aten.group_norm.default
SDPA = torch.ops.aten.scaled_dot_product_attention.default
# The most elements of a head that a flash attention takes: a bank of PSUM
# holds as many columns.
WIDEST_HEAD = 512


# The views a running product's operand reaches its ``exp`` through.
RUNNING_PRODUCT_VIEWS = (
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
)
EXP = torch.ops.aten.exp.default
PROD = torch.ops.aten.prod.dim_int


def running_product_of_exp(op):
    """The views from an ``exp`` to the operand ``x'`` of ``op`` when ``op``
    is the running product of ``exp(w)`` as the core-ATen lowering of
    ``cumprod`` writes it (``export_utils._cumprod``): ``prod(where(upto,
    x', 1), -1)``, ``x'`` the running product's input with a dim of 1
    inserted before its last and ``upto`` the constant ``L x L`` mask
    ``i >= j``.  ``(exp node, views in order from it)``; ``None`` for any
    other op (another ``prod``, or a running product of other values)."""
    if op.target is not PROD:
        return None
    select = op.args[0]
    rank = len(select.value.shape)
    if get_arg_value(op, 1, "dim") % rank != rank - 1:
        return None
    if select.target is not torch.ops.aten.where.ScalarOther:
        return None
    mask, source = select.args[:2]
    if select.args[2] != 1 or not isinstance(mask, Node):
        return None
    shape = tuple(source.value.shape)
    if mask.op != "get_attr" or len(shape) < 2 or shape[-2] != 1:
        return None
    length = shape[-1]
    value = constant_value(mask.graph.owning_module, mask)
    if isinstance(value, FakeTensor) or value.numel() != length * length:
        return None
    lower = torch.ones(length, length, dtype=torch.bool).tril()
    if not torch.equal(value.reshape(length, length).bool(), lower):
        return None
    views = []
    while source.target in RUNNING_PRODUCT_VIEWS:
        views.insert(0, source)
        source = source.args[0]
    if source.target is not EXP:
        return None
    return source, views


def is_row_group_norm(op):
    """Whether ``op`` is a group norm of rows, ``[N, C]`` with no spatial
    dims, which the decomposition table writes as a layer norm of each
    row's groups."""
    return op.target is GROUP_NORM and len(op.args[0].value.shape) == 2


def small_batched_matmul(op):
    """Whether ``op`` is a matmul of batches (a dim ahead of its two
    matrix dims, more than one batch) contracting at most
    ``VECTOR_CONTRACTION_MAX`` elements, in the default layout."""
    if op.target not in BATCHED_MATMULS:
        return False
    if op.target is torch.ops.quantized_ops.matmul.default and op.kwargs:
        return False
    a, b = (arg.value for arg in op.args[:2])
    if a.dim() < 3 or b.dim() < 2:
        return False
    batches = math.prod(op.value.shape[:-2])
    return batches > 1 and a.shape[-1] <= VECTOR_CONTRACTION_MAX


def is_attention_of_single_ops(op):
    """Whether ``op`` is an attention that its kernel does not take: with
    heads of more than ``WIDEST_HEAD`` elements, or with one query token and
    a mask of its own for each head or batch.  One of quantized values stays,
    as its operands are codes."""
    if op.target is not SDPA or op.args[0].meta.get("dtype") is not None:
        return False
    *_, tokens, width = op.args[0].value.shape
    mask = get_arg_value(op, 3, "attn_mask", None)
    has_own_masks = mask is not None and math.prod(mask.value.shape[:-2]) > 1
    return width > WIDEST_HEAD or tokens == 1 and has_own_masks


def float_to_bool(op):
    """Whether cast ``op`` turns floating-point values into booleans."""
    source = getattr(op.args[0], "value", None) if op.args else None
    return (
        isinstance(source, torch.Tensor)
        and source.is_floating_point()
        and isinstance(getattr(op, "value", None), torch.Tensor)
        and op.value.dtype == torch.bool
    )


def counts_flags(op):
    """Is ``cumsum`` ``op`` a running count of boolean flags -- a ``bool``
    tensor, or one cast from ``bool`` -- along fewer than ``EXACT_FLOAT32``
    of them, so a float32 scan sums them exactly?"""
    source, dim = op.args[:2]
    if source.op == "call_function" and source.target in FLAG_CASTS:
        source = source.args[0]
    value = source.value
    return value.dtype == torch.bool and value.shape[dim] < EXACT_FLOAT32


def positions_read(select):
    """Does an op read the positions (the second result) of ``select``, a
    ``max`` or ``min`` along a dim?"""
    return any(
        user.target is operator.getitem and user.args[1] == 1
        for user in select.users
    )


def constant_index_positions(op):
    """The positions ``index`` ``op`` reads when every index is a constant
    integer tensor over its source's leading dims: ``P``, broadcast to the
    indices' shape, with ``op`` equal to ``source.reshape(M, *rest)[P]``,
    ``M`` the indexed dims' elements (a negative index counted from the end
    of its dim, as torch does).  ``None`` for any other ``index``: one by a
    tensor the graph computes, a boolean or uint8 mask, or with a dim left
    whole (``None``) among the indices.  Reads the constants' values, so a
    constant the folder deferred is computed (``constant_value``)."""
    if op.target is not INDEX:
        return None
    source, indices = op.args[:2]
    if any(i is None or i.op != "get_attr" for i in indices):
        return None
    module = op.graph.owning_module
    values = [constant_value(module, i) for i in indices]
    # A boolean or uint8 index is a mask, not positions.
    if any(
        v.is_floating_point() or v.dtype in (torch.bool, torch.uint8)
        for v in values
    ):
        return None
    sizes = source.value.shape[: len(values)]
    positions = torch.zeros((), dtype=torch.int64)
    for value, size in zip(torch.broadcast_tensors(*values), sizes):
        value = value.to(torch.int64)
        positions = positions * size + torch.where(
            value < 0, value + size, value
        )
    return positions


def positions_run(positions):
    """``(start, steps)`` when ``positions`` read one run of rows laid out
    as the positions are: ``positions[i] = start + sum_d steps[d] * i[d]``,
    a dim's step 0 (its positions repeat) or, over the dims that move,
    nested from a last step of 1 (``steps[d]`` the next moving dim's step
    times its size), so the positions are a view of the rows
    ``start:start + span``.  ``None`` for any other positions."""
    flat = positions.reshape(-1)
    if flat.numel() == 0:
        return None
    start = int(flat[0])
    steps = []
    for d, size in enumerate(positions.shape):
        step = 0
        if size > 1:
            index = [0] * positions.dim()
            index[d] = 1
            step = int(positions[tuple(index)]) - start
        steps.append(step)
    grid = torch.zeros(positions.shape, dtype=torch.int64) + start
    for d, step in enumerate(steps):
        shape = [1] * positions.dim()
        shape[d] = positions.shape[d]
        grid = grid + step * torch.arange(positions.shape[d]).reshape(shape)
    if not torch.equal(grid, positions):
        return None
    moving = [
        (step, size)
        for step, size in zip(steps, positions.shape)
        if step != 0 and size > 1
    ]
    inner = 1
    for step, size in reversed(moving):
        if step != inner:
            return None
        inner *= size
    return start, steps


def is_constant_index(op):
    """Is ``op`` an ``index`` by constant positions that ``transform()``
    rewrites (``decompositions._constant_index``): one by several index
    tensors, which is one gather of the flat positions, or one whose
    positions are a run of rows (``positions_run``), which is a view?"""
    positions = constant_index_positions(op)
    if positions is None:
        return False
    return len(op.args[1]) > 1 or positions_run(positions) is not None


def narrow_rows(table):
    """Does a one-hot matmul gather the rows (along dim 0) of ``table``:
    floating-point rows narrower than ``NARROW_ROW_BYTES``, fewer than
    ``EXACT_FLOAT32``, so the one-hot's float32 compares of positions with
    row numbers are exact?"""
    if not table.is_floating_point() or table.shape[0] >= EXACT_FLOAT32:
        return False
    row_bytes = math.prod(table.shape[1:]) * table.element_size()
    return row_bytes < NARROW_ROW_BYTES


def is_narrow_gather(op):
    """Is ``op`` an ``index`` picking rows of a floating-point source along
    dim 0 by one index tensor, rows a one-hot matmul gathers cheaper than
    row DMAs and exactly (``narrow_rows``)?"""
    if op.target is not INDEX:
        return False
    source, indices = op.args[:2]
    if len(indices) != 1 or indices[0] is None:
        return False
    return narrow_rows(source.value)


def whole_power(exponent):
    """The whole power ``exponent`` names, of ``SQUARE_POWER`` or more, as
    an int; ``None`` for another exponent (a tensor, a fraction, below 2)."""
    if not isinstance(exponent, (int, float)) or exponent < SQUARE_POWER:
        return None
    return int(exponent) if float(exponent).is_integer() else None


@dataclass(frozen=True)
class Rewrite:
    """What ``transform()`` makes of an op no engine runs as it stands.

    Attributes:
        rule: The decomposition that rewrites it (``decompositions.RULES``),
            or ``None`` for an op left to the host program.
        reason: Why no engine runs the op as it stands.
        integers: The rule's chain computes integer operands exactly, so it
            rewrites an op of integer operands too; else such an op stays on
            the host.
    """

    rule: Optional[str]
    reason: str
    integers: bool = False


def rewrite_of(op) -> Optional[Rewrite]:
    """How ``transform()`` rewrites ``op``, no engine running it as it
    stands; ``None`` for an op an engine runs.  The one decision both
    ``unit_of`` (``rewrite_reason``) and the decomposition table
    (``decompositions.RULES``) read: an ``index`` by constants (a view or
    one gather), a cumsum (a matmul), a ``histc`` (one-hot sums), a
    ``sort`` (a counting sort), a gather of narrow rows (a one-hot matmul),
    a cast of floats to booleans (``x != 0``), an accumulating
    ``index_put`` (a one-hot matmul), a ``max`` or ``min`` whose positions
    nothing reads (an ``amax`` or ``amin``, exact in any dtype), a ``max``
    over a dim dropping it (one keeping it), an ``addmm`` (a ``linear``),
    an unsorted ``topk`` (the sorted one: the order the select makes,
    largest first), a batched matmul contracting a few elements (products
    summed on VectorE), a ``pow`` but a square (no op, a fill, ScalarE's
    root, or squares and multiplies), a unit-triangular solve (matmuls), a
    group norm of rows (a layer norm of groups), a running product of
    ``exp`` (``exp`` of a cumsum) and an attention of very wide heads (its
    matmuls and softmax).  Left to the host are an integer ``max`` whose
    positions are read, as ``max8`` is not shown exact on integers, an
    integer ``cumsum`` of values the graph does not bound, and a ``pow`` to
    an exponent other than 0, 1, a whole power of 2 or more and the root
    powers.
    """
    if op.op != "call_function":
        return None
    name, target = op.name, op.target
    if target is CUMSUM:
        if not op.args[0].value.is_floating_point() and not counts_flags(op):
            reason = (
                f"{name}: an integer cumsum of values the graph does not "
                "bound: only a floating-point one, or a count of boolean "
                "flags, is a TensorE matmul"
            )
            return Rewrite(None, reason)
        reason = f"{name}: no engine scans; a matmul computes it"
        return Rewrite("cumsum", reason, integers=True)
    if target is HISTC:
        reason = f"{name}: no engine bins; one-hot sums compute it"
        return Rewrite("histc", reason)
    if target in SORTS:
        reason = f"{name}: no engine sorts; a counting sort computes it"
        return Rewrite("sort", reason, integers=True)
    if is_constant_index(op):
        reason = f"{name}: an index by constants is a view or one gather"
        return Rewrite("constant_index", reason, integers=True)
    if is_narrow_gather(op):
        reason = f"{name}: a gather of narrow rows is a one-hot matmul"
        return Rewrite("narrow_gather", reason)
    if target is INDEX_PUT and get_arg_value(op, 3, "accumulate", False):
        reason = f"{name}: no DMA sums repeated rows; a one-hot matmul does"
        return Rewrite("accumulate_rows", reason)
    if target in CASTS and float_to_bool(op):
        reason = f"{name}: no engine casts a float to bool; x != 0 does"
        return Rewrite("nonzero", reason)
    if target is MAX_DIM and not positions_read(op):
        reason = f"{name}: a max whose positions nothing reads, an amax"
        return Rewrite("max_values", reason, integers=True)
    if target is MAX_DIM and not op.args[0].value.is_floating_point():
        reason = (
            f"{name}: an integer max whose positions are read: max8 is not "
            "shown exact on integers"
        )
        return Rewrite(None, reason)
    if target is MAX_DIM and not get_arg_value(op, 2, "keepdim", False):
        reason = f"{name}: a max dropping its dim; one keeping it computes it"
        return Rewrite("max_keeping_dim", reason)
    if target is MIN_DIM and not positions_read(op):
        reason = f"{name}: a min whose positions nothing reads, an amin"
        return Rewrite("min_values", reason, integers=True)
    if target is ADDMM:
        return Rewrite("addmm", f"{name}: an addmm, which a linear computes")
    if small_batched_matmul(op):
        reason = f"{name}: a batched matmul of a narrow contraction, on VectorE"
        return Rewrite("vector_matmul", reason)
    if target is TOPK and not get_arg_value(op, 4, "sorted", True):
        reason = f"{name}: an unsorted topk, in the select's order"
        return Rewrite("sorted_topk", reason)
    if target is SOLVE_TRIANGULAR:
        reason = f"{name}: no engine substitutes; matmuls invert it"
        return Rewrite("solve_unit_triangular", reason)
    if target is POW and op.args[1] != SQUARE_POWER:
        exponent = op.args[1]
        if whole_power(exponent) is None and exponent not in (
            *ROOT_POWERS,
            IDENTITY_POWER,
            ZERO_POWER,
        ):
            reason = (
                f"{name}: pow to the exponent {exponent}: the engines "
                "multiply to whole powers from 2, ScalarE takes square roots"
            )
            return Rewrite(None, reason)
        reason = f"{name}: pow to {exponent} is rewritten, not raised"
        return Rewrite("pow", reason)
    if is_row_group_norm(op):
        reason = f"{name}: a group norm of rows is a layer norm of groups"
        return Rewrite("group_norm_rows", reason)
    if running_product_of_exp(op) is not None:
        reason = f"{name}: a running product of exp is exp of a cumsum"
        return Rewrite("running_product_of_exp", reason)
    if is_attention_of_single_ops(op):
        reason = f"{name}: an attention that no kernel takes, as single ops"
        return Rewrite("single_op_attention", reason)
    if target is GROUPED_MM:
        reason = f"{name}: a grouped GEMM runs as a block_gemm"
        return Rewrite("grouped_mm", reason)
    return None


def rewrite_reason(op):
    """Why no engine runs ``op`` as it stands (``rewrite_of``); ``None`` for
    an op an engine runs."""
    rewrite = rewrite_of(op)
    return None if rewrite is None else rewrite.reason


def warn_of_host(op, why) -> None:
    """Warn that the CPU runs ``op``, which an engine would run in another
    form: right values, but slow.  ``why`` can name the op first."""
    why = str(why).removeprefix(f"{op.name}: ")
    logger.warning("%s: no unit has this op, so the CPU runs it: %s", op, why)
