"""Run each built kernel on the values its reference reads.

A program's output mixes every kernel's rounding with what the kernels
after it make of that rounding: a requantization to few bits turns a
difference of one bfloat16 rounding into flipped codes.  Grading a kernel
alone separates the two: the unbufferized graph is run once on real inputs
(``record_kernel_values``, both branches of a ``cond`` too), each kernel's
nest is then run on the values its operands held in that run, and its
results are compared with the ones the unbufferized kernel computed from
them (``kernel_grades``).  The grouped graph's own outputs are compared
with the graph's before grouping (``grade_grouped_outputs``), for
information.  A kernel result passes when its worst row, column or tile,
in value space with one step of its format forgiven per element, is
within its kernel's limit (``grade``, ``Grade.error``): rounding stays
near the format's precision across a region, a misplaced or missing tile,
row or scale does not.  An outlier quantize's CSR is stored
in another layout by its kernel (``backend/voyager/bufferize``'s packed
blocks), so its data, indices and row pointers are graded together as the
outlier matrix each side encodes (``outlier_matrix``), exactly; the
kernel's own CSR buffers, with its block table, are what a sparse GEMM
reading them runs on.
"""

import itertools
import math
import operator
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch.fx import GraphModule, Interpreter, Node
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from voyager_compiler.codegen.bufferize.ops import oracle_disabled
from voyager_compiler.codegen.csr import BASE_TABLE_TAG
from voyager_compiler.codegen.node_info import is_kernel_node
from voyager_compiler.codegen.bufferize.rounded_once import (
    rounded_once_kernels,
)
from voyager_compiler.codegen.subgraph import placeholder_operands
from voyager_compiler.codegen.tiling import read_kernel
from voyager_compiler.ops import QMAP_SIZE, qmap_levels, repeat_per_block
from voyager_compiler.quantization import IntegerDtype, parse_dtype
from voyager_compiler.shape_prop import (
    fetch_attr,
    get_arg_value,
    written_buffers,
    written_operands,
)

_COND = torch.ops.higher_order.cond
# The ``torch.allclose`` pair ``(rtol, atol)`` a result is compared at, for
# information, by the result's logical dtype (the stored format: a bfloat16
# tensor holding fp8 values is an fp8 result).  A dtype not listed -- MX
# codes and scales, integers, bool, posit -- is compared for equality.
ALLCLOSE_TOLERANCES = {
    "bfloat16": (1.6e-2, 1e-5),
    "float16": (1e-3, 1e-5),
    "float32": (1.3e-6, 1e-5),
    "fp8_e4m3": (0.125, 1e-3),
    "fp8_e5m3": (0.125, 1e-3),
    "fp8_e5m2": (0.25, 1e-3),
}
# The atols a grade records the smallest passing rtol at.
RECORDED_ATOLS = (0.0, 1e-8, 1e-5, 1e-3)
# The region error (``Grade.error``) a kernel result may reach: a kernel
# that computes in bfloat16, float16 or a quantized format rounds at about
# 1e-2 of a region, one that computes in float32 only at about 1e-6; a
# wrong tile, row, column or scale reaches 0.2 to 1.
ROUNDED_LIMIT = 0.1
FLOAT32_LIMIT = 1e-3
# The side of a tile region, and the fewest elements of a row region.
REGION_SIDE = 16
# A region is measured against its own size plus this share of the whole
# result's RMS, so the rounding of a region of near-zeros reads small.
REGION_FLOOR = 0.1
# The widest integer format whose values are codes, forgiven one code; a
# wider integer (an accumulator, an index) must be exact.
CODE_BITS = 16
# The dtype an outlier CSR is graded as, the matrix it encodes: one with no
# step (``format_step``), so the two matrices must be equal.
OUTLIER_MATRIX = "outlier matrix"
# The results of ``quantize_mx_outlier`` that make up its CSR, by position:
# data, indices, row pointers.
_CSR_RESULTS = (0, 1, 2)
_OUTLIER_QUANTIZE = torch.ops.quantized_ops.quantize_mx_outlier.default
_SDPA_MX = torch.ops.quantized_ops.sdpa_mx.default
# ``sdpa_mx``'s positional arguments, in order.
_SDPA_MX_ARGS = (
    "query",
    "key",
    "value",
    "attn_mask",
    "dropout_p",
    "is_causal",
    "query_residual",
    "key_residual",
    "value_residual",
    "residual_mask",
)
# The query rows ``inner_step`` takes at a time.
_STEP_TILE = 64
# Ops that move no element of their result further than their first
# operand's element moved: data movement and relu.  An inner step carries
# through them unchanged (``output_grading``).
_CARRIES_STEP = (
    torch.ops.aten.relu.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.transpose.int,
)
# Each MX quantize: the position of its block size among its arguments,
# and its results as ``{codes position: scale position}``.
_MX_QUANTIZES = {
    torch.ops.quantized_ops.quantize_mx.default: (3, {1: 0}),
    torch.ops.quantized_ops.quantize_mx_transpose.default: (2, {1: 0, 3: 2}),
    _OUTLIER_QUANTIZE: (3, {4: 3}),
}


@dataclass
class Grade:
    """How a result compares with its reference.

    The result is compared in value space -- MX codes times their block
    scales -- with one step of its format forgiven per element
    (``format_step``).  ``error`` is the worst region's relative error:
    over each row (the last dim, every other dim folded into rows) and
    each ``REGION_SIDE`` square tile, each widened on a short or narrow
    result to hold as many elements as it would (``_region_shapes``), the
    norm of the unforgiven difference over the norm of the reference plus
    ``REGION_FLOOR`` of the result's RMS per element.

    Attributes:
        dtype: The dtype it is graded as.
        passed: Whether ``error`` is within ``limit``; for a format with no
            step (``format_step``), whether the two are equal.
        limit: The largest ``error`` that passes.
        error: The worst region's relative error; ``inf`` for a NaN,
            mismatched infinities or shapes.
        region: Where ``error`` is, in the result as ``[rows, last dim]``:
            ``row r`` or ``rows a-b``, with ``columns c-d`` of them for a
            tile.
        beyond_step: The elements further than one step from the reference.
        relative_l2: The whole difference's norm over the reference's.
        failing: The elements ``torch.allclose`` fails at the dtype's pair.
        numel: The elements compared.
        rtol_needed: The smallest rtol ``torch.allclose`` would pass at, at
            each atol of ``RECORDED_ATOLS``; ``inf`` where none would.
        atol_needed: The smallest atol it would pass at the dtype's rtol;
            ``inf`` where none would.
        inner_step: The largest step forgiven on top of the format's for
            a format the op quantizes inside (``inner_step``); 0 for none.
    """

    dtype: str
    passed: bool
    limit: float
    error: float
    region: str
    beyond_step: int
    relative_l2: float
    failing: int
    numel: int
    rtol_needed: Dict[float, float]
    atol_needed: float
    inner_step: float = 0.0

    def describe(self) -> str:
        """The region error, then the allclose numbers, as one line."""
        rtols = ", ".join(
            f"{rtol:.3g} at atol {atol:g}"
            for atol, rtol in self.rtol_needed.items()
        )
        inner = (
            f", inner code steps forgiven (up to {self.inner_step:.3g})"
            if self.inner_step
            else ""
        )
        return (
            f"error {self.error:.3g} at {self.region} (limit {self.limit:g})"
            f"{inner}, "
            f"{self.beyond_step} of {self.numel} elements beyond one step, "
            f"relative L2 {self.relative_l2:.3g}; allclose: {self.failing} "
            f"of {self.numel} elements fail as {self.dtype}; needs rtol "
            f"{rtols}; atol {self.atol_needed:.3g} at its rtol"
        )


def format_step(magnitude: torch.Tensor, dtype: str) -> Optional[torch.Tensor]:
    """One step of format ``dtype`` at each element of ``magnitude``: the
    gap below it between the format's values (an ulp of a torch float, one
    code of an integer of at most ``CODE_BITS``).  None for a format whose
    values must be exact: a wider integer, bool, ``OUTLIER_MATRIX``."""
    if dtype == OUTLIER_MATRIX:
        return None
    try:
        parsed = parse_dtype(dtype)
    except ValueError:
        return None
    if isinstance(parsed, torch.dtype):
        if not parsed.is_floating_point:
            return None
        exponent = torch.frexp(magnitude).exponent
        return torch.ldexp(
            torch.full_like(magnitude, torch.finfo(parsed).eps), exponent - 1
        )
    if isinstance(parsed, IntegerDtype):
        return torch.ones_like(magnitude) if parsed.bits <= CODE_BITS else None
    levels = parsed.levels().to(torch.float64)
    upper = torch.searchsorted(levels, magnitude).clamp(1, levels.numel() - 1)
    return levels[upper] - levels[upper - 1]


def _region_error(difference, want):
    """``(error, region)`` of ``difference`` against ``want``, both
    ``[rows, columns]`` float64 (``Grade.error``), over the regions
    ``_region_shapes`` gives, each measured on its own elements."""
    rows, columns = want.shape
    floor = (REGION_FLOOR * want.square().mean().sqrt()).square()
    real = torch.ones_like(want)
    worst = (0.0, "nowhere")
    for height, width in _region_shapes(rows, columns):

        def regions(t):
            t = torch.nn.functional.pad(
                t, (0, -columns % width, 0, -rows % height)
            )
            bands, spans = t.shape[0] // height, t.shape[1] // width
            t = t.reshape(bands, height, spans, width).transpose(1, 2)
            return t.reshape(bands, spans, height * width)

        d, w, n = regions(difference), regions(want), regions(real)
        numerator = d.square().sum(-1)
        ratio = numerator / (w.square().sum(-1) + n.sum(-1) * floor)
        ratio = torch.where(numerator == 0, 0.0, ratio)
        band, span = divmod(int(ratio.argmax()), ratio.shape[1])
        error = ratio[band, span].sqrt().item()
        if error > worst[0]:
            first, last = band * height, min(band * height + height, rows) - 1
            left = span * width
            right = min(left + width, columns) - 1
            where = f"row {first}" if first == last else f"rows {first}-{last}"
            if (left, right) != (0, columns - 1):
                where = (
                    f"column {left}"
                    if left == right
                    else f"columns {left}-{right}"
                ) + f" of {where}"
            worst = (error, where)
    return worst


def _region_shapes(rows: int, columns: int) -> list:
    """The ``(height, width)`` of the two kinds of region a ``[rows,
    columns]`` result is graded on: a row, and a ``REGION_SIDE`` square
    tile.  A region of a result too short or too narrow to fill it is
    widened along the other dim until it holds as many elements: rows of
    fewer than ``REGION_SIDE`` elements are taken together, a tile of
    fewer than ``REGION_SIDE`` rows or columns is stretched to
    ``REGION_SIDE`` squared elements.  So no region is a few elements,
    nor a few elements repeated down identical rows, whose rounding alone
    would decide it."""
    side = REGION_SIDE
    if rows < side:
        tile = (rows, math.ceil(side * side / rows))
    else:
        tile = (math.ceil(side * side / min(side, columns)), side)
    return [(math.ceil(side / columns), columns), tile]


def _allclose_numbers(want, got, rtol, atol, finite, hopeless):
    """``(failing, rtol_needed, atol_needed)`` of ``torch.allclose`` at
    ``(rtol, atol)``: the failing elements, the smallest rtol passing at
    each atol of ``RECORDED_ATOLS`` and the smallest atol passing at
    ``rtol``."""
    failing = int((~torch.isclose(got, want, rtol=rtol, atol=atol)).sum())
    difference = (got - want).abs()[finite]
    magnitude = want.abs()[finite]
    rtol_needed = {}
    for recorded_atol in RECORDED_ATOLS:
        excess = difference - recorded_atol
        needed = torch.where(
            magnitude > 0,
            excess / magnitude,
            torch.where(excess > 0, math.inf, 0.0),
        )
        worst = needed.max().item() if needed.numel() else 0.0
        rtol_needed[recorded_atol] = math.inf if hopeless else max(worst, 0.0)
    excess = difference - rtol * magnitude
    worst = excess.max().item() if excess.numel() else 0.0
    atol_needed = math.inf if hopeless else max(worst, 0.0)
    return failing, rtol_needed, atol_needed


def grade(
    want: torch.Tensor,
    got: torch.Tensor,
    dtype,
    limit: float,
    scales: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
    inner: Optional[torch.Tensor] = None,
) -> Grade:
    """Grade ``got`` against its reference ``want``, a result of ``dtype``
    (a logical dtype name or a torch dtype), by its region error
    (``Grade.error``) within ``limit``, with the ``torch.allclose`` numbers
    at the dtype's pair (``ALLCLOSE_TOLERANCES``) for information.  A NaN
    never passes, infinities must match, tensors of different shapes fail,
    and a format with no step (``format_step``) must be equal.

    Args:
        want: The reference.
        got: The result.
        dtype: Its logical dtype.
        limit: The largest region error that passes.
        scales: For MX codes, ``(want's scales, got's scales, block
            size)``: the codes are graded as values, each times its
            block's scale, one step being one code at the larger scale.
        inner: For a result of an op that quantizes inside itself, the
            step one code of that format moves each element by
            (``inner_step``), forgiven on top of the format's step.
    """
    dtype = str(dtype).removeprefix("torch.")
    rtol, atol = ALLCLOSE_TOLERANCES.get(dtype, (0.0, 0.0))
    numel = want.numel()
    if want.shape != got.shape:
        nowhere = {a: math.inf for a in RECORDED_ATOLS}
        return Grade(
            dtype,
            False,
            limit,
            math.inf,
            "shape",
            numel,
            math.inf,
            numel,
            numel,
            nowhere,
            math.inf,
        )
    want = want.to(torch.float64)
    got = got.to(torch.float64)
    finite = want.isfinite() & got.isfinite()
    close = torch.isclose(got, want, rtol=rtol, atol=atol)
    # A NaN or an infinity that differs fails at any tolerance.
    hopeless = bool((~close & ~finite).any())
    failing, rtol_needed, atol_needed = _allclose_numbers(
        want, got, rtol, atol, finite, hopeless
    )
    step = format_step(torch.maximum(want.abs(), got.abs()), dtype)
    if scales is not None and step is not None:
        want_scale, got_scale = (
            repeat_per_block(scale.to(torch.float64), want, scales[2])
            for scale in scales[:2]
        )
        want, got = want * want_scale, got * got_scale
        step = step * torch.maximum(want_scale.abs(), got_scale.abs())
    want = torch.where(finite, want, 0.0)
    got = torch.where(finite, got, 0.0)
    difference = got - want
    exact = step is None
    step = torch.where(finite, 0.0 if exact else step, 0.0)
    inner_largest = 0.0
    if inner is not None and not exact:
        inner = inner.to(torch.float64).expand(step.shape)
        step = step + torch.where(finite, inner, 0.0)
        inner_largest = inner.max().item() if inner.numel() else 0.0
    unforgiven = (difference.abs() - step).clamp_min(0)
    beyond_step = int((unforgiven > 0).sum())
    as_rows = want.reshape(-1, want.shape[-1] if want.dim() else 1)
    error, region = (
        _region_error(unforgiven.reshape(as_rows.shape), as_rows)
        if numel
        else (0.0, "nowhere")
    )
    norm = want.norm().item()
    relative_l2 = (
        difference.norm().item() / norm
        if norm > 0
        else (0.0 if beyond_step == 0 else math.inf)
    )
    if hopeless:
        error, region, relative_l2 = math.inf, "a NaN or infinity", math.inf
    passed = not hopeless and (beyond_step == 0 if exact else error <= limit)
    return Grade(
        dtype,
        passed,
        limit,
        error,
        region,
        beyond_step,
        relative_l2,
        failing,
        numel,
        rtol_needed,
        atol_needed,
        inner_largest,
    )


def inner_step(node: Node, value_of) -> Optional[torch.Tensor]:
    """How far the codes of a format ``node``'s op quantizes inside itself
    can move each element of its result, each landing on a neighbouring
    code; None for an op that quantizes nothing inside.

    An MX flash attention (``sdpa_mx`` with ``probs_qmap``) quantizes its
    probabilities before weighting the values by them; the kernel scales
    each key tile by the row's running maximum, the reference each block
    by its own, so every probability rounds on another grid and may land
    one code away, at most the row's scale (its largest probability over
    the format's largest level) times the larger gap beside the level it
    rounds to.  Output element ``(i, d)`` sums those moves times
    ``|V_kd|`` over the keys; taken as independent, they add as the root
    of their squares' sum.  A masked probability, exactly zero, moves
    nothing.  The query rows are walked ``_STEP_TILE`` at a time, so the
    probabilities of only one query tile are held at once.

    Args:
        node: The op.
        value_of: The value an operand node holds.
    """
    if node.target is not _SDPA_MX or node.kwargs.get("probs_qmap") is None:
        return None
    operands = dict(zip(_SDPA_MX_ARGS, node.args))
    operands.update(node.kwargs)
    operands = {
        name: _value_or_none(arg, value_of) for name, arg in operands.items()
    }
    levels = _probability_levels(operands)
    gaps = _neighbour_gaps(levels)
    quant_max = operands.get("probs_quant_max") or levels[-1].item()
    query, key, value = (
        torch.ops.quantized_ops.dequantize_mx(
            operands[name],
            operands.get(f"{name}_scale"),
            operands.get("block_size"),
            operands.get("input_code" if name == "query" else "weight_code"),
        ).float()
        for name in ("query", "key", "value")
    )
    if operands.get("enable_gqa", False):
        # Each key and value head serves a group of query heads, a split
        # cache's residual keys too, as ``sdpa_mx`` repeats them.
        group = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(group, dim=-3)
        value = value.repeat_interleave(group, dim=-3)
        if operands.get("key_residual") is not None:
            operands["key_residual"] = operands[
                "key_residual"
            ].repeat_interleave(group, dim=-3)
    squared = value.square()
    allowance = query.new_zeros(*query.shape[:-1], value.shape[-1])
    for start in range(0, query.shape[-2], _STEP_TILE):
        rows = slice(start, start + _STEP_TILE)
        probabilities = _attention_probabilities(operands, query, key, rows)
        row_scale = probabilities.amax(-1, keepdim=True) / quant_max
        position = probabilities / row_scale.clamp_min(1e-30)
        step = gaps[_nearest_level(position, levels)] * row_scale
        step = torch.where(probabilities > 0, step, 0.0)
        allowance[..., rows, :] = (step.square() @ squared).sqrt()
    return allowance


def _nearest_level(position, levels) -> torch.Tensor:
    """The index of the level of ``levels`` (ascending) nearest each
    element of ``position``."""
    upper = torch.searchsorted(levels, position.contiguous())
    upper = upper.clamp(1, levels.numel() - 1)
    lower = upper - 1
    nearer_lower = (position - levels[lower]) <= (levels[upper] - position)
    return torch.where(nearer_lower, lower, upper)


def _probability_levels(operands) -> torch.Tensor:
    """The non-negative values an MX flash attention's quantized
    probability can take per unit of its block scale, ascending: the
    entries of the codebook it decodes them through (``input_code``), else
    the levels of its quantization map."""
    code = operands.get("input_code")
    qmap = operands["probs_qmap"]
    if code is not None:
        levels = code.flatten().float().unique()
    elif qmap.numel() == QMAP_SIZE and qmap.dim() == 1:
        levels = qmap_levels(qmap).float()
    else:
        levels = qmap.flatten().float().unique()
    return levels[levels >= 0]


def _neighbour_gaps(levels: torch.Tensor) -> torch.Tensor:
    """For each of ``levels``, the larger gap to a neighbouring level: how
    far one flipped code moves a value that rounds to it."""
    gaps = levels[1:] - levels[:-1]
    below = torch.cat([gaps[:1], gaps])
    above = torch.cat([gaps, gaps[-1:]])
    return torch.maximum(below, above)


def _attention_probabilities(operands, query, key, rows) -> torch.Tensor:
    """The main keys' softmax probabilities of query ``rows`` of an MX
    flash attention, as ``sdpa_mx`` computes them unquantized: scaled
    scores under its mask (``is_causal``: each query sees the keys up to
    its own position) normalized together with a split cache's residual
    keys; zero where masked."""
    scale = operands.get("scale") or 1.0 / math.sqrt(query.shape[-1])
    scores = query[..., rows, :] @ key.transpose(-1, -2) * scale
    first = rows.start
    count = scores.shape[-2]
    if operands.get("is_causal", False):
        positions = torch.arange(first, first + count).unsqueeze(-1)
        scores = scores.masked_fill(
            torch.arange(key.shape[-2]) > positions, float("-inf")
        )
    scores = _masked_rows(scores, operands.get("attn_mask"), rows)
    normalizer = scores.logsumexp(-1, keepdim=True)
    residual_key = operands.get("key_residual")
    if residual_key is not None:
        residual = operands["query_residual"][..., rows, :].float()
        residual = residual @ residual_key.float().transpose(-1, -2) * scale
        residual = _masked_rows(residual, operands.get("residual_mask"), rows)
        normalizer = torch.logaddexp(
            normalizer, residual.logsumexp(-1, keepdim=True)
        )
    return torch.nan_to_num((scores - normalizer).exp())


def _masked_rows(scores, mask, rows):
    """``scores`` of query ``rows`` under ``mask``, as ``sdpa_mx`` masks:
    a bool mask keeps where true, a float one adds."""
    if mask is None:
        return scores
    if mask.shape[-2] != 1:
        mask = mask[..., rows, :]
    if mask.dtype == torch.bool:
        return scores.masked_fill(~mask, float("-inf"))
    return scores + mask.float()


def _value_or_none(arg, value_of):
    """``arg``'s value when it is a node, else ``arg``."""
    return value_of(arg) if isinstance(arg, Node) else arg


def _output_dtype(node: Node):
    """The logical dtype ``node``'s value is stored in: its
    ``meta["dtype"]``, a multi-output parent's entry for a ``getitem``,
    else its tensor dtype."""
    dtype = node.meta.get("dtype")
    if dtype is None and node.target is operator.getitem:
        parent = node.args[0].meta.get("dtype")
        if isinstance(parent, (list, tuple)):
            dtype = parent[node.args[1]]
    if isinstance(dtype, (list, tuple)) or dtype is None:
        value = getattr(node, "value", None)
        if value is None:
            value = node.meta.get("val")
        dtype = getattr(value, "dtype", None)
    return dtype


@dataclass
class OutputGrading:
    """How each flat output of a graph is graded, read before it is
    compiled (``output_grading``).

    Attributes:
        dtypes: Each output's logical dtype (``_output_dtype``).
        scales: Each output that is MX codes whose scales are an output
            too -> ``(the scales' output index, block size)``.
        inner_steps: Each output's ``inner_step``, carried through the ops
            after the op that quantizes inside that move no element further
            than their operand moved (``_CARRIES_STEP``); None for the rest.
        limit: The region error the outputs may reach: ``FLOAT32_LIMIT``
            when the graph reads and computes no value stored quantized
            and computes every value in float32 or wider, else
            ``ROUNDED_LIMIT`` (``_kernel_limit``'s rule over the graph).
    """

    dtypes: list
    scales: dict
    inner_steps: list
    limit: float


def output_grading(model: GraphModule, args) -> OutputGrading:
    """How each flat output of ``model``, run on ``args``, is graded.  The
    graph runs only when an op in it quantizes inside itself."""
    output = next(iter(model.graph.find_nodes(op="output")))
    produced, _ = tree_flatten(output.args)
    produced = [node for node in produced if node is not None]
    index = {node: i for i, node in enumerate(produced)}
    scales = {
        index[codes]: (index[pair[0]], pair[1])
        for codes, pair in _mx_pairs(produced).items()
    }
    dtypes = [_output_dtype(node) for node in produced]
    limit = _graph_limit(model)
    quantizing = [
        node
        for node in model.graph.nodes
        if node.target is _SDPA_MX and node.kwargs.get("probs_qmap")
    ]
    if not quantizing:
        return OutputGrading(dtypes, scales, [None] * len(produced), limit)
    value_of = record_kernel_values(model, args).values.__getitem__
    steps = {}
    for node in model.graph.nodes:
        if node.op != "call_function":
            continue
        step = inner_step(node, value_of)
        operand = node.args[0] if node.args else None
        if step is None and node.target in _CARRIES_STEP and operand in steps:
            rest = [_value_or_none(arg, value_of) for arg in node.args[1:]]
            step = node.target(steps[operand], *rest).contiguous()
        if step is not None:
            steps[node] = step
    inner_steps = [steps.get(node) for node in produced]
    return OutputGrading(dtypes, scales, inner_steps, limit)


def _graph_limit(model: GraphModule) -> float:
    """``_kernel_limit``'s rule over every node of ``model``: a stored
    (quantized) dtype anywhere, or a computed float narrower than 32 bits,
    gives ``ROUNDED_LIMIT``."""
    for node in model.graph.nodes:
        stored = node.meta.get("dtype")
        stored = stored if isinstance(stored, (list, tuple)) else [stored]
        if any(_narrow(dtype) for dtype in stored if dtype is not None):
            return ROUNDED_LIMIT
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        values, _ = tree_flatten(getattr(node, "value", None))
        if any(_narrow(getattr(v, "dtype", None)) for v in values):
            return ROUNDED_LIMIT
    return FLOAT32_LIMIT


def _narrow(dtype) -> bool:
    """Whether ``dtype`` (a name or a torch dtype) is a quantized format
    or a float narrower than 32 bits."""
    if dtype is None:
        return False
    if isinstance(dtype, str):
        dtype = parse_dtype(dtype)
    if not isinstance(dtype, torch.dtype):
        return True
    return dtype.is_floating_point and torch.finfo(dtype).bits < 32


def grade_outputs(grading: OutputGrading, wanted, got) -> List[Grade]:
    """``grade`` of each of ``got`` against ``wanted``, a graph's flat
    outputs graded as ``grading`` says and then any further results (a
    buffer written in place) as their tensor dtype, at its limit."""
    grades = []
    for index, (want, result) in enumerate(zip(wanted, got)):
        known = index < len(grading.dtypes)
        dtype = grading.dtypes[index] if known else want.dtype
        paired = None
        if index in grading.scales:
            position, block_size = grading.scales[index]
            paired = (wanted[position], got[position], block_size)
        inner = grading.inner_steps[index] if known else None
        grades.append(grade(want, result, dtype, grading.limit, paired, inner))
    return grades


@dataclass
class KernelValues:
    """What the unbufferized graph computed on real inputs.

    Attributes:
        values: The value of every top-level node and of every node of a
            ``cond``'s branches, each branch run on the values the
            ``cond``'s operands held before it ran, taken or not.
        before_writes: A copy, taken before the run, of each buffer or
            input the run wrote in place and that was put back since:
            ``values`` holds the tensor itself.
        outputs: The graph's outputs.
        grades: ``(kernel, result index, Grade)`` of every kernel result
            compared so far, in program order; the grade is None for a
            kernel that could not be run on recorded values or a result
            its nest does not return.  An outlier quantize's CSR is one
            grade, at its data result's index.
        output_grades: ``(output index, Grade)`` of each output of the
            grouped graph against the graph's before grouping
            (``grade_grouped_outputs``), for information.
        group_grades: ``(kernel, members, value, Grade or None, note)``
            of each value a kernel fusion made stands for -- the fused
            kernel, the ops it holds, the original value's name, with
            ``[i]`` for one result of a multi-output op -- against that
            value (``grade_groups``): the grade is None, and ``note``
            says why, for one that could not be compared.
        mx_scales: Each MX quantize's codes ``getitem`` -> ``(its scales
            getitem, block size)``, among the recorded nodes.
        kernel_csrs: Each outlier quantize kernel's own CSR results, by
            result index, as its nest stored them: what a later kernel
            reading them runs on (``name_results``).
        block_tables: Each outlier quantize's block table, by the
            producer's name, as its nest filled it: where each (K slice,
            row block) block of its CSR starts.
    """

    values: Dict[Node, object]
    before_writes: Dict[Node, torch.Tensor]
    outputs: object
    grades: List[Tuple[str, int, Optional[Grade]]] = field(default_factory=list)
    output_grades: List[Tuple[int, Grade]] = field(default_factory=list)
    group_grades: List[Tuple[str, tuple, str, Optional[Grade], str]] = field(
        default_factory=list
    )
    mx_scales: Dict[Node, Tuple[Node, int]] = field(default_factory=dict)
    kernel_csrs: Dict[Node, Dict[int, torch.Tensor]] = field(
        default_factory=dict
    )
    block_tables: Dict[str, torch.Tensor] = field(default_factory=dict)


class _Recorder(Interpreter):
    """Runs a graph keeping every node's value in ``values``; a ``cond``
    also runs both its branches, each on copies of the operands' values as
    they were before it ran, keeping their nodes' values too, so a kernel
    in a branch the run did not take is checked as well."""

    def __init__(self, module: GraphModule, values: Dict[Node, object]):
        super().__init__(module, garbage_collect_values=False)
        self.values = values

    def run_node(self, node: Node):
        branches = []
        if node.op == "call_function" and node.target is _COND:
            _, true_branch, false_branch, operands = node.args
            for handle in (true_branch, false_branch):
                inputs = [
                    v.clone() if isinstance(v, torch.Tensor) else v
                    for v in self.map_nodes_to_values(operands, node)
                ]
                branches.append(
                    (fetch_attr(self.module, handle.target), inputs)
                )
        result = super().run_node(node)
        self.values[node] = result
        for branch, inputs in branches:
            _Recorder(branch, self.values).run(*inputs)
        return result


def record_kernel_values(model: GraphModule, args) -> KernelValues:
    """Run the unbufferized ``model`` on ``args`` and keep every node's
    value (``KernelValues.values``).  The buffers the run writes in place
    are put back.

    Args:
        model: The grouped graph, before ``bufferize_graph``, its deferred
            constants installed.
        args: Its flat inputs, real tensors.
    """
    written = written_buffers(model.graph)
    attributes = {
        node: fetch_attr(model, node.target)
        for node in model.graph.find_nodes(op="get_attr")
        if node.target in written
    }
    # A branch that writes a buffer is among the written targets too.
    buffers = {
        node: value
        for node, value in attributes.items()
        if isinstance(value, torch.Tensor)
    }
    # An input the run writes in place (a training step's gradient or
    # parameter) is a written buffer too.
    placeholders = model.graph.find_nodes(op="placeholder")
    buffers.update(
        (node, value)
        for node, value in zip(placeholders, args)
        if isinstance(value, torch.Tensor)
    )
    before = {node: value.clone() for node, value in buffers.items()}
    values = {}
    with torch.no_grad(), rounded_once_kernels():
        outputs = _Recorder(model, values).run(*args)
    outputs, _ = tree_flatten(outputs)
    outputs = [
        value.clone() if isinstance(value, torch.Tensor) else value
        for value in outputs
    ]
    before_writes = {}
    for node, value in buffers.items():
        if not torch.equal(value, before[node]):
            value.copy_(before[node])
            before_writes[node] = before[node]
    return KernelValues(
        values, before_writes, outputs, mx_scales=_mx_pairs(values)
    )


def grade_grouped_outputs(recorded: KernelValues, ungrouped) -> None:
    """Append to ``recorded.output_grades`` the grade of each output of
    the grouped graph against the same output of the graph before
    grouping, run on the same inputs, at ``ROUNDED_LIMIT``: a whole
    program's output, where later layers amplify a kernel's rounding, so
    it is information, not part of the check.

    Args:
        recorded: The grouped graph's run (``record_kernel_values``).
        ungrouped: The flat outputs of the graph before ``fuse_kernels``.
    """
    for index, (want, got) in enumerate(zip(ungrouped, recorded.outputs)):
        if isinstance(want, torch.Tensor) and isinstance(got, torch.Tensor):
            recorded.output_grades.append(
                (index, grade(want, got, want.dtype, ROUNDED_LIMIT))
            )


def _mx_scale_position(quantize, position) -> Optional[Tuple[int, int]]:
    """For result ``position`` of ``quantize`` when it is an MX quantize's
    codes: ``(position of its block scales, block size)``; else None."""
    known = _MX_QUANTIZES.get(getattr(quantize, "target", None))
    if known is None or position not in known[1]:
        return None
    return known[1][position], quantize.args[known[0]]


def _mx_pairs(nodes) -> Dict[Node, Tuple[Node, int]]:
    """Among ``nodes``, each ``getitem`` of an MX quantize's codes whose
    scales are picked among them too -> ``(that scales getitem, block
    size)``."""
    picks = {
        (node.args[0], node.args[1]): node
        for node in nodes
        if node.op == "call_function" and node.target is operator.getitem
    }
    pairs = {}
    for (quantize, position), codes in picks.items():
        found = _mx_scale_position(quantize, position)
        scales = None if found is None else picks.get((quantize, found[0]))
        if scales is not None:
            pairs[codes] = (scales, found[1])
    return pairs


def _stood_for(node: Node, unfused: KernelValues, stands_for) -> Node:
    """The node whose value ``node`` holds, following ``stands_for``
    (``FusionRecord.stands_for``) to a node the run before fusion
    recorded, or to the last node fusion made on the way (a stacked
    linear's whole result, which stands for values of the graph before
    fusion only through its views)."""
    while node not in unfused.values and node in stands_for:
        node = stands_for[node]
    return node


def _producing_kernel(node: Node) -> Optional[Node]:
    """The kernel whose result ``node`` picks or views: ``node`` itself,
    or the first kernel up its chain of first operands."""
    while node.op == "call_function" and not is_kernel_node(node):
        operands = node.all_input_nodes
        if not operands:
            return None
        node = operands[0]
    return node if node.op == "call_module" or is_kernel_node(node) else None


class _UnfusedInputs(Interpreter):
    """Runs a grouped graph with every value the graph before fusion
    computed taken from that run (``unfused``): a node fusion kept holds
    its recorded value, and a node fusion made to stand for one
    (``stands_for``) is computed from those values, kept as ``stand_ins``
    and then replaced by the value it stands for.  So every fused kernel
    runs on the values its original ops read.

    Args:
        module: The grouped graph, or a ``cond`` branch of it.
        unfused: The run before fusion (``record_kernel_values``).
        stands_for: ``FusionRecord.stands_for``.
        stand_ins: Receives ``(node, original, computed value)`` per
            stand-in, and ``(node, None, reason)`` per stand-in that
            cannot be compared.
    """

    def __init__(self, module, unfused, stands_for, stand_ins):
        super().__init__(module, garbage_collect_values=True)
        self.unfused = unfused
        self.stands_for = stands_for
        self.stand_ins = stand_ins
        # The node being run, named if the run fails.
        self.current = next(iter(module.graph.nodes))

    def run_node(self, node):
        self.current = node
        if node in self.unfused.values:
            return self.unfused.values[node]
        if node.op == "call_module":
            computed = self._run_group(node)
        else:
            computed = super().run_node(node)
        if node not in self.stands_for:
            return computed
        original = _stood_for(node, self.unfused, self.stands_for)
        if original not in self.unfused.values:
            # A value fusion made itself: graded where its views stand for
            # values of the graph before fusion.
            return computed
        if written_operands(original) or original in self.unfused.before_writes:
            self.stand_ins.append(
                (node, None, f"{original.name} is written in place")
            )
            return computed
        self.stand_ins.append((node, original, computed))
        return self.unfused.values[original]

    def _run_group(self, node):
        """Run group ``node`` on copies of its operands' values when it
        writes any of them in place."""
        args, kwargs = self.fetch_args_kwargs_from_env(node)
        module = fetch_attr(self.module, node.target)
        if any(written_operands(n) for n in module.graph.nodes):
            args, kwargs = tree_map(
                lambda v: v.clone() if isinstance(v, torch.Tensor) else v,
                (args, kwargs),
            )
        return self.call_module(node.target, args, kwargs)


def grade_groups(model: GraphModule, unfused: KernelValues, stands_for) -> list:
    """Grade every value a kernel fusion made stands for -- a group's
    result as its readers read it, a view of a stacked linear's result, a
    copy of a producer -- computed with every kernel run on the values its
    original ops read before fusion, against the value it stands for, at
    its kernel's limit (``grade``).  A multi-output op's value is graded
    result by result, and an MX quantize's codes with their scales.  A
    value that cannot be compared is listed with a note instead, and so is
    the op the run stopped at, should a fused kernel fail to run on the
    values before fusion: the values after it are then not checked.

    Args:
        model: The grouped graph.
        unfused: The run of the graph before fusion, on the same inputs.
        stands_for: ``FusionRecord.stands_for``.

    Returns:
        ``KernelValues.group_grades``.
    """
    modules = [model] + [
        fetch_attr(model, handle.target)
        for node in model.graph.nodes
        if node.op == "call_function" and node.target is _COND
        for handle in node.args[1:3]
    ]
    stand_ins = []
    with torch.no_grad(), rounded_once_kernels():
        for module in modules:
            run = _UnfusedInputs(module, unfused, stands_for, stand_ins)
            try:
                run.run(initial_env=_placeholder_values(module, unfused))
            except Exception as error:
                stopped = run.current
                note = (
                    f"the check stopped at {stopped.name}, the fused values "
                    f"after it are not checked: {type(error).__name__}: "
                    f"{error}"
                )
                stand_ins.append((stopped, None, note))
    computed = {
        original: value
        for _, original, value in stand_ins
        if original is not None
    }
    grades = []
    for node, original, value in stand_ins:
        kernel = _producing_kernel(node)
        name = node.name if kernel is None else kernel.name
        members = () if kernel is None else _members(model, kernel)
        if original is None:
            grades.append((name, members, node.name, None, value))
            continue
        limit = (
            ROUNDED_LIMIT
            if kernel is None
            else _kernel_limit(read_kernel(kernel))
        )
        for label, result, note in _stand_in_grades(
            original, value, unfused, computed, limit
        ):
            grades.append((name, members, label, result, note))
    return grades


def _stand_in_grades(original, value, unfused, computed, limit):
    """``(value name, Grade or None, note)`` of ``value``, computed for
    ``original``, against its value before fusion: one per result of a
    multi-output op, ``name[i]``; MX codes graded with their scales (the
    stand-in's own for a whole quantize, else the scales' stand-in among
    ``computed``)."""
    want = unfused.values[original]
    if isinstance(want, torch.Tensor):
        paired = None
        if original in unfused.mx_scales:
            scales, block_size = unfused.mx_scales[original]
            if scales in computed:
                paired = (unfused.values[scales], computed[scales], block_size)
        dtype = original.meta.get("dtype")
        if not isinstance(dtype, str):
            dtype = want.dtype
        return [(original.name, grade(want, value, dtype, limit, paired), "")]
    wanted, _ = tree_flatten(want)
    got, _ = tree_flatten(value)
    if len(wanted) != len(got):
        note = f"{len(got)} results stand for {len(wanted)}"
        return [(original.name, None, note)]
    dtypes = original.meta.get("dtype")
    if not isinstance(dtypes, (list, tuple)):
        dtypes = [None] * len(wanted)
    grades = []
    for index, (want, result) in enumerate(zip(wanted, got)):
        label = f"{original.name}[{index}]"
        if not isinstance(want, torch.Tensor):
            if want != result:
                grades.append((label, None, f"{result!r} for {want!r}"))
            continue
        paired = None
        found = _mx_scale_position(original, index)
        if found is not None:
            paired = (wanted[found[0]], got[found[0]], found[1])
        dtype = dtypes[index] if index < len(dtypes) else None
        if not isinstance(dtype, str):
            dtype = want.dtype
        grades.append((label, grade(want, result, dtype, limit, paired), ""))
    return grades


def _members(model, kernel: Node) -> tuple:
    """The names of the ops kernel ``kernel`` holds: a group's compute
    ops, or a bare op itself."""
    if kernel.op != "call_module":
        return (kernel.name,)
    module = kernel.meta.get("submodule")
    if module is None:
        module = fetch_attr(model, kernel.target)
    return tuple(
        n.name
        for n in module.graph.nodes
        if n.op == "call_function" and is_kernel_node(n)
    )


def _placeholder_values(module, unfused):
    """Each placeholder of ``module`` -> its value in the run before
    fusion."""
    return {
        node: unfused.values[node]
        for node in module.graph.find_nodes(op="placeholder")
    }


def name_results(recorded: KernelValues, node: Node, results) -> None:
    """Record that the buffers ``results`` now stand for kernel ``node``'s
    results in the graph, so a later kernel reading one is run on the
    value ``node`` computed.  An outlier quantize's CSR buffers stand for
    what its nest stored in them (``KernelValues.kernel_csrs``).  Any other
    buffer of another shape than its result (a result stored padded or in
    another order) gets no value: a kernel reading it is recorded as not
    run."""
    wanted, _ = tree_flatten(recorded.values[node])
    stored = recorded.kernel_csrs.get(node, {})
    for index, (result, want) in enumerate(zip(results, wanted)):
        if index in stored:
            recorded.values[result] = stored[index]
            continue
        shape = getattr(result, "shape", None)
        if isinstance(want, torch.Tensor) and shape is not None:
            if tuple(shape) == tuple(want.shape):
                recorded.values[result] = want


def outlier_matrix(data, indices, indptr, table, columns) -> torch.Tensor:
    """The ``[*batch, rows, columns]`` outlier matrix a CSR encodes.

    ``indptr`` is ``[*batch, slices, rows + 1]``: per K slice of
    ``columns // slices`` columns, row pointers counted within the slice,
    whose ``indices`` are columns of the slice.  ``table`` is ``[*batch,
    slices, blocks]``: where in ``data`` / ``indices`` the entries of each
    slice's block of ``rows // blocks`` rows start.  A block's rows take
    their entries in order from there; an entry past them is not read.
    The graph's CSR is one slice and one block starting at 0.

    Args:
        data: The values, ``[*batch, stream]``.
        indices: Their columns, ``[*batch, stream]``.
        indptr: The row pointers.
        table: The blocks' starts.
        columns: The matrix's columns.

    Returns:
        The matrix, in ``data``'s dtype, zero where the CSR holds nothing.
    """
    batch = data.shape[:-1]
    slices, blocks = table.shape[-2:]
    rows = indptr.shape[-1] - 1
    block_rows, width = rows // blocks, columns // slices
    data = data.reshape(-1, data.shape[-1])
    indices = indices.reshape(-1, indices.shape[-1]).to(torch.int64)
    indptr = indptr.reshape(-1, slices, rows + 1).to(torch.int64)
    table = table.reshape(-1, slices, blocks).to(torch.int64)
    matrix = data.new_zeros(data.shape[0], rows, columns)
    for element, k, m in itertools.product(
        range(data.shape[0]), range(slices), range(blocks)
    ):
        pointers = indptr[element, k, m * block_rows : (m + 1) * block_rows + 1]
        start = int(table[element, k, m])
        entries = slice(start, start + int(pointers[-1] - pointers[0]))
        block_row = torch.repeat_interleave(
            torch.arange(block_rows), pointers[1:] - pointers[:-1]
        )
        column = k * width + indices[element, entries]
        matrix[element, m * block_rows + block_row, column] = data[
            element, entries
        ]
    return matrix.reshape(*batch, rows, columns)


def _result_dtypes(kernel) -> List[str]:
    """The logical dtype of each result of ``kernel`` (a ``KernelGraph``),
    in result order: its stored format (``KernelGraph.logical``), else its
    tensor dtype."""
    return [
        kernel.logical.get(result) or str(kernel.dtypes.get(result))
        for result in kernel.results
    ]


def _kernel_limit(kernel) -> float:
    """The region error ``kernel``'s results may reach: ``FLOAT32_LIMIT``
    when it reads and computes no value stored quantized and computes
    every value in float32 or wider (or not a float), else
    ``ROUNDED_LIMIT``.  A kernel reading quantized values may requantize
    inside an op (an MX attention quantizes its probabilities per key
    tile)."""
    if any(dtype is not None for dtype in kernel.logical.values()):
        return ROUNDED_LIMIT
    inputs = set(kernel.inputs)
    for value, dtype in kernel.dtypes.items():
        if value in inputs or not isinstance(dtype, torch.dtype):
            continue
        if dtype.is_floating_point and torch.finfo(dtype).bits < 32:
            return ROUNDED_LIMIT
    return FLOAT32_LIMIT


def _mx_scales(kernel) -> Dict[int, Tuple[int, int]]:
    """The results of ``kernel`` that are MX codes whose block scales are
    results too: ``{codes index: (scales index, block size)}``."""
    index = {result: i for i, result in enumerate(kernel.results)}
    return {
        index[codes]: (index[scales], block_size)
        for codes, (scales, block_size) in _mx_pairs(kernel.results).items()
    }


def _csr_results(kernel) -> Tuple[Dict[int, int], Optional[int]]:
    """Which results of ``kernel`` (a ``KernelGraph``) are an outlier
    quantize's CSR: ``({result index: CSR part}, columns)``, the parts its
    data (0), indices (1) and row pointers (2), and the columns of the
    matrix it quantizes; ``({}, None)`` for a kernel with no outlier
    quantize."""
    parts, columns = {}, None
    for index, result in enumerate(kernel.results):
        quantize = result.args[0] if result.target is operator.getitem else None
        if getattr(quantize, "target", None) is not _OUTLIER_QUANTIZE:
            continue
        if result.args[1] in _CSR_RESULTS:
            parts[index] = result.args[1]
            columns = kernel.shapes[quantize.args[0]][-1]
    return parts, columns


class _NestRun(Interpreter):
    """Runs a nest with the outlier block tables it shares: a table the
    run of an earlier nest filled (``KernelValues.block_tables``) is handed
    to the alloc that stands for it, and a table this nest allocates is
    recorded there once the run fills it.

    Args:
        nest: The bufferized kernel.
        recorded: The recorded run.
        producers: The producer each base-table tag of ``nest`` stands for
            here (a cached build carries the tags of the layer it was built
            for).
    """

    def __init__(self, nest, recorded, producers):
        super().__init__(nest)
        self.recorded = recorded
        self.producers = producers

    def run_node(self, node):
        tag = node.meta.get(BASE_TABLE_TAG)
        if tag is None:
            return super().run_node(node)
        producer = self.producers.get(tag, tag)
        table = self.recorded.block_tables.get(producer)
        if table is not None:
            return table.clone()
        table = super().run_node(node)
        self.recorded.block_tables[producer] = table
        return table


def _result_grades(
    node: Node, nest: GraphModule, recorded: KernelValues, producers
) -> Optional[List[Tuple[int, Optional[Grade]]]]:
    """``(result index, Grade)`` of each tensor result of kernel ``node``
    against the same result of ``nest``, its bufferized form, run on the
    values ``node``'s operands held in the recorded run, graded as the
    result's logical dtype: the grade is None for a result the nest does
    not return.  An outlier quantize's CSR is one grade, at its data
    result's index: the outlier matrix the nest's CSR and block table
    encode against the graph's (``outlier_matrix``); the nest's CSR is kept
    for the kernels reading it (``KernelValues.kernel_csrs``).  None when
    an operand has no recorded value (an earlier kernel's result stored in
    another size).

    The nest runs on copies of the activations and of the buffers the
    graph writes, so a nest that stores into an operand changes no
    recorded value.

    Args:
        node: The kernel.
        nest: Its bufferized form.
        recorded: The recorded run.
        producers: The producer each of the nest's base-table tags stands
            for (``_NestRun``).
    """
    operands = list(placeholder_operands(nest, node).values())
    known = recorded.values.keys() | recorded.before_writes.keys()
    if any(o is not None and o not in known for o in operands):
        return None
    inputs = []
    for operand in operands:
        if operand is None:
            inputs.append(None)
            continue
        value = recorded.before_writes.get(operand)
        if value is None:
            value = recorded.values[operand]
        if operand.op != "get_attr" or operand in recorded.before_writes:
            value, spec = tree_flatten(value)
            value = [
                v.clone() if isinstance(v, torch.Tensor) else v for v in value
            ]
            value = tree_unflatten(value, spec)
        inputs.append(value)
    with torch.no_grad(), oracle_disabled(), rounded_once_kernels():
        results, _ = tree_flatten(
            _NestRun(nest, recorded, producers).run(*inputs)
        )
    wanted, _ = tree_flatten(recorded.values[node])
    kernel = read_kernel(node)
    dtypes = _result_dtypes(kernel)
    limit = _kernel_limit(kernel)
    scales = _mx_scales(kernel)
    parts, columns = _csr_results(kernel)
    grades = []
    if parts:
        by_part = {part: index for index, part in parts.items()}
        stored = {index: results[index] for index in parts}
        recorded.kernel_csrs[node] = stored
        want_csr = [wanted[by_part[part]] for part in _CSR_RESULTS]
        got_csr = [stored[by_part[part]] for part in _CSR_RESULTS]
        batch = want_csr[0].shape[:-1]
        graph_table = torch.zeros(*batch, 1, 1, dtype=torch.int64)
        want_csr[2] = want_csr[2].unsqueeze(-2)
        grades.append(
            (
                by_part[0],
                grade(
                    outlier_matrix(*want_csr, graph_table, columns),
                    outlier_matrix(
                        *got_csr, recorded.block_tables[node.name], columns
                    ),
                    OUTLIER_MATRIX,
                    limit,
                ),
            )
        )
    for index, want in enumerate(wanted):
        if not isinstance(want, torch.Tensor) or index in parts:
            continue
        got = results[index] if index < len(results) else None
        if not isinstance(got, torch.Tensor):
            grades.append((index, None))
            continue
        dtype = dtypes[index] if index < len(dtypes) else want.dtype
        paired = None
        if index in scales:
            position, block_size = scales[index]
            got_scales = results[position] if position < len(results) else None
            if isinstance(got_scales, torch.Tensor):
                paired = (wanted[position], got_scales, block_size)
        inner = None
        if node.op == "call_function" and index == 0:
            inner = inner_step(node, lambda arg: _recorded(recorded, arg))
        grades.append((index, grade(want, got, dtype, limit, paired, inner)))
    return grades


def _recorded(recorded: KernelValues, node: Node):
    """The value ``node`` held when the recorded run read it."""
    value = recorded.before_writes.get(node)
    return recorded.values[node] if value is None else value


def kernel_grades(
    node: Node, nest: GraphModule, recorded: KernelValues, producers
) -> None:
    """Grade ``nest``, the bufferized form of kernel ``node``: append the
    grade of each of its results, run on the values ``node``'s operands
    held in the recorded run, against ``node``'s own to
    ``recorded.grades``.  A kernel reading a buffer with no recorded value
    is recorded with no grade.

    Args:
        node: The kernel.
        nest: Its bufferized form.
        recorded: The recorded run.
        producers: The outlier producer each base-table tag of ``nest``
            stands for at ``node``.
    """
    grades = _result_grades(node, nest, recorded, producers)
    if grades is None:
        recorded.grades.append((node.name, 0, None))
        return
    recorded.grades.extend((node.name, index, value) for index, value in grades)
