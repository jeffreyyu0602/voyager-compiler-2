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
information.  A result is scored by its worst ``TILE_SIDE`` square tile,
the tile's RMS error over its RMS value or the whole result's, whichever
is larger (``grade``): rounding stays near the format's precision, a
misplaced or missing tile, row or scale does not.  An outlier quantize's
CSR is stored in another layout by its kernel
(``backend/voyager/bufferize``'s packed blocks), so its data, indices and
row pointers are graded together as the outlier matrix each side encodes
(``outlier_matrix``), exactly; the kernel's own CSR buffers, with its block
table, are what a sparse GEMM reading them runs on.  The check runs beside
the compile in steps (``NumericsCheck``); a result beyond its limit is a
finding (``findings``), printed, and any other error raises.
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
from voyager_compiler.codegen.node_info import is_kernel_node, kernel_inputs
from voyager_compiler.codegen.bufferize.rounded_once import (
    rounded_once_kernels,
)
from voyager_compiler.codegen.bufferize.utils import graph_sites
from voyager_compiler.codegen.subgraph import placeholder_operands
from voyager_compiler.codegen.tiling import read_kernel
from voyager_compiler.ops import repeat_per_block
from voyager_compiler.quantization import IntegerDtype, parse_dtype
from voyager_compiler.shape_prop import (
    fetch_attr,
    written_buffers,
    written_operands,
)
from voyager_compiler.timing import tallied

_COND = torch.ops.higher_order.cond
# The score (``grade``) a result may reach: ``FLOAT32_LIMIT`` for a kernel
# that computes only in float32 or wider, ``ROUNDED_LIMIT`` for one that
# rounds to bfloat16, float16 or a quantized format.  A wrong tile, row,
# column or scale scores about 1.
ROUNDED_LIMIT = 0.2
FLOAT32_LIMIT = 1e-3
# The side of the square tiles a result is scored on.
TILE_SIDE = 16
# The widest integer whose values are rounded codes, scored as values; a
# wider integer (an accumulator, an index) must be exact.
CODE_BITS = 16
# The dtype an outlier CSR is graded as, the matrix it encodes, which must
# be exact.
OUTLIER_MATRIX = "outlier matrix"
# The results of ``quantize_mx_outlier`` that make up its CSR, by position:
# data, indices, row pointers.
_CSR_RESULTS = (0, 1, 2)
_OUTLIER_QUANTIZE = torch.ops.quantized_ops.quantize_mx_outlier.default
# Each MX quantize: the position of its block size among its arguments,
# and its results as ``{codes position: scale position}``.
_MX_QUANTIZES = {
    torch.ops.quantized_ops.quantize_mx.default: (3, {1: 0}),
    torch.ops.quantized_ops.quantize_mx_transpose.default: (2, {1: 0, 3: 2}),
    _OUTLIER_QUANTIZE: (3, {4: 3}),
}


@dataclass
class Grade:
    """How a result compares with its reference (``grade``).

    Attributes:
        passed: Whether the result is within its limit; for a result that
            must be exact, whether it equals the reference.
        score: The worst tile's score; 0 for an exact result that equals
            the reference, ``inf`` for one that does not, a NaN, an
            unmatched infinity or another shape.
        detail: The score, where it is and the sizes it compares, as the
            check prints it.
    """

    passed: bool
    score: float
    detail: str


def _must_be_exact(dtype) -> bool:
    """Whether a result of ``dtype`` (a name or a torch dtype) must equal
    its reference: bool, an integer wider than ``CODE_BITS`` or
    ``OUTLIER_MATRIX``.

    Raises:
        ValueError: ``dtype`` names no dtype ``parse_dtype`` knows.
    """
    name = str(dtype).removeprefix("torch.")
    if name == OUTLIER_MATRIX:
        return True
    parsed = parse_dtype(name)
    if parsed is torch.bool:
        return True
    return isinstance(parsed, IntegerDtype) and parsed.bits > CODE_BITS


def _first_nonfinite(want, got) -> Optional[str]:
    """Where the first NaN of ``want`` or ``got`` is, else the first
    infinity they do not share, both ``[rows, columns]``; None when there
    is neither."""
    nan = want.isnan() | got.isnan()
    if nan.any():
        row, column = nan.nonzero()[0].tolist()
        return f"NaN at row {row}, column {column}"
    unmatched = (want.isinf() | got.isinf()) & (want != got)
    if unmatched.any():
        row, column = unmatched.nonzero()[0].tolist()
        return f"unmatched infinity at row {row}, column {column}"
    return None


def _tile_sums(values: torch.Tensor) -> torch.Tensor:
    """The sum of ``values``, ``[rows, columns]``, over each ``TILE_SIDE``
    square tile, ``[row tiles, column tiles]``; edge tiles are smaller."""
    rows, columns = values.shape
    padded = torch.nn.functional.pad(
        values, (0, -columns % TILE_SIDE, 0, -rows % TILE_SIDE)
    )
    bands = padded.shape[0] // TILE_SIDE
    spans = padded.shape[1] // TILE_SIDE
    return padded.reshape(bands, TILE_SIDE, spans, TILE_SIDE).sum((1, 3))


def _span(name: str, first: int, last: int) -> str:
    """``name first`` for one index, else ``names first-last``."""
    return f"{name} {first}" if first == last else f"{name}s {first}-{last}"


def _tile_grade(want, error, limit) -> Grade:
    """``grade`` of a result whose difference from its reference ``want``
    is ``error``, both finite ``[rows, columns]`` float64."""
    counts = _tile_sums(torch.ones_like(want))
    error_rms = (_tile_sums(error.square()) / counts).sqrt()
    want_rms = (_tile_sums(want.square()) / counts).sqrt()
    result_rms = want.square().mean().sqrt()
    # 0 / 0 is a tile with no error; x / 0 a result whose reference is all
    # zeros, which only an all-zero result matches.
    scores = torch.where(
        error_rms == 0, 0.0, error_rms / torch.maximum(want_rms, result_rms)
    )
    band, span = divmod(int(scores.argmax()), scores.shape[1])
    score = scores[band, span].item()
    first_row, first_column = band * TILE_SIDE, span * TILE_SIDE
    last_row = min(first_row + TILE_SIDE, want.shape[0]) - 1
    last_column = min(first_column + TILE_SIDE, want.shape[1]) - 1
    tile = error[first_row : last_row + 1, first_column : last_column + 1]
    detail = (
        f"score {score:.3g} (limit {limit:g}) at "
        f"{_span('row', first_row, last_row)}, "
        f"{_span('column', first_column, last_column)}; largest error "
        f"{tile.abs().max().item():.3g}, result RMS {result_rms.item():.3g}"
    )
    return Grade(score <= limit, score, detail)


def grade(
    want: torch.Tensor,
    got: torch.Tensor,
    dtype,
    limit: float,
    scales: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
) -> Grade:
    """Grade ``got`` against its reference ``want``, a result of ``dtype``
    (a logical dtype name or a torch dtype), within ``limit``.

    Both are read in float64, viewed as ``[rows, last dim]`` (a 0-d or
    1-d result as one row).  A result of another shape fails, a NaN never
    passes and infinities must match.  A result that must be exact
    (``_must_be_exact``) passes when every element equals the reference's.
    Any other passes when its score is within ``limit``: cut into
    ``TILE_SIDE`` square tiles, edge tiles smaller, its score is the
    largest over tiles T of ``RMS_T(got - want) / max(RMS_T(want),
    RMS(want))``, the last over the whole result; when ``want`` is all
    zeros, 0 if ``got`` is too, else ``inf``.

    Args:
        want: The reference.
        got: The result.
        dtype: Its logical dtype.
        limit: The largest score that passes.
        scales: For MX codes, ``(want's scales, got's scales, block
            size)``: the codes are graded as values, each times its
            block's scale.

    Returns:
        The ``Grade``.

    Raises:
        ValueError: ``dtype`` names no dtype ``parse_dtype`` knows.
    """
    if want.shape != got.shape:
        detail = f"shape {tuple(got.shape)}, not {tuple(want.shape)}"
        return Grade(False, math.inf, detail)
    want = want.to(torch.float64)
    got = got.to(torch.float64)
    if want.numel() == 0:
        return Grade(True, 0.0, "no elements")
    if scales is not None:
        want_scales, got_scales, block_size = scales
        want = want * repeat_per_block(
            want_scales.to(torch.float64), want, block_size
        )
        got = got * repeat_per_block(
            got_scales.to(torch.float64), got, block_size
        )
    as_rows = (-1, want.shape[-1]) if want.dim() else (1, 1)
    want, got = want.reshape(as_rows), got.reshape(as_rows)
    nonfinite = _first_nonfinite(want, got)
    if nonfinite is not None:
        return Grade(False, math.inf, nonfinite)
    if _must_be_exact(dtype):
        differing = int((want != got).sum())
        detail = (
            f"{differing} of {want.numel()} elements differ (must be exact)"
        )
        return Grade(differing == 0, math.inf if differing else 0.0, detail)
    # Matched infinities are equal: zeroed, they add no error.
    finite = want.isfinite()
    want = torch.where(finite, want, 0.0)
    got = torch.where(finite, got, 0.0)
    return _tile_grade(want, got - want, limit)


def _recorded_value(node: Node):
    """The value ``node`` records: its ``value``, set by shape
    propagation, else export's ``meta["val"]``; None for neither."""
    value = getattr(node, "value", None)
    return node.meta.get("val") if value is None else value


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
        dtype = getattr(_recorded_value(node), "dtype", None)
    return dtype


@dataclass
class OutputGrading:
    """How each flat output of a graph is graded, read before it is
    compiled (``output_grading``).

    Attributes:
        dtypes: Each output's logical dtype (``_output_dtype``).
        scales: Each output that is MX codes whose scales are an output
            too -> ``(the scales' output index, block size)``.
        limit: The score the outputs may reach: ``FLOAT32_LIMIT`` when
            the graph reads and computes no value stored quantized and
            computes every value in float32 or wider, else
            ``ROUNDED_LIMIT`` (``_kernel_limit``'s rule over the graph).
    """

    dtypes: list
    scales: dict
    limit: float


def output_grading(model: GraphModule) -> OutputGrading:
    """How each flat output of ``model`` is graded."""
    output = next(iter(model.graph.find_nodes(op="output")))
    produced, _ = tree_flatten(output.args)
    produced = [node for node in produced if node is not None]
    # A node may be output at several positions (alike quantizes joined):
    # each position of its codes is graded with its scales.
    positions = {}
    for i, node in enumerate(produced):
        positions.setdefault(node, []).append(i)
    scales = {
        i: (positions[pair[0]][0], pair[1])
        for codes, pair in _mx_pairs(produced).items()
        for i in positions[codes]
    }
    dtypes = [_output_dtype(node) for node in produced]
    return OutputGrading(dtypes, scales, _graph_limit(model))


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
        values, _ = tree_flatten(_recorded_value(node))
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


def _paired_scales(index, scales, wanted, got) -> Optional[tuple]:
    """``grade``'s ``scales`` for result ``index`` of ``got`` against
    ``wanted``, two lists of results, when it is MX codes whose block
    scales are a result too (``scales``: ``{codes index: (scales index,
    block size)}``); None for any other result, or when ``got`` holds no
    tensor for the scales."""
    if index not in scales:
        return None
    position, block_size = scales[index]
    got_scales = got[position] if position < len(got) else None
    if not isinstance(got_scales, torch.Tensor):
        return None
    return wanted[position], got_scales, block_size


def grade_output(grading: OutputGrading, index: int, wanted, got) -> Grade:
    """``grade`` of output ``index`` of ``got`` against ``wanted``, a
    graph's flat outputs, as ``grading`` says, MX codes with their scales
    when those are an output too; a further result (a buffer written in
    place) as its tensor dtype; at the grading's limit.

    Raises:
        ValueError: The output's dtype is unknown.
    """
    want = wanted[index]
    known = index < len(grading.dtypes)
    dtype = grading.dtypes[index] if known else want.dtype
    if dtype is None:
        raise ValueError(
            f"output {index}: its dtype is unknown, so the numerics check "
            "cannot grade it"
        )
    paired = _paired_scales(index, grading.scales, wanted, got)
    return grade(want, got[index], dtype, grading.limit, paired)


def grade_outputs(grading: OutputGrading, wanted, got) -> List[Grade]:
    """``grade_output`` of each output both ``wanted`` and ``got`` hold.

    Raises:
        ValueError: An output's dtype is unknown.
    """
    count = min(len(wanted), len(got))
    return [grade_output(grading, i, wanted, got) for i in range(count)]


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
            compared so far, in program order.  An outlier quantize's CSR
            is one grade, at its data result's index.
        output_grades: ``(output index, Grade)`` of each output of the
            grouped graph against the graph's before grouping
            (``grade_grouped_outputs``), for information.
        group_grades: ``(kernel, members, value, Grade)`` of each value a
            kernel fusion made stands for -- the fused kernel, the ops it
            holds, the original value's name, with ``[i]`` for one result
            of a multi-output op -- against that value
            (``grade_stand_ins``).
        mx_scales: Each MX quantize's codes ``getitem`` -> ``(its scales
            getitem, block size)``, among the recorded nodes.
        block_tables: Each outlier quantize's block table, by the
            producer's layer name, as its nest filled it: where each (K
            slice, row block) block of its CSR starts.
    """

    values: Dict[Node, object]
    before_writes: Dict[Node, torch.Tensor]
    outputs: object
    grades: List[Tuple[str, int, Grade]] = field(default_factory=list)
    output_grades: List[Tuple[int, Grade]] = field(default_factory=list)
    group_grades: List[Tuple[str, tuple, str, Grade]] = field(
        default_factory=list
    )
    mx_scales: Dict[Node, Tuple[Node, int]] = field(default_factory=dict)
    block_tables: Dict[str, torch.Tensor] = field(default_factory=dict)


def _as_stored(value):
    """``value``, a node's value in a run of the graph, as memory holds it:
    each tensor contiguous in its shape.  A kernel stores its result so,
    and a group's boundary views it so, though the ops that make it in FX
    (a permute a store does, a conv in a channels-last layout) may leave it
    strided."""
    return tree_map(
        lambda v: v.contiguous() if isinstance(v, torch.Tensor) else v, value
    )


class _Recorder(Interpreter):
    """Runs a graph keeping every node's value in ``values``, as memory
    holds it (``_as_stored``); a ``cond`` also runs both its branches, each
    on copies of the operands' values as they were before it ran, keeping
    their nodes' values too, so a kernel in a branch the run did not take
    is checked as well."""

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
        result = _as_stored(super().run_node(node))
        self.values[node] = result
        for branch, inputs in branches:
            _Recorder(branch, self.values).run(*inputs)
        return result


def record_kernel_values(model: GraphModule, args) -> KernelValues:
    """Run the unbufferized ``model`` on ``args`` and keep every node's
    value (``KernelValues.values``).  The buffers and inputs the run writes
    in place are put back, also when it raises.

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
    before_writes = {}
    try:
        with torch.no_grad(), rounded_once_kernels():
            outputs = _Recorder(model, values).run(*args)
        outputs, _ = tree_flatten(outputs)
        outputs = [
            value.clone() if isinstance(value, torch.Tensor) else value
            for value in outputs
        ]
    finally:
        # Put back on every way out, a run that raised half way included:
        # the compile goes on from the state it started with.
        for node, value in buffers.items():
            if not torch.equal(value, before[node]):
                value.copy_(before[node])
                before_writes[node] = before[node]
    return KernelValues(
        values, before_writes, outputs, mx_scales=_mx_pairs(values)
    )


def grade_grouped_outputs(
    recorded: KernelValues, ungrouped, grading: OutputGrading
) -> None:
    """Append to ``recorded.output_grades`` the grade of each tensor output
    of the grouped graph against the same output of the graph before
    grouping, run on the same inputs (``grade_output``): a whole program's
    output, where later layers amplify a kernel's rounding, so it is
    information, not part of the check.

    Args:
        recorded: The grouped graph's run (``record_kernel_values``).
        ungrouped: The flat outputs of the graph before ``fuse_kernels``.
        grading: How the graph before ``fuse_kernels`` grades its outputs
            (``output_grading``).

    Raises:
        ValueError: An output's dtype is unknown.
    """
    got = recorded.outputs
    for index, want in enumerate(ungrouped[: len(got)]):
        if isinstance(want, torch.Tensor) and isinstance(
            got[index], torch.Tensor
        ):
            recorded.output_grades.append(
                (index, grade_output(grading, index, ungrouped, got))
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
    runs on the values its original ops read.  Each value is handed on as
    memory holds it (``_as_stored``).

    Args:
        module: The grouped graph, or a ``cond`` branch of it.
        unfused: The run before fusion (``record_kernel_values``).
        stands_for: ``FusionRecord.stands_for``.
        stand_ins: Receives ``(node, original, computed value)`` per
            stand-in.

    Raises:
        NotImplementedError: A stand-in for a value written in place,
            which the run before fusion no longer holds.
    """

    def __init__(self, module, unfused, stands_for, stand_ins):
        super().__init__(module, garbage_collect_values=True)
        self.unfused = unfused
        self.stands_for = stands_for
        self.stand_ins = stand_ins

    def run_node(self, node):
        return _as_stored(self._value_of(node))

    def _value_of(self, node):
        """The value ``node`` takes in the run, as FX computes it."""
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
            raise NotImplementedError(
                f"{node.name}: the check compares no fused value standing "
                f"for {original.name}, which is written in place"
            )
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


def _graph_modules(model: GraphModule) -> list:
    """``model`` and the branches of each of its ``cond``s."""
    return [model] + [
        fetch_attr(model, handle.target)
        for node in model.graph.nodes
        if node.op == "call_function" and node.target is _COND
        for handle in node.args[1:3]
    ]


def run_stand_ins(module, unfused: KernelValues, stands_for, stand_ins):
    """Run ``module``, the grouped graph or a ``cond`` branch of it, with
    every kernel on the values its original ops read before fusion
    (``_UnfusedInputs``), appending its stand-ins to ``stand_ins``."""
    run = _UnfusedInputs(module, unfused, stands_for, stand_ins)
    with torch.no_grad(), rounded_once_kernels():
        run.run(initial_env=_placeholder_values(module, unfused))


def grade_stand_ins(model: GraphModule, unfused: KernelValues, stand_ins):
    """Grade every value a kernel fusion made stands for -- a group's
    result as its readers read it, a view of a stacked linear's result, a
    copy of a producer -- computed with every kernel run on the values its
    original ops read before fusion (``run_stand_ins``), against the value
    it stands for, at its kernel's limit (``grade``).  A multi-output op's
    value is graded result by result, and an MX quantize's codes with
    their scales.

    Args:
        model: The grouped graph.
        unfused: The run of the graph before fusion, on the same inputs.
        stand_ins: ``run_stand_ins``'s, over ``model`` and its branches.

    Returns:
        ``KernelValues.group_grades``.
    """
    computed = {original: value for _, original, value in stand_ins}
    grades = []
    for node, original, value in stand_ins:
        kernel = _producing_kernel(node)
        name = node.name if kernel is None else kernel.name
        members = () if kernel is None else _members(model, kernel)
        limit = (
            ROUNDED_LIMIT
            if kernel is None
            else _kernel_limit(read_kernel(kernel))
        )
        for label, result in _stand_in_grades(
            original, value, unfused, computed, limit
        ):
            grades.append((name, members, label, result))
    return grades


def _stand_in_grades(original, value, unfused, computed, limit):
    """``(value name, Grade)`` of ``value``, computed for ``original``,
    against its value before fusion: one per result of a multi-output op,
    ``name[i]``; MX codes graded with their scales (the stand-in's own for
    a whole quantize, else the scales' stand-in among ``computed``).

    Raises:
        RuntimeError: ``value`` has another number of results than
            ``original``, or a non-tensor result that differs.
    """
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
        return [(original.name, grade(want, value, dtype, limit, paired))]
    wanted, _ = tree_flatten(want)
    got, _ = tree_flatten(value)
    if len(wanted) != len(got):
        raise RuntimeError(
            f"{len(got)} fused results stand for the {len(wanted)} of "
            f"{original.name}"
        )
    dtypes = original.meta.get("dtype")
    if not isinstance(dtypes, (list, tuple)):
        dtypes = [None] * len(wanted)
    grades = []
    for index, (want, result) in enumerate(zip(wanted, got)):
        label = f"{original.name}[{index}]"
        if not isinstance(want, torch.Tensor):
            if want != result:
                raise RuntimeError(
                    f"the fused value of {label} is {result!r}, not {want!r}"
                )
            continue
        paired = None
        found = _mx_scale_position(original, index)
        if found is not None:
            paired = (wanted[found[0]], got[found[0]], found[1])
        dtype = dtypes[index] if index < len(dtypes) else None
        if not isinstance(dtype, str):
            dtype = want.dtype
        grades.append((label, grade(want, result, dtype, limit, paired)))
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
    value ``node`` computed.  A buffer of another shape than its result (a
    result stored padded or in another order) gets no value: the check
    raises at a kernel reading it (``_operand_values``)."""
    wanted, _ = tree_flatten(recorded.values[node])
    for result, want in zip(results, wanted):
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


def _result_dtypes(kernel) -> list:
    """The logical dtype of each result of ``kernel`` (a ``KernelGraph``),
    in result order: its stored format (``KernelGraph.logical``), else its
    tensor dtype; None when neither is recorded."""
    return [
        kernel.logical.get(result) or kernel.dtypes.get(result)
        for result in kernel.results
    ]


def _kernel_limit(kernel) -> float:
    """The score ``kernel``'s results may reach: ``FLOAT32_LIMIT``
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


def _operand_values(name: str, operands, recorded: KernelValues) -> list:
    """The values the ``operands`` of kernel ``name`` held in the recorded
    run, None for one the kernel leaves out.  Activations and the buffers the
    graph writes are copies, so a nest that stores into an operand changes no
    recorded value.

    Raises:
        NotImplementedError: An operand has no recorded value (an earlier
            kernel's result stored in another size).
    """
    known = recorded.values.keys() | recorded.before_writes.keys()
    unknown = [o.name for o in operands if o is not None and o not in known]
    if unknown:
        raise NotImplementedError(
            f"kernel {name}: the check runs no nest reading a buffer "
            f"stored in another shape than its value ({', '.join(unknown)})"
        )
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
    return inputs


def _result_grades(
    node: Node, kernel, results, recorded: KernelValues, table=None
) -> List[Tuple[int, Grade]]:
    """``(result index, Grade)`` of each tensor result of kernel ``node``
    against the same one of ``results``, what its nest computed from the
    values ``node``'s operands held in the recorded run, graded as the
    result's logical dtype.  An outlier quantize's CSR is one grade, at its
    data result's index: the outlier matrix the nest's CSR and block table
    encode against the graph's (``outlier_matrix``).

    Args:
        node: The kernel.
        kernel: Its ``KernelGraph``.
        results: The flat results of its nest.
        recorded: The recorded run.
        table: The block table an outlier quantize's nest filled.

    Raises:
        RuntimeError: The nest returns no tensor for a result.
        ValueError: A result's dtype is unknown.
    """
    wanted, _ = tree_flatten(recorded.values[node])
    dtypes = _result_dtypes(kernel)
    limit = _kernel_limit(kernel)
    scales = _mx_scales(kernel)
    parts, columns = _csr_results(kernel)
    grades = []
    if parts:
        by_part = {part: index for index, part in parts.items()}
        want_csr = [wanted[by_part[part]] for part in _CSR_RESULTS]
        got_csr = [results[by_part[part]] for part in _CSR_RESULTS]
        batch = want_csr[0].shape[:-1]
        graph_table = torch.zeros(*batch, 1, 1, dtype=torch.int64)
        want_csr[2] = want_csr[2].unsqueeze(-2)
        grades.append(
            (
                by_part[0],
                grade(
                    outlier_matrix(*want_csr, graph_table, columns),
                    outlier_matrix(*got_csr, table, columns),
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
            raise RuntimeError(
                f"kernel {node.name}: its nest returns no tensor result "
                f"{index}"
            )
        dtype = dtypes[index] if index < len(dtypes) else want.dtype
        if dtype is None:
            raise ValueError(
                f"kernel {node.name} result {index}: its dtype is unknown, so "
                "the numerics check cannot grade it"
            )
        paired = _paired_scales(index, scales, wanted, results)
        grades.append((index, grade(want, got, dtype, limit, paired)))
    return grades


def kernel_grades(
    node: Node, nest: GraphModule, recorded: KernelValues
) -> None:
    """Grade ``nest``, the bufferized form of kernel ``node``: append the
    grade of each of its results, run on the values ``node``'s operands
    held in the recorded run, against ``node``'s own to
    ``recorded.grades``.

    Args:
        node: The kernel.
        nest: Its bufferized form.
        recorded: The recorded run.
    """
    operands = placeholder_operands(nest, node).values()
    inputs = _operand_values(node.name, list(operands), recorded)
    with torch.no_grad(), oracle_disabled(), rounded_once_kernels():
        results, _ = tree_flatten(Interpreter(nest).run(*inputs))
    grades = _result_grades(node, read_kernel(node), results, recorded)
    recorded.grades.extend((node.name, index, value) for index, value in grades)


@dataclass
class _GroupedKernel:
    """A kernel of the grouped graph as ``NumericsCheck.nests`` reads it.

    Attributes:
        node: Its node.
        graph: Its ``KernelGraph``.
        operands: The nodes it reads, each once (``kernel_inputs``).
        picks: By result index, the ``getitem`` that picks the result.
    """

    node: Node
    graph: object
    operands: List[Node]
    picks: Dict[int, Node]


def _grouped_kernels(model: GraphModule) -> Dict[str, _GroupedKernel]:
    """The kernels of grouped ``model`` by layer name, in program order."""
    return {
        layer: _GroupedKernel(
            node,
            read_kernel(node),
            list(dict.fromkeys(kernel_inputs(node))),
            {
                user.args[1]: user
                for user in node.users
                if user.target is operator.getitem
            },
        )
        for _, node, layer in graph_sites(model)
        if "tile_result" in node.meta
    }


class NumericsCheck:
    """The ``--debug`` numerics check of one compile, run step by step
    beside it: the graph before fusion is run on real inputs, every value
    fusion made is graded against the value it stands for
    (``grade_stand_ins``), the grouped graph is run, and each kernel's
    nest is graded as it is built (``kernel_grades``).  A result beyond its
    limit is a finding; any error in a step raises, failing the compile.

    Args:
        args: The graph's flat inputs, real tensors.

    Attributes:
        values: What the check found (``KernelValues``).
    """

    def __init__(self, args):
        self.args = args
        self.values = KernelValues({}, {}, None)
        self._unfused = None
        self._outputs_before = None
        self._grading = None
        self._kernels = {}

    def before_fusion(self, model: GraphModule) -> None:
        """Run ``model`` before ``fuse_kernels``, its constants installed,
        and read how its outputs are graded (``output_grading``)."""
        self._unfused = record_kernel_values(model, self.args)
        self._grading = output_grading(model)

    def after_fusion(self, model: GraphModule, stands_for) -> None:
        """Grade every value fusion made in grouped ``model`` against the
        value it stands for (``FusionRecord.stands_for``), its constants
        installed; the run before fusion is then dropped."""
        unfused, self._unfused = self._unfused, None
        self._outputs_before = unfused.outputs
        stand_ins = []
        for module in _graph_modules(model):
            run_stand_ins(module, unfused, stands_for, stand_ins)
        self.values.group_grades = grade_stand_ins(model, unfused, stand_ins)

    def after_tiling(self, model: GraphModule) -> None:
        """Run grouped and tiled ``model``, before ``bufferize_graph``, and
        grade its outputs against the graph's before fusion, for
        information (``grade_grouped_outputs``)."""
        recorded = record_kernel_values(model, self.args)
        grade_grouped_outputs(recorded, self._outputs_before, self._grading)
        recorded.group_grades = self.values.group_grades
        self.values = recorded
        self._kernels = _grouped_kernels(model)

    def nests(self, compiled) -> None:
        """Grade every kernel of ``compiled``, a backend's compiled program,
        run alone on the values its operands held in the grouped run
        (``_result_grades``).

        Args:
            compiled: Runs a kernel by its layer name: ``run(inputs,
                kernel)``.  Behind a kernel's operands it takes the block
                tables of the producers ``tables(kernel)`` names; an outlier
                quantize gives its own behind its results.

        Raises:
            RuntimeError: ``compiled`` has a kernel the grouped graph lacks.
        """
        if unknown := compiled.kernels - self._kernels.keys():
            raise RuntimeError(
                f"the check knows no kernel {', '.join(sorted(unknown))}"
            )
        for layer, kernel in self._kernels.items():
            if layer not in compiled.kernels:
                continue
            with tallied("debug: kernel check", kernel.node.name):
                self._grade_nest(compiled, layer, kernel)

    def _grade_nest(self, compiled, layer, kernel) -> None:
        recorded, name = self.values, kernel.node.name
        inputs = _operand_values(name, kernel.operands, recorded)
        inputs += [recorded.block_tables[p] for p in compiled.tables(layer)]
        with torch.no_grad(), rounded_once_kernels():
            results = compiled.run(inputs, layer)
        table = None
        if len(results) > len(kernel.graph.results):
            table = recorded.block_tables[layer] = results.pop()
        grades = _result_grades(
            kernel.node, kernel.graph, results, recorded, table
        )
        recorded.grades.extend((name, index, grade) for index, grade in grades)
        # A later kernel reads this one's own CSR.
        parts, _ = _csr_results(kernel.graph)
        for index in parts.keys() & kernel.picks.keys():
            recorded.values[kernel.picks[index]] = results[index]

    def kernel(self, node: Node, nest: GraphModule) -> None:
        """``kernel_grades`` of kernel ``node``'s nest."""
        kernel_grades(node, nest, self.values)

    def kernel_results(self, node: Node, results) -> None:
        """``name_results`` of kernel ``node``'s spliced ``results``."""
        name_results(self.values, node, results)

    def release(self) -> None:
        """Drop the node values, which bufferization has made stale: the
        grades and the outputs are kept."""
        self._kernels.clear()
        self.values.values.clear()
        self.values.before_writes.clear()


# How a finding is printed.
BEYOND_LIMIT = "BEYOND LIMIT"


@dataclass
class Finding:
    """A result beyond its limit, which the check reports.

    Attributes:
        what: The kernel result or fused value.
        detail: Its grade (``Grade.detail``).
    """

    what: str
    detail: str


def findings(values: KernelValues) -> List[Finding]:
    """What the check found on one program: each kernel result and fused
    value beyond its limit.  The grouped graph's outputs are information,
    never a finding."""
    found = [
        Finding(f"kernel {kernel} result {index}", result.detail)
        for kernel, index, result in values.grades
        if not result.passed
    ]
    found += [
        Finding(
            f"fused kernel {kernel} ({' + '.join(members)}) value {value}",
            result.detail,
        )
        for kernel, members, value, result in values.group_grades
        if not result.passed
    ]
    return found
