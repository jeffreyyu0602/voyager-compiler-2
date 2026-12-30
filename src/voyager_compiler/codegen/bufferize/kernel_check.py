"""Run each built kernel on the values its reference reads.

A program's output mixes every kernel's rounding with what the kernels
after it make of that rounding: a requantization to few bits turns a
difference of one bfloat16 rounding into flipped codes.  Grading a kernel
alone separates the two: the unbufferized graph is run once on real inputs
(``record_kernel_values``, both branches of a ``cond`` too), each kernel's
nest is then run on the values its operands held in that run, and its
results are compared with the ones the unbufferized kernel computed from
them (``KernelCheck.grade``, ``ir/kernel_check.py``).  A result is scored by its worst ``TILE_SIDE`` square tile,
the tile's RMS error over its RMS value or the whole result's, whichever
is larger (``grade``): rounding stays near the format's precision, a
misplaced or missing tile, row or scale does not.  An outlier quantize's
CSR is stored in another layout by its kernel (the packed blocks of
``sparse.rs``), so its data, indices and row pointers are graded together
as the outlier matrix each side encodes (``outlier_matrix``), exactly; the
kernel's own CSR buffers, with its block table, are what a sparse GEMM
reading them runs on.  A result beyond its limit is a finding (``findings``),
printed, and any other error raises.
"""

import itertools
import math
import operator
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.fx import GraphModule, Interpreter, Node
from torch.utils._pytree import tree_flatten, tree_map

from voyager_compiler.codegen.bufferize.rounded_once import (
    UnsummedGemm,
    rounded_once_kernels,
)
from voyager_compiler.ops import repeat_per_block
from voyager_compiler.quantization import IntegerDtype, parse_dtype
from voyager_compiler.shape_prop import (
    buffers_written_by,
    fetch_attr,
    viewed_root,
    written_buffers,
)

_COND = torch.ops.higher_order.cond
# Ops that add a step to a state.
_STEPS = (torch.ops.aten.add.Tensor, torch.ops.aten.sub.Tensor)
# The score (``grade``) a result may reach: ``FLOAT32_LIMIT`` for a kernel
# that computes only in float32 or wider, ``ROUNDED_LIMIT`` for one that
# rounds to bfloat16, float16 or a quantized format.  A wrong tile, row,
# column or scale scores about 1.
ROUNDED_LIMIT = 0.2
FLOAT32_LIMIT = 1e-3
# The score from which an output of a whole program is a finding too.  Rounding
# adds up over a program, but an error as large as the values is a fault until
# it is shown to be rounding.
FAR_OFF = 1.0
# The side of the square tiles a result is scored on.
TILE_SIDE = 16
# How many elements of a result are read at once: few enough that they stay in
# the CPU's cache, and whole tiles.
BLOCK_ELEMENTS = 1 << 17
# The widest integer whose values are rounded codes, scored as values; a
# wider integer (an accumulator, an index) must be exact.
CODE_BITS = 16
# The dtype an outlier CSR is graded as, the matrix it encodes, which must
# be exact.
OUTLIER_MATRIX = "outlier matrix"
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


class _Rows:
    """A result as ``[rows, last dim]``, a 0-d or 1-d one as one row, whose
    parts are read in float64.

    Args:
        values: The result.
        scales: Of codes, the scale of each block, by which they are
            multiplied; None for values.
        block_size: The elements of a block.
    """

    def __init__(self, values, scales=None, block_size=None):
        as_rows = (-1, values.shape[-1]) if values.dim() else (1, 1)
        self.shape = values.reshape(as_rows).shape
        self._values = values.reshape(as_rows)
        self._scales = None
        if scales is not None:
            repeated = repeat_per_block(scales, values, block_size)
            self._scales = repeated.reshape(as_rows)

    def read(self, rows=slice(None), columns=slice(None)):
        """These rows and columns, which may be the result's own memory."""
        values = self._values[rows, columns].to(torch.float64)
        if self._scales is None:
            return values
        return values * self._scales[rows, columns].to(torch.float64)


def _tiles(size: int) -> int:
    """How many tiles ``size`` rows or columns lie in."""
    return -(-size // TILE_SIDE)


def _tile_sums(values: torch.Tensor) -> torch.Tensor:
    """The sum of ``values``, ``[rows, columns]``, over each ``TILE_SIDE``
    square tile, ``[row tiles, column tiles]``; edge tiles are smaller."""
    rows, columns = values.shape
    if rows % TILE_SIDE or columns % TILE_SIDE:
        edges = (0, -columns % TILE_SIDE, 0, -rows % TILE_SIDE)
        values = torch.nn.functional.pad(values, edges)
    shape = (_tiles(rows), TILE_SIDE, _tiles(columns), TILE_SIDE)
    return values.reshape(shape).sum(3).sum(1)


def _squares(want: _Rows, got: _Rows) -> Tuple[torch.Tensor, torch.Tensor]:
    """The sums of the squares of ``want``, and of ``got - want``, over each
    tile (``_tile_sums``).  Both are read block by block: arrays as large as a
    result cost more time than the sums."""
    rows, columns = want.shape
    width = min(columns, BLOCK_ELEMENTS)
    height = max(TILE_SIDE, BLOCK_ELEMENTS // width // TILE_SIDE * TILE_SIDE)
    bands = []
    for top in range(0, rows, height):
        spans = []
        for left in range(0, columns, width):
            part = slice(top, top + height), slice(left, left + width)
            wanted = want.read(*part)
            error = got.read(*part) - wanted
            spans.append([_tile_sums(v.square()) for v in (wanted, error)])
        bands.append([torch.cat(sums, dim=1) for sums in zip(*spans)])
    return tuple(torch.cat(sums) for sums in zip(*bands))


def _tile_sizes(size: int) -> torch.Tensor:
    """How many of ``size`` rows or columns each tile has."""
    sizes = torch.full((_tiles(size),), TILE_SIDE, dtype=torch.float64)
    sizes[-1] = size - TILE_SIDE * (len(sizes) - 1)
    return sizes


def _span(name: str, first: int, last: int) -> str:
    """``name first`` for one index, else ``names first-last``."""
    return f"{name} {first}" if first == last else f"{name}s {first}-{last}"


def _tile_grade(want: _Rows, got: _Rows, squares, limit) -> Grade:
    """``grade`` of ``got`` against ``want``, both finite, from the
    ``_squares`` of the two."""
    rows, columns = want.shape
    counts = _tile_sizes(rows).unsqueeze(1) * _tile_sizes(columns)
    want_rms, error_rms = ((sums / counts).sqrt() for sums in squares)
    result_rms = (squares[0].sum() / (rows * columns)).sqrt()
    # 0 / 0 is a tile with no error; x / 0 a result whose reference is all
    # zeros, which only an all-zero result matches.
    scores = torch.where(
        error_rms == 0, 0.0, error_rms / torch.maximum(want_rms, result_rms)
    )
    band, span = divmod(int(scores.argmax()), scores.shape[1])
    score = scores[band, span].item()
    first_row, first_column = band * TILE_SIDE, span * TILE_SIDE
    last_row = min(first_row + TILE_SIDE, rows) - 1
    last_column = min(first_column + TILE_SIDE, columns) - 1
    tile = slice(first_row, last_row + 1), slice(first_column, last_column + 1)
    largest = (got.read(*tile) - want.read(*tile)).abs().max().item()
    detail = (
        f"score {score:.3g} (limit {limit:g}) at "
        f"{_span('row', first_row, last_row)}, "
        f"{_span('column', first_column, last_column)}; largest error "
        f"{largest:.3g}, result RMS {result_rms.item():.3g}"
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
    if want.numel() == 0:
        return Grade(True, 0.0, "no elements")
    if scales is None:
        want, got = _Rows(want), _Rows(got)
    else:
        want_scales, got_scales, block_size = scales
        want = _Rows(want, want_scales, block_size)
        got = _Rows(got, got_scales, block_size)
    if not _must_be_exact(dtype):
        squares = _squares(want, got)
        if all(sums.isfinite().all() for sums in squares):
            return _tile_grade(want, got, squares, limit)
    wanted, given = want.read(), got.read()
    nonfinite = _first_nonfinite(wanted, given)
    if nonfinite is not None:
        return Grade(False, math.inf, nonfinite)
    if _must_be_exact(dtype):
        differing = int((wanted != given).sum())
        detail = (
            f"{differing} of {wanted.numel()} elements differ (must be exact)"
        )
        return Grade(differing == 0, math.inf if differing else 0.0, detail)
    # Matched infinities are equal: zeroed, they add no error.
    finite = wanted.isfinite()
    want, got = (_Rows(v.where(finite, 0.0)) for v in (wanted, given))
    return _tile_grade(want, got, _squares(want, got), limit)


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
        states: Each output that is graded by what the program changes in a
            state -> that buffer's target (``_changed_state``).
        written: The buffers that the program writes, by target, and whether it
            only adds a step to each (``grade_state``).
        starts: What the buffers of ``states`` hold before the reference run, by
            output, and those of ``written``, by target (``note_starts``).
    """

    dtypes: list
    scales: dict
    limit: float
    states: Dict[int, str] = field(default_factory=dict)
    written: Dict[str, bool] = field(default_factory=dict)
    starts: Dict[Union[int, str], torch.Tensor] = field(default_factory=dict)

    def note_starts(self, model: GraphModule) -> None:
        """Keep what each of ``states`` and ``written`` holds now in ``model``,
        the graph that ``output_grading`` read."""
        keys = {**self.states, **{target: target for target in self.written}}
        held = {
            target: fetch_attr(model, target).clone()
            for target in {*keys.values()}
        }
        self.starts = {key: held[target] for key, target in keys.items()}


def output_grading(model: GraphModule, written=()) -> OutputGrading:
    """How each flat output of ``model`` is graded, and each of the buffers
    ``written``, by target, once the program has run."""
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
    states = {
        i: target
        for i, node in enumerate(produced)
        if i not in scales
        and (target := _changed_state(model, node)) is not None
    }
    writes = {target: [] for target in written}
    for node in model.graph.nodes:
        for target in {*buffers_written_by(node)} & writes.keys():
            writes[target].append(
                node.target is torch.ops.aten.copy_.default
                and _changed_state(model, node) == target
            )
    are_steps = {target: all(steps) for target, steps in writes.items()}
    return OutputGrading(dtypes, scales, _graph_limit(model), states, are_steps)


def _changed_state(model: GraphModule, node: Node) -> Optional[str]:
    """The buffer that output ``node`` gives back with a step added, as a
    sampler its latents, or with a part written, as a decode its cache.
    None for any other output, also for a state that is made anew: the new
    contents may equal the old ones, so what changed tells nothing."""
    targets = buffers_written_by(node)
    if len(targets) != 1:
        return None
    (target,) = targets
    if fetch_attr(model, target).shape != _recorded_value(node).shape:
        return None
    if node.target is not torch.ops.aten.copy_.default:
        return target
    value = viewed_root(node.args[1])
    if value.target not in _STEPS:
        return None
    moved = [viewed_root(operand) for operand in value.all_input_nodes]
    is_moved = any((n.op, n.target) == ("get_attr", target) for n in moved)
    return target if is_moved else None


def _graph_limit(model: GraphModule) -> float:
    """``rounding_limit`` of every node of ``model``."""
    return rounding_limit(model.graph.nodes)


def rounding_limit(nodes) -> float:
    """The score that what ``nodes`` compute may reach: a stored (quantized)
    dtype anywhere, or a computed float narrower than 32 bits, gives
    ``ROUNDED_LIMIT``, else ``FLOAT32_LIMIT``."""
    for node in nodes:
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
    place) as its tensor dtype; at the grading's limit.  An output that is a
    state (``OutputGrading.starts``) is graded by what changed in it, so that
    a small step on large contents counts in full, and what the reference
    leaves alone has to stay.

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
    if index in grading.starts and got[index].shape == want.shape:
        return _grade_change(grading, index, want, got[index], dtype)
    paired = _paired_scales(index, grading.scales, wanted, got)
    return grade(want, got[index], dtype, grading.limit, paired)


def grade_state(grading: OutputGrading, target: str, want, got) -> Grade:
    """``grade`` of what a program leaves in the buffer ``target`` against
    ``want``, both as the model has the buffer.  If the program only adds steps
    to it, the change counts; else the contents of the elements that either run
    changed, so that a small part is not lost among the others."""
    start = grading.starts[target]
    if want.shape != got.shape:
        return grade(want, got, want.dtype, grading.limit)
    if grading.written[target]:
        return _grade_change(grading, target, want, got, want.dtype)
    is_same = (want == start) & (got == start)
    contents = (value.masked_fill(is_same, 0) for value in (want, got))
    return grade(*contents, want.dtype, grading.limit)


def _grade_change(grading: OutputGrading, key, want, got, dtype) -> Grade:
    """``grade`` of what a program changes in the state that ``grading`` has
    under ``key``."""
    changes = (_change(grading.starts[key], value) for value in (want, got))
    result = grade(*changes, dtype, grading.limit)
    return replace(result, detail=f"{result.detail} of the change in its state")


def _change(start: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """``value - start`` in float64, 0 where they are equal, infinities
    too."""
    start, value = start.to(torch.float64), value.to(torch.float64)
    return torch.where(value == start, 0.0, value - start)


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
        after_writes: Each of these buffers and inputs with a copy of what
            the run left in it (``leave_writes``).
        outputs: The graph's outputs.
        grades: ``(kernel, result index, Grade)`` of every kernel result
            compared so far, in program order.  An outlier quantize's CSR
            is one grade, at its data result's index.
        unchecked: ``(kernel, why)`` of each kernel that has no grade.
        overflows: ``(node, detail)`` of each sum that the build's integer
            accumulation dtype cannot hold (``sums_too_large``).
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
    after_writes: List[Tuple[torch.Tensor, torch.Tensor]]
    outputs: object
    grades: List[Tuple[str, int, Grade]] = field(default_factory=list)
    unchecked: List[Tuple[str, str]] = field(default_factory=list)
    overflows: List[Tuple[str, str]] = field(default_factory=list)
    output_grades: List[Tuple[int, Grade]] = field(default_factory=list)
    group_grades: List[Tuple[str, tuple, str, Grade]] = field(
        default_factory=list
    )
    mx_scales: Dict[Node, Tuple[Node, int]] = field(default_factory=dict)
    block_tables: Dict[str, torch.Tensor] = field(default_factory=dict)

    def leave_writes(self) -> None:
        """Have the buffers and inputs hold what the run left in them, as if
        nobody had put them back; the copies are dropped."""
        for buffer, contents in self.after_writes:
            buffer.copy_(contents)
        self.after_writes.clear()


def _as_stored(value):
    """``value``, a node's value in a run of the graph, as memory holds it:
    each tensor contiguous in its shape.  A kernel stores its result so,
    and a group's boundary views it so, though the ops that make it in FX
    (a permute a store does, a conv in a channels-last layout) may leave it
    strided.  The products of a GEMM are none, whose sum is computed with
    them (``UnsummedGemm``)."""

    def stored(v):
        if isinstance(v, UnsummedGemm) or not isinstance(v, torch.Tensor):
            return v
        return v.contiguous()

    return tree_map(stored, value)


class _Recorder(Interpreter):
    """Runs a graph keeping every node's value in ``values``, as memory
    holds it (``_as_stored``); a ``cond`` also runs both its branches, each
    on copies of the operands' values as they were before it ran, keeping
    their nodes' values too, so a kernel in a branch the run did not take
    is checked as well.

    Args:
        module: The graph.
        values: Gets the values.
        states: The tensors that the graph may write into.  It is given these
            themselves, and views of them, in whatever order they lie: a write
            into a contiguous copy would be lost.
    """

    def __init__(self, module: GraphModule, values, states):
        super().__init__(module, garbage_collect_values=False)
        self.values = values
        self._memory = {state.untyped_storage().data_ptr() for state in states}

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
        result = tree_map(
            lambda v: v if self._is_state(v) else _as_stored(v),
            super().run_node(node),
        )
        self.values[node] = _as_stored(result)
        for branch, inputs in branches:
            states = [v for v in inputs if isinstance(v, torch.Tensor)]
            _Recorder(branch, self.values, states).run(*inputs)
        return result

    def _is_state(self, value) -> bool:
        """Whether ``value`` lies in the memory of a state."""
        has_memory = isinstance(value, torch.Tensor)
        if not has_memory or isinstance(value, UnsummedGemm):
            return False
        return value.untyped_storage().data_ptr() in self._memory


def record_kernel_values(model: GraphModule, args) -> KernelValues:
    """Run the unbufferized ``model`` on ``args`` and keep every node's
    value (``KernelValues.values``).  The buffers and inputs the run writes
    in place are put back, also when it raises.

    Args:
        model: The graph, its deferred constants installed.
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
    before_writes, after_writes = {}, []
    try:
        with torch.no_grad(), rounded_once_kernels():
            outputs = _Recorder(model, values, buffers.values()).run(*args)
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
                after_writes.append((value, value.clone()))
                value.copy_(before[node])
                before_writes[node] = before[node]
    return KernelValues(
        values,
        before_writes,
        after_writes,
        outputs,
        mx_scales=_mx_pairs(values),
    )


def sums_too_large(values) -> List[Tuple[str, str]]:
    """Of ``values``, by node, the sums in an integer accumulation dtype that
    has no such number: the hardware wraps around, and here the sum stays
    whole.  Gives each node's name and by how much; not a view of one."""
    found = {}
    for node, value in values.items():
        stored = node.meta.get("dtype")
        dtype = parse_dtype(stored) if isinstance(stored, str) else None
        is_sum = isinstance(dtype, IntegerDtype) and dtype.bits > CODE_BITS
        if not is_sum or not isinstance(value, torch.Tensor):
            continue
        most, largest = 2 ** (dtype.bits - 1) - 1, value.abs().max().item()
        if largest > most:
            why = f"{largest:,.0f} does not fit {stored} (up to {most:,})"
            found[node] = (node.name, why)
    return [
        what
        for node, what in found.items()
        if not any(source in found for source in node.all_input_nodes)
    ]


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


# How a finding is printed.
BEYOND_LIMIT = "BEYOND LIMIT"


@dataclass
class Finding:
    """A result beyond its limit, or a kernel that has no grade, which the
    check reports.

    Attributes:
        what: The kernel, its result, or the fused value.
        detail: Its grade (``Grade.detail``), or why it has none.
    """

    what: str
    detail: str


def findings(values: KernelValues) -> List[Finding]:
    """What the check found on one program: each kernel that it could not
    check, and each kernel result and fused value beyond its limit.  The
    grouped graph's outputs are information, never a finding."""
    found = [
        Finding(f"kernel {kernel}", f"not checked: {why}")
        for kernel, why in values.unchecked
    ]
    found += [Finding(f"sum {node}", why) for node, why in values.overflows]
    found += [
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
