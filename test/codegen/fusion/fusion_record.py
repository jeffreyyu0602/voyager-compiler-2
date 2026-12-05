"""Readers of what a compile decided, and the checks every pattern and
model test applies to it, with the cost check off.

The pattern tests check fusion with the cost check off: a merge is decided
by legality and DRAM bytes, never latency, so

- every candidate pair -- each producer -> consumer pair and each pair of
  readers of one value -- is fused, or refused for legality (fit,
  membership, cycle, iteration space, legal passes) or for moving more
  DRAM merged than apart, never for cost (``untried_pairs``,
  ``cost_refusals``);
- each kernel moves the DRAM bytes its grouping and tiling imply: the
  buffers it loads are the inputs the graph gives it, each reloaded only
  as its tile grid revisits it, and it writes each result once; the bytes
  are computed here from the tensor sizes of the graph fusion received
  and the kernel's tiling (``dram_failures``);
- the compiled graph computes what the uncompiled one does
  (``numerics_failures``).
"""

import itertools
import math
import re
from collections import Counter

import torch

from voyager_compiler.codegen.bufferize import kernel_check

from fusion_common import grouping

# Every compute op of the graph in one kernel.
ALL = "all"
# The matrix-class op and every compute op downstream of it in one kernel.
TAIL = "tail"

MATRIX_OPS = {
    "linear",
    "matmul",
    "conv2d",
    "linear_mx",
    "matmul_mx",
    "conv2d_mx",
}
ATTENTION_OPS = {
    "scaled_dot_product_attention",
    "sdpa_mx",
    "sdpa_kmajor",
    "flash_attention",
}
# Ops that rename or view elements and compute nothing, which a pair is
# read through (``kernel_fusion._CONNECTOR_TARGETS``, ``node_info.is_nop``).
# A ``select`` is one only when its dim has size 1, a ``clone`` only to the
# contiguous format (``is_layout``).  A pad, an im2col or an unfold makes a
# new tensor: it is no layout op.
LAYOUT_OPS = {
    "view",
    "_unsafe_view",
    "reshape",
    "permute",
    "transpose",
    "t",
    "expand",
    "unsqueeze",
    "squeeze",
    "slice",
    "as_strided",
    "alias",
    "lift_fresh_copy",
    "flatten",
}
# Ops that make a new tensor on the host, outside every kernel: a pad, an
# im2col, an unfold, and a ``select`` or ``clone`` that is no layout op.
HOST_DATA_OPS = {"constant_pad_nd", "im2col", "unfold", "select", "clone"}
# Fusion copies only pointwise producers into their readers (R2.3), never
# a matrix-class op: a fusion-made op of these kinds is a stack, no copy.
NEVER_COPIED = {"linear", "matmul", "conv2d", "linear_mx", "matmul_mx"}
# The check name of a refusal made for speed; with the cost check off it
# must never appear.
COST_CHECK = "cost"


def op_kind(run, name):
    """The short op name of graph node ``name``; ``None`` for a node fusion
    created (a copy of a producer, a stacked linear)."""
    node = run.graph.nodes.get(name)
    return None if node is None else node.op


def copies_of(run, name, kernel):
    """The ops of ``kernel`` that are copies fusion made of graph op
    ``name`` (``run.copied_from``), which is never a matrix-class one."""
    if op_kind(run, name) in NEVER_COPIED:
        return []
    return [op for op in kernel["ops"] if run.copied_from.get(op) == name]


def kernel_of(run, op):
    """The ``kernels.json`` kernel holding graph op ``op``; ``None`` when
    no kernel holds it (a CPU op, a host view, a copied producer)."""
    for kernel in run.kernels:
        if op in kernel["ops"]:
            return kernel
    return None


def upstream_matrix_op(run, name):
    """The nearest matrix-class op whose result reaches graph node
    ``name``, walking up through the ops between; ``None`` if none does."""
    frontier, seen = [name], {name}
    while frontier:
        node = run.graph.nodes[frontier.pop(0)]
        for operand in node.inputs:
            if operand in seen or run.graph.nodes[operand].is_input:
                continue
            if op_kind(run, operand) in MATRIX_OPS:
                return operand
            seen.add(operand)
            frontier.append(operand)
    return None


def one_kernel(run, ops):
    """The one kernel holding every op of ``ops``; ``None`` when they are
    split over several kernels or one is in none."""
    kernel = kernel_of(run, ops[0])
    if kernel is None or any(kernel_of(run, op) is not kernel for op in ops):
        return None
    return kernel


def refusals(run, check=None, phrase=""):
    """The record's refused merges -- ``(section, first, second, check,
    detail)`` -- whose check is ``check`` (any when ``None``) and whose
    detail names ``phrase``; ``section`` is ``rejected`` or
    ``not_built``."""
    found = []
    for section in ("rejected", "not_built"):
        for first, second, entry_check, detail in getattr(run.record, section):
            if check is not None and entry_check != check:
                continue
            if phrase in detail:
                found.append((section, first, second, entry_check, detail))
    return found


def refused_between(run, first, second):
    """The record's refusals of a merge with ``first`` on one side and
    ``second`` on the other, each side part of the final kernel of the op
    it holds: a refusal between sides that later grouped otherwise does
    not say why the two final kernels stayed apart."""
    found = []
    for entry in refusals(run):
        for one, other in ((entry[1], entry[2]), (entry[2], entry[1])):
            if first not in one or second not in other:
                continue
            first_kernel = kernel_of(run, first)
            second_kernel = kernel_of(run, second)
            if (
                first_kernel is not None
                and second_kernel is not None
                and set(one) <= set(first_kernel["ops"])
                and set(other) <= set(second_kernel["ops"])
            ):
                found.append(entry)
    return found


def is_layout(run, name):
    """Whether node ``name`` is a layout op (``LAYOUT_OPS``, a ``select``
    of a size-1 dim or a ``clone`` to the contiguous format): it computes
    nothing."""
    node = run.graph.nodes.get(name)
    if node is None or node.is_input:
        return False
    if node.op == "select":
        dim = node.scalars[0]
        return run.graph.nodes[node.inputs[0]].shape[dim] == 1
    if node.op == "clone":
        return torch.contiguous_format in node.scalars
    return node.op in LAYOUT_OPS


def compute_ops(run):
    """The graph's ops a kernel may hold: everything but inputs, layout
    ops, ``getitem``, cats (a cat moves to the results), the host's data
    ops (``HOST_DATA_OPS``) and the ops the record sends to the CPU."""
    on_cpu = {name for name, _ in run.record.on_cpu}
    return [
        name
        for name, node in run.graph.nodes.items()
        if not node.is_input
        and node.op not in ("getitem", "cat", *HOST_DATA_OPS)
        and name not in on_cpu
        and not is_layout(run, name)
    ]


def tail_ops(run):
    """The graph's matrix-class op and the compute ops reading it, directly
    or through other ops."""
    computing = set(compute_ops(run))
    anchors = [n for n in computing if op_kind(run, n) in MATRIX_OPS]
    found, frontier = list(anchors), list(anchors)
    while frontier:
        for reader in run.graph.readers(frontier.pop()):
            if reader not in found:
                found.append(reader)
                frontier.append(reader)
    return [n for n in found if n in computing]


def _through_connectors(run, name, kernel_ops):
    """The kernel ops reading ``name``, looking through layout ops and
    cats."""
    found = []
    for reader in run.graph.readers(name):
        if reader in kernel_ops:
            found.append(reader)
        elif is_layout(run, reader) or op_kind(run, reader) == "cat":
            found += _through_connectors(run, reader, kernel_ops)
    return found


def candidate_pairs(run):
    """Every merge the record must show, as ``(first, second, why)``:
    each producer -> consumer pair of kernel ops and each pair of kernel
    ops reading one value, looking through view, reshape, slice, cat and
    expand (fusion README "Candidates").  A flash attention joins nothing
    (R7.1) and forms no pair."""
    placed = {
        op
        for kernel in run.kernels
        for op in kernel["ops"]
        if op_kind(run, op) not in ATTENTION_OPS
    }
    pairs = set()
    for name in run.graph.nodes:
        readers = sorted(set(_through_connectors(run, name, placed)))
        if name in placed:
            pairs |= {(name, r, "producer and reader") for r in readers}
        pairs |= {
            (a, b, f"both read {name}")
            for a, b in itertools.combinations(readers, 2)
        }
    return sorted(pairs)


def untried_pairs(run):
    """The candidate pairs neither fused into one kernel nor refused with a
    named reason."""
    missing = []
    for first, second, why in candidate_pairs(run):
        if kernel_of(run, first) is kernel_of(run, second):
            continue
        if not refused_between(run, first, second):
            missing.append(f"{first} + {second} ({why})")
    return missing


def cost_refusals(run):
    """The refusals made for speed. With the cost check off there must be
    none: each one is a legal merge left unmade."""
    return [
        f"{entry[1]} + {entry[2]}: {entry[4]}"
        for entry in refusals(run, check=COST_CHECK)
    ]


def numerics_failures(run):
    """The results the compiled graph computes otherwise than the
    uncompiled one, graded by the ``--debug`` check's rule
    (``kernel_check.grade_outputs``): each output as its logical dtype, MX
    codes with their scales, at the limit of what the graph computes
    in."""
    grades = kernel_check.grade_outputs(run.grading, run.reference, run.values)
    return [
        f"result {index}: {result.detail}"
        for index, result in enumerate(grades)
        if not result.passed
    ]


# ---------------------------------------------------------------------------
# DRAM bytes from the tensor sizes
# ---------------------------------------------------------------------------


def element_bits(dtype):
    """How many bits does one stored element of ``dtype`` take?

    Args:
        dtype: A torch dtype, or the stored-dtype string the quantizer
            records (``int4``, ``fp8_e4m3``, ``lut4_to_int6``, a 4-bit
            index).

    Raises:
        ValueError: ``dtype`` names no width.
    """
    name = str(dtype).removeprefix("torch.")
    fixed = {
        "bfloat16": 16,
        "float16": 16,
        "float32": 32,
        "float64": 64,
        "bool": 1,
        "int64": 64,
        "int32": 32,
        "int16": 16,
        "int8": 8,
        "uint8": 8,
    }
    if name in fixed:
        return fixed[name]
    for pattern in (
        r"^lut(\d+)",
        r"^u?int(\d+)$",
        r"^fp(\d+)_",
        r"^posit(\d+)_",
    ):
        match = re.match(pattern, name)
        if match:
            return int(match.group(1))
    if name.startswith("float8_"):
        return 8
    raise ValueError(f"no element width for dtype {name}")


def _bytes(node, elements=None):
    """The DRAM bytes of ``elements`` stored elements of graph node
    ``node``'s dtype; all of its value when ``elements`` is ``None``."""
    if elements is None:
        elements = math.prod(node.shape)
    return math.ceil(elements * element_bits(node.stored_dtype) / 8)


def _computed_inside(run, node, members):
    """Whether graph node ``node``'s value is made inside a kernel of
    ``members``: a member, a ``getitem`` of one, or a cat whose every
    piece is (a cat moves to the results it joins)."""
    if node.name in members:
        return True
    if node.op == "getitem":
        return node.inputs[0] in members
    if node.op == "cat":
        return all(
            _computed_inside(run, run.graph.nodes[piece], members)
            for piece in node.inputs
        )
    return False


def _read_sources(run, name, members):
    """What a kernel loads for operand ``name``: ``(smallest view, source
    value)`` per value in memory it reaches, walking up layout ops and
    cats (a slice reads only its part, a broadcast reads its source).  A
    value made inside the kernel or a one-element immediate is no load."""
    chain = [run.graph.nodes[name]]
    while is_layout(run, chain[-1].name):
        if _computed_inside(run, chain[-1], members):
            break
        chain.append(run.graph.nodes[chain[-1].inputs[0]])
    source = chain[-1]
    if _computed_inside(run, source, members):
        return []
    if source.op == "cat":
        return [
            found
            for piece in source.inputs
            for found in _read_sources(run, piece, members)
        ]
    sized = [n for n in chain if n.shape is not None]
    if not sized or math.prod(sized[-1].shape) <= 1:
        return []
    smallest = min(sized, key=lambda n: math.prod(n.shape))
    return [(smallest, source)]


def _kernel_computing(run, op):
    """The kernel computing graph op ``op``'s value: the one holding it,
    or, for an op fusion replaced outside every kernel (a stacked linear's
    part), the one holding its replacement (``run.replaced_in``); ``None``
    when neither (a CPU op, a host view, a copied producer)."""
    kernel = kernel_of(run, op)
    if kernel is None and op in run.replaced_in:
        name = run.replaced_in[op]
        kernel = next(k for k in run.kernels if k["name"] == name)
    return kernel


def _holds_a_copy(run, names, kernel):
    """Whether ``kernel`` holds a copy fusion made of any graph op of
    ``names`` (``copies_of``)."""
    return kernel is not None and any(
        copies_of(run, name, kernel) for name in names
    )


def _copied_without(run, reader, names, members):
    """Whether fusion copied member ``reader`` into a kernel other than the
    one holding ``members`` that holds no copy of any op of ``names``: that
    copy reads their value from DRAM."""
    return any(
        copies_of(run, reader, kernel) and not _holds_a_copy(run, names, kernel)
        for kernel in run.kernels
        if not members & set(kernel["ops"])
    )


def _leaves(run, name, members, origin=None):
    """Whether ``name``'s value, or a view or cat of it, is a graph result
    or is read from DRAM: by an op outside ``members`` (other than through
    a copy of it, or of the value ``origin`` it is a view of, that fusion
    made in the reader's kernel), or by a copy of a member that fusion made
    in another kernel without copying ``name`` (or ``origin``) there too.
    An op fusion replaced (a stacked linear's part) reads from the kernel
    computing its replacement."""
    origin = origin or name
    if name in run.graph.results:
        return True
    for reader in run.graph.readers(name):
        kernel = _kernel_computing(run, reader)
        if kernel is not None and set(kernel["ops"]) == members:
            if _copied_without(run, reader, {name, origin}, members):
                return True
            continue
        if _holds_a_copy(run, {name, origin}, kernel):
            continue
        connector = is_layout(run, reader) or op_kind(run, reader) == "cat"
        if not connector or _leaves(run, reader, members, origin):
            return True
    return False


def _results_of(run, member):
    """The values op ``member`` produces: itself, or the ``getitem``s of a
    multi-result op (a ``quantize_mx``'s data and scales)."""
    node = run.graph.nodes[member]
    if node.shape is not None:
        return [member]
    return [
        user
        for user in node.users
        if user in run.graph.nodes and run.graph.nodes[user].op == "getitem"
    ]


def expected_traffic(run, kernel):
    """``(bytes read, bytes written)`` of ``kernel`` from the tensor sizes
    of the graph fusion received: each value in memory read once (the
    views of one value together at most all of it), each result written
    once.  A lookup table its op reads (``NodeView.tables``) is held by
    the unit, not loaded."""
    members = set(kernel["ops"])
    elements = {}
    for member in kernel["ops"]:
        node = run.graph.nodes[member]
        for operand in node.inputs:
            if operand in node.tables:
                continue
            for smallest, source in _read_sources(run, operand, members):
                views = elements.setdefault(source.name, {})
                views[smallest.name] = math.prod(smallest.shape)
    read = sum(
        _bytes(
            run.graph.nodes[source],
            min(sum(views.values()), math.prod(run.graph.nodes[source].shape)),
        )
        for source, views in elements.items()
    )
    written = sum(
        _bytes(run.graph.nodes[value])
        for member in kernel["ops"]
        for value in _results_of(run, member)
        if _leaves(run, value, members)
    )
    return read, written


def _tile_bytes(load, block):
    """Bytes one copy of ``load``'s tile at ``block`` reads: the tile
    clipped to the tensor, its padding filled on chip."""
    elements = 1
    for index, tile, stride, pad, extent in zip(
        block, load.tile, load.strides, load.pad, load.extent
    ):
        start = index * stride - pad
        elements *= max(0, min(start + tile, extent) - max(start, 0))
    return math.ceil(elements * element_bits(load.stored_dtype) / 8)


def tiled_reads(load, grid):
    """The bytes ``load`` reads from DRAM over the walk of ``grid`` (the
    last grid dim innermost): one copy of its tile per run of consecutive
    steps that address the same block."""
    walked = [d for d, span in enumerate(load.spans) if span is not None]
    if not walked:
        return _tile_bytes(load, (0,) * len(load.tile))
    innermost = max(load.spans[d] for d in walked)
    total, last = 0, None
    for step in itertools.product(*(range(n) for n in grid[: innermost + 1])):
        block = tuple(
            0 if span is None else step[span] // held
            for span, held in zip(load.spans, load.repeat)
        )
        if block != last:
            total += _tile_bytes(load, block)
            last = block
    return total


def _once(load):
    """The bytes of ``load``'s tensor, each element read once."""
    elements = math.prod(load.extent)
    return math.ceil(elements * element_bits(load.stored_dtype) / 8)


# Ops whose kernels' DRAM bytes the graph fusion received cannot size:
# one fusion created (``None``), a flash attention, an outlier quantize.
UNSIZED_OPS = {None, *ATTENTION_OPS, "quantize_mx_outlier"}


def _is_sparse_gemm(run, name):
    """Whether graph op ``name`` is a GEMM reading an outlier CSR."""
    node = run.graph.nodes.get(name)
    return (
        node is not None
        and node.op in MATRIX_OPS
        and any(
            op_kind(run, operand) == "getitem"
            and op_kind(run, run.graph.nodes[operand].inputs[0])
            == "quantize_mx_outlier"
            for operand in node.inputs
        )
    )


def dram_failures(run):
    """Each kernel whose DRAM traffic differs from what its grouping and
    tiling imply.

    Three figures per kernel:

    - its loads cover what the grouping implies: the buffers it loads,
      each read once, are as many bytes as the inputs the graph gives it
      (``expected_traffic``), so it loads no value it should compute and
      misses none;
    - its reads follow its tiling: the estimator's read bytes (the DMAs
      the built program issues) equal each buffer's copies over the grid
      (``tiled_reads``), a kernel cut into tiles or K rounds reloading
      what its walk revisits;
    - it writes each result once (``expected_traffic``).

    A kernel holding an op that fusion created (a copy, a stack), a flash
    attention, an outlier quantize or a sparse GEMM is left out, because
    its sizes are not in the graph fusion received: an outlier CSR is cut
    per K slice and sized by its outlier share; so is a kernel in a
    ``cond`` branch.
    """
    failures = []
    for kernel in run.kernels:
        ops = kernel["ops"]
        unsized = [op for op in ops if op_kind(run, op) in UNSIZED_OPS]
        if unsized or any(_is_sparse_gemm(run, op) for op in ops):
            continue
        name = kernel["name"]
        want_once, want_written = expected_traffic(run, kernel)
        grid, loads = run.loads[name]
        loaded_once = sum(_once(load) for load in loads)
        tiled = sum(tiled_reads(load, grid) for load in loads)
        got = run.traffic.get(name)
        if loaded_once != want_once:
            failures.append(
                f"{name}: loads {loaded_once} B of inputs once over, the "
                f"grouping implies {want_once} B"
            )
        if got is None or got[0] != tiled:
            failures.append(
                f"{name}: DRAM read {None if got is None else got[0]} B, "
                f"its tiling implies {tiled} B"
            )
        if got is None or got[1] != want_written:
            failures.append(
                f"{name}: DRAM write {None if got is None else got[1]} B, "
                f"the grouping implies {want_written} B"
            )
    return failures


# The rounds of a reduction split over grid steps each ``runs_when`` phrase
# of ``kernels.json`` covers, by its leading or distinguishing words.
ROUND_PHRASES = (
    ("but the first and last", ("middle",)),
    ("but the first", ("middle", "last")),
    ("but the last", ("first", "middle")),
    ("first", ("first",)),
    ("last", ("last",)),
)


def rounds_of(runs_when):
    """The rounds -- ``first``, ``middle`` (all but the first and last),
    ``last`` -- of a split reduction a pass with ``runs_when`` runs on.

    Raises:
        ValueError: ``runs_when`` names no rounds (a condition on the grid
            index).
    """
    if runs_when == "every step":
        return ("first", "middle", "last")
    for phrase, rounds in ROUND_PHRASES:
        if phrase in runs_when:
            return rounds
    raise ValueError(f"no rounds in {runs_when!r}")


def pass_shape(kernel):
    """``kernel``'s passes counted by ``(units, round)``: per round of its
    split reduction (``rounds_of``), how many passes of each unit run on
    it; a kernel no reduction splits counts its passes once, as round
    ``every``."""
    passes = kernel["passes"]
    if all(p["runs_when"] == "every step" for p in passes):
        return Counter((p["units"], "every") for p in passes)
    return Counter(
        (p["units"], round_name)
        for p in passes
        for round_name in rounds_of(p["runs_when"])
    )


def pass_failures(run, kind, expected):
    """How the passes of the kernel holding an op of kind ``kind`` (its
    short name, ``linear``) differ from ``expected``, ``{(units, round):
    passes}`` (``pass_shape``)."""
    holders = [
        k for k in run.kernels if any(op_kind(run, o) == kind for o in k["ops"])
    ]
    if len(holders) != 1:
        return [f"passes: {len(holders)} kernels hold a {kind}, want 1"]
    (kernel,) = holders
    got = pass_shape(kernel)
    if got == Counter(expected):
        return []
    rows = [(p["units"], p["runs_when"], p["ops"]) for p in kernel["passes"]]
    return [f"passes of {kernel['name']}: {dict(got)}, want {expected}: {rows}"]


def assert_pattern(
    run,
    merged=ALL,
    refused=None,
    passes=None,
):
    """Make the three checks of a pattern test, failing with all that
    fail.

    1. Numerics: the compiled graph's results match the uncompiled
       graph's.
    2. Grouping: the ops ``merged`` names share one kernel, the refusal
       ``refused`` names is on the record, every candidate pair is fused
       or refused, and no refusal is for cost; where the hardware's pass
       list is stated (``passes``), the kernel runs in it.
    3. DRAM bytes: each kernel loads the inputs its grouping gives it,
       reloading them only as its tiling revisits them, and writes each
       result once (``dram_failures``).

    Args:
        run: The ``PatternRun``, compiled with the cost check off.
        merged: Graph op names that share one kernel; ``ALL`` for every
            compute op, ``TAIL`` for the matrix op and every op after it;
            ``None`` for no merge claim.
        refused: ``(check, phrase)`` or ``(check, phrase, section)``: a
            refusal the record must hold (``check`` ``None`` for any).
        passes: ``(kind, {(units, round): passes})``: the pass list the
            hardware runs the kernel holding the op of kind ``kind`` in,
            counted per round by ``pass_shape``; ``None`` for no pass
            claim.
    """
    failures = numerics_failures(run)
    if merged is not None:
        if merged == ALL:
            ops = compute_ops(run)
        elif merged == TAIL:
            ops = tail_ops(run)
        else:
            ops = list(merged)
        if one_kernel(run, ops) is None:
            failures.append(
                f"grouping: {ops} are not one kernel: {grouping(run)}"
            )
    if refused is not None:
        check, phrase, *section = refused
        found = [
            entry
            for entry in refusals(run, check, phrase)
            if not section or entry[0] == section[0]
        ]
        if not found:
            failures.append(
                f"refusal: none {refused} on the record {refusals(run)}"
            )
    if passes is not None:
        failures += pass_failures(run, *passes)
    failures += [f"never tried: {pair}" for pair in untried_pairs(run)]
    failures += [f"refused for cost: {r}" for r in cost_refusals(run)]
    failures += dram_failures(run)
    assert not failures, "\n".join(failures)
