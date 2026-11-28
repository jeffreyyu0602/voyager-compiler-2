"""The compile's per-kernel report, written to ``kernels.json`` and
``kernels.txt``.

One row per kernel, in program order: its ops, grid, passes, predicted
time and DRAM traffic, the time op fusion compared it against, and why it
was not merged with the next kernel.  ``kernel_table`` reads them from the
grouped graph after tiling and before bufferization, while each kernel
still carries its ``TileResult``; ``kernel_table_text`` formats them as two
plain-text tables.  The fusion tests read ``kernels.json`` to check what
fusion decided, and Trainium's translator reads each kernel's predicted
time from it.
"""

import math
import operator
from collections import defaultdict

import torch

from voyager_compiler.codegen.node_info import get_anchor_node
from voyager_compiler.codegen.tiling import (
    InputSpec,
    OutputSpec,
    ScratchSpec,
    guarded_steps,
    kernel_buffers,
    window_of,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op

_COND = torch.ops.higher_order.cond

# Bytes per megabyte in the table's DRAM column.
BYTES_PER_MB = 1e6

# The sets of a reduction's steps ``_round_words`` names: its first, its
# last, all but its first, all but its first and last, all but its last.
_FIRST = "first {what} step"
_LAST = "last {what} step"
_LATER = "every {what} step but the first"
_MIDDLE = "every {what} step but the first and last"
_EARLIER = "every {what} step but the last"


def _kernel_nodes(module, in_branch=False):
    """``(node, in_branch)`` for the kernels of ``module`` in program order:
    each node carrying a ``tile_result``, a ``cond``'s branches walked where
    the ``cond`` stands, the true branch first.  ``in_branch`` says the
    kernel sits in a ``cond`` branch, so it runs only when its branch is
    taken."""
    for node in module.graph.nodes:
        if node.op == "call_function" and node.target is _COND:
            for branch in node.args[1:3]:
                yield from _kernel_nodes(getattr(module, branch.target), True)
            continue
        if "tile_result" in node.meta:
            yield node, in_branch


def _pass_ops(kernel_pass):
    """The names of the ops ``kernel_pass`` runs."""
    return [
        n.name
        for n in kernel_pass.graph.nodes
        if n.op == "call_function" and n.target is not operator.getitem
    ]


def _buffer_names(entries):
    """The names of the buffers a pass's ``in_specs`` or ``out_specs``
    name, a window resolved to its buffer; a whole operand (an ``int``) is
    no buffer."""
    names = []
    for entry in entries:
        spec, _ = window_of(entry)
        if not isinstance(spec, int) and spec is not None:
            names.append(spec.name)
    return names


_BUFFER_KINDS = (
    (InputSpec, "input"),
    (OutputSpec, "output"),
    (ScratchSpec, "scratch"),
)


def _buffer_kind(spec):
    """``input``, ``output`` or ``scratch``: which of the three spec
    classes buffer ``spec`` is.

    Raises:
        TypeError: ``spec`` is none of them.
    """
    for spec_class, kind in _BUFFER_KINDS:
        if isinstance(spec, spec_class):
            return kind
    raise TypeError(f"{spec!r} is no input, output or scratch spec")


def _dtype_name(dtype):
    """``torch.bfloat16`` as ``bfloat16``; ``None`` for no dtype."""
    return None if dtype is None else str(dtype).removeprefix("torch.")


def _buffer_row(spec):
    """Buffer ``spec``'s entry of a kernel's ``buffers``: its ``kind``, its
    on-chip ``dtype`` and the stored ``logical_dtype`` of its elements
    (``None`` when it is the on-chip one)."""
    return {
        "kind": _buffer_kind(spec),
        "dtype": _dtype_name(spec.dtype),
        "logical_dtype": spec.logical_dtype,
    }


def _record_entries(record):
    """Each refusal of ``record`` as ``(members, entry)``: the op names of
    both sides of the pair, and the entry ``kernels.json`` lists --
    ``section`` (``rejected`` or ``not_built``), ``first``, ``second``,
    ``check`` and ``detail`` -- in record order."""
    return [
        (
            set(first + second),
            {
                "section": section,
                "first": " + ".join(first),
                "second": " + ".join(second),
                "check": check,
                "detail": detail,
            },
        )
        for section, entries in (
            ("rejected", record.rejected),
            ("not_built", record.not_built),
        )
        for first, second, check, detail in entries
    ]


def _refusals(entries, ops):
    """The entries of ``entries`` (``_record_entries``) for a pair one side
    of which holds an op of ``ops``."""
    members = set(ops)
    return [entry for names, entry in entries if members & names]


def _guard_dims(dim):
    """The grid positions a guard's ``dim`` names: one, or a tuple of
    positions for their flattened index."""
    return dim if isinstance(dim, tuple) else (dim,)


def _guards_by_dims(guards):
    """``guards`` grouped by the grid dims each names: ``{dim: [(value,
    cond_fn), ...]}``."""
    grouped = defaultdict(list)
    for dim, value, cond_fn in guards:
        grouped[dim].append((value, cond_fn))
    return grouped


def _extent(dim, grid):
    """How many steps the flattened index of guard dim ``dim`` takes."""
    return math.prod(grid[d] for d in _guard_dims(dim))


def _round_words(conditions, count, what):
    """The steps a reduction of ``count`` steps meeting ``conditions``
    (``(value, cond_fn)`` pairs) runs on, in words, the steps called
    ``what``; ``None`` when the set has no name."""
    named = {
        frozenset({(0, operator.eq)}): _FIRST,
        frozenset({(count - 1, operator.eq)}): _LAST,
        frozenset({(0, operator.gt)}): _LATER,
        frozenset({(0, operator.gt), (count - 1, operator.lt)}): _MIDDLE,
        frozenset({(count - 1, operator.lt)}): _EARLIER,
    }
    template = named.get(frozenset(conditions))
    return None if template is None else template.format(what=what)


_COMPARISONS = {operator.eq: "==", operator.gt: ">", operator.lt: "<"}


def guard_text(guards):
    """A pass's guards as the logs print them: ``always``, or the
    conditions on the grid index joined by ``and``."""
    if not guards:
        return "always"
    terms = []
    for dim, value, cond_fn in guards:
        if isinstance(dim, tuple):
            index = "index[" + ", ".join(str(d) for d in dim) + "]"
        else:
            index = f"index[{dim}]"
        terms.append(f"{index} {_COMPARISONS[cond_fn]} {value}")
    return " and ".join(terms)


def runs_when(guards, grid, reduction_dim=None):
    """Which grid steps a pass with ``guards`` runs on, in plain words:
    ``every step``, ``first step``, ``last K step of each tile`` and so on.

    A guard names a reduction's steps (``reduction_rounds``), or, in a
    kernel around a matrix op, those of a chain of ops beside it, once per
    tile of its values (``PassPlanner.beside_guards``).  A pass guarded on
    one reduction calls its steps ``K`` steps, and those of each tile of
    the other grid dims; one whose guarded dims span the whole grid drops
    both.  A pass guarded on several reductions, or on dims other than a
    matrix op's reduction, names each by its grid dims.  A set of steps
    with no name is spelled as the conditions on the grid index.

    Args:
        guards: The pass's ``Pass.guards``.
        grid: The kernel's grid; ``None`` for one its builder sweeps
            itself, which spells every guard as its condition.
        reduction_dim: The grid dim of the matrix op's reduction in a
            kernel around one; ``None`` for a kernel without, all of whose
            guards name reductions.
    """
    if not guards:
        return "every step"
    grouped = _guards_by_dims(guards) if grid is not None else {}
    dims = [d for dim in grouped for d in _guard_dims(dim)]
    if len(dims) != len(set(dims)):
        # Guards on overlapping dims name no one reduction's steps.
        grouped = {}
    phrases = []
    for dim, conditions in grouped.items():
        extent = _extent(dim, grid)
        whole_grid = extent == math.prod(grid)
        on_reduction = reduction_dim is None or dim == reduction_dim
        if whole_grid:
            what = ""
        elif len(grouped) == 1 and on_reduction:
            what = "K"
        else:
            dims = _guard_dims(dim)
            what = f"dim {dims[0]}" if len(dims) == 1 else f"dims {dims}"
        words = _round_words(conditions, extent, what)
        if words is None:
            phrases = None
            break
        words = " ".join(words.split())
        phrases.append(words if whole_grid else f"{words} of each tile")
    if phrases:
        return " and ".join(phrases)
    return guard_text(guards)


def _merge_refusal(record, ops, next_ops):
    """Why op fusion did not merge the kernels holding ``ops`` and
    ``next_ops``: the last refusal it recorded between a part of one and a
    part of the other, as ``check: detail``; ``None`` when it recorded
    none, as for two kernels that never formed a candidate pair."""
    first, second = set(ops), set(next_ops)
    found = None
    for left, right, check, detail in record.not_built + record.rejected:
        left, right = set(left), set(right)
        if (left <= first and right <= second) or (
            left <= second and right <= first
        ):
            found = f"{check}: {detail}"
    return found


def _milliseconds(cycles, frequency):
    """``cycles`` of a ``frequency`` GHz clock in milliseconds."""
    return None if cycles is None else float(cycles) / (frequency * 1e6)


def _kernel_row(node, in_branch, members, apart, frequency):
    """One kernel's entry of the table, without its merge refusal: its
    ops are ``members``, op fusion compared it against ``apart`` cycles
    (``None``: not compared), and ``in_branch`` says it sits in a ``cond``
    branch."""
    result = node.meta["tile_result"]
    buffers = kernel_buffers(result.passes)
    placement = result.placement
    # Plain ints and floats, as a search may give numpy ones.
    grid = None if result.grid is None else [int(g) for g in result.grid]
    # A matrix op's reduction is its grid's innermost dim (``traversal``).
    anchor = get_anchor_node(node)
    reduction_dim = None
    if (
        grid
        and anchor is not None
        and (is_gemm_op(anchor) or is_conv2d(anchor))
    ):
        reduction_dim = len(grid) - 1
    cost = result.cost
    dram_bytes = None if cost is None else cost.dram_bytes
    passes = [
        {
            "units": "+".join(kernel_pass.units) or "host",
            "runs_when": runs_when(kernel_pass.guards, grid, reduction_dim),
            "count": (
                None
                if grid is None
                else guarded_steps(kernel_pass.guards, grid)
            ),
            "ops": _pass_ops(kernel_pass),
            "reads": _buffer_names(kernel_pass.in_specs),
            "writes": _buffer_names(kernel_pass.out_specs),
            "instruction": (
                None
                if kernel_pass.instruction is None
                else kernel_pass.instruction.form
            ),
        }
        for kernel_pass in result.passes
    ]
    return {
        "name": node.name,
        "in_branch": in_branch,
        "ops": members,
        "grid": grid,
        "steps": None if grid is None else math.prod(grid),
        "tile_sizes": {
            spec.name: [int(size) for size in spec.tile_sizes]
            for spec in buffers
        },
        "buffers": {spec.name: _buffer_row(spec) for spec in buffers},
        "bank_groups": (
            None
            if placement is None or placement.groups is None
            else [list(group) for group in placement.groups]
        ),
        "slots": (
            {}
            if placement is None
            else {name: int(n) for name, n in placement.slots.items()}
        ),
        "passes": passes,
        "pred_ms": _milliseconds(
            None if cost is None else cost.latency, frequency
        ),
        "dram_mb": (
            None if dram_bytes is None else float(dram_bytes) / BYTES_PER_MB
        ),
        "apart_ms": _milliseconds(apart, frequency),
    }


def kernel_table(model, record, frequency):
    """The kernels of grouped ``model``, in program order, as dicts.

    Each holds: ``name``; ``ops``, the compute ops it holds; ``grid`` and
    ``steps`` (``None`` for a kernel whose builder sweeps its own grid);
    ``tile_sizes``, each buffer's tile shape by name; ``buffers``, each
    buffer's ``kind`` (``input``, ``output`` or ``scratch``), on-chip
    ``dtype`` and stored ``logical_dtype`` by name; ``bank_groups``, the
    names of the buffers sharing each bank group (``None`` when the model
    imposes none), and ``slots``, each buffer's slot count; ``passes``,
    each with its ``units``, ``runs_when``
    (``runs_when``), ``count`` (the grid steps it runs on), ``ops``, the
    buffers it ``reads`` and ``writes`` by name, and the form of the one
    target instruction its ops are (``instruction``, ``None`` for none);
    ``pred_ms`` and ``dram_mb``, its search price;
    ``apart_ms``, what op fusion compared the merged kernel against, the
    faster of its original kernels and the two sides of its last merge
    (``None`` for a bare op); and ``merged_with_next``, ``no: <check>:
    <detail>`` from op fusion's record, ``no: never paired`` when it
    recorded no refusal, ``None`` for the last kernel; and ``refusals``,
    every refusal op fusion recorded for a pair one side of which holds
    one of its ops (``_refusals``).

    Args:
        model: The graph ``fuse_kernels`` grouped, before bufferization.
        record: The ``FusionRecord`` it returned.
        frequency: The accelerator clock in GHz, which turns the search's
            cycles into milliseconds.
    """
    members = dict(record.groups)
    rows = [
        _kernel_row(
            node,
            in_branch,
            members.get(node.name, [node.name]),
            record.apart.get(node.name),
            frequency,
        )
        for node, in_branch in _kernel_nodes(model)
    ]
    entries = _record_entries(record)
    for row in rows:
        row["refusals"] = _refusals(entries, row["ops"])
    for row, after in zip(rows, rows[1:]):
        refusal = _merge_refusal(record, row["ops"], after["ops"])
        row["merged_with_next"] = f"no: {refusal or 'never paired'}"
    if rows:
        rows[-1]["merged_with_next"] = None
    return rows


def _cell(value, digits=None):
    """A table cell: ``-`` for ``None``, a float to ``digits`` places."""
    if value is None:
        return "-"
    if digits is not None:
        return f"{value:.{digits}f}"
    return str(value)


def _aligned(title, header, rows):
    """``rows`` under ``header`` as text, each column but the last padded
    to its widest cell, under ``title``."""
    widths = [
        max(len(row[column]) for row in [header, *rows])
        for column in range(len(header) - 1)
    ]
    lines = [title]
    for row in [header, *rows]:
        padded = [cell.ljust(width) for cell, width in zip(row, widths)]
        lines.append("   ".join([*padded, row[-1]]).rstrip())
    return lines


def kernel_table_text(rows):
    """``kernel_table``'s rows as two plain-text tables: one line per
    kernel, then one line per pass of each kernel, keyed by the kernel's
    number."""
    kernels = [
        [
            str(index),
            row["name"],
            str(len(row["ops"])),
            "-" if row["grid"] is None else "x".join(map(str, row["grid"])),
            _cell(row["steps"]),
            str(len(row["passes"])),
            _cell(row["pred_ms"], 4),
            _cell(row["dram_mb"], 3),
            _cell(row["apart_ms"], 4),
            " ".join(_cell(row["merged_with_next"]).split()),
        ]
        for index, row in enumerate(rows)
    ]
    passes = [
        [
            str(index),
            str(number),
            kernel_pass["units"],
            kernel_pass["runs_when"],
            _cell(kernel_pass["count"]),
            ", ".join(kernel_pass["ops"]),
        ]
        for index, row in enumerate(rows)
        for number, kernel_pass in enumerate(row["passes"])
    ]
    lines = _aligned(
        "KERNELS (program order)",
        [
            "#",
            "kernel",
            "ops",
            "grid",
            "steps",
            "passes",
            "pred ms",
            "DRAM MB",
            "apart ms",
            "merged with next?",
        ],
        kernels,
    )
    lines.append("")
    lines += _aligned(
        "PASSES",
        ["#", "pass", "units", "runs when", "count", "ops"],
        passes,
    )
    return "\n".join(lines) + "\n"
