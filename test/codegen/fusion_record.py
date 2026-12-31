"""What a compile decided, read back from the files it wrote, and what holds
for every kernel that fusion makes without prices.

``read_record`` gives a ``Record``: the graph that fusion received, the kernels
with their passes, tiles and buffers, the merges that were refused, and what
each kernel loads and stores. ``assert_pattern`` checks one:

- the ops that a test names are one kernel;
- each two ops that could share a kernel do, or a rule refused it: fit, a
  cycle, DRAM, .., but never the price;
- each kernel loads what its ops read and stores each result once. The bytes
  are computed here, from the sizes of the graph that fusion received.
"""

import itertools
import json
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Optional

import torch

from voyager_compiler.codegen.fusion.replay import (
    DECISIONS_FILE,
    load_decisions,
)
from voyager_compiler.codegen.node_info import commutes_with_views

_COND = torch.ops.higher_order.cond

# ---------------------------------------------------------------------------
# The graph that fusion received
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeView:
    """One node of the graph fusion received, as plain data.

    Attributes:
        name: The node's name.
        op: Its op's short name (``add``, ``linear_mx``, ``softmax``).
        target: The op itself.
        inputs: Each positional or keyword argument that is a node, by
            name, in argument order.
        scalars: Its non-node arguments, in argument order.
        shape: Its result's shape; ``None`` for a non-tensor result.
        users: The names of the nodes reading it.
        is_input: A placeholder or a ``get_attr`` (a weight or constant).
        stored_dtype: The dtype its value is stored in: the quantizer's
            recorded dtype (``meta["dtype"]``, e.g. ``int4``) when it has
            one, else ``dtype``.
        tables: The inputs it reads as a lookup table (``TABLE_ARGUMENTS``),
            by name.
        commutes: An op a view commutes with (``commutes_with_views``): a
            slice behind it is lifted onto its operands.
    """

    name: str
    op: str
    target: object
    inputs: tuple
    scalars: tuple
    shape: Optional[tuple]
    users: tuple
    is_input: bool = False
    stored_dtype: object = None
    tables: tuple = ()
    commutes: bool = False


# The arguments of the quantized ops that are lookup tables: code maps a
# quantize or dequantize unit holds whole, never loaded tile by tile from
# DRAM (``quantized_ops`` schemas).
TABLE_ARGUMENTS = frozenset(
    {
        "qmap",
        "scale_qmap",
        "input_qmap",
        "output_qmap",
        "output_code",
        "input_code",
        "weight_code",
    }
)


def _table_inputs(node):
    """The names of the nodes ``node`` reads as a lookup table: those bound
    to an argument of its op's schema named in ``TABLE_ARGUMENTS``."""
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return ()
    tables = []
    for position, argument in enumerate(schema.arguments):
        if argument.name not in TABLE_ARGUMENTS:
            continue
        if position < len(node.args):
            value = node.args[position]
        else:
            value = node.kwargs.get(argument.name)
        if isinstance(value, torch.fx.Node):
            tables.append(value.name)
    return tuple(tables)


def short_name(target):
    """``linear_mx`` for ``quantized_ops.linear_mx.default``, ``add`` for
    ``aten.add.Tensor``, the function's name otherwise."""
    schema = getattr(target, "_schema", None)
    if schema is None:
        return getattr(target, "__name__", str(target))
    return schema.name.split("::")[-1]


def _value_of(node):
    """The tensor (or tuple) ``node`` holds: the concrete value shape
    propagation recorded, else the traced one (whose sizes may be
    symbolic); ``None`` if none."""
    value = getattr(node, "value", None)
    return node.meta.get("val") if value is None else value


def _flat_nodes(arguments):
    """The nodes among ``arguments``, nested lists flattened."""
    found = []
    for argument in arguments:
        if isinstance(argument, torch.fx.Node):
            found.append(argument)
        elif isinstance(argument, (list, tuple)):
            found += _flat_nodes(argument)
    return found


def _branch_ops(graph_module):
    """The short op name of each op inside a ``cond`` branch of
    ``graph_module``, by node name, nested branches included.

    Raises:
        ValueError: Two branches hold a node of one name with different
            ops, so a kernel's op names do not say its ops.
    """
    found = {}
    for node in graph_module.graph.nodes:
        if node.op != "call_function" or node.target is not _COND:
            continue
        for branch in node.args[1:3]:
            module = getattr(graph_module, branch.target)
            inner = {
                n.name: short_name(n.target)
                for n in module.graph.nodes
                if n.op == "call_function"
            }
            inner.update(_branch_ops(module))
            for name, op in inner.items():
                if found.get(name, op) != op:
                    raise ValueError(
                        f"branch node {name} is both {found[name]} and {op}"
                    )
                found[name] = op
    return found


def view_of(graph_module):
    """The graph fusion receives, as ``{name: NodeView}`` in
    program order, with the ops of its ``cond`` branches by name."""
    views = {}
    for node in graph_module.graph.nodes:
        if node.op == "output":
            continue
        value = _value_of(node)
        tensor = value if isinstance(value, torch.Tensor) else None
        arguments = list(node.args) + list(node.kwargs.values())
        views[node.name] = NodeView(
            name=node.name,
            op=(
                short_name(node.target)
                if node.op == "call_function"
                else node.op
            ),
            target=node.target,
            inputs=tuple(n.name for n in _flat_nodes(arguments)),
            scalars=tuple(
                a for a in arguments if not isinstance(a, torch.fx.Node)
            ),
            shape=None if tensor is None else tuple(tensor.shape),
            users=tuple(user.name for user in node.users),
            is_input=node.op in ("placeholder", "get_attr"),
            stored_dtype=node.meta.get("dtype")
            or (None if tensor is None else tensor.dtype),
            tables=_table_inputs(node),
            commutes=node.op == "call_function" and commutes_with_views(node),
        )
    outputs = [n for n in graph_module.graph.nodes if n.op == "output"]
    results = _flat_nodes(outputs[0].args) if outputs else []
    return GraphView(
        views, tuple(n.name for n in results), _branch_ops(graph_module)
    )


@dataclass
class GraphView:
    """The graph fusion received: its nodes, the names it returns, and the
    short op name of each op inside a ``cond`` branch (``branch_ops``), by
    node name: a branch kernel's ops are not among ``nodes``."""

    nodes: dict
    results: tuple
    branch_ops: dict = field(default_factory=dict)

    def readers(self, name):
        """The nodes reading ``name``, a ``getitem`` of a multi-result op
        looked through to its readers."""
        found = []
        for user in self.nodes[name].users:
            if user not in self.nodes:
                continue
            if self.nodes[user].target is operator.getitem:
                found += self.readers(user)
            else:
                found.append(user)
        return found


# ---------------------------------------------------------------------------
# What fusion decided
# ---------------------------------------------------------------------------


@dataclass
class Record:
    """What a compile decided on one stage.

    Attributes:
        graph: The graph fusion received (``GraphView``).
        kernels: The kernels of ``kernels.json``, in the program's order.
        refused: Each merge that a rule refused, ``(first ops, second ops,
            check, detail)``.
        on_cpu: The ops that no unit computes.
        created: The short op name of each linear that several became, by its
            name.
        replaced_in: By the name of each of these several, the kernel that
            computes it.
        pads: The pads of the graph that each kernel's loads do, by its name.
        slices: The slices of the graph that each kernel holds, by its name.
        traffic: ``(bytes read, bytes written)`` in DRAM, as the estimator
            counts them, by the name of the kernel or of the CPU's op; empty
            for Trainium, as is the next one.
        schedule: The estimator's ``ScheduleResult``.
    """

    graph: GraphView
    kernels: list
    refused: list
    on_cpu: set
    created: dict
    replaced_in: dict
    pads: dict
    slices: dict
    traffic: dict
    schedule: object

    def passes(self, op=None):
        """The passes of the kernel that holds ``op``, or of the only kernel:
        ``"matrix+vector: matmul add"``, with ``" | "`` and when it runs behind
        that if it is not on every step. One without an op, ``-``, permutes a
        tile, or folds what the steps before it left."""
        if op is None:
            (kernel,) = self.kernels
        else:
            kernel = kernel_of(self, op)
        return [
            f"{one['units']}: {' '.join(one['ops']) or '-'}"
            + ("" if one["runs_when"] == EVERY else f" | {one['runs_when']}")
            for one in kernel["passes"]
        ]


EVERY = "every step"


def read_record(graph_module, config, view, folder):
    """The fields of the ``Record`` of a compiled stage.

    Args:
        graph_module: The compiled stage.
        config: The build.
        view: The ``GraphView`` of the graph that fusion received.
        folder: Where the compiler wrote.
    """
    kernels = json.loads((folder / "kernels.json").read_text())["kernels"]
    (decisions,) = load_decisions(folder / DECISIONS_FILE).values()
    created, replaced_in = stacked_linears(decisions, view)
    fused = (folder / "fused.txt").read_text()
    schedule = graph_module.meta.get("schedule")
    refused = []
    for entry in (r for kernel in kernels for r in kernel["refusals"]):
        sides = (entry[side].split(" + ") for side in ("first", "second"))
        found = (*sides, entry["check"], entry["detail"])
        if found not in refused:
            refused.append(found)
    return dict(
        graph=view,
        kernels=kernels,
        refused=refused,
        on_cpu={
            node.name
            for node in graph_module.graph.nodes
            if node.op == "call_function"
            and config.backend().unit_of(node).cpu_reason is not None
        },
        created=created,
        replaced_in=replaced_in,
        pads=held_ops(fused, "constant_pad_nd", view),
        slices=held_ops(fused, "slice", view),
        traffic={
            row.kernel: (row.read_bytes, row.write_bytes)
            for row in (schedule.rows if schedule else ())
        },
        schedule=schedule,
    )


def stacked_linears(decisions, graph):
    """The linears that fusion made one, by ``decisions``, the kernels of a
    decisions file.

    Returns:
        ``(created, replaced_in)``: the short op name of each linear that
        several became, by its name; and by the name of each of these, the
        kernel computing it.
    """
    created, replaced_in = {}, {}
    for kernel in decisions:
        if "stack" not in kernel:
            continue
        parts = [
            kernel["members"][place]["name"]
            for place in kernel["stack"]["linears"]
        ]
        name = kernel["anchor"].removesuffix("_fused")
        created[name] = graph.nodes[parts[0]].op
        replaced_in.update((part, kernel["anchor"]) for part in parts)
    return created, replaced_in


def held_ops(program, kind, graph):
    """The ops of short name ``kind`` of ``graph``, the graph fusion
    received, that each kernel of ``program`` holds, by kernel name.

    Args:
        program: The text of the program with its kernels (``fused.txt``).
        kind: The short op name.
        graph: The ``GraphView``.
    """
    found = {}
    for name, body in re.findall(
        r"%([\w.]+)(?::\d+)? = voyager\.kernel \{(.*?)\n\s*\}", program, re.S
    ):
        held = re.findall(rf"%([\w.]+) = aten\.{kind}(?:\.\w+)?\(", body)
        found[name] = {op for op in held if op in graph.nodes}
    return found


# Every compute op of the graph in one kernel.
ALL = "all"
# The matrix-class op and every compute op downstream of it in one kernel.
TAIL = "tail"

MATRIX_OPS = {
    "matmul",
    "matmul_mx",
    "matmul_mx_outlier",
    "matvec",
    "matvec_mx",
    "conv2d",
    "conv2d_mx",
}
CONV_OPS = {"conv2d", "conv2d_mx"}
ATTENTION_OPS = {
    "scaled_dot_product_attention",
    "sdpa_mx",
    "sdpa_kmajor",
    "flash_attention",
}
# Ops that rename or view elements and compute nothing, which a pair is
# read through.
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
# The check of a merge that is dearer than its parts. Without prices there is
# none.
COST_CHECK = "cost"
# The ops that move a value's elements into another order, and the order a
# ``t`` takes, which its arguments do not name.
PERMUTE_OPS = {"permute", "transpose", "t"}
T_ORDER = (1, 0)


def ops_of_kind(run, *kinds):
    """The graph's ops whose short op name (``add``, ``linear_mx``) is one
    of ``kinds``, in program order."""
    return [name for name, node in run.graph.nodes.items() if node.op in kinds]


def stacked_kernels(run):
    """The kernels holding a linear fusion stacked from siblings, in
    program order."""
    return [
        kernel
        for kernel in run.kernels
        if any("stacked" in op for op in kernel["ops"])
    ]


def op_kind(run, name):
    """The short op name of graph node ``name``; ``None`` for a stacked
    linear, which fusion created."""
    node = run.graph.nodes.get(name)
    return None if node is None else node.op


def kernel_of(run, op):
    """The ``kernels.json`` kernel holding graph op ``op``; ``None`` when
    no kernel holds it (a CPU op, a host view); the first of those that
    compute it, if several do."""
    for kernel in run.kernels:
        if op in kernel["ops"]:
            return kernel
    return None


def one_kernel(run, ops):
    """The one kernel holding every op of ``ops``; ``None`` when they are
    split over several kernels or one is in none."""
    kernel = kernel_of(run, ops[0])
    if kernel is None or any(kernel_of(run, op) is not kernel for op in ops):
        return None
    return kernel


def refusals(run, check=None, phrase=""):
    """The refused merges whose check is ``check``, any if None, and whose
    detail has ``phrase``."""
    return [
        entry
        for entry in run.refused
        if check in (None, entry[2]) and phrase in entry[3]
    ]


def refused_between(run, first, second):
    """The refused merges with op ``first`` on one side and ``second`` on the
    other, each side a part of the kernel that the op ended in: one between
    sides that were grouped otherwise later says nothing of these two."""
    own, others = (kernel_of(run, op) for op in (first, second))
    if own is None or others is None:
        return []
    own, others = set(own["ops"]), set(others["ops"])
    return [
        entry
        for entry in run.refused
        for one, other in (entry[:2], entry[1::-1])
        if first in one
        and second in other
        and set(one) <= own
        and set(other) <= others
    ]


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
    return [
        name
        for name, node in run.graph.nodes.items()
        if not node.is_input
        and node.op not in ("getitem", "cat", *HOST_DATA_OPS)
        and name not in run.on_cpu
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
    ops reading one value of more than one element, looking through view,
    reshape, slice, cat and expand.  A flash attention joins nothing
    (R4.1) and forms no pair."""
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
        if math.prod(run.graph.nodes[name].shape or ()) == 1:
            continue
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


def _element_order(node):
    """How permute-class op ``node`` orders its source's dims: its op and
    arguments, a ``t``'s order spelled out; ``None`` for another op."""
    if node.op not in PERMUTE_OPS:
        return None
    if node.op == "t":
        return ("t", T_ORDER)
    return (node.op, tuple(map(str, node.scalars)))


def _read_sources(run, name, members, pads=frozenset()):
    """What a kernel loads for operand ``name``: ``(smallest view, source
    value, order)`` per value in memory it reaches, walking up layout ops,
    the constant pads its loads do (``pads``, ``PatternRun.pads``) and cats
    (a slice reads only its part, a broadcast reads its source, a pad reads
    its source and fills its padding on chip; a pad or other layout op the
    host copies, ``host_copies``, is a value in memory).  ``order`` names
    the permutes on the way, outermost first: views read in one order share
    a load.  A value made inside the kernel is no load, nor is one of one
    element, also one out of a tensor, which the instruction holds."""
    # A layout op the host copies (an expand a fetch cannot repeat onto
    # lanes) is a value in memory: the kernel loads the host's copy.
    copied = host_copies(run)
    chain = [run.graph.nodes[name]]
    while True:
        node = chain[-1]
        moves = is_layout(run, node.name) or node.name in pads
        if not moves or node.name in copied:
            break
        if _computed_inside(run, node, members):
            break
        chain.append(run.graph.nodes[node.inputs[0]])
    source = chain[-1]
    order = tuple(
        moved for moved in map(_element_order, chain) if moved is not None
    )
    if _computed_inside(run, source, members):
        if not order or not source.commutes:
            return []
        # The kernel computes the op again for this order, from inputs that
        # its loads permute.
        return [
            (smallest, value, (*order, *inner))
            for operand in source.inputs
            for smallest, value, inner in _read_sources(
                run, operand, members, pads
            )
        ]
    if source.op == "cat":
        return [
            found
            for piece in source.inputs
            for found in _read_sources(run, piece, members, pads)
        ]
    sized = [n for n in chain if n.shape is not None]
    if not sized:
        return []
    smallest = min(sized, key=lambda n: math.prod(n.shape))
    if math.prod(smallest.shape) <= 1:
        return []
    return [(smallest, source, order)]


def _kernels_computing(run, op):
    """The kernels computing graph op ``op``'s value: those holding it, or,
    for a linear that became part of a stacked one, the one holding that
    (``run.replaced_in``); none for a CPU op or a host view."""
    names = {run.replaced_in.get(op)}
    return [k for k in run.kernels if op in k["ops"] or k["name"] in names]


def _leaves(run, name, member):
    """Whether ``name``, a value that op ``member`` makes, or a view or cat of
    one, is a graph result or is read from DRAM: by an op of the CPU, or by a
    kernel that does not compute it."""
    if name in run.graph.results:
        return True
    for reader in run.graph.readers(name):
        kernels = _kernels_computing(run, reader)
        if any(not {name, member} & set(k["ops"]) for k in kernels):
            return True
        if kernels:
            continue
        connector = is_layout(run, reader) or op_kind(run, reader) == "cat"
        if not connector or _leaves(run, reader, member):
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


def _pointwise_inside(run, name, members, rank):
    """The members computing ``name`` when each is a ``rank``-d op a view
    commutes with (``NodeView.commutes``) read by one op alone, down to the
    kernel's inputs, which a move behind them is lifted onto; ``None`` when
    one is not."""
    if name not in members:
        return []
    node = run.graph.nodes[name]
    if not node.commutes or len(node.users) != 1 or len(node.shape) != rank:
        return None
    found = [name]
    for operand in node.inputs:
        inside = _pointwise_inside(run, operand, members, rank)
        if inside is None:
            return None
        found += inside
    return found


def _lifted_slices(run, members):
    """Each member of the kernel holding ``members`` whose operands a chain
    of slices of a member's value is lifted onto -> the slices, the first cut
    first: slices read only by members, of a value pointwise members compute
    from the kernel's inputs (``_pointwise_inside``)."""
    found = {}
    for node in run.graph.nodes.values():
        if node.op != "slice" or node.inputs[0] not in members:
            continue
        chain = [node]
        while True:
            readers = run.graph.readers(chain[-1].name)
            nested = [r for r in readers if run.graph.nodes[r].op == "slice"]
            if len(readers) != 1 or not nested:
                break
            chain.append(run.graph.nodes[nested[0]])
        if not all(r in members for r in run.graph.readers(chain[-1].name)):
            continue
        source = run.graph.nodes[node.inputs[0]]
        inside = _pointwise_inside(run, source.name, members, len(source.shape))
        for member in inside or ():
            found[member] = chain
    return found


def _sliced_elements(shape, rank, slices):
    """The elements of an operand of ``shape`` a pointwise op of ``rank``
    dims reads once ``slices`` are lifted onto it: each slice cuts the dim
    it slices, unless the operand broadcasts along it."""
    aligned = [1] * (rank - len(shape)) + list(shape)
    for cut in slices:
        dim = cut.scalars[0] % rank
        if aligned[dim] != 1:
            aligned[dim] = cut.shape[dim]
    return math.prod(aligned)


def expected_traffic(run, kernel):
    """``(least read, most read, bytes written)`` of ``kernel`` from the tensor
    sizes of the graph fusion received.

    It reads each value in memory at least once, and in one step at most once
    for each element order that its views read it in (the views of one order
    together at most all of it), a pad that its load does read through
    (``PatternRun.pads``), and only the part a slice lifted onto it keeps
    (``_lifted_slices``).  It writes each result once, through the slices its
    store does (``_written_bytes``).  A lookup table its op reads
    (``NodeView.tables``) is held by the unit, not loaded."""
    members = set(kernel["ops"])
    pads = run.pads.get(kernel["name"], set())
    lifted = _lifted_slices(run, members)
    elements = {}
    for member in kernel["ops"]:
        node = run.graph.nodes[member]
        for operand in node.inputs:
            if operand in node.tables:
                continue
            for smallest, source, order in _read_sources(
                run, operand, members, pads
            ):
                views = elements.setdefault((source.name, order), {})
                read = math.prod(smallest.shape)
                if member in lifted and smallest is source:
                    read = _sliced_elements(
                        source.shape, len(node.shape), lifted[member]
                    )
                views[smallest.name] = read
    reads = {}
    for (source, _), views in elements.items():
        whole = math.prod(run.graph.nodes[source].shape)
        read = min(sum(views.values()), whole)
        reads.setdefault(source, []).append(
            _bytes(run.graph.nodes[source], read)
        )
    least = sum(max(orders) for orders in reads.values())
    most = sum(sum(orders) for orders in reads.values())
    slices = run.slices.get(kernel["name"], set())
    written = sum(
        _written_bytes(run, value, slices)
        for member in kernel["ops"]
        for value in _results_of(run, member)
        if _leaves(run, value, member)
    )
    return least, most, written


def _written_bytes(run, value, slices):
    """The bytes a kernel writes of result ``value``: of the slices of it
    the kernel holds (``slices``), which its store does, when they are all
    its readers; else of the whole value."""
    readers = run.graph.readers(value)
    if value in run.graph.results or not readers or set(readers) - slices:
        return _bytes(run.graph.nodes[value])
    return sum(_bytes(run.graph.nodes[reader]) for reader in readers)


# Ops whose kernels' DRAM bytes the graph fusion received cannot size:
# one fusion created (``None``), a flash attention, an outlier quantize.
UNSIZED_OPS = {None, *ATTENTION_OPS, "quantize_mx_outlier"}


def _is_sparse_gemm(run, name):
    """Whether graph op ``name`` is a GEMM reading an outlier CSR."""
    return op_kind(run, name) == "matmul_mx_outlier"


def host_copies(run):
    """Which ops outside every kernel move DRAM bytes, and how many?

    Each op the estimator charges DRAM traffic to (``run.traffic``, the rows
    ``dram_failures`` reads) that no kernel of ``kernels.json`` is: a slice,
    permute or pad copied on the host, a cache write, an op the control CPU
    computes. A view moves no bytes and is not listed, nor is a number that the
    CPU reads for an instruction (``read_<its tensor>``).

    Returns:
        ``{op name: (bytes read, bytes written)}``; empty when every byte is
        moved by a kernel.
    """
    kernels = {kernel["name"] for kernel in run.kernels}
    return {
        name: (read, written)
        for name, (read, written) in run.traffic.items()
        if name not in kernels
        and not name.startswith("read_")
        and (read or written)
    }


def dram_failures(run):
    """Each kernel whose DRAM traffic, as the estimator counts the built
    program's DMAs, differs from what its grouping implies
    (``expected_traffic``):

    - it reads the inputs the graph gives it, each at least once and in one
      step at most once an order, so it loads no value it should compute and
      misses none (how often a tiling reads one again is its price's, which
      ``assert_costs_agree`` holds against the same count); of a conv's image
      it may leave out what no window reaches;
    - it writes each result once.

    A kernel holding a stacked linear, a flash attention, an outlier quantize
    or a sparse GEMM is left out, because its sizes are not in the graph
    fusion received: an outlier CSR is cut per K slice and sized by its
    outlier share; so is a kernel in a ``cond`` branch.
    """
    failures = []
    for kernel in run.kernels:
        ops = kernel["ops"]
        unsized = [op for op in ops if op_kind(run, op) in UNSIZED_OPS]
        if unsized or any(_is_sparse_gemm(run, op) for op in ops):
            continue
        name = kernel["name"]
        least, most, want_written = expected_traffic(run, kernel)
        if any(op_kind(run, op) in CONV_OPS for op in ops):
            least = 0
        if kernel["steps"] > 1:
            most = math.inf
        read, written = run.traffic.get(name, (0, 0))
        if not least <= read <= most:
            failures.append(
                f"{name}: DRAM read {read} B in {kernel['steps']} steps, the "
                f"grouping implies {least} to {most} B"
            )
        if written != want_written:
            failures.append(
                f"{name}: DRAM write {written} B, the grouping implies "
                f"{want_written} B"
            )
    return failures


def assert_pattern(run, merged=ALL, refused=None, no_host_copy=False):
    """Checks a stage compiled without prices, and fails with all that is
    wrong: the merges that a test expects, that every other one was made or
    refused by a rule, and what each kernel loads and stores.

    Args:
        run: The ``Record``.
        merged: The ops that share one kernel: their names, ``ALL`` for every
            op that computes, ``TAIL`` for the matrix op and all behind it;
            None if the test expects none.
        refused: ``(check, phrase)`` of a merge that has to be refused.
        no_host_copy: Whether a kernel has to do every slice, permute and pad;
            one whose value the graph returns may stay with the CPU.
    """
    failures = []
    if merged is not None:
        named = {ALL: compute_ops, TAIL: tail_ops}
        ops = named[merged](run) if isinstance(merged, str) else list(merged)
        if one_kernel(run, ops) is None:
            found = [kernel["ops"] for kernel in run.kernels]
            failures.append(f"{ops} are not one kernel: {found}")
    if refused is not None and not refusals(run, *refused):
        failures.append(f"no merge refused by {refused}: {run.refused}")
    if no_host_copy:
        copied = {
            name: moved
            for name, moved in host_copies(run).items()
            if name not in run.graph.results
        }
        if copied:
            failures.append(f"the CPU copies (read, written): {copied}")
    failures += [f"never tried: {pair}" for pair in untried_pairs(run)]
    by_price = refusals(run, COST_CHECK)
    failures += [f"refused by its price: {entry}" for entry in by_price]
    failures += dram_failures(run)
    assert not failures, "\n".join(failures)
