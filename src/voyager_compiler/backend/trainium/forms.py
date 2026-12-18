"""What Trainium builds: its registry of every op and instruction an
engine runs, and its instruction forms, the NKI instructions that do the
work of several aten or ``quantized_ops`` ops.

Each registry entry (``Entry``) is declared by ``builds`` on the writer
method or the builder that builds it, so the registry lists exactly what
is built: ``hardware.unit_of`` sends an op that computes and that no entry
takes to the host program, naming what is missing, and the planner reads
what an entry holds while written (``holds``) and the longest row it
takes (``row_limit``).  ``TrainiumConfig`` imports the writer and the
builders, so the registry is full before any planning starts.

The role each op plays in a form follows.

A ``Form`` is a chain of ops, each checked by an ``OpMatcher``, and the
roles of its instruction: the op each operator role applies, the argument
of an op each operand role reads, and the op whose value each result role
writes.  Trainium's planner joins the ops of a chain one form makes into
one pass (``plan.TrainiumPlanner``) and records the form on the kernel's
plan (``KernelPlan.forms``).  The GEMM and flash-attention builders write
``MATMUL_ACCUMULATE_FORM`` and ``SCALED_IDENTITY_FORM`` themselves.
"""

from dataclasses import dataclass

import torch
from torch.fx import Node

from voyager_compiler.codegen.node_info import op_name
from voyager_compiler.shape_prop import get_arg_value

# The names of the forms, each the NKI instruction it is.
TENSOR_SCALAR = "tensor_scalar"
TENSOR_SCALAR_REDUCE = "tensor_scalar_reduce"
ACTIVATION_REDUCE = "activation_reduce"

# The ops an engine's ALU operator computes, on their operands in order.
ALU_OPS = ("add", "sub", "mul", "maximum")


def _overloads(name):
    """Every overload of op ``name``, in ``aten`` and ``quantized_ops``."""
    overloads = []
    for library in (torch.ops.aten, torch.ops.quantized_ops):
        packet = getattr(library, name, None)
        if packet is not None:
            overloads += [getattr(packet, o) for o in packet.overloads()]
    return tuple(overloads)


class OpMatcher:
    """One op of a form: its targets and a check of its operands.

    Args:
        *ops: The op names it matches, every overload of each, in ``aten``
            and ``quantized_ops``.
        predicate: A check of the op node, e.g. of its operands; ``None``
            for none.
        keeps_input: Whether the op's input, the op before it in the chain,
            is read outside the instruction too, so the instruction writes
            it as a result: the tile a reduction an instruction makes of
            the tile it stores reads.
    """

    def __init__(self, *ops, predicate=None, keeps_input=False):
        self.targets = tuple(t for op in ops for t in _overloads(op))
        self.predicate = predicate
        self.keeps_input = keeps_input

    def matches(self, node):
        """Whether ``node`` is one of the ops and passes the check."""
        if node.target not in self.targets:
            return False
        return self.predicate is None or self.predicate(node)


@dataclass(frozen=True)
class Form:
    """One NKI instruction doing the work of a chain of ops.

    Attributes:
        name: The instruction (``TENSOR_SCALAR``, ...).
        engine: The engine that runs it.
        size: The number of ops in the chain.
        operators: ``(role, position)`` of each operator role: the op of
            the chain whose target the role applies.
        operands: ``(role, position, argument)`` of each operand role: the
            argument, by schema keyword, of the op the role reads.
        results: ``(role, position)`` of each result role: the op whose
            value the role writes.
        matchers: The ``OpMatcher`` of each op, which the planner matches
            a pass's ops by; empty for a form only a builder writes.
    """

    name: str
    engine: str
    size: int
    operators: tuple
    operands: tuple
    results: tuple
    matchers: tuple = ()


def _unscaled(node):
    """Whether ``node`` does not scale its second operand (an ``add`` or
    ``sub``'s ``alpha``)."""
    return node.kwargs.get("alpha", 1) == 1


def _by_column(node):
    """Whether ``node`` takes a tile by a column of one value per row of it:
    ``tile <op> column``; false when either shape is not known."""
    tile, column = node.args[:2]
    return (
        _unscaled(node)
        and isinstance(tile, Node)
        and isinstance(column, Node)
        and hasattr(tile, "shape")
        and hasattr(column, "shape")
        and tuple(column.shape) == (*tile.shape[:-1], 1)
    )


def _by_constant(node):
    """Whether ``node`` takes a tile by a constant: ``tile <op> constant``."""
    return _unscaled(node) and isinstance(node.args[1], (int, float))


def _row_reduction(node):
    """Whether ``node`` reduces each row of its operand: its last dim,
    kept; false when its operand's shape is not known."""
    if not hasattr(node.args[0], "shape"):
        return False
    last = len(node.args[0].shape) - 1
    dims = list(get_arg_value(node, 1, "dim", []))
    return dims in ([-1], [last]) and get_arg_value(node, 2, "keepdim", False)


# Each row of the tile the instruction stores, reduced as it stores it.
ROW_MAX_OR_SUM = OpMatcher(
    "amax", "sum", predicate=_row_reduction, keeps_input=True
)

# VectorE's ``tensor_scalar`` with two operators, e.g. a softmax's bias
# ``-max(old max, new max)``: ``maximum`` by a column, then ``mul`` by -1.
TENSOR_SCALAR_FORM = Form(
    TENSOR_SCALAR,
    "vector",
    2,
    operators=(("op0", 0), ("op1", 1)),
    operands=(
        ("data", 0, "input"),
        ("operand0", 0, "other"),
        ("operand1", 1, "other"),
    ),
    results=(("dst", 1),),
    matchers=(
        OpMatcher(*ALU_OPS, predicate=_by_column),
        OpMatcher(*ALU_OPS, predicate=_by_constant),
    ),
)
# ``tensor_scalar_reduce``: a tile by a constant, then each row of the
# result as stored reduced, e.g. scores copied out of PSUM scaled, with
# their row max.  A result stored in another type is cast first.
TENSOR_SCALAR_REDUCE_CAST_FORM = Form(
    TENSOR_SCALAR_REDUCE,
    "vector",
    3,
    operators=(("op0", 0), ("reduce_op", 2)),
    operands=(("data", 0, "input"), ("operand0", 0, "other")),
    results=(("dst", 1), ("reduce_res", 2)),
    matchers=(
        OpMatcher(*ALU_OPS, predicate=_by_constant),
        OpMatcher("_to_copy"),
        ROW_MAX_OR_SUM,
    ),
)
TENSOR_SCALAR_REDUCE_FORM = Form(
    TENSOR_SCALAR_REDUCE,
    "vector",
    2,
    operators=(("op0", 0), ("reduce_op", 1)),
    operands=(("data", 0, "input"), ("operand0", 0, "other")),
    results=(("dst", 0), ("reduce_res", 1)),
    matchers=(OpMatcher(*ALU_OPS, predicate=_by_constant), ROW_MAX_OR_SUM),
)
# ScalarE's ``activation`` with a ``reduce_op``: ``exp(tile + column)`` and
# each row of it summed, e.g. a softmax's exponentials with their row sums.
ACTIVATION_REDUCE_FORM = Form(
    ACTIVATION_REDUCE,
    "scalar",
    3,
    operators=(("function", 1), ("reduce_op", 2)),
    operands=(("data", 0, "input"), ("bias", 0, "other")),
    results=(("dst", 1), ("reduce_res", 2)),
    matchers=(
        OpMatcher("add", predicate=_by_column),
        OpMatcher("exp"),
        OpMatcher("sum", predicate=_row_reduction, keeps_input=True),
    ),
)
# The forms the planner matches a pass's ops against, the earlier first
# where two match.
FORMS = (
    TENSOR_SCALAR_FORM,
    TENSOR_SCALAR_REDUCE_CAST_FORM,
    TENSOR_SCALAR_REDUCE_FORM,
    ACTIVATION_REDUCE_FORM,
)
# The engine running each form, by name.
FORM_ENGINES = {form.name: form.engine for form in FORMS}

# What a registry entry builds: an op of an elementwise chain, a row op, a
# reduction, a select, or a class of op with a builder of its own.
CHAIN_OP = "chain op"
ROW_OP = "row op"
REDUCTION = "reduction"
SELECT = "select"
OP_CLASS = "op class"


@dataclass(frozen=True)
class Entry:
    """One thing Trainium builds, declared on what builds it (``builds``).

    Attributes:
        kind: ``CHAIN_OP``, ``ROW_OP``, ``REDUCTION``, ``SELECT`` or
            ``OP_CLASS``.
        names: The op names (``op_name``) it takes.
        builder: The qualified name of the writer method or builder that
            builds it.
        accepts: ``accepts(op)``, whether it builds this op of its names
            (its arguments, dtypes, dims); ``None`` for every one.
        holds: The float32 values the writer holds while it writes the op,
            beside its operands and result.
        row_limit: The longest row of the op one instruction takes,
            ``None`` for no limit beyond SBUF's.
    """

    kind: str
    names: tuple
    builder: str
    accepts: object = None
    holds: int = 0
    row_limit: int = None

    def takes(self, op):
        """Whether the entry builds ``op``, one of its names."""
        return self.accepts is None or self.accepts(op)


_ENTRIES = {}


def builds(kind, *names, accepts=None, holds=0, row_limit=None):
    """Declare that the function it decorates, a writer method or a
    builder, builds the ops ``names`` (``Entry``); the function is
    returned as it is."""

    def register(builder):
        entry = Entry(
            kind, names, builder.__qualname__, accepts, holds, row_limit
        )
        for name in names:
            _ENTRIES.setdefault(name, []).append(entry)
        return builder

    return register


def entry_of(op):
    """The first ``Entry`` that builds ``op``, or ``None`` for an op
    Trainium builds no way."""
    return next((e for e in _ENTRIES.get(op_name(op), ()) if e.takes(op)), None)
