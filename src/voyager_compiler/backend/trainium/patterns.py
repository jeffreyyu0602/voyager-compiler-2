"""Trainium's instruction forms: the NKI instructions that do the work of
several aten or ``quantized_ops`` ops, and the role each op plays in one.

A ``Form`` is a chain of ops, each checked by an ``OpMatcher``, and the
roles of its instruction: the op each operator role applies, the argument
of an op each operand role reads, and the op whose value each result role
writes.  Trainium's planner joins the ops of a chain one form makes into
one pass (``plan.TrainiumPlanner``); the pass's builder finds the form
again from the pass's ops (``pass_form``) and records it on the ops it
traces (``bufferize.layouts.instruction``).  The GEMM and flash-attention
builders write ``MATMUL_ACCUMULATE_FORM`` and ``SCALED_IDENTITY_FORM``
themselves.
"""

from dataclasses import dataclass

import torch
from torch.fx import Node

from voyager_compiler.codegen.node_info import is_nop
from voyager_compiler.shape_prop import get_arg_value

# The names of the forms, each the NKI instruction it is.
TENSOR_SCALAR = "tensor_scalar"
TENSOR_SCALAR_REDUCE = "tensor_scalar_reduce"
ACTIVATION_REDUCE = "activation_reduce"
MATMUL_ACCUMULATE = "matmul_accumulate"
SCALED_IDENTITY = "scaled_identity"

# The ops an engine's ALU operator computes, on their operands in order.
ALU_OPS = ("add", "sub", "mul", "maximum")
# The arguments of a GEMM the writer reads, by schema keyword: a
# ``matmul_accumulate``'s operand roles of its matmul.
MATMUL_ARGUMENTS = (
    "input",
    "weight",
    "other",
    "bias",
    "layout",
    "input_scale",
    "weight_scale",
    "block_size",
    "input_code",
    "weight_code",
)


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
# ``nc_matmul`` or ``nc_matmul_mx`` with ``accumulate``: a K-major or MX
# GEMM's product added to the PSUM partial sum it writes (``product +
# partial``), e.g. a split reduction's later steps, or a mask added onto
# scores by a matmul through an identity.  Its builders write it.
MATMUL_ACCUMULATE_FORM = Form(
    MATMUL_ACCUMULATE,
    "tensor",
    2,
    operators=(("matmul", 0),),
    operands=tuple((name, 0, name) for name in MATMUL_ARGUMENTS)
    + (("partial", 1, "other"),),
    results=(("dst", 1),),
)
# An identity scaled by a constant, made by GpSimd's ``affine_select``
# keeping the diagonal of a ``memset`` of the constant, e.g. the one a mask
# is added onto scores in PSUM through.  The flash attention writes it.
SCALED_IDENTITY_FORM = Form(
    SCALED_IDENTITY,
    "gpsimd",
    2,
    operators=(),
    operands=(("scale", 1, "other"),),
    results=(("dst", 1),),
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
FORM_ENGINES = {
    form.name: form.engine
    for form in FORMS + (MATMUL_ACCUMULATE_FORM, SCALED_IDENTITY_FORM)
}


def _stamp_tile_shapes(kernel_pass):
    """Give each node of ``kernel_pass``'s graph that has none the shape of
    its value on the pass's tiles (``.shape``), as the planner's matchers
    read it on the kernel's nodes: a placeholder its spec's tile, a
    ``Window``'s sizes, a whole input none; an op its value's on meta
    tensors of those shapes.  A node whose shape cannot be had keeps
    none."""
    values = {}
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    for node, entry in zip(placeholders, kernel_pass.in_specs):
        spec = getattr(entry, "spec", entry)
        sizes = getattr(entry, "sizes", None) or getattr(
            spec, "tile_sizes", None
        )
        if sizes is None or getattr(spec, "dtype", None) is None:
            continue
        values[node] = torch.empty(
            tuple(sizes), dtype=spec.dtype, device="meta"
        )
    for node in kernel_pass.graph.nodes:
        if node.op != "call_function" or node in values:
            continue
        operands = node.all_input_nodes
        if not all(n in values for n in operands):
            continue

        def value(arg):
            return values[arg] if isinstance(arg, Node) else arg

        try:
            values[node] = node.target(
                *torch.fx.node.map_aggregate(node.args, value),
                **torch.fx.node.map_aggregate(node.kwargs, value),
            )
        except (NotImplementedError, RuntimeError):
            # An op the meta device does not run keeps no shape.
            continue
    for node, value in values.items():
        if not hasattr(node, "shape") and isinstance(value, torch.Tensor):
            node.shape = value.shape


def pass_form(kernel_pass):
    """Which of ``FORMS`` are the ops of ``kernel_pass`` one instruction
    of?  The form whose chain its ops other than views make, in order,
    each passing its ``OpMatcher``: the form the planner joined them by
    (``TrainiumPlanner``), its matchers reading each node's shape on the
    pass's tiles (``_stamp_tile_shapes``); ``None`` for a pass of no
    form's chain."""
    _stamp_tile_shapes(kernel_pass)
    chain = [
        node
        for node in kernel_pass.graph.nodes
        if node.op == "call_function" and not is_nop(node)
    ]
    for form in FORMS:
        if len(chain) == form.size and all(
            matcher.matches(op) for matcher, op in zip(form.matchers, chain)
        ):
            return form
    return None
