"""Lower a graph to the op set: core ATen plus the kept ops.

``transform()`` starts here.  Each ATen op outside core ATen, ``KEPT_OPS``
and the ops the backend wants whole is replaced, in place, by the core ATen
ops torch's default decomposition table traces it into
(``lowering_decompositions``), or, for an op that table leaves whole, torch's
reference decomposition of it (``torch._decomp.decomposition_table``: a
``linalg_vector_norm`` becomes a ``pow``, a ``sum`` and a ``pow``); a
transpose becomes a ``permute`` and a ``.to`` a ``_to_copy``.  What torch spells
in several ways gets one name (``_unify_spellings``): a ``view`` becomes a
``reshape``, so the lowered graph runs whatever the memory layout of its values.
An op that becomes a single op keeps its node, with its name and
metadata; the ops before it in its decomposition are inserted ahead of it.
An op that writes in place is left as it is.  A torch prim is outside the op
set too: the two a graph meets lower by the table
(``lowering_decompositions``).  An op that neither table lowers stays whole, and
the CPU runs it.  Every other node -- quantized ops, ``operator`` calls,
control flow -- is kept.

``restate_as_strided`` does for a model's ``as_strided`` what the lowering
does for its ``view``: it becomes the views that read the same elements on
any layout, or is refused when none do.
"""

import operator

import torch
from torch._decomp import decomposition_table as reference_decompositions
from torch._ops import OpOverload
from torch.fx import GraphModule

from voyager_compiler.codegen.aten_classifier import is_voyager_op
from voyager_compiler.export_utils import (
    are_patches,
    decompose_node,
    inverse_of_triangle,
    lowering_decompositions,
    rewrite_gemms,
    whole_factors,
    starts_with_a_number,
)
from voyager_compiler.shape_prop import (
    fetch_attr,
    get_arg_value,
    set_node_value,
)

_VIEW = torch.ops.aten.view.default
_RESHAPE = torch.ops.aten.reshape.default
_PAD = torch.ops.aten.constant_pad_nd.default
_UPSAMPLE = torch.ops.aten.upsample_nearest2d.vec
_PATCHES = torch.ops.aten.im2col.default
_AS_STRIDED = torch.ops.aten.as_strided.default
_RUNNING_PRODUCT = torch.ops.aten.cumprod.default
_TRIANGULAR_SOLVE = torch.ops.aten.linalg_solve_triangular.default
_SELECT = torch.ops.aten.select.int
_SOFTMAX_WITH_A_FLAG = torch.ops.aten._softmax.default
_POWER = torch.ops.aten.pow.Tensor_Scalar
_POWERS_WITH_AN_OP = {
    0.5: torch.ops.aten.sqrt.default,
    -0.5: torch.ops.aten.rsqrt.default,
    -1: torch.ops.aten.reciprocal.default,
}


def lower_to_core_aten(model: GraphModule, split=frozenset()) -> None:
    """Decompose each op of ``model`` outside Voyager's op set
    (``is_voyager_op``) into core ATen, in place, the ops of each graph a
    higher-order op takes (a ``cond`` branch, a ``while_loop`` body) too.

    Args:
        model: The graph module, its nodes' values propagated
            (``ShapeProp``); rewritten in place.
        split: The ops of ``OPTIONAL_OPS`` to decompose too: those the backend
            does not want whole.
    """
    _lower(model, split, dict(lowering_decompositions(split)))


def _is_view_of_pixels(node) -> bool:
    """Whether ``node`` repeats whole pixels, or cuts an image into patches."""
    if node.target is _PATCHES:
        return are_patches(*node.args[1:])
    if node.target is not _UPSAMPLE:
        return False
    image, *sizes = node.args
    return whole_factors(image.value.shape, *sizes) is not None


def _outside_op_set(graph, split) -> list:
    """The ``call_function`` nodes of ``graph`` outside Voyager's op set, those
    of an op in ``split``, the pads that crop a side, those that only move
    elements as a view and an ``expand`` do, and the arithmetic ops of a number
    and a tensor."""
    return [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and (
            node.target in split
            or not is_voyager_op(node.target)
            or starts_with_a_number(node.target, node.args)
            or (node.target is _PAD and min(node.args[1]) < 0)
            or _is_view_of_pixels(node)
        )
    ]


def _lower(model: GraphModule, split, table: dict) -> None:
    """``lower_to_core_aten`` with ``table``, this one lowering's own copy
    of the decomposition table (``lowering_decompositions``).  The reference
    decomposition of each op that needs one is added to it, so a later
    decomposition that holds the op traces it the same way."""
    graph = model.graph
    for node in list(graph.nodes):
        # A higher-order op's graph operands (a ``cond``'s branches, a
        # ``while_loop``'s body) hold ops of their own.
        for operand in node.all_input_nodes:
            if operand.op != "get_attr":
                continue
            subgraph = fetch_attr(model, operand.target)
            if isinstance(subgraph, GraphModule):
                _lower(subgraph, split, table)

    def is_known(target) -> bool:
        """Whether an op may stand in the graph, or a later round lowers
        it: no torch prim, and no function that is no op."""
        return target is operator.getitem or (
            isinstance(target, OpOverload)
            and (
                is_voyager_op(target)
                or target in table
                or target in reference_decompositions
            )
        )

    _sum_exponents(model)
    _invert_batches_once(model)
    # A decomposition may itself hold an op outside the op set, which the
    # next round lowers; a round that lowers nothing ends the loop.
    pending = _outside_op_set(graph, split)
    while pending:
        for node in pending:
            target = node.target
            by_reference = (
                target not in table and target in reference_decompositions
            )
            if by_reference:
                table[target] = reference_decompositions[target]
            decompose_node(model, node, table, is_known)
        left = _outside_op_set(graph, split)
        if {n.target for n in left} >= {n.target for n in pending}:
            break
        pending = left
    # Core ATen has a GEMM as ``bmm`` or ``mm``, which no unit takes.
    rewrite_gemms(model)
    _unify_spellings(graph)
    graph.lint()
    model.recompile()


def _sum_exponents(model: GraphModule) -> None:
    """Write each running product of ``exp(x)`` as the ``exp`` of the running
    sum of ``x``: a unit adds up a row at once, and rounds it once instead of
    at each factor."""

    def exp_of_sum(x, *args, **kwargs):
        return x.cumsum(*args, **kwargs).exp()

    for node in model.graph.find_nodes(
        op="call_function", target=_RUNNING_PRODUCT
    ):
        exp = node.args[0]
        if exp.target is not torch.ops.aten.exp.default:
            continue
        exponents = exp.args[0]
        if exponents.value.is_floating_point():
            node.update_arg(0, exponents)
            decompose_node(model, node, {_RUNNING_PRODUCT: exp_of_sum})


def _invert_batches_once(model: GraphModule) -> None:
    """Have the triangular solves whose matrices a model picks one by one out of
    a batch, as a loop over chunks does, read one inverse of the batch."""
    graph = model.graph
    picks = {}
    for node in graph.find_nodes(op="call_function", target=_TRIANGULAR_SOLVE):
        pick, options = node.args[0], node.kwargs
        if pick.target is not _SELECT or not options.get("left", True):
            continue
        batch, dim, place = pick.args
        rank, size = batch.value.dim(), batch.value.shape[-1]
        if dim % rank < rank - 2 and size > 1:
            key = batch, dim % rank, tuple(sorted(options.items()))
            picks.setdefault(key, {})[node] = place
    for (batch, dim, options), solves in picks.items():
        # An inverse that nobody reads is not worth its time.
        if len({*solves.values()}) < batch.value.shape[dim]:
            continue

        def inverse_of(a, _, *, upper, unitriangular=False, **left):
            return inverse_of_triangle(a, upper, unitriangular)

        with graph.inserting_before(next(iter(solves))):
            inverse = graph.call_function(
                _TRIANGULAR_SOLVE, (batch, batch), dict(options)
            )
        set_node_value(inverse, batch.value)
        decompose_node(model, inverse, {_TRIANGULAR_SOLVE: inverse_of})
        for node, place in solves.items():

            def multiply(a, b, place=place, **options):
                return a.select(dim, place) @ b

            node.update_arg(0, inverse)
            decompose_node(model, node, {_TRIANGULAR_SOLVE: multiply})


def _unify_spellings(graph) -> None:
    """Give each op of ``graph`` that torch spells in several ways the one that
    the passes and the planners know.

    A ``view`` is legal only for the memory layout its operand had when the
    model was traced, which no pass keeps and the accelerator does not have; a
    ``reshape`` gives the same values on any.  A training graph's ``_softmax``
    is the ``softmax`` of an inference graph, and a power can be a root or a
    reciprocal (``_POWERS_WITH_AN_OP``)."""
    for node in graph.nodes:
        if node.target is _VIEW:
            node.target = _RESHAPE
        elif node.target is _SOFTMAX_WITH_A_FLAG:
            source, dim, half_to_float = node.args
            dtype = [torch.float32] if half_to_float else []
            node.target = torch.ops.aten.softmax.int
            node.args = (source, dim, *dtype)
        elif node.target is _POWER:
            base, exponent = node.args
            named = _POWERS_WITH_AN_OP.get(exponent)
            if named is not None:
                node.target = named
                node.args = (base,)


def restate_as_strided(model: GraphModule) -> None:
    """Replace each ``as_strided`` of ``model``, and of the graphs it holds,
    by the ``reshape``, ``slice`` and ``permute`` that read the same
    elements of its operand (``_restate_as_strided``).

    It runs on a model's graph only, not inside ``lower_to_core_aten``,
    which bufferize also runs on a kernel's loop body: the ``as_strided`` a
    builder makes there (a conv's result restated at its tile's dense
    strides) restates a host tensor's strides and stays.

    Args:
        model: The graph module, its nodes' values propagated
            (``ShapeProp``); rewritten in place.

    Raises:
        NotImplementedError: An ``as_strided`` reads elements no views name
            (``_restate_as_strided``).
    """
    for graph_module in list(model.modules()):
        if not isinstance(graph_module, GraphModule):
            continue
        graph = graph_module.graph
        for node in graph.find_nodes(op="call_function", target=_AS_STRIDED):
            _restate_as_strided(graph_module, node)
        graph.lint()
        graph_module.recompile()


def _restate_as_strided(model: GraphModule, node) -> None:
    """Replace ``node``, an ``as_strided``, by the ``reshape``, ``slice``
    and ``permute`` that read the same elements of its operand.

    An ``as_strided`` addresses its operand's memory in the layout it had
    when the model was traced, which no pass keeps.  Over an operand that
    was contiguous, it reads elements the views can name when its dims,
    ordered from the largest stride to the smallest, are contiguous and
    span a run of the operand's elements: the run is a ``slice`` of the
    flattened operand (none when it is all of it), reshaped to those dims
    in that order, then permuted back to the ``as_strided``'s order (no
    ``permute`` when the order is already its own).  On a contiguous
    ``[8, 8]`` ``x``, ``x.as_strided((8, 8), (1, 8))`` is
    ``x.reshape(8, 8).permute(1, 0)``, and ``x.as_strided((4, 8), (8, 1),
    16)`` is ``x.reshape(64)[16:48].reshape(4, 8)``.

    Raises:
        NotImplementedError: ``node``'s operand was not contiguous, or
            ``node`` reads elements no such run gives (an overlap, a
            broadcast, a gap between rows), which no lowering builds.
    """
    operand = node.args[0]
    source = getattr(operand, "value", operand.meta.get("val"))
    size, stride = node.args[1:3]
    offset = get_arg_value(node, 3, "storage_offset")
    start = 0 if offset is None else offset - source.storage_offset()
    order = sorted(range(len(size)), key=lambda dim: -stride[dim])
    run = torch.empty_strided(size, stride, device="meta").permute(order)
    if not (
        source.is_contiguous()
        and run.is_contiguous()
        and 0 <= start <= source.numel() - run.numel()
    ):
        raise NotImplementedError(
            f"transform: {node.name}, an as_strided of sizes {list(size)}, "
            f"strides {list(stride)} and offset {offset} over a "
            f"{list(source.shape)} operand (contiguous: "
            f"{source.is_contiguous()}), reads no run of its operand's "
            "elements: not built"
        )
    inverse = sorted(range(len(order)), key=order.__getitem__)

    # Takes the ``as_strided``'s arguments; only the operand is read, the
    # rest being fixed above.
    def read_run(operand, *arguments, **keywords):
        if run.numel() != operand.numel():
            operand = operand.reshape(-1)[start : start + run.numel()]
        operand = operand.reshape(run.shape)
        if order == sorted(order):
            return operand
        return operand.permute(inverse)

    decompose_node(model, node, {_AS_STRIDED: read_run})
