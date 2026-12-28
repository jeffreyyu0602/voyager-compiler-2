"""The decision of how each constant is stored.

A backend's layout pass (``Backend.transform``) has each op read its operands
in one order.  It rearranges no constant: an op reading a constant in another
form reads it through a view (``constant_view``), and
``decide_stored_layouts`` then decides, from every op reading it across the
stages of a program, the one form each constant is stored in.
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.node_info import (
    MATRIX_OPS,
    commutes_with_views,
    is_nop,
    is_per_tensor_qdq,
    is_reshape_op,
    last_two_swapped,
)
from voyager_compiler.codegen.shared_weights import StoredWeights
from voyager_compiler.export_utils import (
    create_getattr_from_value,
    derived_producer,
)
from voyager_compiler.shape_prop import (
    fetch_attr,
    get_arg_value,
    propagate_shape,
    state_buffers,
)

logger = logging.getLogger(__name__)

__all__ = [
    "STORED_AS",
    "constant_view",
    "decide_stored_layouts",
    "eliminate_reshape_with_no_effect",
]

# The ``meta`` key of a view a layout pass reads a constant through: the
# name the constant takes stored in the view's form (``constant_view``).
STORED_AS = "stored_as"


def _elementwise_operand(node: Node, rank: int) -> Optional[Node]:
    """Which operand does ``node`` compute each result element from, the
    operand's element at the same position alone, when it holds the
    run's tensor of rank ``rank``?  Its one operand of more than one
    element, when ``node`` is an ATen pointwise op (``commutes_with_views``)
    whose other operands each hold one element in at most ``rank`` dims, so
    they broadcast onto any layout of that tensor alike, or a per-tensor
    quantize or dequantize (``is_per_tensor_qdq``).  None for any other op,
    and for one whose other operands hold more than one element, which it
    reads by position."""
    if not isinstance(getattr(node, "value", None), torch.Tensor):
        return None
    if is_per_tensor_qdq(node):
        return node.args[0]
    if not commutes_with_views(node):
        return None
    operands = [n for n in node.all_input_nodes if n.value.numel() > 1]
    if len(operands) != 1 or any(
        n.value.ndim > rank
        for n in node.all_input_nodes
        if n is not operands[0]
    ):
        return None
    return operands[0]


def _run_from(node: Node, rank: int) -> List[Node]:
    """The run of ops that starts at ``node``, a ``permute``: each next op
    is the one reader of the op before it, and is a ``permute``, an op that
    moves no element (``is_nop``) or one computing each element from its
    operand's element alone (``_elementwise_operand``).  Only the run's last
    op may have other readers."""
    run = [node]
    while len(run[-1].users) == 1:
        reader = next(iter(run[-1].users))
        if not (
            is_reshape_op(reader)
            or is_nop(reader)
            or _elementwise_operand(reader, rank) is run[-1]
        ):
            break
        run.append(reader)
    return run


def eliminate_reshape_with_no_effect(model: GraphModule):
    """Replace each run of reshapes and permutes that leaves every element
    where it was by one ``reshape``, taking the elementwise ops on the run
    onto its input.

    A run starts at a ``permute`` (``_run_from``) and may pass through ops
    that compute each element from their operand's element alone
    (``_elementwise_operand``), which move no element.  Its other ops are
    replayed on a tensor of element indices, and the longest start of the
    run after which every index is where it was is replaced: its
    elementwise ops read the run's input in order, and a ``reshape`` to the
    shape the run ends at follows the last of them when the shapes differ.

    Args:
        model: The graph, its values propagated; rewritten in place.

    Returns:
        ``model``.
    """
    graph = model.graph
    deleted_nodes = set()
    for node in list(graph.nodes):
        if not is_reshape_op(node) or node in deleted_nodes:
            continue
        # A view of a constant asks for the constant stored in its form.
        if STORED_AS in node.meta:
            continue

        input_node = node.all_input_nodes[0]
        group = _run_from(node, input_node.value.ndim)
        if len(group) <= 1:
            continue

        orig_x = torch.arange(input_node.value.numel(), dtype=torch.int32)
        x = orig_x.reshape(input_node.value.shape)
        last_valid_idx = -1
        for i, gn in enumerate(group):
            if is_reshape_op(gn) or is_nop(gn):
                args = torch.fx.graph.map_arg(gn.args, lambda n: x)
                x = gn.target(*args, **gn.kwargs)
            if torch.equal(x.reshape(-1), orig_x):
                last_valid_idx = i
        del group[last_valid_idx + 1 :]

        if len(group) <= 1:
            continue

        logger.debug(f"Eliminating reshape group: {[n.name for n in group]}")

        last = group[-1]
        output_shape = last.value.shape
        readers = list(last.users)
        result = input_node
        moves = []
        for previous, gn in zip([input_node, *group], group):
            if is_reshape_op(gn) or is_nop(gn):
                moves.append(gn)
                continue
            gn.replace_input_with(previous, result)
            propagate_shape(gn, model)
            result = gn

        if result.value.shape != output_shape:
            # An input read before the run starts may be a placeholder,
            # which every op follows.
            anchor = (
                graph.inserting_before(node)
                if result is input_node
                else graph.inserting_after(result)
            )
            with anchor:
                reshape_node = graph.call_function(
                    torch.ops.aten.reshape.default, (result, output_shape)
                )
            propagate_shape(reshape_node)
            reshape_node.meta["dtype"] = last.meta.get("dtype")
            result = reshape_node

        for reader in readers:
            reader.replace_input_with(last, result)

        for n in reversed(moves):
            graph.erase_node(n)
            deleted_nodes.add(n)

    model.graph.lint()
    model.graph.eliminate_dead_code()
    model.recompile()
    return model


def relaid_tensor(t: torch.Tensor, shape, dims) -> torch.Tensor:
    """``t`` viewed at ``shape``, then permuted by ``dims``."""
    return t.reshape(shape).permute(dims)


# ---------------------------------------------------------------------------
# The stored layout of each constant
# ---------------------------------------------------------------------------


def constant_view(
    model: GraphModule,
    constant: Node,
    shape,
    dims,
    name: str,
    named_after_constant: bool = True,
) -> Node:
    """``constant`` read in another form, which ``decide_stored_layouts``
    later stores it in or leaves to the reader: a ``reshape`` to ``shape``
    when that differs from its own (a rank-up), then a ``permute`` by
    ``dims``, each marked ``STORED_AS`` ``name``, the name the constant
    stored in this form takes.

    Args:
        model: The graph module holding ``constant``.
        constant: A constant's ``get_attr``.
        shape: The shape it is regrouped to before the permute.
        dims: The permute's dims.
        name: The name of the constant stored in this form.
        named_after_constant: Name the view's nodes after ``name``
            (``<name>_reshape``, ``<name>_permute``), so they take no name
            from the graph's own reshapes and permutes; False gives them
            the names a ``permute`` op of the graph takes, for a view the
            reader may keep reading through.

    Returns:
        The ``permute``.
    """
    graph = model.graph
    view = constant
    steps = []
    if tuple(shape) != tuple(constant.shape):
        steps.append((torch.ops.aten.reshape.default, list(shape), "reshape"))
    steps.append((torch.ops.aten.permute.default, list(dims), "permute"))
    for target, arg, kind in steps:
        node_name = f"{name}_{kind}" if named_after_constant else None
        with graph.inserting_after(view):
            view = graph.create_node(
                "call_function", target, (view, arg), name=node_name
            )
        view.meta["dtype"] = constant.meta.get("dtype")
        view.meta[STORED_AS] = name
        propagate_shape(view, model)
    return view


class _Reader:
    """An op reading a constant of a graph, and how.

    Attributes:
        graph: The graph module.
        constant: The constant's ``get_attr``.
        view: The last view of a ``constant_view`` the op reads it through;
            None when it reads the constant as it is.
        form: The form the op reads: ``(shape, dims)`` of that view, None
            for the constant as it is.
        op: The reading op.
        rows: How many rows ``op`` multiplies, for a GEMM that reads the
            constant as its weight or the weight's scale, which its load may
            transpose (``_rows_multiplied``); None for any other op.
        is_scale: Whether ``op`` is a GEMM of a backend's own library that
            reads the constant as its weight's scale alone.
    """

    def __init__(self, graph, constant, view, op):
        self.graph = graph
        self.constant = constant
        self.view = view
        self.op = op
        self.form = None if view is None else _view_form(constant, view)
        operand = constant if view is None else view
        self.rows = _rows_multiplied(op, operand)
        self.is_scale = _read_as(op, operand) == {"weight_scale"}


def _read_as(op: Node, value: Node) -> set:
    """The names of the operands ``op`` reads ``value`` as, for a GEMM of a
    backend's own library (``register_matrix_op``); empty for any other op."""
    if op.target not in MATRIX_OPS:
        return set()
    names = [a.name for a in op.target._schema.arguments]
    operands = {**dict(zip(names, op.args)), **op.kwargs}
    return {name for name, operand in operands.items() if operand is value}


def _rows_multiplied(op: Node, weight: Node) -> Optional[int]:
    """How many rows GEMM ``op`` multiplies with ``weight``: a GEMM of a
    backend's own library (``register_matrix_op``) that reads it as its weight
    or the weight's scale, or a product that is only summed over the last dim.
    None for any other op or operand."""
    if op.target in MATRIX_OPS:
        if not _read_as(op, weight) <= {"weight", "weight_scale"}:
            return None
        order = MATRIX_OPS[op.target].result
        return op.shape[order.index("r") - len(order)]
    if op.target is not torch.ops.aten.mul.Tensor or len(op.users) != 1:
        return None
    (total,) = op.users
    if (
        total.target is not torch.ops.aten.sum.dim_IntList
        or get_arg_value(total, 1, "dim") != [-1]
        or len(weight.shape) < 2
    ):
        return None
    # Each row takes every element of the weight once.
    return op.value.numel() // weight.value.numel()


def _view_form(constant: Node, view: Node):
    """``(shape, dims)`` of the ``constant_view`` ending at ``view``."""
    shape = tuple(constant.shape)
    if view.args[0] is not constant:
        shape = tuple(view.args[0].args[1])
    return shape, tuple(view.args[1])


def _readers(graph: GraphModule, constant: Node) -> List[_Reader]:
    """Every op of ``graph`` reading ``constant``, through a
    ``constant_view`` or as it is."""
    readers = []
    pending = [(constant, None)]
    while pending:
        node, view = pending.pop()
        for user in list(node.users):
            if STORED_AS in user.meta:
                pending.append((user, user))
            else:
                readers.append(_Reader(graph, constant, view, user))
    return readers


def _form_by_block(reader: _Reader):
    """The form in which the scale ``reader``'s GEMM reads lies block by block,
    ``[blocks, N]``: the form it reads, or that with the last two dims
    swapped."""
    if MATRIX_OPS[reader.op.target].weight == "kn":
        return reader.form
    shape = tuple(reader.constant.shape)
    own = shape, tuple(range(len(shape)))
    shape, dims = reader.form or own
    swapped = shape, (*dims[:-2], dims[-1], dims[-2])
    return None if swapped == own else swapped


def _stored_form(readers: List[_Reader], transposing_loads: bool):
    """The form a constant is stored in, from what ``readers`` read: the
    one form every reader reads; else, where the GEMMs of one row read one
    form and the others another, that of one row's, which reads the
    whole constant for that row; else the constant as it is (None).

    Under ``transposing_loads`` a weight's block scale that only GEMMs read
    is stored ``[blocks, N]``, whichever way each reads it: a tile that cuts
    ``K`` holds few blocks of many features, so its load reads long runs."""
    forms = {reader.form for reader in readers}
    if transposing_loads and all(reader.is_scale for reader in readers):
        forms = {_form_by_block(reader) for reader in readers}
    if len(forms) == 1:
        return next(iter(forms))
    gemms = [reader for reader in readers if reader.rows is not None]
    one_row = {reader.form for reader in gemms if reader.rows == 1}
    several = {reader.form for reader in gemms if reader.rows > 1}
    if len(one_row) == 1 and len(several) == 1 and one_row != several:
        return next(iter(one_row))
    return None


def _relative_dims(stored, wanted, rank: int) -> Optional[Tuple[int, ...]]:
    """The permute that turns a constant stored in form ``stored`` into
    form ``wanted``, for two forms that only permute it; None when either
    regroups it."""
    identity = tuple(range(rank))
    held = identity if stored is None else stored[1]
    want = identity if wanted is None else wanted[1]
    if len(held) != rank or len(want) != rank:
        return None
    return tuple(held.index(axis) for axis in want)


def decide_stored_layouts(
    graphs: Sequence[GraphModule],
    stored: StoredWeights,
    transposing_loads: bool,
) -> None:
    """Decide how each constant of ``graphs`` is stored, from the forms all
    the ops reading it ask for (``constant_view``), and store it so, once,
    in place.

    A constant is the same tensor in every graph that holds it
    (``StoredWeights.constant_key``).  It is stored in the form every op
    reading it reads; where GEMMs of one row read one form and the others
    another, in that of one row's; a weight's block scale ``[blocks, N]``
    (``_stored_form``); else as it is.  An op reading the form
    stored reads it as it is; under ``transposing_loads``, a GEMM reading
    another form as its weight or the weight's scale reads the stored tensor
    through a transpose of its last two dims, which its load does; any other
    op reads a copy of its own form, made once.  A constant the program decided
    before (``StoredWeights.layouts``) keeps its form, so a graph lowered later
    stores nothing anew.  State buffers keep their form.

    Args:
        graphs: The graphs of one program, each lowered up to the layout
            decision; rewritten in place.
        stored: The program's record, whose ``layouts`` takes each
            constant's form.
        transposing_loads: The target's GEMM loads may transpose a weight
            (``Backend.transposing_weight_loads``); False gives each GEMM
            reading a form not stored a copy of its own form.
    """
    groups: Dict[object, list] = {}
    for graph in graphs:
        written = state_buffers(graph)
        for node in list(graph.graph.find_nodes(op="get_attr")):
            value = fetch_attr(graph, node.target)
            if node.target in written or not isinstance(value, torch.Tensor):
                continue
            key = stored.constant_key(graph, node)
            groups.setdefault(node if key is None else key, []).append(
                (graph, node)
            )
    for key, constants in groups.items():
        readers = [r for g, node in constants for r in _readers(g, node)]
        if key in stored.layouts:
            form = stored.layouts[key]
        else:
            form = _stored_form(readers, transposing_loads)
            if not isinstance(key, Node):
                stored.layouts[key] = form
        _store(readers, form, stored, transposing_loads)
        _erase_unread(readers)
    for graph in graphs:
        graph.graph.lint()
        graph.recompile()


def _store(
    readers: List[_Reader],
    form,
    stored: StoredWeights,
    transposing_loads: bool,
) -> None:
    """Point each of ``readers``, the readers of one constant, at it
    stored in ``form`` (``decide_stored_layouts``, which says what
    ``transposing_loads`` means).  A form the program holds already
    (``StoredWeights.held_tensor``) is that tensor; any other is made
    once."""
    copies = {}
    held = {}

    def holder(reader, wanted):
        """The node of ``reader``'s graph holding the constant in form
        ``wanted``, made once per graph and constant."""
        constant = reader.constant
        if wanted is None:
            return constant
        node = held.get((constant, wanted))
        if node is not None:
            return node
        graph = reader.graph
        producer = derived_producer(constant, relaid_tensor, *wanted)
        if wanted not in copies:
            copies[wanted] = stored.held_tensor(producer)
        if copies[wanted] is None:
            value = fetch_attr(graph, constant.target)
            copies[wanted] = relaid_tensor(value, *wanted).contiguous()
        names = [r.view.meta[STORED_AS] for r in readers if r.form == wanted]
        with graph.graph.inserting_after(constant):
            node = create_getattr_from_value(
                graph,
                graph.graph,
                names[0] if names else constant.name + "_stored",
                copies[wanted],
                producer,
                copy=False,
            )
        node.meta["dtype"] = constant.meta.get("dtype")
        propagate_shape(node, graph)
        held[(constant, wanted)] = node
        return node

    transposes = {}
    for reader in readers:
        operand = reader.constant if reader.view is None else reader.view
        rank = len(reader.constant.shape)
        dims = _relative_dims(form, reader.form, rank)
        if reader.form == form:
            source = holder(reader, form)
        elif (
            reader.rows is None
            or not transposing_loads
            or dims != tuple(last_two_swapped(rank))
        ):
            source = holder(reader, reader.form)
        elif form is None:
            # The constant stays as it is: the GEMM reads it through the
            # view it asked for, which its load transposes.
            for node in _view_nodes(reader):
                node.meta.pop(STORED_AS, None)
            continue
        else:
            stored_node = holder(reader, form)
            source = transposes.get(stored_node)
            if source is None:
                graph = reader.graph
                with graph.graph.inserting_after(stored_node):
                    source = graph.graph.call_function(
                        torch.ops.aten.permute.default, (stored_node, dims)
                    )
                source.meta["dtype"] = stored_node.meta.get("dtype")
                propagate_shape(source, graph)
                transposes[stored_node] = source
        reader.op.replace_input_with(operand, source)


def _view_nodes(reader: _Reader) -> List[Node]:
    """The nodes of the ``constant_view`` ``reader`` reads through, the
    last first."""
    nodes = [reader.view]
    while nodes[-1].args[0] is not reader.constant:
        nodes.append(nodes[-1].args[0])
    return nodes


def _erase_unread(readers: List[_Reader]) -> None:
    """Erase the views and constants of ``readers`` no op reads any more,
    and drop a constant no ``get_attr`` of its graph reads from the graph
    module (``drop_constant``)."""
    erased = set()
    # Readers can share a view, so all are walked before a node goes.
    views = [[] if r.view is None else _view_nodes(r) for r in readers]
    for reader, nodes in zip(readers, views):
        for node in [*nodes, reader.constant]:
            if node in erased or node.users:
                continue
            reader.graph.graph.erase_node(node)
            erased.add(node)
            if node is reader.constant:
                drop_constant(reader.graph, node.target)


def drop_constant(graph: GraphModule, target: str) -> None:
    """Delete ``graph``'s attribute ``target`` once no ``get_attr`` reads
    it, with each module on its path it leaves empty, so the graph holds
    the tensor no more and the module's name is free again for the nodes
    named after it (``rename_nodes_with_param_names``)."""
    if graph.graph.find_nodes(op="get_attr", target=target):
        return
    path, _, name = target.rpartition(".")
    owner = graph.get_submodule(path)
    delattr(owner, name)
    while path and _holds_nothing(graph.get_submodule(path)):
        path, _, name = path.rpartition(".")
        delattr(graph.get_submodule(path), name)


def _holds_nothing(module: torch.nn.Module) -> bool:
    """Whether ``module`` holds no parameter, buffer or submodule."""
    return not (module._parameters or module._buffers or module._modules)
