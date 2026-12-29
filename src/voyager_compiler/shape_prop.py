"""Execute an FX graph and record each node's shape / dtype.

``ShapeProp`` walks a whole ``GraphModule``; ``propagate_shape`` is its
single-node twin, used by the passes that build nodes one at a time.  Both
resolve ``get_attr`` through ``fetch_attr`` and stamp their result with
``set_node_value``, so all four live together.  ``get_arg_value`` reads a
node's argument by position or keyword.

Lowering reads shapes and dtypes, never activation contents, so a pass
runs the graph on fake tensors: the callers fake the model inputs
(``fake_like``), an input-free generator (``arange``, ``full``,
``voyager.alloc``) is fake, and a node is real only when every input it
has is real -- a parameter, or a value computed from parameters alone,
which a pass may bake into a buffer.  Nothing past the fake frontier is
allocated, whatever its size.  A propagation given real inputs is a real
run (``materialized_values``): generators run for real and a constant the
folder deferred is computed from its producer and installed, so the
emitter's tensor dump and a numeric check see real values.
"""

import functools
import logging
import operator
from collections import Counter
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, List, Optional

import torch
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensor,
    FakeTensorMode,
)
from torch.fx import GraphModule
from torch.fx.graph import map_arg
from torch.fx.node import Node
from torch.utils._pytree import tree_flatten

logger = logging.getLogger(__name__)

__all__ = [
    "FULL_PRECISION_STATE",
    "FUNCTIONAL_WRITES",
    "OWNER",
    "RUN_TIME_WEIGHT_QUANTIZE",
    "SHARED_STATE_BUFFERS",
    "STATE_LAYOUTS",
    "ShapeProp",
    "buffers_written_by",
    "chooses_cache_format",
    "constant_value",
    "fake_like",
    "fetch_attr",
    "kv_cache_buffers",
    "kv_caches",
    "materialized_values",
    "propagate_shape",
    "read_buffers",
    "recorded_fake_mode",
    "run_op",
    "set_node_value",
    "share_state",
    "state_buffers",
    "viewed_root",
    "written_buffers",
    "written_operands",
]

# One mode for every fake value: fakes of two modes cannot meet in an op.
# ``allow_non_fake_inputs`` lets a fake operand combine with a real one, as
# happens whenever a tile of a real weight meets a fake activation.
_FAKE_MODE = FakeTensorMode(allow_non_fake_inputs=True)

_materialize = False


@contextmanager
def materialized_values():
    """Run everything for real inside the block: generators too, and the
    constants the folder deferred."""
    global _materialize
    saved, _materialize = _materialize, True
    try:
        yield
    finally:
        _materialize = saved


def fake_like(value):
    """A storage-free stand-in for a real tensor, of its shape, dtype and
    strides; a fake tensor or a non-tensor is returned as it is.  The
    callers that propagate a model's inputs fake them with this."""
    if isinstance(value, torch.Tensor) and not isinstance(value, FakeTensor):
        return _FAKE_MODE.from_tensor(value)
    return value


# What a fake tensor raises from an op whose result's shape depends on its
# operands' values: a boolean-mask ``index``, a ``nonzero``.
VALUE_DEPENDENT_SHAPE = (
    DataDependentOutputException,
    DynamicOutputShapeException,
)
_INDEX = torch.ops.aten.index.Tensor
_WHILE_LOOP = torch.ops.higher_order.while_loop
_COND = torch.ops.higher_order.cond
_HOPS = (_WHILE_LOOP, _COND)
_LOCAL_SCALAR = torch.ops.aten._local_scalar_dense.default


def run_op(fn, args, kwargs, fake_mode=_FAKE_MODE):
    """Call ``fn`` on ``args`` / ``kwargs`` and return its result.  An op
    with a tensor operand is called directly: real operands make a real
    result, and a fake one makes a fake result through its own dispatch,
    while any real tensor the op touches on the side (a module's enable
    flag, a parameter) stays real.  An op with no tensor operand is a
    generator and runs under ``fake_mode``, so its result is fake -- except
    inside ``materialized_values``, where everything runs for real.  A
    scalar read off a fake buffer (``_local_scalar_dense``, a bufferized
    nest's datapath-to-control boundary) is a zero of the buffer's dtype:
    no lowering decision reads it."""
    if fn is _LOCAL_SCALAR and isinstance(args[0], FakeTensor):
        return torch.zeros((), dtype=args[0].dtype).item()
    if _materialize or any(
        isinstance(t, torch.Tensor) for t in tree_flatten((args, kwargs))[0]
    ):
        return fn(*args, **kwargs)
    with fake_mode:
        return fn(*args, **kwargs)


def recorded_fake_mode(graph) -> FakeTensorMode:
    """Which fake mode do the values ``graph`` records live in, so a node
    computed among them joins it?  The first recorded tensor's (``.value``,
    else export's ``meta["val"]``) when it is fake, as on a graph fresh
    from export; ``_FAKE_MODE`` when it is real or no node records one."""
    for node in graph.nodes:
        value = getattr(node, "value", node.meta.get("val"))
        if isinstance(value, FakeTensor):
            return value.fake_mode
        if isinstance(value, torch.Tensor):
            return _FAKE_MODE
    return _FAKE_MODE


def _aliases_first_operand(node) -> bool:
    """Whether ``node`` is an ATen op whose result names its first operand's
    storage: a view (``slice``, ``select``, ``split``, ...), an op that may
    return its input (``to``, ``reshape``) or an in-place op, which returns
    its destination."""
    return (
        isinstance(node, Node)
        and node.op == "call_function"
        and isinstance(node.target, torch._ops.OpOverload)
        and bool(node.target._schema.returns)
        and node.target._schema.returns[0].alias_info is not None
    )


def viewed_root(node):
    """The node whose storage ``node`` may name: ``node`` itself, or, when
    it is an op whose result aliases its first operand
    (``_aliases_first_operand``) or a piece of one (a ``getitem`` of a
    ``split`` / ``chunk`` / ``unbind``), the root that operand names.  A
    non-node (a literal) is its own root."""
    while isinstance(node, Node):
        if node.target is operator.getitem and _aliases_first_operand(
            node.args[0]
        ):
            node = node.args[0].args[0]
        elif _aliases_first_operand(node):
            node = node.args[0]
        else:
            break
    return node


# The ATen norms that update their running statistics in place, when the
# flag the value names is set, though their schemas do not mark it.
_STATISTICS_UPDATES = {
    torch.ops.aten.batch_norm.default: "training",
    torch.ops.aten.native_batch_norm.default: "training",
    torch.ops.aten._batch_norm_impl_index.default: "training",
    torch.ops.aten.cudnn_batch_norm.default: "training",
    torch.ops.aten.miopen_batch_norm.default: "training",
    torch.ops.aten.instance_norm.default: "use_input_stats",
}
_RUNNING_STATISTICS = ("running_mean", "running_var")


def _operand(node: Node, name: str):
    """The operand ``node`` passes as its ATen schema's argument ``name``."""
    for index, argument in enumerate(node.target._schema.arguments):
        if argument.name == name:
            if index < len(node.args):
                return node.args[index]
            return node.kwargs.get(name, argument.default_value)
    raise KeyError(f"{node.target} has no argument {name!r}")


def get_arg_value(
    node: Node,
    arg_number: int,
    kwarg_name: Optional[str] = None,
    default=None,
) -> Any:
    """The argument ``node`` passes at position ``arg_number``, else as
    keyword ``kwarg_name``, else ``default``."""
    return (
        node.args[arg_number]
        if len(node.args) > arg_number
        else node.kwargs.get(kwarg_name, default)  # type: ignore[arg-type]
    )


@functools.cache
def _written_arguments(op) -> tuple:
    """Names of the arguments that the schema of ATen op ``op`` marks
    written (``Tensor(a!)``); none for an op that changes only an operand's
    metadata, and for one of another namespace.  A pass asks for each node of
    the graph, again and again; the schema of an op never changes."""
    if op.namespace != "aten" or torch.Tag.inplace_view in op.tags:
        return ()
    return tuple(
        argument.name
        for argument in op._schema.arguments
        if argument.alias_info is not None and argument.alias_info.is_write
    )


def written_operands(node) -> list:
    """The operands whose data ``node`` writes in place: those its ATen
    schema marks written (``Tensor(a!)``), a ``copy_``'s destination, and
    the running statistics a norm in training mode updates
    (``_STATISTICS_UPDATES``).  Empty for any other node, and for an op
    that changes only an operand's metadata (``detach_``, ``t_``)."""
    target = node.target
    if node.op != "call_function" or not isinstance(
        target, torch._ops.OpOverload
    ):
        return []
    if target in _STATISTICS_UPDATES:
        if not _operand(node, _STATISTICS_UPDATES[target]):
            return []
        names = _RUNNING_STATISTICS
    else:
        names = _written_arguments(target)
    operands = [_operand(node, name) for name in names]
    return [operand for operand in operands if isinstance(operand, Node)]


def buffers_written_by(node) -> set:
    """Targets of the ``get_attr`` buffers ``node`` may write in place: each
    operand an ATen op writes (``written_operands``: a KV-cache
    ``index_copy_``'s cache, ``batch_norm``'s running statistics), named
    directly or through what may alias it (``viewed_root``:
    ``state[:n].copy_(...)``); the first operand of another namespace's
    in-place op; or an operand of a ``cond`` / ``while_loop`` region, whose
    body may write it.  Empty for a node that writes no buffer."""
    if node.op != "call_function":
        return set()
    target = node.target
    is_op = isinstance(target, torch._ops.OpOverload)
    if not is_op and (target in _HOPS or target is _with_scratch()):
        operands = node.all_input_nodes
    elif written_operands(node):
        operands = [viewed_root(n) for n in written_operands(node)]
    elif (
        is_op
        and target.namespace != "aten"
        and target._schema.name.endswith("_")
        and node.args
    ):
        operands = [viewed_root(node.args[0])]
    else:
        return set()
    return {
        operand.target
        for operand in operands
        if isinstance(operand, Node) and operand.op == "get_attr"
    }


def written_buffers(graph) -> set:
    """Targets of the ``get_attr`` buffers the graph may write in place
    (``buffers_written_by`` any node).  Such a buffer must not be replaced by
    a compile-time copy."""
    return set().union(*(buffers_written_by(node) for node in graph.nodes))


# ``GraphModule.meta`` key: the buffers any program of the graph's set
# writes in place, which a ``Program`` records on each of its graphs.
STATE_BUFFERS = "state_buffers"
# ``GraphModule.meta`` key: those of the graph's state buffers another
# program of its set holds too.
SHARED_STATE_BUFFERS = "shared_state_buffers"
# ``GraphModule.meta`` key: those of its state buffers that no graph pass
# stores quantized, since several programs of its set read what they write
# into them (``share_state``).
FULL_PRECISION_STATE = "full_precision_state"
# ``GraphModule.meta`` key: the order (a permutation of its logical dims)
# each state buffer the graph holds is stored in, by target; the logical
# order when absent.  A ``Program`` gives each graph the layouts the stages
# before it stored, a backend's ``transform`` keeps them and adds the ones
# it stores otherwise, and the program stores each buffer once, in its
# first layout, and drops the key: its ``StoredState`` records are the one
# owner of a layout (``Program._hold_relaid``).
STATE_LAYOUTS = "state_layouts"
# ``Node.meta`` key of a quantize ``convert_pt2e`` leaves on a weight it does
# not quantize once (``mismatched_weights="dynamic"``): the weight is
# quantized every run, so the constant fold keeps the quantize.
RUN_TIME_WEIGHT_QUANTIZE = "run_time_weight_quantize"
# ``Node.meta`` key of a ``get_attr`` that reads one of the model's own
# parameters or buffers, and of the ``get_attr``s of the producers derived
# from it: that tensor's name in the model's state dict, which a
# ``Program`` records when it exports its stages.  The programs of a set
# exported from one model may hold one such tensor under different targets
# (a wrapper's buffer in one, a lifted constant in another); its owner name
# is the same in all of them.
OWNER = "owner"


def _read_behind_write(graph) -> set:
    """Targets of the buffers that ``graph`` writes in place and then reads,
    by name or as the result of the write."""
    written, results, found = set(), {}, set()
    for node in graph.nodes:
        targets = buffers_written_by(node)
        for operand in node.all_input_nodes:
            target = (
                operand.target
                if operand.op == "get_attr"
                else results.get(operand)
            )
            is_write = targets and operand is node.args[0]
            if target in written and not is_write and node.op != "output":
                found.add(target)
        for target in targets:
            written.add(target)
            results[node] = target
    return found


def read_buffers(graph) -> set:
    """Targets of the buffers whose contents ``graph`` reads: ahead of a write,
    behind it, or without one."""
    ahead = {
        node.target
        for node in graph.find_nodes(op="get_attr")
        for user in node.users
        if node.target not in buffers_written_by(user)
    }
    return ahead | _read_behind_write(graph)


def share_state(models) -> None:
    """Record on each graph module of ``models``, the programs of one set,
    the buffers any of them writes in place (``meta[STATE_BUFFERS]``): a
    state one program writes and another only reads, such as the cache a
    prefill fills for a decode step, changes between calls in both.  Of
    those, also the ones another program holds too
    (``meta[SHARED_STATE_BUFFERS]``).  Matched by tensor, as graphs exported
    from one model hold the same buffers, under names that may differ.

    A cache that one program attends behind its write is stored quantized in
    a format of that program's choice, which one that only writes it follows.
    Two that both attend it, such as a prefill and a decode step over one
    static cache, would choose apart, so it stays in full precision
    (``meta[FULL_PRECISION_STATE]``)."""
    written = {
        id(fetch_attr(model, target))
        for model in models
        for target in written_buffers(model.graph)
    }
    holders = Counter(
        tensor
        for model in models
        for tensor in {
            id(fetch_attr(model, node.target))
            for node in model.graph.find_nodes(op="get_attr")
        }
    )
    attending = Counter(
        id(fetch_attr(model, target))
        for model in models
        for target in _read_behind_write(model.graph)
    )
    for model in models:
        state = {
            node.target: id(fetch_attr(model, node.target))
            for node in model.graph.find_nodes(op="get_attr")
            if id(fetch_attr(model, node.target)) in written
        }
        model.meta[STATE_BUFFERS] = set(state)
        model.meta[SHARED_STATE_BUFFERS] = {
            target for target, tensor in state.items() if holders[tensor] > 1
        }
        model.meta[FULL_PRECISION_STATE] = {
            target for target, tensor in state.items() if attending[tensor] > 1
        }


def chooses_cache_format(model) -> bool:
    """Whether ``model`` attends a cache that another program of its set only
    writes (``share_state``), so that this one has to follow it."""
    chosen = model.meta[SHARED_STATE_BUFFERS] - model.meta[FULL_PRECISION_STATE]
    attended = _read_behind_write(model.graph).intersection(kv_caches(model))
    return not attended.isdisjoint(chosen)


def state_buffers(model) -> set:
    """Targets of the ``get_attr`` buffers of ``model`` that hold state, not
    constants: the ones it writes in place (``written_buffers``) and the
    ones another program of its set writes (``meta[STATE_BUFFERS]``).  Such
    a buffer must not be replaced by a compile-time copy."""
    shared = model.meta.get(STATE_BUFFERS, ())
    return written_buffers(model.graph) | set(shared)


# Ops computing a tensor's contents with part of them replaced.
FUNCTIONAL_WRITES = (
    torch.ops.aten.index_put.default,
    torch.ops.aten.slice_scatter.default,
    torch.ops.aten.select_scatter.default,
)


def _written_value(write: Node) -> Node:
    """The value functional write ``write`` (``FUNCTIONAL_WRITES``) puts
    in: an ``index_put``'s values, a scatter's source."""
    if write.target is torch.ops.aten.index_put.default:
        return write.args[2]
    return write.args[1]


# The attention operands a cache is read as, by their schema argument
# names: ``scaled_dot_product_attention`` and its quantized forms.
_KEY_ARGUMENTS = ("key", "key_residual")
_VALUE_ARGUMENTS = ("value", "value_residual")
# The products attention spells as matmuls, by schema name: ``Q·Kᵀ`` reads
# the keys transposed as its second operand, ``P·V`` the values as they are.
_MATMULS = (
    "aten::matmul",
    "aten::bmm",
    "quantized_ops::matmul",
    "quantized_ops::matmul_mx",
)
_TRANSPOSE = torch.ops.aten.transpose.int
_PERMUTE = torch.ops.aten.permute.default


def _swaps_last_two(node) -> bool:
    """Whether ``node`` transposes its operand's last two dims and keeps
    the rest in order."""
    value = getattr(node, "value", node.meta.get("val"))
    rank = getattr(value, "ndim", None)
    if rank is None or rank < 2:
        return False
    if node.target is _TRANSPOSE:
        return {node.args[1] % rank, node.args[2] % rank} == {
            rank - 2,
            rank - 1,
        }
    if node.target is _PERMUTE:
        perm = [d % rank for d in node.args[1]]
        return perm == list(range(rank - 2)) + [rank - 1, rank - 2]
    return False


def _attention_read(node, transposed):
    """``"key"`` or ``"value"`` when attention reads value ``node``: an
    attention op takes it, or a value carried from it, as its ``key`` /
    ``key_residual`` or ``value`` / ``value_residual`` argument, or a
    matmul as its second operand -- keys when the last two dims were
    swapped on the way, values when not.  A value is carried only to an
    op taking it as its first operand (a view, a cast, a quantize or a
    dequantize, a write), and no further than a matmul.  ``transposed``
    says whether ``node``'s last two dims are swapped already.  ``None``
    when attention reads it as neither."""
    seen, pending = set(), [(node, transposed)]
    while pending:
        value, swapped = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        for user in value.users:
            schema = getattr(user.target, "_schema", None)
            names = [a.name for a in schema.arguments] if schema else []
            for position, argument in enumerate(user.args):
                if argument is not value or position >= len(names):
                    continue
                if names[position] in _KEY_ARGUMENTS:
                    return "key"
                if names[position] in _VALUE_ARGUMENTS:
                    return "value"
            if schema is not None and schema.name in _MATMULS:
                if len(user.args) > 1 and user.args[1] is value:
                    return "key" if swapped else "value"
                continue
            if user.args and user.args[0] is value:
                pending.append((user, swapped ^ _swaps_last_two(user)))
    return None


def _buffer_read(node) -> Optional[str]:
    """How attention reads buffer ``node`` (a ``get_attr``), keys or
    values (``_attention_read``): through what the graph reads off it or
    a write of it, or -- where it attends the fresh keys and values, a
    prompt -- through what each write of it stores."""
    kind = _attention_read(node, False)
    if kind is not None:
        return kind
    for write in node.users:
        if node not in written_operands(write):
            continue
        # What the write stores: its last tensor operand (a ``copy_``'s
        # source), and, through the functional writes that made it, what
        # each of them writes in (an ``index_put``'s values).
        stored = [a for a in write.args[1:] if isinstance(a, Node)]
        values = []
        contents = stored[-1] if stored else None
        while isinstance(contents, Node):
            if contents.target not in FUNCTIONAL_WRITES:
                values.append(contents)
                break
            values.append(_written_value(contents))
            contents = contents.args[0]
        for value in values:
            kind = _attention_read(value, False)
            if kind is not None:
                return kind
    return None


def kv_caches(graph_module) -> Dict[str, str]:
    """Which buffers of ``graph_module`` are KV caches, and does each hold
    keys or values?

    A cache is a buffer the graph writes in place (``written_buffers``)
    and its attention reads: its keys if ``Q·Kᵀ`` reads it -- the key of
    an attention op, or the second operand of a matmul through a
    transpose of its last two dims -- its values if ``P·V`` does -- the
    value of an attention op, or the second operand of a matmul as it is
    (``_buffer_read``).

    Returns:
        ``{buffer target: "key" or "value"}`` of each cache.
    """
    graph = graph_module.graph
    written = written_buffers(graph)
    caches = {}
    for node in graph.nodes:
        if (
            node.op != "get_attr"
            or node.target not in written
            or node.target in caches
        ):
            continue
        kind = _buffer_read(node)
        if kind is not None:
            caches[node.target] = kind
    return caches


def kv_cache_buffers(graph_module) -> set:
    """Which buffers of ``graph_module`` hold KV-cache data?  Each KV cache
    (``kv_caches``) and, in a graph that has one, every buffer an op writes
    in place (``written_operands``), in the graph or in a ``cond`` branch:
    the caches' scales and zero points, rewritten with them, and the
    lengths they keep.

    Returns:
        The targets of those buffers.
    """
    caches = set(kv_caches(graph_module))
    if not caches:
        return caches
    # Each graph whose ops may write, with the outer value each of its
    # placeholders stands for.
    graphs = [(graph_module.graph, {})]
    for node in graph_module.graph.nodes:
        if node.target is not _COND:
            continue
        for branch in node.args[1:3]:
            body = getattr(graph_module, branch.target)
            inputs = [n for n in body.graph.nodes if n.op == "placeholder"]
            graphs.append((body.graph, dict(zip(inputs, node.args[3]))))
    buffers = set(caches)
    for graph, outer in graphs:
        for op in graph.nodes:
            for value in written_operands(op):
                root = viewed_root(value)
                root = viewed_root(outer.get(root, root))
                if isinstance(root, Node) and root.op == "get_attr":
                    buffers.add(root.target)
    return buffers


def fetch_attr(module, target):
    """Resolve a dotted ``get_attr`` target against ``module``."""
    target_atoms = target.split(".")
    attr_itr = module
    for i, atom in enumerate(target_atoms):
        if not hasattr(attr_itr, atom):
            raise RuntimeError(
                "Node referenced nonexistant target "
                f"{'.'.join(target_atoms[:i])}"
            )
        attr_itr = getattr(attr_itr, atom)
    return attr_itr


def set_node_value(node: Node, value):
    """Record ``value`` on ``node`` as ``.value`` (plus ``.shape``)."""
    if isinstance(value, torch.Tensor):
        node.shape = value.shape
    elif isinstance(value, (tuple, list)):
        # A tuple may mix tensors with scalars (e.g. the integer loop counters
        # carried by a while_loop); keep non-tensor elements as-is.
        node.shape = tuple(
            x.shape if isinstance(x, torch.Tensor) else None for x in value
        )
        value = tuple(value)
    node.value = value


def constant_value(module, node: Node):
    """The real tensor a ``get_attr`` node resolves to, for a pass that must
    read a constant's contents: a constant the folder deferred is computed
    from its producer and installed in place of its fake stand-in.  A fake
    with no producer is returned as it is."""
    value = fetch_attr(module, node.target)
    producer = node.meta.get("producer")
    if producer is not None and isinstance(value, FakeTensor):
        value = producer()
        *path, name = node.target.split(".")
        parent = fetch_attr(module, ".".join(path)) if path else module
        setattr(parent, name, value)
    return value


def _attr_value(module, node: Node):
    """The tensor a ``get_attr`` node resolves to: in a real run, the real
    one."""
    if _materialize:
        return constant_value(module, node)
    return fetch_attr(module, node.target)


def propagate_shape(node: Node, model: GraphModule = None):
    """Run a single ``node`` on its operands' recorded values and stamp it.
    The module's own state is left as found: what ``node`` writes in place
    is a fake stand-in."""
    written = written_operands(node)

    def load_value(operand):
        value = getattr(operand, "value", operand.meta.get("val"))
        if operand in written and not isinstance(value, FakeTensor):
            return recorded_fake_mode(node.graph).from_tensor(value)
        return value

    def load_arg(a):
        return map_arg(a, load_value)

    modules = dict(model.named_modules()) if model is not None else {}

    if node.op == "get_attr":
        result = _attr_value(model, node)
    elif node.op == "call_function":
        result = run_op(
            node.target,
            load_arg(node.args),
            load_arg(node.kwargs),
            recorded_fake_mode(node.graph),
        )
    elif node.op == "call_method":
        self_obj, *args = load_arg(node.args)
        result = run_op(
            getattr(self_obj, node.target), args, load_arg(node.kwargs)
        )
    elif node.op == "call_module":
        result = run_op(
            modules[node.target], load_arg(node.args), load_arg(node.kwargs)
        )
    elif node.op == "output":
        result = load_arg(node.args[0])

    set_node_value(node, result)


def _with_scratch():
    """The HOP ``with_scratch(subgraph, *operands)``, resolved lazily: it is
    registered by ``ops.py``, which imports after this low-level module."""
    return getattr(torch.ops.higher_order, "with_scratch", None)


class ShapeProp:
    """Execute a ``GraphModule`` node-by-node with the given args, recording
    each node's output ``.value`` (shape / dtype) via ``set_node_value``.

    ``recurse=True`` walks *into* the ``while_loop`` / ``cond`` HOPs and
    ``call_module`` submodules — a loop body (and its condition) propagated a
    single iteration with the carried *initial* values, each ``cond`` branch
    once — so their inner nodes are stamped too, in one pass.  The default runs
    them as opaque callables (what other callers rely on).

    The module's own state is left as found: a buffer the graph writes in
    place (a KV cache) is run on a copy in a real run and on a fake stand-in
    in a fake run, and a ``get_attr`` is stamped with the value it holds
    when the graph starts, before any write of the step.

    Fake inputs make a fake run, the passes' mode; inputs with no fake
    tensor among them make a real run (see ``materialized_values``).
    """

    def __init__(
        self,
        mod,
        mode: Optional[FakeTensorMode] = None,
        recurse: bool = False,
    ):
        self.mod = mod
        self.graph = mod.graph
        self.modules = dict(self.mod.named_modules(remove_duplicate=False))
        self._mode = mode
        self._recurse = recurse

    def propagate(self, *args):
        real = not any(isinstance(t, FakeTensor) for t in tree_flatten(args)[0])
        with self._mode or nullcontext():
            with materialized_values() if real else nullcontext():
                return self._propagate(real, *args)

    def _subprop(self, target, inputs):
        """Recursively propagate a HOP / ``call_module`` subgraph, returning its
        output value(s)."""
        return ShapeProp(self.modules[str(target)], recurse=True).propagate(
            *inputs
        )

    def sized_by_constants(self, node, env):
        """A real value of the shape ``node`` computes, an op whose
        result's shape depends on its operands' values: computed from the
        constants ``node`` depends on.  The data an ``index`` picks from
        does not size its result, so it may come from a graph input, and
        stands in as zeros.

        Raises:
            NotImplementedError: A graph input reaches an operand that
                sizes the result.
        """
        computed = {}
        if node.target is _INDEX:
            data = env[node.args[0].name]
            computed[node.args[0]] = torch.zeros(data.shape, dtype=data.dtype)
        return self.computed_from_constants(node, computed)

    def computed_from_constants(self, node, computed=None):
        """The real value of ``node``, an op no graph input reaches,
        computed from the generators and buffers it depends on.

        Raises:
            NotImplementedError: A graph input reaches ``node``, so its
                shape depends on values only a run has, or a buffer it
                reads has no value yet.
        """
        computed = {} if computed is None else computed
        if node in computed:
            return computed[node]
        if node.op == "get_attr":
            value = _attr_value(self.mod, node)
            if isinstance(value, FakeTensor):
                raise NotImplementedError(
                    f"{node.name}: a shape depends on the values of this "
                    "buffer, which are computed later"
                )
        elif node.op == "call_function":
            args, kwargs = map_arg(
                (node.args, node.kwargs),
                lambda n: self.computed_from_constants(n, computed),
            )
            with materialized_values():
                value = node.target(*args, **kwargs)
        else:
            raise NotImplementedError(
                f"{node.name}: a shape depends on the values of this "
                f"{node.op}, which only a run has"
            )
        computed[node] = value
        return value

    def _propagate(self, real, *args):
        args_iter = iter(args)
        env: Dict[str, Node] = {}

        def load_arg(a):
            return map_arg(a, lambda n: env[n.name])

        # Run through reverse nodes and record the first instance of a use
        # of a given node. This represents the *last* use of the node in the
        # execution order of the program, which we will use to free unused
        # values.  We snapshot ``.value`` at the last use, not the definition:
        # an in-place-filled buffer (``voyager.alloc``) is produced empty and
        # only holds its live contents once a later node has written it.
        node_to_last_use: Dict[Node, Node] = {}
        user_to_last_uses: Dict[Node, List[Node]] = {}

        def register_last_uses(n: Node, user: Node):
            if n not in node_to_last_use:
                node_to_last_use[n] = user
                user_to_last_uses.setdefault(user, []).append(n)

        for node in reversed(self.graph.nodes):
            map_arg(node.args, lambda n: register_last_uses(n, node))
            map_arg(node.kwargs, lambda n: register_last_uses(n, node))

        written = written_buffers(self.graph)

        for node in self.graph.nodes:
            if node.op == "placeholder":
                result = next(args_iter)
            elif node.op == "get_attr":
                result = _attr_value(self.mod, node)
                if node.target in written and isinstance(result, torch.Tensor):
                    result = result.clone() if real else fake_like(result)
                set_node_value(node, result)
            elif node.op == "output":
                result = load_arg(node.args[0])
            elif self._recurse and node.target is _WHILE_LOOP:
                cond_g, body_g, carried, extra = node.args
                ins = load_arg(list(carried) + list(extra))
                # Stamp the loop-condition graph too (same carried + extra).
                self._subprop(cond_g.target, ins)
                result = self._subprop(body_g.target, ins)
            elif self._recurse and node.target is _COND:
                pred, true_g, false_g, operands = node.args
                ins = load_arg(list(operands))
                taken = self._subprop(true_g.target, ins)
                other = self._subprop(false_g.target, ins)
                pred = load_arg(pred)
                # The branches give values of one shape and dtype, so a fake
                # run, which has no predicate to read, takes the true one's.
                if not isinstance(pred, FakeTensor) and not pred:
                    result = other
                else:
                    result = taken
            elif self._recurse and node.target is _with_scratch():
                # Stamp the region (and run its kernel, mutating the
                # destination buffer) with operand values.  Nothing reads the
                # scratch regions.
                sub_g, *operands = node.args
                result = self._subprop(sub_g.target, load_arg(list(operands)))
            elif node.op == "call_function":
                try:
                    result = run_op(
                        node.target, load_arg(node.args), load_arg(node.kwargs)
                    )
                except VALUE_DEPENDENT_SHAPE:
                    # A stand-in has no values to size the result by: the
                    # op is computed from the constants it depends on.
                    result = fake_like(self.sized_by_constants(node, env))
                except RuntimeError as e:
                    raise RuntimeError(f"{node.name}: {e}") from e
            elif node.op == "call_method":
                self_obj, *rest = load_arg(node.args)
                result = run_op(
                    getattr(self_obj, node.target), rest, load_arg(node.kwargs)
                )
            elif node.op == "call_module":
                if self._recurse:
                    result = self._subprop(node.target, load_arg(node.args))
                else:
                    result = run_op(
                        self.modules[node.target],
                        load_arg(node.args),
                        load_arg(node.kwargs),
                    )

            env[node.name] = result

            # A node nothing consumes is never retired below, so snapshot it now
            if node not in node_to_last_use and node.op != "get_attr":
                set_node_value(node, result)

            # Retire any nodes whose last use is this node.  A ``get_attr``
            # was stamped at its definition, with the step's input state.
            for n in user_to_last_uses.get(node, []):
                value = env.pop(n.name)
                if n.op != "get_attr":
                    set_node_value(n, value)

        return load_arg(list(self.graph.nodes)[-1])
