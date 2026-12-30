"""Functionalize every in-place write of a graph.

An in-place op writes storage that other names may read before or after
it, so the graph's order between a write and the reads around it is data
flow FX does not show.  ``functionalize_buffer_writes`` replaces each write
by the ops torch's functionalization gives for it: the written value's new
contents, computed whole (``relu`` for ``relu_``) or scattered into the old
contents through the views the write went through (``slice_scatter``,
``select_scatter``, ``index_put``).  Every later read of the value -- under
any name, a view made before the write included -- reads the new contents.
A model buffer or a graph input written so is copied back once, at the end
of the graph (``copy_(buffer, contents)``): the program's only in-place
writes.  Bufferization folds each scatter, and that copy, back into stores
into the buffer.
"""

import operator
from typing import Dict, List, Optional, Set, Tuple

import torch
from torch.func import functionalize
from torch.fx import GraphModule, Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_leaves

from voyager_compiler.codegen.node_info import written_back
from voyager_compiler.export_utils import lowering_decompositions
from voyager_compiler.shape_prop import (
    fake_like,
    fetch_attr,
    propagate_shape,
    set_node_value,
    viewed_root,
    written_operands,
)

_COPY = torch.ops.aten.copy_.default
_CLONE = torch.ops.aten.clone.default
_INDEX_PUT = torch.ops.aten.index_put.default
_FUNCTIONAL_COPY = torch.ops.aten.copy.default
_DETACH = torch.ops.aten.detach_.default


def _batch_norm(input, weight, bias, mean, variance, training, *options):
    """``native_batch_norm`` in training mode, with the writes of its running
    statistics that its schema does not mark."""
    norm = torch.ops.aten._native_batch_norm_legit_functional.default
    *results, new_mean, new_variance = norm(
        input, weight, bias, mean, variance, training, *options
    )
    mean.copy_(new_mean)
    variance.copy_(new_variance)
    return tuple(results)


_WITH_MARKED_WRITES = {torch.ops.aten.native_batch_norm.default: _batch_norm}


def _storage(value):
    """A key for the storage tensor ``value`` lives in; ``None`` for a
    non-tensor."""
    if isinstance(value, torch.Tensor):
        return value.untyped_storage()._cdata
    return None


def _value(node):
    """The value shape propagation recorded on ``node``, or on a graph fresh
    from export the fake value export stamped."""
    return getattr(node, "value", node.meta.get("val"))


def _stamp(node: Node, model: GraphModule) -> None:
    """Give ``node``, made by this pass, its value as both kinds of graph
    record it: ``.value`` and ``meta["val"]``."""
    propagate_shape(node, model)
    node.meta["val"] = node.value


def _record(node: Node, value) -> None:
    """Record ``value`` on ``node`` without running it (a copy into a
    buffer would write the buffer), as ``_stamp`` does."""
    set_node_value(node, value)
    node.meta["val"] = value


def _view_step(node: Node):
    """``(views, source)``: the views from ``node`` back to the tensor whose
    storage it names, nearest first, and that tensor -- a ``getitem`` of a
    ``split`` names the split's operand, through the split.  ``None`` when
    ``node`` is not a view."""
    if viewed_root(node) is node:
        return None
    if node.target is operator.getitem:
        return [node, node.args[0]], node.args[0].args[0]
    return [node], node.args[0]


def _is_state(root: Node) -> bool:
    """Whether ``root`` is a model buffer or a graph input, whose writes
    outlive the graph, rather than a value an op computes."""
    return root.op in ("get_attr", "placeholder")


def _same_layout(a: Node, b: Node) -> bool:
    """Whether traced values ``a`` and ``b`` have one shape and dtype."""
    a, b = a.meta["val"], b.meta["val"]
    return a.shape == b.shape and a.dtype == b.dtype


class _Functionalizer:
    """One run of ``functionalize_buffer_writes`` over a graph.

    A root is a buffer, an input or a value an op computed.  Which root a
    name reads is told by the edges this run rewrote (``renamed``), else by
    the storage the name views: a value copied whole into a root becomes
    the root's contents under a name apart (``name_apart``), so a reader of
    both tells which of the two a later write changes.

    Attributes:
        roots: The root each storage belongs to, by ``_storage``.
        shared: For a buffer whose storage other buffers of the module
            hold too, the targets of all of them.
        latest: Each written root's current contents.
        history: Each written root's contents so far, the root included,
            where a name of it ends its views.
        written_at: When each root was last written, so a name of it made
            before is stale.
        renamed: The root an edge ``(node, operand)`` this run rewrote
            names.
        apart: The nodes ``name_apart`` made, which end with the run.
        own: The nodes of an op that may return its operand but made a
            tensor of its own, such as a ``to`` that changes the dtype.
        step: When each node was visited or made.
    """

    def __init__(self, model: GraphModule):
        self.model = model
        self.graph = model.graph
        self.roots: Dict[int, Node] = {}
        self.latest: Dict[Node, Node] = {}
        self.history: Dict[Node, Set[Node]] = {}
        self.written_at: Dict[Node, int] = {}
        self.renamed: Dict[Tuple[Node, Node], Node] = {}
        self.step: Dict[Node, int] = {}
        self.replays: Dict[Tuple[Node, Node], Node] = {}
        self.apart: List[Node] = []
        self.own = {
            node
            for node in self.graph.nodes
            if (step := _view_step(node)) is not None
            and _storage(_value(node)) not in (None, _storage(_value(step[1])))
        }
        # The targets holding each of the module's own tensors' storage.
        holders: Dict[int, set] = {}
        for node in self.graph.nodes:
            if node.op not in ("get_attr", "placeholder"):
                continue
            key = _storage(_value(node))
            if key is None:
                continue
            self.roots.setdefault(key, node)
            if node.op == "get_attr":
                tensor = fetch_attr(model, node.target)
                holders.setdefault(_storage(tensor), set()).add(node.target)
        self.shared = {
            target: names
            for names in holders.values()
            if len(names) > 1
            for target in names
        }

    def view_step(self, node: Node):
        """``_view_step`` of ``node``, or ``None`` when it holds a tensor of
        its own."""
        return None if node in self.own else _view_step(node)

    def names_root(self, node: Node, operand: Node) -> Optional[Node]:
        """The root ``node`` reads (or writes) through ``operand``: the one
        a rewritten edge on the way names, else the one whose storage
        ``operand`` views."""
        if (node, operand) in self.renamed:
            return self.renamed[(node, operand)]
        name = operand
        while (step := self.view_step(name)) is not None:
            views, source = step
            if (views[-1], source) in self.renamed:
                return self.renamed[(views[-1], source)]
            name = source
        return self.roots.get(_storage(_value(operand)))

    def views_of(self, name: Node, root: Node):
        """``(views, base)``: the views from ``name``, a name of ``root``,
        back to the contents of ``root`` it names, nearest first, and
        those contents."""
        stops = self.history.get(root, {root})
        views = []
        while name not in stops and (step := self.view_step(name)) is not None:
            more, name = step
            views += more
        return views, name

    def mark(self, node: Node) -> None:
        self.step[node] = len(self.step)

    def register(self, node: Node) -> None:
        """Make ``node`` the root of its storage when it is the first node
        holding it: a value an op computes into storage of its own."""
        key = _storage(_value(node))
        if node.op == "call_function" and key is not None:
            self.roots.setdefault(key, node)

    def run(self) -> None:
        for node in list(self.graph.nodes):
            self.refresh_operands(node)
            self.mark(node)
            self.register(node)
            self.refuse_reshaping(node)
            written = written_operands(node)
            roots = {self.names_root(node, operand) for operand in written}
            roots -= {None}
            if roots:
                self.rewrite_write(node, written, roots)
        self.write_back()
        for name in self.apart:
            name.replace_all_uses_with(name.args[0])
            self.graph.erase_node(name)
        self.graph.lint()
        self.model.recompile()

    def refresh_operands(self, node: Node) -> None:
        """Point each operand of ``node`` that names a root as it was before
        the root's last write at the root's current contents, through the
        same views."""
        for operand in node.all_input_nodes:
            root = self.names_root(node, operand)
            if root is None or root not in self.written_at:
                continue
            if self.step[operand] >= self.written_at[root]:
                continue
            current = self.replay(operand, root, node)
            if current is operand:
                continue
            node.replace_input_with(operand, current)
            self.renamed[(node, current)] = root

    def replay(self, name: Node, root: Node, before: Node) -> Node:
        """``name``'s views of ``root``, applied to its current contents
        instead, made just before ``before``."""
        latest = self.latest[root]
        if (name, latest) in self.replays:
            return self.replays[(name, latest)]
        chain, _ = self.views_of(name, root)
        current = latest
        for view in reversed(chain):
            source = view.args[0]
            with self.graph.inserting_before(before):
                copy = self.graph.node_copy(
                    view, lambda n, s=source: current if n is s else n
                )
            _stamp(copy, self.model)
            self.mark(copy)
            self.renamed[(copy, current)] = root
            current = copy
        self.replays[(name, latest)] = current
        return current

    def refuse_reshaping(self, node: Node) -> None:
        """Refuse an op that changes a buffer's or an input's shape or
        strides in place (``t_``, ``unsqueeze_``); ``detach_`` changes
        neither.

        Raises:
            NotImplementedError: ``node`` is such an op.
        """
        target = node.target
        if (
            node.op != "call_function"
            or not isinstance(target, torch._ops.OpOverload)
            or torch.Tag.inplace_view not in target.tags
            or target is _DETACH
        ):
            return
        root = self.names_root(node, node.args[0])
        if root is not None and _is_state(root):
            raise NotImplementedError(
                f"'{node.name}' ({target}) changes the shape or strides of "
                f"'{root.name}' in place, which is not lowered"
            )

    def rewrite_write(self, node: Node, written, roots) -> None:
        """Replace ``node``, which writes in place, by its functional form
        (``write_functionally``), or by one for each value it writes
        (``write_each``).

        Raises:
            NotImplementedError: ``node`` writes storage several buffers
                share.
        """
        target = node.target
        if len(roots) != 1 or len(written) != 1:
            self.write_each(node, written)
            return
        (root,) = roots
        (destination,) = written
        if root.op == "get_attr" and root.target in self.shared:
            raise NotImplementedError(
                f"'{node.name}' ({target}) writes storage that the buffers "
                f"{sorted(self.shared[root.target])} share: a write to "
                f"aliased buffers is not lowered"
            )
        self.write_functionally(node, destination, root)

    def write_each(self, node: Node, written) -> None:
        """Replace ``node``, which writes several values (``batch_norm``'s
        running statistics), by its functional form and a copy of each new
        value into its place, whose turn as a write comes next."""
        operands = node.all_input_nodes

        def call(*values):
            env = dict(zip(operands, values))
            args = torch.fx.map_arg(node.args, env.__getitem__)
            kwargs = torch.fx.map_arg(node.kwargs, env.__getitem__)
            results = node.target(*args, **kwargs)
            return results, [env[destination] for destination in written]

        # The writes inside of a composite op show in its trace only.
        traced = make_fx(
            call, decomposition_table=_WITH_MARKED_WRITES, tracing_mode="fake"
        )(*[fake_like(_value(n)) for n in operands])
        traced = self.trace(traced, operands)
        env = self.insert(traced, operands, node)
        results, contents = torch.fx.map_arg(
            traced.output_node().args[0], env.__getitem__
        )
        if isinstance(results, Node):
            node.replace_all_uses_with(results)
        for pick in list(node.users):
            pick.replace_all_uses_with(results[pick.args[1]])
            self.graph.erase_node(pick)
        for destination, value in zip(written, contents):
            with self.graph.inserting_before(node):
                copy = self.graph.call_function(_COPY, (destination, value))
            self.mark(copy)
            root = self.names_root(copy, destination)
            self.rewrite_write(copy, [destination], {root})
        self.graph.erase_node(node)

    def trace(self, function, operands):
        """The graph of ``function`` over the values of ``operands``, without
        writes but for a last copy into each operand that it writes."""
        values = [fake_like(_value(n)) for n in operands]
        traced = make_fx(
            functionalize(function, remove="mutations"),
            decomposition_table=lowering_decompositions(),
            tracing_mode="fake",
        )(*values).graph
        # The graph reads the new contents instead of these copies.
        placeholders = traced.find_nodes(op="placeholder")
        for op in traced.find_nodes(op="call_function", target=_COPY):
            if op.args[0] in placeholders:
                traced.erase_node(op)
        traced.eliminate_dead_code()
        return traced

    def insert(self, traced, operands, node: Node) -> dict:
        """Puts the ops of ``traced``, a graph over ``operands``, ahead of
        ``node``, whose metadata they take, and returns what stands for each
        node of ``traced``."""
        env = dict(zip(traced.find_nodes(op="placeholder"), operands))
        for op in traced.nodes:
            if op.op != "call_function":
                continue
            if op.target is _FUNCTIONAL_COPY and _same_layout(
                op.args[0], op.args[1]
            ):
                # A copy into a view of its own shape and dtype: the value.
                env[op] = self.name_apart(env[op.args[1]], node)
                continue
            with self.graph.inserting_before(node):
                copy = self.graph.node_copy(op, env.__getitem__)
            copy.meta = {
                key: item
                for key, item in node.meta.items()
                if key not in ("val", "dtype")
            }
            _stamp(copy, self.model)
            self.mark(copy)
            self.register(copy)
            env[op] = copy
        return env

    def write_functionally(self, node: Node, destination: Node, root: Node):
        """Replace ``node``, which writes ``destination``, a name of
        ``root``'s contents, by the ops torch's functionalization gives for
        it: the new contents, written whole (a ``relu`` for a ``relu_``)
        or scattered through the views ``destination`` is
        (``slice_scatter``, ``select_scatter``, ``index_put``).  Every
        later read of ``root`` reads the new contents."""
        chain, base = self.views_of(destination, root)
        chain.reverse()
        made = set(chain) | {base}
        operands = [
            n
            for op in [*chain, node]
            for n in op.all_input_nodes
            if n not in made and n is not destination
        ]
        operands = list(dict.fromkeys(operands))

        def write(base_value, *operand_values):
            env = {base: base_value, **dict(zip(operands, operand_values))}

            def run(op):
                args = torch.fx.map_arg(op.args, env.__getitem__)
                kwargs = torch.fx.map_arg(op.kwargs, env.__getitem__)
                env[op] = op.target(*args, **kwargs)

            for view in chain:
                run(view)
            run(node)
            return base_value

        traced = self.trace(write, [base, *operands])
        env = self.insert(traced, [base, *operands], node)
        (result,) = traced.output_node().args
        contents = env[result]
        if contents is not base and contents not in operands:
            self.roots[_storage(_value(contents))] = root
            if (dtype := root.meta.get("dtype")) is not None:
                contents.meta["dtype"] = dtype
        self.latest[root] = contents
        self.history.setdefault(root, {root}).add(contents)
        self.written_at[root] = len(self.step)
        # The op returned its destination, a name of ``root``.
        users = list(node.users)
        result = self.replay(destination, root, node)
        node.replace_all_uses_with(result)
        for user in users:
            self.renamed[(user, result)] = root
        self.graph.erase_node(node)

    def name_apart(self, value: Node, before: Node) -> Node:
        """A node of its own, made just before ``before``, that holds what
        ``value`` holds now."""
        with self.graph.inserting_before(before):
            name = self.graph.call_function(_CLONE, (value,))
        _stamp(name, self.model)
        self.mark(name)
        self.apart.append(name)
        return name

    def write_back(self) -> None:
        """Copy each written buffer's and input's final contents into it,
        at the end of the graph."""
        output = self.graph.output_node()
        for root, contents in self.latest.items():
            if not _is_state(root):
                continue
            with self.graph.inserting_before(output):
                copy = self.graph.call_function(_COPY, (root, contents))
            copy.meta = {
                key: item
                for key, item in contents.meta.items()
                if key not in ("val",)
            }
            _record(copy, _value(root))


def index_put_along(graph, base: Node, dim: int, index: Node, value: Node):
    """``base``'s contents with ``value`` written at positions ``index``
    along ``dim``: an ``index_put`` taking every other dim whole, inserted
    at ``graph``'s insertion point (``index_write`` reads it back)."""
    return graph.call_function(
        _INDEX_PUT, (base, [None] * dim + [index], value)
    )


def write_back(model: GraphModule, buffer: Node, contents: Node) -> Node:
    """Make ``contents`` what the end of ``model``'s graph copies back into
    buffer ``buffer``, a ``get_attr``: the copy that does so already
    (``written_back``), retargeted, or a new one before the output."""
    graph = model.graph
    copy = written_back(graph, buffer.target)
    if copy is None:
        with graph.inserting_before(graph.output_node()):
            copy = graph.call_function(_COPY, (buffer, contents))
    else:
        copy.update_arg(1, contents)
    copy.meta["dtype"] = buffer.meta.get("dtype")
    _record(copy, _value(buffer))
    return copy


def keep_overwritten_contents(model: GraphModule) -> None:
    """Copy the old contents of a state that ``model`` still reads behind the
    copy that overwrites them.

    The passes read the graph as functional: each value holds what it was
    computed from, whatever is written later.  So a value can end up as another
    name of a state's old contents, such as a whole copy, a cat of one piece or
    a pad by nothing.  The copies at the end of the graph run one after another
    and the results are read last, so such a name would show the new contents
    there.  It is read from the state that a copy ahead stored it into, else
    from a ``clone`` ahead of all copies.

    Args:
        model: The graph after every other pass, rewritten in place.
    """
    graph = model.graph
    copies = [
        node
        for node in graph.find_nodes(op="call_function", target=_COPY)
        if _is_state(node.args[0])
    ]
    overwritten, holders = set(), {}
    for reader in [*copies, graph.output_node()]:
        is_copy = reader.target is _COPY
        read = reader.args[1] if is_copy else reader.args
        for value in dict.fromkeys(tree_leaves(read)):
            if not isinstance(value, Node):
                continue
            if viewed_root(value).target not in overwritten:
                continue
            if value not in holders:
                with graph.inserting_before(copies[0]):
                    clone = graph.call_function(_CLONE, (value,))
                _stamp(clone, model)
                clone.meta["dtype"] = value.meta.get("dtype")
                holders[value] = clone
            reader.replace_input_with(value, holders[value])
        if is_copy:
            state, stored = reader.args
            held, value = _value(state), _value(stored)
            if (held.shape, held.dtype) == (value.shape, value.dtype):
                holders.setdefault(stored, reader)
            overwritten.add(state.target)
    graph.lint()
    model.recompile()


def functionalize_buffer_writes(model: GraphModule) -> None:
    """Replace every in-place write of ``model`` by its functional form and
    copy each written buffer's and input's final contents back into it at
    the end of the graph.

    A write is any operand whose data an ATen op writes
    (``written_operands``), naming a value's storage directly or through
    views (``state[:n].mul_(2)``, a ``chunk`` piece, a ``to`` that returns
    its input), as the shape-propagated values show.  It becomes the ops
    torch's functionalization traces for it, and every later read of the
    value reads their result, through the same views.  A buffer written
    several times is copied back once, its last contents.

    Args:
        model: The shape-propagated graph, rewritten in place.

    Raises:
        NotImplementedError: A write into buffers that share storage, or an
            op changing a buffer's shape or strides in place (``t_``).
    """
    _Functionalizer(model).run()
