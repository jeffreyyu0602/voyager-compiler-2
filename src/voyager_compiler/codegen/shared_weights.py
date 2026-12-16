"""Each tensor a set of programs holds, stored once in one form.

The programs of a set -- a prefill and its decode step, an encoder and the
decoder after it -- are exported from one model, which names each tensor
it stores once (``meta[OWNER]``, recorded where the ``Program`` exports
and converts its stages): its own tensors by their state-dict names, and
each tensor convert stores for a weight (codes, scales) by the weight's
name, the quantization and the tensor's role.  Each program's passes
derive constants of their own from those: a weight padded to the array,
folded with a cast, or stored in the form the layout decision chose
(``decide_stored_layouts``).  The set stores each tensor once and in one
form, and each program reads its own view of it.

``share_weights`` runs at the end of ``Program.transform``, keying every
constant by what it is: an owned tensor by its owner name, a derived one by
its producer (``meta["producer"]``) over the keys of what it reads, and any
other constant -- one export lifted, one a pass built from sizes alone --
by its value, a literal of the set:

- a tensor several programs hold takes one name in all of them;
- constants of one key are one tensor; derivations that differ only in a
  trailing regrouping (a reshape, an unsqueeze) are one stored tensor, the
  derivation without the regrouping, which each program reads through its
  own: a reshape is free;
- a name names one tensor in the whole set: a program's constant or state
  whose name an earlier program gives another tensor is renamed.  A state
  the programs hand on is one tensor and keeps its name.

The set records, for each of its programs, the buffers that are its
tensors (``StoredWeights.members``): every buffer each program holds when
the set is formed, and the stacked tensors fusion makes.  Only those are
the set's; a buffer a compile makes otherwise (a builder's constant) is its
program's own, whatever its name.

``StoredWeights`` carries what the programs decided to the next: the form
each constant is stored in, the name of each tensor they hold, which a
program lowered later adopts (``StoredWeights.adopt``), and where a weight
an earlier program stacked with its siblings (``fuse_kernels``) sits in the
stacked tensor, so a later program reads that window of it rather than a
copy of its own.
"""

import hashlib
import itertools
import re
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node
from torch.fx.node import map_arg

from voyager_compiler.codegen.node_info import (
    Interleave,
    interleaved_window_steps,
    passed_whole,
    quant_param_arg_nodes,
)
from voyager_compiler.shape_prop import (
    OWNER,
    fetch_attr,
    materialized_values,
    propagate_shape,
    state_buffers,
)

__all__ = ["StoredWeights", "WINDOW_META", "share_weights"]

# The ``Window`` of a stacked tensor the last view reading it holds, on that
# view's meta (``StoredWeights.read_windows``).
WINDOW_META = "stored_window"

_RESHAPE = torch.ops.aten.reshape.default
_SLICE = torch.ops.aten.slice.Tensor
_VIEW = torch.ops.aten.view.default
# Steps that regroup a tensor's elements in order: the same bytes, read by
# any op as they are.  ``torch.reshape`` is how a pass spells one in a
# producer it builds by hand.
_REGROUPINGS = (
    _RESHAPE,
    _VIEW,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.reshape,
)


def _graph_modules(graph: GraphModule):
    """``graph`` and every graph module it holds: the branches of a
    ``cond``, the body of a loop."""
    return [m for m in graph.modules() if isinstance(m, GraphModule)]


class _Unkeyed(Exception):
    """A constant whose derivation the set has no key for: one a producer
    computes from a stand-in, or a state buffer no model tensor owns."""


def _literal_key(tensor):
    """The key of ``tensor``, a constant no model tensor owns: a literal of
    the set, such as a constant export lifted or a pass built from sizes
    alone, keyed by its dtype, shape and bytes.

    Raises:
        _Unkeyed: It is a stand-in, whose values are computed later.
    """
    if isinstance(tensor, FakeTensor):
        raise _Unkeyed("a stand-in")
    flat = tensor.detach().contiguous().reshape(-1).cpu()
    digest = hashlib.blake2b(
        flat.view(torch.uint8).numpy().tobytes(), digest_size=16
    ).hexdigest()
    return ("literal", tensor.dtype, tuple(tensor.shape), digest)


def _freeze(value):
    """``value``, an argument of a producer step with its node operands
    already replaced by keys, as a hashable key.

    Raises:
        _Unkeyed: ``value`` holds a stand-in tensor.
    """
    if isinstance(value, (list, tuple, torch.Size)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, torch.Tensor):
        return _literal_key(value)
    return value


@dataclass
class _Member:
    """A constant one program holds: where its ``get_attr`` is, its value,
    the derivation it shares with others (``base``) and the views the
    program reads that derivation through (producer steps, in order)."""

    program: int
    module: GraphModule
    node: Node
    value: torch.Tensor
    base: object
    base_node: Optional[Node] = None
    views: list = field(default_factory=list)


class _Keys:
    """The keys of the set's derivations, each a small int: a model tensor
    by its owner name, a literal by its value, and a producer step by its
    target and arguments over its inputs' keys.  Interning a step over its
    inputs' ints keeps a key's cost linear in its producer's nodes, however
    many paths through the producer reach one input."""

    def __init__(self):
        self.ids = {}

    def intern(self, key) -> int:
        """The int naming ``key``, a hashable tuple of no nested keys."""
        return self.ids.setdefault(key, len(self.ids))

    def stored(self, node: Node, tensor, state: bool) -> int:
        """The key of ``get_attr`` ``node`` holding ``tensor`` as it is: its
        owner name (``meta[OWNER]``), the state-dict name of the model
        tensor it holds or the tensor convert stored for one; else, for a
        constant, its value (``_literal_key``).

        Raises:
            _Unkeyed: A state buffer (``state``) no model tensor owns, which
                the program that made it hands on by name, or a stand-in.
        """
        owner = node.meta.get(OWNER)
        if owner is not None:
            return self.intern(("owner", owner))
        if state:
            raise _Unkeyed(f"{node.name}: a state no model tensor owns")
        return self.intern(_literal_key(tensor))

    def of(self, producer: GraphModule, node: Node) -> int:
        """The key of ``node`` of ``producer``: what computes it, from which
        stored tensors (``stored``).  Each producer node is keyed once, in
        graph order.

        Raises:
            _Unkeyed: It reads a stand-in.
        """
        memo = {}
        for step in producer.graph.nodes:
            if step.op == "get_attr":
                tensor = fetch_attr(producer, step.target)
                memo[step] = self.stored(step, tensor, False)
            elif step.op == "call_function":
                args = map_arg((step.args, step.kwargs), memo.__getitem__)
                memo[step] = self.intern((step.target, _freeze(args)))
            elif step.op != "output":
                raise _Unkeyed(f"a {step.op} in a producer")
            if step is node:
                return memo[node]
        raise ValueError(f"{node.name} is no node of its producer")


def _member(program, module, node, keys: _Keys) -> Optional[_Member]:
    """``node``, a ``get_attr`` of ``module``, as a ``_Member`` keyed in
    ``keys``: by its producer when a pass derived it, else as it is
    (``_Keys.stored``).  None for one holding no tensor (a subgraph), a
    stand-in no producer computes, or a state buffer no model tensor owns
    (``_Unkeyed``)."""
    value = fetch_attr(module, node.target)
    if not isinstance(value, torch.Tensor):
        return None
    producer = node.meta.get("producer")
    try:
        if producer is None:
            state = node.target in state_buffers(module)
            key = keys.stored(node, value, state)
            return _Member(program, module, node, value, key)
        output = next(iter(producer.graph.find_nodes(op="output")))
        base, views = output.args[0], []
        while (
            isinstance(base, Node)
            and base.op == "call_function"
            and base.target in _REGROUPINGS
        ):
            views.insert(0, base)
            base = base.args[0]
        key = keys.of(producer, base)
        return _Member(program, module, node, value, key, base, views)
    except _Unkeyed:
        return None


def _full_key(module, node, keys: _Keys):
    """The key of everything that computes ``get_attr`` ``node`` of
    ``module``, its views included; None for one ``_member`` has none
    for."""
    member = _member(0, module, node, keys)
    if member is None:
        return None
    return member.base, tuple(
        (step.target, _freeze(step.args[1:])) for step in member.views
    )


def _base_producer(member: _Member) -> GraphModule:
    """``member``'s producer without its trailing views: what computes the
    tensor the set stores."""
    producer = member.node.meta["producer"]
    if not member.views:
        return producer
    graph = torch.fx.Graph()
    local = {}
    for node in producer.graph.nodes:
        if node is member.views[0]:
            break
        local[node] = graph.node_copy(node, lambda n: local[n])
    graph.output(local[member.base_node])
    return GraphModule(producer, graph)


def _named_read(module: GraphModule, target: str, name: str, before: Node):
    """A new ``get_attr`` of ``target``, written ahead of ``before``, named
    ``name`` or, when the graph has given that name to a node, the next
    free name the graph makes from it."""
    with module.graph.inserting_before(before):
        return module.graph.create_node("get_attr", target, name=name)


def _replaced(module: GraphModule, node: Node, name: str) -> Node:
    """``get_attr`` ``node`` replaced by one of its target named ``name``
    as ``_named_read`` names it, which its readers read; ``node`` itself
    when it has that name."""
    if node.name == name:
        return node
    read = _named_read(module, node.target, name, node)
    read.meta = dict(node.meta)
    propagate_shape(read, module)
    node.replace_all_uses_with(read)
    module.graph.erase_node(node)
    return read


_SUFFIX = re.compile(r"(.*)_(\d+)")


def _next_name(name: str) -> str:
    """The name after ``name`` in the ``base_<n>`` order FX names by."""
    match = _SUFFIX.fullmatch(name)
    if match is None:
        return f"{name}_1"
    return f"{match[1]}_{int(match[2]) + 1}"


def _name_reads(reads: Dict[GraphModule, Node], name: str, avoid=()):
    """Give the ``get_attr`` of each graph module in ``reads``, the one
    reading a tensor in each, one name, in place: ``name``, or the first
    name after it in FX's ``base_<n>`` order that is not in ``avoid`` and
    that no graph has given to another node.  A graph that cannot give the
    name gives its next free one, which the others then take.

    Returns:
        The name taken.
    """
    while name in avoid:
        name = _next_name(name)
    settled = False
    while not settled:
        settled = True
        for module, node in list(reads.items()):
            read = _replaced(module, node, name)
            reads[module] = read
            if read.name != name:
                name = read.name
                while name in avoid:
                    name = _next_name(name)
                settled = False
                break
    return name


def _named_exactly(module: GraphModule, node: Node, name: str) -> Node:
    """``get_attr`` ``node`` of ``module`` named ``name``: the node itself,
    a node already reading its tensor under that name, which takes its
    readers, or a new read under that name (``_replaced``).

    Raises:
        RuntimeError: The graph has given ``name`` to another node.
    """
    if node.name == name:
        return node
    held = next(
        (n for n in module.graph.nodes if n.name == name and n is not node),
        None,
    )
    if held is not None and (
        held.op == "get_attr"
        and fetch_attr(module, held.target) is fetch_attr(module, node.target)
    ):
        _ahead_of(held, node)
        node.replace_all_uses_with(held)
        module.graph.erase_node(node)
        _drop_unread(module, node.target)
        return held
    read = _replaced(module, node, name)
    if read.name != name:
        raise RuntimeError(
            f"{read.name}: its graph has given {name}, the name the set "
            "holds its tensor under, to another node"
        )
    return read


def _set_attr(module: GraphModule, target: str, value) -> None:
    """Set dotted ``get_attr`` target ``target`` of ``module`` to ``value``;
    ``None`` deletes it."""
    path, _, attr = target.rpartition(".")
    parent = fetch_attr(module, path) if path else module
    if value is None:
        delattr(parent, attr)
    else:
        setattr(parent, attr, value)


def _drop_unread(module: GraphModule, target: str) -> None:
    """Delete ``module``'s attribute ``target`` once no ``get_attr`` reads
    it."""
    if not module.graph.find_nodes(op="get_attr", target=target):
        _set_attr(module, target, None)


def _register(module: GraphModule, name: str, tensor) -> str:
    """Register ``tensor`` on ``module`` under a free attribute name made
    from ``name``; the attribute name."""
    for index in itertools.count():
        attr = name if index == 0 else f"{name}_{index}"
        if not hasattr(module, attr):
            break
    module.register_buffer(attr, tensor)
    return attr


def _ahead_of(node: Node, before: Node) -> None:
    """Move ``get_attr`` ``node`` ahead of ``before`` when it comes after
    it."""
    for other in node.graph.nodes:
        if other is node:
            return
        if other is before:
            before.prepend(node)
            return


def _new_read(module: GraphModule, stored, name, facts, before) -> Node:
    """A new ``get_attr`` of ``module`` reading ``stored``, of an attribute
    made from ``name``, written ahead of ``before``, its ``meta`` holding
    ``facts``: what the set keys ``stored`` by, its owner name or its
    producer."""
    with module.graph.inserting_before(before):
        read = module.graph.get_attr(_register(module, name, stored))
    read.meta.update(facts)
    propagate_shape(read, module)
    return read


def _read_through_views(member: _Member, read: Node) -> None:
    """Point ``member``'s readers at ``read``, the stored tensor, through
    each view step of its producer replayed in its program."""
    module, node = member.module, member.node
    graph = module.graph
    local = {member.base_node: read}
    for step in member.views:
        target = _RESHAPE if step.target is torch.reshape else step.target
        args, kwargs = map_arg((step.args, step.kwargs), lambda n: local[n])
        with graph.inserting_before(node):
            local[step] = graph.call_function(target, args, kwargs)
        local[step].meta["dtype"] = node.meta.get("dtype")
        propagate_shape(local[step], module)
    node.replace_all_uses_with(local[member.views[-1]])
    graph.erase_node(node)
    _drop_unread(module, node.target)


def _share(group: Sequence[_Member]) -> None:
    """Store the constants of ``group``, one derivation held by several
    programs, as one tensor read by one ``get_attr`` per graph, under the
    name of the first that holds that tensor as it is (else of the first),
    each program reading it through its own views."""
    plain = [m for m in group if not m.views]
    first = plain[0] if plain else group[0]
    name = first.node.name
    if plain:
        stored = first.value
        facts = {
            key: first.node.meta[key]
            for key in (OWNER, "producer")
            if key in first.node.meta
        }
    else:
        producer = _base_producer(first)
        with materialized_values():
            stored = producer()
        base = first.base_node
        if base.op == "get_attr" and OWNER in base.meta:
            # The views read a model tensor as it is.
            facts = {OWNER: base.meta[OWNER]}
        else:
            facts = {"producer": producer}
    reads = {}
    for member in plain:
        module, node = member.module, member.node
        if member.value is not stored:
            _set_attr(module, node.target, stored)
        read = reads.get(module)
        if read is None:
            reads[module] = node
            continue
        # One graph holding one derivation twice reads it once.
        _ahead_of(read, node)
        node.replace_all_uses_with(read)
        module.graph.erase_node(node)
        _drop_unread(module, node.target)
    for member in group:
        if not member.views:
            continue
        module = member.module
        read = reads.get(module)
        if read is None:
            read = _new_read(module, stored, name, facts, member.node)
            reads[module] = read
        _ahead_of(read, member.node)
        if "dtype" in member.node.meta:
            read.meta["dtype"] = member.node.meta["dtype"]
        _read_through_views(member, read)
    _name_reads(reads, name)


def share_weights(
    programs: Mapping[str, GraphModule], stored: "StoredWeights"
) -> None:
    """Store each tensor the programs hold once, in one form, under one
    name (the module docstring's rules), in place, and record in
    ``stored`` what the set now holds.

    A buffer a program writes (state) keeps its form; only an owned one's
    name is shared.

    Args:
        programs: The transformed programs of one set, by name, in the
            order they run.
        stored: The set's record, holding no program yet: it takes each
            program's buffers as the set's tensors and the name and tensor
            of each, so a program lowered later adopts them
            (``StoredWeights.adopt``).
    """
    graphs = list(programs.values())
    keys = stored.keys
    groups: Dict[int, list] = {}
    for program, graph in enumerate(graphs):
        for module in _graph_modules(graph):
            written = state_buffers(module)
            tables = set().union(
                *map(quant_param_arg_nodes, module.graph.nodes)
            )
            for node in list(module.graph.find_nodes(op="get_attr")):
                # A table or scalar an op takes whole is stored nowhere: the
                # set has no copy of it to keep once.
                if passed_whole(node, tables):
                    continue
                member = _member(program, module, node, keys)
                if member is None:
                    continue
                if node.target in written and member.views:
                    continue
                groups.setdefault(member.base, []).append(member)
    for group in groups.values():
        if len({member.program for member in group}) > 1:
            _share(group)
    _name_one_tensor_each(programs, keys, stored.named)
    for graph in graphs:
        for module in _graph_modules(graph):
            module.graph.lint()
            module.recompile()
            stored.members[module] = _buffer_names(module)
            stored.record(module)


def _buffer_names(module: GraphModule) -> set:
    """The name of every buffer (``get_attr``) of ``module``'s own
    graph."""
    return {node.name for node in module.graph.find_nodes(op="get_attr")}


def _buffer_key(module: GraphModule, node: Node, keys: _Keys, written):
    """What tensor ``get_attr`` ``node`` of ``module`` names, for telling
    two buffers of one name apart: a state (its target in ``written``) by
    the tensor itself, a constant by everything that computes it
    (``_full_key``); a fresh object for a constant the set has no key for,
    which matches no other."""
    if node.target in written:
        return ("state", id(fetch_attr(module, node.target)))
    return _full_key(module, node, keys) or object()


def _name_one_tensor_each(
    programs: Mapping[str, GraphModule], keys: _Keys, named: dict
) -> None:
    """Rename, in a later program, a buffer whose name an earlier program
    gives another tensor, so a name names one tensor in the whole set;
    ``named`` maps each name taken to its tensor's key (``_buffer_key``)
    and takes the names of ``programs``.

    A constant of another derivation (``_full_key``), or one the set has
    no key for, takes FX's next free name.  A state buffer is the one
    tensor the programs write in place, never a copy, so the tensor itself
    tells it: programs that hand a state on (a prefill storing into the
    decode's caches) read one tensor and keep its name, while a different
    state under a name an earlier program took is named
    ``<program>_<name>``, as ``Program.state`` names it
    ``<stage>.<target>``."""
    for program, graph in programs.items():
        own = {}
        for module in _graph_modules(graph):
            written = state_buffers(module)
            for node in list(module.graph.find_nodes(op="get_attr")):
                tensor = fetch_attr(module, node.target)
                if not isinstance(tensor, torch.Tensor):
                    continue
                state = node.target in written
                key = _buffer_key(module, node, keys, written)
                held = named.get(node.name)
                if held is not None and held != key:
                    reads = {module: node}
                    taken = {n.name for n in module.graph.nodes}
                    avoid = {node.name} | set(named) | set(own) | taken
                    name = f"{program}_{node.name}" if state else node.name
                    _name_reads(reads, name, avoid)
                    node = reads[module]
                own.setdefault(node.name, key)
        for name, key in own.items():
            named.setdefault(name, key)


# --------------------------------------------------------------------------
# What the compiled programs decided
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """Where one weight-side operand of a stacked linear sits in the
    stacked tensor: features ``start`` to ``start + size`` along ``dim``,
    one part after another, or, interleaved in blocks of ``block``, block
    ``index`` of each ``count * block`` features.

    Attributes:
        stacked: The stacked tensor's name.
        tensor: The stacked tensor.
        dim: The dim holding the features.
        start: The part's first feature, for parts one after another.
        size: The part's features.
        block: The interleave block; ``None`` for parts one after another.
        count: The parts interleaved.
        index: The part's place among them.
    """

    stacked: str
    tensor: torch.Tensor
    dim: int
    start: int
    size: int
    block: Optional[int]
    count: int
    index: int


@dataclass
class StoredWeights:
    """The tensors the programs of a set hold, as the set stores them.

    Attributes:
        keys: The keys of the set's derivations (``_Keys``), one numbering
            for every program, the ones lowered later too.
        named: Each name a tensor of the set takes -> that tensor's key
            (``_buffer_key``).
        tensors: Each constant the set holds, by everything that computes
            it (``_full_key``) -> its name, its tensor and what it is keyed
            by (its owner name or producer), the first a program holds.
        layouts: Each constant the layout decision decided, by its key
            (``constant_key``) -> the form it is stored in, ``(shape,
            dims)`` of the view it is stored through, or None for as it
            is (``decide_stored_layouts``).
        held: The name of every tensor of the set a compiled program holds.
        windows: A weight-side operand an earlier program stacked with its
            siblings, by its name -> its ``Window`` of the stacked tensor.
        members: Each graph module of the set's programs (a program, a
            ``cond`` branch) -> the names of its buffers that are tensors
            of the set, each the name of one tensor in the whole set.  Any
            other buffer of the module is its program's own.
        state_orders: Each state buffer whose dim the programs hold in
            another order, by tensor id -> that ``DimOrder``
            (``reorder_stepped_reads``), which a program lowered later
            takes too; None until the set's programs are lowered.
    """

    keys: _Keys = field(default_factory=_Keys)
    named: dict = field(default_factory=dict)
    tensors: dict = field(default_factory=dict)
    layouts: dict = field(default_factory=dict)
    held: set = field(default_factory=set)
    windows: Dict[str, Window] = field(default_factory=dict)
    members: Dict[GraphModule, set] = field(default_factory=dict)
    state_orders: Optional[dict] = None

    def is_member(self, module: GraphModule, node: Node) -> bool:
        """Whether buffer ``node`` of ``module`` is a tensor of the set."""
        return node.name in self.members.get(module, ())

    def constant_key(self, module: GraphModule, node: Node) -> Optional[int]:
        """Which constant does ``get_attr`` ``node`` of ``module`` read, the
        same in every program of the set: its key, by its owner name, its
        producer or its value (``_Keys``); None for one the set has no key
        for (a stand-in no producer computes)."""
        producer = node.meta.get("producer")
        try:
            if producer is None:
                tensor = fetch_attr(module, node.target)
                return self.keys.stored(node, tensor, False)
            output = next(iter(producer.graph.find_nodes(op="output")))
            return self.keys.of(producer, output.args[0])
        except _Unkeyed:
            return None

    def record(self, module: GraphModule) -> None:
        """Record the name and tensor of each constant ``module`` holds that
        the set has not recorded yet (``tensors``)."""
        written = state_buffers(module)
        for node in module.graph.find_nodes(op="get_attr"):
            tensor = fetch_attr(module, node.target)
            if not isinstance(tensor, torch.Tensor) or node.target in written:
                continue
            key = _full_key(module, node, self.keys)
            if key is not None:
                facts = {
                    fact: node.meta[fact]
                    for fact in (OWNER, "producer")
                    if fact in node.meta
                }
                self.tensors.setdefault(key, (node.name, tensor, facts))

    def held_tensor(self, producer: GraphModule) -> Optional[torch.Tensor]:
        """The tensor the set holds that ``producer`` computes, as it is;
        None for one it does not hold."""
        output = next(iter(producer.graph.find_nodes(op="output")))
        try:
            key = self.keys.of(producer, output.args[0])
        except _Unkeyed:
            return None
        held = self.tensors.get((key, ()))
        return None if held is None else held[1]

    def adopt(self, graph: GraphModule, program: str) -> None:
        """Make ``graph``, a program of the set lowered after the others,
        hold what they hold, in place, leaving them as they are: a
        constant the set holds is that tensor under its name, read as it
        is or through the regroupings it differs by, and any other buffer
        takes a name no other tensor of the set has (``share_weights``'
        rules, with the set's earlier programs first).  Its buffers become
        tensors of the set.

        Args:
            graph: The transformed program.
            program: Its name, which names a state of its own whose name
                another tensor of the set has.

        Raises:
            RuntimeError: ``graph`` has given the name of a tensor it holds
                to another node, so it cannot take that name.
        """
        for module in _graph_modules(graph):
            written = state_buffers(module)
            tables = set().union(
                *map(quant_param_arg_nodes, module.graph.nodes)
            )
            for node in list(module.graph.find_nodes(op="get_attr")):
                tensor = fetch_attr(module, node.target)
                if not isinstance(tensor, torch.Tensor):
                    continue
                if node.target not in written and not passed_whole(
                    node, tables
                ):
                    node = self._adopt_constant(module, node)
                key = _buffer_key(module, node, self.keys, written)
                held = self.named.get(node.name)
                if held is not None and held != key:
                    name = node.name
                    if node.target in written:
                        name = f"{program}_{name}"
                    taken = {n.name for n in module.graph.nodes}
                    avoid = {node.name} | set(self.named) | taken
                    reads = {module: node}
                    _name_reads(reads, name, avoid)
                    node = reads[module]
                self.named.setdefault(node.name, key)
            module.graph.lint()
            module.recompile()
            self.members[module] = _buffer_names(module)
            self.record(module)

    def _adopt_constant(self, module: GraphModule, node: Node) -> Node:
        """``get_attr`` ``node`` of ``module`` made to read the tensor the
        set holds for it under that tensor's name: the very tensor, or the
        one it is a regrouping of, read through those regroupings
        (``_read_through_views``).  The node that now reads it; ``node``
        itself for a constant the set does not hold."""
        member = _member(0, module, node, self.keys)
        if member is None:
            return node
        full = _full_key(module, node, self.keys)
        if full in self.tensors:
            name, tensor, _ = self.tensors[full]
            if tensor is not member.value:
                _set_attr(module, node.target, tensor)
            return _named_exactly(module, node, name)
        base = self.tensors.get((member.base, ()))
        if not member.views or base is None:
            return node
        name, tensor, facts = base
        read = _new_read(module, tensor, name, facts, node)
        if "dtype" in node.meta:
            read.meta["dtype"] = node.meta["dtype"]
        _read_through_views(member, read)
        return _named_exactly(module, read, name)

    def hold(self, graph: GraphModule) -> None:
        """Record the tensors of the set compiled program ``graph`` holds:
        the members it still reads, and each tensor its compile stacked
        weights into (a stacked tensor no program held before)."""
        stacked = {window.stacked for window in self.windows.values()}
        made = stacked - self.held
        for module in _graph_modules(graph):
            names = _buffer_names(module)
            members = self.members.get(module, set()) & names
            members |= names & made
            self.members[module] = members
            self.held |= members

    def read_windows(self, module: GraphModule) -> None:
        """Point every reader of a weight an earlier program stacked at
        its window of the stacked tensor, in place: a slice of the stacked
        ``get_attr``, or for interleaved parts the view of its blocks and
        a slice of them, its last view carrying the window
        (``WINDOW_META``).  A name names one tensor in the set
        (``share_weights``), so the node of a part's name is that part.

        Raises:
            RuntimeError: A state buffer carries a stacked part's name, which
                no constant can share with a state.
        """
        graph = module.graph
        reads = {}
        written = state_buffers(module)
        for node in list(graph.find_nodes(op="get_attr")):
            window = self.windows.get(node.name)
            if window is None:
                continue
            if node.target in written:
                raise RuntimeError(
                    f"{node.name}: a state buffer named as a weight an "
                    "earlier program of the set stacked"
                )
            read = reads.get(window.stacked)
            if read is None:
                target = _register(module, window.stacked, window.tensor)
                read = _named_read(module, target, window.stacked, node)
                if read.name != window.stacked:
                    raise RuntimeError(
                        f"{node.name}: its graph has a node named "
                        f"{window.stacked}, the name of the stacked tensor "
                        "an earlier program of the set stores it in"
                    )
                if "dtype" in node.meta:
                    read.meta["dtype"] = node.meta["dtype"]
                propagate_shape(read, module)
                reads[window.stacked] = read
                self.members.setdefault(module, set()).add(window.stacked)
            with graph.inserting_before(node):
                view = _window_view(graph, module, read, window, node)
            view.meta[WINDOW_META] = window
            node.replace_all_uses_with(view)
            graph.erase_node(node)
            _drop_unread(module, node.target)
        graph.lint()
        module.recompile()


def _window_view(graph, module, read, window, node):
    """``window`` of the stacked tensor ``read`` as nodes of ``graph``,
    each with its value and ``node``'s stored dtype; the last one."""
    meta = {"dtype": node.meta["dtype"]} if "dtype" in node.meta else {}

    def call(target, *args):
        made = graph.call_function(target, args)
        made.meta.update(meta)
        propagate_shape(made, module)
        return made

    shape = list(window.tensor.shape)
    dim = window.dim % len(shape)
    if window.block is None:
        view = call(_SLICE, read, dim, window.start, window.start + window.size)
    else:
        interleave = Interleave(dim, window.block, window.count, window.index)
        view = read
        for target, args in interleaved_window_steps(
            shape, interleave, window.size
        ):
            view = call(target, view, *args)
    if tuple(view.value.shape) != tuple(node.value.shape):
        raise RuntimeError(
            f"{node.name}: its window of {window.stacked} is "
            f"{list(view.value.shape)}, not {list(node.value.shape)}"
        )
    return view
