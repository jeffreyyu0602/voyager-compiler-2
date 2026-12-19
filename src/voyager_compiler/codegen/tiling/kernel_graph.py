"""A kernel as a backend's ``select_instructions`` reads it.

``read_kernel`` copies a kernel -- a bare op or a merged group's submodule --
into one flat graph with the facts a pass list needs beside it: every value's
shape and dtypes, the inputs passed whole, the results.  ``split_at_cat``
rewrites such a kernel with its ``cat`` moved to its results, and
``load_moves`` names the data moves on its inputs one load can do, and
``store_moves`` has each result's store do the permutes behind it.  Nothing here
knows a target: which ops share a pass, on which unit, is the backend's rule.
"""

import math
import operator
from dataclasses import dataclass, field, replace

import torch
from torch.fx import Graph, GraphModule, Node

from voyager_compiler.codegen.iteration_space import loop_anchor
from voyager_compiler.codegen.node_info import (
    BLOCK_QUANTIZE_OP_NAMES,
    PERMUTE_OP_NAMES,
    commutes_with_views,
    inverse_permutation,
    is_broadcast_op,
    is_computed_from_no_input,
    is_data_move,
    is_elementwise_node,
    is_view,
    is_window,
    kernel_inputs,
    last_two_swapped,
    op_name,
    out_of_place,
    permutation,
    quant_param_arg_nodes,
    repeated_dims,
    window_start,
    window_step,
)
from voyager_compiler.codegen.tiling.runtime_model import (
    CannotFuse,
)
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.shape_prop import get_arg_value, set_node_value


@dataclass
class KernelGraph:
    """A kernel in one flat graph, with what its pass list is made from.

    Attributes:
        node: The kernel's node in the model graph.
        graph: Its ops: one placeholder per kernel input, then the compute
            ops, each multi-output op followed by a ``getitem`` per result.
        inputs: The placeholders; position ``i`` is kernel input ``i``.
        names: Each placeholder's buffer name.
        whole: The placeholders passed whole -> whether the model
            computes the value from no input (a constant): a lookup table,
            or a one-element value whatever computes it.
        results: The values the kernel returns, in result order.
        shapes: Each tensor value's untiled shape.
        dtypes: Each tensor value's element type.
        logical: Each tensor value's stored (quantized) dtype, ``None``
            when it is stored as ``dtypes`` says.
        input_pieces: The placeholders that stand for a piece of a kernel
            input (``split_at_cat``) -> ``(input, offsets)``: the
            placeholder of the whole input and where the piece starts in
            it, per dim.  A piece follows the kernel's inputs in
            ``inputs``.
        result_pieces: The results that are a piece of a kernel result ->
            ``(position, offsets, shape)``: which result, where the piece
            starts in it and the result's whole shape; ``(position, None,
            None)`` for a result stored whole beside the pieces.
        chosen_loop_shape: The loop space, once chosen (``loop_shape``);
            a kernel rewritten piece by piece keeps the loop space of the
            kernel it was cut from.
        chosen_anchors: The values whose dims are the loop axes, once
            chosen (``loop_anchors``).
        input_reads: The placeholders that stand for a second read of a
            kernel input (``read_again``) -> the input's placeholder.  One
            follows the kernel's inputs in ``inputs``.
        stored_moves: The results whose store does a permute behind them
            (``store_moves``) -> their ``StoreMove``.
    """

    node: Node
    graph: Graph
    inputs: list
    names: dict
    whole: dict
    results: list
    shapes: dict = field(default_factory=dict)
    dtypes: dict = field(default_factory=dict)
    logical: dict = field(default_factory=dict)
    input_pieces: dict = field(default_factory=dict)
    result_pieces: dict = field(default_factory=dict)
    chosen_loop_shape: tuple = None
    chosen_anchors: tuple = None
    input_reads: dict = field(default_factory=dict)
    stored_moves: dict = field(default_factory=dict)

    @property
    def loop_anchors(self):
        """Which values have the loop space's dims, one loop axis each?
        The kernel's ``loop_anchor``: its strong anchor's result, else its
        widest stream end.  A kernel rewritten piece by piece
        (``split_at_cat``) keeps the anchor of the kernel it was cut from,
        as that value or its pieces."""
        if self.chosen_anchors is None:
            self.chosen_anchors = (loop_anchor(self.graph, self.results),)
        return self.chosen_anchors

    @property
    def loop_shape(self):
        """Which loop space does the kernel run over?  Its anchor's shape
        (``loop_anchors``), the iteration shape the normalizer chooses for
        it, the one a backend's planner tiles."""
        if self.chosen_loop_shape is None:
            self.chosen_loop_shape = tuple(self.loop_anchors[0].shape)
        return self.chosen_loop_shape

    @property
    def ops(self):
        """The compute and shape ops, in order, ``getitem``s left out."""
        return [
            n
            for n in self.graph.nodes
            if n.op == "call_function" and n.target is not operator.getitem
        ]

    def values_of(self, node):
        """The tensor values ``node`` makes: itself, or its ``getitem``s."""
        if node in self.shapes:
            return [node]
        return sorted(
            (u for u in node.users if u.target is operator.getitem),
            key=lambda u: u.args[1],
        )

    def readers(self, value):
        """The ops reading ``value``, a ``getitem`` standing for nothing."""
        return [u for u in value.users if u.op == "call_function"]

    def read_again(self, value, readers):
        """``value`` made a second time, for ``readers``, which read the
        copy in its place; the copy.

        A value read with two tile maps cannot sit in one buffer, so it is
        made once per map, as Inductor keys a load by buffer and index: a
        kernel input is loaded again into a buffer of its own (a new
        placeholder, ``input_reads``), and a value the kernel computes is
        computed again from copies of the values it is computed from.  An
        input passed whole is read whole by every reader and never copied.

        Args:
            value: A kernel input or a value the kernel computes.
            readers: The ops that read the copy instead.

        Raises:
            CannotFuse: Making ``value`` again would compute the kernel's
                matrix op a second time.
        """
        copies = {}
        copy = self._copy_of(value, copies)
        for reader in readers:
            reader.replace_input_with(value, copy)
        return copy

    def _copy_of(self, value, copies):
        """``value`` made again (``read_again``), each value it is computed
        from made again once, ``copies`` holding what is made so far."""
        if value in copies:
            return copies[value]
        if value in self.whole:
            return value
        if value.op == "placeholder":
            copy = self._read_input_again(value)
        elif value.target is operator.getitem:
            parent = self._copy_of(value.args[0], copies)
            copy = next(
                user
                for user in parent.users
                if user.target is operator.getitem
                and user.args[1] == value.args[1]
            )
        else:
            if is_gemm_op(value):
                # A kernel holds one matrix op: a value made from its result
                # cannot be made again through it.
                raise CannotFuse(
                    f"{value.name}: a value made from it is read with two tile "
                    "maps, and making it again would compute the matrix op "
                    "twice"
                )
            for operand in value.all_input_nodes:
                self._copy_of(operand, copies)
            last = max(
                [value] + self.values_of(value),
                key=list(self.graph.nodes).index,
            )
            with self.graph.inserting_after(last):
                copy = self.graph.node_copy(
                    value, lambda node: copies.get(node, node)
                )
            _record(self, copy, value.value, value.meta.get("dtype"))
        copies[value] = copy
        return copy

    def _read_input_again(self, placeholder):
        """A new placeholder standing for a second read of the kernel input
        ``placeholder``, named after it."""
        source = self.input_reads.get(placeholder, placeholder)
        count = 1 + sum(1 for s in self.input_reads.values() if s is source)
        taken = set(self.names.values())
        name = f"{self.names[source]}_read{count}"
        while name in taken:
            name += "_"
        last = [n for n in self.graph.nodes if n.op == "placeholder"][-1]
        with self.graph.inserting_after(last):
            copy = self.graph.placeholder(name)
        self.names[copy] = name
        _record(self, copy, placeholder.value, placeholder.meta.get("dtype"))
        self.input_reads[copy] = source
        self.inputs.append(copy)
        return copy

    def signature(self):
        """What a pass list of the kernel depends on, hashable: every
        node's op, its literal arguments, the position of each node it
        reads, each value's shape and dtypes, and whether an input is
        passed whole, as a constant or not.  Kernels with equal
        signatures have equal lists under every tiling, up to the names of
        their inputs' buffers, which the signature leaves out."""
        position = {n: i for i, n in enumerate(self.graph.nodes)}

        def literal(argument):
            if isinstance(argument, Node):
                return ("node", position[argument])
            if isinstance(argument, (list, tuple)):
                return tuple(literal(a) for a in argument)
            if isinstance(argument, dict):
                return tuple(
                    (key, literal(value)) for key, value in argument.items()
                )
            return repr(argument)

        entries = []
        for node in self.graph.nodes:
            operands = literal(node.args)
            if node.target in _COMMUTATIVE and all(
                isinstance(operand, Node) for operand in node.args
            ):
                # Either operand order prices alike: one search serves both.
                operands = tuple(sorted(operands))
            entries.append(
                (
                    node.op,
                    "" if node.op == "placeholder" else str(node.target),
                    operands,
                    literal(node.kwargs),
                    self.shapes.get(node),
                    str(self.dtypes.get(node)),
                    self.logical.get(node),
                    self.whole.get(node),
                )
            )
        return tuple(entries)


# Ops whose two operands may be swapped without changing the result.
_COMMUTATIVE = (torch.ops.aten.add.Tensor, torch.ops.aten.mul.Tensor)


def _record(kernel, new, value, logical):
    """Record ``new``'s shape and dtypes from the traced ``value`` and the
    stored dtype ``logical`` of the node it was copied from."""
    # The shared node queries read a node's own ``value`` and stored dtype.
    set_node_value(new, value)
    if logical is not None:
        new.meta["dtype"] = logical
    if isinstance(value, torch.Tensor):
        kernel.shapes[new] = tuple(value.shape)
        kernel.dtypes[new] = value.dtype
        kernel.logical[new] = logical if isinstance(logical, str) else None
        return
    if not isinstance(value, (tuple, list)):
        return
    # A multi-output op: its results are read through ``getitem``s.
    users = {u.args[1]: u for u in new.users if u.target is operator.getitem}
    for index, element in enumerate(value):
        item = users.get(index)
        if item is None:
            item = kernel.graph.call_function(operator.getitem, (new, index))
            # Appended at the end; move it behind its op.
            new.append(item)
        if isinstance(logical, (tuple, list)):
            _record(kernel, item, element, logical[index])
        else:
            _record(kernel, item, element, None)


def read_kernel(node):
    """Kernel ``node`` -- a bare compute op or a merged group's
    ``call_module`` -- as a :class:`KernelGraph`.

    A group's inputs are named by its submodule's placeholders, a bare op's
    by their position (``in0``, ``in1``).

    Raises:
        ValueError: A group whose submodule was not recorded on the node.
    """
    graph = Graph()
    kernel = KernelGraph(node, graph, [], {}, {}, [])
    outer_inputs = kernel_inputs(node)

    if node.op == "call_module":
        submodule = node.meta.get("submodule")
        if not isinstance(submodule, GraphModule):
            raise ValueError(f"{node.name}: a group without its submodule")
        source_nodes = list(submodule.graph.nodes)
    else:
        source_nodes = [node]

    remap = {}
    if node.op == "call_module":
        placeholders = [n for n in source_nodes if n.op == "placeholder"]
        first_read = {}
        for placeholder, outer in zip(placeholders, outer_inputs):
            new = graph.placeholder(placeholder.name)
            remap[placeholder] = new
            kernel.names[new] = placeholder.name
            _record(kernel, new, outer.value, outer.meta.get("dtype"))
            # A value passed again is a second read of the first input.
            first = first_read.setdefault(outer, new)
            if first is not new:
                kernel.input_reads[new] = first
    else:
        for position, outer in enumerate(outer_inputs):
            new = graph.placeholder(f"in{position}")
            remap[outer] = new
            kernel.names[new] = f"in{position}"
            _record(kernel, new, outer.value, outer.meta.get("dtype"))
    kernel.inputs = list(remap.values())
    outer_of = dict(zip(kernel.inputs, outer_inputs))

    for source in source_nodes:
        if source.op != "call_function":
            continue
        if source.target is operator.getitem:
            # ``_record`` gave its op one ``getitem`` per result.
            parent, index = remap[source.args[0]], source.args[1]
            remap[source] = next(
                user
                for user in parent.users
                if user.target is operator.getitem and user.args[1] == index
            )
            continue
        new = graph.node_copy(source, remap.__getitem__)
        # A pass writes where its buffers say, never over an operand an
        # in-place op names.
        new.target = out_of_place(new.target)
        remap[source] = new
        _record(kernel, new, source.value, source.meta.get("dtype"))

    if node.op == "call_module":
        output = next(n for n in source_nodes if n.op == "output").args[0]
        returned = output if isinstance(output, (tuple, list)) else [output]
        returned = [remap[n] for n in returned]
    else:
        returned = [remap[node]]
    for value in returned:
        kernel.results.extend(kernel.values_of(value))
    graph.output(tuple(kernel.results))

    # A lookup table is a parameter of its op, and a one-element value an
    # operand its instruction carries.  Neither is loaded.
    tables = set()
    for op in kernel.ops:
        tables |= quant_param_arg_nodes(op)
    for placeholder in kernel.inputs:
        single = math.prod(kernel.shapes[placeholder]) == 1
        if placeholder in tables or single:
            outer = outer_of[placeholder]
            kernel.whole[placeholder] = is_computed_from_no_input(outer)
    return kernel


@dataclass(frozen=True)
class LoadMove:
    """A chain of data moves on a kernel input (``is_data_move``), with the
    views and the permute behind them, which the input's DMA load does as
    it copies (fusion README, Layout ops): one strided read of the input
    (``composed_load``), which lands the tile the kernel reads.

    Attributes:
        source: The kernel input's placeholder.
        nodes: The moves, the one reading ``source`` first, then ``views``;
            the last is the value the kernel's ops read.
        views: The views behind the moves, then a permute behind them and
            the views behind it; empty for none.
        permutation: Dim ``i`` of the tile the load lands holds dim
            ``permutation[i]`` of the input as the load views it; ``None``
            for that view's own order.
        region: ``(offsets, sizes, strides)`` of the window of the input the
            moves keep, per dim of the input as the load views it, as a
            ``voyager.subview`` names it: from ``offsets``, ``sizes``
            elements, every ``strides``-th one; ``None`` for the whole input.
        pad: The fill before the input's first element, per dim of the
            landed tile; ``None`` for no pad.
        bounds: The input's extent, per dim of the landed tile, which a
            padded block is clipped to; ``None`` for no pad.
        pad_value: The fill a pad writes.
        pieces: For each dim of the value the kernel reads, the parts of
            landed dims it holds, outermost first: ``(landed dim, length,
            step)``, ``length`` elements ``step`` apart of that landed dim
            (none for a dim of one element a view added); a landed dim not
            named is one of one element a view dropped.  ``None`` when the
            landed dims are the value's.
        repeat: How many times the chain repeats each dim of the landed
            tile, which the load reads by block index (element ``i`` of a
            dim repeated ``r`` times is the input's ``i // r``, a GQA head's
            KV head, ``InputSpec.repeat``); ``None`` for no repeat.
        source_shape: The shape the load views the input as, each input dim
            a view splits cut in its parts; ``None`` for the input's own.
    """

    source: Node
    nodes: tuple
    views: tuple = ()
    permutation: tuple = None
    region: tuple = None
    pad: tuple = None
    bounds: tuple = None
    pad_value: float = 0.0
    pieces: tuple = None
    repeat: tuple = None
    source_shape: tuple = None

    @property
    def viewed(self):
        """Whether views take part in the load: behind its moves, or
        between them adding or dropping dims of one element."""
        return bool(self.views) or self.pieces is not None


_PERMUTE = torch.ops.aten.permute.default
_RESHAPE = torch.ops.aten.reshape.default
_REPEAT = torch.ops.aten.repeat.default
_VIEW = torch.ops.aten.view.default


@dataclass(frozen=True)
class StoreMove:
    """The permutes behind a value a kernel computes, which the value's DMA
    store does as it copies (fusion README, Layout ops): the kernel keeps
    the value's tile as it computes it, and the store writes each element
    where the permuted value holds it.

    Attributes:
        shape: The permuted value's shape, the DRAM tensor the kernel
            returns.
        permutation: Dim ``i`` of the computed value is dim
            ``permutation[i]`` of the permuted one.
    """

    shape: tuple
    permutation: tuple


def _permuted_cone(kernel, permutes):
    """The ops ``_sink_permutes`` moves ``permutes``, permutes of one order,
    behind, in graph order: every op reading one of them or of these ops,
    each a slice of one or an elementwise op whose other operands of more
    than one element are kernel inputs of its rank, which their loads
    permute back (``commutes_with_views``).  ``None`` when another op reads
    one, a permute is a kernel result, or one permutes a value a load lands
    (``_is_loaded``), which that load permutes instead (``load_moves``)."""
    if set(permutes) & set(kernel.results) or any(
        _is_loaded(kernel, permute.args[0]) for permute in permutes
    ):
        return None
    rank = len(kernel.shapes[permutes[0]])
    members, cone = set(permutes), []
    for node in kernel.graph.nodes:
        if node.op != "call_function" or not (
            set(node.all_input_nodes) & members
        ):
            continue
        others = [
            arg
            for arg in node.all_input_nodes
            if arg not in members and math.prod(kernel.shapes[arg]) > 1
        ]
        inputs_beside = all(
            arg.op == "placeholder"
            and arg not in kernel.whole
            and len(kernel.shapes[arg]) == rank
            for arg in others
        )
        elementwise = is_elementwise_node(node) and (
            not others or (commutes_with_views(node) and inputs_beside)
        )
        if node.target is not _SLICE and not elementwise:
            return None
        members.add(node)
        cone.append(node)
    return cone


def _permuted_input(kernel, placeholder, order, ahead_of):
    """``placeholder`` permuted by ``order``, made ahead of op ``ahead_of``
    (the cone's first op), or right behind the placeholder when it comes
    later, so that it stands where the input stood for the cone: a view
    when the permute moves dims of one element only (``is_view``), which
    its readers read where the input is kept."""
    value = placeholder.value.permute(order)
    moved = [d for d in order if placeholder.value.shape[d] > 1]
    target, shape = _PERMUTE, list(order)
    if moved == sorted(moved):
        target, shape = _VIEW, list(value.shape)
    position = {node: index for index, node in enumerate(kernel.graph.nodes)}
    place = kernel.graph.inserting_before(ahead_of)
    if position[placeholder] > position[ahead_of]:
        place = kernel.graph.inserting_after(placeholder)
    with place:
        made = kernel.graph.call_function(target, (placeholder, shape))
    _record(kernel, made, value, kernel.logical[placeholder])
    return made


def _sink_permutes(kernel, stores_permutation):
    """Move the permutes of values the kernel computes behind the ops that
    lead from them to results (``_permuted_cone``), so that they end each
    result's chain of moves (``store_moves``): an elementwise op computes
    each element alike in any dim order, a slice of a permuted value is the
    permuted slice along the dim it holds, and an input another operand
    reads is permuted back on its load.  The permutes of one order move
    together, their cones joined (the pieces of a cat each permuted,
    ``split_at_cat``), else each alone.  The ops then run in the order of
    the permutes' operands, and a result's store writes its tile through
    the permute, a piece of a cat at its run of the cat.  A permute whose
    order the store does not write (``stores_permutation``) stays where it
    is, an op of the kernel.
    """
    by_order = {}
    for node in kernel.graph.nodes:
        # A placeholder may carry a permute's name: a host permute's value.
        if node.op == "call_function" and op_name(node) in PERMUTE_OP_NAMES:
            order = permutation(node, len(kernel.shapes[node]))
            by_order.setdefault(tuple(order), []).append(node)
    for order, permutes in by_order.items():
        if not stores_permutation(tuple(inverse_permutation(order))):
            continue
        cone = _permuted_cone(kernel, permutes)
        if cone is not None:
            _sink(kernel, permutes, cone, list(order))
            continue
        for permute in permutes:
            cone = _permuted_cone(kernel, [permute])
            if cone is not None:
                _sink(kernel, [permute], cone, list(order))


def _sink(kernel, permutes, cone, order):
    """Move ``permutes``, of dim order ``order``, behind the ops of
    ``cone`` (``_sink_permutes``) when the cone reaches a result."""
    if not set(cone) & set(kernel.results):
        return
    graph = kernel.graph
    undo = inverse_permutation(order)
    members = {*permutes, *cone}
    # Each input an op reads beside the cone -> the input permuted back.
    permuted_back = {}
    for op in cone:
        if op.target is _SLICE:
            dim = get_arg_value(op, 1, "dim", 0) % len(order)
            if len(op.args) > 1:
                op.update_arg(1, order[dim])
            else:
                op.update_kwarg("dim", order[dim])
        else:
            for arg in op.all_input_nodes:
                if arg in members or math.prod(kernel.shapes[arg]) == 1:
                    continue
                if arg not in permuted_back:
                    permuted_back[arg] = _permuted_input(
                        kernel, arg, undo, cone[0]
                    )
                op.replace_input_with(arg, permuted_back[arg])
        for permute in permutes:
            op.replace_input_with(permute, permute.args[0])
        _record(kernel, op, op.value.permute(undo), kernel.logical[op])
    for position, result in enumerate(kernel.results):
        if result not in members:
            continue
        with graph.inserting_after(result):
            moved = graph.call_function(_PERMUTE, (result, order))
        _record(
            kernel, moved, result.value.permute(order), kernel.logical[result]
        )
        kernel.results[position] = moved
        if result in kernel.result_pieces:
            kernel.result_pieces[moved] = kernel.result_pieces.pop(result)
    output = next(n for n in graph.nodes if n.op == "output")
    output.args = (tuple(kernel.results),)
    for permute in permutes:
        for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
            facts.pop(permute, None)
        graph.erase_node(permute)


def store_moves(kernel, stores_permutation):
    """Have the store of each result of ``kernel`` that is a chain of
    permutes behind a value the kernel computes do those permutes, once the
    permutes ahead of elementwise ops are moved behind them
    (``_sink_permutes``).

    The kernel is rewritten in place: the result becomes the computed value,
    the permutes leave the graph and ``KernelGraph.stored_moves`` records
    each result's ``StoreMove``.  A value the kernel also returns as it is
    is stored twice from its one tile: the moved result becomes a view of
    it (``shared_output``).  A chain stops at a permute another op of the
    kernel reads, which a pass computes, and is not taken when the value
    under it is views of a kernel input, of a stepped slice or of a slice of
    a slice.  Under a slice of a computed value, the store reads the slice
    where the value's tile keeps it, through the permutes; the backend's
    planner decides whether its store can.  A piece of a result
    (``split_at_cat``) is stored through the permutes to its run of the
    result, the computed value taking the piece's place.  The store takes
    the longest chain whose order it writes (``stores_permutation``); the
    permutes under it stay ops of the kernel.

    Args:
        kernel: The ``KernelGraph``, rewritten in place.
        stores_permutation: The backend's answer to whether its store
            writes a tile through a ``StoreMove.permutation``
            (``RuntimeModel.stores_permutation``).

    Returns:
        ``kernel``.
    """
    _sink_permutes(kernel, stores_permutation)
    output = next(n for n in kernel.graph.nodes if n.op == "output")
    for position, result in enumerate(list(kernel.results)):
        chain, value = [], result
        while (
            value.op == "call_function"
            and op_name(value) in PERMUTE_OP_NAMES
            and set(value.users) <= {output, *chain[-1:]}
            and (value is result or value not in kernel.results)
        ):
            chain.append(value)
            value = value.args[0]
        while chain and not stores_permutation(_stored_order(kernel, chain)):
            value = chain.pop()
        source = value
        while is_view(source):
            source = source.args[0]
        if is_window(source) and window_step(source) == 1:
            joined = _joined_windows(kernel, source)
            if value is source:
                value = joined
            source = joined.args[0]
        if not chain or source.op != "call_function" or is_window(source):
            continue
        if value in kernel.results:
            # A second result of the value: a view of it, stored from its
            # tile.
            with kernel.graph.inserting_after(value):
                view = kernel.graph.call_function(
                    _VIEW, (value, list(kernel.shapes[value]))
                )
            _record(kernel, view, value.value, kernel.logical[value])
            chain[-1].replace_input_with(value, view)
            value = view
        kernel.stored_moves[value] = StoreMove(
            kernel.shapes[result], _stored_order(kernel, chain)
        )
        kernel.results[position] = value
        if result in kernel.result_pieces:
            kernel.result_pieces[value] = kernel.result_pieces.pop(result)
        output.args = (tuple(kernel.results),)
        for node in chain:
            for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
                facts.pop(node, None)
            kernel.graph.erase_node(node)
    return kernel


def _stored_order(kernel, chain):
    """The ``StoreMove.permutation`` of a store doing ``chain``, permutes
    of a kernel result, the result first: dim ``i`` of the value under the
    chain is dim ``permutation[i]`` of the result."""
    # Dim ``j`` of the result holds dim ``order[j]`` of the value.
    order = list(range(len(kernel.shapes[chain[-1]])))
    for permute in reversed(chain):
        order = [order[d] for d in permutation(permute, len(order))]
    return tuple(inverse_permutation(order))


def _joined_windows(kernel, window):
    """``window``, a unit-step slice, or the one slice of the value under
    it that stands for it when it slices a unit-step slice along the same
    dim: the two windows join into one, which ``window``'s readers read
    instead.

    Returns:
        The slice the readers read.
    """
    inner = window.args[0]
    rank = len(kernel.shapes[window])
    dim = get_arg_value(window, 1, "dim", 0) % rank
    if (
        not is_window(inner)
        or window_step(inner) != 1
        or get_arg_value(inner, 1, "dim", 0) % rank != dim
    ):
        return window
    start = window_start(inner, kernel.shapes[inner.args[0]][dim])
    start += window_start(window, kernel.shapes[inner][dim])
    end = start + kernel.shapes[window][dim]
    with kernel.graph.inserting_before(window):
        joined = kernel.graph.call_function(
            _SLICE, (inner.args[0], dim, start, end)
        )
    _record(kernel, joined, window.value, kernel.logical.get(window))
    _stand_in(kernel, window, joined)
    erased = [window]
    if len(inner.users) == 1:
        # Only ``window`` read the inner window: no pass computes it now.
        erased.append(inner)
    for node in erased:
        for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
            facts.pop(node, None)
        kernel.graph.erase_node(node)
    return joined


_PAD = torch.ops.aten.constant_pad_nd.default
_SHAPED_VIEWS = (
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
)


def _hoist_pads(kernel):
    """Move each pad behind views and permutes of a kernel input's chain of
    moves ahead of them, when every dim it pads is one they carry whole
    (``_carried_dim``): the pad commutes with them there, so the input's
    load pads its block and the views regroup the padded tile (fusion
    README, Layout ops).  A GEMM operand padded to the PE array behind a
    head merge, ``pad(x.permute(...).reshape(h, n, d * e).mT)`` padding
    ``n``, is so loaded.  The views and permutes are each read by the next
    alone, none is a kernel result, and the pad stays behind a view that
    regroups a broadcast's copies."""
    pads = [n for n in kernel.graph.nodes if n.target is _PAD]
    for pad in pads:
        if pad in kernel.results:
            continue
        ahead, node = [], pad.args[0]
        # A view regrouping a broadcast's copies ends a repeat run, which
        # the load reads by block index (``_repeat_run``): the pad stays
        # behind it.
        while (
            node.op == "call_function"
            and (is_view(node) or node.target is _PERMUTE)
            and not (is_view(node) and is_broadcast_op(node.args[0]))
            and node not in kernel.results
            and len(kernel.readers(node)) == 1
        ):
            ahead.append(node)
            node = node.args[0]
        if not ahead or not _loaded_from_input(kernel, node):
            continue
        widths = get_arg_value(pad, 1, "pad")
        rank = len(kernel.shapes[pad])
        # Each padded dim of the pad's operand -> its (before, after) and
        # the dim it is in each value of ``ahead``, then in ``node``.
        padded = {}
        for index in range(len(widths) // 2):
            sides = widths[2 * index], widths[2 * index + 1]
            if not any(sides):
                continue
            dims = [rank - 1 - index]
            for step in ahead:
                dims.append(_carried_dim(kernel, step, dims[-1]))
                if dims[-1] is None:
                    break
            if dims[-1] is None or min(sides) < 0:
                break
            padded[tuple(dims)] = sides
        else:
            _pad_ahead(kernel, pad, ahead, node, padded)


def _loaded_from_input(kernel, node):
    """Whether ``node`` is a kernel input not passed whole, or a chain of
    data moves, views, permutes and broadcasts from one."""
    while node.op == "call_function" and (
        is_data_move(node)
        or is_view(node)
        or node.target is _PERMUTE
        or is_broadcast_op(node)
    ):
        node = node.args[0]
    return node.op == "placeholder" and node not in kernel.whole


def _carried_dim(kernel, step, dim):
    """The dim of ``step``'s operand that dim ``dim`` of ``step``, a view
    or a permute, holds whole and alone; ``None`` when a view merges or
    splits it."""
    if step.target is _PERMUTE:
        return permutation(step, len(kernel.shapes[step]))[dim]
    source, shape = kernel.shapes[step.args[0]], kernel.shapes[step]
    ahead = math.prod(shape[:dim])
    for found, size in enumerate(source):
        if size == shape[dim] and math.prod(source[:found]) == ahead:
            return found
    return None


def _pad_ahead(kernel, pad, ahead, node, padded):
    """Rewrite ``pad(ahead(node))`` as ``ahead(pad(node))``: the pad of
    ``node`` along the dims ``padded`` names (``_hoist_pads``), then the
    views and permutes of ``ahead`` made again on the padded value, each
    view's shape grown along the padded dims."""
    fill = get_arg_value(pad, 2, "value", 0.0)
    source_rank = len(kernel.shapes[node])
    widths = [0] * (2 * source_rank)
    for dims, (before, after) in padded.items():
        index = source_rank - 1 - dims[-1]
        widths[2 * index], widths[2 * index + 1] = before, after
    graph = kernel.graph
    with graph.inserting_before(ahead[-1]):
        made = graph.call_function(_PAD, (node, widths, fill))
    value = torch.ops.aten.constant_pad_nd(node.value, widths, fill)
    _record(kernel, made, value, kernel.logical[node])
    for position in range(len(ahead) - 1, -1, -1):
        step = ahead[position]
        shape = list(kernel.shapes[step])
        for dims, (before, after) in padded.items():
            shape[dims[position]] += before + after
        if step.target in _SHAPED_VIEWS:
            args = (made, shape)
            value = value.reshape(shape)
        else:
            args = (made,) + tuple(step.args[1:])
            value = step.target(value, *step.args[1:])
        with graph.inserting_before(ahead[0]):
            made = graph.call_function(step.target, args, dict(step.kwargs))
        _record(kernel, made, value, kernel.logical[step])
    _stand_in(kernel, pad, made)
    for old in [pad] + ahead:
        for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
            facts.pop(old, None)
        graph.erase_node(old)


def _stand_in(kernel, old, new):
    """Have ``new``, a value equal to ``old``, stand for it in ``kernel``:
    its readers read ``new``, a result or piece of a result ``old`` is
    (``KernelGraph.result_pieces``) is ``new``, and a loop anchor already
    chosen (``KernelGraph.loop_anchors``) is ``new``."""
    old.replace_all_uses_with(new)
    kernel.results = [
        new if result is old else result for result in kernel.results
    ]
    if old in kernel.result_pieces:
        kernel.result_pieces[new] = kernel.result_pieces.pop(old)
    if kernel.chosen_anchors is not None:
        kernel.chosen_anchors = tuple(
            new if anchor is old else anchor for anchor in kernel.chosen_anchors
        )


def load_moves(kernel):
    """Which values of ``kernel`` are a kernel input moved by its load?

    Each chain of data moves (``is_data_move``), permutes and repeats
    (``_repeat_run``) from a kernel input not passed whole, holding a move or
    a ``repeat``, each but the last read by the next alone, is one load of
    the input (``LoadMove``), with the views behind its last move
    (``is_view``), each read by the next alone and none a kernel result,
    then a permute behind those views and the views behind it, alike: the
    last node is the value the kernel reads.  A move that only moves read is
    first made again for each of them but one (``_load_each_branch``), so
    each branch is a load of its own.  Two exceptions read the input
    otherwise: a chain of slices of an input the kernel also reads whole,
    under any of its placeholders, is a window of that input's tile, which is
    loaded once (``PassPlanner._read_input_slice``); and a chain the kernel
    returns is computed by a pass.

    Returns:
        ``{last move: LoadMove}``.

    Raises:
        CannotFuse: A chain no one copy does (``composed_load``), which is
            not built.
    """
    _hoist_pads(kernel)
    _read_pieces_through_whole_loads(kernel)
    read_whole = {
        kernel.input_reads.get(placeholder, placeholder)
        for placeholder in kernel.inputs
        if any(
            not is_data_move(reader) for reader in kernel.readers(placeholder)
        )
    }
    found = {}
    # A branch made again is read from a placeholder ``read_again`` appends
    # to ``kernel.inputs``, which this loop then reaches.
    for placeholder in kernel.inputs:
        if placeholder in kernel.whole:
            continue
        for first in kernel.readers(placeholder):
            if first.args[0] is not placeholder:
                continue
            chain, runs = _moves_from(kernel, first)
            while _load_each_branch(kernel, chain):
                chain, runs = _moves_from(kernel, first)
            # An expand without a move is a broadcast the kernel's ops read
            # as one; a repeat copies, and a view regrouping an expand's
            # copies (GQA's unsqueeze -> expand -> reshape) leaves no
            # broadcast, so only a load reads either.
            copying = [
                n for n in chain if is_data_move(n) or n.target is _REPEAT
            ]
            copying += [ops[-1] for ops, _ in runs.values() if is_view(ops[-1])]
            if not copying or chain[-1] in kernel.results:
                continue
            source = kernel.input_reads.get(placeholder, placeholder)
            if source in read_whole and all(map(is_window, chain)):
                continue
            views = _views_behind(kernel, chain[-1])
            permute = _permute_behind(kernel, views[-1]) if views else None
            if permute is not None:
                views += [permute] + _views_behind(kernel, permute)
            load = composed_load(kernel, placeholder, chain + views, runs)
            found[load.nodes[-1]] = replace(load, views=tuple(views))
    return found


def _read_pieces_through_whole_loads(kernel):
    """Have each piece of a kernel input (``KernelGraph.input_pieces``)
    whose permutes are those a load of the whole input does read its run
    of that load's tile, a slice of the permuted whole: the input is then
    loaded once, and the planner reads the piece as a window of its tile
    (``PassPlanner.fetched_window``).  An elementwise op behind the permutes
    that the whole's read does alike is computed once, on the whole, and
    the piece reads its run of the result.  A rotary's halves, cut from a
    head-split query loaded whole for ``x * cos``, are so read.  The piece's
    placeholder and the nodes it read through go."""
    for piece, (whole, offsets) in list(kernel.input_pieces.items()):
        chain = _permutes_from(kernel, piece)
        if not chain:
            continue
        orders = [permutation(n, len(kernel.shapes[n])) for n in chain]
        loaded = next(
            (
                found
                for first in kernel.readers(whole)
                if (found := _permutes_from(kernel, whole, first))
                and [permutation(n, len(kernel.shapes[n])) for n in found]
                == orders
            ),
            None,
        )
        if loaded is None:
            continue
        # An elementwise op both read alike (a dequantize with one scale)
        # is computed once, on the whole: the piece reads its run of it.
        while (step := _only_reader(kernel, chain[-1])) is not None:
            twin = next(
                (
                    user
                    for user in kernel.readers(loaded[-1])
                    if is_elementwise_node(step)
                    and user.target is step.target
                    and user.args[0] is loaded[-1]
                    and user.args[1:] == step.args[1:]
                    and user.kwargs == step.kwargs
                ),
                None,
            )
            if twin is None:
                break
            chain.append(step)
            loaded.append(twin)
        dims = [
            d
            for d, (size, full) in enumerate(
                zip(kernel.shapes[piece], kernel.shapes[whole])
            )
            if size != full
        ]
        if len(dims) != 1:
            continue
        (dim,) = dims
        for order in orders:
            dim = order.index(dim)
        start, size = offsets[dims[0]], kernel.shapes[piece][dims[0]]
        users = kernel.readers(chain[-1])
        position = {n: i for i, n in enumerate(kernel.graph.nodes)}
        first_user = min(users, key=position.__getitem__)
        if position[loaded[-1]] > position[first_user]:
            continue
        with kernel.graph.inserting_before(first_user):
            window = kernel.graph.call_function(
                _SLICE, (loaded[-1], dim, start, start + size)
            )
        _record(
            kernel,
            window,
            loaded[-1].value.narrow(dim, start, size),
            loaded[-1].meta.get("dtype"),
        )
        chain[-1].replace_all_uses_with(window)
        for node in reversed(chain):
            kernel.graph.erase_node(node)
        kernel.graph.erase_node(piece)
        kernel.inputs.remove(piece)
        del kernel.input_pieces[piece]


def _permutes_from(kernel, value, first=None):
    """The permutes from ``value`` on, ``first`` (else ``value``'s one
    reader) the first, each read by the next alone; empty when ``first``
    is no permute."""
    if first is None:
        readers = kernel.readers(value)
        first = readers[0] if len(readers) == 1 else None
    chain = []
    while first is not None and first.target is _PERMUTE:
        chain.append(first)
        first = _only_reader(kernel, first)
    return chain


def _load_each_branch(kernel, chain):
    """Make the last node of ``chain``, moves from a kernel input
    (``_moves_from``), again for each reader but the first
    (``KernelGraph.read_again``) when it has several and each is a move or
    a permute reading it: every branch is then a chain of its own, a load
    that does the shared moves and its reader's (one transposing load per
    piece of a transposed value cut in pieces).  A node the kernel returns
    is computed by a pass and keeps its readers.

    Returns:
        Whether a node was made again.
    """
    if not chain or chain[-1] in kernel.results:
        return False
    shared = chain[-1]
    readers = kernel.readers(shared)
    if len(readers) < 2 or not all(
        (is_data_move(reader) or reader.target is _PERMUTE)
        and reader.args[0] is shared
        for reader in readers
    ):
        return False
    for reader in readers[1:]:
        kernel.read_again(shared, [reader])
    return True


def repeated_loads(moves):
    """Which loads of ``moves`` (``load_moves``) only repeat dims of their
    input, its last two dims then swapped or not: a GQA head's KV head,
    read as V or as Kᵀ.

    Returns:
        ``{value: (input, swapped, repeat)}``: the input's placeholder,
        whether the load swaps the last two dims, and ``LoadMove.repeat``.
    """
    found = {}
    for value, move in moves.items():
        if (
            move.repeat is None
            or move.region is not None
            or move.pad is not None
            or move.viewed
        ):
            continue
        rank = len(move.repeat)
        swap = tuple(last_two_swapped(rank))
        if move.permutation not in (None, swap):
            continue
        swapped = move.permutation == swap
        found[value] = (move.source, swapped, move.repeat)
    return found


def _views_behind(kernel, node):
    """The views behind ``node`` (``is_view``), each read by the next
    alone, up to the last one that is no kernel result."""
    views = _chain_from(kernel, node, is_view)[1:]
    while views and views[-1] in kernel.results:
        views.pop()
    return views


def _permute_behind(kernel, view):
    """The permute that alone reads ``view`` and moves data
    (``is_data_move``), when it is no kernel result; else ``None``."""
    readers = kernel.readers(view)
    if len(readers) != 1:
        return None
    (reader,) = readers
    if (
        reader.target is not _PERMUTE
        or not is_data_move(reader)
        or reader.args[0] is not view
        or reader in kernel.results
    ):
        return None
    return reader


def _is_unit_view(kernel, node):
    """Whether ``node`` is a view (``is_view``) that only adds or drops dims
    of one element: its operand's other dims, in order, are its own."""
    if not is_view(node):
        return False
    source = kernel.shapes[node.args[0]]
    kept = [n for n in kernel.shapes[node] if n != 1]
    return [n for n in source if n != 1] == kept


def _moves_from(kernel, first):
    """The moves and repeats from ``first`` on, each but the last read by
    the next alone: data moves and permutes (one that only renames dims of
    one element included), runs of views and broadcasts that repeat one dim
    (``_repeat_run``), and the views between two of them that only add or
    drop dims of one element (``_is_unit_view``); it ends with a move or a
    repeat, and is empty when ``first`` starts neither.

    Returns:
        ``(chain, runs)``: the chain, and the ops of each repeat run in it
        with their repeat (``repeated_dims``), by the run's first op.
    """
    chain, runs, step = [], {}, first
    while step is not None:
        if is_data_move(step) or step.target is _PERMUTE:
            chain.append(step)
        elif (run := _repeat_run(kernel, step)) is not None:
            runs[step] = run
            chain += run[0]
        else:
            views = _chain_from(
                kernel, step, lambda node: _is_unit_view(kernel, node)
            )
            after = _only_reader(kernel, views[-1])
            if (
                not chain
                or not _is_unit_view(kernel, step)
                or any(view in kernel.results for view in views)
                or after is None
                or not (is_data_move(after) or _repeat_run(kernel, after))
            ):
                return chain, runs
            chain += views
            step = after
            continue
        step = _only_reader(kernel, chain[-1])
    return chain, runs


def _only_reader(kernel, node):
    """The one node of ``kernel`` that reads ``node``, as its first operand;
    ``None`` when there is no such single reader, or when ``node`` is a
    kernel result, which the kernel's output reads as well: a load that
    moved it on would leave it unwritten."""
    readers = kernel.readers(node)
    if (
        node in kernel.results
        or len(readers) != 1
        or readers[0].args[0] is not node
    ):
        return None
    return readers[0]


def _repeat_run(kernel, first):
    """The views and broadcasts from ``first`` on, each read by the next
    alone, that repeat one dim of ``first``'s operand and nothing else: the
    longest such run holding a broadcast (GQA's ``unsqueeze -> expand ->
    reshape``, a ``repeat`` of a dim of one element), and its repeat
    (``repeated_dims``).  ``None`` when no run from ``first`` does."""

    def relayout(node):
        return is_view(node) or is_broadcast_op(node)

    if not relayout(first):
        return None
    run = _chain_from(kernel, first, relayout)
    for end in range(len(run), 0, -1):
        ops = run[:end]
        if not any(map(is_broadcast_op, ops)):
            return None
        repeat = repeated_dims(first.args[0], ops)
        if repeat is not None:
            return ops, repeat
    return None


def _chain_from(kernel, first, takes):
    """``first``, then each node ``takes`` accepts that alone reads the one
    before it (``_only_reader``), in order."""
    chain = [first]
    while True:
        reader = _only_reader(kernel, chain[-1])
        if reader is None or not takes(reader):
            return chain
        chain.append(reader)


def composed_load(kernel, placeholder, chain, runs):
    """The one load of kernel input ``placeholder`` that does the moves,
    views and permutes ``chain`` (``LoadMove``), as one strided read of the
    input: the permutes compose into one permutation, the slices and the
    crops of a pad (its negative sides) into one window of the input with a
    step per dim, the pads into one fill around it, and the repeat runs
    (``runs``, as ``_moves_from`` gives them) into a repeat per dim, read by
    block index.  A view that splits a dim splits the input dim it holds:
    the load reads the input viewed with that dim cut in the view's parts
    (``source_shape``), or, for a padded, repeated or stepped dim or a
    window that is no whole number of the inner part, lands the dim whole,
    each part of it then a digit of the landed dim.  A view that merges
    dims, adds a dim of one element or drops one leaves the landed dims as
    they are, which the moved value names regrouped (``pieces``); a view
    whose dims end where no part does lands those parts whole.

    Raises:
        CannotFuse: Pads of two fill values, a pad of a dim a slice cut, a
            pad with a step, a slice, pad or repeat of a dim a view added,
            merged or split, a slice, pad or crop of a repeated dim, a crop
            of a padded dim, or a repeat of a padded dim; one copy of none
            of these is built.
    """
    shape = kernel.shapes[placeholder]
    rank = len(shape)
    # The input, as the load views it: a dim a view splits keeps its name
    # for the outer part, and the inner part takes a new one, which
    # ``laid_out`` places after it.  Dims are named by their index here.
    source, laid_out = list(shape), list(range(rank))
    # The parts of source dims each dim of the current value holds,
    # outermost first: ``(dim, length, step)``, ``length`` elements
    # ``step`` apart of source dim ``dim``; none for a dim of one element a
    # view added.  Source dims a view dropped are ``hidden``.
    current, hidden = [((d, size, 1),) for d, size in enumerate(shape)], []
    starts, steps, counts = [0] * rank, [1] * rank, list(shape)
    low, padded, fill = [0] * rank, set(), None
    # How many times each source dim is repeated, and the source dims a view
    # split that the load lands whole.
    repeats, landed_whole = [1] * rank, set()

    def refuse(move, why):
        raise CannotFuse(
            f"{move.name} on kernel input {placeholder.name}: {why}; a load "
            "doing it is not built",
            not_built=True,
        )

    def input_dim(move, dim):
        if len(current[dim]) != 1 or current[dim][0][0] in landed_whole:
            refuse(move, "a move of a dim a view added, merged or split")
        return current[dim][0][0]

    def split(dim, length, outer):
        """The parts of source dim ``dim``, ``length`` long, cut in an outer
        part of ``outer`` elements: in the source when it reads a whole
        unpadded, unrepeated run of the dim at a whole number of the inner
        part, else as digits of the landed dim (``landed_whole``)."""
        inner = length // outer
        if (
            dim in landed_whole
            or dim in padded
            or repeats[dim] != 1
            or steps[dim] != 1
            or starts[dim] % inner
            or source[dim] % inner
        ):
            landed_whole.add(dim)
            return (dim, outer, inner), (dim, inner, 1)
        laid_out.insert(laid_out.index(dim) + 1, len(source))
        for values, value in (
            (source, inner),
            (starts, 0),
            (steps, 1),
            (counts, inner),
            (low, 0),
            (repeats, 1),
        ):
            values.append(value)
        source[dim] //= inner
        starts[dim] //= inner
        counts[dim] = outer
        return (dim, outer, 1), (len(source) - 1, inner, 1)

    position = 0
    while position < len(chain):
        move = chain[position]
        position += 1
        if move in runs:
            ops, repeat = runs[move]
            position += len(ops) - 1
            for dim, count in enumerate(repeat):
                if count == 1:
                    continue
                dim = input_dim(move, dim)
                if dim in padded:
                    refuse(move, "a repeat of a padded dim")
                repeats[dim] *= count
        elif move.target is _PERMUTE:
            dims = permutation(move, len(current))
            current = [current[d] for d in dims]
        elif is_view(move):
            held = []
            for group, size in zip(current, kernel.shapes[move.args[0]]):
                if size == 1:
                    hidden += [part[0] for part in group]
                elif len(group) == 1 and group[0][0] not in landed_whole:
                    held.append((group[0][0], size, 1))
                else:
                    held += group
            # Each dim of the view takes the parts its elements span, the
            # last one cut when the dim ends inside it.
            current, sizes = [], iter(kernel.shapes[move])
            for size in sizes:
                group, spanned, joined = [], 1, 0
                while spanned < size:
                    dim, length, step = held.pop(0)
                    if spanned * length > size:
                        outer = size // spanned
                        if size % spanned or length % outer:
                            # No part ends where the dim does: the dims and
                            # parts up to where both end are landed whole,
                            # the parts on the first dim (step 0).
                            group.append((dim, length, step))
                            spanned *= length
                            while spanned != size:
                                if spanned < size:
                                    group.append(held.pop(0))
                                    spanned *= group[-1][1]
                                else:
                                    size *= next(sizes)
                                    joined += 1
                            group = [(part[0], part[1], 0) for part in group]
                            break
                        if step == 1:
                            first, rest = split(dim, length, outer)
                        else:
                            first = (dim, outer, step * length // outer)
                            rest = (dim, length // outer, step)
                        held.insert(0, rest)
                        dim, length, step = first
                    spanned *= length
                    if (
                        group
                        and group[-1][0] == dim
                        and group[-1][2] == (step * length)
                    ):
                        # The part joins the outer part of its dim again.
                        dim, outer, _ = group.pop()
                        length *= outer
                    group.append((dim, length, step))
                current += [tuple(group)] + [()] * joined
        elif is_window(move):
            sliced = get_arg_value(move, 1, "dim", 0) % len(current)
            dim = input_dim(move, sliced)
            if dim in padded:
                refuse(move, "a slice of a padded dim")
            if repeats[dim] != 1:
                refuse(move, "a slice of a repeated dim")
            start = window_start(move, counts[dim])
            starts[dim] += start * steps[dim]
            steps[dim] *= window_step(move)
            counts[dim] = kernel.shapes[move][sliced]
        else:
            pads = get_arg_value(move, 1, "pad")
            value = float(get_arg_value(move, 2, "value", 0.0) or 0.0)
            if any(side > 0 for side in pads):
                if fill is not None and value != fill:
                    refuse(move, f"a fill of {value} over one of {fill}")
                fill = value
            for index in range(len(pads) // 2):
                before, after = pads[2 * index], pads[2 * index + 1]
                if not before and not after:
                    continue
                dim = input_dim(move, len(current) - 1 - index)
                # A negative side crops: a window of the dim.
                cut_before, cut_after = max(-before, 0), max(-after, 0)
                if cut_before or cut_after:
                    if dim in padded:
                        refuse(move, "a crop of a padded dim")
                    if repeats[dim] != 1:
                        refuse(move, "a crop of a repeated dim")
                    starts[dim] += cut_before * steps[dim]
                    counts[dim] -= cut_before + cut_after
                before, after = max(before, 0), max(after, 0)
                if not before and not after:
                    continue
                if repeats[dim] != 1:
                    if source[dim] != 1 or counts[dim] != 1:
                        refuse(move, "a pad of a repeated dim")
                    # The one element repeated, then padded: the load
                    # reads it ``repeats`` times with a step of 0 (a DMA
                    # level of source stride 0) and fills the rest.
                    counts[dim], steps[dim] = repeats[dim], 0
                    repeats[dim] = 1
                elif counts[dim] != source[dim]:
                    refuse(move, "a pad of a dim a slice cut")
                low[dim] += before
                padded.add(dim)
    if fill is not None and any(step not in (0, 1) for step in steps):
        refuse(chain[-1], "a pad and a step in one load")
    # The landed dims, in the moved value's order, then the dropped ones.
    order = list(dict.fromkeys(part[0] for g in current for part in g))
    order += hidden
    pieces = tuple(
        tuple((order.index(dim), length, step) for dim, length, step in g)
        for g in current
    )
    if len(order) == len(current) and all(
        len(group) == 1 and group[0][0] == d and group[0][2] == 1
        for d, group in enumerate(pieces)
    ):
        pieces = None
    viewed = tuple(source[d] for d in laid_out)
    region = tuple(
        tuple(values[d] for d in laid_out) for values in (starts, counts, steps)
    )
    whole = region == ((0,) * len(viewed), viewed, (1,) * len(viewed))
    placed = tuple(laid_out.index(d) for d in order)
    return LoadMove(
        placeholder,
        tuple(chain),
        permutation=None if placed == tuple(range(len(placed))) else placed,
        region=None if whole else region,
        pad=None if fill is None else tuple(low[d] for d in order),
        bounds=None if fill is None else tuple(counts[d] for d in order),
        pad_value=0.0 if fill is None else fill,
        pieces=pieces,
        repeat=(
            None
            if all(count == 1 for count in repeats)
            else tuple(repeats[d] for d in order)
        ),
        source_shape=None if viewed == tuple(shape) else viewed,
    )


def matrix_op_followers(kernel, anchor, ahead):
    """Which ops does the matrix op ``anchor``'s result reach?

    Those a chain of values the kernel computes links to the result, in
    either direction, without going through a value of ``ahead``: an op
    computed from the result, one computing a value such an op reads (a
    residual), and one reading a value computed so.  Each reads the
    result's tiles.

    Args:
        kernel: The :class:`KernelGraph`.
        anchor: The matrix op.
        ahead: The values its operands are computed from, and the ops
            between them and it.
    """
    followers, stack = set(), [anchor]
    while stack:
        node = stack.pop()
        linked = list(node.users)
        if node is not anchor:
            linked += node.all_input_nodes
        for other in linked:
            if (
                other.op != "call_function"
                or other is anchor
                or other in ahead
                or other in followers
            ):
                continue
            followers.add(other)
            stack.append(other)
    return followers


def followed_axes(kernel, ops, axes):
    """Which loop axes does some value ``ops`` make or read follow?"""
    return {
        axis
        for op in ops
        for value in (*kernel.values_of(op), *op.all_input_nodes)
        for axis in axes.get(value, ())
        if axis is not None
    }


def _chains(kernel, ops):
    """``ops`` grouped into chains that share a value they make or read (a
    value passed whole joins none), each chain in the order of ``ops``."""
    chains = []
    for op in ops:
        touched = {op}
        for operand in op.all_input_nodes:
            if operand in kernel.whole:
                continue
            if operand.target is operator.getitem:
                operand = operand.args[0]
            touched.add(operand)
        linked = [chain for chain in chains if chain[1] & touched]
        for chain in linked:
            chains.remove(chain)
            touched |= chain[1]
        members = [o for chain in linked for o in chain[0]] + [op]
        chains.append((members, touched))
    return [sorted(members, key=ops.index) for members, _ in chains]


def matrix_op_sides(kernel, anchor, ops, ahead, axes, reduction_axis):
    """Which of ``ops`` run behind the matrix op ``anchor``, on its
    result's tiles, and which run beside it, on its inputs' tiles?

    An op the result reaches (``matrix_op_followers``) runs behind it.
    The others, linked to it only through kernel inputs and values
    ``ahead``, make results of their own; they form chains that share a
    value.  A chain that makes or reads a value following the reduction
    axis (``followed_axes``) runs beside the matrix op, on its inputs'
    tiles: an activation's amax for delayed scaling, a sibling's quantize.
    Any other chain walks the result's tiles and runs behind it.

    Args:
        kernel: The :class:`KernelGraph`.
        anchor: The matrix op.
        ops: The ops to sort, none of them ``ahead``, in graph order.
        ahead: As ``matrix_op_followers`` takes it.
        axes: ``{value: axes}`` of every value ``ops`` make or read
            (``assign_axes``).
        reduction_axis: The matrix op's reduction axis.

    Returns:
        ``(behind, beside)``: the ops behind the matrix op, in graph
        order, and the chains beside it, each a list in graph order.
    """
    followers = matrix_op_followers(kernel, anchor, ahead)
    beside, on_result_tiles = [], set()
    for chain in _chains(kernel, [op for op in ops if op not in followers]):
        if reduction_axis in followed_axes(kernel, chain, axes):
            beside.append(chain)
        else:
            on_result_tiles.update(chain)
    behind = [op for op in ops if op in followers or op in on_result_tiles]
    return behind, beside


# --------------------------------------------------------------------------
# A cat moved to the results
# --------------------------------------------------------------------------

_SLICE = torch.ops.aten.slice.Tensor


class _PieceCutsBlock(Exception):
    """A piece of the cat is no whole number of the blocks a value it
    narrows holds (``_CatSplit._narrowed``)."""


class _CatSplit:
    """A kernel being rewritten with its ``cat`` moved to its results
    (``split_at_cat``).

    Attributes:
        kernel: The kernel as read.
        new: The kernel being written.
        cat: The ``cat``.
        dim: The dim it joins along, counted from the last (negative).
        starts: Where each piece starts along it.
        sizes: Each piece's extent along it.
        behind: The ops that read the cat's result, directly or not.
    """

    def __init__(self, kernel, cat):
        self.kernel, self.cat = kernel, cat
        rank = len(kernel.shapes[cat])
        self.dim = get_arg_value(cat, 1, "dim", 0) % rank - rank
        self.sizes = [kernel.shapes[p][self.dim] for p in cat.args[0]]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.extent = sum(self.sizes)
        self.behind = set()
        stack = [cat]
        while stack:
            for user in stack.pop().users:
                if user.op == "call_function" and user not in self.behind:
                    self.behind.add(user)
                    stack.append(user)
        self.new = KernelGraph(kernel.node, Graph(), [], {}, {}, [])
        self._whole, self._pieces = {}, {}
        # A kernel input a slice already reads is read through windows.
        self.sliced = {op.args[0] for op in kernel.ops if is_window(op)} & set(
            kernel.inputs
        )

    def _narrowed(self, value, piece):
        """``(start, size)`` of piece ``piece`` along the dim of ``value``
        that lies on the cat's dim, in ``value``'s own elements: a value
        holding one element per block of the cat's dim is cut in blocks.

        Raises:
            _PieceCutsBlock: The piece is no whole number of blocks: a tile
                holds whole blocks (fusion README, Special rules,
                ``quantize_mx``), so the value is not computed piece by
                piece.
        """
        own = self.kernel.shapes[value][self.dim]
        block = self.extent // own
        start, size = self.starts[piece], self.sizes[piece]
        if self.extent % own or start % block or size % block:
            raise _PieceCutsBlock
        return start // block, size // block

    def _cut(self, value):
        """Whether ``value`` has elements along the cat's dim to cut: a
        tensor, or a multi-output op's results, spanning it."""
        shapes = [
            self.kernel.shapes[item] for item in self.kernel.values_of(value)
        ]
        return any(
            len(shape) >= -self.dim and shape[self.dim] > 1 for shape in shapes
        )

    def _elementwise(self, value):
        """Whether ``value`` is an op whose piece is the op on its
        operands' pieces: an elementwise op, or a quantize in whole
        blocks."""
        return value.op == "call_function" and (
            is_elementwise_node(value)
            or op_name(value) in BLOCK_QUANTIZE_OP_NAMES
        )

    def _keeps_dim(self, value):
        """Whether ``value`` is a permute that leaves the cat's dim in
        place, so its piece is the permute of its operand's piece."""
        if value.op != "call_function":
            return False
        if op_name(value) not in (*PERMUTE_OP_NAMES, "transpose"):
            return False
        rank = len(self.kernel.shapes[value])
        return permutation(value, rank)[self.dim] == rank + self.dim

    def _copy(self, node, lookup, value):
        """``node`` copied into the new graph, its operands ``lookup``'s,
        recorded with the traced ``value``."""
        new = self.new.graph.node_copy(node, lookup)
        _record(self.new, new, value, node.meta.get("dtype"))
        return new

    def _ordered(self, node):
        """``node``'s operands in the order their ops are written: the one
        its op continues from, its first, last."""
        operands = list(dict.fromkeys(node.all_input_nodes))
        return operands[1:] + operands[:1]

    def whole(self, value):
        """``value``, an input or a value ahead of the cat, in the new
        graph."""
        if value in self._whole:
            return self._whole[value]
        if value.target is operator.getitem:
            parent = self.whole(value.args[0])
            new = next(
                user
                for user in parent.users
                if user.target is operator.getitem
                and user.args[1] == value.args[1]
            )
        else:
            for operand in self._ordered(value):
                self.whole(operand)
            new = self._copy(value, self.whole, value.value)
        self._whole[value] = new
        return new

    def piece(self, value, index):
        """Piece ``index`` of ``value`` along the cat's dim, in the new
        graph: of the cat, the value it joins there; of an elementwise op,
        the op on its operands' pieces; of a kernel input a slice already
        reads, a window; of any other input, an input of its own; of any
        other value, a slice of it; and of a value that has no elements
        along the dim, the value."""
        key = (value, index)
        if key in self._pieces:
            return self._pieces[key]
        kernel, new_kernel = self.kernel, self.new
        if value is self.cat:
            new = self.whole(self.cat.args[0][index])
        elif value.target is operator.getitem:
            parent = self.piece(value.args[0], index)
            new = next(
                user
                for user in parent.users
                if user.target is operator.getitem
                and user.args[1] == value.args[1]
            )
        elif value in kernel.whole or not self._cut(value):
            new = self.whole(value)
        elif self._elementwise(value) or self._keeps_dim(value):
            for operand in self._ordered(value):
                self.piece(operand, index)
            traced = value.value
            if isinstance(traced, torch.Tensor):
                traced = traced.narrow(self.dim, *self._narrowed(value, index))
            else:
                items = kernel.values_of(value)
                traced = tuple(
                    element.narrow(self.dim, *self._narrowed(item, index))
                    for item, element in zip(items, traced)
                )
            new = self._copy(value, lambda n: self.piece(n, index), traced)
        else:
            start, size = self._narrowed(value, index)
            traced = value.value.narrow(self.dim, start, size)
            rank = len(kernel.shapes[value])
            if value.op != "placeholder" or value in self.sliced:
                source = self.whole(value)
                new = new_kernel.graph.call_function(
                    _SLICE, (source, rank + self.dim, start, start + size)
                )
                _record(new_kernel, new, traced, value.meta.get("dtype"))
            else:
                # The piece's buffer gives way to a name an input or an
                # earlier piece holds: no two buffers share one.
                taken = {*kernel.names.values(), *new_kernel.names.values()}
                name = f"{kernel.names[value]}_{index}"
                while name in taken:
                    name += "_"
                new = new_kernel.graph.placeholder(name)
                new_kernel.names[new] = name
                _record(new_kernel, new, traced, value.meta.get("dtype"))
                offsets = [0] * rank
                offsets[self.dim] = start
                new_kernel.input_pieces[new] = (
                    self.whole(value),
                    tuple(offsets),
                )
        self._pieces[key] = new
        return new

    def anchors_of(self, anchor):
        """The values of the new kernel standing for ``anchor``, the anchor
        of the kernel as read: the value itself, or its pieces, each
        following the anchor's axes as a cat's pieces follow the cat's.

        Raises:
            CannotFuse: The new kernel holds neither, a cut the planner
                does not build.
        """
        if anchor in self._whole:
            return (self._whole[anchor],)
        pieces = tuple(
            self._pieces[(anchor, index)]
            for index in range(len(self.sizes))
            if (anchor, index) in self._pieces
        )
        if not pieces:
            raise CannotFuse(
                f"{self.kernel.node.name}: cut at its cat, the kernel holds "
                f"neither its anchor {anchor.name} nor a piece of it",
                not_built=True,
            )
        return pieces


def split_at_cat(kernel):
    """Kernel ``kernel`` with its ``cat`` moved to its results; ``None``
    when it holds none, or its cats cannot move there: several cats, an op
    behind the cat whose piece is not the op on its operands' pieces, a
    piece that is no whole number of the blocks a value it narrows holds
    (a tile holds whole blocks), or a result whose piece is a kernel input,
    which no op of the kernel would compute.  A backend then joins such a
    cat on chip, where each tile of the cat holds whole blocks.

    Every op behind the cat is elementwise along the cat's dim, or a
    permute that keeps that dim in place, so each result is computed piece
    by piece: the ops on the pieces of their operands, one piece of the cat
    at a time.  The new kernel returns each result's pieces
    (``KernelGraph.result_pieces``), which the builder stores to their runs
    of the result (a piece the cat joins twice from its one tile to each
    run); it reads a kernel input a slice already reads through windows,
    and a piece of any other as an input of its own
    (``KernelGraph.input_pieces``), loaded from its run of the input.

    A result ahead of the cat is computed whole and stored whole.
    """
    cats = [op for op in kernel.ops if op_name(op) == "cat"]
    if len(cats) != 1:
        return None
    split = _CatSplit(kernel, cats[0])
    split.new.chosen_loop_shape = kernel.loop_shape
    (anchor,) = kernel.loop_anchors
    for op in split.behind:
        if op.target is operator.getitem:
            continue
        if not (
            is_elementwise_node(op)
            or op_name(op) in BLOCK_QUANTIZE_OP_NAMES
            or split._keeps_dim(op)
        ):
            return None
    produced = split.behind | {split.cat}

    def behind_the_cat(result):
        source = result
        if result.target is operator.getitem:
            source = result.args[0]
        return source in produced

    new = split.new
    # The kernel's inputs keep their positions; the pieces follow them.
    for placeholder in kernel.inputs:
        copy = new.graph.placeholder(placeholder.name)
        new.names[copy] = kernel.names[placeholder]
        _record(new, copy, placeholder.value, placeholder.meta.get("dtype"))
        split._whole[placeholder] = copy
        if placeholder in kernel.whole:
            new.whole[copy] = kernel.whole[placeholder]
    new.inputs = list(split._whole.values())
    # A result ahead of the cat is computed whole, and stored whole.
    for position, result in enumerate(kernel.results):
        if not behind_the_cat(result):
            whole = split.whole(result)
            new.results.append(whole)
            new.result_pieces[whole] = (position, None, None)
    for index, size in enumerate(split.sizes):
        if not size:
            # An empty piece adds no element to any result.
            continue
        for position, result in enumerate(kernel.results):
            if not behind_the_cat(result):
                continue
            try:
                piece = split.piece(result, index)
                start, _ = split._narrowed(result, index)
            except _PieceCutsBlock:
                return None
            if piece.op == "placeholder":
                return None
            if piece in new.result_pieces:
                # A piece the cat joins twice: each run is stored from its
                # one tile, through a view of it.
                with new.graph.inserting_after(piece):
                    view = new.graph.call_function(
                        _VIEW, (piece, list(new.shapes[piece]))
                    )
                _record(new, view, piece.value, new.logical[piece])
                piece = view
            rank = len(kernel.shapes[result])
            offsets = [0] * rank
            offsets[split.dim] = start
            new.results.append(piece)
            new.result_pieces[piece] = (
                position,
                tuple(offsets),
                tuple(kernel.shapes[result]),
            )
    pieces = [
        n
        for n in new.graph.nodes
        if n.op == "placeholder" and n in new.input_pieces
    ]
    new.inputs += pieces
    new.graph.output(tuple(new.results))
    new.chosen_anchors = split.anchors_of(anchor)
    return new


# Moves behind a cat done on its pieces


class _NotThroughCat(Exception):
    """A move behind a cat that is not the same move on each piece."""


def load_moves_through_cats(kernel):
    """Have the loads of each cat's pieces do the moves behind the cat.

    A cat whose pieces are all loaded (kernel inputs, or moves on one,
    ``_is_loaded``), read by a chain of moves and repeats alone
    (``_moves_from``), is rewritten in place as the cat of the moved
    pieces: each piece takes every move (a permute, a slice of another
    dim, a repeat run, a view; a view of dims of one element ahead of a
    permute is first put behind it, ``_moves_behind_cat``), and a pad of
    the joined dim is done on the first piece for its fill before and on
    the last for its fill after.
    Each piece is then a load that moves its input (``load_moves``),
    landed in its window of the cat's buffer, and no pass computes a move
    behind the cat.  A chain that slices the joined dim, merges or splits
    it in a view, or repeats it stays as it is.  A cat several ops read,
    each as its first operand, is a cat of its own for each of them, as a
    cat is no op: each reader's loads land the pieces moved its way, each
    piece with moves of its own (``_copied_piece``), as one load lands in
    one buffer.

    Returns:
        ``kernel``.
    """
    for cat in [op for op in kernel.ops if op_name(op) == "cat"]:
        readers = kernel.readers(cat)
        if (
            cat in kernel.results
            or not readers
            or any(reader.args[0] is not cat for reader in readers)
            or not all(_is_loaded(kernel, p) for p in cat.args[0])
        ):
            continue
        for reader in readers[1:]:
            pieces = [_copied_piece(kernel, p) for p in cat.args[0]]
            with kernel.graph.inserting_after(cat):
                copy = kernel.graph.call_function(
                    cat.target, (pieces, *cat.args[1:]), dict(cat.kwargs)
                )
            _record(kernel, copy, cat.value, kernel.logical.get(cat))
            reader.replace_input_with(cat, copy)
        for reader in readers:
            joined = reader.args[0]
            chain = _moves_behind_cat(kernel, reader)
            if not chain or chain[-1] in kernel.results:
                continue
            try:
                _move_onto_pieces(kernel, joined, chain)
            except _NotThroughCat:
                continue
    return kernel


def _moves_behind_cat(kernel, reader):
    """The moves from ``reader``, a cat's reader, on (``_moves_from``).  A
    view that only adds or drops dims of one element (``_is_unit_view``)
    read by a permute alone is first put behind the permute
    (``_permute_ahead_of_view``), so the pieces take the permute and the
    view regroups the joined value."""
    after = _only_reader(kernel, reader)
    if (
        _is_unit_view(kernel, reader)
        and after is not None
        and after.target is _PERMUTE
    ):
        reader = _permute_ahead_of_view(kernel, reader, after)
    chain, _ = _moves_from(kernel, reader)
    return chain


def _permute_ahead_of_view(kernel, view, permute):
    """Rewrite ``view -> permute``, ``view`` only adding or dropping dims of
    one element, as a permute of the view's operand that puts its other dims
    in the permute's order, then a view to the permute's shape: the same
    elements in the same order.

    Returns:
        The new permute.
    """
    graph = kernel.graph
    source = view.args[0]
    shape = kernel.shapes[source]
    kept = [d for d, size in enumerate(shape) if size != 1]
    viewed = [d for d, size in enumerate(kernel.shapes[view]) if size != 1]
    # Each kept dim of the view's result -> the source dim it holds.
    source_dim = dict(zip(viewed, kept))
    order = permutation(permute, len(kernel.shapes[view]))
    units = [d for d, size in enumerate(shape) if size == 1]
    moved = units + [source_dim[d] for d in order if d in source_dim]
    with graph.inserting_before(permute):
        ahead = graph.call_function(_PERMUTE, (source, moved))
        _record(
            kernel,
            ahead,
            source.value.permute(moved),
            kernel.logical.get(permute),
        )
        regroup = graph.call_function(
            _VIEW, (ahead, list(kernel.shapes[permute]))
        )
        _record(
            kernel,
            regroup,
            ahead.value.reshape(kernel.shapes[permute]),
            kernel.logical.get(permute),
        )
    _stand_in(kernel, permute, regroup)
    for node in (permute, view):
        for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
            facts.pop(node, None)
        graph.erase_node(node)
    return ahead


_QUANTIZE_MX = torch.ops.quantized_ops.quantize_mx.default


def quantize_after_loaded_transposes(kernel):
    """Have each MX quantize in ``kernel`` that blocks a loaded input along
    its second-to-last dim, and whose scales and codes each reach the
    kernel only through a swap of their last two dims, quantize the input
    swapped along its last dim instead: the same blocks, so the same scales
    and codes, already in the swapped layout.  The swap is then a move of
    the input's load (``load_moves``), and no pass permutes the scales.
    Views that regroup only the leading dims may stand before each swap
    (``_swapped_reader``); the new results are viewed as the swaps' were.
    A quantize that rounds stochastically (a ``seed``) is left as it is, as
    its random bits are laid out by element.

    Returns:
        ``kernel``.
    """
    graph = kernel.graph
    for quantize in [op for op in kernel.ops if op.target is _QUANTIZE_MX]:
        source = quantize.args[0]
        rank = len(kernel.shapes[source])
        axes = get_arg_value(quantize, 2, "axes")
        if (
            rank < 2
            or [axis % rank for axis in axes] != [rank - 2]
            or get_arg_value(quantize, 8, "seed") is not None
            or not _is_loaded(kernel, source)
        ):
            continue
        items = {
            user.args[1]: user
            for user in quantize.users
            if user.target is operator.getitem
        }
        if len(quantize.users) != 2 or set(items) != {0, 1}:
            continue
        chains = [_swapped_reader(kernel, items[index]) for index in (0, 1)]
        if None in chains:
            continue
        swap = list(range(rank - 2)) + [rank - 1, rank - 2]
        args = list(quantize.args)
        kwargs = dict(quantize.kwargs)
        if len(args) > 2:
            args[2] = [rank - 1]
        else:
            kwargs["axes"] = [rank - 1]
        with graph.inserting_before(quantize):
            swapped = graph.call_function(_PERMUTE, (source, swap))
            _record(
                kernel,
                swapped,
                source.value.permute(swap),
                source.meta.get("dtype"),
            )
            args[0] = swapped
            requantized = graph.call_function(
                quantize.target, tuple(args), kwargs
            )
        _record(
            kernel,
            requantized,
            quantize.target(
                *[getattr(a, "value", a) for a in args],
                **{k: getattr(v, "value", v) for k, v in kwargs.items()},
            ),
            quantize.meta.get("dtype"),
        )
        results = {
            user.args[1]: user
            for user in requantized.users
            if user.target is operator.getitem
        }
        for index, chain in enumerate(chains):
            swap_node, result = chain[-1], results[index]
            shape = list(kernel.shapes[swap_node])
            if list(kernel.shapes[result]) != shape:
                with graph.inserting_after(result):
                    viewed = graph.call_function(_RESHAPE, (result, shape))
                _record(
                    kernel,
                    viewed,
                    result.value.reshape(shape),
                    result.meta.get("dtype"),
                )
                result = viewed
            _stand_in(kernel, swap_node, result)
        for node in [
            *(node for chain in chains for node in reversed(chain)),
            items[0],
            items[1],
            quantize,
        ]:
            for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
                facts.pop(node, None)
            graph.erase_node(node)
    return kernel


def _swapped_reader(kernel, value):
    """The nodes from ``value`` to the swap of its last two dims that alone
    reads it, through views each read alone that keep the last two dims,
    the swap last; ``None`` when ``value`` is not read so or the swap is a
    kernel result."""
    chain, node = [], value
    while len(node.users) == 1:
        user = next(iter(node.users))
        if user.op != "call_function" or user in kernel.results:
            return None
        shape = kernel.shapes[user]
        rank = len(shape)
        if op_name(user) in (*PERMUTE_OP_NAMES, "transpose"):
            swap = list(range(rank - 2)) + [rank - 1, rank - 2]
            if rank < 2 or list(permutation(user, rank)) != swap:
                return None
            return chain + [user]
        if not is_view(user) or tuple(shape[-2:]) != tuple(
            kernel.shapes[node][-2:]
        ):
            return None
        chain.append(user)
        node = user
    return None


def _copied_piece(kernel, piece):
    """A copy of ``piece``, a loaded value (``_is_loaded``): its kernel
    input itself, else each move and view on that input copied, each copy
    read by the next alone."""
    if piece.op == "placeholder":
        return piece
    source = _copied_piece(kernel, piece.args[0])
    with kernel.graph.inserting_after(piece):
        copy = kernel.graph.call_function(
            piece.target, (source, *piece.args[1:]), dict(piece.kwargs)
        )
    _record(kernel, copy, piece.value, piece.meta.get("dtype"))
    return copy


def _is_loaded(kernel, piece):
    """Whether ``piece`` is a kernel input not passed whole, or moves and
    views on one, each read by the next alone: a value one load lands."""
    while piece.op != "placeholder":
        if (
            not (
                is_data_move(piece)
                or piece.target is _PERMUTE
                or is_view(piece)
                or is_broadcast_op(piece)
            )
            or len(kernel.readers(piece)) != 1
        ):
            return False
        piece = piece.args[0]
    return piece not in kernel.whole


def _followed_dim(source_shape, shape, dim):
    """The dim of a view's result of ``shape`` that holds dim ``dim`` of
    its operand of ``source_shape`` whole: the same length and the same
    elements behind it.

    Raises:
        _NotThroughCat: The view merges or splits that dim.
    """
    behind = math.prod(source_shape[dim + 1 :])
    found = [
        d
        for d, size in enumerate(shape)
        if size == source_shape[dim] and math.prod(shape[d + 1 :]) == behind
    ]
    if len(found) != 1:
        raise _NotThroughCat
    return found[0]


def _move_onto_pieces(kernel, cat, chain):
    """Rewrite ``kernel``'s ``cat``, read by the moves ``chain``, as the
    cat of its pieces each moved by ``chain`` (``load_moves_through_cats``).

    Raises:
        _NotThroughCat: A move of ``chain`` is not built on the pieces;
            the graph is left as it was.
    """
    graph = kernel.graph
    rank = len(kernel.shapes[cat])
    dim = get_arg_value(cat, 1, "dim", 0) % rank
    pieces = list(cat.args[0])
    sizes = [kernel.shapes[p][dim] for p in pieces]
    # ``(target, args per piece, kwargs)`` of each move, made only once
    # every move is known to be built on the pieces.
    planned = []
    for move in chain:
        shape = kernel.shapes[move]
        source_shape = kernel.shapes[move.args[0]]
        args = [list(move.args[1:]) for _ in pieces]
        if move.target is _PERMUTE:
            dim = list(permutation(move, len(source_shape))).index(dim)
        elif is_window(move):
            sliced = get_arg_value(move, 1, "dim", 0) % len(source_shape)
            if sliced == dim:
                raise _NotThroughCat
        elif move.target is torch.ops.aten.constant_pad_nd.default:
            pads = list(get_arg_value(move, 1, "pad"))
            at = 2 * (len(source_shape) - 1 - dim)
            for index, piece_args in enumerate(args):
                own = list(pads)
                if at < len(pads):
                    own[at] = pads[at] if index == 0 else 0
                    own[at + 1] = pads[at + 1] if index == len(args) - 1 else 0
                piece_args[0] = own
            if at < len(pads):
                sizes[0] += pads[at]
                sizes[-1] += pads[at + 1]
        elif is_broadcast_op(move):
            at = dim + len(shape) - len(source_shape)
            if shape[at] != source_shape[dim]:
                raise _NotThroughCat
            for size, piece_args in zip(sizes, args):
                if move.target is _REPEAT:
                    continue
                own = list(shape)
                own[at] = size
                piece_args[0] = own
            dim = at
        elif is_view(move):
            dim = _followed_dim(source_shape, shape, dim)
            if move.target in _SHAPED_VIEWS:
                for size, piece_args in zip(sizes, args):
                    own = list(shape)
                    own[dim] = size
                    piece_args[0] = own
        else:
            raise _NotThroughCat
        planned.append((move.target, args, dict(move.kwargs), move))
    last = chain[-1]
    moved = list(pieces)
    with graph.inserting_before(last):
        for target, args, kwargs, move in planned:
            logical = move.meta.get("dtype")
            for index, piece in enumerate(moved):
                if (
                    target is torch.ops.aten.constant_pad_nd.default
                    and not any(args[index][0])
                ):
                    # A piece the pad leaves as it is.
                    continue
                node = graph.call_function(
                    target, (piece, *args[index]), kwargs
                )
                value = target(piece.value, *args[index], **kwargs)
                _record(kernel, node, value, logical)
                moved[index] = node
        joined = graph.call_function(cat.target, (moved, dim))
        _record(
            kernel,
            joined,
            torch.cat([piece.value for piece in moved], dim),
            cat.meta.get("dtype"),
        )
    _stand_in(kernel, last, joined)
    for node in reversed([cat, *chain]):
        for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
            facts.pop(node, None)
        graph.erase_node(node)


# The views whose result's shape is an argument.
_SHAPED_VIEWS = (
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
)
