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
    """A chain of data moves on a kernel input (``is_data_move``), which the
    input's DMA load does as it copies (fusion README, Layout ops): the
    kernel reads the moved value from the tile the load lands, through the
    views behind the moves, which regroup the landed tile, and a permute
    behind those views, which the load lands its tile through too.

    Attributes:
        source: The kernel input's placeholder.
        nodes: The moves, the one reading ``source`` first, then the views
            behind them, then ``late_permute`` and the views behind it; the
            last is the value the kernel's ops read.
        permutation: Dim ``i`` of the moved value holds dim
            ``permutation[i]`` of the input; ``None`` for the input's own
            order.
        region: ``(offsets, sizes, strides)`` of the window of the input the
            moves keep, per dim of the input, as a ``voyager.subview`` names it:
            from ``offsets``, ``sizes`` elements, every ``strides``-th one;
            ``None`` for the whole input.
        pad: The fill before the input's first element, per dim of the moved
            value; ``None`` for no pad.
        bounds: The input's extent, per dim of the moved value, which a
            padded block is clipped to; ``None`` for no pad.
        pad_value: The fill a pad writes.
        landed: The last move, whose value the load lands and the views
            behind it regroup; ``None`` when the chain ends with a move.
        landed_dims: For each dim of the tile the load lands, the dim of the
            last move's value it holds, ``None`` for an input dim of one
            element a view between the moves dropped; ``None`` when the load
            lands that value's own dims (no such view, ``_composed_load``).
        repeat: How many times the chain repeats each dim of the tile the
            load lands, which the load reads by block index (element ``i``
            of a dim repeated ``r`` times is the input's ``i // r``, a GQA
            head's KV head, ``InputSpec.repeat``); ``None`` for no repeat.
        late_permute: A permute behind the views behind the last move;
            ``None`` for none.  The load lands each tile through it as
            well, when the views regroup that tile without splitting what
            the permute moves apart (``PassPlanner.load_move_spec``).
    """

    source: Node
    nodes: tuple
    permutation: tuple = None
    region: tuple = None
    pad: tuple = None
    bounds: tuple = None
    pad_value: float = 0.0
    landed: Node = None
    landed_dims: tuple = None
    repeat: tuple = None
    late_permute: Node = None

    @property
    def views(self):
        """The nodes behind ``landed`` that regroup its tile: the views,
        then ``late_permute`` and the views behind it; empty when the chain
        ends with a move."""
        if self.landed is None:
            return ()
        return self.nodes[self.nodes.index(self.landed) + 1 :]


_PERMUTE = torch.ops.aten.permute.default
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


def _sink_permutes(kernel):
    """Move each permute of a value the kernel computes behind the
    elementwise ops that lead from it to a result, so that it ends the
    result's chain of moves (``store_moves``): an elementwise op computes
    each element alike in any dim order.  An op on the way has one operand
    of more than one element, and every value on the way has one reader;
    an op with another such operand would need that operand permuted too,
    and keeps the permute ahead of it, where a pass computes it.
    """
    output = next(n for n in kernel.graph.nodes if n.op == "output")

    def tensor_operands(op):
        return [
            arg
            for arg in op.all_input_nodes
            if math.prod(kernel.shapes[arg]) > 1
        ]

    for position, result in enumerate(list(kernel.results)):
        if result in kernel.result_pieces:
            continue
        ops, value = [], result
        while (
            value.op == "call_function"
            and is_elementwise_node(value)
            and len(tensor_operands(value)) == 1
            and set(value.users) <= {output, *ops[-1:]}
            and kernel.results.count(value) == (value is result)
        ):
            ops.append(value)
            value = tensor_operands(value)[0]
        if (
            not ops
            or op_name(value) not in PERMUTE_OP_NAMES
            or len(value.users) != 1
            or value in kernel.results
        ):
            continue
        order = permutation(value, len(kernel.shapes[value]))
        undo = inverse_permutation(order)
        ops[-1].replace_input_with(value, value.args[0])
        for op in ops:
            _record(kernel, op, op.value.permute(undo), kernel.logical[op])
        with kernel.graph.inserting_after(result):
            moved = kernel.graph.call_function(_PERMUTE, (result, order))
        _record(
            kernel, moved, result.value.permute(order), kernel.logical[result]
        )
        kernel.results[position] = moved
        output.args = (tuple(kernel.results),)
        for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
            facts.pop(value, None)
        kernel.graph.erase_node(value)


def store_moves(kernel):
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
    under it is views of a kernel input or of a slice, which the store would
    read where they are kept (a store through a window of a tile and a
    permutation is not built: a pass computes the permute), or the result is
    a piece of a cat (``split_at_cat``), stored at its run of the cat.

    Returns:
        ``kernel``.
    """
    _sink_permutes(kernel)
    output = next(n for n in kernel.graph.nodes if n.op == "output")
    for position, result in enumerate(list(kernel.results)):
        if result in kernel.result_pieces:
            continue
        chain, value = [], result
        while (
            op_name(value) in PERMUTE_OP_NAMES
            and set(value.users) <= {output, *chain[-1:]}
            and (value is result or value not in kernel.results)
        ):
            chain.append(value)
            value = value.args[0]
        source = value
        while is_view(source):
            source = source.args[0]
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
        # Dim ``j`` of the result holds dim ``order[j]`` of ``value``.
        order = list(range(len(kernel.shapes[value])))
        for permute in reversed(chain):
            order = [order[d] for d in permutation(permute, len(order))]
        kernel.stored_moves[value] = StoreMove(
            kernel.shapes[result], tuple(inverse_permutation(order))
        )
        kernel.results[position] = value
        output.args = (tuple(kernel.results),)
        for node in chain:
            for facts in (kernel.shapes, kernel.dtypes, kernel.logical):
                facts.pop(node, None)
            kernel.graph.erase_node(node)
    return kernel


def load_moves(kernel):
    """Which values of ``kernel`` are a kernel input moved by its load?

    Each chain of data moves (``is_data_move``), permutes and repeats
    (``_repeat_run``) from a kernel input not passed whole, holding a move or
    a ``repeat``, each but the last read by the next alone, is one load of
    the input (``LoadMove``), with the views behind its last move
    (``is_view``), each read by the next alone and none a kernel result,
    then a permute behind those views and the views behind it, alike: the
    last node is the value the kernel reads, the landed tile permuted and
    regrouped.  A move that only moves read is first made again for each of
    them but one (``_load_each_branch``), so each branch is a load of its
    own.  Two
    exceptions read the input otherwise: a chain of slices of an input the
    kernel also reads whole, under any of its placeholders, is a window of that
    input's tile, which is loaded once (``PassPlanner._read_input_slice``); and
    a chain the kernel returns is computed by a pass.

    Returns:
        ``{last move: LoadMove}``.

    Raises:
        CannotFuse: A chain no one copy does (``_composed_load``), which is
            not built.
    """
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
            late_permute = None
            if views:
                late_permute = _late_permute(kernel, views[-1])
            if late_permute is not None:
                views += [late_permute] + _views_behind(kernel, late_permute)
            load = _composed_load(kernel, placeholder, chain, runs)
            if views or load.landed_dims is not None:
                load = replace(
                    load,
                    nodes=load.nodes + tuple(views),
                    landed=chain[-1],
                    late_permute=late_permute,
                )
            found[load.nodes[-1]] = load
    return found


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
            or move.landed is not None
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


def _late_permute(kernel, view):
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


def _composed_load(kernel, placeholder, chain, runs):
    """The one load of kernel input ``placeholder`` that does the moves
    ``chain`` (``LoadMove``): the permutes compose into one permutation, the
    slices into one window of the input with a step per dim, the pads into one
    fill around it, and the repeat runs (``runs``, as ``_moves_from`` gives
    them) into a repeat per dim, read by block index.  A view between two
    moves that only adds or drops dims of one element (``_is_unit_view``)
    is carried through: the load lands the input's dims, a dropped one where
    its order puts it last, and the dims of the chain's last value are read
    off that tile (``landed_dims``).

    Raises:
        CannotFuse: A pad that crops (a negative pad), pads of two fill
            values, a pad of a dim a slice cut, a pad with a step, a slice,
            pad or repeat of a dim a view added, a slice or pad of a
            repeated dim, or a repeat of a padded dim; one copy of none of
            these is built.
    """
    shape = kernel.shapes[placeholder]
    rank = len(shape)
    # The input dim each dim of the current value is; ``None`` for a dim of
    # one element a view added.  Input dims a view dropped are ``hidden``.
    current, hidden = list(range(rank)), []
    starts, steps, counts = [0] * rank, [1] * rank, list(shape)
    low, padded, fill = [0] * rank, set(), None
    # How many times each input dim is repeated.
    repeats = [1] * rank

    def refuse(move, why):
        raise CannotFuse(
            f"{move.name} on kernel input {placeholder.name}: {why}; a load "
            "doing it is not built",
            not_built=True,
        )

    def input_dim(move, dim):
        found = current[dim]
        if found is None:
            refuse(move, "a move of a dim a view added")
        return found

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
            kept = iter(
                d
                for d, size in zip(current, kernel.shapes[move.args[0]])
                if size != 1
            )
            hidden += [
                d
                for d, size in zip(current, kernel.shapes[move.args[0]])
                if size == 1 and d is not None
            ]
            current = [
                next(kept) if size != 1 else None
                for size in kernel.shapes[move]
            ]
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
            if fill is not None and value != fill:
                refuse(move, f"a fill of {value} over one of {fill}")
            fill = value
            for index in range(len(pads) // 2):
                before, after = pads[2 * index], pads[2 * index + 1]
                if not before and not after:
                    continue
                dim = input_dim(move, len(current) - 1 - index)
                if before < 0 or after < 0:
                    refuse(move, "a pad that crops")
                if counts[dim] != shape[dim]:
                    refuse(move, "a pad of a dim a slice cut")
                if repeats[dim] != 1:
                    refuse(move, "a pad of a repeated dim")
                low[dim] += before
                padded.add(dim)
    if fill is not None and any(step != 1 for step in steps):
        refuse(chain[-1], "a pad and a step in one load")
    order = [d for d in current if d is not None] + hidden
    landed_dims = None
    if hidden or None in current:
        positions = [p for p, d in enumerate(current) if d is not None]
        landed_dims = tuple(positions + [None] * len(hidden))
    whole = (
        starts == [0] * rank and counts == list(shape) and steps == [1] * rank
    )
    region = None if whole else (tuple(starts), tuple(counts), tuple(steps))
    return LoadMove(
        placeholder,
        tuple(chain),
        permutation=None if order == list(range(rank)) else tuple(order),
        region=region,
        pad=None if fill is None else tuple(low[d] for d in order),
        bounds=None if fill is None else tuple(counts[d] for d in order),
        pad_value=0.0 if fill is None else fill,
        landed_dims=landed_dims,
        repeat=(
            None if repeats == [1] * rank else tuple(repeats[d] for d in order)
        ),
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
        elif self._elementwise(value):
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

    Every op behind the cat is elementwise along the cat's dim, so each
    result is computed piece by piece: the ops on the pieces of their
    operands, one piece of the cat at a time.  The new kernel returns each
    result's pieces (``KernelGraph.result_pieces``), which the builder
    stores to their runs of the result (a piece the cat joins twice from
    its one tile to each run); it reads a kernel input a slice
    already reads through windows, and a piece of any other as an input of
    its own (``KernelGraph.input_pieces``), loaded from its run of the
    input.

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
            is_elementwise_node(op) or op_name(op) in BLOCK_QUANTIZE_OP_NAMES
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
