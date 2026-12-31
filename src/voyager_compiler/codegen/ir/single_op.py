"""A program of one op of a graph that ``transform()`` is still rewriting, to ask
a backend about it alone.

The whole graph may still hold ops that no compiled program has.
"""

import operator
from types import SimpleNamespace as Record

import torch
from torch.fx import Graph

from voyager_compiler.codegen.aten_classifier import (
    accepted_ops,
    is_registered_op,
)
from voyager_compiler.codegen.node_info import (
    is_data_move,
    is_view,
    produces_tensor,
)


def with_neighbours(op):
    """A graph of ``op`` and the ops that have a say in its unit.

    These are the maker of each operand, also behind views of it, and what
    reads its result, also behind moves: the vector unit takes a root behind a
    fold only, and a GEMM's unit decodes the codes of its weight.
    """
    near = {op}
    makers = list(op.all_input_nodes)
    while makers:
        maker = makers.pop()
        if maker not in near and _is_readable(maker):
            near.add(maker)
            if is_view(maker) or maker.target is operator.getitem:
                makers.extend(maker.all_input_nodes)
    readers = list(op.users)
    while readers:
        reader = readers.pop()
        if reader not in near and _is_readable(reader):
            near.add(reader)
            if is_view(reader) or is_data_move(reader):
                readers.extend(reader.users)

    # The constants are looked up in the module.
    graph = Graph(owning_module=op.graph.owning_module)
    copies = {}

    def keep(node, copy):
        copy.value, copies[node] = node.value, copy
        copy.meta.setdefault("dtype", node.meta.get("dtype"))

    for node in sorted(near):
        for operand in node.all_input_nodes:
            if operand not in copies:
                keep(operand, graph.placeholder(operand.name))
        keep(node, graph.node_copy(node, copies.__getitem__))
    # What others read, so that no value looks as if it had fewer readers.
    graph.output(
        [
            copies[node]
            for node in near
            if isinstance(node.value, torch.Tensor)
            and not near.issuperset(node.users)
        ]
    )
    return Record(graph=graph, meta=op.graph.owning_module.meta)


def _is_readable(node):
    """Whether the compiler's IR has ``node``'s op."""
    if node.target is operator.getitem:
        return _is_readable(node.args[0])
    if node.op == "call_function":
        return is_on_list(node.target)
    return node.op == "get_attr" and produces_tensor(node)


def is_on_list(target):
    """Whether ``target`` is an op of the IR: PyTorch's or a backend's."""
    return target in accepted_ops() or is_registered_op(target)
