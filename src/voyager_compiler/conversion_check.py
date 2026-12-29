"""What does the conversion change in what each GEMM of a program gives?

A prepared program computes with fake-quants, the converted one with stored
codes and scales. Their whole outputs cannot show a wrong scale: rounding, which
adds up over a program, moves them further apart than such a scale does. So each
converted GEMM runs alone, on the values that the prepared one read.
"""

from typing import Dict, List, Tuple

import torch
from torch.fx import GraphModule, Interpreter, Node
from torch.utils._pytree import tree_leaves
from torchao.quantization.pt2e import FakeQuantizeBase

from voyager_compiler.codegen.bufferize import Grade, grade
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.program import Program
from voyager_compiler.shape_prop import fetch_attr, state_buffers

# The score (``grade``) that a converted GEMM may reach. Both compute with the
# same scales, so only roundings differ, which stay at half of this; a bias with
# the scale of another input that is close to its own is above it.
CONVERSION_LIMIT = 0.02
# ``Node.meta`` key of a prepared GEMM, which the converted one takes over: its
# name.
_PREPARED = "prepared_gemm"


class PreparedGemms:
    """What the GEMMs of the stages of a prepared program read and give."""

    def __init__(self, program: Program):
        self._program = program
        # By stage, the values by the name of their node.
        self._values: Dict[str, Dict[str, torch.Tensor]] = {}

    def run(self, name: str) -> None:
        """Runs stage ``name`` on its example inputs, as ``Program.run``, and
        keeps what its GEMMs read, ahead of their fake-quants, and give; no
        parameters, which the conversion stores as codes."""
        graph, stage = self._program.graphs[name], self._program.stages[name]
        kept, states = {}, state_buffers(graph)
        for gemm in filter(is_gemm_op, graph.graph.nodes):
            gemm.meta[_PREPARED] = gemm.name
            for node in (gemm, *gemm.all_input_nodes):
                node = _ahead_of_fake_quant(graph, node)
                if node.op != "get_attr" or node.target in states:
                    kept[node] = node.name
        inputs = tree_leaves((stage.args, stage.kwargs or {}))
        self._values[name] = _record(graph, inputs, kept)

    def compare(self) -> Dict[str, List[Tuple[str, Grade]]]:
        """Runs each GEMM of the converted program on what the prepared one
        read, and drops the values.

        Returns:
            Each GEMM with the ``Grade`` of what it gives, by stage.
        """
        grades = {}
        for name, values in self._values.items():
            graph = self._program.graphs[name]
            grades[name] = [
                (gemm.name, _compare(graph, gemm, values))
                for gemm in filter(is_gemm_op, graph.graph.nodes)
            ]
        self._values = {}
        return grades


def is_quantized(graph: GraphModule) -> bool:
    """Whether a prepared graph has a fake-quant."""
    return any(isinstance(part, FakeQuantizeBase) for part in graph.modules())


def _ahead_of_fake_quant(graph: GraphModule, node: Node) -> Node:
    is_fake_quant = node.op == "call_module" and isinstance(
        graph.get_submodule(node.target), FakeQuantizeBase
    )
    return node.args[0] if is_fake_quant else node


def _record(graph: GraphModule, inputs, kept) -> Dict[str, torch.Tensor]:
    """Runs ``graph`` and copies what each node of ``kept`` gives: a later op
    can write into it."""
    values = {}

    class Recorder(Interpreter):
        def run_node(self, node):
            result = super().run_node(node)
            if node in kept:
                values[kept[node]] = result.clone()
            return result

    Recorder(graph).run(*inputs)
    return values


def _compare(graph: GraphModule, gemm: Node, values) -> Grade:
    """``grade`` of the converted ``gemm``, decoded, against the prepared one,
    whose operands and result ``values`` has."""
    decoded = next(filter(_decodes, gemm.users), gemm)
    computed = {}

    def value(node):
        """Of another GEMM or an op that is no quantize what the prepared
        program had, else computed."""
        if node in computed:
            return computed[node]
        source = node.args[0] if _decodes(node) else node
        name = node.name
        if isinstance(source, Node) and is_gemm_op(source):
            name = source.meta[_PREPARED]
        if node not in (gemm, decoded) and name in values:
            result = values[name]
        elif node.op == "get_attr":
            result = fetch_attr(graph, node.target)
        else:
            args, kwargs = torch.fx.map_arg((node.args, node.kwargs), value)
            result = node.target(*args, **kwargs)
        computed[node] = result
        return result

    want, got = values[gemm.meta[_PREPARED]], value(decoded)
    return grade(want, got.reshape(want.shape), want.dtype, CONVERSION_LIMIT)


def _decodes(node: Node) -> bool:
    return node.target is torch.ops.quantized_ops.dequantize.default
