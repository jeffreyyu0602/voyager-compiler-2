"""The builder registry: which builder lowers each compute node.

``bufferize_graph`` walks a table of ``BuilderRule``s and hands a node to the
first rule that matches it; a backend lowers a node its own way by putting its
rule ahead of the shared rule that would take it.
"""

from dataclasses import dataclass
from typing import Callable

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.bufferize.attention import build_attention_fa3
from voyager_compiler.codegen.bufferize.pipeline import (
    build_kernel,
)
from voyager_compiler.codegen.bufferize.utils import BuildContext
from voyager_compiler.codegen.node_info import (
    is_pooling,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op

Builder = Callable[[Node, BuildContext], GraphModule]


@dataclass(frozen=True)
class BuilderRule:
    """One arm of the dispatch: which nodes it takes and how it lowers them.

    Attributes:
        name: The rule's name, for logs and for finding it in a table.
        matches: ``(node, anchor) -> bool``; ``anchor`` is the node's anchor
            op (the node itself unless it is a fused ``call_module``).
        build: Lowers the node to a bufferized ``GraphModule``.
    """

    name: str
    matches: Callable[[Node, Node], bool]
    build: Builder


_ATTENTION_OPS = (
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.quantized_ops.sdpa_mx.default,
)


def _is_pointwise(node: Node, anchor: Node) -> bool:
    """Whether ``build_kernel`` alone covers kernel ``node``: any kernel with
    a pass list that no rule ahead of it took, a kernel of vector ops."""
    result = node.meta.get("tile_result")
    return result is not None and bool(result.passes)


SHARED_BUILDERS: tuple[BuilderRule, ...] = (
    BuilderRule("conv2d", lambda node, anchor: is_conv2d(anchor), build_kernel),
    BuilderRule("gemm", lambda node, anchor: is_gemm_op(anchor), build_kernel),
    BuilderRule("pool", lambda node, anchor: is_pooling(anchor), build_kernel),
    BuilderRule(
        "attention",
        lambda node, anchor: anchor.target in _ATTENTION_OPS,
        build_attention_fa3,
    ),
    BuilderRule("pointwise", _is_pointwise, build_kernel),
)
