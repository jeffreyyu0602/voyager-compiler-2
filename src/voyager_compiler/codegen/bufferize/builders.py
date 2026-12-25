"""How a backend tells ``bufferize_graph`` which builder lowers each kernel."""

from dataclasses import dataclass
from typing import Callable

from torch.fx import GraphModule, Node

from voyager_compiler.codegen.bufferize.utils import BuildContext

Builder = Callable[[Node, BuildContext], GraphModule]


@dataclass(frozen=True)
class BuilderRule:
    """One arm of the dispatch: which nodes it takes and how it lowers them.
    ``bufferize_graph`` hands a node to the first rule that matches it.

    Attributes:
        name: The rule's name, for logs and for finding it in a table.
        matches: ``(node, anchor) -> bool``; ``anchor`` is the node's anchor
            op (the node itself unless it is a fused ``call_module``).
        build: Lowers the node to a bufferized ``GraphModule``.
    """

    name: str
    matches: Callable[[Node, Node], bool]
    build: Builder
