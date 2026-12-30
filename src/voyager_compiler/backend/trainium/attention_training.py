"""The attention of a training step on Trainium: its forward gives the
statistics of its rows to its backward.

``transform()`` leaves the pair as an attention and an ``sdpa_backward``
(``codegen/transform/attention_training.py``), and the layouts turn the
attention into ``trainium.sdpa``.  Here that becomes ``trainium.sdpa_forward``,
whose two more results are each row's largest score and its sum of
exponentials in float32, the numbers that the engines themselves subtract and
divide by; the backward reads them so.
"""

import logging
import operator

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.transform.attention_training import (
    OUTPUT,
    ROW_MAX,
    ROW_SUM,
    SDPA_BACKWARD,
    backwards_of,
    write_out_attention_pair,
)
from voyager_compiler.shape_prop import propagate_shape

from .ops import TRN_SDPA, TRN_SDPA_FORWARD

logger = logging.getLogger(__name__)

_PERMUTE = "aten.permute"
_SDPA = torch.ops.aten.scaled_dot_product_attention.default


def _attention_of(result: Node):
    """The ``trainium.sdpa`` that ``result`` is, as it is or behind the
    permute of an output that is stored the other way round; else None."""
    while str(result.target).startswith(_PERMUTE):
        result = result.args[0]
    return result if result.target is TRN_SDPA else None


def write_out_pairs_without_kernel(model: GraphModule, has_kernel) -> None:
    """Write each attention of a training step whose backward has no kernel,
    and that backward, as GEMMs and a softmax, with a warning that names it.

    Args:
        model: A graph ahead of Trainium's layouts, rewritten in place.
        has_kernel: Whether the backward of an attention has a kernel.
    """
    attentions = model.graph.find_nodes(op="call_function", target=_SDPA)
    for attention in list(attentions):
        if not backwards_of(attention) or has_kernel(attention):
            continue
        logger.warning(
            "%s: no kernel takes its backward, so the attention and its "
            "backward are GEMMs and a softmax, which hold a probability for "
            "each query and key",
            attention,
        )
        write_out_attention_pair(model, attention)


def keep_attention_statistics(model: GraphModule) -> None:
    """Have each ``trainium.sdpa`` that an ``sdpa_backward`` reads give the
    statistics of its rows too, and that backward read them, in place.

    Args:
        model: A graph behind Trainium's layouts.
    """
    graph = model.graph
    for backward in graph.find_nodes(op="call_function", target=SDPA_BACKWARD):
        attention = _attention_of(backward.args[OUTPUT])
        if attention is None or len(backward.args) > ROW_MAX:
            continue
        with graph.inserting_before(attention):
            forward = graph.call_function(
                TRN_SDPA_FORWARD, attention.args, attention.kwargs
            )
        forward.meta = {
            key: value for key, value in attention.meta.items() if key != "val"
        }
        propagate_shape(forward, model)
        results = []
        with graph.inserting_after(forward):
            for index in reversed(range(3)):
                results.insert(
                    0, graph.call_function(operator.getitem, (forward, index))
                )
        for result in results:
            propagate_shape(result, model)
        results[0].meta["dtype"] = attention.meta.get("dtype")
        attention.replace_all_uses_with(results[0])
        graph.erase_node(attention)
        ahead = backward.args[: OUTPUT + 1]
        behind = backward.args[ROW_SUM + 1 :]
        backward.args = (*ahead, *results[1:], *behind)
    graph.lint()
    model.recompile()
