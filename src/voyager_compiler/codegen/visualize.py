"""Graphviz view of an FX graph."""

import logging
import signal
from typing import Optional

import graphviz
import torch
from torch.fx import GraphModule

from voyager_compiler.codegen.node_info import require_allocation

logger = logging.getLogger(__name__)

_LABEL_BREAK = "&#92;n"


def _wrap_long_name(name: str, max_len: int = 20) -> str:
    """Break a long node name over several label lines, at the last
    non-alphabetic character before each limit, so a box stays narrow."""
    if len(name) <= max_len:
        return name
    lines = []
    start = 0
    while start + max_len < len(name):
        end = start + max_len
        break_at = end
        for i in range(end, start, -1):
            if not name[i].isalpha():
                break_at = i + 1
                break
        lines.append(name[start:break_at])
        start = break_at
    lines.append(name[start:])
    return _LABEL_BREAK.join(lines)


def _node_label(node, named) -> Optional[str]:
    """``node``'s record label: its name (wrapped), the shape(s) it produces,
    and the dtype when that is worth saying — the logical (quantized) one the
    quantizer stamped, else a physical one that is not the default float.  A
    fused submodule adds the ops it chains as a second field.

    ``None`` for a node that produces no tensor, which gets no box at all.
    """
    val = getattr(node, "value", None)
    dtype = node.meta.get("dtype")
    parts = [_wrap_long_name(node.name)]

    if isinstance(val, torch.Tensor):
        parts.append(str(tuple(val.shape)))
        if dtype is not None:
            parts.append(str(dtype))
        elif val.dtype not in (torch.float, torch.bfloat16):
            parts.append(str(val.dtype))
    elif isinstance(val, (tuple, list)) and all(
        isinstance(t, torch.Tensor) for t in val
    ):
        parts.append(", ".join(str(tuple(t.shape)) for t in val))
        dtypes = [t.dtype for t in val]
        if isinstance(dtype, (list, tuple)):
            dtypes = [d or physical for d, physical in zip(dtype, dtypes)]
        if any(d not in (torch.float, torch.bfloat16) for d in dtypes):
            parts.append(", ".join(str(d) for d in dtypes))
    else:
        return None

    label = _LABEL_BREAK.join(parts)
    sub = named.get(str(node.target)) if node.op == "call_module" else None
    if isinstance(sub, GraphModule):
        label += "|" + _LABEL_BREAK.join(
            n.name for n in sub.graph.nodes if n.op == "call_function"
        )
    # ``<`` and ``>`` are record-label port syntax, so a dtype or shape holding
    # one has to be escaped.
    return ("{" + label + "}").replace("<", r"\<").replace(">", r"\>")


def _render(model: GraphModule, output_file: str) -> None:
    """Draw one box per node and one edge per use, then write the SVG.

    A constant gets a box of its own beside each use: one shared box with an
    edge to every user, such as a causal mask feeding each layer, stretches
    edges across the whole graph and makes the layout blow up.
    """
    g = graphviz.Digraph()
    named = dict(model.named_modules(remove_duplicate=False))
    edges = []

    for node in model.graph.nodes:
        if node.op == "get_attr" and not require_allocation(node):
            continue
        label = _node_label(node, named)
        if label is None:
            continue
        if node.op == "get_attr":
            for u in node.users:
                box = f"{node.name}@{u.name}"
                g.node(box, label=label, shape="Mrecord")
                edges.append((box, u.name))
            continue
        g.node(node.name, label=label, shape="Mrecord")
        edges += [(node.name, u.name) for u in node.users]

    g.edges(edges)
    g.render(output_file, format="svg", cleanup=True)


def gen_compute_graph(
    model: GraphModule,
    output_file: str = "compute_graph",
    timeout: Optional[float] = 300,
) -> None:
    """Render an FX graph to ``<output_file>.svg``.

    Args:
        model: The graph to draw.  Shapes must already be propagated — a node
            with no value produces no box.
        output_file: Path without extension; ``.svg`` is appended.
        timeout: Seconds to allow the build + render, or ``None`` for no limit.
            Graphviz can take minutes on a large graph, and the picture is a
            debug aid, so exceeding it prints a warning and skips the render
            rather than raising.  Implemented with ``SIGALRM``, so it only
            works on the main thread of a POSIX process.
    """
    if timeout is None:
        _render(model, output_file)
        return

    class _RenderTimeout(Exception):
        pass

    def _on_timeout(signum, frame):
        raise _RenderTimeout

    old_handler = signal.signal(signal.SIGALRM, _on_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        _render(model, output_file)
    except _RenderTimeout:
        print(
            f"WARNING: gen_compute_graph exceeded {timeout:g}s; "
            "skipping compute graph rendering."
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
