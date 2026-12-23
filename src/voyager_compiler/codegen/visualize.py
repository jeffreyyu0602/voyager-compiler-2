"""Graphviz and text views of an FX graph."""

import logging
import operator
import signal
from typing import Dict, List, Optional

import graphviz
import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.bufferize.ops import commit_hop as COMMIT
from voyager_compiler.codegen.bufferize.ops import scratch_hop as WITH_SCRATCH
from voyager_compiler.codegen.node_info import (
    is_nop,
    require_allocation,
)

logger = logging.getLogger(__name__)

WHILE_LOOP = torch.ops.higher_order.while_loop
COND = torch.ops.higher_order.cond
_INSERT = torch.ops.voyager.insert.default
_SCALAR_READ = torch.ops.aten._local_scalar_dense.default
_ALLOC = torch.ops.voyager.alloc.default
_SUBVIEW = torch.ops.voyager.subview.default


def _target_name(target, short: bool = False) -> str:
    if isinstance(target, torch._ops.OpOverload):
        name = target._schema.name
        return name.split("::")[-1] if short else name
    return getattr(target, "__name__", str(target))


def _norm_extent(e):
    """Normalise a ``loop_extents`` entry to ``(start, end, step)``.

    An entry is either a bare ``end`` count (start 0, step 1) or an explicit
    ``(start, end[, step])`` tuple.
    """
    if isinstance(e, (tuple, list)):
        start, end = int(e[0]), int(e[1])
        step = int(e[2]) if len(e) > 2 else 1
        return start, end, step
    return 0, int(e), 1


def loop_extents(node) -> List[tuple]:
    """Per-dimension ``(start, end, step)`` for a flattened-grid while_loop.

    Builders tag each ``while_loop`` with ``node.meta['loop_extents']`` — the
    extents of the tile grid it iterates.
    """
    ext = node.meta.get("loop_extents")
    if ext:
        return [_norm_extent(e) for e in ext]
    # Legacy / untagged: a single loop with an unknown bound.
    return [(0, 0, 1)]


def _trip_str(node) -> str:
    """Per-dimension bounds annotation for the text / graphviz views."""
    ext = node.meta.get("loop_extents")
    if not ext:
        return ""
    dims = []
    for start, end, step in (_norm_extent(e) for e in ext):
        dims.append(
            str(end) if (start, step) == (0, 1) else f"{start}:{end}:{step}"
        )
    return f" trip=[{', '.join(dims)}]"


def _value(node):
    """The value ShapeProp stamped on a node: a tensor, an index vector (a list
    of ints), or a scalar."""
    return getattr(node, "value", None)


def _is_tensor(node) -> bool:
    return isinstance(node, Node) and isinstance(_value(node), torch.Tensor)


def _outputs_of(gm: GraphModule) -> List:
    outs = next(n for n in gm.graph.nodes if n.op == "output").args[0]
    return list(outs) if isinstance(outs, (tuple, list)) else [outs]


# ---------------------------------------------------------------------------
# The emitter
# ---------------------------------------------------------------------------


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


# ===========================================================================
# 3. Indented text printer
# ===========================================================================

# Short names for the builtin torch dtypes used in the ``<shape x dtype>``
# annotation (custom quantized dtypes carry their own string, e.g. ``int6``,
# used verbatim).
_DTYPE_SHORT = {
    torch.float32: "f32",
    torch.float64: "f64",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.int8: "i8",
    torch.uint8: "u8",
    torch.int16: "i16",
    torch.int32: "i32",
    torch.int64: "i64",
    torch.bool: "bool",
}


def _type_str(node) -> str:
    """MLIR-like ``<DxDx...xdtype>`` (plus ``, space`` when known) for a node
    that produces a single tensor; ``""`` otherwise (multi-output / scalar /
    unknown).

    The dtype is the custom (quantized) ``meta['dtype']`` string (e.g.
    ``int6``) used verbatim when set, else a short name for the builtin torch
    dtype (``f32`` / ``bf16`` / ...).  ``space`` is ``meta['space']``
    (``DRAM`` / ``Scratchpad`` / ``Local``) from the bufferize pass.  Shapes
    come from the node's ShapeProp ``value`` or, inside loop bodies, the
    exported ``meta['val']``.
    """
    val = getattr(node, "value", None)
    if not isinstance(val, torch.Tensor):
        val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return ""
    custom = node.meta.get("dtype")
    dtype = (
        custom
        if isinstance(custom, str)
        else _DTYPE_SHORT.get(val.dtype, str(val.dtype).replace("torch.", ""))
    )
    dims = "x".join(str(int(d)) for d in val.shape)
    ty = f"{dims}x{dtype}" if dims else dtype  # 0-D scalar -> just the dtype
    space = node.meta.get("space")
    return f"<{ty}, {space}>" if space else f"<{ty}>"


def _fmt_arg(a):
    if isinstance(a, torch.fx.Node):
        # Annotate every tensor argument with its ``<shape×dtype, space>`` so a
        # DMA's buffers are legible inline (e.g. ``async_load(src<…,DRAM>,
        # dst<…,Scratchpad>)``); scalar / index args (``_type_str`` empty)
        # print as the bare name.
        return f"{a.name}{_type_str(a)}"
    if isinstance(a, (list, tuple)):
        return "[" + ", ".join(_fmt_arg(x) for x in a) + "]"
    return repr(a)


def _print_loop(
    node, gm, named, lines: List[str], indent: int, pad: str
) -> None:
    """
    Print a while_loop in scf.for-like form, binding each loop-body argument to
    the value it receives so the dataflow across the loop boundary is explicit:

        while_loop = loop trip=N carried(arg0_1 = 0, arg1_1 = empty) \
                     extra(arg2_1 = x) {
          <body>
        }
    """
    body_t = str(node.args[1].target)
    body_mod = named.get(body_t) or getattr(gm, body_t, None)
    carried = list(node.args[2]) if len(node.args) > 2 else []
    extra = list(node.args[3]) if len(node.args) > 3 else []
    phs = (
        [n for n in body_mod.graph.nodes if n.op == "placeholder"]
        if isinstance(body_mod, GraphModule)
        else []
    )

    def _bindings(ph_list, src_list):
        # Annotate only the bound placeholder (LHS); the source (RHS) is a node
        # already defined and annotated above, so printing it bare (just its
        # name) avoids the noise.
        return ", ".join(
            f"{ph.name}{_type_str(ph)} = {src}"
            for ph, src in zip(ph_list, src_list)
        )

    header = (
        f"{pad}{node.name} = loop{_trip_str(node)} "
        f"carried({_bindings(phs[:len(carried)], carried)})"
    )
    if extra:
        header += f" extra({_bindings(phs[len(carried):], extra)})"
    lines.append(header + " {")
    if isinstance(body_mod, GraphModule):
        _print_graph(body_mod, lines, indent + 1, skip_placeholders=True)
    lines.append(f"{pad}}}")


def _print_cond(
    node, gm, named, lines: List[str], indent: int, pad: str
) -> None:
    """Print a ``torch.cond`` in MLIR ``scf.if`` form — both branch regions
    descended into, operands bound to each branch's placeholders, the branch
    output rendered as ``yield``:

        cond = if pred (b_arg0 = src0, ...) {
          <true region>
          yield <true results>
        } else (b_arg0 = src0, ...) {
          <false region>
          yield <false results>
        }

    Only the result slots the enclosing graph reads back are yielded.  A branch
    that just writes buffers still has to return *something* to ``torch.cond``,
    and that placeholder value (the ``0`` a guard branch returns) is dead — so
    such a branch prints no ``yield`` at all.  A guard's false branch is then
    left with nothing to print, and its ``else`` region is dropped entirely.
    """
    pred = _fmt_arg(node.args[0])
    operands = list(node.args[3]) if len(node.args) > 3 else []

    def _branch(graph_arg):
        mod = named.get(str(graph_arg.target)) or getattr(
            gm, str(graph_arg.target), None
        )
        phs = (
            [n for n in mod.graph.nodes if n.op == "placeholder"]
            if isinstance(mod, GraphModule)
            else []
        )
        binds = ", ".join(
            f"{ph.name}{_type_str(ph)} = {src}"
            for ph, src in zip(phs, operands)
        )
        return mod, binds

    true_mod, true_binds = _branch(node.args[1])
    false_mod, false_binds = _branch(node.args[2])

    getitems = [u for u in node.users if u.target is operator.getitem]
    if len(getitems) < len(node.users):
        # A user reading the result tuple whole keeps every slot live.
        live = list(range(len(_outputs_of(true_mod))))
    else:
        live = sorted({g.args[1] for g in getitems if g.users})

    def _render_branch(mod) -> List[str]:
        body: List[str] = []
        if not isinstance(mod, GraphModule):
            return body
        _print_graph(
            mod, body, indent + 1, skip_placeholders=True, terminator=None
        )
        if live:
            results = _outputs_of(mod)
            body.append(f"{pad}  yield {_fmt_arg([results[i] for i in live])}")
        return body

    lines.append(
        f"{pad}{node.name}{_type_str(node)} = if {pred} ({true_binds}) {{"
    )
    lines.extend(_render_branch(true_mod))
    if false_body := _render_branch(false_mod):
        lines.append(f"{pad}}} else ({false_binds}) {{")
        lines.extend(false_body)
    lines.append(f"{pad}}}")


def _print_region(
    node, result: str, gm, named, lines: List[str], indent: int, pad: str
) -> None:
    """Print a ``voyager.commit`` or ``with_scratch`` in region form — the
    body descended into like a ``cond`` branch, its operands bound to the body
    placeholders and the waits per unit and the ``post`` counter, or the
    scratch regions, shown on the header:

        commit = commit deps={matrix: [(c<i64>, thr), ..], vector: [..]}
            post=c<i64> (b_arg0 = src0, ...) {
          <body>
          return <results>
        }
        with_scratch = with_scratch scratch={max=.., sum=..} (...) { ... }

    A region that only writes buffers still has to return something (an empty
    list), which nothing downstream reads — so the ``return`` is printed only
    when the enclosing graph reads the region's result.
    """
    subgraph, operands = node.args[0], list(node.args[1:])
    mod = named.get(str(subgraph.target)) or getattr(
        gm, str(subgraph.target), None
    )
    phs = (
        [n for n in mod.graph.nodes if n.op == "placeholder"]
        if isinstance(mod, GraphModule)
        else []
    )
    binds = ", ".join(
        f"{ph.name}{_type_str(ph)} = {src}" for ph, src in zip(phs, operands)
    )
    if node.target is COMMIT:
        keyword = "commit"
        groups = []
        for unit, waits in (node.kwargs.get("dependencies") or {}).items():
            if waits:
                pairs = ", ".join(
                    f"({_fmt_arg(c)}, {_fmt_arg(t)})" for c, t in waits
                )
                groups.append(f"{unit}: [{pairs}]")
        tags = f"deps={{{', '.join(groups)}}}"
        post = node.kwargs.get("post", None)
        if post is not None:
            tags += f" post={_fmt_arg(post)}"
    else:
        keyword = "with_scratch"
        regions = ", ".join(
            f"{k}={_fmt_arg(v)}" for k, v in node.kwargs["scratch"].items()
        )
        tags = f"scratch={{{regions}}}"
    read = any(
        user.target is not operator.getitem or user.users for user in node.users
    )
    lines.append(f"{pad}{result} = {keyword} {tags} ({binds}) {{")
    if isinstance(mod, GraphModule):
        _print_graph(
            mod,
            lines,
            indent + 1,
            skip_placeholders=True,
            terminator="return" if read else None,
        )
    lines.append(f"{pad}}}")


def _destination_folds(gm: GraphModule):
    """Which ops of ``gm`` print their destinations as their results?

    Destination passing gives each result one ``voyager.insert``.  The printer
    writes that store's destination on the producer's left side
    (``dst<..> = aten::div(..)``, or ``a<..>, b<..> = op(..)`` for an op with
    several results) and prints neither the insert nor the ``getitem`` it
    reads.  An op folds when it is an op, a fused group or a region of
    ``gm``, every result it hands out is stored by one insert that nothing
    reads, its leading results are the stored ones, and each destination is
    defined before the op; any other store prints as an ``insert``.

    Returns:
        The folded ops, each mapped to its destinations in result order, and
        the set of inserts and ``getitem`` nodes the folds hide.
    """
    position = {node: i for i, node in enumerate(gm.graph.nodes)}
    # producer -> {result index (None: its only result): (insert, value read)}
    stores: Dict[Node, Dict[Optional[int], tuple]] = {}
    for node in gm.graph.nodes:
        if node.target is not _INSERT or node.users:
            continue
        source = node.args[0]
        if not isinstance(source, Node) or list(source.users) != [node]:
            continue
        producer, index = source, None
        if source.target is operator.getitem:
            producer, index = source.args[0], source.args[1]
        stores.setdefault(producer, {})[index] = (node, source)

    folds: Dict[Node, List[Node]] = {}
    hidden = set()
    for producer, by_index in stores.items():
        if (
            producer not in position
            or producer.op not in ("call_function", "call_module")
            or producer.target in (WHILE_LOOP, COND, _ALLOC, _SUBVIEW)
            or is_nop(producer)
        ):
            continue
        reads = {source for _, source in by_index.values()}
        if None not in by_index and (
            sorted(by_index) != list(range(len(by_index)))
            or set(producer.users) != reads
        ):
            continue
        # A directly stored op has one key, None, so the sort compares ints.
        destinations = [by_index[i][0].args[1] for i in sorted(by_index)]
        if any(position.get(d, -1) > position[producer] for d in destinations):
            continue
        folds[producer] = destinations
        hidden.update(node for node, _ in by_index.values())
        hidden.update(reads - {producer})
    return folds, hidden


def _print_graph(
    gm: GraphModule,
    lines: List[str],
    indent: int,
    skip_placeholders: bool = False,
    terminator: Optional[str] = "return",
) -> None:
    """Render ``gm``'s nodes into ``lines``.  ``terminator`` is the keyword the
    output node prints with, or ``None`` to drop it — a ``cond`` branch prints
    its own ``yield``, over the live result slots only."""
    pad = "  " * indent
    named = dict(gm.named_modules())
    folds, hidden = _destination_folds(gm)

    def _result(node) -> str:
        if node in folds:
            return ", ".join(_fmt_arg(d) for d in folds[node])
        return f"{node.name}{_type_str(node)}"

    for node in gm.graph.nodes:
        if node in hidden:
            continue
        if node.op == "placeholder":
            # while_loop body placeholders are bound in the loop header
            # (scf.for-style iter_args), so they are skipped here.
            if not skip_placeholders:
                lines.append(f"{pad}arg {node.name}{_type_str(node)}")
            continue
        if node.op == "output":
            if terminator is not None:
                lines.append(f"{pad}{terminator} {_fmt_arg(node.args[0])}")
            continue
        if node.op == "get_attr":
            sub = getattr(gm, str(node.target), None)
            if isinstance(sub, GraphModule):
                continue  # printed at the while_loop use-site
            lines.append(
                f"{pad}{node.name}{_type_str(node)} = get_attr {node.target}"
            )
            continue

        if node.op == "call_function" and node.target is WHILE_LOOP:
            _print_loop(node, gm, named, lines, indent, pad)
            continue

        if node.op == "call_function" and node.target is COND:
            _print_cond(node, gm, named, lines, indent, pad)
            continue

        if node.op == "call_function" and node.target in (COMMIT, WITH_SCRATCH):
            _print_region(node, _result(node), gm, named, lines, indent, pad)
            continue

        if node.op == "call_module":
            # A fused submodule: just a braced block labelled by the node name
            # (its placeholders reuse their source-node names, so the body ops
            # read directly against the outer nodes — no ``arg`` lines, and the
            # ``= fused <target>`` tag only repeats the node name).
            sub = named.get(str(node.target))
            lines.append(f"{pad}{_result(node)} = fused {{")
            if isinstance(sub, GraphModule):
                _print_graph(sub, lines, indent + 1, skip_placeholders=True)
            lines.append(f"{pad}}}")
            continue

        parts = [_fmt_arg(a) for a in node.args]
        parts += [f"{k}={_fmt_arg(v)}" for k, v in node.kwargs.items()]
        lines.append(
            f"{pad}{_result(node)} = "
            f"{_target_name(node.target)}({', '.join(parts)})"
        )


def print_bufferized_graph(model: GraphModule, to_string: bool = False):
    """
    Print (or return) an indented textual rendering of a bufferized FX graph,
    descending into ``while_loop`` bodies and fused ``call_module`` submodules.
    A ``voyager.insert`` prints as its producer's result
    (``_destination_folds``).
    """
    lines: List[str] = ["graph {"]
    _print_graph(model, lines, 1)
    lines.append("}")
    text = "\n".join(lines)
    if to_string:
        return text
    print(text)
    return text
