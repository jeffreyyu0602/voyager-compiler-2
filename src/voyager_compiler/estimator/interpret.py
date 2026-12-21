"""The recursive scheduler: walk a bufferized FX graph and emit timing.

A lightweight interpreter (modeled on ``shape_prop.ShapeProp``'s node loop, but
specialized) keeps an ``env`` of concrete **scalar** values and evaluates only
the scalar / control sublanguage — index math, predicates, cursors, wait
thresholds — which is all that is needed to thread the loop-carried state,
and pick ``torch.cond`` branches (a cond on tensor data is priced at its
slower branch).  Tensor *shapes* come from the static
``meta['val']`` already on the nodes, so no tensors are ever materialized.

For each node it overlays timing on the ``ResourceState`` (see ``scheduler``):
compute on the systolic array, each copy on the DRAM interface, and
waits as zero-time control. A DPS ``insert`` writes a compute
result into its buffer and is pure bookkeeping (skipped). An op writing
on-chip memory that no rule prices raises. An asynchronous
compute is dispatched by ``voyager.commit``, which adds to its counter when
it finishes -- so ``async_wait`` can reconcile compute the same way it does
a DMA.

A ``while_loop`` is not walked iteration by iteration: once its steady
state repeats, the remaining periods are folded in one step (``_Fold``),
exactly, with the loop's ``Structure`` vouching for every skipped
iteration.
"""

import math
import operator
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.node_info import (
    QUANTIZE_FAMILY_OPS,
    held_by_cpu,
    is_compute_op,
    is_kernel_node,
    is_nop,
    placeholder_nodes,
    results_own_storage,
    store_destination,
    viewed_buffer,
)
from voyager_compiler.estimator.calibration import kernel_groups
from voyager_compiler.estimator.cost import (
    _shape,
    _val,
    tile_bytes,
)
from voyager_compiler.estimator.folding import (
    MAX_PERIOD,
    SCALAR_OPERATORS,
    PeriodFinder,
    Structure,
    busy_unions,
    is_scalar_node,
    loop_structure,
)
from voyager_compiler.estimator.model import LoopSkip, LoopStats, ScheduleResult
from voyager_compiler.estimator.scheduler import (
    Checkpoint,
    Recipe,
    ResourceState,
    advance_snapshot,
    snapshot_recipe,
)
from voyager_compiler.codegen.bufferize.ops import (
    COPY_OPS,
    block_extent,
    copy_args,
    padded_load_block,
)
from voyager_compiler.codegen.bufferize.utils import (
    CSR_FILL_META,
    computes_into_borrowed_storage,
    is_dispatch,
)
from voyager_compiler.codegen.emit import (
    COMMIT,
    COND,
    WHILE_LOOP,
    loop_extents,
)
from voyager_compiler.backend.voyager.cost.pricing import cpu_op_cycles
from voyager_compiler.backend.voyager.units import unit_of
from voyager_compiler.shape_prop import run_op

_ALLOC = torch.ops.voyager.alloc.default
_SUBVIEW = torch.ops.voyager.subview.default
_ASYNC_LOAD = torch.ops.voyager.async_load.default
_ASYNC_WAIT = torch.ops.voyager.async_wait.default
_INSERT = torch.ops.voyager.insert.default
_DELINEARIZE = torch.ops.voyager.delinearize_index.default


@dataclass
class _Ctx:
    rs: ResourceState
    # The targets of the buffers holding KV-cache data, as ``compile()``
    # recorded them (``kv_cache_buffers``).
    kv_buffers: set
    # placeholder -> the outer source node it is bound to (for rooting a
    # counter across loop / cond boundaries).
    bind: Dict[Node, Node]
    fold: bool = True  # fold each loop's steady state instead of walking it
    depth: int = 0  # control-flow nesting below the top-level graph


def _resolve(a, env):
    """Resolve an FX arg to a concrete value: a scalar from ``env`` (falling
    back to the static trace value), a literal, or a resolved list / tuple."""
    if isinstance(a, Node):
        return env[a] if a in env else _val(a)
    if isinstance(a, (list, tuple)):
        return type(a)(_resolve(x, env) for x in a)
    return a


def _eval(node: Node, env):
    """Re-run a control node on its resolved operands.  ``run_op`` supplies
    the stand-in for a scalar read off a fake buffer."""
    args = [_resolve(a, env) for a in node.args]
    kwargs = {k: _resolve(v, env) for k, v in node.kwargs.items()}
    # Plain Python index arithmetic cannot touch a tensor or create a
    # fake one. Avoid tree flattening and fake-mode entry on each step.
    if (
        not kwargs
        and node.target is _DELINEARIZE
        and type(args[0]) is int
        and isinstance(args[1], (list, tuple))
        and all(type(n) is int for n in args[1])
    ):
        return node.target(*args)
    # Attention loops select integer counters on every step. Keep this
    # local to scalar evaluation so loop folding sees the same operators.
    if (
        node.target is torch.sym_ite
        and not kwargs
        and len(args) == 3
        and type(args[0]) is bool
        and type(args[1]) is type(args[2]) is int
    ):
        return torch.sym_ite(*args)
    if not kwargs and node.target in SCALAR_OPERATORS:
        if all(type(arg) in (int, bool, float) for arg in args):
            return node.target(*args)
        if (
            node.target is operator.getitem
            and isinstance(args[0], (list, tuple))
            and type(args[1]) is int
        ):
            return args[0][args[1]]
    return run_op(node.target, args, kwargs)


def _defining(node, bind: Dict[Node, Node]):
    """Follow placeholder bindings (loop / cond boundaries) to the node that
    actually defines a value in the enclosing scope."""
    while isinstance(node, Node) and node in bind:
        node = bind[node]
    return node


def _picks_borrowed_result(node) -> bool:
    """Is ``node`` the ``getitem`` of a tensor result that names its
    source's storage (a loop's carried buffer, a tile)?  Not when the
    source writes each result into a buffer of its own
    (``results_own_storage``): such a pick is the buffer."""
    return (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target is operator.getitem
        and isinstance(_val(node), torch.Tensor)
        and not results_own_storage(node.args[0])
    )


def _root(node, bind: Dict[Node, Node]):
    """Follow placeholder bindings, tile ``subview`` / ``getitem`` indexing
    and host stores (a ``copy_`` names the buffer it wrote) to the root
    buffer node (the top-level alloc / input that carries
    ``meta['space']``)."""
    while isinstance(node, Node):
        if node in bind:
            node = bind[node]
        elif (destination := store_destination(node)) is not None:
            node = destination
        elif node.op == "call_function" and node.target is _SUBVIEW:
            node = node.args[0]
        elif _picks_borrowed_result(node):
            node = node.args[0]
        elif node.op == "call_function" and is_nop(node):
            node = node.args[0]
        else:
            break
    return node


def _dma_dir(node: Node, bind):
    """Which DRAM buffer does copy ``node`` index, and is it a load?  An
    ``async_load`` reads its ``src``, an ``async_store`` writes its ``dst``.
    Returns ``(root_buffer, is_load)`` -- the root carries the dtype for
    bytes.

    Raises:
        ValueError: The indexed operand is not rooted in DRAM, a malformed
            graph.
    """
    is_load = node.target is _ASYNC_LOAD
    operand = node.args[0] if is_load else node.args[1]
    root = _root(operand, bind)
    space = root.meta.get("space") if isinstance(root, Node) else None
    if space != "DRAM":
        raise ValueError(
            f"{node.target.name()} {node.name}: its indexed operand "
            f"{operand} -> root {root} is in {space!r}, not DRAM"
        )
    return root, is_load


def _trace_source(node, bind: Dict[Node, Node]) -> Node:
    """Recurse *upward* from a buffer to the ``get_attr`` or placeholder it
    originates from, stopping at the first op that computes on its input.
    Everything in between only moves data (``repeat_kv``'s expand / stack /
    permute / reshape, the ``index_put_`` cache write) or re-encodes it
    (``QUANTIZE_FAMILY_OPS``)."""
    seen = set()
    while isinstance(node, Node) and node not in seen:
        seen.add(node)
        if node in bind:
            node = bind[node]
            continue
        if node.op != "call_function" or not node.all_input_nodes:
            return node
        if is_compute_op(node) and node.target not in QUANTIZE_FAMILY_OPS:
            return node
        node = node.all_input_nodes[0]
    return node


def _buf_category(buf, bind: Dict[Node, Node], kv_buffers) -> str:
    """Classify a DMA's DRAM root buffer by the tensor role it plays, so
    traffic can be split: a buffer of ``kv_buffers``, the targets holding
    KV-cache data, is ``"kv"``; a real parameter (``get_attr``) is
    ``"weight"``; a graph input or an intermediate ``voyager.alloc`` is
    ``"activation"``.

    The buffer is often not the cache ``get_attr`` itself but an intermediate
    (e.g. the ``repeat_kv`` ``permute`` that produces the 32-head K), so trace
    *upward* to the originating ``get_attr`` before classifying."""
    if not isinstance(buf, Node):
        return "activation"
    src = _trace_source(buf, bind)
    if any(n.op == "get_attr" and n.target in kv_buffers for n in (src, buf)):
        return "kv"
    if buf.op == "get_attr" or src.op == "get_attr":
        return "weight"
    return "activation"


def _inserted_into(node: Node):
    """The buffer a ``voyager.insert`` stores ``node`` into; ``None`` when
    none does."""
    return next(
        (
            user.args[1]
            for user in node.users
            if user.target is _INSERT and user.args[0] is node
        ),
        None,
    )


def _is_dram_copy(node: Node, bind: Dict[Node, Node]) -> bool:
    """A tensor the accelerator does not compute but must still materialize in
    DRAM -- a ``pad`` / ``expand`` / ``cat`` / ``permute``, a host store
    (``copy_`` / ``index_put_``) into a DRAM buffer, or a buffer clone an
    ``insert`` stores into one.  An ``alloc`` names a buffer without filling
    it, and a view (``reshape`` / ``getitem`` / ``select``) borrows its
    source's space without moving a byte; a host store names its
    destination too, but writes it.  A ``getitem`` picks a result its op
    already wrote.
    """
    stored_into = _inserted_into(node)
    space = (
        node.meta.get("space")
        if stored_into is None
        else _root(stored_into, bind).meta.get("space")
    )
    return (
        space == "DRAM"
        and node.target is not _ALLOC
        and node.target is not operator.getitem
        and (viewed_buffer(node) is None or store_destination(node) is not None)
    )


# An op that writes *into* an existing tensor rather than producing a new one.
# Arg 0 is its destination: written through, not read, and its output is that
# whole destination however little of it the op touches.  The value is the
# argument whose size is what the op really moves -- ``None`` when the op
# overwrites the whole destination, so its output already sizes it.  The
# KV-cache write ``index_put_(cache, [.., pos], kv)`` is why this exists: sized
# by its output it would charge the whole cache to store a single token.
_INPLACE_SRC = {
    torch.ops.aten.index_put_.default: 2,
    torch.ops.aten.copy_.default: None,
}


def _copy_traffic(node: Node, bind: Dict[Node, Node], kv_buffers):
    """``(reads, writes)`` for a DRAM materialization -- every tensor input
    is read, the output is written.  ``cat`` / ``stack`` simply have several reads.

    A read is capped at the output size: a copy never reads more than it writes.
    ``pad`` / ``stack`` / ``permute`` do sweep their whole source, but one that
    keeps only part of it does not -- a ``slice`` reads just the slice, and an
    ``embedding`` just the rows it gathers.  Uncapped, a 512-token lookup would
    charge the entire embedding table (1 GB for 4 MB of rows).  The cap is a
    heuristic, not a law: it is exact for every op we lower today, but an op
    that genuinely re-reads its source would need its own rule.

    An in-place write (``_INPLACE_SRC``) does not read the destination it
    overwrites, and one that scatters is sized by the tensor it scatters rather
    than by its output.  A value an ``insert`` stores writes the buffer it is
    stored into.  A one-element constant or a codebook / qmap goes by
    value and owns no DRAM (``passed_whole``), so it is not read; a buffer a
    host store writes owns DRAM, and is.

    Each side is ``(bytes, category, root)``: ``root`` is the DRAM buffer it
    reads or writes (an in-place op's destination), which ``--dram_sim``
    streams the bytes from, starting at its first byte.  An op of several
    results writes each into its own buffer (``results_own_storage``): one
    write per result.
    """
    src = _INPLACE_SRC.get(node.target)
    dest = node.args[0] if node.target in _INPLACE_SRC else _inserted_into(node)
    if results_own_storage(node):
        results = sorted(node.users, key=lambda item: item.args[1])
        writes = [
            (
                tile_bytes(item, _shape(item)),
                _buf_category(item, bind, kv_buffers),
                item,
            )
            for item in results
        ]
    else:
        written = node.args[src] if src is not None else node
        target = _root(dest, bind) if dest is not None else node
        category = _buf_category(node, bind, kv_buffers)
        writes = [(tile_bytes(written, _shape(written)), category, target)]
    out_bytes = sum(n_bytes for n_bytes, _, _ in writes)
    reads = []
    for inp in node.all_input_nodes:
        if not isinstance(_val(inp), torch.Tensor) or inp is dest:
            continue
        root = _root(inp, bind)
        # A constant the memory plan gave no DRAM goes by value, as does a
        # local variable of the CPU.
        if held_by_cpu(root) or (
            isinstance(root, Node)
            and root.op == "get_attr"
            and root.meta.get("space") != "DRAM"
        ):
            continue
        space = root.meta.get("space") if isinstance(root, Node) else None
        if space != "DRAM":
            raise ValueError(
                f"{node.name}: input {inp.name} roots in {space!r}, not DRAM "
                f"-- a Scratchpad source would be an async_store"
            )
        n_bytes = min(tile_bytes(inp, _shape(inp)), out_bytes)
        reads.append((n_bytes, _buf_category(inp, bind, kv_buffers), root))
    return reads, writes


def _priced_side(rs, side, is_write: bool):
    """A ``_copy_traffic`` side ``(bytes, category, root)`` as the
    ``(bytes, category, price)`` ``dram_copy`` takes."""
    n_bytes, category, root = side
    price = rs.dram.stream(root, n_bytes, is_write) if rs.dram else None
    return n_bytes, category, price


def _row_major(shape) -> List[int]:
    return [math.prod(shape[d + 1 :]) for d in range(len(shape))]


def _dram_view(node, bind: Dict[Node, Node], env):
    """``(root, offset, strides)``: the DRAM buffer ``node`` views, where the
    view starts (in the root's elements) and its stride along each of
    ``node``'s dims, following ``_root``'s path (a host store names the
    buffer it wrote).  A ``subview`` composes as
    ``voyager.subview`` does; a reshape keeps a contiguous view contiguous,
    and a non-contiguous one only adds or drops size-1 dims.

    Raises:
        NotImplementedError: On a reshape of a non-contiguous view.
    """
    while isinstance(node, Node) and node in bind:
        node = bind[node]
    # A host store (``copy_`` / ``index_put_``) returns the buffer it
    # wrote, whole.
    if (destination := store_destination(node)) is not None:
        return _dram_view(destination, bind, env)
    is_view = node.op == "call_function" and (
        node.target is _SUBVIEW or is_nop(node) or _picks_borrowed_result(node)
    )
    shape = _shape(node)
    if not is_view:
        return node, 0, _row_major(shape)
    root, offset, strides = _dram_view(node.args[0], bind, env)
    if node.target is operator.getitem:
        return root, offset, strides
    if node.target is _SUBVIEW:
        offsets, _sizes, steps = (
            [int(_resolve(v, env)) for v in vs] for vs in node.args[1:4]
        )
        squeezed = node.args[4] if len(node.args) > 4 else ()
        offset += sum(o * s for o, s in zip(offsets, strides))
        kept = [d for d in range(len(steps)) if d not in squeezed]
        return root, offset, [strides[d] * steps[d] for d in kept]
    source = _shape(node.args[0])
    big = [d for d, n in enumerate(source) if n != 1]
    contiguous = _row_major(source)
    if all(strides[d] == contiguous[d] for d in big):
        return root, offset, _row_major(shape)
    if [source[d] for d in big] != [n for n in shape if n != 1]:
        raise NotImplementedError(
            f"--dram_sim: {node.name} reshapes a non-contiguous DRAM view "
            f"(source {node.args[0]} {source} at strides {strides} "
            f"-> {shape})"
        )
    big_strides = iter(strides[d] for d in big)
    return root, offset, [next(big_strides) if n != 1 else 0 for n in shape]


def _moved_block(node: Node, is_load: bool, fill, env):
    """``(offsets, sizes)`` of the block copy ``node`` moves out of
    (``is_load``) or into its DRAM operand, along each of that operand's dims,
    as the op itself moves it: a padded load reads only the part of its block
    inside its source (``padded_load_block``), and a ``count`` cuts the block.
    A copy stamped with a CSR fill moves that share of its whole block instead:
    its ``count`` is read off a buffer the walk holds no values of, so it
    resolves to a stand-in zero (``shape_prop.run_op``).  A load that steps
    through its source is priced as a plain load of the elements it reads, from
    its first one (decided: owner, a load doing a move costs the bytes it
    moves)."""
    a = copy_args(node)
    operand, tile = (a["src"], a["dst"]) if is_load else (a["dst"], a["src"])
    sizes = block_extent(_shape(tile), a["permutation"])
    offsets = [int(_resolve(o, env)) for o in a["offsets"]]
    pad = a["padding"]
    if pad is not None:
        return padded_load_block(offsets, sizes, pad, _shape(operand))
    if a["count"] is not None and fill is None:
        count = [int(_resolve(c, env)) for c in a["count"]]
        sizes = [min(z, c) for z, c in zip(sizes, count)]
    return offsets, sizes


def _dma_price(node: Node, is_load: bool, fill, block, env, ctx):
    """DRAMSim3's price of copy ``node`` moving ``block``
    (``_moved_block``) out of (``is_load``) or into its DRAM operand."""
    operand = node.args[0] if is_load else node.args[1]
    root, view_offset, view_strides = _dram_view(operand, ctx.bind, env)
    offsets, sizes = block
    return ctx.rs.dram.block(
        root, view_offset, view_strides, offsets, sizes, not is_load, fill
    )


def _counter_key(counter_arg, bind):
    """The identity of the counter a copy / ``async_wait`` / ``commit``
    names: its ``alloc`` node, reached through the placeholder
    bindings of the loop / cond / commit regions between."""
    return id(_defining(counter_arg, bind))


def _num_steps(node: Node) -> int:
    n = 1
    for start, end, step in loop_extents(node):
        n *= max(0, math.ceil((end - start) / step))
    return n


def _walk(gm: GraphModule, env, ctx: _Ctx, path):
    """Schedule every node of ``gm`` in program order; return the resolved
    values of its ``output`` (for loop-carried threading).  A top-level node
    names the kernel (its ``meta['scope']``) every event under it is
    attributed to."""
    rs = ctx.rs
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "get_attr"):
            continue
        if node.op == "output":
            return _resolve(node.args[0], env)
        if ctx.depth == 0:
            scope = node.meta.get("scope")
            kernel = scope[0] if scope else node.name
            if kernel != rs.cur_kernel:
                rs.cur_kernel = kernel
                rs.launch(kernel)

        t = node.target
        if is_dispatch(node):
            # The ops the sync pass dispatches to a unit (a fused module, a
            # ``with_scratch`` region, a bare op), each its builder
            # stamped.  Host work -- an op Voyager runs on the CPU, inside
            # a kernel or between kernels -- takes no unit time.
            rs.compute(node, path)
        elif t is WHILE_LOOP:
            env[node] = _run_loop(node, gm, env, ctx, path)
        elif t is COND:
            env[node] = _run_cond(node, gm, env, ctx, path)
        elif t is COMMIT:
            env[node] = _run_commit(node, gm, env, ctx, path)
        elif t in COPY_OPS:
            buf, is_load = _dma_dir(node, ctx.bind)
            fill = node.meta.get(CSR_FILL_META)
            block = _moved_block(node, is_load, fill, env)
            n_bytes = tile_bytes(buf, block[1])
            if fill is not None:
                n_bytes = math.ceil(n_bytes * fill)
            key = _counter_key(copy_args(node)["counter"], ctx.bind)
            price = (
                _dma_price(node, is_load, fill, block, env, ctx)
                if rs.dram is not None
                else None
            )
            category = _buf_category(buf, ctx.bind, ctx.kv_buffers)
            rs.async_dma(node, n_bytes, is_load, key, path, category, price)
        elif t is _ASYNC_WAIT:
            key = _counter_key(node.args[0], ctx.bind)
            rs.async_wait(node, key, _resolve(node.args[1], env), path)
        elif t is _INSERT:
            # Destination-passing write: pure bookkeeping, zero-time -- the
            # producing compute already carries its destination.  (An async
            # producer adds its completion via voyager.commit's ``post``, not
            # the insert.)
            pass
        elif held_by_cpu(node):
            # A scalar compute op the CPU holds the result of: its own
            # time, and no DRAM traffic.
            rs.cpu_op(node, cpu_op_cycles(node, 1), path)
        elif _cpu_computes(node, ctx.rs.cost) and not _is_dram_copy(
            node, ctx.bind
        ):
            # The CPU computes on scratchpad tiles in place (a split-K add
            # in a dtype the vector unit does not take): its own time, and
            # no bus or DRAM traffic.
            rs.cpu_op(node, cpu_op_cycles(node, _val(node).numel()), path)
        elif _is_dram_copy(node, ctx.bind):
            reads, writes = _copy_traffic(node, ctx.bind, ctx.kv_buffers)
            reads = [_priced_side(rs, side, False) for side in reads]
            writes = [_priced_side(rs, side, True) for side in writes]
            rs.dram_copy(node, reads, writes, path)
            # An op no unit computes, which the CPU computes itself, holds
            # the CPU for its own time too; other host work is not priced.
            if _cpu_computes(node, ctx.rs.cost):
                rs.cpu_op(node, cpu_op_cycles(node, _val(node).numel()), path)
        elif is_scalar_node(node):
            # Index arithmetic on Python scalars: evaluated, not priced.
            env[node] = _eval(node, env)
        elif _writes_on_chip(node, ctx.bind):
            raise NotImplementedError(
                f"{node.name}: {node.target} writes on-chip memory, and the "
                "estimator has no rule for what it costs"
            )
    return None


def _cpu_computes(node: Node, config) -> bool:
    """Does the CPU compute ``node`` as an op of its own: is it a kernel
    node no unit of ``config``'s build computes (``unit_of``'s
    ``OpUnit.cpu_reason``), which bufferization leaves whole?  A host op
    that is no kernel node moves data, and is priced as its transfer."""
    return is_kernel_node(node) and unit_of(node, config).cpu_reason is not None


def _writes_on_chip(node: Node, bind) -> bool:
    """Does ``node`` compute a tensor (``computes_into_borrowed_storage``)
    into on-chip memory: does its own space, or the buffer an ``insert``
    stores it to, root anywhere but DRAM?"""
    if not computes_into_borrowed_storage(node):
        return False
    written = [node] + [
        user.args[1]
        for user in node.users
        if user.target is _INSERT and user.args[0] is node
    ]
    spaces = {_root(n, bind).meta.get("space") for n in written}
    return bool(spaces - {None, "DRAM"})


def _bind(phs, sources, env, ctx, carried_vals=None):
    """Bind a body / branch's placeholders into the shared ``env``: carried
    indices take threaded scalar values; the rest resolve from their source.
    Record each binding's source node so a counter can be rooted across
    the loop / cond boundary."""
    for i, (ph, src) in enumerate(zip(phs, sources)):
        if carried_vals is not None and i < len(carried_vals):
            env[ph] = carried_vals[i]
        else:
            env[ph] = _resolve(src, env)
        if isinstance(src, Node):
            ctx.bind[ph] = src


# --------------------------------------------------------------------------
# Loops: walk the fill, fold the steady state, walk the drain
# --------------------------------------------------------------------------


def _carried_delta(old, new) -> tuple:
    """How the loop-carried values changed over one iteration: a numeric
    difference per scalar, ``0`` for an object threaded through unchanged,
    and a fresh marker for anything else (which no other iteration can
    match)."""
    out = []
    for a, b in zip(old, new):
        if isinstance(b, (int, float)) and isinstance(a, (int, float)):
            out.append(b - a)
        elif b is a:
            out.append(0)
        else:
            out.append(("obj", id(b)))
    return tuple(out)


@dataclass
class _Iteration:
    """One walked iteration as the folder remembers it."""

    key: tuple
    snapshot: tuple
    counters: tuple
    clock: int
    carried: list
    first_eid: int
    end_eid: int


@dataclass
class _Plan:
    """A confirmed period: what one more period does to the state."""

    period: int
    shift: int
    recipe: Recipe
    counters: tuple
    template: List[tuple]  # the period's iteration keys, in order
    snapshot: tuple  # the state at the end of the template period


@dataclass
class _Trial:
    """A jump under verification: the next ``period`` walked iterations
    must reproduce ``plan.template`` and land on the predicted state, or
    the jump is undone and retried one period shorter."""

    plan: _Plan
    repeats: int
    cp: Checkpoint
    step: int
    carried: list
    finder_len: int
    window_len: int
    matched: int = 0


class _Fold:
    """Fold one ``while_loop``'s steady state while it is walked.

    Every walked iteration is pushed as a key to a ``PeriodFinder``.  When
    the last ``2P`` iterations form two identical periods and the scheduler
    state after them is a pure time-shift of the state one period earlier,
    the whole periods ahead are skipped in one step -- but only as far as
    the loop's ``Structure`` shows every skipped iteration repeating the
    class of the one a period before it, so a store every K-th step or an
    edge row the two periods did not contain is walked, never folded.  The
    state advances by ``repeats`` periods under the recipe, the byte
    counters by ``repeats`` periods' worth, the carried scalars to their
    solved values, and a ``LoopSkip`` stands in for the records.  The next
    period is then walked and must match the template; if it does not, the
    jump is undone from a checkpoint and retried one period shorter.  At
    least two periods always remain to be walked after a jump.  A loop with
    no ``Structure`` is walked in full.
    """

    WINDOW = 2 * MAX_PERIOD + 1

    def __init__(
        self,
        rs: ResourceState,
        stats: LoopStats,
        steps: int,
        structure: Optional[Structure],
    ):
        self.rs = rs
        self.stats = stats
        self.steps = steps
        self.structure = structure
        self.finder = PeriodFinder(
            multiple_of=(
                max(1, structure.class_period()) if structure is not None else 1
            )
        )
        self.window: List[_Iteration] = []
        self.trial: Optional[_Trial] = None
        self.cap: Dict[int, int] = {}  # period -> repeats still allowed
        self.next_first = len(rs.records)

    def observe(self, key, step: int, carried: list):
        """Record the iteration just walked (``step`` is the next index);
        return the index and carried values to continue from."""
        rs = self.rs
        self.stats.walked += 1
        if self.structure is None:
            return step, carried
        self.window.append(
            _Iteration(
                key,
                rs.snapshot(),
                rs.counters(),
                rs.clock(),
                carried,
                self.next_first,
                len(rs.records),
            )
        )
        self.next_first = len(rs.records)
        if self.trial is not None:
            return self._check(key, step, carried)
        if len(self.window) > self.WINDOW:
            del self.window[: len(self.window) - self.WINDOW]
        period = self.finder.push(key)
        if period is None or self.steps - step < 3 * period:
            return step, carried
        cap = self.cap.get(period)
        if cap is not None and cap <= 0:
            self.finder.reject(period)
            return step, carried
        plan = self._confirm(period)
        if plan is None:
            self.finder.reject(period)
            return step, carried
        repeats = (self.steps - step - 2 * period) // period
        if cap is not None:
            repeats = min(repeats, cap)
        return self._jump(plan, repeats, step, carried)

    def _confirm(self, period: int) -> Optional[_Plan]:
        w = self.window
        n = len(w)
        if n < 2 * period:
            return None
        a, b = n - 2 * period, n - period
        for m in range(period):
            if w[a + m].key != w[b + m].key:
                return None
        last_a, last_b = w[b - 1], w[n - 1]
        shift = last_b.clock - last_a.clock
        recipe = snapshot_recipe(last_a.snapshot, last_b.snapshot, shift)
        if recipe is None:
            return None
        return _Plan(
            period=period,
            shift=shift,
            recipe=recipe,
            counters=tuple(
                y - x for x, y in zip(last_a.counters, last_b.counters)
            ),
            template=[w[b + m].key for m in range(period)],
            snapshot=last_b.snapshot,
        )

    def _jump(self, plan: _Plan, repeats: int, step: int, carried: list):
        rs = self.rs
        period = plan.period
        # The skipped iterations and the period walked to verify the landing
        # must all repeat the class of the iteration a period before them.
        # A structure that breaks before the loop ends means the period is a
        # divisor of the true one (a store every K-th step, a row of tiles);
        # a longer period folds past the break, so this one is dropped after
        # the jump, or at once when the jump is not worth taking.
        wanted = repeats
        allowed = self.structure.periodic(step, period, (repeats + 1) * period)
        repeats = min(repeats, allowed // period - 1)
        if repeats < wanted:
            self.cap[period] = 0
            if repeats < 4:
                self.finder.reject(period)
                return step, carried
        cp = rs.checkpoint()
        w = self.window
        n = len(w)
        rs.load_snapshot(advance_snapshot(plan.snapshot, plan.recipe, repeats))
        rs.add_counters(plan.counters, repeats)
        rs.skips.append(
            LoopSkip(
                loop_uid=self.stats.loop_uid,
                kernel=rs.cur_kernel,
                after_eid=len(rs.records) - 1,
                first_step=step,
                period=plan.period,
                repeats=repeats,
                template=tuple(
                    range(w[n - plan.period].first_eid, w[n - 1].end_eid)
                ),
                shift=plan.shift,
                start=w[n - 1].clock,
                bytes=dict(
                    zip(
                        ("read", "write", "weight", "activation", "kv"),
                        plan.counters[:5],
                    )
                ),
                energy_pj=plan.counters[5],
                requests=plan.counters[6],
                row_hits=plan.counters[7],
            )
        )
        self.stats.skipped += plan.period * repeats
        self.stats.period = plan.period
        self.stats.shift = plan.shift
        self.trial = _Trial(
            plan=plan,
            repeats=repeats,
            cp=cp,
            step=step,
            carried=carried,
            finder_len=len(self.finder),
            window_len=n,
        )
        landing = step + plan.period * repeats
        return landing, self.structure.carried_at(landing)

    def _check(self, key, step: int, carried: list):
        t = self.trial
        plan = t.plan
        ok = key == plan.template[t.matched]
        t.matched += 1
        if ok and t.matched < plan.period:
            return step, carried
        if ok:
            want = advance_snapshot(plan.snapshot, plan.recipe, t.repeats + 1)
            ok = self.window[-1].snapshot == want
        if ok:
            self.trial = None
            return step, carried
        return self._undo()

    def _undo(self):
        t = self.trial
        self.trial = None
        self.rs.restore(t.cp)
        self.finder.truncate(t.finder_len)
        del self.window[t.window_len :]
        self.next_first = len(self.rs.records)
        repeats = t.repeats - 1
        self.cap[t.plan.period] = repeats
        if repeats <= 0:
            self.finder.reject(t.plan.period)
            return t.step, t.carried
        return self._jump(t.plan, repeats, t.step, t.carried)


def _run_loop(node: Node, gm: GraphModule, env, ctx: _Ctx, path):
    body = getattr(gm, str(node.args[1].target))
    carried = list(node.args[2])
    extra = list(node.args[3]) if len(node.args) > 3 else []
    phs = placeholder_nodes(body)
    steps = _num_steps(node)
    rs = ctx.rs
    stats = rs.enter_loop(node, steps)
    prev_loop, rs.cur_loop = rs.cur_loop, id(node)
    outer_trace, outer_base = rs.trace, rs.trace_base
    ctx.depth += 1

    def iteration(step, vals):
        _bind(phs, carried + extra, env, ctx, vals)
        out = _walk(body, env, ctx, tuple(path) + (step,))
        return out, (list(out) if isinstance(out, (list, tuple)) else [out])

    out = vals = [_resolve(c, env) for c in carried]
    if not ctx.fold:
        for step in range(steps):
            out, vals = iteration(step, vals)
        stats.walked += steps
    else:
        structure = (
            loop_structure(node, gm, env, vals, steps) if steps >= 4 else None
        )
        fold = _Fold(rs, stats, steps, structure)
        step = 0
        while step < steps:
            base = rs.clock()
            rs.trace, rs.trace_base = [], base
            out, new = iteration(step, vals)
            key = (
                tuple(rs.trace),
                rs.clock() - base,
                _carried_delta(vals, new),
            )
            step, vals = fold.observe(key, step + 1, new)
        rs.trace, rs.trace_base = outer_trace, outer_base
    ctx.depth -= 1
    rs.exit_loop(stats)
    rs.cur_loop = prev_loop
    return out


def _run_cond(node: Node, gm: GraphModule, env, ctx: _Ctx, path):
    """Walk the branch a ``torch.cond`` takes.  A scalar predicate (a
    position, a loop index) picks its branch.  A tensor predicate holds data
    the estimator never computes, so the cond is priced at its slower
    branch: each branch is walked from the same state, and the one whose
    walk ends later is kept (the false branch on a tie)."""
    pred = _resolve(node.args[0], env)
    true_branch, false_branch = node.args[1], node.args[2]
    if not isinstance(pred, torch.Tensor):
        branch = true_branch if pred else false_branch
        return _walk_branch(node, branch, gm, env, ctx, path)
    rs = ctx.rs
    start = rs.checkpoint()
    _walk_branch(node, true_branch, gm, env, ctx, path)
    true_end = rs.clock()
    rs.restore(start)
    out = _walk_branch(node, false_branch, gm, env, ctx, path)
    if rs.clock() >= true_end:
        return out
    rs.restore(start)
    return _walk_branch(node, true_branch, gm, env, ctx, path)


def _walk_branch(node: Node, branch: Node, gm: GraphModule, env, ctx, path):
    """Walk ``branch``, a branch of ``torch.cond`` ``node``, on the cond's
    operands; returns its output's resolved values."""
    branch_gm = getattr(gm, str(branch.target))
    operands = list(node.args[3]) if len(node.args) > 3 else []
    _bind(placeholder_nodes(branch_gm), operands, env, ctx)
    ctx.depth += 1
    try:
        return _walk(branch_gm, env, ctx, path)
    finally:
        ctx.depth -= 1


def _run_commit(node: Node, gm: GraphModule, env, ctx: _Ctx, path):
    """A committed (async) region: it is parked until every wait in
    ``dependencies`` holds, then its body walks off the program clock (its
    compute occupies the datapath without advancing the program clock) and
    ``post`` is added to with the last body op's completion.  See
    ``ResourceState.register_commit``.  The waits' counters and thresholds
    are resolved now (the thresholds were computed before the commit); the
    body walk is deferred into ``run``."""
    sub = getattr(gm, str(node.args[0].target))
    waits = [
        (unit, _counter_key(counter, ctx.bind), _resolve(threshold, env))
        for unit, pairs in (node.kwargs.get("dependencies") or {}).items()
        for counter, threshold in pairs
    ]
    post = node.kwargs.get("post")
    post_key = _counter_key(post, ctx.bind) if post is not None else None
    lanes = _dispatched_lanes(sub, ctx.rs)
    result = {}

    def run():
        _bind(placeholder_nodes(sub), list(node.args[1:]), env, ctx)
        ctx.depth += 1
        try:
            result["out"] = _walk(sub, env, ctx, path)
        finally:
            ctx.depth -= 1
        if post_key is not None:
            ctx.rs.post_counter(post_key, node)

    sync_commands = len(waits) + (post_key is not None)
    ctx.rs.register_commit(node, waits, sync_commands, run, lanes, path)
    return result.get("out")


def _dispatched_lanes(gm: GraphModule, rs) -> Dict[str, int]:
    """How many passes do the dispatches of a committed body ``gm``
    (``is_dispatch``) make on each unit?  Each dispatch's
    ``OpInfo.hardware_passes`` on each of its units."""
    lanes = {}
    for node in gm.graph.nodes:
        if is_dispatch(node):
            op = rs.get_op(node)
            for lane in op.units:
                lanes[lane] = lanes.get(lane, 0) + op.hardware_passes(lane)
    return lanes


def estimate_schedule(
    model: GraphModule, config, *, full_walk: bool = False, calibration=None
) -> ScheduleResult:
    """Walk a bufferized + memory-planned FX graph and return its schedule:
    the walked timing records, the folded steady-state runs, total latency,
    and DRAM read / write bytes.

    Args:
        model: The graph; shapes come from its nodes' ``meta['val']`` /
            ``.value`` (set during bufferization), so nothing is re-run.
        config: The ``AcceleratorConfig``; ``hardware_config.dram_cycles``
            converts its physical units to cycles.
        full_walk: Walk every loop iteration instead of folding the steady
            state -- the reference the fold must match exactly.
        calibration: A ``Calibration`` of RTL-measured kernel cycles, applied
            to each compute op as it is priced.
    """
    groups = kernel_groups(model)
    rs = ResourceState(config, calibration)
    rs.kernel_groups = {k: g.key for k, g in groups.items()}
    ctx = _Ctx(
        rs=rs,
        kv_buffers=model.meta["kv_cache_buffers"],
        bind={},
        fold=not full_walk,
    )
    _walk(model, {}, ctx, ())
    rs.assert_commits_drained("<graph end>")
    busy_compute, busy_dram, busy_any = busy_unions(rs.records, rs.skips)

    return ScheduleResult(
        records=rs.records,
        ops=list(rs.ops.values()),
        total_latency=rs.now,
        dram_read_bytes=rs.read_bytes,
        dram_write_bytes=rs.write_bytes,
        cost=config,
        dram_weight_bytes=rs.cat_bytes["weight"],
        dram_activation_bytes=rs.cat_bytes["activation"],
        dram_kv_bytes=rs.cat_bytes["kv"],
        skips=rs.skips,
        loops=list(rs.loop_stats.values()),
        busy_compute=busy_compute,
        busy_dram=busy_dram,
        busy_any=busy_any,
        kernel_groups=groups,
        dram=rs.dram,
        dram_energy_pj=rs.dram_energy_pj,
        dram_standby_pj=rs.dram_standby_pj,
        dram_requests=rs.dram_requests,
        dram_row_hits=rs.dram_row_hits,
    )
