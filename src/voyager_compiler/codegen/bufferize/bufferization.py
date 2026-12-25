"""
Bufferization pass: rewrite tiled FX nodes into an explicit bufferized FX graph.

For each *tiled* GEMM / conv2d / pointwise / pool ``call_function``, the pass
builds a ``while_loop`` nest over ``voyager.*`` primitives (via the ``pipeline``
software-pipelining builders) and splices it into the graph in place of the
node.  Untiled nodes (operands/outputs fit on-chip) are bufferized trivially;
fused ``call_module`` submodules dispatch on their anchor op and apply the
post-op tail in the kernel.

Runs after operator fusion and before memory allocation.
"""

import dataclasses
import functools
import hashlib
import itertools
import logging
import operator
import re
from typing import Dict, Optional

import torch
import torch.fx as fx
from torch.fx import GraphModule, Node
from torch.fx.graph import _illegal_names

from voyager_compiler.timing import tallied
from voyager_compiler.codegen.node_info import (
    CAST_OPS,
    bound_operands,
    csr_quantize_node,
    get_anchor_node,
    held_by_cpu,
    is_aliasing_op,
    is_channels_last,
    is_compute_node,
    is_compute_op,
    is_kernel_node,
    is_nop,
    passed_whole,
    produces_tensor,
    store_destination,
    subgraph_module,
    viewed_buffer,
)
from voyager_compiler.codegen.csr import BASE_TABLE_TAG, PRODUCER_META
from voyager_compiler.codegen.subgraph import (
    placeholder_operands,
    replace_node_with_graph_module,
)
from voyager_compiler.codegen.bufferize.kernel_check import (
    NumericsCheck,
)
from voyager_compiler.codegen.bufferize.ops import (
    COPY_OPS,
    MemoryLevel,
    oracle_disabled,
)
from voyager_compiler.codegen.bufferize.pipeline import SPEC_DTYPE_META
from voyager_compiler.codegen.bufferize.view_lowering import (
    lower_views,
    result_chain,
)
from voyager_compiler.codegen.bufferize.utils import (
    BuildContext,
    collect_codebook_nodes,
)
from voyager_compiler.codegen.tiling import (
    kernel_buffers,
    kernel_store_lag,
    read_kernel,
    window_loaded_inputs,
    window_stored_outputs,
)
from voyager_compiler.shape_prop import set_node_value

logger = logging.getLogger(__name__)

voyager = torch.ops.voyager

# The largest tensor literal a build-cache key holds by value; a kernel whose
# contract holds a larger one is not cached.
_KEYED_TENSOR_ELEMENTS = 64


# ---------------------------------------------------------------------------
# Memory-location annotation (self-contained; does NOT reuse _should_use_dram)
# ---------------------------------------------------------------------------

_VOYAGER_ALLOC = torch.ops.voyager.alloc.default  # DRAM output buffer
_WHILE_LOOP = torch.ops.higher_order.while_loop
_COND = torch.ops.higher_order.cond
_COMMIT = torch.ops.higher_order.commit
_WITH_SCRATCH = torch.ops.higher_order.with_scratch


_VOYAGER_INSERT = torch.ops.voyager.insert.default
_ATEN_CLONE = torch.ops.aten.clone.default
_VOYAGER_ZEROS = torch.ops.voyager.zeros.default
_SUBVIEW = torch.ops.voyager.subview.default

# The space a ``voyager.alloc`` at each level lives in; an alloc at any other
# level is in DRAM.  A Register alloc is a hardware counter.
_ALLOC_SPACE = {
    int(MemoryLevel.SRAM): "Scratchpad",
    int(MemoryLevel.LOCAL): "Local",
    int(MemoryLevel.REGISTER): "Register",
}
# The spaces the datapath reads its tiles from and stores its results to.
_ON_CHIP = ("Scratchpad", "Local")


def annotate_tensor_spaces(gm: GraphModule, backend) -> None:
    """Alloc-only memory model: mark the *buffers* and validate that every tile
    computation lands in one.

      * **Buffers** carry ``node.meta['space']``: a ``voyager.alloc`` is
        Scratchpad (``MemoryLevel.SRAM``), Local (``MemoryLevel.LOCAL``),
        Register (``MemoryLevel.REGISTER``, a counter) or DRAM (any other
        level arg), and a top-level input placeholder or weight ``get_attr``
        is DRAM.  A *view* of
        a buffer — a slot-slot ``select``, a reshape, a loop result — takes the
        space of what it views, threading through the loop / cond boundary.
        Codebooks / qmaps are *params* (passed to the accelerator, not memory) —
        unmarked.  A tensor the accelerator does not compute is DRAM,
        unless the CPU would hold it as a scalar (``held_by_cpu``), only
        ops read it and the target's CPU holds scalars
        (``Backend.cpu_holds_scalars``): that is a local variable of the
        CPU's program, with no buffer and no space.  Everything
        else (DMA, counter waits and resets, index arithmetic) names no
        memory and so carries no space.
      * **Compute** is *not* given a space; it is *validated*.  The array only
        reaches on-chip memory (Scratchpad or Local), so every tile a compute
        op reads must be there (bar codebooks and scalars, which it reads
        whole), and its result must be written back there via ``insert``.

    Recurses into ``while_loop`` and ``cond`` bodies, checking every op inside;
    when an op's result is the body's output, the check threads to the users of
    the loop / cond node in the parent graph.  A violation raises.

    Args:
        gm: The bufferized graph, annotated in place.
        backend: The target's ``Backend``.  An op no unit computes
            (``unit_of``'s ``OpUnit.cpu_reason``) is the CPU's, so it is a
            tensor the accelerator does not compute, not a tile compute;
            whether one element of it is a local variable is the
            target's ``cpu_holds_scalars``.
    """
    codebooks = collect_codebook_nodes(gm)
    _annotate_and_validate(
        gm, codebooks, parent_hop=None, parent_ctx=None, backend=backend
    )


def _result_handles(node: Node, gm: GraphModule, parent_hop: Node) -> list:
    """For ``node`` returned as ``gm``'s output, the parent-graph ``getitem``
    handles of the loop / cond ``parent_hop`` at the matching output slot(s) —
    used to thread the store check across the body boundary.  A region
    returning one value (a ``with_scratch``) has the HOP itself as its
    handle."""
    out = next(x for x in gm.graph.nodes if x.op == "output")
    outs = out.args[0]
    if not isinstance(outs, (list, tuple)):
        return [parent_hop] if outs is node else []
    handles = []
    for index, output in enumerate(outs):
        if output is not node:
            continue

        matching_user = next(
            (
                user
                for user in parent_hop.users
                if user.target is operator.getitem and user.args[1] == index
            ),
            None,
        )
        handles.append(matching_user)
    return handles


def _stored(node: Node, ctx: tuple) -> bool:
    """True if every consumer of ``node``'s value — threading through NOP /
    ``getitem`` wrappers and the body->parent boundary — is an ``insert``."""
    gm, parent_hop, parent_ctx = ctx
    users = list(node.users)
    if not users:
        return False
    for u in users:
        if u.target is _VOYAGER_INSERT:
            continue
        if u.op == "output":
            if parent_hop is None:
                return False  # a top-level graph output, not a store
            for handle in _result_handles(node, gm, parent_hop):
                if handle is None or not _stored(handle, parent_ctx):
                    return False
            continue
        if u.target is operator.getitem or u.target in CAST_OPS or is_nop(u):
            # ``getitem`` / NOP wrappers, and a cast (a cast in the store
            # path is fine — even a real dtype conversion), thread through.
            if not _stored(u, ctx):
                return False
            continue
        return False  # a real compute op consumes the tile -> not stored
    return True


def _reaches_output(node: Node) -> bool:
    """Is ``node``'s value a program output, as it is or through a view of
    it?"""
    return any(
        user.op == "output" or (is_nop(user) and _reaches_output(user))
        for user in node.users
    )


def _space(node):
    """The memory ``node`` names, or ``None`` if it names none."""
    return node.meta.get("space") if isinstance(node, Node) else None


def _validate_compute(node: Node, codebooks: set, ctx: tuple) -> None:
    """The array only reaches on-chip memory, so every tile a compute op reads
    must be there, and its result must be stored back there (via
    ``insert``)."""
    for inp in node.all_input_nodes:
        if not produces_tensor(inp) or passed_whole(inp, codebooks):
            continue
        if _space(inp) not in _ON_CHIP:
            raise ValueError(
                f"compute on {_space(inp)}: {node.op} '{node.name}' "
                f"({node.target}) reads '{inp.name}', which is not an "
                f"on-chip tile"
            )
    if not _stored(node, ctx):
        raise ValueError(
            f"destination-passing violation: result of {node.op} "
            f"'{node.name}' ({node.target}) is not stored to a buffer "
            f"via insert (it feeds a non-store consumer)"
        )


def _walk_region(
    gm, hop, operands, graph_args, codebooks, ctx, backend
) -> None:
    """Walk each body / branch of ``hop`` with its placeholders seeded from the
    operands bound to them, so a tile view inside resolves to the right
    buffer."""
    for graph_arg in graph_args:
        sub = subgraph_module(gm, graph_arg.target)
        if sub is None:
            continue
        phs = [p for p in sub.graph.nodes if p.op == "placeholder"]
        for operand, ph in zip(operands, phs):
            if (space := _space(operand)) is not None:
                ph.meta["space"] = space
        _annotate_and_validate(sub, codebooks, hop, ctx, backend)


def _annotate_and_validate(
    gm: GraphModule, codebooks: set, parent_hop, parent_ctx, backend
) -> None:
    ctx = (gm, parent_hop, parent_ctx)
    for node in gm.graph.nodes:
        if node in codebooks:
            continue  # a param (codebook / qmap), not memory
        if node.op == "placeholder":
            if parent_hop is None and produces_tensor(node):
                node.meta["space"] = "DRAM"  # a model input
        elif node.op == "get_attr":
            # A scalar is passed whole, unless a host store writes it.
            stored = any(store_destination(user) is node for user in node.users)
            if (
                subgraph_module(gm, node.target) is None
                and produces_tensor(node)
                and (stored or not passed_whole(node, codebooks))
            ):
                node.meta["space"] = "DRAM"  # a weight param
        elif node.target is _VOYAGER_ALLOC:
            level = (
                node.args[2] if len(node.args) > 2 else int(MemoryLevel.DRAM)
            )
            node.meta["space"] = _ALLOC_SPACE.get(level, "DRAM")
        elif node.target is _WHILE_LOOP:
            operands = list(node.args[2])
            if len(node.args) > 3:
                operands += list(node.args[3])
            _walk_region(
                gm, node, operands, (node.args[1],), codebooks, ctx, backend
            )
        elif node.target is _COND:
            operands = list(node.args[3]) if len(node.args) > 3 else []
            _walk_region(
                gm, node, operands, node.args[1:3], codebooks, ctx, backend
            )
        elif node.target in (_COMMIT, _WITH_SCRATCH):
            _walk_region(
                gm,
                node,
                list(node.args[1:]),
                (node.args[0],),
                codebooks,
                ctx,
                backend,
            )
        elif is_compute_node(node) and backend.unit_of(node).cpu_reason is None:
            _validate_compute(node, codebooks, ctx)
        elif node.target is _VOYAGER_INSERT:
            src, dst = node.args[0], node.args[1]
            # The on-chip rule is about datapath tiles.  A cloned buffer
            # stored off-chip (``insert(src.clone(), <DRAM window>)`` — the
            # view-lowering pass's parameter copy) is a host move the control
            # processor runs, not a tile leaving the array.
            host_move = isinstance(src, Node) and src.target is _ATEN_CLONE
            if _space(dst) not in _ON_CHIP and not host_move:
                raise ValueError(
                    f"tile store violation: '{node.name}' writes '{dst.name}', "
                    f"which is in {_space(dst)}, not on chip"
                )
        elif (viewed := viewed_buffer(node)) is not None:
            node.meta["space"] = _space(viewed)
        elif produces_tensor(node) and _stored(node, ctx):
            # A value the datapath produces and writes to a buffer via
            # ``insert`` — an explicit tile copy, ``insert(x.clone(), dst)``.
            # Like the compute above it names no memory of its own: it lives in
            # the buffer it is stored to.
            pass
        elif produces_tensor(node):
            # A tensor the accelerator does not compute — a host-side ``pad``,
            # a copy, an op the CPU computes — materializes in DRAM.  A
            # scalar compute op's result only ops read is a local variable
            # of the CPU's program instead, and names no memory.
            local = (
                backend.cpu_holds_scalars
                and held_by_cpu(node)
                and not _reaches_output(node)
            )
            if not local:
                node.meta["space"] = "DRAM"
        # Anything else — a DMA, a counter wait or reset, a fill, index
        # arithmetic — names no memory, so it carries no space.


# ---------------------------------------------------------------------------
# Logical (quantized) dtype propagation
# ---------------------------------------------------------------------------


def _dtype_of(n):
    return n.meta.get("dtype") if isinstance(n, Node) else None


def _set_dtype(n, dt) -> bool:
    """Assign logical dtype ``dt`` to ``n``, replacing any it has; True if
    changed.  A ``None`` ``dt`` changes nothing."""
    if dt is None or not isinstance(n, Node) or n.meta.get("dtype") == dt:
        return False
    n.meta["dtype"] = dt
    return True


def _copy_dtype(target, dt, writer) -> None:
    """Give ``target``, a buffer or a view of one that ``writer`` copies a
    value of logical dtype ``dt`` into, that dtype, unless its spec names
    one (``SPEC_DTYPE_META``): that dtype stays.

    Raises:
        ValueError: ``dt`` is not the dtype ``target``'s spec names.
    """
    spec = (
        target.meta.get(SPEC_DTYPE_META) if isinstance(target, Node) else None
    )
    if spec is None:
        _set_dtype(target, dt)
        return
    if dt is not None and dt != spec:
        raise ValueError(
            f"{writer.name} copies a {dt} value into {target.name}, whose "
            f"pass list stores {spec}"
        )


def _seed_placeholders(operands, placeholders) -> dict:
    """The dtype to seed each of a region's ``placeholders`` with: its bound
    operand's, when it has one.  A placeholder bound to a buffer whose spec
    names its dtype (or a view of one) takes that spec too, so a copy into
    it inside the region is checked against it (``_copy_dtype``)."""
    seed = {}
    for operand, placeholder in zip(operands, placeholders):
        spec = _buffer_of(operand)
        if isinstance(spec, Node) and SPEC_DTYPE_META in spec.meta:
            placeholder.meta[SPEC_DTYPE_META] = spec.meta[SPEC_DTYPE_META]
        if _dtype_of(operand) is not None:
            seed[placeholder] = _dtype_of(operand)
    return seed


def _buffer_of(node):
    """Walk a copy destination back through ``select`` / NOP views to the
    underlying ``alloc`` (or placeholder slot) it writes, so a copy tags the
    buffer and not just the tile view."""
    seen = set()
    while isinstance(node, Node) and node not in seen:
        seen.add(node)
        if node.target is _VOYAGER_ALLOC or node.op == "placeholder":
            break
        if node.target is _SUBVIEW or is_nop(node):
            node = node.args[0]
            continue
        break
    return node


def _outputs_of(gm: GraphModule) -> list:
    outs = next(n for n in gm.graph.nodes if n.op == "output").args[0]
    return list(outs) if isinstance(outs, (list, tuple)) else [outs]


def _thread_hop(gm: GraphModule, hop: Node, operands, graph_args) -> None:
    """Recurse the forward pass into each loop body / cond branch: seed its
    placeholders from the bound ``operands``, propagate, then carry the
    dtypes it derived back out — onto the captured operands (SRAM slots
    written in place) and onto the HOP's ``getitem`` result handles (a cond
    branch's tensor output)."""
    handles = [
        u
        for u in hop.users
        if u.target is operator.getitem and isinstance(u.args[1], int)
    ]
    for ga in graph_args:
        sub = subgraph_module(gm, ga.target)
        if sub is None:
            continue
        phs = [p for p in sub.graph.nodes if p.op == "placeholder"]
        propagate_logical_dtypes(sub, _seed_placeholders(operands, phs))
        for op, ph in zip(operands, phs):
            d = _dtype_of(ph)
            # Bridge a slot view (``select``) to its alloc, so an
            # in-loop-written output slot tags the slot, not just the slice.
            _copy_dtype(_buffer_of(op), d, hop)
            _copy_dtype(op, d, hop)
        outs = _outputs_of(sub)
        for u in handles:
            if u.args[1] < len(outs):
                _set_dtype(u, _dtype_of(outs[u.args[1]]))


def _thread_region(gm: GraphModule, node: Node, target, operands) -> None:
    """Recurse into the region ``node`` calls, its ``target`` submodule (a
    fused ``call_module``, a ``with_scratch`` subgraph): seed its placeholders
    from ``operands``, propagate, and set the node's own dtype from the
    region's output(s)."""
    sub = subgraph_module(gm, target)
    if sub is None:
        return
    phs = [p for p in sub.graph.nodes if p.op == "placeholder"]
    propagate_logical_dtypes(sub, _seed_placeholders(operands, phs))
    outs = _outputs_of(sub)
    if len(outs) > 1:
        dts = tuple(_dtype_of(o) for o in outs)
        if any(dts):
            _set_dtype(node, dts)
    else:
        _set_dtype(node, _dtype_of(outs[0]))


def propagate_logical_dtypes(
    gm: GraphModule,
    ph_dtypes: Optional[Dict[Node, str]] = None,
) -> None:
    """Stamp each node's logical (quantized) ``meta['dtype']`` in one
    forward, program-order pass so codegen emits the quantized dtype, not
    the physical one.

    A compute op of a built nest already carries the dtype of the original
    node it was built from (``resolve_stored_dtypes``: an int GEMM's
    ``int24``, a ``quantize_mx`` ``(scale, value)`` tuple, …), whatever its
    target.  ``ph_dtypes`` seeds this graph's placeholders from the operands
    bound to them.  Then, in def-before-use order: a pass-through (copy /
    select / getitem / NOP) inherits its input's dtype -- but a buffer
    whose spec names its dtype (``SPEC_DTYPE_META``) keeps it -- and a
    region (a ``while_loop``, ``cond``, ``commit``, ``with_scratch``, fused
    ``call_module``) recurses inline.  Inputs always precede their uses, so
    a single pass settles the whole graph — no fixpoint or backward flow.

    Raises:
        ValueError: A copy writes a value of one dtype into a buffer whose
            spec names another.
    """
    for ph, d in (ph_dtypes or {}).items():
        _set_dtype(ph, d)

    for node in gm.graph.nodes:
        if node.op == "call_module":
            _thread_region(gm, node, node.target, node.args)
            continue
        if node.op != "call_function":
            continue
        t = node.target
        if t is _WHILE_LOOP:
            extra = list(node.args[3]) if len(node.args) > 3 else []
            _thread_hop(gm, node, list(node.args[2]) + extra, (node.args[1],))
        elif t is _COND:
            operands = list(node.args[3]) if len(node.args) > 3 else []
            _thread_hop(gm, node, operands, (node.args[1], node.args[2]))
        elif t is _COMMIT:
            _thread_hop(gm, node, list(node.args[1:]), (node.args[0],))
        elif t is _WITH_SCRATCH:
            _thread_region(gm, node, node.args[0].target, node.args[1:])
        elif t in COPY_OPS or t is _VOYAGER_INSERT:
            # A copy: dst (and its buffer) inherits the src's dtype, unless
            # the buffer's spec names one.
            d = _dtype_of(node.args[0])
            _copy_dtype(_buffer_of(node.args[1]), d, node)
            _copy_dtype(node.args[1], d, node)
        elif t is operator.getitem:
            sdt = _dtype_of(node.args[0])
            i = node.args[1]
            if (
                isinstance(sdt, (list, tuple))
                and isinstance(i, int)
                and i < len(sdt)
            ):
                _set_dtype(node, sdt[i])
        elif not is_compute_op(node) and t not in CAST_OPS:
            first = next((a for a in node.args if isinstance(a, Node)), None)
            _set_dtype(node, _dtype_of(first))

    # A view read before a later copy tagged its buffer (a slot picked ahead
    # of the store into it) names the buffer's bytes all the same: it takes
    # the buffer's logical dtype once the pass has settled it.
    for node in gm.graph.nodes:
        if node.op != "call_function" or _dtype_of(node) is not None:
            continue
        if node.target is _SUBVIEW or is_nop(node):
            buffer = _buffer_of(node)
            if buffer is not node:
                _set_dtype(node, _dtype_of(buffer))


# ---------------------------------------------------------------------------
# Built-graph cache
#
# A built nest is a pure function of the node's *shapes* / structure — the
# weight / scale / codebook operands are placeholders wired at the splice site,
# never baked in (``replace_node_with_graph_module`` maps placeholders ->
# ``kernel_inputs``).  So identical layers (every Llama block is the same)
# build to identical nests; caching by a structural + shape/dtype signature
# skips the dominant ``export`` cost for every repeat.
#
# The signature is the canonical-form equivalent of an fx ``SubgraphMatcher``
# match (op / target / literals / topology) plus the shape / dtype / transposed
# metadata the matcher omits but the builder needs.
# ---------------------------------------------------------------------------


def _hashable(x):
    """Recursively coerce tiling / dtype metadata to a hashable form."""
    if isinstance(x, (list, tuple)):
        return tuple(_hashable(v) for v in x)
    if isinstance(x, dict):
        return tuple(sorted((k, _hashable(v)) for k, v in x.items()))
    return x


def _node_value(n):
    """``(shape, dtype)`` of the tensor ``n`` produced — nested for a tuple
    output, ``None`` for a non-tensor value.  Reads ``.value`` (else the
    exported ``meta['val']``), stamped during shape-prop / operator fusion."""
    val = getattr(n, "value", n.meta.get("val"))
    if isinstance(val, torch.Tensor):
        return (tuple(val.shape), str(val.dtype))
    if isinstance(val, (list, tuple)):
        return tuple((tuple(v.shape), str(v.dtype)) for v in val)
    return None


def _operand_key(n):
    """An argument node's *interface*: shape + physical / logical dtype.  Its
    own layout (how it is built) belongs to where the node is keyed in its
    own right, not to each use of it as an operand."""
    return (_node_value(n), _hashable(n.meta.get("dtype")))


def _meta_key(n):
    """A node's own shape / dtype / build-affecting metadata signature: the
    operand interface plus the metadata that drives *this* node's build."""
    return (
        _operand_key(n),
        # A channels-last op, as its layout argument or target says.
        True if is_channels_last(n) else None,
    )


def _node_to_hashable(node, index_of=None):
    """Turn one FX node into a hashable signature: op, target, its own
    shape/dtype/meta, and its args/kwargs.  Each Node argument contributes its
    ``_meta_key`` (shape/dtype/meta must match) plus its position in the owning
    graph (``index_of``) to pin the wiring; literals contribute type + value
    (mirroring ``SubgraphMatcher._match_literals``)."""

    def canonicalize(a):
        if isinstance(a, Node):
            ref = index_of.get(a) if index_of is not None else None
            return ("node", ref, _operand_key(a))
        if isinstance(a, (list, tuple)):
            return ("seq", tuple(canonicalize(x) for x in a))
        return ("lit", type(a).__name__, a)

    # A placeholder / get_attr ``target`` is a per-instance *name* (unique per
    # layer), so it must not enter the key: placeholders are wildcards and
    # constants match by shape/dtype (their ``_meta_key``), as in
    # ``SubgraphMatcher``.  Only the call ops contribute their target.
    target = (
        None if node.op in ("placeholder", "get_attr") else str(node.target)
    )
    return (
        node.op,
        target,
        _meta_key(node),
        tuple(canonicalize(a) for a in node.args),
        tuple(sorted((k, canonicalize(v)) for k, v in node.kwargs.items())),
    )


def _gm_to_hashable(gm):
    """Hashable signature of a GraphModule: every node's ``_node_to_hashable``
    in topological order, with Node args referenced by index to pin the
    wiring."""
    index_of = {n: i for i, n in enumerate(gm.graph.nodes)}
    return tuple(_node_to_hashable(n, index_of) for n in gm.graph.nodes)


def _nest_output_values(sub_gm) -> list:
    """The value each of ``sub_gm``'s outputs really carries, one per output
    slot (``None`` where it carries none).

    Every builder finishes with ``ShapeProp(gm, recurse=True)``, so the nest's
    output nodes hold concrete values before the splice runs — which is the
    only place the *nest's* view of its own buffers survives, since
    ``node_copy`` does not carry the ``.value`` attribute into the parent
    graph.
    """
    out = next(
        (n for n in reversed(sub_gm.graph.nodes) if n.op == "output"), None
    )
    if out is None:
        return []
    outs = out.args[0]
    if not isinstance(outs, (tuple, list)):
        outs = [outs]
    return [
        getattr(n, "value", None) if isinstance(n, Node) else None for n in outs
    ]


def _key_digest(key) -> Optional[str]:
    """A stable short digest of a ``kernel_key``, or ``None`` when the
    key cannot be serialised deterministically.

    ``build_group`` is a per-run counter, so it cannot carry a measurement
    from one compile to another; this digest can, because the key is content
    addressed -- two nodes that build the same nest produce the same key in
    any compile.  ``repr`` is used rather than ``hash``, whose string salt
    differs per process.  A literal whose repr embeds its address would not
    be stable, so such a key gets no digest at all.
    """
    if key is None:
        return None
    text = repr(key)
    if " at 0x" in text or " object at " in text:
        return None
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def kernel_key(node):
    """A structural + shape/dtype signature for ``node``'s bufferized nest:
    two nodes with the same key build to the same nest (only the operand
    *tensors* wired at the splice site differ).  ``None`` (uncacheable) for a
    non-tensor bare output or any value that fails to hash."""
    try:
        submod = node.meta.get("submodule")
        if isinstance(submod, GraphModule):
            key = ("fused", _gm_to_hashable(submod))
        elif _node_value(node) is None:
            return None
        else:
            key = ("bare", _node_to_hashable(node))
            # A nest built for an op reading one tensor twice, such as
            # ``x * x``, has one operand, so it cannot serve ``x * y``.
            uses = []
            fx.node.map_arg((node.args, node.kwargs), uses.append)
            if len(set(uses)) < len(uses):
                key += (tuple(node.all_input_nodes.index(u) for u in uses),)
        hash(key)  # surface any unhashable literal as uncacheable
        return key
    except TypeError:
        return None


def _buffer_names(passes):
    """The name of every buffer a pass list names -- its specs', those of
    the inputs it loads into windows and its scratch keys -- by its order
    of first occurrence."""
    names = [spec.name for spec in kernel_buffers(passes)]
    names += [spec.name for spec in window_stored_outputs(passes)]
    names += [spec.name for _, spec, _ in window_loaded_inputs(passes)]
    names += [key for kernel_pass in passes for key, _ in kernel_pass.scratch]
    return {name: index for index, name in enumerate(dict.fromkeys(names))}


def _graph_key(graph, canonical):
    """A pass's graph by its structure: each node's op, its target unless
    it is a placeholder or a constant, and its arguments, a node by its
    position."""
    position = {node: index for index, node in enumerate(graph.nodes)}

    def argument(a):
        if isinstance(a, Node):
            return ("node", position[a])
        if isinstance(a, (list, tuple)):
            return tuple(argument(x) for x in a)
        if isinstance(a, dict):
            return tuple((k, argument(v)) for k, v in a.items())
        return canonical(a)

    return tuple(
        (
            node.op,
            (
                None
                if node.op in ("placeholder", "get_attr")
                else str(node.target)
            ),
            argument(node.args),
            argument(node.kwargs),
        )
        for node in graph.nodes
    )


def _contract_key(result, lag):
    """What of a kernel's contract shapes its nest, hashable: its whole
    ``TileResult`` and its store lag.

    Every field of the result enters -- the tiling, placement, cost, access
    counts, pass list and grid -- with each buffer known by its order in the
    pass list rather than its name (alike kernels of two layers name their
    inputs differently), each pass's graph by the position of its nodes,
    and each guard's operator by its name.

    Args:
        result: The kernel's ``TileResult``.
        lag: Steps the kernel's stores trail its compute
            (``kernel_store_lag``).

    Raises:
        TypeError: A field holds a value with no canonical form (a large
            tensor, an object with no fields), so the kernel is not cached.
    """
    names = _buffer_names(result.passes)

    def canonical(x):
        if isinstance(x, str):
            return ("buffer", names[x]) if x in names else x
        if x is None or isinstance(x, (bool, int, float, complex)):
            return x
        if isinstance(x, torch.dtype):
            return str(x)
        if isinstance(x, (list, tuple)):
            return tuple(canonical(v) for v in x)
        if isinstance(x, dict):
            return tuple(
                sorted(
                    ((canonical(k), canonical(v)) for k, v in x.items()),
                    key=repr,
                )
            )
        if isinstance(x, fx.Graph):
            return _graph_key(x, canonical)
        if isinstance(x, functools.partial):
            parts = (x.func, x.args, x.keywords)
            return ("partial",) + tuple(canonical(p) for p in parts)
        if callable(x) and hasattr(x, "__qualname__"):
            return ("callable", x.__module__, x.__qualname__)
        if isinstance(x, torch.Tensor):
            if x.numel() > _KEYED_TENSOR_ELEMENTS:
                raise TypeError(f"a tensor of {x.numel()} elements")
            return ("tensor", str(x.dtype), tuple(x.flatten().tolist()))
        if hasattr(x, "tolist"):  # a numpy scalar or array
            return canonical(x.tolist())
        if dataclasses.is_dataclass(x):
            fields = dataclasses.fields(x)
            return (type(x).__name__,) + tuple(
                canonical(getattr(x, f.name)) for f in fields
            )
        raise TypeError(f"no canonical form for {type(x).__name__}")

    return canonical(result), lag


def _cache_key(key, node, config):
    """The build-cache key of kernel ``node``, whose structure is ``key``
    (``kernel_key``): two kernels share one built nest only when their
    structures and their whole contracts (``_contract_key``) agree.
    ``None`` when the contract has no canonical form."""
    result = node.meta.get("tile_result")
    if result is None:
        return key, None
    lag = kernel_store_lag(config, read_kernel(node).ops)
    try:
        contract = _contract_key(result, lag)
        hash(contract)
    except TypeError:
        return None
    return key, contract


def _stamp_unbuilt_keys(model: GraphModule) -> None:
    """Give a ``build_key`` to the nodes bufferization never built.

    A DMA-only node is spliced from no nest, so the splice loop never stamps
    it and reporting can group it only by byte counts, which collide between
    unrelated operations.  ``kernel_key`` signs it structurally instead;
    it raises on some non-build-candidates, and those simply get no key.
    """
    for node in model.graph.nodes:
        if node.op == "placeholder" or node.meta.get("build_key") is not None:
            continue
        try:
            key = kernel_key(node)
        except (AttributeError, TypeError, ValueError):
            key = None
        node.meta["build_key"] = _key_digest(key)


def _producer_names(node):
    """The outlier-producer names a nest built at ``node`` bakes into its
    base-table tags: the node's own name (its produced table) and each
    operand's ``PRODUCER_META`` (a consumed table), read through the nop
    views a CSR may arrive behind (see ``_retarget_csr_views``)."""
    names = [node.name]
    for operand in node.all_input_nodes:
        src = operand
        while is_nop(src) and src.all_input_nodes:
            src = src.all_input_nodes[0]
        names.append(src.meta.get(PRODUCER_META))
    return names


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------

_FUSED_SUFFIX = "_fused"


def _keeps_scope(gm: GraphModule) -> set:
    """The nodes of ``gm`` a layer name is worth spending on: the compute ops,
    and the DRAM buffers a whole loop is replayed against.  A tile a compute op
    reads is not one — it is a ``subview`` of a slot, and it says which slot it
    reads, so the layer it belongs to is already there to follow.
    """
    keep = set()
    for n in gm.graph.nodes:
        if is_compute_node(n):
            keep.add(n)
        elif n.target is _VOYAGER_ALLOC and n.meta.get("space") == "DRAM":
            keep.add(n)
    return keep


def rename_nest_nodes(model: GraphModule) -> None:
    """Rename each nest's nodes so a name means one thing model-wide.

    Every loop body / cond branch / fused submodule is its own FX namespace, so
    the nests all reuse the same local names (``select_5``, ``arg2_1``) —
    ambiguous in ``model.txt``, and fatal for the tensor dump, where the file is
    named after the node.

    The ops and the tensors that become files (``_keeps_scope``) are named after
    the op bufferization erased (``meta['scope']``, stamped at the splice): the
    anchor takes it bare, ``_fused`` when fused with its tail as in the legacy
    path, the rest take ``<scope>_<local>``.  The machinery around them (DMA,
    semaphores, index arithmetic) carries no layer identity worth the length, so
    it is just renumbered model-wide: ``select_137``, ``async_load_402``.
    """
    used = {n.name for n in model.graph.nodes}
    next_suffix = {}

    def rename(node: Node, candidate: str) -> None:
        """Name ``node`` ``candidate`` or its next free numbered variant.

        Variants are counted model-wide per candidate.  The name chosen is
        unused model-wide, not a builtin, and free in the node's own graph
        namespace (which keeps erased nodes' names), so FX assigns it
        unchanged.
        """
        taken = node.graph._graph_namespace._used_names
        name = candidate
        if (
            name in used
            or name in _illegal_names
            or (name != node.name and name in taken)
        ):
            i = next_suffix.get(candidate, 1)
            while (name := f"{candidate}_{i}") in used or name in taken:
                i += 1
            next_suffix[candidate] = i + 1
        node._rename(name)
        used.add(name)

    def rename_node(
        gm: GraphModule, n: Node, scope: str, anchor_target, keep: set, bound
    ) -> None:
        """Name ``n``, then recurse into whatever region it opens."""
        sub = subgraph_module(gm, n.target) if n.op == "call_module" else None

        if sub is not None:
            fuses_anchor = any(
                x.target is anchor_target for x in sub.graph.nodes
            )
            candidate = (
                scope + _FUSED_SUFFIX if fuses_anchor else f"{scope}_{n.name}"
            )
        elif (source := bound.get(n)) is not None:
            n._rename(source.name)
            return
        elif n.target is anchor_target:
            candidate = scope
        elif n in keep:
            candidate = f"{scope}_{n.name}"
        else:
            # Drop FX's per-graph counter (``select_11`` -> ``select``) so the
            # model-wide numbering can start it afresh.
            candidate = re.sub(r"_\d+$", "", n.name)
        rename(n, candidate)

        if sub is not None:
            rename_graph(sub, scope, None, bound_operands(n, sub), keep=set())
        elif n.op == "call_function" and n.target is _WHILE_LOOP:
            if (body := subgraph_module(gm, n.args[1].target)) is not None:
                rename_graph(body, scope, anchor_target)
        elif n.op == "call_function" and n.target is _COND:
            for branch in (n.args[1], n.args[2]):
                if (br := subgraph_module(gm, branch.target)) is not None:
                    rename_graph(br, scope, anchor_target)
        elif n.op == "call_function" and n.target is _COMMIT:
            if (body := subgraph_module(gm, n.args[0].target)) is not None:
                rename_graph(body, scope, anchor_target)
        elif n.op == "call_function" and n.target is _WITH_SCRATCH:
            if (body := subgraph_module(gm, n.args[0].target)) is not None:
                # Its placeholders are the operands, as a fused group's are.
                phs = [p for p in body.graph.nodes if p.op == "placeholder"]
                bound = dict(zip(phs, n.args[1:]))
                rename_graph(body, scope, anchor_target, bound)

    def rename_graph(
        gm: GraphModule,
        scope: str,
        anchor_target,
        bound={},
        keep: Optional[set] = None,
    ) -> None:
        if keep is None:
            keep = _keeps_scope(gm)
        for n in list(gm.graph.nodes):
            if n.op == "output":
                continue
            if n.op == "get_attr" and subgraph_module(gm, n.target) is not None:
                continue  # a loop body / cond branch handle: never emitted
            rename_node(gm, n, scope, anchor_target, keep, bound)

    keep = _keeps_scope(model)
    for node in list(model.graph.nodes):
        if (scope := node.meta.get("scope")) is None:
            continue  # not from a nest: its name is already unique
        name, anchor_target = scope
        if name.endswith(_FUSED_SUFFIX):
            name = name[: -len(_FUSED_SUFFIX)]
        rename_node(model, node, name, anchor_target, keep, {})

    model.recompile()


# ---------------------------------------------------------------------------
# Main pass
# ---------------------------------------------------------------------------


def _sites(model: GraphModule):
    """Every node the bufferizer visits, as ``(graph module, node, scope)``:
    the top-level nodes, scoped by their own name, and, for a ``cond``
    among them, both branches' nodes ahead of it, scoped under the cond's
    scope (its own name when it has none, as a model's own ``cond``) so a
    nest in a branch never shares a name with one outside.  A
    split KV cache's fold quantizes the completing chunk in its ``true``
    branch, so the nests for that live in the branch and take its
    placeholders -- the cache buffers -- as their operands."""
    for node in list(model.graph.nodes):
        if node.op == "call_function" and node.target is _COND:
            prefix = node.meta.get("scope", (node.name,))[0]
            for handle in node.args[1:3]:
                branch = getattr(model, handle.target)
                for inner in list(branch.graph.nodes):
                    yield branch, inner, f"{prefix}_{inner.name}"
        yield model, node, node.name


def merge_base_tables(model) -> None:
    """Collapse each producer's DRAM base-table allocs into one buffer.

    A producer writes every block's position in its packed CSR stream into a
    table its consumers read from DRAM; neither can see the other's graph, so
    each nest allocates the table itself and tags it with the producer's name
    (``tag_base_table``). Once every nest is spliced, the group is one
    buffer: keep the first alloc, repoint the rest at it and erase them.
    """
    groups = {}
    for node in model.graph.nodes:
        tag = node.meta.get(BASE_TABLE_TAG)
        if tag is not None:
            groups.setdefault(tag, []).append(node)

    for tag, allocs in groups.items():
        keep, rest = allocs[0], allocs[1:]
        for other in rest:
            if list(other.args[0]) != list(keep.args[0]):
                raise ValueError(
                    f"base table '{tag}': allocs disagree on shape "
                    f"({list(keep.args[0])} vs {list(other.args[0])})"
                )
            other.replace_all_uses_with(keep)
            model.graph.erase_node(other)
        if rest:
            logger.debug(
                "[bufferize] merged %d base-table allocs for %s",
                len(allocs),
                tag,
            )


def bufferize_graph(
    model: GraphModule, config, check: Optional[NumericsCheck] = None
) -> GraphModule:
    """Rewrite tiled GEMM / pointwise nodes into bufferized while_loop nests.

    Assumes shapes are already populated (``node.value``); each node is built
    by the first of the backend's builder rules (``Backend.builders``) that
    matches it, from its (and its inputs') shapes/dtypes, and spliced in
    place.  An op no unit computes (``OpUnit.cpu_reason``) is left whole,
    a CPU op.  Returns the same (mutated) model.

    Args:
        model: The FX GraphModule to rewrite in place.
        config: The ``AcceleratorConfig`` the model is compiled for: its
          backend's builders, and each kernel's store lag
          (``kernel_store_lag``).
        check: The numerics check, which has run the unbufferized
          ``model`` on real inputs: each kernel's nest, a ``cond``
          branch's too, is run on its values as it is built and its
          results graded (``NumericsCheck.kernel``).  None builds without
          running.
    """
    graph = model.graph
    # The rules that pick each compute node's builder, tried in order; a
    # node none matches raises.
    backend = config.backend()
    builders = backend.builders
    ctx = BuildContext(
        config=config,
        unit_of=backend.unit_of,
        decompositions=backend.decompositions,
    )
    build_cache = {}
    group_ids = itertools.count()

    modules = {model}
    for gm, node, scope in _sites(model):
        modules.add(gm)
        graph = gm.graph
        if node.op not in ("call_module", "call_function"):
            continue

        # A shape-preserving nop is a pure pass-through — rewire its users to
        # its input; a contiguous clone stays, a no-op still, so a view after
        # it runs in FX on a strided value.
        if (
            is_nop(node)
            and not is_aliasing_op(node)
            and node.target is not _ATEN_CLONE
        ):
            inp = node.all_input_nodes[0]
            node.replace_all_uses_with(inp)
            graph.erase_node(node)
            continue

        # A data move the target runs as a kernel of its own
        # (``Backend.is_kernel_move``) is built like a compute kernel.
        if not (is_kernel_node(node) or backend.is_kernel_move(node)):
            continue
        # An op no unit computes stays whole: the CPU runs it.  A kernel the
        # fusion placed on a unit (its ``tile_result``) is built as placed:
        # a producer spliced before it has replaced its operands by buffers
        # that no longer carry the dtypes the placement was judged on.
        if (
            "tile_result" not in node.meta
            and backend.unit_of(node).cpu_reason is not None
        ):
            continue

        anchor = get_anchor_node(node)

        key = kernel_key(node)
        cache_key = None if key is None else _cache_key(key, node, config)
        cached = build_cache.get(cache_key) if cache_key is not None else None
        logger.debug(
            "[bufferize] %s anchor=%s %s",
            node.name,
            anchor.target,
            "HIT" if cached is not None else "MISS",
        )
        if cached is not None:
            sub_gm, n_out, group, tag_sources = cached
        else:
            rule = next((r for r in builders if r.matches(node, anchor)), None)
            if rule is None:
                raise NotImplementedError(
                    f"bufferization: no builder for {node.op} '{node.name}' "
                    f"({node.target})"
                )
            with tallied("build", node.name):
                sub_gm = rule.build(node, ctx)
            val = node.value
            n_out = len(val) if isinstance(val, (list, tuple)) else 1

            # A nest built afresh starts an equivalence group; an uncacheable
            # key never reaches the cache, so its group stays a singleton.
            group = next(group_ids)
            tag_sources = _producer_names(node)
            if cache_key is not None:
                build_cache[cache_key] = (sub_gm, n_out, group, tag_sources)

        if check is not None:
            producers = dict(zip(tag_sources, _producer_names(node)))
            with tallied("debug: kernel check", node.name):
                check.kernel(node, sub_gm, producers)

        # Stamp logical (quantized) dtypes on the nest
        ph_seed = {
            ph: inp.meta.get("dtype")
            for ph, inp in placeholder_operands(sub_gm, node).items()
        }
        propagate_logical_dtypes(sub_gm, ph_seed)

        value_remap = {}
        with oracle_disabled():
            results = replace_node_with_graph_module(
                gm, node, sub_gm, propagate=False, value_remap=value_remap
            )
        logger.debug("[bufferize] %s spliced (n_out=%d)", node.name, n_out)

        # Scope the nest by the name of the op it replaces, and record which
        # build it came from — the scope says which layer a node belongs to,
        # the group says which other layers were built the same way.
        # ``node_copy`` carries the cached build's base-table tags; retag
        # them to this splice's own producers so ``merge_base_tables``
        # groups every nest with its own layer's tables.
        retag = {
            old: new
            for old, new in zip(tag_sources, _producer_names(node))
            if old is not None and new is not None and old != new
        }
        digest = _key_digest(key)
        for src, new in value_remap.items():
            if src.op != "placeholder" and isinstance(new, Node):
                new.meta["scope"] = (scope, anchor.target)
                new.meta["build_group"] = group
                # The group says which layers of THIS compile were built
                # alike; the key says the same across compiles, which is what
                # carries an RTL measurement from a two-layer compile to the
                # full model.
                new.meta["build_key"] = digest
                tag = new.meta.get(BASE_TABLE_TAG)
                if tag in retag:
                    new.meta[BASE_TABLE_TAG] = retag[tag]
                # ``node_copy`` carries meta but not the propagated example
                # value; top-level consumers (the reporting interpreter's
                # scalar evaluation) read it off the spliced node.
                if hasattr(src, "value"):
                    set_node_value(new, src.value)

        out_vals = node.value if n_out > 1 else [node.value]
        out_shapes = node.shape if n_out > 1 else [node.shape]
        # An outlier producer's results carry its name, which its sparse
        # consumers tag the DRAM base table they share with it by.
        if csr_quantize_node(node) is not None:
            for r in results:
                r.meta[PRODUCER_META] = node.name

        for r, nest, v, s in zip(
            results, _nest_output_values(sub_gm), out_vals, out_shapes
        ):
            if nest is not None and tuple(nest.shape) != tuple(s or ()):
                r.value, r.shape = nest, nest.shape
            else:
                r.value, r.shape = v, s

        if check is not None:
            check.kernel_results(node, results)

        if n_out == 1:
            if "dtype" in node.meta:
                results[0].meta["dtype"] = node.meta["dtype"]
        else:
            dtypes = node.meta.get("dtype")
            for user in list(node.users):
                if user.target is not operator.getitem:
                    raise ValueError(
                        f"multi-output fused node {node} has non-getitem "
                        f"user {user}"
                    )
                idx = user.args[1]
                res = results[idx]
                if (
                    isinstance(dtypes, (list, tuple))
                    and dtypes[idx] is not None
                ):
                    res.meta["dtype"] = dtypes[idx]
                graph.erase_node(user)
        graph.erase_node(node)

    _store_cond_results_in_parent(model)
    merge_base_tables(model)
    for gm in modules:
        gm.graph.lint()
    # The passes below only edit graphs; rename_nest_nodes recompiles the
    # whole module tree once at the end.
    lower_views(model, backend.pitched_stores)
    _dedup_regions(model)
    annotate_tensor_spaces(model, backend)
    rename_nest_nodes(model)
    _stamp_unbuilt_keys(model)
    return model


def _store_cond_results_in_parent(model: GraphModule) -> None:
    """Give each tensor result of a top-level ``cond`` one DRAM buffer in
    the parent.

    No node outside a branch names a buffer the branch allocated.  The
    buffer moves out: one ``voyager.alloc`` ahead of the ``cond``, handed
    to both branches as an operand, and the result's readers read it.  A
    branch that allocates its result writes the operand in place of its
    own buffer; one whose result the host makes (a ``torch.zeros``)
    host-copies it into the operand, ``insert(clone(result), operand)``.
    A result a branch returns as an operand it wrote in place (a split
    cache's fold) is left to ``lower_views``, which makes it name the
    parent's buffer.
    """
    graph = model.graph
    for cond in list(graph.nodes):
        if cond.op != "call_function" or cond.target is not _COND:
            continue
        branches = [getattr(model, h.target) for h in cond.args[1:3]]
        handles = [u for u in cond.users if u.target is operator.getitem]
        for handle in handles:
            index = handle.args[1]
            results = [_outputs_of(branch)[index] for branch in branches]
            if not produces_tensor(handle) or any(
                result_chain(result)[-1].op == "placeholder"
                for result in results
            ):
                continue
            allocs = [r for r in results if r.target is _VOYAGER_ALLOC]
            with graph.inserting_before(cond):
                if allocs:
                    buffer = graph.node_copy(allocs[0])
                    buffer.meta = dict(allocs[0].meta)
                    value = allocs[0].value
                else:
                    value = results[0].value
                    buffer = graph.call_function(
                        _VOYAGER_ALLOC, (list(value.shape), value.dtype)
                    )
                    buffer.meta["dtype"] = results[0].meta.get("dtype")
            set_node_value(buffer, value)
            for branch, result in zip(branches, results):
                _write_branch_result(branch, result, buffer)
            cond.update_arg(3, (*cond.args[3], buffer))
            handle.replace_all_uses_with(buffer)
            graph.erase_node(handle)


def _write_branch_result(
    branch: GraphModule, result: Node, buffer: Node
) -> None:
    """Make ``branch`` write its ``result`` into the parent's ``buffer``,
    which it takes as a new last operand: an allocated result becomes that
    operand; any other is host-copied into it, and the branch returns the
    operand in its place."""
    branch_graph = branch.graph
    last = [n for n in branch_graph.nodes if n.op == "placeholder"]
    point = (
        branch_graph.inserting_after(last[-1])
        if last
        else branch_graph.inserting_before(next(iter(branch_graph.nodes)))
    )
    allocated = result.target is _VOYAGER_ALLOC
    with point:
        operand = branch_graph.placeholder(f"{result.name}_result")
    operand.meta = dict((result if allocated else buffer).meta)
    set_node_value(operand, (result if allocated else buffer).value)
    if allocated:
        result.replace_all_uses_with(operand)
        branch_graph.erase_node(result)
        return
    output = branch_graph.output_node()
    with branch_graph.inserting_before(output):
        clone = branch_graph.call_function(_ATEN_CLONE, (result,))
        branch_graph.call_function(_VOYAGER_INSERT, (clone, operand))
    set_node_value(clone, result.value)
    clone.meta["dtype"] = result.meta.get("dtype")
    output.replace_input_with(result, operand)


# Never CSE these: an ``alloc`` is a *distinct* allocation even when
# byte-identical (a separate buffer / counter), and the side-effecting ops /
# HOP regions carry effects a merge would drop.
_DEDUP_SKIP = frozenset(
    {
        _VOYAGER_ALLOC,
        _VOYAGER_ZEROS,
        _VOYAGER_INSERT,
        *COPY_OPS,
        torch.ops.voyager.async_wait.default,
        _WHILE_LOOP,
        _COND,
        _COMMIT,
        _WITH_SCRATCH,
    }
)


def _buffer_root(node: Node) -> Node:
    """The buffer whose bytes ``node`` ultimately names, through any chain of
    views (see ``viewed_buffer``); ``node`` itself when it owns its bytes.
    Stops at the last Node — a view of a carried *literal* (a loop counter's
    initial value) roots at the view."""
    while True:
        buffer = viewed_buffer(node)
        if not isinstance(buffer, Node):
            return node
        node = buffer


def _dedup_regions(gm: GraphModule) -> None:
    """CSE identical *pure* nodes in ``gm`` and every nested region (while_loop
    / cond / commit / with_scratch bodies, fused submodules), skipping
    ``_DEDUP_SKIP``.  A D==0 prefetch loads into the same slot the read
    consumes, so the fetch and read ``subview``s (slot + semaphore) are
    identical -- this folds them, and any other repeated index math, to one
    node per region.

    Merging is valid only within a write-free interval of the bytes read: a
    non-view node (a scalar read, a ``clone``, arithmetic on a tile)
    registers under each tensor operand's root buffer, and a write to that
    buffer — ``insert`` / a copy, or a region taking it as an
    operand — evicts those entries.  Views and loop-counter arithmetic read
    no bytes and merge across writes.  Two nodes each stored by an ``insert``
    never merge: a value has one destination, so each store keeps its own op.
    """
    seen, merged = {}, set()
    # root buffer -> keys in ``seen`` whose value came from its bytes
    readers = {}

    def evict(buffer):
        for key in readers.pop(buffer, ()):
            seen.pop(key, None)

    def stored(node):
        return any(
            user.target is _VOYAGER_INSERT and user.args[0] is node
            for user in node.users
        )

    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target in (
            _VOYAGER_INSERT,
            *COPY_OPS,
        ):
            evict(_buffer_root(node.args[1]))
        elif node.op == "call_function" and node.target is _VOYAGER_ZEROS:
            evict(_buffer_root(node.args[0]))
        elif node.op == "call_module" or (
            node.op == "call_function"
            and node.target in (_WHILE_LOOP, _COND, _COMMIT, _WITH_SCRATCH)
        ):
            for arg in node.all_input_nodes:
                root = _buffer_root(arg)
                if produces_tensor(root):
                    evict(root)
        if node.op != "call_function" or node.target in _DEDUP_SKIP:
            continue
        # The logical dtype is part of what a node is: a window naming a
        # tile's fp8 codes is not the same reference as an unlabelled pick
        # of the slot it lies in.
        key = (
            node.target,
            tuple(node.args),
            frozenset(node.kwargs.items()),
            str(node.meta.get("dtype")),
        )
        # A scalar recomputed inside a layer, so that layer run alone has it
        # (``view_lowering._scalar_copy``), merges only within that layer.
        if node.meta.get("layer_local"):
            key += (node.meta.get("scope"),)
        orig = seen.get(key)
        if orig is None:
            seen[key] = node
            if viewed_buffer(node) is None:
                for arg in node.all_input_nodes:
                    root = _buffer_root(arg)
                    if produces_tensor(root):
                        readers.setdefault(root, set()).add(key)
            continue
        if stored(orig) and stored(node):
            continue
        node.replace_all_uses_with(orig)
        gm.graph.erase_node(node)
        merged.add(orig)
    gm.graph.lint()
    for node in list(gm.graph.nodes):
        if node.op in ("get_attr", "call_module"):
            sub = subgraph_module(gm, node.target)
            if sub is not None:
                _dedup_regions(sub)
