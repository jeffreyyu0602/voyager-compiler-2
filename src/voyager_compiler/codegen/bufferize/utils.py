"""
Helpers every bufferization builder shares, the shared ones and a backend's.

``BuildContext`` (the settings a builder reads), ``effect_cond`` (a guarded
side effect), ``collect_codebook_nodes`` (the codebooks a graph threads
through its loops), the export of a builder's nest (the lenient verifier
and the cleanup of the exported graph), outlining a kernel's datapath ops
into fused ops (``outline_dps_ops``), and tagging each ``while_loop`` with
its per-dimension tile-grid extents (consumed by the loop-aware code
generator).  Tile DMA goes through ``voyager.async_load`` / ``async_store``
and in-kernel writes through ``voyager.insert``.
"""

import contextlib
import operator
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import torch
import torch._export.verifier as _verifier
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.node_info import (
    CAST_OPS,
    is_scalar_work,
    is_nop,
    quant_param_arg_nodes,
    subgraph_module,
)
from voyager_compiler.codegen.subgraph import (
    KERNEL_INPUT,
    create_and_insert_subgraph,
)
from voyager_compiler.codegen.tiling import OpUnit
from voyager_compiler.codegen.transform.core_aten import lower_to_core_aten

voyager = torch.ops.voyager
_WHILE_LOOP = torch.ops.higher_order.while_loop
_COND = torch.ops.higher_order.cond
_COMMIT = torch.ops.higher_order.commit
_WITH_SCRATCH = torch.ops.higher_order.with_scratch


@dataclass(frozen=True)
class BuildContext:
    """The settings every builder may read; one per ``bufferize_graph``.

    Attributes:
        config: The ``AcceleratorConfig`` the model is compiled for.
        unit_of: Which unit runs an op (``Backend.unit_of``), by which a
            builder finds the dispatches of the nest it builds
            (``dispatch_nodes``).
        decompositions: How the target's units compute an op they lack
            (``Backend.decompositions``), by which a builder writing ops
            of its own rewrites them (``decompose_unsupported_ops``).
    """

    config: object
    unit_of: Callable[[Node], OpUnit]
    decompositions: Mapping[object, Callable]


def effect_cond(
    pred: torch.Tensor | torch.SymBool | bool,
    action: Callable[[], None],
    otherwise: Optional[Callable[[], None]] = None,
) -> None:
    """Run the side-effecting ``action()`` when ``pred`` holds, else
    ``otherwise()`` (nothing by default) — a ``torch.cond`` whose two
    branches return the *same* constant.

    Returning different ints from the branches (the ``do`` returns 1 / ``skip``
    returns 0 idiom) makes ``torch.cond`` mint an unbacked symint for the
    discarded result; inside a ``()``-returning ``voyager.commit`` that dangling
    symbol trips export's ``PendingUnbackedSymbolNotFound``.  Matched constants
    mint none.  The branches' own returns are ignored; ``has_side_effect(cond)``
    keeps the guard.
    """

    def true_branch():
        action()
        return 0

    def false_branch():
        if otherwise is not None:
            otherwise()
        return 0

    torch.cond(pred, true_branch, false_branch)


def collect_codebook_nodes(gm: GraphModule) -> set:
    """Every codebook / qmap node in ``gm`` — recursing into ``while_loop``
    bodies, ``cond`` branches, and fused ``call_module`` submodules.

    Codebook-ness flows bottom-up: an op flags its codebook args
    (``quant_param_arg_nodes``) and an operand bound to a codebook sub-graph
    placeholder is itself a codebook — so a top-level ``code`` / ``qmap``
    get_attr threaded through the loops is caught.
    """
    codebooks = set()

    def _thread(operands, sub):
        if sub is None:
            return
        sub_phs = [p for p in sub.graph.nodes if p.op == "placeholder"]
        sub_cb = collect_codebook_nodes(sub)
        codebooks.update(sub_cb)
        # A sub placeholder can only be a codebook at sub's own level, so
        # membership in the whole sub set is membership among its placeholders.
        for operand, ph in zip(operands, sub_phs):
            if isinstance(operand, Node) and ph in sub_cb:
                codebooks.add(operand)

    for n in gm.graph.nodes:
        if n.op == "call_function":
            codebooks.update(quant_param_arg_nodes(n))
            if n.target is _WHILE_LOOP:
                operands = list(n.args[2])
                if len(n.args) > 3:
                    operands += list(n.args[3])
                _thread(operands, subgraph_module(gm, n.args[1].target))
            elif n.target is _COND:
                # Both cond branches share the operand list (args[3]); thread
                # codebook-ness into each, exactly like a while_loop body — a
                # tail op (e.g. quantize_mx) inside a finalize cond consumes its
                # codebook through a branch placeholder.
                operands = list(n.args[3]) if len(n.args) > 3 else []
                _thread(operands, subgraph_module(gm, n.args[1].target))
                _thread(operands, subgraph_module(gm, n.args[2].target))
            elif n.target in (_COMMIT, _WITH_SCRATCH):
                _thread(list(n.args[1:]), subgraph_module(gm, n.args[0].target))
        elif n.op == "call_module":
            _thread(list(n.args), subgraph_module(gm, n.target))

    return codebooks


@contextlib.contextmanager
def _lenient_verifier():
    """
    Tolerate a missing ``val`` on *unused* subgraph placeholders during export.

    A ``while_loop`` cond subgraph receives every operand as an additional-input
    even when it only reads the loop counter; torch.export does not populate a
    ``val`` for the operands the cond never touches, which the export verifier
    rejects.  Those placeholders are never executed, so it is safe to skip the
    check for them (genuine missing-val errors on used nodes still raise).
    """
    orig = _verifier._check_val

    def _check(node):
        try:
            orig(node)
        except Exception:
            if node.op == "placeholder" and not node.users:
                return
            raise

    _verifier._check_val = _check
    try:
        yield
    finally:
        _verifier._check_val = orig


def _is_writeout_wrapper(n: Node) -> bool:
    """A ``clone`` / multi-output ``getitem`` that only feeds output stores --
    the boundary between an op's compute and the slot write.  It is peeled off
    a store's source and left outside the outlined module."""
    return (
        n.op == "call_function"
        and n.target in (torch.ops.aten.clone.default, operator.getitem)
        and bool(n.users)
        and all(u.target is voyager.insert.default for u in n.users)
    )


def _on_datapath(n: Node) -> bool:
    """A node the fused kernel computes over -- compute, cast, or relayout.

    A kernel reads tiles from SRAM and ends each result in a ``voyager.insert``,
    so the buffer primitives are the boundary: everything outside the two
    compute namespaces stops the walk (``voyager.*``, the HOPs, ``getitem``,
    loop-counter arithmetic), as does everything that is not a
    ``call_function`` (placeholders, ``get_attr``).  A cast (``CAST_OPS``)
    is on it.  Target-based, not value-based -- the freshly exported body
    carries no shapes yet.

    ``_local_scalar_dense`` is the datapath -> control-processor boundary and
    stops the walk with them.  What it reads out of a buffer is an index, a
    count or a running offset, and everything computed from it is control logic
    the emitter tags ``op: "cpu"`` -- not work the array does.  Excluding it
    keeps a counter's arithmetic out of the outlined op whether the counter
    is a Python int (whose ``operator.*`` ops are already outside both
    namespaces) or a 0-D tensor (whose ``aten`` ops would otherwise be walked
    straight through).  A scalar compute op (``is_scalar_work``) is the
    CPU's own, each op by itself.
    """
    if n.op != "call_function" or is_scalar_work(n):
        return False
    if n.target is torch.ops.aten._local_scalar_dense.default:
        return False
    if n.target in CAST_OPS:
        return True
    return getattr(n.target, "namespace", None) in ("aten", "quantized_ops")


def _dps_op_nodes(seed: Node) -> set:
    """The nodes forming one destination-passing op: ``seed`` (the node whose
    result is ``insert``ed) plus its datapath ancestors, up to the load
    boundary.

    Grown *upward only*: an op owns exactly the compute its stored tile
    depends on.  The tile loads (placeholders, ``subview``s) end each branch,
    and another op's store, which this one reads back through a buffer rather
    than an SSA edge, is never crossed -- so the ops a reduction splits across
    bodies come out disjoint without the walk knowing they exist.
    """
    nodes, stack = set(), [seed]
    while stack:
        n = stack.pop()
        if n in nodes or not _on_datapath(n):
            continue
        nodes.add(n)
        stack.extend(n.all_input_nodes)
    return nodes


def outline_dps_ops(gm: GraphModule) -> None:
    """Outline each cluster of compute ending at a store into its own nested
    ``call_module`` -- one destination-passing op apiece -- recursing through
    the loop / cond / commit bodies.

    A bufferized kernel is a set of such ops -- a GEMM tile, a fused tail, a
    reduction's per-round accumulate -- each ending in one ``voyager.insert``.
    The store is the anchor: seed from every ``insert`` and grow the datapath
    above it (:func:`_dps_op_nodes`).  Nothing here decides whether an op is a
    GEMM, a tail, or an accumulate, nor whether the reduction is single-tile,
    software-pipelined, or async-flattened -- the buffer stores that separate
    those cases are exactly the op boundaries, so one rule spans them all.
    """
    for node in list(gm.graph.nodes):
        if node.op == "get_attr":
            sub = getattr(gm, str(node.target), None)
            if isinstance(sub, GraphModule):
                outline_dps_ops(sub)

    # An op's result leaves the body one of two ways: an in-kernel ``insert``
    # (a tile store) or the body's ``output`` -- a cond branch / loop body
    # whose returned value the parent stores.  Seed from both: a reduction's
    # ``accumulate`` branch only *returns* ``gemm + scratch`` with no insert
    # of its own, yet its ``gemm``->``add`` must still fuse into one op.  A
    # returned buffer (a carried alloc, a sub-loop getitem) is not on the
    # datapath and is skipped.  A multi-output node (quantize_mx) is stored
    # by several inserts, or returned by a with_scratch region through its
    # getitems, that all peel to the same seed, so it stays a single
    # outlined op, its getitem users left outside.
    seeds = []

    def _add_seed(src):
        # A result of a multi-output op may reach its store through views
        # that only read it (a planner writes the result through them): the
        # op is still the seed, its getitem and the views left outside.
        result = src
        while is_nop(result) and len(result.users) == 1:
            result = result.args[0]
        if (
            result is not src
            and result.target is operator.getitem
            and len(result.users) == 1
        ):
            src = result.args[0]
        while _is_writeout_wrapper(src):
            src = src.args[0]
        if _on_datapath(src) and src not in seeds:
            seeds.append(src)

    for n in gm.graph.nodes:
        if n.target is voyager.insert.default:
            _add_seed(n.args[0])
        elif n.op == "output":
            for o in n.all_input_nodes:
                _add_seed(o.args[0] if o.target is operator.getitem else o)

    consumed = set()
    for seed in seeds:
        if seed in consumed:
            continue
        nodes = _dps_op_nodes(seed)
        # A view / same-dtype cast is no work -- the code generator drops it --
        # so an op with a single real node stores through its own insert and
        # needs no wrapping.  Skip an op overlapping one already outlined (a
        # shared operand's compute), which would double-extract it.
        real = [n for n in nodes if not is_nop(n)]
        if len(real) < 2 or nodes & consumed:
            continue
        create_and_insert_subgraph(list(nodes), gm)
        consumed |= nodes

    gm.graph.lint()
    gm.recompile()


# torch's symbolic scalar functions (``_is_operator_or_sym_call``).
_SYM_OPS = (
    torch.sym_float,
    torch.sym_int,
    torch.sym_ite,
    torch.sym_max,
    torch.sym_min,
    torch.sym_not,
)


def _is_operator_or_sym_call(node: Node) -> bool:
    """Is ``node`` a call of a Python ``operator`` function (``add``,
    ``mod``, ``lt``, ``getitem``) or of a torch ``sym_*`` one?  Each is a
    pure scalar op the emitter writes as a cpu prim."""
    if node.op != "call_function":
        return False
    return (
        getattr(node.target, "__module__", None) == "_operator"
        or node.target in _SYM_OPS
    )


def erase_unread_scalar_ops(gm: GraphModule) -> list:
    """Erase every ``operator`` or ``sym_*`` call nothing reads
    (``_is_operator_or_sym_call``), in ``gm`` and every loop and cond body
    it holds: the control processor would compute each for nothing.  A
    graph is swept from its end, so an op read only by erased ones goes
    too.

    Returns:
        The graph modules it erased nodes from, to be recompiled.
    """
    changed = []
    for module in gm.modules():
        if not isinstance(module, GraphModule):
            continue
        unread = False
        for node in reversed(list(module.graph.nodes)):
            if _is_operator_or_sym_call(node) and not node.users:
                module.graph.erase_node(node)
                unread = True
        if unread:
            changed.append(module)
    return changed


def _strip_assert_scalars(gm: torch.fx.GraphModule) -> None:
    """Drop export's deferred ``aten._assert_scalar`` range-checks, in
    ``gm`` and every ``while_loop`` / ``cond`` body it holds, and then every
    scalar op left unread (``erase_unread_scalar_ops``).

    A guarded ``torch.cond`` (the async-DMA wait guards) returns an ``int``
    (1 / 0) to stay alive; export materializes that as an unbacked symint and
    emits ``u >= 0`` / ``u <= 1`` deferred assertions on it.  They are provably
    true no-ops and only clutter codegen.  The cond itself stays (it carries the
    wait's side effect); only its dead int-output scaffolding is removed.
    """
    assert_op = torch.ops.aten._assert_scalar.default
    for module in gm.modules():
        if not isinstance(module, GraphModule):
            continue
        for node in module.graph.find_nodes(
            op="call_function", target=assert_op
        ):
            module.graph.erase_node(node)
    erase_unread_scalar_ops(gm)
    for module in gm.modules():
        if isinstance(module, GraphModule):
            module.graph.lint()
            module.recompile()


def _unpack_scratch_results(gm: torch.fx.GraphModule) -> None:
    """Make each ``with_scratch`` returning one value return it bare rather
    than as the one-element tuple export traces, recursing into every
    subgraph, so the op it wraps is stored straight from the region with no
    ``getitem`` between.  A region body several ``with_scratch`` share is
    unpacked once."""
    for n in list(gm.graph.nodes):
        if n.op == "get_attr":
            sub = getattr(gm, str(n.target), None)
            if isinstance(sub, torch.fx.GraphModule):
                _unpack_scratch_results(sub)
        if n.target is not _WITH_SCRATCH or len(n.meta["val"]) != 1:
            continue
        sub = getattr(gm, str(n.args[0].target))
        output = next(x for x in sub.graph.nodes if x.op == "output")
        if isinstance(output.args[0], (tuple, list)):
            output.args = (output.args[0][0],)
            sub.recompile()
        n.meta["val"] = n.meta["val"][0]
        for user in list(n.users):
            user.replace_all_uses_with(n)
            gm.graph.erase_node(user)
    gm.recompile()


def _finalize_exported_gm(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Erase the unused placeholders of an exported nest, once each is
    stamped with the position of the input it stands for, and lower the nest
    to Voyager's op set (``lower_to_core_aten``).

    An unused placeholder is a tile-size int or a kernel input no op of the
    nest reads.  The stamp (``KERNEL_INPUT``) lets the splice bind the rest
    to their own inputs.  Loop counters are plain ints, so there are no
    lifted index-constant tensors to clean up.
    """
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    for position, placeholder in enumerate(placeholders):
        placeholder.meta[KERNEL_INPUT] = position
        if not placeholder.users:
            gm.graph.erase_node(placeholder)
    # Only ``aten`` ops are safe to drop as dead code.  The ``voyager.*``
    # primitives (notably the side-effecting copies and ``insert``) and
    # the ``while_loop`` / ``cond`` HOPs carry side effects that DCE can't
    # see — a bufferized loop writes its output through ``insert`` /
    # ``async_store`` into an *additional-input* buffer, so the loop has no FX
    # users and default DCE would delete it.  Treating every non-``aten``
    # node as impure keeps the loop machinery while still cleaning up dead
    # ``aten`` compute.
    gm.graph.eliminate_dead_code(
        is_impure_node=lambda n: n.is_impure()
        or (
            n.op == "call_function"
            and getattr(n.target, "namespace", None) != "aten"
        )
    )
    gm.graph.lint()
    gm.recompile()
    # A body is traced as written, in export's op set; it holds Voyager's
    # op set, as a lowered model graph does, once lowered.
    lower_to_core_aten(gm)
    # Drop export's deferred ``_assert_scalar`` range-checks on the guarded-wait
    # conds' int outputs (no-ops for codegen; the impure-aware DCE keeps them).
    _strip_assert_scalars(gm)
    _unpack_scratch_results(gm)
    return gm


def nest_operands(gm: torch.fx.GraphModule, inputs) -> list:
    """Which of the kernel's ``inputs`` does each placeholder of the
    finalized nest ``gm`` (``_finalize_exported_gm``) take, in placeholder
    order?  Each takes the input at its ``KERNEL_INPUT`` stamp, so an input
    no op reads, whose placeholder was erased, is left out."""
    return [
        inputs[node.meta[KERNEL_INPUT]]
        for node in gm.graph.nodes
        if node.op == "placeholder"
    ]


def free_name(name, taken) -> str:
    """``name``, with the first number behind it that makes it none of
    ``taken``, which then has it too."""
    free, number = name, 0
    while free in taken:
        number += 1
        free = f"{name}_{number}"
    taken.add(free)
    return free


def graph_sites(model: GraphModule):
    """Every node the bufferizer visits, as ``(graph module, node, scope)``:
    the top-level nodes, scoped by their own name, and, for a ``cond``
    among them, both branches' nodes ahead of it, scoped under the cond's
    scope (its own name when it has none, as a model's own ``cond``) and
    numbered when both branches have one, so no two nests share a name.  A
    split KV cache's fold quantizes the completing chunk in its ``true``
    branch, so the nests for that live in the branch and take its
    placeholders -- the cache buffers -- as their operands."""
    taken = {node.name for node in model.graph.nodes}
    for node in list(model.graph.nodes):
        if node.target is torch.ops.higher_order.cond:
            prefix = node.meta.get("scope", (node.name,))[0]
            for handle in node.args[1:3]:
                branch = getattr(model, handle.target)
                for inner in list(branch.graph.nodes):
                    scope = free_name(f"{prefix}_{inner.name}", taken)
                    yield branch, inner, scope
        yield model, node, node.name


def _tag_loop_extents(gm, extents_per_level, depth=0) -> bool:
    """Tag the nested ``while_loop`` chain with the per-dimension tile-grid
    extents.

    ``extents_per_level[d]`` is the list of extents (each a bare ``end`` count
    or an ``(start, end, step)`` tuple) for the while_loop at nesting depth
    ``d``.  The builders flatten an N-D grid into one ``while_loop``, so a level
    with N extents is later emitted as N nested ``Loop`` protos.  Assumes one
    loop per nesting level (a linear chain), which holds for these builders;
    a level's loop may sit inside a ``cond`` branch, as a guarded gather does.

    Returns:
        Whether a loop at depth ``depth`` was found in ``gm``.
    """
    if depth >= len(extents_per_level):
        return False
    named = dict(gm.named_modules())
    for n in gm.graph.nodes:
        if n.op != "call_function":
            continue
        if n.target is torch.ops.higher_order.while_loop:
            n.meta["loop_extents"] = extents_per_level[depth]
            body = named.get(str(n.args[1].target))
            if isinstance(body, torch.fx.GraphModule):
                _tag_loop_extents(body, extents_per_level, depth + 1)
            return True
        if n.target is torch.ops.higher_order.cond:
            for branch in n.args[1:3]:
                sub = named.get(str(branch.target))
                if not isinstance(sub, torch.fx.GraphModule):
                    continue
                if _tag_loop_extents(sub, extents_per_level, depth):
                    return True
    return False
