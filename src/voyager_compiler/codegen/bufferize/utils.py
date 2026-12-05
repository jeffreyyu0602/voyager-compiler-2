"""
Helpers every bufferization builder shares, the shared ones and a backend's.

``BuildContext`` (the settings a builder reads), ``effect_cond`` (a guarded
side effect), ``collect_codebook_nodes`` (the codebooks a graph threads
through its loops), the export of a builder's nest (the lenient verifier
and the cleanup of the exported graph), outlining a kernel's datapath ops
(``outline_dps_ops``) and each instruction's ops (``instruction_record``,
``outline_instructions``) into fused ops, tagging each ``while_loop`` with
its per-dimension tile-grid extents (consumed by the loop-aware code
generator), and stamping a CSR block copy with the occupancy the estimator
prices it at (``stamp_csr_fill``).  Tile DMA goes through
``voyager.async_load`` / ``async_store`` and in-kernel writes through
``voyager.insert``.
"""

import contextlib
import operator
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import torch
import torch._export.verifier as _verifier
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.bufferize.ops import COPY_OPS, copy_args
from voyager_compiler.codegen.node_info import (
    CAST_OPS,
    is_scalar_work,
    is_nop,
    owns_storage,
    produces_tensor,
    quant_param_arg_nodes,
    results_own_storage,
    store_destination,
    subgraph_module,
)
from voyager_compiler.codegen.subgraph import (
    KERNEL_INPUT,
    create_and_insert_subgraph,
)
from voyager_compiler.codegen.tiling import HOST_UNIT, Instruction, OpUnit
from voyager_compiler.codegen.transform.core_aten import lower_to_core_aten

voyager = torch.ops.voyager
_WHILE_LOOP = torch.ops.higher_order.while_loop
_COND = torch.ops.higher_order.cond
_COMMIT = torch.ops.higher_order.commit
_WITH_SCRATCH = torch.ops.higher_order.with_scratch
# What a builder's trace records on each node of an instruction it writes
# (``instruction_record``), under ``node.meta["custom"]``.
_INSTRUCTION = "instruction"
# Stamped by ``outline_instructions`` on the ``call_module`` one
# instruction's ops are outlined into, the ``Instruction``, and on each op's
# node inside it, the op's key in the instruction: node names may change
# before the module is emitted, the keys do not.
INSTRUCTION_META = "instruction"
INSTRUCTION_OP_META = "instruction_op"
# Stamped on a CSR block's copy -- sized at the block's budget but
# moving ``count`` entries at run time -- as the budget's mean occupancy over
# the example input, so the reporting model prices the bytes actually moved.
CSR_FILL_META = "csr_fill"
# Stamped by the builders on each dispatch node (``dispatch_nodes``), its
# ``DispatchStamp``: what the passes after bufferization read of the pass it
# runs, in place of the kernel's pass list.
DISPATCH_META = "dispatch"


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


@dataclass(frozen=True)
class DispatchStamp:
    """What one dispatch of a built kernel runs, as its builder stamps it
    on the dispatch node (``DISPATCH_META``).  The sync pass, emit and the
    reporting estimator read it and never the kernel's pass list.

    Attributes:
        units: The units its pass runs on (``Pass.units``), each a name
            the backend's ``unit_of`` gives.
        price: What the kernel's search priced the pass at, in the
            backend's terms (an entry of ``Cost.passes``: Voyager's
            ``PassTerms``), the cycles it loses to the banks it shares
            with a pass beside it included; ``None`` for a backend whose
            search prices no pass.
        tiling: On a dispatch running the kernel's matrix op (a GEMM), the
            tiling the search picked for it (``TileResult.tiling``), which
            emit writes as the op's ``Tiling`` and the estimator reports;
            ``None`` on any other.
        slots: The most slots any buffer of that tiling takes, which the
            estimator reports beside it; 1 without a tiling.
    """

    units: tuple
    price: object
    tiling: object = None
    slots: int = 1


def computes_into_borrowed_storage(node: Node) -> bool:
    """Does ``node`` compute a tensor into storage it does not own, so the
    emitter tags it ``call_function``: the datapath runs it, or the
    target's runtime picks it out by target and runs it on the CPU?

    True for a fused ``call_module``, a ``with_scratch`` region, and every
    other op that computes a tensor into storage it does not own --
    arithmetic or a relayout of one tile into another alike.  False for what
    is free -- a view the emitter folds into a buffer reference (``is_nop``,
    ``subview``, a result ``getitem``), a buffer itself (``owns_storage``),
    an op of several results each a buffer of its own
    (``results_own_storage``), the loop / cond / commit structure, and every
    op yielding no tensor (the ``insert`` store, ``zeros``, the DMA and its
    ``async_wait``, index arithmetic) -- and for a scalar compute op
    (``is_scalar_work``), which the CPU runs and no buffer holds, and a
    host store (``store_destination``: a ``copy_`` / ``index_put_`` the
    CPU runs into the buffer it names).
    """
    if node.op not in ("call_module", "call_function"):
        return False
    if node.target is _WITH_SCRATCH:
        return True
    if node.target in (_WHILE_LOOP, _COND, _COMMIT):
        return False
    if (
        is_nop(node)
        or node.target is voyager.subview.default
        or node.target is operator.getitem
        or not produces_tensor(node)
    ):
        return False
    if node.op == "call_module":
        return True
    return not (
        owns_storage(node)
        or is_scalar_work(node)
        or results_own_storage(node)
        or store_destination(node) is not None
    )


def is_datapath_op(node: Node, unit_of) -> bool:
    """Does the accelerator's datapath run ``node``, so its builder stamps
    it as a dispatch and the sync pass gives it a commit?  An op that
    computes into storage it does not own
    (``computes_into_borrowed_storage``), unless the target runs it on the
    CPU (``unit_of`` names ``HOST_UNIT``).

    Args:
        node: The node.
        unit_of: The target's ``Backend.unit_of``.
    """
    if not computes_into_borrowed_storage(node):
        return False
    if node.op == "call_module" or node.target is _WITH_SCRATCH:
        return True
    return unit_of(node).unit != HOST_UNIT


def dispatch_nodes(gm: GraphModule, unit_of, placed=None):
    """The dispatches of a nest a builder wrote: ``(node, owner)`` of each
    node of ``gm`` and of its loop bodies and cond branches the datapath
    runs, ``owner`` the graph module holding it.  A fused module or a
    ``with_scratch`` region is one dispatch, whose own ops are none.

    Args:
        gm: The nest.
        unit_of: The target's ``Backend.unit_of``, which decides an op the
            builder placed in no pass (``is_datapath_op``).
        placed: Whether the builder placed a node in a pass of its
            kernel's list, which the planner already put on its units:
            such a node is a dispatch.  None for a builder with no pass
            list.
    """
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target is _WHILE_LOOP:
            body = subgraph_module(gm, node.args[1].target)
            yield from dispatch_nodes(body, unit_of, placed)
        elif node.op == "call_function" and node.target is _COND:
            for handle in node.args[1:3]:
                branch = subgraph_module(gm, handle.target)
                yield from dispatch_nodes(branch, unit_of, placed)
        elif (placed is not None and placed(node)) or is_datapath_op(
            node, unit_of
        ):
            yield node, gm


def dispatch_ops(node: Node, owner: GraphModule) -> list:
    """The ops dispatch ``node`` of ``owner`` runs: its fused module's,
    views left out, or ``node`` itself."""
    if node.op != "call_module":
        return [node]
    sub = owner.get_submodule(node.target)
    return [
        n for n in sub.graph.nodes if n.op == "call_function" and not is_nop(n)
    ]


def dispatch_units(node: Node, owner: GraphModule, unit_of) -> tuple:
    """The units dispatch ``node`` of ``owner`` runs on, read off its ops
    (``dispatch_ops``) by the target's ``unit_of``: for a dispatch a
    builder writes with no pass of the list (a flash attention's, a
    staging transpose's)."""
    units = (unit_of(op).unit for op in dispatch_ops(node, owner))
    return tuple(dict.fromkeys(u for u in units if u != HOST_UNIT))


def is_dispatch(node: Node) -> bool:
    """Is ``node`` a dispatch its builder stamped (``DISPATCH_META``): one
    the sync pass wraps in a commit and the estimator times?"""
    return DISPATCH_META in node.meta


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


def stamp_csr_fill(gm, fill: float) -> None:
    """Stamp ``CSR_FILL_META`` on every counted copy in ``gm``."""
    for m in gm.modules():
        if not isinstance(m, torch.fx.GraphModule):
            continue
        for n in m.graph.nodes:
            if (
                n.op == "call_function"
                and n.target in COPY_OPS
                and copy_args(n)["count"] is not None
            ):
                n.meta[CSR_FILL_META] = fill


def instruction_record(instruction, op):
    """What the trace records on the node op ``op`` of ``instruction``
    traces to (``torch.fx.traceback.annotate``), for
    ``outline_instructions``: the instruction as plain tuples, which the
    tracer carries as constants, and the op's key in it."""
    fields = (
        instruction.form,
        instruction.operators,
        instruction.operands,
        instruction.results,
        instruction.ops,
    )
    return {_INSTRUCTION: (fields, op)}


def _instruction_components(nodes):
    """The weakly connected components of ``nodes`` (the nodes one
    instruction's record is on) through the edges between them, each in
    program order: one per time a builder wrote the instruction, as each
    time's ops read only one another and tiles."""
    members = set(nodes)
    component_of = {}
    components = []
    for node in nodes:
        joined = {component_of[n] for n in node.all_input_nodes if n in members}
        target = min(joined) if joined else len(components)
        if not joined:
            components.append([])
        for other in sorted(joined - {target}):
            for moved in components[other]:
                component_of[moved] = target
            components[target] += components[other]
            components[other] = []
        components[target].append(node)
        component_of[node] = target
    return [c for c in components if c]


def outline_instructions(gm: GraphModule) -> None:
    """Outline the ops of each instruction a builder wrote into one
    ``call_module`` -- in ``gm`` and every subgraph it calls -- stamped
    with the ``Instruction`` (``INSTRUCTION_META``), each op's node inside
    with its key in it (``INSTRUCTION_OP_META``).  An instruction's ops are
    the nodes its record (``instruction_record``) is on, one per op each
    time it was written; the call returns each of their values read
    outside it, in program order.  The record is consumed.

    Raises:
        ValueError: The ops recorded for one write of an instruction are
            not exactly one node per op of it: an op left no node, or
            traced to several.
    """
    for node in list(gm.graph.nodes):
        if node.op == "get_attr":
            sub = getattr(gm, str(node.target), None)
            if isinstance(sub, GraphModule):
                outline_instructions(sub)

    written = {}
    op_of = {}
    for node in gm.graph.nodes:
        custom = node.meta.get("custom")
        if not custom or _INSTRUCTION not in custom:
            continue
        fields, op = custom[_INSTRUCTION]
        # Replaced, not edited: nodes may share one ``custom`` dict.
        rest = {k: v for k, v in custom.items() if k != _INSTRUCTION}
        if rest:
            node.meta["custom"] = rest
        else:
            del node.meta["custom"]
        written.setdefault(fields, []).append(node)
        op_of[node] = op

    if not written:
        return
    for fields, nodes in written.items():
        instruction = Instruction(*fields)
        for ops in _instruction_components(nodes):
            keys = [op_of[n] for n in ops]
            if sorted(keys) != sorted(instruction.ops):
                raise ValueError(
                    f"{instruction.form}: ops {[n.name for n in ops]} "
                    f"recorded as {keys}, not one node per op of "
                    f"{instruction.ops}"
                )
            for node in ops:
                node.meta[INSTRUCTION_OP_META] = op_of[node]
            results = [n for n in ops if any(u not in ops for u in n.users)]
            fused = create_and_insert_subgraph(list(ops), gm, results=results)
            fused.meta[INSTRUCTION_META] = instruction

    gm.graph.lint()
    gm.recompile()
