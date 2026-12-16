"""``tensors.pt``, the references a compiled Trainium program's kernels are
checked against (``runtime/check.py``): every HBM tensor its manifest names,
as running the bufferized graph computes it (``record``), and the rows each
select of a kernel with positions results (a step's ``positions``) picked
from (``SCORES``, ``PICKS``).
"""

import contextlib

import torch

from voyager_compiler.shape_prop import fetch_attr

from .hardware import SELECTS, TOP_K

ALLOC = torch.ops.voyager.alloc.default

# The integer type of each element size, a float's bits are viewed as.
INTEGER_BITS = {2: torch.int16, 4: torch.int32, 8: torch.int64}

# The keys of the select rows a positions result ``b`` is graded by:
# ``f"{b}{SCORES}{j}"``, each row a select read in the reference run,
# ``[rows, n]``, and ``f"{b}{PICKS}{j}"``, the positions it picked, ``[rows,
# k]``, one pair ``j`` per shape of select the step's kernel runs.
SCORES, PICKS = "#scores", "#picks"


def record(gm, args, manifest, path, steps=True):
    """Save to ``path`` the value of every HBM box ``manifest`` names, as
    running the bufferized ``gm`` on the flat ``args`` computes it: the
    inputs and parameters as they come in, a box a kernel reads as the
    first such kernel starts -- finished, and not yet reused by the memory
    plan -- a box a kernel stores into under its result's name as that
    kernel leaves it (only the window a step's ``windows`` names, for a
    result of one), and the rest as the run leaves them.  A step's inner
    kernels (its ``inner``, each one of the compiler's kernels the step's
    kernel holds) are kernels here too.  These are the references the
    kernels are checked against; without ``steps`` only the inputs and
    parameters are kept, what a trace needs, and nothing is run.

    A floating-point HBM result a graded kernel -- a step's, or each of its
    inner kernels' when it has them -- allocates starts as a NaN no
    arithmetic makes (``unwritten_bits``) in the run, so what the kernel
    leaves unwritten shows apart from any value it writes, a NaN included:
    the kernel's ``partial`` is set to the runs of flat positions it writes
    of each result it writes only part of (``check.py`` grades the rest as
    the reference, and every position written, where a NaN fails), and the
    unwritten part is then filled as an allocation is (random values), so
    the run goes on as before.

    Returns:
        Whether a step's ``partial`` was set (the manifest is to be written
        again).
    """
    given = set(manifest["inputs"]) | set(manifest["params"])
    if not steps:
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        values = {n.name: a for n, a in zip(placeholders, args)}
        values.update(
            (n.name, fetch_attr(gm, n.target))
            for n in gm.graph.nodes
            if n.op == "get_attr"
        )
        torch.save({k: v for k, v in values.items() if k in given}, path)
        return False
    scalars = set(manifest["scalars"])
    # What the check grades: each kernel step, or the inner kernels of one
    # holding several (its ``inner``), each run on its own inputs.
    calls = [
        call
        for step in manifest["steps"]
        if step["kernel"] is not None
        for call in step.get("inner") or [step]
    ]
    inner = [c for s in manifest["steps"] for c in s.get("inner", ())]
    before, after, windows = {}, {}, {}
    for step in manifest["steps"] + inner:
        for result, window in step.get("windows", {}).items():
            windows[result] = tuple(slice(a, z) for a, z in window)
        # The kernels' inputs alone: a host statement before a kernel may
        # read a tensor (a view of it) the host writes after it.
        if step["kernel"] is not None:
            before.setdefault(step["ops"][0], []).extend(step["inputs"])
        # A tensor a kernel stores into, under its result's name, as the
        # kernel leaves it.
        after.setdefault(step["ops"][1], []).extend(
            step.get("written", {}).items()
        )
    nodes = {n.name: n for n in gm.graph.nodes}
    values = {}
    # Each result a graded kernel allocates, by the kernel's last op, with
    # its allocation and its step; an inner kernel's result is named apart
    # from its tensor (its ``written``).
    allocated = {}
    for call in calls:
        for name in call["outputs"]:
            node = nodes.get(call.get("written", {}).get(name, name))
            if node is not None and node.target is ALLOC:
                kept = allocated.setdefault(call["ops"][1], [])
                kept.append((name, node, call))
    unset = {node for kept in allocated.values() for _, node, _ in kept}
    changed = False

    def mark_partial(name, step, value):
        nonlocal changed
        flat = value.view(-1)
        bits = INTEGER_BITS[flat.element_size()]
        written = flat.view(bits) != unwritten_bits(flat.dtype)
        if bool(written.all()):
            return
        unwritten = ~written
        flat[unwritten] = torch.randn(int(unwritten.sum())).to(flat.dtype)
        edges = (
            torch.diff(
                torch.cat([torch.zeros(1), written.float(), torch.zeros(1)])
            )
            .nonzero()
            .flatten()
        )
        step["partial"][name] = edges.reshape(-1, 2).tolist()
        changed = True

    def keep(name, value):
        if name not in values and isinstance(value, torch.Tensor):
            values[name] = value.detach().clone()

    # The graded kernels whose selects' rows are kept, by first and last
    # node.
    graded = [call for call in calls if call.get("positions")]
    starts = {call["ops"][0]: i for i, call in enumerate(graded)}
    ends = {call["ops"][1] for call in graded}
    rows = [{} for _ in graded]
    current = []

    def sink(scores, picks):
        # A select of a kernel step with positions results: its rows, by
        # their width and its picks'.
        if current:
            key = (scores.shape[-1], picks.shape[-1])
            rows[current[0]].setdefault(key, []).append(
                (scores.detach().clone(), picks.detach().clone())
            )

    class Recorder(torch.fx.Interpreter):
        def run_node(self, node):
            for name in before.get(node.name, ()):
                if nodes.get(name) in self.env:
                    keep(name, self.env[nodes[name]])
            if node.name in starts:
                current[:] = [starts[node.name]]
            value = super().run_node(node)
            if node in unset and value.is_floating_point():
                bits = INTEGER_BITS[value.element_size()]
                value.view(bits).fill_(unwritten_bits(value.dtype))
            for name, tensor, step in allocated.get(node.name, ()):
                # The kernel's last op may be the allocation itself.
                result = value if tensor is node else self.env[tensor]
                if name in windows:
                    window = result[windows[name]].clone()
                    if window.is_floating_point():
                        mark_partial(name, step, window)
                    result[windows[name]] = window
                elif result.is_floating_point():
                    mark_partial(name, step, result)
            if node.name in ends:
                current.clear()
            for result, name in after.get(node.name, ()):
                kept = self.env[nodes[name]]
                keep(result, kept[windows.get(result, ())])
            if node.name in given:
                keep(node.name, value)
            if node.name in scalars:
                keep(node.name, torch.tensor(value))
            return value

    recorder = Recorder(gm, garbage_collect_values=False)
    with _selects_recorded(gm, sink):
        recorder.run(*args)
    for step, kept in zip(graded, rows):
        for j, pairs in enumerate(kept.values()):
            scores = torch.cat([p[0] for p in pairs])
            picks = torch.cat([p[1] for p in pairs])
            for name in step["positions"]:
                values[f"{name}{SCORES}{j}"] = scores
                values[f"{name}{PICKS}{j}"] = picks
    # What no step reads -- the model's outputs -- as the run leaves it.
    for step in manifest["steps"]:
        for name in step["outputs"]:
            if nodes.get(name) in recorder.env:
                keep(name, recorder.env[nodes[name]])
    torch.save(values, path)
    return changed


def unwritten_bits(dtype):
    """The bits, as an integer, a fresh allocation of float ``dtype`` holds
    in the reference run (``record``): a signaling NaN, ``+inf``'s bits plus
    one.  Arithmetic only makes quiet NaNs, so a position holding these bits
    after a kernel is one the kernel did not write.

    Raises:
        NotImplementedError: A float type without such a NaN (an 8-bit
            float whose NaNs are all the ones arithmetic makes).
    """
    bits = INTEGER_BITS.get(torch.finfo(dtype).bits // 8)
    if bits is not None:
        infinity = torch.tensor(float("inf"), dtype=dtype).view(bits)
        if bool(infinity.view(dtype).isinf()):
            return int(infinity) + 1
    raise NotImplementedError(f"an unwritten mark for {dtype}")


@contextlib.contextmanager
def _selects_recorded(gm, sink):
    """Within the block, each select (``SELECTS``) of ``gm`` and its
    subgraphs also hands ``sink`` the rows it read, ``[rows, n]``, and the
    positions it picked, ``[rows, k]``; the graphs are restored after."""
    swapped = []
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if node.target in SELECTS:
                swapped.append((module, node, node.target))
                node.target = _recording(node.target, sink)
        if any(m is module for m, _, _ in swapped):
            module.recompile()
    try:
        yield
    finally:
        for module, node, target in swapped:
            node.target = target
        for module in {id(m): m for m, _, _ in swapped}.values():
            module.recompile()


def _recording(select, sink):
    """``select`` (a ``topk`` or a ``max`` along a dim) that also hands
    ``sink`` its rows and picks, the select's dim last."""

    def run(*args, **kwargs):
        values, positions = select(*args, **kwargs)
        source = args[0]
        if select is TOP_K:
            dim = args[2] if len(args) > 2 else kwargs.get("dim", -1)
            picks = positions
        else:
            dim = args[1] if len(args) > 1 else kwargs["dim"]
            keep = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
            picks = positions if keep else positions.unsqueeze(dim)
        scores = source.movedim(dim, -1)
        picks = picks.movedim(dim, -1)
        sink(
            scores.reshape(-1, scores.shape[-1]),
            picks.reshape(-1, picks.shape[-1]),
        )
        return values, positions

    return run
