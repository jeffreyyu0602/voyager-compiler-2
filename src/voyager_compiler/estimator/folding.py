"""Fold a loop's steady state in the estimator's walk, exactly.

``PeriodFinder`` finds the period of a loop's iteration stream as it is
walked, ``Structure`` (``loop_structure``) proves which iterations a fold
skips run the template's nodes, and ``busy_unions`` measures each lane's
busy time over the folded schedule without expanding it.

**Periods.**  Each walked iteration is reduced to a hashable *key*: its event
trace relative to the iteration's own clock, the cycles the clock advanced, and
how the loop-carried scalars changed.  Two iterations with equal keys did the
same things at the same relative times.  ``PeriodFinder.push`` reports the
smallest ``P`` for which the last ``2P`` keys form two identical periods -- the
point at which the walker can check the scheduler state and fold the remaining
periods.

Keys are compared by hash while tracking candidate periods (a run counter
per candidate, seeded from earlier occurrences of the same hash); the
walker confirms a candidate against the full keys it keeps for the last
``2P`` iterations, so a hash collision can only cost a rejected candidate,
never a wrong fold.  When the loop's structure has a known period, only
its multiples are candidates: a timing period can be nothing else.

**Structure.**  Two matching periods say nothing about the iterations a fold
then skips: from inside a period, a store every K-th step or an edge tile at
the end of every row looks like any other step.  ``Structure`` settles that by
evaluating the body's scalar sub-language -- index arithmetic, predicates, the
cursors the builders carry -- for every iteration at once, as tensors over the
trip count, and packing what decides an iteration's shape (each ``cond``'s
predicate) into class words.  Two iterations with equal words run the same
nodes on the same counters (a counter is a fixed node, and a wait's threshold
only moves its time), so the walk folds only over iterations whose words repeat
the template's, period for period.

The loop-carried scalars are solved in closed form from the update the
body computes for them: unchanged, ``x + c`` (affine in the step), or
``sym_ite(p, x + c, x)`` (``c`` times the running count of ``p``).  A body
whose scalars need anything else -- a data-dependent pointer, an op with
no tensor form, a nested loop -- has no ``Structure``, and the walk folds
nothing in that loop.

**Busy lanes.**  The walk records only the iterations it executed; each
``LoopSkip`` stands for ``repeats`` copies of a template period, every copy the
template's intervals shifted by one more ``shift``.  The union length of a
lane's intervals over the whole makespan is still computed exactly, without
expanding the copies: inside a family of copies, every period window that only
copies within reach can touch is covered by the template folded modulo
``shift`` (an interval at least a period long covers the window outright), so
those windows contribute a constant each; the copies at either end, which meet
the walked events around the fold and spill past the interior, are expanded and
swept with them.  A walked interval that does reach into the interior -- a long
transfer issued before the fold -- is merged into the windows it touches one by
one.
"""

import math
import operator
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.bufferize.ops import (
    block_extent,
    copy_args,
    padded_load_block,
)
from voyager_compiler.codegen.emit import COMMIT, COND, WHILE_LOOP
from voyager_compiler.codegen.node_info import placeholder_nodes
from voyager_compiler.estimator.cost import _shape, _val
from voyager_compiler.estimator.model import LoopSkip, TimingRecord

MAX_PERIOD = 1 << 16


class PeriodFinder:
    def __init__(self, max_period: int = MAX_PERIOD, multiple_of: int = 1):
        self.max_period = max_period
        self.multiple_of = multiple_of  # only such periods are candidates
        self.hashes: List[int] = []
        self.positions: Dict[int, List[int]] = defaultdict(list)
        self.runs: Dict[int, int] = {}  # candidate period -> matched run
        self.rejected: Dict[int, int] = {}  # period -> retry after index

    def __len__(self) -> int:
        return len(self.hashes)

    def push(self, key) -> Optional[int]:
        """Append the next iteration's key; return the smallest period whose
        last two periods match (by hash), or ``None``."""
        h = hash(key)
        i = len(self.hashes)
        self.hashes.append(h)
        for period in list(self.runs):
            if self.hashes[i - period] == h:
                self.runs[period] += 1
            else:
                del self.runs[period]
        for j in self.positions[h]:
            period = i - j
            if period > self.max_period or period % self.multiple_of:
                continue
            if period not in self.runs:
                run = 0
                k = i
                while (
                    k - period >= 0
                    and self.hashes[k] == self.hashes[k - period]
                ):
                    run += 1
                    k -= 1
                self.runs[period] = run
        self.positions[h].append(i)
        best = None
        for period, run in self.runs.items():
            if run < period or self.rejected.get(period, -1) > i:
                continue
            if best is None or period < best:
                best = period
        return best

    def reject(self, period: int) -> None:
        """A candidate the walker could not confirm: do not offer it again
        until a further period of iterations has been walked."""
        self.rejected[period] = len(self.hashes) + period

    def truncate(self, n: int) -> None:
        """Forget every key past the first ``n`` (a trial walk undone)."""
        del self.hashes[n:]
        for h in list(self.positions):
            kept = [j for j in self.positions[h] if j < n]
            if kept:
                self.positions[h] = kept
            else:
                del self.positions[h]
        self.runs.clear()


_SUBVIEW = torch.ops.voyager.subview.default
_DELINEARIZE = torch.ops.voyager.delinearize_index.default
_ALLOC = torch.ops.voyager.alloc.default
_ZEROS = torch.ops.voyager.zeros.default
_ASYNC_LOAD = torch.ops.voyager.async_load.default

_CHUNK = 1 << 20
_SLOT_BITS = 16  # an int-valued sink
_WORD_BITS = 62
_MAX_CLASS_PERIOD = 1 << 16
_PREFIX = 32  # iterations at the loop's start the class period need not fit

SCALAR_OPERATORS = frozenset(
    [
        operator.add,
        operator.sub,
        operator.mul,
        operator.floordiv,
        operator.mod,
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
        operator.and_,
        operator.or_,
        operator.neg,
        operator.getitem,
    ]
)


class Unsupported(Exception):
    """The body's control language has no tensor form here."""


def _delinearize(index, grid):
    coords = []
    for extent in reversed(list(grid)):
        coords.append(index % int(extent))
        index = index // int(extent)
    return list(reversed(coords))


def _apply(target, args, kwargs):
    """One scalar op, over tensors of every iteration's value."""
    if target in SCALAR_OPERATORS:
        return target(*args, **kwargs)
    if target is operator.not_:
        return ~args[0] if torch.is_tensor(args[0]) else not args[0]
    if target is torch.sym_ite:
        cond, a, b = args
        if torch.is_tensor(cond):
            return torch.where(cond, a, b)
        return a if cond else b
    if target is torch.sym_max:
        return torch.maximum(*(torch.as_tensor(a) for a in args))
    if target is torch.sym_min:
        return torch.minimum(*(torch.as_tensor(a) for a in args))
    if target is _DELINEARIZE:
        return _delinearize(args[0], args[1])
    raise Unsupported(target)


def is_scalar_node(node: Node) -> bool:
    """Is ``node`` a control node worth evaluating: one yielding a scalar or
    index value, not a tensor and not a pure buffer op?"""
    return (
        node.op == "call_function"
        and node.target not in (_ALLOC, _ZEROS, _SUBVIEW)
        and not isinstance(_val(node), torch.Tensor)
    )


class Structure:
    """The class word of every iteration of one loop entry, and the
    loop-carried scalars at any iteration."""

    def __init__(self, loop: Node, gm: GraphModule, env, carried_vals, steps):
        self.steps = steps
        body = getattr(gm, str(loop.args[1].target))
        self.phs = placeholder_nodes(body)
        carried = list(loop.args[2])
        extra = list(loop.args[3]) if len(loop.args) > 3 else []
        self.bind: Dict[Node, Node] = {}
        self.sinks: List[object] = []
        # A padded load moves the part of its block inside its source, which
        # an edge tile shrinks: its moved extents are part of the class word.
        self.padded_loads: List[Node] = []
        self.outputs = None
        self._scan(body)
        if self.outputs is None:
            raise Unsupported("loop body has no output")
        # Body placeholders: the carried slots, then the extra operands.
        self.constants: Dict[Node, object] = {}
        for i, ph in enumerate(self.phs):
            if i >= len(carried_vals):
                src = (carried + extra)[i]
                self.constants[ph] = (
                    (env[src] if src in env else _val(src))
                    if isinstance(src, Node)
                    else src
                )
        self.slots = self._solve(carried_vals)
        self.words: Optional[torch.Tensor] = None
        self.counts: Dict[int, torch.Tensor] = {}
        self._running: Dict[int, int] = {}
        self._evaluate_all()

    # -- scanning the body ------------------------------------------------

    def _scan(self, gm: GraphModule) -> None:
        for node in gm.graph.nodes:
            if node.op == "output":
                if self.outputs is None:
                    args = node.args[0]
                    self.outputs = (
                        list(args)
                        if isinstance(args, (list, tuple))
                        else [args]
                    )
                continue
            if node.op != "call_function":
                continue
            t = node.target
            if t is WHILE_LOOP:
                raise Unsupported("nested while_loop")
            if t is _ASYNC_LOAD and copy_args(node)["padding"] is not None:
                self.padded_loads.append(node)
            if t is COND:
                self.sinks.append(node.args[0])
                operands = list(node.args[3]) if len(node.args) > 3 else []
                for handle in node.args[1:3]:
                    branch = getattr(gm, str(handle.target))
                    for ph, src in zip(placeholder_nodes(branch), operands):
                        self.bind[ph] = src
                    self._scan_nested(branch)
            elif t is COMMIT:
                sub = getattr(gm, str(node.args[0].target))
                for ph, src in zip(placeholder_nodes(sub), node.args[1:]):
                    self.bind[ph] = src
                self._scan_nested(sub)

    def _scan_nested(self, gm: GraphModule) -> None:
        """A branch / commit region: its nodes matter, its output does not."""
        outputs = self.outputs
        self.outputs = outputs if outputs is not None else ()
        self._scan(gm)
        self.outputs = outputs

    # -- loop-carried scalars -----------------------------------------------

    def _cone(self, node) -> set:
        seen, stack = set(), [node]
        while stack:
            n = stack.pop()
            if not isinstance(n, Node) or n in seen:
                continue
            seen.add(n)
            if n in self.bind:
                stack.append(self.bind[n])
            stack.extend(a for a in n.args if isinstance(a, Node))
            stack.extend(
                x for a in n.args if isinstance(a, (list, tuple)) for x in a
            )
            stack.extend(v for v in n.kwargs.values() if isinstance(v, Node))
        return seen

    def _solve(self, carried_vals) -> List[tuple]:
        """Each carried slot's closed form: ``("const", c0)``,
        ``("affine", c0, k)`` or ``("cumsum", c0, k, pred, when_true)``."""
        slots = []
        for j, c0 in enumerate(carried_vals):
            ph = self.phs[j]
            out = self.outputs[j] if j < len(self.outputs) else None
            if out is ph or (out is None and j >= len(self.outputs)):
                slots.append(("const", c0))
                continue
            if not isinstance(out, Node) or not isinstance(c0, (int, bool)):
                if not isinstance(out, Node) and out == c0:
                    slots.append(("const", c0))
                    continue
                raise Unsupported(f"carried slot {j}")
            step = self._step_of(out, ph)
            if step is not None:
                slots.append(("affine", c0, step))
                continue
            if out.target is torch.sym_ite and len(out.args) == 3:
                pred, a, b = out.args
                for branch, other, when in ((a, b, True), (b, a, False)):
                    step = self._step_of(branch, ph)
                    if step is not None and other is ph:
                        if ph in self._cone(pred):
                            raise Unsupported(f"carried slot {j} recurses")
                        slots.append(("cumsum", c0, step, pred, when))
                        break
                else:
                    raise Unsupported(f"carried slot {j}")
                continue
            raise Unsupported(f"carried slot {j}")
        return slots

    @staticmethod
    def _step_of(node, ph) -> Optional[int]:
        """``k`` when ``node`` is ``ph + k`` for a literal ``k``."""
        if (
            isinstance(node, Node)
            and node.op == "call_function"
            and node.target is operator.add
            and len(node.args) == 2
        ):
            a, b = node.args
            if a is ph and isinstance(b, int):
                return b
            if b is ph and isinstance(a, int):
                return a
        return None

    # -- evaluation -------------------------------------------------------

    def _value(self, node, envv, lo, hi):
        """The value of ``node`` for iterations ``[lo, hi)``: a tensor per
        iteration, or a constant."""
        if not isinstance(node, Node):
            if isinstance(node, (list, tuple)):
                return type(node)(self._value(x, envv, lo, hi) for x in node)
            return node
        if node in envv:
            return envv[node]
        if node in self.bind:
            value = self._value(self.bind[node], envv, lo, hi)
        elif node in self.constants:
            value = self.constants[node]
        elif node.op == "placeholder":
            raise Unsupported(f"unsolved placeholder {node}")
        elif is_scalar_node(node):
            args = [self._value(a, envv, lo, hi) for a in node.args]
            kwargs = {
                k: self._value(v, envv, lo, hi) for k, v in node.kwargs.items()
            }
            value = _apply(node.target, args, kwargs)
        else:
            value = _val(node)
        envv[node] = value
        return value

    def _evaluate_all(self) -> None:
        words = []
        for lo in range(0, self.steps, _CHUNK):
            hi = min(self.steps, lo + _CHUNK)
            words.append(self._evaluate(lo, hi))
        if words:
            self.words = torch.cat(words)
        else:
            self.words = torch.zeros(0, 1, dtype=torch.int64)

    def _evaluate(self, lo: int, hi: int) -> torch.Tensor:
        envv: Dict[Node, object] = {}
        step = torch.arange(lo, hi, dtype=torch.int64)
        pending = list(range(len(self.slots)))
        while pending:
            progress = False
            for j in list(pending):
                slot = self.slots[j]
                ph = self.phs[j]
                if slot[0] == "const":
                    envv[ph] = slot[1]
                elif slot[0] == "affine":
                    envv[ph] = slot[1] + slot[2] * step
                else:
                    _, c0, k, pred, when = slot
                    try:
                        p = self._value(pred, envv, lo, hi)
                    except Unsupported:
                        continue
                    if not when:
                        p = ~p if torch.is_tensor(p) else not p
                    if not torch.is_tensor(p):
                        p = torch.full_like(step, int(bool(p)))
                    hits = p.to(torch.int64)
                    before = self._running.get(j, 0)
                    exclusive = before + torch.cumsum(hits, 0) - hits
                    self._running[j] = before + int(hits.sum())
                    self.counts.setdefault(j, []).append(
                        exclusive.to(torch.int32)
                    )
                    envv[ph] = c0 + k * exclusive
                pending.remove(j)
                progress = True
            if not progress:
                raise Unsupported("carried scalars depend on each other")
        values = [self._value(s, envv, lo, hi) for s in self.sinks]
        for load in self.padded_loads:
            values += self._moved_extents(load, envv, lo, hi)
        return self._pack(values, hi - lo)

    def _moved_extents(self, load, envv, lo, hi) -> list:
        """The extents padded ``async_load`` ``load`` moves along each dim
        for iterations ``[lo, hi)`` (``padded_load_block``)."""
        args = copy_args(load)
        sizes = block_extent(_shape(args["dst"]), args["permutation"])
        offsets = [self._value(o, envv, lo, hi) for o in args["offsets"]]
        _, moved = padded_load_block(
            offsets, sizes, args["padding"], _shape(args["src"])
        )
        return moved

    @staticmethod
    def _pack(values, n: int) -> torch.Tensor:
        """Every sink's value per iteration packed into 62-bit words."""
        words, word, used = [], torch.zeros(n, dtype=torch.int64), 0
        for v in values:
            if torch.is_tensor(v):
                v = v.reshape(-1)
                if v.numel() == 1:
                    v = v.expand(n)
            else:
                v = torch.full((n,), int(v), dtype=torch.int64)
            if v.dtype == torch.bool:
                bits, v = 1, v.to(torch.int64)
            else:
                v = v.to(torch.int64)
                if v.numel() and (
                    int(v.max()) >= 1 << _SLOT_BITS or int(v.min()) < 0
                ):
                    raise Unsupported("slot value out of range")
                bits = _SLOT_BITS
            if used + bits > _WORD_BITS:
                words.append(word)
                word, used = torch.zeros(n, dtype=torch.int64), 0
            word = word | (v << used)
            used += bits
        words.append(word)
        return torch.stack(words, dim=1)

    # -- queries ------------------------------------------------------------

    def class_period(self) -> int:
        """The smallest period of the class words over the bulk of the loop
        (its first ``_PREFIX`` iterations and last two periods excepted), or
        ``0`` when none up to an eighth of the trip count fits.  Every
        timing period is a multiple of it.  Candidates are the distances at
        which the class of one bulk iteration recurs, each screened on a
        window around that iteration before the whole range is compared."""
        n = self.steps
        limit = min(_MAX_CLASS_PERIOD, n // 8)
        if limit < 1:
            return 0
        k0 = n // 3
        words = self.words
        recur = (words[k0 + 1 : k0 + 1 + limit] == words[k0]).all(dim=1)
        for c in (torch.nonzero(recur).flatten() + 1).tolist():
            window = min(max(32 * c, 1024), n - k0 - c)
            if not torch.equal(
                words[k0 : k0 + window], words[k0 + c : k0 + c + window]
            ):
                continue
            start = max(c, _PREFIX)
            if n - 2 * c <= start:
                return 0
            if torch.equal(words[start : n - 2 * c], words[start + c : n - c]):
                return c
        return 0

    def periodic(self, start: int, period: int, count: int) -> int:
        """How many of iterations ``[start, start + count)`` repeat, in
        order, the class of the iteration one ``period`` earlier -- the
        length of the prefix of that range a fold may cover."""
        count = min(count, self.steps - start)
        if count <= 0 or start < period:
            return 0
        a = self.words[start - period : start - period + count]
        b = self.words[start : start + count]
        same = (a == b).all(dim=1)
        if bool(same.all()):
            return count
        return int(torch.nonzero(~same)[0])

    def carried_at(self, i: int) -> list:
        """The loop-carried scalars at the start of iteration ``i``."""
        out = []
        for j, slot in enumerate(self.slots):
            if slot[0] == "const":
                out.append(slot[1])
            elif slot[0] == "affine":
                out.append(slot[1] + slot[2] * i)
            else:
                counts = self.counts[j]
                if isinstance(counts, list):
                    counts = self.counts[j] = torch.cat(counts)
                out.append(slot[1] + slot[2] * int(counts[i]))
        return out


def loop_structure(loop, gm, env, carried_vals, steps) -> Optional[Structure]:
    """The loop's ``Structure``, or ``None`` when its body cannot be
    evaluated over all iterations at once."""
    try:
        return Structure(loop, gm, env, carried_vals, steps)
    except Unsupported:
        return None


Interval = Tuple[int, int]

_LANES = {
    "compute": lambda r: r.kind == "compute",
    "dram": lambda r: r.resource == ("dram",),
    "any": lambda r: r.kind == "compute" or r.resource == ("dram",),
}


def _union(intervals: Sequence[Interval]) -> List[Interval]:
    """Merge ``[start, end)`` intervals into sorted, disjoint ones."""
    out: List[Interval] = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _length(merged: Sequence[Interval]) -> int:
    return sum(e - s for s, e in merged)


def _fold(template: Sequence[Interval], shift: int) -> List[Interval]:
    """The template's coverage of one period window, modulo ``shift``."""
    pieces = []
    for s, e in template:
        if e - s >= shift:
            return [(0, shift)]
        a = s % shift
        b = a + (e - s)
        if b <= shift:
            pieces.append((a, b))
        else:
            pieces.append((a, shift))
            pieces.append((0, b - shift))
    return _union(pieces)


class _Family:
    """One skip's copies for one lane: ``template`` relative to the base of
    copy 0, ``count`` copies ``shift`` apart from ``base``."""

    def __init__(self, base, shift, count, template):
        self.base = base
        self.shift = shift
        self.count = count
        self.template = _union(template)
        lo = min(s for s, _ in self.template)
        hi = max(e for _, e in self.template)
        # Copies further apart than this cannot touch the same window.
        self.reach = math.ceil((hi - lo) / shift) + 1 if shift > 0 else 0

    def copy(self, m: int) -> List[Interval]:
        d = self.base + m * self.shift
        return [(s + d, e + d) for s, e in self.template]


def _families(records, skips, lane) -> List[_Family]:
    """The family of each skip with a ``lane`` interval in its template."""
    picks = _LANES[lane]
    out = []
    for skip in skips:
        # The template period's intervals, absolute.
        tmpl = [
            (records[e].start, records[e].end)
            for e in skip.template
            if picks(records[e]) and records[e].end > records[e].start
        ]
        if not tmpl:
            continue
        base = skip.start
        out.append(
            _Family(
                base,
                skip.shift,
                skip.repeats,
                [
                    (s - base + skip.shift, e - base + skip.shift)
                    for s, e in tmpl
                ],
            )
        )
    return out


def _lane_union(walked: List[Interval], families: List[_Family]) -> int:
    intervals = list(walked)
    regions = []  # (start, end, family) interior spans, in time order
    for fam in families:
        q = fam.reach
        if fam.shift <= 0 or fam.count <= 4 * q + 1:
            for m in range(fam.count):
                intervals.extend(fam.copy(m))
            continue
        # The first and last interior copies spill past the interior; they
        # are expanded too, and what falls inside it is already in the fold.
        for m in range(2 * q):
            intervals.extend(fam.copy(m))
        for m in range(fam.count - 2 * q, fam.count):
            intervals.extend(fam.copy(m))
        lo, hi = q, fam.count - q
        regions.append(
            (fam.base + lo * fam.shift, fam.base + hi * fam.shift, fam)
        )
    regions.sort()
    for (_, e0, _), (s1, _, _) in zip(regions, regions[1:]):
        if s1 < e0:
            raise ValueError("folded steady states overlap in time")

    total = 0
    pieces: Dict[int, List[Interval]] = {}  # region index -> clipped pieces
    for s, e in _union(intervals):
        total += e - s
        for i, (r0, r1, _) in enumerate(regions):
            lo, hi = max(s, r0), min(e, r1)
            if lo < hi:
                total -= hi - lo
                pieces.setdefault(i, []).append((lo, hi))

    for i, (r0, r1, fam) in enumerate(regions):
        shift = fam.shift
        folded = _fold(fam.template, shift)
        per_window = _length(folded)
        windows = (r1 - r0) // shift
        total += windows * per_window
        # Windows a walked interval reaches into: fully covered ones count
        # a whole period, partial ones the union of the fold and the piece.
        partial: Dict[int, List[Interval]] = {}
        for s, e in pieces.get(i, []):
            w0, w1 = (s - r0) // shift, (e - r0 - 1) // shift
            for w in range(w0, w1 + 1):
                ws = r0 + w * shift
                a, b = max(s, ws) - ws, min(e, ws + shift) - ws
                if a == 0 and b == shift:
                    total += shift - per_window
                else:
                    partial.setdefault(w, []).append((a, b))
        for w, ps in partial.items():
            total += _length(_union(list(folded) + ps)) - per_window
    return total


def busy_unions(
    records: List[TimingRecord], skips: List[LoopSkip]
) -> Tuple[int, int, int]:
    """``(compute, dram, any)``: cycles during which the compute units, the
    DRAM interface, or either were busy, over the whole schedule."""
    out = []
    for lane, picks in _LANES.items():
        walked = [
            (r.start, r.end) for r in records if picks(r) and r.end > r.start
        ]
        out.append(_lane_union(walked, _families(records, skips, lane)))
    return tuple(out)
