"""Prepare a Voyager matrix schedule once and replay it at different prices.

The timer's hardware rules operate on rows of delays from the incoming
clocks. Here a row carries its index instead of a NumPy array. Each addition
or maximum appends an instruction. Rust evaluates those instructions and
walks the ordered repetitions using fresh state for every price.
"""

import ctypes
import functools
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import step_program as sp


@functools.cache
def _simulate():
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    path = Path(__file__).with_name(f"_schedule{suffix}")
    try:
        fn = ctypes.CDLL(str(path)).voyager_schedule_v1
    except (OSError, AttributeError) as exc:
        raise ImportError(
            "Rebuild Voyager's Rust schedule timer with "
            "'python -m pip install -e . --no-deps' in the source checkout."
        ) from exc
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * 3
    fn.restype = ctypes.c_int64
    return fn


class _Unsupported(Exception):
    """Use the original timer for schedules outside native resource limits."""


class _Argument(int):
    """Index in the vector of variable pass timings."""


class _Row:
    __slots__ = ("index", "encoder")

    def __init__(self, index, encoder):
        self.index = index
        self.encoder = encoder

    def __add__(self, cycles):
        if isinstance(cycles, _Argument):
            slot = int(cycles)
        elif cycles == 0:
            return self
        else:
            slot = self.encoder.constant(cycles)
        return self.encoder.row(self.index, slot, -1)

    def __array_ufunc__(self, op, method, left, right, **kwargs):
        if op is not np.maximum or method != "__call__" or kwargs:
            return NotImplemented
        if left.index < 0 or left.index == right.index:
            return right
        if right.index < 0:
            return left
        return self.encoder.row(left.index, -1, right.index)


class _Encoder:
    """Each instruction is (left, delay, right). A -1 omits its add or max."""

    def __init__(self, width):
        self.width = width
        self.instructions = {}
        self.constants = {}
        self.values = []

    def constant(self, value):
        if value not in self.constants:
            self.constants[value] = len(self.values)
            self.values.append(value)
        return self.constants[value]

    def row(self, left, delay, right):
        key = left, delay, right
        rows = self.instructions
        if key not in rows:
            index = self.width + len(rows)
            if (index + 1) * self.width > 2**21:
                raise _Unsupported
            rows[key] = index
        return _Row(rows[key], self)

    def terms(self, engine, vector, spmm, count):
        # Same order as _arguments. Only the structure of each pass is fixed.
        def slot():
            self.values.append(0)
            return _Argument(len(self.values) - 1)

        terms = SimpleNamespace(
            engine=engine,
            vector=vector,
            spmm=spmm,
            internal_starts=range(count),
            fill=slot(),
            span=slot(),
            tail=slot(),
        )
        if not engine:
            terms.handshake_cycles = tuple(slot() for _ in range(count))
        elif vector:
            terms.riding_offset = slot()
            terms.skew = slot()
            terms.first_row = slot()
            terms.riding = slot()
        return terms


def _arguments(passes):
    for t in passes:
        yield t.fill
        yield t.span
        yield t.tail
        if not t.engine:
            yield from t.handshake_cycles
        elif t.vector:
            yield t.riding_offset
            yield t.skew
            yield t.first_row
            yield t.riding


def _encode_tree(tree, sizes):
    """Positive ids index the steps between prologue and epilogue.
    A negative id points to a group of (child, repeat count) pairs.
    Bound output storage by the visits before a steady jump or fallback.
    """
    graph = []

    def encode(node, depth):
        if depth > 48:
            raise _Unsupported
        if isinstance(node, int):
            return node + 1, sizes[node + 1]
        pairs = []
        count = 0
        for child, repeats in node:
            if not 0 < repeats <= 2**53:
                raise _Unsupported
            index, windows = encode(child, depth + 1)
            visits = repeats
            if index < 0 or repeats > sp.CARRIED_STEP_REPEATS:
                visits = min(repeats, sp.STEADY_PROBE)
            count += windows * visits
            pairs.extend((index, repeats))
        offset = len(graph)
        graph.append(len(node))
        graph.extend(pairs)
        return -offset - 1, count

    root, capacity = encode(tree, 0)
    return graph, root, capacity + sizes[0] + sizes[-1]


def _encode(timer, signature):
    width = len(timer.names)
    if width > 1024:
        raise _Unsupported
    encoder = _Encoder(width)
    terms = [encoder.terms(*args) for args in signature]
    n_args = len(encoder.values)
    before, (steps, tree), after = timer.program
    groups = (before, *steps, after)
    inputs = [_Row(i, encoder) for i in range(width)]
    empty = _Row(-1, encoder)
    offsets = [0] * len(groups)
    keys, sizes = [], []
    for i, group in enumerate(groups):
        found = []
        rows = timer.step_rows(group, terms, found, inputs.copy(), empty)
        changed = [
            (j, row.index) for j, row in enumerate(rows) if row.index != j
        ]
        offsets[i] = len(offsets)
        offsets.extend((len(changed), len(found)))
        for pair in changed:
            offsets.extend(pair)
        for key, start, end in found:
            offsets.extend((len(keys), start.index, end.index))
            keys.append(key)
        sizes.append(len(found))
    graph, root, capacity = _encode_tree(tree, sizes)
    clocks = len(sp.CLOCKS) + sum(map(sp.held_passes, sp.QUEUED_LANES))
    ops = encoder.instructions
    # Header and contiguous slices consumed by voyager_schedule_v1.
    header = [
        width,
        clocks,
        len(ops),
        len(offsets),
        root,
        len(groups) - 1,
        sp.CARRIED_STEP_REPEATS,
        sp.STEADY_PROBE,
    ]
    if len(offsets) + len(graph) + 3 * len(ops) > 65536:
        raise _Unsupported
    code = np.array(
        header + [v for op in ops for v in op] + offsets + graph, dtype=np.int64
    )
    return (
        code,
        np.array(encoder.values, dtype=np.float64),
        n_args,
        keys,
        capacity,
    )


@functools.lru_cache(maxsize=64)
def _plan(timer, signature):
    # Keep only recent, immutable schedules. A long search can create
    # thousands of programs. No clock matrices or output buffers are cached.
    try:
        return _encode(timer, signature)
    except _Unsupported:
        return None


def latency(timer, passes, windows=None):
    """Return the exact cycles, or None to run the full Python timer.
    Append windows only once the complete native walk has succeeded.
    """
    if any(t is None for t in passes):
        return None
    signature = tuple(
        (t.engine, t.vector, t.spmm, len(t.internal_starts)) for t in passes
    )
    plan = _plan(timer, signature)
    if plan is None:
        return None
    code, template, count, keys, capacity = plan
    if windows is None:
        capacity = 0
    if capacity > 1_000_000:
        return None
    width = len(timer.names)
    # CDLL releases the GIL. Each call owns its inputs and scratch.
    values = template.copy()
    values[:count] = list(_arguments(passes))
    output = np.zeros(width + 3 * capacity, dtype=np.float64)
    result = _simulate()(
        code.ctypes.data,
        code.size,
        values.ctypes.data,
        values.size,
        output.ctypes.data,
        output.size,
    )
    if result == -1:
        return None
    if not 0 <= result <= capacity:
        raise RuntimeError("Invalid Voyager schedule encoding")
    if result:
        rows = output[width:].reshape(-1, 3)[:result]
        indices = rows[:, 0].astype(np.intp).tolist()
        if min(indices) < 0 or max(indices) >= len(keys):
            raise RuntimeError("Invalid Voyager dispatch window index")
        labels = map(keys.__getitem__, indices)
        windows.extend(zip(labels, rows[:, 1].tolist(), rows[:, 2].tolist()))
    return float(output[timer.names.index("end")])
