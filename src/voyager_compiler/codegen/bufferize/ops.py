"""
``voyager`` torch.library namespace: explicit bufferization / memory primitives.

These are intentionally distinct from ``quantized_ops`` so that compiler memory
semantics (logical storage objects, DMA tile loads/stores, accumulator init,
counters) are not confused with model tensor semantics.  They are emitted by
the bufferization lowering pass and consumed by the loop-aware code generator.

Primitives
----------
``voyager.alloc(size, dtype)``       the one op that declares storage: a DRAM
                                     buffer, an on-chip tile, or (0-d int64
                                     at the register level) a counter.
``voyager.zeros(t)``                 zero-fill an existing tensor in place;
                                     on a counter, it is the reset.
``voyager.subview(src, o, s, st)``   strided window onto a buffer (a slot).
``voyager.insert(src, dst)``         destination-passing compute-result write.
``voyager.async_load(..., c)``       async tile DMA from DRAM at element
``voyager.async_store(..., c)``      offsets, or to it; adds 1 to counter
                                     ``c`` when the tile has landed (the
                                     sync pass assigns ``c``).
``voyager.async_wait(c, thr)``       the CPU blocks until ``c >= thr``.
``voyager.increment_indices(...)``   multi-dim tile-index counter (carry).
``voyager.delinearize_index(...)``   linear loop counter -> multi-dim index.
``commit(subgraph, operands, ...)``  one asynchronous dispatch (a higher-order
                                     op): each unit starts its pass once the
                                     waits listed for it hold, and the last
                                     pass adds 1 to ``post``.
``with_scratch(subgraph, ...)``      an op beside the on-chip regions its
                                     kernel keeps (a higher-order op).

Counters only count up.  A wait holds once the counter has reached its
threshold, so a wait is idempotent and never consumes anything.
"""

import bisect
import weakref
from contextlib import contextmanager
from typing import Optional, Tuple

import torch
from torch._higher_order_ops.base_hop import (
    BaseHOP,
    FunctionWithNoFreeVars,
)
from torch._ops import HigherOrderOperator, OpOverload
from torch.library import Library, impl
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_map_only

from voyager_compiler.codegen.node_info import inverse_permutation
from voyager_compiler.codegen.tiling import MemoryLevel

# "DEF" creates/owns the namespace.  Keep a module-level handle alive.
voyager_lib = Library("voyager", "DEF")

# The units a dispatch's waits are grouped by: the matrix-class unit of the
# dispatch (systolic array or MVM) and the vector unit.
UNITS = ("matrix", "vector")


# ---------------------------------------------------------------------------
# Software pipelining.
#
# ``alloc`` takes a ``num_slots`` count.  ``num_slots == 0`` is an
# unpipelined storage object: the tensor has exactly ``size``.  ``num_slots >=
# 1`` prepends a slot dimension (``[num_slots, *size]``), so ``size`` stays the
# payload of *one* slot and ``buf[slot]`` reads/writes a slot.  The distinction
# matters to the code generator: a slot dimension is not a tensor dimension —
# it is serialized as ``TensorBox.bank_count`` / ``bank_stride_bytes``, and the
# slot a step picks is the leading offset of the operand's window.  A
# single-slot buffer (``num_slots == 1``) still keeps its dimension, so
# ``buf[0]`` addresses it uniformly.
# ---------------------------------------------------------------------------
UNPIPELINED = 0


def _pipelined_size(size, num_slots: int):
    return list(size) if num_slots == UNPIPELINED else [num_slots] + list(size)


# ---------------------------------------------------------------------------
# voyager.alloc — logical storage object (output / staging buffer, on-chip
# tile, or counter).  ``space`` is a ``MemoryLevel`` (int): which level of
# the hierarchy it lives in — ``DRAM`` (default: output / staging), ``SRAM``
# (an on-chip scratchpad tile, e.g. a software-pipeline ping-pong slot the
# DMA fills) or ``REGISTER`` (a hardware counter: ``alloc([], torch.int64,
# MemoryLevel.REGISTER)``, reset by ``voyager.zeros``).  Eager allocation is
# space-agnostic (a plain tensor); the level is metadata the planner /
# codegen read.
# ---------------------------------------------------------------------------
# ``space`` default 3 == ``MemoryLevel.DRAM``.
voyager_lib.define(
    "alloc(SymInt[] size, ScalarType dtype, int space=3, int num_slots=0) "
    "-> Tensor"
)


@impl(voyager_lib, "alloc", "CompositeExplicitAutograd")
def alloc(
    size: Tuple[int, ...],
    dtype: torch.dtype,
    space: int = MemoryLevel.DRAM,
    num_slots: int = UNPIPELINED,
) -> torch.Tensor:
    size = _pipelined_size(size, num_slots)
    if dtype.is_floating_point:
        return torch.randn(size).to(dtype)
    return torch.zeros(size, dtype=dtype)


@torch.library.register_fake("voyager::alloc")
def _alloc_fake(
    size: Tuple[int, ...],
    dtype: torch.dtype,
    space: int = MemoryLevel.DRAM,
    num_slots: int = UNPIPELINED,
) -> torch.Tensor:
    return torch.empty(_pipelined_size(size, num_slots), dtype=dtype)


# ---------------------------------------------------------------------------
# The race check: a happens-before audit of one eager run, independent of the
# order it runs in.  Every dispatch and copy is a producer, named by the
# counter it adds to and the count it brings it to.  Per storage range the
# check keeps the last writer and the readers since; an access must be
# covered against each producer it depends on, or the run raises: the
# producer must have posted before the access starts, as its waits and the
# CPU's make known.  A wait on a counter reaching a count makes known the
# posts up to that count (posts on one counter complete in issue order),
# and everything those producers' own waits made known before they started,
# transitively.  A sequential run satisfies every wait however few there
# are; this checks that the waits are there.  Only contiguous views are
# audited (every on-chip slot and tile): a strided DRAM tile's byte span
# runs across its neighbours.
#
# Every op outside a commit is issued by the CPU in program order with no
# waits of its own (``_CpuAccesses``): the CPU's own ops -- a scalar read,
# a host op, a zero fill -- and any datapath op left outside a commit.
# Each is checked by the same rules against what the CPU's waits made known
# -- every ``async_wait`` it has made so far, which hold from then on, as
# counters only count up.  Such an access is no producer: the CPU issues what
# follows only once it is done (a scalar read is a load, and a zero fill or
# host op is serviced before the firmware continues,
# soc/firmware/common/host_request.h), so its write leaves nothing pending
# on the memory it overwrites.  A datapath op outside a commit is not done
# by then, but it posts nothing, so nothing could wait for it either.
#
# The audit needs which memory each access touches and when, not what it
# holds, so a check may skip the commits' computation (``computes`` false):
# a commit's accesses, waits and post stay, and its region runs only the
# first time it meets operands of their shapes, where whatever fails on
# shapes fails.  A storage a skipped region wrote is stale, and so is every
# one an op outside a commit writes or returns when it takes a stale one.
# The values the CPU reads -- a scalar read, a shape only values decide, a
# control-flow predicate -- decide what runs next, so reading them from a
# stale storage, or an op failing on stale contents, stops the run
# (``UncomputedRead``); until then it is the run that computes, access for
# access.
# ---------------------------------------------------------------------------
class ByteRanges:
    """Disjoint byte ranges of one storage, sorted by start, each with its
    ``[writer, readers]`` entry: every producer an entry lists touched every
    byte of its range."""

    def __init__(self):
        self.starts = []
        self.ends_and_entries = {}  # start -> (end, entry)

    def overlapping(self, start, end):
        """``(start, end, entry)`` of each range holding a byte of
        ``[start, end)``."""
        i = max(bisect.bisect_right(self.starts, start) - 1, 0)
        found = []
        while i < len(self.starts) and self.starts[i] < end:
            low = self.starts[i]
            high, entry = self.ends_and_entries[low]
            if high > start:
                found.append((low, high, entry))
            i += 1
        return found

    def cover(self, start, end):
        """The entries holding exactly ``[start, end)``: the ranges
        overlapping it split at its ends, its bytes no range holds given
        empty entries."""
        for low, high, (writer, readers) in self.overlapping(start, end):
            self._remove(low)
            for a, b in ((low, start), (max(low, start), min(high, end))):
                if a < b:
                    self._add(a, b, [writer, list(readers)])
            if end < high:
                self._add(end, high, [writer, list(readers)])
        position = start
        for low, high, _ in self.overlapping(start, end):
            if position < low:
                self._add(position, low, [None, []])
            position = high
        if position < end:
            self._add(position, end, [None, []])
        return [entry for _, _, entry in self.overlapping(start, end)]

    def _add(self, start, end, entry):
        bisect.insort(self.starts, start)
        self.ends_and_entries[start] = (end, entry)

    def _remove(self, start):
        del self.starts[bisect.bisect_left(self.starts, start)]
        del self.ends_and_entries[start]


class UncomputedRead(Exception):
    """A run that skips the commits' computation reached a value it did not
    compute: the run that computes may go on differently."""


class RaceCheckError(AssertionError):
    """A verdict of the race check or the counter oracle: an access no wait
    covers, a wait that does not hold, or a counter left unwaited."""


class RaceCheck:
    def __init__(self, preserved=(), computes=True):
        # Storage -> [its storage, the copy saved before the run's first
        # write into it, or None]: what ``close`` puts back.
        self.preserved = {
            t.untyped_storage().data_ptr(): [t.untyped_storage(), None]
            for t in preserved
        }
        # A counter is named by its key and its resets and ends so far
        # (``generation``).  Counter ->
        # the highest count the CPU knows posted.
        self.cpu = {}
        # Counter -> {count: {counter: count}}: what is known posted once
        # the counter reaches the count, beyond what the CPU knew when that
        # producer was issued (a later reader of it knows that much too).
        # Counts the CPU knows are dropped.
        self.history = {}
        # Storage -> its ``ByteRanges``.  A storage's table goes when the
        # storage is freed, as a later one may take its address.
        self.ranges = {}
        self.finalizers = []
        self.seq = 0  # dispatches and copies issued so far
        self.kind = {}  # seq -> "a commit" / "an async_load" ...
        # Per counter key: its resets and ends so far, and the highest
        # count posted on it since the last.  A reset or an end closes what
        # posted before it, so a later counter at its address starts afresh.
        self.generation = {}
        self.posted = {}
        # The keys of the live counters, in the order the run met them, and
        # what each counter that ended with posts the CPU never learnt
        # reports (``_end``).
        self.counters = {}
        self.unwaited = []
        # Whether a commit runs its region; when not, the storages whose
        # contents may differ from the run that does.
        self.computes = computes
        self.stale = set()
        # Each (region, its operands' shapes and scalars) a commit ran.
        self.regions_run = set()

    def key(self, counter):
        """The key of ``counter``'s state, which ends with its storage
        (``_end``)."""
        storage = counter.untyped_storage()
        key = storage.data_ptr()
        if key not in self.counters:
            self.counters[key] = None
            self.finalizers.append(weakref.finalize(storage, self._end, key))
        return key

    @staticmethod
    def span(t):
        """``(storage, start, end)`` in bytes of the memory ``t`` views."""
        size = t.element_size()
        start = t.storage_offset() * size
        if t.numel() == 0:
            return t.untyped_storage().data_ptr(), start, start
        last = sum((n - 1) * st for n, st in zip(t.shape, t.stride()))
        return t.untyped_storage().data_ptr(), start, start + (last + 1) * size

    def _counter(self, key):
        """The counter at ``key`` since its last reset."""
        return key, self.generation.get(key, 0)

    def _known_at(self, counter, count):
        """``{counter: count}`` known posted once ``counter`` reaches
        ``count``, beyond what the CPU knows."""
        if count <= self.cpu.get(counter, 0):
            return {}
        known = self.history.get(counter, {}).get(count)
        return known if known is not None else {counter: count}

    def covered(self, producer, waits):
        """Whether ``producer`` has posted before an access waiting
        ``waits`` (``[(counter key, threshold)]``) starts."""
        _, key, count, _, generation = producer
        if generation < self.generation.get(key, 0):
            return True
        counter = (key, generation)
        if self.cpu.get(counter, 0) >= count:
            return True
        return any(
            self._known_at(self._counter(k), t).get(counter, 0) >= count
            for k, t in waits
        )

    def producer(self, counter, unit_key, waits=()):
        """The producer that just brought ``counter`` to its count, having
        waited ``waits`` (``[(counter key, threshold)]``) to start."""
        key, count = self.key(counter), int(counter.item())
        self.posted[key] = max(self.posted.get(key, 0), count)
        name = self._counter(key)
        history = self.history.setdefault(name, {})
        known = dict(history.get(count - 1, {}))
        for k, t in waits:
            for other, c in self._known_at(self._counter(k), t).items():
                known[other] = max(known.get(other, 0), c)
        known[name] = count
        history[count] = known
        return (self.seq, key, count, unit_key, name[1])

    def cpu_wait(self, counter, threshold):
        """The CPU waits ``counter`` reaching ``threshold``: it learns what
        that makes known."""
        name = self._counter(self.key(counter))
        for other, c in self._known_at(name, int(threshold)).items():
            self._cpu_learns(other, c)
        self._cpu_learns(name, int(threshold))

    def _cpu_learns(self, counter, count):
        """The CPU knows ``counter`` posted up to ``count``; the history of
        those counts goes, as the CPU's knowledge holds it."""
        known = self.cpu.get(counter, 0)
        if count <= known:
            return
        self.cpu[counter] = count
        history = self.history.get(counter, {})
        for c in range(known + 1, count + 1):
            history.pop(c, None)

    def _overlapping(self, t):
        """The ``[writer, readers]`` entries holding a byte ``t`` views."""
        storage, start, end = self.span(t)
        table = self.ranges.get(storage)
        if table is None:
            return []
        return [entry for _, _, entry in table.overlapping(start, end)]

    def _cover(self, t):
        """The entries holding exactly the bytes ``t`` views."""
        storage, start, end = self.span(t)
        if start >= end:
            return []
        table = self.ranges.get(storage)
        if table is None:
            table = self.ranges[storage] = ByteRanges()
            self.finalizers.append(
                weakref.finalize(
                    t.untyped_storage(), self.ranges.pop, storage, None
                )
            )
        return table.cover(start, end)

    def access(self, what, t, write, waits, stream=None):
        """Check one access against the producers it depends on: the last
        writer (RAW, WAW) and, for a write, every reader since, on any unit
        (WAR).  A copy on counter ``stream`` is ordered behind the earlier
        copies on it: copies on one counter land in issue order."""
        self.raise_unwaited()
        if not t.is_contiguous():
            return
        for writer, readers in self._overlapping(t):
            needed = [writer] if writer is not None else []
            if write:
                needed += readers
            for producer in needed:
                same_stream = producer[3] is None and producer[1] == stream
                if (stream is not None and same_stream) or self.covered(
                    producer, waits
                ):
                    continue
                verb = "wrote" if producer is writer else "read"
                raise RaceCheckError(
                    f"race check: {what} accesses memory "
                    f"{self.kind[producer[0]]} #{producer[0]} {verb}, with "
                    f"no wait on its counter reaching {producer[2]}"
                )

    def cpu_access(self, what, t, write):
        """Check one access by the CPU, covered by its own waits alone (the
        rules of ``access``).  A write then leaves no producer on the
        memory: the CPU issues what follows only once it is done."""
        self.access(what, t, write, ())
        if write:
            self.before_write(t)
            self.record(t, True, None)

    def record(self, t, write, producer):
        if not t.is_contiguous():
            return
        for entry in self._cover(t):
            if write:
                entry[0], entry[1] = producer, []
            else:
                entry[1].append(producer)

    def ran_before(self, region, operands) -> bool:
        """Has a commit run ``region`` on operands of these shapes, strides,
        dtypes and scalar values before?  Records that it now has."""
        key = (
            id(region),
            tuple(
                (
                    (o.shape, o.stride(), o.dtype)
                    if isinstance(o, torch.Tensor)
                    else o
                )
                for o in operands
            ),
        )
        seen = key in self.regions_run
        self.regions_run.add(key)
        return seen

    def is_stale(self, t):
        return t.untyped_storage().data_ptr() in self.stale

    def mark_stale(self, t):
        """The storage ``t`` views may hold other contents than in the run
        that computes, until it is freed."""
        storage = t.untyped_storage()
        key = storage.data_ptr()
        if key in self.stale:
            return
        self.stale.add(key)
        self.finalizers.append(
            weakref.finalize(storage, self.stale.discard, key)
        )

    def before_write(self, t):
        """Save the storage ``t`` views, if it is preserved and not saved
        yet, before the run first writes into it."""
        entry = self.preserved.get(t.untyped_storage().data_ptr())
        if entry is not None and entry[1] is None:
            entry[1] = entry[0].clone()

    def close(self):
        """Put back every preserved storage the run wrote into, and stop
        watching the storages the run touched."""
        for storage, saved in self.preserved.values():
            if saved is not None:
                storage.copy_(saved)
        for finalizer in self.finalizers:
            finalizer.detach()

    def reset(self, counter):
        """A counter reset: whatever counted on it must have been waited at
        its final count (every kernel ends quiescent); it then closes
        them."""
        key = self.key(counter)
        final = max(int(counter.item()), self.posted.get(key, 0))
        unwaited = self._unwaited(key, final, "is reset")
        if unwaited is not None:
            raise RaceCheckError(unwaited)
        self._close(key)

    def _end(self, key):
        """The counter at ``key`` is freed: like a reset, it must have been
        waited at its final count, which ``raise_unwaited`` reports, and it
        closes what counted on it."""
        self.counters.pop(key, None)
        unwaited = self._unwaited(key, self.posted.get(key, 0), "ends")
        if unwaited is not None:
            self.unwaited.append(unwaited)
        self._close(key)

    def raise_unwaited(self):
        """Raise for the first counter that ended with posts the CPU never
        learnt (``_end``)."""
        if self.unwaited:
            raise RaceCheckError(self.unwaited[0])

    def finish(self):
        """The run is over: a counter still alive ends too, and the first
        that ended unwaited raises (``raise_unwaited``)."""
        for key in list(self.counters):
            unwaited = self._unwaited(key, self.posted.get(key, 0), "ends")
            if unwaited is not None:
                self.unwaited.append(unwaited)
        self.raise_unwaited()

    def _unwaited(self, key, final, event):
        """The report on the counter at ``key``, at count ``final``, if the
        CPU does not know all its posts when it ``event``; else ``None``."""
        known = self.cpu.get(self._counter(key), 0)
        if final and known < final:
            return (
                f"race check: a counter that reached {final} {event} with "
                f"the CPU knowing it posted only up to {known}"
            )
        return None

    def _close(self, key):
        """Forget what counted on the counter at ``key``: what posted on it
        before is closed (``covered``)."""
        name = self._counter(key)
        self.cpu.pop(name, None)
        self.history.pop(name, None)
        self.posted.pop(key, None)
        self.generation[key] = self.generation.get(key, 0) + 1


_race_check: Optional[RaceCheck] = None

# The control flow the CPU runs: each op's position of its predicate
# operand, of the region returning its predicate (``None``: none), and of
# the regions it calls, which run on the CPU too.
_CPU_CONTROL_FLOW = {
    torch.ops.higher_order.while_loop: (None, 0, (0, 1)),
    torch.ops.higher_order.cond: (0, None, (1, 2)),
}


def _names_its_source(op: OpOverload, args, kwargs) -> bool:
    """Is ``op(*args, **kwargs)`` a copy the accelerator never makes, its
    result naming its source's bytes: a contiguous clone, a same-dtype
    ``_to_copy`` or a ``lift_fresh_copy`` of a contiguous tensor
    (``node_info.is_nop``)?  A non-contiguous source is copied: the run's
    views of the result need its strides."""
    if op is torch.ops.aten.clone.default:
        if kwargs.get("memory_format") != torch.contiguous_format:
            return False
    elif op is torch.ops.aten._to_copy.default:
        if kwargs.get("dtype") != args[0].dtype:
            return False
    elif op is not torch.ops.aten.lift_fresh_copy.default:
        return False
    return args[0].is_contiguous()


class _CpuAccesses(TorchFunctionMode):
    """Audits every op issued outside a commit while active, ordered by the
    CPU's waits alone (``RaceCheck.cpu_access``).

    A ``commit`` or ``with_scratch`` region runs on the units, and its
    commit audits it, so the mode does not enter it; a ``while_loop`` or
    ``cond`` region is the CPU's own, so the mode stays active in it, and a
    tensor ``cond`` predicate is a read.  Per op the schema says what it
    touches: a tensor it mutates (``Tensor(a!)``) is written, one it only
    aliases (a view's source) is not touched, every other is read.
    ``async_load``, ``async_store`` and ``async_wait`` audit themselves,
    and so does a counter's reset (``zeros`` of a 0-d counter).  A copy the
    accelerator never makes (``_names_its_source``) is no access: its
    result is its source.  When the check skips the commits' computation,
    the mode also tracks which storages are stale (``_run_uncomputed``).
    """

    def __init__(self, check: RaceCheck):
        super().__init__()
        self.check = check

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # The attention row loops select counter values many times per
        # dispatch. Plain scalar arguments cannot read a stale tensor.
        if (
            func is torch.sym_ite
            and not kwargs
            and len(args) == 3
            and type(args[0]) is bool
            and type(args[1]) is type(args[2]) is int
        ):
            return func(*args)
        if func in _CPU_CONTROL_FLOW:
            args = self._enter_control_flow(func, args)
        elif isinstance(func, HigherOrderOperator):
            if func not in (commit_hop, scratch_hop):
                raise NotImplementedError(
                    f"race check: {func.name()} runs outside a commit, a "
                    f"higher-order op whose regions it cannot audit"
                )
        elif isinstance(func, OpOverload):
            if func is _SUBVIEW and not kwargs and _plain_subview(args):
                # Only the source is a tensor. The view reads no bytes,
                # and its storage already carries the source's stale flag.
                try:
                    return func(*args)
                except RaceCheckError:
                    raise
                except Exception as error:
                    if not self.check.computes and self.check.is_stale(args[0]):
                        raise UncomputedRead(
                            f"{func} fails on uncomputed values"
                        ) from error
                    raise
            if _names_its_source(func, args, kwargs):
                # The emitter drops such a copy (``is_nop``) and the sync
                # pass reads its result as its source's bytes, so the run
                # does too: no CPU access, and its readers read the source.
                return torch.ops.aten.alias.default(args[0])
            accesses = _schema_accesses(func, args, kwargs)
            self._audit(func, args, accesses)
            if not self.check.computes:
                return self._run_uncomputed(func, args, kwargs, accesses)
        elif not self.check.computes:
            # Neither a schema nor a region says what it reads.
            tensors = tree_flatten((args, kwargs))[0]
            self._read_values(str(func), tensors)
        return func(*args, **kwargs)

    def _enter_control_flow(self, func, args):
        """``args`` of control flow ``func`` with each region it calls
        wrapped to run with this mode active, after auditing a tensor
        predicate as a CPU read; its predicate, an operand or a region's
        result, is a value the CPU reads (``_read_values``)."""
        predicate, deciding, regions = _CPU_CONTROL_FLOW[func]
        what = f"the {func.name()} predicate"
        if predicate is not None and isinstance(args[predicate], torch.Tensor):
            self.check.cpu_access(what, args[predicate], False)
            self._read_values(what, [args[predicate]])
        args = list(args)
        for position in regions:
            region = args[position]

            def audited(*operands, region=region, decides=position == deciding):
                with self:
                    result = region(*operands)
                if decides:
                    self._read_values(what, [result])
                return result

            args[position] = audited
        return tuple(args)

    def _audit(self, op: OpOverload, args, accesses) -> None:
        """Audit ``accesses`` (``_schema_accesses``), what ``op`` issued
        outside a commit touches, as accesses ordered by the CPU's waits."""
        if op in (*COPY_OPS, torch.ops.voyager.async_wait.default):
            return
        if op is torch.ops.voyager.zeros.default and args[0].dim() == 0:
            return
        for t, write in accesses:
            self.check.cpu_access(f"{op} outside a commit", t, write)

    def _read_values(self, what, values) -> None:
        """The CPU reads the contents of each tensor in ``values`` to decide
        what runs next.

        Raises:
            UncomputedRead: One of them is stale.
        """
        if self.check.computes:
            return
        for t in values:
            if isinstance(t, torch.Tensor) and self.check.is_stale(t):
                raise UncomputedRead(f"{what} reads an uncomputed tensor")

    def _run_uncomputed(self, op: OpOverload, args, kwargs, accesses):
        """Run ``op`` in a check that skips the commits' computation: when
        any tensor it takes is stale -- one it reads or writes
        (``accesses``: ``_schema_accesses``), or one it aliases, which a
        view that copies reads too -- every tensor it writes or returns is
        stale.

        Raises:
            UncomputedRead: ``op`` reads a stale tensor and its result's
                shape is not the one its meta kernel gives from shapes
                alone, or ``op`` returns a number or fails on stale values.
        """
        tensors = [
            t
            for t in tree_flatten((args, kwargs))[0]
            if isinstance(t, torch.Tensor)
        ]
        if not any(self.check.is_stale(t) for t in tensors):
            return op(*args, **kwargs)
        reads_stale = any(self.check.is_stale(t) for t, _ in accesses)
        shapes = None
        if reads_stale and op._schema.returns:
            # Run first on shapes: an op whose result's shape needs the
            # values (``nonzero``, a ``repeat_interleave`` count, an
            # ``.item()``) cannot run there.
            shapes = _meta_shapes(op, args, kwargs)
            if shapes is None:
                raise UncomputedRead(f"{op} shapes its result by values")
        try:
            result = op(*args, **kwargs)
        except RaceCheckError:
            raise
        except Exception as error:
            raise UncomputedRead(f"{op} fails on uncomputed values") from error
        results = tree_flatten(result)[0]
        if any(isinstance(r, (bool, int, float)) for r in results):
            raise UncomputedRead(f"{op} reads a number from uncomputed values")
        if shapes is not None and shapes != _shapes(results):
            raise UncomputedRead(f"{op} shapes its result by values")
        written = [t for t, write in accesses if write]
        for t in [*written, *results]:
            if isinstance(t, torch.Tensor):
                self.check.mark_stale(t)
        return result


def _shapes(values) -> list:
    """The shape of each tensor in ``values`` (a flat list)."""
    return [v.shape for v in values if isinstance(v, torch.Tensor)]


def _meta_shapes(op: OpOverload, args, kwargs) -> Optional[list]:
    """The shapes of ``op``'s result tensors, run on meta tensors, which
    hold no values; ``None`` when it cannot run there."""
    meta_args, meta_kwargs = tree_map_only(
        torch.Tensor,
        lambda t: torch.empty_strided(
            t.shape, t.stride(), dtype=t.dtype, device="meta"
        ),
        (args, kwargs),
    )
    try:
        result = op(*meta_args, **meta_kwargs)
    except Exception:
        return None
    return _shapes(tree_flatten(result)[0])


def _schema_accesses(op: OpOverload, args, kwargs):
    """``[(tensor, writes)]``, the tensors ``op(*args, **kwargs)`` touches
    as its schema says: one it mutates (``Tensor(a!)``) is written, one it
    only aliases (a view's source) is not touched, every other is read."""
    arguments = op._schema.arguments
    bound = list(zip(arguments, args))
    bound += [(a, kwargs[a.name]) for a in arguments if a.name in kwargs]
    accesses = []
    for argument, value in bound:
        alias = argument.alias_info
        if alias is not None and not alias.is_write:
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        accesses += [
            (t, alias is not None)
            for t in values
            if isinstance(t, torch.Tensor)
        ]
    return accesses


@contextmanager
def race_check(preserved=(), *, computes):
    """Audit every dispatch, copy, op outside a commit and counter reset
    run in this scope (``RaceCheck``); raise on the first access not
    covered by a wait.

    Args:
        preserved: Tensors the scope leaves as it found them: the storage
            of each is saved before its first write and put back on exit.
        computes: Run each commit's region.  When false, a commit only
            audits and posts, and the scope raises ``UncomputedRead`` where
            the CPU reads a value no commit computed.
    """
    global _race_check
    check = RaceCheck(preserved, computes)
    prev, _race_check = _race_check, check
    try:
        with _CpuAccesses(check):
            yield
        check.finish()
    finally:
        _race_check = prev
        check.close()


# ---------------------------------------------------------------------------
# voyager.zeros — zero-fill an existing tensor in place.  It does not
# allocate: the tensor is an ``alloc`` (or a view of one).  ``zeros`` on an
# on-chip tile is a zero fill (a reduction accumulator's init); on a counter
# (a 0-d int64 ``alloc`` at ``MemoryLevel.REGISTER``) it is the reset to 0.
# It is a ``voyager`` op (not ``aten.zero_``) so the bufferizer can tell a
# buffer fill from a genuine compute op.
# ---------------------------------------------------------------------------
voyager_lib.define("zeros(Tensor(a!) self) -> ()")


@impl(voyager_lib, "zeros", "CompositeExplicitAutograd")
def zeros(self: torch.Tensor) -> None:
    if _race_check is not None and self.dim() == 0:
        _race_check.reset(self)
    self.zero_()


@torch.library.register_fake("voyager::zeros")
def _zeros_fake(self: torch.Tensor) -> None:
    return None


# ---------------------------------------------------------------------------
# voyager.subview — a strided window onto a buffer, after MLIR's memref.subview:
# ``offsets`` / ``sizes`` / ``strides`` all carry one entry per *source* dim.
# ``squeeze_dim`` names the windowed dims to drop from the result (each of size
# 1), which is how memref.subview reduces rank — a slot dim is not a tensor dim,
# so a slot pick drops it.  It names no storage of its own; the code generator
# folds it into the operand's ``TensorBoxRef``: the window that reference makes
# onto the buffer.
#
# It must return a genuine *view*: a slot is a write destination
# (``insert(src, slot)``), and the FX graph stays executable, so a copy
# would land the write in a throwaway tensor.  ``as_strided`` gives the view and
# keeps the result's shape static -- only its storage offset is dynamic, which
# is what lets the slot index (``step % num_slots``) stay a runtime value.
# ---------------------------------------------------------------------------
voyager_lib.define(
    "subview(Tensor(a) source, SymInt[] offsets, SymInt[] sizes, "
    "SymInt[] strides, int[] squeeze_dim=[]) -> Tensor(a)"
)


def _subview(
    source: torch.Tensor,
    offsets: Tuple[int, ...],
    sizes: Tuple[int, ...],
    strides: Tuple[int, ...],
    squeeze_dim: Tuple[int, ...] = (),
) -> torch.Tensor:
    window = [source.stride(d) * s for d, s in enumerate(strides)]
    offset = source.storage_offset() + sum(
        o * source.stride(d) for d, o in enumerate(offsets)
    )
    kept = [d for d in range(len(sizes)) if d not in squeeze_dim]
    return torch.as_strided(
        source,
        [sizes[d] for d in kept],
        [window[d] for d in kept],
        offset,
    )


impl(voyager_lib, "subview", "CompositeExplicitAutograd")(_subview)
torch.library.register_fake("voyager::subview")(_subview)
_SUBVIEW = torch.ops.voyager.subview.default


def _plain_subview(args):
    """A view with a plain tensor source and integer index lists."""
    return (
        len(args) in (4, 5)
        and type(args[0]) is torch.Tensor
        and all(
            type(indices) in (list, tuple)
            and all(type(i) is int for i in indices)
            for indices in args[1:]
        )
    )


voyager_lib.define("insert(Tensor src, Tensor(a!) dst) -> ()")


@impl(voyager_lib, "insert", "CompositeExplicitAutograd")
def insert(src: torch.Tensor, dst: torch.Tensor) -> None:
    dst.copy_(src)


@torch.library.register_fake("voyager::insert")
def _insert_fake(src: torch.Tensor, dst: torch.Tensor) -> None:
    return None


# ---------------------------------------------------------------------------
# voyager.async_load / voyager.async_store / voyager.async_wait — the
# asynchronous DMAs and the CPU's waits, after MLIR's vector.transfer_read /
# transfer_write.
#
# ``async_load(src, dst, offsets, counter)`` copies the block of DRAM buffer
# ``src`` starting at element ``offsets`` (one per dim of ``src``, 0 along a
# dim no loop walks) into on-chip tile ``dst``; ``async_store(src, dst,
# offsets, counter)`` copies tile ``src`` into the block of ``dst`` at
# ``offsets``.  The block is the tile's shape, read back through the copy's
# ``permutation`` (below).  Each adds 1 to ``counter`` once the tile has landed;
# the copies on one counter land in issue order.  The builders issue every
# copy with no counter; the sync pass gives each its stream's.
# ``async_wait(counter, threshold)`` blocks the CPU until ``counter >=
# threshold``.  All take a 0-d int64 ``counter`` (``None`` for a copy no pass
# has synchronized), **return nothing**, and declare it **mutable**
# (``Tensor(a!)`` / ``Tensor(b!)``) so the graph keeps their order.
#
# A copy may move its block as it copies it, every list one entry per dim of
# its DRAM buffer:
#
# - ``permutation`` (a load or a store): the tile is
#   ``block.permute(permutation)`` (``None``: the block as it is), so along
#   dim ``i`` the tile is as long as the block along ``permutation[i]``; a
#   store writes each tile element where the block holds it;
# - ``padding`` (a load): the block starts that many elements before ``offsets`` along
#   each dim, and may run past the source's end: the load reads the part
#   inside the source and fills the rest of its tile with ``value`` (0 when
#   ``None``).
#
# A load that reads every k-th element reads it through its source: a stepped
# ``voyager.subview`` window.
#
# ``count`` (default: the whole tile) is how much of the block actually moves,
# a leading region of both the block and the tile, and may be a runtime
# scalar: a variable-length payload keeps a fixed, statically-sized home.
#
# The eager impls are the counter oracle: a copy adds its 1 at once and
# ``async_wait`` asserts the threshold is already met, so running the
# bufferized graph in program order proves every wait holds when it runs.
# ---------------------------------------------------------------------------
voyager_lib.define(
    "async_load(Tensor src, Tensor(a!) dst, SymInt[] offsets, "
    "Tensor(b!)? counter=None, int[]? permutation=None, "
    "SymInt[]? padding=None, float? value=None, SymInt[]? count=None) -> ()"
)
voyager_lib.define(
    "async_store(Tensor src, Tensor(a!) dst, SymInt[] offsets, "
    "Tensor(b!)? counter=None, SymInt[]? count=None, "
    "int[]? permutation=None) -> ()"
)


def block_extent(tile_shape, permutation=None):
    """How many elements does a copy's block read along each dim of the
    buffer it indexes?  The tile's shape, read back through the copy's
    ``permutation`` (``async_load``): the block is as long along
    ``permutation[i]`` as the tile is along dim ``i``."""
    extent = list(tile_shape)
    if permutation is None:
        return extent
    for tile_dim, source_dim in enumerate(permutation):
        extent[source_dim] = tile_shape[tile_dim]
    return extent


def _clamp(value, low, high):
    """``value`` clamped to ``[low, high]``: an int, or a tensor of them."""
    if isinstance(value, torch.Tensor):
        return value.clamp(low, high)
    return max(low, min(value, high))


def padded_load_block(offsets, sizes, pad, extents):
    """Which part of a padded load's block lies inside its source?

    A padded ``async_load`` names a block that starts ``pad`` elements
    before ``offsets`` and may run past the source's end; it reads only
    the part inside the source and fills the rest of its tile on chip.
    Each argument holds one entry per dim; an offset may be a tensor of
    them (one per loop iteration), and the result then holds tensors.

    Args:
        offsets: The block's offset along each dim, before ``pad``.
        sizes: The block's extent along each dim.
        pad: The low padding along each dim.
        extents: The source's extent along each dim.

    Returns:
        ``(starts, moved)``: the first source element the copy reads and
        how many it reads, along each dim.
    """
    starts, moved = [], []
    for offset, size, padding, extent in zip(offsets, sizes, pad, extents):
        first = offset - padding
        low = _clamp(first, 0, extent)
        starts.append(low)
        moved.append(_clamp(first + size, 0, extent) - low)
    return starts, moved


def copy_block(
    buffer, tile, offsets, permutation=None, padding=None, count=None
):
    """Which memory does a copy between DRAM ``buffer`` and on-chip
    ``tile`` move, the block at ``offsets`` of ``buffer``?

    The block meets ``tile`` through the copy's ``permutation``
    (``async_load``).  A padded load moves only the part of its block inside
    ``buffer`` (``padded_load_block``) and fills the rest of its tile; a
    ``count`` cuts the block and the tile to their leading region (a copy that
    permutes dims moves its whole tile).  The arguments are the copy's own.

    Returns:
        ``(block, landing)``: the view of ``buffer`` the copy moves, in
        ``buffer``'s dim order, and the view of ``tile`` the moved data
        occupies, in that order too.

    Raises:
        ValueError: ``offsets`` or the tile does not have one entry per dim
            of ``buffer``.
    """
    extent = block_extent(tile.shape, permutation)
    if not len(offsets) == len(extent) == buffer.dim():
        raise ValueError(
            f"a copy between a {list(buffer.shape)} buffer and a "
            f"{list(tile.shape)} tile at {len(offsets)} offsets: the "
            "offsets and the tile need one entry per dim of the buffer"
        )
    if permutation is not None:
        # The tile seen in the buffer's dim order.
        tile = tile.permute(inverse_permutation(permutation))
    if padding is not None:
        starts, moved = padded_load_block(
            offsets, extent, padding, buffer.shape
        )
        block, landing = [], []
        for start, size, offset, low in zip(starts, moved, offsets, padding):
            block.append(slice(start, start + size))
            into = start - (offset - low)
            landing.append(slice(into, into + size))
        return buffer[tuple(block)], tile[tuple(landing)]
    block = buffer[
        tuple(slice(o, o + size) for o, size in zip(offsets, extent))
    ]
    if permutation is not None or count is None:
        return block, tile
    payload = tuple(slice(0, size) for size in count)
    return block[payload], tile[payload]


def _outside_buffer(block, landing):
    """Whether a copy moves nothing because its block lies outside its DRAM
    buffer, which only the codegen's walk of one loop iteration out of
    context makes (``oracle_disabled``): a copy a guard leaves off that
    step, or a lagged kernel's last store at the walk's step count."""
    return not _oracle_enabled and block.shape != landing.shape


def _post_copy(counter, source, written, kind) -> None:
    """Add a copy's 1 to ``counter`` and, under the race check, audit what
    it read (``source``) and wrote (``written``); ``kind`` names the op."""
    if counter is None:
        return
    if _race_check is not None:
        rc = _race_check
        key = rc.key(counter)
        issue = f"#{rc.seq + 1}"
        rc.access(f"an {kind}'s source ({issue})", source, False, (), key)
        rc.access(f"an {kind}'s destination ({issue})", written, True, (), key)
    counter.add_(1)
    if _race_check is not None:
        rc.seq += 1
        rc.kind[rc.seq] = f"an {kind}"
        producer = rc.producer(counter, None)
        rc.record(source, False, producer)
        rc.record(written, True, producer)


@impl(voyager_lib, "async_load", "CompositeExplicitAutograd")
def async_load(
    src: torch.Tensor,
    dst: torch.Tensor,
    offsets: Tuple[int, ...],
    counter: Optional[torch.Tensor] = None,
    permutation: Optional[Tuple[int, ...]] = None,
    padding: Optional[Tuple[int, ...]] = None,
    value: Optional[float] = None,
    count: Optional[Tuple[int, ...]] = None,
) -> None:
    if _race_check is not None:
        _race_check.before_write(dst)
    block, landing = copy_block(src, dst, offsets, permutation, padding, count)
    if _outside_buffer(block, landing):
        return
    if padding is not None:
        dst.fill_(0 if value is None else value)
    landing.copy_(block)
    # A padded load writes its whole tile: the fill, then the block.  A
    # permuting one writes it whole too, and its landing is a permuted view,
    # which the race check would skip as not contiguous.
    whole_tile = padding is not None or permutation is not None
    _post_copy(counter, block, dst if whole_tile else landing, "async_load")


@torch.library.register_fake("voyager::async_load")
def _async_load_fake(
    src: torch.Tensor,
    dst: torch.Tensor,
    offsets: Tuple[int, ...],
    counter: Optional[torch.Tensor] = None,
    permutation: Optional[Tuple[int, ...]] = None,
    padding: Optional[Tuple[int, ...]] = None,
    value: Optional[float] = None,
    count: Optional[Tuple[int, ...]] = None,
) -> None:
    return None


@impl(voyager_lib, "async_store", "CompositeExplicitAutograd")
def async_store(
    src: torch.Tensor,
    dst: torch.Tensor,
    offsets: Tuple[int, ...],
    counter: Optional[torch.Tensor] = None,
    count: Optional[Tuple[int, ...]] = None,
    permutation: Optional[Tuple[int, ...]] = None,
) -> None:
    if _race_check is not None:
        _race_check.before_write(dst)
    block, landing = copy_block(dst, src, offsets, permutation, count=count)
    if _outside_buffer(block, landing):
        return
    block.copy_(landing)
    # A permuting store reads its whole tile, through a permuted view, which
    # the race check would skip as not contiguous.
    read = src if permutation is not None else landing
    _post_copy(counter, read, block, "async_store")


@torch.library.register_fake("voyager::async_store")
def _async_store_fake(
    src: torch.Tensor,
    dst: torch.Tensor,
    offsets: Tuple[int, ...],
    counter: Optional[torch.Tensor] = None,
    count: Optional[Tuple[int, ...]] = None,
    permutation: Optional[Tuple[int, ...]] = None,
) -> None:
    return None


# The two DMAs, which the passes reading a copy's addressing take together.
COPY_OPS = (
    torch.ops.voyager.async_load.default,
    torch.ops.voyager.async_store.default,
)


def copy_args(node) -> dict:
    """What are copy node ``node``'s arguments (``async_load`` /
    ``async_store``), by name?  Each argument it leaves unset takes its
    default; ``padding`` and ``value``, which only a load has, read as
    unset on a store."""
    arguments = node.target._schema.arguments
    named = {"padding": None, "value": None}
    named.update(
        (a.name, a.default_value if a.has_default_value() else None)
        for a in arguments
    )
    named.update(zip((a.name for a in arguments), node.args))
    named.update(node.kwargs)
    return named


voyager_lib.define("async_wait(Tensor(a!) counter, SymInt threshold) -> ()")


# The counter check in ``async_wait`` and ``commit`` is a runtime *oracle*: it
# verifies that a real run of the pipeline meets every wait by the time the
# program reaches it.  It is only meaningful when the whole loop executes in
# sequence.  Codegen's ShapeProp re-runs a single loop-body iteration in
# isolation — where a wait legitimately precedes the copies and dispatches of
# earlier iterations — so it disables the oracle via ``oracle_disabled()``
# (it needs only shapes/values, not the counts).
_oracle_enabled = True


@contextmanager
def oracle_disabled():
    """Suspend the counter oracle of ``async_wait`` / ``commit`` in this
    scope."""
    global _oracle_enabled
    prev = _oracle_enabled
    _oracle_enabled = False
    try:
        yield
    finally:
        _oracle_enabled = prev


def _check_wait(counter: torch.Tensor, threshold, what: str) -> None:
    """The oracle of one wait: ``counter`` has reached ``threshold``."""
    if not _oracle_enabled:
        return
    reached = int(counter.item())
    if reached < int(threshold):
        raise RaceCheckError(
            f"{what} waits for a counter at {reached} to reach {threshold}"
        )


@impl(voyager_lib, "async_wait", "CompositeExplicitAutograd")
def async_wait(counter: torch.Tensor, threshold: int) -> None:
    _check_wait(counter, threshold, "async_wait")
    if _race_check is not None:
        _race_check.cpu_wait(counter, threshold)
    return None


@torch.library.register_fake("voyager::async_wait")
def _async_wait_fake(counter: torch.Tensor, threshold: int) -> None:
    return None


# ---------------------------------------------------------------------------
# voyager.increment_indices — advance a nested tile-index counter by one step.
#
# Plain integer counters with innermost-first carry: the last index is bumped,
# and each overflow (``index[d] >= ends[d]``) carries +1 into ``index[d-1]``
# and wraps ``index[d]``.  The outermost index (d=0) is never wrapped — the
# enclosing ``while_loop``'s bound on it terminates the loop.  This folds the
# per-dimension ``add / floordiv / mod`` carry arithmetic into a single node so
# the bufferized graph stays readable instead of sprouting many scalar ops per
# loop step.
# ---------------------------------------------------------------------------
voyager_lib.define(
    "increment_indices(SymInt[] indices, SymInt[] ends) -> SymInt[]"
)


def _advance_indices(
    indices: Tuple[int, ...],
    ends: Tuple[int, ...],
) -> Tuple[int, ...]:
    out = list(indices)
    out[-1] = out[-1] + 1
    for d in range(len(out) - 1, 0, -1):
        out[d - 1] = out[d - 1] + out[d] // ends[d]
        out[d] = out[d] % ends[d]
    return tuple(out)


@impl(voyager_lib, "increment_indices", "CompositeExplicitAutograd")
def increment_indices(
    indices: Tuple[int, ...],
    ends: Tuple[int, ...],
) -> Tuple[int, ...]:
    return _advance_indices(indices, ends)


@torch.library.register_fake("voyager::increment_indices")
def _increment_indices_fake(
    indices: Tuple[int, ...],
    ends: Tuple[int, ...],
) -> Tuple[int, ...]:
    return _advance_indices(indices, ends)


# ---------------------------------------------------------------------------
# voyager.delinearize_index — recover a multi-dim tile index from a single
# linear index and a per-dimension ``basis`` (the tile counts), mirroring
# MLIR's ``affine.delinearize_index``.  A flattened (software-pipelined) loop
# carries just a *single* counter — a real ``for`` induction variable — and
# delinearizes it each iteration for addressing, instead of carrying the whole
# multi-dim index as loop state.  Row-major: ``linear = d0*(b1*…*bn) + … + dn``
# with ``0 <= di < basis[i]``.
# ---------------------------------------------------------------------------
voyager_lib.define(
    "delinearize_index(SymInt linear, SymInt[] basis) -> SymInt[]"
)


def _delinearize(linear: int, basis: Tuple[int, ...]) -> Tuple[int, ...]:
    out = [0] * len(basis)
    for d in range(len(basis) - 1, -1, -1):
        out[d] = linear % basis[d]
        linear = linear // basis[d]
    return tuple(out)


@impl(voyager_lib, "delinearize_index", "CompositeExplicitAutograd")
def delinearize_index(linear: int, basis: Tuple[int, ...]) -> Tuple[int, ...]:
    return _delinearize(linear, basis)


@torch.library.register_fake("voyager::delinearize_index")
def _delinearize_index_fake(
    linear: int, basis: Tuple[int, ...]
) -> Tuple[int, ...]:
    return _delinearize(linear, basis)


# ---------------------------------------------------------------------------
# voyager.commit — one asynchronous dispatch (a higher-order op).
#
# Unlike the primitives above, ``commit`` takes a *subgraph* (a traceable
# callable / ``GraphModule``), so it is a ``HigherOrderOperator`` (via
# ``BaseHOP``), not a schema-based ``torch.library`` op — exactly like
# ``torch.cond`` / ``torch.while_loop``.  It survives tracing as one
# ``call_function`` node whose first argument is the traced ``GraphModule`` it
# calls; it therefore lives in the ``higher_order`` namespace
# (``torch.ops.higher_order.commit``), not the ``voyager`` one.
#
# ``dependencies`` maps a unit (``UNITS``) to the ``(counter, threshold)``
# waits that unit's pass of the region checks before it starts; passes of one
# unit start in dispatch order, so a wait names only a cross-unit or copy
# dependency.  ``post`` is the counter the region's last pass adds 1 to.  The
# eager implementation runs the region at once: it asserts every wait holds
# (the ``async_wait`` oracle, which ShapeProp can disable), runs the
# subgraph, then adds the post.
#
# Public entry is the ``commit(subgraph, operands, dependencies, post)``
# wrapper below: ``operands`` is an explicit list (like ``torch.cond`` /
# ``while_loop``), so ``dependencies`` / ``post`` may be passed positionally.
# The HOP's own ``__call__`` must stay variadic — HOP dispatch re-enters it
# with the operands already flattened, so a list parameter there would break
# re-dispatch — hence the wrapper splats the list into it.
# ---------------------------------------------------------------------------
class AsyncOp(BaseHOP):
    def __init__(self) -> None:
        super().__init__("commit")

    def __call__(self, subgraph, *operands, dependencies=None, post=None):
        if not isinstance(
            subgraph, (torch.fx.GraphModule, FunctionWithNoFreeVars)
        ):
            subgraph = FunctionWithNoFreeVars(subgraph)
        return super().__call__(
            subgraph, *operands, dependencies=dependencies, post=post
        )

    def _call_CompositeExplicitAutograd(
        self, subgraph, *operands, dependencies=None, post=None
    ):
        # Eager / ShapeProp execution: check every wait, run the region,
        # then post.  Tracing (Fake / Proxy modes) runs the subgraph for
        # shapes only and leaves the counters untouched — BaseHOP's mode
        # impls ignore these kwargs.
        for unit, waits in (dependencies or {}).items():
            for counter, threshold in waits:
                _check_wait(counter, threshold, f"the {unit} pass")
        audited = _race_check is not None and isinstance(
            subgraph, torch.fx.GraphModule
        )
        if audited:
            accesses = _commit_accesses(subgraph, operands)
            waits = [
                (_race_check.key(c), int(t))
                for pairs in (dependencies or {}).values()
                for c, t in pairs
            ]
            name = (
                f"a commit ({type(subgraph).__name__}, "
                f"#{_race_check.seq + 1})"
            )
            for t, write in accesses:
                _race_check.access(name, t, write, waits)
                if write:
                    _race_check.before_write(t)
        # A check that skips the computation skips a region that returns
        # nothing, as it only writes its operands, once it has run on
        # operands of the same shapes: whatever fails on shapes alone fails
        # there.  A region run on a stale operand writes stale values.
        skipped = stale_operands = False
        if audited and not _race_check.computes:
            stale_operands = any(
                isinstance(o, torch.Tensor) and _race_check.is_stale(o)
                for o in operands
            )
            seen = _race_check.ran_before(subgraph, operands)
            skipped = seen and not subgraph.graph.output_node().args[0]
        try:
            out = () if skipped else subgraph(*operands)
        except Exception as error:
            if stale_operands:
                raise UncomputedRead(
                    "a commit's region fails on uncomputed values"
                ) from error
            raise
        if post is not None:
            post.add_(1)
        if audited:
            rc = _race_check
            rc.seq += 1
            rc.kind[rc.seq] = f"a commit ({type(subgraph).__name__})"
            if post is None:
                # Nothing can wait on a dispatch that posts nothing, so
                # whatever depends on it is reported as a race.
                producer = (rc.seq, None, 1, None, 0)
            else:
                producer = rc.producer(post, rc.key(post), waits)
            for t, write in accesses:
                rc.record(t, write, producer)
                if write and (skipped or stale_operands):
                    rc.mark_stale(t)
        return out


commit_hop = AsyncOp()


def _commit_accesses(subgraph, operands):
    """``[(tensor, writes)]`` for a commit's tensor operands: the ones its
    body stores into (an ``insert`` destination, a ``with_scratch``
    region) are written, the rest read."""
    phs = [n for n in subgraph.graph.nodes if n.op == "placeholder"]
    written = set()
    for n in subgraph.graph.nodes:
        if n.op != "call_function":
            continue
        if n.target is torch.ops.voyager.insert.default:
            written.add(n.args[1])
        elif n.target is scratch_hop:
            written.update(n.kwargs["scratch"].values())
    return [
        (t, ph in written)
        for ph, t in zip(phs, operands)
        if isinstance(t, torch.Tensor)
    ]


def commit(subgraph, operands, dependencies=None, post=None):
    """Dispatch ``subgraph(*operands)`` as one asynchronous region.

    Args:
        subgraph: The region's computation, a callable or ``GraphModule``.
        operands: Its tensor operands, an explicit list, splatted into the
            underlying ``commit_hop`` HOP (which survives tracing as a
            single ``call_function`` node over the traced subgraph).
        dependencies: ``{unit: [(counter, threshold), ...]}`` over
            ``UNITS``; a unit absent or empty waits nothing.
        post: The counter the region's last pass adds 1 to, or ``None``.

    Returns:
        ``subgraph(*operands)``.

    Raises:
        ValueError: ``dependencies`` names a unit outside ``UNITS``.
    """
    dependencies = {
        unit: list(waits) for unit, waits in (dependencies or {}).items()
    }
    unknown = set(dependencies) - set(UNITS)
    if unknown:
        raise ValueError(f"commit waits on unknown units {sorted(unknown)}")
    return commit_hop(subgraph, *operands, dependencies=dependencies, post=post)


# ---------------------------------------------------------------------------
# with_scratch — an op's computation beside the on-chip regions its backend
# kernel keeps that no FX node names (a higher-order op, like ``commit``).
#
# ``subgraph(*operands)`` is the op, bare or a fused group; ``scratch`` maps
# each region's name to its buffer.  Nothing reads or writes the regions in
# FX, so eager and ShapeProp run the subgraph alone; the node naming them is
# what tells memory planning to keep them live across the op and the emitter
# to hand them to it.
# ---------------------------------------------------------------------------
class ScratchOp(BaseHOP):
    def __init__(self) -> None:
        super().__init__("with_scratch")

    def __call__(self, subgraph, *operands, scratch):
        if not isinstance(
            subgraph, (torch.fx.GraphModule, FunctionWithNoFreeVars)
        ):
            subgraph = FunctionWithNoFreeVars(subgraph)
        return super().__call__(subgraph, *operands, scratch=scratch)


scratch_hop = ScratchOp()


def with_scratch(subgraph, operands, scratch):
    """Run ``subgraph(*operands)`` beside the regions ``scratch`` names.

    With no region it is the plain call, so an op whose backend keeps none
    traces exactly as it would unwrapped.  Otherwise it traces to one
    ``scratch_hop`` node over the traced subgraph; in a fused group the
    regions belong to its anchor.

    Args:
        subgraph: The op's computation, a callable or ``GraphModule``.
        operands: Its tensor operands, an explicit list.
        scratch: ``{name: buffer}``, one entry per region.

    Returns:
        ``subgraph(*operands)``.
    """
    if not scratch:
        return subgraph(*operands)
    return scratch_hop(subgraph, *operands, scratch=scratch)
