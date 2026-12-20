"""Which scratchpad banks a kernel's buffers take, and what a phase of its
step costs on them.

A scratchpad bank serves one beat a cycle, to one requester at a time, so
the beats of a phase's streams that land on one bank queue there; a
requester issues one request a cycle, however many banks its buffer
spans.  Every op model says what its step streams (``Stream``s grouped by
``Phase``: the GEMM's in ``cost/gemm.py``, a vector, GEMV, pool or untiled
array pass's in ``cost/pricing.py``, flash attention's in
``cost/attention.py``).  Its fit groups its buffers into banks by one rule
(``group_buffers``), and its cost prices a phase with ``phase_cycles``: the
largest of its units' own cycles, each stream's beats and the busiest
bank's beats.

A layout is ``{buffer: ((bank, share), ...)}``: each bank a buffer's bytes
touch, with the fraction of its bytes there, read off a ``Placement``
(``planned_bank_shares``).
"""

import bisect
import functools
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Stream:
    """One requester's beats on one buffer during a phase.

    Attributes:
        buffer: The key of the buffer it reads or writes in the layout; a
            key the layout does not hold places the stream on no bank.
        beats: Bank accesses it makes, one bank cycle each.
    """

    buffer: object
    beats: float


@dataclass(frozen=True)
class Phase:
    """A part of a step in which a fixed set of streams run together.

    Attributes:
        streams: Its ``Stream``s.
        unit_cycles: The cycles its slowest unit takes at its own rate,
            whatever the banks.
    """

    streams: tuple
    unit_cycles: float


def _byte_range_shares(start, size, bank_bytes):
    """``((bank, share), ...)`` of ``size`` bytes from byte ``start``: each
    bank the range touches, with its fraction of the bytes."""
    shares = []
    end = start + size
    for bank in range(int(start // bank_bytes), math.ceil(end / bank_bytes)):
        low = max(start, bank * bank_bytes)
        high = min(end, (bank + 1) * bank_bytes)
        shares.append((bank, (high - low) / size))
    return tuple(shares)


@functools.lru_cache(maxsize=65536)
def planned_bank_shares(groups, sizes, slots, bank_bytes, slot):
    """Which banks does each buffer take in slot ``slot`` when
    ``plan_memory`` lays out the bank groups ``groups``?

    Each group starts on a bank boundary of its own.  Its members lie back
    to back in group order in a slot region rounded up to whole banks, and
    the region repeats once per slot of the group's deepest member: a
    member of ``n`` slots is in region ``slot % n``, so a one-slot member
    stays in region 0.  A buffer of no bytes takes no bank.  Cached: the
    search asks for one placement's layouts under many mappings, so the
    returned layout is shared and must not be changed.

    Args:
        groups: ``Placement.groups``, each a tuple of buffer names.
        sizes: ``(name, bytes)`` of one slot of each buffer.
        slots: ``(name, slot count)`` of each buffer.
        bank_bytes: Bytes of a scratchpad bank.
        slot: The slot the pass runs in.

    Returns:
        ``{buffer: ((bank, share), ...)}``, each bank a ``(group index,
        bank from the group's first)`` pair, since groups never share a
        bank.
    """
    size_of, slots_of = dict(sizes), dict(slots)
    layout = {}
    for index, group in enumerate(groups):
        region = math.ceil(sum(size_of[n] for n in group) / bank_bytes)
        region_bytes = region * bank_bytes
        offset = 0
        for name in group:
            size = size_of[name]
            if size <= 0:
                continue
            start = offset + slot % slots_of.get(name, 1) * region_bytes
            layout[name] = tuple(
                ((index, bank), share)
                for bank, share in _byte_range_shares(start, size, bank_bytes)
            )
            offset += size
    return layout


@functools.lru_cache(maxsize=65536)
def slot_layouts(groups, sizes, slots, bank_bytes):
    """Which bank layouts does a pass meet over the slots of a placement?
    One per slot (``planned_bank_shares``) when some group holds members of
    different slot counts, which then meet in some slots only, else the
    first slot's alone, since every slot repeats it.  Cached: the search
    prices one placement under many mappings.

    Args:
        groups: ``Placement.groups``.
        sizes: ``(name, bytes)`` of one slot of each buffer.
        slots: ``(name, slot count)`` of each buffer.
        bank_bytes: Bytes of a scratchpad bank.

    Returns:
        A tuple of layouts, each ``{buffer: ((bank, share), ...)}``.
    """
    slots_of = dict(slots)
    depth = 1
    mixed = False
    for group in groups:
        counts = {slots_of.get(name, 1) for name in group}
        depth = max(depth, *counts)
        mixed |= len(counts) > 1
    slots_met = range(depth) if mixed else range(1)
    return tuple(
        planned_bank_shares(groups, sizes, slots, bank_bytes, slot)
        for slot in slots_met
    )


def bank_loads(streams, shares):
    """How many beats does each bank serve when ``streams`` run over the
    layout ``shares``?  Each stream's beats spread over its buffer's banks
    by share, summed in layout order.

    Returns:
        ``{bank: beats}``.
    """
    beats = {}
    for stream in streams:
        beats[stream.buffer] = beats.get(stream.buffer, 0) + stream.beats
    loads = {}
    for buffer, pairs in shares.items():
        count = beats.get(buffer, 0)
        for bank, share in pairs:
            loads[bank] = loads.get(bank, 0) + count * share
    return loads


def phase_cycles(phase, shares):
    """How many cycles does ``phase`` take on the bank layout ``shares``?

    The largest of its units' own cycles, each stream's beats (a requester
    issues one request a cycle, however many banks its buffer spans) and
    the busiest bank's beats (a bank serves one beat a cycle): a stream
    sharing a bank loses a cycle for every beat another stream takes on it
    once the bank has no idle cycle left.

    Args:
        phase: The ``Phase``.
        shares: The layout, ``{buffer: ((bank, share), ...)}``; ``None``
            when nothing shares a bank, so only the streams' own beats
            count.
    """
    loads = bank_loads(phase.streams, shares) if shares else {}
    return max(
        [
            phase.unit_cycles,
            *(stream.beats for stream in phase.streams),
            *loads.values(),
        ]
    )


@dataclass(frozen=True)
class PhaseLoad:
    """What one phase of a kernel asks of the banks, as the grouping counts
    it.

    Attributes:
        own: The cycles the phase takes whatever the banks: its units' own
            and each stream's beats (``phase_cycles`` on no layout).
        runs: How many times the kernel's sweep runs it.
        beats: Each buffer's beats in it, its streams' summed.
    """

    own: float
    runs: int
    beats: dict


def phase_loads(phases):
    """What does each ``(Phase, runs)`` pair of ``phases`` ask of the
    banks (its ``PhaseLoad``)?"""
    loads = []
    for phase, runs in phases:
        beats = {}
        for stream in phase.streams:
            beats[stream.buffer] = beats.get(stream.buffer, 0.0) + stream.beats
        loads.append(PhaseLoad(phase_cycles(phase, None), runs, beats))
    return tuple(loads)


# Decimals a merge's added cycles keep before merges are compared: far
# finer than a cycle, coarser than the float error of summing phase prices.
MERGE_PRICE_DIGITS = 6


@dataclass(frozen=True)
class _Group:
    """A bank group while ``group_buffers`` merges.

    Attributes:
        names: Its buffers' names, in buffer order.
        size: Bytes of one slot of all of them.
        slots: Slots of its deepest member.
        banks: Banks it takes.
        load: Its members' beats summed, one sum per kernel phase.
    """

    names: tuple
    size: int
    slots: int
    banks: int
    load: tuple


def _added_cycles(first, second, own, runs):
    """How many cycles does merging bank groups ``first`` and ``second``
    add to the kernel?  In each phase, the two groups' beats beyond the
    larger of the phase's own cycles (``own``) and either group's beats
    alone, times the phase's ``runs``."""
    added = 0.0
    for a, b, floor, count in zip(first.load, second.load, own, runs):
        excess = a + b - max(floor, a, b)
        if excess > 0:
            added += count * excess
    return added


def _held_by_depth(buffers):
    """Per slot depth k from 1 to the deepest buffer's slots, the bytes of
    one slot of every buffer of ``buffers`` (``group_buffers``') with k or
    more slots."""
    deepest = max(slots for _, _, slots in buffers)
    return [
        sum(size for _, size, slots in buffers if slots >= depth)
        for depth in range(1, deepest + 1)
    ]


def fewest_banks(held, bank_bytes):
    """The fewest banks any bank grouping of a kernel's buffers takes, from
    ``held``, per slot depth k from 1, the bytes of one slot of the buffers
    with k or more slots (``_held_by_depth``).

    A group of ``s`` slots takes ``s`` rounds of whole banks, each holding
    its bytes.  Its k-th rounds, over every group of k or more slots, hold
    every buffer of k or more slots, so no grouping takes fewer banks than
    those buffers' bytes in whole banks, summed over k.
    """
    return sum(math.ceil(size / bank_bytes) for size in held)


class OneSlotRoom:
    """Which of a kernel's ping-ponged buffers, dropped to one slot, may
    let the kernel fit the banks (``grid.one_slot_placements``): a set
    whose grouping takes more than the banks under every grouping
    (``fewest_banks``) is ruled out before it is grouped, and so is every
    set of a size when even the largest buffers of each slot depth dropped
    together leave too many.

    Args:
        buffers: ``(name, bytes of one slot, slots)`` of each buffer, at its
            slots before any is dropped.
        banks: The usable banks.
        bank_bytes: Bytes of a scratchpad bank.
    """

    def __init__(self, buffers, banks, bank_bytes):
        self.banks = banks
        self.bank_bytes = bank_bytes
        self._held = _held_by_depth(buffers)
        self._size = {name: size for name, size, _ in buffers}
        self._slots = {name: slots for name, _, slots in buffers}

    def fits(self, dropped):
        """Whether the buffers may fit with those named ``dropped`` at one
        slot."""
        held = list(self._held)
        for name in dropped:
            for depth in range(1, self._slots[name]):
                held[depth] -= self._size[name]
        return fewest_banks(held, self.bank_bytes) <= self.banks

    def fits_any(self, names, count):
        """Whether the buffers may fit with some ``count`` of ``names`` at
        one slot: each depth is lowered by its ``count`` largest buffers
        among ``names``, a bound no set of ``count`` lowers further."""
        held = list(self._held)
        for depth in range(1, len(held)):
            largest = sorted(
                (
                    self._size[name]
                    for name in names
                    if self._slots[name] > depth
                ),
                reverse=True,
            )
            held[depth] -= sum(largest[:count])
        return fewest_banks(held, self.bank_bytes) <= self.banks


def group_banks(members, bank_bytes):
    """How many banks does a bank group take, laid out as ``plan_memory``
    lays it: its members side by side in a slot region of whole banks, the
    region repeated once per slot of its deepest member, and a fetch that
    reads past a member's last slot (``pricing.window_read_tails``) running
    on into the banks it reaches.

    Args:
        members: ``(bytes of one slot, slots, bytes read past the last
            slot)`` of each member, in layout order.
        bank_bytes: Bytes of a scratchpad bank.
    """
    region = math.ceil(sum(size for size, _, _ in members) / bank_bytes)
    depth = max(slots for _, slots, _ in members)
    end = offset = 0
    for size, slots, tail in members:
        offset += size
        end = max(end, (slots - 1) * region * bank_bytes + offset + tail)
    return max(depth * region, math.ceil(end / bank_bytes))


def group_buffers(buffers, kernel_loads, banks, bank_bytes, tails):
    """How are a kernel's ``buffers`` grouped into scratchpad banks, and how
    many of the merges that grouped them cost cycles?

    Each buffer starts in a group of its own.  A group takes whole banks:
    its bytes rounded up to the bank size, once per slot of its deepest
    member, and the banks a read past a member's last slot reaches, as
    ``plan_memory`` lays it out (``group_banks``).  While the groups need more
    than ``banks``, two merge: of the merges that lower the bank count (any
    merge when none does), the one that adds the fewest cycles
    (``_added_cycles``), then the one leaving the fewest banks, then the
    fewest bytes, then the first in buffer order.  A group's load in a
    phase is its members' beats summed, as if one bank served the group.

    That greedy order can end where no grouping of its groups fits though
    another grouping of the buffers would: a merge into a deeper group gives
    the shallower members its slots.  The merge then runs again from each
    buffer alone, with a group joining one of more slots only into that
    group's spare bytes, and, when that order ends above the banks too,
    once more by bank count alone, its cycles left to the price: every
    merge of that last order counts as costly.

    Args:
        buffers: ``(name, bytes of one slot, slots)`` of each buffer, in
            layout order.
        kernel_loads: Returns the ``PhaseLoad`` of each phase of the
            kernel's sweep, called only when a merge is needed. Pass
            ``None`` to test only the final, load-independent order. Its
            success proves a fit for any loads. Its failure is inconclusive.
        banks: The usable banks.
        bank_bytes: Bytes of a scratchpad bank.
        tails: The bytes a fetch reads past each buffer's last slot, by
            name, of the buffers read past (``pricing.window_read_tails``).

    Returns:
        ``(groups, costly merges)``: each group a tuple of buffer names in
        buffer order, and how many merges added cycles.  ``None`` when no
        merge order fits the buffers in the banks.
    """
    members = tuple(
        (size, slots, tails.get(name, 0)) for name, size, slots in buffers
    )
    if any(tails.values()):
        needed = sum(group_banks((member,), bank_bytes) for member in members)
    else:
        needed = sum(
            math.ceil(size / bank_bytes) * slots for size, slots, _ in members
        )
    if needed <= banks:
        return tuple((name,) for name, _, _ in buffers), 0
    # Every merge order ends above the banks when every grouping does.
    if fewest_banks(_held_by_depth(buffers), bank_bytes) > banks:
        return None
    # Repeated layers and L1 splits can present the same placement
    # problem. Only the buffers' positions matter to the merge order.
    order = tuple(name for name, _, _ in buffers)
    phases = None
    if kernel_loads is not None:
        phases = tuple(
            (load.own, load.runs, tuple(load.beats.get(n, 0.0) for n in order))
            for load in kernel_loads()
        )
    result = _group_indices(members, phases, needed, banks, bank_bytes)
    if result is None:
        return None
    groups, costly = result
    return tuple(tuple(order[i] for i in group) for group in groups), costly


@functools.lru_cache(maxsize=4096)
def _group_indices(members, phases, needed, banks, bank_bytes):
    """Run the ordered merges on buffer indices, including read tails."""
    if phases is not None:
        for deepening in (True, False):
            found = _merged(
                members, phases, needed, banks, bank_bytes, deepening
            )
            if found is not None:
                return found
    # The last order prices no merge -- one phase, no beats -- so none of
    # its merges is known to be free.
    found = _merged(members, (), needed, banks, bank_bytes, False)
    if found is None:
        return None
    groups, _ = found
    return groups, len(members) - len(groups)


def _merged(members, phases, needed, banks, bank_bytes, deepening):
    """Where does ``group_buffers``' merge order end, from each buffer
    alone needing ``needed`` banks, over ``phases``?

    Args:
        members: Each buffer's ``group_banks`` member, in buffer order.
        phases: Own cycles, runs and beats in buffer order for each phase.
        needed: The banks the buffers take alone.
        banks: The usable banks.
        bank_bytes: Bytes of a scratchpad bank.
        deepening: A group may merge with one of more slots beyond that
            group's spare bytes.

    Returns:
        ``(groups, costly merges)``, or ``None`` when the order ends above
        ``banks``.
    """
    # Without read tails, every byte of every member fits inside one
    # slot region. The order only matters when committing a merge.
    has_tail = any(tail for _, _, tail in members)
    own = [phase[0] for phase in phases]
    runs = [phase[1] for phase in phases]

    def group(names, size, slots, load):
        banks_taken = (
            group_banks([members[n] for n in names], bank_bytes)
            if has_tail
            else math.ceil(size / bank_bytes) * slots
        )
        return _Group(names, size, slots, banks_taken, load)

    # Each group keeps the position of its first buffer, so the groups
    # stay in buffer order by it.
    groups = {
        index: group(
            (index,),
            size,
            slots,
            tuple(beats[index] for _, _, beats in phases),
        )
        for index, (size, slots, _) in enumerate(members)
    }

    def candidate(first, second):
        # A merge's place in the order of every key but its added cycles:
        # most banks saved, fewest bytes, first in buffer order; ``None``
        # for a merge not allowed.
        a, b = groups[first], groups[second]
        deeper = a if a.slots > b.slots else b
        if has_tail:
            names = sorted(a.names + b.names)
            merged = group_banks([members[n] for n in names], bank_bytes)
        else:
            merged = math.ceil((a.size + b.size) / bank_bytes) * deeper.slots
        if not deepening and a.slots != b.slots and merged > deeper.banks:
            return None
        return (merged - a.banks - b.banks, a.size + b.size, first, second)

    # The candidate merges in that order, and each one's added cycles once
    # priced: both depend on the pair's two groups only, so they are kept
    # until one of the two merges.
    candidates = []
    for first in groups:
        for second in groups:
            if first < second:
                found = candidate(first, second)
                if found is not None:
                    candidates.append(found)
    candidates.sort()
    added_of = {}
    costly = 0
    while needed > banks:
        if not candidates:
            return None
        # Merges that lower the bank count come first; when there are
        # any, only they compete.
        lowering = candidates[0][0] < 0
        # Added cycles are never negative, so the first free merge in the
        # order is the best: merges are priced in order until one is free.
        best = None
        for lost, _, first, second in candidates:
            if lowering and lost >= 0:
                break
            if (first, second) not in added_of:
                added_of[first, second] = round(
                    _added_cycles(groups[first], groups[second], own, runs),
                    MERGE_PRICE_DIGITS,
                )
            cost = added_of[first, second]
            if best is None or cost < best[0]:
                best = cost, lost, first, second
            if cost == 0:
                break
        cost, lost, first, second = best
        a, b = groups[first], groups.pop(second)
        groups[first] = group(
            tuple(sorted(a.names + b.names)),
            a.size + b.size,
            max(a.slots, b.slots),
            tuple(x + y for x, y in zip(a.load, b.load)),
        )
        merged = (first, second)
        candidates = [
            c for c in candidates if c[2] not in merged and c[3] not in merged
        ]
        for other in groups:
            if other != first:
                pair = (first, other) if first < other else (other, first)
                added_of.pop(pair, None)
                found = candidate(*pair)
                if found is not None:
                    bisect.insort(candidates, found)
        needed += lost
        costly += cost > 0
    return tuple(g.names for g in groups.values()), costly
