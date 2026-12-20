"""Chrome / Perfetto trace export (``chrome://tracing`` JSON).

Emits every walked event: each compute pass on its unit's track -- Matrix
(systolic array), MVM (matrix-vector unit), SpMM, Vector -- the DRAM
interface on another, control (waits) on another.  Every slice's ``args``
carry its record's stamps (``ready``, ``start``, ``end``, ``done``, ...)
and name the part of the pass it draws (``phase``); its name says it too.

A matrix-class pass is drawn as its parts:

* ``<op> fill``: its ``buffer_fill``, from its ready R (the start signal)
  to R + fill, on the unit's fill track (``Matrix fill``): a warm pass's
  fill overlaps the previous pass's compute.
* ``<op> steady``: its compute, one slice from its compute start S to its
  compute end E on the unit's track, a hold for its riding vector half
  included; the hold is in its args (``hold_from``, ``hold_to``,
  ``hold_cycles``, ``None`` when it never held).
* ``<op> skew`` and ``<op> drain``: its tail, from E to E + skew and on to
  its done D, on the unit's tail track (``Matrix tail``), since it
  overlaps the next pass's compute.

A fused op's riding vector half is on the Vector track, marked
``riding``: ``<op> riding wait``, from its riding start (the vector unit's
start signal) to its riding compute start (the first output row's
arrival), the vector unit held idle by the half; then ``<op> riding`` to
its riding done.  Both carry their matrix pass's stamps (``matrix_*``
args).  Parts that overlap on one track -- two fills, two tails -- open
one more track of that kind, because a track draws overlapping slices as a
stack.  A folded steady state -- iterations the walk skipped as repeats of
the period before them -- appears as one slice on the Control track
spanning the skipped time, so the trace stays readable at any trip count.
Time is in cycles (the trace ``ts``/``dur`` unit is arbitrary).
"""

import itertools
import json
from typing import Dict, List, Optional

from voyager_compiler.estimator.model import (
    MATRIX_LANES,
    ScheduleResult,
    TimingRecord,
)

_TID = {"mma": 0, "vector": 1, "dram": 2, "control": 3, "mvm": 4, "spmm": 5}
_TRACK = {
    0: "Matrix",
    1: "Vector",
    2: "DRAM",
    3: "Control",
    4: "MVM",
    5: "SpMM",
}


def _slice(
    r: TimingRecord,
    tid: int,
    part: str,
    ts,
    end,
    matrix: Optional[TimingRecord] = None,
):
    """One ``X`` slice of record ``r`` from ``ts`` to ``end`` on track
    ``tid``, named after the node and ``part`` (also its ``phase``), with
    the record's stamps in its args, and the stamps of the matrix-class
    pass ``r`` rides when ``matrix`` is given."""
    hold_from, hold_to = r.stalled if r.stalled else (None, None)
    args = {
        "eid": r.eid,
        "kind": r.kind,
        "kernel": r.kernel,
        "bytes": r.bytes,
        "is_read": r.is_read,
        "iteration": list(r.iteration_path),
        "ready": r.ready,
        "start": r.start,
        "end": r.end,
        "done": r.done,
        "rides": r.rides,
        "compute_start": r.compute_start,
        "fill": r.fill,
        "skew": r.skew,
        "hold_from": hold_from,
        "hold_to": hold_to,
        "hold_cycles": None if r.stalled is None else hold_to - hold_from,
        "phase": part,
    }
    if matrix is not None:
        args.update(
            {
                "matrix_eid": matrix.eid,
                "matrix_ready": matrix.ready,
                "matrix_start": matrix.start,
                "matrix_end": matrix.end,
                "matrix_done": matrix.done,
            }
        )
    return {
        "name": f"{r.node_name} {r.iteration_path} {part}",
        "cat": r.kind,
        "ph": "X",
        "ts": ts,
        "dur": max(0, end - ts),
        "pid": 0,
        "tid": tid,
        "args": args,
    }


def _riding_slices(r: TimingRecord, tid: int, matrix) -> List[dict]:
    """A riding vector half: its ``riding wait``, from its start to its
    compute start (none when they coincide), then its ``riding`` slice to
    its done, each carrying ``matrix``'s stamps."""
    slices = []
    if r.compute_start > r.start:
        slices.append(
            _slice(r, tid, "riding wait", r.start, r.compute_start, matrix)
        )
    slices.append(_slice(r, tid, "riding", r.compute_start, r.end, matrix))
    return slices


def _fill_parts(r: TimingRecord):
    """A matrix-class pass's fill: ``[(from, to, part)]``, empty when it
    has none."""
    if r.fill <= 0:
        return []
    return [(r.ready, r.ready + r.fill, "fill")]


def _tail_parts(r: TimingRecord):
    """A matrix-class pass's tail, its skew and then its drain: ``[(from,
    to, part)]``, each left out when empty."""
    skew_end = r.end + r.skew
    parts = [(r.end, skew_end, "skew"), (skew_end, r.done, "drain")]
    return [part for part in parts if part[1] > part[0]]


def _stacked_slices(passes, lane: str, kind: str, parts_of, tracks: dict):
    """The ``kind`` parts (``parts_of(record)``) of ``lane``'s passes, each
    pass's on the first of the lane's ``kind`` tracks free by its first
    part's start, a new track opened when none is; ``tracks`` (tid ->
    name) gains every track opened."""
    slices = []
    track_free = []  # (tid, the cycle its last part ends)
    placed = [(parts_of(r), r) for r in passes]
    for parts, r in sorted(
        ((parts, r) for parts, r in placed if parts), key=lambda p: p[0][0]
    ):
        first, last = parts[0][0], parts[-1][1]
        slot = next(
            (i for i, (_, free) in enumerate(track_free) if free <= first),
            None,
        )
        if slot is None:
            tid = max(tracks) + 1
            count = len(track_free) + 1
            suffix = "" if count == 1 else f" {count}"
            tracks[tid] = f"{_TRACK[_TID[lane]]} {kind}{suffix}"
            track_free.append((tid, last))
        else:
            tid = track_free[slot][0]
            track_free[slot] = (tid, last)
        slices.extend((r, tid, part, ts, end) for ts, end, part in parts)
    return slices


def _trace_events(result):
    """Yield the trace in file order, with all track names first."""
    tracks = dict(_TRACK)
    matrix_passes = {lane: [] for lane in MATRIX_LANES}
    # Determine the tracks before expanding records into slice dicts.
    for r in result.records:
        if r.kind == "compute":
            for lane in r.resource:
                if lane in MATRIX_LANES:
                    matrix_passes[lane].append(r)
    stacked = []
    for lane, passes in matrix_passes.items():
        stacked.extend(
            _stacked_slices(passes, lane, "fill", _fill_parts, tracks)
        )
        stacked.extend(
            _stacked_slices(passes, lane, "tail", _tail_parts, tracks)
        )
    for tid, name in tracks.items():
        yield {
            "name": "thread_name",
            "ph": "M",
            "pid": 0,
            "tid": tid,
            "args": {"name": name},
        }
    rides = {r.rides_on for r in result.records if r.rides}
    by_eid = {r.eid: r for r in result.records if r.eid in rides}
    for r in result.records:
        for lane in r.resource:
            tid = _TID[lane]
            if lane in MATRIX_LANES and r.kind == "compute":
                yield _slice(r, tid, "steady", r.start, r.end)
            elif r.rides:
                yield from _riding_slices(r, tid, by_eid.get(r.rides_on))
            else:
                yield _slice(r, tid, r.kind, r.start, r.end)
    for args in stacked:
        yield _slice(*args)
    for s in result.skips:
        yield {
            "name": f"{s.kernel} x{s.repeats} periods folded",
            "cat": "fold",
            "ph": "X",
            "ts": s.start,
            "dur": s.end - s.start,
            "pid": 0,
            "tid": _TID["control"],
            "args": {
                "kernel": s.kernel,
                "first_step": s.first_step,
                "iterations": s.iterations,
                "period": s.period,
                "repeats": s.repeats,
                "cycles_per_period": s.shift,
            },
        }


def perfetto_dict(result: ScheduleResult) -> Dict:
    """The trace as a Chrome trace dict, including fill and tail tracks."""
    return {"traceEvents": list(_trace_events(result)), "displayTimeUnit": "ns"}


def write_perfetto(result: ScheduleResult, path: str) -> str:
    """Write the trace JSON to ``path`` (open it in ``chrome://tracing`` or
    ``ui.perfetto.dev``) and return the path."""
    with open(path, "w") as f:
        # The C encoder used by dumps can serialize a whole batch at once.
        # Keep the default dict and list separators, including between
        # batches, without constructing the multi-GB trace in memory.
        f.write('{"traceEvents": [')
        events = _trace_events(result)
        separator = ""
        while batch := list(itertools.islice(events, 1024)):
            f.write(separator)
            f.write(json.dumps(batch)[1:-1])
            separator = ", "
        f.write('], "displayTimeUnit": "ns"}')
    return path
