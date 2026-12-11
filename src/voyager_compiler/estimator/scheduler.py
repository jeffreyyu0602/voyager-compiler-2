"""The resource/timing state machine.

Each unit -- the systolic array (``mma``), the matrix-vector unit (``mvm``),
the SpMM unit (``spmm``), the vector unit and DRAM -- has its own timeline.
A compute runs as the passes its price names (``PassTerms.engine``,
``vector``): a matrix-class pass on its engine, a vector pass, or both
(a fused GEMM / conv, whose tail runs on the VU).  Each pass is stamped on
its unit's timeline: ready ``R`` when its waits hold (the waits its commit
lists under its pass's unit), compute start ``S = max(R + fill, the unit's
previous compute end)``, compute end ``E = S + span`` and done ``D = E +
tail``, with ``OpInfo.pass_terms``.  A warm pass thus follows its
predecessor at the span, and a cold one starts ``fill`` after it is ready.
A fused op's vector pass rides its matrix-class pass: its riding start
(the vector unit's start signal) is the later of its ready and the vector
unit's free time, and the vector unit is held by it from there.  The unit
(its ``PassTerms``) runs a lead ahead -- on the systolic array, row feeds
of one output block (an L1 tile, or a grid-tiled pass's rows up to a bank)
per accumulator bank; on the matrix-vector unit, the output blocks its
output path holds -- and then holds until the riding start, so its compute
end moves out by the hold.  The riding half computes from the first
finished output row -- S + skew + the block's time when it is parked,
all but its last reduction sweep's on the direct path, one output block
on the matrix-vector unit -- or its riding start when later, runs its
own vector-unit work from there and is done no earlier than the matrix
done.  A half riding an SpMM correction has no
length, starts no earlier than the matrix start and is done with its
matrix pass.  The op posts at the done of its last pass, the vector pass
when it has one.  Whether a compute
advances the **program clock** depends on how it is dispatched:

* **synchronous**: advances the program clock, so it serializes and forms the
  clock the waits reconcile against.
* **asynchronous** (dispatched inside a ``voyager.commit``): occupies its
  unit(s) but does **not** advance the program clock, so it runs while the clock
  moves on other units; the commit adds its completion to its counter,
  exactly as a copy does.  Two passes on the same unit still
  serialize their compute (``*_free``, the unit's last compute end), while
  one pass's tail overlaps the next pass's compute.

A copy (``async_load`` / ``async_store``) *is* asynchronous: it occupies
DRAM for its transfer without advancing the program clock, so a prefetch
overlaps compute.  A counter is the list of completion cycles of what has
been added to it, in order; a wait for ``counter >= threshold`` resolves at
the ``threshold``-th of them, whether that post came from a DMA or an async
compute.  ``async_wait`` blocks the program clock until its wait resolves;
a commit's passes wait per unit before they start.  A post carries its
pass's done.

The CPU configures in program order, the program clock moving by the
cycles it takes: a dispatch's sync commands, then its passes' records, each
pass starting once its own is in (``_configure``).  A record goes in through
its unit's params path, which holds ``held_passes`` passes that have not
taken their start handshake: past the words the path still takes
(``record_write_cycles``), the CPU waits for the oldest of them to take it.
A copy's request costs the CPU nothing.

Every timestamp the machine holds -- the clocks, the unit-free cycles, the
posted completions and the parked commits' floors -- is exposed by
``snapshot``, so the loop walker can compare the state after two iterations
(``snapshot_recipe``) and, when one is the other advanced by a period,
advance the whole state by any number of periods at once
(``advance_snapshot`` + ``load_snapshot``) without walking the iterations in
between.  While ``trace`` is a list, every event also appends a
time-invariant tuple to it (its times relative to ``trace_base``), which is
how the walker recognises a repeating iteration.
"""

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from voyager_compiler.backend.voyager.cost.pricing import (
    CPU_SYNC_COMMAND_CYCLES,
    CPU_VECTOR_PASS_CYCLES,
    held_passes,
    record_write_cycles,
)
from voyager_compiler.codegen.bufferize.ops import UNITS
from voyager_compiler.estimator.cost import op_info
from voyager_compiler.estimator.dram import DmaPrice, DramPricer
from voyager_compiler.estimator.model import (
    COMPUTE_UNITS,
    MATRIX_LANES,
    LoopSkip,
    LoopStats,
    OpInfo,
    TimingRecord,
)
from voyager_compiler.hardware_config import AcceleratorConfig, dram_cycles

# Trace entry tags.
T_COMPUTE = 1
T_DMA = 2
T_POST = 3
T_COMMIT = 5
T_WAIT = 6
T_PARAMS = 9
# The units a commit lists its waits under: a matrix-class pass waits on the
# first, a vector pass on the second.
_MATRIX, _VECTOR = UNITS
# A params-queue entry no pass has filled yet.
_NO_HANDSHAKE = -1


@dataclass
class _PendingCommit:
    """A committed op parked until every one of its ``waits`` -- ``(unit,
    counter, threshold)`` -- holds.  ``run`` walks its body (and adds to its
    counter) once that happens; ``floors[unit]`` is the running max of the
    cycle the program issued it at and the completion cycles the unit's
    resolved waits named, which that unit's passes start no earlier than.
    ``lanes`` counts the passes it dispatched to each unit, and
    ``handshakes`` lists, once it has run, the cycles they took their start
    handshakes at, per unit."""

    node: object
    waits: list
    floors: dict
    run: object
    lanes: dict
    handshakes: dict = field(default_factory=dict)


@dataclass
class Checkpoint:
    """A copy of everything ``ResourceState.restore`` puts back."""

    clocks: tuple
    counter_posts: dict
    posts: dict
    commits: list
    flags: tuple
    counts: tuple
    bytes: tuple
    loop_stats: dict


class ResourceState:
    def __init__(self, cost: AcceleratorConfig, calibration=None):
        self.cost = cost
        self.calibration = calibration
        self.now = 0
        # Each compute unit's last compute end.
        self.mma_free = 0
        self.mvm_free = 0
        self.vector_free = 0
        self.dram_free = 0
        # Each matrix-class unit's last compute start, which its next pass's
        # start handshake follows: these units take a pass's start
        # handshake while their previous pass still runs, popping its
        # parameters once every module has taken the previous pass's, then
        # raising start when its waits hold (``send_params`` in
        # ``MatrixUnit``, ``MatrixVectorUnit`` and ``SpMMUnit``).
        self.lane_starts = {lane: 0 for lane in MATRIX_LANES}
        # Each unit's params path: the start handshakes of the last
        # ``held_passes`` passes dispatched to it that have run, oldest
        # first (``_releases``).
        self.handshakes = {
            lane: [_NO_HANDSHAKE] * held_passes(lane) for lane in COMPUTE_UNITS
        }
        # While a committed body runs: the start handshakes of its passes,
        # per unit.
        self.commit_handshakes: Dict[str, List[int]] = {}
        # --dram_sim: DRAMSim3 prices the DMAs, and their totals add up here.
        self.dram = (
            DramPricer(cost.dram_sim, cost.frequency) if cost.dram_sim else None
        )
        self.dram_energy_pj = 0.0
        self.dram_standby_pj = 0.0
        self.dram_requests = 0
        self.dram_row_hits = 0
        self.cur_loop = -1  # id() of the while_loop currently being walked
        self.cur_kernel = ""  # the bufferized nest being walked
        self.kernel_groups: Dict[str, str] = {}
        self.launched: set = set()  # kernels charged their launch overhead
        self.loop_stats: Dict[int, LoopStats] = {}  # id(loop) -> stats
        self.read_bytes = 0
        self.write_bytes = 0
        # DRAM traffic (read + write) bucketed by tensor role.
        self.cat_bytes = {"weight": 0, "activation": 0, "kv": 0}
        self.records: List[TimingRecord] = []
        self.skips: List[LoopSkip] = []
        self.ops: Dict[int, OpInfo] = {}  # id(node) -> OpInfo
        self._op_names: set = set()
        # kernel -> how many of its ops get_op has numbered (the next slot)
        self._kernel_slots: Dict[str, int] = {}
        # counter -> the completion cycles of its posts, in order
        self.counter_posts: Dict[object, List[int]] = {}
        # id(async compute node) -> its end, handed to the following insert
        # so it can post the counter
        self.pending_post: Dict[int, int] = {}
        # committed (async) ops parked until their waits hold; each runs
        # (walks its body) only then.  See register_commit.
        self.pending_commits: List[_PendingCommit] = []
        self._resolving = False
        # set while a committed body is being walked: its ops floor their
        # start on commit_now (seeded to the issue cycle, advanced by each
        # body op) and on commit_floors[unit] (the cycle the unit's waits
        # resolved at), and occupy their unit(s) without advancing the
        # program clock.
        self.in_commit = False
        self.commit_now = 0
        self.commit_floors: Dict[str, int] = {}
        self.last_commit_node = None
        self.trace: Optional[list] = None
        self.trace_base = 0

    def _eid(self) -> int:
        return len(self.records)

    def clock(self) -> int:
        """The clock a loop iteration is measured against: the program clock,
        or the commit clock while a committed body is being walked."""
        return self.commit_now if self.in_commit else self.now

    def get_op(self, node) -> OpInfo:
        """Memoize one ``OpInfo`` per static compute node (keyed by identity, so
        same-named nodes in different loop bodies stay distinct), numbered by
        its ``slot`` within the kernel before calibration prices it."""
        key = id(node)
        op = self.ops.get(key)
        if op is None:
            op = op_info(node, self.cost)
            name = op.key
            i = 2
            while op.key in self._op_names:
                op.key = f"{name}#{i}"
                i += 1
            self._op_names.add(op.key)
            op.kernel = self.cur_kernel
            slot = self._kernel_slots.get(self.cur_kernel, 0)
            op.slot = slot
            self._kernel_slots[self.cur_kernel] = slot + 1
            if self.calibration is not None:
                self.calibration.apply(
                    op, self.kernel_groups.get(self.cur_kernel)
                )
            self.ops[key] = op
        return op

    # -- event kinds --------------------------------------------------------

    def _ready(self, queue: str) -> int:
        """The cycle a pass whose waits are listed under ``queue`` is ready:
        its issue and those waits (committed), or the program clock."""
        if self.in_commit:
            return max(self.commit_now, self.commit_floors[queue])
        return self.now

    def cpu_op(self, node, cycles: int, path) -> int:
        """The control CPU computes ``node`` itself in ``cycles``: it holds
        the CPU (``_block_cpu``), so every later dispatch and DMA waits
        behind it.  Returns the clock."""
        return self._block_cpu(node, self.clock() + cycles, path, "cpu_op")

    def _block_cpu(self, node, until: int, path, kind="params_wait") -> int:
        """Hold the CPU at ``node`` until cycle ``until`` when that is later
        than its clock, recorded as a ``kind`` event on the control lane: a
        ``params_wait``, or the CPU's own ``cpu_op``; return the clock."""
        issued = self.clock()
        if until <= issued:
            return issued
        self.records.append(
            TimingRecord(
                eid=self._eid(),
                node_name=node.name,
                kind=kind,
                resource=("control",),
                start=issued,
                end=until,
                iteration_path=tuple(path),
                loop_uid=self.cur_loop,
                kernel=self.cur_kernel,
            )
        )
        if self.in_commit:
            self.commit_now = until
        else:
            self.now = until
        if self.trace is not None:
            base = self.trace_base
            self.trace.append((T_PARAMS, id(node), issued - base, until - base))
        return until

    def _releases(self, node, lanes) -> dict:
        """When may the CPU write past the free part of ``node``'s first
        record on each of its units, ``lanes`` (``{unit: passes}``)?  At
        the start handshake of the oldest pass the unit's params path holds
        (``held_passes``); a parked commit's passes count as held, not
        started.

        Raises:
            ValueError: The path holds that many passes of parked commits,
                which only a later program event can start: the emitted
                schedule would deadlock on the params path.
        """
        releases = {}
        for lane in lanes:
            held = held_passes(lane)
            parked = sum(pc.lanes.get(lane, 0) for pc in self.pending_commits)
            if parked >= held:
                raise ValueError(
                    f"{node.name}: its dispatch to the {lane} unit blocks "
                    f"behind {parked} passes of parked commits, a params "
                    f"path holding {held}; their waits are posted only later "
                    f"in program order, so the emitted schedule would "
                    f"deadlock"
                )
            releases[lane] = self.handshakes[lane][parked - held]
        return releases

    def _write_record(self, node, lane, release, path) -> int:
        """Hold the CPU while it writes one pass's record to ``lane``: the
        free part (``record_write_cycles``), a ``params_wait`` until
        ``release`` when that is later, then the rest.  Returns the cycle
        the record is in."""
        free, rest = record_write_cycles(lane)
        self._block_cpu(node, self.clock() + free, path, "configure")
        self._block_cpu(node, release, path)
        return self._block_cpu(node, self.clock() + rest, path, "configure")

    def _configure(self, node, lanes, sync_commands, path) -> dict:
        """When can each unit's pass of ``node`` start?  The CPU writes its
        ``sync_commands`` waits and post, then each matrix-class pass's
        record and each vector pass's record (``_write_record``), a wait and
        a post between two of a vector-only op's records; a pass starts once
        its own record is in.  Only the first record on a unit waits on its
        params path here: an op's later internal passes wait on its own
        earlier ones (``_write_own_passes``).  Returns the cycle per unit of
        ``UNITS``."""
        syncs = sync_commands * CPU_SYNC_COMMAND_CYCLES
        self._block_cpu(node, self.clock() + syncs, path, "configure")
        releases = self._releases(node, lanes)
        for lane, passes in lanes.items():
            if lane in MATRIX_LANES:
                for _ in range(passes):
                    self._write_record(node, lane, releases[lane], path)
        floors = {_MATRIX: self.clock(), _VECTOR: self.clock()}
        vector_passes = lanes.get("vector", 0)
        if vector_passes:
            floors[_VECTOR] = self._write_record(
                node, "vector", releases["vector"], path
            )
            later = (vector_passes - 1) * (
                2 * CPU_SYNC_COMMAND_CYCLES + CPU_VECTOR_PASS_CYCLES
            )
            self._block_cpu(node, self.clock() + later, path, "configure")
        return floors

    def _write_own_passes(self, pc, path) -> None:
        """Hold the CPU while it writes the rest of committed op ``pc``'s
        passes: on a unit it runs more passes than its params path holds,
        the rest of its last record goes in only once the pass
        ``held_passes`` before it takes its handshake (a layer norm's four
        internal passes, a quantize's scale pass ahead of its quantize
        pass).

        Raises:
            ValueError: ``pc`` is parked, so its passes start only after a
                later program event: the emitted schedule would deadlock.
        """
        own = {lane: n for lane, n in pc.lanes.items() if n > held_passes(lane)}
        if not own:
            return
        if any(parked is pc for parked in self.pending_commits):
            raise ValueError(
                f"{pc.node.name}: its own passes fill the params path, but "
                f"it is parked until a later program event: the emitted "
                f"schedule would deadlock"
            )
        until = max(
            pc.handshakes[lane][count - held_passes(lane) - 1]
            + record_write_cycles(lane)[1]
            for lane, count in own.items()
        )
        self._block_cpu(pc.node, until, path)

    def _handshake(self, lane: str, handshake: int) -> None:
        """Enter a pass that took its start handshake at ``handshake`` into
        ``lane``'s params path, the oldest entry leaving it."""
        queue = self.handshakes[lane]
        queue.append(handshake)
        del queue[0]

    def _take_handshakes(self, op, passes) -> None:
        """Stamp the start handshakes of op ``op``'s ``passes`` -- ``(unit,
        ready, start, end, ...)`` -- on their units' params paths (the SpMM
        unit's too when it runs an outlier correction beside the array), or
        hold them for the commit whose body is running.

        A vector pass takes its handshake at its start, and each further
        internal pass of a vector-only op at its own start
        (``PassTerms.internal_starts``).  A matrix-class unit takes its next
        pass's while the previous one still computes: at the later of the
        pass's ready and the previous pass's compute start
        (``MATRIX_LANES``).
        """
        started = [
            (lane, ready, start, end) for lane, ready, start, end, *_ in passes
        ]
        if op.terms.spmm:
            _, ready, start, end = started[0]
            started.append(("spmm", ready, start, end))
        for lane, ready, start, end in started:
            handshakes = [start]
            if lane in MATRIX_LANES:
                handshakes = [max(ready, self.lane_starts[lane])]
                self.lane_starts[lane] = start
            elif not op.terms.engine:
                handshakes = [
                    start + math.floor(fraction * (end - start))
                    for fraction in op.terms.internal_starts
                ]
            if self.in_commit:
                self.commit_handshakes.setdefault(lane, []).extend(handshakes)
            else:
                for handshake in handshakes:
                    self._handshake(lane, handshake)

    def compute(self, node, path) -> TimingRecord:
        """Stamp ``node``'s passes on their units' timelines (module
        docstring) and return its main pass's record: the matrix-class
        pass, else the vector pass.  A committed op leaves the program clock
        and hands its post to the commit; a synchronous one advances the
        clock to its post.  A synchronous op is configured here
        (``_configure``); a committed one was configured with its commit.
        A synchronous op's own later passes need no wait: the clock moves on
        to its done."""
        op = self.get_op(node)
        if not self.in_commit:
            lanes = {lane: op.hardware_passes(lane) for lane in op.units}
            self._configure(node, lanes, 0, path)
        terms = op.terms
        fill, span, tail = op.pass_terms
        # The systolic skew opening a matrix-class pass's tail: its first
        # output row's delay, and the start of the tail the trace draws.
        skew = min(tail, math.ceil(terms.skew))
        # (unit, ready, start, end, done, rides, compute start)
        passes = []
        stalled = None
        if terms.engine:
            ready = self._ready(_MATRIX)
            start = max(ready + fill, getattr(self, f"{terms.engine}_free"))
            end = start + span
            if terms.vector:
                v_ready = self._ready(_VECTOR)
                riding_start = max(v_ready, self.vector_free)
                end, stalled = self._held_end(op, start, span, riding_start)
                riding_compute_start = self._first_row(
                    op, start, span, skew, riding_start
                )
                riding_done = max(
                    riding_compute_start + terms.riding, end + tail
                )
                self.vector_free = riding_done
            setattr(self, f"{terms.engine}_free", end)
            passes.append(
                (terms.engine, ready, start, end, end + tail, False, start)
            )
            if terms.vector:
                passes.append(
                    (
                        "vector",
                        v_ready,
                        riding_start,
                        riding_done,
                        riding_done,
                        True,
                        riding_compute_start,
                    )
                )
        elif terms.vector:
            ready = self._ready(_VECTOR)
            start = max(ready + fill, self.vector_free)
            end = start + span
            self.vector_free = end + tail
            passes.append(
                ("vector", ready, start, end, end + tail, False, start)
            )
        else:
            raise ValueError(f"{node.name}: its price names no unit")
        self._take_handshakes(op, passes)
        post = passes[-1][4]
        records = []
        for lane, ready, start, end, done, rides, compute_start in passes:
            rec = TimingRecord(
                eid=self._eid(),
                node_name=node.name,
                kind="compute",
                resource=(lane,),
                start=start,
                end=end,
                iteration_path=tuple(path),
                loop_uid=self.cur_loop,
                kernel=self.cur_kernel,
                op_key=op.key,
                ready=ready,
                done=done,
                rides=rides,
                stalled=None if lane == "vector" else stalled,
                compute_start=compute_start,
                rides_on=records[0].eid if rides else -1,
                fill=fill if lane in MATRIX_LANES else 0,
                skew=skew if lane in MATRIX_LANES else 0,
            )
            self.records.append(rec)
            records.append(rec)
        if self.in_commit:
            # A committed op occupies its unit(s) but leaves the program clock;
            # its post carries its done.  A sync one advances the clock to it.
            self.commit_now = post
            self.last_commit_node = node
            self.pending_post[id(node)] = post
        else:
            self.now = post
        if self.trace is not None:
            base = self.trace_base
            self.trace.append(
                (T_COMPUTE, id(node), self.in_commit)
                + tuple(
                    (lane, r - base, s - base, c - base, e - base, d - base)
                    for lane, r, s, e, d, _, c in passes
                )
            )
        return records[0]

    @staticmethod
    def _held_end(op: OpInfo, start: int, span: int, riding_start: int):
        """When does a matrix pass with a riding vector half end its
        compute, and which cycles does it hold for that half?

        The unit runs its lead (``PassTerms.lead_steps`` of its steps --
        row feeds into the array, output blocks of the matrix-vector unit
        -- at the pass's span spread over its steps) before the vector unit
        must accept the riding half; past that it holds until the half
        starts, then computes the rest of its span.

        Args:
            op: The fused op, with its riding steps in ``terms``.
            start: The matrix pass's compute start.
            span: Its compute span.
            riding_start: The cycle the riding half starts.

        Returns:
            ``(end, stalled)``: the compute end, and the ``(first, last)``
            cycles held, or None when the pass never holds.
        """
        lead = op.terms.steps_cycles(op.terms.lead_steps, span)
        progress = min(span, lead, riding_start - start)
        end = max(start + span, riding_start + span - progress)
        if end == start + span:
            return end, None
        return end, (start + progress, riding_start)

    @staticmethod
    def _first_row(
        op: OpInfo, start: int, span: int, skew: int, riding_start: int
    ):
        """When does a riding vector half start its compute: the first
        finished output row reaching the vector unit?

        No row leaves the matrix unit before it is final
        (``PassTerms.first_row_steps`` of the pass's steps, at its span
        spread over them: the whole L1 tile when it is parked, all but its
        last reduction sweep on the direct path), and the row then takes
        the skew.  The vector unit is held idle from the riding start until
        then.

        Args:
            op: The fused op, with its riding steps in ``terms``.
            start: The matrix pass's compute start S.
            span: Its compute span.
            skew: The systolic skew (``PassTerms.skew``); 0 on the
                matrix-vector unit, which has none.
            riding_start: The cycle the riding half starts.
        """
        final = op.terms.steps_cycles(op.terms.first_row_steps, span)
        return max(riding_start, start + skew + final)

    def post_counter(self, key, commit) -> None:
        """Add the completion of ``commit``'s body, its last dispatch's post,
        to counter ``key`` -- the compute-side twin of a copy's post.

        Raises:
            ValueError: The body ran no dispatch.
        """
        if self.last_commit_node is None:
            raise ValueError(f"commit {commit.name}: its body ran no dispatch")
        end = self.pending_post.pop(id(self.last_commit_node))
        self.counter_posts.setdefault(key, []).append(end)

    def _dram_event(
        self,
        node,
        n_bytes: int,
        is_read: bool,
        category,
        path,
        sync: bool,
        price: Optional[DmaPrice],
    ) -> TimingRecord:
        """One DMA on the DRAM lane, timed by ``price`` (DRAMSim3's, under
        ``--dram_sim``) or else by ``dram_cycles``."""
        start = max(self.now, self.dram_free)
        if price is None:
            price = DmaPrice(dram_cycles(n_bytes, self.cost), 0.0, 0.0, 0, 0)
        end = start + price.cycles
        rec = TimingRecord(
            eid=self._eid(),
            node_name=node.name,
            kind="load" if is_read else "store",
            resource=("dram",),
            start=start,
            end=end,
            iteration_path=tuple(path),
            loop_uid=self.cur_loop,
            kernel=self.cur_kernel,
            bytes=n_bytes,
            is_read=is_read,
            category=category,
            sync=sync,
            energy_pj=price.energy_pj,
            requests=price.requests,
            row_hits=price.row_hits,
        )
        self.records.append(rec)
        self.dram_free = end
        self.dram_energy_pj += price.energy_pj
        self.dram_standby_pj += price.standby_pj
        self.dram_requests += price.requests
        self.dram_row_hits += price.row_hits
        if sync:
            self.now = end
        if is_read:
            self.read_bytes += n_bytes
        else:
            self.write_bytes += n_bytes
        if category in self.cat_bytes:
            self.cat_bytes[category] += n_bytes
        if self.trace is not None:
            base = self.trace_base
            # The price's DRAMSim3 counters too: a period they differ in is
            # no repeat.
            self.trace.append(
                (T_DMA, id(node), n_bytes, is_read, start - base, price)
            )
        return rec

    def async_dma(
        self, node, n_bytes: int, is_load: bool, key, path, category, price
    ) -> TimingRecord:
        # A DMA occupies DRAM but does NOT advance the program clock: the
        # waits on its counter are what reconcile it.
        rec = self._dram_event(
            node, n_bytes, is_load, category, path, False, price
        )
        self.counter_posts.setdefault(key, []).append(rec.end)
        if self.trace is not None:
            self.trace.append((T_POST, key))
        self._resolve_commits()
        return rec

    def _resolved(self, key, threshold) -> Optional[int]:
        """The cycle counter ``key`` reaches ``threshold``, or ``None`` while
        it has not been posted that often yet."""
        posts = self.counter_posts.get(key, ())
        if threshold > len(posts):
            return None
        return posts[threshold - 1] if threshold >= 1 else 0

    def register_commit(
        self, node, waits, sync_commands, run, lanes, path
    ) -> None:
        """Dispatch a committed op whose passes run on the units ``lanes``
        (``{unit: passes}``; ``_configure``, which holds the CPU while it
        writes the op's ``sync_commands`` waits and posts and its records,
        and while their params paths are full) and park it:
        record its waits (``(unit, counter, threshold)`` each) and the
        ``run`` thunk that walks its body, then try to resolve it at once.
        In the common case every wait already holds (the copy_in that feeds
        it ran just before), so it runs immediately; otherwise it waits for
        the posts.  Either way each unit's pass starts no earlier than its
        record is in.  The CPU then writes the op's later passes
        (``_write_own_passes``).
        """
        floors = self._configure(node, lanes, sync_commands, path)
        pending = _PendingCommit(node, list(waits), floors, run, dict(lanes))
        self.pending_commits.append(pending)
        if self.trace is not None:
            self.trace.append(
                (T_COMMIT, id(node), tuple((u, k) for u, k, _ in waits))
            )
        self._resolve_commits()
        self._write_own_passes(pending, path)

    def _resolve_commits(self) -> None:
        """Run every committed op whose waits now all hold, in dispatch
        order: each resolved wait's completion floors the start of its
        unit's passes, and once a commit has no wait left, its body runs off
        the program clock.  A run adds to its counter, which may in turn
        resolve the commit after it, so the scan repeats until it makes no
        progress; a commit stays parked behind the ones dispatched before
        it, as the units' queues keep it."""
        if self._resolving:
            return
        self._resolving = True
        try:
            while self.pending_commits:
                pc = self.pending_commits[0]
                unresolved = []
                for unit, key, threshold in pc.waits:
                    ready = self._resolved(key, threshold)
                    if ready is None:
                        unresolved.append((unit, key, threshold))
                    else:
                        pc.floors[unit] = max(pc.floors[unit], ready)
                pc.waits = unresolved
                if unresolved:
                    break
                self.pending_commits.pop(0)
                self.in_commit = True
                self.commit_now = min(pc.floors.values())
                self.commit_floors = pc.floors
                self.last_commit_node = None
                self.commit_handshakes = {}
                pc.run()
                self.in_commit = False
                ran = {
                    lane: len(handshakes)
                    for lane, handshakes in self.commit_handshakes.items()
                }
                if ran != pc.lanes:
                    raise ValueError(
                        f"commit {pc.node.name} was dispatched {pc.lanes} "
                        f"passes per unit but its body ran {ran}"
                    )
                pc.handshakes = self.commit_handshakes
                for lane, handshakes in pc.handshakes.items():
                    for handshake in handshakes:
                        self._handshake(lane, handshake)
        finally:
            self._resolving = False

    def assert_commits_drained(self, where: str) -> None:
        """At graph end every committed op must have resolved; one still parked
        means a counter it waits on never reaches its threshold -- a deadlock
        in the emitted schedule.  This is *not* checked at each async_wait: a
        committed tile legitimately stays in flight across the retire of
        another (an async_wait blocks on its own counter, not on every
        commit)."""
        self._resolve_commits()
        if self.pending_commits:
            raise ValueError(
                f"unresolved committed op at {where}: a counter it waits on "
                f"never reaches its threshold -- the emitted schedule would "
                f"deadlock"
            )

    def dram_copy(self, node, reads, writes, path) -> TimingRecord:
        """A DRAM->DRAM materialization (``pad`` / ``expand`` / ``cat``): read
        every input, then write each output (one per result of an op of
        several).  Each ``(bytes, category, price)`` side is sized from its
        own tensor, so a copy that reads a weight and writes an activation
        lands in both buckets; ``price`` is its DRAMSim3 price under
        ``--dram_sim``, else ``None``.  Returns the last write's record.

        It carries no counter, so nothing can wait on it and it cannot be
        overlapped -- it is synchronous and stalls the program clock.
        """
        for n_bytes, category, price in reads:
            self._dram_event(node, n_bytes, True, category, path, True, price)
        record = None
        for n_bytes, category, price in writes:
            record = self._dram_event(
                node, n_bytes, False, category, path, True, price
            )
        return record

    def async_wait(self, node, key, threshold, path) -> TimingRecord:
        """The program clock blocks until counter ``key`` reaches
        ``threshold``.  Every post that can still come is from a parked
        commit, so those are resolved first; a threshold still out of reach
        is a deadlock in the emitted schedule."""
        self._resolve_commits()
        completion = self._resolved(key, threshold)
        if completion is None:
            raise ValueError(
                f"async_wait {node.name} waits for a counter to reach "
                f"{threshold}, which nothing issued so far posts -- the "
                f"emitted schedule would deadlock"
            )
        start = self.now
        end = max(self.now, completion)
        rec = TimingRecord(
            eid=self._eid(),
            node_name=node.name,
            kind="async_wait",
            resource=("control",),
            start=start,
            end=end,
            iteration_path=tuple(path),
            loop_uid=self.cur_loop,
            kernel=self.cur_kernel,
        )
        self.records.append(rec)
        self.now = end
        if self.trace is not None:
            base = self.trace_base
            self.trace.append((T_WAIT, id(node), key, start - base, end - base))
        return rec

    def launch(self, kernel: str) -> None:
        """Charge a calibrated kernel's launch overhead once, as a synchronous
        control event at its entry."""
        if self.calibration is None or kernel in self.launched:
            return
        self.launched.add(kernel)
        cycles = self.calibration.launch_cycles(self.kernel_groups.get(kernel))
        if not cycles:
            return
        rec = TimingRecord(
            eid=self._eid(),
            node_name=kernel,
            kind="launch",
            resource=("control",),
            start=self.now,
            end=self.now + cycles,
            kernel=kernel,
        )
        self.records.append(rec)
        self.now = rec.end

    # -- loops ----------------------------------------------------------------

    def enter_loop(self, node, trip_count: int) -> LoopStats:
        stats = self.loop_stats.get(id(node))
        if stats is None:
            stats = LoopStats(
                loop_uid=id(node),
                name=node.name,
                kernel=self.cur_kernel,
                trip_count=trip_count,
                start=self.clock(),
            )
            self.loop_stats[id(node)] = stats
        stats.entries += 1
        return stats

    def exit_loop(self, stats: LoopStats) -> None:
        stats.end = self.clock()

    # -- steady-state folding -------------------------------------------------

    def counters(self) -> Tuple[int, ...]:
        """The additive totals a skipped period multiplies: DRAM bytes by
        direction and category, then the DRAMSim3 energy, requests, row
        hits and standby energy."""
        return (
            self.read_bytes,
            self.write_bytes,
            self.cat_bytes["weight"],
            self.cat_bytes["activation"],
            self.cat_bytes["kv"],
            self.dram_energy_pj,
            self.dram_requests,
            self.dram_row_hits,
            self.dram_standby_pj,
        )

    def add_counters(self, delta: Tuple[int, ...], times: int) -> None:
        self.read_bytes += delta[0] * times
        self.write_bytes += delta[1] * times
        self.cat_bytes["weight"] += delta[2] * times
        self.cat_bytes["activation"] += delta[3] * times
        self.cat_bytes["kv"] += delta[4] * times
        self.dram_energy_pj += delta[5] * times
        self.dram_requests += delta[6] * times
        self.dram_row_hits += delta[7] * times
        self.dram_standby_pj += delta[8] * times

    def _clock_values(self) -> tuple:
        """Every cycle stamp the state carries forward, in one fixed order:
        the program and commit clocks, each unit's free time, each
        matrix-class unit's last compute start and the start handshakes
        each params path holds."""
        return (
            self.now,
            self.commit_now,
            self.mma_free,
            self.mvm_free,
            self.vector_free,
            self.dram_free,
            *(self.lane_starts[lane] for lane in MATRIX_LANES),
            *(h for lane in COMPUTE_UNITS for h in self.handshakes[lane]),
        )

    def _load_clock_values(self, values) -> None:
        """Write ``_clock_values``' stamps back."""
        values = iter(values)
        (
            self.now,
            self.commit_now,
            self.mma_free,
            self.mvm_free,
            self.vector_free,
            self.dram_free,
        ) = (next(values) for _ in range(6))
        for lane in MATRIX_LANES:
            self.lane_starts[lane] = next(values)
        for lane in COMPUTE_UNITS:
            self.handshakes[lane] = [
                next(values) for _ in range(held_passes(lane))
            ]

    def snapshot(self) -> tuple:
        """Every timestamp the state holds, as nested tuples that compare by
        value: ``(in_commit, clocks, counters, posts, commits)`` with the
        counters and posts sorted by key; a parked commit's floors are
        listed by unit."""
        return (
            self.in_commit,
            self._clock_values(),
            tuple(
                (k, tuple(self.counter_posts[k]))
                for k in sorted(self.counter_posts)
            ),
            tuple((k, self.pending_post[k]) for k in sorted(self.pending_post)),
            tuple(
                (
                    id(pc.node),
                    tuple(pc.waits),
                    tuple(pc.floors[u] for u in UNITS),
                )
                for pc in self.pending_commits
            ),
        )

    def load_snapshot(self, snap: tuple) -> None:
        """Write a snapshot of the same shape as the current state back."""
        in_commit, clocks, counters, posts, commits = snap
        self.in_commit = in_commit
        self._load_clock_values(clocks)
        for k, values in counters:
            self.counter_posts[k] = list(values)
        for k, value in posts:
            self.pending_post[k] = value
        for pc, (_, _, floors) in zip(self.pending_commits, commits):
            pc.floors = dict(zip(UNITS, floors))

    def checkpoint(self) -> Checkpoint:
        return Checkpoint(
            clocks=self._clock_values(),
            counter_posts={k: list(v) for k, v in self.counter_posts.items()},
            posts=dict(self.pending_post),
            commits=[
                _PendingCommit(
                    pc.node, list(pc.waits), dict(pc.floors), pc.run, pc.lanes
                )
                for pc in self.pending_commits
            ],
            flags=(
                self.in_commit,
                self.last_commit_node,
                self.cur_loop,
                self.cur_kernel,
            ),
            counts=(len(self.records), len(self.skips)),
            bytes=(
                self.read_bytes,
                self.write_bytes,
                dict(self.cat_bytes),
                self.dram_energy_pj,
                self.dram_requests,
                self.dram_row_hits,
                self.dram_standby_pj,
            ),
            loop_stats={k: copy.copy(v) for k, v in self.loop_stats.items()},
        )

    def restore(self, cp: Checkpoint) -> None:
        """Put a checkpoint back.  ``loop_stats`` entries are restored in
        place, so a walker holding one keeps a live reference."""
        self._load_clock_values(cp.clocks)
        self.counter_posts = {k: list(v) for k, v in cp.counter_posts.items()}
        self.pending_post = dict(cp.posts)
        self.pending_commits = [
            _PendingCommit(
                pc.node, list(pc.waits), dict(pc.floors), pc.run, pc.lanes
            )
            for pc in cp.commits
        ]
        (
            self.in_commit,
            self.last_commit_node,
            self.cur_loop,
            self.cur_kernel,
        ) = cp.flags
        del self.records[cp.counts[0] :]
        del self.skips[cp.counts[1] :]
        self.read_bytes, self.write_bytes = cp.bytes[0], cp.bytes[1]
        self.cat_bytes = dict(cp.bytes[2])
        (
            self.dram_energy_pj,
            self.dram_requests,
            self.dram_row_hits,
            self.dram_standby_pj,
        ) = cp.bytes[3:]
        for k in list(self.loop_stats):
            if k not in cp.loop_stats:
                del self.loop_stats[k]
        for k, saved in cp.loop_stats.items():
            self.loop_stats[k].__dict__.update(saved.__dict__)


@dataclass(frozen=True)
class Recipe:
    """How one period advances the state: which timestamps move by
    ``shift`` (the rest stay: an idle unit), and how many posts each
    counter gains -- the period's posts are the previous period's, one
    ``shift`` later, so a counter extends by its last ``added`` entries
    shifted, period after period.
    """

    shift: int
    clocks: Tuple[bool, ...]
    counters: Tuple[int, ...]  # posts added per period
    posts: Tuple[bool, ...]
    commits: Tuple[Tuple[bool, ...], ...]  # per commit, its floors


def _moving(a: int, b: int, shift: int) -> Optional[bool]:
    if b - a == shift:
        return True
    if b == a:
        return False
    return None


def _moving_all(a, b, shift) -> Optional[Tuple[bool, ...]]:
    flags = []
    for va, vb in zip(a, b):
        m = _moving(va, vb, shift)
        if m is None:
            return None
        flags.append(m)
    return tuple(flags)


def snapshot_recipe(a: tuple, b: tuple, shift: int) -> Optional[Recipe]:
    """The recipe taking snapshot ``a`` to ``b`` one period of ``shift``
    cycles later, or ``None`` when ``b`` is not ``a`` advanced by a period.

    A counter only grows: ``b`` keeps every post of ``a`` and adds the ones
    the period made, each ``shift`` after the matching post of the period
    before.
    """
    if a[0] != b[0]:
        return None
    clocks = _moving_all(a[1], b[1], shift)
    if clocks is None:
        return None
    if len(a[2]) != len(b[2]):
        return None
    counters = []
    for (ka, va), (kb, vb) in zip(a[2], b[2]):
        added = len(vb) - len(va)
        if ka != kb or added < 0 or added > len(va) or vb[: len(va)] != va:
            return None
        previous = va[len(va) - added :] if added else ()
        if any(y - x != shift for x, y in zip(previous, vb[len(va) :])):
            return None
        counters.append(added)
    if [k for k, _ in a[3]] != [k for k, _ in b[3]]:
        return None
    posts = _moving_all([v for _, v in a[3]], [v for _, v in b[3]], shift)
    if posts is None:
        return None
    if [c[:2] for c in a[4]] != [c[:2] for c in b[4]]:
        return None
    commits = []
    for ca, cb in zip(a[4], b[4]):
        moving = _moving_all(ca[2], cb[2], shift)
        if moving is None:
            return None
        commits.append(moving)
    return Recipe(shift, clocks, tuple(counters), posts, tuple(commits))


def advance_snapshot(snap: tuple, recipe: Recipe, periods: int):
    """``snap`` after ``periods`` more periods under ``recipe``."""
    total = periods * recipe.shift

    def move(values, flags):
        return tuple(v + total if m else v for v, m in zip(values, flags))

    counters = []
    for (k, values), added in zip(snap[2], recipe.counters):
        last = values[len(values) - added :] if added else ()
        grown = list(values)
        for period in range(1, periods + 1):
            grown.extend(v + period * recipe.shift for v in last)
        counters.append((k, tuple(grown)))
    return (
        snap[0],
        move(snap[1], recipe.clocks),
        tuple(counters),
        tuple(
            (k, v + total if m else v)
            for (k, v), m in zip(snap[3], recipe.posts)
        ),
        tuple(
            (n, waits, move(floors, m))
            for (n, waits, floors), m in zip(snap[4], recipe.commits)
        ),
    )
