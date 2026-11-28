"""Data structures shared across the reporting stages.

The estimator walks a bufferized FX graph once (``interpret`` +
``scheduler``), folding each loop's steady state as it goes, and the
reporting stage (``excel`` / ``perfetto`` / ``calibration``) reads the
result.  These dataclasses are the contract between them.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from voyager_compiler.backend.voyager.cost.step_program import PassTerms
from voyager_compiler.hardware_config import AcceleratorConfig

# The lanes a compute pass can occupy: the systolic array, the matrix-vector
# unit, the SpMM unit and the vector unit.
COMPUTE_UNITS = ("mma", "mvm", "spmm", "vector")
# The matrix-class lanes among them.
MATRIX_LANES = ("mma", "mvm", "spmm")


@dataclass
class TimingRecord:
    """One scheduled execution of one FX node (a loop body node runs many
    times, so one node yields many records, tagged by ``iteration_path``).

    ``resource`` is the lane the event occupies.  A compute pass holds one
    of ``COMPUTE_UNITS``: an op with a matrix-class pass and a vector pass
    (a fused GEMM / conv, whose tail runs on the VU) yields one record per
    pass, the vector one marked ``rides``; a DMA holds ``("dram",)``; an
    ``async_wait`` holds ``("control",)`` -- a synchronization that uses no
    bandwidth.  A compute pass is stamped on its unit's timeline: ``ready``
    when its sync waits hold, ``start`` and ``end`` its compute span, and
    ``done`` when it is finished (a pass posts its counter at its done);
    other events leave ``ready`` and ``done`` at ``start`` and ``end``.  A
    riding half's ``start`` is the vector unit's start signal and its
    ``compute_start`` the cycle the first output row reaches it.
    ``kernel`` names the bufferized nest the event belongs to, ``op_key``
    the ``OpInfo`` a compute event was priced by.  ``sync`` marks a DRAM
    event the program clock waits on -- the whole-tensor materialization of
    a ``pad`` / ``permute`` / ``cat`` / ``expand``, which cannot overlap --
    as against a tile copy, which can.  Under ``--dram_sim`` a DRAM
    event also carries DRAMSim3's activate / read / write ``energy_pj`` and
    its ``requests`` and ``row_hits``.
    """

    eid: int
    node_name: str
    kind: str  # compute | load | store | async_wait | launch
    resource: Tuple[str, ...]  # one of COMPUTE_UNITS, dram or control
    start: int
    end: int
    iteration_path: Tuple[int, ...] = ()
    loop_uid: int = -1  # id() of the enclosing while_loop (-1 = top level)
    kernel: str = ""
    bytes: int = 0  # DRAM ops only
    is_read: bool = False  # DRAM loads (vs stores)
    category: str = ""
    op_key: str = ""
    sync: bool = False  # DRAM: a materialization that stalls the program clock
    energy_pj: float = 0.0  # DRAM ops under --dram_sim
    requests: int = 0  # DRAM ops under --dram_sim
    row_hits: int = 0  # DRAM ops under --dram_sim
    ready: int = -1
    done: int = -1
    # A fused op's vector pass, derived from the matrix-class pass it rides.
    rides: bool = False
    # A riding vector half's compute start: the cycle the first finished
    # output row reaches the vector unit, which holds the half idle from
    # its ``start`` until then.  ``start`` for every other event.
    compute_start: int = -1
    # A riding vector half's matrix-class pass, by its ``eid``; -1 else.
    rides_on: int = -1
    # A matrix-class pass's parts beside its compute: the ``buffer_fill``
    # after its ``ready``, and the skew opening its tail (the rest of the
    # tail, to ``done``, is the drain).  0 for every other event.
    fill: int = 0
    skew: int = 0
    # A matrix-class pass's ``(first, last)`` cycles held inside its compute
    # span, back-pressured by its riding vector half; None when it never
    # held.
    stalled: Optional[Tuple[int, int]] = None

    def __post_init__(self):
        if self.ready < 0:
            self.ready = self.start
        if self.done < 0:
            self.done = self.end
        if self.compute_start < 0:
            self.compute_start = self.start


@dataclass
class OpInfo:
    """One static compute dispatch (a row of the Operations sheet).  Many
    ``TimingRecord``s with the same ``key`` reference one ``OpInfo``.

    ``terms`` is the price its kernel's search gave the pass it runs
    (``PassTerms``, stamped on the dispatch by its builder): it computes for
    ``terms.span``, its ``analytic_cycles``, and ``ideal_cycles`` is its
    work at the unit's peak rate, reported as its ``utilization``.  The
    price is compute-only (DRAM is modeled separately, as copy events).  A
    calibrated op carries the RTL-derived ``measured_cycles`` instead, with
    ``calibration`` set to ``per-op``: the op's own RTL runtime priced
    it.

    The op runs as the passes its price names: a matrix-class pass on
    ``terms.engine`` (``mma`` or ``mvm``; blank for none), beside the SpMM
    unit when ``terms.spmm``, and a vector pass when ``terms.vector``, which
    then posts.  ``measured_terms`` are the pass terms RTL stamps measured
    (``calibration`` ``per-pass``).  A vector half riding a matrix-class
    pass, one beside an SpMM correction included, is placed by ``terms``'
    riding steps.

    ``slot`` is the op's 0-based ordinal within its kernel, in the order
    the scheduler first walks the kernel's ops.  Kernels built from one
    nest walk their ops in the same order, so ``(build_key, slot)`` names
    the same op in every one of them; that is what a per-op measurement is
    keyed by.
    """

    key: str
    op_type: str  # gemm | conv | vector
    ideal_cycles: int
    detail: dict
    terms: PassTerms
    kernel: str = ""
    slot: int = -1
    measured_cycles: Optional[int] = None
    calibration: str = ""
    measured_terms: Optional[Tuple[int, int, int]] = None

    @property
    def units(self) -> Tuple[str, ...]:
        """The lanes the op's passes occupy (``COMPUTE_UNITS``)."""
        engine = self.terms.engine
        lanes = [engine] if engine else []
        if self.terms.spmm:
            lanes.append("spmm")
        if self.terms.vector:
            lanes.append("vector")
        return tuple(lanes)

    def hardware_passes(self, lane: str) -> int:
        """How many passes, each dispatched with parameters of its own,
        the op runs on ``lane``: its internal passes on the vector unit
        when it has no matrix-class pass, else one."""
        if lane == "vector" and not self.terms.engine:
            return len(self.terms.internal_starts)
        return 1

    @property
    def pass_terms(self) -> Tuple[int, int, int]:
        """``(fill, span, tail)`` of the op's main pass (its matrix-class
        pass, else its vector pass): a cold pass computes ``fill`` after it
        is ready, computes for ``span`` and is done ``tail`` after that.
        The measured terms when calibrated per pass, else its price; an op
        priced per op computes for its measurement, with no fill and no
        tail."""
        if self.measured_terms is not None:
            return self.measured_terms
        if self.measured_cycles is not None:
            return 0, self.measured_cycles, 0
        t = self.terms
        return math.ceil(t.fill), t.span, math.ceil(t.tail)

    @property
    def analytic_cycles(self) -> int:
        """The search's price of the op's compute span."""
        return self.terms.span

    @property
    def utilization(self) -> float:
        """The op's ideal cycles over its price."""
        if not self.analytic_cycles:
            return 1.0
        return self.ideal_cycles / self.analytic_cycles

    @property
    def effective_cycles(self) -> int:
        """The op's charged cost: the measurement when calibrated, else the
        analytic price."""
        if self.measured_cycles is not None:
            return self.measured_cycles
        return self.analytic_cycles


@dataclass
class LoopSkip:
    """A run of loop iterations the walk did not execute: ``repeats``
    periods of ``period`` iterations, each a time-shift by ``shift`` cycles
    of the ``template`` records (the last walked period), starting at
    iteration ``first_step`` and cycle ``start``.  ``bytes`` is one
    period's DRAM traffic by counter (``read`` / ``write`` / a category);
    ``energy_pj``, ``requests`` and ``row_hits`` are one period's DRAMSim3
    totals under ``--dram_sim``.
    """

    loop_uid: int
    kernel: str
    after_eid: int  # last walked record before the skip (-1 = none)
    first_step: int
    period: int
    repeats: int
    template: Tuple[int, ...]  # eids of the template period's records
    shift: int
    start: int
    bytes: Dict[str, int] = field(default_factory=dict)
    energy_pj: float = 0.0
    requests: int = 0
    row_hits: int = 0

    @property
    def iterations(self) -> int:
        return self.period * self.repeats

    @property
    def end(self) -> int:
        return self.start + self.repeats * self.shift


@dataclass
class LoopStats:
    """What the walk did with one ``while_loop``: how many iterations it
    walked and skipped, the period it found and how long a period takes.
    A nested loop is entered once per walked outer iteration; the counts
    accumulate over every entry."""

    loop_uid: int
    name: str
    kernel: str
    trip_count: int
    entries: int = 0
    walked: int = 0
    skipped: int = 0
    period: int = 0  # 0 = no period found
    shift: int = 0  # cycles per period
    start: int = 0  # clock at the first entry
    end: int = 0  # clock at the last exit


@dataclass
class ScheduleResult:
    """Everything the reporting stage needs.

    ``records`` holds the walked events; ``skips`` the folded steady-state
    runs between them, so the two together describe the whole schedule.
    ``busy_*`` are exact union lengths of the compute, DRAM and either
    lanes' busy intervals over the whole makespan.  ``kernel_groups``
    maps each kernel to its ``calibration.KernelGroup``.  Under
    ``--dram_sim``, ``dram`` is the ``DramPricer`` that priced the DMAs and
    ``dram_energy_pj`` / ``dram_standby_pj`` / ``dram_requests`` /
    ``dram_row_hits`` their totals.  ``total_latency`` splits into the
    ``cpu_latency`` and the ``accelerator_latency``.
    """

    records: List[TimingRecord]
    ops: List[OpInfo]
    total_latency: int
    dram_read_bytes: int
    dram_write_bytes: int
    cost: AcceleratorConfig
    dram_weight_bytes: int = 0
    dram_activation_bytes: int = 0
    dram_kv_bytes: int = 0
    skips: List[LoopSkip] = field(default_factory=list)
    loops: List[LoopStats] = field(default_factory=list)
    busy_compute: int = 0
    busy_dram: int = 0
    busy_any: int = 0
    kernel_groups: Dict[str, object] = field(default_factory=dict)
    dram: Optional[object] = None
    dram_energy_pj: float = 0.0
    dram_standby_pj: float = 0.0
    dram_requests: int = 0
    dram_row_hits: int = 0

    @property
    def cpu_latency(self) -> int:
        """The cycles the control CPU spends computing the ops no unit
        computes, which hold it and every later dispatch: its ``cpu_op``
        records, a skipped period's once per repeat."""

        def cycles(eids):
            records = [self.records[e] for e in eids]
            return sum(r.end - r.start for r in records if r.kind == "cpu_op")

        skipped = sum(s.repeats * cycles(s.template) for s in self.skips)
        return cycles(range(len(self.records))) + skipped

    @property
    def accelerator_latency(self) -> int:
        """The rest of ``total_latency``: the accelerator's work, with the
        CPU's dispatches and waits around it."""
        return self.total_latency - self.cpu_latency

    def dram_run_energy_pj(self) -> Dict[str, float]:
        """Under ``--dram_sim``: the DRAM energy by part -- activate /
        read / write, refresh and standby -- over the makespan."""
        out = {"access": self.dram_energy_pj}
        out.update(
            self.dram.run_energy_pj(
                self.total_latency, self.busy_dram, self.dram_standby_pj
            )
        )
        return out
