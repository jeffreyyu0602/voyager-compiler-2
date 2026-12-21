"""A GEMM / conv on Voyager's PE array, mapped by the matrix search:
``VoyagerGemm`` packs a tile into the scratchpad banks and its
``RuntimeCalculator`` prices a tiling.
"""

import functools
import itertools
import math
import operator
from dataclasses import dataclass, field, replace
from enum import Enum

from voyager_compiler.codegen.csr import (
    BLOCK_TABLE,
    GATHERED_DATA,
    GATHERED_INDICES,
)
from voyager_compiler.codegen.node_info import (
    get_anchor_node,
    get_dtype_width,
    node_dtype_bits,
)
from voyager_compiler.codegen.tiling import (
    INPUT_DIMS,
    NOT_PRICED,
    PING_PONG_SLOTS,
    WEIGHT_DIMS,
    CannotFuse,
    Cost,
    InputSpec,
    Loop,
    MatrixSpace,
    OpModel,
    PassTiming,
    Placement,
    ScratchSpec,
    entry_steps,
    guarded_steps,
    kernel_buffers,
    kernel_store_lag,
    l3_loads,
    l3_steps,
    matrix_layer,
    slotted_transfers,
    tile_extent,
    window_load_guards,
    window_loaded_inputs,
    window_of,
    window_stored_outputs,
)
from voyager_compiler.hardware_config import dram_cycles
from voyager_compiler.shape_prop import get_arg_value

from ..banks import (
    OneSlotRoom,
    Phase,
    PhaseLoad,
    Stream,
    bank_loads,
    group_buffers,
    phase_cycles,
    phase_loads,
    planned_bank_shares,
    slot_layouts,
)
from ..units import MATRIX, SPMM, VECTOR_UNIT
from . import schedule
from .grid import (
    NO_PASS_LIST,
    SCRATCHPAD_LIMIT,
    buffer_slots,
    one_slot_buffers,
    one_slot_placements,
    stored_source_slots,
)
from .pricing import (
    BANK_SWITCH_CYCLES,
    KERNEL_LAUNCH_OVERHEAD,
    MATRIX_UNITS,
    accumulator_block,
    beside_lost,
    dispatch_shares,
    internal_pass_starts,
    mapping_step_feeds,
    matrix_operand_entries,
    mean_pass_cycles,
    meets_beside,
    output_vector_beats,
    parked_drain,
    pass_riding_cycles,
    pass_streams,
    riding_feeds,
    riding_ops_cycles,
    runs_per_sweep,
    scratchpad_port_bits,
    second_slot_candidates,
    strided_bank_walk,
    strided_range_bytes,
    swept_transfers,
    systolic_skew,
    tile_bytes,
    tile_parks,
    transfer_bytes,
    window_load_bytes,
    window_read_tails,
)
from .step_program import (
    STAGING_TILES,
    CsrGather,
    PassTerms,
    ProgramTimer,
    program_timer,
)

# Output rows the direct path buffers between the array and the scratchpad
# port: the accumulator's writeback FIFO, its output FIFO, the vector unit's
# pipeline and the output deskewer.  Each buffered row still takes its
# ``vector_beats`` beats on the port, so the path absorbs that many beats per
# row of a burst's backlog.  The true depth varies with the HLS schedule and
# the clock frequency; this is an optimistic bound on it.
DIRECT_PATH_BUFFER_ROWS = 64

# The ``PassTiming`` terms ``matrix_cycles`` prices, averaged over the slot
# layouts a step meets.
_STEP_TERMS = ("buffer_fill", "steady", "skew", "drain")

# The fewest cycles the SpMM unit spends on a row of each PE-array-wide pass,
# however few its outliers: the cycles a row waits for its inputs.  A row's
# column indices and gathered weights each come back one request round trip
# after they are asked for (about 11 cycles at least, the TileLink port's 8
# among them), with about 4 stage handoffs between, and the unit runs about 3
# rows ahead of its accumulator, since ``process_input_indptr`` hands every
# row to the other stages through two-deep FIFOs (``src/spmm_unit/
# SpMMUnit.h:80-90, 467-478``): (11 + 11 + 4) / 3, rounded up.
SPMM_ROW_INPUT_FLOOR = 9

# Block-scale rows the SpMM unit's weight-scale buffer holds
# (``weight_scale_buffer``, a ``DoubleBuffer<32, ...>`` of ``SpMMUnit``,
# ``src/spmm_unit/SpMMUnit.h``, fixed in the Sphinx silicon).  A streaming
# weight tile takes one row per K block per inner OC pass, and the hardware
# wraps the address rather than checking it.
SPMM_SCALE_ROWS = 32
SPMM_SCALE_LIMIT = (
    f"the SpMM unit's {SPMM_SCALE_ROWS}-row weight-scale buffer (RTL "
    "src/spmm_unit/SpMMUnit.h, SpMMUnit's weight_scale_buffer)"
)


class Role(Enum):
    """A buffer of a GEMM / conv kernel by the part it plays for the PE
    array's model: an operand of the matrix op, the tile its finishing pass
    writes (and, in the bank model, that tile's block scales), or the tile a
    running sum is kept in.  Any other buffer is named by its own name."""

    INPUT = "x"
    CSR = "A_indptr"
    INPUT_SCALE = "input_scale"
    WEIGHT = "w"
    WEIGHT_SCALE = "weight_scale"
    BIAS = "bias"
    OUTPUT = "output"
    OUTPUT_SCALE = "output_scale"
    SCRATCH = "scratch"

    # Members are singletons, so hashing by identity finds the same keys as
    # ``Enum``'s hash of the name, in C: the search looks roles up in its
    # word tables hundreds of millions of times.
    __hash__ = object.__hash__


# The operands the array streams in lockstep, each L1 sweep's fetched
# during the sweep before, with the loops each one's tile spans.
_LOCKSTEP_DIMS = {
    Role.INPUT: INPUT_DIMS,
    Role.INPUT_SCALE: INPUT_DIMS,
    Role.WEIGHT: WEIGHT_DIMS,
    Role.WEIGHT_SCALE: WEIGHT_DIMS,
}
# The tiles a finished block's tail writes; its riding operands are named
# by their own buffers.
_TAIL_ROLES = (Role.OUTPUT, Role.OUTPUT_SCALE)
# The array's streams with no slack: the input and its block scales feed
# the array as they land, while the weight sits behind a tile buffer
# (``src/matrix_unit/MatrixUnit.h``).
_NO_SLACK_ROLES = (Role.INPUT, Role.INPUT_SCALE)


def _landing_excess(
    streams, spread, tail_words, beats_per_grant, sweep_compute, price
):
    """How many cycles does a tail of ``tail_words`` add to an L2 block,
    landing on one bank from the block's first L1 sweep?

    Each sweep costs the larger of ``sweep_compute`` and the bank's words:
    each stream's on that sweep (``streams``, a tuple of per-sweep words
    for each), ``spread`` a sweep from the bank's other buffers, and the
    tail words landing then -- ``beats_per_grant`` for each grant of the
    busiest stream, or the sweep's free cycles when more, the last sweep
    taking what is left.  The cycles the tail adds count beyond the room
    the block's ``price`` leaves above the sweeps' cost without it.
    """
    remaining = tail_words
    own = added = 0.0
    last = len(streams[0]) - 1
    for sweep, words in enumerate(zip(*streams)):
        pending = sum(words) + spread
        cost = max(sweep_compute, pending)
        own += cost
        if remaining <= 0:
            continue
        landed = remaining
        if sweep < last:
            free = max(0.0, sweep_compute - pending)
            landed = min(remaining, max(beats_per_grant * max(words), free))
        remaining -= landed
        added += max(sweep_compute, pending + landed) - cost
    return max(0.0, added - max(0.0, price - own))


@functools.lru_cache(maxsize=65536)
def _range_read_shares(loops, width, stride, sweeps, low, high, per_sweep):
    """What share of a stream's reads over an L2 block lies in the bytes
    ``[low, high)``, counted from the block's first read?

    Each L1 sweep reads the request nest ``loops`` (``(count, byte
    stride)`` pairs, ``width`` bytes a request), the next sweep's nest
    ``stride`` bytes on.  Cached: the blocks of a tiling, and the tilings
    of a search, meet the same geometry again and again.

    Returns:
        The share of the block's fetched bytes there, or, with
        ``per_sweep``, a tuple of each sweep's.
    """
    fetched = sweeps * width * math.prod(count for count, _ in loops)
    if per_sweep:
        return tuple(
            strided_range_bytes(
                loops, width, low - sweep * stride, high - sweep * stride
            )
            / fetched
            for sweep in range(sweeps)
        )
    return (
        strided_range_bytes(((sweeps, stride),) + loops, width, low, high)
        / fetched
    )


@dataclass(frozen=True)
class _KernelProgram:
    """A tiling's program under one set of buffer slots, and what prices
    its passes whatever the loop order and the bank layout.

    Attributes:
        timer: Its ``ProgramTimer``.
        riding_ops: The price of the ops riding each matrix pass with a
            vector half (``pricing.riding_ops_cycles``), by index.
        timed_of: ``(latency, windows)`` of the program under each tuple
            of pass terms timed so far: its cycles and the compute windows
            the timer read (``ProgramTimer.latency``), ``None`` when the
            windows were not asked for.
        beside_of: Its ``_beside_charge`` under each placement, tuple of
            pass terms and step streams charged so far.
        too_slow: ``(pass terms, latency)`` of each timing that ran past
            the bound it was asked under, which bound the terms no faster
            (``PassTerms.no_faster_than``).
    """

    timer: ProgramTimer
    riding_ops: dict
    timed_of: dict = field(default_factory=dict)
    beside_of: dict = field(default_factory=dict)
    too_slow: list = field(default_factory=list)


@dataclass(frozen=True)
class StepCounts:
    """What one grid step of a mapping moves, phase by phase, and what its
    price needs beside the banks.

    Attributes:
        block_words: The array's bus words for an L2 output block, per
            operand role, which the tail's burst is priced from
            (``_tail_stall``).
        drains: For an outlier GEMM, the ``Stream``s of the SpMM unit's
            drain of the block's column blocks; empty without one.
        block_cycles: The block's own cycles: the matrix unit's, or the
            SpMM unit's drains' when longer.
        array_cycles: The matrix unit's own cycles for an L2 block.
        spmm_drain: The SpMM unit's own cycles for one column block's
            drain, 0 without an SpMM correction.
        fill_words: The first L1 tile's loads, per role, which overlap
            nothing.
        riding_words: What the ops riding the finishing pass move over one
            L3 output tile, per role; ``None`` when none ride.
        riding_rows: The output rows they take, one a cycle.
        l2_blocks: The step's L2 output blocks.
        parked: The finished tile parks in the accumulator's second bank.
        drain_vectors: Vectors of the last parked tile's drain.
        vector_beats: Bus beats the tail spends on each vector.
    """

    block_words: dict
    drains: tuple
    block_cycles: float
    array_cycles: float
    spmm_drain: float
    fill_words: dict
    riding_words: object
    riding_rows: int
    l2_blocks: int
    parked: bool
    drain_vectors: int
    vector_beats: int


@dataclass(frozen=True)
class StepStreams:
    """What one grid step of a mapping streams, by phase (``banks.Phase``).

    Attributes:
        block: An L2 output block of the array, beside the SpMM unit's
            drain of each of its column blocks for an outlier GEMM.
        fill: The first L1 tile's loads, which overlap nothing.
        riding: The ops riding the finishing pass over one L3 output tile,
            their own cycles one per output row; ``None`` when none ride.
        counts: The step's ``StepCounts``.
    """

    block: object
    fill: object
    riding: object
    counts: StepCounts


@dataclass(frozen=True)
class ListFacts:
    """What the PE array's model reads off one tiling's pass list.

    Attributes:
        passes: The list.
        buffers: Its buffers (``kernel_buffers``).
        grid: The kernel's grid.
        rounds: Rounds the reduction is split in.
        finishing: The matrix op's pass that finishes an output tile: the
            only one, or the last round's.
        role_of: Each buffer's :class:`Role`, or its own name.
        bank_roles: Each buffer's roles in the bank model: its ``role_of``,
            except that a buffer the matrix op reads as its operands takes
            those operands' roles, one or several, a buffer the matrix op
            does not read loses an operand role (``_operand_buffers``), and
            the block scales the finishing pass writes beside the output
            are ``Role.OUTPUT_SCALE``, so each buffer streams its own
            words.
        riding: ``(name, dims, bits)`` of each tile the finishing pass
            reads beside the matrix op's own and the running sum: the
            output loops it is tiled along and its element width.
        output_dtype_width: Bits of an element the finishing pass writes.
        output_scale_width: Bits of a block scale it writes beside them, 0
            without one.
        accum_dtype_width: Bits of a partial sum.
        staged: The finishing pass writes a scratch tile for a later pass:
            a single round's finished tile, or a split reduction's partial
            when the add of the running sum is a vector pass of its own.
        running: The name of the buffer the partial sums are kept in,
            ``None`` for a reduction in one round or a staged partial.
        sizes: ``(name, bytes)`` of one slot of each buffer, sized the way
            the planner allocates it (``tensor_alloc_bytes``).
        tails: The bytes a fetch reads past each buffer's last slot, by
            name (``pricing.window_read_tails``).
        gather: The ``step_program.CsrGather`` of a GEMM that gathers an
            outlier CSR, ``None`` for any other.
        runs: Each pass's grid steps over the sweep (``runs_per_sweep``).
        matrix_runs: The runs of the passes on a matrix unit, summed.
        finishing_runs: The finishing pass's runs.
        vector_streams: What each pass on no matrix unit streams
            (``pricing.pass_streams``), by index.
        vector_loads: The ``banks.PhaseLoad`` of each phase of those
            passes, each run once per run of its pass.
        weight_buffers: The buffers the matrix op's weight streams from.
        csr_reads: ``(name, bits)`` of each array of a consumed outlier
            CSR the SpMM unit reads, its row pointers, column indices and
            values; ``bits`` ``None`` for an array the pass list holds no
            buffer for.
        slot_choices: The slot counts the fit offers the buffers, each a
            ``{name: slots}``: every buffer's own, then, when a scratch tile
            another unit reads may take a second slot, those tiles at two.
    """

    passes: tuple
    buffers: tuple
    grid: tuple
    rounds: int
    finishing: object
    role_of: dict
    bank_roles: dict
    riding: tuple
    output_dtype_width: int
    output_scale_width: int
    accum_dtype_width: int
    staged: bool
    running: object
    sizes: tuple
    tails: dict
    gather: object
    runs: tuple
    matrix_runs: int
    finishing_runs: int
    vector_streams: dict
    vector_loads: tuple
    weight_buffers: tuple
    csr_reads: tuple
    slot_choices: tuple


@dataclass(eq=False)
class RuntimeCalculator:
    """Runtime cost model for a 4-level hierarchy (PE / L1 / L2 / DRAM).

    A mapping is priced in cycles as the program the builder and the sync
    pass make of its L3 grid sweep, timed as the reporting estimator times
    it (``VoyagerGemm.cost``): each grid step's passes at the terms below
    -- a split reduction's accumulate steps and the tail pass that
    finishes each output tile included, the next tile's first round
    starting only at that pass's done and then waiting for its own first
    operands (``matrix_cycles``'s skew, drain and buffer fill) -- beside
    its DRAM transfers.  A DRAM transfer costs its bytes at the DRAM rate
    plus one access latency, block scales being a transfer of their own,
    and the batch loop outside the mapping shares a weight tile among the
    elements of one group.

    The compute of an L2 block is its phase's price (``streams``,
    ``banks.phase_cycles``): the busiest of the matrix unit, each stream
    and each scratchpad bank.  The matrix unit charges the systolic
    passes, each weight tile costing the longer of its loading and the
    rows streamed through it, plus the back-pressure of a single-buffered
    accumulator against ``DIRECT_PATH_BUFFER_ROWS`` rows of buffering.
    Each operand role streams its words on its buffer's banks as the
    placement lays its groups out: input and weight rows in whole beats,
    packed as the toolchain packs them, with the read interface's lost
    cycle whenever an aligned request follows an unaligned one; block
    scales one word each; the output, the fused tail operands, the bias
    and the reduction scratch; and the round trip a stream pays when it
    changes bank on its bank-aligned tile buffer.  A weight tile held
    across the spatial loops is fetched once.  An outlier GEMM's block
    also carries the SpMM unit's drain of its column blocks -- its CSR
    reads and gathered weight rows on their banks (``_drain_streams``) --
    and costs no less than that drain at the unit's own pace, a gathered
    weight row per outlier and a cycle per row, the last column block's
    drain the sweep's tail (``_spmm_drain_cycles``), and no less than the
    array takes once its input and input scales lose a cycle to each CSR
    read landing on their banks (``_csr_collision_floor``).  The tail's
    burst at each block's end stalls the array where it lands on a bank a
    lockstep stream reads (``_tail_stall``).  A tail pass of its
    own costs the vector unit's lane rate or its bank words, whichever is
    slower.  The ramps of a sweep, the first buffer fill, the systolic
    skew and the last drain, are charged once, whatever bounds its steps.

    Not modeled are the per-op costs (parameter load, deserialisation, the
    start/done handshake, the drain between uncommitted ops, the host's
    dispatch time); the cycle-exact datapath, the systolic
    skew being a constant of the array dims; a stream-breaking
    ``quantize_mx`` tail, charged as a staged region rather than a drained
    pass; a conv input tile's halo; more than one port width, every operand
    moving at ``sram_bandwidth`` over one bus per bank; the block scales'
    bank switches; and the outlier density of an individual tile, priced at
    the layer's average.

    Attributes:
        config: The ``AcceleratorConfig``.
        input_dtype_width: Bits of an input element.
        weight_dtype_width: Bits of a weight element.
        sram_bandwidth: Bits a scratchpad bank's port moves per cycle.
        outlier_rate: The consumed outlier CSR's measured outlier rate, 0
            without one.
        input_scale_width: Bits of an input block scale, 0 without one.
        weight_scale_width: Bits of a weight block scale, 0 without one.
        scale_block_size: Values one block scale covers, 1 without one.
        bias_width: Bits of a bias element, 0 without a bias.
        stride: The conv's ``(height, width)`` stride, ``(1, 1)`` for a
            GEMM.
        weight_transposed: The weight is stored transposed.
    """

    config: object
    input_dtype_width: int
    weight_dtype_width: int
    sram_bandwidth: int
    outlier_rate: float
    input_scale_width: int
    weight_scale_width: int
    scale_block_size: int
    bias_width: int
    stride: tuple
    weight_transposed: bool

    @property
    def bank_size(self):
        """Bytes of a scratchpad bank, ``None`` without banks."""
        return self.config.scratchpad_bank_bytes

    def _role_streams(self, words, facts):
        """The ``Stream``s that move ``words`` -- bus words per operand
        role, each role a requester of its own -- each buffer streaming the
        words of every role it plays (``ListFacts.bank_roles``); a role no
        buffer plays streams on no bank."""
        streams = [
            Stream(name, words[role])
            for name, roles in facts.bank_roles.items()
            for role in roles
            if role in words
        ]
        played = {role for roles in facts.bank_roles.values() for role in roles}
        streams += [
            Stream(role, count)
            for role, count in words.items()
            if role not in played
        ]
        return tuple(streams)

    def _request_words(self, requests, row_elems, bits, loop_bound, pitch):
        """Bus words ``requests`` fetches of one ``row_elems``-element row
        take.  A request is served in whole beats, so a row that is not a
        multiple of the port costs more than its bytes.  The controller packs
        the rows that fill whole beats into one request when the L1 loop
        that walks them, of ``loop_bound`` steps, divides into that many
        (the toolchain's ``get_packing_factor``); a ``loop_bound`` of 0 never
        packs.  Consecutive requests are ``pitch`` bytes apart, the row
        pitch of the tile buffer.  The SoC's read interface flushes the tail
        of a request that started inside a beat in a cycle of its own and
        holds the next request's first beat when that one starts on a beat
        boundary, so a pitch that is not a multiple of the beat cycles the
        requests through the beat offsets and costs one cycle per aligned
        request that follows an unaligned one."""
        if not bits or requests <= 0:
            return 0
        row_bits = row_elems * bits
        pf = math.lcm(row_bits, self.sram_bandwidth) // row_bits
        rows_per_request = pf if loop_bound and loop_bound % pf == 0 else 1
        request_words = math.ceil(
            rows_per_request * row_bits / self.sram_bandwidth
        )
        count = math.ceil(requests / rows_per_request)
        beat = self.sram_bandwidth // 8
        misalignment = rows_per_request * pitch % beat
        flushes = 0
        if misalignment:
            flushes = count * math.gcd(misalignment, beat) / beat
        return count * request_words + flushes

    def _bus_words(self, count, bits, bandwidth=None):
        """Bus words ``count`` elements of ``bits`` occupy at the bank's full
        width, or at ``bandwidth`` bytes per cycle."""
        if not bits or count <= 0:
            return 0
        return math.ceil(
            count * bits / 8 / (bandwidth or self.sram_bandwidth / 8)
        )

    _extent = staticmethod(tile_extent)
    _l3_blocks = staticmethod(l3_steps)
    _l3_loads = staticmethod(l3_loads)

    def _load_words(self, mapping):
        """Bus words one L1 tile's every-round operands take, per role: the
        input and its block scales, the weight and its scales.  The input
        and the weight arrive one PE-array row per request
        (``_request_words``), packed several rows per request when the L1
        loop that walks them allows it -- never for a transposed weight;
        the weight scales one PE-array row of scales per request, never
        packed.  An input scale is delivered one
        per bus word however narrow it is.  The weight rows an outlier GEMM
        gathers are the SpMM unit's (``_drain_streams``)."""
        ext = lambda loop: self._extent(mapping, loop, 1)
        rows = ext(Loop.OX) * ext(Loop.OY) * ext(Loop.ON)
        depth = ext(Loop.IC)
        taps = ext(Loop.FX) * ext(Loop.FY)
        blockings = mapping.loop_blockings
        ic_unroll = mapping.loop_partitionings[Loop.IC][0]
        oc_unroll = mapping.loop_partitionings[Loop.OC][0]
        weight_loop = 0 if self.weight_transposed else blockings[Loop.OC][1]
        # The tile buffers are [rows, IC] for the input and [IC, OC] for the
        # weight and its scales: a request walks one row of each.
        ic3 = self._extent(mapping, Loop.IC, 2)
        oc3 = self._extent(mapping, Loop.OC, 2)
        input_pitch = ic3 * self.input_dtype_width // 8
        weight_pitch = oc3 * self.weight_dtype_width // 8
        scale_pitch = oc3 * self.weight_scale_width // 8
        words = {
            Role.INPUT: self._request_words(
                rows * depth / ic_unroll,
                ic_unroll,
                self.input_dtype_width,
                blockings[Loop.IC][1],
                input_pitch,
            ),
            Role.WEIGHT: self._request_words(
                depth * taps * ext(Loop.OC) / oc_unroll,
                oc_unroll,
                self.weight_dtype_width,
                weight_loop,
                weight_pitch,
            ),
            Role.WEIGHT_SCALE: self._request_words(
                depth * taps / self.scale_block_size * ext(Loop.OC) / oc_unroll,
                oc_unroll,
                self.weight_scale_width,
                0,
                scale_pitch,
            ),
        }
        if self.input_scale_width:
            words[Role.INPUT_SCALE] = math.ceil(
                rows * depth / self.scale_block_size
            )
        return words

    def _tail_words(self, mapping, level, facts):
        """Bus words the finishing pass's tiles take for one tile at
        ``level`` (1 = an L1 output tile, 2 = the whole L3 output tile),
        per role: the tile it writes, its block scales -- each scale leaves
        in a bus word of its own, however narrow, as the input scales
        arrive -- and each riding operand over the output dims it is tiled
        along.  A riding op takes the array's output one vector (a row of
        ``oc_dim`` values) at a time and fetches its operand in one unpacked
        request per vector, so an operand narrower than a bus word still
        costs a word per vector."""
        ext = lambda loop: self._extent(mapping, loop, level)
        out = ext(Loop.OC) * ext(Loop.OY) * ext(Loop.OX) * ext(Loop.ON)
        words = {Role.OUTPUT: self._bus_words(out, facts.output_dtype_width)}
        if facts.output_scale_width:
            words[Role.OUTPUT_SCALE] = math.ceil(out / self.scale_block_size)
        oc_dim = mapping.loop_partitionings[Loop.OC][0]
        oc2 = self._extent(mapping, Loop.OC, 2)
        for name, dims, bits in facts.riding:
            if Loop.OC in dims:
                rows = math.prod(ext(dim) for dim in dims if dim != Loop.OC)
                vectors = rows * math.ceil(ext(Loop.OC) / oc_dim)
                words[name] = self._request_words(
                    vectors, oc_dim, bits, 0, math.ceil(oc2 * bits / 8)
                )
            else:
                words[name] = self._bus_words(
                    math.prod(ext(dim) for dim in dims), bits
                )
        return words

    def _stream_switches(
        self, mapping, key_loops, walk_of, held_loops=(), *, affine=False
    ):
        """Compose L1 bank walks in the emitted L2 loop order.

        ``walk_of(idx)`` returns one L1 request nest as ``(loops, width,
        offset)``, walked by ``pricing.strided_bank_walk`` into its
        switches, first bank and last bank. Key loops change its addresses;
        other loops repeat it, unless the controller holds the operand
        across them. Fold repeats at their actual nesting depth, including
        loops between two key loops, so both rewinds and inter-block
        transitions survive.
        """
        blockings, orders = mapping.loop_blockings, mapping.loop_orders
        nest = sorted(
            (
                i
                for i in range(len(Loop))
                if blockings[i][2] > 1 and i not in held_loops
            ),
            key=lambda i: -orders[i][2],
        )

        # When every L2 block issues the same L1 nest and the offset is
        # affine, the two levels form one strided bank walk. Repeats stay
        # at their original nesting depth as zero strides. Keep the general
        # walk for clipped halos and fractional or very large byte offsets.
        if affine and any(blockings[i][2] > 3 for i in nest if i in key_loops):
            loops, width, base = walk_of({})
            outer = tuple(
                (
                    blockings[i][2],
                    walk_of({i: 1})[2] - base if i in key_loops else 0,
                )
                for i in nest
            )
            combined = outer + loops
            if (
                base == 0
                and width >= 1
                and int(width) == width
                and all(n >= 1 and int(s) == s and s >= 0 for n, s in combined)
                and width + sum((n - 1) * s for n, s in combined) < 2**53
            ):
                return strided_bank_walk(combined, width, self.bank_size)[0]

        def walk(depth, idx):
            if depth == len(nest):
                loops, width, offset = walk_of(idx)
                return strided_bank_walk(loops, width, self.bank_size, offset)
            loop = nest[depth]
            count = blockings[loop][2]
            if loop not in key_loops:
                inner, start, end = walk(depth + 1, idx)
                return count * inner + (count - 1) * (start != end), start, end
            total = 0
            first = last = None
            for index in range(count):
                idx[loop] = index
                inner, start, end = walk(depth + 1, idx)
                total += inner + (last is not None and start != last)
                if first is None:
                    first = start
                last = end
            return total, first, last

        return walk(0, {})[0]

    def _operand_walks(self, mapping):
        """How does each every-round operand of ``mapping`` walk its tile
        buffer?

        The input follows the mapping's L1 input order over its ``[rows,
        IC]`` buffer, the filter taps expanding the spatial fetch (the
        controller disables its separate L1 FX/FY/OC loops) and the last
        halo clipped to the tile; the weight scans FY/FX, IC, then OC over
        its ``[IC, OC]`` buffer.  Rows pack into one request exactly when
        the toolchain packs them (``_request_words``).  Block scales lie in
        buffers of the same layouts with ``scale_block_size`` channels to
        an element: an input scale is a request of its own, a PE-array row
        of weight scales one request.

        Returns:
            ``{role: walk}`` for the input, the weight and, when they have
            block scales, their scales: ``walk(idx)`` is the request nest
            of the L1 tile at the L2 loop indices ``idx`` (a loop it does
            not name at 0) as ``(loops, width, offset)``: ``(count, byte
            stride)`` pairs, outermost first, the bytes of each request
            and the first one's byte offset in the buffer.
        """
        blockings = mapping.loop_blockings
        orders = mapping.loop_orders
        ic3 = self._extent(mapping, Loop.IC, 2)
        oc3 = self._extent(mapping, Loop.OC, 2)
        ic1 = self._extent(mapping, Loop.IC, 1)
        oc1 = self._extent(mapping, Loop.OC, 1)
        fy, fx = blockings[Loop.FY][1], blockings[Loop.FX][1]
        oy1, ox1 = blockings[Loop.OY][1], blockings[Loop.OX][1]
        hs, ws = self.stride
        y_in = (oy1 * blockings[Loop.OY][2] - 1) * hs + fy
        x_in = (ox1 * blockings[Loop.OX][2] - 1) * ws + fx
        ic_dim = mapping.loop_partitionings[Loop.IC][0]
        oc_dim = mapping.loop_partitionings[Loop.OC][0]
        block = self.scale_block_size

        def packed_width(lanes, bits, count):
            row_bits = lanes * bits
            factor = math.lcm(row_bits, self.sram_bandwidth) // row_bits
            return lanes * (factor if count and count % factor == 0 else 1)

        input_order = sorted(
            (Loop.IC, Loop.OY, Loop.OX), key=lambda i: -orders[i][1]
        )

        def input_walk(channels3, channels1, chunk, bits):
            pitch_in = channels3 * bits / 8
            width = chunk * bits / 8
            requests = math.ceil(channels1 / chunk)

            def walk(idx):
                y0 = idx.get(Loop.OY, 0) * oy1 * hs
                x0 = idx.get(Loop.OX, 0) * ox1 * ws
                sy, sx = (hs if fy == 1 else 1), (ws if fx == 1 else 1)
                ny = min(
                    oy1 if fy == 1 else oy1 * hs + fy - 1,
                    (y_in - 1 - y0) // sy + 1,
                )
                nx = min(
                    ox1 if fx == 1 else ox1 * ws + fx - 1,
                    (x_in - 1 - x0) // sx + 1,
                )
                scans = {
                    Loop.IC: (requests, width),
                    Loop.OY: (ny, sy * x_in * pitch_in),
                    Loop.OX: (nx, sx * pitch_in),
                }
                loops = tuple(scans[i] for i in input_order)
                offset = (y0 * x_in + x0) * pitch_in
                offset += idx.get(Loop.IC, 0) * channels1 * bits / 8
                return loops, width, offset

            return walk

        def weight_walk(rows3, rows1, chunk, bits):
            pitch_w = oc3 * bits / 8
            beat_w = oc1 * bits / 8
            width = chunk * bits / 8
            loops = (
                (fy * fx, rows3 * pitch_w),
                (math.ceil(rows1), pitch_w),
                (oc1 // chunk, width),
            )

            def walk(idx):
                c0 = idx.get(Loop.IC, 0) * rows1
                k_off = idx.get(Loop.OC, 0) * beat_w
                return loops, width, c0 * pitch_w + k_off

            return walk

        input_chunk = packed_width(
            ic_dim, self.input_dtype_width, blockings[Loop.IC][1]
        )
        weight_chunk = packed_width(
            oc_dim,
            self.weight_dtype_width,
            0 if self.weight_transposed else blockings[Loop.OC][1],
        )
        walks = {
            Role.INPUT: input_walk(
                ic3, ic1, input_chunk, self.input_dtype_width
            ),
            Role.WEIGHT: weight_walk(
                ic3, ic1, weight_chunk, self.weight_dtype_width
            ),
        }
        if self.input_scale_width:
            walks[Role.INPUT_SCALE] = input_walk(
                ic3 / block, ic1 / block, 1, self.input_scale_width
            )
        if self.weight_scale_width:
            walks[Role.WEIGHT_SCALE] = weight_walk(
                ic3 / block, ic1 / block, oc_dim, self.weight_scale_width
            )
        return walks

    def _bank_switch_cycles(self, mapping):
        """Cycles one L3 step's input and weight streams lose to bank
        switches, per role (``BANK_SWITCH_CYCLES`` each).

        Follow each one's walk of its tile buffer (``_operand_walks``).
        Buffers start on banks; input scales are not included.
        A weight tile held across spatial loops is not refetched by them.
        """
        if not self.bank_size:
            return {}
        blockings = mapping.loop_blockings
        orders = mapping.loop_orders
        walks = self._operand_walks(mapping)
        input_walk = walks[Role.INPUT]
        weight_walk = walks[Role.WEIGHT]
        held = ()
        if blockings[Loop.IC][2] == 1:
            held = tuple(
                loop
                for loop in (Loop.OX, Loop.OY)
                if orders[loop][2] < orders[Loop.OC][2]
            )
        return {
            Role.INPUT: BANK_SWITCH_CYCLES
            * self._stream_switches(
                mapping,
                (Loop.OX, Loop.OY, Loop.IC),
                input_walk,
                affine=blockings[Loop.FY][1] == blockings[Loop.FX][1] == 1,
            ),
            Role.WEIGHT: BANK_SWITCH_CYCLES
            * self._stream_switches(
                mapping, (Loop.OC, Loop.IC), weight_walk, held, affine=True
            ),
        }

    def _tail_bank_switch_cycles(self, mapping, tiled, facts):
        """Fused-operand read latency, charged only on a finishing pass.

        A riding tail uses MatrixOps' filtered L2/L1 output loops. A
        separate vector pass scans the finished output tile in storage
        order. Broadcast dimensions have zero address stride. Multi-beat
        requests overlap part of the bank-switch drain (two beats lose
        seven cycles, versus eight for one), as in pool_bank_switch_cycles.
        """
        if not self.bank_size:
            return {}
        blockings, orders = mapping.loop_blockings, mapping.loop_orders
        dims_out = (Loop.ON, Loop.OY, Loop.OX, Loop.OC)
        oc_dim = mapping.loop_partitionings[Loop.OC][0]
        l1_order = sorted(dims_out, key=lambda i: -orders[i][1])
        result = {}
        for name, dims, bits in facts.riding:
            strides = {}
            pitch = bits / 8
            for dim in reversed(dims_out):
                strides[dim] = pitch if dim in dims else 0
                if dim in dims:
                    pitch *= self._extent(mapping, dim, 2)
            lanes = oc_dim if Loop.OC in dims else 1
            width = math.ceil(lanes * bits / 8)

            def tile_walk(idx):
                offset = sum(
                    idx.get(d, 0) * self._extent(mapping, d, 1) * strides[d]
                    for d in dims_out
                )
                loops = tuple(
                    (
                        blockings[d][1],
                        strides[d] * mapping.loop_partitionings[d][0],
                    )
                    for d in l1_order
                )
                return loops, width, offset

            if tiled:
                switches = self._stream_switches(
                    mapping, dims, tile_walk, (Loop.IC, Loop.FX, Loop.FY)
                )
            else:
                loops = tuple(
                    (
                        blockings[d][1] * blockings[d][2],
                        strides[d] * mapping.loop_partitionings[d][0],
                    )
                    for d in dims_out
                )
                switches = strided_bank_walk(loops, width, self.bank_size)[0]
            beats = math.ceil(width * 8 / self.sram_bandwidth)
            result[name] = switches * max(1, BANK_SWITCH_CYCLES + 1 - beats)
        return result

    def _tail_stall(self, mapping, placement, slot, step, price, facts):
        """How many cycles per L2 block does the array lose to the tail's
        burst landing on a bank one of its lockstep streams reads?

        The input, the weight and their block scales are fetched one L1
        sweep ahead (``blockings[IC][2]`` sweeps to a block), so each
        sweep's fetch must land within the sweep before it.  A finished
        block's tail words -- its output, output scales and riding
        operands -- leave together as the next block starts, and the
        bank's round-robin port lets them through at the tail's beats per
        request round for every grant of the busiest stream pending there,
        or in the sweep's free cycles when that is more.  A landed sweep
        costs the larger of its compute and the bank's words; what the
        landing adds beyond the room the block's ``price`` leaves above
        the bank's own sweeps is its stall (``_landing_excess``), the
        busiest bank's on each landing.

        Which streams a landing meets: the tail of block ``b`` lands on
        block ``b + 1`` of the same step, meeting every stream in the
        step's slot ``slot``; the last block's lands on the next step's
        first block, whose refetched streams are in slot ``slot + 1``.  A
        stream held over several steps keeps the slot it was loaded in, so
        it is in each of its slots on an equal share of the steps.  On each
        landed sweep a stream moves the words its address walk of that
        sweep (``_operand_walks``) reads from the bank, the bank's bytes of
        its buffer taken from the layout ``plan_memory`` gives the
        placement (``banks.planned_bank_shares``).  The bank's other
        buffers, the SpMM unit's drain among them, spread over the block.

        Args:
            mapping: The mapping.
            placement: Its ``Placement``.
            slot: The slot the step's tail is in.
            step: The mapping's :class:`StepStreams`.
            price: The block's price before the stall: its phase price
                (``banks.phase_cycles``), or the CSR reads' floor
                (``_csr_collision_floor``) when higher.
            facts: The tiling's :class:`ListFacts`.

        Returns:
            The step's stall over its L2 blocks, per block.

        Raises:
            CannotFuse: A buffer holding two of the array's lockstep
                operands meets a tail landing: where each lies in it is not
                modeled, so the tiling is not priced (``OpModel.price``).
        """
        blockings = mapping.loop_blockings
        sweeps = blockings[Loop.IC][2]
        if sweeps == 1 or not placement.groups or not self.bank_size:
            return 0.0
        slot_counts = tuple(placement.slots.items())

        def layout(at):
            return planned_bank_shares(
                placement.groups, facts.sizes, slot_counts, self.bank_size, at
            )

        words = step.counts.block_words
        riding = {name for name, _, _ in facts.riding}
        tail_buffers = set()
        stream_buffers = set()
        for name, roles in facts.bank_roles.items():
            for role in roles:
                if role in _TAIL_ROLES or role in riding:
                    tail_buffers.add(name)
                elif role in _LOCKSTEP_DIMS:
                    stream_buffers.add(name)
        # Bank groups never share a bank, so a tail meets a stream only in
        # a group holding both.
        if not any(
            tail_buffers.intersection(group)
            and stream_buffers.intersection(group)
            for group in placement.groups
        ):
            return 0.0
        tails = self._tail_landings(mapping, layout(slot), words, facts)
        if not tails:
            return 0.0
        steps = self._l3_blocks(mapping)
        streams = []
        held_depth = 1
        for name, roles in facts.bank_roles.items():
            for role in roles:
                if role not in _LOCKSTEP_DIMS or not words.get(role):
                    continue
                loads = self._l3_loads(mapping, _LOCKSTEP_DIMS[role])
                held = steps > 1 and loads < steps
                if held:
                    held_depth = max(held_depth, placement.slots.get(name, 1))
                streams.append((role, name, held))
        others = [
            (name, words[role])
            for name, roles in facts.bank_roles.items()
            for role in roles
            if role in words
            and role not in _LOCKSTEP_DIMS
            and role not in _TAIL_ROLES
            and role not in riding
        ]
        others += [(drain.buffer, drain.beats) for drain in step.counts.drains]
        sweep_compute = step.counts.array_cycles / sweeps
        sizes = dict(facts.sizes)

        def crowded(stream_slot, held_slot):
            # The banks a landing meeting the refetched streams of slot
            # ``stream_slot`` and the held ones of their slot ``held_slot``
            # may stall: ``(bank, tail words, beats per grant, the streams
            # it meets, the others' words a sweep)`` for each tail bank where
            # the tail does not fit beside every stream at its whole rate.
            # A stream met is ``(role, name, low, high, whole)``: the byte
            # range of its buffer on the bank, and whether that is all of it.
            found = []
            for bank, (tail_words, beats_per_grant) in tails.items():
                met = []
                for role, name, held in streams:
                    at = stream_slot
                    if held:
                        at = held_slot % placement.slots.get(name, 1)
                    pairs = layout(at).get(name, ())
                    low = 0.0
                    for key, share in pairs:
                        high = low + share * sizes[name]
                        if key == bank:
                            met.append((role, name, low, high, len(pairs) == 1))
                            break
                        low = high
                if not met:
                    continue
                spread = (
                    sum(
                        count * share
                        for name, count in others
                        for key, share in layout(stream_slot).get(name, ())
                        if key == bank
                    )
                    / sweeps
                )
                rates = [words[role] / sweeps for role, *_ in met]
                free = sweep_compute - sum(rates) - spread
                if (
                    free >= beats_per_grant * max(rates)
                    and tail_words <= sweeps * free
                ):
                    continue
                for _, name, *_ in met:
                    played = facts.bank_roles[name]
                    if sum(role in _LOCKSTEP_DIMS for role in played) > 1:
                        raise CannotFuse(
                            f"buffer {name} holds the array's operands "
                            f"{played} beside a tail: where each lies in it "
                            "is not modeled, so its address walk and tail "
                            "stall cannot be priced",
                            not_built=True,
                        )
                found.append((bank, tail_words, beats_per_grant, met, spread))
            return found

        # Each kind of landing: the slot of the refetched streams it meets
        # and how many of the step's blocks it lands on, the first block
        # included only for the next step's.
        kinds = [(slot, False)]
        if steps > 1:
            kinds.append((slot + 1, True))
        crowding = {
            (stream_slot, held_slot): crowded(stream_slot, held_slot)
            for stream_slot, _ in kinds
            for held_slot in range(held_depth)
        }
        if not any(crowding.values()):
            return 0.0
        walks = self._operand_walks(mapping)
        nest = sorted(
            (
                loop
                for loop in range(len(Loop))
                if loop != Loop.IC and blockings[loop][2] > 1
            ),
            key=lambda loop: -mapping.loop_orders[loop][2],
        )
        blocks = [
            dict(zip(nest, index))
            for index in itertools.product(
                *(range(blockings[loop][2]) for loop in nest)
            )
        ]
        # A stream's request nest over a block depends on the mapping and
        # on the block's indices along the loops the stream's tile spans,
        # not on the placement or the slot: kept for every price of the
        # mapping.
        if self.block_nests_of[0] is not mapping:
            self.block_nests_of = (mapping, {})
        nests = self.block_nests_of[1]

        def nest_of(role, block):
            # The stream's request nest over ``block``: ``(loops, width,
            # sweep stride, offset, span)``.
            own = tuple(block.get(loop, 0) for loop in _LOCKSTEP_DIMS[role])
            if (role, own) not in nests:
                loops, width, offset = walks[role]({**block, Loop.IC: 0})
                stride = walks[role]({**block, Loop.IC: 1})[2] - offset
                span = width + (sweeps - 1) * stride
                span += sum((count - 1) * step for count, step in loops)
                nests[role, own] = (loops, width, stride, offset, span)
            return nests[role, own]

        def block_starts(role):
            # The byte each block's reads start at, in block order, and the
            # widest span a block reads: a block's first read moves with its
            # indices by the same bytes every step, and the first block
            # reads the widest span (only the last one's halo is clipped).
            if (role, None) not in nests:
                _, _, _, start, widest = nest_of(role, {})
                steps_of = [
                    nest_of(role, {loop: 1})[3] - start for loop in nest
                ]
                starts = [
                    start + sum(map(operator.mul, block.values(), steps_of))
                    for block in blocks
                ]
                nests[role, None] = (starts, widest)
            return nests[role, None]

        def block_reads(role, low, high, whole, number):
            # Where a stream's reads over block ``number`` meet the bytes
            # ``[low, high)`` of its buffer: ``None`` when all of them do,
            # ``()`` when none does, else ``(loops, width, sweep stride,
            # low, high)``, the range counted from the block's first read
            # and cut to the bytes it reads, so blocks that meet the bank
            # alike share a key.  Most blocks are placed by their start
            # alone (``block_starts``), without their nest.
            if whole:
                return None
            starts, widest = block_starts(role)
            offset = starts[number]
            if high <= offset or low >= offset + widest:
                return ()
            if low <= offset and offset + widest <= high:
                return None
            loops, width, stride, offset, span = nest_of(role, blocks[number])
            return (
                loops,
                width,
                stride,
                min(max(low - offset, 0.0), span),
                min(max(high - offset, 0.0), span),
            )

        def shares(reads, per_sweep):
            # The share of a stream's block reads on the bank, or each
            # sweep's (``_range_read_shares``): all of them, an equal share
            # each sweep, or none.
            if reads is None:
                return (1 / sweeps,) * sweeps if per_sweep else 1.0
            if not reads:
                return (0.0,) * sweeps if per_sweep else 0.0
            return _range_read_shares(*reads[:3], sweeps, *reads[3:], per_sweep)

        def landing_cost(entry, reads):
            # The stall of the landing ``entry`` of the crowd whose streams'
            # block reads meet its bank as ``reads``.
            _, tail_words, per_grant, met, spread = entry
            rates = [words[role] / sweeps for role, *_ in met]
            on_bank = [
                words[role] * shares(where, False)
                for (role, *_), where in zip(met, reads)
            ]
            # No sweep reads more of a stream than its rate or its words on
            # the bank: when the tail fits even so, it lands without a
            # stall.
            most = [min(rate, count) for rate, count in zip(rates, on_bank)]
            room = sweeps * (sweep_compute - spread) - sum(on_bank)
            if (
                sum(most) + spread + per_grant * max(most) <= sweep_compute
                and tail_words <= room
            ):
                return 0.0
            sweeps_on_bank = [
                tuple(words[role] * part for part in shares(where, True))
                for (role, *_), where in zip(met, reads)
            ]
            return _landing_excess(
                sweeps_on_bank,
                spread,
                tail_words,
                per_grant,
                sweep_compute,
                price,
            )

        stall = 0.0
        for (stream_slot, next_step), held_slot in itertools.product(
            kinds, range(held_depth)
        ):
            crowd = crowding[stream_slot, held_slot]
            if not crowd:
                continue
            # A block's tail lands on the next block of the step; the last
            # one's on the next step's first.
            numbers = range(1) if next_step else range(1, len(blocks))
            # Each bank's stall on each block landed on, priced once for
            # the blocks whose streams meet the bank alike.
            stalls = []
            for entry in crowd:
                keys = [
                    tuple(
                        block_reads(role, *where, number)
                        for role, _, *where in entry[3]
                    )
                    for number in numbers
                ]
                cost_of = {key: landing_cost(entry, key) for key in set(keys)}
                stalls.append([cost_of[key] for key in keys])
            # Each landing stalls as long as its busiest bank does.
            stall += sum(map(max, *stalls)) if len(stalls) > 1 else sum(*stalls)
        return stall / held_depth / len(blocks)

    def _tail_landings(self, mapping, shares, words, facts):
        """Which banks does a finished L2 block's tail land on in the layout
        ``shares``, moving ``words`` per role?

        The output's beats and its scales leave on two requesters, every
        beat and every scale a request of its own; a fused operand is
        fetched once per output vector.  A role split over banks sends each
        its share of the requests.

        Returns:
            ``{bank: (tail words, beats per request round)}``: the tail's
            words on the bank, and how many of them the bank serves for
            each grant to another requester.
        """
        blockings = mapping.loop_blockings
        vectors = math.prod(
            blockings[loop][1] for loop in (Loop.OC, Loop.OY, Loop.OX)
        )
        oc_dim = mapping.loop_partitionings[Loop.OC][0]
        riding_dims = {name: dims for name, dims, _ in facts.riding}
        local = {}
        requests = {}
        for name, pairs in shares.items():
            for role in facts.bank_roles[name]:
                if role not in _TAIL_ROLES and role not in riding_dims:
                    continue
                count = words.get(role, 0)
                if not count:
                    continue
                if role is Role.OUTPUT:
                    out = vectors * oc_dim
                    issued = self._bus_words(out, facts.output_dtype_width)
                elif role is Role.OUTPUT_SCALE:
                    issued = math.ceil(vectors * oc_dim / self.scale_block_size)
                elif Loop.OC in riding_dims[role]:
                    issued = vectors
                else:
                    issued = count
                for bank, share in pairs:
                    local[bank] = local.get(bank, 0.0) + count * share
                    requests.setdefault(bank, []).append(issued * share)
        return {
            bank: (tail_words, tail_words / max(requests[bank]))
            for bank, tail_words in local.items()
        }

    def streams(self, mapping):
        """What does one grid step of ``mapping`` stream, phase by phase
        (:class:`StepStreams`)?  Its counts (``_step_counts``), with the
        step's bank-switch round trips (``_step_switches``), each role's
        words streamed on the buffers that play it (``_role_streams``)."""
        facts = self.facts(mapping)
        switches, tail_switches = self._step_switches(mapping, facts)
        counts = self._step_counts(mapping, facts, switches, tail_switches)
        riding = None
        if counts.riding_words is not None:
            riding = Phase(
                self._role_streams(counts.riding_words, facts),
                counts.riding_rows,
            )
        return StepStreams(
            block=Phase(
                self._role_streams(counts.block_words, facts) + counts.drains,
                counts.block_cycles,
            ),
            fill=Phase(self._role_streams(counts.fill_words, facts), 0),
            riding=riding,
            counts=counts,
        )

    def _step_counts(self, mapping, facts, switches, tail_switches):
        """What does one grid step of ``mapping`` move, phase by phase
        (:class:`StepCounts`), its streams idling ``switches`` and its
        riding operands ``tail_switches`` on bank switches, per role?

        An L2 output block's streams are the bus words of every operand
        role: the every-round operands of its L1 sub-tiles, the accumulator
        read back and rewritten while the reduction is split, the finished
        tile and the tail's operands when it is not, the round trips a
        stream idles for when it changes bank (spread over the step's
        blocks), and, for an outlier GEMM, the SpMM unit's drain of each of
        its column blocks, which runs beside the array's next column block
        (``_drain_streams``).  Its own cycles are the matrix unit's: its
        systolic passes, each weight tile costing the longer of its loading
        and the rows streamed through it, plus the back-pressure a
        single-buffered accumulator takes while the tail drains each
        finished tile against ``DIRECT_PATH_BUFFER_ROWS`` rows of
        buffering; for an outlier GEMM, no fewer than the SpMM unit's own
        cycles for those drains (``_spmm_drain_cycles``), so the block
        costs the larger of the array and the drain.  The first fill is
        the first L1 tile's operands alone; the riding half is the riding
        operands read, the finished tile and its scales written, and in a
        split reduction's last round the running sum read back, each with
        its bank-switch round trips, at one output row a cycle.

        Reads the mapping's loop orders: the held weight and the L1 sweep
        need them.
        """
        blockings = mapping.loop_blockings
        orders = mapping.loop_orders
        partitionings = mapping.loop_partitionings

        # --- L1: weight-reuse tile timing ---
        sa_weight_loading_time = partitionings[Loop.IC][0]

        first_non_ox_oy_index = 6
        for i in range(len(Loop)):
            if i == Loop.OX or i == Loop.OY:
                continue
            if orders[i][1] < first_non_ox_oy_index:
                first_non_ox_oy_index = orders[i][1]

        weight_reuse_tile_size = 1
        for i in range(len(Loop)):
            if orders[i][1] < first_non_ox_oy_index:
                weight_reuse_tile_size *= blockings[i][1]
        weight_reuse_tile_time = max(
            sa_weight_loading_time, weight_reuse_tile_size
        )

        num_remaining_l1_tiles = 1
        for i in range(len(Loop)):
            if orders[i][1] >= first_non_ox_oy_index:
                num_remaining_l1_tiles *= blockings[i][1]
        num_remaining_l1_tiles *= blockings[Loop.IC][2]
        computation_l1_time = weight_reuse_tile_time * num_remaining_l1_tiles

        # --- the finished L1 output tile: its vectors, and the bus beats the
        # tail spends on each -- storing it, and reading a fused operand
        # alongside when one is wider than the port ---
        num_k = blockings[Loop.IC][3]
        output_size = 1
        for loop in [Loop.OC, Loop.OY, Loop.OX]:
            output_size *= blockings[loop][1]
        oc_dim = partitionings[Loop.OC][0]
        output_width = (
            facts.accum_dtype_width if num_k > 1 else facts.output_dtype_width
        )
        riding_bits = [
            bits * (oc_dim if Loop.OC in dims else 1)
            for _, dims, bits in facts.riding
        ]
        # A split reduction's rounds but the last store partials: no scales,
        # and no riding operand read beside them.
        vector_beats = output_vector_beats(
            output_width * oc_dim,
            facts.output_scale_width if num_k == 1 else 0,
            riding_bits if num_k == 1 else (),
            self.sram_bandwidth,
        )

        # Without a bank to park the finished tile in, its vectors leave the
        # array one per step during the last reduction pass of each weight
        # tile -- as one burst of the whole tile when the OC passes are
        # adjacent (no filter loops at L1), else as OC1 bursts of one spatial
        # tile -- and the tail drains them at ``vector_beats`` apiece.  The
        # path holds ``DIRECT_PATH_BUFFER_ROWS`` of them, each worth
        # ``vector_beats`` beats of the backlog; past that the array runs at
        # the tail's pace for the rest of the burst.  A narrow tail rides
        # the pass even with a second accumulator bank (``tile_parks``) and
        # pays like a single-buffered one.
        parked = tile_parks(
            self.config.double_buffered_accum_buffer,
            output_width * oc_dim,
            riding_bits,
            self.sram_bandwidth,
        )
        if not parked:
            burst_vectors = weight_reuse_tile_size
            burst_cycles = weight_reuse_tile_time
            bursts = blockings[Loop.OC][1]
            if blockings[Loop.FX][1] * blockings[Loop.FY][1] == 1:
                burst_vectors *= bursts
                burst_cycles *= bursts
                bursts = 1
            buffered_beats = vector_beats * DIRECT_PATH_BUFFER_ROWS
            computation_l1_time += bursts * max(
                0, burst_vectors * vector_beats - burst_cycles - buffered_beats
            )

        # --- L2: outer spatial-tile loop ---
        l2_blocks = 1
        for i in range(len(Loop)):
            if i != Loop.IC:
                l2_blocks *= blockings[i][2]

        # --- bus traffic of one L2 output block: the loads of its L1
        # sub-tiles, then what the vector unit moves for the block itself ---
        loads = self._load_words(mapping)
        words = {
            role: count * blockings[Loop.IC][2] for role, count in loads.items()
        }
        # With the whole reduction inside the block, a weight tile whose L2
        # loop is outside the spatial ones is fetched once and held across
        # them (the input is refetched every block), so its words are spread
        # over the blocks that reuse it.
        held = 1
        if blockings[Loop.IC][2] == 1:
            for loop in [Loop.OX, Loop.OY]:
                if orders[loop][2] < orders[Loop.OC][2]:
                    held *= blockings[loop][2]
            words[Role.WEIGHT] /= held
            words[Role.WEIGHT_SCALE] /= held
        # The bias is read once per output tile: spread over its rounds.
        words[Role.BIAS] = (
            self._bus_words(self._extent(mapping, Loop.OC, 1), self.bias_width)
            / num_k
        )
        output_elems = 1
        for loop in [Loop.OC, Loop.OY, Loop.OX, Loop.ON]:
            output_elems *= self._extent(mapping, loop, 1)
        running = Role.SCRATCH
        if facts.running is not None:
            running = facts.role_of[facts.running]
        if num_k > 1 and not facts.staged:
            # A split reduction reads the running partial back through the
            # same single-ported bank it writes the new one to.
            words[running] = words.get(running, 0) + 2 * self._bus_words(
                output_elems, facts.accum_dtype_width
            )
        elif facts.staged:
            # A staged round parks its tile in scratch for a later pass to
            # read back.
            words[Role.SCRATCH] = self._bus_words(
                output_elems, facts.output_dtype_width
            )
        else:
            words.update(self._tail_words(mapping, 1, facts))
        # A stream that changes bank idles its port for a round trip each
        # time; spread the step's switches over its output blocks.
        for role, cycles in switches.items():
            words[role] = words.get(role, 0) + cycles / l2_blocks
        block_cycles = computation_l1_time
        spmm_drain = 0.0
        drains = ()
        if self.outlier_rate:
            # The SpMM unit drains each column block while the array
            # computes the next one, which reads the same slot.
            columns = blockings[Loop.OC][1]
            spmm_drain = self._spmm_drain_cycles(mapping)
            drains = tuple(
                Stream(stream.buffer, stream.beats * columns)
                for stream in self._drain_streams(mapping, facts)
            )
            block_cycles = max(computation_l1_time, columns * spmm_drain)
        tail = None
        rows = 0
        if not facts.staged and VECTOR_UNIT in facts.finishing.units:
            tail = self._tail_words(mapping, 2, facts)
            for role, cycles in tail_switches.items():
                tail[role] += cycles
            rows = self._tile_rows(mapping)
            if facts.running is not None:
                tail[running] = tail.get(running, 0) + self._bus_words(
                    rows * oc_dim, facts.accum_dtype_width
                )
        return StepCounts(
            block_words=words,
            drains=drains,
            block_cycles=block_cycles,
            array_cycles=computation_l1_time,
            spmm_drain=spmm_drain,
            fill_words=loads,
            riding_words=tail,
            riding_rows=rows,
            l2_blocks=l2_blocks,
            parked=parked,
            drain_vectors=output_size,
            vector_beats=vector_beats,
        )

    def _drain_streams(self, mapping, facts):
        """What does the SpMM unit stream draining one column block of an
        outlier GEMM?

        Each of the block's rows holds the layer's mean outliers, ``K slice
        x outlier_rate`` of them.  Per row the unit reads their column
        indices in whole packs of a bank beat (``fetch_input_indices``) and
        their values likewise (``fetch_input_data``), and gathers one weight
        row per outlier, the beats of one ``oc_dim``-wide row
        (``fetch_weight``), from the weight buffer; it reads one beat of row
        pointers per ``NUM_META - 1`` rows (``fetch_input_indptr`` keeps a
        pack of ``NUM_META`` pointers for that many rows).

        Returns:
            The ``Stream``s of one column block.

        Raises:
            NotImplementedError: The pass list holds no buffer for one of
                the CSR's three arrays.
        """
        ext = lambda loop: self._extent(mapping, loop, 1)
        rows = ext(Loop.OX) * ext(Loop.OY) * ext(Loop.ON)
        outliers = self._extent(mapping, Loop.IC, 2) * self.outlier_rate
        oc_dim = mapping.loop_partitionings[Loop.OC][0]
        gathers = (
            rows * outliers * self._bus_words(oc_dim, self.weight_dtype_width)
        )
        weights = facts.weight_buffers or (Role.WEIGHT,)
        streams = [Stream(name, gathers) for name in weights]
        for index, (name, bits) in enumerate(facts.csr_reads):
            if bits is None:
                raise NotImplementedError(
                    "an outlier GEMM whose pass list holds no buffer for "
                    f"its CSR's {name or Role.CSR.value}: its SpMM reads "
                    "have no bank to be priced on"
                )
            per_beat = max(1, self.sram_bandwidth // bits)
            if index == 0:
                # The row pointers.
                beats = rows / max(1, per_beat - 1)
            else:
                beats = rows * math.ceil(outliers / per_beat)
            streams.append(Stream(name, beats))
        return tuple(streams)

    def matrix_cycles(
        self, mapping, placement, slot, shares, facts, step, riding_pace
    ):
        """The terms of one L3 grid step in slot ``slot``, laid out as
        ``shares``.

        Its steady span is the L2 sweep of output blocks, each its phase's
        price (``step.block``, ``banks.phase_cycles``): the busiest of the
        matrix unit, an outlier GEMM's SpMM drain beside it and the
        scratchpad banks with the step's streams on them; no less than the
        array takes once its no-slack streams lose their cycles to the
        SpMM unit's CSR reads on their banks (``_csr_collision_floor``);
        plus the stall the tail's burst inflicts where it lands on a bank
        one of the array's lockstep streams reads (``_tail_stall``).  Its
        ramps -- the first buffer fill, the systolic skew, the last parked
        tile's drain or, for an outlier GEMM, the SpMM's drain of the last
        column block when longer -- come beside it, for ``cost`` to charge
        once per sweep.  The steady span is also the reporting model's
        per-step utilization denominator.

        The step's done trails the array's last reduction row by its
        completion: the systolic skew, then the parked tile's drain -- the
        last L1 output tile read out at the riding half's pace when ops
        ride the pass, the tail's busiest port's beats per vector when
        none does.  A round that starts only at that done idles the array
        for its refill too: its first L1 tile's operands land before the
        array runs it.

        Args:
            mapping: The mapping to price.
            placement: Its ``Placement``.
            slot: The slot the step runs in.
            shares: Its placement's layout in that slot
                (``slot_layouts``), or ``None`` when nothing shares a
                bank.
            facts: The tiling's :class:`ListFacts`.
            step: The mapping's :class:`StepStreams`.
            riding_pace: Cycles the ops riding the finishing pass take per
                output row in this layout, ``None`` when none ride it.

        Returns:
            The step's ``PassTiming``: the buffer fill or refill, the steady
            span, the skew, the drain and whether the tile parks.
        """
        # The matrix unit and the vector unit are pipelined -- one drains a
        # tile while the other computes the next -- so a block costs the
        # busiest of them and the banks.
        price = phase_cycles(step.block, shares)
        counts = step.counts
        # The tail's words do not spread over the block: they land as a
        # burst on a few of its sweeps, and on a bank that feeds one of the
        # array's ping-pong buffers they can outrun the sweeps they land on.
        # The tail's stall counts beyond the block's price with the CSR
        # reads' losses in it, so the two never charge the same cycles.
        floor = max(
            price, self._csr_collision_floor(step, shares, price, facts)
        )
        block_time = floor + self._tail_stall(
            mapping, placement, slot, step, floor, facts
        )
        skew = systolic_skew(self.config.pe_array_size)
        drain = 0
        if counts.parked:
            drain = parked_drain(
                counts.drain_vectors, counts.vector_beats, riding_pace
            )
        drain = max(drain, counts.spmm_drain)
        return PassTiming(
            phase_cycles(step.fill, shares),
            counts.l2_blocks * block_time,
            skew,
            drain,
            counts.parked,
        )

    def _csr_collision_floor(self, step, shares, price, facts):
        """How many cycles does an L2 block take at least once its no-slack
        streams lose cycles to the SpMM unit's CSR reads on their banks, in
        the layout ``shares``, the block priced at ``price``?

        The array consumes its input and the input's block scales as they
        land, so a beat another requester takes on the bank while one of
        them waits there is a cycle the array waits (round robin: one grant
        per beat).  The CSR reads land on each bank at an even rate ``r`` over
        the block, their beats there over ``price``, so a stream with ``n``
        beats on that bank waits there for its own beats and the reads
        landing meanwhile, ``n r / (1 - r)`` of them.  The block takes the
        matrix unit's own cycles plus every such loss, and each stream's
        beats plus its own losses.  0 without a CSR or a layout.
        """
        if not shares or not step.counts.drains:
            return 0.0
        csr_buffers = {name for name, _ in facts.csr_reads}
        reads_on = {}
        for drain in step.counts.drains:
            if drain.buffer not in csr_buffers:
                continue
            for bank, share in shares.get(drain.buffer, ()):
                reads_on[bank] = reads_on.get(bank, 0.0) + drain.beats * share
        if not reads_on:
            return 0.0
        words = step.counts.block_words
        lost = 0.0
        slowest = 0.0
        for name, roles in facts.bank_roles.items():
            for role in roles:
                if role not in _NO_SLACK_ROLES or not words.get(role):
                    continue
                stream_lost = 0.0
                for bank, share in shares.get(name, ()):
                    # The bank serves these reads and the stream's beats
                    # within the price, so the rate stays below 1.
                    rate = reads_on.get(bank, 0.0) / price
                    stream_lost += words[role] * share * rate / (1 - rate)
                lost += stream_lost
                slowest = max(slowest, words[role] + stream_lost)
        return max(step.counts.array_cycles + lost, slowest)

    def _spmm_drain_cycles(self, mapping):
        """How many cycles does the SpMM unit take to drain one column block
        of ``R`` rows at its own pace?

        Each row holds ``k_block x outlier_rate`` outliers, each gathering
        the bus beats of one ``oc_dim``-wide row of weights (``num_words``,
        ``src/OperandUtils.h``) plus a bank switch's round trip when the
        weight tile spans several banks; a row takes those beats and one
        exit cycle, and no less than ``SPMM_ROW_INPUT_FLOOR``.  What it
        loses to other streams on its banks is the block phase's price
        (``_drain_streams``).
        """
        rows = 1
        for loop in [Loop.OX, Loop.OY, Loop.ON]:
            rows *= self._extent(mapping, loop, 1)
        k_block = self._extent(mapping, Loop.IC, 2)
        oc_dim = mapping.loop_partitionings[Loop.OC][0]
        gather_beats = self._bus_words(oc_dim, self.weight_dtype_width)
        # Gathers hit random K rows of the weight tile; when it spans
        # several banks most consecutive gathers change bank and pay the
        # read path's round trip, as the streams above do.
        switch = 0.0
        if self.bank_size:
            weight_tile_bytes = (
                self._extent(mapping, Loop.OC, 2)
                * k_block
                * mapping.loop_blockings[Loop.FX][1]
                * mapping.loop_blockings[Loop.FY][1]
                * self.weight_dtype_width
                / 8
            )
            weight_banks = max(1, math.ceil(weight_tile_bytes / self.bank_size))
            switch = BANK_SWITCH_CYCLES * (1 - 1 / weight_banks)
        # The accumulator takes one gathered weight row a cycle and one exit
        # iteration a row (``src/spmm_unit/SpMMUnit.h:1102, 1111``).
        outliers = k_block * self.outlier_rate
        own_cycles = outliers * (gather_beats + switch) + 1
        return rows * max(own_cycles, SPMM_ROW_INPUT_FLOOR)

    @staticmethod
    def _tile_rows(mapping):
        """How many output rows -- vectors of ``oc_dim`` values -- does
        one L3 output tile hand the vector unit?"""
        blockings = mapping.loop_blockings
        return math.prod(
            blockings[loop][1] * blockings[loop][2]
            for loop in [Loop.OC, Loop.OY, Loop.OX]
        )

    def _step_switches(self, mapping, facts):
        """What do a step's streams idle for on bank switches, per role?

        Returns:
            ``(switches, tail switches)``: those of the step's matrix pass
            (``_bank_switch_cycles``, with the riding operands' walk of a
            single round's tail), and those of its riding operands alone
            (``_tail_bank_switch_cycles``): walking the array's output
            loops in a single round, the tile in storage order in a split
            reduction's last round.
        """
        switches = self._bank_switch_cycles(mapping)
        tail_switches = self._tail_bank_switch_cycles(
            mapping, facts.running is None, facts
        )
        if mapping.loop_blockings[Loop.IC][3] == 1 and not facts.staged:
            switches.update(tail_switches)
        return switches, tail_switches

    def cost(self, mapping, placement, bound=math.inf):
        """The kernel's latency under ``mapping`` laid out as ``placement``,
        the DRAM bytes its sweep moves, and one grid step's ``PassTiming``.

        The latency is that of the kernel's program as the reporting
        estimator times it (``_program_latency``): a pass of the matrix op
        at the step's terms (``matrix_cycles``), its riding half at the
        riding ops' phase (``StepStreams.riding``), any other pass at its mean
        cycles over the slot layouts (``pricing.mean_pass_cycles``), each
        DMA at the DRAM's, the sparse gather of a consumed outlier CSR's
        included (``facts.gather``).

        Args:
            mapping: The mapping to price, its loop orders
                included.
            placement: The ``Placement`` its buffers take: the bank groups
                whose layout the bus is priced per bank by, and each
                buffer's slots.
            bound: A latency above which the caller needs no exact price:
                a tiling whose program cannot finish within it
                (``_lower_bound``) is priced at that lower bound, and one
                whose DMAs, row feeds or blocks alone exceed it at that
                floor (``_floor``, ``_block_floor``), with no step terms.
        """
        facts = self.facts(mapping)
        # Before the step's terms, whose bank-switch walk is the dearest
        # part of a price.
        dram_bytes, dma_cycles, feeds = self._floor(
            mapping, facts, placement.slots
        )
        floor = max(dma_cycles, feeds)
        if floor <= bound:
            # _cheapest prices every placement of this mapping in turn.
            # The floor excludes bank layout and switch costs.
            floor = max(floor, self._cached_block_floor(mapping, facts))
        if floor > bound:
            return Cost(floor, dram_bytes)
        timing, vector_passes = self._step(mapping, placement, facts)
        lower = self._lower_bound(facts, vector_passes, timing, dma_cycles)
        if lower > bound:
            return Cost(lower, dram_bytes, timing)
        latency, timing, passes = self._program_latency(
            mapping, placement, facts, timing, vector_passes, bound
        )
        return Cost(latency, dram_bytes, timing, tuple(enumerate(passes)))

    def _floor(self, mapping, facts, slots):
        """What does ``mapping``'s sweep cost before any step is priced,
        its buffers at ``slots`` slots each, by name?

        Reads the scratchpad tile, the DRAM loop order and the slots alone,
        so every tiling sharing them has the same answer.

        Returns:
            ``(DRAM bytes, DMA cycles, row feeds)``: the bytes the sweep
            moves; the DMA engine's busy cycles, its transfers one after
            another in the program's whole cycles; and the row feeds of
            the array, which takes at least a cycle for each
            (``matrix_cycles``' steady span) and runs its matrix passes
            one after another.
        """
        # facts_of retains the facts for this model's lifetime. The L1/L2
        # split and their orders can change without changing this sweep.
        feeds = mapping_step_feeds(mapping) * facts.matrix_runs
        floor_key = (id(facts), tuple(slots.items()), feeds)
        if floor_key in self.floors_of:
            return self.floors_of[floor_key]
        dram_bytes = dma_cycles = 0
        for spec in facts.buffers + window_stored_outputs(facts.passes):
            if isinstance(spec, ScratchSpec):
                continue
            # Counted once per tiling and slot count.
            key = (id(facts), spec.name, slots.get(spec.name, 1))
            if key not in self.transfers_of:
                self.transfers_of[key] = slotted_transfers(
                    spec, facts.grid, key[2]
                )
            moved, cycles = swept_transfers(
                spec, self.transfers_of[key], facts.grid, self.config
            )
            dram_bytes += moved
            dma_cycles += cycles
        # An input loaded into a window is loaded on every step its loads
        # run (``window_load_guards``).
        for index, spec, _ in window_loaded_inputs(facts.passes):
            transfers = guarded_steps(
                window_load_guards(facts.passes[index], spec), facts.grid
            )
            moved = window_load_bytes(spec)
            dram_bytes += transfers * moved
            dma_cycles += transfers * dram_cycles(moved, self.config)
        if facts.gather is not None:
            for _, n_bytes, copies in facts.gather.copies(facts.grid):
                dram_bytes += copies * n_bytes
                dma_cycles += copies * dram_cycles(n_bytes, self.config)
        self.floors_of[floor_key] = (dram_bytes, dma_cycles, feeds)
        return dram_bytes, dma_cycles, feeds

    def _cached_block_floor(self, mapping, facts):
        """Share one order's floor across its pre-fit check and placements."""
        if self.block_floor_of[0] is not mapping:
            self.block_floor_of = (mapping, self._block_floor(mapping, facts))
        return self.block_floor_of[1]

    def _block_floor(self, mapping, facts):
        """How many cycles do the array's passes take at least under
        ``mapping``'s L1 split and loop orders, before any bank is looked
        at?

        Each L2 block takes at least its phase's cycles on no bank layout
        and with no bank switch (``_step_counts`` with none): the matrix
        unit's own cycles and each stream's beats, which a layout and the
        switches only add to (``banks.phase_cycles``).  The array's passes
        run one after another, each ``matrix_cycles``' steady span.
        """
        counts = self._step_counts(mapping, facts, {}, {})
        block = max(
            [
                counts.block_cycles,
                *counts.block_words.values(),
                *(stream.beats for stream in counts.drains),
            ]
        )
        return facts.matrix_runs * math.ceil(counts.l2_blocks * block)

    def _lower_bound(self, facts, vector_passes, timing, dma_cycles):
        """Cycles the kernel's program takes at least, in the program's
        whole cycles: the largest of the DMA engine's busy cycles
        (``dma_cycles``, every transfer one after another); the array's,
        every matrix pass's span one after another after the first pass's
        fill and before the last one's skew and drain; and the vector
        unit's, every vector pass and every riding half one after another,
        a staged riding half counted as free.

        Args:
            facts: The tiling's ``ListFacts``.
            vector_passes: Each pass on no matrix unit's ``_step`` terms.
            timing: The step's ``PassTiming``.
            dma_cycles: The DMA engine's busy cycles over the sweep.
        """
        span = math.ceil(timing.steady)
        riding = 0 if timing.riding is None else math.ceil(timing.riding)
        matrix = vector = 0
        for index, kernel_pass in enumerate(facts.passes):
            units = set(kernel_pass.units)
            if not units:
                # The CPU runs it.
                continue
            runs = facts.runs[index]
            if units & MATRIX_UNITS:
                matrix += runs * span
                if VECTOR_UNIT in units:
                    vector += runs * riding
            else:
                vector += runs * math.ceil(vector_passes[index][0])
        if matrix:
            matrix += math.ceil(timing.buffer_fill)
            matrix += math.ceil(timing.skew + timing.drain)
        return max(dma_cycles, matrix, vector)

    def _step(self, mapping, placement, facts):
        """One grid step of ``mapping`` laid out as ``placement``: the
        step's ``PassTiming`` -- the matrix pass's terms and its riding
        half's cycles, each the mean over the slot layouts its passes meet
        -- and, by index, each pass on no matrix unit's mean cycles over
        the layouts and its internal passes' starts
        (``pricing.mean_pass_cycles``, ``pricing.internal_pass_starts``).

        Args:
            mapping: The mapping.
            placement: The ``Placement`` its buffers take.
            facts: The tiling's ``ListFacts``.
        """
        slots = tuple(placement.slots.items())
        layouts = (None,)
        if placement.groups and self.bank_size:
            layouts = slot_layouts(
                placement.groups, facts.sizes, slots, self.bank_size
            )
        # The streams do not depend on the layout, and the search prices
        # each mapping under every placement its fit offers, one after
        # another.
        if self.streams_of[0] is not mapping:
            self.streams_of = (mapping, self.streams(mapping))
        step = self.streams_of[1]
        # A staged round's riding ops are priced as the first round's are,
        # within the array's span.
        ridings = [None] * len(layouts)
        if step.riding is not None:
            ridings = [phase_cycles(step.riding, shares) for shares in layouts]
        timings = [
            self.matrix_cycles(
                mapping,
                placement,
                slot,
                shares,
                facts,
                step,
                None if riding is None else riding / step.riding.unit_cycles,
            )
            for slot, (shares, riding) in enumerate(zip(layouts, ridings))
        ]
        timing = timings[0]
        if len(timings) > 1:
            # Whether the tile parks follows the tiling, not the layout.
            timing = PassTiming(
                *(
                    sum(getattr(t, term) for t in timings) / len(timings)
                    for term in _STEP_TERMS
                ),
                parked=timings[0].parked,
            )
        if step.riding is not None:
            timing = replace(timing, riding=sum(ridings) / len(ridings))
        key = (id(facts), placement.groups, slots)
        if key not in self.vector_passes_of:
            self.vector_passes_of[key] = {
                index: (
                    mean_pass_cycles(streams, layouts),
                    internal_pass_starts(facts.passes[index], streams, layouts),
                )
                for index, streams in facts.vector_streams.items()
            }
        return timing, self.vector_passes_of[key]

    def _program_latency(
        self, mapping, placement, facts, timing, vector_passes, bound
    ):
        """Cycles the kernel's program takes as the reporting estimator
        times it, and the step's ``PassTiming`` with what the banks the
        program's units share cost them: the program the pipelined builder
        and the sync pass make of the pass list
        (``step_program.kernel_program``), each pass at its terms in the
        estimator's whole cycles (``_pass_terms``,
        ``step_program.ProgramTimer``), the cycles a vector pass or a
        riding half and the array lose to the banks they share while the
        program runs them side by side added to both (``_beside_charge``).

        Args:
            mapping: The mapping.
            placement: The ``Placement``: its bank groups and each
                buffer's slots.
            facts: The tiling's ``ListFacts``.
            timing: The step's ``PassTiming``.
            vector_passes: Each pass on no matrix unit's ``_step`` terms.
            bound: ``cost``'s: a program slower than it before the banks'
                charge, which only adds cycles, is priced without it.

        Returns:
            ``(latency, timing, passes)``: ``passes`` each pass's
            ``PassTerms`` (``Cost.passes``), empty when the program is
            slower than ``bound`` before the banks' charge.
        """
        key = (id(facts), tuple(placement.slots.items()))
        if key not in self.programs_of:
            self.programs_of[key] = self._program(facts, placement.slots)
        program = self.programs_of[key]
        passes = self._pass_terms(
            mapping, facts, program, timing, vector_passes
        )
        beside = self._beside_key(placement, facts)
        latency, windows = self._timed(
            program, passes, beside is not None, bound
        )
        if latency > bound:
            return latency, timing, ()
        lost = self._beside_charge(
            facts, program, passes, placement, beside, windows
        )
        if not lost:
            return latency, timing, passes
        # Every matrix pass runs the step's terms: the array loses its mean
        # over their windows, and every riding half the mean over theirs; a
        # vector pass its own, in whole cycles.
        for riding, term in ((False, "steady"), (True, "riding")):
            charged = [
                lost[(index, riding)]
                for index, kernel_pass in enumerate(facts.passes)
                if set(kernel_pass.units) & MATRIX_UNITS
                and (index, riding) in lost
            ]
            if charged:
                mean = sum(cycles for cycles, _ in charged) / sum(
                    read for _, read in charged
                )
                timing = replace(timing, **{term: getattr(timing, term) + mean})
        vector_passes = {
            index: (
                (
                    cycles
                    + math.ceil(
                        lost[(index, False)][0] / lost[(index, False)][1]
                    )
                    if (index, False) in lost
                    else cycles
                ),
                starts,
            )
            for index, (cycles, starts) in vector_passes.items()
        }
        passes = self._pass_terms(
            mapping, facts, program, timing, vector_passes
        )
        return self._timed(program, passes, False)[0], timing, passes

    @staticmethod
    def _timed(program, passes, windowed, bound=math.inf):
        """How many cycles does ``program`` take under ``passes``, and in
        which compute windows (``ProgramTimer.latency``)?  Mappings of one
        tiling often charge the same terms: each set is timed once, again
        only when its windows are asked for and were not read.  Terms no
        faster than ones that ran past ``bound`` are not timed: the
        program takes at least those ones' cycles.

        Args:
            program: The tiling's ``_KernelProgram``.
            passes: Each pass's ``PassTerms``.
            windowed: Read the windows too; otherwise they may be
                ``None``.
            bound: A latency above which the caller needs no exact answer
                and no windows.

        Returns:
            ``(latency, windows)``; past ``bound``, ``latency`` may be a
            lower bound of the program's cycles, itself above ``bound``.
        """
        timed = program.timed_of.get(passes)
        if timed is None:
            for known, latency in program.too_slow:
                if latency > bound and all(
                    terms.no_faster_than(other)
                    for terms, other in zip(passes, known)
                ):
                    return latency, None
        if timed is None or (windowed and timed[1] is None):
            windows = [] if windowed else None
            latency = schedule.latency(program.timer, passes, windows)
            if latency is None:
                latency = program.timer.latency(passes, windows)
            timed = latency, windows
            program.timed_of[passes] = timed
            if timed[0] > bound:
                program.too_slow.append((passes, timed[0]))
        return timed

    def _pass_terms(self, mapping, facts, program, timing, vector_passes):
        """What does each pass of the program cost, in the estimator's whole
        cycles (its ``PassTerms``, by index)?

        A pass on no matrix unit runs its ``vector_passes`` terms.  A matrix
        pass runs the step's terms; its riding half takes the search's
        price of the riding ops or, where the search priced none (a staged
        pass), their price off the pass alone
        (``pricing.riding_ops_cycles``), and meets the array one output
        block at a time (``pricing.riding_feeds``).
        """
        span = math.ceil(timing.steady)
        tail = math.ceil(timing.skew + timing.drain)
        block_feeds, block_rows = accumulator_block(mapping)
        first_feeds, lead_feeds = riding_feeds(
            block_feeds // block_rows,
            block_rows,
            timing.parked,
            self.config.double_buffered_accum_buffer,
        )
        step_feeds = mapping_step_feeds(mapping)
        passes = []
        for index, kernel_pass in enumerate(facts.passes):
            units = set(kernel_pass.units)
            if not units & MATRIX_UNITS:
                cycles, starts = vector_passes[index]
                passes.append(
                    PassTerms(
                        engine="",
                        vector=True,
                        fill=0,
                        span=math.ceil(cycles),
                        tail=0,
                        internal_starts=starts,
                    )
                )
                continue
            riding = 0
            if timing.riding is not None:
                riding = math.ceil(timing.riding)
            elif VECTOR_UNIT in units:
                riding = program.riding_ops[index]
            if VECTOR_UNIT in units:
                riding += KERNEL_LAUNCH_OVERHEAD
            passes.append(
                PassTerms(
                    engine="mma",
                    vector=VECTOR_UNIT in units,
                    fill=math.ceil(timing.buffer_fill),
                    span=span,
                    tail=tail,
                    spmm=SPMM in units,
                    skew=min(tail, math.ceil(timing.skew)),
                    riding=riding,
                    lead_steps=lead_feeds,
                    first_row_steps=first_feeds,
                    steps=step_feeds,
                )
            )
        return tuple(passes)

    def _beside_key(self, placement, facts):
        """Can a vector pass or a riding half meet the array in the banks
        under ``placement`` (``pricing.meets_beside``), the mapping's step
        streaming its last priced streams (``streams_of``)?  The key naming
        the tiling and the placement when it can, else ``None``."""
        if not placement.groups or not self.bank_size:
            return None
        step = self.streams_of[1]
        vector = {
            stream.buffer
            for streams in facts.vector_streams.values()
            if streams is not None
            for phase in streams.phases
            for stream in phase.streams
        }
        matrix = {stream.buffer for stream in step.block.streams}
        riding = set()
        if step.riding is not None:
            riding = {stream.buffer for stream in step.riding.streams}
        # The array's streams on a riding half's own buffers carry the
        # half's traffic: it does not meet them (``pricing.beside_lost``).
        groups = placement.groups
        if not any(
            meets_beside(groups, side, others)
            for side, others in ((vector, matrix), (riding, matrix - riding))
        ):
            return None
        return id(facts), groups, tuple(placement.slots.items())

    def _beside_charge(
        self, facts, program, passes, placement, beside, windows
    ):
        """How many cycles do the array, its riding halves and the vector
        unit's passes lose to the scratchpad banks they share while the
        program runs them side by side (``pricing.beside_lost``)?  The
        overlaps are read off the compute windows of the program timed at
        ``passes``; the array streams its L2 blocks' beats over a step, a
        riding half the riding ops' phase (``StepStreams.riding``) over its
        own and meets the array's beats on other buffers, each laid out in
        the slots its dispatch names (``pricing.dispatch_shares``).

        Args:
            facts: The tiling's ``ListFacts``.
            program: The tiling's ``_KernelProgram``.
            passes: Each pass's ``PassTerms``.
            placement: The ``Placement``.
            beside: ``_beside_key``'s answer, or ``None``.
            windows: The compute windows of the program timed at
                ``passes`` (``ProgramTimer.latency``).

        Returns:
            ``pricing.beside_lost``'s ``{(pass index, riding): (cycles
            lost, windows read)}``; empty when nothing is lost.
        """
        if beside is None:
            return {}
        step = self.streams_of[1]
        # Mappings of one tiling often charge the same terms and stream
        # the same beats: each is charged once.
        charged = (
            beside,
            passes,
            step.block,
            step.counts.l2_blocks,
            step.riding,
        )
        if charged in program.beside_of:
            return program.beside_of[charged]
        slot_counts = tuple(placement.slots.items())
        block = [
            Stream(stream.buffer, stream.beats * step.counts.l2_blocks)
            for stream in step.block.streams
        ]
        riding_buffers = set()
        if step.riding is not None:
            riding_buffers = {stream.buffer for stream in step.riding.streams}
        matrix = {
            index
            for index, kernel_pass in enumerate(facts.passes)
            if set(kernel_pass.units) & MATRIX_UNITS
        }

        def shares(slots):
            return dispatch_shares(
                placement.groups,
                facts.sizes,
                slot_counts,
                self.bank_size,
                slots,
            )

        @functools.cache
        def matrix_loads(key, riding):
            index, _, slots = key
            if index not in matrix:
                return None
            met = [
                stream
                for stream in block
                if not riding or stream.buffer not in riding_buffers
            ]
            return bank_loads(met, shares(slots))

        @functools.cache
        def vector_loads(key):
            index, riding, slots = key
            if riding:
                if step.riding is None:
                    return None
                return [bank_loads(step.riding.streams, shares(slots))], (0.0,)
            streams = facts.vector_streams.get(index)
            if streams is None:
                return None
            groups = [phase.streams for phase in streams.phases]
            starts = passes[index].internal_starts
            if len(starts) != len(groups):
                groups = [[s for group in groups for s in group]]
                starts = (0.0,)
            return [
                bank_loads(group, shares(slots)) for group in groups
            ], starts

        program.beside_of[charged] = beside_lost(
            windows, vector_loads, matrix_loads
        )
        return program.beside_of[charged]

    def _program(self, facts, slots):
        """The ``_KernelProgram`` of a tiling whose buffers take ``slots``,
        each buffer's slot count by name."""
        kernel = self.make_passes.kernel
        order = list(dict.fromkeys(kernel.names[p] for p in kernel.inputs))
        config = self.config
        return _KernelProgram(
            timer=program_timer(
                facts.passes,
                facts.grid,
                slots,
                self.lag,
                order,
                config,
                facts.gather,
            ),
            riding_ops={
                index: riding_ops_cycles(*pass_riding_cycles(p, config), config)
                for index, p in enumerate(facts.passes)
                if set(p.units) & MATRIX_UNITS and VECTOR_UNIT in p.units
            },
        )


_ROLES = {role.value: role for role in Role}
# The buffers a sparse GEMM's builder gathers the outlier CSR through: the
# staging tiles and the table of block positions.
_GATHER_BUFFERS = (GATHERED_DATA, GATHERED_INDICES, BLOCK_TABLE)


def _operand_buffers(matrix_passes):
    """Which buffers do the matrix op's operands stream from?

    Read off each matrix pass's own graph (``matrix_operand_entries``), so
    an input or input scale a fused prologue writes is found in the scratch
    tile the prologue writes it to, which the planner's roles, keyed by
    kernel input, do not name.

    Returns:
        ``{Role: names}`` for each operand role the array streams from a
        buffer: the input, the weight, their block scales and the bias.
    """
    found = {}
    for kernel_pass in matrix_passes:
        for key, entry in matrix_operand_entries(kernel_pass).items():
            if key in _ROLES:
                role = _ROLES[key]
                found.setdefault(role, set()).add(window_of(entry)[0].name)
    return found


def outlier_stats(node):
    """``(outlier_pct, outlier_rate)`` of a GEMM / conv ``node``: the
    fraction of the activation an outlier CSR its anchor consumes holds, and
    that CSR's measured outlier rate.  Each is 0 without such a CSR."""
    anchor = get_anchor_node(node)
    outlier_pct = 0.0
    outlier_rate = 0.0
    a_data = anchor.kwargs.get("A_data")
    if a_data is not None and getattr(a_data, "value", None) is not None:
        act = anchor.args[0].value
        elements = act.shape[-2] * act.shape[-1]
        outlier_pct = a_data.value.shape[-1] / elements
        outlier_rate = anchor.meta["outlier_rate"]
    return outlier_pct, outlier_rate


@dataclass(eq=False)
class VoyagerGemm(RuntimeCalculator, OpModel):
    """A GEMM / conv kernel on Voyager's PE array: whether a tile fits the
    scratchpad banks (``fit``) and what a tiling costs (the
    ``RuntimeCalculator``'s ``cost``), both read off the tiling's pass list
    (``facts``).

    Attributes:
        space: The ``MatrixSpace`` the matrix search lists.
        key: What the answers depend on beyond the hardware: the kernel's
            whole graph (``KernelGraph.signature``), the outlier rates, what
            a running sum accumulates in and the blocks of the CSR it
            consumes, once its producer is tiled (``csr_block``).
        make_passes: The kernel's planner (``select_instructions``).
        constraint: The blocks a tile must hold whole.
        consumes_csr: The GEMM consumes an outlier CSR, so its weight tile
            streams through the SpMM unit.
        lag: Steps the nest's stores trail its compute
            (``kernel_store_lag``); above 0, a scratch tile another unit
            reads may take a second slot, which rotates with the output
            tile.
        batch_splits: ``OpModel.batch_splits``: both for a GEMM with a
            grouped batch dim (``MatrixPlanner.batch_group``).
        facts_of: Each tiling's ``ListFacts``, read once.
        programs_of: Each tiling's ``_KernelProgram`` under each set of
            slots.
        transfers_of: Each tiling's DMAs of each buffer at each slot count
            (``slotted_transfers``), counted once.
        floors_of: Successful sweep floors by pass list, slots and feeds.
        fits_of: Placements or scratchpad refusals which needed no
            mapping-specific phase loads, by retained pass list.
        block_floor_of: The last mapping and its placement-independent block floor.
        streams_of: ``(mapping, streams(mapping))`` of the mapping priced
            last.
        vector_passes_of: The ``_step`` terms of each tiling's passes on no
            matrix unit under each placement, priced once: they depend on
            the pass list and the layout, not the loop order.
        block_nests_of: ``(mapping, nests)`` of the mapping priced last:
            each lockstep stream's request nest over an L2 block, by role
            and the block's indices along the stream's loops, and how its
            first read moves with the block (``_tail_stall``).
    """

    space: MatrixSpace
    key: tuple
    consumes_csr: bool
    lag: int
    # The three below have defaults on ``OpModel``, so they come last.
    make_passes: object = None
    constraint: object = None
    batch_splits: tuple = (False,)
    facts_of: dict = field(default_factory=dict)
    vector_passes_of: dict = field(default_factory=dict)
    programs_of: dict = field(default_factory=dict)
    transfers_of: dict = field(default_factory=dict)
    floors_of: dict = field(default_factory=dict)
    fits_of: dict = field(default_factory=dict)
    block_floor_of: tuple = (None, None)
    streams_of: tuple = (None, None)
    block_nests_of: tuple = (None, None)

    @classmethod
    def from_planner(cls, node, planner, model):
        """The ``VoyagerGemm`` of kernel ``node`` on ``model``'s
        accelerator.

        Args:
            node: The kernel: a GEMM / conv, bare or a merged group.
            planner: Its ``MatrixPlanner``.
            model: The ``VoyagerModel``.
        """
        config = model.config
        anchor = planner.anchor
        input_width = node_dtype_bits(anchor.args[0])
        # A row of elements wider than the port's lanes (int6 attention
        # operands on the 4-bit NF4 port) takes more than one beat.
        sram_bandwidth = scratchpad_port_bits(config, input_width)
        layer = matrix_layer(anchor)
        outlier_pct, outlier_rate = outlier_stats(anchor)
        key = (
            planner.kernel.signature(),
            outlier_pct,
            outlier_rate,
            config.accumulation_dtype,
            planner.csr_block,
        )
        lag = kernel_store_lag(config, planner.kernel.ops)
        return cls(
            input_dtype_width=input_width,
            weight_dtype_width=node_dtype_bits(anchor.args[1]),
            sram_bandwidth=sram_bandwidth,
            outlier_rate=outlier_rate,
            input_scale_width=node_dtype_bits(
                anchor.kwargs.get("input_scale"), 0
            ),
            weight_scale_width=node_dtype_bits(
                anchor.kwargs.get("weight_scale"), 0
            ),
            scale_block_size=anchor.kwargs.get("block_size") or 1,
            bias_width=node_dtype_bits(
                get_arg_value(anchor, 2, "bias", None), 0
            ),
            stride=(layer.hstd, layer.wstd),
            weight_transposed=planner.transposed["w"],
            space=model.matrix_space,
            key=key,
            make_passes=planner,
            constraint=planner.constraint(),
            config=config,
            consumes_csr=anchor.kwargs.get("A_data") is not None,
            lag=lag,
            batch_splits=(
                (False,) if planner.batch_group is None else (False, True)
            ),
        )

    def facts(self, mapping):
        """What the array's model reads off ``mapping``'s pass list
        (:class:`ListFacts`).

        Raises:
            CannotFuse: ``mapping`` has no pass list.
        """
        planner = self.make_passes
        key = planner.tiling_key(mapping)
        if key not in self.facts_of:
            self.facts_of[key] = self._read_facts(mapping)
        return self.facts_of[key]

    def _read_facts(self, mapping):
        """``facts`` of a tiling not read before."""
        planner = self.make_passes
        passes = planner(mapping)
        tile = planner.tile(mapping)
        buffers = kernel_buffers(passes)
        matrix = [p for p in passes if MATRIX in p.units]
        if not matrix:
            # A tile of one row runs off the array (``units.unit_of``): a
            # GEMV, which the PE array's model does not price.  A whole GEMV
            # goes to the grid model (``VoyagerModel.prepare``).
            raise CannotFuse(
                "the tile's matrix op is a GEMV, not on the array (the "
                "mapper's map_operation, toolchain/MapOperation.cc)"
            )
        finishing = matrix[-1]
        rounds = tile.grid[tile.grid_dims[planner.k_axis]]
        first_reads = {
            window_of(e)[0].name
            for e in matrix[0].in_specs
            if not isinstance(e, int)
        }
        last_reads = [
            window_of(e)[0]
            for e in finishing.in_specs
            if not isinstance(e, int)
        ]
        # A later round reads the running sum, which the first does not;
        # one whose add of the running sum is a vector pass of its own reads
        # none and writes its partial to scratch for that pass.
        running = None
        if rounds > 1:
            running = next(
                (s.name for s in last_reads if s.name not in first_reads),
                None,
            )
        role_of = {}
        for spec in buffers:
            role = planner.roles.get(spec.name)
            role_of[spec.name] = _ROLES.get(role, spec.name)
            if spec.name in _GATHER_BUFFERS:
                # The gathered CSR is the SpMM unit's, no operand of the array.
                role_of[spec.name] = Role.CSR
        written = [window_of(entry)[0] for entry in finishing.out_specs]
        for spec in written:
            role_of[spec.name] = Role.OUTPUT
        if running is not None and running not in {s.name for s in written}:
            role_of[running] = Role.SCRATCH
        staged = isinstance(written[0], ScratchSpec) and running is None
        if staged:
            role_of[written[0].name] = Role.SCRATCH
        operands = _operand_buffers(matrix)
        bank_roles = {}
        for name, role in role_of.items():
            if role in operands and name not in operands[role]:
                role = name
            bank_roles[name] = (role,)
        # A buffer the matrix op reads as two operands (a prologue writing
        # the input and its scales into one tile) streams both.
        for role, names in operands.items():
            for name in names:
                played = [r for r in bank_roles[name] if r != name]
                if role not in played:
                    played.append(role)
                bank_roles[name] = tuple(played)

        grid_loops = self._grid_loops(tile)
        riding = []
        for spec in last_reads:
            role = role_of[spec.name]
            if (
                isinstance(role, Role)
                or spec.name == running
                or not isinstance(spec, InputSpec)
            ):
                continue
            dims = tuple(
                grid_loops[grid_dim]
                for entry, broadcast in zip(spec.index_map, spec.is_broadcast)
                if not broadcast
                for grid_dim, _ in entry_steps(entry, 1, tile.grid)
                if grid_dim in grid_loops
            )
            bits = get_dtype_width(spec.logical_dtype or spec.dtype)
            riding.append((spec.name, dims, bits))

        values = max(written, key=lambda spec: math.prod(spec.tile_sizes))
        scales = [spec for spec in written if spec is not values]
        for spec in scales:
            # The scales stream their own words to their own buffer, not the
            # output's beside them.
            if bank_roles[spec.name] == (Role.OUTPUT,):
                bank_roles[spec.name] = (Role.OUTPUT_SCALE,)
        by_name = {spec.name: spec for spec in buffers}
        accumulated = by_name[running] if running else values
        pointers = next(
            (n for n, role in planner.roles.items() if role == Role.CSR.value),
            None,
        )

        def bits(spec):
            return get_dtype_width(spec.logical_dtype or spec.dtype)

        sizes = tuple(
            (spec.name, tile_bytes(spec, self.config)) for spec in buffers
        )
        vector_streams = {
            index: pass_streams(kernel_pass, self.config)
            for index, kernel_pass in enumerate(passes)
            if not set(kernel_pass.units) & MATRIX_UNITS
        }
        runs = tuple(runs_per_sweep(p, tile.grid) for p in passes)
        vector_loads = phase_loads(
            (phase, runs[index])
            for index, streams in vector_streams.items()
            if streams is not None
            for phase in streams.phases
        )
        return ListFacts(
            passes=passes,
            buffers=buffers,
            grid=tile.grid,
            rounds=rounds,
            finishing=finishing,
            role_of=role_of,
            bank_roles=bank_roles,
            riding=tuple(riding),
            output_dtype_width=bits(values),
            output_scale_width=bits(scales[0]) if scales else 0,
            accum_dtype_width=bits(accumulated),
            staged=staged,
            running=running,
            sizes=sizes,
            tails=window_read_tails(passes, tile.grid, self.config),
            gather=self._csr_gather(tile, by_name),
            runs=runs,
            matrix_runs=sum(
                count
                for p, count in zip(passes, runs)
                if set(p.units) & MATRIX_UNITS
            ),
            finishing_runs=next(
                count for p, count in zip(passes, runs) if p is finishing
            ),
            vector_streams=vector_streams,
            vector_loads=vector_loads,
            weight_buffers=tuple(
                name
                for name, roles in bank_roles.items()
                if Role.WEIGHT in roles
            ),
            csr_reads=tuple(
                (name, bits(by_name[name]) if name in by_name else None)
                for name in (pointers, GATHERED_INDICES, GATHERED_DATA)
            ),
            slot_choices=self._slot_choices(passes, buffers, tile.grid),
        )

    def _csr_gather(self, tile, by_name):
        """How does a tiling's GEMM gather the outlier CSR it consumes
        (``step_program.CsrGather``)?  ``None`` when its pass list, whose
        buffers are ``by_name``, gathers none.

        The geometry is read as the builder reads it
        (``sparse_gemm.build_sparse_gemm``): the grid dims off the row
        pointer tile, the blocks and their budget off the planner's CSR
        geometry.  A block's copy moves its budget of entries at the
        occupancy the calibrated outlier rate gives it, as the builder
        stamps the copy (``CsrGeometry.fill``) and the estimator sizes it.
        """
        if GATHERED_DATA not in by_name:
            return None
        planner = self.make_passes
        pointers = next(
            name for name, role in planner.roles.items() if role == "A_indptr"
        )
        pointer_spec = by_name[pointers]
        grid_k, grid_m = pointer_spec.index_map[-2:]
        blocks, span, _ = planner.csr_geometry(tile)
        budget = span // blocks
        block_rows = (pointer_spec.tile_sizes[-1] - 1) // blocks
        tile_k = tile.sizes[planner.k_axis]
        fill = self.outlier_rate * block_rows * tile_k / budget
        block_bytes = tuple(
            math.ceil(
                math.ceil(budget * get_dtype_width(by_name[name].dtype) / 8)
                * fill
            )
            for name in STAGING_TILES
        )
        table_bytes = transfer_bytes(by_name[BLOCK_TABLE])
        return CsrGather(
            pointers, blocks, grid_m, grid_k, table_bytes, block_bytes
        )

    def _slot_choices(self, passes, buffers, grid):
        """Which slot counts may the buffers of a pass list over ``grid``
        take (``ListFacts.slot_choices``)?

        A kernel input or output ping-pongs unless a single tile serves
        the whole sweep, its two slots in separate banks, so a load
        overlaps the compute reading the other slot.  A scratch tile
        has one slot, but one a result is stored from a window of takes
        the result's (``stored_source_slots``); one a pass on another
        unit reads may take a second, which lets the next tile's writer
        start while this tile's reader still holds the first.
        """
        slots = self._with_gather_staging(
            {
                spec.name: (
                    1
                    if isinstance(spec, ScratchSpec)
                    else buffer_slots(spec, grid)
                )
                for spec in buffers
            }
        )
        slots.update(stored_source_slots(passes, grid, self.lag))
        offered = ()
        if self.lag:
            offered = second_slot_candidates(passes, grid, self.lag)
        if not offered:
            return (slots,)
        return slots, {**slots, **dict.fromkeys(offered, PING_PONG_SLOTS)}

    def _with_gather_staging(self, slots):
        """``slots`` with the gather staging taking the row pointers' slot
        count: it ping-pongs exactly when they do."""
        if not any(name in slots for name in _GATHER_BUFFERS[:2]):
            return slots
        pointers = next(
            n
            for n, role in self.make_passes.roles.items()
            if role == "A_indptr"
        )
        staging = dict.fromkeys(
            (name for name in _GATHER_BUFFERS[:2] if name in slots),
            slots[pointers],
        )
        return {**slots, **staging}

    def _grid_loops(self, tile):
        """The mapping's output loop each grid dim of ``tile`` steps:
        the batch, output features, rows and columns."""
        planner = self.make_passes
        if planner.conv:
            axes = {
                planner.b_axis: Loop.ON,
                planner.n_axis: Loop.OC,
                planner.y_axis: Loop.OY,
                planner.x_axis: Loop.OX,
            }
        else:
            axes = {planner.m_axis: Loop.OX, planner.n_axis: Loop.OC}
            axes.update({axis: Loop.ON for axis in range(planner.batch_rank)})
        return {
            grid_dim: loop
            for axis, loop in axes.items()
            for grid_dim, _ in entry_steps(tile.grid_dims[axis], 1, tile.grid)
        }

    def bound(self, mapping):
        """``OpModel.bound``: the larger of the DMA engine's busy cycles
        and the array's row feeds (``_floor``), with the sweep's DRAM
        bytes, at the slots the fit gives the inputs unless the buffers
        do not fit (``ListFacts.slot_choices``), the most it gives: an
        input held in fewer (``one_slot_placements``) may load more;
        ``None`` when the pair has no pass list, the refusal counted.  A
        mapping splitting the batch around its rows
        (``MappingPoint.split_batch``) is listed only when the rows are its
        one loop of more than one step at DRAM: the step terms price the
        mapping's own steps, which the split then walks inside a group
        unchanged."""
        if mapping.split_batch:
            dram_steps = {
                loop: mapping.loop_blockings[loop][3] for loop in Loop
            }
            if dram_steps.pop(Loop.OX) == 1 or max(dram_steps.values()) > 1:
                return None
        try:
            facts = self.facts(mapping)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        try:
            dram_bytes, dma_cycles, feeds = self._floor(
                mapping, facts, facts.slot_choices[0]
            )
        except CannotFuse as refusal:
            return self.refuse(
                f"{NOT_PRICED}: {refusal.reason}", refusal.not_built
            )
        return Cost(max(dma_cycles, feeds), dram_bytes)

    def prefit_pruner(self, tiling):
        """Prove a fit once per pair, then check each order against the
        same latency floors used by ``cost`` before computing bank loads."""
        # The SpMM scale limit depends on the L1 split.
        if self.consumes_csr:
            return None
        try:
            facts = self.facts(tiling)
            if facts.gather is not None:
                return None
            slots = facts.slot_choices[0]
            names = one_slot_buffers(
                facts.buffers, slots, self.lag, facts.passes, facts.grid
            )
            minimum = {**slots, **dict.fromkeys(names, 1)}
            # If no ordinary choice fits, one_slot_placements tries all
            # eligible buffers at one slot. The last merge order depends
            # only on these sizes, depths and read tails. Its placement
            # is evidence of a fit, never a substitute for the real one.
            if self._place(None, facts, dict(facts.sizes), minimum) is None:
                return None
            # A padded sweep can refuse a price at a different slot count.
            # Transfers depend on each buffer's own slots only. The other
            # primary choice changes only scratch tiles, which have no DMA.
            _, _, feeds = self._floor(tiling, facts, slots)
            if names:
                self._floor(tiling, facts, minimum)
        except CannotFuse:
            # Let fit and price account for the refusal as usual.
            return None

        weight_rows = tiling.loop_partitionings[Loop.IC][0]

        def prune(mapping, bound):
            # In _step_counts the L1 reuse interval divides OX1 * OY1
            # and each interval costs at least the IC unroll. L2 weight
            # reuse changes bus traffic separately in that model.
            blocks = mapping.loop_blockings
            reuse = blocks[Loop.OX][1] * blocks[Loop.OY][1]
            if feeds // reuse * weight_rows > bound:
                return True
            # Includes the partial-sum traffic, accumulator path and the
            # weight held across L2 blocks under this particular order.
            return self._cached_block_floor(mapping, facts) > bound

        return prune

    def fit(self, mapping):
        """The placements of ``mapping``'s buffers, the ones its pass list
        names, or ``None`` when they do not fit the usable scratchpad.

        Every buffer is sized the way the planner allocates it
        (``tensor_alloc_bytes``) and grouped into banks by the one rule
        (``banks.group_buffers``): each alone, merged while the banks run
        short by the merge that adds the fewest cycles to the kernel's
        price (``_fit_loads``).

        A kernel input or output ping-pongs unless a single tile serves
        the whole sweep, its two slots in separate banks, so a load
        overlaps the compute reading the other slot.  A scratch tile
        has one slot; one a pass on another unit reads may take a second,
        which lets the next tile's writer start while this tile's reader
        still holds the first, and both placements are then offered, the
        one-slot first, for the search to keep the cheaper.  When none of
        them fits, the fewest inputs and outputs take one slot instead
        (``grid.one_slot_placements``), every such placement offered.

        A bank cannot be split between groups, so each group rounds up to
        whole banks, once per slot of its deepest member.  Without banks the
        buffers are summed.

        Reads only the tile's extents through L2 (``total_extent``), the
        blockings above the PE array and, through the pass list, the order
        the grid is looped in; never how the PE level splits into steps and
        copies.

        Returns:
            A ``Placement`` naming each bank group's buffers in layout
            order and every buffer's slot count, or a tuple of several when
            a scratch tile may take a second slot or several buffers one.
            ``None`` when the tiling has no pass list, does not fit, its
            block scales overflow the SpMM unit's buffer, or the model
            cannot price its placement (``CannotFuse``), the refusal
            counted as ``price`` counts it.
        """
        try:
            return self._fit(mapping)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NOT_PRICED}: {refusal.reason}", refusal.not_built
            )

    def _fit(self, mapping):
        """``fit``'s answer.

        Raises:
            CannotFuse: The model cannot price a placement of ``mapping``.
        """
        blockings = mapping.loop_blockings
        # TEMPORARY WORKAROUND: veto a tile whose block scales overflow the
        # SpMM unit's fixed 32-row buffer (the RTL wraps and applies the
        # wrong scales).  Drop once the depth is an accelerator parameter.
        # The weight tile takes a row per K block (its L1 and L2 IC
        # blockings; the PE level is the array) per L1 OC pass, ``C * K0`` in
        # the toolchain's ``toolchain/SpMM.h``.
        scale_rows = (
            blockings[Loop.IC][1]
            * blockings[Loop.IC][2]
            * blockings[Loop.OC][1]
        )
        if self.consumes_csr and scale_rows > SPMM_SCALE_ROWS:
            return self.refuse(SPMM_SCALE_LIMIT)
        try:
            facts = self.facts(mapping)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        # Without a merge, all slot choices depend only on the pass list.
        # Check the mapping-specific SpMM limit above even on cache hits.
        key = id(facts)
        if key in self.fits_of:
            fit = self.fits_of[key]
            return fit if fit is not None else self.refuse(SCRATCHPAD_LIMIT)
        # Slots affect the grouping, but every choice for this mapping
        # uses the same phase loads. Compute them only if a merge is needed.
        loads = None

        def kernel_loads():
            nonlocal loads
            if loads is None:
                loads = self._fit_loads(mapping, facts)
            return loads

        sizes = dict(facts.sizes)
        placements = []
        for choice in facts.slot_choices:
            placement = self._place(kernel_loads, facts, sizes, choice)
            if placement is not None:
                placements.append(placement)
        if not placements:
            slots = facts.slot_choices[0]
            room = None
            # The gather staging takes the row pointers' slots, which
            # ``OneSlotRoom`` does not follow: such a kernel places every set.
            if self.bank_size and self._with_gather_staging(slots) is slots:
                room = OneSlotRoom(
                    tuple(
                        (spec.name, sizes[spec.name], slots[spec.name])
                        for spec in facts.buffers
                    ),
                    self.config.usable_scratchpad_banks,
                    self.bank_size,
                )
            placements = one_slot_placements(
                facts.buffers,
                slots,
                self.lag,
                lambda choice: self._place(
                    kernel_loads,
                    facts,
                    sizes,
                    self._with_gather_staging(choice),
                ),
                facts.passes,
                facts.grid,
                room,
            )
        if not placements:
            if loads is None:
                self.fits_of[key] = None
            return self.refuse(SCRATCHPAD_LIMIT)
        fit = placements[0] if len(placements) == 1 else tuple(placements)
        if loads is None:
            self.fits_of[key] = fit
        return fit

    def _place(self, kernel_loads, facts, sizes, slots):
        """The ``Placement`` of the tiling's buffers at ``slots`` slots per
        buffer, grouped by ``banks.group_buffers``, or ``None`` when they
        do not fit."""
        if not self.bank_size:
            needed = sum(slots[name] * size for name, size in sizes.items())
            needed += sum(facts.tails.values())
            if needed > self.config.usable_scratchpad_size:
                return None
            return Placement(slots=slots)
        grouped = group_buffers(
            tuple(
                (spec.name, sizes[spec.name], slots[spec.name])
                for spec in facts.buffers
            ),
            kernel_loads,
            self.config.usable_scratchpad_banks,
            self.bank_size,
            facts.tails,
        )
        if grouped is None:
            return None
        groups, _ = grouped
        return Placement(groups, slots)

    def _fit_loads(self, mapping, facts):
        """What does each phase of the kernel's sweep ask of the banks
        (``banks.PhaseLoad``), as the fit can count it?  Read off the
        step's counts (``_step_counts``) on the fit's point with the
        array's PE split the schedule pins (``_pinned_point``) and no
        bank-switch walk, which needs the loop orders -- each L2 block of
        every matrix pass's runs, the fill once, the riding half once per
        run of the finishing pass -- and every other pass's phases
        (``ListFacts.vector_loads``)."""
        counts = self._step_counts(
            _pinned_point(mapping, self.config), facts, {}, {}
        )
        block = self._words_load(
            counts.block_words,
            counts.drains,
            counts.block_cycles,
            facts.matrix_runs * counts.l2_blocks,
            facts,
        )
        loads = [self._words_load(counts.fill_words, (), 0, 1, facts), block]
        if counts.riding_words is not None:
            loads.append(
                self._words_load(
                    counts.riding_words,
                    (),
                    counts.riding_rows,
                    facts.finishing_runs,
                    facts,
                )
            )
        return loads + list(facts.vector_loads)

    @staticmethod
    def _words_load(words, drains, unit_cycles, runs, facts):
        """What does a phase moving ``words`` per role and the ``drains``
        streams beside them ask of the banks (``banks.PhaseLoad``), its
        units taking ``unit_cycles`` and the sweep running it ``runs``
        times?  The phase ``streams`` prices (each role's words streamed on
        the buffers that play it), counted without building it."""
        beats = {}
        for name, roles in facts.bank_roles.items():
            for role in roles:
                if role in words:
                    beats[name] = beats.get(name, 0.0) + words[role]
        for stream in drains:
            beats[stream.buffer] = beats.get(stream.buffer, 0.0) + stream.beats
        own = max(
            [
                unit_cycles,
                *words.values(),
                *(stream.beats for stream in drains),
            ]
        )
        return PhaseLoad(own, runs, beats)


def _pinned_point(mapping, config):
    """``mapping``'s blocking -- each level's steps and copies together, so
    every mapping of a blocking gives one point -- with the PE split the
    space pins (``ic_dim`` and ``oc_dim`` partitions of IC and OC,
    ``model.matrix_space``) and its L1 order (IC outermost, then FY, FX,
    OY, OX innermost; OC and ON between) at L1, and the weight refetched
    every L2 block (OC inside the spatial loops) above: the fit reads no
    L1 or L2 loop order."""
    pins = {Loop.IC: config.pe_array_size[0], Loop.OC: config.pe_array_size[1]}
    blockings, partitionings = [], []
    for loop in range(len(Loop)):
        levels = [
            steps * copies
            for steps, copies in zip(
                mapping.loop_blockings[loop], mapping.loop_partitionings[loop]
            )
        ]
        split = [1] * len(levels)
        if loop in pins:
            split[0] = min(pins[loop], levels[0])
            levels[0] = math.ceil(levels[0] / split[0])
        blockings.append(levels)
        partitionings.append(split)
    l1 = {
        Loop.OX: 0,
        Loop.OY: 1,
        Loop.FX: 2,
        Loop.FY: 3,
        Loop.OC: 4,
        Loop.ON: 5,
        Loop.IC: 6,
    }
    upper = {
        Loop.IC: 0,
        Loop.OC: 1,
        Loop.OX: 2,
        Loop.OY: 3,
        Loop.ON: 4,
        Loop.FX: 5,
        Loop.FY: 6,
    }
    orders = [
        [0, l1[loop], upper[loop], upper[loop]] for loop in range(len(Loop))
    ]
    return _PinnedPoint(blockings, partitionings, orders)


@dataclass(frozen=True)
class _PinnedPoint:
    """A mapping as the stream counts read one: each loop's blocking,
    partitioning and order per level."""

    loop_blockings: list
    loop_partitionings: list
    loop_orders: list
