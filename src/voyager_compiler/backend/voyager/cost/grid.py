"""Voyager kernels the grid search tiles: a vector kernel, a matrix-vector
GEMM, a pool or a conv built whole (``VoyagerGrid``).  Its buffers are the
ones its pass list names, packed into scratchpad banks (``fit``), and its
price is the latency of the program its pass list makes
(``step_program``), each pass at the terms it gives the pass
(``Cost.passes``), which the reporting estimator times.
"""

import itertools
import math

from voyager_compiler.codegen.csr import (
    BLOCK_TABLE,
    CSR_DATA_BUFFER,
    CSR_INDICES_BUFFER,
)
from voyager_compiler.codegen.node_info import (
    csr_quantize_node,
    get_dtype_width,
    node_dtype_bits,
)
from voyager_compiler.codegen.tiling import (
    NO_PASS_LIST,
    PING_PONG_SLOTS,
    CannotFuse,
    Cost,
    InputSpec,
    OpModel,
    OutputSpec,
    PassTiming,
    Placement,
    buffer_transfers,
    guarded_steps,
    kernel_buffers,
    shared_output,
    window_loaded_inputs,
    window_of,
    window_stored_outputs,
)

from ..banks import bank_loads, group_buffers, phase_loads
from ..units import MATRIX, MVM, VECTOR_UNIT
from .pricing import (
    KERNEL_LAUNCH_OVERHEAD,
    MVU_BUFFERED_OUTPUT_BLOCKS,
    array_pass_extent,
    array_pass_streams,
    beside_lost,
    beside_phases,
    gemv_operands,
    internal_pass_starts,
    matrix_pass_cycles,
    mean_pass_cycles,
    mvm_riding_cycles,
    output_vector_beats,
    parked_drain,
    pass_riding_cycles,
    pass_streams,
    placement_layouts,
    record_writes,
    resnet_stem_ramps,
    riding_feeds,
    riding_ops_cycles,
    runs_per_sweep,
    scratchpad_port_bits,
    second_slot_candidates,
    tile_bytes,
    tile_parks,
    swept_transfers,
    transfer_bytes,
)
from .step_program import (
    STORED_TILES,
    PassTerms,
    pass_accesses,
    program_timer,
)

__all__ = [
    "KERNEL_LAUNCH_OVERHEAD",
    "NO_PASS_LIST",
    "SCRATCHPAD_LIMIT",
    "VoyagerGrid",
    "buffer_slots",
    "one_slot_placements",
    "record_writes",
]

# The limits ``fit`` turns a tiling down for (``OpModel.refuse``).
SCRATCHPAD_LIMIT = "the scratchpad's banks"


def buffer_slots(spec, grid):
    """Slots a kernel input or output of ``spec`` takes: ``PING_PONG_SLOTS``,
    but one for a buffer the sweep moves a single tile of, which has no next
    tile to hold."""
    if buffer_transfers(spec, grid) <= 1:
        return 1
    return PING_PONG_SLOTS


def one_slot_placements(buffers, slots, lag, place):
    """The placements of a kernel whose buffers do not fit at ``slots``
    with the fewest of its ping-ponged inputs and outputs at one slot: every
    set of that many that ``place`` fits, in buffer order.

    In one slot, an input's next tile is loaded once the passes reading its
    current tile are done, and an output's next tile is written once its
    current tile is stored; the sync pass makes that wait and the price
    charges it.  An output of a kernel whose stores trail its compute
    (``lag`` above 0) keeps its slots: the builder stores its tile after
    the next step's passes have written the slot.  An output stored from
    another output's tile takes that output's slots, so it is not offered.

    Args:
        buffers: The kernel's buffers (``kernel_buffers``).
        slots: Each buffer's slot count, by name.
        lag: Steps the kernel's stores trail its compute.
        place: Returns the ``Placement`` of the buffers at the slot counts
            it is given, or ``None`` when they do not fit.

    Returns:
        The placements; empty when none fits even with every such buffer
        at one slot.
    """
    names = [
        spec.name
        for spec in buffers
        if slots[spec.name] > 1
        and (
            isinstance(spec, InputSpec)
            or (
                isinstance(spec, OutputSpec)
                and not lag
                and shared_output(spec) is None
            )
        )
    ]
    # One slot each for all of them is the most room the rule gives.
    if not names or place({**slots, **dict.fromkeys(names, 1)}) is None:
        return []
    for count in range(1, len(names) + 1):
        chosen_slots = (
            {**slots, **dict.fromkeys(chosen, 1)}
            for chosen in itertools.combinations(names, count)
        )
        placements = [
            placement
            for choice in chosen_slots
            if (placement := place(choice)) is not None
        ]
        if placements:
            return placements
    return []


class VoyagerGrid(OpModel):
    """A kernel on Voyager's vector unit or matrix-vector unit, or a conv
    built whole on the systolic array, cut into a grid of tiles.

    Attributes:
        space: Its ``GridSpace``.
        key: ``None``: a grid search shares no result.
        make_passes: The kernel's planner (``select_instructions``).
        limits: What the grid search may cut it into.
        config (AcceleratorConfig): The hardware description.
        lag: Steps the nest's stores trail its compute
            (``kernel_store_lag``); above 0, a scratch tile another unit
            reads may take a second slot.
        timers: Each tiling's ``ProgramTimer`` under each set of slots
            priced so far, by ``(tiling, slots)``.
        streams_of: Each tiling's ``streams``, read once: its fit and its
            prices under every placement read them.
        beside_of: ``pricing.beside_phases`` of each tiling under each
            placement.
    """

    def __init__(self, planner, space, config, lag=0):
        self.lag = lag
        self.make_passes = planner
        self.space = space
        self.key = None
        self.config = config
        self.limits = planner.grid_limits(space.lanes)
        self.timers = {}
        self.streams_of = {}
        self.beside_of = {}

    def fit(self, tiling):
        """How ``tiling``'s buffers are laid out in scratchpad banks, or
        ``None`` when they do not fit.

        Each buffer starts in a bank group of its own, and while the groups
        need more banks than the usable ones two merge, by the one rule
        (``banks.group_buffers``): the merge that adds the fewest cycles to
        the kernel's price, its passes' phases (``streams``) each times its
        runs.  A group takes whole banks: its bytes rounded up to the bank
        size, once per slot of its deepest member, since a ping-ponged
        buffer keeps each slot in its own banks (the layout ``plan_memory``
        gives it).  When the buffers do not fit so, the fewest inputs and
        outputs take one slot instead (``one_slot_placements``), the
        fastest such placement kept.  The placement's ``tier`` is the
        number of merges that added cycles, which an unranked grid search
        keeps lowest.

        Returns:
            A ``Placement`` naming each group's buffers and every buffer's
            slot count.  ``None`` when the tiling has no pass list or does
            not fit even as one group.
        """
        config = self.config
        try:
            passes = self.make_passes(tiling)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NO_PASS_LIST}: {refusal.reason}", refusal.not_built
            )
        buffers = kernel_buffers(passes)
        grid = self.make_passes.tile(tiling).grid
        slots = {
            spec.name: (
                buffer_slots(spec, grid)
                if isinstance(spec, (InputSpec, OutputSpec))
                else 1
            )
            for spec in buffers
        }
        sizes = {spec.name: tile_bytes(spec, config) for spec in buffers}
        if not config.scratchpad_bank_bytes:
            needed = sum(sizes[name] * slots[name] for name in sizes)
            if needed > config.usable_scratchpad_size:
                return self.refuse(SCRATCHPAD_LIMIT)
            return Placement(slots=slots)
        placement = self._place(tiling, buffers, passes, sizes, slots)
        if placement is None:
            placement = self._with_one_slot(
                tiling, buffers, passes, sizes, slots
            )
        if placement is None:
            return self.refuse(SCRATCHPAD_LIMIT)
        return self._with_second_slots(
            tiling, buffers, passes, placement, sizes
        )

    def _place(self, tiling, buffers, passes, sizes, slots):
        """The ``Placement`` of ``tiling``'s buffers at ``slots`` slots per
        buffer, grouped by ``banks.group_buffers``, or ``None`` when they
        do not fit.

        Args:
            tiling: The tiling placed.
            buffers: Its pass list's buffers (``kernel_buffers``).
            passes: Its pass list.
            sizes: Each buffer's bytes per slot, by name.
            slots: Each buffer's slot count, by name.
        """
        grid = self.make_passes.tile(tiling).grid

        def kernel_loads():
            return phase_loads(
                (phase, runs_per_sweep(kernel_pass, grid))
                for kernel_pass, streams in zip(passes, self.streams(tiling))
                if streams is not None
                for phase in streams.phases
            )

        grouped = group_buffers(
            tuple(
                (spec.name, sizes[spec.name], slots[spec.name])
                for spec in buffers
            ),
            kernel_loads,
            self.config.usable_scratchpad_banks,
            self.config.scratchpad_bank_bytes,
        )
        if grouped is None:
            return None
        groups, tier = grouped
        return Placement(groups, slots, tier)

    def _with_one_slot(self, tiling, buffers, passes, sizes, slots):
        """The fastest of ``one_slot_placements`` of ``tiling``'s buffers,
        the earliest on a tie; ``None`` when none fits.

        Args:
            tiling: The tiling placed.
            buffers: Its pass list's buffers (``kernel_buffers``).
            passes: Its pass list.
            sizes: Each buffer's bytes per slot, by name.
            slots: Each buffer's slot count, by name, which do not fit.
        """
        placements = one_slot_placements(
            buffers,
            slots,
            self.lag,
            lambda choice: self._place(tiling, buffers, passes, sizes, choice),
        )
        if not placements:
            return None
        return min(
            placements,
            key=lambda placement: self.cost(tiling, placement).latency,
        )

    def _with_second_slots(self, tiling, buffers, passes, placement, sizes):
        """``placement``, or the placement with a second slot for each
        scratch tile another unit reads, grouped anew, when that still fits
        the banks and prices faster; a tie keeps one slot.

        Args:
            tiling: The tiling placed.
            buffers: Its pass list's buffers (``kernel_buffers``).
            passes: Its pass list.
            placement: Its placement, every scratch tile in one slot.
            sizes: Each buffer's bytes per slot, by name.
        """
        if not self.lag:
            return placement
        offered = second_slot_candidates(
            passes, self.make_passes.tile(tiling).grid, self.lag
        )
        if not offered:
            return placement
        slots = {**placement.slots, **dict.fromkeys(offered, PING_PONG_SLOTS)}
        wider = self._place(tiling, buffers, passes, sizes, slots)
        if wider is None:
            return placement
        faster = (
            self.cost(tiling, wider).latency
            < self.cost(tiling, placement).latency
        )
        return wider if faster else placement

    def streams(self, tiling):
        """What each pass of ``tiling``'s pass list streams, by index: a
        pass on the systolic array its ``pricing.array_pass_streams`` over
        the feeds the array takes for the op (``pricing.matrix_pass_cycles``
        of the tile's matrix pass), any other its ``pricing.pass_streams``;
        ``None`` for a pass the CPU runs."""
        if tiling not in self.streams_of:
            self.streams_of[tiling] = self._read_streams(tiling)
        return self.streams_of[tiling]

    def _read_streams(self, tiling):
        """What does each pass of a tiling not read before stream
        (``streams``)?"""
        config = self.config
        table = []
        for kernel_pass in self.make_passes(tiling):
            if not kernel_pass.units:
                table.append(None)
            elif MATRIX in kernel_pass.units:
                reduction, positions, features, conv = (
                    self.make_passes.grid_matrix_pass(tiling)
                )
                feeds = matrix_pass_cycles(
                    reduction * positions * features, config.pe_array_size, conv
                )
                table.append(
                    array_pass_streams(kernel_pass, feeds, conv, config)
                )
            else:
                table.append(pass_streams(kernel_pass, config))
        return tuple(table)

    def cost(self, tiling, placement, bound=math.inf):
        """What ``tiling`` costs under ``placement``: the latency of the
        program its pass list makes as the reporting estimator times it
        (``step_program.ProgramTimer``), each pass priced from its streams
        (``streams``) on the placement's bank layouts with the cycles it
        loses to the banks it shares beside a pass on another unit
        (``_beside_charge``), the DRAM bytes its sweep moves, and each
        pass's ``PassTerms`` (``Cost.passes``).  ``bound`` is the
        contract's: the price is always exact."""
        config = self.config
        passes = self.make_passes(tiling)
        grid = self.make_passes.tile(tiling).grid
        csr = self._csr_store(tiling, passes)
        slots = placement.slots
        key = (tiling, tuple(slots.items()))
        if key not in self.timers:
            kernel = self.make_passes.kernel
            order = list(dict.fromkeys(kernel.names[p] for p in kernel.inputs))
            self.timers[key] = program_timer(
                passes, grid, slots, self.lag, order, config, store=csr
            )
        layouts = placement_layouts(passes, placement, config)
        table = self.streams(tiling)

        def pass_terms(lost):
            # The estimator charges a pass on the array the ramps its
            # timing carries, as it does a mapped matrix op's.
            terms, timing = [], None
            for index, (kernel_pass, streams) in enumerate(zip(passes, table)):
                beside = lost.get(index, 0)
                if streams is None:
                    terms.append(None)
                elif MATRIX in kernel_pass.units:
                    span = math.ceil(mean_pass_cycles(streams, layouts))
                    found, timing = self._array_terms(
                        kernel_pass, span + beside, tiling
                    )
                    terms.append(found)
                else:
                    terms.append(
                        self._pass_terms(kernel_pass, streams, layouts, beside)
                    )
            return tuple(terms), timing

        terms, timing = pass_terms({})
        lost = self._beside_charge(tiling, passes, placement, terms, key)
        if lost:
            # Each pass is charged its own loss, in whole cycles.
            terms, timing = pass_terms(
                {
                    index: math.ceil(cycles / read)
                    for index, (cycles, read) in lost.items()
                }
            )
        traffic = 0
        for spec in kernel_buffers(passes) + window_stored_outputs(passes):
            if isinstance(spec, (InputSpec, OutputSpec)):
                transfers = buffer_transfers(spec, grid)
                moved, _ = swept_transfers(spec, transfers, grid, self.config)
                traffic += moved
        # An input loaded into a window is loaded on every step its pass
        # runs.
        for index, spec, _ in window_loaded_inputs(passes):
            steps = guarded_steps(passes[index].guards, grid)
            traffic += steps * transfer_bytes(spec)
        if csr is not None:
            stored = sum(csr[name] for name in STORED_TILES)
            traffic += math.prod(grid) * stored + csr[BLOCK_TABLE]
        priced = tuple(
            (index, price)
            for index, price in enumerate(terms)
            if price is not None
        )
        return Cost(self.timers[key].latency(terms), traffic, timing, priced)

    def _csr_store(self, tiling, passes):
        """``program_timer``'s ``store`` of an outlier quantize's tiling,
        ``None`` for any other kernel: a block's values and indices at the
        calibrated fill, as the builder stamps their copies
        (``CsrGeometry.fill``).  ``passes`` is the tiling's pass list."""
        quantize = csr_quantize_node(self.make_passes.kernel.node)
        if quantize is None:
            return None
        by_name = {spec.name: spec for spec in kernel_buffers(passes)}
        rows, width = tiling.tile_sizes[-2:]
        budget = by_name[CSR_DATA_BUFFER].tile_sizes[-1]
        fill = quantize.meta["outlier_rate"] * rows * width / budget
        store = {
            name: transfer_bytes(by_name[name])
            for name in (*STORED_TILES, BLOCK_TABLE)
        }
        for name in (CSR_DATA_BUFFER, CSR_INDICES_BUFFER):
            store[name] = math.ceil(store[name] * fill)
        return store

    def _beside_charge(self, tiling, passes, placement, terms, key):
        """How many cycles does each pass lose per run to the banks a
        vector pass and a matrix-class pass beside it share while the
        program runs them side by side (``pricing.beside_lost``)?  Read
        off the program timed at ``terms`` (``ProgramTimer.latency``),
        only when a vector pass meets a matrix-class pass in the banks
        (``pricing.beside_phases``); a matrix-class pass streams its one
        phase over a run.

        Args:
            tiling: The tiling priced.
            passes: Its pass list.
            placement: Its ``Placement``.
            terms: Each pass's ``PassTerms``, ``None`` for one the CPU runs.
            key: Its program timer's key in ``timers``.

        Returns:
            ``pricing.beside_lost``'s ``{pass index: (cycles lost, cycles
            read)}``, the matrix-class pass's included; empty when nothing
            is lost.
        """
        config = self.config
        if not placement.groups or not config.scratchpad_bank_bytes:
            return {}
        table = self.streams(tiling)
        matrix = [
            index
            for index, p in enumerate(passes)
            if {MATRIX, MVM} & set(p.units) and table[index] is not None
        ]
        if not matrix:
            return {}
        shared = (tiling, placement.groups, key[1])
        if shared not in self.beside_of:
            vector = {
                index: streams
                for index, (p, streams) in enumerate(zip(passes, table))
                if index not in matrix
            }
            self.beside_of[shared] = beside_phases(
                passes,
                vector,
                {
                    index: terms[index].internal_starts
                    for index, streams in vector.items()
                    if streams is not None
                },
                placement,
                tuple(
                    (spec.name, tile_bytes(spec, config))
                    for spec in kernel_buffers(passes)
                ),
                config.scratchpad_bank_bytes,
            )
        layouts, phases = self.beside_of[shared]
        if not phases:
            return {}
        windows = []
        self.timers[key].latency(terms, windows)
        beats = {}
        for index in matrix:
            (phase,) = table[index].phases
            beats[index] = [
                bank_loads(phase.streams, shares) for shares in layouts
            ]
        return beside_lost(windows, phases, beats)

    def _pass_terms(self, kernel_pass, streams, layouts, beside):
        """What does ``kernel_pass``, a pass off the systolic array, cost:
        its ``PassTerms``?  Its ``streams`` priced on the bank layouts
        ``layouts`` (``pricing.placement_layouts``), plus the ``beside``
        cycles it loses beside a pass on another unit: one on the
        matrix-vector unit at its price, its riding half placed by the
        unit's output blocks; any other at its price on the vector unit."""
        config = self.config
        units = set(kernel_pass.units)
        span = math.ceil(mean_pass_cycles(streams, layouts)) + beside
        if MVM not in units:
            return PassTerms(
                engine="",
                vector=True,
                fill=0,
                span=span,
                tail=0,
                internal_starts=internal_pass_starts(
                    kernel_pass, streams, layouts
                ),
            )
        features, _, _ = gemv_operands(kernel_pass)
        blocks = math.ceil(features / config.pe_array_size[0])
        ridings = [
            mvm_riding_cycles(kernel_pass, config, shares) for shares in layouts
        ]
        return PassTerms(
            engine="mvm",
            vector=VECTOR_UNIT in units,
            fill=0,
            span=span,
            tail=0,
            riding=math.ceil(sum(ridings) / len(ridings)),
            lead_steps=MVU_BUFFERED_OUTPUT_BLOCKS,
            first_row_steps=1,
            steps=blocks,
        )

    def _stem_timing(self, kernel_pass, conv, span, rows, riding):
        """What ``PassTiming`` does the matrix op's pass on the array carry
        when it is a resnet stem's under the toolchain's replication
        tiling: its steady span ``span`` between the first weight tile's
        fill and the last output tile's skew and drain
        (``pricing.resnet_stem_ramps``)?  ``None`` for any other pass,
        which runs its feeds alone.

        The last tile parks and drains as a mapped matrix op's
        (``VoyagerGemm.matrix_cycles``): it parks when the accumulator has
        a second bank and the tail moves more than a bus word per vector
        (``pricing.tile_parks``), and drains at the riding half's pace per
        vector when ops ride, else at the bus beats of each vector's store
        and the reads of its riding operands
        (``pricing.output_vector_beats``).

        Args:
            kernel_pass: The pass.
            conv: The pass's ``ConvPass``.
            span: Its steady span: its streams' price.
            rows: The output vectors it makes (``array_pass_extent``).
            riding: The riding ops' cycles over the pass, 0 when none
                ride it.
        """
        config = self.config
        anchor = self.make_passes.anchor
        port = scratchpad_port_bits(config, node_dtype_bits(anchor.args[0]))
        ramps = resnet_stem_ramps(
            conv, config.pe_array_size, node_dtype_bits(anchor.args[1]), port
        )
        if ramps is None:
            return None
        fill, skew, tile_vectors = ramps
        array_columns = config.pe_array_size[1]
        written = [window_of(entry)[0] for entry in kernel_pass.out_specs]
        values = max(written, key=lambda spec: math.prod(spec.tile_sizes))
        scales = [spec for spec in written if spec is not values]
        vector_bits = _bits(values) * array_columns
        # A riding operand's elements per output vector: its tile's extent
        # along the features, the last dim, up to the array's columns.
        riding_bits = [
            _bits(spec) * min(array_columns, spec.tile_sizes[-1])
            for spec in _riding_operands(kernel_pass)
        ]
        parked = tile_parks(
            config.double_buffered_accum_buffer, vector_bits, riding_bits, port
        )
        drain = 0
        if parked:
            beats = output_vector_beats(
                vector_bits,
                _bits(scales[0]) if scales else 0,
                riding_bits,
                port,
            )
            pace = riding / rows if riding else None
            drain = parked_drain(tile_vectors, beats, pace)
        return PassTiming(fill, span, skew, drain, parked)

    def _array_terms(self, kernel_pass, span, tiling):
        """The ``PassTerms`` of the matrix op's pass on the systolic array
        under grid ``tiling`` at ``span`` cycles (its streams' price), and
        its ``PassTiming`` (``_stem_timing``, ``None`` for all but a resnet
        stem): a resnet stem's fill and tail, no fill or tail for any
        other, and its riding half the riding ops' price
        (``pricing.riding_ops_cycles``), meeting the pass one output block
        of its rows, at most an accumulator bank, at a time, on the direct
        path or parked as the timing has it."""
        config = self.config
        reduction, positions, features, conv = (
            self.make_passes.grid_matrix_pass(tiling)
        )
        sweeps, rows = array_pass_extent(
            reduction, positions, features, config.pe_array_size
        )
        rides = VECTOR_UNIT in kernel_pass.units
        riding = 0
        if rides:
            riding = riding_ops_cycles(
                *pass_riding_cycles(kernel_pass, config), config
            )
        timing = self._stem_timing(kernel_pass, conv, span, rows, riding)
        fill = skew = tail = 0
        parked = False
        if timing is not None:
            fill = timing.buffer_fill
            skew = timing.skew
            tail = math.ceil(timing.skew + timing.drain)
            parked = timing.parked
        block_rows = rows
        if config.accum_buffer_size is not None:
            block_rows = min(rows, config.accum_buffer_size)
        first_feeds, lead_feeds = riding_feeds(
            sweeps, block_rows, parked, config.double_buffered_accum_buffer
        )
        step_feeds = sweeps * rows
        pass_terms = PassTerms(
            engine="mma",
            vector=rides,
            fill=fill,
            span=span,
            tail=tail,
            skew=skew,
            riding=riding + KERNEL_LAUNCH_OVERHEAD if rides else 0,
            lead_steps=lead_feeds,
            first_row_steps=first_feeds,
            steps=step_feeds,
        )
        return pass_terms, timing


def _bits(spec):
    """How many bits does one element of buffer ``spec`` take on chip?"""
    return get_dtype_width(spec.logical_dtype or spec.dtype)


def _riding_operands(kernel_pass):
    """Which buffers does the vector half of a pass on the array read
    beside the matrix op's operands?  The specs of its vector reads
    (``step_program.pass_accesses``), a whole kernel input left out."""
    reads = pass_accesses(kernel_pass).vector_reads
    entries = [kernel_pass.in_specs[position] for position in reads]
    return [window_of(e)[0] for e in entries if not isinstance(e, int)]
