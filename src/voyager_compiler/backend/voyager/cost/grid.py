"""Voyager kernels the grid search tiles: a vector kernel, a matrix-vector
GEMM, a pool or a conv built whole (``VoyagerGrid``).  Its buffers are the
ones its pass list names, packed into scratchpad banks (``fit``), and its
price is the latency of the program its pass list makes
(``step_program``), each pass at the terms it gives the pass
(``Cost.passes``), which the reporting estimator times.
"""

import functools
import itertools
import math
import operator
from dataclasses import replace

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
    NOT_PRICED,
    PING_PONG_SLOTS,
    CannotFuse,
    Cost,
    InputSpec,
    OpModel,
    OutputSpec,
    PassTiming,
    Placement,
    ScratchSpec,
    buffer_transfers,
    guarded_steps,
    kernel_buffers,
    scratch_slot_moves,
    shared_output,
    slotted_transfers,
    window_load_guards,
    window_loaded_inputs,
    window_of,
    window_stored_outputs,
)

from ..banks import OneSlotRoom, bank_loads, group_buffers, phase_loads
from ..units import MATRIX, MVM, VECTOR_UNIT
from .pricing import (
    KERNEL_LAUNCH_OVERHEAD,
    MVU_BUFFERED_OUTPUT_BLOCKS,
    array_pass_extent,
    array_pass_streams,
    beside_lost,
    dispatch_shares,
    gemv_operands,
    internal_pass_starts,
    matrix_pass_cycles,
    mean_pass_cycles,
    meets_beside,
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
    swept_transfers,
    tile_bytes,
    tile_parks,
    transfer_bytes,
    window_load_bytes,
    window_read_tails,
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
    "one_slot_buffers",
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


def stored_source_slots(passes, grid, lag):
    """The slots of each scratch tile a result is stored from a window of,
    in a kernel whose stores trail its compute (``lag`` above 0), when the
    sweep moves the tile between slots (``scratch_slot_moves``): those of
    the result's own tile (``buffer_slots``), which it stands in for.  The
    store reads a tile a step after its pass wrote it, so the next tile
    goes to the other slot (``PipelinedKernel._source_slots``).  The pass
    writes the tile on every tile of the result, whichever of them a
    window's ``guards`` store, so the slots count them all, as the store
    counter does (``_BufferedRef._counts_tile``).

    Args:
        passes: The kernel's ``Pass`` tuple.
        grid: The kernel's grid.
        lag: Steps the kernel's stores trail its compute.

    Returns:
        ``{tile name: slots}``; empty at lag 0, where a tile is stored
        before the next is written.
    """
    if not lag:
        return {}
    slots = {}
    for spec in window_stored_outputs(passes):
        holder = spec.stored_from.spec
        if isinstance(holder, ScratchSpec) and scratch_slot_moves(
            holder, grid, lag
        ):
            # A tile several windows are stored from takes the most slots.
            whole = replace(spec, guards=())
            slots[holder.name] = max(
                slots.get(holder.name, 1), buffer_slots(whole, grid)
            )
    return slots


def _written_ahead_of_its_store(spec, passes, grid, lag):
    """Would the next block of output ``spec``, in a kernel whose stores
    trail its compute by ``lag`` steps, be written before the store of the
    block before it is issued?  Not when every pass writing it runs only on
    the last of the steps one block spans, which outnumber ``lag``: each
    guard picks the last index of grid dims the output does not follow,
    inner to every dim it steps along, and every other stepped grid dim is
    one it follows.  The store, issued on the next block's first step, then
    comes ahead of that block's write, which the sync pass makes wait."""
    # An entry may follow several grid dims (a split batch dim).
    stepped = {
        g
        for entry in spec.index_map
        if entry is not None
        for g in (entry if isinstance(entry, tuple) else (entry,))
        if grid[g] > 1
    }
    others = {g for g, extent in enumerate(grid) if extent > 1} - stepped
    writers = [
        kernel_pass
        for kernel_pass in passes
        if any(window_of(e)[0].name == spec.name for e in kernel_pass.out_specs)
    ]
    if not writers:
        return True
    for kernel_pass in writers:
        guarded = set()
        for dim, value, cond_fn in kernel_pass.guards:
            dims = dim if isinstance(dim, tuple) else (dim,)
            if (
                cond_fn is not operator.eq
                or value != math.prod(grid[d] for d in dims) - 1
            ):
                return True
            guarded.update(dims)
        if (
            others != {d for d in guarded if grid[d] > 1}
            or any(d < g for d in guarded for g in stepped)
            or math.prod(grid[d] for d in guarded) <= lag
        ):
            return True
    return False


def one_slot_buffers(buffers, slots, lag, passes, grid):
    """The buffers ``one_slot_placements`` may drop to one slot."""
    return [
        spec.name
        for spec in buffers
        if slots[spec.name] > 1
        and (
            isinstance(spec, InputSpec)
            or (
                isinstance(spec, OutputSpec)
                and shared_output(spec) is None
                and not (
                    lag and _written_ahead_of_its_store(spec, passes, grid, lag)
                )
            )
        )
    ]


def one_slot_placements(buffers, slots, lag, place, passes, grid, room=None):
    """The placements of a kernel whose buffers do not fit at ``slots``
    with the fewest of its ping-ponged inputs and outputs at one slot: every
    set of that many that ``place`` fits, in buffer order.

    In one slot, an input's next tile is loaded once the passes reading its
    current tile are done, and an output's next tile is written once its
    current tile is stored; the sync pass makes that wait and the price
    charges it.  An output of a kernel whose stores trail its compute
    (``lag`` above 0) keeps its slots when the builder would store its tile
    after the next step's passes have written the slot
    (``_written_ahead_of_its_store``).  An output stored from another
    output's tile takes that output's slots, so it is not offered.

    Args:
        buffers: The kernel's buffers (``kernel_buffers``).
        slots: Each buffer's slot count, by name.
        lag: Steps the kernel's stores trail its compute.
        place: Returns the ``Placement`` of the buffers at the slot counts
            it is given, or ``None`` when they do not fit.
        passes: The kernel's pass list.
        grid: The kernel's grid.
        room: Rules out the sets ``place`` cannot fit before it groups
            them (``banks.OneSlotRoom``), for a ``place`` that groups the
            buffers by ``banks.group_buffers`` at the slot counts it is
            given; ``None`` to place every set.

    Returns:
        The placements; empty when none fits even with every such buffer
        at one slot.
    """
    names = one_slot_buffers(buffers, slots, lag, passes, grid)
    # One slot each for all of them is the most room the rule gives.
    if not names or place({**slots, **dict.fromkeys(names, 1)}) is None:
        return []
    for count in range(1, len(names) + 1):
        if room is not None and not room.fits_any(names, count):
            continue
        chosen_slots = (
            {**slots, **dict.fromkeys(chosen, 1)}
            for chosen in itertools.combinations(names, count)
            if room is None or room.fits(chosen)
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
        prices: Exact prices of placements considered during fitting and
            ranking, local to this pass list variant.
        streams_of: Each tiling's ``streams``, read once: its fit and its
            prices under every placement read them.
    """

    def __init__(self, planner, space, config, lag=0):
        self.lag = lag
        self.make_passes = planner
        self.space = space
        self.key = None
        self.config = config
        self.limits = planner.grid_limits(space.lanes)
        self.timers = {}
        self.prices = {}
        self.streams_of = {}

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
            slot count.  ``None`` when the tiling has no pass list, does
            not fit even as one group, or the model cannot price its
            placement (``CannotFuse``), the refusal counted as ``price``
            counts it.
        """
        try:
            return self._fit(tiling)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NOT_PRICED}: {refusal.reason}", refusal.not_built
            )

    def _fit(self, tiling):
        """``fit``'s answer.

        Raises:
            CannotFuse: The model cannot price a placement of ``tiling``.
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
        slots.update(stored_source_slots(passes, grid, self.lag))
        sizes = {spec.name: tile_bytes(spec, config) for spec in buffers}
        tails = window_read_tails(passes, grid, config)
        if not config.scratchpad_bank_bytes:
            needed = sum(sizes[name] * slots[name] for name in sizes)
            needed += sum(tails.values())
            if needed > config.usable_scratchpad_size:
                return self.refuse(SCRATCHPAD_LIMIT)
            return Placement(slots=slots)
        placement = self._place(tiling, buffers, passes, sizes, tails, slots)
        if placement is None:
            placement = self._with_one_slot(
                tiling, buffers, passes, sizes, tails, slots
            )
        if placement is None:
            return self.refuse(SCRATCHPAD_LIMIT)
        return self._with_second_slots(
            tiling, buffers, passes, placement, sizes, tails
        )

    def _place(self, tiling, buffers, passes, sizes, tails, slots):
        """The ``Placement`` of ``tiling``'s buffers at ``slots`` slots per
        buffer, grouped by ``banks.group_buffers``, or ``None`` when they
        do not fit.

        Args:
            tiling: The tiling placed.
            buffers: Its pass list's buffers (``kernel_buffers``).
            passes: Its pass list.
            sizes: Each buffer's bytes per slot, by name.
            tails: The bytes a fetch reads past each buffer's last slot,
                by name (``pricing.window_read_tails``).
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
            tails,
        )
        if grouped is None:
            return None
        groups, tier = grouped
        return Placement(groups, slots, tier)

    def _with_one_slot(self, tiling, buffers, passes, sizes, tails, slots):
        """The fastest of ``one_slot_placements`` of ``tiling``'s buffers,
        the earliest on a tie; ``None`` when none fits.

        Args:
            tiling: The tiling placed.
            buffers: Its pass list's buffers (``kernel_buffers``).
            passes: Its pass list.
            sizes: Each buffer's bytes per slot, by name.
            tails: The bytes a fetch reads past each buffer's last slot,
                by name (``pricing.window_read_tails``).
            slots: Each buffer's slot count, by name, which do not fit.
        """
        config = self.config
        room = OneSlotRoom(
            tuple(
                (spec.name, sizes[spec.name], slots[spec.name])
                for spec in buffers
            ),
            config.usable_scratchpad_banks,
            config.scratchpad_bank_bytes,
        )
        placements = one_slot_placements(
            buffers,
            slots,
            self.lag,
            lambda choice: self._place(
                tiling, buffers, passes, sizes, tails, choice
            ),
            passes,
            self.make_passes.tile(tiling).grid,
            room,
        )
        if not placements:
            return None
        return min(
            placements,
            key=lambda placement: self.cost(tiling, placement).latency,
        )

    def _with_second_slots(
        self, tiling, buffers, passes, placement, sizes, tails
    ):
        """``placement``, or the placement with a second slot for each
        scratch tile another unit reads, grouped anew, when that still fits
        the banks and prices faster; a tie keeps one slot.

        Args:
            tiling: The tiling placed.
            buffers: Its pass list's buffers (``kernel_buffers``).
            passes: Its pass list.
            placement: Its placement, every scratch tile in one slot.
            sizes: Each buffer's bytes per slot, by name.
            tails: The bytes a fetch reads past each buffer's last slot,
                by name (``pricing.window_read_tails``).
        """
        if not self.lag:
            return placement
        offered = second_slot_candidates(
            passes, self.make_passes.tile(tiling).grid, self.lag
        )
        if not offered:
            return placement
        slots = {**placement.slots, **dict.fromkeys(offered, PING_PONG_SLOTS)}
        wider = self._place(tiling, buffers, passes, sizes, tails, slots)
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
        key = (
            tiling,
            placement.groups,
            tuple(placement.slots.items()),
            placement.tier,
        )
        if key not in self.prices:
            # A refusal must be counted every time the model is asked.
            self.prices[key] = self._cost(tiling, placement)
        return self.prices[key]

    def _cost(self, tiling, placement):
        """Compute one complete price, including pass timings."""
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
                    continue
                if MATRIX in kernel_pass.units:
                    span = math.ceil(mean_pass_cycles(streams, layouts))
                    found, timing = self._array_terms(
                        kernel_pass, span + beside, tiling
                    )
                else:
                    found = self._pass_terms(
                        kernel_pass, streams, layouts, beside
                    )
                terms.append(found)
            return tuple(terms), timing

        terms, timing = pass_terms({})
        lost = self._beside_charge(tiling, passes, placement, terms, key)
        if lost:
            # Each pass is charged its own loss, in whole cycles; no riding
            # half is charged (``_beside_charge``).
            terms, timing = pass_terms(
                {
                    index: math.ceil(cycles / read)
                    for (index, _), (cycles, read) in lost.items()
                }
            )
        traffic = 0
        for spec in kernel_buffers(passes) + window_stored_outputs(passes):
            if isinstance(spec, (InputSpec, OutputSpec)):
                transfers = slotted_transfers(
                    spec, grid, slots.get(spec.name, 1)
                )
                moved, _ = swept_transfers(spec, transfers, grid, self.config)
                traffic += moved
        # An input loaded into a window is loaded on every step its load
        # runs (``window_load_guards``).
        for index, spec, _ in window_loaded_inputs(passes):
            steps = guarded_steps(window_load_guards(passes[index], spec), grid)
            traffic += steps * window_load_bytes(spec)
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
        only when a vector pass can meet a matrix-class pass in the banks
        (``pricing.meets_beside``); a matrix-class pass streams its one
        phase over a run, each laid out in the slots its dispatch names
        (``pricing.dispatch_shares``).  A riding half's own streams are not
        read apart from its pass's, so no riding half is charged.

        Args:
            tiling: The tiling priced.
            passes: Its pass list.
            placement: Its ``Placement``.
            terms: Each pass's ``PassTerms``, ``None`` for one the CPU runs.
            key: Its program timer's key in ``timers``.

        Returns:
            ``pricing.beside_lost``'s ``{(pass index, riding): (cycles
            lost, windows read)}``, the matrix-class pass's included; empty
            when nothing is lost.
        """
        config = self.config
        if not placement.groups or not config.scratchpad_bank_bytes:
            return {}
        table = self.streams(tiling)
        matrix = {
            index
            for index, p in enumerate(passes)
            if {MATRIX, MVM} & set(p.units) and table[index] is not None
        }
        vector = {
            index: streams
            for index, streams in enumerate(table)
            if index not in matrix and streams is not None
        }

        def buffers(indices):
            return {
                stream.buffer
                for index in indices
                for phase in table[index].phases
                for stream in phase.streams
            }

        if not matrix or not meets_beside(
            placement.groups, buffers(vector), buffers(matrix)
        ):
            return {}
        sizes = tuple(
            (spec.name, tile_bytes(spec, config))
            for spec in kernel_buffers(passes)
        )
        slot_counts = tuple(placement.slots.items())

        def shares(slots):
            return dispatch_shares(
                placement.groups,
                sizes,
                slot_counts,
                config.scratchpad_bank_bytes,
                slots,
            )

        @functools.cache
        def matrix_loads(key, _riding):
            index, _, slots = key
            if index not in matrix:
                return None
            (phase,) = table[index].phases
            return bank_loads(phase.streams, shares(slots))

        @functools.cache
        def vector_loads(key):
            index, riding, slots = key
            if riding or index not in vector:
                return None
            groups = [phase.streams for phase in vector[index].phases]
            starts = terms[index].internal_starts
            if len(starts) != len(groups):
                groups = [[s for group in groups for s in group]]
                starts = (0.0,)
            return [
                bank_loads(group, shares(slots)) for group in groups
            ], starts

        windows = []
        self.timers[key].latency(terms, windows)
        return beside_lost(windows, vector_loads, matrix_loads)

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
