"""How many cycles does a kernel's program take, event by event as the
reporting estimator times it, before the kernel is built?

The pipelined builder (``PipelinedKernel``) turns a kernel's pass list into
a program: a prologue loading the blocks the loop does not, then per grid
step each tiled input's load, a sparse GEMM's gather of its outlier CSR
(``CsrGather``), each running pass as one dispatch, and each finished
output tile's store, then an epilogue storing the last tile.  The
sync pass (``codegen/sync.py``) makes every dependency a counter wait: an
access of a buffer slot waits for the last writer of what it reads and the
last toucher of what it overwrites, on every unit and on every other DMA
stream of the buffer; a dispatch takes the waits as hardware waits of its
passes' units, a copy as CPU waits before it.  The estimator
(``estimator/scheduler.py``) times that program.

``kernel_program`` writes the same program from the pass list, the grid,
the slots and the store lag, as each distinct step's events once and the
steps as the grid's loops nest them (``_step_tree``); ``ProgramTimer``
times it with the estimator's rules.  Every rule is a maximum of sums, so
each step is a max-plus matrix over the cycles its events leave behind --
the *state*: the CPU clock, the DMA engine, each unit's free cycle and last
compute start, its params queue, and per buffer slot, accessor and posting
counter the completion of the last access the sync pass would wait on --
and a sweep carries the state through its steps' matrices, a long run of
repeats stepped over once it is steady (``_run_applied``).
"""

import functools
import math
from dataclasses import dataclass

import numpy as np
import torch

from voyager_compiler.codegen.bufferize.ops import UNITS, padded_load_block
from voyager_compiler.codegen.csr import (
    BLOCK_TABLE,
    CSR_DATA_BUFFER,
    CSR_INDICES_BUFFER,
    CSR_INDPTR_BUFFER,
    GATHERED_DATA,
    GATHERED_INDICES,
    gather_step,
    gathering_steps,
)
from voyager_compiler.codegen.node_info import is_nop
from voyager_compiler.codegen.tiling import (
    CannotFuse,
    InputSpec,
    OutputSpec,
    ScratchSpec,
    entry_steps,
    held_blocks,
    kernel_buffers,
    revisit_guards,
    scratch_slot_moves,
    scratch_steps_per_block,
    shared_output,
    window_load_positions,
    window_load_guards,
    window_loaded_inputs,
    window_of,
    window_stored_outputs,
)
from voyager_compiler.hardware_config import dram_cycles
from voyager_compiler.ops import is_gemm_op

from ..units import VECTOR_UNIT
from .pricing import (
    CPU_CYCLES_PER_ARITHMETIC_ELEMENT,
    CPU_SYNC_COMMAND_CYCLES,
    CPU_VECTOR_PASS_CYCLES,
    held_passes,
    host_pass_cycles,
    is_padded,
    landed_spec,
    padded_block_index,
    padded_blocks,
    padded_sweep,
    record_write_cycles,
    transfer_bytes,
    transfer_cycles,
    window_load_bytes,
)

# The sync pass's unit counters: a matrix-class pass waits under the first,
# a vector pass under the second.
MATRIX, VECTOR = UNITS
# The SpMM unit's op: a GEMM's sparse correction.
_SPMM = torch.ops.quantized_ops.spmm_csr.default
# The latency of a path that does not exist, in max-plus arithmetic.
NO_PATH = -math.inf
# Sync state kinds: the last access touching a slot, and the last writing
# it.
TOUCH, WRITE = "touch", "write"
# The state's clocks, first in its order: the CPU, the DMA engine, the
# latest done of any event, the last compute end and start of the array
# and of the matrix-vector unit, and the vector unit's free cycle.
CLOCKS = (
    "cpu",
    "dram",
    "end",
    "mma_free",
    "mma_start",
    "mvm_free",
    "mvm_start",
    "vector_free",
)
# The units with a params path, in the state's order after the clocks.
QUEUED_LANES = ("mma", "mvm", "vector")
# Repeats of a run carried on the state while looking for its steady state
# (``_steady_advance``); a run that has none by then takes its matrix by
# repeated squaring.
STEADY_PROBE = 4
# Repeats of one step carried on the state outright: a matrix-vector
# product each, cheaper than the squarings that would replace them.
CARRIED_STEP_REPEATS = 8
# Grids of fewer steps have their step table built in full; a larger one
# is built over its long dims' edges and two stretches of their interior
# (``_grid_stretches``).
STRETCHED_STEPS = 1 << 16
# Runs of a dim's subtrees few enough to multiply as they come, without
# looking for a period among them.
SHORT_RUNS = 4
# The largest product of a step table's value ranges ``_distinct_rows``
# packs a row of it under: the radix it scales a column by is an int64.
MAX_STEP_KEY = np.iinfo(np.int64).max
# A sparse GEMM's staging tiles, in the order a block's copies fill them.
STAGING_TILES = (GATHERED_DATA, GATHERED_INDICES)
# An outlier quantize's staging tiles, in the order its CSR store empties
# them.
STORED_TILES = (CSR_INDPTR_BUFFER, CSR_DATA_BUFFER, CSR_INDICES_BUFFER)


@dataclass(frozen=True)
class CsrGather:
    """The gather of a sparse GEMM's outlier CSR, as its builder writes it
    (``bufferize/sparse_gemm.py``, ``_SparseGather``).

    The table of block positions is copied on chip whole before the loop.
    On a step that gathers, after the step's loads, the CPU reads the row
    pointer tile and the table, and per row block of the row tile copies
    the block's values, then its column indices, into the staging slot the
    step's passes read.  Which steps gather and which slot each fills
    are ``csr.gather_step``'s.  No op of a pass is handed the table.

    Attributes:
        pointers: The row pointer tile's buffer.
        blocks: The producer's row blocks one row tile gathers.
        grid_m: The grid dim of the rows.
        grid_k: The grid dim of the reduction.
        table_bytes: Bytes of the table's copy.
        block_bytes: Bytes one block's copy moves into each of the
            ``STAGING_TILES``, in their order.
    """

    pointers: str
    blocks: int
    grid_m: int
    grid_k: int
    table_bytes: int
    block_bytes: tuple

    def copies(self, grid):
        """Which copies does the gather make over the sweep of ``grid``?
        ``(buffer, bytes of one copy, copies)`` of each of its buffers."""
        gathers = gathering_steps(grid, self.grid_m, self.grid_k)
        staged = [
            (name, n_bytes, self.blocks * gathers)
            for name, n_bytes in zip(STAGING_TILES, self.block_bytes)
        ]
        return [(BLOCK_TABLE, self.table_bytes, 1), *staged]


@dataclass(frozen=True)
class PassAccesses:
    """What the sync pass reads off one pass's dispatch.

    Attributes:
        matrix_reads: Positions in ``in_specs`` the pass's matrix op reads.
        vector_reads: Positions its other ops read.
        writer: The unit whose pass writes the results and posts:
            ``MATRIX`` for a matrix op no op follows and no SpMM unit
            runs, else ``VECTOR``.
    """

    matrix_reads: tuple
    vector_reads: tuple
    writer: str


@dataclass(frozen=True)
class PassTerms:
    """What one pass costs, in the estimator's whole cycles: the price the
    search gives each pass (``Cost.passes``), which bufferization stamps on
    the pass's dispatch for the estimator to time.

    The matrix pass's riding half is placed by the unit's steps -- row
    feeds into the systolic array, output blocks of the matrix-vector unit
    -- its span spread evenly over them: the lead and the first row are
    counted in steps, so a span measured in place of ``span`` moves them
    in proportion (``steps_cycles``).

    Attributes:
        engine: The matrix-class unit it runs on (``"mma"``, the array, or
            ``"mvm"``, the matrix-vector unit), or ``""`` for a pass on the
            vector unit alone.
        vector: It has a vector pass (a riding half beside ``engine``).
        fill: Cycles its compute starts after it is ready on an idle unit.
        span: Its compute span.
        tail: Cycles from its compute end to its done.
        spmm: Its pass on the array runs its outlier correction on the
            SpMM unit beside it.
        skew: The systolic skew opening the tail.
        riding: The riding half's own cycles.
        lead_steps: Steps the matrix pass computes before the vector unit
            must take its riding half.
        first_row_steps: Steps from the matrix compute start to the first
            final output row, before the skew.
        steps: Steps of the whole matrix pass.
        internal_starts: A vector-only pass's internal passes, by when each
            takes its handshake, as a fraction of its span.
    """

    engine: str
    vector: bool
    fill: int
    span: int
    tail: int
    spmm: bool = False
    skew: int = 0
    riding: int = 0
    lead_steps: int = 0
    first_row_steps: int = 0
    steps: int = 1
    internal_starts: tuple = (0.0,)

    def steps_cycles(self, count, span):
        """Cycles ``count`` of the pass's steps take when it computes for
        ``span``."""
        return math.ceil(count * span / self.steps)

    def no_faster_than(self, other):
        """Can no program finish sooner with this pass at these terms than
        with it at ``other``'s?  It cannot when the two differ only in
        cycles and steps the timer adds or takes a maximum over, none of
        them in its favour: every term it adds is at least ``other``'s, the
        first row comes no sooner, and the matrix pass holds for its riding
        half no fewer steps (``lead_steps`` no larger)."""
        return (
            self.engine == other.engine
            and self.vector == other.vector
            and self.steps == other.steps
            and self.internal_starts == other.internal_starts
            and self.fill >= other.fill
            and self.span >= other.span
            and self.tail >= other.tail
            and self.skew >= other.skew
            and self.riding >= other.riding
            and self.first_row_steps >= other.first_row_steps
            and self.lead_steps <= other.lead_steps
        )

    @property
    def lead(self):
        """Cycles the matrix pass computes before the vector unit must take
        its riding half, at its own span."""
        return self.steps_cycles(self.lead_steps, self.span)

    @property
    def first_row(self):
        """Cycles from the matrix compute start to the first final output
        row, before the skew, at its own span."""
        return self.steps_cycles(self.first_row_steps, self.span)

    @property
    def riding_offset(self):
        """Signed offset of the riding half relative to the matrix compute end."""
        return -min(self.span, self.lead)

    @property
    def handshake_cycles(self):
        """Vector handshakes measured from the start of this pass."""
        return tuple(math.floor(f * self.span) for f in self.internal_starts)


@dataclass(frozen=True)
class Stretch:
    """How the step table spans one long grid dim: its first ``head``
    indices, two stretches of ``chunk`` interior indices and its last
    ``tail`` indices.  The dim itself holds ``copies`` such stretches
    between its head and tail, each one the step table's second.

    Attributes:
        head: Leading indices kept.
        chunk: Indices per stretch.
        copies: Stretches the dim holds.
        tail: Trailing indices kept.
    """

    head: int
    chunk: int
    copies: int
    tail: int

    @property
    def table_extent(self):
        """The dim's extent in the step table."""
        return self.head + 2 * self.chunk + self.tail

    def stretched(self, items):
        """``items``, one per index of the dim in the step table, as one
        per index of the dim itself."""
        second = self.head + self.chunk
        return (
            items[:second]
            + items[second : second + self.chunk] * (self.copies - 1)
            + items[second + self.chunk :]
        )


def pass_accesses(kernel_pass):
    """The ``PassAccesses`` of ``kernel_pass``, as the sync pass reads the
    dispatch its ops become (``sync._dispatch``).  The pass's matrix op is
    its first GEMM or SpMM when the pass holds a unit besides the vector
    unit (``sync._on_matrix_class_unit``); the matrix-class pass reads its
    operands, the vector pass every other op's, a view of an operand is
    that operand, and a value an op computes is no operand.  The results
    are written by the matrix-class pass when the matrix op is the last op
    and runs on no SpMM unit, else by the vector pass.

    Args:
        kernel_pass: A ``Pass`` with units.
    """
    placeholders = [n for n in kernel_pass.graph.nodes if n.op == "placeholder"]
    bound = {node: index for index, node in enumerate(placeholders)}
    ops = []
    for node in kernel_pass.graph.nodes:
        if node.op != "call_function":
            continue
        if is_nop(node):
            inputs = node.all_input_nodes
            if inputs and inputs[0] in bound:
                bound[node] = bound[inputs[0]]
            continue
        reads = [bound[n] for n in node.all_input_nodes if n in bound]
        ops.append((node, reads))
    matrix = None
    if any(unit != VECTOR_UNIT for unit in kernel_pass.units):
        matrix = next(
            (op for op, _ in ops if is_gemm_op(op) or op.target is _SPMM),
            None,
        )
    matrix_reads, vector_reads = [], []
    for op, reads in ops:
        target = matrix_reads if op is matrix else vector_reads
        target += [r for r in reads if r not in target]
    spmm = matrix is not None and (
        matrix.target is _SPMM or matrix.kwargs.get("A_data") is not None
    )
    direct = matrix is not None and ops[-1][0] is matrix and not spmm
    writer = MATRIX if direct else VECTOR
    return PassAccesses(tuple(matrix_reads), tuple(vector_reads), writer)


def program_accesses(passes):
    """Each pass's ``PassAccesses``, ``None`` for a pass the CPU runs (one
    with no unit): the ``accesses`` of ``kernel_program``."""
    return tuple(pass_accesses(p) if p.units else None for p in passes)


def program_timer(
    passes, grid, slots, lag, order, config, gather=None, store=None
):
    """The ``ProgramTimer`` of the program a kernel's pass list makes
    (``kernel_program``), each DMA at the estimator's whole cycles
    (``dram_cycles``).

    Args:
        passes: The kernel's ``Pass`` tuple.
        grid: The grid.
        slots: Each buffer's slot count, by name (the placement's).
        lag: Steps a tile's store trails its compute (0 or 1).
        order: The kernel's input names, in placeholder order.
        config: The ``AcceleratorConfig``.
        gather: The ``CsrGather`` of a sparse GEMM, ``None`` for any other
            kernel.
        store: An outlier quantize's CSR store (``_CsrStore``): the bytes
            each step copies out of each of ``STORED_TILES`` and the table's
            once the sweep ends, by buffer; ``None`` for any other kernel.
    """
    program = kernel_program(
        passes, program_accesses(passes), grid, slots, lag, order, gather, store
    )
    loads, stores = {}, {}
    for spec in kernel_buffers(passes) + window_stored_outputs(passes):
        if isinstance(spec, ScratchSpec):
            continue
        target = stores if isinstance(spec, OutputSpec) else loads
        if is_padded(spec):
            target[spec.name] = functools.partial(dram_cycles, config=config)
        else:
            target[spec.name] = transfer_cycles(spec, config)
    for _, spec, _ in window_loaded_inputs(passes):
        loads[spec.name] = dram_cycles(window_load_bytes(spec), config)
    if gather is not None:
        for name, n_bytes, _ in gather.copies(grid):
            loads[name] = dram_cycles(n_bytes, config)
    for name, n_bytes in (store or {}).items():
        stores[name] = dram_cycles(n_bytes, config)
    return ProgramTimer(program, slots, loads, stores)


def _tiled_dims(spec, grid, full_grid):
    """``(grid dim, repeat)`` of each grid dim moving a dim of ``spec``
    that ``grid``, the step table's over the kernel's ``full_grid``, steps
    (``pipeline.spec_tiled_dims``)."""
    broadcast = getattr(spec, "is_broadcast", None)
    repeat = getattr(spec, "repeat", None)
    return [
        (g, r)
        for d, entry in enumerate(spec.index_map)
        if not (broadcast is not None and broadcast[d])
        for g, r in entry_steps(
            entry, repeat[d] if repeat is not None else 1, full_grid
        )
        if grid[g] > 1
    ]


def _advances_every_step(dims, grid):
    """Whether the block changes on every step: the spec follows the
    innermost stepped grid dim one to one."""
    stepped = [g for g in range(len(grid)) if grid[g] > 1]
    return bool(stepped) and any(g == stepped[-1] and r == 1 for g, r in dims)


def _tiled_inputs(passes, order):
    """The kernel's loaded buffers in the order its loop loads them: by
    kernel input (``order``, the kernel's placeholder names), the pieces of
    one input in pass-list order (``build_kernel``)."""
    loaded = [s for s in kernel_buffers(passes) if isinstance(s, InputSpec)]
    found = []
    for name in order:
        found += [s for s in loaded if (s.source or s.name) == name]
    if len(found) != len(loaded):
        missing = [s.name for s in loaded if s not in found]
        raise ValueError(
            f"loaded buffers {missing} name no kernel input of {order}"
        )
    return found


def _outputs(passes):
    """The kernel's outputs in store order (``build_kernel``)."""
    stored = [s for s in kernel_buffers(passes) if isinstance(s, OutputSpec)]
    return sorted(
        stored + list(window_stored_outputs(passes)),
        key=lambda spec: (spec.result, spec.offsets or ()),
    )


def kernel_program(passes, accesses, grid, slots, lag, order, gather, store):
    """The program the pipelined builder and the sync pass make of a
    kernel, as the events the estimator times.

    Events, each a hashable tuple:

    * ``("load", name, buffer, slot)``: a DMA into a slot of a loaded
      buffer, of a buffer a sparse GEMM gathers into (``name`` the
      buffer's), or of the buffer a kernel input is loaded into a window
      of (``Pass.loads``, ``name`` the input's), issued among the step's
      tile loads (``window_load_positions``) on each step the pass that
      carries it runs;
    * ``("store", output, buffer, slot)``: a DMA of an output's tile out
      of a slot of ``buffer`` (the output's, or the scratch tile it is
      stored from), ``slot`` ``None`` for every slot;
    * ``("host", reads, writes, cycles)``: a pass the CPU runs (its
      ``accesses`` entry ``None``), or a gather's reads of the row pointers
      and the table, waiting for the producers of the ``(buffer, slot)``
      tiles it reads and writes (``sync._walk_cpu``), then holding the CPU
      for ``cycles``: those of a pass's ops (``host_pass_cycles``), none
      for a gather; it posts nothing;
    * ``("dispatch", index, writer, reads, writes)``: pass ``index``, the
      unit that writes its results and posts, ``reads`` ``((unit,
      ((buffer, slot), ...)), ...)`` per unit, and ``writes`` the
      ``(buffer, slot)`` the writer writes.

    Args:
        passes: The kernel's ``Pass`` tuple.
        accesses: Each pass's ``PassAccesses`` by index, ``None`` for a
            pass the CPU runs (``program_accesses``).
        grid: The grid.
        slots: Each buffer's slot count, by name (the placement's).
        lag: Steps a tile's store trails its compute (0 or 1).
        order: The kernel's input names, in placeholder order.
        gather: The ``CsrGather`` of a sparse GEMM, ``None`` for any other
            kernel.
        store: ``program_timer``'s.

    The step table is built over ``_grid_stretches``' grid: a long dim's
    interior repeats every stretch of its indices -- the blocks its
    operands move through and the slots each buffer cycles through come
    round again -- so the table holds two stretches and the step tree
    repeats the second one.

    Returns:
        ``(prologue, (distinct, tree), epilogue)``: the prologue's events;
        each distinct step's events once, in the order of the first step
        that has them, and the steps as the grid's loops nest them
        (``_step_tree``), each leaf an index into ``distinct``; and the
        epilogue's events.

    Raises:
        NotImplementedError: An output is stored from a scratch tile of
            several slots that the sweep moves between or that the kernel
            picks from.
    """
    stretches = _grid_stretches(passes, grid, slots)
    table_grid = tuple(
        extent if stretch is None else stretch.table_extent
        for extent, stretch in zip(grid, stretches)
    )
    prologue, distinct, kinds, epilogue = _step_kinds(
        passes, accesses, table_grid, slots, lag, order, grid, gather, store
    )
    stepped = [d for d, extent in enumerate(grid) if extent > 1]
    tree = _step_tree(
        kinds,
        tuple(table_grid[d] for d in stepped),
        tuple(stretches[d] for d in stepped),
    )
    return prologue, (distinct, tree), epilogue


def _grid_stretches(passes, grid, slots):
    """Per grid dim, the ``Stretch`` the step table spans it with, or
    ``None`` when the table holds every index of it.

    A dim is stretched when the grid has at least ``STRETCHED_STEPS``
    steps and the dim holds at least three stretches between a head and a
    tail of one more index than the most slots any buffer has (the
    prologue's prefetches, the epilogue's lagged store).  A stretch spans
    the least common multiple of the blocks' repeats on the dim times that
    of every buffer's slot count, so the blocks and every slot cursor
    stand the same at its start whichever copy it is.  A dim a guard
    names is stretched only when the guard tests its first or last index,
    which every copy leaves in place.
    """
    stretches = [None] * len(grid)
    if math.prod(grid) < STRETCHED_STEPS:
        return tuple(stretches)
    slot_period = math.lcm(1, *slots.values())
    edge = max(slots.values(), default=1) + 1
    repeat_of = [1] * len(grid)
    for spec in kernel_buffers(passes):
        repeat = getattr(spec, "repeat", None)
        if repeat is None:
            continue
        for entry, held in zip(spec.index_map, repeat):
            for g, every in entry_steps(entry, held, grid):
                repeat_of[g] = math.lcm(repeat_of[g], every)
    pinned = set()
    # A padded load's edge blocks move less: the grid dims that clip them
    # are kept whole, so the table locates each clipped block.
    for spec in kernel_buffers(passes):
        if isinstance(spec, InputSpec) and is_padded(spec):
            pinned |= _clipped_grid_dims(spec, grid)
    for kernel_pass in passes:
        guards = list(kernel_pass.guards) + list(
            window_load_guards(kernel_pass)
        )
        for spec, _ in kernel_pass.loads:
            guards += spec.guards
        for dim, value, _ in guards:
            dims = dim if isinstance(dim, tuple) else (dim,)
            if value not in (0, math.prod(grid[d] for d in dims) - 1):
                pinned.update(dims)
    for d, extent in enumerate(grid):
        chunk = repeat_of[d] * slot_period
        copies = (extent - 2 * edge) // chunk
        if d in pinned or copies < 3:
            continue
        stretches[d] = Stretch(
            head=edge,
            chunk=chunk,
            copies=copies,
            tail=extent - edge - copies * chunk,
        )
    return tuple(stretches)


def _step_kinds(
    passes, accesses, grid, slots, lag, order, full_grid, gather, store
):
    """``kernel_program``'s program over the step table of ``grid``:
    ``(prologue, distinct, kinds, epilogue)``, ``kinds`` the index into
    ``distinct`` of each step's events (an int64 array, row-major).
    ``full_grid`` is the kernel's grid, which ``grid`` spans
    (``_grid_stretches``); a guard on a dim's last index tests ``grid``'s
    last index, and a held input's blocks (``held_blocks``) are over
    ``full_grid``, whose loads and slots each copy of a stretch leaves in
    place.  The other arguments are ``kernel_program``'s."""
    steps = math.prod(grid)
    inputs = _tiled_inputs(passes, order)
    outputs = _outputs(passes)
    scratch = [s for s in kernel_buffers(passes) if isinstance(s, ScratchSpec)]
    store_source = _store_sources(outputs, grid, slots, lag)
    flat = np.arange(steps)
    # A kernel over scalars has a grid of no dims: its one step has no
    # index to unravel.
    index = (
        np.stack(np.unravel_index(flat, grid), axis=1)
        if grid
        else np.zeros((steps, 0), dtype=np.int64)
    )

    def slot_count(spec):
        return slots.get(spec.name, 1)

    def prefetch(spec):
        return max(0, slot_count(spec) - 1 - lag)

    # Per step, one column per fact a step's events depend on; the steps
    # with equal rows have equal events.
    columns = {}
    # A sparse GEMM's table lands on chip before the loop runs.
    prologue = [] if gather is None else [("load", BLOCK_TABLE, BLOCK_TABLE, 0)]
    for spec in inputs:
        dims = _tiled_dims(spec, grid, full_grid)
        block = _block_ids(dims, index, grid)
        count, ahead = slot_count(spec), prefetch(spec)
        single = all(grid[g] <= r for g, r in dims)
        # The prologue primes the first ``ahead`` positions, one copy per
        # block, or the one block of a single-block operand.
        moved = (
            _moved_bytes(spec, index, full_grid) if is_padded(spec) else None
        )
        # A held input (``held_blocks``) loads a block on its first step in
        # its sweep, into the slot its grid index names.
        held = held_blocks(spec, full_grid, count)
        if held is not None:
            first, slot = held.loads_at(index.T), held.slot(index.T)
        # An input read on some steps alone (``InputSpec.guards``) loads
        # and reads its blocks on those alone (``_BufferedRef``), unless
        # the sweep reads one block.
        on = (
            np.ones(steps, dtype=bool)
            if single
            else _guards_hold_at(spec.guards, grid, index, full_grid)
        )
        copies = 0
        for position in range(min(ahead, steps) or single):
            if held is not None:
                loads, at = first[position], int(slot[position])
            else:
                loads = position == 0 or block[position] != block[position - 1]
                loads = loads and on[position]
                at = copies % count
            if loads:
                event = ("load", spec.name, spec.name, at)
                if moved is not None:
                    event += (int(moved[position]),)
                prologue.append(event)
                copies += 1
        if held is not None:
            fetched = np.minimum(flat + ahead, steps - 1)
            read = slot
            load = (flat + ahead < steps) & first[fetched]
            load_slot = slot[fetched]
        elif _advances_every_step(dims, grid) and not spec.guards:
            read = flat % count
            load = flat + ahead < steps
            load_slot = (flat + ahead) % count
        else:
            read = _before(_finishes(block) & on) % count
            if ahead == 0 and single:
                load = np.zeros(steps, dtype=bool)
            elif ahead == 0:
                load = _changes(block) & on
            else:
                fetched = np.minimum(flat + ahead, steps - 1)
                load = (
                    (flat + ahead < steps)
                    & _changes(block)[fetched]
                    & on[fetched]
                )
            load_slot = (copies + _before(load)) % count
        columns[("read", spec.name)] = read
        columns[("load", spec.name)] = np.where(load, load_slot, -1)
        if moved is not None:
            fetched = np.minimum(flat + ahead, steps - 1)
            columns[("load_bytes", spec.name)] = np.where(
                load, moved[fetched], -1
            )
    entries = {}
    for spec in outputs:
        dims = _tiled_dims(spec, grid, full_grid)
        block = _block_ids(dims, index, grid)
        # An output stored from another output's tile moves through that
        # one's slots with it (``shared_output``), one stored from a
        # scratch tile the sweep moves through that tile's
        # (``_store_sources``).
        shared = shared_output(spec)
        source, source_slot = store_source[spec.name]
        count = slots.get(source, 1)
        # The store reads the slot its tile was written in, but a scratch
        # tile of one slot whole and one the sweep keeps still at its slot.
        follows = (
            spec.stored_from is None
            or shared is not None
            or (count > 1 and source_slot is None)
        )
        # A tile with guards is complete only on a step its writer runs
        # on (``OutputSpec.guards``).
        written = _guards_hold_at(spec.guards, grid, index, full_grid)
        finishes = _finishes(block) & written
        advances = _advances_every_step(dims, grid) and not spec.guards
        # The store cursor at the step's start: one per step when the
        # output advances every step, else one per finished tile.
        entry = flat if advances else _before(finishes)
        entries[spec.name] = (entry, advances, finishes)
        if spec.stored_from is None:
            columns[("write", spec.name)] = entry % count
        # A tile an outer loop revisits is stored on its last visit only.
        last_visit = _guards_hold_at(
            revisit_guards(spec, full_grid), grid, index, full_grid
        )
        # A lagged store takes the tile the step before finished.
        if lag:
            stored = (flat >= 1) & (
                advances | (_changes(block) & _after(written))
            )
            stored &= _after(last_visit)
        else:
            stored = (advances | finishes) & last_visit
        slot = (
            (entry - lag) % count
            if follows
            else _source_column(source_slot, steps)
        )
        columns[("store", spec.name)] = np.where(stored, slot, -2)
    # Each scratch tile's slot as ``PipelinedKernel._scratch_slot`` picks
    # it, a sparse GEMM's staging tile's as its gather does.
    stored_by = {}
    for spec in outputs:
        if spec.stored_from is not None and shared_output(spec) is None:
            stored_by.setdefault(store_source[spec.name][0], spec.name)
    for spec in scratch:
        count = slot_count(spec)
        moves = scratch_slot_moves(spec, grid, lag)
        if gather is not None and spec.name in STAGING_TILES:
            _, slot = gather_step(
                index.T, grid, gather.grid_m, gather.grid_k, count
            )
            slot = np.broadcast_to(slot, steps)
        elif count == 1 or (spec.index_map is not None and not moves):
            slot = np.zeros(steps, dtype=int)
        elif not moves:
            # Every slot.
            slot = np.full(steps, -1)
        elif spec.name in stored_by:
            slot = entries[stored_by[spec.name]][0] % count
        elif spec.index_map is None:
            slot = entries[outputs[0].name][0] % count
        else:
            period = scratch_steps_per_block(spec, grid)
            slot = (flat // period) % count
        columns[("scratch", spec.name)] = slot
    for position, kernel_pass in enumerate(passes):
        columns[("runs", position)] = _guards_hold_at(
            kernel_pass.guards, grid, index, full_grid
        )
        for spec, _ in kernel_pass.loads:
            columns[("loads", position, spec.name)] = _guards_hold_at(
                window_load_guards(kernel_pass, spec), grid, index, full_grid
            )
    if gather is not None:
        gathers, _ = gather_step(index.T, grid, gather.grid_m, gather.grid_k, 1)
        columns[("gathers",)] = np.broadcast_to(gathers, steps)
    names = list(columns)
    values = [np.asarray(columns[name], dtype=np.int64) for name in names]
    first_steps, row_of_step = _distinct_rows(values, steps)
    # Rows in the order of their first step, so the kinds number the
    # distinct events in that order; rows whose facts differ only where no
    # event looks (a slot nothing reads) share a kind.
    distinct, kind_of_events = [], {}
    kind_of_row = np.empty(len(first_steps), dtype=np.int64)
    for row in np.argsort(first_steps):
        step = first_steps[row]
        events = _step_events(
            {name: int(column[step]) for name, column in zip(names, values)},
            passes,
            accesses,
            inputs,
            outputs,
            scratch,
            store_source,
            gather,
            store,
        )
        kind = kind_of_events.setdefault(events, len(distinct))
        if kind == len(distinct):
            distinct.append(events)
        kind_of_row[row] = kind
    kinds = kind_of_row[row_of_step]

    epilogue = []
    if lag and steps >= 1:
        for spec in outputs:
            buffer, source = store_source[spec.name]
            count = slots.get(buffer, 1)
            if (
                spec.stored_from is None
                or shared_output(spec) is not None
                or (count > 1 and source is None)
            ):
                entry, advances, finishes = entries[spec.name]
                stored = int(entry[-1]) + (1 if advances else int(finishes[-1]))
                slot = (stored - 1) % count
            else:
                slot = source
            epilogue.append(("store", spec.name, buffer, slot))
    if store is not None:
        epilogue.append(("store", BLOCK_TABLE, BLOCK_TABLE, 0))
    return tuple(prologue), tuple(distinct), kinds, tuple(epilogue)


def _distinct_rows(columns, steps):
    """Which steps share a row of the step table ``columns`` (one int64
    array per fact, ``steps`` long)?

    Each row is packed into one integer, mixed radix: each column shifted
    to start at 0 and scaled by the product of the earlier columns' value
    ranges, so equal rows and only they share a key.  A table whose ranges
    multiply past ``MAX_STEP_KEY`` is compared row by row instead.

    Returns:
        ``(first_steps, row_of_step)``: the first step of each distinct
        row, and per step the index of its row in ``first_steps``.
    """
    keys = np.zeros(steps, dtype=np.int64)
    radix = 1
    for column in columns:
        low = int(column.min())
        extent = int(column.max()) - low + 1
        if radix * extent > MAX_STEP_KEY:
            table = np.stack(columns, axis=1)
            _, first_steps, row_of_step = np.unique(
                table, axis=0, return_index=True, return_inverse=True
            )
            return first_steps, np.ravel(row_of_step)
        keys += (column - low) * radix
        radix *= extent
    _, first_steps, row_of_step = np.unique(
        keys, return_index=True, return_inverse=True
    )
    return first_steps, row_of_step


def _store_sources(outputs, grid, slots, lag):
    """Each output's stored buffer and slot: its own tile (slot ``None``:
    the step's), another output's tile it is stored from with it
    (``shared_output``, slot ``None``: that output's of the step), or the
    scratch tile it is stored from: slot ``None`` for one of one slot,
    read whole, or of several the sweep moves with the output's tiles,
    read at the step's, else slot 0 (``PipelinedKernel._source_tile``).

    Raises:
        CannotFuse: An output is stored from a scratch tile of several
            slots that the kernel is handed whole, which the builder does
            not build.
    """
    found = {}
    for spec in outputs:
        if spec.stored_from is None:
            found[spec.name] = (spec.name, None)
            continue
        if shared_output(spec) is not None:
            # The other output's slot of the step.
            found[spec.name] = (shared_output(spec).name, None)
            continue
        holder = spec.stored_from.spec
        count = slots.get(holder.name, 1)
        moves = scratch_slot_moves(holder, grid, lag)
        if count > 1 and holder.index_map is None and not moves:
            raise CannotFuse(
                f"{spec.name} is stored from {holder.name}, whose slots the "
                "kernel picks from",
                not_built=True,
            )
        found[spec.name] = (
            holder.name,
            0 if count > 1 and not moves else None,
        )
    return found


def _source_column(slot, steps):
    """A store's fixed source slot as a step column, ``None`` as -1."""
    return np.full(steps, -1 if slot is None else slot)


def _block_ids(dims, index, grid):
    """Per step, one integer naming the block of a spec with tiled
    ``dims`` (``_tiled_dims``) at the steps' grid ``index``."""
    block = np.zeros(len(index), dtype=np.int64)
    for g, r in dims:
        block = block * (grid[g] // r + 1) + index[:, g] // r
    return block


def _moved_bytes(spec, index, grid):
    """Per step, the bytes a DMA of padded load ``spec`` moves of the
    block at the steps' grid ``index`` over the kernel's ``grid``
    (``pricing.transfer_bytes``).  The grid dims the moved part varies
    along are kept whole in the step table (``_grid_stretches``), so
    ``index`` locates every clipped block."""
    sweep = padded_sweep(spec, grid)
    if sweep is not None:
        return sweep.moved_bytes(index)
    blocks, step_of = np.unique(
        padded_block_index(spec, index, grid), axis=0, return_inverse=True
    )
    found = np.array(
        [transfer_bytes(spec, tuple(map(int, b))) for b in blocks],
        dtype=np.int64,
    )
    return found[np.ravel(step_of)]


def _clipped_grid_dims(spec, grid):
    """The grid dims along which the part of padded load ``spec``'s
    blocks inside its source changes (``padded_load_block``), over the
    blocks ``grid`` loads (``pricing.padded_blocks``)."""
    sweep = padded_sweep(spec, grid)
    if sweep is not None:
        return {dim for dim, _ in sweep.varying}
    landed = landed_spec(spec)
    strides = landed.strides or landed.tile_sizes
    blocks = padded_blocks(spec, grid)
    found = set()
    for d, entry in enumerate(landed.index_map):
        if entry is None:
            continue
        moved = {
            padded_load_block(
                [block[d] * strides[d]],
                [landed.tile_sizes[d]],
                [landed.pad[d]],
                [landed.bounds[d]],
            )[1][0]
            for block in blocks
        }
        if len(moved) > 1:
            found.update(g for g, _ in entry_steps(entry, 1, grid))
    return found


def _changes(block):
    """Per step, whether its block differs from the step before's; the
    first step's does."""
    changed = np.ones(len(block), dtype=bool)
    changed[1:] = block[1:] != block[:-1]
    return changed


def _after(flags):
    """Per step, whether ``flags`` holds on the step before; not on the
    first step."""
    held = np.zeros(len(flags), dtype=bool)
    held[1:] = flags[:-1]
    return held


def _finishes(block):
    """Per step, whether its block is done after it: the next step's
    differs, or it is the last step."""
    done = np.ones(len(block), dtype=bool)
    done[:-1] = block[:-1] != block[1:]
    return done


def _before(flags):
    """Per step, how many earlier steps ``flags`` holds on."""
    counts = np.zeros(len(flags), dtype=np.int64)
    counts[1:] = np.cumsum(flags[:-1])
    return counts


def _guards_hold_at(guards, grid, index, full_grid):
    """Per step, whether every guard of a pass holds at its grid index
    (``pipeline._guard_holds``), the steps those of ``grid``, which spans
    the kernel's ``full_grid``: a guard on the last index of its dims
    tests the last index of ``grid``'s."""
    holds = np.ones(len(index), dtype=bool)
    for dim, value, cond_fn in guards:
        dims = dim if isinstance(dim, tuple) else (dim,)
        position, extent = np.zeros(len(index), dtype=np.int64), 1
        for each in dims:
            position = position * grid[each] + index[:, each]
            extent *= grid[each]
        if value == math.prod(full_grid[each] for each in dims) - 1:
            value = extent - 1
        if extent == 1:
            position = np.zeros(len(index), dtype=np.int64)
        holds &= np.asarray(cond_fn(position, value), dtype=bool)
    return holds


def _step_events(
    row, passes, accesses, inputs, outputs, scratch, sources, gather, store
):
    """The events of a step whose facts are ``row``: each input's load
    and each running pass's window loads, a sparse GEMM's gather, each
    running pass's dispatch or host waits, each output's store, in program
    order.

    Args:
        row: ``{(kind, name): value}``: per input its read slot and load
            slot (-1: no load), per output its write slot and store slot
            (-2: no store; -1: every slot), per scratch tile its slot (-1:
            every slot), per pass whether it runs, and with a ``gather``
            whether the step gathers.
        passes: The kernel's ``Pass`` tuple.
        accesses: Each pass's ``PassAccesses``, ``None`` for a pass the
            CPU runs.
        inputs: The loaded buffers, in load order.
        outputs: The outputs, in store order.
        scratch: The scratch tiles.
        sources: ``_store_sources`` of the outputs.
        gather: The ``CsrGather`` of a sparse GEMM, ``None`` for any other
            kernel.
        store: ``program_timer``'s.
    """
    slot_of = {spec.name: row[("read", spec.name)] for spec in inputs}
    for spec in outputs:
        if spec.stored_from is None:
            slot_of[spec.name] = row[("write", spec.name)]
    for spec in scratch:
        slot = row[("scratch", spec.name)]
        slot_of[spec.name] = None if slot < 0 else slot
    # Each window load of a step it runs on (``window_load_guards``), at
    # its place among the tile loads.
    window_events = {}
    places = window_load_positions(passes, [spec.name for spec in inputs])
    for index, place in places.items():
        window_events.setdefault(place, []).extend(
            ("load", spec.name, window.spec.name, slot_of[window.spec.name])
            for spec, window in passes[index].loads
            if row[("loads", index, spec.name)]
        )
    events = []
    for place, spec in enumerate(inputs):
        events += window_events.get(place, [])
        slot = row[("load", spec.name)]
        if slot < 0:
            continue
        event = ("load", spec.name, spec.name, slot)
        if is_padded(spec):
            event += (row[("load_bytes", spec.name)],)
        events.append(event)
    events += window_events.get(len(inputs), [])

    def buffer_slot(entry):
        spec, _ = window_of(entry)
        return spec.name, slot_of[spec.name]

    if gather is not None and row[("gathers",)]:
        # The CPU reads each block's position and bounds before its copies.
        addressing = tuple(
            (name, slot_of[name]) for name in (gather.pointers, BLOCK_TABLE)
        )
        events.append(("host", addressing, (), 0))
        for _ in range(gather.blocks):
            for name in STAGING_TILES:
                events.append(("load", name, name, slot_of[name]))
    for position, kernel_pass in enumerate(passes):
        if not row[("runs", position)]:
            continue
        access = accesses[position]
        if access is None:
            # The CPU runs it: it reads each operand's tile and writes its
            # result back, waiting for their producers first.
            events.append(
                (
                    "host",
                    tuple(
                        buffer_slot(entry)
                        for entry in kernel_pass.in_specs
                        if not isinstance(entry, int)
                    ),
                    tuple(
                        buffer_slot(entry) for entry in kernel_pass.out_specs
                    ),
                    host_pass_cycles(kernel_pass),
                )
            )
            continue
        reads = {MATRIX: [], VECTOR: []}
        for unit, wanted in (
            (MATRIX, access.matrix_reads),
            (VECTOR, access.vector_reads),
        ):
            for wanted_position in wanted:
                entry = kernel_pass.in_specs[wanted_position]
                if isinstance(entry, int):
                    continue
                found = buffer_slot(entry)
                if found not in reads[unit]:
                    reads[unit].append(found)
        writes = [buffer_slot(entry) for entry in kernel_pass.out_specs]
        for _, spec in kernel_pass.scratch:
            if gather is not None and spec.name == BLOCK_TABLE:
                # The gather reads the table; no op of the pass is handed it.
                continue
            found = (spec.name, slot_of[spec.name])
            if found not in reads[access.writer]:
                reads[access.writer].append(found)
            if found not in writes:
                writes.append(found)
        events.append(
            (
                "dispatch",
                position,
                access.writer,
                tuple(
                    (unit, tuple(reads[unit]))
                    for unit in UNITS
                    if reads[unit] or unit == access.writer
                ),
                tuple(writes),
            )
        )
    if store is not None:
        for name in STORED_TILES:
            events.append(("store", name, name, slot_of[name]))
        # The CPU writes the table entry and advances the stream position.
        events.append(("host", (), (), 2 * CPU_CYCLES_PER_ARITHMETIC_ELEMENT))
    for spec in outputs:
        slot = row[("store", spec.name)]
        if slot == -2:
            continue
        buffer, _ = sources[spec.name]
        events.append(
            ("store", spec.name, buffer, None if slot == -1 else slot)
        )
    return tuple(events)


def _streams(groups):
    """Each buffer's DMA streams, ``("load", buffer)`` / ``("store",
    buffer)``, and the buffers anything writes, over the events of
    ``groups``."""
    streams, written = {}, set()
    for events in groups:
        for event in events:
            if event[0] == "load":
                streams.setdefault(event[2], set()).add(("load", event[2]))
                written.add(event[2])
            elif event[0] == "store":
                streams.setdefault(event[2], set()).add(("store", event[2]))
            elif event[0] == "dispatch":
                written.update(buffer for buffer, _ in event[4])
    return streams, written


def _accesses(event):
    """``(agent, post, reads, writes)`` of each access ``event`` makes:
    a copy's on its stream, a dispatch's one per unit pass, each posting on
    the writer's counter (``sync._dispatch``, ``sync._copy``), a host
    pass's on the CPU, posting nothing (``sync._walk_cpu``)."""
    if event[0] == "load":
        agent = ("load", event[2])
        return [(agent, agent, [], [(event[2], event[3])])]
    if event[0] == "store":
        agent = ("store", event[2])
        return [(agent, agent, [(event[2], event[3])], [])]
    if event[0] == "host":
        return [("cpu", None, list(event[1]), list(event[2]))]
    _, _, writer, unit_reads, unit_writes = event
    return [
        (unit, writer, list(reads), list(unit_writes) if unit == writer else [])
        for unit, reads in unit_reads
    ]


class ProgramTimer:
    """Times one kernel program under any terms of its passes: the sync
    state its accesses wait on and set is resolved once, so each pricing
    builds only the step matrices.

    Attributes:
        program: ``kernel_program``'s ``(prologue, (distinct, tree),
            epilogue)``.
        loads: Cycles of one DMA of each load, by the name its events
            give (``kernel_program``); for a padded load, whose DMAs move
            the bytes each event names, the cycles as a function of them.
        stores: Cycles of one DMA out of each output, by name.
        names: The state's entries: the clocks, the params paths, then
            the sync keys ``(kind, accessor, buffer, slot, counter)`` some
            access sets and a later one waits on, one per group of keys
            the same accesses always set together.
        queue_rows: Each params path's first row in ``names``.
        plans: Per event, ``(agent, wait indices, record indices)`` of
            each access, the indices into ``names``.
        sync_commands: Per dispatch event, the waits and the post the CPU
            writes for it.
        dispatch_slots: Per dispatch event, the ``(buffer, slot)`` pairs it
            accesses, in event order, each once.
    """

    def __init__(self, program, slots, loads, stores):
        self.program = program
        self.loads, self.stores = loads, stores
        prologue, (distinct, _), epilogue = program
        # Each distinct step once, the prologue and the epilogue.
        groups = (prologue, *distinct, epilogue)
        streams, written = _streams(groups)
        events = {event for group in groups for event in group}
        keyed = {}
        for event in events:
            keyed[event] = [
                (
                    agent,
                    _producer_keys(
                        agent, reads, writes, slots, streams, written
                    ),
                    (
                        _record_keys(agent, post, reads, writes, slots)
                        if post is not None
                        else []
                    ),
                )
                for agent, post, reads, writes in _accesses(event)
            ]
        waited = {
            k for plan in keyed.values() for _, keys, _ in plan for k in keys
        }
        # Keys every access sets together, at one cycle, hold one value:
        # each is carried as one row of the state.
        setters = {}
        for event, plan in keyed.items():
            for position, (_, _, keys) in enumerate(plan):
                for k in keys:
                    setters.setdefault(k, set()).add((event, position))
        carried = {}
        for k in sorted(waited & set(setters), key=str):
            carried.setdefault(frozenset(setters[k]), []).append(k)
        names = list(CLOCKS)
        # Each params path's first row in the state, oldest entry first.
        self.queue_rows = {}
        for lane in QUEUED_LANES:
            self.queue_rows[lane] = len(names)
            names += [("queue", lane, i) for i in range(held_passes(lane))]
        index = {}
        for keys in carried.values():
            for k in keys:
                index[k] = len(names)
            names.append(keys[0])
        self.names = names
        self.plans = {
            event: [
                (
                    agent,
                    sorted({index[k] for k in waits if k in index}),
                    sorted({index[k] for k in records if k in index}),
                )
                for agent, waits, records in plan
            ]
            for event, plan in keyed.items()
        }
        # Each dispatch's sync commands: its post, and a wait per sync key
        # each of its unit passes waits on that some access sets (the sync
        # pass saves each key's count apart, so keys set together still
        # take a wait each).
        self.sync_commands = {
            event: 1
            + sum(len({k for k in waits if k in index}) for _, waits, _ in plan)
            for event, plan in keyed.items()
            if event[0] == "dispatch"
        }
        self.dispatch_slots = {}
        for event in events:
            if event[0] != "dispatch":
                continue
            _, _, _, unit_reads, writes = event
            accessed = [pair for _, reads in unit_reads for pair in reads]
            accessed += writes
            self.dispatch_slots[event] = tuple(dict.fromkeys(accessed))

    def step(self, events, passes, windows=None):
        """The max-plus matrix of ``events`` under ``passes``, the
        ``PassTerms`` of each pass by index: entry ``[i, j]`` the latency
        from state entry ``j`` before them to entry ``i`` after.

        Args:
            events: The step's events.
            passes: The ``PassTerms`` of each pass, by index.
            windows: A list each dispatch's compute windows are appended
                to, ``((pass index, riding, slots), start, end)``, each a
                row of latencies from the state before the events: its
                matrix-class or vector-only pass's, then its riding half's
                (``riding`` true) from its first row to its done; ``slots``
                its ``dispatch_slots``.  ``None`` records none.
        """
        size = len(self.names)
        rows = self.step_rows(
            events,
            passes,
            windows,
            list(_unchanged(size)),
            np.full(size, NO_PATH),
        )
        return np.concatenate(rows).reshape(size, size)

    def step_rows(self, events, passes, windows, rows, empty):
        """Run the hardware rules on matrix rows or on their symbolic indices.

        ``schedule`` records the same additions, maxima and dispatch windows
        once per program. ``step`` evaluates them directly on NumPy rows.
        """
        state = dict(zip(CLOCKS, rows))
        queues = {
            lane: rows[first : first + held_passes(lane)]
            for lane, first in self.queue_rows.items()
        }

        def wait(indices):
            found = empty
            for i in indices:
                found = np.maximum(found, rows[i])
            return found

        def record(indices, time):
            for i in indices:
                rows[i] = time

        def finish(time):
            state["end"] = np.maximum(state["end"], time)

        for event in events:
            plan = self.plans[event]
            if event[0] == "host":
                # The CPU waits, then computes the pass's scalar ops.
                waited = np.maximum(state["cpu"], wait(plan[0][1]))
                state["cpu"] = waited + event[3]
                continue
            if event[0] in ("load", "store"):
                _, waits, records = plan[0]
                if event[0] == "store":
                    cycles = self.stores[event[1]]
                elif len(event) > 4:
                    # A padded load's DMA moves the bytes its event names.
                    cycles = self.loads[event[1]](event[4])
                else:
                    cycles = self.loads[event[1]]
                # The CPU waits for the copy's producers, then issues it on
                # the DMA engine, in order.
                state["cpu"] = np.maximum(state["cpu"], wait(waits))
                start = np.maximum(state["cpu"], state["dram"])
                state["dram"] = start + cycles
                finish(state["dram"])
                record(records, state["dram"])
                continue
            pass_terms = passes[event[1]]
            # The CPU writes the dispatch's waits and post, then each
            # matrix-class record and the vector records (``_configure``);
            # each pass starts once its own record is in.
            state["cpu"] = (
                state["cpu"]
                + self.sync_commands[event] * CPU_SYNC_COMMAND_CYCLES
            )
            if pass_terms.engine:
                _write_record(state, queues, pass_terms.engine)
            if pass_terms.spmm:
                _write_record(state, queues, "spmm")
            floors = {MATRIX: state["cpu"], VECTOR: state["cpu"]}
            vector_passes = (
                pass_terms.vector
                if pass_terms.engine
                else len(pass_terms.internal_starts)
            )
            if vector_passes:
                _write_record(state, queues, "vector")
                floors[VECTOR] = state["cpu"]
                state["cpu"] = state["cpu"] + (vector_passes - 1) * (
                    2 * CPU_SYNC_COMMAND_CYCLES + CPU_VECTOR_PASS_CYCLES
                )
            for agent, waits, _ in plan:
                floors[agent] = np.maximum(floors[agent], wait(waits))
            handshakes, post_time, found = self._compute(
                pass_terms, floors, state, finish
            )
            if windows is not None:
                slots = self.dispatch_slots[event]
                windows += [
                    ((event[1], riding, slots), start, end)
                    for riding, start, end in found
                ]
            for lane, taken in handshakes.items():
                queues[lane] = (queues[lane] + taken)[-held_passes(lane) :]
            own = handshakes.get("vector", [])
            held = held_passes("vector")
            if not pass_terms.engine and len(own) > held:
                # The rest of an op's last internal pass's record goes in
                # only once the pass the path holds before it starts
                # (``_write_own_passes``).
                state["cpu"] = np.maximum(
                    state["cpu"],
                    own[-held - 1] + record_write_cycles("vector")[1],
                )
            for _, _, records in plan:
                record(records, post_time)
        for lane, first in self.queue_rows.items():
            rows[first : first + held_passes(lane)] = queues[lane]
        rows[: len(CLOCKS)] = [state[name] for name in CLOCKS]
        return rows

    @staticmethod
    def _compute(terms, floors, state, finish):
        """Stamp one dispatch's passes (``ResourceState.compute``): its
        handshakes per lane, the cycle it posts and its compute windows,
        ``(riding, start, end)``: the matrix-class unit's or, alone, the
        vector unit's, then a riding half's from its first row to its
        done."""
        if not terms.engine:
            ready = floors[VECTOR]
            start = np.maximum(ready + terms.fill, state["vector_free"])
            end = start + terms.span
            state["vector_free"] = end + terms.tail
            finish(end + terms.tail)
            starts = [start + offset for offset in terms.handshake_cycles]
            return {"vector": starts}, end + terms.tail, [(False, start, end)]
        engine = terms.engine
        ready = floors[MATRIX]
        start = np.maximum(ready + terms.fill, state[f"{engine}_free"])
        end = start + terms.span
        handshakes = {engine: [np.maximum(ready, state[f"{engine}_start"])]}
        state[f"{engine}_start"] = start
        post_time = end + terms.tail
        riding = []
        if terms.vector:
            riding_start = np.maximum(floors[VECTOR], state["vector_free"])
            # Past its lead the matrix pass holds until the half starts
            # (``_held_end``).
            end = np.maximum(
                end, riding_start + terms.span + terms.riding_offset
            )
            first_row = np.maximum(
                riding_start, start + terms.skew + terms.first_row
            )
            post_time = np.maximum(first_row + terms.riding, end + terms.tail)
            state["vector_free"] = post_time
            handshakes["vector"] = [riding_start]
            finish(end + terms.tail)
            riding = [(True, first_row, post_time)]
        state[f"{engine}_free"] = end
        finish(post_time)
        return handshakes, post_time, [(False, start, end), *riding]

    def latency(self, passes, windows=None):
        """Cycles the program takes under ``passes``, the ``PassTerms`` of
        each pass by index, from an idle machine to its last event's done.

        The state, a vector from an idle machine -- every clock and queue
        at 0, no access pending -- is carried through the prologue, the
        step tree (``_tree_applied``) and the epilogue.

        Args:
            passes: The ``PassTerms`` of each pass, by index.
            windows: A list the compute windows of each dispatch of a step
                the state is carried through (not stepped over) are
                appended to, ``(key, start cycle, end cycle)`` (``step``'s);
                ``None`` records none.
        """
        prologue, (distinct, tree), epilogue = self.program
        recording = windows is not None
        clocks = len(CLOCKS) + sum(map(held_passes, QUEUED_LANES))
        state = np.full(len(self.names), NO_PATH)
        state[:clocks] = 0.0

        def timed(events):
            # The step of ``events`` and its dispatches' windows.
            found = [] if recording else None
            return _Step.of(self.step(events, passes, found), found)

        def seen(step, state):
            # The concrete windows of a step's dispatches from ``state``.
            if not step.dispatches:
                return
            cycles = np.maximum.reduce(step.window_rows + state, axis=1)
            starts_and_ends = iter(cycles.tolist())
            windows.extend(
                zip(step.dispatches, starts_and_ends, starts_and_ends)
            )

        def ramp(events, state):
            # The state after the prologue or the epilogue from ``state``.
            step = timed(events)
            if recording:
                seen(step, state)
            return _applied(step, state)

        steps = [timed(events) for events in distinct]

        def leaf(index, state):
            seen(steps[index], state)

        state = ramp(prologue, state)
        state = _tree_applied(
            tree, steps, state, {}, {}, leaf if recording else None
        )
        state = ramp(epilogue, state)
        return float(state[self.names.index("end")])


def _write_record(state, queues, lane):
    """Move the CPU's clock in ``state`` past its write of one pass's record
    to ``lane`` (``ResourceState._write_record``): the free part, then,
    once the oldest pass ``lane``'s params path holds has left
    (``queues``), the rest.  The SpMM unit's path is not carried."""
    free, rest = record_write_cycles(lane)
    state["cpu"] = state["cpu"] + free
    if lane in queues:
        state["cpu"] = np.maximum(state["cpu"], queues[lane][0])
    state["cpu"] = state["cpu"] + rest


@functools.lru_cache(maxsize=None)
def _unchanged(size):
    """The max-plus matrix of a step that leaves a state of ``size``
    entries as it is, read-only: every step's rows start as its rows."""
    matrix = np.full((size, size), NO_PATH)
    np.fill_diagonal(matrix, 0.0)
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True)
class _Step:
    """One step's max-plus matrix as the walk applies it.

    A step leaves most of the state as it is: only the rows of the entries
    it sets are kept apart from the matrix, and applied.

    Attributes:
        matrix: The step's matrix (``ProgramTimer.step``).
        rows: The indices of the state entries the step sets.
        changed: Their rows of ``matrix``.
        dispatches: The key of each compute window recorded
            (``ProgramTimer.step``), in program order; empty when none was.
        window_rows: Per recorded window, its start then its end, each a
            row of latencies from the state before the step; ``None``
            without one.
    """

    matrix: np.ndarray
    rows: np.ndarray
    changed: np.ndarray
    dispatches: tuple = ()
    window_rows: object = None

    @classmethod
    def of(cls, matrix, found=None):
        """The ``_Step`` of ``matrix``; ``found`` the windows
        ``ProgramTimer.step`` recorded, ``None`` or empty for none."""
        unchanged = _unchanged(len(matrix))
        rows = np.flatnonzero((matrix != unchanged).any(axis=1))
        if not found:
            return cls(matrix, rows, matrix[rows])
        return cls(
            matrix,
            rows,
            matrix[rows],
            tuple(key for key, _, _ in found),
            np.stack([row for _, start, end in found for row in (start, end)]),
        )


def _applied(step, state):
    """The state after ``step`` (a ``_Step``) from ``state``."""
    # The ufunc's own reduce: ``np.max``'s Python wrapper is a large share
    # of a reduction over a matrix this small, and the timer runs many.
    after = state.copy()
    after[step.rows] = np.maximum.reduce(step.changed + state, axis=1)
    return after


def _slot_range(buffer, slot, slots):
    """The slots an access of ``buffer``'s ``slot`` covers."""
    count = slots.get(buffer, 1)
    if count <= 1:
        return [0]
    return list(range(count)) if slot is None else [slot]


def _producer_keys(agent, reads, writes, slots, streams, written):
    """The sync state keys an access by ``agent`` waits on
    (``sync._producers``): the last writer of what it reads, the last
    toucher of what it writes, on every other stream of the buffer and on
    both units, each posting on either unit's counter."""
    lookups = [
        (WRITE, access)
        for access in reads
        if access not in writes and access[0] in written
    ]
    lookups += [(TOUCH, access) for access in writes]
    keys = []
    for kind, (buffer, slot) in lookups:
        for j in _slot_range(buffer, slot, slots):
            for stream in sorted(streams.get(buffer, ())):
                if stream != agent:
                    keys.append((kind, stream, buffer, j, stream))
            for unit in UNITS:
                for post in UNITS:
                    keys.append((kind, unit, buffer, j, post))
    return keys


def _record_keys(agent, post, reads, writes, slots):
    """The sync state keys an access by ``agent`` posting on ``post`` sets
    (``sync._post``)."""
    keys = []
    for kind, accesses in ((TOUCH, reads + writes), (WRITE, writes)):
        for buffer, slot in accesses:
            for j in _slot_range(buffer, slot, slots):
                keys.append((kind, agent, buffer, j, post))
    return keys


def max_plus_product(later, earlier):
    """The matrix of ``earlier``'s events followed by ``later``'s."""
    return np.maximum.reduce(later[:, :, None] + earlier[None, :, :], axis=1)


def max_plus_power(matrix, count):
    """The matrix of ``count`` runs of ``matrix``, by repeated squaring."""
    result = None
    while count:
        if count & 1:
            result = (
                matrix if result is None else max_plus_product(matrix, result)
            )
        count >>= 1
        if count:
            matrix = max_plus_product(matrix, matrix)
    return result


def _runs(sequence):
    """``sequence`` run-length encoded: ``[[item, count], ...]``."""
    runs = []
    for item in sequence:
        if runs and runs[-1][0] == item:
            runs[-1][1] += 1
        else:
            runs.append([item, 1])
    return runs


def _smallest_period(sequence):
    """The smallest ``p`` with ``sequence[i] == sequence[i + p]`` for every
    ``i`` (the prefix function's)."""
    failure = [0] * len(sequence)
    k = 0
    for i in range(1, len(sequence)):
        while k and sequence[i] != sequence[k]:
            k = failure[k - 1]
        if sequence[i] == sequence[k]:
            k += 1
        failure[i] = k
    return len(sequence) - (failure[-1] if sequence else 0)


def _step_tree(kinds, grid, stretches):
    """``kinds`` (an int64 array, one kind per step of the step table) as
    the loops of the grid nest it: a tuple of ``(subtree, count)`` runs, a
    step a leaf kind.

    The outermost dim cuts the steps into one subtree per index, equal
    subtrees built once, and its ``Stretch`` (``None``: none) stretches
    them to the dim's own indices; the subtrees between its first and last
    index are cut at the smallest period they repeat with (a slot
    alternating every index), the period one subtree of its own run
    ``count`` times.

    Args:
        kinds: The step table's kinds, row-major.
        grid: The step table's extent of each stepped dim.
        stretches: Each stepped dim's ``Stretch`` or ``None``.
    """
    if not grid:
        return int(kinds[0])
    # Each index's subtree by number, equal children numbered once (their
    # bytes name their kinds), so runs and periods compare numbers.
    subtrees, number_of, numbers = [], {}, []
    for child in kinds.reshape(grid[0], -1):
        key = child.tobytes()
        if key not in number_of:
            number_of[key] = len(subtrees)
            subtrees.append(_step_tree(child, grid[1:], stretches[1:]))
        numbers.append(number_of[key])
    if stretches[0] is not None:
        numbers = stretches[0].stretched(numbers)

    def runs(items):
        return [(subtrees[item], count) for item, count in _runs(items)]

    found = runs(numbers)
    inner = numbers[1:-1]
    if len(found) <= SHORT_RUNS:
        return tuple(found)
    period = _smallest_period(inner)
    repeats = len(inner) // period
    if repeats < 2:
        return tuple(found)
    rest = inner[repeats * period :]
    return tuple(
        [(subtrees[numbers[0]], 1), (tuple(runs(inner[:period])), repeats)]
        + runs(rest)
        + [(subtrees[numbers[-1]], 1)]
    )


def _tree_applied(tree, steps, state, built, run_matrices, seen=None):
    """The state after the steps of step tree ``tree`` (``_step_tree``)
    from ``state``, each leaf a step of ``steps``.

    Args:
        tree: The step tree, or a leaf.
        steps: Each distinct step's ``_Step``.
        state: The state before the steps.
        built: Each distinct subtree's matrix built so far
            (``_tree_matrix``).
        run_matrices: The matrix of each run, ``(subtree, count)``, taken
            whole so far (``_run_applied``).
        seen: Called with each leaf step carried on the state and the
            state before it; ``None`` calls nothing.
    """
    if isinstance(tree, int):
        if seen:
            seen(tree, state)
        return _applied(steps[tree], state)
    for subtree, count in tree:
        state = _run_applied(
            subtree, count, steps, state, built, run_matrices, seen
        )
    return state


def _run_applied(subtree, count, steps, state, built, run_matrices, seen=None):
    """The state after ``count`` repeats of ``subtree`` from ``state``.

    A single repeat, or a few of one step, is carried on the state.  Any
    other run is carried one repeat at a time until it is steady
    (``_steady_advance``), and the rest of its repeats are stepped over;
    one not steady within ``STEADY_PROBE`` repeats takes the matrix of the
    whole run, by repeated squaring of the subtree's, which
    ``run_matrices`` keeps for the run's other places.  The arguments are
    ``_tree_applied``'s.
    """
    run = subtree, count
    if run in run_matrices:
        return _applied(run_matrices[run], state)
    if count == 1 or (
        isinstance(subtree, int) and count <= CARRIED_STEP_REPEATS
    ):
        for _ in range(count):
            state = _tree_applied(
                subtree, steps, state, built, run_matrices, seen
            )
        return state
    before = state
    for done in range(1, min(count, STEADY_PROBE) + 1):
        after = _tree_applied(subtree, steps, before, built, run_matrices, seen)
        if done == count:
            return after
        steady = _steady_advance(
            subtree, steps, before, after, built, run_matrices
        )
        if steady is not None:
            moving, advance = steady
            jumped = after.copy()
            jumped[moving] += (count - done) * advance
            return jumped
        before = after
    run_matrices[run] = _Step.of(
        max_plus_power(_tree_matrix(subtree, steps, built), count)
    )
    return _applied(run_matrices[run], state)


def _steady_advance(subtree, steps, before, after, built, run_matrices):
    """Is a run of ``subtree`` steady from ``before``, the state ``after``
    one repeat of it?  ``(moving, advance)`` when it is: every further
    repeat moves the entries ``moving`` (a boolean mask) on by
    ``advance`` cycles and leaves the others as they are.  ``None`` when
    that is not shown.

    The repeat must move some reachable entries all by one ``advance`` >=
    0 and leave the rest fixed or unreachable.  A fixed entry -- the last
    write of a buffer loaded once, say -- can still feed the moving ones,
    so one more repeat is carried from ``before`` with the fixed entries
    made unreachable: when it gives the moving entries exactly ``after``
    and every other entry unreachable, the subtree sets no fixed entry and
    the moving entries owe it nothing.  A max-plus matrix moves a state
    moved by a constant by that constant, so each further repeat then
    moves the moving entries by ``advance`` exactly.  The other arguments
    are ``_tree_applied``'s.
    """
    # ``np.count_nonzero``, not ``np.any`` / ``np.array_equal``: their
    # Python wrappers dominate on a state this small.  No entry is NaN.
    reachable = before > NO_PATH
    if np.count_nonzero(reachable != (after > NO_PATH)):
        return None
    gaps = np.subtract(
        after, before, out=np.zeros(len(before)), where=reachable
    )
    moving = gaps != 0
    moved = gaps[moving]
    if not len(moved):
        return None
    advance = moved[0]
    if advance < 0 or np.count_nonzero(moved != advance):
        return None
    fixed = reachable & ~moving
    if np.count_nonzero(fixed):
        again = _tree_applied(
            subtree,
            steps,
            np.where(fixed, NO_PATH, before),
            built,
            run_matrices,
        )
        stray = np.count_nonzero(again[~moving] > NO_PATH)
        if stray or np.count_nonzero(again[moving] != after[moving]):
            return None
    return moving, advance


def _tree_matrix(tree, steps, built):
    """The max-plus matrix of step tree ``tree`` (``_step_tree``), each
    leaf a step of ``steps``; ``built`` keeps each distinct subtree's."""
    if isinstance(tree, int):
        return steps[tree].matrix
    if tree not in built:
        product = None
        for subtree, count in tree:
            power = max_plus_power(_tree_matrix(subtree, steps, built), count)
            product = (
                power if product is None else max_plus_product(power, product)
            )
        built[tree] = product
    return built[tree]
