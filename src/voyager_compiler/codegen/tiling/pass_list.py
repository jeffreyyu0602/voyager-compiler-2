"""What a kernel's pass list is made of, and which buffers it names.

A ``Pass`` is one run of ops a unit performs; it reads and writes buffers:
a tiled kernel input (``InputSpec``), a tiled result (``OutputSpec``) or a
scratch tile (``ScratchSpec``), whole or through a ``Window``.  A backend's
``make_passes`` builds these when it makes a kernel's pass list; the fit,
the builders, the memory planner and the reports read them from the list
through ``kernel_buffers`` and never size a tile themselves.
"""

import math
import operator
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple, Optional, Tuple

import torch
from torch.fx import Node

from voyager_compiler.codegen.tiling.runtime_model import CannotFuse

# The unit a backend's ``unit_of`` names for an op the control CPU runs.  A
# pass the CPU runs records no units (``Pass.units`` is empty).
HOST_UNIT = "cpu"

# The slots a ping-ponged scratchpad buffer alternates between.  A kernel
# input or output the sweep moves more than one tile of takes them, so the
# next tile loads into one while the compute reads the other; so may a
# scratch tile another unit reads while stores lag, so its writer fills one
# while that reader drains the other.
PING_PONG_SLOTS = 2


class FusionGroup(NamedTuple):
    """Nodes a target must build in one kernel, as a backend's
    ``fusion_groups`` gives them: the target cannot pass a value between
    their ops through memory, so a group fusion cannot build is an error.

    Attributes:
        nodes: Every node of the group in program order: its ops and the
            views and data moves between and behind them.
    """

    nodes: Tuple[Node, ...]


class OpUnit(NamedTuple):
    """Which unit runs an op, as a backend's ``unit_of`` answers it.

    Attributes:
        unit: The unit, named as the target's planners record it in
            ``Pass.units``; ``HOST_UNIT`` for the control CPU.
        cpu_reason: Why no unit computes the op, so the CPU runs it as an
            op of its own, outside every kernel; ``None`` when a unit
            computes it, and for a data transfer the CPU runs between DRAM
            buffers (a clone).
        scalar_work: Whether the op is scalar work, the reason no unit
            computes it: its result and every tensor operand hold one
            element (``node_info.is_scalar_work``).
        unsupported_dtype: Whether the op's dtype is the reason no unit
            computes it: the unit that would does not take that dtype, so
            the op stays the CPU's however its data is moved.
    """

    unit: str
    cpu_reason: Optional[str] = None
    scalar_work: bool = False
    unsupported_dtype: bool = False

    @property
    def unsupported(self) -> bool:
        """Is the op one a unit would compute in another form, so a
        rewrite into ops a unit computes, or a table, takes it off the
        CPU?  An op no unit computes (``cpu_reason``), scalar work
        excepted: that is the CPU's in every form."""
        return self.cpu_reason is not None and not self.scalar_work


class MemoryLevel(IntEnum):
    """Memory-hierarchy levels, ordered by distance from the compute units
    (smaller = nearer/faster).  ``voyager.alloc(..., space=)`` records which
    level a bufferized storage object lives in (e.g. an ``SRAM``
    software-pipeline slot vs the ``DRAM`` output buffer); shared wherever a
    buffer's level is needed."""

    REGISTER = 0  # PE register file
    LOCAL = 1  # local buffers (input and weight buffers)
    SRAM = 2  # on-chip scratchpad / SRAM
    DRAM = 3  # main system memory (e.g., DDR)


@dataclass
class InputSpec:
    """Per-operand tile spec: a kernel input loaded from DRAM.

    A whole (un-indexed) operand -- a constant one-element value, or a
    quantization codebook / qmap -- has **no** spec (``None`` in a spec
    list, its input position in a ``Pass``), not an InputSpec: it is passed
    through, never tiled or DMA-loaded.  So an InputSpec always describes a
    genuinely tiled operand.  ``region`` is stated per dim of the input;
    every other per-dim field is per dim of the tile.

    Fields:
      ``tile_sizes``   per-dim tile sizes for this operand.
      ``index_map``    grid dim each operand dim maps to, or ``None`` for an
                       axis loaded whole / mapped to no grid dim (e.g. a
                       conv weight's kH/kW, never tiled), or a tuple of grid
                       dims, outermost first, for a dim whose block index is
                       their row-major flattened index (``entry_steps``).
      ``is_broadcast`` dim is size 1 in operand, >1 in output.
      ``repeat``       grid steps this operand's dim holds still for: its
                       block index is ``grid_index // repeat[d]``, so
                       consecutive grid points read the *same* tile.  A GQA
                       operand repeats over the query heads (8 KV heads
                       feeding 32 query heads => ``repeat`` 4 on the head
                       dim), which is a broadcast that ``is_broadcast``
                       cannot say: the dim is 8, not 1.  ``None`` => all
                       ones.
      ``wrap``         per dim, the block count its block index starts
                       again after: ``(grid_index // repeat[d]) % wrap[d]``.
                       A dim holding an inner digit of a dim the grid steps
                       as one (the heads of a batch of images x heads,
                       ``loop_space.AxisDigit``).  ``None`` entry, or
                       ``None`` => no wrap.
      ``strides``      step between tiles, the pitch the load's offsets
                       count blocks by (``None`` => == ``tile_sizes``).
      ``pad``          per-dim low padding (start -= pad).
      ``pad_value``    out-of-bounds fill for a padded load.
      ``bounds``       a padded load's source extent along each dim, which
                       its block is clipped to: the load moves only the part
                       inside the source (``padded_load_block``).  Set with
                       ``pad``.
      ``permutation``  the permutation the load lands its block through:
                       tile dim ``i`` holds dim ``permutation[i]`` of the
                       input (a fused weight's ``ᵀ``, a permute of a kernel
                       input); ``None`` => the input's own order.
      ``num_slots``    the buffer's slot count: unset in a pass list (the
                       kernel's ``Placement.slots`` holds it); the builder
                       sets it on the copy it hands the scheduler.
      ``name``         the buffer's name, unique in its kernel.
      ``dtype``        the element type the tile is held in on chip.
      ``logical_dtype`` the stored (quantized) dtype of the elements, when
                       it differs from ``dtype``; it sizes the tile.
      ``source``       the name of the kernel input the tile is loaded
                       from, when the buffer is not named after it: a piece
                       of an input (``None`` => ``name``).
      ``region``       ``(offsets, sizes, strides)`` of the window of the
                       kernel input the buffer's tiles are cut from, as a
                       ``voyager.subview`` names it: from ``offsets``, ``sizes``
                       elements, every ``strides``-th one, per dim (``None`` =>
                       the whole input).  The tile's offsets count elements of
                       the window.
      ``landed``       the ``InputSpec`` of the tile the load lands when the
                       value it moves merges dims of it, or adds or drops
                       dims of one element (``LoadMove.pieces``): the same
                       elements in the same order, which this spec's tile
                       names regrouped; its ``permutation``, ``region`` and
                       ``source_shape`` describe the load, which then leaves
                       this spec's own unset.  ``None`` => the load lands
                       this spec's tile.
      ``guards``       the steps a window load of the tile runs on
                       (``Pass.loads``), as ``Pass.guards`` states them, on
                       top of its pass's (``window_load_guards``): a cat's
                       piece whose tile the grid steps along the joined dim
                       is loaded on the steps whose tile lies in it.  Empty
                       => every step its pass's loads run on.  For a tile
                       of a pass's ``in_specs``, the steps its blocks are
                       loaded and read on: an input of a run read on the
                       steps whose tile lies inside a slice
                       (``PassPlanner.moving_guards``).
      ``source_shape`` the shape the load views the kernel input as, whose
                       dims ``region`` and ``permutation`` name: each input
                       dim a view splits cut in its parts
                       (``kernel_graph.composed_load``); ``None`` => the
                       input's own.
    """

    tile_sizes: Tuple[int, ...]
    index_map: Tuple[int, ...]
    is_broadcast: Tuple[bool, ...]
    repeat: Optional[Tuple[int, ...]] = None
    wrap: Optional[Tuple[Optional[int], ...]] = None
    strides: Optional[Tuple[int, ...]] = None
    pad: Optional[Tuple[int, ...]] = None
    pad_value: Optional[float] = None
    bounds: Optional[Tuple[int, ...]] = None
    permutation: Optional[Tuple[int, ...]] = None
    num_slots: Optional[int] = None
    name: str = ""
    dtype: Optional[torch.dtype] = None
    logical_dtype: Optional[str] = None
    source: Optional[str] = None
    region: Optional[Tuple[Tuple[int, ...], ...]] = None
    landed: Optional["InputSpec"] = None
    guards: tuple = ()
    source_shape: Optional[Tuple[int, ...]] = None

    @property
    def shape(self):
        """The tile's shape, as the other two spec classes spell it."""
        return tuple(self.tile_sizes)


@dataclass
class OutputSpec:
    """Per-output tile spec — the store-side mirror of ``InputSpec``.

    Carries the DRAM buffer (``shape`` / ``dtype``) plus how the output tiles
    onto the grid (``tile_sizes`` + ``index_map``), exactly like an input.  An
    output whose ``index_map`` omits a grid dim does not see it in the store
    — that is how a reduction's dim is dropped.

    Fields:
      ``shape``      the shape of what the buffer's tiles cover in DRAM:
                     the output tensor, or its piece (``offsets``).
      ``tile_sizes`` per-dim output tile (the grid step for its dims).
      ``index_map``  grid dim each output dim maps to, as an input's.
      ``repeat``     grid steps each dim's block holds still for, as an
                     input's (``InputSpec.repeat``); ``None`` => all ones.
      ``wrap``       per dim, the block count its block index starts again
                     after, as an input's (``InputSpec.wrap``): a dim
                     holding an inner digit of a dim the grid steps as one
                     (``loop_space.AxisDigit``).  ``None`` => no wrap.
      ``dtype``      output dtype.
      ``num_slots``  the buffer's slot count: unset in a pass list (the
                     kernel's ``Placement.slots`` holds it); the builder sets
                     it on the copy it hands the scheduler.
      ``name``       the buffer's name, unique in its kernel.
      ``result``     which of the kernel's results the tile is stored to.
      ``strides``    step between the DRAM blocks consecutive tiles are
                     stored to (``None`` => == ``tile_sizes``).
      ``offsets``    per-dim element offset of the first block in the DRAM
                     tensor (``None`` => the buffer covers the tensor): a
                     piece of a result, stored to its run of result
                     ``result``, whose pieces share one DRAM tensor.
      ``whole``      the DRAM tensor's shape, for a piece.
      ``permutation`` the permutation the store writes its tile through:
                     tile dim ``i`` holds dim ``permutation[i]`` of the
                     result, which ``shape`` gives in its own order (a
                     permute behind the computed value, ``store_moves``);
                     ``None`` => the result's own order.
      ``logical_dtype`` the stored (quantized) dtype of the elements, when
                     it differs from ``dtype``; it sizes the tile.
      ``stored_from`` the :class:`Window` of a scratch tile the result is
                     stored from, when it takes no tile of its own: it
                     renames a contiguous run of a value a pass keeps, so
                     the store reads that run and no pass copies it
                     (``Pass.stores``); or the whole tile of another
                     result (``shared_output``), which the result is
                     stored from at each store of that one, each store
                     with its own destination and permutation.  ``None``
                     => a tile of its own, which a pass writes.
      ``guards``     the ``Pass.guards`` of the pass that writes the tile,
                     when a tile may finish on a step it does not run on
                     (``store_guards``): the tile is stored only on a step
                     they hold.  Empty => whenever the tile finishes.
    """

    shape: Tuple[int, ...]
    tile_sizes: Tuple[int, ...]
    index_map: Tuple[int, ...]
    dtype: torch.dtype
    num_slots: Optional[int] = None
    name: str = ""
    result: int = 0
    strides: Optional[Tuple[int, ...]] = None
    offsets: Optional[Tuple[int, ...]] = None
    logical_dtype: Optional[str] = None
    whole: Optional[Tuple[int, ...]] = None
    stored_from: Optional["Window"] = None
    guards: tuple = ()
    permutation: Optional[Tuple[int, ...]] = None
    repeat: Optional[Tuple[int, ...]] = None
    wrap: Optional[Tuple[Optional[int], ...]] = None


@dataclass(frozen=True)
class ScratchSpec:
    """A persistent on-chip scratch tile — a third class of on-chip object
    next to the SRAM input / output slots.  Unlike them it is *local state*:
    allocated once and reused every grid step, not DMA-managed, and not
    carried in the loop state.  A pass mutates it in place (a running sum, a
    value a later pass reads).

    ``num_slots`` is the slots a planner whose passes address them itself
    asks for (Trainium's PSUM accumulators and transpose staging); the fit
    gives the tile exactly that many.  Any other tile's count is the fit's
    (``Placement.slots``), which the builder sets on the copy it hands the
    scheduler.

    ``space`` is the ``MemoryLevel`` the scratch is allocated in: the SRAM
    scratchpad, or a ``LOCAL`` buffer beside the array.  ``name`` is the
    buffer's name, unique in its kernel, and ``logical_dtype`` the stored
    (quantized) dtype of its elements when it differs from ``dtype``.

    ``index_map`` is the grid dim each dim's block follows, as an input's
    or an output's: ``None`` for a dim no step moves, or a tuple of grid
    dims for a dim whose block follows their flattened index (a stream a
    pass packs per tile).  A tile of several slots moves to its next slot
    when its block changes between consecutive steps, the rule the input
    and output tiles follow (``scratch_steps_per_block``).  ``None`` for a
    buffer the grid does not step: one slot, or in a kernel whose stores
    trail its compute the slot of the output tile.

    ``repeat`` is, per dim, the grid steps its block holds still for, as
    an input's (``InputSpec.repeat``): a cat's buffer its pieces' window
    loads fill once per block (``window_block``).  ``None`` => all ones.

    ``staging_of`` names the buffer the tile alternates with along a chain
    of passes that each write the value they read (ping-pong staging,
    ``PassPlanner._stage_in_place``), so a placement may keep the two in
    separate banks; ``None`` for any other scratch tile.
    """

    shape: Tuple[int, ...]
    dtype: torch.dtype
    num_slots: int = 1
    space: int = MemoryLevel.SRAM
    name: str = ""
    logical_dtype: Optional[str] = None
    index_map: Optional[tuple] = None
    repeat: Optional[tuple] = None
    staging_of: Optional[str] = None

    @property
    def tile_sizes(self):
        """The tile's shape, as the other two spec classes spell it."""
        return tuple(self.shape)


def entry_steps(entry, repeat, grid):
    """Which grid dims move the block of a dim whose ``index_map`` entry
    is ``entry`` and that holds still for ``repeat`` steps
    (``InputSpec.repeat``), and how often?

    A dim following several grid dims takes their row-major flattened
    index, divided by ``repeat``: an inner grid dim the repeat spans whole
    leaves the block in place, and the innermost one it does not span
    moves it every ``repeat`` steps left over.

    Returns:
        ``((grid dim, repeat), ...)``, outermost first: the block index is
        their ``index // repeat`` flattened row-major, grid dim ``g``
        giving ``grid[g] // repeat`` blocks; empty for ``None``.

    Raises:
        CannotFuse: The repeat neither spans an inner grid dim whole nor
            divides it, which no block index of this form says.
    """
    if entry is None:
        return ()
    if not isinstance(entry, tuple):
        return ((entry, repeat),)
    steps = []
    for dim in reversed(entry):
        if repeat % grid[dim] == 0:
            repeat //= grid[dim]
            continue
        if grid[dim] % repeat:
            raise CannotFuse(
                f"a block held still for {repeat} steps of the flattened "
                f"grid dims {entry} ({[grid[d] for d in entry]}) is not built",
                not_built=True,
            )
        steps.append((dim, repeat))
        repeat = 1
    return tuple(reversed(steps))


def scratch_steps_per_block(spec, grid):
    """How many consecutive grid steps share one block of scratch ``spec``?

    Its block changes when the innermost grid dim of its ``index_map``
    that ``grid`` steps changes block, which happens every product of the
    extents inside that dim times the steps the dim's block holds still
    for (``ScratchSpec.repeat``).  ``None`` when no stepped grid dim moves
    it.
    """
    repeat_of = {}
    repeats = spec.repeat or (1,) * len(spec.index_map or ())
    for entry, repeat in zip(spec.index_map or (), repeats):
        for dim, held in entry_steps(entry, repeat, grid):
            if grid[dim] > 1:
                repeat_of[dim] = held
    if not repeat_of:
        return None
    innermost = max(repeat_of)
    return repeat_of[innermost] * math.prod(grid[innermost + 1 :])


def scratch_slot_moves(spec, grid, lag):
    """Does the sweep move scratch ``spec`` to its next slot as it runs, so
    that a second slot of it holds another block?

    A tile with an ``index_map`` moves when a stepped grid dim moves its
    block (``scratch_steps_per_block``).  A tile without one moves only in
    a kernel whose stores trail its compute, where it takes the output
    tile's slot; otherwise the kernel is handed every slot and picks one
    itself.

    Args:
        spec: The ``ScratchSpec``.
        grid: The kernel's grid.
        lag: Steps the kernel's stores trail its compute.
    """
    if spec.index_map is not None:
        return scratch_steps_per_block(spec, grid) is not None
    return lag > 0


@dataclass(frozen=True)
class Window:
    """A part of a buffer used as a pass operand, as ``voyager.subview``
    takes it: element offsets, sizes and steps.

    Attributes:
        spec: The buffer.
        offsets: Per dim, an ``int``, or ``(grid_dim, step)`` for
            ``grid_index[grid_dim] * step``.
        sizes: One ``int`` per dim.
        steps: One ``int`` per dim, the elements between two the window
            reads; ``None`` for a contiguous window.
    """

    spec: object
    offsets: tuple
    sizes: tuple
    steps: tuple = None


@dataclass(frozen=True)
class Pass:
    """One run of ops a unit performs start to end, writing its outputs.

    Attributes:
        graph: The ops, as a graph of its own: placeholder ``i`` stands for
            ``in_specs[i]`` and output ``i`` for ``out_specs[i]``.
        in_specs: What the pass reads: a spec, a :class:`Window` on one, or
            an ``int`` naming a kernel input that is passed whole.
        out_specs: What the pass writes: a spec or a :class:`Window` on one.
        units: The hardware that runs the pass, in the backend's words;
            empty when the host runs it.
        guards: ``(dim, value, cond_fn)`` conditions on the grid index
            that must all hold for the pass to run, each
            ``cond_fn(index, value)``; ``dim`` is a position in the grid
            index or a tuple of positions for their flattened index
            (row-major), and ``cond_fn`` one of ``operator.eq``,
            ``operator.gt`` and ``operator.lt``.  Empty: every step.
        scratch: ``(key, spec)`` buffers the pass needs that its graph
            neither reads nor writes; ``key`` is the keyword
            ``with_scratch`` hands the op, or the buffer's name when no op
            takes it.
        stores: The ``OutputSpec`` of each kernel result stored straight
            from a window of a buffer this pass is the last to write
            (``OutputSpec.stored_from``): no pass writes such a result, and
            it holds no tile.
        loads: ``(spec, window)`` of each kernel input loaded, on every
            step the pass runs and before it, straight into a
            :class:`Window` of a buffer the pass is the first to read or
            write: a cat's piece from outside the kernel, loaded into its
            window of the cat's buffer.  ``spec`` is the ``InputSpec`` of
            the input's tile, which holds no buffer of its own.
        load_guards: The guards of the steps ``loads`` run on, when they
            are fewer than the pass's: the first step of each block of the
            pieces (``block_start_guards``).  ``None``: every step the
            pass runs on (``window_load_guards``).
    """

    graph: torch.fx.Graph
    in_specs: tuple
    out_specs: tuple
    units: tuple = ()
    guards: tuple = ()
    scratch: tuple = ()
    stores: tuple = ()
    loads: tuple = ()
    load_guards: Optional[tuple] = None


def window_of(entry):
    """``(buffer, window)`` of a pass's spec entry: the buffer it names and
    the :class:`Window` it reads it through, ``None`` for the whole of
    it."""
    if isinstance(entry, Window):
        return entry.spec, entry
    return entry, None


def kernel_buffers(passes):
    """Which buffers does the kernel with pass list ``passes`` hold?

    Every buffer its passes name: an ``in_specs`` or ``out_specs`` entry
    (the buffer a ``Window`` is cut from), then a ``scratch`` entry, the
    first occurrence of each name.  A whole operand (an ``int``) is no
    buffer, nor is a result stored from a window of a scratch tile
    (``window_stored_outputs``), nor a kernel input loaded into a window of
    a buffer (``window_loaded_inputs``).

    Args:
        passes: The kernel's ``Pass`` tuple (``TileResult.passes``).

    Returns:
        The specs, in order of first occurrence.

    Raises:
        ValueError: Two different buffers of the kernel share a name.
    """
    buffers = {}
    for kernel_pass in passes:
        entries = list(kernel_pass.in_specs) + list(kernel_pass.out_specs)
        entries += [spec for _, spec in kernel_pass.scratch]
        for entry in entries:
            spec, _ = window_of(entry)
            if isinstance(spec, int):
                continue
            known = buffers.setdefault(spec.name, spec)
            if known is not spec and known != spec:
                raise ValueError(
                    f"two buffers of one kernel are named {spec.name!r}: "
                    f"{known} and {spec}"
                )
    return tuple(buffers.values())


def window_stored_outputs(passes):
    """Which results does the kernel with pass list ``passes`` store
    straight from a window of a scratch tile?  Their ``OutputSpec``s
    (``Pass.stores``), in pass order: DMAs of the sweep that hold no tile,
    so ``kernel_buffers`` leaves them out."""
    return tuple(spec for kernel_pass in passes for spec in kernel_pass.stores)


def shared_output(spec):
    """The ``OutputSpec`` whose tile output ``spec`` is stored from, a
    value stored more than once (``OutputSpec.stored_from``); ``None`` when
    ``spec`` has a tile of its own or is stored from a scratch tile."""
    stored_from = getattr(spec, "stored_from", None)
    if stored_from is not None and isinstance(stored_from.spec, OutputSpec):
        return stored_from.spec
    return None


def window_load_positions(passes, tiled):
    """Before which tile load of a step do each pass's window loads go?

    A step's DMAs run one after another, so they are issued in the order
    the passes need them: a pass's window loads (``Pass.loads``) go ahead
    of the first tile load no earlier pass reads the buffer of, and behind
    every tile load when earlier passes read them all.

    Args:
        passes: The kernel's ``Pass`` tuple.
        tiled: The names of the kernel's tiled input buffers, in the order
            a step loads them.

    Returns:
        ``{pass index: position}`` of each pass that has window loads:
        ``position`` indexes ``tiled``, or is its length for loads behind
        every tile load.
    """
    if not any(kernel_pass.loads for kernel_pass in passes):
        return {}
    first_reader = {}
    for index, kernel_pass in enumerate(passes):
        for entry in kernel_pass.in_specs:
            if not isinstance(entry, int):
                first_reader.setdefault(window_of(entry)[0].name, index)
    return {
        index: next(
            (
                position
                for position, name in enumerate(tiled)
                if first_reader.get(name, index) >= index
            ),
            len(tiled),
        )
        for index, kernel_pass in enumerate(passes)
        if kernel_pass.loads
    }


def window_loaded_inputs(passes):
    """Which kernel inputs does the kernel with pass list ``passes`` load
    straight into a window of one of its buffers (``Pass.loads``)?
    ``(pass index, spec, window)`` of each, in pass order: DMAs of the sweep
    that hold no tile, so ``kernel_buffers`` leaves them out."""
    return tuple(
        (index, spec, window)
        for index, kernel_pass in enumerate(passes)
        for spec, window in kernel_pass.loads
    )


def window_load_guards(kernel_pass, spec=None):
    """The guards of the steps the window loads of ``kernel_pass`` run on
    (``Pass.loads``): its ``load_guards``, else its own guards; with the
    ``InputSpec`` of one of them, that load's own (``InputSpec.guards``)
    too."""
    guards = kernel_pass.guards
    if kernel_pass.load_guards is not None:
        guards = kernel_pass.load_guards
    if spec is None:
        return guards
    return tuple(guards) + tuple(spec.guards)


def window_block(specs, grid):
    """Which steps start a new block of the window loads ``specs``, the
    pieces of one cat loaded into its buffer?

    A piece's block moves along each grid dim its ``index_map`` names,
    once every ``repeat`` steps of it (a grouped-query repeat), and not
    along a broadcast dim.  The pieces' block, the cat's, changes when the
    innermost such dim of any piece moves its block.

    Returns:
        ``(dim, repeat)``: that innermost stepped grid dim and the steps
        of it every piece's block holds still for there (the gcd of their
        repeats); ``(None, 1)`` when no step moves any piece; ``None``
        when a block does not come round at a fixed period: a dim wraps
        (``InputSpec.wrap``) or a repeat does not divide its grid dim.
    """
    repeat_of = {}
    for spec in specs:
        spec = spec.landed or spec
        rank = len(spec.index_map)
        repeats = spec.repeat or (1,) * rank
        wraps = spec.wrap or (None,) * rank
        broadcast = spec.is_broadcast or (False,) * rank
        for entry, held, wrap, flat in zip(
            spec.index_map, repeats, wraps, broadcast
        ):
            for dim, repeat in () if flat else entry_steps(entry, held, grid):
                if grid[dim] <= 1:
                    continue
                if wrap is not None or grid[dim] % repeat:
                    return None
                repeat_of[dim] = math.gcd(repeat_of.get(dim, 0), repeat)
    if not repeat_of:
        return None, 1
    innermost = max(repeat_of)
    return innermost, repeat_of[innermost]


def _starts_run(index, repeat):
    """``Pass.guards`` condition: ``index`` is the first of a run of
    ``repeat`` grid indices."""
    return operator.eq(index % repeat, 0)


def block_start_guards(block, grid):
    """The guards of the first step of each block ``window_block`` gives:
    every stepped grid dim inside its dim at index 0, and its dim at the
    start of a run of its repeat; every stepped dim at 0 (the first step
    only) for a block no step moves."""
    dim, repeat = block
    guards = tuple(
        (inner, 0, operator.eq)
        for inner in range(len(grid))
        if grid[inner] > 1 and (dim is None or inner > dim)
    )
    if dim is not None and repeat > 1:
        guards += ((dim, repeat, _starts_run),)
    return guards
