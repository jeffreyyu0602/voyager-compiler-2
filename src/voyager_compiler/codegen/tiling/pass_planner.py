"""Writing a kernel's pass list: what every backend's planner shares.

A ``PassPlanner`` is a kernel's pass list as a function of its tiling.  A
backend's subclass says which ops share a pass and on which unit
(``drafts``); this base turns each ``Draft`` into a ``Pass``: it works out
every value's tile, gives each value that crosses passes a buffer, and
assembles each pass's graph (``PassGraph``).  ``PoolPassPlanner`` holds the
tiles of a kernel that opens with a 2-D pool.  Nothing here knows a target.
"""

import itertools
import math
import operator
from dataclasses import dataclass, field, replace

import torch
from torch.fx import Graph, Node
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.node_info import (
    CHANNEL_DIM,
    CONV_GROUPS_ARG,
    PERMUTE_OP_NAMES,
    get_dtype_width,
    group_norm_groups,
    conv_channel_dim,
    is_windowed_depthwise_conv,
    is_pooling,
    is_view,
    is_window,
    moved_dims,
    op_name,
    permutation,
    window_start,
    window_step,
)
from voyager_compiler.codegen.tiling.kernel_graph import followed_axes
from voyager_compiler.codegen.tiling.loop_space import (
    AxisDigit,
    Tile,
    assign_axes,
    digit_tile,
    entry_axis,
    tile_shape,
    view_axes,
)
from voyager_compiler.codegen.tiling.pass_list import (
    InputSpec,
    OutputSpec,
    Pass,
    ScratchSpec,
    Window,
    block_start_guards,
    entry_steps,
    window_block,
    window_loaded_inputs,
    window_of,
    window_stored_outputs,
)
from voyager_compiler.codegen.tiling.runtime_model import CannotFuse, GridLimits
from voyager_compiler.codegen.tiling.traversal import store_guards
from voyager_compiler.ops.layout import (
    NCHW_TO_NHWC,
    NHWC_OP_VARIANTS,
    project,
    unproject,
)
from voyager_compiler.shape_prop import get_arg_value

_VIEW = torch.ops.aten.view.default


class PassGraph:
    """One pass under construction: its graph and the buffers it reads.

    Attributes:
        graph: The pass's graph.
        in_specs: What each placeholder stands for, in order.
        env: Each kernel value the pass holds -> its node in ``graph``.
    """

    def __init__(self):
        self.graph = Graph()
        self.in_specs = []
        self.env = {}

    def read(self, value, entry, name):
        """Bind kernel ``value`` to a new placeholder ``name`` standing for
        ``entry`` -- a spec, a ``Window`` or a kernel input position -- or
        to the placeholder already reading that entry."""
        placeholders = [n for n in self.graph.nodes if n.op == "placeholder"]
        for held, existing in zip(self.in_specs, placeholders):
            if type(held) is type(entry) and held == entry:
                if value is not None:
                    self.env[value] = existing
                return existing
        # Placeholders lead the graph, in ``in_specs`` order.
        first_op = next(
            (n for n in self.graph.nodes if n.op != "placeholder"), None
        )
        if first_op is None:
            placeholder = self.graph.placeholder(name)
        else:
            with self.graph.inserting_before(first_op):
                placeholder = self.graph.placeholder(name)
        self.in_specs.append(entry)
        if value is not None:
            self.env[value] = placeholder
        return placeholder

    def copy(self, node, args=None, kwargs=None, target=None):
        """Copy kernel ``node`` into the pass, its operands the pass's own
        nodes; ``args`` / ``kwargs`` / ``target`` restate what the tile
        changes."""
        if args is None and kwargs is None:
            new = self.graph.node_copy(node, self.env.__getitem__)
        else:
            new = self.graph.create_node(
                node.op,
                node.target,
                self._bind(tuple(node.args if args is None else args)),
                self._bind(dict(node.kwargs if kwargs is None else kwargs)),
                node.name,
            )
            new.meta = dict(node.meta)
        if target is not None:
            new.target = target
        self.env[node] = new
        return new

    def _bind(self, argument):
        """``argument`` with every value the pass holds -- a kernel node,
        or a backend's own key for a value no kernel node names --
        replaced by the pass's node of it; a node already of the pass's
        graph is kept."""
        if isinstance(argument, (list, tuple)):
            return type(argument)(self._bind(a) for a in argument)
        if isinstance(argument, dict):
            return {k: self._bind(v) for k, v in argument.items()}
        if isinstance(argument, Node):
            if argument.graph is self.graph:
                return argument
            return self.env[argument]
        if getattr(argument, "__hash__", None) and argument in self.env:
            return self.env[argument]
        return argument

    def call(self, target, *args, **kwargs):
        """A new node calling ``target``; a kernel node among its
        arguments stands for the pass's copy of it."""
        return self.graph.call_function(
            target, self._bind(tuple(args)), self._bind(kwargs)
        )

    def finish(
        self,
        results,
        out_specs,
        units=(),
        guards=(),
        scratch=(),
        stores=(),
        loads=(),
        load_guards=None,
    ):
        """The finished :class:`Pass`, returning the pass nodes ``results``
        into ``out_specs``."""
        results = tuple(self.env.get(r, r) for r in results)
        self.graph.output(results if len(results) > 1 else results[0])
        return Pass(
            graph=self.graph,
            in_specs=tuple(self.in_specs),
            out_specs=tuple(out_specs),
            units=tuple(units),
            guards=tuple(guards),
            scratch=tuple(scratch),
            stores=tuple(stores),
            loads=tuple(loads),
            load_guards=load_guards,
        )


class Token:
    """A value of a pass list that is no node of the kernel: a running sum,
    a tile's partial result, a row of maxima."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"Token({self.name})"


@dataclass(eq=False)
class Call:
    """An op a pass runs that the kernel's graph does not hold: a round's
    accumulate, a cast, a combine.

    Attributes:
        target: The op.
        args: Its arguments; a kernel value or ``Token`` among them stands
            for the pass's node of it.
        kwargs: Its keyword arguments.
        value: The key later steps of the pass name its result by.
        source: The kernel op the call stands for, whose stored dtype its
            result takes; ``None`` for an op the kernel does not hold.
    """

    target: object
    args: tuple
    kwargs: dict
    value: object
    source: object = None


@dataclass(eq=False)
class Draft:
    """One pass before its buffers are chosen.

    Attributes:
        steps: The ops, in order: kernel nodes to copy, or ``Call``s.
        reads: The values read from buffers, the first stream first.
        writes: ``(value, kept)`` per result: the pass's value and the
            value whose buffer it is written to.
        units: The hardware that runs it.
        guards: The grid steps it runs on.
        regions: ``(key, spec)`` of each buffer the pass needs that its
            graph does not name (``Pass.scratch``).
        windows: The reads and writes made through a window of the
            buffer: ``{kept value: (offsets, sizes)}``.
        loads: ``(input, kept, (offsets, sizes))`` of each kernel input
            loaded straight into a window of the buffer of ``kept``
            (``Pass.loads``), on each step the pass runs on, ahead of every
            pass of the step.
        stream: The backend's own state of the pass as the ops so far
            left it.
        in_place: The pass may write over a buffer it reads whole.
        rereads: The values the pass reads again after it starts writing
            (a matrix op's operands): it never writes over their buffers,
            even in place.
    """

    steps: list = field(default_factory=list)
    reads: list = field(default_factory=list)
    writes: list = field(default_factory=list)
    units: tuple = ()
    guards: tuple = ()
    regions: tuple = ()
    windows: dict = field(default_factory=dict)
    loads: list = field(default_factory=list)
    stream: object = None
    in_place: bool = True
    rereads: tuple = ()

    def read(self, value):
        """Add ``value`` to the buffers the pass reads."""
        if value not in self.reads:
            self.reads.append(value)


def guard(dim, value, cond_fn):
    """One ``Pass.guards`` entry: the grid index at ``dim`` must meet
    ``cond_fn(index, value)``, ``cond_fn`` one of ``operator.eq``,
    ``operator.gt`` and ``operator.lt``."""
    return (dim, value, cond_fn)


def _condition_implies(held, wanted):
    """Whether an index meeting ``held``, a ``(value, cond_fn)`` pair, meets
    ``wanted``, another."""
    value, cond_fn = held
    target, wanted_fn = wanted
    if cond_fn is operator.eq:
        # The index is ``value`` itself.
        return wanted_fn(value, target)
    if cond_fn is not wanted_fn:
        return False
    # ``index > value`` implies ``index > target`` when ``value >= target``,
    # and ``index < value`` implies ``index < target`` when ``value <=
    # target``.
    return value == target or cond_fn(value, target)


def _hold_on_every_step(guard_sets, grid):
    """Whether passes with ``Pass.guards`` ``guard_sets`` together run on
    every step of ``grid``: each step meets every guard of one of them, a
    guard of several dims testing their flattened index."""
    named = sorted(
        {
            d
            for guards in guard_sets
            for dim, _, _ in guards
            for d in (dim if isinstance(dim, tuple) else (dim,))
        }
    )

    def flattened(dim, index):
        position = 0
        for d in dim if isinstance(dim, tuple) else (dim,):
            position = position * grid[d] + index[d]
        return position

    for step in itertools.product(*(range(grid[d]) for d in named)):
        index = dict(zip(named, step))
        if not any(
            all(
                cond_fn(flattened(dim, index), value)
                for dim, value, cond_fn in guards
            )
            for guards in guard_sets
        ):
            return False
    return True


def guards_imply(guards, others):
    """Whether every grid step a pass with ``guards`` runs on is one a pass
    with ``others`` runs on: each of ``others`` is implied by a guard of
    ``guards`` on the same dims."""
    return all(
        any(
            dim == other_dim
            and _condition_implies((value, cond_fn), (target, wanted_fn))
            for dim, value, cond_fn in guards
        )
        for other_dim, target, wanted_fn in others
    )


@dataclass(frozen=True)
class Rounds:
    """The guards of the passes that carry a value across the grid steps
    of a reduction: the steps a block of the value spans are its rounds.

    Attributes:
        first: The first round of each block.
        later: Every round after the first.
        middle: Every round but the first and the last.
        last: The last round.
        count: Rounds per block.
    """

    first: tuple
    later: tuple
    middle: tuple
    last: tuple
    count: int


def reduction_rounds(grid_dims, tile):
    """When does a value carried across the grid dims ``grid_dims`` -- a
    running sum over the K rounds of a matrix op, the running value of a
    reduction whose dims the grid splits -- start, continue and end?

    The guards name the dims' flattened index (one dim alone by its
    position), so a block's rounds are told apart wherever the dims sit in
    the grid and whatever steps between them.

    Args:
        grid_dims: The grid dims the value is reduced over.
        tile: The tiling.
    """
    dims = tuple(sorted(grid_dims))
    dim = dims[0] if len(dims) == 1 else dims
    count = math.prod(tile.grid[g] for g in dims)
    return Rounds(
        first=(guard(dim, 0, operator.eq),),
        later=(guard(dim, 0, operator.gt),),
        middle=(
            guard(dim, 0, operator.gt),
            guard(dim, count - 1, operator.lt),
        ),
        last=(guard(dim, count - 1, operator.eq),),
        count=count,
    )


def _stepped(spec, grid):
    """``spec`` with each dim that ``grid`` steps once, which every step
    reads whole either way, read as a dim no grid dim walks: two specs
    equal so read the same tile at every step."""
    walked = [
        any(grid[g] > 1 for g, _ in entry_steps(entry, 1, grid))
        for entry in spec.index_map
    ]
    repeat = spec.repeat or (1,) * len(walked)
    return replace(
        spec,
        index_map=tuple(
            d if w else None for d, w in zip(spec.index_map, walked)
        ),
        repeat=tuple(r if w else 1 for r, w in zip(repeat, walked)),
    )


def _plain(spec):
    """Is input ``spec`` a plain load: its tiles cut from the whole input,
    one block per step at the block's own index, with no stride, pad,
    permutation, window, view of the input or landed view?"""
    return (
        isinstance(spec, InputSpec)
        and all(r == 1 for r in spec.repeat or ())
        and spec.strides is None
        and spec.pad is None
        and spec.permutation is None
        and spec.region is None
        and spec.source_shape is None
        and spec.landed is None
    )


def _piece_window(move, piece, whole, start):
    """``(region, source_shape)`` of ``move``'s load of a piece of an input
    (``KernelGraph.input_pieces``) of shape ``piece`` from ``start`` in the
    input of shape ``whole``: its window, per dim of the input as the load
    views it, shifted by the piece's start, which falls on the outermost
    part a view cut each input dim in; that part then spans the whole dim.

    Raises:
        CannotFuse: A start inside an element of such an outermost part,
            which no window of the view reads from; not built.
    """
    viewed = list(move.source_shape or piece)
    offsets, sizes, steps = move.region or (
        (0,) * len(viewed),
        tuple(viewed),
        (1,) * len(viewed),
    )
    offsets, at = list(offsets), 0
    for length, full, begin in zip(piece, whole, start):
        first, span = at, 1
        while at == first or span < length:
            span *= viewed[at]
            at += 1
        inner = length // viewed[first]
        if begin % inner or full % inner:
            raise CannotFuse(
                f"a piece of {move.source.name} starts inside a part a view "
                "cut its dim in; a load of it is not built",
                not_built=True,
            )
        offsets[first] += begin // inner
        viewed[first] = full // inner
    source_shape = None if viewed == list(whole) else tuple(viewed)
    return (tuple(offsets), sizes, steps), source_shape


def _share_alike_loads(buffers):
    """Have the values of ``buffers`` loaded alike share the first one's
    buffer, which is then loaded once: from one kernel input, in one dim
    order, run, step and pad, cut into the same tiles at every step (an
    operand's transposed load and a load moving the input as it does).
    ``buffers`` is updated in place."""
    made = []
    for value, spec in list(buffers.items()):
        if not isinstance(spec, InputSpec):
            continue
        key = replace(spec, name="", source=spec.source or spec.name)
        first = next((kept for alike, kept in made if alike == key), None)
        if first is None:
            made.append((key, spec))
        else:
            buffers[value] = first


def _window_in_whole(spec, whole, shape):
    """Where is the block input ``spec`` loads at each step within
    ``whole``, a tile of the same input of its whole ``shape``?

    Returns:
        Per dim, ``0`` or ``(grid_dim, tile size)`` (``Window.offsets``);
        ``None`` when ``spec`` is no plain load of the input's elements in
        the whole tile's dtype, or a block of it is no whole run of a
        dim: a grid dim the block follows flattened, or a tile that does
        not divide its dim.
    """
    if (
        not _plain(spec)
        or (spec.dtype, spec.logical_dtype)
        != (whole.dtype, whole.logical_dtype)
        or len(spec.tile_sizes) != len(shape)
    ):
        return None
    offsets = []
    for size, grid_dim, extent in zip(spec.tile_sizes, spec.index_map, shape):
        if extent % size:
            return None
        if grid_dim is None:
            offsets.append(0)
        elif isinstance(grid_dim, int):
            offsets.append((grid_dim, size))
        else:
            return None
    return tuple(offsets)


class PassPlanner:
    """A kernel's pass list as a function of its tiling.

    A subclass reads its kernel in ``__init__``, in the parent, and writes
    the list of one tiling in ``drafts``; a call makes no graph of the
    model and dispatches no torch op, so a forked search worker may make
    it.

    Attributes:
        kernel: The ``KernelGraph``.
        config: The ``AcceleratorConfig``.
        axes: Which grid axis each dim of each value follows, or the digit
            of one it holds (``AxisDigit``); ``None`` for a dim held whole.
        whole_axes: The axes a tiling must hold whole: a dim merging dims
            of several axes is contiguous only so (``view_axes``), and a
            value holding one element for the whole axis steps along it
            only so (``assign_axes``).
        load_moves: Each value a kernel input's load moves -> its ``LoadMove``,
            loaded into a tile of its own (``load_move_spec``); none unless the
            backend's planner has its loads do the moves.
    """

    # Whether the backend's builder runs a pass reading a slice of a
    # computed value that the tile cuts on the grid steps whose tile lies
    # inside the slice alone, each such step reading the tile whole, and
    # loads a kernel input those passes alone read on those steps alone
    # (``moving_guards``).
    reads_moving_windows = False

    def __init__(self, kernel, config):
        self.kernel = kernel
        self.config = config
        self.axes = {}
        self.whole_axes = set()
        self.load_moves = {}
        self._lists = {}

    def __call__(self, tiling):
        """The kernel's passes under ``tiling``, in execution order, as
        ``finish`` returns them; made once per tiling.

        Raises:
            CannotFuse: ``tiling`` has no list.
        """
        key = self.tiling_key(tiling)
        if key not in self._lists:
            self._begin()
            try:
                tile = self.tile(tiling)
                self._check_whole_axes(tile)
                drafts = self.drafts(tile)
                self._guard_moving_reads(drafts, tile)
                passes = self._passes(drafts, tile)
                self._check_results_are_written(passes, tile)
                self._lists[key] = self.finish(drafts, passes, tile)
            except CannotFuse as refusal:
                self._lists[key] = refusal
        found = self._lists[key]
        if isinstance(found, CannotFuse):
            raise found
        return found

    def finish(self, drafts, passes, tile):
        """What a call returns of ``passes``, made from ``drafts`` under
        ``tile``: here the passes; a backend may return its record of them
        instead."""
        return passes

    def _check_whole_axes(self, tile):
        """Check that ``tile`` holds every axis of ``whole_axes`` whole.

        Raises:
            CannotFuse: It cuts one; the search takes another tiling.
        """
        for axis in sorted(self.whole_axes):
            if tile.sizes[axis] != tile.extents[axis]:
                raise CannotFuse(
                    f"a tile of {tile.sizes[axis]} cuts axis {axis}, which "
                    "the kernel holds whole: a view merges it into another "
                    "dim, a scale holds one block along it, or a reduction "
                    "no unit carries across tiles reduces it"
                )

    def _check_results_are_written(self, passes, tile):
        """Check that some pass writes every result the loop stores.

        Raises:
            RuntimeError: A result no pass writes, a bug of the backend's
                planner.
        """
        kernel = self.kernel
        written = {
            window_of(entry)[0].result
            for kernel_pass in passes
            for entry in kernel_pass.out_specs
            if isinstance(window_of(entry)[0], OutputSpec)
        }
        written |= {spec.result for spec in window_stored_outputs(passes)}
        # A load into a window of an output tile writes that run of it.
        written |= {
            window.spec.result
            for _, _, window in window_loaded_inputs(passes)
            if isinstance(window.spec, OutputSpec)
        }
        for position, result in enumerate(kernel.results):
            stored = self.spec_of_output(result, tile)
            if stored is not None and stored.result not in written:
                raise RuntimeError(
                    f"{kernel.node.name}: no pass writes result {position}, "
                    "which the loop stores"
                )

    def _begin(self):
        """Clear what the list of one tiling records on the way: the tile
        and axes of each value no kernel node names, and the results stored
        from a window."""
        self._row_shapes = {}
        # ``_run_entries``, found once per list.
        self._run_cache = None
        # The axes of each token a pass keeps for a later step: an axis, a
        # tuple of axes whose flattened index the dim's block follows, or
        # ``None`` per dim.
        self.token_axes = {}
        # Each kernel result no pass writes, stored straight from the tile
        # of a value a pass keeps -> what the store reads: a slice of that
        # value, or the value itself (``OutputSpec.stored_from``).
        self.window_stores = {}
        # Each view no pass writes, which the passes reading it read from
        # the buffer of the value it regroups -> ``(that value, the views
        # from it in order)`` (``_read_views_in_place``).
        self.view_reads = {}

    def tiling_key(self, tiling):
        """What the list of ``tiling`` depends on."""
        return tiling

    def tile(self, tiling):
        """``tiling`` as a :class:`Tile`."""
        raise NotImplementedError

    def drafts(self, tile):
        """The kernel's passes under ``tile``, before buffers."""
        raise NotImplementedError

    def axis_multiples(self, extents, windowed=()):
        """The multiple each axis's tile takes so no value's block is cut:
        a dim holding one element per block of its axis (a block scale) or
        several per step of it (a head split into its features) fixes the
        tile to whole blocks, and a group norm's channels are cut in whole
        groups (``group_norm_groups``).  A dim holding a digit of its axis
        (``AxisDigit``) sets none: each tiling is checked to be a box of the
        split dims (``digit_tile``).  The kernel input a padded load reads
        (``load_moves``) sets none: the load clips each block to it, and the
        moved value it pads sets them; nor does a cat's piece, a run of the
        joined dim the cat's planner places.

        Args:
            extents: Each axis's untiled extent.
            windowed: The values read through a sliding window, whose
                extents along an axis say nothing of its blocks.
        """
        multiples = [1] * len(extents)
        for axis in self.whole_axes:
            multiples[axis] = extents[axis]
        padded = {
            move.source
            for move in self.load_moves.values()
            if move.pad is not None
        }
        pieces = self._runs()
        for value, value_axes in self.axes.items():
            if value in windowed or value in padded or value in pieces:
                continue
            shape = self.kernel.shapes[value]
            for size, axis in zip(shape, value_axes):
                if axis is None or size == 1 or isinstance(axis, AxisDigit):
                    continue
                block = extents[axis] // math.gcd(size, extents[axis])
                multiples[axis] = math.lcm(multiples[axis], block)
        for op in self.kernel.ops:
            if op_name(op) != "group_norm":
                continue
            source = op.args[0]
            group, _ = group_norm_groups(op, self.kernel.shapes[source])
            axis = self.axes[source][CHANNEL_DIM]
            if axis is not None:
                multiples[axis] = math.lcm(multiples[axis], group)
        return multiples

    # ------------------------------------------------------------------
    # Tiles and specs
    # ------------------------------------------------------------------

    def beside_guards(self, chain, tile):
        """On which grid steps does ``chain``, a chain of ops beside a
        matrix op (``matrix_op_sides``), run?  Once per tile of the values
        it makes and reads: on the last step along the grid dims of the
        axes none of them follows (the output features, for a chain on the
        activation's tiles).  Its results' tiles are complete, and stored,
        on those steps only (``OutputSpec.guards``)."""
        followed = followed_axes(self.kernel, chain, self.axes)
        repeating = [
            grid_dim
            for axis in range(len(tile.extents))
            if axis not in followed
            for grid_dim, _ in entry_steps(tile.grid_dims[axis], 1, tile.grid)
            if tile.grid[grid_dim] > 1
        ]
        if not repeating:
            return ()
        return reduction_rounds(repeating, tile).last

    @staticmethod
    def carry_outside_loads(cat, windows, candidates):
        """Have passes among ``candidates`` load the pieces of ``cat`` from
        outside the kernel into their windows of its buffer
        (``Draft.loads``): the first candidate, and each later one that
        runs on a step no earlier carrier runs on (a split reduction's
        later rounds), so every step that reads the cat loads its pieces.

        Args:
            cat: The cat whose buffer the pieces are loaded into.
            windows: ``(piece, (offsets, sizes))`` of each outside piece.
            candidates: The passes, in order, that may carry the loads:
                the backend picks them (those that read the cat, or touch
                its buffer).
        """
        carriers = []
        for draft in candidates:
            if not any(
                guards_imply(draft.guards, carrier.guards)
                for carrier in carriers
            ):
                carriers.append(draft)
        for carrier in carriers:
            for piece, window in windows:
                carrier.loads.append((piece, cat, window))

    def tile_of(self, value, tile):
        """The tile of kernel ``value`` under ``tile``.  A cat's piece
        (``_runs``) holds a run of the joined dim: the whole run when the
        tile holds the joined dim whole, else one tile of it; a digit of
        the run takes its tile within that (``_run_digit_tile``)."""
        axis, length, _ = self._run_entries().get(value, (None, None, None))
        what = getattr(value, "name", "a value")
        if axis is None:
            return tile_shape(
                self.kernel.shapes[value],
                self.axes[value],
                tile.extents,
                tile.sizes,
                what,
            )
        entries = self.axes[value]
        runs = [entry_axis(entry) == axis for entry in entries]
        held = tile_shape(
            [
                1 if run else size
                for run, size in zip(runs, self.kernel.shapes[value])
            ],
            entries,
            tile.extents,
            tile.sizes,
            what,
        )
        whole = tile.sizes[axis] == tile.extents[axis]
        sizes = []
        for run, size, part, entry in zip(
            runs, self.kernel.shapes[value], held, entries
        ):
            if not run:
                sizes.append(part)
            elif isinstance(entry, AxisDigit):
                sizes.append(self._run_digit_tile(size, entry, tile, what)[0])
            elif whole:
                sizes.append(size)
            else:
                sizes.append(min(size, self._run_tile(length, axis, tile)))
        return tuple(sizes)

    @staticmethod
    def _run_tile(length, axis, tile):
        """How many elements of a run's dim one tile of ``axis`` holds: the
        axis's tile, scaled to a dim of ``length`` cut from the axis (a
        head's features one element of it), or as is for ``None``.

        Raises:
            CannotFuse: The tile cuts one element of such a dim.
        """
        if length is None:
            return tile.sizes[axis]
        held, cut = divmod(tile.sizes[axis] * length, tile.extents[axis])
        if cut:
            raise CannotFuse(
                f"a tile of {tile.sizes[axis]} along an axis of "
                f"{tile.extents[axis]} cuts a block of a run ({length} "
                "along it)"
            )
        return held

    def _run_digit_tile(self, size, digit, tile, what):
        """``digit_tile`` of a dim of ``size`` holding digit ``digit`` of a
        run of its loop axis (``_runs``): the run, ``digit.extent`` long,
        cut in the axis's tiles, or held whole when no longer than one."""
        held = min(digit.extent, tile.sizes[digit.axis])
        return digit_tile(size, digit, digit.extent, held, what)

    def _runs(self):
        """Each value holding a run of a loop axis (``_run_entries``) ->
        that axis."""
        return {
            value: axis for value, (axis, _, _) in self._run_entries().items()
        }

    def _run_entries(self):
        """Each value holding a run of a loop axis -> ``(axis, length,
        slice)``.

        A run is held by each cat's piece, and the input its load moves
        into it (``load_moves``); by each kernel result that is a unit-step
        slice or a view of one (a store of a window, ``moving_window``),
        with the views between; and, when the backend reads them
        (``reads_moving_windows``), by each unit-step slice of a computed
        value shorter than it, and each value an op links to such a run
        along a dim of the run's axis and length (the ops on the slice, an
        input they read alongside it).  Its dim holds a run of the axis, or
        a digit of one (``AxisDigit``), not one element per block of it.
        ``length`` is the length of the dim a slice cuts the run from, whose
        elements may each be several of the axis (a head's features);
        ``None`` for a cat's piece, whose dim counts the axis's elements.
        ``slice`` is the slice the run is cut by, ``None`` for a cat's
        piece."""
        if getattr(self, "_run_cache", None) is not None:
            return self._run_cache
        kernel = self.kernel
        runs = {}

        def sliced(window):
            """``(axis, length)`` of the run unit-step slice ``window`` cuts
            from what it slices, or ``None``."""
            if not is_window(window) or window_step(window) != 1:
                return None
            if not self.window_is_run(window):
                return None
            rank = len(kernel.shapes[window])
            dim = get_arg_value(window, 1, "dim", 0) % rank
            axes = self.axes.get(window.args[0])
            if axes is None or axes[dim] is None:
                return None
            return axes[dim], kernel.shapes[window.args[0]][dim]

        for result in kernel.results:
            chain = [result]
            while is_view(chain[-1]):
                chain.append(chain[-1].args[0])
            found = sliced(chain[-1])
            if found is not None:
                runs.update((value, (*found, chain[-1])) for value in chain)
        if self.reads_moving_windows:
            for op in kernel.ops:
                found = sliced(op)
                source = op.args[0] if is_window(op) else None
                if (
                    found is None
                    or not isinstance(source, Node)
                    or source.op == "placeholder"
                    or source in self.load_moves
                    or not isinstance(found[0], int)
                ):
                    continue
                dim = get_arg_value(op, 1, "dim", 0) % len(kernel.shapes[op])
                if kernel.shapes[op][dim] < found[1]:
                    self._link_run(op, dim, (*found, op), runs)
        for op in kernel.ops:
            if op_name(op) != "cat" or op not in self.axes:
                continue
            rank = len(kernel.shapes[op])
            axis = self.axes[op][get_arg_value(op, 1, "dim", 0) % rank]
            if axis is None:
                continue
            for piece in op.args[0]:
                while isinstance(piece, Node) and piece not in runs:
                    runs[piece] = (axis, None, None)
                    move = self.load_moves.get(piece)
                    piece = None if move is None else move.source
        self._run_cache = runs
        return runs

    def _link_run(self, window, dim, entry, runs):
        """Add to ``runs`` the ``entry`` of the run slice ``window`` cuts
        along ``dim``, for it and every value an op links to it: an operand
        or a reader of a value of the run, holding the run's axis along a
        dim of the run's length."""
        kernel = self.kernel
        axis = entry[0]
        size = kernel.shapes[window][dim]
        pending = [window]
        runs[window] = entry
        while pending:
            value = pending.pop()
            for other in (*value.all_input_nodes, *value.users):
                if other in runs or other not in self.axes:
                    continue
                shape = kernel.shapes.get(other)
                axes = self.axes[other] or ()
                if shape is not None and any(
                    a == axis and n == size for a, n in zip(axes, shape)
                ):
                    runs[other] = entry
                    pending.append(other)

    def window_is_run(self, window):
        """Whether ``window``, a unit-step slice a kernel result is or views,
        is stored as a moving window of the loop axis its dim follows
        (``_runs``): each tile holding the run of the axis the tile cuts.
        A backend's planner says no for a window its tiles hold otherwise
        (a part of a stacked linear whose tiles hold a share of each
        part); the default is yes."""
        return True

    def index_map(self, value, tile):
        """The grid dim each dim of ``value`` is stepped along; ``None``
        for a dim a step leaves in place: one that follows no axis, or
        holds a digit of an axis (``AxisDigit``) that the tile holds
        whole."""
        whole = self.digit_blocks(value, tile)[2]
        return tuple(
            None if axis is None or held else tile.grid_dims[entry_axis(axis)]
            for axis, held in zip(self.axes[value], whole)
        )

    def digit_blocks(self, value, tile):
        """How do the blocks of the dims of ``value`` that hold a digit of a
        loop axis (``AxisDigit``) move as the grid steps?

        Returns:
            ``(repeat, wrap, whole)``, one entry per dim of ``value``: the
            grid steps the dim's block holds still for and the block count
            its index starts again after (``digit_tile``), as
            ``InputSpec.repeat`` and ``InputSpec.wrap`` state them (each
            ``None`` when no dim repeats or wraps), and whether the tile
            holds a digit dim whole.
        """
        repeat, wrap, whole = [], [], []
        run_axis = self._runs().get(value)
        what = getattr(value, "name", "a value")
        for size, axis in zip(self.kernel.shapes[value], self.axes[value]):
            held = (size, 1, None)
            # The outermost digit of a run steps with the grid as the run
            # does, held whole or not.
            run_outermost = False
            if isinstance(axis, AxisDigit) and axis.axis == run_axis:
                held = self._run_digit_tile(size, axis, tile, what)
                run_outermost = axis.step * size == axis.extent
            elif isinstance(axis, AxisDigit) and size != 1:
                extent, sizes = tile.extents[axis.axis], tile.sizes[axis.axis]
                held = digit_tile(size, axis, extent, sizes, what)
            repeat.append(held[1])
            wrap.append(held[2])
            whole.append(
                isinstance(axis, AxisDigit)
                and held[0] == size
                and not run_outermost
            )
        return (
            tuple(repeat) if any(count != 1 for count in repeat) else None,
            tuple(wrap) if any(count is not None for count in wrap) else None,
            tuple(whole),
        )

    def input_spec(self, placeholder, tile):
        """The ``InputSpec`` of kernel input ``placeholder``, or of the
        piece of an input it stands for (``KernelGraph.input_pieces``)."""
        kernel = self.kernel
        shape = kernel.shapes[placeholder]
        repeat, wrap, _ = self.digit_blocks(placeholder, tile)
        spec = InputSpec(
            self.tile_of(placeholder, tile),
            self.index_map(placeholder, tile),
            tuple(size == 1 for size in shape),
            repeat=repeat,
            wrap=wrap,
            name=kernel.names[placeholder],
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )
        if placeholder in kernel.input_pieces:
            whole, offsets = kernel.input_pieces[placeholder]
            spec.source = kernel.names[whole]
            spec.region = (tuple(offsets), tuple(shape), (1,) * len(shape))
        return spec

    def output_spec(self, value, tile):
        """The ``OutputSpec`` of kernel result ``value``, or of the piece
        of a result it is (``KernelGraph.result_pieces``).  A result whose
        store does the permutes behind it (``KernelGraph.stored_moves``)
        keeps the tile of ``value`` and is stored into the permuted
        value's DRAM tensor through the permutation."""
        kernel = self.kernel
        results = kernel.results
        position = results.index(value)
        move = kernel.stored_moves.get(value)
        repeat, wrap, _ = self.digit_blocks(value, tile)
        spec = OutputSpec(
            kernel.shapes[value] if move is None else move.shape,
            self.tile_of(value, tile),
            self.index_map(value, tile),
            kernel.dtypes[value],
            name=self.made_name(
                "out" if len(results) == 1 else f"out{position}"
            ),
            result=position,
            logical_dtype=kernel.logical[value],
            permutation=None if move is None else move.permutation,
            repeat=repeat,
            wrap=wrap,
        )
        if value in kernel.result_pieces:
            spec.result, spec.offsets, spec.whole = kernel.result_pieces[value]
        return spec

    def made_name(self, wanted, made=()):
        """What does the kernel call a buffer it makes itself?

        ``wanted``, with underscores appended while a kernel input or one
        of the buffers ``made`` so far holds the name: an input is named by
        the graph, so a made buffer gives way, and no two buffers of a
        kernel share a name.
        """
        taken = set(self.kernel.names.values()) | {spec.name for spec in made}
        name = wanted
        while name in taken:
            name += "_"
        return name

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def _passes(self, drafts, tile):
        """``drafts`` as ``Pass``es: every value they keep given a buffer.

        A kernel input reads its input tile and a kernel result is written
        to its output tile.  Any other value a later pass reads is kept, in
        order of preference, in an output tile of its shape and element
        size, a scratch tile of them, or a new scratch tile.  It takes a
        tile another value holds only when the two do not live at once, a
        pass writing over a buffer only when it reads the whole of the old
        value, may run in place (``Draft.in_place``) and does not read the
        old value again after it starts writing (``Draft.rereads``).  An
        input tile is never written: a DMA loads it, and a tile held across
        grid steps is read again.  A value a result is stored from a window
        of (``window_stores``) holds a scratch tile to the end of the step,
        when the store reads it, and that pass carries the store.  A value
        no pass reads, which the builder stores after the passes (an
        outlier quantize's CSR), also holds its tile to the end of the step.
        A kernel input a pass loads into a window of a value's buffer
        (``Draft.loads``) takes no tile of its own unless a pass also reads
        it, which reads it from a load of its own; the load writes that
        buffer ahead of every pass of the step, so the value holds the
        buffer from the step's start; a value whose loads run only when its
        pieces' block changes (``_block_loads``) holds it across steps.  A
        view of ``view_reads`` takes no
        buffer either: each pass reading it reads the value it regroups
        (``_read_views_in_place``).

        Raises:
            CannotFuse: A result is stored from a window of a tile that is
                no scratch tile: the store reads a kernel input's or a
                result's tile, which is not built.
        """
        kernel = self.kernel
        self._read_views_in_place(drafts, tile)
        block_loads = self._block_loads(drafts, tile)
        # The kernel inputs a pass reads, whole or through a window of its
        # tile, and the slices the passes read.
        read, slices = set(), []
        for draft in drafts:
            for value in draft.reads:
                if (
                    not (isinstance(value, Node) and is_window(value))
                    or value in self.load_moves
                ):
                    read.add(value)
                    continue
                slices.append((draft, value))
                if self._windows_input_tile(value, tile):
                    read.add(value.args[0])
        buffers = {}
        for placeholder in kernel.inputs:
            if placeholder in kernel.whole or placeholder not in read:
                continue
            spec = self.spec_of_input(placeholder, tile)
            if spec is None:
                continue
            if self.reads_moving_windows:
                # An input of a run is loaded on the steps that hold it.
                guards = self.moving_guards(placeholder, tile)
                if guards:
                    spec = replace(spec, guards=guards)
            source = kernel.input_reads.get(placeholder)
            if source is not None:
                # A second read of an input is loaded from the input.
                spec = replace(spec, source=kernel.names[source])
            first = buffers.get(source)
            if first is not None and _stepped(
                replace(spec, name=first.name, source=None), tile.grid
            ) == _stepped(replace(first, source=None), tile.grid):
                # A second read that loads the input's own tiles at every
                # step shares its buffer: one load per (input, tile map).
                spec = first
            buffers[placeholder] = spec
        self._window_reads_of_whole_inputs(drafts, buffers, tile)
        # The last pass writing each value, whose steps a result's store
        # waits for (``store_guards``); a pass carrying loads into a
        # value's buffer (``Draft.loads``) writes it too, the only writer
        # of a cat whose pieces all come from outside the kernel.  The
        # carriers of a value's loads each load it whole, on steps no
        # earlier carrier runs on (a split reduction's first and later
        # rounds): the loads run on every step one of them runs on.
        # ``written_on``: the guards of the steps a value's last writes
        # run on.
        last_writer, written_on, carried = {}, {}, {}
        for index, draft in enumerate(drafts):
            for _, kept in draft.writes:
                last_writer[kept] = index
                written_on[kept] = draft.guards
            for _, kept, _ in draft.loads:
                last_writer[kept] = index
                carried.setdefault(kept, []).append(draft.guards)
                written_on[kept] = (
                    ()
                    if _hold_on_every_step(carried[kept], tile.grid)
                    else draft.guards
                )
        for result in kernel.results:
            spec = self.spec_of_output(result, tile)
            if spec is None:
                continue
            if result in written_on:
                guards = store_guards(spec, written_on[result], tile.grid)
                spec = replace(spec, guards=guards)
            buffers[result] = spec
        # A value loaded into a window of a cat's buffer holds no tile,
        # unless a pass also reads it.
        window_loaded = {
            piece for draft in drafts for piece, _, _ in draft.loads
        } - read
        buffers.update(
            (value, spec)
            for value, spec in self.fixed_buffers(tile).items()
            if value not in window_loaded
        )
        for draft, window in slices:
            if window.args[0].op == "placeholder":
                self._read_input_slice(draft, window, buffers, tile)
        _share_alike_loads(buffers)

        # Each result stored from a window -> the value it is a window of.
        stored_from = {
            result: source.args[0] if is_window(source) else source
            for result, source in self.window_stores.items()
        }
        holders = set(stored_from.values())

        written, last_read, first_read, windowed = {}, {}, {}, set()
        reading = {}
        # ``(pass index, value)`` of each value a load writes into its
        # buffer ahead of the pass, so that pass reads what the step wrote.
        loaded_ahead = set()
        for index, draft in enumerate(drafts):
            for _, kept, _ in draft.loads:
                if kept not in written:
                    written[kept] = index
                    loaded_ahead.add((index, kept))
            for _, kept in draft.writes:
                written.setdefault(kept, index)
            for value in draft.reads:
                # A slice of a computed value reads the value's buffer.
                sources = [value]
                if (draft, value) in slices and value not in buffers:
                    sources.append(value.args[0])
                    # A window of a result stored from a window of a kept
                    # value, or of a slice of it, reads that value's tile.
                    if value.args[0] in stored_from:
                        sources.append(stored_from[value.args[0]])
                    elif is_window(value.args[0]):
                        sources.append(value.args[0].args[0])
                for source in sources:
                    last_read[source] = index
                    first_read.setdefault(source, index)
                    reading.setdefault(source, []).append(index)
                if value in draft.windows:
                    windowed.add((index, value))
                if len(sources) > 1:
                    windowed.add((index, sources[1]))
        end = len(drafts)

        def fills_moving_window(value):
            """Whether the writer of ``value`` writes one window of its
            buffer per step, at an offset that moves with the grid (a
            split reduction's slot, an outlier quantize's ``nnz`` count),
            the rest of the buffer keeping what earlier steps wrote."""
            writer = written.get(value)
            if writer is None:
                return False
            offsets, _ = drafts[writer].windows.get(value, ((), ()))
            return any(isinstance(offset, tuple) for offset in offsets)

        def persists(value):
            """Whether a later grid step reads ``value``: its writer fills
            a window that moves with the grid (``fills_moving_window``),
            or a pass reads it at or ahead of its writer, or on a step its
            writer does not run on (its guards do not imply the
            writer's)."""
            writer = written.get(value)
            if writer is None:
                return False
            if fills_moving_window(value) or value in block_loads:
                return True
            ahead = (writer, value) in loaded_ahead
            return any(
                index < writer
                or (index == writer and not ahead)
                or not guards_imply(drafts[index].guards, drafts[writer].guards)
                for index in reading.get(value, ())
            )

        def span(value, start, stop):
            """The passes ``value`` holds its buffer over, from its first
            write to its last read: every pass of the step for a value a
            later step reads."""
            if persists(value):
                return 0, end
            return start, stop

        def held_from(value):
            """The pass from whose start ``value`` holds its buffer: its
            first writer, or -1, ahead of every pass, for a value a load
            writes, since a step issues its window loads before any of its
            passes runs."""
            writer = written.get(value, -1)
            return -1 if (writer, value) in loaded_ahead else writer

        # Each buffer's occupancy: ``(first write, last read)`` per value.
        held = {}

        def occupy(spec, value):
            start = held_from(value)
            stop = last_read.get(value, end)
            if value in kernel.results or value in holders:
                stop = end
            held.setdefault(spec.name, []).append((start, stop, value))

        for value, spec in buffers.items():
            occupy(spec, value)

        def overwrites(index, old):
            """Whether pass ``index`` may write over ``old``'s buffer: it
            runs in place, reads ``old`` whole and not again after it
            starts writing."""
            draft = drafts[index]
            return (
                draft.in_place
                and old not in draft.rereads
                and (index, old) not in windowed
            )

        def free_for(spec, value, start, stop):
            # A value block loads fill (``block_loads``) is never written
            # over: the later steps of its block read it without loading it
            # again.
            low, high = span(value, start, stop)
            for other_start, other_stop, other in held.get(spec.name, ()):
                other_low, other_high = span(other, other_start, other_stop)
                if other_high < low or high < other_low:
                    continue
                if (
                    other_stop == start
                    and overwrites(start, other)
                    and other not in block_loads
                ):
                    # The pass that writes the value writes over the old.
                    continue
                if (
                    stop == other_start
                    and overwrites(stop, value)
                    and value not in block_loads
                ):
                    # The pass that writes the next writes over the value.
                    continue
                return False
            return True

        # The values whose buffer is fixed before any is chosen: the kernel
        # inputs, the results and what the kernel's rule fixes.
        fixed = set(buffers)
        scratch = []
        for index, draft in enumerate(drafts):
            loaded = [kept for _, kept, _ in draft.loads]
            for kept in loaded + [kept for _, kept in draft.writes]:
                if kept in buffers:
                    continue
                shape, dtype, logical = self._kept_tile(kept, tile)
                bits = get_dtype_width(logical or dtype)
                start, stop = held_from(kept), last_read.get(kept, end)

                def fits(spec):
                    return (
                        tuple(spec.tile_sizes) == tuple(shape)
                        and spec.dtype == dtype
                        and get_dtype_width(spec.logical_dtype or spec.dtype)
                        == bits
                        and free_for(spec, kept, start, stop)
                    )

                outputs = [buffers[r] for r in kernel.results if r in buffers]
                if kept in holders:
                    # A result is stored from a window of it.
                    outputs = []
                # A value later steps read never moves to a stage twin
                # (``movable``): when a staged pass writes a result over it,
                # it takes a twin of the result's tile from the start, so
                # that pass reads the twin and writes the result.
                staged_over = []
                if (
                    persists(kept)
                    and stop < end
                    and self.stages_in_place(drafts[stop])
                    and overwrites(stop, kept)
                ):
                    staged_over = [
                        s
                        for s in outputs
                        if any(first == stop for first, _, _ in held[s.name])
                    ]
                    outputs = [s for s in outputs if s not in staged_over]
                chosen = next((s for s in outputs + scratch if fits(s)), None)
                if chosen is None:
                    name = getattr(kept, "name", None)
                    if not isinstance(kept, Token):
                        name = f"s{len(scratch) + 1}"
                    chosen = ScratchSpec(
                        tuple(shape),
                        dtype,
                        name=self.made_name(name, scratch),
                        logical_dtype=logical,
                        staging_of=(
                            staged_over[0].name if staged_over else None
                        ),
                    )
                    scratch.append(chosen)
                buffers[kept] = chosen
                occupy(chosen, kept)

        def movable(value):
            """Whether ``value`` may move to another tile than the one it
            was given: its buffer is not fixed, and it is written and read
            within one grid step, no result being stored from it."""
            return (
                value not in fixed
                and value not in holders
                and value not in block_loads
            )

        self._stage_in_place(
            drafts, held, buffers, scratch, overwrites, movable
        )

        def written_each_step_before_read(value):
            """Whether every step writes ``value`` before any pass reads
            it: its first writer runs on every step and writes the whole
            value, not one window of it (``fills_moving_window``), and no
            pass at or ahead of it reads the value an earlier step left."""
            writer = written.get(value)
            return (
                writer is not None
                and value not in block_loads
                and not drafts[writer].guards
                and not fills_moving_window(value)
                and (
                    first_read.get(value, end) > writer
                    or (writer, value) in loaded_ahead
                )
            )

        # A scratch tile's blocks: a new one every grid step when each
        # value it holds is written and read within one step, else those
        # of the values a later step reads, when they agree.  The block of
        # one that changes every step follows the flattened index of every
        # grid dim; a grid of one step has none.
        every_step = (tuple(range(len(tile.grid))) or None,)
        for spec in scratch:
            values = [
                value for value, held_in in buffers.items() if held_in is spec
            ]
            kept = [v for v in values if not written_each_step_before_read(v)]
            maps = {self.kept_index_map(v, tile) for v in kept}
            repeat = None
            blocks = [block_loads[v] for v in kept if v in block_loads]
            if blocks:
                # A cat its pieces' loads fill once per block of theirs,
                # which it holds alone (``persists``).
                (dim, steps), rest = blocks[0], (None,) * (len(spec.shape) - 1)
                index_map = (dim,) + rest
                repeat = (steps,) + (1,) * len(rest)
            elif not kept:
                index_map = every_step + (None,) * (len(spec.shape) - 1)
            elif len(maps) == 1:
                index_map = maps.pop()
            else:
                index_map = None
            mapped = replace(spec, index_map=index_map, repeat=repeat)
            for value in values:
                buffers[value] = mapped
        for draft, window in slices:
            # A slice of a computed value: each pass reading it reads a
            # window of the value's buffer, or of the tile the value is a
            # stored window of.
            source = window.args[0]
            if source.op == "placeholder":
                continue
            if source in stored_from and is_window(self.window_stores[source]):
                self._read_window_of_window(
                    draft, window, source, stored_from[source], buffers, tile
                )
            elif (
                source not in buffers
                and is_window(source)
                and source.args[0] in buffers
            ):
                self._read_window_of_window(
                    draft, window, source, source.args[0], buffers, tile
                )
            else:
                self._read_window(draft, window, source, buffers, tile)
        stores = {}
        for result, source in self.window_stores.items():
            kept = stored_from[result]
            holder = buffers.get(kept)
            if isinstance(holder, OutputSpec):
                # A value stored twice: the result renames another result's
                # whole tile and is stored with it at each of its stores.
                self._check_shared_store(result, source, holder, tile)
            elif not isinstance(holder, ScratchSpec):
                raise CannotFuse(
                    f"{kernel.node.name}: a result renames a window of the "
                    f"tile of {getattr(kept, 'name', kept)}, which is no "
                    "scratch tile; a store from a kernel input's tile is "
                    "not built",
                    not_built=True,
                )
            moving = None
            if is_window(source):
                moving = self.moving_window(source, kept, tile)
            if moving is None:
                offsets, sizes = self.stored_window(result, source, tile)
            else:
                offsets = (0,) * len(holder.shape)
                sizes = self.tile_of(kept, tile)
            writer = last_writer[kept]
            spec = self.spec_of_output(result, tile)
            guards = store_guards(spec, written_on[kept], tile.grid)
            inside = last = None
            if moving is not None:
                # Each tile inside the slice is stored whole, the slice's
                # start back along the result dim that holds it.
                dim, start, inside, last = moving
                if math.prod(spec.tile_sizes) != math.prod(sizes):
                    raise CannotFuse(
                        f"{result.name}: its tile {spec.tile_sizes} is no "
                        f"regroup of the tile {tuple(sizes)} of "
                        f"{getattr(kept, 'name', kept)} it would be stored "
                        "from; such a store is not built",
                        not_built=True,
                    )
                tiled, back = self._slice_start(result, kept, dim, start)
                position = tiled
                if spec.permutation is not None:
                    position = spec.permutation[position]
                shift = list(spec.offsets or (0,) * len(spec.shape))
                shift[position] -= back
                # The tiles walk the sliced value's run up to the slice's
                # end; the result's tensor is the slice.
                walked = list(spec.shape)
                walked[position] += back
                spec = replace(
                    spec,
                    shape=tuple(walked),
                    offsets=tuple(shift),
                    whole=spec.whole or tuple(spec.shape),
                )
            if moving is None or inside is not None:
                stores.setdefault(writer, []).append(
                    replace(
                        spec,
                        stored_from=Window(holder, offsets, tuple(sizes)),
                        guards=tuple(guards) + (inside or ()),
                    )
                )
            if last is not None:
                # The tile the slice ends in stores its run up to the end,
                # at the whole tiles' pitch.
                end_guard, run = last
                clipped_sizes = list(sizes)
                clipped_sizes[dim] = run
                clipped_tile = list(spec.tile_sizes)
                clipped_tile[tiled], left = divmod(
                    clipped_tile[tiled] * run, sizes[dim]
                )
                if left:
                    raise CannotFuse(
                        f"{result.name} regroups the slice's last "
                        f"{run} elements into no whole rows; their store "
                        "is not built",
                        not_built=True,
                    )
                stores.setdefault(writer, []).append(
                    replace(
                        spec,
                        name=self.made_name(f"{spec.name}_end"),
                        tile_sizes=tuple(clipped_tile),
                        strides=spec.strides or spec.tile_sizes,
                        stored_from=Window(
                            holder, offsets, tuple(clipped_sizes)
                        ),
                        guards=tuple(guards) + (end_guard,),
                    )
                )
        return tuple(
            self._pass(
                draft,
                buffers,
                tile,
                stores.get(index, ()),
                self._load_guards(draft, block_loads, tile),
            )
            for index, draft in enumerate(drafts)
        )

    def _block_loads(self, drafts, tile):
        """The values whose window loads (``Draft.loads``) run only on the
        first step of each block of their pieces (``window_block``), so a
        block is loaded once, as a tile load is, not on every step that
        reads it: ``{value: (grid dim, repeat)}``.

        A pass's loads qualify when it runs on every step, no other pass
        loads or writes a value it loads, so each buffer holds what the
        loads put there until the pieces' block changes, and that block
        comes round at a fixed period of more than one step.  A block that
        changes on every step saves no load, and its buffer, written and
        read within the step, may then be shared.
        """
        carriers, written = {}, set()
        for draft in drafts:
            written.update(kept for _, kept in draft.writes)
            for _, kept, _ in draft.loads:
                carriers.setdefault(kept, set()).add(id(draft))
        blocks = {}
        for draft in drafts:
            filled = {kept for _, kept, _ in draft.loads}
            if (
                not filled
                or draft.guards
                or filled & written
                or any(carriers[kept] != {id(draft)} for kept in filled)
            ):
                continue
            specs = [
                self._loaded_spec(placeholder, tile)
                for placeholder, _, _ in draft.loads
            ]
            block = window_block(specs, tile.grid)
            if block is None:
                continue
            dim, repeat = block
            inner = tile.grid if dim is None else tile.grid[dim + 1 :]
            if repeat * math.prod(inner) > 1:
                blocks.update(dict.fromkeys(filled, block))
        return blocks

    def _load_guards(self, draft, block_loads, tile):
        """``Pass.load_guards`` of ``draft``: the first step of each block
        of what its loads fill (``block_start_guards``) when they are in
        ``block_loads``; else ``None``."""
        if not draft.loads:
            return None
        _, kept, _ = draft.loads[0]
        if kept not in block_loads:
            return None
        return block_start_guards(block_loads[kept], tile.grid)

    def stored_window(self, result, source, tile):
        """``(offsets, sizes)`` of the window of the kept tile that kernel
        result ``result`` is stored from (``window_stores``), ``source``
        being what the store reads: a slice's window of the value it slices,
        or the whole tile of the value itself."""
        if is_window(source):
            offsets, sizes, _ = self.slice_window(source, source.args[0], tile)
            return offsets, sizes
        sizes = self.tile_of(source, tile)
        return (0,) * len(sizes), sizes

    def _check_shared_store(self, result, source, holder, tile):
        """Check that kernel result ``result``, a rename of ``source``, the
        value or a window of it another result's tile ``holder`` keeps, can
        be stored from that tile at each of its stores: the two results'
        tiles move on the same grid dims, so each finishes on the same
        steps.

        Raises:
            CannotFuse: It does not hold; a store from another result's
                tile on other steps is not built.
        """
        mine = self.output_spec(result, tile)
        stepped = [
            {
                g
                for entry in spec.index_map
                for g, _ in entry_steps(entry, 1, tile.grid)
                if tile.grid[g] > 1
            }
            for spec in (mine, holder)
        ]
        if stepped[0] != stepped[1]:
            raise CannotFuse(
                f"{self.kernel.node.name}: {result.name} renames "
                f"{getattr(source, 'name', source)}, of another result's "
                "tile stepped on other grid dims; storing it from that tile "
                "is not built",
                not_built=True,
            )

    def _read_views_in_place(self, drafts, tile):
        """Have each draft reading a view of ``view_reads`` read the value
        it regroups instead, the views at the head of the draft's steps.

        A view that only regroups its source names the same elements in the
        same order, and a tile of it is a tile of the source in another
        shape: the dims a view merges or splits hold whole the axes inside
        them (``view_axes``).  So a pass reads the view where the source is
        kept.  ``drafts`` are updated in place.

        A slice, read through a window of another value's buffer, is read
        so when the view regroups only the sliced dim and the dims after
        it (``_regroups_from_sliced_dim``).

        Raises:
            CannotFuse: The view's tile holds other elements than its
                source's on this tiling (the search takes another), or the
                source is a slice and the view regroups dims ahead of its
                sliced dim, whose reading is not built.
        """
        for view, (source, _) in self.view_reads.items():
            if is_window(source) and not _regroups_from_sliced_dim(
                source, self.kernel.shapes[source], self.kernel.shapes[view]
            ):
                raise CannotFuse(
                    f"{view.name} regroups {source.name}, a slice read "
                    "through a window of another buffer, ahead of its sliced "
                    "dim; reading such a regrouped window is not built",
                    not_built=True,
                )
            sizes = self.tile_of(view, tile)
            kept = self.tile_of(source, tile)
            if math.prod(sizes) != math.prod(kept):
                raise CannotFuse(
                    f"a tile {sizes} of {view.name} is no tile {kept} of "
                    f"{source.name}, which it views, regrouped"
                )
        for draft in drafts:
            viewed = [v for v in draft.reads if v in self.view_reads]
            if not viewed:
                continue
            head = []
            for view in viewed:
                _, views = self.view_reads[view]
                head += [op for op in views if op not in head]
            draft.steps[:0] = head
            reads = []
            for value in draft.reads:
                if value in self.view_reads:
                    value = self.view_reads[value][0]
                if value not in reads:
                    reads.append(value)
            draft.reads = reads
            draft.rereads = tuple(
                self.view_reads[v][0] if v in self.view_reads else v
                for v in draft.rereads
            )

    def _window_reads_of_whole_inputs(self, drafts, buffers, tile):
        """Have every read of a kernel input that another read of it holds
        whole read a window of that tile, which is loaded once, instead of
        loading its own tiles: one read's tile is the whole input, and the
        other's block at each step is a fixed run of it
        (``_window_in_whole``).  ``buffers`` and each reading draft's
        ``windows`` are updated in place."""
        kernel = self.kernel
        reads_of = {}
        for value in buffers:
            if isinstance(value, Node) and value.op == "placeholder":
                source = kernel.input_reads.get(value, value)
                reads_of.setdefault(source, []).append(value)
        windows = {}
        for source, reads in reads_of.items():
            shape = tuple(kernel.shapes[source])
            whole = next(
                (
                    buffers[read]
                    for read in reads
                    if _plain(buffers[read])
                    and tuple(buffers[read].tile_sizes) == shape
                ),
                None,
            )
            if whole is None:
                continue
            for read in reads:
                spec = buffers[read]
                if spec is whole:
                    continue
                offsets = _window_in_whole(spec, whole, shape)
                if offsets is None:
                    continue
                buffers[read] = whole
                windows[read] = (offsets, tuple(spec.tile_sizes))
        for draft in drafts:
            for value in draft.reads:
                if value in windows:
                    draft.windows[value] = windows[value]

    def stages_in_place(self, draft):
        """Does pass ``draft`` write a value over the one it reads in
        another tile than the one it reads (``_stage_in_place``)?  A
        backend says so for a unit that reads and writes the scratchpad
        through one port per bank; none does by default."""
        return False

    def _stage_in_place(
        self, drafts, held, buffers, scratch, overwrites, movable
    ):
        """Have each pass the backend stages (``stages_in_place``) write
        another tile than the one it reads.

        A run of values in one buffer, each written over the one before by
        the pass that last reads it, alternates between the buffer and a
        twin scratch tile of its shape (ping-pong staging), the run's last
        value keeping the buffer.  The twin names the buffer it alternates
        with (``ScratchSpec.staging_of``), so a placement may keep the two
        in separate banks.  A value that may not move (``movable``) keeps
        its buffer, the pass writing it over its operand in place, and the
        alternation restarts from it.

        Args:
            drafts: The kernel's passes.
            held: Each buffer's ``(first write, last read, value)`` entries.
            buffers: Each value's buffer, updated in place.
            scratch: The scratch tiles, the twins appended.
            overwrites: ``overwrites(index, value)``: whether pass ``index``
                may write over ``value``'s buffer.
            movable: ``movable(value)``: whether ``value`` may change tile.
        """
        specs = {spec.name: spec for spec in buffers.values()}
        for name, entries in held.items():
            ordered = sorted(entries, key=lambda entry: entry[0])
            twin = None
            # Whether the value after the one looked at went to the twin.
            later_on_twin = False
            for position in range(len(ordered) - 2, -1, -1):
                _, stop, value = ordered[position]
                writer = ordered[position + 1][0]
                written_over = (
                    stop == writer
                    and overwrites(writer, value)
                    and self.stages_in_place(drafts[writer])
                )
                if not written_over or later_on_twin or not movable(value):
                    later_on_twin = False
                    continue
                if twin is None:
                    spec = specs[name]
                    twin = ScratchSpec(
                        tuple(spec.tile_sizes),
                        spec.dtype,
                        name=self.made_name(f"{name}_stage", scratch),
                        logical_dtype=spec.logical_dtype,
                        staging_of=name,
                    )
                    scratch.append(twin)
                buffers[value] = twin
                later_on_twin = True

    def kept_index_map(self, value, tile):
        """The ``index_map`` of the tile a pass keeps ``value`` in for a
        later step: a kernel value's (``index_map``), a token's from the
        axes its planner recorded (``token_axes``), ``None`` for a token
        with none."""
        if value in self.axes:
            return self.index_map(value, tile)
        axes = self.token_axes.get(value)
        if axes is None:
            return None
        return tuple(
            (
                tuple(
                    grid_dim
                    for a in axis
                    for grid_dim, _ in entry_steps(
                        tile.grid_dims[a], 1, tile.grid
                    )
                )
                if isinstance(axis, tuple)
                else None if axis is None else tile.grid_dims[axis]
            )
            for axis in axes
        )

    def _windows_input_tile(self, window, tile):
        """Whether the slice ``window`` of a kernel input is read as a
        window of the input's tile: the tile holds the sliced dim whole.
        Otherwise the slice is a load of its own run of the input."""
        source = window.args[0]
        if source.op != "placeholder" or source in self.kernel.whole:
            return False
        rank = len(self.kernel.shapes[source])
        dim = get_arg_value(window, 1, "dim", 0) % rank
        axis = self.axes[source][dim]
        return axis is None or tile.count(axis) == 1

    def _read_input_slice(self, draft, window, buffers, tile):
        """Record how ``draft`` reads ``window``, a slice of a kernel input:
        through a window of the input's tile when the tile holds the sliced
        dim whole, else as a load of the slice's own run of the input, cut
        to the slice's tiles (``InputSpec.region``).

        Raises:
            CannotFuse: A strided slice along a dim the tile cuts, whose
                load is not built; the search takes another tiling.
        """
        source = window.args[0]
        if self._windows_input_tile(window, tile):
            self._read_window(draft, window, source, buffers, tile)
            return
        if window_step(window) != 1:
            raise CannotFuse(
                f"{window.name} is a strided slice of kernel input "
                f"{source.name} along a dim the tile cuts; a load of a "
                "strided run is not built",
                not_built=True,
            )
        kernel = self.kernel
        shape = kernel.shapes[window]
        rank = len(shape)
        offsets = [0] * rank
        dim = get_arg_value(window, 1, "dim", 0) % rank
        offsets[dim] = window_start(window, kernel.shapes[source][dim])
        # A second read of an input is loaded from the input.
        loaded_from = kernel.input_reads.get(source, source)
        buffers[window] = InputSpec(
            self.tile_of(window, tile),
            self.index_map(window, tile),
            tuple(size == 1 for size in shape),
            name=self.made_name(f"{kernel.names[source]}_{window.name}"),
            dtype=kernel.dtypes[window],
            logical_dtype=kernel.logical[window],
            source=kernel.names[loaded_from],
            region=(tuple(offsets), tuple(shape), (1,) * len(shape)),
        )

    def _read_window(self, draft, window, source, buffers, tile):
        """Record that ``draft`` reads ``window``, a slice of ``source``, as
        a window of the buffer ``source`` is held in: a kernel input's tile,
        or the tile a pass kept a computed value in (``slice_window``).

        Raises:
            CannotFuse: ``source`` is held in no buffer of the kernel: it
                is itself a window no pass reads (a slice of a slice),
                whose offsets into the buffer it views are not built.
        """
        if source not in buffers:
            raise CannotFuse(
                f"{window.name} is a window of {source.name}, which no "
                "buffer of the kernel holds; a window of a window is not "
                "built",
                not_built=True,
            )
        buffers[window] = buffers[source]
        draft.windows[window] = self.slice_window(window, source, tile)

    def _read_window_of_window(
        self, draft, window, source, kept, buffers, tile
    ):
        """Record that ``draft`` reads ``window``, a slice of ``source``,
        which holds no tile of its own -- a kernel result stored from a
        window of ``kept``'s tile (``window_stores``), or a slice of
        ``kept`` -- as the window of ``kept``'s buffer the two slices
        compose to.

        Raises:
            CannotFuse: ``source`` is a view of such a window, which
                regroups its dims: reading a slice of it is not built.
        """
        if not is_window(source):
            raise CannotFuse(
                f"{window.name} slices {source.name}, a view of a window of "
                f"{getattr(kept, 'name', kept)}; reading a slice of a "
                "regrouped window is not built",
                not_built=True,
            )
        outer, _, outer_steps = self.slice_window(source, kept, tile)
        offsets, sizes, steps = self.slice_window(window, source, tile)
        buffers[window] = buffers[kept]
        draft.windows[window] = (
            tuple(o + i * s for o, i, s in zip(outer, offsets, outer_steps)),
            sizes,
            tuple(s * t for s, t in zip(outer_steps, steps)),
        )

    def moving_window(self, window, source, tile):
        """How a tile that cuts the dim ``window``, a unit-step slice of
        ``source``, slices holds runs of it: ``(dim, start, guards, end)``,
        the sliced dim, the slice's start, the ``Pass.guards`` of the steps
        whose tile lies inside the slice, each tile then holding a run of
        it whole (``None`` when none does), and for a slice ending inside
        a tile ``(guard, run)``, the guard of the step of that tile and the
        slice's elements in it (else ``None``).  ``None`` when the tile
        holds that dim whole, or the slice starts inside a tile.
        """
        rank = len(self.kernel.shapes[source])
        dim = get_arg_value(window, 1, "dim", 0) % rank
        axis = self.axes[source][dim]
        if axis is None or tile.count(axis) == 1 or window_step(window) != 1:
            return None
        grid_dim = tile.grid_dims[axis]
        # A tile's elements of the sliced dim, which may each be several of
        # the axis (a head's features).
        size = self.tile_of(source, tile)[dim]
        start = window_start(window, self.kernel.shapes[source][dim])
        end = start + self.kernel.shapes[window][dim]
        if not isinstance(grid_dim, int) or start % size:
            return None
        guards = []
        if start:
            guards.append((grid_dim, start // size - 1, operator.gt))
        if end // size < tile.grid[grid_dim]:
            guards.append((grid_dim, end // size, operator.lt))
        inside = tuple(guards) if end // size > start // size else None
        last = None
        if end % size:
            last = ((grid_dim, end // size, operator.eq), end % size)
        return dim, start, inside, last

    def _slice_start(self, result, kept, dim, start):
        """Where kernel result ``result``, a unit-step slice of ``kept``
        along ``dim`` from ``start`` or a view of one (``moving_window``),
        holds the slice's start: ``(position, count)``, the result dim that
        holds the sliced dim, or its outermost digit (``AxisDigit``), and
        ``start`` in that dim's elements.

        Raises:
            CannotFuse: No result dim holds the sliced dim or its outermost
                digit, or ``start`` is no whole number of that digit's
                elements; such a store is not built.
        """
        axis = self.axes[kept][dim]
        shape = self.kernel.shapes[result]
        for position, entry in enumerate(self.axes[result]):
            step = 1 if entry == axis else None
            if (
                isinstance(entry, AxisDigit)
                and entry.axis == axis
                and entry.step * shape[position] == entry.extent
            ):
                step = entry.step
            if step is not None and start % step == 0:
                return position, start // step
        raise CannotFuse(
            f"{result.name} regroups a slice of "
            f"{getattr(kept, 'name', kept)} from {start} along a dim it "
            "holds no whole elements of; storing it from tiles that move "
            "with the grid is not built",
            not_built=True,
        )

    def slice_window(self, window, source, tile):
        """Where in the tile of ``source`` is its slice ``window``?

        Returns:
            ``(offsets, sizes, steps)``: the slice's start in the tile, its
            tile and the elements between two it reads, per dim.

        A tile cutting the sliced dim of a computed value holds a run of a
        slice its tiles start and end on (``moving_guards``) on the steps
        whose tile lies inside it, where the window is the whole tile along
        that dim, when the backend reads such windows
        (``reads_moving_windows``).

        Raises:
            CannotFuse: The tile cuts the sliced dim otherwise: a window
                that moves with the grid, which is not built; the search
                takes another tiling.
        """
        rank = len(self.kernel.shapes[source])
        dim = get_arg_value(window, 1, "dim", 0) % rank
        axis = self.axes[source][dim]
        offsets, steps = [0] * rank, [1] * rank
        steps[dim] = window_step(window)
        if axis is not None and tile.count(axis) > 1:
            if not self.reads_moving_windows or window not in self._runs():
                raise CannotFuse(
                    f"a tile of {tile.sizes[axis]} cuts the dim "
                    f"{getattr(source, 'name', source)} is sliced along; a "
                    "window that moves with the grid is not built",
                    not_built=True,
                )
            # Raises unless the slice starts and ends on the tiles.
            self.moving_guards(window, tile)
            return tuple(offsets), self.tile_of(window, tile), tuple(steps)
        offsets[dim] = window_start(window, self.kernel.shapes[source][dim])
        return tuple(offsets), self.tile_of(window, tile), tuple(steps)

    def moving_guards(self, value, tile):
        """On which grid steps is ``value``, a value of the run a slice of
        a computed value cuts (``_run_entries``), held in a tile?  On
        those whose tile lies inside the slice when the tile cuts the
        sliced dim (``moving_window``); ``()`` when it holds the dim whole
        or ``value`` is no such run.

        Raises:
            CannotFuse: The tile cuts the sliced dim and the slice does not
                start and end on its tiles: a step whose tile holds a part
                of the slice reads no whole tile, which is not built.
        """
        axis, _, window = self._run_entries().get(value, (None, None, None))
        if window is None or tile.count(entry_axis(axis)) == 1:
            return ()
        source = window.args[0]
        moving = self.moving_window(window, source, tile)
        if moving is None or moving[2] is None or moving[3] is not None:
            raise CannotFuse(
                f"a tile of {tile.sizes[entry_axis(axis)]} cuts the dim "
                f"{source.name} is sliced along, and {window.name} does not "
                "start and end on its tiles; reading a window that moves "
                "with the grid from a part of a tile is not built",
                not_built=True,
            )
        if moving[1]:
            # The run's values would take their tiles from the slice's
            # start on, a grid index shifted back by it.
            raise CannotFuse(
                f"{window.name} starts {moving[1]} into {source.name}; "
                "reading a window that moves with the grid from past its "
                "first tile is not built",
                not_built=True,
            )
        return moving[2]

    def _guard_moving_reads(self, drafts, tile):
        """Have each of ``drafts`` that computes on a run a slice of a
        computed value cuts, which the tile cuts (``moving_guards``), run
        on the steps whose tile lies inside the slice alone: it reads,
        computes or writes a value of the run.

        Raises:
            CannotFuse: A pass touches values of runs held on different
                steps, or a value of the run's axis that is no run, which
                every step holds: such a pass is not built.
        """
        if not self.reads_moving_windows:
            return
        runs = self._run_entries()
        for draft in drafts:
            touched = [
                step.source if isinstance(step, Call) else step
                for step in draft.steps
            ]
            touched += draft.reads
            touched += [value for pair in draft.writes for value in pair]
            touched = [
                value
                for value in dict.fromkeys(touched)
                if isinstance(value, Node) and value in self.axes
            ]
            found = {self.moving_guards(value, tile) for value in touched}
            found.discard(())
            if not found:
                continue
            if len(found) > 1:
                raise CannotFuse(
                    "a pass reads runs that move with the grid on different "
                    "steps; such a pass is not built",
                    not_built=True,
                )
            (guards,) = found
            moving = {entry_axis(runs[v][0]) for v in touched if v in runs}
            for value in touched:
                if value in runs:
                    continue
                if any(
                    entry is not None and entry_axis(entry) in moving
                    for entry in self.axes[value] or ()
                ):
                    raise CannotFuse(
                        f"a pass computes on a run that moves with the grid "
                        f"and on {value.name}, which every step holds; such a "
                        "pass is not built",
                        not_built=True,
                    )
            draft.guards = tuple(draft.guards) + tuple(
                guard for guard in guards if guard not in draft.guards
            )

    def _kept_tile(self, value, tile):
        """``(shape, dtype, stored dtype)`` of the tile a kept ``value``
        needs."""
        if isinstance(value, Token):
            shape, dtype = self._row_shapes[value]
            return shape, dtype, None
        kernel = self.kernel
        return (
            self.tile_of(value, tile),
            kernel.dtypes[value],
            kernel.logical[value],
        )

    def spec_of_input(self, placeholder, tile):
        """The buffer kernel input ``placeholder`` is loaded into; ``None``
        for an input no pass reads as a tile."""
        return self.input_spec(placeholder, tile)

    def load_move_spec(self, value, tile):
        """The ``InputSpec`` of the tile of ``value``, a kernel input moved
        by its load (``load_moves``): one strided read of the input through
        the move's view of it, permutation, window and pad
        (``composed_load``); a piece of an input
        (``KernelGraph.input_pieces``) from its run of the input.  When a
        dim of the value merges dims of that read, or the value adds or
        drops dims of one element, the load lands the tile in the read's
        dims (``InputSpec.landed``), which the value names regrouped
        (``_landed_tile``).  A dim the moves repeat ``r`` times is read by
        block index, one input element per tile, the grid stepping ``r``
        tiles over each (``InputSpec.repeat``).  A dim holding a digit of
        its axis (``AxisDigit``, a head of a batch of images x heads) is
        read by its own block index, the axis's block index held for
        ``repeat`` steps and started again after ``wrap`` blocks
        (``digit_blocks``).

        Raises:
            CannotFuse: A tile of several elements along a repeated dim,
                which several repeats of one element would fill: a load
                replicating them is not built, and the search takes another
                tiling.  Or a load that cuts a digit dim and also repeats
                a dim or pads the digit dim, which is not built.
        """
        kernel = self.kernel
        move = self.load_moves[value]
        source = self._loaded_from(move)
        region, source_shape = move.region, move.source_shape
        if source in kernel.input_pieces:
            # A piece of an input is loaded from its run of the input.
            source, start = kernel.input_pieces[source]
            region, source_shape = _piece_window(
                move, kernel.shapes[move.source], kernel.shapes[source], start
            )
        order, sizes, index_map, shape, digit_repeat, wrap = self._landed_tile(
            value, move, tile
        )
        permutation, pad, bounds, repeats = (
            move.permutation,
            move.pad,
            move.bounds,
            move.repeat,
        )
        if order is not None:
            # The landed dims in the tile's order.
            permutation = tuple(
                (permutation or range(len(order)))[d] for d in order
            )
            if permutation == tuple(sorted(permutation)):
                permutation = None
            pad, bounds, repeats = (
                None if values is None else tuple(values[d] for d in order)
                for values in (pad, bounds, repeats)
            )
        cut = [
            count != 1 or blocks is not None
            for count, blocks in zip(
                digit_repeat or (1,) * len(shape), wrap or (None,) * len(shape)
            )
        ]
        # A padded dim reads less of the input than its length, or from
        # before it.
        padded = pad is not None and any(
            is_cut and (low or bound != size)
            for is_cut, low, bound, size in zip(cut, pad, bounds, shape)
        )
        if repeats is not None:
            # A tile that cuts a digit dim reads its repeats by replicating
            # them too, so no block index repeats.
            repeats, region = self._replicated(
                move, permutation, value, sizes, repeats, region, any(cut)
            )
        if any(cut) and (repeats is not None or padded):
            raise CannotFuse(
                f"a tile of {value.name} cuts a dim a view split, on a load "
                "that also repeats a dim or pads that dim; one load doing "
                "both is not built",
                not_built=True,
            )
        spec = InputSpec(
            sizes,
            index_map,
            tuple(size == 1 for size in shape),
            pad=pad,
            pad_value=None if pad is None else move.pad_value,
            bounds=bounds,
            permutation=permutation,
            region=region,
            repeat=repeats or digit_repeat,
            wrap=wrap,
            name=self.load_move_name(value),
            dtype=kernel.dtypes[move.source],
            logical_dtype=kernel.logical[move.source],
            source=kernel.names[source],
            source_shape=source_shape,
        )
        if move.pieces is None:
            return spec
        return InputSpec(
            self.tile_of(value, tile),
            self.index_map(value, tile),
            tuple(size == 1 for size in kernel.shapes[value]),
            name=spec.name,
            dtype=spec.dtype,
            logical_dtype=spec.logical_dtype,
            source=spec.source,
            landed=spec,
        )

    def _landed_tile(self, value, move, tile):
        """``(order, sizes, index_map, shape, repeat, wrap)`` of the tile the
        load of ``value`` (``move``) lands: ``order`` the landed dims
        (``LoadMove.pieces``) in the tile's order, ``None`` when they are the
        value's, and per dim in that order its tile, grid dim, length,
        repeat and wrap.  A landed dim a dim of the value holds whole takes
        that dim's tile; a part of a value dim, the digit of the dim's axis
        it holds (``AxisDigit``, ``digit_tile``); a landed dim whose parts
        several value dims hold, the box their tiles make, its block the
        parts' blocks flattened; a dim of one element a view dropped, whole.
        The landed dims the tile cuts follow the value's order of their
        parts, the others keep their place.

        Raises:
            CannotFuse: The parts of a landed dim the tile holds are no box
                of it, lie apart in the value's tile, or step by digits; one
                load landing that is not built.
        """
        sizes = self.tile_of(value, tile)
        index_map = self.index_map(value, tile)
        repeat, wrap, _ = self.digit_blocks(value, tile)
        shape = self.kernel.shapes[value]
        if move.pieces is None:
            return None, sizes, index_map, shape, repeat, wrap
        repeat = repeat or (1,) * len(shape)
        wrap = wrap or (None,) * len(shape)
        rank = len(move.source_shape or self.kernel.shapes[move.source])
        # The dims of a view that ends no landed part are held whole.
        if any(
            size != full and (not group or group[0][2] == 0)
            for size, full, group in zip(sizes, shape, move.pieces)
        ):
            raise CannotFuse(
                f"a tile {tuple(sizes)} of {value.name} cuts a dim of a view "
                "whose dims end no part of the dims the load lands; one load "
                "landing it is not built",
                not_built=True,
            )
        # Each landed dim's parts: ``(length, step, tile, grid dim, repeat,
        # wrap)``; and the landed dims of the parts the tile holds more
        # than one element of, in the value's order.
        parts, seen, last = [[] for _ in range(rank)], [], {}
        for dim, group in enumerate(move.pieces):
            entry = self.axes[value][dim]
            inner = math.prod(length for _, length, _ in group)
            for landed, length, step in group:
                inner //= length
                row = (sizes[dim], index_map[dim], repeat[dim], wrap[dim])
                if len(group) == 1:
                    # A whole dim of the value, as long as the value's.
                    length = shape[dim]
                elif entry is None or step == 0:
                    row = (length, None, 1, None)
                else:
                    axis = entry_axis(entry)
                    digit = AxisDigit(axis, shape[dim], inner)
                    if isinstance(entry, AxisDigit):
                        digit = AxisDigit(
                            axis, entry.extent, entry.step * inner
                        )
                    held, count, blocks = digit_tile(
                        length,
                        digit,
                        tile.extents[axis],
                        tile.sizes[axis],
                        value.name,
                    )
                    grid_dim = None if held == length else tile.grid_dims[axis]
                    row = (held, grid_dim, count, blocks)
                parts[landed].append((length, step) + row)
                if row[0] == 1:
                    continue
                if step >= last.get(landed, math.inf):
                    seen.append(None)
                seen.append(landed)
                last[landed] = step
        ranked = list(dict.fromkeys(seen))
        runs = [d for d, after in zip(seen, seen[1:] + [-1]) if d != after]
        if None in seen or len(runs) != len(ranked):
            raise CannotFuse(
                f"on a tile of {tuple(sizes)}, {value.name} holds parts of "
                "one landed dim apart; one load landing that is not built",
                not_built=True,
            )
        rows = []
        for found in parts:
            if len(found) < 2:
                # A dim of one element a view dropped, or one part.
                part = found[0] if found else (1, 1, 1, None, 1, None)
                rows.append(part[2:] + part[:1])
                continue
            found.sort(key=lambda part: -part[1])
            lengths = [part[0] for part in found]
            tiles = [part[2] for part in found]
            cut = next((i for i, size in enumerate(tiles) if size != 1), 0)
            grid_dims = [p[3] for p in found[: cut + 1] if p[3] is not None]
            if (
                tiles[cut + 1 :] != lengths[cut + 1 :]
                or any(part[4] != 1 or part[5] for part in found)
                or any(not isinstance(g, int) for g in grid_dims)
            ):
                raise CannotFuse(
                    f"on a tile of {tuple(sizes)}, {value.name} holds parts "
                    "of a landed dim that are no box of it or step by "
                    "digits; one load landing that is not built",
                    not_built=True,
                )
            grid_dim = tuple(grid_dims) if len(grid_dims) > 1 else None
            if len(grid_dims) == 1:
                grid_dim = grid_dims[0]
            held = tiles[cut] * math.prod(lengths[cut + 1 :])
            rows.append((held, grid_dim, 1, None, math.prod(lengths)))
        cut_in_order = iter(ranked)
        order = [next(cut_in_order) if d in ranked else d for d in range(rank)]
        sizes, index_map, repeat, wrap, shape = zip(*(rows[d] for d in order))
        return (
            order,
            sizes,
            index_map,
            shape,
            None if all(count == 1 for count in repeat) else repeat,
            None if all(blocks is None for blocks in wrap) else wrap,
        )

    def _replicated(self, move, order, value, sizes, repeat, region, every):
        """``(repeat, region)`` of the load ``move``, a repeat of each
        input dim of one element whose tile of ``sizes`` holds several of
        its repeats (or any, when ``every``) read by the load instead: the
        element read ``count`` times at a step of 0 (``region``; a DMA level
        of source stride 0, ``soc/emitter/DMAModel.h`` ``dma_level_t``), so
        the tile lands its repeats and no block index repeats along the dim.
        ``repeat`` is ``None`` once no dim repeats so.

        Raises:
            CannotFuse: Such a tile along a repeat of an input dim longer
                than one element, or on a load that also pads, which is not
                built.
        """
        shape = move.source_shape or self.kernel.shapes[move.source]
        order = order or tuple(range(len(sizes)))
        replicated = [
            index
            for index, (size, count) in enumerate(zip(sizes, repeat))
            if count != 1 and (size != 1 or every)
        ]
        if not replicated:
            return repeat, region
        if move.pad is not None or any(
            shape[order[index]] != 1 for index in replicated
        ):
            if every:
                return repeat, region
            index = replicated[0]
            raise CannotFuse(
                f"a tile of {sizes[index]} along a dim {value.name} repeats "
                f"{repeat[index]} times holds several repeats of one "
                "element of a dim longer than one, or on a load that pads; a "
                "load replicating them is not built",
                not_built=True,
            )
        if region is None:
            region = ((0,) * len(shape), tuple(shape), (1,) * len(shape))
        starts, counts, steps = map(list, region)
        repeat = list(repeat)
        for index in replicated:
            counts[order[index]], steps[order[index]] = repeat[index], 0
            repeat[index] = 1
        region = (tuple(starts), tuple(counts), tuple(steps))
        if all(count == 1 for count in repeat):
            return None, region
        return tuple(repeat), region

    def _loaded_from(self, move):
        """The kernel input ``move``'s load reads: a second read of an input
        is loaded from the input."""
        return self.kernel.input_reads.get(move.source, move.source)

    def load_move_name(self, value):
        """The name of the buffer the load moving ``value`` lands its tiles
        in (``load_move_spec``): the input's name and the value's."""
        source = self._loaded_from(self.load_moves[value])
        return self.made_name(f"{self.kernel.names[source]}_{value.name}")

    def spec_of_output(self, result, tile):
        """The buffer kernel result ``result`` is stored from; ``None``
        for a result the shared loop does not store."""
        return self.output_spec(result, tile)

    def fixed_buffers(self, tile):
        """``{value: spec}`` of the values whose buffer the kernel's own
        rule fixes: each value a kernel input's load moves
        (``load_move_spec``), and what a backend's planner adds."""
        return {
            value: self.load_move_spec(value, tile) for value in self.load_moves
        }

    def _entry(self, value, draft, buffers):
        """What a pass names ``value``'s buffer by: its spec, or the
        window of it ``draft`` reads or writes."""
        spec = buffers[value]
        if value in draft.windows:
            return Window(spec, *map(tuple, draft.windows[value]))
        return spec

    def _pass(self, draft, buffers, tile, stores, load_guards):
        """``draft`` as a ``Pass`` that carries the ``OutputSpec``s of
        ``stores``, the results stored from a window of what it writes, and
        runs its window loads on the steps ``load_guards`` names
        (``Pass.load_guards``)."""
        kernel = self.kernel
        graph = PassGraph()
        for value in draft.reads:
            entry = self._entry(value, draft, buffers)
            spec = entry.spec if isinstance(entry, Window) else entry
            graph.read(value, entry, spec.name)

        def bind_whole(arguments):
            """Read the kernel inputs passed whole that ``arguments``
            name."""
            for argument in arguments:
                if isinstance(argument, (list, tuple)):
                    bind_whole(argument)
                elif (
                    isinstance(argument, Node)
                    and argument in kernel.whole
                    and argument not in graph.env
                ):
                    position = kernel.inputs.index(argument)
                    graph.read(argument, position, kernel.names[argument])

        for step in draft.steps:
            if isinstance(step, Call):
                bind_whole(step.args)
                bind_whole(step.kwargs.values())
                called = graph.call(step.target, *step.args, **step.kwargs)
                if step.source is not None:
                    called.meta = dict(step.source.meta)
                graph.env[step.value] = called
                continue
            bind_whole(step.args)
            bind_whole(step.kwargs.values())
            restated = self.restate(step, tile)
            if restated is None:
                graph.copy(step)
            else:
                graph.copy(step, *restated)
            for item in kernel.values_of(step):
                if item is not step:
                    graph.copy(item)
        return graph.finish(
            [value for value, _ in draft.writes],
            [self._entry(kept, draft, buffers) for _, kept in draft.writes],
            units=draft.units,
            guards=draft.guards,
            scratch=tuple(draft.regions),
            stores=stores,
            loads=tuple(
                (
                    self._loaded_spec(placeholder, tile),
                    Window(buffers[kept], *map(tuple, window)),
                )
                for placeholder, kept, window in draft.loads
            ),
            load_guards=load_guards,
        )

    def _loaded_spec(self, placeholder, tile):
        """The ``InputSpec`` of kernel input ``placeholder``'s tile that a
        load copies into a window (``Draft.loads``): a second read of an
        input (``KernelGraph.input_reads``) is loaded from the input.

        The spec is the plain ``input_spec`` of a placeholder only the cat
        reads, or the ``load_move_spec`` of a piece its load moves, and the
        load (``pipeline._kernel_function``) copies one block of it per
        step at its element offsets, its repeats and broadcasts read by
        ``block_address``, through the spec's permutation, region, pad and
        landed view; a planner whose ``spec_of_input`` gave a loaded piece
        a stride or a copy of its own must extend that load.
        """
        if placeholder in self.load_moves:
            return self._window_load_move_spec(placeholder, tile)
        spec = self.spec_of_input(placeholder, tile)
        source = self.kernel.input_reads.get(placeholder)
        if source is not None:
            spec = replace(spec, source=self.kernel.names[source])
        return spec

    def _window_load_move_spec(self, value, tile):
        """The ``load_move_spec`` of ``value``, a cat's piece its load
        moves, loaded into its window of the cat's buffer: the same block
        of its input on every step that loads it.

        Raises:
            CannotFuse: The tile cuts a dim the load pads, whose blocks
                each move another part of the input: a window load moving
                that is not built.
        """
        spec = self.load_move_spec(value, tile)
        if spec.pad is None:
            return spec
        shape = self.kernel.shapes[value]
        repeat = spec.repeat or (1,) * len(shape)
        if spec.landed is not None or any(
            size != full and (low or bound * count != full)
            for size, full, low, bound, count in zip(
                spec.tile_sizes, shape, spec.pad, spec.bounds, repeat
            )
        ):
            raise CannotFuse(
                f"a tile of {value.name}, a cat's piece its load pads, cuts "
                "a padded dim or is landed through views; a window load "
                "moving another part of its input per block is not built",
                not_built=True,
            )
        return spec

    def moves_elements(self, op, tile):
        """Whether a ``permute`` / ``transpose`` ``op`` reorders the
        elements of its tile: it takes a dim of its source's tile longer
        than one element out of order (``moved_dims``)."""
        sizes = self.tile_of(op.args[0], tile)
        return bool(moved_dims(permutation(op, len(sizes)), sizes))

    def restate(self, op, tile):
        """``(args, kwargs[, target])`` of kernel ``op`` on a tile, or
        ``None`` when the tile changes none: a view names its result's
        shape, a permute that only moves dims of one element is spelled
        as the view it is, and a group norm and a depthwise conv count the
        groups their tile holds."""
        name = op_name(op)
        if name in ("view", "reshape", "expand"):
            return (op.args[0], list(self.tile_of(op, tile))), {}
        if name in PERMUTE_OP_NAMES and not self.moves_elements(op, tile):
            return (op.args[0], list(self.tile_of(op, tile))), {}, _VIEW
        if name == "group_norm":
            source = op.args[0]
            group, _ = group_norm_groups(op, self.kernel.shapes[source])
            channels = self.tile_of(source, tile)[CHANNEL_DIM]
            args, kwargs = list(op.args), dict(op.kwargs)
            if len(args) > 1:
                args[1] = channels // group
            else:
                kwargs["num_groups"] = channels // group
            return tuple(args), kwargs
        if is_windowed_depthwise_conv(op, self.kernel.shapes):
            # One group per channel of the tile.
            channels = self.tile_of(op.args[0], tile)[conv_channel_dim(op)]
            args, kwargs = list(op.args), dict(op.kwargs)
            if len(args) > CONV_GROUPS_ARG:
                args[CONV_GROUPS_ARG] = channels
            else:
                kwargs["groups"] = channels
            return tuple(args), kwargs
        return None


def pool_window(pool, shapes):
    """``(kernel, stride, padding, dilation)`` pairs of 2-D pool ``pool``
    over its rows and columns; an adaptive pool's window and stride are its
    input over its output.

    Args:
        pool: The pool.
        shapes: Each value's untiled shape (``KernelGraph.shapes``).
    """
    dims = NCHW_TO_NHWC if pool.target in NHWC_OP_VARIANTS.values() else None
    if "adaptive" in op_name(pool):
        in_h, in_w = unproject(shapes[pool.args[0]], dims)[2:]
        out_h, out_w = unproject(shapes[pool], dims)[2:]
        window = (in_h // out_h, in_w // out_w)
        return window, window, (0, 0), (1, 1)
    window = _pair(get_arg_value(pool, 1, "kernel_size"))
    stride = get_arg_value(pool, 2, "stride", [])
    stride = _pair(stride) if stride else window
    padding = _pair(get_arg_value(pool, 3, "padding", 0))
    dilation = (1, 1)
    if "max_pool" in op_name(pool):
        dilation = _pair(get_arg_value(pool, 4, "dilation", 1))
    return window, stride, padding, dilation


# The windowed pools the grid search cuts, and those it keeps whole in
# their rows and columns.
_WINDOWED_POOLS = frozenset({"max_pool2d"})


class PoolPassPlanner(PassPlanner):
    """The tiles of a kernel a 2-D pool opens: the pool's pass runs first
    and every other op in later passes; a backend's subclass adds its
    ``drafts``.  A max pool's grid is ``(N, H_out, W_out, C)``, an adaptive
    average pool's ``(N, C)``; any other pool is one tile.

    Attributes:
        pool: The pool.
        later_ops: The kernel's other ops, in order.
        nhwc: It reads its feature map channels-last.
        extents: ``(batch, output rows, output columns, channels)``.
    """

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        ops = kernel.ops
        # A kernel with its cat moved to the results (``split_at_cat``)
        # may compute a piece that does not read the pool ahead of it.
        self.pool = next(op for op in ops if is_pooling(op))
        pool = self.pool
        self.later_ops = [op for op in ops if op is not pool]
        self.nhwc = pool.target in NHWC_OP_VARIANTS.values()
        dims = NCHW_TO_NHWC if self.nhwc else None
        batch, channels, out_h, out_w = unproject(kernel.shapes[pool], dims)
        self.extents = (batch, out_h, out_w, channels)
        # The axes: batch, output rows, output columns, channels.
        logical = (0, 3, 1, 2)
        self.axes[pool] = tuple(project(logical, dims))
        self.axes[pool.args[0]] = self.axes[pool]
        assign_axes(kernel, self.later_ops, self.axes, self.whole_axes)

    def grid_limits(self, lanes):
        """What the grid search may cut the kernel into: ``pool_limits`` of
        the extents' own multiples.

        Args:
            lanes: The grid space's lanes; unused here, a backend's
                subclass may cut channels by them.
        """
        return self.pool_limits(
            self.axis_multiples(self.extents, (self.pool.args[0],))
        )

    def pool_limits(self, multiples):
        """A windowed pool is cut along every dim, channels first; an
        adaptive one along batch and channels; any other is one tile.

        Args:
            multiples: Per dim of ``extents``, the multiple a tile holds.
        """
        batch, out_h, out_w, channels = self.extents
        name = op_name(self.pool)
        if name in _WINDOWED_POOLS:
            return GridLimits(
                self.extents, tuple(multiples), (None,), (3, 0, 1, 2)
            )
        if "adaptive" in name:
            return GridLimits(
                (batch, channels),
                (multiples[0], multiples[3]),
                (None,),
                (1, 0),
            )
        return GridLimits(self.extents, tuple(multiples), (0,))

    def tile(self, tiling):
        batch, out_h, out_w, channels = self.extents
        if len(tiling.tile_sizes) == 2:
            tile_b, tile_c = tiling.tile_sizes
            sizes = (tile_b, out_h, out_w, tile_c)
            grid_dims = (0, None, None, 1)
        else:
            sizes = tuple(tiling.tile_sizes)
            grid_dims = (0, 1, 2, 3)
        return Tile(self.extents, sizes, grid_dims, tuple(tiling.grid))

    def spec_of_input(self, placeholder, tile):
        if placeholder is not self.pool.args[0]:
            return self.input_spec(placeholder, tile)
        # The pool's input is the halo its output tile reads, padded on
        # load.
        kernel = self.kernel
        (k_h, k_w), (s_h, s_w), (p_h, p_w), (d_h, d_w) = pool_window(
            self.pool, kernel.shapes
        )
        tile_b, tile_h, tile_w, tile_c = tile.sizes
        halo_h = (tile_h - 1) * s_h + d_h * (k_h - 1) + 1
        halo_w = (tile_w - 1) * s_w + d_w * (k_w - 1) + 1
        dims = NCHW_TO_NHWC if self.nhwc else None
        if "adaptive" in op_name(self.pool):
            # Its tile holds the rows and columns whole, and its windows
            # need not cover the input evenly: it reads the whole input.
            halo_h, halo_w = unproject(kernel.shapes[placeholder], dims)[2:]
        grid_dims = tuple(tile.grid_dims[axis] for axis in (0, 3, 1, 2))
        is_max = "max_pool" in op_name(self.pool)
        return InputSpec(
            project((tile_b, tile_c, halo_h, halo_w), dims),
            project(grid_dims, dims),
            (False,) * 4,
            strides=project((tile_b, tile_c, tile_h * s_h, tile_w * s_w), dims),
            pad=project((0, 0, p_h, p_w), dims),
            pad_value=float("-inf") if is_max else 0.0,
            bounds=tuple(kernel.shapes[placeholder]),
            name=kernel.names[placeholder],
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )

    def restate(self, op, tile):
        if op is not self.pool or "adaptive" in op_name(op):
            return super().restate(op, tile)
        # The padding is in the halo's load.
        arguments = list(op.args)
        while len(arguments) < 4:
            arguments.append(None)
        window, stride, _, _ = pool_window(self.pool, self.kernel.shapes)
        arguments[1], arguments[2] = list(window), list(stride)
        arguments[3] = [0, 0]
        return tuple(arguments), dict(op.kwargs)


def _regroups_from_sliced_dim(window, shape, view_shape):
    """Whether ``view_shape`` regroups a slice ``window`` of ``shape`` only
    from the sliced dim on: the dims ahead of it stay, so each run the
    window cuts off a row of its buffer, contiguous with the whole dims
    after the sliced one, holds whole runs of the view."""
    dim = get_arg_value(window, 1, "dim", 0) % len(shape)
    shape, view_shape = tuple(shape), tuple(view_shape)
    return (
        len(view_shape) > dim
        and view_shape[:dim] == shape[:dim]
        and math.prod(view_shape[dim:]) == math.prod(shape[dim:])
    )
