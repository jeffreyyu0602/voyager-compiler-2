"""Trainium's pass lists: how a kernel splits into instructions.

A pass is one instruction -- an elementwise op, a row op (a norm, a
softmax), a reduction, a ``quantize_mx``, or a chain of ops one NKI
instruction computes (``forms.FORMS``) --
writing its result to an SBUF tile the next pass reads; a view or a
relayout computes nothing and goes with the instruction that reads or
writes it.  ``TrainiumPlanner`` holds that rule and the scratch regions
the writer computes each instruction in.  The planners of a kernel of
vector ops and of one a max pool opens are in ``vector.py``, that of a
kernel around a matmul in ``gemm.py``.
"""

import functools
import math

import torch

from voyager_compiler.codegen.iteration_space import AddressMap
from voyager_compiler.codegen.node_info import (
    PERMUTE_OP_NAMES,
    SOFTMAX_OPS,
    VIEW_OP_NAMES,
    get_dtype_width,
    group_norm_groups,
    is_global_pool,
    is_nop,
    is_reduction,
    is_window,
    op_name,
    permutation,
    reduced_dims,
    swaps_last_two_dims,
)
from voyager_compiler.codegen.tiling import (
    CannotFuse,
    Draft,
    PassPlanner,
    ScratchSpec,
)
from voyager_compiler.shape_prop import get_arg_value

from ..forms import FORMS
from .record import LOAD_MOVE, KernelPlan
from ..hardware import (
    LOCAL,
    PARTITIONS,
    ROW_OPS,
    SELECTS,
    SRAM,
    STAGED_TRANSPOSES,
    ACCUMULATORS,
    computes,
    extents,
    half_bank_blocks,
    op_engines,
    row_partition,
    rows_cols,
    row_groups,
    select_k,
    sums_rows,
)
from ..ops import RMS_NORM_KMAJOR
from .chunks import (
    F32,
    chain_ops,
    chain_tiles,
    group_ops,
    group_tiles,
    scalar_column_tiles,
    scratch_regions,
    select_tiles,
)

# The op group the writer names an instruction's scratch regions by.
OP_GROUP = "op"
# The 128-row blocks of a K-major RMS norm's tile ScalarE squares in one
# instruction.
SQUARE_BLOCKS = 8


# The views a transpose on TensorE reads its input through when they leave
# the last two dims as they are (``_leading_views``): a GQA attention's
# repeat of a key or value head.
LEADING_VIEW_NAMES = ("unsqueeze", "expand", "reshape", "view")


def _take_read(op, waiting):
    """``(read, rest)``: the ops of ``waiting`` (relayouts waiting for an
    instruction, in order) that ``op`` reads, directly or through one
    another, in order, and the others."""
    wanted, read = set(op.all_input_nodes), []
    for relayout in reversed(waiting):
        if relayout in wanted:
            read.insert(0, relayout)
            wanted |= set(relayout.all_input_nodes)
    return read, [w for w in waiting if w not in read]


def _leading_views(swap, ahead):
    """The ops of ``ahead`` that make the chain of views ``swap`` reads its
    input through, each keeping the last two dims of its input (a GQA
    repeat of heads), in order; the chain stops at the first other op."""
    chain = []
    node = swap.args[0]
    while node in ahead and op_name(node) in LEADING_VIEW_NAMES:
        source = node.args[0]
        before = tuple(source.value.shape)
        after = tuple(node.value.shape)
        if len(before) < 2 or before[-2:] != after[-2:]:
            break
        chain.insert(0, node)
        node = source
    return chain


def _padded_dims(op):
    """The dims of its input ``op`` pads, when it is a ``constant_pad_nd``;
    none for another op."""
    if op_name(op) != "constant_pad_nd":
        return []
    rank = len(op.args[0].value.shape)
    pad = list(op.args[1])
    return [
        rank - 1 - i // 2 for i in range(0, len(pad), 2) if pad[i] or pad[i + 1]
    ]


def _relays(op):
    """Whether ``op`` moves its input's elements to new positions and
    computes nothing, inside a pass: a view or a permute, and not a swap of
    the last two dims, which TensorE runs as a pass of its own."""
    return (
        op.op == "call_function"
        and op_name(op) in VIEW_OP_NAMES | PERMUTE_OP_NAMES
        and not swaps_last_two_dims(op)
    )


def _reduces_across_rows(op, shape):
    """Whether reduction ``op`` of a tile in rows of ``shape`` reduces
    elements of several rows, which lie on other partitions, in a way no
    Trainium pass builds: over a dim longer than 1 other than the last, and
    neither every row into one (``sums_rows``) nor groups of rows
    (``row_groups``), both TensorE's.  A global pool's feature map lies
    with its channels on the partitions instead."""
    if not is_reduction(op) or is_global_pool(op):
        return False
    rank = len(shape)
    across = [
        d for d in reduced_dims(op, rank) if d != rank - 1 and shape[d] > 1
    ]
    if not across or sums_rows(op, shape):
        return False
    return row_groups(op, shape) is None


@functools.lru_cache(maxsize=None)
def crosses_partitions(shape, steps):
    """Whether relaying a value of ``shape`` through ``steps`` -- each
    ``("view", shape)`` or ``("permute", order)`` -- puts an element on
    another partition than the one it was on, the value and its relayout
    each laid out as the writer lays a box: its rows (``rows_cols``)
    on the partitions (``row_partition``).

    Read off the relayout's address map (``AddressMap``), never its
    elements: each digit of the result's dims reads either the value's rows
    or its last dim, so an element's row in the value and in the result
    each add up one row step per digit, and the element stays on its
    partition exactly when every digit's two row steps land on the same
    partition.  A view that cuts the rows and the last dim at no common
    boundary (``[2, 3]`` as ``[3, 2]``) is taken to cross.
    """
    if not shape:
        return False
    cols = shape[-1]
    # The rows read at consecutive strides, so the digits of the leading
    # dims merge into one row count; the last dim's sit below a gap, so no
    # digit reads both.
    row_stride = 2 * cols
    strides = [
        row_stride * rows_cols(shape[d + 1 :])[0] for d in range(len(shape))
    ]
    strides[-1] = 1
    relayout = AddressMap(
        tuple(((size, stride),) for size, stride in zip(shape, strides))
    )
    try:
        for kind, argument in steps:
            if kind == "view":
                relayout = relayout.reshape(argument)
            else:
                relayout = relayout.permute(argument)
    except ValueError:
        return True
    result_shape = relayout.shape
    for position, digits in enumerate(relayout.dims):
        weight = 1
        for radix, stride in reversed(digits):
            if radix == 1:
                continue
            source_row = stride // row_stride
            row = 0
            if position < len(result_shape) - 1:
                row = weight * rows_cols(result_shape[position + 1 :])[0]
            if row_partition(source_row) != row_partition(row):
                return True
            weight *= radix
    return False


def _beneath_views(value):
    """The value ``value`` views, beneath every view between; ``value``
    itself when it is no view."""
    while isinstance(value, torch.fx.Node) and is_nop(value):
        value = value.args[0]
    return value


def rms_norm_kmajor_tiles(hidden, dtype, cols, free, post):
    """The tiles the writer computes a K-major RMS norm over ``hidden``
    rows of ``dtype`` in (``KernelWriter.rms_norm_kmajor``), on a tile
    ``cols`` wide ``free`` columns at a time (a matmul's moving free size),
    its result read by the chain of FX ops ``post`` if any: a ones
    tile and the PSUM banks its sums land in, the weight's float32 columns,
    ``SQUARE_BLOCKS`` blocks' squares and the rstd, and the float32 result
    the chain after it reads, with that chain's."""
    blocks = math.ceil(hidden / PARTITIONS)
    tiles = {
        ("one", PARTITIONS, dtype, 1, SRAM),
        ("acc", free, F32, ACCUMULATORS, LOCAL),
        ("wc", blocks, F32, 1, SRAM),
        ("sq", SQUARE_BLOCKS * free, dtype, 2, SRAM),
        ("rq", free, F32, 2, SRAM),
    }
    if chain_ops(post):
        tiles.add(("rw", free, F32, 2, SRAM))
        for width in extents(cols, free):
            tiles |= chain_tiles(post, width)
    return tiles


def as_regions(regions):
    """Scratch ``regions`` (``scratch_regions``) as ``Draft.regions``: each
    keyed by the name the writer reads it under."""
    return tuple(
        (name, ScratchSpec(shape, dtype, slots, space, name=name))
        for name, shape, dtype, slots, space in regions
    )


class TrainiumPlanner(PassPlanner):
    """A Trainium kernel's pass list as a function of its tiling, and the
    record of what it decided under each (``plan``)."""

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        self._plans = {}

    def __call__(self, tiling):
        """``PassPlanner.__call__``: the passes of ``plan(tiling)``.

        Raises:
            CannotFuse: ``tiling`` has no list.
        """
        return self.plan(tiling).passes

    def plan(self, tiling):
        """The ``KernelPlan`` of ``tiling``: its pass list, made as
        ``PassPlanner.__call__`` makes it, and what the planner decided
        on the way (``record``), made once per tiling.

        Raises:
            CannotFuse: ``tiling`` has no list.
        """
        key = self.tiling_key(tiling)
        if key not in self._plans:
            self._begin()
            try:
                tile = self.tile(tiling)
                self._check_whole_axes(tile)
                drafts = self.drafts(tile)
                passes = self._passes(drafts, tile)
                self._check_results_are_written(passes, tile)
                self._plans[key] = self.record(drafts, passes, tile)
            except CannotFuse as refusal:
                self._plans[key] = refusal
        found = self._plans[key]
        if isinstance(found, CannotFuse):
            raise found
        return found

    def record(self, drafts, passes, tile):
        """The ``KernelPlan`` of ``passes``, made from ``drafts`` under
        ``tile``: each pass's instruction form (``Draft.stream``) and what
        each slice is (``slice_kinds``)."""
        position = {node: at for at, node in enumerate(self.kernel.graph.nodes)}
        return KernelPlan(
            passes=passes,
            grid=tuple(tile.grid),
            forms=tuple(
                None if draft.stream is None else draft.stream.name
                for draft in drafts
            ),
            slices={
                position[op]: kind for op, kind in self.slice_kinds.items()
            },
        )

    @functools.cached_property
    def slice_kinds(self):
        """Each slice of the kernel a load or a pass takes -> what it is
        (``record.LOAD_MOVE``, ...): here the slices a kernel input's load
        lands (``load_moves``); a planner adds the windows its passes read.
        A slice it leaves out would be an op of a pass, which no instruction
        computes (``TrainiumModel.select_instructions`` refuses it)."""
        return {
            node: LOAD_MOVE
            for move in self.load_moves.values()
            for node in move.nodes
            if op_name(node) == "slice"
        }

    def _passes(self, drafts, tile):
        """``PassPlanner._passes``, refusing a list with a pass that writes
        a value no op of it computes: a chain of data moves on a kernel
        input its loads do not fold in (``load_moves``), which the shared
        loop cannot run as a pass.  Fusion then leaves the moves on the
        host.

        Raises:
            CannotFuse: A pass writes a value only views of an input make.
        """
        passes = super()._passes(drafts, tile)
        for kernel_pass in passes:
            output = next(
                n for n in kernel_pass.graph.nodes if n.op == "output"
            )
            returned = output.args[0]
            if not isinstance(returned, (list, tuple)):
                returned = [returned]
            for item in returned:
                source = item
                while source.op == "call_function" and is_nop(source):
                    source = source.args[0]
                if source.op == "placeholder":
                    raise CannotFuse(
                        f"{item.name}: data moves on a kernel input its load "
                        "does not fold in",
                        not_built=True,
                    )
        return passes

    def moves_elements(self, op, tile):
        """``PassPlanner.moves_elements``, and a swap of the last two dims of
        a tile either of which is longer than one: its rows lie on the
        partitions, so a row it turns into a column (or back) lands on
        other partitions, which TensorE's transpose does."""
        if swaps_last_two_dims(op):
            sizes = self.tile_of(op.args[0], tile)
            if len(sizes) >= 2 and max(sizes[-2:]) > 1:
                return True
        return super().moves_elements(op, tile)

    @functools.cached_property
    def kernel_shapes(self):
        """Each kernel input's untiled shape, by buffer name."""
        kernel = self.kernel
        return {
            kernel.names[placeholder]: tuple(kernel.shapes[placeholder])
            for placeholder in kernel.inputs
        }

    def restate(self, op, tile):
        """``PassPlanner.restate``, refusing a permute that moves elements of
        its tile and, as written, moves more than two dims: a swap of two
        is the one relayout the writer re-maps a tile through.

        Raises:
            CannotFuse: A permute moving more than two dims of its tile.
        """
        if op_name(op) == "permute" and self.moves_elements(op, tile):
            # The writer re-maps a permute that, as written, swaps exactly
            # two dims.
            order = permutation(op, len(op.args[1]))
            if sum(source != d for d, source in enumerate(order)) != 2:
                raise CannotFuse(
                    "a permute of more than two dims of a tile", not_built=True
                )
        return super().restate(op, tile)

    def refuse_views_across_partitions(self, ops):
        """Refuse a chain of views and permutes among ``ops`` that moves
        elements across the partitions, which no Trainium pass does.

        Each value such a chain makes for an op to read, or for the kernel
        to return, is checked against the value the chain starts from
        (``crosses_partitions``), a chain of permutes alone too.  A
        returned value made from one row may cross: the writer holds it
        on one partition and its store
        moves the elements.  A swap of the last two dims is TensorE's.  A
        reduction of a value the kernel computes, which lies in rows, is
        refused when it reduces a dim other than the last in a way no pass
        builds (``_reduces_across_rows``): the kernel graph folds a view
        between two reductions into the second (a sum of row sums regrouped
        into columns), which then reduces values of several partitions.

        Args:
            ops: The kernel's ops that run on chip, in graph order: not the
                views a load folds in.

        Raises:
            CannotFuse: A chain holding a view moves elements across the
                partitions, or a reduction of a computed value reduces
                across them.
        """
        kernel = self.kernel
        inside = set(ops)
        for op in ops:
            if not _relays(op):
                continue
            consumers = [
                reader
                for reader in kernel.readers(op)
                if reader not in inside or not _relays(reader)
            ]
            if not consumers and op not in kernel.results:
                # The chain goes on: its end is checked.
                continue
            steps, start = [], op
            while start in inside and _relays(start):
                source = start.args[0]
                if op_name(start) in VIEW_OP_NAMES:
                    step = ("view", tuple(kernel.shapes[start]))
                else:
                    rank = len(kernel.shapes[source])
                    step = ("permute", tuple(permutation(start, rank)))
                steps.insert(0, step)
                start = source
            shape = tuple(kernel.shapes[start])
            if not crosses_partitions(shape, tuple(steps)):
                continue
            if not consumers and rows_cols(shape)[0] == 1:
                continue
            raise CannotFuse(
                f"{op.name} moves elements across the partitions, and "
                "no Trainium pass copies them across yet",
                not_built=True,
            )
        for op in ops:
            source = op.args[0] if op.args else None
            if source in inside and _reduces_across_rows(
                op, tuple(kernel.shapes[source])
            ):
                raise CannotFuse(
                    f"{op.name} reduces a value its kernel computes across "
                    "the partitions, which no Trainium pass does yet",
                    not_built=True,
                )

    def instruction_drafts(self, ops, tile, guards=()):
        """One pass per instruction of ``ops``, in order.

        Each op that computes opens a pass, and consecutive passes whose
        ops make the chain of one of Trainium's instruction forms
        (``_match_form``) are then one, which records the instruction and
        runs on its engine.  A relayout swapping the last
        two dims of its tile is a pass of its own, which TensorE runs
        through PSUM, after the passes of the waiting relayouts it reads.
        Any other op that does not compute -- a view, a relayout, a cast --
        joins the pass that made the value it reads when nothing else reads
        that value, and otherwise waits for the instruction that reads it;
        one nothing computes on is a pass of its own, a copy.

        Args:
            ops: The ops, in graph order.
            tile: The tiling.
            guards: The guards of every pass.
        """
        kernel = self.kernel
        groups, waiting = [], []
        for op in ops:
            if computes(op):
                head, waiting = _take_read(op, waiting)
                groups.append(head + [op])
                continue
            if self._on_tensor_engine([op], tile):
                # The views of leading dims it reads straight before it
                # join its pass, which reads its input through them; any
                # other relayout it reads is a copy of its own before it.
                ahead, waiting = _take_read(op, waiting)
                views = _leading_views(op, ahead)
                groups += [[r] for r in ahead if r not in views]
                groups.append(views + [op])
                continue
            source = op.args[0]
            made = set()
            if groups and not self._on_tensor_engine(groups[-1], tile):
                made = self._made(groups[-1])
            if (
                source in made
                and source not in kernel.results
                and kernel.readers(source) == [op]
            ):
                groups[-1].append(op)
            else:
                waiting.append(op)
        groups += [[relayout] for relayout in waiting]
        groups = self._join_forms(groups)
        drafts = []
        for group, form in groups:
            draft = self._instruction(group, tile, guards)
            if not draft.steps:
                # A slice read only through its window (``_instruction``):
                # nothing to compute or write.
                continue
            if form is not None:
                # One instruction: no scratch region but the float32 column
                # a per-row operand of another type is copied into.
                draft.stream = form
                draft.units = (form.engine,)
                tiles = set()
                for _, kinds in chain_ops(group):
                    tiles |= scalar_column_tiles(kinds)
                draft.regions = as_regions(scratch_regions(OP_GROUP, tiles))
            elif self._on_tensor_engine(group, tile):
                self._through_tensor_engine(draft, group[-1], tile)
            drafts.append(draft)
        return drafts

    def _join_forms(self, groups):
        """``(ops, form)`` of each pass of ``groups``, the ops of each in
        order: the groups whose ops make one instruction form's chain
        (``_match_form``) joined into one pass of that ``Form``, which the
        plan records (``KernelPlan.forms``), every other group a pass of its
        own with ``None``."""
        joined = []
        start = 0
        while start < len(groups):
            match = self._match_form(groups, start)
            if match is None:
                joined.append((groups[start], None))
                start += 1
                continue
            form, ops, _, count = match
            joined.append((ops, form))
            start += count
        return joined

    def _match_form(self, groups, start):
        """The first of ``FORMS`` whose chain the ops of ``groups`` make
        from group ``start`` on, as ``(form, ops, chain, groups taken)``
        -- ``ops`` every op of the groups taken, in order -- or ``None``
        when none does.

        The groups taken hold the chain's ops and views only, each op of
        the chain passing its ``OpMatcher``, reading the one before it,
        through views, as its first operand and nothing else made inside.
        The pass they make writes exactly the values the form's results
        name: an op whose value the next op keeps
        (``OpMatcher.keeps_input``) and the last are read outside the
        chain, through views or not, any other only by the next op.
        """
        for form in FORMS:
            ops, chain, count = [], [], 0
            while len(chain) < form.size and start + count < len(groups):
                ops += groups[start + count]
                chain += [op for op in groups[start + count] if not is_nop(op)]
                count += 1
            if len(chain) != form.size:
                continue
            if not all(m.matches(op) for m, op in zip(form.matchers, chain)):
                continue
            kept = {
                chain[position - 1]
                for position, matcher in enumerate(form.matchers)
                if matcher.keeps_input
            }
            results = kept | {chain[-1]}
            written = self._written_sources(ops)
            if self._reads_only_chain(ops, chain) and written == results:
                return form, ops, chain, count
        return None

    def _reads_only_chain(self, ops, chain):
        """Whether each op of ``chain`` takes the one before it, beneath
        views, as its first operand, and no other operand any op of
        ``ops`` makes."""
        made = self._made(ops)
        for position, op in enumerate(chain):
            previous = chain[position - 1] if position else None
            if position and _beneath_views(op.args[0]) is not previous:
                return False
            for operand in op.all_input_nodes:
                inner = operand in made
                if inner and _beneath_views(operand) is not previous:
                    return False
        return True

    def _written_sources(self, ops):
        """The ops whose values, beneath views, the pass of ``ops`` writes:
        those a kernel result or an op outside ``ops`` reads."""
        kernel = self.kernel
        inside = set(ops) | self._made(ops)
        return {
            _beneath_views(value)
            for op in ops
            for value in kernel.values_of(op)
            if value in kernel.results
            or any(r not in inside for r in kernel.readers(value))
        }

    def _on_tensor_engine(self, group, tile):
        """Whether the ops ``group`` of one pass are a transpose TensorE
        runs: one relayout swapping the last two dims of its tile, read
        through views of its leading dims (``_leading_views``)."""
        *views, swap = group
        return (
            swaps_last_two_dims(swap)
            and self.moves_elements(swap, tile)
            and _leading_views(swap, views) == views
        )

    def _through_tensor_engine(self, draft, op, tile):
        """Make ``draft``, a transpose of a finished tile's last two dims,
        TensorE's: its blocks of 128 rows side by side through two PSUM
        tiles of half a bank (``half_bank_blocks``), then copied out.  The
        PSUM box is named by the element format it holds, as TensorE
        writes the transpose in its input's format: the passes of a kernel
        transposing tiles of one format share one box, tiles of another
        format take their own.

        Raises:
            CannotFuse: The tile holds a batch of matrices (a leading dim
                longer than one) and a swapped dim is no multiple of the
                partitions: the writer walks a batch's rows only in
                whole blocks.
        """
        kernel, config = self.kernel, self.config
        source = op.args[0]
        sizes = self.tile_of(source, tile)
        p = config.partitions
        batched = math.prod(sizes[:-2]) > 1
        if batched and (sizes[-1] % p or sizes[-2] % p):
            raise CannotFuse(
                f"{op.name} transposes a batch of {tuple(sizes)} on "
                f"TensorE, whose rows are no whole blocks of {p}; the "
                "writer's transpose of such a batch is not built",
                not_built=True,
            )
        dtype = kernel.dtypes[source]
        logical = kernel.logical[source]
        bits = get_dtype_width(logical or dtype)
        shape = (p, half_bank_blocks(config, bits) * p)
        element = logical or str(dtype).removeprefix("torch.")
        name = f"{STAGED_TRANSPOSES}.{element}"
        box = ScratchSpec(shape, dtype, 2, LOCAL, name, logical)
        draft.regions = ((STAGED_TRANSPOSES, box),)
        draft.units = ("tensor", "vector")
        # The blocks of the tile read are written before all are read.
        draft.in_place = False

    def _join_on_chip(self, cat, drafts, tile):
        """Join ``cat`` in its own buffer: each piece a pass computes is
        written into its run of the joined dim (``Draft.windows``), and
        each piece from outside the kernel -- an input, or a value its load
        moves -- is loaded into its run by the passes that read the cat, as
        the shared carrier rule picks them (``carry_outside_loads``).  The
        tile holds the joined dim whole (``grid_limits``), so a piece's run
        is the same on every step.

        Raises:
            CannotFuse: ``tile`` cuts the joined dim; the cat joins a dim
                of rows where a piece a pass computes starts off a block of
                the partitions (``_rows_join_written``); a piece is
                passed whole, read by another op, joined twice or written
                beside another piece by one pass; or no pass reads the cat
                to carry the loads; or a piece's pass reads a value
                written after the cat's first reader
                (``_write_pieces_first``).  None is built.
        """
        kernel = self.kernel
        rank = len(kernel.shapes[cat])
        dim = get_arg_value(cat, 1, "dim", 0) % rank
        pieces = cat.args[0]
        held = self.tile_of(cat, tile)
        if held[dim] != kernel.shapes[cat][dim]:
            raise CannotFuse(
                f"a tile cutting the dim {cat.name} joins; a piece's window "
                "moving with the grid is not built",
                not_built=True,
            )
        if dim != rank - 1 and not self._rows_join_written(cat, dim, held):
            raise CannotFuse(
                f"{cat.name} joins a dim of rows on chip from a piece it "
                "computes off a block of the partitions",
                not_built=True,
            )
        writers = {
            value: draft
            for draft in drafts
            for value, kept in draft.writes
            if value is kept
        }
        outside, start = [], 0
        for piece in pieces:
            offsets = [0] * rank
            offsets[dim] = start
            window = (tuple(offsets), tuple(self.tile_of(piece, tile)))
            start += kernel.shapes[piece][dim]
            if piece in kernel.whole or pieces.count(piece) > 1:
                raise CannotFuse(
                    f"{cat.name} joins {piece.name} whole or twice",
                    not_built=True,
                )
            if piece.op == "placeholder" or piece in self.load_moves:
                outside.append((piece, window))
                continue
            draft = writers.get(piece)
            if (
                draft is None
                or kernel.readers(piece) != [cat]
                or piece in kernel.results
                or cat in draft.windows
            ):
                raise CannotFuse(
                    f"{piece.name}, a piece of {cat.name}, is read beside "
                    "the cat or written beside another piece",
                    not_built=True,
                )
            draft.writes = [
                (value, cat if value is piece else kept)
                for value, kept in draft.writes
            ]
            draft.windows[cat] = window
            # The window is part of the cat's buffer, never what it reads.
            draft.in_place = False
        self._write_pieces_first(cat, drafts)
        if not outside:
            return
        readers = [draft for draft in drafts if cat in draft.reads]
        if not readers:
            raise CannotFuse(
                f"no pass reads {cat.name} to load its pieces into it",
                not_built=True,
            )
        self.carry_outside_loads(cat, outside, readers)

    def _write_pieces_first(self, cat, drafts):
        """Move each pass writing a piece of ``cat`` (``Draft.windows``)
        ahead of the first pass reading the cat: ``instruction_drafts``
        orders passes by the ops it is given, which leave the cat out, so a
        piece no op among them reads -- a cast, a pass of its own -- comes
        last.

        Raises:
            CannotFuse: Such a pass reads a value a pass it moves ahead of
                writes.
        """
        first = next((i for i, d in enumerate(drafts) if cat in d.reads), None)
        if first is None:
            return
        late = [d for d in drafts[first:] if cat in d.windows]
        if not late:
            return
        passed, moved = set(), []
        for draft in drafts[first:]:
            if draft in late:
                if passed & set(draft.reads):
                    raise CannotFuse(
                        f"a piece of {cat.name} reading a value written "
                        "after the cat's first reader",
                        not_built=True,
                    )
                continue
            passed |= {value for pair in draft.writes for value in pair}
            moved.append(draft)
        drafts[first:] = late + moved

    def _rows_join_written(self, cat, dim, held):
        """Whether each piece of ``cat`` a pass computes, joined along
        ``dim``, a dim of its tile ``held``'s rows, starts on the first
        partition of a block of 128 rows: the writer writes an instruction's
        result on the partitions of its operands, each value's tile from
        partition 0, so a piece starting inside a block would move rows
        across the partitions, which no pass builds; a piece a DMA loads may
        start on any.  The tile holds one element of every dim ahead of
        ``dim``, so each piece is one run of rows."""
        if math.prod(held[:dim]) != 1:
            return False
        kernel = self.kernel
        below = math.prod(held[dim + 1 : -1])
        start = 0
        for piece in cat.args[0]:
            computed = (
                piece.op != "placeholder" and piece not in self.load_moves
            )
            if computed and start * below % PARTITIONS:
                return False
            start += kernel.shapes[piece][dim]
        return True

    def _made(self, group):
        """The values the ops of ``group`` make."""
        return {value for op in group for value in self.kernel.values_of(op)}

    def _instruction(self, group, tile, guards):
        """The pass of one instruction's ops ``group``: it reads every
        value made outside it and writes every value read outside it."""
        kernel = self.kernel
        made = self._made(group)
        inside = set(group) | made
        draft = Draft(
            steps=list(group),
            units=tuple(
                dict.fromkeys(e for op in group for e in op_engines(op))
            ),
            guards=tuple(guards),
        )
        for op in group:
            for operand in op.all_input_nodes:
                if (
                    operand not in inside
                    and operand in kernel.shapes
                    and operand not in kernel.whole
                ):
                    draft.read(operand)
        for op in group:
            for value in kernel.values_of(op):
                readers = kernel.readers(value)
                if value not in kernel.results and all(
                    reader in inside for reader in readers
                ):
                    continue
                outside = [r for r in readers if r not in inside]
                kept = value
                while (
                    kept not in kernel.results
                    and is_window(kept)
                    and not any(op_name(r) == "cat" for r in outside)
                ):
                    # A pass reads a slice of a computed value as a window
                    # of the value's buffer (``PassPlanner._read_window``):
                    # the value is kept, never the slice on its own.  A cat
                    # copies its piece into its own buffer instead.
                    kept = kept.args[0]
                if kept in made and (kept, kept) not in draft.writes:
                    draft.writes.append((kept, kept))
                if kept is not value and not set(readers) & inside:
                    # Only read through its window: the pass computes none
                    # of it.
                    draft.steps.remove(op)
        draft.regions = self.regions(group, tile)
        return draft

    def regions(self, group, tile):
        """The scratch regions the writer computes the instruction of
        ops ``group`` in, as ``Draft.regions``: its chain's over 128-row
        chunks of its result, a row op's over its rows, a K-major RMS
        norm's (``rms_norm_kmajor_tiles``) and a select's
        (``select_tiles``).

        Raises:
            CannotFuse: ``tile`` cuts the rows a row op reduces.
        """
        kernel = self.kernel
        self.keep_rows_whole(group, tile)
        value = next((op for op in group if computes(op)), group[-1])
        result = kernel.values_of(value)[-1]
        result_tile = self.tile_of(result, tile)
        # A full reduction's result holds one element: a row of one
        # column.
        cols = result_tile[-1] if result_tile else 1
        norm = next((op for op in group if op.target is RMS_NORM_KMAJOR), None)
        select = next((op for op in group if op.target in SELECTS), None)
        if select is not None:
            source = self.tile_of(select.args[0], tile)
            tiles = select_tiles(select_k(select), source[-1])
        elif norm is None:
            tiles = group_tiles(group_ops(group), cols)
        else:
            source = norm.args[0]
            tiles = rms_norm_kmajor_tiles(
                kernel.shapes[source][-2],
                kernel.dtypes[source],
                cols,
                self.config.moving_free_max,
                group[group.index(norm) + 1 :],
            )
        return as_regions(scratch_regions(OP_GROUP, tiles))

    def keep_rows_whole(self, group, tile):
        """Refuse a ``tile`` that cuts the dim an op of ``group`` reduces:
        a softmax's, a norm's normalized dims, a K-major RMS norm's rows, a
        reduction's; or a dim a pad pads (``_padded_dims``), whose tiles
        the writer pads at the dim's end only.

        Raises:
            CannotFuse: ``tile`` cuts one.
        """
        for op in group:
            source = op.args[0] if op.args else None
            for dim in self.reduced(op) + _padded_dims(op):
                axis = self.axes[source][dim]
                if axis is not None and tile.count(axis) > 1:
                    raise CannotFuse(
                        f"a tile of {tile.sizes[axis]} cuts the "
                        f"{tile.extents[axis]} elements {op_name(op)} reduces "
                        "(decided: fusion README, One loop per kernel, "
                        "Tiles)"
                    )

    def reduced(self, op):
        """The dims of its first operand ``op`` reduces, so a tile holds
        them whole: a group norm's spatial dims, its channels being cut in
        whole groups (``axis_multiples``); none for an elementwise op."""
        if op.target in SOFTMAX_OPS:
            return [get_arg_value(op, 1, "dim", -1)]
        if op_name(op) == "group_norm":
            source = op.args[0]
            return group_norm_groups(op, self.kernel.shapes[source])[1]
        if op.target is RMS_NORM_KMAJOR:
            return [-2]
        if op.target in ROW_OPS:
            normalized = get_arg_value(op, 1, "normalized_shape") or ()
            return list(range(-len(normalized), 0))
        if is_reduction(op):
            return reduced_dims(op, len(self.kernel.shapes[op.args[0]]))
        return []
