"""Trainium's vector kernels' pass lists: ``TrainiumVectorPlanner``, the
kernel of vector ops, and ``TrainiumPoolPlanner``, the one a max pool
opens, on the rule ``TrainiumPlanner`` (``base.py``) holds.  A kernel
around a matmul is in ``gemm.py``.
"""

import functools
import math
from dataclasses import dataclass, replace
from operator import getitem

import torch

from voyager_compiler.codegen.node_info import (
    PERMUTE_OP_NAMES,
    is_data_move,
    is_nop,
    is_read_in_place,
    kernel_inputs,
    moved_dims,
    op_name,
    permutation,
    swaps_last_two_dims,
)
from voyager_compiler.codegen.tiling import (
    CannotFuse,
    Draft,
    GridLimits,
    GridTiling,
    OutputSpec,
    PoolPassPlanner,
    Tile,
    assign_axes,
    load_moves,
)

from voyager_compiler.shape_prop import get_arg_value

from ..hardware import (
    LOCAL,
    PARTITIONS,
    ROW_OPS,
    SRAM,
    computes,
    hbm_rows,
    holds_channels_on_partitions,
    is_depthwise,
    is_group_norm,
    row_groups,
    rows_cols,
    sums_blocks,
    sums_rows,
    widest_bits,
)
from ..ops import RMS_NORM_KMAJOR
from .base import OP_GROUP, TrainiumPlanner, as_regions
from .chunks import (
    F32,
    SCALAR_COLUMNS,
    STATS_FREE,
    STATS_PER_CHUNK,
    chain_tiles,
    group_ops,
    group_tiles,
    position_widths,
    scratch_regions,
    spread_partitions,
    window_blocks,
)

# The op group the writer names a pool pass's scratch regions by.
POOL_GROUP = "pool"
MAX_POOL2D = torch.ops.aten.max_pool2d.default
# Ops the writer runs alone, never cut across the partitions.
NOT_FLAT = (
    "amax",
    "amin",
    "any",
    "mean",
    "prod",
    "sum",
    "topk",
    "max",
    "eye",
    "quantize_mx",
    "rms_norm_kmajor",
    "conv1d",
    "conv2d",
)
# Where a conv takes its padding.
CONV_PADDING_ARG = 4
PAD = torch.ops.aten.constant_pad_nd.default
VIEW = torch.ops.aten.view.default
# The short names (``op_name``) of the ops that reduce each row of their
# input.
ROW_OP_NAMES = frozenset(op._schema.name.split("::")[-1] for op in ROW_OPS)


def may_cut_across_partitions(names):
    """May a kernel's tiles be cut across the partitions (``Tile.spread``
    in the writer)?  The planner (``TrainiumVectorPlanner.flat``) asks
    this, then which ops are cut so (``spread_ops``); the writer lays the
    tiles out as the placement it decides says.

    Args:
        names: The short names (``op_name``) of the kernel's ops, in order,
            the views among them left out: the IR folds a view into the
            references of the ops around it.

    Returns:
        Whether no op of ``NOT_FLAT`` is among them, and no row op unless
        an RMS norm is the only op.
    """
    if any(name in NOT_FLAT for name in names):
        return False
    if not any(name in ROW_OP_NAMES for name in names):
        return True
    return list(names) == ["rms_norm"]


@dataclass(frozen=True)
class SpreadUse:
    """What ``spread_ops`` reads of one compute op of a kernel.

    Attributes:
        flat: The op can run on its result cut across the partitions.
        rows: The buffers it holds as rows of its result.
        touched: Every on-chip buffer it reads or writes.
    """

    flat: bool
    rows: frozenset
    touched: frozenset


def spread_ops(uses, held):
    """Which ops of a kernel that may be cut across the partitions
    (``may_cut_across_partitions``) run on rows so cut: the flat ones
    (``flat``) whose rows no other op touches and none of ``held`` is --
    an op that cannot run so holds its rows against the flat ops sharing
    them, until none is left out.  The rule the planner
    (``TrainiumVectorPlanner.row_parts``) lays a kernel out by.

    Args:
        uses: Each compute op's ``SpreadUse``.
        held: The buffers whose rows stay on the partitions whatever the
            ops: those held on one partition and those TensorE reads.

    Returns:
        The uses of the ops that run on rows cut across the partitions.
    """
    spread = [use for use in uses if use.flat]
    while True:
        blocked = set(held)
        for use in uses:
            if use not in spread:
                blocked |= use.touched
        kept = [use for use in spread if not use.rows & blocked]
        if len(kept) == len(spread):
            return spread
        spread = kept


@dataclass(frozen=True)
class PaddedInput:
    """A kernel input a depthwise conv reads padded, its load writing the
    padding (``TrainiumVectorPlanner.spec_of_input``).

    Attributes:
        conv: The depthwise conv.
        pad: The ``constant_pad_nd`` between the input and the conv, or
            ``None``: the conv's own padding alone.
        low: The padding before each position dim.
        high: The padding after each position dim.
        value: The fill.
    """

    conv: object
    pad: object
    low: tuple
    high: tuple
    value: float


def conv_per_dim(conv, position, keyword, default):
    """Conv ``conv``'s argument ``keyword`` (at ``position``) as one value
    per position dim: one for a ``conv1d``, two for a ``conv2d``.

    Raises:
        NotImplementedError: A padding given by name (``"same"``).
    """
    spatial = 1 if op_name(conv) == "conv1d" else 2
    value = get_arg_value(conv, position, keyword, default)
    if isinstance(value, str):
        raise NotImplementedError(f"{conv.name}: {keyword} {value!r}")
    if isinstance(value, int):
        return (value,) * spatial
    return tuple(value) * (spatial // len(value))


def depthwise_tiles(taps, dtype, free, bias):
    """The tiles the writer computes a depthwise conv of ``taps`` taps in
    (``KernelWriter.depthwise``), on TensorE: an identity (``eye``, made
    from an int32 ``iota``), each tap's diagonal matrix of weights ``dg`` in
    the input's ``dtype``, and the PSUM banks of ``free``
    float32 columns the taps sum in, two in turn; with a ``bias``, the bias
    copied to a float32 column."""
    tiles = {
        ("ei", PARTITIONS, torch.int32, 1, SRAM),
        ("eye", PARTITIONS, dtype, 1, SRAM),
        ("dg", taps * PARTITIONS, dtype, 1, SRAM),
        ("ps", free, F32, 2, LOCAL),
    }
    if bias:
        tiles.add(("bf", 1, F32, 1, SRAM))
    return tiles


def group_norm_tiles(positions):
    """The tiles the writer computes a group norm of a map of ``positions``
    positions in (``KernelWriter.group_norm``), float32: each channel's
    statistics (``st``, six per 512 positions) and moments (``mv``), the
    group membership (``gi``, int32, then ``gm``), the matrix averaging
    each group's channels (``gb``), the PSUM tile it and the groups'
    moments are made in (``gp``), and the rstd, scale and shift columns
    (``ss``)."""
    pieces = math.ceil(positions / STATS_FREE)
    return {
        ("st", STATS_PER_CHUNK * pieces, F32, 1, SRAM),
        ("mv", 2, F32, 1, SRAM),
        ("gi", PARTITIONS, torch.int32, 1, SRAM),
        ("gm", PARTITIONS, F32, 1, SRAM),
        ("gb", PARTITIONS, F32, 1, SRAM),
        ("gp", PARTITIONS, F32, 1, LOCAL),
        ("ss", 3, F32, 1, SRAM),
    }


def row_sum_tiles(dtype, free):
    """The tiles the writer sums a tile's rows on TensorE in
    (``KernelWriter.row_sum``): a column of ones in the input's ``dtype``
    and two PSUM banks of ``free`` float32 columns, in turn."""
    return {("one", 1, dtype, 1, SRAM), ("ps", free, F32, 2, LOCAL)}


def staged_kind(dtype):
    """The kind of the PSUM region a group reduction transposes a run of
    ``dtype`` into: one per element width, so reductions of operands of
    two types in one kernel each have theirs."""
    return f"tp{dtype.itemsize * 8}"


def group_reduce_tiles(dtype):
    """The tiles the writer reduces groups of a computed tile's rows in
    (``KernelWriter.group_reduce``): a PSUM tile a 128-row run of the input
    (in its ``dtype``, the region named by its width, ``staged_kind``) is
    transposed into, two slots in turn, the float32 results of 128 groups
    along the free axis, and the PSUM tile they are transposed back
    into."""
    return {
        (staged_kind(dtype), PARTITIONS, dtype, 2, LOCAL),
        ("ga", PARTITIONS, F32, 1, SRAM),
        ("tb", PARTITIONS, F32, 1, LOCAL),
    }


def rms_norm_spread_tiles(free):
    """The tiles the writer computes an RMS norm of a row cut ``free``
    elements to a partition in (``KernelWriter.rms_norm_spread``): a
    float32 ones tile and the PSUM column the partitions' total lands in,
    the squares, each partition's sum and the rstd."""
    return {
        ("one", PARTITIONS, F32, 1, SRAM),
        ("acc", 1, F32, 2, LOCAL),
        ("sq", free, F32, 2, SRAM),
        ("ss", 1, F32, 2, SRAM),
        ("rs", 1, F32, 2, SRAM),
    }


aten = torch.ops.aten
# Ops that may store a kernel's result into a window of a wider buffer
# (view lowering's joins and stores).
WIDER_STORES = (
    aten.cat.default,
    aten.copy_.default,
    aten.index_put.default,
    aten.index_put_.default,
    aten.slice_scatter.default,
    aten.select_scatter.default,
)


def windowed_shape(value):
    """The shape of the tensor kernel input ``value`` (a model-graph node)
    lies in: its own, or for a read-in-place ``slice`` (through whole-extent
    ones and slices of it) the shape of the tensor it windows; ``None`` when
    a view regroups a window, whose layout the shape does not say."""
    shape = list(value.value.shape)
    node, regrouped = value, False
    while node.op == "call_function":
        if is_read_in_place(node) and not is_nop(node):
            if regrouped:
                return None
            source = node.args[0]
            dim = get_arg_value(node, 1, "dim", 0) % len(shape)
            shape[dim] = source.value.shape[dim]
            node = source
        elif is_nop(node):
            source = node.args[0]
            regrouped |= source.value.shape != node.value.shape
            node = source
        else:
            break
    return tuple(shape)


def windowed_rows(value):
    """The shape of the tensor kernel input ``value`` (a model-graph node)
    lies in, in ``value``'s own dims, as ``windowed_shape`` reads it, also
    through views that only add or drop dims of one, and ``value``'s own
    shape behind a view regrouping a window that is one contiguous block;
    ``None`` when a view regroups other dims ahead of any other window, a
    window drops a dim, or one ahead of such views cuts a dim to one."""
    full = list(value.value.shape)
    # ``value``'s dims holding more than one element, in order.
    wide = [d for d, n in enumerate(full) if n != 1]
    node, regrouped, viewed = value, False, False
    while node.op == "call_function":
        source = node.args[0] if node.args else None
        if not isinstance(source, torch.fx.Node) or not (
            is_read_in_place(node) or is_nop(node)
        ):
            break
        before, after = source.value.shape, node.value.shape
        if is_read_in_place(node) and not is_nop(node):
            if len(before) != len(after):
                return None
            dim = get_arg_value(node, 1, "dim", 0) % len(before)
            if regrouped:
                # A window that is one contiguous block of its tensor (no
                # dim ahead of the cut one holds more than one element) is
                # a tensor of its own to the views regrouping it.
                if math.prod(before[:dim]) == 1:
                    return tuple(full)
                return None
            if after[dim] != 1:
                full[wide[sum(1 for n in after[:dim] if n != 1)]] = before[dim]
            elif before[dim] != 1:
                if viewed:
                    return None
                full[dim] = before[dim]
                wide = [d for d, n in enumerate(full) if n != 1]
        elif is_nop(node):
            squeezed = [n for n in before if n != 1]
            regrouped |= squeezed != [n for n in after if n != 1]
            viewed |= tuple(before) != tuple(after)
        else:
            break
        node = source
    return tuple(full)


def tile_run(tile, full):
    """The values of a ``tile`` of a tensor of shape ``full`` that lie
    contiguous in it, in the tile's row-major order: its trailing dims from
    the last one it cuts short (the writer's block, ``Tile.spread``)."""
    cut = max((d for d in range(len(full)) if tile[d] != full[d]), default=0)
    return math.prod(tile[cut:])


def plain_move(move) -> bool:
    """Whether load ``move`` (``LoadMove``) reads its input as stored, at
    unit steps and once: no view of the input in other dims
    (``source_shape``), no stepped window, no repeat."""
    return (
        move.source_shape is None
        and move.repeat is None
        and (move.region is None or all(step == 1 for step in move.region[2]))
    )


def lands_in_rows(move, kernel) -> bool:
    """Whether load ``move`` (``LoadMove``) lands a tile of rows each of
    which is a run of its input, so one access pattern per run of rows
    moves it (``KernelWriter._dma``): a permute that keeps the input's last
    dim last, a window of
    unit steps, a pad of the last dim alone (of an unpermuted input, no
    view behind it), and views regrouping the landed tile's rows or merging
    its trailing dims into its columns (``_regroups_rows``).  A repeat, a
    pad of a row dim and a load viewing the input in other dims
    (``source_shape``) are not built."""
    viewed = kernel.shapes[move.source]
    rank = len(viewed)
    order = move.permutation or tuple(range(rank))
    if not plain_move(move) or order[-1] != rank - 1:
        return False
    if move.pad is not None:
        shape = kernel.shapes[move.nodes[-1]]
        if move.permutation is not None or move.viewed:
            return False
        if any(move.pad[:-1]) or any(
            bound != size for bound, size in zip(move.bounds[:-1], shape[:-1])
        ):
            return False
    if not move.viewed:
        return True
    window = move.region[1] if move.region is not None else viewed
    landed = tuple(window[d] for d in order)
    return row_major(move.pieces, landed) and _regroups_rows(
        landed, kernel.shapes[move.nodes[-1]]
    )


def row_major(pieces, landed):
    """Whether the value a load's views make (``LoadMove.pieces``) is its
    landed tile of shape ``landed`` regrouped in row-major order: its
    parts, dim after dim, walk the landed dims in order, each landed dim's
    parts outermost first down to a step of one."""
    if pieces is None:
        return True
    parts = [part for dim in pieces for part in dim]
    for (dim, length, step), after in zip(parts, parts[1:] + [None]):
        if after is None or after[0] != dim:
            if step != 1:
                return False
        elif after[2] * after[1] != step:
            return False
        if after is not None and after[0] < dim:
            return False
    return all(
        math.prod(n for d, n, _ in parts if d == dim) == size
        for dim, size in enumerate(landed)
        if size > 1
    )


def _regroups_rows(landed, viewed):
    """Whether views of a landed tile of shape ``landed`` as ``viewed``
    regroup its rows and merge its trailing dims into the last
    (``writer.reshape``): the last dim of ``viewed`` holds whole trailing
    dims of ``landed`` and ``landed`` has at most one dim longer than 1
    ahead of those."""
    width = 1
    for count, size in enumerate(reversed(landed), 1):
        width *= size
        if width == viewed[-1]:
            ahead = [n for n in landed[: len(landed) - count] if n != 1]
            if count == 1:
                return math.prod(ahead) == math.prod(viewed[:-1])
            return len(ahead) <= 1
        if width > viewed[-1]:
            return False
    return False


class TrainiumVectorPlanner(TrainiumPlanner):
    """A kernel of vector ops.  Its grid tiles its loop space
    (``KernelGraph.loop_shape``).

    Attributes:
        shape: The extents the grid tiles.
        row_op: The target of the kernel's row op (a norm, a softmax), or
            ``None``.
        flat: The writer may cut a tile of the kernel across the
            partitions (``row_parts``): its ops are elementwise, or it is
            an RMS norm alone (on one row).
        stored_inputs: The kernel's stored inputs (a lookup table is not
            one), read only for a ``flat`` kernel.
        inputs: Their shapes.
        kmajor: The kernel's K-major RMS norm, or ``None``.
    """

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        self.load_moves = {
            value: move
            for value, move in load_moves(kernel).items()
            if lands_in_rows(move, kernel)
        }
        moved = {
            node for move in self.load_moves.values() for node in move.nodes
        }
        self.computed = [op for op in kernel.ops if op not in moved]
        ops = self.computed
        self.refuse_views_across_partitions(ops)
        self.shape = kernel.loop_shape
        for anchor in kernel.loop_anchors:
            self.axes[anchor] = tuple(range(len(self.shape)))
        load_views = {
            view for move in self.load_moves.values() for view in move.views
        }
        assign_axes(
            kernel,
            kernel.ops,
            self.axes,
            self.whole_axes,
            load_views=load_views,
        )
        self.row_op = next(
            (op.target for op in ops if op.target in ROW_OPS), None
        )
        # A moved load lands its tile in rows, each row a run of its input,
        # and a piece of a cat is a run of its input or result, but for a
        # cat of the last dim whose moved loads are windows of it
        # (``joins_columns``): each piece then lies beside the others in a
        # partition's rows.  A swap of the last two dims is a TensorE
        # transpose of a tile in rows, and a slice with a step a window
        # stepping along a row (``View.step``).
        self.columns_join = self.joins_columns(ops)
        # A slice of an input the kernel also reads whole, a window of its
        # tile's columns (``TrainiumModel.select_instructions``).
        self.input_windows = any(
            op_name(op) == "slice" and op.args[0].op == "placeholder"
            for op in ops
        )
        self.flat = (
            (not self.load_moves or self.columns_join)
            and (
                not any(op_name(op) == "cat" for op in ops) or self.columns_join
            )
            and not kernel.stored_moves
            and not kernel.input_pieces
            and not kernel.result_pieces
            and not any(
                swaps_last_two_dims(op) and not is_nop(op) for op in ops
            )
            and not any(
                op_name(op) == "slice" and get_arg_value(op, 4, "step", 1) != 1
                for op in ops
            )
        ) and may_cut_across_partitions(
            [op_name(op) for op in ops if not is_nop(op)]
        )
        if self.flat:
            self._refuse_permutes_cut_across_partitions(ops)
        self.stored_inputs = [
            placeholder
            for placeholder in kernel.inputs
            if self.flat and placeholder not in kernel.whole
        ]
        self.inputs = [
            tuple(kernel.shapes[placeholder])
            for placeholder in self.stored_inputs
        ]
        self.kmajor = next(
            (op for op in ops if op.target is RMS_NORM_KMAJOR), None
        )
        self.channels_first = any(
            holds_channels_on_partitions(op) for op in ops
        )
        if self.channels_first and any(self.groups_rows(op) for op in ops):
            # The groups' rows lie on the partitions only in rows.
            raise CannotFuse(
                "a reduction of groups of rows beside channels on the "
                "partitions",
                not_built=True,
            )
        self.padded = self._padded_conv_inputs(ops)

    def _padded_conv_inputs(self, ops):
        """Each kernel input a depthwise conv among ``ops`` pads -> its
        ``PaddedInput``, which the input's load writes (``spec_of_input``):
        the conv's own padding, and a ``constant_pad_nd`` of its position
        dims the conv reads, added to it.

        Raises:
            CannotFuse: A padded depthwise conv reads a value the kernel
                computes or another op reads too, which no load pads for
                it alone, or a pad of other dims, or of a fill other than
                the conv's zeros beside the conv's own padding: merges not
                built.
        """
        padded = {}
        for op in ops:
            if not is_depthwise(op):
                continue
            padding = conv_per_dim(op, CONV_PADDING_ARG, "padding", 0)
            source, pad = op.args[0], None
            low, high, value = list(padding), list(padding), 0.0
            if (
                source.target is PAD
                and source not in self.kernel.inputs
                and self.kernel.readers(source) == [op]
            ):
                pad, source = source, source.args[0]
                value = get_arg_value(pad, 2, "value", 0.0)
                for dim, (before, after) in self._pad_widths(pad, padding):
                    low[dim] += before
                    high[dim] += after
                if value != 0.0 and any(padding):
                    raise CannotFuse(
                        f"{pad.name}: a pad by {value} before a conv "
                        "padding with zeros",
                        not_built=True,
                    )
            if not any(low + high):
                continue
            reader = op if pad is None else pad
            if source not in self.kernel.inputs or self.kernel.readers(
                source
            ) != [reader]:
                raise CannotFuse(
                    f"{op.name}: a padded depthwise conv of a value its "
                    "kernel computes or another op reads, which no load "
                    "pads for it alone",
                    not_built=True,
                )
            padded[source] = PaddedInput(
                op, pad, tuple(low), tuple(high), value
            )
        return padded

    @staticmethod
    def _pad_widths(pad, padding):
        """``(position dim, (before, after))`` of each position dim
        ``constant_pad_nd`` ``pad`` pads, the dims counted as ``padding``'s
        (the conv's position dims).

        Raises:
            CannotFuse: ``pad`` pads another dim, or crops one.
        """
        widths = list(pad.args[1])
        pairs = [widths[i : i + 2] for i in range(0, len(widths), 2)]
        spatial = len(padding)
        for i, (before, after) in enumerate(pairs):
            if before < 0 or after < 0 or (i >= spatial and (before or after)):
                raise CannotFuse(
                    f"{pad.name}: a pad of {widths} before a depthwise conv",
                    not_built=True,
                )
            if i < spatial:
                yield spatial - 1 - i, (before, after)

    def spec_of_input(self, placeholder, tile):
        """``PassPlanner.spec_of_input``; an input a depthwise conv pads
        (``padded``) is loaded padded at each end of its position dims,
        its tiles still stepping by their unpadded size."""
        spec = super().spec_of_input(placeholder, tile)
        if spec is None or placeholder not in self.padded:
            return spec
        padded = self.padded[placeholder]
        sizes = tuple(spec.tile_sizes)
        lead = len(sizes) - len(padded.low)
        return replace(
            spec,
            tile_sizes=sizes[:lead]
            + tuple(
                n + a + b
                for n, a, b in zip(sizes[lead:], padded.low, padded.high)
            ),
            strides=sizes,
            pad=(0,) * lead + padded.low,
            pad_value=padded.value,
            bounds=tuple(self.kernel.shapes[placeholder]),
        )

    def restate(self, op, tile):
        """``TrainiumPlanner.restate``; a depthwise conv whose input is
        loaded padded (``padded``) reads no padding of its own, and a pad
        that load writes is a view of the loaded tile."""
        restated = super().restate(op, tile)
        padded = next(
            (p for p in self.padded.values() if op in (p.conv, p.pad)), None
        )
        if padded is None:
            return restated
        if op is padded.pad:
            return (op.args[0], list(self.tile_of(op, tile))), {}, VIEW
        args, kwargs = restated or (op.args, op.kwargs)
        args, kwargs = list(args), dict(kwargs)
        unpadded = [0] * len(padded.low)
        if len(args) > CONV_PADDING_ARG:
            args[CONV_PADDING_ARG] = unpadded
        else:
            kwargs["padding"] = unpadded
        return tuple(args), kwargs

    def _refuse_permutes_cut_across_partitions(self, ops):
        """Refuse a permute among ``ops`` that moves elements of its value
        off TensorE (no swap of the last two dims) in a ``flat`` kernel:
        the writer cuts such a kernel's tiles row-major across the
        partitions (``Tile.spread``), where any reorder moves elements
        across them, which no Trainium pass does.

        Raises:
            CannotFuse: Such a permute is among ``ops``.
        """
        for op in ops:
            if op_name(op) not in PERMUTE_OP_NAMES or swaps_last_two_dims(op):
                continue
            sizes = self.kernel.shapes[op.args[0]]
            if moved_dims(permutation(op, len(sizes)), sizes):
                raise CannotFuse(
                    f"{op.name} reorders the elements of a kernel of "
                    "elementwise ops, whose tiles the writer cuts across "
                    "the partitions; laying such a kernel out in rows is not "
                    "built",
                    not_built=True,
                )

    def tile(self, tiling):
        if not isinstance(tiling, GridTiling):
            raise TypeError(f"a vector kernel is cut by a grid, not {tiling}")
        return Tile(
            tuple(self.shape),
            tuple(tiling.tile_sizes),
            tuple(range(len(self.shape))),
            tuple(tiling.grid),
        )

    @functools.cached_property
    def taken_slices(self):
        """``TrainiumPlanner.taken_slices``, and the windows a vector
        instruction reads: a stepped slice of a value the kernel computes,
        along its last dim, read by ops that compute (``writer._windowed``),
        and a slice of the last dim of a kernel input the kernel also reads
        whole, a window of the input's tile's columns
        (``PassPlanner._read_input_slice``)."""
        taken = set(super().taken_slices)
        kernel = self.kernel
        slices = [op for op in kernel.ops if op_name(op) == "slice"]

        def along_last_dim(op):
            rank = len(kernel.shapes[op])
            return get_arg_value(op, 1, "dim", 0) % rank == rank - 1

        for op in slices:
            if (
                get_arg_value(op, 4, "step", 1) != 1
                and op.args[0] in kernel.ops
                and along_last_dim(op)
                and all(
                    computes(user) for user in op.users if user in kernel.ops
                )
                and op not in kernel.results
            ):
                taken.add(op)
        read_whole = {
            kernel.input_reads.get(placeholder, placeholder)
            for placeholder in kernel.inputs
            if any(
                not is_data_move(reader)
                for reader in kernel.readers(placeholder)
            )
        }
        for op in slices:
            source = kernel.input_reads.get(op.args[0], op.args[0])
            if source in read_whole and along_last_dim(op):
                taken.add(op)
        return taken

    def drafts(self, tile):
        """``instruction_drafts`` of the kernel's ops; a depthwise conv's
        pass reads its input's windows until its last tap, so it never
        writes over a buffer it reads.  A cat is the buffer its pieces are
        written and loaded into (``_join_on_chip``)."""
        cats = [op for op in self.computed if op_name(op) == "cat"]
        ops = [op for op in self.computed if op not in cats]
        drafts = self.instruction_drafts(ops, tile)
        for cat in cats:
            self._join_on_chip(cat, drafts, tile)
        shapes = self.kernel.shapes
        for draft in drafts:
            if any(is_depthwise(op) for op in draft.steps):
                draft.in_place = False
            if any(
                sums_rows(op, shapes[op.args[0]]) or self.groups_rows(op)
                for op in draft.steps
                if op in shapes
            ):
                draft.units = ("tensor", "vector")
        return drafts

    def grid_limits(self, lanes):
        """What the grid search may cut the kernel into: tiles of whole
        blocks, and every dim from the outermost one a row op, a reduction
        or a relayout needs whole kept whole.  A K-major RMS norm holds only
        the rows it normalizes whole, by their multiple, and leaves its
        columns free: the writer normalizes its tile 512 columns at a
        time (``rms_norm_kmajor_tiles``); a sum over the second-last dim
        (``sums_blocks``) holds only that dim whole, each column summed
        alone.  A kernel of elementwise ops keeps
        its rows whole when a tiling that does so fits."""
        rank = len(self.shape)
        multiples = list(self.axis_multiples(self.shape))
        held = None
        for op in self.computed:
            # An op whose first argument is a constant holds no dim whole.
            source = op.args[0] if op.args else None
            source_axes = ()
            if isinstance(source, torch.fx.Node):
                source_axes = self.axes.get(source, ())
            dims = self.reduced(op)
            if op_name(op) == "cat":
                # Its pieces fill runs of the joined dim, which a tile
                # holds whole (``_join_on_chip``).
                source_axes = self.axes[op]
                dims = [get_arg_value(op, 1, "dim", 0)]
            if op_name(op) in PERMUTE_OP_NAMES:
                sizes = self.kernel.shapes[source]
                dims = moved_dims(permutation(op, len(sizes)), sizes)
            for dim in dims:
                axis = source_axes[dim]
                if axis is None:
                    continue
                # Each column of its tile reduced alone: only the reduced
                # dim is held whole.
                if op.target is RMS_NORM_KMAJOR or sums_blocks(
                    op, len(source_axes)
                ):
                    multiples[axis] = self.shape[axis]
                    continue
                held = axis if held is None else min(held, axis)
        if held is not None:
            whole_from = (held,)
        elif self.kmajor is not None:
            whole_from = (None,)
        else:
            whole_from = (rank - 1, None)
        return GridLimits(tuple(self.shape), tuple(multiples), whole_from)

    def output_tile(self, tile):
        """``(result, out_tile)``: the kernel's result of the most elements
        in its tile under ``tile``, and that tile.  A kernel cut across the
        partitions cuts the tiles of its size (``build_vector``), so a
        result of fewer elements does not set it."""
        tiles = [(r, self.tile_of(r, tile)) for r in self.kernel.results]
        return max(tiles, key=lambda pair: math.prod(pair[1]))

    def joins_columns(self, ops):
        """Whether the kernel's cats each join the last dim, and every load
        it moves (``load_moves``) is a unit-step window of its input's last
        dim alone: the kernel's values then differ in their last dim only,
        and a tile cut across the partitions holds whole rows of each
        (``row_parts``), a piece a window of the cat's rows."""
        cats = [op for op in ops if op_name(op) == "cat"]
        if not cats:
            return False
        for cat in cats:
            rank = len(self.kernel.shapes[cat])
            if get_arg_value(cat, 1, "dim", 0) % rank != rank - 1:
                return False
        for move in self.load_moves.values():
            if (
                move.region is None
                or move.permutation is not None
                or move.pad is not None
                or move.repeat is not None
                or move.viewed
            ):
                return False
            offsets, sizes, strides = move.region
            shape = self.kernel.shapes[move.source]
            if any(step != 1 for step in strides) or any(
                offset != 0 or size != extent
                for offset, size, extent in zip(
                    offsets[:-1], sizes[:-1], shape[:-1]
                )
            ):
                return False
        return True

    def _pieces_one_run(self, tile):
        """Whether each tile a cat's piece loads under ``tile`` -- a moved
        load's window, or an input the cat reads -- takes rows one HBM
        stride apart (``hbm_rows``), which one DMA moves into a window of
        a tile cut across the partitions (``KernelWriter.
        _spread_window_dma``)."""
        kernel = self.kernel
        loads = {
            value: kernel.shapes[move.source]
            for value, move in self.load_moves.items()
        }
        for cat in (op for op in kernel.ops if op_name(op) == "cat"):
            for piece in cat.args[0]:
                if piece.op == "placeholder" and piece not in kernel.whole:
                    loads.setdefault(piece, kernel.shapes[piece])
        return all(
            len(hbm_rows(tuple(shape), self.tile_of(value, tile))) <= 1
            for value, shape in loads.items()
        )

    def row_parts(self, tile):
        """``(parts, spread)`` under ``tile``: the partitions the writer
        lays the kernel's tiles on, and whether it cuts them across them,
        for its output tile ``out_tile`` (``output_tile``).  A flat kernel
        -- an RMS norm only on one row -- cuts its tiles evenly across the
        most partitions it can (``spread_partitions``), an operand of one
        element copied onto each; any other puts its rows on the
        partitions, an operand of fewer rows copied onto each partition its
        rows take.  A flat kernel spreads
        only when each stored input's tile -- its shape cut to ``out_tile``,
        a broadcast dim staying 1 -- is the output tile's size or one
        element; its runs fit the contiguous HBM runs the kernel's tiles of
        that size move in under ``tile`` (``spread_partitions``), and each
        partition's share of the tile is part of one run it lies contiguous
        in in its tensors or whole such runs (``spread_run``), the cuts the
        writer moves.  The runs are read off the shapes the kernel sees: a
        window of a wider tensor counts as its own tensor."""
        result, out_tile = self.output_tile(tile)
        rows, cols = rows_cols(out_tile)
        if not self.flat:
            return min(rows, PARTITIONS), False
        size = rows * cols
        shape = self.kernel.shapes[result]
        parts = spread_partitions(
            size,
            *window_blocks(shape, out_tile),
            runs=self._hbm_runs(tile, size),
        )
        uses = self._spread_uses(out_tile, size)
        # The planner knows of no buffer held on one partition or read by
        # TensorE, and prices a kernel spread only when every op is.
        flat = len(spread_ops(uses, held=())) == len(uses)
        whole_rows = (size // max(parts, 1)) % cols == 0
        if self.columns_join and (
            not whole_rows or not self._pieces_one_run(tile)
        ):
            # Each partition holds whole rows, so a cat's piece is a window
            # of its rows' columns, loaded from rows one stride apart.
            flat = False
        if self.input_windows and not whole_rows:
            # A window of an input's columns is read from whole rows
            # (``writer._spread_window``).
            flat = False
        if flat and (rows == 1 or self.row_op is None) and parts > 1:
            share, run = size // parts, self.spread_run(out_tile, size)
            if run is None and out_tile[-1] % share == 0:
                return parts, True
            if run is not None and (share % run == 0 or run % share == 0):
                return parts, True
        return min(rows, PARTITIONS), False

    def _hbm_runs(self, tile, size):
        """The lengths a contiguous HBM run of a kernel input or result tile
        of ``size`` elements under ``tile`` may have: each product of the
        tile's trailing extents, from any dim on (the tensor in HBM may be
        larger than the kernel's value along any dim: a window of a padded
        tensor the program passes as a view)."""
        kernel = self.kernel
        values = [p for p in kernel.inputs if p not in kernel.whole]
        runs = set()
        for value in values + list(kernel.results):
            if value not in self.axes:
                # An input read only through a load's moves.
                continue
            sizes = self.tile_of(value, tile)
            if math.prod(sizes) != size:
                continue
            runs |= {math.prod(sizes[d:]) for d in range(len(sizes))}
        return tuple(sorted(runs))

    def rows_one_stride_apart(self, spec):
        """Whether the rows of buffer ``spec``'s tile (a kernel input's
        ``InputSpec`` or a result's ``OutputSpec``) lie one stride apart in
        the HBM tensor it moves in (``hardware.hbm_rows``), which the writer
        moves a tile of rows not whole runs of 128 in two DMAs by
        (``_rows_in_two``): an input in the tensor it windows, read through
        views adding or dropping dims of one (``windowed_rows``), a result
        in the one its tiles cover (``OutputSpec.shape``).  False for an
        input whose tensor that does not say (``windowed_rows`` ``None``)
        or the kernel does not name."""
        if isinstance(spec, OutputSpec):
            shape = tuple(spec.shape)
        else:
            name = spec.source or spec.name
            node = self.kernel.node
            outer = dict(zip(self.kernel.inputs, kernel_inputs(node)))
            placeholder = next(
                (p for p in self.kernel.inputs if p.name == name), None
            )
            if placeholder is None:
                return False
            placeholder = self._outer_input(placeholder)
            if placeholder not in outer:
                return False
            shape = windowed_rows(outer[placeholder])
            if shape is None:
                return False
        sizes = tuple(spec.tile_sizes)
        sizes = (1,) * (len(shape) - len(sizes)) + sizes
        return len(hbm_rows(shape, sizes)) <= 1

    def _outer_input(self, placeholder):
        """The kernel input ``placeholder`` reads: a second read's input
        (``KernelGraph.input_reads``), a piece's whole input
        (``input_pieces``), else itself."""
        kernel = self.kernel
        placeholder = kernel.input_reads.get(placeholder, placeholder)
        if placeholder in kernel.input_pieces:
            placeholder = kernel.input_pieces[placeholder][0]
        return placeholder

    def spread_run(self, out_tile, size):
        """The values a tile ``out_tile`` of ``size`` elements lies
        contiguous in in its tensors: the fewest over the kernel's results
        and stored inputs whose tile -- its shape cut to ``out_tile``, from
        the last dim -- holds ``size`` elements (``tile_run``), an input in
        the tensor it windows (``windowed_shape``).  ``None`` when one of
        them may lie in a tensor of unknown shape: an input a view
        regroups, or results the model stores into a wider buffer
        (``WIDER_STORES``); a run then holds the tile's last dim or whole
        multiples of it, no more known."""
        node = self.kernel.node
        stored = [node] + [u for u in node.users if u.target is getitem]
        if any(u.target in WIDER_STORES for n in stored for u in n.users):
            return None
        fulls = [tuple(self.kernel.shapes[r]) for r in self.kernel.results]
        outer = dict(zip(self.kernel.inputs, kernel_inputs(node)))
        for placeholder in self.stored_inputs:
            source = self._outer_input(placeholder)
            if source not in outer:
                return None
            fulls.append(windowed_shape(outer[source]))
        if None in fulls:
            return None
        runs = []
        for full in fulls:
            cut = [min(d, t) for d, t in zip(full[::-1], out_tile[::-1])]
            tile = tuple(reversed(cut))
            if math.prod(tile) == size:
                runs.append(tile_run(tile, full[len(full) - len(tile) :]))
        return min(runs, default=size)

    def _spread_uses(self, out_tile, size):
        """The ``SpreadUse`` of each of the kernel's ops but its views, for
        an output tile ``out_tile`` of ``size`` elements: flat when each
        stored input it reads (through views) has a tile -- its shape cut
        to ``out_tile``, a broadcast dim staying 1 -- of ``size`` elements
        or one; holding its result and those inputs as rows.  In a kernel
        joining a cat of the last dim (``joins_columns``) the values it
        computes and reads count too, and a window of the columns of the
        kernel's rows is flat as well."""
        stored = {
            placeholder: shape
            for placeholder, shape in zip(self.stored_inputs, self.inputs)
        }
        uses = []
        for op in self.computed:
            if is_nop(op):
                continue
            sources = set()
            for operand in op.all_input_nodes:
                while is_nop(operand) and operand.all_input_nodes:
                    operand = operand.all_input_nodes[0]
                sources.add(operand)
            shapes = dict(
                (source, stored[source])
                for source in sources
                if source in stored
            )
            if self.columns_join:
                # Values the kernel computes differ in size too (a cat's
                # pieces, a broadcast operand): each, and the op's own
                # result, is read or written cut across the partitions.
                shapes.update(
                    (value, self.kernel.shapes[value])
                    for value in (*sources, op)
                    if value not in stored and value in self.kernel.shapes
                )
            tiles = {
                value: tuple(
                    min(d, t) for d, t in zip(shape[::-1], out_tile[::-1])
                )[::-1]
                for value, shape in shapes.items()
            }
            uses.append(
                SpreadUse(
                    all(
                        math.prod(t) in (1, size)
                        # A window of the columns of the kernel's rows.
                        or (self.columns_join and t[:-1] == out_tile[:-1])
                        for t in tiles.values()
                    ),
                    frozenset({op.name, *(s.name for s in tiles)}),
                    frozenset({op.name, *(s.name for s in sources)}),
                )
            )
        return uses

    def groups_rows(self, op):
        """Whether ``op`` reduces groups of rows of a value the kernel
        computes (``row_groups``), which lies in rows, rather than a sum of
        every row (``sums_rows``) or a loaded operand's block sum."""
        shapes = self.kernel.shapes
        source = op.args[0] if op.args else None
        if source not in shapes or source.op == "placeholder":
            return False
        shape = shapes[source]
        return not sums_rows(op, shape) and row_groups(op, shape) is not None

    def regions(self, group, tile):
        """``TrainiumPlanner.regions``, laid out as ``row_parts`` says: on
        a tile cut across the partitions, an RMS norm's of a row so cut
        (``rms_norm_spread_tiles``) or the instruction's over ``row_parts``
        elements to a partition."""
        conv = next((op for op in group if is_depthwise(op)), None)
        if conv is not None:
            return self._depthwise_regions(conv, tile)
        norm = next((op for op in group if is_group_norm(op)), None)
        if norm is not None:
            return self._group_norm_regions(norm, group, tile)
        total = next(
            (
                op
                for op in group
                if sums_rows(op, self.kernel.shapes[op.args[0]])
            ),
            None,
        )
        if total is not None:
            self.keep_rows_whole(group, tile)
            dtype = self.kernel.dtypes[total.args[0]]
            free = self.config.moving_free_max
            return as_regions(
                scratch_regions(OP_GROUP, row_sum_tiles(dtype, free))
            )
        grouped = next((op for op in group if self.groups_rows(op)), None)
        if grouped is not None:
            dtype = self.kernel.dtypes[grouped.args[0]]
            return as_regions(
                scratch_regions(OP_GROUP, group_reduce_tiles(dtype))
            )
        if self.channels_first:
            return self._channel_chain_regions(group, tile)
        parts, spread = self.row_parts(tile)
        if not spread:
            return super().regions(group, tile)
        self.keep_rows_whole(group, tile)
        cols = math.prod(self.output_tile(tile)[1]) // parts
        if self.row_op is not None:
            tiles = rms_norm_spread_tiles(cols)
        else:
            tiles = group_tiles(group_ops(group), cols)
        if any(
            math.prod(self.tile_of(operand, tile)) == 1
            and widest_bits(operand) != 32
            for op in group
            if computes(op)
            for operand in op.all_input_nodes
            if operand in self.axes
        ):
            # An operand of one element in a tile is a column on every
            # partition, which an engine reads in float32.
            tiles = set(tiles) | {SCALAR_COLUMNS}
        return as_regions(scratch_regions(OP_GROUP, tiles))

    def _depthwise_regions(self, conv, tile):
        """The scratch regions of depthwise conv ``conv``'s pass
        (``depthwise_tiles``).

        Raises:
            CannotFuse: ``tile`` holds several images of a conv whose
                channels are no whole runs of the partitions: an image's
                rows would lie on other partitions than the weight's.
        """
        spatial = len(conv_per_dim(conv, 3, "stride", 1))
        out = self.tile_of(conv, tile)
        channels = out[-spatial - 1]
        images = math.prod(out[: -spatial - 1])
        if images > 1 and channels % PARTITIONS:
            raise CannotFuse(
                f"{conv.name}: a tile of {images} images of {channels} "
                "channels, whose rows lie on other partitions than the "
                "weight's",
                not_built=True,
            )
        taps = math.prod(self.kernel.shapes[conv.args[1]][-spatial:])
        bias = isinstance(get_arg_value(conv, 2, "bias", None), torch.fx.Node)
        dtype = self.kernel.dtypes[conv.args[0]]
        free = self.config.moving_free_max
        tiles = depthwise_tiles(taps, dtype, free, bias)
        return as_regions(scratch_regions(OP_GROUP, tiles))

    def _group_norm_regions(self, norm, group, tile):
        """The scratch regions of group norm ``norm``'s pass
        (``group_norm_tiles``).

        Raises:
            CannotFuse: ``group`` holds other ops, the norm is not of
                feature maps, or ``tile`` holds several images or more
                channels than the partitions: each group's channels must
                lie on the partitions of one image's run.
        """
        if any(computes(op) for op in group if op is not norm):
            raise CannotFuse(
                f"{norm.name}: a group norm with ops in its pass",
                not_built=True,
            )
        out = self.tile_of(norm, tile)
        if len(out) != 4:
            raise CannotFuse(
                f"{norm.name}: a group norm of {len(out)}-D values",
                not_built=True,
            )
        if out[0] > 1 or out[1] > PARTITIONS:
            raise CannotFuse(
                f"{norm.name}: a group norm tile of {out[0]} images of "
                f"{out[1]} channels, more than one run of the partitions",
                not_built=True,
            )
        tiles = group_norm_tiles(math.prod(out[2:]))
        return as_regions(scratch_regions(OP_GROUP, tiles))

    def _channel_chain_regions(self, group, tile):
        """The scratch regions of the elementwise chain ``group`` in a
        kernel whose feature maps lie with their channels on the partitions
        (``channels_first``): its chain's over each chunk of a feature map's
        positions (``position_widths``), or ``TrainiumPlanner.regions``' for
        a result that is no feature map.

        Raises:
            CannotFuse: ``group`` holds a row op, which reduces a map's
                rows: in this layout, not built.
        """
        if any(op.target in ROW_OPS for op in group):
            raise CannotFuse(
                "a row op in a kernel of feature maps with their channels "
                "on the partitions",
                not_built=True,
            )
        value = next((op for op in group if computes(op)), group[-1])
        result = self.kernel.values_of(value)[-1]
        result_tile = self.tile_of(result, tile)
        if len(result_tile) != 4:
            return super(TrainiumVectorPlanner, self).regions(group, tile)
        tiles = set()
        for width in position_widths(result_tile[2:]):
            tiles |= chain_tiles(group, width)
        return as_regions(scratch_regions(OP_GROUP, tiles))


class TrainiumPoolPlanner(PoolPassPlanner, TrainiumPlanner):
    """A kernel that opens with an NCHW 2-D max pool or a global average
    pool, its feature maps laid with their channels on the partitions and
    their positions flattened beside them (``hardware.split_layouts``):
    the pool's pass -- the max of each window's taps
    (``KernelWriter.max_pool``), or each channel's sum scaled by one over
    its positions (``KernelWriter.mean_pool``) -- then the ops behind it,
    later instructions on its output tile."""

    def drafts(self, tile):
        pool = self.pool
        source = pool.args[0]
        draft = Draft(steps=[pool], reads=[source], units=("vector",))
        draft.writes.append((pool, pool))
        draft.in_place = False
        if pool.target is not MAX_POOL2D:
            # Each channel's float32 sum, a column.
            sums = {("sc", 1, F32, 1, SRAM)}
            draft.regions = as_regions(scratch_regions(POOL_GROUP, sums))
        return [draft] + self.instruction_drafts(self.later_ops, tile)
