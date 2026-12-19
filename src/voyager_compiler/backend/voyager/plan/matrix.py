"""The pass list of a kernel around a matrix op: a GEMM, a GEMV or a conv,
with the ops ahead of it (its prologue) and behind it (its epilogue).

The matrix op's pass is the unit that produces its values -- the matrix
unit, the matrix-vector unit, or the vector unit for a dot product --
with whatever ops ride its result through the vector pipeline.  A
reduction split along K is one such pass per round: the first writes the
running sum, the later ones add it in, and the ops that ride do so on the
last.
"""

import logging
import math

import torch
from torch.fx import Node
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.csr import (
    BLOCK_TABLE,
    GATHERED_DATA,
    GATHERED_INDICES,
)
from voyager_compiler.codegen.node_info import (
    PERMUTE_OP_NAMES,
    activation_transforms,
    ancestors,
    is_channels_last,
    last_two_swapped,
    op_name,
    permutation,
    quant_param_arg_nodes,
    reads_kmajor,
    weight_is_ck,
    weight_transforms,
    writes_transposed,
)
from voyager_compiler.codegen.tiling import (
    LINKED_RESULTS_META,
    CONV_L3_ORDER,
    CannotFuse,
    GEMM_L3_ORDER,
    GridLimits,
    GridTiling,
    InputSpec,
    Loop,
    ScratchSpec,
    TileConstraint,
    assign_axes,
    entry_axis,
    l3_order,
    load_moves,
    matrix_axes,
    matrix_op_followers,
    matrix_op_sides,
    reduction_rounds,
    repeated_loads,
    seed_axes_backward,
    store_views,
    total_extent,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.ops.layout import (
    NCHW_TO_NHWC,
    OIHW_TO_HWIO,
    project,
    unproject,
)
from voyager_compiler.shape_prop import get_arg_value

from .outlier import csr_block, csr_cut
from .vector import (
    HOST,
    VECTOR,
    Call,
    Draft,
    Planner,
    Tile,
    Token,
    refuse_unfetchable_reads,
)
from ..cost.pricing import ConvPass, conv_tile_limits
from ..stages import UNARY, Pipeline
from ..units import (
    MATRIX,
    MVM,
    SPMM,
    VECTOR_UNIT,
    unit_of,
    vector_unit_takes,
)

logger = logging.getLogger(__name__)

_ADD = torch.ops.aten.add.Tensor
_VIEW = torch.ops.aten.view.default

_AS_STRIDED = torch.ops.aten.as_strided.default
_CSR_KWARGS = ("A_indptr", "A_data", "A_indices")
# ``alpha`` is the product's one-element scale: the operands' global scales.
_SCALE_KWARGS = ("input_scale", "weight_scale", "alpha")
# The roles of a matrix op's block scales.
_BLOCK_SCALE_ROLES = ("input_scale", "weight_scale")
# How a refusal names a matrix op's operand, by role.
_OPERAND_NAMES = {"x": "activation", "w": "weight"}
# The ``GridLimits.whole_from`` choices of a conv on the grid, over ``(out
# rows, out columns, out channels, in channels)``: the whole conv, else its
# output rows and columns cut, each tile a conv over the halo of input rows
# and columns its outputs read, with every channel, else its output
# channels cut too.  A grouped conv's channels are its groups, which a tile
# keeps whole.
_CONV_WHOLE_FROM = (0, 2, 3)
_GROUPED_WHOLE_FROM = (0, 2)
# The bits the output controller reckons a head split's offset in one head
# in, ``row * head + element``: ``x << head_size_lg2`` keeps the 16 bits of
# its ``ac_int<16>`` row (``OutputController::write_vector_address``,
# ``src/vector_unit/OutputController.h`` lines 268-279).  A literal of every
# build.
HEAD_SPLIT_OFFSET_BITS = 16


class MatrixPlanner(Planner):
    """A kernel whose values a matrix op produces.

    Attributes:
        anchor: The matrix op.
        conv: It is a conv.
        prologue: The ops that compute its operands, in order.
        beside: The chains of ops beside it, on its inputs' tiles
            (``matrix_op_sides``), each in order.
        tail: The ops behind it, on its result's tiles, in order.
        operands: Each buffer the matrix op reads -> its role (``"x"``,
            ``"w"``, ``"bias"``, a scale or CSR keyword, ``"dq"`` for a
            riding dequantize's parameters).
        writer_splits: The matrix op's writer may store a head split its
            pass carries (``permute_kind``); without, a vector pass reads
            every head split permuted.
        batch_group: The batch axis a GEMM's grid may split into groups
            and the elements of a group (``_grouped_batch``), ``None`` for
            none.
    """

    def __init__(self, kernel, config, writer_splits=True):
        super().__init__(kernel, config)
        self.writer_splits = writer_splits
        ops = kernel.ops
        self.anchor = next(op for op in ops if is_gemm_op(op))
        anchor = self.anchor
        self.conv = is_conv2d(anchor)
        self.absorbed = set()
        self.operands = {}
        self._read_operands_of_anchor()
        self._read_again_behind()
        self.load_moves = self._input_load_moves()
        rest = self._split_ops()
        refuse_unfetchable_reads(
            kernel, self.prologue + rest, config, self.load_moves
        )
        self._assign_axes()
        self._refuse_computed_conv_window()
        self._refuse_beside_operand_loads()
        self._require_whole_blocks()
        beside = [op for chain in self.beside for op in chain]
        self.hold_reductions_whole(self.prologue + beside + self.tail)
        self.roles = {
            kernel.names[source]: role
            for source, role in self.operands.items()
            if source in kernel.names
        }
        # An operand its load moves is read from the load's own buffer.
        for value in self.load_moves:
            if value in self.operands:
                self.roles[self.load_move_name(value)] = self.operands[value]
        self.batch_group = self._grouped_batch()

    # ------------------------------------------------------------------
    # Reading the kernel
    # ------------------------------------------------------------------

    def _grouped_batch(self):
        """Which batch dim of a GEMM may its grid split into groups, and
        how many elements is a group (``MappingPoint.split_batch``)?

        A dim an operand repeats over by a group (a GQA key, its load
        reading one head per group of query heads) while a kernel input
        that follows the rows is broadcast over it (a mask added to every
        head's scores): walking a group's elements inside the row tiles
        reads that input's row tile once per group, and the repeated
        operand's tile still once per group.  A GEMM gathering an outlier
        CSR is not split: its builder indexes the batch at the grid's head.

        Returns:
            ``(axis, group size)``, or ``None`` when no dim is such.
        """
        if self.conv or self.anchor.kwargs.get("A_data") is not None:
            return None
        kernel, nb = self.kernel, self.batch_rank
        # The batch axes an input read by rows is broadcast over.
        broadcast = set()
        for value in kernel.inputs:
            if value in self.operands or value not in self.axes:
                continue
            followed = {
                entry_axis(entry)
                for entry, size in zip(self.axes[value], kernel.shapes[value])
                if size != 1
            }
            if self.m_axis in followed:
                broadcast |= set(range(nb)) - followed
        for repeat in filter(None, self.repeat.values()):
            lead = len(repeat) - 2
            for position, count in enumerate(repeat[:lead]):
                axis = nb - lead + position
                if count > 1 and axis in broadcast:
                    return axis, count
        return None

    def _refuse_computed_conv_window(self):
        """Refuse a conv whose input the kernel computes (a prologue, not a
        kernel input nor a load's moved tile) when an output reads a halo:
        a window wider than one element or padding.  The halo and its fill
        are the input's load (``_conv_operand_spec``); a prologue pass writes
        the input at the extent the outputs step over, with no halo and no
        fill.

        Raises:
            CannotFuse: Such a conv, whose prologue is not built.
        """
        source = self.sources["x"]
        if not self.conv or source in self.kernel.inputs:
            return
        if source in self.load_moves:
            return
        _, (_, kernel_h, kernel_w), window = self._conv_geometry()
        if (kernel_h, kernel_w) == (1, 1) and window[1] == (0, 0):
            return
        raise CannotFuse(
            f"{self.anchor.name} reads an input the kernel computes through "
            f"a {kernel_h}x{kernel_w} window with padding {window[1]}: a "
            "prologue writing the input's halo and its fill is not built",
            not_built=True,
        )

    def _read_operands_of_anchor(self):
        """Find the buffer each operand of the matrix op is read from,
        beneath the views a load folds in: a transpose (the load swaps the
        tile's last two dims), a repeat (several grid steps read one tile,
        ``repeated_loads``) and, on a GEMV's weight, a dequantize the
        matrix-vector unit applies itself."""
        anchor = self.anchor
        repeated = repeated_loads(load_moves(self.kernel))
        self.sources = {}
        self.transposed = {}
        self.repeat = {}
        self.riding_dequantize = None
        self.weight_dequantize = None
        sparse = anchor.kwargs.get("A_data") is not None
        # The results op fusion links to a CSR consumer: its producer's,
        # once tiled, gives ``(rows, K slice, entries)`` of one block of the
        # CSR, whose K slice this GEMM's K tile must then equal; a
        # consumer tiled first (a peer) gives the tiles the CSR was cut to,
        # which this GEMM's tiles must then equal (``csr_tile``).
        links = self.kernel.node.meta.get(LINKED_RESULTS_META, {})
        producer = links.get("producer")
        self.csr_block = None if producer is None else csr_block(producer)
        self.csr_peer = links.get("peer")
        self.gathered_data = Token(GATHERED_DATA) if sparse else None
        self.gathered_indices = Token(GATHERED_INDICES) if sparse else None

        activation, transposed = activation_transforms(anchor.args[0])
        self._absorb(anchor.args[0], activation)
        self.sources["x"] = activation
        self.transposed["x"] = transposed

        weight, transposed, repeat, dequantize = weight_transforms(
            anchor.args[1], repeated
        )
        self.weight_dequantize = dequantize
        if dequantize is not None and not self._dequantize_rides(dequantize):
            # A dequantize the unit does not apply is a vector pass of its
            # own, writing the decoded weight tile: a prologue op, which
            # reads its codes through the transpose (the fetch swaps the
            # last two dims: ``has_transpose`` in fetch 0's tiled mode,
            # ``VectorFetch::send_request_0``, and its transpose buffer in
            # ``pack_response_0`` and ``feed_data_0``,
            # ``src/vector_unit/VectorFetch.h``) and the repeat (a held
            # digit of the head axis) under it.
            weight, dequantize = anchor.args[1], None
            transposed, repeat = False, None
        self._absorb(anchor.args[1], weight, keep=dequantize)
        self.riding_dequantize = dequantize
        self.sources["w"] = weight
        self.transposed["w"] = transposed
        self.repeat["w"] = repeat
        if dequantize is not None:
            tables = quant_param_arg_nodes(dequantize)
            for position, argument in enumerate(dequantize.args[1:], 1):
                if not hasattr(argument, "op") or argument in tables:
                    continue
                source, flipped, repeat, _ = weight_transforms(
                    argument, repeated
                )
                self._absorb(argument, source)
                role = f"dq{position}"
                self.sources[role] = source
                self.transposed[role] = flipped
                self.repeat[role] = repeat

        bias = get_arg_value(anchor, 2, "bias", None)
        if hasattr(bias, "op"):
            # A bias is read as it is.
            self.sources["bias"] = bias
        for name in _SCALE_KWARGS + _CSR_KWARGS:
            value = anchor.kwargs.get(name)
            if not hasattr(value, "op") or value in self.kernel.whole:
                # A constant one-element value is handed to the op as it
                # is, with no load.
                continue
            source, flipped, repeat, _ = weight_transforms(value, repeated)
            self._absorb(value, source)
            self.sources[name] = source
            self.transposed[name] = flipped
            self.repeat[name] = repeat
        for role, source in list(self.sources.items()):
            if source in self.operands:
                # One value read as two operands is read with two tile
                # maps, so each operand reads a buffer of its own: this
                # one reads a second load of an input, or the value
                # computed again.
                copy = self.kernel.read_again(source, ())
                self._read_copy(role, source, copy)
                source = copy
                self.sources[role] = source
            self.operands[source] = role

    def _read_copy(self, role, source, copy):
        """Have the operand of ``role`` read ``copy`` where it read
        ``source``: the view of its load that read ``source``, or the
        operand itself, takes the copy, so a computed copy is computed
        (the other operand keeps reading ``source``)."""
        anchor = self.anchor
        if role == "x":
            reader, key = anchor, 0
        elif role == "w":
            reader, key = anchor, 1
        elif role == "bias" and len(anchor.args) > 2:
            reader, key = anchor, 2
        elif role.startswith("dq"):
            reader, key = self.riding_dequantize, int(role[len("dq") :])
        else:
            # A keyword: the bias, a scale or a CSR array.
            reader, key = anchor, role
        node = reader.kwargs[key] if isinstance(key, str) else reader.args[key]
        while node is not source:
            reader, key, node = node, 0, node.args[0]
        if isinstance(key, str):
            reader.update_kwarg(key, copy)
        else:
            reader.update_arg(key, copy)

    def tile_readers(self, placeholder):
        """``Planner.tile_readers`` but the matrix op, a riding dequantize
        and the views a load folds in, whose loads ``dma_streams`` counts
        itself."""
        apart = self.absorbed | {self.anchor, self.riding_dequantize}
        return [
            reader
            for reader in self.kernel.readers(placeholder)
            if reader not in apart
        ]

    def dma_streams(self):
        """``Planner.dma_streams``, with a load per kernel input the matrix
        op reads and per view a prologue op reads through its load.  A
        sparse GEMM's outlier values and column indices are each gathered
        by DMA into staging, and its table of block positions is loaded
        whole before the loop."""
        kernel = self.kernel
        operands = [
            source
            for source in self.operands
            if source in kernel.names and source not in kernel.whole
        ]
        # A swap an operand's load folds in that another op reads too is
        # loaded again for it (``_input_load_moves``).
        again = sum(
            move.nodes[0] in self.absorbed for move in self.load_moves.values()
        )
        streams = super().dma_streams() + len(operands)
        streams += again
        if self.gathered_data is not None:
            streams += 1
        return streams

    def _absorb(self, argument, source, keep=None):
        """Record the view ops between ``source`` and the operand
        ``argument`` as folded into the load, all but ``keep``."""
        node = argument
        while node is not source:
            if node is not keep:
                self.absorbed.add(node)
            node = node.args[0]

    def _dequantize_rides(self, dequantize):
        """Whether the matrix-vector unit applies ``dequantize`` itself, so
        it rides the matrix pass with no scratch tile: the kernel is a GEMV
        on that unit, not a dot product on the vector unit, which cannot
        scale its weight; the dequantize is on the weight; and its scale
        groups a block of output features per position along the reduction
        (``weight_dequant`` in ``MatrixVectorUnit::process_weights``,
        ``src/matrix_vector_unit/MatrixVectorUnit.h``).  A riding dequantize
        whose block is not the vector lanes is logged as a warning."""
        anchor, kernel = self.anchor, self.kernel
        if not self._on_matrix_vector_unit():
            return False
        block = get_arg_value(dequantize, 4, "block_size", None)
        axes = get_arg_value(dequantize, 3, "axes", None)
        if not block or not axes:
            return False
        rank = len(kernel.shapes[dequantize])
        feature_dim = rank - 1 if weight_is_ck(anchor) else rank - 2
        if {axis % rank for axis in axes} != {feature_dim}:
            return False
        lanes = self.config.vector_lanes
        if block != lanes:
            # The unit reads one scale and zero point per lane per block of
            # its template parameter ``bs`` output rows
            # (``MatrixVectorUnit::process_weights``,
            # ``src/matrix_vector_unit/MatrixVectorUnit.h``), the vector
            # lanes.
            logger.warning(
                "%s: a weight dequantize riding the matrix-vector unit "
                "blocks %d output features, but the unit's block is %d",
                kernel.node.name,
                block,
                lanes,
            )
        return True

    def _on_matrix_vector_unit(self):
        """Does the matrix op, untiled, run on the matrix-vector unit
        (``unit_of``)?"""
        return unit_of(self.anchor, self.config).unit == MVM

    def _split_ops(self):
        """Set ``prologue`` to the ops the operands are computed by, and
        return the others, in order, leaving out the views a load folds
        in, a dequantize that rides and an op no kernel result is computed
        from."""
        kernel, anchor = self.kernel, self.anchor
        # A value made again for its readers leaves the first copy, made
        # again once more, read by no result: no pass computes it.
        live = set()
        for result in kernel.results:
            live |= ancestors(result) | {result}
        ops = [
            op
            for op in kernel.ops
            if any(value in live for value in kernel.values_of(op))
        ]
        upstream = self._upstream()
        apart = self.absorbed | {anchor, self.riding_dequantize}
        apart |= {n for move in self.load_moves.values() for n in move.nodes}
        self.prologue = [op for op in ops if op in upstream and op not in apart]
        return [op for op in ops if op not in upstream and op not in apart]

    def _input_load_moves(self):
        """The kernel inputs moved by their loads (``load_moves``) the
        kernel's ops read from the tile the load lands: a prologue op, an op
        beside or behind the matrix op, a GEMM's activation or weight, whose
        tile the load lands in the order the GEMM reads it, or a conv's input
        or its block scales permuted, repeated, or padded with the fill of
        the conv's own padding, which its halo load does too
        (``_conv_operand_spec``).  A swap of the last two
        dims the matrix op reads directly is its operand's own load
        (``_read_operands_of_anchor``), and is loaded again for any other op
        that reads it.

        Raises:
            CannotFuse: Another move a conv reads directly, or one on a
                GEMM's other operands (a bias, a scale, a CSR array), whose
                load in the operand's tiles is not built.
        """
        loading = self.absorbed | {self.anchor, self.riding_dequantize}
        found = {}
        for value, move in load_moves(self.kernel).items():
            others = [r for r in self.kernel.readers(value) if r not in loading]
            if set(move.nodes) <= self.absorbed and not others:
                # The swap an operand's own load folds in.
                continue
            role = self.operands.get(value)
            whole_block = move.region is None and not move.viewed
            conv_input = (
                self.conv
                and role in ("x", "input_scale")
                and whole_block
                and (move.pad is None or move.pad_value == self._fill(role))
            )
            gemm_operand = not self.conv and role in ("x", "w")
            gemm_scale = (
                not self.conv and role in _BLOCK_SCALE_ROLES and whole_block
            )
            if role is not None and not (
                gemm_operand or conv_input or gemm_scale
            ):
                name = _OPERAND_NAMES.get(role, f"{role} operand")
                if self.conv and role in ("x", "input_scale"):
                    built = (
                        "a permute, a repeat or a pad of the conv's own fill"
                    )
                elif not self.conv and role in _BLOCK_SCALE_ROLES:
                    built = "a permute, a repeat or a pad"
                else:
                    built = "the swap of its last two dims"
                raise CannotFuse(
                    f"{value.name} moves kernel input {move.source.name} "
                    f"into the matrix op's {name}; a load of that operand's "
                    f"tiles doing other than {built} is not built",
                    not_built=True,
                )
            found[value] = move
        return found

    def _upstream(self):
        """The values the matrix op's operands are computed from, the
        kernel inputs among them, and the operands themselves."""
        upstream = set()
        for source in self.sources.values():
            upstream |= ancestors(source) | {source}
        return upstream

    def _ahead(self):
        """The values the operands are computed from, the views a load
        folds in and a dequantize that rides: what the ops behind the
        matrix op are not linked through (``matrix_op_followers``)."""
        ahead = self._upstream() | self.absorbed
        if self.riding_dequantize is not None:
            ahead.add(self.riding_dequantize)
        return ahead

    def _read_again_behind(self):
        """Read once per side each value both sides of the matrix op read:
        a kernel input or value the operands are computed from follows the
        operand's tile map ahead of the matrix op, and the result's in the
        ops its result reaches (``matrix_op_followers``) that also read
        it, so those read a second load of the input, or the value
        computed again (``KernelGraph.read_again``).  Any other op reads
        it as it is (``matrix_op_sides``): beside the matrix op, on the
        operand's tiles, or behind it in a chain that reads no value
        following the reduction axis, whose tiles are the same on both
        sides."""
        kernel = self.kernel
        upstream = self._upstream()
        followers = matrix_op_followers(kernel, self.anchor, self._ahead())
        for value in sorted(upstream, key=list(kernel.graph.nodes).index):
            if value in kernel.whole or value not in kernel.shapes:
                continue
            readers = [r for r in kernel.readers(value) if r in followers]
            if readers:
                kernel.read_again(value, readers)

    def _assign_axes(self):
        """Name the grid axes and say which each operand, the matrix op's
        result and every value around it follows: the matrix op's own from
        its layout (``matrix_axes``), its operands' carried back through
        the prologue to the kernel inputs it reads, then every other value
        from the ops that make it."""
        anchor, kernel = self.anchor, self.kernel
        found = matrix_axes(anchor, kernel.shapes)
        if self.conv:
            (self.b_axis,) = found.batch
            self.y_axis, self.x_axis = found.y, found.x
            self.nhwc = is_channels_last(anchor)
        else:
            self.batch_rank = len(found.batch)
            self.m_axis = found.m
        self.n_axis, self.k_axis = found.n, found.k
        self.axes[anchor] = found.result
        self.axes[anchor.args[0]] = found.activation
        operands = [anchor.args[0]]
        if found.weight is not None:
            self.axes[anchor.args[1]] = found.weight
            operands.append(anchor.args[1])
        # Through the views a load folds in too, which give the kernel
        # input under them axes for any other op that reads it.
        crossed = [*self.prologue, *self.absorbed]
        for operand in operands:
            seed_axes_backward(
                kernel, operand, crossed, self.axes, self.whole_axes
            )
        # The walk reads a value with two tile maps made again on the later
        # path: an operand read through its load's views (a weight read
        # transposed) whose source the activation's prologue also reads
        # (``matmul(w * 0.5, w.t())``) then reads a second load of it, which
        # takes the operand's role; the prologue keeps the first.
        for role, operand in zip(("x", "w"), operands):
            source = operand
            while source in self.absorbed or source is self.riding_dequantize:
                source = source.args[0]
            if source is not self.sources[role]:
                del self.operands[self.sources[role]]
                self.operands[source] = role
                self.sources[role] = source
        # A value read with two tile maps was made again on the way.
        self._split_ops()
        assign_axes(kernel, self.prologue, self.axes, self.whole_axes)
        # The ops behind and beside the matrix op in one walk, in graph
        # order: a kernel input a chain beside it reads may take its axes
        # from an op behind it.  Each part of a dim the views on a store's
        # path split holds the digit of its axis.
        assign_axes(
            kernel,
            self._split_ops(),
            self.axes,
            self.whole_axes,
            stored_views=store_views(kernel),
        )
        # A value read with two tile maps was made again on the way, and a
        # copy made again since is read by no op.
        self.tail, self.beside = matrix_op_sides(
            kernel,
            anchor,
            self._split_ops(),
            self._ahead(),
            self.axes,
            self.k_axis,
        )

    def _refuse_beside_operand_loads(self):
        """Refuse a chain beside the matrix op that reads a value one of
        its operands is computed from when that operand's load is not a
        plain tile of it -- a transposed or repeated load, or
        a conv's input whose tiles do not cover each element once
        (``_uneven_input_dim``) -- since no beside pass reads such a tile.
        A chain on a plainly loaded operand (a GEMM's activation, its
        weight in the layout it is stored in, a 1x1 or patch conv's input)
        is built.

        Raises:
            CannotFuse: Such a chain, which is not built.
        """
        unplain = {}
        for role, source in self.sources.items():
            loads = [
                how
                for how, layout in (
                    ("transposed", self.transposed),
                    ("repeated", self.repeat),
                )
                if layout.get(role)
            ]
            if loads:
                name = _OPERAND_NAMES.get(role, f"{role} operand")
                what = f"its {name}, loaded {' and '.join(loads)}"
                for value in ancestors(source) | {source}:
                    unplain.setdefault(value, what)
        uneven = self._uneven_input_dim() if self.conv else None
        if uneven is not None:
            dim, reason = uneven
            activation = self.sources["x"]
            what = (
                "a conv's input, whose tiles do not cover each element once "
                f"along its {dim}: {reason}"
            )
            for value in ancestors(activation) | {activation}:
                unplain.setdefault(value, what)
        for chain in self.beside:
            for operand in (o for op in chain for o in op.all_input_nodes):
                if operand not in unplain:
                    continue
                raise CannotFuse(
                    f"{chain[0].name} runs beside the matrix op on "
                    f"{unplain[operand]}: not a plain tile (fusion README, "
                    "Ops beside a matrix op)",
                    not_built=True,
                )

    def _uneven_input_dim(self):
        """Along which spatial dim do a conv's input tiles not cover each
        input element exactly once, and why?  They do when, along every
        spatial dim, the window is its stride, undilated and unpadded, and
        the windows reach the input's end; ``None`` then.

        Returns:
            ``(dim, reason)``, the first such dim (``"rows"`` or
            ``"columns"``) and, in words, what breaks the cover there: a
            padding, a dilated window (it skips the elements between its
            taps), a window wider than the stride (tiles overlap: the
            halo), a narrower one (tiles skip elements), or windows that
            stop short of the input's end.
        """
        anchor, kernel = self.anchor, self.kernel
        dims = NCHW_TO_NHWC if self.nhwc else None
        inputs = unproject(kernel.shapes[anchor.args[0]], dims)[2:]
        (_, _, _, *outputs), (_, *taps), window = self._conv_geometry()
        for dim, size, out, tap, step, pad, spread in zip(
            ("rows", "columns"), inputs, outputs, taps, *window
        ):
            if pad:
                return dim, f"a padding of {pad}"
            if tap > 1 and spread > 1:
                return dim, f"a window dilated by {spread}"
            if tap > step:
                return dim, f"a window of {tap} over a stride of {step}"
            if tap < step:
                return dim, f"a window of {tap} under a stride of {step}"
            if out * step != size:
                return dim, f"{out} windows of {tap} over {size} elements"
        return None

    def _require_whole_blocks(self):
        """Check that an MX matrix op's reduction is whole blocks: its
        scales hold one entry per block, and a tile of it then holds whole
        blocks, either as the whole axis or as a multiple of the block
        (``axis_multiples``).

        Raises:
            NotImplementedError: An MX GEMM or conv whose reduction is not a
                whole number of blocks, whose scale would cover a partial
                block.
        """
        block = self.anchor.kwargs.get("block_size")
        if block is None:
            return
        if self.conv:
            reduction = self._conv_geometry()[0][1]
        else:
            reduction = self._gemm_extents()[3]
        if reduction % block:
            kind = "conv" if self.conv else "GEMM"
            raise NotImplementedError(
                f"{self.anchor}: an MX {kind} over a reduction of {reduction}, "
                f"not a whole number of its {block}-element blocks: a scale "
                "covering a partial block is not built"
            )

    # ------------------------------------------------------------------
    # Tilings
    # ------------------------------------------------------------------

    def axis_multiples(self, extents, windowed=()):
        """``PassPlanner.axis_multiples``, and the reduction's tile holds
        whole microscaling blocks of the matrix op's operands, whose scales
        hold one element per block."""
        multiples = super().axis_multiples(extents, windowed)
        block = self.anchor.kwargs.get("block_size") or 1
        multiples[self.k_axis] = math.lcm(multiples[self.k_axis], block)
        return multiples

    def tiling_key(self, tiling):
        if isinstance(tiling, GridTiling):
            return tiling
        loops = (Loop.OX, Loop.OY, Loop.OC, Loop.IC)
        return (
            tuple(total_extent(tiling, loop, 2) for loop in loops),
            tuple(tiling.loop_blockings[loop][3] for loop in loops),
            self._l3_order(tiling),
            tiling.split_batch,
        )

    def _l3_order(self, mapping):
        """The order ``mapping`` loops the non-reduction grid dims in,
        outermost first; the canonical one before the search has ordered
        them."""
        canonical = CONV_L3_ORDER if self.conv else GEMM_L3_ORDER
        if mapping.loop_orders is None:
            return canonical
        return l3_order(mapping, self.conv)

    def tile(self, tiling):
        if self.conv:
            return self._conv_tile(tiling)
        return self._gemm_tile(tiling)

    def _gemm_extents(self):
        """A GEMM's untiled ``(batch dims, rows, output features,
        reduction)``."""
        anchor, kernel = self.anchor, self.kernel
        batch = kernel.shapes[anchor][: self.batch_rank]
        activation = kernel.shapes[anchor.args[0]]
        rows, reduction = activation[-2:]
        if reads_kmajor(anchor):
            reduction, rows = activation[-2:]
        logical = kernel.shapes[anchor][-2:]
        features = logical[0] if writes_transposed(anchor) else logical[1]
        return tuple(batch), rows, features, reduction

    def grid_limits(self, lanes):
        """What the grid search may cut the kernel into.  A GEMM is cut
        over ``(rows, reduction, output features)``, each tile whole
        blocks, and both the reduction and the features whole lane
        groups: the vector unit fetches and reduces a GEMV's products in
        whole lane-wide vectors.  On the matrix-vector unit the reduction
        is also whole chunks of that unit's width: it fetches each output's
        reduction in such chunks and zeroes the lanes past its end
        (``MatrixVectorUnit::fetch_weights`` / ``process_inputs``,
        ``src/matrix_vector_unit/MatrixVectorUnit.h``), so a partial chunk
        costs a whole one.  A conv on the grid is one tile when it fits,
        else cut along its output rows and columns, then its output
        channels unless it is grouped (``_CONV_WHOLE_FROM``), each in the
        multiples and widths its toolchain tiling takes
        (``conv_tile_limits``).  A
        CSR cut to
        another consumer pins the rows and the reduction to that
        consumer's tiles.  The reduction is a whole number of lane groups:
        ``transform`` pads a matrix op's operands to them.  A GEMM's tile
        holds one row: both units take one row per dispatch, as the mapper
        runs a dispatched GEMM of more rows on the systolic array
        (``is_fc_layer``, ``runtime/GraphUtils.h``).
        """
        if self.conv:
            (_, channels, features, out_h, out_w), _, _ = self._conv_geometry()
            shape = (out_h, out_w, features, channels)
            conv = self.grid_matrix_pass(GridTiling(shape, (1, 1, 1, 1)))[3]
            (_, stride_w), _, _ = self._conv_geometry()[2]
            limits = conv_tile_limits(conv, stride_w, self.config)
            whole_from = (
                _GROUPED_WHOLE_FROM if conv.groups != 1 else _CONV_WHOLE_FROM
            )
            largest = None
            if limits.widest is not None:
                largest = {1: limits.widest}
            return GridLimits(
                shape,
                (*limits.multiples, 1),
                whole_from,
                largest=largest,
            )
        batch, rows, features, reduction = self._gemm_extents()
        shape = (rows, reduction, features)
        multiples = self.axis_multiples(batch + (rows, features, reduction))
        m, n, k = self.m_axis, self.n_axis, self.k_axis
        reduction_multiple = math.lcm(lanes, multiples[k])
        if self._on_matrix_vector_unit():
            reduction_multiple = math.lcm(
                reduction_multiple, self.config.matrix_vector_lanes
            )
        pinned = None
        if self.csr_peer is not None:
            pinned = dict(enumerate(self.csr_tile()))
        elif self.csr_block is not None:
            pinned = {1: self.csr_block[1]}
        return GridLimits(
            shape,
            (
                multiples[m],
                reduction_multiple,
                math.lcm(lanes, multiples[n]),
            ),
            pinned=pinned,
            largest={0: 1},
        )

    def constraint(self):
        """The ``TileConstraint`` the matrix search runs under: each loop's
        tile a whole number of the blocks its values hold, and the rows
        and the reduction exactly the tiles a CSR it consumes was cut to
        for another consumer.  Once the CSR's producer is tiled, the rows
        are a whole number of its blocks and the reduction its K slice."""
        if self.conv:
            (batch, channels, features, out_h, out_w), _, _ = (
                self._conv_geometry()
            )
            extents = (batch, features, out_h, out_w, channels)
            loops = {
                self.n_axis: Loop.OC,
                self.y_axis: Loop.OY,
                self.x_axis: Loop.OX,
                self.k_axis: Loop.IC,
            }
        else:
            batch, rows, features, reduction = self._gemm_extents()
            extents = batch + (rows, features, reduction)
            loops = {
                self.m_axis: Loop.OX,
                self.n_axis: Loop.OC,
                self.k_axis: Loop.IC,
            }
        windowed = self._windowed_values() if self.conv else ()
        multiples = self.axis_multiples(extents, windowed)
        pairs = tuple(
            sorted(
                (loop, multiples[axis])
                for axis, loop in loops.items()
                if multiples[axis] > 1
            )
        )
        exact = ()
        if self.csr_peer is not None:
            row_tile, k_tile = self.csr_tile()
            exact = ((Loop.IC, k_tile), (Loop.OX, row_tile))
        elif self.csr_block is not None:
            block_rows, k_slice, _ = self.csr_block
            exact = ((Loop.IC, k_slice),)
            if block_rows > 1:
                pairs += ((Loop.OX, block_rows),)
        if not pairs and not exact:
            return None
        return TileConstraint(exact=exact, multiple=pairs)

    def _windowed_values(self):
        """The values a conv reads through its window: its activation and
        those its prologue computes the activation from.  Their spatial
        dims are the input's, longer than the output's by the window and
        the stride, so their extents say nothing of the blocks a tile must
        hold whole (``axis_multiples``' ``windowed``)."""
        prologue = set(self.prologue)
        found, stack = set(), [self.anchor.args[0]]
        while stack:
            value = stack.pop()
            if not isinstance(value, Node) or value in found:
                continue
            found.add(value)
            if value in prologue:
                stack.extend(value.all_input_nodes)
        return tuple(found)

    def grid_matrix_pass(self, tiling):
        """What the matrix op's pass on the systolic array runs over on one
        step of grid ``tiling``, which no mapping cut (a conv built whole):
        ``(reduction, positions, features, conv)``, the products one output
        sums, the output positions and output features of the step's tile,
        and the tile's ``ConvPass``."""
        _, (per_group, kernel_h, kernel_w), _ = self._conv_geometry()
        tile_y, tile_x, tile_n, tile_k = tiling.tile_sizes
        groups = get_arg_value(self.anchor, 6, "groups", 1)
        channels = per_group if groups != 1 else tile_k
        conv = ConvPass(
            channels=channels,
            groups=groups,
            kernel=(kernel_h, kernel_w),
            batch=1,
            output=(tile_y, tile_x),
            features=tile_n,
        )
        reduction = channels * kernel_h * kernel_w
        return reduction, tile_y * tile_x, tile_n, conv

    def _gemm_tile(self, tiling):
        """A GEMM's tile: each batch dim one element at a time, then the
        rows, the output features and the reduction, as a grid over
        ``(rows, reduction, features)`` or a matrix mapping cuts them.  A
        mapping splitting the batch (``MappingPoint.split_batch``) walks
        the elements of a group of the grouped batch dim
        (``batch_group``) between the output tiles and the reduction, the
        dim's grid index their groups' and theirs flattened."""
        batch, rows, features, reduction = self._gemm_extents()
        nb = self.batch_rank
        split = False
        if isinstance(tiling, GridTiling):
            tile_m, tile_k, tile_n = tiling.tile_sizes
            order = GEMM_L3_ORDER
        else:
            tile_m = total_extent(tiling, Loop.OX, 2)
            tile_n = total_extent(tiling, Loop.OC, 2)
            tile_k = total_extent(tiling, Loop.IC, 2)
            order = self._l3_order(tiling)
            split = tiling.split_batch
        counts = {"M": rows // tile_m, "N": features // tile_n}
        batch_grid, batch_dims, group = tuple(batch), tuple(range(nb)), ()
        if split:
            axis, size = self.batch_group
            batch_grid = (
                batch[:axis] + (batch[axis] // size,) + batch[axis + 1 :]
            )
            batch_dims = (
                batch_dims[:axis] + ((axis, nb + 2),) + batch_dims[axis + 1 :]
            )
            group = (size,)
        grid = (
            batch_grid
            + tuple(counts[d] for d in order)
            + group
            + (reduction // tile_k,)
        )
        grid_m, grid_n = (nb + order.index(d) for d in GEMM_L3_ORDER)
        return Tile(
            batch + (rows, features, reduction),
            (1,) * nb + (tile_m, tile_n, tile_k),
            batch_dims + (grid_m, grid_n, nb + 2 + len(group)),
            grid,
        )

    def _conv_geometry(self):
        """A conv's untiled extents and window: ``(batch, in channels, out
        channels, out rows, out columns)``, its weight's ``(channels per
        group, kernel rows, kernel columns)`` and its stride, padding and
        dilation pairs."""
        anchor, kernel = self.anchor, self.kernel
        dims = NCHW_TO_NHWC if self.nhwc else None
        grouped = get_arg_value(anchor, 6, "groups", 1) != 1
        weight_dims = OIHW_TO_HWIO if self.nhwc and not grouped else None
        batch, channels, _, _ = unproject(kernel.shapes[anchor.args[0]], dims)
        features, per_group, kernel_h, kernel_w = unproject(
            kernel.shapes[self.sources["w"]], weight_dims
        )
        out_h, out_w = unproject(kernel.shapes[anchor], dims)[2:]
        window = (
            _pair(get_arg_value(anchor, 3, "stride", 1)),
            _pair(get_arg_value(anchor, 4, "padding", 0)),
            _pair(get_arg_value(anchor, 5, "dilation", 1)),
        )
        return (
            (batch, channels, features, out_h, out_w),
            (per_group, kernel_h, kernel_w),
            window,
        )

    def _conv_tile(self, tiling):
        """A conv's tile: one image per step, as its mapping holds one
        (``MatrixLayer``), then output channels, rows and columns in the
        mapping's order, the input channels innermost; a grid cuts
        ``(rows, columns, out channels, in channels)``."""
        (batch, channels, features, out_h, out_w), _, _ = self._conv_geometry()
        if isinstance(tiling, GridTiling):
            tile_y, tile_x, tile_n, tile_k = tiling.tile_sizes
            order = CONV_L3_ORDER
        else:
            tile_y = total_extent(tiling, Loop.OY, 2)
            tile_x = total_extent(tiling, Loop.OX, 2)
            tile_n = total_extent(tiling, Loop.OC, 2)
            tile_k = total_extent(tiling, Loop.IC, 2)
            order = self._l3_order(tiling)
        counts = {
            "K": features // tile_n,
            "Y": out_h // tile_y,
            "X": out_w // tile_x,
        }
        grid = (
            (batch,) + tuple(counts[d] for d in order) + (channels // tile_k,)
        )
        grid_n, grid_y, grid_x = (1 + order.index(d) for d in CONV_L3_ORDER)
        return Tile(
            (batch, features, out_h, out_w, channels),
            (1, tile_n, tile_y, tile_x, tile_k),
            (0, grid_n, grid_y, grid_x, 4),
            grid,
        )

    # ------------------------------------------------------------------
    # The operands' tiles
    # ------------------------------------------------------------------

    def spec_of_input(self, placeholder, tile):
        role = self.operands.get(placeholder)
        if role is None:
            return self.input_spec(placeholder, tile)
        if role in ("A_data", "A_indices"):
            # A packed stream, addressed by values known only at run time:
            # it stays in DRAM and the builder gathers from it.
            return None
        if self.conv:
            return self._conv_operand_spec(placeholder, role, tile)
        return self._gemm_operand_spec(placeholder, role, tile)

    def _gemm_operand_spec(self, placeholder, role, tile):
        """The tile of one operand of a GEMM: its batch dims one element
        each, broadcast where it has one for many, and its matrix dims in
        the order the op reads them."""
        anchor, kernel = self.anchor, self.kernel
        m, n, k = self.m_axis, self.n_axis, self.k_axis
        block = anchor.kwargs.get("block_size") or 1
        tile_m, tile_n, tile_k = (tile.sizes[a] for a in (m, n, k))
        weight_dims = (k, n) if weight_is_ck(anchor) else (n, k)
        sizes = {m: tile_m, n: tile_n, k: tile_k}
        if role == "bias":
            dims, trailing = (n,), (tile_n,)
        elif role == "x":
            dims = (k, m) if reads_kmajor(anchor) else (m, k)
            trailing = tuple(sizes[a] for a in dims)
        elif role == "input_scale":
            dims = (m, k)
            trailing = (tile_m, tile_k // block)
        elif role == "weight_scale":
            dims = weight_dims
            sizes[k] = tile_k // block
            trailing = tuple(sizes[a] for a in dims)
        elif role == "w":
            dims = weight_dims
            trailing = tuple(sizes[a] for a in dims)
        elif role.startswith("dq"):
            # A riding dequantize's scale and zero point dice with the
            # weight, each blocked axis divided by the block, a partial
            # block counting as one.
            dequantize = self.riding_dequantize
            rank = len(kernel.shapes[dequantize])
            blocked = {
                axis % rank for axis in get_arg_value(dequantize, 3, "axes")
            }
            dq_block = get_arg_value(dequantize, 4, "block_size")
            dims = weight_dims
            for position, axis in enumerate(dims):
                if rank - 2 + position in blocked:
                    sizes[axis] = math.ceil(sizes[axis] / dq_block)
            trailing = tuple(sizes[a] for a in dims)
        elif role == "A_indptr":
            return self._row_pointer_spec(placeholder, tile)
        elif role == "alpha":
            # A one-element value computed at run time: every step reads
            # the same tile of it.
            shape = kernel.shapes[placeholder]
            return InputSpec(
                shape,
                (None,) * len(shape),
                (True,) * len(shape),
                name=kernel.names[placeholder],
                dtype=kernel.dtypes[placeholder],
                logical_dtype=kernel.logical[placeholder],
            )
        else:
            # Every role ``_read_operands_of_anchor`` names has a tile.
            raise RuntimeError(
                f"{kernel.node.name}: a GEMM operand's role {role!r} has no "
                "tile"
            )

        shape = kernel.shapes[placeholder]
        lead = len(shape) - len(trailing)
        nb = self.batch_rank
        batch_dims = tuple(range(nb - lead, nb))
        broadcast = tuple(
            shape[i] == 1 and tile.extents[axis] != 1
            for i, axis in enumerate(batch_dims)
        )
        spec = InputSpec(
            (1,) * lead + trailing,
            tuple(tile.grid_dims[axis] for axis in batch_dims + dims),
            broadcast + (False,) * len(trailing),
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )
        move = self.load_moves.get(placeholder)
        if move is not None:
            # Block scales their load moves (``_input_load_moves``): the
            # tile is cut from the input under the moves.
            spec.name = self.load_move_name(placeholder)
            spec.source = kernel.names[self._loaded_from(move)]
            spec.permutation = move.permutation
            spec.repeat = move.repeat
            if move.pad is not None:
                # A padded block is clipped to the input's extent and
                # filled around it, as a padded operand's load is.
                spec.pad = move.pad
                spec.pad_value = move.pad_value
                spec.bounds = move.bounds
            return spec
        spec.name = kernel.names[placeholder]
        if self.transposed.get(role, False):
            spec.permutation = tuple(last_two_swapped(len(spec.tile_sizes)))
        spec.repeat = self.repeat.get(role)
        return spec

    def csr_tile(self):
        """``(row tile, K tile)`` the CSR this GEMM consumes was cut to for
        the consumer tiled before it (``csr_peer``)."""
        _, rows, _, reduction = self._gemm_extents()
        return csr_cut(self.csr_peer, rows, reduction)

    def csr_geometry(self, tile):
        """``(blocks per row tile, span, table shape)`` of the outlier CSR
        the GEMM consumes: how many of the producer's row blocks one row
        tile gathers, the entries they may hold together, and the shape of
        the table of block positions.

        A block's rows and entries are the producer's (``csr_block``, from
        the producer's result linked to the kernel when the planner was
        made); until the producer is tiled, a row tile is taken as one
        block holding its share of the declared stream.

        Raises:
            CannotFuse: The row tile is not a whole number of the CSR's
                blocks, or a block has room for no entry, which the sparse
                gather is not built for (it sizes each copy by the block's
                entries, ``sparse_gemm.build_sparse_gemm``).
        """
        anchor, kernel = self.anchor, self.kernel
        batch, rows, _, reduction = self._gemm_extents()
        tile_m, tile_k = tile.sizes[self.m_axis], tile.sizes[self.k_axis]
        if self.csr_block is None:
            stream = kernel.shapes[anchor.kwargs["A_data"]][-1]
            fraction = stream / (rows * reduction)
            block_rows, budget = tile_m, int(tile_m * tile_k * fraction)
        else:
            block_rows, _, budget = self.csr_block
        if tile_m % block_rows:
            raise CannotFuse(
                f"a row tile of {tile_m} is not a whole number of the "
                f"CSR's {block_rows}-row blocks (decided: Voyager README, "
                "Outlier GEMMs)"
            )
        if budget == 0:
            raise CannotFuse(
                f"a {block_rows}-row CSR block of a {tile_k}-wide K tile has "
                "room for no outlier entry; the sparse gather sizes its copies "
                "by the block's entries",
                not_built=True,
            )
        blocks = tile_m // block_rows
        table = batch + (reduction // tile_k, rows // block_rows)
        return blocks, blocks * budget, table

    def fixed_buffers(self, tile):
        fixed = {}
        for value in self.load_moves:
            role = self.operands.get(value)
            if self.conv and role in ("x", "input_scale"):
                # A conv's input or its scales its load moves is its halo
                # tile, moved.
                fixed[value] = self._conv_operand_spec(value, role, tile)
            elif not self.conv and role in _BLOCK_SCALE_ROLES:
                # A GEMM's block scales its load moves are the scale tile
                # the GEMM reads, moved.
                fixed[value] = self._gemm_operand_spec(value, role, tile)
            else:
                fixed[value] = self.load_move_spec(value, tile)
        if self.gathered_data is None:
            return fixed
        _, span, _ = self.csr_geometry(tile)
        kernel, anchor = self.kernel, self.anchor
        ones = (1,) * self.batch_rank
        fixed[self.gathered_data] = ScratchSpec(
            ones + (span,),
            kernel.dtypes[anchor.kwargs["A_data"]],
            name=GATHERED_DATA,
        )
        fixed[self.gathered_indices] = ScratchSpec(
            ones + (span,),
            kernel.dtypes[anchor.kwargs["A_indices"]],
            name=GATHERED_INDICES,
        )
        return fixed

    def _row_pointer_spec(self, placeholder, tile):
        """The row pointers of an outlier CSR: one continuous array per K
        slice, so a tile is a row range of it -- its rows plus one entry,
        overlapping its neighbour by the entry both share."""
        kernel = self.kernel
        nb = self.batch_rank
        tile_m = tile.sizes[self.m_axis]
        grid_k = tile.grid_dims[self.k_axis]
        grid_m = tile.grid_dims[self.m_axis]
        return InputSpec(
            (1,) * nb + (1, tile_m + 1),
            tuple(range(nb)) + (grid_k, grid_m),
            (False,) * (nb + 2),
            strides=(1,) * nb + (1, tile_m),
            name=kernel.names[placeholder],
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )

    def _conv_operand_spec(self, placeholder, role, tile):
        """The tile of one operand of a conv.  The input and its block
        scales are the halo the tile's outputs read, stepped by the output
        tile times the stride and padded on load; the weight holds its
        kernel whole."""
        anchor, kernel = self.anchor, self.kernel
        _, (per_group, kernel_h, kernel_w), window = self._conv_geometry()
        (stride_h, stride_w), (pad_h, pad_w), (dil_h, dil_w) = window
        batch, tile_n, tile_y, tile_x, tile_k = tile.sizes
        grid_b, grid_n, grid_y, grid_x, grid_k = tile.grid_dims
        dims = NCHW_TO_NHWC if self.nhwc else None
        grouped = get_arg_value(anchor, 6, "groups", 1) != 1
        weight_dims = OIHW_TO_HWIO if self.nhwc and not grouped else None
        block = anchor.kwargs.get("block_size") or 1
        halo_h = (tile_y - 1) * stride_h + dil_h * (kernel_h - 1) + 1
        halo_w = (tile_x - 1) * stride_w + dil_w * (kernel_w - 1) + 1
        rounds = tile.grid[grid_k]
        named = dict(
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )
        # An input its load moves is cut from the input under the move.
        move = self.load_moves.get(placeholder)
        bounds = tuple(kernel.shapes[placeholder])
        if move is None:
            named["name"] = kernel.names[placeholder]
        else:
            source = kernel.input_reads.get(move.source, move.source)
            named["name"] = self.load_move_name(placeholder)
            named["source"] = kernel.names[source]
            named["permutation"] = move.permutation
            named["repeat"] = move.repeat
            # A repeated dim is read from the input's own extent.
            repeat = move.repeat or (1,) * len(bounds)
            bounds = move.bounds or tuple(
                size // count for size, count in zip(bounds, repeat)
            )
        if role in ("x", "input_scale"):
            channels = tile_k if role == "x" else tile_k // block
            sizes = project((batch, channels, halo_h, halo_w), dims)
            for size, count in zip(sizes, named.get("repeat") or ()):
                if count != 1 and size != 1:
                    raise CannotFuse(
                        f"a tile of {size} along a dim {anchor.name}'s "
                        f"{_OPERAND_NAMES.get(role, role)} repeats {count} "
                        "times holds several repeats of one element; a load "
                        "replicating them is not built",
                        not_built=True,
                    )
            pad = project((0, 0, pad_h, pad_w), dims)
            if move is not None and move.pad is not None:
                pad = tuple(own + moved for own, moved in zip(pad, move.pad))
            return InputSpec(
                sizes,
                project((grid_b, grid_k, grid_y, grid_x), dims),
                (False,) * 4,
                strides=project(
                    (batch, channels, tile_y * stride_h, tile_x * stride_w),
                    dims,
                ),
                pad=pad,
                pad_value=self._fill(role),
                bounds=bounds,
                **named,
            )
        if role == "w":
            sizes = (tile_n, per_group // rounds, kernel_h, kernel_w)
        elif role == "weight_scale":
            sizes = (tile_n, tile_k // block, kernel_h, kernel_w)
            if grouped:
                # A grouped weight's scale names its own channel extent.
                scale = unproject(kernel.shapes[placeholder], weight_dims)
                sizes = (tile_n,) + tuple(scale[1:])
        elif role == "bias":
            return InputSpec((tile_n,), (grid_n,), (False,), **named)
        else:
            # Every role ``_read_operands_of_anchor`` names for a conv has
            # a tile.
            raise RuntimeError(
                f"{kernel.node.name}: a conv operand's role {role!r} has no "
                "tile"
            )
        return InputSpec(
            project(sizes, weight_dims),
            project((grid_n, grid_k, None, None), weight_dims),
            (False,) * 4,
            **named,
        )

    def _fill(self, role):
        """What a conv's operand of ``role`` is padded with on load: its
        block scales with 1; its input with 0, or for an input of codes the
        code that decodes nearest to 0."""
        if role == "input_scale":
            return 1.0
        code = self.anchor.kwargs.get("input_code")
        if hasattr(code, "op"):
            return float(code.value.abs().argmin())
        return 0.0

    def _conv_call(self, tile, target, weight, bias, kwargs, partial):
        """A conv on one round's tiles: the padding is in the load, so the
        op pads nothing, and its result is restated at the tile's dense
        strides, which a guarded pass needs."""
        anchor = self.anchor
        _, _, window = self._conv_geometry()
        stride, _, dilation = window
        groups = get_arg_value(anchor, 6, "groups", 1)
        raw = Token("conv")
        arguments = (
            self.sources["x"],
            weight,
            bias,
            list(stride),
            [0, 0],
            list(dilation),
            groups,
        )
        dims = NCHW_TO_NHWC if self.nhwc else None
        batch, tile_n, tile_y, tile_x, _ = tile.sizes
        d0, d1, d2, d3 = project((batch, tile_n, tile_y, tile_x), dims)
        dense = (d1 * d2 * d3, d2 * d3, d3, 1)
        return [
            Call(target, arguments, kwargs, raw, anchor),
            Call(
                _AS_STRIDED, (raw, [d0, d1, d2, d3], list(dense)), {}, partial
            ),
        ]

    # ------------------------------------------------------------------
    # Passes
    # ------------------------------------------------------------------

    def producer(self, tile, with_bias):
        """``(units, pipeline)`` of the matrix op's pass under ``tile``:
        the hardware it holds with nothing riding, and the vector stages
        and streams it leaves to the ops behind it.

        A product scale ``alpha`` (``linear_mx``, dense GEMMs only), one
        element and so an immediate, is a multiply at the first arithmetic
        stage, and the bias, which is added after it, is then a fetched
        operand of the second; without ``alpha`` the bias is added where
        the unit accumulates, but on a dot product, which adds it at the
        second arithmetic stage too.

        Args:
            tile: The tiling.
            with_bias: The op reads its bias on this round.
        """
        units, pipeline, bias_on_vector = self._unit_pipeline(tile)
        if self.anchor.kwargs.get("alpha") is not None:
            pipeline.reserve("mul", 0)
            units = tuple(dict.fromkeys(units + VECTOR))
            bias_on_vector = True
        if with_bias and bias_on_vector and not pipeline.reserve("add", 1):
            raise RuntimeError(
                f"{self.kernel.node.name}: no vector stage is left for the "
                "bias"
            )
        return units, pipeline

    def _unit_pipeline(self, tile):
        """``(units, pipeline, bias on vector)`` of the matrix op alone
        under ``tile``: the units it holds, the pipeline it leaves free and
        whether the vector pipeline, not the unit, adds its bias.

        Raises:
            CannotFuse: A sparse GEMM's tile has one row.  The mapper runs
                a one-row GEMM as a GEMV, on the matrix-vector or the
                vector unit (``is_fc_layer``, ``runtime/GraphUtils.h``),
                where no SpMM output is added; the SpMM unit corrects the
                systolic array's GEMM only.
        """
        anchor = self.anchor
        rows = None if self.conv else tile.sizes[self.m_axis]
        if not self.conv and anchor.kwargs.get("A_data") is not None:
            if rows == 1:
                raise CannotFuse(
                    "a sparse GEMM tile of one row runs as a GEMV, and the "
                    "SpMM unit corrects only the systolic array's GEMM "
                    "(toolchain: is_fc_layer, runtime/GraphUtils.h; "
                    "map_matrix_operation, toolchain/MatrixOps.h, connects "
                    "the SpMM output only there)"
                )
            # The sparse correction is the first arithmetic stage's second
            # input.
            pipeline = Pipeline(
                stage=UNARY, side_at_first=False, reads_buffer=False
            )
            return (MATRIX, SPMM) + VECTOR, pipeline, False
        unit = unit_of(anchor, self.config, rows).unit
        if unit == VECTOR_UNIT:
            # A dot product: the weight holds the first stage's operand
            # stream.
            pipeline = Pipeline(tensor_at_first=False, reads_buffer=False)
            return VECTOR, pipeline, True
        if unit == MVM:
            return (MVM,) + VECTOR, Pipeline(reads_buffer=False), False
        return (MATRIX,), Pipeline(reads_buffer=False), False

    def permute_kind(self, op, tile, writer=False):
        """``"store_permute"`` when a pass's writer, the output controller,
        stores ``op``'s head split (``splits_heads``) on ``tile``, else the
        base rule.  The matrix op's pass stores it when it joins that pass
        (``writer``) and the planner lets it (``writer_splits``): the
        address is the beat's whatever the pipeline did to it, so the split
        may be a kernel result or a value a later pass reads, with the ops
        ``stages.Pipeline`` allows behind it riding the pass.  A pass
        reading a buffer stores it only as a result the store DMA does not
        do (``store_moves``): the head split of a stacked linear's part, a
        slice of its tile.  The controller addresses each output beat of
        ``OC_DIMENSION`` (``pe_array_size[1]``) elements as ``head index *
        rows * head + row * head + offset``, with no term for any dim ahead
        of the swapped pair, so the tile holds one element of each such
        dim, and reckons ``row * head + offset`` in
        ``HEAD_SPLIT_OFFSET_BITS`` (``OutputController::
        write_vector_address``, ``src/vector_unit/OutputController.h``)."""
        stored = self.writer_splits if writer else op in self.kernel.results
        if stored and self.splits_heads(op) and self.moves_elements(op, tile):
            sizes = self.tile_of(op.args[0], tile)
            if (
                math.prod(sizes[:-3]) == 1
                and sizes[-3] * sizes[-1] <= 1 << HEAD_SPLIT_OFFSET_BITS
            ):
                return "store_permute"
        return super().permute_kind(op, tile, writer)

    def splits_heads(self, op):
        """Is ``op`` a head split a writer may store, on some tile?  The
        output controller relays a head split only: the two dims ahead of
        the last swap, the last stays, and the head (the last dim) is a
        power of two (``transpose_for_scores`` in
        ``OutputController::write_vector_address``,
        ``src/vector_unit/OutputController.h``; the mapper's
        ``map_matrix_operation``, ``toolchain/MatrixOps.h``) and a multiple
        of the ``OC_DIMENSION`` elements of a beat, which lies in one head.
        Its address has no term for a conv's output rows (``y``): the op is
        a GEMM, whose rows are all ``x``.  ``False`` for a split that moves
        no element on any tile, its rows or its heads one long (a GEMV's),
        which renames its tile."""
        if self.conv or op_name(op) not in PERMUTE_OP_NAMES:
            return False
        shape = self.kernel.shapes[op.args[0]]
        rank = len(shape)
        if rank < 3:
            return False
        head_split = list(range(rank))
        head_split[-3], head_split[-2] = rank - 2, rank - 3
        head = shape[-1]
        return (
            permutation(op, rank) == head_split
            and min(shape[-3:-1]) > 1
            and head & (head - 1) == 0
            and head % self.config.pe_array_size[1] == 0
        )

    def _matrix_call(self, tile, first):
        """The matrix op on one round's tiles, as the steps of its pass.

        Args:
            tile: The tiling.
            first: The round reads the bias.

        Returns:
            ``(steps, reads, value)``: the steps, the buffers they read and
            the key the round's partial is named by.
        """
        anchor = self.anchor
        sources = self.sources
        reads = [sources["x"], sources["w"]]
        steps = []
        weight = sources["w"]
        if self.riding_dequantize is not None:
            dequantize = self.riding_dequantize
            arguments = [weight]
            for position, argument in enumerate(dequantize.args[1:], 1):
                source = sources.get(f"dq{position}", argument)
                if source is not argument or f"dq{position}" in sources:
                    reads.append(source)
                arguments.append(source)
            decoded = Token("decoded")
            steps.append(
                Call(
                    dequantize.target,
                    tuple(arguments),
                    {},
                    decoded,
                    dequantize,
                )
            )
            weight = decoded
        kwargs = {}
        for name, value in anchor.kwargs.items():
            if name not in sources:
                kwargs[name] = value
            elif name == "A_data":
                # The outliers reach the op gathered into scratch tiles.
                kwargs[name] = self.gathered_data
                reads.append(self.gathered_data)
            elif name == "A_indices":
                kwargs[name] = self.gathered_indices
                reads.append(self.gathered_indices)
            elif name == "A_indptr":
                # One call consumes one K slice, so the slice axis is
                # addressing: the op takes a plain pointer array.
                pointers = Token("pointers")
                rows = tile.sizes[self.m_axis]
                shape = [1] * self.batch_rank + [rows + 1]
                steps.append(Call(_VIEW, (sources[name], shape), {}, pointers))
                kwargs[name] = pointers
                reads.append(sources[name])
            else:
                kwargs[name] = sources[name]
                reads.append(sources[name])
        target = anchor.target
        bias = sources.get("bias") if first else None
        if bias is not None:
            reads.append(bias)
        partial = Token("partial")
        if self.conv:
            steps += self._conv_call(
                tile, target, weight, bias, kwargs, partial
            )
        elif "bias" in sources:
            arguments = (sources["x"], weight, bias)
            steps.append(Call(target, arguments, kwargs, partial, anchor))
        else:
            arguments = (sources["x"], weight)
            steps.append(Call(target, arguments, kwargs, partial, anchor))
        return steps, reads, partial

    def drafts(self, tile):
        kernel, anchor = self.kernel, self.anchor
        k_dim = tile.grid_dims[self.k_axis]
        rounds = tile.grid[k_dim]
        # The running sum's rounds: the steps along K of one output tile.
        k_rounds = reduction_rounds((k_dim,), tile)
        last_guard = k_rounds.last if rounds > 1 else ()

        # The ops every round runs on its own partial: a scale ahead of the
        # running sum, which holds vector-domain values only, and a view
        # that only renames the tile's dims.
        each_round, tail = [], list(self.tail)
        while rounds > 1 and tail:
            op = tail[0]
            kind, side = self.classify(
                op, each_round[-1] if each_round else anchor, tile
            )
            held = each_round[-1] if each_round else anchor
            if (
                kind not in ("dequantize", "rename")
                or side
                or kernel.readers(held) != [op]
                or held in kernel.results
            ):
                break
            each_round.append(tail.pop(0))
        running = each_round[-1] if each_round else anchor
        # The running sum keeps the partial's dtype, which the GEMM's
        # result or the dequantize on each round gives; the vector unit adds
        # it only in a dtype it takes, else the CPU does.
        vector_adds = vector_unit_takes(kernel.dtypes[running], self.config)
        # The ops round 1 alone runs on its partial: an add of the result
        # that no stage of the last round is left for.
        on_first = []

        def round_drafts(first, accumulate, guards):
            """The passes of one round: its matrix pass, then, when the add
            of the running sum finds no stage left on it or the vector unit
            does not take its dtype, a pass of its own (the vector unit's,
            else the CPU's) that adds the partial the matrix pass writes to
            scratch; and the value the last of them holds."""
            steps, reads, partial = self._matrix_call(tile, first)
            units, pipeline = self.producer(
                tile, first and "bias" in self.sources
            )
            # The matrix op reads its operands again after the pass starts
            # writing: each output element reads a whole input row, and the
            # matrix unit fetches its input once per outer step over output
            # channels while the step before writes its output
            # (src/matrix_unit/InputController.h ``fetcher``,
            # MatrixUnitOutputController.h).  An op riding the pass reads
            # each element only ahead of the write that lands on it.
            draft = Draft(
                steps=steps,
                reads=list(reads),
                guards=guards,
                stream=pipeline,
                rereads=tuple(reads),
            )
            if self.gathered_data is not None:
                # The table of block positions the gather reads on chip.
                _, _, table = self.csr_geometry(tile)
                draft.regions = (
                    (
                        BLOCK_TABLE,
                        ScratchSpec(table, torch.int32, name=BLOCK_TABLE),
                    ),
                )
            matrix_steps = len(steps)
            value, held = partial, anchor
            for op in each_round + (on_first if first else []):
                kind, side = self.classify(op, held, tile)
                pipeline.take(kind, side)
                restated = self.restate(op, tile)
                arguments = op.args if restated is None else restated[0]
                arguments = tuple(value if a is held else a for a in arguments)
                target = op.target
                if restated is not None and len(restated) > 2:
                    target = restated[2]
                value = Token(op.name)
                draft.steps.append(
                    Call(target, arguments, dict(op.kwargs), value, op)
                )
                # A scale the model computes is a kernel input loaded on
                # every round, not an immediate.
                self._read_operands(draft, op, held)
                held = op
            drafts = [draft]
            if accumulate and not (vector_adds and pipeline.take("add", 1)):
                # The add rides no stage of the matrix pass: the partial goes
                # to scratch and the add opens a pass of its own, which reads
                # it.
                spilled = self._spilled_partial(running, tile)
                draft.writes.append((value, spilled))
                if vector_adds:
                    draft = Draft(guards=guards, stream=Pipeline())
                    # A fresh pipeline always has the add's stage and stream.
                    draft.stream.take("add", 1)
                else:
                    draft = Draft(guards=guards, units=HOST)
                draft.read(spilled)
                drafts.append(draft)
                value = spilled
            if accumulate:
                draft.read(running)
                summed = Token("sum")
                draft.steps.append(Call(_ADD, (value, running), {}, summed))
                value = summed
            matrix = drafts[0]
            if self._rides(matrix.steps[matrix_steps:], tile):
                # An op rides the matrix op's result through the pipeline.
                units = tuple(dict.fromkeys(units + VECTOR))
            matrix.units = units
            return drafts, value

        prologue = self.schedule(self.prologue, tile) if self.prologue else []
        for chain in self.beside:
            guards = self.beside_guards(chain, tile)
            prologue += self.schedule(chain, tile, guards=guards)
        if rounds == 1:
            (draft,), value = round_drafts(True, False, ())
            # Later steps name the matrix op's result by its node.
            draft.steps[-1].value = anchor
            matrix_steps = len(draft.steps)
            passes = self.schedule(tail, tile, draft, anchor, ())
            self._finish_units(draft, matrix_steps, tile)
            return prologue + passes

        if tail and self._adds_on_round_one(
            tail[0], running, round_drafts, k_rounds, tile
        ):
            # Addition commutes with the running sum: round 1 adds the
            # operand to its partial, and the sum then holds the add's value.
            on_first.append(tail.pop(0))
            running = on_first[0]
        (first,), _ = round_drafts(True, False, k_rounds.first)
        first.writes.append((first.steps[-1].value, running))
        last_round, value = round_drafts(False, True, last_guard)
        *ahead, last = last_round
        last.steps[-1].value = running
        base = len(last.steps)
        passes = self.schedule(tail, tile, last, running, last_guard)
        self._finish_units(last, base, tile)
        rides = len(last.steps) > base
        if not rides:
            # The last round does what the others do: its passes serve
            # every round after the first.
            for later in ahead + [last]:
                later.guards = k_rounds.later
            return prologue + [first] + ahead + passes
        if rounds == 2:
            return prologue + [first] + ahead + passes
        middle, value = round_drafts(False, True, k_rounds.middle)
        middle[-1].writes.append((value, running))
        return prologue + [first] + middle + ahead + passes

    def _adds_on_round_one(self, op, running, round_drafts, k_rounds, tile):
        """Does the split matrix op's round 1 add ``op``, the first op behind
        the running sum ``running``, to its partial instead of the last
        round adding it to the sum?  So when ``op`` adds an operand to
        ``running`` alone, in its dtype, and only round 1 has a stage free
        for it: the running sum's add holds the stage or the stream the
        last round would need, so there it would open a pass of its own.

        Args:
            op: The op.
            running: The value the rounds sum.
            round_drafts: ``round_drafts(first, accumulate, guards)``, the
                passes of one round and the value they leave.
            k_rounds: The K rounds' guards.
            tile: The tiling.
        """
        kernel = self.kernel
        if (
            op_name(op) != "add"
            or op.kwargs.get("alpha", 1) != 1
            or list(op.args).count(running) != 1
            or kernel.readers(running) != [op]
            or running in kernel.results
            or kernel.dtypes[op] != kernel.dtypes[running]
            or self.reads_broadcast(op, running, tile)
        ):
            return False
        kind, side = self.classify(op, running, tile)
        last_round, _ = round_drafts(False, True, k_rounds.last)
        if last_round[-1].stream.fork().take(kind, side):
            return False
        (first,), _ = round_drafts(True, False, k_rounds.first)
        return first.stream.fork().take(kind, side)

    def _spilled_partial(self, running, tile):
        """The key of the scratch tile a round's matrix pass writes its
        partial to when the add of the running sum has a pass of its own:
        the running sum's tile, of its dtype, written and read on the step
        that makes it."""
        dtype = self.kernel.dtypes[running]
        shape = self.tile_of(running, tile)
        spilled = Token("partial")
        self._row_shapes[spilled] = (shape, dtype)
        self.token_axes[spilled] = (tuple(range(len(tile.extents))),) + (
            None,
        ) * (len(shape) - 1)
        return spilled

    def _finish_units(self, draft, matrix_steps, tile):
        """Add the vector unit to a matrix pass that ops ride: a step
        behind the matrix op's own ``matrix_steps`` (``_rides``)."""
        riding = self._rides(draft.steps[matrix_steps:], tile)
        if riding and "vector" not in draft.units:
            draft.units = draft.units + VECTOR

    def _rides(self, steps, tile):
        """Whether an op of ``steps``, the steps behind a matrix op in its
        pass, runs on the vector unit: any but a view that only renames the
        tile's dims, which moves no element and takes no stage."""
        for step in steps:
            op = step.source if isinstance(step, Call) else step
            if op is None or self.classify(op, None, tile)[0] != "rename":
                return True
        return False
