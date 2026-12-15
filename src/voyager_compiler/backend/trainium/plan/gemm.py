"""The pass list of a Trainium kernel around a matmul.

One matmul writes at most 128 rows by 512 columns into PSUM, so a tile's
result arrives in pieces and an instruction moves each piece to SBUF.  The
matmul's pass is the matmul with the elementwise ops that ride that move;
the first op needing a whole row (a norm, a softmax) starts a pass of its
own on the tile in SBUF, under the last-K-step guard, and so does every op
behind it.  The ops ahead of the matmul are instructions on its operand's
tile, each a pass of its own, every step.

A reduction split over grid steps is one matmul pass per kind of round: the
first writes its product to PSUM, each later one adds its product to the
sum PSUM keeps, and the last also runs the riding ops on the sum.

The matmul's pass names every buffer its instructions use beside its
operands (``Pass.scratch``): the PSUM tiles its products land in, the tiles
a row-major activation is transposed through, the staging of an operand
loaded transposed and the regions the riding ops compute in.
"""

import functools
import math
import operator

import torch

from voyager_compiler.codegen.node_info import (
    activation_transforms,
    ancestors,
    gemm_layout,
    get_dtype_width,
    is_data_move,
    last_two_swapped,
    op_name,
    reads_kmajor,
    swaps_last_two_dims,
    weight_transforms,
    writes_transposed,
)
from voyager_compiler.codegen.tiling import (
    Call,
    CannotFuse,
    GEMM_L3_ORDER,
    GridLimits,
    GridTiling,
    InputSpec,
    Loop,
    ScratchSpec,
    Tile,
    TileConstraint,
    Token,
    assign_axes,
    load_moves,
    matrix_axes,
    matrix_op_sides,
    repeated_loads,
    seed_axes_backward,
    guard,
    l3_order,
    total_extent,
)
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.shape_prop import get_arg_value

from ..cost.gemm import (
    ACCUMULATE,
    EVICT_GROUP,
    PRODUCT_GROUP,
    RESULTS,
    TRANSPOSED,
    TRANSPOSES,
)
from .base import TrainiumPlanner, as_regions
from ..hardware import (
    ACCUMULATORS,
    ACTIVATION_LOAD,
    LOAD_STAGING,
    LOCAL,
    MX_GEMMS,
    PARTITIONS,
    QUANTIZE_MX,
    ROW_OPS,
    SRAM,
    TRANSPOSE_TILES,
    WEIGHT_LOAD,
    computes,
    extents,
    half_bank_blocks,
    op_engines,
    psum_bytes,
    row_groups,
    row_step,
    rows_cols,
    spec_bits,
    sums_rows,
)
from ..ops import RMS_NORM_KMAJOR
from .chunks import F32, chain_ops, chain_tiles, scratch_regions

_SCALE_KWARGS = ("input_scale", "weight_scale")
# The role of each operand a load may transpose, by the matmul's operand.
_LOAD_ROLES = {"x": ACTIVATION_LOAD, "w": WEIGHT_LOAD}
# The SBUF tiles a GEMM step transposes its row-major activation into rotate
# through this many slots.
ACTIVATION_SLOTS = 2


def lands_on_tensor_engine(elements, rows):
    """Whether a tile loaded transposed, ``elements`` elements of ``rows``
    stored rows each, is transposed by TensorE after a load as stored:
    TensorE reads a block from partition 0 only, so the rows of a tile of
    several elements must fill whole 128-row runs; else the DMA transposes
    it, element by element."""
    return elements == 1 or rows % PARTITIONS == 0


def _splits_last_dim(op):
    """Whether view ``op`` cuts its input's last dim into several dims
    (``[.., 768]`` as ``[.., 8, 96]``), which the writer cannot read a
    tile through."""
    if op_name(op) not in ("view", "reshape"):
        return False
    before = op.args[0].value.shape
    after = op.value.shape
    return len(before) > 0 and len(after) > 0 and after[-1] < before[-1]


def _repeats(operand, source):
    """Whether the views between ``source`` and the matmul ``operand`` read
    from it repeat it along a dim (an ``expand``, a GQA head read for
    several query heads)."""
    node = operand
    while node is not source:
        if node.target is torch.ops.aten.expand.default:
            return True
        node = node.args[0]
    return False


def row_reorder_load(move, kernel) -> bool:
    """Whether load ``move`` (``LoadMove``) only reorders and windows the
    rows of its input, keeping its last dim in place, and lands the moved
    value as it is: one access pattern of whole runs of the input lands
    it (a matmul weight read so, ``TrainiumMatrixPlanner``).  The moved
    value may also swap its last two dims (a ``Kᵀ``): the DMA lands the
    tile before the swap in whole runs, and TensorE transposes it
    (``bufferize.gemm.load_transposed``)."""
    rank = len(kernel.shapes[move.source])
    order = move.permutation or tuple(range(rank))
    return (
        rank - 1 in order[-2:]
        and move.pad is None
        and move.repeat is None
        and not move.viewed
    )


class TrainiumMatrixPlanner(TrainiumPlanner):
    """A kernel whose values a matmul produces.

    Attributes:
        anchor: The matmul.
        mx: Its operands are MX.
        sources: The buffer each operand of the matmul is read from, by
            role (``"x"``, ``"w"``, ``"bias"``, a scale keyword), beneath
            the views a load folds in.
        transposed: Whether a role's load swaps its tile's last two dims.
        repeat: The grid steps a role's dims hold one tile for.
        prologue: The ops that compute its operands, in order.
        beside: The chains of ops beside it, on its operands' tiles
            (``matrix_op_sides``), each in order.
        riding: The ops behind it that run as the move out of PSUM.
        later: The ops behind those, each an instruction on the tile in
            SBUF.
    """

    def __init__(self, kernel, config):
        super().__init__(kernel, config)
        ops = kernel.ops
        self.anchor = next(op for op in ops if is_gemm_op(op))
        anchor = self.anchor
        if gemm_layout(anchor).weight != "ck":
            raise NotImplementedError(
                f"{anchor}: a weight stored {gemm_layout(anchor)}"
            )
        self.mx = anchor.target in MX_GEMMS
        self._read_operands()
        upstream = self._upstream()
        self.prologue = [
            op for op in ops if op in upstream and op not in self.absorbed
        ]
        rest = [
            op
            for op in ops
            if op not in upstream
            and op is not anchor
            and op not in self.absorbed
        ]
        # The matmul's activation is loaded laid out for TensorE, its
        # reduction dim on the partitions, which no op behind or beside the
        # matmul reads in rows: such ops read a load of their own.
        activation = self.sources["x"]
        readers = [op for op in rest if activation in op.all_input_nodes]
        if (
            readers
            and activation.op == "placeholder"
            and activation not in kernel.whole
        ):
            kernel.read_again(activation, readers)
        self._refuse_what_is_not_built(rest)
        # A view a load folds in is the DMA's access pattern, free.
        self.refuse_views_across_partitions(self.prologue + rest)
        gemm_count = sum(1 for op in ops if is_gemm_op(op))
        self._assign_axes(rest)
        if sum(1 for op in kernel.ops if is_gemm_op(op)) > gemm_count:
            # A value behind the matmul read with two tile maps is made
            # again (``read_again``), and so was the matmul it comes from:
            # a second matmul, which the plan does not build.
            raise CannotFuse(
                "the matmul's result read with two tile maps, so the matmul "
                "made again",
                not_built=True,
            )
        tail, self.beside = matrix_op_sides(
            kernel,
            anchor,
            rest,
            upstream | self.absorbed,
            self.axes,
            self.k_axis,
        )
        self.riding = self._riding(tail)
        self.later = tail[len(self.riding) :]
        if any(_splits_last_dim(op) for op in self.later):
            raise CannotFuse(
                "a view cutting the last dim of a tile the kernel computes",
                not_built=True,
            )

    # ------------------------------------------------------------------
    # Reading the kernel
    # ------------------------------------------------------------------

    def _read_operands(self):
        """Find the buffer each operand of the matmul is read from, beneath
        the views a load folds in: a transpose (the load swaps the tile's
        last two dims) and a repeat (several grid steps read one tile,
        ``repeated_loads``).  A dequantize on the weight is an instruction
        ahead of the matmul."""
        anchor = self.anchor
        repeated = repeated_loads(load_moves(self.kernel))
        self.sources, self.transposed, self.repeat = {}, {}, {}
        self.absorbed = set()

        activation, transposed = activation_transforms(anchor.args[0])
        self._absorb(anchor.args[0], activation)
        self.sources["x"] = activation
        self.transposed["x"] = transposed
        if not transposed:
            self._read_moved_activation(activation)

        weight, transposed, repeat, dequantize = weight_transforms(
            anchor.args[1], repeated
        )
        if dequantize is not None:
            if transposed or repeat:
                raise CannotFuse(
                    "a dequantize ahead of a matmul over a transposed or "
                    "repeated weight",
                    not_built=True,
                )
            weight = anchor.args[1]
        # A weight computed from a kernel input by moves its load can do
        # (a kernel input itself is loaded, transposed or not, as it is).
        moved = (
            weight.op != "placeholder"
            and not repeat
            and dequantize is None
            and self._read_moved_weight(anchor.args[1])
        )
        if moved:
            # The load lands the matmul's operand, its last two dims swapped
            # too (``row_reorder_load``).
            weight, transposed = anchor.args[1], False
        self._absorb(anchor.args[1], weight)
        self.sources["w"] = weight
        self.transposed["w"] = transposed
        self.repeat["w"] = repeat

        bias = get_arg_value(anchor, 2, "bias", None)
        if hasattr(bias, "op"):
            self.sources["bias"] = bias
        for name in _SCALE_KWARGS:
            value = anchor.kwargs.get(name)
            if not hasattr(value, "op"):
                continue
            source, flipped, repeat, _ = weight_transforms(value, repeated)
            self._absorb(value, source)
            self.sources[name] = source
            self.transposed[name] = flipped
            self.repeat[name] = repeat
        self.role_of = {source: role for role, source in self.sources.items()}
        if len(self.role_of) != len(self.sources):
            raise CannotFuse(
                "one buffer read as two operands of a matmul", not_built=True
            )

    def _read_moved_activation(self, activation):
        """Have the activation's load do the permute and the views between
        a kernel input and a K-major matmul's ``activation``
        (``load_moves``) when the permute keeps the input's last dim and
        the chain does nothing else: each element stays in its row's
        column, so the load lands the tile the matmul reads through one
        access pattern -- ``[2, 640, 256]`` read as ``[640, 512]``, a batch
        of K-major token blocks side by side.  Any other chain stays the
        prologue's."""
        move = load_moves(self.kernel).get(activation)
        if move is None or self.mx or not reads_kmajor(self.anchor):
            return
        rank = len(self.kernel.shapes[move.source])
        if (
            move.permutation is None
            or move.permutation[-1] != rank - 1
            or move.region is not None
            or move.pad is not None
            or move.repeat is not None
            or move.source_shape is not None
            or any(map(is_data_move, move.views))
        ):
            return
        self.load_moves = {activation: move}
        self.absorbed |= set(move.nodes)

    def _read_moved_weight(self, weight):
        """Have the weight's load do the moves between a kernel input and
        ``weight``, the matmul's operand (``load_moves``), when they keep
        the input's last dim in place -- a window and a reorder of the
        rows, as a head-major view of a token-major GEMM result is (MLA's
        V) -- then at most swap the last two dims (MLA's ``Kᵀ``), and do
        nothing else (``row_reorder_load``): each row of the tile the DMA
        lands is a run of the input, so one access pattern lands it, and
        TensorE does the swap.  Any other chain stays the prologue's.
        Returns whether the load does them."""
        move = load_moves(self.kernel).get(weight)
        if move is None or self.mx or not row_reorder_load(move, self.kernel):
            return False
        self.load_moves = {**self.load_moves, weight: move}
        self.absorbed |= set(move.nodes)
        return True

    def _upstream(self):
        """The values the matmul's operands are computed from, the kernel
        inputs among them, and the operands themselves."""
        upstream = set()
        for source in self.sources.values():
            upstream |= ancestors(source) | {source}
        return upstream

    def _absorb(self, argument, source):
        """Record the view ops between ``source`` and the operand
        ``argument`` as folded into the load."""
        node = argument
        while node is not source:
            self.absorbed.add(node)
            node = node.args[0]

    def _refuse_what_is_not_built(self, rest):
        """Refuse a prologue on an MX activation, which the plan leaves for
        later, and the merges the hardware allows and the builder does not
        make: a prologue value the kernel also returns, a prologue input
        also read by an op of ``rest`` (the ops behind and beside the
        matmul), and a prologue value a load would have to transpose or
        repeat."""
        kernel = self.kernel
        if self.prologue and self.mx:
            raise CannotFuse(
                "a prologue on an MX activation (decided: Trainium README, "
                "How the IR becomes NKI)"
            )
        results = set(kernel.results)
        for op in self.prologue:
            if any(value in results for value in kernel.values_of(op)):
                raise CannotFuse(
                    "a prologue value the kernel also returns", not_built=True
                )
        read_ahead = {
            operand
            for op in self.prologue
            for operand in op.all_input_nodes
            if operand.op == "placeholder" and operand not in kernel.whole
        }
        read_behind = {operand for op in rest for operand in op.all_input_nodes}
        if read_ahead & read_behind:
            raise CannotFuse(
                "a prologue input also read after the matmul", not_built=True
            )
        for move in load_moves(kernel).values():
            if move.pad is not None and move.repeat is not None:
                # A load padding a tile it also repeats over grid steps
                # (a GQA head padded to the array): the planner gives the
                # pad back to the host, as a load of a repeat does not pad.
                raise CannotFuse(
                    "a load that pads a tile it repeats", not_built=True
                )
        operands = {"x": self.anchor.args[0], "w": self.anchor.args[1]}
        for role, source in self.sources.items():
            if source.op != "placeholder" and self.transposed.get(role):
                raise CannotFuse(
                    "a computed operand a load would transpose",
                    not_built=True,
                )
            if source.op != "placeholder" and _repeats(
                operands.get(role, source), source
            ):
                # A load repeats a tile over grid steps by its access
                # pattern; a computed tile has no load to repeat it.
                raise CannotFuse(
                    "a computed operand read repeated (a GQA head)",
                    not_built=True,
                )

    def _assign_axes(self, rest):
        """Name the grid axes -- the batch dims, then the rows, the output
        features and the reduction -- and say which each operand, the
        matmul's result and every value around it follows: the matmul's
        own from its layout (``matrix_axes``), its operands' carried back
        through the prologue, then every other value from its ops, those
        of ``rest`` (the ops behind and beside the matmul) in one walk."""
        anchor, kernel = self.anchor, self.kernel
        found = matrix_axes(anchor, kernel.shapes)
        self.batch_rank = len(found.batch)
        self.m_axis, self.n_axis, self.k_axis = found.m, found.n, found.k
        self.axes[anchor.args[0]] = found.activation
        self.axes[anchor.args[1]] = found.weight
        self.axes[anchor] = found.result
        # Through the views a load folds in too, which give the kernel
        # input under them axes for any other op that reads it.
        crossed = [*self.prologue, *self.absorbed]
        for operand in anchor.args[:2]:
            seed_axes_backward(
                kernel, operand, crossed, self.axes, self.whole_axes
            )
        # A value read with two tile maps was made again on the way.
        upstream = self._upstream()
        self.prologue = [
            op
            for op in kernel.ops
            if op in upstream and op not in self.absorbed
        ]
        assign_axes(kernel, self.prologue, self.axes, self.whole_axes)
        assign_axes(kernel, rest, self.axes, self.whole_axes)

    def _riding(self, tail):
        """The ops of ``tail`` that run as the move out of PSUM: the
        elementwise ops and views from its head, each reading a value the
        pass makes, up to the first op that needs a whole row, a reduction,
        or a swap of the result's last two dims that the next op does not
        undo, which TensorE transposes in a pass of its own, or a view
        cutting the result's last dim (``_splits_last_dim``).  A
        ``quantize_mx`` rides when its blocks lie along the free dim, the
        result's last."""
        kernel = self.kernel
        made = {self.anchor}
        riding = []
        undoing = None
        for position, op in enumerate(tail):
            last = position == len(tail) - 1
            if not any(operand in made for operand in op.all_input_nodes):
                break
            if op.target in ROW_OPS or op.target is RMS_NORM_KMAJOR:
                break
            if self.reduced(op):
                break
            if _splits_last_dim(op):
                # The writer holds a tile's last dim on the free axis.
                break
            if swaps_last_two_dims(op):
                # A swap rides only when the next op undoes it: the move
                # out of PSUM keeps each element on its partition.
                if undoing is not None and op.args[0] is undoing:
                    undoing = None
                elif (
                    not last
                    and swaps_last_two_dims(tail[position + 1])
                    and tail[position + 1].args[0] is op
                ):
                    undoing = op
                else:
                    break
            if op.target is QUANTIZE_MX:
                rank = len(kernel.shapes[op.args[0]])
                blocked = {axis % rank for axis in get_arg_value(op, 2, "axes")}
                if not last or blocked != {rank - 1}:
                    break
            riding.append(op)
            made |= set(kernel.values_of(op))
        return riding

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
        loops = (Loop.OX, Loop.OC, Loop.IC)
        return (
            tuple(total_extent(tiling, loop, 2) for loop in loops),
            tuple(tiling.loop_blockings[loop][3] for loop in loops),
            self._l3_order(tiling),
        )

    def _l3_order(self, mapping):
        """The order ``mapping`` loops the rows and the output features in,
        outermost first; the canonical one before the search has ordered
        them."""
        if mapping.loop_orders is None:
            return GEMM_L3_ORDER
        return l3_order(mapping, False)

    def extents(self):
        """The untiled ``(batch dims, rows, output features, reduction)``."""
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
        """What the grid search may cut a matrix-vector kernel into:
        ``(rows, reduction, output features)``, each tile whole blocks."""
        batch, rows, features, reduction = self.extents()
        multiples = self.axis_multiples(batch + (rows, features, reduction))
        m, n, k = self.m_axis, self.n_axis, self.k_axis
        return GridLimits(
            (rows, reduction, features),
            (multiples[m], multiples[k], multiples[n]),
        )

    def constraint(self):
        """The ``TileConstraint`` the matrix search runs under: each loop's
        tile a whole number of the blocks its values hold."""
        batch, rows, features, reduction = self.extents()
        multiples = self.axis_multiples(batch + (rows, features, reduction))
        loops = {
            self.m_axis: Loop.OX,
            self.n_axis: Loop.OC,
            self.k_axis: Loop.IC,
        }
        pairs = tuple(
            sorted(
                (loop, multiples[axis])
                for axis, loop in loops.items()
                if multiples[axis] > 1
            )
        )
        return TileConstraint(multiple=pairs) if pairs else None

    def tile(self, tiling):
        """The kernel's tile: each batch dim one element at a time, then
        the rows, the output features and the reduction, as a grid over
        ``(rows, reduction, features)`` or a matrix mapping cuts them."""
        batch, rows, features, reduction = self.extents()
        nb = self.batch_rank
        if isinstance(tiling, GridTiling):
            tile_m, tile_k, tile_n = tiling.tile_sizes
            order = GEMM_L3_ORDER
        else:
            tile_m = total_extent(tiling, Loop.OX, 2)
            tile_n = total_extent(tiling, Loop.OC, 2)
            tile_k = total_extent(tiling, Loop.IC, 2)
            order = self._l3_order(tiling)
        counts = {"M": rows // tile_m, "N": features // tile_n}
        grid = (
            tuple(batch)
            + tuple(counts[d] for d in order)
            + (reduction // tile_k,)
        )
        grid_m, grid_n = (nb + order.index(d) for d in GEMM_L3_ORDER)
        return Tile(
            batch + (rows, features, reduction),
            (1,) * nb + (tile_m, tile_n, tile_k),
            tuple(range(nb)) + (grid_m, grid_n, nb + 2),
            grid,
        )

    def matmul_tile(self, tile):
        """``(rows, reduction, output features)`` of one step's matmul."""
        return tuple(
            tile.sizes[axis] for axis in (self.m_axis, self.k_axis, self.n_axis)
        )

    # ------------------------------------------------------------------
    # The operands' tiles
    # ------------------------------------------------------------------

    def lands_as_vector(self, tile):
        """Whether a row-major activation lands K-major as the vector it
        is, by DMA and with no transpose: a one-row tile loaded from
        DRAM."""
        if self.mx or reads_kmajor(self.anchor):
            return False
        rows = tile.sizes[self.m_axis]
        return rows == 1 and self.sources["x"].op == "placeholder"

    def needs_transposes(self, tile):
        """Whether TensorE transposes the activation tile ahead of the
        matmuls: a row-major one that does not land as a vector."""
        if self.mx or reads_kmajor(self.anchor):
            return False
        return not self.lands_as_vector(tile)

    def spec_of_input(self, placeholder, tile):
        role = self.role_of.get(placeholder)
        if role is None:
            return self.input_spec(placeholder, tile)
        return self._operand_spec(placeholder, role, tile)

    def _operand_spec(self, placeholder, role, tile):
        """The tile of one operand of the matmul: its batch dims one
        element each, broadcast where it has one for many, and its matrix
        dims in the order the matmul reads them."""
        anchor, kernel = self.anchor, self.kernel
        m, n, k = self.m_axis, self.n_axis, self.k_axis
        block = anchor.kwargs.get("block_size") or 1
        sizes = {axis: tile.sizes[axis] for axis in (m, n, k)}
        transposed = self.transposed.get(role, False)
        if role == "bias":
            dims = (n,)
        elif role == "x" and self.mx:
            # An MX activation keeps its rows on the partitions.
            dims = (m, k)
        elif role == "x":
            dims = (k, m) if reads_kmajor(anchor) else (m, k)
            if self.lands_as_vector(tile):
                dims, transposed = (k, m), not transposed
        elif role == "input_scale":
            dims = (m, k)
            sizes[k] //= block
        elif role == "weight_scale":
            dims = (k, n)
            sizes[k] //= block
        else:
            dims = (k, n)
        trailing = tuple(sizes[axis] for axis in dims)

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
            name=kernel.names[placeholder],
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )
        if transposed:
            spec.permutation = tuple(last_two_swapped(len(spec.tile_sizes)))
        spec.repeat = self.repeat.get(role)
        return spec

    # ------------------------------------------------------------------
    # Passes
    # ------------------------------------------------------------------

    def _begin(self):
        super()._begin()
        # The running sum of a split reduction, and the PSUM box it is
        # kept in.
        self._sum, self._sum_box = Token(RESULTS), None

    def fixed_buffers(self, tile):
        fixed = super().fixed_buffers(tile)
        if self._sum_box is not None:
            fixed[self._sum] = self._sum_box
        return fixed

    def drafts(self, tile):
        self._refuse_row_broadcast_prologue(tile)
        k_dim = tile.grid_dims[self.k_axis]
        rounds = tile.grid[k_dim]
        last = (guard(k_dim, rounds - 1, operator.eq),) if rounds > 1 else ()
        prologue = self.instruction_drafts(self.prologue, tile)
        for chain in self.beside:
            guards = self.beside_guards(chain, tile)
            prologue += self.instruction_drafts(chain, tile, guards=guards)
        later = self.instruction_drafts(self.later, tile, guards=last)
        others = [
            spec for draft in prologue + later for _, spec in draft.regions
        ]
        regions = self._matmul_regions(tile, rounds > 1, others)
        finish = self._round_draft(tile, last, regions, rounds == 1, True)
        if rounds == 1:
            return prologue + [finish] + later
        self._sum_box = dict(regions)[RESULTS]
        first = (guard(k_dim, 0, operator.eq),)
        between = (
            guard(k_dim, 0, operator.gt),
            guard(k_dim, rounds - 1, operator.lt),
        )
        matmuls = [self._round_draft(tile, first, regions, True, False)]
        if rounds > 2:
            matmuls.append(
                self._round_draft(tile, between, regions, False, False)
            )
        return prologue + matmuls + [finish] + later

    def _refuse_row_broadcast_prologue(self, tile):
        """Refuse a ``tile`` under which a prologue op reads a kernel input
        of several rows broadcast along more rows of its result (lfm3's
        per-head gate ``[heads, 1, T]`` times the ``[heads, D, T]``
        attention output): the GEMM kernel's tiles lie on their own rows,
        and VectorE reads an operand on the partitions it computes on.  A
        kernel of vector ops reads such an operand at another tiling.

        Raises:
            CannotFuse: ``tile`` makes such a read.
        """
        kernel = self.kernel
        for op in self.prologue:
            if not computes(op):
                continue
            result = kernel.values_of(op)[-1]
            out_rows = rows_cols(self.tile_of(result, tile))[0]
            for operand in op.all_input_nodes:
                if operand.op != "placeholder" or operand in kernel.whole:
                    continue
                rows = rows_cols(self.tile_of(operand, tile))[0]
                if 1 < rows < out_rows:
                    raise CannotFuse(
                        f"{op.name} reads {operand.name} broadcast along the "
                        "rows of a GEMM's prologue; not built",
                        not_built=True,
                    )

    def _round_draft(self, tile, guards, regions, starts, finishes):
        """The pass of the reduction's rounds that ``guards`` name: the
        matmul, the add of its product to the sum PSUM keeps unless the
        round ``starts`` the sum -- the two one ``matmul_accumulate``,
        which the pass records -- and, on the round that ``finishes`` it,
        the ops riding the result out of PSUM.  A round that does not
        finish the sum writes it back to PSUM.

        Args:
            tile: The tiling.
            guards: The grid steps of the rounds.
            regions: The matmul's regions (``_matmul_regions``).
            starts: The rounds hold the reduction's first.
            finishes: The rounds hold its last.
        """
        anchor = self.anchor
        riding = self.riding if finishes else []
        draft = self._instruction([anchor] + riding, tile, guards)
        roles = self.role_of_argument
        draft.reads = [
            self.sources[roles[value]] if value in roles else value
            for value in draft.reads
        ]
        kept = anchor
        if not starts:
            # Only the round that starts the sum adds the bias.
            arguments, kwargs = self.restate(anchor, tile)
            kwargs.pop("bias", None)
            bias = self.sources.get("bias")
            read_behind = {
                operand for op in riding for operand in op.all_input_nodes
            }
            if bias not in read_behind:
                draft.reads = [v for v in draft.reads if v is not bias]
            draft.read(self._sum)
            product = Token("product")
            kept = anchor if finishes else Token("sum")
            draft.steps[:1] = [
                Call(
                    anchor.target,
                    self.unbiased(arguments),
                    kwargs,
                    product,
                    anchor,
                ),
                Call(ACCUMULATE, (product, self._sum), {}, kept),
            ]
            # TensorE adds each product to the sum as it writes it (its
            # ``matmul_accumulate``): a K-major or MX matmul with no bias,
            # as these rounds' are.
        engines = tuple(
            dict.fromkeys(e for op in riding for e in op_engines(op))
        )
        if finishes:
            draft.units = ("tensor",) + (engines or ("vector",))
        else:
            draft.writes = [(kept, self._sum)]
            draft.units = ("tensor",)
        # The matmuls read their operands while the pieces are moved out.
        draft.in_place = False
        draft.regions = regions
        return draft

    def unbiased(self, arguments):
        """The matmul's ``arguments`` (``restate``'s) without its bias, as a
        round of a split reduction after the first calls it: its
        operands."""
        return tuple(arguments[:2])

    @functools.cached_property
    def role_of_argument(self):
        """Each tensor argument of the matmul -> its role."""
        anchor = self.anchor
        arguments = {anchor.args[0]: "x", anchor.args[1]: "w"}
        for name in _SCALE_KWARGS:
            value = anchor.kwargs.get(name)
            if hasattr(value, "op"):
                arguments[value] = name
        return arguments

    def regions(self, group, tile):
        """``TrainiumPlanner.regions``; the matmul's pass names its own
        (``_matmul_regions``).

        Raises:
            CannotFuse: A pass after the matmul's sums every row of a tile,
                or reduces groups of rows of a value the kernel computes
                (``row_groups``), which only a vector kernel builds (on
                TensorE).
        """
        if self.anchor in group:
            return ()
        shapes = self.kernel.shapes
        for op in group:
            if op not in shapes:
                continue
            if sums_rows(op, shapes[op.args[0]]):
                raise CannotFuse(
                    f"{op.name}: a sum of every row in a GEMM's kernel",
                    not_built=True,
                )
            if op.args[0].op != "placeholder" and row_groups(
                op, shapes[op.args[0]]
            ):
                raise CannotFuse(
                    f"{op.name}: a reduction of groups of rows in a GEMM's "
                    "kernel",
                    not_built=True,
                )
        return super().regions(group, tile)

    def _matmul_regions(self, tile, split, others):
        """The buffers the matmul's instructions use beside its operands,
        as ``Draft.regions``.

        In PSUM: ``results``, the products -- a split reduction's running
        sum on a bank per 128 rows and 512 columns, else ``ACCUMULATORS``
        rotating tiles as wide as the columns, up to a bank (a whole bank
        when the activation lands K-major, whose slices may run over the
        rows); ``transposes``, a row-major activation's TensorE transposes,
        two tiles of half a bank, its blocks of 128 contraction columns
        stacked; and the box of each transposing load TensorE runs
        (``lands_on_tensor_engine``): ``TRANSPOSE_TILES`` tiles of as many
        128-row blocks side by side as an even share of what the others
        leave holds, up to a bank.

        In SBUF: a row-major activation's ``transposed`` tile ``[depth,
        128]``; each such load's staging slots, the tile as stored; the
        regions the riding ops compute in on each 512-column slice; and,
        with a bias, a ones row of a slice's columns, which a slice's first
        matmul adds the bias by.

        Raises:
            CannotFuse: A transposing load's share of PSUM holds no block,
                or a riding view's slices (``row_step``) of a result of
                more rows than the partitions cross a run of them.
        """
        kernel, config, anchor = self.kernel, self.config, self.anchor
        p, free = config.partitions, config.moving_free_max
        rows, depth, cols = self.matmul_tile(tile)
        psum_rows, psum_cols = rows, cols
        if writes_transposed(anchor):
            psum_rows, psum_cols = cols, rows
        transposes = self.needs_transposes(tile)

        evict = set()
        for width in extents(psum_cols, free):
            evict |= chain_tiles(chain_ops(self.riding), width)
        ones = set()
        bias = self.sources.get("bias")
        if bias is not None:
            ones = {("one", free, kernel.dtypes[bias], 1, SRAM)}
        regions = list(
            as_regions(
                scratch_regions(EVICT_GROUP, evict)
                + scratch_regions(PRODUCT_GROUP, ones)
            )
        )

        views = [
            tuple(self.tile_of(op, tile))
            for op in self.riding
            if op_name(op) in ("view", "reshape")
        ]
        step = row_step(psum_rows, psum_cols, views)
        if psum_rows > p and p % step:
            # A slice from row ``step`` on would lie across two runs of the
            # partitions in the SBUF tiles it is written to.
            raise CannotFuse(
                f"{anchor.name}: slices of {step} rows of a riding view "
                f"over {psum_rows} rows, crossing runs of {p} partitions",
                not_built=True,
            )
        if split:
            banks = math.ceil(psum_rows / step) * math.ceil(psum_cols / free)
            results = ScratchSpec((p, free), F32, banks, LOCAL, RESULTS)
        else:
            width = min(psum_cols, free) if transposes else free
            results = ScratchSpec((p, width), F32, ACCUMULATORS, LOCAL, RESULTS)
        regions.append((RESULTS, results))
        if transposes:
            source = self.sources["x"]
            dtype, logical = kernel.dtypes[source], kernel.logical[source]
            bits = get_dtype_width(logical or dtype)
            blocks = half_bank_blocks(config, bits)
            regions += [
                (
                    TRANSPOSES,
                    ScratchSpec(
                        (blocks * p, p), dtype, 2, LOCAL, TRANSPOSES, logical
                    ),
                ),
                (
                    TRANSPOSED,
                    ScratchSpec(
                        (depth, min(p, rows)),
                        dtype,
                        ACTIVATION_SLOTS,
                        SRAM,
                        TRANSPOSED,
                        logical,
                    ),
                ),
            ]
        return tuple(regions) + self._load_regions(tile, regions, others)

    def _load_regions(self, tile, regions, others):
        """The staging slots and the PSUM box of each operand a load
        transposes on TensorE, which the builder finds by their keys
        (``hardware.staged_loads``).

        Args:
            tile: The tiling.
            regions: The matmul's other regions.
            others: The regions of the kernel's other passes.
        """
        config = self.config
        p = config.partitions
        loads = []
        for role, load_role in _LOAD_ROLES.items():
            source = self.sources[role]
            if source in self.load_moves:
                spec = self.load_move_spec(source, tile)
            elif source.op == "placeholder":
                spec = self._operand_spec(source, role, tile)
            else:
                continue
            order = spec.permutation
            if order is not None and order[-1] != len(order) - 1:
                loads.append((load_role, role, spec))
        if not loads:
            return ()
        boxes = [spec for _, spec in regions] + list(others)
        used = [
            (spec.shape, 8 * spec.dtype.itemsize, spec.num_slots)
            for spec in boxes
            if spec.space == LOCAL
        ]
        share = (config.psum_bytes - psum_bytes(config, used)) // len(loads)
        found = []
        for load_role, role, spec in loads:
            landed = tuple(spec.tile_sizes)
            if self.mx or not lands_on_tensor_engine(
                math.prod(landed[:-2]), landed[-1]
            ):
                # The DMA transposes it: an MX tile into the layout the
                # matmul reads, any other element by element.
                continue
            bits = spec_bits(spec)
            block = p * max(bits, 16) // 8
            blocks = (
                min(config.psum_bank_bytes, share // TRANSPOSE_TILES) // block
            )
            if blocks < 1:
                raise CannotFuse(
                    "PSUM holds no block of an operand loaded transposed "
                    f"(Trn2 PSUM: {config.psum_banks} banks of "
                    f"{config.psum_bank_bytes} bytes a partition, "
                    "TrainiumConfig)"
                )
            stored = landed[:-2] + (landed[-1], landed[-2])
            # ``place`` gives the staging the operand's slots.
            staging = ScratchSpec(
                stored,
                spec.dtype,
                space=SRAM,
                name=LOAD_STAGING[load_role],
                logical_dtype=spec.logical_dtype,
            )
            box = ScratchSpec(
                (p, blocks * p),
                spec.dtype,
                TRANSPOSE_TILES,
                LOCAL,
                load_role,
                spec.logical_dtype,
            )
            found += [(staging.name, staging), (box.name, box)]
        return tuple(found)

    def restate(self, op, tile):
        if op is not self.anchor:
            return super().restate(op, tile)
        # The matmul reads its operands' buffers, beneath the views their
        # loads fold in.
        anchor = self.anchor
        arguments = [self.sources["x"], self.sources["w"]]
        if len(anchor.args) > 2:
            arguments.append(self.sources.get("bias", anchor.args[2]))
        kwargs = dict(anchor.kwargs)
        for name in _SCALE_KWARGS + ("bias",):
            if name in kwargs and name in self.sources:
                kwargs[name] = self.sources[name]
        if self.lands_as_vector(tile):
            layout = gemm_layout(anchor)
            kwargs["layout"] = str(layout._replace(activation="cx"))
        return tuple(arguments), kwargs
