"""The pass list of a Trainium kernel around a dense conv2d.

TensorE runs a dense conv as one K-major matmul per tap of its window: the
tap's weight ``[in, out]`` stationary, the input window it reads -- the
input tile's positions ``oh * stride + kh * dilation`` -- moving, the input
channels contracted over the partitions and the output channels landing on
PSUM's, every tap of an output slice summed in one PSUM tile.  The pass
list is a matmul's (``TrainiumMatrixPlanner``): the conv's pass with the
ops riding its result out of PSUM, one pass per kind of round when the
input channels are split over grid steps.

Every feature-map tile is held with its channels on the partitions and its
positions on the free dim (``layouts.Split``), the weight, stored ``[in,
kH, kW, out]`` (``layout.store_conv_weights``), with its input channels on
the partitions, every tap's output channels beside them.  The input tile
is the halo the output tile reads, stepped by the output tile times the
stride; a conv reads no padding (``layout.pad_conv_inputs`` pads its input
ahead of it).
"""

import math

from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.node_info import PERMUTE_OP_NAMES, is_nop, op_name
from voyager_compiler.codegen.tiling import (
    CONV_L3_ORDER,
    CannotFuse,
    InputSpec,
    Loop,
    ScratchSpec,
    Tile,
    assign_axes,
    l3_order,
    matrix_axes,
    total_extent,
)
from voyager_compiler.ops import is_conv2d
from voyager_compiler.shape_prop import get_arg_value

from ..cost.gemm import EVICT_GROUP, PRODUCT_GROUP, RESULTS
from ..hardware import ACCUMULATORS, LOCAL, SRAM
from ..ops import CONTRACTION_MAJOR_CONV
from .base import TrainiumPlanner, as_regions
from .chunks import F32, chain_ops, chain_tiles, scratch_regions
from .gemm import TrainiumMatrixPlanner


def conv_window(conv):
    """``(kernel, stride, padding, dilation)`` of conv2d ``conv``, each a
    ``(rows, columns)`` pair; its weight is stored ``[in, kH, kW, out]``
    (``CONTRACTION_MAJOR_CONV``)."""
    return (
        tuple(conv.args[1].shape[1:3]),
        _pair(get_arg_value(conv, 3, "stride", 1)),
        _pair(get_arg_value(conv, 4, "padding", 0)),
        _pair(get_arg_value(conv, 5, "dilation", 1)),
    )


def output_slices(rows, cols, free):
    """``(row, rows)`` of each slice of an output tile of ``rows`` rows of
    ``cols`` positions: as many whole rows as a PSUM bank of ``free``
    columns holds, so a slice's input windows are one access pattern of
    rows and columns."""
    per = max(1, free // cols)
    return [(row, min(per, rows - row)) for row in range(0, rows, per)]


class TrainiumConvPlanner(TrainiumMatrixPlanner):
    """A kernel whose values a dense conv2d produces.

    Attributes:
        anchor: The conv.
        geometry: Its ``(kernel, stride, padding, dilation)`` pairs.
        y_axis, x_axis: The grid axes of its output rows and columns.
    """

    def __init__(self, kernel, config):
        TrainiumPlanner.__init__(self, kernel, config)
        ops = kernel.ops
        self.anchor = anchor = next(op for op in ops if is_conv2d(op))
        if anchor.kwargs.get("layout") != CONTRACTION_MAJOR_CONV:
            raise NotImplementedError(
                f"{anchor}: a conv weight not stored contraction-major"
            )
        if get_arg_value(anchor, 6, "groups", 1) != 1:
            raise NotImplementedError(f"{anchor}: a grouped conv")
        self.geometry = conv_window(anchor)
        self.mx = False
        self.sources = {"x": anchor.args[0], "w": anchor.args[1]}
        bias = get_arg_value(anchor, 2, "bias", None)
        if hasattr(bias, "op"):
            self.sources["bias"] = bias
        self.absorbed = set()
        # No operand's load transposes or repeats it.
        self.transposed, self.repeat = {}, {}
        self.role_of = {source: role for role, source in self.sources.items()}
        upstream = self._upstream()
        self.prologue = [op for op in ops if op in upstream]
        if self.prologue:
            raise CannotFuse("an op ahead of a conv", not_built=True)
        tail = [op for op in ops if op not in upstream and op is not anchor]
        self._refuse_what_is_not_built(tail)
        self._assign_axes(tail)
        # No op runs beside a conv on its operands' tiles: every op behind
        # it rides its eviction, or the kernel is refused below.
        self.beside = ()
        self.riding = self._riding(tail)
        self.later = tail[len(self.riding) :]
        # A view or a relayout would re-map the flattened positions.
        if self.later or any(
            is_nop(op) or op_name(op) in PERMUTE_OP_NAMES for op in tail
        ):
            raise CannotFuse(
                "an op behind a conv that does not ride its eviction "
                "elementwise",
                not_built=True,
            )

    def _assign_axes(self, tail):
        """Name the grid axes -- batch, output channels, output rows,
        output columns and input channels (``matrix_axes``) -- and say
        which each operand, the conv's result and every op behind it
        follows."""
        anchor, kernel = self.anchor, self.kernel
        found = matrix_axes(anchor, kernel.shapes)
        (self.b_axis,) = found.batch
        self.batch_rank = 1
        self.m_axis = None
        self.n_axis, self.k_axis = found.n, found.k
        self.y_axis, self.x_axis = found.y, found.x
        self.axes[anchor.args[0]] = found.activation
        self.axes[anchor] = found.result
        self.axes[self.sources["w"]] = (found.k, None, None, found.n)
        if "bias" in self.sources:
            self.axes[self.sources["bias"]] = (found.n,)
        assign_axes(kernel, tail, self.axes, self.whole_axes)

    # ------------------------------------------------------------------
    # Tilings
    # ------------------------------------------------------------------

    def conv_extents(self):
        """The untiled ``(batch, output channels, output rows, output
        columns, input channels)``."""
        kernel = self.kernel
        batch, features, out_h, out_w = kernel.shapes[self.anchor]
        channels = kernel.shapes[self.sources["x"]][1]
        return batch, features, out_h, out_w, channels

    def constraint(self):
        """None: a conv's tile holds no blocks."""
        return None

    def tiling_key(self, tiling):
        loops = (Loop.OX, Loop.OY, Loop.OC, Loop.IC)
        return (
            tuple(total_extent(tiling, loop, 2) for loop in loops),
            tuple(tiling.loop_blockings[loop][3] for loop in loops),
            self._l3_order(tiling),
        )

    def _l3_order(self, mapping):
        if mapping.loop_orders is None:
            return CONV_L3_ORDER
        return l3_order(mapping, True)

    def tile(self, tiling):
        """The kernel's tile: one image a step, then output channels, rows
        and columns in the mapping's order, the input channels
        innermost."""
        batch, features, out_h, out_w, channels = self.conv_extents()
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

    def matmul_tile(self, tile):
        """``(positions, input channels, output channels)`` of one step's
        conv: the output positions are the moving columns, so the tile is
        a GEMM ``[positions, in] x [in, out]`` stored transposed."""
        sizes = tile.sizes
        positions = sizes[self.y_axis] * sizes[self.x_axis]
        return positions, sizes[self.k_axis], sizes[self.n_axis]

    def lands_as_vector(self, tile):
        """False: a conv's input lands channels on the partitions."""
        return False

    def needs_transposes(self, tile):
        """False: TensorE transposes nothing for a conv."""
        return False

    # ------------------------------------------------------------------
    # The operands' tiles
    # ------------------------------------------------------------------

    def spec_of_input(self, placeholder, tile):
        role = self.role_of.get(placeholder)
        if role == "x":
            return self._halo_spec(placeholder, tile)
        if role == "w":
            return self._weight_spec(placeholder, tile)
        return self.input_spec(placeholder, tile)

    def _halo_spec(self, placeholder, tile):
        """The input's tile: the halo of input rows and columns the output
        tile reads, stepped by the output tile times the stride, its
        padding filled by the load."""
        kernel = self.kernel
        (kh, kw), (sh, sw), (ph, pw), (dh, dw) = self.geometry
        sizes, dims = tile.sizes, tile.grid_dims
        tile_y, tile_x = sizes[self.y_axis], sizes[self.x_axis]
        tile_k = sizes[self.k_axis]
        halo_h = (tile_y - 1) * sh + dh * (kh - 1) + 1
        halo_w = (tile_x - 1) * sw + dw * (kw - 1) + 1
        axes = (self.b_axis, self.k_axis, self.y_axis, self.x_axis)
        padded = bool(ph or pw)
        return InputSpec(
            (1, tile_k, halo_h, halo_w),
            tuple(dims[axis] for axis in axes),
            (False,) * 4,
            strides=(1, tile_k, tile_y * sh, tile_x * sw),
            pad=(0, 0, ph, pw) if padded else None,
            pad_value=0.0 if padded else None,
            bounds=tuple(kernel.shapes[placeholder]) if padded else None,
            name=kernel.names[placeholder],
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )

    def _weight_spec(self, placeholder, tile):
        """The weight's tile, stored ``[in, kH, kW, out]``: its input
        channels on the partitions, every tap's output channels beside
        them."""
        kernel = self.kernel
        (kh, kw), _, _, _ = self.geometry
        sizes, dims = tile.sizes, tile.grid_dims
        tile_k, tile_n = sizes[self.k_axis], sizes[self.n_axis]
        return InputSpec(
            (tile_k, kh, kw, tile_n),
            (dims[self.k_axis], None, None, dims[self.n_axis]),
            (False,) * 4,
            name=kernel.names[placeholder],
            dtype=kernel.dtypes[placeholder],
            logical_dtype=kernel.logical[placeholder],
        )

    def restate(self, op, tile):
        """The conv as its pass reads it: its operands' buffers, its window
        arguments (stride, padding, dilation, groups) as they stand."""
        if op is not self.anchor:
            return super().restate(op, tile)
        arguments, kwargs = super().restate(op, tile)
        return tuple(arguments) + tuple(op.args[3:]), kwargs

    def unbiased(self, arguments):
        """The conv's ``arguments`` without its bias: its operands, no bias
        and its window arguments."""
        return (*arguments[:2], None, *arguments[3:])

    # ------------------------------------------------------------------
    # Passes
    # ------------------------------------------------------------------

    def _matmul_regions(self, tile, split, others):
        """The buffers the conv's pass uses beside its operands, as
        ``Draft.regions``: in PSUM its ``results`` -- a split sum's bank
        per 128 output channels and slice, else ``ACCUMULATORS`` rotating
        tiles of a bank -- and in SBUF the regions the riding ops compute
        in on each slice and, with a bias, the ones row its first matmul
        adds the bias by.

        Raises:
            CannotFuse: An output row is wider than a PSUM bank.
        """
        kernel, config = self.kernel, self.config
        p, free = config.partitions, config.moving_free_max
        sizes = tile.sizes
        rows, cols = sizes[self.y_axis], sizes[self.x_axis]
        if cols > free:
            raise CannotFuse(
                f"an output row of {cols} positions, wider than a PSUM bank "
                f"of {free}"
            )
        slices = output_slices(rows, cols, free)
        evict = set()
        for _, count in slices:
            evict |= chain_tiles(chain_ops(self.riding), count * cols)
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
        features = sizes[self.n_axis]
        if split:
            banks = math.ceil(features / p) * len(slices)
            results = ScratchSpec((p, free), F32, banks, LOCAL, RESULTS)
        else:
            results = ScratchSpec((p, free), F32, ACCUMULATORS, LOCAL, RESULTS)
        regions.append((RESULTS, results))
        return tuple(regions)
