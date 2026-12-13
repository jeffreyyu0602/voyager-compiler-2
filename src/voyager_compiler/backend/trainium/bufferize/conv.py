"""The pass of a dense conv as TensorE runs it (``ConvSteps``): what the
shared loop calls in place of the pass's graph, as ``GemmSteps`` is for a
GEMM's.

The output tile ``[1, out, rows, columns]``, as PSUM holds it, is cut into
slices of at most 128 output channels (the partitions) and one output row
of positions (at most a bank of float32): each slice is one conv op on the
input rows its row reads and the weight's columns of its channels, which
the NKI writer writes as one matmul per tap of the window
(``KernelWriter.conv``), the taps summed in PSUM.  The ops riding the pass
run on each slice as it is evicted, as a GEMM's do.
"""

import torch
from torch.fx import traceback as fx_traceback
from torch.nn.modules.utils import _pair

from voyager_compiler.codegen.bufferize import pass_op_record
from voyager_compiler.codegen.node_info import is_nop
from voyager_compiler.ops import is_conv2d
from voyager_compiler.shape_prop import get_arg_value

from ..cost.gemm import (
    EVICT_GROUP,
    PRODUCT_GROUP,
    RESULTS,
    operand_entries,
    riding_ops,
    running_sum,
)
from ..hardware import computes, pass_ops
from .gemm import (
    GemmSteps,
    SliceTail,
    _aligned,
    _entry_tile,
    _region_window,
    keeps_sum,
    window,
)

voyager = torch.ops.voyager


class ConvSteps(GemmSteps):
    """A pass holding a dense conv as TensorE runs it, its weight stored
    ``[in, kH, kW, out]``: ``GemmSteps``'s steps, a slice being 128 output
    channels of one output row.

    Attributes:
        geometry: The conv's ``(kernel, stride, dilation)`` pairs.
        conv_args: Its ``stride``, ``padding``, ``dilation`` and
            ``groups``, as the slices' conv ops take them.
        halo_cols: The input tile's columns.
        out_cols: The output tile's columns.
        (the others as ``GemmSteps``'s; ``columns`` holds ``(row *
        out_cols, out_cols)`` per output row)
    """

    def __init__(self, kernel_pass, index, config, grid):
        self.kernel_pass, self.index, self.grid = kernel_pass, index, grid
        ops = pass_ops(kernel_pass)
        self.anchor = anchor = next(op for op in ops if is_conv2d(op))
        self.entries = operand_entries(kernel_pass, anchor)
        head = running_sum(kernel_pass, anchor)
        self.accumulates = head is not None
        self.product_record = pass_op_record(index, anchor.name, None)
        self.accumulate_record = None
        if self.accumulates:
            self.accumulate_record = pass_op_record(index, head.name, None)
        self.copy_record = pass_op_record(
            index, anchor.name, anchor.meta.get("dtype")
        )
        self.scratch = dict(kernel_pass.scratch)
        self.transposes, self.out_transposed, self.mx = None, False, False
        self.op = anchor.target
        self.kwargs = {
            k: v
            for k, v in anchor.kwargs.items()
            if not isinstance(v, torch.fx.Node)
        }
        self.results = self.scratch[RESULTS]
        self.kwargs["out_dtype"] = self.results.dtype
        stride = _pair(get_arg_value(anchor, 3, "stride", 1))
        dilation = _pair(get_arg_value(anchor, 5, "dilation", 1))
        self.conv_args = (list(stride), [0, 0], list(dilation), 1)

        _, channels, halo_h, halo_w = self.entries["x"].tile_sizes
        _, kernel_h, kernel_w, features = self.entries["w"].tile_sizes
        self.geometry = ((kernel_h, kernel_w), stride, dilation)
        rows = (halo_h - dilation[0] * (kernel_h - 1) - 1) // stride[0] + 1
        cols = (halo_w - dilation[1] * (kernel_w - 1) - 1) // stride[1] + 1
        if cols > config.moving_free_max:
            raise NotImplementedError(
                f"{anchor}: an output row of {cols} positions"
            )
        self.depth, self.halo_cols, self.out_cols = channels, halo_w, cols
        self.acc_shape = (1, features, rows, cols)
        p = config.partitions
        self.row_chunks = [
            ((0,), i, min(p, features - i)) for i in range(0, features, p)
        ]
        self.columns = [(row * cols, cols) for row in range(rows)]
        self.keeps = keeps_sum(kernel_pass)
        self.split = self.accumulates or self.keeps
        riding = riding_ops(kernel_pass, anchor)
        self.copies = not any(computes(op) for op in riding)
        self.deferred = self.split and all(is_nop(op) for op in riding)
        self.tails = {}
        if riding and not self.keeps:
            for c, (_, i, r) in enumerate(self.row_chunks):
                for t, (j, w) in enumerate(self.columns):
                    self.tails[c, t] = SliceTail.build(
                        kernel_pass,
                        index,
                        head or anchor,
                        self.acc_shape,
                        self._region(i, r, j),
                    )

    def _region(self, i, r, j):
        """The region of the output tile of output channels ``i .. i + r``
        and the output row starting at position ``j``."""
        return ((0, 1), (i, r), (j // self.out_cols, 1), (0, self.out_cols))

    def _product(self, tiles, boxes, activation, weight, chunk, j, w):
        """The conv of one slice: output channels ``i .. i + r`` of the
        output row at position ``j``, from the input rows it reads and the
        weight's columns of those channels; with the bias the pass's conv
        reads, beside its ``product`` scratch in ``boxes``.  The traced op
        records the pass's conv, its product stored as PSUM holds it,
        ``[r, w]``."""
        _, i, r = chunk
        (kernel_h, kernel_w), stride, dilation = self.geometry
        row = j // self.out_cols
        halo_rows = dilation[0] * (kernel_h - 1) + 1
        act = window(
            activation,
            (0, 0, row * stride[0], 0),
            (1, self.depth, halo_rows, self.halo_cols),
        )
        weight = window(
            weight, (0, 0, 0, i), (self.depth, kernel_h, kernel_w, r)
        )
        operands = [act, weight]
        if "bias" in self.entries:
            bias = _entry_tile(self.entries["bias"], tiles)
            operands.append(window(bias, (i,), (r,)))

        def conv(act, weight, bias=None):
            with fx_traceback.annotate(self.product_record):
                return self.op(
                    act, weight, bias, *self.conv_args, **self.kwargs
                )

        if "bias" in self.entries:
            product = self._beside_scratch(PRODUCT_GROUP, conv, operands, boxes)
        else:
            product = conv(*operands)
        return product.reshape([r, w])

    def _evict(self, tiles, outs, boxes, psum, c, t):
        """Evict slice ``t`` of channel chunk ``c`` from ``psum``: through
        the ops riding the pass (``tails``), or copied, into the tiles the
        pass writes, as the output row ``[1, r, 1, columns]`` it is."""
        _, i, r = self.row_chunks[c]
        j, w = self.columns[t]
        value = psum
        if self.copies:
            with fx_traceback.annotate(self.copy_record):
                value = psum.clone()
        value = value.view([1, r, 1, w])
        results = [(value, self._region(i, r, j))]
        if self.tails:
            tail = self.tails[c, t]
            windows = [
                (
                    _entry_tile(entry, tiles)
                    if region is None
                    else _aligned(_entry_tile(entry, tiles), region)
                )
                for entry, region in tail.operands
            ]
            evicted = self._beside_scratch(
                EVICT_GROUP, tail.run, [value, *windows], boxes
            )
            results = zip(evicted, tail.results)
        for (result, region), out in zip(results, outs):
            voyager.insert(result, _region_window(out, region))


def conv_layouts(passes):
    """The shapes of a conv kernel's tiles that hold its channels on the
    partitions (``layouts.Split``): ``{shape: lead}``, its weight's
    ``[in, kH, kW, out]`` 1, every other 4-D tile, a feature map's
    ``[batch, channels, rows, columns]``, 2.

    Raises:
        NotImplementedError: A feature map's tile has the weight's shape.
    """
    weights, maps = set(), set()
    for kernel_pass in passes:
        anchor = next(
            (op for op in pass_ops(kernel_pass) if is_conv2d(op)), None
        )
        entries = {}
        if anchor is not None:
            entries = operand_entries(kernel_pass, anchor)
        if "w" in entries:
            weights.add(tuple(entries["w"].tile_sizes))
        for spec in (*kernel_pass.in_specs, *kernel_pass.out_specs):
            shape = tuple(getattr(spec, "tile_sizes", ()) or ())
            if len(shape) == 4 and spec is not entries.get("w"):
                maps.add(shape)
    if weights & maps:
        raise NotImplementedError(
            f"a conv's weight tile of a feature map's shape {weights & maps}"
        )
    layouts = dict.fromkeys(maps, 2)
    layouts.update(dict.fromkeys(weights, 1))
    return layouts
