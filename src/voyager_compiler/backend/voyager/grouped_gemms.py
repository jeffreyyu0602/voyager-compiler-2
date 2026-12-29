"""Rewrites a GEMM of groups of rows, each by a matrix of its own, into an
ordinary batch of GEMMs.

``_grouped_mm`` multiplies the rows ``offsets[e - 1]:offsets[e]`` by
``weight[e]``, as a mixture of experts does.  How many rows an expert gets is
known only when the program runs, and the array takes tiles of one size.  So
the rows are cut into blocks of one size, each of one expert.  The CPU computes
the first row and the expert of each block; the loads and the stores of the
kernels start there (``bufferize/places.rs``).

An expert's last block can reach into the rows of the next one.  The blocks are
stored in turn, so that expert's own blocks are written over them.

The gradient of the matrices groups the reduction instead: each expert's own
sums over its rows.  It becomes a GEMM for each expert over all rows, those of
the others set to zero (``mask_groups``).
"""

import functools
import math

import torch
from torch.fx import Graph, GraphModule
from torch.fx.node import map_arg

from voyager_compiler.export_utils import create_getattr_from_value
from voyager_compiler.shape_prop import set_node_value

from .layout import write_unit_ops
from .padding import pad_small_matmuls
from .single_ops import price

aten = torch.ops.aten
quantized_ops = torch.ops.quantized_ops

GROUPED_GEMMS = {
    aten._grouped_mm.default: aten.matmul.default,
    quantized_ops.grouped_mm.default: quantized_ops.matmul.default,
    quantized_ops.grouped_mm_mx.default: quantized_ops.matmul_mx.default,
}
_GATHER = quantized_ops.gather_blocks.default
_SCATTER = quantized_ops.scatter_blocks.default
_DEQUANTIZE = quantized_ops.dequantize.default


def as_batch(node, emit, config):
    """``node``, a GEMM of groups, as a batch of GEMMs."""
    if node.args[1].value.dim() == 3:
        return split_into_blocks(node, emit, config)
    return mask_groups(node, emit)


def mask_groups(node, emit):
    """``node``, which adds up each group of its reduction by itself, as a GEMM
    for each group over the whole reduction: a mask sets what the others add to
    zero.

    Args:
        node: The GEMM of groups.
        emit: As ``decompose_unsupported_ops`` gives it.

    Returns:
        What stands for the result of ``node``.
    """
    left, right, offsets = node.args[:3]
    reduction, groups = len(right.value), len(offsets.value)
    _, group = _block_table(offsets, reduction, groups, 1, emit)
    number = _count_up(offsets, emit)
    number = emit(aten.unsqueeze.default, number, 1)
    mask = emit(aten.eq.Tensor, group, number)
    mask = emit(aten._to_copy.default, mask, dtype=left.value.dtype)
    if len(left.value) <= right.value.shape[1]:
        mask = emit(aten.unsqueeze.default, mask, 1)
        left = emit(aten.mul.Tensor, left, mask)
    else:
        mask = emit(aten.unsqueeze.default, mask, 2)
        right = emit(aten.mul.Tensor, right, mask)
    return emit(GROUPED_GEMMS[node.target], left, right)


def split_into_blocks(node, emit, config):
    """``node``, a GEMM of groups of rows, as a batch of blocks of rows by the
    matrix of each.

    Args:
        node: The GEMM of groups.
        emit: As ``decompose_unsupported_ops`` gives it.
        config: The ``AcceleratorConfig``.

    Returns:
        What stands for the result of ``node``.
    """
    rows, experts = (len(operand.value) for operand in node.args[:2])
    size = _rows_per_block(node, config)
    first, expert = _block_table(node.args[2], rows, experts, size, emit)

    def in_blocks(value):
        if size == 1:
            return _moved(emit, aten.unsqueeze.default, value, 1)
        return _moved(emit, _GATHER, value, first, size)

    def by_block(value):
        return _moved(emit, aten.index_select.default, value, 0, expert)

    kwargs = dict(node.kwargs)
    if kwargs.get("block_size") is not None:
        kwargs["input_scale"] = in_blocks(kwargs["input_scale"])
        kwargs["weight_scale"] = by_block(kwargs["weight_scale"])
    inputs = in_blocks(node.args[0]), by_block(node.args[1])
    blocks = emit(GROUPED_GEMMS[node.target], *inputs, **kwargs)
    blocks.meta["dtype"] = node.meta.get("dtype")
    # An integer sum leaves the array through its dequantize alone, so that is
    # computed in the blocks as well.
    reader = _dequantize_of(node)
    if reader is None:
        return _as_rows(blocks, size, first, rows, emit)
    behind = functools.partial(emit, op=reader)
    given = behind(reader.target, blocks, *reader.args[1:], **reader.kwargs)
    given.meta["dtype"] = reader.meta.get("dtype")
    reader.replace_all_uses_with(_as_rows(given, size, first, rows, behind))
    node.graph.erase_node(reader)
    return blocks


def _dequantize_of(gemm):
    """The dequantize that alone reads the result of ``gemm``, if one does."""
    readers = list(gemm.users)
    is_alone = len(readers) == 1 and readers[0].target is _DEQUANTIZE
    return readers[0] if is_alone else None


def _block_count(rows, experts, size):
    """The most blocks that ``rows`` make: ``used`` experts have rows, and all
    but one row of each lie in whole blocks."""
    used = min(rows, experts)
    return (rows - used) // size + used


def _rows_per_block(gemm, config):
    """The size of a block with which ``gemm`` costs the least: larger blocks
    load a matrix less often, but compute more rows for nothing."""
    rows, experts = (len(operand.value) for operand in gemm.args[:2])
    used = min(rows, experts)

    def price_with_rows(size):
        """Of the blocks that are likely to hold a row, as only these run: of
        an expert's last block half is empty on average."""
        likely = max(used, rows / size + used / 2)
        blocks = _block_count(rows, experts, size)
        return _price(gemm, size, config) * min(1, likely / blocks)

    sizes = [2**power for power in range(rows.bit_length())]
    return min(sizes, key=price_with_rows)


def _price(gemm, size, config):
    """What ``gemm`` costs in blocks of ``size`` rows, as a program of its
    own; infinite if these have no plan, or if a block of several rows is too
    small for the array: the rows of zeros that it needs cannot follow a block
    that starts in a table."""
    rows, weight = (operand.value.shape for operand in gemm.args[:2])
    count = _block_count(rows[0], weight[0], size)
    block = gemm.kwargs.get("block_size") or 1
    array_rows, array_columns = config.pe_array_size
    inputs = _padded(weight[1], math.lcm(array_rows, block))
    outputs = _padded(weight[2], array_columns)
    model = GraphModule(gemm.graph.owning_module, Graph())

    def operand(source, *shape):
        made = model.graph.placeholder(source.name)
        # A weight holds a real tensor, the GEMM a fake one of no memory.
        value = gemm.value.new_empty(shape, dtype=source.value.dtype)
        set_node_value(made, value)
        made.meta["dtype"] = source.meta.get("dtype")
        return made

    def call(node, target, args, kwargs, shape):
        """``node``'s op on other operands; what is none of them as it is."""

        def own(other):
            if other.graph is model.graph:
                return other
            if other.op != "get_attr":
                return operand(other, *other.value.shape)
            # Passes read the values of a code table.
            made = create_getattr_from_value(
                model, model.graph, other.name, other.value
            )
            set_node_value(made, other.value)
            return made

        args, kwargs = map_arg((args, kwargs), own)
        made = model.graph.call_function(target, args, kwargs)
        set_node_value(made, node.value.new_empty(shape))
        made.meta["dtype"] = node.meta.get("dtype")
        return made

    args = (
        operand(gemm.args[0], count, size, inputs),
        operand(gemm.args[1], count, inputs, outputs),
    )
    kwargs = dict(gemm.kwargs)
    if block > 1:
        scale = operand(kwargs["input_scale"], count, size, inputs // block)
        kwargs["input_scale"] = scale
        scale = operand(kwargs["weight_scale"], count, inputs // block, outputs)
        kwargs["weight_scale"] = scale
    shape = count, size, outputs
    in_blocks = call(gemm, GROUPED_GEMMS[gemm.target], args, kwargs, shape)
    result = in_blocks
    # An integer sum leaves the array through its dequantize alone.
    for reader in gemm.users:
        if reader.target is _DEQUANTIZE:
            args = result, *reader.args[1:]
            result = call(reader, reader.target, args, reader.kwargs, shape)
            break
    model.graph.output(result)
    pad_small_matmuls(model, config)
    if size > 1 and in_blocks.shape[1] > size:
        return math.inf
    write_unit_ops(model, config)
    try:
        return price(model, config)
    except NotImplementedError:
        # Another size may have one.
        return math.inf


def _padded(size, multiple):
    return -(-size // multiple) * multiple


def _count_up(values, emit):
    """The place of each of ``values``, which are not negative."""
    ones = emit(aten.ge.Scalar, values, 0)
    count = emit(aten.cumsum.default, ones, 0, dtype=torch.int32)
    return emit(aten.sub.Tensor, count, 1)


def _block_table(offsets, row_count, experts, size, emit):
    """The first row and the expert of each block of ``size`` rows. Those blocks
    that are left over start behind the last row."""
    count = _block_count(row_count, experts, size)
    int32 = {"dtype": torch.int32}
    end = emit(aten._to_copy.default, offsets, **int32)
    start = emit(aten.constant_pad_nd.default, end, [1, 0], 0)
    start = emit(aten.slice.Tensor, start, 0, 0, experts)
    rows = emit(aten.sub.Tensor, end, start)
    blocks = emit(aten.add.Tensor, rows, size - 1)
    blocks = emit(aten.div.Tensor_mode, blocks, size, rounding_mode="floor")
    # How many blocks there are up to its last one, and ahead of its first.
    last = emit(aten.cumsum.default, blocks, 0, **int32)
    before = emit(aten.sub.Tensor, last, blocks)
    # A block is of the expert behind all those whose blocks end ahead of it.
    ends = emit(aten._to_copy.default, last, dtype=torch.float32)
    ended = emit(aten.histc.default, ends, count + 1, 0, count)
    ended = emit(aten.slice.Tensor, ended, 0, 0, count)
    expert = emit(aten.cumsum.default, ended, 0, **int32)
    expert = emit(aten.clamp.default, expert, 0, experts - 1)
    if size == 1:
        # Block and row are the same.
        return None, expert
    # Its first row: that of the expert, and the rows of those between.
    number = _count_up(expert, emit)
    before = emit(aten.mul.Tensor, before, size)
    first = emit(aten.sub.Tensor, start, before)
    first = emit(aten.index_select.default, first, 0, expert)
    first = emit(aten.add.Tensor, first, emit(aten.mul.Tensor, number, size))
    return first, expert


def _as_rows(blocks, size, first, row_count, emit):
    """The rows that ``blocks`` give."""
    if size == 1:
        return _moved(emit, aten.squeeze.dim, blocks, 1)
    return _moved(emit, _SCATTER, blocks, first, row_count)


def _moved(emit, move, source, *args):
    """A ``move`` of the elements of ``source``, stored as they are."""
    made = emit(move, source, *args)
    made.meta["dtype"] = source.meta.get("dtype")
    return made
