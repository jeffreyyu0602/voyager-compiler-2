"""Zeros behind a GEMM, a conv or an attention that the array has no block for.

The array reads a sum of its accumulation buffer without waiting for the last
write, so a matrix op that sums over several steps needs a number of outputs
between two sums into one row (``planner/README.md``, section 1).  It works in
blocks, which are equal parts and fit its buffers.  One that has fewer outputs
in all, or no such part, as an image of 1 x 551, is padded here.
"""

import functools
import itertools
import logging
import math

import torch
from torch.fx import Graph, GraphModule

from voyager_compiler import _native
from voyager_compiler.codegen import (
    backwards_of,
    behind_pair,
    insert_pad,
    pad_backward,
    pad_input_node,
    quantize_ahead,
    slice_output,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import (
    get_arg_value,
    propagate_shape,
    set_node_value,
)

from .single_ops import (
    conv_windows,
    least_outputs,
    may_part,
    recorded_shape,
)

logger = logging.getLogger(__name__)

_SLICE = torch.ops.aten.slice.Tensor
_ATTENTIONS = (
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.quantized_ops.sdpa_mx.default,
)


def _divisors(size):
    return [part for part in range(1, size + 1) if size % part == 0]


def _windows(node):
    """How GEMM or conv ``node`` steps over the rows of its input, or over the
    rows and columns of its images.

    Returns:
        The dims of its result that count these, and for each the size and
        the stride of the window.
    """
    if not is_conv2d(node):
        return (len(node.shape) - 2,), (1,), (1,)
    stride = get_arg_value(node, 3, "stride", [1])
    return (2, 3), node.args[1].shape[-2:], (stride[0], stride[-1])


def _steps(node, array):
    """The steps of the array over what GEMM or conv ``node`` sums up."""
    input = node.args[0].shape
    _, window, _ = _windows(node)
    channels = input[1] if is_conv2d(node) else input[-1]
    return math.prod(window) * math.ceil(channels / array[0])


def _has_block(node, shape, least, config):
    """Whether the array can work on GEMM or conv ``node`` in blocks if its
    result had ``shape``: equal parts of it with at least ``least`` outputs
    between two sums into a row that fit the array's buffers."""
    dims, window, stride = _windows(node)
    if math.prod(window) > 1:
        # The array steps over the features outside of a window.
        features = 1
    elif is_conv2d(node):
        features = shape[1] // config.pe_array_size[1]
    else:
        shares_weight = len(node.args[1].shape) == 2
        batch = math.prod(shape[:-2]) if shares_weight else 1
        features = batch * shape[-1] // config.pe_array_size[1]
    inputs = config.input_buffer_size or math.inf
    sums = config.accum_buffer_size or math.inf
    for block in itertools.product(*(_divisors(shape[dim]) for dim in dims)):
        kept = map(_native.buffered_rows, block, window, stride)
        if math.prod(kept) > inputs:
            continue
        outputs = (math.prod(block) * part for part in _divisors(features))
        if any(least <= count <= sums for count in outputs):
            return True
    return False


def _size_with_blocks(node, least, config):
    """The dim of the result of GEMM or conv ``node`` to pad, a matrix's rows
    or an image's rows or columns, and its size then: the fewest elements with
    which the array has a block (``_has_block``); None if it has one, or
    would have none."""
    found = []
    for dim in _windows(node)[0]:
        shape = list(node.shape)
        for size in range(shape[dim], shape[dim] + least + 1):
            shape[dim] = size
            if _has_block(node, shape, least, config):
                found.append((math.prod(shape), dim, size))
                break
    _, dim, size = min(found, default=(0, 0, node.shape[0]))
    return None if size == node.shape[dim] else (dim, size)


def _slice_result(model, node, dim, size, config):
    """Slice dim ``dim`` of the result of GEMM or conv ``node`` back to
    ``size``."""
    # A window on the first zeros still reaches what lies ahead of them.
    _, window, _ = _windows(node)
    has_bias = get_arg_value(node, 2, "bias") is not None
    dropped = None if has_bias or math.prod(window) > 1 else 0
    parted = functools.partial(may_part, config=config)
    end, dropped = behind_pair(node, (dim, 0, size), dropped, parted)
    # Behind the slice of padded channels, so that it moves on alone.
    while len(end.users) == 1:
        (reader,) = end.users
        if (
            reader.target is not _SLICE
            or reader.args[1] % len(node.shape) == dim
        ):
            break
        propagate_shape(reader)
        end = reader
    slice_output(model, end, (dim, 0, size), dropped)


def _drop_zeros(model, node, shape, config):
    """Slice the result of GEMM or conv ``node``, whose input was padded, back
    to ``shape`` in each dim that has grown and is not sliced yet."""
    before = node.shape
    propagate_shape(node)
    for dim, size in enumerate(shape):
        if node.shape[dim] > size == before[dim]:
            _slice_result(model, node, dim, size, config)
    # The slices behind it, of its channels and of its other rows, see them too.
    grown = [node]
    while grown:
        op = grown.pop()
        readers = [
            user
            for user in op.users
            if user.target is _SLICE or not may_part(op, user, config)
        ]
        for reader in readers:
            propagate_shape(reader)
        grown.extend(readers)


def _pad_queries(model, node, least, pe_array_size):
    """Pad the queries of attention ``node`` with rows of zeros until each of
    its two GEMMs that sums over several steps, the scores over the features
    and the context over the keys, has ``least`` outputs, and slice its result
    back.  Its backward gets the rows too.  One with residual operands stays as
    it is: a unit takes those row by row, so each row costs more than it
    saves."""
    if any(
        get_arg_value(node, 6 + nth, f"{operand}_residual") is not None
        for nth, operand in enumerate(("query", "key", "value"))
    ):
        return
    query, key, value = node.args[:3]
    queries, keys = query.shape[-2], key.shape[-2]
    reduction, columns = pe_array_size
    gemms = (query.shape[-1], keys), (keys, value.shape[-1])
    # Several heads that share a key and a value are rows of one GEMM.
    heads = math.prod(query.shape[:-2]) // math.prod(key.shape[:-2])
    outputs = [
        heads * math.ceil(width / columns)
        for summed, width in gemms
        if summed > reduction
    ]
    if not outputs:
        return
    count = math.ceil(least / min(outputs)) - queries
    is_causal = get_arg_value(node, 5, "is_causal", False)
    if count <= 0 or is_causal and queries + count > keys:
        return
    mask = get_arg_value(node, 3, "attn_mask")
    padding = [0, 0, 0, count]
    backwards = backwards_of(node)
    for reader in (node, *backwards):
        if reader.args[0] is query:
            pad_input_node(model, reader, (0,), padding, padding, False)
    if mask is not None and mask.shape[-2] == queries > 1:
        node.replace_input_with(mask, insert_pad(model, mask, padding, 0))
    propagate_shape(node)
    for backward in backwards:
        sizes = {-2: (queries, keys, keys)}
        pad_backward(model, node, backward, mask, count, sizes)
    slice_output(model, node, (len(node.shape) - 2, 0, queries), None)


def padded_alone(conv, channels, dtypes, config):
    """Conv ``conv`` as ``pad_small_matmuls`` will leave it.

    Args:
        conv: A conv2d of one group, its shapes known, which stays as it is.
        channels: The input and output channels it has by then.
        dtypes: The dtypes in which its input, weight and result are stored.
        config: The ``AcceleratorConfig``.

    Returns:
        A conv2d in a graph of its own.
    """
    graph = Graph()
    image, weight = graph.placeholder("image"), graph.placeholder("weight")
    window = [
        get_arg_value(conv, 3, "stride", [1, 1]),
        get_arg_value(conv, 4, "padding", [0, 0]),
    ]
    alone = graph.call_function(conv.target, (image, weight, None, *window))
    graph.output(alone)
    batch, _, *sides = recorded_shape(conv.args[0])
    kernel = recorded_shape(conv.args[1])[2:]
    shapes = (batch, channels[0], *sides), (*channels[::-1], *kernel)
    for node, shape in zip((image, weight), shapes):
        value = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        set_node_value(node, value)
    propagate_shape(alone)
    for node, dtype in zip((image, weight, alone), dtypes):
        node.meta["dtype"] = dtype
    pad_small_matmuls(GraphModule({}, graph), config)
    return alone


def pad_small_matmuls(model, config):
    """Pad each GEMM, conv and attention of the array that sums over several
    steps with zeros until the array has a block with the outputs that this
    needs, and slice its result back.

    Args:
        model: The graph module, its channels padded, rewritten in place.
        config: The ``AcceleratorConfig``.
    """
    gemms = [node for node in model.graph.nodes if is_gemm_op(node)]
    for node in filter(is_conv2d, gemms):
        # Ahead of any row added to an image, along which it then steps.
        stride = _native.array_stride(*conv_windows(node))
        if stride is not None and len(node.args) > 3:
            node.update_arg(3, [stride, stride])
    # Asked and noted ahead of all padding, which other readers can share.
    shapes = {node: tuple(node.shape) for node in gemms}
    least = {node: least_outputs(node, config) for node in gemms}
    attentions = {
        node: least_outputs(node, config)
        for node in model.graph.nodes
        if node.target in _ATTENTIONS
    }
    for node in gemms:
        if _steps(node, config.pe_array_size) == 1:
            continue
        # The pointers of a sparse input count the rows that its quantize had.
        is_sparse = node.kwargs.get("A_indptr") is not None
        if is_sparse and quantize_ahead(node, 0) is None:
            logger.warning(
                f"{node.name}: it has few rows and gets none of zeros: an op "
                "that is no GEMM reads the table of its outliers"
            )
            continue
        propagate_shape(node)
        padded = _size_with_blocks(node, least[node], config)
        if padded is not None:
            dim, size = padded
            dims, _, stride = _windows(node)
            count = (size - node.shape[dim]) * stride[dims.index(dim)]
            behind = len(node.args[0].shape) - 1 - dim
            padding = [0, 0] * behind + [0, count]
            pad_input_node(model, node, (0,), padding, padding, False)
            # At once, so that no GEMM behind them takes the zeros for its own.
            for reader in shapes:
                if reader.args[0] is node.args[0]:
                    _drop_zeros(model, reader, shapes[reader], config)
    for node, outputs in attentions.items():
        _pad_queries(model, node, outputs, config.pe_array_size)
    model.graph.lint()
    model.recompile()
