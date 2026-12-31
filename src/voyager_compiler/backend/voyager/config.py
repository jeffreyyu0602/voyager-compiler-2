"""Voyager's hooks into the shared compiler.

An ``AcceleratorConfig`` describes a Voyager accelerator, and its ``backend``
answers through the function here, as a ``TrainiumConfig`` answers through its
own (``backend/trainium/config.py``).
"""

import functools
import itertools
import math

import torch

from voyager_compiler import _native
from voyager_compiler.backend.hooks import Backend
from voyager_compiler.codegen import scale_by_reciprocals_ahead_of_quantizes
from voyager_compiler.codegen import (
    keep_attention_statistics,
    pad_matrix_op_dimensions,
    pad_whole_rows,
    write_out_unplanned_attentions,
)
from voyager_compiler.codegen.node_info import (
    divisors,
    dtype_byte_size,
    largest_block,
    ops_to_softmax,
    whole_row_dims,
)
from voyager_compiler.export_utils import OPTIONAL_OPS
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import get_arg_value

from .decompositions import decompositions, rewrite_for_vector_unit
from .grouped_gemms import GROUPED_GEMMS, as_batch
from .emit import compile_graph
from .layout import write_unit_ops
from .padding import pad_small_matmuls, padded_alone
from .single_ops import (
    MATRIX_VECTOR_UNIT,
    conv_windows,
    has_conv_plan,
    may_part,
    has_plan_alone,
    recorded_shape,
    unit_of,
)

# Input channels of an image network's first conv, which the array may pack.
IMAGE_CHANNELS = 3

# What the CPU takes to send the passes of one step: of a layer norm, the
# longest of the norms and softmaxes, and of an attention.
NORM_STEP_CYCLES = 3200
ATTENTION_STEP_CYCLES = 6550
_ATTENTIONS = (
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.quantized_ops.sdpa_mx.default,
)


def _vector_dtype(config):
    """The name of the dtype that the vector unit computes in."""
    return str(config.vector_unit_dtype).removeprefix("torch.")


def _packs_image(op, config):
    """Whether the array packs the channels of the image that the conv ``op``
    reads, as they are.  It does under one window (``PACKED_WINDOW`` in
    ``hardware.rs``), for one image that fits the scratchpad.  An MX conv's
    scale holds one entry per block of channels, which packing cannot apply."""
    channels = op.args[1].shape[1::-1]
    if channels[0] != IMAGE_CHANNELS or op.kwargs.get("block_size") is not None:
        return False
    dtypes = [node.meta.get("dtype") for node in (*op.args[:2], op)]
    if not may_part(op, None, config):
        # The pass that makes such sums decodes them, so no kernel stores them.
        dtypes[2] = _vector_dtype(config)
    return has_conv_plan(op, config, channels, dtypes)


def _runs_conv(conv, config):
    """Whether the target runs ``conv``, not quantized yet, as a conv: one of a
    channel in each group always, one of several channels in several groups
    never.  Of one group the array does the window, and has a plan for the conv
    padded to whole blocks of channels and to a block of its image
    (``pad_small_matmuls``).  Patches of an image are cheaper as a GEMM, which
    sums a whole patch at once."""
    weight = recorded_shape(conv.args[1])
    groups = get_arg_value(conv, 6, "groups", 1)
    if groups > 1:
        return weight[0] == groups and weight[1] == 1
    windows = conv_windows(conv)
    _, window, _, padding, _ = windows
    stride = _native.array_stride(*windows)
    if stride is None:
        return False
    is_patch = window == [stride, stride] and not any(padding)
    if weight[1] == IMAGE_CHANNELS and is_patch:
        return False
    taken = config.matrix_input_dtypes[0]
    dtypes = (taken, taken, _vector_dtype(config))
    channels = [
        math.ceil(count / block) * block
        for count, block in zip(weight[1::-1], config.pe_array_size)
    ]
    padded = padded_alone(conv, channels, dtypes, config)
    return has_conv_plan(padded, config, channels, dtypes)


def _reduction_width(op, config):
    if op.target is torch.ops.quantized_ops.sdpa_mx.default:
        # The GEMMs of one query row, as ``choose_gemm_unit`` places them.
        is_row = op.args[0].shape[-2] == 1
        has_unit = is_row and config.has_matrix_vector_unit
        return config.matrix_vector_lanes if has_unit else 1
    if unit_of(op, config).unit == MATRIX_VECTOR_UNIT:
        return config.matrix_vector_lanes
    return 1


def _takes_tokens(op, tokens, config):
    """``_takes_rows`` of attention ``op`` with ``tokens`` queries and keys:
    whether some equal blocks of both fit into the scratchpad and have as many
    scores as the array computes in half of the time that the CPU takes for a
    step. Two GEMMs take the features of each."""
    side, features = config.pe_array_size[0], op.args[0].shape[-1]
    query, key = op.args[:2]
    # The heads of a group of queries count as more rows.
    heads = query.shape[-3] // key.shape[-3] if len(query.shape) > 2 else 1
    sides = [math.ceil(n / side) for n in (heads * tokens, tokens)]
    scores = [
        (rows * side) * (columns * side)
        for rows, columns in itertools.product(*map(divisors, sides))
        if _attention_bytes(rows * side, columns * side, features)
        <= config.scratchpad_size
    ]
    least = ATTENTION_STEP_CYCLES * side**2 / (4 * features)
    return max(scores, default=0) >= min(least, math.prod(sides) * side**2)


def _attention_bytes(queries, keys, features):
    """What a tile of an attention holds in 16 bits: two slots of the query,
    the key, the value, the context and the scores, and one of the output."""
    held = 5 * queries * features + 4 * keys * features + 2 * queries * keys
    return 2 * held


def _takes_attention(op, config):
    """``Backend.takes_attention``: whether the vector unit needs longer for the
    two products of each score and feature than the CPU for the step in which
    the array takes one set of keys."""
    query, key = op.args[:2]
    of_a_set = math.prod(query.shape) / math.prod(key.shape[:-2])
    lanes = config.vector_lanes
    if config.scratchpad_word_bytes is not None:
        # A word of the scratchpad holds that many values of 16 bits.
        lanes = min(lanes, config.scratchpad_word_bytes // 2)
    cycles = 2 * of_a_set * key.shape[-2] / lanes
    return cycles >= ATTENTION_STEP_CYCLES


def _takes_rows(op, rows, config):
    """``Backend.takes_rows``: whether equal blocks of ``rows`` rows fill the
    unit for as long as the CPU takes to send a step.

    - A GEMM's block has as many rows as the array waits for the next weights,
      and as the input buffer and the accumulation buffer have entries.  If a
      softmax reads its rows, whole ones also have to fit on chip.
    - An attention's has scores enough (``_takes_tokens``).
    - A norm or a softmax takes whole rows, which the DMA loads and stores.
    """
    if config.scratchpad_size is None:
        return True
    side = config.pe_array_size[0]
    if op.target in _ATTENTIONS:
        return _takes_tokens(op, rows, config)
    if is_gemm_op(op):
        sizes, least = (rows,), side
        most = min(config.input_buffer_size, config.accum_buffer_size)
        if ops_to_softmax(op):
            row_bytes = op.shape[-1] * dtype_byte_size(op.value.dtype)
            # What the product reads, its rows and those of the softmax.
            most = min(most, config.scratchpad_size // 3 // row_bytes)
    else:
        whole = whole_row_dims(op)
        value = op.args[0]
        dtype = value.meta.get("dtype") or value.value.dtype
        row_bytes = math.prod(op.shape[-whole:]) * dtype_byte_size(dtype)
        sizes = *op.shape[: -whole - 1], rows
        bytes_per_cycle = config.dram_bandwidth / config.frequency
        least = NORM_STEP_CYCLES * bytes_per_cycle / 2 / row_bytes
        # The rows, their results and what a layer norm keeps between.
        most = config.scratchpad_size // 3 // row_bytes
    enough = min(least, math.prod(sizes))
    return least > most or largest_block(sizes, most) >= enough


def _transform(model, config):
    # The vector unit multiplies by the reciprocal of one number, in its dtype.
    scale_by_reciprocals_ahead_of_quantizes(model)
    pad_small_matmuls(model, config)
    # Asked of the attentions as the kernels get them: padded.
    keep_attention_statistics(model)
    has_plan = functools.partial(has_plan_alone, config=config)
    if write_out_unplanned_attentions(model, has_plan):
        # Their GEMMs are padded as any other.
        hooks = backend(config)
        pad_matrix_op_dimensions(
            model,
            config.pe_array_size,
            config.vector_lanes,
            hooks.reduction_width,
            hooks.pads_matrix_op,
            hooks.takes_rows,
            hooks.may_part,
        )
        pad_whole_rows(model, hooks.takes_rows)
        pad_small_matmuls(model, config)
    write_unit_ops(model, config)
    rewrite_for_vector_unit(model, config)


def backend(config):
    """The hooks of the accelerator that ``config`` describes."""
    return Backend(
        functools.partial(unit_of, config=config),
        compile_graph,
        # The vector unit computes the activations; ``decompositions`` writes
        # the others as chains of its stages, which are shorter than torch's.
        whole_ops=OPTIONAL_OPS,
        has_attention_backward=True,
        cpu_holds_scalars=True,
        decompositions=decompositions(config)
        | dict.fromkeys(
            GROUPED_GEMMS, functools.partial(as_batch, config=config)
        ),
        reduction_width=functools.partial(_reduction_width, config=config),
        pads_matrix_op=lambda op: not (
            is_conv2d(op) and _packs_image(op, config)
        ),
        takes_rows=functools.partial(_takes_rows, config=config),
        may_part=functools.partial(may_part, config=config),
        takes_attention=functools.partial(_takes_attention, config=config),
        runs_conv=functools.partial(_runs_conv, config=config),
        pads_images=True,
        transform=functools.partial(_transform, config=config),
        # Fetch 0 steps a last-dim slice in whole vectors, never elements
        # (RTL src/vector_unit/VectorFetch.h, send_request_0).
        reads_stepped_last_dim=False,
    )
