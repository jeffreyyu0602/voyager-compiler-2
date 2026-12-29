"""Voyager's hooks into the shared compiler.

An ``AcceleratorConfig`` describes a Voyager accelerator, and its ``backend``
answers through the function here, as a ``TrainiumConfig`` answers through its
own (``backend/trainium/config.py``).
"""

import functools
import itertools
import math

import torch

from voyager_compiler.backend.hooks import Backend
from voyager_compiler.codegen.node_info import (
    divisors,
    dtype_byte_size,
    largest_block,
    whole_row_dims,
)
from voyager_compiler.export_utils import OPTIONAL_OPS
from voyager_compiler.ops import is_conv2d, is_gemm_op

from .decompositions import DECOMPOSITIONS, rewrite_for_vector_unit
from .grouped_gemms import GROUPED_GEMMS, as_batch
from .emit import compile_graph
from .layout import write_unit_ops
from .padding import pad_small_matmuls
from .single_ops import MATRIX_VECTOR_UNIT, unit_of

# Input channels of an image network's first conv, and the windows under which
# the array packs them (``toolchain/Tiling.cc``).
IMAGE_CHANNELS = 3
PACKED_IMAGE_WINDOWS = ((7, 7), (16, 16))

# What the CPU takes to send the passes of one step: of a layer norm, the
# longest of the norms and softmaxes, and of an attention.
NORM_STEP_CYCLES = 3200
ATTENTION_STEP_CYCLES = 6550
_ATTENTIONS = (
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.quantized_ops.sdpa_mx.default,
)


def _pads_matrix_op(op):
    """Whether ``op``'s channels pad to the array: not those of an image that
    the array packs.  An MX conv's scale holds one entry per block of channels,
    which packing cannot apply, so its channels do pad."""
    if not is_conv2d(op) or op.kwargs.get("block_size") is not None:
        return True
    input, weight = op.args[:2]
    return (
        input.shape[1] != IMAGE_CHANNELS
        or tuple(weight.shape[-2:]) not in PACKED_IMAGE_WINDOWS
    )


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
      and as the input buffer and the accumulation buffer have entries.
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
    pad_small_matmuls(model, config)
    write_unit_ops(model, config)
    rewrite_for_vector_unit(model, config)


def backend(config):
    """The hooks of the accelerator that ``config`` describes."""
    return Backend(
        functools.partial(unit_of, config=config),
        compile_graph,
        # The vector unit computes the activations; ``DECOMPOSITIONS`` writes
        # the others as chains of its stages, which are shorter than torch's.
        whole_ops=OPTIONAL_OPS,
        cpu_holds_scalars=True,
        decompositions=DECOMPOSITIONS
        | dict.fromkeys(
            GROUPED_GEMMS, functools.partial(as_batch, config=config)
        ),
        reduction_width=functools.partial(_reduction_width, config=config),
        pads_matrix_op=_pads_matrix_op,
        takes_rows=functools.partial(_takes_rows, config=config),
        takes_attention=functools.partial(_takes_attention, config=config),
        transform=functools.partial(_transform, config=config),
        # Fetch 0 steps a last-dim slice in whole vectors, never elements
        # (RTL src/vector_unit/VectorFetch.h, send_request_0).
        reads_stepped_last_dim=False,
    )
