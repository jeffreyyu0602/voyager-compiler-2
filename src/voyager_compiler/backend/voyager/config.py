"""Voyager's hooks into the shared compiler.

An ``AcceleratorConfig`` describes a Voyager accelerator, and its ``backend``
answers through the function here, as a ``TrainiumConfig`` answers through its
own (``backend/trainium/config.py``).
"""

import functools

import torch

from voyager_compiler.backend.hooks import Backend
from voyager_compiler.export_utils import OPTIONAL_OPS
from voyager_compiler.ops import is_conv2d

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
        transform=functools.partial(_transform, config=config),
        # Fetch 0 steps a last-dim slice in whole vectors, never elements
        # (RTL src/vector_unit/VectorFetch.h, send_request_0).
        reads_stepped_last_dim=False,
    )
