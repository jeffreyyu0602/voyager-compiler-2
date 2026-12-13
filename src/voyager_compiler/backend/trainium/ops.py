"""Trainium's own ops, in the ``trainium`` op library, and their classes.

The K-major twins ``normalize_activation_layout`` (``layout.py``)
retargets to.  The attention twin, ``sdpa_kmajor``, reads its query and key
``[..., head_dim, tokens]``, its value and mask as aten's, and writes
``[..., tokens, head_dim]``, or ``[..., head_dim, tokens]`` given
``transpose_output``.  The RMS norm twin, ``rms_norm_kmajor``, normalizes
``[..., hidden, tokens]`` over its hidden dim, the second-last, by a
``[hidden, 1]`` weight.  Each is registered with the shared passes as the
kind of op it is (``register_flash_attention``, ``register_norm``), so they
group and tile it as they do aten's.

Two ops are instructions of the flash attention's kernel that each make
two results (``bufferize/attention.py``): ``select_max`` copies scores out
with their row max -- given a ``bound`` per row, the keys whose index
(``start`` plus the column) is past it take ``fill`` -- and ``exp_sum``
takes ``exp(scale·scores + bias)`` at ``dtype`` with its float32 row sum.
"""

import torch

from voyager_compiler.codegen.node_info import (
    AttentionLayout,
    register_flash_attention,
    register_norm,
)
from voyager_compiler.ops.layout import register_conv_layout

# The library's handle must stay alive for its registrations to persist.
_LIBRARY = torch.library.Library("trainium", "DEF")
_LIBRARY.define(
    "sdpa_kmajor(Tensor query, Tensor key, Tensor value, "
    "Tensor? attn_mask=None, float dropout_p=0.0, bool is_causal=False, *, "
    "float? scale=None, bool enable_gqa=False, bool transpose_output=False) "
    "-> Tensor"
)
_LIBRARY.define(
    "rms_norm_kmajor(Tensor input, Tensor? weight=None, float? eps=None) "
    "-> Tensor"
)
_LIBRARY.define(
    "select_max(Tensor scores, Tensor? bound=None, int start=0, "
    "float fill=0.0) -> (Tensor, Tensor)"
)
_LIBRARY.define(
    "exp_sum(Tensor scores, Tensor bias, float scale, ScalarType dtype) "
    "-> (Tensor, Tensor)"
)


@torch.library.impl(_LIBRARY, "sdpa_kmajor", "CompositeExplicitAutograd")
def _sdpa_kmajor(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
    transpose_output=False,
):
    out = torch.ops.aten.scaled_dot_product_attention(
        query.mT.contiguous(),
        key.mT.contiguous(),
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )
    return out.mT.contiguous() if transpose_output else out


@torch.library.impl(_LIBRARY, "rms_norm_kmajor", "CompositeExplicitAutograd")
def _rms_norm_kmajor(input, weight=None, eps=None):
    hidden = [input.shape[-2]]
    if weight is not None:
        weight = weight.reshape(hidden)
    out = torch.ops.aten.rms_norm(input.mT, hidden, weight, eps)
    return out.mT.contiguous()


@torch.library.impl(_LIBRARY, "select_max", "CompositeExplicitAutograd")
def _select_max(scores, bound=None, start=0, fill=0.0):
    kept = scores.clone()
    if bound is not None:
        keys = start + torch.arange(
            scores.shape[-1], dtype=torch.float32, device=scores.device
        )
        kept = torch.where(keys <= bound, scores, fill)
    return kept, torch.amax(kept, -1, keepdim=True)


@torch.library.impl(_LIBRARY, "exp_sum", "CompositeExplicitAutograd")
def _exp_sum(scores, bias, scale, dtype):
    exps = torch.exp(scores * scale + bias)
    return exps.to(dtype).clone(), torch.sum(exps, -1, keepdim=True)


SDPA_KMAJOR = torch.ops.trainium.sdpa_kmajor.default
RMS_NORM_KMAJOR = torch.ops.trainium.rms_norm_kmajor.default
SELECT_MAX = torch.ops.trainium.select_max.default
EXP_SUM = torch.ops.trainium.exp_sum.default


def _sdpa_kmajor_layout(node):
    """How ``sdpa_kmajor`` ``node`` stores its operands: its query and key
    K-major, its output as ``transpose_output`` says."""
    return AttentionLayout(True, node.kwargs.get("transpose_output", False))


register_flash_attention(SDPA_KMAJOR, _sdpa_kmajor_layout)
register_norm(RMS_NORM_KMAJOR)

# A dense conv's weight stored contraction-major, ``[in, kH, kW, out]``: the
# ``layout`` of ``quantized_ops.conv2d`` Trainium's convs take
# (``layout.store_conv_weights``), the projection from ``[out, in, kH,
# kW]``.
CONTRACTION_MAJOR_CONV = "nchw_ihwo"
CONV_WEIGHT_DIMS = (1, 2, 3, 0)
register_conv_layout(CONTRACTION_MAJOR_CONV, CONV_WEIGHT_DIMS)
