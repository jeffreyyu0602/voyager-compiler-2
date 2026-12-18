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

Three ops are instructions that each make two results: the flash
attention's (``bufferize/attention.py``) ``select_max`` copies scores out
with their row max -- given a ``bound`` per row, the keys whose index
(``start`` plus the column) is past it take ``fill`` -- and ``exp_sum``
takes ``exp(scale·scores + bias)`` at ``dtype`` with its row sum, which a
vector kernel's joined pass writes too; ``scalar_reduce`` is ``data op
operand`` cast to ``dtype`` with its row ``reduction`` (``amax`` or
``sum``), VectorE's ``tensor_scalar_reduce`` (``bufferize.gemm.
FormPass``).

``block_gemm(input, weight, block_expert, block_rows, block_count)`` is a
grouped GEMM run as blocks of rows, each block one expert's (the rewrite of
``aten._grouped_mm``, ``decompositions.py``): it multiplies rows of
``input`` ``[S, K]`` by expert weights ``weight`` ``[E, K, N]``; block
``b`` of the first ``block_count`` takes expert ``block_expert[b]`` and the
rows ``block_rows[b]`` name, a position of ``S`` or more naming no row.
Row ``s`` of the ``[S, N]`` result is ``input[s] @ weight[e]`` for the
block that names it, zero when none does.  It is registered as a compute op
(``register_compute_op``).

Three DMAs of the gather, scatter and ``block_gemm`` kernels move rows by
positions an on-chip tile holds (``bufferize/index.py``), each writing its
destination in place, as ``voyager.async_load`` / ``async_store`` do:

- ``gather_load(src, dst, offsets, positions)``: row ``i`` of ``dst`` (its
  leading dims flattened, the dims of a row of ``src`` after them) is the
  block at ``offsets`` of row ``positions[i]`` of ``src``;
- ``scatter_store(src, dst, offsets, positions)``: the block at
  ``offsets`` of row ``positions[i]`` of ``dst`` is row ``i`` of ``src``;
- ``offset_load(src, dst, offsets, position)``: ``dst`` is the block at
  ``offsets`` of ``src[position]``, ``position`` a one-element tile.

A position outside the rows of the HBM tensor moves nothing, as the DMA's
``oob_mode.skip`` does.
"""

import torch
from torch.fx.node import has_side_effect

from voyager_compiler.codegen.node_info import (
    AttentionLayout,
    register_compute_op,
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
_LIBRARY.define(
    "scalar_reduce(Tensor data, str op, float operand, ScalarType dtype, "
    "str reduction) -> (Tensor, Tensor)"
)

_LIBRARY.define(
    "block_gemm(Tensor input, Tensor weight, Tensor block_expert, "
    "Tensor block_rows, Tensor block_count) -> Tensor"
)

_LIBRARY.define(
    "gather_load(Tensor src, Tensor(a!) dst, SymInt[] offsets, "
    "Tensor positions) -> ()"
)
_LIBRARY.define(
    "scatter_store(Tensor src, Tensor(a!) dst, SymInt[] offsets, "
    "Tensor positions) -> ()"
)
_LIBRARY.define(
    "offset_load(Tensor src, Tensor(a!) dst, SymInt[] offsets, "
    "Tensor position) -> ()"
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


# The ALU ops ``scalar_reduce`` applies, by aten name, each of a tensor and
# a number.
_SCALAR_OPS = {
    "add": torch.add,
    "sub": torch.sub,
    "mul": torch.mul,
    "maximum": torch.clamp_min,
}


@torch.library.impl(_LIBRARY, "scalar_reduce", "CompositeExplicitAutograd")
def _scalar_reduce(data, op, operand, dtype, reduction):
    value = _SCALAR_OPS[op](data, operand).to(dtype)
    reduced = getattr(torch, reduction)(value, -1, keepdim=True)
    return value.clone(), reduced


@torch.library.impl(_LIBRARY, "block_gemm", "CompositeExplicitAutograd")
def _block_gemm(input, weight, block_expert, block_rows, block_count):
    rows = input.shape[0]
    out = input.new_zeros(rows, weight.shape[-1])
    experts = block_expert.reshape(-1)
    for b in range(int(block_count.reshape(-1)[0])):
        positions = block_rows[b].long()
        positions = positions[positions < rows]
        out[positions] = input[positions] @ weight[int(experts[b])]
    return out


@torch.library.register_fake("trainium::block_gemm")
def _block_gemm_fake(input, weight, block_expert, block_rows, block_count):
    return input.new_empty(input.shape[0], weight.shape[-1])


def _row_blocks(rows, block_shape, offsets, positions):
    """``(chosen, inside)``: the windows ``block_shape`` at ``offsets`` of
    the rows of ``rows`` that ``positions`` name, one per position (a
    position outside the rows naming row 0), and which positions lie
    inside the rows."""
    flat = positions.reshape(-1).long()
    inside = (flat >= 0) & (flat < rows.shape[0])
    picked = rows[torch.where(inside, flat, 0)]
    window = tuple(slice(o, o + n) for o, n in zip(offsets, block_shape))
    return picked[(slice(None),) + window], inside


@torch.library.impl(_LIBRARY, "gather_load", "CompositeExplicitAutograd")
def _gather_load(src, dst, offsets, positions):
    block_shape = dst.shape[dst.dim() - (src.dim() - 1) :]
    chosen, inside = _row_blocks(src, block_shape, offsets, positions)
    landing = dst.view(-1, *block_shape)
    landing[inside] = chosen[inside].to(dst.dtype)


@torch.library.register_fake("trainium::gather_load")
def _gather_load_fake(src, dst, offsets, positions):
    return None


@torch.library.impl(_LIBRARY, "scatter_store", "CompositeExplicitAutograd")
def _scatter_store(src, dst, offsets, positions):
    block_shape = src.shape[src.dim() - (dst.dim() - 1) :]
    rows = src.reshape(-1, *block_shape)
    flat = positions.reshape(-1).long()
    window = tuple(slice(o, o + n) for o, n in zip(offsets, block_shape))
    for i, row in enumerate(flat.tolist()):
        if 0 <= row < dst.shape[0]:
            dst[(row,) + window] = rows[i].to(dst.dtype)


@torch.library.register_fake("trainium::scatter_store")
def _scatter_store_fake(src, dst, offsets, positions):
    return None


@torch.library.impl(_LIBRARY, "offset_load", "CompositeExplicitAutograd")
def _offset_load(src, dst, offsets, position):
    row = int(position.reshape(-1)[0])
    if not 0 <= row < src.shape[0]:
        return
    window = tuple(slice(o, o + n) for o, n in zip(offsets, dst.shape))
    dst.copy_(src[row][window])


@torch.library.register_fake("trainium::offset_load")
def _offset_load_fake(src, dst, offsets, position):
    return None


SDPA_KMAJOR = torch.ops.trainium.sdpa_kmajor.default
RMS_NORM_KMAJOR = torch.ops.trainium.rms_norm_kmajor.default
SELECT_MAX = torch.ops.trainium.select_max.default
EXP_SUM = torch.ops.trainium.exp_sum.default
BLOCK_GEMM = torch.ops.trainium.block_gemm.default
GATHER_LOAD = torch.ops.trainium.gather_load.default
SCATTER_STORE = torch.ops.trainium.scatter_store.default
OFFSET_LOAD = torch.ops.trainium.offset_load.default
# DCE never drops a DMA: each writes its destination in place.
for _dma in (GATHER_LOAD, SCATTER_STORE, OFFSET_LOAD):
    has_side_effect(_dma)


def _sdpa_kmajor_layout(node):
    """How ``sdpa_kmajor`` ``node`` stores its operands: its query and key
    K-major, its output as ``transpose_output`` says."""
    return AttentionLayout(True, node.kwargs.get("transpose_output", False))


register_flash_attention(SDPA_KMAJOR, _sdpa_kmajor_layout)
register_norm(RMS_NORM_KMAJOR)
register_compute_op(BLOCK_GEMM)

# A dense conv's weight stored contraction-major, ``[in, kH, kW, out]``: the
# ``layout`` of ``quantized_ops.conv2d`` Trainium's convs take
# (``layout.store_conv_weights``), the projection from ``[out, in, kH,
# kW]``.
CONTRACTION_MAJOR_CONV = "nchw_ihwo"
CONV_WEIGHT_DIMS = (1, 2, 3, 0)
register_conv_layout(CONTRACTION_MAJOR_CONV, CONV_WEIGHT_DIMS)
