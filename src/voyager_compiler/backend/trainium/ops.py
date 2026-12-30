"""Trainium's own ops, in the ``trainium`` op library, and their classes.

``layout.py`` writes the ops that TensorE runs, each with its operands in
the one order that it reads: what a matmul sums over lies on the partitions,
so it is the second to last dim.

- ``matmul(input [K, rows], weight [K, N])`` gives ``[rows, N]``, or ``[N,
  rows]`` with ``transpose_output``;
- ``conv2d`` reads maps ``[batch, channels, height, width]`` and a weight
  ``[in, height, width, out]``;
- ``sdpa`` reads its query and key ``[..., head_dim, tokens]``, its value and
  mask as aten's, and writes ``[..., tokens, head_dim]``, or ``[...,
  head_dim, tokens]`` with ``transpose_output``;
- ``rms_norm`` normalizes ``[..., hidden, tokens]`` over its hidden dim by a
  ``[hidden, 1]`` weight.

``out_dtype``, when given, is the dtype in which a sum in float32 is given.
All are registered with the shared passes as ops that compute
(``register_compute_op``, ``register_flash_attention``).

Some ops are single instructions of a loop nest (``dialect.rs``). Two of
them, which the flash attention runs, make two results: ``select_max``
copies scores out with their row max -- given a ``bound`` per row, the keys
whose index (``start`` plus the column) is past it take ``fill`` -- and
``exp_sum`` takes ``exp(scale·scores + bias)`` at ``dtype`` with its row
sum.

``block_gemm(input, weight, block_expert, block_rows, block_count)`` is a
grouped GEMM run as blocks of rows, each block one expert's (the rewrite of
``aten._grouped_mm``, ``decompositions.py``): it multiplies rows of
``input`` ``[S, K]`` by expert weights ``weight`` ``[E, K, N]``; block
``b`` of the first ``block_count`` takes expert ``block_expert[b]`` and the
rows ``block_rows[b]`` name, a position of ``S`` or more naming no row.
Row ``s`` of the ``[S, N]`` result is ``input[s] @ weight[e]`` for the
block that names it, zero when none does.

Two DMAs of the gather and ``block_gemm`` kernels move rows by positions
that an on-chip tile holds, each writing its destination in place, as
``voyager.async_load`` / ``async_store`` do:

- ``gather_load(src, dst, offsets, positions)``: row ``i`` of ``dst`` (its
  leading dims flattened, the dims of a row of ``src`` after them) is the
  block at ``offsets`` of row ``positions[i]`` of ``src``;
- ``scatter_store(src, dst, offsets, positions)``: the block at
  ``offsets`` of row ``positions[i]`` of ``dst`` is row ``i`` of ``src``.

A position outside the rows of the HBM tensor moves nothing, as the DMA's
``oob_mode.skip`` does.
"""

import torch

from voyager_compiler.codegen.node_info import (
    register_compute_op,
    register_flash_attention,
)
from voyager_compiler.ops.quantized import _row_statistics

# The library's handle must stay alive for its registrations to persist.
_LIBRARY = torch.library.Library("trainium", "DEF")
_LIBRARY.define(
    "matmul(Tensor input, Tensor weight, Tensor? bias=None, *, "
    "bool transpose_output=False, ScalarType? out_dtype=None) -> Tensor"
)
_LIBRARY.define(
    "conv2d(Tensor input, Tensor weight, Tensor? bias=None, "
    "SymInt[2] stride=[1, 1], SymInt[2] padding=[0, 0], *, "
    "ScalarType? out_dtype=None) -> Tensor"
)
_LIBRARY.define(
    "sdpa(Tensor query, Tensor key, Tensor value, "
    "Tensor? attn_mask=None, float dropout_p=0.0, bool is_causal=False, *, "
    "float? scale=None, bool enable_gqa=False, bool transpose_output=False) "
    "-> Tensor"
)
_LIBRARY.define(
    "sdpa_forward(Tensor query, Tensor key, Tensor value, "
    "Tensor? attn_mask=None, float dropout_p=0.0, bool is_causal=False, *, "
    "float? scale=None, bool enable_gqa=False, bool transpose_output=False) "
    "-> (Tensor, Tensor, Tensor)"
)
_LIBRARY.define(
    "rms_norm(Tensor input, Tensor? weight=None, float? eps=None) -> Tensor"
)
_LIBRARY.define(
    "select_max(Tensor scores, Tensor? bound=None, int start=0, "
    "float fill=0.0) -> (Tensor, Tensor)"
)
_LIBRARY.define(
    "exp_sum(Tensor scores, Tensor bias, float scale, ScalarType dtype) "
    "-> (Tensor, Tensor)"
)
_LIBRARY.define("scale_add(Tensor data, Tensor scale, Tensor other) -> Tensor")
_LIBRARY.define(
    "tensor_scalar(Tensor data, Tensor? operand0, Tensor? operand1, *, "
    "str op0, str op1, ScalarType dtype, float number0=0., "
    "float number1=0., bool reverse0=False, bool reverse1=False) -> Tensor"
)
_LIBRARY.define("diagonal(int size, float value, ScalarType dtype) -> Tensor")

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


def _in_float32(tensor):
    """``tensor`` in float32; a float64 one stays, as the check of rounding
    computes in it."""
    return tensor.to(torch.promote_types(tensor.dtype, torch.float32))


def _summed_in_float32(aten_op, out_dtype, operands, *args):
    """``aten_op`` on ``operands``, given in ``out_dtype`` if that is set."""
    if out_dtype is None:
        return aten_op(*operands, *args)
    operands = [x if x is None else _in_float32(x) for x in operands]
    return aten_op(*operands, *args).to(out_dtype)


@torch.library.impl(_LIBRARY, "matmul", "CompositeExplicitAutograd")
def _matmul(
    input, weight, bias=None, *, transpose_output=False, out_dtype=None
):
    aten = torch.ops.aten
    if weight.dim() == 2:
        operands = (input.mT, weight.mT, bias)
        out = _summed_in_float32(aten.linear, out_dtype, operands)
    else:
        out = _summed_in_float32(aten.matmul, out_dtype, (input.mT, weight))
        out = out if bias is None else out + bias
    return out.mT.contiguous() if transpose_output else out


@torch.library.impl(_LIBRARY, "conv2d", "CompositeExplicitAutograd")
def _conv2d(
    input, weight, bias=None, stride=(1, 1), padding=(0, 0), *, out_dtype=None
):
    operands = (input, weight.permute(3, 0, 1, 2), bias)
    conv = torch.ops.aten.conv2d
    return _summed_in_float32(conv, out_dtype, operands, stride, padding)


@torch.library.impl(_LIBRARY, "sdpa", "CompositeExplicitAutograd")
def _sdpa(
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


@torch.library.impl(_LIBRARY, "sdpa_forward", "CompositeExplicitAutograd")
def _sdpa_forward(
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
    """``sdpa`` of a training step: its result, and of each row the largest
    score and the sum of ``exp(score - largest)``, ``[..., rows, 1]`` in
    float32, in which the engines compute them and ``sdpa_backward`` reads
    them."""
    out = torch.ops.trainium.sdpa(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        transpose_output=transpose_output,
    )
    mask = attn_mask
    if mask is not None and mask.is_floating_point():
        mask = mask.float()
    _, row_max, row_sum = _row_statistics(
        query.mT.float(), key.mT.float(), mask, is_causal, scale, enable_gqa
    )
    return out, row_max, row_sum


@torch.library.register_fake("trainium::sdpa_forward")
def _(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **how):
    rows = (*query.shape[:-2], query.shape[-1])
    statistic = query.new_empty(*rows, 1, dtype=torch.float32)
    out = value.new_empty(*rows, value.shape[-1])
    if how.get("transpose_output"):
        out = value.new_empty(*query.shape[:-2], value.shape[-1], rows[-1])
    return out, statistic, statistic.clone()


@torch.library.impl(_LIBRARY, "rms_norm", "CompositeExplicitAutograd")
def _rms_norm(input, weight=None, eps=None):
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


@torch.library.impl(_LIBRARY, "scale_add", "CompositeExplicitAutograd")
def _scale_add(data, scale, other):
    return data * scale + other


@torch.library.impl(_LIBRARY, "tensor_scalar", "CompositeExplicitAutograd")
def _tensor_scalar(
    data,
    operand0,
    operand1,
    *,
    op0,
    op1,
    dtype,
    number0=0.0,
    number1=0.0,
    reverse0=False,
    reverse1=False,
):
    made = _in_float32(data)
    for op, operand, number, is_reversed in (
        (op0, operand0, number0, reverse0),
        (op1, operand1, number1, reverse1),
    ):
        beside = number if operand is None else _in_float32(operand)
        compute = getattr(torch, op)
        made = compute(beside, made) if is_reversed else compute(made, beside)
    return made.to(dtype)


@torch.library.impl(_LIBRARY, "diagonal", "BackendSelect")
def _diagonal(size, value, dtype):
    return torch.diag(torch.full((size,), value, dtype=dtype))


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


@torch.library.impl(_LIBRARY, "scatter_store", "CompositeExplicitAutograd")
def _scatter_store(src, dst, offsets, positions):
    block_shape = src.shape[src.dim() - (dst.dim() - 1) :]
    rows = src.reshape(-1, *block_shape)
    flat = positions.reshape(-1).long()
    window = tuple(slice(o, o + n) for o, n in zip(offsets, block_shape))
    for i, row in enumerate(flat.tolist()):
        if 0 <= row < dst.shape[0]:
            dst[(row,) + window] = rows[i].to(dst.dtype)


MATMUL = torch.ops.trainium.matmul.default
CONV2D = torch.ops.trainium.conv2d.default
TRN_SDPA = torch.ops.trainium.sdpa.default
TRN_SDPA_FORWARD = torch.ops.trainium.sdpa_forward.default
TRN_RMS_NORM = torch.ops.trainium.rms_norm.default
BLOCK_GEMM = torch.ops.trainium.block_gemm.default


register_flash_attention(TRN_SDPA)
register_flash_attention(TRN_SDPA_FORWARD)
for _op in (MATMUL, CONV2D, TRN_RMS_NORM, BLOCK_GEMM):
    register_compute_op(_op)

# The order of a conv's weight, ``[in, height, width, out]``, by the dims it
# has in PyTorch.
CONV_WEIGHT_DIMS = (1, 2, 3, 0)
