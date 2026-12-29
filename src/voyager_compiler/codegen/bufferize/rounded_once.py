"""The CPU kernels the ``--debug`` check runs in float64, rounded once.

The stock CPU kernels sum in an order set by a tensor's length and memory
layout, round a short ``rsqrt`` otherwise than a long one, and add a
linear's bias before or after rounding its result as its input's layout
decides.  So a softmax or an attention padded with entries that add exact
zeros, a conv computed NHWC, a GEMM over a transposed weight, a tiled RMS
norm, a group or layer norm over a channels-last operand or a linear over
a permuted one would differ from the reference by that alone, which a
discontinuous op after it (a top-k, a requantize) or a deep network
amplifies.  And a GEMM of the vector unit, a ``mul`` and a ``sum``, would
round each product and hold ``[rows, features, contraction]`` of them.  Each
kernel here computes its op's exact aten semantics -- result dtype and layout,
broadcasting, masking, errors -- in float64 and rounds the result once to the
stock kernel's result dtype.
"""

import string
from contextlib import contextmanager

import torch
from torch.utils._pytree import tree_map

aten = torch.ops.aten

# ``_convolution``'s trailing flags after ``convolution``'s own arguments:
# benchmark, deterministic, cudnn and tf32, all off.
_CONVOLUTION_FLAGS = (False, True, False, False)


def _widened(tensor):
    """``tensor`` in float64 when it is a floating-point tensor; else as it
    is."""
    if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
        return tensor.to(torch.float64)
    return tensor


def _rsqrt(x):
    """``aten::rsqrt``: a floating-point operand keeps its dtype, an integer
    or bool one gives the default dtype, as the stock kernel promotes it.

    Raises:
        NotImplementedError: ``x`` is complex.
    """
    if x.is_complex():
        raise NotImplementedError("the check computes no complex rsqrt")
    dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
    return torch.sqrt(x.to(torch.float64)).reciprocal().to(dtype)


def _softmax(x, dim, half_to_float):
    """``aten::_softmax`` in ``x``'s dtype; a row with no finite maximum is
    NaN, as the stock kernel's.

    Raises:
        RuntimeError: ``half_to_float``, which the stock CPU kernel refuses.
    """
    if half_to_float:
        raise RuntimeError(
            "softmax with half to float conversion is not supported on CPU"
        )
    wide = x.to(torch.float64)
    if wide.numel() == 0:
        return wide.to(x.dtype)
    wide = (wide - wide.amax(dim, keepdim=True)).exp()
    return (wide / wide.sum(dim, keepdim=True)).to(x.dtype)


def _convolution(input, weight, bias, *convolution_args):
    """``aten::convolution``, every argument (stride, padding, dilation,
    transposed, output padding, groups) passed to ``_convolution``, whose
    stock kernel computes the widened operands."""
    widened = [_widened(t) for t in (input, weight, bias)]
    result = torch.ops.aten._convolution(
        *widened, *convolution_args, *_CONVOLUTION_FLAGS
    )
    return result.to(input.dtype)


def _normalized(x, dims, eps):
    """``x`` in float64 less its mean over ``dims``, times the reciprocal
    of their standard deviation (the biased variance plus ``eps``): the
    result, the mean and the reciprocal, each in float64."""
    mean = x.mean(dims, keepdim=True)
    centered = x - mean
    variance = (centered * centered).mean(dims, keepdim=True)
    reciprocal = torch.sqrt(variance + eps).reciprocal()
    return centered * reciprocal, mean, reciprocal


def _memory_format(x):
    """The layout the stock group norm keeps ``x`` in: channels-last when
    ``x`` is laid out so and not also contiguous, else contiguous."""
    for layout, rank in (
        (torch.channels_last, 4),
        (torch.channels_last_3d, 5),
    ):
        if (
            x.dim() == rank
            and not x.is_contiguous()
            and x.is_contiguous(memory_format=layout)
        ):
            return layout
    return torch.contiguous_format


def _native_group_norm(input, weight, bias, n, channels, size, groups, eps):
    """``aten::native_group_norm``: the result, laid out as ``input``
    (contiguous or channels-last, else an error, as the stock kernel
    takes it), and each group's mean and reciprocal standard deviation
    ``[n, groups]``, all in ``input``'s dtype."""
    layout = _memory_format(input)
    if not input.is_contiguous(memory_format=layout):
        raise RuntimeError(
            "Expected X.is_contiguous(memory_format) to be true, but got "
            "false."
        )
    wide = input.to(torch.float64).reshape(n, groups, -1)
    normalized, mean, reciprocal = _normalized(wide, -1, eps)
    result = normalized.reshape(input.shape)
    per_channel = [1, channels] + [1] * (input.dim() - 2)
    if weight is not None:
        result = result * weight.to(torch.float64).reshape(per_channel)
    if bias is not None:
        result = result + bias.to(torch.float64).reshape(per_channel)
    dtype = input.dtype
    return (
        result.to(dtype).contiguous(memory_format=layout),
        mean.reshape(n, groups).to(dtype),
        reciprocal.reshape(n, groups).to(dtype),
    )


def _native_layer_norm(input, normalized_shape, weight, bias, eps):
    """``aten::native_layer_norm``: the result, contiguous, and the mean
    and reciprocal standard deviation over the last
    ``len(normalized_shape)`` dims, kept as size-1 dims, all in
    ``input``'s dtype."""
    dims = tuple(range(input.dim() - len(normalized_shape), input.dim()))
    normalized, mean, reciprocal = _normalized(
        input.to(torch.float64), dims, eps
    )
    if weight is not None:
        normalized = normalized * weight.to(torch.float64)
    if bias is not None:
        normalized = normalized + bias.to(torch.float64)
    dtype = input.dtype
    return (
        normalized.to(dtype).contiguous(),
        mean.to(dtype),
        reciprocal.to(dtype),
    )


def _gemm(out_overload):
    """A GEMM's kernel computing through ``out_overload``, the
    GEMM's ``.out`` form, which keeps its stock kernel: integer operands
    as they are, floating-point ones widened; operands of different dtypes
    raise as the stock kernel does."""

    def kernel(*args, **kwargs):
        dtypes = {a.dtype for a in args if isinstance(a, torch.Tensor)}
        if len(dtypes) > 1:
            raise RuntimeError(
                f"{out_overload.name()}: expected operands of one dtype, "
                f"got {sorted(map(str, dtypes))}"
            )
        widened = [_widened(a) for a in args]
        result = torch.empty(0, dtype=widened[0].dtype)
        out_overload(*widened, **kwargs, out=result)
        return result.to(args[0].dtype)

    return kernel


def summed_gemm(x, y, keepdim=False, dtype=None):
    """``(x * y).sum(-1, keepdim)``, rounded once and with no product stored:
    a dim that only one factor has is one of its rows or features."""
    rank = max(x.dim(), y.dim())
    whole = torch.broadcast_shapes(x.shape, y.shape)
    terms, factors = [], []
    for factor in (x, y):
        sizes = (1,) * (rank - factor.dim()) + tuple(factor.shape)
        dims = [dim for dim in range(rank) if sizes[dim] > 1]
        terms.append("".join(string.ascii_letters[dim] for dim in dims))
        factors.append(
            factor.reshape([sizes[dim] for dim in dims]).to(torch.float64)
        )
    given = sorted(set("".join(terms)) - {string.ascii_letters[rank - 1]})
    result = torch.einsum(f"{terms[0]},{terms[1]}->{''.join(given)}", *factors)
    shape = whole[:-1] + ((1,) if keepdim else ())
    return result.reshape(shape).to(dtype or torch.result_type(x, y))


def _multiply(x, y):
    """``x * y`` by the stock kernel."""
    result = torch.empty(0, dtype=torch.result_type(x, y))
    return aten.mul.out(x, y, out=result)


class UnsummedGemm(torch.Tensor):
    """``x * y`` where one factor is repeated along rows of the other, as its
    factors: a sum over the last dim gives ``summed_gemm``, and any other op
    reads the product."""

    @staticmethod
    def __new__(cls, x, y):
        shape = torch.broadcast_shapes(x.shape, y.shape)
        dtype = torch.result_type(x, y)
        return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype)

    def __init__(self, x, y):
        self.factors = (x, y)

    def whole(self):
        return _multiply(*self.factors)

    @classmethod
    def __torch_dispatch__(cls, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if op is aten.sum.dim_IntList and tuple(args[1] or ()) in (
            (-1,),
            (args[0].dim() - 1,),
        ):
            keepdim = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
            dtype = kwargs.get("dtype")
            return summed_gemm(*args[0].factors, keepdim, dtype)

        def read(value):
            return value.whole() if isinstance(value, cls) else value

        return op(*tree_map(read, args), **tree_map(read, kwargs))


def _mul(x, y):
    """``aten::mul``; a floating-point product with rows of one factor repeated
    is left to what reads it (``UnsummedGemm``).  ``y`` can be a number."""
    factors = (x, y)
    if (
        all(isinstance(factor, torch.Tensor) for factor in factors)
        and all(factor.is_floating_point() for factor in factors)
        and min(x.dim(), y.dim()) > 0
        and x.shape[-1] == y.shape[-1] > 1
        and x.shape != y.shape
    ):
        return UnsummedGemm(x, y)
    return _multiply(x, y)


def _linear(input, weight, bias=None):
    """``aten::linear``: ``input @ weight.T + bias``, the bias added before
    the one rounding.  The stock composite rounds the GEMM before adding
    the bias for an ``input`` that is not contiguous, and after for one
    that is.  Operands of different dtypes raise as the stock kernel
    does."""
    operands = [t for t in (input, weight, bias) if t is not None]
    dtypes = {t.dtype for t in operands}
    if len(dtypes) > 1:
        raise RuntimeError(
            f"linear: expected operands of one dtype, "
            f"got {sorted(map(str, dtypes))}"
        )
    result = _widened(input) @ _widened(weight).t()
    if bias is not None:
        result = result + _widened(bias)
    return result.to(input.dtype)


def _attention(
    query,
    key,
    value,
    dropout_p=0.0,
    is_causal=False,
    *,
    attn_mask=None,
    scale=None,
):
    """``aten::_scaled_dot_product_flash_attention_for_cpu``: the output, in
    the query's dtype, and each row's log-sum-exp in float32.

    As the stock kernel: a key head serves each of its group of query heads
    (grouped-query attention); a causal attention lets query row ``i`` see
    keys ``0 .. i`` (the mask aligned to the top left); an additive mask is
    in the query's dtype or float32; a row whose every score is masked
    gives an output and a log-sum-exp of zeros.

    Raises:
        RuntimeError: ``dropout_p`` is not zero, or the mask's dtype is
            neither the query's nor float32, both of which the stock kernel
            refuses too.
    """
    if dropout_p:
        raise RuntimeError(
            "scaled_dot_product_attention_flash_attention: Currently do not "
            "support dropout > 0"
        )
    if attn_mask is not None and attn_mask.dtype not in (
        query.dtype,
        torch.float32,
    ):
        raise RuntimeError(
            "scaled_dot_product_attention_flash_attention: Attention mask is "
            "the same data type as query"
        )
    q, k, v = (t.to(torch.float64) for t in (query, key, value))
    group = q.shape[-3] // k.shape[-3]
    k, v = (t.repeat_interleave(group, dim=-3) for t in (k, v))
    if scale is None:
        scale = q.shape[-1] ** -0.5
    scores = q @ k.transpose(-2, -1) * scale
    queries, keys = scores.shape[-2:]
    if is_causal:
        seen = torch.ones(queries, keys, dtype=torch.bool).tril()
        scores = scores.masked_fill(~seen, float("-inf"))
    if attn_mask is not None:
        scores = scores + attn_mask.to(torch.float64)
    masked = scores.isneginf().all(-1, keepdim=True)
    scores = scores.masked_fill(masked, 0.0)
    weights = torch.softmax(scores, -1).masked_fill(masked, 0.0)
    log_sum_exp = torch.logsumexp(scores, -1).masked_fill(masked[..., 0], 0.0)
    output, log_sum_exp = (weights @ v).to(query.dtype), log_sum_exp.float()
    # The stock kernel lays both out [batch, queries, heads], which a ``view``
    # behind it was traced for.
    return tuple(
        result.transpose(1, 2).contiguous().transpose(1, 2)
        for result in (output, log_sum_exp)
    )


def _topk(source, k, dim=-1, largest=True, sorted=True):
    """``topk`` with equal scores in the order of their positions, which
    PyTorch leaves open: else two right programs differ in what they pick."""
    ranked = torch.sort(source, dim=dim, stable=True, descending=largest)
    return tuple(ranks.narrow(dim, 0, k).contiguous() for ranks in ranked)


# The CPU kernels the check replaces, by aten op name.
ROUNDED_ONCE = {
    "rsqrt": _rsqrt,
    "_softmax": _softmax,
    "convolution": _convolution,
    "linear": _linear,
    "mul.Tensor": _mul,
    "native_group_norm": _native_group_norm,
    "native_layer_norm": _native_layer_norm,
    "topk": _topk,
    "_scaled_dot_product_flash_attention_for_cpu": _attention,
    **{
        name: _gemm(getattr(torch.ops.aten, name).out)
        for name in ("mm", "addmm", "bmm", "baddbmm")
    },
}


@contextmanager
def rounded_once_kernels():
    """Run the enclosed code with the CPU kernels of ``ROUNDED_ONCE``
    replaced by their float64 forms, rounded once, then restore the stock
    kernels.  The check's runs (the reference, the transformed and compiled
    programs, the grouped graph and each kernel's nest) run under this;
    nothing the compiler folds, records or dumps does."""
    library = torch.library.Library("aten", "IMPL")
    for name, kernel in ROUNDED_ONCE.items():
        library.impl(name, kernel, "CPU")
    try:
        yield
    finally:
        library._destroy()
