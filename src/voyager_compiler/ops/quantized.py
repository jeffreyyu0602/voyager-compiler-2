import logging
import math
from typing import List, Optional, Tuple, Union

import torch
import torch._dynamo.repro.after_aot as after_aot
import torch.nn.functional as F
from torch.library import Library, impl
from torch.nn.modules.utils import _pair

from voyager_compiler.ops.mx_utils import _reshape_to_blocks, _shared_exponents

logger = logging.getLogger(__name__)


_cuda_system_info = after_aot._cuda_system_info_comment


def _cuda_system_info_or_note():
    """Return torch's CUDA-info comment, or a note when nvcc cannot run.

    Every GPU compile writes this comment into its repro script by running
    ``nvcc --version``.  torch catches only a missing nvcc; any other
    ``OSError``, such as a PATH directory the user cannot open, gets the
    same note instead of failing the compile.
    """
    try:
        return _cuda_system_info()
    except OSError:
        return "# nvcc not runnable\n"


after_aot._cuda_system_info_comment = _cuda_system_info_or_note


# Inductor options under which a compiled kernel keeps eager's bfloat16
# roundings and rounds every division correctly.
EAGER_NUMERICS = {
    "eager_numerics.division_rounding": True,
    "emulate_precision_casts": True,
}


def compile_like_eager(fn, dynamic):
    """Return ``fn`` compiled with ``torch.compile`` to match eager.

    The compile keeps eager's bfloat16 roundings and rounds every division
    correctly, so it matches eager except where an intermediate is
    denormal, which the GPU kernel flushes to zero.

    Args:
        fn: Function to compile.
        dynamic: ``torch.compile``'s ``dynamic``.  False compiles a static
            kernel per shape, the fastest when shapes repeat; None
            recompiles an axis that changes size once as dynamic, for
            shapes that vary, such as a prompt's length.
    """
    return torch.compile(
        fn,
        dynamic=dynamic,
        recompile_limit=64,
        options=EAGER_NUMERICS,
    )


def compiled_on_gpu(dynamic):
    """Decorate a function to run compiled on a GPU and as written on a CPU.

    For a function called directly.  An op registers its compiled kernel
    for the CUDA dispatch key instead, which fake and meta tensors never
    reach.  Inside an outer ``torch.compile`` the function runs as written,
    for the outer compile to trace.

    Args:
        dynamic: ``torch.compile``'s ``dynamic``, as ``compile_like_eager``
            takes it.

    Returns:
        A decorator.  The function it returns takes the decorated one's
        positional arguments, the first a tensor on the device to run on.
    """

    def decorate(fn):
        compiled = compile_like_eager(fn, dynamic)

        def run(input, *args):
            if input.is_cuda and not torch.compiler.is_compiling():
                return compiled(input, *args)
            return fn(input, *args)

        return run

    return decorate


# The ops see prompts of every length.
_OPS_DYNAMIC = None


quantized_ops_lib = Library("quantized_ops", "DEF")


def compiled_cuda_kernel(fn):
    """Register ``fn`` compiled (``compile_like_eager``) as the CUDA kernel of
    the op it is named after, and return ``fn`` unchanged for the op's other
    kernels.  On a GPU the op then runs as a few fused kernels instead of a
    pass over the tensor per aten op; fake and meta tensors never reach the
    CUDA key and keep the plain function."""
    quantized_ops_lib.impl(
        fn.__name__, compile_like_eager(fn, _OPS_DYNAMIC), "CUDA"
    )
    return fn


# Registers ``conv2d``, ``linear`` and ``matmul`` into the namespace just
# created, before any importer references them.
import voyager_compiler.ops.blocks  # noqa: E402, F401
import voyager_compiler.ops.layout  # noqa: E402, F401


def repeat_per_block(scale, input, block_size):
    """``scale`` repeated over its blocks, in ``input``'s shape and layout.

    ``scale`` holds one value per block of ``block_size`` elements along each
    axis where its size differs from ``input``'s, a partial block counting as
    one; it may have fewer leading axes.
    """
    while scale.ndim < input.ndim:
        scale = scale.unsqueeze(0)
    for dim, size in enumerate(input.shape):
        if scale.shape[dim] != size:
            scale = torch.repeat_interleave(scale, block_size, dim)

    # A partial block repeats past the input's end.
    if list(scale.shape) != list(input.shape):
        scale = scale[tuple(slice(size) for size in input.shape)]
    if input.is_contiguous():
        return scale
    # Copied into the input's layout; an input that is not densely packed,
    # as a broadcast one, has none.
    return torch.empty_like(input, dtype=scale.dtype).copy_(scale)


quantized_ops_lib.define("vmap(Tensor self, Tensor other) -> Tensor")


@impl(quantized_ops_lib, "vmap", "CompositeExplicitAutograd")
def vmap(
    input: torch.Tensor, qmap: torch.Tensor, chunk_size=1024 * 1024
) -> torch.Tensor:
    input_dtype = input.dtype
    if input_dtype == torch.float16:
        raise NotImplementedError(
            "vmap: the table holds one row per bfloat16 bit pattern, and a "
            "float16 input has no table of its own"
        )

    if input.dtype != torch.bfloat16:
        input = input.to(torch.bfloat16)

    indices = input.view(torch.int16)

    # Chunking bounds the int32 index tensor eager materializes; a compiled
    # kernel computes each index as it gathers, so it needs no chunks.
    if torch.compiler.is_dynamo_compiling():
        output = qmap[indices.to(torch.int32) & 0xFFFF].to(input.dtype)
        # In the input's layout, as the loop below writes it.
        return torch.empty_like(input, dtype=input_dtype).copy_(output)

    # Walked in memory order, the output keeps the input's layout; an input
    # that is not densely packed, as a broadcast one, has none.
    order = sorted(range(input.ndim), key=input.stride, reverse=True)
    if input.permute(order).is_contiguous():
        output = torch.empty_like(input)
    else:
        order = list(range(input.ndim))
        output = torch.empty_like(input, memory_format=torch.contiguous_format)
    indices_flat = indices.permute(order).reshape(-1)
    output_flat = output.permute(order).view(-1)

    for start in range(0, indices_flat.numel(), chunk_size):
        end = min(start + chunk_size, indices_flat.numel())
        indices_chunk = indices_flat[start:end].to(torch.int32) & 0xFFFF
        output_flat[start:end] = qmap[indices_chunk]

    return output.to(input_dtype)


#: Entries in a bfloat16-indexed lookup table, one per bit pattern.  A
#: quantization map that size is such a table; a smaller one is the
#: codebook itself, and is searched rather than indexed.
QMAP_SIZE = 2**16


def _region_view(input: torch.Tensor, codebook: torch.Tensor):
    """Reshape a tensor so its region grid leads, ready to gather.

    Args:
        input: Tensor the grid tiles, one codebook axis per input axis.
        codebook: ``[*counts, k]``; ``counts[i]`` regions along axis ``i``,
            1 leaving that axis whole.

    Returns:
        ``(moved, inverse)`` -- the tensor split into regions with the
        region axes moved to the front, and the permutation putting them
        back.

    Raises:
        ValueError: The grid's rank or its extents do not fit the tensor.
    """
    counts = tuple(codebook.shape[:-1])
    if len(counts) != input.dim():
        raise ValueError(
            f"a {list(counts)} region codebook tiles {len(counts)} axes, "
            f"but the tensor reaching it has {input.dim()}"
        )
    if any(extent % count for extent, count in zip(input.shape, counts)):
        raise ValueError(
            f"a {list(counts)} region codebook does not divide the "
            f"{list(input.shape)} tensor reaching it"
        )
    split = []
    for extent, count in zip(input.shape, counts):
        split += [count, extent // count]
    # Region axes land on the even positions, their tiles on the odd ones.
    order = list(range(0, 2 * len(counts), 2))
    order += list(range(1, 2 * len(counts), 2))
    inverse = [0] * len(order)
    for position, axis in enumerate(order):
        inverse[axis] = position
    return input.reshape(split).permute(order), inverse


def encode(
    input: torch.Tensor,
    codebook: torch.Tensor,
    bounds: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Quantize each element against a codebook.

    The entries are ascending, so which one an element rounds to is the
    interval it falls in between their midpoints -- the same rule a
    lookup table bakes in, without materialising an entry per bfloat16
    bit pattern.  Searching those midpoints yields the entry's index, and
    reading the entry back is one more gather.

    Args:
        input: Tensor to quantize, already divided by its block scale.
        codebook: Entries in ascending order.  A 1-D codebook is one
            table for the whole tensor.  Otherwise it carries one axis per
            input axis plus the entries, ``[*counts, k]``: ``counts[i]``
            splits axis ``i`` into that many regions, each decoding
            through its own entries, and 1 leaves the axis whole.  One
            table per attention head is ``[1, heads, 1, 1, k]``.
        bounds: The midpoints between entries, passed when the caller
            wants the index each element falls to rather than the entry
            itself -- what a compiled graph stores, to be decoded where
            it is read.  None derives them and returns the entry.

    Returns:
        Tensor shaped like ``input``, holding either the entry each
        element rounded to or that entry's index.

    Raises:
        ValueError: The codebook's grid does not fit the tensor.
        NotImplementedError: ``input`` is float16.
    """
    if input.dtype == torch.float16:
        raise NotImplementedError(
            "encode: an element rounds to bfloat16 first, as a lookup table "
            "indexed by bfloat16 bit patterns does, and a float16 input has "
            "no such table"
        )
    edges = bounds
    if edges is None:
        edges = (codebook[..., :-1] + codebook[..., 1:]) / 2

    # Rounding to bfloat16 first is what the lookup table does by
    # construction, so the two agree on everything but the entries.
    if codebook.dim() == 1:
        index = torch.searchsorted(edges, input.bfloat16().float())
        picked = index if bounds is not None else codebook[index]
        return picked.to(input.dtype)

    # A region grid: an element's position picks its table, the way a
    # consumer's tiles pick one.  ``searchsorted`` reaches the tables only
    # when they lead, so the regions flatten to rows and the rest behind.
    moved, inverse = _region_view(input, codebook)
    regions = codebook.numel() // codebook.shape[-1]
    flat = moved.reshape(regions, -1).bfloat16().float()
    table = codebook.reshape(regions, -1)
    edge = edges.reshape(regions, -1)
    index = torch.searchsorted(edge.contiguous(), flat.contiguous())
    picked = index if bounds is not None else table.gather(1, index)
    picked = picked.view(moved.shape).permute(inverse)
    return picked.reshape(input.shape).to(input.dtype)


def decode(input: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Read each stored index back as the entry it names.

    Args:
        input: Tensor of indices, as ``encode`` emitted them.
        codebook: The entries.  A 1-D codebook is one table for the whole
            tensor; otherwise it carries one axis per input axis plus the
            entries, ``[*counts, k]``, and ``counts[i]`` regions split
            axis ``i``.

    Returns:
        Tensor shaped like ``input``, holding the entry each index names.

    Raises:
        ValueError: The codebook's grid does not fit the tensor.
    """
    index = input.to(torch.long)
    if codebook.dim() == 1:
        return codebook[index].to(input.dtype)

    moved, inverse = _region_view(index, codebook)
    regions = codebook.numel() // codebook.shape[-1]
    table = codebook.reshape(regions, -1)
    picked = table.gather(1, moved.reshape(regions, -1))
    picked = picked.view(moved.shape).permute(inverse)
    return picked.reshape(index.shape).to(input.dtype)


#: Philox4x32-10 (Salmon et al., 2011), the generator Transformer Engine's
#: stochastic rounding draws from: its round multipliers, the increments
#: that bump its key between rounds, and its round count.
PHILOX_MULTIPLIERS = (0xD2511F53, 0xCD9E8D57)
PHILOX_KEY_INCREMENTS = (0x9E3779B9, 0xBB67AE85)
PHILOX_ROUNDS = 10
_UINT32_MASK = 0xFFFFFFFF


def _mulhilo32(a: torch.Tensor, b: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The high and low 32 bits of ``a * b``.

    ``a`` holds uint32 values in int64 and ``b`` is a uint32.  The product
    is taken over 16-bit halves of ``b``, so no partial product overflows.
    """
    low_half = a * (b & 0xFFFF)
    high_half = a * (b >> 16)
    low = low_half + ((high_half & 0xFFFF) << 16)
    return (high_half >> 16) + (low >> 32), low & _UINT32_MASK


def _philox(counter: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """Philox4x32-10 of each counter under the key ``seed``.

    Args:
        counter: int64 counters, the low 64 bits of 128-bit counters whose
            high 64 bits are zero.
        seed: int64 scalar, the 64-bit key.

    Returns:
        int64 tensor ``[*counter.shape, 4]``: the four uint32 words each
        counter draws.
    """
    c0, c1 = counter & _UINT32_MASK, (counter >> 32) & _UINT32_MASK
    c2 = c3 = torch.zeros_like(counter)
    k0, k1 = seed & _UINT32_MASK, (seed >> 32) & _UINT32_MASK
    for _ in range(PHILOX_ROUNDS):
        hi0, lo0 = _mulhilo32(c0, PHILOX_MULTIPLIERS[0])
        hi1, lo1 = _mulhilo32(c2, PHILOX_MULTIPLIERS[1])
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0 = (k0 + PHILOX_KEY_INCREMENTS[0]) & _UINT32_MASK
        k1 = (k1 + PHILOX_KEY_INCREMENTS[1]) & _UINT32_MASK
    return torch.stack([c0, c1, c2, c3], -1)


def philox_bytes(seed: torch.Tensor, shape, device) -> torch.Tensor:
    """Eight random bits for each element of a ``shape`` tensor.

    Element ``i`` in flat order takes byte ``i % 4``, least significant
    first, of word ``i % 16 // 4`` of the Philox draw with counter
    ``i // 16``, so each 128-bit draw serves 16 elements.

    Args:
        seed: int64 scalar keying the draws.
        shape: Shape of the tensor the bits are for.
        device: Where the bits are drawn.

    Returns:
        int64 tensor of ``shape``, each value in [0, 255].
    """
    numel = math.prod(shape)
    words = _philox(torch.arange(-(-numel // 16), device=device), seed)
    shifts = torch.arange(0, 32, 8, device=device)
    return ((words[..., None] >> shifts) & 0xFF).flatten()[:numel].view(shape)


def qmap_levels(qmap: torch.Tensor) -> torch.Tensor:
    """The values a lookup table rounds to.

    Args:
        qmap: A value table of ``QMAP_SIZE`` entries.

    Returns:
        Its distinct finite entries in ascending order, as float32, with
        one zero, +0.
    """
    table = qmap.float()
    # ``torch.unique`` can keep -0 as the zero; adding 0 turns it into +0.
    return torch.unique(table[torch.isfinite(table)]) + 0.0


def _neighbors(value: torch.Tensor, levels: torch.Tensor):
    """The levels on either side of each element.

    Args:
        value: float32 tensor, already divided by its scale.
        levels: The levels, ascending, as float32.

    Returns:
        ``(value, low, high)``: each element saturated to the levels'
        range, the largest level below it and the smallest at or above
        it.  An element on a level is its own ``low`` and ``high``.
    """
    value = value.clamp(levels[0], levels[-1])
    upper = torch.searchsorted(levels, value).clamp(max=levels.numel() - 1)
    high = levels[upper]
    low = torch.where(high == value, high, levels[(upper - 1).clamp(min=0)])
    return value, low, high


def _stochastic_round(
    input: torch.Tensor, qmap: torch.Tensor, seed: torch.Tensor
) -> torch.Tensor:
    """Round each element to one of the two levels of ``qmap`` around it.

    Transformer Engine's rule: an element ``x`` between levels ``near``,
    the one nearer zero, and ``far`` rounds to ``far`` when its eight
    random bits ``r`` (``philox_bytes``) satisfy
    ``|x| + r / 256 * |far - near| >= |far|``, and to ``near`` otherwise,
    so the rounding is unbiased to 1/256 of the gap.  An element on a level
    keeps it; one past the outermost levels saturates.

    Args:
        input: Tensor to round, already divided by its scale.
        qmap: A value table of ``QMAP_SIZE`` entries, whose levels
            (``qmap_levels``) are taken on every call, or the levels
            themselves, ascending, as a 1-D codebook holds them.
        seed: int64 scalar keying the random bits.

    Returns:
        The rounded tensor, in ``input``'s dtype.
    """
    levels = qmap_levels(qmap) if qmap.numel() == QMAP_SIZE else qmap
    value, low, high = _neighbors(input.float(), levels.float())
    noise = philox_bytes(seed, input.shape, input.device) / 256
    near = torch.where(value < 0, high, low)
    far = torch.where(value < 0, low, high)
    rounds_away = value.abs() + noise * (high - low) >= far.abs()
    return torch.where(rounds_away, far, near).to(input.dtype)


quantized_ops_lib.define(
    "quantize(Tensor input, Tensor scale, Tensor? zero_point=None, "
    "SymInt[]? axes=None, int? block_size=None, Tensor? qmap=None, "
    "Tensor? output_code=None, Tensor? seed=None) -> Tensor"
)


@impl(quantized_ops_lib, "quantize", "CompositeExplicitAutograd")
@compiled_cuda_kernel
def quantize(
    input: torch.Tensor,
    scale: torch.Tensor,
    zero_point: Optional[torch.Tensor] = None,
    axes: Optional[Tuple[int]] = None,
    block_size: Optional[int] = None,
    qmap: torch.Tensor = None,
    output_code: Optional[torch.Tensor] = None,
    seed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Quantization for the Tensor using scales and zero points to map
    from floating point to quantized values

    Args:
        input (torch.Tensor): original float32 or bfloat16 Tensor
        scale (torch.Tensor): scale factors for quantization
        zero_point (torch.Tensor): zero point for quantization, default is None
        axes (Tuple[int]): axes for group-wise quantization, default is None
        block_size (int): block size for group-wise quantization,
            default is None
        qmap (torch.Tensor): quantization map for mapping from float to
            quantized values. A map of ``QMAP_SIZE`` entries is a lookup
            table indexed by the bfloat16 bit pattern; a smaller one is a
            codebook, searched for the nearest entry. A 2-D codebook
            carries one row per attention head (or head group), a 3-D one
            a row per group of channels along the last axis. None only
            scales, keeping the input's dtype.
        output_code (torch.Tensor): codebook for quantizing the output
        seed (torch.Tensor): int64 scalar keying stochastic rounding
            (``_stochastic_round``) against a ``qmap`` of values -- a table
            or its levels -- or None to round to the nearest value

    Returns:
        Tensor with requested dtype (e.g. int8), note the quantization
        parameters are not stored in the Tensor, we are storing them in
        function arguments instead
    """
    if block_size is not None:
        scale = repeat_per_block(scale, input, block_size)
        if zero_point is not None:
            zero_point = repeat_per_block(zero_point, input, block_size)

    if zero_point is None:
        input = input / scale
    else:
        input = input / scale + zero_point

    if qmap is None:
        return input
    if seed is not None:
        return _stochastic_round(input, qmap, seed)

    # Both a value table and the index table ``convert_pt2e`` swaps in have
    # one entry per bit pattern, so size is what tells a table from a
    # codebook -- their dtypes differ.
    if qmap.numel() == QMAP_SIZE and qmap.dim() == 1:
        return vmap(input, qmap)
    return encode(input, qmap, output_code)


quantized_ops_lib.define(
    "dequantize(Tensor input, Tensor scale, Tensor? zero_point=None, "
    "SymInt[]? axes=None, int? block_size=None, Tensor? input_qmap=None, "
    "Tensor? output_qmap=None) -> Tensor"
)


@impl(quantized_ops_lib, "dequantize", "CompositeExplicitAutograd")
@compiled_cuda_kernel
def dequantize(
    input: torch.Tensor,
    scale: torch.Tensor,
    zero_point: Optional[torch.Tensor] = None,
    axes: Optional[Tuple[int]] = None,
    block_size: Optional[int] = None,
    input_qmap: Optional[torch.Tensor] = None,
    output_qmap: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dequantization for the Tensor using the same quantization parameters
    to map from floating point to quantized values

    Args:
        input (torch.Tensor): original float32 or bfloat16 Tensor
        scale (torch.Tensor): scale factors for dequantization
        zero_point (torch.Tensor): zero point for quantization, default is None
        axes (Tuple[int]): axes for group-wise quantization, default is None
        block_size (int): block size for group-wise quantization,
            default is None
        input_qmap (torch.Tensor): quantization map used to quantize the input
        output_qmap (torch.Tensor): quantization map used to quantize the output

    Returns:
        Tensor with floating point types, note the quantization parameters
        are not stored in the Tensor, we are storing them in function
        arguments instead
    """

    if input_qmap is not None:
        input = vmap(input, input_qmap)

    if block_size is not None:
        scale = repeat_per_block(scale, input, block_size)
        if zero_point is not None:
            zero_point = repeat_per_block(zero_point, input, block_size)

    if zero_point is None:
        dequantized = input * scale
    else:
        dequantized = (input - zero_point) * scale

    if output_qmap is not None:
        dequantized = vmap(dequantized, output_qmap)

    return dequantized


def _dequantize_mx(input, scale, code, block_size):
    """``input``'s codes read back through ``code`` and scaled by their
    block ``scale``; either may be absent."""
    # With neither, the compile would trace no ops, and a compile that
    # traces none stops compiling the function for every later call.
    if code is None and scale is None:
        return input
    return _decode_and_scale(input, scale, code, block_size)


@compiled_on_gpu(_OPS_DYNAMIC)
def _decode_and_scale(input, scale, code, block_size):
    """``_dequantize_mx`` given a code, a scale or both."""
    if code is not None:
        input = decode(input, code)
    if scale is not None:
        input = input * repeat_per_block(scale, input, block_size)
    return input


# ``quantized_ops.conv2d`` on the decoded operands.
quantized_ops_lib.define(
    "conv2d_mx(Tensor input, Tensor weight, Tensor? bias=None, "
    "SymInt[2] stride=1, SymInt[2] padding=0, SymInt[2] dilation=1, "
    "SymInt groups=1, *, Tensor? input_scale=None, Tensor? weight_scale=None, "
    "int? block_size=None, Tensor? input_code=None, "
    "Tensor? weight_code=None, ScalarType? out_dtype=None) -> Tensor"
)


@impl(quantized_ops_lib, "conv2d_mx", "CompositeExplicitAutograd")
def conv2d_mx(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor = None,
    stride: Union[int, Tuple[int]] = 1,
    padding: Union[int, Tuple[int]] = 0,
    dilation: Union[int, Tuple[int]] = 1,
    groups: int = 1,
    *,
    input_scale: Optional[torch.Tensor] = None,
    weight_scale: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    input_code: Optional[torch.Tensor] = None,
    weight_code: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    input = _dequantize_mx(input, input_scale, input_code, block_size)
    weight = _dequantize_mx(weight, weight_scale, weight_code, block_size)

    # The dispatcher fills omitted / default-valued args from this Python
    # signature's scalar defaults; the strict op calls below need pairs.
    stride, padding, dilation = _pair(stride), _pair(padding), _pair(dilation)

    return torch.ops.quantized_ops.conv2d(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        out_dtype=out_dtype,
    )


# ``alpha`` scales a GEMM's product, as in ``alpha * (A @ B) + bias``: the
# operands' global scales, which factor out of the contraction.  ``out_dtype``
# is the dtype the product is returned in, as for ``quantized_ops.linear``.
quantized_ops_lib.define(
    "linear_mx(Tensor input, Tensor weight, Tensor? bias=None, *, "
    "Tensor? input_scale=None, Tensor? weight_scale=None, "
    "int? block_size=None, Tensor? input_code=None, Tensor? weight_code=None, "
    "Tensor? alpha=None, Tensor? A_data=None, Tensor? A_indices=None, "
    "Tensor? A_indptr=None, ScalarType? out_dtype=None) -> Tensor"
)


@impl(quantized_ops_lib, "linear_mx", "CompositeExplicitAutograd")
def linear_mx(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor = None,
    *,
    input_scale: Optional[torch.Tensor] = None,
    weight_scale: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    input_code: Optional[torch.Tensor] = None,
    weight_code: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    A_data: Optional[torch.Tensor] = None,
    A_indices: Optional[torch.Tensor] = None,
    A_indptr: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    decoded_input = _dequantize_mx(input, input_scale, input_code, block_size)
    decoded_weight = _dequantize_mx(
        weight, weight_scale, weight_code, block_size
    )

    # As the hardware's GEMM does, the product, its ``alpha`` scale, the bias
    # and the outlier product are summed in float32 (or the output dtype, if
    # wider) and rounded to ``out_dtype`` (or the input's dtype) once, after
    # them all.  ``alpha`` scales the product alone, so the bias is added
    # after it.
    dtype = decoded_input.dtype if out_dtype is None else out_dtype
    accumulate = torch.promote_types(dtype, torch.float32)

    out = torch.ops.quantized_ops.linear(
        decoded_input,
        decoded_weight,
        bias if alpha is None else None,
        out_dtype=accumulate,
    )

    if alpha is not None:
        out = out * alpha
        if bias is not None:
            out = out + bias

    if A_data is not None:
        out = out + _sparse_product(
            A_data, A_indices, A_indptr, decoded_weight.mT, accumulate
        )

    return out.to(dtype)


@torch.library.register_fake("quantized_ops::linear_mx")
def _(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor = None,
    **kwargs,
):
    # As the op, in its input's dtype unless given one, whatever float
    # stores its weight's codes.
    return torch.ops.quantized_ops.linear(
        input,
        weight,
        bias,
        out_dtype=kwargs.get("out_dtype") or input.dtype,
    )


quantized_ops_lib.define(
    "matmul_mx(Tensor self, Tensor other, *, Tensor? input_scale=None, "
    "Tensor? weight_scale=None, int? block_size=None, Tensor? input_code=None, "
    "Tensor? weight_code=None, Tensor? alpha=None, Tensor? A_data=None, "
    "Tensor? A_indices=None, Tensor? A_indptr=None, "
    "ScalarType? out_dtype=None) -> Tensor"
)


@impl(quantized_ops_lib, "matmul_mx", "CompositeExplicitAutograd")
def matmul_mx(
    self: torch.Tensor,
    other: torch.Tensor,
    *,
    input_scale: Optional[torch.Tensor] = None,
    weight_scale: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    input_code: Optional[torch.Tensor] = None,
    weight_code: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    A_data: Optional[torch.Tensor] = None,
    A_indices: Optional[torch.Tensor] = None,
    A_indptr: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    decoded_self = _dequantize_mx(self, input_scale, input_code, block_size)
    decoded_other = _dequantize_mx(other, weight_scale, weight_code, block_size)

    # As in ``linear_mx``: the product, its ``alpha`` scale and the outlier
    # product are summed in float32 (or the output dtype, if wider) and
    # rounded to ``out_dtype`` (or the input's dtype) once.
    dtype = decoded_self.dtype if out_dtype is None else out_dtype
    accumulate = torch.promote_types(dtype, torch.float32)

    out = torch.ops.quantized_ops.matmul(
        decoded_self,
        decoded_other,
        out_dtype=accumulate,
    )

    if alpha is not None:
        out = out * alpha

    if A_data is not None:
        out = out + _sparse_product(
            A_data, A_indices, A_indptr, decoded_other, accumulate
        )

    return out.to(dtype)


@torch.library.register_fake("quantized_ops::matmul_mx")
def _(
    self: torch.Tensor,
    other: torch.Tensor,
    **kwargs,
):
    # As the op, in its input's dtype unless given one, whatever float
    # stores the other operand's codes.
    return torch.ops.quantized_ops.matmul(
        self,
        other,
        out_dtype=kwargs.get("out_dtype") or self.dtype,
    )


quantized_ops_lib.define(
    "grouped_mm_mx(Tensor input, Tensor weight, Tensor offs, *, "
    "Tensor? input_scale=None, Tensor? weight_scale=None, "
    "int? block_size=None, Tensor? input_code=None, Tensor? weight_code=None, "
    "Tensor? alpha=None, ScalarType? out_dtype=None) -> Tensor"
)


@impl(quantized_ops_lib, "grouped_mm_mx", "CompositeExplicitAutograd")
def grouped_mm_mx(
    input: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
    *,
    input_scale: Optional[torch.Tensor] = None,
    weight_scale: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    input_code: Optional[torch.Tensor] = None,
    weight_code: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    decoded_input = _dequantize_mx(input, input_scale, input_code, block_size)
    decoded_weight = _dequantize_mx(
        weight, weight_scale, weight_code, block_size
    )
    # Summed, scaled and rounded as in ``linear_mx``.
    dtype = decoded_input.dtype if out_dtype is None else out_dtype
    out = torch.ops.quantized_ops.grouped_mm(
        decoded_input,
        decoded_weight,
        offs,
        out_dtype=torch.promote_types(dtype, torch.float32),
    )
    if alpha is not None:
        out = out * alpha
    return out.to(dtype)


@torch.library.register_fake("quantized_ops::grouped_mm_mx")
def _(input: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, **kwargs):
    # As the op, in its input's dtype unless given one, whatever float
    # stores its weight's codes.
    return torch.ops.quantized_ops.grouped_mm(
        input,
        weight,
        offs,
        out_dtype=kwargs.get("out_dtype") or input.dtype,
    )


quantized_ops_lib.define(
    "sdpa_mx(Tensor query, Tensor key, Tensor value, Tensor? attn_mask=None, "
    "float dropout_p=0., bool is_causal=False, Tensor? query_residual=None, "
    "Tensor? key_residual=None, Tensor? value_residual=None, "
    "Tensor? residual_mask=None, *, float? scale=None, "
    "bool enable_gqa=False, Tensor? query_scale=None, Tensor? key_scale=None, "
    "Tensor? value_scale=None, int? block_size=None, Tensor? input_code=None, "
    "Tensor? weight_code=None, Tensor? probs_qmap=None, "
    "float? probs_quant_max=None, Tensor? probs_scale_qmap=None, "
    "Tensor? probs_code=None, bool force_scale_power_of_two=False) -> Tensor"
)


@impl(quantized_ops_lib, "sdpa_mx", "CompositeExplicitAutograd")
def sdpa_mx(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    query_residual: Optional[torch.Tensor] = None,
    key_residual: Optional[torch.Tensor] = None,
    value_residual: Optional[torch.Tensor] = None,
    residual_mask: Optional[torch.Tensor] = None,
    *,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
    query_scale: Optional[torch.Tensor] = None,
    key_scale: Optional[torch.Tensor] = None,
    value_scale: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    input_code: Optional[torch.Tensor] = None,
    weight_code: Optional[torch.Tensor] = None,
    probs_qmap: Optional[torch.Tensor] = None,
    probs_quant_max: Optional[float] = None,
    probs_scale_qmap: Optional[torch.Tensor] = None,
    probs_code: Optional[torch.Tensor] = None,
    force_scale_power_of_two: bool = False,
) -> torch.Tensor:
    """``scaled_dot_product_attention`` over microscaling operands.

    The query, key and value are codes with block scales along their
    contraction axes (``query_scale`` / ``key_scale`` / ``value_scale``) and
    codebooks (``input_code`` for the query, ``weight_code`` for the key and
    value).  The softmax's probabilities are quantized along the keys with
    the query's parameters (``probs_qmap`` / ``probs_quant_max`` /
    ``probs_scale_qmap`` / ``probs_code``, the arguments ``quantize_mx``
    takes) before the value matmul.  The attention kernel on chip quantizes
    them ahead of the division by their sum
    (``backend/voyager/planner/attention.md``).
    ``dropout_p`` is ignored; ``is_causal`` masks every key past a query's
    own position, as aten does, and excludes an explicit mask.

    A split KV cache (``split_kv_cache``) adds a residual: ``key_residual``
    / ``value_residual`` hold the chunk being filled in full precision and
    are attended after the main keys, ``query_residual`` (the unquantized
    query) against them under ``residual_mask``, in one softmax with the
    main keys.  Their probabilities are not quantized.  They are positional
    because the quantizer's observer insertion takes no tensor kwargs.

    Returns:
        The attention output, in the codebooks' dtype.
    """
    if is_causal and attn_mask is not None:
        raise ValueError("is_causal excludes an explicit attn_mask")
    query = _dequantize_mx(query, query_scale, input_code, block_size)
    key = _dequantize_mx(key, key_scale, weight_code, block_size)
    value = _dequantize_mx(value, value_scale, weight_code, block_size)
    residual = key_residual is not None
    if enable_gqa:
        group = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(group, dim=-3)
        value = value.repeat_interleave(group, dim=-3)
        if residual:
            key_residual = key_residual.repeat_interleave(group, dim=-3)
            value_residual = value_residual.repeat_interleave(group, dim=-3)
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])

    scores = torch.matmul(query, key.transpose(-1, -2)) * scale
    if is_causal:
        attn_mask = torch.ones(
            scores.shape[-2:], dtype=torch.bool, device=scores.device
        ).tril()
    scores = _masked(scores, attn_mask)
    keys = scores.shape[-1]
    if residual:
        residual_scores = query_residual @ key_residual.transpose(-1, -2)
        residual_scores = _masked(residual_scores * scale, residual_mask)
        scores = torch.cat([scores, residual_scores], dim=-1)
    # As PyTorch's attention: a row whose keys the mask hides all attends
    # nothing, and a wider mask leaves the probabilities in the query's dtype.
    probs = torch._safe_softmax(scores, dim=-1).to(query.dtype)
    probs, residual_probs = probs[..., :keys], probs[..., keys:]
    if probs_qmap is not None:
        probs_scale, probs = torch.ops.quantized_ops.quantize_mx(
            probs,
            probs_qmap,
            [-1],
            block_size,
            probs_quant_max,
            force_scale_power_of_two,
            probs_scale_qmap,
            probs_code,
        )
        probs = _dequantize_mx(probs, probs_scale, input_code, block_size)
    out = torch.matmul(probs, value)
    if residual:
        out = out + torch.matmul(residual_probs, value_residual)
    return out


def _masked(scores, mask):
    """``scores`` under ``mask``: a bool mask keeps where true, a float one
    adds; ``None`` masks nothing."""
    if mask is None:
        return scores
    if mask.dtype == torch.bool:
        return scores.masked_fill(~mask, float("-inf"))
    return scores + mask


@torch.library.register_fake("quantized_ops::sdpa_mx")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    query_residual: Optional[torch.Tensor] = None,
    key_residual: Optional[torch.Tensor] = None,
    value_residual: Optional[torch.Tensor] = None,
    residual_mask: Optional[torch.Tensor] = None,
    **kwargs,
):
    return query.new_empty(*query.shape[:-1], value.shape[-1])


def _row_statistics(query, key, attn_mask, is_causal, scale, enable_gqa):
    """The scores of an attention ahead of its softmax, with minus infinity
    where ``is_causal`` or a bool ``attn_mask`` hides a key, and of each row
    the maximum and the sum of ``exp(score - maximum)``, as the flash kernel
    keeps them.  A row whose keys are all hidden has the lowest finite number
    as its maximum and a sum of 0."""
    if is_causal and attn_mask is not None:
        raise ValueError("is_causal excludes an explicit attn_mask")
    if enable_gqa:
        key = key.repeat_interleave(query.shape[-3] // key.shape[-3], dim=-3)
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    scores = torch.matmul(query, key.transpose(-1, -2)) * scale
    if is_causal:
        attn_mask = torch.ones(
            scores.shape[-2:], dtype=torch.bool, device=scores.device
        ).tril()
    scores = _masked(scores, attn_mask).to(query.dtype)
    lowest = torch.finfo(scores.dtype).min
    row_max = scores.amax(-1, keepdim=True).clamp(min=lowest)
    row_sum = (scores - row_max).exp().sum(-1, keepdim=True)
    return scores, row_max, row_sum


# What an attention of codes takes beside its operands, as ``sdpa_mx`` does.
_MX_ATTENTION = (
    "Tensor? query_scale=None, Tensor? key_scale=None, "
    "Tensor? value_scale=None, int? block_size=None, Tensor? input_code=None, "
    "Tensor? weight_code=None, Tensor? probs_qmap=None, "
    "float? probs_quant_max=None, Tensor? probs_scale_qmap=None, "
    "Tensor? probs_code=None, bool force_scale_power_of_two=False"
)

quantized_ops_lib.define(
    "sdpa_forward(Tensor query, Tensor key, Tensor value, "
    "Tensor? attn_mask=None, float dropout_p=0., bool is_causal=False, *, "
    f"float? scale=None, bool enable_gqa=False, {_MX_ATTENTION}) "
    "-> (Tensor, Tensor, Tensor)"
)


@impl(quantized_ops_lib, "sdpa_forward", "CompositeExplicitAutograd")
def sdpa_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
    query_scale: Optional[torch.Tensor] = None,
    key_scale: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    input_code: Optional[torch.Tensor] = None,
    weight_code: Optional[torch.Tensor] = None,
    **of_value,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``scaled_dot_product_attention`` of a training step, or ``sdpa_mx``
    if its operands are codes with block scales: its result, and what
    ``sdpa_backward`` needs to compute the probabilities again without the
    scores of all keys at once.

    Returns:
        The attention output; each row's largest score, ``[..., rows, 1]``;
        each row's sum of ``exp(score - largest)``, ``[..., rows, 1]``.
    """
    if query_scale is None:
        output = torch.ops.aten.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    else:
        output = torch.ops.quantized_ops.sdpa_mx(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
            query_scale=query_scale,
            key_scale=key_scale,
            block_size=block_size,
            input_code=input_code,
            weight_code=weight_code,
            **of_value,
        )
    query = _dequantize_mx(query, query_scale, input_code, block_size)
    key = _dequantize_mx(key, key_scale, weight_code, block_size)
    _, row_max, row_sum = _row_statistics(
        query, key, attn_mask, is_causal, scale, enable_gqa
    )
    return output, row_max, row_sum


@torch.library.register_fake("quantized_ops::sdpa_forward")
def _(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **_):
    statistic = query.new_empty(*query.shape[:-1], 1)
    output = query.new_empty(*query.shape[:-1], value.shape[-1])
    return output, statistic, statistic.clone()


quantized_ops_lib.define(
    "sdpa_backward(Tensor query, Tensor key, Tensor value, Tensor? attn_mask, "
    "float dropout_p, bool is_causal, Tensor grad, Tensor output, "
    "Tensor? row_max=None, Tensor? row_sum=None, "
    "Tensor? query_by_rows=None, Tensor? key_by_keys=None, "
    "Tensor? value_by_features=None, Tensor? grad_by_features=None, "
    "Tensor? grad_by_rows=None, *, float? scale=None, "
    "bool enable_gqa=False, int? block_size=None, "
    "Tensor? query_scale=None, Tensor? key_scale=None, "
    "Tensor? query_by_rows_scale=None, Tensor? key_by_keys_scale=None, "
    "Tensor? value_by_features_scale=None, "
    "Tensor? grad_by_features_scale=None, Tensor? grad_by_rows_scale=None, "
    "Tensor? input_code=None, Tensor? grad_code=None, "
    "Tensor? probs_qmap=None, float? probs_quant_max=None, "
    "Tensor? probs_scale_qmap=None, Tensor? probs_code=None, "
    "Tensor? error_qmap=None, float? error_quant_max=None, "
    "Tensor? error_scale_qmap=None, Tensor? error_code=None, "
    "bool force_scale_power_of_two=False) -> (Tensor, Tensor, Tensor)"
)


@impl(quantized_ops_lib, "sdpa_backward", "CompositeExplicitAutograd")
def sdpa_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    grad: torch.Tensor,
    output: torch.Tensor,
    row_max: Optional[torch.Tensor] = None,
    row_sum: Optional[torch.Tensor] = None,
    query_by_rows: Optional[torch.Tensor] = None,
    key_by_keys: Optional[torch.Tensor] = None,
    value_by_features: Optional[torch.Tensor] = None,
    grad_by_features: Optional[torch.Tensor] = None,
    grad_by_rows: Optional[torch.Tensor] = None,
    *,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
    block_size: Optional[int] = None,
    query_scale: Optional[torch.Tensor] = None,
    key_scale: Optional[torch.Tensor] = None,
    query_by_rows_scale: Optional[torch.Tensor] = None,
    key_by_keys_scale: Optional[torch.Tensor] = None,
    value_by_features_scale: Optional[torch.Tensor] = None,
    grad_by_features_scale: Optional[torch.Tensor] = None,
    grad_by_rows_scale: Optional[torch.Tensor] = None,
    input_code: Optional[torch.Tensor] = None,
    grad_code: Optional[torch.Tensor] = None,
    probs_qmap: Optional[torch.Tensor] = None,
    probs_quant_max: Optional[float] = None,
    probs_scale_qmap: Optional[torch.Tensor] = None,
    probs_code: Optional[torch.Tensor] = None,
    error_qmap: Optional[torch.Tensor] = None,
    error_quant_max: Optional[float] = None,
    error_scale_qmap: Optional[torch.Tensor] = None,
    error_code: Optional[torch.Tensor] = None,
    force_scale_power_of_two: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The gradients of an attention's query, key and value.

    The first six arguments are the attention's own.  The probabilities are
    computed again, key by key, from the scores and each row's ``row_max``
    and ``row_sum`` (``sdpa_forward``), which are computed here if they are
    not given.  What the softmax's backward subtracts from each row is the
    sum of ``grad * output`` over the features, so no sum over the keys is
    needed.  Under ``enable_gqa`` the gradients of a key and value head are
    the sums over its group of query heads.  ``dropout_p`` is ignored.

    With block scales (``query_scale``) every GEMM multiplies codes, as those
    of a quantized training step do: ``query`` and ``key`` are the codes that
    the attention itself reads, and each ``*_by_*`` operand is the same tensor
    quantized along what its GEMM of the backward sums over.  The
    probabilities, along the rows, and the gradient of the scores, along the
    rows and along the keys, are quantized here, with the parameters that
    ``quantize_mx`` takes: ``probs_*`` as an activation, ``error_*`` as an
    error.  ``grad`` and ``output`` stay as they are.

    Args:
        grad: The gradient of the attention's result.
        output: The attention's result.

    Returns:
        The gradients of the query, the key and the value.
    """
    is_quantized = query_scale is not None

    def read(codes, scales, code=input_code):
        return _dequantize_mx(codes, scales, code, block_size)

    def rounded(values, axis, qmap, quant_max, scale_qmap, code, read_code):
        scales, codes = torch.ops.quantized_ops.quantize_mx(
            values,
            qmap,
            [axis],
            block_size,
            quant_max,
            force_scale_power_of_two,
            scale_qmap,
            code,
        )
        return _dequantize_mx(codes, scales, read_code, block_size)

    def as_error(values, axis):
        if not is_quantized:
            return values
        own = error_qmap, error_quant_max, error_scale_qmap, error_code
        return rounded(values, axis, *own, grad_code)

    scores, own_max, own_sum = _row_statistics(
        read(query, query_scale),
        read(key, key_scale),
        attn_mask,
        is_causal,
        scale,
        enable_gqa,
    )
    if row_max is None:
        row_max, row_sum = own_max, own_sum
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    by_rows, by_features, to_values = grad, grad, value
    if is_quantized:
        query = read(query_by_rows, query_by_rows_scale)
        key = read(key_by_keys, key_by_keys_scale)
        to_values = read(value_by_features, value_by_features_scale)
        by_features = read(grad_by_features, grad_by_features_scale, grad_code)
        by_rows = read(grad_by_rows, grad_by_rows_scale, grad_code)
    group = query.shape[-3] // key.shape[-3] if enable_gqa else 1
    if group > 1:
        key = key.repeat_interleave(group, dim=-3)
        to_values = to_values.repeat_interleave(group, dim=-3)
    # As the reducer: the reciprocal of 0 is 0.
    shares = torch.where(row_sum == 0, 0, row_sum.reciprocal())
    probs = ((scores - row_max).exp() * shares).to(grad.dtype)
    by_score = torch.matmul(by_features, to_values.transpose(-1, -2))
    by_row = (grad * output).sum(-1, keepdim=True)
    by_product = (probs * (by_score - by_row) * scale).to(grad.dtype)
    if is_quantized:
        own = probs_qmap, probs_quant_max, probs_scale_qmap, probs_code
        probs = rounded(probs, -2, *own, input_code)
    query_grad = torch.matmul(as_error(by_product, -1), key)
    key_grad = torch.matmul(as_error(by_product, -2).transpose(-1, -2), query)
    value_grad = torch.matmul(probs.transpose(-1, -2), by_rows)
    if group > 1:
        key_grad = key_grad.unflatten(-3, (-1, group)).sum(-3)
        value_grad = value_grad.unflatten(-3, (-1, group)).sum(-3)
    return query_grad, key_grad, value_grad


@torch.library.register_fake("quantized_ops::sdpa_backward")
def _(query, key, value, attn_mask, dropout_p, is_causal, grad, *_, **__):
    # Codes have the shapes of their gradients, which are kept as ``grad`` is.
    return tuple(grad.new_empty(x.shape) for x in (query, key, value))


quantized_ops_lib.define(
    "calculate_mx_qparam(Tensor self, SymInt[] axes, int block_size, "
    "float quant_max, bool force_scale_power_of_two=False, "
    "Tensor scale_qmap=None, Tensor? global_scale=None) -> Tensor"
)


@impl(quantized_ops_lib, "calculate_mx_qparam", "CompositeExplicitAutograd")
def calculate_mx_qparam(
    input: torch.Tensor,
    axes: Union[int, List[int]],
    block_size: int,
    quant_max: float,
    force_scale_power_of_two: bool = False,
    scale_qmap: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert block_size > 0

    # Make sure axes is a list of non-negative numbers
    axes = [axes] if type(axes) == int else axes
    axes = [x + input.ndim if x < 0 else x for x in axes]

    # Perform tiling to the hardware vector size
    input, axes, orig_shape, padded_shape = _reshape_to_blocks(
        input, axes, block_size
    )

    shared_exp_axes = [x + 1 for x in axes]

    if force_scale_power_of_two:
        # Get shared exponents
        shared_exp = _shared_exponents(
            input,
            method="max",
            axes=shared_exp_axes,
            ebits=0,
        )

        # Offset the max exponent by the largest representable exponent
        # in the element data format.  This rounds the scale down, as the
        # OCP MX spec suggests, so a block's largest elements can saturate.
        # Transformer Engine, cuBLAS and Blackwell's ``cvt.rp`` round it up
        # instead, 2**ceil(log2(amax / max)), which never saturates.
        shared_exp = shared_exp - math.floor(math.log2(quant_max))

        for axis in reversed(axes):
            # Remove extra dimension
            shared_exp = torch.squeeze(shared_exp, dim=axis + 1)

        scale = 2**shared_exp
    else:
        # Use absolute maximum value to compute scaling factors
        amax = torch.amax(torch.abs(input), dim=shared_exp_axes)
        scale = amax / quant_max

        # NVFP4's second level: the tensor's global scale divides out its
        # own magnitude before the block scales are quantized.
        if global_scale is not None:
            scale = scale / global_scale

        # Quantize the scale using the codebook
        if scale_qmap is not None:
            scale = vmap(scale, scale_qmap)

    scale = torch.where(scale > 0.0, scale, 1.0)
    return scale


# Elements a random Hadamard transform mixes together, as in NVFP4.
HADAMARD_SIZE = 16


def hadamard_rotate(
    x: torch.Tensor, axis: int, matrix: torch.Tensor
) -> torch.Tensor:
    """``x`` with each run of ``HADAMARD_SIZE`` elements along ``axis``,
    its last or second-to-last, multiplied by ``matrix`` in float32, the axis
    first zero-padded to a whole number of runs.

    The result keeps the padded length: both operands of a GEMM rotated
    along its contraction axis multiply to their product over the padded
    axis, their padding being zero.  ``x`` is multiplied where it lies -- its
    runs along the last axis by ``matrix``, along the second-to-last by
    ``matrix.T`` from the left -- so it is never moved.  The training
    lowering inserts these same ops into its graph (``_insert_rotation``).

    Raises:
        ValueError: ``axis`` is neither of the last two.
    """
    axis %= x.ndim
    if axis < x.ndim - 2:
        raise ValueError(f"cannot rotate along axis {axis} of {x.ndim}")
    padding = -x.shape[axis] % HADAMARD_SIZE
    if padding:
        x = F.pad(x, (0, 0) * (x.ndim - 1 - axis) + (0, padding))
    runs = x.float().unflatten(axis, (-1, HADAMARD_SIZE))
    matrix = matrix.float()
    if axis == x.ndim - 1:
        rotated = runs @ matrix
    else:
        rotated = matrix.T @ runs
    return rotated.flatten(axis, axis + 1).to(x.dtype)


quantized_ops_lib.define(
    "quantize_mx(Tensor self, Tensor qmap, SymInt[] axes, int block_size, "
    "float quant_max, bool force_scale_power_of_two=False, "
    "Tensor scale_qmap=None, Tensor output_code=None, Tensor? seed=None, "
    "Tensor? global_scale=None) -> (Tensor, Tensor)"
)


@impl(quantized_ops_lib, "quantize_mx", "CompositeExplicitAutograd")
@compiled_cuda_kernel
def quantize_mx(
    input: torch.Tensor,
    qmap: torch.Tensor,
    axes: Tuple[int],
    block_size: int,
    quant_max: float,
    force_scale_power_of_two: bool = False,
    scale_qmap: Optional[torch.Tensor] = None,
    output_code: Optional[torch.Tensor] = None,
    seed: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor]:
    """Quantize ``input`` in microscaling blocks.

    With a ``global_scale`` ``t``, each block scale is quantized as
    ``scale_qmap(amax_block / quant_max / t)`` and the elements are divided
    by it times ``t``.  The returned scales leave ``t`` out: whatever reads
    the codes applies it once, as a GEMM's ``alpha``.

    Returns:
        ``(scale, codes)``.
    """
    scale = calculate_mx_qparam(
        input,
        axes=axes,
        block_size=block_size,
        quant_max=quant_max,
        force_scale_power_of_two=force_scale_power_of_two,
        scale_qmap=scale_qmap,
        global_scale=global_scale,
    )
    element_scale = scale if global_scale is None else scale * global_scale
    input = quantize(
        input, element_scale, None, axes, block_size, qmap, output_code, seed
    )
    return scale, input


quantized_ops_lib.define(
    "dequantize_mx(Tensor self, Tensor scale, int block_size, "
    "Tensor? code=None, Tensor? global_scale=None) -> Tensor"
)


@impl(quantized_ops_lib, "dequantize_mx", "CompositeExplicitAutograd")
def dequantize_mx(
    input: torch.Tensor,
    scale: torch.Tensor,
    block_size: int,
    code: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Read ``quantize_mx``'s codes back as values.

    Args:
        input: The codes: values, or a codebook's indices.
        scale: One scale per block, as ``quantize_mx`` returns it.
        block_size: Elements per block along the blocked axis.
        code: The codebook ``input`` indexes, or None.
        global_scale: The scale ``quantize_mx`` left out of ``scale``, or
            None.

    Returns:
        The values, each its code's entry times its block's scale and the
        global scale.
    """
    output = _dequantize_mx(input, scale, code, block_size)
    if global_scale is not None:
        output = output * global_scale
    return output


@torch.library.register_fake("quantized_ops::dequantize_mx")
def _(input, scale, block_size, code=None, global_scale=None):
    dtype = torch.promote_types(input.dtype, scale.dtype)
    if global_scale is not None:
        dtype = torch.promote_types(dtype, global_scale.dtype)
    return input.new_empty(input.shape, dtype=dtype)


quantized_ops_lib.define(
    "quantize_mx_transpose(Tensor self, Tensor qmap, int block_size, "
    "float quant_max, bool force_scale_power_of_two=False, "
    "Tensor scale_qmap=None, Tensor output_code=None, Tensor? seed=None, "
    "Tensor? global_scale=None, Tensor? transpose_seed=None, "
    "Tensor? transpose_global_scale=None, Tensor? hadamard=None) "
    "-> (Tensor, Tensor, Tensor, Tensor)"
)


@impl(quantized_ops_lib, "quantize_mx_transpose", "CompositeExplicitAutograd")
def quantize_mx_transpose(
    input: torch.Tensor,
    qmap: torch.Tensor,
    block_size: int,
    quant_max: float,
    force_scale_power_of_two: bool = False,
    scale_qmap: Optional[torch.Tensor] = None,
    output_code: Optional[torch.Tensor] = None,
    seed: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
    transpose_seed: Optional[torch.Tensor] = None,
    transpose_global_scale: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor]:
    """Quantize ``input`` in microscaling blocks twice, as Transformer
    Engine's quantize-transpose does: along its last axis, and transposed
    (its last two axes swapped) along the transpose's last, the transpose
    first rotated by ``hadamard`` (``hadamard_rotate``) if given.

    Each layout is ``quantize_mx`` with its own seed and global scale; the
    transposed one's global scale is taken over the rotated transpose.

    Returns:
        ``(scale, codes, transpose_scale, transpose_codes)``: ``input``'s,
        ``[..., M, K]``, then the transpose's, ``[..., K, M]``, each as
        ``quantize_mx`` returns them.
    """
    transpose = input.mT
    if hadamard is not None:
        transpose = hadamard_rotate(transpose, -1, hadamard)
    arguments = (
        qmap,
        (-1,),
        block_size,
        quant_max,
        force_scale_power_of_two,
        scale_qmap,
        output_code,
    )
    return (
        *quantize_mx(input, *arguments, seed, global_scale),
        *quantize_mx(
            transpose, *arguments, transpose_seed, transpose_global_scale
        ),
    )


quantized_ops_lib.define(
    "quantize_affine(Tensor self, Tensor qmap, SymInt[] axes, int block_size, "
    "float quant_min, float quant_max, Tensor scale_qmap=None) "
    "-> (Tensor, Tensor, Tensor)"
)


@impl(quantized_ops_lib, "quantize_affine", "CompositeExplicitAutograd")
@compiled_cuda_kernel
def quantize_affine(
    input: torch.Tensor,
    qmap: torch.Tensor,
    axes: Tuple[int],
    block_size: int,
    quant_min: float,
    quant_max: float,
    scale_qmap: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor]:
    """Group-wise affine quantization with the qparams computed on the fly.

    Each block of ``block_size`` elements along the one axis in ``axes`` maps
    its own ``[min, max]`` onto ``[quant_min, quant_max]``, so the result
    carries a scale *and* a zero point per block.  The runtime twin of the
    calibrated ``quantize``, the way ``quantize_mx`` is for microscaling.

    Args:
        input: The tensor to quantize.
        qmap: Quantization map turning the scaled values into codes.
        axes: The single axis the blocks lie along, as a one-element list
            (the same argument shape as ``quantize_mx``).
        block_size: Elements per block along the axis.
        quant_min: Smallest code of the target dtype.
        quant_max: Largest code of the target dtype.
        scale_qmap: Quantization map for the scale and zero point, or
            ``None`` to keep them in the input's dtype.

    Returns:
        ``(scale, zero_point, value)``.
    """
    assert block_size > 0

    (axis,) = axes
    axes = [axis % input.ndim]
    blocked, block_axes, _, _ = _reshape_to_blocks(input, axes, block_size)
    reduce_axes = [x + 1 for x in block_axes]

    low = torch.amin(blocked, dim=reduce_axes)
    high = torch.amax(blocked, dim=reduce_axes)
    scale = (high - low) / (quant_max - quant_min)
    scale = torch.where(scale > 0.0, scale, 1.0)
    # A scale below the format's range rounds to zero: the block is one
    # level, as with no range.  The zero point is taken against the scale
    # as stored.
    if scale_qmap is not None:
        scale = vmap(scale, scale_qmap)
        scale = torch.where(scale > 0.0, scale, 1.0)
    zero_point = -low / scale + quant_min
    if scale_qmap is not None:
        zero_point = vmap(zero_point, scale_qmap)

    value = quantize(input, scale, zero_point, axes, block_size, qmap)
    return scale, zero_point, value


quantized_ops_lib.define(
    "filter_outlier(Tensor input, float threshold, float max_pct=0.01) "
    "-> (Tensor, Tensor, Tensor, Tensor)"
)


def _outlier_capacity(shape, max_pct) -> int:
    """How many outliers the CSR of a matrix of ``shape`` holds: the share
    ``max_pct`` of its elements, but one at least."""
    return max(1, int(math.prod(shape) * max_pct))


def _pad_csr(
    values: torch.Tensor,
    col_indices: torch.Tensor,
    crow_indices: torch.Tensor,
    max_nnz: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nse = crow_indices[-1].item()

    pad_len = max_nnz - nse

    if pad_len >= 0:
        data = F.pad(values, (0, pad_len), mode="constant", value=0)
        indices = F.pad(col_indices, (0, pad_len), mode="constant", value=-1)
        return data, indices

    # Overflow cannot raise here: ``ShapeProp(recurse=True)`` stamps a nest by
    # running both ``cond`` branches and one ``while_loop`` iteration from the
    # carried *initial* values, so a CSR is propagated over buffers no step
    # has written yet.  ``filter_outlier`` never overflows its capacity; a
    # ``slice_csr_tensor`` slice holding more keeps its first entries.
    logger.warning(
        f"Number of outliers {nse} exceeds capacity {max_nnz}; "
        f"{nse - max_nnz} dropped."
    )
    crow_indices.clamp_(max=max_nnz)

    return values[:max_nnz], col_indices[:max_nnz]


@impl(quantized_ops_lib, "filter_outlier", "CompositeExplicitAutograd")
def filter_outlier(
    input: torch.Tensor, threshold: float, max_pct: float = 0.01
) -> Tuple[torch.Tensor]:
    """Split each matrix of ``input`` into a CSR of outliers and a dense rest.

    The matrix is the last two dims; leading dims are a batch, each element
    with its own CSR.  An outlier is an element whose magnitude exceeds
    ``threshold``, as the vector unit's outlier filter tests it.  A
    matrix's CSR holds ``_outlier_capacity`` entries: its first
    outliers in row-major order go there and are zeroed in the dense
    part.  Once the CSR is full, filtering stops: the later
    outliers stay in the dense part, which the caller quantizes with them.

    Args:
        input: Tensor whose last two dims are the matrix.
        threshold: Magnitude above which an element is an outlier.
        max_pct: Fraction of each matrix its CSR holds.

    Returns:
        ``(data, indices, indptr, inliers)``: the CSR's values and column
        indices, padded to its capacity with 0 and -1; its row pointers; and
        ``input`` with the CSR's outliers zeroed.
    """
    batch_shape = input.shape[:-2]
    mat_shape = input.shape[-2:]
    max_nnz = _outlier_capacity(mat_shape, max_pct)
    num_batches = int(math.prod(batch_shape))

    # The compiler's rule, which a tiled kernel applies per block with the
    # block's share as ``max_pct``: the first outliers in row-major order --
    # the order the vector unit's outlier filter scans a block in -- fill
    # the CSR and the rest stay dense.  The filter today zeroes every
    # outlier and bounds no count, so the RTL may need to change to match.
    is_outlier = torch.abs(input) > threshold
    outlier_rank = torch.cumsum(is_outlier.reshape(num_batches, -1), dim=-1)
    in_csr = is_outlier & (outlier_rank <= max_nnz).reshape(input.shape)
    inlier = torch.where(in_csr, 0, input)
    outliers = torch.where(in_csr, input, 0)

    outlier_count = int(torch.sum(is_outlier))
    left_dense = outlier_count - int(torch.sum(in_csr))
    if left_dense:
        logger.warning(
            f"{left_dense} of {outlier_count} outliers exceed a CSR capacity "
            f"of {max_nnz} per matrix; left in the dense part."
        )
    sparsity = (1 - outlier_count / input.numel()) * 100
    logger.info(f"Outlier sparsity level: {sparsity:.2f}%")

    outliers_flat = outliers.reshape(num_batches, *mat_shape)

    all_crow_indices = []
    all_col_indices = []
    all_values = []

    for i in range(num_batches):
        csr = outliers_flat[i].to_sparse_csr()

        crow_indices = csr.crow_indices().to(torch.int32)
        col_indices = csr.col_indices().to(torch.int32)
        values = csr.values()

        data, indices = _pad_csr(values, col_indices, crow_indices, max_nnz)

        all_crow_indices.append(crow_indices)
        all_col_indices.append(indices)
        all_values.append(data)

    crow_indices = torch.stack(all_crow_indices, dim=0).reshape(
        *batch_shape, -1
    )
    indices = torch.stack(all_col_indices, dim=0).reshape(*batch_shape, -1)
    data = torch.stack(all_values, dim=0).reshape(*batch_shape, -1)

    return data, indices, crow_indices, inlier


@torch.library.register_fake("quantized_ops::filter_outlier")
def _(
    input: torch.Tensor,
    threshold: float,
    max_pct: float = 0.01,
):
    batch_shape = input.shape[:-2]
    mat_shape = input.shape[-2:]
    max_nnz = _outlier_capacity(mat_shape, max_pct)

    indptr = input.new_empty(
        (*batch_shape, mat_shape[0] + 1), dtype=torch.int32
    )
    indices = input.new_empty((*batch_shape, max_nnz), dtype=torch.int32)
    data = input.new_empty((*batch_shape, max_nnz))

    inliers = torch.empty_like(input)
    return data, indices, indptr, inliers


quantized_ops_lib.define(
    "quantize_mx_outlier(Tensor self, Tensor qmap, SymInt[] axes, "
    "int block_size, float quant_max, bool force_scale_power_of_two=False, "
    "Tensor scale_qmap=None, Tensor output_code=None, float? threshold=None, "
    "float max_pct=0.01, SymInt indptr_offset=0) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor)"
)


@impl(quantized_ops_lib, "quantize_mx_outlier", "CompositeExplicitAutograd")
def quantize_mx_outlier(
    input: torch.Tensor,
    qmap: torch.Tensor,
    axes: Tuple[int],
    block_size: int,
    quant_max: float,
    force_scale_power_of_two: bool = False,
    scale_qmap: Optional[torch.Tensor] = None,
    output_code: Optional[torch.Tensor] = None,
    threshold: Optional[float] = None,
    max_pct: float = 0.01,
    indptr_offset: int = 0,
) -> Tuple[torch.Tensor]:
    """Split an input into quantized inliers and a CSR of outliers.

    Args:
        input: Tensor to quantize.
        qmap: Codebook the inliers are quantized into.
        axes: Axes the microscaling blocks run along.
        block_size: Elements per microscaling block.
        quant_max: Largest representable magnitude of ``qmap``.
        force_scale_power_of_two: Round each block scale down to a power
            of two.
        scale_qmap: Codebook the scales are quantized into.
        output_code: What a codebook emits per entry, in place of the
            entry itself; ignored when ``qmap`` is a lookup table.
        threshold: Magnitude above which an element is an outlier.
        max_pct: Fraction of the matrix the CSR holds; outliers past it
            stay in the inliers and are quantized with them.
        indptr_offset: Value the returned row pointers start from, so a
            tile's CSR can extend one that is already partly built. The
            consumer subtracts ``indptr[0]`` to recover data positions.

    Returns:
        ``(data, indices, indptr, scale, inliers)``.
    """
    data, indices, indptr, inliers = filter_outlier(input, threshold, max_pct)

    if indptr_offset:
        indptr = indptr + indptr_offset

    scale, inliers = torch.ops.quantized_ops.quantize_mx(
        inliers,
        qmap,
        axes,
        block_size,
        quant_max,
        force_scale_power_of_two,
        scale_qmap,
        output_code,
    )

    return data, indices, indptr, scale, inliers


@torch.library.register_fake("quantized_ops::quantize_mx_outlier")
def _(
    input: torch.Tensor,
    qmap: torch.Tensor,
    axes: Tuple[int],
    block_size: int,
    quant_max: float,
    force_scale_power_of_two: bool = False,
    scale_qmap: Optional[torch.Tensor] = None,
    output_code: Optional[torch.Tensor] = None,
    threshold: Optional[float] = None,
    max_pct: float = 0.01,
    indptr_offset: int = 0,
):
    batch_shape = input.shape[:-2]
    mat_shape = input.shape[-2:]
    max_nnz = _outlier_capacity(mat_shape, max_pct)

    indptr = input.new_empty(
        (*batch_shape, mat_shape[0] + 1), dtype=torch.int32
    )
    indices = input.new_empty((*batch_shape, max_nnz), dtype=torch.int32)
    data = input.new_empty((*batch_shape, max_nnz))

    scale_shape = list(input.shape)
    for axis in axes:
        scale_shape[axis] = math.ceil(scale_shape[axis] / block_size)
    scale = input.new_empty(scale_shape)

    inliers = torch.empty_like(input, memory_format=torch.contiguous_format)
    return data, indices, indptr, scale, inliers


quantized_ops_lib.define(
    "slice_csr_tensor(Tensor data, Tensor indices, Tensor indptr, int dim=0, "
    "SymInt? start=None, SymInt? end=None, float size_factor=1.0) "
    "-> (Tensor, Tensor, Tensor)"
)


@impl(quantized_ops_lib, "slice_csr_tensor", "CompositeExplicitAutograd")
def slice_csr_tensor(
    data: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    dim: int = 0,
    start: int = None,
    end: int = None,
    size_factor: float = 1,
) -> Tuple[torch.Tensor]:
    dim = dim + 2 if dim < 0 else dim

    if dim not in [0, 1]:
        raise ValueError(f"Cannot slice sparse CSR matrix along dim {dim}")

    if dim == 0:
        start_idx = indptr[start].item()
        end_idx = indptr[end].item()

        new_indptr = indptr[start : end + 1] - start_idx
        values = data[start_idx:end_idx]
        col_indices = indices[start_idx:end_idx]
    else:
        mask = (indices >= start) & (indices < end)

        row_lengths = (indptr[1:] - indptr[:-1]).to(torch.int64)
        nse = indptr[-1].item()

        counts = torch.segment_reduce(
            mask[:nse].to(torch.float32),
            "sum",
            lengths=row_lengths,
        ).to(indptr.dtype)

        new_indptr = torch.empty_like(indptr)
        new_indptr[0] = 0
        new_indptr[1:] = counts.cumsum(0).to(indptr.dtype)

        values = data[mask]
        col_indices = indices[mask] - start

    max_nnz = int(data.shape[0] * size_factor)
    new_data, new_indices = _pad_csr(values, col_indices, new_indptr, max_nnz)

    return new_data, new_indices, new_indptr


@torch.library.register_fake("quantized_ops::slice_csr_tensor")
def _(
    data: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    dim: int = 0,
    start: int = None,
    end: int = None,
    size_factor: float = 1,
):
    fake_data = torch.empty_like(data)
    fake_indices = torch.empty_like(indices)
    fake_indptr = torch.empty_like(indptr)
    if dim == 0 or dim == -2:
        return fake_data, fake_indices, fake_indptr[start : end + 1]
    return fake_data, fake_indices, fake_indptr


# The product of the CSR matrix ``data``/``indices``/``indptr`` and the weight
# ``B``, ``[out, contraction]`` as a linear's, summed in float32 and returned in
# ``out_dtype``, or ``B``'s dtype.
quantized_ops_lib.define(
    "spmm_csr(Tensor data, Tensor indices, Tensor indptr, Tensor B, "
    "Tensor? B_scale=None, Tensor? B_code=None, int? block_size=None, "
    "*, ScalarType? out_dtype=None) -> Tensor"
)


@impl(quantized_ops_lib, "spmm_csr", "CompositeExplicitAutograd")
def spmm_csr(
    data: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    B: torch.Tensor,
    B_scale: Optional[torch.Tensor] = None,
    B_code: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if B_code is not None:
        B = decode(B, B_code)
    if B_scale is not None:
        B = B * repeat_per_block(B_scale, B, block_size)
    return _sparse_product(data, indices, indptr, B.mT, out_dtype)


def _sparse_product(data, indices, indptr, B, out_dtype):
    """The product of a CSR matrix and ``B``, ``[contraction, out]``, summed in
    float32 and returned in ``out_dtype``, or ``B``'s dtype for None."""
    batch_shape = indptr.shape[:-1]
    num_batches = int(math.prod(batch_shape))

    indptr = indptr.reshape(-1, indptr.shape[-1])
    indices = indices.reshape(-1, indices.shape[-1])
    data = data.reshape(-1, data.shape[-1])

    if B.ndim > 2:
        B = B.reshape(num_batches, B.shape[-2], B.shape[-1])

    outputs = []

    for i in range(num_batches):
        B_batch = B[i] if B.ndim == 3 else B

        input_size = (indptr[i].numel() - 1, B_batch.shape[0])

        # The row pointers may name a range lifted out of a longer array,
        # in which case they do not start at 0 and data/indices hold only
        # the span they cover.  Rebase both onto that span's start, and
        # keep the pointers and columns in range: shape propagation runs a
        # nest over buffers no step has written (see ``_pad_csr``), and
        # the sparse mm does not check its input.
        crow = (indptr[i] - indptr[i][0]).clamp_(0, data.shape[-1])
        crow = torch.cummax(crow, 0).values
        end_index = int(crow[-1])

        csr = torch.sparse_csr_tensor(
            crow,
            indices[i, :end_index].clamp(0, B_batch.shape[0] - 1),
            data[i, :end_index],
            dtype=torch.float32,
            size=input_size,
        )

        # Sparse mm only supports float32 for now
        output = torch.sparse.mm(csr, B_batch.to(torch.float32)).to(
            B.dtype if out_dtype is None else out_dtype
        )
        outputs.append(output)

    output = torch.stack(outputs, dim=0)
    output = output.reshape(*batch_shape, -1, B.shape[-1])

    return output


@torch.library.register_fake("quantized_ops::spmm_csr")
def _(
    data: torch.Tensor,
    indices: torch.Tensor,
    indptr: torch.Tensor,
    B: torch.Tensor,
    B_scale: Optional[torch.Tensor] = None,
    B_code: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
):
    batch_shape = indptr.shape[:-1]
    X = indptr.shape[-1] - 1
    K = B.shape[-2]
    return data.new_empty((*batch_shape, X, K), dtype=out_dtype)
