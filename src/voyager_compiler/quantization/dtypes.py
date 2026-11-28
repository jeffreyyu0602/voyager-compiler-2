"""The dtypes a tensor is quantized to, and how each rounds a value.

``parse_dtype`` turns a dtype name into a ``QuantizedDtype`` -- one class
per kind: integer, minifloat, posit, lookup table -- or a PyTorch dtype.
Each class owns its width, its range and its map: the table giving the
value every bfloat16 rounds to, filled by the rounding function of its
kind (``quantize_to_minifloat``, ``quantize_to_posit``,
``quantize_to_nf``).  The module imports only ``ops``, so ``qspec``,
``fake_quantize`` and ``codegen`` all read it without a cycle.
"""

import functools
import math
import re
from dataclasses import dataclass
from typing import Optional, Union

import torch

from voyager_compiler.ops import qmap_levels

__all__ = [
    "CodebookDtype",
    "IntegerDtype",
    "MinifloatDtype",
    "PositDtype",
    "QuantizedDtype",
    "bfloat16_values",
    "create_normal_map",
    "parse_dtype",
    "quantize_to_minifloat",
    "quantize_to_nf",
    "quantize_to_posit",
    "stored_dtype_name",
]


# Never explicitly compute 2**(-exp) since subnorm numbers have
# exponents smaller than -126
def _safe_lshift(x, bits, exp):
    if exp is None:
        return x * (2**bits)
    else:
        return x / (2**exp) * (2**bits)


def _safe_rshift(x, bits, exp):
    if exp is None:
        return x / (2**bits)
    else:
        return x / (2**bits) * (2**exp)


def _round_mantissa(A, bits, round, clamp=False):
    """
    Rounds mantissa to nearest bits depending on the rounding method 'round'
    Args:
      A     {PyTorch tensor} -- Input tensor
      round {str}            --  Rounding method
                                 "floor" rounds to the floor
                                 "nearest" rounds to ceil or floor, whichever
                                 is nearest
    Returns:
      A {PyTorch tensor} -- Tensor with mantissas rounded
    """

    if round == "dither":
        rand_A = torch.rand_like(A, requires_grad=False)
        A = torch.sign(A) * torch.floor(torch.abs(A) + rand_A)
    elif round == "floor":
        A = torch.sign(A) * torch.floor(torch.abs(A))
    elif round == "nearest":
        A = torch.sign(A) * torch.floor(torch.abs(A) + 0.5)
    elif round == "even":
        absA = torch.abs(A)
        # find 0.5, 2.5, 4.5 ...
        maskA = ((absA - 0.5) % 2 == torch.zeros_like(A)).type(A.dtype)
        A = torch.sign(A) * (torch.floor(absA + 0.5) - maskA)
    else:
        raise Exception("Unrecognized round method %s" % (round))

    # Clip values that cannot be expressed by the specified number of bits
    if clamp:
        max_mantissa = 2 ** (bits - 1) - 1
        A = torch.clamp(A, -max_mantissa, max_mantissa)
    return A


def _get_min_norm(ebits):
    """Valid for all float formats"""
    emin = 2 - (2 ** (ebits - 1))
    return 0 if ebits == 0 else 2**emin


# -------------------------------------------------------------------------
# Main funcs
# -------------------------------------------------------------------------
def quantize_to_minifloat(
    A,
    bits,
    exp_bits,
    max_norm,
    round="nearest",
    saturate_normals=False,
    allow_denorm=True,
):
    """Core function used for element-wise quantization
    Arguments:
      A         {PyTorch tensor} -- A tensor to be quantized
      bits      {int}            -- Number of mantissa bits. Includes
                                    sign bit and implicit one for floats
      exp_bits  {int}            -- Number of exponent bits, 0 for ints
      max_norm  {float}          -- Largest representable normal number
      round     {str}            -- Rounding mode: (floor, nearest, even)
      saturate_normals {bool}    -- If True, normal numbers (i.e., not NaN/Inf)
                                    that exceed max norm are clamped.
                                    Must be True for correct MX conversion.
      allow_denorm     {bool}    -- If False, flush denorm numbers in the
                                    elem_format to zero.
    Returns:
      quantized tensor {PyTorch tensor} -- A tensor that has been quantized
    """

    # Flush values < min_norm to zero if denorms are not allowed
    if not allow_denorm and exp_bits > 0:
        min_norm = _get_min_norm(exp_bits)
        out = (torch.abs(A) >= min_norm).type(A.dtype) * A
    else:
        out = A

    if exp_bits != 0:
        private_exp = torch.floor(
            torch.log2(torch.abs(A) + (A == 0).type(A.dtype))
        )

        # The minimum representable exponent for 8 exp bits is -126
        min_exp = -(2 ** (exp_bits - 1)) + 2
        private_exp = private_exp.clip(min=min_exp)
    else:
        private_exp = None

    # Scale up so appropriate number of bits are in the integer portion of the
    # number
    out = _safe_lshift(out, bits - 2, private_exp)

    out = _round_mantissa(out, bits, round, clamp=False)

    # Undo scaling
    out = _safe_rshift(out, bits - 2, private_exp)

    # Set values > max_norm to Inf if desired, else clamp them
    if saturate_normals or exp_bits == 0:
        out = torch.clamp(out, min=-max_norm, max=max_norm)
    else:
        out = torch.where(
            (torch.abs(out) > max_norm), torch.sign(out) * float("Inf"), out
        )

    # handle Inf
    out[A == float("Inf")] = float("Inf")
    out[A == -float("Inf")] = -float("Inf")

    return out


def quantize_to_posit(
    input: torch.Tensor,
    nbits: int = 8,
    es: int = 1,
    round_to_even: bool = True,
    return_pbits: bool = False,
) -> torch.Tensor:
    raw_bits = input.clone().to(torch.float).view(torch.int32)
    scale = ((raw_bits & 0x7F800000) >> 23) - 127
    fraction = raw_bits & 0x7FFFFF
    r = scale >= 0

    max_scale = (nbits - 2) * (1 << es)
    regime_dominated = torch.where(r, scale > max_scale, scale < -max_scale)

    run = torch.where(r, 1 + (scale >> es), -(scale >> es))
    regime = torch.where(r, (1 << (run + 1)) - 1, 0) ^ 1
    exponent = scale % (1 << es)
    pt_bits = (regime << (23 + es)) | (exponent << 23) | fraction

    # Check last, guard, and sticky bit for rounding
    len = 2 + run + es + 23
    lb_mask = 1 << (len - nbits)
    gb_mask = lb_mask >> 1
    sb_mask = gb_mask - 1

    lb = (pt_bits & lb_mask) != 0
    gb = (pt_bits & gb_mask) != 0
    sb = (pt_bits & sb_mask) != 0
    rb = ((lb & gb) | (gb & sb)) & ~regime_dominated

    # Truncate exponent bits
    ne_mask = torch.clamp(2 + run + es - nbits, min=0, max=es)
    scale &= -1 << ne_mask
    scale = torch.clamp(scale, min=-max_scale, max=max_scale)

    # Truncate fraction bits
    nf_mask = torch.clamp(len - nbits, min=0, max=23)
    fraction &= -1 << nf_mask

    output = ((scale + 127) << 23) | fraction
    output = torch.where(rb, output + (1 << (nf_mask + ne_mask)), output)
    output = output.view(torch.float) * torch.sign(input)

    if round_to_even:
        # |0|0000000|1|1|- only round up if exponent == 1
        threshold = math.pow(
            2, math.floor(-(nbits - 1) * (1 << es) + 2 ** (es - 1))
        )
        output = torch.where(input.abs() < threshold, 0, output)

    # Special values: 0 and NaN
    output = torch.where(input == 0, 0, output)
    output = torch.where(torch.isfinite(input), output, torch.nan)
    output = output.to(input.dtype)

    if return_pbits:
        pt_bits >>= len - nbits
        # Mask out any bits left of the sign bit including the sign bit
        pt_bits &= (1 << (nbits - 1)) - 1
        pt_bits[rb] += 1
        pt_bits *= torch.sign(input).int()
        return output, pt_bits

    return output


def create_normal_map(offset=0.9677083, use_extra_value=True, k=4):
    try:
        # Deferred: scipy is heavy and only a lookup table needs it.
        from scipy.stats import norm
    except ImportError as ie:
        raise ImportError("Scipy is required for `create_normal_map`.") from ie

    num_values = 2 ** (k - 1)
    if use_extra_value:
        # one more positive value, this is an asymmetric type
        v1 = norm.ppf(torch.linspace(offset, 0.5, num_values + 1)[:-1]).tolist()
        v2 = [0]  ## we have 15 non-zero values in this data type
        v3 = (-norm.ppf(torch.linspace(offset, 0.5, num_values)[:-1])).tolist()
    else:
        v1 = norm.ppf(torch.linspace(offset, 0.5, num_values)[:-1]).tolist()
        v2 = [0] * 2  ## we have 14 non-zero values in this data type
        v3 = (-norm.ppf(torch.linspace(offset, 0.5, num_values)[:-1])).tolist()

    v = v1 + v2 + v3

    values = torch.Tensor(v)
    values = values.sort().values
    values /= values.max()

    assert values.numel() == 2**k

    return values


def quantize_to_nf(
    input: torch.Tensor,
    k: int = 4,
    use_extra_value=True,
    grid=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tensor to NormalFloat's levels.

    Args:
        input: The tensor to quantize.
        k: Bit width; there are ``2**k`` levels.
        use_extra_value: Use the asymmetric map, which has one more positive
            level than negative ones.
        grid: Ascending values a level may take.  The levels are scaled to
            its largest value and each moved to the nearest one, which can
            merge two of them.  None keeps them in [-1, 1].

    Returns:
        The index of the level each element rounds to, and the levels.
    """
    values = create_normal_map(k=k, use_extra_value=use_extra_value)

    if grid is not None:
        values = values.to(grid) * grid.max()
        values = grid[torch.abs(values[:, None] - grid).argmin(-1)]

    values = values.to(device=input.device, dtype=input.dtype)
    input = torch.clamp(input, min=values.amin(), max=values.amax())
    indices = torch.argmin(torch.abs(values - input.unsqueeze(-1)), dim=-1)

    return indices, values


@dataclass(frozen=True)
class QuantizedDtype:
    """A dtype a tensor is quantized to, read from its name: how wide one
    element is stored, the range a spec's qscheme takes, and how each
    bfloat16 value rounds to one of its values.

    Attributes:
        name: The name, as given.
        bits: The width one element is stored at.
    """

    name: str
    bits: int

    @classmethod
    def parse(cls, name: str):
        """This kind's dtype ``name`` names; None when it names another."""
        raise NotImplementedError

    @property
    def quant_min(self):
        """The smallest value a qscheme scales a tensor onto."""
        return -self.quant_max

    @property
    def quant_max(self):
        """The largest value a qscheme scales a tensor onto."""
        raise NotImplementedError

    def quantization_map(self, device=None) -> torch.Tensor:
        """The lookup table that quantizes a bfloat16 value to this dtype.

        Entry ``i`` is the value the bfloat16 whose bits read ``i`` rounds
        to, so quantizing is one gather.  Floats saturate: a value past the
        largest finite one, infinity included, takes it.  Each table is
        built once per dtype and device and shared by every caller, so it
        must not be modified in place.

        Args:
            device: Where the table lives.

        Returns:
            A ``2**16``-entry bfloat16 tensor.
        """
        return _quantization_map(self, device)

    def levels(self, device=None) -> torch.Tensor:
        """Every value this dtype holds, symmetric about zero: an integer's
        extra negative value is left out (``int6`` spans [-31, 31], the
        range its ``quant_max`` gives).

        Args:
            device: Where to build them.

        Returns:
            The distinct values in ascending order, as float32, with one
            zero.
        """
        levels = qmap_levels(self.quantization_map(device))
        return levels[levels >= -levels.max()]

    def _rounded(self, values: torch.Tensor) -> torch.Tensor:
        """``values``, every bfloat16, each rounded to this dtype."""
        raise NotImplementedError


@dataclass(frozen=True)
class IntegerDtype(QuantizedDtype):
    """``int<N>``, signed, or ``uint<N>``, unsigned."""

    signed: bool

    @classmethod
    def parse(cls, name: str) -> Optional["IntegerDtype"]:
        match = re.fullmatch(r"(u?)int(\d+)", name, re.IGNORECASE)
        if match is None:
            return None
        return cls(name, int(match.group(2)), not match.group(1))

    @property
    def quant_min(self) -> int:
        return -(2 ** (self.bits - 1)) if self.signed else 0

    @property
    def quant_max(self) -> int:
        if self.signed:
            return 2 ** (self.bits - 1) - 1
        return 2**self.bits - 1

    def _rounded(self, values):
        return torch.clamp(torch.round(values), self.quant_min, self.quant_max)


@dataclass(frozen=True)
class MinifloatDtype(QuantizedDtype):
    """A minifloat, ``fp<B>_e<X>m<Y>`` or ``fp<B>_e<X>m<Y>_ieee``.

    ``B = X + Y + 1`` is signed; ``B = X + Y`` is unsigned, as a scale is.
    A format with more than four exponent bits, or the ``_ieee`` suffix,
    keeps its top exponent for inf and NaN; a narrower one spends it on
    finite values, and ``fp8_e4m3`` (torch's ``float8_e4m3fn``) gives up
    only its all-ones mantissa there, to NaN.  So ``fp8_e4m3`` reaches 448
    and ``fp8_e4m3_ieee`` 240.

    Attributes:
        ebits: Exponent bits.
        mbits: Mantissa bits.
        ieee: Whether the top exponent is kept for inf and NaN.
        max_norm: The largest finite magnitude.
    """

    ebits: int
    mbits: int
    ieee: bool
    max_norm: float

    @classmethod
    def parse(cls, name: str) -> Optional["MinifloatDtype"]:
        """Raises ValueError when ``B`` is neither ``X + Y`` nor
        ``X + Y + 1``."""
        match = re.fullmatch(
            r"fp(\d+)_e(\d+)m(\d+)(_ieee)?", name, re.IGNORECASE
        )
        if match is None:
            return None
        bits, ebits, mbits = map(int, match.group(1, 2, 3))
        if bits not in (ebits + mbits, ebits + mbits + 1):
            raise ValueError(
                f"{name}: {bits} bits is neither {ebits} exponent plus "
                f"{mbits} mantissa bits nor that plus a sign bit"
            )
        ieee = ebits > 4 or match.group(4) is not None
        emax = 2 ** (ebits - 1) - 1 if ieee else 2 ** (ebits - 1)
        if name.lower() == "fp8_e4m3":
            max_norm = 2**emax * 1.75
        else:
            max_norm = 2**emax * (2 - 2.0**-mbits)
        return cls(name, bits, ebits, mbits, ieee, max_norm)

    @property
    def signed(self) -> bool:
        """Whether a bit is left over for the sign."""
        return self.bits == self.ebits + self.mbits + 1

    @property
    def quant_max(self) -> float:
        return self.max_norm

    @property
    def torch_dtype(self) -> Optional[torch.dtype]:
        """The PyTorch float holding exactly this format's finite values:
        as wide, signed, with as many mantissa bits, the same smallest
        normal and the same largest value; None when none does
        (``fp8_e4m3_ieee``, whose smallest normal is twice
        ``float8_e4m3fnuz``'s)."""
        smallest_normal = 2.0 ** (2 - 2 ** (self.ebits - 1))
        for dtype in _TORCH_FLOATS:
            info = torch.finfo(dtype)
            if (
                self.signed
                and info.bits == self.bits
                and info.eps == 2.0**-self.mbits
                and info.smallest_normal == smallest_normal
                and info.max == self.max_norm
            ):
                return dtype
        return None

    def _rounded(self, values):
        if not self.signed:
            values = torch.abs(values)
        values = torch.clamp(values, -self.max_norm, self.max_norm)
        # The rounding runs in float32: bfloat16 cannot hold the halfway
        # sums it compares against.
        return quantize_to_minifloat(
            values.float(),
            self.mbits + 2,
            self.ebits,
            self.max_norm,
            round="even",
            saturate_normals=True,
        ).to(torch.bfloat16)


@dataclass(frozen=True)
class PositDtype(QuantizedDtype):
    """``posit<N>_<es>``: ``es`` exponent bits."""

    es: int

    @classmethod
    def parse(cls, name: str) -> Optional["PositDtype"]:
        match = re.fullmatch(r"posit(\d+)_(\d+)", name, re.IGNORECASE)
        if match is None:
            return None
        return cls(name, int(match.group(1)), int(match.group(2)))

    @property
    def quant_max(self) -> int:
        return (2 ** (2**self.es)) ** (self.bits - 2)

    def _rounded(self, values):
        return quantize_to_posit(values, self.bits, self.es, round_to_even=True)


@dataclass(frozen=True)
class CodebookDtype(QuantizedDtype):
    """A lookup table, ``lut<I>_to_<E>``: ``I``-bit indices (``bits``) into
    a table of ``2**I`` entries of dtype ``E``, a signed ``int<N>`` or
    ``fp<B>_e<X>m<Y>``.  A bare ``lut<I>`` keeps the entries in the model's
    own dtype.  The entries are NormalFloat's levels, snapped to the entry
    dtype's values.

    Attributes:
        entry: The entry dtype; None for a bare ``lut<I>``.
    """

    entry: Optional[QuantizedDtype]

    @classmethod
    def parse(cls, name: str) -> Optional["CodebookDtype"]:
        """Raises ValueError when the entry dtype is neither a signed
        integer nor a signed float."""
        match = re.fullmatch(r"lut(\d+)(?:_to_(\w+))?", name)
        if match is None:
            return None
        index_bits, entry_name = match.groups()
        if entry_name is None:
            return cls(name, int(index_bits), None)
        entry = IntegerDtype.parse(entry_name)
        minifloat = MinifloatDtype.parse(entry_name)
        if (entry is None or not entry.signed) and (
            minifloat is None or not minifloat.signed
        ):
            raise ValueError(
                f"{name}: a lookup table's entries are int<N> or a signed "
                f"fp<bits>_e<exponent>m<mantissa>, not {entry_name}"
            )
        if entry is None or not entry.signed:
            entry = minifloat
        return cls(name, int(index_bits), entry)

    @property
    def index_bits(self) -> int:
        """The width of an index into the table."""
        return self.bits

    @property
    def quant_max(self):
        # The entries' range, or [-1, 1] when they keep the model's dtype.
        return 1 if self.entry is None else self.entry.quant_max

    def _rounded(self, values):
        grid = None if self.entry is None else self.entry.levels(values.device)
        indices, levels = quantize_to_nf(values, self.bits, grid=grid)
        return levels[indices]


# The kinds of quantized dtype, in the order a name is tried against them.
_KINDS = (IntegerDtype, MinifloatDtype, PositDtype, CodebookDtype)
# The PyTorch floats a minifloat may hold its values in.
_TORCH_FLOATS = (
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2,
    torch.float8_e5m2fnuz,
    torch.bfloat16,
    torch.float16,
    torch.float32,
)


@functools.lru_cache(maxsize=None)
def parse_dtype(name: str) -> Union[torch.dtype, QuantizedDtype]:
    """The dtype ``name`` names: a quantized dtype (``int24``,
    ``fp8_e4m3``, ``posit8_1``, ``lut4_to_int6``), tried first, so
    ``int8`` is the quantized one; else a PyTorch dtype (``bfloat16``,
    ``float32``: an attribute of ``torch`` that is a dtype), which goes
    through no quantization.

    Raises:
        ValueError: ``name`` names neither, or a malformed minifloat or
            lookup table.
    """
    for kind in _KINDS:
        if (dtype := kind.parse(name)) is not None:
            return dtype
    value = getattr(torch, name, None)
    if isinstance(value, torch.dtype):
        return value
    raise ValueError(f"Unsupported dtype: {name}")


def stored_dtype_name(name: str) -> str:
    """The name of the dtype a value quantized to dtype ``name`` is stored
    in, as its ``meta["dtype"]`` reads: a lookup table's ``int<I>``
    indices, else ``name`` itself."""
    dtype = parse_dtype(name)
    if isinstance(dtype, CodebookDtype):
        return f"int{dtype.index_bits}"
    return name


@functools.lru_cache(maxsize=None)
def bfloat16_values(device=None) -> torch.Tensor:
    """Every bfloat16, entry ``i`` the one whose bits read ``i``: the
    identity table, which each dtype's map rounds entry by entry.  Built
    once per device and shared, so it must not be modified in place."""
    values = torch.arange(2**16, dtype=torch.int16, device=device)
    return values.view(torch.bfloat16)


@functools.lru_cache(maxsize=None)
def _quantization_map(dtype: QuantizedDtype, device) -> torch.Tensor:
    """``dtype.quantization_map(device)``, built once."""
    return dtype._rounded(bfloat16_values(device))
