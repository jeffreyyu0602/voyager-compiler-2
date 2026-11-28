"""The quantization spec-string vocabulary and its parser.

A datatype is configured with a comma-separated string —
``int8,qs=microscaling,bs=16,ax=-1,scale=fp8_e5m3``.  The first field is the
dtype; the rest are ``key=value``, where the key may be an abbreviation
(``_ABBREV_MAP``) and the value is coerced by ``_PARAMS_TYPE``.

``parse_spec_fields`` turns such a string into ``QuantizationSpec`` kwargs;
the dtype a spec names is read by ``dtypes.parse_dtype``.  The module
imports only ``dtypes``, so ``fake_quantize`` and ``quantizer.quantizer``
both read it without a cycle.
"""

import re
from enum import Enum

from voyager_compiler.quantization.dtypes import QuantizedDtype, parse_dtype

__all__ = [
    "DEFAULT_AMAX_HISTORY_LEN",
    "QScheme",
    "parse_spec_fields",
]


# How many past amaxes a per-tensor or per-channel scale is taken over.
DEFAULT_AMAX_HISTORY_LEN = 64


class QScheme(Enum):
    PER_TENSOR_SYMMETRIC = "per_tensor_symmetric"
    PER_CHANNEL_SYMMETRIC = "per_channel_symmetric"
    MICROSCALING = "microscaling"
    GROUP_WISE_AFFINE = "group_wise_affine"


_ABBREV_MAP = {
    "qmin": "quant_min",
    "qmax": "quant_max",
    "qs": "qscheme",
    "ahl": "amax_history_len",
    "ax": "ch_axis",
    "bs": "block_size",
    "pot": "power_2_scale",
    "scale": "scale_dtype",
    "othr": "outlier_threshold",
    "opct": "outlier_pct",
    "sr": "stochastic_rounding",
    "gs": "global_scale",
}


def _parse_int_or_list(value: str):
    value = value.strip()
    if value.startswith("(") and value.endswith(")"):
        parts = tuple(int(v.strip()) for v in value[1:-1].split(","))
        return parts
    return int(value)


def _parse_bool(value: str) -> bool:
    if value not in ("0", "1", "false", "true"):
        raise ValueError(f"Expected 0, 1, false or true but got '{value}'")
    return value in ("1", "true")


_PARAMS_TYPE = {
    "quant_min": float,
    "quant_max": float,
    "qscheme": QScheme,
    "amax_history_len": int,
    "ch_axis": _parse_int_or_list,
    "block_size": _parse_int_or_list,
    "power_2_scale": _parse_bool,
    "scale_dtype": str,
    "outlier_threshold": float,
    "outlier_pct": float,
    "stochastic_rounding": _parse_bool,
    "global_scale": _parse_bool,
}


def parse_spec_fields(s: str) -> dict:
    """Parse a spec string into ``QuantizationSpec`` keyword arguments.

    A qscheme implies the dtype's representable range, so ``quant_min`` /
    ``quant_max`` are filled in from it unless given, and the two amax-history
    schemes get a default history length.

    Args:
        s: e.g. ``"int8,qs=microscaling,bs=16"``.

    Returns:
        Keyword arguments for ``QuantizationSpec``.

    Raises:
        ValueError: If ``s`` is empty, a field is not ``key=value``, or the key
            is not a known parameter.
    """
    if not s:
        raise ValueError("String quantization_spec is None or empty")

    fields = re.split(r",(?![^()]*\))", s)
    params = {"dtype": fields[0]}

    for item in fields[1:]:
        if "=" not in item:
            raise ValueError(f"Expected key=value format but got '{item}'")
        key, value = item.split("=")
        key = _ABBREV_MAP.get(key, key)
        if key not in _PARAMS_TYPE:
            valid = ", ".join(_PARAMS_TYPE.keys())
            raise ValueError(f"Unknown argument '{key}'. Valid keys: {valid}")
        params[key] = _PARAMS_TYPE[key](value)

    if (qscheme := params.get("qscheme", None)) is not None:
        dtype = parse_dtype(params["dtype"])
        if not isinstance(dtype, QuantizedDtype):
            raise ValueError(f"Unsupported dtype: {params['dtype']}")
        params.setdefault("quant_min", float(dtype.quant_min))
        params.setdefault("quant_max", float(dtype.quant_max))
        if qscheme in [
            QScheme.PER_TENSOR_SYMMETRIC,
            QScheme.PER_CHANNEL_SYMMETRIC,
        ]:
            params.setdefault("amax_history_len", DEFAULT_AMAX_HISTORY_LEN)

    return params
