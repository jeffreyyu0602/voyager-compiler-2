"""Shared building blocks for the Llama design-space sweeps.

The benchmark runner (``runner.py``) drives the same compile + estimate
pipeline that ``test/test_llama_report.py`` runs, only parameterized by a
:class:`SweepConfig` instead of argparse.  The heavy lifting -- loading a model,
exporting a prefill *or* decode graph, quantizing, tiling, bufferizing, planning
memory, and estimating the schedule -- lives here so the driver stays short.

The estimate is *ideal*: no accelerator is ever run; ``estimate_schedule`` walks
the bufferized graph and returns latency (cycles) and DRAM traffic, now split
into weight / activation / KV-cache bytes.

Weight / activation precision follows the accelerator's MX formats, keyed by
bit-width:

* 16 -> BF16 (unquantized, runs on a bf16 PE array)
* 8  -> MXINT8 with a power-of-two block scale (the baseline)
* 4  -> MXFP4 (``fp4_e2m1`` element, ``fp8_e5m3`` block scale)

The MX group (block) size is not a free knob -- it must match the PE array, so
``group = max(pe)``.

Decode over a quantized KV cache runs it split (``split_kv_cache``): the main
cache holds whole chunks of ``group`` positions, a full-precision residual holds
the chunk being filled, and the residual halves of the attention stay
unquantized.  ``quant_folding`` bakes the main cache in the format its read is
quantized to and quantizes each chunk as it completes; ``kv_bits`` picks that
format:

* 16    -> the cache takes the attention matmuls' operand spec, i.e.
  ``act_bits``' MX format; at ``act_bits`` 16 it is bf16 and stays whole
* 4 / 2 -> KIVI: ``_annotate_kv_cache`` annotates the read ``uint4`` / ``uint2``
  ``group_wise_affine``, keys grouped along the sequence and values along the
  head dim, scale and zero point in ``fp8_e4m3``

The attention matmuls re-encode a KIVI cache to ``act_bits``' MX format in
square ``group`` x ``group`` blocks, which keep the re-encode's scale constant
across each key and each value group (``build_quantizer``).  Prefill has no
persistent cache, so ``kv_bits`` does not apply to it.
"""

import argparse
import json
import functools
import multiprocessing
import operator
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from typing import (
    Optional,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)
from unittest.mock import patch

import torch
import torch.fx.experimental.proxy_tensor as proxy_tensor
from datasets import load_dataset
from torch._export.utils import _disable_aten_to_metadata_assertions
from transformers import (
    AutoConfig,
    AutoTokenizer,
    GenerationConfig,
    masking_utils,
)
from transformers.integrations.executorch import (
    convert_and_export_with_cache,
)

from voyager_compiler import (
    Program,
    QuantizationSpec,
    Stage,
    export_model,
    fuse_kernels,
    get_default_quantizer,
    match_and_fuse_rms_norm,
    pipeline,
    quantizes_kv_cache,
    split_kv_cache,
)
from voyager_compiler.codegen import main_cache_reads
from voyager_compiler.codegen.aten_classifier import is_compute_op
from voyager_compiler.estimator import (
    estimate_schedule,
    kernel_rows,
    load_calibration,
    write_excel_report,
    write_perfetto,
)
from voyager_compiler.codegen.emit import print_bufferized_graph
from voyager_compiler.codegen.tiling import (
    DEFAULT_RUNTIME_TOLERANCE,
    build_tiler,
)
from voyager_compiler.hardware_config import AcceleratorConfig
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.quantization.fake_quantize import (
    FakeQuantizeBase,
    MXFakeQuantize,
)
from voyager_compiler.shape_prop import ShapeProp, fake_like

# The causal-LM family the sweep shares its defaults and model loading with.
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../scripts")
)
from models.clm import (  # noqa: E402
    DECODE_MAX_GEN,
    DEFAULT_MODEL,
    ROTARY_SCOPE,
    auto_model_class,
)
from quantization_configs import set_residual_attention_qconfig  # noqa: E402

try:
    # torchao helper the KIVI 2-bit KV path annotates cache buffers with.
    # (Lived in torch.ao.quantization.quantizer.utils before torch 2.12.)
    from torchao.quantization.pt2e.quantizer.utils import (
        annotate_output_qspec as _annotate_output_qspec,
    )
except ImportError:  # pragma: no cover - older torch layout
    _annotate_output_qspec = None

# Since torch 2.9 a `cond` over a buffer-mutating body is rejected as
# "training with in-place input or buffer mutations" unless grad is off.
torch.set_grad_enabled(False)

# -- baseline design point (spec §1), matching test_llama_report.py -------
# ``scratchpad_size`` is the whole on-chip L2 SRAM and ``num_banks`` the banks
# it divides into; double buffering spends two of those banks per buffer rather
# than changing either number.
BASELINE_SCRATCHPAD_SIZE = 2 * 1024 * 1024
BASELINE_NUM_BANKS = 16
BASELINE_PE = (64, 64)
# PE-array columns per lane of the vector unit's reducer in the MXNF4 build,
# which defines REDUCER_WIDTH as OC_DIMENSION / 2
# (``src/ArchitectureParams.h``); every other build's reducer is as wide as
# the vector unit.
MXNF4_COLUMNS_PER_REDUCER_LANE = 2
BASELINE_FREQUENCY_GHZ = 1.0
BASELINE_DRAM_BANDWIDTH_GBS = 64.0
BASELINE_DRAM_ACCESS_LATENCY_NS = 100.0
BASELINE_PROMPT_LEN = 1024


# -------------------------------------------------------------------------
# Design point
# -------------------------------------------------------------------------
@dataclass
class SweepConfig:
    """One point in the design space.

    ``mode`` selects the graph shape: ``"prefill"`` feeds the whole model an
    ``input_ids`` of length ``prompt_len`` (``use_cache=False``); ``"decode"``
    measures one token over a cache of ``kv_len`` entries, split into a main
    cache and a residual only when it is stored quantized.  ``weight_bits``
    and ``act_bits`` are each one of {16, 8, 4}; ``kv_bits`` is 16, where the
    cache follows ``act_bits``, or a KIVI width, 4 or 2.

    ``pipelined`` is the lowering switch: off, it single-buffers every L2
    tile (no prefetch overlap).  ``bool_mask`` stores prefill's causal mask
    as int1, the way ``compile_model --quantize_attention_mask`` does:
    eager's mask tensor, or under sdpa the flash-attention kernel's own
    causal table; decode rebuilds its mask every step and keeps bf16.
    ``double_buffered_accum_buffer`` gives the PE array a second accumulator
    bank to park a finished output tile in while it drains.

    ``calibration`` names a filled-in RTL calibration form (see
    ``write_calibration_form``) whose measured kernel cycles price the
    compute ops; ``calibration_rows_dir`` makes each point dump its kernel
    rows there, the input for writing such a form.  ``full_walk`` makes the
    estimator walk every loop iteration instead of folding steady states;
    the totals are the same either way."""

    model_id: str = DEFAULT_MODEL
    mode: str = "prefill"  # "prefill" | "decode"
    prompt_len: int = BASELINE_PROMPT_LEN
    kv_len: int = BASELINE_PROMPT_LEN  # decode: prepopulated KV length
    batch: int = 1

    weight_bits: int = 8
    act_bits: int = 8
    kv_bits: int = 16

    pe: Tuple[int, int] = BASELINE_PE
    scratchpad_size: int = BASELINE_SCRATCHPAD_SIZE
    num_banks: int = BASELINE_NUM_BANKS
    bank_width: Optional[int] = None
    double_buffered_accum_buffer: bool = True
    frequency_ghz: float = BASELINE_FREQUENCY_GHZ
    dram_bandwidth_gbs: float = BASELINE_DRAM_BANDWIDTH_GBS
    dram_access_latency_ns: float = BASELINE_DRAM_ACCESS_LATENCY_NS
    # A DRAMSim3 .ini: the estimator prices every DMA with it.
    dram_sim: Optional[str] = None

    attn_implementation: str = "eager"
    pipelined: bool = True
    bool_mask: bool = field(kw_only=True)
    num_layers_override: Optional[int] = None

    runtime_tolerance: float = DEFAULT_RUNTIME_TOLERANCE
    dump_dir: Optional[str] = None
    calibration: Optional[str] = None
    calibration_rows_dir: Optional[str] = None
    full_walk: bool = False

    @property
    def acc_config(self) -> AcceleratorConfig:
        """The accelerator description this sweep point compiles for.  Under
        ``pipelined`` L2 is double-buffered, so a buffer occupies two of
        ``num_banks`` banks rather than one.  Its reducer is the one of the
        build its weights' ``dtype_spec`` runs on (``reducer_lanes``)."""
        return AcceleratorConfig(
            vector_unit_dtype=DTYPE,
            accumulation_dtype=str(DTYPE).removeprefix("torch."),
            matrix_input_dtypes=self.matrix_input_dtypes,
            pe_array_size=self.pe,
            reducer_lanes=reducer_lanes(
                self.pe, dtype_spec(self.weight_bits, self.group)
            ),
            scratchpad_size=self.scratchpad_size,
            scratchpad_banks=self.num_banks,
            scratchpad_word_bytes=(
                self.bank_width
                if self.bank_width is not None
                else self.pe[1] * self.act_bits // 8
            ),
            input_buffer_size=1024,
            weight_buffer_size=1024,
            accum_buffer_size=1024,
            double_buffered_accum_buffer=self.double_buffered_accum_buffer,
            double_buffered_l2=self.pipelined,
            dram_size=64.0,
            dram_bandwidth=self.dram_bandwidth_gbs,
            dram_access_latency=self.dram_access_latency_ns,
            dram_sim=self.dram_sim,
            frequency=self.frequency_ghz,
        )

    @property
    def matrix_input_dtypes(self) -> Tuple[str, ...]:
        """The dtypes this point's matrix unit takes its inputs in: its
        weights' and activations' formats (``dtype_spec``), bf16 where
        either is left unquantized."""
        specs = (
            dtype_spec(bits, self.group)
            for bits in (self.act_bits, self.weight_bits)
        )
        names = (
            (
                str(DTYPE).removeprefix("torch.")
                if spec is None
                else spec.split(",")[0]
            )
            for spec in specs
        )
        return tuple(dict.fromkeys(names))

    @property
    def group(self) -> int:
        """MX block size -- pinned to the PE array."""
        return max(self.pe)

    @classmethod
    def baseline(cls, **overrides) -> "SweepConfig":
        return replace(cls(bool_mask=True), **overrides)


def add_config_args(parser: argparse.ArgumentParser, defaults=None, exclude=()):
    """Add a ``--field-name`` flag for every SweepConfig field, defaulting to
    ``SweepConfig.baseline()``'s value (or ``defaults``'s).  Bools become
    ``--x/--no-x``; ``pe`` takes two ints.  ``exclude`` names fields a script
    defines itself (e.g. a ``--mode`` with a ``both`` option); sweep scripts
    add extra flags on top."""
    base = defaults or SweepConfig.baseline()
    hints = get_type_hints(SweepConfig)
    for f in fields(SweepConfig):
        if f.name in exclude or f.name in NON_DESIGN_FIELDS:
            continue
        typ = hints[f.name]
        if get_origin(typ) is Union:  # Optional[T] -> T
            typ = next(a for a in get_args(typ) if a is not type(None))
        flag = "--" + f.name.replace("_", "-")
        default = getattr(base, f.name)
        if typ is bool:
            parser.add_argument(
                flag,
                dest=f.name,
                default=default,
                action=argparse.BooleanOptionalAction,
            )
        elif get_origin(typ) is tuple:
            parser.add_argument(
                flag,
                dest=f.name,
                type=int,
                nargs=len(get_args(typ)),
                default=default,
            )
        else:
            parser.add_argument(flag, dest=f.name, type=typ, default=default)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Estimate via run_design_point_fast: compile two small layer "
        "counts and extrapolate, instead of the full model.",
    )
    parser.add_argument(
        "--probe-layers",
        dest="probe_layers",
        type=int,
        nargs=2,
        default=list(LAYER_PROBE),
        help="Layer counts the --fast path compiles and extrapolates from.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Run this many design points in parallel (1 = serial).",
    )
    parser.add_argument(
        "--threads-per-job",
        dest="threads_per_job",
        type=int,
        default=None,
        help="Torch threads per parallel job (default: cores // jobs).",
    )
    parser.add_argument(
        "--log-dir",
        dest="log_dir",
        default=None,
        help="Directory for per-point logs when --jobs > 1.",
    )
    return parser


def config_from_args(args, **overrides) -> "SweepConfig":
    """Build a SweepConfig from parsed args; ``overrides`` win."""
    names = {f.name for f in fields(SweepConfig)}
    kw = {k: v for k, v in vars(args).items() if k in names}
    kw["dump_dir"] = os.path.join(args.log_dir or args.out, "graphs")
    kw.update(overrides)
    if isinstance(kw.get("pe"), list):
        kw["pe"] = tuple(kw["pe"])
    return SweepConfig(**kw)


# -------------------------------------------------------------------------
# Precision -> dtype-string mapping
# -------------------------------------------------------------------------
# The dtype a sweep's model is loaded in and its accelerator's vector unit
# computes in.
DTYPE = torch.bfloat16


def reducer_lanes(pe, weight_spec) -> Optional[int]:
    """The reducer lanes of the build a point whose weights are
    ``weight_spec`` runs on, a ``pe`` array: halved on the MXNF4 build
    (4-bit lookup-table codes, ``lut4``), ``None`` (the vector unit's
    width) on any other."""
    if weight_spec is None or not weight_spec.startswith("lut4"):
        return None
    return pe[1] // MXNF4_COLUMNS_PER_REDUCER_LANE


def dtype_spec(bits: int, group: int) -> Optional[str]:
    """The MXU element format for a weight/activation operand at ``bits``.
    Returns ``None`` for 16-bit (bf16, left unquantized)."""
    if bits == 16:
        return None
    if bits == 8:
        return f"int8,qs=microscaling,bs={group},pot=1"
    if bits == 4:
        return f"fp4_e2m1,qs=microscaling,bs={group},scale=fp8_e5m3"
    raise ValueError(f"unsupported weight/activation bits: {bits}")


def _kv_cache_spec(bits: int, group: int, role: str) -> str:
    """The KIVI dtype string for one main KV cache at ``bits``.

    KIVI quantizes the ``(N, H, S, D)`` cache group-wise affine: keys per
    channel, in groups along the sequence (``ax=-2``), and values per token,
    in groups along the head dim (``ax=-1``).  Scale and zero point are both
    stored as ``fp8_e4m3``.

    Args:
        bits: Entry width of the stored cache, 4 or 2.
        group: Entries per affine group.
        role: ``"key"`` or ``"value"``.

    Returns:
        The spec string that quantizes that cache.

    Raises:
        ValueError: ``bits`` is not a KIVI width.
    """
    ax = -2 if role == "key" else -1
    if bits == 4:
        return f"uint4,qs=group_wise_affine,bs={group},ax={ax},scale=fp8_e4m3"
    if bits == 2:
        return f"uint2,qs=group_wise_affine,bs={group},ax={ax},scale=fp8_e4m3"
    raise ValueError(f"unsupported kv bits: {bits}")


NON_DESIGN_FIELDS = ("dump_dir", "calibration_rows_dir")
_UNUSED_BY_MODE = {"prefill": "kv_len", "decode": "prompt_len"}
_PROBE_FIELDS = ("num_layers_override",)


def _cfg_value(name: str, value) -> str:
    """One field as a filename fragment: readable where ``str`` is not."""
    if name == "pe":
        return "x".join(str(v) for v in value)
    if name == "model_id":
        return value.split("/")[-1]
    return str(value)


def _cfg_stem(cfg: SweepConfig) -> str:
    """``cfg`` as a filename: the axes it is swept along, then its mode
    (``kv_len-4096_decode``); ``baseline`` where no axis moved."""
    base = SweepConfig.baseline()
    skip = {*NON_DESIGN_FIELDS, "mode", _UNUSED_BY_MODE.get(cfg.mode)}
    diff = [
        (f.name, f"{f.name}-{_cfg_value(f.name, getattr(cfg, f.name))}")
        for f in fields(SweepConfig)
        if f.name not in skip and getattr(cfg, f.name) != getattr(base, f.name)
    ]
    swept = [s for name, s in diff if name not in _PROBE_FIELDS]
    probe = [s for name, s in diff if name in _PROBE_FIELDS]
    parts = [*(swept or ["baseline"]), cfg.mode, *probe]
    return re.sub(r"[^\w.-]+", "_", "_".join(parts))


def build_quantizer(cfg: SweepConfig, split: bool):
    """A quantizer for ``cfg``'s weight / activation precision.

    Weights and activations are microscaling at 8 / 4 bits and unquantized
    bf16 at 16.  The rotary embedding's matmul is exempted by the scope
    ``cfg.mode``'s export records for it.  Over a split KV cache the residual
    halves of the attention stay unquantized, and over a KIVI cache the main
    halves take their cache operand in square ``group`` x ``group`` blocks
    of ``act_bits``' format.  The cache's stored format is not set here:
    ``_annotate_kv_cache`` annotates its read.

    Args:
        cfg: The design point.
        split: Whether the decode graph's KV caches are split
            (``split_kv_cache``).

    Returns:
        The configured quantizer.
    """
    group = cfg.group
    quantizer = get_default_quantizer(
        input_activation=dtype_spec(cfg.act_bits, group),
        weight=dtype_spec(cfg.weight_bits, group),
    )
    quantizer.set_module_name_object_type_order(
        ROTARY_SCOPE,
        torch.ops.aten.matmul.default,
        0,
        None,
    )
    if split:
        set_residual_attention_qconfig(quantizer)
        if cfg.kv_bits != 16 and cfg.act_bits != 16:
            # A KIVI cache is decoded and re-encoded to the matmul's MX format
            # in one fused dequantize, which needs the MX scale constant across
            # each affine group.  Square blocks on the main halves' cache
            # operand (orders 0 and 2) cover both the keys' groups along the
            # sequence and the values' along the head dim.  A bf16 attention
            # has no re-encode.
            default = quantizer.object_type_config[
                torch.ops.aten.matmul.default
            ]
            cache = replace(default.weight, ch_axis=(-2, -1))
            main = replace(default, weight=cache)
            for order in (0, 2):
                quantizer.set_module_name_object_type_order(
                    "self_attn", torch.ops.aten.matmul.default, order, main
                )
    return quantizer


# -------------------------------------------------------------------------
# Model / graph builders
# -------------------------------------------------------------------------
def _load_model(cfg: SweepConfig):
    """Load ``cfg.model_id``, truncated to ``cfg.num_layers_override`` decoder
    layers when set.  A vision-language checkpoint registers only under the
    image-text-to-text auto class, and is driven text-only."""
    config = AutoConfig.from_pretrained(cfg.model_id)
    if cfg.num_layers_override is not None:
        config.get_text_config().num_hidden_layers = cfg.num_layers_override
    return (
        auto_model_class(config)
        .from_pretrained(
            cfg.model_id,
            config=config,
            torch_dtype=DTYPE,
            attn_implementation=cfg.attn_implementation,
        )
        .eval()
    )


def _prompt_ids(cfg: SweepConfig, tokenizer, length: int):
    test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    encodings = tokenizer("\n\n".join(test["text"]), return_tensors="pt")
    ids = encodings.input_ids[:, :length]
    if cfg.batch > 1:
        ids = ids.repeat(cfg.batch, 1)
    return ids


@contextmanager
def _sdpa_is_causal():
    """Export sdpa attention with ``is_causal`` instead of a materialized
    causal mask.  transformers builds the mask whenever it is tracing: it
    refuses the ``is_causal`` skip, since a baked-in flag would be wrong for
    a variable-length graph, and it cannot run the check that the batch
    holds no packed sequences.  A fixed-length, single-sequence prefill
    export wants the flag and has no packing."""

    def skip(padding_mask, query_length, kv_length, *args, **kwargs):
        return query_length == kv_length and (
            padding_mask is None or bool(padding_mask.all())
        )

    with (
        patch.object(masking_utils, "_ignore_causal_mask_sdpa", skip),
        patch.object(
            masking_utils, "find_packed_sequence_indices", lambda ids: None
        ),
    ):
        yield


def build_prefill(cfg: SweepConfig):
    """Export a prefill graph: the whole ``AutoModelForCausalLM`` fed
    ``input_ids`` of shape ``(batch, prompt_len)`` with ``use_cache=False``.
    Under ``attn_implementation="sdpa"`` the attention runs ``is_causal``
    with no mask tensor, so the flash-attention kernel skips the fully
    masked tiles.

    ``logits_to_keep=1`` keeps only the last position's logits -- all that
    generation reads.  The graph then slices the hidden states before
    ``lm_head``, so the vocabulary projection lowers as a matrix-vector product
    instead of a GEMM over every position, which both drops the discarded
    logit rows and removes the weight re-fetch that tiling the rows forces.
    A full-sequence objective (training, perplexity) needs every position and
    must not export this way.

    Returns ``(model, stage)`` -- the model and its prefill ``Stage``."""
    model = _load_model(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    input_ids = _prompt_ids(cfg, tokenizer, cfg.prompt_len)
    example_kwargs = {
        "return_dict": False,
        "use_cache": False,
        "logits_to_keep": 1,
    }
    exporter = export_model
    if cfg.attn_implementation == "sdpa":
        exporter = _export_causal
    return model, Stage(model, (input_ids,), example_kwargs, exporter=exporter)


def _export_causal(module, args, kwargs, *, dynamic_shapes):
    """``export_model`` with sdpa running ``is_causal``
    (``_sdpa_is_causal``)."""
    with _sdpa_is_causal():
        return export_model(module, args, kwargs, dynamic_shapes=dynamic_shapes)


def build_decode(cfg: SweepConfig):
    """Export a single decode step over a KV cache of length ``kv_len``: the
    whole model -- embeddings, every layer, final norm, lm_head -- via HF's
    ``convert_and_export_with_cache``, its caches whole (``_frontend``
    splits a quantized one).  The cache holds the ``kv_len`` context plus
    ``DECODE_MAX_GEN`` generation slots, rounded up to the MX ``block_size``
    (= ``cfg.group``) so the KV tensors stay block-aligned and need no
    attention padding.  The decode token is at ``cache_position =
    [kv_len]``.  Contents don't affect the estimate, only shapes.

    Returns ``(model, stage)`` -- the model and its decode ``Stage``."""
    model = _load_model(cfg)
    block = cfg.group
    # context + generation budget, rounded up to a block_size multiple.
    raw = cfg.kv_len + DECODE_MAX_GEN
    max_cache_len = -(-raw // block) * block
    model.generation_config = GenerationConfig(
        use_cache=True,
        cache_implementation="static",
        cache_config={
            "batch_size": cfg.batch,
            "max_cache_len": max_cache_len,
        },
    )
    input_ids = torch.ones((cfg.batch, 1), dtype=torch.long)
    cache_position = torch.tensor([cfg.kv_len], dtype=torch.long)
    example_kwargs = {"input_ids": input_ids, "cache_position": cache_position}
    return model, Stage(model, (), example_kwargs, exporter=_export_with_cache)


def _export_with_cache(module, args, kwargs, *, dynamic_shapes):
    """One decode step of ``module`` over its static cache, exported by
    Hugging Face's ``convert_and_export_with_cache`` at the example
    ``input_ids`` and ``cache_position`` of ``kwargs``.  The step is
    exported at static shapes: ``args`` and ``dynamic_shapes`` are taken
    for the exporter's signature only."""
    # Strict export bakes in aten._assert_tensor_metadata guards (e.g. the
    # attention softmax's dtype=float32); ``remove_fp32_casts`` later
    # rewrites that softmax to bf16, so those stale guards must be
    # suppressed at export.
    with _disable_aten_to_metadata_assertions():
        exported = convert_and_export_with_cache(
            module,
            example_input_ids=kwargs["input_ids"],
            example_cache_position=kwargs["cache_position"],
        )
    return exported.module()


def _annotate_kv_cache(gm, cfg: SweepConfig) -> int:
    """Annotate each main KV cache's read into the attention with
    ``cfg.kv_bits``' KIVI spec (keys per-channel, values per-token), so
    ``quant_folding`` bakes the cache quantized and quantizes each chunk on
    its fold.  The residual buffers, and the fold's own handle on the cache,
    are left alone.  A no-op for 16-bit KV.  Raises if the graph names the
    cache buffers unexpectedly so a mismatch surfaces loudly."""
    if cfg.kv_bits == 16:
        return 0
    if _annotate_output_qspec is None:
        raise RuntimeError("torch.ao _annotate_output_qspec unavailable")
    key_qspec = QuantizationSpec.from_str(
        _kv_cache_spec(cfg.kv_bits, cfg.group, "key")
    )
    value_qspec = QuantizationSpec.from_str(
        _kv_cache_spec(cfg.kv_bits, cfg.group, "value")
    )
    reads, _ = main_cache_reads(gm)
    if not reads:
        raise RuntimeError(
            "KV quant: no main KV cache read found (kv_caches) -- "
            "inspect the exported decode graph"
        )
    for node, kind in reads:
        _annotate_output_qspec(
            node, key_qspec if kind == "key" else value_qspec
        )
    return len(reads)


# -------------------------------------------------------------------------
# The compile + estimate pipeline
# -------------------------------------------------------------------------
@dataclass
class Metrics:
    """The result of estimating one graph -- a whole design point or a single
    operator block.

    A whole-graph run leaves the runtime-breakdown fields
    (``compute / memory / overlap / stall``) and the block identity
    (``name / count``) at their defaults; the per-module path fills them,
    because it holds the ``ScheduleResult`` and computes ``_time_split`` while a
    whole-graph run keeps only the summary scalars."""

    total_latency: int
    dram_read_bytes: int
    dram_write_bytes: int
    dram_weight_bytes: int
    dram_activation_bytes: int
    dram_kv_bytes: int
    scratchpad_bytes: int
    num_layers: int
    num_params: int
    # Under --dram-sim: DRAMSim3's DRAM energy (access + refresh + standby),
    # and the analytic DRAM formula's latency for the same compiled graph.
    dram_energy_pj: float = 0.0
    analytic_latency: int = 0
    # The cycles the host CPU spends computing the ops no accelerator unit
    # computes (``ScheduleResult.cpu_latency``); the rest of
    # ``total_latency`` is the accelerator's (``accelerator_latency``).
    cpu_latency: int = 0
    # Runtime breakdown (per-module only): a schedule's makespan split into
    # compute-bound / memory-bound / overlapped / stalled cycles.
    compute: int = 0
    memory: int = 0
    overlap: int = 0
    stall: int = 0
    # Block identity (per-module only): the block's name and how many times it
    # runs in the whole model.
    name: str = ""
    count: int = 1

    @property
    def accelerator_latency(self) -> int:
        """``total_latency`` less the host CPU's own ops."""
        return self.total_latency - self.cpu_latency

    @property
    def dram_total_bytes(self) -> int:
        return self.dram_read_bytes + self.dram_write_bytes


def _scale(m: "Metrics", count: int) -> "Metrics":
    """Scale a per-block estimate to its whole-model contribution: multiply the
    *additive* metrics (latency, DRAM bytes, the runtime breakdown) by ``count``
    -- how many times the block runs -- and record ``count``.  ``scratchpad`` is
    a peak, not a sum, so it (and the model-shape fields) is left as-is, the
    same way ``run_design_point_fast`` extrapolates latency/DRAM but takes
    scratchpad as-is."""
    return replace(
        m,
        total_latency=m.total_latency * count,
        cpu_latency=m.cpu_latency * count,
        dram_read_bytes=m.dram_read_bytes * count,
        dram_write_bytes=m.dram_write_bytes * count,
        dram_weight_bytes=m.dram_weight_bytes * count,
        dram_activation_bytes=m.dram_activation_bytes * count,
        dram_kv_bytes=m.dram_kv_bytes * count,
        dram_energy_pj=m.dram_energy_pj * count,
        analytic_latency=m.analytic_latency * count,
        compute=m.compute * count,
        memory=m.memory * count,
        overlap=m.overlap * count,
        stall=m.stall * count,
        count=count,
    )


MASK_QSPEC = "int1,qs=per_tensor_symmetric,qmax=1"


def _annotate_attention_mask(gm) -> int:
    """Annotate prefill's causal mask int1, as ``scripts/models/clm.py``
    does: the HF export builds the mask in-graph as a ``where`` that the
    attention scores' ``add`` reads, and ``convert_pt2e`` then leaves an int1
    constant plus its dequantize.  Returns how many masks were annotated;
    raises if the graph has none."""
    qspec = QuantizationSpec.from_str(MASK_QSPEC)
    masks = [
        n
        for n in gm.graph.nodes
        if n.target is torch.ops.aten.where.ScalarOther
        and any(u.target is torch.ops.aten.add.Tensor for u in n.users)
    ]
    if not masks:
        raise RuntimeError("no causal-mask where node feeds an add")
    for mask in masks:
        _annotate_output_qspec(mask, qspec)
    return len(masks)


def _calibrate(gm, example_args, example_kwargs, mask_dtype):
    """Run the two calibration passes.  The mask's per-tensor observer is fed
    the two values the constant mask holds, ``0`` and ``mask_dtype``'s
    minimum, and then disabled.  When no other observer records state, the
    passes run node by node through ``ShapeProp``, whose large results stay
    fake, so a long prefill never materializes its attention scores; any
    other observer keeps the real forward passes."""
    modules = dict(gm.named_modules())
    real = False
    for node in gm.graph.nodes:
        if node.op != "call_module":
            continue
        fq = modules[node.target]
        if not isinstance(fq, FakeQuantizeBase):
            continue
        # Microscaling computes its block scales per call: nothing to record.
        if isinstance(fq, MXFakeQuantize) and fq.outlier_pct is None:
            continue
        if node.args[0].target is torch.ops.aten.where.ScalarOther:
            edge = torch.tensor([0.0, torch.finfo(mask_dtype).min])
            for _ in range(2):
                fq(edge)
            fq.disable_observer()
            continue
        real = True
    flat_args, _ = torch.utils._pytree.tree_flatten(
        (example_args, example_kwargs)
    )
    for _ in range(2):
        if real:
            gm(*example_args, **example_kwargs)
        else:
            ShapeProp(gm).propagate(*map(fake_like, flat_args))


def _frontend(cfg: SweepConfig):
    """Export -> quantize -> transform for ``cfg``.  Returns ``(program,
    name, model)``: the transformed ``Program``, the name of its one stage
    (``cfg.mode``) and the eager model, which both the whole-graph and the
    per-module paths compile."""
    is_decode = cfg.mode == "decode"
    if is_decode:
        model, stage = build_decode(cfg)
    else:
        model, stage = build_prefill(cfg)
    name = cfg.mode
    # The quantizer depends on whether the exported cache is split; the
    # rewrite, which sees the export, builds it.
    quantizers = {}

    def rewrite(gm, _):
        # Only a cache stored quantized -- KIVI's, or one the attention
        # matmuls read in their MX format -- is split into chunks and a
        # residual.
        split = is_decode and (
            cfg.kv_bits != 16
            or quantizes_kv_cache(gm, build_quantizer(cfg, split=False))
        )
        if split:
            split_kv_cache(gm, cfg.group, cfg.kv_len)

        # get_decoder() is the text decoder, wherever the model nests it.
        layernorm = model.get_decoder().layers[0].input_layernorm
        seq = 1 if is_decode else 128
        example_input = torch.randn(
            1, seq, layernorm.weight.shape[-1], dtype=model.dtype
        )
        match_and_fuse_rms_norm(gm, layernorm, (example_input,))

        # KV-cache precision is applied by annotating the cache reads
        # (KIVI); it only exists in decode.  Prefill has no persistent
        # cache, so kv_bits is not applicable there.  sdpa prefill has no
        # mask tensor to annotate.
        if is_decode:
            _annotate_kv_cache(gm, cfg)
        elif cfg.bool_mask and cfg.attn_implementation != "sdpa":
            _annotate_attention_mask(gm)
        quantizers[name] = build_quantizer(cfg, split)

    program = Program(
        model,
        quantizers,
        {name: stage},
        rewrite=rewrite,
        config=cfg.acc_config,
    )
    _calibrate(program.graphs[name], stage.args, stage.kwargs, model.dtype)
    program.convert()
    program.transform(
        conv2d_layout="NHWC,HWIO->NHWC",
        gemm_layout="xc,ck->xk",
        keep_fp32=False,
    )
    return program, name, model


def _compile_options(cfg: SweepConfig) -> dict:
    """The ``compile()`` arguments every compile of ``cfg`` takes beside its
    config.  It dumps no tensors and skips the race check: both run every
    step of the program in the interpreter, which a sweep's long contexts
    and full models cannot afford, and the estimate reads neither."""
    return {
        "dump_tensors": False,
        "runtime_tolerance": cfg.runtime_tolerance,
        "bool_mask": cfg.bool_mask,
        "check_sync": False,
    }


@contextmanager
def _output_dir(dump_dir, name):
    """The directory a compile writes its files to: ``<dump_dir>/<name>``,
    kept; with no ``dump_dir``, a temporary one removed afterwards."""
    if dump_dir is None:
        with tempfile.TemporaryDirectory() as path:
            yield path
        return
    path = os.path.join(dump_dir, name)
    os.makedirs(path, exist_ok=True)
    yield path


def _compile(cfg: SweepConfig):
    """Front end + ``compile()`` for ``cfg``.  Returns ``(gm, model,
    plan)`` ready for ``estimate_schedule``: the bufferized, synchronized
    graph, the eager model and the memory plan.  With ``dump_dir`` set,
    the compile's files (the compute graph, ``kernels.txt``, ``model.txt``
    and the rest) go to ``<dump_dir>/<stem>/``, beside
    ``<stem>.bufferized.txt``, the bufferized graph -- the emitted program,
    nests and fused passes annotated with their memory spaces."""
    program, name, model = _frontend(cfg)
    stem = _cfg_stem(cfg)
    with _output_dir(cfg.dump_dir, stem) as out:
        program.compile({name: out}, output_file=stem, **_compile_options(cfg))
        gm = program.graphs[name]
        if cfg.dump_dir is not None:
            path = os.path.join(out, stem + ".bufferized.txt")
            with open(path, "w") as f:
                f.write(print_bufferized_graph(gm, to_string=True))
    return gm, model, gm.meta["memory_plan"]


def _num_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


@functools.lru_cache(maxsize=None)
def _calibration(path):
    """The RTL calibration at ``path``, loaded once per process."""
    return load_calibration(path) if path else None


def point_label(cfg: SweepConfig) -> str:
    """The design point a config describes, without its layer count, so a
    ``--fast`` run's two probes name the same point."""
    length = cfg.prompt_len if cfg.mode == "prefill" else cfg.kv_len
    return f"{cfg.mode} {length}"


def _dump_kernel_rows(cfg: SweepConfig, result) -> None:
    """Write the point's kernel rows (the calibration form's input) as JSON
    under ``cfg.calibration_rows_dir``."""
    os.makedirs(cfg.calibration_rows_dir, exist_ok=True)
    label = point_label(cfg)
    stem = re.sub(r"[^\w.-]+", "_", label) + f"_L{cfg.num_layers_override}"
    path = os.path.join(cfg.calibration_rows_dir, f"{stem}.json")
    with open(path, "w") as f:
        json.dump(
            {"point": label, "rows": [asdict(r) for r in kernel_rows(result)]},
            f,
        )


def _dram_energy_pj(result) -> float:
    """A schedule's DRAMSim3 DRAM energy, 0 without ``--dram-sim``."""
    if result.dram is None:
        return 0.0
    return sum(result.dram_run_energy_pj().values())


def run_design_point(cfg: SweepConfig) -> Metrics:
    """Compile ``cfg`` and return its ideal latency + DRAM traffic, priced by
    ``cfg.calibration`` when one is given."""
    gm, model, plan = _compile(cfg)
    r = estimate_schedule(
        gm,
        cfg.acc_config,
        full_walk=cfg.full_walk,
        calibration=_calibration(cfg.calibration),
    )
    if cfg.calibration_rows_dir is not None:
        _dump_kernel_rows(cfg, r)
    analytic = 0
    if cfg.dram_sim is not None:
        analytic = estimate_schedule(
            gm,
            replace(cfg.acc_config, dram_sim=None),
            full_walk=cfg.full_walk,
            calibration=_calibration(cfg.calibration),
        ).total_latency
    return Metrics(
        dram_energy_pj=_dram_energy_pj(r),
        analytic_latency=analytic,
        total_latency=r.total_latency,
        cpu_latency=r.cpu_latency,
        dram_read_bytes=r.dram_read_bytes,
        dram_write_bytes=r.dram_write_bytes,
        dram_weight_bytes=r.dram_weight_bytes,
        dram_activation_bytes=r.dram_activation_bytes,
        dram_kv_bytes=r.dram_kv_bytes,
        scratchpad_bytes=plan.scratchpad_bytes,
        num_layers=model.config.get_text_config().num_hidden_layers,
        num_params=_num_params(model),
    )


LAYER_PROBE = (1, 2)


def run_design_point_fast(
    cfg: SweepConfig, probe_layers: Tuple[int, int] = LAYER_PROBE
) -> Metrics:
    """Compile two small layer counts and linearly extrapolate each metric to
    the real ``num_hidden_layers`` (scratchpad, flat in layers, is taken as-is).
    """
    k1, k2 = probe_layers
    if not 0 < k1 < k2:
        raise ValueError(
            f"probe_layers must satisfy 0 < k1 < k2, got {probe_layers}"
        )
    config = AutoConfig.from_pretrained(cfg.model_id)
    n = config.get_text_config().num_hidden_layers
    m1 = run_design_point(replace(cfg, num_layers_override=k1))
    m2 = run_design_point(replace(cfg, num_layers_override=k2))

    def extrap(x1: int, x2: int) -> int:
        return round(x1 + (n - k1) * (x2 - x1) / (k2 - k1))

    return Metrics(
        total_latency=extrap(m1.total_latency, m2.total_latency),
        cpu_latency=extrap(m1.cpu_latency, m2.cpu_latency),
        dram_read_bytes=extrap(m1.dram_read_bytes, m2.dram_read_bytes),
        dram_write_bytes=extrap(m1.dram_write_bytes, m2.dram_write_bytes),
        dram_weight_bytes=extrap(m1.dram_weight_bytes, m2.dram_weight_bytes),
        dram_activation_bytes=extrap(
            m1.dram_activation_bytes, m2.dram_activation_bytes
        ),
        dram_kv_bytes=extrap(m1.dram_kv_bytes, m2.dram_kv_bytes),
        dram_energy_pj=extrap(m1.dram_energy_pj, m2.dram_energy_pj),
        analytic_latency=extrap(m1.analytic_latency, m2.analytic_latency),
        scratchpad_bytes=m2.scratchpad_bytes,
        num_layers=n,
        num_params=extrap(m1.num_params, m2.num_params),
    )


def safe_run(
    cfg: SweepConfig, label: str, fast=False, probe_layers=LAYER_PROBE
) -> Optional[Metrics]:
    """Run one design point; on any failure print ``[error]`` and the
    traceback and return ``None``, so the other points of the sweep still run
    and the caller can report the failed ones.  ``fast`` extrapolates from
    two small layer counts."""
    print(f"[run] {label}", flush=True)
    try:
        if fast:
            return run_design_point_fast(cfg, tuple(probe_layers))
        return run_design_point(cfg)
    except Exception as e:  # noqa: BLE001 - a sweep must survive one bad point
        traceback.print_exc()
        print(f"  [error] {label}: {type(e).__name__}: {e}", flush=True)
        return None
    finally:
        # Two torch globals keep a point's graphs, and with them its weights,
        # alive after it returns: dynamo's cache of the eager while_loop and
        # cond calls, and make_fx's map of its last trace's nodes.
        torch._dynamo.reset()
        proxy_tensor._FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT.clear()


def _run_point_worker(task):
    """Pool worker: divert this point's stdout+stderr (Python logging and the
    C/torch output alike) to its own log file at the fd level, pin threads, then
    run it.  Top-level so it is picklable under the spawn start method."""
    cfg, label, fast, probe_layers, threads, log_path = task
    logfd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(logfd, 1)
    os.dup2(logfd, 2)
    os.close(logfd)
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    m = safe_run(cfg, label, fast=fast, probe_layers=probe_layers)
    return m, time.perf_counter() - t0


def _print_trial_times(tasks, times):
    print("\n[timing] per-trial wall time:")
    for (_, label), t in zip(tasks, times):
        stamp = f"{t:.1f}s" if t is not None else "-"
        print(f"  {stamp:>9}  {label}")
    done = [t for t in times if t is not None]
    if done:
        print(f"  slowest {max(done):.1f}s  sum {sum(done):.1f}s")


def run_points_parallel(
    tasks,
    jobs=1,
    threads_per_job=None,
    log_dir=None,
    fast=False,
    probe_layers=LAYER_PROBE,
    tag=None,
):
    """Run ``tasks`` -- each a ``(cfg, label)`` -- and return their Metrics in
    the same order (``None`` for a point that failed).

    ``jobs == 1`` runs serially with console logging (unchanged).  ``jobs > 1``
    runs a spawn process pool, diverting each point's output to
    ``<log_dir>/<tag>_<i>_<label>.log`` and printing one console status line per
    completion, so parallel logs never interleave.  ``tag`` names the sweep, so
    logs written beside the tables cannot collide between sweeps."""
    if jobs <= 1:
        results, times = [], []
        for cfg, label in tasks:
            t0 = time.perf_counter()
            results.append(
                safe_run(cfg, label, fast=fast, probe_layers=probe_layers)
            )
            times.append(time.perf_counter() - t0)
        _print_trial_times(tasks, times)
        return results

    threads = threads_per_job or max(1, (os.cpu_count() or 1) // jobs)
    log_dir = log_dir or RESULTS_DIR
    os.makedirs(log_dir, exist_ok=True)
    # OMP/MKL read these at import; spawned children inherit the parent env.
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))

    def log_path(i, label):
        safe = re.sub(r"[^\w.-]+", "_", label).strip("_") or f"point_{i}"
        stem = f"{tag}_{i:03d}_{safe}" if tag else f"{i:03d}_{safe}"
        return os.path.join(log_dir, f"{stem}.log")

    worker_tasks = [
        (cfg, label, fast, tuple(probe_layers), threads, log_path(i, label))
        for i, (cfg, label) in enumerate(tasks)
    ]
    results = [None] * len(tasks)
    times = [None] * len(tasks)
    ctx = multiprocessing.get_context("spawn")
    # Recycle each worker after one point: a compile leaves its model + huge
    # bufferized graph resident, and reused workers accumulate it across
    # points until memory is exhausted.  One task/child caps peak at jobs x 1.
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=ctx, max_tasks_per_child=1
    ) as ex:
        futs = {
            ex.submit(_run_point_worker, t): i
            for i, t in enumerate(worker_tasks)
        }
        for fut in as_completed(futs):
            i = futs[fut]
            label, log = tasks[i][1], worker_tasks[i][5]
            try:
                results[i], times[i] = fut.result()
            except Exception as e:  # noqa: BLE001 - worker died; keep going
                print(f"  [crash] {label}: {type(e).__name__}: {e}", flush=True)
                continue
            tag = "done" if results[i] is not None else "error"
            print(f"  [{tag}] {label} ({times[i]:.1f}s) -> {log}", flush=True)
    _print_trial_times(tasks, times)
    return results


# -------------------------------------------------------------------------
# Per-module operator breakdown (copied from test_llama_report.py)
# -------------------------------------------------------------------------
# The decoder layer an op belongs to, as its name carries it
# (``model_layers_3_mlp_down_proj``, ``model_model_layers_3_...``).
_LAYER_INDEX = re.compile(r"layers_(\d+)_")


def _is_block(n):
    """A block worth reporting: a group ``fuse_kernels`` merged into a
    ``call_module``, or a bare compute ``call_function`` (skip control / nop
    / data-movement ops)."""
    if n.op == "call_module":
        return True
    if n.op != "call_function":
        return False
    return is_compute_op(n) and isinstance(
        getattr(n, "value", None), (torch.Tensor, list, tuple)
    )


def _grouped_submodule(node):
    """Which submodule does the grouped ``call_module`` ``node`` run?  The one
    grouping recorded in ``node.meta["submodule"]``.

    Raises:
        ValueError: ``node`` records no submodule, so what it holds is
            unknown.
    """
    submodule = node.meta.get("submodule")
    if not isinstance(submodule, torch.fx.GraphModule):
        raise ValueError(
            f"{node.name} records no grouped submodule, so its ops and its "
            "layer are unknown"
        )
    return submodule


def _held_op_names(node):
    """Which ops does ``node`` compute?  Their names: its own, plus for a
    grouped ``call_module`` the name of every op inside its submodule."""
    names = [node.name]
    if node.op == "call_module":
        names += [
            op.name
            for op in _grouped_submodule(node).graph.nodes
            if op.op == "call_function"
        ]
    return names


def _matrix_op(node):
    """Which matrix op (GEMM / conv) does block ``node`` compute?  The bare
    node itself, or the one a grouped ``call_module`` holds (a group holds at
    most one: ``fuse_kernels`` refuses a second).

    Returns:
        The matrix op; ``None`` when ``node`` computes none.
    """
    if node.op != "call_module":
        return node if is_gemm_op(node) else None
    ops = _grouped_submodule(node).graph.nodes
    return next((op for op in ops if is_gemm_op(op)), None)


def _input_norm_holder(gm, layer):
    """Which top-level node holds decoder ``layer``'s ``input_layernorm``?
    The first, in graph order, that computes it itself or inside its group.

    Returns:
        The holding node; ``None`` when no node holds that norm.
    """
    # Prefill names layers ``model_layers_{l}_``; the decode wrapper nests
    # one level deeper (``model_model_layers_{l}_``).  Match the
    # ``layers_{l}_input_layernorm`` segment anywhere so both export shapes
    # work (``layers_0_`` does not substring-match ``layers_10_``).
    pattern = f"layers_{layer}_input_layernorm"
    return next(
        (
            n
            for n in gm.graph.nodes
            if n.op != "get_attr"
            and any(pattern in name for name in _held_op_names(n))
        ),
        None,
    )


def _layer_block_nodes(gm, layer):
    """Which blocks make up decoder ``layer``?  A block belongs to the layer
    of its matrix op: a block whose matrix op carries ``layers_<N>_`` in its
    name belongs to layer N wherever it stands, so layer L's ``down_proj``
    group, which grouping may give layer L+1's ``input_layernorm`` or the
    final norm, counts in layer L.  Any other block -- no matrix op, or one
    whose name carries no layer, such as an attention matmul -- belongs to
    the layer it stands in: in graph order from the node holding this
    layer's ``input_layernorm`` up to the one holding the next layer's.

    Raises:
        ValueError: No node holds either ``input_layernorm``; a block
            holding one has a matrix op whose name carries no layer, so its
            layer is unknown; or a grouped block records no submodule.
    """
    nodes = [n for n in gm.graph.nodes if n.op != "get_attr"]
    bounds = {
        bound: _input_norm_holder(gm, bound) for bound in (layer, layer + 1)
    }
    for bound, holder in bounds.items():
        if holder is None:
            raise ValueError(
                f"no node holds layer {bound}'s input_layernorm, so "
                f"layer {layer}'s blocks have no bound"
            )
    start = nodes.index(bounds[layer])
    end = nodes.index(bounds[layer + 1])
    blocks = []
    for index, node in enumerate(nodes):
        if not _is_block(node):
            continue
        matrix_op = _matrix_op(node)
        named_layer = (
            _LAYER_INDEX.search(matrix_op.name)
            if matrix_op is not None
            else None
        )
        if named_layer is not None:
            if int(named_layer.group(1)) == layer:
                blocks.append(node)
            continue
        if matrix_op is not None and index in (start, end):
            held_layer = layer if index == start else layer + 1
            raise ValueError(
                f"{node.name} holds layer {held_layer}'s input_layernorm, "
                f"but its matrix op {matrix_op.name} names no decoder "
                "layer, so the block's layer is unknown"
            )
        if start <= index < end:
            blocks.append(node)
    return blocks


def _extract_standalone(gm, node):
    """A one-block ``GraphModule``: ``node`` with every operand promoted to a
    DRAM placeholder (value + dtype meta carried).  A multi-output node gets
    ``getitem`` outputs so the splice routes correctly."""
    root = torch.nn.Module()
    g = torch.fx.Graph()
    remap = {}
    for inp in node.all_input_nodes:
        ph = g.placeholder(inp.name)
        ph.value = inp.value
        ph.shape = getattr(inp, "shape", None)
        for k, v in inp.meta.items():
            if k != "source_node":
                ph.meta[k] = v
        remap[inp] = ph

    if node.op == "call_module":
        submod = getattr(gm, node.target)
        for p in submod.graph.nodes:
            if p.op == "placeholder" and p.meta.get("source_node") in remap:
                p.meta["source_node"] = remap[p.meta["source_node"]]
        setattr(root, node.target, submod)

    new = g.node_copy(node, lambda n: remap[n])
    new.value = node.value
    new.shape = getattr(node, "shape", None)
    if isinstance(node.value, (list, tuple)):
        outs = []
        for i, v in enumerate(node.value):
            gi = g.call_function(operator.getitem, (new, i))
            gi.value, gi.shape = v, tuple(v.shape)
            outs.append(gi)
        g.output(tuple(outs))
    else:
        g.output(new)

    sub = torch.fx.GraphModule(root, g)
    sub.graph.lint()
    sub.recompile()
    return sub


def _time_split(result):
    """Split a schedule's makespan into ``(compute, memory, overlap, stall)``
    cycles, from the exact busy-lane unions the walk keeps."""
    c, m = result.busy_compute, result.busy_dram
    overlap = c + m - result.busy_any
    stall = max(0, result.total_latency - result.busy_any)
    return c - overlap, m - overlap, overlap, stall


def _tail_block_nodes(gm):
    """Which blocks come *after* the decoder stack?  ``lm_head``, and the
    final norm when it is a block of its own.  A final norm grouped into the
    last layer's ``down_proj`` kernel belongs to that layer, the layer of
    the kernel's matrix op, so it is no tail block.  ``embed_tokens`` is an
    ``aten.embedding`` lookup (a memory op), so it is not a compute block and
    carries no latency -- it is deliberately excluded.

    Raises:
        ValueError: No block is named ``lm_head``; no block holds the final
            norm; or a block that is no tail block holds it without a matrix
            op naming a decoder layer, so the norm would count nowhere.
    """

    def is_final_norm(name):
        low = name.lower()
        return "norm" in low and "layers" not in low

    tail, final_norm_holders = [], []
    for n in gm.graph.nodes:
        if not _is_block(n):
            continue
        if "lm_head" in n.name.lower() or is_final_norm(n.name):
            tail.append(n)
        if any(is_final_norm(name) for name in _held_op_names(n)):
            final_norm_holders.append(n)
    if not any("lm_head" in n.name.lower() for n in tail):
        raise ValueError(
            "no top-level block is named lm_head, so the tail cannot be "
            "reported"
        )
    if not final_norm_holders:
        raise ValueError(
            "no block holds the final norm, so it is in neither the tail "
            "nor the last layer"
        )
    for holder in final_norm_holders:
        if holder in tail:
            continue
        matrix_op = _matrix_op(holder)
        if matrix_op is None or not _LAYER_INDEX.search(matrix_op.name):
            raise ValueError(
                f"{holder.name} holds the final norm but has no matrix op "
                "naming a decoder layer, so the norm is in neither the tail "
                "nor the last layer"
            )
    return tail


def _block_counts(gm, layer, num_layers):
    """How many times does each block the sheet reports run in the whole
    model?  Decoder ``layer``'s blocks stand for every layer and run
    ``num_layers`` times; tail blocks run once.  When grouping carries each
    next layer's ``input_layernorm`` into a kernel of the layer before it
    (decode), layer 0's own norm is the one standalone input norm in the
    model: it is reported as a head block that runs once, ahead of
    ``layer``'s blocks.

    Args:
        gm: The grouped graph, compiled with at least ``layer + 2`` layers.
        layer: The decoder layer standing for every layer.
        num_layers: How many decoder layers the whole model has.

    Returns:
        ``(node, count)`` per reported block: the head block if any, then
        ``layer``'s other blocks in graph order, then the tail blocks.

    Raises:
        ValueError: Layers 0 to ``layer`` differ in whether the next layer's
            norm rides in their kernels, so ``layer`` stands for no single
            grouping; layer 0's norm rides with a matrix op, so it is no
            standalone norm that runs once; or any case
            ``_layer_block_nodes`` or ``_tail_block_nodes`` raises for.
    """
    rides_next_norm = {
        index: _input_norm_holder(gm, index + 1)
        in _layer_block_nodes(gm, index)
        for index in range(layer + 1)
    }
    if len(set(rides_next_norm.values())) > 1:
        riding = [i for i, rides in rides_next_norm.items() if rides]
        raise ValueError(
            f"layers {riding} of 0..{layer} carry the next layer's "
            "input_layernorm in their kernels and the others do not, so "
            f"layer {layer} stands for no single grouping"
        )
    head = None
    if rides_next_norm[0]:
        head = _input_norm_holder(gm, 0)
        if _matrix_op(head) is not None:
            raise ValueError(
                f"layer 0's input_layernorm rides in {head.name}, which "
                "runs a matrix op, so it is no standalone norm that runs "
                "once"
            )
    counts = [] if head is None else [(head, 1)]
    counts += [
        (node, num_layers)
        for node in _layer_block_nodes(gm, layer)
        if node is not head
    ]
    return counts + [(node, 1) for node in _tail_block_nodes(gm)]


def _estimate_block(cfg, model, gm, node, dump_dir):
    """Compile + estimate one block standalone -> a ``Metrics`` (count 1),
    through the *same* ``compile()`` and ``estimate_schedule`` the
    whole-graph path uses -- the only addition is ``_time_split`` for the
    runtime breakdown, which this path can compute because it still holds
    the ``ScheduleResult``.  The block is grouped already, so the compile
    keeps it as it is.  With ``dump_dir`` set, also write an xlsx +
    perfetto pair for the block, and the compile's files under
    ``<dump_dir>/<block>/``."""
    sub = _extract_standalone(gm, node)
    inputs = tuple(p.value for p in sub.graph.find_nodes(op="placeholder"))
    with _output_dir(dump_dir, node.name) as out:
        # A block cut out of a program already lowered and grouped is no
        # stage of a model, so no ``Program`` holds it: it takes the
        # per-graph compile, which keeps its grouping as it is.
        pipeline.compile(
            sub,
            inputs,
            output_dir=out,
            output_file=node.name,
            config=cfg.acc_config,
            **_compile_options(cfg),
        )
    plan = sub.meta["memory_plan"]
    r = estimate_schedule(sub, cfg.acc_config, full_walk=cfg.full_walk)
    compute, memory, overlap, stall = _time_split(r)
    if dump_dir is not None:
        os.makedirs(dump_dir, exist_ok=True)
        write_excel_report(r, os.path.join(dump_dir, f"{node.name}.xlsx"))
        write_perfetto(r, os.path.join(dump_dir, f"{node.name}.perfetto.json"))
    return Metrics(
        dram_energy_pj=_dram_energy_pj(r),
        total_latency=r.total_latency,
        cpu_latency=r.cpu_latency,
        dram_read_bytes=r.dram_read_bytes,
        dram_write_bytes=r.dram_write_bytes,
        dram_weight_bytes=r.dram_weight_bytes,
        dram_activation_bytes=r.dram_activation_bytes,
        dram_kv_bytes=r.dram_kv_bytes,
        scratchpad_bytes=plan.scratchpad_bytes,
        num_layers=model.config.get_text_config().num_hidden_layers,
        num_params=_num_params(model),
        compute=compute,
        memory=memory,
        overlap=overlap,
        stall=stall,
        name=node.name,
        count=1,
    )


def report_per_module(cfg, layer, dump_dir=None):
    """Operator-level breakdown: compile + estimate each block of decoder
    ``layer`` on its own (keeping *raw*, per-block metrics), plus the
    tail blocks (``lm_head``, and the final norm when it is a block of its
    own).

    Each block's additive metrics are scaled to their whole-model contribution
    by its ``count`` (``_block_counts``) -- ``num_hidden_layers`` for a
    decoder-layer block (it repeats identically in every layer), 1 for a tail
    block and for decode's standalone first ``input_layernorm``.  A block
    counts in the layer of its matrix op, so a ``down_proj`` group that also
    holds the next layer's ``input_layernorm`` (or the final norm) counts in
    its own layer (see ``_layer_block_nodes``).  Only ``layer + 2`` decoder
    layers are compiled: every layer lowers alike, and the one after
    ``layer`` bounds its blocks off the tail's.  With ``dump_dir`` set, also
    write an xlsx + perfetto pair per block."""
    config = AutoConfig.from_pretrained(cfg.model_id)
    n_layers = config.get_text_config().num_hidden_layers
    cfg = replace(cfg, num_layers_override=layer + 2)
    program, name, model = _frontend(cfg)
    gm = program.graphs[name]
    stage = program.stages[name]
    # Grouped and tiled as ``compile()`` groups them: each block is then
    # cut out and compiled alone.
    flat_args, _ = torch.utils._pytree.tree_flatten((stage.args, stage.kwargs))
    ShapeProp(gm).propagate(*map(fake_like, flat_args))
    tiler = build_tiler(
        cfg.acc_config,
        runtime_tolerance=cfg.runtime_tolerance,
        bool_mask=cfg.bool_mask,
    )
    fuse_kernels(gm, tiler)
    rows = []
    for node, count in _block_counts(gm, layer, n_layers):
        m = _estimate_block(cfg, model, gm, node, dump_dir)
        rows.append(_scale(m, count))
    return rows


def _display_name(name):
    """A short label for a block: drop leading ``model_`` scopes and the
    ``layers_<N>_`` prefix and noise tokens, then space-separate (e.g.
    ``model_model_layers_0_self_attn_q_proj_fused`` -> ``self attn q proj``,
    ``model_lm_head`` -> ``lm head``)."""
    name = re.sub(r"^(model_)+", "", name)
    name = re.sub(r"^layers_\d+_", "", name)
    tokens = [t for t in name.split("_") if t and t not in {"default", "fused"}]
    return " ".join(tokens) or name


# -------------------------------------------------------------------------
# Results directory
# -------------------------------------------------------------------------
_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_BENCH_DIR, "results")

# Only tracked changes flag a run dirty; untracked scratch files are recorded
# but would otherwise flag every run.
_DIRTY_STATUS = ("status", "--porcelain", "--untracked-files=no")


def _git(*args) -> str:
    """Stripped stdout of ``git <args>`` run in the repo, or ``""`` if git
    fails (not a repo, or git absent)."""
    try:
        r = subprocess.run(
            ["git", *args],
            cwd=_BENCH_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return r.stdout.strip()


def git_provenance() -> dict:
    """The commit the sweep runs against, plus its uncommitted state.

    ``dirty`` means a tracked file differs from HEAD; ``diff`` is then the
    ``git apply``-able patch that recovers it.  ``status`` also lists untracked
    files."""
    return {
        "commit": _git("rev-parse", "HEAD") or "unknown",
        "short": _git("rev-parse", "--short", "HEAD") or "nogit",
        "subject": _git("log", "-1", "--format=%s"),
        "committed": _git("log", "-1", "--format=%ci"),
        "dirty": bool(_git(*_DIRTY_STATUS)),
        "status": _git("status", "--porcelain"),
        "diff": _git("diff", "HEAD"),
    }


def write_provenance(out_dir: str) -> dict:
    """Write ``provenance.txt`` -- and ``uncommitted.diff`` when dirty, which
    ``git apply`` replays on top of ``commit`` -- into ``out_dir``, so results
    trace back to the code that produced them.  Returns the provenance."""
    p = git_provenance()
    lines = [
        f"commit:    {p['commit']}",
        f"short:     {p['short']}",
        f"subject:   {p['subject']}",
        f"committed: {p['committed']}",
        f"dirty:     {'yes' if p['dirty'] else 'no'}",
        f"generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if p["status"]:
        lines += ["", "# git status --porcelain", p["status"]]
    with open(os.path.join(out_dir, "provenance.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    if p["diff"]:
        with open(os.path.join(out_dir, "uncommitted.diff"), "w") as f:
            f.write(p["diff"] + "\n")
    return p


def default_out_dir() -> str:
    """A fresh run directory under ``RESULTS_DIR``, named
    ``<time>-<commit>`` (plus ``-dirty`` when a tracked file differs from
    HEAD) -- so a run dir names the exact code it came from, and an
    interrupted sweep cannot leave a stale ``.xlsx`` that reads as current.
    ``runner.py`` also repoints ``results/latest`` at the run dir it uses.
    """
    stamp = time.strftime("%Y%m%d-%H%M%S")
    short = _git("rev-parse", "--short", "HEAD") or "nogit"
    dirty = "-dirty" if _git(*_DIRTY_STATUS) else ""
    return os.path.join(RESULTS_DIR, f"{stamp}-{short}{dirty}")
