#!/usr/bin/env python
"""The model checks: every command of one list, compiled from this tree.

Each command (a ``compile_model.py`` invocation; ``--list`` prints them)
compiles under ``--debug``, with ``--report`` unless it is a training step,
and its build serves the checks ``--check`` names:

- ``numerics`` (the default): the build compiles, its ``--debug`` check
  holds, its programs, when there are several, form one connected
  program (``connected.py``), and the estimator counts what the cost
  model priced each kernel at (``kernel_costs.py``).
- ``baseline``: the entry is compiled again with the fusion and tiling
  decisions recorded for it in ``--decisions`` replayed
  (``compile_model.py --replay_decisions``), and the two builds of this
  tree are compared: whether ``model.txt`` changed (after
  ``canon_model.py`` renames its values), the predicted latency and DRAM
  bytes of each under this tree's estimator, and the kernels the replay
  could not follow.  An entry with no recorded decisions is not compiled
  twice.

A CI model's command loads no checkpoint: it is built with random weights
from its committed config (``CI_CONFIGS``), unless ``--real_weights``.

A run writes ``<output_dir>/<time>/``: each build under ``<label>/`` (a replayed
build under ``replayed/<label>/``), ``report.txt`` and ``results.json`` (per
entry: its build, numeric findings and replay comparison).  Nothing is written
outside ``<output_dir>``: bytecode goes to ``<output_dir>/pycache``.  The run
exits non-zero when an entry does not compile or fails its numeric check (an
entry failing as its ``expected_failure`` expects does not; one that then passes
does), or at once when another run holds ``<output_dir>``.  SIGTERM, SIGHUP or
Ctrl-C ends its compiles and waits for them.

Usage (from the repo root, with the conda env active)::

    python test/models/voyager.py <output_dir> [--check numerics baseline]
        [--decisions DIR] [--jobs N] [--threads T] [--only LABEL]
    python test/models/voyager.py --list
"""

import argparse
import difflib
import fcntl
import hashlib
import itertools
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

# The tool writes nothing into the tree it runs from: no bytecode of the
# modules it imports from it.
sys.dont_write_bytecode = True

import canon_model  # noqa: E402
import kernel_costs  # noqa: E402

# test/models/voyager.py -> the repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
COMPILE_MODEL = REPO_ROOT / "scripts" / "compile_model.py"


# ---------------------------------------------------------------------------
# Command table.
#
# Each Command is expanded at runtime into a compile_model.py argv:
#     <python> compile_model.py <model> <SCHEME_ARGS[scheme]>
#         --pe_array_size <unrolling> <extra>
#         --model_output_dir <run_dir>/<label>
# The shared per-scheme quantization/compile flags live once in SCHEME_ARGS
# (no --dump_tensors). To add coverage, add a Command (and a new scheme to
# SCHEME_ARGS if needed).
# ---------------------------------------------------------------------------

# Shared quantization/compile flags per scheme.  An MX scheme's block is as
# wide as the PE array's columns, ``{block}`` (filled by ``_build``): the
# vector unit makes one scale per array row.
SCHEME_ARGS = {
    "E4M3": "--activation fp8_e4m3_ieee --weight fp8_e4m3_ieee",
    "P8_1": "--activation posit8_1 --weight posit8_1",
    "INT8": (
        "--activation int8,qs=per_tensor_symmetric "
        "--weight int8,qs=per_tensor_symmetric --accumulation_dtype int24 "
        "--calibration_steps 3"
    ),
    "MXINT8": (
        "--activation int8,qs=microscaling,bs={block},pot=1 "
        "--weight int8,qs=microscaling,bs={block},pot=1"
    ),
    "MXNF4": (
        "--activation lut4_to_int6,qs=microscaling,bs={block},scale=fp8_e5m3 "
        "--weight lut4_to_int6,qs=microscaling,bs={block},scale=fp8_e5m3 "
        "--residual fp8_e4m3_ieee --quantize_fc "
        "--scratchpad_size 2097152 --scratchpad_banks 16 --conv2d_im2col"
        # The Sphinx build (``SphinxConfigs.scala``): its buffers, the sums'
        # one doubled, and no depthwise unit.
        " --input_buffer_size 512 --weight_buffer_size 576"
        " --accum_buffer_size 256 --double_buffered_accum_buffer"
        " --no-depthwise_unit"
    ),
    "BF16": "",
    # Training schemes: the gradients (--error) are quantized too.  FP8 is
    # e4m3 forward and e5m2 gradients with per-tensor delayed scaling.
    "FP8": (
        "--activation fp8_e4m3_ieee,qs=per_tensor_symmetric,ahl=16 "
        "--weight fp8_e4m3_ieee,qs=per_tensor_symmetric,ahl=16 "
        "--error fp8_e5m2,qs=per_tensor_symmetric,ahl=16"
    ),
    "MXFP4": (
        "--activation fp4_e2m1,qs=microscaling,bs={block},pot=1 "
        "--weight fp4_e2m1,qs=microscaling,bs={block},pot=1 "
        "--error fp4_e2m1,qs=microscaling,bs={block},pot=1"
    ),
}

# The matrix search sizes its blocking against a scratchpad and a bank
# count, and has no answer when they are unset.  Only MXNF4 names its own, so
# every other scheme is given these -- the same pair MXNF4 asks for.
DEFAULT_TILER_ARGS = {
    "--scratchpad_size": "2097152",
    "--scratchpad_banks": "16",
}

# One activation element, bytes, per scheme.  Each command's
# --scratchpad_word_bytes is one input beat -- the PE array's column count
# times this -- which is the word the store bus writes whole, so the memory
# planner both aligns to it and reserves the tail slack a sub-word store beat
# overshoots by.
SCHEME_INPUT_BYTES = {
    "E4M3": 1,
    "P8_1": 1,
    "INT8": 1,
    "MXINT8": 1,
    "MXNF4": 0.5,
    "BF16": 2,
    "FP8": 1,
    "MXFP4": 0.5,
}
assert SCHEME_INPUT_BYTES.keys() == SCHEME_ARGS.keys()

# The dtypes each scheme's matrix unit takes its inputs in
# (``--matrix_input_dtype``): the ones its quantizer assigns, by the names
# its flags give them, else the model's dtype.  MXNF4's are its build's own
# (``INPUT_DATATYPE``, ``src/ArchitectureParams.h``), whether or not a model
# uses them all; its 4-bit codes enter as indices into an int6 table.
SCHEME_MATRIX_INPUTS = {
    "E4M3": "fp8_e4m3_ieee",
    "P8_1": "posit8_1",
    "INT8": "int8",
    "MXINT8": "int8",
    "MXNF4": "lut4_to_int6 int4 int6 uint2",
    "BF16": "bfloat16",
    "FP8": "fp8_e4m3_ieee",
    "MXFP4": "fp4_e2m1",
}
assert SCHEME_MATRIX_INPUTS.keys() == SCHEME_ARGS.keys()
# What a scheme's training step takes beyond its inference: FP8's gradients
# are e5m2 (``--error``).
_TRAINING_MATRIX_INPUTS = {
    "FP8": " --matrix_input_dtype fp8_e4m3_ieee fp8_e5m2"
}

# What each scheme's vector unit fetches (``--vector_input_dtype``) besides
# the matrix unit's inputs, the model's dtype and its own, which ``_build``
# adds: an MX scheme's block scales, and MXNF4's residual and mask.  MXNF4's
# build has a list of its own (``VU_INPUT_TYPES``,
# ``src/ArchitectureParams.h``), without the matrix units' inputs.
SCHEME_VECTOR_INPUTS = {
    "MXINT8": "fp8_e8m0",
    "MXNF4": "fp8_e5m3 fp8_e4m3_ieee int1",
    "MXFP4": "fp8_e8m0",
}

# Unit widths, as multiples of the PE array's column count, for a scheme
# whose hardware build sizes a unit differently from the array: the MXNF4
# (Sphinx) build sets REDUCER_WIDTH and the accumulator to OC_DIMENSION / 2
# and the matrix-vector unit to 2 * OC_DIMENSION
# (``src/ArchitectureParams.h``).
SCHEME_UNIT_WIDTHS = {
    "MXNF4": {
        "--reducer_width": 0.5,
        "--accumulator_width": 0.5,
        "--matrix_vector_unit_width": 2,
    },
}

# Reused per-command extra-flag groups.
_SINGLE = "--num_hidden_layers 1"
# A per-tensor scale is computed from the inputs seen before a call, so it
# takes two calibration batches; an image model's first layer under an MX
# scheme, and --residual, are quantized per tensor.
_CALIBRATE = "--calibration_steps 2"
_FP16 = "--remove_fp32_casts"
_LLM = (
    "--context_length 1024 --num_hidden_layers 1 --quantize_attention_mask "
    + _FP16
)
# ``--qconfig`` takes the prefill's table, then the decode's.  The decode's:
# NF4 weights under int6 activations.
_A_INT6 = "mxlut4_int6_e5m3_act_int6"
# The prefill's: NF4 linears, int6 attention and lm_head activation.
_LLM_MP = _LLM + f" --qconfig mxlut4_int6_e5m3_attn_head_int6 {_A_INT6}"
# The prefill's: the same, with each linear's outliers set aside (an outlier
# CSR and SpMM).  An outlier CSR has one consumer GEMM: the linears reading
# one input are merged before quantization.  The outlier threshold is
# calibrated.
_LLM_OUTLIER_FILTER = (
    _LLM
    + f" --qconfig mxlut4_int6_e5m3_outlier {_A_INT6} --merge_linears "
    + _CALIBRATE
)
# MXNF4's vector unit reads a causal flash attention's mask table as int1.
_BOOL_MASK = " --bool_mask"
# A KIVI cache: 2-bit chunks plus a 128-position full-precision residual.
_KIVI = " --kv_cache kivi --residual_length 128"
# A language model's training step.
_LLM_TRAIN = (
    "--stage training --context_length 1024 --num_hidden_layers 1 " + _FP16
)
# A convolutional network's, on one image and its label.
_CNN_TRAIN = "--stage training " + _FP16
# The language model's in mixed precision: float32 parameters and optimizer
# state, the forward under autocast in the vector unit's dtype.  Nothing
# narrows its float32 ops: the update stays float32.
_LLM_TRAIN_AUTOCAST = (
    "--stage training --context_length 1024 --num_hidden_layers 1 --autocast"
)


# An end-to-end model: random weights from its committed config, and the
# 16-bit datapath.
_PROBE = "--random_weights --remove_fp32_casts"
# The PE array every end-to-end model compiles on.
_PROBE_ARRAY = "64,64"
# The stem conv becomes an im2col GEMM: a 3-channel stem too large to be
# replicated whole on the entry's array.
_IM2COL = "--conv2d_im2col"
# An end-to-end causal LM's prompt.
_PROBE_LM = " --context_length 1024"
# An end-to-end causal LM's training step: one layer over a short sequence.
_PROBE_TRAIN = " --context_length 128 --num_hidden_layers 1"


@dataclass(frozen=True)
class Command:
    """One codegen invocation, expanded to argv via SCHEME_ARGS."""

    model: str  # compile_model.py positional argument
    scheme: str  # key into SCHEME_ARGS
    unrolling: str  # --pe_array_size value, e.g. "16,16"
    network: str = ""  # output/label name (defaults to model)
    extra: str = ""  # any per-command extra flags
    # A regex its run.log matches when it fails as expected: a compiler
    # limit not yet lifted (XFAIL, which does not fail the run).  A build
    # that then passes its check is XPASS, which fails the run: the
    # expectation outlived its limit.
    expected_failure: str = ""


def _label(command):
    """``<network>/<scheme>/<unrolling>`` — unique per command (unrolling
    disambiguates commands sharing a network/scheme, e.g. resnet18 E4M3)."""
    network = command.network or command.model
    unroll = command.unrolling.replace(",", "x")
    return f"{network}/{command.scheme}/{unroll}"


# The entries that are run by hand, before a release, as each takes half an
# hour or more: a run makes them only if ``--only`` names them.
_BY_HAND = ("praxis-1/FP8/", "praxis-1/MXINT8/")
# The models whose entries take longest, the first of them half an hour.
_LONGEST = ("praxis-1", "dreamzero", "flux-3-action")


def selected(commands, only, by_hand, label=_label):
    """The commands of a run: those whose label a pattern of ``only`` selects
    (``matches``), or without one all but those that are run by hand, whose
    labels start with one of ``by_hand``.  These are printed."""
    if only:
        return [c for c in commands if any(matches(label(c), p) for p in only)]
    left_out = [label(c) for c in commands if label(c).startswith(by_hand)]
    print(f"# run by hand, with --only: {', '.join(left_out)}", flush=True)
    return [c for c in commands if label(c) not in left_out]


def longest_first(commands):
    """The order to start them in: a long one that came last would run alone."""
    places = {model: place for place, model in enumerate(_LONGEST)}
    return sorted(commands, key=lambda c: places.get(c.model, len(places)))


# A Llama inference command compiled again with its attention exported as
# one ``scaled_dot_product_attention``: the flash-attention kernel in place
# of the eager QKᵀ, softmax and PV kernels.
_SDPA = " --attn_implementation sdpa"
# The networks whose commands get that twin.
_SDPA_TWINNED = ("llama",)


def _with_sdpa_twins(commands):
    """``commands`` with, behind each command of a network in
    ``_SDPA_TWINNED``, its twin exporting attention as sdpa, its network
    named ``<network>_sdpa``."""
    twinned = []
    for command in commands:
        twinned.append(command)
        if command.network in _SDPA_TWINNED:
            twinned.append(
                replace(
                    command,
                    network=f"{command.network}_sdpa",
                    extra=command.extra + _SDPA,
                )
            )
    return twinned


# A command compiled again accumulating in float32, its vector unit in
# float32 and its float32 casts kept: the twin of an entry whose --debug
# check warns because its bfloat16 accumulation rounds, so the numerics are
# also checked where that rounding is gone.
_FLOAT32 = " --accumulation_dtype float32 --vector_unit_dtype float32"
# A training twin keeps its model in bfloat16: transformers' float32
# fallback of a mixture of experts' grouped GEMM does not trace in a
# training step.
_TRAINING_MODEL_DTYPE = " --model_dtype bfloat16"
# The entries that get that twin, by label.
_FLOAT32_TWINNED = (
    "deepseek-r1/MXINT8/64x64",
    "flux-3-klein/MXINT8/64x64",
    "gemma-4-e4b/MXINT8/64x64",
    "glm-5/MXINT8/64x64",
    "gpt-oss-20b/MXINT8/64x64",
    "lfm3-1.7b/MXINT8/64x64",
    "modernbert-large/MXINT8/64x64",
    "whisper-large-v3/MXINT8/64x64",
    "nanowhale-100m_training/BF16/64x64",
    "nanowhale-100m_training/FP8/64x64",
    "nemotron-3-nano-4b_training/FP8/64x64",
    "nemotron-3-nano-4b_training/MXFP4/64x64",
)


def _with_float32_twins(commands):
    """``commands`` with, behind each command labelled in
    ``_FLOAT32_TWINNED``, its float32 twin, its network named
    ``<network>_float32``."""
    twinned = []
    for command in commands:
        twinned.append(command)
        if _label(command) not in _FLOAT32_TWINNED:
            continue
        flags = [f for f in shlex.split(command.extra) if f != _FP16]
        extra = shlex.join(flags) + _FLOAT32
        if "--stage training" in command.extra:
            extra += _TRAINING_MODEL_DTYPE
        twinned.append(
            replace(
                command,
                network=f"{command.network or command.model}_float32",
                extra=extra,
            )
        )
    return twinned


# The flags naming the dtypes the matrix unit and the vector unit fetch, the
# model's dtype, and the vector unit's own with its default (``cli_args.py``).
_MATRIX_INPUTS = "--matrix_input_dtype"
_VECTOR_INPUTS = "--vector_input_dtype"
_MODEL_DTYPE = "--model_dtype"
_VECTOR_DTYPE = "--vector_unit_dtype"
_DEFAULT_VECTOR_DTYPE = "bfloat16"


# What a scheme adds to an end-to-end model's command: FP8's per-tensor
# delayed scaling takes its scales from the calibration calls before, so at
# least two of them.
_PROBE_SCHEME_EXTRA = {"FP8": " " + _CALIBRATE}
# The end-to-end models that act or segment by images and a prompt: robot and
# driving policies, world action models, and SAM 3.
_VISION_LANGUAGE_MODELS = (
    "smolvla",
    "pi0",
    "pi0.5",
    "gr00t-n1.7",
    "molmoact2",
    "openvla-7b",
    "alpamayo",
    "cosmos3-nano",
    "flux-3-action",
    "praxis-1",
    "dreamzero",
    "sam3",
)
# What each of them adds, by scheme.  The stem as an im2col GEMM: smolvla's
# 16x16 patch conv over 3 channels is no whole number of MX blocks (as a GEMM
# its reduction is 3 x 16 x 16 = 768, twelve blocks of 64), and a 3-channel
# stem that does not fit whole is not replicated.  The vision tower as flash
# attention where the scheme has one: per-tensor FP8 has no flash attention,
# so that entry keeps the eager default.
_VISION_LANGUAGE_EXTRA = {
    "BF16": " " + _IM2COL + _SDPA,
    "FP8": " " + _IM2COL,
    "MXINT8": " " + _IM2COL + _SDPA,
}
# What one end-to-end entry adds, by (model, scheme).
_PROBE_ENTRY_EXTRA = {
    **{
        (model, scheme): extra
        for model in _VISION_LANGUAGE_MODELS
        for scheme, extra in _VISION_LANGUAGE_EXTRA.items()
    },
    ("convnextv2-large", "BF16"): " " + _IM2COL,
    ("convnextv2-large", "FP8"): " " + _IM2COL,
}
# The schemes every end-to-end model compiles in.
_PROBE_SCHEMES = ("BF16", "FP8", "MXINT8")
# The schemes an end-to-end model's training step compiles in.
_PROBE_TRAINING_SCHEMES = ("BF16", "FP8", "MXFP4")
# The end-to-end models whose commands export attention as sdpa.
_SDPA_MODELS = ("nemotron-asr-0.6b", "nemotron-3-nano-4b")
# The schemes in which a training step exports it so: a fused attention is
# lowered unquantized or with block scales.
_SDPA_TRAINING_SCHEMES = ("BF16", "MXFP4")
# Each end-to-end model and its extra flags.  Its inference compiles every
# stage its family has: a language model's prefill and decode, as one
# connected program.
_PROBES = (
    ("convnextv2-large", ""),
    ("modernbert-large", ""),
    ("whisper-large-v3", ""),
    ("nemotron-asr-0.6b", ""),
    ("sdxl-base-1.0", ""),
    ("flux-3-klein", ""),
    ("diffusiongemma-26b-a4b", ""),
    *((model, "") for model in _VISION_LANGUAGE_MODELS),
    ("gpt-oss-20b", _PROBE_LM),
    ("gemma-4-e4b", _PROBE_LM),
    ("deepseek-r1", _PROBE_LM),
    ("glm-5", _PROBE_LM),
    ("nanowhale-100m", _PROBE_LM),
    ("qwen3.5-9b", _PROBE_LM),
    ("rwkv7-g1l", _PROBE_LM),
    ("lfm3-1.7b", _PROBE_LM),
    ("nemotron-3-nano-4b", _PROBE_LM),
)
# The end-to-end models whose training step compiles.
_PROBE_TRAINING = ("nanowhale-100m", "nemotron-3-nano-4b")


def _probe(model, scheme, stage, extra):
    """The command of end-to-end ``model`` in ``scheme``: built from
    scripts/models/configs with random weights, each cut to a few layers of
    every kind (scripts/models), compiling ``stage`` ("" for every stage)
    with ``extra``, and sdpa attention for a model of ``_SDPA_MODELS``, in a
    training step under the schemes of ``_SDPA_TRAINING_SCHEMES``."""
    is_sdpa = model in _SDPA_MODELS and (
        stage != "training" or scheme in _SDPA_TRAINING_SCHEMES
    )
    return Command(
        model,
        scheme,
        _PROBE_ARRAY,
        f"{model}_{stage}" if stage else "",
        _PROBE
        + (f" --stage {stage}" if stage else "")
        + extra
        + (_SDPA if is_sdpa else "")
        + _PROBE_SCHEME_EXTRA.get(scheme, "")
        + (
            _TRAINING_MATRIX_INPUTS.get(scheme, "")
            if stage == "training"
            else ""
        )
        + _PROBE_ENTRY_EXTRA.get((model, scheme), ""),
    )


COMMANDS = _with_float32_twins(
    [
        # -- image and encoder models --
        Command("resnet18", "E4M3", "32,64", extra=_CALIBRATE),
        Command("resnet18", "P8_1", "16,16", extra=_IM2COL),
        Command("resnet18", "INT8", "16,16", extra=_IM2COL),
        Command(
            "resnet18", "MXINT8", "16,16", extra=_CALIBRATE + " " + _IM2COL
        ),
        Command("resnet18", "MXNF4", "64,64", extra=_CALIBRATE),
        Command("resnet50", "E4M3", "32,64", extra=_CALIBRATE),
        Command("resnet50", "MXNF4", "64,64", extra=_CALIBRATE),
        Command("mobilenet_v2", "MXINT8", "16,16", extra=_CALIBRATE),
        Command(
            "mobilebert",
            "E4M3",
            "16,16",
            "mobilebert_encoder",
            _SINGLE + " " + _CALIBRATE,
        ),
        Command("mobilebert", "P8_1", "16,16", "mobilebert_encoder", _SINGLE),
        Command("mobilebert", "INT8", "16,16", "mobilebert_encoder", _SINGLE),
        Command("mobilebert", "MXINT8", "16,16", "mobilebert_encoder", _SINGLE),
        Command("bert", "MXNF4", "64,64"),
        Command("vit", "MXNF4", "64,64", extra=_FP16 + " " + _CALIBRATE),
    ]
    + _with_sdpa_twins(
        [
            # -- Llama inference: the prefill and the decode step --
            # Prefill and decode: all NF4.
            Command("clm", "MXNF4", "64,64", "llama", _LLM + _BOOL_MASK),
            # Prefill: NF4 linears, int6 attention and lm_head activation.
            # Decode: NF4 weights under int6 activations, a KIVI cache.
            Command(
                "clm",
                "MXNF4",
                "64,64",
                "llama_mp",
                _LLM_MP + _KIVI + _BOOL_MASK,
            ),
            # Prefill: NF4 linears with outliers set aside, int6 attention
            # and lm_head activation.  Decode: NF4 weights under int6
            # activations, a KIVI cache.
            # With random weights two tiles of the prefill have more
            # outliers than room for them.  The rest stays dense, which
            # the check of the quantize and of its reader reports.
            Command(
                "clm",
                "MXNF4",
                "64,64",
                "llama_outlier_filter",
                _LLM_OUTLIER_FILTER + _KIVI + _BOOL_MASK,
            ),
            # Prefill and decode: BF16; an unquantized KV cache stays whole.
            Command("clm", "BF16", "64,64", "llama", _LLM),
        ]
    )
    + [
        # -- training: one AdamW step, compiled into gradient/, update/ --
        Command("clm", "BF16", "64,64", "llama_training", _LLM_TRAIN),
        # The same with its attention exported as sdpa: a flash kernel and
        # the kernel of its backward.
        Command(
            "clm", "BF16", "64,64", "llama_training_sdpa", _LLM_TRAIN + _SDPA
        ),
        Command(
            "clm",
            "BF16",
            "64,64",
            "llama_training_amp",
            _LLM_TRAIN_AUTOCAST,
        ),
        Command(
            "clm",
            "FP8",
            "64,64",
            "llama_training",
            _LLM_TRAIN + " " + _CALIBRATE + _TRAINING_MATRIX_INPUTS["FP8"],
        ),
        Command("clm", "MXFP4", "32,32", "llama_training", _LLM_TRAIN),
        Command(
            "clm", "MXFP4", "32,32", "llama_training_sdpa", _LLM_TRAIN + _SDPA
        ),
        Command("resnet18", "BF16", "64,64", "resnet18_training", _CNN_TRAIN),
        Command(
            "resnet18",
            "FP8",
            "64,64",
            "resnet18_training",
            _CNN_TRAIN + " " + _CALIBRATE + _TRAINING_MATRIX_INPUTS["FP8"],
        ),
    ]
    + [
        _probe(model, scheme, "training", _PROBE_TRAIN)
        for model in _PROBE_TRAINING
        for scheme in _PROBE_TRAINING_SCHEMES
    ]
    # -- end-to-end models --
    + [
        _probe(model, scheme, "", extra)
        for model, extra in _PROBES
        for scheme in _PROBE_SCHEMES
    ]
)

# The string hash seed every compile runs under.  Some models build their
# layers in the order of a set of strings (transformers' Gemma 4 and
# ModernBERT rotary embeddings), which follows the seed, so two builds of
# one source agree only under one seed.
HASH_SEED = "0"
# Timestamp folder format; lexicographic sort == chronological sort.
TS_FORMAT = "%Y-%m-%d_%H-%M-%S"
# The output folder ``--list`` names: ``<RUN_DIR>/<label>``.
RUN_DIR = "<run_dir>"
# The checks a run can make.
CHECKS = ("numerics", "baseline")
# The committed config, under ``CONFIGS``, each Hugging Face family of a CI
# model is built from with random weights (torchvision's families need
# none).
CI_CONFIGS = {
    "mobilebert": "mobilebert-uncased",
    "bert": "bert-base-uncased",
    "vit": "vit-base-patch16-224",
    "clm": "llama-3.1-8b",
}
CONFIGS = REPO_ROOT / "scripts" / "models" / "configs"
# The predicted cost ``compile_model.py --report`` prints.
REPORT_LINE = re.compile(
    r"\[report\] total_latency=(?P<total_latency>\S+) "
    r"dram_read=(?P<dram_read>\d+) dram_write=(?P<dram_write>\d+) "
    r"cpu_latency=(?P<cpu_latency>\d+) "
    r"accelerator_latency=(?P<accelerator_latency>\d+)"
)
# The same line behind the one with the program's folder, for each program.
CPU_LINE = re.compile(
    r"^\[report\] .* -> (?P<folder>.+)\n"
    r"\[report\] .*cpu_latency=(?P<cycles>\d+)",
    re.M,
)
# What ``compile_model.py --debug`` prints per program: how many of its
# kernels were checked, their results and how many fail, each finding (a
# result beyond its limit, a kernel that was not checked, or a converted GEMM
# that is off its prepared one), whether each output and state of a transformed
# program is within the limit, and each state it no longer writes; then its
# verdict.
KERNELS_LINE = re.compile(
    r"^(?:PASS|WARN) \S+: (\d+) of (\d+) kernels checked, (\d+) results, "
    r"(\d+) failing$",
    re.M,
)
# A finding, printed under ``kernel_check.BEYOND_LIMIT``.
FINDING_LINE = re.compile(r"^  (BEYOND LIMIT .*)$", re.M)
# A warning about ops that run in a way they should not: on the CPU, as no unit
# has the op, or not in its form, or as no kernel of it has a plan; or in other
# kernels, as the one that fusion chose cannot be written.  The values are
# right, and the program can be far slower.
FALLBACK_LINE = re.compile(
    r"((?:[^\s:]+, )*[^\s:]+: (?:no "
    r"(?:unit has this op(?: in its form)?|kernel has a plan), "
    r"so the CPU runs it|this kernel cannot be written).*)$",
    re.M,
)
# A state that one program does not see as another one leaves it.
LOST_STATE_LINE = re.compile(
    r"(\S+ does not see what \S+ writes into its state .*)$", re.M
)
VERDICT_LINE = re.compile(r"^Numerics check: (match|warnings|failed)", re.M)
OUTPUT_LINE = re.compile(
    r"^(?:INFO|WARN) transformed \S+ (?:output \d+|state \S+) "
    r"\((within|beyond) limit\)",
    re.M,
)
# An output of a transformed or a compiled program, or what it leaves in a
# state: rounding adds up over a whole program, so one beyond its limit is
# printed as information, and marked ``WARN`` from ``kernel_check.FAR_OFF`` on.
# Without a score, it has a NaN or another shape, or it had to be exact.
SCORE_LINE = re.compile(
    r"^(INFO|WARN) ((?:transformed )?\S+ (?:output \d+|state \S+))"
    r"(?: \(\w+ limit\))?: score (\S+) \(limit (\S+)\)",
    re.M,
)
NO_SCORE_LINE = re.compile(
    r"^WARN ((?:transformed )?\S+ (?:output \d+|state \S+)"
    r"(?: \(\w+ limit\))?: (?!score ).*)$",
    re.M,
)
# The scores of such outputs that were looked at, by entry (written by
# ``--accept_scores``) with a proof (written by hand): the cause, the largest
# score that ``rounding_check.py`` gives in 64 bits, and when and on which commit
# it ran.  And how much a score may grow until it is a finding.
ACCEPTED_SCORES = Path(__file__).with_name("accepted_scores.json")
MOST_GROWTH = 1.5
LOST_WRITE_LINE = re.compile(
    r"^FAIL transformed \S+ no longer writes .*$", re.M
)
# What ``compile_model.py --replay_decisions`` prints per kernel: replayed,
# or fell back to this tree's own decision, and why.
REPLAY_LINE = re.compile(
    r"^\[replay\] (?P<kernel>\S+): (?:replayed|fell back: (?P<reason>.*))$",
    re.M,
)
# The name, under an entry's folder in ``--decisions``, of the decisions
# recorded for it.
DECISIONS_FILE = "decisions.json"
# The lines of a failed build's run.log its error is told by.
ERROR_LINES = 20
# Build statuses that leave nothing to check.
BROKEN = ("error", "no_output")
# The signals that stop a run.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


assert len({_label(c) for c in COMMANDS}) == len(COMMANDS), (
    "COMMANDS have duplicate <network>/<scheme>/<unrolling> labels; give "
    "colliding commands distinct 'network' names"
)
assert set(_FLOAT32_TWINNED) <= {
    _label(c) for c in COMMANDS
}, "_FLOAT32_TWINNED names a label no command has"


def matches(label, pattern):
    """Does ``pattern`` select ``label`` (``network/scheme/unrolling``)?

    Matching is anchored at ``/`` segment boundaries, not raw substring: a
    single token matches a whole segment by prefix (so ``bert`` selects
    ``bert`` but not ``mobilebert_encoder``, while ``mobilebert`` still
    selects ``mobilebert_encoder`` and ``resnet`` selects both resnets); a
    ``a/b`` token matches as an anchored path whose last segment is a
    prefix and whose others are whole (``llama/BF16`` does not select
    ``llama_sdpa/BF16/64x64``).
    """
    segs = label.lower().split("/")
    parts = pattern.lower().strip("/").split("/")
    if len(parts) == 1:
        return any(s.startswith(parts[0]) for s in segs)
    return (
        len(parts) <= len(segs)
        and segs[: len(parts) - 1] == parts[:-1]
        and segs[len(parts) - 1].startswith(parts[-1])
    )


def _flag_values(argv, flag):
    """The values ``argv`` gives ``flag``, empty when it does not name it."""
    if flag not in argv:
        return []
    values = argv[argv.index(flag) + 1 :]
    return list(itertools.takewhile(lambda v: not v.startswith("--"), values))


def _vector_inputs(command, argv):
    """The dtypes the vector unit of ``command``'s build fetches: the matrix
    unit's inputs in ``argv`` unless it is MXNF4's, what its scheme adds
    (``SCHEME_VECTOR_INPUTS``), the model's dtype when it names one (a
    bfloat16 model on a float32 vector unit) and the vector unit's own."""
    matrix = _flag_values(argv, _MATRIX_INPUTS)
    if command.scheme == "MXNF4":
        matrix = []
    scheme = SCHEME_VECTOR_INPUTS.get(command.scheme, "").split()
    model = _flag_values(argv, _MODEL_DTYPE)
    own = _flag_values(argv, _VECTOR_DTYPE) or [_DEFAULT_VECTOR_DTYPE]
    return list(dict.fromkeys(matrix + scheme + model + own))


def _build(command, run_dir):
    """Expand a Command into ``(label, dest, argv)`` for this run.

    The argv runs this repo's compile_model.py with --model_output_dir pointed
    into the run folder; --dump_tensors is never added, and the compute graph
    is not drawn. ``--debug`` is always added: without it compile_model never
    evaluates the lowered graph, so the run checks codegen only and no numeric
    comparison happens at all.  The matrix unit takes the scheme's
    ``SCHEME_MATRIX_INPUTS`` unless the command names its own, and the vector
    unit fetches ``_vector_inputs``.
    """
    label = _label(command)
    dest = run_dir / label

    cols = int(command.unrolling.split(",")[1])
    argv = [sys.executable, str(COMPILE_MODEL), command.model]
    argv += ["--debug", "--no-draw_graph"]
    argv += shlex.split(SCHEME_ARGS[command.scheme].format(block=cols))
    argv += ["--pe_array_size", command.unrolling]
    argv += shlex.split(command.extra)
    if _MATRIX_INPUTS not in argv:
        argv += [_MATRIX_INPUTS, *SCHEME_MATRIX_INPUTS[command.scheme].split()]
    argv += [_VECTOR_INPUTS, *_vector_inputs(command, argv)]
    for flag, value in DEFAULT_TILER_ARGS.items():
        if flag not in argv:
            argv += [flag, value]
    if "--scratchpad_word_bytes" not in argv:
        width = int(cols * SCHEME_INPUT_BYTES[command.scheme])
        argv += ["--scratchpad_word_bytes", str(width)]
    for flag, ratio in SCHEME_UNIT_WIDTHS.get(command.scheme, {}).items():
        if flag not in argv:
            argv += [flag, str(int(cols * ratio))]
    argv += ["--model_output_dir", str(dest)]
    return label, dest, argv


def outputs(dest, names):
    """Finds the files named one of ``names`` that a command wrote.

    Args:
        dest: The command's output folder.
        names: The file names sought, e.g. ``model.txt``: one for inference,
            one per program (``gradient/``, ``update/``) for training.

    Returns:
        Their paths relative to ``dest``, sorted.
    """
    return sorted(
        p.relative_to(dest) for name in names for p in dest.rglob(name)
    )


def checksums(dest, name):
    """The checksum of the file ``name`` of each program that a command wrote,
    by the program's folder in ``dest``: two runs are compared by them
    (``compare_runs.py``)."""
    return {
        str(path.parent): hashlib.md5((dest / path).read_bytes()).hexdigest()
        for path in outputs(dest, (name,))
    }


@dataclass
class Build:
    """One command compiled.

    Attributes:
        status: ``ok``; ``warnings`` (its ``--debug`` check has
            findings); ``error`` (it exited non-zero); ``no_output`` (it
            wrote no ``model.txt``); or ``numeric_drift`` (its ``--debug``
            check failed or printed no verdict).
        dest: Its output folder.
        log: Its run.log.
        report: The predicted ``total_latency``, ``dram_read``,
            ``dram_write``, ``cpu_latency`` and ``accelerator_latency``;
            ``None`` when it printed none (a training step).
    """

    status: str
    dest: Path
    log: str
    report: dict | None

    @property
    def broken(self):
        """Whether it left nothing to check."""
        return self.status in BROKEN


@contextmanager
def locked(folder):
    """Holds ``folder``'s lock, so no two runs share it."""
    handle = open(folder / ".lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"another CI run is using {folder}")
    try:
        yield
    finally:
        handle.close()


class Compiles:
    """The compiles a run starts, so that a stopped run can end them.

    Each compile runs in a session of its own, so its process group holds it
    and whatever it starts. A group is signalled only while its leader is
    unreaped, so its id cannot have passed to another process.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.running = set()
        self.stopping = False

    def run(self, argv, **kwargs):
        """Runs a compile to its end.

        Args:
            argv: The command.
            **kwargs: Passed to ``subprocess.Popen``.

        Returns:
            Its exit code, or ``-SIGTERM`` when the run is stopping, in which
            case it is not started.
        """
        with self.lock:
            if self.stopping:
                return -signal.SIGTERM
            proc = subprocess.Popen(argv, start_new_session=True, **kwargs)
            self.running.add(proc.pid)
        # Wait without reaping: the group id stays this run's until it
        # leaves ``running``.
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
        with self.lock:
            if self.stopping:
                # End anything it started and left running.
                kill_group(proc.pid, signal.SIGKILL)
            self.running.discard(proc.pid)
        return proc.wait()

    def stop(self, grace=10):
        """Ends the running compiles, waits for them, and starts no more.

        Args:
            grace: Seconds a compile has to exit on SIGTERM before SIGKILL.
        """
        for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, None)):
            with self.lock:
                self.stopping = True
                for pid in self.running:
                    kill_group(pid, sig)
            deadline = time.time() + wait if wait else float("inf")
            while self.running and time.time() < deadline:
                time.sleep(0.1)


def kill_group(pid, sig):
    """Sends ``sig`` to the process group led by ``pid``, if it remains."""
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


COMPILES = Compiles()


def stop_on_signal(signum, frame):
    """Stops the run, leaving later stop signals no effect.

    Later signals reach a handler that does nothing, so the cleanup, which
    ends the compiles, runs whole. A handler, unlike ``SIG_IGN``, is not
    inherited by a compile started meanwhile, so that compile still ends on
    SIGTERM.

    Args:
        signum: The signal received.
        frame: Unused; the signal handler's signature requires it.
    """
    for sig in STOP_SIGNALS:
        if signal.getsignal(sig) is stop_on_signal:
            signal.signal(sig, lambda *_: None)
    # Not print(): the handler may interrupt a print to the same stream.
    name = signal.Signals(signum).name
    os.write(sys.stderr.fileno(), f"\nstopped by {name}\n".encode())
    raise SystemExit(128 + signum)


def compile_command(command, run_dir, args, extra=()):
    """Compiles ``command`` into ``<run_dir>/<label>``.

    Its argv is ``_build``'s, with ``--report`` unless it is a training
    step (which takes none), random weights from its committed config for
    a CI model (one without ``--random_weights`` of its own) unless
    ``--real_weights``, and ``extra``.

    Args:
        command: The ``Command``.
        run_dir: The folder its output folder goes under.
        args: The parsed command line (``threads``, ``real_weights``).
        extra: More flags.

    Returns:
        The ``Build``.
    """
    _, dest, argv = _build(command, run_dir)
    argv.append("--report")
    if not args.real_weights and "--random_weights" not in argv:
        argv.append("--random_weights")
        if command.model in CI_CONFIGS:
            config = CONFIGS / CI_CONFIGS[command.model]
            argv += ["--model_name_or_path", str(config)]
    argv += extra
    env = dict(os.environ, PYTHONHASHSEED=HASH_SEED)
    # A thread that waits for the others sleeps: spinning, it takes the core of
    # the one it waits for when the machine is busy.
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if args.threads is not None:
        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            env[var] = str(args.threads)
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "run.log", "w") as log:
        log.write(f"$ {shlex.join(argv)}\n\n")
        log.flush()
        code = COMPILES.run(
            argv, cwd=dest, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    log = (dest / "run.log").read_text()
    found = REPORT_LINE.search(log)
    report = found.groupdict() if found else None
    verdict = VERDICT_LINE.search(log)
    verdict = verdict.group(1) if verdict else None
    if code != 0:
        status = "error"
    elif not outputs(dest, ("model.txt",)):
        status = "no_output"
    elif verdict == "match":
        status = "ok"
    elif verdict == "warnings":
        status = "warnings"
    else:
        status = "numeric_drift"
    return Build(status, dest, log, report)


def connected_violations(dest):
    """What breaks the connected check (``connected.py``) among the
    programs a build wrote: one line per violation, none for a single
    program.  A program is named by its folder, the top one ``(top)``."""
    # Deferred: connected loads torch and the compiler package, which only
    # the numeric check needs.
    import connected

    folders = {}
    for path in outputs(dest, ("model.txt",)):
        name = "(top)" if path.parent == Path(".") else str(path.parent)
        folders[name] = dest / path.parent
    if len(folders) < 2:
        return []
    programs = connected.read_programs(folders)
    return connected.check(programs, connected.STATE).violations


def compare_costs(dest):
    """Compares the price of each kernel with what the estimator counts for it
    (``kernel_costs``), in each program a build wrote.

    Returns:
        The number of kernels compared, and a line per mismatch, behind the
        folder of its program when there are several. A program without a
        report has a line too: there is nothing to compare its prices with.
    """
    folders = [p.parent for p in outputs(dest, ("model.txt",))]
    compared, lines = 0, []
    for folder in folders:
        found = ["has no report of the estimator's counts"]
        if (dest / folder / kernel_costs.KERNEL_ROWS).exists():
            found = kernel_costs.cost_mismatches(dest / folder)
            compared += len(kernel_costs.compared_kernels(dest / folder))
        named = len(folders) > 1
        lines += [f"{folder}: {line}" if named else line for line in found]
    return compared, lines


def accepted_scores():
    """The entries of ``ACCEPTED_SCORES``, by label."""
    if not ACCEPTED_SCORES.exists():
        return {}
    return json.loads(ACCEPTED_SCORES.read_text())


def numeric_findings(build, expected_failure="", accepted=None, is_strict=True):
    """What the numeric check found on a build.

    Args:
        build: The ``Build``.
        expected_failure: The regex its run.log matches when it fails as
            the command expects (XFAIL); a build that then compiles and
            passes its check (PASS or WARN) is XPASS.  Empty for a command
            expected to compile.
        accepted: The entry's accepted ``scores`` and their ``cause``
            (``ACCEPTED_SCORES``); None for none.
        is_strict: Whether an output that has no accepted score may be only
            ``MOST_GROWTH`` times as far off as its limit; else it is a finding
            where ``compile_model.py`` marks it.

    Returns:
        ``compiled``; ``error`` (the end of its run.log) when it did not
        compile; else ``verified`` (its ``--debug`` check held, findings
        aside), ``checked`` (``[checked, total]`` of the compiled
        kernels), ``kernels`` (``[passing, total]`` of their results),
        ``findings`` (each result beyond its limit, each kernel that was not
        checked, each converted GEMM that is off its prepared one, each warning
        of ``FALLBACK_LINE`` and ``LOST_STATE_LINE``, and each output and final
        state of a transformed or a compiled program that is over
        ``MOST_GROWTH`` times as far off as accepted, or has no score),
        ``scores`` (of the outputs and states beyond their limit), ``outputs``
        (``[within, total]``: those of the transformed programs within the
        limit), ``lost_writes`` (each state a transformed program no longer
        writes), ``connected`` (the connected check's violations),
        ``costs_compared`` (the number of
        kernels) and ``cost_mismatches``; and its ``verdict``: PASS when
        it compiled, verified with no finding, connected and its costs
        agree, WARN (passed with warnings) when
        only findings stand against it, else FAILED,
        or XFAIL / XPASS against ``expected_failure`` (a FAILED build
        stays FAILED).
    """
    found = {"compiled": not build.broken}
    if build.broken:
        found["error"] = build.log.splitlines()[-ERROR_LINES:]
        expected = expected_failure and re.search(expected_failure, build.log)
        found["verdict"] = "XFAIL" if expected else "FAILED"
        return found
    counts = [map(int, line) for line in KERNELS_LINE.findall(build.log)]
    checked, kernels, results, failing = map(sum, zip((0,) * 4, *counts))
    grades = OUTPUT_LINE.findall(build.log)
    found["verified"] = build.status in ("ok", "warnings")
    found["checked"] = [checked, kernels]
    found["kernels"] = [results - failing, results]
    fallbacks = dict.fromkeys(FALLBACK_LINE.findall(build.log))
    found["findings"] = [*FINDING_LINE.findall(build.log), *fallbacks]
    found["findings"] += LOST_STATE_LINE.findall(build.log)
    found["findings"] += NO_SCORE_LINE.findall(build.log)
    found["scores"] = {}
    accepted = accepted or {}
    for mark, output, score, limit in SCORE_LINE.findall(build.log):
        score, limit = float(score), float(limit)
        if score <= limit:
            continue
        found["scores"][output] = score
        known = accepted.get("scores", {}).get(output)
        if known is None and not is_strict and mark == "INFO":
            continue
        known = limit if known is None else known
        if not score <= MOST_GROWTH * known:
            cause = accepted.get("cause", "")
            found["findings"].append(
                f"{output}: score {score:g}, accepted {known:g}"
                + (f" ({cause})" if cause else "")
            )
    found["outputs"] = [grades.count("within"), len(grades)]
    found["lost_writes"] = LOST_WRITE_LINE.findall(build.log)
    found["connected"] = connected_violations(build.dest)
    found["costs_compared"], found["cost_mismatches"] = compare_costs(
        build.dest
    )
    broken = found["connected"] or found["cost_mismatches"]
    # A check that compared nothing has not passed.
    if not found["verified"] or not checked or broken:
        found["verdict"] = "FAILED"
    else:
        # The compile also counts what is accepted here.
        found["verdict"] = "WARN" if found["findings"] else "PASS"
    if expected_failure and found["verdict"] != "FAILED":
        found["verdict"] = "XPASS"
    return found


def replay_comparison(own, replayed):
    """How the build with replayed decisions differs from the entry's own.

    Returns:
        Whether it compiled (else its ``error``); whether any ``model.txt``
        changed (after ``canon_model`` renames its values; the diff goes to
        ``replay.diff`` beside the replayed build); the predicted cost of
        each, both priced by this tree's estimator; and the kernels
        ``replayed`` and ``not_replayed`` (``[kernel, reason]``).
    """
    found = {"compiled": not replayed.broken}
    if replayed.broken:
        found["error"] = replayed.log.splitlines()[-ERROR_LINES:]
        return found
    olds = outputs(own.dest, ("model.txt",))
    news = outputs(replayed.dest, ("model.txt",))
    diff = []
    changed = olds != news
    for program in sorted(set(olds) & set(news)):
        before = canon_model.canonicalize((own.dest / program).read_text())
        after = canon_model.canonicalize(
            (replayed.dest / program).read_text(), before
        )
        changed = changed or not canon_model.compare(before, after).equal
        diff += difflib.unified_diff(
            before.text.splitlines(),
            after.text.splitlines(),
            f"own/{program}",
            f"replayed/{program}",
            lineterm="",
        )
    if diff:
        (replayed.dest / "replay.diff").write_text("\n".join(diff) + "\n")
    kernels = list(REPLAY_LINE.finditer(replayed.log))
    found["model_txt_changed"] = changed
    found["cost"] = {"own": own.report, "replayed": replayed.report}
    found["priced_by"] = "this tree's estimator"
    found["replayed"] = sum(1 for k in kernels if k["reason"] is None)
    found["not_replayed"] = [
        [k["kernel"], k["reason"]] for k in kernels if k["reason"] is not None
    ]
    return found


def check_entry(command, run_dir, args):
    """Compiles one entry and makes the checks ``--check`` names on it.

    Returns:
        Its ``results.json`` entry: argv, folder, status and predicted
        cost, by program the checksum of its text and the cycles of the CPU;
        under ``numerics`` its findings (``numeric_findings``); under
        ``baseline`` the replay's comparison (``replay_comparison``), or
        ``no recorded decisions``.
    """
    label = _label(command)
    own = compile_command(command, run_dir, args)
    entry = {
        "argv": shlex.split(own.log.splitlines()[0].removeprefix("$ ")),
        "dir": str(own.dest),
        "status": own.status,
        "cost": own.report,
        "model.txt": checksums(own.dest, "model.txt"),
        "cpu_cycles": {
            os.path.relpath(line["folder"], own.dest): int(line["cycles"])
            for line in CPU_LINE.finditer(own.log)
        },
    }
    if "numerics" in args.check:
        entry["numerics"] = numeric_findings(
            own, command.expected_failure, accepted_scores().get(label)
        )
    if "baseline" in args.check:
        decisions = Path(args.decisions or "") / label / DECISIONS_FILE
        if args.decisions is None or not decisions.exists():
            entry["baseline"] = "no recorded decisions"
        elif own.broken:
            entry["baseline"] = "does not compile"
        else:
            replayed = compile_command(
                command,
                run_dir / "replayed",
                args,
                ["--replay_decisions", str(decisions)],
            )
            entry["baseline"] = replay_comparison(own, replayed)
            entry["baseline"]["decisions"] = str(decisions)
    return entry


def report_lines(results):
    """The report: one line per entry with its build, numeric verdict,
    kernels and outputs passing, connected-check violations and replay
    comparison, and under it each finding and each kernel whose price is
    not what the estimator counts."""
    lines = []
    for label, entry in results.items():
        found = entry.get("numerics", {"verdict": entry["status"]})
        line = f"{found['verdict']:<7} {label}: {entry['status']}"
        if "kernels" in found:
            line += (
                f" checked {found['checked'][0]} of {found['checked'][1]}"
                f" kernels, results"
                f" {found['kernels'][0]}/{found['kernels'][1]}"
                f", outputs {found['outputs'][0]}/{found['outputs'][1]}"
                f", costs of {len(found['cost_mismatches'])} of"
                f" {found['costs_compared']} kernels differ"
                f", {len(found['connected'])} connected violations"
            )
        elif "compiled" in found and not found["compiled"]:
            error = found["error"][-1] if found["error"] else ""
            line += f" does not compile: {error}"
        lines.append(line)
        lines += [f"    finding: {f}" for f in found.get("findings", [])]
        lines += [f"    cost: {c}" for c in found.get("cost_mismatches", [])]
        replay = entry.get("baseline")
        if isinstance(replay, dict) and replay["compiled"]:
            cost = replay["cost"]
            lines.append(
                f"    replayed decisions: model.txt "
                f"{'changed' if replay['model_txt_changed'] else 'same'}; "
                f"cost own {cost['own']} -> replayed {cost['replayed']}; "
                f"{replay['replayed']} kernels replayed, "
                f"{len(replay['not_replayed'])} not"
            )
        elif replay is not None:
            lines.append(f"    replayed decisions: {replay}")
    return lines


def failed(entry):
    """Whether an entry fails the run: its numeric verdict is FAILED or
    XPASS, or, when the numeric check was not made, it does not compile.
    An entry passed with warnings (WARN) or failing as expected (XFAIL)
    does not."""
    if "numerics" not in entry:
        return entry["status"] in BROKEN
    return entry["numerics"]["verdict"] in ("FAILED", "XPASS")


def accept_scores(results):
    """Writes the scores of a run's entries into ``ACCEPTED_SCORES``, each
    with what was noted for the entry."""
    accepted = accepted_scores()
    for label, entry in results.items():
        if "scores" not in entry.get("numerics", {}):
            continue
        noted = accepted.pop(label, {})
        if scores := entry["numerics"]["scores"]:
            accepted[label] = {"cause": "", **noted, "scores": scores}
    accepted = {label: accepted[label] for label in sorted(accepted)}
    ACCEPTED_SCORES.write_text(json.dumps(accepted, indent=1) + "\n")


def run(args, out, commands):
    """Checks every command, ``--jobs`` at a time, and writes
    ``report.txt`` and ``results.json``; returns the exit code."""
    run_dir = out / datetime.now().strftime(TS_FORMAT)
    run_dir.mkdir()
    print(f"model checks ({', '.join(args.check)}) -> {run_dir}", flush=True)
    results = {}
    pool = ThreadPoolExecutor(args.jobs)
    try:
        futures = {
            pool.submit(check_entry, command, run_dir, args): _label(command)
            for command in longest_first(commands)
        }
        for done, future in enumerate(as_completed(futures), 1):
            label = futures[future]
            results[label] = future.result()
            print(f"[{done}/{len(futures)}] {label}", flush=True)
    except BaseException:
        # Stopped or crashed: end the running compiles, which the pool
        # would otherwise wait out.
        COMPILES.stop()
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    results = {_label(c): results[_label(c)] for c in commands}
    (run_dir / "results.json").write_text(json.dumps(results, indent=1))
    if args.accept_scores:
        accept_scores(results)
    count = sum(failed(entry) for entry in results.values())
    warned = sum(
        entry.get("numerics", {}).get("verdict") == "WARN"
        for entry in results.values()
    )
    lines = report_lines(results)
    with_warnings = f"{warned} passed with warnings"
    lines.append(
        f"RESULT: FAIL ({count} FAILED, {with_warnings})"
        if count
        else f"RESULT: PASS ({with_warnings})"
    )
    report = "\n".join(lines) + "\n"
    (run_dir / "report.txt").write_text(report)
    print("\n" + report)
    return 1 if count else 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        help="Folder for runs (created if missing); one run uses it at a "
        "time.",
    )
    parser.add_argument(
        "--check",
        nargs="+",
        choices=CHECKS,
        default=["numerics"],
        help="The checks to make: numerics, baseline, or both (default: "
        "numerics).",
    )
    parser.add_argument(
        "--decisions",
        help="Folder of recorded decisions, <label>/decisions.json per "
        "entry, which --check baseline replays.",
    )
    parser.add_argument(
        "--accept_scores",
        action="store_true",
        help="Accept the scores of this run's outputs that are beyond their "
        f"limit: write them to {ACCEPTED_SCORES.name}.",
    )
    parser.add_argument(
        "--real_weights",
        action="store_true",
        help="Load each CI model's real checkpoint instead of random "
        "weights from its committed config.",
    )
    parser.add_argument(
        "--only",
        action="append",
        metavar="SUBSTR",
        help="Run only commands whose <network>/<scheme>/<unrolling> label "
        "SUBSTR selects (see matches(); repeatable).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print each command's argv, one per line, and exit.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Entries to check at once.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="CPU threads each command may use (OMP / MKL / OpenBLAS); "
        "unset leaves each command its default.",
    )
    args = parser.parse_args()

    commands = selected(COMMANDS, args.only, _BY_HAND)

    if args.list:
        for command in commands:
            _, _, argv = _build(command, Path(RUN_DIR))
            print(shlex.join(argv))
        return 0

    if not args.output_dir:
        parser.error("output_dir is required (unless --list)")
    if not commands:
        parser.error(f"--only {args.only} matched no commands")

    # Exit through the cleanup below when the run is stopped. A signal
    # already ignored, as nohup ignores SIGHUP, stays ignored.
    for sig in STOP_SIGNALS:
        if signal.getsignal(sig) is not signal.SIG_IGN:
            signal.signal(sig, stop_on_signal)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # The compiles write no bytecode into this tree.
    os.environ.setdefault("PYTHONPYCACHEPREFIX", str(out / "pycache"))
    with locked(out):
        return run(args, out, commands)


if __name__ == "__main__":
    sys.exit(main())
