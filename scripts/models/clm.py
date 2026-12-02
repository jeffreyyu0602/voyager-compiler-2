"""Causal-LM family (``compile_model.py clm``).

Any Hugging Face causal LM -- attention, sliding-window, latent (MLA),
linear-attention or convolution layers -- compiles as one ``Program`` over
its stages (``causal_lm_stages``): the prefill and the decode step over one
static cache, both keeping only the last position's logits
(``logits_to_keep=1``) so the vocabulary projection lowers as a
matrix-vector product, or its training graphs.  ``--stage prefill``
compiles the prefill; ``--stage decode`` the prefill and the decode step
whose cache it fills, as one connected program, the decode into the output
folder and the prefill into ``prefill/``; ``--stage training`` one training
step; with ``--autocast``, a mixed-precision one: float32 parameters and
optimizer state, the forward under ``torch.autocast`` in
``--model_dtype``.  A decode of ``--decode_tokens`` tokens is a
speculative-decoding verification step, and ``--kv_cache kivi`` stores its
cache in KIVI's 2-bit format.
"""

import copy
import dataclasses
import functools
import math
import os
import sys
from contextlib import contextmanager
from unittest.mock import patch

import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    masking_utils,
)

from voyager_compiler import (
    Program,
    Stage,
    causal_lm_stages,
    merge_sibling_linears,
    quantizes_kv_cache,
    split_kv_cache,
)
from voyager_compiler.cli_args import model_dtype
from voyager_compiler.codegen import match_and_fuse_rms_norm
from voyager_compiler.driver import Family
from voyager_compiler.quantization import TRAINING

from . import config_dir

# ``set_qconfig`` lives in the language-modeling example, not the package.
sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__), "../../examples/language_modeling"
        )
    )
)
from quantization_configs import (  # noqa: E402
    KIVI_BLOCK_SIZE,
    KIVI_CACHE_BITS,
    QUANTIZATION_CONFIGS,
    annotate_attention_mask,
    annotate_kivi_cache,
    set_kivi_attention_qconfig,
    set_qconfig,
    set_residual_attention_qconfig,
)

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B"

# Generation slots the decode KV cache holds beyond the prefilled context.
DECODE_MAX_GEN = 128

# The rotary embedding's ``inv_freq @ position`` matmul is not an MXU op and
# stays unquantized.  A regex, because the nesting above it varies: the
# stage wrapper adds a ``model.`` level and a vision-language model a
# ``language_model.`` one.
ROTARY_SCOPE = r"model\.rotary_emb"

# The scale format of the 2-bit KV cache the compiler lowers: the format of
# the block scale the fused dequantize reads the group scale beside.
KIVI_SCALE = "fp8_e5m3"

# The inference stages, in the order they run.
STAGES = ("prefill", "decode")

# Tokens of the example the RMSNorm pattern is traced with in a graph that
# is not a decode step; the pattern only fixes the hidden size.
_NORM_EXAMPLE_TOKENS = 128


def auto_model_class(config):
    """The auto class a checkpoint of ``config`` loads through: a
    vision-language checkpoint registers only under the image-text-to-text
    class, and is driven text-only; everything else is a causal LM.  A
    repository's own model code names its classes in ``auto_map``."""
    registered = type(config) in AutoModelForCausalLM._model_mapping
    remote = "AutoModelForCausalLM" in getattr(config, "auto_map", {})
    if registered or remote:
        return AutoModelForCausalLM
    return AutoModelForImageTextToText


def load_model(
    name,
    *,
    dtype,
    attn_implementation,
    num_hidden_layers=None,
    random_weights=False,
    trust_remote_code=False,
    reduce_config=None,
):
    """The language model ``name`` names and its tokenizer.

    Args:
        name: Hub id or local path of the checkpoint, or of the config alone
            under ``random_weights``.
        dtype: The dtype to load the weights in.
        attn_implementation: Hugging Face's attention implementation.
        num_hidden_layers: Keep only the first this many decoder layers;
            None for all.
        random_weights: Build the model from its config with random weights,
            unquantized, and load no tokenizer (``None``).
        trust_remote_code: Run the repository's own model code.
        reduce_config: Called with the text config before the model is
            built, to cut it to fewer layers of each kind; None for none.

    Returns:
        ``(model, tokenizer)``, the model in eval mode.
    """
    config = AutoConfig.from_pretrained(
        name, trust_remote_code=trust_remote_code
    )
    text_config = config.get_text_config()
    if num_hidden_layers:
        text_config.num_hidden_layers = num_hidden_layers
        # StaticCache sizes itself from layer_types, which num_hidden_layers
        # does not truncate (Qwama-0.5B: 2 layers, 24 cache entries).
        if getattr(text_config, "layer_types", None):
            text_config.layer_types = text_config.layer_types[
                :num_hidden_layers
            ]
    if reduce_config is not None:
        reduce_config(text_config)
    auto_class = auto_model_class(config)
    if random_weights:
        # A checkpoint's quantization (FP8 blocks) describes its stored
        # weights only: random weights are built unquantized.
        for holder in (config, text_config):
            if hasattr(holder, "quantization_config"):
                delattr(holder, "quantization_config")
        model = auto_class.from_config(
            config,
            dtype=dtype,
            attn_implementation=attn_implementation,
            trust_remote_code=trust_remote_code,
        ).eval()
        return model, None
    model = auto_class.from_pretrained(
        name,
        config=config,
        dtype=dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(name)
    return model, tokenizer


def prompt_ids(tokenizer, length, vocab_size=None):
    """The first ``length`` tokens of wikitext-2's test split, ``[1,
    length]``; with no tokenizer, ``length`` random tokens below
    ``vocab_size``, the same on every call."""
    if tokenizer is None:
        generator = torch.Generator().manual_seed(0)
        return torch.randint(0, vocab_size, (1, length), generator=generator)
    test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    encodings = tokenizer("\n\n".join(test["text"]), return_tensors="pt")
    return encodings.input_ids[:, :length]


def max_cache_len(context_length, residual_length, vector_lanes):
    """Context plus generation budget, rounded up to a multiple of the
    vector lanes so the KV tensors stay block-aligned, and to a whole
    number of ``residual_length`` chunks when one is given."""
    block = math.lcm(vector_lanes, residual_length or 1)
    raw = context_length + DECODE_MAX_GEN
    return -(-raw // block) * block


@contextmanager
def sdpa_is_causal():
    """Export sdpa attention with ``is_causal`` instead of a materialized
    causal mask.  transformers builds the mask whenever it is tracing: it
    refuses the ``is_causal`` skip, since a baked-in flag would be wrong for
    a variable-length graph, and it cannot run the check that the batch
    holds no packed sequences.  A fixed-length, single-sequence prefill
    export wants the flag and has no packing.  A sliding-window layer whose
    window is shorter than the sequence keeps its mask."""

    def skip(padding_mask, query_length, kv_length, kv_offset, window=None):
        return (
            query_length == kv_length
            and (window is None or kv_length < window)
            and (padding_mask is None or bool(padding_mask.all()))
        )

    with (
        patch.object(masking_utils, "_ignore_causal_mask_sdpa", skip),
        patch.object(
            masking_utils, "find_packed_sequence_indices", lambda ids: None
        ),
    ):
        yield


def _check_kivi(residual_length):
    """Raise unless a KIVI cache has a ``residual_length`` that is a
    multiple of the 2-bit group."""
    if residual_length is None:
        raise ValueError(
            "a KIVI cache takes --residual_length: its groups run along "
            "the positions"
        )
    if residual_length % KIVI_BLOCK_SIZE:
        raise ValueError(
            f"--residual_length {residual_length} is not a multiple "
            f"of the {KIVI_BLOCK_SIZE}-token KIVI group"
        )


def _under_autocast(model, dtype):
    """``model``'s forward, run under ``torch.autocast`` in ``dtype`` on
    the device its parameters are on."""
    forward = model.forward

    @functools.wraps(forward)
    def autocast_forward(*args, **kwargs):
        device = next(model.parameters()).device.type
        with torch.autocast(device, dtype=dtype):
            return forward(*args, **kwargs)

    return autocast_forward


class CausalLM(Family):
    """A Hugging Face causal LM as one ``Program``: the inference stages
    ``--stage`` selects, or the training graphs.

    Every stage quantizes as the quantizer says, the rotary embedding's
    matmul excepted, and under ``--quantize_linears_only`` every other
    matmul too; the prefill and decode add ``--qconfig``'s table, one for
    both or one each.  Under
    ``--residual_length``, a decode cache the attention reads quantized is
    split into completed chunks and a full-precision residual
    (``split_kv_cache``), its attention's residual halves unquantized, and
    the prefill splits its writes alike; without the flag the caches stay
    whole, and ``transform`` splits a cache whose blocks run along the
    positions.  Under ``--kv_cache kivi`` the main caches are quantized to 2
    bits, which needs ``--residual_length``.  Each graph's RMSNorms are
    fused before quantization; under ``--quantize_attention_mask`` the
    prefill's causal mask, when a constant, is int1; under
    ``--merge_linears`` each inference graph runs the linears reading one
    input as one GEMM over its own stacked copy of their weights, which no
    other graph shares.

    A subclass built from a committed config names it (``CONFIG``), says
    whether it needs its repository's code (``REMOTE_CODE``) and cuts it
    to the layers compiled (``reduce_config``).
    """

    stages = STAGES
    trains = True
    # The committed config folder (``test/models/configs``) a model of the
    # family is built from with random weights; None for a checkpoint.
    CONFIG = None
    # Whether the config needs its repository's model code.
    REMOTE_CODE = False

    @staticmethod
    def add_args(parser):
        parser.add_argument(
            "--kv_cache",
            default=None,
            choices=["kivi"],
            help=(
                "Store a decode stage's KV cache in KIVI's 2-bit format "
                "(requires --residual_length); by default it is stored as "
                "the qconfig quantizes it."
            ),
        )
        parser.add_argument(
            "--decode_tokens",
            type=int,
            default=1,
            help=(
                "Positions a decode step writes at once; above one, a "
                "speculative-decoding verification step over that many "
                "draft tokens."
            ),
        )
        parser.add_argument(
            "--residual_length",
            type=int,
            default=None,
            help=(
                "Positions of every quantized KV cache kept in full "
                "precision while their chunk fills, a multiple of the "
                "64-token KIVI group.  Without it only a cache whose "
                "quantization blocks run along the positions is split, by "
                "one lane block; a KIVI cache requires it."
            ),
        )
        parser.add_argument(
            "--qconfig",
            nargs="+",
            default=None,
            choices=sorted(QUANTIZATION_CONFIGS),
            help=(
                "Named per-operand qconfig table for LLMs (from "
                "examples/language_modeling/quantization_configs.py): one "
                "name for every inference stage, or one per stage, the "
                "prefill's then the decode's.  The training graphs take "
                "none."
            ),
        )
        parser.add_argument(
            "--autocast",
            action="store_true",
            help=(
                "Train in mixed precision (--stage training): the "
                "parameters and the optimizer's state stay float32 and the "
                "forward runs under torch.autocast in --model_dtype."
            ),
        )
        parser.add_argument(
            "--quantize_linears_only",
            action="store_true",
            help=(
                "Quantize only the linear layers: the attention's matmuls "
                "keep the model's dtype."
            ),
        )

    @staticmethod
    def reduce_config(text_config):
        """Cut the text config to the layers compiled; ``CausalLM`` keeps
        ``--num_hidden_layers``' cut alone."""

    @classmethod
    def check_args(cls, args, parser):
        super().check_args(args, parser)
        if cls.CONFIG is not None and not args.random_weights:
            parser.error(
                f"{args.model} is built from its config: pass --random_weights"
            )
        if args.autocast and args.stage != TRAINING:
            parser.error("--autocast trains: it needs --stage training")
        if "decode" not in cls.selected(args.stage) and (
            args.kv_cache is not None or args.decode_tokens != 1
        ):
            parser.error("--kv_cache and --decode_tokens set a decode stage")
        if args.qconfig is not None and len(args.qconfig) > 1:
            if len(args.qconfig) != len(cls.stages):
                parser.error(
                    f"--qconfig takes one name, or one per stage "
                    f"({', '.join(cls.stages)}): got {len(args.qconfig)}"
                )
            if cls.selected(args.stage) != cls.stages:
                parser.error(
                    f"--qconfig names a table per stage, but --stage "
                    f"{args.stage} compiles "
                    f"{', '.join(cls.selected(args.stage))}"
                )

    def __init__(self, args, config):
        super().__init__(args, config)
        name = args.model_name_or_path
        if name is None:
            name = (
                DEFAULT_MODEL
                if self.CONFIG is None
                else config_dir(self.CONFIG)
            )
        self.model, self.tokenizer = load_model(
            name,
            dtype=torch.float32 if args.autocast else model_dtype(args),
            attn_implementation=args.attn_implementation,
            num_hidden_layers=args.num_hidden_layers,
            random_weights=args.random_weights,
            trust_remote_code=self.REMOTE_CODE,
            reduce_config=self.reduce_config,
        )
        self.vocab_size = self.model.config.get_text_config().vocab_size
        # The training graphs take no KV cache: a ``use_cache`` flag among
        # the example inputs would become a non-tensor input of the
        # gradient program.  The stages pass their own ``use_cache``.
        self.model.config.use_cache = False
        if args.autocast:
            self.model.forward = _under_autocast(self.model, model_dtype(args))

    @functools.cached_property
    def inputs(self):
        """By stage name, the inputs each is compiled and calibrated on: the
        ``--context_length`` prompt, and the tokens after it; and the
        training graphs' batch, the prompt as both input and labels."""
        length = self.args.context_length
        tokens = self.args.decode_tokens
        prompt = prompt_ids(self.tokenizer, length + tokens, self.vocab_size)
        return {
            "prefill": {
                "input_ids": prompt[:, :length],
                "cache_position": torch.arange(length),
            },
            "decode": {
                "input_ids": prompt[:, length:],
                "cache_position": torch.arange(length, length + tokens),
            },
            TRAINING: {
                "input_ids": prompt[:, :length],
                "labels": prompt[:, :length],
            },
        }

    def _quantizers(self, quantizer):
        """The quantizer of each stage and of the training graphs."""
        args = self.args
        quantizer.set_module_name_object_type_order(
            ROTARY_SCOPE, torch.ops.aten.matmul.default, 0, None
        )
        if args.quantize_linears_only:
            quantizer.set_object_type(torch.ops.aten.matmul.default, None)
        quantizers = {
            name: copy.deepcopy(quantizer) for name in (*STAGES, TRAINING)
        }
        if args.qconfig is not None:
            # One name is every stage's table; else one per stage, in order.
            tables = (
                args.qconfig * len(STAGES)
                if len(args.qconfig) == 1
                else args.qconfig
            )
            for name, table in zip(STAGES, tables):
                set_qconfig(quantizers[name], QUANTIZATION_CONFIGS[table])
        return quantizers

    def _rewrite(self, quantizers):
        """The rewrite each exported stage takes before it is prepared (see
        the class docstring).  The decode is rewritten first: the prefill
        splits its cache writes as the decode's cache was split."""
        args, model = self.args, self.model
        kivi = args.kv_cache == "kivi"
        tokens = args.decode_tokens
        length = args.residual_length
        # get_decoder() is the text decoder, wherever the model nests it.
        # The pattern is its first layer's first own RMSNorm, whatever the
        # model names it (``input_layernorm``, Nemotron-H's ``norm``,
        # LFM's ``operator_norm``).
        layer = model.get_decoder().layers[0]
        norms = [
            child
            for child in layer.children()
            if type(child).__name__.endswith("RMSNorm")
        ]
        if not norms:
            raise NotImplementedError(
                f"{type(layer).__name__} holds no RMSNorm of its own to fuse"
            )
        layernorm = norms[0]
        split = {"done": False}

        def rewrite(gm, name):
            seq = tokens if name == "decode" else _NORM_EXAMPLE_TOKENS
            example_input = torch.randn(
                1, seq, layernorm.weight.shape[-1], dtype=model.dtype
            )
            match_and_fuse_rms_norm(gm, layernorm, (example_input,))
            if args.merge_linears:
                merge_sibling_linears(gm)
            if name == "prefill":
                if args.quantize_attention_mask:
                    annotate_attention_mask(gm)
                if split["done"]:
                    split_kv_cache(gm, length, 0)
                return
            if kivi:
                _check_kivi(length)
            if length is not None and (
                kivi or quantizes_kv_cache(gm, quantizers["decode"])
            ):
                if args.context_length % length + tokens > length:
                    raise ValueError(
                        f"a {tokens}-token step from position "
                        f"{args.context_length} crosses a {length}-position "
                        "residual chunk boundary"
                    )
                split_kv_cache(gm, length, 0)
                split["done"] = True
            if kivi:
                set_kivi_attention_qconfig(quantizers["decode"])
                annotate_kivi_cache(gm, KIVI_CACHE_BITS, KIVI_SCALE)
            elif split["done"]:
                set_residual_attention_qconfig(quantizers["decode"])

        return rewrite

    def program(self, quantizer, names):
        args = self.args
        quantizers = self._quantizers(quantizer)
        if names == (TRAINING,):
            return Program(
                self.model,
                quantizers,
                {},
                training=Stage(self.model, kwargs=self.inputs[TRAINING]),
                config=self.config,
                model_dtype=model_dtype(self.args),
                backward_override=args.backward_override,
            )
        stages = causal_lm_stages(
            self.model,
            max_prompt=args.context_length,
            cache_len=max_cache_len(
                args.context_length,
                args.residual_length,
                self.config.vector_lanes,
            ),
            decode_tokens=args.decode_tokens,
        )
        stages = {
            name: dataclasses.replace(stage, kwargs=self.inputs[name])
            for name, stage in stages.items()
            if name in names
        }
        return Program(
            self.model,
            quantizers,
            stages,
            rewrite=self._rewrite(quantizers),
            config=self.config,
            model_dtype=model_dtype(self.args),
        )

    def calibration(self, names):
        """The prompt's prefill and, with a decode stage, the tokens after
        it, ``--calibration_steps`` times, so the fake-quants see real
        cache contents; for training, a training step on the batch."""
        calls = [(name, (), self.inputs[name]) for name in names]
        return [calls] * self.args.calibration_steps


FAMILY = CausalLM
