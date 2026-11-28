"""Training to inference, end to end, on one ``Program``.

Each case builds a tiny GQA Llama's training, prefill and decode graphs as
one ``Program``, trains 3 steps, and runs a fixed list of prompts -- the
prefill, then decode steps, through a ``Generator`` -- three ways, back to
back on one KV cache:

- **U**, the prepared (fake-quant) graphs;
- **V**, the converted graphs (``convert``), or the frozen ones;
- **W**, the compiled programs, one connected set (``compile_programs``):
  the decode, then the prefill at each prompt length, storing the prompt in
  the decode's cache format at the decode's DRAM addresses.
  Each program's Voyager ``model.txt`` is written under ``tmp_path``
  (``pytest --basetemp`` keeps them).

The cache is not emptied between W's prompts, so a shorter prompt after
longer ones must give what it gives on an emptied cache.  Every test here
is slow: a case runs for minutes on a CPU.  Run them with ``--run-slow``,
one with ``-k``.
"""

import copy
import math
import os
import shlex
import sys
from dataclasses import dataclass
from typing import Optional

import pytest
import torch
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    GlmMoeDsaConfig,
    GlmMoeDsaForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)

_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(_REPO, "scripts"))
sys.path.append(os.path.join(_REPO, "examples", "language_modeling"))

from common import quantize_generator  # noqa: E402
from quantization_configs import (  # noqa: E402
    annotate_attention_mask,
    annotate_kivi_cache,
    set_kivi_attention_qconfig,
    set_residual_attention_qconfig,
)
from voyager_compiler import (  # noqa: E402
    SEQ_BLOCK,
    Generator,
    Program,
    Stage,
    add_compile_args,
    add_quantization_args,
    causal_lm_stages,
    compile,
    compile_programs,
    get_default_quantizer,
    merge_sibling_linears,
    quantizes_kv_cache,
    split_kv_cache,
    transform,
    transform_programs,
)
from voyager_compiler.codegen import (  # noqa: E402
    empty_cache_fills,
    match_and_fuse_rms_norm,
)
from voyager_compiler.driver import (  # noqa: E402
    accelerator_config,
    compile_options,
    lost_writes,
    single_cpu_thread,
    transform_options,
    written_state,
)
from voyager_compiler.pipeline import install_constants  # noqa: E402
from voyager_compiler.shape_prop import fetch_attr  # noqa: E402

GRAD_ENABLED = False
pytestmark = pytest.mark.slow

VOCAB = 256
HIDDEN = 256
CONTEXT = 1024
# Generation slots the KV cache holds beyond the context.
DECODE_MAX_GEN = 128
# The vector lanes, which a residual is a multiple of.
LANES = 64
COMPILE_FLAGS = (
    "--tensor_layout nhwc --gemm_layout xc,ck->xk --scratchpad_size "
    "2097152 --scratchpad_banks 16 --pe_array_size 64,64 --remove_fp32_casts "
    "--scratchpad_word_bytes 32"
)
# Prompts, in order, as (length, decode steps after it; 0 for up to the
# cache's last slot): the usual 1024; a shorter prompt after it, then 192
# after both (stale cache); an 8-token decode tail; past the context; no
# whole chunk; to the cache's last slot.
PROMPTS = [
    (1024, 64),
    (320, 128),
    (192, 128),
    (200, 8),
    (1088, 8),
    (64, 8),
    (1024, 0),
]
# The prompt run again on an emptied cache after all of them.
STALE = 192

FP8 = "fp8_e4m3,qs=per_tensor_symmetric,ahl=16"
FP8_ERROR = "fp8_e5m2,qs=per_tensor_symmetric,ahl=16"
# Blocked one row of the 64-wide array, the block the vector unit scales.
MXINT8 = "int8,qs=microscaling,bs=64,pot=1"
NVFP4 = "fp4_e2m1,qs=microscaling,bs=16,scale=fp8_e4m3,gs=1"
MXNF4 = "lut4_to_int6,qs=microscaling,bs=64,scale=fp8_e5m3"
MX_ERROR = "fp8_e5m2,qs=microscaling,bs=64"
# ``get_default_quantizer`` arguments per scheme for the inference graphs.
INFERENCE = {
    "bf16": {},
    "fp8": {"input_activation": FP8, "weight": FP8},
    "mxint8": {"input_activation": MXINT8, "weight": MXINT8},
    "nvfp4": {"input_activation": NVFP4, "weight": f"{NVFP4},ax=(-2,-1)"},
    "mxnf4": {"input_activation": MXNF4, "weight": MXNF4},
    "kivi": {"input_activation": MXNF4, "weight": MXNF4},
    "mixed": {"input_activation": MXNF4, "weight": MXNF4},
}
# What the training graphs add or change: the gradients' spec, NVFP4's full
# recipe, and the mixed scheme's FP8 training.
TRAINING = {
    "fp8": {"error": FP8_ERROR},
    "mxint8": {"error": MXINT8},
    "nvfp4": {
        "error": f"{NVFP4},sr=1",
        "random_hadamard_transform": ("wgrad",),
    },
    "mxnf4": {"error": MX_ERROR},
    "kivi": {"error": MX_ERROR},
    "mixed": {"input_activation": FP8, "weight": FP8, "error": FP8_ERROR},
}
# The dtypes the matrix unit takes per scheme: its inference GEMMs' and
# bfloat16, which the GEMMs its quantizer leaves unquantized are in (the
# attention under FP8, a split cache's residual products).
MATRIX_INPUTS = {
    "bf16": "bfloat16",
    "fp8": "fp8_e4m3 bfloat16",
    "mxint8": "int8 bfloat16",
    "nvfp4": "fp4_e2m1 bfloat16",
    "mxnf4": "lut4_to_int6 bfloat16",
    "kivi": "lut4_to_int6 bfloat16",
    "mixed": "lut4_to_int6 bfloat16",
}
# Schemes whose decode cache is KIVI's 2-bit one.
KIVI = ("kivi", "mixed")
# Bound on a logit's distance from the converted graphs' where the two are
# not bit-exact: the compiled programs, and a prepared graph that rounds
# differently (FP8's per-GEMM rounding, the converted ``sdpa_mx``).  The
# random model's logits are of scale 1.
TOLERANCE = {
    "bf16": 0.05,
    "fp8": 0.15,
    "mxint8": 0.08,
    "nvfp4": 0.5,
    "mxnf4": 0.5,
    "kivi": 0.5,
    "mixed": 0.5,
}
# What a case builds by default: the inference stages and the training
# graphs, named as the quantizer mapping names them.
ALL_PARTS = ("decode", "prefill", "training")
# The training graphs' name in a quantizer mapping.
TRAINING_PART = "training"


@dataclass(frozen=True)
class Case:
    """One build: a scheme with ``--residual_length`` (None for the split
    rule's own choice) and an attention, plus the one-at-a-time options.
    None for ``mismatched_weights`` and ``backward_override`` takes the
    library's default."""

    scheme: str
    residual: Optional[int] = None
    attn: str = "eager"
    mha: bool = False
    merge_linears: bool = False
    double_buffered: bool = False
    quantize_mask: bool = False
    bool_mask: bool = True
    logits_to_keep: int = 1
    decode_tokens: int = 1
    freeze: bool = False
    mismatched_weights: Optional[str] = None
    backward_override: Optional[str] = None


def grid():
    """The approved grid: every scheme with and without the residual, under
    eager and flash attention; KIVI only with it.  NVFP4's compiled
    programs fail on its global scale, a lowering not written yet."""
    cases = []
    for scheme in INFERENCE:
        for residual in (128, None):
            if residual is None and scheme in KIVI:
                continue
            for attn in ("eager", "sdpa"):
                marks = ()
                if scheme == "nvfp4":
                    marks = pytest.mark.xfail(
                        raises=RuntimeError,
                        strict=True,
                        reason="NVFP4's global scale is not lowered",
                    )
                cases.append(
                    pytest.param(
                        Case(scheme, residual, attn),
                        id=f"{scheme}-r{residual}-{attn}",
                        marks=marks,
                    )
                )
    return cases


# The one-at-a-time options, each on the KIVI build unless it needs another.
VARIANTS = {
    "mha": Case("kivi", 128, mha=True),
    "merge_linears": Case("kivi", 128, merge_linears=True),
    "double_buffered": Case("kivi", 128, double_buffered=True),
    "quantize_mask": Case("kivi", 128, quantize_mask=True),
    "bool_mask_off": Case("mxnf4", attn="sdpa", bool_mask=False),
    "logits_all": Case("kivi", 128, logits_to_keep=0),
    "freeze": Case("kivi", 128, freeze=True),
    "dynamic_weights": Case("kivi", 128, mismatched_weights="dynamic"),
    "high_precision_backward": Case(
        "kivi", 128, backward_override="high_precision"
    ),
}


def tiny_llama(mha: bool, attn: str) -> LlamaForCausalLM:
    """A random 2-layer Llama of head_dim 64 in bf16: 4 heads over 2 KV
    heads, or over 4 under ``mha``."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4 if mha else 2,
        max_position_embeddings=2048,
        attn_implementation=attn,
    )
    return LlamaForCausalLM(config).to(torch.bfloat16)


def quantizer(scheme: str, part: str):
    """``scheme``'s quantizer for ``part``, a stage or the training graphs.
    The rotary embedding's matmul stays unquantized; so does NVFP4's
    attention, as an NVFP4 cache is not lowered."""
    settings = dict(INFERENCE[scheme])
    if part == TRAINING_PART:
        settings.update(TRAINING.get(scheme, {}))
    q = get_default_quantizer(**settings)
    q.set_module_name_object_type_order(
        r"model\.rotary_emb", torch.ops.aten.matmul.default, 0, None
    )
    if scheme == "nvfp4":
        for order in range(4):
            q.set_module_name_object_type_order(
                "self_attn", torch.ops.aten.matmul.default, order, None
            )
        q.set_object_type(
            torch.ops.aten.scaled_dot_product_attention.default, None
        )
    return q


@dataclass
class Build:
    """A case's program and what its tests read off the build.

    Attributes:
        program: The ``Program``.
        split: Whether its decode caches were split before quantization.
        ids: The training batch's token ids, its own labels.
        cache_len: Slots of the KV cache.
    """

    program: Program
    split: bool
    ids: torch.Tensor
    cache_len: int


def build(case: Case, parts=ALL_PARTS, model=None) -> Build:
    """Build ``case``'s ``Program``, quantized as Voyager's causal-LM
    stages are.

    Under a residual length, a decode cache the attention reads quantized
    is split before quantization (``split_kv_cache``) and the prefill's
    cache writes alike; without one the caches stay whole, for
    ``transform`` to split a cache whose blocks run along the positions.
    A KIVI decode's main caches are quantized to 2 bits.

    Args:
        case: The build.
        parts: The stages to build, and ``"training"`` for the training
            graphs.
        model: The causal LM; ``tiny_llama`` when None.

    Returns:
        The ``Build``.

    Raises:
        ValueError: A KIVI case has no residual length.
    """
    if model is None:
        model = tiny_llama(case.mha, case.attn)
    model.config.use_cache = False
    quantizers = {p: quantizer(case.scheme, p) for p in parts}
    layernorm = model.model.layers[0].input_layernorm
    hidden = layernorm.weight.shape[-1]
    split = {"done": False}

    def rewrite(gm, name):
        if isinstance(model, LlamaForCausalLM):
            example = torch.randn(
                1, 8, hidden, dtype=model.dtype, device=model.device
            )
            match_and_fuse_rms_norm(gm, layernorm, (example,))
        if case.merge_linears:
            merge_sibling_linears(gm)
        if case.quantize_mask and name == "prefill":
            annotate_attention_mask(gm)
        if name == "prefill" and split["done"]:
            split_kv_cache(gm, case.residual, 0)
        if name != "decode":
            return
        if case.scheme in KIVI and case.residual is None:
            raise ValueError("a KIVI cache takes a residual length")
        if case.residual is not None and (
            case.scheme in KIVI or quantizes_kv_cache(gm, quantizers["decode"])
        ):
            split_kv_cache(gm, case.residual, 0)
            split["done"] = True
        if case.scheme in KIVI:
            set_kivi_attention_qconfig(quantizers["decode"])
            annotate_kivi_cache(gm)
        elif split["done"]:
            set_residual_attention_qconfig(quantizers["decode"])

    ids = torch.randint(0, VOCAB, (1, 64))
    extra = {}
    if case.backward_override is not None:
        extra["backward_override"] = case.backward_override
    # The context plus the generation slots, in whole lane blocks and
    # residual chunks.
    block = math.lcm(LANES, case.residual or 1)
    cache_len = -(-(CONTEXT + DECODE_MAX_GEN) // block) * block
    stages = causal_lm_stages(
        model,
        max_prompt=CONTEXT,
        cache_len=cache_len,
        logits_to_keep=case.logits_to_keep,
        decode_tokens=case.decode_tokens,
    )
    training = None
    if TRAINING_PART in parts:
        training = Stage(model, kwargs={"input_ids": ids, "labels": ids})
    program = Program(
        model,
        quantizers,
        {name: stage for name, stage in stages.items() if name in parts},
        training=training,
        rewrite=rewrite,
        **extra,
    )
    return Build(program, split["done"], ids, cache_len)


def expected_residuals(case: Case, num_layers: int = 2):
    """The residual each cache of ``case``'s compiled decode holds, as
    ``{cache buffer: positions}``: every quantized cache's by the residual
    length; without one, a cache whose blocks run along tokens -- MX V, and
    K beside it under flash attention -- by a lane block.  BF16 and NVFP4
    keep a bf16 cache, as does FP8 under flash attention, which its
    per-tensor quantizer leaves unquantized."""
    if case.scheme in ("bf16", "nvfp4") or (
        case.scheme == "fp8" and case.attn == "sdpa"
    ):
        return {}
    if case.residual is not None:
        kinds, length = ("key", "value"), case.residual
    elif case.scheme in ("mxint8", "mxnf4"):
        kinds = ("key", "value") if case.attn == "sdpa" else ("value",)
        length = LANES
    else:
        return {}
    return {
        f"{kind}_cache_{i}": length for i in range(num_layers) for kind in kinds
    }


def train(program, ids) -> list:
    """Three AdamW steps through the training graphs; the losses."""
    program.train()
    optimizer = torch.optim.AdamW(program.model.parameters(), lr=1e-4)
    losses = []
    with torch.enable_grad():
        for _ in range(3):
            loss = program(input_ids=ids, labels=ids).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss))
    program.eval()
    return losses


def check_training_carries_over(program, case: Case, ids) -> None:
    """Train, and check what the inference graphs then run on: the weights
    training updated, read in place, and under FP8's delayed scaling the
    scales training observed."""
    if not case.merge_linears:
        params = {p.data_ptr() for p in program.model.parameters()}
        for name in program.stages:
            graph = program.graphs[name]
            assert {p.data_ptr() for p in graph.parameters()} <= params
    before = [p.detach().clone() for p in program.model.parameters()]
    scales = {
        id(m): m.scale.clone()
        for m in program.fake_quants()
        if isinstance(getattr(m, "scale", None), torch.Tensor)
    }
    losses = train(program, ids)
    assert all(torch.isfinite(torch.tensor(losses)))
    assert any(
        not torch.equal(a, p)
        for a, p in zip(before, program.model.parameters())
    )
    if case.scheme == "fp8":
        assert any(
            not torch.equal(scales[id(m)], m.scale)
            for m in program.fake_quants()
            if id(m) in scales
        )


def prompts(cache_len: int):
    """``{length: tokens}`` of every prompt and the decode steps after it."""
    torch.manual_seed(1)
    out = {}
    for length, steps in PROMPTS:
        steps = steps or cache_len - length
        out[length + steps] = (
            length,
            torch.randint(0, VOCAB, (1, length + steps)),
        )
    return list(out.values())


def generate(generator, tokens, length):
    """The logits of a prompt's last token and of each decode step after
    it, through ``generator.prefill`` and ``generator.step``."""
    logits = [generator.prefill(tokens[:, :length]).float().clone()]
    for position in range(length, tokens.shape[1]):
        token = tokens[0, position].item()
        logits.append(generator.step(token, position).float().clone())
    return torch.stack(logits)


def compile_settings(case: Case):
    """``(transform kwargs, compile kwargs)`` for ``case``, all but the
    output directory."""
    flags = f"{COMPILE_FLAGS} --matrix_input_dtype {MATRIX_INPUTS[case.scheme]}"
    if case.double_buffered:
        flags += " --double_buffered_l2"
    args = add_compile_args(add_quantization_args()).parse_args(
        shlex.split(flags)
    )
    vars(args).update(model="tiny_llama", dump_tensors=False, debug=False)
    config = accelerator_config(args)
    compile_args = compile_options(args, config)
    compile_args["bool_mask"] = case.bool_mask
    return transform_options(args, config), compile_args


def compile_set(program, case: Case, out_dir, lengths, decode_tokens=1):
    """Compile the converted decode, then a prefill per prompt length, as
    one connected set (``transform_programs``, ``compile_programs``): each
    prefill holds the decode's state buffers, stores the prompt in their
    format and places them at the decode's DRAM addresses.

    Returns:
        ``(decode, {length: prefill}, state)``, compiled and runnable, the
        state being the buffers the decode writes, by name.
    """
    transform_args, compile_args = compile_settings(case)
    state = program.state("decode")
    step = {
        "input_ids": torch.zeros(1, decode_tokens, dtype=torch.long),
        "cache_position": torch.arange(CONTEXT, CONTEXT + decode_tokens),
    }
    stages = {"decode": Stage(program.graphs["decode"], (), step)}
    for length in lengths:
        prefill = copy.deepcopy(program.graphs["prefill"])
        # A deep copy holds copies of the state; the program writes the
        # decode's own.
        for name, buffer in state.items():
            if hasattr(prefill, name):
                delattr(prefill, name)
                prefill.register_buffer(name, buffer)
        prompt = {
            "input_ids": torch.zeros(1, length, dtype=torch.long),
            "cache_position": torch.arange(length),
        }
        stages[f"prefill_{length}"] = Stage(prefill, (), prompt)
    transform_programs(stages, **transform_args)
    compile_programs(
        stages,
        {name: os.path.join(out_dir, name) for name in stages},
        **compile_args,
    )
    prefills = {n: stages[f"prefill_{n}"].module for n in lengths}
    return stages["decode"].module, prefills, state


def generate_compiled(decode, prefills, tokens, length):
    """``generate`` on the compiled programs: the prefill takes the longest
    multiple of 64 it accepts, the decode the rest token by token."""
    done = min(length, CONTEXT) // 64 * 64
    logits = []
    with single_cpu_thread():
        if done:
            out = prefills[done](
                input_ids=tokens[:, :done], cache_position=torch.arange(done)
            )[0, -1]
            if done == length:
                logits.append(out.float().clone())
        for position in range(done, tokens.shape[1]):
            out = decode(
                input_ids=tokens[:, position : position + 1],
                cache_position=torch.tensor([position]),
            )[0, -1]
            if position >= length - 1:
                logits.append(out.float().clone())
    return torch.stack(logits)


def exact(case: Case) -> bool:
    """Whether ``case``'s prepared graphs give the converted graphs'
    logits bit for bit."""
    return case.scheme == "bf16" or (
        case.attn == "eager" and case.scheme in ("mxint8", "mxnf4") + KIVI
    )


def check_close(got, expected, case: Case, bit_exact: bool) -> None:
    if bit_exact:
        assert torch.equal(got, expected)
    else:
        deviation = float((got - expected).abs().max())
        assert deviation <= TOLERANCE[case.scheme], deviation


def convert(generator, case: Case) -> None:
    """Freeze or convert the inference graphs, as ``case`` asks."""
    if case.freeze:
        generator.freeze()
        return
    kwargs = {}
    if case.mismatched_weights is not None:
        kwargs["mismatched_weights"] = case.mismatched_weights
    generator.program.convert(**kwargs)


def run_case(case: Case, out_dir) -> None:
    """Build, train, then U, V and W (see the module's docstring), checking
    each against the last."""
    built = build(case)
    residuals = expected_residuals(case)
    assert built.split == (case.residual is not None and bool(residuals))
    check_training_carries_over(built.program, case, built.ids)

    generator = Generator(built.program, max_positions=built.cache_len)
    runs = prompts(built.cache_len)
    u = [generate(generator, tokens, length) for length, tokens in runs]
    convert(generator, case)
    v = [generate(generator, tokens, length) for length, tokens in runs]
    for got, expected in zip(u, v):
        check_close(got, expected, case, exact(case) or case.freeze)
    if case.freeze:
        # A frozen graph is for evaluation; it is not compiled.
        return

    lengths = sorted({min(n, CONTEXT) // 64 * 64 for n, _ in runs} - {0})
    decode, prefills, state = compile_set(built.program, case, out_dir, lengths)
    assert {
        name.removesuffix("_residual"): buffer.shape[2]
        for name, buffer in decode.named_buffers()
        if name.endswith("_residual")
    } == residuals
    for name in ["decode", *(f"prefill_{n}" for n in lengths)]:
        assert os.path.exists(os.path.join(out_dir, name, "model.txt"))
    for (length, tokens), expected in zip(runs, v):
        w = generate_compiled(decode, prefills, tokens, length)
        check_close(w, expected[-w.shape[0] :], case, bit_exact=False)
        assert all(torch.isfinite(b).all() for b in state.values())
    length, tokens = next(r for r in runs if r[0] == STALE)
    stale = generate_compiled(decode, prefills, tokens, length)
    for buffer in state.values():
        buffer.zero_()
    fresh = generate_compiled(decode, prefills, tokens, length)
    assert torch.equal(stale, fresh)


@pytest.mark.parametrize("case", grid())
def test_training_to_inference(case, tmp_path):
    run_case(case, tmp_path)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variant(name, tmp_path):
    run_case(VARIANTS[name], tmp_path)


def test_decode_of_several_tokens(tmp_path):
    """A decode step writing 4 tokens (speculative decoding's verification
    step), which ``generate`` does not drive: one 1024-token prefill, then
    one 4-token step, prepared, converted and compiled."""
    case = Case("kivi", 128, decode_tokens=4)
    built = build(case)
    program = built.program
    check_training_carries_over(program, case, built.ids)
    tokens = torch.randint(0, VOCAB, (1, CONTEXT + 4))
    step = {
        "input_ids": tokens[:, CONTEXT:],
        "cache_position": torch.arange(CONTEXT, CONTEXT + 4),
    }

    def run(prefill, decode):
        with torch.no_grad():
            prefill(
                input_ids=tokens[:, :CONTEXT],
                cache_position=torch.arange(CONTEXT),
            )
            return decode(**step).float().clone()

    u = run(program.graphs["prefill"], program.graphs["decode"])
    program.convert()
    v = run(program.graphs["prefill"], program.graphs["decode"])
    check_close(u, v, case, bit_exact=True)
    decode, prefills, _ = compile_set(
        program, case, tmp_path, [CONTEXT], decode_tokens=4
    )
    with single_cpu_thread():
        w = run(prefills[CONTEXT], decode)
    check_close(w, v, case, bit_exact=False)


def test_prefill_alone(tmp_path):
    """A prefill-only build, whose cache no decode graph holds: calibrated
    on a 320-token prompt, then prepared, converted and compiled on one
    1024-token prompt."""
    case = Case("mxnf4")
    built = build(case, parts=("prefill",))
    assert not built.split
    program = built.program
    calibration = {
        "input_ids": torch.randint(0, VOCAB, (1, 320)),
        "cache_position": torch.arange(320),
    }
    program.calibrate([[("prefill", (), calibration)]])
    program.eval()
    prompt = {
        "input_ids": torch.randint(0, VOCAB, (1, CONTEXT)),
        "cache_position": torch.arange(CONTEXT),
    }
    with torch.no_grad():
        u = program.run("prefill", **prompt).float().clone()
    program.convert()
    prefill = program.graphs["prefill"]
    with torch.no_grad():
        v = prefill(**prompt).float().clone()
    check_close(u, v, case, bit_exact=True)
    transform_args, compile_args = compile_settings(case)
    transform(prefill, (), prompt, **transform_args)
    compile(
        prefill,
        (),
        prompt,
        output_dir=str(tmp_path / "prefill"),
        **compile_args,
    )
    with torch.no_grad(), single_cpu_thread():
        w = prefill(**prompt).float()
    check_close(w, v, case, bit_exact=False)


def test_training_alone():
    """A training-only build trains, and its weights move."""
    case = Case("mxnf4")
    built = build(case, parts=(TRAINING_PART,))
    check_training_carries_over(built.program, case, built.ids)


def test_kivi_needs_a_residual_length():
    with pytest.raises(ValueError, match="residual length"):
        build(Case("kivi"))


def tiny_gemma(attn: str) -> Gemma3ForCausalLM:
    """A random 2-layer Gemma 3 whose layers attend through a 128-token
    sliding window, under the attention ``attn``.  Its RMSNorm is left as
    Gemma writes it."""
    torch.manual_seed(0)
    config = Gemma3TextConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        sliding_window=128,
        max_position_embeddings=2048,
        attn_implementation=attn,
    )
    return Gemma3ForCausalLM(config).to(torch.bfloat16)


# The sliding-window cases: each scheme stores the decode's cache quantized,
# FP8 whole under eager attention, MXINT8 split by a lane block under flash
# attention.
SLIDING_CASES = [Case("fp8", attn="eager"), Case("mxint8", attn="sdpa")]
# Calibration rounds of a stored-prompt check: FP8's delayed scaling takes
# its scale from the rounds before.
STORE_ROUNDS = 2
# Decode steps a stored-prompt check runs after the prompt.
STORE_DECODE_STEPS = 3
# Every KV cache of a 2-layer model, by buffer name.
KV_CACHES = {f"{kind}_cache_{i}" for kind in ("key", "value") for i in range(2)}


def stored_buffers(formats):
    """The buffers each cache format stores, by cache name."""
    names = {}
    for fmts in formats.values():
        for fmt in fmts:
            buffers = list(fmt.buffers.values())
            if fmt.reencode is not None:
                buffers = [fmt.buffers[2], *fmt.reencode.buffers]
            names.setdefault(fmt.cache, []).extend(b.target for b in buffers)
    return names


def check_stored_prompt(case, model, stored_caches, tmp_path):
    """Check a model whose decode stores its cache quantized, as one
    connected prefill and decode: the prefill attends its own keys and
    values; transformed, the decode stores exactly ``stored_caches``
    (``cache_formats``) and no program loses a state write; the transformed
    prefill, run on emptied buffers, writes the prompt's whole chunks into
    every stored buffer, leaves the residual empty, and above the chunks
    leaves an empty cache (``empty_cache_fills``) where the format sums the
    main cache with the residual (``zero_tail``), else nothing; each
    transformed decode step after it writes its token's entry -- into the
    residual of a split cache, else at its position of the stored buffers
    -- and leaves the prompt's entries and the empty cache above it as they
    were; and the set compiles.

    Args:
        case: The scheme and attention.
        model: The causal LM, a 2-layer one.
        stored_caches: The cache buffers the decode stores quantized.
        tmp_path: Where the compiled programs are written.
    """
    built = build(case, ("decode", "prefill"), model=model)
    program = built.program
    torch.manual_seed(1)
    tokens = torch.randint(0, VOCAB, (1, CONTEXT + STORE_DECODE_STEPS))
    prompt = {
        "input_ids": tokens[:, :CONTEXT],
        "cache_position": torch.arange(CONTEXT),
    }
    steps = [
        {
            "input_ids": tokens[:, position : position + 1],
            "cache_position": torch.arange(position, position + 1),
        }
        for position in range(CONTEXT, CONTEXT + STORE_DECODE_STEPS)
    ]
    program.calibrate(
        [[("prefill", (), prompt), ("decode", (), steps[0])]] * STORE_ROUNDS
    )
    program.eval()
    program.convert()
    stages = {
        "decode": Stage(program.graphs["decode"], (), steps[0]),
        "prefill": Stage(program.graphs["prefill"], (), prompt),
    }
    written = written_state(stages)
    transform_args, compile_args = compile_settings(case)
    transform_programs(stages, **transform_args)
    assert not lost_writes(written, stages)

    decode, prefill = program.graphs["decode"], program.graphs["prefill"]
    formats = decode.meta["cache_formats"]
    assert set(formats) == stored_caches
    stored = stored_buffers(formats)
    buffers = {
        name: fetch_attr(decode, name)
        for names in stored.values()
        for name in names
    }
    residuals = {
        name: buffer
        for name, buffer in decode.named_buffers()
        if name.endswith("_residual")
    }
    for tensor in {**buffers, **residuals}.values():
        tensor.zero_()
    empty = empty_cache_fills(decode)
    for graph in (decode, prefill):
        install_constants(graph)
    prefill(**prompt)
    for cache, (fmt, *_) in formats.items():
        cache_len = fetch_attr(decode, cache).shape[fmt.dim]
        chunk = (
            fmt.residual.value.shape[fmt.dim] if fmt.residual is not None else 1
        )
        done = CONTEXT // chunk * chunk
        for name in stored[cache]:
            held = buffers[name]
            n = held.shape[fmt.dim] * done // cache_len
            assert held.narrow(fmt.dim, 0, n).any(), name
            above = held.narrow(fmt.dim, n, held.shape[fmt.dim] - n)
            assert torch.all(above == (empty[name] if fmt.zero_tail else 0))
        # The prompt is whole chunks: nothing is left for the residual.
        if fmt.residual is not None:
            assert not residuals[f"{cache}_residual"].any()

    prompted = {n: t.clone() for n, t in buffers.items()}
    for index, step in enumerate(steps):
        decode(**step)
        position = CONTEXT + index
        for cache, (fmt, *_) in formats.items():
            if fmt.residual is not None:
                # No chunk completes: the main cache keeps the prompt's.
                residual = residuals[f"{cache}_residual"]
                assert residual.narrow(fmt.dim, index, 1).any(), cache
                for name in stored[cache]:
                    assert torch.equal(buffers[name], prompted[name]), name
                continue
            for name in stored[cache]:
                held, before = buffers[name], prompted[name]
                assert torch.equal(
                    held.narrow(fmt.dim, 0, CONTEXT),
                    before.narrow(fmt.dim, 0, CONTEXT),
                ), name
                assert held.narrow(fmt.dim, position, 1).any(), name
                after = position + 1
                assert torch.equal(
                    held.narrow(fmt.dim, after, held.shape[fmt.dim] - after),
                    before.narrow(fmt.dim, after, held.shape[fmt.dim] - after),
                ), name

    dirs = {name: os.path.join(tmp_path, name) for name in stages}
    compile_programs(stages, dirs, **compile_args)
    for out_dir in dirs.values():
        assert os.path.exists(os.path.join(out_dir, "model.txt"))


@pytest.mark.parametrize(
    "case", SLIDING_CASES, ids=[c.scheme for c in SLIDING_CASES]
)
def test_sliding_window(case, tmp_path):
    """A sliding-window model's prefill stores its prompt in the decode's
    quantized cache (``check_stored_prompt``)."""
    check_stored_prompt(case, tiny_gemma(case.attn), KV_CACHES, tmp_path)


def tiny_glm() -> GlmMoeDsaForCausalLM:
    """A random 2-layer GLM-5 in bf16: latent attention (MLA) with DeepSeek
    sparse attention, whose indexer caches its own keys, and a dense then a
    routed-expert MLP.  Its top-k covers every position, as GLM-5's does
    at a 1024-token context."""
    torch.manual_seed(0)
    config = GlmMoeDsaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        moe_intermediate_size=2 * LANES,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=2 * LANES,
        kv_lora_rank=LANES,
        qk_nope_head_dim=LANES,
        qk_rope_head_dim=LANES,
        v_head_dim=LANES,
        index_n_heads=4,
        # Wider than the rotary dims, as GLM-5's: the indexer's head keeps
        # a part without rotary.
        index_head_dim=2 * LANES,
        index_topk=2048,
        max_position_embeddings=2048,
        attn_implementation="eager",
    )
    return GlmMoeDsaForCausalLM(config).to(torch.bfloat16)


@pytest.mark.parametrize(
    "scheme, stored_caches",
    [
        (
            "fp8",
            {
                f"{name}_{i}"
                for name in ("key_cache", "indexer_keys")
                for i in range(2)
            },
        ),
        ("mxint8", {f"key_cache_{i}" for i in range(2)}),
    ],
    ids=["fp8", "mxint8"],
)
def test_indexed_cache(scheme, stored_caches, tmp_path):
    """A sparse-attention model's prefill stores its prompt, the indexer's
    keys included, in the decode's quantized cache
    (``check_stored_prompt``): FP8 stores the latent keys and the indexer's
    keys, MXINT8 the latent keys."""
    check_stored_prompt(Case(scheme), tiny_glm(), stored_caches, tmp_path)


def test_unquantized_sliding_window_prefill():
    """Beside a whole bf16 cache, a sliding-window model's prefill attends
    its own keys and values through the window's mask: its logits are the
    model's own on the prompt, bit for bit; it writes the prompt's keys and
    values at its positions and nothing above them; and the model
    generates."""
    model = tiny_gemma("eager")
    built = build(Case("bf16"), ("decode", "prefill"), model=model)
    assert not built.split
    generator = Generator(built.program, max_positions=built.cache_len)
    # Token 0 is Gemma's padding: its embedding, keys and values are zero.
    prompt = torch.randint(1, VOCAB, (1, 2 * SEQ_BLOCK))
    logits = generator.prefill(prompt)
    assert torch.equal(logits, model(prompt).logits[0, -1])
    for name, cache in built.program.state().items():
        if "_cache_" in name:
            rows = cache.abs().sum(-1) != 0
            assert rows[..., : prompt.shape[1]].all(), name
            assert not rows[..., prompt.shape[1] :].any(), name
    assert generator.generate(prompt, 4).shape == (1, prompt.shape[1] + 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_replay_generates_the_cpu_tokens():
    """On a GPU, FP8's fake-quants run their Triton kernels and the decode
    step replays as a CUDA graph; frozen, the model generates the CPU's
    tokens."""
    case = Case("fp8", 128)
    tokens = {}
    for device in ("cpu", "cuda"):
        model = tiny_llama(False, "eager").to(device)
        built = build(case, ("decode", "prefill"), model=model)
        generator = Generator(built.program, max_positions=built.cache_len)
        built.program.eval()
        generator.prefill(torch.randint(0, VOCAB, (1, 320), device=device))
        generator.freeze()
        torch.manual_seed(2)
        tokens[device] = [
            generator.generate(
                torch.randint(0, VOCAB, (1, n)).to(device), 16
            ).cpu()
            for n in (320, 100, CONTEXT)
        ]
    for cpu, gpu in zip(tokens["cpu"], tokens["cuda"]):
        assert torch.equal(cpu, gpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_lowered_kivi_cache_runs_on_gpu():
    """LongBench's fully quantized KIVI arm (``longbench.py --lower``),
    converted and lowered on a GPU: the prefill stores the prompt in the
    decode's 2-bit cache, and each decode step reads it through the
    dequantize fused with the attention's int6 quantize.  The lowered step,
    its folds run by the caller, replays as a CUDA graph.  Fed the same
    tokens across two residual folds, it stays within the KIVI tolerance of
    the converted decode, whose cache is not stored quantized; ``generate``
    lowers a prefill for each new prompt length."""
    torch.manual_seed(1)
    tokens = torch.randint(0, VOCAB, (1, 600), device="cuda")
    prompt = 256
    context_length, cache_len = 512, 1024
    generators = []
    for lowered in (False, True):
        program = quantize_generator(
            tiny_llama(False, "eager").to("cuda"),
            "mxlut4_int6_e5m3_attn_head_int6",
            "mxlut4_int6_e5m3_a_int6",
            True,
            128,
            None,
            context_length,
            cache_len,
        )
        generator = Generator(program, max_positions=cache_len)
        if lowered:
            generator.lower()
        else:
            program.convert()
        generators.append(generator)
    converted, lowered = generators
    # Every layer's key and value cache is stored quantized.
    decode = lowered.program.graphs["decode"]
    assert len(decode.meta["cache_formats"]) == 4
    assert torch.equal(
        lowered.prefill(tokens[:, :prompt]),
        converted.prefill(tokens[:, :prompt]),
    )
    for position in range(prompt, tokens.shape[1]):
        token = tokens[0, position].item()
        got = lowered.step(token, position).float()
        expected = converted.step(token, position).float()
        assert (got - expected).abs().max() <= TOLERANCE["kivi"], position
    # The lowered step replayed as a CUDA graph.
    assert lowered.cuda_graph is not None
    generated = lowered.generate(tokens[:, :320], 8)
    assert torch.equal(generated[:, :320], tokens[:, :320])
