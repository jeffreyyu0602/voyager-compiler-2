"""A tiny Llama and a tiny regression module quantized for inference and
training at once, as one ``Program``: generation through a ``Generator``
matches HF greedy decoding, the fake-quants are shared, the modes switch the
observers, and convert bakes the graphs."""

import copy
from dataclasses import dataclass
from typing import Optional
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torchao.quantization.pt2e import FakeQuantizeBase
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from voyager_compiler import (
    SEQ_BLOCK,
    Generator,
    Program,
    Stage,
    causal_lm_stages,
    get_default_quantizer,
    gradient_program,
    split_kv_cache,
)
from voyager_compiler.ops.layout import DEFAULT_WEIGHT_LAYOUT
from voyager_compiler.quantization.fake_quantize import (
    _DerivedObserverOrFakeQuantize,
)
from voyager_compiler.shape_prop import kv_caches, written_buffers

ACT = "fp8_e4m3,qs=per_tensor_symmetric"
INT8 = "int8,qs=per_tensor_symmetric"
MXINT8 = "int8,qs=microscaling,bs=32,pot=1,ax=-1"
ERROR = "fp8_e5m2,qs=per_tensor_symmetric"
VOCAB = 256
CONTEXT_LENGTH = 128
CACHE_LEN = 192
SPLIT = 64
NEW_TOKENS = 6
# The inference stages of a causal LM, in the order ``causal_lm_stages``
# builds them.
INFERENCE = ("decode", "prefill")
# A decode cache split at two prefill blocks under a three-block context, so
# a prompt of an odd number of blocks leaves a tail in the residual.
TAIL_CONTEXT = 3 * SPLIT
TAIL_CHUNK = 2 * SPLIT
TAIL_CACHE_LEN = 4 * SPLIT


def quantizer(activation=ACT, weight=ACT, residual_attention=False):
    """The tiny Llama's quantizer; a decode graph over a split cache leaves
    the attention's residual halves, the second and fourth matmul of each
    layer, unquantized."""
    q = get_default_quantizer(
        input_activation=activation, weight=weight, error=ERROR
    )
    q.set_module_name("rotary_emb", None)
    if residual_attention:
        for order in (1, 3):
            q.set_module_name_object_type_order(
                "self_attn", torch.ops.aten.matmul.default, order, None
            )
    return q


def tiny_llama():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="eager",
    )
    return LlamaForCausalLM(config)


def training_batch():
    """A training step's keyword inputs: 64 tokens, their own labels."""
    ids = torch.randint(0, VOCAB, (1, 64))
    return {"input_ids": ids, "labels": ids, "use_cache": False}


def split_caches(graph, name):
    """Split a stage's KV caches at ``SPLIT``: the decode's caches and the
    prefill's writes of them alike.  ``name``, the stage's, is taken for
    ``Program``'s rewrite contract; every stage here is split alike."""
    split_kv_cache(graph, SPLIT, 0)


def tiny_program(
    quantizers,
    model=None,
    names=INFERENCE,
    training=True,
    rewrite=None,
    max_prompt=CONTEXT_LENGTH,
    cache_len=CACHE_LEN,
    logits_to_keep=1,
):
    """A ``Program`` over the tiny Llama's stages ``names`` and, with
    ``training``, its training graphs on a ``training_batch``.

    Args:
        quantizers: One quantizer, or one per stage name and
            ``"training"``.
        model: The causal LM; a fresh ``tiny_llama`` when None.
        names: The stages of ``causal_lm_stages`` to keep.
        training: Build the training graphs.
        rewrite: As ``Program`` takes.
        max_prompt: As ``causal_lm_stages`` takes.
        cache_len: As ``causal_lm_stages`` takes.
        logits_to_keep: As ``causal_lm_stages`` takes.
    """
    model = tiny_llama() if model is None else model
    stages = causal_lm_stages(
        model,
        max_prompt=max_prompt,
        cache_len=cache_len,
        logits_to_keep=logits_to_keep,
    )
    return Program(
        model,
        quantizers,
        {name: stages[name] for name in names},
        training=Stage(model, kwargs=training_batch()) if training else None,
        rewrite=rewrite,
    )


def fake_quants(graph):
    return {
        name: child
        for name, child in graph.named_children()
        if isinstance(child, FakeQuantizeBase)
    }


@dataclass
class TinyLM:
    """A tiny Llama's program, the generator driving it, whether its decode
    caches are split, and the model as it was before quantization."""

    program: Program
    generator: Generator
    split: bool
    reference: Optional[nn.Module] = None


@pytest.fixture(scope="module", params=["whole", "split"])
def lm(request):
    """The tiny Llama quantized over a whole or a split decode cache, with a
    copy of the model as it was before, for HF's own generation."""
    model = tiny_llama()
    reference = copy.deepcopy(model)
    split = request.param == "split"
    program = tiny_program(
        {
            "prefill": quantizer(),
            "decode": quantizer(residual_attention=split),
            "training": quantizer(),
        },
        model=model,
        rewrite=split_caches if split else None,
    )
    generator = Generator(program, max_positions=CACHE_LEN)
    return TinyLM(program, generator, split, reference)


@pytest.mark.parametrize("length", [8, 64, 70])
def test_generate_matches_hf_greedy(lm, length):
    for fake_quant in lm.program.fake_quants():
        fake_quant.disable_fake_quant()
    prompt = torch.randint(0, VOCAB, (1, length))
    with torch.no_grad():
        expected = lm.reference.generate(
            prompt, max_new_tokens=NEW_TOKENS, do_sample=False
        )
    assert torch.equal(lm.generator.generate(prompt, NEW_TOKENS), expected)
    for fake_quant in lm.program.fake_quants():
        fake_quant.enable_fake_quant()


def test_fake_quants_are_shared(lm):
    """The decode's fake-quants are kept; every prefill fake-quant, and
    every training one but the gradients', is the decode's of its
    operand."""
    program = lm.program
    prefill = fake_quants(program.graphs["prefill"])
    decode = fake_quants(program.graphs["decode"])
    kept = {id(m) for m in decode.values()}
    prefill_report, training_report = program.reports
    shared = [n for n, r in prefill_report.items() if r == "shared"]
    assert all(id(prefill[n]) in kept for n in shared)
    # A split attention's main half shares the prefill's fake-quants too:
    # its key and value read the cache buffers, which the decode writes,
    # and its residual half is not counted.
    assert len(shared) == len(prefill)
    gradients = program.training_quantizers.gradients
    assert {n for n, r in training_report.items() if r == "shared"} == (
        set(training_report) - gradients
    )
    for name in set(training_report) - gradients:
        assert id(getattr(program.training_quantizers, name)) in kept
    # Delayed scaling: a pass quantizes with the scale the passes before
    # observed, so calibration runs the prefill twice and the second pass
    # is the first to use a calibrated scale.  The decode holds these very
    # fake-quants, so calibrating the prefill calibrates it.
    ids = torch.randint(0, VOCAB, (1, 64))
    prompt = {"input_ids": ids, "cache_position": torch.arange(64)}
    with torch.no_grad():
        program.calibrate([[("prefill", (), prompt)]] * 2)
    for name in shared:
        assert prefill[name].scale.item() != 1.0


def observing(program):
    return {m for m in program.fake_quants() if m.observer_enabled}


def test_modes_switch_the_observers(lm):
    program = lm.program
    every = set(program.fake_quants())
    gradients = {
        getattr(program.training_quantizers, n)
        for n in program.training_quantizers.gradients
    }
    # Eval fixes every scale but the gradients', which keep moving.
    program.eval()
    assert observing(program) == gradients
    assert not program.training and not program.model.training
    program.train()
    assert observing(program) == every
    assert program.training and program.model.training
    program.eval()
    program.enable_observers()
    assert observing(program) == every
    program.disable_observers()
    assert observing(program) == gradients


def test_training_step_and_eval_loss(lm):
    program = lm.program
    ids = torch.randint(0, VOCAB, (1, 64))
    program.train()
    program.model.zero_grad()
    program(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert all(p.grad is not None for p in program.model.parameters())
    program.eval()
    scales = [m.scale.clone() for m in program.fake_quants()]
    with torch.no_grad():
        losses = [
            program(input_ids=ids, labels=ids, use_cache=False).loss
            for _ in range(2)
        ]
    assert torch.isfinite(losses[0]) and torch.equal(*losses)
    for module, scale in zip(program.fake_quants(), scales):
        assert torch.equal(module.scale, scale)


def test_generate_takes_stop_token_tuples(lm):
    prompt = torch.randint(0, VOCAB, (1, 8))
    stops = tuple(range(VOCAB))
    generated = lm.generator.generate(prompt, NEW_TOKENS, eos_token_id=stops)
    assert generated.shape[1] == 9


def test_short_prompt_refreshes_frozen_reads(lm):
    """A prompt under one prefill block runs no prefill, but the main caches
    were emptied, so frozen reads of them are recomputed all the same."""
    if not lm.split:
        pytest.skip("a whole cache has no frozen reads")
    refresh = lm.generator._refresh = Mock()
    try:
        lm.generator.generate(torch.randint(0, VOCAB, (1, 8)), NEW_TOKENS)
    finally:
        lm.generator._refresh = None
    refresh.assert_called_once()


def test_cache_buffers_are_shared(lm):
    """Both inference graphs hold each cache buffer, the residuals of a
    split cache included, as one tensor, and the prefill graph itself
    writes the residuals."""
    prefill = lm.program.graphs["prefill"]
    decode = lm.program.graphs["decode"]
    names = list(kv_caches(decode))
    assert any(n.endswith("_residual") for n in names) == lm.split
    for name in names:
        assert prefill.get_buffer(name) is decode.get_buffer(name)
    written = written_buffers(prefill.graph)
    assert {n for n in names if n.endswith("_residual")} <= written


@pytest.fixture(scope="module")
def tail_lm():
    """The tiny Llama over a decode cache split at ``TAIL_CHUNK``
    positions, with no training graphs."""
    program = tiny_program(
        {"prefill": quantizer(), "decode": quantizer(residual_attention=True)},
        training=False,
        rewrite=lambda graph, name: split_kv_cache(graph, TAIL_CHUNK, 0),
        max_prompt=TAIL_CONTEXT,
        cache_len=TAIL_CACHE_LEN,
    )
    generator = Generator(program, max_positions=TAIL_CACHE_LEN)
    return TinyLM(program, generator, split=True)


@pytest.mark.parametrize("length", [64, 128, 192, 200])
def test_prefill_writes_the_split_cache(tail_lm, length):
    """After a prompt, each main cache holds its whole chunks and nothing
    above them, and each residual the tail and nothing above it: the
    positions the prefill graph wrote equal the HF model's own cache bit
    for bit, as both attend over the prompt's keys alone; the decode
    steps past the prefill's blocks sum their attention in another order.
    """
    program = tail_lm.program
    for fake_quant in program.fake_quants():
        fake_quant.disable_fake_quant()
    prompt = torch.randint(0, VOCAB, (1, length))
    cache = DynamicCache()
    with torch.no_grad():
        program.model(prompt, past_key_values=cache, use_cache=True)
        tail_lm.generator.prefill(prompt)
    for fake_quant in program.fake_quants():
        fake_quant.enable_fake_quant()
    prefilled = min(length, TAIL_CONTEXT) // SEQ_BLOCK * SEQ_BLOCK
    done = length // TAIL_CHUNK * TAIL_CHUNK

    def check(held, expected, start):
        """``held`` holds ``expected`` from position ``start`` and nothing
        above it."""
        # Past the prefill, HF's one forward and the decode steps sum in
        # another order.
        exact = prefilled - start if length == prefilled else 0
        exact = min(max(exact, 0), expected.shape[2])
        assert torch.equal(held[:, :, :exact], expected[:, :, :exact])
        assert torch.allclose(
            held[:, :, : expected.shape[2]], expected, atol=1e-6
        )
        assert not held[:, :, expected.shape[2] :].any()

    decode = program.graphs["decode"]
    for i, layer in enumerate(cache.layers):
        for kind, expected in (("key", layer.keys), ("value", layer.values)):
            check(
                decode.get_buffer(f"{kind}_cache_{i}"), expected[:, :, :done], 0
            )
            check(
                decode.get_buffer(f"{kind}_cache_{i}_residual"),
                expected[:, :, done:],
                done,
            )


def test_freeze_bakes_the_weights_once():
    """Frozen, the training forward reads the baked weights raw: its loss
    is the prepared forward's, and the baked fake-quants are off."""
    program = tiny_program(quantizer())
    inputs = training_batch()
    with torch.no_grad():
        for _ in range(2):
            program(**inputs)
        program.eval()
        before = program(**inputs).loss
        program.freeze()
        after = program(**inputs).loss
    assert torch.equal(before, after)
    weights = [m for m in program.fake_quants() if not m.fake_quant_enabled]
    assert len(weights) == 7 * program.model.config.num_hidden_layers + 1
    remaining = {id(m) for m in program.graphs["prefill"].modules()}
    assert all(id(m) not in remaining for m in weights)


def test_frozen_split_cache_generates_alike():
    """Frozen over a split cache, generation past a fold gives the tokens
    the prepared graphs give, and a second freeze raises."""
    program = tiny_program(
        {
            "prefill": quantizer(),
            "decode": quantizer(residual_attention=True),
            "training": quantizer(),
        },
        rewrite=split_caches,
    )
    generator = Generator(program, max_positions=CACHE_LEN)
    prompt = torch.randint(0, VOCAB, (1, 120))
    new_tokens = 2 * SPLIT - prompt.shape[1] + NEW_TOKENS
    generator.generate(prompt, new_tokens)
    program.eval()
    expected = generator.generate(prompt, new_tokens)
    generator.freeze()
    assert torch.equal(generator.generate(prompt, new_tokens), expected)
    with pytest.raises(ValueError):
        generator.freeze()
    # The fake-quants the frozen cache reads run outside the decode graph
    # still follow the mode.
    program.train()
    assert all(bool(m.observer_enabled) for m in program.fake_quants())
    program.eval()
    inference = [
        m
        for m in program.inference_quantizers.modules()
        if isinstance(m, FakeQuantizeBase)
    ]
    assert not any(bool(m.observer_enabled) for m in inference)


def test_prefill_alone_returns_every_logit():
    """Built with only a prefill stage keeping every position, the program
    gives the HF model's logits with its fake-quants off, and its forward,
    which runs the training graphs it was built without, raises."""
    model = tiny_llama()
    reference = copy.deepcopy(model)
    program = tiny_program(
        quantizer(),
        model=model,
        names=("prefill",),
        training=False,
        logits_to_keep=0,
    )
    assert set(program.graphs) == {"prefill"}
    for fake_quant in program.fake_quants():
        fake_quant.disable_fake_quant()
    ids = torch.randint(0, VOCAB, (1, 64))
    with torch.no_grad():
        logits = program.run(
            "prefill", input_ids=ids, cache_position=torch.arange(64)
        )
        expected = reference(ids).logits
    torch.testing.assert_close(logits, expected)
    with pytest.raises(RuntimeError):
        program(input_ids=ids, labels=ids)


def test_training_alone_trains():
    """Built with only the training graphs, the program trains, and
    freezing or converting the stages it was built without raises."""
    program = tiny_program(quantizer(), names=())
    assert "prefill" not in program.graphs and "decode" not in program.graphs
    program.train()
    program(**training_batch()).loss.backward()
    q_proj = program.model.model.layers[0].self_attn.q_proj
    assert q_proj.weight.grad is not None
    with pytest.raises(RuntimeError):
        program.freeze()
    with pytest.raises(RuntimeError):
        program.convert()


def test_bad_programs_raise():
    """No stage and no training stage, a training stage over a module other
    than the model, or a weight layout of neither kind."""
    model = tiny_llama()
    batch = training_batch()
    with pytest.raises(ValueError):
        Program(model, quantizer(), {})
    with pytest.raises(ValueError):
        Program(
            model, quantizer(), {}, training=Stage(model.model, kwargs=batch)
        )
    with pytest.raises(ValueError):
        Program(
            model,
            quantizer(),
            {},
            training=Stage(model, kwargs=batch),
            weight_layout="xy",
        )


def test_state_dict_keeps_the_model_names(lm):
    program = lm.program
    keys = program.state_dict()
    assert "model.model.layers.0.self_attn.q_proj.weight" in keys
    assert any(k.startswith("model.training_quantizers.") for k in keys)
    # Every fake-quant of the inference graphs is saved, shared or not.
    for stage in INFERENCE:
        for name in fake_quants(program.graphs[stage]):
            assert f"inference_quantizers.{stage}.{name}.scale" in keys
    assert not program.load_state_dict(keys).missing_keys


def test_stages_may_quantize_differently():
    """FP8 training and decode, int8-activation prefill: the decode and
    training fake-quants of one operand are shared, the prefill's mismatch
    the decode's, and conversion gives the prefill its own copies of the
    weights."""
    program = tiny_program(
        {
            "prefill": quantizer(activation=INT8, weight=INT8),
            "decode": quantizer(),
            "training": quantizer(),
        }
    )
    prefill_report, training_report = program.reports
    assert set(prefill_report.values()) == {"mismatched"}
    gradients = program.training_quantizers.gradients
    assert {n for n, r in training_report.items() if r == "shared"} == (
        set(training_report) - gradients
    )
    generator = Generator(program, max_positions=CACHE_LEN)
    prompt = torch.randint(0, VOCAB, (1, 70))
    # A per-tensor scale is set from the inputs before a call, and the first
    # prefill's weights round to zero at the initial scale, so the attention
    # operands see data from the second prefill and take a scale at the third.
    for _ in range(3):
        generator.generate(prompt, NEW_TOKENS)
    weight = program.model.model.layers[0].self_attn.q_proj.weight
    raw = weight.detach().clone()
    program.convert()
    assert torch.equal(weight, raw)
    generated = generator.generate(prompt, NEW_TOKENS)
    assert generated.shape == (1, 70 + NEW_TOKENS)


class Regression(nn.Module):
    """Two linears whose forward returns the MSE loss when given labels."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(16, 32)
        self.b = nn.Linear(32, 8)

    def forward(self, x, labels=None):
        y = self.b(torch.relu(self.a(x)))
        return y if labels is None else nn.functional.mse_loss(y, labels)


def quantized_regression():
    """A ``Regression`` program with one inference stage, ``"inference"``,
    and its training graphs; and the stage's input.  The stage is named
    apart from the training graphs' own ``"forward"``, which
    ``Program.graphs`` holds beside it."""
    torch.manual_seed(0)
    x = torch.randn(4, 16)
    model = Regression()
    program = Program(
        model,
        get_default_quantizer(input_activation=ACT, weight=ACT, error=ERROR),
        {"inference": Stage(model, (x,))},
        training=Stage(model, (x,), {"labels": torch.randn(4, 8)}),
    )
    return program, x


def test_quantized_module_shares_weights_and_runs():
    program, x = quantized_regression()
    (report,) = program.reports
    kept = {id(m) for m in fake_quants(program.graphs["inference"]).values()}
    # Both linears' weights and inputs are shared; the gradients are not.
    shared = [n for n, r in report.items() if r == "shared"]
    assert len(shared) == 4
    assert all(
        id(getattr(program.training_quantizers, n)) in kept for n in shared
    )
    assert program.run("inference", x).shape == (4, 8)
    loss = program(x, labels=torch.randn(4, 8))
    assert loss.ndim == 0


def test_derived_fake_quants_follow_the_shared_ones():
    """The biases' fake-quants derive their scale from the input's and the
    weight's: after sharing, the training graphs' derive from the shared
    objects, which the gradient program's lowering looks up by name."""
    program, x = quantized_regression()
    inference = {id(m) for m in program.graphs["inference"].modules()}
    derived = [
        m
        for m in program.training_quantizers.modules()
        if isinstance(m, _DerivedObserverOrFakeQuantize)
    ]
    assert len(derived) == 2
    assert all(id(s) in inference for m in derived for s in m.obs_or_fqs)
    program.train()
    program(x, labels=torch.randn(4, 8)).backward()
    program.model.zero_grad(set_to_none=True)
    assert gradient_program(program.model) is not None


def test_convert_bakes_the_inference_graphs():
    program = tiny_program(quantizer())
    generator = Generator(program, max_positions=CACHE_LEN)
    prompt = torch.randint(0, VOCAB, (1, 70))
    for _ in range(2):
        generator.generate(prompt, NEW_TOKENS)
    program.convert()
    assert program.converted
    assert not fake_quants(program.graphs["prefill"])
    assert not program.inference_quantizers
    program.eval()
    generated = generator.generate(prompt, NEW_TOKENS)
    assert generated.shape == (1, 70 + NEW_TOKENS)
    with pytest.raises(RuntimeError):
        program(input_ids=prompt, labels=prompt, use_cache=False)
    with pytest.raises(RuntimeError):
        program.train()
    regression, x = quantized_regression()
    for _ in range(2):
        regression.run("inference", x)
    regression.convert()
    assert regression.run("inference", x).shape == (4, 8)
    with pytest.raises(RuntimeError):
        regression(x)


def test_convert_shares_block_quantized_weights():
    """Prefill and decode read one set of block-quantized weight buffers,
    the very tensors, so a paired compile places each weight once."""
    program = tiny_program(quantizer(weight=MXINT8), training=False)
    generator = Generator(program, max_positions=CACHE_LEN)
    generator.generate(torch.randint(0, VOCAB, (1, 70)), NEW_TOKENS)
    program.convert()
    weights = {
        stage: {
            name: id(buffer)
            for name, buffer in program.graphs[stage].named_buffers()
            if "_weight_" in name
        }
        for stage in INFERENCE
    }
    assert weights["prefill"]
    assert set(weights["prefill"].values()) == set(weights["decode"].values())
    for stage in INFERENCE:
        layout = program.graphs[stage].meta["weight_layout"]
        assert layout == DEFAULT_WEIGHT_LAYOUT
