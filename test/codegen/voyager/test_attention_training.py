"""The attention of a training step: a flash kernel and the kernel of its
backward (``planner/attention.md``), which reads the attention's operands, its
result and of each row two numbers, where GEMMs and a softmax read a
probability for each query and key."""

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from helpers import (
    BF16,
    CALIBRATION_RUNS,
    NO_PLAN,
    SCHEMES,
    accelerator,
    assert_graded,
    bf16,
    compile_program,
    install_deferred_constants,
    linear,
    lower_training_step,
    transform_and_compare,
)

from voyager_compiler import Program, Stage, get_default_quantizer

from voyager_compiler.codegen.bufferize import kernel_check
from voyager_compiler.codegen.bufferize.kernel_check import ROUNDED_LIMIT
from voyager_compiler.codegen.fusion.handover import FUSED
from voyager_compiler.program import GRADIENT
from voyager_compiler.quantization import TRAINING

HEADS, KEY_HEADS, HEAD = 4, 2, 64
FORWARD, BACKWARD = "sdpa_forward", "sdpa_backward"
SOFTMAX = "aten.softmax.int"


class Attention(torch.nn.Module):
    """The loss of an attention whose queries share the heads of key and value
    in groups, as a language model's do.

    Args:
        mask: ``"causal"``, ``"hidden row"`` for an additive mask that hides
            all keys from one query, or None.
    """

    def __init__(self, mask="causal"):
        super().__init__()
        self.query = linear(HEADS * HEAD, HEADS * HEAD)
        self.key = linear(HEADS * HEAD, KEY_HEADS * HEAD)
        self.value = linear(HEADS * HEAD, KEY_HEADS * HEAD)
        self.mask = mask

    def forward(self, x):
        tokens = x.shape[1]

        def heads(y, count):
            return y.view(1, tokens, count, HEAD).transpose(1, 2)

        def repeated(y):
            group = HEADS // KEY_HEADS
            y = y[:, :, None].expand(1, KEY_HEADS, group, tokens, HEAD)
            return y.reshape(1, HEADS, tokens, HEAD)

        query = heads(self.query(x), HEADS)
        key = repeated(heads(self.key(x), KEY_HEADS))
        value = repeated(heads(self.value(x), KEY_HEADS))
        mask = None
        if self.mask == "hidden row":
            is_hidden = torch.arange(tokens) == 3
            mask = torch.where(is_hidden[:, None], float("-inf"), 0.0)
            mask = mask.expand(tokens, tokens).to(x.dtype)
        y = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=self.mask == "causal"
        )
        return torch.mean(y**2)


def step_of(model, tokens):
    """The lowered training step of ``model`` on so many tokens, its ops by
    short name, and the gradients of its weights against the model's own."""
    model, batch = model.to(BF16), (bf16(1, tokens, HEADS * HEAD),)
    eager = copy.deepcopy(model)
    eager(*batch).backward()
    program = lower_training_step(model, batch)
    graph = program.graphs[GRADIENT].graph
    ops = {}
    for node in graph.nodes:
        if node.op == "call_function":
            name = getattr(node.target, "__name__", str(node.target))
            ops.setdefault(name.split(".")[0], []).append(node)
    inputs = program.stages[GRADIENT].args
    program.run(GRADIENT, *inputs)
    weights = dict(eager.named_parameters())
    gradients = inputs[len(weights) + 1 :]
    for (name, weight), got in zip(weights.items(), gradients):
        assert_graded(weight.grad, got, ROUNDED_LIMIT, name)
    return ops


def compiled_step(mask, tokens, folder):
    """The compiled gradients of an attention on so many tokens, each kernel
    compared with its ops, and the program's results with the lowered step's."""
    model, batch = Attention(mask).to(BF16), (bf16(1, tokens, HEADS * HEAD),)
    program = lower_training_step(model, batch)
    run = compile_program(program, {GRADIENT: folder}, check_kernels=True)
    return run[GRADIENT]


def kernels_of(run, op):
    """The kernels of a run whose only op is an ``op``."""
    return [
        kernel
        for kernel in run.kernels
        if len(kernel["ops"]) == 1 and kernel["ops"][0].startswith(op)
    ]


@pytest.mark.parametrize("tokens", [128, 100])
def test_a_training_attention_is_a_forward_and_a_backward(tokens):
    """No value has an element for each query and key.  Key and value are read
    with their own heads, and the backward gives the gradients of those.  With
    100 tokens both ops read the same padded operands, and the backward the
    attention's padded result."""
    ops = step_of(Attention(), tokens)
    (forward,), (backward,) = ops[FORWARD], ops[BACKWARD]
    assert "softmax" not in ops and "_softmax" not in ops
    assert forward.args[:6] == backward.args[:6]
    assert forward.kwargs["enable_gqa"] and backward.kwargs["enable_gqa"]
    assert forward.args[1].shape[1] == KEY_HEADS
    read = [operand.args[0] for operand in backward.args[7:]]
    assert read == [forward] * 3
    padded = -(-tokens // 64) * 64
    shapes = [tuple(value.shape) for value in backward.value]
    assert shapes == [
        (1, HEADS, padded, HEAD),
        (1, KEY_HEADS, padded, HEAD),
        (1, KEY_HEADS, padded, HEAD),
    ]
    squares = [tuple(n.shape) for nodes in ops.values() for n in nodes]
    assert (1, HEADS, padded, padded) not in squares


def test_a_query_that_sees_no_key_has_no_gradient():
    """The kernels give such a row the mean of the values, so its result is
    cleared behind the attention and its gradient ahead of the backward."""
    ops = step_of(Attention("hidden row"), 128)
    (forward,), (backward,) = ops[FORWARD], ops[BACKWARD]
    assert forward.args[3] is backward.args[3]
    assert forward.args[3].value.isfinite().all()
    cleared = backward.args[6]
    assert cleared.target is torch.ops.aten.mul.Tensor
    factors = cleared.args[1].value.flatten()
    assert factors[3] == 0 and factors.sum() == 127


def test_a_small_attention_is_written_out_with_its_backward():
    """Eight queries on eight keys are products that the vector unit sums; so
    are the gradients, from the same probabilities."""
    ops = step_of(Attention(mask=None), 8)
    assert FORWARD not in ops and BACKWARD not in ops
    assert "scaled_dot_product_attention" not in ops
    assert len(ops["softmax"]) == 1


@pytest.mark.parametrize("tokens", [256, 512, 100])
def test_an_attention_and_its_backward_are_two_kernels(tmp_path, tokens):
    """Each is a kernel alone.  With 512 tokens a block of rows skips the keys
    behind it, with 100 the loads pad.  No GEMM and no softmax has an element
    for each query and key."""
    run = compiled_step("causal", tokens, tmp_path)
    (forward,), (backward,) = (
        kernels_of(run, op) for op in (FORWARD, BACKWARD)
    )
    # The linears ahead, stacked, and the gradient of each weight.
    assert not run.lines(SOFTMAX) and len(run.lines("voyager.matmul")) == 4
    padded = -(-tokens // 64) * 64
    # Of all heads, or of the heads of a group as more rows.
    group = HEADS // KEY_HEADS
    for heads, rows in ((HEADS, padded), (KEY_HEADS, group * padded)):
        assert f"<1x{heads}x{rows}x{padded}xbf16>" not in run.fused
    for kernel in (forward, backward):
        skips = kernel["steps"] < math.prod(kernel["grid"])
        assert skips == (tokens == 512)


@pytest.mark.parametrize("mask", ["hidden row", None])
def test_the_backward_takes_the_mask_of_its_attention(tmp_path, mask):
    """A mask of the model, or the one that hides padded keys from all queries,
    is added to the scores that the backward computes again."""
    run = compiled_step(mask, 100 if mask is None else 128, tmp_path)
    assert kernels_of(run, FORWARD) and kernels_of(run, BACKWARD)
    assert not run.lines(SOFTMAX)


def test_an_attention_without_a_backward_kernel_is_gemms(tmp_path, caplog):
    """Eight causal queries fill no vector of the backward's scores: the
    attention and its backward are GEMMs on the array, and a warning says so."""
    run = compiled_step("causal", 8, tmp_path)
    assert "the planner has no kernel for it" in caplog.text
    assert not kernels_of(run, FORWARD) and not kernels_of(run, BACKWARD)
    assert len(run.lines(SOFTMAX)) == 1


def test_a_step_with_block_scales_multiplies_codes_in_both_kernels(tmp_path):
    """In MXFP4 the backward reads query, key, value and the gradient as
    codes, each quantized along what its GEMMs sum over, and quantizes the
    probabilities and the gradient of the scores itself: its five GEMMs are
    ``matmul_mx``.  Each kernel is compared with its own op on the operands
    that it gets: the attention's kernel rounds the probabilities block by
    block of keys, so the program's gradients differ from the ops' by more
    than one kernel may."""
    model, batch = Attention().to(BF16), (bf16(1, 128, HEADS * HEAD),)
    program = lower_training_step(model, batch, "MXFP4")
    graph = program.graphs[GRADIENT]
    ops = {}
    for node in graph.graph.nodes:
        if node.op == "call_function":
            ops.setdefault(node.target.__name__.split(".")[0], []).append(node)
    (forward,), (backward,) = ops[FORWARD], ops[BACKWARD]
    assert "softmax" not in ops and "dequantize_mx" not in ops
    assert forward.args[:3] == backward.args[:3]
    scales = ("query", "key", "query_by_rows", "key_by_keys")
    scales += ("value_by_features", "grad_by_features", "grad_by_rows")
    assert all(backward.kwargs[f"{name}_scale"] is not None for name in scales)
    # Blocks of 32 along the rows of a head, and along its keys.  The key is
    # quantized ahead of the repeat of its heads, and read with its own.
    assert forward.kwargs["enable_gqa"] and backward.kwargs["enable_gqa"]
    shape = tuple(backward.kwargs["query_by_rows_scale"].shape)
    assert shape == (1, HEADS, 128 // 32, HEAD)
    shape = tuple(backward.kwargs["key_by_keys_scale"].shape)
    assert shape == (1, KEY_HEADS, 128 // 32, HEAD)

    install_deferred_constants(graph)
    program.compile(
        {GRADIENT: str(tmp_path)}, dump_tensors=False, check_kernels=True
    )
    found = kernel_check.findings(graph.meta["kernel_values"])
    assert not found, f"{found[0].what}: {found[0].detail}"
    assert not [w for w in graph.meta[FUSED].warnings if NO_PLAN in w]
    nest = (tmp_path / "bufferized.txt").read_text()
    kernel = nest[nest.index("sdpa_backward") :]
    assert kernel.count("matmul_mx") >= 5 and "voyager.matmul(" not in kernel
    assert kernel.count("quantize_mx") >= 3


def test_a_head_without_room_on_chip_is_summed_in_dram(tmp_path):
    """On a scratchpad of 256 KB the gradients of key and value of a head of
    512 keys have no room beside the tiles of a step.  The backward then keeps
    a block of keys of each: a step loads what earlier rows have added to it,
    adds its part and stores it."""
    model, batch = Attention(mask=None).to(BF16), (bf16(1, 512, HEADS * HEAD),)
    build = SCHEMES["BF16"]
    program = Program(
        model.train(),
        get_default_quantizer(),
        {},
        training=Stage(model, batch),
        config=accelerator(build, scratchpad_size=256 * 1024),
    )
    with torch.enable_grad():
        program.calibrate([[(TRAINING, batch, {})]] * CALIBRATION_RUNS)
        program.convert(optimizer=torch.optim.AdamW)
    with torch.no_grad():
        transform_and_compare(program, keep_fp32=False)
    run = compile_program(program, {GRADIENT: tmp_path}, check_kernels=True)
    (backward,) = kernels_of(run[GRADIENT], BACKWARD)
    keys = backward["tile_sizes"]["k"][0]
    assert backward["tile_sizes"]["dk"] == [keys, HEAD] and keys < 512
    nest = (tmp_path / "bufferized.txt").read_text()
    assert "async_load(%sdpa_backward_default_1_out," in nest
