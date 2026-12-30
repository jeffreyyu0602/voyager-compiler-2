"""The attention of a training step on Trainium (``planner/attention.md``): a
flash kernel that also stores each row's largest score and its sum, and a
kernel for its backward."""

import logging

import pytest
import torch
import torch.nn.functional as F
from helpers import (
    BF16,
    CALIBRATION_RUNS,
    bf16,
    compile_program,
    linear,
    transform_and_compare,
)
from test_kernels import BY_NEURONX_CC, IN_SIMULATOR, check_nki

from voyager_compiler import Program, Stage, get_default_quantizer
from voyager_compiler.backend.trainium import TRN2
from voyager_compiler.program import GRADIENT
from voyager_compiler.quantization import TRAINING

HEADS, KEY_HEADS, HEAD = 4, 2, 64
FORWARD, BACKWARD = "sdpa_forward", "sdpa_backward"


class Attention(torch.nn.Module):
    """The loss of an attention whose queries share the heads of key and value
    in groups, causal or under a mask that hides one query's keys."""

    def __init__(self, is_causal):
        super().__init__()
        self.query = linear(HEADS * HEAD, HEADS * HEAD)
        self.key = linear(HEADS * HEAD, KEY_HEADS * HEAD)
        self.value = linear(HEADS * HEAD, KEY_HEADS * HEAD)
        self.is_causal = is_causal

    def forward(self, x):
        tokens = x.shape[1]

        def heads(y, count):
            return y.view(1, tokens, count, HEAD).transpose(1, 2)

        def repeated(y):
            group = HEADS // KEY_HEADS
            y = y[:, :, None].expand(1, KEY_HEADS, group, tokens, HEAD)
            return y.reshape(1, HEADS, tokens, HEAD)

        mask = None
        if not self.is_causal:
            is_hidden = torch.arange(tokens) == 3
            mask = torch.where(is_hidden[:, None], float("-inf"), 0.0)
            mask = mask.expand(tokens, tokens).to(x.dtype)
        y = F.scaled_dot_product_attention(
            heads(self.query(x), HEADS),
            repeated(heads(self.key(x), KEY_HEADS)),
            repeated(heads(self.value(x), KEY_HEADS)),
            attn_mask=mask,
            is_causal=self.is_causal,
        )
        return torch.mean(y**2)


def compiled_step(is_causal, tokens, folder):
    """The compiled gradients of the attention on so many tokens, each
    kernel's loop nest compared with its ops."""
    model, batch = Attention(is_causal).to(BF16), (bf16(1, tokens, 256),)
    quantizer = get_default_quantizer()
    stage = Stage(model, batch)
    program = Program(model.train(), quantizer, {}, training=stage, config=TRN2)
    with torch.enable_grad():
        program.calibrate([[(TRAINING, batch, {})]] * CALIBRATION_RUNS)
        program.convert(optimizer=torch.optim.AdamW)
    with torch.no_grad():
        transform_and_compare(program, keep_fp32=False)
    run = compile_program(program, {GRADIENT: folder}, check_kernels=True)
    return run[GRADIENT]


def kernels_of(run, op):
    return [k for k in run.kernels if any(op in name for name in k["ops"])]


@pytest.mark.parametrize("tokens", [256, 1024])
def test_an_attention_and_its_backward_are_two_kernels(tmp_path, tokens):
    """Each is a kernel alone.  With 1,024 tokens the backward walks several
    tiles of queries and of keys: later ones add to the gradients on chip."""
    run = compiled_step(True, tokens, tmp_path)
    (forward,), (backward,) = (
        kernels_of(run, op) for op in (FORWARD, BACKWARD)
    )
    assert len(backward["ops"]) == 1
    # The heads of the key, the query tiles of a head, its key tiles.
    assert (backward["grid"][2] > 1) == (tokens == 1024)
    padded = f"<1x{KEY_HEADS}x{2 * tokens}x{tokens}x"
    assert padded not in run.fused and "softmax" not in run.fused
    check_nki(run, IN_SIMULATOR)
    check_nki(run, BY_NEURONX_CC)


def test_a_pair_without_a_backward_kernel_is_gemms(tmp_path, caplog):
    """The backward has no kernel for a mask of the model: the attention and
    its backward are GEMMs and a softmax, and a warning says so."""
    with caplog.at_level(logging.WARNING):
        run = compiled_step(False, 128, tmp_path)
    assert "no kernel takes its backward" in caplog.text
    assert not kernels_of(run, FORWARD) and not kernels_of(run, BACKWARD)
