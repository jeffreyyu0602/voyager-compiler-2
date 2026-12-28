"""What export makes of a model (``export_utils.py``): a region under autocast
stays the model's own ops, and what the values of an input decide is settled by
the example, as a program has fixed shapes."""

import copy

import pytest
import torch
import torch.nn.functional as F
from fusion_record import ops_of_kind
from helpers import (
    BF16,
    assert_graded,
    bf16,
    compile_model,
    compile_program,
    conv,
    heads,
    linear,
    lower_training_step,
)

from voyager_compiler.codegen.bufferize.kernel_check import ROUNDED_LIMIT
from voyager_compiler.program import GRADIENT

SIDE, TOKENS = 16, 256
ATTENTION = {"BF16": "scaled_dot_product_attention", "MXINT8": "sdpa_mx"}


class UnderAutocast(torch.nn.Module):
    """The loss of a linear behind a region with linears, a conv and an
    attention."""

    def __init__(self):
        super().__init__()
        self.linear, self.conv = linear(64, 32), conv(32, 64, 3)
        self.to_heads, self.head = linear(64, 64), linear(32, 32)

    def forward(self, x):
        with torch.autocast("cpu", BF16):
            image = self.linear(x).transpose(1, 2).unflatten(-1, (SIDE, SIDE))
            y = self.to_heads(self.conv(image).flatten(2).transpose(1, 2))
            y = heads(y, 2)
            y = F.scaled_dot_product_attention(y, y * 0.5, y * 2)
        return torch.mean(self.head(y) ** 2)


def test_a_region_under_autocast_has_the_gradients_of_the_model(tmp_path):
    """Compared with the model itself: where export cuts a gradient, the
    exported graph lacks it too."""
    model, batch = UnderAutocast().to(BF16), (bf16(1, TOKENS, 64),)
    eager = copy.deepcopy(model)
    eager(*batch).backward()
    program = lower_training_step(model, batch)
    compile_program(program, {GRADIENT: tmp_path})
    # The step takes the weights and the batch, and writes into the rest.
    inputs = program.stages[GRADIENT].args
    program.run(GRADIENT, *inputs)
    weights = dict(eager.named_parameters())
    gradients = inputs[len(weights) + len(batch) :]
    assert len(gradients) == len(weights), "a weight has no gradient"
    for (name, weight), got in zip(weights.items(), gradients):
        assert_graded(weight.grad, got, ROUNDED_LIMIT, name)


@pytest.mark.parametrize("scheme", list(ATTENTION))
def test_an_attention_under_autocast_stays_whole(tmp_path, scheme):
    """Behind it stands the ``view`` of a vision tower, which is legal for the
    memory layout of the attention's result only."""

    def f(x):
        with torch.autocast("cpu", BF16):
            y = heads(x, 2)
            y = F.scaled_dot_product_attention(y, y * 0.5, y * 2)
            return y.transpose(1, 2).view(1, TOKENS, 128)

    run = compile_model(f, (bf16(1, TOKENS, 128),), tmp_path, scheme)
    # Taken apart it would be two matmuls and a softmax.
    (attention,) = ops_of_kind(run, ATTENTION[scheme])
    assert [attention] in [kernel["ops"] for kernel in run.kernels]


class ByValues(torch.nn.Module):
    """Adds features to the tokens that are an image's, scales by the entry of
    a table at a step, and cuts the rows by lengths that it stores."""

    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.linspace(0.5, 1, 8))
        self.register_buffer("lengths", torch.tensor([64, 192]))

    def forward(self, x, ids, features, step):
        is_image = ids == 7
        y = x.clone()
        y[is_image] = y[is_image] + features
        y = y / self.table[step]
        ahead, behind = torch.split(y, self.lengths.tolist(), 1)
        return torch.cat([torch.relu(ahead), behind * 2], 1)


def test_what_values_decide_is_settled_by_the_example(tmp_path, caplog):
    """The program holds for other places of as many image tokens and for any
    step; a warning names the input that decides the number."""
    first, other = torch.zeros(2, 1, TOKENS, dtype=torch.long)
    first[:, 5:37], other[:, 100:164:2] = 7, 7
    x, features = bf16(1, TOKENS, 64), bf16(32, 64)
    inputs = x, first, features, torch.tensor(3)
    model = ByValues()
    # The CPU looks up the places of the image tokens.
    options = dict(on_cpu=["nonzero_static"])
    run = compile_model(model, inputs, tmp_path, "BF16", **options)
    assert "the values of ids decide how many rows" in caplog.text
    inputs = x, other, features, torch.tensor(6)
    got = run.graph_module(*inputs)
    assert_graded(model(*inputs), got, ROUNDED_LIMIT, "other values")
