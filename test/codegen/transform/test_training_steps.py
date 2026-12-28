"""What is captured of a training step (``quantization/training.py``)."""

import pytest
import torch
from helpers import BF16, compile_program, lower_training_step

from voyager_compiler.program import GRADIENT

ROWS, WIDTH = 6, 32
QUANTIZE = torch.ops.quantized_ops.quantize_mx.default


class Step(torch.nn.Module):
    """The loss ``body(linear, x)``."""

    def __init__(self, body, width=WIDTH):
        super().__init__()
        self.linear = torch.nn.Linear(WIDTH, width, bias=False)
        self.body = body

    def forward(self, x):
        return self.body(self.linear, x)


def mean_square(x):
    return (x**2).mean()


def quantize_of(operand):
    """The quantize that makes the codes of a GEMM's operand."""
    while operand.target is not QUANTIZE:
        operand = operand.args[0]
    return operand


def test_a_square_quantizes_each_operand_along_its_own_axis(tmp_path):
    """An input has a scale for each block of a row, a weight for each block of
    a column, also where both are one matrix."""

    def loss(linear, x):
        square = linear(x)
        return mean_square(square @ square)

    batch = (torch.randn(WIDTH, WIDTH, dtype=BF16),)
    program = lower_training_step(Step(loss), batch, "MXFP4")
    nodes = program.graphs[GRADIENT].graph.nodes
    gemms = [node for node in nodes if "matmul_mx" in str(node.target)]
    pairs = [[quantize_of(x) for x in gemm.args[:2]] for gemm in gemms]
    (square,) = (pair for pair in pairs if pair[0].args[0] is pair[1].args[0])
    assert [quantize.args[2] for quantize in square] == [(-1,), (-2,)]
    compile_program(program, {GRADIENT: tmp_path})


def test_a_gemm_without_a_gradient_is_not_taken_for_the_one_ahead(tmp_path):
    """Autograd counts only ops that take a gradient; the other ones have the
    number of the last such op."""

    def loss(linear, x):
        row = x.sum(0, keepdim=True)
        column = row.transpose(-1, -2)
        made, constant = linear(x), row @ column
        return mean_square(made) + constant.mean()

    batch = (torch.randn(ROWS, WIDTH, dtype=BF16),)
    program = lower_training_step(Step(loss, 1), batch)
    compile_program(program, {GRADIENT: tmp_path})


@pytest.mark.parametrize("scheme", ["BF16", "MXFP4"])
def test_gradients_that_are_added_up_can_lie_in_any_order(scheme, tmp_path):
    """The gradient of the sum is repeated along the rows, that of the slice
    comes through a permute."""

    def loss(linear, x):
        made = linear(x)
        turned = made.permute(0, 2, 1)[1:2]
        half = turned[:, :8] * 3 + turned[:, 8:16]
        return mean_square(made.sum(2, keepdim=True)) + mean_square(half)

    batch = (torch.randn(ROWS, 3, WIDTH, dtype=BF16),)
    program = lower_training_step(Step(loss, 16), batch, scheme)
    compile_program(program, {GRADIENT: tmp_path})
