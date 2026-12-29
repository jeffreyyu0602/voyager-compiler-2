"""A bias that several GEMMs read, in the schemes with one scale for each
tensor.

A bias is stored divided by the scales of its GEMM's input and weight. The
numerics checks compare with the converted model, so these compare with the
model before it was quantized."""

import copy

import pytest
import torch
from helpers import (
    BF16,
    CALIBRATION_RUNS,
    accelerator,
    bf16,
    cloned,
    compile_program,
    quantizer_for,
)

from voyager_compiler import Program, Stage
from voyager_compiler.conversion_check import PreparedGemms
from voyager_compiler.ops import is_gemm_op

FEATURES = 64
# A bias of the wrong scale is off by its own size.
WRONG = 0.5


class Projections(torch.nn.Module):
    """One layer on two inputs, the second ten times as large. Its bias is
    larger than what it adds to."""

    def __init__(self, layer, *shape):
        super().__init__()
        self.layer = layer
        layer.bias.data.mul_(20)
        self.inputs = bf16(*shape), bf16(*shape) * 10

    def forward(self, small, large):
        return self.layer(small), self.layer(large)


def linear():
    return Projections(torch.nn.Linear(FEATURES, FEATURES), 64, FEATURES)


def conv():
    layer = torch.nn.Conv2d(FEATURES, FEATURES, 3, padding=1)
    return Projections(layer, 1, FEATURES, 14, 14)


def error(want, got):
    return (got.float() - want.float()).norm() / want.float().norm()


@pytest.mark.parametrize("scheme", ["FP8", "INT8"])
@pytest.mark.parametrize("make", [linear, conv])
@torch.no_grad()
def test_a_bias_has_the_scale_of_each_input(make, scheme, tmp_path):
    model = make().to(BF16).requires_grad_(False)
    small, large = inputs = model.inputs
    expected = copy.deepcopy(model)(*inputs)
    config = accelerator(scheme)
    # Both programs read the layer at both scales.
    stages = {
        "first": Stage(model, (small, large)),
        "second": Stage(model, (small, large)),
    }
    program = Program(
        model, quantizer_for(scheme, config), stages, config=config
    )
    batch = [(name, inputs, {}) for name in stages]
    program.calibrate([batch] * CALIBRATION_RUNS)
    program.convert()
    program.transform(keep_fp32=False)
    folders = {name: tmp_path / name for name in stages}
    compile_program(program, folders)

    biases = {}
    for name in stages:
        graph = program.graphs[name]
        for want, got in zip(expected, graph(*cloned(inputs)), strict=True):
            assert error(want, got.reshape(want.shape)) < WRONG
        biases[name] = {
            path: tensor
            for path, tensor in graph.named_buffers()
            if "bias" in path
        }
    # One for each scale, and both programs have the same two.
    assert len(biases["first"]) == 2
    assert biases["first"].keys() == biases["second"].keys()
    for path, tensor in biases["first"].items():
        assert torch.equal(tensor, biases["second"][path])


@pytest.mark.parametrize("scheme", ["FP8", "INT8"])
@torch.no_grad()
def test_the_conversion_check_finds_a_bias_of_another_scale(scheme):
    """It compares each GEMM alone, where rounding hides no wrong scale."""
    model = linear().to(BF16).requires_grad_(False)
    config = accelerator(scheme)
    stages = {name: Stage(model, model.inputs) for name in ("right", "wrong")}
    program = Program(
        model, quantizer_for(scheme, config), stages, config=config
    )
    program.calibrate([[("right", model.inputs, {})]] * CALIBRATION_RUNS)
    program.eval()
    gemms = PreparedGemms(program)
    for name in stages:
        gemms.run(name)
    program.convert()
    graph = program.graphs["wrong"]
    small, large = filter(is_gemm_op, graph.graph.nodes)
    large.update_arg(2, small.args[2])
    grades = gemms.compare()
    assert [grade.passed for _, grade in grades["right"]] == [True, True]
    assert [grade.passed for _, grade in grades["wrong"]] == [True, False]
