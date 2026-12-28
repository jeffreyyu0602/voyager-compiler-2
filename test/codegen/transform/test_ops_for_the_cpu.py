"""What no unit computes runs on the CPU, with right values."""

import pytest
import torch
import torch.nn.functional as F
from helpers import BF16, bf16, compile_model

from voyager_compiler.backend.trainium import TRN2

ROWS, FEATURES = 8, 64


def running_count(x, numbers):
    return x * 2, numbers.cumsum(-1)


def sorted_values(x, numbers):
    values, places = (x * 2).sort(-1)
    return values + 1, places


def fraction_of_a_power(x, numbers):
    return (x.abs() + 1) ** 1.5 * 2


def conv_of_a_computed_weight(x, numbers):
    image, taps = x.reshape(1, 2, 16, 16), x[:4, :18] * 2
    return F.conv2d(image, taps.reshape(4, 2, 3, 3), padding=1) * 2


def conv_of_two_groups(x, numbers):
    image, weight = x.reshape(1, 4, 8, 16), torch.ones(8, 2, 3, 3)
    return F.conv2d(image, weight.to(x.dtype), padding=1, groups=2) * 2


@pytest.mark.parametrize(
    "step, on_cpu",
    [
        (running_count, []),
        (sorted_values, ["sort"]),
        (fraction_of_a_power, ["pow"]),
        (conv_of_a_computed_weight, ["conv2d"]),
        (conv_of_two_groups, ["conv2d"]),
    ],
)
def test_an_op_without_a_rule_runs_on_the_cpu(step, on_cpu, tmp_path):
    """Trainium writes such ops as others that its engines have, if it knows
    how. Index arithmetic, as a running count, is the CPU's in any case."""
    inputs = bf16(ROWS, FEATURES), torch.randint(9, (ROWS, FEATURES))
    compile_model(step, inputs, tmp_path, config=TRN2, on_cpu=on_cpu)


@pytest.mark.parametrize(
    "channels, made, groups, has_unit",
    [
        (4, 8, 2, False),
        (40, 80, 40, False),
        (40, 40, 40, True),
    ],
)
def test_a_conv_of_groups_is_padded_as_its_unit_wants(
    channels, made, groups, has_unit, tmp_path
):
    """A depthwise conv gets a whole group for each channel that is added. One
    of other groups is the CPU's and stays as it is."""
    conv = torch.nn.Conv2d(channels, made, 3, padding=1, groups=groups)
    model = torch.nn.Sequential(conv, torch.nn.ReLU()).to(BF16)
    run = compile_model(model, (bf16(1, channels, 14, 14),), tmp_path, "BF16")
    assert run.ops == [["_0", "relu"] if has_unit else ["relu"]]
