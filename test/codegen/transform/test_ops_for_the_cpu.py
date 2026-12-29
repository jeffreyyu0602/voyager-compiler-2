"""What no unit computes becomes ops that one does, or runs on the CPU, with
right values."""

import re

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


def pool_of_uneven_windows(x, numbers):
    # PyTorch takes one apart only if all its windows are alike.
    return F.adaptive_max_pool2d(x.reshape(1, 2, 16, 16), (5, 5)) + 1


@pytest.mark.parametrize(
    "step, on_cpu",
    [
        (running_count, []),
        (sorted_values, ["sort"]),
        (fraction_of_a_power, ["pow"]),
        (conv_of_a_computed_weight, []),
        (conv_of_two_groups, ["conv2d"]),
        (pool_of_uneven_windows, ["adaptive_max_pool2d"]),
    ],
)
def test_an_op_without_a_rule_runs_on_the_cpu(step, on_cpu, tmp_path):
    """Trainium writes such ops as others that its engines have, if it knows
    how. Index arithmetic, as a running count, is the CPU's in any case."""
    inputs = bf16(ROWS, FEATURES), torch.randint(9, (ROWS, FEATURES))
    compile_model(step, inputs, tmp_path, config=TRN2, on_cpu=on_cpu)


@pytest.mark.parametrize("config", [None, TRN2])
@pytest.mark.parametrize(
    "queries, keys, is_written_out", [(1, 25, True), (64, 256, False)]
)
def test_an_attention_of_few_scores_is_not_the_arrays(
    tmp_path, config, queries, keys, is_written_out
):
    """The products of one query and 25 keys take the vector unit less time
    than the array's step would, those of 64 queries and 256 keys more."""
    sizes = queries, keys, keys
    inputs = tuple(bf16(16, 4, size, 64) for size in sizes)
    attend = F.scaled_dot_product_attention
    run = compile_model(attend, inputs, tmp_path, "BF16", config)
    name = "sdpa" if config is TRN2 else "scaled_dot_product_attention"
    assert is_written_out == (not run.lines(name))


@pytest.mark.parametrize("config", [None, TRN2])
def test_the_cpu_computes_no_constant(tmp_path, config):
    """The positions of a grid are the expands of its rows and columns. The
    cosines of their angles are stored, as no unit has them. The rows that a
    unit adds are not stored expanded."""

    def f(x):
        rows, columns = torch.arange(24.0), torch.arange(32.0)
        grid = torch.stack(torch.meshgrid(rows, columns, indexing="ij"), -1)
        angles = (grid[..., None] * torch.arange(16) / 100).flatten(2)
        turned = x * angles.cos().to(x.dtype)
        return turned + rows.to(x.dtype)[:, None, None].expand(x.shape)

    run = compile_model(f, (bf16(24, 32, 32),), tmp_path, config=config)
    assert not run.lines("aten.cos")
    stored = re.findall(r"= get_attr .*tensor<24x32x32x", run.fused)
    assert len(stored) == 1


@pytest.mark.parametrize(
    "op",
    [
        lambda x, y: torch.linalg.matrix_power(x, 0),
        lambda x, y: F.hinge_embedding_loss(x, y.sign(), reduction="none"),
    ],
    ids=["a power of 0", "a hinge loss"],
)
def test_a_composite_op_writes_only_what_it_made(tmp_path, op):
    """PyTorch makes the power 0 of a matrix by writing into its clone, which
    is the program's own input behind ``transform()``."""
    x, y = bf16(FEATURES, FEATURES), bf16(FEATURES, FEATURES)
    compile_model(lambda x, y: op(x, y) + x, (x, y), tmp_path)


@pytest.mark.parametrize(
    "channels, made, groups, is_depthwise",
    [
        (4, 8, 2, False),
        (40, 80, 40, False),
        (40, 40, 40, True),
    ],
)
def test_a_conv_of_groups_is_padded_as_its_unit_wants(
    channels, made, groups, is_depthwise, tmp_path
):
    """A depthwise conv gets a whole group for each channel that is added. One
    of other groups becomes a GEMM for each."""
    conv = torch.nn.Conv2d(channels, made, 3, padding=1, groups=groups)
    model = torch.nn.Sequential(conv, torch.nn.ReLU()).to(BF16)
    run = compile_model(model, (bf16(1, channels, 14, 14),), tmp_path, "BF16")
    assert bool(run.lines("voyager.matmul")) != is_depthwise
    if is_depthwise:
        assert run.ops == [["_0", "relu"]]


@pytest.mark.parametrize(
    "config, size", [(None, 32), (TRN2, 64)], ids=["Voyager", "Trainium"]
)
def test_a_triangular_solve_takes_no_power_of_its_matrix(
    tmp_path, config, size
):
    """The keys of a delta rule repeat, as those of a text do. So the powers of
    the system's strict part grow with each row, up to 1e13 for 64 of them,
    while its inverse stays below 2."""
    heads = 1, 4
    kinds = torch.randn(*heads, 2, 64)[:, :, torch.randint(2, (size,))]
    keys = kinds + 0.05 * torch.randn(*heads, size, 64)
    keys = F.normalize(keys, dim=-1)
    system = (keys @ keys.mT).tril(-1) + torch.eye(size)

    def f(system, x):
        solved = torch.linalg.solve_triangular(
            system.float(), x.float(), upper=False, unitriangular=True
        )
        return solved.to(BF16)

    inputs = system.to(BF16), bf16(*heads, size, 64)
    run = compile_model(f, inputs, tmp_path, config=config)
    assert run.kernels


def test_solves_by_the_matrices_of_a_batch_share_its_inverse(tmp_path):
    """rwkv7 solves for one chunk of tokens after the other, each from the
    state that the last one left. Only the last GEMM of each waits for it."""
    count, size = 3, 32

    def f(systems, x):
        systems, x = systems.float(), x.float()
        for place in range(count):
            x = torch.linalg.solve_triangular(
                systems[:, place], x, upper=False, unitriangular=True
            )
        return x.to(BF16)

    systems = torch.randn(2, count, size, size).tril(-1) / size
    inputs = (systems + torch.eye(size)).to(BF16), bf16(2, size, 64)
    run = compile_model(f, inputs, tmp_path)
    # Two for each doubling of the blocks, from two rows on.
    of_the_inverse = 2 * 4
    assert len(run.lines("voyager.matmul")) == of_the_inverse + count
