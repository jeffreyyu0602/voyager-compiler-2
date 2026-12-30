"""Tiles, loops, and the steps on which a pass runs
(``backend/voyager/planner/README.md``, sections 4, 5 and 8)."""

import re

import pytest
import torch
import torch.nn.functional as F
from fusion_record import (
    assert_pattern,
)
from helpers import (
    Linears,
    accelerator,
    bf16,
    compile_model,
    positive,
)

ROWS, WIDTH = 64, 256
# A tile of 8 KiB holds a part of the batches below.
SMALL_TILES = 8192


# Tiles


def test_short_rows_fill_whole_vectors(tmp_path):
    """Rows of 24 elements on 16 lanes: padded to 32 where one is read again
    for each row, else read end to end."""

    def product(x, y):
        return x * y

    def half_of_each_row(x, y):
        return torch.exp(x)[:, 24:] * y

    inputs = positive(32, 24), positive(1, 24)
    run = compile_model(product, inputs, tmp_path / "read_again")
    assert "alloc([32, 32], bf16, scratchpad)" in run.nest

    inputs = positive(32, 48), positive(32, 24)
    run = compile_model(half_of_each_row, inputs, tmp_path / "end_to_end")
    assert "tensor<1x768xbf16>" in run.nest


def test_padded_rows_are_not_joined_by_a_store(tmp_path):
    """The add loads ``x`` swapped, so its rows are the 4, padded to vectors of
    16. A store cannot join 3 of them to the 12 of the result."""

    def f(x, y):
        return (x + y).reshape(-1, 32)[:12].t()

    compile_model(f, (positive(6, 4, 32), positive(1, 4, 1)), tmp_path)


# The steps on which a part is there


def test_the_first_row_stays_for_the_steps_of_the_others(tmp_path):
    def f(x):
        y = torch.relu(x - 0.5)
        return y * y[:1]

    run = compile_model(f, (positive(8192, 128),), tmp_path)
    assert run.ops == [["sub", "relu", "mul"]]


def test_a_piece_of_a_cat_is_there_on_its_own_steps(tmp_path):
    """The loop goes over the two parts, and the cat has them the other way
    round."""

    def f(x, y, z):
        parts = x + y
        return torch.cat([-parts[1:], parts[:1]]).sum(1) + z

    inputs = positive(2, 8, 128), positive(2, 1, 128), positive(2, 128)
    config = accelerator(None, scratchpad_size=SMALL_TILES)
    run = compile_model(f, inputs, tmp_path, config=config)
    assert run.ops == [["add", "neg"], ["add", "sum_1", "add_1"]]


def test_a_cat_holds_the_sum_of_all_rounds(tmp_path):
    """The reduction of the GEMM is cut, and its result is a piece."""

    def f(x, weight, y):
        return torch.cat([x, x @ weight], 0).sum(0) + y

    inputs = positive(4, 256), positive(256, 256), positive(256)
    run = compile_model(f, inputs, tmp_path)
    assert run.ops == [["matmul", "sum_1", "add"]]


def test_a_sum_over_a_part_runs_on_the_steps_of_the_part(tmp_path):
    def f(x, y, scale, z):
        parts = x + y
        return parts * 2, (parts[:1].sum(1) + z) * scale

    inputs = positive(2, 16, 256), positive(2, 1, 256)
    inputs += positive(1, 256), positive(1, 256)
    config = accelerator(None, scratchpad_size=SMALL_TILES)
    run = compile_model(f, inputs, tmp_path, config=config)
    assert run.ops == [["add", "mul", "sum_1", "add_1", "mul_1"]]


def test_no_step_has_the_first_row_and_the_mean_of_all(tmp_path):
    """Such a tile is refused."""

    def f(x, weight):
        rows = x @ weight
        return rows[:1] + rows.mean(0, keepdim=True)

    run = compile_model(f, (positive(64, 64), positive(64, 128)), tmp_path)
    assert run.ops == [["matmul", "mean", "add"]]


# The steps on which a pass runs


def test_a_pass_runs_on_the_steps_that_bring_it_something_new(tmp_path):
    """The features and the reduction are cut. ``y * 3`` reads a tile that is
    the same for all steps along the features, and runs on the last of them."""
    rows, side = 128, 512

    def body(linears, x):
        y = x * 2
        return linears[0](y), y * 3

    model = Linears(body, [(side, side)])
    inputs = (bf16(rows, side),)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: mul",
        "matrix: linears_0 | first K step of each tile",
        "matrix+vector: linears_0 | last K step of each tile",
        "vector: mul_1 | last dim 1 step of each tile",
    ]
    (kernel,) = run.kernels
    tiles = side // kernel["tile_sizes"]["out0"][1]
    assert tiles > 1
    assert kernel["passes"][-1]["count"] == kernel["steps"] // tiles


def test_a_pass_whose_tiles_stay_the_same_runs_once(tmp_path):
    """The features are cut, and nothing but the GEMM has them."""

    def body(linears, x):
        means = (x * x).mean(-1, keepdim=True)
        return linears[0](x * means), torch.exp(means) * 3

    model = Linears(body, [(256, 512)])
    inputs = (bf16(128, 256),)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: mul mean | first step",
        "vector: mul_1 | first step",
        "matrix: linears_0",
        "vector: exp mul_2 | first step",
    ]


def test_a_fold_that_the_loops_cut_keeps_a_slot_for_each_step(tmp_path):
    """Two full reductions of values larger than the scratchpad: each step
    writes its part, and the last one folds the parts."""

    def f(a, b):
        return (a * b).abs().amax(), (a - b).sum()

    inputs = bf16(4096, 1024), bf16(4096, 1024)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: mul abs_1",
        "vector: - | last step",
        "vector: sub",
        "vector: - | last step",
    ]


@pytest.mark.parametrize(
    "f, shape",
    [
        (lambda x: x.abs().amax(), (768, 2560)),
        (lambda x: x.mean(-1), (32, 65536)),
    ],
    ids=["one_element", "rows_of_32"],
)
def test_the_last_step_of_a_fold_takes_whole_vectors(f, shape, tmp_path):
    """The accumulator folds vector on vector, so also what lies behind the
    results of each step, which nothing reads."""
    run = compile_model(f, (positive(*shape) / shape[0],), tmp_path, "BF16")
    folds = r"aten\.(?:amax|sum\.dim_IntList)\(.*tensor<(?:\d+x)*(\d+)xbf16>"
    *_, row = re.findall(folds, run.nest)
    assert int(row) % 64 == 0


def test_the_readers_of_two_parts_ride_in_the_matrix_op(tmp_path):
    """Each step's tile has features of one of the joined linears, so the pass
    of the array does what is done to that one alone. No sum lies in a tile,
    which INT8 could not read back."""
    model = Linears(
        lambda linears, x: (F.relu(linears[0](x)), linears[1](x).abs()),
        [(256, 256)] * 2,
    )
    run = compile_model(model, (bf16(128, 256),), tmp_path, "INT8")
    (kernel,) = run.kernels
    first, *halves = kernel["passes"]
    assert first["runs_when"] == "first step"
    assert [one["units"] for one in halves] == ["matrix+vector"] * 2
    assert [one["ops"][-1] for one in halves] == ["relu", "abs_1"]
    assert halves[0]["count"] + halves[1]["count"] == kernel["steps"]


def test_a_run_of_sums_is_no_rows_that_lie_apart(tmp_path):
    """The last step of a fold writes its sums end to end: two rows of 100 are
    one run of 200, not rows with padding behind each, as what reads the second
    half of each row wants them."""

    def f(x):
        sums = x.sum(-1)
        return sums[:, :50] * sums[:, 50:]

    compile_model(f, (positive(2, 100, 8192) / 64,), tmp_path, "INT8")


def test_a_fold_over_a_repeat_counts_its_copies(tmp_path):
    def f(x):
        return x.unsqueeze(2).expand(32, 16, 4, 256).mean(0)

    compile_model(f, (positive(32, 16, 256),), tmp_path)


def test_what_reads_a_finished_sum_has_all_steps_of_it(tmp_path):
    """The sum is there on the last step, and only the last block of ``y`` with
    it: no tile cuts the reduction."""

    def f(x, weight):
        y = torch.relu(x - 0.5)
        return y * (y @ weight)

    run = compile_model(
        f, (positive(64, 1024), positive(1024, 1)), tmp_path, priced=False
    )
    assert run.ops == [["sub", "relu", "matmul", "mul"]]


# What is optional


def test_a_cheap_value_is_computed_for_each_reader(tmp_path):
    """``a * b`` twice, at the head of each pass, and in no tile."""

    def f(a, b, c):
        shared = a * b
        return shared * c, shared.sum(-1)

    inputs = tuple(bf16(ROWS, WIDTH) for _ in range(3))
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: mul mul_1",
        "vector: mul sum_1",
    ]


def test_a_permute_on_chip_is_a_pass(tmp_path):
    """Both operands of the GEMM are ``y``, one of them transposed."""

    def f(x):
        y = x * 2
        return y @ y.t(), y * 3

    run = compile_model(f, (bf16(2 * ROWS, 2 * WIDTH),), tmp_path)
    assert run.ops == [["mul", "matmul", "mul_1"]]
    assert run.passes() == [
        "vector: mul",
        "vector: -",
        "matrix: matmul | first step",
        "matrix+vector: matmul | last step",
        "vector: mul_1",
    ]


# What the CPU waits for


def test_an_op_of_the_cpu_waits_for_what_it_reads_itself(tmp_path):
    """It computes ``exp`` of the one element while the vector unit still
    makes the product, for which only the ``sub`` waits. The price has to say
    so (``helpers.py`` compares it)."""

    def f(x):
        product = x @ x.transpose(-1, -2)
        return torch.exp(x[:, :, :1]) - product

    inputs = (positive(3, 1, 1024) / 1024,)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    (kernel,) = run.kernels
    units = [one["units"] for one in kernel["passes"]]
    assert units == ["vector", "host"]
