"""What Trainium's planner and the writer of its NKI do otherwise than
Voyager's (``backend/trainium/planner/README.md``, sections 1 to 5).

Each test compiles for a Trn2 core. Each kernel's loop nest has to give what its
ops give, and its NKI what the nest gives, in the CPU simulator of the Neuron
SDK. ``TRN_ENV`` names the script that sets up the SDK; without it a test ends
as skipped once all else is checked."""

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from fusion_record import refusals, stacked_kernels
from helpers import (
    BF16,
    STAGE,
    Function,
    Linears,
    Scheme,
    bf16,
    cloned,
    compile_program,
    heads,
    linear,
    lower,
)

from voyager_compiler.backend import trainium
from voyager_compiler.backend.trainium import TRN2
from voyager_compiler.shape_prop import constant_value

FP8 = Scheme(
    128, "fp8_e4m3_ieee,qs=per_tensor_symmetric", 1, ("fp8_e4m3_ieee",)
)
CHECK = Path(trainium.__file__).parent / "runtime/check.py"
# The check cannot import the compiler: its Python is another one.
RUN_CHECK = 'source "$1" && shift && exec python "$@"'
IN_SIMULATOR = ("--distinct",)
BY_NEURONX_CC = ("--neff", "--target", "trn2")


def compiled(model, inputs, folder, scheme=None, **options):
    """Compiles a module or function, and compares each kernel's loop nest with
    its ops. ``options`` are those of ``compile_program``."""
    if not isinstance(model, torch.nn.Module):
        model = Function(model)
    model = model.to(BF16).eval().requires_grad_(False)
    program = lower(model, inputs, scheme, TRN2)
    folders = {STAGE: folder}
    return compile_program(program, folders, check_kernels=True, **options)[
        STAGE
    ]


def check_nki(run, *ways):
    """Checks the NKI of each kernel: ``IN_SIMULATOR`` on the values that its
    loop nest had, ``BY_NEURONX_CC`` that it compiles."""
    script = os.environ.get("TRN_ENV")
    if script is None:
        pytest.skip("the loop nests are right; the NKI needs TRN_ENV")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["TMPDIR"] = str(run.folder)
    for how in ways or (IN_SIMULATOR,):
        argv = [
            "bash",
            "-c",
            RUN_CHECK,
            "bash",
            script,
            CHECK,
            run.folder,
            *how,
        ]
        ran = subprocess.run(argv, env=env, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stdout + ran.stderr[-2000:]


def scores_of(x):
    return x @ x.transpose(-1, -2)


# What rides a matmul


def test_ops_ride_a_matmul(tmp_path):
    """Llama's ``o_proj`` with the residual, and its gate, whose ``mul`` reads
    two parts of the stacked result. The norm needs whole rows."""

    def body(linears, x, y, residual):
        gate, up, down, out = linears
        total = out(y) + residual
        normed = F.rms_norm(total, total.shape[-1:])
        return down(F.silu(gate(x)) * up(x)), total, normed

    shapes = [(512, 1024), (512, 1024), (1024, 512), (512, 512)]
    inputs = tuple(bf16(1, 128, 512) for _ in range(3))
    run = compiled(Linears(body, shapes), inputs, tmp_path)
    assert run.passes("add") == [
        "matrix+vector: linears_3 add",
        "vector: rms_norm",
    ]
    assert run.passes("silu") == [
        "matrix+vector: linears_0_stacked silu",
        "vector: mul",
    ]
    check_nki(run)


def test_scale_and_mask_of_eager_scores_ride_their_matmul(tmp_path):
    """An eager attention with 197 tokens. The scores leave PSUM by ScalarE, as
    VectorE has the softmax, in a pass of its own along whole rows."""

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v = (linear(768, 768, True) for _ in range(3))
            self.out = linear(768, 768, True)

        def forward(self, x, mask):
            q, k, v = (heads(f(x), 12) for f in (self.q, self.k, self.v))
            scores = q @ k.transpose(-1, -2) * 0.125 + mask
            rows = (torch.softmax(scores, -1) @ v).transpose(1, 2)
            return self.out(rows.reshape(1, -1, 768))

    inputs = bf16(1, 197, 768), bf16(1, 1, 197, 197)
    run = compiled(Attention(), inputs, tmp_path)
    assert run.passes("softmax") == [
        "matrix+vector: matmul mul add",
        "vector: softmax",
    ]
    assert "trainium.engine=scalar" in run.nest
    check_nki(run)


def test_an_op_on_a_part_of_a_result_shares_its_kernel(tmp_path):
    """modernbert's one linear for queries, keys and values: the kernel stores
    the whole, and multiplies the queries and the keys by a table."""

    class SplitProjection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(1024, bias=False)
            self.project = linear(1024, 3072)
            self.register_buffer("table", torch.randn(1, 1, 1024, 64))

        def forward(self, x):
            parts = self.project(self.norm(x)).view(1, -1, 3, 16, 64)
            q, k, v = parts.permute(2, 0, 3, 1, 4)
            q, k = (torch.cat([y * self.table, y], -1) for y in (q, k))
            return q, k, v

    run = compiled(SplitProjection(), (bf16(1, 1024, 1024),), tmp_path)
    assert run.ops == [["norm_1", "project", "mul", "mul_1"]]
    check_nki(run)


def test_an_op_on_some_rows_of_a_gemm_ends_the_ride(tmp_path):
    """vit's classifier on its first token."""

    class FirstToken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = linear(768, 768, True)
            self.norm = torch.nn.LayerNorm(768)
            self.head = linear(768, 1000, True)

        def forward(self, x):
            token = torch.relu(self.linear(x)[:, 0]) + x[:, 0] * 2
            return self.head(self.norm(token))

    run = compiled(FirstToken(), (bf16(1, 197, 768),), tmp_path)
    assert run.passes("relu") == [
        "vector: mul | last step",
        "matrix: linear | first step",
        "matrix+vector: linear | last step",
        "vector: relu | last step",
        "vector: add | last step",
    ]
    check_nki(run)


def test_a_cast_of_a_stored_result_copies_its_tile(tmp_path):
    """The mask leaves as bools and as numbers. The numbers are a copy of the
    tile of the bools."""

    def f(x):
        is_large = x.transpose(-1, -2) @ x > 0.2
        return is_large, is_large.to(BF16).transpose(-1, -2)

    run = compiled(f, (bf16(128, 8),), tmp_path)
    assert run.ops == [["matmul", "gt", "to"]]
    check_nki(run)


def test_a_result_that_rides_goes_to_several_tiles(tmp_path):
    """Whole, in part and in another dtype: each tile gets a copy of the
    slice. The padded columns of the GEMM belong to none."""

    def f(x, weight):
        y = (x @ weight).tanh()
        is_large = y > 0.5
        return y[:, :40], y.sum(-1), is_large.to(BF16), y.float()

    model = Function(f, (64, 100))
    run = compiled(model, (bf16(200, 64),), tmp_path, FP8)
    assert len(run.ops) == 1
    check_nki(run, IN_SIMULATOR, BY_NEURONX_CC)


def test_own_tiles_are_as_wide_as_their_widest_op(tmp_path):
    """Two quantizes ride one GEMM: that of a single column first, then that
    of the padded row."""

    def f(x, shift, weight, other):
        y = x @ weight
        shifted = y + shift
        return shifted @ y.t(), shifted @ other

    model = Function(f, (197, 1), (1, 32))
    inputs = bf16(16, 197), bf16(1, 1)
    run = compiled(model, inputs, tmp_path, FP8, priced=False)
    check_nki(run)


def test_two_linears_on_one_input_are_one_matmul(tmp_path):
    def body(linears, x):
        a, b, c = linears
        return c(torch.relu(a(x)) + b(x))

    model = Linears(body, [(256, 256)] * 3, [True] * 3)
    run = compiled(model, (bf16(1, 128, 256),), tmp_path)
    (stack,) = stacked_kernels(run)
    assert len(run.kernels) == 2 and stack["ops"][-1] == "add"
    check_nki(run)


# How a tile lies on the 128 partitions


def test_a_matmul_makes_no_copied_tile(tmp_path):
    """TensorE writes each row once. The one row of the scores is read on 128
    partitions, so it is copied there first."""

    def f(x):
        column = x.transpose(-1, -2)
        return column - x @ column

    run = compiled(f, (bf16(1, 512),), tmp_path)
    assert refusals(run, "legal passes") and len(run.ops) == 2
    check_nki(run)


def test_a_group_norm_makes_no_copied_tile(tmp_path):
    def f(x, y):
        return y * F.group_norm(x, 2)

    inputs = bf16(1, 4, 8, 8), bf16(16, 4, 8, 8)
    run = compiled(f, inputs, tmp_path, priced=False)
    assert run.ops == [["group_norm", "mul"]]
    check_nki(run)


@pytest.mark.parametrize("channels, groups, side", [(256, 1, 16), (32, 8, 512)])
def test_a_group_norm_that_no_tile_holds(tmp_path, channels, groups, side):
    """A group has more channels than there are partitions, or a channel is
    longer than one holds. The mean and that of the squares are reductions;
    then each channel is scaled and shifted."""

    def f(x, weight, bias):
        return F.group_norm(x + 0.5, groups, weight, bias)

    model = Function(f, (channels,), (channels,))
    image = bf16(1, channels, side, side)
    check_nki(compiled(model, (image,), tmp_path))


def test_a_turned_tile_is_not_spread_over_more_rows(tmp_path):
    """Eager scores by a softmax that is turned: each of 8 rows would be read
    with 8 others, on other partitions than the one it is written on."""

    def f(x):
        return x @ torch.softmax(torch.sigmoid(x), -1).transpose(-1, -2)

    run = compiled(f, (bf16(1, 3, 8, 8),), tmp_path)
    assert run.ops[0] == ["sigmoid", "softmax"]
    check_nki(run)


def test_the_pairs_of_a_turned_result_lie_side_by_side(tmp_path):
    """The next linear reads a result with its features on the partitions. An op
    on each second one of them finds these in neighbouring rows, as the weight
    gives them in that order."""

    def body(linears, x):
        kept, pairs = linears[0](x).split([384, 128], -1)
        return linears[1](kept), pairs[..., 0::2] * pairs[..., 1::2]

    model = Linears(body, [(256, 512), (384, 256)])
    run = compiled(model, (bf16(1, 256, 256),), tmp_path)
    assert "transpose_output=True" in run.fused
    stepped = r"aten.slice.Tensor\(%\w+, \d+, \d+, \d+, \d+\)"
    assert not re.findall(stepped, run.fused)
    check_nki(run)


def test_a_copied_tile_has_its_rows_where_they_are_read(tmp_path):
    """A tile of 2 rows lies 64 times on the partitions, and one row of it is
    read on the first 64."""

    def f(x):
        y = torch.relu(x)
        twice = torch.stack([y, y], -1).flatten(-2)
        both = torch.relu(torch.stack([y, x], -1).flatten(-2))
        return twice @ both.transpose(-1, -2)

    check_nki(compiled(f, (bf16(3, 128, 1),), tmp_path))


def test_a_tile_of_one_row_is_cut_over_the_partitions(tmp_path):
    """Else none of 131,072 values fits."""

    def f(x):
        return F.rms_norm(x, (131072,))

    check_nki(compiled(f, (bf16(2, 131072),), tmp_path))


@pytest.mark.parametrize(
    "op, name",
    [(lambda y: y + y, "add"), (lambda y: y**2, "pow_1")],
    ids=["a_sum", "a_square"],
)
def test_an_instruction_reads_one_operand_from_psum(tmp_path, op, name):
    """What reads the sums of a matmul twice takes them from their tile. A
    square does too, as it is written as the product of a value with itself."""
    model = Linears(lambda linears, x: op(linears[0](x)), [(768, 128)])
    run = compiled(model, (bf16(8, 768),), tmp_path)
    assert run.ops == [["linears_0", name]]
    check_nki(run)


def test_a_view_keeps_each_element_on_its_partition(tmp_path):
    """Two rows seen as one are on two partitions: such a tile is refused."""

    def f(x, table):
        row = torch.stack([x, x], -1).flatten(-2)
        twice = row + row
        return twice, twice[:, :1] + table

    run = compiled(f, (bf16(2, 40), bf16(1, 2048)), tmp_path)
    assert run.ops == [["add", "add_1"]]
    check_nki(run)


def test_a_dim_that_an_expand_adds_lies_ahead(tmp_path):
    """The product is stored as the next GEMM reads it, features first. That
    order stays one of its own two dims, behind the new one."""

    def f(x, weight):
        return (x @ weight).expand(3, 64, 64) @ weight

    model = Function(f, (64, 64))
    check_nki(compiled(model, (bf16(64, 64),), tmp_path))


@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_a_sum_in_a_wider_dtype_is_a_kernel(reduce, tmp_path):
    """Its tile has the dtype that it is told, not that of what it reads."""

    def f(x):
        return getattr(x, reduce)(-1, dtype=torch.float32) * 2

    run = compiled(f, (bf16(64, 64),), tmp_path)
    (ops,) = run.ops
    assert len(ops) == 2
    check_nki(run)


def mean_of_all(x):
    return x.mean()


def mean_of_the_last_three_dims(x):
    return x.view(4, 16, 32, 64).mean((1, 2, 3))


@pytest.mark.parametrize("mean", [mean_of_all, mean_of_the_last_three_dims])
def test_a_reduction_of_few_rows_is_spread(tmp_path, mean):
    """Its folded dims are joined into one row, which would lie on one
    partition. Cut into chunks, all 128 have a part: it takes no longer than
    twice the mean of each of 128 rows."""

    def time_of(reduce, folder):
        run = compiled(reduce, (bf16(128, 1024),), tmp_path / folder)
        check_nki(run)
        return sum(kernel["pred_ms"] for kernel in run.kernels)

    of_rows = time_of(lambda x: x.mean(-1), "rows")
    assert time_of(mean, "few") < 2 * of_rows


def test_a_program_hands_back_the_inputs_that_it_writes(tmp_path):
    """It is traced, which follows no write in place, so it puts a new tensor
    for each into the inputs that it was given. A kernel between two writes
    reads what the first one left, in the simulator too."""

    def step(x, y):
        x[:, 4:20] = y[:, :16]
        tripled = x * 3
        x[:, 40:48] = y[:, :8]
        return tripled, x * 2

    inputs = bf16(1, 64, 64), bf16(1, 64, 64)
    written = cloned(inputs)
    step(*written)
    run = compiled(step, inputs, tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    values = torch.load(tmp_path / "tensors.pt")
    spec = importlib.util.spec_from_file_location("p", tmp_path / "program.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    results = {
        call["kernel"]: [values[name] for name in call["outputs"]]
        for call in manifest["steps"]
    }
    given = dict(zip(manifest["inputs"], cloned(inputs), strict=True))
    params = {name: values[name] for name in manifest["params"]}
    program.run(given, params, lambda name, *_: results[name])
    for got, want in zip(given.values(), written, strict=True):
        assert torch.equal(got, want)
    check_nki(run)


def test_a_view_can_have_more_dims_than_a_nest_has_loops(tmp_path):
    """Nine: a tile that cuts each of them is no candidate."""
    dims = (2, 2, 2, 2, 2, 4, 2, 16, 2)

    def f(x, weight):
        doubled = (x @ weight).reshape(dims) * 2
        return doubled.reshape(2, 64, 64) @ weight

    model = Function(f, (64, 64))
    check_nki(compiled(model, (bf16(2, 64, 64),), tmp_path))


def test_a_linear_reads_the_heads_that_a_view_joins_as_they_lie(tmp_path):
    """An attention stores them features first, and so the linear wants all of
    them together: they are stored in the order in which the view has them so,
    and nothing is swapped on chip."""

    def f(q, weight):
        heads = torch.softmax(q @ q.transpose(-1, -2), -1) @ q
        return heads.transpose(1, 2).reshape(-1, 128) @ weight

    model = Function(f, (128, 256))
    run = compiled(model, (bf16(2, 2, 197, 64),), tmp_path)
    *_, last = run.nest.split("voyager.kernel")
    assert "matmul_2" in last and "swapped" not in last
    check_nki(run)


def test_a_turned_tile_goes_to_rows_that_lie_apart(tmp_path):
    """A row stands for two dims. A tile has many elements of the outer one and
    one of the inner one, so its rows are every second of the result."""

    def f(x):
        square = x * x
        return square, square.permute(2, 1, 0).reshape(-1, 64)[0:64]

    run = compiled(f, (bf16(64, 2, 64),), tmp_path)
    assert run.ops == [["mul"]]
    check_nki(run)


def test_a_copy_does_not_spread_one_value_over_a_row(tmp_path):
    """The conv is a kernel ahead, so the mask is loaded, one value a row. It is
    one of signs, whose products no rounding brings to the other side."""

    def f(x, w):
        signs = F.conv2d(torch.sign(x), torch.sign(w), stride=2)
        mask = (signs > 0.5).to(BF16).reshape(1024, 1)
        columns = mask.repeat_interleave(4, 1)
        return (columns > 0.5).t().float() @ columns.float()

    model = Function(f, (32, 1, 1, 1))
    run = compiled(model, (bf16(1, 1, 64, 1),), tmp_path)
    assert run.ops == [
        ["conv2d", "gt"],
        ["_to_copy", "gt_1", "mul_tensor", "_to_copy_default"],
        ["_to_copy", "matmul"],
    ]
    check_nki(run)


def test_each_image_of_a_batch_reads_the_same_weights(tmp_path):
    """The channels of two images lie one below another in one tile, and the
    weights of a norm and of a depthwise conv lie there once for each image. One
    norm has a scale and no shift."""

    def f(x, scale, shift, taps, bias):
        normed = torch.relu(F.group_norm(x, 4, scale, shift))
        scaled = F.group_norm(x, 4, scale)
        return F.conv2d(normed, taps, bias, padding=1, groups=32), scaled

    model = Function(f, (32,), (32,), (32, 1, 3, 3), (32,))
    run = compiled(model, (bf16(2, 32, 32, 32),), tmp_path)
    norms = ["group_norm", "relu", "group_norm_1"]
    assert run.ops == [norms, ["weights_2_1"]]
    for nth in range(4):
        assert re.search(rf"%weights_{nth}_tile = .*copies=2", run.nest)
    check_nki(run)


def test_one_element_is_a_tile_where_no_number_fits(tmp_path):
    """TensorE adds no number to its sums, so the bias of the one channel has a
    tile."""

    def f(x, weight, bias, factor):
        return F.conv2d(x * factor, weight, bias)

    model = Function(f, (1, 64, 1, 1), (1,), (1,))
    check_nki(compiled(model, (bf16(1, 64, 32, 32),), tmp_path))


# Loads, stores and swaps


def test_several_matrices_are_swapped_in_whole_128s_only(tmp_path):
    """4 heads of 96, which the GEMM sees as 384 features."""

    def f(x, w):
        return x.transpose(0, 1).reshape(256, 384) @ w

    model = Function(f, (384, 64))
    check_nki(compiled(model, (bf16(4, 256, 96),), tmp_path))


def test_bools_are_swapped_as_numbers(tmp_path):
    """As 8 bits of a float a 1 would become a 0."""

    def f(x, y, w):
        is_larger = (x > y.t()).t()
        return is_larger, is_larger.to(BF16) @ w

    model = Function(f, (1024, 64))
    run = compiled(model, (bf16(1024, 1), bf16(4, 1)), tmp_path)
    assert run.ops == [["gt", "mul_tensor", "_to_copy_default", "matmul"]]
    check_nki(run)


def test_bools_are_added_up_as_numbers(tmp_path):
    def f(x):
        return (x > 0).to(BF16).mean(0)

    run = compiled(f, (bf16(256, 40),), tmp_path)
    assert run.ops == [["gt", "to", "mean_dim"]]
    check_nki(run)


def test_rows_that_lie_apart_are_stored_in_several_copies(tmp_path):
    """20 rows are 4 of the outer dim by 5 of the inner one, and the tile has
    more of both."""

    def f(x, y):
        return (x + y).reshape(-1, 8)[:20]

    check_nki(compiled(f, (bf16(197, 5, 8), bf16(1, 5, 1)), tmp_path))


def test_a_copy_counts_its_place_by_the_loops_of_its_dim(tmp_path):
    """The dense conv sums over the channels in the loop inside of the rows, and
    the other result has both as one dim: refused."""

    def f(x, dense, depthwise):
        image = F.conv2d(x, dense)
        rows = F.conv2d(x, depthwise, groups=2).reshape(128, 512) * 9
        return image, rows.int().to(BF16)

    model = Function(f, (16, 2, 1, 1), (2, 1, 1, 1))
    run = compiled(model, (bf16(1, 2, 64, 512),), tmp_path, priced=False)
    assert run.ops == [["conv2d", "weights_1_1", "mul"], ["to_1"]]
    check_nki(run)


def test_a_padded_piece_of_a_cat_has_a_tile_of_its_own(tmp_path):
    """What lies outside is set for a whole tile, and would wipe out the other
    piece."""

    def f(x):
        padded = F.pad(x, (0, 8))
        return torch.cat([padded, padded], 1).sum(1, keepdim=True)

    check_nki(compiled(f, (bf16(256, 40),), tmp_path))


@pytest.mark.parametrize(
    "tile, rows, is_joined",
    [((5, 512), (2, 1280), True), ((6, 32), (64, 3), False)],
)
def test_a_result_lies_in_a_cat_in_other_rows(tmp_path, tile, rows, is_joined):
    """With a copy for each part of a row, if a row of the cat is no shorter
    than that of the tile, or divides it. Else the host joins them."""

    def f(x):
        y = x + x
        return y.t(), torch.cat([y.view(rows), y.view(rows) * 2], 1)

    run = compiled(f, (bf16(*tile),), tmp_path)
    assert ("aten.cat.out" in run.nest) != is_joined
    check_nki(run, IN_SIMULATOR, BY_NEURONX_CC)


def test_a_pad_brings_no_row_to_another_partition(tmp_path):
    """Three rows ahead do, and no instruction starts on partition 3: neuronx-cc
    refuses it, the simulator does not."""

    def f(x):
        y = torch.exp(x)
        return y, F.pad(y, (0, 0, 0, 0, 3, 1)) * x

    run = compiled(f, (bf16(1, 3, 197),), tmp_path)
    refused = "legal passes", "a pad that brings rows to other partitions"
    assert refusals(run, *refused) and len(run.ops) == 2
    check_nki(run, IN_SIMULATOR, BY_NEURONX_CC)


@pytest.mark.parametrize(
    "rows, count, padding", [(3, 3, (3, 2)), (5, 1, (0, 3))]
)
def test_some_rows_of_a_repeated_tile_are_loaded(
    rows, count, padding, tmp_path
):
    """A sum over 8 rows, or over 4, of which most are padding: a GEMM reads
    them for each row of the result, on partitions of its own."""

    def f(x):
        padded = F.pad(x[:count], (0, 0, *padding))
        return x - padded.sum(0, keepdim=True)

    check_nki(compiled(f, (bf16(rows, 64),), tmp_path))


@pytest.mark.parametrize("has_linear", [False, True])
def test_a_number_can_be_spread_over_a_tile(has_linear, tmp_path):
    """A time step that is the same for each token. The linear reads its
    product turned: one frequency a row, times the number."""

    class Times(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("step", torch.full((1, 1), 0.5))
            self.linear = torch.nn.Linear(128, 128, bias=False)

        def forward(self, x, frequencies):
            steps = self.step.expand(1, 512).reshape(512, 1)
            angles = steps * frequencies
            return (self.linear(angles.cos()) if has_linear else angles) + x

    run = compiled(Times(), (bf16(512, 128), bf16(128)), tmp_path)
    (ops,) = run.ops
    assert "mul" in ops
    check_nki(run)


def test_a_number_beside_integers_is_an_integer(tmp_path):
    """neuronx-cc shifts and multiplies them by no other; the simulator does."""

    def f(positions):
        return (positions * 3 // 8).to(BF16)

    positions = torch.arange(64 * 96, dtype=torch.int32).view(64, 96)
    run = compiled(f, (positions,), tmp_path)
    assert run.ops == [["mul", "floor_divide", "to"]]
    check_nki(run, IN_SIMULATOR, BY_NEURONX_CC)


def test_the_host_computes_in_float64(tmp_path):
    """Rotary angles, as some models take them. NKI has no such dtype."""
    steps = torch.arange(32, dtype=torch.float64) / 32

    def f(x):
        angles = x[:, :1].double() * 10000**-steps
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        return x * cos + sin

    run = compiled(f, (bf16(32, 32),), tmp_path)
    (ops,) = run.ops
    assert "cos" not in ops and "add" in ops
    check_nki(run)


def test_one_value_a_row_is_read_in_float32(tmp_path):
    """neuronx-cc takes no other, the simulator does."""

    def f(x, w):
        y = x @ w
        return torch.cat([y, y]), y - scores_of(y)

    run = compiled(Function(f, (1, 64)), (bf16(1, 1, 1),), tmp_path)
    assert run.ops == [["matmul"], ["matmul_1", "sub"]]
    check_nki(run, IN_SIMULATOR, BY_NEURONX_CC)


def test_a_gather_is_a_kernel_of_its_own(tmp_path):
    """Along another dim than the first the CPU gathers."""

    class Embedded(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(1000, 256)
            self.linear = linear(256, 256, True)

        def forward(self, tokens, rows, columns):
            x = self.linear(self.table(tokens))
            return x[0][rows], x[:, columns]

    positions = torch.arange(128)[None], *torch.randint(128, (2, 40))
    run = compiled(Embedded(), positions, tmp_path)
    assert run.ops == [["embedding"], ["linear"], ["index"]]
    check_nki(run)


def test_a_gathers_table_can_be_a_part_of_a_tensor(tmp_path):
    """Its rows count from where the third table starts."""

    def f(x):
        return x[2][torch.arange(300) * 7 % 256]

    check_nki(compiled(f, (bf16(4, 256, 2048),), tmp_path))


def test_a_gather_reads_its_table_as_it_lies(tmp_path):
    """The table is every second element of a stack."""

    def f(x, y, places):
        table = F.scaled_dot_product_attention(x.sigmoid(), x.sigmoid(), y)
        stack = torch.stack([table, x], -1).flatten(-2)
        return stack, F.embedding(places, table[0])

    places = torch.arange(130) * 37 % 100
    inputs = bf16(1, 128, 128), bf16(1, 128, 128), places
    check_nki(compiled(f, inputs, tmp_path))


def test_a_part_of_each_picked_row(tmp_path):
    """The copy that picks rows brings them as the table has them, whatever
    shape the slice behind it sees."""

    def f(table, positions):
        return table[positions].view(20, 16, 32)[:, 4:]

    inputs = bf16(64, 512), torch.randint(0, 64, (20,))
    run = compiled(f, inputs, tmp_path)
    assert run.ops == [["index"]]
    check_nki(run)


def test_a_gather_of_a_prime_number_of_rows_takes_many_at_once(tmp_path):
    """3,463 rows of 21 MB are more than a tile, and no part of them divides
    their number: one a step would take 50 times as long as 3,584 rows."""

    def time_of(count):
        places = torch.randint(0, 100, (count,))
        run = compiled(
            lambda x, places: x[places],
            (bf16(100, 3072), places),
            tmp_path / str(count),
        )
        return sum(kernel["pred_ms"] for kernel in run.kernels)

    assert time_of(3463) < 1.5 * time_of(3584)


@pytest.mark.parametrize(
    "f, x, table",
    [
        (lambda x, table, i: x @ table[i], (1, 4, 512), (8, 512, 1024)),
        (lambda x, table, i: x + table[i], (1, 1 << 18), (4, 1 << 18)),
    ],
    ids=["a_matrix", "a_long_row"],
)
def test_what_no_partition_holds_is_gathered_in_parts(tmp_path, f, x, table):
    """Each partition gets some of the picked matrix's rows, or a part of the
    picked row."""
    inputs = bf16(*x), bf16(*table), torch.tensor([3])
    run = compiled(f, inputs, tmp_path)
    assert ["index_tensor"] in run.ops
    check_nki(run)


def test_many_numbers_are_picked_by_two_digits(tmp_path):
    """As a mixture sorts its rows and puts them back. One compare of each pick
    with each position makes 16 times the compares for 4 times as many."""

    def f(numbers):
        scores = numbers.view(-1, 8) @ numbers[:64].view(8, 8)
        experts, order = scores.topk(8).indices.view(-1).sort(stable=True)
        back = torch.empty_like(order)
        back[order] = torch.arange(len(order))
        return experts, numbers[order], numbers[order][back]

    few, many = (
        compiled(f, (bf16(count),), tmp_path / str(count))
        for count in (2048, 8192)
    )
    times = [sum(k["pred_ms"] for k in run.kernels) for run in (few, many)]
    assert times[1] < 4 * times[0]
    check_nki(few)


@pytest.mark.parametrize("scheme", [None, FP8])
def test_the_rows_of_an_expert_are_computed_in_blocks(tmp_path, scheme):
    """How many it gets is read at run time. A block has the dtypes of the
    whole, as the codes of its rows and of the matrix."""

    def f(x, ends, weight):
        return torch._grouped_mm(x, weight, offs=ends)

    ends = torch.tensor([170, 170, 298, 300], dtype=torch.int32)
    model, inputs = Function(f, (4, 64, 64)), (bf16(300, 64), ends)
    run = compiled(model, inputs, tmp_path, scheme)
    assert len(run.lines("trainium.block_gemm")) == 1
    assert ("fp8" in run.nest) == (scheme is FP8)
    check_nki(run)


def test_a_where_converts_the_side_that_it_takes(tmp_path):
    """Neither of its two instructions does: a predicated copy between two
    tiles, and a select beside a number. neuronx-cc refuses such a select, the
    simulator does not."""

    def f(wide, x):
        chosen = torch.where(wide > 0.1, wide, x)
        return chosen.to(BF16), wide.masked_fill(x > 0.1, 2.0).to(BF16)

    run = compiled(f, (torch.randn(64, 96), bf16(64, 96)), tmp_path)
    (ops,) = run.ops
    assert "where" in ops and "masked_fill" in ops
    check_nki(run, IN_SIMULATOR, BY_NEURONX_CC)


@pytest.mark.parametrize("is_number_first", [True, False])
def test_a_where_beside_a_number_writes_the_dtype_of_its_cast(
    is_number_first, tmp_path
):
    """Of one value a row it copies the number, or the side that it takes,
    from a tile: that has the dtype that the cast behind it writes."""

    def f(x, index):
        holds = x.sum(-1, keepdim=True) > 0
        sides = (0, index + 1) if is_number_first else (index + 1, 0)
        return torch.where(holds, *sides).float() * 2

    index = torch.randint(0, 50, (512, 1))
    run = compiled(f, (bf16(512, 64), index), tmp_path)
    (ops,) = run.ops
    assert "where" in ops
    check_nki(run)


def test_a_relayout_keeps_the_dtype_of_what_it_moves(tmp_path):
    """The ``permute`` reads the input as well, so what is turned for the linear
    are its codes in FP8, behind the quantize."""

    def body(linears, x):
        turned = x.permute(2, 0, 1)
        return linears[0](turned), turned.permute(2, 1, 0)

    model = Linears(body, [(2, 32)])
    run = compiled(model, (bf16(3, 2, 40),), tmp_path, FP8, priced=False)
    check_nki(run)


# Ops along a row


def test_a_softmax_runs_along_whole_rows(tmp_path):
    """Behind a conv each row of a partition is a whole map."""

    def f(x, w):
        return torch.softmax(F.conv2d(x, w), -1)

    model = Function(f, (32, 16, 1, 1))
    run = compiled(model, (bf16(1, 16, 32, 32),), tmp_path, priced=False)
    assert run.ops == [["conv2d", "softmax"]]
    check_nki(run)


@pytest.mark.parametrize("softmax", [torch.softmax, torch.log_softmax])
def test_a_softmax_over_a_length_without_divisors(tmp_path, softmax):
    """Whisper's vocabulary has 51,866 entries, twice a prime: no partition
    holds the row, and no chunks of it fit."""

    def f(x):
        return softmax(x, -1)

    check_nki(compiled(f, (bf16(4, 51866),), tmp_path))


def test_a_variance_is_never_below_0(tmp_path):
    """The square of a mean over 3 channels can round to more than the mean of
    their squares."""

    def f(x):
        equal = x[:, :1, :1, :1].expand(1, 96, 16, 16) * 0 + 56.75
        return F.group_norm(equal, 32) + x

    check_nki(compiled(f, (bf16(1, 96, 16, 16),), tmp_path))


def test_a_norm_takes_all_of_its_dims_as_a_row(tmp_path):
    """Along the last dim alone its values are wrong, without an error. It has
    the dtype of its input, also beside a float32 weight."""
    weight = torch.randn(16, 16)

    def f(x):
        return F.layer_norm(x, (16, 16), weight) * 2

    run = compiled(f, (bf16(2, 8, 16, 16),), tmp_path)
    assert run.ops == [["lifted_tensor_0_1", "mul"]]
    check_nki(run)


def test_a_topk_of_fewer_than_eight_writes_no_more(tmp_path):
    """``max8`` finds eight."""

    def f(x):
        found = torch.topk(x, 4)
        positions = found.indices.reshape(4).float()
        return positions, torch.softmax(found.values, 1)

    run = compiled(f, (bf16(1, 8),), tmp_path)
    assert run.ops == [["topk", "to", "softmax"]]
    check_nki(run)


def test_equal_scores_are_ranked_by_their_position(tmp_path):
    """PyTorch leaves open which comes first. What a kernel computes of the
    ranks is compared as well."""

    def f(x, levels):
        ranks = x.topk(8).indices
        return ranks, (ranks.float() == levels).float()

    x = torch.tensor([[4, 4, 3, 0, 3, 4, 2, 3]], dtype=torch.bfloat16)
    levels = torch.arange(8.0).view(8, 1)
    check_nki(compiled(f, (x, levels), tmp_path))


# Attention


def test_a_row_with_no_open_key_stays_finite(tmp_path):
    """The mask is added ahead of the scale: the lowest number of bf16 would
    become minus infinity, and the row NaN."""
    mask = torch.zeros(1, 1, 256, 256, dtype=BF16)
    mask[..., 200:, :] = torch.finfo(BF16).min

    def f(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    inputs = tuple(bf16(1, 1, 256, 128) for _ in range(3))
    check_nki(compiled(f, inputs, tmp_path))


def test_values_can_have_other_features_than_keys(tmp_path):
    """The kernel of an attention has one size of head, so the ops run apart."""
    operands = bf16(2, 4, 128, 64), bf16(2, 4, 128, 64), bf16(2, 4, 128, 32)
    run = compiled(F.scaled_dot_product_attention, operands, tmp_path)
    assert "softmax" in str(run.ops) and "attention" not in str(run.ops)
    check_nki(run)


def test_an_attention_of_one_query_can_have_a_mask_for_each_window(tmp_path):
    """The kernel with all ops of an attention has one mask for its tile, so
    this one is taken apart."""

    def f(q, k, v, mask):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    windows = [bf16(8, 4, size, 32) for size in (1, 256, 256)]
    run = compiled(f, (*windows, bf16(8, 1, 1, 256)), tmp_path)
    scores, softmax, values = run.ops
    assert "matmul_default" in scores and "softmax_int" in softmax
    check_nki(run)


# Tiles and room


def test_a_kernel_without_room_for_two_slots_has_one_each(tmp_path):
    def f(x, w, b):
        return F.layer_norm(x, (16384,), w, b)

    model = Function(f, (16384,), (16384,))
    check_nki(compiled(model, (bf16(512, 16384),), tmp_path))


def test_a_slice_of_a_cut_dim_lies_in_one_tile(tmp_path):
    """128 columns that lie in two."""

    def f(x, w):
        y = x * 0.5
        return torch.cat([x, y], 0) @ w, y[:, 422:550]

    model = Function(f, (768, 32))
    run = compiled(model, (bf16(3, 768),), tmp_path, FP8, priced=False)
    assert run.ops == [
        [
            "quantize_default_2",
            "mul",
            "quantize_default_1",
            "matmul",
            "dequantize_default",
        ]
    ]
    check_nki(run)


@pytest.mark.parametrize("counts_rows", ["tokens", "features"])
def test_narrow_slices_share_a_bank(tmp_path, counts_rows):
    """The sums of a cut reduction stay in PSUM. A tile of 1,408 rows is 11
    slices of 128, more than there are banks, but two of 256 columns fit into
    one. Else the tile is refused, and smaller ones take longer."""
    reduction = 2048

    def f(x, weight):
        y = x @ weight
        if counts_rows == "tokens":
            return y + x[..., :256]
        return y.transpose(-1, -2)

    tokens, features = (1408, 256) if counts_rows == "tokens" else (256, 1408)
    model = Function(f, (reduction, features))
    run = compiled(model, (bf16(1, tokens, reduction),), tmp_path)
    (kernel,) = run.kernels
    batch, rows, columns, rounds = kernel["grid"]
    assert (rows, columns) == (1, 1) and rounds > 1
    check_nki(run, IN_SIMULATOR, BY_NEURONX_CC)


def test_an_op_that_fits_no_tile_runs_on_the_cpu(tmp_path, caplog):
    """A norm over a million values needs them all on one partition."""

    def f(x):
        return F.layer_norm(x, (256, 64, 64)) * 2

    inputs = (bf16(1, 256, 64, 64),)
    run = compiled(f, inputs, tmp_path, on_cpu=["layer_norm"])
    assert run.ops == [["mul"]]
    assert "layer_norm: no kernel has a plan, so the CPU runs it" in caplog.text
    check_nki(run)


def test_the_chunks_get_the_codes_of_their_own_quantizes(tmp_path):
    """The writer quantizes by one number with a product by its reciprocal in
    float32. The one quantize of four chunks multiplies each row by that
    number of its chunk's own scale, rounds to the value's dtype and quantizes
    by 1."""
    quantize = torch.ops.quantized_ops.quantize.default

    def lowered(read_whole):
        def body(linears, x):
            y = linears[0](x).reshape(1, 4, 64, 128)
            parts = [linears[1 + i](y[:, i]) for i in range(4)]
            joined = torch.stack(parts, 1)
            return (joined, y * 2.0) if read_whole else joined

        # The same weights and input for both.
        torch.manual_seed(0)
        model = Linears(body, [(128, 128)] + [(128, 64)] * 4)
        model = model.to(BF16).eval().requires_grad_(False)
        ranges = torch.tensor([1, 3, 5, 7]).repeat_interleave(64)
        x = bf16(1, 256, 128) * ranges[None, :, None].to(BF16)
        return lower(model, (x,), FP8, TRN2)

    # Read whole too, each chunk keeps its quantize, with its scale: those
    # behind the quantize of the first linear's input.
    apart = lowered(True).graphs[STAGE]
    quantizes = apart.graph.find_nodes(op="call_function", target=quantize)
    scales = [constant_value(apart, node.args[1]) for node in quantizes[1:]]
    assert len(scales) == 4

    program = lowered(False)
    joined = program.graphs[STAGE]
    products = joined.graph.find_nodes(
        op="call_function", target=torch.ops.aten.mul.Tensor
    )
    (product,) = [
        node for node in products if "reciprocal" in str(node.args[1])
    ]
    reciprocals = constant_value(joined, product.args[1])
    assert reciprocals.dtype == torch.float32
    wanted = torch.stack(scales).double().reciprocal().float()
    kept = reciprocals.flatten().unique_consecutive()
    assert torch.equal(kept, wanted.unique_consecutive())
    (cast,) = product.users
    assert cast.value.dtype == BF16
    # The one quantize of the chunks reads it, through a permute.
    quantizes = joined.graph.find_nodes(op="call_function", target=quantize)
    by_one = [
        node
        for node in quantizes
        if constant_value(joined, node.args[1]).item() == 1
    ]
    assert len(by_one) == 1
    run = compile_program(program, {STAGE: tmp_path}, check_kernels=True)
    check_nki(run[STAGE])
