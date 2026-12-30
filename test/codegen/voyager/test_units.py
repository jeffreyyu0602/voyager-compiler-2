"""What the matrix unit and the stages of the vector unit can do
(``backend/voyager/planner/README.md``, sections 1 and 2)."""

import json
import re

import pytest
import torch
import torch.nn.functional as F
from fusion_record import (
    TAIL,
    assert_pattern,
    host_copies,
    kernel_of,
    ops_of_kind,
)
from helpers import (
    BF16,
    SMALL_SCRATCHPAD_BYTES,
    Layer,
    Linears,
    accelerator,
    bf16,
    compile_model,
    compile_program,
    conv,
    heads,
    linear,
    lower_training_step,
    positive,
)

from voyager_compiler.program import GRADIENT

ROWS, WIDTH = 64, 256
# A reduction that the small scratchpad cuts into rounds.
CUT_REDUCTION = 2048


def cramped(scheme):
    """The scheme's build with a scratchpad on which its GEMMs are cut."""
    return accelerator(scheme, scratchpad_size=SMALL_SCRATCHPAD_BYTES)


# A cut reduction


def test_a_bias_is_added_on_the_first_round(tmp_path):
    inputs = (bf16(ROWS, CUT_REDUCTION),)
    model = linear(CUT_REDUCTION, 64, bias=True)
    run = compile_model(
        model, inputs, tmp_path, "BF16", cramped("BF16"), priced=False
    )
    assert_pattern(run)
    assert run.passes() == [
        "matrix: linear | first step",
        "matrix+vector: linear | every step but the first",
    ]


def test_integer_sums_are_decoded_in_each_round(tmp_path):
    """They do not leave the pass, so the vector unit adds up numbers of
    bf16."""
    model = Layer(linear(CUT_REDUCTION, 16), lambda layer, x, r: layer(x) + r)
    inputs = bf16(ROWS, CUT_REDUCTION), bf16(ROWS, 16)
    run = compile_model(
        model, inputs, tmp_path, "INT8", cramped("INT8"), priced=False
    )
    assert_pattern(run)
    assert run.passes() == [
        "vector: quantize_default",
        "matrix+vector: layer dequantize_default | first step",
        "matrix+vector: layer dequantize_default "
        "| every step but the first and last",
        "matrix+vector: layer dequantize_default add | last step",
    ]


def test_the_sparse_part_is_added_in_each_round(tmp_path):
    """At stage 0, and the sum so far at stage 2: the residual has a pass of its
    own behind the last round."""
    model = Layer(linear(CUT_REDUCTION, 64), lambda layer, x, r: layer(x) + r)
    inputs = bf16(ROWS, CUT_REDUCTION), bf16(ROWS, 64)
    config = cramped("OUTLIERS")
    run = compile_model(
        model, inputs, tmp_path, "OUTLIERS", config, priced=False
    )
    assert_pattern(run, merged=None)
    assert run.passes("add") == [
        "matrix+spmm+vector: layer | first step",
        "matrix+spmm+vector: layer | every step but the first",
        "vector: add | last step",
    ]


# The rows and keys of an attention, and which keys each row sees; without a
# mask those up to its own.
SEEN_KEYS = {
    "causal": (1024, 1024, None),
    "a causal window": (
        1024,
        1024,
        lambda row, key: (key <= row) & (key > row - 128),
    ),
    "a token of a half filled cache": (1, 4096, lambda row, key: key < 2048),
}


@pytest.mark.parametrize("name", SEEN_KEYS)
def test_a_row_keeps_its_maximum_through_a_hidden_block(tmp_path, name):
    """A row meets several blocks of keys, and some hide all their keys from it:
    behind those that it sees, and under a window ahead of them too. Its scores
    reach some hundreds, whose exponentials leave bf16 unless its largest is
    subtracted first."""
    rows, keys, is_seen = SEEN_KEYS[name]
    mask = None
    if is_seen is not None:
        seen = is_seen(torch.arange(rows)[:, None], torch.arange(keys))
        mask = torch.where(seen, 0.0, -torch.inf).to(BF16).expand(rows, keys)

    def attend(query, key, value):
        return F.scaled_dot_product_attention(
            query * 60, key, value, mask, is_causal=mask is None
        )

    inputs = tuple(bf16(1, 2, size, 64) for size in (rows, keys, keys))
    config = accelerator("BF16", scratchpad_size=1 << 18)
    run = compile_model(
        attend, inputs, tmp_path, "BF16", config, check_kernels=True
    )
    assert run.kernels[-1]["grid"][-1] > 1


# The blocks of the array


def loops_of_the_array(run):
    """Of each kernel with a matrix op, by loop of the array (columns, rows,
    features, reduction) its steps inside a block, inside a tile, and of the
    tiles."""
    (program,) = json.loads((run.folder / "decisions.json").read_text())[
        "programs"
    ]
    tilings = [kernel["tiling"] for kernel in program["kernels"]]
    return [
        tiling["loop_blockings"][2:6]
        for tiling in tilings
        if tiling["kind"] == "matrix"
    ]


@pytest.mark.parametrize(
    "scheme, fetched, distance",
    [("MXNF4", None, 32), ("FP8", ("bfloat16", "fp8_e4m3"), 16)],
    ids=["block_scales", "no_scales"],
)
def test_a_row_is_not_summed_again_before_its_sum_is_written(
    tmp_path, scheme, fetched, distance
):
    """The array gets so many outputs between two sums into one row, fewer on
    a build whose vector unit fetches no block scales. Smaller blocks are
    faster."""
    model = Layer(linear(128, 1024), lambda layer, x: F.silu(layer(x)))
    config = accelerator(scheme, vector_input_dtypes=fetched)
    run = compile_model(model, (bf16(4, 128),), tmp_path, scheme, config)
    ((columns, rows, features, reduction),) = loops_of_the_array(run)
    assert reduction[2] > 1
    assert columns[1] * rows[1] * features[1] >= distance


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8", "OUTLIERS"])
def test_a_gemm_of_few_rows_gets_rows_of_zeros(tmp_path, scheme):
    """Else it has too few outputs for that. Two linears share an input of 2
    rows, which MXINT8 quantizes once, and the model slices features of one
    result and rows of the other."""

    class TwoLinears(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wide, self.narrow = linear(256, 128), linear(256, 60)

        def forward(self, x):
            wide = self.wide(x)
            return F.silu(wide), wide[:, :32], F.silu(self.narrow(x)[1:])

    run = compile_model(TwoLinears(), (bf16(2, 256),), tmp_path, scheme)
    for columns, rows, features, reduction in loops_of_the_array(run):
        assert reduction[2] > 1
        assert columns[1] * rows[1] * features[1] >= 32


def test_an_image_without_a_block_gets_a_row(tmp_path):
    """Of 31 x 31 pixels a block would have 31, too few between two sums, or
    all, too many for the input buffer."""
    images = bf16(1, 64, 31, 31)
    run = compile_model(conv(64, 64, 3), (images,), tmp_path, "BF16")
    ((columns, rows, _, _),) = loops_of_the_array(run)
    assert columns[1] * rows[1] >= 32


def test_a_strided_conv_fits_the_pixels_that_the_array_keeps(tmp_path):
    """The input buffer keeps the stride for each output, and what the window
    reaches past it. For 16 x 4 outputs of windows of 4, 4 apart, those are
    67 x 19 pixels, too many, not the 64 x 16 that the windows read."""
    images = bf16(1, 64, 64, 64)
    model = torch.nn.Conv2d(64, 64, 4, 4)
    run = compile_model(model, (images,), tmp_path, "BF16")
    ((columns, rows, _, _),) = loops_of_the_array(run)
    kept = (columns[1] * 4 + 3) * (rows[1] * 4 + 3)
    assert kept <= accelerator("BF16").input_buffer_size


# A window of three pixels along one dim: its size, stride and padding, the
# image, and the op of the array.
FLAT_WINDOWS = {
    "along the rows": (((1, 3), 2, (0, 1)), (32, 32), "conv2d"),
    "along the columns": (((3, 1), 2, (1, 0)), (32, 32), "conv2d"),
    "over one short row": (((1, 3), (1, 2), (0, 1)), (1, 32), "conv2d"),
    "with two strides": (((1, 3), (1, 2), (0, 1)), (32, 32), "matmul"),
}


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
@pytest.mark.parametrize("case", list(FLAT_WINDOWS))
def test_a_flat_window_steps_with_the_stride_of_the_array(
    tmp_path, case, scheme
):
    """The array has one stride for the rows and the columns. Along a single row
    any will do, also once that has a row of zeros behind it."""
    (size, stride, padding), image, op = FLAT_WINDOWS[case]
    model = torch.nn.Conv2d(64, 64, size, stride, padding)
    run = compile_model(model, (bf16(1, 64, *image),), tmp_path, scheme)
    twin = "_mx" if scheme == "MXINT8" else ""
    assert run.lines(f"voyager.{op}{twin}")


def test_a_conv_behind_a_padded_one_reads_zeros(tmp_path):
    """An image of one row gets a second one, which is cut off again behind the
    first conv: it is no zero there, as the window still reaches the image. And
    the second conv pads its own row, not that one."""
    first, second = conv(6, 64, 3), conv(64, 32, 3)
    first.bias = second.bias = None
    model = torch.nn.Sequential(first, second)
    run = compile_model(model, (bf16(1, 6, 1, 16),), tmp_path, "BF16")
    blocks = loops_of_the_array(run)
    assert len(blocks) == 2
    for columns, rows, _, _ in blocks:
        assert columns[1] * rows[1] >= 32


def test_rows_of_zeros_hold_the_bias_of_their_gemm(tmp_path):
    """So a pad of the model, of 14 rows behind the 2 of the GEMM, does not take
    them for its own zeros."""
    model = Layer(
        linear(256, 128, bias=True),
        lambda layer, x: F.pad(layer(x), (0, 0, 0, 14)).sum(0),
    )
    compile_model(model, (bf16(2, 256),), tmp_path, "BF16")


@pytest.mark.parametrize(
    "scheme, array, head",
    [("BF16", 64, 128), ("MXINT8", 16, 128), ("BF16", 64, 48)],
)
def test_an_attention_of_few_queries_gets_rows_of_zeros(
    tmp_path, scheme, array, head
):
    """The context sums over the keys, for a head of 128 features or of less
    than the array has. The array holds the keys as it does for many
    queries."""
    attend = F.scaled_dot_product_attention
    query, keys = bf16(1, 4, 2, head), bf16(1, 4, 2304, head)
    mask = bf16(1, 1, 2, 2304)
    run = compile_model(attend, (query, keys, keys, mask), tmp_path, scheme)
    (tiles,) = [k["tile_sizes"] for k in run.kernels if "q" in k["tile_sizes"]]
    keys, features = tiles["v"]
    assert keys > features
    assert tiles["q"][0] * features // array >= 32


def test_an_attention_of_one_query_gets_no_rows(tmp_path):
    """The array does not compute a GEMM of one row in BF16."""
    operands = bf16(1, 4, 1, 128), bf16(1, 4, 2304, 128), bf16(1, 4, 2304, 128)
    attend = F.scaled_dot_product_attention
    (kernel,) = compile_model(attend, operands, tmp_path, "BF16").kernels
    assert kernel["tile_sizes"]["q"][0] == 1


def test_a_causal_attention_of_few_tokens_is_computed_row_by_row(tmp_path):
    """Rows of zeros would be more than it has keys. The unit that takes a
    single row reads the block scales of that row."""

    def attend(query, key, value):
        return F.scaled_dot_product_attention(query, key, value, is_causal=True)

    operands = tuple(bf16(1, 1, 16, 128) for _ in range(3))
    run = compile_model(attend, operands, tmp_path, "MXINT8")
    (tiles,) = [k["tile_sizes"] for k in run.kernels if "q" in k["tile_sizes"]]
    assert tiles["q"] == [16, 128]


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
@pytest.mark.parametrize("features", [32, 128])
def test_an_attentions_values_have_features_of_their_own(
    tmp_path, features, scheme
):
    """Fewer than the keys, or more: the context and the output have as
    many."""
    attend = F.scaled_dot_product_attention
    query = keys = bf16(2, 4, 128, 64)
    operands = query, keys, bf16(2, 4, 128, features)
    compile_model(attend, operands, tmp_path, scheme)


def test_a_gemm_reads_a_sparse_input_without_outliers(tmp_path):
    """Calibration sees none behind the first linear, so their share says
    nothing of the size of a block."""

    def body(linears, x):
        return linears[1](F.silu(linears[0](x) / 64))

    model = Linears(body, [(256, 256)] * 2)
    compile_model(model, (bf16(32, 256),), tmp_path, "OUTLIERS")


def test_a_batch_with_outliers_is_one_matrix(tmp_path):
    """The table of the outliers counts the rows of each matrix, so the rows of
    a batch are joined ahead of the quantize that makes it."""
    model = Layer(linear(256, 128), lambda layer, x: layer(x))
    run = compile_model(model, (bf16(2, 40, 256),), tmp_path, "OUTLIERS")
    assert kernel_of(run, "layer")["tile_sizes"]["out"] == [80, 128]


def test_a_sparse_input_has_room_for_an_outlier(tmp_path):
    """A hundredth of its 64 elements would be none. And a table with one entry
    is still a table, not a number."""
    x = bf16(2, 32).clamp(-1, 1)
    model = Layer(linear(32, 512), lambda layer, x: layer(x))
    run = compile_model(model, (x,), tmp_path, "OUTLIERS")
    assert ops_of_kind(run, "quantize_mx_outlier")


@pytest.mark.parametrize(
    "f, shapes, filtered",
    [
        (lambda x, y: x @ y, [(64, 128), (128, 64)], 1),
        (lambda x, y: x @ y, [(1, 128), (128, 64)], 0),
        (lambda x, y: x @ y, [(4, 64, 128), (4, 128, 64)], 0),
        (F.scaled_dot_product_attention, [(1, 4, 64, 64)] * 3, 0),
    ],
    ids=["one_operand", "one_row", "a_batch_on_both_sides", "an_attention"],
)
def test_outliers_are_filtered_where_a_sparse_unit_reads_them(
    f, shapes, filtered, tmp_path
):
    """It multiplies one sparse matrix with a dense one, and a single row goes
    to a unit that reads none. What such ops read is quantized with its
    outliers."""
    inputs = tuple(bf16(*shape) for shape in shapes)
    run = compile_model(f, inputs, tmp_path, "OUTLIERS")
    assert len(ops_of_kind(run, "quantize_mx_outlier")) == filtered


def test_an_attention_computes_whole_vectors(tmp_path):
    """Its passes on one value a query, for 5 queries, and on heads of 48. It is
    not quantized, so the vector unit of a build for FP8 takes it."""
    attend = F.scaled_dot_product_attention
    operands = bf16(1, 2, 5, 48), bf16(1, 2, 512, 48), bf16(1, 2, 512, 48)
    config = accelerator("FP8")
    run = compile_model(attend, operands, tmp_path, None, config)
    (kernel,) = run.kernels
    tiles = kernel["tile_sizes"]
    assert (tiles["l"], tiles["out"]) == ([64, 1], [5, 64])
    # Two columns: the maximum so far, and a block's beside it.
    assert tiles["m"] == [2 * 64, 1]


# The stages of the vector unit


def test_subtracting_a_dequantized_side_operand_is_one_stage(tmp_path):
    """``y - scale * r`` multiplies and adds."""

    def body(layer, x, codes, scale):
        return layer(x) - torch.ops.quantized_ops.dequantize(codes, scale)

    model = Layer(linear(WIDTH, 128), body)
    inputs = bf16(ROWS, WIDTH), bf16(ROWS, 128), positive(1)
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: quantize_mx_default",
        "matrix+vector: layer dequantize sub",
    ]


def test_a_square_root_is_stage_1(tmp_path):
    """Of each element, so a step of Adam is one kernel. The add shares its
    pass."""

    def step(mean, square):
        return mean / (square.sqrt() + 1e-3)

    inputs = bf16(ROWS, WIDTH), positive(ROWS, WIDTH)
    run = compile_model(step, inputs, tmp_path, "BF16")
    assert run.passes() == ["vector: sqrt add", "vector: div"]


@pytest.mark.parametrize(
    "f, ops",
    [
        (lambda x, y: 3 - x, ["neg", "add"]),
        (lambda x, y: torch.add(x, y, alpha=3), ["mul", "add"]),
        (lambda x, y: torch.sub(x, y, alpha=3), ["mul", "add"]),
        (lambda x, y: x**0.5, ["sqrt"]),
        (lambda x, y: x**-1, ["reciprocal"]),
    ],
    ids=["number_minus", "scaled_add", "scaled_sub", "root", "reciprocal"],
)
def test_an_op_is_written_as_those_that_a_stage_has(f, ops, tmp_path):
    """The toolchain translates each op by its name, and reads no ``alpha``."""
    inputs = positive(ROWS, WIDTH), positive(ROWS, WIDTH)
    run = compile_model(f, inputs, tmp_path, "BF16")
    assert len(run.kernels) == 1
    model = (tmp_path / "model.txt").read_text()
    assert re.findall(r'target: "aten::([a-z_]+)"', model)[-len(ops) :] == ops


def test_a_log_softmax_leaves_the_cpu_one_logarithm_a_row(tmp_path):
    """No unit has a logarithm. What it is taken of is a sum on chip."""

    def f(x):
        return F.log_softmax(x, -1) * 2

    run = compile_model(f, (bf16(ROWS, WIDTH),), tmp_path, "BF16")
    assert run.ops == [
        ["amax_default", "sub_tensor", "exp_default", "sum_dim_int_list"],
        ["sub_tensor", "sub_tensor_1", "mul"],
    ]
    model = (tmp_path / "model.txt").read_text()
    assert "aten::log" in model and "log_softmax" not in model


def test_an_activation_takes_stages_0_to_2(tmp_path):
    """An add ahead of it has a pass of its own, where ``relu`` would follow in
    the same."""

    def f(x, y):
        return torch.tanh(x + y)

    inputs = bf16(ROWS, WIDTH), bf16(ROWS, WIDTH)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == ["vector: add", "vector: tanh"]


def test_three_fetches_and_a_scale_fit_one_pass(tmp_path):
    """A dot product, a bias and a number, and the heads of one row, which lie
    as the row does."""
    model = Layer(
        linear(WIDTH, 128), lambda layer, x, b: heads((layer(x) + b) * 0.5, 4)
    )
    inputs = bf16(1, 1, WIDTH), bf16(1, 1, 128)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: mul_tensor sum_dim_int_list add mul",
    ]


def test_a_relu_behind_a_norm_is_a_pass_of_its_own(tmp_path):
    """sdxl moves the channels last behind its norm: fetch 0 swaps 128 rows of
    64."""

    def f(x):
        return F.relu(F.layer_norm(x, (64,)).permute(0, 2, 3, 1))

    inputs = (bf16(1, 128, 1, 64),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: layer_norm",
        "vector: relu",
    ]


# What a fetch reads


def test_a_fetch_reads_the_dtypes_of_the_build(tmp_path):
    """Without int8 among them (``--vector_input_dtype``) the CPU decodes the
    codes."""

    def f(codes, scale):
        return F.relu(torch.ops.quantized_ops.dequantize(codes, scale))

    codes = torch.randint(-8, 8, (ROWS, WIDTH), dtype=torch.int8)
    with_int8, without = (
        compile_model(
            f,
            (codes, positive(1)),
            tmp_path / dtypes[-1],
            "MXINT8",
            accelerator("MXINT8", vector_input_dtypes=dtypes),
            priced=False,
            on_cpu=[] if "int8" in dtypes else ["dequantize"],
        )
        for dtypes in (("bfloat16", "int8"), ("bfloat16",))
    )
    assert with_int8.ops == [["dequantize", "relu"]]
    assert without.ops == [["relu"]]


def test_rows_too_far_apart_for_a_stride_are_padded(tmp_path):
    """``relu`` reads one vector of each row. A stride counts 255 elements at
    most, so rows of 264 have to end on a vector of 16."""

    def f(x):
        y = torch.abs(x)
        return y, torch.relu(y[:, :16])

    run = compile_model(f, (positive(64, 264),), tmp_path)
    assert len(run.kernels) == 1
    assert "[64, 272], bf16, scratchpad" in run.nest


def test_one_value_is_spread_over_whole_vectors(tmp_path):
    """Each row of a gate has a value of its own, so the rows are padded."""

    def gate(x, factors):
        return x * factors

    inputs = positive(1024, 96), positive(1024, 1)
    run = compile_model(gate, inputs, tmp_path, "BF16")
    (line,) = run.lines("aten.mul.Tensor", run.nest)
    assert "x128xbf16" in line


def test_a_group_norm_has_a_value_for_each_channel(tmp_path):
    """One for each of its 32 groups would be a row of 10 channels between
    convs, whose maps lie channels last, and so could not join the second
    conv."""

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.widen, self.narrow = conv(64, 320, 1), conv(320, 64, 1)
            self.norm = torch.nn.GroupNorm(32, 320)

        def forward(self, x):
            return self.narrow(F.silu(self.norm(self.widen(x))))

    run = compile_model(Block(), (bf16(2, 64, 64, 64),), tmp_path, "BF16")
    normalize = ["sub_tensor", "mul_tensor_1", "mul_tensor_2", "add_tensor_1"]
    assert run.ops[-1] == [*normalize, "silu", "narrow_1"]


def test_a_conv_is_stored_in_one_layout_for_its_group_norm(tmp_path):
    """Mean, variance and map each read all of it, too large to merge: a
    permute that one of them could not load would store it twice."""
    groups, channels, side = 8, 256, 288
    norm = torch.nn.GroupNorm(groups, channels)
    block = torch.nn.Sequential(conv(64, channels, 1), norm, torch.nn.ReLU())
    run = compile_model(block, (bf16(1, 64, side, side),), tmp_path, "BF16")
    assert len(run.kernels) == 4
    stored = channels * side**2 * 2 / 1e6
    assert run.kernels[0]["dram_mb"] < 1.5 * stored


@pytest.mark.parametrize(
    "f, shapes",
    [
        (
            lambda x, weight: x.repeat_interleave(3, 0)[:, 15:16] @ weight,
            [(1, 16), (1, 32)],
        ),
        (
            lambda x: F.avg_pool2d(x.repeat_interleave(2, 2), 2),
            [(1, 32, 6, 64)],
        ),
    ],
    ids=["batch_of_a_gemm", "rows_of_an_image"],
)
def test_a_load_repeats_what_no_fetch_does(f, shapes, tmp_path):
    """The array reads each row of its input once, and a pool its windows as
    the image lies in the tile."""
    inputs = tuple(positive(*shape) for shape in shapes)
    run = compile_model(f, inputs, tmp_path)
    assert not host_copies(run)


# Convs, pools, attentions


def test_a_load_takes_a_pad_with_the_convs_fill(tmp_path):
    model = Layer(
        conv(64, 64, 3), lambda layer, x: layer(F.pad(x, (1, 1, 1, 1)))
    )
    inputs = (bf16(1, 64, 16, 16),)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, no_host_copy=True)


def test_a_patch_conv_is_a_gemm(tmp_path):
    """vit's, under ``--conv2d_im2col``. The reshape rides it. Its 16 rows are
    padded to 32, so the positions are added behind the slice of them."""

    class PatchEmbedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 64, 16, 16)
            self.position = torch.nn.Parameter(bf16(1, 16, 64))

        def forward(self, x):
            return self.conv(x).flatten(2).transpose(1, 2) + self.position

    run = compile_model(
        PatchEmbedding(),
        (bf16(1, 3, 64, 64),),
        tmp_path,
        "MXNF4",
        priced=False,
        im2col=True,
    )
    assert_pattern(run, merged=TAIL)
    assert run.passes("add") == [
        "vector: quantize_mx_default",
        "matrix: conv_1",
        "vector: add",
    ]


# A window over images of 3 channels: its size, stride, padding and features,
# the images and their side, and whether the array packs an image, reads it
# padded to whole blocks of channels, or gets a GEMM.
IMAGE_WINDOWS = {
    "resnet's first": ((7, 2, 3, 64), (1, 32), "packed"),
    "two images": ((7, 2, 3, 64), (2, 32), "padded"),
    "no room beside the result": ((7, 2, 3, 64), (1, 224), "padded"),
    "too few features to lay out": ((7, 2, 3, 24), (1, 96), "padded"),
    "a stride the array does not pack": ((7, 1, 3, 64), (1, 96), "padded"),
    "patches that reach past the image": ((16, 16, 8, 64), (1, 96), "a GEMM"),
}


@pytest.mark.parametrize("case", list(IMAGE_WINDOWS))
def test_an_image_is_packed_only_as_the_array_reads_it(tmp_path, case):
    """It has loops for one whole image under resnet's window. Padded to 64
    channels, the weight of a 16x16 window has no room."""
    of_window, (images, side), form = IMAGE_WINDOWS[case]
    size, stride, padding, features = of_window
    model = torch.nn.Conv2d(3, features, size, stride, padding, bias=False)
    inputs = (bf16(images, 3, side, side),)
    run = compile_model(model, inputs, tmp_path, "BF16")
    assert bool(run.lines("voyager.matmul")) == (form == "a GEMM")
    assert bool(run.lines("aten.constant_pad_nd")) == (form == "padded")


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
def test_patches_of_an_image_are_a_gemm(tmp_path, scheme):
    """It sums a whole patch at once, where the array would step over the 4x4
    pixels, their three channels padded to its rows."""
    model = torch.nn.Conv2d(3, 64, 4, 4)
    run = compile_model(model, (bf16(1, 3, 32, 32),), tmp_path, scheme)
    twin = "_mx" if scheme == "MXINT8" else ""
    assert run.lines(f"voyager.matmul{twin}")


def test_the_backward_of_a_relu_is_a_pass_of_the_vector_unit(tmp_path):
    """It drops the gradient where the relu gave 0, by a mask that it
    computes: the unit reads none."""
    model = Layer(
        linear(64, 64), lambda layer, x: torch.mean(F.relu(layer(x)) ** 2)
    )
    program = lower_training_step(model, (bf16(ROWS, 64),))
    run = compile_program(program, {GRADIENT: tmp_path})[GRADIENT]
    assert not run.lines("aten.where.ScalarSelf")


def test_a_tile_that_two_units_read_is_waited_for_by_both(tmp_path):
    """The array's weight is also what the vector unit adds: the price has a
    wait of each, as the program has."""
    run = compile_model(
        lambda x, y: x @ y + y, (bf16(64, 64), bf16(64, 64)), tmp_path, "BF16"
    )
    assert_pattern(run, merged=TAIL)


def test_a_pool_is_a_pass_of_its_conv(tmp_path):
    model = Layer(
        conv(16, 16, 1),
        lambda layer, x: F.adaptive_avg_pool2d(F.relu(layer(x)), 1),
    )
    inputs = (bf16(1, 16, 8, 8),)
    run = compile_model(model, inputs, tmp_path, "MXINT8", priced=False)
    assert_pattern(run)


def test_a_pool_across_a_cut_tile_stays_apart(tmp_path):
    """The conv's tile has some of the 32 rows, and windows of 3 reach over its
    edge."""
    side = 32
    model = Layer(
        conv(16, 16, 3),
        lambda layer, x: F.max_pool2d(F.relu(layer(x)), 3, 2, 1),
    )
    config = accelerator("BF16", scratchpad_size=128 * 1024)
    inputs = (bf16(1, 16, side, side),)
    run = compile_model(model, inputs, tmp_path, "BF16", config, priced=False)
    (own,) = ops_of_kind(run, "conv2d")
    # The rows of the result, ``[batch, rows, columns, channels]``.
    assert kernel_of(run, own)["tile_sizes"]["out"][1] < side
    assert_pattern(run, merged=None, refused=("fit", ""))


def test_a_flash_attentions_store_moves_nothing(tmp_path):
    """The slice of padded rows and the permutes run behind it, also if one
    undoes the other and the kernel would give its result twice."""

    def f(x, short):
        turned = F.scaled_dot_product_attention(x, x, x)[0].permute(2, 0, 1)
        padded = F.scaled_dot_product_attention(short, short, short)
        back = turned.permute(1, 2, 0)
        return turned[10:11] * 2, back, padded.permute(2, 0, 1)

    inputs = positive(1, 6, 48, 32), positive(8, 30, 64)
    run = compile_model(f, inputs, tmp_path)
    assert {*host_copies(run)} == {"permute", "permute_1", "permute_2"}


def test_extremes_whose_positions_nobody_reads_join_a_kernel(tmp_path):
    """``min`` and ``max`` give positions too, which no unit does."""

    def f(x):
        low, high = (
            find(x, -1, keepdim=True).values for find in (torch.min, torch.max)
        )
        return (x - low) * (high - low)

    run = compile_model(f, (bf16(8, 128, 129),), tmp_path)
    assert host_copies(run) == {}
