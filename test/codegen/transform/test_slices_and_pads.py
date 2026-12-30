"""What ``transform()`` makes of slices, softmaxes, block quantizes and rows
that are no whole vectors (``codegen/fusion/README.md``, section 0, and
``codegen/transform``).

The units compute whole vectors, so short rows are padded: where they are
loaded, and not between two ops of a kernel. What was added is cropped again as
near to a store as can be."""

import re

import pytest
import torch
import torch.nn.functional as F
from fusion_record import assert_pattern, host_copies, ops_of_kind
from helpers import (
    BF16,
    STAGE,
    Function,
    Linears,
    accelerator,
    assert_graded,
    bf16,
    compile_model,
    compile_program,
    conv,
    linear,
    lower,
    lower_training_step,
    positive,
)

from voyager_compiler.backend.trainium import TRN2
from voyager_compiler.codegen.bufferize.kernel_check import ROUNDED_LIMIT
from voyager_compiler.program import GRADIENT
from voyager_compiler.shape_prop import constant_value


def scores_of(x):
    return x @ x.transpose(-1, -2)


# Slices, softmaxes, quantizes


def test_only_the_last_row_of_a_norm_is_computed(tmp_path):
    def f(x):
        return torch.cond(
            x.sum() > 0,
            lambda x: F.rms_norm(x, [256])[:, -1:] * 2.0,
            lambda x: torch.exp(x[:, -1:]),
            (x,),
        )

    run = compile_model(f, (positive(1, 64, 256),), tmp_path)
    (line,) = run.lines("aten.rms_norm")
    assert "tensor<256xbf16>" in line


def test_a_softmax_over_a_leading_dim_is_rewritten(tmp_path):
    """The vector unit has one over the last dim only. This one becomes a
    maximum, ``exp``, a sum and a divide, which are one kernel."""

    def f(x):
        return torch.softmax(x * 0.5, 0)

    inputs = (bf16(64, 256),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert run.ops == [
        [
            "mul",
            "amax_default",
            "sub_tensor",
            "exp_default",
            "sum_dim_int_list",
            "div_tensor",
        ]
    ]
    assert_pattern(run)


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
@pytest.mark.parametrize("has_scale", [False, True])
def test_a_norm_of_single_ops_is_one_op(tmp_path, has_scale, scheme):
    """As gemma-4 writes it, for an attention's values without a scale. The
    root stands behind an add, where only the CPU takes it. The schemes write
    that add in two ways."""

    class Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(positive(256))

        def forward(self, x):
            mean = x.float().pow(2).mean(-1, keepdim=True) + 1e-6
            normed = x.float() * torch.pow(mean, -0.5)
            if has_scale:
                normed = normed * self.scale.float()
            return normed.type_as(x)

    run = compile_model(Norm(), (bf16(1, 64, 256),), tmp_path, scheme)
    (ops,) = run.ops
    assert len(ops) == len(run.lines("aten.rms_norm")) == 1, ops


def test_a_quantize_with_a_scale_for_each_element_stays_behind_a_view(tmp_path):
    """The blocks lie along the reduction, which is one element. Ahead of the
    view that dim is not there, and no other one says the same: the scales of
    negative numbers would come out wrong."""

    def f(x, weight):
        return torch.atan(x).reshape(4, 8, 1, 1) @ weight

    inputs = -positive(1, 1, 32), torch.ones(1, 128, dtype=BF16)
    compile_model(f, inputs, tmp_path, "MXINT8")


def chunks_into_linears(read_whole):
    """Four chunks of a linear's result, each into a linear of its own; with
    ``read_whole`` the result is also read as it is."""

    def body(linears, x):
        y = linears[0](x).reshape(1, 4, 64, 128)
        parts = [linears[1 + i](y[:, i]) for i in range(4)]
        joined = torch.stack(parts, 1)
        return (joined, y * 2.0) if read_whole else joined

    return Linears(body, [(128, 128)] + [(128, 64)] * 4)


def test_the_chunks_of_a_value_are_quantized_at_once(tmp_path):
    """Each chunk has a quantize of its own, with its own scale. They become
    one quantize in the kernel that makes the value, with a scale for each
    row, and the chunks are cut behind it."""
    model = chunks_into_linears(False)
    # Each chunk has a range of its own.
    x = bf16(1, 256, 128) * torch.tensor([1, 2, 4, 8]).repeat_interleave(64)[
        None, :, None
    ].to(BF16)
    run = compile_model(model, (x,), tmp_path, "FP8")
    first = run.kernels[0]["ops"]
    assert [op.startswith("quantize") for op in first].count(True) == 2
    assert len(run.lines("quantized_ops.quantize")) == 2
    # One scale for each row of the linear's result.
    assert "memref<1x256x1xbf16, dram>" in run.nest


def test_the_chunks_of_a_value_are_block_scaled_at_once(tmp_path):
    """Each chunk has a block-scaled quantize of its own, and no block lies
    across a cut. They become one quantize in the kernel that makes the value;
    the chunks of its codes and of its scales are cut behind it."""
    inputs = (bf16(1, 256, 128),)
    run = compile_model(chunks_into_linears(False), inputs, tmp_path, "MXFP4")
    first = run.kernels[0]["ops"]
    assert [op.startswith("quantize") for op in first].count(True) == 2
    assert len(run.lines("quantized_ops.quantize_mx")) == 2


@pytest.mark.parametrize("scheme", ["FP8", "MXFP4"])
def test_the_pieces_of_a_cat_are_quantized_where_they_are_made(
    scheme, tmp_path
):
    """The chunks lie in two results that a cat joins, each with a quantize of
    its own. They become one quantize for each result, in its linear's
    kernel."""

    def body(linears, x, y):
        joined = torch.cat([linears[0](x), linears[1](y)], 1)
        chunks = joined.chunk(4, 1)
        return tuple(linears[2 + i](chunk) for i, chunk in enumerate(chunks))

    model = Linears(body, [(128, 128)] * 2 + [(128, 64)] * 4)
    # The second result has a range of its own.
    inputs = bf16(1, 128, 128), bf16(1, 128, 128) * 4
    run = compile_model(model, inputs, tmp_path, scheme)
    makers = [ops for ops in run.ops if {"linears_0", "linears_1"} & {*ops}]
    assert len(makers) == 2
    assert all(ops[-1].startswith("quantize") for ops in makers)
    # Those two, and one for each input.
    quantizes = ("quantized_ops.quantize", "quantized_ops.quantize_mx")
    assert sum(len(run.lines(op)) for op in quantizes) == 4


def test_a_value_that_is_read_whole_keeps_the_quantizes_of_its_chunks(tmp_path):
    """Another reader takes the value as it is, so one quantize of it would
    also be what that reader gets: each chunk keeps its own."""
    run = compile_model(
        chunks_into_linears(True), (bf16(1, 256, 128),), tmp_path, "FP8"
    )
    assert len(run.lines("quantized_ops.quantize")) == 5


def test_the_scale_of_each_row_is_padded_with_the_rows(tmp_path):
    """The two parts of a linear's result go into linears of their own, so its
    quantize has a scale for each of the 1,097 rows. That is a prime: the
    linear is padded to 1,152 rows, and the crop stands behind the quantize,
    which gets a scale for each row that was added too."""

    def body(linears, x):
        y = linears[0](x)
        return linears[1](y[:, :1000]), linears[2](y[:, 1000:])

    model = Linears(body, [(128, 128), (128, 64), (128, 64)])
    x = bf16(1, 1097, 128)
    # The second part has a range of its own.
    x[:, 1000:] *= 4
    run = compile_model(model, (x,), tmp_path, "FP8")
    first = run.kernels[0]["ops"]
    assert [op.startswith("quantize") for op in first].count(True) == 2
    assert "memref<1x1152x1xbf16, dram>" in run.nest


@pytest.mark.parametrize(
    "scheme, config, dtype",
    [("FP8", None, BF16), ("FP8_IEEE", TRN2, torch.float32)],
    ids=["voyager", "trn2"],
)
def test_the_chunks_get_the_codes_of_their_own_quantizes(
    scheme, config, dtype, tmp_path
):
    """A unit quantizes by one number with a product by its reciprocal, which
    is rounded once: to bf16 on Voyager, to float32 on Trainium. The one
    quantize of four chunks multiplies each row by that number of its chunk's
    own scale, and quantizes by 1."""
    quantize = torch.ops.quantized_ops.quantize.default

    def lowered(read_whole):
        # The same weights and input for both.
        torch.manual_seed(0)
        model = chunks_into_linears(read_whole).to(BF16).requires_grad_(False)
        ranges = torch.tensor([1, 3, 5, 7]).repeat_interleave(64)
        x = bf16(1, 256, 128) * ranges[None, :, None].to(BF16)
        return lower(model, (x,), scheme, config)

    # Read whole too, each chunk keeps its quantize, with its scale: those
    # behind the quantize of the first linear's input.
    apart = lowered(True).graphs[STAGE]
    quantizes = apart.graph.find_nodes(op="call_function", target=quantize)
    scales = [constant_value(apart, node.args[1]) for node in quantizes[1:]]
    assert len(scales) == 4

    program = lowered(False)
    graph = program.graphs[STAGE]
    products = graph.graph.find_nodes(
        op="call_function", target=torch.ops.aten.mul.Tensor
    )
    (product,) = [node for node in products if node.args[1].op == "get_attr"]
    reciprocals = constant_value(graph, product.args[1])
    assert reciprocals.dtype == dtype
    wanted = torch.stack(scales).double().reciprocal().to(dtype).flatten()
    assert torch.equal(reciprocals.flatten().unique_consecutive(), wanted)
    quantizes = graph.graph.find_nodes(op="call_function", target=quantize)
    (by_one,) = [
        node
        for node in quantizes
        if constant_value(graph, node.args[1]).item() == 1
    ]
    assert by_one.args[0].value.dtype == BF16
    compile_program(program, {STAGE: tmp_path}, check_kernels=True)


def test_the_scale_of_each_row_is_turned_with_its_map(tmp_path):
    """The two parts of a conv's map along its height go into convs of their
    own, so its quantize has a scale for each row of the map. The convs read
    the map with its channels last, and the scales with it: with as many
    channels as rows and columns, scales that stayed as they lay would fit the
    map too, and give other values."""

    class Maps(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.whole, self.upper, self.lower = (
                conv(24, 24, size) for size in (3, 1, 1)
            )

        def forward(self, x):
            y = self.whole(x)
            return self.upper(y[:, :, :8]), self.lower(y[:, :, 8:])

    x = bf16(1, 24, 24, 24)
    # The lower part has a range of its own.
    x[:, :, 8:] *= 4
    run = compile_model(Maps(), (x,), tmp_path, "FP8")
    assert len(run.lines("quantized_ops.quantize")) == 2


# Pads


def test_short_rows_are_padded_where_they_are_loaded(tmp_path):
    def f(x, y):
        return (x * y).sum(1)

    inputs = positive(1, 64, 40), positive(1, 64, 40)
    run = compile_model(f, inputs, tmp_path)
    assert len(run.kernels) == 1


def test_short_rows_are_turned(tmp_path):
    """A maximum of each 16 elements, on 64 lanes: the blocks lie side by side,
    so that a vector has one element of each."""

    def f(x):
        blocks = x.view(64, 16, 16)
        scale = blocks.abs().amax(-1, keepdim=True)
        return (blocks / scale).view(64, 256)

    inputs = (bf16(64, 256),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)


def test_a_mask_hides_padded_keys(tmp_path):
    """The 120 keys are padded. The mask has one column for all of them, and a
    kernel of its own that keeps it finite."""

    def f(q, k, v, mask):
        return F.scaled_dot_product_attention(q, k, v, mask)

    query, key, value = (positive(2, 4, n, 64) for n in (256, 120, 120))
    inputs = query, key, value, positive(1, 1, 256, 1)
    run = compile_model(f, inputs, tmp_path)
    assert len(run.kernels) == 2


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
def test_rows_that_a_mask_hides_whole_stay_finite(tmp_path, scheme):
    """The rows of padding attend nothing. PyTorch gives them 0, and so does a
    mask that the model holds. One that a run computes or is given gives them
    the mean of the values, as the softmax starts from the lowest number."""
    seen = torch.ones(1, 1, 128, 128, dtype=torch.bool).tril()
    seen[:, :, 96:] = False
    mask = torch.zeros(seen.shape).masked_fill(~seen, -torch.inf)

    def attend(x, mask):
        return F.scaled_dot_product_attention(x + 1, x * 2, x * 3, mask)

    def holds_mask(x):
        return attend(x, mask)

    def computes_mask(x, seen):
        return attend(x, torch.where(seen, 0.0, -torch.inf))

    # The mean of positive values is far from 0.
    inputs = (positive(1, 2, 128, 64),)
    compile_model(holds_mask, inputs, tmp_path / "held", scheme)

    x = bf16(1, 2, 128, 64)
    has_clamp = {}
    for function, given in ((computes_mask, seen), (attend, mask.to(BF16))):
        name = function.__name__
        program = lower(Function(function), (x, given), scheme)
        run = compile_program(program, {STAGE: tmp_path / name})[STAGE]
        want = function(x, given)
        want[:, :, 96:] = (x * 3).mean(-2, keepdim=True)
        got = program.run(STAGE, x, given)
        assert_graded(want, got, ROUNDED_LIMIT, name)
        has_clamp[name] = bool(run.lines("aten.hardtanh"))
    # A computed mask takes the lowest number where it is made. Only one that
    # is given needs an op for it.
    assert has_clamp == {"computes_mask": False, "attend": True}


def test_an_attention_of_one_token_fills_the_matrix_vector_unit(tmp_path):
    """The unit sums 128 elements at once under MXNF4, so the 64 features and
    the 192 keys are padded."""

    def f(q, k, v):
        return F.scaled_dot_product_attention(q, k, v)

    inputs = tuple(bf16(1, 4, length, 64) for length in (1, 192, 192))
    run = compile_model(f, inputs, tmp_path, "MXNF4", priced=False)
    assert "tensor<1x4x1x128" in run.fused and "tensor<1x4x256x128" in run.fused


def test_a_dequantize_takes_whole_blocks(tmp_path):
    """The attention is small, so the vector unit takes its products, of codes
    in blocks of 16. The last blocks of 24 features and of 20 tokens are not
    full, but have a scale as the others."""

    def f(x):
        return F.scaled_dot_product_attention(x, x, x)

    run = compile_model(f, (bf16(2, 20, 24),), tmp_path, "MXINT8")
    lines = run.lines("quantized_ops.dequantize")
    assert lines
    for line in lines:
        pattern = r"\[(-?\d+)\], (\d+)\) : tensor<([\dx]+)xbf16>"
        axis, block, shape = re.search(pattern, line).groups()
        assert int(shape.split("x")[int(axis)]) % int(block) == 0


@pytest.mark.parametrize(
    "made, shape, ops",
    [
        (
            lambda x: F.pad(x * 0.5, (3, 8)),
            (2, 3, 96),
            [["mul", "sigmoid", "amax"]],
        ),
        (
            lambda x: scores_of(x)[:, :5],
            (3, 6, 64),
            [["matmul"], ["sigmoid", "amax"]],
        ),
    ],
    ids=["a_pad", "rows_of_a_gemm"],
)
def test_a_row_that_is_padded_for_one_reader_stays_for_others(
    made, shape, ops, tmp_path
):
    """The maximum reads whole vectors, and ``sigmoid`` the same rows: behind
    the model's own pad, or behind a slice of a GEMM's rows, whose features the
    pad for the maximum may not take back from both."""

    def f(x):
        rows = made(x)
        return torch.sigmoid(rows), torch.amax(rows, 1, keepdim=True)

    run = compile_model(f, (positive(*shape) / 8,), tmp_path, "BF16")
    assert run.ops == ops


def test_a_pad_does_not_part_a_gemm_from_its_dequantize(tmp_path):
    """No store takes the integer sums."""

    def f(x):
        return torch.mean(scores_of(x), 0, keepdim=True)

    run = compile_model(f, (positive(4, 1, 64),), tmp_path, "INT8")
    [gemm] = [ops for ops in run.ops if "matmul" in ops]
    assert gemm[-1] == "dequantize_default"


def test_a_pad_goes_through_a_view_only_along_its_own_dim(tmp_path):
    """The reduction of the second GEMM is padded: 4 rows of scores, and not
    the 4 repeats of each."""

    def f(x):
        scores = scores_of(x)
        return scores @ scores.repeat_interleave(4, 0).transpose(-1, -2)

    compile_model(f, (positive(4, 128),), tmp_path, "INT8")


def test_the_statistic_of_an_uneven_row_stays_with_its_linear(tmp_path):
    """The mean over 720 features reads 768, as many as the linear computes.
    The residual is padded where it is loaded, so nothing is padded between
    the square and the sum."""

    def f(x, w):
        residual = torch.sigmoid(x)
        total = residual @ w + residual
        return total, torch.mean(total.pow(2), -1, keepdim=True)

    inputs = positive(1, 64, 720), positive(720, 720) / 16
    run = compile_model(f, inputs, tmp_path, "BF16")
    [linear] = [ops for ops in run.ops if "matmul" in ops]
    assert "mean" in linear


def test_an_operand_that_two_gemms_share_is_padded_for_both(tmp_path):
    """Two GEMMs of the backward read one quantized column. It is padded to
    whole blocks for the first, and each result is cropped to one feature."""

    def loss(x, weight):
        maxima = torch.amax(x @ weight, 1, keepdim=True)
        return torch.mean(scores_of(maxima) ** 2)

    model = Function(loss, (64, 64))
    with torch.no_grad():
        model.weights[0].copy_(positive(64, 64))
    program = lower_training_step(model, (positive(8, 64),), "MXFP4")
    compile_program(program, {GRADIENT: tmp_path}, priced=False)


@pytest.mark.parametrize(
    "f",
    [
        lambda x, w: (x @ x.transpose(-1, -2)).mean(0)[:, 3:4],
        lambda x, w: (x[0] @ w).sum(0)[3:4],
        lambda x, w: (x[0] @ w)[:, 61:64:2],
        lambda x, w: (x @ w[:, :1]).amax(1, keepdim=True)[:3],
        lambda x, w: (x @ w).mT[..., 1:4:2],
        lambda x, w: F.rms_norm(x.view(1, 16, 16) @ w, [64])[:, -1:],
        lambda x, w: (lambda y: (F.relu(y), y.sum(0)))(x[0] @ w),
    ],
    ids=[
        "a_column_of_a_mean",
        "an_element_of_a_sum",
        "every_second_column",
        "rows_of_a_padded_column",
        "every_second_row_turned",
        "the_last_row_of_a_norm",
        "two_readers",
    ],
)
def test_integer_sums_are_decoded_in_their_pass(f, tmp_path):
    """The vector unit cannot read them back from a tile, whatever is sliced,
    reordered or read twice behind them."""
    inputs = positive(4, 4, 16), positive(16, 64) / 8
    run = compile_model(f, inputs, tmp_path, "INT8")
    assert "int24" not in run.tile_dtypes


def test_a_pad_meets_its_crop_behind_the_slice_of_another_dim(tmp_path):
    """The mean is taken of the last row alone, on the row as the GEMM gives
    it: padded."""

    def f(x):
        return (x @ x.transpose(-1, -2)).mean(0)[3:4]

    run = compile_model(f, (positive(4, 4, 16),), tmp_path, "INT8")
    (pad,) = run.lines("aten.constant_pad_nd")
    assert "%transpose" in pad, "a pad of anything but the GEMM's weight"


@pytest.mark.parametrize(
    "scheme, build",
    [
        ("BF16", None),
        ("FP8", None),
        ("MXINT8", None),
        ("OUTLIERS", None),
        ("BF16", TRN2),
    ],
)
def test_the_rows_of_a_long_gemm_are_padded(tmp_path, scheme, build):
    """The array would take 2,062 rows, 2 x 1,031, two at a time: it holds the
    sums of 1,024. They are padded to whole sides of the array, once, ahead of
    the first GEMM, and cropped once, behind the second. 1,500 rows, 2 x 750,
    stay."""
    mlp = torch.nn.Sequential(
        linear(512, 1024), torch.nn.SiLU(), linear(1024, 512)
    )
    pads = {}
    for rows in (1500, 2062):
        inputs = (bf16(1, rows, 512),)
        run = compile_model(mlp, inputs, tmp_path / str(rows), scheme, build)
        pads[rows] = len(run.lines("aten.constant_pad_nd"))
        assert all(max(kernel["grid"]) < 1031 for kernel in run.kernels)
    assert pads == {1500: 0, 2062: 1}


def test_a_crop_of_padded_rows_keeps_that_of_the_columns(tmp_path):
    """Rows and columns of ``y @ v`` are both padded. The product with ``y``
    takes the padded rows of both, and of ``y @ v`` its one column alone.
    Cropped ahead of it, the rows would need a third kernel."""

    def f(x, weight, v):
        y = x @ weight
        return y * (y @ v)

    inputs = bf16(2062, 64), bf16(64, 64), bf16(64, 1)
    run = compile_model(f, inputs, tmp_path)
    assert run.ops == [["matmul"], ["matmul_1", "mul"]]


@pytest.mark.parametrize(
    "op, build", [("layer_norm", None), ("softmax", None), ("layer_norm", TRN2)]
)
def test_the_rows_of_a_norm_are_padded_for_large_blocks(tmp_path, op, build):
    """A norm takes each row whole. 281 rows, a prime, do not fit at once and
    would go one at a time: one row more makes blocks of many. 280 stay.
    Trainium has room for them, but not for 3,482, 2 x 1,741, of 3,072."""

    def f(x):
        if op == "softmax":
            return x.softmax(-1)
        return F.layer_norm(x, x.shape[-1:])

    pads = {}
    kept, padded, features = (3456, 3482, 3072) if build else (280, 281, 2048)
    config = build or accelerator("BF16")
    for rows in (kept, padded):
        inputs = (bf16(rows, features),)
        run = compile_model(f, inputs, tmp_path / str(rows), "BF16", config)
        pads[rows] = len(run.lines("aten.constant_pad_nd"))
        assert all(kernel["steps"] < 30 for kernel in run.kernels)
    assert pads == {kept: 0, padded: 1}


def test_a_padded_norm_keeps_its_quantize(tmp_path):
    """278 rows get one of zeros. It is cut off behind the quantize, whose
    blocks lie along the rows: a cut between the two would have all rows
    stored."""

    def body(linears, x):
        return linears[0](F.rms_norm(x, x.shape[-1:]))

    model = Linears(body, [(4096, 64)])
    run = compile_model(model, (bf16(278, 4096),), tmp_path, "MXINT8")
    assert len(run.lines("aten.constant_pad_nd")) == 1
    assert run.ops[0] == ["rms_norm", "quantize_mx_default"]


@pytest.mark.parametrize("build", ["voyager", "trn2"])
def test_the_tokens_of_an_attention_are_padded_for_large_tiles(tmp_path, build):
    """4,280 tokens fill 67 sides of 64, a prime, and 5,240 fill 41 of 128: a
    tile would have one of them. The next good number is a few sides more."""
    tokens, config = {
        "voyager": (4280, accelerator("BF16")),
        "trn2": (5240, TRN2),
    }[build]
    inputs = tuple(bf16(1, 1, tokens, 64) for _ in range(3))
    run = compile_model(
        F.scaled_dot_product_attention, inputs, tmp_path, "BF16", config
    )
    side = config.pe_array_size[0]
    assert all(max(kernel["grid"]) < tokens // side for kernel in run.kernels)


# Crops


def test_a_crop_goes_behind_the_ops_of_its_gemm(tmp_path):
    """The GEMM computes 16 columns, of which one is wanted, and ``softplus``
    keeps all 16."""

    def f(x, y):
        return F.softplus(x @ y.transpose(-1, -2))

    inputs = positive(3, 96), positive(1, 96)
    run = compile_model(f, inputs, tmp_path, "INT8")
    (softplus,) = ops_of_kind(run, "softplus")
    assert run.passes(softplus) == [
        "vector: quantize_default",
        "matrix+vector: matmul dequantize_default softplus",
    ]


def test_a_crop_goes_behind_what_reads_the_gemm(tmp_path):
    """The 96 features are padded to 128, as the next GEMM reads them. A crop
    ahead of ``relu`` would put it into the next kernel, behind a store in
    bf16."""

    def f(x, weight, other):
        return F.relu(x @ weight) @ other

    inputs = tuple(positive(*s) / 8 for s in ((64, 128), (128, 96), (96, 128)))
    run = compile_model(f, inputs, tmp_path, "MXNF4")
    assert run.passes("relu") == [
        "vector: quantize_mx_default",
        "vector: quantize_mx_default_1",
        "matrix+vector: matmul_mx_default relu quantize_mx_default_3",
    ]


def test_a_crop_passes_only_operands_of_the_same_width(tmp_path):
    """The norm is computed on 64 elements and cropped to one. The scores are
    cropped to one too, but from 2."""

    def f(x):
        first = scores_of(x)[:, 0:1]
        return F.rms_norm(first, [1]) - first

    compile_model(f, (positive(2, 128) / 8,), tmp_path)


@pytest.mark.parametrize("pad", [F.pad, torch.constant_pad_nd])
@pytest.mark.parametrize("padding", [(-2, 2), (2, -2), (-1, 3)])
def test_a_pad_that_crops_shifts_its_rows(tmp_path, padding, pad):
    """It may leave as many rows as it read, and is no view of them. It is
    done where the next kernel loads them."""

    def f(x, weight):
        rows = pad(x @ weight, (0, 0, *padding))
        return F.relu(rows)

    inputs = (bf16(32, 64), bf16(64, 64))
    run = compile_model(f, inputs, tmp_path, "BF16")
    assert not host_copies(run)
