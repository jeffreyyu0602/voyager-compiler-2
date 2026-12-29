"""What ``transform()`` makes of slices, softmaxes, block quantizes and rows
that are no whole vectors (``codegen/fusion/README.md``, section 0, and
``codegen/transform``).

The units compute whole vectors, so short rows are padded: where they are
loaded, and not between two ops of a kernel. What was added is cropped again as
near to a store as can be."""

import pytest
import torch
import torch.nn.functional as F
from fusion_record import assert_pattern, host_copies, ops_of_kind
from helpers import (
    BF16,
    STAGE,
    Function,
    assert_graded,
    bf16,
    compile_model,
    compile_program,
    lower,
    lower_training_step,
    positive,
)

from voyager_compiler.codegen.bufferize.kernel_check import ROUNDED_LIMIT
from voyager_compiler.program import GRADIENT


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


def test_a_row_that_is_padded_for_one_reader_stays_for_others(tmp_path):
    """The maximum reads whole vectors, and ``sigmoid`` the same rows behind the
    model's own pad."""

    def f(x):
        padded = F.pad(x * 0.5, (3, 8))
        return torch.sigmoid(padded), torch.amax(padded, 1, keepdim=True)

    run = compile_model(f, (positive(2, 3, 96) / 8,), tmp_path, "BF16")
    assert run.ops == [["mul", "sigmoid", "amax"]]


def test_a_pad_of_a_part_that_is_padded_for_one_reader_stays_for_others(
    tmp_path,
):
    """The sum reads whole vectors of the scores' rows, which the crop behind
    the GEMM gives if it goes; the view reads the 6 columns that they have."""

    def f(x):
        scores = scores_of(x)
        padded = F.pad(scores[:, :5], (0, 0, 0, 1))
        total = padded.sum(1, keepdim=True)
        return scores, total, padded.reshape(-1, 6)[0:14]

    compile_model(f, (bf16(3, 6, 64),), tmp_path)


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


def test_a_pad_meets_its_crop_behind_the_slice_of_another_dim(tmp_path):
    """The mean is taken of the last row alone, and that row padded again for
    it. INT8's sums do not leave their pass, and no pass pads them."""

    def f(x):
        return (x @ x.transpose(-1, -2)).mean(0)[3:4]

    run = compile_model(f, (positive(4, 4, 16),), tmp_path, "INT8")
    gemm = next(ops for ops in run.ops if "matmul" in ops)
    assert "mean" in gemm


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
