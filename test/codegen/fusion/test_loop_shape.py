"""The one loop that all ops of a kernel follow (``codegen/fusion/README.md``,
section 7)."""

import torch
import torch.nn.functional as F
from fusion_record import assert_pattern
from helpers import Layer, bf16, compile_model, heads, linear, positive


def test_an_op_goes_ahead_of_a_reshape_that_does_not_nest(tmp_path):
    """8 rows of 3 seen as 3 rows of 8."""

    def f(x):
        return torch.exp(F.relu(x).t().reshape(3, 8))

    run = compile_model(f, (bf16(3, 8),), tmp_path, "BF16", priced=False)
    assert_pattern(run)


def test_an_op_rides_behind_a_head_split(tmp_path):
    """It runs in the order of the GEMM: the load of ``b`` joins the heads, and
    the store splits those of the sum."""
    model = Layer(linear(256, 256), lambda layer, x, b: heads(layer(x), 4) + b)
    inputs = bf16(1, 64, 256), bf16(1, 4, 64, 64)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == ["matrix+vector: layer add"]


def test_an_operand_that_is_repeated_splits_the_loop(tmp_path):
    """256 features are loops of 4 and 64, since ``c`` has only the 64."""

    def f(x, w, c):
        return (x @ w).view(64, 4, 64) * c

    inputs = positive(64, 256), positive(256, 256), positive(64, 1, 64)
    run = compile_model(f, inputs, tmp_path)
    assert run.ops == [["matmul", "mul"]]
    assert "tensor<64x4x64xbf16>" in run.lines("aten.mul.Tensor")[0]


def test_dims_of_one_element_are_no_loops(tmp_path):
    """Eleven dims are more than a plan holds; seven of them say nothing."""

    def f(x, y):
        return torch.exp(x.reshape(1, 4, 1, 1, 8, 1, 1, 16, 1, 1, 64)) * y

    inputs = positive(4, 8, 16, 64), positive(1, 4, 1, 1, 1, 1, 1, 16, 1, 1, 1)
    run = compile_model(f, inputs, tmp_path)
    assert len(run.kernels) == 1


def test_views_that_cut_a_dim_in_two_ways_stay_outside(tmp_path):
    """12 rows are 3 x 4 in one factor and 4 x 3 in the other, which are no
    loops of one kernel."""

    def f(a, b):
        return a.reshape(12, 128) * b.reshape(12, 128)

    inputs = positive(3, 4, 128), positive(4, 3, 128)
    run = compile_model(f, inputs, tmp_path)
    assert run.ops == [["mul"]]


def test_a_block_scale_keeps_its_shape_where_a_repeat_cuts_the_block(tmp_path):
    """Rows of 16 elements, each three times: a block of 16 ends inside the
    repeats of one, so the row of 48 is one loop and its 3 scales no other."""

    def f(x, w):
        repeated = x.repeat_interleave(3, 2)
        squared = repeated * repeated
        return repeated.repeat_interleave(2, 1), squared @ w

    inputs = positive(4, 32, 16), positive(48, 128)
    run = compile_model(f, inputs, tmp_path, "MXINT8")
    assert run.ops == [
        [
            "quantize_mx_default",
            "mul",
            "quantize_mx_default_1",
            "matmul_mx_default",
        ]
    ]
