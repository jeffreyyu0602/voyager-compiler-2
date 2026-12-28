"""What loads and stores take over from the CPU, and where a move goes
(``codegen/fusion/RULES.md``, sections 1, 5.2 and 6)."""

import torch
import torch.nn.functional as F
from fusion_record import assert_pattern, host_copies
from helpers import (
    Layer,
    Linears,
    bf16,
    compile_model,
    conv,
    linear,
    positive,
)

ROWS, WIDTH = 64, 256
# A bf16 element.
BYTES = 2


# What a load takes


def test_a_load_takes_a_slice_with_a_step(tmp_path):
    def f(x):
        return F.relu(x[:, ::2]) * 2.0

    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, no_host_copy=True)


def test_a_load_takes_a_chain_of_moves(tmp_path):
    def f(x):
        return F.relu(x.permute(2, 0, 1).reshape(64, -1))

    inputs = (bf16(64, 32, 64),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, no_host_copy=True)


def test_a_load_takes_a_pad(tmp_path):
    model = Layer(
        linear(WIDTH + 64, WIDTH), lambda layer, x: layer(F.pad(x, (0, 64)))
    )
    inputs = (bf16(1, ROWS, WIDTH),)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, no_host_copy=True)


def test_a_load_pads_with_one_value(tmp_path):
    """The conv pads its image with zeros, so the CPU does the model's own pad
    with ones."""
    model = Layer(
        conv(32, 32, 3),
        lambda layer, x: layer(F.pad(x, (1, 1, 1, 1), value=1.0)),
    )
    inputs = (bf16(1, 32, 16, 16),)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    refused = "legal passes", "a copy pads with one value"
    assert_pattern(run, merged=None, refused=refused)


def test_two_equal_ops_are_one(tmp_path):
    """Both adds read the values through a move of their own."""

    def f(x, values):
        return F.relu(x + values[:, None]).sum(-1) + values

    inputs = bf16(ROWS, WIDTH), bf16(ROWS)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)


def test_a_cats_reader_merges_with_the_kernels_of_its_pieces(tmp_path):
    """The statistic of the joined value takes the cat and all its pieces.
    With one piece alone it would move more DRAM than apart, as its kernel
    stores the whole cat for the other readers."""
    pieces, width = 4, 960

    def body(linears, *inputs):
        joined = torch.cat([x * 30.98 for x in inputs], 1)
        scale = torch.rsqrt(joined.pow(2).mean(-1, keepdim=True) + 1e-5)
        return joined + linears[0](joined * scale)

    model = Linears(body, [(width, width)])
    inputs = tuple(bf16(1, ROWS, width) for _ in range(pieces))
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert run.ops == [
        ["mul", "mul_1", "mul_2", "mul_3", "pow_1", "mean", "add"],
        ["mul_4", "linears_0", "add_1"],
    ]
    assert_pattern(run, merged=None)


# What a store takes


def test_a_transposed_result_that_the_program_returns_is_stored_once(tmp_path):
    """The second GEMM reads it transposed, as the program returns it."""

    def f(x, w, v):
        y = (x @ w).t()
        return y, y @ v

    inputs = positive(64, 256), positive(256, 128), positive(64, 32)
    run = compile_model(f, inputs, tmp_path)
    assert len(run.kernels) == 2
    assert len(run.lines("aten.permute")) == 1


def test_of_a_result_only_the_slices_that_are_read_are_stored(tmp_path):
    """Two GEMMs read 128 and 64 of its 256 columns."""

    def f(x, w, v):
        y = x @ w
        return y[:, :128] @ v, y[:, 128:192] @ v[:64]

    inputs = positive(64, 256), positive(256, 256), positive(128, 64)
    run = compile_model(f, tuple(x / 16 for x in inputs), tmp_path)
    slices, results = 64 * (128 + 64), 2 * 64 * 64
    weights = 256 * 256 + (128 + 64) * 64
    moved = 64 * 256 + weights + 2 * slices + results
    assert run.dram_bytes == moved * BYTES


def test_a_part_of_a_result_that_is_stored_whole_is_not_stored_again(tmp_path):
    def f(a, b):
        y = a * b
        half = y[:, :128]
        return y, half, -half[:, :64]

    inputs = positive(64, 256), positive(64, 256)
    run = compile_model(f, inputs, tmp_path)
    assert len(run.kernels) == 1
    assert run.dram_bytes == (3 * 64 * 256 + 64 * 64) * BYTES


def test_a_computed_half_of_a_stack_is_stored_into_it(tmp_path):
    """The CPU makes the stack, so what a kernel computes for it goes straight
    there, in the short pieces that its price counts. Under MXINT8 more than
    one view stands between the two."""
    width = 128

    class LinearOfAStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = linear(2 * width, 64)

        def forward(self, x, y):
            return self.linear(torch.stack([x * 2, y], -1).flatten(-2))

    inputs = bf16(1, 1, width), bf16(1, 1, width)
    run = compile_model(LinearOfAStack(), inputs, tmp_path, "MXINT8")
    # The CPU copies ``y`` alone.
    assert [*host_copies(run).values()] == [(2 * width, 2 * width)]


# Where a move goes


def test_a_permute_passes_pointwise_ops(tmp_path):
    def f(x, y):
        return F.relu(x).t() + y

    inputs = bf16(ROWS, WIDTH), bf16(WIDTH, ROWS)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, no_host_copy=True)
    assert run.passes() == ["vector: relu add"]


def test_a_permute_passes_a_block_quantize(tmp_path):
    """The load of ``x`` does it, and the quantize has its blocks along the
    other dim: no pass permutes the codes or their scales."""

    def f(x, y):
        return torch.exp(x).t() @ y

    inputs = positive(256, 64), positive(256, 128)
    run = compile_model(f, inputs, tmp_path, "MXINT8", priced=False)
    assert run.passes() == [
        "vector: quantize_mx_default",
        "vector: exp quantize_mx_default_2 | first step",
        "matrix: matmul_mx_default",
    ]


def test_a_pad_passes_no_op_that_changes_the_fill(tmp_path):
    """Ahead of the add its zeros would become ones."""

    def f(x):
        return F.relu(F.pad(x + 1.0, (0, 64)))

    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, merged=None, no_host_copy=True)
