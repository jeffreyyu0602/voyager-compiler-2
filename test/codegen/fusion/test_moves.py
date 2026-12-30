"""What loads and stores take over from the CPU, and where a move goes
(``codegen/fusion/README.md``, sections 1, 5.2 and 6)."""

import pytest
import torch
import torch.nn.functional as F
from fusion_record import assert_pattern, host_copies
from helpers import (
    BF16,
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


@pytest.mark.parametrize(
    "f, shape",
    [
        (lambda layer, x: F.relu(x[:, ::2]) * 2.0, (ROWS, WIDTH)),
        (
            lambda layer, x: F.relu(x.permute(2, 0, 1).reshape(64, -1)),
            (64, 32, 64),
        ),
        (lambda layer, x: layer(F.pad(x, (0, 64))), (1, ROWS, WIDTH)),
    ],
    ids=["slice_with_a_step", "permute_and_view", "pad"],
)
def test_a_load_takes_the_moves_ahead_of_its_kernel(f, shape, tmp_path):
    model = Layer(linear(WIDTH + 64, WIDTH), f)
    run = compile_model(model, (bf16(*shape),), tmp_path, "BF16", priced=False)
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


class CausalConv(torch.nn.Module):
    """A conv over frames that keeps the last two of a chunk for the next one,
    as the VAE of a video model does.

    Args:
        pads_apart: Whether an op of its own puts the zeros around each frame.
        clones: Whether what is kept is a clone.
    """

    def __init__(self, pads_apart, clones):
        super().__init__()
        padding = 0 if pads_apart else (0, 1, 1)
        self.conv = torch.nn.Conv3d(96, 96, 3, padding=padding).to(BF16)
        self.pads_apart, self.clones = pads_apart, clones

    def forward(self, *chunks):
        kept, results = [], []
        for chunk in map(F.silu, chunks):
            frames = torch.cat([*kept, chunk], 2)
            if self.pads_apart:
                frames = F.pad(frames, (1, 1, 1, 1, 0, 0))
            results.append(self.conv(frames))
            last = chunk[:, :, -2:]
            kept = [last.clone() if self.clones else last]
        return tuple(results)


@pytest.mark.parametrize(
    "pads_apart, clones",
    [(True, False), (False, True)],
    ids=["pads_apart", "clones"],
)
def test_a_causal_conv_loads_its_frames_where_they_lie(
    pads_apart, clones, tmp_path
):
    """A load brings the zeros around the frames, whatever op adds them, and
    reads the frames that a clone keeps in the chunk itself."""
    chunks = tuple(bf16(1, 96, 4, 24, 40) for _ in range(2))
    model = CausalConv(pads_apart, clones)
    run = compile_model(model, chunks, tmp_path, "BF16")
    assert not host_copies(run)


def test_all_loads_take_the_permute_of_an_input(tmp_path):
    """Several kernels read an input through one permute. The CPU's copy is
    only saved if all of their loads permute."""

    class Readers(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first, self.second = linear(256, 256), linear(256, 256)

        def forward(self, x, y):
            x = x.transpose(1, 2)
            first, second = self.first(x + y), self.second(F.relu(x))
            return first, torch.softmax(x, -1), second

    inputs = bf16(1, 256, 4096), bf16(1, 4096, 256)
    run = compile_model(Readers(), inputs, tmp_path, "BF16")
    assert not host_copies(run)


def test_two_equal_ops_are_one(tmp_path):
    """Both adds read the values through a move of their own."""

    def f(x, values):
        return F.relu(x + values[:, None]).sum(-1) + values

    inputs = bf16(ROWS, WIDTH), bf16(ROWS)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)


def test_a_cats_reader_merges_with_the_kernels_of_its_pieces(tmp_path):
    """The norm of the joined value takes the cat and all its pieces.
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
        ["mul", "mul_1", "mul_2", "mul_3", "rms_norm_default"],
        ["linears_0", "add_1"],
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
