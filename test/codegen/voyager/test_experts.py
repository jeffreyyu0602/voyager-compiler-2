"""The experts of a mixture on the array, and what an input picks
(``backend/voyager/planner/experts.md``)."""

import helpers
import pytest
import torch
import torch.nn.functional as F
from fusion_record import host_copies
from helpers import (
    BF16,
    Function,
    accelerator,
    as_tuple,
    bf16,
    compile_model,
    compile_program,
    lower_training_step,
    positive,
)
from torch.utils._python_dispatch import TorchDispatchMode
from voyager import SCHEME_ARGS

from voyager_compiler import add_quantization_args, get_default_quantizer
from voyager_compiler.program import GRADIENT


class Experts(torch.nn.Module):
    """``transformers``' mixture: the rows sorted by expert, gate and up in one
    weight, then down, and each token's rows added up."""

    def __init__(self, experts, features, hidden, chosen):
        super().__init__()
        self.experts, self.chosen = experts, chosen

        def weight(*shape):
            values = torch.randn(shape, dtype=BF16) / shape[-2] ** 0.5
            return torch.nn.Parameter(values, requires_grad=False)

        self.router = weight(features, experts)
        self.gate_up = weight(experts, features, 2 * hidden)
        self.down = weight(experts, hidden, features)

    def forward(self, x):
        scores = torch.softmax(x @ self.router, -1)
        shares, picked = scores.topk(self.chosen)
        picked, order = picked.reshape(-1).sort()
        rows = torch.histc(picked.float(), self.experts, 0, self.experts - 1)
        ends = rows.cumsum(0, dtype=torch.int32)
        y = torch._grouped_mm(x[order // self.chosen], self.gate_up, offs=ends)
        gate, up = y.chunk(2, -1)
        y = torch._grouped_mm(F.silu(gate) * up, self.down, offs=ends)
        y = y * shares.reshape(-1)[order][:, None]
        back = torch.empty_like(order)
        back[order] = torch.arange(len(order))
        return y[back].view(len(x), self.chosen, -1).sum(1)


def largest_copy(run):
    """The most bytes that the CPU writes for one op."""
    return max((written for _, written in host_copies(run).values()), default=0)


def gemms_on_the_array(run):
    kinds = "voyager.matmul", "voyager.matmul_mx"
    return [line for kind in kinds for line in run.lines(kind)]


@pytest.mark.parametrize(
    "scheme, tokens, experts",
    [
        ("BF16", 256, 4),
        ("MXINT8", 256, 4),
        ("INT8", 256, 4),
        ("MXNF4", 256, 4),
        ("BF16", 1, 60),
    ],
)
def test_experts_run_on_the_array(tmp_path, scheme, tokens, experts):
    """How many rows an expert gets is known only at run time. The CPU sorts
    the rows, but copies no matrix, nor blocks of rows."""
    chosen, features = 2, 64
    model = Experts(experts, features, 128, chosen)
    run = compile_model(model, (bf16(tokens, features),), tmp_path, scheme)
    sorted_rows = tokens * chosen * features * BF16.itemsize
    assert largest_copy(run) <= sorted_rows
    # The router and the two of the experts; of one token the vector unit's.
    assert len(gemms_on_the_array(run)) == (3 if tokens > 1 else 0)


@pytest.mark.parametrize("scheme", ["FP8", "MXINT8"])
def test_the_model_ci_quantizes_experts(tmp_path, monkeypatch, scheme):
    """With the CI's own flags, which for FP8 have a spec for gradients in
    inference too. Values in bf16 would be right as well: only the bytes that
    the kernels load tell, a half each."""

    def bytes_of_kernels(folder, scheme, **options):
        torch.manual_seed(0)
        model, inputs = Experts(4, 512, 512, 2), (bf16(64, 512),)
        config = accelerator(
            scheme,
            pe_array_size=(64, 64),
            scratchpad_word_bytes=64 if options else 128,
            **options,
        )
        run = compile_model(model, inputs, tmp_path / folder, scheme, config)
        return sum(kernel["dram_mb"] for kernel in run.kernels)

    in_bf16 = bytes_of_kernels("bf16", "BF16")
    flags = SCHEME_ARGS[scheme].format(block=64).split()
    args = add_quantization_args().parse_args(flags)
    quantizer = get_default_quantizer(
        input_activation=args.activation, weight=args.weight, error=args.error
    )
    monkeypatch.setattr(helpers, "quantizer_for", lambda *_: quantizer)
    dtypes = {"FP8": ("fp8_e4m3_ieee",), "MXINT8": ("int8",)}[scheme]
    quantized = bytes_of_kernels(scheme, scheme, matrix_input_dtypes=dtypes)
    assert quantized < 0.7 * in_bf16


def turned(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def test_kernels_read_a_picked_row_in_other_dims(tmp_path):
    """A decode step turns its key and its queries by one row of the rotary
    table, the key as a column. The kernels load it: the CPU copies nothing."""

    def f(x, position, cos, sin, down, up, out):
        cos, sin = cos.index_select(0, position), sin.index_select(0, position)
        key = turned((x @ down).view(1, 1, 1, 32), cos, sin)
        x = torch.softmax(key.view(1, 32) @ up, -1) @ out
        return key, turned(x.view(1, 1, 8, 32).transpose(1, 2), cos, sin)

    tables = (512, 16), (512, 16)
    model = Function(f, *tables, (320, 32), (32, 320), (320, 256))
    inputs = bf16(1, 320), torch.tensor([77])
    run = compile_model(model, inputs, tmp_path)
    assert host_copies(run) == {}


def test_picked_rows_are_computed_many_at_once(tmp_path):
    """The array takes 64 rows of an input together, so the CPU copies them
    ahead, not the kernel one by one."""

    def f(x, picked, weight):
        return x.index_select(0, picked) @ weight

    inputs = bf16(512, 256), torch.randperm(512)[:64]
    run = compile_model(Function(f, (256, 128)), inputs, tmp_path)
    ((_, copied),) = host_copies(run).values()
    assert copied == 64 * 256 * BF16.itemsize


@pytest.mark.parametrize("scheme", ["BF16", "MXFP4"])
def test_the_gradient_of_the_matrices_runs_on_a_unit(tmp_path, scheme):
    """It adds up the rows of each expert by themselves. A training step has
    its experts in bf16, whatever the scheme of its other GEMMs."""

    class Loss(Experts):
        def forward(self, x, target):
            return (super().forward(x) - target).square().mean()

    model = Loss(4, 64, 128, 2).requires_grad_()
    batch = bf16(256, 64), bf16(256, 64)
    program = lower_training_step(model, batch, scheme)
    run = compile_program(program, {GRADIENT: tmp_path})[GRADIENT]
    sorted_rows = 256 * 2 * 64 * BF16.itemsize
    assert largest_copy(run) <= sorted_rows


def test_a_kernel_loads_the_matrix_that_an_input_picks(tmp_path):
    """gr00t has a weight and a bias for each kind of robot. The kernel loads
    them out of the tables, from where they start, instead of a copy. The number
    counts from the end."""

    def f(x, kind, weights, biases):
        return F.relu(x @ weights[kind] + biases[kind][:, None])

    model = Function(f, (32, 128, 256), (32, 256))
    inputs = bf16(1, 40, 128), torch.tensor([-3])
    run = compile_model(model, inputs, tmp_path, "FP8")
    assert largest_copy(run) <= inputs[1].nbytes


BEHIND = {
    "a_pad_behind_its_rows": lambda x: F.pad(x, (0, 0, 0, 4)),
    "a_pad_ahead_of_it_turned": lambda x: F.pad(x.transpose(-1, -2), (4, 0)),
    "every_second_column": lambda x: x[:, :, 1::2],
}


@pytest.mark.parametrize("name", BEHIND)
def test_a_picked_matrix_ends_where_the_next_begins(name, tmp_path):
    """The kernel loads the matrix out of the stack of them itself. What
    pads it is not the next matrix of the stack."""

    def f(stack, at):
        return torch.exp(BEHIND[name](stack[at]))

    inputs = positive(8, 12, 32), torch.tensor([3])
    run = compile_model(f, inputs, tmp_path)
    assert run.ops == [["exp"]]
    assert largest_copy(run) <= inputs[1].nbytes


def test_a_pad_that_the_program_returns_reads_one_picked_matrix(tmp_path):
    """The kernel pads the matrix itself. The CPU does it once more for the
    result, so the picked matrix needs a buffer."""

    def f(stack, at):
        padded = F.pad(stack[at], (0, 0, 0, 4))
        return padded, torch.exp(padded)

    inputs = positive(8, 12, 32), torch.tensor([3])
    run = compile_model(f, inputs, tmp_path, priced=False)
    assert run.ops == [["exp"]]


def test_a_part_of_each_of_several_picked_matrices(tmp_path):
    """The window is one of each matrix, and leaves the stack whole."""
    weight = bf16(3, 32, 64)

    def f(stack, at):
        rows = stack.index_select(0, at)[:, 2:10]
        return F.pad(rows, (0, 0, 0, 4)) @ weight

    inputs = positive(8, 12, 32), torch.tensor([3, 0, 5])
    run = compile_model(f, inputs, tmp_path)
    assert host_copies(run) == {}


def test_rows_of_experts_lie_in_a_stack(tmp_path):
    """The rows are every second element of the stack that the program
    returns. The price of loading a block of them has to know it."""
    weight = bf16(2, 128, 128)

    def f(x, y, ends):
        rows = x + y
        stacked = torch.stack([x, rows], -1).flatten(-2)
        return stacked, torch._grouped_mm(rows, weight, offs=ends)

    ends = torch.tensor([3, 16], dtype=torch.int32)
    config = accelerator(None, scratchpad_size=1 << 15)
    inputs = bf16(16, 128), bf16(1, 128), ends
    compile_model(f, inputs, tmp_path, config=config)


def rows_by_experts(x, ends, weight):
    return torch._grouped_mm(x, weight, offs=ends)


def test_a_block_has_as_many_rows_as_an_expert_is_likely_to_fill(tmp_path):
    """Else one row at a time loads a matrix for each, and blocks of all rows
    compute those of the other experts as well."""
    rows, experts, width = 1024, 8, 256
    ends = torch.arange(1, experts + 1, dtype=torch.int32) * (rows // experts)

    def time_of(f, *shape):
        inputs = bf16(rows, width), ends
        run = compile_model(Function(f, shape), inputs, tmp_path, "BF16")
        return sum(kernel["pred_ms"] for kernel in run.kernels)

    of_one = time_of(lambda x, ends, weight: x @ weight, width, width)
    of_all = time_of(rows_by_experts, experts, width, width)
    assert of_all < 4 * of_one


def test_experts_with_few_rows_get_small_blocks(tmp_path):
    """64 experts share 256 rows. A block of 32 would hold four in the mean.
    Smaller ones are more, but those that hold no row do not run."""
    rows, experts, too_large = 256, 64, 32
    ends = torch.arange(1, experts + 1, dtype=torch.int32) * (rows // experts)
    model = Function(rows_by_experts, (experts, 256, 256))
    run = compile_model(model, (bf16(rows, 256), ends), tmp_path, "BF16")
    blocks = (rows - experts) // too_large + experts
    assert run.kernels[-1]["grid"][0] > blocks


class GemmsRun(TorchDispatchMode):
    """Counts the GEMMs that a compiled program computes, one a block."""

    count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += "matmul" in func.name()
        return func(*args, **(kwargs or {}))


# By case, how many of 512 rows each of four experts gets.
SPREADS = {
    "even": [128, 128, 128, 128],
    "all to the first": [512, 0, 0, 0],
    "all to the last": [0, 0, 0, 512],
    "no block is empty": [1, 1, 1, 509],
    "some without": [0, 300, 0, 212],
}


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
def test_blocks_without_rows_are_not_computed(tmp_path, scheme):
    """How the rows spread is known in a run only: one program is right for
    all spreads."""
    model = Function(rows_by_experts, (4, 64, 128)).to(BF16)
    offsets = [torch.tensor(n).cumsum(0).int() for n in SPREADS.values()]
    x = bf16(512, 64)
    expected = [model(x, ends).float() for ends in offsets]
    run = compile_model(model, (x, offsets[0]), tmp_path, scheme)
    most = run.kernels[-1]["grid"][0]
    for name, ends, want in zip(SPREADS, offsets, expected):
        with GemmsRun() as gemms:
            (got,) = as_tuple(run.graph_module(x, ends))
        # One row for each expert but the last makes the most blocks.
        assert (gemms.count < most) == (name != "no block is empty")
        error = (got.float() - want).square().mean().sqrt()
        assert error < 0.1 * want.std()
