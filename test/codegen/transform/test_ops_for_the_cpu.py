"""What no unit computes becomes ops that one does, or runs on the CPU, with
right values."""

import re

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from fusion_record import host_copies
from helpers import (
    BF16,
    accelerator,
    bf16,
    compile_model,
    compile_program,
    positive,
    transform_and_compare,
)
from transformers import LlamaConfig, LlamaForCausalLM

from voyager_compiler import Program, causal_lm_stages
from voyager_compiler.backend.trainium import TRN2

ROWS, FEATURES = 8, 64
CONFIGS = {"Voyager": None, "Trainium": TRN2}


@pytest.fixture(params=CONFIGS)
def config(request):
    return CONFIGS[request.param]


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
    "norm, flag",
    [(F.batch_norm, "training"), (F.instance_norm, "use_input_stats")],
)
def test_a_norm_in_training_mode_moves_its_statistics(tmp_path, norm, flag):
    """It writes two running statistics, which PyTorch's schema of a batch norm
    does not say. ``compile_model`` compares what the inputs hold afterwards."""

    def model(x, mean, variance):
        return norm(x, mean, variance, **{flag: True}) * 2

    statistics = torch.zeros(64, dtype=BF16), torch.ones(64, dtype=BF16)
    inputs = bf16(4, 64, 16, 16) + 3, *statistics
    compile_model(model, inputs, tmp_path, on_cpu=["var_mean"])


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.div])
def test_a_number_can_come_first(tmp_path, op):
    """The ops of the units take a number in the second place alone."""
    x = bf16(FEATURES, FEATURES).abs() + 1
    run = compile_model(lambda x: op(3, x) * x, (x,), tmp_path)
    assert run.kernels


def test_pieces_without_elements_are_left_out(tmp_path):
    """PyTorch joins each matrix of a ``block_diag`` with zeros on both sides,
    and has none ahead of the first."""
    inputs = bf16(FEATURES, FEATURES), bf16(FEATURES, FEATURES)
    compile_model(lambda x, y: torch.block_diag(x, y) * 2, inputs, tmp_path)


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


def test_a_running_product_of_exponentials_is_a_gemm(tmp_path, config):
    """rwkv7's decay of each token since the start of its chunk, for 16 heads
    of 32 features: ``exp`` of a running sum, one GEMM by a triangle of ones."""

    def f(logs, x):
        return x * torch.cumprod(torch.exp(logs), 1)

    inputs = -positive(4, 64, 16, 32) / 8, bf16(4, 64, 16, 32)
    run = compile_model(f, inputs, tmp_path, config=config)
    assert run.ops == [["matmul_default", "cumprod", "mul"]]


def test_a_running_product_takes_a_step_for_each_doubling(tmp_path, config):
    """Of 33 numbers six, not a product of 33 for each."""

    def f(x):
        return torch.cumprod(x, 1)

    run = compile_model(f, (1 + bf16(4, 33, 64) / 8,), tmp_path, config=config)
    products = [op for kernel in run.ops for op in kernel]
    assert len(products) == 6


def test_a_loop_over_rows_writes_each_alone(tmp_path):
    """qwen3.5 fills a triangle row by row. A write of one row reads and stores
    no other."""

    def f(x):
        filled = torch.zeros_like(x)
        for row in range(1, 4):
            filled[..., row, :row] = x[..., row, :row] * 2
        return filled

    run = compile_model(f, (bf16(2, 8, 64, 64),), tmp_path)
    # Of 16 matrices 1, 2 and 3 elements, loaded and stored in 16 bits.
    assert run.dram_bytes == 16 * (1 + 2 + 3) * 2 * 2


MASK = torch.ones(64, 64).tril().bool()
SELECTS = {
    "one of two": lambda x, y: torch.where(MASK, x, y) + 1,
    "zeros": lambda x, y: x.tril(-1) * y,
    "minus infinity": lambda x, y: x.masked_fill(~MASK, -torch.inf).exp(),
    "a number": lambda x, y: torch.where(MASK, x, -2.5) * y,
}


@pytest.mark.parametrize("name", SELECTS)
def test_a_mask_that_the_model_holds_is_multiplied(tmp_path, name):
    """No fetch reads a mask, so it is a tensor of zeros and ones."""
    inputs = bf16(2, 8, 64, 64), bf16(2, 8, 64, 64)
    run = compile_model(SELECTS[name], inputs, tmp_path)
    assert host_copies(run) == {}
    assert len(run.kernels) == 1


def test_a_prompts_mask_and_rotary_are_constants(tmp_path):
    """A prompt starts at 0, so nothing of them is left to compute at run time.
    A call with other positions stops with a message."""
    sizes = dict(hidden_size=64, intermediate_size=64, vocab_size=128)
    heads = dict(num_attention_heads=2, num_key_value_heads=2)
    config = LlamaConfig(
        **sizes, **heads, num_hidden_layers=1, attn_implementation="eager"
    )
    model = LlamaForCausalLM(config).to(BF16).requires_grad_(False)
    stage = causal_lm_stages(model, max_prompt=64, cache_len=128)["prefill"]
    stage = replace(stage, args=tuple(stage.kwargs.values()), kwargs={})
    program = Program(model, None, {"prefill": stage}, config=accelerator(None))
    program.convert()
    transform_and_compare(program, keep_fp32=False)
    run = compile_program(program, {"prefill": tmp_path})["prefill"]
    names = ["cos", "sin", "le.Tensor", "where.self"]
    assert not any(run.lines(f"aten.{name}") for name in names)
    with pytest.raises(TypeError, match="not cache_position"):
        program.run("prefill", *stage.args, cache_position=torch.arange(8, 72))


@pytest.mark.parametrize("hides", ["later_keys", "a_padded_key_too"])
def test_a_causal_mask_that_the_model_holds_is_no_operand(hides, tmp_path):
    """It hides from each query the keys behind it, which the kernel then skips.
    One that hides another key as well stays an operand."""
    tokens = 256
    mask = torch.full((tokens, tokens), -torch.inf, dtype=BF16).triu(1)
    if hides == "a_padded_key_too":
        mask[2:, 1] = -torch.inf

    class HoldsMask(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mask", mask)

        def forward(self, *operands):
            return F.scaled_dot_product_attention(*operands, self.mask)

    operands = tuple(bf16(1, 2, tokens, 64) for _ in range(3))
    run = compile_model(HoldsMask(), operands, tmp_path, "BF16")
    (attention,) = run.lines("aten.scaled_dot_product_attention")
    assert ("is_causal=True" in attention) == (hides == "later_keys")


def _weigh_by_place(image):
    y, x = torch.meshgrid(
        torch.arange(64) * 0.7 + 100, torch.arange(200) * 0.7, indexing="ij"
    )
    place = y * 0.3 + x
    return image * (place - place.floor())


PLACES = {
    "a resize": lambda image: F.interpolate(image, (224, 224), mode="bicubic"),
    "a grid": _weigh_by_place,
}


@pytest.mark.parametrize("name", PLACES)
def test_a_constant_is_rounded_once(tmp_path, name):
    """A model computes places in an image in float32, which the accelerator
    does not have. In bfloat16 at each step they are off by over a pixel."""
    compile_model(PLACES[name], (bf16(1, 3, 64, 200),), tmp_path)


def test_the_patches_of_an_image_are_a_view(tmp_path, config):
    """A ViT cuts them out with two ``unfold``s. PyTorch tells of such a view
    how it lies in the memory of the model that was traced."""

    def f(image, weight):
        patches = image.unfold(2, 8, 8).unfold(3, 8, 8)
        return (
            patches.permute(0, 2, 3, 1, 4, 5).flatten(3).flatten(1, 2) @ weight
        )

    inputs = bf16(1, 3, 32, 32), bf16(192, 64)
    run = compile_model(f, inputs, tmp_path, config=config)
    assert len(run.kernels) == 1
    assert not run.lines("aten.index_select")


def test_windows_can_overlap(tmp_path, config):
    """They are picked by constant places. Windows side by side are a view, also
    if they leave a rest."""

    def f(x):
        return x.unfold(-1, 16, 8).sum(-1), x[:, :60].unfold(-1, 16, 16) * 2

    compile_model(f, (bf16(4, 64),), tmp_path, config=config)


def test_a_gemm_of_integers_is_the_cpus(tmp_path, config):
    """No array multiplies whole numbers, which are no codes either."""

    def f(x, y):
        return x @ y

    inputs = torch.randint(-99, 99, (16, 32)), torch.randint(-99, 99, (32, 8))
    on_cpu = ["matmul"] if config is None else []
    run = compile_model(f, inputs, tmp_path, config=config, on_cpu=on_cpu)
    assert run.ops == []


def test_a_mask_of_a_run_joins_the_attention(tmp_path):
    """The CPU makes numbers of the padding alone, 64 elements in two shapes,
    not of a mask of 64 by 64 or of the scores of eight heads."""

    def f(q, k, v, is_token):
        mask = is_token[:, None, :] & is_token[:, :, None] & MASK
        scores = torch.where(mask[:, None], q @ k.mT, -3e38)
        return scores.softmax(-1) @ v

    inputs = [bf16(1, 8, 64, 64) / 8 for _ in range(3)]
    is_token = torch.arange(64)[None] < 50
    run = compile_model(f, (*inputs, is_token), tmp_path, priced=False)
    casts = run.lines("aten._to_copy")
    assert len(run.on_cpu) == len(casts) == 2
    assert all("x64x64x" not in cast for cast in casts)
    assert any({"matmul", "softmax"} <= set(kernel) for kernel in run.ops)


def test_a_mask_of_every_element_stays_with_the_cpu(tmp_path):
    """To make numbers of it takes the CPU as long as the ``where``."""

    def f(x, y, mask):
        return torch.where(mask, x, y) * 2

    mask = torch.rand(8, 64, 64) > 0.5
    inputs = bf16(8, 64, 64), bf16(8, 64, 64), mask
    run = compile_model(f, inputs, tmp_path)
    assert run.on_cpu == {"where"}


def for_each_head(mask):
    """As ``MultiheadAttention`` repeats the padding of each batch."""
    return mask[:4, None].expand(4, 2, 64, 64).reshape(8, 64, 64)


MASKS = {
    "or, not": lambda x, y, m, n: torch.where(m | ~n, x, y),
    "repeated": lambda x, y, m, n: torch.where(for_each_head(m) & n, 2.0, x),
    "bools": lambda x, y, m, n: x.masked_fill(m * n, -1.0) * y,
    "minus infinity": lambda x, y, m, n: x.masked_fill(
        for_each_head(m), -torch.inf
    ).exp(),
}


@pytest.mark.parametrize("name", MASKS)
def test_a_mask_that_repeats_is_multiplied(tmp_path, name):
    """As one that the model holds. The CPU still makes the ``where`` of an
    infinite number, but of the size of its mask."""
    masks = torch.rand(8, 1, 64) > 0.5, torch.rand(1, 64, 64) > 0.5
    inputs = bf16(8, 64, 64), bf16(8, 64, 64), *masks
    run = compile_model(MASKS[name], inputs, tmp_path)
    assert not run.lines("aten.masked_fill.Scalar")
    selects = [line for line in run.fused.split("\n") if "aten.where." in line]
    assert len(selects) == (name == "minus infinity")
    assert all("<4x1x1x64x" in select for select in selects)


def test_upsampling_by_whole_numbers_repeats_pixels(tmp_path, config):
    """So it joins the conv ahead of it; the CPU does one by 1.5."""
    weight = bf16(64, 64, 3, 3) / 16

    def f(x):
        features = F.conv2d(x, weight, padding=1)
        doubled = F.interpolate(features, scale_factor=2.0) * 2
        return doubled, F.interpolate(x, scale_factor=1.5)

    run = compile_model(f, (bf16(1, 64, 16, 16),), tmp_path, config=config)
    assert len(run.lines("aten.upsample_nearest2d.vec")) == 1
    assert ["conv2d", "mul"] in run.ops


def test_the_patches_of_a_conv_are_a_view(tmp_path):
    """Its GEMM reads them where the image lies."""

    def f(image, weight):
        return F.conv2d(image, weight, stride=16).flatten(2).mT * 2

    inputs = bf16(1, 3, 64, 64), bf16(128, 3, 16, 16) / 16
    run = compile_model(f, inputs, tmp_path, im2col=True)
    assert run.on_cpu == set()
    assert host_copies(run) == {}


class Gradient(torch.nn.Module):
    """Keeps the gradient of an embedding, as a training step does."""

    def __init__(self):
        super().__init__()
        self.register_buffer("grad", torch.ones(512, 64, dtype=BF16))

    def forward(self, by_token, tokens):
        zeros = torch.zeros_like(self.grad)
        self.grad.copy_(zeros.index_put((tokens,), by_token, accumulate=True))
        return by_token * 2


def test_the_cpu_writes_a_gradient_where_it_is_kept(tmp_path):
    """The zeros once, and 32 rows added to them: no buffer is copied there."""
    inputs = bf16(32, 64), torch.randint(0, 512, (32,))
    run = compile_model(Gradient(), inputs, tmp_path)
    row = 64 * 2
    assert host_copies(run) == {
        "full_default": (0, 512 * row),
        "index_put": (32 * row + 32 * 8, 32 * row),
    }


@pytest.mark.parametrize("size, padding", [(3, 1), (2, 0)])
def test_the_first_largest_element_of_a_patch_gets_the_gradient(
    tmp_path, config, size, padding
):
    """Of eighths, many are the largest of their patch, and others lie close
    below it."""

    def f(x, grad):
        pool = size, 2, padding
        y, places = F.max_pool2d(x, *pool, return_indices=True)
        backward = torch.ops.aten.max_pool2d_with_indices_backward
        pairs = [[number] * 2 for number in (*pool, 1)]
        return y * 2, backward(grad, x, *pairs, False, places)

    inputs = bf16(1, 64, 16, 16).round() / 8, bf16(1, 64, 8, 8)
    run = compile_model(f, inputs, tmp_path, config=config)
    assert not run.lines("aten.scatter_add")
    if config is None:
        assert not run.on_cpu - {"im2col"}
