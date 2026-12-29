"""What export makes of a model (``export_utils.py``): a region under autocast
stays the model's own ops, and what the values of an input decide is settled by
the example, as a program has fixed shapes."""

import copy

import pytest
import torch
import torch.nn.functional as F
from fusion_record import host_copies, ops_of_kind
from helpers import (
    BF16,
    Layer,
    assert_graded,
    bf16,
    compile_model,
    compile_program,
    conv,
    heads,
    linear,
    lower_training_step,
)

from voyager_compiler.codegen.bufferize.kernel_check import ROUNDED_LIMIT
from voyager_compiler.program import GRADIENT

SIDE, TOKENS = 16, 256
ATTENTION = {"BF16": "scaled_dot_product_attention", "MXINT8": "sdpa_mx"}


class UnderAutocast(torch.nn.Module):
    """The loss of a linear behind a region with linears, a conv and an
    attention."""

    def __init__(self):
        super().__init__()
        self.linear, self.conv = linear(64, 32), conv(32, 64, 3)
        self.to_heads, self.head = linear(64, 64), linear(32, 32)

    def forward(self, x):
        with torch.autocast("cpu", BF16):
            image = self.linear(x).transpose(1, 2).unflatten(-1, (SIDE, SIDE))
            y = self.to_heads(self.conv(image).flatten(2).transpose(1, 2))
            y = heads(y, 2)
            y = F.scaled_dot_product_attention(y, y * 0.5, y * 2)
        return torch.mean(self.head(y) ** 2)


def test_a_region_under_autocast_has_the_gradients_of_the_model(tmp_path):
    """Compared with the model itself: where export cuts a gradient, the
    exported graph lacks it too."""
    model, batch = UnderAutocast().to(BF16), (bf16(1, TOKENS, 64),)
    eager = copy.deepcopy(model)
    eager(*batch).backward()
    program = lower_training_step(model, batch)
    compile_program(program, {GRADIENT: tmp_path})
    # The step takes the weights and the batch, and writes into the rest.
    inputs = program.stages[GRADIENT].args
    program.run(GRADIENT, *inputs)
    weights = dict(eager.named_parameters())
    gradients = inputs[len(weights) + len(batch) :]
    assert len(gradients) == len(weights), "a weight has no gradient"
    for (name, weight), got in zip(weights.items(), gradients):
        assert_graded(weight.grad, got, ROUNDED_LIMIT, name)


class ImageStep(torch.nn.Module):
    """The loss of an image network: the first conv reads the image, which
    takes no gradient, and none has a bias."""

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.norm = torch.nn.BatchNorm2d(64)
        self.by_channel = torch.nn.Conv2d(64, 64, 3, groups=64, bias=False)
        self.down = torch.nn.Conv2d(64, 32, 3, stride=2, bias=False)

    def forward(self, image, target):
        y = F.relu(self.norm(self.stem(image)))
        return torch.mean((self.down(self.by_channel(y)) - target) ** 2)


@pytest.mark.parametrize("scheme", ["BF16", "FP8", "MXFP4"])
def test_a_step_of_convs_has_the_gradients_of_the_model(tmp_path, scheme):
    """The matrix unit runs the dense convs of the forward and the one that the
    gradient of an input is, and the gradient of each weight as a GEMM over
    patches. No gradient of the image is computed."""
    batch = bf16(4, 3, 16, 16), bf16(4, 32, 6, 6)
    model = ImageStep().to(BF16)
    eager = copy.deepcopy(model)
    eager(*batch).backward()
    program = lower_training_step(model, batch, scheme)
    folders = {GRADIENT: tmp_path}
    run = compile_program(program, folders, on_cpu=["var_mean"])[GRADIENT]
    twin = "_mx" if scheme == "MXFP4" else ""
    assert len(run.lines(f"voyager.conv2d{twin}")) == 3
    # That of the conv by channel has one row for each group.
    assert len(run.lines(f"voyager.matmul{twin}")) == 2
    assert not run.lines("aten.convolution_backward")
    if scheme != "BF16":
        # The model itself does not quantize.
        return
    graph, inputs = program.graphs[GRADIENT], program.stages[GRADIENT].args
    program.run(GRADIENT, *inputs)
    names = [node.name for node in graph.graph.find_nodes(op="placeholder")]
    held = dict(zip(names, inputs))
    wanted = {f"{n}_grad": w.grad for n, w in eager.named_parameters()}
    wanted.update(eager.named_buffers())
    for name, want in wanted.items():
        got = held[name.replace(".", "_")]
        assert_graded(want, got, ROUNDED_LIMIT, name)


def test_a_step_of_a_conv_of_groups_is_quantized(tmp_path):
    """The step computes the scale of a group's patches behind the op that they
    come from, and quantizes them there: both move ahead of the views between.
    """
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 32, 3, bias=False),
        torch.nn.Conv2d(32, 32, 3, groups=4, bias=False),
    )
    step = Layer(model, lambda layers, x: torch.mean(layers(x) ** 2))
    program = lower_training_step(step, (bf16(1, 3, 16, 16),), "FP8")
    run = compile_program(program, {GRADIENT: tmp_path})[GRADIENT]
    # The conv of groups with its two gradients, and that of the first weight.
    assert len(run.lines("voyager.matmul")) == 4


class AttentionStep(torch.nn.Module):
    """The loss of an attention whose key heads serve two query heads each."""

    def __init__(self):
        super().__init__()
        self.query, self.keys = linear(64, 64), linear(64, 32)
        self.head = linear(64, 64)

    def forward(self, x, target, mask=None):
        q, k = heads(self.query(x), 4), heads(self.keys(x), 2)
        k = k.repeat_interleave(2, 1)
        y = F.scaled_dot_product_attention(
            q, k, k * 0.5, attn_mask=mask, is_causal=mask is None
        )
        y = self.head(y.transpose(1, 2).flatten(2))
        return torch.mean((y - target) ** 2)


@pytest.mark.parametrize("hides", ["later keys", "a whole row"])
def test_a_step_of_an_attention_has_the_gradients_of_the_model(tmp_path, hides):
    """The matrix unit runs the GEMMs of both passes, and the backward reads the
    scores of the forward. A row that sees no key has scores of 0."""
    batch = [bf16(1, 32, 64), bf16(1, 32, 64)]
    if hides == "a whole row":
        batch.append(torch.zeros(1, 1, 32, 32, dtype=BF16))
        batch[-1][..., 5, :] = float("-inf")
    model = AttentionStep().to(BF16)
    eager = copy.deepcopy(model)
    eager(*batch).backward()
    program = lower_training_step(model, tuple(batch))
    folders = {GRADIENT: tmp_path}
    run = compile_program(program, folders, check_kernels=True)[GRADIENT]
    assert not run.lines("aten.bmm")
    assert len(run.lines("aten.softmax.int")) == 1
    inputs = program.stages[GRADIENT].args
    program.run(GRADIENT, *inputs)
    weights = dict(eager.named_parameters())
    gradients = inputs[len(weights) + len(batch) :]
    for (name, weight), got in zip(weights.items(), gradients, strict=True):
        assert_graded(weight.grad, got, ROUNDED_LIMIT, name)


@pytest.mark.parametrize("scheme", list(ATTENTION))
def test_an_attention_under_autocast_stays_whole(tmp_path, scheme):
    """Behind it stands the ``view`` of a vision tower, which is legal for the
    memory layout of the attention's result only."""

    def f(x):
        with torch.autocast("cpu", BF16):
            y = heads(x, 2)
            y = F.scaled_dot_product_attention(y, y * 0.5, y * 2)
            return y.transpose(1, 2).view(1, TOKENS, 128)

    run = compile_model(f, (bf16(1, TOKENS, 128),), tmp_path, scheme)
    # Taken apart it would be two matmuls and a softmax.
    (attention,) = ops_of_kind(run, ATTENTION[scheme])
    assert [attention] in [kernel["ops"] for kernel in run.kernels]


class ByValues(torch.nn.Module):
    """Adds features to the tokens that are an image's, scales by the entry of
    a table at a step, and cuts the rows by lengths that it stores."""

    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.linspace(0.5, 1, 8))
        self.register_buffer("lengths", torch.tensor([64, 192]))

    def forward(self, x, ids, features, step):
        is_image = ids == 7
        y = x.clone()
        y[is_image] = y[is_image] + features
        y = y / self.table[step]
        ahead, behind = torch.split(y, self.lengths.tolist(), 1)
        return torch.cat([torch.relu(ahead), behind * 2], 1)


def test_what_values_decide_is_settled_by_the_example(tmp_path, caplog):
    """The program holds for other places of as many image tokens and for any
    step; a warning names the input that decides the number."""
    first, other = torch.zeros(2, 1, TOKENS, dtype=torch.long)
    first[:, 5:37], other[:, 100:164:2] = 7, 7
    x, features = bf16(1, TOKENS, 64), bf16(32, 64)
    inputs = x, first, features, torch.tensor(3)
    model = ByValues()
    # The CPU looks up the places of the image tokens.
    options = dict(on_cpu=["nonzero_static"])
    run = compile_model(model, inputs, tmp_path, "BF16", **options)
    assert "the values of ids decide how many rows" in caplog.text
    inputs = x, other, features, torch.tensor(6)
    got = run.graph_module(*inputs)
    assert_graded(model(*inputs), got, ROUNDED_LIMIT, "other values")


# By what the kernel does in time: the conv, the image, and what becomes of it.
CONVS = {
    "one frame behind padding": (
        torch.nn.Sequential(
            torch.nn.ConstantPad3d((1, 1, 1, 1, 2, 0), 0.0),
            torch.nn.Conv3d(64, 64, 3),
        ),
        (1, 64, 1, 16, 16),
        {"voyager.conv2d": 1},
    ),
    "all frames in one step": (
        torch.nn.Conv3d(32, 64, (2, 3, 3), padding=(0, 1, 1)),
        (1, 32, 2, 16, 16),
        {"voyager.conv2d": 1},
    ),
    "a sum over three frames": (
        torch.nn.Conv3d(64, 64, 3, padding=1),
        (1, 64, 4, 16, 16),
        {"voyager.conv2d": 3},
    ),
    "patches": (
        torch.nn.Conv3d(3, 64, (2, 8, 8), (2, 8, 8)),
        (1, 3, 4, 32, 32),
        {"voyager.matmul": 1},
    ),
    "a patch for each pixel": (
        torch.nn.ConvTranspose2d(64, 32, 2, 2),
        (1, 64, 16, 16),
        {"voyager.conv2d": 1},
    ),
    "patches that overlap": (
        torch.nn.ConvTranspose2d(64, 32, 4, 2, 1),
        (1, 64, 16, 16),
        {"voyager.conv2d": 1},
    ),
    "several groups": (
        torch.nn.Conv2d(64, 128, 3, groups=4),
        (1, 64, 16, 16),
        {"voyager.matmul": 1},
    ),
}


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
@pytest.mark.parametrize("kind", list(CONVS))
def test_a_conv_over_time_runs_on_the_matrix_unit(tmp_path, kind, scheme):
    """As convs of frames or as a GEMM, and so do a transposed conv and one of
    several groups. The CPU would run them as they are."""
    model, shape, wanted = CONVS[kind]
    run = compile_model(copy.deepcopy(model), (bf16(*shape),), tmp_path, scheme)
    assert not run.lines("aten.convolution")
    twin = "_mx" if scheme == "MXINT8" else ""
    for op, count in wanted.items():
        assert len(run.lines(op + twin)) == count
    if kind == "one frame behind padding":
        # The taps that meet only padding are left out, and so is the padding.
        assert not host_copies(run)


# What PyTorch also takes without a batch, and the op of the unit that runs it.
OVER_ONE_IMAGE = {
    "conv2d": (torch.nn.Conv2d(64, 64, 3, padding=1), "conv2d"),
    "conv1d": (
        torch.nn.Sequential(
            torch.nn.Flatten(1), torch.nn.Conv1d(64, 64, 3, padding=1)
        ),
        "conv2d",
    ),
    "max_pool2d": (torch.nn.MaxPool2d(2), "max_pool2d"),
    "avg_pool2d": (torch.nn.AvgPool2d(2), "avg_pool2d"),
    "adaptive_avg_pool2d": (
        torch.nn.AdaptiveAvgPool2d(1),
        "adaptive_avg_pool2d",
    ),
}


@pytest.mark.parametrize("kind", list(OVER_ONE_IMAGE))
def test_an_image_needs_no_batch(tmp_path, kind):
    """The units read ``[batch, channels, *]`` alone: one image is a batch of
    one."""
    model, op = OVER_ONE_IMAGE[kind]
    model = copy.deepcopy(model)
    run = compile_model(model, (bf16(64, 16, 16),), tmp_path, "BF16")
    assert run.lines(f"voyager.{op}")


# Over the tokens: a conv, and the op that each scheme makes of it.
OVER_TOKENS = {
    "dense": (
        torch.nn.Conv1d(64, 64, 3, padding=1),
        {"BF16": "voyager.conv2d", "MXINT8": "voyager.conv2d_mx"},
    ),
    "every second token": (
        torch.nn.Conv1d(64, 64, 3, 2, 1),
        {"BF16": "voyager.matmul", "MXINT8": "voyager.matmul_mx"},
    ),
    "causal, by channel": (
        torch.nn.Conv1d(64, 64, 4, padding=3, groups=64),
        {"BF16": "voyager.dw_conv2d", "MXINT8": "aten.mul.Tensor"},
    ),
}


class OverTokens(torch.nn.Module):
    """A conv over ``[batch, tokens, channels]``, which gives no more tokens
    than it reads."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x):
        y = self.conv(x.transpose(1, 2))[..., : x.shape[1]]
        return y.transpose(1, 2)


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
@pytest.mark.parametrize("kind", list(OVER_TOKENS))
def test_a_conv_over_tokens_runs_on_a_unit(tmp_path, kind, scheme):
    """The array runs no window of one row that steps by two: a GEMM does, with
    a row for each window. The depthwise unit takes the dtypes of the array, and
    a conv by channel is not quantized: the vector unit adds up its steps."""
    conv, ops = OVER_TOKENS[kind]
    model = OverTokens(copy.deepcopy(conv))
    run = compile_model(model, (bf16(1, 128, 64),), tmp_path, scheme)
    assert run.lines(ops[scheme])
    assert not run.lines("aten.conv1d")
    if kind == "causal, by channel":
        # Its padding is no copy of the tokens.
        assert not host_copies(run)


@pytest.mark.parametrize("form", ["plain", "causal", "masked", "grouped"])
def test_a_scheme_of_matmuls_quantizes_a_fused_attention(tmp_path, form):
    """It is written as its products and the softmax ahead of the quantizer: the
    query, the key, the value and the probabilities have a scale each. The
    numerics checks start behind that, so this compares with the model."""

    def attend(query, key, value, mask=None):
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            mask,
            is_causal=form == "causal",
            enable_gqa=form == "grouped",
        )

    key_heads = 2 if form == "grouped" else 4
    inputs = [bf16(1, count, TOKENS, 128) for count in (4, *[key_heads] * 2)]
    if form == "masked":
        later = torch.full((TOKENS, TOKENS), -torch.inf, dtype=BF16)
        inputs.append(later.triu(1)[None, None])
    run = compile_model(attend, tuple(inputs), tmp_path, "FP8")
    assert len(run.lines("voyager.matmul")) == 2
    assert len(run.lines("quantized_ops.quantize")) == 4
    want, got = attend(*inputs).float(), run.graph_module(*inputs).float()
    assert (got - want).norm() < 0.2 * want.norm()
