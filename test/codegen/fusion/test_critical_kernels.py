"""The kernels that take most of the time of the CI's programs, each with its
passes: which ops ride the matrix op, and which take a pass of their own."""

import torch
import torch.nn.functional as F
from fusion_record import (
    MATRIX_OPS,
    assert_pattern,
    host_copies,
    kernel_of,
    ops_of_kind,
    stacked_kernels,
)
from helpers import (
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
)

from voyager_compiler.program import GRADIENT, UPDATE

# The blocks that share a scale.
MXINT8_BLOCK, MXNF4_BLOCK = 16, 64
# A reduction that the small scratchpad cuts into rounds.
CUT_REDUCTION = 2048
SCORE_SCALE = 0.125
HEADS = 4


def cramped(scheme, scratchpad_size=SMALL_SCRATCHPAD_BYTES):
    """The scheme's build with a scratchpad on which its GEMMs are cut."""
    return accelerator(scheme, scratchpad_size=scratchpad_size)


# Linears


def test_linear_with_residual_relu_and_quantize(tmp_path):
    def body(linears, x, g, residual):
        return linears[1](F.relu(linears[0](x * g) + residual))

    model = Linears(body, [(128, 64), (64, 64)])
    inputs = bf16(32, 128), bf16(32, 128), bf16(32, 64)
    run = compile_model(model, inputs, tmp_path, "MXINT8", priced=False)
    assert_pattern(run, merged=None)
    assert run.passes("relu") == [
        "vector: mul quantize_mx_default",
        "matrix+vector: linears_0 add relu quantize_mx_default_1",
    ]


def test_o_proj_with_residual_norm_and_quantize(tmp_path):
    """The residual stream goes on, and its norm is quantized for the MLP."""

    def body(linears, x, residual):
        total = residual + linears[0](x)
        return total, linears[1](F.rms_norm(total, total.shape[-1:]))

    model = Linears(body, [(256, 128), (128, 64)])
    inputs = bf16(64, 256), bf16(64, 128)
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    assert_pattern(run, merged=None)
    assert run.passes("rms_norm") == [
        "vector: quantize_mx_default",
        "matrix+vector: linears_0 add",
        "vector: rms_norm quantize_mx_default_1",
    ]


def test_linear_in_rounds_with_quantizes(tmp_path):
    """The reduction is cut: only the last round has the whole sums."""

    def body(linears, x):
        return linears[1](linears[0](x))

    model = Linears(body, [(CUT_REDUCTION, 64), (64, 64)])
    inputs = (bf16(64, CUT_REDUCTION),)
    config = cramped("MXNF4")
    run = compile_model(model, inputs, tmp_path, "MXNF4", config, priced=False)
    assert_pattern(run, merged=None)
    assert run.passes("linears_0") == [
        "vector: quantize_mx_default",
        "matrix: linears_0 | first step",
        "matrix+vector: linears_0 | every step but the first and last",
        "matrix+vector: linears_0 quantize_mx_default_1 | last step",
    ]


def test_o_proj_of_one_token(tmp_path):
    """The matrix-vector unit, in rounds."""

    def body(linears, x, residual):
        y = linears[0](x) + residual
        return linears[1](F.rms_norm(y, y.shape[-1:]))

    model = Linears(body, [(CUT_REDUCTION, 256), (256, 64)])
    inputs = bf16(1, CUT_REDUCTION), bf16(1, 256)
    config = cramped("MXNF4")
    run = compile_model(model, inputs, tmp_path, "MXNF4", config, priced=False)
    assert_pattern(run, merged=None)
    assert run.passes("rms_norm") == [
        "vector: quantize_mx_default",
        "mvm+vector: linears_0 | first step",
        "mvm+vector: linears_0 | every step but the first and last",
        "mvm+vector: linears_0 add | last step",
        "vector: rms_norm quantize_mx_default_1 | last step",
    ]


def test_dot_product_in_rounds(tmp_path):
    """One token in bf16: the vector unit multiplies and sums. The residual and
    the norm take passes of their own behind the last round."""
    model = Layer(
        linear(CUT_REDUCTION, 256),
        lambda layer, x, r: F.layer_norm(layer(x) + r, r.shape[-1:]),
    )
    inputs = bf16(1, CUT_REDUCTION), bf16(1, 256)
    # Room for the norm's tiles too.
    config = cramped("BF16", 2 * SMALL_SCRATCHPAD_BYTES)
    run = compile_model(model, inputs, tmp_path, "BF16", config, priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: mul_tensor",
        "vector: add | last step",
        "vector: layer_norm | last step",
    ]


# Stacked linears


def test_qkv_stacked_into_heads(tmp_path):
    """Llama's: four heads of the query over two of the key and the value."""
    counts, size, tokens = (4, 2, 2), 64, 64

    def qkv(linears, x):
        return tuple(
            heads(linear(x), count) for linear, count in zip(linears, counts)
        )

    model = Linears(qkv, [(256, count * size) for count in counts])
    inputs = (bf16(1, tokens, 256),)
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    assert stacked_kernels(run) == run.kernels and len(run.kernels) == 1
    assert_pattern(run, merged=None)
    assert run.passes() == [
        "vector: quantize_mx_default | first step",
        "matrix: linears_0_stacked",
    ]
    # The stores make the heads, not the CPU.
    assert not host_copies(run)


def glu(linears, x):
    gate, up, down = linears
    return down(F.silu(gate(x)) * up(x))


def test_gate_and_up_by_turns(tmp_path):
    """The two weights take turns in blocks of a vector: ``silu`` and ``mul``
    see their 256 features as 16 of 16."""
    model = Linears(glu, [(256, 256)] * 3)
    inputs = (bf16(64, 256),)
    run = compile_model(model, inputs, tmp_path, "MXINT8", priced=False)
    (stack,) = stacked_kernels(run)
    (silu,) = ops_of_kind(run, "silu")
    (product,) = run.graph.readers(silu)
    (quantize,) = run.graph.readers(product)
    (down,) = [op for op in ops_of_kind(run, *MATRIX_OPS) if kernel_of(run, op)]
    assert kernel_of(run, silu) is stack
    assert kernel_of(run, down) is not stack
    assert_pattern(run, merged=[silu, product, quantize])
    assert "tensor<64x16x16xbf16>" in run.lines("aten.silu")[0]
    assert run.passes(silu)[-2:] == [
        "vector: silu | last step",
        "vector: mul quantize_mx_default_1 | last step",
    ]


# Attention


def test_eager_attention_scores(tmp_path):
    def scores(query, key, mask):
        found = query @ key.transpose(-1, -2) * SCORE_SCALE
        return torch.softmax(found + mask, -1)

    inputs = bf16(1, HEADS, 64, 64), bf16(1, HEADS, 64, 64), bf16(64, 64)
    run = compile_model(scores, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "matrix+vector: matmul mul add",
        "vector: softmax",
    ]


def test_scores_of_one_token(tmp_path):
    """A decode's, on the matrix-vector unit."""

    def scores(query, key, mask):
        return query @ key.transpose(-1, -2) * SCORE_SCALE + mask

    inputs = bf16(1, 1, 128), bf16(1, 256, 128), bf16(1, 256)
    run = compile_model(scores, inputs, tmp_path, "MXNF4", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: quantize_mx_default",
        "vector: quantize_mx_default_1",
        "mvm+vector: matmul_mx_default mul add",
    ]


def test_scores_of_repeated_key_heads(tmp_path):
    """Each key head serves four of the query: the load repeats it."""
    batch, key_heads, tokens, size = 1, 2, 64, 64

    def scores(query, key):
        repeated = key.unsqueeze(2).expand(batch, key_heads, 4, tokens, size)
        repeated = repeated.reshape(batch, 4 * key_heads, tokens, size)
        return query @ repeated.transpose(-1, -2) * SCORE_SCALE

    inputs = bf16(1, 8, tokens, size), bf16(1, key_heads, tokens, size)
    run = compile_model(scores, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, no_host_copy=True)
    assert run.passes() == ["matrix+vector: matmul mul"]


def test_flash_attention_with_an_int1_causal_mask(tmp_path):
    def attention(query, key, value):
        return F.relu(
            F.scaled_dot_product_attention(query, key, value, is_causal=True)
        )

    inputs = tuple(bf16(1, HEADS, 128, 64) for _ in range(3))
    run = compile_model(
        attention, inputs, tmp_path, "MXNF4", priced=False, bool_mask=True
    )
    assert_pattern(run, merged=None)
    (own,) = ops_of_kind(run, "sdpa_mx")
    assert kernel_of(run, own)["ops"] == [own]
    assert "%mask = voyager.alloc([1, 1, 128, 128], int1," in run.nest


def rotary(x, cos, sin):
    half = x.shape[-1] // 2
    turned = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + turned * sin


def test_rotary_with_quantize(tmp_path):
    """Its halves are whole blocks."""
    model = Linears(
        lambda linears, *inputs: linears[0](rotary(*inputs)), [(128, 64)]
    )
    inputs = tuple(bf16(64, 128) for _ in range(3))
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    assert_pattern(run, merged=None)
    assert run.passes("neg") == [
        "vector: mul",
        "vector: mul",
        "vector: neg mul_1 add quantize_mx_default",
        "vector: mul_1 add quantize_mx_default",
    ]


def test_rotary_behind_its_projection(tmp_path):
    """The halves of a head, 32 elements, are shorter than a vector."""
    model = Layer(
        linear(256, 256),
        lambda layer, x, *table: rotary(heads(layer(x), HEADS), *table),
    )
    inputs = bf16(1, 64, 256), bf16(1, 1, 64, 64), bf16(1, 1, 64, 64)
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    assert_pattern(run, merged=None)
    assert run.passes("neg") == [
        "vector: quantize_mx_default",
        "matrix: layer",
        "vector: mul",
        "vector: neg mul_1 add",
        "vector: mul",
        "vector: mul_1 add",
    ]


def test_v_proj_with_cache_and_quantize(tmp_path):
    """The store splits the heads for the cache, and the quantize reads them."""

    def body(linears, x, probabilities):
        value = heads(linears[0](x), 2)
        return value, probabilities @ value

    model = Linears(body, [(256, 128)])
    inputs = bf16(1, 64, 256), bf16(1, 2, 64, 64)
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    assert_pattern(run, merged=None)
    assert run.passes("linears_0") == [
        "vector: quantize_mx_default",
        "matrix: linears_0",
        "vector: quantize_mx_default_2",
    ]


# Norms


def test_norm_with_add_mul_and_quantize(tmp_path):
    def body(linears, x, residual, scale):
        return linears[0](F.layer_norm(x + residual, x.shape[-1:]) * scale)

    model = Linears(body, [(256, 64)])
    inputs = bf16(64, 256), bf16(64, 256), bf16(256)
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    assert_pattern(run, merged=None)
    assert run.passes("layer_norm") == [
        "vector: add",
        "vector: layer_norm",
        "vector: mul quantize_mx_default",
    ]


# Convs


def test_conv_with_relu_and_quantize(tmp_path):
    """Nothing stands ahead of a conv wider than 1 x 1: its windows reach over
    the edge of a tile."""
    model = torch.nn.Sequential(
        conv(16, 16, 3), torch.nn.ReLU(), conv(16, 16, 3)
    )
    inputs = (bf16(1, 16, 8, 8),)
    run = compile_model(model, inputs, tmp_path, "INT8", priced=False)
    refused = "membership", "a conv wider than one tap takes no prologue"
    assert_pattern(run, merged=None, refused=refused)
    assert run.passes("relu") == [
        "matrix+vector: _0 dequantize_default relu quantize_default_1"
    ]


class ResidualBlock(torch.nn.Module):
    """A ResNet's block, and the first conv of the next one."""

    def __init__(self):
        super().__init__()
        self.first, self.second, self.next = (conv(64, 64, 3) for _ in range(3))

    def forward(self, x):
        y = self.second(F.relu(self.first(x)))
        return self.next(F.relu(y + x))


def test_conv_with_residual(tmp_path):
    """The add goes to the second conv: there it saves a store."""
    inputs = (bf16(1, 64, 8, 8),)
    run = compile_model(
        ResidualBlock(), inputs, tmp_path, "MXNF4", residual=True, priced=False
    )
    assert_pattern(run, merged=None)
    assert run.passes("add") == [
        "matrix+vector: second_1 dequantize_default add relu_1 "
        "quantize_mx_default_2",
    ]


# Training


def test_linear_with_norm_statistics(tmp_path):
    """The mean of Llama's norm over each row goes with the linear ahead of
    it, and so does the rest of the norm, forward and backward."""

    class NormedLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.project = linear(256, 256)

        def forward(self, x, residual, target):
            total = residual + self.project(x)
            return (F.rms_norm(total, (256,)) * target).mean()

    batch = tuple(bf16(64, 256) for _ in range(3))
    program = lower_training_step(NormedLoss(), batch, "FP8")
    run = compile_program(program, {GRADIENT: tmp_path}, priced=False)[GRADIENT]
    (mean,) = [
        op for op in ops_of_kind(run, "mean") if run.graph.nodes[op].shape
    ]
    assert_pattern(run, merged=None)
    first = run.passes(mean).index(
        "matrix+vector: linear_default dequantize_default add"
    )
    assert run.passes(mean)[first + 1 : first + 7] == [
        "vector: pow_1 mean add_1 sqrt_default",
        "vector: reciprocal_default",
        "vector: mul mul_1 mean_1",
        "vector: mul_tensor_2 mul_tensor_3",
        "vector: mul_2 mul_3 sum_1 mul_5 mul_6 div_1",
        "vector: mul_2 mul_4",
    ]


def test_linear_with_the_amax_of_its_scale(tmp_path):
    """FP8's delayed scaling. Rows and features are cut, and the maximum is
    folded over the steps that bring new rows."""
    rows, side = 256, 512

    def body(linears, x):
        y = x * 2
        return linears[0](y), y.abs().amax()

    run = compile_model(
        Linears(body, [(side, side)]),
        (bf16(rows, side),),
        tmp_path,
        "BF16",
        cramped("BF16", 192 * 1024),
        priced=False,
    )
    (product,) = ops_of_kind(run, *MATRIX_OPS)
    kernel = kernel_of(run, product)
    tile_rows, tile_features = kernel["tile_sizes"]["out0"]
    assert tile_rows < rows and tile_features < side
    (absolute,), (amax,) = ops_of_kind(run, "abs"), ops_of_kind(run, "amax")
    assert_pattern(run, merged=(product, absolute, amax))
    assert run.passes(amax) == [
        "vector: mul",
        "matrix: linears_0 | first K step of each tile",
        "matrix+vector: linears_0 | every K step but the first of each tile",
        "vector: abs_1",
        "vector: - | last dims (0, 2) step of each tile",
    ]


def test_softmax_backward(tmp_path):
    def backward(y, gradient):
        return y * (gradient - (gradient * y).sum(-1, keepdim=True))

    inputs = torch.softmax(bf16(64, 256), -1), bf16(64, 256)
    run = compile_model(backward, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == ["vector: mul sum_1", "vector: sub mul_1"]


def test_softmax_backward_ahead_of_a_gemm(tmp_path):
    """The key's gradient, whose GEMM reads the softmax's as its weight."""

    def backward(query, gradient, y, sums):
        scores = (gradient * y - y * sums) * SCORE_SCALE
        return query.transpose(-2, -1) @ scores

    shape = 1, HEADS, 64, 64
    probabilities = torch.softmax(bf16(*shape), -1)
    inputs = bf16(*shape), bf16(*shape), probabilities, bf16(1, HEADS, 64, 1)
    run = compile_model(backward, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)
    assert run.passes() == [
        "vector: mul_1",
        "vector: mul sub mul_2",
        "matrix: matmul",
    ]


def test_an_optimizers_update(tmp_path):
    """AdamW's: one kernel makes both moments and the weight and loads the
    gradient, the moments and the weight once."""
    side = 256
    model = Linears(lambda linears, x: linears[0](x).mean(), [(side, side)])
    program = lower_training_step(model, (bf16(64, side),))
    run = compile_program(program, {UPDATE: tmp_path})[UPDATE]
    assert run.passes("sub_tensor") == [
        "vector: sub_tensor mul_tensor",
        "vector: add_tensor",
        "vector: mul_3 mul_6",
        "vector: mul_2 fma",
        "vector: sqrt_1 div_1",
        "vector: add_1",
        "vector: div_tensor",
        "vector: mul_1 add_tensor_1",
    ]
    loaded, stored = run.traffic["mul_1_fused"]
    assert (loaded, stored) == (4 * 2 * side * side, 3 * 2 * side * side)
