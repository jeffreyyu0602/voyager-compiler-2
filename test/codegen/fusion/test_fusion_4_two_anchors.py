"""Pattern tests, category 4 of README.md: two anchors.

One matrix op per kernel (R4.1), flash attention a kernel of its own, no
softmax or norm as a matrix op's prologue (R4.2), and sibling linears
stacked into one GEMM (R4.3).
Each test compiles end to end with ``benchmark_fusion`` off (merges
decided by legality and DRAM saving, no pricing) and checks numerics, the
final grouping (every candidate merge made or refused for legality,
none for cost) and each kernel's DRAM bytes against the tensor sizes
(``fusion_record.assert_pattern``).

    python -m pytest test/codegen/fusion/test_fusion_4_two_anchors.py
"""

import pytest
import torch
import torch.nn.functional as F

from fusion_common import grouping
from fusion_record import assert_pattern, kernel_of, refusals
from pattern_templates import Case, Linears, Pointwise, bf16

WIDTH = 256
HEADS, TOKENS, HEAD_SIZE = 4, 128, 64
# Llama's q, k and v heads at ``WIDTH``: 4 query heads over 2 cached ones.
QKV_HEADS = (4, 2, 2)
# A prefill's tokens.
PREFILL_TOKENS = 64


def matrix_ops(run):
    """The graph's matrix-class ops."""
    return [
        n
        for n, v in run.graph.nodes.items()
        if v.op in ("linear", "matmul", "linear_mx", "matmul_mx")
    ]


def test_chained_gemms_are_two_kernels(tmp_path):
    """R4.1: ``(x @ w1) @ w2``: one matrix op per kernel, refused by
    membership ("two matrix ops")."""
    case = Case(
        "R4.1: chained GEMMs",
        lambda: Linears(
            [(WIDTH, WIDTH), (WIDTH, WIDTH)],
            lambda q, l, x: l[1](F.relu(l[0](x))),
        ),
        lambda: (bf16(64, WIDTH),),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("membership", "two matrix ops"),
    )


def attention(q, query, key, value):
    """``relu(sdpa(q, k, v))``, causal."""
    out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
    return F.relu(out)


def attention_inputs():
    return tuple(bf16(1, HEADS, TOKENS, HEAD_SIZE) for _ in range(3))


def check_flash_attention_alone(run):
    """The attention op is a kernel of its own: nothing else joins it."""
    attention_ops = [
        n
        for n, v in run.graph.nodes.items()
        if "attention" in v.op or v.op.startswith("sdpa")
    ]
    assert attention_ops, "no flash attention in the graph"
    for op in attention_ops:
        kernel = kernel_of(run, op)
        assert kernel is not None, f"no kernel holds {op}"
        assert kernel["ops"] == [op], f"{op} shares a kernel: {kernel}"


def test_flash_attention_is_a_kernel_of_its_own_bf16(tmp_path):
    """R4.1 (J3): flash attention, causal, in bf16, is its own kernel with
    its own search; the relu after it joins nothing of it."""
    case = Case(
        "R4.1: flash attention in bf16",
        lambda: Pointwise(attention),
        attention_inputs,
    )
    run = case.run(tmp_path)
    check_flash_attention_alone(run)
    assert_pattern(run, merged=None)


def test_flash_attention_with_an_int1_causal_mask(tmp_path):
    """R4.1 (J3): under MXNF4 with ``--bool_mask`` the causal mask table is
    read as int1; the attention stays a kernel of its own."""
    case = Case(
        "R4.1: flash attention, causal int1 mask",
        lambda: Pointwise(attention),
        attention_inputs,
        "NF4",
        {"compile_options": {"bool_mask": True}},
    )
    run = case.run(tmp_path)
    check_flash_attention_alone(run)
    assert_pattern(run, merged=None)


@pytest.mark.parametrize(
    "case",
    [
        Case(
            "R4.2: softmax -> GEMM",
            lambda: Linears(
                [(WIDTH, WIDTH)], lambda q, l, x: l[0](torch.softmax(x, -1))
            ),
            lambda: (bf16(64, WIDTH),),
        ),
        Case(
            "R4.2: rms_norm -> GEMM (Llama's input norm)",
            lambda: Linears(
                [(WIDTH, WIDTH)],
                lambda q, l, x: l[0](F.rms_norm(x, (WIDTH,))),
            ),
            lambda: (bf16(64, WIDTH),),
            "NF4",
        ),
    ],
    ids=lambda c: c.test_id,
)
def test_softmax_or_norm_is_never_a_gemm_prologue(case, tmp_path):
    """R4.2: ``linear(softmax(x))`` or ``linear(rms_norm(x))``: both ops
    could anchor; the matrix op anchors and refuses the softmax or norm as
    its prologue (under MXNF4 the norm keeps the linear's input quantize,
    R2.9)."""
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("membership", "never the prologue of a matrix op"),
    )


def qkv(q, linears, x):
    return tuple(linear(x) for linear in linears)


def test_qkv_stack_contiguously_in_decode(tmp_path):
    """R4.3: q, k and v of one decode token read one activation the
    same way with one weight dtype: stacked contiguously into one GEMM."""
    case = Case(
        "R4.3: q/k/v contiguous stack",
        lambda: Linears([(WIDTH, WIDTH)] * 3, qkv),
        lambda: (bf16(1, WIDTH),),
        "NF4",
    )
    run = case.run(tmp_path)
    stacked = [
        k for k in run.kernels if any("stacked" in op for op in k["ops"])
    ]
    unstacked = [op for op in matrix_ops(run) if kernel_of(run, op)]
    assert (
        len(stacked) == 1 and not unstacked
    ), f"q/k/v not stacked into one GEMM: {[k['ops'] for k in run.kernels]}"
    assert_pattern(run, merged=None)


def qkv_into_heads(q, linears, x):
    """Llama's q, k and v of ``x [1, tokens, WIDTH]``, each split into its
    heads of ``HEAD_SIZE`` and transposed to ``[1, heads, tokens,
    HEAD_SIZE]``."""
    tokens = x.shape[1]
    return tuple(
        linear(x).view(1, tokens, heads, HEAD_SIZE).transpose(1, 2)
        for linear, heads in zip(linears, QKV_HEADS)
    )


def qkv_case(rule, tokens):
    """Llama's q, k and v into heads under MXNF4, at ``tokens`` tokens."""
    return Case(
        rule,
        lambda: Linears(
            [(WIDTH, heads * HEAD_SIZE) for heads in QKV_HEADS],
            qkv_into_heads,
        ),
        lambda: (bf16(1, tokens, WIDTH),),
        "NF4",
    )


def test_qkv_heads_of_one_token_are_stored_from_the_stacked_tile(tmp_path):
    """R4.3 with Llama's head split, at one decode token: each head
    transpose moves only dims of one element, so q, k and v are each one
    contiguous run of the stacked tile.  The three stack into one GEMM,
    and it and the input's quantize are the one kernel."""
    run = qkv_case("R4.3: q/k/v into heads, one token", 1).run(tmp_path)
    (kernel,) = run.kernels
    assert any("stacked" in op for op in kernel["ops"]), grouping(run)
    assert_pattern(run, merged=None)


def test_qkv_heads_of_a_prefill_stack_by_dram(tmp_path):
    """R4.3 with Llama's head split, at 64 prefill tokens: each head of q,
    k and v is a strided window of the stacked tile, so the stacked kernel
    puts each part in head order with a vector permute pass on fetch 0
    (Voyager README, Operands, fetches and the store).  Unpriced, a stack
    stands when it moves no more DRAM than its sides apart.  Stacked, one
    kernel reads the input once; apart, each GEMM reads the quantized input
    the quantize wrote, which moves more.  So q, k and v stack into one
    GEMM, one kernel with the input's quantize."""
    run = qkv_case("R4.3: q/k/v into heads, a prefill", PREFILL_TOKENS).run(
        tmp_path
    )
    (kernel,) = run.kernels
    assert any("stacked" in op for op in kernel["ops"]), grouping(run)
    assert_pattern(run, merged=None)


def glu(q, linears, x):
    gate, up = linears
    return F.silu(gate(x)) * up(x)


def glu_mlp(q, linears, x):
    """Llama's MLP: ``down(silu(gate(x)) * up(x))``."""
    gate, up, down = linears
    return down(F.silu(gate(x)) * up(x))


def test_gate_up_stack_interleaved(tmp_path):
    """R4.3: gate and up read one activation the same way, with one weight
    dtype, and combine elementwise, so they stack interleaved in blocks of
    the vector lanes. The stack is legal and fits, so with no cost check
    it is made: one GEMM over stacked weights, whose kernel also runs the
    GLU -- the silu, the product and down's input quantize (R2.4).  The
    down projection is a kernel of its own (R4.1)."""
    case = Case(
        "R4.3: gate/up interleaved, with the GLU",
        lambda: Linears([(WIDTH, WIDTH)] * 3, glu_mlp),
        lambda: (bf16(64, WIDTH),),
        "MI8",
    )
    run = case.run(tmp_path)
    stacked = [
        k for k in run.kernels if any("stacked" in op for op in k["ops"])
    ]
    assert len(stacked) == 1, f"gate/up not stacked: {grouping(run)}"
    (down,) = [op for op in matrix_ops(run) if kernel_of(run, op)]
    (silu,) = [n for n, v in run.graph.nodes.items() if v.op == "silu"]
    (product,) = run.graph.readers(silu)
    (quantize,) = run.graph.readers(product)
    assert kernel_of(run, silu) is stacked[0], grouping(run)
    assert kernel_of(run, down) is not stacked[0], grouping(run)
    assert_pattern(run, merged=[silu, product, quantize])


def glu_beside_a_third_linear(q, linears, x):
    """``silu(gate(x)) * up(x)`` and a third linear of ``x``."""
    gate, up, other = linears
    return F.silu(gate(x)) * up(x), other(x)


@pytest.mark.parametrize("scheme", ["I8", "E4"])
def test_stack_reading_a_per_tensor_quantized_input(tmp_path, scheme):
    """R4.3: gate and up stack under a per-tensor scheme, and a third
    linear of the same input stays a kernel of its own.  The input's
    quantize is copied into the stack's kernel and stays in the third
    linear's, so no kernel writes the quantized input to DRAM: a stacked
    part reads its input in the stack's kernel."""
    case = Case(
        f"R4.3: stack beside a third linear, {scheme}",
        lambda: Linears([(64, 128)] * 3, glu_beside_a_third_linear),
        lambda: (bf16(64, 64),),
        scheme,
    )
    run = case.run(tmp_path)
    stacked = [
        k for k in run.kernels if any("stacked" in op for op in k["ops"])
    ]
    assert len(stacked) == 1, f"gate/up not stacked: {grouping(run)}"
    (other,) = [op for op in matrix_ops(run) if kernel_of(run, op)]
    assert kernel_of(run, other) is not stacked[0], grouping(run)
    assert_pattern(run, merged=None)


def test_gate_up_stack_for_one_token(tmp_path):
    """R4.3c: one token in bf16: gate and up are GEMVs on the vector unit,
    which stack like any legal merge; the stacked GEMV's kernel runs the
    GLU's silu and product."""
    case = Case(
        "R4.3c: gate/up stack, one token, bf16",
        lambda: Linears([(WIDTH, WIDTH)] * 2, glu),
        lambda: (bf16(1, WIDTH),),
    )
    run = case.run(tmp_path)
    stacked = [
        k for k in run.kernels if any("stacked" in op for op in k["ops"])
    ]
    assert len(stacked) == 1, f"gate/up not stacked: {grouping(run)}"
    (silu,) = [n for n, v in run.graph.nodes.items() if v.op == "silu"]
    (product,) = run.graph.readers(silu)
    assert kernel_of(run, silu) is stacked[0], grouping(run)
    assert_pattern(run, merged=[silu, product])


def test_siblings_of_two_weight_dtypes_refused_naming_it(tmp_path):
    """R4.3: of three sibling GEMVs, one left in bf16 runs on the
    vector unit and the two MXNF4 ones on the matrix-vector unit; GEMVs on
    two units do not stack, and the refusal names both units."""
    case = Case(
        "R4.3: siblings on two units",
        lambda: Linears([(WIDTH, WIDTH)] * 3, qkv),
        lambda: (bf16(1, WIDTH),),
        "NF4",
        {"unquantized": ("linears.2",)},
    )
    run = case.run(tmp_path)
    named = [
        entry
        for entry in refusals(run, "membership", "on two units")
        if "on the vector unit" in entry[4] and "on the mvm unit" in entry[4]
    ]
    assert named, (
        "no refusal names the two units: "
        f"{[entry[3:] for entry in refusals(run)]}"
    )
    assert_pattern(run, merged=None)
