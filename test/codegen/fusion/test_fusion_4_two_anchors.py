"""Pattern tests of kernel fusion: two anchors.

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

from fusion_record import (
    ALL,
    MATRIX_OPS,
    assert_pattern,
    grouping,
    kernel_of,
    ops_of_kind,
    stacked_kernels,
)
from pattern_templates import Case, Linears, Pointwise, bf16

WIDTH = 256
HEADS, TOKENS, HEAD_SIZE = 4, 128, 64
# Llama's q, k and v heads at ``WIDTH``: 4 query heads over 2 cached ones.
QKV_HEADS = (4, 2, 2)
# A prefill's tokens.
PREFILL_TOKENS = 64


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
    """R4.1: flash attention, causal, in bf16, is its own kernel with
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
    """R4.1: under MXNF4 with ``--bool_mask`` the causal mask table is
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


# The matrix op anchors and refuses a softmax or norm as its prologue.
NO_PROLOGUE = {
    "merged": None,
    "refused": ("membership", "never the prologue of a matrix op"),
}


@pytest.mark.parametrize(
    "case",
    [
        Case(
            "R4.2: softmax -> GEMM",
            lambda: Linears(
                [(WIDTH, WIDTH)], lambda q, l, x: l[0](torch.softmax(x, -1))
            ),
            lambda: (bf16(64, WIDTH),),
            expect=NO_PROLOGUE,
        ),
        Case(
            "R4.2: rms_norm -> GEMM (Llama's input norm)",
            lambda: Linears(
                [(WIDTH, WIDTH)],
                lambda q, l, x: l[0](F.rms_norm(x, (WIDTH,))),
            ),
            lambda: (bf16(64, WIDTH),),
            "NF4",
            expect=NO_PROLOGUE,
        ),
        Case(
            "R3.1: log_softmax",
            lambda: Pointwise(lambda q, a: torch.log_softmax(a, -1)),
            lambda: (bf16(64, WIDTH),),
            expect={"merged": ALL},
        ),
    ],
    ids=lambda c: c.test_id,
)
def test_softmax_or_norm_is_never_a_gemm_prologue(case, tmp_path):
    """R4.2: ``linear(softmax(x))`` or ``linear(rms_norm(x))``: both ops
    could anchor; the matrix op anchors and refuses the softmax or norm as
    its prologue (under MXNF4 the norm keeps the linear's input quantize,
    R2.9).  R3.1: with no matrix op, ``log_softmax`` is one kernel: the
    row reduction merges with the pointwise ops around it."""
    assert_pattern(case.run(tmp_path), **case.expect)


def qkv(q, linears, x):
    return tuple(linear(x) for linear in linears)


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
    assert stacked_kernels(run) == [kernel], grouping(run)
    assert_pattern(run, merged=None)


def test_qkv_heads_of_a_prefill_stack_by_dram(tmp_path):
    """R4.3 with Llama's head split, at 64 prefill tokens: each head of q,
    k and v is a strided window of the stacked tile.  Unpriced, a stack
    stands when it moves no more DRAM than its sides apart.  Stacked, one
    kernel reads the input once; apart, each GEMM reads the quantized input
    the quantize wrote, which moves more.  So q, k and v stack into one
    GEMM, one kernel with the input's quantize."""
    run = qkv_case("R4.3: q/k/v into heads, a prefill", PREFILL_TOKENS).run(
        tmp_path
    )
    (kernel,) = run.kernels
    assert stacked_kernels(run) == [kernel], grouping(run)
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
    stacked = stacked_kernels(run)
    assert len(stacked) == 1, f"gate/up not stacked: {grouping(run)}"
    (down,) = [op for op in ops_of_kind(run, *MATRIX_OPS) if kernel_of(run, op)]
    (silu,) = ops_of_kind(run, "silu")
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
    """R4.3: gate and up stack under a per-tensor scheme, and the stack
    takes a third linear of the same input too.  The input's quantize is
    in the stack's kernel, so no kernel writes the quantized input to
    DRAM: a stacked part reads its input in the stack's kernel."""
    case = Case(
        f"R4.3: stack beside a third linear, {scheme}",
        lambda: Linears([(64, 128)] * 3, glu_beside_a_third_linear),
        lambda: (bf16(64, 64),),
        scheme,
    )
    run = case.run(tmp_path)
    stacked = stacked_kernels(run)
    assert len(stacked) == 1, f"gate/up not stacked: {grouping(run)}"
    assert run.kernels == stacked, f"a kernel beside it: {grouping(run)}"
    alone = [op for op in ops_of_kind(run, *MATRIX_OPS) if kernel_of(run, op)]
    assert not alone, f"linears that are not in the stack: {alone}"
    assert_pattern(run, merged=["quantize_default", "silu", "mul"])


def test_gate_and_up_share_a_kernel_for_one_token(tmp_path):
    """R4.3c: one token in bf16: gate and up run on the vector unit, each a
    ``mul`` and a ``sum``, so nothing is stacked; one kernel loads their
    input once and runs both, the GLU's silu and its product."""
    case = Case(
        "R4.3c: gate and up, one token, bf16",
        lambda: Linears([(WIDTH, WIDTH)] * 2, glu),
        lambda: (bf16(1, WIDTH),),
    )
    run = case.run(tmp_path)
    assert not stacked_kernels(run), f"gate/up stacked: {grouping(run)}"
    assert len(ops_of_kind(run, "sum")) == 2, "precondition: two GEMVs"
    assert_pattern(run, merged=ALL)


def test_siblings_on_two_units_do_not_stack(tmp_path):
    """R4.3: of three sibling GEMVs, one left in bf16 runs on the
    vector unit, as a ``mul`` and a ``sum``, and the two MXNF4 ones on the
    matrix-vector unit: these two are stacked, the third has a pass of its
    own in their kernel."""
    case = Case(
        "R4.3: siblings on two units",
        lambda: Linears([(WIDTH, WIDTH)] * 3, qkv),
        lambda: (bf16(1, WIDTH),),
        "NF4",
        {"unquantized": ("linears.2",)},
    )
    run = case.run(tmp_path)
    (stack,) = stacked_kernels(run)
    passes = [(each["units"], each["ops"]) for each in stack["passes"]]
    (on_matrix_vector_unit,) = [ops for units, ops in passes if "mvm" in units]
    (total,) = ops_of_kind(run, "sum")
    assert total not in on_matrix_vector_unit, passes
    assert any(units == "vector" and total in ops for units, ops in passes)
    assert_pattern(run, merged=None)
