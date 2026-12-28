"""Pattern tests of kernel fusion: the merge machinery.

Candidates (CPU-routed ops join nothing, R7.1), no cycle (R7.3), no
group-size cap but the 31 sync counters (R7.4), settling a group that
fails fit at the end (R7.5) and a tiling the cost model cannot price left
out of the search (R7.7, priced). The order merges are tried in (R7.2) is
a speed test's, and the unpriced DRAM refusal (R7.6) is checked with the
qmx tile (``test_fusion_2_anchor.py``). The cost check is the speed
tests' (``test_fusion_8_speed.py``).
Each test compiles end to end with ``benchmark_fusion`` off (merges
decided by legality and DRAM saving, no pricing) and checks numerics, the
final grouping (every candidate merge made or refused for legality,
none for cost) and each kernel's DRAM bytes against the tensor sizes
(``fusion_record.assert_pattern``).

    python -m pytest test/codegen/fusion/test_fusion_7_merge.py
"""

import pytest
import torch
import torch.nn.functional as F

from fusion_common import compile_and_read
from fusion_record import (
    ALL,
    assert_pattern,
    grouping,
    kernel_of,
)
from pattern_templates import (
    SCHEMES,
    SMALL_SCRATCHPAD_BYTES,
    Case,
    Linears,
    Pointwise,
    accelerator,
    bf16,
)

ROWS, WIDTH = 64, 256
# A row the reducer cannot sum in one pass at 64 lanes (> 1023 vectors).
LONG_ROW = 64 * 1024


def x():
    return (bf16(ROWS, WIDTH),)


CPU_OPS = [
    ("sin", 1, lambda q, a: torch.exp(torch.sin(F.relu(a)))),
    (
        "where",
        2,
        lambda q, a, b: torch.exp(torch.where(a > 0, a, b) * 0.5),
    ),
    (
        "floor_divide",
        1,
        lambda q, a: torch.exp(torch.floor_divide(F.relu(a), 3.0)),
    ),
    ("sqrt", 1, lambda q, a: torch.exp(torch.sqrt(F.relu(a)))),
]


@pytest.mark.parametrize(
    "op,arity,body", CPU_OPS, ids=[op for op, _, _ in CPU_OPS]
)
def test_cpu_routed_op_joins_nothing(op, arity, body, tmp_path):
    """R7.1: an op with no op code (sin, a compare's where, floor
    div, elementwise sqrt) runs on the CPU between the kernels around it
    and joins no kernel."""
    case = Case(
        f"R7.1: {op} on the CPU",
        lambda: Pointwise(body),
        lambda: tuple(bf16(ROWS, WIDTH) for _ in range(arity)),
    )
    run = case.run(tmp_path)
    # Lowering may respell the op (floor_divide as a rounding div); the
    # node keeps its name.
    routed = [
        n
        for n, v in run.graph.nodes.items()
        if v.op.strip("_") == op or n.startswith(op)
    ]
    assert routed, f"no {op} in the graph"
    assert all(
        kernel_of(run, r) is None for r in routed
    ), f"{op} joined a kernel: {[k['ops'] for k in run.kernels]}"
    assert_pattern(run, merged=None)


def test_a_merge_closing_a_cycle_is_refused(tmp_path):
    """R7.3: ``p + (p @ w1) @ w2`` with ``p = softmax(x)``: merging the add
    with ``p``'s kernel makes a path leave the group and come back."""

    def body(q, linears, a):
        p = torch.softmax(a, -1)
        return p + linears[1](linears[0](p))

    case = Case(
        "R7.3: a cycle",
        lambda: Linears([(WIDTH, WIDTH), (WIDTH, WIDTH)], body),
        x,
    )
    assert_pattern(case.run(tmp_path), merged=None, refused=("cycle", ""))


def binary_chain(q, *inputs):
    """30 binary ops cycling add, mul, sub over 3 inputs."""
    a, b, c = inputs
    y = a
    for step in range(30):
        y = (y + b, y * c, y - b)[step % 3]
    return y


def test_a_chain_of_30_binary_ops_merges(tmp_path):
    """R7.4: no group-size cap: a chain of 30 binary ops over 3 inputs
    merges into one kernel (its counters within the 31)."""
    case = Case(
        "R7.4: a chain of 30 binary ops",
        lambda: Pointwise(binary_chain),
        lambda: tuple(bf16(ROWS, WIDTH) for _ in range(3)),
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def sum_of_inputs(q, *inputs):
    """The sum of every input, one add after another."""
    total = inputs[0]
    for value in inputs[1:]:
        total = total + value
    return total


def scaled_by_a_shared_immediate(q, a, b, s):
    """``a*s + 1`` and ``b*s``: two chains sharing only ``s``, one
    element."""
    return a * s + 1.0, b * s


NO_LEGAL_PASS_LIST = [
    Case(
        "R7.4: 31 adds over 32 inputs",
        lambda: Pointwise(sum_of_inputs),
        lambda: tuple(bf16(ROWS, WIDTH) for _ in range(32)),
        expect={"merged": None, "refused": ("legal passes", "counters")},
    ),
    Case(
        "R1.2b: a*s + 1, b*s with a one-element s",
        lambda: Pointwise(scaled_by_a_shared_immediate),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS, WIDTH), bf16(1)),
        expect={"merged": None},
    ),
]


@pytest.mark.parametrize("case", NO_LEGAL_PASS_LIST, ids=lambda c: c.test_id)
def test_31_adds_over_32_inputs_split_on_counters(case, tmp_path):
    """R7.4: 31 adds over 32 inputs need more than the 31 sync counters in
    one kernel, so the group splits: refused by the pass list ("legal
    passes"), naming the counters.  R1.2b: ``a*s + 1`` and ``b*s`` share
    only ``s``, a one-element value, which is no reason to merge: the pair
    is not tried, and they stay two kernels."""
    assert_pattern(case.run(tmp_path), **case.expect)


def test_settle_splits_a_group_failing_fit(tmp_path):
    """R7.5: a group failing fit at the end splits into its last merge's
    sides, each judged: ``relu(x).sum(-1, keepdim=True) * x`` over a row
    of 65536 on a 64 KiB scratchpad splits, and the sides that fit stay
    merged.  The sum is spread back over the whole row, so the merged
    kernel's tile must hold a whole bfloat16 row, 128 KiB, which no tiling
    of a 64 KiB scratchpad holds: refused by fit."""
    case = Case(
        "R7.5: settle",
        lambda: Pointwise(lambda q, a: F.relu(a).sum(-1, keepdim=True) * a),
        lambda: (bf16(2, LONG_ROW),),
        "BF",
        {
            "config": accelerator(
                SCHEMES["BF"], scratchpad_size=SMALL_SCRATCHPAD_BYTES
            )
        },
    )
    run = case.run(tmp_path)
    assert len(run.kernels) >= 2, [k["ops"] for k in run.kernels]
    assert_pattern(run, merged=None, refused=("fit", ""))


class SquaredWithASibling(torch.nn.Module):
    """``y = x*2; return matmul(y, y.t()), y*3``."""

    def forward(self, x):
        y = x * 2
        return torch.matmul(y, y.t()), y * 3


def test_a_tiling_the_cost_model_cannot_price_is_left_out(tmp_path):
    """R7.7: priced, the search leaves out a tiling the cost model cannot
    price and goes on.  ``y = x*2; return matmul(y, y.t()), y*3`` on the
    tiny accelerator, whose GEMM layout reads ``y.t()`` as ``y``: ``y`` is
    both operands, each read from a buffer of its own (the second computed
    again), and a tiling whose buffer holds both beside the pass of
    ``y*3`` cannot be priced; another tiling is, and the three ops are one
    kernel with the right results (``compile_and_read``).  The tilings
    left out are counted in the search's log line ("not priced"), which
    the forked search workers write."""
    compiled = compile_and_read(
        SquaredWithASibling().to(torch.bfloat16),
        (bf16(2 * ROWS, 2 * WIDTH),),
        output_dir=tmp_path,
    )
    assert grouping(compiled) == [["mul", "matmul", "mul_1"]]


def test_a_small_producer_is_computed_in_each_kernel_that_reads_it(tmp_path):
    """R2.3 with prices, on the tiny accelerator: the sum of a column and a
    row is small to load and large to store, so both matmuls that read it
    compute it, and none stores it."""

    def body(q, column, row, a, b):
        shared = column + row
        return shared @ a, shared @ b.t()

    inputs = bf16(1024, 1), bf16(1, 256), bf16(256, 512), bf16(512, 256)
    compiled = compile_and_read(Pointwise(body), inputs, output_dir=tmp_path)
    ops = [kernel["ops"] for kernel in compiled.kernels]
    assert ops == [["add", "matmul"], ["add", "matmul_1"]]
    moved = 2 * (1024 + 256 + 256 * 512 + 1024 * 512) * 2 / 1e6
    dram = sum(kernel["dram_mb"] for kernel in compiled.kernels)
    assert dram == pytest.approx(moved, rel=0.01)
