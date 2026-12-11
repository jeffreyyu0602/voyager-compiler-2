"""Pattern tests, category 7 of README.md: the merge machinery.

Candidates (CPU-routed ops join nothing, R7.1), the order merges are tried
in (R7.2), no cycle (R7.3), no group-size cap but the 31 sync counters
(R7.4), settling a group that fails fit at the end (R7.5), an unpriced
merge refused for the DRAM it adds (R7.6) and a tiling the cost model
cannot price left out of the search (R7.7, priced). The cost check is the speed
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
    TAIL,
    assert_pattern,
    grouping,
    kernel_of,
    ops_of_kind,
)
from pattern_templates import (
    SCHEMES,
    SMALL_SCRATCHPAD_BYTES,
    Case,
    Gemm,
    Linears,
    Pointwise,
    accelerator,
    bf16,
)

ROWS, WIDTH = 64, 256
# The sync counters a kernel may use: 31 in the RTL, one kept
# (Voyager.scala numCounters).
COUNTERS = 31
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


def test_the_larger_saving_merges_first(tmp_path):
    """R7.2: an add two GEMMs could take as their epilogue joins the one
    whose product it saves more DRAM for: the full ``[64, 256]`` product,
    not the one-row one."""

    def body(q, linears, a, b):
        return linears[0](a) + linears[1](b)

    case = Case(
        "R7.2: an op two GEMMs could take",
        lambda: Linears([(WIDTH, WIDTH), (WIDTH, WIDTH)], body),
        lambda: (bf16(ROWS, WIDTH), bf16(1, WIDTH)),
    )
    run = case.run(tmp_path)
    big, small = ops_of_kind(run, "linear")
    if run.graph.nodes[big].shape[0] < run.graph.nodes[small].shape[0]:
        big, small = small, big
    (add,) = ops_of_kind(run, "add")
    assert_pattern(run, merged=[big, add])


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


def test_31_adds_over_32_inputs_split_on_counters(tmp_path):
    """R7.4: 31 adds over 32 inputs need more than the 31 sync
    counters in one kernel, so the group splits: refused by the pass
    list ("legal passes"), naming the counters."""

    def body(q, *inputs):
        total = inputs[0]
        for value in inputs[1:]:
            total = total + value
        return total

    case = Case(
        "R7.4: 31 adds over 32 inputs",
        lambda: Pointwise(body),
        lambda: tuple(bf16(ROWS, WIDTH) for _ in range(32)),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("legal passes", "counters"),
    )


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


def test_a_merge_that_adds_dram_is_refused(tmp_path):
    """R7.6: unpriced, a merge stands when the merged kernel moves no more
    DRAM than its two sides apart, so one that moves more is refused
    ("DRAM").  The input quantize of an MXNF4 GEMM ``[64, 256] @ [256,
    512]`` on a 64 KiB scratchpad: merged, the kernel's searched tiling
    moves more DRAM than the quantize and the GEMM apart."""
    case = Case(
        "R7.6: a merge that adds DRAM",
        lambda: Gemm(256, 512),
        lambda: (bf16(64, 256),),
        "NF4",
        {
            "config": accelerator(
                SCHEMES["NF4"], scratchpad_size=SMALL_SCRATCHPAD_BYTES
            )
        },
    )
    run = case.run(tmp_path)
    assert_pattern(run, merged=TAIL, refused=("DRAM", ""))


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
        transform_options={"conv2d_layout": "NHWC,HWIO->NHWC"},
    )
    assert grouping(compiled) == [["mul", "matmul", "mul_1"]]
