"""Pattern tests, category 3 of README.md: reductions inside a
group.

A row reduction whose value is spread back over the space or read by a
later op, and a value read by a pointwise op and by a reduction (R3.1); a
reduction to one value, beside its input's other readers with a running
output, tiled over grid steps (R3.2, R3.2a, R3.2b), or on the CPU.
Each test compiles end to end with ``benchmark_fusion`` off (merges
decided by legality and DRAM saving, no pricing) and checks numerics, the
final grouping (every candidate merge made or refused for legality,
none for cost) and each kernel's DRAM bytes against the tensor sizes
(``fusion_record.assert_pattern``).

    python -m pytest test/codegen/fusion/test_fusion_3_reductions.py
"""

import pytest
import torch
import torch.nn.functional as F

from fusion_record import ALL, assert_pattern, kernel_of, ops_of_kind
from pattern_templates import Case, Pointwise, bf16

ROWS, WIDTH = 64, 256
# A block of 16 channels sharing one amax, as a KIVI scale block.
LANE_BLOCK = 16
# A tensor larger than the 2 MiB scratchpad, so a full reduction over it
# is cut into tiles.
LARGE = (4096, 1024)


# A reduction cut across grid steps (RTL report, 2026-11-28): the reducer
# and accumulator restart for every value (Reducer.h:59-67;
# Accumulator.h:55-62), so each step is one launch writing its partials,
# and one vector launch on the last step combines them (reduce_count up to
# 1023 inputs, Params.h:635; the rduplicate read of TC LayerNorm.h:99).
# The host is not needed.
CUT_REDUCTION = {
    ("vector", "first"): 1,
    ("vector", "middle"): 1,
    ("vector", "last"): 2,
}

# Two reductions cut across grid steps in one kernel, each with its own
# partial pass every step and fold on the last.
TWO_CUT_REDUCTIONS = {key: 2 * count for key, count in CUT_REDUCTION.items()}


def x():
    return (bf16(ROWS, WIDTH),)


def block_amax_divide(q, a):
    """``a / amax(|a|)`` per block of 16 channels: one value spread over
    16 lanes of a vector."""
    blocks = a.view(ROWS, WIDTH // LANE_BLOCK, LANE_BLOCK)
    scale = blocks.abs().amax(-1, keepdim=True)
    return (blocks / scale).view(ROWS, WIDTH)


def norm_with_running_amax(q, a):
    """FP8 delayed scaling: ``y = rms_norm(a)`` and ``amax(|y|)``."""
    y = F.rms_norm(a, a.shape[-1:])
    return y, y.abs().amax()


def softmax_backward(q, y, g):
    """The softmax backward of output ``y`` and gradient ``g``."""
    return y * (g - (g * y).sum(-1, keepdim=True))


def pointwise_and_reduction_readers(q, a, b, c):
    """``t = a * b`` read first by a pointwise op, then by a row sum."""
    t = a * b
    return t * c, t.sum(-1)


def two_full_reductions(q, a, b):
    """Two full reductions over a tensor cut into tiles, each keeping its
    partials across the grid steps."""
    return (a * b).abs().amax(), (a - b).sum()


REDUCTIONS = [
    Case(
        "R3.1: a reduced value spread back",
        lambda: Pointwise(lambda q, a: torch.exp(a - a.amax(-1, keepdim=True))),
        x,
        expect={"merged": ALL},
    ),
    Case(
        "R3.1: a reduced value read later",
        lambda: Pointwise(
            lambda q, a: F.relu(a) / a.abs().sum(-1, keepdim=True)
        ),
        x,
        expect={"merged": ALL},
    ),
    Case(
        "R3.1b: a per-block scale spread over the lanes",
        lambda: Pointwise(block_amax_divide),
        x,
        expect={"merged": None, "refused": ("legal passes", "")},
    ),
    Case(
        "R3.1a: a later value reading the main input",
        lambda: Pointwise(lambda q, a, v: F.relu(a + v[:, None]).sum(-1) + v),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS)),
        expect={
            "merged": None,
            "refused": ("iteration space", "", "not_built"),
        },
    ),
    Case(
        "R3.1c: a value read by a pointwise op and by a reduction",
        lambda: Pointwise(pointwise_and_reduction_readers),
        lambda: tuple(bf16(ROWS, WIDTH) for _ in range(3)),
        # ``t`` is computed again at the head of the sum's pass, not
        # stored: two vector passes, each reading ``a`` and ``b``.
        expect={"merged": ALL, "passes": ("sum", {("vector", "every"): 2})},
    ),
    Case(
        "R3.2: rms_norm and the amax of its output",
        lambda: Pointwise(norm_with_running_amax),
        x,
        expect={"merged": ALL},
    ),
    Case(
        "R3.2: a full reduction read inside the group",
        lambda: Pointwise(lambda q, a: a / a.abs().amax()),
        x,
        expect={
            "merged": None,
            "refused": ("membership", "read inside the group"),
        },
    ),
    Case(
        "R3.2: a full reduction tiled, partials combined",
        lambda: Pointwise(lambda q, a: F.relu(a).amax()),
        lambda: (bf16(*LARGE),),
        expect={"merged": ALL, "passes": ("amax", CUT_REDUCTION)},
    ),
    Case(
        "R3.2a: a leading-dim sum tiled",
        lambda: Pointwise(lambda q, a, b: (a * b).sum(0)),
        lambda: (bf16(*LARGE), bf16(*LARGE)),
        expect={"merged": ALL, "passes": ("sum", CUT_REDUCTION)},
    ),
    Case(
        "R3.2b: two full reductions tiled in one kernel",
        lambda: Pointwise(two_full_reductions),
        lambda: (bf16(*LARGE), bf16(*LARGE)),
        expect={"merged": ALL, "passes": ("amax", TWO_CUT_REDUCTIONS)},
    ),
    Case(
        "R3.1: a row amin as -amax(-x)",
        lambda: Pointwise(lambda q, a: F.relu(a).amin(-1)),
        x,
        expect={"merged": ALL},
    ),
    Case(
        "R3.1: training softmax backward",
        lambda: Pointwise(softmax_backward),
        lambda: (torch.softmax(bf16(ROWS, WIDTH), -1), bf16(ROWS, WIDTH)),
        expect={"merged": ALL},
    ),
    Case(
        "R3.1: log_softmax",
        lambda: Pointwise(lambda q, a: torch.log_softmax(a, -1)),
        x,
        expect={"merged": ALL},
    ),
]


@pytest.mark.parametrize("case", REDUCTIONS, ids=lambda c: c.test_id)
def test_reduction_in_a_group(case, tmp_path):
    """R3.1-R3.2: a reduction ends its stream and its value is kept in a
    scratch tile, read back by later passes; a full reduction's running
    output is read by nothing in its group."""
    assert_pattern(case.run(tmp_path), **case.expect)


def test_full_min_runs_on_the_cpu(tmp_path):
    """R3.2: the reducer has no min (Params.h:636-638); a full
    ``min`` runs on the CPU, in no kernel."""
    case = Case(
        "R3.2: full min on the CPU",
        lambda: Pointwise(lambda q, a: F.relu(a).min()),
        x,
    )
    run = case.run(tmp_path)
    minimum = ops_of_kind(run, "min")
    assert minimum and all(kernel_of(run, m) is None for m in minimum)
    assert_pattern(run, merged=None)


def test_a_scalar_after_a_reduction_runs_on_the_cpu(tmp_path):
    """R3.2: scalar steps behind a reduction run on the host, in no
    kernel."""
    case = Case(
        "R3.2: a scalar after a reduction",
        lambda: Pointwise(lambda q, a: (F.relu(a).sum() * 2.0 + 1.0) * a),
        x,
    )
    run = case.run(tmp_path)
    total = ops_of_kind(run, "sum")[0]
    scalar = [
        n
        for n, v in run.graph.nodes.items()
        if v.shape is not None
        and len(v.shape) <= 1
        and (not v.shape or v.shape[0] == 1)
        and v.op in ("mul", "add")
    ]
    in_kernels = [s for s in scalar if kernel_of(run, s) is not None]
    assert (
        scalar and not in_kernels
    ), f"scalar ops behind {total} in kernels: {in_kernels}"
    assert_pattern(run, merged=None)
