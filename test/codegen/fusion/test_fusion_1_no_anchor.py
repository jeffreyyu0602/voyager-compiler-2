"""Pattern tests, category 1 of README.md: no strong anchor.

Pointwise chains and siblings: the widest stream sets the iteration space.
R1.1 plugs one chain per row of the vector unit's op table into the
template, so every row is run once as a vector pass over a fetch-0 stream.
Each test compiles end to end with ``benchmark_fusion`` off (merges
decided by legality and DRAM saving, no pricing) and checks numerics, the
final grouping (every candidate merge made or refused for legality,
none for cost) and each kernel's DRAM bytes against the tensor sizes
(``fusion_record.assert_pattern``).

    python -m pytest test/codegen/fusion/test_fusion_1_no_anchor.py
"""

import pytest
import torch
import torch.nn.functional as F

from fusion_record import ALL, assert_pattern, ops_of_kind
from pattern_templates import Case, Pointwise, bf16, codes, mask

ROWS, WIDTH = 64, 256


def x():
    """One ``[64, 256]`` stream."""
    return (bf16(ROWS, WIDTH),)


ROW_CHAINS = [
    Case(
        "R1.1: dequantize with a constant zero point",
        lambda: Pointwise(lambda q, c: F.relu(q.dequantize_zero(c))),
        lambda: (codes(ROWS, WIDTH),),
        "NF4",
    ),
    Case(
        "R1.1: int1-mask where between constants, then an add",
        lambda: Pointwise(lambda q, m, s: s + torch.where(m, 0.0, -1e4)),
        lambda: (mask(ROWS, WIDTH), bf16(ROWS, WIDTH)),
        "NF4",
    ),
]


@pytest.mark.parametrize("case", ROW_CHAINS, ids=lambda c: c.test_id)
def test_one_chain_per_vector_row(case, tmp_path):
    """Each R1.1 row runs on a fetch-0 stream, so the chain is legal to
    merge and is one kernel."""
    assert_pattern(case.run(tmp_path), merged=ALL)


def test_int8_codes_are_not_fetched_under_mxint8(tmp_path):
    """R1.1 fetch dtypes: the MXINT8 build's fetch units read bf16 and
    MX scales only (ArchitectureParams.h:125-126), so no vector pass may
    read the int8 codes a dequantize takes: the dequantize runs off the
    vector unit, in no kernel."""
    case = Case(
        "R1.1: int8 codes under MI8",
        lambda: Pointwise(lambda q, c: F.relu(q.dequantize(c))),
        lambda: (torch.randint(-8, 8, (ROWS, WIDTH), dtype=torch.int8),),
        "MI8",
    )
    run = case.run(tmp_path)
    reading_int8 = [
        kernel["name"]
        for kernel in run.kernels
        for op in kernel["ops"]
        if op in ops_of_kind(run, "dequantize")
    ]
    assert (
        not reading_int8
    ), f"vector kernels {reading_int8} fetch int8 codes under MXINT8"
    assert_pattern(run, merged=None)


def one_operand_read_two_ways(q, a, b):
    """``s = relu(a)`` read as ``s*b`` and as ``s.t()*b``."""
    activated = F.relu(a)
    return activated * b, activated.t() * b


def chain_read_two_ways(q, a):
    """``s = a*0.5 + 1`` read by ``relu(s)`` and by ``exp(s.t())``."""
    shifted = a * 0.5 + 1
    return F.relu(shifted), torch.exp(shifted.t())


READERS_IN_TWO_ORDERS = [
    Case(
        "R1.3a: s*y, s.t()*y",
        lambda: Pointwise(one_operand_read_two_ways),
        lambda: (bf16(WIDTH, WIDTH), bf16(WIDTH, WIDTH)),
        expect={
            "merged": None,
            "refused": ("iteration space", "", "not_built"),
        },
    ),
    Case(
        "R1.3: x*0.5 + 1 read plainly and transposed",
        lambda: Pointwise(chain_read_two_ways),
        x,
        expect={"merged": ALL},
    ),
]


@pytest.mark.parametrize("case", READERS_IN_TWO_ORDERS, ids=lambda c: c.test_id)
def test_readers_reading_an_operand_two_ways_stay_apart(case, tmp_path):
    """R1.3a: ``s*y`` and ``s.t()*y`` returned together, ``s = relu(x)``:
    the readers would run in two orders, so ``y`` would reach them at one
    boundary shape in two orders, which the iteration space does not hold
    (fusion README, Check the maps): refused, not built.  R1.3: the chain
    ``s = x*0.5 + 1`` read by ``relu(s)`` and by ``exp(s.t())``: the
    readers share one loop, the exp's in transposed order, so the chain
    and both readers are one kernel and neither ``x*0.5`` nor ``s`` goes
    to DRAM."""
    assert_pattern(case.run(tmp_path), **case.expect)


def flattened_after_a_transpose(q, a, b):
    """``r = relu(a)`` returned, and ``r.t().flatten() + b``."""
    activated = F.relu(a)
    return activated, activated.t().flatten() + b


def test_a_view_merging_permuted_dims_is_refused(tmp_path):
    """R1.3b: ``r, r.t().flatten() + b`` with ``r = relu(x)``: the flatten
    merges the dims the transpose reordered, so the add's read of ``r`` has
    no address map in loop order (fusion README, Check the maps): refused
    by the iteration space, not built."""
    case = Case(
        "R1.3b: r, r.t().flatten() + b",
        lambda: Pointwise(flattened_after_a_transpose),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS * WIDTH)),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("iteration space", "", "not_built"),
    )


def test_pointwise_around_a_row_reduction(tmp_path):
    """R1.4: ``relu(x).sum(-1, keepdim=True) * x`` is one kernel: the row
    is whole in the tile, the sum kept in scratch and read back."""
    case = Case(
        "R1.4: relu(x).sum(-1)*x",
        lambda: Pointwise(lambda q, a: F.relu(a).sum(-1, keepdim=True) * a),
        x,
    )
    assert_pattern(case.run(tmp_path), merged=ALL)
