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

from fusion_common import grouping
from fusion_record import ALL, assert_pattern, copies_of
from pattern_templates import Case, Pointwise, bf16, codes, mask

ROWS, WIDTH = 64, 256
# A row the reducer cannot sum in one launch: more than 1023 inputs of
# REDUCER_WIDTH (64 in the BF build; Params.h:635, 10-bit reduce_count).
LONG_ROW = 64 * 1024
# The MI8 and NF4 blocks: one array row of 16 and 64 elements.
MI8_BLOCK, NF4_BLOCK = 16, 64


def x(*_):
    """One ``[64, 256]`` stream."""
    return (bf16(ROWS, WIDTH),)


def xy():
    return bf16(ROWS, WIDTH), bf16(ROWS, WIDTH)


def xyz():
    return bf16(ROWS, WIDTH), bf16(ROWS, WIDTH), bf16(ROWS, WIDTH)


def two_quantized_copies(q, a):
    """``p = relu(a)`` stored once and quantized twice: one output a
    pass, so each copy is a pass of its own or recomputes ``p``."""
    p = F.relu(a)
    scales, data = q.qmx(p, NF4_BLOCK)
    return q.quantize(p), scales, data


ROW_CHAINS = [
    Case(
        "R1.1: tensor add at stage 0, tensor mul at stage 2",
        lambda: Pointwise(lambda q, a, b, c: (a + b) * c),
        xyz,
    ),
    Case(
        "R1.1: stream - tensor at stages 0 and 2",
        lambda: Pointwise(lambda q, a, b, c: F.relu(a - b) - c),
        xyz,
    ),
    Case(
        "R1.1: tensor - stream",
        lambda: Pointwise(lambda q, a, b: torch.exp(b - a)),
        xy,
    ),
    Case(
        "R1.1: general mac relu(c*x + y)*z",
        lambda: Pointwise(lambda q, a, b, c: F.relu(0.5 * a + b) * c),
        xyz,
    ),
    Case(
        "R1.1: constant add at stage 0 and sub at stage 2",
        lambda: Pointwise(lambda q, a: F.relu(a + 1.0) - 2.0),
        x,
    ),
    Case(
        "R1.1: constant mul, div and neg at stages 0, 2 and 3",
        lambda: Pointwise(lambda q, a: -(torch.exp(a * 2.0) / 4.0)),
        x,
    ),
    Case(
        "R1.1: div by a tensor at stage 3",
        lambda: Pointwise(lambda q, a, b: F.relu(a) / b),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS, WIDTH, low=0.5)),
    ),
    Case(
        "R1.1: square at stage 2",
        lambda: Pointwise(lambda q, a: torch.pow(F.relu(a), 2)),
        x,
    ),
    Case(
        "R1.1: exp then relu, both stage 1",
        lambda: Pointwise(lambda q, a: F.relu(torch.exp(a))),
        x,
    ),
    Case(
        "R1.1: activation then a constant quantize_mx",
        lambda: Pointwise(lambda q, a: q.qmx(F.silu(a), NF4_BLOCK)),
        x,
        "NF4",
    ),
    Case(
        "R1.1: activation then a tensor op, a new pass",
        lambda: Pointwise(lambda q, a, b: F.silu(a) * b),
        xy,
    ),
    Case(
        "R1.1: side-operand dequantize mac x + s*r",
        lambda: Pointwise(lambda q, a, r: F.relu(a + q.dequantize(r))),
        lambda: (bf16(ROWS, WIDTH), codes(ROWS, WIDTH)),
        "NF4",
    ),
    Case(
        "R1.1: per-channel dequantize with a zero point",
        lambda: Pointwise(lambda q, c: F.relu(q.dequantize_channel(c))),
        lambda: (codes(ROWS, WIDTH),),
        "NF4",
    ),
    Case(
        "R1.1: dequantize with a constant zero point",
        lambda: Pointwise(lambda q, c: F.relu(q.dequantize_zero(c))),
        lambda: (codes(ROWS, WIDTH),),
        "NF4",
    ),
    Case(
        "R1.1: broadcast side operands, a row and a column",
        lambda: Pointwise(lambda q, a, b, c: F.relu(a + b) * c),
        lambda: (bf16(ROWS, WIDTH), bf16(WIDTH), bf16(ROWS, 1)),
    ),
    Case(
        "R1.1: a one-element operand is an immediate",
        lambda: Pointwise(lambda q, a, s: F.relu(a * s) + s),
        lambda: (bf16(ROWS, WIDTH), bf16(1)),
    ),
    Case(
        "R1.1: a value with two quantized copies",
        lambda: Pointwise(two_quantized_copies),
        x,
        "NF4",
    ),
    Case(
        "R1.1: input-scale dequantize opening a pass",
        lambda: Pointwise(lambda q, c, b: F.relu(q.dequantize(c)) + b),
        lambda: (codes(ROWS, WIDTH), bf16(ROWS, WIDTH)),
        "NF4",
    ),
    Case(
        "R1.1: elementwise max as a + relu(b - a)",
        lambda: Pointwise(lambda q, a, b: (a + F.relu(b - a)) * 0.5),
        xy,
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
    read the int8 codes a dequantize takes; the op runs off the vector
    unit or the read is refused, naming the dtype."""
    case = Case(
        "R1.1: int8 codes under MI8",
        lambda: Pointwise(lambda q, c: F.relu(q.dequantize(c))),
        lambda: (torch.randint(-8, 8, (ROWS, WIDTH), dtype=torch.int8),),
        "MI8",
    )
    run = case.run(tmp_path)
    dequantize = [n for n in run.graph.nodes if n.startswith("dequantize")]
    reading_int8 = [
        kernel["name"]
        for kernel in run.kernels
        for op in kernel["ops"]
        if op in dequantize
    ]
    assert (
        not reading_int8
    ), f"vector kernels {reading_int8} fetch int8 codes under MXINT8"


def test_one_input_through_two_maps_is_not_built(tmp_path):
    """R1.1b: ``x + x.t()`` reads one input through two address maps; the
    normalizer refuses it and the record lists it as NOT BUILT."""
    case = Case(
        "R1.1b: x + x.t()",
        lambda: Pointwise(lambda q, a: F.relu(a) + a.t()),
        lambda: (bf16(WIDTH, WIDTH),),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("iteration space", "", "not_built"),
    )


def test_two_readers_share_one_load(tmp_path):
    """R1.2: siblings reading one tensor share a kernel and its load."""
    case = Case(
        "R1.2: relu(x), x*0.5",
        lambda: Pointwise(lambda q, a: (F.relu(a), a * 0.5)),
        x,
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def test_two_readers_through_a_regrouping_view_share_one_load(tmp_path):
    """R1.2a: two streams read one input at one boundary shape -- one of
    them through a reshape, which moves to the boundary (R5.1) -- so they
    share a kernel and its load."""
    case = Case(
        "R1.2a: relu(x), exp(x.reshape(...)*0.5)",
        lambda: Pointwise(
            lambda q, a: (
                F.relu(a),
                (a.reshape(ROWS * 4, WIDTH // 4) * 0.5).exp(),
            )
        ),
        x,
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def scaled_read_two_ways(q, a):
    """``s = a*0.5`` read by ``relu(s)`` and by ``exp(s.t())``."""
    scaled = a * 0.5
    return F.relu(scaled), torch.exp(scaled.t())


def test_pointwise_producer_copied_into_readers_that_cannot_merge(tmp_path):
    """R1.3: ``s = x*0.5`` read by two pointwise kernels that cannot share
    one (each reads ``s`` at a different shape) is copied into both, so
    ``s`` never goes to DRAM."""
    case = Case(
        "R1.3: x*0.5 copied into two readers",
        lambda: Pointwise(scaled_read_two_ways),
        lambda: (bf16(WIDTH, WIDTH),),
    )
    run = case.run(tmp_path)
    (scaled,) = [n for n, v in run.graph.nodes.items() if v.op == "mul"]
    holders = [
        kernel["name"]
        for kernel in run.kernels
        if scaled in kernel["ops"] or copies_of(run, scaled, kernel)
    ]
    assert len(holders) == 2, f"not copied into both readers: {grouping(run)}"
    assert_pattern(run, merged=None)


def scaled_quantized_and_read_transposed(q, a):
    """``s = a*0.5`` read by ``qmx(s)`` and by ``exp(s.t())``."""
    scaled = a * 0.5
    return *q.qmx(scaled, 64), torch.exp(scaled.t())


def test_producer_copied_into_a_quantize_and_another_reader(tmp_path):
    """R1.3: ``s = x*0.5`` read by a ``quantize_mx`` and by ``exp(s.t())``
    is copied into both readers; the quantize's kernel returns ``s`` (still
    read by the other reader then) beside the quantize's scales and codes,
    and normalizes as one."""
    case = Case(
        "R1.3: x*0.5 copied into a qmx and a transposed reader",
        lambda: Pointwise(scaled_quantized_and_read_transposed),
        lambda: (bf16(WIDTH, WIDTH),),
    )
    run = case.run(tmp_path)
    (scaled,) = [n for n, v in run.graph.nodes.items() if v.op == "mul"]
    holders = [
        kernel["name"]
        for kernel in run.kernels
        if scaled in kernel["ops"] or copies_of(run, scaled, kernel)
    ]
    assert len(holders) == 2, f"not copied into both readers: {grouping(run)}"
    assert_pattern(run, merged=None)


def chain_read_two_ways(q, a):
    """``s = a*0.5 + 1`` read by ``relu(s)`` and by ``exp(s.t())``."""
    shifted = a * 0.5 + 1
    return F.relu(shifted), torch.exp(shifted.t())


def test_whole_producer_chain_copied_into_readers(tmp_path):
    """R1.3: the chain ``s = x*0.5 + 1`` read by ``relu(s)`` and by
    ``exp(s.t())`` is copied whole into both readers: each kernel computes
    ``x*0.5`` and ``s`` itself, so neither goes to DRAM."""
    case = Case(
        "R1.3: x*0.5 + 1 copied whole into two readers",
        lambda: Pointwise(chain_read_two_ways),
        x,
    )
    run = case.run(tmp_path)
    chain = [n for n, v in run.graph.nodes.items() if v.op in ("mul", "add")]
    for op in chain:
        holders = [
            kernel["name"]
            for kernel in run.kernels
            if op in kernel["ops"] or copies_of(run, op, kernel)
        ]
        assert len(holders) == 2, f"{op} not in both readers: {grouping(run)}"
    assert_pattern(run, merged=None)


def test_pointwise_around_a_row_reduction(tmp_path):
    """R1.4: ``relu(x).sum(-1, keepdim=True) * x`` is one kernel: the row
    is whole in the tile, the sum kept in scratch and read back."""
    case = Case(
        "R1.4: relu(x).sum(-1)*x",
        lambda: Pointwise(lambda q, a: F.relu(a).sum(-1, keepdim=True) * a),
        x,
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def test_a_row_longer_than_the_reducer_is_refused_by_fit(tmp_path):
    """R1.4: one reduce launch sums at most 1023 inputs of the reducer's
    width (Params.h:635; ArchitectureParams.h REDUCER_WIDTH, 64 lanes in
    the BF build), so a row of 65536 elements is never whole in one pass
    and the sum spread back over the row fits no tiling: refused by
    fit."""
    case = Case(
        "R1.4: a row over 1023 vectors",
        lambda: Pointwise(lambda q, a: F.relu(a).sum(-1, keepdim=True) * a),
        lambda: (bf16(2, LONG_ROW),),
    )
    assert_pattern(case.run(tmp_path), merged=None, refused=("fit", ""))
