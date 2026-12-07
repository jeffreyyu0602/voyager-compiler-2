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
# The NF4 block: one array row of 64 elements.
NF4_BLOCK = 64


def x():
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
        "R1.1: tensor add then tensor mul",
        lambda: Pointwise(lambda q, a, b, c: (a + b) * c),
        xyz,
    ),
    Case(
        "R1.1: stream - tensor",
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
        "R1.1: constant add and sub",
        lambda: Pointwise(lambda q, a: F.relu(a + 1.0) - 2.0),
        x,
    ),
    Case(
        "R1.1: constant mul, div and neg",
        lambda: Pointwise(lambda q, a: -(torch.exp(a * 2.0) / 4.0)),
        x,
    ),
    Case(
        "R1.1: div by a tensor",
        lambda: Pointwise(lambda q, a, b: F.relu(a) / b),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS, WIDTH, low=0.5)),
    ),
    Case(
        "R1.1: square",
        lambda: Pointwise(lambda q, a: torch.pow(F.relu(a), 2)),
        x,
    ),
    Case(
        "R1.1: exp then relu",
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
        "R1.1: activation then a tensor op",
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
        "R1.1: input-scale dequantize then a tensor add",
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


def test_one_input_through_two_maps_is_loaded_twice(tmp_path):
    """R1.1b: ``x + x.t()`` reads one input through two address maps; the
    load of ``x.t()`` does the transpose, so the kernel reads it as an input of
    its own: one kernel, which loads ``x`` twice."""
    case = Case(
        "R1.1b: x + x.t()",
        lambda: Pointwise(lambda q, a: F.relu(a) + a.t()),
        lambda: (bf16(WIDTH, WIDTH),),
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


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


def scaled_by_a_shared_immediate(q, a, b, s):
    """``a*s + 1`` and ``b*s``: two chains sharing only ``s``, one
    element."""
    return a * s + 1.0, b * s


def test_siblings_sharing_only_an_immediate_stay_apart(tmp_path):
    """R1.2b: ``a*s + 1`` and ``b*s`` share only ``s``, a one-element value
    passed whole, which gives no dim of the one a loop axis: nothing links
    the two loops, so the merge is refused (fusion README, Loop axes,
    step 4) and they stay two kernels."""
    case = Case(
        "R1.2b: a*s + 1, b*s with a one-element s",
        lambda: Pointwise(scaled_by_a_shared_immediate),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS, WIDTH), bf16(1)),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("legal passes", "no op links", "not_built"),
    )


def scaled_read_two_ways(q, a):
    """``s = a*0.5`` read by ``relu(s)`` and by ``exp(s.t())``."""
    scaled = a * 0.5
    return F.relu(scaled), torch.exp(scaled.t())


def test_readers_of_a_producer_merge_across_a_transpose(tmp_path):
    """R1.3: ``s = x*0.5`` read by ``relu(s)`` and by ``exp(s.t())``: the
    readers share one loop, the exp's in transposed order, and fetch 0
    reads the transpose, so ``x*0.5`` and both readers are one kernel and
    ``s`` never goes to DRAM."""
    case = Case(
        "R1.3: x*0.5 read plainly and transposed",
        lambda: Pointwise(scaled_read_two_ways),
        lambda: (bf16(WIDTH, WIDTH),),
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def scaled_quantized_and_read_transposed(q, a):
    """``s = a*0.5`` read by ``qmx(s)`` and by ``exp(s.t())``."""
    scaled = a * 0.5
    return *q.qmx(scaled, NF4_BLOCK), torch.exp(scaled.t())


def test_a_quantize_and_a_transposed_reader_merge(tmp_path):
    """R1.3: ``s = x*0.5`` read by a ``quantize_mx`` and by ``exp(s.t())``:
    the readers share one loop, the exp's in transposed order, so
    ``x*0.5``, the quantize and the exp are one kernel."""
    case = Case(
        "R1.3: x*0.5 read by a qmx and transposed",
        lambda: Pointwise(scaled_quantized_and_read_transposed),
        lambda: (bf16(WIDTH, WIDTH),),
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def one_operand_read_two_ways(q, a, b):
    """``s = relu(a)`` read as ``s*b`` and as ``s.t()*b``."""
    activated = F.relu(a)
    return activated * b, activated.t() * b


def test_readers_reading_an_operand_two_ways_stay_apart(tmp_path):
    """R1.3a: ``s*y`` and ``s.t()*y`` returned together, ``s = relu(x)``:
    the readers would run in two orders, so ``y`` would reach them at one
    boundary shape in two orders, which the iteration space does not hold
    (fusion README, Check the maps): refused, not built."""
    case = Case(
        "R1.3a: s*y, s.t()*y",
        lambda: Pointwise(one_operand_read_two_ways),
        lambda: (bf16(WIDTH, WIDTH), bf16(WIDTH, WIDTH)),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("iteration space", "", "not_built"),
    )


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


def chain_read_two_ways(q, a):
    """``s = a*0.5 + 1`` read by ``relu(s)`` and by ``exp(s.t())``."""
    shifted = a * 0.5 + 1
    return F.relu(shifted), torch.exp(shifted.t())


def test_readers_of_a_chain_merge_across_a_transpose(tmp_path):
    """R1.3: the chain ``s = x*0.5 + 1`` read by ``relu(s)`` and by
    ``exp(s.t())``: the readers share one loop, the exp's in transposed
    order, so the chain and both readers are one kernel and neither
    ``x*0.5`` nor ``s`` goes to DRAM."""
    case = Case(
        "R1.3: x*0.5 + 1 read plainly and transposed",
        lambda: Pointwise(chain_read_two_ways),
        x,
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def test_pointwise_around_a_row_reduction(tmp_path):
    """R1.4: ``relu(x).sum(-1, keepdim=True) * x`` is one kernel: the row
    is whole in the tile, the sum kept in scratch and read back."""
    case = Case(
        "R1.4: relu(x).sum(-1)*x",
        lambda: Pointwise(lambda q, a: F.relu(a).sum(-1, keepdim=True) * a),
        x,
    )
    assert_pattern(case.run(tmp_path), merged=ALL)
