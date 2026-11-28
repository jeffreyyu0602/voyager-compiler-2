"""Pattern tests, category 5 of README.md: layout ops, wherever
they sit.

Views move to the boundary (R5.1), a transpose between elementwise ops is
refused (R5.2), a head-split permute is stored by the writer, a vector
permute or the host (R5.3, D-HS), an operand transpose or GQA repeat folds
into the load (R5.4), and cats and slices are dense pieces and windows
(R5.5).
Each test compiles end to end with ``benchmark_fusion`` off (merges
decided by legality and DRAM saving, no pricing) and checks numerics, the
final grouping (every candidate merge made or refused for legality,
none for cost) and each kernel's DRAM bytes against the tensor sizes
(``fusion_record.assert_pattern``).

    python -m pytest test/codegen/fusion/test_fusion_5_layout.py
"""

import pytest
import torch
import torch.nn.functional as F

from fusion_record import (
    ALL,
    MATRIX_OPS,
    TAIL,
    assert_pattern,
    grouping,
    kernel_of,
    op_kind,
    tail_ops,
)
from pattern_templates import (
    SCHEMES,
    Case,
    Gemm,
    Pointwise,
    accelerator,
    bf16,
)

ROWS, WIDTH = 64, 256
# Query heads and the GQA repeat over 2 cached heads.
QUERY_HEADS, KV_HEADS, TOKENS, HEAD_SIZE = 8, 2, 64, 64
# MXNF4's block, and a head dim whose rotary halves are whole blocks.
NF4_BLOCK = 64
LLAMA_HEAD_SIZE = 2 * NF4_BLOCK
# A scratchpad on which the search cuts a projection of K = CUT_DEPTH
# along its rows and K, and that K.
CUT_SCRATCHPAD = 64 * 1024
CUT_DEPTH = 2048


def heads(y, count):
    """``y [b, s, h*d]`` split into ``count`` heads: ``[b, h, s, d]``."""
    b, s, width = y.shape
    return y.view(b, s, count, width // count).transpose(1, 2)


def rotary(q, x, cos, sin):
    """Llama's rotary embedding: ``x*cos + cat(-x2, x1)*sin``."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def stored_and_quantized(q, heads_of_v):
    """Llama prefill's V heads: returned (the KV cache) and quantized for
    the PV matmul."""
    return heads_of_v, *q.qmx(heads_of_v, NF4_BLOCK)


def repeat_kv(cached):
    """The GQA repeat of ``[1, 2, t, d]`` to 8 heads, as Llama spells it."""
    shape = cached.shape
    return (
        cached.unsqueeze(2)
        .expand(1, KV_HEADS, QUERY_HEADS // KV_HEADS, *shape[2:])
        .reshape(1, QUERY_HEADS, *shape[2:])
    )


LAYOUTS = [
    Case(
        "R5.1: a view moved to the boundary",
        lambda: Pointwise(lambda q, a: F.relu(a.flatten(1)) * 2.0),
        lambda: (bf16(8, 16, 64),),
        expect={"merged": ALL},
    ),
    Case(
        "R5.1a: a view with no address map",
        lambda: Pointwise(lambda q, a: torch.exp(F.relu(a).t().reshape(3, 8))),
        lambda: (bf16(3, 8),),
        expect={
            "merged": None,
            "refused": ("iteration space", "", "not_built"),
        },
    ),
    Case(
        "R5.2: a transpose between elementwise ops",
        lambda: Pointwise(lambda q, a, b: F.relu(a).t() + b),
        lambda: (bf16(ROWS, WIDTH), bf16(WIDTH, ROWS)),
        expect={
            "merged": None,
            "refused": ("iteration space", "", "not_built"),
        },
    ),
    Case(
        "R5.3: head split by the writer (head 64, a power of two and a "
        "multiple of the array's columns)",
        lambda: Gemm(WIDTH, WIDTH, epilogue=lambda q, y: heads(y, 4)),
        lambda: (bf16(1, ROWS, WIDTH),),
        expect={"merged": ALL},
    ),
    Case(
        "R5.3: head split by a vector permute (head 192, a multiple of the "
        "lanes, not a power of two)",
        lambda: Gemm(WIDTH, 384, epilogue=lambda q, y: heads(y, 2)),
        lambda: (bf16(1, ROWS, WIDTH),),
        expect={"merged": ALL},
    ),
    Case(
        "R5.3: head split on the host (head 32, under the lanes)",
        lambda: Gemm(WIDTH, WIDTH, epilogue=lambda q, y: heads(y, 8)),
        lambda: (bf16(1, ROWS, WIDTH),),
        expect={"merged": ALL},
    ),
    Case(
        "R5.3: head split + quantize_mx epilogue",
        lambda: Gemm(64, 64, epilogue=lambda q, y: q.qmx(heads(y, 4), 16)),
        lambda: (bf16(1, 32, 64),),
        "MI8",
        expect={"merged": ALL},
    ),
    Case(
        "R5.3: heads stored as the cache and quantized (Llama prefill's V)",
        lambda: Gemm(
            WIDTH,
            2 * NF4_BLOCK,
            epilogue=lambda q, y: stored_and_quantized(q, heads(y, 2)),
        ),
        lambda: (bf16(1, ROWS, WIDTH),),
        "NF4",
        expect={"merged": ALL},
    ),
    Case(
        "R5.4: an operand transpose in the DMA",
        lambda: Gemm(WIDTH, WIDTH, prologue=lambda q, x: x.t()),
        lambda: (bf16(WIDTH, ROWS),),
        expect={"merged": ALL},
    ),
    Case(
        "R5.4: a GQA repeat folded into the load",
        lambda: Pointwise(
            lambda q, query, key: torch.matmul(
                query, repeat_kv(key).transpose(-1, -2)
            )
            * 0.125
        ),
        lambda: (
            bf16(1, QUERY_HEADS, TOKENS, HEAD_SIZE),
            bf16(1, KV_HEADS, TOKENS, HEAD_SIZE),
        ),
        expect={"merged": ALL},
    ),
    Case(
        "R5.5: cat pieces, the cat moved to the results",
        lambda: Pointwise(
            lambda q, a, b: torch.cat((F.relu(a), torch.exp(b)), -1) * 2.0
        ),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS, WIDTH)),
        expect={"merged": ALL},
    ),
    Case(
        "R5.5: rotary",
        lambda: Pointwise(rotary),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS, WIDTH), bf16(ROWS, WIDTH)),
        expect={"merged": ALL},
    ),
    Case(
        "R5.5: rotary with its quantize_mx, halves of whole blocks",
        lambda: Pointwise(
            lambda q, a, c, s: q.qmx(rotary(q, a, c, s), NF4_BLOCK)
        ),
        lambda: tuple(bf16(ROWS, LLAMA_HEAD_SIZE) for _ in range(3)),
        "NF4",
        expect={"merged": ALL},
    ),
    Case(
        "R5.5a: slice windows",
        lambda: Pointwise(
            lambda q, a: F.relu(a[:, : WIDTH // 2]) + a[:, WIDTH // 2 :]
        ),
        lambda: (bf16(ROWS, WIDTH),),
        expect={"merged": ALL},
    ),
    Case(
        "R5.5: an f0 permute keeping the last dim",
        lambda: Pointwise(lambda q, a: F.relu(a.permute(1, 0, 2)) * 2.0),
        lambda: (bf16(4, ROWS, WIDTH),),
        expect={"merged": ALL},
    ),
    Case(
        "R5.5c: two slices on one op",
        lambda: Pointwise(
            lambda q, a: F.relu(a[:, :64]) + a[:, 64:128] * a[:, :64]
        ),
        lambda: (bf16(ROWS, WIDTH),),
        expect={"merged": None, "refused": ("legal passes", "")},
    ),
    Case(
        "R5.5c: a window of a window",
        lambda: Pointwise(
            lambda q, a: torch.exp(F.relu(a)[:, 16:144][:, 8:72])
        ),
        lambda: (bf16(ROWS, WIDTH),),
        expect={"merged": None, "refused": (None, "a window of a window")},
    ),
    Case(
        "R5.5c: a cat piece not a whole number of blocks",
        lambda: Pointwise(lambda q, a, c, s: q.qmx(rotary(q, a, c, s), 64)),
        lambda: (bf16(ROWS, 64), bf16(ROWS, 64), bf16(ROWS, 64)),
        "NF4",
        expect={
            "merged": None,
            "refused": (
                "legal passes",
                "whole number of the blocks",
                "not_built",
            ),
        },
    ),
]


@pytest.mark.parametrize("case", LAYOUTS, ids=lambda c: c.test_id)
def test_layout_op(case, tmp_path):
    """R5.1-R5.5: layout ops move to the boundary, fold into a load, or are
    windows and pieces of dense buffers; what the iteration space cannot
    represent is refused."""
    assert_pattern(case.run(tmp_path), **case.expect)


def test_element_strided_slice_of_an_input_is_gathered_by_the_dma(tmp_path):
    """R5.5 (owner, 2026-11-28): ``relu(x[:, ::2]) * 2`` on a DRAM input.
    Fetch 0 steps along the last dim in whole vectors only
    (VectorFetch.h:244-254), so the DMA gathers every other element on the
    load (VoyagerDMA.scala:58-71): the slice runs on no CPU, the relu and
    the multiply are one kernel, and it reads half of ``x``."""
    case = Case(
        "R5.5: an element-strided slice of an input",
        lambda: Pointwise(lambda q, a: F.relu(a[:, ::2]) * 2.0),
        lambda: (bf16(ROWS, WIDTH),),
    )
    run = case.run(tmp_path)
    on_cpu = [name for name, _ in run.record.on_cpu]
    assert not on_cpu, f"copied on the CPU: {on_cpu}"
    assert_pattern(run, merged=ALL)


def test_head_split_on_a_projection_cut_along_rows_and_k(tmp_path):
    """R5.3 at a Llama projection's size: on a scratchpad that cuts the
    projection into tiles of rows and rounds of K, the head split stays
    in its kernel -- the last round writes each tile in head order -- so
    the GEMM and the split are one kernel.  The input's quantize stays
    apart, refused by DRAM: merged, the kernel's searched tiling moves
    1097728 DRAM bytes against 903168 apart."""
    case = Case(
        "R5.3: head split on a projection cut along rows and K",
        lambda: Gemm(CUT_DEPTH, WIDTH, epilogue=lambda q, y: heads(y, 4)),
        lambda: (bf16(1, ROWS, CUT_DEPTH),),
        "NF4",
        {"config": accelerator(SCHEMES["NF4"], scratchpad_size=CUT_SCRATCHPAD)},
    )
    run = case.run(tmp_path)
    (linear,) = [n for n, v in run.graph.nodes.items() if v.op in MATRIX_OPS]
    kernel = kernel_of(run, linear)
    split = any(p["runs_when"] != "every step" for p in kernel["passes"])
    assert kernel["steps"] > 1 and split, (
        "precondition: the search did not cut the projection along K: "
        f"grid {kernel['grid']}"
    )
    assert_pattern(run, merged=TAIL, refused=("DRAM", ""))


def test_rotary_never_joins_its_projection(tmp_path):
    """R5.5 (N1) in Llama's form: rotary on a projection split into heads
    reads the heads' halves beside tables of the whole head, two loops of
    different extents, so the merge is not built (iteration space); the
    rotary is a kernel of its own."""
    case = Case(
        "R5.5: rotary on q_proj's heads",
        lambda: Gemm(
            WIDTH,
            WIDTH,
            epilogue=lambda q, y, c, s: rotary(q, heads(y, 4), c, s),
        ),
        lambda: (
            bf16(1, ROWS, WIDTH),
            bf16(1, 1, ROWS, HEAD_SIZE),
            bf16(1, 1, ROWS, HEAD_SIZE),
        ),
        "NF4",
    )
    run = case.run(tmp_path)
    rotary_ops = [n for n in tail_ops(run) if op_kind(run, n) not in MATRIX_OPS]
    (linear,) = [n for n in tail_ops(run) if op_kind(run, n) in MATRIX_OPS]
    projection = kernel_of(run, linear)
    joined = projection is kernel_of(run, rotary_ops[0])
    assert not joined, f"rotary joined its projection: {grouping(run)}"
    assert_pattern(
        run,
        merged=rotary_ops,
        refused=("iteration space", "", "not_built"),
    )
