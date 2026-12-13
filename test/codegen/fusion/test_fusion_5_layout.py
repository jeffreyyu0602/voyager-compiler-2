"""Pattern tests, category 5 of README.md: layout ops, wherever
they sit.

Views move to the boundary (R5.1); a transpose behind a reduction or a
matrix op stays in its kernel, read by fetch 0 (R5.2); a head-split
permute is stored by the writer (R5.3); an operand transpose or GQA repeat
folds into the load (R5.4); cats and slices are dense pieces and windows
(R5.5); a slice, permute or constant pad on a value a kernel loads is done
by its load, or not built where the load cannot do it (R5.6); a move
behind pointwise ops is lifted to the group's inputs (R5.7); and a kernel
loading through a move never reads a buffer across its in-place write
(R5.8).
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
    ops_of_kind,
    tail_ops,
)
from pattern_templates import (
    BF16,
    SCHEMES,
    SMALL_SCRATCHPAD_BYTES,
    Case,
    Conv,
    Gemm,
    Pointwise,
    accelerator,
    bf16,
    heads,
)

ROWS, WIDTH = 64, 256
# Query heads and the GQA repeat over 2 cached heads.
QUERY_HEADS, KV_HEADS, TOKENS, HEAD_SIZE = 8, 2, 64, 64
# MXNF4's block, and a head dim whose rotary halves are whole blocks.
NF4_BLOCK = 64
LLAMA_HEAD_SIZE = 2 * NF4_BLOCK
# A K the search splits into rounds on SMALL_SCRATCHPAD_BYTES.
CUT_DEPTH = 2048
# A transpose of 4 MiB of bf16, twice the scratchpad: its reader loads it
# tile by tile.
LARGE_ROWS, LARGE_WIDTH = 512, 4096
# A 3-d input whose permute (2, 0, 1) moves its last dim.
CUBE = (64, 32, 64)
# The columns a constant pad adds after the last one.
PAD_COLUMNS = 64
# A [64, 256] input summed in groups of 16 to [64, 16]: a transpose whose
# 16 columns are not a multiple of the BF array's 64 columns.
GROUPS, GROUP_SIZE = 16, 16
# The pass lists of the kernel holding the named op, every grid step: one
# vector pass, two or three; a matrix pass, then a vector pass.
ONE_PASS = {("vector", "every"): 1}
TWO_PASSES = {("vector", "every"): 2}
THREE_PASSES = {("vector", "every"): 3}
MATRIX_THEN_VECTOR = {("matrix", "every"): 1, ("vector", "every"): 1}
# The output features of a GEMM whose result is transposed.
FEATURES = 128
# The heads a GEMM's result of WIDTH features is split into: 64 each.
HEAD_COUNT = 4
# Heads of a projection whose output SMALL_SCRATCHPAD_BYTES cannot hold in
# one tile, even with one scratchpad slot per buffer.
CUT_HEAD_COUNT = 8
# A row reduced in groups of 4: [rows, 256] to [rows, 64].
REDUCED_GROUP = 4
# A [1, 128, 1, 64] input: permute (0, 2, 3, 1) moves its 128 channels last,
# a [128, 64] transpose once the dims of one element are dropped.
CHANNELS_FIRST = (1, 128, 1, 64)
# A conv's channels and image side, the padding of its input and the fill
# of a pad that is not the conv's own (0).
CONV_CHANNELS, CONV_SIDE = 32, 16
CONV_INPUT_PAD = (1, 1, 1, 1)
OTHER_FILL = 1.0
# A conv whose channels fill the BF array's 64 columns, so no host op
# slices padded channels off its result.
WHOLE_ARRAY_CHANNELS = 64
# Every compute op one kernel, and no slice, permute or pad on the host.
LOADED = {"merged": ALL, "no_host_copy": True}
# A cache of CACHE_SLOTS slots along dim 1, the slot a write replaces, the
# scale of what a second write stores, and the rows of the cache a read
# before the write keeps: a run of its leading dim, which the program names
# as a view of the cache.
CACHE_SLOTS = 4
WRITTEN_SLOT = 1
SECOND_SCALE = 4.0
KEPT_ROWS = slice(16, 48)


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
        "R5.1a: a reshape behind a lifted transpose",
        lambda: Pointwise(lambda q, a: torch.exp(F.relu(a).t().reshape(3, 8))),
        lambda: (bf16(3, 8),),
        expect={"merged": ALL},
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
        "R5.5c: two slices on one op",
        lambda: Pointwise(
            lambda q, a: F.relu(a[:, :64]) + a[:, 64:128] * a[:, :64]
        ),
        lambda: (bf16(ROWS, WIDTH),),
        expect={"merged": ALL},
    ),
    Case(
        "R5.5c: a cat piece not a whole number of blocks",
        lambda: Pointwise(
            lambda q, a, c, s: q.qmx(rotary(q, a, c, s), NF4_BLOCK)
        ),
        lambda: tuple(bf16(ROWS, NF4_BLOCK) for _ in range(3)),
        "NF4",
        expect={
            "merged": None,
            "refused": ("fit", "a pass writes one dense run", "rejected"),
        },
    ),
    # The slice is a window of the tile of ``x`` the relu reads whole, so
    # the kernel loads ``x`` once (the DRAM check).
    Case(
        "R5.5d: a slice of an input the kernel also reads whole",
        lambda: Pointwise(
            lambda q, a: F.relu(a)
            + torch.exp(a[:, : WIDTH // 2]).sum(-1, keepdim=True)
        ),
        lambda: (bf16(ROWS, WIDTH),),
        expect={"merged": ALL},
    ),
]


@pytest.mark.parametrize("case", LAYOUTS, ids=lambda c: c.test_id)
def test_layout_op(case, tmp_path):
    """R5.1-R5.5: layout ops move to the boundary, fold into a load or a
    store, or are windows and pieces of dense buffers; what the iteration
    space cannot represent is refused."""
    assert_pattern(case.run(tmp_path), **case.expect)


def test_head_split_on_a_projection_cut_along_heads_and_k(tmp_path):
    """R5.3 at a Llama projection's size: on a scratchpad that cuts the
    projection's output features into tiles of one head and its K into
    rounds, the head split stays in its kernel -- the last round's store
    writes each tile in head order -- so the GEMM and the split are one
    kernel.  The projection has enough heads that a tile of all of them
    does not fit even at one scratchpad slot per buffer.  The input's
    quantize stays apart: merged, the kernel's fastest tiling moves more
    DRAM than the two apart, which the unpriced rule refuses."""
    case = Case(
        "R5.3: head split on a projection cut along heads and K",
        lambda: Gemm(
            CUT_DEPTH,
            CUT_HEAD_COUNT * HEAD_SIZE,
            epilogue=lambda q, y: heads(y, CUT_HEAD_COUNT),
        ),
        lambda: (bf16(1, ROWS, CUT_DEPTH),),
        "NF4",
        {
            "config": accelerator(
                SCHEMES["NF4"], scratchpad_size=SMALL_SCRATCHPAD_BYTES
            )
        },
    )
    run = case.run(tmp_path)
    (linear,) = ops_of_kind(run, *MATRIX_OPS)
    kernel = kernel_of(run, linear)
    split = any(p["runs_when"] != "every step" for p in kernel["passes"])
    # The result tile is the computed value's, [1, rows, heads, head size],
    # which the store writes head-split.
    head_tiles = CUT_HEAD_COUNT // kernel["tile_sizes"]["out"][2]
    assert head_tiles > 1 and split, (
        "precondition: the search did not cut the projection along its "
        f"heads and K: grid {kernel['grid']}"
    )
    assert_pattern(run, merged=TAIL)


def test_rotary_never_joins_its_projection(tmp_path):
    """R5.5 in Llama's form: rotary on a projection split into heads reads
    the heads' halves beside tables of the whole head, two loops of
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


LOADED_MOVES = [
    Case(
        "R5.6: a transpose larger than the scratchpad",
        lambda: Pointwise(lambda q, a: F.relu(a.t())),
        lambda: (bf16(LARGE_ROWS, LARGE_WIDTH),),
        expect=LOADED,
    ),
    Case(
        "R5.6: two windows read by one op",
        lambda: Pointwise(lambda q, a: a[:, : WIDTH // 2] + a[:, WIDTH // 2 :]),
        lambda: (bf16(ROWS, WIDTH),),
        expect=LOADED,
    ),
    Case(
        "R5.6: a permute keeping the last dim",
        lambda: Pointwise(lambda q, a: F.relu(a.permute(1, 0, 2)) * 2.0),
        lambda: (bf16(4, ROWS, WIDTH),),
        expect=LOADED,
    ),
    Case(
        "R5.6: a permute moving the last dim, regrouped by a reshape",
        lambda: Pointwise(
            lambda q, a: F.relu(a.permute(2, 0, 1).reshape(CUBE[2], -1))
        ),
        lambda: (bf16(*CUBE),),
        expect=LOADED,
    ),
    # Fetch 0 steps along the last dim in whole vectors only
    # (VectorFetch.h:244-254), so the DMA gathers every other element on
    # the load (VoyagerDMA.scala:58-71), which reads half of ``x``.
    Case(
        "R5.6: an element-strided slice of an input",
        lambda: Pointwise(lambda q, a: F.relu(a[:, ::2]) * 2.0),
        lambda: (bf16(ROWS, WIDTH),),
        expect=LOADED,
    ),
    Case(
        "R5.6: a constant pad on a GEMM's activation",
        lambda: Gemm(
            WIDTH + PAD_COLUMNS,
            WIDTH,
            prologue=lambda q, x: F.pad(x, (0, PAD_COLUMNS)),
        ),
        lambda: (bf16(1, ROWS, WIDTH),),
        expect=LOADED,
    ),
    Case(
        "R5.6: a conv input padded with the conv's own fill",
        lambda: Conv(
            WHOLE_ARRAY_CHANNELS,
            WHOLE_ARRAY_CHANNELS,
            3,
            prologue=lambda q, x: F.pad(x, CONV_INPUT_PAD),
        ),
        lambda: (bf16(1, WHOLE_ARRAY_CHANNELS, CONV_SIDE, CONV_SIDE),),
        expect=LOADED,
    ),
]


@pytest.mark.parametrize("case", LOADED_MOVES, ids=lambda c: c.test_id)
def test_a_move_at_a_kernel_input_is_done_by_its_load(case, tmp_path):
    """R5.6: a slice (a step per dim included), permute or constant pad on
    an input a kernel loads, vector or matrix, is done by the load (a
    conv's input pad only with the conv's own padding's fill): the reader
    is one kernel, no host op copies the input on DRAM, a view behind the
    move only regroups it, and the kernel reads the bytes the move selects
    (a pad's columns filled on chip)."""
    assert_pattern(case.run(tmp_path), **case.expect)


def divided_by_its_amax_transposed(q, a):
    """``x.t() / amax(|x.t()|)``: the amax and the divide each read
    ``x.t()``."""
    transposed = a.t()
    return transposed / transposed.abs().amax()


def test_readers_kept_apart_each_load_through_the_move(tmp_path):
    """R5.6a: ``x.t()`` read by two kernels that stay apart -- the amax, a
    reduction to one value, is read inside the divide's group (R3.2) --
    is loaded through the transpose by each kernel: no host op copies
    ``x``, and each kernel reads ``x`` once."""
    case = Case(
        "R5.6a: x.t() read by an amax and a divide",
        lambda: Pointwise(divided_by_its_amax_transposed),
        lambda: (bf16(ROWS, WIDTH),),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("membership", "read inside the group"),
        no_host_copy=True,
    )


def transposed_read_twice(q, a):
    """``t = x.t()`` read by ``relu`` and by ``exp``."""
    transposed = a.t()
    return F.relu(transposed), torch.exp(transposed)


def test_readers_through_one_move_merge_and_load_once(tmp_path):
    """R5.6b: ``t = x.t()`` read by ``relu`` and ``exp``, which merge: the
    copies of the move each reader takes meet in one kernel, which loads
    ``x`` once, and no host op copies it."""
    case = Case(
        "R5.6b: relu(t), exp(t) for t = x.t()",
        lambda: Pointwise(transposed_read_twice),
        lambda: (bf16(ROWS, WIDTH),),
    )
    assert_pattern(case.run(tmp_path), merged=ALL, no_host_copy=True)


def test_a_conv_input_padded_with_another_fill_stays_a_host_pad(tmp_path):
    """R5.6c: a conv's input load pads with the fill of the conv's own
    padding, so a pad of the input with another fill is not built (the
    Voyager README, Operands): it stays a host op, the conv loads the
    padded value, and the values and DRAM bytes are right (the conv's
    kernel reads the padded tensor, which the host wrote)."""
    case = Case(
        "R5.6c: a conv input padded with another fill",
        lambda: Conv(
            CONV_CHANNELS,
            CONV_CHANNELS,
            3,
            prologue=lambda q, x: F.pad(x, CONV_INPUT_PAD, value=OTHER_FILL),
        ),
        lambda: (bf16(1, CONV_CHANNELS, CONV_SIDE, CONV_SIDE),),
    )
    assert_pattern(
        case.run(tmp_path), merged=None, refused=("legal passes", "a fill of")
    )


def linear_with_a_strided_bias(q, a, weight, bias):
    """``linear(x, w, b[::2])``: the bias read through an element-strided
    slice."""
    return F.linear(a, weight, bias[::2])


def test_a_slice_of_a_gemm_bias_stays_a_host_op(tmp_path):
    """R5.6d: a GEMM's bias, scales and CSR arrays load a swap of their
    last two dims only (and a repeat), so a slice of the bias is not built
    (Voyager README, Operands): the slice stays a host op and the GEMM
    loads the sliced bias."""
    case = Case(
        "R5.6d: a GEMM's bias read through a strided slice",
        lambda: Pointwise(linear_with_a_strided_bias),
        lambda: (
            bf16(ROWS, WIDTH),
            bf16(FEATURES, WIDTH),
            bf16(2 * FEATURES),
        ),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=(
            "legal passes",
            "doing other than the swap of its last two dims",
            "not_built",
        ),
    )


LIFTED = [
    Case(
        "R5.7: a transpose lifted over a tensor mul",
        lambda: Pointwise(lambda q, a, w: torch.exp((a * w).t())),
        lambda: (bf16(ROWS, WIDTH), bf16(ROWS, WIDTH)),
        expect={"passes": ("exp", ONE_PASS)},
    ),
    Case(
        "R5.7: a transpose lifted over a broadcast row",
        lambda: Pointwise(lambda q, a, w: torch.exp((a * w).t())),
        lambda: (bf16(ROWS, WIDTH), bf16(WIDTH)),
        expect={"passes": ("exp", ONE_PASS)},
    ),
    Case(
        "R5.7: a transpose between elementwise ops",
        lambda: Pointwise(lambda q, a, b: F.relu(a).t() + b),
        lambda: (bf16(ROWS, WIDTH), bf16(WIDTH, ROWS)),
        expect={"passes": ("add", ONE_PASS)},
    ),
    Case(
        "R5.7d: a window of a window",
        lambda: Pointwise(
            lambda q, a: torch.exp(F.relu(a)[:, 16:144][:, 8:72])
        ),
        lambda: (bf16(ROWS, WIDTH),),
    ),
]


@pytest.mark.parametrize("case", LIFTED, ids=lambda c: c.test_id)
def test_a_move_behind_pointwise_ops_is_lifted_to_the_input(case, tmp_path):
    """R5.7: a slice or transpose behind pointwise ops moves to the group's
    input, onto every tensor operand, a broadcast one too, where the load
    does it (R5.6), and slices behind one another compose into one window:
    one kernel, and no host op copies an operand.  Where a case states its
    pass list, the pointwise ops run in it."""
    assert_pattern(
        case.run(tmp_path), merged=ALL, no_host_copy=True, **case.expect
    )


def quantized_and_read_transposed(q, a):
    """``qmx(x)``'s scales returned, its data read through a transpose."""
    scales, data = q.qmx(a, NF4_BLOCK)
    return scales, data.t() * 0.5


def test_a_move_is_not_lifted_over_an_op_naming_an_axis(tmp_path):
    """R5.7a: a transpose behind a ``quantize_mx``, which blocks along the
    axis it names, is not lifted over it (lifted, the blocks would run
    along the other axis): it stays behind the quantize, read by fetch 0
    in a pass of its own (R5.2)."""
    case = Case(
        "R5.7a: a transpose behind a quantize_mx",
        lambda: Pointwise(quantized_and_read_transposed),
        lambda: (bf16(ROWS, WIDTH),),
    )
    assert_pattern(
        case.run(tmp_path), merged=ALL, passes=("quantize_mx", TWO_PASSES)
    )


def test_a_pad_is_never_lifted(tmp_path):
    """R5.7b: ``relu(pad(x + 1, (0, 64)))``: the pad is not lifted over
    the add, which would put ones in the padded columns; the relu's
    kernel loads the add's result through the pad (R5.6), so no host op
    pads it on DRAM and the padded columns hold zeros."""
    case = Case(
        "R5.7b: relu(pad(x + 1))",
        lambda: Pointwise(
            lambda q, a: F.relu(F.pad(a + 1.0, (0, PAD_COLUMNS)))
        ),
        lambda: (bf16(ROWS, WIDTH),),
    )
    assert_pattern(case.run(tmp_path), merged=None, no_host_copy=True)


def squared_then_transposed(q, a):
    """``relu((e * e).t())`` with ``e = exp(a)``: the multiply reads ``e``
    as both its operands."""
    e = torch.exp(a)
    return F.relu((e * e).t())


def test_lift_over_an_op_reading_one_value_twice(tmp_path):
    """R5.7c: a transpose behind ``e * e`` is lifted over the multiply,
    which takes its one operand through the transpose once, and over the
    ``exp`` to the input, whose load does it: one kernel, no host copy
    (fusion README, One loop per kernel, step 4)."""
    case = Case(
        "R5.7c: a lift over an op reading one value twice",
        lambda: Pointwise(squared_then_transposed),
        lambda: (bf16(ROWS, WIDTH),),
    )
    assert_pattern(case.run(tmp_path), merged=ALL, no_host_copy=True)


def test_a_transpose_fetch_0_cannot_read_is_loaded_by_its_reader(tmp_path):
    """R5.2a: ``sum(x.view(64, 16, 16), 2).t() + y``: fetch 0 swaps the
    last two dims only when both are multiples of the array's columns, so
    the sum and the add stay two kernels (legal passes), and the add's
    kernel loads the stored sum through the transpose (R5.6): no host op
    copies it."""
    case = Case(
        "R5.2a: a transpose of a [64, 16] sum",
        lambda: Pointwise(
            lambda q, a, y: a.view(ROWS, GROUPS, GROUP_SIZE).sum(2).t() + y
        ),
        lambda: (bf16(ROWS, WIDTH), bf16(GROUPS, ROWS)),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=("legal passes", "permutes"),
        no_host_copy=True,
    )


def transposed_product(q, a, w):
    """``relu(matmul(x, w).t())``."""
    return F.relu(torch.matmul(a, w).t())


def test_a_transpose_behind_a_matmul_is_read_by_fetch_0(tmp_path):
    """R5.2b: ``relu(matmul(x, w).t())``: the transpose of the product
    moves behind the relu into the store: the matmul and the relu are one
    kernel, one matrix pass with the relu on its output."""
    case = Case(
        "R5.2b: relu(matmul(x, w).t())",
        lambda: Pointwise(transposed_product),
        lambda: (bf16(ROWS, WIDTH), bf16(WIDTH, FEATURES)),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=ALL,
        passes=("matmul", {("matrix+vector", "every"): 1}),
    )


def summed_transposed_plus(q, a, y):
    """``sum(x.view(rows, 64, 4), 2).t() + y``."""
    return a.view(a.shape[0], -1, REDUCED_GROUP).sum(2).t() + y


def reduction_transposed_beside(rows, passes):
    """``summed_transposed_plus`` on ``[rows, 256]``, expecting one kernel
    running in ``passes``."""
    reduced = WIDTH // REDUCED_GROUP
    return Case(
        f"R5.2c: a transpose of {rows} rows beside a side operand",
        lambda: Pointwise(summed_transposed_plus),
        lambda: (bf16(rows, WIDTH), bf16(reduced, rows)),
        expect={"merged": ALL, "passes": ("sum", passes)},
    )


BESIDE_A_SIDE_OPERAND = [
    reduction_transposed_beside(ROWS, TWO_PASSES),
    reduction_transposed_beside(2 * ROWS, THREE_PASSES),
]


@pytest.mark.parametrize("case", BESIDE_A_SIDE_OPERAND, ids=lambda c: c.test_id)
def test_a_transposed_read_beside_a_side_operand(case, tmp_path):
    """R5.2c: a transpose behind a reduction stays in the merged kernel,
    read by fetch 0 swapping the last two dims; fetch 0 delivers such a
    tile in tile order and fetches 1 and 2 row-major, so the add reading
    ``y`` shares the transpose's pass only when the source has as many
    rows as the array's columns (64): otherwise the transpose takes a pass
    of its own."""
    assert_pattern(case.run(tmp_path), **case.expect)


def head_split_plus(q, y, b):
    """The GEMM's result split into heads, plus ``b``."""
    return heads(y, HEAD_COUNT) + b


def test_a_head_split_result_is_read_by_its_epilogue(tmp_path):
    """R5.3b: a GEMM's result viewed into heads and transposed, then added
    to ``b``: the add reads the result through the view and the permute,
    which stay in the GEMM's kernel and fetch 0 reads, so the GEMM and the
    add are one kernel, a matrix pass then a vector pass."""
    case = Case(
        "R5.3b: head split + b",
        lambda: Gemm(WIDTH, WIDTH, epilogue=head_split_plus),
        lambda: (
            bf16(1, ROWS, WIDTH),
            bf16(1, HEAD_COUNT, ROWS, WIDTH // HEAD_COUNT),
        ),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=ALL,
        passes=("linear", MATRIX_THEN_VECTOR),
    )


def normed_channels_last(q, a):
    """``relu(layer_norm(x).permute(0, 2, 3, 1))``, sdxl's move of the
    channels last after its norm."""
    normed = F.layer_norm(a, (CHANNELS_FIRST[-1],))
    return F.relu(normed.permute(0, 2, 3, 1))


def test_a_rank_4_permute_is_read_as_the_transpose_of_its_tile(tmp_path):
    """R5.2d: ``permute(0, 2, 3, 1)`` of a ``[1, 128, 1, 64]`` norm result
    is, with its dims of one element dropped, a ``[128, 64]`` transpose,
    which fetch 0 reads: the norm and the relu are one kernel, the norm's
    pass then the pass reading the transpose."""
    case = Case(
        "R5.2d: relu(layer_norm(x).permute(0, 2, 3, 1))",
        lambda: Pointwise(normed_channels_last),
        lambda: (bf16(*CHANNELS_FIRST),),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=ALL,
        passes=("layer_norm", TWO_PASSES),
    )


class CacheReadBeforeWrite(torch.nn.Module):
    """``exp`` of a cache read through a transpose, then slot ``position``
    of the cache written in place with ``index_copy_``, then the exp's
    result scaled: the scale runs after the write and reads the cache's
    old contents."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "cache", torch.randn(ROWS, CACHE_SLOTS, WIDTH, dtype=BF16)
        )

    def forward(self, x, position):
        old = torch.exp(self.cache.transpose(0, 1))
        self.cache.index_copy_(1, position, x.unsqueeze(1))
        return old * 2.0


def test_a_cache_read_through_a_move_before_its_write(tmp_path):
    """R5.8a: a kernel that loads through a move never reads a cache's old
    contents after the cache was written in place: ``exp(cache.t())`` read
    before an ``index_copy_`` and scaled after it holds the old slot, and
    the cache holds the new one.  A kernel merging the exp and the scale
    stands after the write, so it may not load the cache through the
    transpose: the move is read before the write."""
    case = Case(
        "R5.8a: a cache read through a transpose before its write",
        CacheReadBeforeWrite,
        lambda: (bf16(ROWS, WIDTH), torch.tensor([WRITTEN_SLOT])),
    )
    assert_pattern(case.run(tmp_path), merged=None)


class InputCacheReadBeforeWrite(torch.nn.Module):
    """``exp`` of a cache passed as a graph input, read through a
    transpose, then slot ``WRITTEN_SLOT`` of the cache written in place,
    then the exp's result scaled after the write."""

    def forward(self, cache, x):
        old = torch.exp(cache.transpose(0, 1))
        cache[:, WRITTEN_SLOT : WRITTEN_SLOT + 1] = x.unsqueeze(1)
        return old * 2.0


def test_an_input_cache_read_through_a_move_before_its_write(tmp_path):
    """R5.8b: as R5.8a, with the cache a graph input written in place: the
    result holds the old slot and the input the new one, and the move is
    not taken into the kernel that stands after the write (NOT BUILT,
    "buffer write"; fusion README, Layout ops), so the write stays in
    place."""
    case = Case(
        "R5.8b: an input cache read through a transpose before its write",
        InputCacheReadBeforeWrite,
        lambda: (bf16(ROWS, CACHE_SLOTS, WIDTH), bf16(ROWS, WIDTH)),
    )
    assert_pattern(
        case.run(tmp_path), merged=None, refused=("buffer write", "")
    )


class CacheRowsReadBeforeWrite(torch.nn.Module):
    """``exp`` of a run of the cache's leading rows, then slot
    ``WRITTEN_SLOT`` of the cache written in place, then the exp's result
    scaled after the write."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "cache", torch.randn(ROWS, CACHE_SLOTS, WIDTH, dtype=BF16)
        )

    def forward(self, x, position):
        old = torch.exp(self.cache[KEPT_ROWS])
        self.cache.index_copy_(1, position, x.unsqueeze(1))
        return old * 2.0


def _cache_loads_after_write(model_txt, buffer):
    """The ``async_load``s of ``model.txt`` that read ``buffer`` after the
    first in-place ``index_put_`` into it, in program order."""
    lines = model_txt.splitlines()
    written, found = False, []
    for index, line in enumerate(lines):
        if 'target: "aten::index_put_"' in line:
            written = True
        if written and 'key: "src"' in line:
            box = "".join(lines[index : index + 6])
            if f'node: "{buffer}"' in box:
                found.append(index)
    return found


def test_cache_rows_read_before_a_write_are_read_before_it(tmp_path):
    """R5.8c: as R5.8a, with the move a run of the cache's leading rows,
    which the program names as a view of the cache rather than a copy:
    the result holds the old slot, and no kernel of ``model.txt`` loads
    the cache after the in-place write (fusion README, Layout ops: a
    kernel never reads a buffer's contents across its write)."""
    case = Case(
        "R5.8c: cache rows read before its write",
        CacheRowsReadBeforeWrite,
        lambda: (bf16(ROWS, WIDTH), torch.tensor([WRITTEN_SLOT])),
    )
    run = case.run(tmp_path)
    model_txt = (run.output_dir / "model.txt").read_text()
    late = _cache_loads_after_write(model_txt, "cache")
    assert not late, f"model.txt loads the cache after its write: {late}"
    assert_pattern(run, merged=None)


class CacheReadBetweenWrites(torch.nn.Module):
    """Slot ``position`` written, the cache read through a transpose, slot
    ``position + 1`` written, then the read scaled after both writes: the
    result holds the first write and not the second."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "cache", torch.randn(ROWS, CACHE_SLOTS, WIDTH, dtype=BF16)
        )

    def forward(self, x, position):
        self.cache.index_copy_(1, position, x.unsqueeze(1))
        middle = torch.exp(self.cache.transpose(0, 1))
        self.cache.index_copy_(1, position + 1, x.unsqueeze(1) * SECOND_SCALE)
        return middle * 2.0


def test_a_cache_read_between_two_writes(tmp_path):
    """R5.8d: a kernel loading the cache through a move between two
    in-place writes, standing after the second, reads what the first left
    and not what the second wrote (fusion README, Layout ops)."""
    case = Case(
        "R5.8d: a cache read through a transpose between two writes",
        CacheReadBetweenWrites,
        lambda: (bf16(ROWS, WIDTH), torch.tensor([WRITTEN_SLOT])),
    )
    assert_pattern(case.run(tmp_path), merged=None)
