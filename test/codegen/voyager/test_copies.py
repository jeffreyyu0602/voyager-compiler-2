"""What one copy of the DMA does, and what it costs
(``backend/voyager/planner/README.md``, sections 3 and 7)."""

import math
import re

import pytest
import torch
import torch.nn.functional as F
from fusion_record import assert_pattern, host_copies
from helpers import Linears, bf16, compile_model, positive

ROWS, WIDTH = 64, 256


def test_an_input_read_in_two_orders_is_loaded_twice(tmp_path):
    def f(x):
        return F.relu(x) + x.t()

    inputs = (bf16(WIDTH, WIDTH),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, no_host_copy=True)
    assert run.dram_bytes == 3 * WIDTH * WIDTH * 2


def test_a_stored_value_that_is_repeated_is_repeated_by_its_load(tmp_path):
    """``exp`` of each head once would do, but no store repeats it."""

    def f(x):
        heads = x.unsqueeze(2).expand(4, 8, 2, 64)
        return torch.exp(heads.reshape(4, 16, 64))

    run = compile_model(f, (positive(4, 8, 64),), tmp_path)
    assert len(run.kernels) == 1
    (line,) = run.lines("aten.exp")
    assert "tensor<4x8x2x64xbf16>" in line


def test_a_repeat_stands_behind_the_op_it_repeats(tmp_path):
    """Ahead of it ``silu`` would compute each element of the heads twelve
    times, and the two ops would be cheaper apart."""

    def f(x, scales):
        rows = F.silu(x).permute(0, 2, 1)[:, :, 256:512]
        heads = rows.reshape(1, 128, 2, 1, 128).expand(1, 128, 2, 12, 128)
        return heads.reshape(1, 128, 24, 128) * scales

    inputs = positive(1, 768, 128), positive(1, 128, 24, 1)
    run = compile_model(f, inputs, tmp_path)
    assert len(run.kernels) == 1
    (silu,) = run.lines("aten.silu", run.nest)
    assert "x12x" not in silu.split(" : ")[1]


def test_a_padded_element_is_a_tile(tmp_path):
    """One element is a number of the instruction, but not with zeros around it.
    A number has no rows: a pass that repeats it repeats the row beside it."""

    def f(x, y):
        repeated = y.repeat_interleave(64, 1).repeat_interleave(2, 0)
        return x + F.pad(y, (0, 63)), repeated * x[:1]

    run = compile_model(f, (positive(16, 64), positive(1, 1)), tmp_path)
    assert run.ops == [["add", "mul"]]
    assert not host_copies(run)


def test_a_scale_of_one_element_is_loaded(tmp_path):
    """One row that is one block wide has a single scale. The unit reads it from
    the scratchpad like any other, and not where another kernel stored it."""
    model = Linears(
        lambda linears, x: (linears[0](x), linears[1](x)), [(16, 64), (16, 32)]
    )
    run = compile_model(model, (bf16(1, 16),), tmp_path, "MXINT8")
    stored = r"%(\w+) = voyager.alloc\(\[1, 1\], fp8_e8m0, dram\)"
    (scale,) = re.findall(stored, run.nest)
    assert f"voyager.async_load(%{scale}, " in run.nest


def with_zeros_between(image):
    pixels = image.reshape(1, 64, 8, 1, 7, 1)
    padded = F.pad(pixels, (0, 2, 0, 0, 0, 2))
    return padded.reshape(64, 24, 21) * 3


def twice_as_large(image):
    large = F.interpolate(image, scale_factor=2, mode="nearest")
    return F.avg_pool2d(large, 3, 1)


@pytest.mark.parametrize(
    "f, shape, commands",
    [(twice_as_large, (1, 64, 16, 16), 2), (with_zeros_between, (64, 8, 7), 8)],
    ids=["repeated_both_ways", "padded_both_ways"],
)
def test_a_copy_of_four_loops_is_cut_into_commands(
    f, shape, commands, tmp_path
):
    """One command of the DMA copies a run in three loops. A load that has
    rows, columns and one loop more for each is one command for each step of
    its smallest loops, and so is that of the next step, which stands behind
    the condition that there is one."""
    # Of a padded image a tile has 4 of the 8 rows: 4 commands for the first
    # one, and 4 for that of the next step.
    compile_model(f, (bf16(*shape),), tmp_path, "BF16")
    program = (tmp_path / "synchronized.txt").read_text()
    assert program.count("async_load(%inputs_0_") == commands


# Cats


def test_a_pass_writes_no_cut_vector_into_a_cat(tmp_path):
    """The halves of a rotary on 64 elements are half a vector each."""

    def rotary(linears, x, cos, sin):
        turned = torch.cat((-x[..., 32:], x[..., :32]), dim=-1)
        return linears[0](x * cos + turned * sin)

    inputs = tuple(bf16(ROWS, 64) for _ in range(3))
    model = Linears(rotary, [(64, 64)])
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    refused = "legal passes", "a pass writes a piece of a cat"
    assert_pattern(run, merged=None, refused=refused)


def test_one_value_in_two_places_of_a_cat_is_written_to_both(tmp_path):
    def f(x, weight):
        twice = torch.relu(x).repeat_interleave(2, 0)
        return torch.cat([twice, twice], 1) @ weight

    run = compile_model(f, (positive(2, 16, 128), positive(128, 144)), tmp_path)
    assert run.ops == [["relu", "matmul"]]


def test_a_tile_whose_rows_lie_apart_in_a_cat_keeps_its_shape(tmp_path):
    """A copy brings one box: a tile is stored in another shape than it has
    only where its rows follow each other."""

    def f(x):
        scores = (x @ x.transpose(-1, -2)).reshape(6, 4, 32)
        return torch.cat([scores, scores], 1)

    compile_model(f, (positive(3, 16, 64) / 8,), tmp_path, "BF16")


def by_turns(first, second):
    return torch.stack([first, second], -1).flatten(-2)


def sines_and_cosines(x):
    return by_turns(torch.sin(x), torch.cos(x))


def four_times(x):
    twice = by_turns(x, x)
    return by_turns(twice, twice)


@pytest.mark.parametrize(
    "stack, windows",
    [
        (sines_and_cosines, [("0", "2"), ("1", "2")]),
        (four_times, [("0", "4"), ("2", "4")]),
    ],
)
def test_a_stack_can_lie_in_rows_of_an_odd_width(stack, windows, tmp_path):
    """A time step's sines and cosines by turns, or a stack in a stack, and a
    column that fills up the odd width: a row of 129 cannot be seen as pairs.
    ``model.txt``, which nothing runs, names every second or fourth element of
    it from where a piece starts."""

    def f(x):
        return torch.cat([stack(x), torch.zeros_like(x[:, :1])], 1)

    compile_model(f, (positive(32, 64),), tmp_path, "BF16")
    model = " ".join((tmp_path / "model.txt").read_text().split())
    window = (
        r"{ int_value: (\d+) } sizes: 32 sizes: 64 strides: 1 strides: (\d) "
    )
    assert re.findall(window, model) == windows


def in_the_second_cat(x):
    """The first one cannot hold it: the rows of a batch would have a gap
    behind them, and the program returns them in another shape."""
    y = torch.sigmoid(x)
    joined = torch.cat([y, y], 1)
    return y.reshape(-1, 32), joined, by_turns(x, y)


def in_no_cat(x):
    """The same, for a value that the cat sees through a view."""
    y = torch.sigmoid(x.reshape(-1, 128)).reshape(x.shape)
    joined = torch.cat([y, y], 1)
    return y.reshape(-1, 32), by_turns(joined, joined)


def in_a_stack_in_a_stack(x):
    y = torch.sigmoid(x)
    twice = by_turns(y, y)
    return y.reshape(-1, 128)[:8], by_turns(twice, twice), twice.mean(2)


@pytest.mark.parametrize(
    "f, lies_apart",
    [
        (in_the_second_cat, True),
        (in_no_cat, False),
        (in_a_stack_in_a_stack, True),
    ],
)
def test_a_value_is_priced_in_the_cat_that_holds_it(f, lies_apart, tmp_path):
    """In a stack each element lies on its own and takes a cycle. Fusion and
    the loop nests have to agree on the cat (``helpers.py`` compares the price
    with the count)."""
    x = bf16(4, 3, 128)
    run = compile_model(f, (x,), tmp_path, "BF16")
    cycles = 1e6 * run.kernels[0]["pred_ms"]
    assert (cycles > x.numel()) == lies_apart


# What short pieces cost


def test_a_load_takes_a_cycle_for_each_short_piece(tmp_path):
    """The DMA asks for every second element alone, one a cycle. How much
    longer that takes depends on the DRAM, so the prediction leaves it out."""
    pieces = 16384

    def f(x):
        return torch.exp(x[1::2])

    run = compile_model(f, (positive(2 * pieces),), tmp_path)
    (kernel,) = run.kernels
    assert pieces <= round(1e6 * kernel["pred_ms"]) < 1.2 * pieces


def rows_ahead_of_a_stack(x):
    """Two loads bring each element to two neighbours on chip, and pad the rows
    below."""
    padded = F.pad(x, (0, 0, 0, 8))
    own = torch.exp(torch.sigmoid(padded))
    return own, torch.stack([padded, padded], -1).flatten(-2) * 2


def column_in_a_cat(x):
    """The load fills one column of the 63 that the first piece has."""
    return torch.cat([F.pad(x, (0, 62)), x], 1) * 2


@pytest.mark.parametrize(
    "f, shape",
    [(rows_ahead_of_a_stack, (32, 1024)), (column_in_a_cat, (1280, 1))],
)
def test_a_padded_load_of_short_pieces_takes_as_long(f, shape, tmp_path):
    """The price is that of the pieces, not of a tile end to end (``helpers.py``
    compares it with the count)."""
    run = compile_model(f, (positive(*shape),), tmp_path, "BF16")
    (kernel,) = run.kernels
    assert 1e6 * kernel["pred_ms"] > 2 * math.prod(shape)


@pytest.mark.parametrize(
    "pieces",
    [
        lambda x, y, scale: (torch.cat([x, y], 2) * scale, x + 1),
        lambda x, y, scale: (x + 1, torch.cat([x, y], 2) * scale),
        lambda x, y, scale: (torch.cat([x, x], 2) * scale, x),
    ],
    ids=["first", "last", "one_tensor"],
)
def test_a_cat_in_a_cat_is_there_on_its_own_steps(pieces, tmp_path):
    """The outer cat is only a result, whose pieces have steps of their own;
    the pieces of the inner one, which is on chip, share the steps of that."""
    width = 256

    def f(x, y, scale, scales):
        return torch.cat(pieces(x, y, scale), 2) * scales

    map_shape = (4, 32, width)
    operands = bf16(*map_shape), bf16(*map_shape), bf16(4, 1, 2 * width)
    compile_model(f, (*operands, bf16(4, 32, 3 * width)), tmp_path, "BF16")


def padded_rows(x):
    return F.pad(x, (0, 16)).reshape(256, 64)


def padded_and_repeated(x):
    return F.pad(x[:32], (0, 40)).repeat_interleave(3, 1)


@pytest.mark.parametrize("piece", [padded_rows, padded_and_repeated])
def test_a_load_behind_padding_is_priced_for_the_rows_of_its_tile(
    piece, tmp_path
):
    """The rows of a padded piece of a cat lie apart on chip by the padding,
    too, not by the elements that are loaded of each (``helpers.py`` compares
    the price with the count)."""

    def f(x, y):
        v = piece(x)
        return torch.cat([v, v], 1) + y

    x = bf16(512, 16)
    y = bf16(1, 2 * piece(x).shape[1])
    run = compile_model(f, (x, y), tmp_path, "BF16")
    assert not host_copies(run)


def test_a_swap_into_a_cat_is_priced_for_the_rows_there(tmp_path):
    """The store swaps rows and columns, and what a swap takes depends on how
    far apart the rows start: 240 elements in the cat, not 120 (``helpers.py``
    compares the price with the count)."""
    rows, columns = 15, 8

    def f(image, other):
        pooled = F.max_pool2d(image[None], 2)[0]
        return torch.cat([pooled, other], 1)

    image = bf16(64, 2 * rows, 2 * columns)
    run = compile_model(f, (image, bf16(64, rows, columns)), tmp_path, "BF16")
    assert run.ops == [["max_pool2d"]]


def test_a_slice_out_of_a_stack_takes_a_cycle_for_each_element(tmp_path):
    """``y`` is every second element of the stack and stored nowhere else."""
    rows = slice(166, 441)

    def f(x, u):
        y = torch.exp(x)
        stack = torch.stack([x, y], -1).flatten(-2)
        return y.reshape(-1, 96)[rows] * u, stack

    run = compile_model(f, (positive(64, 8, 96), positive(1, 96)), tmp_path)
    (product,) = [one for one in run.kernels if one["ops"] == ["mul"]]
    assert product["pred_ms"] * 1e6 > (rows.stop - rows.start) * 96
