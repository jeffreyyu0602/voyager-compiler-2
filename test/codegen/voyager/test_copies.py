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


def test_a_stack_can_lie_in_rows_of_an_odd_width(tmp_path):
    """A time step's sines and cosines by turns, and a column that fills up the
    odd width: a row of 129 cannot be seen as pairs. ``model.txt``, which
    nothing runs, names every second element of it from where a half starts."""

    def f(x):
        turns = torch.stack([torch.sin(x), torch.cos(x)], -1).flatten(-2)
        return torch.cat([turns, torch.zeros_like(x[:, :1])], 1)

    compile_model(f, (positive(32, 64),), tmp_path, "BF16")
    model = " ".join((tmp_path / "model.txt").read_text().split())
    window = r"{ int_value: (\d+) } sizes: 32 sizes: 64 strides: 1 strides: 2 "
    assert re.findall(window, model) == ["0", "1"]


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
