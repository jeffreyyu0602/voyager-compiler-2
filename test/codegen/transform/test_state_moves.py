"""What a program reads of a state is what the state held at that point, also
if the state is written later in the program.

``compile_model`` compares the states with those of the transformed graph,
which hides a fault of a graph pass, so these are compared with the module."""

import pytest
import torch
from helpers import (
    BF16,
    as_tuple,
    bf16,
    cloned,
    compile_model,
    held_values,
    restore,
)

from voyager_compiler.backend.trainium import TRN2

ROWS, FEATURES = 64, 64
# The rows that a write of a part takes.
PART = slice(8)


class States(torch.nn.Module):
    """Two states and a ``step`` that reads and writes them."""

    def __init__(self, step):
        super().__init__()
        self.step = step
        self.register_buffer("previous", bf16(1, ROWS, FEATURES))
        self.register_buffer("older", bf16(1, ROWS, FEATURES))

    def forward(self, x):
        return self.step(self.previous, self.older, x)


def save_then_move(previous, older, x):
    saved = previous.clone()
    previous.copy_(x * 3)
    older.copy_(saved)
    return x + 1


def return_the_moved(previous, older, x):
    moved = older.copy_(previous)
    previous.copy_(x * 3)
    return moved


def keep_a_copy_between_writes(previous, older, x):
    previous[:, PART] = x[:, PART]
    kept = previous.to(previous.dtype, copy=True)
    previous.copy_(older)
    return kept


def join_then_move(previous, older, x):
    joined = torch.cat([previous], 1)
    previous.copy_(x * 3)
    older.copy_(joined)
    return x + 1


def write_into_the_moved(previous, older, x):
    moved = older.copy_(previous)
    older[:, PART] = x[:, PART]
    return moved - previous


def in_rows(value):
    """A clone as models write one that a view follows."""
    return value.clone(memory_format=torch.contiguous_format)


def keep_rows_of_a_clone(previous, older, x):
    kept = in_rows(previous)[:, PART]
    previous.copy_(x * 3)
    return kept


def keep_a_clone_of_the_updated_rows(previous, older, x):
    kept = in_rows(previous[:, PART])
    previous[:, PART] = x[:, PART]
    return kept, previous + x


def keep_a_clone_of_an_input(previous, older, x):
    kept = in_rows(x)
    x.copy_(previous * 3)
    return kept


@pytest.mark.parametrize("config", [None, TRN2], ids=["voyager", "trn2"])
@pytest.mark.parametrize(
    "step",
    [
        save_then_move,
        return_the_moved,
        keep_a_copy_between_writes,
        join_then_move,
        write_into_the_moved,
        keep_rows_of_a_clone,
        keep_a_clone_of_the_updated_rows,
        keep_a_clone_of_an_input,
    ],
)
def test_a_state_is_read_as_it_was_before_a_later_write(step, config, tmp_path):
    """Trainium's passes find the shape of a write by running it, which must
    not write the state either."""
    model, x = States(step).to(BF16), bf16(1, ROWS, FEATURES)
    start = held_values(model)
    expected = as_tuple(model(*cloned([x])))
    written = held_values(model)
    restore(model, start)

    graph = compile_model(model, (x,), tmp_path, config=config).graph_module
    # A state that no step writes can be stored as a constant instead.
    names = start.keys() & held_values(graph).keys()
    restore(graph, {name: start[name] for name in names})
    results = as_tuple(graph(*cloned([x])))

    for want, got in zip(expected, results, strict=True):
        torch.testing.assert_close(got.reshape(want.shape), want)
    held = held_values(graph)
    for name in names:
        torch.testing.assert_close(held[name], written[name], msg=name)


def sum_below(x, weight):
    return x + 1, x @ weight


def product_below(x, weight):
    return x @ weight, x + 1


@pytest.mark.parametrize("config", [None, TRN2], ids=["voyager", "trn2"])
@pytest.mark.parametrize("make", [sum_below, product_below])
def test_what_is_written_over_a_value_is_stored_last(make, config, tmp_path):
    """A kernel stores its results in the order of its passes, step by step, and
    each step here would write over rows that the next one stores. So the new
    value has a place of its own, and is copied over the old one."""

    def model(x, weight):
        value, over = make(x, weight)
        return torch.slice_scatter(value, over[:-8], start=8)

    inputs = bf16(4096, 1024), bf16(1024, 1024) / 8
    compile_model(model, inputs, tmp_path, config=config, priced=False)
