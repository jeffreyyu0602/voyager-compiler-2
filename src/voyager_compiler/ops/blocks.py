"""Blocks of rows that start where a table says.

What multiplies each group of rows by a matrix of its own (``grouped_mm``) runs
on blocks of so many rows, each of one group.  A group's last block can reach
into the next group: ``scatter_blocks`` writes the blocks in turn, so the next
group's own block is written over that part.

This module is a leaf, as ``layout`` is.
"""

import torch

_FRAGMENT = torch.library.Library("quantized_ops", "FRAGMENT")
_FRAGMENT.define(
    "gather_blocks(Tensor input, Tensor first, int size) -> Tensor"
)
_FRAGMENT.define(
    "scatter_blocks(Tensor input, Tensor first, int rows) -> Tensor"
)


@torch.library.impl(_FRAGMENT, "gather_blocks", "CompositeExplicitAutograd")
def _gather_blocks(input, first, size):
    """``size`` rows of ``input`` from each of ``first`` on, ``[B, size, ..]``;
    zeros behind its last row."""
    places = first.reshape(-1, 1).long() + torch.arange(size)
    is_row = places < len(input)
    blocks = input[places.clamp(max=len(input) - 1)]
    return blocks * is_row.reshape(*is_row.shape, *[1] * (input.dim() - 1)).to(
        input.dtype
    )


@torch.library.impl(_FRAGMENT, "scatter_blocks", "CompositeExplicitAutograd")
def _scatter_blocks(input, first, rows):
    """The first ``rows`` rows that the blocks ``[B, size, ..]`` of ``input``
    give, each from its place in ``first`` on, a later one over an earlier."""
    size = input.shape[1]
    out = input.new_zeros(rows + size, *input.shape[2:])
    for block, start in zip(input, first.reshape(-1).tolist()):
        if start < rows:
            out[start : start + size] = block
    return out[:rows]


@torch.library.register_fake("quantized_ops::gather_blocks")
def _(input, first, size):
    return input.new_empty(first.numel(), size, *input.shape[1:])


@torch.library.register_fake("quantized_ops::scatter_blocks")
def _(input, first, rows):
    return input.new_empty(rows, *input.shape[2:])
