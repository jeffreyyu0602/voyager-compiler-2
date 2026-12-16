"""How each on-chip buffer a Trainium builder allocates is laid out on the
partitions, stated by the builder as it builds the kernel
(``LAYOUT_META``), so the NKI writer (``emit.py``) only reads it.

A buffer is laid out ``ROWS`` -- its leading dims flattened into rows, row
``r`` on partition ``r % 128`` -- unless a builder states otherwise: the
shared kernels' builders state ``Replicated`` for a tile an instruction
reads beside tiles of more rows (``hardware.copied_tiles``), which the
partitions it is read on must hold, since an engine reads an operand on
the partitions it computes on (row ``p % rows`` on partition ``p``);
``Spread`` for the tiles of a kernel its fit cut across the partitions
(``TrainiumPlacement.spread_parts``), and ``Split`` for a conv's tiles,
their channels on the partitions.
"""

import math
from dataclasses import dataclass

import torch
from torch.fx import traceback as fx_traceback

from voyager_compiler.codegen.tiling import MemoryLevel

# Stamped on each on-chip ``voyager.alloc``: its layout.
LAYOUT_META = "trn_layout"
# What a builder records on each op of an instruction it writes
# (``instruction``), in the op's ``meta["custom"]``.
INSTRUCTION = "trn_instruction"
ROWS = "rows"
REPLICATED = "replicated"


@dataclass(frozen=True)
class Spread:
    """A tile's elements, in row-major order, cut evenly across ``parts``
    partitions: partition ``p`` holds the ``p``-th run of ``size // parts``
    of them."""

    parts: int


@dataclass(frozen=True)
class Replicated:
    """``REPLICATED`` for a tile of several rows: its rows copied onto the
    first ``parts`` partitions, row ``p % rows`` onto partition ``p`` --
    the partitions of the tiles of more rows reading it."""

    parts: int


@dataclass(frozen=True)
class Split:
    """A tile's first ``lead`` dims flattened into rows, row ``r`` on
    partition ``r % 128``, and its other dims flattened into its columns:
    ``ROWS`` with ``lead`` its rank less one.  A conv's feature maps
    (``[batch, channels, rows, columns]``, ``lead`` 2) and weight
    (``[in, kH, kW, out]``, ``lead`` 1) hold their channels so."""

    lead: int


_ALLOC = torch.ops.voyager.alloc.default


def _on_chip_allocs(gm):
    """The on-chip allocations of built kernel ``gm``, at its top level."""
    return [
        n
        for n in gm.graph.nodes
        if n.target is _ALLOC
        and len(n.args) > 2
        and MemoryLevel(n.args[2]) != MemoryLevel.DRAM
    ]


def instruction(form, **params):
    """Record every op traced under it as one write of instruction
    ``form`` (an ``nisa`` instruction the NKI writer has a form of) with
    ``params`` (its operators, constants and engine, by keyword).  The
    instruction's operands are the on-chip tiles its ops read, in the order
    they first read them: an instruction's ops reach no other
    instruction's but through a buffer."""
    record = (form, tuple(sorted(params.items())))
    return fx_traceback.annotate({INSTRUCTION: record})


def layout(buffer_layout):
    """Record ``buffer_layout`` on every buffer allocated under it, for
    ``stamp_layouts`` to state in place of its default: a builder's own
    layout of one buffer."""
    return fx_traceback.annotate({LAYOUT_META: buffer_layout})


def instruction_of(node):
    """``(form, params)`` an op was traced under (``instruction``), or
    ``None`` for an op traced under none."""
    return node.meta.get("custom", {}).get(INSTRUCTION)


def stamp_layouts(gm, default):
    """State the layout of every on-chip buffer of built kernel ``gm``: the
    one its builder allocated it under (``layout``), else ``default``."""
    for alloc in _on_chip_allocs(gm):
        recorded = alloc.meta.get("custom", {}).get(LAYOUT_META)
        alloc.meta[LAYOUT_META] = recorded or default
    return gm


def stamp_shared_layouts(gm, copies, spread=None):
    """State the layout of each on-chip buffer of ``gm``, a kernel the
    shared loop built: ``Spread`` for one of a tile's size when its tiles
    are cut across the partitions, ``Replicated`` for one whose slot shape
    ``copies`` names, ``ROWS`` for any other.

    Args:
        gm: The built kernel.
        copies: ``{slot shape: partitions}`` of the tiles copied onto more
            partitions than their rows take (``hardware.copied_tiles``).
        spread: ``(parts, size, pieces)``: the partitions the fit cut the
            tiles across, the elements of a tile, and the shapes of the
            tiles of its rows and fewer columns, a cat's pieces along the
            last dim (``TrainiumVectorPlanner.joins_columns``), cut so too,
            each partition holding the same rows; ``None`` for tiles in
            rows.
    """
    for alloc in _on_chip_allocs(gm):
        shape = tuple(alloc.args[0])
        layout = ROWS
        if spread is not None and (
            math.prod(shape) == spread[1] or shape in spread[2]
        ):
            layout = Spread(spread[0])
        elif shape in copies:
            layout = Replicated(copies[shape])
        alloc.meta[LAYOUT_META] = layout
    return gm


def stamp_split_layouts(gm, leads):
    """State ``Split(lead)`` on each on-chip buffer of built kernel ``gm``
    whose slot shape ``leads`` names: ``{shape: lead}``."""
    for alloc in _on_chip_allocs(gm):
        lead = leads.get(tuple(alloc.args[0]))
        if lead is not None:
            alloc.meta[LAYOUT_META] = Split(lead)
    return gm
