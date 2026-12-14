"""How each on-chip buffer a Trainium builder allocates is laid out on the
partitions, stated by the builder as it builds the kernel
(``LAYOUT_META``), so the NKI writer (``emit.py``) only reads it.

A buffer is laid out ``ROWS`` -- its leading dims flattened into rows, row
``r`` on partition ``r % 128`` -- unless a builder states otherwise: the
shared kernels' builders state ``REPLICATED`` for a one-row tile read
beside tiles of many rows (an RMS norm's weight), which every partition
must hold, since an engine reads an operand on the partitions it computes
on, and for a loaded tile of fewer rows a vector op broadcasts along its
result's rows (row ``p % rows`` on partition ``p``); ``Spread`` for the
tiles of a kernel its fit cut across the partitions
(``TrainiumPlacement.spread_parts``), and ``Split`` for a conv's tiles,
their channels on the partitions.
"""

import math
from dataclasses import dataclass

import torch
from torch.fx import traceback as fx_traceback

from voyager_compiler.codegen.tiling import MemoryLevel

from ..hardware import PARTITIONS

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


def _rows(alloc):
    """Rows of one slot of ``alloc``: its leading dims' product."""
    return math.prod(list(alloc.args[0])[:-1])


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


def stamp_shared_layouts(gm, spread=None):
    """State the layout of each on-chip buffer of ``gm``, a kernel the
    shared loop built.

    Its tiles in rows: ``REPLICATED`` for a tile of one row of several
    columns when another tile has many rows, ``ROWS`` otherwise.  Its tiles
    cut across the partitions (``TrainiumPlacement.spread_parts``): a
    buffer of the tiles' size is ``Spread``, one of one element
    ``REPLICATED``, any other (a scratch region) ``ROWS``.

    Args:
        gm: The built kernel.
        spread: ``(parts, size)``: the partitions the fit cut the tiles
            across and the elements of a tile; ``None`` for tiles in rows.
    """
    allocs = _on_chip_allocs(gm)
    if spread is not None:
        spread_parts, size = spread
        for alloc in allocs:
            numel = math.prod(list(alloc.args[0]))
            layout = ROWS
            if numel == size:
                layout = Spread(spread_parts)
            elif numel == 1:
                layout = REPLICATED
            alloc.meta[LAYOUT_META] = layout
        return gm
    many_rows = any(_rows(a) > 1 for a in allocs)
    for alloc in allocs:
        one_row = _rows(alloc) == 1 and list(alloc.args[0])[-1] > 1
        replicated = one_row and many_rows
        alloc.meta[LAYOUT_META] = REPLICATED if replicated else ROWS
    return gm


def stamp_broadcast_rows(gm):
    """State ``Replicated`` on each on-chip buffer of built vector kernel
    ``gm`` laid ``ROWS`` whose tile of several rows broadcasts to other
    such tiles of more rows: an elementwise op reads it beside them, on
    their partitions, so each of those partitions must hold the row it
    reads (``cost.vector.on_reading_partitions``); and ``REPLICATED`` on
    one of one element beside tiles of several rows."""
    allocs = [a for a in _on_chip_allocs(gm) if a.meta[LAYOUT_META] == ROWS]
    shapes = [tuple(a.args[0]) for a in allocs]
    most_rows = max((math.prod(shape[:-1]) for shape in shapes), default=1)
    for alloc, shape in zip(allocs, shapes):
        rows = math.prod(shape[:-1])
        if math.prod(shape) == 1 and most_rows > 1:
            # One element beside rows: held on every partition, as a
            # one-row tile is (``stamp_shared_layouts``).
            alloc.meta[LAYOUT_META] = REPLICATED
            continue
        if not 1 < rows <= PARTITIONS:
            continue
        readers = [
            math.prod(other[:-1])
            for other in shapes
            if math.prod(other[:-1]) > rows and _broadcasts(shape, other)
        ]
        parts = min(max(readers, default=0), PARTITIONS)
        if parts > rows:
            # Copies onto no more partitions than its rows take are its
            # rows as they lie (``ROWS``).
            alloc.meta[LAYOUT_META] = Replicated(parts)
    return gm


def _broadcasts(shape, other):
    """Whether a tensor of ``shape`` broadcasts to ``other``."""
    try:
        return torch.broadcast_shapes(shape, other) == torch.Size(other)
    except RuntimeError:
        return False


def stamp_split_layouts(gm, leads):
    """State ``Split(lead)`` on each on-chip buffer of built kernel ``gm``
    whose slot shape ``leads`` names: ``{shape: lead}``."""
    for alloc in _on_chip_allocs(gm):
        lead = leads.get(tuple(alloc.args[0]))
        if lead is not None:
            alloc.meta[LAYOUT_META] = Split(lead)
    return gm


def stamp_replicated(gm, shapes):
    """State ``REPLICATED`` on each on-chip buffer of built kernel ``gm``
    laid ``ROWS`` whose slot shape ``shapes`` names."""
    for alloc in _on_chip_allocs(gm):
        laid_in_rows = alloc.meta[LAYOUT_META] == ROWS
        if laid_in_rows and tuple(alloc.args[0]) in shapes:
            alloc.meta[LAYOUT_META] = REPLICATED
    return gm
