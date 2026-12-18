"""How each on-chip buffer a Trainium builder allocates is laid out on the
partitions (``tile_layouts``), stated by the builder on its alloc
(``LAYOUT_META``), so the NKI writer (``emit.py``) only reads it, and what
a builder records on the ops of an instruction it writes
(``instruction``).  A kernel built from a pass list states the layout its
fit decided for each buffer (``stamp_plan_layouts``); the flash attention
states its own (``layout``, ``stamp_layouts``).
"""

import torch
from torch.fx import traceback as fx_traceback

from voyager_compiler.codegen.bufferize import BUFFER_META
from voyager_compiler.codegen.tiling import MemoryLevel

from ..tile_layouts import ROWS

# Stamped on each on-chip ``voyager.alloc``: its layout.
LAYOUT_META = "trn_layout"
# What a builder records on each op of an instruction it writes
# (``instruction``), in the op's ``meta["custom"]``.
INSTRUCTION = "trn_instruction"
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


def stamp_plan_layouts(gm, plan):
    """State the layout of each on-chip buffer of ``gm``, a kernel built
    from ``plan``'s pass list: the one the fit decided for the buffer
    (``KernelPlan.layouts``), by the name its alloc carries
    (``BUFFER_META``), else ``ROWS``."""
    for alloc in _on_chip_allocs(gm):
        name = alloc.meta.get(BUFFER_META)
        alloc.meta[LAYOUT_META] = plan.layouts.get(name, ROWS)
    return gm
