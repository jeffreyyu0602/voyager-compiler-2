"""The DMAs of a kernel's sweep, assembled once for every op model.

A kernel moves each buffer its pass list names, each kernel input loaded
into a window of a buffer (a cat's piece) and each one-element HBM operand
it reads as a column.  ``kernel_moves`` lists them with their transfer
counts over the sweep, ``kernel_transfer`` describes one transfer of a
buffer as the writer moves it, and ``sweep_dmas`` turns both into the
entries ``TrainiumModel.sweep_ns`` prices: each store its own entry, at its
own count, then the loads.
"""

import math

from voyager_compiler.codegen.node_info import kernel_inputs
from voyager_compiler.codegen.tiling import (
    InputSpec,
    OutputSpec,
    kernel_buffers,
    slotted_transfers,
    window_loaded_inputs,
)

from ..hardware import (
    IMMEDIATE,
    PARTITIONS,
    channel_layouts,
    copied_tiles,
    held_bits,
    moved_bytes,
    mx_tiles,
    transfer_bytes,
)


def kernel_moves(passes, grid, slots):
    """``(spec, transfers)`` of each buffer the sweep of ``grid`` moves
    for a kernel with pass list ``passes``, its buffers at ``slots`` slots
    each by name (``slotted_transfers``), the results first; then each
    kernel input loaded into a window of a buffer (a cat's piece,
    ``window_loaded_inputs``), once per block of its own."""
    moved = [
        spec
        for spec in kernel_buffers(passes)
        if isinstance(spec, (InputSpec, OutputSpec))
    ]
    moved.sort(key=lambda spec: isinstance(spec, InputSpec))
    moves = [
        (spec, slotted_transfers(spec, grid, slots[spec.name]))
        for spec in moved
    ]
    moves += [
        (spec, slotted_transfers(spec, grid, 1))
        for _, spec, _ in window_loaded_inputs(passes)
    ]
    return moves


def scalar_loads(node, passes):
    """Kernel ``node``'s loads of its one-element HBM operands, as
    ``TrainiumModel.buffer_transfer`` describes them: each loaded once onto
    every partition, before the sweep, as the writer does
    (``KernelWriter._scalar_column``); a constant the instructions take as
    an immediate (``IMMEDIATE``) is not loaded."""
    inputs = kernel_inputs(node)
    scalars = {
        entry
        for kernel_pass in passes
        for entry in kernel_pass.in_specs
        if isinstance(entry, int)
        and inputs[entry].value.numel() == 1
        and IMMEDIATE not in inputs[entry].meta
    }
    return [
        (PARTITIONS, 1, held_bits(inputs[entry].value.dtype), 1)
        for entry in sorted(scalars)
    ]


def kernel_transfer(model, planner, tiling, parts=None):
    """``transfer(spec, load)``: one transfer of a buffer the sweep of
    ``tiling`` moves (``TrainiumModel.buffer_transfer``), a tile with its
    channels on the partitions moved as ``channel_transfer`` says, a tile
    read beside tiles of more rows copied onto their partitions
    (``copied_tiles``).

    Args:
        model: The ``TrainiumModel``.
        planner: The kernel's planner.
        tiling: The tiling.
        parts: The partitions each tile of more than one element is cut
            across (``TrainiumVectorPlanner.row_parts``), ``None`` for tiles
            in rows.
    """
    passes = planner(tiling)
    layouts = channel_layouts(passes)
    mx = mx_tiles(passes)
    shapes = planner.kernel_shapes
    copies = copied_tiles(passes, parts)
    grid = planner.tile(tiling).grid

    def transfer(spec, load):
        shape = tuple(spec.tile_sizes)
        cut = parts if parts is not None and math.prod(shape) > 1 else None
        if not load:
            if shape in layouts:
                return model.channel_transfer(spec, layouts)
            return model.buffer_transfer(spec, spec.shape, mx, load, spread=cut)
        # A load that moves its input (named after the input and the moved
        # value) lands the tile of the moved value (``InputSpec.landed``),
        # read from the input as stored.
        full = shapes.get(spec.name) or shapes[spec.source]
        if shape in layouts:
            return model.channel_transfer(spec, layouts, full, grid)
        copied = copies.get(shape, 1)
        return model.buffer_transfer(
            spec.landed or spec, full, mx, load, copied, cut, grid
        )

    return transfer


def store_copies(transfer):
    """The ``dma_copy`` instructions one transfer moves (``transfer``, as
    ``kernel_transfer`` describes it)."""
    return sum(count for *_, count in transfer)


def sweep_dmas(model, moves, transfer, scalars=()):
    """``(dmas, stores, issued, moved)`` of a kernel's sweep: ``dmas`` the
    ``(ns, transfers)`` entries ``TrainiumModel.sweep_ns`` takes, each
    store its own entry at its own count, first, then each load, then the
    one-element loads (``scalar_loads``) once; ``stores`` how many entries
    are stores; ``issued`` the stores' ``dma_copy`` instructions over the
    sweep, which ScalarE issues; ``moved`` the HBM bytes.

    Args:
        model: The ``TrainiumModel``.
        moves: ``(spec, transfers)`` per buffer (``kernel_moves``), the
            results first.
        transfer: ``transfer(spec, load)`` (``kernel_transfer``).
        scalars: The one-element loads, ``(rows, cols, bits, count)`` each.
    """
    outputs = [(spec, n) for spec, n in moves if isinstance(spec, OutputSpec)]
    dmas = [
        (model.transfer_ns(transfer(spec, False), False), count)
        for spec, count in outputs
    ]
    dmas += [
        (model.transfer_ns(transfer(spec, True), True), count)
        for spec, count in moves
        if isinstance(spec, InputSpec)
    ]
    if scalars:
        dmas.append((model.transfer_ns(scalars, True), 1))
    issued = sum(
        count * store_copies(transfer(spec, False)) for spec, count in outputs
    )
    moved = moved_bytes(moves, transfer) + transfer_bytes(scalars)
    return dmas, len(outputs), issued, moved
