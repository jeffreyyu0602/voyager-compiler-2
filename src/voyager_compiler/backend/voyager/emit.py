"""Compiles a graph for Voyager: kernel fusion, the loop nest of each kernel,
the waits of the units, memory, ``model.txt`` and the reports.  All of it is
Rust; here it is handed the graph, and its files are written."""

import functools
import json
import logging
from pathlib import Path
from types import SimpleNamespace as Record

import torch

from voyager_compiler import _native
from voyager_compiler.codegen.fusion.handover import (
    FUSED,
    constant_contents,
    fuse_until_written,
    hold_joined_weights,
    materialize_constants,
    search_threads,
    write_kernels,
)
from voyager_compiler.codegen.fusion.replay import member_keys
from voyager_compiler.codegen.ir.compiled import COMPILED, Compiled
from voyager_compiler.codegen.ir.kernel_check import KernelCheck
from voyager_compiler.codegen.node_info import get_dtype_width
from voyager_compiler.codegen.voyager_ir_pb2 import Model
from voyager_compiler.shape_prop import fetch_attr
from voyager_compiler.timing import print_tally, timed

from .layout import KV_CACHES

logger = logging.getLogger(__name__)

# The ``GraphModule.meta`` key of a compiled graph with what it holds of DRAM,
# for the programs behind it.
MEMORY_PLAN = "memory_plan"


def compile_graph(model, config, inputs, output_dir, options):
    """Compiles ``model`` and writes its files to ``output_dir``.

    From then on a call of ``model`` runs the compiled program.

    Args:
        model: The graph that ``transform()`` left, its shapes propagated.
        config: The ``AcceleratorConfig``.
        inputs: The flat inputs, real tensors.
        output_dir: The directory.
        options: The ``CompileOptions``.

    Returns:
        The ``Model`` that ``model.txt`` has.
    """
    directory = Path(output_dir)
    materialize_constants(model)
    check = KernelCheck(model, inputs) if options.check_kernels else None
    planner, nodes = _planner(model, config, options)

    def write(fused):
        hold_joined_weights(model, fused, options.planned)
        write_kernels(fused, directory, options)
        with timed("emit"):
            return planner.compile(
                fused,
                model.meta[KV_CACHES],
                get_dtype_width,
                _shared_places(_tensors(model, inputs, fused), options.planned),
                config,
                directory,
                options.check_sync or options.dump_tensors,
                _report_options(options.report, config),
            )

    fuse = functools.partial(_fuse, planner, model, options)
    fused, written = fuse_until_written(fuse, write, options.name)
    module, dtypes, boundaries, places, result = written
    logger.info(
        "Memory plan: DRAM=%d bytes, Scratchpad=%d/%s bytes",
        result.dram_bytes,
        result.scratchpad_bytes,
        config.scratchpad_size,
    )
    tensors = _tensors(model, inputs, fused)
    model.meta[FUSED] = fused
    model.meta[MEMORY_PLAN] = Record(
        dram_bytes=result.dram_bytes,
        scratchpad_bytes=result.scratchpad_bytes,
        places={
            id(tensors[name]): place
            for name, place in result.allocations.items()
            if name in tensors
        },
    )
    for warning in result.warnings:
        logger.warning("%s: %s", options.name, warning)
    if options.report is not None:
        model.meta["schedule"] = result.schedule
        for warning in result.schedule.warnings:
            logger.warning(warning)

    compiled = Compiled(module, dtypes, places, model)
    model.meta[COMPILED] = compiled
    if check is not None:
        untiled = Compiled(fused.module, fused.dtypes, [], model)
        check.grade(compiled, untiled, boundaries, nodes)
        print_tally("debug: kernel check")
        model.meta["kernel_values"] = check.values
    model.forward = compiled.as_module().forward
    if options.dump_tensors:
        compiled.dump_tensors(inputs, directory / "tensor_files")
    return Model.FromString(bytes(result.model))


def _planner(model, config, options):
    """The planner of ``model`` (``VoyagerProgram``), and by name of a value of
    the program that it has, the node that this stands for."""
    module, nodes, dtypes = _native.import_fx(model)
    rates = {
        node.name: node.meta["outlier_rate"]
        for node in model.graph.nodes
        if "outlier_rate" in node.meta
    }
    planner = _native.VoyagerProgram(
        module,
        dtypes,
        get_dtype_width,
        config,
        options.latency_weight,
        options.bool_mask,
        constant_contents(model),
        rates,
        search_threads(),
    )
    return planner, nodes


def _fuse(planner, model, options, unwritable):
    """Groups ``model`` into kernels and plans each (``Fused``)."""
    keys = member_keys(model.graph)
    scopes = {name: scope for name, (scope, *_) in keys.items()}
    replay = None if options.replay is None else json.dumps(options.replay)
    earlier = [graph.meta[FUSED] for graph, _ in options.planned]
    with timed("fusion"):
        return planner.fuse(
            options.benchmark_fusion,
            scopes,
            replay,
            earlier,
            options.exact_fusion,
            unwritable,
        )


def _tensors(model, inputs, fused):
    """By name in the program, the tensors that it is given and that it
    holds."""
    placeholders = model.graph.find_nodes(op="placeholder")
    tensors = {node.name: x for node, x in zip(placeholders, inputs)}
    tensors.update(
        (name, fetch_attr(model, path)) for name, path in fused.paths.items()
    )
    return {
        name: tensor
        for name, tensor in tensors.items()
        if isinstance(tensor, torch.Tensor)
    }


def _shared_places(tensors, planned):
    """Where the programs ``planned``, compiled before this one, keep those of
    ``tensors`` that they have too, as ``Shared`` (``codegen/memory.rs``)
    reads it."""
    places, top = {}, 0
    for graph, _ in planned:
        memory = graph.meta[MEMORY_PLAN]
        top = max(top, memory.dram_bytes)
        places = memory.places | places
    held = {
        name: places[id(tensor)]
        for name, tensor in tensors.items()
        if id(tensor) in places
    }
    return Record(held=held, top=top)


def _report_options(report, config):
    if report is None or not config.dram_sim:
        return report
    library = Path(__file__).resolve().parents[2]
    library = library / "dram/build/libvoyager_dramsim3.so"
    return Record(**vars(report), dram_library=library)
