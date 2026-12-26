"""Compiles a grouped graph: its module, the loop nest of each kernel, sync,
memory, ``model.txt`` and the reports."""

import hashlib
import logging
from pathlib import Path
from types import SimpleNamespace as Record

from voyager_compiler import _native
from voyager_compiler.codegen.bufferize import kernel_key, nest_key
from voyager_compiler.codegen.bufferize.utils import graph_sites
from voyager_compiler.codegen.ir import import_fx
from voyager_compiler.codegen.ir.compiled import Compiled
from voyager_compiler.codegen.node_info import (
    get_anchor_node,
    get_dtype_width,
    is_compute_op,
    is_float_cast,
    kernel_inputs,
)
from voyager_compiler.codegen.tiling import read_kernel
from voyager_compiler.codegen.voyager_ir_pb2 import Model

from .adapter import _FLASH_ATTENTIONS, _MODEL_OP_NAMESPACES, extract_kernel

logger = logging.getLogger(__name__)


def emit(
    model,
    config,
    flat_args,
    output_dir,
    *,
    install_constants,
    planned,
    stored,
    dump_tensors,
    check_sync,
    report=None,
    check=None,
):
    """Compiles ``model`` and writes its files to ``output_dir``.

    From then on a call of ``model`` runs the compiled program, in which
    ``check`` grades each kernel (``NumericsCheck.nests``).
    """
    directory = Path(output_dir)
    install_constants(model)
    if report is not None and config.dram_sim:
        report = Record(
            **vars(report),
            dram_library=Path(__file__).resolve().parents[2]
            / "dram/build/libvoyager_dramsim3.so",
        )
    fused, kernels, dtypes = _read(model)
    (directory / "fused.txt").write_text(str(fused))
    plans = [
        (kernel.name, _plan(kernel.node), list(kernel.reads.values()))
        for kernel in kernels
    ]
    bufferized, dtypes, stands, metadata = _native.bufferize(
        fused, dtypes, plans
    )
    (directory / "bufferized.txt").write_text(str(bufferized))
    module, result = _native.compile_module(
        bufferized,
        metadata,
        _labels(model, kernels, config),
        set(model.meta.get("kv_cache_buffers", ())),
        get_dtype_width,
        _shared_places(model, flat_args, planned, stored),
        config,
        directory,
        check_sync or dump_tensors,
        report,
    )
    (directory / "synchronized.txt").write_text(str(module))
    # The next program of a training or KV-cache pipeline reuses these.
    model.meta["memory_plan"] = Record(
        dram_bytes=result.dram_bytes, allocations=result.allocations
    )
    logger.info(
        "Memory plan: DRAM=%d bytes, Scratchpad=%d/%s bytes",
        result.dram_bytes,
        result.scratchpad_bytes,
        config.scratchpad_size,
    )
    if report is not None:
        model.meta["schedule"] = result.schedule
        for warning in result.schedule.warnings:
            logger.warning(warning)
    compiled = Compiled(module, dtypes, stands, kernels, model)
    if check is not None:
        check.nests(compiled)
    model.forward = compiled.as_module().forward
    if dump_tensors:
        compiled.dump_tensors(flat_args, directory / "tensor_files")
    return Model.FromString(bytes(result.model))


def _read(model):
    """Reads ``model`` into a module.

    Returns:
        ``(module, kernels, dtypes)``: the module of tensors; for each kernel,
        in program order, its ``name`` in the module, its ``layer`` in the
        reports, its ``node``, the ``ops`` of the model in it, and by node the
        names of the values it ``reads``; and the dtypes PyTorch holds values
        in.
    """
    module, _, labels, dtypes = import_fx(model)
    kernels = []
    for name, label in labels.items():
        operands = dict.fromkeys(kernel_inputs(label.node))
        reads = {operand: label.reads[operand.name] for operand in operands}
        kernels.append(
            Record(
                name=name,
                layer=label.name,
                node=label.node,
                ops=label.ops,
                reads=reads,
            )
        )
    return module, kernels, dtypes


def _plan(node):
    plan = node.meta["tile_result"].plan
    if get_anchor_node(node).target in _FLASH_ATTENTIONS:
        return plan, extract_kernel(read_kernel(node))
    return plan


def _labels(model, kernels, config):
    """What the reports say of the kernels, and of the ops of the model that
    the CPU runs, by the name each has in the module (``Label``,
    ``estimate/mod.rs``)."""
    labels, groups = {}, {}
    for kernel in kernels:
        key = kernel_key(kernel.node)
        alike = None if key is None else nest_key(key, kernel.node, config)
        # One that cannot be compared is like no other.
        alike = kernel.node if alike is None else alike
        labels[kernel.name] = Record(
            name=kernel.layer,
            anchor=str(get_anchor_node(kernel.node).target),
            group=groups.setdefault(alike, len(groups)),
            key=_digest(key) or "",
            computes=True,
            casts=False,
            ops=[name for name, _ in kernel.ops],
        )
    # The program's own ops last, whose names no branch takes.
    for graph, node, _ in sorted(
        graph_sites(model), key=lambda site: site[0] is model
    ):
        if node.op != "call_function" or "tile_result" in node.meta:
            continue
        namespace = getattr(node.target, "namespace", None)
        computes = namespace in _MODEL_OP_NAMESPACES and is_compute_op(node)
        # A cache's fold brings the name of its layer.
        name, anchor = node.meta.get("scope", (node.name, node.target))
        labels[node.name] = Record(
            name=name,
            anchor=None if anchor is None else str(anchor),
            group=None,
            key="" if "scope" in node.meta else _digest_of(node),
            computes=computes,
            casts=is_float_cast(node),
            ops=[],
        )
    return labels


def _digest(key):
    """A short name of a ``kernel_key``, the same in every compile: a time
    measured on the hardware is looked up by it.  None for a key that has no
    such name, as one that shows an address."""
    if key is None:
        return None
    text = repr(key)
    if " at 0x" in text or " object at " in text:
        return None
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def _digest_of(node):
    """``_digest`` of ``node``, which is no kernel, None where it has no
    key."""
    try:
        return _digest(kernel_key(node))
    except (AttributeError, TypeError, ValueError):
        return None


def _shared_places(model, inputs, planned, stored):
    """Where the tensors lie that ``model`` shares with earlier programs, as
    ``Shared`` (``codegen/memory.rs``) reads it.

    Args:
        model: The graph.
        inputs: What it is called with.
        planned: The programs compiled before it, with their inputs; what they
            share with it keeps its address.
        stored: Tells which weights the programs share.
    """
    if planned and stored is None:
        raise ValueError("joint memory planning needs the shared tensor record")

    def shared(graph, args):
        values = iter(args)
        for node in graph.graph.nodes:
            if node.op == "placeholder":
                yield node.name, ("input", id(next(values, None)))
            elif (
                node.op == "get_attr"
                and stored is not None
                and stored.is_member(graph, node)
            ):
                yield node.name, ("weight", node.name)

    places, top = {}, 0
    for graph, args in planned:
        memory = graph.meta["memory_plan"]
        top = max(top, memory.dram_bytes)
        for name, key in shared(graph, args):
            if name in memory.allocations:
                places.setdefault(key, memory.allocations[name])
    held = {
        name: places[key]
        for name, key in shared(model, inputs)
        if key in places
    }
    return Record(held=held, top=top)
