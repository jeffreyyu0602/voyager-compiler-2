"""What a backend does in Python around the fusion of a graph, which is Rust: it
tells what only Python knows of the constants, and has the graph hold and the
directory show what fusion made."""

import hashlib
import json
import logging
import os
from types import SimpleNamespace as Record

import torch
from torch._subclasses.fake_tensor import FakeTensor

from voyager_compiler import _native
from voyager_compiler.codegen.fusion.replay import (
    DECISIONS_FILE,
    write_decisions,
)
from voyager_compiler.codegen.ir import interpret
from voyager_compiler.codegen.node_info import nested_graph_modules
from voyager_compiler.shape_prop import (
    constant_value,
    fetch_attr,
    set_node_value,
    state_buffers,
)

logger = logging.getLogger(__name__)

# The ``GraphModule.meta`` key of a compiled graph with its kernels
# (``Fused``), for the programs behind it.
FUSED = "fused"

# How many kernels are planned at once, unless VOYAGER_TILING_JOBS says
# otherwise.
DEFAULT_SEARCH_THREADS = 8

# Two larger constants are one only if they are the same tensor.
MOST_ELEMENTS_COMPARED = 1 << 16


def materialize_constants(model):
    """Computes the constants that ``transform()`` deferred, and has each node
    of a constant show its tensor."""
    for module in nested_graph_modules(model):
        for node in module.graph.find_nodes(op="get_attr"):
            value = constant_value(module, node)
            if isinstance(value, torch.Tensor):
                set_node_value(node, value)


def search_threads():
    asked = os.environ.get("VOYAGER_TILING_JOBS", DEFAULT_SEARCH_THREADS)
    return min(int(asked), os.cpu_count() or 1)


def constant_contents(model):
    """By path of a constant that no program of the set writes, what tells its
    contents from another's."""
    written = state_buffers(model)
    tensors = [
        *model.named_parameters(remove_duplicate=False),
        *model.named_buffers(remove_duplicate=False),
    ]
    contents = {}
    for path, tensor in tensors:
        # One that no op reads any more can be left without its data.
        if path in written or tensor.is_meta or isinstance(tensor, FakeTensor):
            continue
        contents[path] = f"tensor {id(tensor)}"
        if tensor.numel() <= MOST_ELEMENTS_COMPARED:
            data = tensor.detach().cpu().contiguous().flatten()
            data = data.view(torch.uint8).numpy().tobytes()
            contents[path] = hashlib.sha1(data).hexdigest()
    return contents


def hold_joined_weights(model, fused, planned):
    """Has ``model`` hold the weights that fusion joined, those of ``fused``
    and those that it reads of the programs ``planned``."""

    def parameter(path):
        return fetch_attr(model, path).cpu().contiguous()

    for path, joining, dtypes in fused.parameters:
        (joined,) = interpret(joining, [], parameter, dtypes)
        model.register_buffer(path, joined)
    for path in fused.stored:
        for graph, _ in planned:
            is_joined = path in {
                name for name, *_ in graph.meta[FUSED].parameters
            }
            if is_joined and not hasattr(model, path):
                model.register_buffer(path, getattr(graph, path))


def fuse_until_written(fuse, write, name):
    """Fuses a graph and writes its kernels.  One that cannot be written is a
    case that is not built: it is not made, and fusion chooses again.

    Args:
        fuse: Gives the program with its kernels (``Fused``), of which none
            holds the ops of a kernel that could not be written.  It takes
            these, as ``Unwritable`` in ``mod.rs`` reads them.
        write: Takes that program, and gives what it wrote.
        name: What the warnings call the graph.

    Returns:
        What both give in the end.

    Raises:
        KernelError: An op has no other kernel, nor can the CPU run it.
    """
    unwritable = []
    while True:
        fused = fuse(unwritable)
        try:
            written = write(fused)
            break
        except _native.KernelError as error:
            reason, kernel = error.args
            ops = fused.ops_of(kernel)
            if ops is None or any(ops == known.ops for known in unwritable):
                raise
            unwritable.append(Record(ops=ops, reason=reason))
    for warning in fused.warnings:
        logger.warning("%s: %s", name, warning)
    return fused, written


def write_kernels(fused, directory, options):
    """Writes ``kernels.json``, ``kernels.txt`` and the decisions, and prints
    what a replay came to."""
    table = {
        "kernels": json.loads(fused.report),
        "copies": json.loads(fused.copies),
    }
    replay = json.loads(fused.replay)
    if replay is not None:
        table["replay"] = replay
        fallbacks = replay["fallback"]
        print(
            f"[replay] kernels={replay['kernels']} "
            f"replayed={replay['replayed']} fallback={len(fallbacks)}"
        )
        reasons = {one["anchor"]: one["reason"] for one in fallbacks}
        for recorded in options.replay:
            anchor = recorded["anchor"]
            what = "replayed"
            if anchor in reasons:
                what = f"fell back: {reasons[anchor]}"
            print(f"[replay] {anchor}: {what}")
    (directory / "kernels.json").write_text(json.dumps(table, indent=1))
    (directory / "kernels.txt").write_text(fused.text)
    write_decisions(
        directory / DECISIONS_FILE,
        [(options.name, json.loads(fused.decisions))],
    )
