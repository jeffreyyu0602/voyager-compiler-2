"""Compiles a graph for a Trainium core: kernel fusion, the loop nest of each
kernel and the NKI.  All of it is Rust; here it is handed the graph, and its
files are written."""

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as Record

import torch

from voyager_compiler import _native
from voyager_compiler.codegen.bufferize.rounded_once import (
    rounded_once_kernels,
)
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
from voyager_compiler.codegen.ir import interpret
from voyager_compiler.codegen.ir.compiled import COMPILED, Compiled
from voyager_compiler.codegen.ir.kernel_check import KernelCheck
from voyager_compiler.codegen.node_info import get_dtype_width
from voyager_compiler.shape_prop import fetch_attr, written_buffers
from voyager_compiler.timing import print_tally, timed

logger = logging.getLogger(__name__)

# A layer of a model by the path of what is in it.
LAYER = re.compile(r".*?\blayers\.\d+\b")

NS_A_SECOND = 1e9


def compile_graph(model, config, inputs, output_dir, options):
    """Compiles ``model`` and writes its files to ``output_dir``: the kernels
    (``kernels.py``, and ``inner_kernels.py`` for the check), the program that
    calls them (``program.py``), what it takes and gives (``manifest.json``),
    each kernel's predicted time (``predicted.json``) and the values of a
    reference run (``tensors.pt``).

    From then on a call of ``model`` runs the compiled program.

    Args:
        model: The graph that ``transform()`` left, its shapes propagated.
        config: The ``TrainiumConfig``.
        inputs: The flat inputs, real tensors.
        output_dir: The directory.
        options: The ``CompileOptions``; what is Voyager's output takes no
            part.

    Returns:
        The manifest.
    """
    directory = Path(output_dir)
    materialize_constants(model)
    check = KernelCheck(model, inputs) if options.check_kernels else None
    module, nodes, dtypes = _native.import_fx(model)
    keys = member_keys(model.graph)
    scopes = {name: scope for name, (scope, *_) in keys.items()}
    backend = _native.TrainiumBackend(config)
    replay = None if options.replay is None else json.dumps(options.replay)
    earlier = [graph.meta[FUSED] for graph, _ in options.planned]

    def fuse(unwritable):
        asked = Record(
            priced=options.benchmark_fusion,
            exact=options.exact_fusion,
            latency_weight=options.latency_weight,
            threads=search_threads(),
            contents=constant_contents(model),
            scopes=scopes,
            replay=replay,
            unwritable=unwritable,
        )
        with timed("fusion"):
            return backend.fuse(module, dtypes, get_dtype_width, asked, earlier)

    def write(fused):
        hold_joined_weights(model, fused, options.planned)
        write_kernels(fused, directory, options)
        (directory / "fused.txt").write_text(str(fused.module))
        with timed("emit"):
            bufferized = backend.bufferize(fused, get_dtype_width)
            nests, nest_dtypes, *_ = bufferized
            (directory / "bufferized.txt").write_text(str(nests))
            layers = _layers(fused, scopes)
            return bufferized, backend.write(nests, nest_dtypes, layers)

    fused, written = fuse_until_written(fuse, write, options.name)
    (nests, nest_dtypes, boundaries, places), program = written
    with timed("emit"):
        manifest = _write_program(program, fused, config, directory)
        values = _values(
            program, manifest, model, inputs, config.record_references
        )
        torch.save(values, directory / "tensors.pt")

    model.meta[FUSED] = fused
    compiled = Compiled(nests, nest_dtypes, places, model)
    model.meta[COMPILED] = compiled
    if check is not None:
        untiled = Compiled(fused.module, fused.dtypes, [], model)
        check.grade(compiled, untiled, boundaries, nodes)
        print_tally("debug: kernel check")
        model.meta["kernel_values"] = check.values
    model.forward = compiled.as_module().forward
    return manifest


def _layers(fused, scopes):
    """The layer that each op of the host and each kernel is in, by its name in
    the program."""
    members = {name: [name] for name in scopes}
    for kernel in json.loads(fused.report):
        members[kernel["name"]] = kernel["ops"]
    layers = {}
    for name, ops in members.items():
        found = (LAYER.match(scopes.get(op) or "") for op in ops)
        if layer := next(filter(None, found), None):
            layers[name] = layer[0]
    return layers


def _write_program(program, fused, config, directory):
    (directory / "kernels.py").write_text(program.kernels)
    (directory / "inner_kernels.py").write_text(program.alone)
    (directory / "program.py").write_text(program.program)
    (directory / "manifest.json").write_text(program.manifest)
    manifest = json.loads(program.manifest)
    cycles_a_second = config.frequency * NS_A_SECOND
    seconds = {
        name: cycles / cycles_a_second for name, (cycles, _) in fused.kernels
    }
    predicted = {
        call["kernel"]: sum(seconds[name] for name in call["ops"])
        for call in manifest["steps"]
    }
    (directory / "predicted.json").write_text(json.dumps(predicted, indent=1))
    return manifest


def _values(program, manifest, model, inputs, has_references):
    """What each tensor of ``manifest`` holds when ``program`` runs on
    ``inputs``, by its name there, and what each ``topk`` read and picked:
    a kernel may pick another of equal scores.  ``model`` keeps its state.
    Without ``has_references`` it does not run, and gives what it starts with:
    the inputs and the parameters."""
    inputs, parameters = _copies(model, inputs)
    values = dict(zip(manifest["inputs"], [x.clone() for x in inputs]))
    for name, path in program.paths.items():
        values[name] = parameters[path]
        if name in manifest["state"]:
            values[name] = parameters[path].clone()
    if not has_references:
        given = {*manifest["inputs"], *manifest["params"]}
        return {name: values[name] for name in given}

    calls = manifest["steps"]
    calls = calls + [inner for call in calls for inner in call.get("inner", ())]
    asked = {name for call in calls for name in call["inputs"]}
    asked.update(name for call in calls for name in call["outputs"])
    asked.update(manifest["written_inputs"].values())
    states = defaultdict(list)
    for op, tensor, state in program.states:
        if state in asked:
            states[op].append((tensor, state))
    # The run writes into an input itself, such as a cache.
    memory, selects = dict(zip(manifest["inputs"], inputs)), []

    def seen(name, op, arguments, results):
        if op == "get_attr" or arguments.get("space") == "dram":
            memory[name] = results[0]
        if op == "aten.topk":
            selects.append((arguments["self"].clone(), results[1].clone()))
        for tensor, state in states[name]:
            values[state] = memory[tensor].clone()

    with rounded_once_kernels():
        results = interpret(
            program.module,
            inputs,
            parameters.__getitem__,
            program.dtypes,
            seen,
        )
    values.update(zip(manifest["outputs"], results, strict=True))
    values["#selects"] = selects
    return values


class _Parameters(dict):
    """The parameters of ``model`` by their paths, on the CPU; those that it
    writes as copies."""

    def __init__(self, model):
        super().__init__()
        self._model = model
        self._state = set(written_buffers(model.graph))

    def __missing__(self, path):
        tensor = fetch_attr(self._model, path).cpu().contiguous()
        self[path] = tensor.clone() if path in self._state else tensor
        return self[path]


def _copies(model, inputs):
    """What a run of ``model`` takes: its inputs and its parameters, which the
    run may write."""
    inputs = [
        value.cpu().contiguous().clone() if torch.is_tensor(value) else value
        for value in inputs
    ]
    return inputs, _Parameters(model)
