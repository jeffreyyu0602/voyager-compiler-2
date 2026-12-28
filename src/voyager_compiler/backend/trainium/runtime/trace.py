"""Trace a written program, its kernels and host ops, into one NEFF.

Runs in the ``trn`` env, by path, on a CPU-only machine:

    python trace.py <dir> --phase {prefill,decode} [--target trn2] \
        [--weights-from <HF model>]

Writes ``<dir>/step/``: ``step.pt``, the traced module a NeuronCore runs
(``run.py``), and its NEFF.  With ``--weights-from <HF model>``, every
weight made of rows of that checkpoint's tensors is left out of ``step.pt``:
``weights.json`` names them for ``run.py`` to rebuild it from the host's
copy, and the other weights go to
``extra.safetensors``.  The kernels become NKI custom calls and the
host ops XLA ops of the same graph, so one launch runs the whole step, as
NxD Inference runs a prefill or a decode step, with its compiler flags and
decoder-layer markers.  Weights are the module's parameters, kept out of the
NEFF so they load once; the state the step writes stays on the device.  An
input that it writes comes back behind the model's outputs, in the order of the
manifest's ``written_inputs``, as a trace follows no write into an input.  A
state that it writes over without reading it (the manifest's ``overwritten``)
cannot: the trace finds no input for it, and its new value is dropped.
"""

import argparse
import importlib.util
import json
import os

import torch
import torch_neuronx
from huggingface_hub import snapshot_download
from neuronx_distributed_inference.models.layer_boundary_marker import (
    ModuleMarkerEndWrapper,
    ModuleMarkerStartWrapper,
)
from safetensors.torch import save_file

# The module beside this script, which runs by path.
from weights import as_rows, assemble, checkpoint_reader, weight_files

# The integer type of each element size, a tensor's bits are viewed as.
BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
MARKERS = {"start": ModuleMarkerStartWrapper(), "end": ModuleMarkerEndWrapper()}

# The torch type a kernel takes a weight of each IR type as (``check.py``).
# A boolean stays one: the trace cannot hand an integer parameter to a
# kernel, so the program's cast to uint8 hands over its bytes.
KERNEL_TYPES = {
    "int64": torch.int32,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e4m3_ieee": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}

# NxD Inference's compiler flags (models/model_wrapper.py, with its layer
# boundary markers).  A prefill step compiles in the modular flow, which
# splits the graph at the markers and compiles one decoder layer for all of
# them; a decode step compiles at -O2.  A step computing in Trn2's IEEE E4M3
# has its HLO's float8_e4m3fn compiled as that format.
COMPILER_FLAGS = (
    "--auto-cast=none --model-type=transformer --tensorizer-options="
    "'--enable-ccop-compute-overlap --cc-pipeline-tiling-factor=2 "
    "--vectorize-strided-dma' --lnc=1 "
)
PHASE_FLAGS = {"prefill": "-O1", "decode": "-O2"}
HLO_FLAGS = {"prefill": "--modular-flow-mac-threshold=10 ", "decode": ""}
FP8_HLO_FLAG = "--experimental-unsafe-fp8e4m3fn-as-fp8e4m3 "


def load_module(directory, name):
    """``<directory>/<name>.py`` as a module."""
    path = os.path.join(directory, f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Step(torch.nn.Module):
    """One run of the program: its inputs in, its outputs and the inputs that
    it writes out.

    Weights are parameters, which the trace keeps out of the graph; the
    state the step writes (a KV cache) is buffers, which aliasing keeps on
    the device and updates in place.
    """

    def __init__(self, program, kernels, params, state, names, written):
        super().__init__()
        self.program = program
        self.kernels = kernels
        self.param_names = list(params)
        for i, (name, tensor) in enumerate(params.items()):
            if name in state:
                self.register_buffer(f"param{i}", tensor)
            else:
                parameter = torch.nn.Parameter(tensor, requires_grad=False)
                self.register_parameter(f"param{i}", parameter)
        self.state = state
        self.input_names = names
        self.written_inputs = written

    def forward(self, *tensors):
        params = {
            name: getattr(self, f"param{i}")
            for i, name in enumerate(self.param_names)
        }
        inputs = dict(zip(self.input_names, tensors))
        outputs = self.program.run(inputs, params, self.call_kernel, self.mark)
        # Reassigning the buffers is what aliasing tracks.
        for i, name in enumerate(self.param_names):
            if name in self.state:
                setattr(self, f"param{i}", params[name])
        return (*outputs, *(inputs[name] for name in self.written_inputs))

    def call_kernel(self, name, *args):
        """Kernel ``name``'s results, as a tuple even when there is one.  A
        kernel takes no 0-d tensor: a scalar goes as one element."""
        args = [a.reshape(1) if a.dim() == 0 else a for a in args]
        results = getattr(self.kernels, name)(*args)
        if isinstance(results, (list, tuple)):
            return tuple(results)
        return (results,)

    @staticmethod
    def mark(kind, *values):
        marked = MARKERS[kind](*values)
        return (marked,) if isinstance(marked, torch.Tensor) else tuple(marked)


def row_sums(rows):
    """A number for each of ``rows``, equal for equal rows."""
    bits = rows.contiguous().view(BITS[rows.element_size()]).long()
    generator = torch.Generator().manual_seed(0)
    factors = torch.randint(2**62, (bits.shape[1],), generator=generator)
    return (bits @ factors).tolist()


def find_runs(sums, places, checkpoint):
    """The runs of evenly spaced rows of checkpoint tensors that have
    ``sums``, ``[key, start, stop, step]`` each, or ``None``.

    Args:
        sums: ``row_sums`` of a weight.
        places: By sum, a tensor's key and the row that has it.
        checkpoint: By key, the ``row_sums`` of the tensor.
    """
    runs = []
    for own in sums:
        if runs:
            key, start, stop, step = runs[-1]
            is_single = stop == start + 1
            after = checkpoint[key][stop - 1 + step : stop + step]
            if after == [own]:
                runs[-1][2] = stop + step
                continue
        if own not in places:
            return None
        key, row = places[own]
        # The second row of a run tells how far apart its rows lie.
        if runs and is_single and key == runs[-1][0] and row > start:
            runs[-1][2:] = row + 1, row - start
            continue
        runs.append([key, row, row + 1, 1])
    return runs


def checkpoint_sources(params, model):
    """Each of ``params`` that consists of rows of tensors of HF checkpoint
    ``model``, as it is or transposed, by name with what ``assemble`` makes
    it of, checked bit for bit.  So a weight is found however the compiler
    has transposed, stacked or reordered it."""
    path = snapshot_download(model, allow_patterns=["*.json", "*.safetensors"])
    read = checkpoint_reader(path)
    checkpoint, places = {}, {}
    for key in weight_files(path):
        checkpoint[key] = row_sums(read(key))
        for row, own in enumerate(checkpoint[key]):
            places.setdefault(own, (key, row))
    sources = {}
    for name, tensor in params.items():
        for transposed in (False, True):
            rows = as_rows(tensor)
            rows = rows.T if transposed else rows
            runs = find_runs(row_sums(rows), places, checkpoint)
            if runs is None:
                continue
            source = {
                "runs": runs,
                "transposed": transposed,
                "shape": list(tensor.shape),
            }
            value = assemble(source, read)
            if value.dtype == tensor.dtype and torch.equal(value, tensor):
                sources[name] = source
                break
    return sources


def strip_weights(traced, step, params, model, step_dir):
    """Leave out of ``traced`` every weight of checkpoint ``model``.

    Writes ``weights.json`` -- each weight slot's parameter, and what
    ``assemble`` makes it of -- and ``extra.safetensors``, the slots that
    ``model`` does not hold.  The slots
    keep zero-strided placeholders, so ``step.pt`` holds no weight bytes.
    """
    sources = checkpoint_sources(params, model)
    slots, extra, placeholders = {}, {}, {}
    for slot, value in traced.weights._parameters.items():
        name = step.param_names[int(slot[len("param") :])]
        slots[slot] = {"name": name, **sources.get(name, {})}
        if name not in sources:
            extra[slot] = value.contiguous()
        placeholders[slot] = torch.zeros(1, dtype=value.dtype).expand(
            value.shape
        )
    torch_neuronx.replace_weights(traced, placeholders)
    revision = os.path.basename(snapshot_download(model, allow_patterns=[]))
    with open(os.path.join(step_dir, "weights.json"), "w") as f:
        json.dump(
            {"model": model, "revision": revision, "slots": slots}, f, indent=1
        )
    save_file(extra, os.path.join(step_dir, "extra.safetensors"))
    print(f"{len(sources)} weights from {model}, {len(extra)} in extra")


def main(directory, phase, target, weights_from):
    with open(os.path.join(directory, "manifest.json")) as f:
        manifest = json.load(f)
    tensors = torch.load(os.path.join(directory, "tensors.pt"))
    # Weights in the type the kernels take them, once, not every step.
    dtypes = manifest["dtypes"]
    params = {
        name: tensors[name].to(
            KERNEL_TYPES.get(dtypes[name], tensors[name].dtype)
        )
        for name in manifest["params"]
    }
    inputs = [tensors[name] for name in manifest["inputs"]]
    step = Step(
        load_module(directory, "program"),
        load_module(directory, "kernels"),
        params,
        set(manifest["state"]) - set(manifest["overwritten"]),
        manifest["inputs"],
        list(manifest["written_inputs"]),
    )
    step_dir = os.path.join(directory, "step")
    os.makedirs(step_dir, exist_ok=True)
    hlo_flags = HLO_FLAGS[phase]
    if "fp8_e4m3_ieee" in dtypes.values():
        # torch carries the IEEE E4M3 as float8_e4m3fn, the same bits up to
        # its 240: NKI's non-OCP mode, and NxD Inference's flag.
        os.environ["NKI_FP8_E4M3_MODE"] = "non_ocp"
        hlo_flags += FP8_HLO_FLAG
    hlo_flags += "--verify-hlo=true --recursive-layer-det=false"
    compiler_args = (
        f"--target={target} {COMPILER_FLAGS}{PHASE_FLAGS[phase]} "
        f"--internal-hlo2tensorizer-options='{hlo_flags}'"
    )
    traced = torch_neuronx.trace(
        step,
        tuple(inputs),
        compiler_workdir=step_dir,
        inline_weights_to_neff=False,
        enable_aliasing=True,
        compiler_args=compiler_args,
    )
    if weights_from is not None:
        strip_weights(traced, step, params, weights_from, step_dir)
    torch.jit.save(traced, os.path.join(step_dir, "step.pt"))
    print(f"traced -> {step_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--phase", choices=tuple(PHASE_FLAGS), required=True)
    parser.add_argument("--target", default="trn2")
    parser.add_argument("--weights-from", default=None)
    args = parser.parse_args()
    main(args.directory, args.phase, args.target, args.weights_from)
