"""Check a compiled program's NKI kernels in the NKI CPU simulator.

Runs in the Neuron SDK's Python environment (with NKI and torch 2.9),
which cannot import ``voyager_compiler``; activate that environment and run
it by path:

    python check.py <dir>              # simulate every kernel call
    python check.py <dir> --distinct   # one call of each distinct kernel
    python check.py <dir> --program    # run program.py end to end
    python check.py <dir> --neff --target trn2   # compile each distinct one
    python check.py <dir> --neff --target trn2 --kept <folder>

``<dir>`` holds the compiled program (``kernels.py``, ``program.py`` and
``manifest.json``) beside ``tensors.pt``: the value of each tensor in HBM --
the inputs, the parameters and what each kernel stores -- as the program
with its loop nests computed it.  A kernel call runs on the values of its
inputs and is graded against those of its outputs; of one it writes in part
the blocks that it does (its call's ``written``).  Where a call that holds
several of the compiler's kernels (``inner``) is over the limit, each of
them is run alone on the reference's inputs to it (``INNER_KERNELS``), and
their grades count.  The program runs on the inputs and parameters
alone, every kernel as the program calls it, and is graded on its outputs.
``--kept`` names a folder of NEFFs that outlives ``<dir>``: a kernel that it has
is not compiled again (``neff_keys``).
Every result is graded by the compiler's numerics check metric
(``codegen/bufferize/kernel_check.grade``, restated in ``score``): an
integer or boolean one must equal its reference, any other's worst
``TILE_SIDE`` square tile may reach ``LIMIT``.  A select's positions (a
call's ``positions``) are graded by the scores they pick
(``positions_score``): a pick among tied scores passes.
"""

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import ml_dtypes
import nki
import numpy as np
import torch

# The file of the inner kernels of the kernels holding several, beside
# ``kernels.py``.
INNER_KERNELS = "inner_kernels"
# The worst tile score a result may reach (``kernel_check.ROUNDED_LIMIT``)
# and the tile's side (``kernel_check.TILE_SIDE``).
LIMIT = 0.2
TILE_SIDE = 16
# The integer type of each element size, a tensor's bits are viewed as.
BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
# The manifest dtypes whose results must equal their references.
EXACT_DTYPES = ("bool", "int32", "int64")
# The packages of the Neuron SDK that make a NEFF.
NEFF_MAKERS = ("nki", "neuronx-cc")
# The file that NKI writes a kernel's NEFF to.
NEFF = "kernel.neff"
# The key of what each select of the reference run read and picked, ``[(scores
# [.., n], positions [.., k])]``, a tile at a time, by which a result of
# positions is graded.
SELECTS = "#selects"
# The layout of an MX array in HBM: a codes word packs 4
# consecutive contraction elements, 128 of them hold a chunk of 512, and a
# chunk's 16 block scales are 16 rows of bytes.
MX_PACK = 4
MX_BLOCK = 32
MX_ELEMENTS = {
    "fp8_e4m3": ml_dtypes.float8_e4m3fn,
    "fp8_e5m2": ml_dtypes.float8_e5m2,
}


# The torch type a kernel takes a tensor of each IR type as, as
# ``program.py`` passes it: torch has no IEEE E4M3 (``fp8_e4m3_ieee``,
# Trn2's), and its e4m3fn has the same bits up to that format's 240.
KERNEL_TYPES = {
    "int64": torch.int32,
    "bool": torch.uint8,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e4m3_ieee": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}
# Torch types numpy holds through ``ml_dtypes``, bit for bit: the integer
# type of their bits and the ``ml_dtypes`` type.
NUMPY_TYPES = {
    torch.bfloat16: (torch.int16, ml_dtypes.bfloat16),
    torch.float8_e4m3fn: (torch.uint8, ml_dtypes.float8_e4m3),
    torch.float8_e5m2: (torch.uint8, ml_dtypes.float8_e5m2),
}


def to_kernel(tensor, dtype):
    """``tensor``, of IR type ``dtype``, as a kernel takes it."""
    return tensor.to(KERNEL_TYPES.get(dtype, tensor.dtype))


def to_numpy(tensor):
    """``tensor`` as a numpy array, a type numpy lacks kept bit for bit."""
    tensor = tensor.detach().contiguous()
    if tensor.dtype in NUMPY_TYPES:
        bits, numpy_type = NUMPY_TYPES[tensor.dtype]
        return tensor.view(bits).numpy().view(numpy_type)
    return tensor.numpy()


# The ``ml_dtypes`` types the simulator returns, with the torch type of the
# same bits (E4M3 either way below 240).
TORCH_TYPES = {
    ml_dtypes.bfloat16: (np.int16, torch.bfloat16),
    ml_dtypes.float8_e4m3: (np.uint8, torch.float8_e4m3fn),
    ml_dtypes.float8_e4m3fn: (np.uint8, torch.float8_e4m3fn),
    ml_dtypes.float8_e5m2: (np.uint8, torch.float8_e5m2),
}


def to_torch(array):
    """A kernel's numpy result as a torch tensor, bit for bit."""
    array = np.asarray(array)
    if array.dtype.type in TORCH_TYPES:
        bits, torch_type = TORCH_TYPES[array.dtype.type]
        return torch.from_numpy(array.view(bits)).view(torch_type)
    return torch.from_numpy(array)


def load_module(directory, name):
    """``<directory>/<name>.py`` as a module."""
    path = os.path.join(directory, f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tile_sums(values):
    """The sum of ``values``, ``[rows, columns]``, over each ``TILE_SIDE``
    square tile; edge tiles are smaller."""
    rows, columns = values.shape
    padded = torch.nn.functional.pad(
        values, (0, -columns % TILE_SIDE, 0, -rows % TILE_SIDE)
    )
    bands, spans = padded.shape[0] // TILE_SIDE, padded.shape[1] // TILE_SIDE
    return padded.reshape(bands, TILE_SIDE, spans, TILE_SIDE).sum((1, 3))


def score(got, want, dtype):
    """The grade of ``got`` against its reference ``want``, a result of
    manifest dtype ``dtype``: 0 or ``inf`` for one that must be exact
    (``EXACT_DTYPES``) as it equals ``want`` or not; else, both viewed as
    ``[rows, last dim]`` in float64, ``inf`` for a NaN or an infinity they
    do not share, and otherwise the largest over ``TILE_SIDE`` square tiles
    of the tile's error RMS over the larger of the tile's reference RMS and
    the whole reference's."""
    got = to_torch(got) if not isinstance(got, torch.Tensor) else got
    want = want.double()
    got = got.double().reshape(want.shape)
    if dtype in EXACT_DTYPES:
        return 0.0 if torch.equal(got, want) else math.inf
    if want.numel() == 0:
        return 0.0
    as_rows = (-1, want.shape[-1]) if want.dim() else (1, 1)
    want, got = want.reshape(as_rows), got.reshape(as_rows)
    # Where both have one, nothing is written yet.
    if (want.isnan() != got.isnan()).any():
        return math.inf
    if ((want.isinf() | got.isinf()) & (want != got)).any():
        return math.inf
    finite = want.isfinite()
    want = torch.where(finite, want, 0.0)
    error = torch.where(finite, got, 0.0) - want
    counts = _tile_sums(torch.ones_like(want))
    error_rms = (_tile_sums(error.square()) / counts).sqrt()
    want_rms = (_tile_sums(want.square()) / counts).sqrt()
    whole_rms = want.square().mean().sqrt()
    scores = torch.where(
        error_rms == 0, 0.0, error_rms / torch.maximum(want_rms, whole_rms)
    )
    return scores.max().item()


def positions_score(got, want, selects):
    """The grade of a select's positions ``got`` against its reference
    ``want``, by the scores they pick: 0 when they are equal; else the worst
    row's ``score`` of the scores that ``got`` picks against those that
    ``want`` does, so a pick among tied scores scores 0.  The scores of a row
    are those of the row of ``selects`` (``SELECTS``) whose picks are
    ``want``'s, or ``want``'s moved by one constant (a select of a chunk of a
    longer row, its positions moved by the chunk's start); ``inf`` when there
    is none, or a pick lies outside its row or is there twice."""
    want = want.long()
    width = want.shape[-1] if want.dim() else 1
    got = to_torch(got) if not isinstance(got, torch.Tensor) else got
    got = got.long().reshape(-1, width)
    want = want.reshape(-1, width)
    worst = 0.0
    for row in (got != want).any(1).nonzero()[:, 0].tolist():
        grades = [math.inf]
        for scores, picks in selects:
            if picks.shape[-1] != width:
                continue
            picks = picks.long().reshape(-1, width)
            moved = want[row] - picks
            same = (moved == moved[:, :1]).all(1).nonzero()[:, 0].tolist()
            for own in same:
                of_row = scores.reshape(len(picks), -1)[own]
                chosen = got[row] - moved[own, 0]
                if (chosen < 0).any() or (chosen >= len(of_row)).any():
                    continue
                if len(chosen.unique()) < width:
                    continue
                pair = (of_row[chosen], of_row[picks[own]])
                grades.append(score(*pair, "float32"))
        worst = max(worst, min(grades))
    return worst


def mx_values(codes, scales, entry):
    """The values a packed MX array holds, ``[blocks, 32, other]``: int32
    ``codes`` ``[128, chunks, other]`` times E8M0 ``scales`` ``[16, chunks,
    other]``, laid out as manifest ``entry`` gives."""
    codes, scales = to_numpy(codes), to_numpy(scales)
    rows, chunks, other = codes.shape
    element = MX_ELEMENTS[entry["format"]]
    words = np.ascontiguousarray(codes).view(np.uint8).view(element)
    # [row, chunk, other, byte] -> contraction (chunk, row, byte) by other.
    elements = words.reshape(rows, chunks, other, MX_PACK).astype(np.float32)
    elements = elements.transpose(1, 0, 3, 2).reshape(-1, MX_BLOCK, other)
    exponent = scales.transpose(1, 0, 2).reshape(-1, other).astype(np.int32)
    return elements * np.exp2(exponent - 127.0)[:, None, :]


def mx_score(got_codes, got_scales, want_codes, want_scales, entry):
    """``score`` of an MX output as the values its codes and block scales
    hold (``mx_values``)."""
    got = mx_values(got_codes, got_scales, entry)
    want = mx_values(want_codes, want_scales, entry)
    rows = (-1, want.shape[-1])
    return score(
        torch.from_numpy(got.reshape(rows)),
        torch.from_numpy(want.reshape(rows)),
        "float32",
    )


def as_kernel_argument(tensor):
    """``tensor`` as a kernel takes it: a kernel takes no 0-d tensor, so a
    scalar goes as one element (as ``trace.py`` hands it)."""
    return tensor.reshape(1) if tensor.dim() == 0 else tensor


def load_kernels(directory):
    """What ``kernels.py`` and, when there is one, ``inner_kernels.py``
    (``INNER_KERNELS``) define -- each kernel among it -- by name."""
    modules = [load_module(directory, "kernels")]
    if os.path.exists(os.path.join(directory, f"{INNER_KERNELS}.py")):
        modules.append(load_module(directory, INNER_KERNELS))
    return {
        name: value
        for module in modules
        for name, value in vars(module).items()
    }


def simulate(kernels, name, args):
    """Run kernel ``name`` of ``kernels`` (``load_kernels``) on torch tensors
    ``args`` in the simulator."""
    args = [to_numpy(as_kernel_argument(a)) for a in args]
    results = nki.simulate(kernels[name])(*args)
    if not isinstance(results, (list, tuple)):
        results = [results]
    return [to_torch(r) for r in results]


def _kernel_line(error):
    """The line of ``kernels.py`` the traceback of ``error`` was in, or
    ``"?"``."""
    lines = [
        f"{frame.lineno}: {frame.line}"
        for frame in traceback.extract_tb(error.__traceback__)
        if frame.filename.endswith("kernels.py")
    ]
    return lines[-1] if lines else "?"


def grade(call, results, manifest, tensors):
    """The grade of each output of ``call`` against its reference."""
    dtypes = manifest["dtypes"]
    got = dict(zip(call["outputs"], results, strict=True))
    pairs = manifest.get("mx", {})
    codes_of = {e["scales"]: codes for codes, e in pairs.items()}
    grades = []
    for name in call["outputs"]:
        want = tensors[name]
        written = got[name].reshape(want.shape)
        # An MX array is checked with the other half of its pair.
        codes = codes_of.get(name, name)
        if codes in pairs:
            scales = pairs[codes]["scales"]
            if {codes, scales} & set(call["written"]):
                raise NotImplementedError(
                    f"{name}: an MX array written in part"
                )
            if codes not in got or scales not in got:
                raise NotImplementedError(f"{name}: half an MX pair written")
            halves = (got[codes], got[scales], tensors[codes], tensors[scales])
            grades.append(mx_score(*halves, pairs[codes]))
        elif name in call["positions"]:
            selects = tensors[SELECTS]
            grades.append(positions_score(written, want, selects))
        else:
            whole = [[0] * want.dim(), list(want.shape)]
            worst = 0.0
            for starts, sizes in call["written"].get(name, [whole]):
                block = tuple(
                    slice(start, start + size)
                    for start, size in zip(starts, sizes)
                )
                own = score(written[block], want[block], dtypes[name])
                worst = max(worst, own)
            grades.append(worst)
    return grades


def run_call(kernels, call, manifest, tensors):
    """Simulates ``call`` on the reference's inputs and prints its grades;
    returns whether all are within the limit."""
    dtypes = manifest["dtypes"]
    args = [to_kernel(tensors[b], dtypes[b]) for b in call["inputs"]]
    title = f"{call['ops'][0]} ({call['kernel']})"
    try:
        results = simulate(kernels, call["kernel"], args)
    except Exception as error:  # noqa: BLE001 - reported per call
        # A kernel the simulator rejects fails; the others still run.
        return False, (
            f"{title}: the simulator stopped: {type(error).__name__}: "
            f"{error} at {_kernel_line(error)}"
        )
    grades = grade(call, results, manifest, tensors)
    texts = [f"{b} {e:.2e}" for b, e in zip(call["outputs"], grades)]
    is_right = all(e <= LIMIT for e in grades)
    return is_right, f"{title}: {', '.join(texts)}"


def check_calls(kernels, manifest, tensors, only, distinct):
    """Simulates every kernel call, the first of each distinct kernel when
    ``distinct``, or those numbered ``only``; returns how many failed.  One
    that holds several of the compiler's kernels passes too when each of them
    does alone: a long chain drifts by rounding."""
    failed, seen = 0, set()
    for i, call in enumerate(manifest["steps"]):
        if only is not None and i not in only:
            continue
        if distinct and call["kernel"] in seen:
            continue
        seen.add(call["kernel"])
        is_right, text = run_call(kernels, call, manifest, tensors)
        texts = [text]
        inner = [] if is_right else call.get("inner", [])
        alone = [run_call(kernels, own, manifest, tensors) for own in inner]
        for own_right, text in alone:
            texts.append(f"  {'right' if own_right else 'wrong'} alone: {text}")
        if alone:
            is_right = all(own_right for own_right, _ in alone)
        failed += not is_right
        texts = "\n".join(texts)
        print(f"{'PASS' if is_right else 'FAIL'} [{i}] {texts}", flush=True)
    return failed


def check_program(directory, kernels, manifest, tensors):
    """Run the program on its inputs and parameters, every kernel
    simulated, and print the score of each output, and of each input that it
    writes, against its reference, for information only (as Voyager's CI
    prints its whole-program comparison):
    the kernels are graded on their reference inputs, so a whole-program
    score measures the chain's drift, not a kernel's error.  Returns 0."""
    program = load_module(directory, "program")
    # Copies: the program writes the state buffers it takes in place, which
    # would change the references it is checked against.
    inputs = {b: tensors[b].clone() for b in manifest["inputs"]}
    # The reference run holds FP8 as BF16, the program as FP8.
    params = {}
    for name in manifest["params"]:
        dtype = manifest["dtypes"][name]
        value = tensors[name].clone()
        params[name] = (
            to_kernel(value, dtype) if dtype.startswith("fp8") else value
        )
    got = program.run(
        inputs, params, lambda name, *args: simulate(kernels, name, args)
    )
    positions = {b for call in manifest["steps"] for b in call["positions"]}
    written = manifest["written_inputs"]
    got = [*got, *(inputs[name] for name in written)]
    names = [*manifest["outputs"], *written.values()]
    for value, name in zip(got, names, strict=True):
        want = tensors[name]
        if name in positions:
            result = positions_score(value, want, tensors[SELECTS])
        else:
            result = score(value, want, manifest["dtypes"][name])
        within = "within" if result <= LIMIT else "over"
        print(f"INFO output {name}: score {result:.2e} ({within} {LIMIT})")
    return 0


def neff_keys(directory, manifest, target):
    """By kernel, a digest of all that its NEFF is made from: its code with
    what else ``kernels.py`` has but other kernels, the shapes and dtypes of its
    arguments, the target, what the environment sets for the Neuron tools, such
    as flags of neuronx-cc, and their versions."""
    calls = {call["kernel"]: call for call in manifest["steps"]}
    code = {name: [] for name in calls}
    for node in ast.parse(Path(directory, "kernels.py").read_text()).body:
        name = getattr(node, "name", None)
        for own in [name] if name in calls else calls:
            code[own].append(ast.dump(node))
    settings = sorted(
        item
        for item in os.environ.items()
        if item[0].startswith(("NEURON_", "NKI_"))
    )
    versions = [importlib.metadata.version(package) for package in NEFF_MAKERS]
    keys = {}
    for name, call in calls.items():
        shapes = [manifest["shapes"][tensor] for tensor in call["inputs"]]
        dtypes = [manifest["dtypes"][tensor] for tensor in call["inputs"]]
        types = [str(KERNEL_TYPES.get(dtype, dtype)) for dtype in dtypes]
        parts = [code[name], shapes, types, target, settings, versions]
        keys[name] = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    return keys


def kept_neff(kept, key):
    """The NEFF that folder ``kept`` has under ``key`` (``keep_neff``), or None.
    A file that has other bytes than were written is deleted."""
    for path in Path(kept).glob(f"{key}.*.neff"):
        _, digest, _ = path.name.split(".")
        neff = path.read_bytes()
        if hashlib.sha256(neff).hexdigest() == digest:
            return neff
        path.unlink(missing_ok=True)
    return None


def keep_neff(kept, key, neff):
    """Writes ``neff`` into folder ``kept`` under ``key`` and a digest of its
    bytes.  It gets this name when it is whole: other checks may look for it at
    the same time, and this one may be stopped."""
    digest = hashlib.sha256(neff).hexdigest()
    with tempfile.NamedTemporaryFile(dir=kept, delete=False) as file:
        file.write(neff)
    os.replace(file.name, Path(kept, f"{key}.{digest}.neff"))


def build_neffs(directory, manifest, target, kept=None):
    """Compile each distinct kernel for ``target`` to a NEFF under
    ``<dir>/neff/<target>/<kernel>``, each in its own process, unless one is
    there or in folder ``kept``, which gets the new ones; returns how many
    failed."""
    failed = 0
    for name, key in neff_keys(directory, manifest, target).items():
        out = Path(directory, "neff", target, name)
        out.mkdir(parents=True, exist_ok=True)
        neff = out / NEFF
        # A kernel's name is a digest of its source: a NEFF there is its.
        if not neff.exists():
            if kept and (held := kept_neff(kept, key)):
                neff.write_bytes(held)
            else:
                _build_neff(directory, name, target, out)
                if kept and neff.exists():
                    keep_neff(kept, key, neff.read_bytes())
        failed += not neff.exists()
        print(f"{'ok' if neff.exists() else 'MISSING'} {name}", flush=True)
    return failed


def _build_neff(directory, name, target, out):
    """Compiles kernel ``name`` in a process of its own, its NEFF and log in
    folder ``out``."""
    env = dict(
        os.environ,
        NKI_ARTIFACTS_DIR=str(out),
        NEURON_PLATFORM_TARGET_OVERRIDE=target,
    )
    command = [sys.executable, __file__, directory, "--compile", name]
    with open(out / "compile.log", "w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=log)


def compile_one(directory, manifest, name):
    """Compile kernel ``name`` on zero arguments of its inputs' shapes."""
    call = next(s for s in manifest["steps"] if s["kernel"] == name)
    args = []
    for tensor in call["inputs"]:
        dtype = manifest["dtypes"][tensor]
        dtype = KERNEL_TYPES.get(dtype) or getattr(torch, dtype)
        zeros = torch.zeros(manifest["shapes"][tensor], dtype=dtype)
        args.append(to_numpy(as_kernel_argument(zeros)))
    getattr(load_module(directory, "kernels"), name)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory")
    parser.add_argument("--program", action="store_true")
    parser.add_argument("--neff", action="store_true")
    parser.add_argument("--target", choices=("trn2", "trn3"), default=None)
    parser.add_argument("--kept", default=None)
    parser.add_argument("--compile", default=None)
    parser.add_argument("--only", type=int, action="append", default=None)
    parser.add_argument("--distinct", action="store_true")
    args = parser.parse_args()
    if args.neff and args.target is None:
        parser.error("--neff needs --target")
    if args.kept is not None:
        os.makedirs(args.kept, exist_ok=True)

    with open(os.path.join(args.directory, "manifest.json")) as f:
        manifest = json.load(f)
    if args.compile is not None:
        compile_one(args.directory, manifest, args.compile)
        return
    if args.neff:
        failed = build_neffs(args.directory, manifest, args.target, args.kept)
        sys.exit(1 if failed else 0)
    kernels = load_kernels(args.directory)
    tensors = torch.load(os.path.join(args.directory, "tensors.pt"))
    if args.program:
        failed = check_program(args.directory, kernels, manifest, tensors)
    else:
        failed = check_calls(
            kernels, manifest, tensors, args.only, args.distinct
        )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
