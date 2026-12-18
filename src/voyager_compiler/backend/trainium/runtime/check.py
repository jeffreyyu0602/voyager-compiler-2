"""Check a compiled program's NKI kernels in the NKI CPU simulator.

Runs in the Neuron SDK's Python environment (with NKI and torch 2.9),
which cannot import ``voyager_compiler``; activate that environment and run
it by path:

    python check.py <dir>              # simulate every kernel call
    python check.py <dir> --distinct   # one call of each distinct kernel
    python check.py <dir> --program    # run program.py end to end
    python check.py <dir> --neff --target trn2   # compile each distinct one

``<dir>`` holds the compiled program (``emit``'s ``kernels.py``,
``program.py`` and ``manifest.json``) beside ``tensors.pt``, the value of
every HBM tensor -- the inputs, the parameters and each kernel's results,
as the bufferized graph computed them.  A kernel call runs on the values of
its inputs and is graded against the values of its outputs, an output it
writes part of (its step's ``partial``) as the reference with those parts
written.  A kernel holding several of the compiler's kernels (a step with
``inner``) is graded as each of them, each run alone on the reference's
inputs to it (``INNER_KERNELS``), so one kernel's error does not reach the
next; the program runs on the inputs and parameters alone, every kernel as
the program calls it, and is graded on its outputs.  Every result is
graded by the compiler's numerics check metric
(``codegen/bufferize/kernel_check.grade``, restated in ``score``): an
integer or boolean one must equal its reference, any other's worst
``TILE_SIDE`` square tile may reach ``LIMIT``.  A select's positions (a
step's ``positions``) are graded by the scores they pick
(``positions_score``): a pick among tied scores passes.
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import traceback

import ml_dtypes
import nki
import numpy as np
import torch

# The file of the inner kernels of the kernels holding several
# (``emit.INNER_KERNELS_FILE``), beside ``kernels.py``.
INNER_KERNELS = "inner_kernels"
# The worst tile score a result may reach (``kernel_check.ROUNDED_LIMIT``)
# and the tile's side (``kernel_check.TILE_SIDE``).
LIMIT = 0.2
TILE_SIDE = 16
# The integer type of each element size, a tensor's bits are viewed as.
BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
# The manifest dtypes whose results must equal their references.
EXACT_DTYPES = ("bool", "int32", "int64")
# The keys of the rows a select read and the positions it picked, which a
# positions result is graded by (``references.SCORES``, ``PICKS``).
SCORES, PICKS = "#scores", "#picks"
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
    tensor = tensor.contiguous()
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
    if (want.isnan() | got.isnan()).any():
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


def select_rows(tensors, name):
    """``(scores, picks)`` of each shape of select the kernel writing
    positions result ``name`` ran in the reference run (``references``):
    the rows each read, ``[rows, n]``, and the positions it picked, ``[rows,
    k]``."""
    pairs, j = [], 0
    while f"{name}{SCORES}{j}" in tensors:
        pairs.append(
            (tensors[f"{name}{SCORES}{j}"], tensors[f"{name}{PICKS}{j}"])
        )
        j += 1
    return pairs


def positions_score(got, want, rows):
    """The grade of a select's positions ``got`` against its reference
    ``want``, by the scores they pick: 0 when they are equal; else the
    ``score`` of the scores at ``got``'s positions against the scores at
    ``want``'s, each row they differ in graded alone (one row's picks are
    its tile, so a wrong pick is not averaged away among other rows), the
    worst row's grade; a pick among tied scores scores 0.  The scores are
    those of the select of ``rows`` (from ``select_rows``) whose picks are
    ``want`` row for row, or else of the first whose picks are ``want``'s
    each row moved by one constant (a select of a chunk of a longer row, its
    positions moved by the chunk's start); ``inf`` when no select's picks
    are, or a pick lies outside its row."""
    want = want.long()
    width = want.shape[-1] if want.dim() else 1
    got = to_torch(got) if not isinstance(got, torch.Tensor) else got
    got = got.long().reshape(-1, width)
    want = want.reshape(-1, width)
    differ = (got != want).any(1)
    if not differ.any():
        return 0.0
    candidates = [(s, picks.long().reshape(-1, width)) for s, picks in rows]
    # An exact match first: with one pick a row, every select's picks equal
    # ``want`` up to a shift.
    candidates.sort(key=lambda pair: not torch.equal(pair[1], want))
    scores = None
    for row_scores, picks in candidates:
        if picks.shape != want.shape:
            continue
        moved = want - picks
        if torch.equal(moved, moved[:, :1].expand_as(moved)):
            scores = row_scores.reshape(len(picks), -1)
            got, want = got - moved, picks
            break
    if scores is None:
        return math.inf
    got, want, scores = got[differ], want[differ], scores[differ]
    if (got < 0).any() or (got >= scores.shape[-1]).any():
        return math.inf
    picked, wanted = scores.gather(1, got), scores.gather(1, want)
    return max(score(p, w, "float32") for p, w in zip(picked, wanted))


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


def check_calls(directory, kernels, manifest, tensors, only, distinct):
    """Simulate every kernel call -- each kernel step, or each of its inner
    kernels when it has them -- the first of each distinct kernel when
    ``distinct``, or those numbered ``only``; returns how many failed."""
    failed, seen = 0, set()
    calls = [
        call
        for step in manifest["steps"]
        if step["kernel"] is not None
        for call in step.get("inner") or [step]
    ]
    for i, call in enumerate(calls):
        if only is not None and i not in only:
            continue
        if distinct and call["kernel"] in seen:
            continue
        seen.add(call["kernel"])
        dtypes = manifest["dtypes"]
        args = [to_kernel(tensors[b], dtypes.get(b)) for b in call["inputs"]]
        try:
            results = simulate(kernels, call["kernel"], args)
        except Exception as error:  # noqa: BLE001 - reported per call
            # A kernel the simulator rejects fails; the others still run.
            failed += 1
            print(
                f"FAIL [{i}] {call['ops'][0]} ({call['kernel']}): the "
                f"simulator stopped: {type(error).__name__}: {error} at "
                f"{_kernel_line(error)}",
                flush=True,
            )
            continue
        got = dict(zip(call["outputs"], results))
        pairs = manifest.get("mx", {})
        codes_of = {e["scales"]: codes for codes, e in pairs.items()}
        errors = []
        for b in call["outputs"]:
            # An MX array is checked with the other half of its pair.
            codes = codes_of.get(b, b)
            if codes not in pairs:
                want = tensors[b]
                # A part written is graded in the reference with only that
                # part replaced by the kernel's.
                written = got[b].reshape(want.shape)
                runs = call["partial"].get(b)
                if runs is not None:
                    # No run: the kernel writes none of it.
                    at = torch.cat(
                        [torch.arange(a, z) for a, z in runs]
                        or [torch.arange(0)]
                    )
                    # Merged as bits: torch indexes no 8-bit float.
                    bits = BITS[want.element_size()]
                    merged = want.flatten().view(bits).clone()
                    merged[at] = written.flatten().to(want.dtype).view(bits)[at]
                    written = merged.view(want.dtype).reshape(want.shape)
                if b in call.get("positions", ()):
                    rows = select_rows(tensors, b)
                    errors.append(positions_score(written, want, rows))
                    continue
                errors.append(score(written, want, dtypes.get(b)))
                continue
            scales = pairs[codes]["scales"]
            if {codes, scales} & set(call["partial"]):
                raise NotImplementedError(f"{b}: an MX array written in part")
            if codes not in got or scales not in got:
                raise NotImplementedError(f"{b}: half an MX pair written")
            errors.append(
                mx_score(
                    got[codes],
                    got[scales],
                    tensors[codes],
                    tensors[scales],
                    pairs[codes],
                )
            )
        ok = all(e <= LIMIT for e in errors)
        failed += not ok
        print(
            f"{'PASS' if ok else 'FAIL'} [{i}] {call['ops'][0]} "
            f"({call['kernel']}): "
            + ", ".join(
                f"{b} {e:.2e}" for b, e in zip(call["outputs"], errors)
            ),
            flush=True,
        )
    return failed


def check_program(directory, kernels, manifest, tensors):
    """Run the program on its inputs and parameters, every kernel
    simulated, and print each output's score against its reference, for
    information only (as Voyager's CI prints its whole-program comparison):
    the kernels are graded on their reference inputs, so a whole-program
    score measures the chain's drift, not a kernel's error.  Returns 0."""
    program = load_module(directory, "program")
    # Copies: the program writes the state buffers it takes in place, which
    # would change the references it is checked against.
    inputs = {b: tensors[b].clone() for b in manifest["inputs"]}
    params = {b: tensors[b].clone() for b in manifest["params"]}
    got = program.run(
        inputs, params, lambda name, *args: simulate(kernels, name, args)
    )
    # A tensor a kernel stores into is referenced, as the kernel leaves
    # it, under the result's name; an output the program takes in is the
    # last such result.
    latest = {}
    for step in manifest["steps"]:
        for result, name in step.get("written", {}).items():
            if result not in step.get("windows", {}):
                latest[name] = result
    positions = {b for s in manifest["steps"] for b in s.get("positions", ())}
    for value, name in zip(got, manifest["outputs"]):
        reference = latest.get(name, name)
        want = tensors[reference]
        if reference in positions:
            rows = select_rows(tensors, reference)
            result = positions_score(value, want, rows)
        else:
            result = score(value, want, manifest["dtypes"].get(name))
        within = "within" if result <= LIMIT else "over"
        print(f"INFO output {name}: score {result:.2e} ({within} {LIMIT})")
    return 0


def build_neffs(directory, manifest, target):
    """Compile each distinct kernel for ``target`` to a NEFF under
    ``<dir>/neff/<target>/<kernel>``, each in its own process, unless one is
    there; returns how many failed."""
    failed = 0
    calls = [s for s in manifest["steps"] if s["kernel"] is not None]
    for call in {c["kernel"]: c for c in calls}.values():
        out = os.path.join(directory, "neff", target, call["kernel"])
        os.makedirs(out, exist_ok=True)
        # A kernel's name is a digest of its source: a NEFF there is its.
        if any(f.endswith(".neff") for f in os.listdir(out)):
            print(f"ok {call['kernel']}", flush=True)
            continue
        env = dict(
            os.environ,
            NKI_ARTIFACTS_DIR=out,
            NEURON_PLATFORM_TARGET_OVERRIDE=target,
        )
        command = [
            sys.executable,
            __file__,
            directory,
            "--compile",
            call["kernel"],
        ]
        with open(os.path.join(out, "compile.log"), "w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=log)
        neffs = [f for f in os.listdir(out) if f.endswith(".neff")]
        failed += not neffs
        print(f"{'ok' if neffs else 'MISSING'} {call['kernel']}", flush=True)
    return failed


def compile_one(directory, manifest, name):
    """Compile kernel ``name`` on zero arguments of its inputs' shapes."""
    kernels = load_module(directory, "kernels")
    tensors = torch.load(os.path.join(directory, "tensors.pt"))
    call = next(s for s in manifest["steps"] if s["kernel"] == name)
    dtypes = manifest["dtypes"]
    args = [
        to_numpy(
            as_kernel_argument(
                to_kernel(torch.zeros_like(tensors[b]), dtypes.get(b))
            )
        )
        for b in call["inputs"]
    ]
    getattr(kernels, name)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory")
    parser.add_argument("--program", action="store_true")
    parser.add_argument("--neff", action="store_true")
    parser.add_argument("--target", choices=("trn2", "trn3"), default=None)
    parser.add_argument("--compile", default=None)
    parser.add_argument("--only", type=int, action="append", default=None)
    parser.add_argument("--distinct", action="store_true")
    args = parser.parse_args()
    if args.neff and args.target is None:
        parser.error("--neff needs --target")

    with open(os.path.join(args.directory, "manifest.json")) as f:
        manifest = json.load(f)
    if args.compile is not None:
        compile_one(args.directory, manifest, args.compile)
        return
    if args.neff:
        failed = build_neffs(args.directory, manifest, args.target)
        sys.exit(1 if failed else 0)
    kernels = load_kernels(args.directory)
    tensors = torch.load(os.path.join(args.directory, "tensors.pt"))
    if args.program:
        failed = check_program(args.directory, kernels, manifest, tensors)
    else:
        failed = check_calls(
            args.directory,
            kernels,
            manifest,
            tensors,
            args.only,
            args.distinct,
        )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
