#!/usr/bin/env python
"""Model checks for the Trainium backend: each inference network of the
Voyager CI (``voyager.py``) the backend builds (``NETWORKS``) compiled for
a Trn2 core, in BF16 and in FP8, and checked.

Each entry is ``<network>/<scheme>/trn2``.  ``<network>/BF16/trn2`` is the
network's BF16 Voyager entry with ``--target trn2`` in place of Voyager's
hardware flags and without ``--conv2d_im2col`` (Trainium lowers
every conv natively); a network with no BF16 Voyager entry gets one with
the flags of its Voyager entries other than their quantization's.
Training entries and float32 twins have none.  ``<network>/FP8/trn2`` is
the BF16 entry with its linear layers and convs in ``fp8_e4m3_ieee``, one
scale per tensor, calibrated on two batches, every matmul (an attention's)
left in BF16 (``--no_matmul_quantization``); a front end's unquantized
layers (a classifier head) stay so.  Each build is an NKI program
(``kernels.py`` and ``manifest.json`` per program).  The checks
``--check`` names:

- ``numerics`` (the default): the build compiles, and its ``--debug`` check
  holds, which runs each kernel's loop nest and grades it against its ops.
  The NKI CPU simulator (``runtime/check.py``, in the Neuron SDK env
  ``--trn_env`` sets up) grades each distinct kernel against what its loop
  nest gave on the same values, so it finds what the NKI gets wrong, not
  the nest, and compiles it to a NEFF, unless an earlier run has compiled the
  same (``--neffs``).  The programs hold one copy of each
  tensor they share (the connected rules 1 and 2 on their manifests,
  ``check_manifests``); the whole program is run too and each output's
  score printed for information only.  What ``--debug`` compares of whole
  programs is a finding where it is as far off as the values are large
  (``kernel_check.FAR_OFF``), unless ``accepted_scores.json`` has it.
- ``baseline``: the entry is compiled again with the fusion and tiling
  decisions recorded for it in ``--decisions`` replayed, and the two builds
  are compared: whether ``kernels.json``'s kernels or ``kernels.py``
  changed, and the kernels the replay could not follow.

A run writes ``<output_dir>/<time>/`` as ``voyager.py`` does, which it
takes its commands, build statuses, numeric findings and report from; every
compile runs with ``PYTHONHASHSEED`` pinned, as there.

Usage (from the repo root, with the conda env active)::

    python test/models/trainium.py <output_dir> --trn_env SCRIPT
        [--check numerics baseline] [--decisions DIR] [--jobs N]
        [--threads T] [--only LABEL] [--neffs DIR]
    python test/models/trainium.py --list
"""

import argparse
import json
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import voyager as voyager_ci

REPO_ROOT = Path(__file__).resolve().parents[2]
# The core every entry compiles for.
TARGET = "trn2"
BF16 = "BF16"
FP8 = "FP8"
# FP8 as Trn2 computes it: the linears' and convs' activations and weights
# in fp8_e4m3 (IEEE, largest value 240) with one scale per tensor, which
# takes two calibration batches (``voyager._CALIBRATE``).
_FP8_SPEC = "fp8_e4m3_ieee,qs=per_tensor_symmetric"
_SCHEME_ARGS = {
    BF16: "--matrix_input_dtype bfloat16",
    FP8: (
        f"--activation {_FP8_SPEC} --weight {_FP8_SPEC} "
        "--matrix_input_dtype fp8_e4m3_ieee --no_matmul_quantization "
        + voyager_ci._CALIBRATE
    ),
}
# A Voyager entry's flag with no value that Trainium drops: it lowers
# every conv natively.
_VOYAGER_SWITCHES = (voyager_ci._IM2COL,)
# The networks no Voyager entry compiles in BF16, each with the flags of
# its Voyager entries other than their quantization's and
# ``--conv2d_im2col``.
_BF16_ONLY = [
    voyager_ci.Command("resnet18", BF16, ""),
    voyager_ci.Command("resnet50", BF16, ""),
    voyager_ci.Command("mobilenet_v2", BF16, ""),
    voyager_ci.Command(
        "mobilebert", BF16, "", "mobilebert_encoder", voyager_ci._SINGLE
    ),
    voyager_ci.Command("bert", BF16, ""),
    voyager_ci.Command("vit", BF16, "", extra=voyager_ci._FP16),
]
# A float32 twin's network suffix (``voyager._with_float32_twins``).
_FLOAT32_TWIN = "_float32"


# What ``kernels.json`` says of the merges that were tried: a replay tries
# none.
SEARCH_NOTES = {"apart_ms", "merged_with_next", "refusals"}


def _network(command):
    """The entry's network: its label's first segment."""
    return command.network or command.model


def _is_inference(command):
    """Whether ``command`` is a BF16 inference entry of the Voyager CI: not
    a training step and not a float32 twin."""
    return (
        command.scheme == BF16
        and "--stage training" not in command.extra
        and not _network(command).endswith(_FLOAT32_TWIN)
    )


def _trainium_extra(command):
    """``command``'s extra flags without the ones Trainium replaces."""
    flags = shlex.split(command.extra)
    return shlex.join(flag for flag in flags if flag not in _VOYAGER_SWITCHES)


# The inference networks of the Voyager CI.
NETWORKS = (
    "alpamayo",
    "bert",
    "convnextv2-large",
    "cosmos3-nano",
    "deepseek-r1",
    "diffusiongemma-26b-a4b",
    "dreamzero",
    "flux-3-action",
    "flux-3-klein",
    "gemma-4-e4b",
    "glm-5",
    "gpt-oss-20b",
    "gr00t-n1.7",
    "lfm3-1.7b",
    "llama",
    "llama_sdpa",
    "mobilebert_encoder",
    "mobilenet_v2",
    "modernbert-large",
    "molmoact2",
    "nanowhale-100m",
    "nemotron-3-nano-4b",
    "nemotron-asr-0.6b",
    "openvla-7b",
    "pi0",
    "pi0.5",
    "praxis-1",
    "qwen3.5-9b",
    "resnet18",
    "resnet50",
    "rwkv7-g1l",
    "sam3",
    "sdxl-base-1.0",
    "smolvla",
    "vit",
    "whisper-large-v3",
)
_BF16_COMMANDS = [
    replace(command, unrolling="", extra=_trainium_extra(command))
    for command in voyager_ci.COMMANDS + _BF16_ONLY
    if _is_inference(command) and _network(command) in NETWORKS
]
COMMANDS = [
    replace(command, scheme=scheme)
    for command in _BF16_COMMANDS
    for scheme in (BF16, FP8)
]
# The entries that are run by hand (``voyager.selected``): the simulator takes
# an hour or more for each.
_BY_HAND = ("praxis-1/", "flux-3-action/FP8/")

# The NKI CPU simulator check, which runs in the Neuron SDK env and cannot
# import the compiler; its modes, and the findings each grades: every
# distinct kernel against its loop nest's values, then the whole
# program on its inputs and parameters.
CHECK = REPO_ROOT / "src/voyager_compiler/backend/trainium/runtime/check.py"
SIMULATOR_MODES = {"--distinct": "kernels", "--program": "outputs"}
# Runs the check in the env a script sets up for a target: ``$1`` the env
# script, then the check, its folder, its mode and the target.
_SIMULATOR_SCRIPT = (
    'source "$1" && NEURON_PLATFORM_TARGET_OVERRIDE="$5" '
    'exec python "$2" "$3" "$4"'
)
# Compiles each distinct kernel to a NEFF in the env a script sets up:
# ``$1`` the env script, then the check, its folder, the target and the folder
# of the NEFFs that are kept.
_NEFF_SCRIPT = (
    'source "$1" && NEURON_PLATFORM_TARGET_OVERRIDE="$4" '
    'exec python "$2" "$3" --neff --target "$4" --kept "$5"'
)
# The cores that no check runs on, in parts of ``--threads``: the simulator
# starts a thread for each core that it may run on, and they wait actively.
_FREE_CORES = queue.SimpleQueue()
# What the check prints per kernel it compiled to a NEFF, or could not.
NEFF_LINE = re.compile(r"^(ok|MISSING) \S+$", re.M)
# What the check prints per graded kernel call.
SIMULATOR_LINE = re.compile(r"^(PASS|FAIL) \[\d+\] ", re.M)
# What the check prints per program output, for information: its score
# within or over the limit.
OUTPUT_LINE = re.compile(r"^INFO output \S+: score \S+ \((within|over) ", re.M)
# The file each program of a build writes.
PROGRAM_FILE = "manifest.json"


def _label(command):
    """``<network>/<scheme>/trn2``, unique per entry."""
    return f"{_network(command)}/{command.scheme}/{TARGET}"


def _build(command, run_dir):
    """``(label, dest, argv)`` of ``command`` for this run: its scheme's
    flags (``_SCHEME_ARGS``) and its own."""
    label = _label(command)
    dest = run_dir / label
    argv = [sys.executable, str(voyager_ci.COMPILE_MODEL), command.model]
    argv += ["--debug", "--no-draw_graph", "--target", TARGET]
    argv += shlex.split(_SCHEME_ARGS[command.scheme])
    argv += shlex.split(command.extra)
    return label, dest, argv + ["--model_output_dir", str(dest)]


def compile_command(command, run_dir, args, extra=()):
    """Compiles ``command`` into ``<run_dir>/<label>``: ``_build``'s argv
    with random weights from its committed config for a CI model unless
    ``--real_weights``, and ``extra``.

    Returns:
        The ``voyager.Build``.
    """
    _, dest, argv = _build(command, run_dir)
    if not args.real_weights and "--random_weights" not in argv:
        argv.append("--random_weights")
        if command.model in voyager_ci.CI_CONFIGS:
            config = voyager_ci.CONFIGS / voyager_ci.CI_CONFIGS[command.model]
            argv += ["--model_name_or_path", str(config)]
    argv += extra
    env = dict(os.environ, PYTHONHASHSEED=voyager_ci.HASH_SEED)
    # A thread that waits for the others sleeps: spinning, it takes the core of
    # the one it waits for when the machine is busy.
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if args.threads is not None:
        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            env[var] = str(args.threads)
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "run.log", "w") as log:
        log.write(f"$ {shlex.join(argv)}\n\n")
        log.flush()
        code = voyager_ci.COMPILES.run(
            argv, cwd=dest, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    log = (dest / "run.log").read_text()
    verdict = voyager_ci.VERDICT_LINE.search(log)
    verdict = verdict.group(1) if verdict else None
    if code != 0:
        status = "error"
    elif not voyager_ci.outputs(dest, (PROGRAM_FILE,)):
        status = "no_output"
    elif verdict == "match":
        status = "ok"
    elif verdict == "warnings":
        status = "warnings"
    else:
        status = "numeric_drift"
    return voyager_ci.Build(status, dest, log, None)


@dataclass
class Manifest:
    """One Trainium program's tensors as its ``manifest.json`` names them:
    the ones it keeps between runs (its parameters and state) by name, each
    ``(shape, dtype)``, and the ones it writes."""

    name: str
    held: dict
    written: set

    @classmethod
    def read(cls, name, path):
        manifest = json.loads(Path(path).read_text())
        shapes, dtypes = manifest["shapes"], manifest["dtypes"]
        held = {
            tensor: (tuple(shapes[tensor]), dtypes[tensor])
            for tensor in manifest["params"]
        }
        return cls(name, held, set(manifest["state"]))


def check_manifests(programs):
    """The violations of the connected rules 1 and 2 (``connected.py``)
    among Trainium ``programs`` (``{name: Manifest}``): a parameter or state
    tensor several programs hold with different shapes or dtypes, and a
    module whose weights several programs each hold a copy of alone."""
    # Deferred: connected loads torch and the compiler package, which only
    # the numeric check needs.
    import connected

    holders = {}
    for program in programs.values():
        for name, kept in program.held.items():
            holders.setdefault(name, {})[program.name] = kept
    violations = []
    held_alone = {}
    for name in sorted(holders):
        held = holders[name]
        if len(set(held.values())) > 1:
            violations.append(f"{name} differs between programs: {held}")
        if len(held) == 1:
            held_alone[name] = next(iter(held))
    return violations + connected.copied_weights(held_alone)


def connected_violations(dest):
    """What breaks the connected rules among the programs a build wrote,
    by their manifests: one line per violation, none for one program."""
    programs = {}
    for path in voyager_ci.outputs(dest, (PROGRAM_FILE,)):
        name = "(top)" if path.parent == Path(".") else str(path.parent)
        programs[name] = Manifest.read(name, dest / path)
    if len(programs) < 2:
        return []
    return check_manifests(programs)


def _run_check(argv, args, env, log_path):
    """Runs a check on cores of its own if ``--threads`` says how many, its
    output in ``log_path``, and returns its exit code."""
    cores = _FREE_CORES.get() if args.threads else None
    if cores:
        argv = ["taskset", "-c", ",".join(map(str, cores)), *argv]
    try:
        with open(log_path, "w") as log:
            return voyager_ci.COMPILES.run(
                argv, env=env, stdout=log, stderr=subprocess.STDOUT
            )
    finally:
        if cores:
            _FREE_CORES.put(cores)


def simulator_findings(build, target, args):
    """What the NKI CPU simulator found on a build, over each of its
    programs (each folder holding a ``manifest.json``).

    Returns:
        ``kernels`` (``[passing, total]`` of each program's distinct kernels
        against its loop nest's values), ``outputs`` (``[within the
        limit, total]`` of its outputs, the whole program simulated:
        information only), ``neff`` (``[compiled, total]`` of its distinct
        kernels compiled to a NEFF), ``errors`` (``[folder, mode, last
        lines of its log]`` of each check that stopped without grading
        everything) and ``verified``: every check graded everything and
        every kernel and NEFF passed.
    """
    found = {"kernels": [0, 0], "outputs": [0, 0], "neff": [0, 0]}
    found["errors"] = []
    manifests = sorted(build.dest.rglob(PROGRAM_FILE))
    # The env script's caches default to the home folder's tmp.
    env = dict(os.environ, TMPDIR=str(build.dest / "tmp"))
    (build.dest / "tmp").mkdir(exist_ok=True)
    for folder in (manifest.parent for manifest in manifests):
        for mode, key in SIMULATOR_MODES.items():
            log_path = folder / f"simulator_{mode.removeprefix('--')}.log"
            argv = ["bash", "-c", _SIMULATOR_SCRIPT, "bash", args.trn_env]
            argv += [str(CHECK), str(folder), mode, target]
            code = _run_check(argv, args, env, log_path)
            log = log_path.read_text()
            if key == "outputs":
                grades = OUTPUT_LINE.findall(log)
                found[key][0] += grades.count("within")
            else:
                grades = SIMULATOR_LINE.findall(log)
                found[key][0] += grades.count("PASS")
            found[key][1] += len(grades)
            if code != 0 and "FAIL" not in grades:
                tail = log.splitlines()[-voyager_ci.ERROR_LINES :]
                found["errors"].append([str(folder), mode, tail])
        log_path = folder / "simulator_neff.log"
        argv = ["bash", "-c", _NEFF_SCRIPT, "bash", args.trn_env]
        argv += [str(CHECK), str(folder), target, args.neffs]
        _run_check(argv, args, env, log_path)
        compiled = NEFF_LINE.findall(log_path.read_text())
        found["neff"][0] += compiled.count("ok")
        found["neff"][1] += len(compiled)
    graded = bool(manifests) and not found["errors"]
    # A program output's score is information only: the kernels, graded on
    # their reference inputs, and the NEFFs decide.
    passed = all(p == t for p, t in (found["kernels"], found["neff"]))
    found["verified"] = graded and passed
    return found


def numeric_findings(command, build, args):
    """``voyager.numeric_findings`` of entry ``command``'s build, its
    connected check made on its manifests, and the simulator's findings
    on the Trn2 core (``simulator_findings``): FAILED when the simulator
    fails."""
    accepted = voyager_ci.accepted_scores().get(_label(command))
    found = voyager_ci.numeric_findings(
        build, command.expected_failure, accepted, is_strict=False
    )
    if build.broken:
        return found
    found["connected"] = connected_violations(build.dest)
    found["simulator"] = simulator_findings(build, TARGET, args)
    if found["connected"] or not found["simulator"]["verified"]:
        found["verdict"] = "FAILED"
    return found


def _changed(own, replayed, folder, name):
    """Whether file ``name`` of program ``folder`` differs between two
    builds: ``kernels.json``'s kernels, or ``kernels.py``'s text."""
    texts = [(dest / folder / name).read_text() for dest in (own, replayed)]
    if name == "kernels.json":
        texts = [
            [
                {key: kernel[key] for key in kernel.keys() - SEARCH_NOTES}
                for kernel in json.loads(text)["kernels"]
            ]
            for text in texts
        ]
    return texts[0] != texts[1]


def replay_comparison(own, replayed):
    """How the build with replayed decisions differs from the entry's own:
    whether it compiled (else its ``error``), whether ``kernels.json``'s
    kernels or ``kernels.py`` changed in any program, and the kernels
    ``replayed`` and ``not_replayed`` (``[kernel, reason]``)."""
    found = {"compiled": not replayed.broken}
    if replayed.broken:
        found["error"] = replayed.log.splitlines()[-voyager_ci.ERROR_LINES :]
        return found
    olds = voyager_ci.outputs(own.dest, (PROGRAM_FILE,))
    news = voyager_ci.outputs(replayed.dest, (PROGRAM_FILE,))
    for name in ("kernels.json", "kernels.py"):
        found[f"{name.replace('.', '_')}_changed"] = olds != news or any(
            _changed(own.dest, replayed.dest, manifest.parent, name)
            for manifest in olds
        )
    kernels = list(voyager_ci.REPLAY_LINE.finditer(replayed.log))
    found["replayed"] = sum(1 for k in kernels if k["reason"] is None)
    found["not_replayed"] = [
        [k["kernel"], k["reason"]] for k in kernels if k["reason"] is not None
    ]
    return found


def check_entry(command, run_dir, args):
    """Compiles one entry and makes the checks ``--check`` names on it.

    Returns:
        Its ``results.json`` entry: argv, folder, status and by program the
        checksum of its text; under
        ``numerics`` its findings (``numeric_findings``); under
        ``baseline`` the replay's comparison (``replay_comparison``), or
        ``no recorded decisions``.
    """
    label = _label(command)
    own = compile_command(command, run_dir, args)
    entry = {
        "argv": shlex.split(own.log.splitlines()[0].removeprefix("$ ")),
        "dir": str(own.dest),
        "status": own.status,
        "kernels.py": voyager_ci.checksums(own.dest, "kernels.py"),
    }
    if "numerics" in args.check:
        entry["numerics"] = numeric_findings(command, own, args)
    if "baseline" in args.check:
        folder = Path(args.decisions or "") / label
        decisions = folder / voyager_ci.DECISIONS_FILE
        if args.decisions is None or not decisions.exists():
            entry["baseline"] = "no recorded decisions"
        elif own.broken:
            entry["baseline"] = "does not compile"
        else:
            replayed = compile_command(
                command,
                run_dir / "replayed",
                args,
                ["--replay_decisions", str(decisions)],
            )
            entry["baseline"] = replay_comparison(own, replayed)
            entry["baseline"]["decisions"] = str(decisions)
    return entry


def report_lines(results):
    """The report: one line per entry with its build, numeric verdict,
    kernels passing in the simulator, NEFFs, program outputs within the
    limit (information only), connected violations, its findings and its
    replay comparison."""
    lines = []
    for label, entry in results.items():
        found = entry.get("numerics", {"verdict": entry["status"]})
        line = f"{found['verdict']:<7} {label}: {entry['status']}"
        simulated = found.get("simulator")
        if simulated:
            kernels, neffs, outputs = (
                simulated[key] for key in ("kernels", "neff", "outputs")
            )
            line += (
                f" kernels {kernels[0]}/{kernels[1]}, NEFFs {neffs[0]}/"
                f"{neffs[1]}, outputs within limit (info) "
                f"{outputs[0]}/{outputs[1]}, "
                f"{len(found['connected'])} connected violations"
            )
            for _, mode, tail in simulated["errors"]:
                last = tail[-1] if tail else ""
                line += f"; simulator {mode} stopped: {last}"
        elif "compiled" in found and not found["compiled"]:
            error = found["error"][-1] if found["error"] else ""
            line += f" does not compile: {error}"
        lines.append(line)
        lines += [f"    finding: {f}" for f in found.get("findings", [])]
        replay = entry.get("baseline")
        if isinstance(replay, dict) and replay["compiled"]:
            table = "changed" if replay["kernels_json_changed"] else "same"
            source = "changed" if replay["kernels_py_changed"] else "same"
            lines.append(
                f"    replayed decisions: kernels.json {table}, kernels.py "
                f"{source}; {replay['replayed']} kernels replayed, "
                f"{len(replay['not_replayed'])} not"
            )
        elif replay is not None:
            lines.append(f"    replayed decisions: {replay}")
    return lines


def run(args, out, commands):
    """Checks every command, ``--jobs`` at a time, and writes
    ``report.txt`` and ``results.json``; returns the exit code."""
    run_dir = out / datetime.now().strftime(voyager_ci.TS_FORMAT)
    run_dir.mkdir()
    print(f"trainium checks ({', '.join(args.check)}) -> {run_dir}")
    results = {}
    if args.threads:
        cores = sorted(os.sched_getaffinity(0))
        for first in range(0, len(cores), args.threads):
            _FREE_CORES.put(cores[first : first + args.threads])
    pool = ThreadPoolExecutor(args.jobs)
    try:
        futures = {
            pool.submit(check_entry, command, run_dir, args): _label(command)
            for command in voyager_ci.longest_first(commands)
        }
        for done, future in enumerate(as_completed(futures), 1):
            label = futures[future]
            results[label] = future.result()
            print(f"[{done}/{len(futures)}] {label}", flush=True)
    except BaseException:
        # Stopped or crashed: end the running compiles, which the pool
        # would otherwise wait out.
        voyager_ci.COMPILES.stop()
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    results = {_label(c): results[_label(c)] for c in commands}
    (run_dir / "results.json").write_text(json.dumps(results, indent=1))
    count = sum(voyager_ci.failed(entry) for entry in results.values())
    warned = sum(
        entry.get("numerics", {}).get("verdict") == "WARN"
        for entry in results.values()
    )
    lines = report_lines(results)
    with_warnings = f"{warned} passed with warnings"
    lines.append(
        f"RESULT: FAIL ({count} FAILED, {with_warnings})"
        if count
        else f"RESULT: PASS ({with_warnings})"
    )
    report = "\n".join(lines) + "\n"
    (run_dir / "report.txt").write_text(report)
    print("\n" + report)
    return 1 if count else 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        help="Folder for runs (created if missing); one run uses it at a "
        "time.",
    )
    parser.add_argument(
        "--check",
        nargs="+",
        choices=voyager_ci.CHECKS,
        default=["numerics"],
        help="The checks to make: numerics, baseline, or both (default: "
        "numerics).",
    )
    parser.add_argument(
        "--decisions",
        help="Folder of recorded decisions, <label>/decisions.json per "
        "entry, which --check baseline replays.",
    )
    parser.add_argument(
        "--real_weights",
        action="store_true",
        help="Load each CI model's real checkpoint instead of random "
        "weights from its committed config.",
    )
    parser.add_argument(
        "--trn_env",
        metavar="SCRIPT",
        help="Script setting up the Neuron SDK env the NKI CPU simulator "
        "runs in (neuronx-cc and NKI); required unless --list.",
    )
    parser.add_argument(
        "--neffs",
        metavar="DIR",
        help="Folder that keeps the compiled kernels for later runs "
        "(default: neffs in output_dir). It can be deleted between two runs.",
    )
    parser.add_argument(
        "--only",
        action="append",
        metavar="SUBSTR",
        help="Run only entries whose <network>/<scheme>/trn2 label SUBSTR "
        "selects (voyager.matches; repeatable).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print each entry's argv, one per line, and exit.",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="Entries to check at once."
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="CPU threads each command may use (OMP / MKL / OpenBLAS); "
        "unset leaves each command its default.",
    )
    args = parser.parse_args()

    commands = voyager_ci.selected(COMMANDS, args.only, _BY_HAND, _label)
    if args.list:
        for command in commands:
            _, _, argv = _build(command, Path(voyager_ci.RUN_DIR))
            print(shlex.join(argv))
        return 0
    if not args.output_dir:
        parser.error("output_dir is required (unless --list)")
    if not commands:
        parser.error(f"--only {args.only} matched no entries")
    if args.trn_env is None:
        parser.error("--trn_env is required (unless --list)")
    args.trn_env = os.path.expanduser(args.trn_env)

    # Exit through the cleanup below when the run is stopped. A signal
    # already ignored, as nohup ignores SIGHUP, stays ignored.
    for sig in voyager_ci.STOP_SIGNALS:
        if signal.getsignal(sig) is not signal.SIG_IGN:
            signal.signal(sig, voyager_ci.stop_on_signal)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.neffs = os.path.abspath(args.neffs or out / "neffs")
    # The compiles write no bytecode into this tree.
    os.environ.setdefault("PYTHONPYCACHEPREFIX", str(out / "pycache"))
    with voyager_ci.locked(out):
        return run(args, out, commands)


if __name__ == "__main__":
    sys.exit(main())
