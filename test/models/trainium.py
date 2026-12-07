#!/usr/bin/env python
"""Regression CI for the Trainium backend.

Compiles a fixed set of one-layer design points with
``benchmarks/trainium/compile_lm.py``, checks each one's kernels in the NKI CPU
simulator (``check.py --distinct``) and drops every point's outputs into a
date+time folder under a user-supplied output location.  Each point's Trainium
``model.txt``, ``layers.txt`` and ``kernels.txt`` (its distinct kernels, named
by a digest of their NKI source, with their call counts) are compared with the
previous run's. The Voyager CI beside it, ``voyager.py``, instead checks each
build's numerics and replays recorded decisions; this script takes only its
``--only`` matching and its output listing from it.

Usage (from the repo root, in the Voyager env)::

    python test/models/trainium.py <output_dir> \\
        --neuron_env <script> [--jobs 3] [--cores 32-63] [--only SUBSTR] \\
        [--neff] [--trace] [--device --run_point <script>]
    python test/models/trainium.py --list

Every step but the build runs in the Neuron SDK environment, which
``--neuron_env`` names: a shell script the CI sources to activate the SDK's
Python environment (neuronx-cc and NKI).  ``--neff`` also compiles each
distinct kernel to a NEFF for its target, ``--trace`` traces the whole step
into one NEFF (``trace.py``) and reports its SB spills, and ``--device``
runs the traced step on a Trn2 host through ``--run_point``, a script of
your own that uploads the point's traced step, runs it there and fetches
the device's ``run.json`` (its contract is in ``--help``).  The host must
already be up: the CI never starts it.  The device runs one point at a time
and is a Trn2, so ``--device`` takes only ``trn2`` points.  The device's
``run.json`` is copied into the point's folder and its latency reported.
Every step runs under ``taskset`` on its job's share of ``--cores``, at
``nice`` 10, with no GPU.  A point passes when every step does; its
``tensors.pt`` (2.5 GB for Llama-3.1-8B) is then deleted, and kept when a
step fails.  Exits non-zero on any FAILED or MISMATCH.
"""

import argparse
import difflib
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import voyager as voyager_ci

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPILE_LM = REPO_ROOT / "benchmarks" / "trainium" / "compile_lm.py"
RUNTIME = REPO_ROOT / "src" / "voyager_compiler" / "backend" / "trainium"
CHECK = RUNTIME / "runtime" / "check.py"
TRACE = RUNTIME / "runtime" / "trace.py"
# The Trn2 host has one NeuronCore: one point runs on it at a time.
DEVICE = threading.Lock()

# Timestamp folder format; lexicographic sort == chronological sort.
TS_FORMAT = "%Y-%m-%d_%H-%M-%S"
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
# Number of unified-diff lines shown in the report for a mismatch.
DIFF_EXCERPT_LINES = 60
# The verdicts that fail a run.
GATED = ("FAILED", "MISMATCH")

TITLE = "trainium CI"
# The files each point's outputs are compared by.
OUTPUTS = ("model.txt", "layers.txt", "kernels.txt")
# Every point compiles a 1024-token step.
CONTEXT = 1024

LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
QWEN = "Qwen/Qwen3-4B"
GEMMA = "google/gemma-3-1b-it"


@dataclass(frozen=True)
class Point:
    """One design point: a model's step compiled for one NeuronCore.

    Attributes:
        network: The model's short name, the label's first segment.
        model: Its Hugging Face checkpoint.
        dtype: The ``compile_lm.py`` ``--dtype``.
        phase: ``prefill`` or ``decode``.
        target: The core, ``trn2`` or ``trn3``.
        variant: What sets the point apart, appended to the phase in its
            label.
        extra: Any other ``compile_lm.py`` flags.
        layers: How many decoder layers it compiles.
    """

    network: str
    model: str
    dtype: str
    phase: str
    target: str = "trn2"
    variant: str = ""
    extra: str = ""
    layers: int = 1

    @property
    def label(self):
        """The point's label, ``<network>/<dtype>/<phase>[_<variant>]``."""
        step = f"{self.phase}_{self.variant}" if self.variant else self.phase
        return f"{self.network}/{self.dtype}/{step}"


_MERGED = "--merge-linears"
# MX attention (``sdpa_mx``) does not lower to Trainium: an MX point
# decomposes its attention, whose matmuls stay BF16.
_EAGER = "--attention eager"

POINTS = [
    Point("llama31", LLAMA, "bf16", "prefill"),
    Point("llama31", LLAMA, "bf16", "decode"),
    Point("llama31", LLAMA, "fp8", "prefill", variant="merged", extra=_MERGED),
    Point("llama31", LLAMA, "fp8", "decode", variant="merged", extra=_MERGED),
    Point("llama31", LLAMA, "fp8", "prefill"),
    Point("llama31", LLAMA, "mxfp8", "prefill", "trn3", "eager", _EAGER),
    Point("llama31", LLAMA, "mxfp8", "decode", "trn3", "eager", _EAGER),
    Point("llama31", LLAMA, "mxfp8_e5m2", "prefill", "trn3", "eager", _EAGER),
    Point("llama31", LLAMA, "bf16", "prefill", variant="eager", extra=_EAGER),
    Point("llama31", LLAMA, "bf16", "decode", variant="2layers", layers=2),
    Point("qwen3", QWEN, "bf16", "prefill"),
    Point("qwen3", QWEN, "fp8", "decode"),
    Point("gemma3", GEMMA, "bf16", "prefill"),
    Point("gemma3", GEMMA, "bf16", "decode"),
]
assert len({p.label for p in POINTS}) == len(POINTS), "duplicate labels"


def _find_previous_run(out_dir, current):
    """Newest timestamp dir under ``out_dir`` that isn't ``current``."""
    runs = sorted(
        p.name
        for p in out_dir.iterdir()
        if p.is_dir() and TS_RE.match(p.name) and p.name != current
    )
    return out_dir / runs[-1] if runs else None


def compare(label, failed, run_dir, prev_run, names):
    """Classifies one label's output files against the previous run's.

    Args:
        label: The command's label, its folder under each run.
        failed: The command wrote no outputs to compare.
        run_dir: This run's folder.
        prev_run: The previous run's folder, or ``None``.
        names: The names of the files compared (``outputs``).

    Returns:
        ``(verdict, diff_excerpt)``.  ``diff_excerpt`` is non-empty only for
        a MISMATCH.
    """
    if failed:
        return "FAILED", ""
    previous = (
        set()
        if prev_run is None
        else set(voyager_ci.outputs(prev_run / label, names))
    )
    if not previous:
        return "NEW", ""

    programs = set(voyager_ci.outputs(run_dir / label, names))
    diff = [
        f"only in {run.name}/{label}: {program}"
        for run, only in (
            (prev_run, previous - programs),
            (run_dir, programs - previous),
        )
        for program in sorted(only)
    ]
    for program in sorted(programs & previous):
        diff += difflib.unified_diff(
            (prev_run / label / program).read_text().splitlines(),
            (run_dir / label / program).read_text().splitlines(),
            fromfile=f"{prev_run.name}/{label}/{program}",
            tofile=f"{run_dir.name}/{label}/{program}",
            lineterm="",
        )
    if not diff:
        return "MATCH", ""
    return "MISMATCH", "\n".join(diff[:DIFF_EXCERPT_LINES])


def open_run(output_dir, title, names):
    """Makes this run's timestamped folder and prints what it compares.

    Args:
        output_dir: The folder holding every run (created if missing).
        title: The CI's name, printed first.
        names: The names of the files compared (``outputs``).

    Returns:
        ``(run_dir, prev_run)``: this run's folder and the newest earlier
        run's, or ``None`` when there is none.
    """
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(TS_FORMAT)
    run_dir = out_dir / timestamp
    run_dir.mkdir()

    prev_run = _find_previous_run(out_dir, timestamp)

    print(f"{title} -> {run_dir}")
    if prev_run is not None:
        compared = ", ".join(names)
        print(f"comparing {compared} against previous run: {prev_run.name}")
    else:
        print("no previous run found; this run is the baseline")
    return run_dir, prev_run


def run_all(items, run, jobs):
    """Runs ``run`` on each of ``items``, ``jobs`` at a time.

    Prints each item's verdict as it lands.

    Args:
        items: What is run, e.g. the commands.
        run: Runs one item and returns its ``(label, status, verdict,
            excerpt)``.
        jobs: How many run at once.

    Returns:
        Each item's ``run`` result, in the order of ``items``.
    """
    print(f"running {len(items)} commands, {jobs} at a time\n")
    results = [None] * len(items)
    with ThreadPoolExecutor(jobs) as pool:
        futures = {pool.submit(run, c): i for i, c in enumerate(items)}
        for done, future in enumerate(as_completed(futures), 1):
            label, status, verdict, excerpt = future.result()
            results[futures[future]] = (label, status, verdict, excerpt)
            suffix = "" if status == "ok" else f" ({status})"
            print(f"[{done}/{len(items)}] {label} ... {verdict}{suffix}")
            sys.stdout.flush()
    return results


def build_report(results, run_dir, prev_run, title):
    """Renders the summary written to ``report.txt`` and stdout.

    A label in the previous run that is absent from ``results`` is reported
    MISSING; it is found as the first three path segments of a ``model.txt``
    there, so every label must be three segments and write one.

    Args:
        results: Each command's ``(label, status, verdict, excerpt)``.
        run_dir: This run's folder.
        prev_run: The previous run's folder, or ``None``.
        title: The CI's name, heading the report.

    Returns:
        The report's text, ending in ``RESULT: PASS`` or ``RESULT: FAIL``.
    """
    counts = {}
    for _, _, verdict, _ in results:
        counts[verdict] = counts.get(verdict, 0) + 1

    lines = []
    lines.append("=" * 70)
    lines.append(f"{title} report  ({run_dir.name})")
    if prev_run is not None:
        lines.append(f"compared against: {prev_run.name}")
    else:
        lines.append("compared against: (none - baseline run)")
    lines.append("=" * 70)

    order = ["MATCH", "NEW", "MISMATCH", "FAILED", "MISSING"]
    summary = "  ".join(f"{v}={counts[v]}" for v in order if v in counts)
    lines.append(f"totals: {summary}")
    lines.append("")

    # Detail any non-clean verdicts.
    for label, status, verdict, excerpt in results:
        if verdict in ("MATCH", "NEW"):
            continue
        detail = f"  - {verdict}: {label}"
        if status != "ok":
            detail += f" [{status}; see {label}/run.log]"
        lines.append(detail)
        if excerpt:
            for dl in excerpt.splitlines():
                lines.append(f"      {dl}")

    # Numeric warnings: reported, never gated.
    warned = [r for r in results if r[1] in ("numeric_drift", "unverified")]
    if warned:
        lines.append("")
        lines.append("numeric warnings (not gated):")
        for label, status, _, _ in warned:
            lines.append(f"  - {status}: {label} [see {label}/run.log]")

    # Labels present in the previous run but absent now.
    if prev_run is not None:
        current_labels = {r[0] for r in results}
        # A label is the first three path segments; training nests its
        # programs' model.txt one level further down.
        previous = {
            "/".join(p.relative_to(prev_run).parts[:3])
            for p in prev_run.rglob("model.txt")
        }
        for label in sorted(previous - current_labels):
            lines.append(f"  - MISSING: {label} (in {prev_run.name})")

    bad = any(r[2] in GATED for r in results)
    lines.append("")
    lines.append("RESULT: FAIL" if bad else "RESULT: PASS")
    return "\n".join(lines)


def steps(point, dest, args, run_name):
    """Lists the steps that build and check ``point``, in order.

    The build always runs, then the simulator check; ``--neff``, ``--trace``
    and ``--device`` add their steps, and ``--device`` implies ``--trace``,
    since the device runs the traced step.  Every step but the build runs in
    the Neuron env ``--neuron_env`` activates.

    Args:
        point: The design point.
        dest: The folder its outputs go to.
        args: The parsed command line.
        run_name: The name of its run on the Trn2 host.

    Returns:
        Each step's ``(name, argv)``.
    """
    build = [
        sys.executable,
        str(COMPILE_LM),
        f"--model={point.model}",
        f"--phase={point.phase}",
        f"--context={CONTEXT}",
        f"--layers={point.layers}",
        f"--target={point.target}",
        f"--dtype={point.dtype}",
        *shlex.split(point.extra),
        f"--out={dest}",
    ]
    out = shlex.quote(str(dest))
    trn = [
        ("check", f"python {CHECK} {out} --distinct"),
        ("neff", f"python {CHECK} {out} --neff --target {point.target}"),
        (
            "trace",
            f"python {TRACE} {out} --phase {point.phase} "
            f"--target {point.target} --weights-from {point.model}",
        ),
    ]
    wanted = {"check"}
    wanted |= {n for n in ("neff", "trace") if getattr(args, n)}
    if args.device:
        # The --run_point script leaves each run's run.json under runs/ in
        # its own folder.
        run_point_script = Path(args.run_point)
        run_json = run_point_script.parent / "runs" / run_name / "run.json"
        device = (
            f"bash {shlex.quote(str(run_point_script))} {out} {run_name} "
            f"&& cp {shlex.quote(str(run_json))} {out}/"
        )
        trn.append(("device", device))
        wanted |= {"trace", "device"}
    neuron_env = shlex.quote(args.neuron_env)
    return [("build", build)] + [
        (name, ["bash", "-c", f"source {neuron_env} >/dev/null && {command}"])
        for name, command in trn
        if name in wanted
    ]


def write_kernels(dest):
    """Writes ``dest/kernels.txt`` from the translation's ``manifest.json``.

    Each line names a distinct kernel, in the order it is first called, with
    its call count and its first op.

    Args:
        dest: The point's output folder.
    """
    with open(dest / "manifest.json") as f:
        calls = [s for s in json.load(f)["steps"] if s["kernel"] is not None]
    counts, first = {}, {}
    for call in calls:
        counts[call["kernel"]] = counts.get(call["kernel"], 0) + 1
        first.setdefault(call["kernel"], call["ops"][0])
    lines = [f"{k} x{n} {first[k]}" for k, n in counts.items()]
    (dest / "kernels.txt").write_text("\n".join(lines) + "\n")


def run_point(point, run_dir, prev_run, args, env, cores):
    """Runs each step of ``point`` until one fails and compares its outputs.

    The steps run on a share of the cores taken from ``cores`` and given
    back after; the device step waits for the device.  Each step's output
    goes to ``run.log`` and its wall time to ``steps.json``.  The status is
    ``ok``, ``<step>_failed``, ``no_output`` (a build that exits cleanly
    without a Trainium ``model.txt``) or ``crashed`` (an exception in the CI
    itself, whose traceback becomes the excerpt).  A point whose steps did
    not all pass is FAILED unless its outputs MISMATCH.

    Args:
        point: The design point.
        run_dir: This run's folder.
        prev_run: The previous run's folder, or ``None``.
        args: The parsed command line.
        env: The steps' environment.
        cores: A queue of ``taskset`` core ranges, one per job.

    Returns:
        ``(label, status, verdict, excerpt)``, as ``run_all``
        takes it.
    """
    label = point.label
    dest = run_dir / label
    dest.mkdir(parents=True)
    run_name = f"ci_{run_dir.name}_{label.replace('/', '_')}"
    status, seconds = "ok", {}
    share = cores.get()
    try:
        with open(dest / "run.log", "w") as log:
            for name, argv in steps(point, dest, args, run_name):
                argv = ["taskset", "-c", share, "nice", "-n", "10", *argv]
                log.write("$ " + shlex.join(argv) + "\n\n")
                log.flush()
                with DEVICE if name == "device" else nullcontext():
                    start = time.monotonic()
                    proc = subprocess.run(
                        argv, cwd=dest, env=env, stdout=log, stderr=log
                    )
                    seconds[name] = round(time.monotonic() - start, 1)
                log.write(f"\n[{name}: exit {proc.returncode}]\n\n")
                log.flush()
                if proc.returncode != 0:
                    status = f"{name}_failed"
                    break
                if name == "build":
                    if not (dest / "model.txt").exists():
                        status = "no_output"
                        break
                    write_kernels(dest)
        built = status not in ("build_failed", "no_output")
        verdict, excerpt = compare(label, not built, run_dir, prev_run, OUTPUTS)
    except Exception:
        status, verdict, excerpt = "crashed", "FAILED", traceback.format_exc()
        with open(dest / "run.log", "a") as log:
            log.write(excerpt)
    finally:
        cores.put(share)
    (dest / "steps.json").write_text(json.dumps(seconds) + "\n")
    if status == "ok":
        (dest / "tensors.pt").unlink(missing_ok=True)
    elif verdict in ("MATCH", "NEW"):
        verdict = "FAILED"
    return label, status, verdict, excerpt


def summary(results, run_dir, prev_run):
    """Tabulates each point's step times, simulator results and latencies.

    A row gives the point's wall time by step, how many of its simulated
    kernels passed, its predicted step time (the previous run's beside it)
    and, when traced, its SB spills and, when run on the device, its median
    device latency.

    Args:
        results: Each point's ``(label, status, verdict, excerpt)``.
        run_dir: This run's folder.
        prev_run: The previous run's folder, or ``None``.

    Returns:
        The table's text.
    """

    def predicted(run, label):
        """Reads a point's predicted step time from a run.

        Args:
            run: The run's folder, or ``None``.
            label: The point's label.

        Returns:
            The time in ms, or ``None`` when ``run`` is ``None`` or the
            point wrote no ``predicted.json``.
        """
        path = run / label / "predicted.json" if run else None
        if path is None or not path.exists():
            return None
        return json.loads(path.read_text())["total_s"] * 1e3

    lines = ["", "per point (wall s by step; predicted ms, previous run's)"]
    for label, _, verdict, _ in results:
        dest = run_dir / label
        seconds = json.loads((dest / "steps.json").read_text())
        timing = " ".join(f"{k} {v:.0f}" for k, v in seconds.items())
        log = (dest / "run.log").read_text()
        passed = len(re.findall(r"^PASS \[", log, re.M))
        failed = len(re.findall(r"^FAIL \[", log, re.M))
        row = f"  {label:<32} {verdict:<8} {sum(seconds.values()):>5.0f} s"
        row += f" ({timing})  sim {passed}/{passed + failed}"
        now, before = predicted(run_dir, label), predicted(prev_run, label)
        if now is not None:
            row += f"  {now:.3f} ms"
            row += "" if before is None else f" ({before:.3f})"
        spills = dest / "log-neuron-cc.txt"
        if spills.exists():
            found = re.findall(r"SB spills = (\d+)", spills.read_text())
            row += f"  SB spills {','.join(sorted(set(found), key=int))}"
        device = dest / "run.json"
        if device.exists():
            p50 = json.loads(device.read_text())["p50_s"] * 1e3
            row += f"  device p50 {p50:.3f} ms"
        lines.append(row)
    return "\n".join(lines)


def main():
    """Runs the selected points, or lists their steps under ``--list``.

    Returns:
        The exit status: 1 when a point is FAILED or MISMATCH, else 0.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("output_dir", nargs="?")
    parser.add_argument(
        "--only",
        action="append",
        metavar="SUBSTR",
        help="run only the points whose label it selects (repeatable; "
        "matched as test/models/voyager.py matches)",
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--cores",
        default="32-63",
        help="the CPU range FIRST-LAST (or one CPU) the jobs share, split "
        "evenly between them",
    )
    parser.add_argument(
        "--threads", type=int, default=4, help="OMP / MKL threads per step"
    )
    parser.add_argument("--neff", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--device", action="store_true")
    parser.add_argument(
        "--neuron_env",
        metavar="SCRIPT",
        help="a shell script that activates the Neuron SDK environment "
        "(neuronx-cc, NKI); every step but the build sources it. Required "
        "unless --list",
    )
    parser.add_argument(
        "--run_point",
        metavar="SCRIPT",
        help="--device's script, run as 'bash SCRIPT <point_dir> "
        "<run_name>': it uploads the point's traced step to the Trn2 host, "
        "runs it and leaves the device's run.json at "
        "runs/<run_name>/run.json in SCRIPT's folder. Required with --device",
    )
    args = parser.parse_args()

    points = [
        p
        for p in POINTS
        if not args.only
        or any(voyager_ci.matches(p.label, s) for s in args.only)
    ]
    if args.list:
        # Show the inputs not given as placeholders.
        args.neuron_env = args.neuron_env or "<neuron_env>"
        args.run_point = args.run_point or "<run_point>"
        for point in points:
            print(point.label)
            dest = Path("<run_dir>") / point.label
            for name, argv in steps(point, dest, args, "<name>"):
                print(f"    {name}: {shlex.join(argv)}")
        return 0
    if not args.output_dir:
        parser.error("output_dir is required (unless --list)")
    if not args.neuron_env:
        parser.error("--neuron_env is required (unless --list)")
    if args.device and not args.run_point:
        parser.error("--device needs --run_point")
    if not points:
        parser.error(f"--only {args.only} matched no points")
    trn3 = [p.label for p in points if p.target != "trn2"]
    if args.device and trn3:
        parser.error(
            f"--device runs on a Trn2; these points target trn3: {trn3} "
            "(select the trn2 points with --only)"
        )

    cpus = re.fullmatch(r"(\d+)(?:-(\d+))?", args.cores)
    if cpus is None:
        parser.error("--cores must be FIRST-LAST or one CPU")
    first, last = int(cpus[1]), int(cpus[2] or cpus[1])
    if last < first:
        parser.error("--cores must be FIRST-LAST with FIRST <= LAST")
    count = last - first + 1
    if not 1 <= args.jobs <= count:
        parser.error(f"--jobs must be 1 to {count}, the cores in --cores")
    cores = queue.Queue()
    for j in range(args.jobs):
        lo = first + j * count // args.jobs
        hi = first + (j + 1) * count // args.jobs - 1
        cores.put(f"{lo}-{hi}")

    run_dir, prev_run = open_run(args.output_dir, TITLE, OUTPUTS)
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=str(REPO_ROOT / "src"),
    )
    results = run_all(
        points,
        lambda p: run_point(p, run_dir, prev_run, args, env, cores),
        args.jobs,
    )
    report = build_report(results, run_dir, prev_run, TITLE)
    report += "\n" + summary(results, run_dir, prev_run)
    (run_dir / "report.txt").write_text(report + "\n")
    print("\n" + report)
    return 1 if any(r[2] in GATED for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
