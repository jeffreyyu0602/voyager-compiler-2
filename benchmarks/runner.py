"""Unified design-space sweep: every axis in one run, one aggregate workbook.

Replaces the individual ``sweep_context / sweep_model_size / sweep_quant /
sweep_family / sweep_hardware`` scripts.  All of them radiate from the same
baseline design point (Llama-3.1-8B, 64x64 PE, 2 MB SRAM, W8A8, length 1024),
so run separately they recompile that point many times over.  Here every axis's
points are collected, **deduplicated by config** (a ``SweepConfig`` fully
determines a compile, so ``astuple(cfg)`` is the key), and run through one
shared parallel pool -- the baseline point compiles once and its result feeds
every sweep that shares it.

The output is a single ``results.xlsx`` with one named sheet per sweep:

* ``baseline_prefill`` / ``baseline_decode`` -- the per-module runtime
  breakdown (stacked-bar chart), via :mod:`per_module_latency_chart`.
* ``context`` / ``model_size`` / ``quant`` / ``family`` / ``hardware`` --
  total latency (seconds) + total DRAM traffic (GB) per config point, as the
  dual-axis chart in :mod:`latency_dram_chart` (prefill + decode; hardware's
  pe / sram / bw sub-sweeps each get their own pair).

    python benchmarks/runner.py
    python benchmarks/runner.py --only quant --only hardware
    python benchmarks/runner.py --jobs 8 --fast

``--no-pipelined`` turns off software pipelining (L2 double buffering) for
*every* point in the run, so one sweep per arm into its own ``--out`` gives the
ablation across all axes:

    python benchmarks/runner.py --out results/full
    python benchmarks/runner.py --no-pipelined --out results/nopipe
    python benchmarks/claude/gen_diff.py --out ablation_pipelining.md \
        --old results/nopipe/results.xlsx --new results/full/results.xlsx \
        --old-tag no-pipelining --new-tag full
"""

import argparse
import os
import re
import sys
import traceback
from collections import namedtuple
from dataclasses import astuple

import common
import latency_dram_chart as ldc
import plot_model_size_scaling
import plot_results_mpl

from voyager_compiler.dram import DramSystem

# -- axis definitions (moved from the individual sweep scripts) ---------------
CONTEXT_LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8192]

MODEL_SIZES = [
    ("meta-llama/Llama-3.2-1B", "1B"),
    ("meta-llama/Llama-3.2-3B", "3B"),
    ("meta-llama/Llama-2-7b-hf", "7B"),
    ("meta-llama/Llama-3.1-8B", "8B"),
    ("meta-llama/Llama-2-13b-hf", "13B"),
]

# (label, weight_bits, act_bits).  The decode KV cache follows ``act_bits``
# unless ``--kv-bits`` asks for a KIVI width.
QUANT_CONFIGS = [
    ("W16A16", 16, 16),
    ("W8A8", 8, 8),
    ("W4A8", 4, 8),
    ("W4A4", 4, 4),
]

FAMILY_MODELS = [
    ("meta-llama/Llama-3.1-8B", "Llama 3.1"),
    ("mistralai/Mistral-7B-v0.3", "Mistral"),
    ("Qwen/Qwen2.5-7B", "Qwen 2.5"),
    ("google/gemma-2-9b", "Gemma 2"),
    ("Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL"),
]

PE_ARRAYS = [(16, 16), (32, 32), (64, 64), (128, 128), (256, 256)]
SRAM_EFFECTIVE_MB = [0.5, 1, 2, 4, 8, 16]
BANDWIDTH_SCALES = [0.125, 0.25, 0.5, 1, 2, 4]
# Under --dram-sim the bandwidth axis is the part's channel count instead.
DRAM_CHANNELS = [1, 2, 4, 8, 16]

MODES = ("prefill", "decode")

# The sweep whose model is fixed at the baseline carries it in the chart title;
# model-varying sweeps (model_size / family) leave the prefix blank.
BASELINE_PREFIX = "Llama 3.1 8B"

# One design point: which sheet/group it lands in, its category label + mode,
# and the config to compile.
Point = namedtuple("Point", "sheet prefix group axis_title label mode cfg")

# Sheet order in the workbook (baseline breakdown sheets are prepended).
SHEET_ORDER = ["context", "model_size", "quant", "family", "hardware"]


def build_points(args):
    """Every whole-graph design point across all axes, as a flat list."""
    pts = []

    for mode in MODES:
        for length in CONTEXT_LENGTHS:
            cfg = common.config_from_args(
                args, mode=mode, prompt_len=length, kv_len=length
            )
            pts.append(
                Point(
                    "context",
                    BASELINE_PREFIX,
                    "",
                    "Context Length",
                    str(length),
                    mode,
                    cfg,
                )
            )

    for model_id, label in MODEL_SIZES:
        for mode in MODES:
            cfg = common.config_from_args(args, model_id=model_id, mode=mode)
            pts.append(
                Point(
                    "model_size",
                    "",
                    "",
                    "Model Size",
                    label,
                    mode,
                    cfg,
                )
            )

    for label, w, a in QUANT_CONFIGS:
        for mode in MODES:
            cfg = common.config_from_args(
                args, mode=mode, weight_bits=w, act_bits=a
            )
            pts.append(
                Point(
                    "quant", BASELINE_PREFIX, "", "Precision", label, mode, cfg
                )
            )

    for model_id, label in FAMILY_MODELS:
        for mode in MODES:
            cfg = common.config_from_args(args, model_id=model_id, mode=mode)
            pts.append(
                Point("family", "", "", "Model Family", label, mode, cfg)
            )

    for pe in PE_ARRAYS:
        for mode in MODES:
            cfg = common.config_from_args(args, mode=mode, pe=pe)
            pts.append(
                Point(
                    "hardware",
                    BASELINE_PREFIX,
                    "pe",
                    "PE Array Size",
                    f"{pe[0]}x{pe[1]}",
                    mode,
                    cfg,
                )
            )
    for mb in SRAM_EFFECTIVE_MB:
        scratchpad_size = int(mb * 1024 * 1024)
        for mode in MODES:
            cfg = common.config_from_args(
                args, mode=mode, scratchpad_size=scratchpad_size
            )
            pts.append(
                Point(
                    "hardware",
                    BASELINE_PREFIX,
                    "sram",
                    "On-chip SRAM Size",
                    f"{mb}MB",
                    mode,
                    cfg,
                )
            )
    if args.dram_sim is not None:
        pts += _channel_points(args)
        return pts
    for scale in BANDWIDTH_SCALES:
        gbs = common.BASELINE_DRAM_BANDWIDTH_GBS * scale
        for mode in MODES:
            cfg = common.config_from_args(
                args, mode=mode, dram_bandwidth_gbs=gbs
            )
            pts.append(
                Point(
                    "hardware",
                    BASELINE_PREFIX,
                    "bw",
                    "DRAM Bandwidth",
                    f"{scale:g}x",
                    mode,
                    cfg,
                )
            )
    return pts


def _channel_points(args):
    """The bandwidth axis under ``--dram-sim``: the part at each of
    ``DRAM_CHANNELS``, its ``.ini`` written to ``<out>/dram/``, with the tile
    search told that part's peak bandwidth."""
    with open(args.dram_sim) as f:
        text = f.read()
    if not re.search(r"^channels\s*=", text, re.MULTILINE):
        raise ValueError(f"{args.dram_sim} does not set channels")
    out_dir = os.path.join(args.out, "dram")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.dram_sim))[0]
    pts = []
    for channels in DRAM_CHANNELS:
        path = os.path.join(out_dir, f"{stem}_{channels}ch.ini")
        with open(path, "w") as f:
            f.write(
                re.sub(
                    r"^channels\s*=.*$",
                    f"channels = {channels}",
                    text,
                    flags=re.MULTILINE,
                )
            )
        gbs = DramSystem(path).peak_gbps
        for mode in MODES:
            cfg = common.config_from_args(
                args, mode=mode, dram_sim=path, dram_bandwidth_gbs=gbs
            )
            pts.append(
                Point(
                    "hardware",
                    BASELINE_PREFIX,
                    "bw",
                    "DRAM Channels",
                    f"{channels}ch",
                    mode,
                    cfg,
                )
            )
    return pts


def _metrics_dict(m):
    """A Metrics -> the uniform field dict the metric sheet writes, plus the
    DRAMSim3 energy and the analytic formula's latency under --dram-sim."""
    out = {
        "total_latency": m.total_latency,
        "cpu_latency": m.cpu_latency,
        "accelerator_latency": m.accelerator_latency,
        "dram_total": m.dram_total_bytes,
        "dram_read": m.dram_read_bytes,
        "dram_write": m.dram_write_bytes,
        "dram_weight": m.dram_weight_bytes,
        "dram_activation": m.dram_activation_bytes,
        "dram_kv": m.dram_kv_bytes,
        "scratchpad": m.scratchpad_bytes,
        "num_layers": m.num_layers,
        "num_params": m.num_params,
    }
    if m.dram_energy_pj:
        out["dram_energy_mj"] = m.dram_energy_pj * 1e-9
        out["analytic_latency"] = m.analytic_latency
    return out


def _metric_sheets(points, metric_by_key):
    """Group the (surviving) design points back into ordered MetricSheets."""
    sheets = []
    for name in SHEET_ORDER:
        spts = [p for p in points if p.sheet == name]
        if not spts:
            continue
        groups = []
        seen = []
        for p in spts:  # preserve first-seen group order
            if p.group not in seen:
                seen.append(p.group)
        for gkey in seen:
            gpts = [p for p in spts if p.group == gkey]
            rows = []
            for p in gpts:
                m = metric_by_key.get(astuple(p.cfg))
                if m is None:
                    continue
                rows.append(
                    {
                        "group": gkey,
                        "point": p.label,
                        "mode": p.mode,
                        **_metrics_dict(m),
                    }
                )
            if rows:
                groups.append(ldc.MetricGroup(gpts[0].axis_title, rows))
        if groups:
            sheets.append(ldc.MetricSheet(name, spts[0].prefix, groups))
    return sheets


def _baseline_sheets(args):
    """The per-module breakdown sheets (prefill + decode).  A mode whose
    breakdown raises prints ``[error]`` and its traceback and is left out,
    so the sweep's other sheets are still written.  With ``--dump``, also
    write an xlsx + perfetto pair per block.

    Returns:
        ``(sheets, failed)``: the sheets built and the modes that raised.
    """
    sheets, failed = [], []
    for mode, head in (("prefill", "Prefill"), ("decode", "Decode")):
        cfg = common.config_from_args(args, mode=mode)
        dump_dir = (
            os.path.join(args.out, f"baseline_{mode}_blocks")
            if args.dump
            else None
        )
        try:
            rows = common.report_per_module(cfg, args.layer, dump_dir=dump_dir)
        except Exception:  # noqa: BLE001
            # A failed breakdown must not lose the sweep's other sheets;
            # main exits with an error once they are written.
            print(f"  [error] baseline {mode}:", flush=True)
            traceback.print_exc()
            failed.append(mode)
            continue
        title = f"{BASELINE_PREFIX} {head} Latency (cycles)"
        sheets.append(
            ldc.BreakdownSheet(
                f"baseline_{mode}", title, rows, common._display_name
            )
        )
    return sheets, failed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    # The axes drive these fields, so they are not user flags.
    common.add_config_args(
        p,
        exclude={
            "mode",
            "model_id",
            "weight_bits",
            "act_bits",
            "prompt_len",
            "kv_len",
            "pe",
            "scratchpad_size",
            "num_banks",
            "dram_bandwidth_gbs",
        },
    )
    p.add_argument(
        "--only",
        action="append",
        choices=["baseline", *SHEET_ORDER],
        help="Restrict to these sheets (repeatable); default: all.",
    )
    p.add_argument(
        "--layer",
        type=int,
        default=0,
        help="Decoder layer for the baseline per-module breakdown.",
    )
    p.add_argument(
        "--dump",
        action="store_true",
        help="Also write an xlsx + perfetto pair per baseline block, into "
        "<out>/baseline_<mode>_blocks/.",
    )
    p.add_argument("--out", default=common.default_out_dir())
    return p.parse_args()


def main():
    args = parse_args()
    if args.dram_sim is not None:
        # The tile search reads a GB/s figure: give it the part's peak.
        args.dram_sim = os.path.abspath(args.dram_sim)
        args.dram_bandwidth_gbs = DramSystem(args.dram_sim).peak_gbps
    selected = set(args.only) if args.only else {"baseline", *SHEET_ORDER}

    points = [p for p in build_points(args) if p.sheet in selected]

    # Deduplicate configs: the baseline point is shared across most sweeps, so
    # compile each distinct config once and fan the result back out.
    unique = {}
    for p in points:
        key = astuple(p.cfg)
        unique.setdefault(key, (p.cfg, f"{p.sheet}:{p.label}:{p.mode}"))
    keys = list(unique)
    print(
        f"[sweep] {len(points)} design points -> "
        f"{len(keys)} unique compiles"
    )

    # Before the first compile: a sweep killed hours in still records what it
    # ran, and the diff is the one that ran, not the tree at the end.
    os.makedirs(args.out, exist_ok=True)
    prov = common.write_provenance(args.out)
    print(
        f"[provenance] {prov['short']} "
        f"({'dirty' if prov['dirty'] else 'clean'}) -> "
        f"{os.path.join(args.out, 'provenance.txt')}"
    )
    if prov["dirty"]:
        print(
            "  WARNING: uncommitted changes present; results are not "
            "reproducible from the commit alone (see uncommitted.diff)."
        )

    results = common.run_points_parallel(
        [unique[k] for k in keys],
        args.jobs,
        args.threads_per_job,
        os.path.join(args.log_dir or args.out, "logs"),
        fast=args.fast,
        probe_layers=args.probe_layers,
        tag="sweep",
    )
    metric_by_key = dict(zip(keys, results))
    failed = [unique[k][1] for k, m in zip(keys, results) if m is None]

    sheets = []
    if "baseline" in selected:
        sheets, baseline_failed = _baseline_sheets(args)
        failed += [f"baseline {mode}" for mode in baseline_failed]
    sheets += _metric_sheets(points, metric_by_key)

    # Point results/latest at this run (a fresh timestamped dir by default), so
    # the newest aggregate is always reachable at a stable path.
    latest = os.path.join(common.RESULTS_DIR, "latest")
    try:
        if os.path.islink(latest) or os.path.exists(latest):
            os.remove(latest)
        os.symlink(os.path.abspath(args.out), latest)
    except OSError:
        pass  # a non-default --out on a filesystem without symlinks: skip

    path = os.path.join(args.out, "results.xlsx")
    ldc.write_aggregate(path, sheets)
    print(
        f"\nwrote {os.path.abspath(path)}  "
        f"({len(sheets)} sheets: {', '.join(s.name for s in sheets)})"
    )

    fig_dir = os.path.join(args.out, "figures")
    written = plot_results_mpl.plot_workbook(path, fig_dir)
    if any(s.name == plot_model_size_scaling.SHEET for s in sheets):
        written += plot_model_size_scaling.plot_params_scaling(path, fig_dir)
    print(f"wrote {len(written)} figures to {fig_dir}")
    # Every point that failed was still run past, so the sheets above hold
    # the rest; the run as a whole still fails.
    if failed:
        sys.exit(
            f"[error] {len(failed)} failed (traceback above or in the "
            f"point's log), missing from the sheets: {', '.join(failed)}"
        )


if __name__ == "__main__":
    main()
