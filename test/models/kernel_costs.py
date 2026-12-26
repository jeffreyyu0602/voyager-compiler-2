"""The cost model against the estimator, kernel by kernel.

Fusion and tiling choose by the cost model's price of a kernel, and the
estimator counts the program that was emitted for it. Both must give the same
cycles and the same DRAM bytes, or the compiler chooses by a wrong price.

Attentions (``ATTENTIONS``) are not compared until the planner works on the new
IR: their price does not follow the loops that are built.
"""

import json
from pathlib import Path

# The report's row of each kernel, written beside ``kernels.json``.
KERNEL_ROWS = "kernel_rows.json"

ATTENTIONS = (
    "aten.scaled_dot_product_attention.default",
    "quantized_ops.sdpa_mx.default",
)


def cost_mismatches(output_dir):
    """The kernels of one compiled program whose price is not what the
    estimator counts.

    A kernel in a ``cond`` branch is not compared: it runs only when its branch
    is taken, and the estimator then counts it for the ``cond``. Neither are the
    ops the CPU runs and their copies, which the cost model prices in no kernel.

    Args:
        output_dir: The program's output folder, holding ``kernels.json`` and
            ``KERNEL_ROWS``.

    Returns:
        One line per kernel, naming it and its cycles and DRAM bytes on either
        side.
    """
    output_dir = Path(output_dir)
    kernels = json.loads((output_dir / "kernels.json").read_text())["kernels"]
    report = json.loads((output_dir / KERNEL_ROWS).read_text())
    # ``kernels.json`` holds milliseconds and megabytes of whole numbers.
    cycles_per_ms = report["frequency"] * 1e6
    rows = {row["kernel"]: row for row in report["rows"]}
    lines = []
    for kernel in kernels:
        if kernel["in_branch"]:
            continue
        name = kernel["name"]
        row = rows.get(name)
        if row is not None and row["anchor"] in ATTENTIONS:
            continue
        priced = (
            round(kernel["pred_ms"] * cycles_per_ms),
            round(kernel["dram_mb"] * 1e6),
        )
        counted = row and (
            row["end"] - row["start"],
            row["read_bytes"] + row["write_bytes"],
        )
        if priced != counted:
            cycles, dram_bytes = counted or ("no", "no")
            lines.append(
                f"{name}: priced at {priced[0]} cycles and {priced[1]} DRAM "
                f"bytes, the estimator counts {cycles} and {dram_bytes}"
            )
    return lines
