"""What is different in the compiled programs of two CI runs?

    python test/models/compare_runs.py OLD NEW [--program NAME]

``OLD`` and ``NEW`` are folders that ``voyager.py`` or ``trainium.py`` wrote.
Of a run only ``results.json`` and each program's ``kernels.json`` are read, so
no more has to be kept of an old one.

A program is the same if its text is (``model.txt``, Trainium's ``kernels.py``):
a refactoring leaves all of them the same.  Of the others it prints, the worst
first, what the cost model counts for their kernels, and the cycles that the CPU
takes beside them (Voyager).  ``--program`` prints the largest changes of one
program, kernel by kernel.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

# The keys of an entry's checksums: Voyager's and Trainium's.
TEXTS = ("model.txt", "kernels.py")
MEASURES = ("latency (ms)", "DRAM (MB)", "CPU (Mcycles)")
MOST_KERNELS = 20


@dataclass
class Program:
    """A compiled program.

    Attributes:
        text: The checksum of its text.
        kernels: Its kernels, as ``kernels.json`` has them.
        cost: By ``MEASURES``, that of the kernels and then of the CPU, which is
            missing if the run does not tell it.
    """

    text: str
    kernels: list
    cost: list


def read_programs(run):
    """The programs of a run, by name."""
    programs = {}
    for label, entry in json.loads((run / "results.json").read_text()).items():
        texts = next((entry[key] for key in TEXTS if key in entry), {})
        for folder, text in texts.items():
            path = run / label / folder / "kernels.json"
            kernels = json.loads(path.read_text())["kernels"]
            cost = cost_of(kernels)
            if "cpu_cycles" in entry:
                cost.append(entry["cpu_cycles"].get(folder, 0) / 1e6)
            programs[str(Path(label, folder))] = Program(text, kernels, cost)
    return programs


def cost_of(kernels):
    """The predicted latency and DRAM traffic of some kernels."""
    return [
        sum(kernel[key] or 0 for kernel in kernels)
        for key in ("pred_ms", "dram_mb")
    ]


def change(old, new):
    """The change from ``old`` to ``new`` in per cent, 0 for one that only the
    order of a sum makes."""
    if abs(new - old) < 1e-9 * max(old, new):
        return 0.0
    return 100 * (new / old - 1) if old else float("inf")


def row(name, old, new, counts):
    """A line of a table: each measure before and after, and how many
    kernels."""
    cells = [
        f"{a:12,.3f}{b:12,.3f}{change(a, b):+8.2f} %" for a, b in zip(old, new)
    ]
    return f"{''.join(cells)}{counts[0]:6} -> {counts[1]:<4} {name}"


def header(measures):
    return "".join(f"{measure:>34}" for measure in measures) + "    kernels"


def side_by_side(old, new):
    """The kernels of two programs in groups ``(old ones, new ones)``: those
    that compute the same ops together."""
    groups = []
    for side, kernels in enumerate((old, new)):
        for kernel in kernels:
            ops, sides = set(kernel["ops"]), ([], [])
            sides[side].append(kernel)
            for group in [group for group in groups if group[0] & ops]:
                groups.remove(group)
                ops |= group[0]
                sides = [a + b for a, b in zip(group[1], sides)]
            groups.append((ops, sides))
    return [sides for _, sides in groups]


def show_kernels(old, new):
    """Prints the largest changes by kernel of one program."""
    whole = [max(pair) or 1 for pair in zip(cost_of(old), cost_of(new))]
    changed = []
    for sides in side_by_side(old, new):
        costs = [cost_of(kernels) for kernels in sides]
        size = sum(abs(b - a) / w for a, b, w in zip(*costs, whole))
        if size > 1e-9:
            changed.append((size, sides, costs))
    changed.sort(key=lambda one: -one[0])
    print(f"\n{len(changed)} groups of kernels cost something else")
    print(header(MEASURES[:2]))
    for _, sides, costs in changed[:MOST_KERNELS]:
        name = (sides[1] or sides[0])[0]["name"]
        print(row(name, *costs, [len(side) for side in sides]))
        for when, side in zip(("before", "after"), sides):
            for kernel in side:
                print(f"    {when}: {' '.join(kernel['ops'])}")


def show_programs(old, new):
    """Prints how many programs changed, all of them together, and each
    changed one: first the one of which a measure grew the most."""
    both = [name for name in new if name in old]
    changes = {
        name: [change(*pair) for pair in zip(old[name].cost, new[name].cost)]
        for name in both
        if old[name].text != new[name].text
    }
    latency, dram = ([one[i] for one in changes.values()] for i in (0, 1))
    print(
        f"{len(both)} programs: {len(both) - len(changes)} the same,"
        f" {len(changes)} changed: {sum(x < 0 for x in latency)} faster,"
        f" {sum(x > 0 for x in latency)} slower,"
        f" {sum(x > 0 for x in dram)} with more DRAM"
    )
    for which, run, other in (("old", old, new), ("new", new, old)):
        if alone := [name for name in run if name not in other]:
            print(f"{len(alone)} only in the {which} run: {', '.join(alone)}")

    def line(title, names):
        sides = [[run[name] for name in names] for run in (old, new)]
        costs = [
            [sum(values) for values in zip(*(one.cost for one in side))]
            for side in sides
        ]
        counts = [sum(len(one.kernels) for one in side) for side in sides]
        return row(title, *costs, counts)

    measures = min(len(run[name].cost) for run in (old, new) for name in both)
    if measures < len(MEASURES):
        print("The CPU's cycles are not compared: a run does not tell them.")
    print(header(MEASURES[:measures]))
    print(line("all", both))
    for name in sorted(changes, key=lambda name: -max(changes[name])):
        print(line(name, [name]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path, help="the folder of a CI run")
    parser.add_argument("new", type=Path, help="that of a later one")
    parser.add_argument("--program", help="show this one kernel by kernel")
    args = parser.parse_args()
    old, new = read_programs(args.old), read_programs(args.new)
    if args.program:
        show_kernels(old[args.program].kernels, new[args.program].kernels)
    else:
        show_programs(old, new)


if __name__ == "__main__":
    main()
