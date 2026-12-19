"""Decisions another compile made, for op fusion to take instead of its
own: which ops share each kernel and how each kernel is tiled.

A decisions file (``--replay_decisions``) is JSON::

    {"version": 1,
     "programs": [{"name": "<program>",
                   "kernels": [{"anchor": "<kernel name>",
                                "members": [{"scope": "<module path>",
                                             "target": "<ns>::<op>",
                                             "index": <int>}, ...],
                                "tiling": {...}}, ...]}]}

A member's ``"name"`` is its node name in the recording compile: read
only when the member has no scope, target and index (a plan read from a
kernel table, which names ops alone), the op of that name then taken.
Otherwise a member is found by its module scope (the innermost path of
``meta["nn_module_stack"]``, ``None`` for an op no module made), its op
(``<namespace>::<name>``, the overload dropped) and its place among the
ops of that scope and op in program order.  A tiling is ``{"kind":
"matrix", "loop_orders", "loop_blockings", "loop_partitionings"}`` and an
optional ``"split_batch"`` (a ``MappingPoint``), ``{"kind": "grid",
"tile_sizes", "grid"}`` (a ``GridTiling``), ``{"kind": "attention",
"tile_sizes", "grid"}`` or ``{"kind": "search"}``: the kernel's ops are
taken as recorded and its tiling is its own search's (a plan read from a
kernel table, which states no tiling).  A program is taken by its name,
or, when the file and the compile each hold one program, by that.

Every compile writes its own decisions beside ``kernels.json``
(``DECISIONS_FILE``), and the driver gathers a model's programs into one
file in its output folder, so any build can be replayed.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from typing import Dict, List, Optional, Tuple

from torch._ops import OpOverload, OpOverloadPacket

from voyager_compiler.codegen.tiling import GridTiling, MappingPoint

# The version of the decisions format this compiler reads and writes.
DECISIONS_VERSION = 1
# The decisions file a compile writes beside ``kernels.json``.
DECISIONS_FILE = "decisions.json"
# Ops that move no element: a recorded member of these the graph no longer
# holds is a view the compile placed another way, not a missing op.
VIEW_OPS = frozenset(
    {
        "view",
        "_unsafe_view",
        "reshape",
        "transpose",
        "permute",
        "unsqueeze",
        "squeeze",
        "expand",
        "slice",
        "select",
        "clone",
        "contiguous",
        "t",
        "alias",
        "getitem",
    }
)


def node_scope(node) -> Optional[str]:
    """The innermost module path of ``node``'s ``nn_module_stack``, or
    ``None`` for an op no module made."""
    stack = node.meta.get("nn_module_stack")
    if not stack:
        return None
    path, _ = list(stack.values())[-1]
    return str(path)


def node_target(node) -> str:
    """``node``'s op as ``<namespace>::<name>``, the overload dropped."""
    target = node.target
    if isinstance(target, OpOverload):
        return f"{target.namespace}::{target._opname}"
    if isinstance(target, OpOverloadPacket):
        return target._qualified_op_name
    return getattr(target, "__name__", str(target))


def target_name(target: str) -> str:
    """The op name of a recorded ``target``, its namespace dropped."""
    return target.split("::")[-1]


@dataclass
class RecordedKernel:
    """One kernel of a decisions file.

    Attributes:
        anchor: The kernel's name in the compile that recorded it.
        members: ``(scope, target, index)`` of each op it holds, or the
            op's node name alone for a member recorded by name only.
        tiling: The recorded tiling, as the file states it.
    """

    anchor: str
    members: List[object]
    tiling: dict


@dataclass
class ReplayLog:
    """What a replay took: the kernels a program's file records, and each
    one that fell back to the compiler's own choice, with the reason.

    Attributes:
        anchors: The name of each kernel the file records for the program,
            in its order.
        fallbacks: ``(anchor, reason)`` per kernel not replayed.
    """

    anchors: List[str] = field(default_factory=list)
    fallbacks: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def replayed(self) -> int:
        """The recorded kernels taken as recorded."""
        return len(self.anchors) - len(self.fallbacks)

    def lines(self) -> List[str]:
        """The summary line, then one line per recorded kernel: replayed,
        or fell back and why."""
        reasons = dict(self.fallbacks)
        lines = [
            f"[replay] kernels={len(self.anchors)} replayed={self.replayed} "
            f"fallback={len(self.fallbacks)}"
        ]
        for anchor in self.anchors:
            if anchor in reasons:
                lines.append(f"[replay] {anchor}: fell back: {reasons[anchor]}")
            else:
                lines.append(f"[replay] {anchor}: replayed")
        return lines

    def as_json(self) -> dict:
        """The log as ``kernels.json`` holds it."""
        return {
            "kernels": len(self.anchors),
            "replayed": self.replayed,
            "fallback": [
                {"anchor": anchor, "reason": reason}
                for anchor, reason in self.fallbacks
            ],
        }


def load_decisions(path) -> Dict[str, List[RecordedKernel]]:
    """The kernels of each program of decisions file ``path``, by program
    name.

    Raises:
        ValueError: The file is of another version.
    """
    with open(path) as f:
        data = json.load(f)
    if data.get("version") != DECISIONS_VERSION:
        raise ValueError(
            f"{path}: decisions version {data.get('version')}, this "
            f"compiler reads {DECISIONS_VERSION}"
        )
    return {
        program["name"]: [
            RecordedKernel(
                kernel["anchor"],
                [
                    (
                        (m["scope"], m["target"], m["index"])
                        if "scope" in m
                        else m["name"]
                    )
                    for m in kernel["members"]
                ],
                kernel["tiling"],
            )
            for kernel in program["kernels"]
        ]
        for program in data["programs"]
    }


def program_decisions(decisions, name, names):
    """The recorded kernels for program ``name`` of a compile of programs
    ``names``: those of the program of that name, else, when the file and
    the compile each hold one program, that one's; ``None`` when the file
    records none for it."""
    if name in decisions:
        return decisions[name]
    if len(decisions) == 1 and len(names) == 1:
        return next(iter(decisions.values()))
    return None


def member_index(nodes) -> Dict[Tuple[Optional[str], str, int], object]:
    """Each of ``nodes`` by ``(scope, target, index)``: its module scope,
    its op and its place among the nodes of that scope and op, in the
    order given."""
    seen = defaultdict(int)
    found = {}
    for node in nodes:
        key = (node_scope(node), node_target(node))
        found[(*key, seen[key])] = node
        seen[key] += 1
    return found


def recorded_tiling(record: RecordedKernel):
    """The tiling ``record`` states, as the compiler's tiling type;
    ``None`` with the reason when it has none to give, and ``(None,
    None)`` for ``{"kind": "search"}``: the kernel is taken as recorded and
    tiled by its own search.

    Returns:
        ``(tiling, reason)``: at least one of them ``None``.
    """
    tiling = record.tiling
    kind = tiling.get("kind")
    if kind == "matrix":
        return (
            MappingPoint(
                [list(level) for level in tiling["loop_orders"]],
                [list(level) for level in tiling["loop_blockings"]],
                [list(level) for level in tiling["loop_partitionings"]],
                tiling.get("split_batch", False),
            ),
            None,
        )
    if kind == "grid":
        return (
            GridTiling(tuple(tiling["tile_sizes"]), tuple(tiling["grid"])),
            None,
        )
    if kind == "search":
        return None, None
    return None, f"its {kind} tiling is not replayed"


def member_keys(graph) -> Dict[str, Tuple[Optional[str], str, int]]:
    """Each op of ``graph``, the graph fusion receives, by name: its
    ``(scope, target, index)`` as a decisions file names a member."""
    calls = (node for node in graph.nodes if node.op == "call_function")
    return {node.name: key for key, node in member_index(calls).items()}


def recorded_kernels(grouped, keys) -> List[dict]:
    """The kernels of ``grouped``, a module fusion has grouped, as a
    decisions file records them: each kernel of its own graph (a replay
    takes no ``cond`` branch's) by its name, its members by their
    ``keys`` (``member_keys`` of the graph fusion received) and its
    tiling; each member also carries its node name, which a replay does
    not read, so a kernel table naming ops (``kernels.json``) can be
    turned into decisions.  An op fusion made (a copy, a stacked linear, an
    op moved out of a kernel) names no op of that graph and is left out,
    and so is a kernel of such ops alone."""
    kernels = []
    for node in grouped.graph.nodes:
        if "tile_result" not in node.meta:
            continue
        if node.op == "call_module":
            members = node.meta["submodule"].graph.nodes
        else:
            members = [node]
        recorded = [
            {
                "name": member.name,
                **dict(zip(("scope", "target", "index"), keys[member.name])),
            }
            for member in members
            if member.op == "call_function" and member.name in keys
        ]
        if recorded:
            kernels.append(
                {
                    "anchor": node.name,
                    "members": recorded,
                    "tiling": _tiling_record(node.meta["tile_result"].tiling),
                }
            )
    return kernels


def write_decisions(path, programs) -> None:
    """Write the decisions file of ``programs``, ``(name, kernels)`` pairs
    (``recorded_kernels``), to ``path``."""
    data = {
        "version": DECISIONS_VERSION,
        "programs": [
            {"name": name, "kernels": kernels} for name, kernels in programs
        ],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def _tiling_record(tiling) -> dict:
    """``tiling`` as a decisions file states it: a matrix ``MappingPoint``,
    a ``GridTiling`` or an attention tiling, which a replay does not
    take."""
    if isinstance(tiling, MappingPoint):
        return {
            "kind": "matrix",
            "loop_orders": tiling.loop_orders,
            "loop_blockings": tiling.loop_blockings,
            "loop_partitionings": tiling.loop_partitionings,
            "split_batch": tiling.split_batch,
        }
    if isinstance(tiling, GridTiling):
        return {
            "kind": "grid",
            "tile_sizes": list(tiling.tile_sizes),
            "grid": list(tiling.grid),
        }
    return {"kind": "attention"}
