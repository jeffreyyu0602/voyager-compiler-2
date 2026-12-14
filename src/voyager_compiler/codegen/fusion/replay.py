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

A member is found by its module scope (the innermost path of
``meta["nn_module_stack"]``, ``None`` for an op no module made), its op
(``<namespace>::<name>``, the overload dropped) and its place among the
ops of that scope and op in program order.  A tiling is ``{"kind":
"matrix", "loop_orders", "loop_blockings", "loop_partitionings"}`` and an
optional ``"split_batch"`` (a ``MappingPoint``), ``{"kind": "grid",
"tile_sizes", "grid"}`` (a ``GridTiling``) or ``{"kind": "attention",
"tile_sizes", "grid"}``.  A program is taken by its name, or, when the
file and the compile each hold one program, by that.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from typing import Dict, List, Optional, Tuple

from torch._ops import OpOverload, OpOverloadPacket

from voyager_compiler.codegen.tiling import GridTiling, MappingPoint

# The version of the decisions format this compiler reads.
DECISIONS_VERSION = 1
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
        members: ``(scope, target, index)`` of each op it holds.
        tiling: The recorded tiling, as the file states it.
    """

    anchor: str
    members: List[Tuple[Optional[str], str, int]]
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
                    (m["scope"], m["target"], m["index"])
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
    ``None`` with the reason when it has none to give.

    Returns:
        ``(tiling, reason)``: one of them ``None``.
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
    return None, f"its {kind} tiling is not replayed"
