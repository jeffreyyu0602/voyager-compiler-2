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
"matrix", "tile_sizes", "grid", "loop_orders", "loop_blockings",
"loop_partitionings"}``, ``{"kind": "grid", "tile_sizes", "grid"}``,
``{"kind": "attention"}`` or ``{"kind": "search"}``: the kernel's ops are
taken as recorded and its tiling is its own search's (a plan read from a
kernel table, which states no tiling).  A program is taken by its name,
or, when the file and the compile each hold one program, by that.

Every compile writes its own decisions beside ``kernels.json``
(``DECISIONS_FILE``), and the driver gathers a model's programs into one
file in its output folder, so any build can be replayed.
"""

from collections import defaultdict
import json
from typing import Dict, List, Optional, Tuple

from torch._ops import OpOverload, OpOverloadPacket

# The version of the decisions format this compiler reads and writes.
DECISIONS_VERSION = 1
# The decisions file a compile writes beside ``kernels.json``.
DECISIONS_FILE = "decisions.json"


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


def load_decisions(path) -> Dict[str, List[dict]]:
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
    return {program["name"]: program["kernels"] for program in data["programs"]}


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


def member_keys(graph) -> Dict[str, Tuple[Optional[str], str, int]]:
    """Each op of ``graph``, the graph fusion receives, by name: its
    ``(scope, target, index)`` as a decisions file names a member."""
    calls = (node for node in graph.nodes if node.op == "call_function")
    return {node.name: key for key, node in member_index(calls).items()}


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
