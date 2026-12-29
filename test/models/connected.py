"""Whether a model's compiled programs form one connected program.

Reads each compiled program's Voyager ``model.txt`` (one per program, in
its output folder) and checks, on the emitted boxes and their DRAM
addresses alone:

1. a weight or state box (a parameter, or an input a training step keeps,
   such as a weight, a gradient or an optimizer moment) that several
   programs hold sits at one address, with one size, shape and dtype, in
   all of them: one DRAM copy, where each program reads what another left.
   A constant the compiler made, such as a folded table, may be each
   program's own copy, unless a program writes it: a box a program writes
   is state;
2. no two programs each hold their own copy of one module's weights: two
   weight boxes (named ``<module>_weight...``, or ``<module>_stacked_...``
   for sibling linears stacked into one) of one module, each held by one
   program alone, are two copies.  Not so two biases divided by a scale,
   which is that of the layer's input in each program: the programs name a
   bias of one scale alike, and one of another scale by another number;
3. a cache that one program keeps in parts -- whole blocks of codes, their
   scales, and the tokens of the open block -- is not kept whole by another
   one: what that one writes, the first would not see;
4. no box of one program -- input, parameter or intermediate -- overlaps a
   parameter box of another, other than the box they share: no program
   overwrites what another keeps in DRAM.

``check`` returns the boxes by class (weights, the state ``state`` matches,
such as ``STATE``, and the other constants) with each program's address and
size, and the violations; ``report`` prints them as tables.
``test/models/voyager.py --check numerics`` runs it on every build of several
programs.
"""

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from google.protobuf import text_format

from voyager_compiler.codegen import voyager_ir_pb2
from voyager_compiler.codegen.node_info import dtype_byte_size

DRAM = voyager_ir_pb2.MEMORY_LEVEL_DRAM
# A boolean box's bytes per element: its name carries no width, and the
# memory planner packs a boolean one bit per element.
BOOL_BYTES = dtype_byte_size(torch.bool)
# A weight box's name: its module's path, then the parameter and any
# quantized form of it (``_weight_lut4_to_int6``, ``_weight_scale``).
WEIGHT = re.compile(r"(?P<module>.+?)(_stacked)?_(weight|bias)(_.*)?$")
# That of a bias divided by a scale, which ends in the form it is stored in
# (``_bias_scaled_padded``), with a number for each further scale.
SCALED_BIAS = re.compile(r".+?_bias_(scaled|int\d+)(?P<form>.*)$")
# That of a part of a cache that is quantized in blocks of tokens.
CACHE_PART = re.compile(r"(?P<cache>.+)_(full|scale|residual)")
# The names of the state the programs of a model hand each other: KV and
# cross-attention caches, recurrent states, latents, encoder outputs.
STATE = (
    r"(?!cache_position).*(cache|state|latents|actions|image_tokens|frames"
    r"|fpn|features|masks|conditioning|output|shift|wkv).*"
)


def box_bytes(box):
    """The bytes a ``TensorBox`` occupies: its elements at its dtype's
    width, or its banks when it is banked."""
    if box.HasField("bank_count") and box.bank_count > 1:
        return box.bank_count * box.bank_stride_bytes
    numel = math.prod(box.shape) if box.shape else 1
    width = BOOL_BYTES if box.dtype == "bool" else dtype_byte_size(box.dtype)
    return math.ceil(numel * width)


def _boxes(message):
    """Yield every ``TensorBox`` nested anywhere in ``message``."""
    for descriptor, value in message.ListFields():
        if descriptor.type != descriptor.TYPE_MESSAGE:
            continue
        if descriptor.message_type.GetOptions().map_entry:
            items = value.values()
        elif descriptor.label == descriptor.LABEL_REPEATED:
            items = value
        else:
            items = [value]
        for item in items:
            if isinstance(item, voyager_ir_pb2.TensorBox):
                yield item
            yield from _boxes(item)


# The ops that store into a box, and the argument naming it.
WRITES = {
    "voyager::async_load": "dst",
    "voyager::async_store": "dst",
    "aten::copy_": "input",
}


def _written(message):
    """Yield the name of every box an operation in ``message`` stores
    into: a destination it writes, or the target of a copy."""
    for descriptor, value in message.ListFields():
        if descriptor.type != descriptor.TYPE_MESSAGE:
            continue
        if descriptor.message_type.GetOptions().map_entry:
            items = value.values()
        elif descriptor.label == descriptor.LABEL_REPEATED:
            items = value
        else:
            items = [value]
        for item in items:
            if isinstance(item, voyager_ir_pb2.Output) and item.HasField(
                "destination"
            ):
                yield item.destination.box.node
            if (
                isinstance(item, voyager_ir_pb2.PrimOp)
                and item.target in WRITES
            ):
                argument = item.kwargs.get(WRITES[item.target])
                if argument is not None and argument.HasField("tensor_box"):
                    yield argument.tensor_box.box.node
            yield from _written(item)


@dataclass
class Program:
    """One compiled program's DRAM boxes by name: its inputs, its
    parameters and every other box its operations name, and the names of
    the boxes it writes."""

    name: str
    inputs: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    intermediates: dict = field(default_factory=dict)
    written: set = field(default_factory=set)

    @classmethod
    def read(cls, name, path):
        model = voyager_ir_pb2.Model()
        text_format.Parse(Path(path).read_text(), model)
        program = cls(name)
        program.inputs = {box.node: box for box in model.inputs}
        program.parameters = {box.node: box for box in model.parameters}
        program.written = set(_written(model))
        for op in model.ops:
            for box in _boxes(op):
                if (
                    box.HasField("memory")
                    and box.memory.level == DRAM
                    and box.node not in program.inputs
                    and box.node not in program.parameters
                ):
                    program.intermediates.setdefault(box.node, box)
        return program

    def held(self, written):
        """The boxes the program keeps in DRAM between runs: its parameters,
        and the inputs that are weights or state (a training step's
        parameters, gradients and optimizer state), not per-call inputs.
        An input is state when a program of the set writes it, this one or
        another; one no program writes is the program's own each call,
        whatever its name (an audio chunk's ``input_features``).

        Args:
            written: The names of the boxes any program of the set writes.
        """
        kept = dict(self.parameters)
        for name, box in self.inputs.items():
            if classify(name, None, written) != "constant":
                kept[name] = box
        return kept

    def spans(self):
        """Yield ``(role, name, start, end)`` of every DRAM box with
        bytes."""
        for role, table in (
            ("input", self.inputs),
            ("parameter", self.parameters),
            ("intermediate", self.intermediates),
        ):
            for name, box in table.items():
                if box.memory.level != DRAM:
                    continue
                start = box.memory.address
                end = start + box_bytes(box)
                if end > start:
                    yield role, name, start, end


def read_programs(output_dirs):
    """``{program: Program}`` read from each program's ``model.txt``.

    Args:
        output_dirs: Each program's output folder, by name.
    """
    return {
        name: Program.read(name, Path(folder) / "model.txt")
        for name, folder in output_dirs.items()
    }


def classify(name, state, written=()):
    """``"state"`` (``state`` matches it, or a program writes it),
    ``"weight"`` or ``"constant"``."""
    if name in written or (state is not None and state.fullmatch(name)):
        return "state"
    if WEIGHT.fullmatch(name):
        return "weight"
    return "constant"


def copied_caches(held_alone):
    """The caches that one program keeps in parts and another one whole.

    Args:
        held_alone: ``{name: program}`` of each box one program holds alone.

    Returns:
        A line for each.
    """
    lines = set()
    for name, owner in held_alone.items():
        part = CACHE_PART.fullmatch(name)
        other = part and held_alone.get(part["cache"])
        if other not in (None, owner):
            lines.add(
                f"{owner} keeps {part['cache']} in parts, but {other} writes "
                "it whole"
            )
    return sorted(lines)


def copied_weights(held_alone):
    """The modules of whose weights several programs each hold a copy.

    Args:
        held_alone: ``{name: program}`` of each box one program holds alone.

    Returns:
        A line for each.
    """
    owners = defaultdict(set)
    forms = defaultdict(lambda: defaultdict(set))
    for name, program in held_alone.items():
        weight = WEIGHT.fullmatch(name)
        bias = SCALED_BIAS.fullmatch(name)
        if bias:
            form = re.sub(r"_\d+(?=_|$)", "", bias["form"])
            forms[weight["module"]][program].add(form)
        elif weight:
            owners[weight["module"]].add(program)
    for module, by_program in forms.items():
        # Alike but for their numbers, they are of other scales.
        first, *others = by_program.values()
        if any(other != first for other in others):
            owners[f"{module}_bias"].update(by_program)
    return [
        f"{module}'s weights are copied into {sorted(programs)}"
        for module, programs in sorted(owners.items())
        if len(programs) > 1
    ]


@dataclass
class Result:
    """What ``check`` found.

    Attributes:
        boxes: ``{class: [(name, {program: (address, bytes)})]}`` of every
            parameter box, by class.
        violations: Each violated rule, as one line.
    """

    boxes: dict
    violations: list

    @property
    def connected(self):
        return not self.violations


def check(programs, state=None):
    """Check that ``programs`` form one connected program (the module's
    rules).

    Args:
        programs: ``read_programs``' result.
        state: A regex of the state boxes' names, for the report's
            classes; None for none.

    Returns:
        The ``Result``.
    """
    state = re.compile(state) if isinstance(state, str) else state
    written = set().union(*(p.written for p in programs.values()))
    holders = defaultdict(dict)
    for program in programs.values():
        for name, box in program.held(written).items():
            holders[name][program.name] = box
    violations = []
    boxes = {"weight": [], "state": [], "constant": []}
    held_alone = {}
    for name in sorted(holders):
        held = holders[name]
        cells = {p: (b.memory.address, box_bytes(b)) for p, b in held.items()}
        kind = classify(name, state, written)
        boxes[kind].append((name, cells))
        keys = {
            (b.memory.address, box_bytes(b), tuple(b.shape), b.dtype)
            for b in held.values()
        }
        if kind != "constant" and len(keys) > 1:
            violations.append(
                f"{kind} {name} differs between programs: {cells}"
            )
        if len(held) == 1:
            held_alone[name] = next(iter(held))
    violations += copied_weights(held_alone) + copied_caches(held_alone)
    persistent = sorted(
        (start, end, program.name, name)
        for program in programs.values()
        for role, name, start, end in program.spans()
        if name in program.held(written)
    )
    for program in programs.values():
        for role, name, start, end in program.spans():
            for p_start, p_end, owner, p_name in persistent:
                if p_start >= end:
                    break
                if p_end <= start or owner == program.name:
                    continue
                if name == p_name and (start, end) == (p_start, p_end):
                    continue
                violations.append(
                    f"{program.name} {role} {name} [{start:#x}, {end:#x}) "
                    f"overlaps {owner}'s {p_name} [{p_start:#x}, {p_end:#x})"
                )
    return Result(boxes, violations)


def report(programs, result, limit=50):
    """Print ``result``'s boxes as one table per class and its
    violations, at most ``limit`` of them."""
    names = list(programs)
    for kind, rows in result.boxes.items():
        if not rows:
            continue
        totals = defaultdict(int)
        print(f"\n{kind} ({len(rows)})")
        print("| name | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(names))
        for name, cells in rows:
            columns = []
            for program in names:
                if program in cells:
                    address, size = cells[program]
                    totals[program] += size
                    columns.append(f"{address:#x} +{size}")
                else:
                    columns.append("-")
            print(f"| {name} | " + " | ".join(columns) + " |")
        print("| bytes | " + " | ".join(str(totals[p]) for p in names) + " |")
    verdict = "connected" if result.connected else "NOT connected"
    print(f"\n{verdict}: {len(result.violations)} violations")
    for line in result.violations[:limit]:
        print("  " + line)
