"""Compiles random small programs and reports the ones that fail.

    PYTHONPATH=test/models python test/codegen/fusion/random_programs.py OUT \\
        [--seed 0] [--seconds 60] [--workers 1] [--only SEED]

A program is a few model-level ops on small tensors, drawn from its seed: in
bf16 or quantized, priced or not, on three scratchpads. Some have a second
stage of one row that shares the weights and caches, some are training steps.
Each goes through the whole compilation. It fails if the compiler raises, if a
result differs from the graph's ahead of ``transform()`` or ``compile()``, if a
kernel gives other values than its ops, which the results can hide, or if a
kernel's price is not what the estimator counts.

``OUT/failures.jsonl`` gets a line for each kind of failure: a seed, the
message, how often it came, and the program without the ops that the failure
does not need. ``--only`` runs one seed and prints its program. The exit status
is 1 if a program fails.
"""

import argparse
import collections
import contextlib
import dataclasses
import faulthandler
import json
import math
import multiprocessing
import os
import queue
import random
import re
import signal
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from fusion_common import (
    CONFIG,
    KERNEL_ROWS,
    _cloned,
    _restore,
    as_tuple,
    assert_costs_agree,
    assert_graded_outputs,
    compile_and_read,
    compile_lowered_and_read,
    held_values,
)
from pattern_templates import (
    SCHEMES,
    accelerator,
    install_deferred_constants,
    kernel_check,
    lower_for,
    quantizer_for,
    run_training_step,
)

from voyager_compiler import Program, Stage
from voyager_compiler.codegen.bufferize.kernel_check import findings

DIMS = (1, 2, 3, 4, 6, 8, 16, 32)
# The last one is a reduction that has to be cut.
LAST_DIMS = (16, 40, 64, 64, 96, 128, 128, 256, 1024)
# One of a GEMM can meet the values it was made of again.
FEATURES = [1, 32, 64, 128]
MOST_ELEMENTS = 1 << 17
MOST_SECONDS = 90
# The compiler hears no alarm while it runs: a worker is ended after so long.
STUCK_SECONDS = 2 * MOST_SECONDS
# The rows a cache has beyond those that the first stage writes.
SPARE_ROWS = 16
# A longer sum of products of INT8 codes does not fit the accumulator.
LONGEST_INT8_SUM = 512
# The features of a head; one row of each has to fit into the scratchpad.
HEAD_FEATURES = range(32, 1025)

# The tests' small build, also with so little room that most kernels take
# several steps, and keys of ``SCHEMES``.
SMALL_BUILDS = {
    "small": CONFIG,
    "tight": dataclasses.replace(CONFIG, scratchpad_size=1 << 15),
}
BUILDS = ["BF", "BF", "BF", "MI8", "I8", "small", "small", "tight", "tight"]
TRAINING_SCHEMES = ["BF", "F8", "MF4"]

POINTWISE = {
    # Of no large number: rounding would tell whether it overflows.
    "exp": lambda x: torch.exp(torch.sigmoid(x)),
    "sigmoid": torch.sigmoid,
    "relu": torch.relu,
    "half": lambda x: x * 0.5,
}
BINARY = {"+": torch.add, "*": torch.mul, "-": torch.sub}
FOLDS = {"sum": torch.sum, "mean": torch.mean, "amax": torch.amax}

# What the compiler refuses by design.
REFUSED = re.compile(
    "a prompt attends its own keys and values"
    "|a prompt is written at the constant positions"
    "|such a cache is not split"
    "|a split cache cannot hand"
    # A training step without a weight has no joint graph.
    "|'joint'"
)
PRICE_GAP = re.compile(
    r"priced at (\d+) cycles and (\d+) DRAM bytes, "
    r"the estimator counts (\d+) and (\d+)"
)


class UnfitStage(Exception):
    """The second stage needs a weight or cache in another shape."""


# The steps of a program


@dataclasses.dataclass
class Step:
    """One step at work: it reads ``values[nth]`` and draws from ``rng``.

    Attributes:
        rng: The step's own random numbers, so that leaving out another step
            does not change what this one does.
        nth: Which value it reads.
        place: Its place among the program's steps, which names its weight or
            cache.
        values: All values so far, by number.
        read: The numbers of the values that some step reads.
        tensors: Gives new inputs, weights and caches (``StageTensors``).
        program: The ``RandomProgram``.
    """

    rng: random.Random
    nth: int
    place: int
    values: list
    read: set
    tensors: object
    program: object

    @property
    def x(self):
        return self.values[self.nth]

    @property
    def shape(self):
        return tuple(self.x.shape)

    def partner(self, fits):
        """The number of a value whose shape ``fits``, which is read too."""
        fitting = [
            n for n, value in enumerate(self.values) if fits(tuple(value.shape))
        ]
        other = self.rng.choice(fitting)
        self.read.add(other)
        return other

    def sums_too_long(self):
        """Whether a sum along the last dim overflows under INT8."""
        is_int8 = self.program.build == "I8"
        return is_int8 and self.shape[-1] > LONGEST_INT8_SUM


def pointwise(step):
    name = step.rng.choice(list(POINTWISE))
    return POINTWISE[name](step.x), f"{name}(v{step.nth})"


def cpu_op(step):
    return torch.atan(step.x), f"atan(v{step.nth})"


def can_broadcast(small, large):
    pairs = zip(reversed(small), reversed(large))
    return len(small) <= len(large) and all(a in (1, b) for a, b in pairs)


def binary(step):
    other = step.partner(lambda shape: can_broadcast(shape, step.shape))
    symbol = step.rng.choice("+*-")
    made = BINARY[symbol](step.x, step.values[other])
    return made, f"v{step.nth} {symbol} v{other}"


def binary_with_input(step):
    shape = tuple(1 if step.rng.random() < 0.3 else d for d in step.shape)
    symbol = step.rng.choice("+*")
    made = BINARY[symbol](step.x, step.tensors.input(shape))
    return made, f"v{step.nth} {symbol} input{shape}"


def view(step):
    left, shape = math.prod(step.shape), []
    for _ in range(step.rng.randint(1, 3)):
        divisors = [d for d in (*DIMS, 12, 24) if left % d == 0]
        shape.append(step.rng.choice(divisors))
        left //= shape[-1]
    shape = (*shape, left)
    return step.x.reshape(shape), f"v{step.nth}.reshape{shape}"


def permute(step):
    rank = len(step.shape)
    if rank < 2:
        return None
    order = step.rng.sample(range(rank), rank)
    return step.x.permute(order), f"v{step.nth}.permute({order})"


def slice_(step):
    dim = step.rng.randrange(len(step.shape))
    stride = step.rng.choice([1, 1, 1, 2])
    start = step.rng.randrange(step.shape[dim])
    end = step.rng.randint(start + 1, step.shape[dim])
    window = (*[slice(None)] * dim, slice(start, end, stride))
    ahead = ":, " * dim
    return step.x[window], f"v{step.nth}[{ahead}{start}:{end}:{stride}]"


def joined_rows(step):
    """Some rows of all, whatever dims they lie in."""
    if len(step.shape) < 3:
        return None
    rows = math.prod(step.shape[:-1])
    start = step.rng.choice([0, 0, 0, step.rng.randrange(rows)])
    # Most of them, so that what is left out gives no smaller tile.
    end = step.rng.randint(max(start + 1, rows // 2), rows)
    made = step.x.reshape(rows, step.shape[-1])[start:end]
    return made, f"v{step.nth}.reshape(-1, {step.shape[-1]})[{start}:{end}]"


def part_of_a_batch(step):
    """What needs all of one part at once: a loop goes over all parts, and
    the part is there on some of its steps."""
    rank = len(step.shape)
    if rank < 2 or step.shape[0] == 1:
        return None
    start = step.rng.randrange(step.shape[0])
    made, text = step.x[start : start + 1], f"v{step.nth}[{start}:{start + 1}]"
    dim = step.rng.randrange(rank)
    half = step.x.shape[dim] // 2
    if step.rng.random() < 0.5 and half:
        # The other way round. Along the parts these are two of them.
        whole = step.x if dim == 0 else made
        first, second = whole.split([half, whole.shape[dim] - half], dim)
        # Not the negative, as rounding would tell what the sum of both is.
        made = torch.cat([second * 3, first], dim)
        name = f"v{step.nth}" if dim == 0 else text
        text = f"(3 x the second half of {name} along {dim}, the first half)"
    axis = step.rng.randrange(1, rank)
    return made.sum(axis, keepdim=True), f"sum({text}, {axis}, keepdim=True)"


def pad(step):
    dim = step.rng.randrange(len(step.shape))
    sides = step.rng.choice([0, 0, 3, 16]), step.rng.choice([1, 8, 24])
    pads = (0, 0) * (len(step.shape) - 1 - dim) + sides
    return F.pad(step.x, pads), f"pad(v{step.nth}, {pads})"


def repeat(step):
    dim = step.rng.randrange(len(step.shape))
    times = step.rng.choice([2, 3, 4])
    made = step.x.repeat_interleave(times, dim)
    return made, f"v{step.nth}.repeat_interleave({times}, {dim})"


def cat(step):
    other = step.partner(lambda shape: shape == step.shape)
    dim = step.rng.randrange(len(step.shape))
    made = torch.cat([step.x, step.values[other]], dim)
    return made, f"cat([v{step.nth}, v{other}], {dim})"


def stack(step):
    other = step.partner(lambda shape: shape == step.shape)
    made = torch.stack([step.x, step.values[other]], -1).flatten(-2)
    return made, f"stack([v{step.nth}, v{other}], -1).flatten(-2)"


def fold(step):
    rank = len(step.shape)
    name, dim = step.rng.choice(list(FOLDS)), step.rng.randrange(rank)
    keepdim = step.rng.random() < 0.7 or rank == 1
    made = FOLDS[name](step.x, dim, keepdim=keepdim)
    return made, f"{name}(v{step.nth}, {dim}, keepdim={keepdim})"


def norm(step):
    if step.rng.choice(["softmax", "rms_norm"]) == "softmax":
        # Of no large numbers: rounding would tell which one wins.
        made = torch.softmax(torch.sigmoid(step.x), -1)
        return made, f"softmax(sigmoid(v{step.nth}), -1)"
    made = F.rms_norm(step.x, step.shape[-1:])
    return made, f"rms_norm(v{step.nth}, -1)"


def linear(step):
    if len(step.shape) < 2 or step.sums_too_long():
        return None
    shape = step.shape[-1], step.rng.choice(FEATURES)
    made = step.x @ step.tensors.weight(step.place, shape)
    return made, f"v{step.nth} @ weight{shape}"


def scores(step):
    if len(step.shape) < 2 or step.sums_too_long():
        return None
    *batch, _, features = step.shape

    def fits(shape):
        return (
            len(shape) == len(step.shape)
            and [*shape[:-2]] == batch
            and shape[-1] == features
        )

    other = step.partner(fits)
    made = step.x @ step.values[other].transpose(-1, -2)
    return made, f"v{step.nth} @ v{other}.transpose(-1, -2)"


def conv(step):
    """The three dims are the channels, rows and columns."""
    # The import takes no backward of a conv without a bias.
    if len(step.shape) != 3 or step.program.trains:
        return None
    if step.program.build == "I8":
        return None
    size, stride = step.rng.choice([(1, 1), (1, 2), (3, 1), (3, 2)])
    is_depthwise = step.rng.random() < 0.3
    channels = step.shape[0]
    features = channels if is_depthwise else step.rng.choice([16, 32, 64])
    groups = channels if is_depthwise else 1
    shape = features, channels // groups, size, size
    weight = step.tensors.weight(step.place, shape)
    options = stride, size // 2, 1, groups
    made = F.conv2d(step.x[None], weight, None, *options)[0]
    told = ", ".join(map(str, options))
    return made, f"conv2d(v{step.nth}, weight{shape}, None, {told})"


def pool(step):
    if len(step.shape) != 3 or min(step.shape[1:]) < 2:
        return None
    function = step.rng.choice([F.max_pool2d, F.avg_pool2d])
    made = function(step.x[None], 2)[0]
    return made, f"{function.__name__}(v{step.nth}, 2)"


def attention(step):
    """The three dims are the heads, tokens and features."""
    # A training step takes no fused attention, and the smallest scratchpad has
    # no room for one.
    is_tight = step.program.build == "tight"
    if len(step.shape) != 3 or step.program.trains or is_tight:
        return None
    heads, _, features = step.shape
    if features not in HEAD_FEATURES:
        return None

    def fits(shape):
        return len(shape) == 3 and (shape[0], shape[2]) == (heads, features)

    keys = step.partner(fits)
    # Of no large scores: rounding would tell which key wins.
    query, key = torch.sigmoid(step.x), torch.sigmoid(step.values[keys])
    # Quantization annotates a tensor for one use, so the value is another one
    # than the key.
    value = step.tensors.input(tuple(key.shape))
    operands = query[None], key[None], value[None]
    made = F.scaled_dot_product_attention(*operands)[0]
    text = (
        f"scaled_dot_product_attention(sigmoid(v{step.nth}), "
        f"sigmoid(v{keys}), input{tuple(key.shape)})"
    )
    return made, text


def cache_write(step):
    if len(step.shape) < 2 or step.program.trains:
        return None
    cache, positions = step.tensors.cache(step.place, step.shape)
    made = cache.index_copy_(-2, positions, step.x)
    text = f"cache{tuple(cache.shape)}.index_copy_(-2, positions, v{step.nth})"
    return made, text


# Each kind of step with its share.
SHARES = {
    pointwise: 3,
    binary: 3,
    binary_with_input: 2,
    view: 1,
    permute: 1,
    slice_: 1,
    joined_rows: 2,
    part_of_a_batch: 2,
    pad: 1,
    repeat: 1,
    cat: 1,
    stack: 1,
    fold: 1,
    norm: 1,
    linear: 2,
    scores: 1,
    cache_write: 1,
    cpu_op: 1,
    conv: 1,
    pool: 1,
    attention: 1,
}
KINDS = [kind for kind, share in SHARES.items() for _ in range(share)]


# A program


class RandomProgram:
    """What a seed gives.

    Attributes:
        seed: The seed.
        build: A key of ``SMALL_BUILDS`` or of ``SCHEMES``.
        is_priced: Whether fusion goes by prices.
        shape: The shape of the first input.
        has_decode: Whether a second stage runs the same steps on one row.
        trains: Whether it is a training step.
        steps: Each ``(kind, which value it reads, the seed of its draws)``.
    """

    def __init__(self, seed):
        rng = random.Random(seed)
        self.seed = seed
        self.build = rng.choice(BUILDS)
        self.is_priced = rng.random() < 0.7
        ahead = [rng.choice(DIMS) for _ in range(rng.randint(1, 2))]
        self.shape = (*ahead, rng.choice(LAST_DIMS))
        self.has_decode = rng.random() < 0.35 and self.shape[-2] > 1
        self.trains = not self.has_decode and rng.random() < 0.2
        if self.trains:
            self.build = rng.choice(TRAINING_SCHEMES)
        self.steps = [
            (rng.choice(KINDS), rng.randrange(1 << 16), rng.randrange(1 << 30))
            for _ in range(rng.randint(2, 8))
        ]

    def stage_shapes(self):
        """The shape of the first input in each stage."""
        *batch, _, features = self.shape
        one_row = (*batch, 1, features)
        return [self.shape, one_row] if self.has_decode else [self.shape]

    def run(self, steps, shape, tensors):
        """Runs ``steps`` on a first input of ``shape``.

        Args:
            steps: The program's steps, or some of them.
            shape: The first input's shape.
            tensors: Gives the inputs, weights and caches.

        Returns:
            The results, which are the values that no step reads, and the
            program's text, a line per op.
        """
        values, read, lines = [tensors.input(shape)], set(), []
        for place, (kind, which, seed) in enumerate(steps):
            nth = which % len(values)
            rng = random.Random(seed)
            step = Step(rng, nth, place, values, read, tensors, self)
            made = kind(step)
            if made is None or not 0 < made[0].numel() <= MOST_ELEMENTS:
                continue
            read.add(nth)
            lines.append(f"v{len(values)} = {made[1]}")
            values.append(made[0])
        unread = [n for n in range(1, len(values)) if n not in read]
        results = unread or [len(values) - 1]
        lines.append("return " + ", ".join(f"v{n}" for n in results))
        return tuple(values[n] for n in results), lines

    def text(self, steps):
        """The program with ``steps``, as lines."""
        lines = [f"{self.build}, {'priced' if self.is_priced else 'unpriced'}"]
        for shape in self.stage_shapes():
            _, body = self.run(steps, shape, ZeroTensors())
            lines += [f"v0 = input{shape}", *body]
        if self.trains:
            lines.append("trained on the mean square of each result")
        return lines


class ZeroTensors:
    """Gives zeros, for a program's text."""

    def input(self, shape):
        return torch.zeros(shape)

    def weight(self, place, shape):
        return torch.zeros(shape)

    def cache(self, place, shape):
        *batch, rows, features = shape
        cache = torch.zeros(*batch, rows + SPARE_ROWS, features)
        return cache, torch.arange(rows)


class Shared(torch.nn.Module):
    """The weights and caches of all stages, and the program's numbers."""

    def __init__(self, seed):
        super().__init__()
        self.random = torch.Generator().manual_seed(seed)

    def numbers(self, shape, scale=1.0):
        values = torch.rand(shape, generator=self.random) - 0.3
        return (values * scale).to(torch.bfloat16)


class StageTensors:
    """The tensors of one stage: those of the first run are kept, and a later
    run gets its inputs from the caller.

    Args:
        shared: The ``Shared`` weights and caches.
        is_first: Whether it is the first stage, which sets their shapes.
    """

    def __init__(self, shared, is_first):
        self.shared, self.is_first = shared, is_first
        self.inputs, self.given = [], None

    def _next_input(self, make):
        if self.given is not None:
            return next(self.given)
        self.inputs.append(make())
        return self.inputs[-1]

    def input(self, shape):
        return self._next_input(lambda: self.shared.numbers(shape))

    def weight(self, place, shape):
        name = f"weight{place}"
        if not hasattr(self.shared, name):
            values = self.shared.numbers(shape, 0.25)
            weight = torch.nn.Parameter(values, requires_grad=False)
            self.shared.register_parameter(name, weight)
        weight = getattr(self.shared, name)
        if weight.shape != shape:
            raise UnfitStage(name)
        return weight

    def cache(self, place, shape):
        """The cache of step ``place`` and the positions that a value of
        ``shape`` is written at: a later stage writes behind the first."""
        *batch, rows, features = shape
        name = f"cache{place}"
        if not hasattr(self.shared, name):
            whole = (*batch, rows + SPARE_ROWS, features)
            self.shared.register_buffer(name, self.shared.numbers(whole))
        cache = getattr(self.shared, name)
        *own_batch, own_rows, own_features = cache.shape
        is_alike = (own_batch, own_features) == (batch, features)
        if not is_alike or not (self.is_first or rows <= SPARE_ROWS):
            raise UnfitStage(name)
        start = 0 if self.is_first else own_rows - SPARE_ROWS
        positions = self._next_input(lambda: torch.arange(start, start + rows))
        return cache, positions


class StageModule(torch.nn.Module):
    """One stage of a program as a module.

    Args:
        program: The ``RandomProgram``.
        steps: The steps it runs.
        shared: The ``Shared`` weights and caches.
        nth: Which stage it is.
    """

    def __init__(self, program, steps, shared, nth):
        super().__init__()
        self.program, self.steps, self.shared = program, steps, shared
        self.shape = program.stage_shapes()[nth]
        self.tensors = StageTensors(shared, is_first=nth == 0)
        with torch.no_grad():
            program.run(steps, self.shape, self.tensors)
        self.inputs = tuple(self.tensors.inputs)

    def forward(self, *inputs):
        self.tensors.given = iter(inputs)
        results, _ = self.program.run(self.steps, self.shape, self.tensors)
        return results


class MeanSquareLoss(torch.nn.Module):
    """The mean square of each result of a stage, whose weights it trains."""

    def __init__(self, stage):
        super().__init__()
        self.stage = stage
        for weight in stage.parameters():
            weight.requires_grad_(True)

    def forward(self, *inputs):
        return sum(torch.mean(r * r) for r in self.stage(*inputs))


# The checks


def transform_and_compare(program, **options):
    """``program.transform``, and each stage's results against those of the
    graph ahead of it: the transformed one is what a compiled program is
    compared with, which hides a fault in a transform.

    Args:
        program: The converted ``Program``.
        **options: ``Program.transform``'s.
    """

    def run_all():
        snapshot = [(b, b.clone()) for b in program.state().values()]
        results = {}
        for name, stage in program.stages.items():
            inputs = _cloned(stage.args)
            given = as_tuple(program.run(name, *inputs))
            # A training step writes the gradients into its inputs.
            written = [x for x in inputs if x.is_floating_point()]
            results[name] = [x.clone() for x in (*written, *given)]
        for buffer, values in snapshot:
            buffer.copy_(values)
        return results

    limits = {
        name: kernel_check.output_grading(graph).limit
        for name, graph in program.graphs.items()
    }
    expected = run_all()
    program.transform(**options)
    got = run_all()
    for name, results in expected.items():
        for nth, (want, value) in enumerate(zip(results, got[name])):
            found = kernel_check.grade(want, value, want.dtype, limits[name])
            assert found.passed, f"transform: {name} {nth}: {found.detail}"


def compile_and_compare(program, folders, **options):
    """``program.compile``, and each kernel's results against those of its
    ops: a wrong kernel can stand ahead of an op that hides it."""
    emitted = program.compile(folders, check_kernels=True, **options)
    for name in folders:
        found = findings(program.graphs[name].meta["kernel_values"])
        assert not found, f"{found[0].what}: {found[0].detail}"
    return emitted


def check_training_step(program, stage, folder):
    if next(stage.parameters(), None) is None:
        return
    with torch.enable_grad():
        run_training_step(
            MeanSquareLoss(stage),
            stage.inputs,
            program.build,
            folder,
            compile_options={"benchmark_fusion": program.is_priced},
        )


@contextlib.contextmanager
def each_step_compared():
    """Has each ``Program.transform`` and ``Program.compile`` go through
    ``transform_and_compare`` and ``compile_and_compare``, also in the helpers
    of the tests."""
    transform, compile_ = Program.transform, Program.compile

    def with_the_real_ones(function):
        def run(program, *args, **options):
            compared = Program.transform, Program.compile
            Program.transform, Program.compile = transform, compile_
            try:
                return function(program, *args, **options)
            finally:
                Program.transform, Program.compile = compared

        return run

    Program.transform = with_the_real_ones(transform_and_compare)
    Program.compile = with_the_real_ones(compile_and_compare)
    try:
        yield
    finally:
        Program.transform, Program.compile = transform, compile_


def check_one_stage(program, stage, folder):
    options = dict(output_dir=folder, benchmark_fusion=program.is_priced)
    if program.build in SMALL_BUILDS:
        config = SMALL_BUILDS[program.build]
        compile_and_read(stage, stage.inputs, config, **options)
        return
    scheme = SCHEMES[program.build]
    lowered = lower_for(scheme, stage, stage.inputs, accelerator(scheme))
    compile_lowered_and_read(lowered, stage.inputs, **options)


def check_stages(program, shared, stages, folder):
    """Compiles the stages in order, as the driver does, and compares a run
    through all of them with one through the uncompiled graphs."""
    config, quantizer = SMALL_BUILDS.get(program.build), None
    if config is None:
        scheme = SCHEMES[program.build]
        config = accelerator(scheme)
        quantizer = scheme.spec and quantizer_for(scheme)
    examples = {name: Stage(m, m.inputs) for name, m in stages.items()}
    compiled = Program(shared, quantizer, examples, config=config)
    initial = held_values(shared)
    batch = [(name, _cloned(m.inputs), {}) for name, m in stages.items()]
    compiled.calibrate([batch, batch])
    _restore(shared, initial)
    compiled.convert()
    compiled.transform(keep_fp32=False)

    graphs = compiled.graphs
    for graph in graphs.values():
        install_deferred_constants(graph)
    gradings = {n: kernel_check.output_grading(g) for n, g in graphs.items()}
    before = {name: held_values(graph) for name, graph in graphs.items()}

    def run_all():
        return {
            name: as_tuple(graphs[name](*_cloned(stage.inputs)))
            for name, stage in stages.items()
        }

    expected = run_all()
    for name, values in before.items():
        _restore(graphs[name], values)
    for name in stages:
        own = Path(folder) / name
        rows = (str(own / KERNEL_ROWS), name)
        compiled.compile(
            {name: str(own)},
            dump_tensors=False,
            benchmark_fusion=program.is_priced,
            report=argparse.Namespace(path=None, kernel_rows=rows),
        )
    got = run_all()
    for name in stages:
        assert_costs_agree(Path(folder) / name)
        assert_graded_outputs(gradings[name], expected[name], got[name])


def check(program, steps):
    """Compiles ``program`` with ``steps``; raises what goes wrong."""
    folders = tempfile.TemporaryDirectory()
    with folders as folder, torch.no_grad(), each_step_compared():
        shared = Shared(program.seed)
        prefill = StageModule(program, steps, shared, 0)
        if program.has_decode:
            try:
                decode = StageModule(program, steps, shared, 1)
            except UnfitStage:
                return
            stages = {"prefill": prefill, "decode": decode}
            check_stages(program, shared, stages, folder)
        elif program.trains:
            check_training_step(program, prefill, folder)
        else:
            check_one_stage(program, prefill, folder)


def failure(program, steps):
    """What goes wrong with ``program``, in a line; None if nothing does."""
    signal.alarm(MOST_SECONDS)
    faulthandler.dump_traceback_later(STUCK_SECONDS, exit=True)
    try:
        check(program, steps)
    except KeyboardInterrupt:
        raise
    except BaseException as error:  # A Rust panic is no ``Exception``.
        if REFUSED.search(str(error)):
            return None
        first_line = str(error).strip().split("\n")[0]
        return f"{type(error).__name__}: {first_line}"
    finally:
        signal.alarm(0)
        faulthandler.cancel_dump_traceback_later()
    return None


def kind_of(message):
    """A failure's message without the names and numbers of its program."""
    gap = PRICE_GAP.search(message)
    if gap is None:
        name = r"%?\b[a-z_]+(_[a-z0-9]+)*_fused\w*|\b[a-z]+(_\d+)+\b"
        number = r"\[[^\]]*\]|[+-]?\d[\d.,e-]*"
        return re.sub(number, "N", re.sub(name, "OP", message))
    cycles, dram, counted_cycles, counted_dram = map(int, gap.groups())
    if dram != counted_dram:
        return "price: other DRAM bytes than the count"
    side = "below" if cycles < counted_cycles else "above"
    is_large = abs(counted_cycles - cycles) > 0.2 * counted_cycles
    size = "over" if is_large else "less than"
    return f"price: cycles {side} the count by {size} 20 %"


def without_needless_steps(program, message):
    """The fewest steps found that still give this kind of failure, and what
    it says then."""
    steps, kind, is_shorter = program.steps, kind_of(message), True
    while is_shorter:
        is_shorter = False
        for nth in range(len(steps)):
            fewer = steps[:nth] + steps[nth + 1 :]
            found = failure(program, fewer) if fewer else None
            if found and kind_of(found) == kind:
                steps, message, is_shorter = fewer, found, True
                break
    return steps, message


# The search


def raise_timeout(signum, frame):
    raise TimeoutError(f"longer than {MOST_SECONDS} s")


def search(worker, first_seed, seed_step, end, found):
    """Runs programs until the time ``end``.  The queue ``found`` gets
    ``(worker, seed)`` ahead of each, ``(worker, its failure or None)`` behind
    it, and at last ``(worker, StopIteration)``."""
    # What the compiler prints of each program is of no use here.
    silent = os.open(os.devnull, os.O_WRONLY)
    os.dup2(silent, 1)
    os.dup2(silent, 2)
    signal.signal(signal.SIGALRM, raise_timeout)
    torch.set_num_threads(1)
    seed, seen = first_seed, set()
    while time.time() < end:
        found.put((worker, seed))
        program = RandomProgram(seed)
        message = failure(program, program.steps)
        record = None
        if message is not None:
            record = dict(kind=kind_of(message), seed=seed)
            if record["kind"] not in seen:
                seen.add(record["kind"])
                steps, message = without_needless_steps(program, message)
                text = program.text(steps)
                record.update(message=message, program=text)
        found.put((worker, record))
        seed += seed_step
    found.put((worker, StopIteration))


def stuck(seed):
    """The failure of a program that the compiler does not come back from."""
    program, message = RandomProgram(seed), f"longer than {STUCK_SECONDS} s"
    text = program.text(program.steps)
    return dict(kind="stuck", seed=seed, message=message, program=text)


def search_all(first_seed, workers, seconds):
    """Runs programs in some processes for ``seconds``.

    Returns:
        How many programs ran, and the failure of each that failed.
    """
    found, end = multiprocessing.Queue(), time.time() + seconds
    running, seeds, count, records = {}, {}, 0, []

    def start(worker, seed):
        job = (worker, seed, workers, end, found)
        running[worker] = multiprocessing.Process(target=search, args=job)
        running[worker].start()

    for worker in range(workers):
        start(worker, first_seed + worker)
    while running:
        try:
            worker, told = found.get(timeout=1)
        except queue.Empty:
            for worker, process in [*running.items()]:
                if not process.is_alive():
                    count += 1
                    records.append(stuck(seeds[worker]))
                    start(worker, seeds[worker] + workers)
            continue
        if told is StopIteration:
            running.pop(worker).join()
        elif isinstance(told, int):
            seeds[worker] = told
        else:
            count += 1
            records += [told] if told else []
    return count, records


def report(records, out):
    """Writes the shortest program of each kind of failure to ``out``; gives
    the number of kinds."""
    by_kind = collections.defaultdict(list)
    for record in records:
        by_kind[record["kind"]].append(record)
    with open(out / "failures.jsonl", "w") as file:
        for kind in sorted(by_kind, key=lambda k: -len(by_kind[k])):
            told = [r for r in by_kind[kind] if "program" in r]
            shortest = min(told, key=lambda record: len(record["program"]))
            shortest["times"] = len(by_kind[kind])
            file.write(json.dumps(shortest) + "\n")
            times, seed = shortest["times"], shortest["seed"]
            print(f"{times:5} x, seed {seed}: {shortest['message']}")
            print(
                *(f"        {line}" for line in shortest["program"]), sep="\n"
            )
    return len(by_kind)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=0, help="the first seed")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--only", type=int, help="run this seed alone")
    args = parser.parse_args()
    if args.only is not None:
        signal.signal(signal.SIGALRM, raise_timeout)
        program = RandomProgram(args.only)
        print(*program.text(program.steps), sep="\n  ")
        found = failure(program, program.steps)
        print(found or "passes")
        return int(bool(found))

    args.out.mkdir(parents=True, exist_ok=True)
    count, records = search_all(args.seed, args.workers, args.seconds)
    kinds = report(records, args.out)
    print(
        f"{count} programs from seed {args.seed}: {len(records)} fail, "
        f"{kinds} kinds"
    )
    return int(bool(records))


if __name__ == "__main__":
    sys.exit(main())
