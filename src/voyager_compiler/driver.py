"""The front end every model compiles through.

A model family (``scripts/models/``) says how to load its model, which
stages it compiles, how to quantize them and what to calibrate on; this
module runs the rest, the same way for every family and target: the
accelerator config from the command line, calibration, conversion, the
reference run, ``transform()``, ``compile()`` and the ``--debug`` rerun of
the compiled programs.  It imports no model library.

A model compiles one program or a set of programs that run one after another
on one accelerator, such as a prefill and the decode steps after it, or a
training step's gradient and update programs: the stages of one ``Program``,
compiled as one connected program (``Program.compile``).  The program
``--stage`` names, or the only one, writes into ``--model_output_dir``; each
other program of a set into ``<out>/<program>/``.
"""

import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from types import SimpleNamespace
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
from torch.fx import GraphModule
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._pytree import tree_flatten, tree_map

from voyager_compiler.cli_args import TRAINIUM_TARGETS, model_dtype
from voyager_compiler.codegen import (
    replace_conv2d_with_im2col,
    write_out_attentions,
)
from voyager_compiler.codegen.bufferize import (
    OutputGrading,
    output_grading,
    rounded_once_kernels,
)
from voyager_compiler.codegen.fusion.replay import (
    DECISIONS_FILE,
    load_decisions,
    program_decisions,
    write_decisions,
)
from voyager_compiler.conversion_check import PreparedGemms, is_quantized
from voyager_compiler.hardware_config import AcceleratorConfig
from voyager_compiler.program import GRADIENT, UPDATE, Program, Stage
from voyager_compiler.quantization import TRAINING
from voyager_compiler.shape_prop import (
    FUNCTIONAL_WRITES,
    ShapeProp,
    buffers_written_by,
    fake_like,
    fetch_attr,
    read_buffers,
)
from voyager_compiler.timing import timed

# The optimizer a training step's update program is compiled with, at its
# default learning rate.
OPTIMIZER = torch.optim.AdamW

# The most CPU threads that run a compiled program: most of its ops compute one
# tile.  On a busy machine many threads wait for the slowest at each of them.
COMPILED_RUN_THREADS = 4

_MATMUL = torch.ops.aten.matmul.default
_ATTENTION = torch.ops.aten.scaled_dot_product_attention.default


def accelerator_config(args):
    """The config ``--target`` names: Voyager's, built from the compile
    flags, or a Trainium core, its activations between GEMMs row-major
    under ``--row_major_activations``, recording only its inputs'
    references under ``--no_reference``."""
    if args.target in TRAINIUM_TARGETS:
        return replace(
            TRAINIUM_TARGETS[args.target],
            kmajor_activations=not args.row_major_activations,
            record_references=not args.no_reference,
        )
    return AcceleratorConfig.from_args(args)


def transform_options(args):
    """The ``Program.transform`` keyword arguments the command line sets."""
    return {
        "keep_fp32": not args.remove_fp32_casts,
    }


def compile_options(args):
    """The ``Program.compile`` keyword arguments the command line sets, all
    but the output directory."""
    return {
        "output_file": args.model,
        "draw_graph": args.draw_graph,
        "dump_tensors": args.dump_tensors,
        "latency_weight": args.latency_weight,
        "bool_mask": args.bool_mask,
        "benchmark_fusion": args.benchmark_fusion,
        "exact_fusion": args.exact_fusion,
        # ``--debug`` grades each kernel on its reference's inputs.
        "check_kernels": args.debug,
    }


def replay_decisions(args):
    """The kernels ``--replay_decisions`` records, by program name
    (``replay.load_decisions``); ``None`` without the option."""
    if args.replay_decisions is None:
        return None
    return load_decisions(args.replay_decisions)


@contextmanager
def at_most_threads(count: int):
    """Run the enclosed code on at most ``count`` CPU threads, then restore
    the old count."""
    threads = torch.get_num_threads()
    torch.set_num_threads(min(count, threads))
    try:
        yield
    finally:
        torch.set_num_threads(threads)


class Family:
    """What a model family supplies to the front end.

    A family module (``scripts/models/<kind>/<name>.py``) defines ``FAMILY``, a
    subclass constructed with the parsed command line and the accelerator
    config.  ``compile_model`` asks it for the ``Program`` of the stages it
    compiles (``program``), built for ``config`` and the model's dtype
    (``--model_dtype``), and the calibration rounds (``calibration``),
    then converts, transforms and compiles the stages; a training step
    (``--stage training``) compiles the training step the program builds
    from its training graphs instead.

    Args:
        args: The parsed command line, the family's own options included.
        config: The accelerator config ``--target`` names.
    """

    # The inference stages, in the order they run.  ``--stage`` names one,
    # compiling it with every stage that runs before it, as one connected
    # program; with no ``--stage`` every stage compiles.
    stages: Tuple[str, ...] = ()
    # Whether ``--stage training`` compiles a training step of the model.
    trains = False

    def __init__(self, args, config):
        self.args = args
        self.config = config

    @staticmethod
    def add_args(parser):
        """Add the family's own command-line options to ``parser``."""

    @classmethod
    def check_args(cls, args, parser):
        """Reject options the family cannot take (``parser.error``)."""
        allowed = cls.stages + ((TRAINING,) if cls.trains else ())
        if args.stage is not None and args.stage not in allowed:
            parser.error(f"{args.model}'s --stage is one of {allowed}")

    @classmethod
    def selected(cls, stage: Optional[str]) -> Tuple[str, ...]:
        """The stages ``--stage stage`` compiles, in run order: the stage
        and every one before it; every stage for None; ``("training",)``
        for a training step."""
        if stage == TRAINING:
            return (TRAINING,)
        if stage is None:
            return cls.stages
        return cls.stages[: cls.stages.index(stage) + 1]

    def program(self, quantizer, names: Sequence[str]) -> Program:
        """The ``Program`` of the stages ``names``, or of the training
        graphs for ``("training",)``, prepared with ``quantizer`` and its
        observers on."""
        raise NotImplementedError

    def training_program(self, quantizer, stage: Stage) -> Program:
        """The ``Program`` of one training step of ``stage``'s module, whose
        forward gives the loss of the stage's inputs."""
        return Program(
            stage.module,
            quantizer,
            {},
            training=stage,
            config=self.config,
            model_dtype=model_dtype(self.args),
            backward_override=self.args.backward_override,
        )

    def calibration(self, names: Sequence[str]) -> list:
        """The calibration rounds of the program of ``names``, as
        ``Program.calibrate`` takes them."""
        raise NotImplementedError

    def after_compile(self, compiled: "Compiled") -> None:
        """Run what follows the compile: dumping a dataset, evaluating."""


@dataclass
class Results:
    """What a run of a program gives and leaves.

    Attributes:
        outputs: Its outputs.
        states: What each buffer that the converted program writes holds
            then, in the model's own order, by target; None for one that the
            program stores in another format (``Program.held_state``).
    """

    outputs: object
    states: Dict[str, Optional[torch.Tensor]] = field(default_factory=dict)


@dataclass
class Compiled:
    """What ``compile_model`` compiled.

    Attributes:
        program: The ``Program`` whose stages were compiled.
        graphs: Each compiled program's graph, by name, in compile order.
        output_dirs: Each program's output directory, by name.
        emitted: Backend results retained for schedule reporting, by name.
        reference: Under ``--debug``, each converted program's results,
            before ``transform``, by name; else None.
        output_gradings: Under ``--debug``, how each program's outputs are
            graded against the reference (``OutputGrading``), read off the
            converted program, by name; else None.
        transformed: Under ``--debug``, each program's results after
            ``transform``, before ``compile``, by name; else None.
        lowered: Under ``--debug``, each compiled program's results, by
            name; else None.
        conversion: Under ``--debug``, the ``Grade`` of each converted GEMM
            of a quantized program against the prepared one, by program
            (``PreparedGemms.compare``); else None.
        lost_writes: Under ``--debug``, the state buffers each program
            writes as converted but no longer writes as transformed, by
            program name (``lost_writes``); else None.
        kernels: Under ``--debug``, each program's kernel check, by name
            (``KernelValues``: every kernel result's ``Grade`` and, for
            information, the grouped graph's outputs'); else None.
        transformed_grades: Under ``--debug``, each transformed program
            output's ``Grade`` against the reference, printed for
            information (``(program, output index, Grade, detail)``); else
            None.
    """

    program: Program
    graphs: Dict[str, GraphModule]
    output_dirs: Dict[str, str]
    reference: Optional[Dict[str, "Results"]] = None
    output_gradings: Optional[Dict[str, OutputGrading]] = None
    transformed: Optional[Dict[str, "Results"]] = None
    lowered: Optional[Dict[str, "Results"]] = None
    conversion: Optional[Dict[str, list]] = None
    kernels: Optional[Dict[str, object]] = None
    lost_writes: Optional[Dict[str, list]] = None
    transformed_grades: Optional[list] = None
    emitted: Dict[str, object] = field(default_factory=dict)


def output_dirs(out_dir: str, names: Sequence[str], stage: Optional[str]):
    """Where each program of ``names`` is written: ``out_dir`` for the one
    ``stage`` names or for the only one, ``<out_dir>/<name>`` for the
    others."""
    if len(names) == 1:
        return {names[0]: out_dir}
    return {
        name: out_dir if name == stage else os.path.join(out_dir, name)
        for name in names
    }


@contextmanager
def preserved(tensors: Iterable[torch.Tensor]):
    """Run the enclosed code, then put back the contents ``tensors``
    held."""
    saved = [(tensor, tensor.clone()) for tensor in tensors]
    try:
        yield
    finally:
        for tensor, contents in saved:
            tensor.copy_(contents)


def compile_stages(program: Program, names, dirs, args, written):
    """Compile the stages ``names`` of ``program`` in order, each into its
    directory of ``dirs`` (``Program.compile``), each replaying its kernels
    of ``--replay_decisions`` (``program_decisions``).  The decisions each
    stage's compile writes are gathered into one file in
    ``--model_output_dir``, which ``--replay_decisions`` takes.

    Args:
        program: The program, transformed.
        names: The stages.
        dirs: The directory of each stage.
        args: The parsed command line.
        written: Under ``--debug`` that of ``run_programs``, else None.

    Returns:
        ``(emitted, transformed)``: the backend results for reporting when
        requested, and each stage's ``Results`` as transformed
        (``_transformed_results``), or None if no kernel check ran.
    """
    decisions = replay_decisions(args)
    emitted, transformed = {}, {}
    for name in names:
        replay = {}
        if decisions is not None:
            kernels = program_decisions(decisions, name, names)
            if kernels is None:
                print(f"[replay] program {name}: no recorded kernels")
            else:
                replay[name] = kernels
        report = None
        if getattr(args, "report", False):
            out = dirs[name]
            if args.report_output_dir != ".":
                out = os.path.join(
                    args.report_output_dir,
                    os.path.relpath(out, args.model_output_dir),
                )
            report = SimpleNamespace(
                path=os.path.join(out, args.report_basename),
                measurements=args.measurements,
                recording=args.rtl_recording,
                perfetto=True,
                # Beside ``kernels.json``, whose prices it is checked against.
                kernel_rows=(
                    os.path.join(dirs[name], "kernel_rows.json"),
                    name,
                ),
            )
        with timed(f"compile {name}"):
            result = program.compile(
                {name: dirs[name]},
                replay=replay,
                report=report,
                **compile_options(args),
            )
            if getattr(args, "report", False):
                emitted.update(result)
            del result
        if "kernel_values" in program.graphs[name].meta:
            transformed[name] = _transformed_results(
                program, name, written[name]
            )
    programs = []
    for name in names:
        with open(os.path.join(dirs[name], DECISIONS_FILE)) as f:
            programs += json.load(f)["programs"]
    write_decisions(
        os.path.join(args.model_output_dir, DECISIONS_FILE),
        [(recorded["name"], recorded["kernels"]) for recorded in programs],
    )
    return emitted, transformed or None


def _transformed_results(program: Program, name: str, written) -> Results:
    """The ``Results`` of stage ``name`` as transformed, from the run of that
    graph that its kernel check has made.  Its buffers and inputs are left as
    that run left them, for the stage behind it.

    Args:
        program: The program, whose stage is compiled.
        name: The stage.
        written: The states that it writes (``written_state``).
    """
    values = program.graphs[name].meta["kernel_values"]
    values.leave_writes()
    outputs = values.outputs
    if name in (GRADIENT, UPDATE):
        inputs = [value.clone() for value in program.stages[name].args]
        outputs = _floats([*inputs, *outputs])
    return Results(outputs, _states_left(program, written))


def _state_ahead(program: Program, first) -> Dict[str, torch.Tensor]:
    """What the states that the earlier stages have filled held before.

    Args:
        program: The program, whose earlier stages have run.
        first: A copy of each state by name, made before they ran.
    """
    return {
        target: before
        for target, before in first.items()
        if not torch.equal(before, program.state()[target])
    }


@contextmanager
def _from_the_start(program: Program, ahead):
    """Run the enclosed code from the state that a chip has when the first
    stage starts, and put the contents back: over a cache that an earlier run
    has filled already, nobody would see that a stage does not write it.

    Args:
        program: The program, in any form.  A cache that it keeps in parts
            has their names behind its own.  One that no stage writes any more
            is reset too: what it holds is of the compile's example.
        ahead: ``_state_ahead``.
    """
    state = program.state()
    for graph in program.graphs.values():
        for target in read_buffers(graph.graph).intersection(ahead):
            state.setdefault(target, fetch_attr(graph, target))
    with preserved(state.values()):
        for target, held in state.items():
            for name, before in ahead.items():
                own = name.replace(".", "_")
                if not f"{target.replace('.', '_')}_".startswith(f"{own}_"):
                    continue
                if not before.any():
                    held.zero_()
                elif target == name and held.shape == before.shape:
                    held.copy_(before)
        yield


def run_programs(
    program: Program, order: Sequence[str], written, gradings=None
) -> Dict[str, Results]:
    """Each stage's ``Results``, by name, run on its example inputs in
    ``order`` (``Program.run``): a copy of each tensor, since a compiled stage
    may return the state buffer it stored its result into, which the caller
    puts back.

    Args:
        program: The program.
        order: The stages.
        written: The states that each stage writes (``written_state`` of the
            converted program).
        gradings: The reference run gives them: they note the state each
            stage starts from (``OutputGrading.note_starts``).
    """
    results = {}
    for name in order:
        stage = program.stages[name]
        if gradings is not None:
            gradings[name].note_starts(program.graphs[name])
        output = program.run(name, *stage.args, **(stage.kwargs or {}))
        output = tree_map(
            lambda v: v.clone() if isinstance(v, torch.Tensor) else v, output
        )
        results[name] = Results(output, _states_left(program, written[name]))
    return results


def _states_left(program: Program, written) -> Dict[str, object]:
    """``Results.states`` of a stage that has just run."""
    held = written
    if program.transformed:
        held = {t: program.held_state(t, own) for t, own in written.items()}
    return {t: None if v is None else v.clone() for t, v in held.items()}


def _kernel_checks(program: Program, names: Sequence[str]):
    """Each compiled stage's kernel check (``meta["kernel_values"]``), by
    name; None when the compile recorded none."""
    checks = {
        name: program.graphs[name].meta["kernel_values"]
        for name in names
        if "kernel_values" in program.graphs[name].meta
    }
    return checks or None


def _has_empty_operand(node) -> bool:
    """Whether ``node``, an ATen op of a shape-propagated graph, has a tensor
    operand whose size at the propagated inputs is known to be zero; an
    operand of a data-dependent size may hold elements."""
    if not isinstance(node.target, torch._ops.OpOverload):
        return False
    return any(
        isinstance(getattr(operand, "value", None), torch.Tensor)
        and statically_known_true(operand.value.numel() == 0)
        for operand in node.all_input_nodes
    )


def _writes_nothing(node) -> bool:
    """Whether ``node``, a write of a state, writes no element of it: an op
    with an empty operand (``_has_empty_operand``: an ``index_copy_`` of no
    positions, a ``copy_`` into an empty slice), or a ``copy_`` storing a
    buffer's own contents back into it through functional writes
    (``FUNCTIONAL_WRITES``) that each have one, as a prompt's tail of no
    positions is written into a residual."""
    if _has_empty_operand(node):
        return True
    if node.target is not torch.ops.aten.copy_.default:
        return False
    destination, source = node.args[:2]
    while source.target in FUNCTIONAL_WRITES and _has_empty_operand(source):
        source = source.args[0]
    return source.op == "get_attr" and source.target == destination.target


def written_state(program: Program) -> Dict[str, Dict[str, torch.Tensor]]:
    """Which tensors does each stage write in place, by stage name:
    ``{its buffer's target: the tensor}``.  Each stage's shapes are
    propagated on its example inputs first (``Program.example_inputs``), so
    a write sized by a dynamic dimension takes the size those inputs give
    it; a write of no elements there (``_writes_nothing``) writes no
    tensor."""
    written = {}
    for name in program.stages:
        graph = program.graphs[name]
        flat, _ = tree_flatten(program.example_inputs(name))
        ShapeProp(graph).propagate(*map(fake_like, flat))
        written[name] = {
            target: fetch_attr(graph, target)
            for node in graph.graph.nodes
            for target in buffers_written_by(node)
            if not _writes_nothing(node)
        }
    return written


def lost_writes(before, program: Program) -> Dict[str, list]:
    """Which state buffers does each stage write as converted (``before``,
    its ``written_state``) but no longer write as transformed, by stage
    name, empty lists dropped?  A KV cache the program stores in another
    format (``meta["cache_formats"]``) is written through its stored
    buffers and is not lost; a state tensor the stages hold relaid
    (``Program.relaid_state``) is written through that copy."""
    restored = {
        cache
        for name in program.stages
        for cache in (program.graphs[name].meta.get("cache_formats") or {})
    }
    relaid = {
        id(held): id(source) for source, held in program.relaid_state().items()
    }
    after = {
        name: {
            relaid.get(id(tensor), id(tensor)) for tensor in written.values()
        }
        for name, written in written_state(program).items()
    }
    lost = {}
    for name, written in before.items():
        missing = sorted(
            target
            for target, tensor in written.items()
            if id(tensor) not in after[name] and target not in restored
        )
        if missing:
            lost[name] = missing
    return lost


def rewrite_for_quantizer(
    model: GraphModule, quantizer, config, im2col: bool
) -> None:
    """Write ops of ``model`` as those that ``quantizer`` has a scheme for, or
    that the array takes.

    Args:
        model: The graph, rewritten in place, before it is annotated.
        quantizer: The quantizer.  With a scheme for matmuls but none for a
            fused attention, as any but a block-scaled one, each attention that
            the array takes becomes matmuls (``write_out_attentions``).
        config: The ``AcceleratorConfig``.
        im2col: Whether each conv with fewer input channels than the array has
            rows becomes a GEMM (``replace_conv2d_with_im2col``).
    """
    if im2col:
        replace_conv2d_with_im2col(model, config.pe_array_size)
    if quantizer.quantizes(_MATMUL) and not quantizer.quantizes(_ATTENTION):
        write_out_attentions(model, config.backend().takes_attention)


def _exported(family: Family, quantizer, names) -> Program:
    """The family's ``Program`` of the stages ``names``, the biases of its
    random weights filled (``_fill_biases``)."""
    with timed("export"):
        program = family.program(quantizer, names)
    if family.args.random_weights:
        _fill_biases(program.model)
    return program


@torch.no_grad()
def _fill_biases(model: torch.nn.Module) -> None:
    """Gives each GEMM of ``model`` whose bias starts at 0, as most models'
    do, a random one as large as what its weight makes of inputs around 1: a
    wrong scale of a bias of zeros changes nothing. The draws are of a generator
    of their own, so all other random values stay."""
    generator = torch.Generator().manual_seed(0)
    for module in model.modules():
        weight, bias = (getattr(module, n, None) for n in ("weight", "bias"))
        if not all(isinstance(t, torch.Tensor) for t in (weight, bias)):
            continue
        is_gemm = weight.ndim > 1 and bias.shape == weight.shape[:1]
        if is_gemm and not bias.any():
            size = weight.float().flatten(1).norm(dim=1)
            bias.copy_(torch.randn(bias.shape, generator=generator) * size)


def compile_model(family: Family, quantizer) -> Compiled:
    """Quantize, calibrate and convert the family's program, then
    transform and compile its stages as one connected program, or compile
    its training step.

    ``quantizer`` rewrites each stage graph that it prepares first
    (``rewrite_for_quantizer``).  Under ``--debug`` each GEMM of a quantized
    program is compared with its prepared one (``PreparedGemms``), and the
    converted stages run in run order, the reference, then as transformed, by
    the kernel check of each, and as compiled, each run from the state that the
    model gives and under ``rounded_once_kernels``.  The transform and the
    compile themselves run the stock kernels.
    """
    args, config = family.args, family.config
    quantizer.set_pre_annotation_rewrite(
        partial(
            rewrite_for_quantizer,
            quantizer=quantizer,
            config=config,
            im2col=args.conv2d_im2col,
        )
    )
    names = family.selected(args.stage)
    if names == (TRAINING,):
        return compile_training_step(family, quantizer)
    program = _exported(family, quantizer, names)
    # The stages start from the state the model gives, a sampler's latents or
    # an empty cache, not from what the calibration leaves.
    with timed("calibrate"), preserved(program.state().values()):
        program.calibrate(family.calibration(names))
    program.eval()
    gemms = None
    if args.debug and any(is_quantized(program.graphs[n]) for n in names):
        gemms = PreparedGemms(program)
    # The last stage compiles over the state the stages before it leave,
    # as it runs: a decode over the prompt's cache.
    first = {name: held.clone() for name, held in program.state().items()}
    with timed("run earlier stages"):
        for name in names[:-1]:
            if gemms is not None:
                gemms.run(name)
                continue
            stage = program.stages[name]
            program.run(name, *stage.args, **(stage.kwargs or {}))
    ahead = _state_ahead(program, first)
    if gemms is not None:
        last = program.state(names[-1]).values()
        with timed("debug: prepared run"), preserved(last):
            gemms.run(names[-1])
    with timed("convert"):
        program.convert()
    conversion = None
    if gemms is not None:
        with timed("debug: conversion check"):
            conversion = gemms.compare()
    reference = gradings = written = None
    if args.debug:
        written = written_state(program)
        gradings = {
            name: output_grading(program.graphs[name], written[name])
            for name in names
        }
        with (
            timed("debug: reference run"),
            _from_the_start(program, ahead),
            rounded_once_kernels(),
        ):
            reference = run_programs(program, names, written, gradings)
    with timed("transform"):
        program.transform(**transform_options(args))
    # Taken after the transform, which may add state (a split cache's
    # residual).
    start = preserved(program.state().values())
    if args.debug:
        lost = lost_writes(written, program)
        # The kernel check runs each transformed stage, one after the other.
        start = _from_the_start(program, ahead)
    dirs = output_dirs(args.model_output_dir, names, args.stage)
    with start:
        emitted, transformed = compile_stages(
            program, names, dirs, args, written
        )
    for name in names:
        program.graphs[name].graph.print_tabular()
    compiled = Compiled(
        program, {name: program.graphs[name] for name in names}, dirs
    )
    compiled.emitted = emitted
    compiled.kernels = _kernel_checks(program, names)
    family.after_compile(compiled)
    if args.debug:
        compiled.conversion = conversion
        compiled.reference = reference
        compiled.output_gradings = gradings
        compiled.transformed = transformed
        compiled.lost_writes = lost
        with (
            timed("debug: compiled run"),
            _from_the_start(program, ahead),
            at_most_threads(COMPILED_RUN_THREADS),
            rounded_once_kernels(),
        ):
            compiled.lowered = run_programs(program, names, written)
    return compiled


def _run_training(program: Program, written, gradings=None):
    """The ``Results`` of each stage of a training step, run in order on
    copies of the inputs, the copies of one input one tensor: as its outputs
    the floating-point inputs after the run, then what it returns.  The buffers
    a stage writes are put back.  ``written`` and ``gradings`` are those of
    ``run_programs``."""
    # By input, what the stages so far have left in it.
    left = {}
    results = {}
    for name in (GRADIENT, UPDATE):
        inputs = program.stages[name].args
        copies = {id(a): left.get(id(a), a).clone() for a in inputs}
        args = [copies[id(a)] for a in inputs]
        if gradings is not None:
            gradings[name].note_starts(program.graphs[name])
        state = preserved(program.state(name).values())
        with state, torch.no_grad(), rounded_once_kernels():
            result = program.run(name, *args)
            result = [t.clone() for t in result or ()]
            states = _states_left(program, written[name])
        left.update(copies)
        results[name] = Results(_floats([*args, *result]), states)
    return results


def _floats(values) -> list:
    """The floating-point tensors among what a stage of a training step takes
    and gives: the masks and token ids are only read."""
    tensors = (v for v in values if isinstance(v, torch.Tensor))
    return [tensor for tensor in tensors if tensor.is_floating_point()]


def compile_training_step(family: Family, quantizer) -> Compiled:
    """Compile one ``OPTIMIZER`` step of training the family's model.

    The step is two stages of the program, run in that order: the gradient
    stage -- forward, loss and backward -- and the update stage, which the
    program builds from its training graphs after calibration
    (``--calibration_steps`` training forwards and backwards, which start
    delayed scaling) over one set of inputs (``Program.convert``).  They
    are compiled into ``gradient/`` and ``update/``, so a parameter,
    gradient or optimizer state both read sits at one DRAM address.  With
    quantization specs the step trains through the fake-quants -- the
    backward too with ``--error``, else as ``--backward_override`` says.
    Under ``--debug`` the reference is the converted stages run in order,
    and they run again as transformed, by the kernel check of each, and as
    compiled.  A dropout draws its mask per tile once compiled, so with dropout
    the compiled program's results differ from the reference.
    """
    args = family.args
    program = _exported(family, quantizer, (TRAINING,))
    with timed("calibrate"):
        program.calibrate(family.calibration((TRAINING,)))
    with timed("convert"):
        program.convert(optimizer=OPTIMIZER)
    names = (GRADIENT, UPDATE)
    reference = gradings = written = None
    if args.debug:
        written = written_state(program)
        # A training run's lists are each stage's floating inputs, then its
        # floating outputs, not the graph's outputs: each is graded as its
        # tensor dtype, at the stage's limit.
        gradings = {}
        for name in names:
            own = output_grading(program.graphs[name], written[name])
            gradings[name] = OutputGrading(
                [], {}, own.limit, written=own.written
            )
        with timed("debug: reference run"):
            reference = _run_training(program, written, gradings)
    with timed("transform"):
        program.transform(**transform_options(args))
    dirs = output_dirs(args.model_output_dir, names, args.stage)
    # A compile that runs the stages (a tensor dump, a recorded step)
    # updates the model's own parameters and state: put them back.
    tensors = {id(t): t for name in names for t in program.stages[name].args}
    with preserved([*tensors.values(), *program.state().values()]):
        emitted, transformed = compile_stages(
            program, names, dirs, args, written
        )
    for name in names:
        program.graphs[name].graph.print_tabular()
    graphs = {name: program.graphs[name] for name in names}
    compiled = Compiled(program, graphs, dirs, reference, gradings, transformed)
    compiled.emitted = emitted
    compiled.kernels = _kernel_checks(program, names)
    family.after_compile(compiled)
    if args.debug:
        with (
            timed("debug: compiled run"),
            at_most_threads(COMPILED_RUN_THREADS),
        ):
            compiled.lowered = _run_training(program, written)
    return compiled
