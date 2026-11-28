"""The front end every model compiles through.

A model family (``scripts/models/``) says how to load its model, which
stages it compiles, how to quantize them and what to calibrate on; this
module runs the rest, the same way for every family and target: the
accelerator config from the command line, calibration, conversion, the
reference run, ``transform()``, ``compile()`` and the ``--debug`` rerun of
the compiled programs.  It imports no model library.

A model compiles one program or a set of programs that run one after another
on one accelerator, such as a prefill and the decode steps after it, or a
training step's gradient and update programs: one connected program
(``pipeline.compile_programs``).  The program ``--stage`` names, or the only
one, writes into ``--model_output_dir``; each other program of a set into
``<out>/<program>/``.
"""

import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
from torch.fx import GraphModule
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._pytree import tree_flatten, tree_map

from voyager_compiler.backend.trainium import TRN2, TRN3
from voyager_compiler.cli_args import TARGETS, model_dtype
from voyager_compiler.codegen import replace_conv2d_with_im2col
from voyager_compiler.codegen.bufferize import rounded_once_kernels
from voyager_compiler.codegen.fusion.replay import load_decisions
from voyager_compiler.hardware_config import (
    AcceleratorConfig,
    float_accumulator,
)
from voyager_compiler.pipeline import (
    compile_programs,
    install_constants,
    transform_programs,
)
from voyager_compiler.quantization import (
    TRAINING,
    Program,
    Stage,
    gradient_program,
    type_gemm_results,
    update_program,
)
from voyager_compiler.shape_prop import (
    FUNCTIONAL_WRITES,
    ShapeProp,
    buffers_written_by,
    fake_like,
    fetch_attr,
)

# The Trainium cores ``--target`` names; any other target is Voyager.
TRAINIUM_TARGETS = {"trn2": TRN2, "trn3": TRN3}
assert set(TARGETS) == {"voyager", *TRAINIUM_TARGETS}, TARGETS
# A training step's programs, in the order they run.
GRADIENT, UPDATE = "gradient", "update"
# The learning rate a training step's update program is compiled with.
LEARNING_RATE = 1e-3


def accelerator_config(args):
    """The config ``--target`` names: Voyager's, built from the compile
    flags, or a Trainium core, its activations between GEMMs row-major
    under ``--row_major_activations``."""
    if args.target in TRAINIUM_TARGETS:
        return replace(
            TRAINIUM_TARGETS[args.target],
            kmajor_activations=not args.row_major_activations,
        )
    return AcceleratorConfig.from_args(args)


def transform_options(args, config):
    """The ``transform()`` keyword arguments the command line sets."""
    return {
        "config": config,
        "tensor_layout": args.tensor_layout,
        "gemm_layout": args.gemm_layout,
        "gemv_layout": args.gemv_layout,
        "weight_layout": args.weight_layout,
        "keep_fp32": not args.remove_fp32_casts,
        "model_dtype": model_dtype(args),
    }


def compile_options(args, config):
    """The ``compile()`` keyword arguments the command line sets, all but
    the output directory."""
    return {
        "config": config,
        "output_file": args.model,
        "dump_tensors": args.dump_tensors,
        "runtime_tolerance": args.runtime_tolerance,
        "bool_mask": args.bool_mask,
        "benchmark_fusion": args.benchmark_fusion,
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
def single_cpu_thread():
    """Run the enclosed code on one CPU thread, then restore the old count."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


class Family:
    """What a model family supplies to the front end.

    A family module (``scripts/models/<name>.py``) defines ``FAMILY``, a
    subclass constructed with the parsed command line and the accelerator
    config.  ``compile_model`` asks it for the ``Program`` of the stages it
    compiles (``program``) and the calibration rounds (``calibration``),
    then converts, transforms and compiles the stages; a training step
    (``--stage training``) compiles the program's training graphs instead.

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

    def calibration(self, names: Sequence[str]) -> list:
        """The calibration rounds of the program of ``names``, as
        ``Program.calibrate`` takes them."""
        raise NotImplementedError

    def after_transform(self, stages: Dict[str, Stage]) -> Dict[str, Stage]:
        """The transformed programs to compile: ``stages`` as they are, or
        with a graph and its inputs replaced (an image model peels off its
        input preprocessor)."""
        return stages

    def after_compile(self, compiled: "Compiled") -> None:
        """Run what follows the compile: dumping a dataset, evaluating."""


@dataclass
class Compiled:
    """What ``compile_model`` compiled.

    Attributes:
        graphs: Each compiled program's graph, by name, in compile order.
        output_dirs: Each program's output directory, by name.
        reference: Under ``--debug``, each converted program's outputs,
            before ``transform``, by name; else None.
        transformed: Under ``--debug``, each program's outputs after
            ``transform``, before ``compile``, by name; else None.
        lowered: Under ``--debug``, each compiled program's outputs, by
            name; else None.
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

    graphs: Dict[str, GraphModule]
    output_dirs: Dict[str, str]
    reference: Optional[Dict[str, object]] = None
    transformed: Optional[Dict[str, object]] = None
    lowered: Optional[Dict[str, object]] = None
    kernels: Optional[Dict[str, object]] = None
    lost_writes: Optional[Dict[str, list]] = None
    transformed_grades: Optional[list] = None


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


def run_programs(stages: Dict[str, Stage], order: Sequence[str]):
    """Each program's output, by name, run on its inputs in ``order``: a
    copy of each tensor, since a compiled program may return the state
    buffer it stored its result into, which the caller puts back."""
    outputs = {}
    for name in order:
        stage = stages[name]
        output = stage.module(*stage.args, **(stage.kwargs or {}))
        outputs[name] = tree_map(
            lambda v: v.clone() if isinstance(v, torch.Tensor) else v, output
        )
    return outputs


def _kernel_checks(stages: Dict[str, Stage]):
    """Each compiled program's kernel check (``meta["kernel_values"]``),
    by name; None when the compile recorded none."""
    checks = {
        name: stage.module.meta["kernel_values"]
        for name, stage in stages.items()
        if "kernel_values" in stage.module.meta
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


def written_state(stages: Dict[str, Stage]) -> Dict[str, Dict[int, str]]:
    """Which tensors does each program write in place, by program name:
    ``{id(tensor): its buffer's target}``.  Each program's shapes are
    propagated on its own inputs first, so a write sized by a dynamic
    dimension takes the size those inputs give it; a write of no elements
    there (``_writes_nothing``) writes no tensor."""
    written = {}
    for name, stage in stages.items():
        flat, _ = tree_flatten((stage.args, stage.kwargs or {}))
        ShapeProp(stage.module).propagate(*map(fake_like, flat))
        written[name] = {
            id(fetch_attr(stage.module, target)): target
            for node in stage.module.graph.nodes
            for target in buffers_written_by(node)
            if not _writes_nothing(node)
        }
    return written


def lost_writes(before, stages: Dict[str, Stage]) -> Dict[str, list]:
    """Which state buffers does each program write as converted
    (``before``, its ``written_state``) but no longer write as transformed,
    by program name, empty lists dropped?  A KV cache the set stores in
    another format (``meta["cache_formats"]``) is written through its
    stored buffers and is not lost."""
    restored = {
        cache
        for stage in stages.values()
        for cache in (stage.module.meta.get("cache_formats") or {})
    }
    after = written_state(stages)
    lost = {}
    for name, written in before.items():
        missing = sorted(
            target
            for tensor, target in written.items()
            if tensor not in after[name] and target not in restored
        )
        if missing:
            lost[name] = missing
    return lost


def compile_model(family: Family, quantizer) -> Compiled:
    """Quantize, calibrate and convert the family's program, then
    transform and compile its stages as one connected program, or compile
    its training step.

    Under ``--conv2d_im2col`` every stage graph has its convs with fewer
    input channels than the PE array has rows rewritten into im2col and a
    GEMM (``replace_conv2d_with_im2col``) before it is quantized: ``quantizer``
    runs the rewrite on each graph it prepares.  Under ``--debug`` the
    converted stages run in run order, the reference, then as transformed
    and as compiled, each run from the state the stages hold before it and
    under ``rounded_once_kernels``; the transform and the compile themselves
    run the stock kernels.
    """
    args, config = family.args, family.config
    if args.conv2d_im2col:
        quantizer.set_pre_annotation_rewrite(
            partial(
                replace_conv2d_with_im2col, pe_array_size=config.pe_array_size
            )
        )
    names = family.selected(args.stage)
    if names == (TRAINING,):
        return compile_training_step(family, quantizer)
    program = family.program(quantizer, names)
    program.calibrate(family.calibration(names))
    program.eval()
    # The last stage compiles over the state the stages before it leave,
    # as it runs: a decode over the prompt's cache.
    for tensor in program.state().values():
        tensor.zero_()
    for name in names[:-1]:
        stage = program.stages[name]
        program.run(name, *stage.args, **(stage.kwargs or {}))
    accumulation = config.matrix_output_dtype()
    program.convert(accumulation)
    for name, stage in program.stages.items():
        inputs, _ = tree_flatten((stage.args, stage.kwargs or {}))
        type_gemm_results(
            program.graphs[name],
            float_accumulator(accumulation),
            model_dtype(args),
            inputs,
        )
    stages = {
        name: Stage(program.graphs[name], stage.args, stage.kwargs or {})
        for name, stage in program.stages.items()
    }
    reference = transformed = None
    if args.debug:
        written = written_state(stages)
        with preserved(program.state().values()), rounded_once_kernels():
            reference = run_programs(stages, names)
    transform_programs(stages, **transform_options(args, config))
    stages = family.after_transform(stages)
    # Taken after the transform, which may add state (a split cache's
    # residual).
    state = program.state()
    if args.debug:
        lost = lost_writes(written, stages)
        for stage in stages.values():
            install_constants(stage.module)
        with preserved(state.values()), rounded_once_kernels():
            transformed = run_programs(stages, names)
    dirs = output_dirs(args.model_output_dir, list(stages), args.stage)
    with preserved(state.values()):
        compile_programs(
            stages,
            dirs,
            record_steps=not args.no_reference,
            replay_decisions=replay_decisions(args),
            **compile_options(args, config),
        )
    for stage in stages.values():
        stage.module.graph.print_tabular()
    compiled = Compiled({n: s.module for n, s in stages.items()}, dirs)
    compiled.kernels = _kernel_checks(stages)
    family.after_compile(compiled)
    if args.debug:
        compiled.reference = reference
        compiled.transformed = transformed
        compiled.lost_writes = lost
        with (
            preserved(state.values()),
            single_cpu_thread(),
            rounded_once_kernels(),
        ):
            compiled.lowered = run_programs(stages, names)
    return compiled


def _training_inputs(graphs: Dict[str, GraphModule], model, batch):
    """The inputs of a training step's programs, one tensor per input name
    across them, so an input both read -- a parameter, its gradient, the
    optimizer's state -- is one tensor: the model's own parameters and
    buffers, ``batch`` for the gradient program's other inputs, in order,
    a learning rate of ``LEARNING_RATE``, and zeros for the gradients and
    the optimizer's state as before a first step.

    Returns:
        Each program's flat inputs, by name.
    """
    tensors = {
        name.replace(".", "_"): tensor
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]
    }
    batch = iter(batch)
    inputs = {}
    for kind, graph in graphs.items():
        values = []
        for node in graph.graph.find_nodes(op="placeholder"):
            if node.name not in tensors:
                val = node.meta["val"]
                if node.name.startswith("lr_"):
                    tensors[node.name] = torch.tensor(LEARNING_RATE)
                elif kind == GRADIENT and not node.name.endswith("_grad"):
                    tensors[node.name] = next(batch)
                else:
                    tensors[node.name] = torch.zeros(val.shape, dtype=val.dtype)
            values.append(tensors[node.name])
        inputs[kind] = values
    return inputs


def _run_training(stages: Dict[str, Stage]):
    """What each program of a training step writes and returns, run in
    order on copies of the inputs, the copies of one input one tensor: the
    floating-point inputs after the run, then its outputs."""
    copies = {}
    outputs = {}
    for name, stage in stages.items():
        args = [copies.setdefault(id(a), a.clone()) for a in stage.args]
        with rounded_once_kernels():
            result = ShapeProp(stage.module).propagate(*args)
        # The masks and token ids are only read.
        outputs[name] = [
            t for t in [*args, *(result or ())] if t.is_floating_point()
        ]
    return outputs


def compile_training_step(family: Family, quantizer) -> Compiled:
    """Compile one AdamW step of training the family's model.

    The step is two programs of one set: the gradient program -- forward,
    loss and backward -- and the update program, built from the program's
    training graphs after calibration (``--calibration_steps`` training
    forwards and backwards, which start delayed scaling).  They are
    compiled into ``gradient/`` and ``update/`` on one set of inputs
    (``_training_inputs``), so a parameter, gradient or optimizer state both
    read sits at one DRAM address.  With quantization specs the step trains
    through the fake-quants -- the backward too with ``--error``, else as
    ``--backward_override`` says.  Under ``--debug`` the reference is the
    converted programs run in order, and the check runs them again as
    transformed and as compiled.  A dropout
    draws its mask per tile once compiled, so with dropout the compiled
    program's results differ from the reference.
    """
    args, config = family.args, family.config
    program = family.program(quantizer, (TRAINING,))
    program.calibrate(family.calibration((TRAINING,)))
    model = program.model
    gradient = gradient_program(model)
    # A torch optimizer skips a parameter the loss never reaches, such as a
    # vision tower under a text-only batch: it steps the ones with gradients.
    grads = {n.name for n in gradient.graph.find_nodes(op="placeholder")}
    optimizer = torch.optim.AdamW(
        p
        for name, p in model.named_parameters()
        if name.replace(".", "_") + "_grad" in grads
    )
    graphs = {GRADIENT: gradient, UPDATE: update_program(model, optimizer)}
    accumulation = float_accumulator(config.matrix_output_dtype())
    for graph in graphs.values():
        type_gemm_results(graph, accumulation, model_dtype(args))
    batch, _ = tree_flatten(
        (program.training_stage.args, program.training_stage.kwargs)
    )
    inputs = _training_inputs(graphs, model, batch)
    stages = {name: Stage(g, tuple(inputs[name])) for name, g in graphs.items()}
    reference = _run_training(stages) if args.debug else None
    transform_programs(stages, **transform_options(args, config))
    transformed = _run_training(stages) if args.debug else None
    dirs = output_dirs(args.model_output_dir, list(stages), args.stage)
    # A compile that runs the programs (a tensor dump, a recorded step)
    # updates the model's own parameters and state: put them back.
    tensors = {id(t): t for stage in stages.values() for t in stage.args}
    with preserved(tensors.values()):
        compile_programs(
            stages,
            dirs,
            record_steps=not args.no_reference,
            replay_decisions=replay_decisions(args),
            **compile_options(args, config),
        )
    for stage in stages.values():
        stage.module.graph.print_tabular()
    compiled = Compiled(graphs, dirs, reference, transformed)
    compiled.kernels = _kernel_checks(stages)
    family.after_compile(compiled)
    if args.debug:
        with single_cpu_thread():
            compiled.lowered = _run_training(stages)
    return compiled
