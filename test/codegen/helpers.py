"""What the compiler's tests share: the builds they compile for, small modules
with slots for ops, and one way to compile them and read back what came out.

``compile_model`` takes a module, ``compile_program`` a lowered ``Program``.
Both compare on the way:

- what ``transform()`` makes gives what the graph ahead of it gives;
- a compiled stage gives what the uncompiled one gives, and leaves the same in
  its inputs and buffers;
- each of Voyager's kernels is priced at what the estimator counts for it.
"""

import logging
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
from fusion_record import Record, read_record, short_name, view_of
from kernel_costs import KERNEL_ROWS, cost_mismatches
from torch._subclasses.fake_tensor import FakeTensor

from voyager_compiler import (
    Program,
    QuantizationConfig,
    QuantizationSpec,
    Stage,
    get_default_quantizer,
)
from voyager_compiler.backend.trainium.config import TrainiumConfig
from voyager_compiler.codegen.aten_classifier import is_unmapped_op
from voyager_compiler.codegen.bufferize import kernel_check
from voyager_compiler.codegen.fusion.handover import FUSED
from voyager_compiler.codegen.transform.rewrites import (
    replace_conv2d_with_im2col,
)
from voyager_compiler.driver import rewrite_for_quantizer
from voyager_compiler.hardware_config import (
    DEFAULT_DRAM_ACCESS_LATENCY_NS,
    DEFAULT_DRAM_BANDWIDTH_GBS,
    AcceleratorConfig,
    integer_accumulation,
)
from voyager_compiler.quantization import TRAINING
from voyager_compiler.shape_prop import ShapeProp, constant_value, fake_like

BF16 = torch.bfloat16
# The name of the one stage of a ``Program`` that a test lowers.
STAGE = "model"
# What a warning of fusion says behind the ops that it leaves to the CPU, and one
# of ``transform()`` behind an op that no unit takes.
NO_PLAN = ": no kernel has a plan"
NO_UNIT = ": no unit has this op"
# And behind the ops of a kernel that fusion does not make after all.
NOT_WRITTEN = ": this kernel cannot be written"
# A per-tensor scale is set from the maxima seen before a run, so the second
# run is the first that quantizes with one.
CALIBRATION_RUNS = 2


# ---------------------------------------------------------------------------
# Builds
# ---------------------------------------------------------------------------

# Small enough for arithmetic by hand: 16 lanes, 4 MiB in four banks.
CONFIG = AcceleratorConfig(
    vector_unit_dtype=BF16,
    accumulation_dtype="bfloat16",
    matrix_input_dtypes=("bfloat16",),
    pe_array_size=(16, 16),
    input_buffer_size=1024,
    weight_buffer_size=1024,
    accum_buffer_size=1024,
    scratchpad_size=1 << 22,
    scratchpad_banks=4,
    scratchpad_word_bytes=64,
    dram_size=16.0,
    dram_bandwidth=DEFAULT_DRAM_BANDWIDTH_GBS,
    dram_access_latency=DEFAULT_DRAM_ACCESS_LATENCY_NS,
)
# The scratchpad of every build of the CI, and one on which a GEMM is cut.
CI_SCRATCHPAD_BYTES = 2 * 1024 * 1024
CI_SCRATCHPAD_BANKS = 16
SMALL_SCRATCHPAD_BYTES = 64 * 1024


@dataclass(frozen=True)
class Scheme:
    """A quantization scheme and the build that the CI compiles it for.

    Attributes:
        array: The side of the array.
        spec: The spec of each operand of a GEMM; None for bf16.
        activation: That of its input, if it is not the weight's.
        input_bytes: The bytes of an activation's element, which set the
            scratchpad's word.
        matrix_inputs: The dtypes that the matrix unit takes.
        accumulation_dtype: What it adds up in, and a bias is stored in.
        is_sphinx: Whether the build has Sphinx's unit widths and its two
            accumulators.
        residual: The spec of a residual add's operands, if a test asks for it.
        training: The specs of the activations and weights, and of the
            gradients, of a training step.
        training_inputs: The dtypes that the matrix unit takes beyond
            ``matrix_inputs`` in a training step.
    """

    array: int
    spec: Optional[str]
    input_bytes: float
    matrix_inputs: tuple
    accumulation_dtype: str = "bfloat16"
    is_sphinx: bool = False
    activation: Optional[str] = None
    residual: Optional[str] = None
    training: Optional[tuple] = None
    training_inputs: tuple = ()


MXFP4 = "fp4_e2m1,qs=microscaling,bs=32,pot=1"
SCHEMES = {
    "BF16": Scheme(64, None, 2, ("bfloat16",)),
    "FP8": Scheme(
        64,
        "fp8_e4m3,qs=per_tensor_symmetric",
        1,
        ("fp8_e4m3",),
        training=(
            "fp8_e4m3,qs=per_tensor_symmetric,ahl=16",
            "fp8_e5m2,qs=per_tensor_symmetric,ahl=16",
        ),
        training_inputs=("fp8_e5m2",),
    ),
    # As Trainium has it.
    "FP8_IEEE": Scheme(
        128,
        "fp8_e4m3_ieee,qs=per_tensor_symmetric",
        1,
        ("fp8_e4m3_ieee",),
    ),
    "INT8": Scheme(
        16,
        "int8,qs=per_tensor_symmetric",
        1,
        ("int8",),
        accumulation_dtype="int24",
    ),
    "MXINT8": Scheme(16, "int8,qs=microscaling,bs=16,pot=1", 1, ("int8",)),
    "MXFP4": Scheme(32, MXFP4, 0.5, ("fp4_e2m1",), training=(MXFP4, MXFP4)),
    "MXNF4": Scheme(
        64,
        "lut4_to_int6,qs=microscaling,bs=64,scale=fp8_e5m3",
        0.5,
        ("lut4_to_int6",),
        is_sphinx=True,
        residual="fp8_e4m3",
    ),
    # MXNF4 with int6 activations, whose outliers are a sparse matrix.
    "OUTLIERS": Scheme(
        64,
        "lut4_to_int6,qs=microscaling,bs=64,scale=fp8_e5m3",
        0.5,
        ("lut4_to_int6", "int6"),
        is_sphinx=True,
        activation="int6,qs=microscaling,bs=64,ax=-1,scale=fp8_e5m3,othr=2.0",
    ),
}


def accelerator(scheme, **overrides):
    """The build that the CI compiles ``scheme`` for.

    Args:
        scheme: A key of ``SCHEMES``, or a ``Scheme``; None for the small
            build.
        **overrides: Fields of ``AcceleratorConfig`` to set otherwise.
    """
    if scheme is None:
        return replace(CONFIG, **overrides)
    scheme = SCHEMES.get(scheme, scheme)
    columns = scheme.array
    fields = dict(
        vector_unit_dtype=BF16,
        accumulation_dtype=scheme.accumulation_dtype,
        matrix_input_dtypes=scheme.matrix_inputs,
        pe_array_size=(columns, columns),
        scratchpad_size=CI_SCRATCHPAD_BYTES,
        scratchpad_banks=CI_SCRATCHPAD_BANKS,
        scratchpad_word_bytes=int(columns * scheme.input_bytes),
    )
    if scheme.is_sphinx:
        fields.update(
            double_buffered_accum_buffer=True,
            reducer_lanes=columns // 2,
            accumulator_lanes=columns // 2,
            matrix_vector_lanes=2 * columns,
        )
    return AcceleratorConfig(**{**fields, **overrides})


# ---------------------------------------------------------------------------
# From a module to a lowered program
# ---------------------------------------------------------------------------


def quantizer_for(scheme, config, residual=False, unquantized=()):
    """The quantizer that ``compile_model.py`` builds for a scheme; None for
    one without a spec.

    Args:
        scheme: A key of ``SCHEMES``, or a ``Scheme``.
        config: The build.
        residual: Whether residual adds are quantized too (``--residual``).
        unquantized: Names of modules that stay in bf16.
    """
    scheme = SCHEMES.get(scheme, scheme)
    if scheme is None or scheme.spec is None:
        return None
    quantizer = get_default_quantizer(
        input_activation=scheme.activation or scheme.spec,
        weight=scheme.spec,
        bias=integer_accumulation(config.accumulation_dtype),
    )
    if residual:
        spec = f"{scheme.residual},qs=per_tensor_symmetric"
        spec = QuantizationSpec.from_str(spec)
        added = QuantizationConfig(spec, None, None, None)
        quantizer.set_object_type(torch.ops.aten.add.Tensor, added)
        quantizer.set_object_type(torch.ops.aten.add_.Tensor, added)
    for name in unquantized:
        quantizer.set_module_name(name, None)
    return quantizer


def lower(
    model,
    inputs,
    scheme=None,
    config=None,
    *,
    residual=False,
    im2col=False,
    unquantized=(),
):
    """A module as the one stage (``STAGE``) of a ``Program``: exported,
    quantized, converted and transformed, as ``compile_model.py`` does.

    Args:
        model: The module, in bf16.
        inputs: Its inputs, which calibrate it too.
        scheme: A key of ``SCHEMES``, or a ``Scheme``; None for bf16 on the
            small build (``CONFIG``).
        config: The build, if it is not the scheme's own.
        residual: As ``quantizer_for`` takes it.
        im2col: Whether a conv of few channels becomes a GEMM
            (``--conv2d_im2col``).
        unquantized: As ``quantizer_for`` takes it.

    Returns:
        The transformed ``Program``.
    """
    config = config or accelerator(scheme)
    quantizer = quantizer_for(scheme, config, residual, unquantized)

    def rewrite(graph, _):
        if quantizer is not None:
            rewrite_for_quantizer(graph, quantizer, config, im2col)
        elif im2col:
            replace_conv2d_with_im2col(graph, config.pe_array_size)

    program = Program(
        model,
        quantizer,
        {STAGE: Stage(model, inputs)},
        rewrite=rewrite,
        config=config,
    )
    with torch.no_grad():
        if quantizer is not None:
            program.calibrate([[(STAGE, inputs, {})]] * CALIBRATION_RUNS)
        program.convert()
        transform_and_compare(program, keep_fp32=False)
    return program


def lower_training_step(model, batch, scheme="BF16"):
    """A module's training step as the two stages of a ``Program``: its
    gradients (``GRADIENT``), and AdamW's update of its weights (``UPDATE``).

    Args:
        model: The module, in bf16, whose ``forward`` gives the loss.
        batch: Its inputs, which calibrate it too.
        scheme: A key of ``SCHEMES`` with specs for a training step, or
            ``BF16``.
    """
    build = SCHEMES[scheme]
    taken = build.matrix_inputs + build.training_inputs
    # A bf16 step takes a quantizer without specs: it marks what is exported.
    specs = {}
    if build.training is not None:
        activation, error = build.training
        specs = dict(input_activation=activation, weight=activation)
        specs["error"] = error
    program = Program(
        model.to(BF16).train(),
        get_default_quantizer(**specs),
        {},
        training=Stage(model, batch),
        config=accelerator(build, matrix_input_dtypes=taken),
    )
    with torch.enable_grad():
        program.calibrate([[(TRAINING, batch, {})]] * CALIBRATION_RUNS)
        program.convert(optimizer=torch.optim.AdamW)
    with torch.no_grad():
        transform_and_compare(program, keep_fp32=False)
    return program


class OpsInWarnings(logging.Handler):
    """Notes the op, by short name, of each warning that the CPU runs a node."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.ops = []

    def emit(self, record):
        if NO_UNIT in record.msg and isinstance(record.args[0], torch.fx.Node):
            self.ops.append(short_name(record.args[0].target))


@contextmanager
def left_to_the_cpu():
    """The ops that ``transform()`` meanwhile leaves to the CPU, because a
    backend that knows the op does not take this one."""
    logger, handler = logging.getLogger("voyager_compiler"), OpsInWarnings()
    logger.addHandler(handler)
    try:
        yield handler.ops
    finally:
        logger.removeHandler(handler)


def transform_and_compare(program, **options):
    """``program.transform``, and each stage's results against those of the
    graph ahead of it: a compiled program is compared with the transformed
    one, which hides a fault of a graph pass."""

    def run_all():
        state = [
            (buffer, buffer.clone()) for buffer in program.state().values()
        ]
        results = {}
        for name, stage in program.stages.items():
            inputs = cloned(stage.args)
            given = as_tuple(program.run(name, *inputs))
            # A training step writes the gradients into its inputs.
            written = [x for x in inputs if is_float(x)]
            results[name] = [*written, *given]
        for buffer, values in state:
            buffer.copy_(values)
        return results

    def limits():
        graphs = program.graphs.items()
        return {n: kernel_check.output_grading(g).limit for n, g in graphs}

    expected, before = run_all(), limits()
    with left_to_the_cpu() as ops:
        program.transform(**options)
    program.left_to_the_cpu = ops
    got, after = run_all(), limits()
    for name, results in expected.items():
        # A pass may round to bf16 what the graph computes in float32.
        limit = max(before[name], after[name])
        for nth, (want, value) in enumerate(zip(results, got[name])):
            assert_graded(want, value, limit, f"transform: {name} {nth}")


# ---------------------------------------------------------------------------
# From a lowered program to what was compiled
# ---------------------------------------------------------------------------


@dataclass
class Compiled(Record):
    """What the compiler made of one stage: a ``fusion_record.Record`` with
    the files that it wrote and the compiled graph."""

    folder: Path
    graph_module: torch.fx.GraphModule

    @property
    def ops(self):
        """The ops of each kernel, in the program's order."""
        return [kernel["ops"] for kernel in self.kernels]

    @property
    def dram_bytes(self):
        """What the kernels load and store."""
        return round(sum(k["dram_mb"] for k in self.kernels) * 1e6)

    @property
    def tile_dtypes(self):
        """The dtypes that the kernels hold in the scratchpad: a quantized one
        by its name in the program, such as ``int8``."""
        tiles = (t for k in self.kernels for t in k["buffers"].values())
        return {tile["logical_dtype"] or tile["dtype"] for tile in tiles}

    @property
    def fused(self):
        """The text of the program with its kernels."""
        return (self.folder / "fused.txt").read_text()

    @property
    def nest(self):
        """The text of the program with its loops, tiles and copies."""
        return (self.folder / "bufferized.txt").read_text()

    def lines(self, op, text=None):
        """The lines with an op, such as ``aten.exp``, of the program with its
        kernels or of ``text``."""
        text = self.fused if text is None else text
        return [line for line in text.split("\n") if f"{op}(" in line]


def compile_model(
    model, inputs, folder, scheme=None, config=None, *, priced=True, **options
):
    """Compiles a module from its own ops to the emitted program.

    Args:
        model: The module, or a callable of ``inputs``.
        inputs: Its inputs.
        folder: Where the compiler writes.
        scheme: As ``lower`` takes it.
        config: As ``lower`` takes it.
        priced: Whether merges are chosen by their price. Without prices one
            stands if it is legal, fits and moves no more DRAM, so that a test
            of what may merge does not hang on what is faster.
        **options: Of ``lower``, or of ``Program.compile``.

    Returns:
        What came out (``Compiled``).
    """
    if not isinstance(model, torch.nn.Module):
        model = Function(model)
    model = model.to(BF16).requires_grad_(False)
    of_lower = {"residual", "im2col", "unquantized"} & set(options)
    lowered = {name: options.pop(name) for name in of_lower}
    expected = None
    if scheme is None or SCHEMES.get(scheme, scheme).spec is None:
        with torch.no_grad():
            state = held_values(model)
            expected = as_tuple(model(*cloned(inputs)))
            restore(model, state)
    program = lower(model, inputs, scheme, config, **lowered)
    compiled = compile_program(
        program, {STAGE: folder}, priced=priced, expected=expected, **options
    )
    return compiled[STAGE]


@torch.no_grad()
def compile_program(
    program,
    folders,
    *,
    priced=True,
    check_kernels=False,
    expected=None,
    on_cpu=(),
    otherwise=False,
    **options,
):
    """Compiles stages of a lowered program, one after the other, and compares
    a run through them with one through the uncompiled ones.

    The CPU runs an op that no unit takes and a kernel that has no plan, and a
    kernel that cannot be written is fused otherwise, with a warning and right
    values.  A test has to name them, or it fails: it would not notice a
    planner that refuses its case.

    Args:
        program: The ``Program``, compiled in place.
        folders: Where the compiler writes each stage, by its name.
        priced: As ``compile_model`` takes it.
        check_kernels: Whether each kernel is also compared with its ops: a
            wrong one can stand ahead of an op that hides it.
        expected: What the module itself gives, for a program of one stage.
        on_cpu: The names of the ops that the CPU has to take over so.
        otherwise: Whether it has to fuse a kernel otherwise.
        **options: Of ``Program.compile``.

    Returns:
        What came out of each stage (``Compiled``).
    """
    folders = {name: Path(folder) for name, folder in folders.items()}
    graphs = {name: program.graphs[name] for name in folders}
    is_voyager = not isinstance(program.config, TrainiumConfig)
    views, gradings = {}, {}
    # Of a program that another way than ``lower`` has transformed: none known.
    taken = [*getattr(program, "left_to_the_cpu", ())]
    for name, graph in graphs.items():
        install_deferred_constants(graph)
        gradings[name] = kernel_check.output_grading(graph)
        args = map(fake_like, program.stages[name].args)
        ShapeProp(graph, recurse=True).propagate(*args)
        views[name] = view_of(graph)
        taken += unknown_ops(graph)

    def run_all():
        """Each stage's results and its inputs behind it; then all buffers."""
        results = {}
        for name, graph in graphs.items():
            inputs = cloned(program.stages[name].args)
            results[name] = as_tuple(graph(*inputs)), inputs
        return results, {name: held_values(g) for name, g in graphs.items()}

    state = {name: held_values(graph) for name, graph in graphs.items()}
    reference, written = run_all()
    for name, graph in graphs.items():
        restore(graph, state[name])
    for name, folder in folders.items():
        if is_voyager:
            rows = (str(folder / KERNEL_ROWS), name)
            options["report"] = SimpleNamespace(
                path=None, record_events=True, kernel_rows=rows
            )
        program.compile(
            {name: str(folder)},
            dump_tensors=False,
            benchmark_fusion=priced,
            check_kernels=check_kernels,
            **options,
        )
        if check_kernels:
            values = graphs[name].meta["kernel_values"]
            found = kernel_check.findings(values)
            assert not found, f"{found[0].what}: {found[0].detail}"
    for name, graph in graphs.items():
        taken += without_plan(graph, views[name])
    taken, wanted = sorted(taken), sorted(on_cpu)
    assert taken == wanted, f"the CPU takes over {taken}, not {wanted}"
    warnings = [w for g in graphs.values() for w in g.meta[FUSED].warnings]
    refused = [w for w in warnings if NOT_WRITTEN in w]
    assert bool(refused) == otherwise, "\n".join(refused)
    compiled, held = run_all()
    for name, (want, inputs) in reference.items():
        got, own_inputs = compiled[name]
        assert_graded_outputs(gradings[name], want, got)
        if expected is not None:
            assert_graded_outputs(gradings[name], expected, got)
        limit = gradings[name].limit
        for nth, (one, other) in enumerate(zip(inputs, own_inputs)):
            if isinstance(one, torch.Tensor):
                assert_graded(one, other, limit, f"input {nth} of {name}")
        for path, value in written[name].items():
            assert path in held[name], f"the buffer {path} is gone"
            assert_graded(value, held[name][path], limit, path)
    for folder in folders.values():
        mismatches = cost_mismatches(folder) if is_voyager else []
        assert not mismatches, "\n".join(mismatches)
    return {
        name: Compiled(
            **read_record(graph, program.config, views[name], folders[name]),
            folder=folders[name],
            graph_module=graph,
        )
        for name, graph in graphs.items()
    }


def without_plan(graph_module, view):
    """The ops of a compiled graph, by short name, that the CPU runs with a
    warning: no kernel of them has a plan, or a unit has their kind, only not
    in this form."""
    refused = [
        name
        for warning in graph_module.meta[FUSED].warnings
        for why in (NO_PLAN, NO_UNIT)
        if why in warning
        for name in warning.split(why)[0].split(", ")
    ]
    kinds = {name: node.op for name, node in view.nodes.items()}
    kinds |= view.branch_ops
    return [kinds.get(name, name) for name in refused]


def unknown_ops(graph_module):
    """The ops of a graph, by short name, that no backend knows, so that the CPU
    runs them."""
    graphs = [m.graph for m in graph_module.modules() if hasattr(m, "graph")]
    nodes = [node for graph in graphs for node in graph.nodes]
    return [short_name(n.target) for n in nodes if is_unmapped_op(n.target)]


def install_deferred_constants(graph_module):
    """Computes the constants that ``transform()`` left to ``compile()``, so
    that the uncompiled graph can run."""
    for module in graph_module.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.find_nodes(op="get_attr"):
                constant_value(module, node)


def assert_graded_outputs(grading, expected, built):
    """Each result passes the rule of the ``--debug`` check."""
    assert len(expected) == len(built)
    grades = kernel_check.grade_outputs(grading, expected, built)
    failing = [
        f"result {nth}: {grade.detail}"
        for nth, grade in enumerate(grades)
        if not grade.passed
    ]
    assert not failing, "\n".join(failing)


def assert_graded(want, got, limit, what):
    """The same for one tensor, graded as its own dtype at ``limit``. A table
    of codes holds NaNs, which only an equal tensor may have too."""
    is_alike = (want.shape, want.dtype) == (got.shape, got.dtype)
    if is_alike and torch.allclose(
        want, got, rtol=0, atol=0, equal_nan=is_float(want)
    ):
        return
    grade = kernel_check.grade(want, got, want.dtype, limit)
    assert grade.passed, f"{what}: {grade.detail}"


def as_tuple(results):
    """The results of a graph as a flat tuple of tensors: copies, since one can
    be a view of a cache that is written or put back later."""
    if isinstance(results, torch.Tensor):
        return (results.clone(),)
    flat = []
    for result in results:
        flat.extend(as_tuple(result) if result is not None else [])
    return tuple(flat)


def is_float(value):
    return isinstance(value, torch.Tensor) and value.is_floating_point()


def cloned(inputs):
    """Copies of inputs, as a run can write into them."""
    return tuple(
        x.clone() if isinstance(x, torch.Tensor) else x for x in inputs
    )


def held_values(module):
    """A copy of each buffer of a module that holds values, by its name."""
    return {
        name: buffer.clone()
        for name, buffer in module.named_buffers()
        if not isinstance(buffer, FakeTensor)
    }


def restore(module, values):
    """Puts the values of ``held_values`` back."""
    buffers = dict(module.named_buffers())
    for name, value in values.items():
        buffers[name].copy_(value)


# ---------------------------------------------------------------------------
# Modules with slots for ops
# ---------------------------------------------------------------------------


def bf16(*shape):
    """Normal numbers."""
    return torch.randn(shape, dtype=BF16)


def positive(*shape):
    """Numbers from 0 to 1."""
    return torch.rand(shape).to(BF16)


def heads(y, count):
    """``[batch, tokens, features]`` as ``count`` heads."""
    return y.unflatten(-1, (count, -1)).transpose(1, 2)


class Function(torch.nn.Module):
    """``function(*inputs, *weights)`` with a weight of each of ``shapes``."""

    def __init__(self, function, *shapes):
        super().__init__()
        self.function = function
        weights = [torch.nn.Parameter(bf16(*shape)) for shape in shapes]
        self.weights = torch.nn.ParameterList(weights)

    def forward(self, *inputs):
        return self.function(*inputs, *self.weights)


class Layer(torch.nn.Module):
    """``body(layer, *inputs)``: a linear or a conv with ops around it."""

    def __init__(self, layer, body):
        super().__init__()
        self.layer, self.body = layer, body

    def forward(self, *inputs):
        return self.body(self.layer, *inputs)


def linear(reduction, features, bias=False):
    return torch.nn.Linear(reduction, features, bias=bias)


def conv(channels, features, size, stride=1):
    """A conv whose padding keeps the image as large as its stride lets it."""
    return torch.nn.Conv2d(channels, features, size, stride, size // 2)


class Linears(torch.nn.Module):
    """``body(linears, *inputs)`` with a linear for each ``(reduction,
    features)`` of ``shapes``; ``biases`` says which of them have one."""

    def __init__(self, body, shapes, biases=None):
        super().__init__()
        self.body = body
        biases = biases or [False] * len(shapes)
        self.linears = torch.nn.ModuleList(
            linear(*shape, bias)
            for shape, bias in zip(shapes, biases, strict=True)
        )

    def forward(self, *inputs):
        return self.body(self.linears, *inputs)
