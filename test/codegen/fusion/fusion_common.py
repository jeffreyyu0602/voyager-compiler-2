"""Shared setup for the kernel-fusion tests.

The tiny hardware config and the end-to-end compile every value check runs:
lowered (or quantized and lowered), compiled, its results and in-place
writes checked against the uncompiled graph's, and the files it wrote read
back.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from google.protobuf import text_format
from torch._subclasses.fake_tensor import FakeTensor

from voyager_compiler import (
    Program,
    Stage,
    get_default_quantizer,
)
from voyager_compiler.codegen import voyager_ir_pb2
from voyager_compiler.codegen.bufferize import kernel_check
from voyager_compiler.codegen.fusion.kernel_fusion import (
    DEFAULT_BENCHMARK_FUSION,
)
from voyager_compiler.shape_prop import constant_value
from voyager_compiler.hardware_config import (
    DEFAULT_DRAM_ACCESS_LATENCY_NS,
    DEFAULT_DRAM_BANDWIDTH_GBS,
    AcceleratorConfig,
    integer_accumulation,
)

from kernel_costs import KERNEL_ROWS, cost_mismatches

PE_ARRAY_SIDE = 16

# A bfloat16 Voyager small enough for hand arithmetic: a 16x16 array, 16
# vector lanes (the config's default) and a 4 MiB scratchpad in four banks.
SCRATCHPAD_BYTES = 1 << 22
# The dtypes the tests quantize a GEMM operand to, beside the model's
# bfloat16: the tiny Voyager's matrix unit takes them all, so a test's
# GEMMs are placed by their rows, as on the build of its scheme.
TEST_MATRIX_INPUTS = (
    "fp8_e4m3",
    "fp8_e4m3_ieee",
    "fp8_e5m2",
    "posit8_1",
    "int8",
    "int6",
    "int4",
    "lut4_to_int6",
    "fp4_e2m1",
)
CONFIG = AcceleratorConfig(
    vector_unit_dtype=torch.bfloat16,
    accumulation_dtype="bfloat16",
    matrix_input_dtypes=("bfloat16", *TEST_MATRIX_INPUTS),
    pe_array_size=(PE_ARRAY_SIDE, PE_ARRAY_SIDE),
    input_buffer_size=1024,
    weight_buffer_size=1024,
    accum_buffer_size=1024,
    scratchpad_size=SCRATCHPAD_BYTES,
    scratchpad_banks=4,
    scratchpad_word_bytes=64,
    dram_size=16.0,
    dram_bandwidth=DEFAULT_DRAM_BANDWIDTH_GBS,
    dram_access_latency=DEFAULT_DRAM_ACCESS_LATENCY_NS,
)

# Calibration runs of a PT2E-prepared model: a per-tensor scale is set from
# the amaxes seen before a run, so the second run quantizes with one.
CALIBRATION_RUNS = 2
# The name of the one stage of a test's ``Program``.
STAGE = "model"


def lower(
    model, example_args, config=CONFIG, keep_fp32=False, **transform_options
):
    """``model`` as the one stage (``STAGE``) of an unquantized
    ``Program``: exported, its matrix-unit GEMMs' results typed as the
    build's matrix unit outputs them (``Program.convert``, the model's
    dtype the vector unit's, as ``compile_model.py`` defaults it), and run
    through ``Program.transform``, which does no fusion.

    Args:
        model: The eager module, already in the dtype it computes in.
        example_args: Its example inputs; only their shapes are read.
        config: The accelerator the graph is lowered for.
        keep_fp32: Keep the model's float32 ops float32, as
            ``compile_model.py`` does without ``--remove_fp32_casts``.
        **transform_options: Layout options a backend needs.

    Returns:
        The transformed ``Program``.
    """
    program = Program(
        model,
        None,
        {STAGE: Stage(model, example_args)},
        config=config,
    )
    program.convert()
    program.transform(keep_fp32=keep_fp32, **transform_options)
    return program


def quantized_and_lowered(
    model, example_args, spec, config=CONFIG, **transform_options
):
    """``model`` as the one stage (``STAGE``) of a ``Program`` quantized
    through the repo's PT2E flow, then run through ``Program.transform``.

    Every operand of a GEMM, conv or attention takes ``spec``, so each gets
    the quantize the quantizer inserts and carries its stored dtype in
    ``meta["dtype"]``, which a hand-built ``quantized_ops`` call does not.
    On a build accumulating in an integer, the bias and each GEMM's result
    take that dtype, and each matrix-unit GEMM's result the dtype the
    matrix unit outputs (``type_gemm_results``), as ``compile_model.py``
    converts them.

    Args:
        model: The eager module, already in the dtype it computes in.
        example_args: Its example inputs, also its calibration data.
        spec: The spec string of every activation and weight operand, as
            ``compile_model.py``'s ``--activation`` and ``--weight`` take it;
            or a ``Quantizer`` that sets each operand's spec itself.
        config: The accelerator the graph is lowered for.
        **transform_options: Layout options a backend needs.

    Returns:
        The transformed ``Program``.
    """
    accumulation = integer_accumulation(config.accumulation_dtype)
    quantizer = (
        get_default_quantizer(
            input_activation=spec, weight=spec, bias=accumulation
        )
        if isinstance(spec, str)
        else spec
    )
    program = Program(
        model,
        quantizer,
        {STAGE: Stage(model, example_args)},
        config=config,
    )
    program.calibrate([[(STAGE, example_args, {})]] * CALIBRATION_RUNS)
    program.convert()
    program.transform(keep_fp32=False, **transform_options)
    return program


def op_name(node):
    """The short name of a ``call_function`` node's op: ``matmul`` for
    ``quantized_ops.matmul.default``, ``add`` for ``aten.add.Tensor``."""
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return node.target.__name__
    return schema.name.split("::")[-1]


def read_program(output_dir):
    """The ``model.txt`` a compile wrote into ``output_dir``, as an IR
    ``Model``."""
    text = (output_dir / "model.txt").read_text()
    return text_format.Parse(text, voyager_ir_pb2.Model())


@dataclass
class Compiled:
    """What one end-to-end compile left: the graph's results and the files
    ``compile()`` wrote.

    Attributes:
        reference: The ``transform()``ed, uncompiled graph's results.
        values: The compiled graph's results on the same inputs.
        kernels: ``kernels.json``'s kernels, in program order.
        program: ``model.txt`` as an IR ``Model``; ``None`` for a target
            whose program is not a ``voyager`` IR text.
        layers: ``layers.txt``'s rows, one per layer.
        output_dir: Where the files are.
    """

    reference: tuple
    values: tuple
    kernels: list
    program: object
    layers: list
    output_dir: Path


def as_tuple(results):
    """A graph's results as a flat tuple of tensors."""
    if isinstance(results, torch.Tensor):
        return (results,)
    flat = []
    for result in results:
        flat.extend(as_tuple(result) if result is not None else [])
    return tuple(flat)


def install_deferred_constants(graph_module):
    """Computes the constants ``transform()`` deferred to ``compile()``, as
    ``compile()`` does before it emits, so the uncompiled graph runs on real
    values rather than fake ones."""
    for module in graph_module.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.find_nodes(op="get_attr"):
                constant_value(module, node)


def held_values(module):
    """A copy of each buffer of ``module`` that holds values, by name; a
    fake one (a deferred constant not yet installed) no run writes."""
    return {
        name: buffer.clone()
        for name, buffer in module.named_buffers()
        if not isinstance(buffer, FakeTensor)
    }


def _restore(module, snapshot):
    """Puts each buffer of ``snapshot`` back into ``module`` in place."""
    buffers = dict(module.named_buffers())
    for name, value in snapshot.items():
        buffers[name].copy_(value)


def identical(first, second):
    """Whether tensors ``first`` and ``second`` hold the same values, a NaN
    equal to a NaN (a quantize's code table holds some)."""
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if not first.is_floating_point():
        return torch.equal(first, second)
    return torch.allclose(first, second, rtol=0, atol=0, equal_nan=True)


def _mutated(module, snapshot):
    """The buffers of ``module`` whose values differ from ``snapshot``'s,
    by name, as they are now."""
    return {
        name: buffer.clone()
        for name, buffer in module.named_buffers()
        if name in snapshot and not identical(buffer, snapshot[name])
    }


def _cloned(inputs):
    """A copy of each tensor of ``inputs``, so a run that writes one in
    place leaves ``inputs`` as they were."""
    return tuple(
        x.clone() if isinstance(x, torch.Tensor) else x for x in inputs
    )


def assert_same_writes(
    written,
    reference_inputs,
    inputs,
    graph_module,
    limit,
    exempt=(),
):
    """The compiled run wrote what the uncompiled one did, by the
    ``--debug`` check's rule at ``limit`` (``kernel_check.grade``): each
    input ``reference_inputs`` and ``inputs`` (the two runs' copies) holds
    the same values, and each buffer of ``written`` (name -> value the
    uncompiled run left) but those of ``exempt``, which the caller checks
    its own way, holds that value in ``graph_module``."""
    for position, (want, got) in enumerate(zip(reference_inputs, inputs)):
        if isinstance(want, torch.Tensor):
            _assert_graded(want, got, limit, f"input {position} written")
    buffers = dict(graph_module.named_buffers())
    for name, want in written.items():
        assert name in buffers, f"compile() dropped written buffer {name}"
        if name not in exempt:
            _assert_graded(want, buffers[name], limit, f"{name} written")


def _assert_graded(want, got, limit, what):
    """``got`` passes ``kernel_check.grade`` against ``want``, graded as
    its tensor dtype at ``limit``."""
    result = kernel_check.grade(want, got, want.dtype, limit)
    assert result.passed, f"{what} otherwise: {result.detail}"


def compile_and_read(
    model,
    inputs,
    config=CONFIG,
    scheme=None,
    *,
    output_dir,
    benchmark_fusion=DEFAULT_BENCHMARK_FUSION,
    meta=(),
    eager=None,
    transform_options=None,
    compile_options=None,
):
    """``model`` run through the real pipeline -- PT2E when ``scheme`` is
    set, ``transform()``, then ``compile()`` -- with its results checked
    and the files ``compile()`` wrote read back: this suite's
    ``check_model``.

    The compiled graph's results must match the uncompiled
    ``transform()``ed graph's by the ``--debug`` check's rule
    (``kernel_check.grade_outputs``); with ``eager`` they must also match
    the eager module's.  As Inductor's
    ``check_model`` does, every input and module buffer a run writes in
    place must hold the same values after the compiled run as after the
    uncompiled one: each run starts from the same buffers and on its own
    copy of the inputs.

    Args:
        model: The eager module, already in the dtype it computes in.
        inputs: Its inputs, also its calibration data under ``scheme``.
        config: The accelerator: a Voyager ``AcceleratorConfig`` or a
            ``TrainiumConfig``.
        scheme: The spec string of every activation and weight operand,
            or a ``Quantizer`` setting each operand's spec; ``None`` leaves
            the model unquantized.
        output_dir: The directory ``compile()`` writes into.
        benchmark_fusion: Price every merge as it is tried and keep it
            by the merge rule; off, a merge stands when its structural
            checks pass and it fits a tiling, so a test of grouping or of
            a pass list does not hang on the tiny config's latencies.
        meta: ``(op name, key, value)`` triples: ``meta[key] = value`` on
            every top-level node of that op, a fact a calibration would
            record, such as a ``quantize_mx_outlier``'s ``outlier_rate``.
        eager: Whether to check the results against the eager module too;
            ``None`` checks an unquantized model only.
        transform_options: Layout options of ``transform()``.
        compile_options: Further ``compile()`` options.

    Returns:
        The ``Compiled`` results and files.
    """
    transform_options = transform_options or {}
    eager = scheme is None if eager is None else eager
    with torch.no_grad():
        expected = None
        if eager:
            initial = held_values(model)
            expected = as_tuple(model(*_cloned(inputs)))
            _restore(model, initial)
        if scheme is None:
            program = lower(model, inputs, config, **transform_options)
        else:
            program = quantized_and_lowered(
                model, inputs, scheme, config, **transform_options
            )
    return compile_lowered_and_read(
        program,
        inputs,
        output_dir=output_dir,
        benchmark_fusion=benchmark_fusion,
        meta=meta,
        expected=expected,
        compile_options=compile_options,
    )


def compile_lowered_and_read(
    program,
    inputs,
    kwargs=None,
    *,
    output_dir,
    benchmark_fusion=DEFAULT_BENCHMARK_FUSION,
    meta=(),
    expected=None,
    check_writes=True,
    exempt_writes=(),
    compile_options=None,
):
    """``Program.compile`` of ``program``'s one stage (``STAGE``), lowered
    for ``inputs`` and ``kwargs``, with its results and in-place writes
    checked against the uncompiled graph's and the files it wrote read back
    (``compile_and_read``, which lowers an eager module and calls it).

    Args:
        program: The transformed ``Program``, compiled in place.
        inputs: Its stage's positional example inputs.
        kwargs: Its stage's keyword example inputs; ``None`` for none.
        output_dir: The directory ``compile()`` writes into.
        benchmark_fusion: As ``compile_and_read`` takes it.
        meta: ``(op name, key, value)`` triples, as ``compile_and_read``
            takes them.
        expected: The eager module's results, also checked; ``None`` for
            none.
        check_writes: Whether to check the in-place writes; a test of a
            write known to differ, recorded by another test, turns it off.
        exempt_writes: Written buffers the caller checks its own way.
        compile_options: Further ``compile()`` options.

    Returns:
        The ``Compiled`` results and files.
    """
    kwargs = kwargs or {}
    compile_options = compile_options or {}
    output_dir = Path(output_dir)
    graph_module = program.graphs[STAGE]
    with torch.no_grad():
        install_deferred_constants(graph_module)
        grading = kernel_check.output_grading(graph_module)
        initial = held_values(graph_module)
        reference_inputs = _cloned(inputs)
        reference = as_tuple(graph_module(*reference_inputs, **kwargs))
        written = _mutated(graph_module, initial)
        _restore(graph_module, initial)
        for name, key, value in meta:
            nodes = [
                node
                for node in graph_module.graph.nodes
                if node.op == "call_function" and op_name(node) == name
            ]
            assert nodes, f"the lowered graph has no {name} op"
            for node in nodes:
                node.meta[key] = value
        program.compile(
            {STAGE: str(output_dir)},
            dump_tensors=False,
            benchmark_fusion=benchmark_fusion,
            report=SimpleNamespace(
                path=None, kernel_rows=(str(output_dir / KERNEL_ROWS), STAGE)
            ),
            **compile_options,
        )
        compiled_inputs = _cloned(inputs)
        values = as_tuple(graph_module(*compiled_inputs, **kwargs))
    compiled = Compiled(
        reference=reference,
        values=values,
        kernels=json.loads((output_dir / "kernels.json").read_text())[
            "kernels"
        ],
        program=read_program(output_dir),
        layers=(output_dir / "layers.txt").read_text().splitlines(),
        output_dir=output_dir,
    )
    assert_costs_agree(output_dir)
    assert_graded_outputs(grading, reference, values)
    if check_writes:
        assert_same_writes(
            written,
            reference_inputs,
            compiled_inputs,
            graph_module,
            grading.limit,
            exempt_writes,
        )
    if expected is not None:
        assert_graded_outputs(grading, expected, values)
    return compiled


def assert_costs_agree(output_dir):
    """Each kernel of the program compiled into ``output_dir`` is priced at
    what the estimator counts for it (``cost_mismatches``)."""
    mismatches = cost_mismatches(output_dir)
    assert not mismatches, "\n".join(mismatches)


def assert_graded_outputs(grading, expected, built):
    """Each of ``built`` passes the ``--debug`` check's rule against its
    ``expected`` (``kernel_check.grade_outputs``)."""
    assert len(expected) == len(built)
    grades = kernel_check.grade_outputs(grading, expected, built)
    failing = [
        f"result {index}: {grade.detail}"
        for index, grade in enumerate(grades)
        if not grade.passed
    ]
    assert not failing, "\n".join(failing)
