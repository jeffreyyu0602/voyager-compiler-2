"""The pattern tests' setup: the CI schemes and geometries, the templates
of README.md with ops plugged into their slots, and one end-to-end run.

A pattern test builds a small model from a template (``Pointwise``,
``Gemm``, ``Conv``...), compiles it with ``run_pattern`` under one of the
CI schemes (``SCHEMES``, as ``test/models/voyager.py`` sets them), and
reads back what the compile decided: the fusion record, ``kernels.json``,
each kernel's DRAM traffic and the graph as fusion received it
(``GraphView``).
The compile runs with ``benchmark_fusion`` off, so a merge stands when
it is legal and fits and competing merges go by DRAM saving; the speed
tests pass ``compile_options={"benchmark_fusion": True}`` (the compiler's
default) to price every merge.
"""

import json
import math
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from unittest import mock

import torch

from voyager_compiler import (
    Program,
    QuantizationConfig,
    QuantizationSpec,
    Stage,
    get_default_quantizer,
)
from voyager_compiler import pipeline
from voyager_compiler.codegen.bufferize import kernel_check
from voyager_compiler.codegen.fusion.kernel_fusion import STACKED_LINEARS_META
from voyager_compiler.codegen.node_info import (
    commutes_with_views,
    kernel_inputs,
)
from voyager_compiler.codegen.transform.rewrites import (
    replace_conv2d_with_im2col,
)
from voyager_compiler.codegen.tiling import InputSpec, Window
from voyager_compiler.estimator import estimate_schedule, kernel_rows
from voyager_compiler.hardware_config import (
    AcceleratorConfig,
    integer_accumulation,
)
from voyager_compiler.quantization import parse_dtype
from voyager_compiler.quantization.dtypes import quantize_to_nf

from fusion_common import (
    CALIBRATION_RUNS,
    STAGE,
    as_tuple,
    held_values,
    identical,
    install_deferred_constants,
)

BF16 = torch.bfloat16
_COND = torch.ops.higher_order.cond
# The meta key naming the graph node a node was copied from
# (``mark_origins``).
ORIGIN_META = "pattern_origin"

# The CI's DEFAULT_TILER_ARGS: every scheme's scratchpad and bank count.
CI_SCRATCHPAD_BYTES = 2 * 1024 * 1024
CI_SCRATCHPAD_BANKS = 16
# The smallest scratchpad a test shrinks the CI's to, on which the search
# cuts its GEMM into tiles or K rounds.
SMALL_SCRATCHPAD_BYTES = 64 * 1024
# The CI's SCHEME_UNIT_WIDTHS for MXNF4 (Sphinx), as multiples of the
# array's columns.
SPHINX_REDUCER_RATIO = 0.5
SPHINX_ACCUMULATOR_RATIO = 0.5
SPHINX_MVM_RATIO = 2
CI_LAYOUT = dict(conv2d_layout="NHWC,HWIO->NHWC", gemm_layout="xc,ck->xk")


@dataclass(frozen=True)
class Scheme:
    """One CI scheme as the pattern tests compile it.

    Attributes:
        name: The README.md abbreviation (``E4``, ``NF4``...).
        array: The PE array side (the CI's ``--pe_array_size``).
        spec: The spec string of every GEMM operand; ``None`` for bf16.
        input_bytes: One activation element's bytes (the CI's
            ``SCHEME_INPUT_BYTES``), which sets the scratchpad word.
        matrix_inputs: The element dtypes the build's matrix unit takes,
            by name (the CI's ``SCHEME_MATRIX_INPUTS``,
            ``--matrix_input_dtype``): a GEMM reading another runs on the
            vector unit or the host.
        accumulation_dtype: The dtype the build's GEMMs accumulate in and a
            bias is stored in (the CI's ``--accumulation_dtype``; INT8's
            int24), by name.
        sphinx: The Sphinx build's unit widths and double-buffered
            accumulator (MXNF4).
        residual: The spec of a residual add's operands (MXNF4's
            ``--residual fp8_e4m3``), applied by ``run_pattern`` when a
            test asks for it.
    """

    name: str
    array: int
    spec: Optional[str]
    input_bytes: float
    matrix_inputs: tuple
    accumulation_dtype: str = "bfloat16"
    sphinx: bool = False
    residual: Optional[str] = None


SCHEMES = {
    "E4": Scheme("E4", 16, "fp8_e4m3", 1, ("fp8_e4m3",)),
    "P8": Scheme("P8", 16, "posit8_1", 1, ("posit8_1",)),
    "I8": Scheme(
        "I8",
        16,
        "int8,qs=per_tensor_symmetric",
        1,
        ("int8",),
        accumulation_dtype="int24",
    ),
    "MI8": Scheme("MI8", 16, "int8,qs=microscaling,bs=16,pot=1", 1, ("int8",)),
    "NF4": Scheme(
        "NF4",
        64,
        "lut4_to_int6,qs=microscaling,bs=64,scale=fp8_e5m3",
        0.5,
        ("lut4_to_int6",),
        sphinx=True,
        residual="fp8_e4m3",
    ),
    # MXNF4 with the outlier CSR (the CI's llama_outlier_filter): int6
    # activations beside the lookup-table weights.
    "SPMM": Scheme(
        "SPMM",
        64,
        "lut4_to_int6,qs=microscaling,bs=64,scale=fp8_e5m3",
        0.5,
        ("lut4_to_int6", "int6"),
        sphinx=True,
    ),
    "BF": Scheme("BF", 64, None, 2, ("bfloat16",)),
    "F8": Scheme(
        "F8", 64, "fp8_e4m3,qs=per_tensor_symmetric", 1, ("fp8_e4m3",)
    ),
    "MF4": Scheme(
        "MF4", 32, "fp4_e2m1,qs=microscaling,bs=32,pot=1", 0.5, ("fp4_e2m1",)
    ),
}
# What a scheme's training step's matrix unit takes beyond its inference,
# by ``SCHEMES`` key: FP8's e5m2 gradients (the CI's
# ``_TRAINING_MATRIX_INPUTS``).
TRAINING_MATRIX_INPUTS = {"F8": ("fp8_e5m2",)}
# The CI's training schemes (FP8, MXFP4), by ``SCHEMES`` key: the spec of
# the activations and weights, and the spec of the gradients (``--error``).
TRAINING_SPECS = {
    "F8": (
        "fp8_e4m3,qs=per_tensor_symmetric,ahl=16",
        "fp8_e5m2,qs=per_tensor_symmetric,ahl=16",
    ),
    "MF4": (
        "fp4_e2m1,qs=microscaling,bs=32,pot=1",
        "fp4_e2m1,qs=microscaling,bs=32,pot=1",
    ),
}


# The fusion mode of every pattern test: no pricing (``--no-benchmark_fusion``).
NO_PRICING = {"benchmark_fusion": False}
# The Sphinx SoC geometry the speed tests' expectations were measured on
# (the Sphinx SoC RTL runs and their compile flags): MXNF4 64x64, the
# tapeout buffers, a 2 MiB scratchpad with 256 KiB reserved, Sphinx widths,
# and a matrix unit taking MXNF4's elements.
SPHINX_SOC = AcceleratorConfig(
    vector_unit_dtype=BF16,
    accumulation_dtype="bfloat16",
    matrix_input_dtypes=("lut4_to_int6",),
    pe_array_size=(64, 64),
    scratchpad_size=2097152,
    scratchpad_offset=262144,
    scratchpad_banks=16,
    scratchpad_word_bytes=32,
    input_buffer_size=512,
    weight_buffer_size=576,
    accum_buffer_size=256,
    double_buffered_accum_buffer=True,
    matrix_vector_lanes=128,
    reducer_lanes=32,
    accumulator_lanes=32,
    frequency=1.0,
)


def accelerator(scheme, **overrides):
    """The Voyager CI compiles ``scheme`` for: a bfloat16 vector unit,
    the scheme's accumulation dtype and matrix input dtypes, its array, the
    CI scratchpad and banks, a word of one input beat, and under MXNF4 the
    Sphinx unit widths and double-buffered accumulator.

    Args:
        scheme: A ``Scheme``.
        **overrides: ``AcceleratorConfig`` fields a test sets on top, such
            as a smaller scratchpad that makes the search cut a tile.
    """
    columns = scheme.array
    fields = dict(
        vector_unit_dtype=BF16,
        accumulation_dtype=scheme.accumulation_dtype,
        matrix_input_dtypes=scheme.matrix_inputs,
        pe_array_size=(scheme.array, columns),
        scratchpad_size=CI_SCRATCHPAD_BYTES,
        scratchpad_banks=CI_SCRATCHPAD_BANKS,
        scratchpad_word_bytes=int(columns * scheme.input_bytes),
    )
    if scheme.sphinx:
        fields.update(
            double_buffered_accum_buffer=True,
            reducer_lanes=int(columns * SPHINX_REDUCER_RATIO),
            accumulator_lanes=int(columns * SPHINX_ACCUMULATOR_RATIO),
            matrix_vector_lanes=int(columns * SPHINX_MVM_RATIO),
        )
    fields.update(overrides)
    return AcceleratorConfig(**fields)


def quantizer_for(scheme, residual=False, unquantized_modules=()):
    """The quantizer ``compile_model.py`` builds for ``scheme``.

    Args:
        scheme: A ``Scheme`` with a spec.
        residual: Quantize every residual add's operands with the scheme's
            ``residual`` spec, as ``--residual`` does.
        unquantized_modules: Module names left in bf16.
    """
    quantizer = get_default_quantizer(
        input_activation=scheme.spec,
        weight=scheme.spec,
        bias=integer_accumulation(scheme.accumulation_dtype),
    )
    if residual:
        spec = QuantizationSpec.from_str(
            f"{scheme.residual},qs=per_tensor_symmetric"
        )
        config = QuantizationConfig(spec, None, None, None)
        quantizer.set_object_type(torch.ops.aten.add.Tensor, config)
        quantizer.set_object_type(torch.ops.aten.add_.Tensor, config)
    for name in unquantized_modules:
        quantizer.set_module_name(name, None)
    return quantizer


def lower_for(
    scheme,
    model,
    inputs,
    config,
    residual=False,
    im2col=False,
    unquantized=(),
):
    """``model`` as the one stage (``STAGE``) of a ``Program``: exported,
    quantized under ``scheme`` (unless bf16) through the PT2E flow, its
    matrix-unit GEMMs' results typed as the build's matrix unit outputs
    them, and run through ``Program.transform``, with the CI's layouts, as
    ``compile_model.py`` does.

    Args:
        scheme: A ``Scheme``.
        model: The eager module in bf16.
        inputs: Its inputs, also its calibration data.
        config: The accelerator it is lowered for.
        residual: Quantize residual adds (``quantizer_for``).
        im2col: Rewrite a conv over 3 channels as im2col and a GEMM before
            quantization, as MXNF4's ``--conv2d_im2col``.
        unquantized: Module names left in bf16.

    Returns:
        The transformed ``Program``.
    """
    quantizer = None
    if scheme.spec is not None:
        quantizer = quantizer_for(scheme, residual, unquantized)

    def rewrite(graph_module, _):
        replace_conv2d_with_im2col(graph_module, config.pe_array_size)

    with torch.no_grad():
        program = Program(
            model,
            quantizer,
            {STAGE: Stage(model, inputs)},
            rewrite=rewrite if im2col else None,
            config=config,
        )
        program.calibrate([[(STAGE, inputs, {})]] * CALIBRATION_RUNS)
        program.convert()
        program.transform(keep_fp32=False, **CI_LAYOUT)
    return program


@dataclass(frozen=True)
class NodeView:
    """One node of the graph fusion received, as plain data.

    Attributes:
        name: The node's name.
        op: Its op's short name (``add``, ``linear_mx``, ``softmax``).
        target: The op itself.
        inputs: Each positional or keyword argument that is a node, by
            name, in argument order.
        scalars: Its non-node arguments, in argument order.
        shape: Its result's shape; ``None`` for a non-tensor result.
        users: The names of the nodes reading it.
        is_input: A placeholder or a ``get_attr`` (a weight or constant).
        stored_dtype: The dtype its value is stored in: the quantizer's
            recorded dtype (``meta["dtype"]``, e.g. ``int4``) when it has
            one, else ``dtype``.
        tables: The inputs it reads as a lookup table (``TABLE_ARGUMENTS``),
            by name.
        commutes: An op a view commutes with (``commutes_with_views``): a
            slice behind it is lifted onto its operands.
    """

    name: str
    op: str
    target: object
    inputs: tuple
    scalars: tuple
    shape: Optional[tuple]
    users: tuple
    is_input: bool = False
    stored_dtype: object = None
    tables: tuple = ()
    commutes: bool = False


# The arguments of the quantized ops that are lookup tables: code maps a
# quantize or dequantize unit holds whole, never loaded tile by tile from
# DRAM (``quantized_ops`` schemas).
TABLE_ARGUMENTS = frozenset(
    {
        "qmap",
        "scale_qmap",
        "input_qmap",
        "output_qmap",
        "output_code",
        "input_code",
        "weight_code",
    }
)


def _table_inputs(node):
    """The names of the nodes ``node`` reads as a lookup table: those bound
    to an argument of its op's schema named in ``TABLE_ARGUMENTS``."""
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return ()
    tables = []
    for position, argument in enumerate(schema.arguments):
        if argument.name not in TABLE_ARGUMENTS:
            continue
        if position < len(node.args):
            value = node.args[position]
        else:
            value = node.kwargs.get(argument.name)
        if isinstance(value, torch.fx.Node):
            tables.append(value.name)
    return tuple(tables)


def short_name(target):
    """``linear_mx`` for ``quantized_ops.linear_mx.default``, ``add`` for
    ``aten.add.Tensor``, the function's name otherwise."""
    schema = getattr(target, "_schema", None)
    if schema is None:
        return getattr(target, "__name__", str(target))
    return schema.name.split("::")[-1]


def _value_of(node):
    """The tensor (or tuple) ``node`` holds: the concrete value shape
    propagation recorded, else the traced one (whose sizes may be
    symbolic); ``None`` if none."""
    value = getattr(node, "value", None)
    return node.meta.get("val") if value is None else value


def _flat_nodes(arguments):
    """The nodes among ``arguments``, nested lists flattened."""
    found = []
    for argument in arguments:
        if isinstance(argument, torch.fx.Node):
            found.append(argument)
        elif isinstance(argument, (list, tuple)):
            found += _flat_nodes(argument)
    return found


def _branch_ops(graph_module):
    """The short op name of each op inside a ``cond`` branch of
    ``graph_module``, by node name, nested branches included.

    Raises:
        ValueError: Two branches hold a node of one name with different
            ops, so a kernel's op names do not say its ops.
    """
    found = {}
    for node in graph_module.graph.nodes:
        if node.op != "call_function" or node.target is not _COND:
            continue
        for branch in node.args[1:3]:
            module = getattr(graph_module, branch.target)
            inner = {
                n.name: short_name(n.target)
                for n in module.graph.nodes
                if n.op == "call_function"
            }
            inner.update(_branch_ops(module))
            for name, op in inner.items():
                if found.get(name, op) != op:
                    raise ValueError(
                        f"branch node {name} is both {found[name]} and {op}"
                    )
                found[name] = op
    return found


def view_of(graph_module):
    """The graph ``fuse_kernels`` receives, as ``{name: NodeView}`` in
    program order, with the ops of its ``cond`` branches by name."""
    views = {}
    for node in graph_module.graph.nodes:
        if node.op == "output":
            continue
        value = _value_of(node)
        tensor = value if isinstance(value, torch.Tensor) else None
        arguments = list(node.args) + list(node.kwargs.values())
        views[node.name] = NodeView(
            name=node.name,
            op=(
                short_name(node.target)
                if node.op == "call_function"
                else node.op
            ),
            target=node.target,
            inputs=tuple(n.name for n in _flat_nodes(arguments)),
            scalars=tuple(
                a for a in arguments if not isinstance(a, torch.fx.Node)
            ),
            shape=None if tensor is None else tuple(tensor.shape),
            users=tuple(user.name for user in node.users),
            is_input=node.op in ("placeholder", "get_attr"),
            stored_dtype=node.meta.get("dtype")
            or (None if tensor is None else tensor.dtype),
            tables=_table_inputs(node),
            commutes=node.op == "call_function" and commutes_with_views(node),
        )
    outputs = [n for n in graph_module.graph.nodes if n.op == "output"]
    results = _flat_nodes(outputs[0].args) if outputs else []
    return GraphView(
        views, tuple(n.name for n in results), _branch_ops(graph_module)
    )


@dataclass
class GraphView:
    """The graph fusion received: its nodes, the names it returns, and the
    short op name of each op inside a ``cond`` branch (``branch_ops``), by
    node name: a branch kernel's ops are not among ``nodes``."""

    nodes: dict
    results: tuple
    branch_ops: dict = field(default_factory=dict)

    def readers(self, name):
        """The nodes reading ``name``, a ``getitem`` of a multi-result op
        looked through to its readers."""
        found = []
        for user in self.nodes[name].users:
            if user not in self.nodes:
                continue
            if self.nodes[user].target is operator.getitem:
                found += self.readers(user)
            else:
                found.append(user)
        return found


@dataclass(frozen=True)
class Load:
    """One buffer a kernel loads from DRAM, as its tiling loads it.

    Attributes:
        name: The buffer's name in its kernel.
        tile: The tile's sizes, per tile dim.
        spans: Per tile dim, the grid dim its block walks along; ``None``
            for a dim loaded whole or broadcast.
        repeat: Per tile dim, the grid steps one block holds still for.
        strides: Per tile dim, the step from one block to the next.
        pad: Per tile dim, the padding before the tensor's first element;
            a tile's padded part is filled on chip, not read.
        extent: Per tile dim, the elements of the loaded tensor (of its
            piece, when the buffer is one) along it.
        stored_dtype: The dtype the tensor is stored in in DRAM.
    """

    name: str
    tile: tuple
    spans: tuple
    repeat: tuple
    strides: tuple
    pad: tuple
    extent: tuple
    stored_dtype: object


def _kernel_nodes(graph_module):
    """The kernels of grouped ``graph_module``: each node carrying a
    ``tile_result``, those in ``cond`` branches included."""
    for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target is _COND:
            for branch in node.args[1:3]:
                yield from _kernel_nodes(getattr(graph_module, branch.target))
        elif "tile_result" in node.meta:
            yield node


def _buffer_sources(node):
    """Kernel ``node``'s inputs (``kernel_inputs``) by the names its buffers
    know them by: a group's submodule placeholders, a bare op's positions
    (``in0``...)."""
    outer = kernel_inputs(node)
    if node.op == "call_module":
        names = [
            n.name
            for n in node.meta["submodule"].graph.nodes
            if n.op == "placeholder"
        ]
    else:
        names = [f"in{position}" for position in range(len(outer))]
    return dict(zip(names, outer))


def _fits(extent, tile, blocks, stride, pad, padded):
    """Whether ``blocks`` tiles of ``tile`` elements, ``stride`` apart from
    ``-pad``, can walk a tensor dim of ``extent`` elements: the last tile starts
    inside it, and a tile is no longer than the dim and its padding on both
    sides, but a ``padded`` load's, whose fill may run past the dim's end by
    more than ``pad`` (a pad on the high side only).  A strided conv's tiles may
    stop short of the end."""
    last_start = (blocks - 1) * stride - pad
    return last_start < extent and (padded or tile <= extent + 2 * pad)


def _load_of(spec, source, grid):
    """``spec``, an ``InputSpec``, as a ``Load`` of ``source``, the kernel
    input node it is cut from.

    The spec's dims follow the kernel's view of the input.  A spec that says
    which elements its load reads states its extent: a padded load's ``bounds``,
    else the run it reads (``region``, the whole input without one) through the
    ``permutation`` it lands it in.  Otherwise the extent is the input's shape
    or its last two dims swapped.  The tiles must walk the extent (``_fits``).
    A buffer of another rank than its input is laid out by the kernel (an
    outlier CSR, cut per K slice): its extent is its tiles' whole walk.

    Raises:
        ValueError: Neither orientation of the input's shape, of the
            spec's rank, matches the spec's tiles.
    """
    tensor = source.value
    rank = len(spec.tile_sizes)
    repeat = spec.repeat or (1,) * rank
    strides = spec.strides or spec.tile_sizes
    pad = spec.pad or (0,) * rank
    spans = tuple(
        None if grid_dim is None or broadcast else grid_dim
        for grid_dim, broadcast in zip(spec.index_map, spec.is_broadcast)
    )
    # A dim following several grid dims steps through their flattened
    # index.
    steps = [
        (
            1
            if span is None
            else (
                math.prod(grid[g] for g in span)
                if isinstance(span, tuple)
                else grid[span]
            )
        )
        for span in spans
    ]
    # A load guarded to some steps of a grid dim (``InputSpec.guards``)
    # walks only those.
    for position, span in enumerate(spans):
        if isinstance(span, int) and any(d == span for d, _, _ in spec.guards):
            steps[position] = sum(
                all(
                    test(g, value)
                    for d, value, test in spec.guards
                    if d == span
                )
                for g in range(grid[span])
            )
    blocks = [-(-count // held) for count, held in zip(steps, repeat)]
    shape = tuple(tensor.shape)
    stated = None
    if spec.bounds is not None:
        stated = tuple(spec.bounds)
    elif spec.region is not None or spec.permutation is not None:
        run = shape if spec.region is None else tuple(spec.region[1])
        order = spec.permutation or range(len(run))
        stated = tuple(run[d] for d in order)
    if stated is not None:
        candidates = [stated]
    elif len(shape) != rank:
        candidates = [
            tuple(
                (count - 1) * stride + tile
                for count, stride, tile in zip(blocks, strides, spec.tile_sizes)
            )
        ]
    else:
        candidates = [shape, shape[:-2] + shape[:-3:-1]]
    padded = spec.bounds is not None
    for extent in candidates:
        if all(
            _fits(*dims, padded)
            for dims in zip(extent, spec.tile_sizes, blocks, strides, pad)
        ):
            return Load(
                spec.name,
                tuple(spec.tile_sizes),
                spans,
                tuple(repeat),
                tuple(strides),
                tuple(pad),
                extent,
                source.meta.get("dtype") or tensor.dtype,
            )
    raise ValueError(
        f"buffer {spec.name}: tiles {spec.tile_sizes} x {blocks} fit no "
        f"orientation of its input's shape {shape}"
    )


def created_ops(graph_module, graph):
    """The ops fusion created in grouped ``graph_module`` (a copy of a
    producer, a stacked linear): every kernel member ``graph``, the graph
    fusion received, does not hold, with its short op name, by name."""
    found = {}
    for node in _kernel_nodes(graph_module):
        if node.op == "call_module":
            members = node.meta["submodule"].graph.nodes
        else:
            members = [node]
        for member in members:
            if member.op == "call_function" and member.name not in graph.nodes:
                found[member.name] = short_name(member.target)
    return found


def held_ops(graph_module, kind):
    """The graph's ops of short name ``kind`` each kernel of grouped
    ``graph_module`` holds, by kernel name: named by the graph op each
    copies (``meta[ORIGIN_META]``, ``mark_origins``).  A kernel's loads do
    the constant pads it holds, its stores the slices behind its values."""
    found = {}
    for node in _kernel_nodes(graph_module):
        submodule = node.meta.get("submodule")
        members = submodule.graph.nodes if submodule is not None else []
        found[node.name] = {
            member.meta[ORIGIN_META]
            for member in members
            if member.op == "call_function"
            and short_name(member.target) == kind
            and ORIGIN_META in member.meta
        }
    return found


def mark_origins(graph_module):
    """Stamp each node of ``graph_module`` (its ``cond`` branches
    included) with its own name as ``meta[ORIGIN_META]``: a copy fusion
    makes of a node carries its meta, and so names the node it copies."""
    for module in graph_module.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.nodes:
                node.meta[ORIGIN_META] = node.name


def copied_from(graph_module, graph):
    """The graph op each op fusion created in grouped ``graph_module`` as
    a copy of one copies, by name: a created op whose ``meta[ORIGIN_META]``
    (``mark_origins``) names an op of ``graph``, the graph fusion
    received."""
    found = {}
    for node in _kernel_nodes(graph_module):
        if node.op == "call_module":
            members = node.meta["submodule"].graph.nodes
        else:
            members = [node]
        for member in members:
            origin = member.meta.get(ORIGIN_META)
            if (
                member.op == "call_function"
                and member.name not in graph.nodes
                and origin in graph.nodes
            ):
                found[member.name] = origin
    return found


def replaced_in(graph_module, record):
    """The kernel computing each op that fusion replaced outside every
    kernel of grouped ``graph_module``: a linear stacked with others, which
    the stacked linear's ``STACKED_LINEARS_META`` lists as a part standing
    in for it (``record.stands_for``), by the replaced op's name, the
    stacked linear's kernel's name."""
    found = {}
    for kernel in _kernel_nodes(graph_module):
        if kernel.op == "call_module":
            members = kernel.meta["submodule"].graph.nodes
        else:
            members = [kernel]
        for member in members:
            parts, _ = member.meta.get(STACKED_LINEARS_META, ((), None))
            for part in parts:
                # A stack stacked again stands for the views of the first.
                replaced = part.result
                while replaced in record.stands_for:
                    replaced = record.stands_for[replaced]
                found[replaced.name] = kernel.name
    return found


def kernel_loads(graph_module):
    """The buffers each kernel of grouped ``graph_module`` loads from
    DRAM, by kernel name: every distinct ``InputSpec`` of its pass list
    (a pass may read one through a ``Window``, or load one straight into
    a window of another buffer, as a cat's piece), with the grid it walks.
    A whole operand (a lookup table, a one-element value) has no spec: it
    is passed through, not loaded.

    Returns:
        ``{kernel name: (grid, (Load, ...))}``.
    """
    found = {}
    for node in _kernel_nodes(graph_module):
        result = node.meta["tile_result"]
        sources = _buffer_sources(node)
        grid = tuple(result.grid or ())
        loads = {}
        for kernel_pass in result.passes:
            pieces = [spec for spec, _ in kernel_pass.loads]
            for operand in [*kernel_pass.in_specs, *pieces]:
                # A window reads part of a buffer the kernel loads whole.
                spec = operand.spec if isinstance(operand, Window) else operand
                if not isinstance(spec, InputSpec) or spec.name in loads:
                    continue
                source = sources[spec.source or spec.name]
                loads[spec.name] = _load_of(spec, source, grid)
        found[node.name] = (grid, tuple(loads.values()))
    return found


@dataclass
class PatternRun:
    """What one end-to-end compile of a pattern left.

    Attributes:
        scheme: The ``Scheme`` it ran under.
        config: The accelerator.
        graph: The graph fusion received (``GraphView``).
        record: The ``FusionRecord`` fusion returned.
        loads: Each kernel's grid and the buffers it loads from DRAM, by
            kernel name (``kernel_loads``).
        created: The short op name of each op fusion created (a copy of a
            producer, a stacked linear), by name (``created_ops``).
        copied_from: The graph op each copy fusion made copies, by the
            copy's name (``copied_from``).
        replaced_in: The kernel computing each graph op fusion replaced
            outside every kernel (a stacked linear's part), by the op's
            name (``replaced_in``).
        pads: The graph's constant pads each kernel's loads do, by kernel
            name (``held_ops``).
        slices: The graph's slices each kernel holds, by kernel name
            (``held_ops``).
        kernels: ``kernels.json``'s kernels, in program order.
        traffic: Each kernel's ``(bytes read, bytes written)`` in DRAM, as
            the estimator counts the built program's DMAs.
        schedule: The estimator's ``ScheduleResult`` of the built program.
        reference: The uncompiled graph's results.
        values: The compiled graph's results.
        output_dir: Where ``compile()`` wrote its files.
        grading: How each graph output is graded
            (``kernel_check.output_grading``).
    """

    scheme: Scheme
    config: AcceleratorConfig
    graph: GraphView
    record: object
    loads: dict
    created: dict
    copied_from: dict
    replaced_in: dict
    pads: dict
    slices: dict
    kernels: list
    traffic: dict
    schedule: object
    reference: tuple
    values: tuple
    output_dir: Path = field(default=None)
    grading: object = None


def run_pattern(
    model,
    inputs,
    scheme,
    output_dir,
    *,
    config=None,
    residual=False,
    im2col=False,
    compile_options=None,
    meta=(),
    unquantized=(),
):
    """``model`` lowered under ``scheme``, compiled end to end, and what
    the compile decided read back.

    Args:
        model: The eager module, in bf16.
        inputs: Its inputs.
        scheme: The ``SCHEMES`` key.
        output_dir: Where ``compile()`` writes.
        config: The accelerator; ``accelerator(scheme)`` when ``None``.
        residual: Quantize residual adds (MXNF4's ``--residual``).
        im2col: MXNF4's ``--conv2d_im2col``.
        compile_options: Further ``compile()`` options; they override
            ``NO_PRICING``.
        meta: ``(op name, key, value)``: ``meta[key] = value`` on every
            node of that op before the compile, a fact a calibration or
            the quantizer records (an outlier quantize's ``outlier_rate``);
            ``(op name, key, value, operand)`` sets it on that op's
            operand instead, by position or keyword (a stored dtype).
        unquantized: Module names left in bf16.

    Returns:
        The ``PatternRun``.
    """
    config = config or accelerator(SCHEMES[scheme])
    model = model.to(BF16).requires_grad_(False)
    program = lower_for(
        SCHEMES[scheme], model, inputs, config, residual, im2col, unquantized
    )
    for op, key, value, *operand in meta:
        for node in program.graphs[STAGE].graph.nodes:
            if node.op == "call_function" and short_name(node.target) == op:
                target = node
                if operand and isinstance(operand[0], int):
                    target = node.args[operand[0]]
                elif operand:
                    target = node.kwargs[operand[0]]
                target.meta[key] = value
    return compile_pattern(program, STAGE, scheme, output_dir, compile_options)


def _run_on_copies(graph_module, inputs):
    """Runs ``graph_module`` on copies of ``inputs``.

    Returns:
        ``(results, inputs after, buffers after)``: the graph's results as
        a flat tuple, the copies of ``inputs`` as the run left them, and
        the buffers that hold values as the run left them, by name.
    """
    copies = tuple(
        x.clone() if isinstance(x, torch.Tensor) else x for x in inputs
    )
    results = as_tuple(graph_module(*copies))
    return results, copies, held_values(graph_module)


def compile_pattern(program, stage, scheme, output_dir, compile_options=None):
    """Stage ``stage`` of ``program``, a transformed ``Program``, compiled
    end to end (``Program.compile``) on its example's positional inputs,
    and what the compile decided read back.

    The uncompiled and the compiled graph each run from the same buffer
    values on copies of ``inputs``.  Their results are compared together
    with every input and buffer the uncompiled run writes in place (a
    training step's gradients, a delayed scaling's amax history).

    Args:
        program: The ``Program``, its stage compiled in place.
        stage: The stage's name.
        scheme: The ``SCHEMES`` key it was lowered under.
        output_dir: Where ``compile()`` writes.
        compile_options: Further ``compile()`` options; they override
            ``NO_PRICING``.

    Returns:
        The ``PatternRun``.
    """
    output_dir = Path(output_dir)
    config = program.config
    graph_module = program.graphs[stage]
    inputs = program.stages[stage].args
    captured = {}
    real_fuse = pipeline.fuse_kernels

    def recording_fuse(model, tiler, *args, **kwargs):
        captured["graph"] = view_of(model)
        mark_origins(model)
        captured["record"] = real_fuse(model, tiler, *args, **kwargs)
        captured["loads"] = kernel_loads(model)
        captured["created"] = created_ops(model, captured["graph"])
        captured["copied_from"] = copied_from(model, captured["graph"])
        captured["replaced_in"] = replaced_in(model, captured["record"])
        captured["pads"] = held_ops(model, "constant_pad_nd")
        captured["slices"] = held_ops(model, "slice")
        return captured["record"]

    with torch.no_grad():
        install_deferred_constants(graph_module)
        grading = kernel_check.output_grading(graph_module)
        state = held_values(graph_module)
        reference, reference_inputs, reference_state = _run_on_copies(
            graph_module, inputs
        )
        # The compiled run starts from the buffer values the uncompiled
        # one started from.
        buffers = dict(graph_module.named_buffers())
        for name, value in state.items():
            buffers[name].copy_(value)
        written_inputs = [
            index
            for index, (before, after) in enumerate(
                zip(inputs, reference_inputs)
            )
            if isinstance(before, torch.Tensor) and not identical(before, after)
        ]
        written_buffers = [
            name
            for name, value in reference_state.items()
            if not identical(value, state[name])
        ]
        with mock.patch.object(pipeline, "fuse_kernels", recording_fuse):
            program.compile(
                {stage: str(output_dir)},
                dump_tensors=False,
                **{**NO_PRICING, **(compile_options or {})},
            )
        values, compiled_inputs, compiled_state = _run_on_copies(
            graph_module, inputs
        )
        schedule = estimate_schedule(graph_module, config)
    reference += tuple(reference_inputs[i] for i in written_inputs)
    reference += tuple(reference_state[name] for name in written_buffers)
    values += tuple(compiled_inputs[i] for i in written_inputs)
    values += tuple(compiled_state[name] for name in written_buffers)
    kernels = json.loads((output_dir / "kernels.json").read_text())
    return PatternRun(
        scheme=SCHEMES[scheme],
        config=config,
        graph=captured["graph"],
        record=captured["record"],
        loads=captured["loads"],
        created=captured["created"],
        copied_from=captured["copied_from"],
        replaced_in=captured["replaced_in"],
        pads=captured["pads"],
        slices=captured["slices"],
        kernels=kernels["kernels"],
        traffic={
            row.kernel: (row.read_bytes, row.write_bytes)
            for row in kernel_rows(schedule)
        },
        schedule=schedule,
        reference=reference,
        values=values,
        output_dir=output_dir,
        grading=grading,
    )


# ---------------------------------------------------------------------------
# Templates: README.md's shapes with slots for ops.  A slot is a callable
# whose first argument is a ``QuantOps`` (the quantize ops a test plugs in
# by hand), then the tensors it reads; ``None`` leaves the slot out.
# ---------------------------------------------------------------------------

# The one-element scale and zero point of a hand-plugged quantize.
PLUGGED_SCALE = 0.05
PLUGGED_ZERO = 3.0
# The largest int8 code, a microscaling quantize's ``quant_max``.
INT8_MAX = 127.0


class QuantOps(torch.nn.Module):
    """The quantize and dequantize ops a test plugs into a slot, with their
    tables and scales held as buffers so export sees them.

    Args:
        width: The last dim of the values a per-channel op reads.
    """

    def __init__(self, width):
        super().__init__()
        self.register_buffer("int8_map", parse_dtype("int8").quantization_map())
        self.register_buffer("scale", torch.tensor([PLUGGED_SCALE], dtype=BF16))
        self.register_buffer("zero", torch.tensor([PLUGGED_ZERO], dtype=BF16))
        self.register_buffer(
            "channel_scale", (torch.rand(width) * 0.1 + 0.01).to(BF16)
        )
        self.register_buffer(
            "channel_zero", torch.randint(0, 4, (width,)).to(BF16)
        )

    def quantize(self, x):
        """A per-tensor int8 quantize."""
        return torch.ops.quantized_ops.quantize(
            x, self.scale, None, None, None, self.int8_map
        )

    def quantize_channel(self, x):
        """An int8 quantize with one scale per last-dim channel."""
        return torch.ops.quantized_ops.quantize(
            x, self.channel_scale, None, None, None, self.int8_map
        )

    def qmx(self, x, block, axis=-1):
        """A microscaling int8 quantize in blocks of ``block`` along
        ``axis``: ``(scales, data)``."""
        return torch.ops.quantized_ops.quantize_mx(
            x, self.int8_map, [axis], block, INT8_MAX
        )

    def dequantize(self, codes):
        """Codes times a one-element scale."""
        return torch.ops.quantized_ops.dequantize(codes, self.scale)

    def dequantize_zero(self, codes):
        """``(codes - zero) * scale``, both one element."""
        return torch.ops.quantized_ops.dequantize(codes, self.scale, self.zero)

    def dequantize_channel(self, codes, zero_point=True):
        """``(codes - zero) * scale`` with one scale (and zero point) per
        last-dim channel."""
        zero = self.channel_zero if zero_point else None
        return torch.ops.quantized_ops.dequantize(
            codes, self.channel_scale, zero
        )


class Pointwise(torch.nn.Module):
    """Category 1 (and any template with no matrix op): ``body(q,
    *inputs)``.

    Args:
        body: The ops plugged in.
        width: The last dim a per-channel plugged op reads.
    """

    def __init__(self, body, width=256):
        super().__init__()
        self.body = body
        self.q = QuantOps(width)

    def forward(self, *inputs):
        return self.body(self.q, *inputs)


class Gemm(torch.nn.Module):
    """Category 2 with a GEMM anchor: ``epilogue(q, linear(prologue(q, x,
    *side_p)), *side_e)``.

    Args:
        contraction: K.
        features: N.
        prologue: The ops on ``x``, or ``None``.
        epilogue: The ops on the product and the side inputs, or ``None``.
        bias: Give the linear a bias.
        prologue_sides: How many leading side inputs the prologue reads;
            the epilogue reads the rest.
    """

    def __init__(
        self,
        contraction,
        features,
        prologue=None,
        epilogue=None,
        bias=False,
        prologue_sides=0,
    ):
        super().__init__()
        self.linear = torch.nn.Linear(contraction, features, bias=bias)
        self.prologue = prologue
        self.epilogue = epilogue
        self.prologue_sides = prologue_sides
        self.q = QuantOps(features)

    def forward(self, x, *side):
        before, after = side[: self.prologue_sides], side[self.prologue_sides :]
        if self.prologue is not None:
            x = self.prologue(self.q, x, *before)
        y = self.linear(x)
        if self.epilogue is None:
            return y
        return self.epilogue(self.q, y, *after)


# A sparse GEMM's outlier quantize: a 16-entry codebook, its largest code,
# a threshold leaving outliers in most rows of a normed block, and the
# share of a block the CSR may hold.
OUTLIER_CODES = 16
OUTLIER_QUANT_MAX = 7.0
OUTLIER_THRESHOLD = 2.0
OUTLIER_SHARE = 0.1
# The outlier rate a calibration records on the quantize and its GEMM:
# the share of a normal sample beyond the threshold of 2, P(|x| > 2).
OUTLIER_RATE = 0.05
# MXNF4's weight dtype: 4-bit indices into a table of 16 int6 entries.
MXNF4_WEIGHT = parse_dtype("lut4_to_int6")
# What a calibration and the quantizer record on a sparse GEMM, which a
# hand-built graph lacks: the outlier rate on the quantize and its GEMM,
# and the stored dtypes of the GEMM's inliers (int6), its weight's codes
# (MXNF4's 4-bit indices) and the table they index (int6 entries), which
# decide whether the matrix unit takes them.
OUTLIER_META = (
    ("quantize_mx_outlier", "outlier_rate", OUTLIER_RATE),
    ("linear_mx", "outlier_rate", OUTLIER_RATE),
    ("linear_mx", "dtype", "int6", 0),
    ("linear_mx", "dtype", f"int{MXNF4_WEIGHT.index_bits}", 1),
    ("linear_mx", "dtype", MXNF4_WEIGHT.entry.name, "weight_code"),
)


class MxNf4Weight(torch.nn.Module):
    """A ``[features, contraction]`` weight as an MXNF4 conversion stores it
    (``convert_pt2e``): random 4-bit indices into MXNF4's lookup table
    (``code``, NormalFloat's 16 levels snapped to int6), held as floats,
    and a scale of one per block of ``block`` along the contraction.

    Args:
        features: N.
        contraction: K.
        block: The MX block.
    """

    def __init__(self, features, contraction, block):
        super().__init__()
        entries = 2**MXNF4_WEIGHT.index_bits
        codes = torch.randint(0, entries, (features, contraction))
        self.register_buffer("codes", codes.to(BF16))
        self.register_buffer(
            "scale", torch.ones(features, contraction // block, dtype=BF16)
        )
        _, table = quantize_to_nf(
            torch.zeros(1),
            MXNF4_WEIGHT.index_bits,
            grid=MXNF4_WEIGHT.entry.levels(torch.device("cpu")),
        )
        self.register_buffer("code", table.to(BF16))
        self.block = block

    def linear(self, inliers, scale, data, indices, indptr):
        """``linear_mx`` of the MX ``inliers`` (``scale`` their block
        scales) by this weight, corrected by the outlier CSR ``data``,
        ``indices``, ``indptr``."""
        return torch.ops.quantized_ops.linear_mx(
            inliers,
            self.codes,
            None,
            input_scale=scale,
            weight_scale=self.scale,
            block_size=self.block,
            weight_code=self.code,
            A_data=data,
            A_indices=indices,
            A_indptr=indptr,
        )


class SparseGemm(torch.nn.Module):
    """Category 2 with an SpMM-corrected GEMM anchor: ``epilogue(q,
    linear_mx(quantize_mx_outlier(x)), *side)``, the outliers the GEMM's
    CSR operand, in MX blocks of ``block``.

    Args:
        contraction: K.
        features: N.
        block: The MX block.
        epilogue: The ops on the product and the side inputs, or ``None``.
    """

    def __init__(self, contraction, features, block, epilogue=None):
        super().__init__()
        self.block = block
        self.epilogue = epilogue
        self.q = QuantOps(features)
        self.register_buffer(
            "codebook",
            torch.arange(-OUTLIER_CODES // 2, OUTLIER_CODES // 2).float(),
        )
        self.weight = MxNf4Weight(features, contraction, block)

    def forward(self, x, *side):
        data, indices, indptr, scale, inliers = (
            torch.ops.quantized_ops.quantize_mx_outlier(
                x,
                self.codebook,
                [-1],
                self.block,
                OUTLIER_QUANT_MAX,
                threshold=OUTLIER_THRESHOLD,
                max_pct=OUTLIER_SHARE,
            )
        )
        y = self.weight.linear(inliers, scale, data, indices, indptr)
        if self.epilogue is None:
            return y
        return self.epilogue(self.q, y, *side)


class Conv(torch.nn.Module):
    """Category 2 with a conv anchor: ``epilogue(q, conv(prologue(q, x)),
    *side)``, NCHW in eager.

    Args:
        channels: Input channels.
        features: Output channels.
        kernel_size: The window side.
        stride: The stride.
        prologue: The ops on ``x``, or ``None``.
        epilogue: The ops on the conv's result and the side inputs, or
            ``None``.
    """

    def __init__(
        self,
        channels,
        features,
        kernel_size,
        stride=1,
        prologue=None,
        epilogue=None,
    ):
        super().__init__()
        self.conv = torch.nn.Conv2d(
            channels,
            features,
            kernel_size,
            stride=stride,
            padding=kernel_size // 2,
        )
        self.prologue = prologue
        self.epilogue = epilogue
        self.q = QuantOps(features)

    def forward(self, x, *side):
        if self.prologue is not None:
            x = self.prologue(self.q, x)
        y = self.conv(x)
        if self.epilogue is None:
            return y
        return self.epilogue(self.q, y, *side)


class Linears(torch.nn.Module):
    """Category 4: several linears and the ops around them, ``body(q,
    linears, *inputs)``.

    Args:
        shapes: ``(contraction, features)`` of each linear.
        body: The graph, given the linears in order.
    """

    def __init__(self, shapes, body):
        super().__init__()
        self.linears = torch.nn.ModuleList(
            torch.nn.Linear(k, n, bias=False) for k, n in shapes
        )
        self.body = body
        self.q = QuantOps(shapes[0][1])

    def forward(self, *inputs):
        return self.body(self.q, list(self.linears), *inputs)


def bf16(*shape, low=None):
    """A random bf16 tensor of ``shape``; with ``low``, uniform in ``[low,
    1)`` (a positive divisor) instead of normal."""
    if low is None:
        return torch.randn(*shape, dtype=BF16)
    return (torch.rand(*shape) * (1 - low) + low).to(BF16)


def codes(*shape):
    """Random int8 codes of ``shape``, held in bf16 as the compiler's
    quantized tensors are."""
    return torch.randint(-8, 8, shape).to(BF16)


def mask(*shape):
    """A random boolean mask of ``shape``."""
    return torch.rand(*shape) > 0.5


def heads(y, count):
    """``y [b, s, h*d]`` split into ``count`` heads: ``[b, h, s, d]``."""
    b, s, width = y.shape
    return y.view(b, s, count, width // count).transpose(1, 2)


@dataclass(frozen=True)
class Case:
    """One pattern test: a template with ops plugged in, under a scheme.

    Attributes:
        id: The test id: ``R<rule>: <ops plugged in>``.
        model: Builds the eager module.
        inputs: Builds its inputs.
        scheme: The ``SCHEMES`` key.
        kwargs: Further ``run_pattern`` arguments.
        expect: What ``fusion_record.assert_pattern`` checks beyond its
            defaults (``merged``, ``refused``).
    """

    id: str
    model: Callable
    inputs: Callable
    scheme: str = "BF"
    kwargs: dict = field(default_factory=dict)
    expect: dict = field(default_factory=dict)

    @property
    def test_id(self):
        """``id`` as a pytest id ``-k`` can select: runs of anything but
        letters, digits and dots as one ``_``."""
        return re.sub(r"[^\w.]+", "_", self.id).strip("_")

    def run(self, output_dir):
        """Seeds torch and compiles the case (``run_pattern``)."""
        torch.manual_seed(0)
        model = self.model()
        return run_pattern(
            model, self.inputs(), self.scheme, output_dir, **self.kwargs
        )
