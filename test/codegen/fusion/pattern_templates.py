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

Opt-in stages, off unless a test calls them:

- ``run_split_cache_decode``: one decode step over a KIVI split KV cache
  (2-bit main chunks and a full-precision residual), lowered as
  ``test_program_e2e.py``'s KIVI builds lower their decode, so the
  compiler builds its own cache fold (a ``cond`` writing a completed
  chunk back into the main cache).
- ``check_emitted_dma`` (a ``run_pattern`` argument): after the compile,
  each kernel's DRAM bytes as ``model.txt``'s DMAs move them, its control
  code run, must be the estimator's (``assert_emitted_dma``); a mismatch
  fails naming the kernel and both figures.
- ``fixed_prices`` (a ``run_pattern`` argument): fusion prices each kernel
  named, by its ops, at a given ``(cycles, DRAM bytes)`` instead of its
  tile search's (``prices_fixed``), so a priced compile's merge rule can
  be tested at its tolerance end to end.  A name ``+<move>`` in a
  kernel's key prices it only while it holds that view or data move, so a
  test can price a load's or a store's take of the move.
- ``forced_plan`` (a ``run_pattern`` argument): fusion builds a hand-given
  grouping, each kernel a list of op names of the graph it receives (an op
  listed in two kernels is copied into both), each kernel tiled by its own
  search (``forced_kernels``); ``plan_outcome`` reads what was built, its
  numerics, cycles and DRAM bytes, for a best-plan test to price every
  plan of a small graph.
"""

import importlib.util
import json
import math
import operator
import re
from collections import ChainMap
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional
from unittest import mock

import torch

from voyager_compiler import (
    Program,
    QuantizationConfig,
    QuantizationSpec,
    Stage,
    get_default_quantizer,
    split_kv_cache,
)
from voyager_compiler import pipeline
from voyager_compiler.codegen.bufferize import kernel_check
from voyager_compiler.codegen.fusion import kernel_fusion
from voyager_compiler.codegen.fusion.kernel_fusion import STACKED_LINEARS_META
from voyager_compiler.codegen import voyager_ir_pb2
from voyager_compiler.codegen.node_info import (
    commutes_with_views,
    dtype_byte_size,
    is_kernel_node,
    kernel_inputs,
)
from voyager_compiler.codegen.transform.rewrites import (
    replace_conv2d_with_im2col,
)
from voyager_compiler.codegen.fusion.replay import (
    DECISIONS_VERSION,
    RecordedKernel,
    load_decisions,
    member_index,
    program_decisions,
)
from voyager_compiler.codegen.tiling import (
    GridTiling,
    InputSpec,
    MappingPoint,
    Window,
    search_tiling,
)
from voyager_compiler.hardware_config import (
    AcceleratorConfig,
    integer_accumulation,
)
from voyager_compiler.program import GRADIENT
from voyager_compiler.quantization import TRAINING, parse_dtype
from voyager_compiler.quantization.dtypes import quantize_to_nf
from voyager_compiler.shape_prop import set_node_value

from fusion_common import (
    CALIBRATION_RUNS,
    STAGE,
    as_tuple,
    assert_costs_agree,
    held_values,
    identical,
    install_deferred_constants,
    read_program,
)
from kernel_costs import KERNEL_ROWS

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
# The decisions file a recording compile writes into its output folder:
# the name the CI's ``--check baseline`` reads (test/models/voyager.py).
DECISIONS_FILE = "decisions.json"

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
    ``-pad``, can walk a tensor dim of ``extent`` elements padded by ``pad``
    on both sides: the last tile starts inside the padded dim, and a tile is
    no longer than the padded dim, but a ``padded`` load's, whose fill may run
    past the dim's end by more than ``pad`` (a pad on the high side only).
    A strided conv's tiles may stop short of the end."""
    last_start = (blocks - 1) * stride - pad
    return last_start < extent + pad and (padded or tile <= extent + 2 * pad)


def _load_of(spec, source, grid):
    """``spec``, an ``InputSpec``, as a ``Load`` of ``source``, the kernel
    input node it is cut from.

    The spec's dims follow the kernel's view of the input.  A spec that says
    which elements its load reads states its extent: a padded load's
    ``bounds``, else the run it reads (``region``, the whole input without
    one) through the ``permutation`` it lands it in, both naming dims of the
    shape the load views the input as (``source_shape``); a load landing a
    tile its spec names regrouped is read from the landed spec
    (``InputSpec.landed``).  Otherwise the extent is the input's shape or
    its last two dims swapped.  The tiles
    must walk the extent (``_fits``).  A buffer of another rank than its
    input is laid out by the kernel (an outlier CSR, cut per K slice): its
    extent is its tiles' whole walk.

    Raises:
        ValueError: Neither orientation of the input's shape, of the
            spec's rank, matches the spec's tiles.
    """
    if spec.landed is not None:
        # The load lands a tile its spec names regrouped; the landed spec
        # describes the load.
        return _load_of(spec.landed, source, grid)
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
    # A dim whose block index wraps (``InputSpec.wrap``) walks that many.
    blocks = [
        count if wraps is None else min(count, wraps)
        for count, wraps in zip(blocks, spec.wrap or (None,) * rank)
    ]
    shape = tuple(tensor.shape)
    stated = None
    if spec.bounds is not None:
        stated = tuple(spec.bounds)
    elif spec.region is not None or spec.permutation is not None:
        # ``region`` and ``permutation`` name dims of the shape the load
        # views the input as (``source_shape``), the input's own without one.
        viewed = shape if spec.source_shape is None else spec.source_shape
        run = tuple(viewed) if spec.region is None else tuple(spec.region[1])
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
    check_graph_order=False,
    record_decisions=False,
    replay_decisions=None,
    check_emitted_dma=False,
    fixed_prices=None,
    forced_plan=None,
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
        check_graph_order: Lint the graph after each rewrite fusion
            commits (``graph_order_checked``).
        record_decisions: Write the compile's kernels to
            ``output_dir / DECISIONS_FILE`` (``recorded_decisions``).
        replay_decisions: A decisions file whose kernels fusion takes
            instead of its own, as ``--replay_decisions`` does.
        check_emitted_dma: Fail unless each kernel's DMA bytes in
            ``model.txt`` are the estimator's (``assert_emitted_dma``).
        fixed_prices: ``{op names: (cycles, DRAM bytes)}``: the price
            fusion takes for each kernel named instead of its tile
            search's (``prices_fixed``); ``None`` for none.
        forced_plan: The kernels fusion builds, each a list of op names of
            the graph it receives, every kernel tiled by its own search
            (``forced_kernels``); ``PlanOutcome.builds`` says whether the
            compile built them.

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
    return compile_pattern(
        program,
        STAGE,
        scheme,
        output_dir,
        compile_options,
        check_graph_order=check_graph_order,
        record_decisions=record_decisions,
        replay_decisions=replay_decisions,
        check_emitted_dma=check_emitted_dma,
        fixed_prices=fixed_prices,
        forced_plan=forced_plan,
    )


# A float32 training build (the CI's ``*_training_float32`` entries):
# GEMMs accumulate and the vector unit computes in float32, and the
# model's float32 casts are kept.
FLOAT32_TRAINING = dict(
    accumulation_dtype="float32", vector_unit_dtype=torch.float32
)


def run_training_step(
    model, batch, scheme, output_dir, *, float32=False, compile_options=None
):
    """``model``'s training step (forward, loss and backward, gradients
    written in place) quantized under ``scheme``'s training specs
    (``TRAINING_SPECS``) and compiled end to end as ``compile_model.py
    --stage training`` does; the gradient program's ``PatternRun``.

    A bf16 scheme is given a quantizer with no specs, as the CI's bf16
    training entries are: the training flow annotates every export with
    the quantizer it is given.

    Args:
        model: The eager module in bf16; its ``forward`` returns the loss.
        batch: Its inputs, also its calibration data.
        scheme: The ``SCHEMES`` key: ``BF`` or a ``TRAINING_SPECS`` key.
        output_dir: Where ``compile()`` writes.
        float32: Build for ``FLOAT32_TRAINING`` and keep the model's
            float32 casts (no ``--remove_fp32_casts``).
        compile_options: Further ``compile()`` options; they override
            ``NO_PRICING``.
    """
    config = accelerator(
        SCHEMES[scheme],
        matrix_input_dtypes=(
            SCHEMES[scheme].matrix_inputs
            + TRAINING_MATRIX_INPUTS.get(scheme, ())
        ),
        **(FLOAT32_TRAINING if float32 else {}),
    )
    if scheme in TRAINING_SPECS:
        activation, error = TRAINING_SPECS[scheme]
        quantizer = get_default_quantizer(
            input_activation=activation, weight=activation, error=error
        )
    else:
        quantizer = get_default_quantizer()
    model = model.to(BF16).train()
    program = Program(
        model, quantizer, {}, training=Stage(model, batch), config=config
    )
    program.calibrate([[(TRAINING, batch, {})]] * CALIBRATION_RUNS)
    program.convert(optimizer=torch.optim.AdamW)
    with torch.no_grad():
        program.transform(keep_fp32=float32, **CI_LAYOUT)
    return compile_pattern(
        program, GRADIENT, scheme, output_dir, compile_options
    )


def _tiling_record(tiling):
    """``tiling`` as a decisions file states it (``replay.py``): a matrix
    ``MappingPoint``, a ``GridTiling`` or an attention tiling, which a
    replay does not take."""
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


def recorded_decisions(grouped, keys, stage):
    """The decisions file (``replay.py``'s format, version
    ``DECISIONS_VERSION``) of ``grouped``, a module fusion has grouped:
    each kernel of its own graph (a replay takes no ``cond`` branch's) by
    its name, its members by their ``(scope, target, index)`` in the graph
    fusion received (``keys``, by name) and its tiling.  An op fusion made
    (a copy, a stacked linear, an op moved out of a kernel) names no op of
    that graph and is left out, and so is a kernel of such ops alone."""
    kernels = []
    for node in grouped.graph.nodes:
        if "tile_result" not in node.meta:
            continue
        if node.op == "call_module":
            members = node.meta["submodule"].graph.nodes
        else:
            members = [node]
        recorded = [
            dict(zip(("scope", "target", "index"), keys[member.name]))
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
    return {
        "version": DECISIONS_VERSION,
        "programs": [{"name": stage, "kernels": kernels}],
    }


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


def _linted(rewrite, graph_of):
    """``rewrite`` followed by a lint of the graph ``graph_of`` names from
    its arguments: a node read before it is defined fails the test at the
    rewrite that left it so."""

    def checked(*args, **kwargs):
        result = rewrite(*args, **kwargs)
        graph_of(*args, **kwargs).lint()
        return result

    return checked


@contextmanager
def graph_order_checked():
    """Lint the model's graph after each rewrite fusion commits to it: a
    kernel's commit step, once its call is inserted and the readers standing
    ahead of it are moved behind it (``_Grouping._move_early_readers``), and
    a shared store take (``_Grouping._take_shared``).  ``fuse_kernels``
    lints only once at its end, after later rewrites may have put back an
    order an earlier one broke."""
    grouping = kernel_fusion._Grouping
    step = _linted(
        grouping._move_early_readers,
        lambda self, *args, **kwargs: self.model.graph,
    )
    take = _linted(
        grouping._take_shared, lambda self, *args, **kwargs: self.model.graph
    )
    with (
        mock.patch.object(grouping, "_move_early_readers", step),
        mock.patch.object(grouping, "_take_shared", take),
    ):
        yield


# Marks a name in a ``fixed_prices`` key as a view or data move the kernel
# holds (``prices_fixed``).
HELD_MOVE_PREFIX = "+"


@contextmanager
def prices_fixed(prices):
    """Fusion prices each kernel named in ``prices`` at the price given
    there instead of its tile search's.

    Every decision fusion makes reads a kernel's price from its search
    (``_Grouping.search``): the merge rule (``pick``) compares a merged
    kernel with the kernels it takes apart, and the options of a choice
    sum the kernels they leave.  The patch keeps each kernel's search and
    tiling and replaces only the ``Cost``'s latency and DRAM bytes, so the
    compile still builds, emits and runs every kernel, and a test sets the
    prices ``pick`` compares end to end.  Only fusion's decisions read the
    fixed prices: the kernels it keeps are stamped by fusion's final
    search, so ``kernels.json``'s predictions and the estimator are the
    cost model's.

    Args:
        prices: ``{op names: (cycles, DRAM bytes)}``: a kernel is named by
            the graph ops it holds (``_Kernel.names``), in any order, a bare
            op by its own name.  A name ``+<move>`` (``HELD_MOVE_PREFIX``)
            makes the key match only while the kernel holds that view or
            data move (a take into its load or store); the key naming the
            most such moves wins.

    Raises:
        ValueError: A kernel ``prices`` names was never priced, so a test
            would check a decision its prices did not reach.
    """
    fixed = {}
    for names, price in prices.items():
        ops = frozenset(n for n in names if not n.startswith(HELD_MOVE_PREFIX))
        moves = frozenset(
            n.removeprefix(HELD_MOVE_PREFIX)
            for n in names
            if n.startswith(HELD_MOVE_PREFIX)
        )
        fixed[ops, moves] = price
    grouping = kernel_fusion._Grouping
    real_search = grouping.search
    priced = set()

    def key_of(kernel):
        """The key of ``fixed`` pricing ``kernel``, or ``None``."""
        held = {node.name for node in kernel.nodes}
        keys = [
            (ops, moves)
            for ops, moves in fixed
            if ops == frozenset(kernel.names) and moves <= held
        ]
        return max(keys, key=lambda key: len(key[1]), default=None)

    def search(self, kernel):
        result = real_search(self, kernel)
        key = key_of(kernel)
        if result is None or key is None:
            return result
        priced.add(key)
        latency, dram_bytes = fixed[key]
        cost = replace(result.cost, latency=latency, dram_bytes=dram_bytes)
        kernel.result = replace(result, cost=cost)
        return kernel.result

    with mock.patch.object(grouping, "search", search):
        yield
    unpriced = [
        sorted(ops) + sorted(HELD_MOVE_PREFIX + m for m in moves)
        for ops, moves in fixed
        if (ops, moves) not in priced
    ]
    if unpriced:
        raise ValueError(f"fusion never priced the kernels {unpriced}")


def compile_pattern(
    program,
    stage,
    scheme,
    output_dir,
    compile_options=None,
    check_graph_order=False,
    record_decisions=False,
    replay_decisions=None,
    check_emitted_dma=False,
    fixed_prices=None,
    forced_plan=None,
):
    """Stage ``stage`` of ``program``, a transformed ``Program``, compiled
    end to end (``Program.compile``) on its example's positional inputs,
    and what the compile decided read back.

    The uncompiled and the compiled graph each run from the same buffer
    values on copies of ``inputs``.  Their results are compared together
    with every input and buffer the uncompiled run writes in place (a
    training step's gradients, a delayed scaling's amax history).  Each
    kernel's price must be what the estimator counts (``assert_costs_agree``).

    Args:
        program: The ``Program``, its stage compiled in place.
        stage: The stage's name.
        scheme: The ``SCHEMES`` key it was lowered under.
        output_dir: Where ``compile()`` writes.
        compile_options: Further ``compile()`` options; they override
            ``NO_PRICING``.
        check_graph_order: Lint the graph after each rewrite fusion
            commits (``graph_order_checked``).
        record_decisions: Write the compile's kernels to
            ``output_dir / DECISIONS_FILE`` (``recorded_decisions``).
        replay_decisions: A decisions file whose kernels fusion takes
            instead of its own, read as ``--replay_decisions`` reads it
            (``load_decisions``, ``program_decisions``).
        check_emitted_dma: Fail unless each kernel's DMA bytes in
            ``model.txt`` are the estimator's (``assert_emitted_dma``).
        fixed_prices: ``{op names: (cycles, DRAM bytes)}``: the price
            fusion takes for each kernel named instead of its tile
            search's (``prices_fixed``); ``None`` for none.
        forced_plan: The kernels fusion builds instead of its own, each a
            list of op names of the graph it receives, replayed with every
            kernel tiled by its own search (``forced_kernels``,
            ``searched_forced_tilings``); an op several kernels list is
            copied into each.  A kernel the replay cannot take falls back
            to fusion's choice, its reason in ``record.replay``.

    Returns:
        The ``PatternRun``.
    """
    output_dir = Path(output_dir)
    compile_options = {**NO_PRICING, **(compile_options or {})}
    if replay_decisions is not None:
        decisions = load_decisions(replay_decisions)
        replayed = program_decisions(decisions, stage, [stage])
        compile_options["replay"] = {stage: replayed}
    config = program.config
    graph_module = program.graphs[stage]
    inputs = program.stages[stage].args
    captured = {}
    real_fuse = pipeline.fuse_kernels

    def recording_fuse(model, tiler, *args, **kwargs):
        captured["graph"] = view_of(model)
        mark_origins(model)
        keys = {}
        if record_decisions:
            nodes = (n for n in model.graph.nodes if n.op == "call_function")
            keys = {n.name: key for key, n in member_index(nodes).items()}
        if forced_plan is not None:
            benchmark_fusion, stored, _ = args
            args = (
                benchmark_fusion,
                stored,
                forced_kernels(model, forced_plan),
            )
        captured["record"] = real_fuse(model, tiler, *args, **kwargs)
        if record_decisions:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / DECISIONS_FILE).write_text(
                json.dumps(recorded_decisions(model, keys, stage), indent=1)
            )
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
        order_check = (
            graph_order_checked() if check_graph_order else nullcontext()
        )
        price_fix = (
            nullcontext()
            if fixed_prices is None
            else prices_fixed(fixed_prices)
        )
        searched = (
            searched_forced_tilings()
            if forced_plan is not None
            else nullcontext()
        )
        with (
            mock.patch.object(pipeline, "fuse_kernels", recording_fuse),
            order_check,
            price_fix,
            searched,
        ):
            program.compile(
                {stage: str(output_dir)},
                dump_tensors=False,
                report=SimpleNamespace(
                    path=None,
                    record_events=True,
                    kernel_rows=(str(output_dir / KERNEL_ROWS), stage),
                ),
                **compile_options,
            )
        values, compiled_inputs, compiled_state = _run_on_copies(
            graph_module, inputs
        )
        schedule = graph_module.meta["schedule"]
    reference += tuple(reference_inputs[i] for i in written_inputs)
    reference += tuple(reference_state[name] for name in written_buffers)
    values += tuple(compiled_inputs[i] for i in written_inputs)
    values += tuple(compiled_state[name] for name in written_buffers)
    kernels = json.loads((output_dir / "kernels.json").read_text())
    run = PatternRun(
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
            for row in schedule.rows
        },
        schedule=schedule,
        reference=reference,
        values=values,
        output_dir=output_dir,
        grading=grading,
    )
    assert_costs_agree(output_dir)
    if check_emitted_dma:
        assert_emitted_dma(run)
    return run


# A KIVI decode's matrix unit inputs, as the CI's llama_mp decode sets them
# (``test/models/voyager.py``'s ``_A_INT6_INPUTS``): MXNF4's elements and
# int6, which the main cache's re-encode and its query are quantized to;
# the residual's unquantized products run as vector-unit dot products.
KIVI_MATRIX_INPUTS = ("lut4_to_int6", "int6")
# Positions per chunk of a split cache: one KIVI group along the sequence
# (``quantization_configs.KIVI_BLOCK_SIZE``).
KIVI_RESIDUAL_LENGTH = 64
# Where the language-modeling example keeps the KIVI quantizer settings,
# from the source tree's root.
KIVI_CONFIGS = Path("examples", "language_modeling", "quantization_configs.py")


def _kivi_configs():
    """The example's ``quantization_configs`` module, loaded from the
    source tree of the ``voyager_compiler`` under test."""
    root = Path(pipeline.__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "quantization_configs", root / KIVI_CONFIGS
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lower_split_cache_decode(model, inputs, config, residual_length):
    """``model``, one decode step, as the one stage (``STAGE``) of a
    ``Program`` lowered as a KIVI decode under MXNF4
    (``test_program_e2e.py``'s ``build`` for a ``kivi`` case): each KV cache
    split into completed chunks and a residual of ``residual_length``
    positions (``split_kv_cache``), the main caches quantized to KIVI's
    2-bit groups (``annotate_kivi_cache``), the attention matmuls
    configured for them (``set_kivi_attention_qconfig``), then calibrated,
    converted and transformed with the CI's layouts.

    Args:
        model: The eager module in bf16.  It writes each cache buffer in
            place (``index_copy_`` along the positions) and reads it in
            its attention matmuls, which run inside a submodule named
            ``self_attn``, where the KIVI quantizer settings find them.
        inputs: Its inputs, also its calibration data.
        config: The accelerator.
        residual_length: Positions per chunk; the caches' length is a
            multiple of it.

    Returns:
        The transformed ``Program``.
    """
    kivi = _kivi_configs()
    quantizer = quantizer_for(SCHEMES["NF4"])

    def rewrite(graph_module, _):
        split_kv_cache(graph_module, residual_length, 0)
        kivi.set_kivi_attention_qconfig(quantizer)
        kivi.annotate_kivi_cache(graph_module)

    with torch.no_grad():
        program = Program(
            model,
            quantizer,
            {STAGE: Stage(model, inputs)},
            rewrite=rewrite,
            config=config,
        )
        program.calibrate([[(STAGE, inputs, {})]] * CALIBRATION_RUNS)
        program.convert()
        program.transform(keep_fp32=False, **CI_LAYOUT)
    return program


def run_split_cache_decode(
    model,
    inputs,
    output_dir,
    *,
    residual_length=KIVI_RESIDUAL_LENGTH,
    compile_options=None,
    check_graph_order=False,
):
    """Opt-in stage: ``model``, one decode step over a KIVI split KV cache,
    lowered (``lower_split_cache_decode``) on the MXNF4 build whose matrix
    unit also takes int6 (``KIVI_MATRIX_INPUTS``), compiled end to end
    (``compile_pattern``) and read back.  Its transform turns each split
    cache's chunk rewrite into a cache fold, a ``cond`` that stores the
    completed chunk into the main cache, which fusion then places behind
    the cache's last reader.  The numerics check runs the step at the
    position ``inputs`` give and compares the caches it writes too.

    Args:
        model: The eager module (``lower_split_cache_decode``).
        inputs: Its inputs: the step's tensors and its position.
        output_dir: Where ``compile()`` writes.
        residual_length: Positions per chunk.
        compile_options: Further ``compile()`` options.
        check_graph_order: Lint the graph after each rewrite fusion
            commits (``graph_order_checked``).

    Returns:
        The ``PatternRun``.
    """
    config = accelerator(SCHEMES["NF4"], matrix_input_dtypes=KIVI_MATRIX_INPUTS)
    model = model.to(BF16).requires_grad_(False)
    program = lower_split_cache_decode(model, inputs, config, residual_length)
    return compile_pattern(
        program,
        STAGE,
        "NF4",
        output_dir,
        compile_options,
        check_graph_order=check_graph_order,
    )


# ---------------------------------------------------------------------------
# Option ``check_emitted_dma``: each kernel's DRAM bytes as model.txt's DMAs
# move them, against the estimator's.
# ---------------------------------------------------------------------------

# The IR's copies between DRAM and on-chip memory, by target: whether each
# reads DRAM (a load) or writes it (a store).
DMA_READS_DRAM = {"voyager::async_load": True, "voyager::async_store": False}
# The scalar ops of the IR's control code (``op: "cpu"``) that take two
# operands, by target, an ``aten::`` prefix aside.
SCALAR_OPS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "mod": operator.mod,
    "floordiv": operator.floordiv,
    "eq": operator.eq,
    "ne": operator.ne,
    "ge": operator.ge,
    "gt": operator.gt,
    "lt": operator.lt,
    "le": operator.le,
    "and_": operator.and_,
    "or_": operator.or_,
}


class _Unknown:
    """A scalar the control code reads off a tensor (a CSR's fill), which
    the walk of ``emitted_dma_bytes`` does not hold."""


UNKNOWN = _Unknown()


def _scalar(value, scope):
    """The value of IR ``ScalarValue`` ``value``: a literal, or the scalar
    ``scope`` binds its node name to."""
    kind = value.WhichOneof("value")
    if kind == "node":
        if value.node not in scope:
            raise ValueError(f"model.txt reads {value.node} before it is set")
        return scope[value.node]
    if kind is None:
        raise ValueError("model.txt holds a scalar with no value")
    return getattr(value, kind)


def _argument(argument, scope):
    """An IR ``Argument``'s scalar value or list of them; ``UNKNOWN`` for a
    tensor, which the control code's scalar ops do not compute on."""
    kind = argument.WhichOneof("arg_type")
    if kind == "scalar":
        return _scalar(argument.scalar, scope)
    if kind == "scalar_list":
        return [_scalar(v, scope) for v in argument.scalar_list.values]
    return UNKNOWN


def _known(value, what):
    """``value``, which ``what`` needs to be computed.

    Raises:
        NotImplementedError: ``value`` is read off a tensor.
    """
    if value is UNKNOWN or (
        isinstance(value, list) and any(v is UNKNOWN for v in value)
    ):
        raise NotImplementedError(f"{what} depends on a tensor's contents")
    return value


def _scalar_results(prim, scope, count):
    """The ``count`` scalar results of control-code op ``prim``: ``UNKNOWN``
    for each when an operand is read off a tensor or the op is not one the
    walk computes."""
    kwargs = {key: _argument(arg, scope) for key, arg in prim.kwargs.items()}
    args = [_argument(arg, scope) for arg in prim.args]
    target = prim.target.removeprefix("aten::")
    if target == "voyager::delinearize_index":
        linear, basis = kwargs["linear"], kwargs["basis"]
        if linear is UNKNOWN:
            return [UNKNOWN] * count
        strides = [math.prod(basis[d + 1 :]) for d in range(len(basis))]
        return [linear // s % n for s, n in zip(strides, basis)]
    if target == "sym_ite":
        chosen = kwargs["b"]
        if chosen is UNKNOWN:
            return [UNKNOWN]
        return [kwargs["t"] if chosen else kwargs["f"]]
    operands = args or [
        kwargs.get("input", kwargs.get("self")),
        kwargs.get("other"),
    ]
    if (
        target not in SCALAR_OPS
        or len(operands) != 2
        or any(o is None or o is UNKNOWN for o in operands)
    ):
        return [UNKNOWN] * count
    return [SCALAR_OPS[target](*operands)]


def _dma_bytes(prim, scope):
    """``(reads DRAM, bytes)`` of copy ``prim``: the DRAM elements its block
    covers, at the DRAM buffer's dtype.  The block is the on-chip tile read
    back through the copy's ``permutation``; a padded load reads only the
    part inside its source, and a ``count`` cuts the block to its leading
    run (``bufferize.ops.copy_block``).

    Raises:
        ValueError: Neither side of the copy is DRAM.
    """
    reads = DMA_READS_DRAM[prim.target]
    kwargs = prim.kwargs
    dram, tile = (
        (kwargs["src"], kwargs["dst"])
        if reads
        else (kwargs["dst"], kwargs["src"])
    )
    dram, tile = dram.tensor_box, tile.tensor_box
    if dram.box.memory.level != voyager_ir_pb2.MEMORY_LEVEL_DRAM:
        raise ValueError(f"{prim.name} moves no DRAM buffer")
    tile_shape = list(tile.output_shape or tile.box.shape)
    block = list(tile_shape)
    if "permutation" in kwargs:
        order = _argument(kwargs["permutation"], scope)
        for tile_dim, dram_dim in enumerate(order):
            block[dram_dim] = tile_shape[tile_dim]
    if "padding" in kwargs:
        what = f"{prim.name}'s padded block"
        offsets = _known(_argument(kwargs["offsets"], scope), what)
        padding = _known(_argument(kwargs["padding"], scope), what)
        extents = dram.output_shape or dram.box.shape
        block = [
            min(max(first + size, 0), extent) - min(max(first, 0), extent)
            for first, size, extent in zip(
                (o - p for o, p in zip(offsets, padding)), block, extents
            )
        ]
    elif "count" in kwargs:
        count = _known(
            _argument(kwargs["count"], scope), f"{prim.name}'s count"
        )
        block = [min(size, c) for size, c in zip(block, count)]
    elements = math.prod(block)
    return reads, math.ceil(elements * dtype_byte_size(dram.box.dtype))


def _run_region(region, scope, counts):
    """Run the ops of IR ``Region`` ``region`` in ``scope``, their copies'
    bytes added to ``counts``; return its yielded values."""
    for op in region.ops:
        _run_op(op, scope, counts)
    return [_scalar(value, scope) for value in region.yields]


def _bind(op, values, scope):
    """Bind each result name of IR op ``op`` to its value of ``values``."""
    for output, value in zip(op.outputs, values):
        scope[output.name] = value


def _run_op(op, scope, counts):
    """Run IR ``Operation`` ``op``: its control code's scalars into
    ``scope``, the bytes of each copy it issues added to ``counts``,
    ``[bytes read, bytes written]``.

    Raises:
        NotImplementedError: A loop bound or a branch taken depends on a
            tensor's contents, or ``op`` is a ``while_loop``.
    """
    kind = op.WhichOneof("op_type")
    if kind == "prim":
        prim = op.prim
        if prim.target in DMA_READS_DRAM:
            reads, n_bytes = _dma_bytes(prim, scope)
            counts[0 if reads else 1] += n_bytes
            return
        scalars = [
            output
            for output in op.outputs
            if output.WhichOneof("result_type") == "scalar"
        ]
        if scalars:
            _bind(op, _scalar_results(prim, scope, len(scalars)), scope)
    elif kind == "loop":
        if op.loop.WhichOneof("loop_type") != "for_loop":
            raise NotImplementedError(f"{op.name}: a while_loop")
        loop = op.loop.for_loop
        bounds = [
            _known(_scalar(value, scope), f"{op.name}'s bounds")
            for value in (loop.start, loop.end, loop.step)
        ]
        carried = [_scalar(arg.initial, scope) for arg in loop.iter_args]
        for index in range(*bounds):
            body = scope.new_child({loop.iv: index})
            body.update(
                (arg.name, value) for arg, value in zip(loop.iter_args, carried)
            )
            carried = _run_region(loop.body, body, counts)
        _bind(op, carried, scope)
    elif kind == "cond":
        taken = _known(_scalar(op.cond.predicate, scope), f"{op.name}'s branch")
        region = op.cond.true_region if taken else op.cond.false_region
        _bind(op, _run_region(region, scope.new_child(), counts), scope)
    elif kind == "async":
        _run_region(getattr(op, "async").body, scope.new_child(), counts)


def _computes_on_dram(op):
    """Is top-level IR op ``op`` an op the CPU computes on DRAM tensors (a
    ``sin``, a ``where`` no unit runs): a prim outside the ``voyager``
    library writing a DRAM tensor?"""
    return (
        op.WhichOneof("op_type") == "prim"
        and not op.prim.target.startswith("voyager::")
        and any(
            output.WhichOneof("result_type") == "tensor_box"
            and output.tensor_box.memory.level
            == voyager_ir_pb2.MEMORY_LEVEL_DRAM
            for output in op.outputs
        )
    )


def emitted_dma_bytes(output_dir):
    """Each kernel's DRAM ``[bytes read, bytes written]`` as the
    ``model.txt`` in ``output_dir`` moves them, by name: its control code
    run (loops, branches, index arithmetic) and the bytes of every
    ``async_load`` and ``async_store`` it issues summed.  A copy is
    charged to the ``layers.txt`` layer whose range holds its top-level op
    (every layer listed, at zero bytes when it copies nothing), or to that
    op's own name outside every layer, as the estimator names a kernel.  A
    layer the CPU computes on DRAM tensors and that issues no copy
    (``_computes_on_dram``) moves its bytes without a DMA and is left
    out.

    Raises:
        NotImplementedError: A loop bound, a branch taken or a copy's block
            depends on a tensor's contents (a CSR's fill).
    """
    output_dir = Path(output_dir)
    program = read_program(output_dir)
    position = {op.name: index for index, op in enumerate(program.ops)}
    kernel_of = {}
    moved = {}
    for row in (output_dir / "layers.txt").read_text().splitlines():
        name, start, end = row.split()[:3]
        moved[name] = [0, 0]
        for index in range(position[start], position[end] + 1):
            kernel_of[program.ops[index].name] = name
    scope = ChainMap()
    host_run = set()
    for op in program.ops:
        kernel = kernel_of.get(op.name, op.name)
        if _computes_on_dram(op):
            host_run.add(kernel)
        counts = moved.setdefault(kernel, [0, 0])
        _run_op(op, scope, counts)
    return {
        kernel: tuple(counts)
        for kernel, counts in moved.items()
        if any(counts)
        or (kernel in kernel_of.values() and kernel not in host_run)
    }


def assert_emitted_dma(run):
    """Each kernel's DRAM bytes read and written, as ``run``'s ``model.txt``
    moves them (``emitted_dma_bytes``), are what the estimator counts
    (``run.traffic``); a kernel the estimator lists no row for counts zero.
    The estimator's rows of host work on DRAM tensors (a copy between
    kernels, an op the CPU computes), which moves data without a DMA, are
    not compared.

    Raises:
        AssertionError: Naming each kernel whose figures differ, with both.
    """
    failures = [
        f"{kernel}: model.txt's DMAs read {moved[0]} and write {moved[1]} "
        f"bytes; the estimator counts {estimated[0]} and {estimated[1]}"
        for kernel, moved in emitted_dma_bytes(run.output_dir).items()
        if moved != (estimated := tuple(run.traffic.get(kernel, (0, 0))))
    ]
    assert not failures, "\n".join(failures)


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
    ("quantize_mx_outlier", "dtype", (None, None, None, None, "int6")),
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


# ---------------------------------------------------------------------------
# Option ``forced_plan``: fusion builds a hand-given grouping, each kernel
# tiled by its own search.
# ---------------------------------------------------------------------------

# The tiling of a kernel a forced plan names (``forced_kernels``): none, so
# the tile search tiles it as it tiles any kernel fusion forms
# (``searched_forced_tilings``).
SEARCHED_TILING = {"kind": "search"}


def forced_kernels(model, plan):
    """The kernels ``plan`` forces on ``model``, the graph fusion receives,
    as a replay's records (``RecordedKernel``) tiled by the search
    (``SEARCHED_TILING``).

    ``plan`` lists each kernel's ops by name.  An op several kernels list
    is computed in each, as fusion copies a pointwise producer into its
    readers: the first kernel keeps the op, and each later one reads a copy
    of its own, placed right behind the op in ``model``.  A cat a kernel
    reads and computes no piece of is recorded in it, so the replay takes
    it as fusion's cat round first offers a cat, to the kernel reading it
    (``_cat_reads``); a pinned kernel takes no cat afterwards.

    Raises:
        NotImplementedError: A kernel lists an op it reads only through
            another node (a view, a ``getitem``), which is not copied.
    """
    graph = model.graph
    nodes = {node.name: node for node in graph.nodes}
    placed = set()
    kernels = []
    for names in plan:
        members = [nodes[name] for name in names]
        for position, node in enumerate(members):
            if node.name not in placed:
                placed.add(node.name)
                continue
            readers = [m for m in members if node in m.all_input_nodes]
            if not readers:
                raise NotImplementedError(
                    f"forced plan: {node.name} is listed in {names}, which "
                    "reads it only through another node"
                )
            with graph.inserting_after(node):
                copy = graph.node_copy(node)
            set_node_value(copy, node.value)
            for reader in readers:
                reader.replace_input_with(node, copy)
            members[position] = copy
        kernels.append(members + _cat_reads(members))
    calls = (n for n in graph.nodes if n.op == "call_function")
    keys = {node: key for key, node in member_index(calls).items()}
    return [
        RecordedKernel(
            f"forced_{number}", [keys[n] for n in members], SEARCHED_TILING
        )
        for number, members in enumerate(kernels)
    ]


def _connector_sources(node):
    """The nodes ``node`` reads, looked through the connectors ahead of
    them (views, data moves, cats, ``getitem``) to the compute ops and graph
    inputs they start at, with the connectors on the way."""
    sources, connectors = set(), set()
    pending = list(node.all_input_nodes)
    while pending:
        source = pending.pop()
        if source.op != "call_function" or is_kernel_node(source):
            sources.add(source)
        elif source not in connectors:
            connectors.add(source)
            pending += source.all_input_nodes
    return sources, connectors


def _cat_reads(members):
    """The cats kernel ``members`` reads through connectors and computes no
    piece of."""
    cats = []
    for member in members:
        _, connectors = _connector_sources(member)
        for cat in connectors:
            pieces, _ = _connector_sources(cat)
            if (
                cat.target is torch.ops.aten.cat.default
                and cat not in cats
                and not pieces & set(members)
            ):
                cats.append(cat)
    return cats


@contextmanager
def searched_forced_tilings():
    """Let the replay take a kernel whose record names ``SEARCHED_TILING``
    and tile it by the search: the replay reads that record's tiling as the
    marker, and pricing the marker runs the tile search (``search_tiling``)
    on the kernel's trial and again on the committed kernel, as fusion's
    own search does.  Every other record replays as recorded."""
    recorded, priced = kernel_fusion.recorded_tiling, kernel_fusion.price_tiling

    def recorded_or_searched(record):
        if record.tiling is SEARCHED_TILING:
            return SEARCHED_TILING, None
        return recorded(record)

    def priced_or_searched(node, tiler, tiling):
        if tiling is SEARCHED_TILING:
            return search_tiling(node, tiler, tiler.model.prepare(node))
        return priced(node, tiler, tiling)

    with (
        mock.patch.object(
            kernel_fusion, "recorded_tiling", recorded_or_searched
        ),
        mock.patch.object(kernel_fusion, "price_tiling", priced_or_searched),
    ):
        yield


@dataclass(frozen=True)
class PlanOutcome:
    """What a compile of a grouping built, as a best-plan test scores it.

    Attributes:
        kernels: Each kernel built, as the sorted names of the ops of the
            graph fusion received it holds, a copy named by the op it
            copies; in program order.
        fallbacks: ``(kernel, reason)`` per forced kernel the replay did
            not take; empty for an unforced compile.
        numerics: Each result the compiled graph computes otherwise than
            the uncompiled one, graded as ``--debug`` grades it.
        cycles: The estimator's total cycles of the built program.
        dram_bytes: The estimator's DRAM bytes read and written.
        predicted_ms: The runtime model's latency summed over the kernels
            (``kernels.json``'s ``pred_ms``), host ops left out.
        predicted_dram_mb: The runtime model's DRAM traffic summed over
            the kernels (``dram_mb``).
    """

    kernels: tuple
    fallbacks: tuple
    numerics: tuple
    cycles: int
    dram_bytes: int
    predicted_ms: float
    predicted_dram_mb: float

    def builds(self, plan):
        """Did the compile build ``plan`` (kernels of op names), kernel for
        kernel, with no forced kernel falling back?  Kernels holding none
        of the plan's ops (a host copy's) are not compared."""
        named = {name for names in plan for name in names}
        built = [
            tuple(name for name in names if name in named)
            for names in self.kernels
        ]
        wanted = sorted(tuple(sorted(names)) for names in plan)
        return not self.fallbacks and sorted(filter(None, built)) == wanted


def plan_outcome(run):
    """The ``PlanOutcome`` of ``run``, a ``PatternRun``."""
    replay = run.record.replay
    grades = kernel_check.grade_outputs(run.grading, run.reference, run.values)
    return PlanOutcome(
        kernels=tuple(
            tuple(sorted(run.copied_from.get(op, op) for op in kernel["ops"]))
            for kernel in run.kernels
        ),
        fallbacks=tuple(replay.fallbacks) if replay is not None else (),
        numerics=tuple(
            f"result {index}: {grade.detail}"
            for index, grade in enumerate(grades)
            if not grade.passed
        ),
        cycles=run.schedule.total_latency,
        dram_bytes=run.schedule.dram_read_bytes + run.schedule.dram_write_bytes,
        predicted_ms=sum(kernel["pred_ms"] or 0 for kernel in run.kernels),
        predicted_dram_mb=sum(kernel["dram_mb"] or 0 for kernel in run.kernels),
    )
