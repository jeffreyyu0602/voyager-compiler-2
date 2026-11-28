"""Shared setup for the kernel-fusion tests.

The tiny hardware config, the tiny models, the helpers that read a pass
list or a grouped graph, the end-to-end compile every value check runs, and
a walker over the emitted ``voyager`` IR.
"""

import dataclasses
import json
import operator
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from google.protobuf import text_format
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils._pytree import tree_flatten

import voyager_compiler
from voyager_compiler import (
    DerivedQuantizationSpec,
    QuantizationConfig,
    QuantizationSpec,
    convert_pt2e,
    derive_bias_qparams_fn,
    export_model,
    get_default_quantizer,
    prepare_pt2e,
)
from voyager_compiler.codegen import fuse_kernels, voyager_ir_pb2
from voyager_compiler.codegen.bufferize import kernel_check
from voyager_compiler.codegen.fusion.kernel_fusion import (
    DEFAULT_BENCHMARK_FUSION,
)
from voyager_compiler.codegen.tiling import (
    CannotFuse,
    GridTiling,
    Loop,
    MappingPoint,
    Window,
    build_tiler,
)
from voyager_compiler.quantization import CodebookDtype, type_gemm_results
from voyager_compiler.shape_prop import constant_value
from voyager_compiler.hardware_config import (
    DEFAULT_DRAM_ACCESS_LATENCY_NS,
    DEFAULT_DRAM_BANDWIDTH_GBS,
    AcceleratorConfig,
    float_accumulator,
    integer_accumulation,
)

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
# The same Voyager in its FP32 build, whose units compute float32.
FP32_CONFIG = dataclasses.replace(
    CONFIG,
    vector_unit_dtype=torch.float32,
    accumulation_dtype="float32",
    matrix_input_dtypes=("float32", *TEST_MATRIX_INPUTS),
)

BF16 = torch.bfloat16

# The tiny Voyager as the MXNF4 build sets it (``run_ci.py``'s MXNF4
# flags): half the scratchpad in 16 banks, a double-buffered accumulation
# buffer and a reducer half as wide as the vector pipeline.
CONFIG_NF4 = dataclasses.replace(
    CONFIG,
    scratchpad_size=SCRATCHPAD_BYTES // 2,
    scratchpad_banks=16,
    double_buffered_accum_buffer=True,
    reducer_lanes=CONFIG.vector_lanes // 2,
)
# The NF4 Voyager as wide as MXNF4's 64-element blocks, run_ci's MXNF4
# array: the vector unit makes one MX scale per array row.
NF4_WIDTH = 64
CONFIG_NF4_WIDE = dataclasses.replace(
    CONFIG_NF4,
    pe_array_size=(NF4_WIDTH, NF4_WIDTH),
    vector_lanes=NF4_WIDTH,
    matrix_vector_lanes=NF4_WIDTH,
    reducer_lanes=NF4_WIDTH // 2,
    accumulator_lanes=NF4_WIDTH,
)
# The tiny Voyager with a double-buffered scratchpad: every kernel input and
# output takes two slots, so a kernel's stores trail its compute by a step.
CONFIG_DB = dataclasses.replace(CONFIG, double_buffered_l2=True)

# The layouts ``run_ci.py`` lowers every Voyager command with.
CI_LAYOUT = dict(tensor_layout="nhwc", gemm_layout="xc,ck->xk")

# The quantization schemes of ``run_ci.py``, as the spec string every
# activation and weight operand takes.
INT8 = "int8,qs=per_tensor_symmetric"
MXINT8 = "int8,qs=microscaling,bs=16,pot=1"
MXNF4 = "lut4_to_int6,qs=microscaling,bs=64,scale=fp8_e5m3"
E4M3 = "fp8_e4m3"
P8_1 = "posit8_1"

# The tiny GEMM every matrix test uses: 8 rows, a contraction (K) of 64 and
# 32 output features (N).
ROWS, CONTRACTION, FEATURES = 8, 64, 32

# Calibration runs of a PT2E-prepared model: a per-tensor scale is set from
# the amaxes seen before a run, so the second run quantizes with one.
CALIBRATION_RUNS = 2

# Grouped-query attention over a KIVI cache: 2 cached heads serve 8 query
# heads, each of 32 channels, over 64 tokens.
KV_HEADS, QUERY_HEADS, TOKENS, KIVI_HEAD_SIZE = 2, 8, 64, 32
# Output features that share one scale of a group-wise dequantize.
DEQUANTIZE_BLOCK = 16
# How many values a 2-bit KIVI code takes.
KIVI_CODES = 4


def lower(
    model, example_args, config=CONFIG, keep_fp32=False, **transform_options
):
    """``model`` exported, its matrix-unit GEMMs' results typed as the
    build's matrix unit outputs them (``type_gemm_results``, the model's
    dtype the vector unit's, as ``compile_model.py`` defaults it), and run
    through ``transform()``, which does no fusion.

    Args:
        model: The eager module, already in the dtype it computes in.
        example_args: Its example inputs; only their shapes are read.
        config: The accelerator the graph is lowered for.
        keep_fp32: Keep the model's float32 ops float32, as
            ``compile_model.py`` does without ``--remove_fp32_casts``.
        **transform_options: Layout options a backend needs.

    Returns:
        The lowered ``GraphModule``.
    """
    graph_module = export_model(model, example_args)
    type_gemm_results(
        graph_module,
        float_accumulator(config.matrix_output_dtype()),
        config.vector_unit_dtype,
    )
    voyager_compiler.transform(
        graph_module,
        example_args,
        config=config,
        keep_fp32=keep_fp32,
        model_dtype=config.vector_unit_dtype,
        **transform_options,
    )
    return graph_module


def ci_quantizer(scheme, first_layer):
    """The quantizer ``compile_model.py`` builds for an image model under
    ``scheme``: every GEMM and conv operand takes ``scheme``, but under a
    microscaling scheme the module ``first_layer`` (resnet's ``conv1``,
    vit's patch embedding) reads a per-tensor activation and weight of the
    scheme's element dtype, its bias derived from their scales
    (``scripts/models/torchvision_models.py``, ``scripts/models/vit.py``).

    Args:
        scheme: The spec string of every activation and weight operand.
        first_layer: The name pattern of the module quantized per tensor,
            as ``set_module_name`` takes it.
    """
    quantizer = get_default_quantizer(input_activation=scheme, weight=scheme)
    if "microscaling" not in scheme:
        return quantizer
    dtype = scheme.split(",")[0]
    # A lookup table's layer takes its entry dtype.
    if (codebook := CodebookDtype.parse(dtype)) is not None:
        dtype = None if codebook.entry is None else codebook.entry.name
    per_tensor = QuantizationSpec.from_str(f"{dtype},qs=per_tensor_symmetric")
    bias = DerivedQuantizationSpec(
        derived_from=None,
        derive_qparams_fn=derive_bias_qparams_fn,
        dtype=None,
    )
    quantizer.set_module_name(
        first_layer, QuantizationConfig(per_tensor, None, per_tensor, bias)
    )
    return quantizer


def quantized_and_lowered(
    model, example_args, spec, config=CONFIG, **transform_options
):
    """``model`` quantized through the repo's PT2E flow, then run through
    ``transform()``.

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
        The lowered ``GraphModule``.
    """
    accumulation = integer_accumulation(config.accumulation_dtype)
    quantizer = (
        get_default_quantizer(
            input_activation=spec, weight=spec, bias=accumulation
        )
        if isinstance(spec, str)
        else spec
    )
    graph_module = prepare_pt2e(model, quantizer, example_args)
    for _ in range(CALIBRATION_RUNS):
        graph_module(*example_args)
    convert_pt2e(graph_module, config.matrix_output_dtype())
    type_gemm_results(
        graph_module,
        float_accumulator(config.matrix_output_dtype()),
        config.vector_unit_dtype,
    )
    voyager_compiler.transform(
        graph_module,
        example_args,
        config=config,
        keep_fp32=False,
        model_dtype=config.vector_unit_dtype,
        **transform_options,
    )
    return graph_module


def views_in(graph_module):
    """The ``aten.view`` nodes of ``graph_module`` and of every graph it
    holds (a ``cond`` branch, a loop body)."""
    return [
        node
        for module in graph_module.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.view.default
        )
    ]


def node_named(graph_module, name):
    """The top-level node of ``graph_module`` called ``name``."""
    for node in graph_module.graph.nodes:
        if node.name == name:
            return node
    pytest.fail(f"the lowered graph has no node named {name}")


def op_name(node):
    """The short name of a ``call_function`` node's op: ``matmul`` for
    ``quantized_ops.matmul.default``, ``add`` for ``aten.add.Tensor``."""
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return node.target.__name__
    return schema.name.split("::")[-1]


def op_names(graph):
    """The short name of each op in ``graph``, in order.  A ``getitem``
    picking one result of a multi-output op is left out."""
    return [
        op_name(node)
        for node in graph.nodes
        if node.op == "call_function" and node.target is not operator.getitem
    ]


def tiling_is_refused(tiler, kernel, tiling):
    """Whether ``kernel`` cannot be cut as ``tiling``.

    A tiling is refused two ways: ``make_passes(tiling)`` raises
    ``CannotFuse``, or ``fit`` returns ``None``.  Either counts.
    """
    try:
        tiler.model.select_instructions(kernel)(tiling)
        placement = tiler.model.prepare(kernel).fit(tiling)
    except CannotFuse:
        return True
    return placement is None


def describe(passes):
    """Each pass as ``(guards, op names, units)``: the columns of a
    written-out pass list that need no buffer name.  A guard is ``(dim,
    value, cond_fn)`` with ``cond_fn`` one of ``operator.eq``,
    ``operator.gt`` and ``operator.lt``."""
    return [
        (
            tuple(tuple(guard) for guard in p.guards),
            op_names(p.graph),
            tuple(p.units),
        )
        for p in passes
    ]


def buffer_of(spec_entry):
    """The buffer an ``in_specs`` / ``out_specs`` entry names: the spec
    itself, or the spec a ``Window`` is cut from."""
    if isinstance(spec_entry, Window):
        return spec_entry.spec
    return spec_entry


def buffers_of_kind(spec_entries, spec_class):
    """The buffers among ``spec_entries`` that are instances of
    ``spec_class`` (``InputSpec``, ``OutputSpec`` or ``ScratchSpec``),
    windows resolved to their buffer.  A whole operand (an ``int``) is none
    of them."""
    return [
        buffer_of(entry)
        for entry in spec_entries
        if isinstance(buffer_of(entry), spec_class)
    ]


def grid_passes(tiler, node, tile_sizes, grid):
    """The pass list of a vector kernel ``node`` cut as ``GridTiling(
    tile_sizes, grid)``: ``select_instructions(node)(tiling)``."""
    make_passes = tiler.model.select_instructions(node)
    return make_passes(GridTiling(tuple(tile_sizes), tuple(grid)))


def _loop_split(tile_extent, tile_count):
    """One loop of a mapping as ``(blocking, partitioning)``,
    each ``(L0, L1, L2, L3)``, for a tile of ``tile_extent`` cut
    ``tile_count`` times at DRAM (L3).

    Up to one array side of the tile is spread across the array (the L0
    partitioning) and the rest iterates in the L1 buffers, so the tile
    extent is ``tile_extent`` at L1 and L2 and the total
    ``tile_extent * tile_count`` at L3.
    """
    on_array = min(tile_extent, PE_ARRAY_SIDE)
    blocking = (1, tile_extent // on_array, 1, tile_count)
    partitioning = (on_array, 1, 1, 1)
    return blocking, partitioning


def gemm_mapping(row_tiling, feature_tiling, contraction_tiling):
    """A hand-built ``MappingPoint`` for a GEMM, the tiling a
    GEMM's ``make_passes`` takes.

    Each argument is ``(tile extent, tile count)``.  The reduction (K) is
    innermost at L3, then N, then the rows, so the grid reads ``(M, N, K)``.
    How a tile splits below L3 is this helper's choice; a pass list depends
    on the tile extents and the L3 grid only.

    Args:
        row_tiling: The rows (``OX``).
        feature_tiling: The output features N (``OC``).
        contraction_tiling: The contraction K (``IC``).
    """
    unused = (1, 1, 1, 1)
    blockings = [unused] * len(Loop)
    partitionings = [unused] * len(Loop)
    for loop, loop_tiling in (
        (Loop.OX, row_tiling),
        (Loop.OC, feature_tiling),
        (Loop.IC, contraction_tiling),
    ):
        blockings[loop], partitionings[loop] = _loop_split(*loop_tiling)
    # A loop is ranked from the innermost (0); a loop with nothing to
    # iterate carries the ``NUM - 1`` sentinel.
    not_ranked = (len(Loop) - 1,) * 4
    orders = [not_ranked] * len(Loop)
    orders[Loop.IC] = (0,) * 4
    orders[Loop.OC] = (1,) * 4
    orders[Loop.OX] = (2,) * 4
    return MappingPoint(orders, blockings, partitionings)


def gemm_passes(tiler, node, k_rounds=1, n_tiles=1):
    """The pass list of the tiny GEMM kernel ``node`` with its contraction
    of 64 cut into ``k_rounds`` and its 32 features into ``n_tiles``."""
    mapping = gemm_mapping(
        (ROWS, 1),
        (FEATURES // n_tiles, n_tiles),
        (CONTRACTION // k_rounds, k_rounds),
    )
    return tiler.model.select_instructions(node)(mapping)


def fuse(graph_module, tiler, **options):
    """``fuse_kernels(graph_module, tiler)``: groups in place and returns
    the record ``groups.txt`` is written from."""
    return fuse_kernels(graph_module, tiler, **options)


# What every refusal of a value a vector pass cannot fetch where it is kept
# names (``passes._FETCH_LIMIT``).
FETCH_LIMIT = "only fetch stream 0 slices"


def refusals_naming(record, phrase):
    """The refused merges of ``record`` (``fuse``'s) whose reason names
    ``phrase``: ``(first, second, check, reason)`` each."""
    return [
        entry
        for entry in record.rejected + record.not_built
        if phrase in entry[3]
    ]


def kernels(graph_module):
    """The top-level kernels of a grouped graph, in graph order: every node
    ``fuse_kernels`` gave a ``tile_result``."""
    return [
        node for node in graph_module.graph.nodes if "tile_result" in node.meta
    ]


def kernel_ops(graph_module, kernel):
    """The compute-op nodes ``kernel`` holds: itself for a bare op, else
    the ops of the ``call_module``'s flat submodule."""
    if kernel.op != "call_module":
        return [kernel]
    submodule = graph_module.get_submodule(kernel.target)
    return [
        node
        for node in submodule.graph.nodes
        if node.op == "call_function" and node.target is not operator.getitem
    ]


def kernel_members(graph_module, kernel):
    """The node names of the compute ops ``kernel`` holds."""
    return [node.name for node in kernel_ops(graph_module, kernel)]


def kernel_holding(graph_module, member_name):
    """The top-level kernel of a grouped ``graph_module`` that holds the op
    called ``member_name``."""
    for node in graph_module.graph.nodes:
        if node.op not in ("call_function", "call_module"):
            continue
        if member_name in kernel_members(graph_module, node):
            return node
    pytest.fail(f"no kernel of the grouped graph holds {member_name}")


def share_a_kernel(graph_module, *member_names):
    """Whether one kernel of a grouped ``graph_module`` holds every op of
    ``member_names``."""
    holders = {kernel_holding(graph_module, name).name for name in member_names}
    return len(holders) == 1


def merged_kernel(graph_module, tiler, *member_names):
    """The one kernel ``fuse_kernels`` forms from ``member_names``; the test
    fails when they do not all land in one ``call_module``."""
    fuse(graph_module, tiler)
    kernel = kernel_holding(graph_module, member_names[0])
    members = kernel_members(graph_module, kernel)
    assert kernel.op == "call_module", f"{member_names[0]} stayed a bare op"
    missing = [name for name in member_names if name not in members]
    assert not missing, f"{missing} did not join the group {members}"
    return kernel


def bf16_input(*shape):
    """A random bf16 example input of ``shape``."""
    return torch.randn(*shape, dtype=BF16)


class MatMul(torch.nn.Module):
    """``tail(matmul(prologue(x), w))`` on the tiny GEMM: ``x`` is
    ``[8, 64]`` and ``w`` ``[64, 32]``.  ``prologue`` and ``tail`` are
    callables of one tensor; ``None`` leaves the stage out."""

    def __init__(self, tail=None, prologue=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(CONTRACTION, FEATURES))
        self.tail = tail
        self.prologue = prologue

    def forward(self, x):
        if self.prologue is not None:
            x = self.prologue(x)
        product = torch.matmul(x, self.w)
        return product if self.tail is None else self.tail(product)


class MatMulResidual(torch.nn.Module):
    """``matmul(x, w) + residual``: a GEMM with a second tensor added to
    its result."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(CONTRACTION, FEATURES))

    def forward(self, x, residual):
        return torch.matmul(x, self.w) + residual


class Chain(torch.nn.Module):
    """A model that is one callable of its inputs, so a test can spell a
    small op chain inline."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *inputs):
        return self.function(*inputs)


def lowered_matmul(tail=None, prologue=None):
    """The tiny ``MatMul`` lowered, in bf16.  Its nodes are ``matmul``, then
    one node per op of the tail and prologue under torch's own names."""
    model = MatMul(tail, prologue).to(BF16)
    return lower(model, (bf16_input(ROWS, CONTRACTION),))


def lowered_chain(function, *shapes):
    """``Chain(function)`` lowered on bf16 inputs of ``shapes``."""
    args = tuple(bf16_input(*shape) for shape in shapes)
    return lower(Chain(function).to(BF16), args)


def voyager_tiler():
    """A ``Tiler`` for the tiny Voyager; its ``model`` carries the backend
    hooks."""
    return build_tiler(CONFIG)


def accumulating_fp32(config):
    """``config`` with GEMMs accumulating in float32."""
    return dataclasses.replace(config, accumulation_dtype="float32")


def rotary(x, cos, sin):
    """Llama's rotary embedding of ``x``: ``x * cos + rotate_half(x) * sin``
    with ``rotate_half(x) = cat(-x[half:], x[:half])``."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def swiglu(gate_weight, up_weight):
    """``silu(gate(x)) * up(x)`` over two given ``[features, contraction]``
    weights: two sibling linears whose results combine elementwise."""

    def function(x):
        return F.silu(F.linear(x, gate_weight)) * F.linear(x, up_weight)

    return function


def repeat_heads(cached):
    """The GQA repeat of a cached ``[1, 2, ...]`` tensor to 8 heads:
    ``unsqueeze -> expand -> reshape``, as Llama spells it."""
    shape = cached.shape
    return (
        cached.unsqueeze(2)
        .expand(1, KV_HEADS, QUERY_HEADS // KV_HEADS, *shape[2:])
        .reshape(1, QUERY_HEADS, *shape[2:])
    )


def kivi_attention(query, key_codes, key_scale, key_zero, probs, *value):
    """``query @ Kᵀ`` and ``probs @ V``, K and V decoded group-wise from a
    repeated cache: K's scale is per channel over a block of tokens, V's
    per token over a block of channels, so each is one scale per position
    along the reduction shared by a block of output features."""
    value_codes, value_scale, value_zero = value
    dequantize = torch.ops.quantized_ops.dequantize
    key = dequantize(
        repeat_heads(key_codes),
        repeat_heads(key_scale),
        repeat_heads(key_zero),
        [2],
        DEQUANTIZE_BLOCK,
    )
    value = dequantize(
        repeat_heads(value_codes),
        repeat_heads(value_scale),
        repeat_heads(value_zero),
        [3],
        DEQUANTIZE_BLOCK,
    )
    scores = torch.matmul(query, key.transpose(-1, -2))
    return scores, torch.matmul(probs, value)


def kivi_attention_args(query_rows):
    """Inputs of ``kivi_attention`` for ``query_rows`` query rows per head:
    the query, K's codes, scales and zero points, the probabilities, then
    V's codes, scales and zero points.  Codes and zero points are integers
    held in bf16."""

    def codes(*shape):
        return torch.randint(0, KIVI_CODES, shape).to(BF16)

    key_blocks = TOKENS // DEQUANTIZE_BLOCK
    value_blocks = KIVI_HEAD_SIZE // DEQUANTIZE_BLOCK
    return (
        bf16_input(1, QUERY_HEADS, query_rows, KIVI_HEAD_SIZE),
        codes(1, KV_HEADS, TOKENS, KIVI_HEAD_SIZE),
        bf16_input(1, KV_HEADS, key_blocks, KIVI_HEAD_SIZE),
        codes(1, KV_HEADS, key_blocks, KIVI_HEAD_SIZE),
        bf16_input(1, QUERY_HEADS, query_rows, TOKENS),
        codes(1, KV_HEADS, TOKENS, KIVI_HEAD_SIZE),
        bf16_input(1, KV_HEADS, TOKENS, value_blocks),
        codes(1, KV_HEADS, TOKENS, value_blocks),
    )


def compiled_with_record(model, args, tiler, tmp_path, dump_tensors=False):
    """``model`` lowered, grouped and compiled into ``tmp_path``.

    Args:
        model: The eager module, already in the dtype it computes in.
        args: Its inputs.
        tiler: The ``Tiler`` the grouping searches with.
        tmp_path: The compile's output directory.
        dump_tensors: Whether the compile dumps the tensors, and so runs
            the program under the race check.

    Returns:
        ``(record, grouped, passes, reference, values)``: the grouping's
        record (``fuse``), each kernel's members and pass list by its name,
        and the ungrouped and built graphs' results as tuples.
    """
    with torch.no_grad():
        graph_module = lower(model, args)
        reference = graph_module(*args)
        record = fuse(graph_module, tiler)
        grouped = {
            kernel.name: kernel_members(graph_module, kernel)
            for kernel in kernels(graph_module)
        }
        passes = {
            kernel.name: kernel.meta["tile_result"].passes
            for kernel in kernels(graph_module)
        }
        voyager_compiler.compile(
            graph_module,
            args,
            config=CONFIG,
            output_dir=str(tmp_path),
            dump_tensors=dump_tensors,
        )
        values = graph_module(*args)
    if isinstance(reference, torch.Tensor):
        reference, values = (reference,), (values,)
    return record, grouped, passes, reference, values


def read_program(output_dir):
    """The ``model.txt`` a compile wrote into ``output_dir``, as an IR
    ``Model``."""
    text = (output_dir / "model.txt").read_text()
    return text_format.Parse(text, voyager_ir_pb2.Model())


def nested_regions(op):
    """The regions nested in IR ``op``: a loop's body (and a while loop's
    condition), a cond's branches, a commit's body."""
    kind = op.WhichOneof("op_type")
    if kind == "loop":
        loop_type = op.loop.WhichOneof("loop_type")
        loop = getattr(op.loop, loop_type)
        if loop_type == "while_loop":
            return [loop.condition, loop.body]
        return [loop.body]
    if kind == "cond":
        return [op.cond.true_region, op.cond.false_region]
    if kind == "async":
        return [getattr(op, "async").body]
    return []


def walk_ops(ops, preceding=(), commit=None):
    """Each IR op of ``ops`` at any depth, as ``(op, preceding, commit)``.

    Args:
        ops: The ops of a region, or a ``Model``'s top-level ops.
        preceding: The ops the CPU issues before ``ops`` in the same trip
            of their innermost loop.
        commit: The ``AsyncOp`` ``ops`` run in, or ``None``.

    Yields:
        Each op with the ops the CPU issues before it in the same trip of
        its innermost loop (its earlier siblings, and those of each
        enclosing op up to that loop's body) and the innermost commit it
        runs in, or ``None``.
    """
    for index, op in enumerate(ops):
        before = preceding + tuple(ops[:index])
        yield op, before, commit
        kind = op.WhichOneof("op_type")
        inner_preceding = () if kind == "loop" else before
        inner_commit = getattr(op, "async") if kind == "async" else commit
        for region in nested_regions(op):
            yield from walk_ops(region.ops, inner_preceding, inner_commit)


# The seed every end-to-end test starts from, so its random inputs and
# weights are the same on every run.
SEED = 0


@pytest.fixture(autouse=True)
def seeded():
    """Seeds torch before each test of a module that imports it."""
    torch.manual_seed(SEED)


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


def _as_tuple(results):
    """A graph's results as a flat tuple of tensors."""
    if isinstance(results, torch.Tensor):
        return (results,)
    flat = []
    for result in results:
        flat.extend(_as_tuple(result) if result is not None else [])
    return tuple(flat)


def install_deferred_constants(graph_module):
    """Computes the constants ``transform()`` deferred to ``compile()``, as
    ``compile()`` does before it emits, so the uncompiled graph runs on real
    values rather than fake ones."""
    for module in graph_module.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.find_nodes(op="get_attr"):
                constant_value(module, node)


def _snapshot(module):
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


def _identical(first, second):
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
        if name in snapshot and not _identical(buffer, snapshot[name])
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
    assert result.passed, f"{what} otherwise: {result.describe()}"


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
            initial = _snapshot(model)
            expected = _as_tuple(model(*_cloned(inputs)))
            _restore(model, initial)
        if scheme is None:
            graph_module = lower(model, inputs, config, **transform_options)
        else:
            graph_module = quantized_and_lowered(
                model, inputs, scheme, config, **transform_options
            )
    return compile_lowered_and_read(
        graph_module,
        inputs,
        config=config,
        output_dir=output_dir,
        benchmark_fusion=benchmark_fusion,
        meta=meta,
        expected=expected,
        compile_options=compile_options,
    )


def compile_lowered_and_read(
    graph_module,
    inputs,
    kwargs=None,
    *,
    config,
    output_dir,
    benchmark_fusion=DEFAULT_BENCHMARK_FUSION,
    meta=(),
    expected=None,
    check_writes=True,
    exempt_writes=(),
    compile_options=None,
):
    """``compile()`` of ``graph_module``, a graph ``transform()`` lowered,
    with its results and in-place writes checked against the uncompiled
    graph's and the files it wrote read back (``compile_and_read``, which
    lowers an eager module and calls it).

    Args:
        graph_module: The lowered graph, compiled in place.
        inputs: Its positional inputs.
        kwargs: Its keyword inputs; ``None`` for none.
        config: The accelerator it was lowered for.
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
    with torch.no_grad():
        install_deferred_constants(graph_module)
        flat_inputs, _ = tree_flatten((inputs, kwargs))
        grading = kernel_check.output_grading(graph_module, flat_inputs)
        initial = _snapshot(graph_module)
        reference_inputs = _cloned(inputs)
        reference = _as_tuple(graph_module(*reference_inputs, **kwargs))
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
        voyager_compiler.compile(
            graph_module,
            inputs,
            kwargs or None,
            config=config,
            output_dir=str(output_dir),
            dump_tensors=False,
            benchmark_fusion=benchmark_fusion,
            **compile_options,
        )
        compiled_inputs = _cloned(inputs)
        values = _as_tuple(graph_module(*compiled_inputs, **kwargs))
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


def assert_graded_outputs(grading, expected, built):
    """Each of ``built`` passes the ``--debug`` check's rule against its
    ``expected`` (``kernel_check.grade_outputs``)."""
    assert len(expected) == len(built)
    grades = kernel_check.grade_outputs(grading, expected, built)
    failing = [
        f"result {index}: {grade.describe()}"
        for index, grade in enumerate(grades)
        if not grade.passed
    ]
    assert not failing, "\n".join(failing)


def grouping(compiled):
    """Each kernel's ops, in program order: ``kernels.json``'s ``ops``."""
    return [kernel["ops"] for kernel in compiled.kernels]


def kernel_of(compiled, op):
    """The ``kernels.json`` kernel holding the op named ``op``."""
    for kernel in compiled.kernels:
        if op in kernel["ops"]:
            return kernel
    pytest.fail(f"no kernel holds {op}: {grouping(compiled)}")


def same_kernel(compiled, *ops):
    """Whether one kernel holds every op of ``ops``."""
    return len({kernel_of(compiled, op)["name"] for op in ops}) == 1


def pass_rows(kernel):
    """Each pass of a ``kernels.json`` kernel as ``(units, runs_when,
    count, ops)``."""
    return [
        (p["units"], p["runs_when"], p["count"], p["ops"])
        for p in kernel["passes"]
    ]


def refusals(compiled, check=None, phrase=""):
    """The refusals ``kernels.json`` lists, each once: ``check`` (any when
    ``None``) and a ``detail`` naming ``phrase``."""
    seen, found = set(), []
    for kernel in compiled.kernels:
        for entry in kernel["refusals"]:
            key = tuple(entry.values())
            if key in seen:
                continue
            seen.add(key)
            if check is not None and entry["check"] != check:
                continue
            if phrase in entry["detail"]:
                found.append(entry)
    return found


def _messages(message):
    """``message`` and every message nested in it, depth first."""
    yield message
    for field, value in message.ListFields():
        if field.type != field.TYPE_MESSAGE:
            continue
        values = value if field.label == field.LABEL_REPEATED else [value]
        if field.message_type.GetOptions().map_entry:
            values = [entry for entry in value.values()]
            if values and not hasattr(values[0], "ListFields"):
                continue
        for item in values:
            yield from _messages(item)


def dram_dtypes(program):
    """The stored dtype of every DRAM ``TensorBox`` ``program`` declares or
    references, by name."""
    dram = voyager_ir_pb2.MemoryLevel.Value("MEMORY_LEVEL_DRAM")
    return {
        message.node: message.dtype
        for message in _messages(program)
        if message.DESCRIPTOR.name == "TensorBox"
        and message.HasField("memory")
        and message.memory.level == dram
    }


def dram_boxes(program):
    """The names of every DRAM ``TensorBox`` ``program`` declares or
    references."""
    return set(dram_dtypes(program))


def window_loads(program):
    """The DMAs of ``program`` that copy a DRAM tensor into a window of an
    on-chip buffer, a part of its tile: ``(source, buffer, offsets,
    sizes)`` of each, the window in the tile's dims (a slot pick leading
    them is left out)."""
    dram = voyager_ir_pb2.MemoryLevel.Value("MEMORY_LEVEL_DRAM")
    found = []
    for op, _, _ in walk_ops(program.ops):
        if op.WhichOneof("op_type") != "prim":
            continue
        if op.prim.target != "voyager::async_load":
            continue
        source = op.prim.kwargs["src"].tensor_box
        target = op.prim.kwargs["dst"].tensor_box
        if source.box.memory.level != dram or not target.sizes:
            continue
        rank = len(target.box.shape)
        sizes = tuple(target.sizes)[-rank:]
        if sizes == tuple(target.box.shape):
            continue
        offsets = tuple(o.int_value for o in target.offsets)[-rank:]
        found.append((source.box.node, target.box.node, offsets, sizes))
    return found


def compute_ops(program):
    """The ops of ``program`` that run on the accelerator, in program
    order, as ``(name, kind)``: ``fused`` for a merged kernel's op list,
    else the prim's unit (``op``).  Control logic (``cpu``) is left out."""
    found = []
    for op, _, _ in walk_ops(program.ops):
        kind = op.WhichOneof("op_type")
        if kind == "fused":
            found.append((op.name, "fused"))
        elif kind == "prim" and op.prim.op != "cpu":
            found.append((op.name, op.prim.op))
    return found
