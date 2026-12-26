"""The compiler's per-graph steps, run in place on an exported FX graph.

``transform()`` runs the hardware-lowering passes up to the layout decision
and ``finish_transform()`` the ones after it; ``compile()`` groups and tiles
the kernels, bufferizes them and hands them to the target's output
(``Backend.emit``).  Each leaves the graph executable, so every step
can be checked numerically against the original.  A ``Program``
(``program.py``) runs them over its stages, as one connected program.
"""

import json
import logging
import os

import torch
from torch.fx import GraphModule
from torch.utils._pytree import tree_flatten

from voyager_compiler.codegen import (
    cast_cat_pieces,
    clamp_slice_ends,
    decompose_unsupported_ops,
    deduplicate_nodes,
    drop_contiguous_clones,
    drop_empty_cat_operands,
    eliminate_reshape_with_no_effect,
    flatten_nested_cats,
    fold_constant_generators,
    fold_constant_selects,
    fold_spmm_into_gemms,
    functionalize_buffer_writes,
    fuse_kernels,
    fuse_quantize_dequantize_with_producer,
    gen_compute_graph,
    lower_to_core_aten,
    normalize_attention_operands,
    normalize_conv2d_layout,
    normalize_gemm_weight_layout,
    pad_matrix_op_dimensions,
    pad_vector_op_dimensions,
    permute_ahead_of_repeats,
    read_expands_unexpanded,
    remove_fp32_casts,
    remove_prunable_ops,
    rename_nodes_with_param_names,
    reshape_vector_activations,
    restate_as_strided,
    scalarize_single_elements,
    slice_split_pieces,
    specialize_symbolic_sizes,
    split_token_blocked_caches,
    store_prompt_chunks,
    tabulate_unsupported_ops,
)
from voyager_compiler.codegen.bufferize import NumericsCheck
from voyager_compiler.codegen.fusion.kernel_fusion import (
    DEFAULT_BENCHMARK_FUSION,
    groups_text,
    passes_text,
)
from voyager_compiler.codegen.fusion.kernel_table import (
    kernel_table,
    kernel_table_text,
)
from voyager_compiler.codegen.fusion.replay import (
    DECISIONS_FILE,
    member_keys,
    recorded_kernels,
    write_decisions,
)
from voyager_compiler.codegen.tiling import build_tiler
from voyager_compiler.hardware_config import (
    AcceleratorConfig,
    float_accumulator,
)
from voyager_compiler.ops.layout import (
    CHANNELS_LAST_CONV2D,
    CONV2D_LAYOUTS,
    DEFAULT_CONV2D_LAYOUT,
    DEFAULT_GEMM_LAYOUT,
    GEMM_LAYOUTS,
    GEMV_LAYOUTS,
    GemmLayout,
)
from voyager_compiler.quantization import type_gemm_results
from voyager_compiler.shape_prop import (
    ShapeProp,
    constant_value,
    fake_like,
    kv_cache_buffers,
    written_buffers,
)
from voyager_compiler.timing import print_tally, timed

logger = logging.getLogger(__name__)

# The config of no hardware: no padding, no tiling to a PE array, and no
# units, so no unit dtypes.
NO_HARDWARE = AcceleratorConfig(
    vector_unit_dtype=None,
    accumulation_dtype=None,
    matrix_input_dtypes=None,
    pe_array_size=None,
)


def transform(
    model: torch.fx.GraphModule,
    example_args,
    example_kwargs=None,
    config=None,
    conv2d_layout=DEFAULT_CONV2D_LAYOUT,
    gemm_layout=DEFAULT_GEMM_LAYOUT,
    gemv_layout=DEFAULT_GEMM_LAYOUT,
    keep_fp32=True,
    cache_formats=None,
    host_scalars=True,
    model_dtype=None,
):
    """Lower ``model`` in place through the graph-level passes up to the
    layout decision (``decide_stored_layouts``), which runs over all the
    stages of a ``Program`` before ``finish_transform``.

    The first lowers the graph to Voyager's op set, core ATen plus the kept
    ops (``lower_to_core_aten``).  No op is fused or merged here: grouping
    runs in ``compile()`` (``fuse_kernels``).  The graph returned holds no
    ``aten.view``: the lowering makes each one a ``reshape``, and the passes
    after it regroup with ``reshape``, which no memory layout makes
    illegal; ``compile()`` adds views of its own (a fused group's boundary,
    a builder's tile).

    The passes run on fake copies of the example inputs and read only their
    shapes (see ``shape_prop``).

    Args:
        model: The exported graph, rewritten in place.
        example_args: Example positional inputs.
        example_kwargs: Example keyword inputs; ``None`` for none.
        config: The accelerator's ``AcceleratorConfig``; ``None`` models no
            hardware and skips padding.
        conv2d_layout: The layout of a conv2d as input, weight -> output:
            ``"NCHW,OIHW->NCHW"`` (PyTorch's) or ``"NHWC,HWIO->NHWC"``,
            which stores the feature maps of the convs, the 2-D pools and
            the ops connected to them channels-last (a grouped conv's weight
            stays OIHW).
        gemm_layout: The layout of a matrix-matrix GEMM in einsum form, in
            C (contraction), K (output features) and X (tokens):
            ``"xc,kc->xk"`` (PyTorch's) or ``"xc,ck->xk"`` (the weight
            [contraction, out]).
        gemv_layout: The layout of a matrix-vector GEMM (a single activation
            row): ``"xc,kc->xk"`` or ``"xc,ck->xk"``.
        keep_fp32: ``False`` computes in 16-bit float where the model casts
            up to float32 (``remove_fp32_casts``); a GEMM that narrows to
            16-bit inputs is then typed as convert types one
            (``type_gemm_results``).
        cache_formats: For a prefill graph filling a decode graph's split
            KV caches, the transformed decode graph's
            ``meta["cache_formats"]``: the prefill then stores the prompt's
            whole chunks in the decode's quantized format, into the
            decode's own buffers (``store_prompt_chunks``).  None for any
            other graph.
        host_scalars: Pass a one-element operand as a scalar where its op
            takes one (``scalarize_single_elements``): a constant as an
            immediate, the shift of a constant index vector as a value the
            control processor reads.  False keeps them in device tensors,
            so a GPU step reads nothing back to the host and can replay as
            a CUDA graph.
        model_dtype: The model's dtype (``--model_dtype``), which typing
            the GEMMs ``remove_fp32_casts`` narrows under a float32
            accumulation needs; None when no GEMM is typed.

    Returns:
        ``model``.

    Raises:
        ValueError: ``model`` has an op with no decomposition into Voyager's
            op set, or writes a split cache's residual but no
            ``cache_formats`` say how its chunks are stored.
        NotImplementedError: ``model`` has an ``as_strided`` that reads
            elements no views name (``restate_as_strided``).
    """
    if example_kwargs is None:
        example_kwargs = {}

    if config is None:
        config = NO_HARDWARE

    flatten_args, _ = tree_flatten((example_args, example_kwargs))
    fake_args = [fake_like(arg) for arg in flatten_args]
    ShapeProp(model).propagate(*fake_args)
    specialize_symbolic_sizes(model)
    drop_empty_cat_operands(model)
    # Functionalized first, so the lowering meets no in-place op.
    functionalize_buffer_writes(model)
    lower_to_core_aten(model)
    restate_as_strided(model)
    slice_split_pieces(model)
    if not keep_fp32:
        remove_fp32_casts(model)
        # A GEMM the narrowing leaves on 16-bit inputs outputs the
        # accumulation dtype, as convert types it.
        accumulation = float_accumulator(config.matrix_output_dtype())
        type_gemm_results(model, accumulation, model_dtype, fake_args)
        ShapeProp(model).propagate(*fake_args)

    # A decode cache whose blocks run along the positions is split here, so
    # its index arithmetic is folded with the graph's own.
    lanes = config.vector_lanes if config.pe_array_size is not None else 1
    split_token_blocked_caches(model, lanes)
    fold_constant_generators(model)
    remove_prunable_ops(model)
    # A permute the model undoes, around an op that moves no element or
    # computes each element alone, is a copy no unit needs.
    eliminate_reshape_with_no_effect(model)
    cast_cat_pieces(model)
    flatten_nested_cats(model)
    normalize_attention_operands(model)
    reshape_vector_activations(model)
    permute_ahead_of_repeats(model)
    read_expands_unexpanded(model, lanes)
    # A null config models no hardware: no unit to judge, no width to pad.
    backend = config.backend() if config.pe_array_size is not None else None
    if host_scalars:
        scalarize_single_elements(
            model, backend is None or backend.cpu_holds_scalars
        )
    if backend is not None:
        # An op no unit computes is rewritten into ops one does when the
        # target's table says how, else folded into a table over the one
        # integer it depends on when it can be, else the CPU runs it.
        # Scalar work is the CPU's in every form: neither takes it.
        decompose_unsupported_ops(
            model,
            backend.decompositions,
            lambda op: backend.unit_of(op).unsupported,
        )
        tabulate_unsupported_ops(model, backend.unit_of)
    fuse_quantize_dequantize_with_producer(model)
    fold_spmm_into_gemms(model)
    writes_residual = any(
        target.endswith("_residual") for target in written_buffers(model.graph)
    )
    if cache_formats is not None:
        store_prompt_chunks(model, cache_formats)
    elif not model.meta.get("cache_formats") and writes_residual:
        # A prefill writes a residual but folds no chunk of its own.
        raise ValueError(
            "the graph writes a split KV cache's residual: pass the decode "
            "graph's cache_formats so its chunks are stored in that format"
        )

    if backend is not None:
        pad_matrix_op_dimensions(
            model,
            config.pe_array_size,
            backend.reduction_width,
            backend.pads_matrix_op,
        )

    assert conv2d_layout in CONV2D_LAYOUTS, conv2d_layout
    if conv2d_layout == CHANNELS_LAST_CONV2D:
        normalize_conv2d_layout(model)

    assert gemm_layout in GEMM_LAYOUTS, gemm_layout
    assert gemv_layout in GEMV_LAYOUTS, gemv_layout
    gemm = GemmLayout.parse(gemm_layout)
    gemv_weight = GemmLayout.parse(gemv_layout).weight
    normalize_gemm_weight_layout(model, gemm.weight, gemv_weight)

    if backend is not None:
        # Exact on any target: a slice ends at its dim's end at the latest,
        # a computed value is a fresh buffer, and a select by a constant
        # condition picks one side.
        clamp_slice_ends(model)
        drop_contiguous_clones(model)
        fold_constant_selects(model)
        if backend.transform is not None:
            cond = torch.ops.higher_order.cond
            if any(node.target is cond for node in model.graph.nodes):
                # The rewrite judges the ops of a branch by their shapes too.
                ShapeProp(model, recurse=True).propagate(*fake_args)
            backend.transform(model)

    return model


def finish_transform(model: GraphModule, config=None) -> None:
    """Run the passes that follow the layout decision on ``model``, a graph
    ``transform`` lowered, in place: the vector ops padded to the vector
    lanes, also in the branches of a ``cond``, then the nodes named after the
    parameters and deduplicated.

    Args:
        model: The graph, rewritten in place.
        config: As ``transform`` takes it.
    """
    if config is not None and config.pe_array_size is not None:
        for module in list(model.modules()):
            if isinstance(module, GraphModule):
                pad_vector_op_dimensions(module, config.vector_lanes)
    rename_nodes_with_param_names(model)
    deduplicate_nodes(model)


def install_constants(graph: GraphModule) -> None:
    """Compute and install every deferred constant of ``graph`` and of the
    graphs it holds (a fused kernel, a loop body)."""
    for sub in graph.modules():
        if isinstance(sub, torch.fx.GraphModule):
            for node in sub.graph.find_nodes(op="get_attr"):
                constant_value(sub, node)


def compile(
    model: torch.fx.GraphModule,
    example_args,
    example_kwargs=None,
    config=None,
    output_dir=None,
    output_file="compute_graph",
    draw_graph=True,
    dump_tensors=True,
    runtime_tolerance=None,
    planned=(),
    bool_mask=False,
    benchmark_fusion=DEFAULT_BENCHMARK_FUSION,
    check_sync=True,
    report=None,
    check_kernels=False,
    stored=None,
    replay=None,
    name=None,
):
    """Compile ``model`` for ``config``'s target.

    Groups its kernels, then hands the grouped graph to the target's output
    (``Backend.emit``), which builds the loop nest of each: Voyager's sync,
    memory plan and ``model.txt``, or Trainium's NKI.

    Writes ``<output_file>.svg`` (the compute graph), ``kernels.txt`` and
    ``kernels.json`` (each kernel op fusion and tiling decided, in program
    order: ``kernel_table``) and ``DECISIONS_FILE`` (the same decisions as
    a replay takes them: ``recorded_kernels``) to ``output_dir``, beside
    what the target's output writes.  The KV-cache buffers are left as
    ``model.meta["kv_cache_buffers"]`` (``kv_cache_buffers``) and, under
    ``check_kernels``, the kernel check as ``model.meta["kernel_values"]``
    (``KernelValues``).

    Args:
        model: A graph ``transform`` lowered, changed in place.
        example_args: The inputs ``model`` runs on. With ``dump_tensors``,
            one it writes, such as a gradient buffer, is overwritten;
            otherwise the race check runs the program on them and puts
            back what it writes.
        example_kwargs: Keyword inputs; ``None`` for none.
        config: The accelerator's ``AcceleratorConfig``; ``None`` models no
            hardware.
        output_dir: The directory the files are written to.
        output_file: The compute-graph drawing's basename.
        draw_graph: Draw the compute graph, which takes minutes on a large
            one.
        dump_tensors: Voyager's output: also write every tensor's values
            under ``output_dir/tensor_files``.
        runtime_tolerance: How much longer than the fastest modeled tiling
            a tiling may run and still be chosen, as a fraction; ``None``
            takes ``DEFAULT_RUNTIME_TOLERANCE``.  Unused on a backend that
            optimizes latency alone.
        planned: Voyager's output: the programs of ``model``'s set compiled
            before it, each ``(graph, flat inputs)`` (``plan_memory``);
            empty for a program compiled alone.
        bool_mask: Store an ``is_causal`` flash attention's mask table as
            int1 codes plus a scale, for hardware whose vector unit reads
            int1 (MXNF4); off, as the additive fill at the accumulation
            dtype.
        benchmark_fusion: Search and price every merge grouping tries;
            off, a merge stands when it is legal and fits a tiling
            (``fuse_kernels``).
        check_sync: Verify Voyager counter waits and memory hazards.
        report: Optional native schedule report settings.
        check_kernels: Grade each value fusion made and each kernel's
            results against the values they replace (``NumericsCheck``).
            A result beyond its limit is printed; any other error raises.
        stored: The record of ``model``'s set (``Program.stored``): its
            tensors in each program and what the programs compiled before
            it store, read by ``fuse_kernels`` and ``plan_memory``; None
            for a program compiled alone.
        replay: The kernels a decisions file records for ``model``
            (``fuse_kernels``' ``replay``), or ``None``.  What the replay
            took is printed (``ReplayLog.lines``) and written into
            ``kernels.json`` under ``"replay"``.
        name: The program's name in ``DECISIONS_FILE``; ``None`` names it
            after ``output_dir``.

    Returns:
        What the target's output returns (``Backend.emit``): Voyager's
        ``voyager`` IR ``Model``.
    """
    if config is None:
        config = NO_HARDWARE

    os.makedirs(output_dir, exist_ok=True)

    flatten_args, _ = tree_flatten((example_args, example_kwargs))
    # Into each ``cond`` branch too: fusion groups a branch's ops.
    ShapeProp(model, recurse=True).propagate(*map(fake_like, flatten_args))

    if draw_graph:
        gen_compute_graph(model, os.path.join(output_dir, output_file))

    tiler = build_tiler(
        config,
        runtime_tolerance=runtime_tolerance,
        bool_mask=bool_mask,
    )
    backend = config.backend()
    # Read by the estimator, which sees no attention once kernels are built.
    model.meta["kv_cache_buffers"] = kv_cache_buffers(model)
    check = NumericsCheck(flatten_args) if check_kernels else None
    if check is not None:
        # The graph runs on real values: its deferred constants are
        # computed now rather than before the emitter.
        install_constants(model)
        with timed("debug: kernel check before fusion"):
            check.before_fusion(model)
    keys = member_keys(model.graph)
    with timed("fusion"):
        fusion = fuse_kernels(model, tiler, benchmark_fusion, stored, replay)
    if check is not None:
        # Graded before the grouped run, so the two runs' values are
        # never held together.
        install_constants(model)
        with timed("debug: kernel check after fusion"):
            check.after_fusion(model, fusion.stands_for)
    # Taken now, while every kernel still carries its ``TileResult``.
    kernels = kernel_table(model, fusion, config.frequency)
    table = {"kernels": kernels}
    if fusion.replay is not None:
        table["replay"] = fusion.replay.as_json()
        for line in fusion.replay.lines():
            print(line)
    with open(os.path.join(output_dir, "kernels.json"), "w") as f:
        json.dump(table, f, indent=1)
    with open(os.path.join(output_dir, "kernels.txt"), "w") as f:
        f.write(kernel_table_text(kernels))
    if name is None:
        name = os.path.basename(os.path.normpath(output_dir))
    write_decisions(
        os.path.join(output_dir, DECISIONS_FILE),
        [(name, recorded_kernels(model, keys))],
    )
    # Building the text walks every kernel, so skip it unless it is logged.
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("Kernel groups:\n%s", groups_text(fusion))
        logger.debug("Kernel passes:\n%s", passes_text(model))
    if check is not None:
        with timed("debug: kernel check after tiling"):
            check.after_tiling(model)
    # What follows is the target's own: the loop nest of each kernel, then
    # Voyager's sync, memory plan and model.txt, or Trainium's NKI.
    with timed("emit"):
        output = backend.emit(
            model,
            config,
            flatten_args,
            output_dir,
            install_constants=install_constants,
            planned=planned,
            stored=stored,
            dump_tensors=dump_tensors,
            check_sync=check_sync,
            report=report,
            check=check,
        )
    print_tally("debug: kernel check")
    if check is not None:
        check.release()
        model.meta["kernel_values"] = check.values
    return output
