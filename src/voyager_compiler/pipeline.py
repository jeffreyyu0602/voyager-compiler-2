"""The compiler's two stages, run in place on an exported FX graph.

``transform()`` runs the hardware-lowering passes; ``compile()`` groups and
tiles the kernels, bufferizes them, plans their memory, synchronizes them and
emits the ``voyager`` IR; ``lower()`` lowers a ``Program``'s stages with no
hardware.  Each leaves the graph executable, so every stage can be checked
numerically against the original.  ``transform_programs()`` and
``compile_programs()`` take a set of programs that run one after another on
one accelerator -- a prefill and the decode steps after it, a training
step's gradient and update -- as one connected program: a state one writes
is stored as the first to transform it stores it, and a tensor several hold
is stored once, in one form and under one name, at one DRAM address
(``share_weights``).
"""

import copy
import json
import logging
import os
from typing import Dict, Mapping, Optional

import torch
from google.protobuf import text_format
from torch.fx import GraphModule
from torch.utils._pytree import tree_flatten

from voyager_compiler.codegen import (
    decompose_unsupported_ops,
    deduplicate_nodes,
    drop_empty_cat_operands,
    fold_constant_generators,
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
    read_expands_unexpanded,
    remove_fp32_casts,
    remove_prunable_ops,
    rename_nodes_with_param_names,
    scalarize_single_elements,
    specialize_symbolic_sizes,
    split_token_blocked_caches,
    store_prompt_chunks,
    tabulate_unsupported_ops,
)
from voyager_compiler.codegen.bufferize import (
    bufferize_graph,
    grade_grouped_outputs,
    grade_groups,
    record_kernel_values,
)
from voyager_compiler.codegen.emit import (
    flush_tensor_files,
    gen_code_bufferized,
    print_bufferized_graph,
    print_layer_table,
)
from voyager_compiler.codegen.fusion.kernel_fusion import (
    DEFAULT_BENCHMARK_FUSION,
    groups_text,
    passes_text,
)
from voyager_compiler.codegen.fusion.replay import program_decisions
from voyager_compiler.codegen.fusion.kernel_table import (
    kernel_table,
    kernel_table_text,
)
from voyager_compiler.codegen.memory_planning import plan_memory
from voyager_compiler.codegen.shared_weights import share_weights
from voyager_compiler.codegen.sync import check_synchronization, synchronize
from voyager_compiler.codegen.tiling import build_tiler
from voyager_compiler.hardware_config import (
    AcceleratorConfig,
    float_accumulator,
)
from voyager_compiler.ops.layout import (
    DEFAULT_GEMM_LAYOUT,
    DEFAULT_TENSOR_LAYOUT,
    DEFAULT_WEIGHT_LAYOUT,
    GEMM_LAYOUTS,
    GEMV_LAYOUTS,
    TENSOR_LAYOUTS,
    GemmLayout,
)
from voyager_compiler.quantization import (
    Program,
    Stage,
    type_gemm_results,
)
from voyager_compiler.shape_prop import (
    ShapeProp,
    constant_value,
    fake_like,
    kv_cache_buffers,
    share_state,
    written_buffers,
)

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
    tensor_layout=DEFAULT_TENSOR_LAYOUT,
    gemm_layout=DEFAULT_GEMM_LAYOUT,
    gemv_layout=DEFAULT_GEMM_LAYOUT,
    keep_fp32=True,
    cache_formats=None,
    host_scalars=True,
    weight_layout=None,
    model_dtype=None,
):
    """Lower ``model`` in place through the graph-level passes.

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
        tensor_layout: The memory order of the 4-D feature maps that conv2d,
            the 2-D pools and the ops connected to them read and write:
            ``"nchw"`` (channels first, PyTorch's order) or ``"nhwc"``
            (channels last, with HWIO conv weights). GEMM operands are not
            affected; they follow ``gemm_layout`` and ``gemv_layout``.
        gemm_layout: The layout of a matrix-matrix GEMM in einsum form, in
            C (contraction), K (output features) and X (tokens):
            ``"xc,kc->xk"`` (PyTorch's) or ``"xc,ck->xk"`` (the weight
            [contraction, out]).  A target that stores the activations
            otherwise does so in its own rewrites (``Backend.transform``).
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
        weight_layout: How the linear weights are stored: ``"kc"`` [out, in]
            or ``"ck"`` [in, out] (``normalize_gemm_weight_layout``).  None
            takes the model's, ``meta["weight_layout"]`` as a
            ``Program`` sets it on each of its graphs, else
            ``DEFAULT_WEIGHT_LAYOUT``.
        model_dtype: The model's dtype (``--model_dtype``), which typing
            the GEMMs ``remove_fp32_casts`` narrows under a float32
            accumulation needs; None when no GEMM is typed.

    Returns:
        ``model``.

    Raises:
        ValueError: ``model`` has an op with no decomposition into Voyager's
            op set, or writes a split cache's residual but no
            ``cache_formats`` say how its chunks are stored, or
            ``weight_layout`` contradicts the model's.
    """
    if example_kwargs is None:
        example_kwargs = {}

    stored = model.meta.get("weight_layout")
    if weight_layout is None:
        weight_layout = stored or DEFAULT_WEIGHT_LAYOUT
    elif stored is not None and stored != weight_layout:
        raise ValueError(
            f"the model stores its weights {stored!r}, not {weight_layout!r}"
        )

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
    normalize_attention_operands(model)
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
        )

    assert tensor_layout in TENSOR_LAYOUTS, tensor_layout
    if tensor_layout == "nhwc":
        normalize_conv2d_layout(model)

    assert gemm_layout in GEMM_LAYOUTS, gemm_layout
    assert gemv_layout in GEMV_LAYOUTS, gemv_layout
    gemm = GemmLayout.parse(gemm_layout)
    gemv_weight = GemmLayout.parse(gemv_layout).weight
    normalize_gemm_weight_layout(model, gemm.weight, gemv_weight, weight_layout)

    if backend is not None:
        if backend.transform is not None:
            backend.transform(model)
        pad_vector_op_dimensions(model, config.vector_lanes)

    rename_nodes_with_param_names(model)
    deduplicate_nodes(model)

    return model


def install_constants(graph: GraphModule) -> None:
    """Compute and install every deferred constant of ``graph`` and of the
    graphs it holds (a fused kernel, a loop body)."""
    for sub in graph.modules():
        if isinstance(sub, torch.fx.GraphModule):
            for node in sub.graph.find_nodes(op="get_attr"):
                constant_value(sub, node)


def _formats_written(graph: GraphModule, formats: Mapping) -> Optional[dict]:
    """The cache formats, of ``formats``, of the buffers ``graph`` writes;
    None for none."""
    written = written_buffers(graph.graph)
    own = {name: fmt for name, fmt in formats.items() if name in written}
    return own or None


def lower_graph(
    graph: GraphModule,
    args,
    kwargs=None,
    *,
    cache_formats=None,
    weight_layout=None,
) -> GraphModule:
    """``graph``, converted, lowered with no hardware (``transform``) for
    the concrete inputs ``args`` and ``kwargs``.

    The result is a copy that holds ``graph``'s weights and state, not
    copies of them, with its deferred constants installed, so it runs on
    the device ``graph`` lives on and stores its state as the compiled
    program stores it.

    Args:
        graph: A converted graph, left as it is.
        args: Positional inputs the copy is lowered for.
        kwargs: Keyword inputs; None for none.
        cache_formats: As ``transform`` takes.
        weight_layout: As ``transform`` takes.

    Returns:
        The lowered copy.
    """
    lowered = GraphModule(graph, copy.deepcopy(graph.graph))
    lowered.meta.update(graph.meta)
    transform(
        lowered,
        args,
        kwargs,
        cache_formats=cache_formats,
        weight_layout=weight_layout,
    )
    install_constants(lowered)
    return lowered


def lower(
    program: Program,
    stage_options: Optional[Mapping[str, dict]] = None,
) -> None:
    """Convert ``program`` and lower each of its stages that has static
    shapes (``transform``, no hardware), in place and in stage order, so
    the stages run on the device they live on with their state stored as
    the compiled programs store it.  A stage takes the cache formats the
    stages before it stored the buffers it writes in (``cache_formats``),
    so the first stage to transform a shared state sets its format.  A stage
    with dynamic dimensions stays converted; ``lower_graph`` lowers it for
    concrete inputs.  Each lowered graph's deferred constants are computed
    and installed.

    Args:
        program: A prepared, unfrozen program; converted and lowered in
            place.
        stage_options: ``transform`` options by stage name, beside its
            inputs; None for none.
    """
    program.convert()
    stage_options = stage_options or {}
    formats = {}
    for name, stage in program.stages.items():
        if stage.dynamic_shapes is not None:
            continue
        graph = program.graphs[name]
        transform(
            graph,
            stage.args,
            stage.kwargs,
            cache_formats=_formats_written(graph, formats),
            weight_layout=program.weight_layout,
            **stage_options.get(name, {}),
        )
        install_constants(graph)
        for cache, fmt in (graph.meta.get("cache_formats") or {}).items():
            formats.setdefault(cache, fmt)


def transform_programs(stages: Mapping[str, Stage], **options) -> None:
    """Lower a set of programs in place (``transform``), in order.

    A buffer any program writes is state in each (``share_state``).  Each
    program takes the cache formats the programs before it stored the
    buffers it writes in, so the first program to transform a shared state
    sets its format: a decode step before the prefill that fills its cache.

    Args:
        stages: Each program, by name: its converted graph and the inputs
            it is compiled for.
        **options: ``transform`` options every program takes.
    """
    share_state([stage.module for stage in stages.values()])
    formats = {}
    for stage in stages.values():
        graph = stage.module
        transform(
            graph,
            stage.args,
            stage.kwargs,
            cache_formats=_formats_written(graph, formats),
            **options,
        )
        for cache, fmt in (graph.meta.get("cache_formats") or {}).items():
            formats.setdefault(cache, fmt)


def compile_programs(
    stages: Mapping[str, Stage],
    output_dirs: Mapping[str, str],
    *,
    record_steps: bool = True,
    replay_decisions=None,
    **options,
) -> Dict[str, object]:
    """Compile a set of transformed programs in order (``compile``), as
    one connected program, and run the target's step after each
    (``Backend.after_compile``).

    The set first stores each tensor its programs hold once, in one form
    and under one name (``share_weights``).  Each program's DRAM is then
    planned with the ones before it (``plan_memory``'s ``planned``): a
    tensor an earlier program holds -- a weight, a cache, an input a
    training step's programs share -- keeps its address, and nothing else
    overlaps the earlier programs' DRAM.  The first program to stack a
    group of sibling linears decides that their weights are stored
    stacked, and a later program reads its window of the stack
    (``fuse_kernels``' ``stored``).

    Args:
        stages: Each program, by name: its transformed graph and the
            inputs it is compiled for.
        output_dirs: Each program's output directory, by name.
        record_steps: For a target that records the compiled program
            (Trainium), every step's result, not only the inputs and
            parameters.
        replay_decisions: The kernels of a decisions file by program name
            (``replay.load_decisions``): each program replays its own
            (``program_decisions``); ``None`` replays nothing.
        **options: ``compile`` options every program takes, ``config``
            among them.

    Returns:
        Each program's ``voyager`` IR ``Model``, by name.
    """
    config = options.get("config") or NO_HARDWARE
    after_compile = config.backend().after_compile
    planned = []
    models = {}
    stored = share_weights(
        {name: stage.module for name, stage in stages.items()}
    )
    for name, stage in stages.items():
        flat, _ = tree_flatten((stage.args, stage.kwargs))
        replay = None
        if replay_decisions is not None:
            replay = program_decisions(replay_decisions, name, list(stages))
            if replay is None:
                print(f"[replay] program {name}: no recorded kernels")
        models[name] = compile(
            stage.module,
            stage.args,
            stage.kwargs,
            output_dir=output_dirs[name],
            planned=tuple(planned),
            stored=stored,
            replay=replay,
            **options,
        )
        stored.hold(stage.module)
        if after_compile is not None:
            after_compile(
                stage.module,
                models[name],
                output_dirs[name],
                flat,
                record_steps,
            )
        planned.append((stage.module, flat))
    return models


def compile(
    model: torch.fx.GraphModule,
    example_args,
    example_kwargs=None,
    config=None,
    output_dir=None,
    output_file="compute_graph",
    dump_tensors=True,
    runtime_tolerance=None,
    planned=(),
    bool_mask=False,
    benchmark_fusion=DEFAULT_BENCHMARK_FUSION,
    check_sync=True,
    check_kernels=False,
    stored=None,
    replay=None,
):
    """Compile ``model`` into the ``voyager`` IR.

    Groups its kernels, bufferizes them, plans their memory, synchronizes
    their dispatches, checks that synchronization by running the program
    (``check_synchronization``) and writes the IR.

    Writes ``<output_file>.svg`` (the compute graph), ``kernels.txt`` and
    ``kernels.json`` (each kernel op fusion and tiling decided, in program
    order: ``kernel_table``), ``model.txt`` (the IR as text), ``layers.txt``
    (a table of its layers) and ``bufferized_pre_sync.log`` (the bufferized
    graph before the sync pass) to ``output_dir``.  The memory plan is
    left as ``model.meta["memory_plan"]`` (``MemoryPlan``), the KV-cache
    buffers as ``model.meta["kv_cache_buffers"]`` (``kv_cache_buffers``)
    and, under ``check_kernels``, the kernel check as
    ``model.meta["kernel_values"]`` (``KernelValues``).

    Args:
        model: A graph ``transform`` lowered, bufferized in place.
        example_args: The inputs ``model`` runs on. With ``dump_tensors``,
            one it writes, such as a gradient buffer, is overwritten;
            otherwise the race check runs the program on them and puts
            back what it writes.
        example_kwargs: Keyword inputs; ``None`` for none.
        config: The accelerator's ``AcceleratorConfig``; ``None`` models no
            hardware.
        output_dir: The directory the files are written to.
        output_file: The compute-graph drawing's basename.
        dump_tensors: Also write every tensor's values under
            ``output_dir/tensor_files``.
        runtime_tolerance: How much longer than the fastest modeled tiling
            a tiling may run and still be chosen, as a fraction; ``None``
            takes ``DEFAULT_RUNTIME_TOLERANCE``.  Unused on a backend that
            optimizes latency alone.
        planned: The programs of ``model``'s set compiled before it, each
            ``(graph, flat inputs)`` (``plan_memory``); empty for a program
            compiled alone.
        bool_mask: Store an ``is_causal`` flash attention's mask table as
            int1 codes plus a scale, for hardware whose vector unit reads
            int1 (MXNF4); off, as the additive fill at the accumulation
            dtype.
        benchmark_fusion: Search and price every merge grouping tries;
            off, a merge stands when it is legal and fits a tiling
            (``fuse_kernels``).
        check_sync: Run the race check when no tensor dump runs the
            program.  It runs every step of the program in the FX
            interpreter, so a compile too large to run that way, such as a
            full-size model at a long context, turns it off.
        stored: The record of ``model``'s set (``share_weights``): its
            tensors in each program and what the programs compiled before
            it store, read by ``fuse_kernels`` and ``plan_memory``; None
            for a program compiled alone.
        check_kernels: Grade fusion and bufferization: run the graph on
            the inputs before and after ``fuse_kernels``, grade each value
            fusion made against the one it replaces, every fused kernel
            run on the values its original ops read (``grade_groups``),
            and print each grouped output against the ungrouped one's
            (``grade_grouped_outputs``); then run each kernel's nest on
            the values its operands held in the grouped run and grade
            every kernel result against the grouped kernel's
            (``KernelValues.grades``, ``grade``).  It runs the program
            three times in the FX interpreter, and each fused kernel once
            more.
        replay: The kernels a decisions file records for ``model``
            (``fuse_kernels``' ``replay``), or ``None``.  What the replay
            took is printed (``ReplayLog.lines``) and written into
            ``kernels.json`` under ``"replay"``.

    Returns:
        The ``voyager`` IR ``Model`` written to ``model.txt``.
    """
    if config is None:
        config = NO_HARDWARE

    os.makedirs(output_dir, exist_ok=True)

    flatten_args, _ = tree_flatten((example_args, example_kwargs))
    # Into each ``cond`` branch too: fusion groups a branch's ops.
    ShapeProp(model, recurse=True).propagate(*map(fake_like, flatten_args))

    gen_compute_graph(model, os.path.join(output_dir, output_file))

    tiler = build_tiler(
        config,
        runtime_tolerance=runtime_tolerance,
        bool_mask=bool_mask,
    )
    backend = config.backend()
    # Read by the estimator, which sees no attention once kernels are built.
    model.meta["kv_cache_buffers"] = kv_cache_buffers(model)
    unfused = None
    if check_kernels:
        # The graph runs on real values: its deferred constants are
        # computed now rather than before the emitter.
        install_constants(model)
        unfused = record_kernel_values(model, flatten_args)
    fusion = fuse_kernels(model, tiler, benchmark_fusion, stored, replay)
    group_grades = None
    if check_kernels:
        # Graded before the grouped run, so the two runs' values are
        # never held together.
        install_constants(model)
        group_grades = grade_groups(model, unfused)
        transformed_outputs = unfused.outputs
        del unfused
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
    # Building the text walks every kernel, so skip it unless it is logged.
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("Kernel groups:\n%s", groups_text(fusion))
        logger.debug(
            "Kernel passes:\n%s",
            passes_text(model, tiler.model.internal_passes),
        )
    recorded = None
    if check_kernels:
        recorded = record_kernel_values(model, flatten_args)
        grade_grouped_outputs(recorded, transformed_outputs)
        recorded.group_grades = group_grades
        model.meta["kernel_values"] = recorded
    bufferize_graph(model, config, recorded)
    if recorded is not None:
        # The node values are the grouped graph's, which bufferization
        # just rewrote: only the outputs and the errors are kept.
        recorded.values.clear()
        recorded.before_writes.clear()
    model.meta["memory_plan"] = plan_memory(
        model, config, flatten_args, planned, stored
    )
    # The builders' graph, as planned, goes to a file of its own; the log
    # shows the graph the sync pass leaves, so the two read side by side.
    with open(os.path.join(output_dir, "bufferized_pre_sync.log"), "w") as f:
        f.write(print_bufferized_graph(model, to_string=True))
    # The sync pass: every dispatch a commit, every cross-unit dependency a
    # counter wait.  A target whose own toolchain orders the work skips it.
    if backend.synchronizes:
        synchronize(model, backend)
        print("Bufferized graph after synchronize:")
    else:
        print("Bufferized graph (no sync pass for this backend):")
    print_bufferized_graph(model)

    # Without a dump the emitter reads only shapes and dtypes, so it runs on
    # fake inputs. The deferred constants are installed before it, so the
    # emitter reads them, and every node computed from them alone, as real
    # values, and the callers that run or save the graph find them in place.
    install_constants(model)
    # A dump runs the whole program under the race check as it records the
    # values; without one, the check runs the program on its own.
    if backend.synchronizes and not dump_tensors and check_sync:
        check_synchronization(model, flatten_args)
    path = os.path.join(output_dir, "tensor_files")
    params = gen_code_bufferized(
        model,
        flatten_args if dump_tensors else list(map(fake_like, flatten_args)),
        path if dump_tensors else None,
    )

    with open(os.path.join(output_dir, "model.txt"), "w") as f:
        f.write(text_format.MessageToString(params))
    with open(os.path.join(output_dir, "layers.txt"), "w") as f:
        f.write(print_layer_table(model, params, to_string=True))

    flush_tensor_files()
    return params
