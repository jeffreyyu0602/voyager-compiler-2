"""Lower a quantized PyTorch model onto a Voyager-generated accelerator.

A ``Program`` exports a model's stages, quantizes them, and lowers
(``Program.transform``) and compiles (``Program.compile``) them into the
``voyager`` IR as one connected program (``program.py``).  Every step runs
in place and leaves the graphs executable, so each can be checked
numerically against the original.  This package re-exports the compiler's
public API.
"""

# Defines torch.ops.quantized_ops.*.  This must come first: the imports below
# reference those targets, and the op namespace resolves lazily, so an
# unregistered target fails at call time rather than here.
from voyager_compiler import ops as _register_ops  # noqa: F401
from voyager_compiler.backend.hooks import DEFAULT_BENCHMARK_FUSION
from voyager_compiler.cli_args import (
    add_compile_args,
    add_experiment_args,
    add_quantization_args,
)
from voyager_compiler.codegen import (
    deduplicate_nodes,
    extract_input_preprocessor,
    fold_constant_generators,
    fuse_quantize_dequantize_with_producer,
    gen_compute_graph,
    match_and_fuse_rms_norm,
    move_folds_out,
    normalize_attention_operands,
    pad_matrix_op_dimensions,
    pad_vector_op_dimensions,
    quantizes_kv_cache,
    remove_fp32_casts,
    remove_prunable_ops,
    remove_zero_attention_mask,
    rename_nodes_with_param_names,
    replace_conv2d_with_im2col,
    scalarize_single_elements,
    specialize_symbolic_sizes,
    split_kv_cache,
    split_token_blocked_caches,
    store_prompt_chunks,
)
from voyager_compiler.export_utils import (
    export_model,
    get_aten_graph_module,
    get_conv_bn_layers,
    get_node_name_to_scope,
    merge_sibling_linears,
    print_node_scope_tabular,
)
from voyager_compiler.hardware_config import AcceleratorConfig
from voyager_compiler.program import Program, Stage
from voyager_compiler.quantization import (
    DerivedQuantizationSpec,
    DirectCastFakeQuantize,
    FusedAmaxObsFakeQuantize,
    GroupWiseAffineFakeQuantize,
    MXFakeQuantize,
    QScheme,
    QuantizationConfig,
    QuantizationSpec,
    TrainingQuantizers,
    TrainingStep,
    capture_training,
    convert_pt2e,
    derive_bias_qparams_fn,
    disable_observers,
    fold_conv_bn_qat,
    get_default_quantizer,
    gradient_program,
    prepare_for_qat,
    prepare_pt2e,
    prepare_qat_pt2e,
    prepare_training,
    set_batch_norm_training,
    set_training,
    sink_obs_or_fq,
    update_program,
)
from voyager_compiler.runners import (
    SEQ_BLOCK,
    Generator,
    causal_lm_stages,
    denoise,
)
from voyager_compiler.quantization.dtypes import (
    quantize_to_nf,
    quantize_to_posit,
)
from voyager_compiler.shape_prop import (
    ShapeProp,
    constant_value,
    fake_like,
    fetch_attr,
    propagate_shape,
)

__all__ = [
    "AcceleratorConfig",
    "DEFAULT_BENCHMARK_FUSION",
    "DerivedQuantizationSpec",
    "DirectCastFakeQuantize",
    "FusedAmaxObsFakeQuantize",
    "Generator",
    "GroupWiseAffineFakeQuantize",
    "MXFakeQuantize",
    "Program",
    "QScheme",
    "QuantizationConfig",
    "QuantizationSpec",
    "SEQ_BLOCK",
    "ShapeProp",
    "Stage",
    "TrainingQuantizers",
    "TrainingStep",
    "add_compile_args",
    "add_experiment_args",
    "add_quantization_args",
    "capture_training",
    "causal_lm_stages",
    "constant_value",
    "convert_pt2e",
    "deduplicate_nodes",
    "denoise",
    "derive_bias_qparams_fn",
    "disable_observers",
    "export_model",
    "extract_input_preprocessor",
    "fake_like",
    "fetch_attr",
    "fold_constant_generators",
    "fold_conv_bn_qat",
    "fuse_quantize_dequantize_with_producer",
    "gen_compute_graph",
    "get_aten_graph_module",
    "get_conv_bn_layers",
    "get_default_quantizer",
    "get_node_name_to_scope",
    "gradient_program",
    "match_and_fuse_rms_norm",
    "merge_sibling_linears",
    "move_folds_out",
    "normalize_attention_operands",
    "pad_matrix_op_dimensions",
    "pad_vector_op_dimensions",
    "prepare_for_qat",
    "prepare_pt2e",
    "prepare_qat_pt2e",
    "prepare_training",
    "print_node_scope_tabular",
    "propagate_shape",
    "quantize_to_nf",
    "quantize_to_posit",
    "quantizes_kv_cache",
    "remove_fp32_casts",
    "remove_prunable_ops",
    "remove_zero_attention_mask",
    "rename_nodes_with_param_names",
    "replace_conv2d_with_im2col",
    "scalarize_single_elements",
    "set_batch_norm_training",
    "set_training",
    "sink_obs_or_fq",
    "specialize_symbolic_sizes",
    "split_kv_cache",
    "split_token_blocked_caches",
    "store_prompt_chunks",
    "update_program",
]
