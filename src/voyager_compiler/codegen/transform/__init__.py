"""The hardware-lowering passes; ``transform()`` runs them in its order."""

from voyager_compiler.codegen.transform.core_aten import (
    lower_to_core_aten,
    restate_as_strided,
)
from voyager_compiler.codegen.transform.buffer_writes import (
    functionalize_buffer_writes,
)
from voyager_compiler.codegen.transform.data_layout import (
    STORED_AS,
    constant_view,
    decide_stored_layouts,
    eliminate_reshape_with_no_effect,
    normalize_conv2d_layout,
    normalize_gemm_weight_layout,
)
from voyager_compiler.codegen.transform.dim_order import (
    RESULT,
    DimOrder,
    reorder_stepped_reads,
)
from voyager_compiler.codegen.transform.padding import (
    pad_matrix_op_dimensions,
    pad_reduction_rows,
    pad_rms_norm_row,
    pad_softmax_lanes,
    pad_vector_op_dimensions,
)
from voyager_compiler.codegen.transform.quant_folding import (
    fuse_quantize_dequantize_with_producer,
    main_cache_reads,
    quantizes_kv_cache,
    split_kv_cache,
)
from voyager_compiler.codegen.transform.rewrites import (
    clamp_slice_ends,
    deduplicate_nodes,
    drop_contiguous_clones,
    extract_input_preprocessor,
    fold_constant_selects,
    fold_constant_generators,
    fold_spmm_into_gemms,
    permute_ahead_of_repeats,
    read_expands_unexpanded,
    tabulate_unsupported_ops,
    match_and_fuse_rms_norm,
    normalize_attention_operands,
    reshape_vector_activations,
    remove_fp32_casts,
    remove_prunable_ops,
    cast_cat_pieces,
    flatten_nested_cats,
    slice_split_pieces,
    remove_zero_attention_mask,
    replace_conv2d_with_im2col,
    replace_interpolate,
)
from voyager_compiler.codegen.transform.decompose import (
    ExactOnIntegers,
    decompose_unsupported_ops,
)
from voyager_compiler.codegen.transform.scalarize import (
    scalarize_single_elements,
)

__all__ = [
    "DimOrder",
    "ExactOnIntegers",
    "RESULT",
    "STORED_AS",
    "constant_view",
    "clamp_slice_ends",
    "drop_contiguous_clones",
    "fold_constant_selects",
    "decompose_unsupported_ops",
    "deduplicate_nodes",
    "decide_stored_layouts",
    "eliminate_reshape_with_no_effect",
    "extract_input_preprocessor",
    "fold_constant_generators",
    "fold_spmm_into_gemms",
    "permute_ahead_of_repeats",
    "read_expands_unexpanded",
    "tabulate_unsupported_ops",
    "functionalize_buffer_writes",
    "fuse_quantize_dequantize_with_producer",
    "main_cache_reads",
    "lower_to_core_aten",
    "restate_as_strided",
    "match_and_fuse_rms_norm",
    "normalize_attention_operands",
    "reshape_vector_activations",
    "normalize_conv2d_layout",
    "normalize_gemm_weight_layout",
    "pad_matrix_op_dimensions",
    "pad_reduction_rows",
    "pad_rms_norm_row",
    "pad_softmax_lanes",
    "pad_vector_op_dimensions",
    "quantizes_kv_cache",
    "remove_fp32_casts",
    "reorder_stepped_reads",
    "remove_prunable_ops",
    "cast_cat_pieces",
    "flatten_nested_cats",
    "slice_split_pieces",
    "remove_zero_attention_mask",
    "replace_conv2d_with_im2col",
    "replace_interpolate",
    "scalarize_single_elements",
    "split_kv_cache",
]
