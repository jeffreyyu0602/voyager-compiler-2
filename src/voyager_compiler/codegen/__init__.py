"""The graph passes ahead of the kernels, which ``pipeline.py`` and the backends
run, and the drawing of a graph."""

from voyager_compiler.codegen.subgraph import rename_nodes_with_param_names
from voyager_compiler.codegen.visualize import gen_compute_graph
from voyager_compiler.codegen.transform.core_aten import (
    lower_to_core_aten,
    restate_as_strided,
)
from voyager_compiler.codegen.transform.buffer_writes import (
    functionalize_buffer_writes,
    keep_overwritten_contents,
)
from voyager_compiler.codegen.transform.data_layout import (
    STORED_AS,
    constant_view,
    decide_stored_layouts,
    eliminate_reshape_with_no_effect,
)
from voyager_compiler.codegen.transform.dim_order import (
    RESULT,
    DimOrder,
    reorder_stepped_reads,
)
from voyager_compiler.codegen.transform.padding import (
    insert_pad,
    pad_input_node,
    pad_matrix_op_dimensions,
    pad_reduction_rows,
    pad_rms_norm_row,
    pad_softmax_lanes,
    pad_vector_op_dimensions,
    slice_output,
)
from voyager_compiler.codegen.transform.quant_folding import (
    CacheFormat,
    empty_cache_fills,
    fuse_quantize_dequantize_with_producer,
    main_cache_reads,
    move_folds_out,
    quantizes_kv_cache,
    split_kv_cache,
    split_token_blocked_caches,
    store_prompt_chunks,
)
from voyager_compiler.codegen.transform.moves import (
    move_slices_up,
    restate_repeats_and_selects,
)
from voyager_compiler.codegen.transform.rewrites import (
    clamp_slice_ends,
    deduplicate_nodes,
    drop_contiguous_clones,
    drop_folds_of_one_element,
    drop_empty_cat_operands,
    extract_input_preprocessor,
    fold_constant_generators,
    fold_constant_selects,
    fold_spmm_into_gemms,
    permute_ahead_of_repeats,
    read_expands_unexpanded,
    tabulate_unsupported_ops,
    fuse_rms_norms,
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
    specialize_symbolic_sizes,
)
from voyager_compiler.codegen.transform.scalarize import (
    scalarize_single_elements,
)
from voyager_compiler.codegen.transform.decompose import (
    ExactOnIntegers,
    decompose_unsupported_ops,
)

__all__ = [
    "CacheFormat",
    "DimOrder",
    "ExactOnIntegers",
    "RESULT",
    "STORED_AS",
    "constant_view",
    "decompose_unsupported_ops",
    "deduplicate_nodes",
    "clamp_slice_ends",
    "drop_contiguous_clones",
    "drop_folds_of_one_element",
    "drop_empty_cat_operands",
    "fold_constant_selects",
    "decide_stored_layouts",
    "reorder_stepped_reads",
    "eliminate_reshape_with_no_effect",
    "empty_cache_fills",
    "extract_input_preprocessor",
    "fold_constant_generators",
    "fold_spmm_into_gemms",
    "permute_ahead_of_repeats",
    "read_expands_unexpanded",
    "tabulate_unsupported_ops",
    "functionalize_buffer_writes",
    "keep_overwritten_contents",
    "fuse_quantize_dequantize_with_producer",
    "main_cache_reads",
    "gen_compute_graph",
    "lower_to_core_aten",
    "restate_as_strided",
    "fuse_rms_norms",
    "match_and_fuse_rms_norm",
    "move_folds_out",
    "move_slices_up",
    "normalize_attention_operands",
    "reshape_vector_activations",
    "insert_pad",
    "pad_input_node",
    "pad_matrix_op_dimensions",
    "pad_reduction_rows",
    "pad_rms_norm_row",
    "pad_softmax_lanes",
    "pad_vector_op_dimensions",
    "quantizes_kv_cache",
    "remove_fp32_casts",
    "remove_prunable_ops",
    "restate_repeats_and_selects",
    "cast_cat_pieces",
    "flatten_nested_cats",
    "slice_output",
    "slice_split_pieces",
    "remove_zero_attention_mask",
    "rename_nodes_with_param_names",
    "replace_conv2d_with_im2col",
    "scalarize_single_elements",
    "specialize_symbolic_sizes",
    "split_kv_cache",
    "split_token_blocked_caches",
    "store_prompt_chunks",
]
