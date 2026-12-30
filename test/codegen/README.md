# The compiler's tests

```bash
python -m pytest test                      # the fast ones; --run-slow adds those that compile and generate
TRN_ENV=<script> python -m pytest test/codegen/trainium      # with the Neuron SDK: checks the NKI too
PYTHONPATH=test/models python test/codegen/random_programs.py OUT --seconds 300 --workers 16
```

A test compiles a small model from its own ops to the emitted program. [`helpers.py`](helpers.py) compares the values of
each step and every price with the count, so a test states only what else has to come out: kernels, passes, tiles, copies.

The CPU runs an op that no unit takes and a kernel without a plan, with right values. A test in which that happens fails,
unless it names the op (`on_cpu`).

**What goes in.** A test protects a rule that is easy to break, that nothing else shows (the CI compares values and
prices), and that stands for a group of cases, not for one odd shape. It is one of four kinds: a *rule*, an *edge case* of
one, a *critical kernel* that takes much of the time, or what broke before. It must fail once its rule is switched off.
Its row below says what it protects. A bug that the random programs find gets a test only if there is a rule behind it.

Numbers are those of [fusion's rules](../../src/voyager_compiler/codegen/fusion/README.md); `voyager 5` and `trainium 3` are
sections of the planners' ([Voyager](../../src/voyager_compiler/backend/voyager/planner/README.md),
[Trainium](../../src/voyager_compiler/backend/trainium/planner/README.md)).


## What export makes of a model

`codegen/transform/test_export.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_region_under_autocast_has_the_gradients_of_the_model` | edge case | the region is traced again, which must cut no gradient; `--debug` compares with the exported graph, which would lack it too |
| `an_attention_under_autocast_stays_whole` | rule | an op that a backend wants whole is not taken apart by the second trace |
| `a_scheme_of_matmuls_quantizes_a_fused_attention` | rule | a scheme by tensor has none for the fused op, which would stay in bf16 on the vector unit |
| `what_values_decide_is_settled_by_the_example` | rule | a program has fixed shapes: a mask by values picks as many rows as in the example, which a warning says; a step that picks a row stays an input |
| `a_step_of_convs_has_the_gradients_of_the_model` | rule | a conv's gradients are convs and GEMMs, and none is made of the image |
| `a_step_of_a_conv_of_groups_is_quantized` | edge case | a quantize that moves ahead of views takes its computed scale along |
| `a_step_of_an_attention_has_the_gradients_of_the_model` | rule | the backward reads the forward's scores; a row that sees no key gives 0 |
| `a_conv_over_time_runs_on_the_matrix_unit` | rule | as do a transposed conv and one of several groups; frames of padding are not summed |
| `an_image_needs_no_batch` | edge case | PyTorch takes a conv or a pool without one |
| `a_conv_over_tokens_runs_on_a_unit` | rule | as the conv of one row that it is, also with a stride |

## What `transform()` makes of slices, softmaxes, quantizes and short rows

`codegen/transform/test_slices_and_pads.py`

| Test | Kind | What it protects |
|---|---|---|
| `only_the_last_row_of_a_norm_is_computed` | rule | a slice of a norm's rows goes ahead of the norm (0.1) |
| `a_softmax_over_a_leading_dim_is_rewritten` | rule | the vector unit has a softmax over the last dim only |
| `a_norm_of_single_ops_is_one_op` | rule | `x * (mean(x^2) + eps)^-0.5`, with a scale behind it or none, becomes an RMS norm, else the CPU takes the root |
| `a_quantize_with_a_scale_for_each_element_stays_behind_a_view` | edge case | a block quantize goes ahead of a view only if every block stays whole |
| `the_chunks_of_a_value_are_quantized_at_once` | critical kernel | chunks with a scale each are one quantize in the kernel that makes the value, with a scale for each row; an action model's ([transform](../../src/voyager_compiler/codegen/transform/README.md)) |
| `the_chunks_of_a_value_are_block_scaled_at_once` | rule | the same with a scale for each block (transform) |
| `the_pieces_of_a_cat_are_quantized_where_they_are_made` | rule | one quantize in the kernel of each piece, if the chunks lie in a cat (transform) |
| `a_value_that_is_read_whole_keeps_the_quantizes_of_its_chunks` | edge case | its other reader wants no codes (transform) |
| `the_chunks_get_the_codes_of_their_own_quantizes` | rule | the reciprocal of each scale is rounded as that of one number is, on both backends (transform) |
| `the_scale_of_each_row_is_padded_with_the_rows` | edge case | a scale for each row follows the pad and the crop of its value (transform) |
| `the_scale_of_each_row_is_turned_with_its_map` | edge case | and a permute, which fits otherwise too if the map is square (transform) |
| `short_rows_are_padded_where_they_are_loaded` | rule | nothing is padded between two ops of a kernel |
| `short_rows_are_turned` | rule | the vectors of short rows run along the batch |
| `a_mask_hides_padded_keys` | edge case | a mask of one column has to hide the keys that padding adds |
| `rows_that_a_mask_hides_whole_stay_finite` | edge case | the softmax starts from the lowest finite number; a mask with minus infinity is bounded where it is made, and by the CPU only if it is an input |
| `an_attention_of_one_token_fills_the_matrix_vector_unit` | edge case | a flash attention of a decode sums over whole widths of the unit |
| `a_dequantize_takes_whole_blocks` | edge case | the last of several blocks can have fewer codes than its scale is repeated for |
| `a_row_that_is_padded_for_one_reader_stays_for_others` | edge case | a pad for one reader changes nothing for another, also if both read some rows of a GEMM whose features were padded |
| `a_pad_does_not_part_a_gemm_from_its_dequantize` | rule | a pad goes behind the dequantize, as no store takes integer sums |
| `a_pad_that_crops_shifts_its_rows` | edge case | one that adds as many rows as it crops keeps the shape, and is no view |
| `a_pad_goes_through_a_view_only_along_its_own_dim` | edge case | a pad passes a view only along the dim that it grows |
| `the_statistic_of_an_uneven_row_stays_with_its_linear` | rule | a linear with a mean over 720 features is one kernel |
| `integer_sums_are_decoded_in_their_pass` | rule | no fetch reads INT8's sums back, whatever stands behind them (0.1, 1.6) |
| `a_pad_meets_its_crop_behind_the_slice_of_another_dim` | edge case | they cancel |
| `an_operand_that_two_gemms_share_is_padded_for_both` | edge case | a pad for the first GEMM is known to the second |
| `a_crop_goes_behind_the_ops_of_its_gemm` | edge case | what padding added is cropped behind the ops, not ahead of them (voyager 3) |
| `a_crop_goes_behind_what_reads_the_gemm` | rule | else a kernel is cut in two, with a store in bf16 (0.2) |
| `a_crop_passes_only_operands_of_the_same_width` | edge case | a crop passes an op only if all operands are as wide (0.2) |
| `the_rows_of_a_long_gemm_are_padded` | critical kernel | else the array takes 2,062 rows two at a time (0.4) |
| `a_crop_of_padded_rows_keeps_that_of_the_columns` | edge case | an op that takes the padded rows still gets its one column alone |
| `the_rows_of_a_norm_are_padded_for_large_blocks` | rule | a prime number of rows goes one at a time (0.4) |
| `a_padded_norm_keeps_its_quantize` | critical kernel | the row that is added is cut off behind the quantize, else all rows are stored (0.2) |
| `the_tokens_of_an_attention_are_padded_for_large_tiles` | critical kernel | a prime number of sides goes one side at a time (0.4) |

## The order and dtype of stored weights, tables and caches

`codegen/transform/test_order_and_storage.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_linear_writes_the_even_features_of_a_rotary_first` | critical kernel | no copy takes the pairs of a rotary element by element |
| `an_order_stays_in_a_block` | edge case | an element does not leave the block whose scale it has |
| `a_table_with_two_readers_is_made_once` | edge case | two layers read one table in the new order |
| `a_cache_keeps_the_order_that_a_result_has` | edge case | a cache is ordered only if all that read it have the order |
| `the_gate_and_up_of_experts_are_stored_apart` | critical kernel | a weight with gate and up in turn is stored as two halves |
| `a_stack_that_a_linear_reads_becomes_a_cat` | rule | the linear's weight takes the pieces side by side |
| `a_step_over_a_stack_reads_one_piece` | rule | every second element of a stack is one of its pieces |
| `a_stack_in_blocks_takes_as_many_ops_at_any_width` | rule | blocks are ordered by views, not one by one |
| `a_table_joined_along_its_rows_is_not_cut` | edge case | a cat along another dim is ordered as a whole |
| `one_tensor_at_two_places_has_the_scales_of_each` | edge case | an attention of a tensor on itself reads its blocks along the rows and along the columns |
| `a_cache_that_two_stages_attend_stays_in_bf16` | edge case | prefill and decode each quantize what they read, as each has scales of its own |
| `a_token_attends_the_open_block_of_its_cache` | edge case | a small attention is written out only if nothing of it is lost (0.6) |
| `a_prompt_fills_the_cache_that_a_later_stage_quantizes` | rule | of the programs of a model, the one that attends a cache chooses its form, wherever it stands |
| `layers_that_share_a_cache_read_what_is_stored` | rule | one of two equal quantizes is folded into the cache, and all that read either read the codes |
| `stages_know_a_cache_by_its_tensor` | rule | one cache can have a name of its own in each program, and one name can mean two caches; on both backends |
| `a_constant_that_two_stages_pad_is_stored_once` | edge case | two programs pad one constant for kernels of different units: it is stored without either pad |
| `a_shared_constant_has_one_name` | edge case | two programs share a constant by a name that an earlier one has given to another: both take the same new one |
| `a_weights_block_scales_are_stored_by_block` | rule | prefill and decode read one copy of the scales, a decode in long runs |
| `sines_of_a_float32_angle_meet_16_bit_values` | rule | a rotary's angles stay in float32 |
| `the_array_multiplies_two_results_of_it` | rule | with float32 sums: a GEMM reads its operands in the dtype that the model wrote it in |
| `a_norm_beside_float32_weights_has_the_dtype_of_its_input` | rule | the ops that a norm is written as stay in its input's dtype, else three of them leave their kernel without a warning |

## What runs on the CPU, and how groups and biases are kept

`codegen/transform/test_ops_for_the_cpu.py`, `codegen/transform/test_shared_bias.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_composite_op_writes_only_what_it_made` | edge case | the power 0 of a matrix is written into a clone, which is the program's own input behind `transform()` |
| `an_op_without_a_rule_runs_on_the_cpu` | rule | Trainium's rewrites stop at no op that they do not know (1.4), nor the lowering at one that PyTorch does not take apart |
| `a_conv_of_groups_is_padded_as_its_unit_wants` | edge case | channels added to a depthwise conv are whole groups; a conv of other groups is a GEMM for each |
| `a_triangular_solve_takes_no_power_of_its_matrix` | rule | the powers of a well-conditioned matrix can reach 1e12, and cancel to noise; text gives such ones, random weights do not |
| `solves_by_the_matrices_of_a_batch_share_its_inverse` | critical kernel | rwkv7's: each chunk waits for the state of the last one with one GEMM only |
| `a_running_product_of_exponentials_is_a_gemm` | critical kernel | rwkv7's decays: `exp` of a running sum, one GEMM by a triangle of ones |
| `a_running_product_takes_a_step_for_each_doubling` | rule | any other `cumprod`, not a product of all for each element |
| `a_loop_over_rows_writes_each_alone` | rule | qwen3.5's: PyTorch's own rule for a write of one row selects over the whole tensor |
| `a_mask_that_the_model_holds_is_multiplied` | rule | Voyager's fetch reads no mask, but numbers 0 and 1 |
| `a_prompts_mask_and_rotary_are_constants` | rule | a prompt starts at 0; a call with other positions stops |
| `a_causal_mask_that_the_model_holds_is_no_operand` | rule | the kernel skips the keys that it hides; not if it hides a padded key too (0.7) |
| `a_constant_is_rounded_once` | rule | the places in a resized image or a grid are computed in float32 at compile time, also without casts to it (0.5) |
| `the_patches_of_an_image_are_a_view` | critical kernel | a ViT's `unfold`s, which PyTorch gives as an `as_strided`; nothing is picked |
| `windows_can_overlap` | edge case | picked by constant places; those side by side are a view, also with a rest |
| `a_gemm_of_integers_is_the_cpus` | rule | no array has whole numbers |
| `a_mask_of_a_run_joins_the_attention` | critical kernel | the CPU makes numbers of the padding alone; scores, mask and softmax are one kernel |
| `a_mask_of_every_element_stays_with_the_cpu` | rule | a `where` whose mask has as many elements as it is not rewritten |
| `a_mask_that_repeats_is_multiplied` | rule | `or`, `not` and a product of masks, one mask for several heads; the CPU makes an infinite number's `where` ahead of the repeat |
| `upsampling_by_whole_numbers_repeats_pixels` | critical kernel | it joins the conv ahead; the CPU does one by 1.5 |
| `the_patches_of_a_conv_are_a_view` | critical kernel | `im2col` of windows side by side |
| `the_cpu_writes_a_gradient_where_it_is_kept` | critical kernel | an embedding's gradient: the zeros are written once and nothing is copied |
| `the_first_largest_element_of_a_patch_gets_the_gradient` | edge case | a max pool's backward where several elements are the largest, or nearly |
| `an_attention_of_few_scores_is_not_the_arrays` | critical kernel | the array takes one set of keys a step, however few (0.6) |
| `the_cpu_computes_no_constant` | rule | an `expand` of a constant is not stored, but what the CPU would compute behind it is (0.5) |
| `a_norm_in_training_mode_moves_its_statistics` | edge case | one op can write several values, and PyTorch's schema need not say so |
| `a_number_can_come_first` | rule | `torch.sub(1, x)`: the units take a number in the second place alone |
| `pieces_without_elements_are_left_out` | edge case | `block_diag` joins such pieces; no tile has none |
| `a_bias_has_the_scale_of_each_input` | rule | compared with the model before it was quantized, as the numerics checks compare with the converted one |
| `the_conversion_check_finds_a_bias_of_another_scale` | rule | `--debug` compares each converted GEMM alone |

## What is captured of a training step

`codegen/transform/test_training_steps.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_square_quantizes_each_operand_along_its_own_axis` | edge case | as in inference; else the input has the weight's scales |
| `a_gemm_without_a_gradient_is_not_taken_for_the_one_ahead` | edge case | a backward GEMM finds its forward one |
| `gradients_that_are_added_up_can_lie_in_any_order` | edge case | the backward pass has no view that asks for one order |

## What a program reads of a state that it writes

`codegen/transform/test_state_moves.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_state_is_read_as_it_was_before_a_later_write` | rule | a copy, a clone, a conversion or a returned value keeps what the state, or the input, held (2.12); compared with the module, as a graph pass can be at fault, on both backends |
| `what_is_written_over_a_value_is_stored_last` | rule | no two results of a kernel lie in one place, as the order of its stores is that of its passes and steps |

## What loads and stores take from the CPU, and where a move goes

`codegen/fusion/test_moves.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_load_takes_the_moves_ahead_of_its_kernel` | rule | a slice with a step, a pad, and a permute and a view in one copy (1.8) |
| `a_load_pads_with_one_value` | edge case | else it takes a shorter chain, and the CPU the rest (1.13) |
| `all_loads_take_the_permute_of_an_input` | rule | the CPU's copy is only saved if every load permutes (1.8) |
| `a_causal_conv_loads_its_frames_where_they_lie` | critical kernel | a video model's VAE: the loads bring the zeros around the frames (1.8), and read those that a clone keeps in the chunk itself (2.12) |
| `two_equal_ops_are_one` | rule | two equal moves of a kernel are one (1.10) |
| `a_cats_reader_merges_with_the_kernels_of_its_pieces` | rule | a cat goes to a kernel with all its pieces (1.11, 1.12) |
| `a_transposed_result_that_the_program_returns_is_stored_once` | rule | a move that several want is stored once (1.8) |
| `of_a_result_only_the_slices_that_are_read_are_stored` | rule | the rest is not stored (1.8) |
| `a_part_of_a_result_that_is_stored_whole_is_not_stored_again` | edge case | a slice of what is stored is read there (1.15) |
| `a_computed_half_of_a_stack_is_stored_into_it` | rule | a kernel stores into the cat that the CPU makes, at the price of the short pieces (5.2) |
| `a_permute_passes_pointwise_ops` | rule | a permute goes to the inputs (6.1) |
| `a_permute_passes_a_block_quantize` | rule | with its axis renamed (6.1) |
| `a_pad_passes_no_op_that_changes_the_fill` | rule | zeros stay zeros (6.3) |

## What may merge, and which option wins

`codegen/fusion/test_merges.py`

| Test | Kind | What it protects |
|---|---|---|
| `two_readers_of_a_value_share_a_kernel` | rule | also through a view (2.1, 2.2) |
| `a_permute_between_two_kernels_does_not_part_them` | rule | one of them reads the value in another order (2.2, 7.5) |
| `a_producer_of_two_gemms_is_stored_by_the_first_one` | rule | what others read too is stored by the kernel that computes it (2.1) |
| `a_softmax_joins_the_product_whose_rows_it_reads` | rule | else all its rows go through DRAM; needs rows and columns of padding (0.4) |
| `a_small_producer_is_computed_in_each_kernel_that_reads_it` | rule | a cheap op is computed again in each reader (2.8) |
| `a_copy_behind_a_move_computes_what_its_reader_needs` | rule | of 1,024 rows the 32 that are read (2.9) |
| `chained_gemms_are_two_kernels` | rule | one matrix op a kernel (2.14) |
| `a_norm_never_stands_ahead_of_a_gemm` | rule | only pointwise ops, reductions and block quantizes do (2.14) |
| `a_quantize_stands_ahead_of_a_1x1_conv` | edge case | such a conv counts as a GEMM (2.14) |
| `an_outlier_quantize_never_joins_a_matrix_op` | rule | but the kernel of what is ahead of it (2.16) |
| `a_merge_closing_a_cycle_is_refused` | rule | no value leaves a kernel and comes back (2.12) |
| `no_read_crosses_a_write` | rule | of a cache that is written in place (2.12) |
| `nothing_reads_a_full_reduction_in_its_kernel` | rule | it is ready on the last tile (2.15) |
| `what_no_unit_computes_joins_nothing` | edge case | a sine stays with the CPU (1.4) |
| `an_op_that_no_rule_names_runs_on_the_cpu` | rule | an op of PyTorch that no backend knows stops no compile: the CPU runs it, in the dtype the model gives it, and a warning names it (1.4) |
| `without_prices_no_merge_moves_more_dram` | rule | `--no-benchmark_fusion` (5.3) |
| `each_cond_branch_is_grouped_on_its_own` | rule | and the program priced at the slower one (1.2) |
| `a_cond_that_writes_a_cache_stands_behind_its_readers` | rule | so that no copy of the cache is needed (3.4) |
| `a_program_replays_its_decisions` | rule | the CI's comparisons rest on it (4.1) |

## Linears that become one, and what the programs of a model share

`codegen/fusion/test_stacks.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_stack_takes_a_third_linear` | rule | beside a gate and its up (2.5) |
| `gate_and_up_share_a_kernel_for_one_token` | edge case | the vector unit's linears are not stacked (2.4) |
| `only_linears_of_one_unit_stack` | edge case | one in another dtype has a pass of its own (2.4) |
| `a_linear_without_a_bias_stacks_with_one_that_has_one` | edge case | it counts as zeros (2.4) |
| `a_weight_that_a_linear_on_another_input_reads_is_not_stacked` | rule | it would be stored twice (2.7) |
| `a_linear_that_is_read_in_halves_stores_them_by_turns` | rule | GeGLU's linear counts as two (2.6) |
| `images_that_pass_the_same_linears_read_one_stack` | rule | equal stacks store one weight (2.7) |
| `a_second_stage_reads_both_halves_of_a_linear` | edge case | which the first stage stores by turns, each at its own start; read in halves they are the same stack again (1.1, 2.7) |
| `what_a_stacked_linear_gives_lies_in_no_cat` | edge case | the kernel stores the results as one, so what reads one of them finds it end to end (1.15) |
| `a_second_stage_reads_the_stack_of_the_first` | rule | a decode stores no weight of its own (1.1) |
| `loads_cut_a_weight_out_of_what_is_stored_joined` | rule | a stage that cannot stack two linears reads each in the stack of the first; nothing is stored twice or cut beside a kernel (1.1) |
| `a_second_stage_reads_zeros_of_another_shape_from_a_stack` | edge case | sam3's: the shift of a norm and the biases of stacked linears are the same zeros (2.7) |
| `a_weight_that_an_earlier_stage_stores_alone_is_not_stacked` | edge case | the other way round (2.7) |
| `a_weight_that_two_stages_pad_otherwise_is_two_constants` | edge case | fusion knows a stored weight by its attribute (1.1) |
| `equal_biases_of_two_layers_are_not_stored_again` | edge case | equal constants are one, whatever their names (2.7) |

## The one loop that the ops of a kernel follow

`codegen/fusion/test_loop_shape.py`

| Test | Kind | What it protects |
|---|---|---|
| `an_op_goes_ahead_of_a_reshape_that_does_not_nest` | rule | views move out of the kernel (7.8) |
| `an_op_rides_behind_a_head_split` | rule | the ops run in the order of the GEMM, and the store permutes (7.6) |
| `an_operand_that_is_repeated_splits_the_loop` | rule | every op's dims are loops (7.1) |
| `dims_of_one_element_are_no_loops` | edge case | eleven dims, of which four say something (7.1) |
| `views_that_cut_a_dim_in_two_ways_stay_outside` | edge case | 3 x 4 and 4 x 3 are no loops of one kernel (7.9) |
| `a_block_scale_keeps_its_shape_where_a_repeat_cuts_the_block` | edge case | an op that no loop fits keeps its shape (7.8) |

## `--exact_fusion`

`codegen/fusion/test_solver.py`

| Test | Kind | What it protects |
|---|---|---|
| `the_solver_finds_a_better_set_of_kernels` | rule | than greedy, which takes the best merge first (2.21) |
| `kernels_of_the_solver_do_not_wait_for_each_other` | edge case | the kernels that it takes together close no cycle (2.12, 2.21) |
| `the_solver_never_ends_worse_than_greedy` | edge case | its set is priced as a whole (2.22), with the first cut of an outlier matrix (3.3) |
| `the_solver_prices_a_kernel_beside_those_around_it` | edge case | else each run could give other kernels (2.21) |

## Kernels that have a plan but cannot be written

`codegen/fusion/test_kernels_not_written.py`; the test has a backend stop at them, as each real one is mended.

| Test | Kind | What it protects |
|---|---|---|
| `ops_of_an_unwritable_kernel_are_fused_otherwise` | rule | right values and one warning, instead of a stop; equal kernels are refused together (3.7) |
| `the_cpu_runs_an_op_that_no_kernel_can_be_written_for` | rule | its last resort (3.7) |

## The kernels that take most of the time, each with its passes

`codegen/fusion/test_critical_kernels.py`

| Test | Kind | What it protects |
|---|---|---|
| `linear_with_residual_relu_and_quantize` | critical kernel | a quantize ahead; add, relu and quantize ride |
| `o_proj_with_residual_norm_and_quantize` | critical kernel | the norm has a pass of its own |
| `linear_in_rounds_with_quantizes` | critical kernel | a cut reduction, quantized on the last round |
| `o_proj_of_one_token` | critical kernel | the matrix-vector unit, in rounds |
| `dot_product_in_rounds` | critical kernel | one token in bf16 on the vector unit |
| `qkv_stacked_into_heads` | critical kernel | three linears are one GEMM (2.4), and the stores make the heads (1.8) |
| `gate_and_up_by_turns` | critical kernel | the two weights take turns in blocks of a vector (2.5) |
| `eager_attention_scores` | critical kernel | scale and mask ride, the softmax has a pass |
| `scores_of_one_token` | critical kernel | the matrix-vector unit, with scale and mask |
| `scores_of_repeated_key_heads` | critical kernel | the load repeats the heads, not the CPU |
| `flash_attention_with_an_int1_causal_mask` | critical kernel | a kernel alone, its mask read as bits (1.5) |
| `rotary_with_quantize` | critical kernel | a cat of computed halves in one kernel |
| `rotary_behind_its_projection` | critical kernel | in the kernel of its linear, on halves of half a vector |
| `v_proj_with_cache_and_quantize` | critical kernel | the store splits the heads, the quantize reads them |
| `norm_with_add_mul_and_quantize` | critical kernel | three passes in one kernel |
| `conv_with_relu_and_quantize` | critical kernel | decode, relu and quantize ride; nothing stands ahead (2.14) |
| `conv_with_residual` | critical kernel | the add goes where it saves a store (2.3) |
| `linear_with_norm_statistics` | critical kernel | training: a norm's mean stays with the linear ahead, and the rest of the norm with it (2.3) |
| `linear_with_the_amax_of_its_scale` | critical kernel | FP8 training: a maximum folded over the steps of a GEMM |
| `softmax_backward` | critical kernel | training: a row's sum goes back to its row |
| `softmax_backward_ahead_of_a_gemm` | critical kernel | training: four ops ahead of the key's gradient |
| `an_optimizers_update` | critical kernel | training: AdamW as one kernel that loads everything once |

## The matrix unit and the stages of the vector unit

`codegen/voyager/test_units.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_bias_is_added_on_the_first_round` | edge case | once, not in each (voyager 1) |
| `integer_sums_are_decoded_in_each_round` | rule | they do not leave the pass (voyager 1) |
| `the_sparse_part_is_added_in_each_round` | rule | at stage 0, so a residual has a pass behind (voyager 1) |
| `a_row_keeps_its_maximum_through_a_hidden_block` | rule | a block of keys that hides all its keys from a row changes nothing for it, with scores of some hundreds: causal, a window, one token over a half filled cache (`attention.md`) |
| `a_row_is_not_summed_again_before_its_sum_is_written` | edge case | the array would read the old sum when the vector unit is slow, and lose a part of the reduction (voyager 1) |
| `a_gemm_of_few_rows_gets_rows_of_zeros` | edge case | one with fewer outputs than the array needs between two sums; its input can have other readers, and the model can slice its rows (voyager 1) |
| `an_image_without_a_block_gets_a_row` | edge case | a 3x3 conv on 31 x 31 pixels, whose only block is too large for the buffers (voyager 1) |
| `a_strided_conv_fits_the_pixels_that_the_array_keeps` | edge case | the buffer needs `stride - 1` more rows and columns than the windows read; without them the array writes past it (voyager 1) |
| `a_flat_window_steps_with_the_stride_of_the_array` | rule | a 1xN window has one stride for both dims, given to it ahead of a row of zeros; two strides over several rows make it a GEMM (voyager 1) |
| `a_conv_behind_a_padded_one_reads_zeros` | edge case | rows that are cut off again are zeros behind a GEMM, not behind a window (voyager 1) |
| `rows_of_zeros_hold_the_bias_of_their_gemm` | edge case | no pad of the model may take them for its zeros (voyager 1) |
| `an_attention_of_few_queries_gets_rows_of_zeros` | edge case | its two GEMMs need as many; the queries are padded and the result sliced back |
| `an_attention_of_one_query_gets_no_rows` | critical kernel | a decode's, one token over 2,304 keys: another unit computes it, and rows would only cost |
| `an_attentions_values_have_features_of_their_own` | edge case | else the output is as wide as a key, and wrong (`attention.md`) |
| `a_causal_attention_of_few_tokens_is_computed_row_by_row` | edge case | rows of zeros would have no keys; each row is read with its own block scales (voyager 1) |
| `a_gemm_reads_a_sparse_input_without_outliers` | edge case | the size of a block does not follow from the outliers that were seen (voyager, outliers) |
| `a_batch_with_outliers_is_one_matrix` | rule | the pointers count the rows of each matrix (voyager, outliers) |
| `a_sparse_input_has_room_for_an_outlier` | edge case | small inputs have room for one, and it is loaded as a table (voyager, outliers) |
| `outliers_are_filtered_where_a_sparse_unit_reads_them` | rule | one operand of a matmul of several rows, one matrix; what else asks for a filter gets none (voyager, outliers) |
| `an_attention_computes_whole_vectors` | edge case | the vector unit cannot step 5 values or rows of 48 (voyager 2) |
| `subtracting_a_dequantized_side_operand_is_one_stage` | rule | it multiplies and adds (voyager 2) |
| `a_square_root_is_stage_1` | rule | the root of each element, with an add in its pass (voyager 2) |
| `an_op_is_written_as_those_that_a_stage_has` | rule | the toolchain knows an op by its name, and drops an `alpha` (voyager 2) |
| `a_log_softmax_leaves_the_cpu_one_logarithm_a_row` | rule | no unit has a logarithm (voyager 2) |
| `an_activation_takes_stages_0_to_2` | rule | an op ahead of it has a pass of its own (voyager 2) |
| `three_fetches_and_a_scale_fit_one_pass` | rule | a dot product, a bias and a number (voyager 2) |
| `a_relu_behind_a_norm_is_a_pass_of_its_own` | rule | an op takes the first free place (voyager 2) |
| `a_fetch_reads_the_dtypes_of_the_build` | rule | and the CPU decodes any other (voyager 2) |
| `rows_too_far_apart_for_a_stride_are_padded` | edge case | a stride counts 255 elements (voyager 2) |
| `one_value_is_spread_over_whole_vectors` | rule | rows of 96 with a value each are held padded (voyager 2) |
| `a_group_norm_has_a_value_for_each_channel` | critical kernel | sdxl's, which rides with the conv behind it (voyager 2) |
| `a_conv_is_stored_in_one_layout_for_its_group_norm` | critical kernel | sam3's, 288 x 288 pixels: the reductions keep the dims apart, so that each load takes the permute (voyager 2) |
| `a_load_repeats_what_no_fetch_does` | edge case | the batch of a GEMM, and the rows of an image that a pool reads (voyager 1, 2) |
| `a_load_takes_a_pad_with_the_convs_fill` | edge case | one copy does the model's pad and the conv's (voyager 1) |
| `a_patch_conv_is_a_gemm` | rule | `--conv2d_im2col`; the reshape rides, and the positions are added behind the slice of the padded rows |
| `a_pool_is_a_pass_of_its_conv` | rule | the mean of a map (voyager 2) |
| `a_pool_across_a_cut_tile_stays_apart` | edge case | its windows need whole images (voyager 2) |
| `a_flash_attentions_store_moves_nothing` | edge case | a permute of its result is a copy behind, and it stores the result once (`attention.md`) |
| `extremes_whose_positions_nobody_reads_join_a_kernel` | rule | a `min` and a `max` along a dim give positions too, which no unit does |
| `an_image_is_packed_only_as_the_array_reads_it` | edge case | one image, under the window and features that the toolchain lays out (voyager 1) |
| `patches_of_an_image_are_a_gemm` | rule | a padded conv takes 4.5 times as long for patches of 4x4 (voyager 1) |
| `the_backward_of_a_relu_is_a_pass_of_the_vector_unit` | rule | no fetch reads a mask |
| `a_tile_that_two_units_read_is_waited_for_by_both` | edge case | the price waits as the program does (voyager 7) |

## The keys and values of a head that stay on chip

`codegen/voyager/test_attention_held_keys.py`

| Test | Kind | What it protects |
|---|---|---|
| `the_keys_of_a_head_are_loaded_once` | critical kernel | they stay for all rows of a head, and the next head's wait for their slot (`attention.md`) |
| `a_causal_block_of_keys_is_loaded_for_the_first_rows_that_see_it` | edge case | not with the head's first rows, and with its scales (`attention.md`) |
| `a_causal_mask_is_loaded_only_where_it_hides_a_key` | rule | 32 of 80 steps, on a small scratchpad (`attention.md`) |

## The attention of a training step, and its backward

`codegen/voyager/test_attention_training.py`, on the rules of [flash attention](../../src/voyager_compiler/backend/voyager/planner/attention.md)

| Test | Kind | What it protects |
|---|---|---|
| `an_attention_and_its_backward_are_two_kernels` | critical kernel | none of their values has an element for each query and key, and the gradients are PyTorch's |
| `the_backward_takes_the_mask_of_its_attention` | rule | also for queries that see no key: they get zeros and have no gradient |
| `a_step_with_block_scales_multiplies_codes_in_both_kernels` | critical kernel | MXFP4: each operand is quantized along what its GEMM sums over |
| `a_head_without_room_on_chip_is_summed_in_dram` | edge case | the gradients of key and value, a block of keys at a time |
| `an_attention_without_a_backward_kernel_is_gemms` | edge case | both are, with a warning |

`codegen/trainium/test_attention_training_kernels.py`, on [Trainium's](../../src/voyager_compiler/backend/trainium/planner/attention.md)

| Test | Kind | What it protects |
|---|---|---|
| `an_attention_and_its_backward_are_two_kernels` | critical kernel | also with several blocks of keys, whose parts of the gradients add up on chip |
| `a_pair_without_a_backward_kernel_is_gemms` | edge case | under a mask of the model, with a warning |

## What one copy of the DMA does, and what it costs

`codegen/voyager/test_copies.py`

| Test | Kind | What it protects |
|---|---|---|
| `an_input_read_in_two_orders_is_loaded_twice` | rule | no pass permutes it (voyager 3) |
| `a_stored_value_that_is_repeated_is_repeated_by_its_load` | rule | a store does not repeat (voyager 3) |
| `a_repeat_stands_behind_the_op_it_repeats` | rule | both places are priced (voyager 3) |
| `a_scale_of_one_element_is_loaded` | rule | a matrix op reads each scale from its tile, not where another kernel stored it (voyager, constant) |
| `a_copy_of_four_loops_is_cut_into_commands` | rule | a command of the DMA has three; also a load ahead of its step is cut along its smallest loop (voyager 3) |
| `a_padded_element_is_a_tile` | edge case | not a number of the instruction; and a repeated number repeats the row beside it (voyager 3) |
| `a_pass_writes_no_cut_vector_into_a_cat` | edge case | half a vector is refused (voyager 3) |
| `one_value_in_two_places_of_a_cat_is_written_to_both` | edge case | also if nothing else changes between the steps (voyager 3) |
| `a_tile_whose_rows_lie_apart_in_a_cat_keeps_its_shape` | edge case | a copy brings one box (voyager 3) |
| `a_value_is_priced_in_the_cat_that_holds_it` | edge case | the first cat that can hold it, for the price and for the loop nests; also a cat in a cat, or none (fusion 1.16) |
| `a_stack_can_lie_in_rows_of_an_odd_width` | edge case | a window of `model.txt` steps over what it cannot cut, also in a stack in a stack |
| `a_load_takes_a_cycle_for_each_short_piece` | rule | as the DMA asks for each (voyager 7) |
| `a_padded_load_of_short_pieces_takes_as_long` | edge case | the price sees which part of a tile it fills (voyager 7) |
| `a_load_behind_padding_is_priced_for_the_rows_of_its_tile` | edge case | the tile keeps the room of the padding (voyager 7); the load pads and repeats, not the CPU |
| `a_swap_into_a_cat_is_priced_for_the_rows_there` | edge case | the rows of a piece lie as far apart as those of the cat (voyager 7) |
| `a_slice_out_of_a_stack_takes_a_cycle_for_each_element` | edge case | a value is read in the stack that holds it (4.1) |

## Tiles, loops, and the steps on which a pass runs

`codegen/voyager/test_loops_and_passes.py`

| Test | Kind | What it protects |
|---|---|---|
| `short_rows_fill_whole_vectors` | rule | padded, or read end to end (voyager 2) |
| `padded_rows_are_not_joined_by_a_store` | edge case | the padding would lie between them (voyager 2) |
| `the_first_row_stays_for_the_steps_of_the_others` | edge case | a part that comes on the first step alone (voyager 4) |
| `a_piece_of_a_cat_is_there_on_its_own_steps` | rule | and a cat on those of all its pieces (voyager 4) |
| `a_cat_in_a_cat_is_there_on_its_own_steps` | edge case | the inner one is on chip, the outer one only a result (voyager 4) |
| `a_cat_holds_the_sum_of_all_rounds` | edge case | a GEMM's piece is written on the last round (voyager 1, 3) |
| `a_sum_over_a_part_runs_on_the_steps_of_the_part` | edge case | also in several rounds (voyager 4) |
| `no_step_has_the_first_row_and_the_mean_of_all` | edge case | refused (voyager 4) |
| `a_pass_runs_on_the_steps_that_bring_it_something_new` | rule | on the last of those that share its tile (voyager 5) |
| `a_pass_whose_tiles_stay_the_same_runs_once` | rule | on the first step (voyager 5) |
| `a_fold_that_the_loops_cut_keeps_a_slot_for_each_step` | rule | the last step folds them (voyager 5); two folds of one input share its loads (voyager 4) |
| `the_last_step_of_a_fold_takes_whole_vectors` | rule | the accumulator folds no part of a vector, as 4 maxima or rows of 32 (voyager 2) |
| `the_readers_of_two_parts_ride_in_the_matrix_op` | rule | each step's tile has features of one linear, so its pass does what is done to that one (voyager 5) |
| `a_run_of_sums_is_no_rows_that_lie_apart` | edge case | two rows of 100 sums are one run of 200, not rows 112 apart (voyager 2) |
| `a_fold_over_a_repeat_counts_its_copies` | edge case | each copy is a part of the sum (voyager 5) |
| `what_reads_a_finished_sum_has_all_steps_of_it` | edge case | `y * (y @ w)` does not cut the reduction (voyager 5) |
| `a_cheap_value_is_computed_for_each_reader` | rule | not kept in a tile (voyager 8a) |
| `a_permute_on_chip_is_a_pass` | rule | `y @ y.t()` in one kernel (voyager 8c) |
| `an_op_of_the_cpu_waits_for_what_it_reads_itself` | rule | in the price as in the program (voyager 7) |

## The experts of a mixture, and what an input picks

`codegen/voyager/test_experts.py`; `experts 4` is a rule of [these](../../src/voyager_compiler/backend/voyager/planner/experts.md).

| Test | Kind | What it protects |
|---|---|---|
| `experts_run_on_the_array` | critical kernel | `transformers`' mixture: the CPU sorts the rows, but copies no matrix, nor blocks of rows |
| `the_model_ci_quantizes_experts` | rule | the CI's flags for FP8 have a spec for gradients too, which hid the experts from the quantizer; bf16 has right values as well |
| `a_block_has_as_many_rows_as_an_expert_is_likely_to_fill` | rule | one row a block takes 38 times as long, all rows 2.5 times (experts 7) |
| `experts_with_few_rows_get_small_blocks` | rule | the size is chosen for the blocks that are likely to hold a row, not for the most there can be (experts 7) |
| `blocks_without_rows_are_not_computed` | rule | how many there are is known in a run only (experts 3) |
| `rows_of_experts_lie_in_a_stack` | rule | the price of loading a block where its rows lie apart (voyager 7) |
| `the_gradient_of_the_matrices_runs_on_a_unit` | critical kernel | a GEMM for each expert with the rows of the others masked; a training step has its experts in bf16 |
| `picked_rows_are_computed_many_at_once` | rule | a table has blocks loaded one by one, so the CPU copies picked rows ahead (experts 4) |
| `kernels_read_a_picked_row_in_other_dims` | critical kernel | a decode step's row of the rotary table, once as a column (experts 4) |
| `a_kernel_loads_the_matrix_that_an_input_picks` | critical kernel | gr00t's weight and bias for a kind of robot, by a number from the end |
| `a_picked_matrix_ends_where_the_next_begins` | rule | what pads it, or a window on it, reads no other matrix of the stack |
| `a_pad_that_the_program_returns_reads_one_picked_matrix` | edge case | a kernel and the CPU both do the pad, so the picked matrix needs a buffer |
| `a_part_of_each_of_several_picked_matrices` | rule | the window is one of each matrix, not of the stack |

## Slots, room and counters, and kernels against the RTL

`codegen/voyager/test_buffers.py`

| Test | Kind | What it protects |
|---|---|---|
| `one_or_two_tiles_in_flight` | rule | two for a step of one pass (voyager 6) |
| `a_result_takes_the_place_of_a_tile_with_little_room` | edge case | one kernel instead of two (voyager 6) |
| `small_buffers_fill_the_bank_that_two_slots_leave_open` | edge case | the test for too few banks counts them there; else a smaller tile, 3.6 % slower (voyager 6) |
| `a_tile_that_a_later_step_reads_keeps_its_place` | edge case | no result is written over it (voyager 6) |
| `a_tile_that_an_op_is_computed_from_again_keeps_its_place` | edge case | nor if a later pass computes its reader again (voyager 6) |
| `a_merge_without_a_tile_that_fits_is_refused` | edge case | a whole row of 128 KiB (voyager 6) |
| `a_kernel_has_31_counters` | edge case | 32 loads are too many (voyager 6) |
| `a_new_state_waits_for_the_load_of_the_old_one` | edge case | a store into a state waits for the load of what lies there, also if what it stores is not computed from it |
| `a_conv_kernel_takes_as_long_as_on_the_soc` | other | the price of three passes against the RTL (voyager 7) |
| `a_riding_pass_pays_the_launch` | other | the price of what rides against the RTL (voyager 7) |

## What Trainium's planner and writer do otherwise

`codegen/trainium/test_kernels.py`

| Test | Kind | What it protects |
|---|---|---|
| `ops_ride_a_matmul` | critical kernel | a residual add and a gate's `silu`, as the sums leave PSUM (trainium 3) |
| `scale_and_mask_of_eager_scores_ride_their_matmul` | critical kernel | ScalarE takes the scores out of PSUM, and VectorE has the softmax, along whole rows (trainium 3, 4) |
| `an_op_on_a_part_of_a_result_shares_its_kernel` | critical kernel | modernbert's queries and keys, of one linear with the values, both in its kernel (trainium 3) |
| `an_op_on_some_rows_of_a_gemm_ends_the_ride` | edge case | a classifier on the first token (trainium 3) |
| `a_cast_of_a_stored_result_copies_its_tile` | edge case | the numbers of a mask are a copy of the tile of its bools (trainium 3) |
| `a_result_that_rides_goes_to_several_tiles` | rule | whole, in part, as a sum, a mask and in another dtype: each tile gets a copy (trainium 3) |
| `own_tiles_are_as_wide_as_their_widest_op` | edge case | two quantizes of one GEMM, the first of a single column |
| `narrow_slices_share_a_bank` | rule | the sums of a cut reduction stay in PSUM: 11 slices fit into its 8 banks, two side by side in one (trainium 3) |
| `two_linears_on_one_input_are_one_matmul` | rule | stacks are shared code (2.4) |
| `a_view_can_have_more_dims_than_a_nest_has_loops` | edge case | the planner takes no tile that needs a ninth loop (trainium 5) |
| `a_linear_reads_the_heads_that_a_view_joins_as_they_lie` | critical kernel | a view of a stored value takes the order along that its reader wants, here of an eager attention's result (trainium 2) |
| `a_dim_that_an_expand_adds_lies_ahead` | edge case | a view behind it needs the order of all dims, else `transform()` stops |
| `a_matmul_makes_no_copied_tile` | rule | TensorE writes each row once (trainium 1) |
| `a_group_norm_makes_no_copied_tile` | edge case | for the same reason (trainium 1) |
| `a_group_norm_that_no_tile_holds` | rule | it is reductions spread over the partitions, then a scale for each channel (trainium 4) |
| `a_turned_tile_is_not_spread_over_more_rows` | edge case | TensorE writes each of its rows once (trainium 1) |
| `the_pairs_of_a_turned_result_lie_side_by_side` | rule | also features that lie in rows are written in the order in which they are read (trainium 1) |
| `a_copied_tile_has_its_rows_where_they_are_read` | edge case | else it is refused (trainium 1) |
| `a_tile_of_one_row_is_cut_over_the_partitions` | rule | 131,072 values fit only so (trainium 1) |
| `an_instruction_reads_one_operand_from_psum` | edge case | `y + y`, and a square, which is written as a product, read the tile (trainium 1) |
| `a_view_keeps_each_element_on_its_partition` | rule | else the tile is refused (trainium 1) |
| `a_turned_tile_goes_to_rows_that_lie_apart` | edge case | a row of the result stands for two dims, of which the loops cut the inner one (trainium 2) |
| `a_copy_does_not_spread_one_value_over_a_row` | edge case | it would fill the first column (trainium 1) |
| `each_image_of_a_batch_reads_the_same_weights` | edge case | the channels of two images lie one below another, also under a norm with a scale and no shift (trainium 1) |
| `one_element_is_a_tile_where_no_number_fits` | edge case | only some instructions take a number (trainium 2) |
| `several_matrices_are_swapped_in_whole_128s_only` | rule | 4 heads of 96 are not (trainium 2) |
| `bools_are_swapped_as_numbers` | rule | TensorE flushes a small float to 0 (trainium 2) |
| `bools_are_added_up_as_numbers` | rule | TensorE adds floats (trainium 2) |
| `rows_that_lie_apart_are_stored_in_several_copies` | edge case | one copy has one stride (trainium 2) |
| `a_copy_counts_its_place_by_the_loops_of_its_dim` | rule | the reduction's loop runs inside (trainium 2) |
| `a_padded_piece_of_a_cat_has_a_tile_of_its_own` | edge case | the fill is set for a whole tile (trainium 2) |
| `a_result_lies_in_a_cat_in_other_rows` | rule | a copy for each part of a row, or the CPU joins the pieces (trainium 2) |
| `a_pad_brings_no_row_to_another_partition` | edge case | three rows ahead do (trainium 3) |
| `some_rows_of_a_repeated_tile_are_loaded` | edge case | the others are padding; a copy goes to partitions side by side (trainium 1) |
| `a_number_can_be_spread_over_a_tile` | edge case | an instruction holds a constant of one element, also behind an `expand` (trainium 4) |
| `a_number_beside_integers_is_an_integer` | rule | neuronx-cc multiplies and shifts them by no other, which the simulator does not show |
| `the_host_computes_in_float64` | edge case | NKI does not have it (trainium 1) |
| `one_value_a_row_is_read_in_float32` | rule | any other is copied first (trainium 2) |
| `a_gather_is_a_kernel_of_its_own` | rule | an embedding joins nothing, and the CPU gathers along any but the first dim (trainium 2) |
| `a_gathers_table_can_be_a_part_of_a_tensor` | edge case | its rows count from its own start (trainium 2) |
| `a_gather_reads_its_table_as_it_lies` | edge case | here every second element of a stack (trainium 2) |
| `a_part_of_each_picked_row` | edge case | the copy writes rows as the table has them, whatever view follows (trainium 2) |
| `a_gather_of_a_prime_number_of_rows_takes_many_at_once` | edge case | the positions are padded, else it takes one row a step (trainium 2) |
| `what_no_partition_holds_is_gathered_in_parts` | critical kernel | gr00t's weights for a kind of robot, by their rows, and a long row as shorter ones: else the CPU copies them (trainium 2) |
| `many_numbers_are_picked_by_two_digits` | critical kernel | a mixture sorts its rows and puts them back: two small one-hot matrices, not one of all pairs |
| `the_rows_of_an_expert_are_computed_in_blocks` | critical kernel | a mixture on Trainium: the blocks have the dtypes of the whole |
| `a_program_hands_back_the_inputs_that_it_writes` | rule | a trace follows no write in place; and a kernel reads what the last write left |
| `a_sum_in_a_wider_dtype_is_a_kernel` | edge case | a tile has the dtype that the op is told |
| `a_reduction_of_few_rows_is_spread` | critical kernel | else its one row lies on one partition: 9.6 times as long (trainium 4) |
| `a_where_converts_the_side_that_it_takes` | rule | neither of its instructions does (trainium 4) |
| `a_where_beside_a_number_writes_the_dtype_of_its_cast` | edge case | one value a row is copied, and a copy has the dtype of the tile that it writes (trainium 4) |
| `a_relayout_keeps_the_dtype_of_what_it_moves` | edge case | codes in FP8 that are turned for one reader |
| `a_softmax_runs_along_whole_rows` | edge case | not behind a conv, whose rows are maps (trainium 4) |
| `a_softmax_over_a_length_without_divisors` | edge case | whisper's 51,866 entries are padded to a length that chunks divide (trainium 4) |
| `a_variance_is_never_below_0` | edge case | a group norm of equal values gave NaN (trainium 4) |
| `a_norm_takes_all_of_its_dims_as_a_row` | edge case | else its values are wrong, without an error; and it has the dtype of its input beside a float32 weight (trainium 4) |
| `a_topk_of_fewer_than_eight_writes_no_more` | edge case | `max8` finds eight (trainium 4) |
| `equal_scores_are_ranked_by_their_position` | other | a rule of the check: PyTorch leaves open which one comes first |
| `a_row_with_no_open_key_stays_finite` | edge case | a mask is added ahead of the scale, which made it infinite ([attention](../../src/voyager_compiler/backend/trainium/planner/attention.md)) |
| `values_can_have_other_features_than_keys` | edge case | two GEMMs and a softmax, as the attention's kernel has one size of head (`attention.md`) |
| `an_attention_of_one_query_can_have_a_mask_for_each_window` | edge case | no kernel takes it, so it is taken apart (attention) |
| `a_kernel_without_room_for_two_slots_has_one_each` | edge case | a layer norm of 16,384 (trainium 5) |
| `a_slice_of_a_cut_dim_lies_in_one_tile` | edge case | or is whole tiles (trainium 5) |
| `an_op_that_fits_no_tile_runs_on_the_cpu` | rule | instead of stopping the compile, and a warning names it (fusion 3.5) |

## The `Program` class

`program/test_program.py`

| Test | Kind | What it protects |
|---|---|---|
| `generate_gives_the_tokens_of_hf` | edge case | and its logits, for a prompt below a block, of one, and with a tail |
| `stages_share_the_fake_quant_of_an_operand` | rule | calibrating one stage calibrates the others |
| `eval_stops_all_observers_but_the_gradients` | rule | what each mode observes |
| `prefill_writes_the_split_cache` | edge case | whole chunks to the main cache, the tail to the residual |
| `freeze_bakes_the_weights_once` | rule | and quantizes them no more |
| `a_split_cache_is_stored_quantized` | rule | the step that completes a chunk quantizes it in a branch, right values; a rewrite of its `where` ahead of the fold stops the compile |
| `frozen_split_cache_generates_alike` | edge case | frozen reads of a cache are computed anew behind a completed chunk, and for a prompt that runs no prefill |
| `prefill_alone_returns_every_logit` | rule | a program may have one stage |
| `state_dict_keeps_the_model_names` | rule | a checkpoint loads into the program |
| `stages_may_quantize_differently` | rule | only what is alike is shared |
| `derived_fake_quants_follow_the_shared_ones` | rule | a bias's scale comes from the shared ones |
| `convert_bakes_the_inference_graphs` | rule | a converted program does not train |
| `convert_shares_block_quantized_weights` | rule | two stages read one set of codes and scales |

## Train, convert, compile, generate (slow; two need a GPU)

`program/test_compiled_generation.py`

| Test | Kind | What it protects |
|---|---|---|
| `a_trained_program_generates_alike_in_each_form` | rule | prepared, converted or frozen, and compiled; under six schemes, KIVI's cache in 2 bits among them |
| `decode_of_several_tokens` | rule | a step of four fills four slots of the residual |
| `a_prompt_longer_than_the_window_is_stored` | rule | in the decode's codes |
| `the_index_of_a_sparse_attention_is_stored` | rule | beside its latent keys |
| `a_prefill_attends_its_own_keys_through_the_window` | rule | not the cache |
| `gpu_replay_generates_the_cpu_tokens` | rule | a decode step replayed as a CUDA graph |
| `lowered_kivi_cache_runs_on_gpu` | rule | a decode over a cache in 2 bits |

## How `--debug` grades a stage that keeps a state

`program/test_starting_state.py`

| Test | Kind | What it protects |
|---|---|---|
| `stages_start_from_the_state_the_model_gives` | rule | not from what calibration left |
| `a_small_step_on_a_large_state_is_graded_itself` | rule | a wrong step on right latents is found |
| `a_state_that_is_made_anew_is_graded_whole` | edge case | its change says nothing |
| `what_a_program_leaves_in_its_state_is_graded` | rule | a missing write, or one too many, that no output shows |
