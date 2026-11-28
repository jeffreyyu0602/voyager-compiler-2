"""Quantization: choose a spec per node, observe, then bake in quant/dequant.

Everything runs through PT2E (``quantize_pt2e``), configured with the
comma-separated spec strings ``QuantizationSpec.from_str`` parses.
Training -- QAT, or with the backward pass quantized too -- is set up by
``training``.  The fake-quants and the codebook fit run ops of their own,
``torch.ops.quantization.*`` (``ops``), which importing the package
registers.
"""

from voyager_compiler.quantization.fake_quantize import (
    DirectCastFakeQuantize,
    FusedAmaxObsFakeQuantize,
    GroupWiseAffineFakeQuantize,
    MXFakeQuantize,
    fake_quantize_class,
)
from voyager_compiler.quantization.gptq import (
    CACHE_RESERVE,
    compensate_weight,
    gptq,
)
from voyager_compiler.quantization.codebook_optimizer import (
    CodebookRefitter,
    Weighting,
    Histogram,
    codebook_qmaps,
    fit_codebooks,
    in_refit_window,
    load_codebooks,
    optimal_codebooks,
    refit_window,
)
from voyager_compiler.quantization.program import (
    TRAINING,
    Program,
    Stage,
)
from voyager_compiler.quantization.dtypes import (
    CodebookDtype,
    IntegerDtype,
    MinifloatDtype,
    PositDtype,
    QuantizedDtype,
    bfloat16_values,
    parse_dtype,
    stored_dtype_name,
)
from voyager_compiler.quantization.qspec import (
    DEFAULT_AMAX_HISTORY_LEN,
    QScheme,
)
from voyager_compiler.quantization.quantize_pt2e import (
    convert_pt2e,
    matrix_result_dtype,
    type_gemm_results,
    derive_bias_qparams_fn,
    fold_conv_bn_qat,
    freeze_cache_reads,
    get_default_quantizer,
    prepare_pt2e,
    prepare_qat_pt2e,
    set_batch_norm_training,
    set_training,
    sink_obs_or_fq,
    swap_matmul_inputs,
)
from voyager_compiler.quantization.sharing import (
    fake_quant_edges,
    share_fake_quants,
)
from voyager_compiler.quantization.training import (
    DEFAULT_BACKWARD_OVERRIDE,
    BACKWARD_OVERRIDES,
    TrainingQuantizers,
    TrainingStep,
    capture_training,
    disable_observers,
    gemm_partners,
    gradient_program,
    prepare_for_qat,
    prepare_training,
    return_gradients,
    update_program,
)
from voyager_compiler.quantization.quantizer.quantizer import (
    DerivedQuantizationSpec,
    QuantizationSpec,
)
from voyager_compiler.quantization.quantizer.xnnpack_quantizer_utils import (
    QuantizationConfig,
)

__all__ = [
    "CACHE_RESERVE",
    "CodebookDtype",
    "CodebookRefitter",
    "DEFAULT_AMAX_HISTORY_LEN",
    "DEFAULT_BACKWARD_OVERRIDE",
    "BACKWARD_OVERRIDES",
    "Weighting",
    "Histogram",
    "DerivedQuantizationSpec",
    "DirectCastFakeQuantize",
    "FusedAmaxObsFakeQuantize",
    "GroupWiseAffineFakeQuantize",
    "IntegerDtype",
    "MXFakeQuantize",
    "MinifloatDtype",
    "PositDtype",
    "QuantizedDtype",
    "QScheme",
    "QuantizationConfig",
    "QuantizationSpec",
    "Program",
    "Stage",
    "TRAINING",
    "TrainingQuantizers",
    "TrainingStep",
    "capture_training",
    "codebook_qmaps",
    "compensate_weight",
    "bfloat16_values",
    "convert_pt2e",
    "matrix_result_dtype",
    "type_gemm_results",
    "derive_bias_qparams_fn",
    "disable_observers",
    "fake_quant_edges",
    "fake_quantize_class",
    "fit_codebooks",
    "fold_conv_bn_qat",
    "freeze_cache_reads",
    "gemm_partners",
    "get_default_quantizer",
    "gptq",
    "gradient_program",
    "in_refit_window",
    "load_codebooks",
    "optimal_codebooks",
    "parse_dtype",
    "stored_dtype_name",
    "prepare_for_qat",
    "prepare_pt2e",
    "prepare_qat_pt2e",
    "prepare_training",
    "refit_window",
    "return_gradients",
    "set_batch_norm_training",
    "set_training",
    "share_fake_quants",
    "sink_obs_or_fq",
    "swap_matmul_inputs",
    "update_program",
]
