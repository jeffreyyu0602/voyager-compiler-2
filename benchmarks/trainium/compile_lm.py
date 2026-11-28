"""Compile a causal LM's prefill or decode step for one Trainium NeuronCore.

Voyager compiles the step as it would for its own accelerator -- exported,
quantized and transformed as ``scripts/compile_model.py clm`` does, tiled
under ``TrainiumModel``, bufferized and planned -- and writes ``model.txt``
to ``--out``; ``translate`` turns it into NKI there, beside ``tensors.pt``,
the value of every HBM box as the bufferized graph computes it (check the
translation with ``backend/trainium/runtime/check.py``).

    python benchmarks/trainium/compile_lm.py \\
        --model meta-llama/Llama-3.1-8B-Instruct --phase prefill \\
        --context 1024 --layers 1 --out <dir> [--target trn2] [--dtype bf16]

The attention is one flash-attention kernel (``--attention sdpa``, the
graph's ``scaled_dot_product_attention``) unless ``--attention eager``
decomposes it into matmul / softmax / matmul.

The layouts are Trainium's ``LAYOUT`` unless ``--tensor_layout``,
``--gemm_layout``, ``--gemv_layout`` or ``--weight_layout`` says otherwise
(quote a GEMM layout: ``>`` is a shell redirect); the activations between
GEMMs are K-major unless ``--row_major_activations`` keeps them row-major.

``--dtype fp8`` quantizes the linear layers' activations and weights, per
tensor, to the E4M3 Trn2 multiplies natively: the IEEE format
(``fp8_e4m3_ieee``), whose largest value is 240.  ``--dtype mxfp8`` (Trn3)
quantizes them to MXFP8 E4M3, blocks of 32 under a power-of-two scale set
the way Trn3's ``quantize_mx`` sets it, 2**(floor(log2(amax)) - 7): that is
``qmax=240``, since the offset is floor(log2(qmax)).  ``--dtype mxfp8_e5m2``
is the same in E5M2, 2**(floor(log2(amax)) - 14), ``qmax=16384``.
Attention and the rest stay BF16.

This script translates its flags onto ``compile_model.py clm``.
"""

import argparse
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../scripts")
)
import compile_model  # noqa: E402

from voyager_compiler.backend.trainium import LAYOUT  # noqa: E402
from voyager_compiler.cli_args import add_layout_args  # noqa: E402
from voyager_compiler.codegen.fusion.kernel_fusion import (  # noqa: E402
    DEFAULT_BENCHMARK_FUSION,
)

TARGETS = ("trn2", "trn3")
DTYPES = {
    "bf16": None,
    "fp8": "fp8_e4m3_ieee,qs=per_tensor_symmetric",
    "mxfp8": "fp8_e4m3,qs=microscaling,bs=32,pot=1,qmax=240",
    "mxfp8_e5m2": "fp8_e5m2,qs=microscaling,bs=32,pot=1,qmax=16384",
}


def compile_model_argv(args):
    """The ``compile_model.py`` command line of ``args``: the step at
    ``run_ci.py``'s BF16 LLM flags, the layouts given, and under a
    ``--dtype`` the linear layers alone quantized, accumulating in
    float32."""
    argv = [
        "clm",
        "--model_name_or_path",
        args.model,
        "--stage",
        args.phase,
        "--context_length",
        str(args.context),
        "--attn_implementation",
        args.attention,
        "--target",
        args.target,
        "--model_output_dir",
        args.out,
        "--remove_fp32_casts",
        "--tensor_layout",
        args.tensor_layout,
        "--gemm_layout",
        args.gemm_layout,
        "--gemv_layout",
        args.gemv_layout,
        "--weight_layout",
        args.weight_layout,
    ]
    if args.layers is not None:
        argv += ["--num_hidden_layers", str(args.layers)]
    spec = DTYPES[args.dtype]
    # Required by compile_model.py; a Trainium core reads none
    # (``TrainiumConfig``), so it names the step's GEMM dtype.
    argv += [
        "--matrix_input_dtype",
        "bfloat16" if spec is None else spec.split(",")[0],
    ]
    if spec is not None:
        argv += ["--activation", spec, "--weight", spec]
        # The core accumulates in float32 PSUM (``TrainiumConfig``), which
        # stores the bias in float32 too.
        argv.append("--quantize_linears_only")
    if args.merge_linears:
        argv.append("--merge_linears")
    if not args.benchmark_fusion:
        argv.append("--no-benchmark_fusion")
    if args.no_reference:
        argv.append("--no_reference")
    if args.row_major_activations:
        argv.append("--row_major_activations")
    return argv


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--phase", choices=("prefill", "decode"), required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--target", choices=TARGETS, default="trn2")
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument(
        "--attention", choices=("sdpa", "eager"), default="sdpa"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--merge-linears",
        action="store_true",
        help="run the linears reading one input as one GEMM "
        "(merge_sibling_linears)",
    )
    parser.add_argument(
        "--benchmark_fusion",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_BENCHMARK_FUSION,
        help="search and price every kernel merge as grouping tries it "
        "(compile_model.py's flag)",
    )
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="keep only the inputs and parameters, not every step's result",
    )
    add_layout_args(parser)
    parser.add_argument(
        "--row_major_activations",
        action="store_true",
        help="keep the activations between GEMMs row-major, so each GEMM "
        "transposes its own (TrainiumConfig.kmajor_activations off)",
    )
    parser.set_defaults(**LAYOUT)
    compile_model.main(compile_model_argv(parser.parse_args()))


if __name__ == "__main__":
    main()
