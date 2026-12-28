"""Compile one of the prior-work benchmark kernels measured on Trn2.

The compiler takes the kernel as a model of its own and writes its NKI to
``--out``, beside ``tensors.pt``, the values that ``runtime/check.py`` compares
it with, as ``compile_lm.py`` does for a causal LM:

    python benchmarks/trainium/compile_kernel.py --kernel layernorm \\
        --out <dir> [--target trn2] [--vector_unit_dtype float32]

The kernels and their shapes are ``scripts/models/kernels.py``'s; this
script translates its flags onto ``compile_model.py kernels``.
"""

import argparse
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../scripts")
)
import compile_model  # noqa: E402
from models.kernels import KERNELS  # noqa: E402

from voyager_compiler import DEFAULT_BENCHMARK_FUSION  # noqa: E402

TARGETS = ("trn2", "trn3")


def compile_model_argv(args):
    """The ``compile_model.py`` command line of ``args``: the kernel, its
    causal tables stored as int1."""
    argv = [
        "kernels",
        "--kernel",
        args.kernel,
        "--vector_unit_dtype",
        args.vector_unit_dtype,
        # Required by compile_model.py; a Trainium core reads none
        # (``TrainiumConfig``), so it names the kernel's unquantized dtype.
        "--matrix_input_dtype",
        args.vector_unit_dtype,
        "--target",
        args.target,
        "--model_output_dir",
        args.out,
        "--bool_mask",
    ]
    if not args.benchmark_fusion:
        argv.append("--no-benchmark_fusion")
    return argv


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kernel", choices=KERNELS, required=True)
    parser.add_argument("--target", choices=TARGETS, default="trn2")
    parser.add_argument("--vector_unit_dtype", default="float32")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--benchmark_fusion",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_BENCHMARK_FUSION,
        help="search and price every kernel merge as grouping tries it "
        "(compile_model.py's flag)",
    )
    compile_model.main(compile_model_argv(parser.parse_args()))


if __name__ == "__main__":
    main()
