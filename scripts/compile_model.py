"""Compile a model for Voyager or a Trainium core.

    python scripts/compile_model.py <model> <quantization and compile flags>
        --model_output_dir <dir> [--target voyager|trn2|trn3]

``<model>`` names a family in ``scripts/models`` (any ``torchvision.models``
name is the torchvision family).  The family loads and quantizes the model;
``voyager_compiler.driver`` calibrates, converts, transforms and compiles
its programs.  This script prints the estimator's ``[report]`` lines under
``--report`` and, under ``--debug``, grades the compile: the transformed
programs against the converted ones (``check_transform``) and every compiled
kernel against its grouped kernel (``check_kernels``).
"""

import argparse
import logging
import os
import sys

import torch
from models import family_class
from torch.utils._pytree import tree_flatten

from voyager_compiler import (
    add_compile_args,
    add_quantization_args,
    get_default_quantizer,
)
from voyager_compiler.backend.trainium import LAYOUT
from voyager_compiler.codegen.bufferize import (
    BEYOND_LIMIT,
    findings,
    grade_output,
)
from voyager_compiler.driver import (
    TRAINIUM_TARGETS,
    accelerator_config,
    compile_model,
)
from voyager_compiler.estimator import (
    coverage,
    kernel_rows,
    load_calibration,
    report,
)
from voyager_compiler.host_matmul import host_matmuls
from voyager_compiler.timing import timed

logger = logging.getLogger()


# The rule of ``--debug``: each compiled kernel, run on the values its
# reference read, keeps each result's score -- its worst 16 x 16 tile's RMS
# error over the larger of that tile's RMS and the result's -- within its
# limit of the reference kernel's (``check_kernels``, ``Grade.score``).  A
# result beyond its limit is a finding: a warning, which does not fail the
# compile; any other error in the check raises.  A state a transformed
# program no longer writes fails it.  The last line says which:
# ``Numerics check: match | warnings (N findings) | failed (...)``.
# Whole programs' outputs -- each transformed program's against the
# converted one's, each grouped graph's against the graph's before fusion,
# each compiled program's against the reference -- are graded the same way,
# each output as its program's logical dtype at its program's limit, but
# only printed, never a finding: tiling reassociates a reduction, so a
# bfloat16 accumulation lands a few mantissa bits from the reference, and
# every requantization after it turns such a difference into flipped codes.


def top1_agreement(old, new):
    """For an output with a class or vocabulary dim, the share of positions
    whose top-1 in ``new`` agrees with the reference ``old``'s, as text;
    an empty string for any other output."""
    if not (old.is_floating_point() and old.ndim >= 2 and old.shape[-1] > 1):
        return ""
    agree = (old.argmax(-1) == new.argmax(-1)).to(torch.float64).mean()
    return f"top1_agreement={agree.item():.4f}"


def make_parser():
    """The options every family takes; a family adds its own
    (``Family.add_args``)."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model",
        help="Model to compile.",
    )
    parser.add_argument(
        "--model_name_or_path",
        default=None,
        help=(
            "Path to pretrained model or model identifier from "
            "huggingface.co/models."
        ),
    )
    parser.add_argument(
        "--task_name",
        default="sst2",
        help="Name of the task to load the dataset",
    )
    parser.add_argument(
        "--model_output_dir",
        required=True,
        help="Output directory for generated tensor files",
    )
    parser.add_argument(
        "--dump_dataset",
        action="store_true",
        help="Whether to save the dataset for later use.",
    )
    parser.add_argument(
        "--dataset_output_dir", help="Output directory for dataset files"
    )
    parser.add_argument(
        "--dump_tensors",
        action="store_true",
        help="Whether to save intermediate outputs for verification.",
    )
    parser.add_argument(
        "--host_bf16_matmul",
        choices=("auto", "fp32", "bf16"),
        default="auto",
        help=(
            "Voyager CPU execution of BF16 matrix products and convolutions. "
            "Auto uses FP32 on CPUs without native BF16. Choose fp32 to force "
            "widening or bf16 for stock PyTorch. FP32 can change calibration "
            "and dumped values. Target dtypes stay unchanged."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Grade the compile: the transformed programs against the "
            "converted ones, and every compiled kernel on the values its "
            "grouped kernel read; the compiled programs' outputs are "
            "printed.  Re-running is expensive on a large model, so this "
            "verification is off by default."
        ),
    )
    parser.add_argument(
        "--context_length",
        type=int,
        default=512,
        help="Context length for the LLM decoding.",
    )
    parser.add_argument(
        "--stage",
        default=None,
        help=(
            "The stage of the model to compile, as its family names them: "
            "a stage compiles the programs that run up to it, as one "
            "connected program.  A causal LM (clm) compiles the prefill, "
            "the decode step with the prefill that fills its cache, or a "
            "training step."
        ),
    )
    parser.add_argument(
        "--num_hidden_layers",
        type=int,
        default=None,
        help=(
            "Compile only the first N encoder/decoder layers of a Transformer "
            "(the whole model when unset).  Two is the useful minimum for "
            "calibration: a model's last layer is built differently from the "
            "ones before it -- its MLP down_proj fuses the residual quantize "
            "and stores fp8 rather than bf16 -- so a one-layer compile only "
            "ever produces the tail variant."
        ),
    )
    parser.add_argument(
        "--use_maxpool_2x2",
        action="store_true",
        help="Whether to use 2x2 maxpool for resnet18 and resnet50.",
    )
    parser.add_argument(
        "--conv2d_im2col",
        action="store_true",
        help=(
            "Rewrite every single-group conv2d with fewer input channels "
            "than the PE array has rows (--pe_array_size's first value) into "
            "im2col and a GEMM, before quantization."
        ),
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Whether to run the pytorch evaluation during compilation",
    )
    parser.add_argument(
        "--quantize_attention_mask",
        action="store_true",
        help="Whether to quantize Transformer attention mask to binary values.",
    )
    parser.add_argument(
        "--quantize_fc",
        action="store_true",
        help="Whether to quantize the fully connected layers.",
    )
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        choices=["eager", "sdpa"],
        help=(
            "HuggingFace attention module the graph is built from. Only sdpa "
            "emits a scaled_dot_product_attention node, the one the flash-"
            "attention builders lower; eager decomposes it into "
            "matmul/softmax/matmul."
        ),
    )
    parser.add_argument(
        "--no_reference",
        action="store_true",
        help=(
            "Trainium: save only the inputs and parameters in tensors.pt, "
            "not every step's result."
        ),
    )
    parser.add_argument(
        "--log_level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="WARNING",
        help="Logging level.",
    )
    add_quantization_args(parser)
    add_compile_args(parser)
    return parser


def parse_args(argv):
    """Parse ``argv`` with the named family's options added; on a Trainium
    target the layouts default to Trainium's (``LAYOUT``).

    Returns:
        ``(args, family class)``.
    """
    parser = make_parser()
    known, _ = parser.parse_known_args(argv)
    family = family_class(known.model)
    family.add_args(parser)
    if known.target in TRAINIUM_TARGETS:
        parser.set_defaults(**LAYOUT)
    args = parser.parse_args(argv)
    family.check_args(args, parser)
    training = args.stage == "training"
    if training and args.attn_implementation == "sdpa":
        parser.error("training has no fused attention backward: use eager")
    if args.report and args.target in TRAINIUM_TARGETS:
        parser.error("--report estimates Voyager's latency only")
    return args, family


def print_reports(compiled, args, config):
    """Estimate each compiled program's schedule (``--report``) and print
    its ``[report]`` line, the first program's first."""
    # Estimate the schedule of the graph the compile just produced, so
    # the workbook, its Calibration sheet and the emitted model all
    # describe one tiling -- which the sheet's frozen "Analytic
    # cyc/iter" requires.
    out_dir = args.report_output_dir
    calibration = load_calibration(args.calib_in) if args.calib_in else None
    if calibration is not None:
        print(
            f"[report] {len(calibration.measurements)} measured groups "
            f"from {args.calib_in}"
        )
    for name, program in compiled.graphs.items():
        program_dir = compiled.output_dirs[name]
        if out_dir != ".":
            relative = os.path.relpath(program_dir, args.model_output_dir)
            program_dir = os.path.join(out_dir, relative)
        print(f"[report] {args.model} {name} -> {program_dir}", flush=True)
        result = report(
            program,
            config,
            output_dir=program_dir,
            basename=args.report_basename,
            calibration=calibration,
        )
        rows = kernel_rows(result)
        # Compute kernels only: the DMA-only ones carry a key too, but
        # they are not things the RTL measures.
        groups = len({r.group for r in rows if r.group and r.ops_per_period})
        print(
            f"[report] total_latency={result.total_latency} "
            f"dram_read={result.dram_read_bytes} "
            f"dram_write={result.dram_write_bytes} "
            f"cpu_latency={result.cpu_latency} "
            f"accelerator_latency={result.accelerator_latency} "
            f"kernels={len(rows)} groups={groups} "
            f"calibrated={sum(1 for r in rows if r.calibration)} "
            f"coverage={coverage(rows, result.total_latency):.3f}",
            flush=True,
        )


def compare_outputs(reference, lowered, gradings):
    """Compare every output of every compiled program with its reference.

    Args:
        reference: Each program's reference outputs, by program name.
        lowered: Each compiled program's outputs, by program name.
        gradings: How each program's outputs are graded, by program name
            (``Compiled.output_gradings``).

    Returns:
        One ``(program, output index, Grade, detail)`` per output, in
        program order, graded as its program grades it (``grade_output``:
        its logical dtype, MX codes with their scales when those are an
        output too, at the program's limit); the grade is None for an
        output that cannot be compared (a different output count, a
        non-tensor that differs), which ``detail`` explains.
    """
    rows = []
    for name, old_output in reference.items():
        old_flat, _ = tree_flatten(old_output)
        new_flat, _ = tree_flatten(lowered[name])
        if len(old_flat) != len(new_flat):
            detail = f"{len(old_flat)} outputs became {len(new_flat)}"
            rows.append((name, 0, None, detail))
            continue
        for index, (old, new) in enumerate(zip(old_flat, new_flat)):
            if not isinstance(old, torch.Tensor):
                if old != new:
                    detail = f"non-tensor output {old!r} != {new!r}"
                    rows.append((name, index, None, detail))
                continue
            result = grade_output(gradings[name], index, old_flat, new_flat)
            detail = result.detail
            if old.shape != new.shape:
                detail = f"shape {tuple(old.shape)} became {tuple(new.shape)}"
            elif top1_agreement(old, new):
                detail += f" {top1_agreement(old, new)}"
            rows.append((name, index, result, detail))
    return rows


def show_outputs(reference, outputs, gradings):
    """Print how closely every program's ``outputs`` match the
    reference's, as information: a compiled program's output is never a
    finding.

    Args:
        reference: Each program's reference outputs, by program name.
        outputs: Each program's outputs to compare, by program name.
        gradings: How each program's outputs are graded, by program name
            (``Compiled.output_gradings``).
    """
    rows = compare_outputs(reference, outputs, gradings)
    for name, index, _, detail in rows:
        print(f"INFO {name} output {index}: {detail}")


def show_transform(reference, transformed, gradings):
    """Print every output of every transformed program, which no tile loop
    computes yet, against the reference's, as information, each marked
    within or beyond its program's limit.

    Args:
        reference: Each program's reference outputs, by program name.
        transformed: Each transformed program's outputs, by program name.
        gradings: How each program's outputs are graded, by program name
            (``Compiled.output_gradings``).

    Returns:
        ``compare_outputs``'s rows.
    """
    rows = compare_outputs(reference, transformed, gradings)
    for name, index, result, detail in rows:
        within = result is not None and result.passed
        print(
            f"INFO transformed {name} output {index} "
            f"({'within' if within else 'beyond'} limit): {detail}"
        )
    return rows


def check_kernels(kernels):
    """Print the kernel check of each program: a count of the compiled
    kernels' results (``KernelValues.grades``) and of the values kernel
    fusion made (``KernelValues.group_grades``), each finding
    (``findings``), the kernel result with the largest score
    (``Grade.score``), and each output of the grouped graph against the
    graph's before fusion, as information (``KernelValues.output_grades``).

    Args:
        kernels: Each program's ``KernelValues``, by program name.

    Returns:
        The number of findings.
    """
    count = 0
    for name, check in kernels.items():
        found = findings(check)
        count += len(found)
        failing = sum(1 for *_, g in check.grades if not g.passed)
        print(
            f"{'WARN' if failing else 'PASS'} {name}: {len(check.grades)} "
            f"kernel results, {failing} failing"
        )
        failing = sum(1 for *_, g in check.group_grades if not g.passed)
        print(
            f"{'WARN' if failing else 'PASS'} {name}: "
            f"{len(check.group_grades)} fused values, {failing} failing"
        )
        for finding in found:
            print(f"  {BEYOND_LIMIT} {name} {finding.what}: {finding.detail}")
        graded = [
            (result.score, kernel, index, result)
            for kernel, index, result in check.grades
        ]
        if graded:
            _, kernel, index, result = max(graded, key=lambda g: g[0])
            print(
                f"  WORST {name} kernel {kernel} result {index}: "
                f"{result.detail}"
            )
        for index, result in check.output_grades:
            within = "within" if result.passed else "beyond"
            print(
                f"INFO {name} grouped graph output {index} ({within} "
                f"limit): {result.detail}"
            )
    return count


def main(argv=None):
    """Compile the model ``argv`` (default ``sys.argv[1:]``) names.

    Returns:
        ``(compiled, verdict)``: what ``driver.compile_model`` compiled,
        and the ``--debug`` check's verdict, ``match``, ``warnings`` or
        ``failed`` (None without ``--debug``).
    """
    torch.manual_seed(0)
    torch.set_printoptions(sci_mode=False, precision=10)
    torch.set_grad_enabled(False)

    args, family = parse_args(sys.argv[1:] if argv is None else argv)

    logger.setLevel(getattr(logging, args.log_level))

    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    config = accelerator_config(args)
    quantizer = get_default_quantizer(
        input_activation=args.activation,
        weight=args.weight,
        bias=config.accumulation_dtype,
        error=args.error,
    )
    if args.no_matmul_quantization:
        quantizer.set_object_type(torch.ops.aten.matmul.default, None)
    with (
        timed("compile_model"),
        host_matmuls(args.target, args.host_bf16_matmul),
    ):
        compiled = compile_model(family(args, config), quantizer)

    if args.report:
        with timed("report"):
            print_reports(compiled, args, config)

    if compiled.lowered is None:
        print("Skipping output verification (pass --debug to run it)")
        return compiled, None
    reference = compiled.reference
    found = check_kernels(compiled.kernels)
    if compiled.transformed is not None:
        compiled.transformed_grades = show_transform(
            reference, compiled.transformed, compiled.output_gradings
        )
    lost = 0
    for name, buffers in (compiled.lost_writes or {}).items():
        for buffer in buffers:
            lost += 1
            print(
                f"FAIL transformed {name} no longer writes the state "
                f"{buffer} its converted program writes"
            )
    print("Compiled programs against the reference (information only):")
    show_outputs(reference, compiled.lowered, compiled.output_gradings)
    if lost:
        verdict, detail = "failed", f" ({lost} lost writes)"
    elif found:
        verdict, detail = "warnings", f" ({found} findings)"
    else:
        verdict, detail = "match", ""
    print(f"Numerics check: {verdict}{detail}")
    return compiled, verdict


if __name__ == "__main__":
    main()
