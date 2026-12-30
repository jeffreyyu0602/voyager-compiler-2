"""Compile a model for Voyager or a Trainium core.

    python scripts/compile_model.py <model> <quantization and compile flags>
        --model_output_dir <dir> [--target voyager|trn2|trn3]

``<model>`` names a family in ``scripts/models`` (any ``torchvision.models``
name is the torchvision family).  The family loads and quantizes the model;
``voyager_compiler.driver`` calibrates, converts, transforms and compiles
its programs.  This script prints the estimator's ``[report]`` lines under
``--report`` and, under ``--debug``, grades the compile: every converted GEMM
against its prepared one (``check_conversion``), every compiled kernel against
its grouped kernel (``check_kernels``), and what each compiled program gives and
leaves in its states against the converted one (``check_results``).
"""

import argparse
import logging
import os
import sys

# PyTorch takes large arrays in pages of 2 MB: the system clears each page, and
# in pages of 4 KB that takes longer than most ops on the array.
os.environ.setdefault("THP_MEM_ALLOC_ENABLE", "1")

import torch
from models import family_class
from torch.utils._pytree import tree_flatten

from voyager_compiler import (
    add_compile_args,
    add_quantization_args,
    get_default_quantizer,
)
from voyager_compiler.codegen.bufferize import (
    BEYOND_LIMIT,
    FAR_OFF,
    findings,
    grade_output,
    grade_state,
)
from voyager_compiler.driver import (
    TRAINIUM_TARGETS,
    accelerator_config,
    compile_model,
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
# What whole programs give and leave in their states -- each transformed
# program against the converted one, each grouped graph against the graph
# before fusion, each compiled program against the reference -- is graded the
# same way, each output as its program's logical dtype at its program's limit,
# but only printed: tiling reassociates a reduction, so a bfloat16 accumulation
# lands a few mantissa bits from the reference, and every requantization after
# it turns such a difference into flipped codes.  Only where a compiled program
# is off by as much as the values themselves (``FAR_OFF``), or by a NaN, is it a
# finding.
# A quantized program's GEMMs are also compared before and after the conversion
# (``conversion_check.py``), each alone on the same values.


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
            "Grade the compile: every converted GEMM against its prepared "
            "one, every compiled kernel on the values its grouped kernel "
            "read, and what the compiled programs give and leave in their "
            "states against the converted ones, where only an error as large "
            "as the values counts, since rounding adds up over a program.  "
            "Re-running is expensive on a large model, so this verification "
            "is off by default."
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
        "--full_size",
        action="store_true",
        help=(
            "Compile a world action model for the pictures of its policy, not "
            "for the smaller ones with which its check takes minutes."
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
    """Parse ``argv`` with the named family's options added.

    Returns:
        ``(args, family class)``.
    """
    parser = make_parser()
    known, _ = parser.parse_known_args(argv)
    family = family_class(known.model)
    family.add_args(parser)
    args = parser.parse_args(argv)
    family.check_args(args, parser)
    is_quantized = any((args.activation, args.weight, args.error))
    training = args.stage == "training"
    specs = [
        spec for spec in (args.activation, args.weight, args.error) if spec
    ]
    has_block_scales = all("qs=microscaling" in spec for spec in specs)
    takes_fused = has_block_scales and args.target not in TRAINIUM_TARGETS
    is_fused = training and args.attn_implementation == "sdpa"
    if is_fused and is_quantized and not takes_fused:
        parser.error(
            "a fused attention of a training step is lowered with block "
            "scales (qs=microscaling) for Voyager, or unquantized: use eager"
        )
    if args.report and args.target in TRAINIUM_TARGETS:
        parser.error("--report estimates Voyager's latency only")
    return args, family


def print_reports(compiled, args, config):
    """Print the summaries returned by the native backend."""
    out_dir = args.report_output_dir
    if args.measurements:
        result = next(iter(compiled.graphs.values())).meta["schedule"]
        print(
            f"[report] {result.measurements} measured groups from "
            f"{args.measurements}"
        )
    for name, program in compiled.graphs.items():
        program_dir = compiled.output_dirs[name]
        if out_dir != ".":
            relative = os.path.relpath(program_dir, args.model_output_dir)
            program_dir = os.path.join(out_dir, relative)
        print(f"[report] {args.model} {name} -> {program_dir}", flush=True)
        result = program.meta["schedule"]
        print(
            f"[report] total_latency={result.total_latency} "
            f"dram_read={result.dram_read_bytes} "
            f"dram_write={result.dram_write_bytes} "
            f"cpu_latency={result.cpu_latency} "
            f"accelerator_latency={result.accelerator_latency} "
            f"kernels={len(result.rows)} groups={result.groups}",
            flush=True,
        )


def compare_results(reference, lowered, gradings):
    """Compare every output of every compiled program, and every state that it
    writes, with its reference.

    Args:
        reference: Each program's reference ``Results``, by program name.
        lowered: Each compiled program's ``Results``, by program name.
        gradings: How each program's outputs are graded, by program name
            (``Compiled.output_gradings``).

    Returns:
        One ``(program, what, Grade, detail)`` for each, in program order,
        ``what`` being ``output <index>`` or ``state <target>``, graded as its
        program grades it (``grade_output``: its logical dtype, MX codes with
        their scales when those are an output too, at the program's limit;
        ``grade_state``); the grade is None for what cannot be compared (a
        different output count, a non-tensor that differs), which ``detail``
        explains.  A state in another format is left out.
    """
    rows = []
    for name, wanted in reference.items():
        for target, old in wanted.states.items():
            new = lowered[name].states[target]
            if new is not None:
                result = grade_state(gradings[name], target, old, new)
                rows.append((name, f"state {target}", result, result.detail))
        old_flat, _ = tree_flatten(wanted.outputs)
        new_flat, _ = tree_flatten(lowered[name].outputs)
        if len(old_flat) != len(new_flat):
            detail = f"{len(old_flat)} outputs became {len(new_flat)}"
            rows.append((name, "output 0", None, detail))
            continue
        for index, (old, new) in enumerate(zip(old_flat, new_flat)):
            if not isinstance(old, torch.Tensor):
                if old != new:
                    detail = f"non-tensor output {old!r} != {new!r}"
                    rows.append((name, f"output {index}", None, detail))
                continue
            result = grade_output(gradings[name], index, old_flat, new_flat)
            detail = result.detail
            if old.shape != new.shape:
                detail = f"shape {tuple(old.shape)} became {tuple(new.shape)}"
            elif top1_agreement(old, new):
                detail += f" {top1_agreement(old, new)}"
            rows.append((name, f"output {index}", result, detail))
    return rows


def check_results(reference, results, gradings):
    """Print how closely what every compiled program gives and leaves in its
    states matches the reference's.  Rounding adds up over a program, so what
    is beyond its limit is information; from a score of ``FAR_OFF`` on it is a
    finding, marked ``WARN``.

    Args:
        reference: Each program's reference ``Results``, by program name.
        results: Each program's ``Results`` to compare, by program name.
        gradings: How each program's outputs are graded, by program name
            (``Compiled.output_gradings``).

    Returns:
        The number of findings.
    """
    count = 0
    for name, what, result, detail in compare_results(
        reference, results, gradings
    ):
        is_far = result is None or result.score >= FAR_OFF
        count += is_far
        print(f"{'WARN' if is_far else 'INFO'} {name} {what}: {detail}")
    for name, own in results.items():
        for target in (t for t, held in own.states.items() if held is None):
            print(
                f"INFO {name} state {target}: not compared, the program "
                "stores it in another format"
            )
    return count


def show_transform(reference, transformed, gradings):
    """Print what every transformed program, which no tile loop computes yet,
    gives and leaves in its states against the reference's, each marked within
    or beyond its program's limit.  The kernels are compared with this graph,
    so none of them shows a fault of it.  From a score of ``FAR_OFF`` on it is
    a finding, marked ``WARN``.

    Args:
        reference: Each program's reference ``Results``, by program name.
        transformed: Each transformed program's ``Results``, by program name.
        gradings: How each program's outputs are graded, by program name
            (``Compiled.output_gradings``).

    Returns:
        ``(rows, count)``: ``compare_results``'s rows, and the number of
        findings.
    """
    rows = compare_results(reference, transformed, gradings)
    count = 0
    for name, what, result, detail in rows:
        within = result is not None and result.passed
        is_far = result is None or result.score >= FAR_OFF
        count += is_far
        print(
            f"{'WARN' if is_far else 'INFO'} transformed {name} {what} "
            f"({'within' if within else 'beyond'} limit): {detail}"
        )
    return rows, count


def check_conversion(conversion):
    """Print the conversion check of each quantized program: how many of its
    GEMMs were compared, the largest score, and each one beyond the limit.

    Args:
        conversion: ``Compiled.conversion``.

    Returns:
        The number of findings.
    """
    count = 0
    for name, grades in (conversion or {}).items():
        failing = [(gemm, g) for gemm, g in grades if not g.passed]
        count += len(failing)
        worst = max((g.score for _, g in grades), default=0.0)
        print(
            f"{'WARN' if failing else 'PASS'} {name}: {len(grades)} converted "
            f"GEMMs compared, {len(failing)} failing, worst score {worst:.3g}"
        )
        for gemm, result in failing:
            print(f"  {BEYOND_LIMIT} {name} converted {gemm}: {result.detail}")
    return count


def check_kernels(kernels):
    """Print the kernel check of each program: a count of the kernels that
    were checked, of their results (``KernelValues.grades``) and of the
    values kernel fusion made (``KernelValues.group_grades``), each finding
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
        checked = len({kernel for kernel, *_ in check.grades})
        print(
            f"{'WARN' if failing or check.unchecked else 'PASS'} {name}: "
            f"{checked} of {checked + len(check.unchecked)} kernels checked, "
            f"{len(check.grades)} results, {failing} failing"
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
    found = check_conversion(compiled.conversion)
    found += check_kernels(compiled.kernels)
    if compiled.transformed is not None:
        compiled.transformed_grades, count = show_transform(
            reference, compiled.transformed, compiled.output_gradings
        )
        found += count
    lost = 0
    for name, buffers in (compiled.lost_writes or {}).items():
        for buffer in buffers:
            lost += 1
            print(
                f"FAIL transformed {name} no longer writes the state "
                f"{buffer} its converted program writes"
            )
    print("Compiled programs against the reference:")
    found += check_results(
        reference, compiled.lowered, compiled.output_gradings
    )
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
