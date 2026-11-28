import argparse

import torch

from voyager_compiler.hardware_config import (
    DEFAULT_ACCUM_BUFFER_SIZE,
    DEFAULT_DOUBLE_BUFFERED_L2,
    DEFAULT_DRAM_ACCESS_LATENCY_NS,
    DEFAULT_DRAM_BANDWIDTH_GBS,
    DEFAULT_DRAM_ENERGY_PJ_PER_BIT,
    DEFAULT_DRAM_SIZE_GB,
    DEFAULT_FREQUENCY_GHZ,
    DEFAULT_INPUT_BUFFER_SIZE,
    DEFAULT_PARAMS_QUEUE_DEPTH,
    DEFAULT_PE_ARRAY_SIZE,
    DEFAULT_SCRATCHPAD_OFFSET,
    DEFAULT_WEIGHT_BUFFER_SIZE,
)
from voyager_compiler.quantization import (
    DEFAULT_AMAX_HISTORY_LEN,
    DEFAULT_BACKWARD_OVERRIDE,
    BACKWARD_OVERRIDES,
    parse_dtype,
)
from voyager_compiler.ops.layout import (
    DEFAULT_GEMM_LAYOUT,
    DEFAULT_TENSOR_LAYOUT,
    DEFAULT_WEIGHT_LAYOUT,
    GEMM_LAYOUTS,
    GEMM_WEIGHT_LAYOUTS,
    GEMV_LAYOUTS,
    TENSOR_LAYOUTS,
)
from voyager_compiler.codegen.fusion.kernel_fusion import (
    DEFAULT_BENCHMARK_FUSION,
)
from voyager_compiler.codegen.tiling import DEFAULT_RUNTIME_TOLERANCE
from voyager_compiler.utils import SLURM_ARGS

__all__ = [
    "TARGETS",
    "add_quantization_args",
    "add_compile_args",
    "add_layout_args",
    "add_experiment_args",
    "model_dtype",
]


# The accelerators ``--target`` names: Voyager, built from the compile
# flags, or a Trainium core (``voyager_compiler.driver``).
TARGETS = ("voyager", "trn2", "trn3")


def _float_dtype(name):
    """The PyTorch float dtype ``name`` names (``--vector_unit_dtype``,
    ``--model_dtype``): a unit computes an op in it, and a model family
    casts a model to it, so neither a quantized dtype nor an integer one
    has a meaning here.
    """
    try:
        dtype = parse_dtype(name)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise argparse.ArgumentTypeError(f"{name}: not a PyTorch float dtype")
    return dtype


def model_dtype(args) -> torch.dtype:
    """The dtype the model families cast a model to: ``--model_dtype``,
    else ``--vector_unit_dtype``."""
    if args.model_dtype is not None:
        return args.model_dtype
    return args.vector_unit_dtype


def _dtype_name(name):
    """A dtype name, as given (``--accumulation_dtype``,
    ``--matrix_input_dtype``), once it names a PyTorch or a quantized dtype
    (``parse_dtype``)."""
    try:
        parse_dtype(name)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return name


qconfig_help_string = f"""
Input arguments as a comma-separated list. The first argument must specify \
the dtype.
Subsequent arguments can be specified using either abbreviations or full names.
Abbreviations and their full names:
  - qs: qscheme
  - qmax: quant_max
  - ahl: amax_history_len
  - ax: ch_axis
  - bs: block_size
  - pot: power_2_scale
  - sr: stochastic_rounding
  - gs: global_scale

Example usage:
  --params int8,qscheme=qscheme1,quant_max=127,amax_history_len=50,\
ch_axis=0,block_size=32
or
  --params int8,qs=qscheme1,qmax=127,ahl=50,ax=0,bs=32

Parameter details:
  - dtype (str): Data type (e.g., int8, int4, fp8_e4m3, fp8_e5m2, fp4_e2m1, \
posit8_1)
  - qscheme (str): Quantization scheme
  - quant_max (float): Maximum quantization value
  - amax_history_len (int): Length of the amax history (default: \
{DEFAULT_AMAX_HISTORY_LEN})
  - ch_axis (int): Channel axis (default: 0)
  - block_size (int): Block size (default: 32)
  - power_2_scale (0/1): Round each scale to a power of two (default: 0)
  - stochastic_rounding (0/1): Round each element at random, unbiased;
    microscaling only (default: 0)
  - global_scale (0/1): Scale the whole tensor by its amax in FP32 before
    quantizing the block scales, as NVFP4 does; microscaling with a
    scale dtype only (default: 0)
"""


def _gemm_kinds(value: str):
    """The GEMM kinds a comma-separated list names."""
    kinds = tuple(value.split(","))
    if not set(kinds) <= {"fprop", "dgrad", "wgrad"}:
        raise argparse.ArgumentTypeError(
            f"{value}: expected a subset of fprop,dgrad,wgrad"
        )
    return kinds


def add_quantization_args(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument(
        "--activation",
        default=None,
        help=(
            "Activation quantization specification. Comma-separated "
            "key=value pairs "
            "using abbreviations or full names. See below for details:\n"
            + qconfig_help_string
        ),
    )
    parser.add_argument(
        "--weight",
        default=None,
        help=("Weight quantization specification. Format same as activation."),
    )
    parser.add_argument(
        "--error",
        default=None,
        help=(
            "Gradient quantization spec, in the activation's format. Setting "
            "it quantizes the backward pass too: the backward GEMMs of every "
            "quantized linear and matmul (not yet convolution)."
        ),
    )
    parser.add_argument(
        "--backward_override",
        choices=BACKWARD_OVERRIDES,
        default=DEFAULT_BACKWARD_OVERRIDE,
        help=(
            "What the backward GEMMs of a training step (--stage training) "
            "without --error read: "
            "the forward GEMMs' original operands (high_precision) or their "
            "quantized values (dequantized)."
        ),
    )
    parser.add_argument(
        "--random_hadamard_transform",
        type=_gemm_kinds,
        default=(),
        help=(
            "GEMM kinds whose two operands are rotated by a random Hadamard "
            "transform along their contraction axis before they are "
            "quantized: a comma-separated subset of fprop, dgrad, wgrad "
            "(dgrad and wgrad need --error). Microscaling specs only."
        ),
    )
    parser.add_argument(
        "--residual",
        default=None,
        help="Residual quantization specification. Format same as activation.",
    )
    parser.add_argument(
        "--calibration_steps",
        type=int,
        default=0,
        help="Number of calibration steps for PTQ",
    )
    parser.add_argument(
        "--convert_model",
        action="store_true",
        help="Whether to convert the model to quantized model.",
    )
    parser.add_argument(
        "--vector_unit_dtype",
        type=_float_dtype,
        default="bfloat16",
        help="The dtype the accelerator's vector unit computes in; an op in "
        "a dtype it does not take runs on the control CPU.",
    )
    parser.add_argument(
        "--model_dtype",
        type=_float_dtype,
        default=None,
        help="The dtype the model families cast a model to; "
        "--vector_unit_dtype's when unset.",
    )
    parser.add_argument(
        "--accumulation_dtype",
        type=_dtype_name,
        default=None,
        help="The dtype the accelerator's GEMMs accumulate in, and a "
        "quantized GEMM's bias is stored in: float32 makes a matrix-unit "
        "GEMM on 16-bit floats give float32.  --vector_unit_dtype's when "
        "unset.",
    )
    parser.add_argument(
        "--merge_linears",
        action="store_true",
        help="Merge the bias-free linears that read one input, such as q, k "
        "and v, into one GEMM whose operands share their scales.",
    )
    return parser


def add_experiment_args(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser(
            description="Run quantized inference or training."
        )
    add_quantization_args(parser)
    # ----------------------------------------------------
    # Wandb and logging arguments
    # ----------------------------------------------------
    parser.add_argument(
        "--project",
        default=None,
        help="The name of the project where the new run will be sent.",
    )
    parser.add_argument(
        "--run_name",
        default=None,
        help=(
            "A short display name for this run, which is this run will be "
            "identified in the UI."
        ),
    )
    parser.add_argument(
        "--run_id",
        default=None,
        help="A unique ID for a wandb run, used for resuming.",
    )
    parser.add_argument(
        "--sweep_config_json",
        type=str,
        default=None,
        help="Inline JSON string for W&B sweep configuration",
    )
    parser.add_argument(
        "--sweep_id",
        default=None,
        help=(
            "The unique identifier for a sweep generated by W&B CLI or Python "
            "SDK."
        ),
    )
    parser.add_argument(
        "--sweep_count",
        type=int,
        default=None,
        help="The number of sweep config trials to try.",
    )
    parser.add_argument(
        "--log_level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="WARNING",
        help="Set the logging level",
    )
    parser.add_argument(
        "--log_file",
        default=None,
        help=(
            "Set the logging file. If not specified, the log will be printed "
            "to stdout."
        ),
    )
    # ----------------------------------------------------
    # Training arguments
    # ----------------------------------------------------
    parser.add_argument("--gpu", type=int, default=None, help="GPU to use.")
    parser.add_argument(
        "--do_train", action="store_true", help="Whether to run training"
    )
    parser.add_argument(
        "--sgd", action="store_true", help="Whether to use SGD optimizer."
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.0,
        help="Ratio of warmup steps in the lr scheduler.",
    )
    parser.add_argument(
        "--num_hidden_layers",
        type=int,
        default=None,
        help="Number of Tranformer encoder layers to use.",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=0,
        help="The dimension of the low-rank matrices.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=8,
        help="The scaling factor for the low-rank matrices.",
    )
    parser.add_argument(
        "--target_modules",
        type=lambda x: x.split(","),
        default="query,value",
        help=(
            "The modules (for example, attention blocks) to apply the LoRA "
            "update matrices."
        ),
    )
    parser.add_argument(
        "--peft_model_id",
        default=None,
        help="Name of path of pre-trained peft adapter.",
    )
    # ----------------------------------------------------
    # Slurm arguments
    # ----------------------------------------------------
    subparsers = parser.add_subparsers(
        help="sub-command help", dest="execution_mode"
    )
    parser_slurm = subparsers.add_parser("slurm", help="slurm command help")
    for k, v in SLURM_ARGS.items():
        parser_slurm.add_argument("--" + k, **v)
    subparsers.add_parser("bash", help="bash command help")
    return parser


def add_layout_args(parser):
    """Add the ``transform`` data-layout options to ``parser``.

    Args:
        parser: The ``argparse.ArgumentParser`` to extend.
    """
    parser.add_argument(
        "--tensor_layout",
        choices=TENSOR_LAYOUTS,
        default=DEFAULT_TENSOR_LAYOUT,
        help="Memory order of the 4-D feature maps of conv2d, the 2-D pools "
        "and the ops connected to them: nchw (channels first, OIHW conv "
        "weights) or nhwc (channels last, HWIO conv weights). GEMM operands "
        "are not affected.",
    )
    parser.add_argument(
        "--gemm_layout",
        choices=GEMM_LAYOUTS,
        default=DEFAULT_GEMM_LAYOUT,
        help="Matrix-matrix GEMM layout in einsum form, in C (contraction), "
        "K (output features) and X (tokens): xc,kc->xk is PyTorch's, "
        "xc,ck->xk reads the weight [contraction, out]. Quote it in a "
        "shell, e.g. --gemm_layout 'xc,ck->xk'.",
    )
    parser.add_argument(
        "--gemv_layout",
        choices=GEMV_LAYOUTS,
        default=DEFAULT_GEMM_LAYOUT,
        help="Matrix-vector GEMM layout (a single activation row): "
        "xc,kc->xk or xc,ck->xk, quoted in a shell.",
    )
    parser.add_argument(
        "--weight_layout",
        choices=GEMM_WEIGHT_LAYOUTS,
        default=DEFAULT_WEIGHT_LAYOUT,
        help="How every program of the model stores the linear weights: kc "
        "[out, in] or ck [in, out]. A GEMM whose layout reads the other one "
        "loads the weight through a transpose.",
    )


def add_compile_args(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser()

    # -- memory hierarchy ---------------------------------------------------
    parser.add_argument(
        "--scratchpad_size",
        type=int,
        default=None,
        help="Total L2 SRAM size (bytes).",
    )
    parser.add_argument(
        "--scratchpad_offset",
        type=int,
        default=DEFAULT_SCRATCHPAD_OFFSET,
        help="Bytes reserved at the base of the L2 SRAM, for a program the "
        "accelerator shares the scratchpad with; allocations start above "
        "it. Must be a multiple of the bank size.",
    )
    parser.add_argument(
        "--scratchpad_banks",
        type=int,
        default=None,
        help="Number of scratchpad banks.",
    )
    parser.add_argument(
        "--scratchpad_word_bytes",
        type=int,
        default=None,
        help="Bytes in one scratchpad bank word, which a bank moves per "
        "cycle; allocations are aligned to it.",
    )
    parser.add_argument(
        "--double_buffered_l2",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_DOUBLE_BUFFERED_L2,
        help="Overlap DRAM I/O with compute (ping-pong); halves L2 for tiling.",
    )
    parser.add_argument(
        "--input_buffer_size",
        type=int,
        default=DEFAULT_INPUT_BUFFER_SIZE,
        help="Input buffer size per IC dim (# elements).",
    )
    parser.add_argument(
        "--weight_buffer_size",
        type=int,
        default=DEFAULT_WEIGHT_BUFFER_SIZE,
        help="Weight buffer size per OC dim (# elements).",
    )
    parser.add_argument(
        "--accum_buffer_size",
        type=int,
        default=DEFAULT_ACCUM_BUFFER_SIZE,
        help="Accum buffer size per OC dim (# elements).",
    )
    parser.add_argument(
        "--double_buffered_accum_buffer",
        action="store_true",
        help="Use a double-buffered accumulation buffer (matrix tiling).",
    )
    parser.add_argument(
        "--dram_size",
        type=float,
        default=DEFAULT_DRAM_SIZE_GB,
        help="DRAM capacity in GB.",
    )
    parser.add_argument(
        "--dram_bandwidth",
        type=float,
        default=DEFAULT_DRAM_BANDWIDTH_GBS,
        help="Typical mobile SoC DRAM bandwidth in GB/s.",
    )
    parser.add_argument(
        "--dram_access_latency",
        type=float,
        default=DEFAULT_DRAM_ACCESS_LATENCY_NS,
        help="DRAM access latency (ns); per-transfer cycles = latency * "
        "frequency.",
    )
    parser.add_argument(
        "--dram_energy_per_bit",
        type=float,
        default=DEFAULT_DRAM_ENERGY_PJ_PER_BIT,
        help="DRAM access energy (pJ/bit) for the reporting energy columns.",
    )
    parser.add_argument(
        "--dram_sim",
        default=None,
        help="DRAMSim3 .ini (e.g. src/voyager_compiler/dram/configs/"
        "DDR3_8Gb_x8_1866.ini): the reporting estimator prices each DMA "
        "with DRAMSim3 instead of the DRAM bandwidth / latency / energy "
        "figures. Build the simulator first with dram/build.sh.",
    )
    parser.add_argument(
        "--frequency",
        type=float,
        default=DEFAULT_FREQUENCY_GHZ,
        help="Clock frequency in GHz (with --dram_bandwidth -> bytes/cycle).",
    )
    parser.add_argument(
        "--params_queue_depth",
        type=int,
        default=DEFAULT_PARAMS_QUEUE_DEPTH,
        help="Passes a unit holds queued but not started; the CPU's dispatch "
        "of one more blocks until the oldest starts (the latency estimate).",
    )

    # -- data layout + hardware unrolling -----------------------------------
    add_layout_args(parser)
    parser.add_argument(
        "--pe_array_size",
        type=lambda x: tuple(map(int, x.split(","))),
        default=DEFAULT_PE_ARRAY_SIZE,
        help="Systolic PE array size (rows,cols), e.g. 16,16.",
    )
    parser.add_argument(
        "--matrix_input_dtype",
        nargs="+",
        type=_dtype_name,
        required=True,
        help="The dtypes the matrix unit takes its inputs in, named as "
        "--activation and --weight name them (bfloat16, fp8_e4m3, int8, "
        "lut4_to_int6, ...): a GEMM reading an operand in another runs on "
        "the control CPU.",
    )
    parser.add_argument(
        "--vector_unit_width",
        type=int,
        default=None,
        help="Vector unit lane count; defaults to the PE array columns.",
    )
    parser.add_argument(
        "--matrix_vector_unit_width",
        type=int,
        default=None,
        help=(
            "Matrix-vector unit width in elements; defaults to the PE array "
            "columns."
        ),
    )
    parser.add_argument(
        "--reducer_width",
        type=int,
        default=None,
        help="Elements the vector unit's reducer folds per cycle "
        "(REDUCER_WIDTH); defaults to the vector unit lane count.",
    )
    parser.add_argument(
        "--accumulator_width",
        type=int,
        default=None,
        help="Channels the vector unit fetches per pooling request "
        "(ACCUMULATOR_WIDTH); defaults to the vector unit lane count.",
    )

    # -- tiling / lowering --------------------------------------------------
    parser.add_argument(
        "--benchmark_fusion",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_BENCHMARK_FUSION,
        help="Search and price every kernel merge as grouping tries it, and "
        "keep it by the merge rule.  --no-benchmark_fusion prices nothing: "
        "a merge stands when it is legal and the merged kernel has a "
        "tiling, which is faster to compile and meant for tests.",
    )
    parser.add_argument(
        "--replay_decisions",
        default=None,
        metavar="JSON",
        help="Take another compile's fusion and tiling from this decisions "
        "file: each recorded kernel's ops share one kernel tiled as "
        "recorded, and the search decides only the ops none takes.  JSON "
        '{"version": 1, "programs": [{"name", "kernels": [{"anchor", '
        '"members": [{"scope", "target", "index"}], "tiling": {"kind": '
        '"matrix" with loop_orders, loop_blockings, loop_partitionings | '
        '"grid" with tile_sizes, grid}}]}]}.  A kernel that cannot be taken '
        "falls back to the search; each recorded kernel is printed as "
        '"[replay] <name>: replayed" or "[replay] <name>: fell back: '
        '<reason>".',
    )
    parser.add_argument(
        "--remove_fp32_casts",
        action="store_true",
        help="Compute in 16-bit float where the model casts up to float32, "
        "for an accelerator with no float32 datapath.",
    )
    parser.add_argument(
        "--bool_mask",
        action="store_true",
        help="Store a causal flash attention's mask table as int1 codes plus "
        "a scale, for hardware whose vector unit reads int1 (MXNF4); "
        "otherwise as the additive fill at the accumulation dtype.",
    )
    parser.add_argument(
        "--runtime_tolerance",
        type=float,
        default=None,  # -> DEFAULT_RUNTIME_TOLERANCE in build_tiler()
        help="How much longer than the fastest modeled tiling a tiling may "
        "take and still be chosen, as a fraction: latencies that close count "
        "as equal, and the one moving the fewest DRAM bytes wins.  Unused on "
        "Trainium, where the fastest tiling wins "
        f"(default: {DEFAULT_RUNTIME_TOLERANCE}).",
    )

    parser.add_argument(
        "--target",
        choices=TARGETS,
        default=TARGETS[0],
        help="The accelerator: Voyager, from the flags above, or a Trainium "
        "core, whose own config and layouts replace them.",
    )
    parser.add_argument(
        "--row_major_activations",
        action="store_true",
        help="Trainium: keep the activations between GEMMs row-major, so "
        "each GEMM transposes its own (TrainiumConfig.kmajor_activations "
        "off).",
    )
    parser.add_argument(
        "--random_weights",
        action="store_true",
        help="Build the model from its config (--model_name_or_path) with "
        "random weights, and feed it random inputs and calibration batches "
        "of the real shapes: nothing is downloaded but the config.",
    )

    # -- reporting (timing / DRAM-traffic estimator) ------------------------
    parser.add_argument(
        "--report",
        action="store_true",
        help="After compile, estimate the schedule and dump <basename>.xlsx + "
        ".perfetto.json.",
    )
    parser.add_argument(
        "--report_output_dir",
        default=".",
        help="Directory for the reporting workbook / trace.",
    )
    parser.add_argument(
        "--report_basename",
        default="schedule",
        help="Base filename for the reporting outputs.",
    )
    parser.add_argument(
        "--calib_in",
        default=None,
        help="A filled-in calibration sheet (a standalone form or a previous "
        "<basename>.xlsx): price compute ops by its RTL measurements and "
        "carry its power numbers into the Operation Table.",
    )
    return parser
