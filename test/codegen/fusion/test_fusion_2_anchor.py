"""Pattern tests, category 2 of README.md: one strong anchor with
a prologue and/or an epilogue.

By anchor kind: GEMM (R2.2-R2.7, with the matrix output as the stream,
split K, operand decode, a training step's norm statistics, and ops beside
it, R2.11), conv (R2.8), GEMV on the MVM and on the vector unit, an
SpMM-corrected GEMM, a norm or softmax anchor (R2.9) and a conv with a pool
in its tail (R2.10).
Each test compiles end to end with ``benchmark_fusion`` off (merges
decided by legality and DRAM saving, no pricing) and checks numerics, the
final grouping (every candidate merge made or refused for legality,
none for cost) and each kernel's DRAM bytes against the tensor sizes
(``fusion_record.assert_pattern``).

    python -m pytest test/codegen/fusion/test_fusion_2_anchor.py
"""

import pytest
import torch
import torch.nn.functional as F

from voyager_compiler import Program, Stage, get_default_quantizer
from voyager_compiler.program import GRADIENT
from voyager_compiler.quantization import TRAINING

from fusion_common import CALIBRATION_RUNS
from fusion_record import (
    ALL,
    MATRIX_OPS,
    TAIL,
    assert_pattern,
    grouping,
    kernel_of,
    op_kind,
    ops_of_kind,
    stacked_kernels,
    upstream_matrix_op,
)
from pattern_templates import (
    BF16,
    CI_LAYOUT,
    OUTLIER_META,
    SCHEMES,
    SMALL_SCRATCHPAD_BYTES,
    TRAINING_MATRIX_INPUTS,
    TRAINING_SPECS,
    Case,
    Conv,
    Gemm,
    Linears,
    Pointwise,
    SparseGemm,
    accelerator,
    bf16,
    compile_pattern,
    heads,
)

# The tiny GEMM at each array: rows, K and N.
SMALL_GEMM = {16: (32, 128, 64), 32: (32, 128, 64), 64: (64, 256, 128)}
# The membership refusal a kxk conv gives its input's quantize, by design.
KXK_PROLOGUE = ("membership", "a conv wider than one tap takes no prologue")
# A K the search must split into rounds on SMALL_SCRATCHPAD_BYTES.
SPLIT_K_DEPTH = 2048
# The vector GEMV's split K with a layer_norm: its K tile is whole lane
# groups, at least 64 deep, so the weight tile of 256 x 64 bf16 is 32 KiB
# and, double-buffered, fills SMALL_SCRATCHPAD_BYTES.  Twice that leaves
# room for the norm's tiles and still splits K.
VECTOR_GEMV_SPLIT_K_SCRATCHPAD = 2 * SMALL_SCRATCHPAD_BYTES
# The scale on eager attention's scores.
SCORE_SCALE = 0.125
HEADS = 4
# The GEMM an op beside it shares an input with: rows, and K = N, which
# the 2 MiB scratchpad cuts along N.
BESIDE_ROWS, BESIDE_SIDE = 128, 512
# The output features of that GEMM when they are not its K.
NARROW_FEATURES = 256
# Output features other than its K for which the search cuts N by a clear
# margin: the fastest tiling that keeps N whole is 48% slower.
WIDE_FEATURES = 1024
# A conv's input channels and image side, beside whose input an op reads
# it.
WINDOWED_CHANNELS, WINDOWED_SIDE = 64, 16
# An image side that is no whole number of 4-wide windows: four of them
# cover 16 of its 18 rows and columns.
SHORT_PATCH_SIDE = 18
# The not-built refusals of a chain beside a matrix op on an operand whose
# load is not a plain tile.
TRANSPOSED_WEIGHT = ("legal passes", "its weight, loaded transposed")
UNEVEN_CONV_INPUT = (
    "legal passes",
    "whose tiles do not cover each element once",
)
# A full amax beside that GEMM over twice the rows, on the smallest
# scratchpad that cuts both M and N and keeps the GEMM and the amax in one
# kernel (at 128 KiB they split).
FULL_AMAX_ROWS = 256
FULL_AMAX_SCRATCHPAD = 256 * 1024
# A row statistic scaling a GEMM's activation: rows, K and N.
ROW_STAT_SHAPE = (128, 256, 512)
# A scratchpad on which the search cuts a 3x3 conv over a 32x32 image into
# row tiles, and that image's side.
ROW_TILE_SCRATCHPAD = 128 * 1024
ROW_TILE_SIDE = 32
# The rows and width of a training step's activations.
TRAINING_ROWS, TRAINING_WIDTH = 64, 256


def block(scheme):
    """The MX block of ``scheme``: one array row (``quantize_mx`` along the
    last axis, block = OC_DIMENSION)."""
    return SCHEMES[scheme].array


def gemm(
    rule,
    scheme,
    epilogue=None,
    prologue=None,
    epilogue_sides=0,
    prologue_sides=0,
    bias=False,
    shape=None,
    config=None,
    expect=None,
    **kwargs,
):
    """A ``Gemm`` case: ``rule`` names it, the tiny GEMM of ``scheme``'s
    array (or ``shape``: rows, K, N), with ``epilogue_sides`` side inputs
    of the product's shape and ``prologue_sides`` of ``x``'s."""
    rows, contraction, features = shape or SMALL_GEMM[SCHEMES[scheme].array]
    if config is not None:
        kwargs["config"] = accelerator(SCHEMES[scheme], **config)

    def inputs():
        return (
            bf16(rows, contraction),
            *(bf16(rows, contraction) for _ in range(prologue_sides)),
            *(bf16(rows, features) for _ in range(epilogue_sides)),
        )

    return Case(
        rule,
        lambda: Gemm(
            contraction,
            features,
            prologue,
            epilogue,
            bias=bias,
            prologue_sides=prologue_sides,
        ),
        inputs,
        scheme,
        kwargs,
        expect if expect is not None else {"merged": ALL},
    )


def split_k(
    rule, scheme, epilogue=None, epilogue_sides=0, config=None, **kwargs
):
    """A ``gemm`` case whose K the search must split into rounds; ``config``
    holds further ``AcceleratorConfig`` fields."""
    rows = 64
    return gemm(
        rule,
        scheme,
        epilogue,
        epilogue_sides=epilogue_sides,
        shape=(rows, SPLIT_K_DEPTH, SCHEMES[scheme].array),
        config={"scratchpad_size": SMALL_SCRATCHPAD_BYTES, **(config or {})},
        **kwargs,
    )


GEMM_PROLOGUES = [
    gemm(
        "R2.2: prologue relu + quantize",
        "I8",
        prologue=lambda q, x: F.relu(x),
    ),
    gemm(
        "R2.2: prologue x*g + quantize_mx",
        "MI8",
        prologue=lambda q, x, g: x * g,
        prologue_sides=1,
    ),
    gemm(
        "R2.2: transposing prologue",
        "F8",
        prologue=lambda q, x: x.t().contiguous().t() * 0.5,
    ),
    gemm(
        "R2.2: activation prologue",
        "BF",
        prologue=lambda q, x: F.silu(x),
    ),
]


@pytest.mark.parametrize("case", GEMM_PROLOGUES, ids=lambda c: c.test_id)
def test_gemm_prologue(case, tmp_path):
    """R2.2: a pointwise prologue (and the quantize the scheme puts on the
    GEMM's input) joins the GEMM: a vector pass writing scratch, then the
    matrix pass."""
    assert_pattern(case.run(tmp_path), **case.expect)


def kernels_with(run, kinds):
    """The kernels holding an op of one of ``kinds`` (short op names), a
    graph op or one fusion created (a copy of a producer)."""
    return [
        kernel["name"]
        for kernel in run.kernels
        if any(
            (op_kind(run, op) or run.created.get(op)) in kinds
            for op in kernel["ops"]
        )
    ]


def gemm_kernels_with(run, kinds):
    """The kernels holding a matrix-class op and an op of one of
    ``kinds``."""
    return sorted(
        set(kernels_with(run, kinds)) & set(kernels_with(run, MATRIX_OPS))
    )


def readers_of_one_producer(count, producer):
    """``count`` linears of 64 reading one value, ``producer(x)``."""

    def body(q, linears, x):
        shared = producer(x)
        return tuple(linear(shared) for linear in linears)

    return Case(
        f"R2.3: a producer copied into {count} GEMMs",
        lambda: Linears([(64, 64)] * count, body),
        lambda: (bf16(64, 64),),
    )


def test_producer_read_by_two_gemms_is_their_prologue(tmp_path):
    """R2.3: ``s = x*0.5`` read by two sibling linears (bf16): the two
    stack, a merge, which runs before any copy, and ``s``, now read by one
    kernel, joins it as its prologue: one kernel."""
    run = readers_of_one_producer(2, lambda x: x * 0.5).run(tmp_path)
    (kernel,) = run.kernels
    assert stacked_kernels(run) == [kernel], grouping(run)
    assert_pattern(run, merged=["mul"])


def test_producer_copied_into_two_gemms_one_through_a_transpose(tmp_path):
    """R2.3: ``s = x*0.5`` read by two matmuls (bf16), one of them through
    a transpose, so they read ``s`` two ways and do not stack: no merge is
    left, so ``s`` is copied into each as its prologue (one pointwise op,
    two readers), and ``s`` never goes to DRAM."""

    def body(q, linears, x):
        shared = x * 0.5
        return linears[0](shared), linears[1](shared.t())

    case = Case(
        "R2.3: a producer copied into two GEMMs",
        lambda: Linears([(64, 64)] * 2, body),
        lambda: (bf16(64, 64),),
    )
    run = case.run(tmp_path)
    holders = gemm_kernels_with(run, {"mul"})
    assert len(holders) == 2, f"not copied: {grouping(run)}"
    assert_pattern(run, merged=None)


@pytest.mark.parametrize(
    "count,producer,why",
    [
        (5, lambda x: x * 0.5, "five readers, over the cap of four"),
        (
            2,
            lambda x: _long_chain(x),
            "a producer of 31 ops, over the 30-op limit",
        ),
    ],
    ids=["five_readers", "31_ops"],
)
def test_producer_not_copied(count, producer, why, tmp_path):
    """R2.3: no copy when the limits forbid it: more than 4 readers or
    more than 30 ops.  At most one GEMM kernel holds the producer."""
    run = readers_of_one_producer(count, producer).run(tmp_path)
    holders = gemm_kernels_with(run, {"mul", "add"})
    assert len(holders) <= 1, f"{why}: copied into {holders}"
    assert_pattern(run, merged=None)


def test_pointwise_reading_a_reduction_joins_stacked_linears(tmp_path):
    """R2.3: ``x / x.sum(-1, keepdim=True)`` read by two sibling
    linears.  Merges run before any copy: the sum joins the divide, its
    reader, and the two linears stack, so the divide has one reader and
    the sum and the divide are the stack's prologue: one kernel, which
    reads ``x`` once and writes no quotient."""
    case = readers_of_one_producer(2, lambda x: x / x.sum(-1, keepdim=True))
    run = case.run(tmp_path)
    (kernel,) = run.kernels
    assert stacked_kernels(run) == [kernel], grouping(run)
    assert_pattern(run, merged=["sum_1", "div"])


def _long_chain(x):
    """31 pointwise ops on ``x``."""
    for step in range(31):
        x = x * 0.5 if step % 2 else x + 1.0
    return x


def bert_output(q, y, r):
    """bert's output block on the product: ``h = layer_norm(y + r)``,
    returned (the next block's residual) and quantized for the next
    block's linears."""
    h = F.layer_norm(y + r, y.shape[-1:])
    return h, *q.qmx(h, block("NF4"))


def llama_residual(q, y, r):
    """Llama's attention output on the product (o_proj's result): the
    residual sum ``h = r + y``, returned (the residual stream), and
    ``rms_norm(h)`` quantized for the MLP's linears."""
    h = r + y
    return h, *q.qmx(F.rms_norm(h, h.shape[-1:]), block("NF4"))


GEMM_EPILOGUES = [
    gemm(
        "R2.4: epilogue add + relu",
        "E4",
        epilogue=lambda q, y, r: F.relu(y + r),
        epilogue_sides=1,
    ),
    gemm(
        "R2.4: channel scale",
        "P8",
        epilogue=lambda q, y: y * q.channel_scale,
    ),
    # The side input is twice as wide as the product, so the epilogue
    # reads a true window of it.
    Case(
        "R2.4: fetch-0 slice operand",
        lambda: Gemm(128, 64, epilogue=lambda q, y, r: y * r[:, :64]),
        lambda: (bf16(32, 128), bf16(32, 128)),
        "MI8",
        expect={"merged": ALL},
    ),
    gemm(
        "R2.4: activation + quantize_mx",
        "MI8",
        epilogue=lambda q, y: q.qmx(F.gelu(y), block("MI8")),
    ),
    gemm(
        "R2.4: quantize_mx",
        "NF4",
        epilogue=lambda q, y: q.qmx(y, block("NF4")),
    ),
    gemm(
        "R2.4a: an extra output",
        "BF",
        epilogue=lambda q, y: (F.relu(y), q.quantize(F.relu(y))),
    ),
    gemm(
        "R2.4 on the matrix output: dequantize, relu, quantize",
        "I8",
        epilogue=lambda q, y: q.quantize(F.relu(y)),
    ),
    gemm(
        "R2.4 on the matrix output: tensor - stream",
        "BF",
        epilogue=lambda q, y, r: r - y,
        epilogue_sides=1,
    ),
    gemm(
        "R2.4 on the matrix output: mac",
        "BF",
        epilogue=lambda q, y, r: 0.5 * y + r,
        epilogue_sides=1,
    ),
    gemm(
        "R2.6: norm after the last K step",
        "BF",
        epilogue=lambda q, y: F.layer_norm(y, y.shape[-1:]),
    ),
    gemm(
        "R2.6: softmax + quantize_mx",
        "NF4",
        epilogue=lambda q, y: q.qmx(torch.softmax(y, -1), block("NF4")),
    ),
    gemm(
        "R2.6: row sum with N = OC",
        "BF",
        epilogue=lambda q, y: y.sum(-1, keepdim=True),
        shape=(64, 256, 64),
    ),
    gemm(
        "R2.6: row sum with N > OC",
        "BF",
        epilogue=lambda q, y: y.sum(-1, keepdim=True),
        shape=(64, 256, 256),
    ),
    gemm(
        "R2.7: qmx(relu(linear_mx(qmx(x*g)) + r))",
        "MI8",
        prologue=lambda q, x, g: x * g,
        epilogue=lambda q, y, r: q.qmx(F.relu(y + r), block("MI8")),
        prologue_sides=1,
        epilogue_sides=1,
    ),
    gemm(
        "R2.6: residual add, layer_norm and quantize_mx (bert's output block)",
        "NF4",
        epilogue=bert_output,
        epilogue_sides=1,
    ),
    gemm(
        "R2.6: residual sum returned, rms_norm and quantize_mx (Llama's "
        "o_proj)",
        "NF4",
        epilogue=llama_residual,
        epilogue_sides=1,
    ),
    gemm("R2.4 operand decode: MX + codebook", "NF4"),
]


@pytest.mark.parametrize("case", GEMM_EPILOGUES, ids=lambda c: c.test_id)
def test_gemm_epilogue(case, tmp_path):
    """R2.4-R2.7: the epilogue joins the GEMM; pointwise ops ride the
    matrix pass, a norm, softmax or reduction takes its own vector pass in
    the same kernel."""
    assert_pattern(case.run(tmp_path), **case.expect)


def test_a_qmx_tile_never_cuts_a_block(tmp_path):
    """R2.4b: a ``quantize_mx`` epilogue's tile holds whole blocks: on a
    scratchpad that makes the search cut N, every tile of the quantized
    result is a whole number of 64-element blocks.  The input's quantize
    stays apart, refused by DRAM: merged, the kernel's searched tiling
    moves more DRAM than the two apart."""
    nf4_block = block("NF4")
    rows, depth, features = 64, 256, 512
    case = gemm(
        "R2.4b: qmx epilogue on a cut tile",
        "NF4",
        epilogue=lambda q, y: q.qmx(y, nf4_block),
        shape=(rows, depth, features),
        config={"scratchpad_size": SMALL_SCRATCHPAD_BYTES},
    )
    run = case.run(tmp_path)
    (product,) = ops_of_kind(run, *MATRIX_OPS)
    (quantize,) = [
        reader
        for reader in run.graph.readers(product)
        if op_kind(run, reader) == "quantize_mx"
    ]
    quantized = kernel_of(run, quantize)
    outputs = [
        sizes
        for name, sizes in quantized["tile_sizes"].items()
        if quantized["buffers"][name]["kind"] == "output" and sizes
    ]
    # The data tile is the widest output; the scales hold one per block.
    data = max(outputs, key=lambda sizes: sizes[-1])
    assert features // data[-1] > 1, f"precondition: N not cut: {data}"
    cut = [] if data[-1] % nf4_block == 0 else [(quantized["name"], data)]
    assert not cut, f"tiles cutting a block: {cut}"
    assert_pattern(run, merged=TAIL, refused=("DRAM", ""))


def test_subtracting_a_dequantized_side_operand(tmp_path):
    """R2.5: ``y - dq(r)`` runs on the hardware as the stage-0 mac with
    the negated scale (a Sphinx SystemC probe of ``x - 0.25*r``), so
    the GEMM, the side dequantize and the subtract are one kernel and the
    result is right."""
    case = gemm(
        "R2.5: y - dq(r)",
        "NF4",
        epilogue=lambda q, y, r: y - q.dequantize(r),
        epilogue_sides=1,
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


class ResidualBlocks(torch.nn.Module):
    """A resnet stage in small: a basic block, a downsample block and an
    identity block, 64 channels on 8x8, each a 3x3 conv pair with a
    residual add and relu.  Under MXNF4 with ``--residual fp8_e4m3`` the
    first block's sum has one output (the downsample block's input) and
    the second's two (fp8 for the residual, MX for the next conv)."""

    def __init__(self, channels=64):
        super().__init__()

        def conv(stride=1, size=3):
            return torch.nn.Conv2d(
                channels, channels, size, stride, size // 2, bias=True
            )

        self.a1, self.a2 = conv(), conv()
        self.b1, self.b2, self.down = conv(2), conv(), conv(2, 1)
        self.c1, self.c2 = conv(), conv()

    def forward(self, x):
        x = F.relu(self.a2(F.relu(self.a1(x))) + x)
        x = F.relu(self.b2(F.relu(self.b1(x))) + self.down(x))
        return F.relu(self.c2(F.relu(self.c1(x))) + x)


def test_nf4_residual_blocks(tmp_path):
    """R2.5: under MXNF4 an fp8 residual's dequantize and add
    ride the conv's matrix pass when the sum has one output; with two
    outputs (fp8 + MX) the split takes 3 passes either way, so no grouping
    is claimed: competing merges go by DRAM saving."""
    case = Case(
        "R2.5: NF4 basic, downsample and identity blocks",
        ResidualBlocks,
        lambda: (bf16(1, 64, 8, 8),),
        "NF4",
        {"residual": True},
    )
    assert_pattern(case.run(tmp_path), merged=None)


class BlockIntoNextConv(torch.nn.Module):
    """resnet's basic block into the next block's first conv, 64 channels
    on 8x8: ``c(relu(a2(relu(a1(x))) + x))``.  Under MXNF4 with
    ``--residual fp8_e4m3`` the block's sum has one output, the MX input of
    the next conv."""

    def __init__(self, channels=64):
        super().__init__()
        self.a1, self.a2, self.c = (
            torch.nn.Conv2d(channels, channels, 3, 1, 1) for _ in range(3)
        )

    def forward(self, x):
        return self.c(F.relu(self.a2(F.relu(self.a1(x))) + x))


def test_nf4_residual_sum_with_one_output_rides_the_conv(tmp_path):
    """R2.5: under MXNF4 with an fp8 residual, a block's sum read
    only by the next conv's MX quantize: the residual's dequantize, the
    add, the relu and that quantize join the second conv's kernel."""
    case = Case(
        "R2.5: NF4 basic block, its sum one output",
        BlockIntoNextConv,
        lambda: (bf16(1, 64, 8, 8),),
        "NF4",
        {"residual": True},
    )
    run = case.run(tmp_path)
    (add,) = ops_of_kind(run, "add")
    (relu,) = [r for r in run.graph.readers(add) if op_kind(run, r) == "relu"]
    (quantize,) = run.graph.readers(relu)
    residual = [
        operand
        for operand in run.graph.nodes[add].inputs
        if op_kind(run, operand) == "dequantize"
    ]
    conv = upstream_matrix_op(run, add)
    assert residual and conv, f"precondition: {add} reads {residual}, {conv}"
    assert_pattern(run, merged=[conv, *residual, add, relu, quantize])


def eager_scores(q, query, key, attention_mask):
    """``softmax(query @ key^T * scale + mask)``: eager attention's scores."""
    scores = torch.matmul(query, key.transpose(-1, -2)) * SCORE_SCALE
    return torch.softmax(scores + attention_mask, -1)


def test_eager_attention_scores_are_one_group(tmp_path):
    """R2.6: eager attention's QK^T, scale, mask and softmax are one
    group: the scale and mask ride the matrix pass, the softmax takes its
    launches."""
    case = Case(
        "R2.6: eager scores (scale, mask, softmax)",
        lambda: Pointwise(eager_scores),
        lambda: (bf16(1, HEADS, 64, 64), bf16(1, HEADS, 64, 64), bf16(64, 64)),
        "BF",
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def softmax_backward_into_key_gradient(q, query, scores_grad, probs, sums):
    """Training attention's softmax backward ``dS = (dP*P - P*rowsum(dP*P))
    * scale``, given the row sums, read as the weight of the key-gradient
    matmul ``query^T @ dS``."""
    softmax_grad = (scores_grad * probs - probs * sums) * SCORE_SCALE
    return torch.matmul(query.transpose(-2, -1), softmax_grad)


def test_softmax_backward_joins_the_key_gradient_gemm(tmp_path):
    """R2.2 (training): the softmax backward's pointwise ops, each reading
    kernel inputs, and the query's transpose are the key-gradient GEMM's
    prologue: one kernel."""
    case = Case(
        "R2.2: softmax backward into the key gradient",
        lambda: Pointwise(softmax_backward_into_key_gradient),
        lambda: (
            bf16(1, HEADS, 64, 64),
            bf16(1, HEADS, 64, 64),
            torch.softmax(bf16(1, HEADS, 64, 64), -1),
            bf16(1, HEADS, 64, 1),
        ),
        "BF",
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


class ResidualNormLoss(torch.nn.Module):
    """A training step's loss in Llama's form: the residual sum ``h = r +
    o(a)`` of a projection, rms-normed and scored against a target,
    ``mean(rms_norm(h) * target)``."""

    def __init__(self, width):
        super().__init__()
        self.o = torch.nn.Linear(width, width, bias=False)

    def forward(self, a, residual, target):
        h = residual + self.o(a)
        return (F.rms_norm(h, h.shape[-1:]) * target).mean()


@pytest.mark.parametrize("scheme", list(TRAINING_SPECS))
def test_training_norm_statistics_join_the_forward_gemm(scheme, tmp_path):
    """R2.6 in a training step under the CI training schemes (FP8 with
    delayed scaling, MXFP4), forward, loss and backward quantized as
    ``compile_model.py --stage training`` quantizes them: the forward
    projection, the residual add and the norm's row statistics are one
    kernel.  The loss and the gradients written in place are checked
    against the uncompiled program's."""
    activation, error = TRAINING_SPECS[scheme]
    config = accelerator(
        SCHEMES[scheme],
        matrix_input_dtypes=(
            SCHEMES[scheme].matrix_inputs
            + TRAINING_MATRIX_INPUTS.get(scheme, ())
        ),
    )
    torch.manual_seed(0)
    model = ResidualNormLoss(TRAINING_WIDTH).to(BF16).train()
    batch = tuple(bf16(TRAINING_ROWS, TRAINING_WIDTH) for _ in range(3))
    quantizer = get_default_quantizer(
        input_activation=activation, weight=activation, error=error
    )
    program = Program(
        model,
        quantizer,
        {},
        training=Stage(model, batch),
        config=config,
    )
    program.calibrate([[(TRAINING, batch, {})]] * CALIBRATION_RUNS)
    program.convert(optimizer=torch.optim.AdamW)
    with torch.no_grad():
        program.transform(keep_fp32=False, **CI_LAYOUT)
    run = compile_pattern(program, GRADIENT, scheme, tmp_path)
    # The norm's row mean keeps its rows; the loss's mean is one value.
    (row_mean,) = [
        name for name in ops_of_kind(run, "mean") if run.graph.nodes[name].shape
    ]
    projection = upstream_matrix_op(run, row_mean)
    assert projection, f"precondition: no projection reaches {row_mean}"
    assert_pattern(run, merged=[projection, row_mean])


SPLIT_K = [
    split_k(
        "R2.4 split K: relu",
        "BF",
        epilogue=lambda q, y: F.relu(y),
    ),
    split_k(
        "R2.4 split K: residual",
        "I8",
        epilogue=lambda q, y, r: y + r,
        epilogue_sides=1,
    ),
    split_k(
        "R2.4 split K: quantized output",
        "NF4",
        epilogue=lambda q, y: q.qmx(y, block("NF4")),
    ),
    split_k(
        "R2.4 split K: fp32 accumulation",
        "BF",
        config={"accumulation_dtype": "float32"},
    ),
    split_k("R2.4 split K: bias", "BF", bias=True),
    split_k(
        "R2.4 split K: a tensor add + relu",
        "BF",
        epilogue=lambda q, y, r: F.relu(y + r),
        epilogue_sides=1,
    ),
    split_k(
        "R2.4 split K: an activation",
        "BF",
        epilogue=lambda q, y: F.silu(y),
    ),
    split_k("R2.4 operand decode: double-buffered accumulator", "NF4"),
    # Merged, the kernel's search picks a tiling that moves more DRAM than
    # the two apart, so the residual add and the norm stay apart, refused
    # by DRAM.
    split_k(
        "R2.6 split K: residual add, then layer_norm (bert's output block)",
        "NF4",
        epilogue=lambda q, y, r: F.layer_norm(y + r, y.shape[-1:]),
        epilogue_sides=1,
        expect={"merged": None, "refused": ("DRAM", "")},
    ),
]


@pytest.mark.parametrize("case", SPLIT_K, ids=lambda c: c.test_id)
def test_split_k(case, tmp_path):
    """R2.4 split K: the whole chain -- the input's quantize (a prologue
    vector pass writing scratch the matrix pass reads, InputController.h),
    the GEMM and its epilogue -- is one kernel, unless the merge moves more
    DRAM than its sides apart (``case.expect``).  The search must split K
    here."""
    run = case.run(tmp_path)
    split = [
        k
        for k in run.kernels
        if any(p["runs_when"] != "every step" for p in k["passes"])
    ]
    assert split, "precondition: the search did not split K"
    assert_pattern(run, **case.expect)


def beside_case(rule, body, rows=BESIDE_ROWS, features=BESIDE_SIDE, **kwargs):
    """A ``Linears`` case: ``body(q, linears, x)`` around one linear of
    ``BESIDE_SIDE`` to ``features``, ``x`` of ``rows`` rows."""
    return Case(
        rule,
        lambda: Linears([(BESIDE_SIDE, features)], body),
        lambda: (bf16(rows, BESIDE_SIDE),),
        kwargs=kwargs,
    )


def gemm_kernel_cut(run, rows, features=BESIDE_SIDE):
    """The one kernel of ``run`` and how many tiles its GEMM's result
    (``out0``, ``rows`` by ``features``) is cut into along M and N."""
    assert len(run.kernels) == 1, f"not one kernel: {grouping(run)}"
    (kernel,) = run.kernels
    tile_rows, tile_features = kernel["tile_sizes"]["out0"]
    return kernel, rows // tile_rows, features // tile_features


@pytest.mark.parametrize("features", [BESIDE_SIDE, WIDE_FEATURES])
def test_a_sibling_runs_beside_the_gemm_on_the_last_n_step(features, tmp_path):
    """R2.11: ``y = x*2`` feeds the linear and is returned as ``y*3``.
    ``y*3`` reads a value along K and nothing the GEMM's result reaches,
    so it runs beside the GEMM on its input's tiles, once per tile: on the
    last step along N (the search cuts N), where its tile is stored, for
    N equal to K or not.  One kernel, three passes: ``V[mul]`` every
    step, ``V[mul]`` on the last N step only, ``M[linear]`` every step;
    ``y*3`` written once."""

    def body(q, linears, x):
        y = x * 2
        return linears[0](y), y * 3

    case = beside_case("R2.11: y*3 beside l(y)", body, features=features)
    run = case.run(tmp_path)
    kernel, _, n_tiles = gemm_kernel_cut(run, BESIDE_ROWS, features)
    assert n_tiles > 1, "precondition: the search did not cut N"
    passes = kernel["passes"]
    assert [(p["units"], p["ops"]) for p in passes] == [
        ("vector", ["mul"]),
        ("vector", ["mul_1"]),
        ("matrix", ["linear_default"]),
    ]
    prologue, beside, matrix = passes
    assert prologue["runs_when"] == matrix["runs_when"] == "every step"
    assert "last" in beside["runs_when"], beside["runs_when"]
    assert beside["count"] == kernel["steps"] // n_tiles
    assert_pattern(run, merged=ALL)


def test_a_chain_on_a_plainly_loaded_weight_merges(tmp_path):
    """R2.11: ``matmul(x*2, w), w*3``: the GEMM layout here stores the
    weight ``[K, N]`` as ``w`` is, so the matmul loads plain tiles of
    ``w`` and ``w*3`` runs beside it on them: one kernel, ``w*3`` written
    once."""
    case = Case(
        "R2.11: w*3 beside matmul(x*2, w)",
        lambda: Pointwise(lambda q, x, w: (torch.matmul(x * 2, w), w * 3)),
        lambda: (
            bf16(BESIDE_ROWS, BESIDE_SIDE),
            bf16(BESIDE_SIDE, NARROW_FEATURES),
        ),
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def test_a_chain_on_a_transposed_weight_stays_apart(tmp_path):
    """R2.11: ``matmul(x*2, w.t()), w*3``: the GEMM layout here stores the
    weight ``[K, N]``, so the matmul's load transposes ``w [N, K]``, and
    ``w*3`` would read that transposed tile, not a plain tile of ``w``:
    the planner does not build it beside the matmul.  Two kernels, the
    refusal not built, naming the transposed weight."""
    case = Case(
        "R2.11: w*3 beside matmul(x*2, w.t())",
        lambda: Pointwise(lambda q, x, w: (torch.matmul(x * 2, w.t()), w * 3)),
        lambda: (
            bf16(BESIDE_ROWS, BESIDE_SIDE),
            bf16(NARROW_FEATURES, BESIDE_SIDE),
        ),
    )
    run = case.run(tmp_path)
    assert len(run.kernels) == 2, grouping(run)
    assert_pattern(run, merged=None, refused=TRANSPOSED_WEIGHT)


def test_a_row_amax_runs_beside_the_gemm(tmp_path):
    """R2.11: the row amax of ``y = x*2`` beside ``l(y)``: a reduction on
    the input's tiles, run on the last N step of each row tile, which the
    search cuts along N; one kernel, the amax written once."""

    def body(q, linears, x):
        y = x * 2
        return linears[0](y), y.abs().amax(-1, keepdim=True)

    run = beside_case("R2.11: row amax beside l(y)", body).run(tmp_path)
    _, _, n_tiles = gemm_kernel_cut(run, BESIDE_ROWS)
    assert n_tiles > 1, "precondition: the search did not cut N"
    assert_pattern(run, merged=ALL)


def test_a_full_amax_beside_the_gemm_folds_across_its_steps(tmp_path):
    """R2.11: the amax of all of ``y = x*2`` beside ``l(y)`` (delayed
    scaling's statistic): on a scratchpad that cuts M and N, the amax
    runs on the last N step of each of its tiles and folds its partials
    across them; the GEMM's kernel holds it, the amax written once.  The
    ``mul`` stays apart: merged, the kernel moves more DRAM than the two
    apart, which the unpriced rule refuses."""

    def body(q, linears, x):
        y = x * 2
        return linears[0](y), y.abs().amax()

    run = beside_case(
        "R2.11: full amax beside l(y)",
        body,
        rows=FULL_AMAX_ROWS,
        config=accelerator(SCHEMES["BF"], scratchpad_size=FULL_AMAX_SCRATCHPAD),
    ).run(tmp_path)
    (linear,) = ops_of_kind(run, *MATRIX_OPS)
    kernel = kernel_of(run, linear)
    tile_rows, tile_features = kernel["tile_sizes"]["out0"]
    m_tiles = FULL_AMAX_ROWS // tile_rows
    n_tiles = BESIDE_SIDE // tile_features
    assert m_tiles > 1 and n_tiles > 1, "precondition: M and N not cut"
    (absolute,) = ops_of_kind(run, "abs")
    (amax,) = ops_of_kind(run, "amax")
    assert_pattern(run, merged=(linear, absolute, amax))


def test_a_chain_on_no_reduction_axis_runs_with_the_epilogue(tmp_path):
    """R2.11: ``r = mean(x*x)`` per row scales the linear's activation and
    ``exp(r)*3`` is returned.  The exp chain reads nothing the GEMM's
    result reaches, but no value along K either, so it runs with the
    epilogue on the result's tiles, reading ``r`` as the prologue made
    it: one kernel of four passes, every step -- ``V[mul, mean]``,
    ``V[mul]``, ``M[linear]``, ``V[exp, mul]`` -- the mean computed
    once."""
    rows, depth, features = ROW_STAT_SHAPE

    def body(q, linears, x):
        r = (x * x).mean(-1, keepdim=True)
        return linears[0](x * r), torch.exp(r) * 3

    case = Case(
        "R2.11: a row statistic's chain in the epilogue",
        lambda: Linears([(depth, features)], body),
        lambda: (bf16(rows, depth),),
    )
    assert_pattern(
        case.run(tmp_path),
        merged=ALL,
        passes=("linear", {("vector", "every"): 3, ("matrix", "every"): 1}),
    )


# A conv over 3 channels (an image's first layer), built whole.
STEM_CONV = Case(
    "R2.8b: 3-channel stem, one tile",
    lambda: Conv(3, 16, 3, epilogue=lambda q, y: F.relu(y)),
    lambda: (bf16(1, 3, 16, 16),),
    "E4",
    expect={"merged": TAIL, "refused": KXK_PROLOGUE},
)

CONVS = [
    Case(
        "R2.8: kxk conv + dequantize + relu + quantize",
        lambda: Conv(16, 16, 3, epilogue=lambda q, y: q.quantize(F.relu(y))),
        lambda: (bf16(1, 16, 8, 8),),
        "I8",
        expect={"merged": TAIL, "refused": KXK_PROLOGUE},
    ),
    Case(
        "R2.8: stride 2",
        lambda: Conv(16, 16, 3, 2, epilogue=lambda q, y: F.relu(y)),
        lambda: (bf16(1, 16, 8, 8),),
        "E4",
        expect={"merged": TAIL, "refused": KXK_PROLOGUE},
    ),
    Case(
        "R2.8: 1x1 stride-2 downsample",
        lambda: Conv(16, 32, 1, 2, epilogue=lambda q, y: F.relu(y)),
        lambda: (bf16(1, 16, 8, 8),),
        "P8",
    ),
    Case(
        "R2.8: 1x1 conv takes a prologue",
        lambda: Conv(16, 16, 1, prologue=lambda q, x: F.relu(x)),
        lambda: (bf16(1, 16, 8, 8),),
        "MI8",
    ),
    Case(
        "R2.8: im2col stem with relu_",
        lambda: Conv(3, 64, 7, 2, epilogue=lambda q, y: F.relu_(y)),
        lambda: (bf16(1, 3, 32, 32),),
        "NF4",
        {"im2col": True},
    ),
]


@pytest.mark.parametrize("case", CONVS, ids=lambda c: c.test_id)
def test_conv(case, tmp_path):
    """R2.8: a conv takes a pointwise epilogue riding its matrix pass; a
    1x1 conv follows the GEMM rules, so the input's quantize joins it as a
    prologue.  A kxk conv refuses that prologue by design, named
    by membership, and the conv and its tail are one kernel."""
    run = case.run(tmp_path)
    assert_pattern(run, **case.expect)


def test_kxk_conv_takes_no_prologue(tmp_path):
    """R2.8: a kxk conv's output tile reads a halo of the prologue's tiles,
    so the prologue is refused by membership."""
    case = Case(
        "R2.8: kxk conv prologue",
        lambda: Conv(64, 64, 3, prologue=lambda q, x: F.relu(x)),
        lambda: (bf16(1, 64, 8, 8),),
        "BF",
    )
    assert_pattern(case.run(tmp_path), merged=None, refused=KXK_PROLOGUE)


class ConvBesideItsInput(torch.nn.Module):
    """``y = x*2`` feeds a conv of ``features`` from ``WINDOWED_CHANNELS``
    and is returned as ``y*3``; ``window`` holds the conv's kernel size,
    stride and padding."""

    def __init__(self, features, window):
        super().__init__()
        kernel_size, stride, padding = window
        self.conv = torch.nn.Conv2d(
            WINDOWED_CHANNELS,
            features,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )

    def forward(self, x):
        y = x * 2
        return self.conv(y), y * 3


# Convs whose input tiles do not cover each element exactly once, by
# ``(features, (kernel size, stride, padding), image side)``: a 3x3 whose
# window is wider than its stride (the halo), a 1x1 whose stride skips
# elements, a 1x3 plain along its rows and not its columns, and a 4x4
# patch conv whose windows stop short of an 18-wide image.
UNEVEN_CONVS = {
    "3x3_64_to_64": (WINDOWED_CHANNELS, (3, 1, 1), WINDOWED_SIDE),
    "1x1_stride_2": (WINDOWED_CHANNELS // 2, (1, 2, 0), WINDOWED_SIDE),
    "1x3": (WINDOWED_CHANNELS // 2, ((1, 3), 1, (0, 1)), WINDOWED_SIDE),
    "4x4_stride_4_short": (
        WINDOWED_CHANNELS // 2,
        (4, 4, 0),
        SHORT_PATCH_SIDE,
    ),
}


def test_a_chain_on_a_1x1_conv_input_merges(tmp_path):
    """R2.11: ``y*3`` beside a 1x1 conv of ``y``: its input tiles cover
    each element of ``y`` once, plain tiles a pass beside the conv reads:
    one kernel, ``y*3`` written once."""
    case = Case(
        "R2.11: y*3 beside a 1x1 conv of y",
        lambda: ConvBesideItsInput(WINDOWED_CHANNELS // 2, (1, 1, 0)),
        lambda: (bf16(1, WINDOWED_CHANNELS, WINDOWED_SIDE, WINDOWED_SIDE),),
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


@pytest.mark.parametrize("conv", list(UNEVEN_CONVS))
def test_a_chain_on_an_uneven_conv_input_stays_apart(conv, tmp_path):
    """R2.11: ``y*3`` beside a conv of ``y`` whose input tiles do not
    cover each element once (they overlap, skip elements or stop short of
    the end): they are not plain tiles of ``y``, so the planner does not
    build ``y*3`` beside the conv: two kernels, the refusal not built,
    naming the conv's input."""
    features, window, side = UNEVEN_CONVS[conv]
    case = Case(
        f"R2.11: y*3 beside a {conv} conv of y",
        lambda: ConvBesideItsInput(features, window),
        lambda: (bf16(1, WINDOWED_CHANNELS, side, side),),
    )
    run = case.run(tmp_path)
    assert len(run.kernels) == 2, grouping(run)
    assert_pattern(run, merged=None, refused=UNEVEN_CONV_INPUT)


def test_stem_conv_is_one_tile(tmp_path):
    """R2.8b: a conv over 3 channels is built whole (toolchain tiling),
    one grid step; as any kxk conv it takes its tail and refuses its
    input's quantize (R2.8)."""
    run = STEM_CONV.run(tmp_path)
    stem = [
        k
        for k in run.kernels
        if any(run.graph.nodes[o].op.startswith("conv") for o in k["ops"])
    ]
    assert stem and all(k["steps"] in (None, 1) for k in stem), [
        (k["name"], k["grid"]) for k in stem
    ]
    assert_pattern(run, **STEM_CONV.expect)


class PatchEmbedding(torch.nn.Module):
    """vit's patch embedding: a 16x16 patch conv of a 64x64 image to 64
    features, flattened into 16 tokens, plus a position embedding."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 64, 16, 16)
        self.position = torch.nn.Parameter(torch.randn(1, 16, 64))

    def forward(self, x):
        y = self.conv(x).flatten(2).transpose(1, 2)
        return y + self.position


def test_vit_patch_embedding(tmp_path):
    """R2.8: vit's patch embedding through im2col under MXNF4: the GEMM
    takes the reshape and the position add as its epilogue, so the GEMM
    and every op after it are one kernel."""
    case = Case(
        "R2.8: vit patch embedding",
        PatchEmbedding,
        lambda: (bf16(1, 3, 64, 64),),
        "NF4",
        {"im2col": True},
    )
    assert_pattern(case.run(tmp_path), merged=TAIL)


def one_row(rule, scheme, epilogue=None, prologue=None, sides=(), **kwargs):
    """A one-row GEMV case: ``x [1, 256]`` to 128 features."""
    expect = kwargs.pop("expect", {"merged": ALL})
    return Case(
        rule,
        lambda: Gemm(256, 128, prologue, epilogue),
        lambda: (bf16(1, 256), *(bf16(*shape) for shape in sides)),
        scheme,
        kwargs,
        expect,
    )


# The vector GEMV's pass lists (RTL report, 2026-11-28).  One launch runs
# the dot product (stage-0 f0*f1 into the reducer) and its epilogue
# instruction, fed to_pipeline (TC MatrixVectorMultiply.h:146-238): stage
# 1, one fetch-2 operand at stage 2 or 3, and immediates ride it; stage 0
# takes no tensor (192-196).
ONE_DOT_PRODUCT = {("vector", "every"): 1}
# Split K: every round is one launch, its running sum added at stage 2
# from f2; the residual rides round 1 as the GEMV's bias, where f2 is free
# (177-183), as no later round has a second f2 slot or stage-0 tensor
# slot (VectorPipeline.h:256-263, 615-633).  The layer_norm reads the
# stored sum, so it is a pass of its own on the last round (a launch has
# one writer, VectorUnit.h:370-380; TC LayerNorm.h:59-291).
SPLIT_K_DOT_PRODUCT_NORM = {
    ("vector", "first"): 1,
    ("vector", "middle"): 1,
    ("vector", "last"): 2,
}
# A tanh prologue is a poly op on stages 0 and 2 (VectorPipeline.h:311-321;
# TC Common.h:84-92), which the dot product's stage 0 leaves no room for:
# a pass of its own ahead of it.
PROLOGUE_THEN_DOT_PRODUCT = {("vector", "every"): 2}


def decode_scores(q, query, key, attention_mask):
    """A decode step's ``query @ key^T * scale + mask`` for one token."""
    scores = torch.matmul(query, key.transpose(-1, -2))
    return scores * SCORE_SCALE + attention_mask


GEMVS = [
    one_row(
        "R2.4 on MVM: quantize_mx prologue + relu",
        "NF4",
        epilogue=lambda q, y: F.relu(y),
    ),
    Case(
        "R2.4 on MVM: mul, add (decode QK^T)",
        lambda: Pointwise(decode_scores),
        lambda: (bf16(1, 1, 128), bf16(1, 256, 128), bf16(1, 256)),
        "NF4",
        expect={"merged": ALL},
    ),
    one_row(
        "R2.4 on MVM: silu -> mul, quantize_mx",
        "NF4",
        epilogue=lambda q, y, u: q.qmx(F.silu(y) * u, block("NF4")),
        sides=[(1, 128)],
    ),
    Case(
        "R2.4 on MVM: head store + quantize_mx",
        lambda: Gemm(
            256,
            128,
            epilogue=lambda q, y: q.qmx(heads(y, HEADS), block("MI8")),
        ),
        lambda: (bf16(1, 1, 256),),
        "MI8",
        expect={"merged": ALL},
    ),
    one_row(
        "R2.4 on MVM: input-scale dequantize",
        "F8",
        epilogue=lambda q, y: F.relu(y),
    ),
    Case(
        "R2.4 on MVM: split K + residual, then rms_norm + quantize_mx",
        lambda: Gemm(
            SPLIT_K_DEPTH,
            256,
            epilogue=lambda q, y, r: q.qmx(
                F.rms_norm(y + r, y.shape[-1:]), block("NF4")
            ),
        ),
        lambda: (bf16(1, SPLIT_K_DEPTH), bf16(1, 256)),
        "NF4",
        {
            "config": accelerator(
                SCHEMES["NF4"], scratchpad_size=SMALL_SCRATCHPAD_BYTES
            )
        },
        expect={"merged": ALL},
    ),
    one_row(
        "R2.4 on a vector GEMV: relu",
        "BF",
        epilogue=lambda q, y: F.relu(y),
        expect={"merged": ALL, "passes": ("linear", ONE_DOT_PRODUCT)},
    ),
    Case(
        "R2.4 on a vector GEMV: split K add + norm",
        lambda: Gemm(
            SPLIT_K_DEPTH,
            256,
            epilogue=lambda q, y, r: F.layer_norm(y + r, y.shape[-1:]),
        ),
        lambda: (bf16(1, SPLIT_K_DEPTH), bf16(1, 256)),
        "BF",
        {
            "config": accelerator(
                SCHEMES["BF"], scratchpad_size=VECTOR_GEMV_SPLIT_K_SCRATCHPAD
            )
        },
        expect={
            "merged": ALL,
            "passes": ("linear", SPLIT_K_DOT_PRODUCT_NORM),
        },
    ),
    one_row(
        "R2.4 on a vector GEMV: tanh pooler prologue",
        "BF",
        prologue=lambda q, x: torch.tanh(x),
        expect={"merged": ALL, "passes": ("linear", PROLOGUE_THEN_DOT_PRODUCT)},
    ),
    Case(
        "R2.4 on a vector GEMV: head store",
        lambda: Gemm(
            256,
            128,
            epilogue=lambda q, y, b: heads((y + b) * 0.5, HEADS),
        ),
        lambda: (bf16(1, 1, 256), bf16(1, 1, 128)),
        "BF",
        # The bias rides at stage 2 from f2, the 0.5 at stage 3; one row
        # in head order is the dense row (OutputController.h:272-280).
        expect={"merged": ALL, "passes": ("linear", ONE_DOT_PRODUCT)},
    ),
]


@pytest.mark.parametrize("case", GEMVS, ids=lambda c: c.test_id)
def test_gemv(case, tmp_path):
    """R2.4 on a one-row GEMV: on the MVM under a quantized scheme (it
    feeds the vector unit only, 2.2), as a dot product on the vector unit
    in bf16; the epilogue joins it as on a GEMM."""
    assert_pattern(case.run(tmp_path), **case.expect)


def sparse(rule, epilogue=None, sides=0, expect=None, **kwargs):
    """An SpMM-corrected GEMM under llama_prefill_spmm's scheme: ``x [64,
    256]`` to 64 features, ``sides`` side inputs of the product's shape."""
    return Case(
        rule,
        lambda: SparseGemm(256, 64, 64, epilogue),
        lambda: (bf16(64, 256), *(bf16(64, 64) for _ in range(sides))),
        "SPMM",
        {"meta": OUTLIER_META, **kwargs},
        expect if expect is not None else {"merged": TAIL},
    )


SPARSE = [
    sparse("R2.4 on SpMM: the correction alone"),
    sparse("R2.4 on SpMM: + relu", lambda q, y: F.relu(y)),
    sparse(
        "R2.4 on SpMM: a tensor add",
        lambda q, y, r: y + r,
        sides=1,
    ),
    sparse("R2.4 on SpMM: an activation", lambda q, y: F.silu(y)),
    # The SpMM unit's 32-row weight-scale buffer (SpMMUnit.h:158-159)
    # bounds the GEMM's tile, which the GLU leaves free: it refuses
    # tilings, not this merge.
    sparse(
        "R2.4 on SpMM: a GLU, silu then a tensor mul",
        lambda q, y, u: F.silu(y) * u,
        sides=1,
    ),
]


@pytest.mark.parametrize("case", SPARSE, ids=lambda c: c.test_id)
def test_sparse_gemm(case, tmp_path):
    """R2.4 on SpMM: the SpMM sum takes stage 0 and f1 of the matrix
    pass, the epilogue packs after it.  The outlier quantize ends its own
    group (R6.1), so the GEMM and its epilogue are one kernel apart from
    it."""
    assert_pattern(case.run(tmp_path), **case.expect)


# An SpMM-corrected GEMM split along K with a residual: stage 0 adds the
# SpMM sum every round (TC MatrixOps.h:688-694; VectorPipeline.h:224-234),
# so the running sum takes stage 2 from f2 (MatrixOps.h:744-747) and the
# residual, with no adder left on the last round, rides round 1's free f2
# (RTL report, 2026-11-28): one pass per round.
SPARSE_SPLIT_K = {
    ("matrix+spmm+vector", "first"): 1,
    ("matrix+spmm+vector", "middle"): 1,
    ("matrix+spmm+vector", "last"): 1,
}


def test_sparse_gemm_residual_on_round_one(tmp_path):
    """R2.4 on SpMM: split K with a residual.  The SpMM sum holds stage 0
    every round, the running sum stage 2, so the residual rides round 1:
    one pass per round."""
    case = Case(
        "R2.4 on SpMM: + residual on round 1",
        lambda: SparseGemm(SPLIT_K_DEPTH, 64, 64, lambda q, y, r: y + r),
        lambda: (bf16(64, SPLIT_K_DEPTH), bf16(64, 64)),
        "SPMM",
        {
            "meta": OUTLIER_META,
            "config": accelerator(
                SCHEMES["SPMM"], scratchpad_size=SMALL_SCRATCHPAD_BYTES
            ),
        },
    )
    assert_pattern(
        case.run(tmp_path), merged=None, passes=("linear_mx", SPARSE_SPLIT_K)
    )


NORM_ANCHORS = [
    Case(
        "R2.9: layer_norm(x + r)*g + quantize_mx",
        lambda: Pointwise(
            lambda q, x, r, g: q.qmx(
                F.layer_norm(x + r, x.shape[-1:]) * g, block("NF4")
            )
        ),
        lambda: (bf16(64, 256), bf16(64, 256), bf16(256)),
        "NF4",
        expect={"merged": ALL},
    ),
    Case(
        "R2.9: rms_norm + quantize_mx",
        lambda: Pointwise(
            lambda q, x: q.qmx(F.rms_norm(x, x.shape[-1:]), block("NF4"))
        ),
        lambda: (bf16(64, 256),),
        "NF4",
        expect={"merged": ALL},
    ),
    Case(
        "R2.9: softmax(scale*x + mask) + quantize",
        lambda: Pointwise(
            lambda q, x, m: q.quantize(torch.softmax(x * SCORE_SCALE + m, -1))
        ),
        lambda: (bf16(64, 256), bf16(64, 256)),
        "I8",
        expect={"merged": ALL},
    ),
]


@pytest.mark.parametrize("case", NORM_ANCHORS, ids=lambda c: c.test_id)
def test_norm_or_softmax_anchor(case, tmp_path):
    """R2.9: a norm or softmax anchors its pointwise prologue and
    epilogue; the reduced dim is whole in the tile."""
    assert_pattern(case.run(tmp_path), **case.expect)


def test_norm_and_its_reader_merge(tmp_path):
    """R2.9c: ``rms_norm(x) * g`` with ``g`` as large as ``x``: the merge is
    legal and fits, so with no cost check it stands (its speed is a speed
    test, ``test_fusion_8_speed.py``)."""
    case = Case(
        "R2.9c: rms_norm(x)*g, g[512, 1024]",
        lambda: Pointwise(lambda q, x, g: F.rms_norm(x, x.shape[-1:]) * g),
        lambda: (bf16(512, 1024), bf16(512, 1024)),
        "BF",
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


def test_training_batch_norm_runs_on_the_host(tmp_path):
    """R2.9b: a training ``batch_norm`` normalizes by the batch's own
    statistics, which no vector-unit chain computes (its decomposition is
    for inference only), so by the placement rules it runs on the host, in
    no kernel."""
    case = Case(
        "R2.9b: batch_norm(x, training=True)",
        lambda: Pointwise(
            lambda q, x: F.batch_norm(x, None, None, training=True) * 2.0
        ),
        lambda: (bf16(4, 16, 8, 8),),
        "BF",
    )
    run = case.run(tmp_path)
    norms = [n for n, v in run.graph.nodes.items() if "batch_norm" in v.op]
    assert norms, f"no batch_norm in the graph: {grouping(run)}"
    in_kernels = [n for n in norms if kernel_of(run, n) is not None]
    assert not in_kernels, f"batch_norm runs in a kernel: {grouping(run)}"
    assert_pattern(run, merged=None)


def test_softmax_over_a_leading_dim_is_rewritten(tmp_path):
    """R2.9: the toolchain's softmax runs over the last dim only
    (Softmax.h:29), so a softmax over dim 0 is rewritten into an amax, an
    exp-sum and a divide, vector reductions that are one kernel."""
    case = Case(
        "R2.9: softmax over dim 0",
        lambda: Pointwise(lambda q, x: torch.softmax(x * 0.5, 0)),
        lambda: (bf16(64, 256),),
        "BF",
    )
    assert_pattern(case.run(tmp_path), merged=ALL)


POOLS = [
    Case(
        "R2.10: global avg pool",
        lambda: Conv(
            16,
            16,
            1,
            epilogue=lambda q, y: F.adaptive_avg_pool2d(F.relu(y), 1),
        ),
        lambda: (bf16(1, 16, 8, 8),),
        "MI8",
    ),
    Case(
        "R2.10: max pool on a whole tile",
        lambda: Conv(
            64, 64, 3, epilogue=lambda q, y: F.max_pool2d(F.relu(y), 2)
        ),
        lambda: (bf16(1, 64, 8, 8),),
        "BF",
    ),
    Case(
        "R2.10: a pool after split K, on the last round",
        lambda: Conv(
            1024, 64, 1, epilogue=lambda q, y: F.avg_pool2d(F.relu(y), 2)
        ),
        lambda: (bf16(1, 1024, 8, 8),),
        "NF4",
        {
            "config": accelerator(
                SCHEMES["NF4"], scratchpad_size=SMALL_SCRATCHPAD_BYTES
            )
        },
    ),
    Case(
        "R2.10: a pool after hardtanh",
        lambda: Conv(
            16,
            16,
            1,
            epilogue=lambda q, y: F.adaptive_avg_pool2d(
                F.hardtanh(y, 0.0, 6.0), 1
            ),
        ),
        lambda: (bf16(1, 16, 8, 8),),
        "MI8",
    ),
]


@pytest.mark.parametrize("case", POOLS, ids=lambda c: c.test_id)
def test_conv_with_a_pool_in_its_tail(case, tmp_path):
    """R2.10: the conv anchors and the pool is a later vector pass on the
    conv's tile; with the 1x1 convs here the input's quantize joins as a
    prologue, so the whole chain is one kernel."""
    assert_pattern(case.run(tmp_path))


def test_a_pool_across_a_cut_tile_stays_apart(tmp_path):
    """R2.10: a pool whose windows cross a cut tile stays apart: a 3x3
    conv cut into row tiles on a 128 KiB scratchpad, then a 3x3 stride-2
    max pool, refused by fit.  The 16 channels pad to the 64x64 array, so
    the conv's weight alone takes 72 KiB."""
    case = Case(
        "R2.10: a pool across a cut tile",
        lambda: Conv(
            16,
            16,
            3,
            epilogue=lambda q, y: F.max_pool2d(F.relu(y), 3, 2, 1),
        ),
        lambda: (bf16(1, 16, ROW_TILE_SIDE, ROW_TILE_SIDE),),
        "BF",
        {
            "config": accelerator(
                SCHEMES["BF"], scratchpad_size=ROW_TILE_SCRATCHPAD
            )
        },
    )
    run = case.run(tmp_path)
    (conv,) = ops_of_kind(run, "conv2d")
    # The conv's result is NHWC: its tile's rows are dim 1.
    tile_rows = kernel_of(run, conv)["tile_sizes"]["out"][1]
    assert tile_rows < ROW_TILE_SIDE, "precondition: no row tiles"
    assert_pattern(run, merged=None, refused=("fit", ""))
