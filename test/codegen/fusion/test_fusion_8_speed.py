"""Pattern tests, category 8 of README.md: speed.

Every merge priced (``benchmark_fusion``, the compiler's default), on the
cases measured on the Sphinx SoC RTL (simulated with
``sims/vcs/run_soc.py`` of https://github.com/jeffreyyu0602/sphinx; each
test names its cycles).  Each test compiles with ``benchmark_fusion`` at
the SoC geometry (``SPHINX_SOC``; the priced-record test at its scheme's
default) and checks that the merge decision matches the faster mapping the
SoC measured, and that the numerics hold.

The SoC testbench moves DRAM data at no bus cost, so its cycles count
passes, overlap, tiles and dispatches, not DRAM traffic. A case whose
measured gap is inside the merge rule's margin expects the merge: of the
options within 1 % of the fastest one's latency, the one moving the
fewest DRAM bytes wins (``pick``).

    python -m pytest test/codegen/fusion/test_fusion_8_speed.py
"""

import dataclasses

import pytest
import torch
import torch.nn.functional as F

from fusion_common import grouping
from fusion_record import (
    kernel_of,
    numerics_failures,
    refusals,
)
from pattern_templates import (
    SPHINX_SOC,
    Case,
    Gemm,
    Linears,
    Pointwise,
    bf16,
)

# The cost check on, at the geometry the SoC measured.
SPEED = {"compile_options": {"benchmark_fusion": True}, "config": SPHINX_SOC}

# The SoC geometry with DRAM as the SoC testbench moves it: no access
# latency and a bandwidth (GB/s) no transfer here waits on.
FREE_DRAM_BANDWIDTH = 1e9
SPHINX_SOC_FREE_DRAM = dataclasses.replace(
    SPHINX_SOC, dram_access_latency=0, dram_bandwidth=FREE_DRAM_BANDWIDTH
)


def speed_case(rule, model, inputs, scheme, **kwargs):
    """A case compiled at the SoC geometry with the cost check on."""
    return Case(rule, model, inputs, scheme, {**SPEED, **kwargs})


def ops_named(run, *prefixes):
    """The graph's ops (not its inputs or weights) whose name starts with
    one of ``prefixes``."""
    return [
        name
        for name, node in run.graph.nodes.items()
        if not node.is_input and name.startswith(prefixes)
    ]


def assert_same_kernel(run, *ops):
    """One kernel holds every op of ``ops``."""
    holders = {id(kernel_of(run, op)) for op in ops}
    assert (
        len(holders) == 1 and kernel_of(run, ops[0]) is not None
    ), f"{ops} are not one kernel: {grouping(run)}"


def assert_numerics(run):
    """The compiled graph computes what the uncompiled one does."""
    failures = numerics_failures(run)
    assert not failures, failures


def test_rms_norm_times_g_merges_within_the_margin(tmp_path):
    """R2.9c, ``rms_norm(x)*g`` on ``[256, 1024]`` bf16. SoC: merged 51368
    cycles, apart 51008. The merge is 0.7 % slower, because it forces the
    mul onto the norm's 32-row tile; that is inside the 1 % margin, and the
    merge saves the norm output's DRAM round trip. So the merge stands."""
    run = speed_case(
        "speed: rms_norm(x)*g",
        lambda: Pointwise(lambda q, x, g: F.rms_norm(x, x.shape[-1:]) * g),
        lambda: (bf16(256, 1024), bf16(256, 1024)),
        "BF",
    ).run(tmp_path)
    assert_same_kernel(run, *ops_named(run, "rms_norm", "mul"))
    assert_numerics(run)


def test_relu_exp_merges(tmp_path):
    """The merge rule, ``relu(exp(x))`` on ``[256, 1024]``. SoC: 34208 cycles
    merged and apart (the same passes and tiles), and the merge saves DRAM, so
    it stands."""
    run = speed_case(
        "speed: relu(exp(x))",
        lambda: Pointwise(lambda q, x: F.relu(torch.exp(x))),
        lambda: (bf16(256, 1024),),
        "BF",
    ).run(tmp_path)
    assert_same_kernel(run, *ops_named(run, "exp", "relu"))
    assert_numerics(run)


def shared_scale(q, linears, x):
    s = x * 0.5
    return tuple(linear(s) for linear in linears)


def test_producer_joins_the_shared_quantize(tmp_path):
    """R2.3 at Sphinx, ``s = x*0.5`` read by two NF4 linears. They share
    one quantize_mx of ``s``. SoC: the mul inside the qmx pass costs
    nothing (linear0's kernel takes 7303 cycles with or without it), while
    the mul stored apart takes a pass of 4456. Merged is faster by 26 %,
    so the mul and the quantize are one kernel."""
    run = speed_case(
        "speed: x*0.5 into two linears",
        lambda: Linears([(256, 256)] * 2, shared_scale),
        lambda: (bf16(256, 256),),
        "NF4",
    ).run(tmp_path)
    assert_same_kernel(run, *ops_named(run, "mul", "quantize_mx_default"))
    assert_numerics(run)


def test_add_joins_the_bigger_gemm(tmp_path):
    """R7.2, ``l0(a) + l1(b)`` with a ``[256, 256]`` product and a one-row
    product (NF4). SoC: the add riding the big GEMM's matrix pass totals
    16195 cycles; kept out of it, the add takes a pass of its own, for
    17243. The ranking's choice is faster by 6.1 %, so the add joins the
    big GEMM."""

    def body(q, linears, a, b):
        return linears[0](a) + linears[1](b)

    run = speed_case(
        "speed: an add two GEMMs could take",
        lambda: Linears([(256, 256), (256, 256)], body),
        lambda: (bf16(256, 256), bf16(1, 256)),
        "NF4",
    ).run(tmp_path)
    assert_same_kernel(run, "linears_0", *ops_named(run, "add"))
    assert_numerics(run)


class IdentityBlocks(torch.nn.Module):
    """Two basic blocks of 64 channels on 8x8; the second block's sum is
    read by a third conv and by its residual: two outputs (fp8 + MX)."""

    def __init__(self, channels=64):
        super().__init__()

        def conv():
            return torch.nn.Conv2d(channels, channels, 3, 1, 1)

        self.a1, self.a2, self.b1, self.b2, self.c1 = (
            conv(),
            conv(),
            conv(),
            conv(),
            conv(),
        )

    def forward(self, x):
        x = F.relu(self.a2(F.relu(self.a1(x))) + x)
        y = F.relu(self.b2(F.relu(self.b1(x))) + x)
        return self.c1(y) + y


@pytest.fixture(scope="module")
def identity_blocks_free_dram(tmp_path_factory):
    """The identity blocks compiled at the SoC geometry with DRAM free."""
    return speed_case(
        "speed: identity blocks, DRAM free",
        IdentityBlocks,
        lambda: (bf16(1, 64, 8, 8),),
        "NF4",
        residual=True,
        config=SPHINX_SOC_FREE_DRAM,
    ).run(tmp_path_factory.mktemp("identity_blocks"))


def compute_records(run, kernel):
    """The estimator's compute records of ``kernel``, by unit."""
    return {
        record.resource[0]: record
        for record in run.schedule.records
        if record.kind == "compute" and record.node_name == kernel
    }


def test_conv_kernel_prediction_matches_the_soc(identity_blocks_free_dram):
    """The identity blocks' conv kernel ``b2``, M[conv] then two vector passes,
    against the SoC RTL run of that mapping with DRAM free (2346 cycles).  The
    waveform shows a partial sum taking two cycles per row down the 64 x 64
    array and an input a cycle per column across it, so the matrix pass is done
    the skew, 2 x 64 + 64 = 192, plus its 256-beat store after its last row
    enters the array.  The prediction stays below the SoC by no more than the
    fixed latencies the model leaves out: the matrix pass's start (27), the
    array's own pipeline (21), its accumulator handoff (14) and 23 per vector
    pass beyond the 64-cycle launch."""
    run = identity_blocks_free_dram
    kernel = next(k for k in run.kernels if k["name"].startswith("b2"))
    units = [p["units"] for p in kernel["passes"]]
    assert units == ["matrix", "vector", "vector"], kernel["passes"]
    matrix = compute_records(run, "b2")["mma"]
    assert matrix.done - matrix.end == 192 + 256
    predicted = round(kernel["pred_ms"] * 1e6)
    assert 0 <= 2346 - predicted <= 27 + 21 + 14 + 2 * 23, predicted


def test_riding_half_pays_the_launch(identity_blocks_free_dram):
    """The vector half riding c1's conv (dequantize, add) fills the vector
    pipeline before its first store and drains it after its last, as the
    riding pass did in the SoC RTL run of these blocks (55 + 4 cycles):
    from its first row it takes its 256-beat store plus the 64-cycle
    launch."""
    run = identity_blocks_free_dram
    riding = compute_records(run, "c1_fused")["vector"]
    assert riding.rides
    assert riding.done - riding.compute_start == 256 + 64
    assert_numerics(run)


def test_prologue_quantize_joins_a_split_k_gemm(tmp_path):
    """The input quantize of a split-K GEMM (NF4, K = 2048). SoC: fused
    10136 cycles, apart 8888 + 3267 = 12155. Fused is faster by 16.6 %,
    because each K slice's quantize overlaps the matrix passes, so the
    quantize joins the GEMM's kernel."""
    run = speed_case(
        "speed: prologue under split K",
        lambda: Gemm(2048, 64),
        lambda: (bf16(64, 2048),),
        "NF4",
    ).run(tmp_path)
    (gemm,) = ops_named(run, "linear")
    rounds = {p["runs_when"] for p in kernel_of(run, gemm)["passes"]}
    assert rounds != {"every step"}, "precondition: K was not split"
    assert_same_kernel(run, *ops_named(run, "quantize_mx", "linear"))
    assert_numerics(run)


def test_benchmark_fusion_records_the_option_not_chosen(tmp_path):
    """Under ``--benchmark_fusion`` every merge is priced as it is
    tried: an op two kernels could take joins one, and the record lists
    the other with its price.  The relu between two linears could be the
    first's epilogue or the second's prologue."""

    def body(q, linears, a):
        return linears[1](F.relu(linears[0](a)))

    run = speed_case(
        "speed: benchmark records",
        lambda: Linears([(256, 256), (256, 256)], body),
        lambda: (bf16(64, 256),),
        "BF",
        config=None,
    ).run(tmp_path)
    relu = ops_named(run, "relu")[0]
    entries = [entry for entry in refusals(run) if relu in entry[1] + entry[2]]
    assert entries, f"the record lists no option for {relu}"
