"""Slots, room and counters, and the time of a kernel on the RTL
(``backend/voyager/planner/README.md``, sections 6 and 7)."""

import pytest
import torch
import torch.nn.functional as F
from fusion_record import assert_pattern
from helpers import (
    BF16,
    SMALL_SCRATCHPAD_BYTES,
    accelerator,
    bf16,
    compile_model,
    conv,
    positive,
)

from voyager_compiler.hardware_config import AcceleratorConfig


def gate(x):
    return F.silu(x[:, :64]) * x[:, 64:]


# Slots


def test_one_or_two_tiles_in_flight(tmp_path):
    """Two for a step of one pass: its store comes a step later, that of the
    last step behind the loop. One for a step of two passes."""
    run = compile_model(torch.relu, (positive(2048, 512),), tmp_path / "one")
    assert (len(run.kernels), run.nest.count("async_store")) == (1, 2)
    run = compile_model(gate, (positive(16384, 128),), tmp_path / "two")
    assert (len(run.kernels), run.nest.count("async_store")) == (1, 1)


def test_a_result_takes_the_place_of_a_tile_with_little_room(tmp_path):
    """Else the gate runs as two kernels, which load and store 0.66 MB where
    one does 0.39 MB."""
    config = accelerator(None, scratchpad_size=128 << 10, scratchpad_banks=4)
    run = compile_model(gate, (positive(1024, 128),), tmp_path, config=config)
    assert len(run.kernels) == 1


def test_small_buffers_fill_the_bank_that_two_slots_leave_open(tmp_path):
    """The operands of the GEMM and the tile that it hands to the norm take 6.5
    of the 16 banks for each of their two slots, and the output tile takes the
    last two.  The weight of the norm and its mean squares have room only in
    the half bank that is left open."""
    model = torch.nn.Sequential(
        torch.nn.Linear(512, 1024, bias=False),
        torch.nn.RMSNorm(1024, eps=1e-6),
    )

    compiled = compile_model(model, (bf16(512, 512),), tmp_path, "BF16")

    (kernel,) = compiled.kernels
    assert kernel["tile_sizes"]["out"] == [128, 1024]
    assert sorted(kernel["slots"].values()) == [1, 1, 1, 2, 2, 2]


def test_a_tile_that_a_later_step_reads_keeps_its_place(tmp_path):
    """The GEMM reads ``y`` again for each part of the features."""

    def f(x, weight):
        y = x + x
        return torch.relu(x), y @ weight, y - y

    # The array may cut the features of 4 rows.
    config = accelerator(
        None, scratchpad_size=SMALL_SCRATCHPAD_BYTES, accumulation_distance=4
    )
    inputs = positive(4, 256), positive(256, 144)
    run = compile_model(f, inputs, tmp_path, config=config)
    assert run.ops == [["relu"], ["add", "matmul", "sub"]]


def test_a_tile_that_an_op_is_computed_from_again_keeps_its_place(tmp_path):
    """``exp`` runs once for the product and once more for the difference."""

    def f(x):
        y = torch.exp(torch.sigmoid(x))
        return y - y * x

    config = accelerator(None, scratchpad_size=32 << 10)
    run = compile_model(f, (positive(8, 32, 96),), tmp_path, config=config)
    assert run.ops == [["sigmoid", "exp", "mul", "sub"]]


# Limits


def test_a_merge_without_a_tile_that_fits_is_refused(tmp_path):
    """The sum goes back to its whole row, 128 KiB on a scratchpad of 64."""

    def f(x):
        return F.relu(x).sum(-1, keepdim=True) * x

    config = accelerator("BF16", scratchpad_size=SMALL_SCRATCHPAD_BYTES)
    inputs = (bf16(2, 64 * 1024),)
    run = compile_model(f, inputs, tmp_path, "BF16", config, priced=False)
    assert len(run.kernels) >= 2
    assert_pattern(run, merged=None, refused=("fit", ""))


def test_a_kernel_has_31_counters(tmp_path):
    """The sum of 32 inputs would need one for each load."""

    def f(*inputs):
        return sum(inputs[1:], start=inputs[0])

    inputs = tuple(bf16(64, 256) for _ in range(32))
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, merged=None, refused=("legal passes", "counters"))


def test_a_new_state_waits_for_the_load_of_the_old_one(tmp_path):
    """The new state is stored where a part of the old one is loaded from, and
    is not computed from it: only a wait of its own keeps their order."""

    def f(state, x):
        new = torch.relu(x)
        out = torch.sigmoid(state[:, :128]) + new[:, :128]
        state.copy_(new)
        return out

    inputs = positive(64, 256), positive(64, 256)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert len(run.kernels) == 1
    text = (run.folder / "synchronized.txt").read_text()
    ahead, _ = text.split("voyager.async_store(%relu_tile, %inputs_0,")
    assert "voyager.async_wait(%inputs_0_tile_loaded, 1)" in ahead


# Time


# Sphinx, the SoC whose RTL ran the kernels below, with DRAM as its testbench
# moves it: no wait for an access, and a bandwidth (GB/s) that nothing waits on.
SPHINX = AcceleratorConfig(
    vector_unit_dtype=BF16,
    accumulation_dtype="bfloat16",
    matrix_input_dtypes=("lut4_to_int6",),
    pe_array_size=(64, 64),
    scratchpad_size=2 << 20,
    scratchpad_offset=256 << 10,
    scratchpad_banks=16,
    scratchpad_word_bytes=32,
    input_buffer_size=512,
    weight_buffer_size=576,
    accum_buffer_size=256,
    double_buffered_accum_buffer=True,
    matrix_vector_lanes=128,
    reducer_lanes=32,
    accumulator_lanes=32,
    frequency=1.0,
    dram_access_latency=0,
    dram_bandwidth=1e9,
)


@pytest.fixture(scope="module")
def on_sphinx(tmp_path_factory):
    """Two blocks of a ResNet, 64 channels on 8 x 8. The next conv reads the
    second sum, and so does its residual."""

    class Blocks(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a1, self.a2, self.b1, self.b2, self.c1 = (
                conv(64, 64, 3) for _ in range(5)
            )

        def forward(self, x):
            x = F.relu(self.a2(F.relu(self.a1(x))) + x)
            y = F.relu(self.b2(F.relu(self.b1(x))) + x)
            return self.c1(y) + y

    # A fixture of a module is made ahead of the test's own seed.
    torch.manual_seed(0)
    folder = tmp_path_factory.mktemp("sphinx")
    inputs = (bf16(1, 64, 8, 8),)
    return compile_model(
        Blocks(), inputs, folder, "MXNF4", SPHINX, residual=True
    )


def records_of(run, kernel):
    """What the estimator counts for each unit of a kernel."""
    return {
        record.resource[0]: record
        for record in run.schedule.records
        if record.kind == "compute" and record.node_name == kernel
    }


def test_a_conv_kernel_takes_as_long_as_on_the_soc(on_sphinx):
    """A pass of the matrix unit and two of the vector unit: 5,456 cycles on
    the RTL, with the done interrupt off. 4,668 of them are the kernel's. The
    others are the CPU's ahead of the first load (695: 12 resets of counters and
    3 of buffers) and behind the last wait (93: 3 waits that were over).

    The matrix pass is done when its last row has gone through the array, two
    cycles for each row and one for each column (192), and is stored (256).

    The prediction may stay below by what the model leaves out: 1,000 cycles
    that the testbench waits ahead of the stores, 21 until it sees them, and of
    the last pass 54 that it runs longer than its 288 and 2 that it starts
    late."""
    (kernel,) = [k for k in on_sphinx.kernels if k["name"].startswith("b2")]
    units = [one["units"] for one in kernel["passes"]]
    assert units == ["matrix", "vector", "vector"]
    matrix = records_of(on_sphinx, "b2")["mma"]
    assert matrix.done - matrix.end == 192 + 256
    predicted = round(kernel["pred_ms"] * 1e6)
    assert 0 <= 4668 - predicted <= 1000 + 21 + 54 + 2


def test_a_riding_pass_pays_the_launch(on_sphinx):
    """The vector half of the matrix pass (dequantize, add) fills the pipeline
    ahead of its first store and drains it behind the last one: 55 + 4 cycles on
    the RTL. From its first row it takes its 256 stores and the 32 cycles of a
    launch."""
    riding = records_of(on_sphinx, "c1_fused")["vector"]
    assert riding.rides
    assert riding.done - riding.compute_start == 256 + 32
