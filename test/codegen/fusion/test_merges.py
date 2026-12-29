"""What may merge, and which option wins (``codegen/fusion/README.md``, sections
1 to 3)."""

import json

import pytest
import torch
import torch.nn.functional as F
from fusion_record import (
    assert_pattern,
    refusals,
)
from helpers import (
    BF16,
    SMALL_SCRATCHPAD_BYTES,
    STAGE,
    Layer,
    Linears,
    accelerator,
    bf16,
    compile_model,
    conv,
    linear,
    positive,
)

ROWS, WIDTH = 64, 256


# Which kernels may be one


def test_two_readers_of_a_value_share_a_kernel(tmp_path):
    """Also if one of them reads it through a reshape."""

    def f(x):
        return F.relu(x), torch.exp(x.reshape(4 * ROWS, WIDTH // 4) * 0.5)

    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)


def test_a_permute_between_two_kernels_does_not_part_them(tmp_path):
    def f(x, y):
        shared = F.relu(x)
        return shared * y, shared.t() * y

    inputs = bf16(WIDTH, WIDTH), bf16(WIDTH, WIDTH)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run)


def test_a_producer_of_two_gemms_is_stored_by_the_first_one(tmp_path):
    """The second GEMM loads it, transposed."""

    def body(linears, x):
        shared = x * 0.5
        return linears[0](shared), linears[1](shared.t())

    model = Linears(body, [(64, 64)] * 2)
    run = compile_model(model, (bf16(64, 64),), tmp_path, "BF16", priced=False)
    assert run.ops == [["mul", "linears_0"], ["linears_1"]]
    assert_pattern(run, merged=None)


@pytest.mark.parametrize(
    "tokens, between", [(271, None), (271, "mask"), (300, "view")]
)
def test_a_softmax_joins_the_product_whose_rows_it_reads(
    tokens, between, tmp_path
):
    """Few whole rows of the product fit on chip, and 271 is a prime: it gets
    more rows, and columns that a mask hides from the softmax, the model's own
    if it adds one. 300 rows have blocks, and get columns only."""

    def f(x, mask):
        scores = x @ x.transpose(-1, -2) * 0.125
        if between == "mask":
            scores = scores + mask
        elif between == "view":
            scores = scores.reshape(1, 2, tokens, tokens)
        return scores.softmax(-1)

    lowest = torch.finfo(BF16).min
    mask = torch.full((tokens, tokens), lowest, dtype=BF16).triu(1)
    config = accelerator("BF16", scratchpad_size=1 << 18)
    inputs = bf16(2, tokens, 64), mask
    run = compile_model(f, inputs, tmp_path, "BF16", config)
    ((product, *_, softmax),) = run.ops
    assert "matmul" in product and "softmax" in softmax


def test_a_small_producer_is_computed_in_each_kernel_that_reads_it(tmp_path):
    """The sum of a column and a row is small to load and large to store."""

    def f(column, row, a, b):
        shared = column + row
        return shared @ a, shared @ b.t()

    inputs = bf16(1024, 1), bf16(1, 256), bf16(256, 512), bf16(512, 256)
    run = compile_model(f, inputs, tmp_path)
    assert run.ops == [["add", "matmul"], ["add", "matmul_1"]]
    loaded = 2 * (1024 + 256 + 256 * 512)
    stored = 2 * 1024 * 512
    assert run.dram_bytes == pytest.approx(2 * (loaded + stored), rel=0.01)


def test_a_copy_behind_a_move_computes_what_its_reader_needs(tmp_path):
    """The second GEMM reads 32 of the 1,024 rows, and its kernel computes the
    sum for these alone."""

    def f(column, row, a, b):
        shared = column + row
        return shared @ a, shared[:32] @ b

    inputs = positive(1024, 1), positive(1, 256)
    inputs += positive(256, 512), positive(256, 512)
    run = compile_model(f, inputs, tmp_path)
    assert run.ops == [["add", "matmul"], ["add", "matmul_1"]]
    _, again = run.lines("aten.add.Tensor")
    assert "tensor<32x256xbf16>" in again


# What a matrix op takes


def test_chained_gemms_are_two_kernels(tmp_path):
    model = Linears(lambda l, x: l[1](F.relu(l[0](x))), [(WIDTH, WIDTH)] * 2)
    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, merged=None, refused=("membership", "two matrix ops"))


def test_a_norm_never_stands_ahead_of_a_gemm(tmp_path):
    model = Linears(
        lambda l, x: l[0](F.rms_norm(x, (WIDTH,))), [(WIDTH, WIDTH)]
    )
    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(model, inputs, tmp_path, "MXNF4", priced=False)
    refused = "membership", "never the prologue of a matrix op"
    assert_pattern(run, merged=None, refused=refused)


def test_a_quantize_stands_ahead_of_a_1x1_conv(tmp_path):
    """Its windows reach over no edge, also with a stride."""
    model = Layer(conv(16, 32, 1, 2), lambda layer, x: F.relu(layer(x)))
    inputs = (bf16(1, 16, 8, 8),)
    run = compile_model(model, inputs, tmp_path, "POSIT8", priced=False)
    assert_pattern(run)


def test_an_outlier_quantize_never_joins_a_matrix_op(tmp_path):
    """It joins the norm ahead of it, and not the GEMM that reads it."""

    def body(linears, x):
        return linears[0](F.rms_norm(x, x.shape[-1:]))

    model = Linears(body, [(WIDTH, 64)])
    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(model, inputs, tmp_path, "OUTLIERS", priced=False)
    refused = "membership", "an outlier quantize never joins a matrix op"
    assert_pattern(run, merged=None, refused=refused)
    assert run.ops == [
        ["rms_norm", "quantize_mx_outlier_default"],
        ["linears_0"],
    ]


# What may not merge


def test_a_merge_closing_a_cycle_is_refused(tmp_path):
    """The softmax and the add would wait for the two GEMMs between them."""

    def body(linears, x):
        shared = torch.softmax(x, -1)
        return shared + linears[1](linears[0](shared))

    model = Linears(body, [(WIDTH, WIDTH)] * 2)
    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, merged=None, refused=("cycle", ""))


def test_no_read_crosses_a_write(tmp_path):
    """The ``mul`` runs behind the write of the cache, and so would the load of
    the kernel that it shares with ``exp``."""

    class ReadThenWrite(torch.nn.Module):
        def forward(self, cache, x):
            old = torch.exp(cache.transpose(0, 1))
            cache[:, 1:2] = x.unsqueeze(1)
            return old * 2.0

    inputs = bf16(ROWS, 4, WIDTH), bf16(ROWS, WIDTH)
    run = compile_model(ReadThenWrite(), inputs, tmp_path, "BF16", priced=False)
    assert_pattern(run, merged=None, refused=("buffer write", ""))


def test_nothing_reads_a_full_reduction_in_its_kernel(tmp_path):
    """It is ready on the last tile. Both kernels load ``x`` transposed."""

    def f(x):
        turned = x.t()
        return turned / turned.abs().amax()

    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    refused = "membership", "read inside the group"
    assert_pattern(run, merged=None, refused=refused, no_host_copy=True)


def test_what_no_unit_computes_joins_nothing(tmp_path):
    """No unit takes a sine."""

    def f(x):
        return torch.exp(torch.sin(F.relu(x)))

    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    assert run.ops == [["relu"], ["exp"]]
    assert_pattern(run, merged=None)


def test_an_op_that_no_rule_names_runs_on_the_cpu(tmp_path, caplog):
    """The table of positions is resized as the model does it, in float32."""
    table = torch.randn(1, 64, 16, 16)

    def f(x, table):
        size = dict(size=(8, 12), mode="bilinear", antialias=True)
        resized = F.interpolate(table.float(), **size).to(x.dtype)
        return F.relu(x) + resized.flatten(2).transpose(1, 2)

    inputs = bf16(1, 96, 64), table.to(torch.bfloat16)
    on_cpu = ["_upsample_bilinear2d_aa"]
    run = compile_model(f, inputs, tmp_path, "BF16", on_cpu=on_cpu)
    assert "_upsample_bilinear2d_aa.vec: no unit has this op" in caplog.text
    (line,) = run.lines("aten._upsample_bilinear2d_aa.vec")
    assert "xf32>" in line
    assert run.ops == [["relu", "add"]]


def test_without_prices_no_merge_moves_more_dram(tmp_path):
    """The tiles of the linear cut its features: with the quantize in its kernel
    it would load the input in bf16 for each part."""
    model = Linears(lambda linears, x: linears[0](x), [(WIDTH, 512)])
    config = accelerator("MXNF4", scratchpad_size=SMALL_SCRATCHPAD_BYTES)
    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(model, inputs, tmp_path, "MXNF4", config, priced=False)
    assert_pattern(run, merged=None, refused=("DRAM", ""))
    assert run.ops == [["quantize_mx_default"], ["linears_0"]]


# Branches, caches, replays


def test_each_cond_branch_is_grouped_on_its_own(tmp_path):
    """The program is priced at the slower branch, here the softmax's."""

    def f(x):
        return torch.cond(
            x.sum() > 0,
            lambda x: torch.softmax(x, -1) * 2.0,
            lambda x: torch.exp(x) + 1.0,
            (x,),
        )

    inputs = (bf16(ROWS, WIDTH),)
    run = compile_model(f, inputs, tmp_path, "BF16", priced=False)
    branches = [kernel for kernel in run.kernels if kernel["in_branch"]]
    faster, slower = sorted(branches, key=lambda kernel: kernel["pred_ms"])
    assert len(faster["ops"]) == len(slower["ops"]) == 2
    assert faster["pred_ms"] < slower["pred_ms"]
    counted = {record.node_name for record in run.schedule.records}
    assert counted & set(slower["ops"]) and not counted & set(faster["ops"])
    assert not refusals(run, "membership", "cond")
    assert not refusals(run, "cost")


class Cache(torch.nn.Module):
    """Reads a cache, writes a chunk into it if there is one, and goes on with
    what it had read."""

    def __init__(self):
        super().__init__()
        self.register_buffer("cache", positive(64, 256))

    def forward(self, x, place, is_full):
        old = torch.exp(self.cache)
        new = torch.cond(
            is_full,
            lambda cache, x, place: cache.index_copy(0, place, x[:32] * 0.5),
            lambda cache, x, place: cache.clone(),
            (self.cache, x, place),
        )
        self.cache.copy_(new)
        return old * x


def test_a_cond_that_writes_a_cache_stands_behind_its_readers(tmp_path):
    """Were the write to stay between ``exp`` and ``mul``, the whole cache would
    be copied for it."""
    inputs = positive(64, 256), torch.arange(8, 40), torch.tensor(True)
    run = compile_model(Cache(), inputs, tmp_path)
    assert run.ops[0] == ["exp", "mul"]
    assert run.fused.index("voyager.kernel") < run.fused.index("scf.if")


def test_a_program_replays_its_decisions(tmp_path):
    """A stack, a copy and a permute, which the search without prices would
    choose otherwise."""

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate, self.up = (linear(256, 128) for _ in range(2))

        def forward(self, x, column, row, a, b):
            x, y = x.t(), column + row
            return F.silu(self.gate(x)) * self.up(x), y @ a, y @ b.t()

    inputs = positive(256, 16), positive(1024, 1), positive(1, 256)
    inputs += positive(256, 512), positive(512, 256)
    model = Model()
    first = compile_model(model, inputs, tmp_path / "first")
    text = (first.folder / "decisions.json").read_text()
    recorded = json.loads(text)["programs"][0]["kernels"]
    again = compile_model(
        model,
        inputs,
        tmp_path / "again",
        priced=False,
        replay={STAGE: recorded},
    )
    table = json.loads((again.folder / "kernels.json").read_text())
    assert table["replay"]["fallback"] == []
    assert again.fused == first.fused
