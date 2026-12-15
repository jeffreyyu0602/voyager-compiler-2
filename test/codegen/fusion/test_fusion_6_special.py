"""Pattern tests, category 6 of README.md: special groups.

An outlier quantize ends its group and never joins a matrix op, and a data
move on its kernel's inputs is not built (R6.1); its CSR is cut once for
every consumer (R6.2); a cache write joins no group (R6.3); each top-level
``cond`` branch is grouped as a module of its own (R6.4).
Each test compiles end to end with ``benchmark_fusion`` off (merges
decided by legality and DRAM saving, no pricing) and checks numerics, the
final grouping (every candidate merge made or refused for legality,
none for cost) and each kernel's DRAM bytes against the tensor sizes
(``fusion_record.assert_pattern``).

    python -m pytest test/codegen/fusion/test_fusion_6_special.py
"""

import pytest
import torch
import torch.nn.functional as F

from fusion_record import (
    assert_pattern,
    cost_refusals,
    grouping,
    kernel_of,
    numerics_failures,
    ops_of_kind,
    refusals,
)
from pattern_templates import (
    OUTLIER_META,
    OUTLIER_QUANT_MAX,
    OUTLIER_SHARE,
    OUTLIER_THRESHOLD,
    BF16,
    Case,
    Pointwise,
    SparseGemm,
    bf16,
)

ROWS, WIDTH, BLOCK = 64, 256, 64
CACHE_SLOTS = 4


class NormedSparseGemm(SparseGemm):
    """``linear_mx(quantize_mx_outlier(rms_norm(x)))``: the outlier kernel
    ``rms -> qmx_outlier`` and its consumer GEMM."""

    def forward(self, x):
        return super().forward(F.rms_norm(x, x.shape[-1:]))


class TransposedNormedSparseGemm(SparseGemm):
    """``linear_mx(quantize_mx_outlier(rms_norm(x.t())))``: the norm reads
    its kernel input through a transpose."""

    def forward(self, x):
        return super().forward(F.rms_norm(x.t(), x.shape[:1]))


class SharedCsr(torch.nn.Module):
    """One outlier quantize whose CSR two GEMMs read, to 64 and to 128
    features."""

    def __init__(self):
        super().__init__()
        self.first = SparseGemm(WIDTH, 64, BLOCK)
        self.second = SparseGemm(WIDTH, 128, BLOCK)
        self.register_buffer("codebook", self.first.codebook.clone())

    def forward(self, x):
        data, indices, indptr, scale, inliers = (
            torch.ops.quantized_ops.quantize_mx_outlier(
                F.rms_norm(x, x.shape[-1:]),
                self.codebook,
                [-1],
                BLOCK,
                OUTLIER_QUANT_MAX,
                threshold=OUTLIER_THRESHOLD,
                max_pct=OUTLIER_SHARE,
            )
        )
        return tuple(
            gemm.weight.linear(inliers, scale, data, indices, indptr)
            for gemm in (self.first, self.second)
        )


def test_a_move_on_an_outlier_kernel_input_is_not_built(tmp_path):
    """R6.1a: an outlier quantize's kernel loads its inputs as they are
    stored: ``rms_norm(x.t())`` ahead of it reads ``x`` through a
    transpose, a load that is not built (Voyager README, Grouping), so the
    norm stays a kernel of its own and the values are right."""
    case = Case(
        "R6.1a: a transpose on an outlier kernel's input",
        lambda: TransposedNormedSparseGemm(WIDTH, 64, BLOCK),
        lambda: (bf16(WIDTH, ROWS),),
        "SPMM",
        {"meta": OUTLIER_META},
    )
    assert_pattern(
        case.run(tmp_path),
        merged=None,
        refused=(
            "legal passes",
            "a data move on an input of an outlier quantize's kernel",
            "not_built",
        ),
    )


def _outlier_quantize_ends_its_group(run):
    """The outlier quantize stays apart from the GEMM it feeds (refused by
    membership) and joins the norm ahead of it."""
    (quantize,) = ops_of_kind(run, "quantize_mx_outlier")
    (norm,) = ops_of_kind(run, "rms_norm")
    (gemm,) = ops_of_kind(run, "linear_mx")
    assert kernel_of(run, quantize) is not kernel_of(run, gemm), grouping(run)
    assert_pattern(
        run,
        merged=[norm, quantize],
        refused=("membership", "an outlier quantize never joins a matrix op"),
    )


SHARED_CSR = Case(
    "R6.2: a shared CSR",
    SharedCsr,
    lambda: (bf16(ROWS, WIDTH),),
    "SPMM",
    {"meta": OUTLIER_META},
)
OUTLIER_QUANTIZE_ENDS_ITS_GROUP = Case(
    "R6.1: an outlier quantize ends its group",
    lambda: NormedSparseGemm(WIDTH, 64, BLOCK),
    lambda: (bf16(ROWS, WIDTH),),
    "SPMM",
    {"meta": OUTLIER_META},
)


@pytest.mark.parametrize(
    "case,check",
    [
        pytest.param(SHARED_CSR, None, id=SHARED_CSR.test_id),
        pytest.param(
            OUTLIER_QUANTIZE_ENDS_ITS_GROUP,
            _outlier_quantize_ends_its_group,
            id=OUTLIER_QUANTIZE_ENDS_ITS_GROUP.test_id,
        ),
    ],
)
def test_a_shared_csr_is_cut_once(case, check, tmp_path):
    """R6.2: one CSR read by two GEMMs is cut once, to the first
    consumer's tiles; the second is pinned to them (or the record names
    the "CSR tiles" it cannot pin, NOT BUILT); both compute right.  R6.1:
    Llama's input norm into its outlier quantize (llama_prefill_spmm): the
    outlier quantize never joins its consumer GEMM (refused by
    membership), and no kernel holds both; the merge of the norm and the
    quantize is legal and fits, so with no cost check it stands, and the
    kernel ``rms -> qmx_outlier`` writes the CSR."""
    run = case.run(tmp_path)
    if check is None:
        assert_pattern(run, merged=None)
    else:
        check(run)


class CacheStore(torch.nn.Module):
    """``relu(x) * 0.5`` written into slot ``position`` of a cache with
    ``index_copy_``, then read back through a pointwise op."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "cache", torch.zeros(ROWS, CACHE_SLOTS, WIDTH, dtype=BF16)
        )

    def forward(self, x, position):
        entry = (F.relu(x) * 0.5).unsqueeze(1)
        self.cache.index_copy_(1, position, entry)
        return self.cache * 2.0


def test_a_cache_write_joins_no_group(tmp_path):
    """R6.3: a cache write (``index_copy_`` into model state) is a host
    store and joins no group; the ops around it merge by the ordinary
    rules."""
    case = Case(
        "R6.3: a cache write",
        CacheStore,
        lambda: (bf16(ROWS, WIDTH), torch.tensor([1])),
    )
    run = case.run(tmp_path)
    writes = ops_of_kind(
        run, "index_copy", "index_copy_", "copy", "copy_", "index_put"
    )
    joined = [
        w
        for w in writes
        if kernel_of(run, w) is not None and len(kernel_of(run, w)["ops"]) > 1
    ]
    assert not joined, f"a cache write joined a group: {joined}"
    assert_pattern(run, merged=None)


class Branches(torch.nn.Module):
    """``cond(x.sum() > 0, softmax(x)*2, exp(x)+1)``: two branches of two
    ops each, the true one the slower (a softmax takes passes of its
    own)."""

    def forward(self, x):
        def taken(a):
            return torch.softmax(a, -1) * 2.0

        def other(a):
            return torch.exp(a) + 1.0

        return torch.cond(x.sum() > 0, taken, other, (x,))


def test_each_cond_branch_is_grouped_on_its_own(tmp_path):
    """R6.4: each top-level ``cond`` branch is grouped as a module of its
    own, so each branch's chain is one kernel and no kernel spans a branch
    and its parent.  The predicate is tensor data, so the estimator prices
    the cond at its slower branch: its records hold that branch's ops and
    none of the other's."""
    case = Case(
        "R6.4: a cond branch",
        lambda: Pointwise(lambda q, a: Branches()(a)),
        lambda: (bf16(ROWS, WIDTH),),
    )
    run = case.run(tmp_path)
    branch_kernels = [k for k in run.kernels if k["in_branch"]]
    assert len(branch_kernels) == 2, [
        (k["name"], k["ops"], k["in_branch"]) for k in run.kernels
    ]
    assert all(len(k["ops"]) == 2 for k in branch_kernels), [
        k["ops"] for k in branch_kernels
    ]
    assert not refusals(run, check="membership", phrase="cond")
    slower, faster = sorted(
        branch_kernels, key=lambda k: k["pred_ms"], reverse=True
    )
    assert slower["pred_ms"] > faster["pred_ms"], branch_kernels
    priced = {record.node_name for record in run.schedule.records}
    assert priced & set(slower["ops"]), (slower["ops"], sorted(priced))
    assert not priced & set(faster["ops"]), (faster["ops"], sorted(priced))
    # The branches' ops are not in the top-level graph the grouping and
    # DRAM checks read, so numerics and the cost refusals are checked here.
    failures = numerics_failures(run) + cost_refusals(run)
    assert not failures, failures
