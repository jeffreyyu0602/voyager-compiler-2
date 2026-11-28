"""Pattern tests, category 6 of README.md: special groups (R6.1).

An outlier quantize ends its group and never joins a matrix op; its CSR is
cut once for every consumer; a cache write joins no group; each top-level
``cond`` branch is grouped as a module of its own.
Each test compiles end to end with ``benchmark_fusion`` off (merges
decided by legality and DRAM saving, no pricing) and checks numerics, the
final grouping (every candidate merge made or refused for legality,
none for cost) and each kernel's DRAM bytes against the tensor sizes
(``fusion_record.assert_pattern``).

    python -m pytest test/codegen/fusion/test_fusion_6_special.py
"""

import torch
import torch.nn.functional as F

from fusion_record import (
    assert_pattern,
    cost_refusals,
    kernel_of,
    numerics_failures,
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
            torch.ops.quantized_ops.linear_mx(
                inliers,
                gemm.weight,
                None,
                input_scale=scale,
                weight_scale=gemm.weight_scale,
                block_size=BLOCK,
                A_data=data,
                A_indices=indices,
                A_indptr=indptr,
            )
            for gemm in (self.first, self.second)
        )


def outlier_ops(run):
    return [
        n for n, v in run.graph.nodes.items() if v.op == "quantize_mx_outlier"
    ]


def test_an_outlier_quantize_ends_its_group(tmp_path):
    """R6.1: the outlier quantize never joins its consumer GEMM (refused by
    membership); the norm before it joins it (legal and fits,
    ``test_the_outlier_kernel_writes_its_csr``)."""
    case = Case(
        "R6.1: an outlier quantize ends its group",
        lambda: NormedSparseGemm(WIDTH, 64, BLOCK),
        lambda: (bf16(ROWS, WIDTH),),
        "SPMM",
        {"meta": OUTLIER_META},
    )
    run = case.run(tmp_path)
    quantize = outlier_ops(run)[0]
    gemm = [n for n, v in run.graph.nodes.items() if v.op == "linear_mx"][0]
    assert kernel_of(run, quantize) is not kernel_of(run, gemm)
    assert_pattern(
        run,
        merged=None,
        refused=("membership", "an outlier quantize never joins a matrix op"),
    )


def test_the_outlier_kernel_writes_its_csr(tmp_path):
    """R6.1 (E6): Llama's input norm into its outlier quantize
    (llama_prefill_spmm): the merge of the norm and the quantize is legal
    and fits, so with no cost check it stands, and the kernel ``rms ->
    qmx_outlier`` writes the CSR with no GEMM in it."""
    case = Case(
        "R6.1: the outlier kernel rms -> qmx_outlier",
        lambda: NormedSparseGemm(WIDTH, 64, BLOCK),
        lambda: (bf16(ROWS, WIDTH),),
        "SPMM",
        {"meta": OUTLIER_META},
    )
    run = case.run(tmp_path)
    quantize = outlier_ops(run)[0]
    (norm,) = [n for n, v in run.graph.nodes.items() if v.op == "rms_norm"]
    kernel = kernel_of(run, quantize)
    assert kernel is not None
    assert all(
        run.graph.nodes[o].op != "linear_mx" for o in kernel["ops"]
    ), kernel["ops"]
    assert_pattern(run, merged=[norm, quantize])


def test_a_shared_csr_is_cut_once(tmp_path):
    """R6.1: one CSR read by two GEMMs is cut once, to the first
    consumer's tiles; the second is pinned to them (or the record names
    the "CSR tiles" it cannot pin, NOT BUILT); both compute right."""
    case = Case(
        "R6.1: a shared CSR",
        SharedCsr,
        lambda: (bf16(ROWS, WIDTH),),
        "SPMM",
        {"meta": OUTLIER_META},
    )
    assert_pattern(case.run(tmp_path), merged=None)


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
    """R6.1: a cache write (``index_copy_`` into model state) is a host
    store and joins no group; the ops around it merge by the ordinary
    rules."""
    case = Case(
        "R6.1: a cache write",
        CacheStore,
        lambda: (bf16(ROWS, WIDTH), torch.tensor([1])),
    )
    run = case.run(tmp_path)
    writes = [
        n
        for n, v in run.graph.nodes.items()
        if v.op in ("index_copy", "index_copy_", "copy", "copy_", "index_put")
    ]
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
    """R6.1: each top-level ``cond`` branch is grouped as a module of its
    own, so each branch's chain is one kernel and no kernel spans a branch
    and its parent.  The predicate is tensor data, so the estimator prices
    the cond at its slower branch: its records hold that branch's ops and
    none of the other's."""
    case = Case(
        "R6.1: a cond branch",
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
