"""Voyager's hooks into the shared compiler.

An ``AcceleratorConfig`` describes a Voyager accelerator, and its
``runtime_model`` and ``backend`` answer through the two functions here, as a
``TrainiumConfig`` answers through its own (``backend/trainium/config.py``).
"""

import functools

from voyager_compiler.backend.hooks import Backend, SyncUnits
from voyager_compiler.codegen.bufferize import SHARED_BUILDERS, BuilderRule
from voyager_compiler.codegen.node_info import csr_quantize_node

from . import units
from .bufferize import build_quantize_mx_outlier, build_sparse_gemm
from .decompositions import DECOMPOSITIONS, rewrite_for_vector_unit
from .emit import emit
from .model import VoyagerModel

# A GEMM whose activation carries an outlier CSR: its pass list on the
# shared loop, plus the per-step gather of the row tile's blocks.
SPARSE_GEMM_RULE = BuilderRule(
    "sparse_gemm",
    lambda node, anchor: anchor.kwargs.get("A_indptr") is not None,
    build_sparse_gemm,
)
# An outlier quantize: its pass list on the shared loop, plus the packed CSR
# store.
QUANTIZE_MX_OUTLIER_RULE = BuilderRule(
    "quantize_mx_outlier",
    lambda node, anchor: csr_quantize_node(node) is not None,
    build_quantize_mx_outlier,
)


def runtime_model(config):
    """The runtime model the tile search fits and prices a Voyager
    accelerator's tilings with: a ``VoyagerModel``.

    Args:
        config: The accelerator's ``AcceleratorConfig``.
    """
    return VoyagerModel(config)


def backend(config):
    """Voyager's hooks into ``compile()``: a ``Backend`` with the shared
    builders and Voyager's two CSR builders, its units and counters
    (``units.py``; the CPU runs an op no unit computes), the ops that must
    or may share a kernel (``units.fusion_groups``), its decomposition
    table, which rewrites such ops into vector ops (``decompositions.py``),
    the reduction width its matrix-vector unit adds, and its own rewrite
    (``decompositions.rewrite_for_vector_unit``): a softmax or norm no
    tile holds a row of split into its sweeps, a layer norm without a
    weight given one of ones; that its vector fetch reads no slice
    stepping along the last dim, and its output: the memory plan, sync
    pass and ``voyager`` IR (``emit.py``).

    The sparse GEMM's rule goes first, ahead of the dense GEMM's (no conv
    carries a CSR), and the outlier quantize's ahead of the last shared
    rule, which takes any kernel with a pass list that no rule took.

    Args:
        config: The accelerator's ``AcceleratorConfig``.
    """
    sync_units = SyncUnits(
        matrix_counter=units.MATRIX_COUNTER,
        vector_counter=units.VECTOR_COUNTER,
        vector_unit=units.VECTOR_UNIT,
        spmm_unit=units.SPMM,
        num_counters=units.NUM_COUNTERS,
        reserved_counter=units.INTRA_OP_COUNTER,
        waits_per_unit=units.WAITS_PER_UNIT,
    )
    *leading, catch_all = SHARED_BUILDERS
    return Backend(
        (SPARSE_GEMM_RULE, *leading, QUANTIZE_MX_OUTLIER_RULE, catch_all),
        functools.partial(units.unit_of, config=config),
        emit,
        fusion_groups=functools.partial(units.fusion_groups, config=config),
        cpu_holds_scalars=True,
        decompositions=DECOMPOSITIONS,
        reduction_width=functools.partial(
            units.reduction_width,
            mvm_lanes=config.matrix_vector_lanes,
            config=config,
        ),
        sync_units=sync_units,
        transform=functools.partial(rewrite_for_vector_unit, config=config),
        # Fetch 0 steps a last-dim slice in whole vectors, never elements
        # (RTL src/vector_unit/VectorFetch.h, send_request_0).
        reads_stepped_last_dim=False,
    )
