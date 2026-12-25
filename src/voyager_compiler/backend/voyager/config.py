"""Voyager's hooks into the shared compiler.

An ``AcceleratorConfig`` describes a Voyager accelerator, and its
``runtime_model`` and ``backend`` answer through the two functions here, as a
``TrainiumConfig`` answers through its own (``backend/trainium/config.py``).
"""

import functools
import operator

import torch

from voyager_compiler import _native
from voyager_compiler.backend.hooks import Backend
from voyager_compiler.codegen.bufferize import SHARED_BUILDERS, BuilderRule
from voyager_compiler.codegen.node_info import (
    csr_quantize_node,
    is_data_move,
    is_kernel_node,
    is_nop,
    is_read_in_place,
    is_view,
    op_name,
    stored_bytes,
    stored_pieces,
)
from voyager_compiler.codegen.tiling import Cost, RuntimeModel, matrix_layer
from voyager_compiler.ops import is_conv2d, is_gemm_op

from .adapter import (
    Attention,
    Candidate,
    attention_refusal,
    emit,
    fusion_groups,
    native_backend,
    reduction_width,
    unit_of,
)
from .bufferize import build_quantize_mx_outlier, build_sparse_gemm
from .decompositions import (
    DECOMPOSITIONS,
    read_repeats_on_padded_rows,
    rewrite_for_vector_unit,
)


def _ops_of(kernel):
    if kernel.op != "call_module":
        return [kernel]
    submodule = kernel.meta["submodule"]
    return [n for n in submodule.graph.nodes if n.op == "call_function"]


def _feeds_matrix_op(producer, consumer):
    sources = set(producer.meta.get("trial_of") or (producer,))
    members = set(consumer.meta.get("trial_of") or (consumer,))
    stack = [op for op in members if is_gemm_op(op)]
    seen = set(stack)
    while stack:
        node = stack.pop()
        for operand in node.all_input_nodes:
            if operand in sources:
                return True
            if operand in seen:
                continue
            seen.add(operand)
            if operand in members or not is_kernel_node(operand):
                stack.append(operand)
    return False


_PASS_THROUGHS = (
    operator.getitem,
    torch.ops.aten.expand.default,
    torch.ops.aten.repeat.default,
)


def _read_outside(producer, consumer):
    sources = set(producer.meta.get("trial_of") or (producer,))
    members = set(consumer.meta.get("trial_of") or (consumer,))
    stack = [user for node in sources for user in node.users]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen or node in sources or node in members:
            continue
        seen.add(node)
        if node.op == "output" or is_kernel_node(node):
            return True
        if not node.users and (
            not (
                is_view(node)
                or is_data_move(node)
                or node.target in _PASS_THROUGHS
            )
        ):
            return True
        stack.extend(node.users)
    return False


class VoyagerModel(RuntimeModel):
    moving_loads = True
    moving_stores = True
    broadcast_epilogues = True
    restate_group = staticmethod(read_repeats_on_padded_rows)

    def interleave_block(self):
        return self.config.vector_lanes

    def __init__(self, config):
        super().__init__(config)
        self.backend = native_backend(config)

    def prepare(self, node):
        return Candidate(self.backend, node)

    def select_instructions(self, node):
        return None

    def host_copy_cost(self, node, kernel_result):
        placed = None
        if op_name(node) == "cat":
            placed = stored_pieces(node, kernel_result)
        # Without a piece in its place the CPU joins them in one op.
        if placed is not None and any(storage for _, storage in placed):
            sizes = [
                stored_bytes(piece)
                for piece, (_, storage) in zip(node.args[0], placed)
                if storage is None
            ]
            costs = [self.backend.host_copy(size, [size]) for size in sizes]
            return Cost(sum(t for t, _ in costs), sum(b for _, b in costs))
        if is_nop(node) or is_read_in_place(node):
            return Cost(0, 0)
        sizes = (stored_bytes(v) for v in node.all_input_nodes)
        return Cost(*self.backend.host_copy(stored_bytes(node), list(sizes)))

    def can_fuse(self, producer, consumer):
        left, right = _ops_of(producer), _ops_of(consumer)
        anchors = [
            next((n for n in ops if is_gemm_op(n)), None)
            for ops in (left, right)
        ]
        outlier = any(op_name(n) == "quantize_mx_outlier" for n in left + right)
        ends_group = csr_quantize_node(producer) is not None or (
            csr_quantize_node(consumer) is not None
            and _read_outside(producer, consumer)
        )
        prologue, taps = [], 0
        if (anchors[0] is None) != (anchors[1] is None):
            first, second = (
                (producer, consumer)
                if anchors[1] is not None
                else (consumer, producer)
            )
            if _feeds_matrix_op(first, second):
                prologue = [op_name(n) for n in _ops_of(first)]
                anchor = anchors[0] or anchors[1]
                if is_conv2d(anchor):
                    layer = matrix_layer(anchor)
                    taps = layer.hfil * layer.wfil
        why = _native.fusion_refusal(
            outlier and any(anchors), ends_group, prologue, taps
        )
        return why is None, why or ""

    def prepare_attention(self, node, acc_dtype, bool_mask, read_extents):
        refusal = attention_refusal(node, acc_dtype, self.config)
        if refusal is not None:
            raise NotImplementedError(refusal)
        return Attention(self.backend, node, acc_dtype, bool_mask, read_extents)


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
    """The FX hooks for this accelerator."""
    *leading, catch_all = SHARED_BUILDERS
    return Backend(
        (SPARSE_GEMM_RULE, *leading, QUANTIZE_MX_OUTLIER_RULE, catch_all),
        functools.partial(unit_of, config=config),
        emit,
        fusion_groups=functools.partial(fusion_groups, config=config),
        cpu_holds_scalars=True,
        decompositions=DECOMPOSITIONS,
        reduction_width=functools.partial(
            reduction_width,
            config=config,
        ),
        transform=functools.partial(rewrite_for_vector_unit, config=config),
        # Fetch 0 steps a last-dim slice in whole vectors, never elements
        # (RTL src/vector_unit/VectorFetch.h, send_request_0).
        reads_stepped_last_dim=False,
    )
