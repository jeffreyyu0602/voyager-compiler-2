"""What Trainium's own graph rewrites know of the core."""

import torch

from voyager_compiler import _native
from voyager_compiler.codegen.ir.single_op import is_on_list, with_neighbours
from voyager_compiler.codegen.node_info import is_scalar_work, produces_tensor
from voyager_compiler.backend.hooks import HOST_UNIT, OpUnit

from .rewritten import rewrite_reason

# SBUF partitions: TensorE's rows, the same on every core.
PARTITIONS = 128
# Bytes of each SBUF partition a kernel leaves free for the loads of the
# kernels after it, which the step compile starts under it: without them
# the step spills tiles of both.
HOISTED_SBUF = 48 << 10

TOP_K = torch.ops.aten.topk.default
MAX_DIM = torch.ops.aten.max.dim
# The selects, which VectorE's ``max8`` makes, and the longest row it reads.
SELECTS = (TOP_K, MAX_DIM)
SELECT_ROW_MAX = 16384


def unit_of(op, config):
    """Which unit runs ``op`` as it stands in its graph, Trainium's
    ``Backend.unit_of``: the host for scalar work, no engine for an op that
    ``transform()`` rewrites (``rewritten.rewrite_reason``) or that no engine
    computes, else an engine.

    Raises:
        NotImplementedError: ``op`` is one no engine computes and no rewrite
            takes (``rewrite_reason``).
    """
    if is_scalar_work(op):
        reason = f"{op.name} is scalar work: the host computes one element"
        return OpUnit(HOST_UNIT, reason, scalar_work=True)
    if op.op != "call_function" or not produces_tensor(op):
        return OpUnit(HOST_UNIT)
    reason = rewrite_reason(op)
    if reason is not None:
        return OpUnit(HOST_UNIT, reason)
    if is_on_list(op.target):
        module, *_ = _native.import_fx(with_neighbours(op))
        if _native.TrainiumBackend(config).has_unit(module, op.name):
            return OpUnit("engine")
    return OpUnit(HOST_UNIT, f"no engine computes {op.name}")
