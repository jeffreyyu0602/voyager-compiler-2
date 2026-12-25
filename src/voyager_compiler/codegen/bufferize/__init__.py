"""
Bufferized FX lowering.

Rewrites tiled FX nodes into an explicit, executable *bufferized FX graph* that
contains tile loops (``torch.ops.higher_order.while_loop``) and explicit memory
primitives in the ``voyager`` torch.library namespace (``voyager.alloc``,
``voyager.async_load``, ``voyager.insert``).  Trainium writes its NKI from
this graph; Voyager builds its nests in Rust (``backend/voyager/bufferize``).

Modules: ``ops`` (voyager.* primitives), ``utils`` (the helpers builders
share), ``pipeline`` (the unified Pallas-style software-pipelining
scheduler and ``build_kernel``, which builds any kernel from its pass
list), ``builders`` (which builder lowers each node), ``bufferization``
(the rewrite pass).
"""

import torch
from torch.fx.node import has_side_effect

# Registers the voyager.* torch.library ops.
from voyager_compiler.codegen.bufferize import ops  # noqa: F401
from voyager_compiler.codegen.bufferize.ops import MemoryLevel, block_extent
from voyager_compiler.codegen.bufferize.ops import with_scratch
from voyager_compiler.codegen.bufferize.bufferization import (
    annotate_tensor_spaces,
    bufferize_graph,
    kernel_key,
    nest_key,
)
from voyager_compiler.codegen.bufferize.rounded_once import (
    ROUNDED_ONCE,
    rounded_once_kernels,
)
from voyager_compiler.codegen.bufferize.kernel_check import (
    OUTLIER_MATRIX,
    ROUNDED_LIMIT,
    BEYOND_LIMIT,
    Finding,
    Grade,
    KernelValues,
    NumericsCheck,
    OutputGrading,
    findings,
    grade,
    grade_output,
    output_grading,
)
from voyager_compiler.codegen.bufferize.builders import (
    BuilderRule,
)
from voyager_compiler.codegen.bufferize.pipeline import (
    BUFFER_META,
    KernelExtension,
    build_kernel,
    get_slot,
    pass_op_record,
    pass_steps,
    run_steps,
)
from voyager_compiler.codegen.bufferize.utils import (
    BuildContext,
)

# Mark the in-place / DMA primitives side-effecting so DCE never drops them.
has_side_effect(torch.ops.higher_order.cond)
has_side_effect(torch.ops.higher_order.while_loop)
has_side_effect(torch.ops.voyager.insert.default)
has_side_effect(torch.ops.voyager.async_load.default)
has_side_effect(torch.ops.voyager.async_store.default)
has_side_effect(torch.ops.voyager.async_wait.default)
has_side_effect(torch.ops.voyager.zeros.default)
has_side_effect(torch.ops.higher_order.commit)
has_side_effect(torch.ops.higher_order.with_scratch)

__all__ = [
    "BUFFER_META",
    "ROUNDED_ONCE",
    "rounded_once_kernels",
    "bufferize_graph",
    "annotate_tensor_spaces",
    "BuildContext",
    "BuilderRule",
    "MemoryLevel",
    "block_extent",
    "KernelExtension",
    "build_kernel",
    "get_slot",
    "kernel_key",
    "nest_key",
    "OUTLIER_MATRIX",
    "ROUNDED_LIMIT",
    "Grade",
    "KernelValues",
    "grade",
    "BEYOND_LIMIT",
    "Finding",
    "NumericsCheck",
    "OutputGrading",
    "findings",
    "grade_output",
    "output_grading",
    "with_scratch",
    "pass_op_record",
    "pass_steps",
    "run_steps",
]
