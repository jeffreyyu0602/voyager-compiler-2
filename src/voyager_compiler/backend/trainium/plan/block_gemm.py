"""The pass list of a ``block_gemm`` kernel (``ops.py``): a grouped GEMM run
block after block, each block one expert's rows.

One block runs the GEMM of its rows ``[Bm, K]`` by its expert's weights
``[K, N]``, the product ``block_product`` makes, so the kernel's pass list
is that product's (``TrainiumMatrixPlanner``), its result stored into the
``[S, N]`` result.  The block loop reads three more tiles (``tables``):
the number of blocks that run, the block's row positions, one to a
partition, and its expert, each an ``int32`` tile in SBUF that the builder
allocates itself, a few bytes per partition the fit leaves out.  How the
kernel runs the blocks is ``bufferize/index.py``'s
(``build_block_gemm``).
"""

from dataclasses import replace

import torch
from torch.fx import Graph

from voyager_compiler.codegen.tiling import (
    CannotFuse,
    OutputSpec,
    ScratchSpec,
    read_kernel,
)
from voyager_compiler.shape_prop import set_node_value

from .gemm import TrainiumMatrixPlanner

# The block loop's tiles: the number of blocks that run, a block's row
# positions and its expert.
BLOCK_COUNT, BLOCK_ROWS, BLOCK_EXPERT = (
    "block_count",
    "block_rows",
    "block_expert",
)


def block_product(op):
    """The product one block of ``block_gemm`` ``op`` runs, a bare matmul
    node of a graph of its own: its rows ``[Bm, K]`` of ``op``'s input times
    one expert's weights ``[K, N]``, in ``op``'s dtypes; ``Bm`` is the
    width of ``op``'s block rows."""
    x, weight, _, rows = op.args[:4]
    block = rows.value.shape[-1]
    graph = Graph()

    def placeholder(name, source, shape):
        node = graph.placeholder(f"{op.name}_{name}")
        set_node_value(node, torch.empty(shape, dtype=source.value.dtype))
        node.meta["dtype"] = source.meta.get("dtype")
        return node

    rows_in = placeholder("rows", x, (block, x.value.shape[-1]))
    expert = placeholder("expert", weight, tuple(weight.value.shape[1:]))
    product = graph.call_function(
        torch.ops.aten.matmul.default,
        (rows_in, expert),
        name=f"{op.name}_block",
    )
    value = torch.empty((block, weight.value.shape[-1]), dtype=op.value.dtype)
    set_node_value(product, value)
    product.meta["dtype"] = op.meta.get("dtype")
    graph.output(product)
    return product


class TrainiumBlockGemmPlanner(TrainiumMatrixPlanner):
    """A kernel of one ``block_gemm``: its block's product's pass list
    (``TrainiumMatrixPlanner`` on ``block_product``), the result stored
    into the ``block_gemm``'s, and the block loop's tiles
    (``BLOCK_COUNT``, ``BLOCK_ROWS``, ``BLOCK_EXPERT``).

    Attributes:
        op: The ``block_gemm``.
        block: The rows of a block, ``Bm``.
        tables: The block loop's tiles, as scratch specs, by name, in the
            order the builder allocates them.

    Raises:
        CannotFuse: The kernel holds another op beside the ``block_gemm``.
    """

    def __init__(self, kernel, config):
        if len(kernel.ops) != 1:
            raise CannotFuse(
                "an op beside a block_gemm in its kernel", not_built=True
            )
        (self.op,) = kernel.ops
        super().__init__(read_kernel(block_product(self.op)), config)
        self.block = block = self.op.args[3].value.shape[-1]
        self.tables = {
            name: ScratchSpec(shape, torch.int32, name=name)
            for name, shape in (
                (BLOCK_COUNT, (1,)),
                (BLOCK_ROWS, (1, block)),
                (BLOCK_EXPERT, (1,)),
            )
        }

    def __call__(self, tiling):
        """The product's pass list under ``tiling``, its result stored into
        the ``block_gemm``'s ``[S, N]``.

        Raises:
            CannotFuse: ``tiling`` gives the product no pass list, or its
                row tile cuts a block.
        """
        passes = super().__call__(tiling)
        if self.tile(tiling).sizes[self.m_axis] != self.block:
            raise CannotFuse("a block_gemm block cut into several row tiles")
        shape = tuple(self.op.value.shape)

        def whole(entry):
            if isinstance(entry, OutputSpec):
                return replace(entry, shape=shape)
            return entry

        return tuple(
            replace(p, out_specs=tuple(whole(e) for e in p.out_specs))
            for p in passes
        )
