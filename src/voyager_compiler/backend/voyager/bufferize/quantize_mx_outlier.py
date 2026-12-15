"""Bufferized ``quantize_mx_outlier``: the shared loop plus a packed CSR
store.

The op splits an activation into quantized inliers and a CSR of outliers, and
the SpMM engine that consumes that CSR cannot offset column indices -- a
block's columns must already lie inside the weight tile that multiplies them.
So the kernel's pass list (its backend's) sweeps ``(row block, K slice)``
pairs and runs the op once per step; the ops ahead of the quantize run on a
row block's first slice step into a scratch tile every slice step windows.

The inliers and their scales are ordinary tiled outputs of the shared loop.
``data`` / ``indices`` are not: outliers concentrate in a few channels, so
blocks differ wildly in length and a fixed per-block slot would overflow the
hot ones while the cold ones sat empty.  They are **packed** -- block ``b``
starts where ``b-1`` ended -- so a block's store address is only known at
run time.  That store is the one thing this builder adds to the loop
(``_CsrStore``), with two values it carries across steps:

``pos``
    the position in the packed stream, and what the consumer needs in order
    to find a block; written into a scratchpad table the consumer reads.
``nnz``
    the running nonzero count per K slice, which the quantize pass reads as
    its ``indptr_offset`` and writes back, so each block emits pointers
    already in slice coordinates.  The per-slice stores then assemble one
    continuous CSR pointer array per slice in DRAM, overlapping by one entry
    at each block boundary -- idempotently, since block ``m``'s last pointer
    is block ``m+1``'s first.

Batch dims simply prepend: ``filter_outlier`` reads ``shape[-2:]`` as the
matrix, so a 4-D attention activation is the 2-D case with leading grid dims
of tile 1.  Each batch element owns its own stream, ``nnz`` and ``pos``,
because its CSR is independent and its pointers restart at zero.
"""

import operator
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from voyager_compiler.codegen.bufferize.ops import MemoryLevel
from voyager_compiler.codegen.bufferize.pipeline import (
    KernelExtension,
    build_kernel,
)
from voyager_compiler.codegen.bufferize.utils import (
    BuildContext,
    stamp_csr_fill,
    voyager,
)
from voyager_compiler.codegen.csr import (
    BASE_TABLE_TAG,
    BLOCK_TABLE,
    CSR_DATA_BUFFER,
    CSR_INDICES_BUFFER,
    CSR_INDPTR_BUFFER,
    STREAM_POSITION,
)
from voyager_compiler.codegen.node_info import csr_quantize_node, is_nop
from voyager_compiler.codegen.tiling import kernel_buffers

from ..plan.outlier import DATA, INDICES, INDPTR

_SRAM = int(MemoryLevel.SRAM)

# The buffers of the pass list this builder allocates and no op is handed.
_OWN_BUFFERS = (STREAM_POSITION, BLOCK_TABLE)


def as_symint(t: torch.Tensor):
    """A single-element tensor as a SymInt.

    ``Tensor.item()`` decomposes through ``_refs.item``, whose
    ``number_type(...)`` cast rejects a FakeTensor once a ``while_loop`` body
    runs under fake tracing; the aten op yields the unbacked symbol directly.
    """
    if t.numel() == 1:
        # Already one element: indexing it would only stack a second window.
        return torch.ops.aten._local_scalar_dense.default(t)
    return torch.ops.aten._local_scalar_dense.default(t.reshape(-1)[0])


def pointer_entry(t, i, nb, ones):
    """One element of a pointer tile, as a window rather than an index.

    ``t[i]`` is an ``aten.select`` — compute, which the memory model then wants
    stored somewhere. A window is addressing, which is what reading a pointer
    out of a buffer actually is.
    """
    return voyager.subview(t, [0] * nb + [i], ones + (1,), (1,) * (nb + 1), [])


@dataclass(frozen=True)
class CsrGeometry:
    """An outlier CSR's tile geometry, as its producer or a consumer reads
    it off its own pass list.

    Attributes:
        batch: Leading batch dims of the activation, ``()`` when it is 2-D.
        M: Rows of the activation.
        K: Columns of the activation.
        rows: Rows one block spans.
        tk: Columns one K slice spans — the consuming GEMM's own k tile, so
            each block's columns land inside the weight tile.
        budget: Nonzeros one block may hold, the block's proportional share
            of the stream; ``filter_outlier`` leaves a block's outliers
            past it in the inliers.
        stream: Declared length of one batch element's ``data`` /
            ``indices``, the graph-level op's own bound, which the rest of
            the graph is built against.  The packed blocks occupy a prefix
            of it sized by the real nonzero counts.  ``None`` on a
            consumer's geometry, which reads no stream length.
        dropped: Leading batch dims a reshape removed between the producer and
            this consumer; 0 on a producer's own geometry.
    """

    batch: Tuple[int, ...]
    M: int
    K: int
    rows: int
    tk: int
    budget: int
    stream: Optional[int] = None
    # Leading batch dims a reshape dropped between the producer and this
    # consumer. They are all extent 1, so the table keeps the producer's rank
    # and the consumer pins them to 0; the packed stream is addressed at the
    # consumer's own rank.
    dropped: int = 0

    def fill(self, outlier_rate) -> float:
        """What share of its ``budget`` does a block hold at the outlier
        rate calibration observed, ``outlier_rate``?  A block's copy moves
        that share at run time, which the reporting model prices it at."""
        return outlier_rate * self.rows * self.tk / self.budget

    @property
    def n_rb(self) -> int:
        return self.M // self.rows

    @property
    def n_k(self) -> int:
        return self.K // self.tk

    @property
    def nb(self) -> int:
        return len(self.batch)

    @property
    def ones(self) -> Tuple[int, ...]:
        """A unit extent per batch dim — every tile spans one batch element."""
        return (1,) * self.nb


class CsrBuffers:
    """The nest's buffers, held off the module.

    Every one is allocated inside ``forward`` and closed over rather than
    scheduler-managed, since the packed stores are addressed by loop state
    rather than by the grid. Assigning them straight onto the module would make
    export demand they be registered buffers.
    """


class _CsrStore(torch.nn.Module):
    """The shared loop of an outlier quantize with its packed CSR store.

    The loop runs the kernel's pass list and stores the tiled outputs.
    This module allocates the CSR's DRAM arrays and the two scratchpad
    buffers the store carries (the stream position and the block table,
    from their declared specs), stores each step's block behind its passes
    (``store``), and copies the table to DRAM once the sweep ends.

    Args:
        loop: The ``PipelinedKernel``.
        geom: The producer's ``CsrGeometry``.
        specs: The pass list's buffers, by name.
        data_dtype: The dtype of the outlier values.
    """

    def __init__(self, loop, geom, specs, data_dtype):
        super().__init__()
        self.loop = loop
        self.geom = geom
        self.specs = specs
        self.data_dtype = data_dtype

    def store(self, idx, tiles):
        """Store the block the step's quantize pass staged: the row
        pointers by grid position, the packed data and indices at the
        stream position, then the bookkeeping the next block and the
        consumers read."""
        g, bufs = self.geom, self._bufs
        nb, ones = g.nb, g.ones
        bidx = [idx[i] for i in range(nb)]
        m, k = idx[nb], idx[nb + 1]
        d = tiles[CSR_DATA_BUFFER]
        i, p = tiles[CSR_INDICES_BUFFER], tiles[CSR_INDPTR_BUFFER]

        base_ref = voyager.subview(
            bufs.stream_pos, bidx + [0], ones + (1,), (1,) * (nb + 1), []
        )
        # Slice k, rows [m*rows, m*rows+rows] inclusive: rows+1 entries
        # starting rows apart, so consecutive blocks share a boundary
        # element. Both writes carry the same value there, so the overlap
        # is idempotent and the array's last entry falls out of the last
        # block's write.
        voyager.async_store(
            p.reshape(ones + (1, g.rows + 1)),
            bufs.csr_indptr,
            bidx + [k, m * g.rows],
        )

        # The block's real length is the span its pointers cover, not the
        # last one: they are offset by the slice's running count.
        last = pointer_entry(p, g.rows, nb, ones)
        nnz = as_symint(last) - as_symint(pointer_entry(p, 0, nb, ones))
        torch._check(nnz >= 0)
        at = as_symint(base_ref)
        torch._check(at >= 0)

        # Packed stores at the stream position: the staged tile holds the
        # whole budget, and ``count`` moves only the real entries.
        for staged, array in ((d, bufs.csr_data), (i, bufs.csr_indices)):
            voyager.async_store(
                staged, array, bidx + [at], count=[1] * nb + [nnz]
            )

        # Bookkeeping, both scratchpad writes: where this block sits in the
        # stream (for the consumer), and where the stream now stands.
        voyager.insert(
            base_ref.reshape(ones + (1, 1)).clone(),
            voyager.subview(
                bufs.base_table,
                bidx + [k, m],
                ones + (1, 1),
                (1,) * (nb + 2),
                [],
            ),
        )
        # Advance the packed-stream position for the next block: an op
        # result, so it has a destination of its own.
        voyager.insert(base_ref + nnz, base_ref)

    def forward(self, *inputs):
        g = self.geom
        bufs = CsrBuffers()
        bufs.csr_data = voyager.alloc(
            list(g.batch) + [g.stream], self.data_dtype
        )
        bufs.csr_indices = voyager.alloc(
            list(g.batch) + [g.stream], torch.int32
        )
        bufs.csr_indptr = voyager.alloc(
            list(g.batch) + [g.n_k, g.M + 1], torch.int32
        )
        bufs.base_table_dram = voyager.alloc(base_table_shape(g), torch.int32)
        # The two buffers the store carries, as the pass list declares them.
        pos, table = (self.specs[name] for name in _OWN_BUFFERS)
        bufs.stream_pos = voyager.alloc(pos.shape, pos.dtype, _SRAM)
        bufs.base_table = voyager.alloc(table.shape, table.dtype, _SRAM)
        self._bufs = bufs
        scale, inliers = self.loop(*inputs)
        # The table filled an entry at a time across the loop goes to its
        # DRAM home whole, once.
        voyager.async_store(
            bufs.base_table,
            bufs.base_table_dram,
            [0] * len(base_table_shape(g)),
        )
        return (
            bufs.csr_data,
            bufs.csr_indices,
            bufs.csr_indptr,
            scale,
            inliers,
        )


def base_table_shape(geom: CsrGeometry) -> list:
    """Shape of the base table both the producer and its consumers allocate.

    Always the producer's rank: a consumer reached through a reshape sees
    fewer batch dims, but the DRAM table is one buffer and both must agree.
    """
    return [1] * geom.dropped + list(geom.batch) + [geom.n_k, geom.n_rb]


def tag_base_table(gm, producer_name: str, shape: list) -> None:
    """Mark this nest's DRAM base-table alloc as belonging to
    ``producer_name``.

    The producer and each consumer allocate the table independently, because
    neither can see the other's graph; a pass in ``bufferize_graph`` merges the
    tagged group once every nest has been spliced. Matching on the shape picks
    it out from the nest's other integer buffers.
    """
    for n in gm.graph.nodes:
        if n.op != "call_function" or n.target is not voyager.alloc.default:
            continue
        if n.meta.get(BASE_TABLE_TAG) is not None:
            continue
        # Only the DRAM home is shared; the same-shaped SRAM tile each nest
        # copies it through is private to that nest.
        if len(n.args) > 2 and n.args[2] == _SRAM:
            continue
        if list(n.args[0]) == list(shape) and n.args[1] == torch.int32:
            n.meta[BASE_TABLE_TAG] = producer_name
            return


def build_quantize_mx_outlier(
    node: torch.fx.Node, ctx: BuildContext
) -> torch.fx.GraphModule:
    """Bufferize a kernel that ends in ``quantize_mx_outlier`` -- bare or
    merged with the ops ahead of it, 2-D or batched -- from its pass list,
    adding the packed CSR store.

    Args:
        node: The producer: a bare ``quantize_mx_outlier`` call, or a
            merged ``call_module`` whose submodule ends in one.
        ctx: The ``BuildContext``.

    Returns:
        The bufferized gm.

    Raises:
        NotImplementedError: The program returns one of the CSR's arrays,
            directly or through views: they are stored as the blocks the
            SpMM unit reads (each block's rows and K slice, its entries at
            a run-time position, its column indices within the slice, the
            entries past its count unwritten), not as the op's one CSR of
            the whole matrix.
    """
    for item in node.users:
        if item.target is not operator.getitem:
            continue
        if item.args[1] not in (DATA, INDICES, INDPTR):
            continue
        readers = list(item.users)
        while readers:
            reader = readers.pop()
            if reader.op == "output":
                raise NotImplementedError(
                    f"{node.name}: the program returns the outlier CSR's "
                    f"result {item.args[1]}, which is stored as the SpMM "
                    "unit's blocks, not as the op's CSR of the whole matrix"
                )
            if is_nop(reader):
                readers.extend(reader.users)
    qnode = csr_quantize_node(node)
    result = node.meta["tile_result"]
    tiling = result.tiling
    act = qnode.args[0].value
    batch, M, K = tuple(act.shape[:-2]), act.shape[-2], act.shape[-1]
    rows, width = tiling.tile_sizes[-2:]
    specs = {spec.name: spec for spec in kernel_buffers(result.passes)}
    geom = CsrGeometry(
        batch=batch,
        M=M,
        K=K,
        rows=rows,
        tk=width,
        # A block's entries are its data buffer's, sized by the pass list.
        budget=specs[CSR_DATA_BUFFER].tile_sizes[-1],
        stream=qnode.value[0].shape[-1],
    )
    data_dtype = node.value[0].dtype
    holder = []

    def wrapper(loop):
        holder.append(_CsrStore(loop, geom, specs, data_dtype))
        return holder[0]

    extension = KernelExtension(
        buffers=tuple(specs[name] for name in _OWN_BUFFERS),
        wrapper=wrapper,
        after=lambda idx, tiles: holder[0].store(idx, tiles),
    )
    gm = build_kernel(node, ctx, extension=extension)
    tag_base_table(gm, node.name, base_table_shape(geom))
    # A block's occupancy at the rate calibration observed; its budget is
    # the share of the declared stream, which may carry headroom.
    stamp_csr_fill(gm, geom.fill(qnode.meta["outlier_rate"]))
    return gm
