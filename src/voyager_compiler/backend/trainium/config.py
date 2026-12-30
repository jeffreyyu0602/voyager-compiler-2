"""One Trainium NeuronCore, described to the shared compiler.

``TrainiumConfig`` is an ``AcceleratorConfig`` -- the fields the shared passes,
tile search and memory planner read -- plus what Trainium's cost model
(``cost/``) needs: the other engines' clocks and rates, the matmul's
moving-operand limit and DMA overheads.  ``TRN2`` and ``TRN3`` are AWS's
documented figures for one core, and the Trn2 profiles' where those are
missing or differ:

- NKI architecture guides (``nki/guides/architecture/trainium2_arch``):
  SBUF 128 partitions x 224 KiB (28 MiB) on NeuronCore-v3, TensorE 128 x 128
  at 2.4 GHz with FP8 at twice the BF16 rate and FP32 at a quarter of it (20
  vs 79 dense TFLOPS), a moving operand of at most 512 columns (one 2 KiB
  PSUM bank of float32, 8 banks a partition), VectorE at 0.96 GHz and
  ScalarE at 1.2 GHz.
- A Trn2 device profile: per partition, VectorE moves 2 16-bit elements a
  cycle and 1 when any operand is 32-bit (a PSUM accumulator is float32),
  ScalarE 1, and an instruction costs about 160 ns on VectorE and 270 ns on
  ScalarE beyond its elements.
- NKI DMA bandwidth guide: 16 DMA engines per core at 23 B/ns (TRN2) or
  33 B/ns (TRN3), about 1300 ns from semaphore to transfer start, and
  transfers under 2 KiB per partition bound by per-packet overhead.
- Trn2 profiles: back to back, a matmul or transpose streams its moving
  columns plus ``tensor_overhead_cycles``; GpSimd issues a ``dma_copy`` in
  about 650 ns; each of the 16 DMA rings moves about 27 B/ns, a row of a
  transfer costing ``dma_row_overhead_bytes`` more and a copy
  ``dma_copy_ns`` more, and idles between copies (``dma_copy_idle_ns``); a
  copy on 64 partitions or fewer moves at about half the rate; a store
  issues from ScalarE's queue, in about 550 ns of ScalarE's time.
- A step's compile log: neuronx-cc pins ``STEP_PINNED_SBUF`` bytes of each
  partition for its own DMA scratch, and starts a kernel's loads under the
  kernel before it, spilling them when the two do not fit
  (``HOISTED_SBUF``).

The shared compiler sees a 128 x 128 array clocked at TensorE's rate, SBUF as
an unbanked scratchpad less what the step keeps (``scratchpad_offset``), since
every buffer a kernel uses is in its tile result's placement and the plan,
and lanes of 1, since a tile's rows go on the partitions and its last dim is
free.
"""

import functools
import math
from dataclasses import dataclass
from typing import Optional

import torch

from voyager_compiler import _native
from voyager_compiler.backend.hooks import Backend
from voyager_compiler.codegen.node_info import largest_block, whole_row_dims
from voyager_compiler.hardware_config import AcceleratorConfig
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.shape_prop import get_arg_value

from .attention_form import is_faster_whole
from .attention_training import (
    keep_attention_statistics,
    write_out_pairs_without_kernel,
)
from .compile import compile_graph
from .decompositions import DECOMPOSITIONS
from .hardware import HOISTED_SBUF, PARTITIONS, unit_of
from .layout import dim_order_relation, transform_layouts

# Bytes of each SBUF partition a step's neuronx-cc compile pins for itself:
# its dynamic DMA scratch (``--dynamic-dma-scratch-size-per-partition``,
# 16 KiB) and 8 more.  A kernel's buffers beside them would be spilled.
STEP_PINNED_SBUF = 16392


# The keys of an attention's tile: fewer cost up to 2.5 times as much a score,
# by the cost model, and more do not fit beside a query's.
ATTENTION_BLOCK = (512, 1536)


def pads_matrix_op(op):
    """Whether ``transform()`` pads matrix op ``op``'s channels to the 128 x
    128 array (``Backend.pads_matrix_op``): a GEMM's, not a conv's, whose
    taps contract any number of channels on TensorE and whose depthwise
    taps run per channel on VectorE."""
    return not is_conv2d(op)


@dataclass(frozen=True)
class TrainiumConfig(AcceleratorConfig):
    """One NeuronCore of a Trainium chip.

    ``pe_array_size`` is TensorE, its rows the SBUF partitions; ``frequency``
    is TensorE's clock; ``dram_bandwidth`` (GB/s, so bytes per ns) is the 16
    DMA engines together; ``dram_access_latency`` is a DMA's start latency.

    Attributes:
        target: The ``neuronx-cc --target`` this core is compiled for.
        psum_banks: PSUM banks per partition, every one the kernel's: NKI
            reserves one only to lower a ``dma_transpose``, which the
            writer never emits.
        psum_bank_bytes: Bytes per partition of one PSUM bank, the most one
            matmul writes.
        vector_ghz: VectorE clock.
        scalar_ghz: ScalarE clock.
        vector_elements_16: Elements per partition VectorE moves a cycle at
            16-bit width.
        vector_elements_32: The same when any operand is 32-bit.
        vector_elements_one_16: The same of one 16-bit tile on chip that
            stays 16-bit.
        vector_elements_widened: The same of one tile that becomes 32-bit.
        vector_elements_set: The same of a tile it sets to a number.
        vector_aggregated: The moments of a row's pieces VectorE joins a
            cycle.
        vector_reciprocals: Reciprocals per partition VectorE takes a cycle.
        scalar_elements: Elements per partition ScalarE moves a cycle.
        tensor_overhead_cycles: Fixed TensorE cycles each matmul or
            transpose costs on top of its columns.
        vector_start_ns: What a VectorE instruction alone takes on top of its
            elements, as profiled.
        vector_set_ns: The same of one that sets a tile to a number.
        vector_column_ns: What each operand of one value a row adds to it.
        vector_overlap_ns: How long the next VectorE instruction runs beside
            it.
        simd_overhead_ns: Fixed time each GpSimd instruction costs on top of
            its elements.
        scalar_overhead_ns: The same on ScalarE.
        fp8_matmul_speedup: TensorE's FP8 rate over its 16-bit rate.
        fp32_matmul_rate: TensorE's FP32 matmul rate over its 16-bit rate.
        fp32_transpose_rate: TensorE's FP32 transpose rate over its 16-bit
            rate.
        dma_issue_ns: Time to issue one ``dma_copy``.
        dma_row_overhead_bytes: Per-row packet overhead, so a row of ``b``
            bytes moves at the rate of ``b + dma_row_overhead_bytes``.
        dma_copy_ns: Ring time each ``dma_copy`` adds beyond its rows.
        dma_copy_idle_ns: Further ring idle each ``dma_copy`` adds when its
            rows take ``dma_issue_ns`` or less, falling off in proportion as
            they take longer.
        dma_half_rate_partitions: A ``dma_copy`` on this many partitions or
            fewer moves at half the DMA bandwidth.
        dma_store_issue_ns: ScalarE's time issuing one store's
            ``dma_copy``.
        kmajor_activations: Store the activations between matrix-matrix
            GEMMs K-major, ``[features, tokens]``, wherever that transposes
            fewer blocks (``write_tensor_ops``, run by the
            backend's ``transform``); else they stay row-major.
        keeps_attentions: Whether each attention stays one op of the array; None
            asks the planner about each (``attention_form``).
        record_references: Record every kernel's results as references
            (``emit``); else only the inputs and parameters.
    """

    target: str = "trn2"
    psum_banks: int = 8
    psum_bank_bytes: int = 2048
    vector_ghz: float = 0.96
    scalar_ghz: float = 1.2
    vector_elements_16: int = 2
    vector_elements_32: int = 1
    vector_elements_one_16: float = 4
    vector_elements_widened: float = 1.3
    vector_elements_set: float = 1.25
    vector_aggregated: float = 0.3
    vector_reciprocals: float = 0.16
    scalar_elements: int = 1
    tensor_overhead_cycles: int = 6
    vector_start_ns: float = 145.0
    vector_set_ns: float = 58.0
    vector_column_ns: float = 65.0
    vector_overlap_ns: float = 80.0
    simd_overhead_ns: float = 160.0
    scalar_overhead_ns: float = 270.0
    fp8_matmul_speedup: float = 2.0
    fp32_matmul_rate: float = 0.25
    fp32_transpose_rate: float = 0.5
    dma_issue_ns: float = 650.0
    dma_row_overhead_bytes: int = 200
    dma_copy_ns: float = 31.0
    dma_copy_idle_ns: float = 80.0
    dma_half_rate_partitions: int = 64
    dma_store_issue_ns: float = 550.0
    kmajor_activations: bool = True
    keeps_attentions: Optional[bool] = None
    record_references: bool = True

    @property
    def partitions(self) -> int:
        """SBUF partitions: TensorE's rows, the matmul contraction."""
        return self.pe_array_size[0]

    @property
    def partition_bytes(self) -> int:
        """Usable SBUF bytes of one partition."""
        return self.usable_scratchpad_size // self.partitions

    def matrix_output_dtype(self) -> None:
        """None: a GEMM's result keeps the model's dtype, TensorE's float32
        accumulation staying in PSUM until the result is written."""
        return None

    def _takes_attention(self, op):
        if self.keeps_attentions is not None:
            return self.keeps_attentions
        return is_faster_whole(op, self)

    def _has_backward_kernel(self, op):
        """Whether the backward of the attention ``op`` of a training step has
        a kernel: without a mask of its own, and with a tile that the planner
        takes.  Else the pair becomes products."""
        if get_arg_value(op, 3, "attn_mask", None) is not None:
            return False
        query, key = op.args[0].value, op.args[1].value
        heads = math.prod(key.shape[:-2])
        return _native.TrainiumBackend(self).attention_backward_has_plan(
            heads,
            math.prod(query.shape[:-2]) // heads,
            query.shape[-2],
            key.shape[-2],
            query.shape[-1],
            get_arg_value(op, 5, "is_causal", False),
            query.element_size(),
        )

    def _takes_rows(self, op, rows):
        """``Backend.takes_rows``: a GEMM's block has whole partitions of rows,
        and at most a bank of PSUM for the sums of each.  An attention steps
        over blocks of its keys, each with a load and passes of its own, which
        few keys do not pay for.  A norm or a softmax takes whole rows, one a
        partition, and SBUF holds them, their results and what is kept between.
        Rows that are added fill the last partitions, as those of a GEMM."""
        if op.target is torch.ops.aten.scaled_dot_product_attention.default:
            least, most = ATTENTION_BLOCK
            sides = (math.ceil(rows / self.partitions),)
            least, most = least // self.partitions, most // self.partitions
            return largest_block(sides, most) >= min(least, *sides)
        if is_gemm_op(op):
            most = self.psum_banks * self.partitions
            least = min(self.partitions, rows)
            return largest_block((rows,), most) >= least
        whole = whole_row_dims(op)
        row_bytes = math.prod(op.shape[-whole:])
        row_bytes *= op.args[0].value.element_size()
        most = self.scratchpad_size // 3 // row_bytes
        sizes = *op.shape[: -whole - 1], rows
        least = min(self.partitions, most, math.prod(sizes))
        is_even = rows == op.shape[-whole - 1] or rows % self.partitions == 0
        return is_even and largest_block(sizes, most) >= least

    def backend(self):
        """Trainium's hooks into ``transform()`` and ``compile()``: which ops an
        engine computes (``hardware.unit_of``), the rewrites of those none does
        (``decompositions.py``), convs left unpadded (``pads_matrix_op``), its
        layouts (``layout.transform_layouts``), each value read by slices
        stepping along its last dim computed in the order that makes them
        contiguous (a DMA moves runs of contiguous elements), and the rest of
        the compiler (``compile.py``)."""
        return Backend(
            functools.partial(unit_of, config=self),
            compile_graph,
            decompositions=DECOMPOSITIONS,
            pads_matrix_op=pads_matrix_op,
            takes_rows=self._takes_rows,
            takes_attention=self._takes_attention,
            has_attention_backward=True,
            transform=functools.partial(_transform, config=self),
            reads_stepped_last_dim=False,
            transposing_weight_loads=False,
            dim_order_relation=dim_order_relation,
        )


def _transform(model, config):
    """``Backend.transform``: a training step's attention whose backward has
    no kernel becomes GEMMs; then Trainium's layouts; then the statistics that
    an attention hands its backward."""
    write_out_pairs_without_kernel(model, config._has_backward_kernel)
    transform_layouts(
        model,
        kmajor=config.kmajor_activations,
        partition_bytes=config.partition_bytes,
    )
    keep_attention_statistics(model)
    return model


def _core(target, sbuf_bytes, dram_bandwidth):
    """A core of ``target``: ``sbuf_bytes`` of SBUF, less ``STEP_PINNED_SBUF``
    and ``HOISTED_SBUF`` of each partition, and ``dram_bandwidth`` GB/s of
    DMA."""
    return TrainiumConfig(
        target=target,
        # Each engine computes every float dtype the model holds
        # (``hardware.unit_of`` reads none), so the core has no one vector
        # unit dtype.
        vector_unit_dtype=None,
        # TensorE accumulates in float32 ("The accumulation precision
        # internal to Tensor Engine is float32", ``nki.isa.nc_matmul``), and
        # a flash attention's softmax state follows it; no flag sets it.
        accumulation_dtype="float32",
        # TensorE takes every dtype the model's GEMMs hold
        # (``hardware.unit_of``), so the core lists none.
        matrix_input_dtypes=None,
        pe_array_size=(PARTITIONS, 128),
        vector_lanes=1,
        frequency=2.4,
        scratchpad_size=sbuf_bytes,
        scratchpad_offset=PARTITIONS * (STEP_PINNED_SBUF + HOISTED_SBUF),
        dram_size=12.0,
        dram_bandwidth=dram_bandwidth,
        dram_access_latency=1300.0,
    )


TRN2 = _core("trn2", 28 << 20, 16 * 27.0)
TRN3 = _core("trn3", 30 << 20, 16 * 33.0)
