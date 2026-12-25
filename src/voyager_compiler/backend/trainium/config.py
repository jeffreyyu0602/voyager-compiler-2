"""One Trainium NeuronCore, described to the shared compiler.

``TrainiumConfig`` is an ``AcceleratorConfig`` -- the fields the shared passes,
tile search and memory planner read -- plus what Trainium's runtime model
(``TrainiumModel``) needs: the other engines' clocks and rates, the matmul's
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
from dataclasses import dataclass, replace

from voyager_compiler.backend.hooks import Backend
from voyager_compiler.codegen.bufferize import SHARED_BUILDERS, BuilderRule
from voyager_compiler.hardware_config import AcceleratorConfig
from voyager_compiler.ops import is_conv2d, is_linear, is_matmul

from .bufferize import (
    build_attention,
    build_block_gemm,
    build_gather,
    build_gemm,
    build_vector,
)
from .decompositions import DECOMPOSITIONS
from .emit import emit
from .hardware import HOISTED_SBUF, PARTITIONS, is_depthwise, unit_of
from .layout import dim_order_relation, transform_layouts
from .model import TrainiumModel
from .ops import BLOCK_GEMM, SDPA_KMAJOR
from .hardware import GATHERS

# Bytes of each SBUF partition a step's neuronx-cc compile pins for itself:
# its dynamic DMA scratch (``--dynamic-dma-scratch-size-per-partition``,
# 16 KiB) and 8 more.  A kernel's buffers beside them would be spilled.
STEP_PINNED_SBUF = 16392

# A gather and a ``block_gemm`` lower by Trainium's index builders.
GATHER_RULE = BuilderRule(
    "trainium_gather",
    lambda node, anchor: anchor.target in GATHERS,
    build_gather,
)
BLOCK_GEMM_RULE = BuilderRule(
    "trainium_block_gemm",
    lambda node, anchor: anchor.target is BLOCK_GEMM,
    build_block_gemm,
)
# A dense GEMM -- ``linear``, ``matmul`` and their MX forms -- a dense conv
# and a K-major flash attention lower by Trainium's own builders; a
# depthwise conv is a kernel of vector ops (``VECTOR_RULES``).
GEMM_RULE = BuilderRule(
    "trainium_gemm",
    lambda node, anchor: (
        is_linear(anchor)
        or is_matmul(anchor)
        or (is_conv2d(anchor) and not is_depthwise(anchor))
    ),
    build_gemm,
)
ATTENTION_RULE = BuilderRule(
    "trainium_attention",
    lambda node, anchor: anchor.target is SDPA_KMAJOR,
    build_attention,
)
# A kernel of vector ops and one a pool opens are the shared builders'
# kernels, a transpose in one written as TensorE runs it.
VECTOR_RULES = tuple(
    replace(rule, build=build_vector)
    for rule in SHARED_BUILDERS
    if rule.name in ("pool", "pointwise")
)


def pads_matrix_op(op):
    """Whether ``transform()`` pads matrix op ``op``'s channels to the 128 x
    128 array (``Backend.pads_matrix_op``): a GEMM's, not a conv's, whose
    taps contract any number of channels on TensorE and whose depthwise
    taps run per channel on VectorE."""
    return not is_conv2d(op)


def is_kernel_move(op):
    """Whether Trainium runs data-movement op ``op`` as a kernel of its own
    (``Backend.is_kernel_move``): a gather (``embedding``, an ``index`` no
    rewrite took, ``plan/index.py``), whose rows an indirect DMA moves by
    positions read at run time."""
    return op.op == "call_function" and op.target in GATHERS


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
        scalar_elements: Elements per partition ScalarE moves a cycle.
        tensor_overhead_cycles: Fixed TensorE cycles each matmul or
            transpose costs on top of its columns.
        vector_overhead_ns: Fixed time each VectorE instruction costs on
            top of its elements.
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
        kernel_overhead_ns: Fixed time per kernel, beyond its sweep.
        kmajor_activations: Store the activations between matrix-matrix
            GEMMs K-major, ``[features, tokens]``, wherever that transposes
            fewer blocks (``normalize_activation_layout``, run by the
            backend's ``transform``); else they stay row-major.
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
    scalar_elements: int = 1
    tensor_overhead_cycles: int = 6
    vector_overhead_ns: float = 160.0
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
    kernel_overhead_ns: float = 0.0
    kmajor_activations: bool = True
    record_references: bool = True

    @property
    def partitions(self) -> int:
        """SBUF partitions: TensorE's rows, the matmul contraction."""
        return self.pe_array_size[0]

    @property
    def moving_free_max(self) -> int:
        """Columns of a matmul's moving operand: a PSUM bank of float32."""
        return self.psum_bank_bytes // 4

    @property
    def psum_bytes(self) -> int:
        """PSUM bytes per partition."""
        return self.psum_banks * self.psum_bank_bytes

    @property
    def partition_bytes(self) -> int:
        """Usable SBUF bytes of one partition."""
        return self.usable_scratchpad_size // self.partitions

    def matrix_output_dtype(self) -> None:
        """None: a GEMM's result keeps the model's dtype, TensorE's float32
        accumulation staying in PSUM until the result is written."""
        return None

    def runtime_model(self):
        """This core's ``TrainiumModel``."""
        return TrainiumModel(self)

    def backend(self):
        """Trainium's hooks into ``compile()``: its gather, ``block_gemm``,
        GEMM, attention and vector builders (``bufferize/``) ahead of the
        shared builders, its engines (``hardware.unit_of``), its rewrites of
        the ops no engine computes (``decompositions.py``), its gathers run
        as kernels (``is_kernel_move``), a host program whose every value is
        an HBM tensor (no scalar held by the CPU), no reduction width beyond
        the PE rows, convs left unpadded (``pads_matrix_op``), no sync pass
        (NKI orders the work by its dependences), its activation layout
        under ``kmajor_activations`` and its conv weights contraction-major
        (``layout.transform_layouts``), each GEMM's weight stored in its own
        form (a transposing load runs on TensorE every call), each value
        read by slices stepping along its last dim computed in the order
        that makes them contiguous (a DMA moves runs of contiguous
        elements), and its output: NKI written from the bufferized graph,
        with its references (``emit.py``)."""
        return Backend(
            (
                GATHER_RULE,
                BLOCK_GEMM_RULE,
                GEMM_RULE,
                ATTENTION_RULE,
                *VECTOR_RULES,
                *SHARED_BUILDERS,
            ),
            unit_of,
            emit,
            decompositions=DECOMPOSITIONS,
            pads_matrix_op=pads_matrix_op,
            is_kernel_move=is_kernel_move,
            store_lag=0,
            # The program copies in what a kernel stored into a window: with
            # rows apart that is no less than the host's own join.
            pitched_stores=False,
            transform=functools.partial(
                transform_layouts,
                kmajor=self.kmajor_activations,
                partition_bytes=self.partition_bytes,
            ),
            reads_stepped_last_dim=False,
            transposing_weight_loads=False,
            dim_order_relation=dim_order_relation,
        )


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


# The ``transform`` layouts: every GEMM weight read contraction-major
# (``"ck"``, [in, out]; K is the output dim), so a weight tile lands with the
# contraction on the partitions TensorE contracts over, which stores a weight
# every GEMM reads so that way (``decide_stored_layouts``), so its load
# transposes nothing; and feature maps NCHW, so a pool tile has H on the
# partitions and W on the free axis.  The activations between matrix-matrix
# GEMMs are stored contraction-major for the same reason by the backend's
# own rewrite (``TrainiumConfig.kmajor_activations``).
LAYOUT = {
    "conv2d_layout": "NCHW,OIHW->NCHW",
    "gemm_layout": "xc,ck->xk",
    "gemv_layout": "xc,ck->xk",
}

TRN2 = _core("trn2", 28 << 20, 16 * 27.0)
TRN3 = _core("trn3", 30 << 20, 16 * 33.0)
