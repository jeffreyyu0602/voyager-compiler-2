"""Voyager's own builders, beside the shared ones in ``codegen/bufferize``:
the two kernels of the SpMM engine's outlier CSR.

``quantize_mx_outlier`` builds the producer, the shared loop plus the packed
CSR store, and ``sparse_gemm`` a consumer, the shared loop plus the gather
of a row tile's blocks.  Voyager's ``Backend`` lists them
(``backend/voyager/config.py``).
"""

from .quantize_mx_outlier import build_quantize_mx_outlier
from .sparse_gemm import build_sparse_gemm

__all__ = ["build_quantize_mx_outlier", "build_sparse_gemm"]
