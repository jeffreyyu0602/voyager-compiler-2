"""Trainium's own builders, which its ``Backend`` puts ahead of the shared
ones (``backend/trainium/config.py``).

``gemm`` writes a GEMM's matmul pass as the NeuronCore runs it
(``build_gemm``) and the shared kernels of vector ops with their transposes
on TensorE (``build_vector``); ``attention`` writes Trainium's own schedule of
a K-major flash attention (``build_attention``); ``index`` writes a gather
(``build_gather``) and a ``block_gemm`` run block after block
(``build_block_gemm``).
"""

from .attention import build_attention
from .gemm import build_gemm, build_vector
from .index import build_block_gemm, build_gather

__all__ = [
    "build_attention",
    "build_block_gemm",
    "build_gather",
    "build_gemm",
    "build_vector",
]
