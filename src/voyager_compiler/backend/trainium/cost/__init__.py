"""Trainium's op models: whether a tiling fits SBUF and PSUM and what it
costs on a NeuronCore.

``gemm`` fits and prices a kernel around a matmul (``TrainiumGemm``) or a
matrix-vector one (``TrainiumGemv``), a ``block_gemm`` around either
(``TrainiumBlockGemm``, ``TrainiumBlockGemv``), ``index`` a gather
(``TrainiumGather``), ``vector`` a kernel of vector ops
(``TrainiumVector``) or one a max pool opens (``TrainiumPool``), and
``attention`` a K-major flash attention (``TrainiumAttention``).
"""

from .attention import TrainiumAttention
from .gemm import (
    TrainiumBlockGemm,
    TrainiumBlockGemv,
    TrainiumGemm,
    TrainiumGemv,
)
from .index import TrainiumGather
from .vector import TrainiumPool, TrainiumVector

__all__ = [
    "TrainiumAttention",
    "TrainiumBlockGemm",
    "TrainiumBlockGemv",
    "TrainiumGather",
    "TrainiumGemm",
    "TrainiumGemv",
    "TrainiumPool",
    "TrainiumVector",
]
