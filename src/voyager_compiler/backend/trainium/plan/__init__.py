"""Trainium's planners: each kernel's pass list, one NKI instruction per
pass.

``base`` holds the rule every Trainium planner shares
(``TrainiumPlanner``), ``vector`` the planners of a kernel of vector ops and
of one a max pool opens, ``gemm`` that of a kernel around a matmul,
``conv`` that of one around a dense conv, ``index`` that of a gather,
``block_gemm`` that of a grouped GEMM run block after block, and
``chunks`` how the writer cuts a pass's ops into chunks and the scratch
tiles each computes in.
"""

from .base import TrainiumPlanner
from .block_gemm import TrainiumBlockGemmPlanner
from .conv import TrainiumConvPlanner
from .gemm import TrainiumMatrixPlanner
from .index import TrainiumGatherPlanner
from .vector import TrainiumPoolPlanner, TrainiumVectorPlanner

__all__ = [
    "TrainiumBlockGemmPlanner",
    "TrainiumConvPlanner",
    "TrainiumGatherPlanner",
    "TrainiumMatrixPlanner",
    "TrainiumPlanner",
    "TrainiumPoolPlanner",
    "TrainiumVectorPlanner",
]
