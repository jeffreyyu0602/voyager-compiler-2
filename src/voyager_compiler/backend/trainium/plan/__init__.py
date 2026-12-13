"""Trainium's planners: each kernel's pass list, one NKI instruction per
pass.

``base`` holds the rule every Trainium planner shares
(``TrainiumPlanner``), ``vector`` the planners of a kernel of vector ops and
of one a max pool opens, ``gemm`` that of a kernel around a matmul,
``conv`` that of one around a dense conv, and
``chunks`` how the writer cuts a pass's ops into chunks and the scratch
tiles each computes in.
"""

from .base import TrainiumPlanner
from .conv import TrainiumConvPlanner
from .gemm import TrainiumMatrixPlanner
from .vector import TrainiumPoolPlanner, TrainiumVectorPlanner

__all__ = [
    "TrainiumConvPlanner",
    "TrainiumMatrixPlanner",
    "TrainiumPlanner",
    "TrainiumPoolPlanner",
    "TrainiumVectorPlanner",
]
