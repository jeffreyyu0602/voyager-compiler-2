"""Voyager's op models: whether a tiling fits the banked scratchpad and what
it costs.

``gemm`` fits and prices a GEMM (``VoyagerGemm``, its program's latency in
``RuntimeCalculator``), ``grid`` a kernel the grid search tiles
(``VoyagerGrid``), ``attention`` a flash attention (``VoyagerAttention``) and
``choice`` a kernel planned two ways, each tiling priced under both
(``PassListChoice``).  ``pricing`` holds the per-pass prices they share
and ``step_program`` the timing of one step's passes.
"""

from .attention import VoyagerAttention
from .choice import PassListChoice
from .gemm import Role, RuntimeCalculator, VoyagerGemm
from .grid import VoyagerGrid

__all__ = [
    "PassListChoice",
    "Role",
    "RuntimeCalculator",
    "VoyagerAttention",
    "VoyagerGemm",
    "VoyagerGrid",
]
