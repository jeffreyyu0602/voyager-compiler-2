"""Runners: the loops that drive a ``Program``'s stages at run time.

A runner holds a ``Program`` and owns what running it needs beyond one
graph call: the state reset at a sequence start, the prefill lowered per
prompt length, a split cache's folds, CUDA-graph replay (``Generator``), or
the per-step inputs of a sampler (``denoise``).  Like ``pipeline.py`` it may
import both ``quantization`` and ``codegen``.
"""

from voyager_compiler.runners.diffusion import denoise
from voyager_compiler.runners.generation import (
    SEQ_BLOCK,
    Generator,
    causal_lm_stages,
)

__all__ = [
    "Generator",
    "SEQ_BLOCK",
    "causal_lm_stages",
    "denoise",
]
