"""AWS Trainium as a target of the shared compiler.

The shared compiler tiles and bufferizes a model for one NeuronCore
(``TrainiumConfig``, priced by ``TrainiumModel``), Trainium's builders
deciding each buffer's layout, PSUM use and instruction, and its output
(``emit.py``) writes NKI from the bufferized graph without deciding
anything.
"""

from .config import LAYOUT, TRN2, TRN3, TrainiumConfig
from .model import TrainiumModel

__all__ = [
    "LAYOUT",
    "TRN2",
    "TRN3",
    "TrainiumConfig",
    "TrainiumModel",
]
