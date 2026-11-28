"""Voyager's schedule on AWS Trainium.

The shared compiler tiles, bufferizes and plans a model for one NeuronCore
(``TrainiumConfig``, priced by ``TrainiumModel``), and the translator turns
the ``model.txt`` it writes into NKI kernels without deciding anything.
An NKI instruction that does the work of several ops is a pass the planner
matched to one of its forms (``patterns.FORMS``), or ops a builder wrote as
one, outlined into a fused op that states the instruction by role.
"""

from .config import LAYOUT, TRN2, TRN3, TrainiumConfig
from .model import TrainiumModel
from .patterns import FORMS
from .step import write_step
from .translate import immediates, record, translate, write_predicted

__all__ = [
    "FORMS",
    "LAYOUT",
    "TRN2",
    "TRN3",
    "TrainiumConfig",
    "TrainiumModel",
    "immediates",
    "record",
    "translate",
    "write_predicted",
    "write_step",
]
