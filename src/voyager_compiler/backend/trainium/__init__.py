"""AWS Trainium as a target of the shared compiler: one NeuronCore
(``TrainiumConfig``), its rewrites of the graph, its planner, cost model and
loop nests, and the writer of its NKI, which decides nothing."""

from .config import TRN2, TRN3, TrainiumConfig

__all__ = ["TRN2", "TRN3", "TrainiumConfig"]
