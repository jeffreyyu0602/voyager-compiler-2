"""One record per kernel of what its planner and its fit decided under a
tiling (``KernelPlan``), which the cost model and the builders read rather
than work out again.

The planner fills in the pass decisions (``TrainiumPlanner.plan``): each
pass's instruction, the matmul's rounds, operands, staged loads, stack,
crops and eviction width, and what each slice of the kernel is.  The fit
(``hardware.place``) fills in each buffer's layout on the partitions.  The
record rides on the placement (``TrainiumPlacement.plan``) from the search
to the builders.

The record enters the key the bufferizer caches built kernels under, with
every other field of the kernel's ``TileResult``, so it holds only values
with a canonical form (no ``frozenset``, no object without fields) and
names nothing a kernel's layer names: a pass's op is its position in the
pass's graph, a kernel op its position among the kernel's ops, a buffer
its pass-list name (which the key maps to its position), a form its name.
"""

from dataclasses import dataclass, field, replace
from typing import Optional

# What a slice of a kernel is, by the name of its op (``KernelPlan.slices``).
# A window a kernel input's load lands (``PassPlanner.load_moves``).
LOAD_MOVE = "load move"
# One part of a stacked linear's result (``plan.gemm.part_windows``).
STACK_PART = "stack part"
# A crop of a matmul's result from its first column (``crop_windows``).
CROP = "crop"
# A stepped window of a matmul's result the eviction reads.
STEPPED_EVICTION = "stepped eviction window"
# A stepped window of a computed value a vector instruction reads.
STEPPED_WINDOW = "stepped window"
# A window of the columns of an input tile a vector kernel reads whole.
INPUT_COLUMNS = "column window of an input tile"


@dataclass(frozen=True)
class StagedLoad:
    """A matmul operand TensorE transposes as it loads: the DMA lands its
    tile as stored into ``staging``, then TensorE transposes it through the
    PSUM ``box`` into the operand's slot (``bufferize.gemm.load_transposed``).

    Attributes:
        operand: The ``InputSpec`` of the operand's tile.
        staging: The ``ScratchSpec`` of its staging slots.
        box: The ``ScratchSpec`` of the PSUM box.
    """

    operand: object
    staging: object
    box: object


@dataclass(frozen=True)
class MatmulRound:
    """One pass holding the kernel's matmul: a round of its reduction, its
    ops by their positions in the pass's graph.

    Attributes:
        index: The pass's position in the list.
        anchor: The position of its matmul.
        head: The position of the op whose result PSUM holds: the add of
            the product to the sum PSUM keeps, or the matmul.
        accumulates: The pass adds its product to the sum PSUM keeps.
        keeps: The pass writes its result back to PSUM for a later round,
            evicting nothing.
        riding: The positions of the ops riding the result out of PSUM, in
            order.
        operands: The ``in_specs`` entry each operand of the matmul reads,
            by role (``"x"``, ``"w"``, ``"bias"``, ``"input_scale"``,
            ``"weight_scale"``).
        staged_loads: The ``StagedLoad`` of each operand TensorE transposes
            as it loads.
    """

    index: int
    anchor: str
    head: str
    accumulates: bool
    keeps: bool
    riding: tuple
    operands: dict
    staged_loads: tuple


@dataclass(frozen=True)
class MatmulPlan:
    """What the planner decided of a kernel's matmul.

    Attributes:
        rounds: The ``MatmulRound`` of each pass holding the matmul, in
            order: one for a reduction of one step, one per kind of round
            of a split one, the last finishing the sum.
        reduction_steps: The grid steps the matmul reduces over.
        transposes_activation: Each step transposes its row-major
            activation tile on TensorE (the ``TRANSPOSES`` box).
        stack: ``(spans, extent)`` of a stack one after another the ops
            riding the matmul read apart (``plan.gemm.stack_spans``): each
            part's ``(start, end)`` along the result's features, in order,
            and their end; ``None`` for none.
        stack_windows: The positions, in the finishing round's pass, of the
            slices reading the stack's parts.
        crops: Each crop of the result (``plan.gemm.crop_windows``), by its
            position in the finishing round's pass -> the column it ends
            at.
        result_tile: The matmul's result tile as PSUM holds it (``[cols,
            rows]`` when stored transposed); ``None`` for a conv, whose
            steps cut their own.
        evict_views: The shapes the views riding the eviction give the
            values they view, which cut each slice's rows (``row_step``,
            ``run_groups``); empty for a conv.
        evict_width: The columns of each slice evicted out of PSUM: the
            most, up to a bank of float32, that hold whole blocks of each
            view riding the eviction; ``None`` for a conv.
    """

    rounds: tuple
    reduction_steps: int
    transposes_activation: bool
    stack: Optional[tuple]
    stack_windows: tuple
    crops: dict
    result_tile: Optional[tuple]
    evict_views: tuple
    evict_width: Optional[int]

    @property
    def finishing(self):
        """The round that finishes the sum, the last."""
        return self.rounds[-1]


@dataclass(frozen=True)
class KernelPlan:
    """A kernel's decisions under one tiling.

    Attributes:
        passes: The shared pass list, unchanged; shared code reads only it.
        grid: The tiling's grid.
        forms: The name of each pass's instruction form (``forms.Form``)
            when its ops are one instruction, else ``None``, by position.
        matmul: The ``MatmulPlan`` of a kernel around a matmul, else
            ``None``.
        slices: Each slice of the kernel the passes hold or a load takes, by
            its position among the kernel graph's nodes -> what it is
            (``LOAD_MOVE``, ``STACK_PART``, ...).
        layouts: Each on-chip buffer laid out otherwise than in rows, by
            name -> its layout (``bufferize.layouts``); the fit fills it in.
    """

    passes: tuple
    grid: tuple
    forms: tuple
    matmul: Optional[MatmulPlan] = None
    slices: dict = field(default_factory=dict)
    layouts: dict = field(default_factory=dict)

    def with_layouts(self, layouts):
        """This record with the fit's ``layouts``."""
        return replace(self, layouts=layouts)
