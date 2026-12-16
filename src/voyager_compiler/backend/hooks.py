"""What a target adds to the shared ``compile()``: a ``Backend``.

A config's ``backend()`` returns it.  ``compile()`` bufferizes with its
builders and hands the result to its ``emit``.
"""

from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Tuple

from torch.fx import Graph, GraphModule, Node

from voyager_compiler.codegen.bufferize import BuilderRule
from voyager_compiler.codegen.tiling import FusionGroup, OpUnit


def no_fusion_groups(graph: Graph) -> Tuple[FusionGroup, ...]:
    """The fusion groups of a target whose units pass every value through
    memory: none for any ``graph``."""
    return ()


def no_reduction_width(op: Node) -> int:
    """The reduction width of a target whose units add none beside the PE
    array's rows and the MX block: 1 for every GEMM ``op``."""
    return 1


def pads_every_matrix_op(op: Node) -> bool:
    """Whether ``transform()`` pads matrix op ``op``'s channels to the PE
    array: yes for every one, on a target whose array takes whole rows and
    columns only."""
    return True


def no_kernel_moves(op: Node) -> bool:
    """Whether a target runs data-movement op ``op`` as a kernel of its
    own: no, on a target whose host program moves every one."""
    return False


@dataclass(frozen=True)
class SyncUnits:
    """The units and counters the sync pass synchronizes a target with.

    A dispatch's waits fall in two groups, the IR's ``UNITS``: its
    matrix-class pass (on any unit but the vector unit and the CPU) and its
    vector pass.  Each group posts on a counter of its own.

    Attributes:
        matrix_counter: The IR name of the matrix-class passes' counter.
        vector_counter: The IR name of the vector passes' counter.
        vector_unit: The unit (``Backend.unit_of``) whose passes form the
            vector group.
        spmm_unit: The unit an SpMM (an ``spmm_csr``, or a GEMM fusing one
            through its CSR operands) runs on, whose result the vector unit
            stores.
        num_counters: The hardware counters, ids ``0 .. num_counters - 1``.
        reserved_counter: The id the compiler never hands out, or ``None``.
        waits_per_unit: The waits one unit's pass can queue.
    """

    matrix_counter: str
    vector_counter: str
    vector_unit: str
    spmm_unit: str
    num_counters: int
    reserved_counter: Optional[int]
    waits_per_unit: int

    @property
    def counter_ids(self) -> list:
        """The ids the compiler hands out, lowest first."""
        return [
            i for i in range(self.num_counters) if i != self.reserved_counter
        ]


@dataclass(frozen=True)
class Backend:
    """A target's hooks into ``compile()``.

    Attributes:
        emit: The target's output of a compiled program, everything
            ``compile()`` does after bufferization: called with the
            bufferized graph, the config, the flat inputs, the output
            directory and ``compile()``'s output options as keywords
            (``install_constants``, ``planned``, ``stored``,
            ``dump_tensors``, ``check_sync``); returns what ``compile()``
            returns.  Voyager's plans memory, synchronizes and writes the
            ``voyager`` IR (``backend/voyager/emit.py``); Trainium's writes
            NKI (``backend/trainium/emit.py``).
        builders: The rules that pick each compute node's builder, tried in
            order; a rule ahead of ``SHARED_BUILDERS`` replaces the shared
            builder for the nodes it matches.
        unit_of: Which unit runs an op, as the op stands in its graph
            (``OpUnit``): a name the target's planners record in
            ``Pass.units``, or ``HOST_UNIT`` for the control CPU, with why
            when no unit computes the op.  The builders ask it which ops of
            a nest are dispatches and which units a flash attention's
            dispatch runs on; the sync pass, which ops the CPU runs.  An op
            no unit computes: ``transform()`` rewrites it by
            ``decompositions`` or tabulates it when it can
            (``fold_constant_generators``), op fusion keeps it out of every
            kernel, and bufferization leaves it whole in DRAM.
        fusion_groups: The groups of nodes the target must build as one
            kernel (``FusionGroup``), in program order: a pure function of
            a graph before grouping.  Op fusion builds each group as one
            kernel, its views and data moves taken by its loads and
            stores, before any merge chosen by cost and before any load
            takes a move; a group it cannot build is an error.
        cpu_holds_scalars: Whether the control CPU keeps a one-element
            result it computes, and only ops read, in a local variable of
            its program, which the IR names as a scalar; False for a
            target whose host keeps every value in the target's memory,
            where such a result is a DRAM tensor like any other.
        decompositions: Op -> how the target's units compute it as a chain
            of ops they have (``decompose_unsupported_ops``): an op no unit
            computes as it stands that the table names stays on the
            accelerator.  Empty for a target that rewrites nothing.
        reduction_width: The width a GEMM's reduction pads to a multiple
            of for the unit that runs it, beside the PE array's rows and
            the MX block; 1 when its unit adds none.
        pads_matrix_op: Whether ``transform()`` pads a matrix op's channels
            to the PE array (``pad_matrix_op_dimensions``); every one by
            default.
        is_kernel_move: Whether the target runs a data-movement op as a
            kernel of its own, beside the compute ops (``is_kernel_node``):
            op fusion tiles it and the target's builders build it; no op
            by default, the host program moving each.
        sync_units: The units and counters of Voyager's sync pass, which
            wraps every dispatch in a ``commit`` and derives the
            unit-counter waits; ``None`` for a target whose own toolchain
            orders the work.
        store_lag: Steps a pipelined GEMM / conv nest's stores trail its
            compute (``PipelinedKernel``'s ``lag``).  At 1 a tile's store
            overlaps the next tile's compute, and a split reduction with a
            tail may rotate its partial sum over two scratch slots; at 0
            each step stores its own tile from one scratch slot.
        transform: The target's own rewrite of the graph, which
            ``transform()`` runs in place once every GEMM's weight is in
            its layout, before the vector ops are padded; ``None`` for
            none.
        reads_stepped_last_dim: Whether the target's units read a slice
            that steps along a value's last dim element by element.  When
            they do not, ``Program.transform`` computes each value so read
            in the order that makes its slices contiguous
            (``reorder_stepped_reads``).
        transposing_weight_loads: Whether a GEMM reads a constant weight
            stored with its last two dims swapped through its load, which
            transposes it (``decide_stored_layouts``); False for a target
            whose transposing load costs every call, where each GEMM reads
            a copy of the weight stored in its own form.
        dim_order_relation: How an op of the target's own library relates
            the dim orders of its operands and result
            (``reorder_stepped_reads``): ``(node, key, order)`` -> the order
            each operand (by key) and the result (``dim_order.RESULT``)
            must hold when operand or result ``key`` holds ``order``, or
            None when the op takes no order there; ``None`` for a target
            with no such op.
    """

    builders: tuple[BuilderRule, ...]
    unit_of: Callable[[Node], OpUnit]
    emit: Callable[..., object]
    fusion_groups: Callable[[Graph], Tuple[FusionGroup, ...]] = no_fusion_groups
    cpu_holds_scalars: bool = False
    decompositions: Mapping[object, Callable] = field(default_factory=dict)
    reduction_width: Callable[[Node], int] = no_reduction_width
    pads_matrix_op: Callable[[Node], bool] = pads_every_matrix_op
    is_kernel_move: Callable[[Node], bool] = no_kernel_moves
    sync_units: Optional[SyncUnits] = None
    store_lag: int = 1
    transform: Optional[Callable[[GraphModule], None]] = None
    reads_stepped_last_dim: bool = True
    transposing_weight_loads: bool = True
    dim_order_relation: Optional[Callable] = None
