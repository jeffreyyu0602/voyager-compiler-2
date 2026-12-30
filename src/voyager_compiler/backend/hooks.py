"""What a target adds to the shared ``transform()`` and ``compile()``: a
``Backend``, which a config's ``backend()`` returns.
"""

from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    FrozenSet,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

from torch.fx import GraphModule, Node

# How many per cent of a program's DRAM traffic one per cent of its latency is
# worth on Voyager, when tilings and fusions are chosen.
DEFAULT_LATENCY_WEIGHT = 5.0
# Search and price every merge as it is tried; off, a merge stands when its
# structural checks pass and the merged kernel has a tiling.
DEFAULT_BENCHMARK_FUSION = True
# The unit a backend's ``unit_of`` names for an op the control CPU runs.
HOST_UNIT = "cpu"


class OpUnit(NamedTuple):
    """Which unit runs an op, as a backend's ``unit_of`` answers it.

    Attributes:
        unit: The unit's name; ``HOST_UNIT`` for the control CPU.
        cpu_reason: Why no unit computes the op, so the CPU runs it as an
            op of its own, outside every kernel; ``None`` when a unit
            computes it, and for a data transfer the CPU runs between DRAM
            buffers (a clone).
        scalar_work: Whether the op is scalar work, the reason no unit
            computes it: its result and every tensor operand hold one
            element (``node_info.is_scalar_work``).
        unsupported_dtype: Whether the op's dtype is the reason no unit
            computes it: the unit that would does not take that dtype, so
            the op stays the CPU's however its data is moved.
    """

    unit: str
    cpu_reason: Optional[str] = None
    scalar_work: bool = False
    unsupported_dtype: bool = False

    @property
    def unsupported(self) -> bool:
        """Is the op one a unit would compute in another form, so a
        rewrite into ops a unit computes, or a table, takes it off the
        CPU?  An op no unit computes (``cpu_reason``), scalar work
        excepted: that is the CPU's in every form."""
        return self.cpu_reason is not None and not self.scalar_work


def no_reduction_width(op: Node) -> int:
    """The reduction width of a target whose units add none beside the PE
    array's rows and the MX block: 1 for every GEMM ``op``."""
    return 1


def takes_any_rows(op: Node, rows: int) -> bool:
    """``Backend.takes_rows`` of a target that needs no padded rows."""
    return True


def takes_any_attention(op: Node) -> bool:
    """``Backend.takes_attention`` of a target whose array takes them all."""
    return True


def runs_every_conv(conv: Node) -> bool:
    """Whether the array runs ``conv``: yes for every one, on a target whose
    layout pass names what it does not run."""
    return True


def pads_every_matrix_op(op: Node) -> bool:
    """Whether ``transform()`` pads matrix op ``op``'s channels to the PE
    array: yes for every one, on a target whose array takes whole rows and
    columns only."""
    return True


def may_part_any(op: Node, reader: Node) -> bool:
    """Whether something may stand between ``op`` and ``reader``: yes for every
    pair, on a target whose units can read all that they store."""
    return True


@dataclass(frozen=True)
class CompileOptions:
    """What ``compile()`` is asked for beside the graph, its inputs and the
    output directory: its arguments of these names, for a target to read what
    it has a use for."""

    name: str
    benchmark_fusion: bool
    exact_fusion: bool
    latency_weight: float
    bool_mask: bool
    check_kernels: bool
    check_sync: bool
    dump_tensors: bool
    report: Any
    planned: Sequence[Tuple[GraphModule, list]]
    replay: Optional[Sequence[dict]]


@dataclass(frozen=True)
class Backend:
    """A target's hooks into ``transform()`` and ``compile()``.

    Attributes:
        compile: Compiles a transformed graph, its shapes propagated: called
            with the graph, the config, the flat inputs, the output directory
            and the ``CompileOptions``, it groups the graph into kernels,
            writes ``kernels.json``, ``kernels.txt``, the decisions and the
            target's own files, and returns what ``compile()`` returns.
            Voyager's is ``backend/voyager/emit.py``, Trainium's
            ``backend/trainium/compile.py``.
        unit_of: Which unit runs an op, as the op stands in its graph
            (``OpUnit``): the unit's name, or ``HOST_UNIT`` for the control
            CPU, with why
            when no unit computes the op.  An op no unit computes:
            ``transform()`` rewrites it by ``decompositions`` or tabulates
            it when it can (``fold_constant_generators``), op fusion keeps
            it out of every kernel, and bufferization leaves it whole in
            DRAM.
        whole_ops: The ops of ``export_utils.OPTIONAL_OPS`` that the target
            wants whole; ``transform()`` splits the others into core ATen.
        has_attention_backward: Whether the target has a kernel for the
            backward of an attention (``sdpa_backward``); if not,
            ``transform()`` writes a training step's attention and its
            backward as GEMMs and a softmax.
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
            to the PE array, and a pool's to whole vectors
            (``pad_matrix_op_dimensions``); every one by default.
        may_part: Whether a pass of ``transform()`` may put a move, such as a
            slice, a crop or a permute, between an op and one that reads its
            result: not if no unit can read that result once it is stored.
        takes_rows: Whether the unit takes an op well with so many rows, the
            tokens of an attention: ``(op, rows)``.  A loop takes equal blocks,
            so some counts leave only blocks that are too small.
            ``transform()`` pads the rows of a GEMM, a norm, a softmax or an
            attention to the next count that the unit takes well.
        takes_attention: Whether the array computes an attention faster than
            the vector unit its products and sums.  The array needs a step for
            each set of keys at least, however little it has to do in it.
            ``transform()`` writes any other out
            (``write_out_small_attentions``).
        runs_conv: Whether a unit runs a conv, as the export has it, as one.
            Any other becomes a GEMM for each group ahead of the quantizer
            (``replace_unrun_convs``).
        pads_images: Whether the zeros that a model puts around the image of
            a conv become the conv's own padding (``rewrite_gemms``).  So
            where nothing is computed ahead of a conv in its kernel: the
            kernel before quantizes the image as it stores it, and no store
            pads.  Not where the conv's kernel quantizes its image: the load
            has to bring the zeros ahead of that.
        transform: The target's own rewrite of the graph, which
            ``transform()`` runs in place before the vector ops are padded;
            ``None`` for none.  Its layout pass is a part of it: until then
            every GEMM, conv and pool is PyTorch's, in PyTorch's order.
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

    unit_of: Callable[[Node], OpUnit]
    compile: Callable[..., object]
    whole_ops: FrozenSet[object] = frozenset()
    has_attention_backward: bool = False
    cpu_holds_scalars: bool = False
    decompositions: Mapping[object, Callable] = field(default_factory=dict)
    reduction_width: Callable[[Node], int] = no_reduction_width
    pads_matrix_op: Callable[[Node], bool] = pads_every_matrix_op
    takes_rows: Callable[[Node, int], bool] = takes_any_rows
    may_part: Callable[[Node, Node], bool] = may_part_any
    takes_attention: Callable[[Node], bool] = takes_any_attention
    runs_conv: Callable[[Node], bool] = runs_every_conv
    pads_images: bool = False
    transform: Optional[Callable[[GraphModule], None]] = None
    reads_stepped_last_dim: bool = True
    transposing_weight_loads: bool = True
    dim_order_relation: Optional[Callable] = None
