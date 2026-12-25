"""Kernel fusion: decide which kernels share a tile loop.

Every compute op, and every cast between floating-point dtypes
(``is_kernel_node``), starts as a kernel of its own, except an op no unit of
the target computes (``OpUnit.cpu_reason``), which the control CPU runs
outside every kernel.  ``fuse_kernels`` merges
pairs -- a producer and a kernel that reads it, or two kernels reading one
tensor -- largest DRAM saving first, while every check passes: no cycle,
the backend's ``can_fuse``, one matrix op, one iteration space
(``normalize_group``), a pass list (``select_instructions``), a tiling that fits
and, unless pricing is off (``benchmark_fusion``), the merge rule.  The
procedure knows no target: the hardware rules, the pass lists and the prices
come from the backend through ``tiler.model``.

A merged group becomes one ``call_module`` standing where its last member
stood; a lone op stays a bare op.  Every kernel leaves with its search's
``TileResult`` -- the tiling, the placement and the pass list -- stamped as
``meta["tile_result"]``, which the builders read.
"""

import logging
import math
import operator
from dataclasses import dataclass, field, replace
from typing import List, Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch._ops import OpOverload
from torch.fx import Graph, GraphModule, Node

from voyager_compiler.timing import print_tally, timed
from voyager_compiler.codegen.fusion.kernel_table import guard_text
from voyager_compiler.codegen.fusion.replay import (
    VIEW_OPS,
    ReplayLog,
    member_index,
    recorded_tiling,
    target_name,
)
from voyager_compiler.codegen.iteration_space import (
    NormalizationConfig,
    NormalizationError,
)
from voyager_compiler.codegen.node_info import (
    BLOCK_QUANTIZE_OP_NAMES,
    FLASH_ATTENTION_OPS,
    commutes_with_views,
    csr_consumers,
    dtype_byte_size,
    get_anchor_node,
    index_write,
    is_computed_from_no_input,
    is_data_move,
    is_elementwise_node,
    is_kernel_node,
    is_nop,
    is_per_tensor_qdq,
    is_view,
    is_reduction,
    is_reshape_op,
    is_window,
    last_two_swapped,
    window_start,
    window_step,
    written_buffer,
    op_name,
    reads_before_write,
    repeated_dims,
    stored_bytes,
    swaps_last_two_dims,
    weight_is_ck,
    writes_transposed,
)
from voyager_compiler.codegen.shared_weights import (
    WINDOW_META,
    StoredWeights,
    Window,
)
from voyager_compiler.codegen.subgraph import (
    NORMALIZED_META,
    create_and_insert_subgraph,
)
from voyager_compiler.codegen.tiling import (
    LINKED_RESULTS_META,
    CannotFuse,
    Cost,
    attention_loads,
    held_whole_reason,
    no_tiling_reason,
    pick,
    prefetch_tilings,
    price_tiling,
    search_tiling,
    tile_attention,
    within_tolerance,
)
from voyager_compiler.export_utils import create_getattr_from_value
from voyager_compiler.hardware_config import dram_cycles
from voyager_compiler.ops import is_gemm_op, is_linear
from voyager_compiler.shape_prop import (
    FUNCTIONAL_WRITES,
    buffers_written_by,
    fetch_attr,
    get_arg_value,
    propagate_shape,
    set_node_value,
    viewed_root,
    written_operands,
)

logger = logging.getLogger(__name__)

# Search and price every merge as it is tried; off, a merge stands when its
# structural checks pass and the merged kernel has a tiling.
DEFAULT_BENCHMARK_FUSION = True
# A pointwise kernel is copied into its readers only when it holds at most
# this many ops (Inductor's limit on an inlined value) and has at most this
# many readers (ours: Inductor's ``realize_reads_threshold`` of 4 counts the
# buffers a value reads, not its readers).
MAX_COPIED_OPS = 30
MAX_COPY_READERS = 4

_CLONE = torch.ops.aten.clone.default
_COND = torch.ops.higher_order.cond
_COPY = torch.ops.aten.copy_.default
_OUTLIER_QUANTIZE = torch.ops.quantized_ops.quantize_mx_outlier.default
_DEQUANTIZE = torch.ops.quantized_ops.dequantize.default
# Ops a pair is read through: they move or rename elements and compute
# nothing.
_CONNECTOR_TARGETS = (
    operator.getitem,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.cat.default,
    torch.ops.aten.expand.default,
)
# How ``_legal_trial`` lifts a group's moves to its inputs: as far as they
# lift alone, and through a copy of each op other ops read too.
_LIFT_MOVES = "moves"
_LIFT_COPIES = "copies"
# What the record names as the second side of a producer refused a copy
# into each of its readers.
_COPY_SIDE = ("a copy into each reader",)
_VIEW = torch.ops.aten.view.default
_RESHAPE = torch.ops.aten.reshape.default
_SLICE = torch.ops.aten.slice.Tensor
# The ops that repeat a dim of their operand, which a load reads by block index.
_BROADCASTS = (torch.ops.aten.expand.default, torch.ops.aten.repeat.default)
_CAT = torch.ops.aten.cat.default
_PERMUTE = torch.ops.aten.permute.default
_EXPAND = torch.ops.aten.expand.default
# Views that keep every element in row-major order: a value read through
# them is its own elements, reshaped.
_ORDER_KEEPING_VIEWS = (
    _VIEW,
    _RESHAPE,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.flatten.using_ints,
)
# Connectors a pointwise op does not commute with, so a copy of a pointwise
# producer is not placed behind them, nor are views pushed through them
# inside the producer: a cat joins other tensors, an as_strided addresses
# storage rather than elements, a getitem picks one result of an op.
_NOT_COMMUTING_VIEWS = (
    _CAT,
    torch.ops.aten.as_strided.default,
    operator.getitem,
)
# A stacked linear's record of the linears it stacks (``_StackPart``s) and
# their interleave block, on its node's meta.
STACKED_LINEARS_META = "stacked_linears"
# The operands a linear's weight brings, stacked along its output features.
_WEIGHT_SIDE = ("weight", "bias", "weight_scale")
# Operands of a linear that are neither its activation's nor stacked: the
# weight's codebook, which stacked linears share.
_SHARED_TABLES = ("weight_code",)
# An outlier CSR has one consumer GEMM, so a linear reading one stacks with
# none.
_CSR_KWARGS = ("A_data", "A_indices", "A_indptr")


@dataclass
class FusionRecord:
    """What ``fuse_kernels`` decided, which ``groups_text`` prints.

    Attributes:
        groups: ``(kernel name, member names)`` per kernel, in graph order;
            a bare op is its own only member.
        rejected: ``(first, second, check, detail)`` per pair a check
            refused: the member names of the two kernels (tuples), the
            check's name and what it found, which for a hardware limit
            cites its RTL line.
        not_built: ``(first, second, check, detail)`` per pair the hardware
            allows and the compiler does not build, as ``rejected`` says.
        on_cpu: ``(op name, reason)`` per op no unit of the target
            computes (``OpUnit.cpu_reason``): the control CPU runs it as
            an op of its own, in no kernel.
        apart: Kernel name -> the cycles the merge rule compared the
            merged kernel against (``_Kernel.apart``), per merged kernel
            that was compared.
        replay: What the replay of a decisions file took (``ReplayLog``);
            ``None`` when no file was given.
        stands_for: Each node fusion made to hold the value of a node it
            replaced -> that node: what a group's reader reads for one of
            its results, a copy of a producer, a view of a stacked linear's
            result.  The ``--debug`` group check grades each against the
            value it replaced (``kernel_check.grade_stand_ins``).
    """

    groups: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    not_built: list = field(default_factory=list)
    on_cpu: list = field(default_factory=list)
    apart: dict = field(default_factory=dict)
    replay: Optional[ReplayLog] = None
    stands_for: dict = field(default_factory=dict)


@dataclass(eq=False)
class _PricedMerge:
    """One option ``pick`` chooses among.

    Attributes:
        merged: The merged kernel the option adopts, where a kernel may
            take one of several merges (``_merge_priced_best``); ``None``
            for an option the merge rule compares by cost alone
            (``_merge_rule``).
        cost: The option's ``Cost``: a merge's with the kernels the other
            options would take left apart, or a merged kernel's or its
            sides' own.
        parts: What a merge's ``cost`` sums, each kernel (the merged one
            and those left apart) mapped to its ``Cost``, which ``pick``
            compares two options over; ``None`` for an option priced whole.
    """

    merged: "_Kernel"
    cost: object
    parts: Optional[dict] = None

    @property
    def sides(self):
        """The names of the two kernels it merges."""
        return self.merged.left.names, self.merged.right.names

    @property
    def label(self):
        """What a refusal that lost to it calls it."""
        return " + ".join(self.merged.names)


@dataclass
class _PricedCopy:
    """A pointwise producer copied into each of its readers, as one option
    ``pick`` chooses among beside the merges
    (``_Grouping._merge_priced_best``).

    Attributes:
        candidate: ``(producer, value, readers)``, as
            ``_Grouping._copy_candidates`` gives it.
        cost: The option's ``Cost``: the readers merged with their copies,
            the copies' host ops and the kernels the other options would
            take left apart.
        parts: What ``cost`` sums, each kernel (a reader with its copies,
            a kernel left apart) mapped to its ``Cost``.
    """

    candidate: tuple
    cost: object
    parts: dict

    @property
    def sides(self):
        """The producer's names and the copy side's."""
        return self.candidate[0].names, _COPY_SIDE

    @property
    def label(self):
        """What a refusal that lost to it calls it."""
        return f"{' + '.join(self.candidate[0].names)} copied into its readers"


def _broadcast_through_views(shape, broadcast_shape, views):
    """The shape an operand of ``shape``, broadcast to ``broadcast_shape``
    and taken through the view nodes ``views``, can be read in with its
    broadcast dims kept of one element: the last view's shape with each dim
    the broadcast spans set to 1, when a reshape of the operand gives it
    (its elements in the same order); ``None`` otherwise, as when a view
    merges a broadcast dim with another."""
    probe = torch.empty(tuple(shape), device="meta").expand(
        tuple(broadcast_shape)
    )
    for step in views:
        if not isinstance(step, Node):
            return None
        try:
            probe = step.target(probe, *step.args[1:], **step.kwargs)
        except RuntimeError:
            return None
    compact = tuple(
        1 if stride == 0 else size
        for size, stride in zip(probe.shape, probe.stride())
    )
    if math.prod(compact) != math.prod(shape):
        return None
    expected = torch.empty(compact, device="meta").stride()
    if any(
        size > 1 and stride != want
        for size, stride, want in zip(compact, probe.stride(), expected)
    ):
        return None
    return compact


@dataclass(eq=False)
class _BuiltCopies:
    """A pointwise producer copied into its readers in the model, neither
    kept nor dropped yet (``_Grouping._built_copies``).

    Attributes:
        producer: The kernel copied.
        value: Its result.
        readers: Each reader kernel mapped to the paths it reads ``value``
            through (``_Grouping._copy_reads``).
        copies: ``(reader, copy, end, sites, created)`` per copy: the
            reader kernel, the copy, what it stands for (``value`` or the
            last view of a path), the reader nodes reading it and the
            nodes ``_Grouping._duplicate`` made (none for ``producer``
            itself, which the first direct reader keeps).
        merged: Each reader merged with its copies, in ``readers``' order;
            shorter when a check refused one.
        host: The ``Cost`` of the host ops the copies leave outside every
            kernel (``_host_copy_cost``).
    """

    producer: "_Kernel"
    value: Node
    readers: dict
    copies: list
    merged: list
    host: object


@dataclass(eq=False)
class _Kernel:
    """A kernel while grouping runs: a bare op, or the merge of two.

    Attributes:
        nodes: Its nodes in the model graph, in program order: the compute
            ops and the connectors between them.
        left: One side of the merge that formed it, ``None`` for a bare op.
        right: The other side.
        trial: The node the backend reads it through: the op itself, or
            the ``call_module`` of a detached copy of the group.
        result: Its search's ``TileResult``; ``None`` until searched or
            when no tiling fits.
        searched: Whether ``result`` is its search's answer.
        refused: The limits its model's ``fit`` turned tilings down for
            (``OpModel.refused``), which say why none fits.
        stack: How the merge stacks its sides' linears into one
            (``_Stack``), until the graph is rewritten so; ``None`` for a
            merge that stacks none.
        copies: The bytes of each DRAM copy the stacking causes, each
            written once and read once; the merge rule charges them.
        without_views: ``(state, views)`` while views ``_take_views`` gave
            it have not been searched with it: its ``(nodes, trial,
            result, searched, refused)`` before them, and the views;
            ``None`` otherwise.
        apart: The cycles the merge rule compared it against: the faster
            of its original kernels and the kernels its merge took,
            or for a reader given a copy of its producer the two apart;
            ``None`` until compared.
        given_back: The data moves its sides' loads took that it leaves to
            the host (``_Grouping._without_takes``), which adopting it gives
            back and its price charges.
        moves: The data-movement ops it holds that the target runs as
            kernels (``Backend.is_kernel_move``); empty on a target that
            runs none.
        shared_move: ``(move, readers)`` when it stores ``move``'s result
            once for the kernels of ``readers`` (``_shared_move``), whose
            own copies of the move adopting it replaces; ``None``
            otherwise.
    """

    nodes: List[Node]
    left: Optional["_Kernel"] = None
    right: Optional["_Kernel"] = None
    trial: Optional[Node] = None
    result: object = None
    searched: bool = False
    refused: object = None
    no_pass_list: Optional[CannotFuse] = None
    stack: object = None
    copies: tuple = ()
    without_views: object = None
    apart: Optional[float] = None
    given_back: tuple = ()
    moves: tuple = ()
    shared_move: object = None

    @property
    def members(self):
        """The compute ops it holds; a kernel of data-movement ops the
        target runs as kernels (``moves``) holds none, and is those ops."""
        ops = [n for n in self.nodes if is_kernel_node(n) and not is_nop(n)]
        return ops or [n for n in self.nodes if n in self.moves]

    @property
    def originals(self):
        """The bare kernels it was merged from."""
        if self.left is None:
            return [self]
        return self.left.originals + self.right.originals

    @property
    def names(self):
        """What the reports call it: its members' names."""
        return tuple(n.name for n in self.members)

    @property
    def attention(self):
        """The flash attention it holds, ``None`` for none: such a kernel
        joins no group, holds only the data moves its loads take, and is
        tiled by the attention search (``tile_attention``)."""
        return next(
            (n for n in self.nodes if n.target in FLASH_ATTENTION_OPS), None
        )


def _slowdown(merged, apart):
    """How much slower are kernels as one (``merged``, a ``Cost``) than
    ``apart``, as a fraction of the latency apart?  Infinite against a
    latency of zero."""
    if not apart.latency:
        return math.inf
    return merged.latency / apart.latency - 1.0


def _summed_cost(costs):
    """The ``Cost`` of kernels run one after another, each costing one of
    ``costs``: their latencies and DRAM bytes summed."""
    return Cost(
        sum(cost.latency for cost in costs),
        sum(cost.dram_bytes for cost in costs),
    )


def _views_of_outside_values(nodes, connectors):
    """Which of ``connectors``, the views a merge holds, only view values
    computed outside the group ``nodes`` (in program order): none reads a
    node of ``nodes`` other than such a view."""
    members, outside_views = set(nodes), set()
    for node in nodes:
        if node in connectors and all(
            i not in members or i in outside_views for i in node.all_input_nodes
        ):
            outside_views.add(node)
    return outside_views


def _take_starts(chain):
    """Where may a kernel's take of ``chain`` start, a chain of data moves,
    views and repeats its first node first (``_Grouping._loaded_moves``)?
    At each data move, and at each repeat with the views right ahead of
    it through which the repeat still repeats one dim of their operand,
    which a load reads the repeat through (``load_moves``); a view
    elsewhere ahead of a part (one splitting the dim the repeat then
    repeats, say) costs nothing on the host, as it regroups its source in
    DRAM.

    Returns:
        The indices, the first (the longest part) first.
    """
    starts = set()
    for index, node in enumerate(chain):
        if is_data_move(node):
            starts.add(index)
        elif node.target in _BROADCASTS:
            end = index + 1
            while end < len(chain) and is_view(chain[end]):
                end += 1
            while index and is_view(chain[index - 1]):
                ahead = chain[index - 1]
                if repeated_dims(ahead.args[0], chain[index - 1 : end]) is None:
                    break
                index -= 1
            starts.add(index)
    return sorted(starts)


def _is_connector(node):
    """Whether a pair may be read through ``node``: a view, a reshape, a
    slice, a cat, an expand or the pick of one result."""
    if node.op != "call_function":
        return False
    return (
        node.target in _CONNECTOR_TARGETS or is_nop(node) or is_reshape_op(node)
    )


def _unread_view(node):
    """Whether ``node`` is a view or move that nothing reads, through
    other such nodes: what a reader taking a copy left of its path."""
    return _is_load_chain_node(node) and all(
        _unread_view(user) for user in node.users
    )


def _moves_computed_value(move, inside):
    """Whether data move ``move`` moves a value the nodes ``inside``
    compute, read through the connectors and data moves among them, rather
    than one of their inputs."""
    source = move.args[0]
    while source in inside and (_is_connector(source) or is_data_move(source)):
        source = source.args[0]
    return source in inside


def _copy_key(producer, readers):
    """What ``refused`` holds for copying ``producer`` into ``readers``
    refused: a copy is another candidate once its readers changed."""
    return producer, "copy", frozenset(readers)


def _keeps_element_order(end, value):
    """Whether ``end`` is ``value`` read through views that each keep its
    elements in row-major order (``_ORDER_KEEPING_VIEWS``, ``is_nop``), so
    it is ``value`` reshaped; ``end`` may be ``value`` itself."""
    node = end
    while node is not value:
        if not (node.target in _ORDER_KEEPING_VIEWS or is_nop(node)):
            return False
        node = node.args[0]
    return True


def _is_load_chain_node(node):
    """Whether a load may do ``node`` on the value it loads: a data move
    (``is_data_move``), a view (``is_view``) or a broadcast."""
    return is_data_move(node) or is_view(node) or node.target in _BROADCASTS


def _chain_key(chain):
    """What makes ``chain``, views and moves from a value, alike another:
    the value it reads and each node's ``_address_key``, its operands in
    the chain named by their place."""
    place = {node: index for index, node in enumerate(chain)}
    return (chain[0].args[0],) + tuple(
        _address_key(node, lambda a: place.get(a, a)) for node in chain
    )


def _loaded_bytes(node, paths):
    """How many bytes of ``node``'s tensors does a kernel reading it along
    ``paths`` (each the connectors from ``node`` to one of its readers)
    load?  The union of the slices it reads, each the run of the value the
    path's last slice cuts; all of them when a path reads through no
    slice.  A strided slice counts its own bytes, once however many paths
    read it."""
    size = stored_bytes(node)
    runs, strided = {}, set()
    for path in paths:
        windows = [connector for connector in path if is_window(connector)]
        if not windows:
            return size
        window = windows[-1]
        if window_step(window) != 1:
            strided.add(window)
            continue
        source = window.args[0]
        dim = get_arg_value(window, 1, "dim", 0) % len(source.shape)
        start = window_start(window, source.shape[dim])
        runs.setdefault((source, dim), []).append(
            (start, start + window.shape[dim])
        )
    loaded = sum(map(stored_bytes, strided))
    for (source, dim), spans in runs.items():
        covered, reached = 0, 0
        for start, end in sorted(spans):
            covered += max(end - max(start, reached), 0)
            reached = max(reached, end)
        loaded += stored_bytes(source) * covered // source.shape[dim]
    return min(loaded, size)


# --------------------------------------------------------------------------
# Stacking sibling linears
# --------------------------------------------------------------------------


@dataclass(eq=False)
class _StackPart:
    """One linear of a stack.

    Attributes:
        result: The node standing for the linear's output in the model: the
            linear itself until it is stacked, then the view of the stacked
            result that holds its features.
        features: Its output features.
        operands: Its weight-side operands by role (``_WEIGHT_SIDE``): a
            constant's value, its window of a stack an earlier program of
            the set stored (``_StoredWindow``), the node a value computed
            at run time is read from, or ``None`` for one it lacks.
        dtypes: The stored (quantized) dtype of each operand that has one
            (``meta["dtype"]``), which its stack keeps.
        names: The name of each operand that is a constant, which a later
            program of the set reads its window of the stack by
            (``StoredWeights``).
        transposed: The roles whose constant is stored with its last two
            dims swapped and read through a transpose, which the load does
            (``_stored_operand``); ``operands`` holds the stored tensor.
            The stack is stored and read the same way.
    """

    result: Node
    features: int
    operands: dict
    dtypes: dict
    names: dict = field(default_factory=dict)
    transposed: frozenset = frozenset()


@dataclass(eq=False)
class _Stack:
    """Two sibling linears (each one linear or a stack) as one.

    The stacked weight holds every part's features: one part after another
    (q/k/v), or, when the parts' results combine elementwise, interleaved
    in blocks of ``block`` features, so a tile of a whole number of
    ``len(parts) * block`` features holds matching features of each.

    Attributes:
        linears: The two linear nodes it replaces, in program order.
        parts: Every linear it stacks, in the stacked weight's order.
        block: The interleave block; ``None`` for parts one after another.
        loaded: The weight-side roles computed at run time whose pieces
            the stacked kernel loads into its buffer itself, the ``cat``
            joining them its member, so no host copy joins them
            (``_loading``).
    """

    linears: tuple
    parts: list
    block: Optional[int]
    loaded: frozenset = frozenset()


@dataclass(frozen=True)
class _StoredWindow:
    """A weight-side operand read as its window of a stack an earlier
    program of the set stored (``StoredWeights.read_windows``).

    Attributes:
        stacked: The ``get_attr`` of the stored stack.
        window: The operand's ``Window`` of it.
    """

    stacked: Node
    window: Window


def _runtime_roles(stack):
    """The weight-side roles (``_WEIGHT_SIDE``) of ``stack`` that a part
    reads from a value computed at run time, in that order: a ``cat``
    stacks them each run (``_emit_stack``)."""
    return [
        role
        for role in _WEIGHT_SIDE
        if any(isinstance(part.operands[role], Node) for part in stack.parts)
    ]


def _weight_side(linear):
    """``linear``'s weight-side operand nodes by role, ``None`` for one it
    lacks."""
    return {
        "weight": linear.args[1],
        "bias": get_arg_value(linear, 2, "bias", None),
        "weight_scale": linear.kwargs.get("weight_scale"),
    }


def _operand_feature_dim(linear, role):
    """The dim of ``linear``'s weight-side operand ``role`` that holds its
    output features: a bias's only dim, a weight's and its scale's by the
    weight's layout (``[K, N]`` or ``[N, K]``)."""
    if role == "bias":
        return -1
    return -1 if weight_is_ck(linear) else -2


def _result_feature_dim(linear):
    """The dim of ``linear``'s result that holds its output features: the
    last, or the second last for a result stored transposed."""
    return -2 if writes_transposed(linear) else -1


def _stored_operand(operand):
    """``(stored, transposes)`` of a linear's weight-side ``operand``: the
    node it reads through transposes of the last two dims, which its load
    folds in (``_take_views``), and those transposes, outermost first."""
    transposes = []
    while isinstance(operand, Node) and swaps_last_two_dims(operand):
        transposes.append(operand)
        operand = operand.args[0]
    return operand, transposes


def _stored_feature_dim(linear, role, transposed):
    """The dim of ``linear``'s weight-side operand ``role`` that holds its
    output features in the tensor stored: ``_operand_feature_dim``, the
    other of the last two dims when the operand is read ``transposed``."""
    dim = _operand_feature_dim(linear, role)
    if not transposed:
        return dim
    return -2 if dim == -1 else -1


def _stored_dtype(node):
    """The dtype ``node``'s value is stored in: its quantized dtype when it
    has one, else its tensor's."""
    return node.meta.get("dtype") or node.value.dtype


def _parts_of(linear):
    """``(parts, block)`` of ``linear``: a stacked one's record, or the one
    part a linear is; ``(None, None)`` when a weight-side operand is a
    constant whose value is a stand-in computed later, which cannot be
    stacked now."""
    if STACKED_LINEARS_META in linear.meta:
        return linear.meta[STACKED_LINEARS_META]
    operands, dtypes, names, transposed = {}, {}, {}, set()
    for role, operand in _weight_side(linear).items():
        if operand is not None and "dtype" in operand.meta:
            dtypes[role] = operand.meta["dtype"]
        stored, transposes = _stored_operand(operand)
        if isinstance(stored, Node) and WINDOW_META in stored.meta:
            # The last view of a window of a stored stack.
            stacked = stored
            while stacked.op != "get_attr":
                stacked = stacked.args[0]
            window = stored.meta[WINDOW_META]
            operands[role] = _StoredWindow(stacked, window)
        elif stored is None or stored.op != "get_attr":
            operands[role] = operand
            continue
        else:
            value = fetch_attr(stored.graph.owning_module, stored.target)
            if isinstance(value, FakeTensor):
                return None, None
            operands[role] = value
            names[role] = stored.name
        if len(transposes) % 2:
            transposed.add(role)
    features = linear.value.shape[_result_feature_dim(linear)]
    part = _StackPart(
        linear, features, operands, dtypes, names, frozenset(transposed)
    )
    return [part], None


def _split_parts(linear, copied):
    """The parts of ``linear`` read apart: when its result is read only by
    slices of its features (``_result_feature_dim``), of one step and equal
    widths, that cut it into two or more runs one after another, one
    ``_StackPart`` per slice, its weight-side constants cut to the slice's
    features; else ``None``, also for a stacked linear and one with a
    weight-side operand computed at run time or read from a stored stack.
    A copy of a slice made for a reader's load (``copied``: copy -> the
    node it copies) stands for the slice's part.  The parts stack as
    sibling linears do (``_stacking``), so a gated activation's halves
    (``a, b = linear(x).chunk(2, -1)``) can interleave."""
    if STACKED_LINEARS_META in linear.meta:
        return None
    whole, _ = _parts_of(linear)
    if whole is None:
        return None
    (whole,) = whole
    if any(
        isinstance(operand, (Node, _StoredWindow))
        for operand in whole.operands.values()
    ):
        return None
    rank = linear.value.ndim
    feature_dim = _result_feature_dim(linear)
    runs = []
    for reader in linear.users:
        if reader in copied:
            continue
        if reader.target is not _SLICE or window_step(reader) != 1:
            return None
        if get_arg_value(reader, 1, "dim") % rank != feature_dim % rank:
            return None
        start = get_arg_value(reader, 2, "start") or 0
        width = reader.value.shape[feature_dim]
        runs.append((start, width, reader))
    runs.sort(key=lambda run: run[0])
    widths = {width for _, width, _ in runs}
    starts = [start for start, _, _ in runs]
    if len(runs) < 2 or len(widths) != 1:
        return None
    (width,) = widths
    if starts != list(range(0, whole.features, width)):
        return None
    parts = []
    for start, _, reader in runs:
        operands = {}
        for role, value in whole.operands.items():
            if value is None:
                operands[role] = None
                continue
            transposed = role in whole.transposed
            dim = _stored_feature_dim(linear, role, transposed)
            operands[role] = value.narrow(dim, start, width)
        parts.append(
            _StackPart(
                reader, width, operands, whole.dtypes, {}, whole.transposed
            )
        )
    return parts


def _same_operand(first, second):
    """Whether two arguments of sibling linears are the same: one node, or
    constants of equal value, or equal literals."""
    if not isinstance(first, Node) or not isinstance(second, Node):
        return first == second
    if first is second:
        return True
    if first.op != "get_attr" or second.op != "get_attr":
        return False
    return torch.equal(first.value, second.value)


def _value_key(node):
    """What makes ``node`` hold the value another node holds: a data move or
    view its op and arguments, each operand named by its own key
    (``_address_key``), so copies of one move its readers took apart
    (``_copied_for``) share a key; any other node itself."""
    key = _address_key(node, _value_key)
    return node if key is None else key


def _siblings(first, second, nodes):
    """Whether linears ``first`` and ``second`` may become one stacked
    linear: they read one activation value (``_value_key``) the same way,
    their weights share a dtype, a scale dtype and a codebook, their results
    a dtype, each weight-side operand is read through as many transposes on
    both (``_stored_operand``), and no weight-side operand is computed
    inside the group ``nodes`` (its stack would be computed there too); a
    constant's transposes, which the load folds in, compute nothing.  A
    linear consuming an outlier CSR, which has one consumer, stacks with
    none."""
    if first.target is not second.target:
        return False
    if _value_key(first.args[0]) != _value_key(second.args[0]):
        return False
    if any(
        linear.kwargs.get(key) is not None
        for linear in (first, second)
        for key in _CSR_KWARGS
    ):
        return False
    keys = (set(first.kwargs) | set(second.kwargs)) - set(_WEIGHT_SIDE)
    if not all(
        _same_operand(first.kwargs.get(key), second.kwargs.get(key))
        for key in keys - set(_SHARED_TABLES)
    ):
        return False
    for key in _SHARED_TABLES:
        tables = (first.kwargs.get(key), second.kwargs.get(key))
        if (tables[0] is None) != (tables[1] is None):
            return False
        if tables[0] is not None and not torch.equal(
            tables[0].value, tables[1].value
        ):
            return False
    if _stored_dtype(first) != _stored_dtype(second):
        return False
    sides = (_weight_side(first), _weight_side(second))
    for role in _WEIGHT_SIDE:
        operands = [side[role] for side in sides]
        present = [operand for operand in operands if operand is not None]
        stored = [_stored_operand(operand) for operand in present]
        if any(
            root.op != "get_attr" and operand in nodes
            for operand, (root, _) in zip(present, stored)
        ):
            return False
        if len(present) == 2 and (
            _stored_dtype(present[0]) != _stored_dtype(present[1])
            or len(stored[0][1]) % 2 != len(stored[1][1]) % 2
        ):
            return False
    return True


def _elementwise_reach(node):
    """The elementwise ops of ``node``'s shape that read it through such
    ops alone."""
    shape = tuple(node.value.shape)
    found, stack = set(), list(node.users)
    while stack:
        user = stack.pop()
        if user in found or user.op != "call_function":
            continue
        value = getattr(user, "value", None)
        if (
            not is_elementwise_node(user)
            or not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
        ):
            continue
        found.add(user)
        stack.extend(user.users)
    return found


def _scale_blocks(results, feature_dim):
    """The block sizes of the block quantizes whose blocks run along the
    feature dim ``feature_dim`` (``_result_feature_dim``) of what
    ``results``, the nodes standing for a stack's parts, are combined into:
    an interleave block holds whole such blocks, so a tile never cuts
    one."""
    blocks = []
    reached = set().union(*map(_elementwise_reach, results))
    for value in reached | set(results):
        for user in value.users:
            if op_name(user) not in BLOCK_QUANTIZE_OP_NAMES:
                continue
            rank = len(user.args[0].value.shape)
            axes = get_arg_value(user, 2, "axes", None) or ()
            if [axis % rank for axis in axes] == [feature_dim % rank]:
                blocks.append(get_arg_value(user, 3, "block_size"))
    return blocks


class _TensorOps:
    """``view`` and ``cat`` on tensors, for stacking constants."""

    @staticmethod
    def view(value, shape):
        return value.reshape(shape)

    @staticmethod
    def cat(values, dim):
        return torch.cat(values, dim)


class _NodeOps:
    """``view`` and ``cat`` as nodes of ``graph``, each with its value and
    ``meta`` (the stored dtype of what they stack), for stacking operands
    computed at run time."""

    def __init__(self, graph, meta):
        self.graph = graph
        self.meta = meta
        # The nodes written, in order.
        self.made = []

    def view(self, node, shape):
        # A reshape, as ``_TensorOps.view``: an operand computed at run time
        # may be permuted, and so may the cat of such operands.
        node = _call(self.graph, _RESHAPE, (node, list(shape)), meta=self.meta)
        self.made.append(node)
        return node

    def cat(self, nodes, dim):
        node = _call(self.graph, _CAT, (list(nodes), dim), meta=self.meta)
        self.made.append(node)
        return node


def _replace_in_merge_tree(kernel, node, replacement):
    """Have every kernel ``kernel`` was merged from, down to its original
    kernels, hold ``replacement`` in place of ``node``, a node of ``kernel``
    erased (``_join_alike``), or no longer hold it when ``replacement`` is
    ``None``.  Judging a later merge prices those kernels apart
    (``judge``), and an erased node has no place in the program order."""
    below = [kernel.left, kernel.right]
    while below:
        part = below.pop()
        if part is None:
            continue
        below += [part.left, part.right]
        if node in part.nodes:
            kept = (replacement if n is node else n for n in part.nodes)
            part.nodes[:] = [n for n in dict.fromkeys(kept) if n is not None]


def _call(graph, target, args, kwargs=None, meta=None, name=None):
    """A new node of ``graph`` calling ``target``, named ``name`` when given,
    its value computed from its operands' values; ``meta`` is copied onto
    it."""
    kwargs = kwargs or {}
    node = graph.create_node(
        "call_function", target, tuple(args), kwargs, name=name
    )
    if meta:
        node.meta.update(meta)
    values = torch.fx.map_arg((args, kwargs), lambda n: n.value)
    set_node_value(node, target(*values[0], **values[1]))
    return node


def _stacked(pieces, dim, block, ops):
    """``pieces`` stacked along ``dim``: one after another, or interleaved
    in blocks of ``block`` along it (each split into ``[blocks, block]``
    and joined along the block dim).

    Args:
        pieces: Tensors or nodes, one per part.
        dim: The dim holding the features.
        block: The interleave block; ``None`` for one after another.
        ops: ``_TensorOps`` or a ``_NodeOps``.
    """
    shape = list(pieces[0].shape)
    dim %= len(shape)
    if block is None:
        return ops.cat(pieces, dim)
    split = [
        ops.view(
            piece,
            shape[:dim] + [piece.shape[dim] // block, block] + shape[dim + 1 :],
        )
        for piece in pieces
    ]
    joined = ops.cat(split, dim + 1)
    whole = shape[:dim] + [sum(p.shape[dim] for p in pieces)] + shape[dim + 1 :]
    return ops.view(joined, whole)


def _stored_span(stack, role):
    """The run of a stored stack that ``stack`` reads as its weight-side
    operand ``role`` when every part reads a window of that stack
    (``_StoredWindow``): ``(stacked, dim, start, end)``, its ``get_attr``
    and the features ``start`` to ``end`` along ``dim`` the parts' windows
    cover in the stack's order, the whole stack for interleaved parts.
    ``None`` when the windows form no such run: a part reads none, or they
    lie in another stack, dim, block or order than ``stack`` stacks."""
    windows = [part.operands[role] for part in stack.parts]
    if not all(isinstance(window, _StoredWindow) for window in windows):
        return None
    stacked = windows[0].stacked
    rank = stacked.value.ndim
    transposed = role in stack.parts[0].transposed
    dim = _stored_feature_dim(stack.linears[0], role, transposed) % rank
    if any(
        window.stacked.target != stacked.target
        or window.window.dim % rank != dim
        or window.window.block != stack.block
        for window in windows
    ):
        return None
    if stack.block is not None:
        indices = [window.window.index for window in windows]
        whole = list(range(windows[0].window.count))
        if indices != whole:
            return None
        return stacked, dim, 0, stacked.value.shape[dim]
    start = end = windows[0].window.start
    for window in windows:
        if window.window.start != end:
            return None
        end += window.window.size
    return stacked, dim, start, end


def _emit_stack(graph, stack, read, constant, emitted_parts):
    """Write the stacked linear into ``graph``, and each part's view of its
    result.

    Args:
        graph: The graph written into, at its insertion point.
        stack: The ``_Stack``.
        read: Model node -> the node of ``graph`` standing for it.
        constant: ``(name, tensor) -> node`` of ``graph`` holding a
            constant.
        emitted_parts: The indices of the parts whose views are written.

    Returns:
        ``(stacked linear, {part index: its view's last node}, chain)``:
        ``chain`` lists the nodes the stacked kernel holds, in order: those
        stacking each operand it loads itself (``_Stack.loaded``), then the
        linear and the views; the other nodes written ahead of the linear
        stack the other weight-side operands.
    """
    template = stack.linears[0]
    base = template.name.removesuffix("_stacked") + "_stacked"
    operands, loads = {}, []
    for role in _WEIGHT_SIDE:
        pieces = [part.operands[role] for part in stack.parts]
        if all(piece is None for piece in pieces):
            continue
        # Every part reads a constant of the role alike (``_siblings``).
        transposed = role in stack.parts[0].transposed
        span = _stored_span(stack, role)
        if span is not None:
            # The parts' run of the stored stack, read as the parts are.
            stacked, dim, start, end = span
            stored = [p.dtypes[role] for p in stack.parts if role in p.dtypes]
            meta = {"dtype": stored[0]} if stored else {}
            operand = read(stacked)
            if (start, end) != (0, stacked.value.shape[dim]):
                window = (operand, dim, start, end)
                operand = _call(graph, _SLICE, window, meta=meta)
            if transposed:
                swap = (operand, last_two_swapped(stacked.value.ndim))
                operand = _call(graph, _PERMUTE, swap, meta=meta)
            operands[role] = operand
            continue
        known = next(p for p in pieces if p is not None)
        dtype = known.value.dtype if isinstance(known, Node) else known.dtype
        pieces = [
            (
                torch.zeros(part.features, dtype=dtype)
                if piece is None
                else piece
            )
            for part, piece in zip(stack.parts, pieces)
        ]
        name = f"{base}_{role}"
        stored = [p.dtypes[role] for p in stack.parts if role in p.dtypes]
        meta = {"dtype": stored[0]} if stored else {}
        if not any(isinstance(piece, Node) for piece in pieces):
            # Stored as the parts are: read through a transpose when they
            # are.
            dim = _stored_feature_dim(template, role, transposed)
            value = _stacked(pieces, dim, stack.block, _TensorOps)
            operands[role] = constant(name, value)
            operands[role].meta.update(meta)
            if transposed:
                swap = (operands[role], last_two_swapped(value.ndim))
                operands[role] = _call(graph, _PERMUTE, swap, meta=meta)
            continue
        # A value computed at run time is read as the linear reads it, so a
        # stored constant joins it transposed.
        pieces = [
            (
                read(piece)
                if isinstance(piece, Node)
                else constant(
                    f"{name}_part",
                    piece.mT if role in part.transposed else piece,
                )
            )
            for part, piece in zip(stack.parts, pieces)
        ]
        ops = _NodeOps(graph, meta)
        dim = _operand_feature_dim(template, role)
        operands[role] = _stacked(pieces, dim, stack.block, ops)
        if role in stack.loaded:
            loads += ops.made

    args = [read(template.args[0]), operands["weight"]]
    if "bias" in operands:
        args.append(operands["bias"])
    kwargs = {
        key: read(value) if isinstance(value, Node) else value
        for key, value in template.kwargs.items()
        if key not in _WEIGHT_SIDE
    }
    if "weight_scale" in operands:
        kwargs["weight_scale"] = operands["weight_scale"]
    meta = {"dtype": template.meta["dtype"]} if "dtype" in template.meta else {}
    before = set(graph.nodes)
    linear = _call(graph, template.target, args, kwargs, meta, base)
    # The outlier rate is the input's CSR's, which the stacked linear
    # reads as the template does.
    for key in (
        "nn_module_stack",
        "source_fn_stack",
        "stack_trace",
        "outlier_rate",
    ):
        if key in template.meta:
            linear.meta[key] = template.meta[key]

    views = {}
    feature_dim = _result_feature_dim(template)
    shape = list(linear.value.shape)
    dim = feature_dim % len(shape)
    if stack.block is None:
        offset = 0
        for index, part in enumerate(stack.parts):
            if index in emitted_parts:
                end = offset + part.features
                views[index] = _call(
                    graph, _SLICE, (linear, dim, offset, end), meta=meta
                )
            offset += part.features
    elif emitted_parts:
        # The feature dim splits into ``[blocks, count * block]``; each
        # part is one block of every row of blocks, so the block dim keeps
        # the feature dim's index counted from the end.
        block, count = stack.block, len(stack.parts)
        features = stack.parts[0].features
        before_dim, after_dim = shape[:dim], shape[dim + 1 :]
        split = before_dim + [features // block, count * block] + after_dim
        pairs = _call(graph, _VIEW, (linear, split), meta=meta)
        for index in sorted(emitted_parts):
            span = (index * block, (index + 1) * block)
            part = _call(graph, _SLICE, (pairs, feature_dim, *span), meta=meta)
            views[index] = _call(
                graph,
                _RESHAPE,
                (part, before_dim + [features] + after_dim),
                meta=meta,
            )
    chain = [node for node in graph.nodes if node not in before]
    return linear, views, loads + chain


class _Grouping:
    """The kernels of one graph while they merge.

    Attributes:
        model: The graph module being grouped.
        tiler: The ``Tiler``; its model supplies the backend's rules.
        benchmark: Search and price every merge as it is tried; else a
            merge stands when its structural checks pass and the merged
            kernel has a tiling.
        record: The ``FusionRecord`` being filled.
        order: Each node of the graph -> its position.
        kernel_of: Each grouped node -> the kernel holding it.  An op no
            unit computes is in no kernel: the CPU runs it
            (``FusionRecord.on_cpu``).
        refused: The pairs a check refused, never tried again: two kernels,
            or ``_copy_key`` for a producer not copied into the readers it
            then had.
        consumers_of: Each kernel producing an outlier CSR -> the kernels
            consuming it, the one it is cut to first.
        untaken: ``(first, value, readers, members)`` of each part of a
            chain of data moves a kernel tried (``_take_moves``): its first
            node, the value its reader nodes read, those readers and the
            kernel's ops, which a kernel of the same ops does not try
            again.
        copied: Each copy of a data move made for a kernel that reads it
            (``_copied_for``) -> the move it copies.
        load_moves_taken: The first move of each chain ``_take_moves`` gave a
            kernel.
        pending_copies: Each kernel's ``(original, copy)`` of each move
            ``_copied_for`` copied for a take not yet settled
            (``_settle_views``), which a take given back joins again.
        cats_offered: Whether ``take_host_cats`` has offered each cat no
            kernel holds to the kernels reading it.
    """

    def __init__(self, model, tiler, benchmark, record, stored):
        self.model = model
        self.tiler = tiler
        self.benchmark = benchmark
        self.record = record
        self.stored = stored
        self.order = {n: i for i, n in enumerate(model.graph.nodes)}
        self.kernel_of = {}
        self.refused = set()
        self.consumers_of = {}
        self.untaken = set()
        self.copied = {}
        self.load_moves_taken = set()
        self.pending_copies = {}
        self.cats_offered = False
        # Each group search's ``(result, refused)``, by what its trial is
        # built from (``_trial_inputs``).
        self.searches = {}
        # Each copy into readers judged while merges are priced
        # (``_judged_copy``), by the nodes of the producer and of each
        # reader and the paths it reads through.
        self.judged_copies = {}
        # What taking a part of a chain of moves adds to a kernel's cost,
        # by the kernel's and the part's nodes and what they read
        # (``_taken_part_cost``).
        self.part_takes = {}
        # Each kept copy of a pointwise producer whose readers read the
        # producer's value through views that keep its element order, by
        # its result -> that value (``_keep_copies``, ``_rejoin_copies``).
        self.copy_origins = {}
        # The nodes of each copy of a pointwise producer kept in a reader
        # (``_keep_copies``): copies of one producer stay apart in a kernel
        # holding two (``_computed_key``), as each was made for the view
        # its reader reads; ``_rejoin_copies`` joins them by the merge rule.
        self.reader_copies = set()
        # The contiguous views a kernel stores a window or a shared move
        # through (``_store_loaded_windows``, ``_adopt_shared_move``): a
        # kernel holding the window reads it in their place (``_trial``,
        # ``_join_alike``).
        self.stored_windows = set()
        # The tiling each kernel a decisions file gave is pinned to: it
        # takes no merge and no search.
        self.pinned = {}
        backend = tiler.config.backend()
        unit_of = backend.unit_of
        for node in model.graph.nodes:
            kernel = is_kernel_node(node) or backend.is_kernel_move(node)
            if not kernel or "tile_result" in node.meta:
                continue
            reason = unit_of(node).cpu_reason
            if reason is not None:
                record.on_cpu.append((node.name, reason))
                if is_gemm_op(node):
                    logger.warning("runs on the CPU: %s", reason)
                continue
            # A flash attention is a kernel that joins no group.  On a
            # target whose loads move data it takes the moves on its
            # operands, as any kernel's loads do; elsewhere it is tiled
            # after the grouping (``_tile_flash_attentions``).
            if (
                node.target in FLASH_ATTENTION_OPS
                and not tiler.model.moving_loads
            ):
                continue
            moves = () if is_kernel_node(node) else (node,)
            self.kernel_of[node] = _Kernel([node], trial=node, moves=moves)

    @property
    def kernels(self):
        """The kernels, in the program order of their last node."""
        unique = dict.fromkeys(self.kernel_of.values())
        return sorted(unique, key=lambda k: self.order[k.nodes[-1]])

    # ------------------------------------------------------------------
    # The views a kernel takes
    # ------------------------------------------------------------------

    def take_views(self):
        """Have every kernel take the data moves, views and repeats it reads
        its values through (``_take_views``), once the backend's fusion
        groups are built (``merge_fusion_groups``), so a group's take is
        never a copy another reader took first."""
        self._take_views(self.kernels)

    def _take_views(self, kernels):
        """Give each of ``kernels`` the data moves, views and repeats it
        reads its values through, whether or not it merges with anything
        (fusion README, Layout ops): the longest part of each chain of them
        on a value it loads (``_loaded_moves``) that it can take, which
        that value's load then does (``_take_moves``): a read inside a tile
        the kernel loads anyway is a window of that tile.  Each take is
        settled apart right after it (``_settle_views``): one that the
        target has no pass list or no fitting tiling for is given back, and
        the next shorter part is tried, the nodes no part takes staying host
        operations on DRAM.
        """
        taking = list(kernels)
        while taking:
            taking = [k for k in taking if self._take_next_moves(k)]
            self._settle_views(taking)

    def _take_next_moves(self, kernel):
        """Have ``kernel`` take the longest part of a chain on a value it
        loads (``_loaded_moves``) that it has not tried yet
        (``_take_moves``).  Returns whether it took one."""
        return any(
            self._take_moves(kernel, chain)
            for chain in self._loaded_moves(kernel)
        )

    def _loaded_moves(self, kernel):
        """The chains no kernel holds on the values ``kernel`` loads, of data
        moves (``is_data_move``), views (``is_view``) and repeats (a
        broadcast): each runs from the source to the node a member of the
        kernel reads.  A chain with no move and no repeat is none.

        Returns:
            Each chain as a list, its first node first.
        """
        members = set(kernel.nodes)
        loaded = dict.fromkeys(
            value
            for node in kernel.nodes
            for value in node.all_input_nodes
            if value not in members
        )
        chains = []
        for value in loaded:
            chain, node = [], value
            while (
                isinstance(node, Node)
                and node not in self.kernel_of
                and node.op == "call_function"
                and _is_load_chain_node(node)
            ):
                chain.append(node)
                node = node.args[0]
            if not isinstance(node, Node):
                # A chain must start at a node of the graph; one reading
                # something else is not taken.
                logger.warning(
                    "%s: the chain of moves %s it loads starts at %r, no "
                    "node of the graph; its take is skipped",
                    " + ".join(kernel.names),
                    [n.name for n in chain[::-1]],
                    node,
                )
                continue
            if _take_starts(chain[::-1]):
                chains.append(chain[::-1])
        return chains

    def _readers_in(self, kernel, value):
        """The nodes of ``kernel`` that read ``value``."""
        return frozenset(
            user for user in value.users if self.kernel_of.get(user) is kernel
        )

    def _take_moves(self, kernel, chain):
        """Have ``kernel`` take the longest part of ``chain``, data moves on
        a value it loads (``_loaded_moves``), that it can: each part runs
        from a move or a repeat (``_take_starts``) to the node the kernel
        reads, longest first, and the nodes ahead of the part taken stay
        host ops.  A part is given back when the kernel has no pass list
        with it (``_take``) or, at the settle, no fitting tiling
        (``_settle_views``); the next round then tries the next shorter
        part.  A move another node also reads is copied for the kernel
        first (``_copied_for``), and the copy dropped again when the kernel
        does not take it, so each other reader keeps the move it read.  Each
        part is tried once for the same readers in a kernel of the same ops
        (``untaken``): a kernel a merge formed tries again the parts its
        sides gave back.  A move whose load alone would keep a write out of
        place is given back at the commit
        (``_return_moves_read_past_writes``).  Returns whether the kernel
        took a part."""
        readers = self._readers_in(kernel, chain[-1])
        members = frozenset(kernel.members)
        starts = _take_starts(chain)
        for start in starts:
            part = chain[start:]
            key = (part[0], part[-1], readers, members)
            if key in self.untaken:
                continue
            self.untaken.add(key)
            own, copies = self._copied_for(kernel, part)
            if self._take(kernel, own):
                self.load_moves_taken.add(own[0])
                self.pending_copies.setdefault(kernel, []).extend(copies)
                if start:
                    # The longer parts, refused, are not tried again as the
                    # moves ahead of this one.
                    ahead = self._readers_in(kernel, chain[start - 1])
                    self.untaken.update(
                        (chain[s], chain[start - 1], ahead, members)
                        for s in starts
                        if s < start
                    )
                return True
            for original, copy in reversed(copies):
                self._join_copy(copy, original)
        return False

    def _copied_for(self, kernel, chain):
        """``chain``, data moves ``kernel`` reads, with each move that
        another node also reads copied for the kernel: every move from the
        first up to the last read outside the kernel and the chain, the
        copies standing right behind their originals.  The kernel's nodes,
        or the first move not copied, read the copies.

        Returns:
            ``(chain, copies)``: the kernel's chain, and ``(original,
            copy)`` per move copied.
        """
        members = set(kernel.nodes)
        shared = [
            index
            for index, node in enumerate(chain)
            if any(u not in members and u not in chain for u in node.users)
        ]
        if not shared:
            return list(chain), []
        last = max(shared)
        graph = self.model.graph
        remap, copies = {}, []
        for node in chain[: last + 1]:
            following = node.next
            with graph.inserting_after(node):
                copy = graph.node_copy(node, lambda arg: remap.get(arg, arg))
            copy.meta = dict(node.meta)
            set_node_value(copy, node.value)
            self.order[copy] = (self.order[node] + self.order[following]) / 2
            self.copied[copy] = node
            remap[node] = copy
            copies.append((node, copy))
        readers = chain[last + 1 : last + 2] or [
            user for user in chain[last].users if user in members
        ]
        for reader in readers:
            reader.replace_input_with(chain[last], remap[chain[last]])
        return [copy for _, copy in copies] + chain[last + 1 :], copies

    def _join_copy(self, copy, original):
        """Have the readers of ``copy``, a copy ``_copied_for`` made, read
        ``original`` again, and drop the copy.  A copy made of ``copy``
        becomes a copy of ``original``, which the commit then joins or keeps
        (``_join_untaken_copies``)."""
        if getattr(original, "_erased", False):
            # The original left the graph with a committed group: the copy,
            # reading the value the original read, stays for its readers.
            logger.warning(
                "copy %s of %s is kept: %s is no longer in the graph",
                copy.name,
                original.name,
                original.name,
            )
            self.copied.pop(copy, None)
            return
        copy.replace_all_uses_with(original)
        for later, source in self.copied.items():
            if source is copy:
                self.copied[later] = original
        self._erase(copy)

    def _join_alike(self, kernel):
        """Make the data moves and views of ``kernel`` that read one value
        alike -- copies of one move its readers took apart, met again in one
        kernel -- one node, so the kernel loads the value once: the later
        reads the earlier.  A copy no kernel holds (``_copied_for``,
        ``_own_views``) reads the value its original reads, so moves reading
        two such copies are alike too; a copy no one reads then goes.  Only
        a kernel with no views pending a fit check (``without_views``) is
        joined, as a view given back would then read a node the kernel
        keeps."""

        members = set(kernel.nodes)
        for node in list(kernel.nodes):
            if node in self.stored_windows and node.args[0] in members:
                # A stored window's readers inside read the window; the
                # view stays for those outside, if any.
                node.replace_all_uses_with(
                    node.args[0], lambda user: user in members
                )
                if node.users:
                    continue
                self.stored_windows.discard(node)
                self._erase(node)
                _replace_in_merge_tree(kernel, node, None)
        seen = {}
        for node in list(kernel.nodes):
            key = _computed_key(node, self._host_original, self.reader_copies)
            if key is None:
                continue
            first = seen.setdefault(key, node)
            if first is node:
                continue
            node.replace_all_uses_with(first)
            unread = list(node.all_input_nodes)
            self._erase(node)
            _replace_in_merge_tree(kernel, node, first)
            while unread:
                copy = unread.pop()
                if (
                    copy in self.copied
                    and copy not in self.kernel_of
                    and not copy.users
                ):
                    unread += copy.all_input_nodes
                    self._erase(copy)
                    _replace_in_merge_tree(kernel, copy, None)

    def _host_view_key(self, node):
        """What makes ``node``, a view, data move or broadcast no kernel
        holds, read the elements another such node reads: its op and
        arguments, each operand named by its own key, down to the value
        they all read; ``None`` for any other node."""
        if (
            node.op != "call_function"
            or node in self.kernel_of
            or not (
                is_data_move(node)
                or is_view(node)
                or node.target in _BROADCASTS
            )
        ):
            return None

        def name(operand):
            key = self._host_view_key(operand)
            return operand if key is None else key

        arguments = torch.fx.map_arg(node.args, name)
        return node.target, repr(arguments), repr(node.kwargs)

    def _join_host_views(self, kernel):
        """Have ``kernel`` read the host views, moves and broadcasts of one
        value alike (``_host_view_key``) through one node, as its trial
        does: siblings reading one constant each through its own broadcast
        read it once.  One left without a reader is erased: it would keep
        alive what it reads, such as a kernel's result."""
        seen = {}
        for node in list(kernel.nodes):
            for operand in node.all_input_nodes:
                key = self._host_view_key(operand)
                if key is None:
                    continue
                first = seen.setdefault(key, operand)
                if first is operand:
                    continue
                node.replace_input_with(operand, first)
                unread = [operand]
                while unread:
                    view = unread.pop()
                    if view.users or self._host_view_key(view) is None:
                        continue
                    unread += view.all_input_nodes
                    self._erase(view)
                    _replace_in_merge_tree(kernel, view, None)

    def _host_original(self, node):
        """The node ``node`` stands for when it is a copy of a move or view
        (``copied``) that, like its original, no kernel holds: that
        original, followed through copies of copies, which the commit joins
        it to (``_join_untaken_copies``); else ``node``."""
        while (
            node in self.copied
            and node not in self.kernel_of
            and self.copied[node] not in self.kernel_of
        ):
            node = self.copied[node]
        return node

    def _erase(self, node):
        """Erase ``node``, which nothing reads, from the model and from
        every record of the grouping: the kernel holding it, the program
        order, the copies ``_copied_for`` made of it or it is (a copy of it
        stands alone then), and the chains ``_take_moves`` took from it."""
        kernel = self.kernel_of.pop(node, None)
        if kernel is not None and node in kernel.nodes:
            kernel.nodes.remove(node)
        self.order.pop(node, None)
        self.copied.pop(node, None)
        self.copied = {
            copy: original
            for copy, original in self.copied.items()
            if original is not node
        }
        self.load_moves_taken.discard(node)
        self.model.graph.erase_node(node)

    def _join_untaken_copies(self):
        """Join each copy of a data move no kernel holds to the move it
        copies when no kernel holds that either (``_copied_for``): the readers
        it was made for left it outside, so one host op serves them all, as
        before the copy."""
        for copy in sorted(self.copied, key=self.order.__getitem__):
            original = self.copied[copy]
            if copy in self.kernel_of or original in self.kernel_of:
                continue
            self._join_copy(copy, original)

    def _return_moves_read_past_writes(self, kernels):
        """Give back to the host each chain of data moves one of ``kernels``
        took (``_take_moves``) whose load reads a buffer or graph input after
        a write into it that nothing else reads it after.

        A kernel stands where its last op stands, so its load through the
        moves may read after a write the moves stood ahead of, and
        bufferization then keeps the write out of place, copying the whole
        buffer (``reads_before_write``).  When that load is the buffer's
        only read after the write, the chain as host ops copies what it
        reads where it stands, ahead of the write, and lets the write stay
        in place: bufferization keeps a host slice or select read past a
        write a copy, never a window of the buffer (``_read_past_store``).
        The kernel is planned again without the chain; one that has no pass
        list or no fitting tiling without it keeps it.  Each chain given
        back is recorded as not built ("buffer write").
        """
        for kernel in kernels:
            for first in [
                n for n in kernel.nodes if n in self.load_moves_taken
            ]:
                chain = self._held_chain(kernel, first)
                # The buffer the moves read, through the functional writes
                # of it ahead of them.
                source = viewed_root(first.args[0])
                while source.target in FUNCTIONAL_WRITES:
                    source = viewed_root(source.args[0])
                if source.op not in ("get_attr", "placeholder"):
                    continue
                write = self._first_write_after(source, first, kernel.nodes[-1])
                if write is None or self._read_after_write(
                    source, chain, write
                ):
                    continue
                if self._drop_chain(kernel, chain):
                    self.record.not_built.append(
                        (
                            kernel.names,
                            tuple(node.name for node in chain),
                            "buffer write",
                            f"{write.name} writes {source.name} "
                            f"after {chain[0].name} and before the kernel, "
                            "which alone reads it after the write: the "
                            "move stays a host op so the write stays in "
                            "place",
                        )
                    )

    def _held_chain(self, kernel, first):
        """The moves, views and repeats of ``kernel`` from ``first``, the
        first node of a chain its load took (``load_moves_taken``), to the
        node its ops read."""
        chain = [first]
        while True:
            users = list(chain[-1].users)
            if len(users) != 1 or self.kernel_of.get(users[0]) is not kernel:
                return chain
            user = users[0]
            if not _is_load_chain_node(user):
                return chain
            chain.append(user)

    def _held_takes(self, kernel):
        """The nodes of every chain ``kernel``'s loads took
        (``_held_chain``)."""
        return [
            node
            for first in kernel.nodes
            if first in self.load_moves_taken
            for node in self._held_chain(kernel, first)
        ]

    def _first_write_after(self, source, move, last):
        """The first node after ``move`` and before ``last`` that writes
        ``source``, a buffer or graph input: in place (``written_operands``, a
        region's ``buffers_written_by``), or by a functional write of contents
        the graph copies back into it (``written_buffer``), which bufferization
        folds into a store where the write stands.  ``None`` when none does."""
        start, end = self.order[move], self.order[last]
        for node in self.model.graph.nodes:
            if not start < self.order.get(node, start) < end:
                continue
            if node.target is _COND and source.op == "get_attr":
                # The commit sinks a cache fold behind every reader of the
                # buffers it writes (``_sink_cache_folds``).
                if source.target in _folded_buffers(self.model, node):
                    continue
            written = [viewed_root(n) for n in written_operands(node)]
            if node.target in FUNCTIONAL_WRITES:
                written.append(written_buffer(node))
            # A region (a ``cond`` writing a cache) names the buffers its
            # body may write.
            in_region = source.op == "get_attr" and (
                source.target in buffers_written_by(node)
            )
            if in_region or any(_same_storage(source, w) for w in written):
                return node
        return None

    def _read_after_write(self, source, chain, write):
        """Whether anything but ``chain`` reads ``source``'s contents from
        before ``write`` (``reads_before_write``) after ``write``: a kernel
        standing after it, or a node outside every kernel after it."""
        for reader in reads_before_write(source, write):
            if reader in chain:
                continue
            kernel = self.kernel_of.get(reader)
            position = self.order[kernel.nodes[-1] if kernel else reader]
            if position > self.order[write]:
                return True
        return False

    def _drop_chain(self, kernel, chain):
        """Plan ``kernel`` again without ``chain``, which stays outside it;
        whether it has a pass list and a fitting tiling so, the kernel then
        holding the new plan."""
        nodes = [n for n in kernel.nodes if n not in chain]
        # A kernel of one op is that op, as the commit builds it.
        trial, failure = nodes[0], None
        if len(nodes) > 1:
            trial, failure = self._legal_trial(nodes)
        if failure is not None:
            return False
        dropped = _Kernel(nodes, trial=trial, moves=kernel.moves)
        if self.search(dropped) is None:
            return False
        kernel.nodes, kernel.trial = nodes, trial
        kernel.result, kernel.searched = dropped.result, True
        kernel.refused = dropped.refused
        for node in chain:
            self.kernel_of.pop(node)
        return True

    def _take(self, kernel, taken):
        """Give ``kernel`` the views ``taken`` that no kernel holds yet,
        unless the group with them has no iteration space or no pass list
        (``_legal_trial``), which is recorded.  Returns whether it took
        any."""
        new = [n for n in taken if n not in self.kernel_of]
        nodes = sorted(set(kernel.nodes) | set(new), key=self.order.__getitem__)
        views = tuple(node.name for node in new)
        trial, failure = self._legal_trial(nodes)
        if failure is not None:
            # The views share no iteration space with the kernel, or the
            # backend folds no such view into a load or a store: they stay
            # outside.
            self._record_failure(kernel.names, views, failure)
            return False
        state = (
            kernel.nodes,
            kernel.trial,
            kernel.result,
            kernel.searched,
            kernel.refused,
        )
        kernel.without_views = (state, new)
        kernel.nodes, kernel.trial, kernel.searched = nodes, trial, False
        for node in new:
            self.kernel_of[node] = kernel
        return True

    def _settle_views(self, kernels):
        """Keep the views and data moves ``_take_views`` gave each of
        ``kernels`` when the kernel with them passes the take rule
        (``_take_refusal``) against the kernel before them with them left
        to the host; else return the kernel to its state before them
        (``without_views``), they stay host ops on DRAM, the copies made for
        them join their originals again unless another kernel took those
        (``pending_copies``), and the refusal is recorded.  A kernel that
        keeps them then loads each value it took two alike moves of once
        (``_join_alike``).  Settled at once, every merge is judged with the
        kernels as the commit will build them.  Returns the kernels that
        kept their takes, even if joining alike moves erased some nodes."""
        taking = [kernel for kernel in kernels if kernel.without_views]
        before = {}
        for kernel in taking:
            (nodes, trial, result, searched, refused), _ = kernel.without_views
            before[kernel] = _Kernel(
                nodes,
                trial=trial,
                result=result,
                searched=searched,
                refused=refused,
                moves=kernel.moves,
            )
        prefetch_tilings(
            self._prepared(taking + list(before.values())), self.tiler
        )
        kept = set()
        for kernel in taking:
            copies = self.pending_copies.pop(kernel, [])
            views = kernel.without_views[1]
            refusal = self._take_refusal(kernel, [before[kernel]], views)
            if refusal is None:
                kernel.without_views = None
                self._join_alike(kernel)
                kept.add(kernel)
                continue
            kernel.without_views = None
            for view in views:
                self.kernel_of.pop(view, None)
            restored = before[kernel]
            kernel.nodes, kernel.trial = restored.nodes, restored.trial
            kernel.result, kernel.searched = restored.result, restored.searched
            kernel.refused = restored.refused
            names = tuple(view.name for view in views)
            self.record.rejected.append((kernel.names, names, *refusal))
            for original, copy in reversed(copies):
                # A move another kernel took since keeps its copy, which
                # the commit joins when no kernel takes either.
                if original not in self.kernel_of:
                    self._join_copy(copy, original)
        return kept

    def _no_pass_list(self, trial, nodes, stack):
        """Why the backend has no pass list for the group ``trial``, a
        ``CannotFuse``, or ``None`` when it has one.  A flash attention's
        group has none: its loads do the moves it holds, or it is refused
        (``attention_loads``)."""
        try:
            if get_anchor_node(trial).target in FLASH_ATTENTION_OPS:
                attention_loads(trial)
            elif self.tiler.model.select_instructions(trial) is None:
                # A backend that selects instructions during search returns
                # both answers at once. Keep the fit for the later cost check.
                kernel = _Kernel(nodes, trial=trial, stack=stack)
                self.search(kernel)
                return kernel.no_pass_list
        except CannotFuse as refusal:
            return refusal
        return None

    def _legal_trial(self, nodes, stack=None):
        """A trial of the group ``nodes`` (``_trial``) that has an iteration
        space and a pass list.

        On a target whose load moves data (``moving_loads``) the group is first
        normalized with its moves behind pointwise ops lifted to its inputs;
        when that form is refused, the group as the graph puts it is tried if
        the lift moved anything, then, with merges priced, if a move stayed
        because other ops read an op it passes, the lift through copies of
        such ops (``_LIFT_COPIES``; fusion README, One loop per kernel, step
        1).

        Returns:
            ``(trial, None)``, or ``(None, (check, detail, not_built))`` for the
            check that refused the last form tried: no iteration space (a case
            to build) or no pass list.
        """
        if not self.tiler.model.moving_loads:
            trial, failure, _ = self._legal_form(nodes, stack, None)
            return trial, failure
        trial, failure, normalized = self._legal_form(nodes, stack, _LIFT_MOVES)
        # A group left as it is (a flash attention's) has one form.
        if failure is None or normalized is None:
            return trial, failure
        forms = [None] if normalized.lifted else []
        # Copies trade compute and loads for a store: only a priced merge
        # judges them.
        if normalized.copyable and self.benchmark:
            forms.append(_LIFT_COPIES)
        for lift in forms:
            trial, failure, _ = self._legal_form(nodes, stack, lift)
            if failure is None:
                break
        return trial, failure

    def _legal_form(self, nodes, stack, lift):
        """The trial of the group ``nodes`` normalized under ``lift``
        (``_normalization``), checked as ``_legal_trial`` does.

        Returns:
            ``(trial, None, normalized)``, or ``(None, failure,
            normalized)`` with the ``(check, detail, not_built)`` that
            refused it; ``normalized`` is the ``NormalizationResult``, or
            the ``NormalizationError``, saying what the lift moved, and
            ``None`` for a group left as it is.
        """
        try:
            trial = self._trial(nodes, stack, lift)
        except NormalizationError as refusal:
            return None, ("iteration space", str(refusal), True), refusal
        normalized = trial.meta.get(NORMALIZED_META)
        refusal = self._no_pass_list(trial, nodes, stack)
        if refusal is None:
            return trial, None, normalized
        failure = ("legal passes", refusal.reason, refusal.not_built)
        return None, failure, normalized

    def _record_failure(self, first, second, failure):
        """Record ``failure``, ``(check, detail, not_built)`` as
        ``_legal_trial`` gives it, for merging the kernels named ``first`` and
        ``second``: under NOT BUILT when the hardware allows the merge, else as
        rejected."""
        check, detail, not_built = failure
        entry = (first, second, check, detail)
        if not_built:
            self.record.not_built.append(entry)
        else:
            self.record.rejected.append(entry)

    def _normalization(self, lift):
        """How a group of the target's kernels is normalized: its inputs'
        loads do data moves on a target whose loads move data
        (``moving_loads``), and its moves behind pointwise ops are lifted to its
        inputs when ``lift`` is ``_LIFT_MOVES`` too, through copies of the
        ops other ops read too when it is ``_LIFT_COPIES``; its tail may read
        the anchor's result broadcast on a target that builds it
        (``broadcast_epilogues``); the target's own rewrite of the group runs
        first (``restate_group``)."""
        model = self.tiler.model
        moving = model.moving_loads
        return NormalizationConfig(
            moves_at_inputs=moving,
            lift_moves=moving and lift is not None,
            lift_copies=moving and lift == _LIFT_COPIES,
            broadcast_anchor=model.broadcast_epilogues,
            restate=model.restate_group,
        )

    # ------------------------------------------------------------------
    # Candidates
    # ------------------------------------------------------------------

    def _through_connectors(self, node):
        """``(kernel node, connectors)`` per kernel that reads ``node``
        through connectors only, with the connectors on the way: a data move or
        view a kernel took (``_take_moves``) is one, the kernel's op reading it
        the kernel node."""
        found, stack = [], [(user, []) for user in node.users]
        while stack:
            user, path = stack.pop()
            kernel = self.kernel_of.get(user)
            inner = []
            if kernel is not None and (is_data_move(user) or is_view(user)):
                inner = [
                    u for u in user.users if self.kernel_of.get(u) is kernel
                ]
            if inner:
                stack += [(u, path + [user]) for u in inner]
            elif kernel is not None:
                found.append((user, path))
            elif _is_connector(user):
                stack += [(u, path + [user]) for u in user.users]
        return found

    def _reading_kernels(self, node):
        """``{kernel: connectors}`` of the kernels that read ``node``
        through connectors only, in the program order of their first
        reader: a kernel reading a value through several connectors, as the
        scales and codes of one quantize, reads it once."""
        readers = sorted(
            self._through_connectors(node), key=lambda r: self.order[r[0]]
        )
        found = {}
        for reader, path in readers:
            connectors = found.setdefault(self.kernel_of[reader], [])
            connectors += [c for c in path if c not in connectors]
        return found

    def candidates(self):
        """The merges that may be taken, largest DRAM saving first:
        ``(bytes saved, kernels, connectors)``, ``kernels`` the first kernel
        followed by each kernel merged with it and ``connectors`` the
        connectors through which each of those reads it or shares its
        tensor.

        A producer and a kernel reading it save the reader's load of the
        tensor -- the slices it reads, or the whole tensor
        (``_loaded_bytes``) -- and, when nothing else reads it, the tensor's
        store; two kernels reading one tensor save one of its loads, and are
        no pair when they read disjoint slices of it.  A producer and every
        kernel reading one of its values, when there are several, every one
        a pair with the producer and nothing else reads the value, are one
        candidate too: the only merge that saves the value's store, which
        no pair of them saves.  It saves the store and each reader's
        load."""
        pairs, groups = {}, {}

        def add(table, kernels, saved, connectors):
            if kernels in self.refused or len(set(kernels)) < len(kernels):
                return
            if any(kernel.attention is not None for kernel in kernels):
                return
            if any(kernel in self.pinned for kernel in kernels):
                return
            total, between = table.get(kernels, (0, None))
            between = between or [[] for _ in connectors]
            for known, new in zip(between, connectors):
                known += [c for c in new if c not in known]
            table[kernels] = (total + saved, between)

        for node, kernel in list(self.kernel_of.items()):
            everyone = self._all_readers(node)
            size = stored_bytes(node)
            paths = self._through_connectors(node)
            readers = {
                other: path
                for other, path in self._reading_kernels(node).items()
                if other is not kernel
            }
            loads = 0
            for other, path in readers.items():
                inside = all(
                    self.kernel_of.get(user) in (kernel, other)
                    for user in everyone
                )
                loaded = _loaded_bytes(
                    node,
                    [
                        connectors
                        for reader, connectors in paths
                        if self.kernel_of[reader] is other
                    ],
                )
                loads += loaded
                add(
                    pairs,
                    (kernel, other),
                    loaded + (size if inside else 0),
                    [path],
                )
            group = (kernel, *readers)
            if len(readers) > 1 and all(
                self.kernel_of.get(user) in group for user in everyone
            ):
                add(groups, group, loads + size, list(readers.values()))
        for node in self.model.graph.nodes:
            maker = node
            if node.target is operator.getitem:
                # Kernels reading a multi-output op share each of its
                # results, which they read through the result's pick: the
                # pick stays with the op, so a pair the op is not in takes
                # the picked tensor as an input.
                maker = node.args[0]
            elif any(user.target is operator.getitem for user in node.users):
                continue
            elif _is_connector(node) and node not in self.kernel_of:
                # The readers of a connector no kernel holds are paired
                # through the value it reads.  One a kernel holds is that
                # kernel's result, which its readers share as any other.
                continue
            # The kernel making the value is paired with each reader above.
            producer = self.kernel_of.get(maker)
            readers = [
                (reader, path)
                for reader, path in self._reading_kernels(node).items()
                if reader is not producer
            ]
            size = stored_bytes(node)
            paths = {}
            for reader, path in self._through_connectors(node):
                paths.setdefault(self.kernel_of[reader], []).append(path)
            for i, (first, first_path) in enumerate(readers):
                for second, second_path in readers[i + 1 :]:
                    # Bytes both load: none for disjoint slices.
                    shared = (
                        _loaded_bytes(node, paths[first])
                        + _loaded_bytes(node, paths[second])
                        - _loaded_bytes(node, paths[first] + paths[second])
                    )
                    if shared:
                        add(
                            pairs,
                            (first, second),
                            size,
                            [first_path + second_path],
                        )
        found = dict(pairs)
        for kernels, entry in groups.items():
            if all((kernels[0], reader) in pairs for reader in kernels[1:]):
                found[kernels] = entry
        ranked = sorted(
            found.items(),
            key=lambda item: (
                -item[1][0],
                *(self.order[kernel.nodes[-1]] for kernel in item[0]),
            ),
        )
        return [
            (saved, kernels, tuple(between))
            for kernels, (saved, between) in ranked
        ]

    def _all_readers(self, node):
        """Every non-connector node reading ``node`` through connectors."""
        found, stack = [], list(node.users)
        while stack:
            user = stack.pop()
            if _is_connector(user):
                stack += list(user.users)
            else:
                found.append(user)
        return found

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def _closes_cycle(self, nodes, given_back=()):
        """Why merging ``nodes`` into one call is unsafe, or ``None``: a
        path leaves them and comes back.  A kernel on the path is one node:
        it is reached through any member and left through every member's
        users; a node of ``given_back``, which its kernel gives to the host,
        is a node of its own.  So is a view of a kernel's input (and of the
        merge's), no result of the kernel: the commit gives its other
        readers a copy of it (``_read_input_views_outside``), which reads
        that input.  No node is passed by for standing after ``nodes``: a
        path may enter a kernel through a late member and leave it through
        an early one."""
        inside = set(nodes)
        outside = set(given_back)
        held_by = {}

        def held(kernel):
            if kernel not in held_by:
                held_by[kernel] = set(kernel.nodes) - outside
            return held_by[kernel]

        def kernel_of(node):
            kernel = None if node in outside else self.kernel_of.get(node)
            if kernel is None or _view_of_group_input(node, held(kernel)):
                return None
            return kernel

        def members_of(node):
            kernel = kernel_of(node)
            if kernel is None:
                return [node]
            return [
                n
                for n in kernel.nodes
                if n in held(kernel)
                and not _view_of_group_input(n, held(kernel))
            ]

        def users_of(node):
            # In graph order: the path a reason names is the first found.
            return dict.fromkeys(
                user for member in members_of(node) for user in member.users
            )

        seen, stack = set(), []
        for node in nodes:
            if not _view_of_group_input(node, inside):
                stack += [u for u in node.users if u not in inside]
        while stack:
            node = stack.pop()
            # A kernel is left the same way whichever member reached it.
            unit = kernel_of(node) or node
            if unit in seen or node.op == "output":
                continue
            seen.add(unit)
            for user in users_of(node):
                if user in inside:
                    return f"path through {node.name}"
                stack.append(user)
        return None

    def _membership(self, first, second, nodes, stacked=False):
        """Why ``first`` and ``second`` may not share a group, or ``None``:
        the backend's ``can_fuse``, at most one matrix op (the two
        linears of a stacking pair, ``stacked``, are one; matrix ops on two
        units never stack, and the reason names the units), and a full
        reduction only as a running output nothing in the group reads."""
        allowed, reason = self.tiler.model.can_fuse(first.trial, second.trial)
        if not allowed:
            return reason
        matrix_ops = [n for n in nodes if is_gemm_op(n)]
        if len(matrix_ops) > 1 and not stacked:
            unit_of = self.tiler.config.backend().unit_of
            units = {op.name: unit_of(op).unit for op in matrix_ops}
            on_two = ""
            if len(set(units.values())) > 1:
                named = ", ".join(
                    f"{name} on the {unit} unit" for name, unit in units.items()
                )
                on_two = f" on two units ({named}), which never stack"
            return (
                f"two matrix ops{on_two}; a kernel holds one (decided: "
                "fusion README, Fusion Pattern, An anchor with a prologue "
                "and an epilogue)"
            )
        inside = set(nodes)
        for node in nodes:
            if not is_reduction(node):
                continue
            value = getattr(node, "value", None)
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                continue
            if any(user in inside for user in self._all_readers(node)):
                return (
                    f"{node.name}, a reduction to one value, is read inside "
                    "the group (decided: fusion README, Fusion Pattern, "
                    "Reductions)"
                )
        return None

    # ------------------------------------------------------------------
    # Stacking sibling linears
    # ------------------------------------------------------------------

    def _stacking(self, first, second, nodes):
        """How ``first`` and ``second`` merge by stacking their linears
        into one, or ``None`` when they are no stacking pair: each holds
        one linear, and the two read one activation the same way with
        weights of one dtype, scale dtype and codebook (``_siblings``), on
        a backend that stacks linears (``interleave_block``).

        The parts interleave in blocks of ``g`` when the results of the
        two sides combine elementwise, every part has the same features
        and ``g`` divides them; ``g`` is the backend's block and a whole
        number of scale blocks of a block quantize on the combined result.
        Otherwise they stack one after another.  A stack keeps one layout:
        an interleaved one takes a third part only when that part
        interleaves with it too.

        Args:
            first: One kernel of the pair.
            second: The other.
            nodes: The merged group's nodes.
        """
        backend_block = self.tiler.model.interleave_block()
        if backend_block is None:
            return None
        found = [n for k in (first, second) for n in k.nodes if is_gemm_op(n)]
        if len(found) == 1 and is_linear(found[0]):
            return self._split_stacking(found[0], nodes, backend_block)
        linears = []
        for kernel in (first, second):
            found = [n for n in kernel.nodes if is_gemm_op(n)]
            if len(found) != 1 or not is_linear(found[0]):
                return None
            linears.append(found[0])
        linears.sort(key=self.order.__getitem__)
        if not _siblings(*linears, set(nodes)):
            return None
        (parts, block), (other, other_block) = map(_parts_of, linears)
        if parts is None or other is None:
            return None
        ends = [list(self._part_ends(side)) for side in (parts, other)]
        reached = [set().union(*map(_elementwise_reach, e)) for e in ends]
        features = {part.features for part in parts + other}
        uniform = all(
            len(side) == 1 or side_block is not None
            for side, side_block in ((parts, block), (other, other_block))
        )
        if reached[0] & reached[1] and len(features) == 1 and uniform:
            feature_dim = _result_feature_dim(linears[0])
            interleave = math.lcm(
                backend_block, *_scale_blocks(ends[0] + ends[1], feature_dim)
            )
            if features.pop() % interleave == 0:
                return _Stack(tuple(linears), parts + other, interleave)
        if block is not None or other_block is not None:
            return None
        return _Stack(tuple(linears), parts + other, None)

    def _split_stacking(self, linear, nodes, backend_block):
        """The stack that interleaves the parts of ``linear``, the one
        linear of the group ``nodes``, read apart (``_split_parts``), or
        ``None``: their readers combine them elementwise, the group reads
        one of them, and the interleave block (the backend's, a whole
        number of scale blocks of a block quantize on the combined result)
        divides their features.  A tile of the stacked linear then holds
        matching features of every part."""
        parts = _split_parts(linear, self.copied)
        if parts is None:
            return None
        ends = self._part_ends(parts)
        by_part = [
            [end for end, index in ends.items() if index == part]
            for part in range(len(parts))
        ]
        reached = [set().union(*map(_elementwise_reach, e)) for e in by_part]
        if not set.intersection(*reached):
            return None
        feature_dim = _result_feature_dim(linear)
        interleave = math.lcm(
            backend_block, *_scale_blocks(list(ends), feature_dim)
        )
        if parts[0].features % interleave:
            return None
        stack = _Stack((linear,), parts, interleave)
        if not self._parts_read_inside(stack, nodes):
            return None
        return stack

    def _loading(self, stack, nodes):
        """``stack`` with its kernel loading the pieces of each weight-side
        operand computed at run time (``_runtime_roles``) itself, the
        ``cat`` joining them its member, as the cat round has a reader take
        a cat (``take_host_cats``): one role at a time, kept when the group
        ``nodes`` so has a pass list and a unit takes the dtype of each cat
        it holds (``OpUnit.unsupported_dtype``).  A role not kept is joined
        by a host cat, which the merge is charged (``_stack_copies``)."""
        unit_of = self.tiler.config.backend().unit_of
        for role in _runtime_roles(stack):
            loading = replace(stack, loaded=stack.loaded | {role})
            trial, failure = self._legal_trial(nodes, loading)
            if failure is not None:
                continue
            group = trial.graph.owning_module.get_submodule(str(trial.target))
            if not any(
                node.target is _CAT and unit_of(node).unsupported_dtype
                for node in group.graph.nodes
            ):
                stack = loading
        return stack

    def _stored_apart(self, stack):
        """Why ``stack`` would store a weight a second time, or ``None``:
        a weight-side operand of a linear it stacks is, or is a view of, a
        tensor a program of the set compiled before this one holds, so its
        stored form is decided, and a stacked copy would be a second one.
        A role whose parts read windows of a stored stack is stored once
        when they read one run of it in the stack's order
        (``_stored_span``): the stack reads that run."""
        from_stored = set()
        for role in _WEIGHT_SIDE:
            pieces = [part.operands[role] for part in stack.parts]
            windows = [p for p in pieces if isinstance(p, _StoredWindow)]
            if not windows:
                continue
            if _stored_span(stack, role) is None:
                return (
                    f"the {role}s of {' + '.join(map(str, stack.linears))} "
                    f"are not one run of {windows[0].stacked.name}, the "
                    "stack an earlier program of the set stores them in: "
                    "stacked, they would be stored twice"
                )
            from_stored.add(role)
        for linear in stack.linears:
            for role, operand in _weight_side(linear).items():
                if role in from_stored:
                    continue
                root = operand
                while isinstance(root, Node) and (
                    root.target is _SLICE
                    or is_reshape_op(root)
                    or is_nop(root)
                    or swaps_last_two_dims(root)
                ):
                    root = root.args[0]
                if (
                    isinstance(root, Node)
                    and root.op == "get_attr"
                    and root.name in self.stored.held
                ):
                    return (
                        f"{linear.name}'s {operand.name} is {root.name}, "
                        "which an earlier program of the set stores as it "
                        "is: stacked, it would be stored twice"
                    )
        return None

    def _part_ends(self, parts):
        """Each node standing for one of ``parts``, a stack's parts -> the
        part's index: the part's result, and each copy of it made for a
        reader's load (``_copied_for``)."""
        index_of = {part.result: index for index, part in enumerate(parts)}
        ends = dict(index_of)
        for copy in self.copied:
            original = copy
            while original in self.copied:
                original = self.copied[original]
            if original in index_of:
                ends[copy] = index_of[original]
        return ends

    def _replaced_by(self, stack):
        """The nodes ``stack`` replaces: its two linears, the transposes
        they alone read their weight-side constants through, and the views
        and moves they alone read a weight-side operand through that the
        stack reads from a stored stack (``_stored_span``), the data moves
        and views the later linear alone reads its activation through when
        they are not the first's (the stacked linear reads the first's,
        which holds the same value, ``_siblings``), and, of one that is a
        stack already, the views of its result that stand for its parts
        (``_part_ends``).

        Raises:
            RuntimeError: A stacked linear is read other than through
                views that end at its parts.
        """
        replaced = set(stack.linears)
        from_stored = {
            role
            for role in _WEIGHT_SIDE
            if _stored_span(stack, role) is not None
        }
        for linear in stack.linears:
            for role, operand in _weight_side(linear).items():
                if role in from_stored:
                    # The views of the stored stack down to its get_attr.
                    chain = []
                    while operand.op != "get_attr":
                        chain.append(operand)
                        operand = operand.args[0]
                else:
                    root, chain = _stored_operand(operand)
                    if not isinstance(root, Node) or root.op != "get_attr":
                        continue
                for view in chain:
                    if len(view.users) != 1:
                        break
                    replaced.add(view)
        activation = stack.linears[0].args[0]
        for linear in stack.linears[1:]:
            reader, node = linear, linear.args[0]
            while (
                node is not activation
                and (is_data_move(node) or is_view(node))
                and set(node.users) == {reader}
            ):
                replaced.add(node)
                reader, node = node, node.args[0]
        ends = self._part_ends(stack.parts)
        for linear in stack.linears:
            pending = [] if linear in ends else list(linear.users)
            while pending:
                node = pending.pop()
                if node in replaced:
                    continue
                if node not in ends and not _is_connector(node):
                    raise RuntimeError(
                        f"{linear.name} is read by {node.name}, not through "
                        "a view ending at one of its parts"
                    )
                replaced.add(node)
                if node not in ends:
                    pending += list(node.users)
        return replaced

    def _parts_read_inside(self, stack, nodes):
        """The indices of ``stack``'s parts that a node of the group
        ``nodes`` other than those it replaces reads."""
        inside = set(nodes) - self._replaced_by(stack)
        return {
            index
            for end, index in self._part_ends(stack.parts).items()
            if any(user in inside for user in end.users)
        }

    def _stack_copies(self, stack, nodes):
        """The bytes of each DRAM copy merging the group ``nodes`` by
        ``stack`` causes, each written once and read once: the stacked
        weight-side operands computed at run time that the kernel does not
        load itself (``_Stack.loaded``), which a host ``cat`` joins every
        step, and each interleaved part only the parent reads, which it
        copies out of the stacked result."""
        copies = []
        for role in _runtime_roles(stack):
            if role in stack.loaded:
                continue
            pieces = [part.operands[role] for part in stack.parts]
            for part, piece in zip(stack.parts, pieces):
                if isinstance(piece, Node):
                    copies.append(stored_bytes(piece))
                elif piece is not None:
                    stored = part.dtypes.get(role) or piece.dtype
                    copies.append(piece.numel() * dtype_byte_size(stored))
        if stack.block is not None:
            inside = self._parts_read_inside(stack, nodes)
            copies += [
                stored_bytes(part.result)
                for index, part in enumerate(stack.parts)
                if index not in inside
            ]
        return tuple(copies)

    def _stack_in_model(self, merged):
        """Rewrite the model so ``merged`` holds the linear its ``stack``
        makes: the stacked weight-side operands (constants stacked now,
        values computed at run time joined each step by a ``cat`` in the
        parent, a DRAM copy as any cat between kernels is, which the merge
        rule charged), the stacked linear where the first of the two stood
        and each part's view of its result, which the part's readers read
        instead; a copy of a part's view made for a reader's load
        (``_part_ends``) is replaced by a copy of the new view, so that
        reader still loads the part on its own.  The two linears, the views
        they replace and the constants nothing reads any more are erased.
        The merged kernel is then a kernel of its own, never split back
        into its sides.

        Raises:
            RuntimeError: The rewritten group has no iteration space,
                though its trial had one: a broken invariant.
        """
        stack, graph = merged.stack, self.model.graph
        replaced = self._replaced_by(stack)
        ends = self._part_ends(stack.parts)
        point = self._stack_point(stack)

        def constant(name, value):
            node = create_getattr_from_value(self.model, graph, name, value)
            set_node_value(node, value)
            return node

        everything = set(range(len(stack.parts)))
        with graph.inserting_before(point.next):
            linear, views, chain = _emit_stack(
                graph, stack, lambda node: node, constant, everything
            )
        # Each copy of an old part's view gets a copy of the new view, each
        # node written after the one before it (``inserting_after`` puts
        # every node of one block right after its anchor, in reverse).
        copy_of_end, made = {}, list(chain)
        for end, index in ends.items():
            if end is stack.parts[index].result:
                continue
            path, node = [], views[index]
            while node is not linear:
                path.append(node)
                node = node.args[0]
            remap = {}
            for node in reversed(path):
                with graph.inserting_after(made[-1]):
                    copy = graph.node_copy(
                        node, lambda arg: remap.get(arg, arg)
                    )
                set_node_value(copy, node.value)
                self.copied[copy] = node
                remap[node] = copy
                made.append(copy)
            copy_of_end[end] = remap[views[index]]
        self._move_readers_behind(stack, made[-1])
        # A transpose the stack replaces is erased with it.
        old_operands = [
            _stored_operand(operand)[0]
            for old in stack.linears
            for operand in _weight_side(old).values()
            if operand is not None
            and _stored_operand(operand)[0] not in replaced
        ]
        parts = []
        for index, part in enumerate(stack.parts):
            self.record.stands_for[views[index]] = part.result
            part.result.replace_all_uses_with(views[index])
            parts.append(replace(part, result=views[index]))
        for end, copy in copy_of_end.items():
            self.record.stands_for[copy] = stack.parts[ends[end]].result
            end.replace_all_uses_with(copy)
        linear.meta[STACKED_LINEARS_META] = (parts, stack.block)
        self._store_windows(linear, parts, stack.block)
        # A view of a stacked part another kernel holds (a merge connector
        # or a move its load does) is replaced too: that kernel takes the
        # new stack's view in its place.
        # The kernels the merge takes hold none.
        sides = {None, merged, *self._merged_from(merged)}
        holders = {
            self.kernel_of[node]
            for node in replaced
            if self.kernel_of.get(node) not in sides
        }
        self.order = {node: i for i, node in enumerate(graph.nodes)}
        new_ends = [*views.values(), *copy_of_end.values()]
        inside = self._parts_read_inside_rewritten(merged, replaced, new_ends)
        for kernel in holders:
            taken = self._parts_read_inside_rewritten(
                kernel, replaced, new_ends
            )
            self._take_in_place(kernel, replaced, taken - inside)
        for node in sorted(replaced, key=self.order.__getitem__, reverse=True):
            self._erase(node)
        self._erase_dead(old_operands)
        self.order = {node: i for i, node in enumerate(graph.nodes)}
        # The kernel holds the linear and what stacks the operands it loads
        # itself, which ``chain`` lists ahead of it.
        nodes = [n for n in merged.nodes if n not in replaced]
        nodes += chain[: chain.index(linear) + 1]
        nodes += [n for n in made if n in inside]
        merged.nodes = sorted(set(nodes), key=self.order.__getitem__)
        # A stacked linear its parts' readers all read outside is a bare op.
        merged.trial = linear
        if len(merged.nodes) > 1:
            try:
                merged.trial = self._trial(merged.nodes)
            except NormalizationError as error:
                raise RuntimeError(
                    f"{' + '.join(merged.names)}: the stacked group has no "
                    "iteration space, though its trial had one"
                ) from error
        merged.left = merged.right = merged.stack = None
        merged.searched, merged.copies = False, ()

    def _take_in_place(self, kernel, replaced, taken):
        """Have ``kernel``, which holds views of a stacked part (merge
        connectors, or moves its load does), take ``taken``, the views of the
        new stack it reads, in place of ``replaced``, the views the new stack
        replaced, and plan it again.  Every take is settled by then
        (``without_views`` is ``None``).

        Raises:
            NotImplementedError: The group so rewritten has no iteration
                space or no pass list.
        """
        order = self.order.__getitem__

        def swapped(nodes):
            kept = [n for n in nodes if n not in replaced]
            if len(kept) == len(nodes):
                return kept
            return sorted(set(kept) | taken, key=order)

        def planned(nodes):
            if len(nodes) == 1:
                return nodes[0]
            trial, failure = self._legal_trial(nodes)
            if failure is not None:
                raise NotImplementedError(
                    f"{' + '.join(kernel.names)}: a stack replaced views "
                    f"it loads, and with the new stack's views it has no "
                    f"{failure[0]}: {failure[1]}"
                )
            return trial

        kernel.nodes = swapped(kernel.nodes)
        kernel.trial = planned(kernel.nodes)
        kernel.result, kernel.searched, kernel.refused = None, False, None
        for node in taken:
            self.kernel_of[node] = kernel

    def _store_windows(self, linear, parts, block):
        """Record where each part's constant operands sit in the stacked
        operands of ``linear``, the stacked linear, so a later program of
        the set reads those windows of them."""
        for role, operand in _weight_side(linear).items():
            stacked, transposes = _stored_operand(operand)
            if not isinstance(stacked, Node) or stacked.op != "get_attr":
                continue
            tensor = fetch_attr(self.model, stacked.target)
            dim = _stored_feature_dim(linear, role, len(transposes) % 2)
            start = 0
            for index, part in enumerate(parts):
                if role in part.names:
                    self.stored.windows[part.names[role]] = Window(
                        stacked.name,
                        tensor,
                        dim,
                        start,
                        part.features,
                        block,
                        len(parts),
                        index,
                    )
                start += part.features

    def _parts_read_inside_rewritten(self, merged, replaced, ends):
        """The view nodes of a just-stacked linear that the merged group
        reads: each view chain whose end, of ``ends``, a member reads."""
        members = set(merged.nodes) - replaced
        kept = set()
        for end in ends:
            if not any(user in members for user in end.users):
                continue
            node = end
            while node.op == "call_function" and _is_connector(node):
                kept.add(node)
                node = node.args[0]
        return kept

    def _stack_point(self, stack):
        """The node the stacked linear and its operands are written after:
        the one ahead of the first linear, or the last operand computed at
        run time that stands behind it."""
        first = stack.linears[0]
        point = first.prev
        for part in stack.parts:
            for operand in part.operands.values():
                if isinstance(operand, Node) and (
                    self.order[operand] > self.order[point]
                ):
                    point = operand
        return point

    def _move_readers_behind(self, stack, last):
        """Move every node that stands between the first linear of
        ``stack`` and ``last``, the last node written for the stack, and
        reads a value the stack replaces to just behind ``last``, in their
        own order: the stack is written behind an operand computed after
        the first linear."""
        graph = self.model.graph
        position = {node: i for i, node in enumerate(graph.nodes)}
        first = stack.linears[0]
        replaced = self._replaced_by(stack)
        moved = set(replaced)
        anchor = last
        for node in list(graph.nodes):
            if node is last:
                break
            if position[node] <= position[first] or node in replaced:
                continue
            if any(operand in moved for operand in node.all_input_nodes):
                anchor.append(node)
                anchor = node
                moved.add(node)

    def _erase_dead(self, nodes):
        """Erase the nodes of ``nodes`` nothing reads any more, and the
        views, cats and constants they alone read, each constant's buffer
        with it."""
        pending, erased = list(nodes), set()
        while pending:
            node = pending.pop()
            if node in erased or node.graph is not self.model.graph:
                continue
            if node.users:
                continue
            if node.op == "get_attr":
                erased.add(node)
                graph = self.model.graph
                self._erase(node)
                if not any(
                    n.op == "get_attr" and n.target == node.target
                    for n in graph.nodes
                ):
                    owner, _, name = node.target.rpartition(".")
                    delattr(self.model.get_submodule(owner), name)
                continue
            if node.op != "call_function" or not (
                _is_connector(node) or node.target is _CAT
            ):
                continue
            pending += node.all_input_nodes
            erased.add(node)
            self._erase(node)

    def _results(self, nodes):
        """The nodes of ``nodes`` whose values are read outside them, by
        anything but views nothing reads (``_unread_view``: a copy's
        readers leave its path behind until the copy is kept), and except
        a view of a value from outside them
        (``_view_of_group_input``): its readers outside read the view of
        that value in DRAM (``_read_input_views_outside``)."""
        inside = set(nodes)
        return [
            node
            for node in nodes
            if any(
                user not in inside and not _unread_view(user)
                for user in node.users
            )
            and not _view_of_group_input(node, inside)
        ]

    def _read_input_views_outside(self, nodes):
        """Give each view of a group input that ``nodes`` read outside it
        its own copy of the view chain, right behind the input it views,
        reading the input in DRAM: the group then neither computes nor
        stores it."""
        inside = set(nodes)
        graph = self.model.graph
        for node in nodes:
            chain = _view_of_group_input(node, inside)
            outside = [user for user in node.users if user not in inside]
            if not chain or not outside:
                continue
            # Every reader of the view follows the input it views, so the
            # copy stands right behind that input (behind the last
            # placeholder when the input is one).
            source = chain[0].args[0]
            anchor = source
            if source.op == "placeholder":
                anchor = next(
                    n for n in reversed(graph.nodes) if n.op == "placeholder"
                )
            remap = {}
            for view in chain:
                following = anchor.next
                with graph.inserting_after(anchor):
                    copy = graph.node_copy(
                        view, lambda arg: remap.get(arg, arg)
                    )
                # Number the copy where it stands, so the commit's later
                # steps order it among the nodes (``_take``).
                self.order[copy] = (
                    self.order[anchor] + self.order[following]
                ) / 2
                copy.meta = dict(view.meta)
                # A later group reading the copy takes its value as an
                # operand.
                set_node_value(copy, view.value)
                remap[view] = copy
                anchor = copy
            for user in outside:
                user.replace_input_with(node, remap[node])

    def _read_result_views_outside(self, nodes):
        """Give the readers outside ``nodes`` of each result that views
        another result of the group (``_view_of_result``: a stacked part
        the group also returns whole) a copy of the view chain, right ahead
        of the first of them, reading that other result in DRAM: the group
        stores it once, as its trial does (``_trial``)."""
        inside = set(nodes)
        results = self._results(nodes)
        graph = self.model.graph
        position = {n: i for i, n in enumerate(graph.nodes)}
        for node in results:
            chain = _view_of_result(node, [r for r in results if r is not node])
            if not chain:
                continue
            # By place in the graph: an earlier commit may have moved a
            # reader past its number (``_move_early_readers``).
            outside = sorted(
                (user for user in node.users if user not in inside),
                key=position.__getitem__,
            )
            if not outside or outside[0] not in self.order:
                # The copies are numbered off their first reader's place.
                logger.warning(
                    "%s: result %s views result %s, but its readers outside "
                    "have no place in the program order; it is stored again",
                    " + ".join(n.name for n in nodes[:3]),
                    node.name,
                    chain[0].args[0].name,
                )
                continue
            first = outside[0]
            ahead = first.prev
            while ahead.op != "root" and ahead not in self.order:
                ahead = ahead.prev
            start = (
                self.order[ahead]
                if ahead in self.order
                else self.order[first] - 1
            )
            remap = {}
            for view in chain:
                with graph.inserting_before(first):
                    copy = graph.node_copy(
                        view, lambda arg: remap.get(arg, arg)
                    )
                # Number the copy where it stands, so the commit's later
                # steps order it among the nodes (``_take``).
                start = (start + self.order[first]) / 2
                self.order[copy] = start
                copy.meta = dict(view.meta)
                set_node_value(copy, view.value)
                remap[view] = copy
            for user in outside:
                user.replace_input_with(node, remap[node])

    def _trial(self, nodes, stack=None, lift=None):
        """A detached copy of ``nodes`` grouped into one ``call_module``
        normalized to one iteration space (``_normalization``), naming the nodes
        it stands for (``meta["trial_of"]``).  Two data moves or views of one
        value alike, copies of one move its readers took apart
        (``_take_moves``), are one in the copy, so the value is loaded once.
        The model is not touched.

        Args:
            nodes: The group's nodes, in program order.
            stack: The ``_Stack`` the copy stacks the group's two linears
                by, written where the first of them stands; ``None`` to
                copy the nodes as they are.
            lift: How the group's moves behind pointwise ops are lifted to
                its inputs on a target whose loads move data
                (``_normalization``); ``None`` lifts none.

        Raises:
            NormalizationError: The group shares no iteration space; the
                error says why.
        """
        graph = Graph()
        root = torch.nn.Module()
        remap, host_views = {}, {}

        def read(operand):
            """The copy's node for model node ``operand``: a node already
            copied, else a new input, a constant staying one (the backend
            passes a constant one-element value whole).  A copy no kernel
            holds of a move or view is the input its original is
            (``_host_original``), as ``_join_alike`` makes it once the
            group is adopted."""
            if operand in remap:
                return remap[operand]
            original = self._host_original(operand)
            if original in remap:
                remap[operand] = remap[original]
                return remap[operand]
            # Host views of one value alike are one input, as
            # ``_join_host_views`` makes them once the group is adopted.
            key = self._host_view_key(operand)
            if key is not None and key in host_views:
                remap[operand] = host_views[key]
                return remap[operand]
            if is_computed_from_no_input(operand):
                setattr(root, operand.name, operand.value)
                new = graph.get_attr(operand.name)
            else:
                new = graph.placeholder(operand.name)
            new.meta = dict(operand.meta)
            set_node_value(new, operand.value)
            remap[operand] = remap[original] = new
            if key is not None:
                host_views[key] = new
            return new

        def constant(name, value):
            setattr(root, name, value)
            new = graph.get_attr(name)
            set_node_value(new, value)
            return new

        replaced = self._replaced_by(stack) if stack is not None else set()
        # The copy's group: the nodes copied, and the stacked linear and
        # its views in place of those it replaces; what stacks an operand
        # computed at run time stays outside, in the parent.
        members = []
        # Each data move or view copied, by its op and operands.
        addressed = {}
        inside = set(nodes)
        # A stored window's view of a window the group computes is read
        # inside as that window, kept on chip; it stays for the readers
        # outside alone.
        on_chip = {
            node: node.args[0]
            for node in nodes
            if node in self.stored_windows and node.args[0] in inside
        }

        def copied(arg):
            return remap[on_chip.get(arg, arg)]

        for node in nodes:
            if node in on_chip and all(user in inside for user in node.users):
                remap[node] = remap[node.args[0]]
                continue
            if node not in replaced:
                for operand in node.all_input_nodes:
                    read(operand)
                key = _computed_key(node, copied, self.reader_copies)
                if key is not None and key in addressed:
                    remap[node] = addressed[key]
                    continue
                copy = graph.node_copy(node, copied)
                if key is not None:
                    addressed[key] = copy
                set_node_value(copy, node.value)
                remap[node] = copy
                members.append(copy)
            elif node is stack.linears[0]:
                # A part read outside only is the parent's view of the
                # stacked result, which the copy returns.
                inside = self._parts_read_inside(stack, nodes)
                linear, views, chain = _emit_stack(
                    graph, stack, read, constant, inside
                )
                # A stack of the two whose views stand outside is read
                # through the new one's.
                remap.update(dict.fromkeys(stack.linears, linear))
                for end, index in self._part_ends(stack.parts).items():
                    remap[end] = views.get(index, linear)
                members += chain
        outputs = tuple(self._results(nodes))
        results = list(dict.fromkeys(remap[n] for n in outputs))
        # A result that views another one (a part of the stack the copy
        # makes) is not stored again: its readers outside read the view of
        # the other in DRAM, as the commit has them do
        # (``_read_result_views_outside``).
        results = [r for r in results if not _view_of_result(r, results)]
        graph.output(tuple(results))
        scratch = GraphModule(root, graph)
        # A flash attention's group is left as it is: the attention runs its
        # own schedule, and the moves on its operands are its loads'
        # (``attention_loads``).
        normalization = self._normalization(lift)
        if any(node.target in FLASH_ATTENTION_OPS for node in nodes):
            normalization = None
        call = create_and_insert_subgraph(
            members,
            scratch,
            normalization=normalization,
            results=results,
        )
        # A backend that prices a kernel by its neighbours finds them
        # through the model's nodes the copy stands for.
        call.meta["trial_of"] = tuple(nodes)
        # A shared move changes which outputs the other kernels read.
        # _shared_move_trial restores those readers before judge looks up
        # the search, so keep the outputs used to build this trial.
        call.meta["trial_results"] = outputs
        return call

    def merge(self, kernels, connectors):
        """Try to merge ``kernels``, each after the first read through its
        ``connectors`` (``candidates``); the structural checks and the fit
        decide, and in benchmark mode the merge rule too.  Returns the
        merged kernel, or ``None`` with the refusal recorded."""
        merged = self._merged(kernels, connectors)
        if merged is not None:
            self._adopt(merged)
        return merged

    def _adopt(self, merged):
        """Make ``merged`` the kernel of its nodes, with the views around
        it; a merge that stacks linears rewrites the model first
        (``_stack_in_model``).  The data moves the rewrite made (a stacked
        part's view of the stack) are offered to the kernels that read them,
        as the moves present at the start are (``_take_views``)."""
        before = set(self.model.graph.nodes)
        for node in merged.given_back:
            self.kernel_of.pop(node, None)
            self.load_moves_taken.discard(node)
        # A chain given back only up to a node keeps the rest in the load,
        # which now starts there (``_without_takes``).
        self.load_moves_taken.update(
            node
            for node in merged.nodes
            if _is_load_chain_node(node) and node.args[0] in merged.given_back
        )
        if merged.stack is not None:
            self._stack_in_model(merged)
        for node in merged.nodes:
            self.kernel_of[node] = merged
        if merged.shared_move is not None:
            self._adopt_shared_move(merged)
        self._join_alike(merged)
        self._join_host_views(merged)
        made = [n for n in self.model.graph.nodes if n not in before]
        readers = [k for k in self._kernels_reading(made) if k is not merged]
        self._take_views([merged, *readers])

    def _kernels_reading(self, nodes):
        """The kernels that read one of ``nodes``, directly or through data
        moves, views and repeats no kernel holds, in program order."""
        found, stack, seen = {}, list(nodes), set()
        while stack:
            node = stack.pop()
            for user in node.users:
                kernel = self.kernel_of.get(user)
                if kernel is not None:
                    found[kernel] = None
                elif user not in seen and (
                    is_data_move(user)
                    or is_view(user)
                    or user.target in _BROADCASTS
                ):
                    seen.add(user)
                    stack.append(user)
        return sorted(found, key=lambda k: self.order[k.nodes[-1]])

    def _merge_priced_best(self, kernels, candidates, copies):
        """Which merge or copy near ``kernels`` does ``pick`` choose?

        The options are the candidates (``candidates``) that take one of the
        kernels of the region, which starts as ``kernels``, and the copy of
        each producer of ``copies`` (``_copy_candidates``) into its readers
        when the producer or one of those readers is in the region.  Each
        merge that passes its checks, and each copy that passes its own
        (``_judged_copy``), is priced with the other kernels the options
        take left apart and with each host op another option's merged kernel
        holds (a connector no kernel holds yet) that it leaves to the host, a
        DRAM copy (``_host_copy_cost``), so every option prices the same ops.
        The tile search's rule chooses among them, each option compared with
        the fastest over the parts on which the two differ, so a kernel
        neither changes does not widen the tolerance.  The
        choice stands only when every kernel it takes is in the region, so
        every candidate that shares a kernel with it, each merge it can rule
        out through that kernel, was priced against it; otherwise its
        kernels join the region, their candidates join the options and the
        choice is made again.  An option a check already refused is neither
        built nor recorded again; a merge refused now is priced again with
        the moves its kernels' loads took given back (``_without_takes``).
        The options not chosen are recorded with their price.

        Returns:
            The chosen merged kernel, adopted, or the producer of the
            chosen copy, copied into its readers; ``None`` when no option
            passes its checks.
        """
        alive = set(self.kernels)
        connectors_of = {
            taken: connectors
            for _, taken, connectors in candidates
            if set(taken) <= alive
        }
        copy_of = {
            candidate[0]: candidate
            for candidate in copies
            if _copy_key(candidate[0], candidate[2]) not in self.refused
        }
        region, merges, judged = set(kernels), {}, {}
        while True:
            options = [taken for taken in connectors_of if region & set(taken)]
            merges.update(
                self._judged_merges(
                    [taken for taken in options if taken not in merges],
                    connectors_of,
                )
            )
            for producer, (_, value, readers) in copy_of.items():
                if producer not in judged and region & {producer, *readers}:
                    judged[producer] = self._judged_copy(
                        producer, value, readers
                    )
            offered = [
                copy_of[producer]
                for producer, kept in judged.items()
                if kept is not None
            ]
            # In candidate order: the costs below are summed in it.  A
            # refused option's kernels still count among those left apart,
            # so skipping it changes no option's price.
            involved = dict.fromkeys(k for taken in options for k in taken)
            for producer, _, readers in offered:
                involved.update(dict.fromkeys((producer, *readers)))
            # A connector one option's merged kernel holds is a host op in
            # the others.  A getitem is not: it picks a result of the op it
            # reads, in whichever kernel holds that op.
            held_ops = {
                taken: [
                    n
                    for n in merges[taken].nodes
                    if n not in self.kernel_of
                    and n.target is not operator.getitem
                ]
                for taken in options
                if merges[taken] is not None
            }
            host_ops = dict.fromkeys(
                n for ops in held_ops.values() for n in ops
            )
            priced = [
                (
                    taken,
                    self._priced_merge(
                        merges[taken],
                        taken,
                        involved,
                        [n for n in host_ops if n not in held_ops[taken]],
                    ),
                )
                for taken in held_ops
            ]
            priced += [
                (
                    (candidate[0], *candidate[2]),
                    self._priced_copy(
                        candidate, judged[candidate[0]], involved, host_ops
                    ),
                )
                for candidate in offered
            ]
            if not priced:
                return None
            chosen = pick(
                [option for _, option in priced],
                self.tiler.runtime_tolerance,
                parts=lambda option: option.parts,
            )
            taken = next(taken for taken, option in priced if option is chosen)
            if set(taken) <= region:
                break
            region |= set(taken)
        for _, option in priced:
            if option is chosen:
                continue
            self.record.rejected.append(
                (
                    *option.sides,
                    "cost",
                    f"priced {option.cost.latency:.0f} cycles and "
                    f"{option.cost.dram_bytes:.0f} DRAM bytes; "
                    f"{chosen.label} was chosen at "
                    f"{chosen.cost.latency:.0f} and "
                    f"{chosen.cost.dram_bytes:.0f}",
                )
            )
        if isinstance(chosen, _PricedCopy):
            # Built again as it was judged: the model held no copy while
            # the options were priced.
            built, _ = self._built_copies(*chosen.candidate)
            priced_readers = judged[chosen.candidate[0]][0]
            for kernel, priced_reader in zip(built.merged, priced_readers):
                kernel.apart = priced_reader.apart
            self._keep_copies(built)
            return chosen.candidate[0]
        self._adopt(chosen.merged)
        return chosen.merged

    def _judged_copy(self, producer, value, readers):
        """What does copying ``producer`` into ``readers`` (a candidate of
        ``_copy_candidates``) cost, when it passes its checks?  The copies
        are built in the model, each reader with its copies is checked and
        searched, the merge rule compares them with ``producer`` and
        ``readers`` apart (``_priced_copy_refusal``), and the copies are
        dropped again, so the model holds none while merges are priced.  The
        answer is kept while the producer's and the readers' nodes stand.

        Returns:
            ``(merged, settled, host)``: each reader merged with its copies,
            what each costs with the moves it leaves outside it
            (``_settled``) and the ``Cost`` of the host ops the copies
            leave; ``None``, with the refusal recorded, when a check or the
            merge rule refuses the copy.
        """
        key = (
            tuple(producer.nodes),
            tuple(
                (tuple(reader.nodes), tuple(paths))
                for reader, paths in readers.items()
            ),
        )
        if key not in self.judged_copies:
            built, failure = self._built_copies(producer, value, readers)
            if failure is None:
                failure = self._priced_copy_refusal(
                    producer, readers, built.merged, built.host
                )
            kept = None
            if failure is None:
                settled = [self._settled(kernel) for kernel in built.merged]
                kept = (built.merged, settled, built.host)
            self._drop_copies(built)
            if failure is not None:
                self._refuse_copy(producer, readers, *failure)
            self.judged_copies[key] = kept
        return self.judged_copies[key]

    def _priced_copy(self, candidate, kept, involved, host_ops):
        """The copy ``candidate`` (``(producer, value, readers)``), judged
        as ``kept`` (``_judged_copy``), priced with the other kernels of
        ``involved`` left apart and the ``host_ops`` it leaves to the host
        (priced with the kernels as they stand, which the model holds while
        options are priced), each a part of its price, every kernel with the
        moves it leaves outside it (``_settled``), and the copies' host ops
        charged to the first reader; an infinite price when one of the
        kernels left apart fits no tiling."""
        producer, _, readers = candidate
        merged, settled, host = kept
        parts = {}
        for kernel, (cost, left) in zip(merged, settled):
            parts[kernel] = cost
            parts.update(left)
        parts[merged[0]] = _summed_cost([parts[merged[0]], host])
        parts.update(self._left_ops_parts(host_ops, {}))
        for kernel in involved:
            if kernel is producer or kernel in readers:
                continue
            prices = self._settled(kernel)
            if prices is None:
                infinite = Cost(math.inf, math.inf)
                return _PricedCopy(candidate, infinite, {merged[0]: infinite})
            parts[kernel] = prices[0]
            parts.update(prices[1])
        return _PricedCopy(candidate, _summed_cost(parts.values()), parts)

    def _judged_merges(self, options, connectors_of):
        """The merged kernel of each candidate of ``options`` (a tuple of
        kernels, merged through ``connectors_of``) that passes the
        structural checks and the merge rule, ``None`` for one refused.  An
        option a check refused before is not built again; one refused now is
        built and judged again with parts of the moves its kernels' loads
        took given back, the longest kept first, until one stays
        (``_without_takes``); a candidate one of whose versions stays is no
        refused option, so it is built again whenever it is an option."""
        before = {taken for taken in options if taken in self.refused}
        built = {
            taken: (
                None
                if taken in before
                else self._built_candidate(taken, connectors_of[taken])
            )
            for taken in options
        }
        built = self._judged(built)
        pending = {
            taken: self._without_takes(taken, connectors_of[taken])
            for taken, merged in built.items()
            if merged is None and taken not in before
        }
        while pending:
            again = {}
            for taken, candidates in list(pending.items()):
                candidate = next(candidates, None)
                if candidate is None:
                    del pending[taken]
                else:
                    again[taken] = candidate
            for taken, merged in self._judged(again).items():
                if merged is not None:
                    built[taken] = merged
                    self.refused.discard(taken)
                    del pending[taken]
        return built

    def _judged(self, built):
        """``built``, candidate -> merged kernel or ``None``, with each
        merged kernel the merge rule (``judge``) refuses replaced by
        ``None`` and the refusal recorded; the searches the judgments ask
        for run side by side first."""
        merged_kernels = [m for m in built.values() if m is not None]
        prefetch_tilings(
            self._prepared(
                [k for m in merged_kernels for k in self._compared(m)]
            ),
            self.tiler,
        )
        judged = {}
        for taken, merged in built.items():
            verdict = None if merged is None else self.judge(merged)
            if verdict is not None:
                self._refuse(merged.left, merged.right, *verdict)
                self.refused.add(taken)
                merged = None
            judged[taken] = merged
        return judged

    def _priced_merge(self, merged, taken, involved, host_ops):
        """``merged``, which takes the kernels ``taken``, priced with the
        other kernels of ``involved`` left apart and the ``host_ops`` it
        leaves to the host, each a part of its price, every kernel with the
        moves it leaves outside it (``_settled``); an infinite price when
        one of the kernels fits no tiling, since it cannot be left apart."""
        kernels = [merged] + [k for k in involved if k not in taken]
        settled = {kernel: self._settled(kernel) for kernel in kernels}
        if any(prices is None for prices in settled.values()):
            infinite = Cost(math.inf, math.inf)
            return _PricedMerge(merged, infinite, {merged: infinite})
        parts = {}
        for kernel, (cost, host) in settled.items():
            parts[kernel] = cost
            parts.update(host)
        parts[merged] = self._with_given_back(parts[merged], merged)
        parts.update(
            self._left_ops_parts(host_ops, dict.fromkeys(taken, merged))
        )
        return _PricedMerge(merged, _summed_cost(parts.values()), parts)

    def _left_ops_parts(self, host_ops, standing_for):
        """What each of ``host_ops``, connectors an option leaves outside
        its kernels, adds to the option's price, as a part of it: a cat what
        the cat round makes of it (``take_host_cats``), the change in the
        cost of the first kernel it offers the cat to that takes it, each
        kernel ``standing_for`` maps being that one in the option, with the
        moves on its pieces that read nothing else (``_pieces_moves``),
        which that kernel's loads then take (``_take_views``), and the moves
        the kernel then leaves outside it (``_settled``); any other op, or a
        cat no kernel takes with them, its host copy (``_host_copy_cost``),
        keyed by the node the commit joins it to (``_host_original``).  An
        op that costs nothing is no part."""
        parts, taken = {}, set()
        cats = [node for node in host_ops if node.target is _CAT]
        for cat in cats:
            moves = self._pieces_moves(cat, host_ops)
            offers = (
                (standing_for.get(kernel, kernel), [*path, *moves])
                for kernel, path in self._cat_offers(cat)
            )
            priced = next(
                (
                    priced
                    for priced in (
                        self._cat_take_cost(cat, *offer) for offer in offers
                    )
                    if priced is not None
                ),
                None,
            )
            if priced is None:
                continue
            cost, host = priced
            taken.update([cat, *moves])
            parts.update(host)
            if cost.latency or cost.dram_bytes:
                parts[cat] = cost
        for node in host_ops:
            if node in taken:
                continue
            cost = self._host_copy_cost([node])
            if cost.latency or cost.dram_bytes:
                parts[self._host_original(node)] = cost
        return parts

    def _host_copy_cost(self, nodes):
        """What do the host ops among ``nodes`` cost, as a ``Cost``: what each
        costs the target when it stays outside every kernel
        (``RuntimeModel.host_copy_cost``), summed."""
        price = self.tiler.model.host_copy_cost
        return _summed_cost(
            [price(node, self._kernel_result) for node in nodes]
        )

    def _kernel_result(self, value):
        """The node whose result, seen through views, ``value`` is, when a
        kernel computes it; else ``None``."""
        while value not in self.kernel_of:
            if not is_nop(value):
                return None
            value = value.args[0]
        return value

    def _pieces_moves(self, cat, host_ops):
        """The data moves and views of ``host_ops`` under the pieces of
        ``cat`` that only the cat reads, through each other: a kernel taking
        the cat loads its pieces through them."""
        moves, stack = [], list(cat.args[0])
        while stack:
            node = stack.pop()
            if (
                node in host_ops
                and node.op == "call_function"
                and _is_load_chain_node(node)
                and all(user is cat or user in moves for user in node.users)
            ):
                moves.append(node)
                stack.append(node.args[0])
        return moves

    def _cat_take_cost(self, cat, kernel, path):
        """What ``kernel`` with ``cat`` and the connectors ``path`` taken
        (``_cat_taken``) adds, each with the moves it leaves outside it
        (``_settled``): ``(cost, host)``, the change in the kernel's cost,
        its whole cost with them when it has no tiling without them, and the
        host copies of the moves it then leaves by node; ``None`` when it
        does not take them."""
        taken, failure = self._cat_taken(cat, kernel, path)
        if failure is not None:
            return None
        after, host = self._settled(taken)
        before = self._settled(kernel)
        if before is None:
            # Only with the cat does the kernel have a tiling.
            return after, host
        cost = Cost(
            after.latency - before[0].latency,
            after.dram_bytes - before[0].dram_bytes,
        )
        return cost, host

    def _settled(self, kernel):
        """``kernel``'s price with the moves it leaves outside it, as
        ``(cost, host)``; ``None`` when it fits no tiling.

        Each chain no kernel holds on a value it loads (``_loaded_moves``)
        is settled as its loads will take it (``_take_moves``): the longest
        part not tried yet for the same readers and members (``untaken``)
        that the take rule keeps (``_taken_part_cost``) is taken, its change
        in the kernel's cost added to ``cost``; the moves ahead of it, or
        the whole chain when no part is kept, stay on the host, each one's
        host copy (``_host_copy_cost``) in ``host`` by the node the commit
        joins it to (``_host_original``), so a move several kernels leave,
        or copies of it their loads took apart, is charged once.
        """
        result = self.search(kernel)
        if result is None:
            return None
        cost, host = result.cost, {}
        inside = set(kernel.nodes)
        members = frozenset(kernel.members)
        # The parts kept so far, priced together: a take can change how the
        # kernel is built, so the takes' changes do not add up one by one.
        kept = []
        for chain in self._loaded_moves(kernel):
            readers = frozenset(u for u in chain[-1].users if u in inside)
            left = chain
            for start in _take_starts(chain):
                part = chain[start:]
                if (part[0], part[-1], readers, members) in self.untaken:
                    continue
                added = self._taken_part_cost(kernel, [*kept, *part])
                if added is not None:
                    cost = _summed_cost([result.cost, added])
                    kept += part
                    left = chain[:start]
                    break
            for node in left:
                moved = self._host_copy_cost([node])
                if moved.latency or moved.dram_bytes:
                    host[self._host_original(node)] = moved
        return cost, host

    def _taken_part_cost(self, kernel, part):
        """What taking ``part``, views and moves no kernel holds behind a
        value ``kernel`` loads, adds to ``kernel``'s cost when the take
        rule keeps it (``_kept_take_cost``), each move another node also
        reads copied for the kernel (``_copied_for``) and joined again
        after; ``None`` when it does not.  Each answer is kept while the
        nodes of ``kernel`` and ``part`` read what they read."""
        nodes = (*kernel.nodes, *part)
        key = (
            tuple(kernel.nodes),
            tuple(part),
            tuple(repr(node.args) for node in nodes),
        )
        if key not in self.part_takes:
            own, copies = self._copied_for(kernel, part)
            self.part_takes[key] = self._kept_take_cost(kernel, own)
            for original, copy in reversed(copies):
                self._join_copy(copy, original)
        return self.part_takes[key]

    def _merged(self, kernels, connectors):
        """``kernels`` merged through ``connectors`` (``candidates``) when
        the checks of ``merge`` pass, not yet adopted; ``None`` with the
        refusal recorded.  A merge refused with the moves its kernels' loads
        took is tried again with parts of them given back, the longest kept
        first (``_without_takes``), until one stays."""
        merged = self._built_candidate(kernels, connectors)
        if merged is not None:
            verdict = self._verdict(merged)
            if verdict is None:
                return merged
            self._refuse(merged.left, merged.right, *verdict)
            self.refused.add(kernels)
        for merged in self._without_takes(kernels, connectors):
            verdict = self._verdict(merged)
            if verdict is None:
                return merged
            self._refuse(merged.left, merged.right, *verdict)
            self.refused.add(kernels)
        return None

    def _verdict(self, merged):
        """Why ``merged`` does not stay, as ``(check, detail)``: the merge
        rule (``judge``) when merges are priced, else the fit and the DRAM
        rule; ``None`` when it stays."""
        if self.benchmark:
            return self.judge(merged)
        verdict = self._fit_refusal(merged)
        if verdict is None:
            verdict = self._dram_refusal([merged], self._merged_from(merged))
        return verdict

    def _without_takes(self, kernels, connectors):
        """``kernels`` merged through ``connectors`` with the head of each
        chain their loads took (``_held_chain``) left to the host, the rest
        of the chain staying the merged kernel's load, as that load would
        take it again once the merge is adopted (``_take_moves``): each
        chain in turn gives back up to its next take start
        (``_take_starts``), then all of it, the chains before it given
        back as far as they last were.  What the merged kernel's loads
        leave is offered to them again once it is adopted
        (``_take_views``).

        Yields:
            Each candidate the structural checks pass, its ``given_back``
            set, longest kept parts first; a refusal is recorded.
        """
        chains = [
            self._held_chain(kernel, first)
            for kernel in kernels
            for first in kernel.nodes
            if first in self.load_moves_taken
        ]
        heads = [0] * len(chains)
        for index, chain in enumerate(chains):
            starts = [start for start in _take_starts(chain) if start]
            for start in starts + [len(chain)]:
                heads[index] = start
                given_back = tuple(
                    node
                    for given, head in zip(chains, heads)
                    for node in given[:head]
                )
                merged = self._built_candidate(kernels, connectors, given_back)
                if merged is not None:
                    merged.given_back = given_back
                    yield merged

    def _built_candidate(self, kernels, connectors, given_back=()):
        """The candidate ``kernels`` merged through ``connectors``
        (``candidates``), without the nodes ``given_back``, when the
        structural checks of ``merge`` pass, neither judged nor adopted;
        ``None`` with the refusal recorded.  The first kernel takes the
        others one at a time, each through its connectors.  A stack of
        linears is rewritten into the model only when its merge is adopted,
        so a candidate of several kernels whose merge stacks two linears
        before its last kernel joins is not built; a linear's own parts are
        stacked again at each join."""
        merged = kernels[0]
        for other, between in zip(kernels[1:], connectors):
            # A linear's own parts (``_split_stacking``) are stacked again
            # for the larger group, so the next kernel may join.
            if merged.stack is not None and len(merged.stack.linears) > 1:
                self._record_failure(
                    merged.names,
                    other.names,
                    (
                        "stacked linears",
                        f"{' + '.join(merged.names)} stacks linears, which "
                        "the model holds only once the merge is adopted; a "
                        "kernel joining it in the same merge is not built",
                        True,
                    ),
                )
                merged = None
            else:
                merged = self._built(merged, other, between, given_back)
            if merged is None:
                self.refused.add(kernels)
                return None
        return merged

    def _refuse(self, first, second, check, detail):
        """Record that a check refused merging ``first`` and ``second``;
        returns ``None``.  The candidate built bars itself
        (``_built_candidate``, ``_judged``, ``_merged``): a join inside a
        larger candidate, or a version with moves given back, bars no
        candidate of its own pair."""
        self.record.rejected.append((first.names, second.names, check, detail))
        return None

    def _built(self, first, second, connectors, given_back=()):
        """``first`` and ``second`` merged through ``connectors``, without
        the nodes ``given_back``, when the structural checks of ``merge``
        pass, neither judged nor adopted; ``None`` with the refusal
        recorded."""
        inner = self._inner_connectors(first, second, connectors, given_back)
        nodes = sorted(
            (set(first.nodes) | set(second.nodes) | inner) - set(given_back),
            key=self.order.__getitem__,
        )
        for item in self._getitems(nodes):
            if item not in nodes:
                nodes.append(item)
        nodes.sort(key=self.order.__getitem__)
        cycle = self._closes_cycle(nodes, given_back)
        outside_views = _views_of_outside_values(nodes, inner)
        if cycle is not None and outside_views:
            # Views of a value neither side computes (a stored repeat both
            # read) that other kernels read too: each side reads them as
            # it did apart, a view outside, which closes no path.
            apart = [n for n in nodes if n not in outside_views]
            if self._closes_cycle(apart, given_back) is None:
                nodes, cycle = apart, None
        if cycle is not None:
            return self._refuse(first, second, "cycle", cycle)
        stack = self._stacking(first, second, nodes)
        if stack is not None:
            stored = self._stored_apart(stack)
            if stored is not None:
                return self._refuse(first, second, "stored weight", stored)
        membership = self._membership(
            first, second, nodes, stacked=stack is not None
        )
        if membership is not None:
            return self._refuse(first, second, "membership", membership)
        if stack is not None:
            stack = self._loading(stack, nodes)
        trial, failure = self._legal_trial(nodes, stack)
        outside_views = (
            _views_of_outside_values(nodes, inner) if failure else set()
        )
        if outside_views:
            # The sides read a value neither computes through views the
            # merged kernel cannot read in place (a repeat its unit cannot
            # make): each side reads them as it did apart, a view outside.
            apart = [n for n in nodes if n not in outside_views]
            retried, retry_failure = self._legal_trial(apart, stack)
            if retry_failure is None:
                nodes, trial, failure = apart, retried, None
        shared = self._shared_move(first, second, nodes)
        if shared is not None:
            # Storing the moved value once for the readers of the other
            # copies leaves the value to the merged kernel alone, so the
            # move lifts to the kernel's load and the value is computed
            # once: the form is taken whenever it is legal.
            shared_trial = self._shared_move_trial(nodes, stack, *shared)
            if shared_trial is None:
                shared = None
            else:
                trial, failure = shared_trial, None
        if failure is not None:
            # A group the normalizer cannot rewrite is a case to build.
            self._record_failure(first.names, second.names, failure)
            return None
        merged = _Kernel(
            nodes,
            first,
            second,
            trial,
            stack=stack,
            moves=first.moves + second.moves,
            shared_move=shared,
        )
        if stack is not None:
            merged.copies = self._stack_copies(stack, nodes)
        return merged

    def _shared_move(self, first, second, nodes):
        """``(move, readers)`` when the group ``nodes``, the merge of
        ``first`` and ``second``, holds a data move ``move`` of a value it
        computes and every node outside it reading that value is a copy of
        ``move`` (the same op and arguments) that a load of another kernel
        took or that no kernel holds (a host op, the original a load's copy
        was made from): ``readers`` holds ``(kernel, copy)`` for each, the
        kernel ``None`` for a host op.  The merged kernel may then store
        the moved value once and those readers read it as it is
        (``_shared_move_trial``).  ``None`` when the group holds no such
        move."""
        inside = set(nodes)
        sides = (first, second)
        for move in nodes:
            if not is_data_move(move) or move.args[0] not in inside:
                continue
            key = (move.target, repr(move.args[1:]), repr(move.kwargs))
            outside = [u for u in move.args[0].users if u not in inside]
            if outside and all(
                is_data_move(user)
                and (user.target, repr(user.args[1:]), repr(user.kwargs)) == key
                and self.kernel_of.get(user) not in sides
                for user in outside
            ):
                return move, [(self.kernel_of.get(u), u) for u in outside]
        return None

    def _store_shared_move(self, move, readers):
        """Have the readers of ``readers`` read ``move``'s stored result in
        place of their copies of the move: each copy's readers read a
        contiguous view of ``move`` (a ``clone`` to the contiguous format,
        which names the stored bytes, ``node_info.is_nop``), and the copy
        leaves its kernel, if one holds it. The views behind it up to the next
        move of its chain leave too, as a load takes a move from the value it
        reads (``_take_starts``).

        Returns:
            ``(stored, undo)``: the view, and per reader ``(kernel, copy,
            copy's readers, kernel's nodes before)``.
        """
        graph = self.model.graph
        # A reader of a copy may stand ahead of the move: the move then goes
        # right ahead of the first such reader, behind the value it moves,
        # which the copy read too, so the stored result stands ahead of
        # every reader.
        users = [user for _, copy in readers for user in copy.users]
        first = min(users, key=self.order.__getitem__, default=None)
        if first is not None and self.order[first] < self.order[move]:
            first.prepend(move)
            self.order[move] = (self.order[move.prev] + self.order[first]) / 2
        with graph.inserting_after(move):
            stored = graph.call_function(
                _CLONE, (move,), {"memory_format": torch.contiguous_format}
            )
        stored.meta = dict(move.meta)
        set_node_value(stored, move.value.contiguous())
        self.order[stored] = (self.order[move] + self.order[stored.next]) / 2
        undo = []
        for kernel, copy in readers:
            chain = [] if kernel is None else self._held_chain(kernel, copy)
            users = list(copy.users)
            for user in users:
                user.replace_input_with(copy, stored)
            if kernel is None:
                undo.append((kernel, copy, users, None))
                continue
            undo.append((kernel, copy, users, list(kernel.nodes)))
            left = chain[: next(iter(_take_starts(chain[1:])), 0) + 1]
            kernel.nodes = [node for node in kernel.nodes if node not in left]
            for node in left:
                self.kernel_of.pop(node, None)
        return stored, undo

    def _shared_move_trial(self, nodes, stack, move, readers):
        """The trial of the group ``nodes`` storing ``move``'s result once
        for the kernels of ``readers`` (``_shared_move``), when it and every
        such kernel reading the stored result are legal; ``None``
        otherwise.  The model is left as it was."""
        stored, undo = self._store_shared_move(move, readers)
        try:
            trial, failure = self._legal_trial(nodes, stack)
            kernels = list(dict.fromkeys(kernel for kernel, *_ in undo))
            for kernel in kernels if failure is None else ():
                if kernel is not None and len(kernel.nodes) > 1:
                    _, failure = self._legal_trial(kernel.nodes)
                if failure is not None:
                    break
        finally:
            for kernel, copy, users, before in reversed(undo):
                for user in users:
                    user.replace_input_with(stored, copy)
                if kernel is not None:
                    kernel.nodes = before
                    self.kernel_of.update(dict.fromkeys(before, kernel))
            self.order.pop(stored, None)
            self.model.graph.erase_node(stored)
        return trial if failure is None else None

    def _adopt_shared_move(self, merged):
        """Make the readers of ``merged``'s shared move (``shared_move``)
        read its stored result for good: their copies of the move go, and
        each reader kernel is made again without its copy."""
        move, readers = merged.shared_move
        # Undoing a competing copy trial can reorder FX users. Check the
        # move and each copy's owner, then adopt in the original trial order.
        current = self._shared_move(merged.left, merged.right, merged.nodes)
        if (
            current is None
            or current[0] is not move
            or set(current[1]) != set(readers)
        ):
            raise RuntimeError(
                f"{merged.names[0]}: the readers of {move.name}'s copies "
                "changed between the merge's trial and its adoption"
            )
        stored, undo = self._store_shared_move(move, readers)
        self.stored_windows.add(stored)
        # A stacked linear may name a part by one of the copies: ``move`` is
        # the view of that part that stays.
        parts, _ = move.args[0].meta.get(STACKED_LINEARS_META, ((), None))
        copies = {copy for _, copy, *_ in undo}
        for part in parts:
            if part.result in copies:
                part.result = move
        for kernel, copy, _, before in undo:
            self.load_moves_taken.discard(copy)
            if kernel is not None:
                left = set(before) - set(kernel.nodes)
                self.load_moves_taken.update(
                    node
                    for node in kernel.nodes
                    if _is_load_chain_node(node) and node.args[0] in left
                )
            self._erase(copy)
        for kernel in dict.fromkeys(kernel for kernel, *_ in undo):
            if kernel is None:
                continue
            if len(kernel.nodes) == 1:
                kernel.trial = kernel.nodes[0]
            else:
                kernel.trial, failure = self._legal_trial(kernel.nodes)
                if failure is not None:
                    raise RuntimeError(
                        f"{kernel.names[0]} no longer reads the stored "
                        f"{move.name}: {failure}"
                    )
            kernel.result, kernel.searched, kernel.refused = None, False, None

    def _inner_connectors(self, first, second, connectors, given_back):
        """Which of ``connectors`` does the merge of ``first`` and
        ``second`` hold?  One a side computes into (a producer's result on
        its way to its reader), and one that feeds a member other than a
        move the sides' loads hold or give back; a view the two read only
        through such moves (their shared input) stays outside, read by
        those loads."""
        moved = (
            set(self._held_takes(first))
            | set(self._held_takes(second))
            | set(given_back)
        )
        inside = set(first.nodes) | set(second.nodes)
        members = inside - moved
        kept, grown = set(), True
        while grown:
            grown = False
            for connector in connectors:
                if connector in kept or connector in moved:
                    continue
                fed = any(
                    i in inside or i in kept for i in connector.all_input_nodes
                )
                feeds = any(u in members or u in kept for u in connector.users)
                if fed or feeds:
                    kept.add(connector)
                    grown = True
        return kept

    def _getitems(self, nodes):
        """The ``getitem``s of the multi-output ops among ``nodes``."""
        return [
            user
            for node in nodes
            for user in node.users
            if user.target is operator.getitem
        ]

    # ------------------------------------------------------------------
    # Fit and cost
    # ------------------------------------------------------------------

    def search(self, kernel):
        """``kernel``'s search result, searched once.  A group whose trial
        is built as one searched before (``_trial_inputs``) takes a copy of
        that search's result: a merge priced again while its kernels stand
        unchanged is not searched again."""
        if kernel.searched:
            return kernel.result
        self._link_csr_consumers(kernel)
        inputs = self._trial_inputs(kernel)
        if inputs is not None and inputs in self.searches:
            result, kernel.refused, kernel.no_pass_list = self.searches[inputs]
            # A result object of its own, as its own search would give it:
            # a CSR's consumers are told apart by their results' identity
            # (``_link_csr_consumers``).
            kernel.result = None if result is None else replace(result)
        elif kernel.attention is not None:
            # The attention search raises when no tiling fits; the kernel
            # then has no tiling, the refusal its reason.
            try:
                kernel.result = tile_attention(kernel.trial, self.tiler)
            except CannotFuse as refusal:
                kernel.result, kernel.refused = None, {refusal.reason: 1}
        else:
            op = self.tiler.model.prepare(kernel.trial)
            kernel.result = search_tiling(kernel.trial, self.tiler, op)
            kernel.refused = op.refused
            kernel.no_pass_list = getattr(op, "no_pass_list", None)
        if inputs is not None:
            self.searches[inputs] = (
                kernel.result,
                kernel.refused,
                kernel.no_pass_list,
            )
        kernel.searched = True
        return kernel.result

    def _trial_inputs(self, kernel):
        """What is the trial of group ``kernel`` built from, hashable?

        A trial (``_trial``) is built from the group's nodes alone: each
        node, how it reads the nodes it reads, which nodes are read outside
        the group, and how the group is normalized; groups equal in these
        have equal trials and so equal searches. Bare ops in the model
        have no key. A stack or linked group can reuse only a search of
        the same detached graph with the same linked results.
        """
        trial = kernel.trial
        if trial.graph is self.model.graph:
            return None
        if kernel.stack is not None or LINKED_RESULTS_META in trial.meta:
            # These trials depend on more than their nodes. Only the same
            # detached trial with the same linked tiles can reuse its fit.
            links = trial.meta.get(LINKED_RESULTS_META, {})
            return trial, tuple((k, id(v)) for k, v in links.items())
        return (
            tuple(kernel.nodes),
            tuple(
                (
                    repr(node.args),
                    repr(node.kwargs),
                    tuple(node.all_input_nodes),
                )
                for node in kernel.nodes
            ),
            trial.meta["trial_results"],
            repr(_normalization_of(trial)),
        )

    def _link_csr_consumers(self, kernel):
        """Hand a kernel that produces an outlier CSR the ``TileResult`` of
        the consumer it is cut to (``LINKED_RESULTS_META``, ``"consumer"``),
        whose planner reads the cut from it: the consumer is searched
        first.

        A CSR several GEMMs consume is cut to the first of them in program
        order.  The others are not tiled freely: each is handed the first's
        result (``"peer"``), cut alike, and searched again, which the
        record lists as not built.
        """
        producer = next(
            (n for n in kernel.nodes if n.target is _OUTLIER_QUANTIZE), None
        )
        if producer is None:
            return
        found = [self.kernel_of.get(node) for node in csr_consumers(producer)]
        consumers = sorted(
            {consumer for consumer in found if consumer is not None},
            key=lambda consumer: self.order[consumer.nodes[-1]],
        )
        if not consumers:
            return
        self.consumers_of[kernel] = consumers
        first, *others = consumers
        result = self.search(first)
        if result is None:
            return
        _link(kernel.trial, "consumer", result)
        for other in others:
            if other.trial.meta.get(LINKED_RESULTS_META, {}).get("peer") is (
                result
            ):
                continue
            _link(other.trial, "peer", result)
            other.searched = False
            entry = (
                first.names,
                other.names,
                "CSR tiles",
                f"both consume the CSR of {producer.name}, which is cut "
                "once: the second takes the first's row and K tiles "
                "(decided: fusion README, Special rules, "
                "quantize_mx_outlier)",
            )
            if entry not in self.record.not_built:
                self.record.not_built.append(entry)

    def _fit_refusal(self, kernel):
        """Why merged ``kernel`` has no tiling, as ``(check, detail)``;
        ``None`` when one fits."""
        if self.search(kernel) is None:
            return "fit", no_tiling_reason(kernel.refused)
        return None

    def _take_refusal(self, kernel, before, taken):
        """Why ``kernel``, which is the kernels ``before`` with the host ops
        ``taken`` (data moves, views, a cat) taken into its loads and
        stores, does not keep them, as ``(check, detail)``; ``None`` when
        it does.

        It needs a tiling that fits.  A take is then ruled as a merge of the
        host ops into the kernel: ``before`` with the DRAM copies of
        ``taken`` charged to them (``_host_copy_cost``), but of those
        another kernel keeps reading (``_stays_on_host``) and ``kernel``
        does not hold, is what a refusal leaves, compared by the merge rule
        (``_merge_rule``) when merges are priced, else by the DRAM rule.  A
        host op ``kernel`` holds that another kernel reads is a result
        ``kernel`` stores for it, priced with ``kernel``, so the host copy
        is no more.  With a kernel of ``before`` that has no tiling, the
        take stays.
        """
        unfit = self._fit_refusal(kernel)
        if unfit is not None:
            return unfit
        if any(self.search(apart) is None for apart in before):
            return None
        # A host op another kernel keeps reading is made either way, unless
        # ``kernel`` holds it and so stores it for that reader.
        inside = {node for apart in (kernel, *before) for node in apart.nodes}
        held = set(kernel.nodes)
        charged = [
            node
            for node in taken
            if node in held or not self._stays_on_host(node, inside)
        ]
        apart = _summed_cost(
            [apart.result.cost for apart in before]
            + [self._host_copy_cost(charged)]
        )
        if self.benchmark:
            return self._merge_rule(kernel.result.cost, apart, None)
        if kernel.result.cost.dram_bytes <= apart.dram_bytes:
            return None
        return (
            "DRAM",
            f"taken, it moves {kernel.result.cost.dram_bytes:.0f} DRAM "
            f"bytes, more than the {apart.dram_bytes:.0f} it and the host "
            "ops move apart (decided: owner, unpriced merges by DRAM)",
        )

    def _dram_refusal(self, merged, apart, host_bytes=0):
        """Why the unpriced kernels ``merged`` do not stay: they move more
        DRAM bytes than the kernels ``apart`` they replace, as ``(check,
        detail)``; ``None`` when they move no more (a tie keeps the merge,
        which leaves fewer kernels), or a kernel apart has no tiling and so
        cannot stay.  Each kernel's bytes are its tiling's, all its passes
        included, plus each copy a stack causes written and read
        (``_Kernel.copies``); ``host_bytes``, what host ops made for
        ``merged`` move (``_host_copy_cost``), are charged to it too."""
        prefetch_tilings(self._prepared(merged + apart), self.tiler)
        results = [self.search(kernel) for kernel in apart]
        if any(result is None for result in results):
            return None
        apart_bytes = sum(result.cost.dram_bytes for result in results)
        merged_bytes = host_bytes + sum(
            self.search(kernel).cost.dram_bytes + 2 * sum(kernel.copies)
            for kernel in merged
        )
        if merged_bytes <= apart_bytes:
            return None
        return (
            "DRAM",
            f"merged, it moves {merged_bytes:.0f} DRAM bytes, more than the "
            f"{apart_bytes:.0f} its kernels move apart (decided: owner, "
            "unpriced merges by DRAM)",
        )

    def _merged_from(self, merged):
        """Which kernels does ``merged``, not yet adopted, take?  The two
        sides of its merge, or for a merge of several kernels at once, whose
        sides include merges not adopted, the kernels found down its merge
        tree."""
        alive = set(self.kernel_of.values())
        taken, below = [], [merged.left, merged.right]
        while below:
            kernel = below.pop(0)
            if kernel in alive:
                taken.append(kernel)
            else:
                below += [kernel.left, kernel.right]
        return taken

    def _compared(self, merged):
        """Which kernels does judging ``merged`` search?  Itself, the kernels
        it takes and its original kernels (``judge``)."""
        return [merged, *self._merged_from(merged), *merged.originals]

    def judge(self, kernel):
        """Why merged ``kernel`` does not stay merged, as ``(check,
        detail)``, or ``None`` when it does.

        It needs a tiling that fits, and the merge rule (``_merge_rule``)
        against the kernels it takes (``_merged_from``), which a refusal
        leaves as they are, with its original kernels capping its latency.
        The DRAM copies a stack causes (``_Kernel.copies``) and what it
        changes in the stores of the sides' moves
        (``_stacked_store_charge``) are charged to it.  A version one of
        whose kernels fits no tiling is not compared with; with neither
        left, the group stays.  Each version is priced with the moves it
        leaves outside its kernels (``_cost_apart``, ``_settled``) but those
        another kernel also reads (``_charged_host``).
        """
        prefetch_tilings(self._prepared(self._compared(kernel)), self.tiler)
        unfit = self._fit_refusal(kernel)
        if unfit is not None:
            return unfit
        sides = self._cost_apart(self._merged_from(kernel), kernel)
        originals = self._cost_apart(kernel.originals, kernel)
        apart = [cost for cost in (sides, originals) if cost is not None]
        if not apart:
            return None
        kernel.apart = min(cost.latency for cost in apart)
        settled, host = self._settled(kernel)
        host = self._charged_host(host, [kernel])
        settled = _summed_cost([settled, *host.values()])
        latency, dram_bytes = settled.latency, settled.dram_bytes
        for size in kernel.copies:
            # Each copy a stack causes is one DMA out of DRAM and one in.
            latency += 2 * dram_cycles(size, self.tiler.config)
            dram_bytes += 2 * size
        cost = self._with_given_back(Cost(latency, dram_bytes), kernel)
        if kernel.stack is not None:
            cost = _summed_cost([cost, self._stacked_store_charge(kernel)])
        return self._merge_rule(cost, sides, originals)

    def _stacked_store_charge(self, merged):
        """What ``merged``, a merge that stacks linears, adds through the
        stores: each chain of moves behind a side's value that no kernel
        holds yet (``_stored_moves``), which ``take_stored_moves`` offers
        the side's store later, is priced with the side and with
        ``merged`` (``_stored_part_cost``), and the difference charged.  A
        stacked linear stores its parts as one tensor, which may not hold
        the moves a part's own store would.  Only the longest part of each
        chain that ends at a move, and that no cat ``take_host_cats`` has yet
        to offer reads (``_read_by_unoffered_cat``), is priced."""
        charge = Cost(0, 0)
        members = set(merged.nodes)
        for side in self._merged_from(merged):
            for chains in self._stored_moves(side):
                if any(node in members for chain in chains for node in chain):
                    continue
                # As ``take_stored_moves``, a part a cat not yet offered
                # reads is left to the cat round, which may load it.
                ends = [
                    i
                    for i, node in enumerate(chains[0])
                    if is_data_move(node)
                    and not any(
                        self._read_by_unoffered_cat(c[i]) for c in chains
                    )
                ]
                if not ends:
                    continue
                last = max(ends)
                part = list(
                    dict.fromkeys(n for c in chains for n in c[: last + 1])
                )
                part, copies = self._own_views(part)
                stacked = self._stored_part_cost(merged, part)
                apart = self._stored_part_cost(side, part)
                for original, copy in reversed(copies):
                    self._join_copy(copy, original)
                charge = Cost(
                    charge.latency + stacked.latency - apart.latency,
                    charge.dram_bytes + stacked.dram_bytes - apart.dram_bytes,
                )
        return charge

    def _stored_part_cost(self, kernel, part):
        """What storing ``kernel``'s value through ``part``, views and
        moves behind it, adds to ``kernel``'s cost: the change in its cost
        with ``part`` taken into its store when the take rule keeps it
        (``_kept_take_cost``); else the host copies of ``part``
        (``_host_copy_cost``)."""
        added = self._kept_take_cost(kernel, part)
        if added is None:
            return self._host_copy_cost(part)
        return added

    def _kept_take_cost(self, kernel, part):
        """The change in ``kernel``'s cost with ``part``, views and moves
        no kernel holds, taken, when it has a pass list and a tiling with
        them and the take rule keeps them (``_take_refusal``); ``None``
        otherwise."""
        before = self.search(kernel)
        if before is None:
            return None
        nodes = sorted(
            set(kernel.nodes) | set(part), key=self.order.__getitem__
        )
        trial, failure = self._legal_trial(nodes, kernel.stack)
        if failure is not None:
            return None
        taken = _Kernel(nodes, trial=trial)
        if self._take_refusal(taken, [kernel], part) is not None:
            return None
        return Cost(
            taken.result.cost.latency - before.cost.latency,
            taken.result.cost.dram_bytes - before.cost.dram_bytes,
        )

    def _with_given_back(self, cost, kernel):
        """``cost`` with the host copies of the moves merged ``kernel``
        gives back (``_Kernel.given_back``) added (``_host_copy_cost``).  A
        copy of a move no kernel holds (``copied``) adds none: it joins
        that move at the commit (``_join_untaken_copies``)."""
        added = [
            node
            for node in kernel.given_back
            if node not in self.copied or self.copied[node] in self.kernel_of
        ]
        return _summed_cost([cost, self._host_copy_cost(added)])

    def _cost_apart(self, kernels, merged):
        """What do ``kernels`` cost in place of ``merged``, run one after
        another, each with the tiling its own search found
        (``_plan_total``), with each node of ``merged`` that no kernel
        holds left to the host?  ``None`` when one of them fits no tiling:
        that version cannot be built, so a group is not compared with it."""
        if any(self.search(kernel) is None for kernel in kernels):
            return None
        left = [
            node
            for node in merged.nodes
            if node not in self.kernel_of
            and node.target is not operator.getitem
        ]
        return self._plan_total(kernels, left)

    def _merge_rule(self, merged, sides, originals):
        """Why do kernels that cost ``merged`` as one not stay merged?

        The tile search's rule decides (``pick``) between the merged
        kernel and the kernels it takes, which a refusal leaves: the merge
        stays when ``pick`` chooses it.  It is listed first, so it keeps
        an exact tie.  The original kernels cannot come back, so they are
        no option; they cap the latency (``within_tolerance``), which
        keeps a chain of merges from adding up one tolerance each.

        Args:
            merged: The merged kernel's ``Cost`` (latency, DRAM bytes).
            sides: The ``Cost`` of the kernels it takes apart
                (``_merged_from``); ``None`` when one of them fits no
                tiling.
            originals: The ``Cost`` of its original kernels apart;
                ``None`` when one of them fits no tiling, or to set no
                cap.

        Returns:
            ``(check, detail)``; ``None`` when the merge stays.
        """
        tolerance = self.tiler.runtime_tolerance
        if sides is not None:
            options = [_PricedMerge(None, cost) for cost in (merged, sides)]
            if pick(options, tolerance).cost is sides:
                slower = _slowdown(merged, sides)
                saved = 0.0
                if sides.dram_bytes:
                    saved = 1.0 - merged.dram_bytes / sides.dram_bytes
                return "cost", f"{slower:.1%} slower, {saved:.1%} DRAM saved"
        if originals is None:
            return None
        if within_tolerance(merged.latency, originals.latency, tolerance):
            return None
        slower = _slowdown(merged, originals)
        return "cost", f"{slower:.1%} slower than its original kernels"

    # ------------------------------------------------------------------
    # Copying a pointwise producer into its readers
    # ------------------------------------------------------------------

    def _copy_candidates(self):
        """Which kernels may be copied into their readers?

        A kernel of at most ``MAX_COPIED_OPS`` pointwise ops whose one
        result ``value`` between two and ``MAX_COPY_READERS`` other kernels
        read, directly or through views (``_copy_reads``).  A kernel that
        would be one but for a view or an op a copy cannot be placed behind
        (``_behind_view_refusal``) is refused as a copy, recorded as not
        built, and so merges as any kernel does.

        Returns:
            ``(producer, value, readers)`` per candidate: ``readers`` maps
            each reader kernel to the paths it reads ``value`` through
            (``_copy_reads``), each to the reader's nodes that read it.
        """
        found = []
        for kernel in self.kernels:
            members = kernel.members
            if (
                not members
                or len(members) > MAX_COPIED_OPS
                or not all(is_elementwise_node(n) for n in members)
            ):
                continue
            results = self._results(kernel.nodes)
            if len(results) != 1:
                continue
            (value,) = results
            readers = self._copy_reads(kernel, value)
            if readers is None or not 2 <= len(readers) <= MAX_COPY_READERS:
                continue
            if _copy_key(kernel, readers) in self.refused:
                continue
            if kernel in self.pinned or any(r in self.pinned for r in readers):
                continue
            refusal = self._behind_view_refusal(kernel, value, readers)
            if refusal is not None:
                self.refused.add(_copy_key(kernel, readers))
                self.record.not_built.append(
                    (kernel.names, _COPY_SIDE, "copy behind a view", refusal)
                )
                continue
            found.append((kernel, value, readers))
        return found

    def _copy_reads(self, producer, value):
        """How do kernels other than ``producer`` read ``value``?

        A ``cat``, which a pointwise op does not commute with as it joins
        other values too, ends a path as a reader node of the one kernel
        that reads it, through connectors: the copy is placed behind the
        views ahead of it, and the cat joins the copy's result in place of
        ``value``'s view.

        Returns:
            ``{reader kernel: {path: [reader nodes]}}``, in the order the
            reads are found from ``value``'s users: ``path`` is the tuple
            of connectors from ``value`` to the reader nodes, empty for a
            direct read.  ``None`` when a node that is no connector and in
            no kernel (a graph output, a CPU op) or ``producer`` itself
            reads it, or a ``cat`` on the way is read by no kernel or by
            several.
        """
        readers = {}

        def reading_kernels(node):
            kernels = set()
            for user in node.users:
                kernel = self.kernel_of.get(user)
                if kernel is not None:
                    kernels.add(kernel)
                elif _is_connector(user):
                    kernels |= reading_kernels(user)
                else:
                    kernels.add(None)
            return kernels

        def visit(node, path):
            reader = self.kernel_of.get(node)
            if reader is None and node.target is _CAT:
                kernels = reading_kernels(node)
                reader = kernels.pop() if len(kernels) == 1 else None
                if reader is None:
                    return False
            if reader is not None and reader.attention is not None:
                return False
            if reader is not None and reader is not producer:
                sites = readers.setdefault(reader, {}).setdefault(path, [])
                sites.append(node)
                return True
            if reader is None and _is_connector(node):
                return all(visit(user, path + (node,)) for user in node.users)
            return False

        if all(visit(user, ()) for user in value.users):
            return readers
        return None

    def _behind_view_refusal(self, producer, value, readers):
        """Why ``producer`` cannot be copied behind the views ``readers``
        (as ``_copy_candidates`` gives them) read its ``value`` through, or
        ``None`` when it can, or no reader reads through a view.

        A pointwise op commutes with a view that moves or picks elements:
        a permute, a view or reshape, a slice, an expand, a unit select.  It
        does not commute with a connector of ``_NOT_COMMUTING_VIEWS`` (a
        ``cat``, an ``as_strided``, a ``getitem``) inside the producer,
        where the views are pushed through its connectors.  None is on a
        reader's path: a ``cat`` ends the path (``_copy_reads``), the
        transform restates every ``as_strided`` as views
        (``restate_as_strided``), and a ``getitem`` picks a result of an op
        of several, which no node of a path is.
        Only an ATen op's operands broadcast by position, so only ATen ops are
        taken behind a view, and a per-tensor quantize or dequantize
        (``is_per_tensor_qdq``), which takes it onto its input alone: any
        other ``quantized_ops`` op reads block scales and codebooks, which a
        view would misplace (``commutes_with_views``).  A data move inside
        the producer of a value it computes, such as a pad, is not built
        behind a view: the copy would compute on the fill.
        """
        views = list(
            dict.fromkeys(
                view
                for paths in readers.values()
                for path in paths
                for view in path
            )
        )
        if not views:
            return None
        for node in producer.nodes:
            if node.target in _NOT_COMMUTING_VIEWS:
                return (
                    f"{node.name} ({op_name(node)}) is inside the producer: "
                    f"a view ({views[0].name}) does not commute with it"
                )
        for node in producer.members:
            if not commutes_with_views(node) and not is_per_tensor_qdq(node):
                return (
                    f"{node.name} ({op_name(node)}) is no ATen pointwise op, "
                    "whose operands broadcast by position: a view "
                    f"({views[0].name}) would misplace what it reads"
                )
        inside = set(producer.nodes)
        for node in producer.nodes:
            if (
                not _is_connector(node)
                and is_data_move(node)
                and _moves_computed_value(node, inside)
            ):
                return (
                    f"{node.name}: copying {producer.names} behind a "
                    "view, through a pad of a value it computes"
                )
        return None

    def _copy_into_readers(self, producer, value, readers):
        """Decide, with merges unpriced, whether each of ``readers`` gets a
        copy of ``producer`` to merge with, so ``value`` is never stored:
        every reader loads what the producer read (``_built_copies``).  The
        copies stay only when every reader passes the structural checks
        with its copies, has a tiling with them, and the readers with their
        copies move no more DRAM bytes than the producer and the readers
        apart (``_dram_refusal``); the first check that refuses is the one
        recorded.  Returns whether they stayed."""
        built, failure = self._built_copies(producer, value, readers)
        if failure is None:
            prefetch_tilings(self._prepared(built.merged), self.tiler)
            refusals = map(self._fit_refusal, built.merged)
            failure = next((r for r in refusals if r is not None), None)
        if failure is None:
            failure = self._dram_refusal(
                built.merged, [producer, *readers], built.host.dram_bytes
            )
        if failure is not None:
            self._drop_copies(built)
            self._refuse_copy(producer, readers, *failure)
            return False
        self._keep_copies(built)
        return True

    def _refuse_copy(self, producer, readers, check, detail, not_built=False):
        """Record that ``check`` refused copying ``producer`` into
        ``readers``, which is not tried again while it has those readers:
        under NOT BUILT when the hardware allows the copy, else as
        rejected."""
        self.refused.add(_copy_key(producer, readers))
        entry = (producer.names, _COPY_SIDE, check, detail)
        if not_built:
            self.record.not_built.append(entry)
        else:
            self.record.rejected.append(entry)

    def _built_copies(self, producer, value, readers):
        """Give each of ``readers`` a copy of ``producer`` in the model, and
        build each reader merged with its copies.  The first reader node to
        read ``value`` directly keeps ``producer`` itself; a read through
        views takes a copy placed behind them (``_duplicate``).  Each reader
        with its copies must close no cycle, pass the membership check and
        have an iteration space and a pass list.  Nothing is kept: the
        caller keeps the copies (``_keep_copies``) or drops them
        (``_drop_copies``).

        Returns:
            ``(built, failure)``: the ``_BuiltCopies``, and the first check
            that refused a reader as ``(check, detail)``, or ``(check,
            detail, not_built)`` for a merge the hardware allows and the
            compiler does not build; ``None`` when every reader passed.
        """
        copies, duplicates, kept = [], 0, False
        for reader, paths in readers.items():
            for path, sites in paths.items():
                end = path[-1] if path else value
                if not path and not kept:
                    kept = True
                    copies.append((reader, producer, end, sites, []))
                    continue
                copy, created = self._duplicate(
                    producer, value, path, sites, duplicates
                )
                duplicates += 1
                copies.append((reader, copy, end, sites, created))
        built = _BuiltCopies(producer, value, readers, copies, [], Cost(0, 0))
        for reader in readers:
            own = [copy for owner, copy, *_ in copies if owner is reader]
            # A connector that reads a copy and is in no kernel (a cat,
            # ``_copy_reads``) joins the reader, with the connectors from
            # it to the reader.
            joining = [
                site
                for owner, _, _, sites, _ in copies
                if owner is reader
                for site in sites
                if site not in self.kernel_of
            ]
            connectors = set()
            while joining:
                node = joining.pop()
                connectors.add(node)
                joining += [
                    user
                    for user in node.users
                    if user not in self.kernel_of and _is_connector(user)
                ]
            nodes = set(reader.nodes).union(
                connectors, *(copy.nodes for copy in own)
            )
            nodes = sorted(nodes, key=self.order.__getitem__)
            cycle = self._closes_cycle(nodes)
            if cycle is not None:
                return built, ("cycle", cycle)
            try:
                # Each copy is judged as the producer of what the reader
                # reads: the backend reads it through a trial of its own.
                for copy in own:
                    if copy.trial is None:
                        copy.trial = self._trial(copy.nodes)
                memberships = (
                    self._membership(copy, reader, nodes) for copy in own
                )
                membership = next(filter(None, memberships), None)
            except NormalizationError as refusal:
                return built, ("iteration space", str(refusal), True)
            if membership is not None:
                return built, ("membership", membership)
            trial, failure = self._legal_trial(nodes)
            if failure is not None:
                return built, failure
            built.merged.append(_Kernel(nodes, trial=trial))
        unloaded = [
            node
            for reader, kernel in zip(readers, built.merged)
            for node in self._unloaded_host_ops(
                kernel,
                [
                    node
                    for owner, *_, created in copies
                    if owner is reader
                    for node in created
                ],
            )
        ]
        built.host = self._host_copy_cost(unloaded)
        return built, None

    def _drop_copies(self, built):
        """Take the copies ``built`` made (``_built_copies``) out of the
        model again, the latest first: each reader reads the producer's
        value, or its view of it, as before."""
        for _, copy, end, sites, created in reversed(built.copies):
            if created:
                self._remove_duplicate(copy.nodes[-1], end, sites, created)

    def _keep_copies(self, built):
        """Make each reader of ``built`` (``_built_copies``) one kernel
        with its copies, erase the views and the producer nothing reads any
        more, and offer the merged readers the data moves on their
        inputs."""
        for _, copy, end, _, created in built.copies:
            if created:
                self.reader_copies.update(copy.nodes)
            if _keeps_element_order(end, built.value):
                result = copy.nodes[-1] if created else built.value
                self.copy_origins[result] = built.value
        for kernel in built.merged:
            for node in kernel.nodes:
                self.kernel_of[node] = kernel
            self._join_alike(kernel)
        views = {
            view
            for paths in built.readers.values()
            for path in paths
            for view in path
        }
        self._erase_unread(built.producer, built.value, views)
        self._take_views(built.merged)

    def _unloaded_host_ops(self, kernel, created):
        """The host ops of ``created`` that ``kernel``, a reader merged with
        its copy, does not take into its loads: the nodes ``_duplicate``
        made outside every kernel, its data moves, views and broadcasts
        (``_is_load_chain_node``) included unless the kernel has a pass list
        with them (``_legal_trial``), which its loads then take
        (``_take_views``)."""
        outside = [node for node in created if node not in self.kernel_of]
        if any(_is_load_chain_node(node) for node in outside):
            nodes = sorted(
                set(kernel.nodes) | set(outside), key=self.order.__getitem__
            )
            _, failure = self._legal_trial(nodes)
            if failure is None:
                outside = [n for n in outside if not _is_load_chain_node(n)]
        return outside

    def _priced_copy_refusal(self, producer, readers, merged, host):
        """Why ``merged``, each reader merged with its copy of ``producer``,
        does not stay, by fit or by the merge rule against ``producer`` and
        ``readers`` apart, as ``(check, detail)``; ``None`` when it stays.
        ``host``, the ``Cost`` of the copies' host ops
        (``_host_copy_cost``), is charged to ``merged``.  One pool searches
        the kernels apart and merged."""
        searched = [producer, *readers, *merged]
        prefetch_tilings(self._prepared(searched), self.tiler)
        apart = [self.search(kernel) for kernel in (producer, *readers)]
        if any(result is None for result in apart):
            return "fit", "a kernel has no tiling apart"
        results = [self.search(kernel) for kernel in merged]
        unfit = [k for k, r in zip(merged, results) if r is None]
        if unfit:
            return "fit", no_tiling_reason(unfit[0].refused)
        for kernel, reader in zip(merged, apart[1:]):
            kernel.apart = apart[0].cost.latency + reader.cost.latency
        merged_cost = _summed_cost([self._plan_total(merged), host])
        # The producer and the readers are the kernels a refusal leaves.
        apart_cost = self._plan_total([producer, *readers])
        return self._merge_rule(merged_cost, apart_cost, None)

    def _plan_total(self, kernels, left=()):
        """What ``kernels``, each of which has a tiling, cost run one after
        another: each with the moves it leaves outside it (``_settled``),
        and the ops ``left`` they leave to the host (``_left_ops_parts``),
        a move several of them leave charged once, and none another kernel
        also reads (``_charged_host``)."""
        settled = [self._settled(kernel) for kernel in kernels]
        host = {}
        for _, moved in settled:
            host.update(moved)
        host.update(self._left_ops_parts(left, {}))
        host = self._charged_host(host, kernels)
        return _summed_cost([cost for cost, _ in settled] + [*host.values()])

    def _charged_host(self, host, kernels):
        """``host``, host ops by node with their cost, without each one that
        stays a host op whatever ``kernels`` become (``_stays_on_host``), so
        no option for them pays for it."""
        inside = {node for kernel in kernels for node in kernel.nodes}
        return {
            node: cost
            for node, cost in host.items()
            if not self._stays_on_host(node, inside)
        }

    def _stays_on_host(self, node, inside):
        """Whether the host op ``node`` stands for is read by a kernel node
        outside the nodes ``inside``: that kernel keeps reading it from the
        host, so a host copy of it is made whatever the nodes ``inside`` do.
        ``node`` stands for the move the commit joins it to, followed
        through copies as ``_host_original`` does, a node among ``inside``
        counted as not held (it is the one being priced): a copy whose
        original a kernel holds stays a host op of its own.  A node a kernel
        holds outside ``inside`` is no host op.
        """
        while (
            node in self.copied
            and (node in inside or node not in self.kernel_of)
            and self.copied[node] not in self.kernel_of
        ):
            node = self.copied[node]
        if node in self.kernel_of and node not in inside:
            return False
        return any(
            user not in inside and user in self.kernel_of for user in node.users
        )

    def _duplicate(self, producer, value, path, sites, position):
        """Copy ``producer`` into the model behind it, as a kernel of its
        own, placed behind the views ``path`` leads from ``value`` through,
        and have the reader nodes ``sites`` read the copy in place of the
        path's last view.

        A pointwise op commutes with a view, so the copy computes in the
        last view's shape: each operand is taken through the same views,
        broadcast first to the shape of the op reading it, and a view
        inside the producer, or a pad its load does, joins the views its
        operand is taken through, so it is redone on the operand first.
        A one-element operand broadcasts in any shape and is read as it
        is.  The views of the producer's inputs stay outside every kernel.
        With an empty ``path`` the copy is the producer's nodes as they
        are.

        Args:
            producer: The kernel to copy.
            value: Its result.
            path: The views from ``value`` to what ``sites`` read, in
                order; empty for a direct read.
            sites: The reader nodes that read the path's last view, or
                ``value`` itself.
            position: Which copy this is, counted from 0.

        Returns:
            ``(copy, created)``: the copy, whose last node is its result,
            and every node made, in program order.

        Raises:
            RuntimeError: ``path`` is not empty and the producer pads a
                value it computes, which ``_behind_view_refusal`` refuses.
        """
        graph = self.model.graph
        inside = set(producer.nodes)
        end = path[-1] if path else value
        rank = end.value.ndim
        # Every node made, and the copies of the producer's nodes among
        # them; ``(node, views)`` -> ``node`` taken through ``views``.
        created, copied_nodes, memo = [], [], {}
        anchor = producer.nodes[-1]

        def insert(make):
            nonlocal anchor
            with graph.inserting_after(anchor):
                anchor = make()
            created.append(anchor)
            return anchor

        def viewed(node, step):
            """``node`` through ``step``: a view to replay on it, or the
            shape to expand it to."""
            if isinstance(step, Node):
                args = (node, *step.args[1:])
                new = insert(
                    lambda: graph.call_function(step.target, args, step.kwargs)
                )
            else:
                new = insert(
                    lambda: graph.call_function(_EXPAND, (node, list(step)))
                )
            new.meta["dtype"] = node.meta.get("dtype")
            propagate_shape(new)
            return new

        def operand(node, reader, views):
            """The copy of ``node`` that the copy of ``reader`` reads."""
            tensor = node.value
            if not views or (tensor.numel() == 1 and tensor.ndim <= rank):
                return behind(node, ())
            if tuple(tensor.shape) != tuple(reader.value.shape):
                compact = _broadcast_through_views(
                    tensor.shape, reader.value.shape, views
                )
                if compact is not None and node not in inside:
                    return reshaped(node, compact)
                views = (tuple(reader.value.shape),) + views
            return behind(node, views)

        def reshaped(node, shape):
            """``node``, an operand the copy broadcasts, reshaped to
            ``shape``: its broadcast dims kept of one element."""
            key = (node, ("reshape", shape))
            if key not in memo:
                memo[key] = insert(
                    lambda: graph.call_function(_RESHAPE, (node, list(shape)))
                )
                memo[key].meta["dtype"] = node.meta.get("dtype")
                propagate_shape(memo[key])
            return memo[key]

        def behind(node, views):
            """``node`` taken through ``views``, copied if the producer
            holds it."""
            key = (node, views)
            if key in memo:
                return memo[key]
            if node not in inside:
                new = node
                for step in views:
                    new = viewed(new, step)
            elif views and _is_connector(node):
                new = behind(node.args[0], (node,) + views)
            elif views and is_data_move(node):
                # A pad the producer's load does is redone on its input,
                # the views after it, as a connector is.  A pad of a value
                # the producer computes is not: the copy would compute on
                # the fill (refused by ``_behind_view_refusal``).
                new = behind(node.args[0], (node,) + views)
            else:
                # A per-tensor quantize or dequantize takes the views onto
                # its input alone: every element reads its scale and tables
                # alike.
                viewed_args = node.all_input_nodes
                if is_per_tensor_qdq(node):
                    viewed_args = [node.args[0]]
                copied = {
                    arg: operand(arg, node, views if arg in viewed_args else ())
                    for arg in node.all_input_nodes
                }
                new = insert(lambda: graph.node_copy(node, copied.get))
                copied_nodes.append(new)
                if views:
                    propagate_shape(new)
                else:
                    self.record.stands_for[new] = node
                    set_node_value(new, node.value)
            memo[key] = new
            return new

        result = behind(value, tuple(path))
        for site in sites:
            site.replace_input_with(end, result)
        # Each copy stands right behind the producer, ahead of the copies
        # made before it, so its place in the program order lies in a gap
        # of its own between the producer and the node that follows it.
        start = self.order[producer.nodes[-1]] + 1.0 / (position + 3)
        gap = 1.0 / ((position + 2) * (position + 3))
        for index, node in enumerate(created):
            self.order[node] = start + (index + 1) * gap / (len(created) + 1)
        copy = _Kernel(copied_nodes)
        for node in copy.nodes:
            self.kernel_of[node] = copy
        return copy, created

    def _remove_duplicate(self, result, end, sites, created):
        """Undo ``_duplicate``: the reader nodes ``sites`` read ``end``
        again in place of the copy's ``result``, and the nodes it
        ``created`` leave the model."""
        for site in sites:
            site.replace_input_with(result, end)
        for node in reversed(created):
            self._erase(node)

    def _erase_unread(self, producer, value, views):
        """Erase the ``views`` of ``value`` the readers read it through
        that nothing reads once they took their copies, then ``producer``
        too when nothing reads ``value``: every reader read it through
        views and took a copy.  A view several readers shared is erased
        once, and the latest first, so a view is unread by the time its
        input is looked at.  A node of ``producer`` a merged reader holds
        (a reader that took the producer's own nodes, reading a stored
        window's source on chip, ``_join_alike``) stays, and so does what
        it reads."""
        for node in sorted(views, key=self.order.__getitem__, reverse=True):
            # A view a reader's kernel took (a data move its load does)
            # leaves that kernel too.
            self._erase(node)
        if value.users:
            return
        for node in reversed(list(producer.nodes)):
            if (
                node in self.order
                and not node.users
                and self.kernel_of.get(node, producer) is producer
            ):
                self._erase(node)

    # ------------------------------------------------------------------
    # The procedure
    # ------------------------------------------------------------------

    def merge_fusion_groups(self):
        """Build each group the backend says its target must build as one
        kernel (``Backend.fusion_groups``: a value the hardware cannot pass
        between its ops through memory), before any merge chosen by cost and
        without pricing: the kernels of the group's ops merged, and its
        views and data moves taken by the merged kernel's loads and stores.
        The group's first node's value never leaves the kernel.

        Raises:
            NotImplementedError: A group cannot be built: one of its ops is
                in no kernel (the control CPU runs it, or it is a flash
                attention), a structural check, the fit or a pass list
                refuses it, or its first node's value is read outside its
                kernel.
        """
        groups = self.tiler.config.backend().fusion_groups(self.model.graph)
        for group in groups:
            names = " + ".join(node.name for node in group.nodes)
            refusal = self._fused_group(group)
            if refusal is not None:
                raise NotImplementedError(
                    f"{names} must share one kernel (the backend's fusion "
                    f"group), and {refusal}"
                )
            self._check_kept_inside(
                group.nodes[0],
                f"{names} must share one kernel (the backend's fusion group)",
            )

    def _fused_group(self, group):
        """Build fusion group ``group`` as one kernel and adopt it; why it
        cannot be, or ``None`` when it was.  A refusal by a check or the
        fit is recorded; nothing is adopted then."""
        moves = [node for node in group.nodes if node not in self.kernel_of]
        for node in moves:
            if not (is_data_move(node) or is_view(node) or _is_connector(node)):
                why = dict(self.record.on_cpu).get(
                    node.name, "it joins no group"
                )
                return f"{node.name} is in no kernel: {why}"
        kernels = list(
            dict.fromkeys(
                self.kernel_of[node]
                for node in group.nodes
                if node in self.kernel_of
            )
        )
        if len(kernels) == 1 and not moves:
            return None
        rejected = len(self.record.rejected)
        not_built = len(self.record.not_built)
        # Each kernel joins through the moves ahead of its first op in the
        # group; the moves behind the last op are taken after.
        position = {node: index for index, node in enumerate(group.nodes)}
        merged = kernels[0]
        for kernel in kernels[1:]:
            first = min(position[n] for n in kernel.nodes if n in position)
            between = [m for m in moves if position[m] < first]
            merged = self._built(merged, kernel, between)
            if merged is None:
                break
        trailing = [] if merged is None else set(moves) - set(merged.nodes)
        if trailing:
            nodes = sorted(
                set(merged.nodes) | trailing, key=self.order.__getitem__
            )
            trial, failure = self._legal_trial(nodes)
            if failure is not None:
                self._record_failure(
                    merged.names, tuple(n.name for n in moves), failure
                )
                merged = None
            else:
                merged = replace(
                    merged,
                    nodes=nodes,
                    trial=trial,
                    result=None,
                    searched=False,
                    refused=None,
                )
        if merged is not None:
            prefetch_tilings(self._prepared([merged]), self.tiler)
            refusal = self._fit_refusal(merged)
            if refusal is not None:
                self.record.rejected.append(
                    (merged.names, tuple(n.name for n in moves), *refusal)
                )
                merged = None
        if merged is None:
            (_, _, check, detail), *_ = (
                self.record.rejected[rejected:]
                + self.record.not_built[not_built:]
            )
            return f"its kernel cannot be built: {check}: {detail}"
        self._adopt(merged)
        return None

    def _check_kept_inside(self, producer, required):
        """Check that only ``producer``'s kernel reads its value: every
        reader is in that kernel, the readers of a view, a data move or a
        connector it holds included.

        Raises:
            NotImplementedError: A node outside the kernel reads the value;
                the message is ``required`` and that node.
        """
        kernel = self.kernel_of[producer]
        pending = list(producer.users)
        while pending:
            user = pending.pop()
            if self.kernel_of.get(user) is not kernel:
                raise NotImplementedError(
                    f"{required}, and {user.name} reads it outside their "
                    "kernel"
                )
            if is_data_move(user) or is_view(user) or _is_connector(user):
                pending.extend(user.users)

    def replay(self, recorded, log):
        """Take each kernel of ``recorded`` (``RecordedKernel``s of a
        decisions file) as it was recorded: its members merged into one
        kernel through the structural checks every merge passes, and its
        tiling pinned.  A kernel that cannot be taken so leaves its ops to
        the search, its reason appended to ``log.fallbacks``.  Members are
        found among the ops before grouping: the copies of moves the loads
        took (``_copied_for``) are none of them."""
        calls = [
            n
            for n in self.model.graph.nodes
            if n.op == "call_function" and n not in self.copied
        ]
        # A member recorded by name alone is found by its node name.
        index = {**member_index(calls), **{n.name: n for n in calls}}
        for record in recorded:
            reason = self._replay_kernel(record, index)
            if reason is not None:
                log.fallbacks.append((record.anchor, reason))

    def _replay_kernel(self, record, index):
        """Take recorded kernel ``record``; why it cannot be taken, or
        ``None`` when it was.  ``index`` finds a member by its ``(scope,
        target, index)`` (``member_index``) or by its node name.

        A recorded cat no kernel holds is taken as ``take_host_cats`` took
        it, through the take's structural checks (``_cat_built``): by the
        kernel's ops reading it, with the connectors on the way, or by the
        kernel computing its pieces.  A member of the graph the kernel
        holds no more once adopted is a take the replay does not restore:
        the kernel, as merged, is left to the search."""
        tiling, reason = recorded_tiling(record)
        if reason is not None:
            return reason
        nodes, cats, host = [], [], []
        unrecorded = set(index.values())
        for member in record.members:
            node = index.get(member)
            if node is None and isinstance(member, str):
                return f"no op {member} in this graph"
            if node is None:
                scope, target, position = member
                if target_name(target) in VIEW_OPS:
                    continue
                return f"no {target} #{position} of {scope} in this graph"
            unrecorded.discard(node)
            if node not in self.kernel_of:
                (cats if node.target is _CAT else host).append(node)
            # A flash attention is searched again: it joins no group.
            elif self.kernel_of[node].attention is None:
                nodes.append(node)
        if not nodes:
            return "none of its members is a kernel op of this graph"
        kernels = list(dict.fromkeys(self.kernel_of[n] for n in nodes))
        for kernel in kernels:
            if kernel in self.pinned:
                return f"{kernel.names[0]} is in another recorded kernel"
            outside = [m.name for m in kernel.members if m not in nodes]
            if outside:
                return (
                    f"{kernel.names[0]} shares a kernel with {outside}, "
                    "which it does not record"
                )
        merged, reason = self._merged_as_recorded(kernels, unrecorded)
        if merged is None:
            return reason
        for cat in cats:
            if self.tiler.config.backend().unit_of(cat).unsupported_dtype:
                return f"no unit takes the dtype of {cat.name}"
            path = [
                connector
                for node, connectors in self._through_connectors(cat)
                if node in merged.nodes
                for connector in connectors
            ]
            merged, failure = self._cat_built(
                cat, merged, list(dict.fromkeys(path))
            )
            if merged is None:
                check, detail, _ = failure
                return f"{cat.name}: {check}: {detail}"
        if tiling is None:
            # Recorded with no tiling: the merged kernel's own search
            # tiles it.
            searched = self.search(merged)
            if searched is None:
                return "tiling: no tiling of the recorded kernel fits"
            tiling = searched.tiling
        try:
            result = price_tiling(merged.trial, self.tiler, tiling)
        except CannotFuse as refusal:
            return f"tiling: no pass list: {refusal}"
        if result is None:
            return "tiling: the recorded tiling does not fit"
        merged.result, merged.searched = result, True
        if merged not in kernels:
            self._adopt(merged)
        # The views and moves the adoption's loads take (``_take_views``)
        # are those the recording's took.
        untaken = [n.name for n in host if self.kernel_of.get(n) is not merged]
        if untaken:
            # Not the kernel recorded: its tiling, merges and takes are the
            # search's.
            merged.searched = False
            return f"{untaken} stay host ops: the replay takes none of them"
        self.pinned[merged] = tiling
        return None

    def _merged_as_recorded(self, kernels, unrecorded):
        """``kernels`` merged one at a time, each with one the merge so far
        reads or is read by, else with one that reads a value it reads,
        through the structural checks of ``merge``, not adopted; ``(None,
        reason)`` when a pair is refused or none is adjacent.  A connector
        among ``unrecorded``, the ops of the graph the recorded kernel does
        not hold, stays outside: the recording left it to the host or to
        a load's copy of it."""
        merged, remaining = kernels[0], list(kernels[1:])
        while remaining:
            kernel, connectors = self._adjacent(merged, remaining)
            if kernel is None:
                names = [k.names[0] for k in remaining]
                return None, f"{names} share no value with the rest"
            connectors = [c for c in connectors if c not in unrecorded]
            rejected = len(self.record.rejected)
            not_built = len(self.record.not_built)
            built = self._built(merged, kernel, connectors)
            if built is None:
                (_, _, check, detail), *_ = (
                    self.record.rejected[rejected:]
                    + self.record.not_built[not_built:]
                )
                return None, f"{check}: {detail}"
            merged = built
            remaining.remove(kernel)
        return merged, None

    def _adjacent(self, merged, remaining):
        """The first of ``remaining`` that reads ``merged`` or that
        ``merged`` reads, else the first that reads a value ``merged``
        reads, with the connectors between them (``_connectors_between``);
        ``(None, None)`` when none is adjacent."""
        for shared in (False, True):
            for kernel in remaining:
                connectors = self._connectors_between(merged, kernel, shared)
                if connectors is not None:
                    return kernel, connectors
        return None, None

    def _connectors_between(self, merged, kernel, shared):
        """The connectors through which ``kernel`` reads ``merged`` (a
        kernel, adopted or not) or ``merged`` reads ``kernel``, or with
        ``shared`` through which both read one value; ``None`` when that
        does not hold."""
        inside = set(merged.nodes)
        if not shared:
            for node in merged.nodes:
                for reader, path in self._reading_kernels(node).items():
                    if reader is kernel:
                        return path
            for node in kernel.nodes:
                for reader, path in self._reading_kernels(node).items():
                    if set(reader.nodes) <= inside:
                        return path
            return None
        for node in self.model.graph.nodes:
            readers = self._reading_kernels(node)
            mine = [p for r, p in readers.items() if set(r.nodes) <= inside]
            if mine and kernel in readers:
                return mine[0] + readers[kernel]
        return None

    def _pinned_result(self, node, tiling):
        """The ``TileResult`` of committed kernel ``node`` under its pinned
        ``tiling`` (``price_tiling``).

        Raises:
            RuntimeError: The tiling the kernel's trial took does not fit
                the committed kernel.
        """
        result = price_tiling(node, self.tiler, tiling)
        if result is None:
            raise RuntimeError(
                f"{node.name}: its recorded tiling fit its trial but does "
                "not fit the committed kernel"
            )
        return result

    def merge_while_possible(self):
        """Take merges, largest DRAM saving first, until none passes; in
        benchmark mode a kernel that may join several is given the merge
        ``pick`` chooses (``_merge_priced_best``).  A candidate that failed
        is tried again once one of its kernels changed, because it is then
        another candidate.

        In benchmark mode a kernel that may be copied into its readers
        (``_copy_candidates``) has that copy priced as one more option
        wherever a merge near it or its readers is chosen
        (``_merge_priced_best``): the copy and the merges that would end it
        compete under one rule.

        With merges unpriced such a kernel merges into none of its readers
        while its copy is undecided: its other merges, its readers' merges
        with each other and its own producer joining it run as any.  Only
        when no merge passes is it copied into its readers
        (``_copy_into_readers``); a refused copy leaves it free to merge
        into one reader."""
        while self._merge_once() or self._rejoin_copies():
            pass

    def _merge_once(self):
        """Take the first merge or copy, in ``merge_while_possible``'s
        order, that passes; returns whether one was taken, or with merges
        unpriced a copy was decided."""
        copies = self._copy_candidates()
        candidates = self.candidates()
        if not self.benchmark:
            held = {
                (producer, reader)
                for producer, _, readers in copies
                for reader in readers
            }
            candidates = [
                candidate
                for candidate in candidates
                if not any(
                    (first, second) in held
                    for first in candidate[1]
                    for second in candidate[1]
                )
            ]
        alive = set(self.kernels)
        for _, kernels, connectors in candidates:
            if not set(kernels) <= alive:
                continue
            if self.benchmark:
                taken = self._merge_priced_best(kernels, candidates, copies)
            else:
                taken = self.merge(kernels, connectors)
            if taken is not None:
                return True
        if self.benchmark:
            # A copy no merge candidate reaches is priced from its
            # producer.
            return any(
                self._merge_priced_best((producer,), candidates, copies)
                is not None
                for producer, _, readers in copies
                if _copy_key(producer, readers) not in self.refused
            )
        if not copies:
            return False
        # Taken, the copies changed the kernels; refused, they released
        # the producer, whose merges into its readers come back.
        self._copy_into_readers(*copies[0])
        return True

    def _rejoin_copies(self):
        """Merge two kernels that each hold a copy of one pointwise
        producer (``copy_origins``) into one kernel that computes it once.

        Two copies read the producer's value through views that keep its
        element order, so each is the other reshaped: the readers of one
        read the other reshaped instead, that copy goes, and the two kernels
        merge by the checks and the merge rule of any merge
        (``_rejoined``).  Tried when no other merge passes; a refused pair
        is tried again once one of its kernels changed.

        Returns:
            Whether a pair merged.
        """
        tried = True
        while tried:
            tried = False
            for kept, dropped in self._copy_pairs():
                adopted = self._rejoined(kept, dropped)
                if adopted:
                    return True
                if adopted is not None:
                    # A refused pair puts back the copy it erased as new
                    # nodes, so the pairs are listed again.
                    tried = True
                    break
        return False

    def _copy_pairs(self):
        """Each ordered pair of copy results of one value
        (``copy_origins``) that kernels still hold."""
        by_origin = {}
        for result, origin in list(self.copy_origins.items()):
            if self.kernel_of.get(result) is None:
                del self.copy_origins[result]
                continue
            by_origin.setdefault(origin, []).append(result)
        return [
            (kept, dropped)
            for results in by_origin.values()
            for kept in results
            for dropped in results
            if kept is not dropped
        ]

    def _rejoined(self, kept, dropped):
        """Have the readers of copy result ``dropped`` read ``kept``, another
        copy of the same value, reshaped; erase the copy nothing
        reads then, and merge the kernel holding ``kept`` with the one
        holding the readers (``_merged``).  Refused, the model is put back
        as it was.  Returns whether the merge was adopted, or ``None`` when
        the pair is not one to try."""
        first, second = self.kernel_of[kept], self.kernel_of[dropped]
        if (
            first is second
            or (first, second, "rejoin") in self.refused
            or first in self.pinned
            or second in self.pinned
            or kept.value.numel() != dropped.value.numel()
            or kept.value.dtype != dropped.value.dtype
            or any(self.kernel_of.get(u) is not second for u in dropped.users)
        ):
            return None
        graph = self.model.graph
        position = {node: index for index, node in enumerate(graph.nodes)}
        if any(position[user] < position[kept] for user in dropped.users):
            return None
        before = list(second.nodes)
        with graph.inserting_after(kept):
            view = graph.call_function(
                _RESHAPE, (kept, list(dropped.value.shape))
            )
        view.meta["dtype"] = dropped.meta.get("dtype")
        propagate_shape(view)
        self.order[view] = (self.order[kept] + self.order[view.next]) / 2
        dropped.replace_all_uses_with(view)
        erased = self._erase_dead_copy(dropped, second)
        connectors = self._connectors_of_pair(first, second)
        merged = self._merged((first, second), (connectors,))
        if merged is not None:
            self._adopt(merged)
            return True
        remap = {}
        for record in reversed(erased):
            remap[record["node"]] = self._recreate(record, remap)
        view.replace_all_uses_with(remap[dropped])
        self._erase(view)
        second.nodes = [remap.get(node, node) for node in before]
        for node in second.nodes:
            self.kernel_of[node] = second
        self.copy_origins[remap[dropped]] = self.copy_origins.pop(dropped)
        self.refused.add((first, second, "rejoin"))
        return False

    def _connectors_of_pair(self, first, second):
        """Every connector through which one of ``first`` and ``second``
        reads the other (``_reading_kernels``), in program order."""
        found = {}
        for one, other in ((first, second), (second, first)):
            for node in one.nodes:
                path = self._reading_kernels(node).get(other)
                if path:
                    found.update(dict.fromkeys(path))
        return tuple(sorted(found, key=self.order.__getitem__))

    def _erase_dead_copy(self, result, kernel):
        """Erase copy ``result``, which nothing reads, and what fed only
        it: its nodes in ``kernel`` and the views and moves no kernel holds
        that ``_duplicate`` made for its operands.  Returns the records
        (``_erased_record``) in the order erased."""
        erased, stack = [], [result]
        while stack:
            node = stack.pop()
            if node.users or node not in self.order:
                continue
            owner = self.kernel_of.get(node)
            outside_move = owner is None and _is_load_chain_node(node)
            if owner is not kernel and not outside_move:
                continue
            erased.append(self._erased_record(node))
            stack += node.all_input_nodes
            self._erase(node)
        return erased

    def take_host_cats(self):
        """Have a kernel reading each ``cat`` no kernel holds take it, so
        the kernel loads the cat's pieces into its buffer by DMA and no
        host op joins them (``Planner._load_outside_pieces``); else the
        kernel computing all its pieces, which then stores each piece to
        its run of the cat (``split_at_cat``).

        A cat several kernels read is first offered to all of them, each
        loading the pieces into a copy of its own (``_take_cat_copies``).
        Else the readers are tried in program order, the first whose kernel
        with the cat passes the structural checks and has a tiling taking
        it, then the pieces' kernel (``_pieces_kernel``); each refusal is
        recorded.  A cat none of them takes, or whose dtype no unit takes
        (``OpUnit.unsupported_dtype``), stays a host op.

        Returns:
            Whether a kernel took a cat.
        """
        self.cats_offered = True
        taken = False
        cats = [
            node
            for node in self.model.graph.nodes
            if node.op == "call_function"
            and node.target is _CAT
            and node not in self.kernel_of
        ]
        for cat in cats:
            if self._take_cat_copies(cat) or any(
                self._take_cat(cat, *taker) for taker in self._cat_offers(cat)
            ):
                taken = True
        return taken

    def _cat_offers(self, cat):
        """``(kernel, connectors)`` of each kernel ``take_host_cats``
        offers ``cat``, in its order: the readers (``_cat_takers``), then
        the pieces' kernel (``_pieces_kernel``)."""
        offers = [
            (self.kernel_of[node], path) for node, path in self._cat_takers(cat)
        ]
        producer = self._pieces_kernel(cat)
        if producer is not None:
            offers.append((producer, []))
        return offers

    def _pieces_kernel(self, cat):
        """The kernel that computes every piece of ``cat``, neither pinned
        nor a flash attention, when no unit's dtype rule refuses the cat;
        ``None`` otherwise."""
        if self.tiler.config.backend().unit_of(cat).unsupported_dtype:
            return None
        makers = {self.kernel_of.get(piece) for piece in cat.args[0]}
        if len(makers) != 1:
            return None
        (kernel,) = makers
        if kernel is None or kernel in self.pinned:
            return None
        return kernel if kernel.attention is None else None

    def _cat_takers(self, cat):
        """``(kernel node, connectors)`` of each reader ``take_host_cats``
        offers ``cat``, a cat no kernel holds, in program order: a kernel
        reading it through connectors, neither pinned nor a flash
        attention; none when no unit takes its dtype
        (``OpUnit.unsupported_dtype``)."""
        if self.tiler.config.backend().unit_of(cat).unsupported_dtype:
            return []
        readers = sorted(
            self._through_connectors(cat),
            key=lambda found: self.order[found[0]],
        )
        return [
            (node, path)
            for node, path in readers
            if self.kernel_of[node] not in self.pinned
            and self.kernel_of[node].attention is None
        ]

    def take_stored_moves(self):
        """Have each kernel take the data moves behind a value it computes
        that no kernel holds, so its store writes each tile where the moved
        value holds it and no host op copies the value (fusion README,
        Layout ops, Stores), on a target whose store moves data
        (``moving_stores``): of each chain of views, slices and permutes
        from the value (``_stored_moves``), the longest part that ends at a
        slice or a permute and that the kernel keeps, alike chains (one
        move read twice, as a cache write and an output) taken together.
        The chains are what the consumers left on the host: a kernel
        reading a move takes it in its load first (``take_views``), so a
        chain here is read only by writes into a buffer, the program's
        output, host ops or kernels whose loads refused it.  A part a cat
        reads that ``take_host_cats`` has yet to offer to a kernel is left
        to that cat's reader (``_read_by_unoffered_cat``).  Run after the
        loads take their moves, so the merges price each kernel with its
        store, and again after the merges and the cat round, for the
        kernels they made and the chains they left.

        A view of the part that a node outside it also reads is copied for
        the kernel (``_own_views``), so that reader keeps it.  Another
        kernel whose load does the same moves on the same value
        (``_shared_loads``) then reads the stored moved value instead, as it
        is, so the value is stored once (``_take_shared``).  A part is
        settled as a load's moves are (``_settle_views``, or with such
        readers ``_take_shared``): given back when the kernel has no pass
        list or no fitting tiling with it, or the take rule prefers the
        kernels without it plus the host copies, the copies then joining
        their originals again, and the next shorter part is tried.  A flash
        attention's kernel and a pinned one take none."""
        if not self.tiler.model.moving_stores:
            return
        for kernel in self.kernels:
            if kernel in self.pinned or kernel.attention is not None:
                continue
            tried = set()
            while True:
                # A chain is known by its value and its moves, as a refused
                # take may make its nodes again.
                pending = [
                    chains
                    for chains in self._stored_moves(kernel)
                    if _chain_key(chains[0]) not in tried
                ]
                if not pending:
                    break
                chains = pending[0]
                tried.update(_chain_key(chain) for chain in chains)
                ends = [i for i, n in enumerate(chains[0]) if is_data_move(n)]
                # What other loads move alike is stored once for all: a longer
                # part of this chain alone would be a second store.
                ends.sort(
                    key=lambda i: bool(
                        self._shared_loads(kernel, chains[0][: i + 1])
                    )
                )
                for end in reversed(ends):
                    if any(self._read_by_unoffered_cat(c[end]) for c in chains):
                        continue
                    part = list(
                        dict.fromkeys(
                            n for chain in chains for n in chain[: end + 1]
                        )
                    )
                    sharers = self._shared_loads(kernel, chains[0][: end + 1])
                    part, copies = self._own_views(part)
                    remade = {}
                    if sharers:
                        taken, remade = self._take_shared(
                            kernel, part, chains[0][end], sharers
                        )
                    else:
                        taken = self._take(kernel, part)
                        if taken:
                            taken = kernel in self._settle_views([kernel])
                    if taken:
                        break
                    for original, copy in reversed(copies):
                        self._join_copy(copy, remade.get(original, original))
                    # A refused shared take makes the readers' chain nodes
                    # again: the shorter parts are cut from the new ones.
                    chains = [[remade.get(n, n) for n in c] for c in chains]

    def store_loaded_windows(self):
        """Have each kernel store only the windows of its values its
        readers' loads read (``_store_loaded_windows``), once the merges
        are made: a window stored before them would price a merged kernel
        reading it in a pass of its own, refusing a merge the whole value
        allows.  A flash attention's kernel and a pinned one take none."""
        for kernel in list(self.kernels):
            if kernel in self.pinned or kernel.attention is not None:
                continue
            self._store_loaded_windows(kernel)

    def _store_loaded_windows(self, kernel):
        """Have ``kernel`` store only the windows of a value it computes that
        its readers' loads read: for each value whose every reader outside
        the kernel is a slice that another kernel's load took, the kernel
        takes into its store, per group of alike loads, the chain of slices
        that load does (``_loaded_slices``: a slice of a slice cuts the
        window further), all groups together, and those loads read the
        stored windows as they are (``_take_shared``), the rest of the
        value staying on chip.  Kept as ``_take_shared`` keeps it."""
        for value in list(kernel.nodes):
            if value not in kernel.nodes:
                continue
            outside = [u for u in value.users if u not in kernel.nodes]
            if not outside or not all(
                u.target is _SLICE
                and self.kernel_of.get(u) not in (None, kernel)
                for u in outside
            ):
                continue
            groups = {}
            for user in outside:
                chain = self._loaded_slices(user)
                key = tuple(_address_key(n, lambda a: a) for n in chain[1:])
                groups.setdefault((_address_key(user, lambda a: a), key), [])
                groups[(_address_key(user, lambda a: a), key)].append(chain)
            part, ends, sharers, covered = [], {}, [], True
            windows = []
            for chains in groups.values():
                window, stored = self._stored_window(value, chains[0])
                windows.append((window, stored))
                part += [*window, stored]
                found = self._shared_loads(kernel, window)
                covered &= {chain[-1] for _, chain in found} == {
                    chain[-1] for chain in chains
                }
                sharers += found
                ends.update((chain[-1], stored) for _, chain in found)
            taken = False
            if covered:
                # A refusal leaves the windows to the readers' loads, as
                # before: no host op copies them.
                taken, _ = self._take_shared(
                    kernel, part, ends, sharers, on_host=False
                )
            if not taken:
                for window, stored in windows:
                    self.stored_windows.discard(stored)
                    self._erase(stored)
                    for node in reversed(window):
                        self._erase(node)

    def _loaded_slices(self, first):
        """The chain of slices a load does from ``first``, a slice it took:
        ``first`` and each next slice, its one reader, the same kernel
        holds."""
        chain = [first]
        holder = self.kernel_of.get(first)
        while len(chain[-1].users) == 1:
            (user,) = chain[-1].users
            if (
                user.target is not _SLICE
                or self.kernel_of.get(user) is not holder
            ):
                break
            chain.append(user)
        return chain

    def _stored_window(self, value, chain):
        """A copy of ``chain``, slices of ``value`` a load does, right
        behind ``value``, and a contiguous view of its last slice, which
        the kernel computing ``value`` stores and the loads read as a
        tensor of its own (``stored_windows``).  Returns ``(window,
        stored)``: the copied slices and the view."""
        graph = self.model.graph
        remap, window, anchor = {}, [], value
        for node in chain:
            with graph.inserting_after(anchor):
                copy = graph.node_copy(node, lambda a: remap.get(a, a))
            copy.meta = dict(node.meta)
            set_node_value(copy, node.value)
            remap[node], anchor = copy, copy
            window.append(copy)
        with graph.inserting_after(anchor):
            stored = graph.call_function(
                _CLONE,
                (anchor,),
                {"memory_format": torch.contiguous_format},
            )
        stored.meta = dict(anchor.meta)
        set_node_value(stored, anchor.value.contiguous())
        made = [*window, stored]
        low, high = self.order[value], self.order[stored.next]
        for index, node in enumerate(made, 1):
            self.order[node] = low + index * (high - low) / (len(made) + 1)
        self.stored_windows.add(stored)
        return window, stored

    def _stored_moves(self, kernel):
        """The chains no kernel holds behind the values ``kernel``
        computes: views, slices and permutes from a reader of such a value,
        each read by the next, holding a slice or a permute that moves
        elements (``is_data_move``).  A chain goes on past a node only to
        one of its readers: the only one, or any of a view's, which
        ``_own_views`` copies for the chain.

        Returns:
            The chains, each a list, its first node first, in lists of
            alike chains: the same moves of one value, node by node
            (``_chain_key``).
        """

        def holds(node):
            return node not in self.kernel_of and (
                op_name(node) == "permute" or is_view(node) or is_window(node)
            )

        chains = []
        pending = [[user] for node in kernel.nodes for user in node.users]
        while pending:
            chain = pending.pop()
            if not holds(chain[-1]):
                chain.pop()
            elif (
                len(chain[-1].users) == 1
                or is_view(chain[-1])
                or is_window(chain[-1])
            ):
                onward = [chain + [user] for user in chain[-1].users]
                if any(holds(path[-1]) for path in onward):
                    pending += onward
                    continue
            if any(map(is_data_move, chain)):
                chains.append(chain)
        alike = {}
        for chain in chains:
            alike.setdefault(_chain_key(chain), []).append(chain)
        return list(alike.values())

    def _read_by_unoffered_cat(self, value):
        """Whether a cat no kernel holds reads ``value``, through the views
        and data moves of it no kernel holds, before ``take_host_cats`` has
        offered it to a kernel that may take it (``_cat_takers``)."""
        if self.cats_offered:
            return False
        pending = list(value.users)
        while pending:
            reader = pending.pop()
            if reader in self.kernel_of:
                continue
            if reader.op == "call_function" and reader.target is _CAT:
                if self._cat_takers(reader):
                    return True
            elif is_view(reader) or is_data_move(reader):
                pending += list(reader.users)
        return False

    def _shared_loads(self, kernel, template):
        """The loads of kernels other than ``kernel`` that do the moves of
        ``template`` on the same value, node by node alike
        (``_address_key``): chains of nodes alike ``template``'s, the views
        among them no kernel holds (a load takes its chain from its first
        move, so a view ahead of it stays a host view), the last held by
        the reader kernel.

        Returns:
            ``(reader kernel, chain)`` per such load.
        """
        value = template[0].args[0]
        place = {n: index for index, n in enumerate(template)}
        keys = [_address_key(n, lambda a: place.get(a, a)) for n in template]
        found = []

        def walk(node, chain, reader):
            own = {n: index for index, n in enumerate(chain)}
            if _address_key(node, lambda a: own.get(a, a)) != keys[len(chain)]:
                return
            holder = self.kernel_of.get(node)
            if holder is None:
                if not is_view(node):
                    return
            elif holder is kernel or reader not in (None, holder):
                return
            else:
                reader = holder
            chain = chain + [node]
            if len(chain) == len(keys):
                if holder is not None:
                    found.append((reader, chain))
                return
            for user in node.users:
                walk(user, chain, reader)

        for first in value.users:
            walk(first, [], None)
        return found

    def _take_shared(self, kernel, part, end, sharers, on_host=True):
        """Have ``kernel`` take ``part`` into its store and the kernels of
        ``sharers`` (``_shared_loads``) read its moved value ``end`` as it
        is, in place of their loads' own copy of the moves, so the value is
        stored once, moved.  ``end`` may map each sharer chain's last node
        to the stored value it reads instead, for several values taken
        together (``_store_loaded_windows``).  Kept when ``kernel`` and
        every reader have a pass list and a fitting tiling so, and the take
        rule keeps them against the kernels before, with ``part`` copied on
        the host when ``on_host`` (``part`` made for the take, which a
        refusal erases, is copied by no one); otherwise everything is put
        back and the refusal recorded.

        Returns:
            ``(kept, remade)``: whether it was kept, and each node of the
            readers' chains that was erased and made again on a refusal
            (``_recreate``) -> its new node.
        """
        # The sharers' chains' readers read ``end`` in their place: the nodes
        # of the part standing after the first of those readers move right
        # ahead of it, so each node still stands after what it reads.  Each
        # part node reads the one before it and what its alike node in every
        # sharer's chain reads, which stands ahead of those readers.
        rewired = [user for _, chain in sharers for user in chain[-1].users]
        first = min(rewired)
        late = [node for node in part if node > first]
        before = first.prev
        low, high = self.order[before], self.order[first]
        for index, node in enumerate(late, 1):
            first.prepend(node)
            self.order[node] = low + index * (high - low) / (len(late) + 1)
        moved, erased, state, restarted = [], [], {}, []
        for reader, chain in sharers:
            state.setdefault(
                reader,
                (
                    list(reader.nodes),
                    reader.trial,
                    reader.result,
                    reader.searched,
                    reader.refused,
                ),
            )
            took = any(node in self.load_moves_taken for node in chain)
            stored = end[chain[-1]] if isinstance(end, dict) else end
            for user in list(chain[-1].users):
                user.replace_input_with(chain[-1], stored)
                moved.append((user, chain[-1], stored))
                # The moves the reader's load still does start at ``user``,
                # so a merge can give them back (``_held_takes``).
                if (
                    took
                    and self.kernel_of.get(user) is reader
                    and _is_load_chain_node(user)
                ):
                    self.load_moves_taken.add(user)
                    restarted.append(user)
            # The chain's nodes no one reads now go, so that the producer's
            # value has no reader left but the stored chain.
            for node in reversed(chain):
                if node.users:
                    break
                erased.append(self._erased_record(node))
                self._erase(node)

        remap = {}

        def put_back():
            self.load_moves_taken.difference_update(restarted)
            for record in reversed(erased):
                remap[record["node"]] = self._recreate(record, remap)
            for user, original, stored in moved:
                user.replace_input_with(stored, remap.get(original, original))
            for reader, before_state in state.items():
                nodes, trial, result, searched, refused = before_state
                nodes = [remap.get(node, node) for node in nodes]
                reader.nodes, reader.trial = nodes, remap.get(trial, trial)
                reader.result, reader.searched = result, searched
                reader.refused = refused
                for node in nodes:
                    self.kernel_of[node] = reader

        readers = list(state)
        before = [
            _Kernel(
                nodes,
                trial=trial,
                result=result,
                searched=searched,
                refused=refused,
            )
            for nodes, trial, result, searched, refused in state.values()
        ]
        failure = None
        for reader in readers:
            if len(reader.nodes) == 1:
                trial = reader.nodes[0]
            else:
                trial, failure = self._legal_trial(reader.nodes)
                if failure is not None:
                    break
            reader.trial, reader.result = trial, None
            reader.searched, reader.refused = False, None
        if failure is not None or not self._take(kernel, part):
            if failure is not None:
                self._record_failure(
                    readers[0].names, tuple(n.name for n in part), failure
                )
            put_back()
            return False, remap
        (nodes, trial, result, searched, refused), _ = kernel.without_views
        producer = _Kernel(
            nodes,
            trial=trial,
            result=result,
            searched=searched,
            refused=refused,
        )
        kernel.without_views = None
        prefetch_tilings(
            self._prepared([kernel, producer, *readers, *before]), self.tiler
        )
        refusal = self._shared_refusal(
            [kernel, *readers], [producer, *before], part if on_host else []
        )
        if refusal is None:
            self._join_alike(kernel)
            return True, {}
        for node in part:
            self.kernel_of.pop(node, None)
        kernel.nodes, kernel.trial = producer.nodes, producer.trial
        kernel.result, kernel.searched = producer.result, producer.searched
        kernel.refused = producer.refused
        put_back()
        names = tuple(node.name for node in part)
        self.record.rejected.append((kernel.names, names, *refusal))
        return False, remap

    def _erased_record(self, node):
        """What ``_recreate`` needs to make ``node`` again once erased: its
        op, operands, meta, value, place in the program order, and the
        grouping's records of it."""
        return {
            "node": node,
            "target": node.target,
            "args": node.args,
            "kwargs": node.kwargs,
            "meta": dict(node.meta),
            "value": node.value,
            "order": self.order[node],
            "taken": node in self.load_moves_taken,
            "copy_of": self.copied.get(node),
            # A repeat is part of the load: alike repeats of two copies met
            # in one kernel are one load (``_join_alike``), as moves are.
            "reader_copy": node in self.reader_copies
            and not _is_load_chain_node(node),
        }

    def _recreate(self, record, remap):
        """Make the node ``record`` (``_erased_record``) describes again,
        its operands read through ``remap`` (the nodes made again so far),
        at its place in the program order, and restore the grouping's records
        of it.  Returns the new node."""
        args, kwargs = torch.fx.map_arg(
            (record["args"], record["kwargs"]), lambda a: remap.get(a, a)
        )
        numbered = [n for n in self.model.graph.nodes if n in self.order]
        ahead = max(
            (n for n in numbered if self.order[n] < record["order"]),
            key=self.order.__getitem__,
        )
        with self.model.graph.inserting_after(ahead):
            node = self.model.graph.call_function(
                record["target"], args, kwargs
            )
        node.meta = record["meta"]
        set_node_value(node, record["value"])
        self.order[node] = record["order"]
        if record["taken"]:
            self.load_moves_taken.add(node)
        if record["copy_of"] is not None:
            self.copied[node] = record["copy_of"]
        if record["reader_copy"]:
            self.reader_copies.add(node)
        return node

    def _shared_refusal(self, after, before, part):
        """Why the kernels ``after``, which store a moved value once and
        read it as it is, do not replace the kernels ``before`` with
        ``part``, the moves a refusal leaves on the host, as ``(check,
        detail)``; ``None`` when they do.  The take rule
        (``_take_refusal``) over the kernels together."""
        for kernel in after:
            unfit = self._fit_refusal(kernel)
            if unfit is not None:
                return unfit
        if any(self.search(kernel) is None for kernel in before):
            return None
        taken = _summed_cost([kernel.result.cost for kernel in after])
        apart = _summed_cost(
            [kernel.result.cost for kernel in before]
            + [self._host_copy_cost(part)]
        )
        if self.benchmark:
            return self._merge_rule(taken, apart, None)
        if taken.dram_bytes <= apart.dram_bytes:
            return None
        return (
            "DRAM",
            f"taken, it moves {taken.dram_bytes:.0f} DRAM bytes, more than "
            f"the {apart.dram_bytes:.0f} it and the host ops move apart "
            "(decided: owner, unpriced merges by DRAM)",
        )

    def _own_views(self, part):
        """``part``, a chain of views, slices and permutes a kernel takes
        behind its value, with each view or slice that the part and a node
        outside it both read copied for it: the copy stands right behind
        its original, and the nodes of the part read the copy.

        Returns:
            ``(part, copies)``: the kernel's part, and ``(original, copy)``
            per view or slice copied.
        """
        inside = set(part)
        graph = self.model.graph
        remap, copies = {}, []
        for node in part:
            # The part's end is read outside alone: its readers read what
            # the kernel stores.
            users = set(node.users)
            if (
                not (is_view(node) or is_window(node))
                or users <= inside
                or not users & inside
            ):
                continue
            with graph.inserting_after(node):
                copy = graph.node_copy(node, lambda arg: remap.get(arg, arg))
            copy.meta = dict(node.meta)
            set_node_value(copy, node.value)
            following = copy.next
            self.order[copy] = (self.order[node] + self.order[following]) / 2
            self.copied[copy] = node
            remap[node] = copy
            copies.append((node, copy))
            for user in list(node.users):
                if user in inside:
                    user.replace_input_with(node, copy)
        return [remap.get(node, node) for node in part], copies

    def _take_cat(self, cat, reader, path):
        """Try to have ``reader``, a kernel reading ``cat`` through the
        connectors ``path`` or computing its pieces (``path`` empty), take
        the cat and them; returns whether it did, the refusal recorded
        otherwise."""
        kernel, failure = self._cat_taken(cat, reader, path)
        if failure is not None:
            self._record_failure((cat.name,), reader.names, failure)
            return False
        self._adopt(kernel)
        return True

    def _take_cat_copies(self, cat):
        """Try to have each kernel reading ``cat`` take a copy of it of its
        own, so every reader loads the pieces into its own buffer and no
        host op joins them; returns whether they did, the refusal recorded
        otherwise.  A cat is no op, so a copy costs no compute: each reader
        loads the pieces in place of the joined value.

        Offered when two or more kernels read the cat and each node
        reading it belongs to the connectors of one kernel alone.  Each
        reader with its copy must pass ``_cat_taken``, and all of them
        together are ruled as one merge against the readers apart and the
        host copies of the cat and their connectors (``_take_refusal``'s
        rule over the sum).  A refusal takes the copies out again, and the
        readers are then offered the cat one by one.
        """
        sites, paths = {}, {}
        for node, path in self._cat_takers(cat):
            kernel = self.kernel_of[node]
            site = path[0] if path else node
            if sites.setdefault(site, kernel) is not kernel:
                return False
            paths.setdefault(kernel, []).extend(path)
        if len(paths) < 2 or set(sites) != set(cat.users):
            return False
        graph = self.model.graph
        readers = list(paths)
        cats, made = {readers[0]: cat}, []
        for reader in readers[1:]:
            with graph.inserting_after(cat):
                copy = graph.node_copy(cat)
            copy.meta = dict(cat.meta)
            set_node_value(copy, cat.value)
            self.order[copy] = (self.order[cat] + self.order[copy.next]) / 2
            self.record.stands_for[copy] = cat
            made.append(copy)
            cats[reader] = copy
            for site, owner in sites.items():
                if owner is reader:
                    site.replace_input_with(cat, copy)
        taken, failure = [], None
        for reader in readers:
            path = list(dict.fromkeys(paths[reader]))
            kernel, failure = self._cat_taken(cats[reader], reader, path)
            if failure is not None:
                break
            taken.append(kernel)
        if failure is None:
            failure = self._copies_refusal(cat, readers, taken, paths)
        if failure is not None:
            for site in sites:
                for copy in made:
                    site.replace_input_with(copy, cat)
            for copy in reversed(made):
                self.record.stands_for.pop(copy, None)
                self._erase(copy)
            self._record_failure((cat.name,), _COPY_SIDE, failure)
            return False
        for kernel in taken:
            self._adopt(kernel)
        return True

    def _copies_refusal(self, cat, readers, taken, paths):
        """Why the kernels ``taken``, each of ``readers`` with its copy of
        ``cat`` and its connectors ``paths`` taken, do not stay, as
        ``(check, detail, not_built)``; ``None`` when they do.  They are
        ruled as one take (``_take_refusal``): against the readers apart,
        charged the host copies of the cat and of the connectors they did
        not hold."""
        if any(self.search(reader) is None for reader in readers):
            return None
        host = [cat] + [
            node
            for reader in readers
            for node in dict.fromkeys(paths[reader])
            if node not in reader.nodes
        ]
        merged = _summed_cost([kernel.result.cost for kernel in taken])
        apart = _summed_cost(
            [reader.result.cost for reader in readers]
            + [self._host_copy_cost(host)]
        )
        if self.benchmark:
            refusal = self._merge_rule(merged, apart, None)
            return None if refusal is None else (*refusal, False)
        if merged.dram_bytes <= apart.dram_bytes:
            return None
        return (
            "DRAM",
            f"taken, they move {merged.dram_bytes:.0f} DRAM bytes, more than "
            f"the {apart.dram_bytes:.0f} the readers and the host ops move "
            "apart (decided: owner, unpriced merges by DRAM)",
            False,
        )

    def _cat_taken(self, cat, reader, path):
        """``reader`` with ``cat`` and the connectors ``path`` taken
        (``_take_cat``), neither adopted nor recorded.

        Returns:
            ``(kernel, None)``, or ``(None, failure)`` with the
            ``(check, detail, not_built)`` of the check (``_cat_built``) or
            the take rule (``_take_refusal``) that refuses the take.
        """
        kernel, failure = self._cat_built(cat, reader, path)
        if failure is not None:
            return None, failure
        # Apart, the connectors the reader already holds are its load's
        # moves, no host copies.
        held = set(reader.nodes)
        taken = [node for node in [cat, *path] if node not in held]
        refusal = self._take_refusal(kernel, [reader], taken)
        if refusal is not None:
            return None, (*refusal, False)
        return kernel, None

    def _cat_built(self, cat, reader, path):
        """``reader``, a kernel reading ``cat`` through the connectors
        ``path`` or computing its pieces (``path`` empty), with them taken
        when the structural checks of a take pass, not ruled.

        Returns:
            ``(kernel, None)``, or ``(None, failure)`` with the
            ``(check, detail, not_built)`` of the check that refuses it.
        """
        nodes = set(reader.nodes) | {cat} | set(path)
        nodes = sorted(
            nodes | set(self._getitems(nodes)), key=self.order.__getitem__
        )
        cycle = self._closes_cycle(nodes)
        if cycle is not None:
            return None, ("cycle", cycle, False)
        # The cat is the reader's prologue, ruled as a kernel of its own.
        membership = self._membership(_Kernel([cat], trial=cat), reader, nodes)
        if membership is not None:
            return None, ("membership", membership, False)
        trial, failure = self._legal_trial(nodes)
        if failure is not None:
            return None, failure
        return _Kernel(nodes, trial=trial), None

    def _prepared(self, kernels):
        """``(node, op model)`` of each kernel that has a pass list, for
        the parallel matrix searches."""
        prepared = []
        for kernel in kernels:
            # The attention search maps its own products side by side.
            if kernel.searched or kernel.attention is not None:
                continue
            try:
                prepared.append(
                    (kernel.trial, self.tiler.model.prepare(kernel.trial))
                )
            except CannotFuse:
                continue
        return prepared

    def commit(self):
        """Rewrite the model: each merged kernel becomes one
        ``call_module`` where its last member stood, and every kernel is
        stamped with its ``TileResult``.

        Raises:
            RuntimeError: A kernel no tiling of which fits the scratchpad.
        """
        model = self.model
        # Search side by side the kernels not searched yet: a kernel
        # given views since its search and, when merges are not priced,
        # every kernel no merge tried.
        prefetch_tilings(self._prepared(self.kernels), self.tiler)
        self._return_moves_read_past_writes(self.kernels)
        self._join_untaken_copies()
        # A CSR's consumer is tiled before its producer, which is cut to
        # it.
        produces = lambda k: any(n.target is _OUTLIER_QUANTIZE for n in k.nodes)
        # A CSR's further consumers are linked before any is committed.
        for kernel in self.kernels:
            self._link_csr_consumers(kernel)
        committed = {}
        # The kernels the normalizer's moved-out ops make join the queue.
        queue = sorted(self.kernels, key=produces)
        while queue:
            kernel = queue.pop(0)
            self._link_csr_consumers(kernel)
            # Read before the rewrite erases the nodes: a cast is told
            # from its operand's dtype, which an erased node no longer
            # names.
            members = [n.name for n in kernel.members]
            node = kernel.trial
            if len(kernel.nodes) > 1:
                # Alike nodes are one, as the kernel's trial holds them
                # (``_trial``): a path that left two (a reader that took a
                # producer's nodes beside its copies of them) would build
                # another group than the one priced.
                self._join_alike(kernel)
                # A multi-output op's picks join its group, as a merge
                # takes them: the group returns each picked tensor, so a
                # result normalization reshapes is restored by a new view,
                # never by a pick of the graph taking another shape.
                nodes = sorted(
                    set(kernel.nodes) | set(self._getitems(kernel.nodes)),
                    key=self.order.__getitem__,
                )
                self._read_input_views_outside(nodes)
                self._read_result_views_outside(nodes)
                before = set(model.graph.nodes)
                results = self._results(nodes)
                readers = _readers_outside(results, nodes)
                node = create_and_insert_subgraph(
                    nodes,
                    model,
                    normalization=_normalization_of(kernel.trial),
                    results=results,
                )
                _record_stand_ins(readers, set(results), self.record.stands_for)
                # The call stands where the group's last node stood, so a
                # node placed beside it later is numbered off its place.
                self.order[node] = self.order[nodes[-1]]
                made = set(model.graph.nodes) - before - {node}
                queue += self._offer_moved_out(made, kernel, committed)
                if LINKED_RESULTS_META in kernel.trial.meta:
                    node.meta[LINKED_RESULTS_META] = kernel.trial.meta[
                        LINKED_RESULTS_META
                    ]
                self._move_early_readers(node)
                # The ops the normalizer moved out of the group (a cat, its
                # other pieces) have readers of their own.
                for value in sorted(made, key=self.order.__getitem__):
                    if not (is_nop(value) or value.target is operator.getitem):
                        self._move_early_readers(value)
            if kernel in self.pinned:
                result = self._pinned_result(node, self.pinned[kernel])
            elif kernel.attention is not None:
                result = tile_attention(node, self.tiler)
            else:
                result = self._search_fitting(node)
            node.meta["tile_result"] = result
            committed[kernel] = node
            if kernel.apart is not None:
                self.record.apart[node.name] = kernel.apart
            # A producer committed later finds its consumer through the
            # call that now stands for it.
            self.kernel_of[node] = kernel
            self.record.groups.append((node.name, members))
        self._commit_orphans(committed)
        # A CSR's consumer gathers whole row blocks of its producer's, so
        # its staging tiles and its table of block positions are sized once
        # the producer is tiled: handed the producer's result
        # (``"producer"``), its tiling, which the producer was cut to, is
        # placed and priced again with the list the producer's blocks give.
        # Blocks smaller than its row tile, which grow the table, may not
        # fit that tiling: it is then searched again, its K tile kept the
        # CSR's slice and its row tile whole blocks, so the producer's cut
        # still holds.
        pairs = [
            (producer, consumer)
            for producer, consumers in self.consumers_of.items()
            for consumer in consumers
        ]
        for producer, consumer in pairs:
            if producer not in committed or consumer not in committed:
                continue
            node = committed[consumer]
            chosen = node.meta["tile_result"].tiling
            _link(node, "producer", committed[producer].meta["tile_result"])
            result = price_tiling(node, self.tiler, chosen)
            if result is None:
                result = search_tiling(node, self.tiler)
            if result is None:
                raise NotImplementedError(
                    f"{node.name}: no tiling fits the scratchpad with the "
                    "row blocks and the table of block positions of the "
                    f"CSR {committed[producer].name} produces"
                )
            node.meta["tile_result"] = result

    def _offer_moved_out(self, made, kernel, committed):
        """Make each op the normalizer computed in the model beside
        ``kernel``'s call (the pieces of a cat it moved out,
        ``normalize_group``) a kernel of its own, one no unit computes the
        CPU's, as any other such op is.  As after a merge (``_adopt``), the
        new kernels and every kernel not yet committed that reads one of
        ``made`` take the data moves they read (``_take_views``).

        Args:
            made: The nodes the commit of ``kernel`` added beside its call.
            kernel: The group just committed.
            committed: The kernels committed so far, which keep their loads.

        Returns:
            The new kernels, for the commit to build.
        """
        if not made:
            return []
        graph = self.model.graph
        nodes = sorted(made, key=list(graph.nodes).index)
        # The made nodes stand right behind the call, where the group's last
        # node stood, and ahead of the next node, which the grouping numbered.
        following = nodes[-1].next
        start = self.order[kernel.nodes[-1]]
        step = (self.order[following] - start) / (len(nodes) + 1)
        for index, node in enumerate(nodes, 1):
            self.order[node] = start + index * step
        unit_of = self.tiler.config.backend().unit_of
        new = []
        for node in nodes:
            if not is_kernel_node(node) or _is_connector(node):
                continue
            if node.target is operator.getitem:
                continue
            reason = unit_of(node).cpu_reason
            if reason is not None:
                self.record.on_cpu.append((node.name, reason))
                continue
            self.kernel_of[node] = _Kernel([node], trial=node)
            new.append(self.kernel_of[node])
        readers = [k for k in self._kernels_reading(made) if k not in committed]
        offered = list(dict.fromkeys(new + readers))
        self._take_views(offered)
        self._return_moves_read_past_writes(offered)
        self._join_untaken_copies()
        return new

    def _commit_orphans(self, committed):
        """Give each compute op that no committed kernel holds and no unit
        leaves to the host a kernel of its own, with a warning naming it:
        every kernel's commit should have taken it (a rewrite that left it
        out is a bug), and an op outside every kernel has no builder."""
        unit_of = self.tiler.config.backend().unit_of
        for node in list(self.model.graph.nodes):
            if (
                node.op != "call_function"
                or "tile_result" in node.meta
                or not is_kernel_node(node)
                or _is_connector(node)
                or node.target is operator.getitem
                or unit_of(node).cpu_reason is not None
            ):
                continue
            logger.warning(
                "%s: no kernel holds this op after the commit; it gets a "
                "kernel of its own",
                node.name,
            )
            kernel = _Kernel([node], trial=node)
            node.meta["tile_result"] = self._search_fitting(node)
            committed[kernel] = node
            self.kernel_of[node] = kernel
            self.record.groups.append((node.name, [node.name]))

    def _search_fitting(self, node):
        """The ``TileResult`` of kernel ``node`` as it stands in the model.

        Raises:
            NotImplementedError: Every tiling of it was refused as not built
                (``OpModel.not_built``), naming why.
            RuntimeError: No tiling of it fits, naming the limits that
                turned its tilings down and any op it holds whole that a
                tiling may not cut (``held_whole_reason``).
        """
        op = self.tiler.model.prepare(node)
        result = search_tiling(node, self.tiler, op)
        if result is not None:
            return result
        reason = no_tiling_reason(op.refused)
        # A model with no pass planner has no kernel graph to read.
        kernel = getattr(op.make_passes, "kernel", None)
        held = None if kernel is None else held_whole_reason(kernel)
        if held is not None:
            reason = f"{reason}; {held}"
        if op.refused and set(op.refused) <= (op.not_built or set()):
            raise NotImplementedError(f"{node.name}: {reason}")
        raise RuntimeError(f"{node.name}: {reason}")

    def _move_early_readers(self, call):
        """Move the nodes that read the results of ``call``, a group's call
        or an op moved out beside it, and stand ahead of it to just behind
        it, in their own order: a member that was not the group's last had
        readers between it and the last."""
        graph = self.model.graph
        # The picks of a group's several results stand right behind it,
        # and so do the views normalization restores a result's shape by.
        # The readers move behind that run, ahead of every node after it: a
        # view of a result further down may follow one that reads them.
        items = [u for u in call.users if u.target is operator.getitem]
        results = {call, *items}
        anchor = call
        while anchor.next in results or (
            is_nop(anchor.next) and anchor.next.args[0] in results
        ):
            anchor = anchor.next
            results.add(anchor)
        moved = set(results)
        for node in list(graph.nodes):
            if node is call:
                break
            if any(operand in moved for operand in node.all_input_nodes):
                anchor.append(node)
                anchor = node
                moved.add(node)


def _normalization_of(trial):
    """The ``NormalizationConfig`` group ``trial`` was normalized under;
    ``None`` for a group left as it is."""
    normalized = trial.meta.get(NORMALIZED_META)
    return None if normalized is None else normalized.config


def _computed_key(node, lookup, apart):
    """What makes ``node`` compute the value another node computes, its
    operands named through ``lookup``: a data move or view's
    ``_address_key``, or for an op that writes no operand and draws no
    random numbers (a dequantize, a pointwise op) its op and arguments, so
    a kernel holding two such nodes, copies of one producer its readers
    took apart, computes the value once (``_join_alike``, ``_trial``).
    ``None`` for any other node, and for a node of ``apart``, the copies of
    a producer made for its readers' views (``_keep_copies``), which stay
    apart.  The trial and the commit both join by this key, so the kernel
    priced is the kernel built."""
    key = _address_key(node, lookup)
    if key is not None:
        return key
    target = node.target
    if (
        node.op != "call_function"
        or not isinstance(target, OpOverload)
        or node in apart
    ):
        return None
    if target._schema.is_mutable or (
        torch.Tag.nondeterministic_seeded in target.tags
    ):
        return None
    arguments = torch.fx.map_arg(node.args, lookup)
    return target, repr(arguments), repr(node.kwargs)


def _address_key(node, lookup):
    """What makes data move or view ``node`` alike another, its operands
    named through ``lookup``: its op and arguments, so two alike read the
    same elements in the same order (``_join_alike``, ``_trial``).  ``None``
    for any other node."""
    if not (is_data_move(node) or is_view(node)):
        return None
    arguments = torch.fx.map_arg(node.args, lookup)
    return node.target, repr(arguments), repr(node.kwargs)


def _same_storage(first, second):
    """Whether nodes ``first`` and ``second`` name one buffer or input: the
    same node, or ``get_attr``s of one target."""
    if first is second:
        return True
    return (
        isinstance(second, Node)
        and first.op == second.op == "get_attr"
        and first.target == second.target
    )


def _operand_nodes(node):
    """The nodes among ``node``'s operands, in order, each as often as it
    is read."""
    nodes = []
    torch.fx.map_arg((node.args, node.kwargs), nodes.append)
    return nodes


def _readers_outside(results, nodes):
    """Each node outside ``nodes`` reading one of ``results`` -> its
    operand nodes now."""
    inside = set(nodes)
    return {
        user: _operand_nodes(user)
        for result in results
        for user in result.users
        if user not in inside
    }


def _record_stand_ins(readers, results, stands_for):
    """Record in ``stands_for`` each node a reader of ``readers`` reads in
    place of one of ``results`` (``readers``: reader -> its operand nodes
    before the group was outlined): it holds that result's value."""
    for reader, before in readers.items():
        for old, new in zip(before, _operand_nodes(reader)):
            if old is not new and old in results:
                stands_for[new] = old


def _link(node, relation, result):
    """Hand kernel ``node``'s planner ``result``, the ``TileResult`` of the
    kernel related to it as ``relation`` (``LINKED_RESULTS_META``)."""
    links = dict(node.meta.get(LINKED_RESULTS_META, {}))
    links[relation] = result
    node.meta[LINKED_RESULTS_META] = links


def _view_of_result(node, results):
    """The chain of views, moving no element, that ``node`` reads another
    of ``results`` through (``_view_of_group_input``'s views), its first
    op first; an empty list when it reads none so, or when the chain is
    slices alone: a slice of another result stays a result of its own, as
    its readers outside then read a window of that result's tensor, which
    a reader's load does not cut further (a slice of it in the reader's
    kernel is not built) and the merges with it are refused."""
    chain = []
    while (
        node.op == "call_function"
        and node.args
        and isinstance(node.args[0], Node)
        and (is_nop(node) or (is_window(node) and window_step(node) == 1))
    ):
        chain.append(node)
        node = node.args[0]
        if node in results:
            if all(is_window(view) for view in chain):
                return []
            return chain[::-1]
    return []


def _view_of_group_input(node, inside):
    """Is ``node`` a view of a value from outside the group ``inside``,
    moving no element: a chain of reshapes, views, permutes of unit dims
    (``is_nop``) and step-1 slices?  Returns the chain, its first op first,
    or an empty list when it is not."""
    chain = []
    while node in inside:
        if node.op != "call_function":
            return []
        if not (is_nop(node) or (is_window(node) and window_step(node) == 1)):
            return []
        chain.append(node)
        node = node.args[0]
    return chain[::-1]


def _folded_buffers(model, cond):
    """Which buffers does cache fold ``cond`` write?  The targets of the
    ``get_attr`` operands its ``true`` branch writes in place
    (``index_write``), directly or through a ``clone`` of the operand (a
    user's ``torch.cond`` writing a buffer), the buffers
    ``_sink_cache_folds`` places it behind every reader of."""
    true_graph = getattr(model, cond.args[1].target).graph
    placeholders = [n for n in true_graph.nodes if n.op == "placeholder"]
    written = set()
    for node in true_graph.nodes:
        write = index_write(node)
        if write is None:
            continue
        base = write[0]
        while base.target is _CLONE:
            base = base.args[0]
        if base in placeholders:
            operand = cond.args[3][placeholders.index(base)]
            written.add(operand.target)
    return written


def _sink_cache_folds(model) -> None:
    """Move each split cache's fold below the last reader of the buffers it
    writes.

    The fold's ``cond`` stands where the eager graph wrote the chunk back:
    after the attention read the cache.  Grouping can carry a read past it,
    since a fused group lands at its last op and the GEMV reading the cache
    may fuse with ops that follow the fold.  A read after the fold would see
    the completing chunk in both the main cache and the residual, so the
    ``cond``, its branch handles and its results go back after the last
    reader, directly or through views, of any buffer whose contents the
    ``true`` branch writes (``_folded_buffers``).

    Args:
        model: The grouped graph module, reordered in place.
    """
    graph = model.graph
    for cond in list(graph.nodes):
        if cond.target is not _COND:
            continue
        written = _folded_buffers(model, cond)
        last = cond
        for n in graph.nodes:
            if n.op != "get_attr" or n.target not in written:
                continue
            # A view reads the buffer where its readers read it.
            readers, views = [], [n]
            while views:
                view = views.pop()
                for user in view.users:
                    if is_view(user):
                        views.append(user)
                    # The copy of the buffer's contents back into it reads
                    # none.
                    elif not (user.target is _COPY and user.args[0] is view):
                        readers.append(user)
            for reader in readers:
                if reader > last:
                    last = reader
        if last is cond:
            continue
        reader = last
        for moved in (*cond.args[1:3], cond, *cond.users):
            last.append(moved)
            last = moved
        logger.info(f"Sunk {cond} below {reader}")
    graph.lint()
    model.recompile()


def fuse_kernels(
    model,
    tiler,
    benchmark_fusion=DEFAULT_BENCHMARK_FUSION,
    stored=None,
    replay=None,
):
    """Decide which kernels of ``model`` share a tile loop, and tile them.

    Args:
        model: The graph ``transform()`` lowered, grouped in place: each
            merged group becomes one ``call_module`` and every kernel
            carries ``meta["tile_result"]``, its pass list included; a
            flash attention joins no group, its kernel holding only the
            data moves its loads take on a target whose loads move data.
            A graph already grouped is left as it is.
        tiler: The ``Tiler``; the backend's rules come through its
            ``model``.
        benchmark_fusion: Search and price every merge as it is tried,
            and keep it by the merge rule; otherwise nothing is priced: a
            merge stands when its structural checks pass and the merged
            kernel has a tiling, the largest DRAM saving first.  A cat no
            merge put in a kernel is then taken by a kernel reading it
            (``take_host_cats``), and the merges are tried again.
        stored: What the programs of ``model``'s set compiled before it
            store (``StoredWeights``): a weight one of them stacked is read
            as its window of the stack, a linear whose weight one of them
            holds is stacked with none, and each stack made here is
            recorded in it; None for a program compiled alone.
        replay: The kernels a decisions file records for ``model``
            (``replay.RecordedKernel``s): each is taken as recorded, its
            members merged and its tiling pinned, and the search decides
            only the ops none of them takes (``_Grouping.replay``); the
            record's ``replay`` lists the kernels that could not be taken.
            ``None`` replays nothing.

    Returns:
        The ``FusionRecord`` ``groups_text`` prints.

    Raises:
        RuntimeError: A kernel no tiling of which fits the scratchpad.
        NotImplementedError: A kernel of a kind the backend has no
            lowering of.
    """
    record = FusionRecord()
    if replay is not None:
        record.replay = ReplayLog([r.anchor for r in replay])
    if stored is None:
        stored = StoredWeights()
    modules = [model]
    for node in model.graph.nodes:
        if node.op == "call_function" and node.target is _COND:
            modules += [getattr(model, h.target) for h in node.args[1:3]]
    for module in modules:
        stored.read_windows(module)
        grouping = _Grouping(module, tiler, benchmark_fusion, record, stored)
        if not grouping.kernel_of:
            if replay is not None and module is model:
                record.replay.fallbacks += [
                    (r.anchor, "the program has no kernel to group")
                    for r in replay
                ]
            for node in module.graph.nodes:
                if "tile_result" in node.meta:
                    record.groups.append((node.name, [node.name]))
            _tile_flash_attentions(module, tiler, record)
            continue
        with timed("fusion groups"):
            grouping.merge_fusion_groups()
        with timed("take views"):
            grouping.take_views()
        with timed("take stored moves"):
            grouping.take_stored_moves()
        if replay is not None and module is model:
            grouping.replay(replay, record.replay)
        if benchmark_fusion:
            # Every merge is compared with its kernels apart.
            with timed("prefetch tilings"):
                prefetch_tilings(grouping._prepared(grouping.kernels), tiler)
        with timed("merge"):
            grouping.merge_while_possible()
        with timed("cat round"):
            if grouping.take_host_cats():
                # A kernel that took a cat may now merge with another.
                grouping.merge_while_possible()
        # A merged kernel may compute a value a cache write reads, and a
        # cat left on the host leaves the chains it reads to their stores.
        with timed("take stored moves again"):
            grouping.take_stored_moves()
        with timed("store loaded windows"):
            grouping.store_loaded_windows()
        with timed("commit"):
            grouping.commit()
        print_tally("tile search")
        _tile_flash_attentions(module, tiler, record)
        module.graph.lint()
        module.recompile()
    _sink_cache_folds(model)
    return record


def _tile_flash_attentions(module, tiler, record):
    """Stamp each flash attention of ``module`` not yet tiled -- one no
    kernel holds, on a target whose loads move no data -- with its
    ``TileResult`` (``tile_attention``): a kernel of its own, recorded in
    ``record`` as a group of one."""
    for node in module.graph.nodes:
        if node.op != "call_function" or node.target not in FLASH_ATTENTION_OPS:
            continue
        if "tile_result" in node.meta:
            continue
        node.meta["tile_result"] = tile_attention(node, tiler)
        record.groups.append((node.name, [node.name]))


def groups_text(record):
    """The grouping log: each group with its members, then each rejected pair
    and each merge not built with the check that stopped it and why, then
    each op the control CPU runs because no unit computes it, and why.

    Args:
        record: The ``FusionRecord`` ``fuse_kernels`` returned.
    """
    lines = ["GROUPS"]
    for name, members in record.groups:
        bare = "   (bare op)" if members == [name] else ""
        lines.append(f"  {name}   {', '.join(members)}{bare}")
    lines += ["", "REJECTED"]
    for first, second, check, detail in record.rejected:
        lines.append(f"  {' + '.join(first + second)}   {check}: {detail}")
    lines += ["", "NOT BUILT"]
    for first, second, check, detail in record.not_built:
        lines.append(f"  {' + '.join(first + second)}   {check}: {detail}")
    lines += ["", "CPU"]
    for name, reason in record.on_cpu:
        lines.append(f"  {name}   {reason}")
    return "\n".join(lines) + "\n"


def passes_text(model):
    """The pass log: under each kernel of grouped ``model``, the ops it
    holds, one line per hardware pass (its units, the steps it runs on, its
    ops and the results stored from a window of what it writes), and its
    bank groups by buffer name.

    Args:
        model: A graph ``fuse_kernels`` grouped.
    """
    lines = []
    modules = [model]
    for node in model.graph.nodes:
        if node.op == "call_function" and node.target is _COND:
            modules += [getattr(model, h.target) for h in node.args[1:3]]
    for module in modules:
        for node in module.graph.nodes:
            result = node.meta.get("tile_result")
            if result is None or not result.passes:
                continue
            grid = result.grid
            header = node.name if grid is None else f"{node.name}, grid {grid}"
            lines.append(header)
            submodule = node.meta.get("submodule")
            if isinstance(submodule, GraphModule):
                ops = [
                    n.name
                    for n in submodule.graph.nodes
                    if n.op == "call_function"
                ]
                lines.append(f"call_module: {'; '.join(ops)}")
            for index, kernel_pass in enumerate(result.passes):
                ops = [
                    n.name
                    for n in kernel_pass.graph.nodes
                    if n.op == "call_function"
                    and n.target is not operator.getitem
                ]
                units = "+".join(kernel_pass.units) or "host"
                line = (
                    f"{index}: {units}  {guard_text(kernel_pass.guards)}  "
                    f"[{', '.join(ops)}]"
                )

                for spec in kernel_pass.stores:
                    window = spec.stored_from
                    line += (
                        f"; stores {spec.name} from {window.spec.name}"
                        f"{list(window.offsets)}"
                    )
                lines.append(line)
            groups = result.placement.groups or ()
            text = ", ".join(f"({', '.join(group)})" for group in groups)
            lines.append(f"bank groups: {text}")
            lines.append("")
    return "\n".join(lines)
