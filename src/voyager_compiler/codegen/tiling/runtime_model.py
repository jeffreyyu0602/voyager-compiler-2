"""The runtime model a backend plugs into the shared tile search.

The shared search helpers -- the matrix search for GEMM / conv, the grid
enumeration for vector, GEMV and pool ops, the attention search -- generate
candidate tilings and pick the winner.  What depends on the hardware comes
from the backend's :class:`RuntimeModel`: for each op it prepares an
:class:`OpModel`, whose ``space`` says which candidates exist and whose
``fit`` and ``cost`` judge each one.  A GEMM / conv's tiling is a
:class:`MappingPoint`; a grid op's is a
:class:`GridTiling` and a flash attention's an :class:`AttentionTiling`.  The
winner is stamped on the node as a :class:`TileResult`, which the builders,
the memory planner, emit and reporting read.  A search may run under a
:class:`TileConstraint`, and ranks the candidates it priced with
:func:`pick`.
"""

import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Tuple

from voyager_compiler.ops import is_gemm_op

# How much longer than the best modeled runtime a tiling may take and still be
# chosen; the least-traffic one among those wins.  0.0 = only the fastest.
DEFAULT_RUNTIME_TOLERANCE = 0.01


class CannotFuse(Exception):
    """A kernel has no pass list on this target: the hardware forbids the
    merge that formed it, a candidate tiling cuts something a pass must hold
    whole, the fusion design decides against the merge, or the merge is
    allowed but not built.

    The reason names its source: a hardware limit the RTL file and line it
    rests on, a decided refusal the fusion design's section.

    Attributes:
        reason: Why, as ``groups_text`` prints it.
        not_built: The hardware allows the kernel; the compiler does not
            build it yet.
    """

    def __init__(self, reason, not_built=False):
        super().__init__(reason)
        self.reason = reason
        self.not_built = not_built


@dataclass(frozen=True)
class Placement:
    """How a tiling's buffers are laid out on chip.

    Attributes:
        groups: The bank groups, each a tuple of the names of the buffers
            sharing its banks, in the order the planner lays them out;
            ``None`` when the model imposes no grouping.
        slots: Each buffer's slot count, by its name in the pass list.
        tier: How much extra bank sharing the tiling needed to fit, 0 for
            none; the grid search keeps the lowest.

    A backend whose memory has levels the shared code does not know
    subclasses it to place buffers there too.
    """

    groups: tuple | None = None
    slots: dict = field(default_factory=dict)
    tier: int = 0


@dataclass(frozen=True)
class PassTiming:
    """The terms of one grid step of a matrix-class op, as its cost model
    prices them, which attention's products read: a cold pass
    computes ``buffer_fill`` after it may start, the array then computes for
    ``steady``, and the pass is done ``skew + drain`` after its last row
    went in.

    Attributes:
        buffer_fill: Cycles the first L1 tile's operands take to land.
        steady: The array's compute span of the step.
        skew: The systolic skew after the last row into the array.
        drain: The parked finished tile's drain after the skew; 0 when the
            tile rides the pass.
        parked: The finished tile is parked in an accumulator bank for the
            vector unit to read out; else its rows leave the array on the
            direct path, each at its last reduction step.
        riding: The vector unit's cycles for the ops riding the step's
            finishing pass, which the program holds the matrix pass
            against; ``None`` when no op rides it.
    """

    buffer_fill: float
    steady: float
    skew: float
    drain: float
    parked: bool
    riding: float | None = None


@dataclass(frozen=True)
class Cost:
    """What a tiling costs, in the backend's cycles.

    Attributes:
        latency: The whole op.
        dram_bytes: Its DRAM traffic, which breaks near-ties in latency;
            ``None`` when the model does not count it.
        compute: One step of its grid, which attention charges a product
            by: a :class:`PassTiming` when the backend models the step's
            terms (a matrix GEMM on the array), else the step's cycles as
            one float (a GEMV, Trainium); ``None`` when nothing reads it.
        passes: What each pass of the kernel costs in the backend's terms
            (Voyager's ``PassTerms``), the cycles it loses to the banks it
            shares with a pass beside it included; bufferization stamps
            each on the dispatch the pass becomes (``DispatchStamp``),
            whose price the reporting estimator times.  ``(key, price)``
            of each pass the backend prices, the key its index in the pass
            list -- or, for a flash attention, which has no pass list, a
            vector pass's ``(elements of its largest tile, whether it
            quantizes)``, as its builder reads it off the pass.  A pass
            the CPU runs has none.  Empty when the backend prices no pass,
            or for a price asked under a bound the tiling exceeds.
    """

    latency: float
    dram_bytes: float | None = None
    compute: PassTiming | float | None = None
    passes: tuple = ()


@dataclass(frozen=True)
class MatrixSpace:
    """The GEMM / conv tilings the matrix search lists: each loop's extent
    split over the PE array (L0), the array's buffers (L1), the scratchpad
    (L2) and DRAM (L3), with a loop order per level.  Its candidates are
    ``MappingPoint``s.

    Attributes:
        array: ``(ic_dim, oc_dim)``: how many steps of the reduction and
            of the output features the PE array unrolls.  No loop steps in
            time at L0.
        l1_capacity: ``(input, output, weight)``: the elements of each
            operand the array's L1 buffers hold.  An L1 tile is the kernel
            window whole and any divisor of the scratchpad tile's other
            loops whose operands fit them.  ``None`` when L1 holds no tile
            of its own: every L1 blocking is then 1.
        pinned_orders: ``((loop, level, rank), ...)``: the rank a loop
            holds at a level that blocks or unrolls it, 0 the innermost, a
            negative rank counted from the outermost (-1).  The other loops
            of a level take every order.
    """

    array: tuple
    l1_capacity: tuple | None
    pinned_orders: tuple


@dataclass(frozen=True)
class GridSpace:
    """The vector, GEMV and pool tilings the grid enumeration searches.

    Attributes:
        lanes: The multiple a tile's innermost dim takes.
        ranked: Price every tiling that fits; else the first that fits, in
            the enumeration's order, wins unpriced.
    """

    lanes: int
    ranked: bool


@dataclass(frozen=True)
class GridLimits:
    """What the grid enumeration may cut a kernel into.

    Attributes:
        shape: The extents the grid tiles.
        multiple_of: The multiple each dim's tile takes.
        whole_from: The choices of the dim from which every dim stays
            whole, tried in order until one admits a tiling; ``None``
            leaves every dim free.
        order: The dims in the order the enumeration reduces them;
            ``None`` for left to right.
        pinned: ``{dim: size}`` tiles held at one size, as a CSR cut for
            another kernel fixes them; ``None`` pins none.
        largest: ``{dim: size}`` the most a tile may hold along a dim, as a
            unit's buffer bounds it; ``None`` bounds none.
    """

    shape: tuple
    multiple_of: tuple
    whole_from: tuple = (None,)
    order: tuple | None = None
    pinned: dict | None = None
    largest: dict | None = None


@dataclass(frozen=True)
class AttentionSpace:
    """The flash-attention tilings the attention search enumerates.

    Attributes:
        unit: The multiple a query / key tile takes.
        head_multiple: The kernel holds the head dim padded to a multiple of
            this (:func:`pad_head`).
    """

    unit: int
    head_multiple: int


class Loop(IntEnum):
    """The loops of a GEMM / conv nest, as a ``MappingPoint`` indexes them.

    Filter width (FX) and height (FY), output width (OX) and height (OY),
    output channel (OC), input channel (IC) and batch (ON).  A GEMM is a
    1x1 conv: its rows ride OX.  The ``Tiling`` proto's ``LoopIndex``
    numbers them the same.
    """

    FX = 0
    FY = 1
    OX = 2
    OY = 3
    OC = 4
    IC = 5
    ON = 6


@dataclass(eq=False)
class MappingPoint:
    """A GEMM / conv's tiling: how each loop of its nest (``Loop``)
    splits over the PE array (level 0), the array's buffers (1), the
    scratchpad (2) and DRAM (3), and how the loops of each level nest.
    Each attribute is indexed ``[loop][level]``.

    Attributes:
        loop_orders: The loop's rank at the level, 0 the innermost;
            ``len(Loop) - 1`` for a loop the level neither blocks nor
            unrolls.
        loop_blockings: The steps the loop takes in time at the level.
        loop_partitionings: The copies of the loop the level unrolls in
            space.
        split_batch: Whether a batched GEMM's grid splits its grouped
            batch dim, one an operand repeats over (a GQA key's heads),
            into the groups and the elements of a group, walking the
            groups outside the row tiles and the elements inside them;
            otherwise every batch dim is outside the mapping's loops.
    """

    loop_orders: list
    loop_blockings: list
    loop_partitionings: list
    split_batch: bool = False


@dataclass(frozen=True)
class GridTiling:
    """A vector, GEMV or pool op cut into a grid of tiles, per dim it tiles.

    Attributes:
        tile_sizes: The elements one tile spans.
        grid: The tiles along the dim.
    """

    tile_sizes: tuple
    grid: tuple


@dataclass(frozen=True)
class AttentionTiling:
    """A flash attention cut into query and key tiles.

    Attributes:
        tile_sizes: ``(tq, tkv)``, the query and key rows of one tile.
        grid: The key / value batch dims, then the query and key block
            counts.
        head_pad: The head as the kernel's tiles hold it, padded to the
            multiple its products need (:func:`pad_head`); ``None`` on a
            tiling made only to read its operands' tiles.
        acc_dtype: The dtype the kernel keeps its softmax state, scores and
            output accumulator in; ``None`` likewise.
        mask_dtype: The dtype an ``is_causal`` kernel's mask table is stored
            at: ``"int1"`` codes plus a scale, or ``acc_dtype`` for the
            additive fill; ``None`` without a causal table.
        products: Each product's :class:`TileResult`, ``"scores"`` and
            ``"context"``; ``None`` while the search checks the fit, before
            it maps them.
    """

    tile_sizes: tuple
    grid: tuple
    head_pad: int | None = None
    acc_dtype: object = None
    mask_dtype: object = None
    products: dict | None = None


@dataclass(frozen=True)
class TileResult:
    """A search's winner, stamped as ``meta["tile_result"]``.

    Attributes:
        tiling: The winning tiling: a :class:`MappingPoint` for a GEMM /
            conv, else a :class:`GridTiling` or :class:`AttentionTiling`.
        placement: Its :class:`Placement`.
        cost: Its :class:`Cost`; ``None`` from an unranked grid search.
        passes: The kernel's pass list under ``tiling``, the tuple of
            ``Pass`` its ``make_passes`` gave; the builder, the memory
            planner and the reports read it from here.
        grid: The grid the kernel's loop sweeps under ``tiling``, tiles per
            grid dim, which the guards and index maps of ``passes`` refer
            to (``OpModel.grid``); a flash attention's is its tiling's
            grid, which its builder sweeps.
    """

    tiling: object
    placement: Placement
    cost: Cost | None
    passes: tuple = ()
    grid: tuple | None = None


# Op fusion's channel between two kernels whose tilings must agree, on a
# kernel's node: ``{relation: TileResult}``, the result of each kernel at the
# other end of a value both cut, by how it relates to this one:
# ``"producer"`` writes a value this kernel reads, ``"consumer"`` reads a
# value this kernel writes, and ``"peer"`` reads the same value as this one
# and was tiled first.  The backend's planner reads what it needs from that
# result's specs; the shared code knows only the relation.
LINKED_RESULTS_META = "linked_results"


def kernel_store_lag(config, ops):
    """How many steps a kernel's stores trail its compute: the backend's
    ``store_lag`` for a kernel holding a matrix op, else 0.  The fit and the
    builder both take a kernel's lag from here.

    Args:
        config: The ``AcceleratorConfig``.
        ops: The kernel's compute ops.
    """
    if not any(is_gemm_op(op) for op in ops):
        return 0
    return config.backend().store_lag


@dataclass(frozen=True)
class TileConstraint:
    """Loop extents a search must land on at the scratchpad level, keyed by
    loop (``Loop.IC``, ``Loop.OC``, ...).  ``exact`` pins a loop's
    tile to one extent, ``multiple`` requires it to be a whole number of the
    value; both are ``((loop, value), ...)`` so a constraint can key the
    tiling cache.  A GEMM feeding an MHA relayout takes a ``Loop.OC``
    multiple of the head.
    """

    exact: Tuple[Tuple[int, int], ...] = ()
    multiple: Tuple[Tuple[int, int], ...] = ()

    def allows(self, extent) -> bool:
        """Whether tile extents ``extent(loop)`` satisfy every entry."""
        return all(extent(loop) == v for loop, v in self.exact) and all(
            extent(loop) % v == 0 for loop, v in self.multiple
        )


# The limit ``OpModel.refuse`` names when a tiling has no pass list: the
# planner's ``CannotFuse`` reason follows it.
NO_PASS_LIST = "no pass list"
# The limit ``OpModel.price`` names when the model cannot price a tiling:
# the model's ``CannotFuse`` reason follows it.
NOT_PRICED = "not priced"


class OpModel(ABC):
    """A backend's model of one op: which tilings exist, whether one fits
    and what it costs.

    A matrix op's model runs in a forked search worker, so it holds plain
    values only -- no FX node, op object or tensor -- and dispatches no torch
    op.

    Attributes:
        space: How the shared search generates the op's candidates, which
            also picks the search: a :class:`MatrixSpace`,
            :class:`GridSpace` or :class:`AttentionSpace`.
        key: What the answers depend on: matrix ops with equal keys share one
            search; ``None`` never shares.
        make_passes: The kernel's ``PassPlanner``
            (``RuntimeModel.select_instructions``): called on a tiling, the
            kernel's pass list under it, and read for the tile it plans
            (``.tile``) and the kernel it plans for; ``fit`` and ``cost``
            read it, and the search stamps the list the winner's placement
            lays out (``passes``) as ``TileResult.passes``.  A flash
            attention has none.
        limits: The :class:`GridLimits` of an op whose space is a
            :class:`GridSpace`.
        constraint: The ``TileConstraint`` the search of an op whose space
            is a :class:`MatrixSpace` runs under, ``None`` for none.
        refused: ``{limit: tilings}``: how many tilings ``fit`` turned down
            for each hardware limit (``refuse``); ``None`` before the first.
        not_built: The limits of ``refused`` that name a kernel the
            hardware allows but the compiler does not build yet
            (``CannotFuse.not_built``); ``None`` before the first.
        batch_splits: The ``MappingPoint.split_batch`` values the matrix
            search lists for the op.
    """

    space: object
    key: object
    # A complete native solver owns placement and rejection as well as
    # enumeration. A supplied mapping pins the loops and still selects slots.
    solve = None
    make_passes: object = None
    limits: object = None
    constraint: object = None
    refused: Counter | None = None
    not_built: set | None = None
    batch_splits: tuple = (False,)

    def refuse(self, limit, not_built=False):
        """``fit``'s answer to a tiling that breaks the hardware limit
        ``limit``, a phrase naming it, or that the compiler does not build
        yet (``not_built``): ``None``, the refusal counted in ``refused``,
        so a search no tiling of which fits says which limits turned the
        tilings down (``no_tiling_reason``)."""
        if self.refused is None:
            self.refused = Counter()
        self.refused[limit] += 1
        if not_built:
            if self.not_built is None:
                self.not_built = set()
            self.not_built.add(limit)
        return None

    def grid(self, tiling):
        """The grid a kernel's loop sweeps under ``tiling``, tiles per grid
        dim: the one its planner's pass list is written against."""
        return self.make_passes.tile(tiling).grid

    def passes(self, tiling, placement):
        """The pass list ``placement``, one of ``fit``'s answers, lays out
        under ``tiling``: the planner's (``make_passes``).  A model whose
        ``fit`` offers placements of several pass lists of one tiling
        answers the one each lays out."""
        return self.make_passes(tiling)

    def layer(self, anchor):
        """Which matrix problem (``MatrixLayer``) does the matrix search map
        for GEMM / conv ``anchor``, when the model's own reading of it
        differs from its shapes'?  ``None``, this default: the one
        ``matrix_search.matrix_layer`` reads off the anchor."""
        return None

    def bound(self, tiling):
        """What can no tiling of matrix ``tiling``'s pair do better than?

        A pair is one scratchpad tile and DRAM loop order; its tilings
        differ in how the tile splits between L1 and the scratchpad and in
        the L1 / L2 loop orders.  The matrix search asks once per pair, on
        any of its tilings, and searches the pair only when the answer
        says one of its tilings could win.

        Returns:
            A :class:`Cost` whose ``latency`` no tiling of the pair beats
            and whose ``dram_bytes`` none of them moves fewer than;
            ``None`` when the pair has no pass list.  This default bounds
            nothing -- latency 0 and no byte count -- so every pair is
            searched.
        """
        return Cost(0.0)

    def prefit_pruner(self, tiling):
        """An optional shortcut for the matrix search, prepared once for
        the pair containing ``tiling``.

        Return a predicate of (mapping, latency limit) for that pair or
        ``None`` to fit normally. True guarantees the mapping would fit,
        price strictly above the limit and record no refusals. The search
        counts it as priced and may still try other orders of its blocking.
        """
        return None

    @abstractmethod
    def fit(self, tiling):
        """The :class:`Placement` ``tiling`` takes on chip, or ``None`` when
        it does not fit.  A matrix op may answer a tuple of the placements
        the tiling can take instead; the matrix search prices each and keeps
        the cheapest, the earliest on a tie.

        The search asks for a matrix op's fit at most once per blocking.
        It shares that answer across L1 and L2 loop orders, starting with
        the first order that survives ``prefit_pruner``. The fit may read
        the blockings and DRAM loop order only.
        """

    @abstractmethod
    def cost(self, tiling, placement, bound=math.inf):
        """The :class:`Cost` of ``tiling`` laid out as ``placement``, one of
        the placements ``fit`` gave.  ``bound`` is a latency above which the
        caller needs no exact price: a model may then return any latency
        above ``bound`` that is no more than the exact one.

        Raises:
            CannotFuse: The model cannot price this tiling (not built): a
                search leaves it out (``price``).
        """

    def price(self, tiling, placement, bound=math.inf):
        """``cost``'s answer, or ``None`` when the model cannot price
        ``tiling`` laid out as ``placement``: the refusal counted in
        ``refused`` (``refuse``), so a search goes on to the next tiling
        and, when none is left, says why (``no_tiling_reason``)."""
        try:
            return self.cost(tiling, placement, bound)
        except CannotFuse as refusal:
            return self.refuse(
                f"{NOT_PRICED}: {refusal.reason}", refusal.not_built
            )


class RuntimeModel(ABC):
    """A backend's hardware, as the shared tile search sees it.

    Built once per compile from the backend's config
    (``config.runtime_model``), it answers in that backend's cycles.  Times
    rank candidates against each other, so only their ratios matter to the
    search; a reported latency is cycles at the backend's clock.

    Attributes:
        config: The hardware description the model was built from.
        bool_mask: An ``is_causal`` flash attention stores its mask table
            as int1 codes plus a scale, rather than the additive fill;
            ``build_tiler`` sets it.
        runtime_tolerance: The compile's runtime tolerance, for a search
            the model runs itself; ``build_tiler`` sets it.
        bytes_break_ties: Latencies within the runtime tolerance count as
            equal and the fewer DRAM bytes win (``pick``); else latency
            alone decides every search and every merge.
        moving_loads: The target's DMA load of a kernel input does the data
            moves on it (``is_data_move``: a slice, a permute, a constant
            pad) as it copies, so a group reads a moved input as its load
            and its moves behind pointwise ops are lifted to its inputs
            (fusion README, Layout ops).  Off, the target's planner says
            which moves a kernel takes, the rest staying host ops.
        moving_stores: The target's DMA store of a kernel result writes it
            through the permutes behind it as it copies, so a kernel takes
            the permutes behind a value it computes that no kernel holds
            (``take_stored_moves``).  Off, they stay host ops.
        broadcast_epilogues: The target's planners build a kernel whose ops
            behind its anchor (a matrix op, a norm, a softmax) read the
            anchor's whole result broadcast along new dims, so such a group
            iterates over their shape (fusion README, The iteration
            shape).  Off, the group is refused.
        restate_group: The target's rewrite of a fused group's
            ``GraphModule`` before it is normalized
            (``NormalizationConfig.restate``); ``None`` for none.
    """

    bytes_break_ties = True
    moving_loads = False
    moving_stores = False
    broadcast_epilogues = False
    restate_group = None

    def __init__(self, config):
        self.config = config
        self.bool_mask = False
        self.runtime_tolerance = DEFAULT_RUNTIME_TOLERANCE

    @abstractmethod
    def prepare(self, node):
        """The :class:`OpModel` of ``node`` -- a GEMM / conv, vector, GEMV or
        pool op, bare or fused -- or ``None`` to leave it untiled.

        The model keeps the kernel's ``make_passes``
        (``select_instructions(node)``), which its ``fit`` and ``cost`` read.

        Raises:
            NotImplementedError: The backend has no lowering of ``node``'s
                kind of kernel at all.
            CannotFuse: ``node`` is a merged group with no pass list.
        """

    @abstractmethod
    def host_copy_cost(self, node, kernel_result):
        """What host op ``node`` costs when it stays outside every kernel,
        as a ``Cost``: the time and DRAM bytes the target's host program
        takes to make its value, as the backend's report prices it.  An op
        that moves no data (a view) costs nothing.

        Args:
            node: The host op.
            kernel_result: ``(value) -> node``, the kernel op whose result
                ``value`` is, seen through views, else ``None``: a target
                that joins a ``cat`` in place prices only the pieces no
                kernel stores (``stored_pieces``).
        """

    def internal_passes(self, kernel_pass):
        """How many hardware passes the target's toolchain runs for
        ``kernel_pass``, one pass of a kernel's list: 1 unless the backend
        expands an op of it (a softmax, a norm) into several."""
        return 1

    def stores_permutation(self, permutation):
        """Whether this target's DMA store writes a computed tile through
        ``permutation`` (``StoreMove.permutation``: dim ``i`` of the tile is
        dim ``permutation[i]`` of the stored result) as it copies: any order
        by default.  A permute the store does not write stays an op of its
        kernel (``store_moves``)."""
        return True

    def interleave_block(self):
        """In blocks of how many output features does this target
        interleave stacked sibling linears whose results combine
        elementwise, so one tile holds the features each combination
        reads?  ``None``: the backend stacks no linears."""
        return None

    @abstractmethod
    def can_fuse(self, producer, consumer):
        """May two kernels share a group on this target, before any tiling
        is looked at, and if not, why?  It holds the target's rules only --
        hardware limits and the fusion design's decisions, each naming its
        source -- reads op kinds and dtypes and runs no search.  Only kernel
        nodes reach it, and never a flash attention, which the fusion
        driver tiles on its own.

        Args:
            producer: A kernel, bare or merged.
            consumer: The kernel that reads ``producer``, or its sibling
                later in graph order.

        Returns:
            ``(True, "")`` when the pair may share a group, else
            ``(False, reason)`` with the reason as ``groups_text`` prints
            it.
        """

    @abstractmethod
    def select_instructions(self, node):
        """How does kernel ``node`` split into hardware passes?

        Reads the kernel's graph once, in the parent.

        Args:
            node: A kernel: a bare compute op, or a merged group's
                ``call_module``.

        A pattern the target cannot run as one pass, or as one kernel, is
        no error.  An op that fits no open pass starts the next, and a
        merged group with no list raises ``CannotFuse``, so its kernels
        stay apart.  An op no unit computes never reaches it: the control
        CPU runs it (``OpUnit.cpu_reason``).

        Returns:
            ``make_passes``: the kernel's ``PassPlanner``, which, called on
            a tiling the kernel's search produces, gives its ``(Pass, ...)``
            in execution order.  The call reads no graph
            and dispatches no torch op, so a forked search worker may call
            it, and raises ``CannotFuse`` for a tiling with no list.
            A backend that selects instructions and prices the kernel in
            one search returns ``None``. Its search reports whether any
            instruction sequence exists as well as whether a tile fits.

        Raises:
            CannotFuse: The kernel has no pass list on any tiling.
            NotImplementedError: The backend has no lowering of the
                kernel's kind at all.
        """

    def prepare_attention(self, node, acc_dtype, bool_mask, read_extents):
        """The :class:`OpModel` of a flash-attention ``node``.

        Args:
            node: The attention node.
            acc_dtype: The dtype the kernel keeps its softmax state in.
            bool_mask: The causal mask is int1 codes plus a scale, rather
                than an additive fill.
            read_extents: Each operand whose loads pad it, by its name
                (``attention_operands``) -> the extent of the input they
                read, per dim of the operand (``LoadMove.bounds``).

        Raises:
            NotImplementedError: The backend does not run fused attention.
        """
        raise NotImplementedError(f"{type(self).__name__}: fused attention")


def no_tiling_reason(refused):
    """Why does no tiling of a kernel fit?  Each limit its model's ``fit``
    turned tilings down for (``OpModel.refused``), the most first.

    Args:
        refused: ``{limit: tilings}``; empty or ``None`` when ``fit`` named
            no limit.
    """
    if not refused:
        return "no tiling fits"
    limits = [
        f"{limit} ({count} tilings)"
        for limit, count in Counter(refused).most_common()
    ]
    return "no tiling fits: " + "; ".join(limits)


def pad_head(head_dim, space):
    """``head_dim`` rounded up to the multiple an :class:`AttentionSpace`
    holds the head at."""
    return math.ceil(head_dim / space.head_multiple) * space.head_multiple


def within_tolerance(latency, fastest, tolerance):
    """Does ``latency`` count as no slower than ``fastest``?

    Args:
        latency: The latency judged.
        fastest: The latency it is judged against.
        tolerance: How much slower still counts as equal, as a fraction;
            ``None`` for a backend that optimizes latency alone, where
            only a latency no greater than ``fastest`` does.
    """
    if tolerance is None:
        return latency <= fastest
    return latency <= fastest * (1.0 + tolerance)


def pick(results, tolerance, parts=None):
    """Which of the priced ``results`` wins?

    Among the results whose latency is within ``tolerance`` of the fastest
    one, the one that moves the fewest DRAM bytes, then the faster, then
    the first.  Latencies that close count as equal: a compute-bound op is
    equally fast however its operands are diced, so latency alone would buy
    any amount of traffic for the residue the model leaves behind.

    Results priced as sums over parts (a fusion option: its merged kernel
    and the kernels it leaves apart) are each compared with the fastest
    over the parts on which the two differ, so a part both price alike
    does not widen the tolerance.  Such a part adds the same to both sums,
    so the fastest and the DRAM ranking are read off the sums.

    Args:
        results: What competes, each with a ``cost`` (a ``TileResult``, a
            priced merge).
        tolerance: How much slower than the fastest a result may be and
            still win on traffic, as a fraction; ``None`` for a backend
            that optimizes latency alone, where the fastest wins and the
            first found of equally fast ones.
        parts: For results priced as sums, a function giving a result's
            parts, each mapped to its ``Cost``; ``None`` when each result
            is priced whole (a tiling).
    """
    fastest = min(results, key=lambda result: result.cost.latency)
    if tolerance is None:
        return fastest
    kept = [
        result
        for result in results
        if within_tolerance(
            *_differing_latencies(result, fastest, parts), tolerance
        )
    ]
    return min(
        kept, key=lambda result: (result.cost.dram_bytes, result.cost.latency)
    )


def _differing_latencies(result, fastest, parts):
    """The latencies of ``result`` and ``fastest`` that ``pick`` compares:
    over the parts on which the two differ, each one's parts the other does
    not price alike; their whole latencies when ``parts`` is ``None``."""
    if parts is None:
        return result.cost.latency, fastest.cost.latency
    own, other = parts(result), parts(fastest)
    return (
        sum(
            cost.latency
            for part, cost in own.items()
            if other.get(part) != cost
        ),
        sum(
            cost.latency
            for part, cost in other.items()
            if own.get(part) != cost
        ),
    )
