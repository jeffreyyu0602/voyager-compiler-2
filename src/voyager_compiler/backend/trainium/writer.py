"""One kernel of the bufferized graph written as an NKI function
(``KernelWriter``), every access pattern worked out as it is written.

The kernel runs in neuronx-cc's NKI frontend, which takes a subset of
Python: plain statements, ``for`` over ``nl.static_range``, ``if`` and
``assert`` on Python ints, and int arithmetic.  So everything about a
buffer's layout is decided here, as the kernel is written: an on-chip
buffer is a ``Tile`` laid out as its builder stated, a window of one a
``View``, and each instruction is written with its operands' access
patterns (``KernelWriter.ap``).  A value the kernel computes at run time --
a loop's step, a window's start -- is a Python expression of the kernel's
variables; an int where it is known as the kernel is written.  A rule that
holds only for some values of such an expression (a window's rows within
one run of 128 partitions) is written as an ``assert`` the frontend checks
on every step.

An elementwise op, or a chain of them one store takes (a fused op, or an
op beside the scratch regions its planner declared, ``with_scratch``),
runs a chunk of its result at a time: at most 128 rows and
``CHUNK_FREE`` columns, or, for a tile cut across the partitions
(``Spread``), up to ``CHUNK_FREE`` of each partition's elements.  Each op
is one instruction read off the op itself -- an ALU op of two tiles
``tensor_tensor``, of a tile and a constant or a column ``tensor_scalar``,
an activation function ``activation``, a cast or copy ``tensor_copy`` --
and every op but the last writes its chunk into a scratch region of the
chain (``plan.chunks``), named by kind and columns: ``t`` float32 values,
``k`` int32 turns of a sine, ``sc`` float32 columns.  A view or a cast
computes nothing: the instruction reading it reads its source, converting
the type as it reads.
"""

import math
import operator

import torch
from torch.fx import Node

from voyager_compiler.codegen.tiling import MemoryLevel
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.quantization.dtypes import MinifloatDtype
from voyager_compiler.shape_prop import get_arg_value

from .bufferize.layouts import (
    LAYOUT_META,
    REPLICATED,
    Split,
    Spread,
    instruction_of,
)
from .hardware import computes, contraction_runs, pair_distance
from .ops import RMS_NORM_KMAJOR
from .plan.base import SQUARE_BLOCKS
from .plan.chunks import CHUNK_FREE

voyager = torch.ops.voyager
aten = torch.ops.aten
QUANTIZE = torch.ops.quantized_ops.quantize.default
PAD = torch.ops.aten.constant_pad_nd.default
DEQUANTIZE = torch.ops.quantized_ops.dequantize.default
WITH_SCRATCH = torch.ops.higher_order.with_scratch

# SBUF and PSUM partitions: the rows one instruction covers and TensorE's
# contraction chunk.
PARTITIONS = 128
# The columns one ``bn_stats`` reads, and the statistics it writes per
# chunk.
STATS_FREE = 512
STATS_PER_CHUNK = 6
# An int64 (a position) is carried as int32, as wide as NKI computes; a
# boolean is a byte, 0 or 1.
NL_DTYPES = {
    torch.bfloat16: "nl.bfloat16",
    torch.float32: "nl.float32",
    torch.float16: "nl.float16",
    torch.int32: "nl.int32",
    torch.int64: "nl.int32",
    torch.bool: "nl.uint8",
}
# NKI's 8-bit floats, by exponent bits and whether the format keeps its top
# exponent for inf and NaN: Trn2 computes in the IEEE formats, Trn3 also in
# OCP's E4M3FN.
NL_FP8 = {
    (4, True): "nl.float8_e4m3",
    (4, False): "nl.float8_e4m3fn",
    (5, True): "nl.float8_e5m2",
}
BUFFERS = {MemoryLevel.SRAM: "nl.sbuf", MemoryLevel.LOCAL: "nl.psum"}
SCALAR_OPS = {
    operator.add: "+",
    operator.sub: "-",
    operator.mul: "*",
    operator.floordiv: "//",
    operator.mod: "%",
    operator.lt: "<",
    operator.le: "<=",
    operator.gt: ">",
    operator.ge: ">=",
    operator.eq: "==",
    operator.ne: "!=",
    operator.and_: "and",
    operator.or_: "or",
}
TRANSPOSES = (aten.permute.default, aten.transpose.int)
VIEWS = (voyager.subview.default, aten.reshape.default, aten.view.default)
# The views an elementwise chain reads a value through, unchanged.
CHAIN_VIEWS = (
    aten.reshape.default,
    aten.view.default,
    aten.unsqueeze.default,
    aten.squeeze.dim,
    aten.expand.default,
)
# The ops that pass a value on as it is, converting its type at most.
CHAIN_COPIES = (aten.clone.default, aten._to_copy.default)
# The instruction forms a builder records (``layouts.instruction``), each
# written by the ``KernelWriter`` method of the same name, taking the
# destinations (one per result, in order), the tiles read and the recorded
# parameters.
INSTRUCTION_FORMS = (
    "iota",
    "reciprocal",
    "tensor_copy",
    "tensor_reduce",
    "tensor_tensor",
    "tensor_scalar",
    "tensor_scalar_reduce",
    "range_select",
    "activation",
    "activation_reduce",
    "scalar_tensor_tensor",
)
# The ALU operator of each binary op, by the op's name.
ALU_OPS = {
    "add": "add",
    "sub": "subtract",
    "mul": "multiply",
    "maximum": "maximum",
    "minimum": "minimum",
    "le": "less_equal",
    "lt": "less",
    "ge": "greater_equal",
    "gt": "greater",
    "eq": "equal",
    "ne": "not_equal",
    "bitwise_and": "logical_and",
}
# The unary ops ScalarE computes, each by the activation function of its
# name.
ACTIVATIONS = frozenset(
    ("exp", "silu", "sigmoid", "tanh", "rsqrt", "gelu", "sqrt", "relu")
)
# The row ops a store writes beside their scratch regions.
ROW_OPS = (
    aten.rms_norm.default,
    aten.layer_norm.default,
    aten.softmax.int,
    RMS_NORM_KMAJOR,
)
# The ALU operator of a reduction over a tile's last dim, by its name.
REDUCTIONS = {"amax": "maximum", "sum": "add"}
# A sine and a cosine as ScalarE's sine of an angle brought into [-pi, pi]:
# the shift taking each to a sine.
SINE_SHIFTS = {"sin": 0.0, "cos": 0.5 * math.pi}
TURN = 2 * math.pi
# The scratch region kinds a chain computes in (``plan.chunks``).
VALUES, TURNS, COLUMNS = "t", "k", "sc"
F32 = torch.float32


def fp8_format(node):
    """The 8-bit float format ``node``'s tensor is stored in (its
    ``meta["dtype"]``), or ``None`` when it is stored in its value's type."""
    stored = node.meta.get("dtype") if isinstance(node, Node) else None
    if not isinstance(stored, str):
        return None
    fmt = MinifloatDtype.parse(stored)
    return fmt if fmt is not None and fmt.bits == 8 else None


def nl_dtype(node, dtype=None):
    """The NKI type a tensor of ``node`` is held in: the 8-bit float it is
    stored in, else ``dtype`` (its value's by default) as NKI carries it.

    Raises:
        NotImplementedError: An 8-bit float NKI has no type for.
    """
    fmt = fp8_format(node)
    if fmt is None:
        return NL_DTYPES[node.value.dtype if dtype is None else dtype]
    key = (fmt.ebits, fmt.ieee)
    if key not in NL_FP8:
        raise NotImplementedError(f"{node.name}: {fmt.name} on chip")
    return NL_FP8[key]


def space(alloc):
    """The memory level of ``voyager.alloc`` node ``alloc``."""
    level = alloc.args[2] if len(alloc.args) > 2 else MemoryLevel.DRAM
    return MemoryLevel(level)


def is_on_chip(value) -> bool:
    """Whether node ``value`` names an on-chip buffer or a window of one."""
    while isinstance(value, Node):
        if value.target is voyager.alloc.default:
            return space(value) != MemoryLevel.DRAM
        if value.op == "placeholder":
            return getattr(value, "on_chip", False)
        if value.target not in VIEWS:
            return False
        value = value.args[0]
    return False


def _binary(a, op, b):
    """``a op b`` of two ints or expressions: an int when both are."""
    if isinstance(a, int) and isinstance(b, int):
        return {
            "+": operator.add,
            "-": operator.sub,
            "*": operator.mul,
            "//": operator.floordiv,
            "%": operator.mod,
        }[op](a, b)
    return f"({a} {op} {b})"


def _sum(terms):
    """The sum of ``terms``, ints or expressions, dropping zeros."""
    total = 0
    for term in terms:
        if term != 0:
            total = _binary(total, "+", term) if total != 0 else term
    return total


def _same(a, b):
    """The condition that ``a`` and ``b`` (ints or expressions) are equal:
    a bool when both are ints."""
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    return f"{a} == {b}"


def _keeps_value(before, after):
    """Whether a cast from dtype ``before`` to ``after`` keeps each value,
    rounding a float at most, so the instruction reading the cast may read
    its source: between floats, an integer or boolean to a float, a boolean
    to anything, an integer to one as wide or wider (int64 is carried as
    int32)."""
    if before == after or before == torch.bool:
        return True
    if after.is_floating_point:
        return True
    if before.is_floating_point or after == torch.bool:
        return False
    widths = {torch.int64: 32}
    width = widths.get(after, torch.iinfo(after).bits)
    return width >= widths.get(before, torch.iinfo(before).bits) and (
        after.is_signed or not before.is_signed
    )


def _hbm_rows(shape, sizes):
    """``(rows, stride)`` of each run of rows of the ``sizes`` window of an
    HBM tensor of ``shape``, its leading dims: row dims one stride walks,
    the outer one's a whole multiple of the inner one's, are one run."""
    strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
    row_dims = []
    for d in range(len(shape) - 1):
        if sizes[d] <= 1:
            continue
        if row_dims and row_dims[-1][1] == strides[d] * sizes[d]:
            row_dims[-1] = (row_dims[-1][0] * sizes[d], strides[d])
        else:
            row_dims.append((sizes[d], strides[d]))
    return row_dims


class Permuted:
    """``value`` permuted by ``order``, which only a permute undoing it
    reads (``_permuted``)."""

    def __init__(self, value, order):
        self.value, self.order = value, order


def _permuted(node, source):
    """The value permute ``node`` passes on of ``source``: the value a
    permute it undoes held, else ``source`` held permuted (``Permuted``)
    for a later permute to undo.

    Raises:
        NotImplementedError: A permute of a permuted value that does not
            undo it.
    """
    rank = len(node.value.shape)
    order = [d % rank for d in node.args[1]]
    if not isinstance(source, Permuted):
        return Permuted(source, order)
    if [source.order[d] for d in order] != list(range(rank)):
        raise NotImplementedError(f"{node.name}: two permutes in a chain")
    return source.value


def _beneath(node):
    """``node`` beneath every view between (``CHAIN_VIEWS``)."""
    while node.target in CHAIN_VIEWS:
        node = node.args[0]
    return node


def _clamped(value, low, high):
    """``value`` (an int or an expression) clamped to ``low .. high``: an
    int when it is one."""
    if isinstance(value, int):
        return min(max(value, low), high)
    floor = f"({value} if {value} > {low} else {low})"
    return f"({floor} if {floor} < {high} else {high})"


def _pair_of(value):
    """``value``, an int or a pair, as a pair."""
    return tuple(value) if isinstance(value, (list, tuple)) else (value, value)


def _pieces(n, size):
    """``(start, extent)`` of ``n`` cut into pieces of at most ``size``."""
    return [(lo, min(size, n - lo)) for lo in range(0, n, size)]


def row_runs(shape):
    """Boxes -- ``(start, size)`` per dim -- cutting a value of ``shape``
    into runs of at most 128 rows (its leading dims flattened), each cut on
    the outermost leading dims, its last dim whole."""
    shape = tuple(shape) or (1,)
    lead = len(shape) - 1

    def split(box):
        rows = math.prod(size for _, size in box[:lead])
        if rows <= PARTITIONS:
            return [box]
        d = next(d for d in range(lead) if box[d][1] > 1)
        inner = math.prod(box[e][1] for e in range(d + 1, lead))
        step = max(1, PARTITIONS // inner)
        runs = []
        start, size = box[d]
        for lo, extent in _pieces(size, step):
            cut = list(box)
            cut[d] = (start + lo, extent)
            runs += split(tuple(cut))
        return runs

    return split(tuple((0, n) for n in shape))


class Tile:
    """An on-chip buffer of ``slots`` slots of logical ``shape`` and
    ``dtype``, each ``[parts, free]`` elements, named ``var``.

    Under ``ROWS`` the leading dims are flattened into rows and the last dim
    is the columns; row ``r`` lies on partition ``r % 128``, in the
    ``r // 128``-th run of ``cols`` elements of its free dim.  Under
    ``Split`` the first ``lead`` dims are the rows and the others,
    flattened, the columns.  Under
    ``REPLICATED`` the slot is one row, held whole on every partition.
    Under ``Spread`` its elements, row-major, are cut evenly across the
    layout's partitions.  A slot is one array, or in PSUM one per
    ``bank_cols`` elements of its free dim: no array outgrows a PSUM bank.
    ``var`` holds the slot's array, a tuple of the slots' when there are
    several, each a tuple of its banks' when there are several.

    Args:
        bank_cols: The elements of a PSUM bank, per partition, for a PSUM
            tile; ``None`` for an SBUF one.

    Attributes:
        narrow: A ``REPLICATED`` tile an instruction wrote on its one row's
            partition alone, partition 0, so no other holds the row.
        spacing: Elements apart in its arrays: 2 for an 8-bit float in
            PSUM, where TensorE writes one in two bytes; else 1.
        dtype_name: The NKI type its arrays hold.
    """

    def __init__(self, var, shape, slots, layout, dtype, bank_cols=None):
        self.var, self.slots, self.layout = var, slots, layout
        self.dtype = dtype
        self.shape = tuple(shape) or (1,)
        self.lead = len(self.shape) - 1
        if isinstance(layout, Split):
            self.lead = layout.lead
        self.rows = math.prod(self.shape[: self.lead])
        self.cols = math.prod(self.shape[self.lead :])
        self.narrow = False
        if isinstance(layout, Spread):
            self.parts = layout.parts
            self.free = math.prod(self.shape) // layout.parts
        elif layout == REPLICATED:
            if self.rows != 1:
                raise NotImplementedError(f"{shape}: replicated, many rows")
            self.parts, self.free = PARTITIONS, self.cols
        else:
            self.parts = min(self.rows, PARTITIONS)
            self.free = math.ceil(self.rows / PARTITIONS) * self.cols
        self.bank_cols = bank_cols or self.free
        self.banks = math.ceil(self.free / self.bank_cols)
        self.spacing = 1
        self.dtype_name = NL_DTYPES.get(dtype)

    @property
    def spread(self):
        return isinstance(self.layout, Spread)

    def alias(self, shape):
        """The same buffer seen as logical ``shape``: the same rows and
        columns (or, cut across the partitions, the same elements)."""
        tile = Tile.__new__(Tile)
        tile.__dict__.update(self.__dict__)
        tile.shape = tuple(shape)
        tile.lead = len(tile.shape) - 1
        tile.rows = math.prod(tile.shape[:-1])
        tile.cols = tile.shape[-1]
        return tile

    def bank_free(self, bank):
        """The free elements of bank ``bank``'s array."""
        return min(self.bank_cols, self.free - bank * self.bank_cols)

    def array(self, slot, bank=0):
        """The array of slot ``slot`` (an int or an expression) and bank
        ``bank``."""
        array = self.var if self.slots == 1 else f"{self.var}[{slot}]"
        return array if self.banks == 1 else f"{array}[{bank}]"


class Hbm:
    """An HBM tensor of logical ``shape``, row-major, named ``var``: a
    kernel ``argument`` it reads, or a result it allocates."""

    def __init__(self, var, shape, argument, node=None):
        self.var, self.argument = var, argument
        self.shape = tuple(shape) or (1,)
        self.node = node


class HbmWindow:
    """A window of HBM tensor ``tensor`` (an ``Hbm``) from ``starts``, its
    rank's, which the program passes as a view: the kernel moves the
    tensor's elements there."""

    def __init__(self, tensor, starts):
        self.tensor, self.starts = tensor, starts


def _host_window(node):
    """Whether ``node`` is a window of an HBM tensor the program takes (a
    host ``voyager.subview`` of whole steps, no dim dropped, at a start
    known as it is written)."""
    if node.op != "call_function" or node.target is not voyager.subview.default:
        return False
    src, offsets, sizes, strides, *rest = node.args
    squeeze = rest[0] if rest else node.kwargs.get("squeeze_dim")
    return (
        not is_on_chip(src)
        and not squeeze
        and all(s == 1 for s in strides)
        and all(isinstance(o, int) for o in offsets)
    )


class View:
    """A window of slot ``slot`` of a ``Tile``: ``starts`` (ints or
    expressions) and ``sizes`` per dim of the tile's shape, ``dims`` the
    tile dim each dim of the view is (a squeezed dim is dropped; ``None`` a
    unit dim the tile has not), ``slotted`` when the view still holds every
    slot, its slot dim leading."""

    def __init__(self, tile, slot, starts, sizes, dims, slotted=False):
        self.tile, self.slot = tile, slot
        self.starts, self.sizes = tuple(starts), tuple(sizes)
        self.dims, self.slotted = tuple(dims), slotted

    @property
    def shape(self):
        return tuple(1 if d is None else self.sizes[d] for d in self.dims)

    def whole(self):
        """Whether the view is all of its slot."""
        return all(s == 0 for s in self.starts) and (
            self.sizes == self.tile.shape
        )

    def span(self):
        """``(row, rows, col, cols)`` of the window in the tile's rows and
        columns, ``row`` and ``col`` ints or expressions.

        Raises:
            NotImplementedError: The window's rows are not one run.
        """
        shape, starts, sizes = self.tile.shape, self.starts, self.sizes
        lead = self.tile.lead
        row, inner = 0, False
        for d in range(lead):
            if inner and sizes[d] != shape[d]:
                raise NotImplementedError(f"{sizes} of {shape}: split rows")
            inner = inner or sizes[d] > 1
            row = _binary(_binary(row, "*", shape[d]), "+", starts[d])
        col, inner = 0, False
        for d in range(lead, len(shape)):
            if inner and sizes[d] != shape[d]:
                raise NotImplementedError(f"{sizes} of {shape}: split columns")
            inner = inner or sizes[d] > 1
            col = _binary(_binary(col, "*", shape[d]), "+", starts[d])
        return row, math.prod(sizes[:lead]), col, math.prod(sizes[lead:])

    def moved(self, dim, start, count):
        """The view with dim ``dim``'s window moved ``start`` on and cut to
        ``count`` elements."""
        starts, sizes = list(self.starts), list(self.sizes)
        starts[dim] = _binary(starts[dim], "+", start)
        sizes[dim] = count
        return View(self.tile, self.slot, starts, sizes, self.dims)

    def columns(self, start, count):
        """Columns ``start .. start + count`` of the view."""
        return self.moved(len(self.tile.shape) - 1, start, count)

    def rows(self, start, count):
        """Rows ``start .. start + count`` of the view, whose rows are one
        dim."""
        lead = len(self.tile.shape) - 1
        dim = next((d for d in range(lead) if self.sizes[d] > 1), lead - 1)
        return self.moved(dim, start, count)

    def runs(self):
        """The view cut into its runs of at most 128 rows, each a view."""
        _, rows, _, _ = self.span()
        if rows <= PARTITIONS or self.tile.layout == REPLICATED:
            return [self]
        lead = self.tile.lead
        dim = next(d for d in range(lead) if self.sizes[d] > 1)
        inner = math.prod(self.tile.shape[dim + 1 : lead])
        step = PARTITIONS // inner
        return [
            self.moved(dim, low, min(step, self.sizes[dim] - low))
            for low in range(0, self.sizes[dim], step)
        ]


def subview(src, offsets, sizes, squeeze=()):
    """``voyager.subview`` of on-chip view ``src``; the window's own dims
    are those of ``src``'s shape, a slotted view's slot dim first."""
    offsets, sizes = list(offsets), list(sizes)
    slot = src.slot
    if src.slotted:
        slot, size = offsets.pop(0), sizes.pop(0)
        if size != 1:
            raise NotImplementedError("a window of several slots")
        squeeze = [d - 1 for d in squeeze if d != 0]
    starts, extents = list(src.starts), list(src.sizes)
    for i, d in enumerate(src.dims):
        if d is None:
            continue
        starts[d] = _binary(starts[d], "+", offsets[i])
        extents[d] = sizes[i]
    dims = [d for i, d in enumerate(src.dims) if i not in squeeze]
    return View(src.tile, slot, starts, extents, dims)


def reshape(src, shape):
    """On-chip view ``src`` viewed as ``shape``: the same window, its unit
    dims added or dropped, or, a whole slot, its rows regrouped (the same
    rows and columns) or, cut across the partitions, any shape of its
    elements."""
    shape = tuple(shape)
    if src.slotted:
        tile = src.tile
        if tile.shape == shape[1:] and tile.slots == shape[0]:
            return src
        raise NotImplementedError(f"a slotted buffer viewed as {shape}")
    kept = [d for d in src.dims if d is not None and src.sizes[d] != 1]
    if [s for s in shape if s != 1] != [src.sizes[d] for d in kept]:
        return _regrouped(src, shape)
    dims, i = [], 0
    for size in shape:
        if size == 1:
            # A unit dim is any of the tile's or none.
            dims.append(None)
        else:
            dims.append(kept[i])
            i += 1
    return View(src.tile, src.slot, src.starts, src.sizes, dims)


def _regrouped(src, shape):
    """``src`` viewed as ``shape``: a whole slot of a tile cut across the
    partitions as any shape of its elements; else a window of one run of
    rows and one run of columns (``View.span``) as a regrouping of those
    rows keeping those columns.

    Raises:
        NotImplementedError: The view moves elements across rows and
            columns, or a window of a tile cut across the partitions.
    """
    tile = src.tile
    rows, cols = math.prod(shape[:-1]), shape[-1] if shape else 1
    if tile.spread:
        if not src.whole():
            raise NotImplementedError(f"{src.shape} viewed as {shape}")
        alias = tile.alias(shape)
        rank = len(alias.shape)
        return View(alias, src.slot, (0,) * rank, alias.shape, range(rank))
    row, span_rows, col, span_cols = src.span()
    if (rows, cols) != (span_rows, span_cols):
        raise NotImplementedError(f"{src.shape} viewed as {shape}")
    if src.whole() and len(shape) >= 1:
        alias = tile.alias(shape)
        rank = len(alias.shape)
        return View(alias, src.slot, (0,) * rank, alias.shape, range(rank))
    if [n for n in shape if n != 1] != [n for n in (rows, cols) if n != 1]:
        raise NotImplementedError(f"{src.shape} of a slot viewed as {shape}")
    # The run as a window of the slot seen as its rows and columns.
    flat = tile.alias((tile.rows, tile.cols))
    window = View(flat, src.slot, (row, col), (rows, cols), (0, 1))
    return reshape(window, shape)


class OpRef:
    """The value op ``node`` of an elementwise chain computes."""

    def __init__(self, node):
        self.node = node


class Regions:
    """The scratch regions of one chain (``plan.chunks``), each a ``Tile``
    keyed by ``(kind, columns)``, handing out their slots: a slot is held
    until released, so a value a later op reads is never overwritten.

    Args:
        name: The op the regions belong to, for errors.
        tiles: ``{(kind, columns): Tile}``.
    """

    def __init__(self, name, tiles):
        self.name, self.tiles = name, tiles
        self.held = set()
        self.turns = {}

    @classmethod
    def of(cls, op, env):
        """The regions ``with_scratch`` node ``op`` names (``op.<kind>_<cols>``
        each), as bound in ``env``."""
        tiles = {}
        for name, buffer in op.kwargs.get("scratch", {}).items():
            kind, cols = name.split(".")[-1].rsplit("_", 1)
            tiles[kind, int(cols)] = env[buffer].tile
        return cls(op.name, tiles)

    def tile(self, kind, cols):
        """The region of ``kind`` and ``cols`` columns.

        Raises:
            NotImplementedError: The op has no such region.
        """
        tile = self.tiles.get((kind, cols))
        if tile is None:
            raise NotImplementedError(
                f"{self.name}: no {kind} scratch of {cols} columns"
            )
        return tile

    def take(self, kind, cols):
        """``(tile, slot)``: the next free slot of the region of ``kind``
        and ``cols`` columns, held until released.

        Raises:
            NotImplementedError: Every slot holds a live value.
        """
        tile = self.tile(kind, cols)
        turn = self.turns.get(tile.var, 0)
        for n in range(tile.slots):
            slot = (turn + n) % tile.slots
            if (tile.var, slot) not in self.held:
                self.held.add((tile.var, slot))
                self.turns[tile.var] = slot + 1
                return tile, slot
        raise NotImplementedError(
            f"{self.name}: more live {kind} values than its {tile.slots} slots"
        )

    def release(self, taken):
        """Free the slot ``taken`` (``take``'s)."""
        tile, slot = taken
        self.held.discard((tile.var, slot))


class WholeRows:
    """A region slot ``taken`` holding a value made before a chain, whole
    rows of it, which a chunk reads at its own columns."""

    def __init__(self, taken):
        self.taken = taken


class Written:
    """The access pattern ``access`` of a chunk of a value an earlier op of
    a chain wrote into its destination, where a later op reads it."""

    def __init__(self, access):
        self.access = access


class Chunk:
    """The part of an elementwise result one instruction computes.

    Attributes:
        shape: The result's logical shape.
        box: ``(start, size)`` per dim of ``shape``, for a result in rows;
            ``None`` for one cut across the partitions.
        lo: The first of each partition's elements, for a result cut across
            the partitions.
        cols: The columns (elements per partition) it covers.
        parts: The partitions it computes on.
        first: The first of them, an int or an expression.
    """

    def __init__(self, shape, box, lo, cols, parts, first):
        self.shape, self.box, self.lo, self.cols = shape, box, lo, cols
        self.parts, self.first = parts, first


class KernelWriter:
    """One kernel's NKI source, written from its nodes of the bufferized
    graph ``gm``.

    Args:
        gm: The bufferized graph.
        nodes: The kernel's top-level nodes of ``gm``, in order.
        psum_bank_bytes: Bytes of a PSUM bank, per partition
            (``TrainiumConfig.psum_bank_bytes``).

    Attributes:
        reads: The HBM tensors the kernel reads, its arguments, in order.
        writes: The HBM tensors it allocates and returns, in order.
        lines: The body, statement by statement.
    """

    def __init__(self, gm, nodes, psum_bank_bytes):
        self.psum_bank_bytes = psum_bank_bytes
        self.reads, self.writes, self.results = [], [], []
        # The kernel's argument names, one per read, the ``Hbm`` of each
        # read, and the reads it stores into, which it returns copied
        # (``_write_into_argument``).
        self.read_vars, self.arguments = [], {}
        self.written_arguments = set()
        self.lines = []
        self.count = 0
        self.depth = 1
        # The compute ops a store has written, of the graph being written.
        self.stored = set()
        # The destinations of the stored results of each op of several,
        # by result index (``_store_result``).
        self.result_stores = {}
        env = {}
        for node in nodes:
            for arg in node.all_input_nodes:
                if arg in env or arg in nodes:
                    continue
                if isinstance(getattr(arg, "value", None), torch.Tensor):
                    env[arg] = self._read(arg)
                else:
                    # A subgraph a loop, cond or op names.
                    env[arg] = arg.target
            self._write(gm, node, env)

    # ------------------------------------------------------------------
    # Statements
    # ------------------------------------------------------------------

    def _name(self, prefix="v"):
        self.count += 1
        return f"{prefix}{self.count}"

    def _emit(self, line):
        self.lines.append("    " * self.depth + line)

    def _bind(self, expression):
        """``expression`` as is when it is an int, else bound to a
        variable."""
        if isinstance(expression, int):
            return expression
        var = self._name()
        self._emit(f"{var} = {expression}")
        return var

    def _assert(self, condition, message):
        """``condition`` checked as the kernel is written when it is known
        then, else on every step the kernel runs."""
        if isinstance(condition, bool):
            if not condition:
                raise NotImplementedError(message)
            return
        self._emit(f"assert {condition}, {message!r}")

    def _read(self, node):
        """The kernel argument holding HBM tensor ``node``, once per
        tensor; a window of an HBM tensor the program takes (a host
        ``voyager.subview``), its tensor's argument and the window's start
        (``HbmWindow``)."""
        if _host_window(node):
            source, offsets = node.args[0], node.args[1]
            return HbmWindow(self._read(source), list(offsets))
        if node not in self.arguments:
            self.reads.append(node)
            self.read_vars.append(f"in{len(self.reads) - 1}")
            var = self.read_vars[-1]
            self.arguments[node] = Hbm(var, node.value.shape, True, node)
        return self.arguments[node]

    def _write_into_argument(self, hbm):
        """Make argument ``hbm``, which the kernel stores into, a result:
        at the kernel's start a copy of it the kernel allocates, which its
        stores and every access after the first store use, and which it
        returns for the program to copy back (``written_arguments``)."""
        name = f"out{len(self.writes)}"
        self.writes.append(hbm.node)
        self.results.append(name)
        self.written_arguments.add(hbm.node)
        dtype = nl_dtype(hbm.node)
        whole = math.prod(hbm.shape)
        pattern = [[whole, 1], [1, whole]]
        self.lines[0:0] = [
            f"    {name} = nl.ndarray({hbm.shape}, dtype={dtype}, "
            "buffer=nl.shared_hbm)",
            f"    nisa.dma_copy(dst={name}.ap(pattern={pattern}, offset=0), "
            f"src={hbm.var}.ap(pattern={pattern}, offset=0))",
        ]
        hbm.var, hbm.argument = name, False

    def _arg(self, arg, env):
        """A scalar argument: an int, or an expression of the kernel's
        variables."""
        if isinstance(arg, Node):
            return env[arg]
        if isinstance(arg, (list, tuple)):
            return [self._arg(a, env) for a in arg]
        return arg

    # ------------------------------------------------------------------
    # Access patterns
    # ------------------------------------------------------------------

    def ap(self, view, parts=None, first=0):
        """The access pattern of on-chip ``view``: ``[[free, rows], [1,
        cols]]`` within one run of 128 rows, ``[[free, 128], [cols, runs],
        [1, cols]]`` over several; a replicated tile's one row read on
        ``parts`` partitions (its own one by default) from ``first`` on; a
        tile cut across the partitions all of it."""
        tile = view.tile
        if tile.spread:
            return self.spread_ap(view, 0, tile.free)
        row, rows, col, cols = view.span()
        if tile.layout == REPLICATED:
            array = tile.array(view.slot)
            pattern = [[tile.free, parts or rows], [1, cols]]
            offset = _sum([_binary(first, "*", tile.free), col])
            return f"{array}.ap(pattern={pattern}, offset={offset})"
        run = _binary(row, "//", PARTITIONS)
        base = _binary(_binary(run, "*", tile.cols), "+", col)
        first = _binary(row, "%", PARTITIONS)
        if rows <= PARTITIONS:
            last = _binary(_binary(row, "+", rows - 1), "//", PARTITIONS)
            self._assert(
                _same(run, last),
                f"rows {rows} of {tile.var} cross a run of 128",
            )
            width = cols
        else:
            if rows % PARTITIONS:
                raise NotImplementedError(f"{rows} rows: not whole runs")
            self._assert(
                _same(first, 0), f"rows of {tile.var} not from a run's start"
            )
            width = (rows // PARTITIONS - 1) * tile.cols + cols
        bank, base = self._bank(tile, base, width)
        # Elements ``spacing`` apart (an 8-bit float in PSUM).
        step = tile.spacing
        free = tile.bank_free(bank) * step
        base = _binary(base, "*", step)
        array = tile.array(view.slot, bank)
        if rows <= PARTITIONS:
            offset = _sum([_binary(first, "*", free), base])
            pattern = [[free, rows], [step, cols]]
            return f"{array}.ap(pattern={pattern}, offset={offset})"
        pattern = [
            [free, PARTITIONS],
            [tile.cols * step, rows // PARTITIONS],
            [step, cols],
        ]
        return f"{array}.ap(pattern={pattern}, offset={base})"

    def spread_ap(self, view, lo, cols):
        """Each partition's elements ``lo .. lo + cols`` of ``view``, all of
        a tile cut across the partitions.

        Raises:
            NotImplementedError: ``view`` is part of its slot.
        """
        tile = view.tile
        if not view.whole():
            raise NotImplementedError(
                f"{tile.var}: part of a tile cut across the partitions"
            )
        pattern = [[tile.free, tile.parts], [1, cols]]
        return f"{tile.array(view.slot)}.ap(pattern={pattern}, offset={lo})"

    @staticmethod
    def first_partition(view):
        """The partition ``view``'s first row lies on: an int or an
        expression; ``None`` for a replicated tile, on every one."""
        if view.tile.layout == REPLICATED:
            return None
        if view.tile.spread:
            return 0
        row, _, _, _ = view.span()
        return _binary(row, "%", PARTITIONS)

    @staticmethod
    def _bank(tile, start, width):
        """``(bank, start in it)`` of the ``width`` free elements of
        ``tile`` from ``start`` on.

        Raises:
            NotImplementedError: They cross a PSUM bank, or their start is
                not known as the kernel is written in a tile of several.
        """
        if tile.banks == 1:
            return 0, start
        if not isinstance(start, int):
            raise NotImplementedError(
                f"{tile.var}: a window of a PSUM tile of {tile.banks} banks "
                "from a start known only at run time"
            )
        bank = start // tile.bank_cols
        if (start + width - 1) // tile.bank_cols != bank:
            raise NotImplementedError(
                f"{tile.var}: a window of {width} elements from {start} "
                f"crosses a PSUM bank of {tile.bank_cols}"
            )
        return bank, start - bank * tile.bank_cols

    def hbm_ap(self, hbm, offsets, sizes, parts=None):
        """The access pattern of the ``sizes`` window of ``hbm`` at
        ``offsets``, cut like an on-chip window of its rows and columns
        (``ap``); a replicated one reads its row on ``parts``
        partitions."""
        shape = hbm.shape
        strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
        offset = _sum([_binary(o, "*", s) for o, s in zip(offsets, strides)])
        lead = [d for d in range(len(shape) - 1) if sizes[d] > 1]
        row_dims = _hbm_rows(shape, sizes)
        cols = sizes[-1]
        if parts is not None:
            pattern = [[0, parts], [1, cols]]
        elif not lead:
            pattern = [[cols, 1], [1, cols]]
        elif len(row_dims) > 1:
            raise NotImplementedError(f"{sizes} of {shape}: several row dims")
        else:
            ((rows, stride),) = row_dims
            if rows <= PARTITIONS:
                pattern = [[stride, rows], [1, cols]]
            else:
                pattern = [
                    [stride, PARTITIONS],
                    [stride * PARTITIONS, rows // PARTITIONS],
                    [1, cols],
                ]
        return f"{hbm.var}.ap(pattern={pattern}, offset={offset})"

    def _split_partial_run(self, hbm, view, offsets, load):
        """Move a window of more than 128 rows of a tile in rows, not whole
        runs of 128, as its whole runs and the rows after them, each one
        ``_move``; returns whether it did.  The cut is on the window's
        outermost row dim, whose inner rows divide 128.

        Raises:
            NotImplementedError: Its whole runs end inside that dim's rows.
        """
        tile = view.tile
        if tile.spread or tile.layout == REPLICATED:
            return False
        _, rows, _, _ = view.span()
        if rows <= PARTITIONS or rows % PARTITIONS == 0:
            return False
        position = next(
            i
            for i, d in enumerate(view.dims)
            if d is not None and d < tile.lead and view.sizes[d] > 1
        )
        dim = view.dims[position]
        inner = rows // view.sizes[dim]
        if PARTITIONS % inner:
            raise NotImplementedError(
                f"{tile.var}: {rows} rows cut into whole runs mid-row"
            )
        whole = rows // PARTITIONS * PARTITIONS // inner
        hbm_dim = position + len(hbm.shape) - len(view.shape)
        for start, count in ((0, whole), (whole, view.sizes[dim] - whole)):
            moved = list(offsets)
            moved[hbm_dim] = _binary(offsets[hbm_dim], "+", start)
            self._move(hbm, view.moved(dim, start, count), moved, load)
        return True

    def _padded_load(self, hbm, view, offsets, pad, value):
        """A padded ``async_load`` into whole slot ``view``: the slot set to
        ``value``, then the part of the block -- ``pad`` elements before
        ``offsets`` on, as long as the slot -- that lies inside ``hbm``
        copied to where it lands in the slot, by one ``dma_copy`` taken only
        when that part is not empty.  Its extents are worked out at run
        time.

        Raises:
            NotImplementedError: ``view`` is part of its slot, cut across
                the partitions or replicated, or the padding is on a dim of
                its rows.
        """
        tile = view.tile
        if (
            not view.whole()
            or tile.spread
            or tile.layout == REPLICATED
            or len(hbm.shape) != len(tile.shape)
        ):
            raise NotImplementedError(f"{tile.var}: a padded load of it")
        lead = tile.lead
        if any(pad[d] for d in range(lead)):
            raise NotImplementedError(f"{tile.var}: padding on a row dim")
        self.memset(view, value=float(value), engine="vector_engine")
        shape = hbm.shape
        strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
        lows, moved, landed = [], [], []
        for d in range(lead, len(shape)):
            first = self._bind(_binary(offsets[d], "-", pad[d]))
            low = self._bind(_clamped(first, 0, shape[d]))
            high = _clamped(_binary(first, "+", tile.shape[d]), 0, shape[d])
            lows.append(low)
            moved.append(self._bind(_binary(high, "-", low)))
            landed.append(_binary(low, "-", first))
        rows = math.prod(tile.shape[:lead])
        row_offset = _sum(
            [_binary(offsets[d], "*", strides[d]) for d in range(lead)]
        )
        row_dims = [d for d in range(lead) if tile.shape[d] > 1]
        row_stride = strides[row_dims[-1]] if row_dims else 0
        if any(
            strides[a] != strides[b] * tile.shape[b]
            for a, b in zip(row_dims, row_dims[1:])
        ):
            raise NotImplementedError(f"{tile.var}: rows not one HBM stride")
        if rows > PARTITIONS and rows % PARTITIONS:
            raise NotImplementedError(f"{rows} rows: not whole runs")
        if rows <= PARTITIONS:
            chip, far = [[tile.free, rows]], [[row_stride, rows]]
        else:
            runs = rows // PARTITIONS
            chip = [[tile.free, PARTITIONS], [tile.cols, runs]]
            far = [[row_stride, PARTITIONS], [row_stride * PARTITIONS, runs]]
        chip_offset, far_offset = 0, row_offset
        for i, d in enumerate(range(lead, len(shape))):
            col_stride = math.prod(tile.shape[d + 1 :])
            chip.append([col_stride, moved[i]])
            far.append([strides[d], moved[i]])
            chip_offset = _sum(
                [chip_offset, _binary(landed[i], "*", col_stride)]
            )
            far_offset = _sum([far_offset, _binary(lows[i], "*", strides[d])])
        chip = "[" + ", ".join(f"[{a}, {b}]" for a, b in chip) + "]"
        far = "[" + ", ".join(f"[{a}, {b}]" for a, b in far) + "]"
        condition = " and ".join(
            f"{m} > 0" for m in moved if not isinstance(m, int)
        )
        if any(isinstance(m, int) and m <= 0 for m in moved):
            return
        if condition:
            self._emit(f"if {condition}:")
            self.depth += 1
        self._emit(
            f"nisa.dma_copy(dst={tile.array(view.slot)}.ap(pattern={chip}, "
            f"offset={chip_offset}), src={hbm.var}.ap(pattern={far}, "
            f"offset={far_offset}))"
        )
        if condition:
            self.depth -= 1

    def _split_dma(self, hbm, offsets, sizes, view):
        """``(on-chip, HBM)`` access patterns of a DMA moving whole slot
        ``view`` of a ``Split`` tile -- its first ``lead`` dims the rows,
        the others the columns -- and the ``sizes`` window of ``hbm`` at
        ``offsets``: the rows one HBM stride apart, cut into runs of 128,
        the columns each HBM dim of them (contiguous ones merged), walked
        alike on both sides.

        Raises:
            NotImplementedError: ``view`` is part of its slot, its rows are
                not one HBM stride apart or not whole runs of 128.
        """
        tile = view.tile
        if not view.whole() or len(sizes) != len(tile.shape):
            raise NotImplementedError(
                f"{tile.var}: a window {view.shape} of a split tile moved"
            )
        shape, lead = hbm.shape, tile.lead
        strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
        offset = _sum([_binary(o, "*", s) for o, s in zip(offsets, strides)])
        row_dims = [(sizes[d], strides[d]) for d in range(lead) if sizes[d] > 1]
        while len(row_dims) > 1 and row_dims[-2][1] == (
            row_dims[-1][1] * row_dims[-1][0]
        ):
            (outer, _), (inner, stride) = row_dims[-2:]
            row_dims[-2:] = [(outer * inner, stride)]
        if len(row_dims) > 1:
            raise NotImplementedError(f"{sizes} of {shape}: several row dims")
        rows, row_stride = row_dims[0] if row_dims else (1, 0)
        col_dims = []
        for d in range(lead, len(shape)):
            if sizes[d] == 1:
                continue
            if col_dims and col_dims[-1][1] == strides[d] * sizes[d]:
                count, _ = col_dims[-1]
                col_dims[-1] = (count * sizes[d], strides[d])
            else:
                col_dims.append((sizes[d], strides[d]))
        col_dims = col_dims or [(1, 1)]
        chip_cols, inner = [], 1
        for count, _ in reversed(col_dims):
            chip_cols.insert(0, [inner, count])
            inner *= count
        hbm_cols = [[stride, count] for count, stride in col_dims]
        if rows <= PARTITIONS:
            chip = [[tile.free, rows]] + chip_cols
            far = [[row_stride, rows]] + hbm_cols
        elif rows % PARTITIONS:
            raise NotImplementedError(f"{rows} rows: not whole runs")
        else:
            runs = rows // PARTITIONS
            chip = [[tile.free, PARTITIONS], [tile.cols, runs]] + chip_cols
            far = [
                [row_stride, PARTITIONS],
                [row_stride * PARTITIONS, runs],
            ] + hbm_cols
        array = tile.array(view.slot)
        return (
            f"{array}.ap(pattern={chip}, offset=0)",
            f"{hbm.var}.ap(pattern={far}, offset={offset})",
        )

    def _spread_dmas(self, hbm, offsets, sizes, view):
        """``(on-chip, HBM)`` access patterns of the DMAs moving whole slot
        ``view`` of a tile cut across the partitions and the ``sizes``
        window of ``hbm`` at ``offsets``.  The window is a run of
        contiguous blocks in HBM -- its trailing dims from its first cut
        one -- and each partition's run is part of a block or whole blocks
        along the window's innermost other dim: one DMA per element of the
        window's other dims, on the partitions it holds.

        Raises:
            NotImplementedError: ``view`` is part of its slot, or a
                partition's run is not part of one block nor whole blocks
                of the innermost other dim.
        """
        tile = view.tile
        if not view.whole():
            raise NotImplementedError(
                f"{tile.var}: part of a tile cut across the partitions"
            )
        shape = hbm.shape
        strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
        cut = max(
            (d for d in range(len(shape)) if sizes[d] != shape[d]), default=0
        )
        block = math.prod(sizes[cut:])
        outer = [d for d in range(cut) if sizes[d] > 1]
        if block % tile.free == 0:
            parts = block // tile.free
            chip = [[tile.free, parts], [1, tile.free]]
            far = chip
        elif tile.free % block == 0 and outer:
            # A partition holds ``per`` blocks, consecutive along the
            # innermost other dim, which the DMA walks with its stride.
            inner = outer.pop()
            per = tile.free // block
            if sizes[inner] % per:
                raise NotImplementedError(
                    f"{sizes} of {shape}: runs of {tile.free} across "
                    f"{sizes[inner]} blocks of {block}"
                )
            parts = sizes[inner] // per
            stride = strides[inner]
            chip = [[tile.free, parts], [block, per], [1, block]]
            far = [[stride * per, parts], [stride, per], [1, block]]
        else:
            raise NotImplementedError(
                f"{sizes} of {shape}: runs of {tile.free} across blocks of "
                f"{block}"
            )
        dmas = []
        for index in range(math.prod(sizes[d] for d in outer)):
            moved = list(offsets)
            rest = index
            for d in reversed(outer):
                moved[d] = _binary(offsets[d], "+", rest % sizes[d])
                rest //= sizes[d]
            offset = _sum([_binary(o, "*", s) for o, s in zip(moved, strides)])
            first = index * parts * tile.free
            dmas.append(
                (
                    f"{tile.array(view.slot)}.ap(pattern={chip}, "
                    f"offset={first})",
                    f"{hbm.var}.ap(pattern={far}, offset={offset})",
                )
            )
        return dmas

    @staticmethod
    def _window(hbm, view):
        """The sizes, per dim of ``hbm``, of the window on-chip ``view``
        moves: its shape, padded with leading unit dims.

        Raises:
            NotImplementedError: ``view`` has more dims than ``hbm``.
        """
        shape = view.shape
        if len(shape) > len(hbm.shape):
            raise NotImplementedError(
                f"a tile of {shape} moved to or from HBM {hbm.shape}"
            )
        return (1,) * (len(hbm.shape) - len(shape)) + tuple(shape)

    def _operand(self, value, dst):
        """A constant as is, a tile by its access pattern, read on the
        partitions ``dst`` is written on (``_read_ap``)."""
        if isinstance(value, (int, float)):
            return repr(value)
        return self._read_ap(value, dst)

    def _read_ap(self, view, dst):
        """The access pattern of on-chip ``view`` read by an instruction
        writing ``dst``: a replicated tile's row on ``dst``'s partitions."""
        if view.tile.layout != REPLICATED:
            return self.ap(view)
        _, rows, _, _ = dst.span()
        first = self.first_partition(dst) or 0
        if view.tile.narrow and (rows > 1 or first != 0):
            raise NotImplementedError(
                f"{view.tile.var}: a row partition 0 holds, read elsewhere"
            )
        return self.ap(view, rows, first)

    # ------------------------------------------------------------------
    # The graph's nodes
    # ------------------------------------------------------------------

    def _write(self, gm, node, env):
        """Write ``node`` of ``gm``, binding its value in ``env``."""
        if node.op in ("placeholder", "output"):
            return
        if node.op == "get_attr":
            # A subgraph a loop, cond or op names: written where it runs.
            env[node] = node.target
            return
        target = node.target
        if target is voyager.alloc.default:
            env[node] = self._alloc(node)
        elif target is voyager.subview.default:
            src, offsets, sizes, strides, *rest = node.args
            squeeze = rest[0] if rest else node.kwargs.get("squeeze_dim")
            if any(s != 1 for s in strides):
                raise NotImplementedError(f"{node.name}: a strided window")
            if not isinstance(env[src], View):
                raise NotImplementedError(f"{node.name}: a window of HBM")
            offsets = [self._arg(o, env) for o in offsets]
            env[node] = subview(env[src], offsets, sizes, list(squeeze or ()))
        elif target in VIEWS and isinstance(env.get(node.args[0]), View):
            env[node] = reshape(env[node.args[0]], node.args[1])
        elif target in (
            voyager.async_load.default,
            voyager.async_store.default,
        ):
            self._dma(node, env)
        elif target is voyager.insert.default:
            self._write_insert(gm, node, env)
        elif target is voyager.delinearize_index.default:
            env[node] = self._delinearize(self._arg(node.args[0], env), node)
        elif target is operator.getitem:
            parent = env[node.args[0]]
            # A result of an op written where its stores take it.
            env[node] = node if parent is node.args[0] else parent[node.args[1]]
        elif target in SCALAR_OPS:
            a, b = (self._arg(x, env) for x in node.args)
            if isinstance(a, int) and isinstance(b, int):
                env[node] = int(target(a, b))
            else:
                env[node] = self._bind(f"({a} {SCALAR_OPS[target]} {b})")
        elif target is torch.sym_ite:
            b, t, f = (self._arg(x, env) for x in node.args)
            env[node] = self._bind(f"({t} if {b} else {f})")
        elif target is torch.ops.higher_order.while_loop:
            self._loop(gm, node, env)
        elif target is torch.ops.higher_order.cond:
            self._cond(gm, node, env)
        else:
            # A compute op: written where a store takes its value
            # (``_write_insert``).
            env[node] = node

    def _delinearize(self, linear, node):
        """``voyager.delinearize_index``: ``linear``'s coordinates in the
        node's basis, the last fastest."""
        basis = list(node.args[1])
        coordinates = []
        for d in range(len(basis)):
            inner = math.prod(basis[d + 1 :])
            coordinate = _binary(_binary(linear, "//", inner), "%", basis[d])
            coordinates.append(self._bind(coordinate))
        return coordinates

    def _alloc(self, node):
        """An allocation: an HBM result the kernel returns, or an on-chip
        buffer laid out as its builder stated."""
        shape, dtype = list(node.args[0]), node.args[1]
        if space(node) == MemoryLevel.DRAM:
            name = f"out{len(self.writes)}"
            self.writes.append(node)
            self.results.append(name)
            self._emit(
                f"{name} = nl.ndarray({tuple(shape)}, dtype="
                f"{nl_dtype(node, dtype)}, buffer=nl.shared_hbm)"
            )
            return Hbm(name, shape, False)
        layout = node.meta.get(LAYOUT_META)
        if layout is None:
            raise NotImplementedError(
                f"{node.name}: an on-chip buffer its builder gave no layout"
            )
        slots = node.args[3] if len(node.args) > 3 else 1
        bank_cols = None
        spacing = 1
        if space(node) == MemoryLevel.LOCAL:
            # TensorE writes an 8-bit float into PSUM two bytes apart.
            spacing = 2 if fp8_format(node) is not None else 1
            width = max(dtype.itemsize, spacing)
            bank_cols = self.psum_bank_bytes // width
        tile = Tile(self._name("t"), shape, slots, layout, dtype, bank_cols)
        if spacing != 1 and (tile.spread or layout == REPLICATED):
            raise NotImplementedError(
                f"{node.name}: an 8-bit float PSUM tile not in rows"
            )
        tile.spacing = spacing
        tile.dtype_name = nl_dtype(node, dtype)
        banks = [
            f"nl.ndarray(({tile.parts}, {tile.bank_free(bank) * spacing}), "
            f"dtype={nl_dtype(node, dtype)}, buffer={BUFFERS[space(node)]})"
            for bank in range(tile.banks)
        ]
        array = banks[0] if tile.banks == 1 else f"({', '.join(banks)},)"
        arrays = ", ".join([array] * slots)
        self._emit(f"{tile.var} = {array if slots == 1 else f'({arrays},)'}")
        slotted = len(node.value.shape) == len(shape) + 1
        rank = len(tile.shape)
        return View(
            tile, 0, (0,) * rank, tile.shape, range(rank), slotted=slotted
        )

    def _dma(self, node, env):
        """``voyager.async_load`` / ``async_store``: one ``dma_copy``, a
        replicated tile's one row read onto every partition, a tile cut
        across the partitions moved as it is cut."""
        load = node.target is voyager.async_load.default
        if load and get_arg_value(node, 4, "permutation", None):
            raise NotImplementedError(f"{node.name}: a permuted DMA")
        if not load and get_arg_value(node, 5, "permutation", None):
            raise NotImplementedError(f"{node.name}: a permuted DMA")
        src, dst, offsets = node.args[:3]
        offsets = [self._arg(o, env) for o in offsets]
        hbm, view = (env[src], env[dst]) if load else (env[dst], env[src])
        if isinstance(hbm, HbmWindow):
            offsets = [_binary(a, "+", b) for a, b in zip(hbm.starts, offsets)]
            hbm = hbm.tensor
        padding = get_arg_value(node, 5, "padding", None) if load else None
        if padding:
            value = get_arg_value(node, 6, "value", None)
            self._padded_load(hbm, view, offsets, padding, value or 0.0)
            return
        if not load and hbm.argument:
            # A kernel returns only what it allocates.
            self._write_into_argument(hbm)
        self._move(hbm, view, offsets, load)

    def _move(self, hbm, view, offsets, load):
        """One ``dma_copy`` between on-chip ``view`` and its window of
        ``hbm`` at ``offsets``; a window whose rows are not one HBM stride
        apart, one per element of its outermost row dim (``_hbm_rows``)."""
        sizes = self._window(hbm, view)
        tile = view.tile
        if self._split_partial_run(hbm, view, offsets, load):
            return
        if not tile.spread and len(_hbm_rows(hbm.shape, sizes)) > 1:
            lead = len(sizes) - len(view.shape)
            outer = next(d for d in range(len(sizes) - 1) if sizes[d] > 1)
            for k in range(sizes[outer]):
                starts = [0] * len(view.shape)
                extents = list(view.shape)
                starts[outer - lead], extents[outer - lead] = k, 1
                moved = list(offsets)
                moved[outer] = _binary(offsets[outer], "+", k)
                self._move(hbm, subview(view, starts, extents), moved, load)
            return
        if view.tile.lead != len(view.tile.shape) - 1:
            on_chip, hbm_ap = self._split_dma(hbm, offsets, sizes, view)
            pair = (on_chip, hbm_ap) if load else (hbm_ap, on_chip)
            self._emit(f"nisa.dma_copy(dst={pair[0]}, src={pair[1]})")
            return
        if view.tile.spread:
            for on_chip, hbm_ap in self._spread_dmas(hbm, offsets, sizes, view):
                pair = (on_chip, hbm_ap) if load else (hbm_ap, on_chip)
                self._emit(f"nisa.dma_copy(dst={pair[0]}, src={pair[1]})")
            return
        on_chip = self.ap(view)
        if load and view.tile.layout == REPLICATED:
            hbm_ap = self.hbm_ap(hbm, offsets, sizes, PARTITIONS)
            on_chip = self.ap(view, PARTITIONS)
            # The row is on every partition once all of it is loaded.
            view.tile.narrow = view.tile.narrow and not view.whole()
        else:
            hbm_ap = self.hbm_ap(hbm, offsets, sizes)
        if load:
            self._emit(f"nisa.dma_copy(dst={on_chip}, src={hbm_ap})")
        else:
            self._emit(f"nisa.dma_copy(dst={hbm_ap}, src={on_chip})")

    def _body(self, gm, graph_module, values):
        """Write ``graph_module``'s nodes, its placeholders bound to
        ``values``; returns its results' values."""
        inner = {}
        placeholders = [
            n for n in graph_module.graph.nodes if n.op == "placeholder"
        ]
        inner.update(zip(placeholders, values))
        # A body several loops or conds run is written once for each.
        outer, self.stored = self.stored, set()
        for n in graph_module.graph.nodes:
            self._write(graph_module, n, inner)
        self.stored = outer
        (output,) = [n for n in graph_module.graph.nodes if n.op == "output"]
        results = output.args[0]
        if not isinstance(results, (list, tuple)):
            results = [results]
        return [self._arg(r, inner) for r in results]

    def _loop(self, gm, node, env):
        """A ``while_loop``: its carried values, then a loop over its
        extent running the body, its results the next carried values."""
        _, body, carried, extra = node.args
        (start, end, step), *rest = node.meta["loop_extents"]
        if rest:
            raise NotImplementedError(f"{node.name}: a nest of extents")
        state = []
        for value in carried:
            var = self._name()
            self._emit(f"{var} = {self._arg(value, env)}")
            state.append(var)
        trips = len(range(start, end, step))
        self._emit(f"for _ in nl.static_range({trips}):")
        self.depth += 1
        values = state + [env[a] for a in extra]
        results = self._body(gm, getattr(gm, body.target), values)
        # Through temporaries: a result may be another carried value.
        temporaries = [self._bind(r) for r in results[: len(state)]]
        for var, value in zip(state, temporaries):
            self._emit(f"{var} = {value}")
        self.depth -= 1
        env[node] = state

    def _cond(self, gm, node, env):
        """A ``cond``: each branch under ``if`` / ``else``, its results
        bound to the cond's."""
        predicate, true_branch, false_branch, operands = node.args
        value = node.meta.get("val", ())
        count = len(value) if isinstance(value, (list, tuple)) else 1
        outs = [self._name() for _ in range(count)]
        values = [env[o] for o in operands]
        self._emit(f"if {self._arg(predicate, env)}:")
        for branch, keyword in ((true_branch, None), (false_branch, "else:")):
            if keyword:
                self._emit(keyword)
            self.depth += 1
            self._emit("pass")
            results = self._body(gm, getattr(gm, branch.target), values)
            for out, result in zip(outs, results):
                self._emit(f"{out} = {result}")
            self.depth -= 1
        env[node] = outs

    # ------------------------------------------------------------------
    # Compute: what a store writes
    # ------------------------------------------------------------------

    def _write_insert(self, gm, node, env):
        """``voyager.insert(src, dst)``: the instruction ``src``'s op is,
        written into ``dst``."""
        src, dst = node.args[:2]
        dst = env[dst]
        views = []
        while src.target in (aten.reshape.default, aten.view.default):
            views.insert(0, src)
            src = src.args[0]
        if src.target is operator.getitem and env.get(src) is src:
            self._store_result(gm, src, dst, env)
            return
        if src in self.stored:
            # Written where each store takes it, a second store would
            # compute it again on operands that may have changed since.
            raise NotImplementedError(f"{src.name}: a value stored twice")
        self.stored.add(src)
        record = instruction_of(src)
        if src.op == "call_module":
            sub = getattr(gm, src.target)
            records = [instruction_of(n) for n in sub.graph.nodes]
            record = next((r for r in records if r is not None), None)
        if record is not None and record[0] != "copy":
            self._instruction(dst, src, record, env)
        elif src.target in TRANSPOSES:
            self._transpose_op(dst, src, env)
        elif is_conv2d(src):
            self.conv(dst, src, [env[a] for a in src.args[:2]])
        elif is_gemm_op(src):
            self._gemm(dst, src, [env[a] for a in src.args[:2]], False)
        elif src.op == "call_module" and self._accumulates(gm, src, node):
            self._fused_gemm(gm, dst, src, env)
        elif src.target is WITH_SCRATCH:
            self._scratch_op(gm, dst, src, env)
        else:
            engine = dict(record[1]).get("engine") if record else None
            ops, result = self._collect(gm, src, env)
            # The chain's value as the store sees it, through its views.
            for view in views:
                result = self._fold(view, [result])
            self._chain(ops, result, dst, Regions(src.name, {}), engine)

    def _store_result(self, gm, item, dst, env):
        """A store of result ``item`` (a ``getitem``) of a chain of several
        results (a ``with_scratch`` or fused op): held until every stored
        result's destination is known, then the chain written once, each
        result into its destination (``_chain``'s ``outputs``).

        Raises:
            NotImplementedError: The chain is no elementwise chain.
        """
        op = item.args[0]
        stored = self.result_stores.setdefault(op, {})
        stored[item.args[1]] = dst
        items = [
            u
            for u in op.users
            if u.target is operator.getitem
            and any(w.target is voyager.insert.default for w in u.users)
        ]
        if len(stored) < len(items):
            return
        record = instruction_of(op)
        if op.op == "call_function" and record is not None:
            # One instruction of several results, each into its store.
            self._instruction(
                [stored[i] for i in sorted(stored)], op, record, env
            )
            return
        if op.target is WITH_SCRATCH:
            body, *operands = op.args
            regions = Regions.of(op, env)
            graph_module = getattr(gm, body.target)
        elif op.op == "call_module":
            operands, regions = op.args, Regions(op.name, {})
            graph_module = getattr(gm, op.target)
        else:
            raise NotImplementedError(f"{op.name}: results stored apart")
        inputs = [env[a] if isinstance(a, Node) else a for a in operands]
        ops, results = self._flatten(graph_module, inputs, many=True)
        outputs = {}
        for index, view in stored.items():
            result = results[index]
            if not isinstance(result, OpRef):
                raise NotImplementedError(f"{op.name}: a result no op makes")
            outputs[result.node] = view
        last = ops[-1][0]
        if last not in outputs:
            raise NotImplementedError(f"{op.name}: its last op not stored")
        self._chain(ops, OpRef(last), outputs[last], regions, outputs=outputs)

    def _instruction(self, dst, src, record, env):
        """An instruction a builder recorded on the ops making ``src``
        (``layouts.instruction``): its form's method, called with ``dst``
        (a list of one per result for an op of several), the tiles the ops
        read, in order, then the recorded parameters."""
        form, params = record
        if form not in INSTRUCTION_FORMS:
            raise NotImplementedError(f"{src.name}: instruction {form}")
        tiles, seen = [], set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for arg in node.all_input_nodes:
                if isinstance(env.get(arg), View):
                    if all(env[arg] is not t for t in tiles):
                        tiles.append(env[arg])
                elif instruction_of(arg) is not None:
                    visit(arg)

        if src.op == "call_module":
            # Outlined: the tiles are its operands, in the order its ops
            # first read them.
            tiles = [env[a] for a in src.args if isinstance(env.get(a), View)]
        else:
            visit(src)
        dsts = dst if isinstance(dst, list) else [dst]
        getattr(self, form)(*dsts, *tiles, **dict(params))

    def _transpose_op(self, dst, op, env):
        """A permute or transpose stored by TensorE: the swap of the last
        two dims of one matrix (``transpose``).

        Raises:
            NotImplementedError: Another relayout, or a batch of matrices.
        """
        source = self._moved(op.args[0], env)
        rank = len(op.args[0].value.shape)
        if op.target is aten.transpose.int:
            swapped = sorted(d % rank for d in op.args[1:3])
            order = list(range(rank))
            order[swapped[0]], order[swapped[1]] = swapped[1], swapped[0]
        else:
            order = [d % rank for d in op.args[1]]
        last_two = list(range(rank - 2)) + [rank - 1, rank - 2]
        if order != last_two or math.prod(source.shape[:-2]) != 1:
            raise NotImplementedError(
                f"{op.name}: a relayout {order} of {source.shape} on TensorE"
            )
        self.transpose(dst, source)

    def _padded_chain(self, ops, dst, regions, engine, given, outputs):
        """A chain whose last op is a ``constant_pad_nd``: ``dst`` set to
        the fill, then the chain before it written into the window of
        ``dst`` past the padding before each dim (``_chain``).

        Raises:
            NotImplementedError: A negative pad (a crop).
        """
        node, args = ops[-1]
        window = self._pad_window(node, dst)
        self._chain(ops[:-1], args[0], window, regions, engine, given, outputs)

    def _pad_window(self, node, dst):
        """``dst``, the result of ``constant_pad_nd`` ``node``, set to its
        fill; returns the window of ``dst`` past the padding before each
        dim, where the padded value lands.

        Raises:
            NotImplementedError: A negative pad (a crop).
        """
        pads = list(node.args[1])
        value = node.args[2] if len(node.args) > 2 else 0.0
        if any(p < 0 for p in pads):
            raise NotImplementedError(f"{node.name}: a negative pad")
        rank = len(dst.shape)
        before = [0] * rank
        for i in range(0, len(pads), 2):
            before[rank - 1 - i // 2] = pads[i]
        self.memset(dst, value=float(value), engine="vector_engine")
        shape = list(node.args[0].value.shape)
        return subview(dst, before[-len(shape) :], shape)

    def _moved(self, node, env):
        """The on-chip window ``node``'s value is, through the ops that pass
        it on unchanged."""
        while not isinstance(env.get(node), View):
            if node.target not in CHAIN_COPIES + CHAIN_VIEWS:
                raise NotImplementedError(f"{node.name}: not a moved value")
            node = node.args[0]
        return env[node]

    def _gemm(self, dst, gemm, operands, accumulate, bias=(), regions=None):
        """A GEMM into PSUM: a K-major activation ``[K, M]`` by a weight
        ``[K, N]``, into ``[M, N]`` (``"cx,ck->xk"``) or ``[N, M]``
        (``"cx,ck->kx"``, the weight the stationary operand); a ``bias``
        (one tile of one row, or none) added first, by a matmul of it and a
        row of ones of the ``one`` region of ``regions``, contracting that
        one row."""
        layout = gemm.kwargs.get("layout")
        activation, weight = operands
        if layout == "cx,ck->xk":
            stationary, moving = activation, weight
        elif layout == "cx,ck->kx":
            stationary, moving = weight, activation
        else:
            raise NotImplementedError(f"{gemm.name}: a GEMM in {layout}")
        bias = [b for b in bias if b is not None]
        if bias:
            (bias,) = bias
            self._bias(dst, bias, regions, layout.endswith("kx"), accumulate)
            accumulate = True
        self.matmul(dst, stationary, moving, accumulate)

    def _bias(self, dst, bias, regions, transposed, accumulate):
        """``dst (+)= bias`` broadcast over its rows -- over its columns when
        ``transposed`` -- on TensorE: ``nc_matmul`` of a one-row bias tile
        by a row of ones set in the ``one`` region (``onesᵀ @ bias``, or
        ``biasᵀ @ ones``).

        Raises:
            NotImplementedError: The bias is not one row, or the region is
                missing or narrower than the ones row.
        """
        if not isinstance(bias, View) or len(bias.shape) != 1:
            raise NotImplementedError(
                f"a bias of {getattr(bias, 'shape', bias)}"
            )
        _, rows, _, cols = dst.span()
        widths = [c for kind, c in regions.tiles if kind == "one"]
        if len(widths) != 1:
            raise NotImplementedError(f"{regions.name}: no ones region")
        taken = regions.take("one", widths[0])
        tile, slot = taken
        count = cols if transposed else rows
        if count > tile.free:
            raise NotImplementedError(f"{regions.name}: {count} ones")
        ones = (
            f"{tile.array(slot)}.ap(pattern=[[{tile.free}, 1], "
            f"[1, {count}]], offset=0)"
        )
        self._emit(f"nisa.memset(dst={ones}, value=1.0)")
        pair = (self.ap(bias), ones) if transposed else (ones, self.ap(bias))
        self._emit(
            f"nisa.nc_matmul(dst={self.ap(dst)}, stationary={pair[0]}, "
            f"moving={pair[1]}, accumulate={accumulate})"
        )
        regions.release(taken)

    @staticmethod
    def _accumulates(gm, call, insert):
        """Whether fused op ``call`` is a GEMM adding into the destination
        ``insert`` stores it to: a split reduction's later rounds,
        TensorE's ``matmul_accumulate``."""
        sub = getattr(gm, call.target)
        # The product may reach the add through views (a conv's, as PSUM
        # holds it).
        nodes = [
            n
            for n in sub.graph.nodes
            if n.op == "call_function" and n.target not in CHAIN_VIEWS
        ]
        placeholders = [n for n in sub.graph.nodes if n.op == "placeholder"]
        bound = dict(zip(placeholders, call.args))
        if len(nodes) != 2 or not is_gemm_op(nodes[0]):
            return False
        gemm, add = nodes
        product = next(
            (
                a
                for a in add.args
                if isinstance(a, Node) and _beneath(a) is gemm
            ),
            None,
        )
        other = [a for a in add.args if a is not product]
        return (
            add.target is aten.add.Tensor
            and len(other) == 1
            and bound.get(other[0]) is insert.args[1]
        )

    def _fused_gemm(self, gm, dst, call, env):
        """A GEMM adding into its destination (``_accumulates``)."""
        sub = getattr(gm, call.target)
        gemm = next(n for n in sub.graph.nodes if n.op == "call_function")
        placeholders = [n for n in sub.graph.nodes if n.op == "placeholder"]
        bound = dict(zip(placeholders, call.args))
        operands = [env[bound[a]] for a in gemm.args[:2]]
        if is_conv2d(gemm):
            self.conv(dst, gemm, operands, accumulate=True)
        else:
            self._gemm(dst, gemm, operands, True)

    def _scratch_op(self, gm, dst, op, env):
        """An op beside its scratch regions (``with_scratch``): a row op --
        a softmax or an RMS norm -- alone, or a chain of elementwise ops
        computing in the regions."""
        body, *operands = op.args
        body = getattr(gm, body.target)
        regions = Regions.of(op, env)
        ops, result = self._flatten(body, [env[a] for a in operands])
        if any(is_gemm_op(node) for node, _ in ops):
            if len(ops) != 1:
                raise NotImplementedError(
                    f"{op.name}: a GEMM with ops fused around it"
                )
            ((node, args),) = ops
            if is_conv2d(node):
                self.conv(dst, node, args[:3], regions)
            else:
                self._gemm(dst, node, args[:2], False, args[2:3], regions)
            return
        at = [i for i, (node, _) in enumerate(ops) if node.target in ROW_OPS]
        if not at:
            self._chain(ops, result, dst, regions)
            return
        if len(at) > 1:
            raise NotImplementedError(f"{op.name}: several row ops")
        (i,) = at
        pre, (node, args), post = ops[:i], ops[i], ops[i + 1 :]
        if post and post[-1][0].target is PAD:
            # The row op's chain lands in the window past the padding.
            dst = self._pad_window(post[-1][0], dst)
            result = post[-1][1][0]
            post = post[:-1]
        if pre and post:
            raise NotImplementedError(
                f"{op.name}: a row op with ops both before and after it"
            )
        if pre:
            # The ops before it write its input into ``dst``, where it runs.
            x = args[0]
            if not (isinstance(x, OpRef) and x.node is pre[-1][0]):
                raise NotImplementedError(
                    f"{node.name}: a row op of another value than its chain's"
                )
            self._chain(pre, x, dst, regions)
            args = [dst, *args[1:]]
        if post:
            self._row_op_then_chain(
                op, dst, (node, args), post, result, regions
            )
            return
        self._row_op(node, dst, args, regions)

    def _row_op_then_chain(self, op, dst, row, post, result, regions):
        """Row op ``row`` -- ``(node, args)`` -- and the chain ``post``
        reading its value, ``result`` the chain's, into ``dst``: per run of
        128 rows of the row op's input, the row op into a slot of the
        ``rw`` region its planner declared, then the chain over the same
        rows of ``dst`` reading it there.

        Raises:
            NotImplementedError: The row op's input is not a tile in rows of
                the result's shape.
        """
        node, args = row
        x = args[0]
        if not isinstance(x, View) or x.tile.spread or x.shape != dst.shape:
            raise NotImplementedError(
                f"{op.name}: a chain after a row op of another layout"
            )
        cols = x.shape[-1]
        for box, first in self._row_runs(x):
            rows = math.prod(size for _, size in box[:-1])
            run = reshape(self._box(x, x.shape, box), (rows, cols))
            taken = regions.take("rw", cols)
            tile, slot = taken
            first = first or 0
            held = View(tile, slot, (first, 0), (rows, cols), (0, 1))
            self._row_op(node, held, [run, *args[1:]], regions)
            window = self._box(dst, dst.shape, box)
            self._chain(post, result, window, regions, given={node: taken})
            regions.release(taken)

    def _row_op(self, node, dst, args, regions):
        """Row op ``node`` of ``args`` into ``dst``: a softmax, a layer norm
        or an RMS norm (in rows, cut across the partitions or K-major)."""
        if node.target is aten.softmax.int:
            self.softmax(node, dst, args, regions)
        elif node.target is aten.layer_norm.default:
            self.layer_norm(node, dst, args, regions)
        elif node.target is RMS_NORM_KMAJOR:
            self.rms_norm_kmajor(node, dst, args, regions)
        elif dst.tile.spread:
            self.rms_norm_spread(node, dst, args, regions)
        else:
            self.rms_norm(node, dst, args, regions)

    # ------------------------------------------------------------------
    # Elementwise chains
    # ------------------------------------------------------------------

    def _collect(self, gm, src, env):
        """``(ops, result)`` of the chain ending at op ``src``, as
        ``_flatten`` gives them: its ops not yet written, back to the
        values ``env`` holds."""
        if src.op == "call_module":
            sub = getattr(gm, src.target)
            inputs = []
            for arg in src.args:
                if isinstance(env.get(arg), Node):
                    raise NotImplementedError(
                        f"{src.name}: a fused op reading an unwritten op"
                    )
                inputs.append(env[arg] if isinstance(arg, Node) else arg)
            return self._flatten(sub, inputs)
        ops, local = [], {}

        def resolve(node):
            if not isinstance(node, Node):
                return node
            if node in local:
                return local[node]
            value = env[node]
            if value is node:
                args = [resolve(a) for a in node.args]
                value = self._fold(node, args)
                if value is None:
                    ops.append((node, args))
                    value = OpRef(node)
            local[node] = value
            return value

        return ops, resolve(src)

    def _flatten(self, graph_module, inputs, many=False):
        """``(ops, result)`` of the ops of ``graph_module`` -- its fused ops
        inlined -- run on ``inputs``, one per placeholder: each op that
        computes with its arguments, each an on-chip ``View``, an ``Hbm``
        tensor, a constant or the ``OpRef`` of an earlier op; ``result``
        what the graph returns, a view or a cast of either folded into it
        (``_fold``), or given ``many`` the list of what it returns.

        Raises:
            NotImplementedError: A graph of several results, unless
                ``many``.
        """
        local = {}
        placeholders = [
            n for n in graph_module.graph.nodes if n.op == "placeholder"
        ]
        local.update(zip(placeholders, inputs))

        def resolve(arg):
            if isinstance(arg, Node):
                return local[arg]
            if isinstance(arg, (list, tuple)):
                return [resolve(a) for a in arg]
            return arg

        ops, result = [], None
        for node in graph_module.graph.nodes:
            if node.op == "call_module":
                sub = getattr(graph_module, node.target)
                inner, value = self._flatten(sub, resolve(node.args), True)
                ops += inner
                local[node] = value[0] if len(value) == 1 else value
            elif node.target is operator.getitem:
                # A result of a fused op of several.
                local[node] = local[node.args[0]][node.args[1]]
            elif node.op == "call_function":
                args = resolve(node.args)
                value = self._fold(node, args)
                if value is None:
                    ops.append((node, args))
                    value = OpRef(node)
                local[node] = value
            elif node.op == "output":
                results = node.args[0]
                if not isinstance(results, (list, tuple)):
                    results = [results]
                if many:
                    result = [resolve(r) for r in results]
                elif len(results) != 1:
                    raise NotImplementedError(
                        f"a chain of {len(results)} results"
                    )
                else:
                    result = resolve(results[0])
            elif node.op != "placeholder":
                raise NotImplementedError(
                    f"{node.name}: a {node.op} in a chain"
                )
        return ops, result

    @staticmethod
    def _fold(node, args):
        """The value an op that computes nothing passes on -- a view of an
        on-chip tile reshaped, a copy or cast its source -- or ``None`` for
        an op that computes.

        Raises:
            NotImplementedError: A relayout (but a permute undone by the
                next, ``_permuted``), a cast of a float to an integer type,
                or a view of a computed value that moves its elements.
        """
        if computes(node) and node.target not in CHAIN_COPIES:
            return None
        if node.target is PAD:
            # Its chain's last op, written as a fill and a window
            # (``_chain``).
            return None
        source = args[0]
        if node.target in CHAIN_COPIES:
            before, after = node.args[0].value.dtype, node.value.dtype
            if not _keeps_value(before, after):
                # The next instruction reads the source as it is.
                raise NotImplementedError(
                    f"{node.name}: a cast from {before} to {after} in a chain"
                )
            return source
        if node.target is aten.permute.default:
            return _permuted(node, source)
        if node.target not in CHAIN_VIEWS:
            raise NotImplementedError(f"{node.name}: {node.target} in a chain")
        shape = tuple(node.value.shape)
        if isinstance(source, View):
            return reshape(source, shape)
        if isinstance(source, OpRef):
            # A computed tile lies as ``rows_cols`` lays it: regrouping its
            # leading dims or dropping unit dims leaves every element where
            # it is.
            before = tuple(source.node.value.shape)
            regrouped = (before or (1,))[-1] == (shape or (1,))[-1]
            squeezed = [n for n in before if n != 1] == [
                n for n in shape if n != 1
            ]
            if not (regrouped or squeezed):
                raise NotImplementedError(
                    f"{node.name}: a view of a computed value that moves "
                    "its elements"
                )
        return source

    def _chain(
        self, ops, result, dst, regions, engine=None, given=None, outputs=None
    ):
        """Write the chain ``ops`` (``_flatten``'s), whose last op computes
        ``result``, into ``dst``, a chunk at a time (``_chunks``): each op
        one instruction, every op but the last into a slot of the
        ``regions`` it holds while an op still reads it.  With no op the
        chain copies ``result`` into ``dst`` (on ``engine``, an ``nisa``
        engine's name, or the one neuronx-cc picks).  ``given`` holds the
        region slot of each value made before the chain that it reads,
        whole rows of it on the partitions of ``dst``'s.  ``outputs`` holds
        the destination of each op whose value is stored beside ``dst``'s
        (a chain of several results, ``dst`` the last op's), of
        ``dst``'s shape: the op writes there, and a later op reads it
        there.

        Raises:
            NotImplementedError: ``result`` is not the last op's value.
        """
        if ops and ops[-1][0].target is PAD:
            self._padded_chain(ops, dst, regions, engine, given, outputs)
            return
        if ops and not (
            isinstance(result, OpRef) and result.node is ops[-1][0]
        ):
            raise NotImplementedError(
                f"{ops[-1][0].name}: a chain returning another op's value"
            )
        for node, _ in ops[:-1]:
            if node.target is QUANTIZE:
                raise NotImplementedError(
                    f"{node.name}: a quantized value its chain reads on"
                )
        ops = [(node, self._operands(node, args)) for node, args in ops]
        leaves = []
        for _, args in ops:
            leaves += [a for a in args if isinstance(a, (View, Hbm))]
        if not ops:
            leaves = [result]
        last_read = {}
        for i, (_, args) in enumerate(ops):
            for arg in args:
                if isinstance(arg, OpRef):
                    last_read[arg.node] = i
        # A scalar in HBM is loaded onto every partition by the first op
        # reading it, and held until the last one has.
        last_scalar_read = {}
        for i, (_, args) in enumerate(ops):
            for arg in args:
                if isinstance(arg, Hbm):
                    last_scalar_read[id(arg)] = i
        for chunk in self._chunks(dst, leaves):
            out = self._result_ap(chunk, dst)
            if not ops:
                kind, src, taken = self._piece(chunk, result, regions, {})
                self._release(regions, taken)
                if kind != "tile":
                    raise NotImplementedError(f"{dst.tile.var}: a {kind} copy")
                on = f", engine=nisa.{engine}" if engine else ""
                self._emit(f"nisa.tensor_copy(dst={out}, src={src}{on})")
                continue
            live, columns = {}, {}
            for i, (node, args) in enumerate(ops):
                for arg in args:
                    if isinstance(arg, Hbm) and id(arg) not in columns:
                        columns[id(arg)] = self._load_scalar(arg, regions)
                for arg in args:
                    if isinstance(arg, OpRef) and arg.node in (given or {}):
                        live[arg.node] = WholeRows(given[arg.node])
                pieces, held = [], []
                for arg in args:
                    if isinstance(arg, Hbm):
                        pieces.append(self._column(columns[id(arg)], chunk))
                        continue
                    kind, access, taken = self._piece(chunk, arg, regions, live)
                    pieces.append((kind, access))
                    held += taken
                if i == len(ops) - 1:
                    target = out
                elif outputs and node in outputs:
                    stored = outputs[node]
                    if stored.shape != dst.shape:
                        raise NotImplementedError(
                            f"{node.name}: results of other shapes"
                        )
                    target = self._result_ap(chunk, stored)
                    live[node] = Written(target)
                else:
                    taken = regions.take(VALUES, chunk.cols)
                    live[node] = taken
                    target = self._region_ap(taken, chunk)
                self._apply(node, target, pieces, chunk, regions)
                self._release(regions, held)
                for value, last in last_read.items():
                    if last != i or value not in live:
                        continue
                    taken = live.pop(value)
                    if not isinstance(taken, (WholeRows, Written)):
                        regions.release(taken)
                for key, last in last_scalar_read.items():
                    if last == i and key in columns:
                        regions.release(columns.pop(key))

    @staticmethod
    def _operands(node, args):
        """The operands of ``args`` the instructions computing ``node``
        read: a quantize's or a dequantize's value and scale, one per
        tensor (its table is the rounding into the type the value is stored
        in, which the write does: ``_quantize``); every argument of any
        other op.

        Raises:
            NotImplementedError: A quantize or dequantize with a zero point,
                axes, blocks, a codebook, stochastic rounding or an output
                table.
        """
        if node.target not in (QUANTIZE, DEQUANTIZE):
            return args
        zero_point, axes, block_size = (node.args[2:5] + (None,) * 3)[:3]
        rest = node.args[6:] + tuple(node.kwargs.values())
        if any(a is not None for a in (zero_point, axes, block_size, *rest)):
            raise NotImplementedError(
                f"{node.name}: a {node.target._opname} other than one scale "
                "per tensor"
            )
        return args[:2]

    @staticmethod
    def _release(regions, taken):
        for each in taken:
            regions.release(each)

    def _chunks(self, dst, leaves):
        """The chunks of ``dst`` (``Chunk``) one instruction each computes:
        a tile cut across the partitions ``CHUNK_FREE`` of each
        partition's elements at a time, any other's runs of at most 128
        rows (``row_runs``) ``CHUNK_FREE`` columns at a time.  A replicated
        ``dst`` is computed on every partition when every tile ``leaves``
        holds is a replicated one every partition holds, else on its one
        row's (and marked ``narrow``)."""
        tile = dst.tile
        if tile.spread:
            return [
                Chunk(dst.shape, None, lo, w, tile.parts, 0)
                for lo, w in _pieces(tile.free, CHUNK_FREE)
            ]
        parts = None
        if tile.layout == REPLICATED:
            full = all(
                leaf.tile.layout == REPLICATED and not leaf.tile.narrow
                for leaf in leaves
                if isinstance(leaf, View)
            )
            parts = PARTITIONS if full else 1
            tile.narrow = not full
        shape = dst.shape or (1,)
        chunks = []
        for box in row_runs(shape):
            (start, size), rows = box[-1], math.prod(s for _, s in box[:-1])
            for lo, w in _pieces(size, CHUNK_FREE):
                cut = box[:-1] + ((start + lo, w),)
                view = self._box(dst, shape, cut)
                first = self.first_partition(view)
                chunks.append(
                    Chunk(shape, cut, 0, w, parts or rows, first or 0)
                )
        return chunks

    @staticmethod
    def _box(view, shape, box):
        """The window of ``view`` a chunk ``box`` of a result of ``shape``
        reads, ``view``'s shape broadcast to ``shape``: a dim of 1 whole, and
        leading dims regrouped into the result's.

        Raises:
            NotImplementedError: ``view`` does not broadcast to ``shape``.
        """
        own = view.shape or (1,)
        if (
            own != tuple(shape)
            and math.prod(own) == math.prod(shape)
            and own[-1] == shape[-1]
        ):
            # A tile whose leading dims the chain regroups (a view of a
            # computed value, ``_fold``) is read as the result's shape.
            view = reshape(view, shape)
            own = view.shape
        lead = len(shape) - len(own)
        if lead < 0:
            raise NotImplementedError(f"{own} broadcast to {shape}")
        starts, sizes = [], []
        for i, n in enumerate(own):
            if n == 1:
                starts.append(0)
                sizes.append(1)
            elif n == shape[lead + i]:
                starts.append(box[lead + i][0])
                sizes.append(box[lead + i][1])
            else:
                raise NotImplementedError(f"{own} broadcast to {shape}")
        if not view.shape:
            return view
        return subview(view, starts, sizes)

    def _result_ap(self, chunk, dst):
        """The access pattern of ``chunk`` of ``dst``."""
        if chunk.box is None:
            return self.spread_ap(dst, chunk.lo, chunk.cols)
        view = self._box(dst, chunk.shape, chunk.box)
        if dst.tile.layout == REPLICATED:
            return self.ap(view, chunk.parts, chunk.first)
        self._assert(
            _same(self.first_partition(view), chunk.first),
            f"{dst.tile.var}: a result on other partitions than its operands",
        )
        return self.ap(view)

    def _region_ap(self, taken, chunk, cols=None, col=0):
        """The access pattern of ``chunk``'s rows and ``cols`` columns (its
        own by default) from column ``col`` on of region slot ``taken``."""
        tile, slot = taken
        cols = chunk.cols if cols is None else cols
        pattern = [[tile.free, chunk.parts], [1, cols]]
        offset = _sum([_binary(chunk.first, "*", tile.free), col])
        return f"{tile.array(slot)}.ap(pattern={pattern}, offset={offset})"

    def _load_scalar(self, hbm, regions):
        """Load the one element of ``hbm`` onto every partition of the next
        ``sc`` column, which it holds (``Regions.take``).

        Raises:
            NotImplementedError: ``hbm`` holds more than one element.
        """
        if math.prod(hbm.shape) != 1:
            raise NotImplementedError(f"{hbm.var}: an elementwise HBM operand")
        taken = regions.take(COLUMNS, 1)
        tile, slot = taken
        dst = (
            f"{tile.array(slot)}.ap(pattern=[[{tile.free}, {PARTITIONS}], "
            "[1, 1]], offset=0)"
        )
        src = self.hbm_ap(hbm, [0] * len(hbm.shape), hbm.shape, PARTITIONS)
        self._emit(f"nisa.dma_copy(dst={dst}, src={src})")
        return taken

    def _column(self, taken, chunk):
        """``("column", access)`` of ``chunk``'s rows of column slot
        ``taken``."""
        return "column", self._region_ap(taken, chunk, 1)

    def _piece(self, chunk, value, regions, live):
        """``(kind, access, taken)`` of what ``chunk`` reads of ``value``: a
        ``"tile"`` as wide as the chunk, a ``"column"`` of one float32
        value per row or a ``"scalar"`` constant, and the region slots
        taken to read it, released once the instruction is written.  A
        column of another type is copied into an ``sc`` column first: a
        per-row scalar operand is float32 to the engines.

        Raises:
            NotImplementedError: ``value`` is laid out otherwise than the
                chunk can read it.
        """
        if isinstance(value, OpRef):
            taken = live[value.node]
            if isinstance(taken, Written):
                return "tile", taken.access, []
            if isinstance(taken, WholeRows):
                col = chunk.box[-1][0]
                access = self._region_ap(taken.taken, chunk, col=col)
                return "tile", access, []
            return "tile", self._region_ap(taken, chunk), []
        if isinstance(value, bool):
            return "scalar", repr(float(value)), []
        if isinstance(value, (int, float)):
            return "scalar", repr(value), []
        if not isinstance(value, View):
            # A ``Permuted`` value no permute undid among them.
            raise NotImplementedError(f"{value}: an elementwise operand")
        tile = value.tile
        if chunk.box is None:
            if tile.spread and math.prod(value.shape) == math.prod(chunk.shape):
                return "tile", self.spread_ap(value, chunk.lo, chunk.cols), []
            if tile.layout != REPLICATED or math.prod(value.shape) != 1:
                raise NotImplementedError(
                    f"{tile.var}: an operand of a result cut across the "
                    "partitions"
                )
            view, kind = value, "column"
        else:
            if tile.spread:
                raise NotImplementedError(
                    f"{tile.var}: an operand cut across the partitions of a "
                    "result in rows"
                )
            view = self._box(value, chunk.shape, chunk.box)
            cols = view.shape[-1] if view.shape else 1
            kind = "column" if cols == 1 and chunk.cols > 1 else "tile"
        if tile.layout == REPLICATED:
            if tile.narrow:
                # Only partition 0 holds the row (``Tile.narrow``).
                if chunk.parts > 1:
                    raise NotImplementedError(
                        f"{tile.var}: a row one partition holds, read on "
                        f"{chunk.parts}"
                    )
                self._assert(
                    _same(chunk.first, 0),
                    f"{tile.var}: a row partition 0 holds, read on another",
                )
            access = self.ap(view, chunk.parts, chunk.first)
        else:
            _, rows, _, _ = view.span()
            if rows != chunk.parts:
                raise NotImplementedError(
                    f"{tile.var}: {rows} rows read beside {chunk.parts}"
                )
            self._assert(
                _same(self.first_partition(view), chunk.first),
                f"{tile.var}: an operand on other partitions",
            )
            access = self.ap(view)
        if kind != "column" or tile.dtype == F32:
            return kind, access, []
        taken = regions.take(COLUMNS, 1)
        column = self._region_ap(taken, chunk, 1)
        self._emit(f"nisa.tensor_copy(dst={column}, src={access})")
        return "column", column, [taken]

    # ------------------------------------------------------------------
    # One elementwise op, one chunk
    # ------------------------------------------------------------------

    def _apply(self, node, out, pieces, chunk, regions):
        """Write the instruction(s) computing ``node`` on ``chunk`` into
        ``out``, its operands ``pieces`` (``_piece``'s ``(kind, access)``
        each).

        Raises:
            NotImplementedError: An op no instruction here computes.
        """
        name = node.target._opname
        if name in ALU_OPS:
            if node.kwargs.get("alpha", 1) != 1:
                raise NotImplementedError(f"{node.name}: a scaled operand")
            if name == "bitwise_and" and node.value.dtype != torch.bool:
                raise NotImplementedError(f"{node.name}: a bitwise and")
            self._alu(node, out, pieces[0], pieces[1], ALU_OPS[name])
        elif name == "neg":
            self._alu(node, out, pieces[0], ("scalar", "-1.0"), "multiply")
        elif name == "div":
            if node.kwargs.get("rounding_mode") is not None:
                raise NotImplementedError(f"{node.name}: a rounded divide")
            self._divide(node, out, pieces, chunk, regions)
        elif name == "reciprocal":
            (kind, data), *_ = pieces
            if kind != "tile":
                raise NotImplementedError(f"{node.name}: of a {kind}")
            self._emit(f"nisa.reciprocal(dst={out}, data={data})")
        elif name in ACTIVATIONS:
            (kind, data), *_ = pieces
            if kind != "tile":
                raise NotImplementedError(f"{node.name}: of a {kind}")
            self._emit(f"nisa.activation(dst={out}, op=nl.{name}, data={data})")
        elif name in SINE_SHIFTS:
            self._sine(out, pieces[0], SINE_SHIFTS[name], chunk, regions)
        elif name == "where":
            self._where(node, out, pieces, chunk, regions)
        elif node.target is QUANTIZE:
            self._quantize(node, out, pieces, chunk, regions)
        elif node.target is DEQUANTIZE:
            self._alu(node, out, pieces[0], pieces[1], "multiply")
        else:
            raise NotImplementedError(f"{node.name}: {node.target}")

    def _alu(self, node, out, a, b, op):
        """``out = a op b``: ``tensor_tensor`` of two tiles, else
        ``tensor_scalar`` of the tile by the other, reversed when the tile
        is the right operand."""
        (kind_a, x), (kind_b, y) = a, b
        if kind_a == "tile" and kind_b == "tile":
            self._emit(
                f"nisa.tensor_tensor(dst={out}, data1={x}, data2={y}, "
                f"op=nl.{op})"
            )
        elif kind_a == "tile":
            self._emit(
                f"nisa.tensor_scalar(dst={out}, data={x}, op0=nl.{op}, "
                f"operand0={y})"
            )
        elif kind_b == "tile":
            self._emit(
                f"nisa.tensor_scalar(dst={out}, data={y}, op0=nl.{op}, "
                f"operand0={x}, reverse0=True)"
            )
        else:
            raise NotImplementedError(f"{node.name}: no tile operand")

    def _divide(self, node, out, pieces, chunk, regions):
        """``out = a / b`` as ``a`` times ``b``'s reciprocal (no engine's
        ALU divides): a constant's taken as the kernel is written, a
        tile's or a column's on VectorE into a region slot."""
        (kind_a, x), (kind_b, y) = pieces
        if kind_b == "scalar":
            inverse = ("scalar", repr(1.0 / float(y)))
            self._alu(node, out, (kind_a, x), inverse, "multiply")
            return
        kind, cols = (VALUES, chunk.cols) if kind_b == "tile" else (COLUMNS, 1)
        taken = regions.take(kind, cols)
        inverse = self._region_ap(taken, chunk, cols)
        self._emit(f"nisa.reciprocal(dst={inverse}, data={y})")
        self._alu(node, out, (kind_a, x), (kind_b, inverse), "multiply")
        regions.release(taken)

    def _quantize(self, node, out, pieces, chunk, regions):
        """``quantize`` into an 8-bit float: the value times the scale's
        reciprocal into a bfloat16 ``qt`` region slot, rounded there as the
        op rounds its quotient, then clamped to the format's largest
        magnitude and rounded to the format as it is written into ``out``,
        which holds it.

        Raises:
            NotImplementedError: A result stored in another type.
        """
        fmt = fp8_format(node)
        if fmt is None:
            raise NotImplementedError(
                f"{node.name}: a quantize into {node.meta.get('dtype')}"
            )
        taken = regions.take("qt", chunk.cols)
        quotient = self._region_ap(taken, chunk)
        self._divide(node, quotient, pieces, chunk, regions)
        self._emit(
            f"nisa.tensor_scalar(dst={out}, data={quotient}, op0=nl.minimum, "
            f"operand0={fmt.max_norm!r}, op1=nl.maximum, "
            f"operand1={-fmt.max_norm!r})"
        )
        regions.release(taken)

    def _sine(self, out, angle, shift, chunk, regions):
        """``sin(angle + shift)`` on ScalarE, the angle first brought into
        [-pi, pi]: ``k`` whole turns off by a cast to int32 (whichever way
        it rounds), and one more if that leaves it above pi."""
        kind, angle = angle
        if kind != "tile":
            raise NotImplementedError(f"a sine of a {kind}")
        held = [regions.take(VALUES, chunk.cols) for _ in range(2)]
        held.append(regions.take(TURNS, chunk.cols))
        shifted, reduced, turns = (self._region_ap(t, chunk) for t in held)
        self._emit(
            f"nisa.tensor_scalar(dst={shifted}, data={angle}, op0=nl.add, "
            f"operand0={shift!r})"
        )
        self._emit(
            f"nisa.tensor_scalar(dst={turns}, data={shifted}, "
            f"op0=nl.multiply, operand0={1 / TURN!r})"
        )
        self._emit(
            f"nisa.scalar_tensor_tensor(dst={reduced}, data={turns}, "
            f"op0=nl.multiply, operand0={-TURN!r}, op1=nl.add, "
            f"operand1={shifted})"
        )
        self._emit(
            f"nisa.tensor_scalar(dst={shifted}, data={reduced}, "
            f"op0=nl.greater, operand0={math.pi!r})"
        )
        self._emit(
            f"nisa.scalar_tensor_tensor(dst={reduced}, data={shifted}, "
            f"op0=nl.multiply, operand0={-TURN!r}, op1=nl.add, "
            f"operand1={reduced})"
        )
        self._emit(f"nisa.activation(dst={out}, op=nl.sin, data={reduced})")
        self._release(regions, held)

    def _where(self, node, out, pieces, chunk, regions):
        """``where(c, x, y)`` as VectorE's select (``select_reduce``) of a
        boolean tile condition, in place in ``out``, whose type the select
        keeps: ``out`` first takes the side that is a tile (copied, in its
        type) or, both constants or columns, ``x`` as ``c * 0 + x`` (exact
        whatever ``x`` is); the select then puts the other side where the
        condition (or, for ``y`` taken first, its negation) does not hold.
        ``regions`` is the chain's contract: the select computes in none.

        Raises:
            NotImplementedError: A condition that is no boolean tile, two
                tile sides, or ``out`` the condition's own tile.
        """
        condition, x, y = pieces
        if condition[0] != "tile" or node.args[0].value.dtype != torch.bool:
            raise NotImplementedError(
                f"{node.name}: a {condition[0]} condition"
            )
        if x[0] == "tile" and y[0] == "tile":
            raise NotImplementedError(f"{node.name}: a select of two tiles")
        if out == condition[1]:
            raise NotImplementedError(f"{node.name}: into its condition")
        reverse = y[0] == "tile"
        selected, other = (y, x) if reverse else (x, y)
        if selected[0] == "tile":
            self._emit(f"nisa.tensor_copy(dst={out}, src={selected[1]})")
        else:
            self._emit(
                f"nisa.tensor_scalar(dst={out}, data={condition[1]}, "
                f"op0=nl.multiply, operand0=0.0, op1=nl.add, "
                f"operand1={selected[1]})"
            )
        self._emit(
            f"nisa.select_reduce(dst={out}, predicate={condition[1]}, "
            f"on_true={out}, on_false={other[1]}, reverse_pred={reverse})"
        )

    # ------------------------------------------------------------------
    # Row ops beside their scratch regions
    # ------------------------------------------------------------------

    @staticmethod
    def _rows_written(dst):
        """Mark a replicated ``dst`` a row op writes on its one row's
        partition ``narrow``."""
        if dst.tile.layout == REPLICATED:
            dst.tile.narrow = True

    def _row_runs(self, view):
        """``(box, first)`` of each run of at most 128 rows of ``view``, its
        columns whole."""
        runs = []
        for box in row_runs(view.shape or (1,)):
            window = self._box(view, view.shape, box)
            runs.append((box, self.first_partition(window)))
        return runs

    def softmax(self, node, dst, args, regions):
        """Softmax over the last dim of each run of 128 rows into ``dst``:
        the row maximum, negated, the exponentials on ScalarE summed on the
        way into a float32 tile, and the scaling by the sum's reciprocal on
        VectorE."""
        x, dim = args[:2]
        if dim % len(x.shape) != len(x.shape) - 1:
            raise NotImplementedError(f"{node.name}: not over the last dim")
        cols = x.shape[-1]
        if cols > CHUNK_FREE:
            raise NotImplementedError(f"{node.name}: rows of {cols}")
        self._rows_written(dst)
        for box, first in self._row_runs(x):
            rows = math.prod(s for _, s in box[:-1])
            chunk = Chunk(x.shape, box, 0, cols, rows, first or 0)
            data = self.ap(self._box(x, x.shape, box))
            out = self._result_ap(chunk, dst)
            held = [
                regions.take("mx", 1),
                regions.take("sm", 1),
                regions.take(VALUES, cols),
            ]
            top, total = (self._region_ap(t, chunk, 1) for t in held[:2])
            exps = self._region_ap(held[2], chunk)
            self._emit(
                f"nisa.tensor_reduce(dst={top}, op=nl.maximum, data={data}, "
                "axis=1, negate=True, keepdims=True)"
            )
            self._emit(
                f"nisa.activation(dst={exps}, op=nl.exp, data={data}, "
                f"bias={top}, reduce_op=nl.add, reduce_res={total}, "
                "reduce_cmd=nisa.reduce_cmd.reset_reduce)"
            )
            self._emit(f"nisa.reciprocal(dst={total}, data={total})")
            self._emit(
                f"nisa.tensor_scalar(dst={out}, data={exps}, "
                f"op0=nl.multiply, operand0={total}, "
                "engine=nisa.vector_engine)"
            )
            self._release(regions, held)

    def rms_norm(self, node, dst, args, regions):
        """RMS norm of each row of ``x`` over its columns into ``dst``,
        scaled by the replicated ``weight``: the moments (``_moments``),
        the mean square as ``mean ** 2 + variance`` plus ``eps`` and its
        rsqrt into ``rs``, then one pass scaling by that and the weight."""
        x, normalized, weight, eps = args
        for chunk, data, mean, var, rs, held in self._moments(
            node, dst, x, normalized, regions
        ):
            self._emit(
                f"nisa.scalar_tensor_tensor(dst={rs}, data={mean}, "
                f"op0=nl.multiply, operand0={mean}, op1=nl.add, "
                f"operand1={var})"
            )
            self._emit(
                f"nisa.tensor_scalar(dst={rs}, data={rs}, op0=nl.add, "
                f"operand0={float(eps)!r})"
            )
            self._emit(f"nisa.activation(dst={rs}, op=nl.rsqrt, data={rs})")
            _, scale, _ = self._piece(chunk, weight, regions, {})
            self._emit(
                f"nisa.scalar_tensor_tensor(dst={self._result_ap(chunk, dst)}"
                f", data={self.ap(data)}, op0=nl.multiply, operand0={rs}, "
                f"op1=nl.multiply, operand1={scale})"
            )
            self._release(regions, held)

    def layer_norm(self, node, dst, args, regions):
        """Layer norm of each row of ``x`` over its columns into ``dst``:
        the moments (``_moments``), the variance plus ``eps`` and its rsqrt
        into ``rs``, then ``(x - mean) * weight`` and ``* rstd + bias`` in
        two passes, the replicated ``weight`` and ``bias`` each if given.

        Raises:
            NotImplementedError: An affine weight or bias that is not a
                tile of the rows' columns.
        """
        x, normalized, weight, bias, eps = (list(args) + [None] * 5)[:5]
        eps = 1e-5 if eps is None else eps
        for chunk, data, mean, var, rs, held in self._moments(
            node, dst, x, normalized, regions
        ):
            self._emit(
                f"nisa.tensor_scalar(dst={rs}, data={var}, op0=nl.add, "
                f"operand0={float(eps)!r})"
            )
            self._emit(f"nisa.activation(dst={rs}, op=nl.rsqrt, data={rs})")
            out = self._result_ap(chunk, dst)
            affine = []
            for operand in (weight, bias):
                if operand is None:
                    affine.append(None)
                    continue
                kind, access, _ = self._piece(chunk, operand, regions, {})
                if kind != "tile":
                    raise NotImplementedError(f"{node.name}: a {kind} affine")
                affine.append(access)
            scale, shift = affine
            if scale is None:
                self._emit(
                    f"nisa.tensor_scalar(dst={out}, data={self.ap(data)}, "
                    f"op0=nl.subtract, operand0={mean}, op1=nl.multiply, "
                    f"operand1={rs})"
                )
            else:
                self._emit(
                    f"nisa.scalar_tensor_tensor(dst={out}, "
                    f"data={self.ap(data)}, op0=nl.subtract, operand0={mean}, "
                    f"op1=nl.multiply, operand1={scale})"
                )
            if shift is None and scale is not None:
                self._emit(
                    f"nisa.tensor_scalar(dst={out}, data={out}, "
                    f"op0=nl.multiply, operand0={rs})"
                )
            elif shift is not None and scale is None:
                self._emit(
                    f"nisa.tensor_tensor(dst={out}, data1={out}, "
                    f"data2={shift}, op=nl.add)"
                )
            elif shift is not None:
                self._emit(
                    f"nisa.scalar_tensor_tensor(dst={out}, data={out}, "
                    f"op0=nl.multiply, operand0={rs}, op1=nl.add, "
                    f"operand1={shift})"
                )
            self._release(regions, held)

    def _moments(self, node, dst, x, normalized, regions):
        """Per run of 128 rows of ``x``, the mean and variance of each row
        over its columns, by ``bn_stats`` of each 512 columns into the
        scratch ``st`` and ``bn_aggr`` into ``mv``.  Yields ``(chunk, data,
        mean, var, rs, held)``: the run as a ``Chunk``, its window of ``x``,
        the access patterns of its means, variances and an ``rs`` column,
        and the region slots to release once the run is written.

        Raises:
            NotImplementedError: The norm is over several dims.
        """
        cols = x.shape[-1]
        if list(normalized) != [cols]:
            raise NotImplementedError(f"{node.name}: over several dims")
        pieces = math.ceil(cols / STATS_FREE)
        self._rows_written(dst)
        for box, first in self._row_runs(x):
            rows = math.prod(s for _, s in box[:-1])
            chunk = Chunk(x.shape, box, 0, cols, rows, first or 0)
            data = self._box(x, x.shape, box)
            held = [
                regions.take("st", STATS_PER_CHUNK * pieces),
                regions.take("mv", 2),
                regions.take("rs", 1),
            ]
            stats, moments, rstd = held
            for q in range(pieces):
                width = min(STATS_FREE, cols - q * STATS_FREE)
                chunk_stats = self._region_ap(
                    stats, chunk, STATS_PER_CHUNK, STATS_PER_CHUNK * q
                )
                piece = self.ap(data.columns(q * STATS_FREE, width))
                self._emit(f"nisa.bn_stats(dst={chunk_stats}, data={piece})")
            every = self._region_ap(stats, chunk, STATS_PER_CHUNK * pieces)
            mv = self._region_ap(moments, chunk, 2)
            self._emit(f"nisa.bn_aggr(dst={mv}, data={every})")
            mean = self._region_ap(moments, chunk, 1)
            var = self._region_ap(moments, chunk, 1, 1)
            rs = self._region_ap(rstd, chunk, 1)
            yield chunk, data, mean, var, rs, held

    def rms_norm_spread(self, node, dst, args, regions):
        """RMS norm of a row cut across the partitions (``Spread``) into
        ``dst``, laid out the same: each partition's squares on ScalarE,
        summed on the way, the partitions' sums totalled onto every
        partition by a ones-matmul into PSUM, the mean square plus eps and
        its rsqrt, then one pass scaling by it and the weight."""
        x, normalized, weight, eps = args
        tile = dst.tile
        parts, free = tile.parts, tile.free
        if list(normalized) != [parts * free]:
            raise NotImplementedError(f"{node.name}: over several dims")
        if not weight.tile.spread:
            raise NotImplementedError(f"{node.name}: a weight in rows")
        chunk = Chunk(dst.shape, None, 0, free, parts, 0)
        data = self.spread_ap(x, 0, free)
        scale = self.spread_ap(weight, 0, free)
        held = [
            regions.take("one", PARTITIONS),
            regions.take("sq", free),
            regions.take("ss", 1),
            regions.take("acc", 1),
            regions.take("rs", 1),
        ]
        ones, squares, sums, total, rstd = held
        ones_all = self._region_ap(ones, chunk, parts)
        self._emit(f"nisa.memset(dst={ones_all}, value=1.0)")
        squares = self._region_ap(squares, chunk)
        sums, total, rstd = (
            self._region_ap(t, chunk, 1) for t in (sums, total, rstd)
        )
        self._emit(
            f"nisa.activation(dst={squares}, op=nl.square, data={data}, "
            f"reduce_op=nl.add, reduce_res={sums}, "
            "reduce_cmd=nisa.reduce_cmd.reset_reduce)"
        )
        self._emit(
            f"nisa.nc_matmul(dst={total}, stationary={ones_all}, "
            f"moving={sums}, accumulate=False)"
        )
        self._emit(
            f"nisa.tensor_scalar(dst={rstd}, data={total}, op0=nl.multiply, "
            f"operand0={1 / (parts * free)!r}, op1=nl.add, "
            f"operand1={float(eps)!r})"
        )
        self._emit(f"nisa.activation(dst={rstd}, op=nl.rsqrt, data={rstd})")
        self._emit(
            f"nisa.scalar_tensor_tensor(dst={self.spread_ap(dst, 0, free)}, "
            f"data={data}, op0=nl.multiply, operand0={rstd}, "
            f"op1=nl.multiply, operand1={scale})"
        )
        self._release(regions, held)

    def rms_norm_kmajor(self, node, dst, args, regions):
        """RMS norm of a K-major ``[..., H, T]`` tile over ``H``, which lies
        across the partitions, into ``dst``.  Per run of a matmul's moving
        columns (the ``acc`` region's): the 128-row blocks squared on
        ScalarE, ``SQUARE_BLOCKS`` an instruction, the squares summed over
        the blocks and their partitions by ones-matmuls accumulating in
        PSUM -- which puts the sum on every partition -- the mean square's
        rsqrt, then per block one pass scaling by it and by the ``[H, 1]``
        weight's float32 column."""
        x, weight, eps = args
        tile = x.tile
        *lead, hidden, tokens = x.shape
        if math.prod(lead) != 1 or not x.whole() or not dst.whole():
            raise NotImplementedError(f"{node.name}: part of a K-major tile")
        if dst.shape != x.shape:
            raise NotImplementedError(f"{node.name}: into {dst.shape}")
        if hidden % PARTITIONS or weight.shape[-1] != 1:
            raise NotImplementedError(f"{node.name}: hidden size {hidden}")
        if tile.cols != tokens or dst.tile.cols != tokens:
            raise NotImplementedError(f"{node.name}: tiles of other columns")
        blocks = hidden // PARTITIONS
        (free,) = [cols for kind, cols in regions.tiles if kind == "acc"]
        chunk = Chunk(x.shape, None, 0, blocks, PARTITIONS, 0)
        ones_slot = regions.take("one", PARTITIONS)
        ones = self._region_ap(ones_slot, chunk, PARTITIONS)
        self._emit(f"nisa.memset(dst={ones}, value=1.0)")
        # The weight as float32 columns, block ``b``'s in column ``b``.
        column_slot = regions.take("wc", blocks)
        columns = self._region_ap(column_slot, chunk)
        w = weight.tile
        if not weight.whole() or w.layout == REPLICATED:
            raise NotImplementedError(f"{node.name}: a weight of {w.shape}")
        weights = (
            f"{w.array(weight.slot)}.ap(pattern=[[{w.free}, {PARTITIONS}], "
            f"[1, {blocks}]], offset=0)"
        )
        self._emit(f"nisa.tensor_copy(dst={columns}, src={weights})")
        column_tile, column = column_slot
        for lo, width in _pieces(tokens, free):
            acc = regions.take("acc", free)
            total = self._region_ap(acc, chunk, width)
            for g in range(0, blocks, SQUARE_BLOCKS):
                group = range(g, min(blocks, g + SQUARE_BLOCKS))
                square_slot = regions.take("sq", SQUARE_BLOCKS * free)
                square_tile, square = square_slot
                n = len(group)
                data = (
                    f"{tile.array(x.slot)}.ap(pattern=[[{tile.free}, "
                    f"{PARTITIONS}], [{tokens}, {n}], [1, {width}]], "
                    f"offset={g * tokens + lo})"
                )
                squares = (
                    f"{square_tile.array(square)}.ap(pattern=[["
                    f"{square_tile.free}, {PARTITIONS}], [{width}, {n}], "
                    f"[1, {width}]], offset=0)"
                )
                self._emit(
                    f"nisa.activation(dst={squares}, op=nl.square, "
                    f"data={data})"
                )
                for i, b in enumerate(group):
                    moving = (
                        f"{square_tile.array(square)}.ap(pattern=[["
                        f"{square_tile.free}, {PARTITIONS}], [1, {width}]], "
                        f"offset={i * width})"
                    )
                    self._emit(
                        f"nisa.nc_matmul(dst={total}, stationary={ones}, "
                        f"moving={moving}, accumulate={b > 0})"
                    )
                regions.release(square_slot)
            rstd_slot = regions.take("rq", free)
            rstd = self._region_ap(rstd_slot, chunk, width)
            self._emit(
                f"nisa.tensor_scalar(dst={rstd}, data={total}, "
                f"op0=nl.multiply, operand0={1 / hidden!r}, op1=nl.add, "
                f"operand1={float(eps)!r})"
            )
            self._emit(f"nisa.activation(dst={rstd}, op=nl.rsqrt, data={rstd})")
            regions.release(acc)
            out = dst.tile
            for b in range(blocks):
                block = (
                    f"pattern=[[{tile.free}, {PARTITIONS}], [1, {width}]], "
                    f"offset={b * tokens + lo})"
                )
                result = (
                    f"{out.array(dst.slot)}.ap(pattern=[[{out.free}, "
                    f"{PARTITIONS}], [1, {width}]], offset={b * tokens + lo})"
                )
                weight_b = (
                    f"{column_tile.array(column)}.ap(pattern=[["
                    f"{column_tile.free}, {PARTITIONS}], [1, 1]], offset={b})"
                )
                self._emit(
                    f"nisa.scalar_tensor_tensor(dst={result}, "
                    f"data={tile.array(x.slot)}.ap({block}, op0=nl.multiply, "
                    f"operand0={weight_b}, op1=nl.multiply, operand1={rstd})"
                )
            regions.release(rstd_slot)
        self._release(regions, [ones_slot, column_slot])

    # ------------------------------------------------------------------
    # Instructions, each cut only by the NeuronCore's fixed limits
    # ------------------------------------------------------------------

    def transpose(self, dst, src):
        """``dst = srcᵀ`` on TensorE into PSUM, a block of at most 128 x 128
        at a time: a 128-row run of ``src`` (a run of 128 columns of
        ``dst``), 128 of its columns (a run of 128 rows of ``dst``) at a
        time."""
        _, _, _, cols = src.span()
        for i, run in enumerate(src.runs()):
            _, rows, _, _ = run.span()
            for j, width in _pieces(cols, PARTITIONS):
                block = run.columns(j, width)
                part = dst.rows(j, width).columns(i * PARTITIONS, rows)
                self._emit(
                    f"nisa.nc_transpose(dst={self.ap(part)}, "
                    f"data={self.ap(block)})"
                )

    def matmul(self, dst, stationary, moving, accumulate):
        """``dst (+)= stationaryᵀ @ moving`` on TensorE into PSUM: both
        operands contraction-major, ``[K, M]`` and ``[K, N]``, contracted a
        128-row run at a time -- two runs at a time for 8-bit floats
        (``_double_rows``); ``accumulate`` adds the first to ``dst`` too."""
        runs = list(zip(stationary.runs(), moving.runs()))
        for j, group in enumerate(self._double_rows(stationary, moving, runs)):
            added = accumulate or j > 0
            if len(group) == 1:
                ((s, m),) = group
                self._emit(
                    f"nisa.nc_matmul(dst={self.ap(dst)}, "
                    f"stationary={self.ap(s)}, moving={self.ap(m)}, "
                    f"accumulate={added})"
                )
                continue
            (s, m), apart = group
            self._emit(
                f"nisa.nc_matmul(dst={self.ap(dst)}, "
                f"stationary={self._paired_ap(s, apart)}, "
                f"moving={self._paired_ap(m, apart)}, accumulate={added}, "
                "perf_mode=nisa.matmul_perf_mode.double_row)"
            )

    def _double_rows(self, stationary, moving, runs):
        """The 128-row runs ``runs`` -- ``(stationary, moving)`` pairs,
        each 128 rows after the one before -- in the groups one
        ``nc_matmul`` contracts: ``[run]`` alone, or ``[run, distance]`` for
        the run and the one ``distance`` runs after it.  Of 8-bit float
        operands from a run's start, TensorE's ``double_row`` mode takes
        two whole runs ``distance`` apart (``pair_distance``), as
        ``contraction_runs`` pairs the chunks of the contraction."""
        views = (stationary, moving)
        fp8 = all(
            v.tile.dtype_name in NL_FP8.values()
            and not v.tile.spread
            and v.tile.layout != REPLICATED
            and v.tile.banks == 1
            for v in views
        )
        if not fp8 or len(runs) < 2:
            return [[r] for r in runs]
        for v in views:
            self._assert(
                _same(self.first_partition(v), 0),
                f"{v.tile.var}: a contraction not from a run's start",
            )
        distance = pair_distance([v.tile.cols for v in views])
        depth = sum(s.span()[1] for s, _ in runs)
        groups = []
        for chunks in contraction_runs(depth, distance):
            first = runs[chunks[0][0] // PARTITIONS]
            if len(chunks) == 1:
                groups.append([first])
            else:
                groups.append([first, distance])
        return groups

    @staticmethod
    def _paired_ap(first, apart):
        """The access pattern of 128-row run ``first`` of a tile and the
        run ``apart`` runs after it, as one operand of a ``double_row``
        matmul: ``[128, 2, cols]``."""
        tile = first.tile
        row, _, col, cols = first.span()
        run = _binary(row, "//", PARTITIONS)
        base = _binary(_binary(run, "*", tile.cols), "+", col)
        pattern = [
            [tile.free, PARTITIONS],
            [apart * tile.cols, 2],
            [1, cols],
        ]
        array = tile.array(first.slot)
        return f"{array}.ap(pattern={pattern}, offset={base})"

    def conv(self, dst, node, operands, regions=None, accumulate=False):
        """Dense conv ``node`` of one output row into PSUM ``dst``, ``[out
        channels, positions]``, on TensorE: a ``bias`` (``operands``'
        third, if any) added first (``_bias``), then per tap of the window
        and per 128 input channels one matmul of the tap's weight columns
        (stationary) by the input positions it reads, ``stride`` apart
        (moving), each adding to the ones before, and the first to ``dst``
        when ``accumulate`` (a split reduction's later rounds).  The input
        tile holds its channels on the partitions (``layouts.Split``), its
        positions on the free dim; the weight, ``[in, kH, kW, out]``, its
        input channels.

        Raises:
            NotImplementedError: A conv reading padding, of several output
                rows, or of other channels than ``dst`` holds.
        """
        act, weight = operands[:2]
        bias = operands[2] if len(operands) > 2 else None
        kernel_h, kernel_w = weight.shape[1:3]
        stride = _pair_of(get_arg_value(node, 3, "stride", 1))
        padding = _pair_of(get_arg_value(node, 4, "padding", 0))
        dilation = _pair_of(get_arg_value(node, 5, "dilation", 1))
        if any(padding):
            raise NotImplementedError(f"{node.name}: a conv reading padding")
        _, channels, halo_h, halo_w = act.shape
        rows = (halo_h - dilation[0] * (kernel_h - 1) - 1) // stride[0] + 1
        cols = (halo_w - dilation[1] * (kernel_w - 1) - 1) // stride[1] + 1
        _, out_rows, _, out_cols = dst.span()
        features = weight.shape[3]
        if rows != 1 or (out_rows, out_cols) != (features, cols):
            raise NotImplementedError(
                f"{node.name}: {rows} output rows of {cols} into {dst.shape}"
            )
        if weight.shape[0] != channels:
            raise NotImplementedError(
                f"{node.name}: {weight.shape} by {act.shape}"
            )
        added = accumulate
        if bias is not None:
            self._bias(dst, bias, regions, True, accumulate)
            added = True
        out = self.ap(dst)
        for a in range(kernel_h):
            for b in range(kernel_w):
                for lo, count in _pieces(channels, PARTITIONS):
                    moving = self._conv_moving(
                        act,
                        lo,
                        count,
                        a * dilation[0],
                        b * dilation[1],
                        stride[1],
                        cols,
                    )
                    stationary = self._conv_weight(weight, lo, count, a, b)
                    self._emit(
                        f"nisa.nc_matmul(dst={out}, stationary={stationary}, "
                        f"moving={moving}, accumulate={added})"
                    )
                    added = True

    def _first_run(self, view, channel_dim, lo):
        """``(run, row)`` of channel ``lo`` of ``view`` of a ``Split`` tile:
        the 128-row run it starts, its row asserted a run's first."""
        tile = view.tile
        lead = tile.lead
        row = 0
        for d in range(lead):
            start = (
                view.starts[d]
                if d != channel_dim
                else _binary(view.starts[d], "+", lo)
            )
            row = _binary(_binary(row, "*", tile.shape[d]), "+", start)
        self._assert(
            _same(_binary(row, "%", PARTITIONS), 0),
            f"{tile.var}: channels not from a run's start",
        )
        return _binary(row, "//", PARTITIONS)

    def _conv_moving(self, act, lo, count, row, col, step, cols):
        """The access pattern of input channels ``lo .. lo + count`` of
        ``act``'s window, input row ``row`` and columns ``col + step * x``
        of output column ``x`` of ``cols``."""
        tile = act.tile
        if tile.lead != 2:
            raise NotImplementedError(
                f"{tile.var}: a conv input not in Split(2)"
            )
        run = self._first_run(act, 1, lo)
        width = tile.shape[3]
        offset = _sum(
            [
                _binary(run, "*", tile.cols),
                _binary(_binary(act.starts[2], "+", row), "*", width),
                _binary(act.starts[3], "+", col),
            ]
        )
        pattern = [[tile.free, count], [step, cols]]
        return f"{tile.array(act.slot)}.ap(pattern={pattern}, offset={offset})"

    def _conv_weight(self, weight, lo, count, a, b):
        """The access pattern of tap ``(a, b)``'s columns of ``weight``'s
        window, input channels ``lo .. lo + count``."""
        tile = weight.tile
        if tile.lead != 1:
            raise NotImplementedError(f"{tile.var}: a conv weight not Split(1)")
        run = self._first_run(weight, 0, lo)
        _, taps_h, taps_w, features = tile.shape
        tap = _binary(_binary(weight.starts[1], "+", a), "*", taps_w)
        tap = _binary(_binary(tap, "+", weight.starts[2]), "+", b)
        offset = _sum(
            [
                _binary(run, "*", tile.cols),
                _binary(tap, "*", features),
                weight.starts[3],
            ]
        )
        pattern = [[tile.free, count], [1, weight.sizes[3]]]
        return (
            f"{tile.array(weight.slot)}.ap(pattern={pattern}, offset={offset})"
        )

    def memset(self, dst, *, value, engine):
        """Every element of ``dst`` set to ``value`` on ``engine``."""
        for d in dst.runs():
            self._emit(
                f"nisa.memset(dst={self.ap(d)}, value={value!r}, "
                f"engine=nisa.{engine})"
            )

    def iota(self, dst):
        """``dst``, ``[rows, cols]``, holding each element's row: ``128 c +
        p`` at column ``c`` of partition ``p``, on GpSimd."""
        _, rows, _, cols = dst.span()
        if rows > PARTITIONS:
            raise NotImplementedError(f"{dst.tile.var}: iota over {rows} rows")
        self._emit(
            f"nisa.iota(dst={self.ap(dst)}, pattern=[[{PARTITIONS}, {cols}]], "
            "offset=0, channel_multiplier=1)"
        )

    def tensor_copy(self, dst, src, *, engine):
        """``dst = src`` on ``engine`` in one instruction, over every run of
        128 rows of both."""
        self._emit(
            f"nisa.tensor_copy(dst={self.ap(dst)}, src={self.ap(src)}, "
            f"engine=nisa.{engine})"
        )

    def range_select(self, dst, top, scores, bound, *, start, fill):
        """``dst`` = ``scores`` where the key, ``start`` plus the column, is
        at most the row's ``bound``, ``fill`` past it, on VectorE; ``top``
        each row's max of ``dst``."""
        bounds = self.ap(bound)
        self._emit(
            f"nisa.range_select(dst={self.ap(dst)}, "
            f"on_true_tile={self.ap(scores)}, comp_op0=nl.less_equal, "
            f"comp_op1=nl.less_equal, bound0={bounds}, bound1={bounds}, "
            f"reduce_res={self.ap(top)}, reduce_op=nl.maximum, "
            f"range_start={start}, on_false_value={fill!r})"
        )

    def tensor_scalar_reduce(self, dst, top, data):
        """``dst = data`` on VectorE, ``top`` each row's max of it."""
        self._emit(
            f"nisa.tensor_scalar_reduce(dst={self.ap(dst)}, "
            f"data={self.ap(data)}, op0=nl.multiply, operand0=1.0, "
            f"reduce_op=nl.maximum, reduce_res={self.ap(top)})"
        )

    def activation_reduce(self, dst, sums, data, bias, *, func, scale):
        """``dst = func(data * scale + bias)`` on ScalarE, ``bias`` a
        column, ``sums`` each row's sum of it."""
        self._emit(
            f"nisa.activation(dst={self.ap(dst)}, op=nl.{func}, "
            f"data={self._read_ap(data, dst)}, "
            f"bias={self._read_ap(bias, dst)}, scale={scale!r}, "
            f"reduce_op=nl.add, reduce_res={self.ap(sums)}, "
            "reduce_cmd=nisa.reduce_cmd.reset_reduce)"
        )

    def reciprocal(self, dst, data):
        """``dst = 1 / data`` on VectorE, a run of rows at a time."""
        for d, s in zip(dst.runs(), data.runs()):
            self._emit(f"nisa.reciprocal(dst={self.ap(d)}, data={self.ap(s)})")

    def tensor_reduce(self, dst, src, op):
        """Each row of ``src`` reduced by ``op`` into ``dst``'s column."""
        for d, s in zip(dst.runs(), src.runs()):
            self._emit(
                f"nisa.tensor_reduce(dst={self.ap(d)}, op=nl.{op}, "
                f"data={self.ap(s)}, axis=1, keepdims=True)"
            )

    def tensor_tensor(self, dst, a, b, op):
        """``dst = a op b``, elementwise."""
        self._emit(
            f"nisa.tensor_tensor(dst={self.ap(dst)}, "
            f"data1={self._read_ap(a, dst)}, data2={self._read_ap(b, dst)}, "
            f"op=nl.{op})"
        )

    def tensor_scalar(self, dst, data, operand0=None, *, op0, engine=None):
        """``dst = data op0 operand0``: a constant, or a column of one value
        per row; on ``engine`` when one is named."""
        on = "" if engine is None else f", engine=nisa.{engine}"
        self._emit(
            f"nisa.tensor_scalar(dst={self.ap(dst)}, "
            f"data={self._read_ap(data, dst)}, op0=nl.{op0}, "
            f"operand0={self._operand(operand0, dst)}{on})"
        )

    def activation(self, dst, data, bias, *, func, scale):
        """``dst = func(data * scale + bias)`` on ScalarE, ``bias`` a
        column."""
        self._emit(
            f"nisa.activation(dst={self.ap(dst)}, op=nl.{func}, "
            f"data={self._read_ap(data, dst)}, "
            f"bias={self._read_ap(bias, dst)}, scale={scale!r})"
        )

    def scalar_tensor_tensor(
        self, dst, data, *operands, op0, op1, operand0=None
    ):
        """``dst = (data op0 operand0) op1 operand1``: ``operand0`` a column
        or, recorded, a constant; ``operands`` the tiles read after
        ``data``, ``operand0`` (unless recorded) then ``operand1``."""
        if operand0 is None:
            operand0, operand1 = operands
        else:
            (operand1,) = operands
        self._emit(
            f"nisa.scalar_tensor_tensor(dst={self.ap(dst)}, "
            f"data={self._read_ap(data, dst)}, op0=nl.{op0}, "
            f"operand0={self._operand(operand0, dst)}, op1=nl.{op1}, "
            f"operand1={self._read_ap(operand1, dst)})"
        )

    def source(self, name):
        """The kernel's source, a function ``name`` of its reads."""
        args = ", ".join(self.read_vars)
        return (
            f"@nki.jit\ndef {name}({args}):\n"
            + "\n".join(self.lines)
            + f"\n    return {', '.join(self.results)}\n"
        )
