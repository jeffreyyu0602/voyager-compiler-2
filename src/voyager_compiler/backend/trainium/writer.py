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

import itertools
import math
import operator

import torch
from torch.fx import Node

from voyager_compiler.codegen.node_info import (
    SOFTMAX_OPS,
    op_name,
    reduced_dims,
)
from voyager_compiler.codegen.tiling import MemoryLevel
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.quantization.dtypes import MinifloatDtype
from voyager_compiler.shape_prop import get_arg_value

from .bufferize.layouts import LAYOUT_META, instruction_of
from .hardware import (
    PARTITIONS,
    IMMEDIATE,
    ROW_OPS,
    SELECT_ROW_MAX,
    SELECT_WIDTH,
    SELECTS,
    computes,
    contraction_runs,
    hbm_rows,
    is_depthwise,
    is_group_norm,
    moved_row_runs,
    pair_distance,
    row_groups,
    sums_blocks,
    sums_rows,
)
from .tile_layouts import REPLICATED, ROWS, Replicated, Split, Spread
from .ops import GATHER_LOAD, OFFSET_LOAD, RMS_NORM_KMAJOR, SCATTER_STORE
from .forms import (
    CHAIN_OP,
    OP_CLASS,
    REDUCTION,
    ROW_OP,
    SELECT,
    TENSOR_SCALAR_FORM,
    builds,
)
from .plan.base import SQUARE_BLOCKS
from .plan.vector import staged_kind
from .plan.chunks import (
    CHUNK_FREE,
    STATS_FREE,
    STATS_PER_CHUNK,
    position_pieces,
)

voyager = torch.ops.voyager
aten = torch.ops.aten
QUANTIZE = torch.ops.quantized_ops.quantize.default
PAD = torch.ops.aten.constant_pad_nd.default
DEQUANTIZE = torch.ops.quantized_ops.dequantize.default
WITH_SCRATCH = torch.ops.higher_order.with_scratch

# The bytes an instruction's PSUM access starts on a multiple of
# (neuronx-cc's verifier).
PSUM_ALIGN = 4
# An int64 (a position) is carried as int32, as wide as NKI computes; a
# boolean is a byte, 0 or 1.
NL_DTYPES = {
    torch.bfloat16: "nl.bfloat16",
    torch.float32: "nl.float32",
    torch.float16: "nl.float16",
    torch.int32: "nl.int32",
    torch.int64: "nl.int32",
    torch.bool: "nl.uint8",
    torch.uint32: "nl.uint32",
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
# What ``nc_match_replace8`` writes over each value a one-round select
# finds, so no later value matches it: not ``-inf``, which the row may hold.
TOP_K_FILL = -3.0e38
# The least key a select of several rounds selects among: its row is
# clamped to it first, so a ``-inf`` ranks with it, below every finite
# value, and ``-inf``, written over each value found, ranks below every key
# in the next rounds.  A value found at it is ``-inf``.
TOP_K_FLOOR = -float(torch.finfo(torch.float32).max)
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
    "identity",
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
    "bitwise_or": "logical_or",
}
# The ops clamping a value to bounds, by name: each bound's default.
CLAMPS = {"hardtanh": (-1.0, 1.0), "clamp": (None, None)}
# The unary ops ScalarE computes, each by the activation function of its
# name.
ACTIVATIONS = frozenset(
    (
        "exp",
        "silu",
        "sigmoid",
        "tanh",
        "rsqrt",
        "gelu",
        "sqrt",
        "relu",
        "softplus",
    )
)
# ScalarE's softplus is ``log(1 + exp(x))`` everywhere; torch's returns
# ``x`` past its threshold, which differs from it by ``log(1 + exp(-x))``,
# below a float32 ulp of ``x`` from a threshold of 20 on.
SOFTPLUS_MIN_THRESHOLD = 20
# The row ops a store writes beside their scratch regions: the planner's
# (``hardware.ROW_OPS``) and the K-major RMS norm.
WRITTEN_ROW_OPS = ROW_OPS | {RMS_NORM_KMAJOR}
# The softmaxes, each of ``(x, dim, ...)``.
SOFTMAXES = (aten.softmax.int, aten._softmax.default)
# The ALU operator of a reduction over a tile's last dim, by its name.
# A boolean is a byte of 0 or 1, so ``any`` is its maximum and ``all`` its
# minimum.
REDUCTIONS = {
    "amax": "maximum",
    "amin": "minimum",
    "sum": "add",
    "mean": "add",
    "prod": "multiply",
    "any": "maximum",
    "all": "minimum",
}
# The negations of a boolean, each its compare with 0.
NOTS = frozenset(("bitwise_not", "logical_not"))
# A sine and a cosine as ScalarE's sine of an angle brought into [-pi, pi]:
# the shift taking each to a sine.
SINE_SHIFTS = {"sin": 0.0, "cos": 0.5 * math.pi}
TURN = 2 * math.pi
MAX_POOL2D = aten.max_pool2d.default
ADAPTIVE_AVG_POOLS = (
    aten.adaptive_avg_pool2d.default,
    aten._adaptive_avg_pool2d.default,
)
# The largest finite value of each NKI 8-bit float, which a fill of an
# infinity takes: NKI writes no infinity.
FP8_LARGEST = {
    "nl.float8_e4m3": 240.0,
    "nl.float8_e4m3fn": 448.0,
    "nl.float8_e5m2": 57344.0,
}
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


def _hbm_strides(shape, offsets):
    """``(strides, offset)`` of a row-major HBM tensor of ``shape``: each
    dim's element stride, and the element offset of ``offsets`` (one
    expression or int per dim)."""
    strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
    return strides, _sum([_binary(o, "*", s) for o, s in zip(offsets, strides)])


def _tile_order(view, order, strides):
    """``(sizes, strides)`` per dim of ``view``'s tile of a load landing
    ``view`` through permutation ``order`` (view dim ``i`` holds HBM dim
    ``order[i]``) from an HBM tensor of ``strides``; a dim the view adds
    is dropped, one the tile has and the view squeezed is one element.

    Raises:
        NotImplementedError: ``view`` has another rank than ``order``.
    """
    view.unstepped()
    if len(view.dims) != len(order):
        raise NotImplementedError(
            f"{view.tile.var}: a window {view.shape} landed through {order}"
        )
    sizes = [1] * len(view.tile.shape)
    steps = [0] * len(view.tile.shape)
    for position, dim in enumerate(view.dims):
        if dim is not None:
            sizes[dim] = view.sizes[dim]
            steps[dim] = strides[order[position]]
    return sizes, steps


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


def _windowed(node, source):
    """Slice ``node`` of the on-chip view ``source``: its window of
    ``source``, stepping (``View.step``) for a slice with a step along the
    tile's last dim.

    Raises:
        NotImplementedError: The slice steps along another dim than the
            tile's last, of a window that steps already, or of a tile cut
            across the partitions.
    """
    shape = source.shape
    arguments = list(node.args[1:])
    defaults = [0, None, None, 1]
    dim, start, end, step = arguments + defaults[len(arguments) :]
    dim %= len(shape)
    start = start or 0
    end = shape[dim] if end is None else min(end, shape[dim])
    offsets = [0] * len(shape)
    sizes = list(shape)
    offsets[dim], sizes[dim] = start, max(0, -(-(end - start) // step))
    window = subview(source, offsets, sizes)
    if step == 1:
        return window
    if (
        source.dims[dim] != len(source.tile.shape) - 1
        or source.step != 1
        or source.tile.spread
    ):
        raise NotImplementedError(
            f"{node.name}: a slice with a step of a tile dim other than "
            "its last, or of a stepped window"
        )
    window.step = step
    return window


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


def _normalizes_last_dim(node, args):
    """Whether row op ``node`` of ``args`` normalizes its input's last dim
    alone: a softmax over it, a norm of a one-dim normalized shape."""
    if node.target in SOFTMAX_OPS:
        rank = len(args[0].shape)
        return args[1] % rank == rank - 1
    return len(args[1]) == 1


def _reduces_last_dim(node):
    """Whether ``node`` is a reduction of ``REDUCTIONS`` of each row of its
    input along its last dim alone: the dims it reduces (``reduced_dims``,
    every dim when it names none) are the last and dims of one element."""
    if node.op != "call_function" or op_name(node) not in REDUCTIONS:
        return False
    shape = node.args[0].value.shape
    rank = len(shape)
    reduced = reduced_dims(node, rank)
    return rank - 1 in reduced and all(
        shape[d] == 1 for d in reduced if d != rank - 1
    )


def _per_dim(value, spatial):
    """``value``, an int or a list, as one int per dim of ``spatial``."""
    if isinstance(value, int):
        return (value,) * spatial
    value = tuple(value)
    return value * (spatial // len(value))


def _pair_of(value):
    """``value``, an int or a pair, as a pair."""
    return tuple(value) if isinstance(value, (list, tuple)) else (value, value)


def _literal(value):
    """A number as the kernel's source writes it, an instruction's scalar
    operand, which the engines take in float32: an infinity as float32's
    largest finite value of its sign (neuronx-cc refuses an infinite
    scalar operand, NCC_IBIR211), any other by its ``repr``."""
    if isinstance(value, float) and math.isinf(value):
        return repr(math.copysign(torch.finfo(torch.float32).max, value))
    return repr(value)


def _widened(access, cols):
    """A column's access pattern (its last entry ``[1, 1]``) read ``cols``
    columns wide, stepping 0 along them."""
    head, tail = access.rsplit("[1, 1]]", 1)
    return f"{head}[0, {cols}]]{tail}"


def _spread_window(view):
    """``(start, width, row, rows)`` of ``view``, a window of the columns of
    a tile cut across the partitions whose partitions each hold whole rows:
    its first column and width, the tile's row length and the rows each
    partition holds; ``None`` for a whole slot.

    Raises:
        NotImplementedError: The window is no window of whole rows'
            columns, or the partitions do not hold whole rows.
    """
    if view.whole():
        return None
    tile = view.tile
    shape, last = tile.shape, len(tile.shape) - 1
    row = shape[-1]
    start = view.starts[last]
    if (
        view.step != 1
        or not isinstance(start, int)
        or tile.free % row
        or any(view.starts[d] != 0 for d in range(last))
        or tuple(view.sizes[:last]) != tuple(shape[:last])
    ):
        raise NotImplementedError(
            f"{tile.var}: part of a tile cut across the partitions other "
            "than a window of its rows' columns"
        )
    return start, view.sizes[last], row, tile.free // row


def _independent_chains(ops):
    """``ops`` (``KernelWriter._flatten``'s) cut into the chains no op of
    another reads, each in order, the chains in the order of their first
    ops."""
    position = {node: i for i, (node, _) in enumerate(ops)}
    joined = list(range(len(ops)))

    def root(i):
        while joined[i] != i:
            i = joined[i]
        return i

    def refs(args):
        for arg in args:
            if isinstance(arg, OpRef):
                yield arg
            elif isinstance(arg, (list, tuple)):
                yield from refs(arg)

    for i, (_, args) in enumerate(ops):
        for ref in refs(args):
            if ref.node in position:
                joined[root(position[ref.node])] = root(i)
    chains = {}
    for i, op in enumerate(ops):
        chains.setdefault(root(i), []).append(op)
    return list(chains.values())


def _pieces(n, size):
    """``(start, extent)`` of ``n`` cut into pieces of at most ``size``."""
    return [(lo, min(size, n - lo)) for lo in range(0, n, size)]


def _flat_boxes(dims, start, stop):
    """Boxes -- ``(start, size)`` per dim of ``dims`` -- covering the
    elements ``start .. stop`` of ``dims`` in row-major order, in order."""
    if start >= stop:
        return []
    if not dims:
        return [()]
    inner = math.prod(dims[1:])
    first, low = divmod(start, inner)
    last, high = divmod(stop, inner)
    if first == last:
        return [((first, 1),) + b for b in _flat_boxes(dims[1:], low, high)]
    boxes = []
    if low:
        boxes += [((first, 1),) + b for b in _flat_boxes(dims[1:], low, inner)]
        first += 1
    if last > first:
        boxes.append(((first, last - first),) + tuple((0, n) for n in dims[1:]))
    if high:
        boxes += [((last, 1),) + b for b in _flat_boxes(dims[1:], 0, high)]
    return boxes


def row_runs(shape):
    """Boxes -- ``(start, size)`` per dim -- cutting a value of ``shape``
    into runs of at most 128 rows (its leading dims flattened), each within
    one run of 128 rows of the flattened ones (the partitions an
    instruction covers), its last dim whole: a run of 128 rows that is no
    box of the leading dims is cut into the fewest boxes that are."""
    shape = tuple(shape) or (1,)
    lead = shape[:-1]
    rows = math.prod(lead)
    runs = []
    for start in range(0, rows, PARTITIONS):
        stop = min(start + PARTITIONS, rows)
        for box in _accessible_boxes(shape, start, stop):
            runs.append(box + ((0, shape[-1]),))
    return runs


def _accessible_boxes(shape, start, stop):
    """Boxes of the leading dims of ``shape`` covering its flattened rows
    ``start .. stop`` (within one run of 128), each on partitions an engine
    may access (``_engine_may_access``): a box that is not is cut into the
    longest accessible pieces from its first partition on, each boxed
    again.

    Raises:
        NotImplementedError: A piece starts on a partition no engine may
            start from.
    """
    lead = shape[:-1]
    boxes, first = [], start
    for box in _flat_boxes(lead, start, stop):
        count = math.prod(size for _, size in box)
        partition = first % PARTITIONS
        if _engine_may_access(partition, count):
            boxes.append(box)
        elif partition % 32 or count <= _accessible_count(partition):
            raise NotImplementedError(
                f"{shape}: a run of {count} rows from partition "
                f"{partition}, where no engine may start"
            )
        else:
            middle = first + _accessible_count(partition)
            boxes += _accessible_boxes(shape, first, middle)
            boxes += _accessible_boxes(shape, middle, first + count)
        first += count
    return boxes


def _accessible_count(first):
    """The most partitions an engine may access from partition ``first``
    (``_engine_may_access``)."""
    if first == 0:
        return PARTITIONS
    return 64 if first == 64 else 32


def _squeezed(dims):
    """``dims`` without its dims of one."""
    return [n for n in dims if n != 1]


def _engine_may_access(first, count):
    """Whether an engine may access ``count`` partitions from ``first``:
    up to 32 from 0, 32, 64 or 96, up to 64 from 0 or 64, more from 0
    (neuronx-cc's verifier)."""
    if first == 0:
        return True
    if first == 64:
        return count <= 64
    return first % 32 == 0 and count <= 32


class Tile:
    """An on-chip buffer of ``slots`` slots of logical ``shape`` and
    ``dtype``, each ``[parts, free]`` elements, named ``var``.

    Under ``ROWS`` the leading dims are flattened into rows and the last dim
    is the columns; row ``r`` lies on partition ``r % 128``, in the
    ``r // 128``-th run of ``cols`` elements of its free dim (in PSUM, a
    run padded to a 4-byte boundary).  Under
    ``Split`` the first ``lead`` dims are the rows and the others,
    flattened, the columns.  Under
    ``REPLICATED`` the slot's rows are copied onto partitions, row ``p %
    rows`` onto partition ``p``: onto the ``Replicated`` layout's
    partitions (``filled``), every partition for a plain ``REPLICATED``.
    Under ``Spread`` its elements, row-major, are cut evenly across the
    layout's partitions.  A slot is one array, or in PSUM one per
    ``bank_cols`` elements of its free dim: no array outgrows a PSUM bank.
    ``var`` holds the slot's array, a tuple of the slots' when there are
    several, each a tuple of its banks' when there are several.

    Args:
        bank_cols: The elements of a PSUM bank, per partition, for a PSUM
            tile; ``None`` for an SBUF one.

    Attributes:
        filled: The partitions a ``REPLICATED`` tile's copies fill.
        narrow: A ``REPLICATED`` tile an instruction wrote on its own rows'
            partitions alone (row ``r`` on partition ``r``), so no other
            partition holds a copy.
        spacing: Elements apart in its arrays: 2 for an 8-bit float in
            PSUM, where TensorE writes one in two bytes; else 1.
        dtype_name: The NKI type its arrays hold.
    """

    def __init__(self, var, shape, slots, layout, dtype, bank_cols=None):
        self.filled = PARTITIONS
        if isinstance(layout, Replicated):
            layout, self.filled = REPLICATED, layout.parts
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
            if self.rows > PARTITIONS:
                raise NotImplementedError(
                    f"{shape}: replicated, {self.rows} rows"
                )
            self.parts, self.free = PARTITIONS, self.cols
        else:
            self.parts = min(self.rows, PARTITIONS)
            if bank_cols is not None and self.rows > PARTITIONS:
                # In PSUM each run of 128 rows starts on a 4-byte boundary,
                # where an instruction's PSUM access must start (an 8-bit
                # float takes two bytes there, ``spacing``).
                align = max(1, PSUM_ALIGN // max(dtype.itemsize, 1))
                self.cols = math.ceil(self.cols / align) * align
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
    kernel ``argument`` it reads, or a result it allocates.

    Attributes:
        indirect: What every access pattern of it adds: the offsets of an
            indirect DMA (``indirect``), empty for none.
        skip: Its DMAs move nothing for a position outside its rows
            (``oob_mode.skip``).
    """

    def __init__(self, var, shape, argument, node=None):
        self.var, self.argument = var, argument
        self.shape = tuple(shape) or (1,)
        self.node = node
        self.indirect = ""
        self.skip = False


class Register:
    """A value the kernel holds in a register, named ``var``: a device
    loop's step, which an access pattern takes only as an indirect DMA's
    offset (``scalar_offset``)."""

    def __init__(self, var):
        self.var = var


def indirect(hbm, rows, offsets, skip=False):
    """``hbm`` seen as ``rows`` rows of its elements, each access pattern
    moved by ``offsets``: an indirect DMA's ``scalar_offset`` or
    ``vector_offset`` source, its rows the first dim (``indirect_dim``)."""
    width = math.prod(hbm.shape) // rows
    seen = Hbm(f"{hbm.var}.reshape(({rows}, {width}))", (rows, width), False)
    seen.node = hbm.node
    seen.indirect = f", {offsets}, indirect_dim=0"
    seen.skip = skip
    return seen


class HbmWindow:
    """A window of HBM tensor ``tensor`` (an ``Hbm``) from ``starts``, its
    rank's, which the program passes as a view: the kernel moves the
    tensor's elements there.  ``dims`` is, for a window the program also
    regroups by unit dims, the tensor's dim each dim of the kernel's value
    is (``None`` for a unit dim the tensor's window does not have); ``None``
    when the value has the tensor's dims.  A window within a host window of
    an argument (a host ``voyager.subview``) names it in ``host``, ``(starts,
    sizes)`` in the tensor's dims, its own start from the host window's in
    ``inner``; ``host`` is ``None`` for any other."""

    def __init__(self, tensor, starts, dims=None, host=None, inner=None):
        self.tensor, self.starts, self.dims = tensor, starts, dims
        self.host, self.inner = host, inner


class StoredWindow:
    """The result a kernel stores host window ``host`` (``HbmWindow.host``)
    of an argument into: ``result``, an ``Hbm`` of the window's shape;
    ``loops``, the loops open at the first store into it."""

    def __init__(self, host, result, loops):
        self.host, self.result, self.loops = host, result, loops


class SharedWindow(Exception):
    """A kernel accesses argument ``node``, which it stores into through
    one host window, otherwise than ``KernelWriter._retarget`` allows: it is
    written again with ``node`` copied whole."""

    def __init__(self, node):
        super().__init__(node.name)
        self.node = node


def _within(inner, outer):
    """Whether host window ``inner`` lies inside ``outer`` (``(starts,
    sizes)`` each)."""
    return all(
        o <= i and i + n <= o + m
        for i, n, o, m in zip(inner[0], inner[1], outer[0], outer[1])
    )


def _apart(one, other):
    """Whether host windows ``one`` and ``other`` share no element; a
    ``None`` window, the whole tensor, shares one with any."""
    if one is None:
        return False
    return any(
        a + n <= b or b + m <= a
        for a, n, b, m in zip(one[0], one[1], other[0], other[1])
    )


# The host views that only add or drop dims of one element.
UNIT_VIEWS = (
    aten.reshape.default,
    aten.view.default,
    aten.unsqueeze.default,
    aten.squeeze.dim,
)


def _host_window(node):
    """``(window, dims)`` when ``node`` is a window of an HBM tensor the
    program takes -- a host ``voyager.subview`` of whole steps at a start
    known as it is written -- seen through host views that only add or
    drop dims of one element: ``dims`` is ``HbmWindow.dims``, ``None`` for
    the window itself; else ``None``."""
    value = node
    while (
        node.op == "call_function"
        and node.target in UNIT_VIEWS
        and not is_on_chip(node)
    ):
        node = node.args[0]
    if node.op != "call_function" or node.target is not voyager.subview.default:
        return None
    src, offsets, sizes, strides, *rest = node.args
    squeeze = rest[0] if rest else node.kwargs.get("squeeze_dim")
    if (
        is_on_chip(src)
        or any(s != 1 for s in strides)
        or not all(isinstance(o, int) for o in offsets)
    ):
        return None
    if value is node and not squeeze:
        return node, None
    # Each dim of the value longer than one is the next such dim of the
    # window; the value's other dims are none of the tensor's.
    shape = tuple(value.value.shape)
    long = [d for d, n in enumerate(sizes) if n != 1]
    if [n for n in shape if n != 1] != [sizes[d] for d in long]:
        return None
    dims, at = [], 0
    for n in shape:
        if n == 1:
            dims.append(None)
        else:
            dims.append(long[at])
            at += 1
    if not dims or dims[-1] != len(sizes) - 1:
        # A tile's columns are a run of the tensor's last dim only so.
        return None
    return node, dims


class View:
    """A window of slot ``slot`` of a ``Tile``: ``starts`` (ints or
    expressions) and ``sizes`` per dim of the tile's shape, ``dims`` the
    tile dim each dim of the view is (a squeezed dim is dropped; ``None`` a
    unit dim the tile has not), ``slotted`` when the view still holds every
    slot, its slot dim leading.  ``step`` is the elements between two the
    window reads along the tile's last dim (a slice with a step): its size
    there counts the elements read, its start the first."""

    def __init__(self, tile, slot, starts, sizes, dims, slotted=False, step=1):
        self.tile, self.slot = tile, slot
        self.starts, self.sizes = tuple(starts), tuple(sizes)
        self.dims, self.slotted = tuple(dims), slotted
        self.step = step

    def unstepped(self):
        """The view, which a reader of unit-step windows alone takes.

        Raises:
            NotImplementedError: The view steps along the tile's last dim.
        """
        if self.step != 1:
            raise NotImplementedError(
                f"{self.tile.var}: a window stepping by {self.step} read "
                "where only unit-step windows are built"
            )
        return self

    @property
    def shape(self):
        return tuple(1 if d is None else self.sizes[d] for d in self.dims)

    def walks_columns(self):
        """Whether an access pattern reads the view's columns by a walk of
        its column dims (``column_walk``) rather than as one run: it steps,
        or it cuts a column dim beside another longer than one (a head's
        half of each of several heads, ``[rows, heads, half]`` of ``[rows,
        heads, head]``)."""
        if self.step != 1:
            return True
        shape, sizes = self.tile.shape, self.sizes
        inner = False
        for d in range(self.tile.lead, len(shape)):
            if inner and sizes[d] != shape[d]:
                return True
            inner = inner or sizes[d] > 1
        return False

    def whole(self):
        """Whether the view is all of its slot."""
        return (
            self.step == 1
            and all(s == 0 for s in self.starts)
            and self.sizes == self.tile.shape
        )

    def span(self, stepped=False):
        """``(row, rows, col, cols)`` of the window in the tile's rows and
        columns, ``row`` and ``col`` ints or expressions; for a view whose
        columns an access pattern walks (``walks_columns``), which a caller
        ``stepped`` reads, ``col`` is its first column and ``cols`` counts
        the columns it reads (``column_walk``).

        Raises:
            NotImplementedError: The window's rows are not one run, or its
                columns are walked and the caller reads one run alone.
        """
        shape, starts, sizes = self.tile.shape, self.starts, self.sizes
        lead = self.tile.lead
        if self.step != 1 and not stepped:
            self.unstepped()
        row, inner = 0, False
        for d in range(lead):
            if inner and sizes[d] != shape[d]:
                raise NotImplementedError(f"{sizes} of {shape}: split rows")
            inner = inner or sizes[d] > 1
            row = _binary(_binary(row, "*", shape[d]), "+", starts[d])
        col, inner = 0, False
        for d in range(lead, len(shape)):
            if inner and sizes[d] != shape[d] and not stepped:
                raise NotImplementedError(f"{sizes} of {shape}: split columns")
            inner = inner or sizes[d] > 1
            col = _binary(_binary(col, "*", shape[d]), "+", starts[d])
        return row, math.prod(sizes[:lead]), col, math.prod(sizes[lead:])

    def column_walk(self):
        """``[step, count]`` per column dim of the view longer than one, and
        its last, in elements of the tile's free axis: the last dim's by
        the view's ``step``, each other by its stride on the free axis."""
        shape, sizes = self.tile.shape, self.sizes
        walk = []
        for d in range(self.tile.lead, len(shape)):
            stride = math.prod(shape[d + 1 :])
            if d == len(shape) - 1:
                stride = self.step
            if sizes[d] > 1 or d == len(shape) - 1:
                walk.append([stride, sizes[d]])
        return walk

    def moved(self, dim, start, count):
        """The view with dim ``dim``'s window moved ``start`` on and cut to
        ``count`` elements (elements read, along a stepped last dim)."""
        starts, sizes = list(self.starts), list(self.sizes)
        if dim == len(self.tile.shape) - 1:
            start = _binary(start, "*", self.step)
        starts[dim] = _binary(starts[dim], "+", start)
        sizes[dim] = count
        return View(
            self.tile, self.slot, starts, sizes, self.dims, step=self.step
        )

    def columns(self, start, count):
        """Columns ``start .. start + count`` of the view."""
        return self.moved(len(self.tile.shape) - 1, start, count)

    def rows(self, start, count):
        """Rows ``start .. start + count`` of the view, whose rows are one
        dim."""
        lead = len(self.tile.shape) - 1
        if not lead:
            # A tile of one dim is one row.
            if (start, count) != (0, 1):
                raise NotImplementedError(
                    f"{self.tile.var}: rows {start}+{count} of one row"
                )
            return self
        dim = next((d for d in range(lead) if self.sizes[d] > 1), lead - 1)
        return self.moved(dim, start, count)

    def runs(self):
        """The view cut into its runs of at most 128 rows, each a view."""
        _, rows, _, _ = self.span(stepped=True)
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
    missing = len(src.dims) - len(offsets)
    if missing:
        # A slot of a 0-d tile holds its element as shape ``(1,)``
        # (``Tile``): the window of a 0-d value names no dim of it.
        if missing != 1 or src.tile.shape != (1,) or offsets:
            raise NotImplementedError(
                f"{src.tile.var}: a window of {len(offsets)} dims of a "
                f"view of {len(src.dims)}"
            )
        offsets, sizes, squeeze = [0], [1], [0]
    starts, extents = list(src.starts), list(src.sizes)
    last = len(src.tile.shape) - 1
    for i, d in enumerate(src.dims):
        if d is None:
            continue
        offset = offsets[i]
        if d == last:
            # Along a stepped last dim the offset counts elements read.
            offset = _binary(offset, "*", src.step)
        starts[d] = _binary(starts[d], "+", offset)
        extents[d] = sizes[i]
    dims = [d for i, d in enumerate(src.dims) if i not in squeeze]
    return View(src.tile, slot, starts, extents, dims, step=src.step)


def reshape(src, shape):
    """On-chip view ``src`` viewed as ``shape``: ``src`` itself at its own
    shape; the same window, its unit dims added or dropped, or, a whole
    slot, its rows regrouped (the same rows and columns) or, cut across the
    partitions, any shape of its elements."""
    shape = tuple(shape)
    if src.slotted:
        tile = src.tile
        if tile.shape == shape[1:] and tile.slots == shape[0]:
            return src
        raise NotImplementedError(f"a slotted buffer viewed as {shape}")
    if shape == src.shape:
        return src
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
    return View(src.tile, src.slot, src.starts, src.sizes, dims, step=src.step)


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
        return _columns_regrouped(src, shape)
    if src.whole() and len(shape) >= 1:
        alias = tile.alias(shape)
        rank = len(alias.shape)
        return View(alias, src.slot, (0,) * rank, alias.shape, range(rank))
    if [n for n in shape if n != 1] == [n for n in (rows, cols) if n != 1]:
        # The run as a window of the slot seen as its rows and columns.
        flat = tile.alias((tile.rows, tile.cols))
        window = View(flat, src.slot, (row, col), (rows, cols), (0, 1))
        return reshape(window, shape)
    # The run's rows split into the leading dims of ``shape``: a window of
    # the slot seen as its whole groups of the inner leading dims' rows
    # (rows past the last whole group are left out), from a group's first
    # row.
    lead = [n for n in shape[:-1] if n != 1]
    inner = math.prod(lead[1:])
    if (
        not lead
        or not isinstance(row, int)
        or row % inner
        or row + rows > tile.rows // inner * inner
    ):
        raise NotImplementedError(f"{src.shape} of a slot viewed as {shape}")
    alias = tile.alias((tile.rows // inner, *lead[1:], tile.cols))
    starts = (row // inner,) + (0,) * (len(lead) - 1) + (col,)
    window = View(alias, src.slot, starts, (*lead, cols), range(len(lead) + 1))
    return reshape(window, shape)


def _columns_regrouped(src, shape):
    """``src``, a window of one run of rows from its slot's first column, its
    columns regrouped: viewed as ``shape``, whose last two dims split the
    window's columns into rows of the last dim's length and whose one dim
    longer than 1 ahead of them holds the window's rows (a dense conv's
    slice in PSUM, ``[out channels, rows * columns]``, as ``[1, out
    channels, rows, columns]``).  The view is of the slot seen as its rows
    by runs of the last dim's columns.

    Raises:
        NotImplementedError: ``shape`` is no such regrouping of ``src``, or
            the window starts past its slot's first column.
    """
    tile = src.tile
    row, rows, col, cols = src.span()
    lead = [i for i, n in enumerate(shape[:-2]) if n != 1]
    if (
        len(shape) < 2
        or shape[-2] * shape[-1] != cols
        or math.prod(shape[:-2]) != rows
        or len(lead) > 1
        or col != 0
        or tile.spread
        or tile.layout == REPLICATED
    ):
        raise NotImplementedError(f"{src.shape} viewed as {shape}")
    width = shape[-1]
    alias = Tile.__new__(Tile)
    alias.__dict__.update(tile.__dict__)
    alias.shape = (tile.rows, math.ceil(tile.cols / width), width)
    alias.lead = 1
    dims = [None] * (len(shape) - 2) + [1, 2]
    for i in lead:
        dims[i] = 0
    return View(alias, src.slot, (row, 0, 0), (rows, shape[-2], width), dims)


class OpRef:
    """The value op ``node`` of an elementwise chain computes; result
    ``index`` of an op of several results (``None`` for its one)."""

    def __init__(self, node, index=None):
        self.node = node
        self.index = index

    def __getitem__(self, index):
        return OpRef(self.node, index)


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
        """The region of ``kind`` and ``cols`` columns, or else the
        narrowest of ``kind`` wider than that, whose first ``cols`` columns
        a narrower chunk takes (an eviction slice a crop ends inside,
        ``bufferize.gemm._cropped_region``).

        Raises:
            NotImplementedError: The op has no such region.
        """
        tile = self.tiles.get((kind, cols))
        if tile is None:
            wider = [c for k, c in self.tiles if k == kind and c > cols]
            tile = self.tiles[kind, min(wider)] if wider else None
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


def _alu_accepts(op):
    """Whether an engine's ALU takes ``op``: an unscaled operand (an
    ``add``'s ``alpha`` of 1), a bitwise op of booleans."""
    if op.kwargs.get("alpha", 1) != 1:
        return False
    return not op_name(op).startswith("bitwise") or op.value.dtype == torch.bool


def _of_booleans(op):
    """Whether ``op`` reads a boolean, as a negation compares it with 0."""
    return op.args[0].value.dtype == torch.bool


def _rounds(op):
    """Whether division ``op`` rounds its quotient (a floor division)."""
    return op.kwargs.get("rounding_mode") is not None


def _activation_accepts(op):
    """Whether ScalarE's activation of ``op``'s name computes ``op``: a
    softplus only of beta 1 past ``SOFTPLUS_MIN_THRESHOLD``."""
    if op_name(op) != "softplus":
        return True
    return (
        get_arg_value(op, 1, "beta", 1) == 1
        and get_arg_value(op, 2, "threshold", SOFTPLUS_MIN_THRESHOLD)
        >= SOFTPLUS_MIN_THRESHOLD
    )


def _selects_largest(op):
    """Whether select ``op`` takes the largest of a row: a ``topk`` of the
    largest, or a ``max`` along a dim."""
    if op.target is aten.topk.default:
        return get_arg_value(op, 3, "largest", True)
    return op.target is aten.max.dim


def _stored(node):
    """Whether a store writes ``node``, or an alias a builder recorded the
    result's op on (``bufferize.gemm.FormPass``)."""
    return any(
        user.target is voyager.insert.default
        or (user.target is aten.alias.default and _stored(user))
        for user in node.users
    )


def _rms_norm_args(node, args):
    """``(x, normalized_shape, weight, eps)`` of RMS norm ``node`` read with
    operands ``args``: an argument FX left out at its default (``weight``
    ``None``), and ``eps`` ``None`` as torch takes it, its input's dtype's
    epsilon."""
    x, normalized, weight, eps = (list(args) + [None, None])[:4]
    if eps is None:
        eps = torch.finfo(node.args[0].value.dtype).eps
    return x, normalized, weight, eps


class KernelWriter:
    """One kernel's NKI source, written from its nodes of the bufferized
    graph ``gm``.

    Args:
        gm: The bufferized graph.
        nodes: The kernel's top-level nodes of ``gm``, in order.
        psum_bank_bytes: Bytes of a PSUM bank, per partition
            (``TrainiumConfig.psum_bank_bytes``).
        written: The HBM tensors a step before wrote under another name: a
            window of one regrouped by unit dims is read as the program
            hands it, not as the tensor.

    A kernel storing into an argument through one host window returns
    only that window, which the program copies into the tensor
    (``windows``), when every access of the argument after its first store
    is inside the window or apart from it; otherwise it copies the argument
    whole and returns the copy (``_write_into_argument``).

    Attributes:
        reads: The HBM tensors the kernel reads, its arguments, in order.
        writes: The HBM tensors it allocates and returns, in order.
        written_arguments: The reads it stores into, which it returns.
        windows: The host window, ``(starts, sizes)``, each one of
            ``written_arguments`` it returns only a window of is stored by.
        lines: The body, statement by statement.
    """

    def __init__(self, gm, nodes, psum_bank_bytes, written=()):
        self.psum_bank_bytes = psum_bank_bytes
        self.written = set(written)
        # The arguments stored into that are copied whole (``_retarget``).
        self.whole_copies = set()
        while True:
            try:
                self._write_kernel(gm, nodes)
                return
            except SharedWindow as shared:
                self.whole_copies.add(shared.node)

    def _write_kernel(self, gm, nodes):
        """Write the kernel's ``nodes`` of ``gm`` from a fresh state."""
        # The variables of the kernel's PSUM tiles.
        self.psum = set()
        self.reads, self.writes, self.results = [], [], []
        # The kernel's argument names, one per read, the ``Hbm`` of each
        # read, and the reads it stores into, which it returns copied
        # (``_write_into_argument``) or as the window it stores
        # (``_retarget``), by argument.
        self.read_vars, self.arguments = [], {}
        self.written_arguments = set()
        self.windows, self.stored_windows = {}, {}
        # The loops open where each statement is written, outermost first,
        # and each argument's loads before its first store, ``(host window
        # or None, the loops open there)`` (``_retarget``).
        self.open_loops, self.early_loads = [], {}
        # Each one-element HBM operand's column, loaded once (``(tile,
        # slot)``, by the ``Hbm``'s id), the line the top-level node being
        # written starts at, the HBM tensors that node stores into and the
        # columns it reads.
        self.scalar_columns, self.top_start = {}, 0
        self.top_stored, self.top_columns = set(), set()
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
            self.top_start = len(self.lines)
            self.top_stored, self.top_columns = set(), set()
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
        found = _host_window(node)
        if found is not None and found[1] is not None:
            root = found[0].args[0]
            while root.op == "call_function" and root.target in VIEWS:
                root = root.args[0]
            if root in self.written:
                found = None
        if found is not None:
            window, dims = found
            source, offsets, sizes = window.args[:3]
            tensor = self._read(source)
            host = (tuple(offsets), tuple(sizes))
            if not isinstance(tensor, Hbm) or not tensor.argument:
                host = None
            inner = [0] * len(offsets)
            return HbmWindow(tensor, list(offsets), dims, host, inner)
        if node not in self.arguments:
            self.reads.append(node)
            self.read_vars.append(f"in{len(self.reads) - 1}")
            var = self.read_vars[-1]
            self.arguments[node] = Hbm(var, node.value.shape, True, node)
        return self.arguments[node]

    def _retarget(self, hbm, store):
        """What a DMA of ``hbm`` (an ``Hbm`` or ``HbmWindow``), a ``store``
        or a load, moves.  The first store into an argument through a host
        window makes the window a result of its own (``StoredWindow``);
        from then on an access inside the window moves that result, a load
        apart from it the argument.  A load sharing an element with the
        window inside a loop open at that first store runs both before and
        after stores of the loop's other steps, which the whole copy alone
        gives it.

        Raises:
            SharedWindow: The argument stored into through a host window is
                accessed otherwise after that store: through no host window,
                or one that overlaps it in part, or stored apart from it; or
                a loop open at that store loads an element of the window.
        """
        tensor = hbm.tensor if isinstance(hbm, HbmWindow) else hbm
        host = hbm.host if isinstance(hbm, HbmWindow) else None
        stored = self.stored_windows.get(tensor.node)
        if stored is None:
            if not tensor.argument or tensor.node in self.whole_copies:
                return hbm
            if not store:
                loads = self.early_loads.setdefault(tensor.node, [])
                loads.append((host, tuple(self.open_loops)))
                return hbm
            if host is None:
                return hbm
            stored = self._stored_window(tensor, host)
            for early, loops in self.early_loads.get(tensor.node, ()):
                if set(loops) & set(stored.loops) and not _apart(early, host):
                    raise SharedWindow(tensor.node)
        in_loop = set(self.open_loops) & set(stored.loops)
        if not store and in_loop and not _apart(host, stored.host):
            raise SharedWindow(tensor.node)
        if host is not None and _within(host, stored.host):
            inner = [
                _binary(i, "+", start - outer)
                for i, start, outer in zip(hbm.inner, host[0], stored.host[0])
            ]
            return HbmWindow(stored.result, inner, hbm.dims)
        if host is not None and not store and _apart(host, stored.host):
            return hbm
        raise SharedWindow(tensor.node)

    def _stored_window(self, tensor, host):
        """Make host window ``host`` of argument ``tensor`` a result the
        kernel allocates and returns, which the program copies into the
        tensor's window (``windows``)."""
        name = f"out{len(self.writes)}"
        self.writes.append(tensor.node)
        self.results.append(name)
        self.written_arguments.add(tensor.node)
        self.windows[tensor.node] = host
        sizes = host[1]
        self._prepend(
            [
                f"    {name} = nl.ndarray({tuple(sizes)}, dtype="
                f"{nl_dtype(tensor.node)}, buffer=nl.shared_hbm)"
            ]
        )
        stored = StoredWindow(
            host, Hbm(name, sizes, False), tuple(self.open_loops)
        )
        self.stored_windows[tensor.node] = stored
        return stored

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
        self._prepend(
            [
                f"    {name} = nl.ndarray({hbm.shape}, dtype={dtype}, "
                "buffer=nl.shared_hbm)",
                f"    nisa.dma_copy(dst={name}.ap(pattern={pattern}, "
                f"offset=0), src={hbm.var}.ap(pattern={pattern}, offset=0))",
            ]
        )
        hbm.var, hbm.argument = name, False

    def _prepend(self, lines):
        """Put ``lines`` at the kernel's start."""
        self.lines[0:0] = lines
        # The top-level node being written starts as many lines later.
        self.top_start += len(lines)

    def _stored(self, hbm):
        """Note a store into ``hbm`` (an ``Hbm`` or ``HbmWindow``): a
        column loaded of it before (``_scalar_column``) is stale.

        Raises:
            NotImplementedError: A loop stores into a one-element operand
                whose column it reads.
        """
        tensor = hbm.tensor if isinstance(hbm, HbmWindow) else hbm
        if id(tensor) in self.top_columns and self.depth > 1:
            # A later step of the loop would read the column, not the store.
            raise NotImplementedError(
                f"{tensor.var}: a one-element operand stored in a loop "
                "reading it"
            )
        self.top_stored.add(id(tensor))
        self.scalar_columns.pop(id(tensor), None)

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

    def ap(
        self, view, parts=None, first=0, columns=None, widen=None, walk=None
    ):
        """The access pattern of on-chip ``view``: ``[[free, rows], [1,
        cols]]`` within one run of 128 rows, ``[[free, 128], [cols, runs],
        [1, cols]]`` over several; a replicated tile read on ``parts``
        partitions from ``first`` on, partition ``p`` holding its row ``p %
        rows`` (its own rows' partitions by default); a tile cut across the
        partitions all of it.  Given ``columns``, a window within one run
        walks its columns as rows of that many (an operand walked so, a
        conv's output rows).  A view of one column read ``widen`` columns
        wide steps 0 along them.  Given ``walk``, ``[step, count]`` pairs in
        elements of the tile's free axis, a window within one run walks
        them in place of its columns (an operand read broadcast along a
        dim, ``_broadcast_free``).  A view whose columns are no one run
        (``walks_columns``: a stepped one, or a window of a column dim
        beside another) walks its column dims, in a tile in rows only.

        Raises:
            NotImplementedError: Such a view of a tile cut across the
                partitions or replicated, or read widened, walked or as
                rows of ``columns``.
        """
        tile = view.tile
        if view.walks_columns() and (
            tile.spread
            or tile.layout == REPLICATED
            or widen is not None
            or walk is not None
            or columns is not None
        ):
            raise NotImplementedError(
                f"{tile.var}: a window {view.sizes} of {tile.shape} whose "
                "columns are walked, read widened, walked by its reader, as "
                "rows, replicated or cut across the partitions"
            )
        if tile.spread:
            if widen is not None:
                raise NotImplementedError(
                    f"{tile.var}: a column of a tile cut across the "
                    "partitions read widened"
                )
            return self.spread_ap(view, 0, tile.free)
        row, rows, col, cols = view.span(stepped=True)
        inner = [1, cols] if widen is None else [0, widen]
        if tile.layout == REPLICATED:
            array = tile.array(view.slot)
            if parts is None:
                parts, first = rows, row
            else:
                if tile.rows > 1:
                    self._assert(
                        _same(_binary(first, "%", tile.rows), row),
                        f"{tile.var}: rows read on partitions holding others",
                    )
                self._assert(
                    (
                        _binary(first, "+", parts) <= tile.filled
                        if isinstance(first, int)
                        else f"{first} + {parts} <= {tile.filled}"
                    ),
                    f"{tile.var}: rows read past the partitions holding them",
                )
            pattern = [[tile.free, parts], inner]
            offset = _sum([_binary(first, "*", tile.free), col])
            return f"{array}.ap(pattern={pattern}, offset={offset})"
        run = _binary(row, "//", PARTITIONS)
        base = _binary(_binary(run, "*", tile.cols), "+", col)
        first = _binary(row, "%", PARTITIONS)
        # The free elements the columns read span (``column_walk``).
        walks = view.walks_columns()
        walked = view.column_walk() if walks else [[1, cols]]
        extent = sum((n - 1) * a for a, n in walked) + 1
        if rows <= PARTITIONS:
            last = _binary(_binary(row, "+", rows - 1), "//", PARTITIONS)
            self._assert(
                _same(run, last),
                f"rows {rows} of {tile.var} cross a run of 128",
            )
            width = extent
        else:
            if rows % PARTITIONS:
                raise NotImplementedError(f"{rows} rows: not whole runs")
            self._assert(
                _same(first, 0), f"rows of {tile.var} not from a run's start"
            )
            width = (rows // PARTITIONS - 1) * tile.cols + extent
        bank, base = self._bank(tile, base, width)
        # Elements ``spacing`` apart (an 8-bit float in PSUM).
        step = tile.spacing
        free = tile.bank_free(bank) * step
        base = _binary(base, "*", step)
        array = tile.array(view.slot, bank)
        inner = [step, cols] if widen is None else [0, widen]
        if walks:
            # The view walks its column dims (``column_walk``).
            walk = walked
        if rows <= PARTITIONS:
            offset = _sum([_binary(first, "*", free), base])
            pattern = [[free, rows], inner]
            if walk is not None:
                pattern[1:] = [[step * a, n] for a, n in walk]
                return f"{array}.ap(pattern={pattern}, offset={offset})"
            if columns is not None and widen is None and cols > columns:
                if cols % columns:
                    raise NotImplementedError(
                        f"{tile.var}: {cols} columns as rows of {columns}"
                    )
                pattern[1:] = [
                    [step * columns, cols // columns],
                    [step, columns],
                ]
            return f"{array}.ap(pattern={pattern}, offset={offset})"
        pattern = [
            [free, PARTITIONS],
            [tile.cols * step, rows // PARTITIONS],
            *([[step * a, n] for a, n in walked] if walks else [inner]),
        ]
        return f"{array}.ap(pattern={pattern}, offset={base})"

    def spread_ap(self, view, lo, cols):
        """Each partition's elements ``lo .. lo + cols`` of ``view``, all of
        a tile cut across the partitions or a window of its rows' columns
        (``_spread_window``), counted in the window's elements.

        Raises:
            NotImplementedError: ``view`` is another part of its slot, or
                ``lo`` and ``cols`` cut a row of the window.
        """
        tile = view.tile
        window = _spread_window(view)
        array = tile.array(view.slot)
        if window is None:
            pattern = [[tile.free, tile.parts], [1, cols]]
            return f"{array}.ap(pattern={pattern}, offset={lo})"
        start, width, row, _ = window
        if lo % width or cols % width:
            raise NotImplementedError(
                f"{tile.var}: elements {lo}+{cols} of a window {width} wide"
            )
        pattern = [[tile.free, tile.parts], [row, cols // width], [1, width]]
        offset = lo // width * row + start
        return f"{array}.ap(pattern={pattern}, offset={offset})"

    @staticmethod
    def first_partition(view):
        """The partition ``view``'s first row lies on: an int or an
        expression; ``None`` for a replicated tile, on every one."""
        if view.tile.layout == REPLICATED:
            return None
        if view.tile.spread:
            return 0
        row, _, _, _ = view.span(stepped=True)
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
        strides, offset = _hbm_strides(shape, offsets)
        lead = [d for d in range(len(shape) - 1) if sizes[d] > 1]
        row_dims = hbm_rows(shape, sizes)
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
        return f"{hbm.var}.ap(pattern={pattern}, offset={offset}{hbm.indirect})"

    def _split_partial_run(self, hbm, view, offsets, load):
        """Move a window of a tile in rows that crosses a run of 128 rows
        without being whole runs as one ``_move`` per run it touches the
        rows of: the rows up to the next run's first, its whole runs, and
        the rows after them; returns whether it did.  The cuts are on the
        window's outermost row dim, whose inner rows divide 128 and the
        window's offset in its first run; or, for rows one HBM stride apart
        from the slot's first row, anywhere (``_rows_in_two``).  A first
        row known only as the kernel runs is taken as a run's first.

        Raises:
            NotImplementedError: The cuts fall inside that dim's rows,
                which are not one HBM stride apart from the slot's first.
        """
        tile = view.tile
        if tile.spread or tile.layout == REPLICATED:
            return False
        row, rows, _, _ = view.span()
        lead = row % PARTITIONS if isinstance(row, int) else 0
        if lead + rows <= PARTITIONS or (lead == 0 and rows % PARTITIONS == 0):
            return False
        position = next(
            i
            for i, d in enumerate(view.dims)
            if d is not None and d < tile.lead and view.sizes[d] > 1
        )
        dim = view.dims[position]
        inner = rows // view.sizes[dim]
        if PARTITIONS % inner or lead % inner:
            if lead:
                raise NotImplementedError(
                    f"{tile.var}: rows {row}+{rows} cut inside blocks of "
                    f"{inner} rows"
                )
            self._rows_in_two(hbm, view, offsets, load)
            return True
        first = (PARTITIONS - lead) % PARTITIONS
        runs_end = first + (rows - first) // PARTITIONS * PARTITIONS
        cuts = sorted({0, min(first, rows), runs_end, rows})
        hbm_dim = position + len(hbm.shape) - len(view.shape)
        for low, high in zip(cuts, cuts[1:]):
            start, count = low // inner, (high - low) // inner
            moved = list(offsets)
            moved[hbm_dim] = _binary(offsets[hbm_dim], "+", start)
            self._move(hbm, view.moved(dim, start, count), moved, load)
        return True

    def _rows_in_two(self, hbm, view, offsets, load):
        """Move ``view``, more than 128 rows of a tile in rows from the slot's
        first row, its rows one HBM stride apart, in two ``dma_copy``: its
        whole runs of 128 rows, then the rows after them.

        Raises:
            NotImplementedError: The rows are not one HBM stride apart, or
                the window starts past the slot's first row.
        """
        tile = view.tile
        row, rows, col, cols = view.span()
        sizes = self._window(hbm, view)
        runs = hbm_rows(hbm.shape, sizes)
        if row != 0 or len(runs) != 1:
            raise NotImplementedError(
                f"{tile.var}: {rows} rows cut into whole runs mid-row"
            )
        ((_, stride),) = runs
        shape = hbm.shape
        strides, base = _hbm_strides(shape, offsets)
        whole = rows // PARTITIONS * PARTITIONS
        parts = (
            (
                [[tile.free, PARTITIONS], [tile.cols, whole // PARTITIONS]],
                [
                    [stride, PARTITIONS],
                    [stride * PARTITIONS, whole // PARTITIONS],
                ],
                col,
                base,
            ),
            (
                [[tile.free, rows - whole]],
                [[stride, rows - whole]],
                _sum([whole // PARTITIONS * tile.cols, col]),
                _sum([base, whole * stride]),
            ),
        )
        array = tile.array(view.slot)
        for chip, far, chip_offset, far_offset in parts:
            chip, far = chip + [[1, cols]], far + [[1, cols]]
            on_chip = f"{array}.ap(pattern={chip}, offset={chip_offset})"
            in_hbm = f"{hbm.var}.ap(pattern={far}, offset={far_offset})"
            pair = (on_chip, in_hbm) if load else (in_hbm, on_chip)
            self._emit(f"nisa.dma_copy(dst={pair[0]}, src={pair[1]})")

    def _padded_load(self, hbm, view, offsets, pad, value, order=None):
        """A padded ``async_load`` into whole slot ``view``: the slot set to
        ``value``, then the part of the block -- ``pad`` elements before
        ``offsets`` on, per dim of ``hbm``, as long as the slot -- that lies
        inside ``hbm`` copied to where it lands in the slot, taken only when
        that part is not empty.  Given ``order``, a load's permutation, view
        dim ``i`` holds ``hbm`` dim ``order[i]``.  The rows are one run, one
        ``dma_copy`` of its whole runs of 128 rows and one of the rows after
        them: of several row dims one HBM stride apart, none cut by the
        block's edge, or of one row dim cut from its first row on (a pad
        after the end) or, on 128 rows or fewer, anywhere.  Its extents are
        worked out at run time.

        Raises:
            NotImplementedError: ``view`` is part of its slot, cut across
                the partitions or replicated, or its rows are not such a
                run.
        """
        tile = view.tile
        rank = len(hbm.shape)
        order = list(order or range(rank))
        lead = tile.lead
        # A replicated tile of one row: the row loaded onto every partition.
        replicated = (
            tile.layout == REPLICATED and math.prod(tile.shape[:lead]) == 1
        )
        if (
            not view.whole()
            or tile.spread
            or (tile.layout == REPLICATED and not replicated)
            or len(view.dims) != rank
        ):
            raise NotImplementedError(
                f"{tile.var}: a padded load of {view.shape} from "
                f"{hbm.shape} into a {tile.layout} tile {tile.shape}"
            )
        shape = hbm.shape
        strides = [math.prod(shape[d + 1 :]) for d in range(rank)]
        held = {t: order[i] for i, t in enumerate(view.dims) if t is not None}
        if replicated:
            self._emit(
                f"nisa.memset(dst={self.ap(view, PARTITIONS)}, "
                f"value={float(value)!r}, engine=nisa.vector_engine)"
            )
            tile.narrow = False
        else:
            self.memset(view, value=float(value), engine="vector_engine")
        far_offset, conditions = 0, []
        for d in set(range(rank)) - set(held.values()):
            # An HBM dim of one element the tile does not hold.
            first = _binary(offsets[d], "-", pad[d])
            if not isinstance(first, int):
                first = self._bind(first)
                conditions.append(f"0 <= {first} < {shape[d]}")
            elif not 0 <= first < shape[d]:
                return
            far_offset = _sum([far_offset, _binary(first, "*", strides[d])])
        # Per tile dim: the HBM dim it holds, where its moved part starts in
        # HBM and in the slot, and how many elements it moves.
        low, moved, landed = {}, {}, {}
        for t, size in enumerate(tile.shape):
            d = held.get(t)
            if d is None:
                low[t], moved[t], landed[t] = 0, size, 0
                continue
            first = self._bind(_binary(offsets[d], "-", pad[d]))
            low[t] = self._bind(_clamped(first, 0, shape[d]))
            high = _clamped(_binary(first, "+", size), 0, shape[d])
            moved[t] = self._bind(_binary(high, "-", low[t]))
            landed[t] = _binary(low[t], "-", first)
            far_offset = _sum([far_offset, _binary(low[t], "*", strides[d])])
        row_dims = [t for t in range(lead) if tile.shape[t] > 1]
        cols, chip_offset = [], 0
        for t in range(lead, len(tile.shape)):
            col_stride = math.prod(tile.shape[t + 1 :])
            far_stride = strides[held[t]] if t in held else 0
            cols.append(([col_stride, moved[t]], [far_stride, moved[t]]))
            chip_offset = _sum(
                [chip_offset, _binary(landed[t], "*", col_stride)]
            )
        if len(row_dims) <= 1:
            # One row dim: its moved rows, from where they land.
            t = row_dims[0] if row_dims else None
            rows = 1 if t is None else moved[t]
            first_row = 0 if t is None else landed[t]
            row_stride = strides[held[t]] if t in held else 0
            if t in held and tile.shape[t] > PARTITIONS and pad[held[t]]:
                raise NotImplementedError(
                    f"{tile.var}: a pad before the rows of a tile of more "
                    "than 128 rows"
                )
        else:
            # Rows of several dims, one HBM stride apart, none cut.
            if any(pad[held[t]] for t in row_dims if t in held):
                raise NotImplementedError(f"{tile.var}: padding on a row dim")
            rows = math.prod(tile.shape[:lead])
            first_row = 0
            if any(
                strides[held[a]] != strides[held[b]] * tile.shape[b]
                for a, b in zip(row_dims, row_dims[1:])
            ):
                raise NotImplementedError(
                    f"{tile.var}: rows not one HBM stride"
                )
            row_stride = strides[held[row_dims[-1]]]
        conditions += [
            f"{m} > 0"
            for m in [rows, *(c[0][1] for c in cols)]
            if not isinstance(m, int)
        ]
        if any(
            isinstance(m, int) and m <= 0
            for m in [rows, *(c[0][1] for c in cols)]
        ):
            return
        if conditions:
            self._emit(f"if {' and '.join(conditions)}:")
            self.depth += 1
        chip_cols = [c for c, _ in cols]
        far_cols = [f for _, f in cols]
        array = tile.array(view.slot)

        def copy(chip, far, chip_at, far_at):
            chip = "[" + ", ".join(f"[{a}, {b}]" for a, b in chip) + "]"
            far = "[" + ", ".join(f"[{a}, {b}]" for a, b in far) + "]"
            self._emit(
                f"nisa.dma_copy(dst={array}.ap(pattern={chip}, offset="
                f"{chip_at}), src={hbm.var}.ap(pattern={far}, offset="
                f"{far_at}))"
            )

        if replicated:
            copy(
                [[tile.free, PARTITIONS]] + chip_cols,
                [[0, PARTITIONS]] + far_cols,
                chip_offset,
                far_offset,
            )
        elif math.prod(tile.shape[:lead]) <= PARTITIONS:
            at = _sum([_binary(first_row, "*", tile.free), chip_offset])
            copy(
                [[tile.free, rows]] + chip_cols,
                [[row_stride, rows]] + far_cols,
                at,
                far_offset,
            )
        else:
            # The whole runs of 128 rows in one copy, the rows after them
            # in another.
            runs = self._bind(_binary(rows, "//", PARTITIONS))
            rest = self._bind(_binary(rows, "%", PARTITIONS))
            for count, chip, far, chip_at, far_at in (
                (
                    runs,
                    [[tile.free, PARTITIONS], [tile.cols, runs]],
                    [[row_stride, PARTITIONS], [row_stride * PARTITIONS, runs]],
                    chip_offset,
                    far_offset,
                ),
                (
                    rest,
                    [[tile.free, rest]],
                    [[row_stride, rest]],
                    _sum([_binary(runs, "*", tile.cols), chip_offset]),
                    _sum(
                        [
                            _binary(
                                _binary(runs, "*", PARTITIONS),
                                "*",
                                row_stride,
                            ),
                            far_offset,
                        ]
                    ),
                ),
            ):
                if isinstance(count, int):
                    if count:
                        copy(chip + chip_cols, far + far_cols, chip_at, far_at)
                    continue
                self._emit(f"if {count} > 0:")
                self.depth += 1
                copy(chip + chip_cols, far + far_cols, chip_at, far_at)
                self.depth -= 1
        if conditions:
            self.depth -= 1

    def _split_dmas(self, hbm, offsets, sizes, view, order=None):
        """``(on-chip, HBM)`` access patterns of the DMAs moving whole slot
        ``view`` of a ``Split`` tile -- its first ``lead`` dims the rows,
        the others the columns -- and the ``sizes`` window of ``hbm`` at
        ``offsets``: the rows one HBM stride apart, their whole runs of 128
        in one DMA and the rows after them in another, the columns each HBM
        dim of them (contiguous ones merged), walked alike on both sides.
        Given ``order``, a load's permutation, tile dim ``d`` holds HBM dim
        ``order[d]``: ``sizes`` are the tile's, ``offsets`` the HBM's.

        Raises:
            NotImplementedError: ``view`` is part of its slot, or its rows
                are not one HBM stride apart.
        """
        tile = view.tile
        shape, lead = hbm.shape, tile.lead
        strides, offset = _hbm_strides(shape, offsets)
        if order is not None:
            sizes, strides = _tile_order(view, order, strides)
        if not view.whole() or len(sizes) != len(tile.shape):
            raise NotImplementedError(
                f"{tile.var}: a window {view.shape} of a split tile moved"
            )
        *outer, (rows, row_stride) = moved_row_runs(
            sizes[:lead], strides[:lead]
        )
        col_dims = []
        for d in range(lead, len(sizes)):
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
        whole = rows // PARTITIONS * PARTITIONS if rows > PARTITIONS else 0
        array = tile.array(view.slot)
        dmas = []
        # Rows of several runs one stride apart (a permute keeping the last
        # dim): one DMA per run, each its rows' partitions.
        for index in range(math.prod(count for count, _ in outer)):
            first, far_first, rest = 0, 0, index
            for count, stride in reversed(outer):
                digit = rest % count
                rest //= count
                far_first += digit * stride
            first = index * rows
            pieces = ((0, whole), (whole, rows - whole))
            if first % PARTITIONS:
                # A run starting inside a block of 128 rows: cut where each
                # block ends.
                pieces = []
                for start in range(0, rows):
                    if start == 0 or (first + start) % PARTITIONS == 0:
                        pieces.append([start, 0])
                    pieces[-1][1] += 1
            for start, count in pieces:
                if not count:
                    continue
                if count <= PARTITIONS:
                    chip = [[tile.free, count]] + chip_cols
                    far = [[row_stride, count]] + hbm_cols
                else:
                    runs = count // PARTITIONS
                    chip = [[tile.free, PARTITIONS], [tile.cols, runs]]
                    chip += chip_cols
                    far = [
                        [row_stride, PARTITIONS],
                        [row_stride * PARTITIONS, runs],
                    ] + hbm_cols
                row = first + start
                on_chip = (
                    row // PARTITIONS * tile.cols
                    + (row % PARTITIONS) * tile.free
                )
                in_hbm = _sum([offset, far_first + start * row_stride])
                dmas.append(
                    (
                        f"{array}.ap(pattern={chip}, offset={on_chip})",
                        f"{hbm.var}.ap(pattern={far}, offset={in_hbm}"
                        f"{hbm.indirect})",
                    )
                )
        if hbm.indirect and len(dmas) > 1:
            raise NotImplementedError(
                f"{tile.var}: an indirect DMA of {rows} rows, not whole runs "
                "of 128"
            )
        return dmas

    def _spread_dmas(self, hbm, offsets, sizes, view):
        """``(on-chip, HBM)`` access patterns of the DMAs moving whole slot
        ``view`` of a tile cut across the partitions and the ``sizes``
        window of ``hbm`` at ``offsets``.  The window is a run of
        contiguous blocks in HBM -- its trailing dims from its first cut
        one -- and each partition's run is part of a block or whole blocks
        along the window's other dims (``_spread_blocks``): one DMA per
        element of the window's other dims, on the partitions it holds.

        Raises:
            NotImplementedError: ``view`` is part of its slot, or a
                partition's run is not part of one block nor whole blocks
                of the other dims.
        """
        tile = view.tile
        window = _spread_window(view)
        shape = hbm.shape
        strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
        if window is not None:
            return [self._spread_window_dma(hbm, offsets, sizes, view, window)]
        cut = max(
            (d for d in range(len(shape)) if sizes[d] != shape[d]), default=0
        )
        block = math.prod(sizes[cut:])
        outer = [d for d in range(cut) if sizes[d] > 1]
        if block % tile.free == 0:
            parts = block // tile.free
            chip = [[tile.free, parts], [1, tile.free]]
            far = chip
        elif tile.free % block == 0:
            parts, chip, far = self._spread_blocks(
                tile, sizes, strides, outer, block
            )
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

    def _spread_window_dma(self, hbm, offsets, sizes, view, window):
        """``(on-chip, HBM)`` access patterns of the one DMA moving
        ``view``, a window of the rows' columns of a tile cut across the
        partitions (``_spread_window``), and the ``sizes`` window of
        ``hbm`` at ``offsets``: each partition's rows, each a run of the
        window's columns, from rows one HBM stride apart.

        Raises:
            NotImplementedError: The HBM window's rows are not one stride
                apart, or are not the tile's rows.
        """
        tile = view.tile
        start, width, row, rows = window
        row_dims = hbm_rows(hbm.shape, sizes)
        total = math.prod(sizes[:-1])
        if (
            len(row_dims) > 1
            or sizes[-1] != width
            or total != rows * tile.parts
        ):
            raise NotImplementedError(
                f"{tile.var}: a window {sizes} of {hbm.shape} into the "
                "columns of a tile cut across the partitions"
            )
        stride = row_dims[0][1] if row_dims else hbm.shape[-1]
        strides, offset = _hbm_strides(hbm.shape, offsets)
        chip = [[tile.free, tile.parts], [row, rows], [1, width]]
        far = [[stride * rows, tile.parts], [stride, rows], [1, width]]
        return (
            f"{tile.array(view.slot)}.ap(pattern={chip}, offset={start})",
            f"{hbm.var}.ap(pattern={far}, offset={offset})",
        )

    @staticmethod
    def _spread_blocks(tile, sizes, strides, outer, block):
        """``(parts, on-chip pattern, HBM pattern)`` of one DMA of a tile
        cut across the partitions whose partitions each hold ``per`` whole
        blocks of ``block`` contiguous elements: the blocks walk the
        window's innermost other dims (``outer``, whose elements the DMA
        holds are popped from it), whole dims then part of the next, and
        the partitions step along that dim, or along the dim before when
        the blocks take whole dims.

        Raises:
            NotImplementedError: A partition's blocks end inside a dim
                they do not divide.
        """
        per = tile.free // block
        walked = []
        while per > 1:
            if not outer:
                raise NotImplementedError(
                    f"{sizes}: runs of {tile.free} past the window"
                )
            d = outer.pop()
            if per % sizes[d] == 0:
                walked.insert(0, (d, sizes[d]))
                per //= sizes[d]
                continue
            if sizes[d] % per:
                raise NotImplementedError(
                    f"{sizes}: runs of {tile.free} across {sizes[d]} "
                    f"blocks of {block * math.prod(n for _, n in walked)}"
                )
            walked.insert(0, (d, per))
            outer.append(d)
            break
        if outer and (not walked or walked[0][0] != outer[-1]):
            d = outer.pop()
            parts, step = sizes[d], strides[d]
        elif outer:
            d = outer.pop()
            parts, step = sizes[d] // walked[0][1], strides[d] * walked[0][1]
        else:
            parts, step = 1, 0
        chip, far, inner = [], [], block
        for d, count in reversed(walked):
            chip.insert(0, [inner, count])
            far.insert(0, [strides[d], count])
            inner *= count
        chip = [[tile.free, parts], *chip, [1, block]]
        far = [[step, parts], *far, [1, block]]
        return parts, chip, far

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
            return _literal(value)
        return self._read_ap(value, dst)

    def _read_ap(self, view, dst):
        """The access pattern of on-chip ``view`` read by an instruction
        writing ``dst``: a replicated tile's row on ``dst``'s partitions."""
        if view.tile.layout != REPLICATED:
            return self.ap(view)
        _, rows, _, _ = dst.span()
        first = self.first_partition(dst) or 0
        if view.tile.narrow:
            self._narrow_read(view, rows, first)
        return self.ap(view, rows, first)

    def _narrow_read(self, view, parts, first):
        """Check that an instruction reads ``view`` of a ``narrow``
        replicated tile, which holds row ``r`` on partition ``r`` alone,
        on ``parts`` partitions from ``first`` on that hold its rows.

        Raises:
            NotImplementedError: They are other partitions.
        """
        row, rows, _, _ = view.span()
        if parts != rows:
            raise NotImplementedError(
                f"{view.tile.var}: {rows} rows their own partitions hold, "
                f"read on {parts}"
            )
        self._assert(
            _same(first, row),
            f"{view.tile.var}: rows their own partitions hold, read on others",
        )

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
            offsets = [self._arg(o, env) for o in offsets]
            source = env[src]
            if isinstance(source, View):
                env[node] = subview(source, offsets, sizes, list(squeeze or ()))
            elif squeeze:
                raise NotImplementedError(
                    f"{node.name}: a window of HBM dropping dims {squeeze}"
                )
            elif isinstance(source, HbmWindow) and source.dims is not None:
                # A window of the value: its start moves the tensor's dims
                # the value's are.
                starts = list(source.starts)
                for value_dim, root in enumerate(source.dims):
                    if root is not None:
                        starts[root] = _binary(
                            starts[root], "+", offsets[value_dim]
                        )
                dims = [
                    root
                    for value_dim, root in enumerate(source.dims)
                    if value_dim not in (squeeze or ())
                ]
                inner = None
                if source.host is not None:
                    inner = list(source.inner)
                    for value_dim, root in enumerate(source.dims):
                        if root is not None:
                            inner[root] = _binary(
                                inner[root], "+", offsets[value_dim]
                            )
                env[node] = HbmWindow(
                    source.tensor, starts, dims, source.host, inner
                )
            elif isinstance(source, HbmWindow):
                starts = [
                    _binary(a, "+", b) for a, b in zip(source.starts, offsets)
                ]
                inner = None
                if source.host is not None:
                    inner = [
                        _binary(a, "+", b)
                        for a, b in zip(source.inner, offsets)
                    ]
                env[node] = HbmWindow(
                    source.tensor, starts, None, source.host, inner
                )
            else:
                # A window of an HBM tensor the kernel allocates: DMAs
                # through it move that tensor's elements there.
                env[node] = HbmWindow(source, offsets)
        elif target in VIEWS and isinstance(env.get(node.args[0]), View):
            env[node] = reshape(env[node.args[0]], node.args[1])
        elif target in (
            voyager.async_load.default,
            voyager.async_store.default,
        ):
            self._dma(node, env)
        elif target is voyager.insert.default:
            self._write_insert(gm, node, env)
        elif target in (GATHER_LOAD, SCATTER_STORE, OFFSET_LOAD):
            self._row_dma(node, env)
        elif target is voyager.delinearize_index.default:
            env[node] = self._delinearize(self._arg(node.args[0], env), node)
        elif target is operator.getitem:
            parent = env[node.args[0]]
            # A result of an op written where its stores take it.
            env[node] = node if parent is node.args[0] else parent[node.args[1]]
        elif target in SCALAR_OPS:
            a, b = (self._arg(x, env) for x in node.args)
            if isinstance(a, Register) or isinstance(b, Register):
                # A device loop's next step: the loop counts it itself.
                env[node] = None
            elif isinstance(a, int) and isinstance(b, int):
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
            # A kernel returns no 0-d tensor: a scalar as one element, as
            # it takes one (``runtime/check.as_kernel_argument``).
            self._emit(
                f"{name} = nl.ndarray({tuple(shape) or (1,)}, dtype="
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
        if bank_cols is not None:
            self.psum.add(tile.var)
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
        order = get_arg_value(node, 4 if load else 5, "permutation", None)
        src, dst, offsets = node.args[:3]
        offsets = [self._arg(o, env) for o in offsets]
        hbm, view = (env[src], env[dst]) if load else (env[dst], env[src])
        hbm = self._retarget(hbm, not load)
        if not load:
            self._stored(hbm)
        padding = get_arg_value(node, 5, "padding", None) if load else None
        if isinstance(hbm, HbmWindow) and hbm.dims is not None:
            view, offsets, order, padding = self._rooted(
                hbm, view, offsets, order, padding
            )
            hbm = hbm.tensor
        elif isinstance(hbm, HbmWindow):
            offsets = [_binary(a, "+", b) for a, b in zip(hbm.starts, offsets)]
            hbm = hbm.tensor
        hbm, offsets = self._register_offset(hbm, offsets, node)
        if padding:
            value = get_arg_value(node, 6, "value", None)
            self._padded_load(hbm, view, offsets, padding, value or 0.0, order)
            return
        count = None if load else get_arg_value(node, 4, "count", None)
        if count is not None:
            if order:
                raise NotImplementedError(
                    f"{node.name}: a permuted store cut at its end"
                )
            self._cut_store(node, hbm, view, offsets, count, env)
            return
        if order:
            if not load and hbm.argument:
                self._write_into_argument(hbm)
            sizes = self._window(hbm, view)
            for on_chip, far in self._split_dmas(
                hbm, offsets, sizes, view, order
            ):
                pair = (on_chip, far) if load else (far, on_chip)
                self._emit(f"nisa.dma_copy(dst={pair[0]}, src={pair[1]})")
            return
        if not load and hbm.argument:
            # A kernel returns only what it allocates.
            self._write_into_argument(hbm)
        self._move(hbm, view, offsets, load)

    def _cut_store(self, node, hbm, view, offsets, count, env):
        """A store of on-chip ``view`` to ``hbm`` at ``offsets`` that moves
        its leading ``count`` elements per dim (``bufferize.gemm.
        cropped_stores``): the whole tile, or the tail of a dim cut at its
        end, whichever the ``sym_ite`` choosing that dim's count picks.

        Raises:
            NotImplementedError: More than one dim's count is chosen as the
                kernel runs, or a device loop's step chooses it.
        """
        if hbm.argument:
            self._write_into_argument(hbm)
        lead = len(offsets) - len(view.shape)
        sizes = [
            self._arg(c, env) if not isinstance(c, Node) else c for c in count
        ]
        chosen = [d for d, c in enumerate(sizes) if isinstance(c, Node)]
        if not chosen:
            self._move(hbm, self._leading(view, sizes, lead), offsets, False)
            return
        if len(chosen) > 1 or sizes[chosen[0]].target is not torch.sym_ite:
            raise NotImplementedError(
                f"{node.name}: a store cut along {len(chosen)} dims"
            )
        d = chosen[0]
        inside, whole, tail = sizes[d].args
        inside = self._arg(inside, env)
        if inside is None or isinstance(inside, Register):
            raise NotImplementedError(
                f"{node.name}: a store cut at its end in a device loop"
            )
        self._emit(f"if {inside}:")
        for size, keyword in ((whole, None), (tail, "else:")):
            if keyword:
                self._emit(keyword)
            self.depth += 1
            sizes[d] = size
            self._move(hbm, self._leading(view, sizes, lead), offsets, False)
            self.depth -= 1

    @staticmethod
    def _leading(view, sizes, lead):
        """The leading ``sizes`` elements of on-chip ``view`` per dim of
        the HBM tensor it is stored to, whose first ``lead`` dims it
        lacks."""
        sizes = list(sizes[lead:])
        if sizes == list(view.shape):
            return view
        return subview(view, [0] * len(sizes), sizes)

    @staticmethod
    def _rooted(window, view, offsets, order, padding):
        """A DMA of on-chip ``view`` at ``offsets`` (through permutation
        ``order``, padded by ``padding``, per dim of the kernel's value)
        restated on the tensor ``window`` (an ``HbmWindow`` regrouped by
        unit dims, ``dims``) is a window of: ``(view, offsets, order,
        padding)`` in the tensor's dims, the view's unit dims the tensor
        lacks dropped and those it has added ahead."""
        dims = window.dims
        rank = len(dims)
        view = reshape(view, (1,) * (rank - len(view.shape)) + view.shape)
        order = list(order or range(rank))
        mapped = {d for d in dims if d is not None}
        missing = [d for d in range(len(window.starts)) if d not in mapped]
        kept = [t for t in range(rank) if dims[order[t]] is not None]
        sizes = [1] * len(missing) + [view.shape[t] for t in kept]
        rooted = missing + [dims[order[t]] for t in kept]
        starts = list(window.starts)
        for value_dim, root in enumerate(dims):
            if root is not None:
                starts[root] = _binary(starts[root], "+", offsets[value_dim])
        if padding:
            pad = [0] * len(starts)
            for value_dim, root in enumerate(dims):
                if root is not None:
                    pad[root] = padding[value_dim]
            padding = pad
        long = [d for d, n in zip(rooted, sizes) if n != 1]
        if long == sorted(long):
            # Only dims of one element move: the view in the tensor's order.
            in_order = [1] * len(starts)
            for d, n in zip(rooted, sizes):
                in_order[d] = n
            return reshape(view, in_order), starts, None, padding
        return reshape(view, sizes), starts, rooted, padding

    def _register_offset(self, hbm, offsets, node):
        """``(hbm, offsets)`` of a DMA, an offset held in a register (a
        device loop's step, ``Register``) taken as the ``scalar_offset`` of
        ``hbm`` seen as rows of its first dim.

        Raises:
            NotImplementedError: A register offsets another dim than the
                first.
        """
        held = [d for d, o in enumerate(offsets) if isinstance(o, Register)]
        if not held:
            return hbm, offsets
        if held != [0] or hbm.indirect:
            raise NotImplementedError(
                f"{node.name}: a DMA moved by a register along dim {held}"
            )
        seen = Hbm(hbm.var, hbm.shape, hbm.argument, hbm.node)
        seen.indirect = f", scalar_offset={offsets[0].var}, indirect_dim=0"
        return seen, [0, *offsets[1:]]

    def _row_dma(self, node, env):
        """A DMA of rows by positions an on-chip tile holds
        (``ops.GATHER_LOAD``, ``SCATTER_STORE``, ``OFFSET_LOAD``): the HBM
        tensor seen as rows of its first dim, each access pattern moved by
        the positions -- one per partition of the tile (``vector_offset``),
        or the one element of a one-element tile (``scalar_offset``); a
        position outside the rows moves nothing.

        Raises:
            NotImplementedError: The positions tile is not one position to
                a partition, or holds more than 128.
        """
        src, dst, offsets, positions = node.args[:4]
        offsets = [self._arg(o, env) for o in offsets]
        load = node.target is not SCATTER_STORE
        hbm, view = (env[src], env[dst]) if load else (env[dst], env[src])
        hbm = self._retarget(hbm, not load)
        if not load:
            self._stored(hbm)
        if isinstance(hbm, HbmWindow):
            if hbm.dims is not None:
                raise NotImplementedError(
                    f"{node.name}: rows of a regrouped HBM window moved"
                )
            # A window from the tensor's first row: its start moves the
            # columns of each row the positions name.
            first, *starts = hbm.starts
            if first != 0:
                raise NotImplementedError(
                    f"{node.name}: rows of a window from row {first} moved"
                )
            offsets = [_binary(a, "+", b) for a, b in zip(starts, offsets)]
            hbm = hbm.tensor
        if not load and hbm.argument:
            self._write_into_argument(hbm)
        where = env[positions]
        tile = where.tile
        count = math.prod(where.shape)
        if tile.cols != 1 or count > PARTITIONS:
            raise NotImplementedError(
                f"{node.name}: {count} positions not one to a partition"
            )
        row, _, _, _ = where.span()
        first = _binary(row, "%", PARTITIONS)
        if not isinstance(first, int):
            raise NotImplementedError(f"{node.name}: positions at run time")
        positions_ap = f"{tile.array(where.slot)}[{first}:{first + count}, 0:1]"
        rows, *row_shape = hbm.shape
        if node.target is OFFSET_LOAD:
            seen = indirect(hbm, rows, f"scalar_offset={positions_ap}")
            seen.shape = tuple(row_shape)
            self._move(seen, view, offsets, True)
            return
        seen = indirect(hbm, rows, f"vector_offset={positions_ap}", skip=True)
        block = list(view.shape[len(view.shape) - len(row_shape) :])
        width = math.prod(row_shape)
        if math.prod(view.shape) != count * math.prod(block):
            raise NotImplementedError(
                f"{node.name}: a tile {view.shape} of {count} rows"
            )
        # Each partition's row of the tile is its position's window of a
        # row: the HBM tensor's rows, the window's columns.
        strides = [math.prod(row_shape[d + 1 :]) for d in range(len(block))]
        start = _sum([_binary(o, "*", s) for o, s in zip(offsets, strides)])
        cols = math.prod(block)
        if cols != width and len(block) > 1 and block[1:] != row_shape[1:]:
            raise NotImplementedError(
                f"{node.name}: a window {block} of rows {row_shape}"
            )
        seen.shape = (rows, width)
        rows_view = reshape(view, [count, cols])
        self._move(seen, rows_view, [0, start], load)

    def _move(self, hbm, view, offsets, load):
        """One ``dma_copy`` between on-chip ``view`` and its window of
        ``hbm`` at ``offsets``; a window whose rows are not one HBM stride
        apart, one per element of its outermost row dim (``hbm_rows``)."""
        sizes = self._window(hbm, view)
        tile = view.tile
        if tile.lead != len(tile.shape) - 1:
            skip = ", oob_mode=nisa.oob_mode.skip" if hbm.skip else ""
            for on_chip, hbm_ap in self._split_dmas(hbm, offsets, sizes, view):
                pair = (on_chip, hbm_ap) if load else (hbm_ap, on_chip)
                self._emit(f"nisa.dma_copy(dst={pair[0]}, src={pair[1]}{skip})")
            return
        if self._split_partial_run(hbm, view, offsets, load):
            return
        if not tile.spread and len(hbm_rows(hbm.shape, sizes)) > 1:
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
        if view.tile.spread:
            for on_chip, hbm_ap in self._spread_dmas(hbm, offsets, sizes, view):
                pair = (on_chip, hbm_ap) if load else (hbm_ap, on_chip)
                self._emit(f"nisa.dma_copy(dst={pair[0]}, src={pair[1]})")
            return
        if load and view.tile.layout == REPLICATED and view.tile.rows > 1:
            self._load_copies(hbm, view, offsets, sizes)
            return
        on_chip = self.ap(view)
        if load and view.tile.layout == REPLICATED:
            hbm_ap = self.hbm_ap(hbm, offsets, sizes, view.tile.filled)
            on_chip = self.ap(view, view.tile.filled)
            # The row is on every partition once all of it is loaded.
            view.tile.narrow = view.tile.narrow and not view.whole()
        else:
            hbm_ap = self.hbm_ap(hbm, offsets, sizes)
        skip = ", oob_mode=nisa.oob_mode.skip" if hbm.skip else ""
        if load:
            self._emit(f"nisa.dma_copy(dst={on_chip}, src={hbm_ap}{skip})")
        else:
            self._emit(f"nisa.dma_copy(dst={hbm_ap}, src={on_chip}{skip})")

    def _load_copies(self, hbm, view, offsets, sizes):
        """Load ``view``, the whole of a replicated tile of several rows,
        from its ``sizes`` window of ``hbm`` at ``offsets`` onto the
        partitions its copies fill, its row ``p % rows`` onto partition
        ``p``: one ``dma_copy`` per copy (neuronx-cc aligns a DMA's
        partitions with one HBM dim, so no step-0 dim repeats the rows).

        Raises:
            NotImplementedError: ``view`` is part of its tile, or its rows
                are not one HBM stride apart.
        """
        tile = view.tile
        row_dims = hbm_rows(hbm.shape, sizes)
        if not view.whole() or len(row_dims) != 1:
            raise NotImplementedError(
                f"{tile.var}: a load of part of a replicated tile, or of rows "
                "not one HBM stride apart"
            )
        ((rows, stride),) = row_dims
        shape = hbm.shape
        strides, offset = _hbm_strides(shape, offsets)
        cols, free = sizes[-1], tile.free
        array = tile.array(view.slot)
        for start in range(0, tile.filled, rows):
            count = min(rows, tile.filled - start)
            on_chip = [[free, count], [1, cols]]
            far = [[stride, count], [1, cols]]
            self._emit(
                f"nisa.dma_copy(dst={array}.ap(pattern={on_chip}, "
                f"offset={start * free}), src={hbm.var}.ap(pattern={far}, "
                f"offset={offset}))"
            )
        tile.narrow = False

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

    def _device_loop(self, gm, node, env):
        """A ``while_loop`` to a count read at run time (its extent's end
        ``None``, ``bufferize.index.build_block_gemm``): the count, the one
        element of the
        on-chip tile its condition reads, loaded into a register, then a
        device loop to it whose step is its one carried value, held in a
        register (``Register``).

        Raises:
            NotImplementedError: The loop carries other values, or its
                condition reads no one-element tile.
        """
        cond, body, carried, extra = node.args
        if len(carried) != 1:
            raise NotImplementedError(f"{node.name}: a device loop's state")
        condition = getattr(gm, cond.target)
        placeholders = [
            n for n in condition.graph.nodes if n.op == "placeholder"
        ]
        counts = [
            env[a]
            for p, a in zip(placeholders[1:], extra)
            if p.users and isinstance(env.get(a), View)
        ]
        if len(counts) != 1 or math.prod(counts[0].shape) != 1:
            raise NotImplementedError(
                f"{node.name}: a device loop whose count is no one tile"
            )
        (count,) = counts
        trips, step = self._name("trips"), self._name("block")
        self._emit(f"{trips} = nisa.register_alloc()")
        array = count.tile.array(count.slot)
        self._emit(f"nisa.register_load({trips}, {array}[0:1, 0:1])")
        self._emit(f"for {step} in nl.dynamic_range({trips}):")
        self.depth += 1
        self.open_loops.append(self._name("loop"))
        values = [Register(step)] + [env[a] for a in extra]
        self._body(gm, getattr(gm, body.target), values)
        self.open_loops.pop()
        self.depth -= 1
        env[node] = [None]

    def _loop(self, gm, node, env):
        """A ``while_loop``: its carried values, then a loop over its
        extent running the body, its results the next carried values; one
        to a count read at run time a device loop (``_device_loop``)."""
        if node.meta["loop_extents"][0][1] is None:
            self._device_loop(gm, node, env)
            return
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
        self.open_loops.append(self._name("loop"))
        values = state + [env[a] for a in extra]
        results = self._body(gm, getattr(gm, body.target), values)
        # Through temporaries: a result may be another carried value.
        temporaries = [self._bind(r) for r in results[: len(state)]]
        for var, value in zip(state, temporaries):
            self._emit(f"{var} = {value}")
        self.open_loops.pop()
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
        if src.target is aten.alias.default:
            # A builder's record of a result's op (``bufferize.gemm.
            # FormPass``): the result itself.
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
        elif src.target is MAX_POOL2D:
            self.max_pool(dst, src, env[src.args[0]])
        elif _reduces_last_dim(src) and isinstance(env.get(src.args[0]), View):
            self.row_reduce(dst, src, env[src.args[0]])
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
            u for u in op.users if u.target is operator.getitem and _stored(u)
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
        if len(ops) == 1 and ops[0][0].target in SELECTS:
            ((node, args),) = ops
            dsts = [stored.get(i) for i in range(2)]
            self.top_k(node, dsts, args, regions)
            return
        outputs, copies = {}, []
        for index, view in stored.items():
            result = results[index]
            if isinstance(result, View):
                # A tile the chain passes on as it is (a cast of an input
                # that keeps its values): copied into its store.
                copies.append((result, view))
                continue
            if not isinstance(result, OpRef):
                raise NotImplementedError(f"{op.name}: a result no op makes")
            outputs[result.node] = view
        for source, view in copies:
            self._chain([], source, view, regions)
        if not outputs:
            return
        chains = [ops]
        if len({view.shape for view in outputs.values()}) > 1:
            # Results of other shapes (the parts of a stacked linear an
            # eviction slice holds) are written chain by chain, each over
            # its own result.
            chains = _independent_chains(ops)
        for chain in chains:
            last = chain[-1][0]
            if last not in outputs:
                raise NotImplementedError(f"{op.name}: its last op not stored")
            own = {node: outputs[node] for node, _ in chain if node in outputs}
            self._chain(chain, OpRef(last), outputs[last], regions, outputs=own)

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
        """A chain with a ``constant_pad_nd``: ``dst`` set to the fill, the
        ops before the pad written into the window of ``dst`` past the
        padding before each dim, then the ops after it over the whole of
        ``dst``, in place, reading the padded value there (``_chain``).

        Raises:
            NotImplementedError: A negative pad (a crop), a second pad, or
                an op after the pad reading a value made before it.
        """
        at = [i for i, (node, _) in enumerate(ops) if node.target is PAD]
        if len(at) > 1:
            raise NotImplementedError(
                f"{ops[at[1]][0].name}: a second pad in one chain"
            )
        (position,) = at
        node, args = ops[position]
        window = self._pad_window(node, dst)
        before, after = ops[:position], ops[position + 1 :]
        self._chain(before, args[0], window, regions, engine, given, outputs)
        if not after:
            return
        made_after = {op for op, _ in after}
        rest = []
        for op, op_args in after:
            read = []
            for arg in op_args:
                if isinstance(arg, OpRef) and arg.node is node:
                    arg = dst
                elif isinstance(arg, OpRef) and arg.node not in made_after:
                    raise NotImplementedError(
                        f"{op.name}: reads {arg.node.name}, made before the "
                        f"pad {node.name}"
                    )
                read.append(arg)
            rest.append((op, read))
        self._chain(rest, OpRef(after[-1][0]), dst, regions, engine, given)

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
        totals = [
            node
            for node, _ in ops
            if sums_rows(node, tuple(node.args[0].value.shape))
        ]
        if (
            len(ops) == 1
            and _reduces_last_dim(ops[0][0])
            and isinstance(ops[0][1][0], View)
        ):
            self.row_reduce(dst, ops[0][0], ops[0][1][0])
            return
        if totals:
            if len(ops) != 1:
                raise NotImplementedError(
                    f"{op.name}: {totals[0].name} with ops fused around it"
                )
            ((node, args),) = ops
            self.row_sum(node, dst, args[0], regions)
            return
        if len(ops) == 1 and isinstance(ops[0][1][0], View):
            ((node, (x, *_)),) = ops
            group = row_groups(node, x.shape)
            if group is not None:
                self.group_reduce(node, dst, x, group, regions)
                return
        if any(is_group_norm(node) for node, _ in ops):
            if len(ops) != 1:
                raise NotImplementedError(
                    f"{op.name}: a group norm with ops fused around it"
                )
            ((node, args),) = ops
            self.group_norm(node, dst, args, regions)
            return
        windowed = [
            node
            for node, _ in ops
            if is_depthwise(node) or node.target in ADAPTIVE_AVG_POOLS
        ]
        if windowed:
            if len(ops) != 1:
                raise NotImplementedError(
                    f"{op.name}: {windowed[0].name} with ops fused around it"
                )
            ((node, args),) = ops
            if is_depthwise(node):
                self.depthwise(node, dst, args, regions)
            else:
                self.mean_pool(dst, node, args[0], regions)
            return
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
        if len(ops) == 1 and ops[0][0].target in SELECTS:
            # One result of the select stored: its values or positions.
            ((node, args),) = ops
            if not isinstance(result, OpRef) or result.node is not node:
                raise NotImplementedError(f"{op.name}: a select's {result}")
            dsts = [None, None]
            dsts[result.index or 0] = dst
            self.top_k(node, dsts, args, regions)
            return
        at = [
            i
            for i, (node, _) in enumerate(ops)
            if node.target in WRITTEN_ROW_OPS
        ]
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

    @staticmethod
    def _one_tensor_scalar(ops):
        """Whether chain ``ops`` is the planner's ``TENSOR_SCALAR_FORM``,
        one instruction: an ALU op of a tile by a column, then one of its
        value by a constant (``KernelPlan.forms``)."""
        if len(ops) != 2:
            return False
        (first, _), (second, args) = ops
        matchers = TENSOR_SCALAR_FORM.matchers
        return (
            matchers[0].matches(first)
            and matchers[1].matches(second)
            and isinstance(args[0], OpRef)
            and args[0].node is first
        )

    def _tensor_scalar_chain(self, ops, dst, regions):
        """Chain ``ops`` (``_one_tensor_scalar``) into ``dst`` as one VectorE
        ``tensor_scalar`` a chunk: ``(tile op0 column) op1 constant``."""
        (first, first_args), (second, second_args) = [
            (node, self._operands(node, args)) for node, args in ops
        ]
        leaves = [a for a in first_args if isinstance(a, (View, Hbm))]
        for chunk in self._chunks(dst, leaves):
            out = self._result_ap(chunk, dst)
            data_arg, column_arg = first_args
            kind, data, held = self._piece(chunk, data_arg, regions, {})
            column_kind, operand0, taken = self._piece(
                chunk, column_arg, regions, {}, per_row=True
            )
            if kind != "tile":
                raise NotImplementedError(f"{first.name}: of a {kind}")
            if column_kind not in ("column", "scalar"):
                # VectorE reads a per-row operand as a float32 column.
                raise NotImplementedError(
                    f"{first.name}: a column with no float32 column planned"
                )
            _, operand1, _ = self._piece(chunk, second_args[1], regions, {})
            self._emit(
                f"nisa.tensor_scalar(dst={out}, data={data}, "
                f"op0=nl.{ALU_OPS[first.target._opname]}, "
                f"operand0={operand0}, "
                f"op1=nl.{ALU_OPS[second.target._opname]}, "
                f"operand1={operand1})"
            )
            self._release(regions, held + taken)

    @builds(REDUCTION, *REDUCTIONS)
    def _row_reduction(self, node, args, dst):
        """A reduction (``REDUCTIONS``) of a tile into ``dst``: over its
        second-last dim a ``block_sum``, over its last dim a ``row_reduce``.

        Raises:
            NotImplementedError: It reduces other dims or reads no tile.
        """
        x = args[0]
        if not isinstance(x, View) or x.tile.spread:
            raise NotImplementedError(f"{node.name}: a reduction of a {x}")
        if sums_blocks(node, len(x.shape)):
            self.block_sum(node, x, dst)
            return
        if not _reduces_last_dim(node):
            raise NotImplementedError(
                f"{node.name}: a reduction of {x.shape} other than over its "
                "last dim"
            )
        self.row_reduce(dst, node, x)

    def block_sum(self, node, x, dst):
        """A sum, mean, max or min of tile ``x`` over its second-last dim
        (``hardware.sums_blocks``) into ``dst``: ``x`` laid out with that
        dim and the last on the free axis (``Split``, the fit's), its blocks
        of columns combined on VectorE by the reduction's operator
        (``REDUCTIONS``) into ``dst``, a run of 128 rows at a time, each
        partial result rounded as ``dst`` holds it; a mean's scaled on the
        way out.

        Raises:
            NotImplementedError: ``x`` is not laid out so.
        """
        tile = x.tile
        rank = len(x.shape)
        if not isinstance(tile.layout, Split) or tile.lead != rank - 2:
            raise NotImplementedError(
                f"{node.name}: a sum over dim {rank - 2} of a tile in rows"
            )
        *lead, blocks, cols = x.shape
        out = reshape(dst, (*lead, 1, cols))
        mean = node.target is aten.mean.dim
        operator_name = REDUCTIONS[op_name(node)]
        for box in row_runs((*lead, cols)):
            starts = [start for start, _ in box[:-1]]
            sizes = [size for _, size in box[:-1]]

            def block(view, j):
                return self.ap(
                    subview(view, [*starts, j, 0], [*sizes, 1, cols])
                )

            total = block(out, 0)
            first, *rest = (block(x, j) for j in range(blocks))
            if not rest:
                self._emit(f"nisa.tensor_copy(dst={total}, src={first})")
            for n, other in enumerate(rest):
                self._emit(
                    f"nisa.tensor_tensor(dst={total}, data1="
                    f"{first if n == 0 else total}, data2={other}, "
                    f"op=nl.{operator_name})"
                )
            if mean:
                self._emit(
                    f"nisa.tensor_scalar(dst={total}, data={total}, "
                    f"op0=nl.multiply, operand0={1 / blocks!r})"
                )

    @builds(
        SELECT,
        "topk",
        "max",
        accepts=_selects_largest,
        row_limit=SELECT_ROW_MAX,
    )
    def top_k(self, node, dsts, args, regions):
        """A select (``topk``, or ``max`` over a dim keeping it) of each
        row's ``k`` largest along the last dim into ``dsts`` -- its values
        and their positions, each ``None`` when not stored.  Per run of 128
        rows, in rounds: ``max8`` takes the row's eight
        largest into the ``v8`` region and ``nc_match_replace8`` writes the
        position of each into ``i8``, lowest first among ties, and the row
        with them replaced into a slot of ``w``, which the next round reads.
        One round reads the row as it is, padded with ``-inf`` to
        ``SELECT_WIDTH`` when narrower, and replaces with ``TOP_K_FILL``;
        several read it clamped to ``TOP_K_FLOOR`` and replace with
        ``-inf``, a value found at the floor written ``-inf``.

        Raises:
            NotImplementedError: It selects along another dim than the
                last, the smallest, or from rows of more than
                ``SELECT_ROW_MAX``.
        """
        x = args[0]
        rank = len(x.shape)
        dim = get_arg_value(
            node, 2 if node.target is aten.topk.default else 1, "dim", -1
        )
        largest = get_arg_value(node, 3, "largest", True)
        if node.target is not aten.topk.default:
            largest = True
        cols = x.shape[-1]
        if dim % rank != rank - 1 or not largest:
            raise NotImplementedError(
                f"{node.name}: a select of the smallest or not along the "
                "last dim"
            )
        if cols > SELECT_ROW_MAX:
            raise NotImplementedError(f"{node.name}: rows of {cols}")
        k = node.args[1] if node.target is aten.topk.default else 1
        rounds = math.ceil(k / SELECT_WIDTH)
        selected = SELECT_WIDTH * rounds
        width = max(cols, SELECT_WIDTH)
        clamped = rounds > 1
        fill = "-float('inf')" if clamped else repr(TOP_K_FILL)
        values, positions = dsts
        for box, first in self._row_runs(x):
            rows = math.prod(size for _, size in box[:-1])
            chunk = Chunk(x.shape, box, 0, cols, rows, first or 0)
            data = self.ap(self._box(x, x.shape, box))
            found = regions.take("i8", selected)
            top = regions.take("v8", selected)
            held = [found, top]
            if clamped or cols < width:
                row = regions.take("w", width)
                held.append(row)
                if clamped:
                    self._emit(
                        f"nisa.tensor_scalar(dst="
                        f"{self._region_ap(row, chunk)}, data={data}, "
                        f"op0=nl.maximum, operand0={TOP_K_FLOOR!r})"
                    )
                else:
                    self._emit(
                        f"nisa.memset(dst={self._region_ap(row, chunk, width)}"
                        ", value=-float('inf'), engine=nisa.vector_engine)"
                    )
                    self._emit(
                        f"nisa.tensor_copy(dst={self._region_ap(row, chunk)}, "
                        f"src={data})"
                    )
                data = self._region_ap(row, chunk, width)
            for turn in range(rounds):
                lo = turn * SELECT_WIDTH
                replaced = regions.take("w", width)
                vals = self._region_ap(top, chunk, SELECT_WIDTH, lo)
                self._emit(f"nisa.max8(dst={vals}, src={data})")
                self._emit(
                    f"nisa.nc_match_replace8(dst="
                    f"{self._region_ap(replaced, chunk, width)}, data={data}, "
                    f"vals={vals}, imm={fill}, dst_idx="
                    f"{self._region_ap(found, chunk, SELECT_WIDTH, lo)})"
                )
                if len(held) > 2:
                    regions.release(held.pop())
                held.append(replaced)
                data = self._region_ap(replaced, chunk, width)
            out_chunk = Chunk(
                (*x.shape[:-1], k),
                tuple(box[:-1]) + ((0, k),),
                0,
                k,
                rows,
                first or 0,
            )
            if positions is not None:
                at = self._result_ap(out_chunk, positions)
                self._emit(
                    f"nisa.tensor_copy(dst={at}, "
                    f"src={self._region_ap(found, chunk, k)})"
                )
            if values is not None:
                out = self._result_ap(out_chunk, values)
                self._emit(
                    f"nisa.tensor_copy(dst={out}, "
                    f"src={self._region_ap(top, chunk, k)})"
                )
                if clamped:
                    # A value at the floor is -inf: its own value plus its
                    # flag times the floor, which overflows.
                    self._emit(
                        f"nisa.tensor_scalar(dst={out}, data={out}, "
                        f"op0=nl.equal, operand0={TOP_K_FLOOR!r})"
                    )
                    self._emit(
                        f"nisa.scalar_tensor_tensor(dst={out}, data={out}, "
                        f"op0=nl.multiply, operand0={TOP_K_FLOOR!r}, "
                        f"op1=nl.add, operand1="
                        f"{self._region_ap(top, chunk, k)})"
                    )
            self._release(regions, held)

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
        """Row op ``node`` of ``args`` into ``dst``: a softmax, a
        log-softmax, a layer norm or an RMS norm (in rows, cut across the
        partitions or K-major).  An
        input of several leading dims and its result are seen as their rows
        and columns (``_flat``) when both can be, so the op runs on runs of
        128 rows from a run's first partition; ``dst`` may hold the same
        rows in other leading dims (a GEMM's input tile the op writes)."""
        x = args[0]
        if (
            node.target is not RMS_NORM_KMAJOR
            and isinstance(x, View)
            and len(x.shape) > 2
            and x.shape[-1] == dst.shape[-1]
            and math.prod(x.shape) == math.prod(dst.shape)
            and _normalizes_last_dim(node, args)
        ):
            flat_x, flat_dst = self._flat(x), self._flat(dst)
            if flat_x is not None and flat_dst is not None:
                args = [flat_x, *args[1:]]
                if node.target in SOFTMAX_OPS:
                    args[1] = -1
                dst = flat_dst
        if node.target in SOFTMAXES:
            self.softmax(node, dst, args, regions)
        elif node.target is aten._log_softmax.default:
            self.log_softmax(node, dst, args, regions)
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
        tensor, a constant (an ``Hbm`` constant known as the kernel is
        written, ``IMMEDIATE``, taken as its value) or the ``OpRef`` of an
        earlier op; ``result`` what the graph returns, a view or a cast of
        either folded into it (``_fold``), or given ``many`` the list of
        what it returns.

        Raises:
            NotImplementedError: A graph of several results, unless
                ``many``.
        """
        local = {}
        placeholders = [
            n for n in graph_module.graph.nodes if n.op == "placeholder"
        ]
        for placeholder, value in zip(placeholders, inputs):
            if (
                isinstance(value, Hbm)
                and value.node is not None
                and IMMEDIATE in value.node.meta
            ):
                value = value.node.meta[IMMEDIATE]
            local[placeholder] = value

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
        on-chip tile reshaped, a copy or cast its source, a 0-d constant
        its number -- or ``None`` for an op that computes.

        Raises:
            NotImplementedError: A relayout (but a permute undone by the
                next, ``_permuted``), a cast of a float to an integer type,
                or a view of a computed value that moves its elements.
        """
        if node.target is aten.scalar_tensor.default:
            # A 0-d constant: the number every instruction takes as is.
            return node.args[0]
        if computes(node) and node.target not in CHAIN_COPIES:
            return None
        if node.target is PAD:
            # Its chain's last op, written as a fill and a window
            # (``_chain``).
            return None
        source = args[0]
        if node.target in CHAIN_COPIES:
            before, after = node.args[0].value.dtype, node.value.dtype
            if before.is_floating_point and not after.is_floating_point:
                # An instruction's write truncates a float to an integer,
                # as the cast does (``_apply``).
                return None
            if not _keeps_value(before, after):
                # The next instruction reads the source as it is.
                raise NotImplementedError(
                    f"{node.name}: a cast from {before} to {after} in a chain"
                )
            return source
        if node.target is aten.permute.default:
            return _permuted(node, source)
        if node.target is aten.slice.Tensor:
            if node.value.shape == node.args[0].value.shape:
                # A window holding its whole source: a crop's on an
                # eviction slice inside it (``bufferize.gemm._sliced``).
                return source
            if isinstance(source, View):
                # A window of an on-chip tile: one part of a stacked
                # linear's result as its eviction reads it, or the columns
                # a crop keeps.
                return _windowed(node, source)
        if node.target not in CHAIN_VIEWS:
            raise NotImplementedError(f"{node.name}: {node.target} in a chain")
        if node.target is aten.expand.default:
            # The instruction reading it broadcasts its dims of 1 (``_box``).
            return source
        shape = tuple(node.value.shape)
        if (
            isinstance(source, View)
            and source.shape
            and shape
            and math.prod(source.shape[:-1]) == 1
            and source.shape[-1] == shape[-1]
            and math.prod(shape) != math.prod(source.shape)
        ):
            # One row broadcast along new rows (an expand, and the views
            # after it): it stays one row, which the instruction reading it
            # broadcasts along its chunk's rows (``_box``).
            return reshape(source, (1,) * (len(shape) - 1) + (shape[-1],))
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
        if any(node.target is PAD for node, _ in ops):
            self._padded_chain(ops, dst, regions, engine, given, outputs)
            return
        if ops and not (
            isinstance(result, OpRef) and result.node is ops[-1][0]
        ):
            raise NotImplementedError(
                f"{ops[-1][0].name}: a chain returning another op's value"
            )
        if (
            len(ops) > 1
            and ops[-1][0].target in CHAIN_COPIES
            and isinstance(ops[-1][1][0], OpRef)
            and ops[-1][1][0].node is ops[-2][0]
        ):
            # A cast to an integer behind the chain's last op: that op's
            # write into ``dst`` truncates as the cast does.
            ops = ops[:-1]
            result = OpRef(ops[-1][0])
        if self._one_tensor_scalar(ops):
            self._tensor_scalar_chain(ops, dst, regions)
            return
        for node, _ in ops[:-1]:
            if node.target is QUANTIZE:
                raise NotImplementedError(
                    f"{node.name}: a quantized value its chain reads on"
                )
            if node.target in CHAIN_COPIES:
                # Its truncation would be lost in a float32 region.
                raise NotImplementedError(
                    f"{node.name}: a cast to an integer its chain reads on"
                )
        if len(ops) == 1 and ops[0][0].target._opname in REDUCTIONS:
            self._row_reduction(*ops[0], dst)
            return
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
        dst, outputs = self._flattened(dst, leaves, outputs)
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
                        self._retarget(arg, False)
                        columns[id(arg)] = self._scalar_column(arg, regions)
                for arg in args:
                    if isinstance(arg, OpRef) and arg.node in (given or {}):
                        live[arg.node] = WholeRows(given[arg.node])
                pieces, held = [], []
                for position, arg in enumerate(args):
                    if isinstance(arg, Hbm):
                        pieces.append(self._column(columns[id(arg)], chunk))
                        continue
                    # A select's predicate keeps its integer type.
                    predicate = position == 0 and op_name(node) == "where"
                    kind, access, taken = self._piece(
                        chunk, arg, regions, live, predicate
                    )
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

    def _flattened(self, dst, leaves, outputs):
        """``(dst, outputs)`` seen as their rows and columns (``_flat``) when
        one of them has several leading dims, they all hold ``dst``'s rows
        and columns, and every tile the chain reads holds them too or is
        one row broadcast: its chunks are then runs of 128 of the flattened
        rows, from a run's first partition.  As given otherwise."""
        outputs = outputs or {}

        def rows_cols(view):
            return math.prod(view.shape[:-1]), view.shape[-1]

        views = [dst, *outputs.values()]
        if all(len(view.shape) <= 2 for view in views) or any(
            rows_cols(view) != rows_cols(dst) for view in views
        ):
            return dst, outputs
        for leaf in leaves:
            if (
                isinstance(leaf, View)
                and rows_cols(leaf) != rows_cols(dst)
                and math.prod(leaf.shape[:-1]) != 1
            ):
                return dst, outputs
        flat = self._flat(dst)
        flat_outputs = {
            node: self._flat(view) for node, view in outputs.items()
        }
        if flat is None or None in flat_outputs.values():
            return dst, outputs
        return flat, flat_outputs

    @staticmethod
    def _flat(view):
        """``view`` seen as ``[rows, cols]``, its leading dims flattened,
        when its rows are one run of its tile in rows; else ``None``."""
        tile = view.tile
        if (
            tile.spread
            or tile.layout == REPLICATED
            or isinstance(tile.layout, Split)
        ):
            # Its rows are its leading dims only (``Split``).
            return None
        rows = math.prod(view.shape[:-1])
        try:
            return reshape(view, (rows, view.shape[-1]))
        except NotImplementedError:
            return None

    def _chunks(self, dst, leaves):
        """The chunks of ``dst`` (``Chunk``) one instruction each computes:
        a tile cut across the partitions ``CHUNK_FREE`` of each
        partition's elements at a time, any other's runs of at most 128
        rows (``row_runs``) ``CHUNK_FREE`` columns at a time -- of the rows
        flattened, when the leading dims would cut a run where no engine may
        start and no operand broadcasts along them.  A replicated
        ``dst`` is computed on every partition when every tile ``leaves``
        holds is a replicated one every partition holds, of one row or of
        ``dst``'s rows, on the partitions ``dst``'s copies fill, else on its
        own rows' partitions (and marked ``narrow``)."""
        tile = dst.tile
        if tile.spread:
            window = _spread_window(dst)
            if window is None:
                return [
                    Chunk(dst.shape, None, lo, w, tile.parts, 0)
                    for lo, w in _pieces(tile.free, CHUNK_FREE)
                ]
            # A window of the rows' columns, whole rows of it a chunk.
            _, width, _, rows = window
            step = max(width, CHUNK_FREE // width * width)
            return [
                Chunk(dst.shape, None, lo, w, tile.parts, 0)
                for lo, w in _pieces(rows * width, step)
            ]
        if isinstance(tile.layout, Split) and len(dst.shape) > tile.lead:
            return self._position_chunks(dst)
        parts = None
        if tile.layout == REPLICATED:
            full = all(
                leaf.tile.layout == REPLICATED
                and not leaf.tile.narrow
                and leaf.tile.rows in (1, tile.rows)
                and leaf.tile.filled >= tile.filled
                for leaf in leaves
                if isinstance(leaf, View)
            )
            parts = tile.filled if full else tile.rows
            tile.narrow = not full
        shape = dst.shape or (1,)
        try:
            boxes = row_runs(shape)
        except NotImplementedError:
            if parts is not None or not all(
                isinstance(leaf, View)
                and (
                    _squeezed(leaf.shape[:-1]) == _squeezed(dst.shape[:-1])
                    or math.prod(leaf.shape[:-1]) == 1
                )
                for leaf in leaves
            ):
                raise
            # No operand broadcasts along the leading dims but one row
            # (read on every partition): the chunks are runs of the rows
            # they flatten into, each from a run's first partition, however
            # the leading dims cut them.
            shape = (math.prod(shape[:-1]), shape[-1])
            boxes = row_runs(shape)
        chunks = []
        for box in boxes:
            (start, size), rows = box[-1], math.prod(s for _, s in box[:-1])
            for lo, w in _pieces(size, CHUNK_FREE):
                cut = box[:-1] + ((start + lo, w),)
                view = self._box(dst, shape, cut)
                first = self.first_partition(view)
                chunks.append(
                    Chunk(shape, cut, 0, w, parts or rows, first or 0)
                )
        return chunks

    def _position_chunks(self, dst):
        """The chunks of ``dst``, a tile laid ``Split`` -- its first dims
        the rows, its positions flattened beside them -- one instruction
        each computes: runs of at most 128 rows, by whole runs of its
        positions' trailing dims (``position_pieces``)."""
        shape = dst.shape
        lead = dst.tile.lead
        positions = shape[lead:]
        inner = math.prod(positions[1:])
        rest = tuple((0, n) for n in positions[1:])
        chunks = []
        for box in row_runs(shape[:lead] + (1,)):
            rows = math.prod(size for _, size in box[:-1])
            for lo, count in position_pieces(positions):
                cut = box[:-1] + ((lo, count),) + rest
                first = self.first_partition(self._box(dst, shape, cut))
                chunks.append(
                    Chunk(shape, cut, 0, count * inner, rows, first or 0)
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
        if len(own) > len(shape) and all(n == 1 for n in own[: -len(shape)]):
            # Leading dims of one a smaller result lacks.
            view = reshape(view, own[len(own) - len(shape) :])
            own = view.shape
        if (
            own != tuple(shape)
            and math.prod(own) == math.prod(shape)
            and own[-1] == shape[-1]
        ):
            # A tile whose leading dims the chain regroups (a view of a
            # computed value, ``_fold``) is read as the result's shape.
            view = reshape(view, shape)
            own = view.shape
        elif (
            own != tuple(shape)
            and own[-1] == 1
            and math.prod(own[:-1]) == math.prod(shape[:-1])
        ):
            # A column of the result's rows, their leading dims regrouped
            # (a chain chunked over its rows flattened, ``_chunks``).
            view = reshape(view, tuple(shape[:-1]) + (1,))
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

    def _scalar_column(self, hbm, regions):
        """``(tile, slot)``, a column holding the one element of ``hbm`` on
        every partition: a column of its own, loaded once where the
        top-level node being written starts and read by every chain after
        it until a store into ``hbm``; for an ``hbm`` that node stores into,
        the next ``sc`` column of ``regions``, loaded here (``Regions.take``).

        Raises:
            NotImplementedError: ``hbm`` holds more than one element.
        """
        if math.prod(hbm.shape) != 1:
            raise NotImplementedError(f"{hbm.var}: an elementwise HBM operand")
        if id(hbm) in self.top_stored:
            taken = regions.take(COLUMNS, 1)
            self._emit(self._scalar_load(hbm, taken))
            return taken
        self.top_columns.add(id(hbm))
        if id(hbm) in self.scalar_columns:
            return self.scalar_columns[id(hbm)]
        tile = Tile(self._name("s"), (PARTITIONS, 1), 1, ROWS, torch.float32)
        taken = (tile, 0)
        self.lines[self.top_start : self.top_start] = [
            f"    {tile.var} = nl.ndarray(({PARTITIONS}, 1), "
            "dtype=nl.float32, buffer=nl.sbuf)",
            f"    {self._scalar_load(hbm, taken)}",
        ]
        self.scalar_columns[id(hbm)] = taken
        return taken

    def _scalar_load(self, hbm, taken):
        """The ``dma_copy`` of the one element of ``hbm`` onto every
        partition of column slot ``taken``."""
        tile, slot = taken
        dst = (
            f"{tile.array(slot)}.ap(pattern=[[{tile.free}, {PARTITIONS}], "
            "[1, 1]], offset=0)"
        )
        src = self.hbm_ap(hbm, [0] * len(hbm.shape), hbm.shape, PARTITIONS)
        return f"nisa.dma_copy(dst={dst}, src={src})"

    def _column(self, taken, chunk):
        """``("column", access)`` of ``chunk``'s rows of column slot
        ``taken``."""
        return "column", self._region_ap(taken, chunk, 1)

    def _in_psum(self, access):
        """Whether access pattern ``access`` reads a PSUM tile."""
        return access.split(".")[0].split("[")[0] in self.psum

    def _piece(
        self, chunk, value, regions, live, predicate=False, per_row=False
    ):
        """``(kind, access, taken)`` of what ``chunk`` reads of ``value``: a
        ``"tile"`` as wide as the chunk, a ``"column"`` of one float32
        value per row or a ``"scalar"`` constant, and the region slots
        taken to read it, released once the instruction is written.  A
        column of another type is copied into an ``sc`` column first: a
        per-row scalar operand is float32 to the engines; a ``predicate``
        column (a select's) keeps its type.  A ``per_row`` operand of one
        column (a ``tensor_scalar``'s) is read as a column beside a chunk
        of one column too.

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
        if value is None:
            # An absent bound (a clamp's).
            return "none", None, []
        if isinstance(value, bool):
            return "scalar", _literal(float(value)), []
        if isinstance(value, (int, float)):
            return "scalar", _literal(value), []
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
            one_per_row = chunk.cols > 1 or per_row
            kind = "column" if cols == 1 and one_per_row else "tile"
        if tile.layout == REPLICATED:
            if tile.narrow:
                self._narrow_read(view, chunk.parts, chunk.first)
            access = self.ap(view, chunk.parts, chunk.first)
        else:
            _, rows, _, _ = view.span(stepped=True)
            if rows != chunk.parts:
                raise NotImplementedError(
                    f"{tile.var}: {rows} rows read beside {chunk.parts}"
                )
            self._assert(
                _same(self.first_partition(view), chunk.first),
                f"{tile.var}: an operand on other partitions",
            )
            walk = self._broadcast_free(view, chunk)
            if walk is not None:
                return "tile", self.ap(view, walk=walk), []
            access = self.ap(view)
        if kind != "column" or tile.dtype == F32 or predicate:
            return kind, access, []
        if (COLUMNS, 1) not in regions.tiles:
            # No float32 column planned: the column read as a tile of the
            # chunk's width, stepping 0 along its columns.
            if tile.layout == REPLICATED:
                access = self.ap(
                    view, chunk.parts, chunk.first, widen=chunk.cols
                )
            else:
                access = self.ap(view, widen=chunk.cols)
            return "tile", access, []
        taken = regions.take(COLUMNS, 1)
        column = self._region_ap(taken, chunk, 1)
        self._emit(f"nisa.tensor_copy(dst={column}, src={access})")
        return "column", column, [taken]

    @staticmethod
    def _broadcast_free(view, chunk):
        """``[step, count]`` per free dim of ``chunk`` that ``view``, an
        operand window of the chunk's rows, is read along when it holds
        more than one element per row but fewer than the chunk (a dim of
        one read broadcast, step 0), else ``None``.  The chunk's free dims
        are those after its rows' (``chunk.parts``); a step is the view's
        dim's stride on its tile's free axis.

        Raises:
            NotImplementedError: The view holds a row dim the chunk walks
                on its free axis.
        """
        box = chunk.box
        lead, rows = 0, 1
        while lead < len(box) and rows < chunk.parts:
            rows *= box[lead][1]
            lead += 1
        sizes = [size for _, size in box[lead:]]
        # The view's dims right-aligned on the chunk's, a missing one of 1.
        pad = len(box) - len(view.shape)
        if pad < 0:
            return None
        own = (1,) * pad + tuple(view.shape)
        dims = (None,) * pad + tuple(view.dims)
        held = math.prod(own[lead:])
        if held in (1, math.prod(sizes)):
            # A column (one value per row) is read as one; a view of the
            # chunk's own shape as it is.
            return None
        tile = view.tile
        walk = []
        for d, size in zip(range(lead, len(box)), sizes):
            if size == 1:
                continue
            if own[d] == 1:
                walk.append([0, size])
                continue
            dim = dims[d]
            if dim is None or dim < tile.lead:
                raise NotImplementedError(
                    f"{tile.var}: a row dim read along a chunk's columns"
                )
            walk.append([math.prod(tile.shape[dim + 1 :]), size])
        return walk

    # ------------------------------------------------------------------
    # One elementwise op, one chunk
    # ------------------------------------------------------------------

    @builds(CHAIN_OP, "reciprocal", *ACTIVATIONS, accepts=_activation_accepts)
    def _apply(self, node, out, pieces, chunk, regions):
        """Write the instruction(s) computing ``node`` on ``chunk`` into
        ``out``, its operands ``pieces`` (``_piece``'s ``(kind, access)``
        each).

        Raises:
            NotImplementedError: An op no instruction here computes.
        """
        name = node.target._opname
        kinds = [kind for kind, _ in pieces]
        if "tile" not in kinds and "column" in kinds and chunk.cols > 1:
            # No tile to run along: the column read the chunk's width.
            at = kinds.index("column")
            pieces = list(pieces)
            pieces[at] = ("tile", _widened(pieces[at][1], chunk.cols))
        if name in ALU_OPS:
            if node.kwargs.get("alpha", 1) != 1:
                raise NotImplementedError(f"{node.name}: a scaled operand")
            if name.startswith("bitwise") and node.value.dtype != torch.bool:
                raise NotImplementedError(f"{node.name}: a {name} of integers")
            self._alu(node, out, pieces[0], pieces[1], ALU_OPS[name])
        elif name == "neg":
            self._alu(node, out, pieces[0], ("scalar", "-1.0"), "multiply")
        elif name in NOTS:
            if node.args[0].value.dtype != torch.bool:
                raise NotImplementedError(f"{node.name}: a {name} of numbers")
            self._alu(node, out, pieces[0], ("scalar", "0.0"), "equal")
        elif name in CLAMPS:
            self._clamp(node, out, pieces[0])
        elif name == "pow":
            self._power(node, out, pieces[0], node.args[1])
        elif name == "div" and node.kwargs.get("rounding_mode") is not None:
            self._floor_divide(node, out, pieces)
        elif name == "div":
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
            if name == "softplus" and (
                get_arg_value(node, 1, "beta", 1) != 1
                or get_arg_value(node, 2, "threshold", SOFTPLUS_MIN_THRESHOLD)
                < SOFTPLUS_MIN_THRESHOLD
            ):
                raise NotImplementedError(
                    f"{node.name}: a softplus of another beta or threshold"
                )
            self._emit(f"nisa.activation(dst={out}, op=nl.{name}, data={data})")
        elif name in SINE_SHIFTS:
            self._sine(out, pieces[0], SINE_SHIFTS[name], chunk, regions)
        elif name == "where":
            self._where(node, out, pieces, chunk, regions)
        elif node.target is QUANTIZE:
            self._quantize(node, out, pieces, chunk, regions)
        elif node.target is DEQUANTIZE:
            self._alu(node, out, pieces[0], pieces[1], "multiply")
        elif node.target in CHAIN_COPIES:
            self._truncate(node, out, pieces[0])
        else:
            raise NotImplementedError(f"{node.name}: {node.target}")

    @builds(CHAIN_OP, *ALU_OPS, accepts=_alu_accepts)
    @builds(CHAIN_OP, "neg", "dequantize")
    @builds(CHAIN_OP, *NOTS, accepts=_of_booleans)
    def _alu(self, node, out, a, b, op):
        """``out = a op b``: ``tensor_tensor`` of two tiles, else
        ``tensor_scalar`` of the tile by the other, reversed when the tile
        is the right operand.  No VectorE instruction reads both operands
        from PSUM: a PSUM tile times itself is ScalarE's ``square`` of it,
        and plus itself one ``tensor_scalar`` doubling it.

        Raises:
            NotImplementedError: Two PSUM operands of another form.
        """
        (kind_a, x), (kind_b, y) = a, b
        in_psum = [
            kind == "tile" and self._in_psum(data) for kind, data in (a, b)
        ]
        if all(in_psum):
            if x == y and op == "multiply":
                self._emit(
                    f"nisa.activation(dst={out}, op=nl.square, data={x})"
                )
                return
            if x == y and op == "add":
                self._emit(
                    f"nisa.tensor_scalar(dst={out}, data={x}, "
                    "op0=nl.multiply, operand0=2.0)"
                )
                return
            raise NotImplementedError(f"{node.name}: a {op} of two PSUM tiles")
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

    @builds(CHAIN_OP, "pow")
    def _power(self, node, out, piece, exponent):
        """``out`` = ``piece``, a tile, to the power ``exponent``: its square
        as one ``tensor_tensor`` multiply, or ScalarE's ``square`` of a PSUM
        tile (no VectorE instruction reads both operands from PSUM); its
        square root on ScalarE.

        Raises:
            NotImplementedError: Another exponent, or no tile.
        """
        kind, data = piece
        if kind != "tile" or exponent not in (2, 0.5):
            raise NotImplementedError(
                f"{node.name}: a {kind} to the power {exponent}"
            )
        if exponent == 2 and self._in_psum(data):
            self._emit(f"nisa.activation(dst={out}, op=nl.square, data={data})")
            return
        if exponent == 2:
            self._emit(
                f"nisa.tensor_tensor(dst={out}, data1={data}, data2={data}, "
                "op=nl.multiply)"
            )
            return
        self._emit(f"nisa.activation(dst={out}, op=nl.sqrt, data={data})")

    @builds(CHAIN_OP, *CLAMPS)
    def _clamp(self, node, out, piece):
        """``out`` = ``piece``, a tile, clamped to the op's bounds
        (``CLAMPS``): one ``tensor_scalar`` taking the max with the lower
        bound, then the min with the upper, a bound not given (or an
        infinity no value passes) left out; a copy with neither.

        Raises:
            NotImplementedError: ``piece`` is not a tile.
        """
        kind, data = piece
        if kind != "tile":
            raise NotImplementedError(f"{node.name}: a clamp of a {kind}")
        low_default, high_default = CLAMPS[node.target._opname]
        low = get_arg_value(node, 1, "min", low_default)
        high = get_arg_value(node, 2, "max", high_default)
        # A bound of an infinity that leaves every value (a max with -inf,
        # a min with inf) is no operator.
        bounds = [
            (op, float(bound))
            for op, bound in (("maximum", low), ("minimum", high))
            if bound is not None
            and float(bound) != (-math.inf if op == "maximum" else math.inf)
        ]
        if not bounds:
            self._emit(f"nisa.tensor_copy(dst={out}, src={data})")
            return
        operators = ", ".join(
            f"op{i}=nl.{op}, operand{i}={_literal(bound)}"
            for i, (op, bound) in enumerate(bounds)
        )
        self._emit(f"nisa.tensor_scalar(dst={out}, data={data}, {operators})")

    @builds(CHAIN_OP, "clone", "_to_copy")
    def _truncate(self, node, out, piece):
        """A cast of a float tile to an integer into ``out``: a VectorE copy,
        whose write truncates toward zero as the cast does.

        Raises:
            NotImplementedError: It reads no tile.
        """
        kind, data = piece
        if kind != "tile":
            raise NotImplementedError(f"{node.name}: a cast of a {kind}")
        self._emit(
            f"nisa.tensor_copy(dst={out}, src={data}, "
            "engine=nisa.vector_engine)"
        )

    @builds(CHAIN_OP, "div", accepts=_rounds)
    def _floor_divide(self, node, out, pieces):
        """``div(x, 2**n, rounding_mode="floor")`` of an integer tile into
        ``out``, as its arithmetic right shift by ``n``, which floors a
        negative quotient too.

        Raises:
            NotImplementedError: The rounding mode is not ``floor``, ``x``
                is not an integer tile, or the divisor is not a constant
                positive power of two.
        """
        mode = node.kwargs.get("rounding_mode")
        (kind, data), (divisor_kind, divisor) = pieces
        value = node.args[1]
        exponent = int(value).bit_length() - 1 if isinstance(value, int) else 0
        if (
            mode != "floor"
            or kind != "tile"
            or node.value.is_floating_point()
            or not isinstance(value, int)
            or value < 1
            or value != 1 << exponent
        ):
            raise NotImplementedError(
                f"{node.name}: a division rounding {mode} of a "
                f"{node.value.dtype} {kind} by {value}: only an integer tile "
                "floored by a power of two (a shift) is exact"
            )
        self._emit(
            f"nisa.tensor_scalar(dst={out}, data={data}, op0=nl.right_shift, "
            f"operand0={exponent})"
        )

    @builds(CHAIN_OP, "div", holds=1)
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

    @builds(CHAIN_OP, "quantize")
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

    @builds(CHAIN_OP, *SINE_SHIFTS, holds=2)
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

    @builds(CHAIN_OP, "where")
    def _where(self, node, out, pieces, chunk, regions):
        """``where(c, x, y)`` as VectorE's select (``select_reduce``) of a
        boolean condition -- a tile, or a column read along the rows -- in
        place in ``out``, whose type the select
        keeps: ``out`` first takes the side that is a tile (copied, in its
        type) or, both constants or columns, ``x`` as ``c * 0 + x`` (exact
        whatever ``x`` is); the select then puts the other side where the
        condition (or, for ``y`` taken first, its negation) does not hold.
        Two tile sides are two copies (``_two_tile_where``).  ``regions`` is
        the chain's contract: the select computes in none.

        Raises:
            NotImplementedError: A condition that is no boolean tile, or
                ``out`` the condition's own tile.
        """
        condition, x, y = pieces
        if node.args[0].value.dtype != torch.bool or condition[0] not in (
            "tile",
            "column",
        ):
            raise NotImplementedError(
                f"{node.name}: a {condition[0]} condition"
            )
        # Where a negation writes the condition: as it is stored, a column's
        # one element on each partition (a write through a read along the
        # row writes each element many times, which neuronx-cc refuses).
        stored = condition[1]
        if condition[0] == "column":
            # One condition per row, read along the row by a step of 0.
            condition = ("tile", _widened(condition[1], chunk.cols))
        if out == condition[1]:
            raise NotImplementedError(f"{node.name}: into its condition")
        if x[0] == "tile" and y[0] == "tile":
            self._two_tile_where(out, condition, x, y, stored)
            return
        reverse = y[0] == "tile"
        selected, other = (y, x) if reverse else (x, y)
        if not node.value.dtype.is_floating_point or chunk.cols == 1:
            # neuronx-cc refuses a select of one column with a constant
            # side (NCC_IBIR211), and VectorE's select takes no 32-bit
            # integer operand.
            self._copy_where(
                node, out, condition, selected, other, reverse, stored
            )
            return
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

    def _two_tile_where(self, out, condition, x, y, stored):
        """``where(c, x, y)`` of two tile sides into ``out``: ``out`` takes
        ``y`` (copied, in its type), then ``x`` where the condition holds
        (``tensor_copy_predicated``).  Into ``x``'s own tile, ``out`` takes
        ``y`` where the condition does not hold instead: neuronx-cc refuses
        a reversed predicate on a tensor copy, so the condition is negated
        in place, where it is ``stored``, around the copy and restored
        after it."""
        predicate = condition[1]
        if out != x[1]:
            if out != y[1]:
                self._emit(f"nisa.tensor_copy(dst={out}, src={y[1]})")
            self._emit(
                f"nisa.tensor_copy_predicated(dst={out}, src={x[1]}, "
                f"predicate={predicate})"
            )
            return
        negate = (
            f"nisa.tensor_scalar(dst={stored}, data={stored}, "
            "op0=nl.equal, operand0=0)"
        )
        self._emit(negate)
        self._emit(
            f"nisa.tensor_copy_predicated(dst={out}, src={y[1]}, "
            f"predicate={predicate})"
        )
        self._emit(negate)

    def _copy_where(
        self, node, out, condition, selected, other, reverse, stored
    ):
        """A ``where`` of a tile side ``selected`` and a constant ``other``
        without a select (an integer one, or one of one column), exact
        whatever the values: ``out`` is set to the constant, then takes the
        tile where the condition (``reverse``: its negation) holds
        (``tensor_copy_predicated``, in ``out``'s type).  neuronx-cc
        refuses a reversed predicate on a tensor copy, so a ``reverse``
        condition is negated in place, where it is ``stored``, around the
        copy and restored after it, since other ops may read it.

        Raises:
            NotImplementedError: Two constant sides, a column side, or
                ``out`` the tile side's own.
        """
        if selected[0] != "tile" or other[0] != "scalar":
            raise NotImplementedError(
                f"{node.name}: a where of a {selected[0]} and a {other[0]} "
                "without a select"
            )
        if out == selected[1]:
            raise NotImplementedError(f"{node.name}: into its tile side")
        value = other[1]
        if not node.value.dtype.is_floating_point:
            value = int(float(value))
        self._emit(
            f"nisa.memset(dst={out}, value={value}, engine=nisa.vector_engine)"
        )
        negate = (
            f"nisa.tensor_scalar(dst={stored}, data={stored}, "
            "op0=nl.equal, operand0=0)"
        )
        if reverse:
            self._emit(negate)
        self._emit(
            f"nisa.tensor_copy_predicated(dst={out}, src={selected[1]}, "
            f"predicate={condition[1]})"
        )
        if reverse:
            self._emit(negate)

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

    @builds(ROW_OP, "softmax", "_softmax")
    def softmax(self, node, dst, args, regions):
        """Softmax over the last dim of each run of 128 rows into ``dst``:
        the row maximum, negated, the exponentials on ScalarE summed on the
        way into a float32 tile, and the scaling by the sum's reciprocal on
        VectorE."""
        x, dim = args[:2]
        if dim % len(x.shape) != len(x.shape) - 1:
            raise NotImplementedError(f"{node.name}: not over the last dim")
        cols = x.shape[-1]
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

    @builds(ROW_OP, "_log_softmax")
    def log_softmax(self, node, dst, args, regions):
        """Log-softmax over the last dim of each run of 128 rows into
        ``dst``: the row maximum, negated, the exponentials of the shifted
        rows on ScalarE summed on the way into a float32 column, its log,
        and ``(x - max) - log(sum)`` on VectorE."""
        x, dim = args[:2]
        if dim % len(x.shape) != len(x.shape) - 1:
            raise NotImplementedError(f"{node.name}: not over the last dim")
        cols = x.shape[-1]
        self._rows_written(dst)
        for box, first in self._row_runs(x):
            rows = math.prod(s for _, s in box[:-1])
            chunk = Chunk(x.shape, box, 0, cols, rows, first or 0)
            data = self.ap(self._box(x, x.shape, box))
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
            self._emit(f"nisa.activation(dst={total}, op=nl.log, data={total})")
            self._emit(
                f"nisa.tensor_scalar(dst={self._result_ap(chunk, dst)}, "
                f"data={data}, op0=nl.add, operand0={top}, "
                f"op1=nl.subtract, operand1={total})"
            )
            self._release(regions, held)

    @builds(ROW_OP, "rms_norm")
    def rms_norm(self, node, dst, args, regions):
        """RMS norm of each row of ``x`` over its columns into ``dst``,
        scaled by the replicated ``weight`` if given: the moments
        (``_moments``), the mean square as ``mean ** 2 + variance`` plus
        ``eps`` (torch's default, its dtype's epsilon, when ``None``) and
        its rsqrt into ``rs``, then one pass scaling by that and the
        weight."""
        x, normalized, weight, eps = _rms_norm_args(node, args)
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
            out = self._result_ap(chunk, dst)
            if weight is None:
                self._emit(
                    f"nisa.tensor_scalar(dst={out}, data={self.ap(data)}, "
                    f"op0=nl.multiply, operand0={rs})"
                )
            else:
                _, scale, _ = self._piece(chunk, weight, regions, {})
                self._emit(
                    f"nisa.scalar_tensor_tensor(dst={out}, "
                    f"data={self.ap(data)}, op0=nl.multiply, operand0={rs}, "
                    f"op1=nl.multiply, operand1={scale})"
                )
            self._release(regions, held)

    @builds(ROW_OP, "layer_norm")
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
        its rsqrt, then one pass scaling by it and the weight if given."""
        x, normalized, weight, eps = _rms_norm_args(node, args)
        tile = dst.tile
        parts, free = tile.parts, tile.free
        if list(normalized) != [parts * free]:
            raise NotImplementedError(f"{node.name}: over several dims")
        if weight is not None and not weight.tile.spread:
            raise NotImplementedError(f"{node.name}: a weight in rows")
        chunk = Chunk(dst.shape, None, 0, free, parts, 0)
        data = self.spread_ap(x, 0, free)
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
        out = self.spread_ap(dst, 0, free)
        if weight is None:
            self._emit(
                f"nisa.tensor_scalar(dst={out}, data={data}, "
                f"op0=nl.multiply, operand0={rstd})"
            )
        else:
            self._emit(
                f"nisa.scalar_tensor_tensor(dst={out}, data={data}, "
                f"op0=nl.multiply, operand0={rstd}, op1=nl.multiply, "
                f"operand1={self.spread_ap(weight, 0, free)})"
            )
        self._release(regions, held)

    @builds(ROW_OP, "rms_norm_kmajor")
    def rms_norm_kmajor(self, node, dst, args, regions):
        """RMS norm of a K-major ``[..., H, T]`` tile over ``H``, which lies
        across the partitions, into ``dst``.  Per run of a matmul's moving
        columns (the ``acc`` region's): the 128-row blocks squared on
        ScalarE, ``SQUARE_BLOCKS`` an instruction, the squares summed over
        the blocks and their partitions by ones-matmuls accumulating in
        PSUM -- which puts the sum on every partition -- the mean square's
        rsqrt, then per block one pass scaling by it and by the ``[H, 1]``
        weight's float32 column.  A tile of several ``[H, T]`` matrices (a
        norm per attention head) normalizes each in turn."""
        x, weight, eps = args
        tile = x.tile
        *lead, hidden, tokens = x.shape
        if not x.whole() or not dst.whole():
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
        matrices = [
            (m * blocks * tokens, lo, width)
            for m in range(math.prod(lead))
            for lo, width in _pieces(tokens, free)
        ]
        for base, lo, width in matrices:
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
                    f"offset={base + g * tokens + lo})"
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
                at = base + b * tokens + lo
                block = (
                    f"pattern=[[{tile.free}, {PARTITIONS}], [1, {width}]], "
                    f"offset={at})"
                )
                result = (
                    f"{out.array(dst.slot)}.ap(pattern=[[{out.free}, "
                    f"{PARTITIONS}], [1, {width}]], offset={at})"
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
        """Dense conv ``node`` of whole output rows into PSUM ``dst``, ``[out
        channels, positions]``, on TensorE: a ``bias`` (``operands``' third,
        if any) added first (``_bias``), then per tap of the window and per
        128 input channels one matmul of the tap's weight columns
        (stationary) by the input positions it reads, ``stride`` apart along
        both dims (moving), each adding to the ones before, and the first to
        ``dst`` when ``accumulate`` (a split reduction's later rounds).  The
        input tile holds its channels on the partitions (``layouts.Split``),
        its positions on the free dim; the weight, ``[in, kH, kW, out]``, its
        input channels.

        Raises:
            NotImplementedError: A conv reading padding, or of other
                positions or channels than ``dst`` holds.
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
        if (out_rows, out_cols) != (features, rows * cols):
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
        out = self.ap(dst, columns=cols)
        for a in range(kernel_h):
            for b in range(kernel_w):
                for lo, count in _pieces(channels, PARTITIONS):
                    moving = self._conv_moving(
                        act,
                        lo,
                        count,
                        (a * dilation[0], b * dilation[1]),
                        stride,
                        (rows, cols),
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
        tile = view.unstepped().tile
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

    def _conv_moving(self, act, lo, count, start, stride, positions):
        """The access pattern of input channels ``lo .. lo + count`` of
        ``act``'s window at input position ``start`` (row, column), walking
        the ``positions`` (rows, columns) of the output, ``stride`` apart
        along each dim."""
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
                _binary(_binary(act.starts[2], "+", start[0]), "*", width),
                _binary(act.starts[3], "+", start[1]),
            ]
        )
        rows, cols = positions
        pattern = [[tile.free, count]]
        if rows > 1:
            pattern.append([stride[0] * width, rows])
        pattern.append([stride[1], cols])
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

    # ------------------------------------------------------------------
    # Windows over feature maps whose channels lie on the partitions
    # ------------------------------------------------------------------

    def _channel_runs(self, maps, spatial, per_channel=()):
        """``(rows, first)`` of each run of at most 128 channels of one image
        of ``maps`` -- tiles whose last ``spatial`` dims are positions,
        flattened beside their rows, the channels the last of those --
        and the partition it starts on: ``rows`` the window of each map on
        that run, then of each of ``per_channel`` (a tile whose first dim
        is the channels: a depthwise conv's weight or bias), every window
        asserted on the same partitions as the first's.

        Raises:
            NotImplementedError: A map whose rows are not its dims ahead of
                its positions.
        """
        lead = len(maps[0].shape) - spatial
        for view in maps:
            if view.tile.lead != len(view.tile.shape) - spatial:
                raise NotImplementedError(
                    f"{view.tile.var}: a map whose rows are not its dims "
                    "ahead of its positions"
                )
        channels = maps[0].shape[lead - 1]
        images = maps[0].shape[: lead - 1]
        for image in itertools.product(*(range(n) for n in images)):
            for lo, count in _pieces(channels, PARTITIONS):
                rows = []
                for view in maps:
                    for d, i in enumerate(image):
                        view = view.moved(view.dims[d], i, 1)
                    rows.append(view.moved(view.dims[lead - 1], lo, count))
                rows += [
                    view.moved(view.dims[0], lo, count) for view in per_channel
                ]
                first = self.first_partition(rows[0])
                for view in rows[1:]:
                    self._assert(
                        _same(self.first_partition(view), first),
                        f"{view.tile.var}: channels on other partitions",
                    )
                yield rows, first

    def _positions_ap(self, view, starts, dims):
        """The access pattern of ``view``'s rows (one run of at most 128)
        and, of its last ``len(starts)`` dims, its positions flattened
        beside them, the elements from position ``starts`` on walked by
        ``dims``: ``(step, count)`` per free dim, a step in elements of the
        flattened positions."""
        tile = view.tile
        row, rows, col, _ = view.span()
        positions = tile.shape[len(tile.shape) - len(starts) :]
        offset = col
        for d, start in enumerate(starts):
            step = math.prod(positions[d + 1 :])
            offset = _binary(offset, "+", _binary(start, "*", step))
        run = _binary(row, "//", PARTITIONS)
        last = _binary(_binary(row, "+", rows - 1), "//", PARTITIONS)
        self._assert(
            _same(run, last), f"rows {rows} of {tile.var} cross a run of 128"
        )
        offset = _sum(
            [
                _binary(_binary(row, "%", PARTITIONS), "*", tile.free),
                _binary(run, "*", tile.cols),
                offset,
            ]
        )
        pattern = [[tile.free, rows]] + [[step, n] for step, n in dims]
        return f"{tile.array(view.slot)}.ap(pattern={pattern}, offset={offset})"

    def _broadcast_columns(self, view, count):
        """The access pattern of ``view``'s rows (one run of at most 128),
        each of its ``count`` columns read 128 times in turn: ``[rows,
        count, 128]``, a step of 0 along the last."""
        tile = view.tile
        row, rows, col, cols = view.span()
        if cols != count:
            raise NotImplementedError(
                f"{tile.var}: {cols} columns broadcast as {count}"
            )
        run = _binary(row, "//", PARTITIONS)
        offset = _sum(
            [
                _binary(_binary(row, "%", PARTITIONS), "*", tile.free),
                _binary(run, "*", tile.cols),
                col,
            ]
        )
        pattern = [[tile.free, rows], [1, count], [0, PARTITIONS]]
        return f"{tile.array(view.slot)}.ap(pattern={pattern}, offset={offset})"

    @staticmethod
    def _slot_ap(taken, first, rows, dims, col=0):
        """The access pattern of ``rows`` partitions from ``first`` of region
        slot ``taken`` (``Regions.take``), its elements from column ``col``
        walked by ``dims``: ``(step, count)`` per free dim."""
        tile, slot = taken
        pattern = [[tile.free, rows]] + [[step, n] for step, n in dims]
        offset = _sum([_binary(first, "*", tile.free), col])
        return f"{tile.array(slot)}.ap(pattern={pattern}, offset={offset})"

    @staticmethod
    def _window_dims(out_positions, in_positions, stride, count):
        """``(out dims, in dims)``: the free dims walking ``count`` of the
        first of ``out_positions`` and every other whole, flattened, and the
        input positions ``in_positions`` each output position reads, its
        window moving ``stride`` apart along each dim."""
        out_dims, in_dims = [], []
        for d, size in enumerate(out_positions):
            extent = count if d == 0 else size
            out_dims.append((math.prod(out_positions[d + 1 :]), extent))
            in_step = stride[d] * math.prod(in_positions[d + 1 :])
            in_dims.append((in_step, extent))
        return out_dims, in_dims

    @staticmethod
    def _taps(kernel, dilation):
        """The offset of each tap of a window of ``kernel`` taps per dim,
        ``dilation`` apart, row-major: one int per dim."""
        return [
            tuple(i * d for i, d in zip(index, dilation))
            for index in itertools.product(*(range(k) for k in kernel))
        ]

    @builds(OP_CLASS, "conv1d", "conv2d", accepts=is_depthwise)
    def depthwise(self, node, dst, args, regions):
        """Depthwise conv ``node`` of ``args`` into ``dst`` on TensorE, its
        channels on the partitions and its positions flattened beside them.

        Per run of at most 128 channels, on the partitions the run lies on:
        an identity (``eye``, from an ``iota`` of each element's column less
        its partition, ``ei``), and per tap the identity times the tap's
        weight on each row, the diagonal matrix ``dg`` of the tap's weights
        in the input's type, every tap in one instruction.
        Then per slice of output positions (whole rows of the last dim, at
        most a PSUM bank, ``position_pieces``) one matmul per tap into PSUM
        (``ps``), the tap's diagonal stationary and the input window it
        reads moving -- positions ``tap * dilation + output * stride`` of the
        input tile, loaded padded -- each adding to the ones before; the
        slice is then written to ``dst`` with the bias added (``bf``, a
        float32 column) or copied.  The diagonal's columns run from
        partition 0 to the run's last, so the products land on the run's own
        partitions of PSUM.

        Raises:
            NotImplementedError: The conv reads padding of its own.
        """
        x, weight = args[:2]
        bias = args[2] if len(args) > 2 and isinstance(args[2], View) else None
        spatial = 1 if node.target is aten.conv1d.default else 2
        stride, padding, dilation = (
            _per_dim(args[i] if len(args) > i else default, spatial)
            for i, default in ((3, 1), (4, 0), (5, 1))
        )
        if any(padding):
            raise NotImplementedError(f"{node.name}: a conv reading padding")
        taps = self._taps(weight.shape[-spatial:], dilation)
        out_positions = dst.shape[-spatial:]
        in_positions = x.shape[-spatial:]
        free = regions.tile("ps", self.psum_bank_bytes // 4).free
        per_channel = [weight] + ([bias] if bias is not None else [])
        for rows, first in self._channel_runs([dst, x], spatial, per_channel):
            out, image, taps_w = rows[:3]
            count = out.span()[1]
            # Every partition up to the run's last: the products' rows.
            reach = _binary(first, "+", count)
            held = [
                regions.take(kind, cols)
                for kind, cols in (
                    ("ei", PARTITIONS),
                    ("eye", PARTITIONS),
                    ("dg", len(taps) * PARTITIONS),
                )
            ]
            iota, eye, diagonal = held
            columns = [(1, PARTITIONS)]
            every = self._slot_ap(iota, 0, PARTITIONS, columns)
            self._emit(
                f"nisa.iota(dst={every}, pattern=[[1, {PARTITIONS}]], "
                "offset=0, channel_multiplier=-1)"
            )
            ones = self._slot_ap(eye, first, count, columns)
            offsets = self._slot_ap(iota, first, count, columns)
            self._emit(
                f"nisa.tensor_scalar(dst={ones}, data={offsets}, "
                "op0=nl.equal, operand0=0)"
            )
            # Every tap's diagonal in one instruction: the identity read
            # once per tap, times each tap's weight read along the row.
            diagonals = self._slot_ap(
                diagonal,
                first,
                count,
                [(PARTITIONS, len(taps)), (1, PARTITIONS)],
            )
            repeated = self._slot_ap(
                eye, first, count, [(0, len(taps)), (1, PARTITIONS)]
            )
            spread = self._broadcast_columns(taps_w, len(taps))
            self._emit(
                f"nisa.tensor_tensor(dst={diagonals}, data1={repeated}, "
                f"data2={spread}, op=nl.multiply)"
            )
            if bias is not None:
                held.append(regions.take("bf", 1))
                column = self._slot_ap(held[-1], first, count, [(1, 1)])
                self._emit(
                    f"nisa.tensor_copy(dst={column}, src={self.ap(rows[3])})"
                )
            for lo, pieces in position_pieces(out_positions, free):
                out_dims, in_dims = self._window_dims(
                    out_positions, in_positions, stride, pieces
                )
                taken = regions.take("ps", free)
                product = self._slot_ap(taken, 0, reach, out_dims)
                for t, offsets in enumerate(taps):
                    starts = (lo * stride[0] + offsets[0], *offsets[1:])
                    moving = self._positions_ap(image, starts, in_dims)
                    stationary = self._slot_ap(
                        diagonal,
                        first,
                        count,
                        [(1, reach)],
                        t * PARTITIONS,
                    )
                    self._emit(
                        f"nisa.nc_matmul(dst={product}, stationary="
                        f"{stationary}, moving={moving}, accumulate={t > 0})"
                    )
                summed = self._slot_ap(taken, first, count, out_dims)
                target = self._positions_ap(
                    out, (lo,) + (0,) * (spatial - 1), out_dims
                )
                if bias is None:
                    self._emit(f"nisa.tensor_copy(dst={target}, src={summed})")
                else:
                    self._emit(
                        f"nisa.tensor_scalar(dst={target}, data={summed}, "
                        f"op0=nl.add, operand0={column})"
                    )
                regions.release(taken)
            self._release(regions, held)

    @builds(OP_CLASS, "group_norm", "native_group_norm", accepts=is_group_norm)
    def group_norm(self, node, dst, args, regions):
        """Group norm ``node`` of ``args`` into ``dst``, one image's feature
        map of at most 128 channels in whole groups, its channels on the
        partitions from the first and its positions flattened beside them.

        Each channel's mean and variance (a ``bn_stats`` of each 512
        positions into ``st``, a ``bn_aggr`` into ``mv``), the variance
        then replaced by the mean square.  The group membership ``M``,
        ``[groups, channels]`` (``gm``: an ``iota`` of each column less the
        group's channels times the partition, ``gi``, then ``0 <= . <
        group``), makes on TensorE ``Mᵀ M``, the block-diagonal matrix
        joining each group's channels (PSUM ``gp``), copied scaled by one
        over a group's channels (``gb``); its product with the moments lands
        each group's mean and mean square on its channels, copied back into
        ``mv``.  Then the rstd, the scale ``rstd * weight`` and the negated
        shift ``mean * scale - bias`` (columns of ``ss``), and per 2048
        positions one VectorE ``tensor_scalar``, ``x * scale - shift``.

        Raises:
            NotImplementedError: The map's channels do not start on the
                first partition.
        """
        x, groups, weight, bias, eps = (list(args) + [None] * 5)[:5]
        eps = 1e-5 if eps is None else eps
        per_channel = [v for v in (weight, bias) if isinstance(v, View)]
        positions = math.prod(x.shape[2:])
        channels = x.shape[1]
        group = channels // groups
        ((rows, first),) = list(self._channel_runs([dst, x], 2, per_channel))
        if first != 0:
            raise NotImplementedError(
                f"{node.name}: a map whose channels start on partition "
                f"{first}"
            )
        out, image = rows[:2]
        columns = dict(zip((id(v) for v in per_channel), rows[2:]))
        pieces = math.ceil(positions / STATS_FREE)
        held = [
            regions.take(kind, cols)
            for kind, cols in (
                ("st", STATS_PER_CHUNK * pieces),
                ("mv", 2),
                ("gi", PARTITIONS),
                ("gm", PARTITIONS),
                ("gb", PARTITIONS),
                ("gp", PARTITIONS),
                ("ss", 3),
            )
        ]
        stats, moments, offsets, member, joined, psum, scalars = held

        def column(taken, col, count=1, rows=channels):
            return self._slot_ap(taken, 0, rows, [(1, count)], col)

        for q, (lo, width) in enumerate(_pieces(positions, STATS_FREE)):
            piece = self._positions_ap(image, (0, lo), [(1, width)])
            stat = column(stats, STATS_PER_CHUNK * q, STATS_PER_CHUNK)
            self._emit(f"nisa.bn_stats(dst={stat}, data={piece})")
        every = column(stats, 0, STATS_PER_CHUNK * pieces)
        mean, square = column(moments, 0), column(moments, 1)
        self._emit(f"nisa.bn_aggr(dst={column(moments, 0, 2)}, data={every})")
        self._emit(
            f"nisa.scalar_tensor_tensor(dst={square}, data={mean}, "
            f"op0=nl.multiply, operand0={mean}, op1=nl.add, "
            f"operand1={square})"
        )
        # Group g holds channel j when 0 <= j - group * g < group.
        index = column(offsets, 0, channels, groups)
        membership = column(member, 0, channels, groups)
        self._emit(
            f"nisa.iota(dst={index}, pattern=[[1, {channels}]], offset=0, "
            f"channel_multiplier={-group})"
        )
        self._emit(
            f"nisa.tensor_scalar(dst={membership}, data={index}, "
            "op0=nl.greater_equal, operand0=0.0)"
        )
        self._emit(
            f"nisa.scalar_tensor_tensor(dst={membership}, data={index}, "
            f"op0=nl.less, operand0={float(group)!r}, op1=nl.multiply, "
            f"operand1={membership})"
        )
        square_psum = column(psum, 0, channels)
        self._emit(
            f"nisa.nc_matmul(dst={square_psum}, stationary={membership}, "
            f"moving={membership}, accumulate=False)"
        )
        matrix = column(joined, 0, channels)
        self._emit(
            f"nisa.tensor_scalar(dst={matrix}, data={square_psum}, "
            f"op0=nl.multiply, operand0={1.0 / group!r})"
        )
        sums = column(psum, 0, 2)
        self._emit(
            f"nisa.nc_matmul(dst={sums}, stationary={matrix}, "
            f"moving={column(moments, 0, 2)}, accumulate=False)"
        )
        self._emit(f"nisa.tensor_copy(dst={column(moments, 0, 2)}, src={sums})")
        rstd, scale, shift = (column(scalars, c) for c in range(3))
        # The group's variance negated, its mean squared less its mean
        # square; then the variance plus eps and its rsqrt.
        self._emit(
            f"nisa.scalar_tensor_tensor(dst={rstd}, data={mean}, "
            f"op0=nl.multiply, operand0={mean}, op1=nl.subtract, "
            f"operand1={square})"
        )
        self._emit(
            f"nisa.tensor_scalar(dst={rstd}, data={rstd}, op0=nl.multiply, "
            f"operand0=-1.0, op1=nl.add, operand1={float(eps)!r})"
        )
        self._emit(f"nisa.activation(dst={rstd}, op=nl.rsqrt, data={rstd})")
        if isinstance(weight, View):
            self._emit(
                f"nisa.tensor_tensor(dst={scale}, data1={rstd}, "
                f"data2={self.ap(columns[id(weight)])}, op=nl.multiply)"
            )
        else:
            self._emit(f"nisa.tensor_copy(dst={scale}, src={rstd})")
        if isinstance(bias, View):
            self._emit(
                f"nisa.scalar_tensor_tensor(dst={shift}, data={mean}, "
                f"op0=nl.multiply, operand0={scale}, op1=nl.subtract, "
                f"operand1={self.ap(columns[id(bias)])})"
            )
        else:
            self._emit(
                f"nisa.tensor_scalar(dst={shift}, data={mean}, "
                f"op0=nl.multiply, operand0={scale})"
            )
        for lo, width in _pieces(positions, CHUNK_FREE):
            source = self._positions_ap(image, (0, lo), [(1, width)])
            target = self._positions_ap(out, (0, lo), [(1, width)])
            self._emit(
                f"nisa.tensor_scalar(dst={target}, data={source}, "
                f"op0=nl.multiply, operand0={scale}, op1=nl.subtract, "
                f"operand1={shift})"
            )
        self._release(regions, held)

    @builds(OP_CLASS, "max_pool2d")
    def max_pool(self, dst, node, x):
        """Max pool ``node`` of ``x`` into ``dst`` on VectorE, the channels
        on the partitions and the positions flattened beside them: per run
        of 128 channels and chunk of output positions, the max of the first
        two taps' windows of the input tile (loaded padded), then of each
        later tap's and the max so far, in place in ``dst``.

        Raises:
            NotImplementedError: A pool reading padding of its own.
        """
        args = list(node.args) + [None] * (5 - len(node.args))
        kernel = _per_dim(args[1], 2)
        stride = _per_dim(args[2] or args[1], 2)
        padding = _per_dim(args[3] or 0, 2)
        dilation = _per_dim(args[4] or 1, 2)
        if any(padding):
            raise NotImplementedError(f"{node.name}: a pool reading padding")
        taps = self._taps(kernel, dilation)
        out_positions, in_positions = dst.shape[-2:], x.shape[-2:]
        for (out, image), _ in self._channel_runs([dst, x], 2):
            for lo, pieces in position_pieces(out_positions):
                out_dims, in_dims = self._window_dims(
                    out_positions, in_positions, stride, pieces
                )
                target = self._positions_ap(out, (lo, 0), out_dims)
                windows = [
                    self._positions_ap(image, (lo * stride[0] + a, b), in_dims)
                    for a, b in taps
                ]
                if len(windows) == 1:
                    self._emit(
                        f"nisa.tensor_copy(dst={target}, src={windows[0]})"
                    )
                    continue
                previous = windows[0]
                for window in windows[1:]:
                    self._emit(
                        f"nisa.tensor_tensor(dst={target}, data1={previous}, "
                        f"data2={window}, op=nl.maximum)"
                    )
                    previous = target

    def row_reduce(self, dst, node, x):
        """Reduction ``node`` of each row of ``x`` along its last dim into
        ``dst``'s column: per run of 128 rows one VectorE ``tensor_reduce``,
        a mean's sum then scaled by one over the row's length in place."""
        rows, cols = math.prod(x.shape[:-1]), x.shape[-1]
        name = op_name(node)
        flat = reshape(x, (rows, cols))
        out = reshape(dst, (rows, 1))
        for lo, count in _pieces(rows, PARTITIONS):
            target = self.ap(out.rows(lo, count))
            self._emit(
                f"nisa.tensor_reduce(dst={target}, op=nl.{REDUCTIONS[name]}, "
                f"data={self.ap(flat.rows(lo, count))}, axis=1, "
                "keepdims=True)"
            )
            if name == "mean":
                self._emit(
                    f"nisa.tensor_scalar(dst={target}, data={target}, "
                    f"op0=nl.multiply, operand0={1.0 / cols!r})"
                )

    def row_sum(self, node, dst, x, regions):
        """Sum (or mean) ``node`` of every row of ``x``'s tile into ``dst``'s
        one row, on TensorE: per PSUM bank of columns, one matmul per run of
        128 rows of a ones column (``one``, stationary) by the run
        (moving), adding into PSUM (``ps``), then the row copied (or scaled
        by one over the rows) into ``dst`` on partition 0.

        Raises:
            NotImplementedError: ``x`` is part of its slot, or ``dst`` holds
                more than one row.
        """
        rows, cols = math.prod(x.shape[:-1]), x.shape[-1]
        flat = reshape(x, (rows, cols))
        out = reshape(dst, (1, cols))
        if out.span()[1] != 1:
            raise NotImplementedError(
                f"{node.name}: rows summed into {dst.shape}"
            )
        one = regions.take("one", 1)
        ones = self._slot_ap(one, 0, PARTITIONS, [(1, 1)])
        self._emit(
            f"nisa.memset(dst={ones}, value=1.0, engine=nisa.vector_engine)"
        )
        free = regions.tile("ps", self.psum_bank_bytes // 4).free
        scale = 1.0 / rows if op_name(node) == "mean" else None
        replicated = dst.tile.layout == REPLICATED
        for j, width in _pieces(cols, free):
            taken = regions.take("ps", free)
            total = self._slot_ap(taken, 0, 1, [(1, width)])
            for i, (lo, count) in enumerate(_pieces(rows, PARTITIONS)):
                run = flat.rows(lo, count).columns(j, width)
                column = self._slot_ap(one, 0, count, [(1, 1)])
                self._emit(
                    f"nisa.nc_matmul(dst={total}, stationary={column}, "
                    f"moving={self.ap(run)}, accumulate={i > 0})"
                )
            window = out.columns(j, width)
            target = self.ap(window, 1, 0) if replicated else self.ap(window)
            if scale is None:
                self._emit(f"nisa.tensor_copy(dst={target}, src={total})")
            else:
                self._emit(
                    f"nisa.tensor_scalar(dst={target}, data={total}, "
                    f"op0=nl.multiply, operand0={scale!r})"
                )
            regions.release(taken)
        regions.release(one)
        if replicated:
            dst.tile.narrow = True

    def group_reduce(self, node, dst, x, group, regions):
        """Reduction ``node`` of each ``group`` consecutive rows of ``x``'s
        tile, in rows, into a row of ``dst`` (``hardware.row_groups``): per
        128 columns and 128 rows of ``dst``, each 128-row run of ``x``
        transposed on TensorE into PSUM (``tp``), its rows then lying along
        the free axis, where one VectorE ``tensor_reduce`` reduces its
        groups into float32 columns (``ga``); those are transposed back
        (``tb``) and copied into ``dst``, a mean's scaled by one over the
        group.  The PSUM region of a run is named by ``x``'s element width
        (``plan.vector.staged_kind``)."""
        rows, cols = math.prod(x.shape[:-1]), x.shape[-1]
        flat = reshape(x, (rows, cols))
        out = reshape(dst, (rows // group, cols))
        name = op_name(node)
        totals = regions.take("ga", PARTITIONS)
        back = regions.take("tb", PARTITIONS)
        for c, width in _pieces(cols, PARTITIONS):
            for o, count in _pieces(rows // group, PARTITIONS):
                for start, length in _pieces(count * group, PARTITIONS):
                    run = flat.rows(o * group + start, length)
                    staged = regions.take(staged_kind(x.tile.dtype), PARTITIONS)
                    moved = self._slot_ap(staged, 0, width, [(1, length)])
                    self._emit(
                        f"nisa.nc_transpose(dst={moved}, "
                        f"data={self.ap(run.columns(c, width))})"
                    )
                    each = length // group
                    groups = self._slot_ap(
                        staged, 0, width, [(group, each), (1, group)]
                    )
                    reduced = self._slot_ap(
                        totals, 0, width, [(1, each)], start // group
                    )
                    self._emit(
                        f"nisa.tensor_reduce(dst={reduced}, "
                        f"op=nl.{REDUCTIONS[name]}, data={groups}, axis=2, "
                        "keepdims=False)"
                    )
                    regions.release(staged)
                held = self._slot_ap(totals, 0, width, [(1, count)])
                result = self._slot_ap(back, 0, count, [(1, width)])
                self._emit(f"nisa.nc_transpose(dst={result}, data={held})")
                target = self.ap(out.rows(o, count).columns(c, width))
                if name == "mean":
                    self._emit(
                        f"nisa.tensor_scalar(dst={target}, data={result}, "
                        f"op0=nl.multiply, operand0={1.0 / group!r})"
                    )
                else:
                    self._emit(f"nisa.tensor_copy(dst={target}, src={result})")
        regions.release(totals)
        regions.release(back)

    @builds(OP_CLASS, "adaptive_avg_pool2d", "_adaptive_avg_pool2d")
    def mean_pool(self, dst, node, x, regions):
        """Global average pool ``node`` of ``x`` into ``dst``: per run of
        128 channels, each channel's positions summed by one VectorE
        ``tensor_reduce`` into a float32 column (``sc``), then scaled by
        one over the positions as ``dst`` is written."""
        positions = math.prod(x.shape[-2:])
        for (out, image), first in self._channel_runs([dst, x], 2):
            count = out.span()[1]
            taken = regions.take(COLUMNS, 1)
            column = self._slot_ap(taken, first, count, [(1, 1)])
            data = self._positions_ap(image, (0, 0), [(1, positions)])
            self._emit(
                f"nisa.tensor_reduce(dst={column}, op=nl.add, data={data}, "
                "axis=1, keepdims=True)"
            )
            target = self._positions_ap(out, (0, 0), [(1, 1)])
            self._emit(
                f"nisa.tensor_scalar(dst={target}, data={column}, "
                f"op0=nl.multiply, operand0={1.0 / positions!r})"
            )
            regions.release(taken)

    def memset(self, dst, *, value, engine):
        """Every element of ``dst`` set to ``value`` on ``engine``; an
        infinity as the largest finite value of ``dst``'s type, of its
        sign (a max pool's padding, which no window's max takes then)."""
        if math.isinf(value):
            tile = dst.tile
            largest = FP8_LARGEST.get(tile.dtype_name)
            if largest is None:
                largest = torch.finfo(tile.dtype).max
            value = math.copysign(largest, value)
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

    def identity(self, dst, *, scale):
        """``dst``, a square tile, set to the identity times ``scale``: set
        to ``scale``, then every element off the diagonal to 0
        (``affine_select`` keeping column ``c`` of partition ``p`` where
        ``p - c == 0``), on GpSimd."""
        _, rows, _, cols = dst.span()
        if rows != cols or rows > PARTITIONS:
            raise NotImplementedError(
                f"{dst.tile.var}: an identity of {rows} x {cols}"
            )
        ap = self.ap(dst)
        self.memset(dst, value=float(scale), engine="gpsimd_engine")
        self._emit(
            f"nisa.affine_select(dst={ap}, pattern=[[-1, {cols}]], "
            f"channel_multiplier=1, on_true_tile={ap}, on_false_value=0.0, "
            "cmp_op=nl.equal, offset=0)"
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

    def tensor_scalar_reduce(
        self, dst, top, data, *, op0="mul", operand0=1.0, reduce_op="amax"
    ):
        """``dst = data op0 operand0`` on VectorE, cast as ``dst`` holds it,
        and ``top`` each row's ``reduce_op`` of it, a run of 128 rows at a
        time; the operators by their aten names (``ALU_OPS``,
        ``REDUCTIONS``)."""
        for out, total, src in zip(dst.runs(), top.runs(), data.runs()):
            self._emit(
                f"nisa.tensor_scalar_reduce(dst={self.ap(out)}, "
                f"data={self.ap(src)}, op0=nl.{ALU_OPS[op0]}, "
                f"operand0={_literal(operand0)}, "
                f"reduce_op=nl.{REDUCTIONS[reduce_op]}, "
                f"reduce_res={self.ap(total)})"
            )

    def activation_reduce(self, dst, sums, data, bias, *, func, scale):
        """``dst = func(data * scale + bias)`` on ScalarE, ``bias`` a
        column, ``sums`` each row's sum of it, a run of 128 rows at a
        time."""
        runs = zip(dst.runs(), sums.runs(), data.runs(), bias.runs())
        for out, total, src, column in runs:
            self._emit(
                f"nisa.activation(dst={self.ap(out)}, op=nl.{func}, "
                f"data={self._read_ap(src, out)}, "
                f"bias={self._read_ap(column, out)}, scale={scale!r}, "
                f"reduce_op=nl.add, reduce_res={self.ap(total)}, "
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
