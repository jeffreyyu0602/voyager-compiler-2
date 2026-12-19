from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
from torch import fx
from torch._subclasses.fake_tensor import unset_fake_temporarily

from voyager_compiler.codegen.node_info import (
    CALIBRATED_QDQ_OPS,
    CAST_OPS,
    DYNAMIC_QUANTIZE_OPS,
    NORM_OPS,
    QUANTIZE_FAMILY_OPS,
    REGISTERED_NORM_OPS,
    SOFTMAX_OPS,
    ancestors,
    commutes_with_views,
    is_aliasing_op,
    is_data_move,
    is_elementwise_node,
    is_elementwise_op,
    is_global_pool,
    is_nop,
    is_per_tensor_qdq,
    is_pooling,
    is_reduction,
    is_reshape_op,
    is_top_k,
    is_view,
    is_window,
    keeps_dims,
    moved_dims,
    permutation,
    quant_param_arg_nodes,
    reduced_dims,
    reduction_dims_as_written,
    reshape_preserves_full_blocks,
    window_start,
    window_step,
)
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.shape_prop import (
    ShapeProp,
    get_arg_value,
    propagate_shape,
    set_node_value,
)

Shape = Tuple[int, ...]
# One dimension of an address map: row-major ``(radix, stride)`` digits.
Digits = Tuple[Tuple[int, int], ...]


def _canonical(digits) -> Digits:
    """Drop radix-1 digits and merge neighbours that read consecutively.

    Equal maps then have equal digits; a size-1 dim is ``((1, 0),)``.
    """
    out = []
    for radix, stride in digits:
        if radix == 1:
            continue
        if out and out[-1][1] == radix * stride:
            out[-1] = (out[-1][0] * radix, stride)
        else:
            out.append((radix, stride))
    return tuple(out) or ((1, 0),)


@dataclass(frozen=True)
class AddressMap:
    """The flat index of its external input each fused-value position reads.

    ``dims[d]`` is the row-major list of ``(radix, stride)`` digits of dim
    ``d``: an index along it adds each of its mixed-radix digits times that
    digit's stride.  Held as digits, a map stays a few tuples and every shape
    op keeps it exact: a permute reorders dims, an expand is a zero-stride
    digit, and a reshape regroups digits, splitting one a new boundary falls
    inside.  A dim of one digit is read at a fixed stride; one of several
    (e.g. a head axis with a merged GQA repeat) is not.
    """

    dims: Tuple[Digits, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dims", tuple(_canonical(d) for d in self.dims)
        )

    @classmethod
    def arange(cls, shape: Sequence[int]) -> "AddressMap":
        """The identity map over a contiguous input of ``shape``."""
        dims = []
        stride = 1
        for size in reversed([int(s) for s in shape]):
            dims.append(((size, stride),))
            stride *= max(size, 1)
        return cls(tuple(reversed(dims)))

    @property
    def shape(self) -> Shape:
        return tuple(math.prod(r for r, _ in d) for d in self.dims)

    def reshape(self, shape: Sequence[int]) -> "AddressMap":
        """Regroup the digits into ``shape``.

        All dims' digits form one merged row-major list, so only an address
        jump, not an old dim boundary, limits the regrouping.  A new boundary
        inside a digit splits it.

        Raises:
            ValueError: If ``shape`` has another element count, or cuts a
                digit at no multiple of its radix.
        """
        shape = [int(s) for s in shape]
        if math.prod(shape) != math.prod(self.shape):
            raise ValueError(f"cannot reshape {self.shape} to {shape}")
        flat = list(_canonical(d for dim in self.dims for d in dim))
        dims = []
        for size in shape:
            taken = []
            remaining = size
            while remaining > 1:
                radix, stride = flat.pop(0)
                if remaining % radix and radix % remaining:
                    raise ValueError(
                        f"reshape of {self.shape} to {shape} cuts a "
                        "dimension inside a digit"
                    )
                if radix <= remaining:
                    taken.append((radix, stride))
                    remaining //= radix
                else:
                    taken.append((remaining, stride * (radix // remaining)))
                    flat.insert(0, (radix // remaining, stride))
                    remaining = 1
            dims.append(tuple(taken))
        return AddressMap(tuple(dims))

    def permute(self, order: Sequence[int]) -> "AddressMap":
        return AddressMap(tuple(self.dims[o] for o in order))

    def narrow(self, dim: int, start: int, size: int) -> "AddressMap":
        """The run of ``size`` positions from ``start`` along ``dim``, as a
        unit-step slice reads it.  The map holds strides, not an origin, so
        the run keeps the digits' strides and drops where it starts.

        Raises:
            ValueError: If the run cuts a digit below the dim's outermost:
                its positions then read no fixed digit pattern.
        """
        outer, *inner = self.dims[dim]
        block = math.prod(radix for radix, _ in inner)
        if start % block or size % block:
            raise ValueError(
                f"a run of {size} from {start} along dim {dim} of "
                f"{self.shape} cuts a digit"
            )
        dims = list(self.dims)
        dims[dim] = ((size // block, outer[1]), *inner)
        return AddressMap(tuple(dims))

    def expand(self, sizes: Sequence[int]) -> "AddressMap":
        """Broadcast to ``sizes``; a size-1 or new leading dim gets stride 0.

        Raises:
            ValueError: If the map does not broadcast to ``sizes``.
        """
        lead = len(sizes) - len(self.dims)
        if lead < 0:
            raise ValueError(f"cannot expand {self.shape} to {sizes}")
        dims = [((size, 0),) for size in sizes[:lead]]
        for size, digits, current in zip(sizes[lead:], self.dims, self.shape):
            if size == current:
                dims.append(digits)
            elif current == 1:
                dims.append(((size, 0),))
            else:
                raise ValueError(f"cannot expand {self.shape} to {sizes}")
        return AddressMap(tuple(dims))


# Parent relayouts are aten ops, which the compiler treats as aliasing nops.
_RELAYOUT_OPS = {
    "view": torch.ops.aten.view.default,
    "reshape": torch.ops.aten.reshape.default,
}

# Ops whose data input (args[0]) alone carries the address map: they keep its
# elements in place and index their other operands (qparams, tables, a norm's
# weight and bias) by block or normalized dim, not by position.
_PASS_THROUGH_OPS = NORM_OPS | SOFTMAX_OPS | QUANTIZE_FAMILY_OPS | CAST_OPS

# The ops that keep a part of a value along one dim, join parts, or pad a
# value: they stay in the child, on a dim no boundary view regroups.
_SLICE = torch.ops.aten.slice.Tensor
_CAT = torch.ops.aten.cat.default
_PAD = torch.ops.aten.constant_pad_nd.default
_PERMUTE = torch.ops.aten.permute.default
_QUANTIZE_MX = torch.ops.quantized_ops.quantize_mx.default
# The norms of one result over trailing dims, which a slice of other dims
# lifts over (``_lift_operands``).
_ROW_NORMS = frozenset(
    {torch.ops.aten.layer_norm.default, torch.ops.aten.rms_norm.default}
)

# The shape ops that name their output shape outright.
_VIEW_OPS = (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
# The shape ops that regroup dims, each a view of its output shape.
_REGROUPING_OPS = _VIEW_OPS + (
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
)

_RESHAPE = torch.ops.aten.reshape.default


class NormalizationError(RuntimeError):
    """Raised when a fused child cannot use one iteration space.

    Attributes:
        node: The node the refusal blames, or ``None``.
        lifted: How many moves ``normalize_group`` lifted to the group's
            inputs before it refused (``_lift_moves``).
        copyable: Whether a move it did not lift would lift through copies
            (``_lifts_through_copies``).
    """

    def __init__(self, message: str, *, node: Optional[fx.Node] = None) -> None:
        if node is not None:
            message = (
                f"{message} [node={node.name}, op={node.op}, "
                f"target={node.target!r}]"
            )
        super().__init__(message)
        self.node = node
        self.lifted = 0
        self.copyable = False


def _keeps_input_shape(item: fx.Node) -> bool:
    """Whether ``item``, a ``getitem`` of a multi-output op, is the op's
    data result: the same shape as the op's input, element for element (a
    quantize's codes), not a value per block (its scales)."""
    source = item.args[0]
    data = source.args[0] if source.args else None
    return (
        isinstance(data, fx.Node)
        and hasattr(item, "shape")
        and tuple(item.shape) == tuple(data.shape)
    )


def _replay(node: fx.Node, value: AddressMap) -> AddressMap:
    """``value`` read through the shape op ``node``.

    A transpose or permute reorders dims, an expand broadcasts, and any other
    op (view, reshape, squeeze, unsqueeze, size-1 select) regroups digits.

    Raises:
        NormalizationError: If the map cannot take the op.
    """
    target = node.target
    try:
        if target is torch.ops.aten.permute.default:
            return value.permute(node.args[1])
        if target is torch.ops.aten.expand.default:
            return value.expand(node.shape)
        return value.reshape(node.shape)
    except ValueError as exc:
        raise NormalizationError("Unsupported shape no-op", node=node) from exc


def _boundary_shape(value: AddressMap, shape: Shape, node: fx.Node) -> Shape:
    """The iteration ``shape`` with each dim ``value`` broadcasts set to 1.

    That is the input's shape at the group boundary: ``value`` regrouped to
    ``shape`` must read it row-major, broadcast to ``shape``.

    Raises:
        NormalizationError: Blaming ``node``, if ``value`` reads otherwise.
    """
    try:
        value = value.reshape(shape)
    except ValueError as exc:
        raise NormalizationError(
            f"Address map of shape {value.shape} cannot be regrouped into "
            f"{tuple(shape)}",
            node=node,
        ) from exc
    boundary = tuple(
        1 if all(stride == 0 for _, stride in digits) else extent
        for digits, extent in zip(value.dims, shape)
    )
    if value != AddressMap.arange(boundary).expand(shape):
        raise NormalizationError(
            "The input is not read in row-major order, broadcast to the "
            "iteration shape",
            node=node,
        )
    return boundary


def _common_refinement(shape: Shape, maps: Sequence[AddressMap]) -> Shape:
    """The coarsest refinement of ``shape`` in which each of ``maps``,
    regrouped to it, reads every dim as one digit.

    Regrouped to ``shape``, a map may read a dim as several digits: a group
    norm's mean ``[N, G]``, read at ``[N, C, H, W]``, reads C as G steps of one
    each repeated C / G times.  Each place two digits of a dim meet cuts it,
    after as many elements as the digits inside hold.  The dim splits at every
    cut of every map, so ``[N, C, H, W]`` becomes ``[N, G, C / G, H, W]``,
    where the mean and a per-channel weight are plain broadcasts.  A dim whose
    cuts do not nest (neither count divides the other) stays whole, and a map
    that does not regroup to ``shape`` cuts nothing: ``_boundary_shape``
    refuses those maps.
    """
    cuts = [set() for _ in shape]
    for value in maps:
        try:
            value = value.reshape(shape)
        except ValueError:
            continue
        for dim_cuts, digits in zip(cuts, value.dims):
            inner = 1
            for radix, _ in reversed(digits[1:]):
                inner *= radix
                dim_cuts.add(inner)
    refined = []
    for extent, dim_cuts in zip(shape, cuts):
        bounds = [1, *sorted(dim_cuts), extent]
        if any(outer % inner for inner, outer in zip(bounds, bounds[1:])):
            refined.append(extent)
            continue
        refined += reversed(
            [outer // inner for inner, outer in zip(bounds, bounds[1:])]
        )
    return tuple(refined)


def _input_maps(
    placeholders: Sequence[fx.Node],
    ends: Sequence[fx.Node],
    orders: Dict[fx.Node, Tuple[int, ...]],
) -> list:
    """The address map of each input at each end of an anchorless group that
    reads it, the end's dims in loop order (``orders``), as ``_boundaries``
    checks them.  An input with no map at an end (an op on its way has none)
    gives none there; ``_boundaries`` refuses it if it checks it."""
    maps = []
    for placeholder in placeholders:
        for end in ends:
            try:
                seen = _propagate(placeholder, end, None)
            except NormalizationError:
                continue
            if seen is not None:
                maps.append(
                    seen.permute(orders[end]) if end in orders else seen
                )
    return maps


def _flat_digits(value: AddressMap) -> list:
    """Each digit of ``value`` longer than one, as ``(radix, weight,
    stride)``: ``weight`` is the digit's weight in the row-major flat index
    of ``value``'s positions, ``stride`` its weight in the address."""
    digits = []
    weight = 1
    for dim in reversed(value.dims):
        for radix, stride in reversed(dim):
            if radix > 1:
                digits.append((radix, weight, stride))
            weight *= radix
    return digits


def _compose(
    value: AddressMap, table: Sequence[Tuple[int, int, int]]
) -> AddressMap:
    """``value`` with each address it reads sent through ``table``.

    ``table`` holds ``(radix, weight, stride)`` entries, each sending the
    ``radix`` values of the address digit of weight ``weight`` to that
    many steps of ``stride``.  A digit of ``value`` is cut where the
    entries it spans meet; a zero-stride digit stays one.

    Raises:
        ValueError: If a digit of ``value`` reads an address no entry
            sends, or crosses an entry at no multiple of its radix.
    """
    dims = []
    for dim in value.dims:
        digits = []
        for radix, stride in dim:
            if radix == 1 or stride == 0:
                digits.append((radix, stride))
                continue
            inner = []
            at, left = stride, radix
            while left > 1:
                entry = next(
                    (
                        (r, w, s)
                        for r, w, s in table
                        if w <= at < w * r and at % w == 0
                    ),
                    None,
                )
                if entry is None:
                    raise ValueError(f"no entry sends address {at}")
                entry_radix, weight, entry_stride = entry
                offset = at // weight
                span = entry_radix // offset
                if entry_radix % offset or (left > span and left % span):
                    raise ValueError(f"a digit crosses an entry at {at}")
                taken = min(left, span)
                inner.append((taken, entry_stride * offset))
                at *= taken
                left //= taken
            digits.extend(reversed(inner))
        dims.append(tuple(digits))
    return AddressMap(tuple(dims))


def _inverse(value: AddressMap) -> Optional[list]:
    """The table (``_compose``) sending each address ``value`` reads back
    to its flat position, or ``None`` when ``value`` reads an address at
    more than one position (a zero-stride digit)."""
    digits = _flat_digits(value)
    if any(stride == 0 for _, _, stride in digits):
        return None
    return [(radix, stride, weight) for radix, weight, stride in digits]


def _dim_order(value: AddressMap) -> Optional[Tuple[int, ...]]:
    """The order of ``value``'s dims, largest stride first, that reads it
    in address order: each dim that moves must be one digit.  A dim of one
    position or read at stride 0 keeps its place.  ``None`` when a dim
    that moves is several digits."""
    movable = [
        d
        for d, digits in enumerate(value.dims)
        if any(radix > 1 and stride != 0 for radix, stride in digits)
    ]
    ranked = sorted(
        movable, key=lambda d: -max(stride for _, stride in value.dims[d])
    )
    order = list(range(len(value.dims)))
    for position, dim in zip(movable, ranked):
        if position != dim and len(value.dims[dim]) != 1:
            return None
        order[position] = dim
    return tuple(order)


def _reading(
    value: AddressMap, shape: Shape, node: fx.Node
) -> Tuple[Shape, Optional[Tuple[int, ...]]]:
    """How an input reaching a stream as ``value`` is read: its boundary
    shape and the order of the stream's dims it is read in.

    In loop order (``None``) when ``value`` reads it row-major regrouped to
    the stream's ``shape`` (``_boundary_shape``).  Otherwise in its own
    order: ``value``'s dims, split as the coarsest shape that refines both
    its shape and ``shape`` (``_split_sizes``) where the split cuts none of
    its digits, put in address order (``_dim_order``), must read it
    row-major, and the boundary shape is stated in that order and split.

    Raises:
        NormalizationError: Blaming ``node``, if neither reads it.
    """
    try:
        return _boundary_shape(value, shape, node), None
    except NormalizationError:
        parts = _split_sizes(value.shape, shape)
        try:
            if parts is not None:
                value = value.reshape([s for part in parts for s in part])
        except ValueError:
            pass  # A digit the split cuts: the dims stay whole.
        order = _dim_order(value)
        if order is None:
            raise
        if order == tuple(range(len(order))):
            # Row-major in the split, broadcast along a dim the split makes
            # (a table per head position, read beside heads ``h * d``), or
            # at a stream's own shape (``v`` per head beside the state
            # ``k^T v``): the input as traced.
            if value.shape == tuple(shape):
                raise
            _boundary_shape(value, value.shape, node)
            return tuple(node.shape), order
    own = value.permute(order)
    return _boundary_shape(own, own.shape, node), order


def _loop_maps(
    anchor: Optional[fx.Node],
    ends: Sequence[fx.Node],
    placeholders: Sequence[fx.Node],
    iteration_shape: Shape,
) -> Dict[fx.Node, AddressMap]:
    """Each stream end's loop map: the loop position each of its positions
    is computed at.

    With a strong ``anchor`` it is the anchor's address map at the end;
    without one, the identity for the widest end.  An end with no such
    map takes one through an input it reads bijectively, as an end whose
    map is known does: that end's input map inverted, then its loop map.
    An end reading a part of the anchor's output (``_reads_a_part``) has
    the anchor's map at it, over that part; any other end that runs at
    another shape than ``iteration_shape`` (``_stream_shape``) has none.
    """
    maps = {}
    if anchor is not None:
        for end in ends:
            stream = _propagate(anchor, end, anchor)
            if stream is not None and _reads_a_part(stream, iteration_shape):
                maps[end] = stream
    runs = [
        end
        for end in ends
        if end not in maps
        and _stream_shape(end, anchor, iteration_shape) == iteration_shape
    ]
    # A table, read by value, or a scalar links no positions.
    tables = set()
    for node in ends[0].graph.nodes:
        tables |= quant_param_arg_nodes(node)
    placeholders = [
        p for p in placeholders if p not in tables and math.prod(p.shape) > 1
    ]
    if anchor is None:
        widest = _anchor_value(None, ends, broadcast=False)
        maps[widest] = AddressMap.arange(widest.shape)
    else:
        for end in runs:
            stream = _propagate(anchor, end, anchor)
            if stream is not None and not _reads_a_part(
                stream, iteration_shape
            ):
                maps[end] = stream
    reads = {
        end: {p: _propagate(p, end, anchor) for p in placeholders}
        for end in runs
    }
    linked = True
    while linked:
        linked = False
        for end in runs:
            if end in maps:
                continue
            loop_map = _linked_map(end, maps, reads)
            if loop_map is not None:
                maps[end] = loop_map
                linked = True
    return maps


def _linked_map(
    end: fx.Node,
    maps: Dict[fx.Node, AddressMap],
    reads: Dict[fx.Node, Dict[fx.Node, Optional[AddressMap]]],
) -> Optional[AddressMap]:
    """``end``'s loop map through an input it and an end of ``maps`` both
    read bijectively (``_loop_maps``), or ``None`` when no input links
    them.

    Args:
        end: The stream end.
        maps: Each end whose loop map is known -> that map.
        reads: Each end -> each input's address map at it, ``None`` for an
            input it does not read.
    """
    for known, loop_map in maps.items():
        if known not in reads:
            continue
        for placeholder, seen in reads[end].items():
            known_seen = reads[known].get(placeholder)
            if seen is None or known_seen is None:
                continue
            inverse = _inverse(known_seen)
            if inverse is None:
                continue
            try:
                to_known = _compose(seen, inverse)
                found = _compose(to_known, _flat_digits(loop_map))
            except ValueError:
                continue
            if _inverse(found) is not None:
                return found
    return None


def _end_orders(
    anchor: Optional[fx.Node],
    ends: Sequence[fx.Node],
    placeholders: Sequence[fx.Node],
    iteration_shape: Shape,
) -> Dict[fx.Node, Tuple[int, ...]]:
    """Each stream end whose dims run in another order than the loop's ->
    that order: its loop map (``_loop_maps``), its dims put in it
    (``_dim_order``), reads the iteration shape in order, or, at an end
    reading a part of the anchor's output, that part in address order.  An
    end the loop reads in order, or in no order, is left out; a group with
    no permute that moves elements has none."""
    graph = ends[0].graph
    if not any(
        is_reshape_op(node)
        and moved_dims(
            permutation(node, len(node.args[0].shape)), node.args[0].shape
        )
        for node in graph.nodes
    ):
        return {}
    orders = {}
    for end, loop_map in _loop_maps(
        anchor, ends, placeholders, iteration_shape
    ).items():
        order = _dim_order(loop_map)
        if order is None or order == tuple(range(len(order))):
            continue
        if anchor is not None and _reads_a_part(loop_map, iteration_shape):
            strides = [
                stride
                for digits in loop_map.permute(order).dims
                for radix, stride in digits
                if radix > 1
            ]
            if all(a > b for a, b in zip(strides, strides[1:])):
                orders[end] = order
            continue
        try:
            boundary = _boundary_shape(
                loop_map.permute(order), iteration_shape, end
            )
        except NormalizationError:
            continue
        if boundary == tuple(iteration_shape):
            orders[end] = order
    return orders


def _narrowed(window: fx.Node, value: AddressMap) -> AddressMap:
    """``value`` read through the unit-step slice ``window``.

    Raises:
        NormalizationError: If the slice cuts a digit of ``value``.
    """
    rank = len(value.dims)
    dim = get_arg_value(window, 1, "dim", 0) % rank
    start = window_start(window, value.shape[dim])
    try:
        return value.narrow(dim, start, window.shape[dim])
    except ValueError as exc:
        raise NormalizationError(
            "A slice of the anchor's output cuts a digit", node=window
        ) from exc


def _joined(
    cat: fx.Node, pieces: Sequence[Optional[AddressMap]]
) -> Optional[AddressMap]:
    """The anchor stream of ``cat`` whose pieces read the anchor's output
    through ``pieces``: when each piece reads a run along the cat's dim of
    one stream, all alike but for the run's length, the cat reads the runs
    joined, one stream over the whole dim (a rotary's two rotated halves).
    ``None``, a new stream, otherwise."""
    if any(piece is None for piece in pieces):
        return None
    dim = get_arg_value(cat, 1, "dim", 0) % len(cat.shape)
    first = pieces[0].dims
    outer_strides, radix = set(), 0
    for piece in pieces:
        dims = piece.dims
        if len(dims) != len(first) or dims[:dim] + dims[dim + 1 :] != (
            first[:dim] + first[dim + 1 :]
        ):
            return None
        (outer_radix, outer_stride), *inner = dims[dim]
        if tuple(inner) != first[dim][1:]:
            return None
        outer_strides.add(outer_stride)
        radix += outer_radix
    if len(outer_strides) != 1 or 0 in outer_strides:
        return None
    joined = list(first)
    joined[dim] = ((radix, outer_strides.pop()), *first[dim][1:])
    return AddressMap(tuple(joined))


def _reads_a_part(stream: AddressMap, iteration_shape: Shape) -> bool:
    """Whether the anchor stream ``stream`` reads a part of the anchor's
    output, each position one element of it: fewer elements than the
    iteration shape holds, none read twice.  A slice of the anchor's output
    (the halves of stacked linears) gives one."""
    elements = math.prod(stream.shape)
    broadcast = any(
        stride == 0 and radix > 1
        for digits in stream.dims
        for radix, stride in digits
    )
    return elements < math.prod(iteration_shape) and not broadcast


def _propagate(
    seed: fx.Node, output: fx.Node, anchor: Optional[fx.Node]
) -> Optional[AddressMap]:
    """``seed``'s address map at ``output``, or ``None`` if it is not read.

    Maps stop at ``anchor`` unless it is ``seed``, so only the tail is
    followed.

    Raises:
        NormalizationError: If an op on the way has no map, or one input
            reaches an elementwise op through two different maps.
    """
    # The nodes ``output`` reads, without looking past the anchor.
    tail = set()
    stack = [output]
    while stack:
        node = stack.pop()
        if node not in tail:
            tail.add(node)
            if node is not anchor:
                stack.extend(node.all_input_nodes)

    env: Dict[fx.Node, Optional[AddressMap]] = {}
    for node in seed.graph.nodes:
        if node is seed:
            env[node] = AddressMap.arange(seed.shape)
        elif (
            node not in tail
            or node.op in ("placeholder", "get_attr")
            or node is anchor
        ):
            env[node] = None
        elif (
            is_aliasing_op(node)
            or is_reshape_op(node)
            or node.target is torch.ops.aten.expand.default
        ):
            source = env[node.all_input_nodes[0]]
            env[node] = None if source is None else _replay(node, source)
        elif node.target is operator.getitem:
            # A data result reads what the op read; a value per block or
            # per row starts a new stream, as a reduction does.
            source = env[node.args[0]]
            env[node] = source if _keeps_input_shape(node) else None
        elif is_window(node) and window_step(node) == 1 and seed is anchor:
            # A part of the anchor's output: its stream goes on, over the
            # run the slice keeps (``_reads_a_part``).
            source = env[node.args[0]]
            env[node] = None if source is None else _narrowed(node, source)
        elif node.target is _CAT and seed is anchor:
            env[node] = _joined(node, [env[p] for p in node.args[0]])
        elif (
            is_reduction(node)
            or is_pooling(node)
            or node.target in (_SLICE, _CAT, _PAD)
        ):
            # Each starts a new stream: the iteration shape with its reduced
            # dims set to 1, the windows a pool reads, or a part of an input, or
            # an input padded, along a dim the child keeps whole.
            env[node] = None
        elif is_nop(node) or node.target in _PASS_THROUGH_OPS:
            env[node] = env.get(node.args[0])
        elif is_elementwise_op(node):
            try:
                maps = {
                    env[arg].expand(node.shape)
                    for arg in node.all_input_nodes
                    if env[arg] is not None
                }
            except ValueError as exc:
                raise NormalizationError(
                    "An address map cannot broadcast to the op's shape",
                    node=node,
                ) from exc
            if len(maps) > 1:
                raise NormalizationError(
                    "One external input reaches the same pointwise "
                    "operation through incompatible index mappings",
                    node=node,
                )
            env[node] = maps.pop() if maps else None
        else:
            raise NormalizationError(
                "Cannot propagate address map through node", node=node
            )
        if node is output:
            return env[node]


def _keeps_elements_in_place(user: fx.Node) -> bool:
    """Whether ``user`` reads its input position by position, so it may
    read a relayout the child keeps: the graph's output, an elementwise op,
    a quantize or a cast."""
    return (
        user.op == "output"
        or is_elementwise_op(user)
        or user.target in QUANTIZE_FAMILY_OPS
        or user.target in CAST_OPS
    )


def _strip_output_relayout(
    value: fx.Node,
) -> Tuple[fx.Node, Tuple[fx.Node, ...]]:
    """Peel a trailing relayout chain off ``value``.

    The chain's last op may also be read by ops that keep its elements in
    place (``_keeps_elements_in_place``); every op under it has one user.
    Returns the core and the chain, output-first, but only when the chain
    holds a transpose or permute, which no parent view can express;
    otherwise ``(value, ())``.
    """
    chain = []
    node = value
    while (
        (is_reshape_op(node) or is_aliasing_op(node))
        and node.all_input_nodes
        and (
            len(node.users) == 1
            or (
                node is value
                and all(_keeps_elements_in_place(u) for u in node.users)
            )
        )
    ):
        chain.append(node)
        node = node.all_input_nodes[0]
    if not any(is_reshape_op(n) for n in chain):
        return value, ()
    return node, tuple(chain)


def _arg_shapes(node: fx.Node) -> list:
    """The shape of each node argument of ``node``, in argument order."""
    shapes = []
    fx.map_arg(node.args, lambda a: shapes.append(getattr(a, "shape", None)))
    return shapes


def _moves_nothing(node: fx.Node) -> bool:
    """Whether ``node``, not a view or reshape, moves no element as traced.

    E.g. a shape-keeping nop or a transpose of size-1 dims.
    """
    source = node.args[0] if node.args else None
    if not isinstance(source, fx.Node) or node.target in _VIEW_OPS:
        return False
    if is_reshape_op(node):
        moved = _replay(node, AddressMap.arange(source.shape))
        return moved == AddressMap.arange(node.shape)
    return is_nop(node) and tuple(node.shape) == tuple(source.shape)


def _argument_position(node, name):
    """The position of ``node``'s argument ``name`` in its op's schema;
    ``None`` when the schema takes none."""
    arguments = getattr(node.target, "_schema", None)
    arguments = [] if arguments is None else arguments.arguments
    for position, argument in enumerate(arguments):
        if argument.name == name:
            return position
    return None


def _moved_dim(
    dim: int,
    old_shape: Shape,
    new_shape: Shape,
    block_size: Optional[int] = None,
) -> Optional[int]:
    """Which dim of ``new_shape`` holds what ``dim`` of ``old_shape`` holds?

    Both shapes order the same elements row-major.  The match has the same
    extent and as many elements after it or, given ``block_size``, keeps the
    same blocks whole; it counts from the same end as ``dim``.  ``None``
    when no dim of ``new_shape`` does.
    """
    old_dim = dim % len(old_shape)
    after = math.prod(old_shape[old_dim + 1 :])
    for new_dim in reversed(range(len(new_shape))):
        if block_size is None:
            holds = (
                new_shape[new_dim] == old_shape[old_dim]
                and math.prod(new_shape[new_dim + 1 :]) == after
            )
        else:
            holds = reshape_preserves_full_blocks(
                old_shape, old_dim, new_shape, new_dim, block_size
            )
        if holds:
            return new_dim if dim >= 0 else new_dim - len(new_shape)
    return None


def _same_broadcast(old_in, old_out, new_in, new_out) -> bool:
    """Whether two broadcasts read the same elements in row-major order.

    Compares ``old_in`` -> ``old_out`` with ``new_in`` -> ``new_out``.
    """
    try:
        old = AddressMap.arange(old_in).expand(old_out).reshape(new_out)
        return old == AddressMap.arange(new_in).expand(new_out)
    except ValueError:
        return False


def _operands_broadcast_as_traced(
    old_shapes: Sequence[Shape],
    new_shapes: Sequence[Shape],
    old_out: Shape,
) -> bool:
    """Do the operands, at ``new_shapes``, still broadcast together onto
    the elements each read as traced (``old_shapes`` onto ``old_out``)?"""
    pairs = [
        (old, new)
        for old, new in zip(old_shapes, new_shapes)
        if new is not None
    ]
    try:
        new_out = torch.broadcast_shapes(*(new for _, new in pairs))
    except RuntimeError:
        return False
    return all(
        _same_broadcast(old, old_out, new, new_out) for old, new in pairs
    )


def _restate(
    node: fx.Node, old_shapes: Sequence[Shape], old_out: Shape
) -> bool:
    """Can ``node`` act on its traced elements at its node arguments' new
    shapes?  If so, restate it for them.

    Each argument still holds its traced elements row-major.  A named dim
    moves to its counterpart (``_moved_dim``), the same one in every piece
    of a cat, whose pieces agree on every other dim; a norm's normalized shape
    becomes the shortest suffix with as many elements, kept as traced if the
    norm is affine; a blocked (de)quantize must keep the dims its scale spans,
    and an outlier quantize its last two (the CSR rows); an expand, an
    elementwise op and a broadcast (de)quantize need each operand to
    broadcast onto its traced elements.  ``False``, the op untouched, when
    the new shapes give it no such statement, as for a reduction over a dim
    a merge of dims took in, or a pool, which names no dims.

    Args:
        old_shapes: The traced shapes of its node arguments, in order.
        old_out: Its traced output shape.
    """
    target = node.target
    if target in _VIEW_OPS or target is operator.getitem:
        # A view names its shape; a pick takes its op's result as it is.
        return True
    args = list(node.args)
    kwargs = dict(node.kwargs)
    new_shapes = _arg_shapes(node)
    old_in, new_in = tuple(old_shapes[0]), tuple(new_shapes[0])
    if is_global_pool(node):
        # Its output size names no dim; its spatial dims count from the
        # end, so it acts on the same elements while they keep their place.
        return new_in[-3:] == old_in[-3:]
    if is_reduction(node):
        dims = reduction_dims_as_written(node)
        moved = [_moved_dim(d, old_in, new_in) for d in dims]
        if None in moved:
            return False
        # The dim argument, by its schema position: ``topk`` takes ``k``
        # ahead of it.
        position = _argument_position(node, "dim")
        if (
            position is not None
            and position < len(args)
            and not isinstance(args[position], bool)
        ):
            many = isinstance(args[position], (list, tuple))
            args[position] = moved if many else moved[0]
        elif "dim" in kwargs and kwargs["dim"] is not None:
            # ``topk`` takes one dim.
            kwargs["dim"] = moved[0] if is_top_k(node) else moved
        elif is_top_k(node):
            # Its dim left out, the last: named, as it may have moved.
            kwargs["dim"] = moved[0]
        node.args, node.kwargs = tuple(args), kwargs
        return True
    if target in (_SLICE, _CAT):
        # The dim a slice cuts or a cat joins keeps its extent and what
        # follows it, at one dim of every piece of a cat, and the pieces
        # agree on every other dim.
        written = get_arg_value(node, 1, "dim", 0)
        pieces = len(args[0]) if target is _CAT else 1
        dims = {
            _moved_dim(written, tuple(old), tuple(new))
            for old, new in zip(old_shapes[:pieces], new_shapes[:pieces])
        }
        if len(dims) != 1 or None in dims:
            return False
        (dim,) = dims
        others = {
            tuple(new[: dim % len(new)]) + tuple(new[dim % len(new) + 1 :])
            for new in new_shapes[:pieces]
        }
        if len(others) != 1:
            return False
        args[1:2] = [dim]
    elif target is torch.ops.aten.permute.default:
        # A permute that swaps two dims swaps their counterparts.
        rank = len(old_in)
        swapped = [d for d, p in enumerate(args[1]) if p % rank != d]
        if len(swapped) != 2:
            return False
        dims = [_moved_dim(d, old_in, new_in) for d in swapped]
        if None in dims:
            return False
        order = list(range(len(new_in)))
        order[dims[0]], order[dims[1]] = order[dims[1]], order[dims[0]]
        args[1] = order
    elif target in SOFTMAX_OPS:
        args[1] = _moved_dim(args[1], old_in, new_in)
        if args[1] is None:
            return False
    elif target in NORM_OPS:
        size = math.prod(args[1])
        suffixes = (new_in[k:] for k in reversed(range(len(new_in))))
        restated = next((s for s in suffixes if math.prod(s) == size), None)
        affine = any(isinstance(a, fx.Node) for a in args[2:4])
        if restated is None or (affine and restated != tuple(args[1])):
            return False
        args[1] = list(restated)
    elif target is torch.ops.aten.expand.default:
        lead = (1,) * max(len(new_in) - len(old_out), 0)
        args[1] = list(lead + tuple(old_out))
        if not _same_broadcast(old_in, old_out, new_in, args[1]):
            return False
    elif target in DYNAMIC_QUANTIZE_OPS:
        outlier = torch.ops.quantized_ops.quantize_mx_outlier.default
        if target is outlier and old_in[-2:] != new_in[-2:]:
            # The CSR rows change.
            return False
        axes = [_moved_dim(a, old_in, new_in, args[3]) for a in args[2]]
        if None in axes:
            return False
        args[2] = axes
    elif target in CALIBRATED_QDQ_OPS and len(args) > 4 and args[4] is not None:
        # A blocked scale is expanded to the input dim by dim, so it keeps
        # the dims it spans.
        span = max(len(q.shape) for q in args[1:3] if isinstance(q, fx.Node))
        if len(new_in) < span or old_in[-span:] != new_in[-span:]:
            return False
        axes = [_moved_dim(a, old_in, new_in, args[4]) for a in args[3] or ()]
        if None in axes:
            return False
        args[3] = axes
    elif is_elementwise_op(node) or target in CAST_OPS:
        # A (de)quantize broadcasts its input, scale and zero point; the
        # quantization tables after them are read whole.
        count = len(new_shapes)
        if target in CALIBRATED_QDQ_OPS:
            count = sum(isinstance(a, fx.Node) for a in args[:3])
        if not _operands_broadcast_as_traced(
            old_shapes[:count], new_shapes[:count], old_out
        ):
            return False
    else:
        return False
    node.args = tuple(args)
    return True


def _read_at_traced_shapes(
    child: fx.GraphModule, node: fx.Node, traced_shapes: Sequence[Shape]
) -> None:
    """Have ``node`` read each node argument that changed shape through a
    reshape to its traced shape, so it runs as traced.

    Every value of the rewritten child holds its traced elements row-major,
    so the reshape restores the traced value; a reshape, not a view, since
    the argument may be an expand no strides regroup.  Readers of one
    argument at one shape share a reshape.

    Args:
        traced_shapes: The traced shape of each node argument, in order.
    """
    position = iter(range(len(traced_shapes)))

    def as_traced(arg):
        traced = traced_shapes[next(position)]
        shape = getattr(arg, "shape", None)
        if (
            traced is None
            or not isinstance(shape, torch.Size)
            or tuple(shape) == tuple(traced)
        ):
            return arg
        for user in arg.users:
            if user.target is _RESHAPE and user.args[1] == list(traced):
                return user
        with child.graph.inserting_before(node):
            reshape = child.graph.call_function(_RESHAPE, (arg, list(traced)))
        propagate_shape(reshape, child)
        return reshape

    node.args = fx.map_arg(node.args, as_traced)


def _views_sliced(child: fx.GraphModule, anchor: Optional[fx.Node]) -> set:
    """The views of the anchor's output that a slice cuts along a dim only
    they make: the stacked linears' block view ``[..., blocks, 2 * g]``,
    whose halves are slices of its last dim.  Moved out, they would leave
    the slice no dim to cut, so they stay in the child with it."""
    kept = set()
    if anchor is None:
        return kept
    for node in child.graph.nodes:
        if not is_window(node):
            continue
        chain, source = [], node.args[0]
        while is_aliasing_op(source):
            chain.append(source)
            source = source.all_input_nodes[0]
        if not chain or anchor not in ancestors(source) | {source}:
            continue
        dim = get_arg_value(node, 1, "dim", 0)
        if _moved_dim(dim, tuple(node.args[0].shape), source.shape) is None:
            kept |= set(chain)
    return kept


def _rewrite_child(
    child: fx.GraphModule,
    anchor: Optional[fx.Node],
    relayout: Tuple[fx.Node, ...],
    inputs: Dict[fx.Node, object],
) -> None:
    """Move the tail's shape nops out of ``child`` to the boundary views.

    A value that changes shape keeps its traced elements row-major, so only
    ops whose input shapes change are touched: a view or reshape is kept, an
    op that moved no element as traced is dropped, an output relayout reads
    the core through a view to its traced shape, and any other op is
    restated (``_restate``) or, when it cannot be, runs at its traced
    shapes, reading its changed operands through reshapes
    (``_read_at_traced_shapes``), which ``assign_axes`` maps onto the loop
    space.

    Args:
        anchor: The strong anchor, or ``None`` in an anchorless group.
        relayout: The output relayout kept inside the child.
        inputs: The value each placeholder takes.

    Raises:
        NormalizationError: If a restated op fails to run on its operands.
    """
    # Keep the anchor's operand prelude, the output relayout and the views
    # a slice of the anchor's output cuts.
    keep = ancestors(anchor) | set(relayout) | _views_sliced(child, anchor)
    removable = [
        node
        for node in child.graph.nodes
        if is_aliasing_op(node) and node not in keep
    ]
    traced = {
        node: (_arg_shapes(node), getattr(node, "shape", None))
        for node in child.graph.nodes
        if node.op == "call_function"
    }
    identities = {node for node in traced if _moves_nothing(node)}

    for node in removable:
        node.replace_all_uses_with(node.all_input_nodes[0])
        child.graph.erase_node(node)

    for placeholder, value in inputs.items():
        set_node_value(placeholder, value)
    for node in list(child.graph.nodes):
        if node not in traced or _arg_shapes(node) == traced[node][0]:
            continue
        arg_shapes, shape = traced[node]
        if node in identities:
            node.replace_all_uses_with(node.args[0])
            child.graph.erase_node(node)
            continue
        if node in relayout and node.target not in _VIEW_OPS:
            source = node.args[0]
            # A reshape, not a view: the source may be a permuted value,
            # not contiguous.
            with child.graph.inserting_before(node):
                view = child.graph.call_function(
                    torch.ops.aten.reshape.default,
                    (source, list(arg_shapes[0])),
                )
            propagate_shape(view, child)
            node.replace_input_with(source, view)
        elif not _restate(node, arg_shapes, shape):
            _read_at_traced_shapes(child, node, arg_shapes)
        try:
            propagate_shape(node, child)
        except (RuntimeError, IndexError) as exc:
            raise NormalizationError(
                "The op cannot run on its restated inputs", node=node
            ) from exc


def _check_mx_restore(
    value: fx.Node, internal: Sequence[Shape], external: Sequence[Shape]
) -> None:
    """Reject a ``quantize_mx`` output restore that breaks a block.

    The op must quantize along one axis, and the restore, a row-major view
    from ``internal`` to ``external`` shapes, must keep every block of the
    data output (the last) whole along some dim (``_moved_dim``): dims of
    one element the internal shape holds after the axis drop out.

    Raises:
        NormalizationError: If the restore breaks the blocks.
    """
    axes, block_size = value.args[2:4]
    data_internal, data_external = tuple(internal[-1]), tuple(external[-1])
    if (
        len(axes) != 1
        or _moved_dim(axes[0], data_internal, data_external, block_size) is None
    ):
        raise NormalizationError(
            "MX output restore would regroup non-unit dimensions and change "
            "quantization block semantics",
            node=value,
        )


def _stream_reads(end: fx.Node) -> set:
    """``end`` and the nodes it reads, short of what a ``cat`` reads: a cat
    starts a new stream (``_propagate``), so the slices of the anchor's
    output its pieces read are parts of those pieces, not of the stream
    behind the cat (a rotary's halves, joined again as ``cat(-x2, x1)``)."""
    seen, stack = set(), [end]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.target is not _CAT:
            stack.extend(node.all_input_nodes)
    return seen


def _stream_shape(
    end: fx.Node, anchor: Optional[fx.Node], iteration_shape: Shape
) -> Shape:
    """The shape the stream ending at ``end`` runs at once the shape ops
    move out: its own for a stream a matrix op anchor's (a conv's, a
    linear's, a matmul's) result does not reach, whatever its shape; that
    of the slices of the anchor's output it reads (their views stay,
    ``_views_sliced``, and every op behind keeps the slice's shape); else
    the iteration shape.  Which such streams a kernel builds, and on which
    tiles, is the backend planner's to say.

    Raises:
        NormalizationError: If it reads slices of the anchor's output of
            different shapes.
    """
    if anchor is None:
        return iteration_shape
    if is_gemm_op(anchor) and anchor not in ancestors(end) | {end}:
        return tuple(end.shape)
    windows = [
        node
        for node in _stream_reads(end)
        if (
            is_window(node)
            and window_step(node) == 1
            and anchor in ancestors(node)
        )
    ]
    # A window of a window (a slice of a stacked linear's part) runs at the
    # inner one's shape: the outer is a view on its path.
    shapes = {
        tuple(node.shape)
        for node in windows
        if not any(node in ancestors(other) for other in windows)
    }
    if not shapes:
        return iteration_shape
    if len(shapes) > 1:
        raise NormalizationError(
            "The stream reads parts of the anchor's output as "
            f"{sorted(shapes)}",
            node=end,
        )
    return shapes.pop()


def _boundaries(
    placeholder: fx.Node,
    anchor: Optional[fx.Node],
    ends: Sequence[fx.Node],
    iteration_shape: Shape,
    orders: Dict[fx.Node, Tuple[int, ...]],
) -> set:
    """How the streams ending at ``ends`` read input ``placeholder``, each
    as ``(boundary shape, order)`` (``_reading``): with the end's dims put
    in loop order (``orders``), each stream's shape (``_stream_shape``)
    with the dims the input broadcasts along set to 1, or the input's own
    dims in another order.

    Raises:
        NormalizationError: If a stream reads it in no such shape.
    """
    boundaries = set()
    for end in ends:
        seen = _propagate(placeholder, end, anchor)
        if seen is None:
            continue
        if end in orders:
            seen = seen.permute(orders[end])
        shape = _stream_shape(end, anchor, iteration_shape)
        boundaries.add(_reading(seen, shape, placeholder))
    return boundaries


def _input_shapes(
    placeholders: Sequence[fx.Node],
    anchor: Optional[fx.Node],
    ends: Sequence[fx.Node],
    iteration_shape: Shape,
    orders: Dict[fx.Node, Tuple[int, ...]],
) -> Dict[str, Tuple[Shape, Shape]]:
    """Each input the streams read -> its traced and boundary shape; an
    input read in its own dim order (``_reading``) has its boundary shape
    in that order.

    A quantization table (indexed by value), a scalar of at most the
    iteration rank, and an input no stream of the iteration shape reads
    pass whole.  So does an input only values downstream of a reduction
    read: as in Inductor, where a pointwise op after a reduction loads
    each input at its own index, it keeps its traced shape, which
    ``assign_axes`` lays along the reduced stream's loop.  An input a
    stream reads too takes the stream's boundary shape, and a value
    downstream of a reduction reads it through a reshape to its traced
    shape (``_rewrite_child``).

    Args:
        anchor: The strong anchor, or ``None`` in an anchorless group.
        ends: The values each stream of the iteration shape ends at.
        orders: Each end whose dims run in another order than the loop's
            -> that order (``_end_orders``).

    Raises:
        NormalizationError: If an anchor input is read by the tail at
            another shape or order, or an input has no boundary shape or
            readings one placeholder does not serve.
    """
    anchor_inputs = ancestors(anchor)
    quant_tables = set()
    for node in ends[0].graph.nodes:
        quant_tables |= quant_param_arg_nodes(node)
    shapes = {}
    for placeholder in placeholders:
        shape = placeholder.shape
        # An anchor input is checked even if it is a table or a scalar.
        scalar = math.prod(shape) == 1 and len(shape) <= len(iteration_shape)
        broadcasts = placeholder in quant_tables or scalar
        if broadcasts and placeholder not in anchor_inputs:
            continue
        boundaries = _boundaries(
            placeholder, anchor, ends, iteration_shape, orders
        )
        if not boundaries:
            continue
        if placeholder in anchor_inputs:
            # The anchor reads it as traced; the tail reads it at that
            # shape too (``_read_anchor_inputs_again`` gave a tail that
            # reads it at another its own placeholder).
            if boundaries != {(tuple(shape), None)}:
                raise NormalizationError(
                    "An anchor operand the tail reads at another shape kept "
                    "one placeholder",
                    node=placeholder,
                )
            continue
        # Streams that read the input row-major, in loop order or in its
        # own order unpermuted, load its elements in one order (the parent
        # only views it): one placeholder serves them all, at the boundary
        # of those in loop order; the others read it through their own ops
        # (``_rewrite_child``).
        in_loop_order = {b for b, order in boundaries if order is None}
        boundary_shapes = in_loop_order or {b for b, _ in boundaries}
        row_major = all(
            order is None or order == tuple(range(len(order)))
            for _, order in boundaries
        )
        if len(boundaries) > 1 and (len(boundary_shapes) > 1 or not row_major):
            raise NormalizationError(
                "Two streams read the input as "
                f"{sorted(boundaries, key=str)}",
                node=placeholder,
            )
        (boundary,) = boundary_shapes
        shapes[placeholder.name] = (shape, boundary)
    return shapes


def _read_anchor_inputs_again(
    child: fx.GraphModule,
    anchor: Optional[fx.Node],
    ends: Sequence[fx.Node],
    iteration_shape: Shape,
    orders: Dict[fx.Node, Tuple[int, ...]],
) -> list:
    """Give the tail a placeholder of its own for each anchor input it
    reads at another shape or order than the anchor does.

    The anchor's operand prelude reads its inputs as traced, while the tail
    reads them at their boundary shape: an input both read at two shapes is
    two reads, each with its own placeholder, so the parent passes it twice,
    once through the view to the boundary.

    Args:
        orders: Each end whose dims run in another order than the loop's
            -> that order (``_end_orders``).

    Returns:
        ``(new placeholder, original placeholder)`` per input read again.
    """
    prelude = ancestors(anchor)
    placeholders = [n for n in child.graph.nodes if n.op == "placeholder"]
    split = []
    for placeholder in placeholders:
        if placeholder not in prelude:
            continue
        boundaries = _boundaries(
            placeholder, anchor, ends, iteration_shape, orders
        )
        if not boundaries or boundaries == {(tuple(placeholder.shape), None)}:
            continue
        readers = [
            user
            for user in placeholder.users
            if user not in prelude and user is not anchor
        ]
        # Right behind the input: a tail op may come ahead of the prelude.
        with child.graph.inserting_after(placeholder):
            again = child.graph.placeholder(f"{placeholder.name}_tail")
        again.meta = dict(placeholder.meta)
        set_node_value(again, placeholder.value)
        for reader in readers:
            reader.replace_input_with(placeholder, again)
        split.append((again, placeholder))
    return split


def _output_shapes(
    internal_shapes: Sequence[Shape],
    external_shapes: Sequence[Shape],
    sources: Sequence[Optional[fx.Node]],
    traced_data: Dict[fx.Node, Shape],
) -> Tuple[Tuple[Shape, Shape], ...]:
    """Each returned tensor's shape as the rewritten child returns it, and
    as traced (the tensors of ``_returned_tensors``).

    Args:
        internal_shapes: Each tensor's shape in the rewritten child.
        external_shapes: Each tensor's traced shape.
        sources: The dynamic quantize each tensor is a result of, or
            ``None``.
        traced_data: Each dynamic quantize -> the traced shape of its input.

    Raises:
        NormalizationError: If a restore would change a tensor's element
            count or break the blocks of the quantize it is a result of.
    """
    shapes = []
    for internal, external, source in zip(
        internal_shapes, external_shapes, sources
    ):
        internal, external = tuple(internal), tuple(external)
        if math.prod(internal) != math.prod(external):
            raise NormalizationError(
                "Output restore would change element count: "
                f"internal={internal}, external={external}",
                node=source,
            )
        if source is not None:
            data = tuple(source.args[0].shape)
            if data != traced_data[source]:
                _check_mx_restore(source, [data], [traced_data[source]])
        shapes.append((internal, external))
    return tuple(shapes)


def strong_anchor(ops: Sequence[fx.Node]) -> Optional[fx.Node]:
    """Which op of a group's ``ops`` (in graph order) gives the group its
    iteration shape?  The first matrix op; without one, the first op that
    is no leading dequantize, when it is a norm (a K-major RMS norm too), a
    softmax or a pool.
    ``None`` when no op is such an anchor: a reduction, a pick, a slice, a
    cat, a quantize and any elementwise or shape op are not anchors.
    ``ops`` holds at least one op (a ``call_function`` node)."""
    anchor = None
    for op in ops:
        if op.op != "call_function":
            continue
        if is_gemm_op(op):
            anchor = op
            break
        if (
            anchor is None
            or anchor.target is torch.ops.quantized_ops.dequantize.default
        ):
            anchor = op
    if is_gemm_op(anchor) or anchor.target in NORM_OPS | SOFTMAX_OPS:
        return anchor
    if anchor.target in REGISTERED_NORM_OPS:
        return anchor
    if is_pooling(anchor):
        return anchor
    return None


def _strong_anchor(call_node: fx.Node) -> Optional[fx.Node]:
    """The strong anchor (``strong_anchor``) of the fused ``call_node``."""
    child = call_node.meta.get("submodule")
    if not isinstance(child, fx.GraphModule):
        return None
    return strong_anchor(list(child.graph.nodes))


def _largest_tensor_elements(node: fx.Node) -> int:
    """How many elements does the largest tensor ``node`` makes hold?  Its
    value's for one tensor; for a multi-output op, such as a quantize
    making scales and codes, its largest result's."""
    if isinstance(node.shape, torch.Size):
        return math.prod(node.shape)
    return max(math.prod(shape) for shape in node.shape if shape is not None)


def _streams(
    graph: fx.Graph, results: Sequence[fx.Node], anchor: Optional[fx.Node]
) -> Tuple[list, list, Tuple[fx.Node, ...]]:
    """Where each stream of the iteration shape ends, which results are
    downstream of a reduction, and the output relayouts the child keeps.

    A stream ends at each result's core (beneath a trailing relayout, and
    beneath the quantize a result is picked from) and at the input of each
    reduction, pool and pick of a value per block; the strong ``anchor``
    starts the iteration shape's stream even when it is a pool.  A value
    computed from reduced values and inputs no wider than them (a
    quantization table, read whole, at any size) is reduced, unless it is
    wider than every reduced value it reads: it spreads them back over the
    iteration shape, and ends a stream of it (Inductor's pointwise node
    of ``numel * rnumel`` after a reduction).

    Returns:
        ``(ends, reduced, relayout)``.
    """
    reduced = set()
    starts = []
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        per_block = node.target is operator.getitem and not (
            _keeps_input_shape(node)
        )
        windows = is_reduction(node) or is_pooling(node)
        if per_block and node.args[0].op != "call_function":
            raise NormalizationError(
                "A pick of a value per block whose op the group does not "
                "hold",
                node=node,
            )
        if (windows and node is not anchor) or per_block:
            reduced.add(node)
            starts.append(node.args[0].args[0] if per_block else node.args[0])
            continue
        inputs = node.all_input_nodes
        widest = max(
            (_largest_tensor_elements(a) for a in inputs if a in reduced),
            default=None,
        )
        spreads_back = (
            widest is not None and _largest_tensor_elements(node) > widest
        )
        if (
            widest is not None
            and not spreads_back
            and all(
                a in reduced
                or (
                    a.op in ("placeholder", "get_attr")
                    and (
                        a in quant_param_arg_nodes(node)
                        or _largest_tensor_elements(a) <= widest
                    )
                )
                for a in inputs
            )
        ):
            reduced.add(node)

    ends, relayout = [], []

    def add_end(value):
        core, chain = _strip_output_relayout(value)
        relayout.extend(n for n in chain if n not in relayout)
        if core not in ends and core not in reduced:
            ends.append(core)

    for start in starts:
        if start not in reduced:
            add_end(start)
    reduced_results = []
    for result in results:
        if result in reduced:
            reduced_results.append(result)
            continue
        if result.target is operator.getitem:
            result = result.args[0]
        if result.target in DYNAMIC_QUANTIZE_OPS:
            result = result.args[0]
        add_end(result)
    return ends, reduced_results, tuple(relayout)


def _returned_whole(node: fx.Node) -> bool:
    """Is ``node`` an op of several results a group returns whole, each
    result a tensor of its own: a dynamic quantize, or another op of
    several (a ``topk``)?"""
    shape = getattr(node, "shape", None)
    return node.target in DYNAMIC_QUANTIZE_OPS or (
        isinstance(shape, tuple)
        and bool(shape)
        and all(isinstance(s, torch.Size) for s in shape)
    )


def _returned_tensors(
    results: Sequence[fx.Node],
) -> list[Tuple[Shape, Optional[fx.Node]]]:
    """Which tensors does a group returning ``results`` return, in order?
    Each one's shape and the dynamic quantize it is a result of (``None``
    for any other); an op of several results returned whole
    (``_returned_whole``) returns each of its results."""
    tensors = []
    for result in results:
        if result.target in DYNAMIC_QUANTIZE_OPS:
            tensors += [(tuple(shape), result) for shape in result.shape]
        elif _returned_whole(result):
            tensors += [(tuple(shape), None) for shape in result.shape]
        elif (
            result.target is operator.getitem
            and result.args[0].target in DYNAMIC_QUANTIZE_OPS
        ):
            tensors.append((tuple(result.shape), result.args[0]))
        else:
            tensors.append((tuple(result.shape), None))
    return tensors


def _picks(node: fx.Node) -> Dict[int, fx.Node]:
    """The ``getitem`` readers of ``node``, by the index each picks."""
    return {
        user.args[1]: user
        for user in node.users
        if user.target is operator.getitem
    }


def _tensor_readers(call_node: fx.Node, counts: Sequence[int]) -> list:
    """Which parent node reads each tensor the group returns?
    ``(tensor, reader)`` pairs: the tensor's position among the returned
    tensors (``_returned_tensors``) and the node holding it -- the call
    itself, its pick of a result, or the pick of one result of a quantize
    returned whole.  A tensor the parent never reads has no pair."""
    if list(counts) == [1]:
        return [(0, call_node)]
    holders = {0: call_node} if len(counts) == 1 else _picks(call_node)
    readers = []
    for position, holder in holders.items():
        first = sum(counts[:position])
        if counts[position] == 1:
            readers.append((first, holder))
            continue
        # A whole quantize's tensors are read through picks of it.
        readers += [
            (first + index, pick) for index, pick in _picks(holder).items()
        ]
    return readers


def _view_meta(node: fx.Node) -> dict:
    """The meta a parent-side view of ``node``'s value starts from: a
    shallow copy of ``node``'s (a deepcopy would touch a FakeTensor
    ``val``), without the facts that make ``node`` a kernel (its tiling,
    submodule, normalization and linked results), which a view is not."""
    # Local import: subgraph and the tiling package import this module.
    from voyager_compiler.codegen.subgraph import NORMALIZED_META
    from voyager_compiler.codegen.tiling.runtime_model import (
        LINKED_RESULTS_META,
    )

    kernel_meta = {
        "tile_result",
        "submodule",
        NORMALIZED_META,
        LINKED_RESULTS_META,
    }
    return {k: v for k, v in node.meta.items() if k not in kernel_meta}


def _restore_outputs(
    parent: fx.GraphModule,
    call_node: fx.Node,
    output_shapes: Sequence[Tuple[Shape, Shape]],
    counts: Sequence[int],
    relayout_op,
) -> None:
    """Restore each output the parent reads at another shape.

    A tuple output is read through ``getitem`` nodes, a dynamic quantize
    returned whole through ``getitem`` nodes of its own; once any tensor
    changes shape, every such pick re-takes its dtype and value from the
    call.

    Args:
        call_node: The fused ``call_module`` node, its value already set.
        output_shapes: Each returned tensor's shape in the group and as
            traced.
        counts: How many of them each result returns.
        relayout_op: The parent op that restores a shape.
    """
    readers = _tensor_readers(call_node, counts)
    if len(output_shapes) > 1 and any(
        internal != tuple(external) for internal, external in output_shapes
    ):
        dtypes = call_node.meta.get("dtype")
        picks = _picks(call_node)
        for index, item in picks.items():
            if (
                isinstance(dtypes, (tuple, list))
                and index < len(dtypes)
                and dtypes[index] is not None
            ):
                item.meta["dtype"] = dtypes[index]
            propagate_shape(item, parent)
        # The picks of a quantize returned whole after the pick of it.
        for _, node in readers:
            if node not in picks.values():
                propagate_shape(node, parent)
    for tensor, node in readers:
        internal, external = output_shapes[tensor]
        if internal == tuple(external):
            continue
        users = list(node.users)
        # A no-op contiguous clone may leave the output strided in FX; a
        # reshape regroups it there, a no-op on the accelerator as a view is.
        op = relayout_op if node.value.is_contiguous() else _RESHAPE
        with parent.graph.inserting_after(node):
            restored = parent.graph.call_function(op, (node, list(external)))
        restored.meta = _view_meta(node)
        propagate_shape(restored, parent)
        for user in users:
            user.replace_input_with(node, restored)


def _group_streams(
    graph: fx.Graph, results: Sequence[fx.Node], anchor: Optional[fx.Node]
) -> Tuple[list, list, Tuple[fx.Node, ...]]:
    """``_streams`` of ``graph`` with the anchor's operand prelude left
    out: the prelude stays as traced, so a result there, such as a
    prologue value the kernel returns, starts no stream."""
    ends, reduced, relayout = _streams(graph, results, anchor)
    prelude = ancestors(anchor)
    ends = [end for end in ends if end not in prelude]
    reduced = [value for value in reduced if value not in prelude]
    return ends, reduced, relayout


def _anchor_value(
    anchor: Optional[fx.Node], ends: Sequence[fx.Node], broadcast: bool
) -> fx.Node:
    """The value whose dims are the loop axes of a group with strong anchor
    ``anchor`` whose streams end at ``ends``: the anchor's result, else the
    widest end by element count, then rank (the first such end).

    With ``broadcast``, an end that reads the anchor's result broadcast
    along new dims, every element row-major at each of their positions, has
    the loop axes in its place: ``post[..., 4, 1] * out[..., 1, 320]``
    behind a linear writing ``[1, 1024, 320]`` runs over ``[1, 1024, 4,
    320]``, each element of ``out`` computed once.  The first such end of
    the widest shape is taken; ``_normalized`` refuses ends that read it at
    another shape.
    """
    if anchor is None:
        return max(ends, key=lambda end: (math.prod(end.shape), len(end.shape)))
    if not broadcast:
        return anchor
    elements = math.prod(anchor.shape)
    widest = anchor
    for end in ends:
        if math.prod(end.shape) <= math.prod(widest.shape):
            continue
        try:
            stream = _propagate(anchor, end, anchor)
            if stream is None:
                continue
            boundary = _boundary_shape(stream, tuple(end.shape), anchor)
        except NormalizationError:
            continue
        if math.prod(boundary) == elements:
            widest = end
    return widest


def loop_anchor(graph: fx.Graph, results: Sequence[fx.Node]) -> fx.Node:
    """Which value of the kernel ``graph`` returning ``results`` has the
    loop space's dims, one loop axis each?  Its strong anchor's result,
    else its widest stream end (``_anchor_value``), by the same rule for
    any kernel, a bare op included, so no pass planner picks its own.  The
    graph's nodes carry their traced values.

    Raises:
        NormalizationError: The kernel has no strong anchor and no stream.
    """
    ops = [node for node in graph.nodes if node.op == "call_function"]
    anchor = strong_anchor(ops)
    ends, _, _ = _group_streams(graph, results, anchor)
    if anchor is None and not ends:
        raise NormalizationError("The kernel has no stream to iterate over")
    # A kernel whose ends read its anchor broadcast exists only on a target
    # that builds one (``NormalizationConfig.broadcast_anchor``).
    return _anchor_value(anchor, ends, broadcast=True)


class _ParentSlice:
    """A slice the parent takes of a group's argument to pass it the run
    of it one piece of a moved cat reads (``_move_cats_out``); made in the
    parent only once every check has passed.

    Attributes:
        arg: The parent node sliced.
        dim: The dim cut.
        start: Where the run starts.
        end: Where it ends.
        value: The run, as traced.
    """

    def __init__(self, arg: fx.Node, dim: int, start: int, end: int) -> None:
        self.arg, self.dim, self.start, self.end = arg, dim, start, end
        self.value = arg.value.narrow(dim, start, end - start)

    def make(self, parent: fx.GraphModule) -> fx.Node:
        """The slice, in the parent ahead of the group's call."""
        node = parent.graph.call_function(
            _SLICE, (self.arg, self.dim, self.start, self.end)
        )
        node.meta = _view_meta(self.arg)
        propagate_shape(node, parent)
        return node


@dataclass
class _MovedCat:
    """A cat moved from a group to the parent (``_move_cats_out``).

    Attributes:
        side: The parent's share, as a graph of its own: placeholders named
            after the group's inputs, one more per result the group now
            returns a piece of, and the cat of each such result's pieces as
            its outputs, in result order.
        from_group: Each placeholder of ``side`` standing for a result of
            the group -> that result's position.
    """

    side: fx.Graph
    from_group: Dict[fx.Node, int]


def _spans(shape: Shape, cat_shape: Shape, dim: int) -> bool:
    """Whether a value of ``shape`` broadcasting to ``cat_shape`` holds
    elements along the cat's ``dim``, so a piece reads a run of it."""
    offset = len(cat_shape) - len(shape)
    return dim >= offset and shape[dim - offset] == cat_shape[dim]


def _move_cat_out(
    child: fx.GraphModule,
    cat: fx.Node,
    anchor: fx.Node,
    results: Sequence[fx.Node],
    arg_of: Dict[fx.Node, object],
) -> Optional[_MovedCat]:
    """Move ``cat`` and the ops behind it out of ``child`` to the parent,
    when exactly one piece depends on ``anchor`` and every op between the
    cat and the results keeps elements in place: the child computes that
    piece's share, the parent the other pieces and their share of the ops
    behind, and the cat.  ``None``, the child untouched, otherwise: a cat
    of several pieces computed from the anchor (rotary) stays.

    Args:
        child: The group.
        cat: A ``cat`` of the group.
        anchor: Its strong anchor.
        results: The values the group returns.
        arg_of: Each placeholder's argument; the runs of inputs the kept
            piece's ops read are added (``_ParentSlice``).
    """
    pieces = list(cat.args[0])
    rank = len(cat.shape)
    dim = get_arg_value(cat, 1, "dim", 0) % rank
    dependent = [
        i
        for i, piece in enumerate(pieces)
        if anchor in ancestors(piece) | {piece}
    ]
    if len(dependent) != 1:
        return None
    (kept,) = dependent
    # The ops behind the cat: elementwise, of the cat's shape, read only by
    # one another and the output.
    chain, stack = [], [cat]
    while stack:
        for user in stack.pop().users:
            if user.op == "output" or user in chain:
                continue
            if not is_elementwise_node(user) or tuple(user.shape) != tuple(
                cat.shape
            ):
                return None
            chain.append(user)
            stack.append(user)
    order = {node: i for i, node in enumerate(child.graph.nodes)}
    chain.sort(key=order.__getitem__)
    behind = set(chain) | {cat}
    for node in chain:
        for operand in node.all_input_nodes:
            if operand not in behind and operand.op != "placeholder":
                return None
    for index, piece in enumerate(pieces):
        computed_from = ancestors(piece) | {piece}
        if index != kept and any(n.op == "get_attr" for n in computed_from):
            return None
    moved = [r for r, result in enumerate(results) if result in behind]
    if not moved:
        return None
    sizes = [piece.shape[dim] for piece in pieces]
    starts = [sum(sizes[:i]) for i in range(len(pieces))]

    side = fx.Graph()
    env = {}

    def side_input(node):
        if node not in env:
            env[node] = side.placeholder(node.name)
        return env[node]

    def copy_into_side(node, lookup):
        new = side.node_copy(node, lookup)
        new.meta = dict(node.meta)
        return new

    def piece_value(index):
        """Piece ``index`` computed in the side graph."""
        piece = pieces[index]
        local = {}
        for node in sorted(ancestors(piece) | {piece}, key=order.__getitem__):
            if node.op == "placeholder":
                local[node] = side_input(node)
            else:
                local[node] = copy_into_side(node, local.__getitem__)
        return local[piece]

    shares = []
    for index in range(len(pieces)):
        if index == kept:
            from_group = {side.placeholder(f"from_group_{r}"): r for r in moved}
            shares.append({results[r]: p for p, r in from_group.items()})
            continue
        local = {cat: piece_value(index)}
        for node in chain:

            def lookup(operand, local=local, index=index):
                if operand in local:
                    return local[operand]
                source = side_input(operand)
                if not _spans(tuple(operand.shape), tuple(cat.shape), dim):
                    return source
                offset = rank - len(operand.shape)
                return side.call_function(
                    _SLICE,
                    (
                        source,
                        dim - offset,
                        starts[index],
                        starts[index] + sizes[index],
                    ),
                )

            local[node] = copy_into_side(node, lookup)
        shares.append(local)
    joined = []
    for r, result in enumerate(results):
        if r not in moved:
            continue
        parts = [share[result] for share in shares]
        joined.append(side.call_function(_CAT, (parts, dim)))
    side.output(tuple(joined))

    # The child keeps the anchor's piece: the ops behind read the runs of
    # their inputs it covers, which the parent slices.
    for node in chain:
        for operand in list(node.all_input_nodes):
            if operand.op != "placeholder" or operand in behind:
                continue
            if not _spans(tuple(operand.shape), tuple(cat.shape), dim):
                continue
            offset = rank - len(operand.shape)
            sliced = _ParentSlice(
                arg_of[operand],
                dim - offset,
                starts[kept],
                starts[kept] + sizes[kept],
            )
            with child.graph.inserting_after(operand):
                run_of = child.graph.placeholder(f"{operand.name}_run")
            run_of.meta = dict(operand.meta)
            set_node_value(run_of, sliced.value)
            arg_of[run_of] = sliced
            node.replace_input_with(operand, run_of)
    cat.replace_all_uses_with(pieces[kept])
    child.graph.erase_node(cat)
    return _MovedCat(side, from_group)


def _move_cats_out(
    child: fx.GraphModule,
    anchor: Optional[fx.Node],
    results: Sequence[fx.Node],
    arg_of: Dict[fx.Node, object],
) -> list:
    """Move every cat of ``child`` that ``_move_cat_out`` can to the
    parent, and drop the inputs only the moved shares read.

    Returns:
        The moved cats (``_MovedCat``).
    """
    if anchor is None:
        return []
    moved = []
    for cat in [n for n in child.graph.nodes if n.target is _CAT]:
        move = _move_cat_out(child, cat, anchor, results, arg_of)
        if move is not None:
            moved.append(move)
    if not moved:
        return moved
    child.graph.eliminate_dead_code()
    for node in [n for n in child.graph.nodes if n.op == "placeholder"]:
        if not node.users:
            child.graph.erase_node(node)
            del arg_of[node]
    return moved


def _join_moved_cats(
    parent: fx.GraphModule,
    call_node: fx.Node,
    moved: Sequence[_MovedCat],
    arg_of_name: Dict[str, object],
    result_count: int,
) -> None:
    """Make each moved cat's share in the parent behind ``call_node``: the
    other pieces, their share of the ops behind the cat, and the cat of
    each result's pieces, which the result's readers read instead."""
    reads = {}
    if result_count == 1:
        reads[0] = call_node
    else:
        # The call now returns the kept pieces: each read takes its new
        # shape before the joins behind it are shaped from it.
        for item in call_node.users:
            propagate_shape(item, parent)
            reads[item.args[1]] = item
    for move in moved:
        positions = move.from_group.values()
        readers = {r: list(reads[r].users) for r in positions}
        cursor = max(reads.values(), key=list(parent.graph.nodes).index)
        env = {}
        joined = None
        for node in move.side.nodes:
            if node.op == "placeholder":
                if node in move.from_group:
                    env[node] = reads[move.from_group[node]]
                else:
                    env[node] = arg_of_name[node.name]
                continue
            if node.op == "output":
                joined = [env[n] for n in node.args[0]]
                continue
            with parent.graph.inserting_after(cursor):
                new = parent.graph.node_copy(node, env.__getitem__)
            env[node] = cursor = new
            propagate_shape(new, parent)
        for r, cat in zip(positions, joined):
            for reader in readers[r]:
                reader.replace_input_with(reads[r], cat)


def _on_input(value: fx.Node) -> bool:
    """Whether ``value`` is a group input, or data moves (``is_data_move``:
    slices, permutes, pads) and views (``is_view``) of one: the input's load
    does the moves and the views move to the group's boundary, so a move
    lifted onto ``value`` is read by that load."""
    while is_data_move(value) or is_view(value):
        value = value.args[0]
    return value.op in ("placeholder", "get_attr")


def _lift_operands(op: fx.Node, sliced: Optional[int] = None):
    """The operands a move behind ``op`` is taken onto when lifted over it,
    or ``None`` when no move lifts over ``op``: every operand of a pointwise
    op a view commutes with (``commutes_with_views``), and the input alone of
    a per-tensor quantize or dequantize (``is_per_tensor_qdq``), whose scale
    and tables every element reads alike and so stay as they are.

    A slice of a dim an op computes each of its positions along on its own
    lifts onto the input alone of that op too: a layer or RMS norm that
    does not normalize the dim (its weight and bias, indexed by the
    normalized dims, stay as they are), a reduction of one result that
    does not reduce it (a sum over experts of the last token's rows is the
    last token's sum), and a view that keeps the dim whole, with as many
    elements behind it (``_moved_dim``).  A softmax, a pool and a top-k
    keep a slice behind them.

    Args:
        op: The op the move would lift over.
        sliced: The dim of ``op``'s result the move slices; ``None`` for a
            move other than a slice.
    """
    if op.op != "call_function":
        return None
    if commutes_with_views(op):
        return op.all_input_nodes
    if is_per_tensor_qdq(op):
        return [op.args[0]]
    if sliced is None:
        return None
    if op.target in _VIEW_OPS:
        source = op.args[0]
        if _moved_dim(sliced, tuple(op.shape), tuple(source.shape)) is not None:
            return [source]
    elif op.target in _ROW_NORMS:
        normalized = get_arg_value(op, 1, "normalized_shape")
        if sliced < len(op.shape) - len(normalized):
            return [op.args[0]]
    elif _reduces_one_result(op):
        source = op.args[0]
        dim = _operand_slice_dim(op, source, sliced)
        if dim not in reduced_dims(op, len(source.shape)):
            return [source]
    return None


def _reduces_one_result(op: fx.Node) -> bool:
    """Whether ``op`` is a reduction (``is_reduction``) of one result that
    is neither a top-k nor a global pool."""
    return (
        is_reduction(op)
        and not is_top_k(op)
        and not is_global_pool(op)
        and isinstance(op.shape, torch.Size)
    )


def _sliced_dim(move: fx.Node) -> Optional[int]:
    """The dim of its input slice ``move`` cuts, non-negative; ``None`` for
    a move other than a slice."""
    if move.target is not _SLICE:
        return None
    return get_arg_value(move, 1, "dim", 0) % len(move.args[0].shape)


def _operand_slice_dim(
    op: fx.Node, operand: fx.Node, dim: int
) -> Optional[int]:
    """The dim of ``operand`` a slice of dim ``dim`` of ``op``'s result cuts
    once lifted over ``op`` onto it (``_lift_operands``): the dim the
    operand holds there, a reduction's input's among the dims it does not
    drop.  ``None`` when the operand broadcasts along that dim, so it takes
    no slice."""
    if op.target in _VIEW_OPS and operand is op.args[0]:
        rank = len(operand.shape)
        return _moved_dim(dim, tuple(op.shape), tuple(operand.shape)) % rank
    if _reduces_one_result(op) and operand is op.args[0]:
        if keeps_dims(op):
            return dim
        rank = len(operand.shape)
        reduced = reduced_dims(op, rank)
        return [d for d in range(rank) if d not in reduced][dim]
    lead = len(op.shape) - len(operand.shape)
    if dim < lead or operand.shape[dim - lead] == 1:
        return None
    return dim - lead


def _lifts_to_inputs(
    value: fx.Node,
    rank: int,
    copies: bool = False,
    sliced: Optional[int] = None,
) -> bool:
    """Whether a move of a ``rank``-d value behind ``value`` reaches the
    group's inputs when lifted over it: ``value`` is an op a move lifts over
    (``_lift_operands``) of that rank, read by one op alone unless
    ``copies`` lets the move take a copy of it (``_lift_move``), and so is
    each operand the move is taken onto that is not on a group input
    (``_on_input``), down to the inputs.  ``sliced`` is the dim of
    ``value`` a slice cuts, ``None`` for another move."""
    if _on_input(value):
        return True
    alone = copies or len(value.users) == 1
    return alone and _operands_lift(value, rank, copies, sliced)


def _operands_lift(
    value: fx.Node,
    rank: int,
    copies: bool = False,
    sliced: Optional[int] = None,
) -> bool:
    """Whether ``value`` is an op a move lifts over (``_lift_operands``)
    of rank ``rank`` whose operands the move is taken onto each reach the
    group's inputs when lifted (``_lifts_to_inputs`` under ``copies``).
    A slice, of dim ``sliced`` of ``value``, is taken onto each operand at
    the operand's own dim (``_operand_slice_dim``), so it passes operands
    of lower rank and reductions; an operand that broadcasts along the dim
    takes none."""
    operands = _lift_operands(value, sliced)
    if operands is None or len(value.shape) != rank:
        return False
    if sliced is None:
        return all(_lifts_to_inputs(arg, rank, copies) for arg in operands)
    return all(
        _lifts_to_inputs(arg, len(arg.shape), copies, dim)
        for arg in operands
        if (dim := _operand_slice_dim(value, arg, sliced)) is not None
    )


def _read_by_disjoint_slices(value: fx.Node) -> bool:
    """Whether every op reading ``value`` is a contiguous slice of it
    along one dim, and no two of them read the same element: each slice
    then lifts over the op computing ``value`` with a copy of the op of its
    own (``_lift_move``), which computes no element twice."""
    rank = len(value.shape)
    windows = []
    for user in value.users:
        if not is_window(user) or not is_data_move(user):
            return False
        if user.args[0] is not value or window_step(user) != 1:
            return False
        dim = get_arg_value(user, 1, "dim", 0) % rank
        extent = value.shape[dim]
        start = window_start(user, extent)
        end = get_arg_value(user, 3, "end", None)
        end = extent if end is None else end + extent if end < 0 else end
        windows.append((dim, start, max(start, min(end, extent))))
    if len({dim for dim, _, _ in windows}) > 1:
        return False
    windows.sort()
    return all(
        previous[2] <= following[1]
        for previous, following in zip(windows, windows[1:])
    )


def _moved_operand(
    graph: fx.Graph, move: fx.Node, operand, rank: int
) -> object:
    """``operand``, an operand of the op ``move`` reads, taken through
    ``move`` as the op's result is (``_lift_move``).

    A slice cuts the operand at its own dim (``_operand_slice_dim``), and a
    slice of a dim the operand broadcasts along is none.  For another move
    an operand of lower rank is first viewed with leading dims of one, as it
    broadcasts, and a permute of only dims of one element is the view it is.
    A scalar, and a one-element tensor, which broadcasts in any shape, are
    taken as they are.
    """
    if not isinstance(operand, fx.Node):
        return operand
    shape = tuple(operand.shape)
    if math.prod(shape) == 1 and len(shape) <= rank:
        return operand

    def add(target, args):
        node = graph.call_function(target, args)
        node.meta["dtype"] = operand.meta.get("dtype")
        propagate_shape(node)
        return node

    if move.target is _SLICE:
        dim = _operand_slice_dim(move.args[0], operand, _sliced_dim(move))
        if dim is None:
            return operand
        window = [
            get_arg_value(move, index, name, default)
            for index, name, default in ((2, "start", None), (3, "end", None))
        ]
        return add(_SLICE, (operand, dim, *window, window_step(move)))
    node = operand
    aligned = (1,) * (rank - len(shape)) + shape
    if aligned != shape:
        node = add(torch.ops.aten.view.default, (node, list(aligned)))
    if move.target is _PERMUTE:
        order = permutation(move, rank)
        permuted = [aligned[d] for d in order]
        if moved_dims(order, aligned):
            return add(_PERMUTE, (node, order))
        if permuted != list(aligned):
            return add(torch.ops.aten.view.default, (node, permuted))
        return node
    # ``_pad_lifts``: one operand of the op's shape takes the pad.
    return add(_PAD, (node, *move.args[1:]))


def _lift_move(child: fx.GraphModule, move: fx.Node) -> None:
    """Take ``move``, a slice or permute of the result of an op a move lifts
    over, onto the op's operands it moves (``_lift_operands``,
    ``_moved_operand``), and on through each such operand that is an op a
    move lifts over, down to the group's inputs: the op then computes the
    moved value.  An op other ops still read (other slices,
    ``_read_by_disjoint_slices``, or any reader under ``_lift_moves``'s
    ``copies``) stays for them, and the lifted copy computes the moved
    value."""
    graph = child.graph
    op = move.args[0]
    rank = len(op.shape)
    lifted_onto = set(_lift_operands(op, _sliced_dim(move)))
    # Each operand taken through the move once, however often the op reads it,
    # and the moves made on operands that are ops of the group.
    taken, onward = {}, []

    def moved(operand):
        if operand not in lifted_onto:
            return operand
        if operand in taken:
            return taken[operand]
        new = _moved_operand(graph, move, operand, rank)
        taken[operand] = new
        if (
            isinstance(operand, fx.Node)
            and new is not operand
            and new.target in (_PERMUTE, _SLICE, _PAD)
            and _lift_operands(operand, _sliced_dim(new)) is not None
        ):
            onward.append(new)
        return new

    with graph.inserting_before(move):
        args, kwargs = fx.map_arg((op.args, op.kwargs), moved)
        if op.target in _VIEW_OPS:
            # The view takes the moved value's shape.
            args = (args[0], list(move.shape))
        lifted = graph.call_function(op.target, args, kwargs)
    lifted.meta = dict(op.meta)
    propagate_shape(lifted)
    move.replace_all_uses_with(lifted)
    graph.erase_node(move)
    if op.users:
        # Another op still reads the op: this copy computes the value the
        # move read.
        lifted.name = f"{op.name}_{move.name}"
    else:
        graph.erase_node(op)
        _keep_name(lifted, op)
    for new in onward:
        _lift_move(child, new)


def _view_lifts_to_inputs(
    value: fx.Node, shape: Shape, copies: bool = False
) -> bool:
    """Whether a view of ``value`` as ``shape`` reaches the group's inputs
    when lifted over it: ``value`` is on a group input (``_on_input``) and
    its elements' layout lets it be viewed so (a permute or a slice of an
    input may not be), or an op a move lifts over (``_lift_operands``) read
    by one op alone unless ``copies`` lets the view take a copy of it
    (``_lift_view``), each operand the view is taken onto being a
    one-element group input, which broadcasts in any shape, or a value that
    takes the view (``_viewed_operand_shape``) and that the view reaches the
    inputs through."""
    if _on_input(value):
        try:
            value.value.view(shape)
        # A layout no view regroups raises RuntimeError on a real tensor
        # and ValueError on a fake one.
        except (RuntimeError, ValueError):
            return False
        return True
    operands = _lift_operands(value)
    if operands is None or not (copies or len(value.users) == 1):
        return False
    for arg in operands:
        if math.prod(arg.shape) == 1 and _on_input(arg):
            continue
        viewed = _viewed_operand_shape(arg, value, shape)
        if viewed is None or not _view_lifts_to_inputs(arg, viewed, copies):
            return False
    return True


def _split_sizes(source: Shape, target: Shape) -> Optional[list]:
    """The sizes each dim of ``source`` splits into in the coarsest shape
    that refines both ``source`` and ``target``, two shapes of the same
    elements in row-major order: ``[1, 32, 10240]`` and ``[1, 320, 32, 32]``
    give ``[(1,), (32,), (10, 32, 32)]``.  ``None`` when no shape refines
    both: a dim of one ends inside a dim of the other at no multiple of its
    size, or the shapes hold different numbers of elements."""
    if math.prod(source) != math.prod(target):
        return None
    bounds = set()
    for shape in (source, target):
        inner = 1
        for size in reversed(shape):
            inner *= size
            bounds.add(inner)
    ordered = sorted(bounds)
    if any(outer % inner for inner, outer in zip(ordered, ordered[1:])):
        return None
    parts = []
    inner = 1
    for size in reversed(source):
        outer = inner * size
        cuts = [inner, *(b for b in ordered if inner < b < outer), outer]
        parts.append(tuple(reversed([o // i for i, o in zip(cuts, cuts[1:])])))
        inner = outer
    return parts[::-1]


def _viewed_operand_shape(
    arg: fx.Node, value: fx.Node, shape: Shape
) -> Optional[Shape]:
    """The shape operand ``arg`` of the op computing ``value`` takes when a
    view of ``value`` as ``shape`` is lifted over the op: ``shape`` for an
    operand of ``value``'s shape.  An operand ``value`` broadcasts takes it
    only when ``shape`` splits ``value``'s dims and merges none: each dim it
    holds whole splits as ``value``'s does, and each it broadcasts along
    into dims of one, so a group norm's statistics ``[1, 32, 1]`` of
    ``[1, 32, 10240]`` viewed as ``[1, 32, 10, 32, 32]`` take
    ``[1, 32, 1, 1, 1]``.  ``None`` when it takes no such view."""
    operand, full = tuple(arg.shape), tuple(value.shape)
    if operand == full:
        return tuple(shape)
    parts = _split_sizes(full, shape)
    if parts is None or [s for part in parts for s in part] != list(shape):
        return None
    aligned = (1,) * (len(full) - len(operand)) + operand
    viewed = []
    for size, whole, part in zip(aligned, full, parts):
        if size not in (1, whole):
            return None
        viewed += part if size == whole else [1] * len(part)
    return tuple(viewed)


def _refined_view_ahead(permute: fx.Node) -> Optional[Shape]:
    """The shape a view ahead of ``permute`` splits its input into so the
    permute lifts (``_split_view``), or ``None``.

    ``permute``, a permute that moves elements, must read a view alone that
    reads alone an op a move lifts over (``_lift_operands``).  A view that
    merges dims hides the dims the permute reorders from an operand the op
    broadcasts: a group norm's apply ``(x - mean) * rstd`` on ``[N, G, R]``
    viewed as ``[N, C, H, W]`` and permuted to channels-last, with ``rstd
    [N, G, 1]``.  The view's input split to the coarsest shape that refines
    the view's input and output (``_split_sizes``), ``[N, G, C / G, H, W]``,
    shows every dim to every operand.  ``None`` when the view merges no dim,
    when no shape refines both, or when the split does not reach the group's
    inputs (``_view_lifts_to_inputs``).
    """
    if not is_data_move(permute) or permute.target is not _PERMUTE:
        return None
    view = permute.args[0]
    if view.target not in _VIEW_OPS or len(view.users) != 1:
        return None
    op = view.args[0]
    if _on_input(op) or _lift_operands(op) is None:
        return None
    parts = _split_sizes(tuple(op.shape), tuple(view.shape))
    if parts is None:
        return None
    refined = tuple(size for part in parts for size in part)
    if refined == tuple(view.shape) or not _view_lifts_to_inputs(op, refined):
        return None
    return refined


def _split_view(
    child: fx.GraphModule, permute: fx.Node, refined: Shape
) -> None:
    """Rewrite the view ``permute`` reads as a split of its input into
    ``refined``, a permute of the runs of ``refined`` each of the view's
    dims spans, then a view to ``permute``'s result (``_refined_view_ahead``):
    the split then lifts with the permute behind it
    (``_lifts_with_its_move``), and the view merging the runs stays behind
    the lifted op."""
    graph = child.graph
    view = permute.args[0]
    target = tuple(view.shape)
    # The dims of ``refined`` each dim of the view spans; a dim of one joins
    # the run it follows.
    runs, position = [], 0
    for size in target:
        run, held = [], 1
        while position < len(refined) and (
            held * refined[position] <= size
            and (held < size or refined[position] == 1)
        ):
            held *= refined[position]
            run.append(position)
            position += 1
        runs.append(run)
    runs[-1] += range(position, len(refined))
    order = permutation(permute, len(target))

    def add(target_op, args):
        node = graph.call_function(target_op, args)
        node.meta["dtype"] = view.meta.get("dtype")
        propagate_shape(node)
        return node

    # A reshape, not a view: the permuted value is not contiguous in general.
    reshape = torch.ops.aten.reshape.default
    with graph.inserting_before(permute):
        split = add(reshape, (view.args[0], list(refined)))
        moved = add(_PERMUTE, (split, [d for dim in order for d in runs[dim]]))
        merged = add(reshape, (moved, list(permute.shape)))
    permute.replace_all_uses_with(merged)
    graph.erase_node(permute)
    graph.erase_node(view)
    _keep_name(moved, permute)


def _lifts_with_its_move(view: fx.Node, copies: bool = False) -> bool:
    """Whether ``view`` is a view of the result of an op a move lifts over,
    read by one data move alone (a slice, a permute that moves elements),
    or by one among other readers under ``copies``, that reaches the group's
    inputs when lifted (``_view_lifts_to_inputs`` under ``copies``): the
    move behind it then lifts too."""
    if view.op != "call_function" or view.target not in _REGROUPING_OPS:
        return False
    value = view.args[0]
    if _on_input(value) or not (copies or len(view.users) == 1):
        return False
    if not any(
        move.target in (_PERMUTE, _SLICE) and is_data_move(move)
        for move in view.users
    ):
        return False
    return _view_lifts_to_inputs(value, tuple(view.shape), copies)


def _lift_view(child: fx.GraphModule, view: fx.Node) -> None:
    """Take ``view`` onto the operands of the op it reads that a move lifts
    onto (``_lift_operands``), and on through each such operand that is an
    op a move lifts over, down to the group's inputs
    (``_view_lifts_to_inputs``): the op then computes the viewed value, and
    a move behind the view stands behind the op.  An op other ops still
    read stays for them, and the lifted copy computes the viewed value."""
    graph = child.graph
    op = view.args[0]
    shape = list(view.shape)
    lifted_onto = set(_lift_operands(op))
    # Each operand viewed once, however often the op reads it, and the
    # views made on operands that are ops of the group.
    taken, onward = {}, []

    def viewed(operand):
        if operand not in lifted_onto or math.prod(operand.shape) == 1:
            return operand
        if operand in taken:
            return taken[operand]
        operand_shape = _viewed_operand_shape(operand, op, shape)
        # A reshape: an op's result takes its inputs' strides, so it may be
        # a value no view regroups.
        new = graph.call_function(
            torch.ops.aten.reshape.default, (operand, list(operand_shape))
        )
        new.meta["dtype"] = operand.meta.get("dtype")
        propagate_shape(new)
        taken[operand] = new
        if _lift_operands(operand) is not None:
            onward.append(new)
        return new

    with graph.inserting_before(view):
        args, kwargs = fx.map_arg((op.args, op.kwargs), viewed)
        lifted = graph.call_function(op.target, args, kwargs)
    lifted.meta = dict(op.meta)
    propagate_shape(lifted)
    view.replace_all_uses_with(lifted)
    graph.erase_node(view)
    if op.users:
        lifted.name = f"{op.name}_{view.name}"
    else:
        graph.erase_node(op)
        _keep_name(lifted, op)
    for new in onward:
        _lift_view(child, new)


def _keep_name(new: fx.Node, old: fx.Node) -> None:
    """Name ``new``, which stands for ``old`` now erased, as ``old`` was:
    the op keeps its name through a lift, so the kernel's record and its
    committed graph name the same ops."""
    new.name = old.name


def _block_quantize_lifts(op: fx.Node) -> bool:
    """Whether a permute lifts over ``op``, a block quantize
    (``quantize_mx``): its scales and its codes are each read by one permute
    alone, the same one, which moves elements, and its input is a group
    input, which its load then reads permuted, or is read by it alone,
    behind ops a move lifts over (``_lifts_to_inputs``).  The permute
    renumbers the block axis, and the quantize's tables are indexed by
    value, so they stay as they are; a seeded (stochastic) rounding, which
    draws per position, and a global scale of more than one element, which
    follows positions, keep it."""
    if op.op != "call_function" or op.target is not _QUANTIZE_MX:
        return False
    if get_arg_value(op, 8, "seed") is not None:
        return False
    global_scale = get_arg_value(op, 9, "global_scale")
    if isinstance(global_scale, fx.Node) and math.prod(global_scale.shape) > 1:
        return False
    results = list(op.users)
    getitems = all(result.target is operator.getitem for result in results)
    if len(results) != 2 or not getitems:
        return False
    readers = [list(result.users) for result in results]
    if any(len(users) != 1 for users in readers):
        return False
    moves = [users[0] for users in readers]
    if any(move.target is not _PERMUTE for move in moves):
        return False
    source = op.args[0]
    rank = len(source.shape)
    orders = {tuple(permutation(move, rank)) for move in moves}
    if len(orders) != 1 or not is_data_move(moves[0]):
        return False
    if _on_input(source):
        return True
    return len(source.users) == 1 and _lifts_to_inputs(source, rank)


def _lift_over_block_quantize(child: fx.GraphModule, op: fx.Node) -> None:
    """Take the permute behind ``op``, a block quantize whose results are
    permuted alike (``_block_quantize_lifts``), onto its input, and on through
    the ops behind it a move lifts over (``_lift_move``): the quantize then
    blocks the permuted input along its block axis renumbered, and its
    results are the permuted ones."""
    graph = child.graph
    getitems = sorted(op.users, key=lambda result: result.args[1])
    moves = [next(iter(result.users)) for result in getitems]
    source = op.args[0]
    rank = len(source.shape)
    order = permutation(moves[0], rank)
    axes = [order.index(axis % rank) for axis in get_arg_value(op, 2, "axes")]
    # Ahead of the first move in program order: either result's reader may
    # come first, and both read the lifted quantize.
    position = {node: index for index, node in enumerate(graph.nodes)}
    first = min(moves, key=position.__getitem__)
    with graph.inserting_before(first):
        moved = _moved_operand(graph, moves[0], source, rank)
        args, kwargs = (moved, *op.args[1:]), dict(op.kwargs)
        if "axes" in kwargs:
            kwargs["axes"] = axes
        else:
            args = (*args[:2], axes, *args[3:])
        lifted = graph.call_function(op.target, args, kwargs)
        lifted.meta = dict(op.meta)
        propagate_shape(lifted)
        new_getitems = []
        for old, move in zip(getitems, moves):
            new = graph.call_function(operator.getitem, (lifted, old.args[1]))
            new.meta = dict(old.meta)
            propagate_shape(new)
            move.replace_all_uses_with(new)
            new_getitems.append(new)
    for node in (*moves, *getitems, op):
        graph.erase_node(node)
    _keep_name(lifted, op)
    for old, new in zip(getitems, new_getitems):
        _keep_name(new, old)
    if _lift_operands(source) is not None and moved.target is _PERMUTE:
        _lift_move(child, moved)


def _move_lifts(move: fx.Node, copies: bool) -> bool:
    """Whether ``_lift_moves`` lifts ``move`` (under ``copies``): a slice or
    a permute that moves elements, not on a group input, that reaches the
    group's inputs (``_lifts_to_inputs``), or one of the slices that read
    windows of an op that do not overlap (``_read_by_disjoint_slices``)
    when the op has one tensor operand and that operand reaches them."""
    if move.target not in (_PERMUTE, _SLICE) or not is_data_move(move):
        return False
    value = move.args[0]
    if _on_input(value):
        return False
    sliced = _sliced_dim(move)
    if _lifts_to_inputs(value, len(value.shape), copies, sliced):
        return True
    # Each copy then loads a window of the op's one tensor operand in place
    # of a window of its result: no load more, and the result needs no
    # buffer.  An op of several tensor operands would load a window of each
    # per copy.
    tensors = [
        arg
        for arg in _lift_operands(value, sliced) or ()
        if math.prod(arg.shape) > 1
    ]
    return (
        len(tensors) == 1
        and _read_by_disjoint_slices(value)
        and _operands_lift(value, len(value.shape), sliced=sliced)
    )


def _keeps_fill(op: fx.Node, fill) -> bool:
    """Whether pointwise ``op``, whose one node operand is not one element
    and whose other operands are Python constants, maps that operand's
    element ``fill`` to ``fill``: a pad of its result is then the op of its
    operand padded alike (``silu(0) = 0``).  It is decided from the op and
    its constants alone, on one real element, never from a value the
    program computes, so an op with another node operand does not keep it.
    """
    nodes = op.all_input_nodes
    if len(nodes) != 1 or tuple(nodes[0].shape) != tuple(op.shape):
        return False
    operand = nodes[0]
    # Graph values may be fake tensors; the probe element is a real one.
    with unset_fake_temporarily():
        element = torch.full((), fill, dtype=operand.value.dtype)
        args, kwargs = fx.map_arg((op.args, op.kwargs), lambda arg: element)
        result = op.target(*args, **kwargs)
        return bool(torch.all(result == fill))


def _pad_lifts(pad: fx.Node) -> bool:
    """Whether constant pad ``pad`` lifts to the group's inputs, where their
    loads fill it (``_lift_move``): it reads a pointwise op of its shape
    that keeps the fill (``_keeps_fill``) and that it reads alone, and so
    on down to the inputs."""
    if pad.target is not _PAD:
        return False
    fill = get_arg_value(pad, 2, "value", 0) or 0
    value = pad.args[0]
    if _on_input(value):
        return False
    while not _on_input(value):
        if (
            len(value.users) != 1
            or _lift_operands(value) is None
            or not _keeps_fill(value, fill)
        ):
            return False
        (value,) = value.all_input_nodes
    return True


def _shape_op(node: fx.Node) -> bool:
    """Whether ``node`` only places its operand's elements: a view that
    regroups dims (``_REGROUPING_OPS``), a contiguous ``clone`` or an
    ``expand``."""
    return node.op == "call_function" and (
        node.target in _REGROUPING_OPS
        or node.target is torch.ops.aten.expand.default
        or (node.target is torch.ops.aten.clone.default and is_nop(node))
    )


def _reaches_input(node: fx.Node) -> bool:
    """Whether ``node`` is a group input, or shape ops (``_shape_op``) and
    data moves of one."""
    while _shape_op(node) or is_data_move(node):
        node = node.args[0]
    return node.op in ("placeholder", "get_attr")


def _pad_ahead_of_view(pad: fx.Node) -> Optional[list]:
    """The pad of the operand of the shape op (``_shape_op``) ``pad``
    reads that pads it alike, each padded dim of the op's result held by a
    dim of its operand of the same length with the same elements after it
    (``_moved_dim``; an expand broadcasts none of them), when the op is
    read by ``pad`` alone and reads a pointwise op that keeps the fill
    (``_keeps_fill``), which the pad then lifts over, or reaches the
    group's inputs through shape ops and moves (``_reaches_input``), whose
    loads then pad; else ``None``.  The pad then reads the op's operand,
    the op its result (``_lift_pad_over_view``)."""
    if pad.target is not _PAD:
        return None
    view = pad.args[0]
    if not _shape_op(view) or len(view.users) != 1:
        return None
    operand = view.args[0]
    fill = get_arg_value(pad, 2, "value", 0) or 0
    keeps = (
        len(operand.users) == 1
        and _lift_operands(operand) is not None
        and _keeps_fill(operand, fill)
    )
    if not keeps and not (_reaches_input(operand) and not _on_input(pad)):
        return None
    out_shape, in_shape = tuple(view.shape), tuple(operand.shape)
    pads = list(get_arg_value(pad, 1, "pad"))
    moved = [0] * (2 * len(in_shape))
    for index in range(0, len(pads), 2):
        if not pads[index] and not pads[index + 1]:
            continue
        dim = len(out_shape) - 1 - index // 2
        if view.target is torch.ops.aten.expand.default:
            source = dim - (len(out_shape) - len(in_shape))
            if source < 0 or in_shape[source] != out_shape[dim]:
                return None
        else:
            source = _moved_dim(dim, out_shape, in_shape)
        if source is None:
            return None
        at = 2 * (len(in_shape) - 1 - source)
        moved[at : at + 2] = pads[index : index + 2]
    return moved


def _lift_pad_over_view(child: fx.GraphModule, pad: fx.Node, pads) -> None:
    """Rewrite ``op -> pad``, ``op`` a shape op, as ``pad -> op``
    (``_pad_ahead_of_view`` gave ``pads``, the pad of the op's operand):
    a view takes the padded shape, an expand keeps its sizes but the padded
    dims', and a clone stays as it is."""
    graph = child.graph
    view = pad.args[0]
    fill = get_arg_value(pad, 2, "value", 0) or 0
    with graph.inserting_before(pad):
        ahead = graph.call_function(_PAD, (view.args[0], pads, fill))
        ahead.meta = dict(pad.meta)
        propagate_shape(ahead)
        if view.target is torch.ops.aten.expand.default:
            sizes = list(get_arg_value(view, 1, "size"))
            lead = len(sizes) - len(ahead.shape)
            for dim, size in enumerate(ahead.shape):
                # A dim the expand keeps takes the padded length.
                if sizes[lead + dim] != -1 and view.args[0].shape[dim] != 1:
                    sizes[lead + dim] = size
            args = (ahead, sizes)
        elif view.target is torch.ops.aten.clone.default:
            args = (ahead,)
        else:
            args = (ahead, list(pad.shape))
        target = _RESHAPE if view.target in _REGROUPING_OPS else view.target
        regroup = graph.call_function(target, args, dict(view.kwargs))
        regroup.meta = dict(view.meta)
        propagate_shape(regroup)
    pad.replace_all_uses_with(regroup)
    graph.erase_node(pad)
    graph.erase_node(view)
    _keep_name(ahead, pad)


def _split_ahead_of_windows(child: fx.GraphModule) -> None:
    """Read a value the group computes, one of whose unit-step slices is
    read through a reshape that only splits the sliced dim into an outer
    dim and inner ones of ``block`` elements (``_split_window``), through
    one reshape of the value split so: each slice along that dim whose
    bounds are whole blocks becomes the run of whole blocks along the outer
    dim, the split slice read as it is and every other slice regrouped back
    to its shape, and any other reader (a group result) reads the split
    value regrouped back (a stacked linear's parts, one read by heads).
    The value then has one reader, a view a pass writes in its place, each
    slice is a window of it, and a slice behind the split reshape a window
    of that window (``_stream_shape``)."""
    graph = child.graph
    for view in list(graph.nodes):
        if view.op != "call_function":
            continue
        found = _split_window(view)
        if found is None:
            continue
        window, dim, inner = found
        source = window.args[0]
        block = math.prod(inner)
        windows = [
            w
            for w in source.users
            if is_window(w)
            and window_step(w) == 1
            and get_arg_value(w, 1, "dim", 0) % len(source.shape) == dim
            and isinstance(window_start(w, source.shape[dim]), int)
            and window_start(w, source.shape[dim]) % block == 0
            and w.shape[dim] % block == 0
        ]
        others = [u for u in source.users if u not in windows]
        split = (
            list(source.shape[:dim])
            + [source.shape[dim] // block, *inner]
            + list(source.shape[dim + 1 :])
        )
        with graph.inserting_after(source):
            whole = graph.call_function(_RESHAPE, (source, split))
        whole.meta = dict(view.meta)
        propagate_shape(whole)
        if others:
            # Readers of the whole value (a group result) read it back.
            with graph.inserting_after(whole):
                undone = graph.call_function(
                    _RESHAPE, (whole, list(source.shape))
                )
            undone.meta = dict(source.meta)
            propagate_shape(undone)
            for user in others:
                user.replace_input_with(source, undone)
        for cut in windows:
            start = window_start(cut, source.shape[dim]) // block
            with graph.inserting_before(cut):
                run = graph.call_function(
                    _SLICE,
                    (whole, dim, start, start + cut.shape[dim] // block),
                )
                run.meta = dict(cut.meta)
                propagate_shape(run)
            if cut is window:
                view.replace_all_uses_with(run)
                graph.erase_node(view)
                _keep_name(run, view)
                if cut.users:
                    with graph.inserting_after(run):
                        back = graph.call_function(
                            _RESHAPE, (run, list(cut.shape))
                        )
                    back.meta = dict(cut.meta)
                    propagate_shape(back)
                    cut.replace_all_uses_with(back)
            else:
                with graph.inserting_after(run):
                    back = graph.call_function(_RESHAPE, (run, list(cut.shape)))
                back.meta = dict(cut.meta)
                propagate_shape(back)
                cut.replace_all_uses_with(back)
                _keep_name(back, cut)
            graph.erase_node(cut) if not cut.users else None
    graph.lint()
    child.recompile()


def _split_window(view: fx.Node):
    """``(window, dim, inner)`` when ``view`` is a reshape of a unit-step
    slice ``window`` of a value the group computes (not on a group input,
    whose load moves it, ``_on_input``) that only splits the sliced dim
    ``dim`` into an outer dim and the dims ``inner``, the slice's start and
    the dim's length whole runs of ``inner``; else ``None``."""
    if view.op != "call_function" or view.target not in _VIEW_OPS:
        return None
    window = view.args[0]
    if not is_window(window) or window_step(window) != 1:
        return None
    source = window.args[0]
    if _on_input(source):
        return None
    shape, view_shape = tuple(window.shape), tuple(view.shape)
    dim = get_arg_value(window, 1, "dim", 0) % len(shape)
    after = shape[dim + 1 :]
    if view_shape[:dim] != shape[:dim] or (
        after and view_shape[len(view_shape) - len(after) :] != after
    ):
        return None
    middle = view_shape[dim : len(view_shape) - len(after)]
    if len(middle) < 2 or math.prod(middle) != shape[dim]:
        return None
    inner = tuple(middle[1:])
    block = math.prod(inner)
    start = window_start(window, source.shape[dim])
    if not isinstance(start, int) or start % block or source.shape[dim] % block:
        return None
    return window, dim, inner


def _lifts_through_copies(child: fx.GraphModule) -> bool:
    """Whether a move, or a view ahead of one, stays in ``child`` that
    ``_lift_moves`` lifts once it may take copies of the ops other ops read
    too (``copies``)."""
    return any(
        _move_lifts(node, True) or _lifts_with_its_move(node, True)
        for node in child.graph.nodes
    )


def _own_input_chains(child: fx.GraphModule) -> None:
    """Give each data move on a group input (``_on_input``) that reads a
    move or view of the input another op reads too a copy of its own of
    the chain from the input: each such move is then a load of its own
    (``_read_moved_inputs``), not a permute the group computes on a value
    one load lands for both."""
    graph = child.graph
    for node in list(graph.nodes):
        if node.op == "placeholder" or not _on_input(node):
            continue
        movers = [
            user
            for user in node.users
            if user.target in (_PERMUTE, _SLICE) and is_data_move(user)
        ]
        if not movers or len(movers) == len(node.users):
            continue
        chain = [node]
        while chain[0].args[0].op not in ("placeholder", "get_attr"):
            chain.insert(0, chain[0].args[0])
        for mover in movers:
            copies = {}
            with graph.inserting_before(mover):
                for link in chain:
                    copies[link] = graph.node_copy(
                        link, lambda arg: copies.get(arg, arg)
                    )
                    set_node_value(copies[link], link.value)
            mover.replace_input_with(node, copies[node])


def _lift_moves(child: fx.GraphModule, copies: bool = False) -> int:
    """Lift each slice, and each permute that moves elements, behind
    pointwise ops and per-tensor quantizes to the group's inputs, where the
    inputs' loads do it (fusion README, One loop per kernel, step 1): every
    operand of the ops it passes that follows positions takes the move
    (``_lift_operands``).  A permute of both results of a block quantize
    lifts over it too (``_block_quantize_lifts``), and a view between such
    ops and a move is taken to the inputs ahead of the move
    (``_lifts_with_its_move``), first split to the coarsest shape that
    refines its input and output when it merges dims an operand broadcasts
    along (``_split_view``).  A constant pad lifts over pointwise ops that
    keep its fill (``_pad_lifts``), a view ahead of it first put behind it
    (``_pad_ahead_of_view``).  A move is lifted only when it reaches the
    group's inputs (``_move_lifts``); otherwise it stays where the graph
    puts it.

    Args:
        child: The group.
        copies: Lift a move or view over an op that other ops read too: the
            move takes a copy of the op of its own, so each reading order
            is a load of the inputs and the op is computed once per order.

    Returns:
        How many moves were lifted.
    """

    lifted = 0
    while True:
        nodes = child.graph.nodes
        move = next((node for node in nodes if _move_lifts(node, copies)), None)
        if move is not None:
            _lift_move(child, move)
            lifted += 1
            continue
        pad = next(filter(_pad_lifts, nodes), None)
        if pad is not None:
            _lift_move(child, pad)
            lifted += 1
            continue
        ahead = next(
            (
                (node, pads)
                for node in nodes
                if (pads := _pad_ahead_of_view(node)) is not None
            ),
            None,
        )
        if ahead is not None:
            _lift_pad_over_view(child, *ahead)
            continue
        view = next(
            (node for node in nodes if _lifts_with_its_move(node, copies)),
            None,
        )
        if view is not None:
            _lift_view(child, view)
            lifted += 1
            continue
        split = next(
            (
                (node, refined)
                for node in nodes
                if (refined := _refined_view_ahead(node)) is not None
            ),
            None,
        )
        if split is not None:
            _split_view(child, *split)
            continue
        quantize = next(filter(_block_quantize_lifts, nodes), None)
        if quantize is None:
            break
        _lift_over_block_quantize(child, quantize)
        lifted += 1
    if copies:
        _own_input_chains(child)
    if lifted:
        child.graph.lint()
        child.recompile()
    return lifted


@dataclass(frozen=True)
class _MovedInput:
    """The value a group input's load gives, read in its place while the
    group is normalized (``_read_moved_inputs``): the moves' result, laid
    out row-major in the tile the load lands.

    Attributes:
        end: The last move of the chain.
        value: Its value, traced.
    """

    end: fx.Node
    value: torch.Tensor


def _read_moved_inputs(
    child: fx.GraphModule, arg_of: Dict[fx.Node, object]
) -> Dict[fx.Node, fx.Node]:
    """Read each chain of data moves (``is_data_move``) on a group input that
    holds a permute moving elements as an input of its own: the input's load
    does the moves, so the group reads the moved value, and a view behind it
    only regroups that value.  A new placeholder stands for the chain's last
    move while the group is normalized, its argument a ``_MovedInput``; the
    chain reads its input through a placeholder of its own when another op reads
    the input too, so no boundary view of the input reaches it.  A chain the
    group returns stays as it is.

    Args:
        child: The group.
        arg_of: Each placeholder's argument; the new ones are added.

    Returns:
        Each placeholder a chain reads its input through -> the input's
        placeholder.
    """
    graph = child.graph
    output = next(n for n in graph.nodes if n.op == "output")
    own_reads = {}
    for placeholder in [n for n in graph.nodes if n.op == "placeholder"]:
        for first in list(placeholder.users):
            if not is_data_move(first) or first.args[0] is not placeholder:
                continue
            chain = [first]
            while len(chain[-1].users) == 1:
                (reader,) = chain[-1].users
                if not is_data_move(reader) or reader.args[0] is not chain[-1]:
                    break
                chain.append(reader)
            end = chain[-1]
            if (
                not any(node.target is _PERMUTE for node in chain)
                or output in end.users
            ):
                continue
            if len(placeholder.users) > 1:
                with graph.inserting_before(first):
                    own = graph.placeholder(f"{placeholder.name}_moved")
                # The second chain of one input is named apart: a
                # placeholder's target is its argument's name.
                own.target = own.name
                own.meta = dict(placeholder.meta)
                set_node_value(own, placeholder.value)
                arg_of[own] = arg_of[placeholder]
                first.replace_input_with(placeholder, own)
                own_reads[own] = placeholder
            # Ahead of every reader of the chain.
            with graph.inserting_after(end):
                stand_in = graph.placeholder(f"{end.name}_loaded")
            stand_in.meta = dict(end.meta)
            value = end.value.contiguous()
            set_node_value(stand_in, value)
            arg_of[stand_in] = _MovedInput(end, value)
            end.replace_all_uses_with(stand_in)
    return own_reads


def _restore_moved_inputs(
    child: fx.GraphModule,
    stand_ins: Dict[fx.Node, _MovedInput],
    inputs: Dict[fx.Node, object],
) -> None:
    """Have the readers of each placeholder standing for a chain of moves
    (``_read_moved_inputs``) read the chain again, through a reshape to the
    shape the placeholder was given (``inputs``) where that differs, and drop
    the placeholder.  A second read of one chain at another shape
    (``_read_anchor_inputs_again``) reads a copy of it: a load of its own.

    Args:
        child: The group.
        stand_ins: Each placeholder standing for a chain -> its argument.
        inputs: Each placeholder's value; those of ``stand_ins`` dropped.
    """
    graph = child.graph
    read_once = set()
    for stand_in, moved in stand_ins.items():
        end = moved.end
        if end in read_once:
            chain = [end]
            while chain[0].args[0].op != "placeholder":
                chain.insert(0, chain[0].args[0])
            copies = {}
            with graph.inserting_after(end):
                for node in chain:
                    copies[node] = graph.node_copy(
                        node, lambda arg: copies.get(arg, arg)
                    )
                    set_node_value(copies[node], node.value)
            end = copies[end]
        read_once.add(moved.end)
        read = end
        shape = tuple(inputs.pop(stand_in).shape)
        if shape != tuple(end.shape):
            with graph.inserting_after(end):
                read = graph.call_function(_RESHAPE, (end, list(shape)))
            propagate_shape(read, child)
        stand_in.replace_all_uses_with(read)
        graph.erase_node(stand_in)


@dataclass
class NormalizationConfig:
    """Configuration for :func:`normalize_group`.

    Attributes:
        require_contiguous_inputs: Under ``"reshape"``, reject an input with
            no view of its boundary shape instead of copying it.
        parent_shape_method: The parent op, ``"view"`` or ``"reshape"``,
            that reshapes inputs to the boundary and outputs back.
        moves_at_inputs: The group's input loads do data moves: a chain of
            them holding a permute on an input is how that input is read
            (``_read_moved_inputs``).  Off, such a permute is an op of the
            group, read through the input's address map.
        lift_moves: Lift each slice and permute behind pointwise ops to the
            group's inputs (``_lift_moves``), where their loads do it.
        lift_copies: Under ``lift_moves``, lift a move over an op other ops
            read too, through a copy of the op of its own (``_lift_moves``'s
            ``copies``).
        broadcast_anchor: The ends may read the strong anchor's whole result
            broadcast along new dims, the group then iterating over their
            shape (``_anchor_value``).
        restate: The target's rewrite of the group's ``GraphModule`` before
            it is normalized (``RuntimeModel.restate_group``); ``None`` for
            none.
    """

    require_contiguous_inputs: bool = True
    parent_shape_method: str = "view"
    moves_at_inputs: bool = False
    lift_moves: bool = False
    lift_copies: bool = False
    broadcast_anchor: bool = False
    restate: Optional[Callable[[fx.GraphModule], None]] = None

    def __post_init__(self) -> None:
        if self.parent_shape_method not in {"view", "reshape"}:
            raise ValueError("parent_shape_method must be 'view' or 'reshape'")


@dataclass(frozen=True)
class NormalizationResult:
    """What one ``normalize_group`` call chose.

    Attributes:
        iteration_shape: The group's iteration shape.
        input_shapes: Each reshaped input -> its traced and boundary shape.
        output_shapes: Each output's returned and traced shape.
        config: The configuration it ran under.
        lifted: How many moves it lifted to the group's inputs
            (``_lift_moves``).
        copyable: Whether a move it did not lift would lift through copies
            of the ops other ops read too (``_lifts_through_copies``).
    """

    iteration_shape: Shape
    input_shapes: Dict[str, Tuple[Shape, Shape]]
    output_shapes: Tuple[Tuple[Shape, Shape], ...]
    config: NormalizationConfig
    lifted: int
    copyable: bool


def normalize_group(
    parent: fx.GraphModule,
    call_node: fx.Node,
    config: Optional[NormalizationConfig] = None,
) -> NormalizationResult:
    """Rewrite fused ``call_node`` and its parent to one iteration shape.

    Each fused group runs one loop nest, so every value must be the iteration
    shape, a broadcast of it, a reduction of it, or its blocks.  The iteration
    shape is the strong anchor's (``_strong_anchor``), or that of the ends that
    read its whole result broadcast along new dims (``_anchor_value``), else
    the widest stream's split where an input reads a dim of it in pieces
    (``_common_refinement``).  A stream ends at each result's core, beneath a
    trailing relayout or the quantize it is picked from, and at the input of
    each reduction and of each per-block pick (``_streams``).  An end may run
    its dims in another order than the loop (``_end_orders``); with its dims in
    loop order, every stream from the anchor must read its output in order,
    once per position or all of it broadcast to the iteration shape, and every
    input a boundary shape row-major, broadcast to the iteration shape, or in
    its own dim order (``_reading``; exemptions in ``_input_shapes``); a slice
    of the anchor's output reads a part of it, the stream behind it running at
    the slice's shape, and one a matrix op's result does not reach runs at its
    own (``_stream_shape``).  Shape ops move from the child to parent views;
    reductions, pools, slices and cats stay, restated on dims no view regroups,
    with the views a slice of the anchor's output cuts (``_views_sliced``); an
    op no restatement fits runs at its traced shapes behind reshapes of its
    operands; an output relayout that moves elements stays, and any other change
    of a result's shape is undone by a parent view.  Under ``config``, a slice
    or permute behind pointwise ops is first lifted to the inputs
    (``_lift_moves``), and a chain of data moves holding a permute on an input
    is read as that input's load (``_read_moved_inputs``).  The parent changes
    only after every check, so a rejection leaves it intact.  The child carries
    ``ShapeProp`` values and binds placeholders by position.

    Args:
        parent: The graph module holding ``call_node``.
        call_node: The fused ``call_module`` node.
        config: How the parent reshapes inputs and outputs, and whether the
            inputs' loads do data moves.

    Returns:
        The iteration shape and the shapes moved to the boundary.

    Raises:
        NormalizationError: If the group cannot use one iteration space.
    """
    config = config or NormalizationConfig()
    child = parent.get_submodule(str(call_node.target))
    if config.restate is not None:
        config.restate(child)
    _split_ahead_of_windows(child)
    lifted = _lift_moves(child, config.lift_copies) if config.lift_moves else 0
    copyable = (
        config.lift_moves
        and not config.lift_copies
        and _lifts_through_copies(child)
    )
    try:
        return _normalized(parent, call_node, child, config, lifted, copyable)
    except NormalizationError as refusal:
        refusal.lifted = lifted
        refusal.copyable = copyable
        raise


def _normalized(
    parent: fx.GraphModule,
    call_node: fx.Node,
    child: fx.GraphModule,
    config: NormalizationConfig,
    lifted: int,
    copyable: bool,
) -> NormalizationResult:
    """``normalize_group`` of ``call_node``, whose group ``child`` had
    ``lifted`` moves lifted to its inputs, and moves that lift through
    copies left when ``copyable``."""
    method = config.parent_shape_method
    placeholders = [n for n in child.graph.nodes if n.op == "placeholder"]
    output_node = next(n for n in child.graph.nodes if n.op == "output")
    returned = output_node.args[0]
    results = (
        list(returned) if isinstance(returned, (tuple, list)) else [returned]
    )
    anchor = _strong_anchor(call_node)
    # Each placeholder's argument, and each input's by name for the share
    # of a moved cat the parent computes.
    arg_of = dict(zip(placeholders, call_node.args))
    input_args = {node.name: arg for node, arg in arg_of.items()}
    moved = _move_cats_out(child, anchor, results, arg_of)
    if moved:
        placeholders = [n for n in child.graph.nodes if n.op == "placeholder"]
        ShapeProp(child).propagate(
            *(getattr(arg_of[p], "value", arg_of[p]) for p in placeholders)
        )
        returned = output_node.args[0]
        results = (
            list(returned)
            if isinstance(returned, (tuple, list))
            else [returned]
        )
    own_reads = {}
    if config.moves_at_inputs:
        own_reads = _read_moved_inputs(child, arg_of)
    # An op of several results returned whole returns each of them.
    counts = [
        len(node.shape) if _returned_whole(node) else 1 for node in results
    ]
    external_shapes = [shape for shape, _ in _returned_tensors(results)]
    traced_data = {
        node: tuple(node.args[0].shape)
        for node in child.graph.nodes
        if node.target in DYNAMIC_QUANTIZE_OPS
    }

    ends, _, relayout = _group_streams(child.graph, results, anchor)
    if not ends:
        raise NormalizationError(
            "The group has no stream of one iteration shape",
            node=output_node,
        )
    iteration_shape = tuple(
        _anchor_value(anchor, ends, config.broadcast_anchor).shape
    )
    placeholders = [n for n in child.graph.nodes if n.op == "placeholder"]
    orders = _end_orders(anchor, ends, placeholders, iteration_shape)
    if anchor is None:
        refined = _common_refinement(
            iteration_shape, _input_maps(placeholders, ends, orders)
        )
        if refined != iteration_shape:
            iteration_shape = refined
            orders = _end_orders(anchor, ends, placeholders, iteration_shape)
    if anchor is not None:
        streams = [_propagate(anchor, end, anchor) for end in ends]
        if all(stream is None for stream in streams):
            raise NormalizationError(
                "The fused output does not depend on the strong anchor",
                node=anchor,
            )
        # A tail that broadcasts the anchor's result (``_anchor_value``)
        # reads all of it at each stream end.
        broadcast = iteration_shape != tuple(anchor.shape)
        for end, stream in zip(ends, streams):
            if stream is None or (
                not broadcast and _reads_a_part(stream, iteration_shape)
            ):
                continue
            if end in orders:
                stream = stream.permute(orders[end])
            boundary = _boundary_shape(stream, iteration_shape, anchor)
            if math.prod(boundary) != math.prod(anchor.shape):
                raise NormalizationError(
                    "The tail changes the order or multiplicity of the "
                    "anchor-produced stream",
                    node=anchor,
                )
    read_again = _read_anchor_inputs_again(
        child, anchor, ends, iteration_shape, orders
    )
    # A second read takes the input's own argument.
    for again, original in read_again:
        arg_of[again] = arg_of[original]
    placeholders = [n for n in child.graph.nodes if n.op == "placeholder"]
    call_args = [arg_of[placeholder] for placeholder in placeholders]
    input_shapes = _input_shapes(
        placeholders, anchor, ends, iteration_shape, orders
    )

    # The value each placeholder takes once the parent's views run.
    views = {}
    inputs = {}
    for placeholder, arg in zip(placeholders, call_args):
        inputs[placeholder] = getattr(arg, "value", arg)
        shape, boundary = input_shapes.get(placeholder.name, (None, None))
        if shape == boundary:
            continue
        views[placeholder] = boundary
        try:
            inputs[placeholder] = arg.value.view(boundary)
        # A strided value that cannot be viewed raises RuntimeError as a
        # real tensor and ValueError as a fake one.
        except (RuntimeError, ValueError) as exc:
            if method == "view" or config.require_contiguous_inputs:
                raise NormalizationError(
                    f"Input cannot be viewed as {boundary}", node=arg
                ) from exc
            inputs[placeholder] = arg.value.reshape(boundary)

    stand_ins = {
        placeholder: arg
        for placeholder, arg in zip(placeholders, call_args)
        if isinstance(arg, _MovedInput)
    }
    # A chain of moves reads its input through the input's own placeholder
    # when no view regroups the input: the group then takes it once.
    for own, placeholder in own_reads.items():
        if placeholder not in views:
            own.replace_all_uses_with(placeholder)
            child.graph.erase_node(own)
            del inputs[own]
    _rewrite_child(child, anchor, relayout, inputs)
    _restore_moved_inputs(child, stand_ins, inputs)
    call_args = [
        arg
        for placeholder, arg in zip(placeholders, call_args)
        if placeholder in inputs
    ]
    placeholders = [p for p in placeholders if p in inputs]
    child.graph.eliminate_dead_code()
    child.graph.lint()
    child.recompile()
    result = ShapeProp(child).propagate(*inputs.values())

    returned = output_node.args[0]
    results = (
        list(returned) if isinstance(returned, (tuple, list)) else [returned]
    )
    internal_shapes, sources = zip(*_returned_tensors(results))
    output_shapes = _output_shapes(
        internal_shapes, external_shapes, sources, traced_data
    )
    # Each result's first tensor among ``output_shapes``.
    firsts = [sum(counts[:position]) for position in range(len(counts))]
    for move in moved:
        for position in move.from_group.values():
            internal, external = output_shapes[firsts[position]]
            if internal != external:
                raise NormalizationError(
                    "A result a moved cat joins changes shape in the group",
                    node=output_node,
                )

    # Only now does the parent change: the runs of inputs a moved cat's
    # piece reads, input views, the moved cats, then output restores.
    with parent.graph.inserting_before(call_node):
        args = [
            arg.make(parent) if isinstance(arg, _ParentSlice) else arg
            for arg in call_args
        ]
    with parent.graph.inserting_before(call_node):
        for index, placeholder in enumerate(placeholders):
            if placeholder not in views:
                continue
            view = parent.graph.call_function(
                _RELAYOUT_OPS[method], (args[index], list(views[placeholder]))
            )
            view.meta = _view_meta(args[index])
            propagate_shape(view, parent)
            args[index] = view
    call_node.args = tuple(args)
    set_node_value(call_node, result)

    _join_moved_cats(parent, call_node, moved, input_args, len(results))
    _restore_outputs(
        parent, call_node, output_shapes, counts, _RELAYOUT_OPS[method]
    )

    return NormalizationResult(
        iteration_shape=tuple(iteration_shape),
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        config=config,
        lifted=lifted,
        copyable=copyable,
    )
