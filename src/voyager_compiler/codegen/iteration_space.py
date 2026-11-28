from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import fx

from voyager_compiler.codegen.node_info import (
    CALIBRATED_QDQ_OPS,
    CAST_OPS,
    DYNAMIC_QUANTIZE_OPS,
    NORM_OPS,
    QUANTIZE_FAMILY_OPS,
    SOFTMAX_OPS,
    ancestors,
    is_aliasing_op,
    is_elementwise_node,
    is_elementwise_op,
    is_global_pool,
    is_nop,
    is_pooling,
    is_reduction,
    is_reshape_op,
    is_window,
    quant_param_arg_nodes,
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

# A K-major RMS norm (Trainium's), which normalizes its second-last dim: an
# anchor as the other norms are.
_KMAJOR_RMS_NORM = torch.ops.quantized_ops.rms_norm_kmajor.default

# The ops that keep a part of a value along one dim, or join parts: they stay
# in the child, on a dim no boundary view regroups.
_SLICE = torch.ops.aten.slice.Tensor
_CAT = torch.ops.aten.cat.default

# The shape ops that name their output shape outright.
_VIEW_OPS = (torch.ops.aten.view.default, torch.ops.aten.reshape.default)

_RESHAPE = torch.ops.aten.reshape.default


class NormalizationError(RuntimeError):
    """Raised when a fused child cannot use one iteration space."""

    def __init__(self, message: str, *, node: Optional[fx.Node] = None) -> None:
        if node is not None:
            message = (
                f"{message} [node={node.name}, op={node.op}, "
                f"target={node.target!r}]"
            )
        super().__init__(message)
        self.node = node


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


def _moves_elements(node: fx.Node) -> bool:
    """Whether ``node`` is an ``as_strided`` other than the identity view."""
    if node.target is not torch.ops.aten.as_strided.default:
        return False
    source = node.args[0].value
    size, stride = node.args[1:3]
    offset = get_arg_value(node, 3, "storage_offset")
    return not (
        tuple(size) == tuple(source.shape)
        and source.is_contiguous()
        and torch.empty_strided(size, stride, device="meta").is_contiguous()
        and offset in (None, source.storage_offset())
    )


def _replay(node: fx.Node, value: AddressMap) -> AddressMap:
    """``value`` read through the shape op ``node``.

    A transpose or permute reorders dims, an expand broadcasts, and any other
    op (view, reshape, squeeze, unsqueeze, size-1 select) regroups digits.

    Raises:
        NormalizationError: If the map cannot take the op, as for any
            ``as_strided``.
    """
    target = node.target
    if target is torch.ops.aten.as_strided.default:
        raise NormalizationError("Unsupported shape no-op", node=node)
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
        elif _moves_elements(node):
            raise NormalizationError(
                "An as_strided that moves elements has no address map",
                node=node,
            )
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
        elif (
            is_reduction(node)
            or is_pooling(node)
            or node.target in (_SLICE, _CAT)
        ):
            # Each starts a new stream: the iteration shape with its
            # reduced dims set to 1, the windows a pool reads, or a part of
            # an input along a dim the child keeps whole.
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
        elif node.op != "output":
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
    holds a transpose, permute or non-identity ``as_strided``, which no
    parent view can express; otherwise ``(value, ())``.
    """
    chain = []
    node = value
    while (
        (is_reshape_op(node) or is_aliasing_op(node) or _moves_elements(node))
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
    if not any(is_reshape_op(n) or _moves_elements(n) for n in chain):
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
    return (
        is_nop(node)
        and tuple(node.shape) == tuple(source.shape)
        and not _moves_elements(node)
    )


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
    moves to its counterpart (``_moved_dim``); a norm's normalized shape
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
        if len(args) > 1 and not isinstance(args[1], bool):
            args[1] = moved if isinstance(args[1], (list, tuple)) else moved[0]
        elif "dim" in kwargs and kwargs["dim"] is not None:
            kwargs["dim"] = moved
        node.args, node.kwargs = tuple(args), kwargs
        return True
    if target in (_SLICE, _CAT):
        # The dim a slice cuts or a cat joins keeps its extent and what
        # follows it.
        dim = _moved_dim(get_arg_value(node, 1, "dim", 0), old_in, new_in)
        if dim is None:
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
            with child.graph.inserting_before(node):
                view = child.graph.call_function(
                    torch.ops.aten.view.default,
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
    data output (the last) whole along that axis, counted from the end.

    Raises:
        NormalizationError: If the restore breaks the blocks.
    """
    axes, block_size = value.args[2:4]
    data_internal, data_external = tuple(internal[-1]), tuple(external[-1])
    dim = axes[0] if len(axes) == 1 else None
    if dim is not None and dim >= 0:
        dim -= len(data_internal)
    if (
        dim is None
        or len(data_external) < -dim
        or not reshape_preserves_full_blocks(
            data_internal,
            dim + len(data_internal),
            data_external,
            dim + len(data_external),
            block_size,
        )
    ):
        raise NormalizationError(
            "MX output restore would regroup non-unit dimensions and change "
            "quantization block semantics",
            node=value,
        )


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
    shapes = {
        tuple(node.shape)
        for node in ancestors(end) | {end}
        if (
            is_window(node)
            and window_step(node) == 1
            and anchor in ancestors(node)
        )
    }
    if not shapes:
        return iteration_shape
    if len(shapes) > 1:
        raise NormalizationError(
            f"The stream reads parts of the anchor's output as {shapes}",
            node=end,
        )
    return shapes.pop()


def _boundaries(
    placeholder: fx.Node,
    anchor: Optional[fx.Node],
    ends: Sequence[fx.Node],
    iteration_shape: Shape,
) -> set:
    """The boundary shapes the streams ending at ``ends`` read input
    ``placeholder`` at: each stream's shape (``_stream_shape``) with the
    dims the input broadcasts along set to 1.

    Raises:
        NormalizationError: If a stream reads it in no such shape.
    """
    boundaries = set()
    for end in ends:
        seen = _propagate(placeholder, end, anchor)
        if seen is not None:
            shape = _stream_shape(end, anchor, iteration_shape)
            boundaries.add(_boundary_shape(seen, shape, placeholder))
    return boundaries


def _input_shapes(
    placeholders: Sequence[fx.Node],
    anchor: Optional[fx.Node],
    ends: Sequence[fx.Node],
    reduced: Sequence[fx.Node],
    iteration_shape: Shape,
) -> Dict[str, Tuple[Shape, Shape]]:
    """Each input the streams read -> its traced and boundary shape.

    A quantization table (indexed by value), a scalar of at most the
    iteration rank, and an input no stream of the iteration shape reads
    pass whole.  So does an input only values downstream of a reduction
    read: as in Inductor, where a pointwise op after a reduction loads
    each input at its own index, it keeps its traced shape, which
    ``assign_axes`` lays along the reduced stream's loop.

    Args:
        anchor: The strong anchor, or ``None`` in an anchorless group.
        ends: The values each stream of the iteration shape ends at.
        reduced: The results downstream of a reduction.

    Raises:
        NormalizationError: If an anchor input is read by the tail at
            another shape, an input has no boundary shape or two different
            ones, or a value downstream of a reduction reads an input a
            stream of the iteration shape reads too.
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
        boundaries = _boundaries(placeholder, anchor, ends, iteration_shape)
        read_after_reduction = any(
            _propagate(placeholder, value, anchor) is not None
            for value in reduced
        )
        if boundaries and read_after_reduction:
            raise NormalizationError(
                "A value downstream of a reduction reads an input a stream "
                "of the iteration shape reads too",
                node=placeholder,
            )
        if not boundaries:
            continue
        if placeholder in anchor_inputs:
            # The anchor reads it as traced; the tail reads it at that
            # shape too (``_read_anchor_inputs_again`` gave a tail that
            # reads it at another its own placeholder).
            if boundaries != {tuple(shape)}:
                raise NormalizationError(
                    "An anchor operand the tail reads at another shape kept "
                    "one placeholder",
                    node=placeholder,
                )
            continue
        if len(boundaries) > 1:
            raise NormalizationError(
                f"Two streams read the input as {sorted(boundaries)}",
                node=placeholder,
            )
        shapes[placeholder.name] = (shape, boundaries.pop())
    return shapes


def _read_anchor_inputs_again(
    child: fx.GraphModule,
    anchor: Optional[fx.Node],
    ends: Sequence[fx.Node],
    iteration_shape: Shape,
) -> list:
    """Give the tail a placeholder of its own for each anchor input it
    reads at another shape than the anchor does.

    The anchor's operand prelude reads its inputs as traced, while the tail
    reads them at their boundary shape: an input both read at two shapes is
    two reads, each with its own placeholder, so the parent passes it twice,
    once through the view to the boundary.

    Returns:
        ``(new placeholder, original placeholder)`` per input read again.
    """
    prelude = ancestors(anchor)
    placeholders = [n for n in child.graph.nodes if n.op == "placeholder"]
    split = []
    for placeholder in placeholders:
        if placeholder not in prelude:
            continue
        boundaries = _boundaries(placeholder, anchor, ends, iteration_shape)
        if not boundaries or boundaries == {tuple(placeholder.shape)}:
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
    cat, a quantize and any elementwise or shape op are not anchors."""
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
    if anchor is None:
        return None
    if is_gemm_op(anchor) or anchor.target in NORM_OPS | SOFTMAX_OPS:
        return anchor
    if anchor.target is _KMAJOR_RMS_NORM:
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


def _returned_tensors(
    results: Sequence[fx.Node],
) -> list[Tuple[Shape, Optional[fx.Node]]]:
    """Which tensors does a group returning ``results`` return, in order?
    Each one's shape and the dynamic quantize it is a result of (``None``
    for any other); a dynamic quantize returned whole returns each of its
    results."""
    tensors = []
    for result in results:
        if result.target in DYNAMIC_QUANTIZE_OPS:
            tensors += [(tuple(shape), result) for shape in result.shape]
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
        # Shallow copy: a deepcopy would touch a FakeTensor ``val``.
        restored.meta = dict(node.meta)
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
    anchor: Optional[fx.Node], ends: Sequence[fx.Node]
) -> fx.Node:
    """The value whose dims are the loop axes of a group with strong anchor
    ``anchor`` whose streams end at ``ends``: the anchor's result, else the
    widest end by element count, then rank (the first such end)."""
    if anchor is not None:
        return anchor
    return max(ends, key=lambda end: (math.prod(end.shape), len(end.shape)))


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
    return _anchor_value(anchor, ends)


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
        node.meta = dict(self.arg.meta)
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
    if any(piece in behind for piece in pieces):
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


@dataclass(frozen=True)
class NormalizationResult:
    """What one ``normalize_group`` call chose.

    Attributes:
        iteration_shape: The group's iteration shape.
        input_shapes: Each reshaped input -> its traced and boundary shape.
        output_shapes: Each output's returned and traced shape.
    """

    iteration_shape: Shape
    input_shapes: Dict[str, Tuple[Shape, Shape]]
    output_shapes: Tuple[Tuple[Shape, Shape], ...]


@dataclass
class NormalizationConfig:
    """Configuration for :func:`normalize_group`.

    Attributes:
        require_contiguous_inputs: Under ``"reshape"``, reject an input with
            no view of its boundary shape instead of copying it.
        parent_shape_method: The parent op, ``"view"`` or ``"reshape"``,
            that reshapes inputs to the boundary and outputs back.
    """

    require_contiguous_inputs: bool = True
    parent_shape_method: str = "view"

    def __post_init__(self) -> None:
        if self.parent_shape_method not in {"view", "reshape"}:
            raise ValueError("parent_shape_method must be 'view' or 'reshape'")


def normalize_group(
    parent: fx.GraphModule,
    call_node: fx.Node,
    config: Optional[NormalizationConfig] = None,
) -> NormalizationResult:
    """Rewrite fused ``call_node`` and its parent to one iteration shape.

    Each fused group runs one loop nest, so every value must be the
    iteration shape, a broadcast of it, a reduction of it, or its blocks.
    The iteration shape is the strong anchor's (``_strong_anchor``), else
    the widest stream's.  A stream ends at each result's core, beneath a
    trailing relayout or the quantize it is picked from, and at the input
    of each reduction and of each per-block pick (``_streams``); every
    stream from the anchor must read its output in order, once per
    position, and every input a boundary shape row-major, broadcast to the
    iteration shape (exemptions in ``_input_shapes``); a slice of the
    anchor's output reads a part of it, the stream behind it running at
    the slice's shape, and one a matrix op's result does not reach runs at
    its own (``_stream_shape``).  Shape ops move from the child to parent
    views; reductions, pools, slices and cats stay, restated on dims no
    view regroups, with the views a slice of the anchor's output cuts
    (``_views_sliced``); an op no restatement fits runs at its traced
    shapes behind reshapes of its operands; an output relayout that moves
    elements stays, and any other change of a result's shape is undone by a
    parent view.
    The parent changes only after every check, so a rejection leaves it
    intact.  The child carries ``ShapeProp`` values and binds placeholders
    by position.

    Args:
        parent: The graph module holding ``call_node``.
        call_node: The fused ``call_module`` node.
        config: How the parent reshapes inputs and outputs.

    Returns:
        The iteration shape and the shapes moved to the boundary.

    Raises:
        NormalizationError: If the group cannot use one iteration space.
    """
    config = config or NormalizationConfig()
    method = config.parent_shape_method
    child = parent.get_submodule(str(call_node.target))
    placeholders = [n for n in child.graph.nodes if n.op == "placeholder"]
    output_node = next(n for n in child.graph.nodes if n.op == "output")
    returned = output_node.args[0]
    results = (
        list(returned) if isinstance(returned, (tuple, list)) else [returned]
    )
    if not all(isinstance(result, fx.Node) for result in results):
        raise NormalizationError(
            "Only tensor outputs are supported", node=output_node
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
    # A dynamic quantize returned whole returns each of its results.
    counts = [
        len(node.shape) if node.target in DYNAMIC_QUANTIZE_OPS else 1
        for node in results
    ]
    external_shapes = [shape for shape, _ in _returned_tensors(results)]
    traced_data = {
        node: tuple(node.args[0].shape)
        for node in child.graph.nodes
        if node.target in DYNAMIC_QUANTIZE_OPS
    }

    ends, reduced, relayout = _group_streams(child.graph, results, anchor)
    if not ends:
        raise NormalizationError(
            "The group has no stream of one iteration shape",
            node=output_node,
        )
    iteration_shape = tuple(_anchor_value(anchor, ends).shape)
    if anchor is not None:
        streams = [_propagate(anchor, end, anchor) for end in ends]
        if all(stream is None for stream in streams):
            raise NormalizationError(
                "The fused output does not depend on the strong anchor",
                node=anchor,
            )
        for stream in streams:
            if stream is None or _reads_a_part(stream, iteration_shape):
                continue
            boundary = _boundary_shape(stream, iteration_shape, anchor)
            if boundary != iteration_shape:
                raise NormalizationError(
                    "The tail changes the order or multiplicity of the "
                    "anchor-produced stream",
                    node=anchor,
                )
    read_again = _read_anchor_inputs_again(child, anchor, ends, iteration_shape)
    # A second read takes the input's own argument.
    for again, original in read_again:
        arg_of[again] = arg_of[original]
    placeholders = [n for n in child.graph.nodes if n.op == "placeholder"]
    call_args = [arg_of[placeholder] for placeholder in placeholders]
    input_shapes = _input_shapes(
        placeholders, anchor, ends, reduced, iteration_shape
    )

    # The value each placeholder takes once the parent's views run.
    views = {}
    inputs = {}
    for index, (placeholder, arg) in enumerate(zip(placeholders, call_args)):
        inputs[placeholder] = getattr(arg, "value", arg)
        shape, boundary = input_shapes.get(placeholder.name, (None, None))
        if shape == boundary:
            continue
        views[index] = boundary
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

    _rewrite_child(child, anchor, relayout, inputs)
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
        for index, boundary in views.items():
            view = parent.graph.call_function(
                _RELAYOUT_OPS[method], (args[index], list(boundary))
            )
            # Shallow copy: a deepcopy would touch a FakeTensor ``val``.
            view.meta = dict(args[index].meta)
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
    )
