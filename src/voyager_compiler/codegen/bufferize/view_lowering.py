"""Fold view-like glue ops into ``voyager.subview`` windows.

Runs at the end of ``bufferize_graph``, on the bufferized graph: the nests
and their output allocs exist, and emit resolves every reference through
the graph itself (sub-graph placeholders bind positionally), so rewiring
here reaches everything the builders made.

``aten.select`` / ``aten.slice`` (read side): a select of a dim with only
extent-1 dims before it, and a slice of step 1 along any dim
(``is_read_in_place``: one run of the source, or equal runs a fixed pitch
apart), are pure addressing -- replace the op with a ``voyager.subview``
and emit folds the window into each consumer's ``TensorBoxRef``.  A
select on an extent-1 dim and a whole-extent slice are already nops
(``is_nop``); any other select or slice stays an op, unless only stores
write through it: a store writes each element where its window names it,
so a written slice is a window of any step.

A window of another window in one graph (a tile of a slot), or of a view
of one (a slice read as heads, then cut again), is restated over the
buffer the first window windows, presented at the dims the view regroups
it into, when the region is one window of that buffer; a fold whose
region is not stays an op, and a builder's window that is not raises.
A view of a window a region reads as an operand (a loop's, a branch's, a
fused kernel's) is restated so too, as a window of that buffer presented at
the view's dims.  Emit then writes each window of a graph as it is given,
and composes only a region operand's window it binds
(``emit._compose_window``).

``aten.cat`` (write side): when every dim before the join dim has extent
1, each source occupies one contiguous window of the result.  Allocate the
result once,
then point each source's storage at its window: a source produced by a
nest has its output alloc *replaced* by the window, so the nest stores
straight into the join buffer -- zero copies.  A nest whose output reaches
the join through a reshape keeps storing at its own shape, so it takes the
window reshaped back to it; a source with no alloc to redirect (a
parameter) is host-copied into its window with ``insert(clone(src),
window)``, the sanctioned buffer-to-buffer move.

``aten.copy_`` (write side): a training program ends by writing each
result into a buffer that outlives it -- a gradient, a parameter, an
optimizer moment.  That is a one-source join whose window is the whole
destination: the producing nest's output alloc is redirected into it, so
the nest stores straight into the destination and the copy goes.  A model's
state write is the same join.  A copy that cannot fold (another name reads
the buffer while the nest stores, the source is an input) stays a host
``copy_``, which the emitter writes into its destination.

``aten.index_put_`` (write side): a KV-cache store writes one contiguous
run of positions -- ``arange(start, start + n)``, a constant or with a
runtime ``start``, or a one-element ``full`` -- so it is a ``copy_`` into
the cache's window there, and folds like one, in every graph of the model
(a decode fold stores inside a ``cond`` branch).  A source with no alloc to
redirect is host-copied into the window.
"""

import math
import operator
from typing import NamedTuple, Optional

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.bufferize.ops import MemoryLevel
from voyager_compiler.codegen.node_info import (
    FUNCTIONAL_WRITES,
    composed_window_offset,
    index_write,
    is_nop,
    is_read_in_place,
    names_before_write,
    reads_before_write,
    store_destination,
    viewed_buffer,
)
from voyager_compiler.shape_prop import (
    fetch_attr,
    get_arg_value,
    set_node_value,
)

_ALLOC = torch.ops.voyager.alloc.default
_AS_STRIDED = torch.ops.aten.as_strided.default
_ARANGE = torch.ops.aten.arange.start_step
_CAT = torch.ops.aten.cat.default
_CLONE = torch.ops.aten.clone.default
_COND = torch.ops.higher_order.cond
# Ops that allocate a tensor and write nothing into it.
_EMPTY = (torch.ops.aten.empty.memory_format, torch.ops.aten.empty_like.default)
_COPY = torch.ops.aten.copy_.default
_FULL = torch.ops.aten.full.default
_INSERT = torch.ops.voyager.insert.default
_RESHAPE = torch.ops.aten.reshape.default
_SELECT = torch.ops.aten.select.int
_INDEX_PUT = torch.ops.aten.index_put.default
_INDEX_PUT_ = torch.ops.aten.index_put_.default
_SLICE_SCATTER = torch.ops.aten.slice_scatter.default
_SLICE = torch.ops.aten.slice.Tensor
_SUBVIEW = torch.ops.voyager.subview.default
_WHILE_LOOP = torch.ops.higher_order.while_loop


def lower_views(model: GraphModule) -> GraphModule:
    """Rewrite foldable ``select`` / ``slice`` / ``cat`` / ``copy_``
    nodes, and every graph's foldable ``index_put_``, into subview windows,
    once the functional writes are stores (``_store_writes``,
    ``_store_cond``).  A window carries the logical (quantized) dtype of
    the buffer it views, so its bytes are sized like the buffer's.  A write
    that does not fold stays a host op writing its destination in place.  A
    window over a view of another window is restated over that window's
    buffer (``_restate_windows``).

    Raises:
        NotImplementedError: A write names no buffer (``_written_root``),
            or a builder windows a window, or a view of one, in a region
            no one window of the buffer names.
    """
    writable = _copied_back(model.graph)
    for cond in model.graph.find_nodes(op="call_function", target=_COND):
        _store_cond(model, cond, writable)
    _store_writes(model, writable)
    for node in list(model.graph.nodes):
        if node.op != "call_function":
            continue
        if node.target is _SELECT:
            _fold_select(model, node)
        elif node.target is _SLICE:
            _fold_slice(model, node)
        elif node.target is _CAT:
            _fold_join(model, node)
        elif node.target is _COPY:
            _fold_copy(model, node)
    for gm in model.modules():
        if not isinstance(gm, GraphModule):
            continue
        _restate_windows(gm)
        for node in list(gm.graph.nodes):
            if node.op == "call_function" and node.target is _INDEX_PUT_:
                _fold_index_put(gm, node)
            elif (destination := store_destination(node)) is not None:
                # A write left to the control processor must still name
                # the buffer it writes.
                _written_root(node, destination)
        gm.graph.lint()
    return model


def _leading_unit_dims(shape, dim) -> bool:
    return all(s == 1 for s in shape[:dim])


def _read_past_store(source: Node, node: Node) -> bool:
    """Whether a write into the buffer ``source`` names stands between
    ``node``, a piece of ``source`` a host op takes, and a read of ``node``: a
    store into a name of the buffer, or a ``cond`` taking one, which may write
    it in place (``_store_cond``).  As a window of the buffer, ``node`` would
    show the read the written contents; as the host op it is, it copies them
    where it stands."""
    root = _buffer_root(source)
    if root is None:
        return False
    order = {n: i for i, n in enumerate(node.graph.nodes)}
    writes = [
        order[user]
        for name in names_before_write(root)
        for user in name.users
        if order[user] > order[node]
        and (store_destination(user) is name or user.target is _COND)
    ]
    return bool(writes) and any(
        order[reader] > min(writes) for reader in reads_before_write(node)
    )


def _fold_select(model: GraphModule, node: Node) -> None:
    source, dim, index = node.args
    value = getattr(source, "value", None)
    if not isinstance(value, torch.Tensor):
        return
    shape = list(value.shape)
    dim = dim + len(shape) if dim < 0 else dim
    index = index + shape[dim] if index < 0 else index
    # An extent-1 dim is a pure rename (``is_nop``); a non-unit dim ahead
    # of the selected one makes the bytes several disjoint runs, which one
    # window cannot express.
    if shape[dim] == 1 or not _leading_unit_dims(shape, dim):
        return
    if _read_past_store(source, node):
        return
    offsets = [0] * len(shape)
    offsets[dim] = index
    sizes = list(shape)
    sizes[dim] = 1
    graph = model.graph
    with graph.inserting_before(node):
        subview = graph.call_function(
            _SUBVIEW,
            (source, offsets, sizes, [1] * len(shape)),
            {"squeeze_dim": [dim]},
        )
    set_node_value(subview, node.value)
    subview.meta["dtype"] = source.meta.get("dtype")
    if not _restate(graph, subview):
        graph.erase_node(subview)
        return
    node.replace_all_uses_with(subview)
    graph.erase_node(node)


def _fold_slice(model: GraphModule, node: Node) -> None:
    source = node.args[0]
    dim = get_arg_value(node, 1, "dim", 0)
    start = get_arg_value(node, 2, "start")
    end = get_arg_value(node, 3, "end")
    step = get_arg_value(node, 4, "step", 1)
    value = getattr(source, "value", None)
    # A runtime bound names a window the reference cannot carry statically.
    if not isinstance(value, torch.Tensor):
        return
    if isinstance(start, Node) or isinstance(end, Node):
        return
    shape = list(value.shape)
    dim = dim + len(shape) if dim < 0 else dim
    extent = shape[dim]
    start = 0 if start is None else (start + extent if start < 0 else start)
    end = extent if end is None else (end + extent if end < 0 else end)
    start = max(0, min(start, extent))
    end = max(start, min(end, extent))
    # A whole-extent slice is already a nop (``is_prunable_op``).
    if (start, end, step) == (0, extent, 1):
        return
    # A read takes a window of step 1 in place (``is_read_in_place``).  A
    # store writes each element where the window names it, so a slice only
    # written through is a window of any stride.
    written = bool(node.users) and all(
        store_destination(user) is node for user in node.users
    )
    if not written and not is_read_in_place(node):
        return
    if _read_past_store(source, node):
        return
    offsets = [0] * len(shape)
    offsets[dim] = start
    strides = [1] * len(shape)
    strides[dim] = step
    graph = model.graph
    with graph.inserting_before(node):
        subview = graph.call_function(
            _SUBVIEW, (source, offsets, list(node.value.shape), strides)
        )
    set_node_value(subview, node.value)
    subview.meta["dtype"] = source.meta.get("dtype")
    if not _restate(graph, subview):
        graph.erase_node(subview)
        return
    node.replace_all_uses_with(subview)
    graph.erase_node(node)


class _Dim(NamedTuple):
    """One dim of a window stated over a buffer's presented dims: the
    dim's extent in the presentation, the window's offset, size and step
    along it, and the dim of the window's source it stands for (``None``
    for a dim the source does not present: one the window squeezes, or a
    unit dim it takes one element of)."""

    extent: int
    offset: object
    size: int
    stride: int
    source_dim: Optional[int]


def _window_under(node: Node) -> Optional[Node]:
    """The ``voyager.subview`` ``node`` is, or whose result it regroups
    through order-preserving views (reshapes, squeezes, unsqueezes);
    ``None`` when ``node`` is neither."""
    while (
        node.op == "call_function"
        and node.target is not _AS_STRIDED
        and is_nop(node)
    ):
        node = node.args[0]
    if node.op != "call_function" or node.target is not _SUBVIEW:
        return None
    return node


def _presented_dims(window: Node, shape) -> Optional[list]:
    """``window``, a ``voyager.subview``, as ``_Dim``s over its source's
    buffer presented so that the window's dims are ``shape``, the dims a
    view of the window regroups it into; ``None`` when no presentation of
    the buffer makes the regrouped region one window of it.

    A window dim the view keeps is kept.  Window dims the view merges or
    splits are one run of the buffer only when every one but the first
    spans its whole extent at step 1; the run splits into the view's dims
    when its length and its start are whole multiples of the inner dims'
    span, and the buffer is presented with the run's dims so split.
    """
    extents = list(window.args[0].value.shape)
    offsets, sizes, strides = (list(arg) for arg in window.args[1:4])
    squeezed = set(get_arg_value(window, 4, "squeeze_dim", ()))
    kept = [d for d in range(len(sizes)) if d not in squeezed]
    dims = []
    i = j = 0

    def carry(d, source_dim):
        dims.append(
            _Dim(extents[d], offsets[d], sizes[d], strides[d], source_dim)
        )

    position = 0
    while i < len(kept) or j < len(shape):
        d = kept[i] if i < len(kept) else None
        # The squeezed dims ahead of ``d`` stay in place.
        while position < len(sizes) and (d is None or position < d):
            if position in squeezed:
                carry(position, None)
            position += 1
        if d is not None and j < len(shape) and sizes[d] == shape[j]:
            carry(d, j)
            i, j, position = i + 1, j + 1, d + 1
            continue
        if d is not None and sizes[d] == 1:
            carry(d, None)
            i, position = i + 1, d + 1
            continue
        if j < len(shape) and shape[j] == 1:
            dims.append(_Dim(1, 0, 1, 1, j))
            j += 1
            continue
        if d is None or j >= len(shape):
            return None
        # The fewest window dims and view dims of one element count.
        i_end, j_end = i + 1, j + 1
        run, wanted = sizes[d], shape[j]
        while run != wanted:
            if run < wanted and i_end < len(kept):
                run *= sizes[kept[i_end]]
                i_end += 1
            elif wanted < run and j_end < len(shape):
                wanted *= shape[j_end]
                j_end += 1
            else:
                return None
        merged = kept[i:i_end]
        if merged != list(range(merged[0], merged[-1] + 1)):
            return None
        if any(strides[m] != 1 for m in merged) or not isinstance(
            offsets[d], int
        ):
            return None
        if any(offsets[m] != 0 or sizes[m] != extents[m] for m in merged[1:]):
            return None
        span = math.prod(extents[m] for m in merged)
        start = offsets[d] * math.prod(extents[m] for m in merged[1:])
        inner = math.prod(shape[j + 1 : j_end])
        if span % inner or start % inner:
            return None
        dims.append(_Dim(span // inner, start // inner, shape[j], 1, j))
        for k in range(j + 1, j_end):
            dims.append(_Dim(shape[k], 0, shape[k], 1, k))
        i, j, position = i_end, j_end, merged[-1] + 1
    while position < len(sizes):
        if position in squeezed:
            carry(position, None)
        position += 1
    return dims


def _restate(graph, node: Node) -> bool:
    """Restate ``node``, a ``voyager.subview`` of another window or of a
    view of one, over that window's buffer (``_presented_dims``), in place:
    its source becomes the buffer, reshaped to the presentation when it
    differs, and its window the composition of the two.  A window of a
    buffer is left as it is.

    Returns:
        False when the region is no one window of the buffer, else True.
    """
    carried = _window_under(node.args[0])
    if carried is None:
        return True
    shape = list(node.args[0].value.shape)
    dims = _presented_dims(carried, shape)
    if dims is None:
        return False
    offsets, sizes, strides = (list(arg) for arg in node.args[1:4])
    squeezed = set(get_arg_value(node, 4, "squeeze_dim", ()))
    window = []
    for dim in dims:
        if dim.source_dim is None:
            window.append((dim.offset, dim.size, dim.stride, True))
            continue
        j = dim.source_dim
        offset = composed_window_offset(dim.offset, offsets[j], dim.stride)
        if offset is None:
            return False
        window.append(
            (offset, sizes[j], dim.stride * strides[j], j in squeezed)
        )
    viewed = node.args[0]
    buffer = carried.args[0]
    presented = [dim.extent for dim in dims]
    source = buffer
    if presented != list(buffer.value.shape):
        with graph.inserting_before(node):
            source = graph.call_function(_RESHAPE, (buffer, presented))
        set_node_value(source, buffer.value.reshape(presented))
        source.meta["dtype"] = buffer.meta.get("dtype")
    # ``squeeze_dim`` positional, as the builders' slot picks have it, so
    # the sync pass reads a window that picks one slot as that slot.
    node.args = (
        source,
        [w[0] for w in window],
        [w[1] for w in window],
        [w[2] for w in window],
        [k for k, w in enumerate(window) if w[3]],
    )
    node.kwargs = {}
    # The window keeps the logical dtype of what it reads: its own, else the
    # window it replaces, else its buffer's.
    logical = (
        node.meta.get("dtype")
        or carried.meta.get("dtype")
        or buffer.meta.get("dtype")
    )
    if logical is not None:
        node.meta["dtype"] = logical
    # The views and the window the region was read through, once nothing
    # else reads them.
    while viewed is not buffer and not viewed.users:
        source = viewed.args[0]
        graph.erase_node(viewed)
        viewed = source
    return True


def _restate_windows(gm: GraphModule) -> None:
    """Restate each window of ``gm`` over another window, or a view of
    one, over that window's buffer (``_restate``), so emit reads every
    window of the graph as one window of its buffer; and each view of a
    window a region reads (``_restate_region_operand``).

    Raises:
        NotImplementedError: A window's region is no one window of the
            buffer: the builder that cut it must cut it so.
    """
    graph = gm.graph
    for node in list(graph.nodes):
        if node.target is _SUBVIEW:
            if not _restate(graph, node):
                raise NotImplementedError(
                    f"'{node.name}' windows {node.args[0].name}, a view of "
                    f"the window '{_window_under(node.args[0]).name}', in a "
                    "region no one window of its buffer names"
                )
        elif _window_under(node) is not None:
            _restate_region_operand(graph, node)


def _restate_region_operand(graph, view: Node) -> None:
    """Have each region reading ``view``, a view of a window, as an operand
    -- a loop, a ``cond``, a fused kernel -- read it as one window of the
    window's buffer presented at the view's dims (``_restate``), so a
    window the region cuts of it composes with the window emit carries
    into the region (``emit._compose_window``).  A view whose region is
    no one window of the buffer is left as it is."""
    regions = [
        user
        for user in view.users
        if user.op == "call_module" or user.target in (_WHILE_LOOP, _COND)
    ]
    if not regions:
        return
    shape = list(view.value.shape)
    with graph.inserting_after(view):
        window = graph.call_function(
            _SUBVIEW, (view, [0] * len(shape), shape, [1] * len(shape))
        )
    set_node_value(window, view.value)
    window.meta["dtype"] = view.meta.get("dtype")
    for region in regions:
        region.replace_input_with(view, window)
    if not _restate(graph, window):
        window.replace_all_uses_with(view)
        graph.erase_node(window)


def _storage_of(node):
    """The builder-created output ``alloc`` whose bytes ``node`` names, walked
    through result handles and views; ``None`` when there is none to redirect
    (a parameter, a window onto part of a buffer -- one an earlier join
    already placed -- or a shape this walk does not cover)."""
    while isinstance(node, Node):
        if node.op != "call_function":
            return None
        if node.target is _ALLOC:
            return node
        if node.target is _SUBVIEW and (
            node.value.numel() != node.args[0].value.numel()
        ):
            return None
        if node.target is operator.getitem:
            src, index = node.args
            if isinstance(src, Node) and src.target is _WHILE_LOOP:
                carried = list(src.args[2])
                if index < len(carried):
                    node = carried[index]
                    continue
            return None
        if node.target is _SUBVIEW or is_nop(node):
            node = node.args[0]
            continue
        return None
    return None


def _fold_join(model: GraphModule, node: Node) -> None:
    sources = list(node.args[0])
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    value = getattr(node, "value", None)
    if not isinstance(value, torch.Tensor):
        return
    out_shape = list(value.shape)
    rank = len(out_shape)
    dim = dim + rank if dim < 0 else dim
    if not _leading_unit_dims(out_shape, dim):
        return
    values = [getattr(s, "value", None) for s in sources]
    if any(
        not isinstance(v, torch.Tensor)
        or len(v.shape) != rank
        or v.dtype != value.dtype
        for v in values
    ):
        return
    dtypes = {s.meta.get("dtype") for s in sources}
    if len(dtypes) != 1:
        return
    dtype = dtypes.pop()
    # A shared producer cannot land in two windows at once.
    targets = [_storage_of(s) for s in sources]
    redirected = [t for t in targets if t is not None]
    if len(set(redirected)) != len(redirected):
        return

    graph = model.graph
    ordered = list(graph.nodes)
    order = {n: i for i, n in enumerate(ordered)}
    anchors = [t if t is not None else s for t, s in zip(targets, sources)]
    first = min(anchors, key=lambda n: order[n])

    # The cat's storage, alive from the first producer's stores onward.
    # Space rides positionally: ``annotate_tensor_spaces`` reads ``args[2]``.
    with graph.inserting_before(first):
        buf = graph.call_function(
            _ALLOC, (out_shape, value.dtype, int(MemoryLevel.DRAM), 0)
        )
    set_node_value(buf, value)
    buf.meta["dtype"] = dtype
    if (scope := first.meta.get("scope")) is not None:
        buf.meta["scope"] = scope

    offset = 0
    last = buf
    for s, t, v in zip(sources, targets, values):
        offsets = [0] * rank
        offsets[dim] = offset
        sizes = list(v.shape)
        offset += v.shape[dim]
        with graph.inserting_after(last):
            window = graph.call_function(
                _SUBVIEW, (buf, offsets, sizes, [1] * rank)
            )
        set_node_value(window, v)
        window.meta["dtype"] = dtype
        last = window
        if t is not None:
            last = _redirect(graph, t, window, before=last.next)
        else:
            with graph.inserting_before(node):
                clone = graph.call_function(_CLONE, (s,))
                graph.call_function(_INSERT, (clone, window))
            set_node_value(clone, v)
            clone.meta["dtype"] = dtype

    node.replace_all_uses_with(buf)
    graph.erase_node(node)


def _redirect(graph, storage: Node, window: Node, before: Node) -> Node:
    """Point the output alloc ``storage`` at ``window``, so the nest that
    stores into it stores into the window: reshaped back to the alloc's
    shape, inserted before ``before``, when the two differ.  Returns the node
    the nest now stores into."""
    dest = window
    if tuple(storage.value.shape) != tuple(window.value.shape):
        with graph.inserting_before(before):
            dest = graph.call_function(
                _RESHAPE, (window, list(storage.value.shape))
            )
        set_node_value(dest, storage.value)
        dest.meta["dtype"] = window.meta.get("dtype")
    storage.replace_all_uses_with(dest)
    graph.erase_node(storage)
    return dest


def _space(buffer: Node) -> int:
    """The memory level a buffer root lives in: an ``alloc``'s level
    argument; an input or a weight is in DRAM."""
    if buffer.target is _ALLOC:
        return get_arg_value(buffer, 2, "space", int(MemoryLevel.DRAM))
    return int(MemoryLevel.DRAM)


def _written_root(node: Node, dst: Node) -> Node:
    """The buffer ``node`` writes through ``dst`` (``_buffer_root``).

    Raises:
        NotImplementedError: ``dst`` names no buffer -- a value an op
            computes into storage of its own -- so the write would land
            in a copy.
    """
    root = _buffer_root(dst)
    if root is None:
        raise NotImplementedError(
            f"'{node.name}' ({node.target}) writes '{dst.name}', which names "
            f"no buffer but a value an op computes: the write would land in "
            f"a copy"
        )
    return root


def _fold_empty(node: Node) -> None:
    """Make an ``empty`` an ``alloc``: storage of its shape and dtype in
    DRAM, which a scatter into it may then store into."""
    value = node.value
    node.target = _ALLOC
    node.args = (list(value.shape), value.dtype, int(MemoryLevel.DRAM), 0)
    node.kwargs = {}


def _buffer_root(node: Node) -> Optional[Node]:
    """The buffer ``node`` names -- an input, a weight or state, or an
    ``alloc`` -- through windows, reshapes and stores; ``None`` for a value
    an op computes into storage of its own."""
    root = node
    while root.target is _SUBVIEW or is_nop(root) or store_destination(root):
        root = store_destination(root) or root.args[0]
    if root.op in ("get_attr", "placeholder") or root.target is _ALLOC:
        return root
    return None


def _store_scatter(gm: GraphModule, node: Node, writable) -> None:
    """Make scatter ``node`` (``FUNCTIONAL_WRITES``) a store into the buffer
    its input names, when that buffer is one the graph may write -- an ``alloc``
    it made, or a buffer or input of ``writable``, by target -- and nothing
    reads its old contents, under any name (``reads_before_write``), after
    ``node``: an ``index_put_`` of the same indices, or a ``copy_`` into the
    window a ``slice`` / ``select`` names.  Its result is the buffer then.  Any
    other scatter stays a host op computing the new contents into storage of its
    own."""
    base, *rest = node.args
    root = _buffer_root(base)
    if root is None or (
        root.target is not _ALLOC and root.target not in writable
    ):
        return
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    if any(
        order[reader] > order[node] for reader in reads_before_write(root, node)
    ):
        return
    _copy_host_views(gm, root, node)
    graph = gm.graph
    if node.target is _INDEX_PUT:
        with graph.inserting_before(node):
            store = graph.call_function(_INDEX_PUT_, node.args, node.kwargs)
    else:
        src, *window = rest
        view_op = _SLICE if node.target is _SLICE_SCATTER else _SELECT
        with graph.inserting_before(node):
            view = graph.call_function(view_op, (base, *window))
            store = graph.call_function(_COPY, (view, src))
        set_node_value(view, src.value)
        view.meta["dtype"] = base.meta.get("dtype")
    set_node_value(store, base.value)
    store.meta["dtype"] = base.meta.get("dtype")
    # The scatter's result is the whole buffer, which a store through a
    # window does not return.
    node.replace_all_uses_with(store if node.target is _INDEX_PUT else base)
    graph.erase_node(node)


def _written_placeholder(node: Node) -> Optional[Node]:
    """The placeholder whose contents ``node``, a branch's result, is:
    the placeholder itself, or a chain of scatters into it; else ``None``."""
    while node.op == "call_function" and node.target in FUNCTIONAL_WRITES:
        node = node.args[0]
    return node if node.op == "placeholder" else None


def _store_cond(model: GraphModule, cond: Node, writable) -> None:
    """Make ``cond`` write its operands in place when each of its results
    is, in both branches, the written contents of one operand that the
    graph may write (an ``alloc``, or a buffer or input of ``writable``):
    the branches' scatters become stores (``_store_writes``), each
    result's readers read that operand, and the branches return nothing.
    A ``cond`` returning anything else is left as it is."""
    branches = [fetch_attr(model, handle.target) for handle in cond.args[1:3]]
    operands = cond.args[3]
    positions = []
    for branch in branches:
        placeholders = branch.graph.find_nodes(op="placeholder")
        (results,) = branch.graph.output_node().args
        if not isinstance(results, (tuple, list)):
            return
        written = [_written_placeholder(r) for r in results]
        if None in written:
            return
        positions.append([placeholders.index(p) for p in written])
    if not positions[0] or positions[0] != positions[1]:
        return
    for position in positions[0]:
        root = _buffer_root(operands[position])
        if root is None or (
            root.target is not _ALLOC and root.target not in writable
        ):
            return
    for branch in branches:
        placeholders = branch.graph.find_nodes(op="placeholder")
        _store_writes(branch, {placeholders[p].target for p in positions[0]})
        branch.graph.output_node().args = ((0,),)
        branch.recompile()
    for result in list(cond.users):
        result.replace_all_uses_with(operands[positions[0][result.args[1]]])
        model.graph.erase_node(result)
    set_node_value(cond, (0,))


def _store_writes(gm: GraphModule, writable) -> None:
    """Make each ``empty`` of ``gm`` an ``alloc`` and each scatter a store
    (``_store_scatter``, into an ``alloc`` or a buffer or input of
    ``writable``), in program order, then drop each copy of a buffer's
    contents back into itself: what the stores left of the functional
    writes."""
    for node in list(gm.graph.nodes):
        if node.op != "call_function":
            continue
        if node.target in _EMPTY:
            _fold_empty(node)
        elif node.target in FUNCTIONAL_WRITES:
            _store_scatter(gm, node, writable)
        elif node.target is _COPY:
            root = _buffer_root(node.args[0])
            if root is not None and _buffer_root(node.args[1]) is root:
                node.replace_all_uses_with(node.args[0])
                gm.graph.erase_node(node)


def _copied_back(graph) -> set:
    """The targets of the buffers and inputs ``graph`` copies its final
    contents back into (``functionalize_buffer_writes``): the ones a store
    may write."""
    return {
        node.args[0].target
        for node in graph.find_nodes(op="call_function", target=_COPY)
        if node.args[0].op in ("get_attr", "placeholder")
    }


def _fold_copy(model: GraphModule, node: Node) -> None:
    """Make ``copy_(dst, src)``'s producer store into ``dst``.

    Folds when ``src`` is a nest's output of ``dst``'s shape and dtype, in
    the memory ``dst`` lives in, ``dst`` is its buffer, a contiguous view of
    it or a window of it (a store writes each element where the window names
    it, at any stride), and nothing reads or writes the buffer ``dst``
    views, under any name, between that nest's first store and the copy,
    other than through a window disjoint from ``dst``
    (``_disjoint_windows``).  The nest may read ``dst`` itself, as an
    update does: it reads each tile before storing over it.  ``dst`` and
    the views it is named through are moved ahead of the nest's first
    store when they stand after it.
    """
    dst, src = node.args
    storage = _storage_of(src)
    value = getattr(src, "value", None)
    dst_value = getattr(dst, "value", None)
    root = _written_root(node, dst)
    if (
        storage is None
        or _space(storage) != _space(root)
        or not isinstance(value, torch.Tensor)
        or not isinstance(dst_value, torch.Tensor)
        or value.shape != dst_value.shape
        or value.dtype != dst_value.dtype
        or not (dst_value.is_contiguous() or dst.target is _SUBVIEW)
    ):
        return
    graph = model.graph
    order = {n: i for i, n in enumerate(graph.nodes)}
    first_store = min(storage.users, key=order.__getitem__)
    if any(
        order[first_store] < order[user] < order[node]
        and (viewed_buffer(user) is not name or store_destination(user))
        and not _disjoint_windows(name, dst, root)
        for name in names_before_write(root, node)
        for user in name.users
    ):
        return
    # The names ``dst`` is reached through from its buffer, which the nest
    # must see before its first store.
    chain = [dst]
    while chain[0] is not root:
        chain.insert(0, viewed_buffer(chain[0]))
    late = [name for name in chain if order[name] > order[first_store]]
    # A store on the way writes where it stands, and an operand computed
    # after the first store cannot move ahead of it.
    if any(store_destination(name) is not None for name in late) or any(
        order[operand] > order[first_store]
        for name in late
        for operand in name.all_input_nodes
        if operand not in chain
    ):
        return
    scope = first_store.meta.get("scope")
    for name in late:
        first_store.prepend(name)
        if scope is not None:
            name.meta["scope"] = scope
    _copy_host_views(model, root, first_store)
    _redirect(graph, storage, dst, before=first_store)
    node.replace_all_uses_with(dst)
    graph.erase_node(node)
    # The views that named the result for the copy are unread now.
    while src is not storage and is_nop(src) and not src.users:
        source = src.args[0]
        graph.erase_node(src)
        src = source


def _static_window(name: Node, root: Node):
    """``(offsets, sizes)`` of the window of ``root`` that ``name`` names: a
    unit-step ``subview`` of ``root`` with static bounds, seen through nops;
    ``None`` for any other name."""
    while is_nop(name):
        name = name.args[0]
    if name.target is not _SUBVIEW or name.args[0] is not root:
        return None
    offsets, sizes, strides = name.args[1:4]
    if any(not isinstance(o, int) for o in offsets) or any(
        s != 1 for s in strides
    ):
        return None
    return offsets, sizes


def _disjoint_windows(first: Node, second: Node, root: Node) -> bool:
    """Whether the names ``first`` and ``second`` of buffer ``root`` name
    windows that share no element (``_static_window``): along some dim
    their runs do not meet."""
    windows = [_static_window(first, root), _static_window(second, root)]
    if None in windows:
        return False
    (offsets_a, sizes_a), (offsets_b, sizes_b) = windows
    return any(
        a + size_a <= b or b + size_b <= a
        for a, size_a, b, size_b in zip(offsets_a, sizes_a, offsets_b, sizes_b)
    )


def _run_start(model: GraphModule, index: Node, length: int):
    """The first position of ``index`` when it names ``length`` consecutive
    ascending positions -- an int, or the scalar node a runtime start is --
    else ``None``.  A folded constant is judged by the one call its
    producer graph computes it with, never by its contents; one with no
    producer names no run."""
    if not isinstance(index, Node):
        return None
    if index.op == "get_attr":
        producer = index.meta.get("producer")
        if not isinstance(producer, GraphModule):
            return None
        (output,) = producer.graph.find_nodes(op="output")
        call = output.args[0]
        if not isinstance(call, Node) or call.op != "call_function":
            return None
        numel = fetch_attr(model, index.target).numel()
        return _call_run_start(call, length, numel)
    if index.op != "call_function":
        return None
    return _call_run_start(index, length, index.value.numel())


def _call_run_start(call: Node, length: int, numel: int):
    """The first position ``call`` names when it is an ``arange`` of step 1
    over ``numel`` == ``length`` positions, or a ``full`` naming one, else
    ``None``."""
    if call.target is _FULL and length == 1:
        return call.args[1]
    if call.target is not _ARANGE:
        return None
    bounds = list(call.args)
    step = bounds[2] if len(bounds) > 2 else 1
    if step != 1 or numel != length:
        return None
    return bounds[0]


def _in_layer(node) -> bool:
    """Whether scalar ``node`` can be computed inside a layer: a literal, a
    scalar operand of the graph (a ``cond`` branch's), or arithmetic on
    those.  A scalar read out of a tensor is not: the core reads only
    scratchpad cells, and a layer run alone has no other layer's scalars."""
    if not isinstance(node, Node):
        return True
    if isinstance(getattr(node, "value", None), torch.Tensor):
        return False
    if node.op == "placeholder":
        return True
    return node.op == "call_function" and all(
        _in_layer(arg) for arg in node.all_input_nodes
    )


def _scalar_copy(node, before: Node, scope, copies: dict):
    """``node`` recomputed just before ``before``, in its layer (``scope``):
    scalar arithmetic is copied there with the arithmetic it reads, so a run
    of that layer alone computes it.  A scalar read out of a tensor (an
    ``_local_scalar_dense``), a tensor, a ``get_attr``, a placeholder or a
    literal is read where it is: the core reads only scratchpad cells, so
    such a read stays in the prelude the emitter evaluates."""
    if not isinstance(node, Node) or node.op != "call_function":
        return node
    if any(
        isinstance(getattr(arg, "value", None), torch.Tensor)
        for arg in [node, *node.all_input_nodes]
    ):
        return node
    if node not in copies:
        args = [_scalar_copy(a, before, scope, copies) for a in node.args]
        with before.graph.inserting_before(before):
            copy = before.graph.call_function(node.target, tuple(args))
        copy.meta = dict(node.meta)
        if hasattr(node, "value"):
            set_node_value(copy, node.value)
        if scope is not None:
            copy.meta["scope"] = scope
            # Kept apart from the same scalar computed elsewhere.
            copy.meta["layer_local"] = True
        copies[node] = copy
    return copies[node]


def _is_torch_view(node: Node) -> bool:
    """Whether torch runs ``node`` as a view of its operand: an ATen op whose
    result aliases an input (``permute``, ``slice``, ``reshape``)."""
    schema = getattr(node.target, "_schema", None)
    if node.op != "call_function" or schema is None:
        return False
    return any(
        ret.alias_info is not None and not ret.alias_info.is_write
        for ret in schema.returns
    )


def _copy_host_views(gm: GraphModule, root: Node, write: Node) -> None:
    """Keep the old contents of ``root``'s buffer, which a fold now writes
    in place at ``write``, in each host copy taken of them before it.

    Where a name of the buffer is read by a torch view that the program gives
    a buffer of its own (``viewed_buffer`` is ``None``: a ``permute``, a
    strided ``slice``), the program copies the old contents, but the executed
    graph still aliases the buffer -- through that view and every torch view
    of it, nops included (an ``unsqueeze`` of a ``slice``).  Each such view
    read after ``write`` is read through a clone of it instead (of each
    piece, for an op of several results such as ``split``): a copy in the
    executed graph, and in the program a name of the same buffer
    (``is_nop``)."""
    graph = gm.graph
    order = {n: i for i, n in enumerate(graph.nodes)}
    pending = [
        user
        for name in names_before_write(root, write)
        for user in name.users
        if (
            order[user] < order[write]
            and _is_torch_view(user)
            and viewed_buffer(user) is None
        )
    ]
    seen = set()
    while pending:
        view = pending.pop()
        if view in seen:
            continue
        seen.add(view)
        pieces = [view]
        if isinstance(getattr(view, "value", None), (list, tuple)):
            pieces = [p for p in view.users if p.target is operator.getitem]
        for piece in pieces:
            readers = list(piece.users)
            if not any(order[reader] > order[write] for reader in readers):
                pending += [r for r in readers if _is_torch_view(r)]
                continue
            with graph.inserting_after(piece):
                copy = graph.call_function(
                    _CLONE,
                    (piece,),
                    {"memory_format": torch.contiguous_format},
                )
            set_node_value(copy, piece.value.clone())
            copy.meta["dtype"] = piece.meta.get("dtype")
            for reader in readers:
                reader.replace_input_with(piece, copy)


def _fold_index_put(gm: GraphModule, node: Node) -> None:
    """Make ``index_put_`` ``node``, storing ``src`` at positions ``index``
    along ``dim`` of ``dst`` (``index_write``), store into ``dst``'s window
    at those positions, when they are one ascending run from a start that
    is not negative: a constant one, or one the graph computes, which as a
    cache's position never is.

    The window is a ``subview`` of ``dst``, strided where ``dst`` has
    non-unit dims ahead of ``dim``.  ``src``'s producer stores into it, as
    for ``copy_``, when its output alloc has the window's shape and dtype,
    lives where ``dst`` does, and nothing reads ``dst``'s buffer under any
    name between that producer's first store and the copy; otherwise
    ``src`` is host-copied into the window.  A runtime start is a scalar the
    graph computes, recomputed in the storing layer from the tensors it is
    read from, so that layer run alone has it.
    """
    write = index_write(node)
    if write is None:
        return
    dst, dim, index, src = write
    root = _written_root(node, dst)
    value = getattr(src, "value", None)
    dst_value = getattr(dst, "value", None)
    if not isinstance(value, torch.Tensor) or not isinstance(
        dst_value, torch.Tensor
    ):
        return
    rank = dst_value.dim()
    dim = dim + rank if dim < 0 else dim
    if value.dim() != rank or any(
        value.shape[d] != dst_value.shape[d] for d in range(rank) if d != dim
    ):
        return
    start = _run_start(gm, index, value.shape[dim])
    # A runtime start the storing layer cannot compute stays a host store,
    # as does one counting from the end.
    if start is None or not _in_layer(start):
        return
    if isinstance(start, int) and start < 0:
        return

    graph = gm.graph
    order = {n: i for i, n in enumerate(graph.nodes)}
    storage = _storage_of(src)
    redirect = (
        storage is not None
        and _space(storage) == _space(root)
        and tuple(storage.value.shape) == tuple(value.shape)
        and value.dtype == dst_value.dtype
    )
    if redirect:
        first_store = min(storage.users, key=order.__getitem__)
        redirect = not any(
            order[first_store] < order[user] < order[node]
            for name in names_before_write(root, node)
            for user in name.users
        )
    # The window stands in the layer that stores into it, just before its
    # first store, and a runtime start is recomputed there.
    anchor = first_store if redirect else node
    _copy_host_views(gm, root, anchor)
    scope = anchor.meta.get("scope")
    start = _scalar_copy(start, anchor, scope, {})
    # A ``get_attr`` belongs to no layer: one standing later moves to the top.
    if dst.op == "get_attr" and order[dst] > order[anchor]:
        head = next(n for n in graph.nodes if n.op != "placeholder")
        if head is not dst:
            head.prepend(dst)

    offsets = [0] * rank
    offsets[dim] = start
    with graph.inserting_before(anchor):
        window = graph.call_function(
            _SUBVIEW, (dst, offsets, list(value.shape), [1] * rank)
        )
    set_node_value(window, value)
    window.meta["dtype"] = dst.meta.get("dtype")
    if scope is not None:
        window.meta["scope"] = scope
    if redirect:
        _redirect(graph, storage, window, before=first_store)
    else:
        with graph.inserting_before(node):
            clone = graph.call_function(_CLONE, (src,))
            graph.call_function(_INSERT, (clone, window))
        set_node_value(clone, value)
        clone.meta["dtype"] = src.meta.get("dtype")
    node.replace_all_uses_with(dst)
    graph.erase_node(node)
    # The views that named the result for the copy are unread now.
    while redirect and src is not storage and is_nop(src) and not src.users:
        source = src.args[0]
        graph.erase_node(src)
        src = source
