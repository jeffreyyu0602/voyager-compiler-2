"""Concrete DRAM and Scratchpad addresses for a bufferized FX graph.

Bufferization tags every tensor node with ``meta['space']`` and fixes which
memory each value lives in; this pass only decides addresses, reuse and pool
sizes. A Local buffer gets no address (the target places it), and a Register
``alloc`` is a hardware counter, whose id the sync pass assigns.

* **DRAM**: the inputs and weights are laid out one after another with no
  reuse; the intermediate buffers (the DRAM ``voyager.alloc`` activations and
  the tensors the host materializes) are packed after them by
  ``_greedy_best_fit``, so buffers of disjoint lifetimes share addresses.
* **Scratchpad**: every on-chip buffer is an explicit ``voyager.alloc``,
  packed by the same allocator across region boundaries, above
  ``config.scratchpad_offset``. A pipelined alloc of ``num_slots`` slots is
  contiguous: slot ``i`` sits at ``base + i * slot_stride``, so the slot a
  step writes can stay a runtime index. On a banked config a buffer with a
  searched bank partition (``meta['bank_group']``) is placed with its group
  in whole banks, each pipeline slot in its own bank(s).

An address is a ``Segment`` on each buffer root, ``meta['memory']`` (DRAM)
or ``meta['scratchpad']``, plus ``meta['slot_count']`` and
``meta['slot_stride']`` on a pipelined one. A tile has no address of its
own: it is named by the buffer it lives in.
"""

import bisect
import logging
import math
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.bufferize.ops import UNPIPELINED, MemoryLevel
from voyager_compiler.codegen.bufferize.utils import (
    collect_codebook_nodes,
    voyager,
)
from voyager_compiler.codegen.node_info import (
    is_view,
    passed_whole,
    placeholder_nodes,
    store_destination,
    subgraph_module,
    tensor_alloc_bytes,
    viewed_buffer,
    window_read_tail,
)
from voyager_compiler.codegen.shared_weights import StoredWeights
from voyager_compiler.shape_prop import get_arg_value

logger = logging.getLogger(__name__)

_ALLOC = voyager.alloc.default
_COPIES = (voyager.async_load.default, voyager.async_store.default)
_INSERT = voyager.insert.default
_WHILE_LOOP = torch.ops.higher_order.while_loop
_COND = torch.ops.higher_order.cond
_COMMIT = torch.ops.higher_order.commit
_WITH_SCRATCH = torch.ops.higher_order.with_scratch
# Position of ``num_slots`` in ``alloc``'s schema.
_SLOTS_ARG = 3

# How many of the buffers live at the peak a capacity error lists.
_SHOWN_PEAK_BUFFERS = 12


@dataclass
class Segment:
    """The byte range ``[start, end)`` that ``node`` holds in a memory.

    ``start`` is truncated toward zero and ``end`` rounded up to an integer,
    with a warning when either was not one already.

    Raises:
        ValueError: If ``end`` lies before ``start``.
    """

    start: Union[float, int]
    end: Union[float, int]
    memory_space: Optional[int] = None
    node: Optional[Node] = None

    def __post_init__(self) -> None:
        start = int(self.start)
        end = math.ceil(self.end)
        if start != self.start:
            logger.warning(
                "Segment start %r is not an integer. Rounding to %d.",
                self.start,
                start,
            )
        if end != self.end:
            logger.warning(
                "Segment end %r is not an integer. Rounding up to %d.",
                self.end,
                end,
            )
        if end < start:
            raise ValueError(
                f"Segment end ({end}) is less than start ({start})."
            )
        self.start = start
        self.end = end


@dataclass
class MemoryPlan:
    """The pool sizes ``plan_memory`` used, in bytes."""

    dram_bytes: int
    scratchpad_bytes: int


# ---------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------


def node_regions(gm: GraphModule, node: Node) -> List[Tuple[GraphModule, list]]:
    """The subgraphs ``node`` runs, each with the operands bound to its
    placeholders, in program order.

    A ``while_loop`` runs its body (not its cond_fn) on the carried values
    followed by the extra operands, a ``cond`` runs both branches on one
    operand list, a ``commit`` or ``with_scratch`` runs its region on
    ``args[1:]``, and a fused ``call_module`` runs its module on its args.
    Any other node, and a handle that names no subgraph, contributes none.

    Args:
        gm: The graph module that holds ``node`` and its subgraphs.
        node: A node of ``gm``.

    Returns:
        ``[(subgraph, operands), ...]``.
    """
    if node.op == "call_module":
        targets = [node.target]
        operands = list(node.args)
    elif node.op != "call_function":
        return []
    elif node.target is _WHILE_LOOP:
        extra = list(node.args[3]) if len(node.args) > 3 else []
        targets = [node.args[1].target]
        operands = list(node.args[2]) + extra
    elif node.target is _COND:
        targets = [node.args[1].target, node.args[2].target]
        operands = list(node.args[3]) if len(node.args) > 3 else []
    elif node.target in (_COMMIT, _WITH_SCRATCH):
        targets = [node.args[0].target]
        operands = list(node.args[1:])
    else:
        return []
    regions = []
    for target in targets:
        sub = subgraph_module(gm, target)
        if sub is not None:
            regions.append((sub, operands))
    return regions


def _val(node) -> Optional[torch.Tensor]:
    """The tensor ``node`` produces, or ``None`` for a tuple or non-tensor.

    The size comes from ``node.value``, the shape the emitter declares, never
    from ``meta['val']``, which keeps the export-time shape after a pass
    reshapes the node.
    """
    if not isinstance(node, Node):
        return None
    value = getattr(node, "value", None)
    return value if isinstance(value, torch.Tensor) else None


def alloc_slots(node) -> int:
    """The software-pipeline depth of an ``alloc`` (the slots its leading
    dimension holds); ``UNPIPELINED`` for every other node."""
    if (
        not isinstance(node, Node)
        or node.op != "call_function"
        or node.target is not _ALLOC
    ):
        return UNPIPELINED
    return int(get_arg_value(node, _SLOTS_ARG, "num_slots", UNPIPELINED))


def _payload_bytes(node: Node, numel: int, config) -> int:
    """The allocated bytes of ``numel`` elements of ``node`` at its logical
    (quantized) dtype, aligned to ``config.scratchpad_word_bytes``.

    A Scratchpad tensor also reserves the tail of its last vector beat, since
    the datapath stores in whole beats; the DMA writes DRAM byte-exact.
    """
    dtype = node.meta.get("dtype") or _val(node).dtype
    if node.meta.get("space") == "Scratchpad":
        lanes = config.vector_lanes
    else:
        lanes = None
    return tensor_alloc_bytes(numel, dtype, config.scratchpad_word_bytes, lanes)


def _slot_stride(node: Node, config) -> int:
    """The byte distance between adjacent slots of a pipelined ``alloc``: the
    allocated size of one slot's payload, the ``numel // slots`` elements
    behind the leading slot dimension."""
    return _payload_bytes(node, _val(node).numel() // alloc_slots(node), config)


def _nbytes(node: Node, config) -> int:
    """The allocated bytes of ``node``'s tensor; a pipelined ``alloc`` is
    ``slots`` aligned payloads, so every slot starts on an aligned boundary.

    Raises:
        ValueError: If ``node`` produces no tensor.
    """
    value = _val(node)
    if value is None:
        raise ValueError(f"{node} has no sized value to allocate memory for")
    slots = alloc_slots(node)
    if slots:
        return slots * _slot_stride(node, config)
    return _payload_bytes(node, value.numel(), config)


def _align_up(value: int, alignment: int) -> int:
    """``value`` rounded up to a multiple of ``alignment``."""
    return math.ceil(value / alignment) * alignment


# ---------------------------------------------------------------------------
# Greedy best-fit shared-object allocator
# ---------------------------------------------------------------------------


class _Request(NamedTuple):
    """A block to place: ``size`` bytes at a multiple of ``align``, live from
    schedule step ``birth`` to ``death`` inclusive."""

    key: object
    size: int
    birth: int
    death: int
    align: int


def _greedy_best_fit(
    requests: List[_Request],
) -> Tuple[Dict[object, int], int]:
    """Place each block at the lowest aligned offset clear of every placed
    block whose lifetime overlaps its own.

    Blocks are placed largest first (ties: earliest birth, then request
    order), the greedy-by-size offset planner: blocks of disjoint lifetimes
    collapse onto the same low addresses, so the high-water mark approaches
    the peak concurrent demand.

    Args:
        requests: The blocks; each ``key`` is unique.

    Returns:
        ``({key: offset}, high-water mark in bytes)``.
    """
    # The placed blocks as (start, end, birth, death), in address order.
    placed: List[Tuple[int, int, int, int]] = []
    offsets: Dict[object, int] = {}
    total = 0
    by_size = sorted(requests, key=lambda r: (-r.size, r.birth))
    for request in by_size:
        offset = 0
        for start, end, birth, death in placed:
            if birth > request.death or request.birth > death:
                continue
            if _align_up(offset, request.align) + request.size <= start:
                break
            offset = max(offset, end)
        offset = _align_up(offset, request.align)
        end = offset + request.size
        bisect.insort(placed, (offset, end, request.birth, request.death))
        offsets[request.key] = offset
        total = max(total, end)
    return offsets, total


# ---------------------------------------------------------------------------
# DRAM
# ---------------------------------------------------------------------------


def _is_param(node: Node, gm: GraphModule, codebooks: set, stored: set) -> bool:
    """Whether ``node`` is a weight that owns DRAM storage: a ``get_attr`` of
    a tensor, a constant export lifted among them, but not a subgraph
    handle, or a codebook / qmap or scalar scale the program only reads
    (those are passed whole); a tensor in ``stored``, the buffers the
    program stores into, owns its storage like any buffer, a scalar too."""
    if node.op != "get_attr":
        return False
    if subgraph_module(gm, node.target) is not None:
        return False
    if node in stored:
        return True
    return not passed_whole(node, codebooks)


def _stored_buffers(model: GraphModule, buffer_of: Dict[Node, Node]) -> set:
    """The buffers ``model`` stores into, in any region: an ``insert``'s or
    a copy's destination, or a host store's
    (``store_destination``)."""
    stored = set()
    for node in _walk(model):
        if node.target is _INSERT or node.target in _COPIES:
            destination = node.args[1]
        else:
            destination = store_destination(node)
        if isinstance(destination, Node):
            stored.add(buffer_of.get(destination, destination))
    return stored


def _is_dram_buffer(node: Node) -> bool:
    """Whether ``node`` owns an intermediate DRAM buffer: a DRAM ``alloc``,
    or a tensor the host produces in DRAM (a ``pad`` to the hardware
    unrolling, a copy) that a loop then loads tiles from. A view owns no
    bytes of its own."""
    if node.op != "call_function" or node.meta.get("space") != "DRAM":
        return False
    if node.target is _ALLOC:
        return True
    return _val(node) is not None and viewed_buffer(node) is None


# A program of a set already planned: its bufferized graph and the flat
# inputs it was compiled on.
Planned = Tuple[GraphModule, Sequence[torch.Tensor]]


def _held_segments(
    planned: Sequence[Planned], stored: Optional[StoredWeights]
) -> Tuple[Dict[object, Segment], int]:
    """Where the programs ``planned`` keep each tensor of the set they
    hold (``_held_key``).

    Args:
        planned: The programs of the set planned so far.
        stored: The set's record of its tensors.

    Returns:
        ``(segments, top)``: ``_held_key`` -> ``Segment`` of every input and
        ``get_attr`` buffer they placed in DRAM, the first program's
        address of one several hold; and the end of the DRAM any of them
        uses.
    """
    segments = {}
    top = 0
    for graph, inputs in planned:
        for node, tensor in zip(placeholder_nodes(graph), inputs):
            key = _held_key(graph, node, stored, tensor)
            if "memory" in node.meta:
                segments.setdefault(key, node.meta["memory"])
        for node in graph.graph.find_nodes(op="get_attr"):
            key = _held_key(graph, node, stored)
            if "memory" in node.meta and key is not None:
                segments.setdefault(key, node.meta["memory"])
        top = max(top, graph.meta["memory_plan"].dram_bytes)
    return segments, top


def _held_key(
    graph: GraphModule,
    node: Node,
    stored: Optional[StoredWeights],
    tensor=None,
):
    """Which tensor of the set does ``node`` of program ``graph`` hold?

    A graph input is the tensor the caller passes: two programs read one
    input when the caller hands them one tensor, as a training step's
    programs share a parameter.  A buffer (a ``get_attr``) the set records
    as one of its tensors for ``graph`` (``StoredWeights.members``) is the
    tensor of its name, which names one tensor in the whole set.  ``None``
    for any other buffer, one the compile made (a builder's constant):
    the program's own, whatever its name, as is every buffer of a program
    compiled alone (no ``stored``).
    """
    if node.op == "placeholder":
        return ("input", id(tensor))
    if stored is None or not stored.is_member(graph, node):
        return None
    return ("buffer", node.name)


def _plan_dram(
    model: GraphModule,
    buffer_of: Dict[Node, Node],
    positions: Dict[Node, int],
    config,
    inputs: Sequence[torch.Tensor],
    planned: Sequence[Planned],
    stored_weights: Optional[StoredWeights],
) -> int:
    """Place every DRAM tensor of ``model`` and write ``meta['memory']``.

    An input or weight an earlier program of the set holds -- the same
    tensor, known as ``_held_key`` says -- takes that program's address.
    The other inputs and weights come next, above all DRAM an earlier
    program uses, one after another.
    The intermediate buffers follow, packed by ``_greedy_best_fit`` over
    their lifetimes: from the node that defines one to the last top-level
    node that reads any of its names. A buffer inside a ``cond`` branch (a
    split cache's fold) takes the ``cond``'s step.

    Args:
        model: The bufferized graph.
        buffer_of: ``buffer_identity``'s map from a name to its buffer.
        positions: The step of each top-level node.
        config: The accelerator, which sets each buffer's size.
        inputs: The flat inputs ``model`` is compiled on.
        planned: The programs of its set planned before it.
        stored_weights: The set's record of its tensors.

    Returns:
        The DRAM bytes used, up to the end of the highest address.

    Raises:
        ValueError: ``model`` holds a tensor an earlier program holds, at a
            different size.
    """
    codebooks = collect_codebook_nodes(model)
    stored = _stored_buffers(model, buffer_of)
    step = dict(positions)
    persistent: List[Node] = []
    intermediates: List[Node] = []
    for node in model.graph.nodes:
        if node.op == "placeholder" or _is_param(
            node, model, codebooks, stored
        ):
            if _val(node) is not None:
                persistent.append(node)
        elif _is_dram_buffer(node):
            intermediates.append(node)
        elif node.target is _COND:
            for branch, _operands in node_regions(model, node):
                for inner in branch.graph.nodes:
                    if _is_dram_buffer(inner):
                        intermediates.append(inner)
                        step[inner] = step[node]

    # A read through any name of a buffer (a reshape, the getitem of a loop
    # result) keeps it alive; a while_loop reading it keeps it live for the
    # whole loop.
    death = {buffer: step[buffer] for buffer in intermediates}
    for node in model.graph.nodes:
        for operand in node.all_input_nodes:
            root = buffer_of.get(operand, operand)
            if root in death:
                death[root] = max(death[root], step[node])

    held, offset = _held_segments(planned, stored_weights)
    tensors = dict(zip(placeholder_nodes(model), inputs))
    for node in persistent:
        size = _nbytes(node, config)
        key = _held_key(model, node, stored_weights, tensors.get(node))
        segment = None if key is None else held.get(key)
        if segment is None:
            start, end = offset, offset + size
            offset = end
        elif segment.end - segment.start != size:
            raise ValueError(
                f"{node.name} takes {size} bytes but {segment.node} holds "
                f"the same tensor in {segment.end - segment.start}"
            )
        else:
            start, end = segment.start, segment.end
        node.meta["memory"] = Segment(start, end, MemoryLevel.DRAM, node)

    sizes = {buffer: _nbytes(buffer, config) for buffer in intermediates}
    requests = []
    for buffer in intermediates:
        request = _Request(
            buffer, sizes[buffer], step[buffer], death[buffer], 1
        )
        requests.append(request)
    placed, intermediate_bytes = _greedy_best_fit(requests)
    for buffer in intermediates:
        start = offset + placed[buffer]
        end = start + sizes[buffer]
        buffer.meta["memory"] = Segment(start, end, MemoryLevel.DRAM, buffer)
    return offset + intermediate_bytes


# ---------------------------------------------------------------------------
# Schedule and buffer identity
# ---------------------------------------------------------------------------


def _walk(gm: GraphModule):
    """Yield every node of ``gm`` in execution order, each followed by the
    nodes of the regions it runs (``node_regions``)."""
    for node in gm.graph.nodes:
        yield node
        for sub, _operands in node_regions(gm, node):
            yield from _walk(sub)


def timestamps(model: GraphModule) -> Dict[Node, int]:
    """The global execution step of every node, in ``_walk`` order, so a
    region's nodes fall inside the span of the node that runs it.  The map
    iterates its nodes in that order."""
    return {node: i for i, node in enumerate(_walk(model))}


def buffer_identity(model: GraphModule) -> Dict[Node, Node]:
    """The buffer each node names; a node absent from the map names itself.

    A view names the buffer it views (a slot ``subview``, a reshape, the
    ``getitem`` of a loop result). A region's placeholder names the buffer of
    the operand bound to it (``node_regions``), and each result of a
    ``while_loop`` body names the carried buffer it returns, written in
    place. Only a tensor is a buffer: a name bound to a scalar (a carried
    cursor or count) names nothing. Every rule maps a later name to an
    earlier one, so one pass in program order resolves them all.

    Args:
        model: The bufferized graph.

    Returns:
        ``{name: buffer root}``.

    Raises:
        ValueError: If a node would name two different buffers.
    """
    buffer_of: Dict[Node, Node] = {}

    def bind(alias: Node, source) -> None:
        # Two carried scalars may share the body's value: neither is bound.
        if _val(source) is None:
            return
        owner = buffer_of.get(source, source)
        if buffer_of.setdefault(alias, owner) is not owner:
            raise ValueError(
                f"'{alias.name}' names two buffers, '{buffer_of[alias].name}' "
                f"and '{owner.name}': they would have to be one"
            )

    def walk(gm: GraphModule) -> None:
        for node in gm.graph.nodes:
            viewed = viewed_buffer(node)
            if viewed is not None:
                bind(node, viewed)
            for sub, operands in node_regions(gm, node):
                for placeholder, operand in zip(
                    placeholder_nodes(sub), operands
                ):
                    bind(placeholder, operand)
                if node.target is _WHILE_LOOP:
                    results = sub.graph.output_node().args[0]
                    if not isinstance(results, (list, tuple)):
                        results = [results]
                    for result, carried in zip(results, node.args[2]):
                        bind(result, carried)
                walk(sub)

    walk(model)
    return buffer_of


# ---------------------------------------------------------------------------
# Scratchpad
# ---------------------------------------------------------------------------


@dataclass
class _Buf:
    """A Scratchpad buffer.

    Attributes:
        size: Its allocated bytes, those of ``largest``.
        birth: The first step a tile of it is defined.
        death: The last step any of its names is read.
        tiles: The names that own its bytes, in schedule order: every
            Scratchpad name except the views.
        largest: The first tile of the largest size.
        group: ``(scope, bank_group)`` of its searched bank group, or
            ``None`` for one the tile search left loose. ``scope`` is the
            per-splice nest tag, so two nests spliced from one cached build
            never share a group.
        position: Its place in its group's layout order, as the tile
            search laid the group out (``meta['bank_group_position']``).
    """

    size: int
    birth: int
    death: int
    tiles: List[Node]
    largest: Node
    group: Optional[tuple]
    position: int


def _buffer_lifetimes(
    order: Dict[Node, int], buffer_of: Dict[Node, Node], config
) -> Dict[Node, _Buf]:
    """Every Scratchpad buffer, by root, with its size and lifetime.

    A view names its buffer but neither sizes it nor starts its life (a slot
    ``select`` is one tile of a slot several tiles deep); a use of any name,
    view or not, extends the life.

    Args:
        order: ``timestamps``' global execution order.
        buffer_of: ``buffer_identity``'s map from a name to its buffer.
        config: The accelerator, which sets each buffer's size.

    Returns:
        ``{root: _Buf}``, in schedule order of the roots' first names.
    """
    names: Dict[Node, List[Node]] = {}
    for node in order:
        names.setdefault(buffer_of.get(node, node), []).append(node)

    bufs: Dict[Node, _Buf] = {}
    for root, aliases in names.items():
        tiles = []
        for alias in aliases:
            in_scratchpad = alias.meta.get("space") == "Scratchpad"
            if in_scratchpad and viewed_buffer(alias) is None:
                tiles.append(alias)
        if not tiles:
            continue
        sizes = [_nbytes(tile, config) for tile in tiles]
        size = max(sizes)
        largest = tiles[sizes.index(size)]
        birth = min(order[tile] for tile in tiles)
        death = birth
        for alias in aliases:
            for user in alias.users:
                if user in order:
                    death = max(death, order[user])
        group = None
        position = 0
        for tile in tiles:
            bank_group = tile.meta.get("bank_group")
            if bank_group is not None:
                group = (tile.meta.get("scope"), bank_group)
                position = tile.meta["bank_group_position"]
                break
        bufs[root] = _Buf(size, birth, death, tiles, largest, group, position)
    return bufs


def _moved_by_dma(node: Node) -> bool:
    """Whether every use of ``node``, through views of it, is a DMA."""
    return all(
        _moved_by_dma(user) if is_view(user) else user.target in _COPIES
        for user in node.users
    )


def _read_tails(
    model: GraphModule,
    buffer_of: Dict[Node, Node],
    bufs: Dict[Node, _Buf],
    config,
) -> Dict[Node, int]:
    """The bytes a vector fetch may read past the end of each Scratchpad
    buffer through one of its windows (``window_read_tail``), by root.

    Only the scratchpad's top makes such a read matter: past it some builds
    decode no slave, and the read never completes.  Every window a node
    other than a DMA reads or writes is counted as the fetch reads it; a
    DMA moves it byte-exact.  Only a window in the last slot of a pipelined
    buffer can run past the buffer.

    Args:
        model: The bufferized graph.
        buffer_of: ``buffer_identity``'s map from a name to its buffer.
        bufs: ``_buffer_lifetimes``' buffers.
        config: The accelerator; a vector holds ``vector_lanes`` elements.
    """
    tails: Dict[Node, int] = {}
    for node in _walk(model):
        if node.target is not torch.ops.voyager.subview.default:
            continue
        root = buffer_of.get(node, node)
        if root not in bufs or _moved_by_dma(node):
            continue
        view, value = _val(node), _val(root)
        # A view of another tensor than its buffer's holds no offset in it.
        if view.untyped_storage()._cdata != value.untyped_storage()._cdata:
            continue
        first = view.storage_offset() - value.storage_offset()
        last = first + sum(
            (size - 1) * stride
            for size, stride in zip(view.shape, view.stride())
        )
        if first < 0 or last >= value.numel():
            continue
        largest = bufs[root].largest
        slots = alloc_slots(largest) or 1
        elements = value.numel() // slots
        slot = last // elements
        if slot < slots - 1:
            continue
        tail = window_read_tail(
            view.shape,
            view.stride(),
            first - slot * elements,
            largest.meta.get("dtype") or _val(largest).dtype,
            bufs[root].size // slots,
            config.scratchpad_word_bytes,
            config.vector_lanes,
        )
        if tail:
            tails[root] = max(tails.get(root, 0), tail)
    return tails


def _plan_scratchpad(
    bufs: Dict[Node, _Buf], config, tails: Dict[Node, int]
) -> Tuple[int, int, int]:
    """Pack every Scratchpad buffer with ``_greedy_best_fit`` and write
    ``meta['scratchpad']`` on each of its tiles.

    Each on-chip buffer is an explicit ``alloc``, so simultaneously-live
    slots are distinct buffers and land at distinct addresses. On a banked
    config the buffers of one bank group are placed together: side by side
    in a slot region rounded up to whole banks, in the order the tile search
    laid the group out (``_Buf.position``), the region repeated once per
    slot of the group's deepest member (a shallower member occupies the
    first region only), the group at a bank-aligned base. Slot ``s`` of
    every member thus sits in its own whole bank(s), and a loose buffer
    disjoint from the group in address is disjoint from it in banks. A
    grouped pipelined tile gets ``meta['bank_group_stride']``, the region's
    size. Addresses start at ``config.scratchpad_offset``.

    A read past a buffer's end (``tails``) lands on the scratchpad's next
    bytes, harmless unless it runs past the top: a plan where one does is
    packed again with each block grown by the bytes read past it, the room
    the tile search reserves for it (``banks.group_banks``).

    Args:
        bufs: ``_buffer_lifetimes``' buffers.
        config: The accelerator.
        tails: ``_read_tails``' bytes read past each buffer's end.

    Returns:
        ``(bytes used including the reserved offset, blocks placed, bank
        groups)``.
    """
    bank = config.scratchpad_bank_bytes
    groups: Dict[tuple, List[Node]] = {}
    if bank:
        for root, buf in bufs.items():
            if buf.group is not None:
                groups.setdefault(buf.group, []).append(root)
    grouped = set()
    for roots in groups.values():
        grouped.update(roots)

    # Per group: the slot region's size, the slots of its deepest member,
    # each member's (offset in the region, payload of one slot, slots), and
    # its lifetime.
    layouts = {}
    for key, roots in groups.items():
        members = {}
        offset = 0
        depth = 1
        for root in sorted(roots, key=lambda root: bufs[root].position):
            largest = bufs[root].largest
            slots = alloc_slots(largest)
            if slots:
                payload = _slot_stride(largest, config)
            else:
                payload = bufs[root].size
                slots = 1
            members[root] = (offset, payload, slots)
            offset += payload
            depth = max(depth, slots)
        birth = min(bufs[root].birth for root in roots)
        death = max(bufs[root].death for root in roots)
        layouts[key] = (_align_up(offset, bank), depth, members, birth, death)

    def requests_reading(tails):
        """The blocks to place, each grown by the bytes read past it: a
        member's past its last slot, which runs past the group only from
        the group's last region."""
        requests = [
            _Request(
                root, buf.size + tails.get(root, 0), buf.birth, buf.death, 1
            )
            for root, buf in bufs.items()
            if root not in grouped
        ]
        for key, (region, depth, members, birth, death) in layouts.items():
            ends = [
                offset + payload + (slots - 1) * region + tails.get(root, 0)
                for root, (offset, payload, slots) in members.items()
            ]
            size = max(depth * region, *ends)
            requests.append(
                _Request(("bank_group", key), size, birth, death, bank)
            )
        return requests

    reserved = config.scratchpad_offset
    read = requests_reading(tails)

    def past_top(offsets):
        """The blocks a read runs past the scratchpad's top from."""
        return [
            request.key
            for request in read
            if reserved + offsets[request.key] + request.size
            > config.scratchpad_size
        ]

    requests = requests_reading({})
    offsets, total = _greedy_best_fit(requests)
    if past_top(offsets):
        requests = read
        offsets, total = _greedy_best_fit(requests)
        crossing = past_top(offsets)
        if crossing:
            names = [
                (
                    key.name
                    if isinstance(key, Node)
                    else [root.name for root in layouts[key[1]][2]]
                )
                for key in crossing
            ]
            raise NotImplementedError(
                f"a vector read of {names} runs past the scratchpad top "
                "with no room left to move it: the tile search budgets "
                "only the windows of a kernel's pass list "
                "(pricing.window_read_tails)"
            )

    for root, buf in bufs.items():
        if root in grouped:
            continue
        start = reserved + offsets[root]
        segment = Segment(start, start + buf.size, MemoryLevel.SRAM, root)
        for tile in buf.tiles:
            tile.meta.setdefault("scratchpad", segment)

    for key, (region_bytes, _, members, _, _) in layouts.items():
        base = reserved + offsets[("bank_group", key)]
        for root, (offset, payload, slots) in members.items():
            start = base + offset
            end = start + payload + (slots - 1) * region_bytes
            segment = Segment(start, end, MemoryLevel.SRAM, root)
            for tile in bufs[root].tiles:
                tile.meta.setdefault("scratchpad", segment)
                if alloc_slots(tile):
                    tile.meta["bank_group_stride"] = region_bytes

    return int(total) + reserved, len(requests), len(groups)


def _peak_live_buffers(bufs: Dict[Node, _Buf]) -> Tuple[int, List[_Buf]]:
    """The Scratchpad buffers live at the busiest schedule step.

    Returns:
        ``(their summed bytes, the buffers largest first)``.
    """
    peak_bytes = 0
    peak_live: List[_Buf] = []
    births = sorted({buf.birth for buf in bufs.values()})
    for step in births:
        live = [buf for buf in bufs.values() if buf.birth <= step <= buf.death]
        live_bytes = sum(buf.size for buf in live)
        if live_bytes > peak_bytes:
            peak_bytes = live_bytes
            peak_live = live
    return peak_bytes, sorted(peak_live, key=lambda buf: -buf.size)


def _capacity_error(bufs: Dict[Node, _Buf], needed: int, config) -> ValueError:
    """The error for a Scratchpad plan of ``needed`` bytes that exceeds
    ``config.scratchpad_size``, listing the largest buffers live at the
    peak."""
    peak_bytes, live = _peak_live_buffers(bufs)
    lines = []
    for buf in live[:_SHOWN_PEAK_BUFFERS]:
        tile = buf.largest
        value = _val(tile)
        if value is not None:
            dtype = tile.meta.get("dtype") or value.dtype
            shape = "x".join(str(d) for d in value.shape)
        else:
            dtype = tile.meta.get("dtype") or "?"
            shape = "?"
        lines.append(
            f"    {tile.name}<{shape}x{dtype}>  {buf.size} B  "
            f"[def={buf.birth} last={buf.death}]"
        )
    hidden = len(live) - _SHOWN_PEAK_BUFFERS
    if hidden > 0:
        lines.append(f"    ... (+{hidden} more)")
    detail = "\n".join(lines)
    reserved = config.scratchpad_offset
    if reserved:
        note = f" ({reserved} B of it reserved by scratchpad_offset)"
    else:
        note = ""
    return ValueError(
        f"[plan_memory] scratchpad plan needs {needed} bytes{note} > "
        f"scratchpad_size {config.scratchpad_size}; peak concurrency "
        f"{peak_bytes} B across {len(live)} live scratchpad buffers:"
        f"\n{detail}"
    )


def _stamp_slots(order: Dict[Node, int], config) -> None:
    """Record each pipelined ``alloc``'s depth and slot pitch,
    ``meta['slot_count']`` and ``meta['slot_stride']``.

    The code generator serializes the slot dimension as ``bank_count`` /
    ``bank_stride_bytes`` rather than as a tensor dimension: slot ``s`` sits
    at ``base + s * slot_stride``, so a runtime slot index stays a runtime
    value. A bank-grouped buffer's slots step by its group's slot region
    (``meta['bank_group_stride']``), any other by its own payload.
    """
    for node in order:
        slots = alloc_slots(node)
        if not slots:
            continue
        stride = node.meta.get("bank_group_stride")
        if not stride:
            stride = _slot_stride(node, config)
        node.meta["slot_count"] = slots
        node.meta["slot_stride"] = stride


# ---------------------------------------------------------------------------
# Invariant checker
# ---------------------------------------------------------------------------


class _Live(NamedTuple):
    """A placed buffer for ``_check_overlaps``: live over steps ``[birth,
    death]`` at ``segment``, in bank group ``group`` (``None``: none)."""

    name: str
    birth: int
    death: int
    segment: Segment
    group: Optional[tuple]


def _check_overlaps(arena: str, buffers: List[_Live]) -> None:
    """Warn for every two buffers live at once whose address ranges
    overlap, in ``buffers`` order. Two members of one bank group are exempt:
    their slot-interleaved segments overlap by construction."""
    by_address = sorted(
        range(len(buffers)), key=lambda i: buffers[i].segment.start
    )
    clashes = []
    for rank, i in enumerate(by_address):
        first = buffers[i]
        for later in range(rank + 1, len(by_address)):
            j = by_address[later]
            second = buffers[j]
            # Later buffers start no lower, so none can reach into ``first``.
            if second.segment.start >= first.segment.end:
                break
            if first.group is not None and first.group == second.group:
                continue
            if (
                first.birth <= second.death
                and second.birth <= first.death
                and first.segment.start < second.segment.end
            ):
                clashes.append((min(i, j), max(i, j)))
    for i, j in sorted(clashes):
        first = buffers[i]
        second = buffers[j]
        logger.warning(
            "[MEM_OVERLAP] %s %s [%d,%d) and %s [%d,%d) overlap",
            arena,
            first.name,
            first.segment.start,
            first.segment.end,
            second.name,
            second.segment.start,
            second.segment.end,
        )


def _check_invariants(
    positions: Dict[Node, int], bufs: Dict[Node, _Buf]
) -> None:
    """Warn if two buffers live at once share an address range, per arena.

    A top-level DRAM tensor lives from its node to its last direct reader; a
    Scratchpad buffer over its ``_Buf`` lifetime.
    """
    dram = []
    for node, step in positions.items():
        segment = node.meta.get("memory")
        if (
            segment is None
            or node.meta.get("space") != "DRAM"
            or _val(node) is None
        ):
            continue
        readers = [positions[user] for user in node.users if user in positions]
        last = max([step] + readers)
        dram.append(_Live(node.name, step, last, segment, None))
    _check_overlaps("DRAM", dram)

    scratchpad = []
    for root, buf in bufs.items():
        segments = []
        for tile in buf.tiles:
            if "scratchpad" in tile.meta:
                segments.append(tile.meta["scratchpad"])
        if segments:
            live = _Live(
                root.name, buf.birth, buf.death, segments[0], buf.group
            )
            scratchpad.append(live)
    _check_overlaps("Scratchpad", scratchpad)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def plan_memory(
    model: GraphModule,
    config,
    inputs: Sequence[torch.Tensor] = (),
    planned: Sequence[Planned] = (),
    stored: Optional[StoredWeights] = None,
) -> MemoryPlan:
    """Assign concrete DRAM / Scratchpad addresses to a bufferized FX graph.

    Writes ``meta['memory']`` (DRAM) / ``meta['scratchpad']`` (Scratchpad)
    ``Segment``s on each buffer root, the ``alloc`` that owns the storage,
    plus ``meta['slot_count']`` / ``meta['slot_stride']`` on a pipelined
    one. A tile carries no address: it is named by its buffer (and,
    for a slot, a runtime slot index). ``config.scratchpad_size`` is the
    whole physical scratchpad, ping-pong slots included, and the plan is
    checked against it directly; with no size, the Scratchpad is not
    planned.

    Args:
        model: The bufferized graph.
        config: The accelerator.
        inputs: The flat inputs ``model`` is compiled on, in placeholder
            order, which name the inputs it shares with ``planned``.
        planned: The programs of ``model``'s set planned before it, which
            run on one accelerator one after another: each ``(graph,
            inputs)``.  A tensor of the set one of them holds keeps its
            address, and nothing else of ``model`` overlaps their DRAM.
        stored: The set's record of its tensors (``share_weights``), which
            says which of ``model``'s buffers ``planned`` may hold; None
            for a program compiled alone.

    Returns:
        The DRAM and Scratchpad bytes used.

    Raises:
        ValueError: If the Scratchpad plan exceeds ``scratchpad_size``,
            listing the buffers live at the peak: the tile search has to
            pick smaller tiles; or ``planned`` comes without ``stored``.
    """
    if planned and stored is None:
        raise ValueError(
            "a program planned after others of its set needs the set's "
            "record of its tensors (share_weights)"
        )
    # Both arenas need these: a buffer dies at the last read of any name.
    buffer_of = buffer_identity(model)
    order = timestamps(model)
    positions = {node: i for i, node in enumerate(model.graph.nodes)}

    dram_bytes = _plan_dram(
        model, buffer_of, positions, config, inputs, planned, stored
    )
    bufs = _buffer_lifetimes(order, buffer_of, config)

    capacity = config.scratchpad_size
    scratchpad_bytes = 0
    blocks = 0
    groups = 0
    if capacity is not None:
        tails = _read_tails(model, buffer_of, bufs, config)
        scratchpad_bytes, blocks, groups = _plan_scratchpad(bufs, config, tails)

    _stamp_slots(order, config)
    _check_invariants(positions, bufs)

    if capacity is not None and scratchpad_bytes > capacity:
        raise _capacity_error(bufs, scratchpad_bytes, config)

    logger.info(
        "Memory plan: DRAM=%d bytes, Scratchpad=%d/%s bytes (%d blocks, "
        "%d bank groups)",
        dram_bytes,
        scratchpad_bytes,
        capacity,
        blocks,
        groups,
    )
    return MemoryPlan(dram_bytes, scratchpad_bytes)
