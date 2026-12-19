"""A flash attention on Voyager (``codegen/bufferize/attention.py``):
``VoyagerAttention`` fits the FA3 kernel's buffers against the usable
scratchpad, and ``attention_tile_latency`` scores a tiling the way the
vector unit's tilings are scored (``grid.py``), against the FA3 schedule
instead.
"""

import functools
import math
from collections import Counter

import torch
from torch.fx import Node

from voyager_compiler.codegen.bufferize.attention import (
    ALPHA,
    CONTEXT,
    KEY,
    KEY_SCALE,
    MASK,
    OUTPUT,
    PROBS,
    PROBS_SCALE,
    QUERY,
    QUERY_SCALE,
    RESIDUAL_CONTEXT,
    RESIDUAL_KEY,
    RESIDUAL_MASK,
    RESIDUAL_MAX,
    RESIDUAL_PROBS,
    RESIDUAL_QUERY,
    RESIDUAL_SCORES,
    RESIDUAL_VALUE,
    ROW_TEMP,
    RUNNING_MAX,
    RUNNING_SUM,
    SCORES,
    VALUE,
    VALUE_SCALE,
)
from voyager_compiler.codegen.node_info import (
    get_dtype_width,
    node_dtype_bits,
    tensor_alloc_bytes,
)
from voyager_compiler.codegen.tiling import (
    Cost,
    OpModel,
    PassTiming,
    Placement,
    attention_kv_last,
    attention_mask_dyn,
    attention_operand_shapes,
    pad_head,
    sweep_cycles,
)
from voyager_compiler.hardware_config import dram_cycles
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.shape_prop import get_arg_value

from ..banks import (
    Phase,
    Stream,
    group_buffers,
    phase_cycles,
    phase_loads,
    planned_bank_shares,
)
from .grid import KERNEL_LAUNCH_OVERHEAD, record_writes
from .pricing import request_beats
from .step_program import PassTerms

# The slot of a two-slot buffer the previous and the next FA3 step use,
# beside slot 0, the one a step is priced in (``interior_phase``,
# ``step_layouts``).
OTHER_SLOT = 1


def tensor_bytes(node, shape, config):
    """Bytes one tile of ``node`` occupies on chip, each output sized by
    ``tensor_alloc_bytes`` under ``config``'s bank width and vector lanes.

    Args:
        node: The operand the tile belongs to.
        shape: Its tiled shape -- one per output for a multi-output op.
        config (AcceleratorConfig): The hardware description.
    """
    lanes = config.vector_lanes
    val = node.value
    if isinstance(val, torch.Tensor):
        dtype = node.meta.get("dtype") or val.dtype
        return tensor_alloc_bytes(
            math.prod(shape), dtype, config.scratchpad_word_bytes, lanes
        )
    numel = [math.prod(s) for s in shape]
    dtypes = node.meta.get("dtype") or [None for _ in val]
    return sum(
        tensor_alloc_bytes(
            n, dt or t.dtype, config.scratchpad_word_bytes, lanes
        )
        for t, n, dt in zip(val, numel, dtypes)
    )


def operand_bytes(shape, node):
    """Physical bytes of a tiled operand.  ``shape`` is a single tile shape, or
    a sequence of per-output shapes for a multi-output node, which then pays for
    each output at its own width."""
    bits = node_dtype_bits(node)
    if isinstance(bits, int):
        return math.ceil(math.prod(shape) * bits / 8)
    return sum(math.ceil(math.prod(s) * w / 8) for s, w in zip(shape, bits))


def _mask_once(node, grid):
    """Whether the FA3 kernel loads ``node``'s explicit mask once under
    ``grid``: the walk moves through none of its dims
    (``attention_mask_dyn``)."""
    mask = get_arg_value(node, 3, "attn_mask", None)
    if not isinstance(mask, Node):
        return False
    return not attention_mask_dyn(mask.value.shape[:-2], grid)


def _product_feeds(rows, reduction, columns, config):
    """Row feeds the array takes for a ``rows`` x ``reduction`` by
    ``reduction`` x ``columns`` product: one input row of the array's rows
    per feed, once per column block of the array's columns."""
    ic_dim, oc_dim = config.pe_array_size
    return rows * math.ceil(reduction / ic_dim) * math.ceil(columns / oc_dim)


def vector_passes(node, tiles, config):
    """What does each vector pass of an FA3 step cost at its own rate, by
    its key, ``(elements of its largest tile, whether it quantizes)``: the
    price the builder stamps on the pass (``Cost.passes``), beside its
    share of the bank collisions (``bank_charges``), and
    ``_vector_cycles`` sums?

    Each pass costs a lane group at the bandwidth-bound rate of one bank
    port, at the width of the attention's output, plus its launch, over
    its largest tile: the score tile, the column of the softmax state, the
    output tile, or a split cache's residual's score tile.  Under MX, P's
    quantize over the score tile writes its codes and a block scale per
    lane group as well.
    """
    query = node.args[0]
    tq, head_dim = tiles["query"][-2], tiles["query"][-1]
    tkv = tiles["key"][-1]
    lanes, bpc = config.vector_lanes, config.scratchpad_bytes_per_cycle
    read = request_beats(lanes, node_dtype_bits(node), bpc)

    def price(elements, per_group=read):
        cycles = math.ceil(math.ceil(elements / lanes) * per_group)
        return cycles + KERNEL_LAUNCH_OVERHEAD

    prices = {
        (elements, False): price(elements)
        for elements in (tq * tkv, tq, tq * head_dim)
    }
    if node.kwargs.get("block_size"):
        beat = max(1, round(bpc))
        codes = record_writes(lanes * node_dtype_bits(query), beat)
        prices[(tq * tkv, True)] = price(tq * tkv, max(read, codes + 1))
    residual = get_arg_value(node, 7, "key_residual", None)
    if residual is not None:
        length = tiles["key_residual"][-1]
        prices[(tq * length, False)] = price(tq * length)
    return prices


def _vector_cycles(node, tiles, config):
    """How many cycles does each vector part of an FA3 step take at its own
    rate: ``(softmax, rescale, first softmax, finish)``?

    The softmax chain is the row maximum, the exponentials and the row sum
    over the score tile, and the running max -- the decomposition table's
    ``a + relu(b - a)``, one pass -- the rescale factor and the running sum
    over a column; under MX, P's quantize writes its codes and a block
    scale per lane group.  The rescale is the fused
    rescale-accumulate over the output tile.  A query block's first step
    writes the running sum as its row sum, one column pass fewer, and
    finishes the previous block in the rescale's place: the accumulate and
    the finalize, and a split cache's residual's vector passes -- a softmax
    over its positions between its two products, then the rescale of the
    output.  Each pass is priced by ``vector_passes``.
    """
    tq, head_dim = tiles["query"][-2], tiles["query"][-1]
    tkv = tiles["key"][-1]
    prices = vector_passes(node, tiles, config)
    tile = prices[(tq * tkv, False)]
    rows = prices[(tq, False)]
    out = prices[(tq * head_dim, False)]
    softmax = 3 * tile + 3 * rows
    if node.kwargs.get("block_size"):
        softmax += prices[(tq * tkv, True)]
    rescale = out
    first = softmax - rows
    finish = 2 * out
    residual = get_arg_value(node, 7, "key_residual", None)
    if residual is not None:
        length = tiles["key_residual"][-1]
        finish += 3 * prices[(tq * length, False)]
        finish += 3 * rows + rescale
    return softmax, rescale, first, finish


def interior_phase(node, tiles, config, matrix, on_vector, acc_dtype, head_pad):
    """What does an FA3 step that starts no query block stream, in the
    steady state of its two-unit pipeline?

    One ``banks.Phase``: the builder runs the next step's scores product
    and this step's context product on the array while the vector unit
    runs this step's softmax chain and rescale, so every stream of the
    step shares the step's time, which is the busier unit's own cycles
    (``_vector_cycles``, the products' ``matrix``).  A product the vector
    unit runs, one row at a time (``on_vector``), is the vector unit's
    work, and with a one-row query tile the products are matrix-vector, run
    on the vector unit like any, so the step costs the sum.  The streams:

    - the scores product: the array reads one query row per feed (with
      MX, its block scales a word per block) and the transposed key tile
      and its scales once, and writes the score tile per lane group beside
      the mask add's fetch of the mask tile;
    - the context product: the array reads the previous step's
      probabilities one row per feed and its value tile and scales once,
      writing P@V's result;
    - the softmax chain: it reads the scores for the row max and the
      exponentials, writes the exponentials and reads them back for the
      row sum -- in place under MX, whose quantize then reads the scores
      once more and writes the probabilities' codes and block scales;
    - the rescale: the output and P@V's result read, the output written.

    A step runs in slot 0 of each two-slot buffer, the previous and the
    next step's in slot 1 (``OTHER_SLOT``), where the scores product beside
    it writes; P@V's result is slot 1 of the buffer the output keeps in
    slot 0.  A stream on slot 1 is keyed ``(name, OTHER_SLOT)``, any other
    by its buffer's name (``step_layouts``).  The column passes over the
    softmax state move a column, too little to decide a bank, and stream
    nothing.

    Args:
        node: The attention node.
        tiles: Its operands' tiles (``attention_operand_shapes``).
        config (AcceleratorConfig): The hardware description.
        matrix: Each product's cycles for one step (``scores`` and
            ``context``).
        on_vector: The products the vector unit runs.
        acc_dtype: The dtype its softmax state and scores are kept in.
        head_pad: The head as its tiles hold it.
    """
    query, key, value = node.args[0], node.args[1], node.args[2]
    tq, head_dim = tiles["query"][-2], tiles["query"][-1]
    tkv = tiles["key"][-1]
    lanes, bpc = config.vector_lanes, config.scratchpad_bytes_per_cycle
    ic_dim = config.pe_array_size[0]
    block_size = node.kwargs.get("block_size")
    # P has a buffer of its own under MX (its codes) or when the softmax
    # runs at a dtype the matrix unit cannot take; else S is exponentiated
    # in place.  Under MX the exponentials stay in S, unquantized.
    probs, probs_bits = SCORES, get_dtype_width(acc_dtype)
    if block_size is not None:
        probs, probs_bits = PROBS, node_dtype_bits(query)
    elif acc_dtype != value.value.dtype:
        probs, probs_bits = PROBS, node_dtype_bits(value)
    exponentials = SCORES if block_size is not None else probs
    # The vector passes move a lane group in the beats of the softmax's
    # width, the output's, as their own cycles are priced.
    read = request_beats(lanes, node_dtype_bits(node), bpc)

    def lane_beats(elements):
        return math.ceil(elements / lanes) * read

    tile, out = tq * tkv, tq * head_dim
    scores_feeds = _product_feeds(tq, head_pad, tkv, config)
    context_feeds = _product_feeds(tq, tkv, head_pad, config)
    previous = (probs, OTHER_SLOT)
    # The scores product runs the next step's block.
    scores = [
        Stream(
            QUERY,
            scores_feeds * request_beats(ic_dim, node_dtype_bits(query), bpc),
        ),
        Stream(
            (KEY, OTHER_SLOT),
            request_beats(head_pad * tkv, node_dtype_bits(key), bpc),
        ),
        Stream((SCORES, OTHER_SLOT), lane_beats(tile)),
    ]
    context = [
        Stream(
            previous, context_feeds * request_beats(ic_dim, probs_bits, bpc)
        ),
        Stream(
            (VALUE, OTHER_SLOT),
            request_beats(tkv * head_pad, node_dtype_bits(value), bpc),
        ),
        Stream((CONTEXT, OTHER_SLOT), lane_beats(tq * head_pad)),
        Stream(SCORES, 2 * lane_beats(tile)),
        Stream(exponentials, 2 * lane_beats(tile)),
    ]
    if block_size is not None:
        scale_bits = node_dtype_bits(node.kwargs["query_scale"])
        head_scales = head_pad * tkv / block_size
        scores += [
            Stream(QUERY_SCALE, math.ceil(scores_feeds * ic_dim / block_size)),
            Stream(
                (KEY_SCALE, OTHER_SLOT),
                request_beats(head_scales, scale_bits, bpc),
            ),
        ]
        context += [
            Stream(
                (PROBS_SCALE, OTHER_SLOT),
                math.ceil(context_feeds * ic_dim / block_size),
            ),
            Stream(
                (VALUE_SCALE, OTHER_SLOT),
                request_beats(head_scales, scale_bits, bpc),
            ),
            Stream(SCORES, lane_beats(tile)),
            Stream(PROBS, lane_beats(tile)),
            Stream(PROBS_SCALE, math.ceil(tile / lanes)),
        ]
    mask = get_arg_value(node, 3, "attn_mask", None)
    if isinstance(mask, Node) or get_arg_value(node, 5, "is_causal", False):
        scores.append(Stream((MASK, OTHER_SLOT), lane_beats(tile)))
    rescale = [
        Stream(CONTEXT, 2 * lane_beats(out)),
        Stream((CONTEXT, OTHER_SLOT), lane_beats(out)),
    ]
    softmax, rescale_cycles, _, _ = _vector_cycles(node, tiles, config)
    products = ("scores", "context")
    array = sum(matrix[p] for p in products if p not in on_vector)
    vector = softmax + rescale_cycles
    vector += sum(matrix[p] for p in products if p in on_vector)
    step = max(array, vector) if tq > 1 else array + vector
    return Phase(tuple(scores + context + rescale), step)


def bank_charges(
    node, tiles, config, phase, layouts, steps, boundaries, single_finishes
):
    """What does each vector pass of an FA3 sweep lose to the banks, by its
    key (``vector_passes``)?

    An interior step's phase costs more on the bank layouts than on none
    (``phase_cycles``, averaged over ``layouts``); the search charges that
    excess on every step that starts no query block.  The excess goes to
    the step's vector passes that stream tiles, in proportion to their
    beats: the softmax chain's three passes over the score tile, which
    read or write it four lane groups' beats in all, under MX P's
    quantize, which reads it once and writes the codes and a scale per
    lane group, and the rescale, which reads the output and P@V's result
    and writes the output.  The products' own prices are their searches'
    (the mask add rides the scores product).  A key's charge is spread
    over every pass of that key the sweep runs, the boundary steps'
    included (``_vector_cycles``), so the charges sum to the search's.

    Args:
        node: The attention node.
        tiles: Its operands' tiles (``attention_operand_shapes``).
        config (AcceleratorConfig): The hardware description.
        phase: An interior step's phase (``interior_phase``).
        layouts: The bank layouts its steps meet (``step_layouts``).
        steps: The sweep's steps.
        boundaries: How many of them start a query block.
        single_finishes: How many finishes end a query block of one step,
            which has no P@V to land (``_single_finishes``).

    Returns:
        ``{key: cycles}`` added to each pass of the key.
    """
    tq, head_dim = tiles["query"][-2], tiles["query"][-1]
    tkv = tiles["key"][-1]
    on_layouts = [phase_cycles(phase, shares) for shares in layouts]
    excess = sum(on_layouts) / len(on_layouts) - phase_cycles(phase, None)
    tile, out = (tq * tkv, False), (tq * head_dim, False)
    quantize = (tq * tkv, True)
    lanes = config.vector_lanes
    read = request_beats(
        lanes, node_dtype_bits(node), config.scratchpad_bytes_per_cycle
    )
    groups = math.ceil(tq * tkv / lanes)
    mx = node.kwargs.get("block_size") is not None
    beats = {
        tile: 4 * groups * read,
        out: 3 * math.ceil(tq * head_dim / lanes) * read,
    }
    if mx:
        beats[quantize] = 2 * groups * read + groups
    interior = steps - boundaries
    charged = {
        k: interior * excess * b / sum(beats.values()) for k, b in beats.items()
    }
    # Every pass of each key the sweep runs: an interior step's softmax
    # chain and rescale, a boundary's first softmax and finish.
    runs = Counter()
    runs[tile] += 3 * steps
    runs[out] += interior + 2 * boundaries - single_finishes
    if mx:
        runs[quantize] += steps
    residual = get_arg_value(node, 7, "key_residual", None)
    if residual is not None:
        runs[(tq * tiles["key_residual"][-1], False)] += 3 * boundaries
        runs[out] += boundaries
    return {k: c / runs[k] for k, c in charged.items() if c}


def _single_finishes(node, tiles, grid):
    """How many finishes inside an FA3 sweep end a query block of one step,
    whose output is its P@V's result, with no accumulate
    (``FA3Pipeline._finish``)?  The last block's finish, the epilogue's,
    accumulates whatever its steps.

    Args:
        node: The attention node.
        tiles: Its operands' tiles (``attention_operand_shapes``).
        grid: The FA3 loop grid, ``(*kv_batch, num_q_blocks,
            num_kv_blocks)``.
    """
    query = node.args[0]
    tq, tkv = tiles["query"][-2], tiles["key"][-1]
    if get_arg_value(node, 5, "is_causal", False):
        sq = query.value.shape[-2]
        lasts = [attention_kv_last(q, tq, tkv, sq) for q in range(grid[-2])]
    else:
        lasts = [grid[-1] - 1] * grid[-2]
    return math.prod(grid[:-2]) * lasts.count(0) - (lasts[-1] == 0)


@functools.lru_cache(maxsize=4096)
def step_layouts(groups, buffers, slots, bank_bytes):
    """Which bank layouts do the FA3 kernel's steps meet under bank groups
    ``groups``?  One per parity of the step: the step's slot ``p`` of each
    buffer under its name and the previous step's, ``p + 1``, under
    ``(name, OTHER_SLOT)`` (``banks.planned_bank_shares``; a one-slot
    buffer is in its slot 0 under both).  Cached: the search prices one
    placement under many tilings of its products.

    Args:
        groups: ``Placement.groups``.
        buffers: ``(name, bytes, slots)`` of each buffer
            (``VoyagerAttention.buffers``).
        slots: ``(name, slot count)`` of each buffer.
        bank_bytes: Bytes of a scratchpad bank.
    """
    sizes = tuple((name, size) for name, size, _ in buffers)
    layouts = []
    for parity in range(2):
        layout = dict(
            planned_bank_shares(groups, sizes, slots, bank_bytes, parity)
        )
        other = planned_bank_shares(
            groups, sizes, slots, bank_bytes, parity + 1
        )
        layout.update(
            ((name, OTHER_SLOT), shares) for name, shares in other.items()
        )
        layouts.append(layout)
    return tuple(layouts)


def attention_tile_latency(
    node,
    tiles,
    grid,
    config,
    matrix,
    on_vector,
    bool_mask,
    acc_dtype,
    head_pad,
    layouts,
    read_extents,
):
    """Latency and DRAM traffic of a flash-attention node under a tiling.

    Prices the FA3 schedule (``codegen/bufferize/attention.py``) a step at a
    time.  A step that starts no query block runs in the steady state of
    the array and the vector unit, the next step's scores product
    overlapping this step's softmax (``interior_phase``): the busier unit's
    own cycles or its busiest stream's or bank's beats on the kernel's bank
    layouts, whichever is more (``banks.phase_cycles``), averaged over the
    layouts.  A query block's first step is a boundary: beside the context
    the vector unit runs the softmax, writing the block's fresh running
    sum, and once that context has landed it finishes the previous block
    in the rescale's place -- the accumulate, a split cache's residual and
    the finalize, the accumulate left out when that block had one step
    (``_single_finishes``).  The finalized tile's store waits for the
    finalize, so the next step's scores product starts only after it and
    the boundary takes it too.  A boundary runs once per query block and
    is priced at its units' own cycles (``_vector_cycles``).  A sweep whose
    every step is a boundary prices each step as one.  The products are
    priced by their searches (``matrix``, at the head ``pad_head`` pads
    to).  Query and output move once per query block, while key, value,
    mask and every block scale reload on each step -- but a mask of which
    every step reads the same tile (``_mask_once``) loads once -- and the
    DMAs overlap compute the way ``sweep_cycles`` prices a double-buffered
    sweep.  The grid is the GQA
    fold's, so key and value move once per KV head; a mask the folded heads
    share loads a tile's rows of one head, or each row once per head the
    tile spans, a DMA each (``FA3Pipeline._load_mask_block``).  Under
    ``is_causal`` only the live pairs are steps (``attention_kv_last``) and
    the mask tiles stream from the kernel's table, one per step, as int1
    codes under ``bool_mask`` and else at the scores' width.  The mask add
    rides in the scores product's pass, so a pair below the diagonal,
    which skips it, costs the same.  A split cache's residual's operands
    move once per boundary.  An operand whose loads pad it reads only the
    part of each block inside its input: per transfer, the input's share
    of the operand, as each of its blocks loads equally often (under
    ``is_causal`` the later key blocks load less, which this leaves out).

    Args:
        node: The attention node being tiled.
        tiles: Operand role -> its SRAM tile shape
            (``attention_operand_shapes``).
        grid: The FA3 loop grid, ``(*kv_batch, num_q_blocks, num_kv_blocks)``.
        config (AcceleratorConfig): The hardware description.
        matrix: Each product's cycles for one step, keyed as
            ``_attention_products`` names them: ``scores`` and ``context``
            for one step's two, plus ``residual_scores`` and
            ``residual_context`` under a residual.
        on_vector: The products the vector unit runs, one row at a time,
            after the softmax rather than beside it.
        bool_mask: Whether the causal table's tiles are int1 codes.
        acc_dtype: The dtype the softmax state and scores are kept in.
        head_pad: The head as the kernel's tiles hold it.
        layouts: The bank layouts its steps meet (``step_layouts``),
            ``(None,)`` when nothing shares a bank.
        read_extents: Each operand whose loads pad it, by role -> the
            extent of the input they read, per dim of the operand.

    Returns:
        ``(cycles, DRAM bytes, bank charges)``; the bytes break a latency
        tie, and the charges are each vector pass's share of the bank
        collisions, by key (``bank_charges``).
    """
    query, key, value = node.args[0], node.args[1], node.args[2]
    causal = get_arg_value(node, 5, "is_causal", False)
    boundaries = math.prod(grid[:-1])  # one per query block
    tq, tkv = tiles["query"][-2], tiles["key"][-1]
    sq = query.value.shape[-2]
    if causal:
        steps = math.prod(grid[:-2]) * sum(
            attention_kv_last(q, tq, tkv, sq) + 1 for q in range(grid[-2])
        )
    else:
        steps = math.prod(grid)

    phase = interior_phase(
        node, tiles, config, matrix, on_vector, acc_dtype, head_pad
    )
    on_layouts = [phase_cycles(phase, shares) for shares in layouts]
    interior = sum(on_layouts) / len(on_layouts)
    _, _, first, finish = _vector_cycles(node, tiles, config)
    residual = get_arg_value(node, 7, "key_residual", None)
    if residual is not None:
        finish += matrix["residual_scores"] + matrix["residual_context"]
    scores, context = matrix["scores"], matrix["context"]
    if tq == 1 or "context" in on_vector:
        boundary_step = scores + context + first + finish
    else:
        # The scores product is the next step's, after the finalize.
        boundary_step = scores + max(context, first) + finish
    if steps == boundaries:
        # Every step starts a query block, so the sweep runs boundaries only.
        interior = boundary_step

    # A DMA takes the DRAM's whole cycles (``dram_cycles``), as the
    # GEMM search and the estimator price it, not the scratchpad port's.
    # ``sweep_cycles`` reads the store off the front.
    out_bytes = operand_bytes(tiles["output"], node)
    dmas = [(dram_cycles(out_bytes, config), boundaries)]
    traffic = boundaries * out_bytes
    mask = get_arg_value(node, 3, "attn_mask", None)
    residual_mask = get_arg_value(node, 9, "residual_mask", None)
    batch = query.value.shape[:-2]
    g_head = batch[-1] // key.value.shape[-3] if batch else 1
    for role, operand, transfers in (
        ("query", query, boundaries),
        ("key", key, steps),
        ("value", value, steps),
        ("attn_mask", mask, 1 if _mask_once(node, grid) else steps),
        ("query_scale", node.kwargs.get("query_scale"), boundaries),
        ("key_scale", node.kwargs.get("key_scale"), steps),
        ("value_scale", node.kwargs.get("value_scale"), steps),
        (
            "query_residual",
            get_arg_value(node, 6, "query_residual", None),
            boundaries,
        ),
        ("key_residual", residual, boundaries),
        (
            "value_residual",
            get_arg_value(node, 8, "value_residual", None),
            boundaries,
        ),
        ("residual_mask", residual_mask, boundaries),
    ):
        if not isinstance(operand, Node):
            continue
        shape = tiles[role]
        # A tile takes a mask the folded heads share in pieces, one DMA
        # each, all issued at its transfer.
        pieces = 1
        heads = operand.value.shape[-3] if operand.value.ndim > 2 else 1
        masks = ("attn_mask", "residual_mask")
        if role in masks and g_head > 1 and heads == 1:
            rows = min(tq, sq)
            pieces = tq // rows
            shape = (*shape[:-2], rows, shape[-1])
        n_bytes = operand_bytes(shape, operand)
        if role in read_extents:
            share = math.prod(read_extents[role]) / operand.value.numel()
            n_bytes = math.ceil(n_bytes * share)
        dmas.append((pieces * dram_cycles(n_bytes, config), transfers))
        traffic += transfers * pieces * n_bytes
    if causal:
        mask_bits = 1 if bool_mask else node_dtype_bits(node)
        mask_bytes = math.ceil(tq * tkv * mask_bits / 8)
        dmas.append((dram_cycles(mask_bytes, config), steps))
        traffic += steps * mask_bytes

    latency = sweep_cycles(dmas, steps, interior)
    latency += boundaries * (boundary_step - interior)
    single_finishes = _single_finishes(node, tiles, grid)
    out = vector_passes(node, tiles, config)[(tq * tiles["query"][-1], False)]
    latency -= single_finishes * out
    charges = bank_charges(
        node,
        tiles,
        config,
        phase,
        layouts,
        steps,
        boundaries,
        single_finishes,
    )
    return latency, traffic, charges


def _gemv_row_cycles(result):
    """Cycles one row of a product the matrix-vector or the vector unit
    runs takes: its GEMM pass's price (``Cost.passes``), stamped on each
    row's dispatch, from its fill to its done, as the estimator times a
    dispatch."""
    index = next(
        i
        for i, kernel_pass in enumerate(result.passes)
        if any(is_gemm_op(n) for n in kernel_pass.graph.nodes)
    )
    terms = dict(result.cost.passes)[index]
    return terms.fill + terms.span + terms.tail


class VoyagerAttention(OpModel):
    """A flash attention on Voyager (``codegen/bufferize/attention.py``).

    The FA3 kernel's buffers are fitted against the usable scratchpad and
    priced by ``attention_tile_latency`` over its products' compute.

    Attributes:
        node: The attention node.
        space: Its ``AttentionSpace``.
        key: ``None``: an attention search shares no result.
        config (AcceleratorConfig): The hardware description.
        acc_dtype: The dtype the kernel keeps its softmax state in.
        bool_mask: The causal table's tiles are int1 codes rather than the
            additive fill at ``acc_dtype``.
        read_extents: Each operand whose loads pad it, by name -> the
            extent of the input they read (``attention_tile_latency``).
    """

    def __init__(self, node, space, config, acc_dtype, bool_mask, read_extents):
        self.node = node
        self.space = space
        self.key = None
        self.config = config
        self.acc_dtype = acc_dtype
        self.bool_mask = bool_mask
        self.read_extents = read_extents

    def buffers(self, tiling):
        """``(name, bytes of one slot, slots)`` of each FA3 scratchpad
        buffer under ``tiling``, in the order ``FA3Pipeline.forward``
        allocates them (``codegen/bufferize/attention.py``), each sized the
        way ``plan_memory`` will place it.

        Two slots of every operand tile but the output's one and a mask's
        loaded once (``_mask_once``) one; the running max in three slots
        and the sum in two; P@V's result and the output in two slots of the
        padded head; the double-buffered scores at ``acc_dtype``; the
        probabilities -- under MX their codes at the query's dtype plus
        their block scales, else a buffer at V's dtype when the softmax
        runs at a dtype other than the operands' -- in two; the per-row
        temporaries.  The operand tiles and the P@V product hold the head
        at ``pad_head``: the query's, value's and their scales' last dim,
        the transposed key's and its scales' first.  Under ``is_causal``
        the mask slots hold the kernel's table tiles.  A split cache's
        residual adds its own query, key, value and mask slots -- query
        slots even when it shares the main query -- score tile, product,
        max snapshot and, at a dtype the matrix unit cannot take,
        probabilities.
        """
        node, config, acc_dtype = self.node, self.config, self.acc_dtype
        tiles = attention_operand_shapes(node, tiling)
        query, key, value = node.args[0], node.args[1], node.args[2]
        tq, head_dim = tiles["query"]
        tkv = tiles["value"][0]
        head_pad = pad_head(head_dim, self.space)
        kw = node.kwargs
        block_size = kw.get("block_size")

        def operand(name, role, node_of, dim, size, slots=2):
            shape = list(tiles[role])
            if dim is not None:
                shape[dim] = size
            return (name, tensor_bytes(node_of, tuple(shape), config), slots)

        def acc_bytes(shape):
            return tensor_alloc_bytes(
                math.prod(shape),
                acc_dtype,
                config.scratchpad_word_bytes,
                config.vector_lanes,
            )

        buffers = [
            operand(QUERY, "query", query, -1, head_pad),
            operand(KEY, "key", key, 0, head_pad),
            operand(VALUE, "value", value, -1, head_pad),
        ]
        if block_size is not None:
            head_blocks = math.ceil(head_pad / block_size)
            buffers += [
                operand(
                    QUERY_SCALE,
                    "query_scale",
                    kw["query_scale"],
                    -1,
                    head_blocks,
                ),
                operand(
                    KEY_SCALE, "key_scale", kw["key_scale"], 0, head_blocks
                ),
                operand(
                    VALUE_SCALE,
                    "value_scale",
                    kw["value_scale"],
                    -1,
                    head_pad,
                ),
            ]
        mask = get_arg_value(node, 3, "attn_mask", None)
        if isinstance(mask, Node):
            slots = 1 if _mask_once(node, tiling.grid) else 2
            buffers.append(operand(MASK, "attn_mask", mask, None, None, slots))
        elif get_arg_value(node, 5, "is_causal", False):
            table = tensor_alloc_bytes(
                tq * tkv,
                torch.bool if self.bool_mask else acc_dtype,
                config.scratchpad_word_bytes,
                config.vector_lanes,
            )
            buffers.append((MASK, table, 2))
        buffers += [
            operand(OUTPUT, "output", node, None, None, 1),
            (RUNNING_MAX, acc_bytes((tq, 1)), 3),
            (RUNNING_SUM, acc_bytes((tq, 1)), 2),
            (CONTEXT, acc_bytes((tq, head_pad)), 2),
            (SCORES, acc_bytes((tq, tkv)), 2),
        ]
        if block_size is not None:
            buffers += [
                (PROBS, tensor_bytes(query, (tq, tkv), config), 2),
                (
                    PROBS_SCALE,
                    tensor_bytes(
                        kw["query_scale"], (tq, tkv // block_size), config
                    ),
                    2,
                ),
            ]
        elif acc_dtype != value.value.dtype:
            buffers.append((PROBS, tensor_bytes(value, (tq, tkv), config), 2))
        buffers += [
            (ROW_TEMP, acc_bytes((tq, 1)), 1),
            (ALPHA, acc_bytes((tq, 1)), 1),
        ]
        residual = get_arg_value(node, 7, "key_residual", None)
        if residual is None:
            return tuple(buffers)
        length = tiles["key_residual"][1]
        value_residual = get_arg_value(node, 8, "value_residual")
        buffers += [
            operand(
                RESIDUAL_QUERY,
                "query_residual",
                get_arg_value(node, 6, "query_residual"),
                -1,
                head_pad,
            ),
            operand(RESIDUAL_KEY, "key_residual", residual, 0, head_pad),
            operand(
                RESIDUAL_VALUE, "value_residual", value_residual, -1, head_pad
            ),
            operand(
                RESIDUAL_MASK,
                "residual_mask",
                get_arg_value(node, 9, "residual_mask"),
                None,
                None,
            ),
            (RESIDUAL_SCORES, acc_bytes((tq, length)), 1),
        ]
        if acc_dtype != value_residual.value.dtype:
            buffers.append(
                (
                    RESIDUAL_PROBS,
                    tensor_bytes(value_residual, (tq, length), config),
                    1,
                )
            )
        buffers += [
            (RESIDUAL_CONTEXT, acc_bytes((tq, head_pad)), 1),
            (RESIDUAL_MAX, acc_bytes((tq, 1)), 1),
        ]
        return tuple(buffers)

    def fit(self, tiling):
        """How the FA3 kernel's scratchpad buffers under ``tiling``
        (``buffers``) are laid out in banks, or ``None`` when they do not
        fit the usable scratchpad.

        Each buffer starts in a bank group of its own; while the groups
        need more banks than the usable ones two merge, by the one rule
        (``banks.group_buffers``): the merge that adds the fewest cycles to
        the kernel's interior steps (``_fit_loads``).  Without banks the
        buffers' bytes are summed.
        """
        config = self.config
        buffers = self.buffers(tiling)
        slots = {name: count for name, _, count in buffers}
        if not config.scratchpad_bank_bytes:
            needed = sum(size * count for _, size, count in buffers)
            if needed > config.usable_scratchpad_size:
                return None
            return Placement(slots=slots)
        # The kernel's windows are its builder's, which this model does not
        # list: a read past a buffer they make is left to the memory
        # planner, which moves it below the scratchpad's top or refuses.
        grouped = group_buffers(
            buffers,
            lambda: self._fit_loads(tiling),
            config.usable_scratchpad_banks,
            config.scratchpad_bank_bytes,
            {},
        )
        if grouped is None:
            return None
        groups, _ = grouped
        return Placement(groups, slots)

    def _fit_loads(self, tiling):
        """The ``banks.PhaseLoad`` of the kernel's sweep, as the fit can
        count it: an interior step's phase (``interior_phase``) once per
        step, each product at the array's feeds for it, which the fit has
        before the products are mapped, and each stream on its buffer
        whichever slot it reads."""
        node, config = self.node, self.config
        tiles = attention_operand_shapes(node, tiling)
        tq, head_dim = tiles["query"]
        tkv = tiles["key"][-1]
        head_pad = pad_head(head_dim, self.space)
        matrix = {
            "scores": _product_feeds(tq, head_pad, tkv, config),
            "context": _product_feeds(tq, tkv, head_pad, config),
        }
        phase = interior_phase(
            node, tiles, config, matrix, frozenset(), self.acc_dtype, head_pad
        )
        streams = []
        for stream in phase.streams:
            name = stream.buffer
            if isinstance(name, tuple):
                name, _ = name
            streams.append(Stream(name, stream.beats))
        fit_phase = Phase(tuple(streams), phase.unit_cycles)
        return phase_loads([(fit_phase, math.prod(tiling.grid))])

    def cost(self, tiling, placement, bound=math.inf):
        """``attention_tile_latency`` of ``tiling`` laid out as
        ``placement``, each product charged its result's ``compute``
        (``tiling.products``): the whole pass a mapped product's
        ``PassTiming`` gives -- its fill, steady span, skew and drain, the
        product being one grid step -- else a GEMV's one-row cycles once per
        row of its grid, the vector unit's work when the tile has more rows
        than one; and each vector pass's ``PassTerms`` by its key
        (``vector_passes``, ``Cost.passes``), its share of the bank
        collisions included (``bank_charges``).  ``bound`` is the
        contract's: the price is always exact."""
        matrix, on_vector = {}, set()
        for name, result in tiling.products.items():
            timing = result.cost.compute
            if not isinstance(timing, PassTiming):
                rows = result.tiling.grid[0]
                matrix[name] = _gemv_row_cycles(result) * rows
                if rows > 1:
                    on_vector.add(name)
                continue
            # The product is one grid step: its whole pass, ramps included.
            ramps = timing.buffer_fill + timing.skew + timing.drain
            matrix[name] = timing.steady + ramps
        layouts = (None,)
        if placement.groups and self.config.scratchpad_bank_bytes:
            layouts = step_layouts(
                placement.groups,
                self.buffers(tiling),
                tuple(placement.slots.items()),
                self.config.scratchpad_bank_bytes,
            )
        tiles = attention_operand_shapes(self.node, tiling)
        latency, traffic, charges = attention_tile_latency(
            self.node,
            tiles,
            tiling.grid,
            self.config,
            matrix,
            frozenset(on_vector),
            self.bool_mask,
            self.acc_dtype,
            pad_head(tiles["query"][-1], self.space),
            layouts,
            self.read_extents,
        )
        prices = vector_passes(self.node, tiles, self.config)
        passes = tuple(
            (
                key,
                PassTerms(
                    engine="",
                    vector=True,
                    fill=0,
                    span=cycles + round(charges.get(key, 0)),
                    tail=0,
                ),
            )
            for key, cycles in sorted(prices.items())
        )
        return Cost(latency, traffic, passes=passes)
