import itertools
import logging
import math
import operator

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node, map_arg

from voyager_compiler.codegen.aten_classifier import is_elementwise_op
from voyager_compiler.codegen.node_info import (
    CALIBRATED_QDQ_OPS,
    _BROADCAST_OPS,
    contents_readers,
    index_write,
    is_computed_from_no_input,
    is_data_move,
    is_depthwise_conv,
    is_elementwise_node,
    is_float_cast,
    is_grouped_conv,
    is_view,
    operand_kwargs,
    ops_to_softmax,
    whole_row_dims,
    written_back,
    written_buffer,
)
from voyager_compiler.codegen.transform.attention_training import (
    GRADIENT,
    backwards_of,
    result_at,
)
from voyager_compiler.export_utils import (
    create_getattr_from_value,
    derived_producer,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op, is_matmul
from voyager_compiler.shape_prop import (
    SHARED_STATE_BUFFERS,
    fetch_attr,
    get_arg_value,
    propagate_shape,
    state_buffers,
)

logger = logging.getLogger(__name__)

_PAD = torch.ops.aten.constant_pad_nd.default
_SDPA = torch.ops.aten.scaled_dot_product_attention.default
_SDPA_MX = torch.ops.quantized_ops.sdpa_mx.default
_QUANTIZE_MX = torch.ops.quantized_ops.quantize_mx.default
_QUANTIZE_MX_OUTLIER = torch.ops.quantized_ops.quantize_mx_outlier.default
_POOLS_2D = (
    torch.ops.aten.max_pool2d.default,
    torch.ops.aten.avg_pool2d.default,
    torch.ops.aten.adaptive_avg_pool2d.default,
    torch.ops.aten._adaptive_avg_pool2d.default,
)

# Where the query, key, value and mask of a split cache's open chunk stand in
# ``sdpa_mx``.
_RESIDUAL_POSITION = 6

__all__ = [
    "pad_matrix_op_dimensions",
    "pad_reduction_rows",
    "pad_rms_norm_row",
    "pad_softmax_lanes",
    "pad_vector_op_dimensions",
    "pad_whole_rows",
]

# On a slice padding inserts: the one value every element it drops holds.
# A pad may cancel the slice only when it fills with that value; a slice
# without it (the model's own, or one whose dropped elements are not one
# known value) never cancels.
DROPPED_VALUE = "dropped_value"


def slicing_and_padding_cancel_out(shape, slice_dim, start, end, pad):
    ndim = len(shape)
    k = len(pad) // 2
    slice_dim %= ndim

    pad_pairs = list(reversed(list(zip(pad[0::2], pad[1::2]))))
    full_pad_pairs = [(0, 0)] * (ndim - k) + pad_pairs

    for dim, (left, right) in enumerate(full_pad_pairs):
        if dim != slice_dim:
            if left != 0 or right != 0:
                return False
        else:
            if left != start or right != shape[slice_dim] - end:
                return False

    return True


# Relayout ops a pad is immune to: each leaves the padded dim's extent -- and
# its position from the end -- alone, so a slice above them cancels a pad below
# them exactly as an adjacent one would.  ``repeat_kv`` is why this earns its
# keep: its unsqueeze / expand / reshape sit between the two.  So does the slice
# of another dim that ``move_slices_up`` has moved there.
_PAD_IMMUNE_OPS = (
    torch.ops.aten.reshape.default,
    torch.ops.aten.view.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.slice.Tensor,
)

# The immune ops that *name* their output extents, so the padded dim's size has
# to be restated on them once the slice below is gone.
_SIZED_OPS = (
    torch.ops.aten.reshape.default,
    torch.ops.aten.view.default,
    torch.ops.aten.expand.default,
)


def _padded_dim(pad):
    """The one dim (counted from the end) ``pad`` grows, or None if it grows
    several -- no single slice cancels that."""
    dims = [
        -(k + 1) for k in range(len(pad) // 2) if pad[2 * k] or pad[2 * k + 1]
    ]
    return dims[0] if len(dims) == 1 else None


def _end_padding(ndim, padding):
    """The ``F.pad`` spec growing dims of an ``ndim``-dim tensor at their ends.

    Args:
        ndim: Rank of the tensor padded.
        padding: Dim (negative counts from the end) -> elements to add after
            its last; a dim left out grows by none.

    Returns:
        ``F.pad``'s list: a ``(before, after)`` pair per dim, from the last
        dim back to the first one ``padding`` names.
    """
    padding = {dim % ndim: size for dim, size in padding.items()}
    spec = []
    for dim in range(ndim - 1, min(padding) - 1, -1):
        spec += [0, padding.get(dim, 0)]
    return spec


def _pad_for_dim(pad, dim, new_dim):
    """``pad``'s one non-zero pair, restated to grow ``new_dim`` rather than
    ``dim`` -- both counted from the end, as ``F.pad`` orders its pairs."""
    j = -dim - 1
    out = [0] * (2 * -new_dim)
    out[-2 * new_dim - 2] = pad[2 * j]
    out[-2 * new_dim - 1] = pad[2 * j + 1]
    return out


def _dim_above(node, dim):
    """``dim`` -- counted from the end of ``node``'s output -- restated against
    its input, or ``None`` if ``node`` does not hand that dim through intact.

    A permute genuinely moves the dim, so it is remapped; the rest of
    ``_PAD_IMMUNE_OPS`` leave it where it is if they only touch dims to its
    left.
    """
    src = node.args[0]
    if not isinstance(src, Node) or not hasattr(src, "value"):
        return None
    out, inp = tuple(node.value.shape), tuple(src.value.shape)
    rank = len(out)

    if (
        node.target is torch.ops.aten.slice.Tensor
        and get_arg_value(node, 1, "dim", 0) % rank == dim + rank
    ):
        # One that takes the whole dim cuts what the dim grows by.
        return None
    if node.target is torch.ops.aten.permute.default:
        perm = [int(p) % rank for p in node.args[1]]
        above = perm[dim + rank] - rank
    elif inp[dim:] == out[dim:]:
        above = dim
    else:
        return None

    if len(inp) < -above or inp[above] != out[dim]:
        return None
    return above


def _relayout_chain_above(node, dim):
    """``(chain, src, src_dim, dims)`` -- the immune relayout ops feeding
    ``node`` (nearest first), the tensor they re-address, ``dim`` restated
    against it, and ``dim`` as each chain op's own output sees it.  Walks while
    the op hands the dim through and nobody else reads it: restating an op's
    extents must disturb no one."""
    chain, dims = [], []
    curr = node
    while curr.target in _PAD_IMMUNE_OPS and len(curr.users) == 1:
        above = _dim_above(curr, dim)
        if above is None:
            break
        chain.append(curr)
        dims.append(dim)
        dim = above
        curr = curr.args[0]
    return chain, curr, dim, dims


def _find_cancelling_slice(node, pad, pad_value):
    """``(slice, chain, dims)`` for the slice above ``node`` that ``pad``
    filling with ``pad_value`` exactly undoes: same dim and amounts, and
    every element the slice dropped holds ``pad_value``
    (``DROPPED_VALUE``).  ``(None, [], [])`` when there is none."""
    cancel, chain, dims = _find_slice_behind_pad(node, pad)
    if cancel is None or cancel.meta[DROPPED_VALUE] != pad_value:
        return None, [], []
    return cancel, chain, dims


def _find_slice_behind_pad(node, pad):
    """``_find_cancelling_slice`` of whatever value the slice dropped, if it is
    known."""
    dim = _padded_dim(pad)
    if dim is None:
        return None, [], []

    chain, curr, src_dim, dims = _relayout_chain_above(node, dim)
    if src_dim != dim:
        # The pad and the slice name different dims; they cannot be compared
        # without rebuilding the pad, which the cancel check does not do.
        return None, [], []
    if curr.target is not torch.ops.aten.slice.Tensor:
        return None, [], []
    if curr.meta.get(DROPPED_VALUE) is None:
        return None, [], []
    if not slicing_and_padding_cancel_out(
        curr.args[0].value.shape, *curr.args[1:], pad
    ):
        return None, [], []
    return curr, chain, dims


def _restate_chain(chain, dims, size):
    """Restate the extent each op in ``chain`` names for the padded dim -- at
    that op's own view of it -- so a tensor grown to ``size`` flows through."""
    for n, d in zip(reversed(chain), reversed(dims)):
        if n.target in _SIZED_OPS:
            sizes = list(n.args[1])
            i = d + len(sizes)
            if sizes[i] != -1:
                sizes[i] = size
                n.update_arg(1, sizes)
        propagate_shape(n)


def _drop_slice_through_chain(cancel, chain, dims):
    """Re-point ``chain`` at what ``cancel`` sliced and restate the extents the
    relayout ops name, so the full-width tensor flows through them and the pad
    below is unnecessary."""
    full = cancel.args[0]
    chain[-1].replace_input_with(cancel, full)
    # The slice cuts the dim that the pad grows (``_find_cancelling_slice``).
    _restate_chain(chain, dims, full.value.shape[dims[0]])


# Whether a pad on a KV-cache write is taken into the buffer rather than run
# over the whole cache every step (``_fold_pad_into_cache``).  It rewrites the
# buffer's contents and its dtype, so it is worth being able to turn off.
FOLD_PAD_INTO_CACHE = True


def _fold_pad_into_cache(model, idx, pad, pad_value, fold_cache):
    """Pad the KV cache buffer itself, and the token written into it, rather
    than the whole cache on every step.

    The write puts one token into a buffer the array wants wider.  Widening the
    buffer is a compile-time edit of its contents, and the token then arrives
    already wide -- a pad on one position, which cancels against the slice its
    projection left on it.  So the cache pays nothing.

    Not when the pad grows the axis the write indexes: that would move every
    position the cache holds; nor when another program of the graph's set
    holds the cache (``meta[SHARED_STATE_BUFFERS]``): its writes would land in
    the padded copy alone, which the other program never sees.
    """
    dim = _padded_dim(pad)
    if dim is None:
        return False

    cache, written_dim, _, token = index_write(idx)
    buffer = written_buffer(idx)
    # The write must land on the cache's own contents, which the graph
    # copies back into it.
    if buffer is None or buffer.target != getattr(cache, "target", None):
        return False
    if buffer.target in model.meta.get(SHARED_STATE_BUFFERS, ()):
        return False
    if written_dim == dim % len(idx.value.shape):
        return False

    baked = F.pad(fetch_attr(model, cache.target), pad, "constant", pad_value)
    with model.graph.inserting_before(idx):
        wide = create_getattr_from_value(
            model,
            model.graph,
            cache.target + "_padded",
            baked,
            derived_producer(cache, F.pad, pad, "constant", pad_value),
        )
        propagate_shape(wide, model)

    # The token has to arrive wide, one position's worth.
    token = insert_pad(model, token, pad, pad_value, fold_cache)

    wide.meta["dtype"] = cache.meta.get("dtype")
    back = written_back(model.graph, cache.target)
    idx.update_arg(0, wide)
    idx.update_arg(2, token)
    propagate_shape(idx)
    # The wide buffer is the state now, which the graph's end writes.
    back.update_arg(0, wide)
    propagate_shape(back)
    return True


def insert_pad(model, node, pad, pad_value, fold_cache=False):
    """``node`` grown by ``pad``: a pad node, or -- where a slice above it left
    exactly what the pad puts back -- what that slice was hiding, with neither
    op left behind.

    Every pad goes in through here, so each way of not paying for one is tried
    in turn: a pad above, whose tensor is padded by both at once, a slice
    above that already left room, then a cache write that can take the pad
    into its buffer (only when the pad's requester is the write's sole reader
    -- widening the write would change what its other readers see), then a
    buffer that is simply padded as it stands.  A buffer the graph writes is
    not padded in place: its padded copy would go stale.
    The round-trip sweep would reach the same graph on its own, but only
    after L2 tiling and the layout pass have read a pad that was never
    needed, and tiling is what it would mislead.
    """
    if (
        node.target is _PAD
        and get_arg_value(node, 2, "value", 0) == pad_value
        and min(*node.args[1], *pad) >= 0
    ):
        pads = itertools.zip_longest(node.args[1], pad, fillvalue=0)
        node, pad = node.args[0], [first + second for first, second in pads]
        # A cache write below is still read by the pad above, as it was.
        fold_cache = False
    cancel, chain, dims = _find_cancelling_slice(node, pad, pad_value)
    if cancel is not None:
        logger.info(f"Padding {node} cancels the slice {cancel}")
        if not chain:
            return cancel.args[0]
        _drop_slice_through_chain(cancel, chain, dims)
        return node

    if (
        fold_cache
        and index_write(node) is not None
        and len(contents_readers(node)) == 1
        and _fold_pad_into_cache(model, node, pad, pad_value, fold_cache)
    ):
        return node

    if node.op == "get_attr" and node.target not in state_buffers(model):
        # Nothing writes it, so its padded form is known now: widen the buffer
        # once here rather than the tensor it holds on every step.
        baked = F.pad(
            fetch_attr(model, node.target), pad, "constant", pad_value
        )
        with model.graph.inserting_after(node):
            wide = create_getattr_from_value(
                model,
                model.graph,
                node.target + "_padded",
                baked,
                derived_producer(node, F.pad, pad, "constant", pad_value),
            )
        propagate_shape(wide, model)
        wide.meta["dtype"] = node.meta.get("dtype")
        return wide

    with model.graph.inserting_after(node):
        padded = model.graph.call_function(_PAD, (node, pad, pad_value))
    propagate_shape(padded)
    padded.meta["dtype"] = node.meta.get("dtype")
    return padded


def _hoist_pad_above_repeat(model, node, pad, pad_value, fold_cache):
    """Pad what the relayout ops feeding ``node`` re-address, rather than what
    they hand on, and let the pad flow back down through them.

    ``repeat_kv`` is the case that matters: padding its output fills the 32
    heads it broadcast, where padding its input fills the 8 the cache holds --
    the same fill on a quarter of the data, and the broadcast still folds into
    the consumer's addressing.  Only worth it when the chain actually repeats;
    over a plain relayout the pad is the same size either side of it.  A
    transpose on the way up moves the dim the pad grows, so the pad is rebuilt
    against the dim the source holds it in.

    Returns the tensor the op should read: ``node`` itself where the pad was
    hoisted (its chain now carries the wide tensor), and otherwise whatever
    padding ``node`` directly comes to.
    """
    dim = _padded_dim(pad)
    if dim is None:
        return insert_pad(model, node, pad, pad_value, fold_cache)

    chain, src, src_dim, dims = _relayout_chain_above(node, dim)
    if not any(n.target in _BROADCAST_OPS for n in chain):
        return insert_pad(model, node, pad, pad_value, fold_cache)

    padded = insert_pad(
        model, src, _pad_for_dim(pad, dim, src_dim), pad_value, fold_cache
    )
    chain[-1].replace_input_with(src, padded)
    _restate_chain(chain, dims, padded.value.shape[src_dim])
    return node


def zero_code(model: GraphModule, code) -> int:
    """The code that stands for 0 in values read through code table
    ``code``: the index of its entry closest to 0 (a NormalFloat-seeded
    table keeps 0 at index 7, not 0 -- index 0 is its most negative entry);
    0 when no table is given."""
    if code is None:
        return 0
    return int(fetch_attr(model, code.target).abs().argmin())


def quantize_ahead(node, position):
    """The ``quantize_mx`` or ``quantize_mx_outlier`` that makes the codes and
    the scale of ``node``'s operand at ``position``, if a pad may go ahead of
    it; else None.  One with outliers has more room for them when its input is
    longer, so nothing but GEMMs, which take them all, may read these."""
    operand = node.args[position]
    scale = node.kwargs.get(operand_kwargs(node, position)[0])
    if (
        scale is None
        or operand.target != operator.getitem
        or scale.target != operator.getitem
        or operand.args[0] != scale.args[0]
    ):
        return None
    quantize = operand.args[0]
    if quantize.target == torch.ops.quantized_ops.quantize_mx.default:
        return quantize
    if quantize.target != _QUANTIZE_MX_OUTLIER:
        return None
    tables = set(quantize.users) - {operand, scale}
    readers = (reader for table in tables for reader in table.users)
    return quantize if all(map(is_gemm_op, readers)) else None


def pad_input_node(model, node, positions, pad, pad_scale, fold_cache):
    """Pad the operand of matrix op ``node`` at argument ``positions`` -- a
    GEMM's input (0) or weight (1), an attention's query (0), key (1) or
    value (2), one value at each -- by ``pad``, and its MX scale at each by
    ``pad_scale``.  An argument at any other position reading the same
    value keeps it unpadded.

    An operand ``quantize_mx`` produces is padded before it is quantized,
    with zeros, so its codes and scales, and a table of its outliers, come
    out padded together (``quantize_ahead``); other readers of the
    ``quantize_mx`` read its outputs sliced back.  Any other
    operand pads its codes with the code of 0 and its scale with zeros.

    Args:
        model: The graph, rewritten in place.
        node: The matrix op.
        positions: The operand's argument positions.
        pad: ``F.pad``'s padding of the operand.
        pad_scale: ``F.pad``'s padding of its scale.
        fold_cache: Take a pad on a KV-cache write into the buffer.
    """
    _, code_kwarg = operand_kwargs(node, positions[0])
    input = node.args[positions[0]]
    code = node.kwargs.get(code_kwarg)
    quantize_mx = quantize_ahead(node, positions[0])
    node_to_pad = input if quantize_mx is None else quantize_mx.args[0]

    # Padding the pre-quantize float contributes 0 with a plain 0 fill; padding
    # the quantized value pads *codebook indices*, so it must fill with the
    # code of 0, or the padded contraction adds a nonzero term.
    pad_value = zero_code(model, code) if quantize_mx is None else 0

    new_input = _hoist_pad_above_repeat(
        model, node_to_pad, pad, pad_value, fold_cache
    )

    if quantize_mx is not None:
        shapes = {output: output.shape for output in quantize_mx.users}
        quantize_mx.replace_input_with(node_to_pad, new_input)
        for n in (quantize_mx, *shapes):
            propagate_shape(n)
        _slice_readers(model, shapes, node)
        return
    padded_scales = {}
    for position in positions:
        node.update_arg(position, new_input)
        scale_kwarg, _ = operand_kwargs(node, position)
        scale = node.kwargs.get(scale_kwarg)
        if scale is None or not any(pad_scale):
            continue
        if scale not in padded_scales:
            padded_scales[scale] = _hoist_pad_above_repeat(
                model, scale, pad_scale, 0, fold_cache
            )
        node.update_kwarg(scale_kwarg, padded_scales[scale])


def _slice_readers(model, shapes, padded_for):
    """Slice the pad back off the outputs of a padded ``quantize_mx`` for
    their readers other than GEMMs and ``padded_for``, the op it was padded
    for, so they read each output at its traced shape in ``shapes``.

    A QAT backward GEMM reads a forward operand's ``quantize_mx`` through
    ``dequantize_mx``; the views after it keep their traced shapes, and a
    padded output channel would widen the GEMM's result.  A GEMM reading
    the ``quantize_mx`` pads its own operands.
    """
    for output, shape in shapes.items():
        readers = [
            r for r in output.users if r is not padded_for and not is_gemm_op(r)
        ]
        if not readers:
            continue
        sliced = output
        for dim, size in enumerate(shape):
            if output.shape[dim] == size:
                continue
            with model.graph.inserting_after(sliced):
                sliced = model.graph.call_function(
                    torch.ops.aten.slice.Tensor, (sliced, dim, 0, size)
                )
            propagate_shape(sliced)
            sliced.meta["dtype"] = output.meta.get("dtype")
        for reader in readers:
            reader.replace_input_with(output, sliced)


def _is_sliced_alike(operand, node, slice_args):
    """Whether ``operand`` is a slice by ``slice_args`` of a tensor that is as
    long as ``node`` along the sliced dim."""
    if (
        operand.target != torch.ops.aten.slice.Tensor
        or operand.args[1:] != slice_args
    ):
        return False
    whole, padded, dim = operand.args[0].shape, node.shape, slice_args[0]
    return len(whole) == len(padded) and whole[dim] == padded[dim]


def _widen_qparams(model, node, user, slice_args):
    """Give ``user``, a quantize or dequantize that is to read ``node``
    unsliced, a scale and a zero point as long as ``node`` along the sliced
    dim: one that has a number for each element kept along it gets a scale of
    1 and a zero point of 0 for each element dropped, a constant as a new
    constant.  A dropped element is then encoded as a kept one is, by a finite
    scale, and no kept element reads it.

    Returns:
        False if one has neither one number nor one for each element kept
        along the dim; ``user`` is then left as it is.
    """
    dim, start, end = slice_args
    whole = node.shape[dim]
    widened = {}
    for position, fill in ((1, 1), (2, 0)):
        qparam = user.args[position] if len(user.args) > position else None
        if not isinstance(qparam, Node):
            continue
        along = dim - len(node.shape) + len(qparam.shape)
        if along < 0 or qparam.shape[along] in (1, whole):
            continue
        if qparam.shape[along] != end - start:
            logger.warning(
                f"{user}: the crop of {node} stays ahead of it: its "
                f"{qparam.shape[along]} scales do not follow the "
                f"{end - start} elements kept along dim {dim}"
            )
            return False
        pad = _end_padding(len(qparam.shape), {along: whole - end})
        # The pair of ``along`` is the spec's last.
        pad[-2] = start
        widened[position] = insert_pad(model, qparam, pad, fill)
    for position, wide in widened.items():
        user.update_arg(position, wide)
    return True


def _crossable(model, node, user, slice_args):
    """Whether ``user`` can read ``node`` unsliced -- and widen it to, if so.

    An op that keeps every lane to itself does not care that the pad left extra
    ones, so the slice can sink past it and be spent nearer a pad that cancels
    it.  A per-tensor quantize is such an op, and its scale is widened with its
    input where it has a number for each element along the sliced dim
    (``_widen_qparams``); a blocked one only if its blocks lie along another
    dim, as a slice below it would cut those it scaled.  A second operand
    agrees only if it is already sliced the same way -- and stripping those
    slices is what widens the op.
    """
    if user.target is _QUANTIZE_MX:
        along = [axis % len(node.shape) for axis in user.args[2]]
        if slice_args[0] in along:
            return False
        propagate_shape(user)
        return True

    if user.target is operator.getitem:
        propagate_shape(user)
        return True

    if user.target in CALIBRATED_QDQ_OPS:
        if get_arg_value(user, 4, "block_size") is not None:
            return False
        if not _widen_qparams(model, node, user, slice_args):
            return False
        propagate_shape(user)
        return True

    if not is_elementwise_op(user):
        return False

    if len(user.all_input_nodes) != 1:
        if not all(
            n == node or _is_sliced_alike(n, node, slice_args)
            for n in user.all_input_nodes
        ):
            return False

        for n in user.all_input_nodes:
            if n != node:
                user.replace_input_with(n, n.args[0])

    propagate_shape(user)
    return True


def _padded_inputs(node, dropped, user, slice_args):
    """The tensors ``user`` reads widened once it crosses the slice of
    ``node`` (``_crossable``), each with the value its dropped elements
    hold: ``node`` itself, holding ``dropped``, and the source of each of
    ``user``'s operands sliced by ``slice_args``, holding that slice's
    ``DROPPED_VALUE`` (``None`` when it has none)."""
    padded = {}
    for operand in user.all_input_nodes:
        if operand is node:
            padded[node] = dropped
        elif _is_sliced_alike(operand, node, slice_args):
            padded[operand.args[0]] = operand.meta.get(DROPPED_VALUE)
    return padded


def _value_in_dropped(op, padded, slice_args):
    """What does ``op``, reading its widened tensors whole, compute in the
    elements a slice below it drops?

    ``op`` is evaluated once on tensors of its operands' own shapes: each
    widened operand filled with its dropped value, and every other operand,
    which must be a constant, as it is.  The result's elements outside the
    slice are then read.

    Args:
        op: An op ``_crossable`` let read its operands unsliced.
        padded: Each widened operand -> the value its dropped elements
            hold, ``None`` when that is not one known value.
        slice_args: The slice's ``(dim, start, end)``.

    Returns:
        The one value, or ``None`` when a widened operand's is unknown,
        another operand is computed at run time, or the dropped elements
        hold more than one value.
    """
    if any(value is None for value in padded.values()):
        return None
    if any(
        operand not in padded and not is_computed_from_no_input(operand)
        for operand in op.all_input_nodes
    ):
        return None

    def filled(operand):
        if operand in padded:
            value = operand.value
            return torch.full(value.shape, padded[operand], dtype=value.dtype)
        return operand.value

    args, kwargs = map_arg((op.args, op.kwargs), filled)
    result = op.target(*args, **kwargs)
    dim, start, end = slice_args
    dropped = torch.cat(
        [
            result.narrow(dim, 0, start),
            result.narrow(dim, end, result.shape[dim] - end),
        ],
        dim,
    )
    if not dropped.numel():
        return None
    # A NaN is equal to nothing, so that it gives no value either.
    lowest, highest = dropped.aminmax()
    return lowest.item() if lowest == highest else None


def behind_pair(node, slice_args, dropped, may_part):
    """Where a crop of ``node``'s result can stand first: behind ``node``, or
    behind the op that alone reads it if nothing may stand between the two.

    Args:
        node: The op whose output grew.
        slice_args: The crop's ``(dim, start, end)``.
        dropped: The value of each element that the crop drops in ``node``'s
            output, ``None`` when it is not one known value.
        may_part: The target's ``Backend.may_part``.

    Returns:
        The op, its shape propagated, and that value in its output.
    """
    reader = next(iter(node.users), None)
    if len(node.users) != 1 or may_part(node, reader):
        return node, dropped
    propagate_shape(reader)
    return reader, _value_in_dropped(reader, {node: dropped}, slice_args)


def slice_output(model, node, slice_args, dropped, sinks=True):
    """Slice ``node``'s padded output back to its traced extent for each
    reader that needs it: the slice sinks past the readers that keep every
    element to itself (``_crossable``), nearer a pad that may cancel it.  The
    backward of an attention reads the attention's result as its kernel gives
    it, grown.

    Args:
        model: The graph module, rewritten in place.
        node: The op whose output grew.
        slice_args: The slice's ``(dim, start, end)``.
        dropped: The value every element the slice drops holds in
            ``node``'s output, ``None`` when it is not one known value.
            Each crossed reader recomputes it (``_value_in_dropped``).
        sinks: False leaves the slice right behind ``node``.
    """
    frontier = [(node, dropped)]

    while frontier:
        node, dropped = frontier.pop()
        needs_slice = []
        backwards = backwards_of(node)
        for user in list(node.users.keys()):
            if user in backwards:
                continue
            padded = _padded_inputs(node, dropped, user, slice_args)
            # A pad behind a blocked quantize stands ahead of it, where it can
            # cancel a slice that drops one known value.
            stays = user.target is _QUANTIZE_MX and dropped is not None
            if (
                sinks
                and not stays
                and _crossable(model, node, user, slice_args)
            ):
                dropped_value = _value_in_dropped(user, padded, slice_args)
                frontier.append((user, dropped_value))
            else:
                needs_slice.append(user)
        if not needs_slice:
            continue

        with model.graph.inserting_after(node):
            slice_node = model.graph.call_function(
                torch.ops.aten.slice.Tensor, (node, *slice_args)
            )

        propagate_shape(slice_node)
        slice_node.meta["dtype"] = node.meta.get("dtype")
        if dropped is not None:
            slice_node.meta[DROPPED_VALUE] = dropped

        for n in needs_slice:
            n.replace_input_with(node, slice_node)


def _set_attention_mask(node, mask):
    """Make ``mask`` the ``attn_mask`` of attention ``node``, positional
    when the node passes it so."""
    if len(node.args) > 3:
        node.update_arg(3, mask)
    else:
        node.update_kwarg("attn_mask", mask)


def _key_pad_mask(model, node, keys, pad):
    """The additive mask dropping ``pad`` padded keys behind ``keys`` real
    ones for attention ``node``: ``[1.., 1, keys + pad]``, one row for all
    queries, zero over the real keys and the lowest value of the attention's
    dtype over the padded ones.  The model holds one such constant per shape,
    which every attention of that shape reads."""
    rank, dtype = node.value.dim(), node.value.dtype
    name = f"attention_key_pad_{keys}_{keys + pad}_{rank}d_{dtype}"
    name = name.replace("torch.", "")
    held = model.graph.find_nodes(op="get_attr", target=name)
    if held:
        return held[0]
    dropped = torch.zeros((1,) * (rank - 1) + (keys + pad,), dtype=dtype)
    dropped[..., keys:] = torch.finfo(dtype).min
    with model.graph.inserting_before(node):
        mask = create_getattr_from_value(model, model.graph, name, dropped)
    propagate_shape(mask, model)
    return mask


def _pad_attention(
    model, node, multiple, reduction_width, takes_rows, fold_cache
):
    """Pad the tokens of attention ``node`` (``scaled_dot_product_attention``
    or ``sdpa_mx``) to a multiple of ``multiple``, the PE array's rows and
    columns, and what its two GEMMs sum over, the features and the keys, to
    one of ``reduction_width``, which their unit takes at once.

    Its keys always: the scores product emits one output feature per key
    and the context product sums over them; under MX they pad to whole
    blocks too, as the value and the probabilities are blocked along them.
    Its queries when there are more than ``multiple`` of them: a query tile
    is a whole number of the array's side or the whole query
    (``AttentionSpace.unit``), and the output is sliced back to the real
    rows.  The key and value pad with zeros, the query with zeros too, an
    MX operand with its scale (``pad_input_node``).  The mask drops the
    padded keys: an explicit additive mask pads with the lowest value of
    its dtype (the fill ``normalize_attention_operands`` gives a bool
    mask), its padded rows too, which are sliced off, and an attention with
    none gets one that is zero over the real keys and that fill over the
    padded ones.  A causal attention needs none while every real query row
    sits ahead of the first padded key.
    An attention with as many queries as keys goes on to the next number of
    tokens that the unit takes well (``takes_rows``); any other one may read a
    cache that a second stage reads too, with its own number of queries.
    Padded features add nothing to a score.  Its scale, which the op takes
    from the features, is written out, and the output is sliced back.

    Raises:
        NotImplementedError: A causal attention with more query rows than
            keys, whose later rows would see padded keys through the
            causal mask, which takes no explicit mask beside it.
    """
    query, key, value = node.args[:3]
    backwards = backwards_of(node)
    queries, keys = query.value.shape[-2], key.value.shape[-2]
    block = node.kwargs.get("block_size") or 1
    step = math.lcm(multiple, block, reduction_width)
    key_pad = -keys % step
    query_pad = (-queries) % multiple if queries > multiple else 0
    if queries == keys and queries > multiple:
        whole = keys + key_pad
        tokens = _padded_count(node, whole, step, takes_rows)
        if tokens != whole:
            key_pad = query_pad = tokens - keys
    features, outputs = query.value.shape[-1], value.value.shape[-1]
    feature_pad = 0
    if reduction_width > 1:
        feature_pad = (-features) % math.lcm(block, reduction_width)
    if not key_pad and not query_pad and not feature_pad:
        return
    causal = get_arg_value(node, 5, "is_causal", False)
    if causal and key_pad and queries > keys:
        raise NotImplementedError(
            f"{node.name} (scaled_dot_product_attention, is_causal): query "
            f"{tuple(query.value.shape)} over key {tuple(key.value.shape)}, "
            f"its {keys} keys padded to {keys + key_pad}: its query rows past "
            f"the {keys}th would see the padded keys"
        )
    logger.info(
        f"Padding the queries of {node} with {query_pad}, its keys with "
        f"{key_pad}, its features with {feature_pad}"
    )
    if feature_pad and node.kwargs.get("scale") is None:
        node.update_kwarg("scale", 1 / math.sqrt(features))
    pads = {key: (1, key_pad), value: (2, key_pad)}
    # A query that is also the key takes the key's rows.
    query_pad = max(pads.get(query, (0, 0))[1], query_pad)
    pads[query] = (0, query_pad)
    for operand, (position, pad) in pads.items():
        if not pad and not feature_pad:
            continue
        # The value's scale holds one row per block of keys, a partial
        # block counting as one; the query's and key's one per row.
        rows = operand.value.shape[-2]
        per_row = block if position == 2 else 1
        scale_pad = math.ceil((rows + pad) / per_row) - math.ceil(
            rows / per_row
        )
        # Along the features it is the other way round.
        per_feature = 1 if position == 2 else block
        wider_scale = math.ceil(
            (features + feature_pad) / per_feature
        ) - math.ceil(features / per_feature)
        rank = operand.value.dim()
        positions = [p for p in range(3) if node.args[p] is operand]
        for reader in (node, *backwards):
            read = [p for p in positions if reader.args[p] is operand]
            if not read:
                continue
            pad_input_node(
                model,
                reader,
                read,
                _end_padding(rank, {-2: pad, -1: feature_pad}),
                _end_padding(rank, {-2: scale_pad, -1: wider_scale}),
                fold_cache,
            )
    if get_arg_value(node, _RESIDUAL_POSITION, "query_residual") is not None:
        _pad_residual(model, node, query_pad, feature_pad)
    mask = get_arg_value(node, 3, "attn_mask", None)
    unpadded_mask = mask
    lowest = torch.finfo(node.value.dtype).min
    if isinstance(mask, Node):
        rank = mask.value.dim()
        rows = mask.value.shape[-2]
        if key_pad and mask.value.shape[-1] < keys:
            # The padded keys need elements of their own.
            size = [*mask.value.shape[:-1], keys]
            with model.graph.inserting_before(node):
                repeated = model.graph.call_function(
                    torch.ops.aten.expand.default, (mask, size)
                )
            propagate_shape(repeated)
            repeated.meta["dtype"] = mask.meta.get("dtype")
            node.replace_input_with(mask, repeated)
            mask = repeated
        grown = {-1: key_pad, -2: query_pad if rows == queries else 0}
        padded = insert_pad(model, mask, _end_padding(rank, grown), lowest)
        node.replace_input_with(mask, padded)
    elif key_pad and not causal:
        _set_attention_mask(
            node,
            _key_pad_mask(model, node, keys, key_pad),
        )
    propagate_shape(node)
    sizes = {-2: (queries, keys, keys), -1: (features, features, outputs)}
    for backward in backwards:
        pad_backward(model, node, backward, unpadded_mask, query_pad, sizes)
    if query_pad:
        # A padded query row attends over the keys like a real one: its
        # output rows hold no one known value.
        slice_output(model, node, (node.value.dim() - 2, 0, queries), None)
    if feature_pad:
        slice_output(model, node, (node.value.dim() - 1, 0, outputs), 0)


def _pad_residual(model, node, query_pad, feature_pad):
    """Pad what attention ``node`` reads of a split cache's open chunk
    (``split_kv_cache``), which it computes beside the keys: the chunk's query
    and mask have the query's rows, its query, key and value the features."""
    # A mask of one row serves all.
    serves_all = node.args[-1].value.shape[-2] == 1
    grown = (
        {-2: query_pad, -1: feature_pad},
        {-1: feature_pad},
        {-1: feature_pad},
        {-2: 0 if serves_all else query_pad},
    )
    for position, sizes in enumerate(grown, _RESIDUAL_POSITION):
        operand = node.args[position]
        padding = _end_padding(operand.value.dim(), sizes)
        if any(padding):
            padded = insert_pad(model, operand, padding, 0)
            node.update_arg(position, padded)


def pad_backward(model, attention, backward, mask, query_pad, sizes):
    """Pad ``backward``, the ``sdpa_backward`` of ``attention``, as
    ``_pad_attention`` padded the attention, behind the query, key and value
    that both read: it takes the attention's mask and scale, and the gradient
    with zeros in the padded rows and features, which add nothing to any
    gradient it gives.  Those are sliced back; what the slices drop is 0.

    Args:
        model: The graph, rewritten in place.
        attention: The padded attention.
        backward: Its backward, query, key and value padded.
        mask: The mask that the attention read ahead of its padding.
        query_pad: The rows added to the query.
        sizes: For the dims -2 and -1, what the gradients of the query, the
            key and the value had there.
    """
    if get_arg_value(backward, 3, "attn_mask") is mask:
        backward.update_arg(3, get_arg_value(attention, 3, "attn_mask", None))
    if attention.kwargs.get("scale") is not None:
        backward.update_kwarg("scale", attention.kwargs["scale"])
    gradient = backward.args[GRADIENT]
    grown = attention.value.shape[-1] - gradient.value.shape[-1]
    padding = _end_padding(gradient.value.dim(), {-2: query_pad, -1: grown})
    if query_pad or grown:
        backward.update_arg(GRADIENT, insert_pad(model, gradient, padding, 0))
    propagate_shape(backward)
    for index in range(3):
        result = result_at(backward, index)
        if result is None:
            continue
        propagate_shape(result)
        rank = result.value.dim()
        for dim, had in sizes.items():
            if result.value.shape[dim] > had[index]:
                slice_output(model, result, (rank + dim, 0, had[index]), 0)


def _padded_count(op, rows, step, takes_rows):
    """The next number of rows from ``rows`` on that the unit takes ``op`` well
    with, in whole ``step``s; ``rows`` if it does already, or if there is none
    up to twice as many."""
    if takes_rows(op, rows):
        return rows
    more = range(rows + -rows % step, 2 * rows + step, step)
    return next((count for count in more if takes_rows(op, count)), rows)


def _pad_rows(model, node, side, takes_rows, may_part, fold_cache):
    """Pad the rows of GEMM ``node``, a linear or a matmul, to a number that
    the PE array takes well, in whole ``side``s, and slice its output back."""
    input, weight = node.args[:2]
    if min(len(input.shape), len(weight.shape)) < 2:
        return
    rows = node.shape[-2]
    row_pad = _padded_count(node, rows, side, takes_rows) - rows
    if not row_pad:
        return
    has_outliers = node.kwargs.get("A_data") is not None
    if has_outliers and quantize_ahead(node, 0) is None:
        logger.warning(
            f"{node.name}: its {rows} rows, slow in blocks of equal size, are "
            "not padded: an op that is no GEMM reads the table of its outliers"
        )
        return
    logger.info(f"Padding GEMM {node} with {row_pad} rows")
    to_softmax = ops_to_softmax(node)
    # Another GEMM that reads the same quantized input may have padded it.
    if input.shape[-2] == rows:
        # An MX input has scales for each row.
        pad = _end_padding(len(input.shape), {-2: row_pad})
        pad_input_node(model, node, (0,), pad, pad, fold_cache)
    propagate_shape(node)
    # A row of zeros gives zeros, or with a bias the bias.
    dropped = 0 if get_arg_value(node, 2, "bias") is None else None
    # A crop of the channels stays ahead of that of the rows.
    crop = len(node.shape) - 2, 0, rows
    output, dropped = behind_pair(node, crop, dropped, may_part)
    reader = next(iter(output.users), None)
    if to_softmax:
        _widen_rows(model, node, to_softmax, rows, row_pad)
        output, dropped = to_softmax[-1], None
    elif len(output.users) == 1 and DROPPED_VALUE in reader.meta:
        propagate_shape(reader)
        output = reader
    slice_output(model, output, crop, dropped)


def _widen_rows(model, gemm, ops, rows, pad):
    """Have ``ops``, those from ``gemm`` to a softmax (``ops_to_softmax``),
    compute on its ``pad`` new rows too.  Another operand with ``rows`` rows,
    such as a mask, gets as many of zeros."""
    widened = {gemm}
    for op in ops:
        for operand in op.all_input_nodes:
            shape = operand.shape
            if operand in widened or len(shape) < 2 or shape[-2] != rows:
                continue
            longer = _end_padding(len(shape), {len(shape) - 2: pad})
            longer = insert_pad(model, operand, longer, 0)
            op.replace_input_with(operand, longer)
        propagate_shape(op)
        widened.add(op)


def _pad_pool_channels(model, node, vector_lanes, fold_cache):
    """Pad the channels of pool ``node`` to whole vectors of ``vector_lanes``
    with zeros, and slice its result back: a fetch reads each pixel as whole
    vectors.  A window of zeros pools to 0."""
    channels = node.args[0].shape[-3]
    padding = (-channels) % vector_lanes
    if not padding:
        return
    logger.info(f"Padding the channels of pool {node} with {padding}")
    input = node.args[0]
    rank = len(input.shape)
    pad = _end_padding(rank, {-3: padding})
    node.update_arg(0, insert_pad(model, input, pad, 0, fold_cache))
    propagate_shape(node)
    slice_output(model, node, (rank - 3, 0, channels), 0)


def pad_matrix_op_dimensions(
    model: GraphModule,
    pe_array_size,
    vector_lanes,
    reduction_width,
    pads,
    takes_rows,
    may_part,
    fold_cache: bool = FOLD_PAD_INTO_CACHE,
) -> GraphModule:
    """Pad each GEMM's operands so its channels fill the unit it runs on, and
    its rows if no equal blocks fit them (``_pad_rows``), each
    attention's tokens and features so its GEMMs' do (``_pad_attention``),
    and each 2-D pool's channels so its pixels are whole vectors
    (``_pad_pool_channels``).

    Input channels pad to a multiple of the PE array's number of rows, of
    the GEMM's MX block and of the reduction width its unit needs;
    output channels pad to a multiple of the PE array's number of columns,
    and the output is sliced back to its original channels, right behind the
    op if these are less than one vector.

    Args:
        model: The graph to transform.
        pe_array_size: The PE array's ``(input, output)`` channel counts.
        vector_lanes: Lanes the vector unit computes at once.
        reduction_width: The target's ``Backend.reduction_width``: the
            width a GEMM's reduction pads to a multiple of for its unit.
        pads: The target's ``Backend.pads_matrix_op``: whether a matrix
            op's or pool's channels pad at all.
        takes_rows: The target's ``Backend.takes_rows``.
        may_part: The target's ``Backend.may_part``.
        fold_cache: Take a pad on a KV-cache write into the buffer.

    Returns:
        ``model``.
    """
    for node in list(model.graph.nodes):
        if node.target in (_SDPA, _SDPA_MX):
            _pad_attention(
                model,
                node,
                math.lcm(*pe_array_size),
                reduction_width(node),
                takes_rows,
                fold_cache,
            )
            continue
        if node.target in _POOLS_2D and pads(node):
            _pad_pool_channels(model, node, vector_lanes, fold_cache)
        if not is_gemm_op(node) or not pads(node):
            continue
        if is_grouped_conv(node):
            continue

        is_dw = is_depthwise_conv(node)
        is_conv = is_conv2d(node)
        is_mm = is_matmul(node)
        if is_conv and not is_dw and get_arg_value(node, 6, "groups", 1) != 1:
            # More channels would be read by other groups.
            continue

        input, weight = node.args[0], node.args[1]
        ic = input.shape[1] if is_conv else input.shape[-1]
        # Not the weight's: another GEMM that reads it may have padded it.
        oc = node.shape[1] if is_conv else node.shape[-1]

        # The contraction pads to whole PE rows, whole MX blocks and whole
        # chunks of its unit's reduction width, and its scales to one per
        # block, a partial block counting as one; the outputs pad to whole
        # PE columns.
        bs = node.kwargs.get("block_size", 1)
        multiple = math.lcm(pe_array_size[0], bs, reduction_width(node))
        padding_ic = (multiple - (ic % multiple)) % multiple
        padding_ic_scale = (ic + padding_ic) // bs - math.ceil(ic / bs)
        padding_oc = (-oc) % pe_array_size[1]

        if padding_ic:
            ic_dim = -3 if is_conv else -1
            ndim = len(input.shape)
            pad_input_node(
                model,
                node,
                (0,),
                _end_padding(ndim, {ic_dim: padding_ic}),
                _end_padding(ndim, {ic_dim: padding_ic_scale}),
                fold_cache,
            )

        # A depthwise conv's groups grow with its channels, and its weight
        # grows only along its output channels.
        if is_dw:
            node.args = node.args[:-1] + (node.args[-1] + padding_ic,)
            padding_oc = padding_ic
            padding_ic = padding_ic_scale = 0

        if is_conv:
            ic_dim, oc_dim = -3, -4  # (out, in, kH, kW)
        elif is_mm:
            ic_dim, oc_dim = -2, -1  # (in, out)
        else:
            ic_dim, oc_dim = -1, -2  # (out, in)
        if not is_conv:
            # The weight pads its own contraction to the input's padded
            # size: one another GEMM already padded, as a quantized weight
            # both read, is longer than the input.
            weight_ic = weight.shape[ic_dim]
            padding_ic = ic + padding_ic - weight_ic
            padding_ic_scale = (weight_ic + padding_ic) // bs - math.ceil(
                weight_ic / bs
            )

        padding_weight_oc = oc + padding_oc - weight.shape[oc_dim]
        if padding_ic or padding_weight_oc:
            ndim = len(weight.shape)
            pad_input_node(
                model,
                node,
                (1,),
                _end_padding(
                    ndim, {ic_dim: padding_ic, oc_dim: padding_weight_oc}
                ),
                _end_padding(
                    ndim, {ic_dim: padding_ic_scale, oc_dim: padding_weight_oc}
                ),
                fold_cache,
            )

        bias = get_arg_value(node, 2, "bias")
        if padding_oc and bias is not None:
            new_bias = insert_pad(model, bias, [0, padding_oc], 0)
            node.replace_input_with(bias, new_bias)

        propagate_shape(node)
        if padding_oc:
            # The padded output channels read zero weights (and a zero
            # bias), so they hold 0.
            slice_dim = 1 if is_conv else -1
            crop = slice_dim, 0, oc
            output, dropped = behind_pair(node, crop, 0, may_part)
            slice_output(model, output, crop, dropped, oc >= vector_lanes)

    # Behind every channel's: two GEMMs may read one weight, and the second
    # takes its traced channels from its own shape above.
    side = math.lcm(*pe_array_size)
    for node in filter(is_gemm_op, list(model.graph.nodes)):
        if not is_conv2d(node):
            _pad_rows(model, node, side, takes_rows, may_part, fold_cache)

    model.graph.lint()
    model.graph.eliminate_dead_code()
    model.recompile()
    return model


def _pad_quantize_mx(model, node, vector_lanes, fold_cache):
    input = node.args[0]
    axes = get_arg_value(node, 2, "axes")
    block_size = get_arg_value(node, 3, "block_size")
    ndim = len(input.shape)
    axes = {a % ndim for a in axes}

    # A tile boundary on the last dim must land on a multiple of the lanes,
    # and no quantization block may straddle two tiles, so each quant axis must
    # land on a block multiple.  A dim that is both must satisfy their lcm.  We
    # do not rely on the GEMM input padding to have aligned the last dim.
    pad_dims = {}
    for i in range(ndim):
        multiple = 1
        if i == ndim - 1:
            multiple = vector_lanes
        if i in axes:
            multiple = math.lcm(multiple, block_size)
        if multiple > 1 and input.shape[i] % multiple:
            pad_dims[i] = (-input.shape[i]) % multiple

    if not pad_dims:
        return

    logger.info(f"Padding quantize_mx {node} with {pad_dims}")

    getitems = list(node.users)
    orig_shapes = {g: tuple(g.shape) for g in getitems}

    new_input = insert_pad(
        model, input, _end_padding(ndim, pad_dims), 0, fold_cache
    )
    node.replace_input_with(input, new_input)
    propagate_shape(node)

    # Slice each output back to its pre-pad shape, but only along dims that
    # actually grew: the quantized value carries every padded dim, whereas the
    # scale grows only where the pad added whole blocks or non-quant columns.
    is_mx = node.target is torch.ops.quantized_ops.quantize_mx.default
    for g in getitems:
        propagate_shape(g)
        # The code of a zero is zero, unless a zero point shifts it.
        dropped = 0 if is_mx and g.args[1] == 1 else None
        _slice_back(model, g, orig_shapes[g], dropped)


def _slice_back(model, value, shape, dropped) -> None:
    """Point the readers of ``value``, grown at the end of some dims, at a
    slice of it in ``shape``, which it had before.  ``dropped`` is what every
    element behind that holds (``DROPPED_VALUE``), or None."""
    users = list(value.users)
    sliced = value
    for dim, size in enumerate(shape):
        if value.shape[dim] != size:
            with model.graph.inserting_after(sliced):
                sliced = model.graph.call_function(
                    torch.ops.aten.slice.Tensor, (sliced, dim, 0, size)
                )
            propagate_shape(sliced)
            sliced.meta["dtype"] = value.meta.get("dtype")
            if dropped is not None:
                sliced.meta[DROPPED_VALUE] = dropped
    if sliced is not value:
        for user in users:
            user.replace_input_with(value, sliced)


def _pad_dequantize_by_blocks(model, node, fold_cache) -> None:
    """Grow the codes that ``node``, a dequantize by blocks, reads to whole
    blocks.  Of several blocks the last can have fewer codes, but the unit
    repeats each scale for as many.  The result is sliced back."""
    codes, scale = node.args[:2]
    block_size = get_arg_value(node, 4, "block_size")
    if block_size is None:
        return
    shape = tuple(node.shape)
    pad_dims = {
        axis % len(shape): -shape[axis] % block_size
        for axis in get_arg_value(node, 3, "axes")
        if scale.shape[axis] > 1 and shape[axis] % block_size
    }
    if not pad_dims:
        return
    logger.info(f"Padding dequantize {node} with {pad_dims}")
    pad = _end_padding(len(shape), pad_dims)
    node.update_arg(0, insert_pad(model, codes, pad, 0, fold_cache))
    propagate_shape(node)
    is_symmetric = get_arg_value(node, 2, "zero_point") is None
    _slice_back(model, node, shape, 0 if is_symmetric else None)


# The ops that hand an infinite element of their first operand on
# unchanged whatever finite value they add to it or take from it.
_ADDS_TO_FIRST = (torch.ops.aten.add.Tensor, torch.ops.aten.sub.Tensor)


def _operand_keeping_fill(model, op, fill):
    """Which operand of ``op`` may a pad of ``op``'s last dim with ``fill``
    be taken onto instead, so ``op`` computes the padded elements itself?

    ``op`` must be an elementwise op read by one op alone, with one operand
    of its own shape, the one returned, and every other operand broadcast
    along the last dim (one element in it), so none of them needs a pad;
    and it must compute ``fill`` from a ``fill`` element of that operand.
    That is evaluated when every other operand is a constant ``model``
    holds; with any other, only an infinite ``fill`` the op adds a value to
    or takes one from (``_ADDS_TO_FIRST``) is known to stay ``fill``, for
    every finite value.

    Returns:
        The operand, or ``None`` when the pad cannot be taken above ``op``.
    """
    if (
        not isinstance(op, Node)
        or op.op != "call_function"
        or not is_elementwise_node(op)
        or len(op.users) != 1
    ):
        return None
    wide = [n for n in op.all_input_nodes if n.shape and n.shape[-1] != 1]
    if len(wide) != 1 or tuple(wide[0].shape) != tuple(op.shape):
        return None
    data = wide[0]
    constants = {}
    for operand in op.all_input_nodes:
        if operand is data:
            continue
        if operand.op != "get_attr" or operand.target in state_buffers(model):
            break
        value = fetch_attr(model, operand.target)
        # A stand-in for a constant computed later holds no values yet.
        if isinstance(value, FakeTensor):
            break
        constants[operand] = value
    else:
        shape = (*data.shape[:-1], 1)
        constants[data] = torch.full(shape, fill, dtype=data.value.dtype)
        args, kwargs = map_arg((op.args, op.kwargs), constants.__getitem__)
        values = op.target(*args, **kwargs).unique()
        keeps = values.numel() == 1 and values.item() == fill
        return data if keeps else None
    adds = op.target in _ADDS_TO_FIRST and op.args[0] is data
    return data if adds and math.isinf(fill) else None


def _mask_instead_of_pad(model, reader, input, pad):
    """``input``, which op ``reader`` takes to a softmax, with ``pad`` elements
    more in each row that count for nothing: those that a slice above cut off,
    under a mask.  A kernel that computes ``input`` can go on with the softmax
    then, as it cannot pad what it computes.

    Returns:
        The wider ``input``: the sum of it and a mask (``_key_pad_mask``), or,
        if it adds a mask already, that sum with the mask padded.  None if no
        slice cut off as many elements, all of one finite value.
    """
    add, size = torch.ops.aten.add.Tensor, input.shape[-1]
    if (wide := _without_slice(input, pad)) is not None:
        mask = _key_pad_mask(model, reader, size, pad)
        with model.graph.inserting_before(reader):
            masked = model.graph.call_function(add, (wide, mask))
        propagate_shape(masked)
        return masked
    if input.target is not add or len(input.users) != 1:
        return None
    for place, other in ((0, 1), (1, 0)):
        mask = input.args[other]
        if not isinstance(mask, Node) or mask.shape[-1:] != (size,):
            continue
        if (wide := _without_slice(input.args[place], pad)) is not None:
            input.update_arg(place, wide)
            hides = insert_pad(model, mask, [0, pad], float("-inf"))
            input.update_arg(other, hides)
            propagate_shape(input)
            return input
    return None


def _without_slice(value, pad):
    """``value`` with the last ``pad`` elements of each row that a slice above
    cut off, all of one finite value; None if there is no such slice.  If views
    lie between, ``value`` itself is widened."""
    cancel, chain, dims = _find_slice_behind_pad(value, [0, pad])
    if cancel is None or not math.isfinite(cancel.meta[DROPPED_VALUE]):
        return None
    if not chain:
        return cancel.args[0]
    _drop_slice_through_chain(cancel, chain, dims)
    return value


def pad_softmax_lanes(model, node, vector_lanes):
    """Pad the last dim of softmax or log-softmax ``node``'s input to whole
    ``vector_lanes`` with ``-inf`` and slice its result back: the hardware
    fetches the row in lane groups, and a ``-inf`` adds nothing to the
    row's maximum or its sum of exponentials.  A row already whole lane
    groups is left as it is.

    The pad goes above the elementwise ops feeding the softmax that compute
    ``-inf`` from a ``-inf`` element (``_operand_keeping_fill``), as
    ``x - max`` does: they compute on the padded row with the softmax, and
    the pad is done where the row is read.

    Args:
        model: The graph module, rewritten in place.
        node: The softmax or log-softmax, over its last dim.
        vector_lanes: Lanes the vector unit computes at once.
    """
    fill = float("-inf")
    orig = node.args[0].shape[-1]
    pad_k = (-orig) % vector_lanes
    if pad_k == 0:
        return

    logger.info(f"Padding softmax {node} with {pad_k}")

    # ``reader`` reads the padded tensor; ``crossed`` holds the ops from it
    # down to the softmax, which compute on the padded row.
    reader, input = node, node.args[0]
    crossed = []
    while (data := _operand_keeping_fill(model, input, fill)) is not None:
        crossed.insert(0, input)
        reader, input = input, data

    new_input = _mask_instead_of_pad(model, reader, input, pad_k)
    if new_input is None:
        new_input = insert_pad(model, input, [0, pad_k], fill)
    reader.replace_input_with(input, new_input)
    for op in [*crossed, node]:
        propagate_shape(op)

    with model.graph.inserting_after(node):
        slice_node = model.graph.call_function(
            torch.ops.aten.slice.Tensor,
            (node, -1, 0, orig),
        )
    node.replace_all_uses_with(slice_node)
    slice_node.replace_input_with(slice_node, node)
    propagate_shape(slice_node)
    slice_node.meta["dtype"] = node.meta.get("dtype")
    # The -inf lanes' exponentials are 0.
    slice_node.meta[DROPPED_VALUE] = 0
    while (reader := _lane_by_lane_reader(slice_node)) is not None:
        slice_node = _crop_after(model, slice_node, reader)


def pad_whole_rows(model, takes_rows) -> None:
    """Pad the rows of each norm and softmax to the next number that its unit
    takes well, and slice its output back.

    Such an op needs each row whole, so a tile cuts only the rows, into blocks
    of equal size: 281 rows, a prime, would go one at a time where all of them
    do not fit.

    Args:
        model: The graph, rewritten in place.
        takes_rows: The target's ``Backend.takes_rows``.
    """
    for node in list(model.graph.nodes):
        dim = -whole_row_dims(node) - 1
        if dim == -1 or len(node.shape) < -dim:
            continue
        value, count = node.args[0], node.shape[dim]
        padded = _padded_count(node, count, 1, takes_rows)
        if padded == count:
            continue
        logger.info(f"Padding {node}'s {count} rows to {padded}")
        rank = len(node.shape)
        pad = _end_padding(rank, {dim: padded - count})
        node.replace_input_with(value, insert_pad(model, value, pad, 0))
        propagate_shape(node)
        # A softmax makes no zeros of them, nor does a bias.
        slice_output(model, node, (rank + dim, 0, count), None)
    model.graph.lint()
    model.recompile()


# The operands of a quantize or dequantize that are lookup tables, not
# values broadcast against its input.
_QUANTIZE_TABLES = frozenset(
    {"qmap", "input_qmap", "output_qmap", "output_code"}
)
# The quantizes and dequantizes a crop may move below, when per tensor.
_PER_TENSOR_CODECS = (
    torch.ops.quantized_ops.quantize.default,
    torch.ops.quantized_ops.dequantize.default,
)


def _lane_by_lane_reader(crop):
    """The op reading ``crop``, a slice of a padded last dim, that computes
    each element of its last dim from that element of ``crop`` alone, so
    it may compute on the padded row and be cropped after; ``None`` when
    ``crop`` has no such single reader.

    The op is elementwise, reads ``crop`` as its first operand and every
    other operand broadcast along the last dim (one element in it); a
    quantize or dequantize is per tensor (no axes, no block, no seed) and
    its tables are no such operand.  Its own value has one reader: a value
    several readers read is copied into them or stored, so a crop below it
    would leave the padded rows stored for them to read again.
    """
    if len(crop.users) != 1:
        return None
    (op,) = crop.users
    if (
        op.op != "call_function"
        or len(op.users) != 1
        or not is_elementwise_node(op)
        or not op.args
        or op.args[0] is not crop
    ):
        return None
    arguments = list(zip(op.target._schema.arguments, op.args))
    arguments += [
        (a, op.kwargs[a.name])
        for a in op.target._schema.arguments
        if a.name in op.kwargs
    ]
    for argument, value in arguments[1:]:
        if op.target in _PER_TENSOR_CODECS:
            if argument.name in ("axes", "block_size", "seed") and (
                value is not None
            ):
                return None
            if argument.name in _QUANTIZE_TABLES:
                continue
        if value is crop:
            return None
        if isinstance(value, Node) and value.shape and value.shape[-1] != 1:
            return None
    return op


def _crop_after(model, crop, op):
    """Have ``op``, ``crop``'s one reader (``_lane_by_lane_reader``),
    compute on the padded row ``crop`` slices and crop its result instead;
    returns the new crop.  The new crop's dropped elements hold one known
    value (``DROPPED_VALUE``) when ``op`` computes it from ``crop``'s, its
    other operands constants ``model`` holds."""
    graph = model.graph
    op.replace_input_with(crop, crop.args[0])
    propagate_shape(op)
    with graph.inserting_after(op):
        moved = graph.call_function(
            torch.ops.aten.slice.Tensor, (op, *crop.args[1:])
        )
    op.replace_all_uses_with(
        moved, delete_user_cb=lambda user: user is not moved
    )
    propagate_shape(moved)
    moved.meta["dtype"] = op.meta.get("dtype")
    dropped = _computed_from_dropped(model, op, crop)
    if dropped is not None:
        moved.meta[DROPPED_VALUE] = dropped
    graph.erase_node(crop)
    return moved


def _computed_from_dropped(model, op, crop):
    """What ``op`` computes from an element ``crop`` dropped, when ``crop``
    knows it (``DROPPED_VALUE``) and every other tensor operand of ``op`` is
    a constant ``model`` holds; ``None`` otherwise."""
    if DROPPED_VALUE not in crop.meta:
        return None
    source = crop.args[0].value
    values = {}
    for operand in op.all_input_nodes:
        if operand is crop.args[0]:
            values[operand] = torch.full(
                (1,) * source.dim(),
                crop.meta[DROPPED_VALUE],
                dtype=source.dtype,
            )
            continue
        if operand.op != "get_attr" or operand.target in state_buffers(model):
            return None
        value = fetch_attr(model, operand.target)
        if isinstance(value, FakeTensor):
            return None
        values[operand] = value
    args, kwargs = map_arg((op.args, op.kwargs), values.__getitem__)
    result = op.target(*args, **kwargs)
    if result.numel() != 1:
        return None
    return result.item()


# Stand-ins for an operand whose values are not known: a fill holds for every
# finite value when it holds for these, in the ops of ``_LINEAR_OPS``.
_ANY_FINITE = (1.0, -3.0, 0.5, 1e4)
_LINEAR_OPS = (
    torch.ops.aten.mul.Tensor,
    torch.ops.aten.div.Tensor,
    torch.ops.aten.add.Tensor,
    torch.ops.aten.sub.Tensor,
)
# The ops an infinite element may go through: the unit computes an activation
# as a polynomial, which none leaves finite.
_TAKES_INFINITY = (
    *_LINEAR_OPS,
    torch.ops.aten.exp.default,
    torch.ops.aten._to_copy.default,
)


# The ops no element of whose result is negative.
_NON_NEGATIVE_OPS = (
    torch.ops.aten.abs.default,
    torch.ops.aten.relu.default,
    torch.ops.aten.exp.default,
    torch.ops.aten.sigmoid.default,
)


def _is_non_negative(value):
    """Whether no element of ``value`` can be negative."""
    while value.target in _PAD_IMMUNE_OPS:
        value = value.args[0]
    if value.target is torch.ops.aten.pow.Tensor_Scalar:
        return value.args[1] == 2
    return value.target in _NON_NEGATIVE_OPS


def _is_wide(operand, dim, size):
    """Whether ``operand`` follows a row of ``size`` elements along ``dim``,
    counted from the last, rather than broadcasts one element of it."""
    shape = operand.shape
    return len(shape) >= -dim and shape[dim] == size and size > 1


def _computed_fill(model, op, dim, fills):
    """What elementwise ``op`` computes from the elements ``fills`` of its
    operands that follow the row along ``dim``, whatever finite value the
    others hold; ``None`` when that is not one value.

    A constant of ``model`` is taken as it is. Another operand's value is not
    known, so ``op`` must be linear in it (``_LINEAR_OPS``)."""
    constants, unknown = {}, []
    for operand in op.all_input_nodes:
        rank = len(operand.shape)
        dtype = operand.value.dtype
        if operand in fills:
            constants[operand] = torch.full(
                (1,) * rank, fills[operand], dtype=dtype
            )
        elif operand.op != "get_attr" or operand.target in state_buffers(model):
            unknown.append(operand)
        else:
            constants[operand] = fetch_attr(model, operand.target)
            # A stand-in for a constant computed later holds no values yet.
            if isinstance(constants[operand], FakeTensor):
                return None
    if unknown and op.target not in _LINEAR_OPS:
        return None
    found = set()
    for value in _ANY_FINITE if unknown else (0.0,):
        for operand in unknown:
            constants[operand] = torch.full(
                (1,) * len(operand.shape), value, dtype=operand.value.dtype
            )
        args, kwargs = map_arg((op.args, op.kwargs), constants.__getitem__)
        found.update(op.target(*args, **kwargs).unique().tolist())
    if len(found) != 1 or any(math.isnan(value) for value in found):
        return None
    return found.pop()


def _elementwise_operands(op):
    """The operands of ``op`` without its tables, each once; ``None`` unless it
    computes every element from those at the same place in them."""
    if op.op != "call_function" or not is_elementwise_node(op):
        return None
    tables = ()
    if op.target in _PER_TENSOR_CODECS:
        named = dict(
            zip((a.name for a in op.target._schema.arguments), op.args)
        )
        named.update(op.kwargs)
        if any(
            named.get(n) is not None for n in ("axes", "block_size", "seed")
        ):
            return None
        tables = [named.get(name) for name in _QUANTIZE_TABLES]
    return [n for n in op.all_input_nodes if n not in tables]


def _row_operands(op, dim, size):
    """The operands of ``op`` that follow its row of ``size`` elements along
    ``dim`` (``_is_wide``), each once; ``None`` when ``op`` computes an element
    of the row from others of it, or reads one otherwise than by position."""
    operands = _elementwise_operands(op)
    if operands is None or len(op.shape) < -dim or op.shape[dim] != size:
        return None
    return [n for n in operands if _is_wide(n, dim, size)]


def _fill_behind(model, value, dim, pad):
    """What the elements behind the row of ``value`` hold in the padded value
    it was cropped from, or is computed from; ``None`` when there is none."""
    size = value.shape[dim]
    if value.target is torch.ops.aten.slice.Tensor:
        source = value.args[0]
        at = get_arg_value(value, 1, "dim", 0) % len(value.shape)
        start = get_arg_value(value, 2, "start", 0)
        end = get_arg_value(value, 3, "end")
        whole = (at - len(value.shape), start, end)
        if whole == (dim, 0, size) and source.shape[dim] == size + pad:
            return value.meta.get(DROPPED_VALUE)
        return None
    operands = _row_operands(value, dim, size)
    if not operands:
        return None
    fills = {n: _fill_behind(model, n, dim, pad) for n in operands}
    if None in fills.values():
        return None
    return _computed_fill(model, value, dim, fills)


def _has_room_behind(value, dim, pad, fill, on_unit):
    """Whether the op that always shares the kernel of what makes ``value``, a
    dequantize, can read ``pad`` more elements of ``fill`` along ``dim``:
    ``value`` is loaded, or was cropped from a row that holds them."""
    source = value
    while is_view(source) or is_data_move(source):
        if (
            source.meta.get(DROPPED_VALUE) == fill
            and source.shape[dim:] == value.shape[dim:]
            and source.args[1] % len(source.shape) == len(source.shape) + dim
            and source.args[0].shape[dim] >= value.shape[dim] + pad
        ):
            return True
        source = source.args[0]
    return not on_unit(source)


def _operand_fills(model, op, dim, pad, fill, on_unit):
    """The fill of each operand of ``op`` that follows its row along ``dim``
    from which ``op`` computes ``fill``; ``None`` when no pad may be taken
    above ``op``: the CPU, unlike a unit (``on_unit``), would work on the pad
    too, and it would part a dequantize from its GEMM (``_has_room_behind``).
    """
    operands = _row_operands(op, dim, op.shape[dim])
    if not operands or not on_unit(op):
        return None
    added = [-a for a in op.args if isinstance(a, (int, float))]
    choices = []
    for operand in operands:
        # First what lies behind it already, which costs no pad.
        known = _fill_behind(model, operand, dim, pad)
        tried = [*([] if known is None else [known]), fill, 0.0, 1.0, *added]
        if op.target in _TAKES_INFINITY:
            tried.append(float("-inf"))
        finite = op.target in _TAKES_INFINITY or not math.isinf(fill)
        choices.append([f for f in tried if finite or not math.isinf(f)])
    for fills in itertools.product(*choices):
        fills = dict(zip(operands, fills))
        if _computed_fill(model, op, dim, fills) == fill and (
            op.target not in CALIBRATED_QDQ_OPS
            or all(
                _has_room_behind(n, dim, pad, behind, on_unit)
                for n, behind in fills.items()
            )
        ):
            return fills
    return None


def _keeps_rows(value):
    """Whether ``value`` is a view that only regroups the rows of its
    source."""
    if value.op != "call_function" or not is_view(value):
        return False
    before = value.args[0].shape
    return len(before) > 0 and before[-1] == value.shape[-1] > 1


def _pads_with(value, fill):
    """Whether ``value`` is a pad that adds nothing but ``fill``."""
    return (
        value.target is _PAD
        and get_arg_value(value, 2, "value", 0) == fill
        and min(value.args[1]) >= 0
    )


def _move(model, target, value, arg):
    """``value`` behind ``target``, a reshape or permute to ``arg``."""
    moved = model.graph.call_function(target, (value, arg))
    propagate_shape(moved)
    moved.meta["dtype"] = value.meta.get("dtype")
    return moved


def _pad_row(model, value, reader, dim, pad, fill, on_unit):
    """``value`` with ``pad`` elements of ``fill`` behind its row along
    ``dim``, for ``reader``.

    The pad goes above the elementwise ops that compute ``fill`` from fills of
    their operands (``_operand_fills``), so that it is done where the operands
    are read, or cancels a crop. Another reader of such an op reads its row
    cropped back, or its own cast of a loaded one. The pad goes above a view
    that keeps the rows too, so that all who read them padded read one pad, and
    above another pad with ``fill``."""
    if dim == -1 and _keeps_rows(value):
        shape = [*value.shape[:-1], value.shape[-1] + pad]
        if any(user is not reader for user in value.users):
            # The others keep the view, and with it their rows of its source.
            with model.graph.inserting_after(value):
                value = model.graph.node_copy(value)
            propagate_shape(value)
        source = value.args[0]
        padded = _pad_row(model, source, value, dim, pad, fill, on_unit)
        value.target, value.kwargs = torch.ops.aten.reshape.default, {}
        value.args = (padded, shape)
        propagate_shape(value)
        return value
    if _pads_with(value, fill):
        if any(user is not reader for user in value.users):
            # The others keep the pad, and with it their rows of its source.
            with model.graph.inserting_after(value):
                value = model.graph.node_copy(value)
            propagate_shape(value)
        source = value.args[0]
        padded = _pad_row(model, source, value, dim, pad, fill, on_unit)
        value.replace_input_with(source, padded)
        propagate_shape(value)
        return value
    fills = _operand_fills(model, value, dim, pad, fill, on_unit)
    if fills is None:
        rank = len(value.shape)
        return insert_pad(model, value, _end_padding(rank, {dim: pad}), fill)
    size = value.shape[dim]
    others = [user for user in value.users if user is not reader]
    if (
        others
        and is_float_cast(value)
        and not is_elementwise_node(value.args[0])
    ):
        # The pass that reads a loaded value casts it, so the others keep
        # theirs. A computed value would take a second pass.
        with model.graph.inserting_before(value):
            value = model.graph.node_copy(value)
        propagate_shape(value)
        others = []
    for operand, operand_fill in fills.items():
        if operand not in value.all_input_nodes:
            # Another operand is computed from it, so it is padded already, and
            # ``value`` reads its row cropped back.
            operand = next(
                read
                for read in value.all_input_nodes
                if DROPPED_VALUE in read.meta and read.args[0] is operand
            )
        padded = _pad_row(
            model, operand, value, dim, pad, operand_fill, on_unit
        )
        value.replace_input_with(operand, padded)
    propagate_shape(value)
    if others:
        with model.graph.inserting_after(value):
            crop = model.graph.call_function(
                torch.ops.aten.slice.Tensor,
                (value, len(value.shape) + dim, 0, size),
            )
        propagate_shape(crop)
        crop.meta["dtype"] = value.meta.get("dtype")
        crop.meta[DROPPED_VALUE] = fill
        for user in others:
            user.replace_input_with(value, crop)
    return value


_FOLDS = (
    torch.ops.aten.sum.dim_IntList,
    torch.ops.aten.mean.dim,
    torch.ops.aten.amax.default,
)


def _folded_dims(fold):
    """The dims of its operand that reduction ``fold`` folds, from the front."""
    rank = len(fold.args[0].shape)
    dims = get_arg_value(fold, 1, "dim") or range(rank)
    return sorted(dim % rank for dim in dims)


def _full_shape(value, rank):
    """The shape of ``value`` as an operand of an op of ``rank`` dims."""
    return (1,) * (rank - len(value.shape)) + tuple(value.shape)


def _join_folded_dims(model, node, first):
    """Have reduction ``node`` fold its operand's dims from ``first`` on, all of
    which it reduces, as one."""
    source, dims = node.args[:2]
    shape, result = list(source.shape), list(node.shape)
    reshape = torch.ops.aten.reshape.default
    count, order = len(shape) - first, []
    if source.target is torch.ops.aten.permute.default:
        order = [d % len(shape) for d in source.args[1]]
    if order and order[first:] == [order[first] + i for i in range(count)]:
        # The view goes above the permute, which a load does with the pad.
        start = order[first]
        before = list(source.args[0].shape)
        before[start : start + count] = [math.prod(shape[first:])]
        kept = [d if d < start else d - count + 1 for d in order[:first]]
        moves = [(reshape, before), (source.target, [*kept, start])]
        source = source.args[0]
    else:
        moves = [(reshape, [*shape[:first], math.prod(shape[first:])])]
    with model.graph.inserting_before(node):
        for target, arg in moves:
            source = _move(model, target, source, arg)
    ahead = [d % len(shape) for d in dims if d % len(shape) < first]
    node.args = (source, [*ahead, first], *node.args[2:])
    propagate_shape(node)
    if list(node.shape) == result:
        return
    with model.graph.inserting_after(node):
        viewed = _move(model, reshape, node, result)
    node.replace_all_uses_with(
        viewed, delete_user_cb=lambda user: user is not viewed
    )


def _operands_along(op, batch):
    """The tensors ``op`` reads, when it computes what lies at each place of
    ``batch``, its first dims, from the same place of theirs or from values
    that serve every place; else ``None``."""
    count = len(batch)
    if op.op != "call_function" or op.shape[:count] != batch:
        return None
    if op.target in _FOLDS or is_view(op):
        source = op.args[0]
        folds_batch = op.target in _FOLDS and _folded_dims(op)[0] < count
        alike = source.shape[:count] == batch and not folds_batch
        return [source] if alike else None
    operands = _elementwise_operands(op)
    if operands is None:
        return None
    for operand in operands:
        ahead = _full_shape(operand, len(op.shape))[:count]
        serves_all = math.prod(ahead) == 1 and operand.shape[:count] != batch
        if ahead != batch and not serves_all:
            return None
    # One element serves every place, unless it has more dims than are left once
    # those of the batch are one.
    left = len(op.shape) - count + 1
    return [
        n for n in operands if math.prod(n.shape) > 1 or len(n.shape) > left
    ]


def _short_row_ops(fold, count, lanes, on_unit):
    """The ops around reduction ``fold`` that compute on short rows behind its
    operand's first ``count`` dims; ``None`` when one of them cannot be turned
    with it, or reads the rows padded, and would leave its kernel or load an
    operand again."""
    batch = fold.args[0].shape[:count]

    def computes(op):
        folds_or_maps = op.target in _FOLDS or is_elementwise_node(op)
        return folds_or_maps and on_unit(op)

    def is_short(op):
        if not (computes(op) or is_view(op)):
            return False
        return math.prod(op.shape[-1:]) % lanes != 0

    def is_padded(op):
        # Another reduction may have had the rows padded.
        crops_pad = DROPPED_VALUE in op.meta and computes(op.args[0])
        return crops_pad or op.target is _PAD

    found, left = {fold}, [fold]
    while left:
        op = left.pop()
        operands = _operands_along(op, batch)
        # Those that read the same operand share its load.
        beside = {user for operand in operands for user in operand.users}
        for near in {*operands, *op.users, *beside} - found:
            if is_padded(near):
                return None
            if not is_short(near):
                continue
            if _operands_along(near, batch) is not None:
                found.add(near)
                left.append(near)
            elif computes(near):
                return None
    # A load does the view of what it brings, ahead of its permute.
    while loaded := {
        op for op in found if is_view(op) and op.args[0] not in found
    }:
        found -= loaded
    return found


def _turn_short_rows(model, fold, lanes, on_unit):
    """Put the batch dims behind the dims of the short rows that reduction
    ``fold`` folds, so that vectors run along the batch.

    The elementwise ops, views and reductions next to ``fold`` turn with it, and
    each reduction then folds vector on vector. Loads and stores do the permutes
    around them.

    Args:
        model: The graph module, rewritten in place.
        fold: The reduction.
        lanes: Lanes the vector unit computes at once.
        on_unit: Whether a unit of the target, not the CPU, computes an op.

    Returns:
        Whether it was done: the batch must hold whole vectors.
    """
    shape = fold.args[0].shape
    ops = None
    # Another reduction next to it may fold a dim further ahead.
    for count in range(_folded_dims(fold)[0], 0, -1):
        batch = shape[:count]
        if math.prod(batch) % lanes == 0:
            ops = _short_row_ops(fold, count, lanes, on_unit)
        if ops is not None:
            break
    if ops is None:
        return False
    ops = [op for op in model.graph.nodes if op in ops]
    size = math.prod(batch)
    reshape = torch.ops.aten.reshape.default
    permute = torch.ops.aten.permute.default

    turned = {}
    for op in ops:
        operands = _operands_along(op, batch)
        # An operand of fewer dims lines up with the last ones of the op.
        rank = len((op if is_elementwise_node(op) else op.args[0]).shape)
        if op.target in _FOLDS:
            op.update_arg(1, [dim - count for dim in _folded_dims(op)])
        elif is_view(op):
            op.target, op.kwargs = reshape, {}
            op.args = (op.args[0], [*op.shape[count:], size])
        for operand in operands:
            if operand in ops:
                continue
            if (operand, rank) not in turned:
                full = _full_shape(operand, rank)
                joined = [math.prod(full[:count]), *full[count:]]
                order = [*range(1, len(joined)), 0]
                with model.graph.inserting_before(op):
                    value = _move(model, reshape, operand, joined)
                    value = _move(model, permute, value, order)
                turned[operand, rank] = value
            op.replace_input_with(operand, turned[operand, rank])

    for op in ops:
        shape = list(op.shape)
        propagate_shape(op)
        others = [user for user in op.users if user not in ops]
        if not others:
            continue
        last = len(op.shape) - 1
        with model.graph.inserting_before(op.next):
            value = _move(model, permute, op, [last, *range(last)])
            value = _move(model, reshape, value, shape)
        for user in others:
            user.replace_input_with(op, value)
    return True


def pad_reduction_rows(model, node, vector_lanes, reducer_lanes, on_unit):
    """Have ``node``, a sum, mean or maximum, fold whole vectors.

    Rows shorter than a vector are laid side by side if they can be
    (``_turn_short_rows``), others are padded. The reducer folds the lanes of a
    vector and the vectors behind it, so what lies behind a row that ends inside
    a vector would be folded too: such a row is padded with what adds nothing, 0
    for a sum or a maximum of elements none of which is negative, else ``-inf``
    for a maximum, and a mean becomes the sum scaled by one over the row's
    length. The accumulator folds vector on vector, so each row a fold over
    outer dims keeps starts a vector: it is padded, and the result cropped back.

    Args:
        model: The graph module, rewritten in place.
        node: The reduction, an ``aten`` ``sum``, ``mean`` or ``amax`` over
            dims.
        vector_lanes: Lanes the vector unit computes at once.
        reducer_lanes: Lanes the reducer folds at once.
        on_unit: Whether a unit of the target, not the CPU, computes an op.
    """
    source = node.args[0]
    shape = tuple(source.shape)
    rank = len(shape)
    reduced = set(_folded_dims(node))
    long = [dim for dim in range(rank) if shape[dim] > 1]
    if not reduced.intersection(long):
        return
    last = long[-1]
    folds_lanes = last in reduced
    alike = itertools.takewhile(
        lambda dim: (dim in reduced) == folds_lanes, reversed(long)
    )
    row = list(alike)
    width = reducer_lanes if folds_lanes else vector_lanes
    # A fetch that walks a kept dim outside the summed ones reads whole rows.
    if folds_lanes and len(row) < len(reduced.intersection(long)):
        row, width = [last], vector_lanes
    lanes = math.prod(shape[dim] for dim in row)
    if lanes % width == 0:
        return
    if lanes < width and _turn_short_rows(model, node, vector_lanes, on_unit):
        return

    dim = last - rank
    pad = -shape[last] % math.lcm(vector_lanes, reducer_lanes)
    lowest = node.target is torch.ops.aten.amax.default and folds_lanes
    fill = 0.0
    if lowest and not _is_non_negative(source):
        fill = float("-inf")
    if len(row) > 1 and folds_lanes:
        if _operand_fills(model, source, dim, pad, fill, on_unit) is None:
            # Of a value that is loaded one row is padded, not each of several.
            _join_folded_dims(model, node, min(row))
            pad_reduction_rows(
                model, node, vector_lanes, reducer_lanes, on_unit
            )
            return
    logger.info(f"Padding the rows of {node} with {pad}")
    length = math.prod(shape[d] for d in reduced)
    padded = _pad_row(model, source, node, dim, pad, fill, on_unit)
    node.replace_input_with(source, padded)
    propagate_shape(node)
    if not folds_lanes:
        keeps = get_arg_value(node, 2, "keepdim", False)
        ahead = 0 if keeps else sum(d < last for d in reduced)
        # Rows of zeros fold to zero.
        slice_output(model, node, (last - ahead, 0, shape[last]), 0)
    elif node.target is torch.ops.aten.mean.dim:
        node.target = torch.ops.aten.sum.dim_IntList
        propagate_shape(node)
        with model.graph.inserting_after(node):
            mean = model.graph.call_function(
                torch.ops.aten.mul.Tensor, (node, 1 / length)
            )
        node.replace_all_uses_with(
            mean, delete_user_cb=lambda user: user is not mean
        )
        propagate_shape(mean)
        mean.meta["dtype"] = node.meta.get("dtype")


def pad_rms_norm_row(model, node, lanes, on_unit):
    """Pad the row RMS norm ``node`` normalizes to whole vectors of ``lanes``.

    Zeros behind a row of ``n`` elements scale its mean square by ``n / N``,
    ``N`` the padded length, so the norm of the padded row under
    ``eps * n / N`` is the row's norm times ``sqrt(N / n)``: the weight takes
    that factor back. ``on_unit`` is that of ``pad_reduction_rows``.
    """
    source, normalized_shape = node.args[:2]
    size = source.shape[-1]
    if math.prod(normalized_shape) % lanes == 0:
        return
    pad = -size % lanes
    share = size / (size + pad)
    weight = get_arg_value(node, 2, "weight")
    eps = get_arg_value(node, 3, "eps")
    if eps is None:
        # ATen's: the epsilon of the type it computes a 16-bit input in.
        eps = torch.finfo(torch.float32).eps
    factor = math.sqrt(share)
    graph, dtype = model.graph, source.value.dtype
    with graph.inserting_before(node):
        if weight is None:
            ones = torch.ones(normalized_shape, dtype=dtype)
            weight = create_getattr_from_value(
                model, graph, f"{node.name}_weight", ones * factor
            )
        elif weight.op == "get_attr" and weight.target not in state_buffers(
            model
        ):
            weight = create_getattr_from_value(
                model,
                graph,
                f"{weight.target}_scaled",
                fetch_attr(model, weight.target) * factor,
                derived_producer(weight, torch.mul, factor),
            )
        else:
            weight = graph.call_function(
                torch.ops.aten.mul.Tensor, (weight, factor)
            )
        propagate_shape(weight, model)
    weight = insert_pad(model, weight, [0, pad], 0)
    padded = _pad_row(model, source, node, -1, pad, 0.0, on_unit)
    shape = [*normalized_shape[:-1], size + pad]
    node.args = (padded, shape, weight, eps * share)
    node.kwargs = {}
    propagate_shape(node)
    slice_output(model, node, (len(source.shape) - 1, 0, size), 0)


def pad_vector_op_dimensions(
    model: GraphModule,
    vector_lanes,
    fold_cache: bool = FOLD_PAD_INTO_CACHE,
) -> GraphModule:
    """Pad vector ops so their last dim fills whole lane groups.

    Each softmax and dynamic quantize pads its last dim to a multiple of
    ``vector_lanes``, each dequantize by blocks takes whole blocks, and each
    pad that undoes a slice above it, filling with the value every element the
    slice dropped holds (``DROPPED_VALUE``), is dropped with the slice.

    Args:
        model: The graph to transform.
        vector_lanes: Lanes the vector unit computes at once.
        fold_cache: Take a pad on a KV-cache write into the buffer.

    Returns:
        ``model``.
    """
    for node in list(model.graph.nodes):
        if node.target == torch.ops.aten.softmax.int:
            pad_softmax_lanes(model, node, vector_lanes)
        elif node.target in (
            torch.ops.quantized_ops.quantize_mx.default,
            torch.ops.quantized_ops.quantize_affine.default,
        ):
            _pad_quantize_mx(model, node, vector_lanes, fold_cache)
        elif node.target is torch.ops.quantized_ops.dequantize.default:
            _pad_dequantize_by_blocks(model, node, fold_cache)
        elif node.target is _PAD:
            pad = get_arg_value(node, 1, "pad")
            pad_value = get_arg_value(node, 2, "value") or 0
            cancel, chain, dims = _find_cancelling_slice(
                node.args[0], pad, pad_value
            )
            if cancel is None:
                continue

            logger.info(
                f"Eliminating slice / pad round-trip: {cancel} and {node}"
            )
            if chain:
                _drop_slice_through_chain(cancel, chain, dims)
                node.replace_all_uses_with(node.args[0])
            else:
                node.replace_all_uses_with(cancel.args[0])

    model.graph.lint()
    model.graph.eliminate_dead_code()
    model.recompile()
    return model
