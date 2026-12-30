"""The attention of a training step as the two ops its kernels compute.

AOTAutograd traces ``scaled_dot_product_attention`` into PyTorch's fused pair:
a forward that also gives each row's log-sum-exp, and a backward that reads
it.  ``keep_attention_backwards`` writes the pair as the attention itself and
``sdpa_backward``, which reads the attention's operands, its result and that
result's gradient.  Through ``transform()`` the forward is thereby the op an
inference graph holds, and every pass treats it so; a pass that grows its
operands grows the backward's alike.  At the end ``keep_attention_statistics``
has each such forward keep what its backward needs of it: of each row the
largest score and the sum of ``exp(score - largest)``, two numbers where the
probabilities are one for each key.
"""

import copy
import itertools
import logging
import math
import operator
from typing import Optional

import torch
from torch.ao.quantization.fx.utils import get_new_attr_name_with_prefix
from torch.fx import GraphModule, Node

from voyager_compiler.export_utils import create_getattr_from_value
from voyager_compiler.quantization.quantize_pt2e import (
    _create_obs_or_fq_from_qspec,
)
from voyager_compiler.quantization.fake_quantize import MXFakeQuantize
from voyager_compiler.quantization.quantizer.quantizer import QuantizationSpec
from voyager_compiler.quantization.training import (
    VIEW_TARGETS,
    apply_fake_quant,
)
from voyager_compiler.shape_prop import get_arg_value, propagate_shape

logger = logging.getLogger(__name__)

_FUSED = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
_FUSED_BACKWARD = (
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward.default
)
_SDPA = torch.ops.aten.scaled_dot_product_attention.default
_SDPA_MX = torch.ops.quantized_ops.sdpa_mx.default
_PERMUTE = torch.ops.aten.permute.default
_TRANSPOSE = torch.ops.aten.transpose.int
_VIEW = torch.ops.aten.view.default
_RESHAPE = torch.ops.aten.reshape.default
SDPA_FORWARD = torch.ops.quantized_ops.sdpa_forward.default
SDPA_BACKWARD = torch.ops.quantized_ops.sdpa_backward.default
# Where ``sdpa_backward`` reads the gradient, the attention's result and the
# statistics of its rows.
GRADIENT, OUTPUT, ROW_MAX, ROW_SUM = 6, 7, 8, 9


def backwards_of(attention: Node) -> list:
    """The ``sdpa_backward`` nodes that read attention ``attention``'s result
    as the result of their forward."""
    return [
        user
        for user in attention.users
        if user.target is SDPA_BACKWARD and user.args[OUTPUT] is attention
    ]


def result_at(node: Node, index: int):
    """The ``getitem`` of ``node`` at ``index``, or None."""
    for user in node.users:
        if user.target is operator.getitem and user.args[1] == index:
            return user
    return None


def keep_attention_backwards(model: GraphModule) -> list:
    """Write each fused attention of ``model`` that a backward reads, and that
    backward, as ``scaled_dot_product_attention`` and ``sdpa_backward``, in
    place.  A fused attention without a backward, or with a dropout, stays,
    and is lowered like any op outside the op set.

    Args:
        model: The graph of a training step, its values propagated.

    Returns:
        Each attention that it wrote, with what the fused one's ``meta`` held.
    """
    graph = model.graph
    written = []
    for fused in graph.find_nodes(op="call_function", target=_FUSED):
        output, statistic = result_at(fused, 0), result_at(fused, 1)
        readers = list(statistic.users) if statistic is not None else []
        dropout = get_arg_value(fused, 3, "dropout_p", 0.0)
        if (
            output is None
            or dropout
            or not readers
            or any(reader.target is not _FUSED_BACKWARD for reader in readers)
        ):
            continue
        is_causal = get_arg_value(fused, 4, "is_causal", False)
        mask = fused.kwargs.get("attn_mask")
        named = {"scale": fused.kwargs.get("scale")}
        operands = (*fused.args[:3], mask, 0.0, is_causal)
        with graph.inserting_before(fused):
            attention = graph.call_function(_SDPA, operands, named)
        attention.meta = dict(output.meta)
        propagate_shape(attention, model)
        output.replace_all_uses_with(attention)
        # The fused op lays its result out by tokens, then heads, so the model's
        # view behind the permute to that order is one; of another op's result,
        # which may lie by heads, it is a reshape.
        for moved in attention.users:
            if moved.target not in (_PERMUTE, _TRANSPOSE):
                continue
            for view in moved.users:
                if view.target is _VIEW:
                    view.target = _RESHAPE
        for reader in readers:
            gradient = reader.args[0]
            with graph.inserting_before(reader):
                backward = graph.call_function(
                    SDPA_BACKWARD, (*operands, gradient, attention), named
                )
            propagate_shape(backward, model)
            reader.replace_all_uses_with(backward)
            graph.erase_node(reader)
        written.append((attention, fused.meta))
        for node in (output, statistic, fused):
            graph.erase_node(node)
    graph.lint()
    model.recompile()
    return written


def _insert(model: GraphModule, before: Node, target, *args) -> Node:
    """A node of ``target`` on ``args`` ahead of ``before``, its value known."""
    with model.graph.inserting_before(before):
        made = model.graph.call_function(target, args)
    propagate_shape(made, model)
    return made


def _write_as_gemms(model: GraphModule, forward: Node) -> None:
    """Write ``forward``, an ``sdpa_forward``, and its backwards as GEMMs and a
    softmax, in place: the form of a backend without a kernel for the backward.
    The heads of a group of queries are more rows of the head of the key that
    they share.  The backwards read the probabilities, an element for each
    query and key."""
    aten = torch.ops.aten
    query, key, value = forward.args[:3]
    mask = get_arg_value(forward, 3, "attn_mask", None)
    *batch, heads, keys, size = key.shape
    rows = math.prod(query.shape[-3:-1]) // heads
    by_rows = [*batch, heads, rows, -1]
    tokens, group = query.shape[-2], query.shape[-3] // heads

    def swapped(node, before):
        order = list(range(len(node.shape)))
        order[-2:] = order[:-3:-1]
        return _insert(model, before, aten.permute.default, node, order)

    def insert(target, *args):
        return _insert(model, forward, target, *args)

    scores = insert(
        aten.matmul.default,
        insert(aten.reshape.default, query, by_rows),
        swapped(key, forward),
    )
    scale = forward.kwargs.get("scale") or size**-0.5
    scores = insert(aten.mul.Scalar, scores, scale)
    if get_arg_value(forward, 5, "is_causal", False):
        lowest = torch.finfo(forward.value[0].dtype).min
        hidden = torch.full((tokens, keys), lowest).triu(1).repeat(group, 1)
        with model.graph.inserting_before(forward):
            mask = create_getattr_from_value(
                model,
                model.graph,
                "attention_causal_mask",
                hidden.to(forward.value[0].dtype),
            )
        propagate_shape(mask, model)
    elif mask is not None:
        whole = [*query.shape[:-1], keys]
        mask = insert(aten.expand.default, mask, whole)
        mask = insert(
            aten.reshape.default, mask, [*whole[:-3], heads, rows, keys]
        )
    if mask is not None:
        scores = insert(aten.add.Tensor, scores, mask)
    shares = insert(aten.softmax.int, scores, -1)
    output = insert(aten.matmul.default, shares, value)
    output = insert(aten.reshape.default, output, list(forward.value[0].shape))
    result = result_at(forward, 0)
    for backward in backwards_of(result):

        def after(target, *args):
            return _insert(model, backward, target, *args)

        gradient = after(aten.reshape.default, backward.args[GRADIENT], by_rows)
        by_score = after(
            aten.matmul.default, gradient, swapped(value, backward)
        )
        by_row = after(aten.mul.Tensor, shares, by_score)
        by_row = after(aten.sum.dim_IntList, by_row, [-1], True)
        by_product = after(aten.sub.Tensor, by_score, by_row)
        by_product = after(aten.mul.Tensor, shares, by_product)
        by_product = after(aten.mul.Scalar, by_product, scale)
        to_keys = swapped(by_product, backward)
        gradients = (
            after(aten.matmul.default, by_product, key),
            after(
                aten.matmul.default,
                to_keys,
                after(aten.reshape.default, query, by_rows),
            ),
            after(aten.matmul.default, swapped(shares, backward), gradient),
        )
        for index, made in enumerate(gradients):
            read = result_at(backward, index)
            if read is not None:
                shape = list(backward.value[index].shape)
                made = after(aten.reshape.default, made, shape)
                read.replace_all_uses_with(made)
                model.graph.erase_node(read)
        model.graph.erase_node(backward)
    result.replace_all_uses_with(output)
    for index in range(3):
        model.graph.erase_node(result_at(forward, index))
    model.graph.erase_node(forward)


def write_out_unplanned_attentions(model: GraphModule, has_plan) -> bool:
    """Write each attention of a training step for which the backend's planner
    has no kernel, or none for a backward of it, as GEMMs and a softmax, with a
    warning that names it.

    Args:
        model: The graph, its attentions padded and with their statistics
            (``keep_attention_statistics``); rewritten in place.
        has_plan: Whether an op has a plan as a kernel of its own.

    Returns:
        Whether it wrote one out.
    """
    graph = model.graph
    written = False
    for forward in graph.find_nodes(op="call_function", target=SDPA_FORWARD):
        pair = [forward, *backwards_of(result_at(forward, 0))]
        unplanned = [node for node in pair if not has_plan(node)]
        if unplanned and forward.kwargs.get("query_scale") is not None:
            # No GEMMs are written for codes: the planner's own warning names
            # what the CPU then runs.
            continue
        if unplanned:
            logger.warning(
                "%s: the planner has no kernel for it, so the attention %s "
                "and its backward are GEMMs and a softmax, which hold a "
                "probability for each query and key",
                unplanned[0],
                forward,
            )
            _write_as_gemms(model, forward)
            written = True
    graph.lint()
    model.recompile()
    return written


def _fake_quant_of(program: GraphModule, value: Node):
    """The fake-quant that ``value`` comes from through views alone, and
    ``value`` as it is ahead of it; None and ``value`` if there is none."""
    chain = [value]
    while chain[-1].target in VIEW_TARGETS:
        chain.append(chain[-1].args[0])
    if chain[-1].target is not apply_fake_quant:
        return None, value
    module, source = chain.pop().args
    graph = program.graph
    with graph.inserting_before(value.next):
        for view in reversed(chain):
            source = graph.node_copy(view, {view.args[0]: source}.get)
            source.meta = dict(view.meta)
    return program.get_submodule(module.target), source


def _repeated_heads(node: Node):
    """``(x, group)`` if ``node`` gives each head of ``x`` to a group of query
    heads, as a model with fewer heads of key and value does: an ``unsqueeze``
    behind the heads, an ``expand`` of the new dim and a view that joins the
    two, with or without a ``clone`` between them.  Else None."""
    if node.target not in (_VIEW, _RESHAPE):
        return None
    expand = node.args[0]
    if expand.target is torch.ops.aten.clone.default:
        expand = expand.args[0]
    if expand.target is not torch.ops.aten.expand.default:
        return None
    unsqueeze = expand.args[0]
    if (
        unsqueeze.target is not torch.ops.aten.unsqueeze.default
        or unsqueeze.args[1] != 2
    ):
        return None
    x = unsqueeze.args[0]
    shape = tuple(x.meta["val"].shape)
    if len(shape) != 4:
        return None
    batch, heads, rows, size = shape
    expanded = tuple(expand.meta["val"].shape)
    group = expanded[2]
    joined = tuple(node.meta["val"].shape)
    if expanded != (batch, heads, group, rows, size) or joined != (
        batch,
        heads * group,
        rows,
        size,
    ):
        return None
    return x, group


def _sums_over_groups(backward: Node, group: int):
    """Of the gradients that ``backward`` gives for a repeated key and value:
    each with the sum over the groups of ``group`` heads that follows it, as
    the backward of ``_repeated_heads`` is traced, a view that splits the
    heads and a ``sum`` over the groups.  None if a gradient is read
    otherwise."""
    found = []
    for index in (1, 2):
        gradient = result_at(backward, index)
        if gradient is None or not gradient.users:
            continue
        split = next(iter(gradient.users))
        total = next(iter(split.users), None)
        if (
            len(gradient.users) != 1
            or split.target not in (_VIEW, _RESHAPE)
            or len(split.users) != 1
            or total.target is not torch.ops.aten.sum.dim_IntList
            or list(total.args[1]) != [2]
            or total.meta["val"].numel() * group != gradient.meta["val"].numel()
        ):
            return None
        found.append((gradient, total))
    return found


def quantize_attention_backwards(
    program: GraphModule, error_spec: Optional[QuantizationSpec]
) -> None:
    """Have each attention of a quantized training step, and its backward,
    multiply codes in every GEMM, as the GEMMs of a step with eager attention
    do: in place, ahead of the lowering of the fake-quants.

    The fused pair becomes ``scaled_dot_product_attention`` and
    ``sdpa_backward`` (``keep_attention_backwards``).  Query, key and value are
    quantized where both ops read them, as their fake-quants do.  The backward
    also reads the query along its rows, the key along the keys, the value
    along its features, and the gradient, by ``error_spec``, along its features
    and along its rows: each along what its GEMM sums over.  An attention
    whose operands have no fake-quant stays unquantized.  A key and a value
    whose heads are repeated for groups of query heads are quantized ahead of
    the repeat, and both ops read them with their own heads (``enable_gqa``):
    the blocks of a scale lie in a head.  Without an
    ``error_spec`` the backward reads the operands dequantized and multiplies
    no codes, as the backward GEMMs of such a step do.

    Args:
        program: A gradient program with its fake-quants.
        error_spec: The spec of a gradient that a GEMM reads, or None.

    Raises:
        NotImplementedError: A fake-quant, or ``error_spec``, is not one of
            block scales, which the attention kernels have no form for.
    """
    graph = program.graph

    def quantized(value: Node, fake_quant, axis, before: Node) -> Node:
        fake_quant = copy.deepcopy(fake_quant)
        if axis is not None:
            fake_quant.ch_axis = axis
        name = get_new_attr_name_with_prefix("attention_fake_quant_")(program)
        program.add_module(name, fake_quant)
        with graph.inserting_before(before):
            module = graph.get_attr(name)
            made = graph.call_function(apply_fake_quant, (module, value))
        made.meta["val"] = value.meta["val"]
        return made

    for attention, _ in keep_attention_backwards(program):
        operands = attention.args[:3]
        found = [_fake_quant_of(program, operand) for operand in operands]
        own = [fake_quant for fake_quant, _ in found]
        plain = [value for _, value in found]
        if None in own or error_spec is None:
            continue
        of_error = _create_obs_or_fq_from_qspec(error_spec, {}, True)
        for fake_quant in (*own, of_error):
            if not isinstance(fake_quant, MXFakeQuantize):
                raise NotImplementedError(
                    f"{attention.name}: a fused attention and its backward "
                    "take block scales (microscaling), not "
                    f"{type(fake_quant).__name__}"
                )
        repeats = [_repeated_heads(value) for value in plain[1:]]
        sums = []
        if None not in repeats and repeats[0][1] == repeats[1][1]:
            group = repeats[0][1]
            sums = [
                _sums_over_groups(b, group) for b in backwards_of(attention)
            ]
        if sums and None not in sums:
            plain[1:] = [x for x, _ in repeats]
            for reader in (attention, *backwards_of(attention)):
                reader.update_kwarg("enable_gqa", True)
            # The backward gives the gradients of the heads themselves, which
            # the sum may have with the dim of the group kept.
            for gradient, total in itertools.chain(*sums):
                summed = total.meta["val"]
                with graph.inserting_after(total):
                    reshaped = graph.call_function(
                        _RESHAPE, (gradient, list(summed.shape))
                    )
                reshaped.meta["val"] = summed
                total.replace_all_uses_with(reshaped)
        read = [
            quantized(value, fake_quant, None, attention)
            for value, fake_quant in zip(plain, own)
        ]
        for position, operand in enumerate(read):
            attention.update_arg(position, operand)
        for backward in backwards_of(attention):
            gradient = backward.args[GRADIENT]
            twins = [
                (plain[0], own[0], -2),
                (plain[1], own[1], -2),
                (plain[2], own[2], -1),
                (gradient, of_error, -1),
                (gradient, of_error, -2),
            ]
            along = [quantized(*twin, backward) for twin in twins]
            kept = backward.args[3 : OUTPUT + 1]
            backward.args = (*read, *kept, None, None, *along)
    # The fake-quants that only the fused attention read, and the repeats.
    graph.eliminate_dead_code()
    graph.lint()
    program.recompile()


def _with_statistics(model: GraphModule, attention: Node) -> Node:
    """``attention`` as an ``sdpa_forward``, which gives the statistics of its
    rows too, read by its backwards; in place."""
    graph = model.graph
    with graph.inserting_before(attention):
        forward = graph.call_function(
            SDPA_FORWARD, attention.args[:6], attention.kwargs
        )
    forward.meta = {
        key: value for key, value in attention.meta.items() if key != "val"
    }
    propagate_shape(forward, model)
    results = []
    with graph.inserting_after(forward):
        for index in reversed(range(3)):
            results.insert(
                0, graph.call_function(operator.getitem, (forward, index))
            )
    for result in results:
        propagate_shape(result, model)
        result.meta["dtype"] = attention.meta.get("dtype")
    attention.replace_all_uses_with(results[0])
    for reader in backwards_of(results[0]):
        ahead, behind = (
            reader.args[: OUTPUT + 1],
            reader.args[ROW_SUM + 1 :],
        )
        reader.args = (*ahead, *results[1:], *behind)
    graph.erase_node(attention)
    return forward


def keep_attention_statistics(model: GraphModule) -> None:
    """Have each attention of ``model`` that an ``sdpa_backward`` reads give
    the statistics of its rows too (``sdpa_forward``), and that backward read
    them, in place.  A backward whose forward is no such attention any more
    computes them itself.

    Args:
        model: A transformed graph.
    """
    graph = model.graph
    for backward in graph.find_nodes(op="call_function", target=SDPA_BACKWARD):
        attention = backward.args[OUTPUT]
        has_them = backward.args[ROW_MAX : ROW_SUM + 1] not in (
            (),
            (None, None),
        )
        # A split cache has operands of which ``sdpa_forward`` has no form.
        is_split = any(a is not None for a in attention.args[6:])
        if attention.target not in (_SDPA, _SDPA_MX) or has_them or is_split:
            continue
        _with_statistics(model, attention)
    graph.lint()
    model.recompile()


def write_out_attention_pair(model: GraphModule, attention: Node) -> None:
    """Write ``attention``, a ``scaled_dot_product_attention`` of a training
    step, and the backwards that read it as GEMMs and a softmax, in place: for
    a backend that asks ahead of its own layouts whether it has kernels for
    the pair.

    Args:
        model: The graph.
        attention: The attention, without a split cache.
    """
    _write_as_gemms(model, _with_statistics(model, attention))
    model.graph.lint()
    model.recompile()
