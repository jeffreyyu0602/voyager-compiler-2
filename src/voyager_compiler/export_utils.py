"""Capture an FX graph, add to one, and read what capture recorded.

``export_model`` / ``get_aten_graph_module`` turn eager code into a
``GraphModule``; ``rewrite_gemms`` writes its GEMMs as the compiler's own
ops, and ``decompose_node`` replaces one op by its decomposition;
``create_getattr_from_value`` materialises a tensor into an existing graph
as a buffer, and ``convert_scalar_args_to_attrs`` turns the scalar
operands of arithmetic into buffers; ``get_module_stack``,
``get_node_name_to_scope`` and ``print_node_scope_tabular`` read the module
provenance capture stamps on every node.  ``WHOLE_CACHE_OP`` is the
``node.meta`` key naming the op a node of a split KV cache stands for.
"""

import functools
import logging
import math
import operator
from collections import defaultdict
from contextlib import contextmanager
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._export.utils import (
    _disable_aten_to_metadata_assertions,
    _is_preservable_cia_op,
    _special_op_to_preserve_cia,
)
from torch._ops import OpOverload
from torch.ao.quantization.fx.utils import (
    assert_and_get_unique_device,
    get_new_attr_name_with_prefix,
)
from torch.export.exported_program import _override_composite_implicit_decomp
from torch.func import functionalize
from torch.fx import Graph, GraphModule, Interpreter, Node, map_arg
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.traceback import preserve_node_meta
from torch.utils._pytree import tree_flatten, tree_unflatten

from voyager_compiler.conv_gradients import (
    col2im,
    convolution_backward,
    max_pool2d_with_indices_backward,
    transposed_convolution,
)
from voyager_compiler.shape_prop import (
    OWNER,
    fake_like,
    get_arg_value,
    propagate_shape,
)

logger = logging.getLogger(__name__)

# ``node.meta`` key ``split_kv_cache`` sets on each node it adds to a decode
# graph or retargets: the op the node stands for in the decode graph of whole
# caches, or None for a node that graph lacks.  ``share_fake_quants`` names
# operands by it, so a split decode's attention operands are named as in a
# prefill.
WHOLE_CACHE_OP = "whole_cache_op"

# The ops outside core ATen that lowering keeps whole, each because its
# core form would lose a mapping or add complexity; every other op outside
# core ATen decomposes into core ATen.
KEPT_OPS = frozenset(
    {
        # No core decomposition; each backend cuts it into blocks of rows.
        torch.ops.aten._grouped_mm.default,
        # Its 1x1 form lowers to a mean, losing the pool mapping.
        torch.ops.aten.adaptive_avg_pool2d.default,
        # Lowers to native_batch_norm, which is not core.
        torch.ops.aten.batch_norm.default,
        # Depthwise-conv1d planning keys on it.
        torch.ops.aten.conv1d.default,
        # The quantizer and the matrix planners map it.
        torch.ops.aten.conv2d.default,
        # Lowers to empty_permuted, which is not core.
        torch.ops.aten.empty_like.default,
        # Trainium writes it as a memset.
        torch.ops.aten.eye.default,
        # A norm the vector unit maps (until a native group norm exists).
        torch.ops.aten.group_norm.default,
        # No core decomposition; the control CPU runs it.
        torch.ops.aten.histc.default,
        # Its core form is a gather; one of patches becomes a view.
        torch.ops.aten.im2col.default,
        # The norm mapping.
        torch.ops.aten.layer_norm.default,
        # No core decomposition.
        torch.ops.aten.lift_fresh_copy.default,
        # The quantizer and the matrix planners map them.
        torch.ops.aten.linear.default,
        torch.ops.aten.matmul.default,
        # Lowers to max_pool2d_with_indices, losing the pool mapping.
        torch.ops.aten.max_pool2d.default,
        # No core decomposition; the control CPU runs it.
        torch.ops.aten.min.default,
        # Its core form inserts a real clone the passes would have to undo.
        torch.ops.aten.reshape.default,
        # The norm mapping.
        torch.ops.aten.rms_norm.default,
        # Torch's sub(other, x, alpha) is not Voyager's chain.
        torch.ops.aten.rsub.Scalar,
        # Flash attention.
        torch.ops.aten.scaled_dot_product_attention.default,
        # Polynomial activations on the vector unit.
        torch.ops.aten.silu.default,
        torch.ops.aten.softplus.default,
        # The softmax mapping.
        torch.ops.aten.softmax.int,
    }
)

# Further ones that a backend may want whole (``Backend.whole_ops``).  What
# lowers a graph before its backend is known, such as the capture of a training
# step, keeps them all, and ``transform()`` splits those the backend does not
# name.
OPTIONAL_OPS = frozenset(
    {
        torch.ops.aten.addcdiv.default,
        torch.ops.aten.addcmul.default,
        torch.ops.aten.hardsigmoid.default,
        torch.ops.aten.hardswish.default,
        torch.ops.aten.lerp.Scalar,
        torch.ops.aten.mish.default,
        torch.ops.aten.rsub.Tensor,
    }
)


def _cumprod(x, dim, *, dtype=None):
    """``cumprod`` in core ATen, by doubling: once each element is the product
    of the ``reach`` elements up to it, times the one ``reach`` places ahead it
    is that of twice as many.  Torch's own decompositions end in a prim."""
    if dtype is not None:
        x = x.to(dtype)
    length, reach = x.shape[dim], 1
    while reach < length:
        ahead = x.narrow(dim, 0, reach)
        products = x.narrow(dim, reach, length - reach) * x.narrow(
            dim, 0, length - reach
        )
        x = torch.cat([ahead, products], dim)
        reach *= 2
    return x


def _select_scatter(x, src, dim, index):
    """``select_scatter`` in core ATen: a ``slice_scatter`` of one place.
    Torch's own reads all of ``x`` through a mask."""
    index %= x.shape[dim]
    return torch.slice_scatter(x, src.unsqueeze(dim), dim, index, index + 1)


def _unfold(x, dim, size, step):
    """``unfold`` in core ATen: windows that follow each other are a view, any
    others picked elements.  Torch's own is an ``as_strided``, which tells how
    the elements lie in the model's memory."""
    dim %= x.ndim
    count = (x.shape[dim] - size) // step + 1
    if step == size:
        elements = x.narrow(dim, 0, count * size)
    else:
        starts = torch.arange(count, device=x.device) * step
        places = starts[:, None] + torch.arange(size, device=x.device)
        elements = x.index_select(dim, places.flatten())
    return elements.unflatten(dim, (count, size)).movedim(dim + 1, -1)


def whole_factors(shape, output_size=None, scale_factors=None):
    """How often ``upsample_nearest2d.vec`` repeats each row and column of an
    image ``[batch, channels, rows, columns]``; None if by no whole number."""
    if scale_factors is None:
        sizes = zip(output_size, shape[2:])
        scale_factors = [out / size for out, size in sizes]
    is_whole = all(float(factor).is_integer() for factor in scale_factors)
    return [int(factor) for factor in scale_factors] if is_whole else None


def _upsample_nearest(x, output_size=None, scale_factors=None):
    """One by whole factors repeats rows and columns, which moves elements and
    computes none; any other stays whole."""
    factors = whole_factors(x.shape, output_size, scale_factors)
    if factors is None:
        return NotImplemented
    batch, channels, rows, columns = x.shape
    down, along = factors
    pixels = x.reshape(batch, channels, rows, 1, columns, 1)
    pixels = pixels.expand(batch, channels, rows, down, columns, along)
    return pixels.reshape(batch, channels, rows * down, columns * along)


def are_patches(kernel_size, dilation, padding, stride) -> bool:
    """Whether the windows of an ``im2col`` lie side by side, so that no
    element is in two of them."""
    is_dense = all(step == 1 for step in dilation)
    is_side_by_side = list(kernel_size) == list(stride)
    return is_side_by_side and is_dense and not any(padding)


def _im2col(x, kernel_size, dilation, padding, stride):
    """One of patches moves each element once, which a view does; any other
    stays whole."""
    if not are_patches(kernel_size, dilation, padding, stride):
        return NotImplemented
    down, along = kernel_size
    batch, channels, rows, columns = x.shape
    rows, columns = rows // down, columns // along
    pixels = x[:, :, : rows * down, : columns * along]
    pixels = pixels.reshape(batch, channels, rows, down, columns, along)
    patches = pixels.permute(0, 1, 3, 5, 2, 4)
    return patches.reshape(batch, channels * down * along, rows * columns)


def _solve_triangular(a, b, *, upper, left=True, unitriangular=False):
    """``linalg_solve_triangular`` in core ATen: the inverse of ``a`` times
    ``b``."""
    if not left:
        solved = _solve_triangular(
            a.mT, b.mT, upper=not upper, unitriangular=unitriangular
        )
        return solved.mT
    if a.shape[-1] == 1:
        return b if unitriangular else b / a
    return inverse_of_triangle(a, upper, unitriangular) @ b


def inverse_of_triangle(a, upper, unitriangular):
    """The inverse of a triangular ``a``.

    The inverses of the diagonal blocks of ``size`` rows give those of twice the
    size, ``inverse - inverse @ beside @ inverse``, where ``beside`` is what
    ``a`` has beside each second block.  It takes no power of ``a``: those of a
    well-conditioned matrix can be too large to cancel."""
    rows = torch.arange(a.shape[-1], device=a.device)
    ones = (rows[:, None] == rows).to(a.dtype)
    inverse, size = ones, 1
    if not unitriangular:
        inverse = ones / (a * ones + (1 - ones))
    while size < len(rows):
        block = rows // size
        is_beside = (block[:, None] % 2 == 1) & (block == block[:, None] - 1)
        is_beside = is_beside.mT if upper else is_beside
        beside = a * is_beside.to(a.dtype)
        if size > 1 or not unitriangular:
            beside = inverse @ (beside @ inverse)
        inverse = inverse - beside
        size *= 2
    return inverse


def _dropout(input, p, train):
    """``dropout``: the input itself at inference, which torch's reference
    decomposition copies, and ``native_dropout``'s result in training."""
    if train and p != 0:
        return torch.ops.aten.native_dropout.default(input, p, train)[0]
    return input


def _fma(a, b, c):
    """``prims.fma`` in core ATen: ``a * b + c``, rounded after each op."""
    return torch.ops.aten.add.Tensor(torch.ops.aten.mul.Tensor(a, b), c)


def _convert_element_type(a, dtype):
    """``prims.convert_element_type`` in core ATen: ``_to_copy`` to
    ``dtype``."""
    return torch.ops.aten._to_copy.default(a, dtype=dtype)


_ATTENTION = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
_ATTENTION_BACKWARD = (
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward.default
)
# The two ops of an attention in a training step.  The second result of the
# first goes to the second alone, and means what both agree on: split, the
# scores.
FUSED_ATTENTION = (_ATTENTION, _ATTENTION_BACKWARD)


def _attention(
    query,
    key,
    value,
    dropout_p=0.0,
    is_causal=False,
    *,
    attn_mask=None,
    scale=None,
):
    """An attention's result and, for its backward, its scores.

    A hidden key has the lowest finite number added, which gives a score of 0.
    So no score is NaN, as those of a row are that a mask of infinities hides
    whole.  Such a row is 0, by a factor for each row.  ``dropout_p`` is
    always 0 here.
    """
    if scale is None:
        scale = query.shape[-1] ** -0.5
    products = query @ key.transpose(-1, -2) * scale
    dtype = products.dtype
    lowest = torch.finfo(dtype).min
    is_seen = None
    if is_causal:
        # Each row sees a key.
        products = products + torch.full(
            products.shape[-2:], lowest, dtype=dtype, device=products.device
        ).triu(1)
    elif attn_mask is not None and attn_mask.dtype == torch.bool:
        products = products + torch.where(attn_mask, 0.0, lowest).to(dtype)
        is_seen = attn_mask.to(dtype).amax(-1, keepdim=True)
    elif attn_mask is not None:
        products = products + attn_mask.clamp(min=lowest).to(dtype)
        is_seen = attn_mask.amax(-1, keepdim=True) > float("-inf")
    scores = products.softmax(-1)
    if is_seen is not None:
        scores = scores * is_seen.to(dtype)
    return scores @ value, scores


def _attention_backward(
    grad,
    query,
    key,
    value,
    out,
    scores,
    dropout_p,
    is_causal,
    *,
    attn_mask=None,
    scale=None,
):
    """The gradients of an attention's query, key and value, from ``grad``,
    that of its result, and the ``scores`` that ``_attention`` gives.  They hold
    all that ``is_causal`` and ``attn_mask`` say; ``out`` and ``dropout_p``,
    always 0 here, are not needed."""
    if scale is None:
        scale = query.shape[-1] ** -0.5
    by_score = grad @ value.transpose(-1, -2)
    mean = (scores * by_score).sum(-1, keepdim=True)
    by_product = scores * (by_score - mean) * scale
    return (
        by_product @ key,
        by_product.transpose(-1, -2) @ query,
        scores.transpose(-1, -2) @ grad,
    )


def _pad(x, pad, value=0.0):
    """A pad that crops a side, as slices and a pad with what it adds; any
    other stays whole."""
    if min(pad) >= 0:
        return NotImplemented
    for place, sides in enumerate(zip(pad[::2], pad[1::2])):
        ahead, behind = (max(-amount, 0) for amount in sides)
        if ahead or behind:
            dim = x.ndim - 1 - place
            x = x.narrow(dim, ahead, x.shape[dim] - ahead - behind)
    added = [max(amount, 0) for amount in pad]
    return torch.nn.functional.pad(x, added, value=value) if any(added) else x


# An op of a number and a tensor, as one of the tensor and the number: the ops
# of the units take a number in the second place alone.
_OF_A_NUMBER_AND_A_TENSOR = {
    torch.ops.aten.add.Tensor: lambda a, b, alpha=1: (
        b + a if alpha == 1 else b * alpha + a
    ),
    torch.ops.aten.sub.Tensor: lambda a, b, alpha=1: (
        torch.rsub(b, a, alpha=alpha)
    ),
    torch.ops.aten.mul.Tensor: lambda a, b: b * a,
    torch.ops.aten.div.Tensor: lambda a, b: a / b,
}


def starts_with_a_number(op, args) -> bool:
    """Whether ``op``, with ``args``, is an arithmetic op of a number and a
    tensor, as ``torch.sub(1, x)``."""
    return op in _OF_A_NUMBER_AND_A_TENSOR and isinstance(args[0], (int, float))


def _tensor_first(op, *args, **kwargs):
    """``_OF_A_NUMBER_AND_A_TENSOR`` where a number comes first; any other op
    stays whole."""
    if not starts_with_a_number(op, args):
        return NotImplemented
    return _OF_A_NUMBER_AND_A_TENSOR[op](*args, **kwargs)


@functools.cache
def lowering_decompositions(split=frozenset()) -> Mapping:
    """The decomposition table that lowers a graph to core ATen, ``KEPT_OPS``
    and the ``OPTIONAL_OPS`` not in ``split``: torch's default table without
    the kept ops, and with our own of ``cumprod``, which torch only lowers into
    a prim, ``dropout``, an attention's backward and the attention whose scores
    it reads, a conv's and a max pool's backward, a transposed conv and a sum of
    patches (``conv_gradients.py``), and the two torch prims a graph meets
    (``fma``, which a reference decomposition writes, and
    ``convert_element_type``, a training graph's cast), which no op set holds.

    Torch takes long to list its table, so it is made once for each ``split``
    and shared: a caller that adds to it or drops an op takes a copy."""
    table = torch.export.default_decompositions()
    for op in (KEPT_OPS | OPTIONAL_OPS) - split:
        table.pop(op, None)
    table = dict(table.items())
    table[torch.ops.aten.constant_pad_nd.default] = _pad
    for op in _OF_A_NUMBER_AND_A_TENSOR:
        table[op] = functools.partial(_tensor_first, op)
    table[torch.ops.aten.cumprod.default] = _cumprod
    table[torch.ops.aten.dropout.default] = _dropout
    table[torch.ops.aten.linalg_solve_triangular.default] = _solve_triangular
    table[torch.ops.aten.select_scatter.default] = _select_scatter
    table[torch.ops.aten.unfold.default] = _unfold
    table[torch.ops.aten.upsample_nearest2d.vec] = _upsample_nearest
    table[torch.ops.aten.im2col.default] = _im2col
    table[_ATTENTION] = _attention
    table[_ATTENTION_BACKWARD] = _attention_backward
    table[torch.ops.aten.col2im.default] = col2im
    table[torch.ops.aten.convolution.default] = transposed_convolution
    table[torch.ops.aten.convolution_backward.default] = convolution_backward
    table[torch.ops.aten.max_pool2d_with_indices_backward.default] = (
        max_pool2d_with_indices_backward
    )
    table[torch.ops.prims.fma.default] = _fma
    table[torch.ops.prims.convert_element_type.default] = _convert_element_type
    return MappingProxyType(table)


# Meta a decomposition's ops do not inherit from the op they replace: the
# value is their own, and the stored dtype is the result's only.
_OWN_META = ("val", "dtype")
# On an op a decomposition made: ``(target, name)`` of the model's op it
# came from, kept through later rounds' decompositions.
DECOMPOSED_FROM_META = "decomposed_from"


def _value(node: Node):
    """The value shape propagation or capture recorded on ``node``."""
    return getattr(node, "value", node.meta.get("val"))


def _stamp(made: Node, replaced: Node, model: GraphModule) -> None:
    """Give ``made``, an op standing in for ``replaced``, its metadata, the
    model op it came from (``DECOMPOSED_FROM_META``) and its own value, as
    ``.value`` and ``meta["val"]``."""
    made.meta = {k: v for k, v in replaced.meta.items() if k not in _OWN_META}
    made.meta.setdefault(DECOMPOSED_FROM_META, (replaced.target, replaced.name))
    propagate_shape(made, model)
    made.meta["val"] = made.value


def _views_as_reshapes(traced: Graph) -> None:
    """Make each ``view`` of ``traced`` a ``reshape``: a ``view`` is legal only
    for the layout that its operand had in the trace, a ``reshape`` gives the
    same values on any."""
    for made in traced.find_nodes(
        op="call_function", target=torch.ops.aten.view.default
    ):
        made.target = torch.ops.aten.reshape.default


class _StaysWhole(Exception):
    """A decomposition does not take the op with these arguments."""


def decompose_node(
    model: GraphModule,
    node: Node,
    table: Mapping,
    is_known: Optional[Callable[[Any], bool]] = None,
) -> None:
    """Replace ``node`` by the ops its decomposition traces into.

    The op is traced alone, through its decomposition in ``table``, with
    ``make_fx`` and ``table`` and without the host's oneDNN kernels, on
    operands of the recorded shapes and dtypes.  A ``view`` it traces into
    becomes a ``reshape``, which no memory layout makes illegal, and a
    check of the operands' values (``_assert_async``) is dropped.  A
    decomposition ending in one op leaves that op in ``node`` itself,
    keeping its name, unless another op of the decomposition reads it; the
    other ops are inserted ahead of it with ``node``'s metadata.

    Args:
        model: The graph module holding ``node``, its values recorded
            (``ShapeProp`` or capture); rewritten in place.
        node: The ``call_function`` node to decompose.
        table: The decomposition table to trace with.
        is_known: Whether an op may stand in ``model``; ``node`` stays whole
            if its decomposition holds another, or gives ``NotImplemented``.
            None takes any.

    Raises:
        NotImplementedError: An operand is not a tensor, the decomposition
            makes a constant, or a user reads a tuple result other than
            through ``getitem``.
    """
    leaves, spec = tree_flatten((node.args, node.kwargs))
    operands = [leaf for leaf in leaves if isinstance(leaf, Node)]
    for operand in operands:
        if not isinstance(_value(operand), torch.Tensor):
            raise NotImplementedError(
                f"{node.name}: decomposing {node.target} with the non-tensor "
                f"operand {operand.name}"
            )

    # The table's decomposition of the op itself: make_fx applies the table
    # to the ops it dispatches, which a composite op (an LSTM) never is --
    # its C++ kernel expands it first, into ops that write in place.
    decomposition = table.get(node.target, node.target)

    def call(*tensors):
        values = iter(tensors)
        filled = [next(values) if isinstance(x, Node) else x for x in leaves]
        args, kwargs = tree_unflatten(filled, spec)
        result = decomposition(*args, **kwargs)
        if result is NotImplemented:
            raise _StaysWhole
        return result

    # Traced on stand-ins of the operands' shapes and dtypes alone: the
    # ops a decomposition holds must not depend on how an operand happens
    # to be laid out in memory, which a stand-in's strides do not tell.
    fakes = []
    for operand in operands:
        fake = fake_like(_value(operand))
        fakes.append(fake.new_empty(fake.shape))
    # oneDNN's kernels are the host CPU's, and the graph is lowered for the
    # accelerator: while it is on, an LSTM's decomposition takes
    # ``mkldnn_rnn_layer``.
    with torch.backends.mkldnn.flags(enabled=False):
        trace = functools.partial(
            make_fx, decomposition_table=table, tracing_mode="fake"
        )
        try:
            traced = trace(call)(*fakes)
        except _StaysWhole:
            return
    # The op set raises nothing: a decomposition's check of its operands'
    # values (``one_hot``'s classes in range) goes, with what computes it.
    for check in traced.graph.find_nodes(
        op="call_function", target=torch.ops.aten._assert_async.msg
    ):
        traced.graph.erase_node(check)
    traced.graph.eliminate_dead_code()
    made = [op.target for op in traced.graph.nodes if op.op == "call_function"]
    if is_known is not None and not all(map(is_known, made)):
        return
    # A composite op's C++ may write into a tensor that it made: only its
    # trace, not the op itself, can be functionalized.
    if any(
        isinstance(target, OpOverload) and target._schema.is_mutable
        for target in made
    ):
        traced = trace(functionalize(traced, remove="mutations"))(*fakes)
    _views_as_reshapes(traced.graph)
    if traced.graph.find_nodes(op="get_attr"):
        raise NotImplementedError(
            f"{node.name}: the decomposition of {node.target} makes a constant"
        )
    _splice(model, node, traced.graph, operands)


def _splice(model, node, traced, operands):
    """Put the ops of ``traced``, a decomposition of ``node`` over
    ``operands``, in ``node``'s place."""
    graph = model.graph
    env = dict(zip(traced.find_nodes(op="placeholder"), operands))
    (result,) = next(iter(reversed(traced.nodes))).args
    # The last op takes over ``node``, its name and its readers, only when
    # the output is all that reads it: an op of the decomposition reading
    # it needs its copy ahead of ``node``.
    single = (
        isinstance(result, Node)
        and result.op == "call_function"
        and len(result.users) == 1
    )
    reused = result if single else None
    for op in traced.nodes:
        if op.op != "call_function" or op is reused:
            continue
        with graph.inserting_before(node):
            made = graph.node_copy(op, lambda n: env[n])
        _stamp(made, node, model)
        env[op] = made
    if reused is not None:
        node.meta.setdefault(DECOMPOSED_FROM_META, (node.target, node.name))
        node.target = reused.target
        node.args = torch.fx.map_arg(reused.args, lambda n: env[n])
        node.kwargs = torch.fx.map_arg(reused.kwargs, lambda n: env[n])
        propagate_shape(node, model)
        node.meta["val"] = node.value
        return
    if isinstance(result, Node):
        node.replace_all_uses_with(env[result])
        graph.erase_node(node)
        return
    for user in list(node.users):
        if user.target is not operator.getitem:
            raise NotImplementedError(
                f"{node.name}: {user.name} reads its results other than "
                "through getitem"
            )
        user.replace_all_uses_with(env[result[user.args[1]]])
        graph.erase_node(user)
    graph.erase_node(node)


_aten = torch.ops.aten
# GEMMs and convolutions written with a subscript or padding string: their
# decompositions write them as the forms ``rewrite_gemms`` renames.
_COMPOSITE_GEMMS = (
    _aten.einsum.default,
    _aten.conv1d.padding,
    _aten.conv2d.padding,
    _aten.conv3d.default,
    _aten.conv3d.padding,
    _aten.conv_transpose2d.input,
)
# A GEMM, and a GEMM plus a scaled addend.
_PRODUCTS = (_aten.mm.default, _aten.bmm.default)
# How a pad of a constant is exported: as the model calls it, or lowered.
_PADS = (_aten.pad.default, _aten.constant_pad_nd.default)
# The ops a graph casts a tensor to another dtype with.
_CASTS = (_aten._to_copy.default, _aten.to.dtype)
_SCALED_SUMS = (_aten.addmm.default, _aten.baddbmm.default)
# The rank of a conv's or a pool's input with its batch.
_BATCHED_RANK = {
    _aten.conv1d.default: 3,
    _aten.conv2d.default: 4,
    _aten.max_pool2d.default: 4,
    _aten.avg_pool2d.default: 4,
    _aten.adaptive_avg_pool2d.default: 4,
}
# The compiler's convolution of each input rank.
_CONVOLUTIONS = {3: _aten.conv1d.default, 4: _aten.conv2d.default}


def _transposed_constant(node: Node) -> Optional[Node]:
    """The 2-D constant whose transpose ``node`` is: a ``get_attr``, or a
    cast of one (autocast reads a weight through one); ``None`` when
    ``node`` transposes no constant."""
    if node.op != "call_function" or _value(node).ndim != 2:
        return None
    if node.target is _aten.t.default:
        swapped = True
    elif node.target is _aten.transpose.int:
        swapped = node.args[1] % 2 != node.args[2] % 2
    elif node.target is _aten.permute.default:
        swapped = [d % 2 for d in node.args[1]] == [1, 0]
    else:
        return None
    source = node.args[0]
    if not swapped:
        return None
    constant = source
    if source.op == "call_function" and source.target in _CASTS:
        constant = source.args[0]
    return source if constant.op == "get_attr" else None


def _product(node: Node, a: Node, b: Node):
    """The compiler's GEMM computing ``a @ b`` for ``node``, an ``mm`` or
    ``addmm`` (whose weight may be a constant) or a ``bmm`` or ``baddbmm``,
    as ``(op, args)``: ``linear`` when ``node`` multiplies by a constant
    matrix transposed, else ``matmul``."""
    weight = None
    if node.target in (_aten.mm.default, _aten.addmm.default):
        weight = _transposed_constant(b)
    if weight is not None:
        return _aten.linear.default, (a, weight)
    return _aten.matmul.default, (a, b)


def _rewrite_scaled_sum(model: GraphModule, node: Node) -> None:
    """Rewrite ``node``, ``beta * addend + alpha * (a @ b)`` (``addmm`` or
    ``baddbmm``), into a ``linear`` with its bias when ``addend`` is a
    1-D constant and both factors are 1, else into the GEMM, a ``mul`` by
    each factor other than 1 and an ``add``; a zero ``beta`` drops the
    addend, as torch ignores it."""
    graph = model.graph
    addend, a, b = node.args
    beta = node.kwargs.get("beta", 1)
    alpha = node.kwargs.get("alpha", 1)
    op, args = _product(node, a, b)
    if (
        op is _aten.linear.default
        and addend.op == "get_attr"
        and _value(addend).ndim == 1
        and beta == alpha == 1
    ):
        node.target, node.args, node.kwargs = op, (*args, addend), {}
        return

    def insert(target, operands):
        with graph.inserting_before(node):
            made = graph.call_function(target, operands)
        _stamp(made, node, model)
        return made

    result = insert(op, args)
    if alpha != 1:
        result = insert(_aten.mul.Tensor, (result, alpha))
    if beta != 0:
        if beta != 1:
            addend = insert(_aten.mul.Tensor, (addend, beta))
        result = insert(_aten.add.Tensor, (result, addend))
    node.replace_all_uses_with(result)
    graph.erase_node(node)


class _Inserter:
    """Inserts ops ahead of ``node``, which they stand for."""

    def __init__(self, model: GraphModule, node: Node):
        self.model, self.node = model, node

    def __call__(self, target, *args, **kwargs) -> Node:
        with self.model.graph.inserting_before(self.node):
            made = self.model.graph.call_function(target, args, kwargs)
        _stamp(made, self.node, self.model)
        return made

    def replace(self, result: Node) -> None:
        """Has ``result`` stand for the node, which goes."""
        self.node.replace_all_uses_with(result)
        self.model.graph.erase_node(self.node)


def _give_batch(model: GraphModule, node: Node) -> None:
    """Has a conv or a pool of ``[channels, *]``, which PyTorch takes too, read
    a batch of one."""
    insert = _Inserter(model, node)
    x = insert(_aten.unsqueeze.default, node.args[0], 0)
    result = insert(node.target, x, *node.args[1:], **node.kwargs)
    insert.replace(insert(_aten.squeeze.dim, result, 0))


def _rewrite_conv1d(model: GraphModule, node: Node) -> None:
    """Rewrite a ``conv1d`` into the ``conv2d`` of one row that it is.  A
    depthwise one stays."""
    x, weight = node.args[:2]
    groups = get_arg_value(node, 6, "groups", 1)
    if groups > 1 and _value(weight).shape[:2] == (groups, 1):
        return
    insert = _Inserter(model, node)
    stride, padding, dilation = (
        get_arg_value(node, place, name, [default])[0]
        for place, name, default in (
            (3, "stride", 1),
            (4, "padding", 0),
            (5, "dilation", 1),
        )
    )
    result = insert(
        _aten.conv2d.default,
        insert(_aten.unsqueeze.default, x, 2),
        insert(_aten.unsqueeze.default, weight, 2),
        get_arg_value(node, 2, "bias"),
        [1, stride],
        [0, padding],
        [1, dilation],
        groups,
    )
    insert.replace(insert(_aten.squeeze.dim, result, 2))


def _linear_of_patches(insert: _Inserter, x: Node, weight: Node, bias) -> Node:
    """A 3-D conv whose windows tile ``x``, as those of a patch embedding, as a
    ``linear`` with a row for each patch."""
    batch, channels, *extents = _value(x).shape
    features, _, *patch = _value(weight).shape
    counts = [extent // own for extent, own in zip(extents, patch)]
    pairs = [size for pair in zip(counts, patch) for size in pair]
    rows = insert(_aten.reshape.default, x, [batch, channels, *pairs])
    rows = insert(_aten.permute.default, rows, [0, 2, 4, 6, 1, 3, 5, 7])
    shape = [batch, math.prod(counts), channels * math.prod(patch)]
    rows = insert(_aten.reshape.default, rows, shape)
    weight = insert(_aten.reshape.default, weight, [features, -1])
    result = insert(_aten.linear.default, rows, weight, bias)
    result = insert(_aten.permute.default, result, [0, 2, 1])
    return insert(_aten.reshape.default, result, [batch, features, *counts])


def _rewrite_conv3d(model: GraphModule, node: Node, pads_images: bool) -> None:
    """Rewrite a ``convolution`` over time, rows and columns into ``conv2d``
    ops.

    Each frame of the result is a sum over the taps, the kernel's steps in
    time, of the 2-D conv of one frame.  Where no two windows share a frame,
    the frames of a window lie side by side in the channels, and one
    ``conv2d`` sums over the taps too; else there is one for each tap, over
    the frames that it meets as a batch.  A tap that only meets the padding
    adds nothing.  Where no two windows share a pixel either, it is a
    ``linear`` (``_linear_of_patches``).  One of a size that the program does
    not fix stays as it is.  ``pads_images``: as ``rewrite_gemms`` takes it.
    """
    insert = _Inserter(model, node)
    x, weight, bias, *sizes, _, _, groups = node.args
    if not all(isinstance(size, int) for size in _value(x).shape):
        return
    # A decomposition may write one size for every spatial dim.
    (step, *stride), (ahead, *padding), (apart, *dilation) = (
        list(size) * 3 if len(size) == 1 else list(size) for size in sizes
    )
    behind = ahead
    zeros = (None, 0, "constant")
    if x.target in _PADS and all(arg in zeros for arg in x.args[2:]):
        # A pair for each dim, the last dim first; time is the third.
        pads = [*x.args[1], 0, 0, 0, 0]
        around, in_time, others = pads[:4], pads[4:6], pads[6:]
        if min(in_time) >= 0 and not any(others):
            x = x.args[0]
            ahead, behind = ahead + in_time[0], behind + in_time[1]
            left, right, top, bottom = around
            if pads_images and left == right >= 0 and top == bottom >= 0:
                padding = [padding[0] + top, padding[1] + left]
            elif any(around):
                x = insert(_aten.constant_pad_nd.default, x, list(around))
    batch, channels, frames, height, width = _value(x).shape
    features, reduction, taps, *kernel = _value(weight).shape
    if (
        [step, *stride] == [taps, *kernel]
        and not any((ahead, behind, *padding))
        and not any((frames % taps, height % kernel[0], width % kernel[1]))
        and groups == 1
        and kernel != [1, 1]
    ):
        insert.replace(_linear_of_patches(insert, x, weight, bias))
        return
    reach = apart * (taps - 1) + 1
    windows = (frames + ahead + behind - reach) // step + 1
    starts = [window * step - ahead for window in range(windows)]
    used = [
        tap
        for tap in range(taps)
        if any(0 <= start + tap * apart < frames for start in starts)
    ]
    if not used:
        # Only padding: the result is the bias.
        return

    def frames_from(source, first, count, by):
        """``count`` frames of ``source``, ``by`` apart."""
        if (first, count, by) == (0, _value(source).shape[2], 1):
            return source
        end = first + (count - 1) * by + 1
        return insert(_aten.slice.Tensor, source, 2, first, end, by)

    def convolve(images, tap, count, bias):
        """The ``conv2d`` of ``images`` with ``count`` taps from ``tap`` on,
        side by side in the input channels."""
        own = frames_from(weight, tap, count, 1)
        shape = [features, reduction * count, *kernel]
        own = insert(_aten.reshape.default, own, shape)
        window = (stride, padding, dilation, groups)
        return insert(_aten.conv2d.default, images, own, bias, *window)

    in_order = (0, 2, 1, 3, 4)
    is_apart = windows == 1 or (
        step == taps and apart == 1 and ahead == behind == 0
    )
    if is_apart and (groups == 1 or len(used) == 1):
        count, first = len(used), starts[0] + used[0] * apart
        images = frames_from(x, first, windows * count, apart)
        if windows > 1:
            shape = [batch, channels, windows, count, height, width]
            images = insert(_aten.reshape.default, images, shape)
            images = insert(_aten.permute.default, images, [0, 2, 1, 3, 4, 5])
        shape = [batch * windows, channels * count, height, width]
        images = insert(_aten.reshape.default, images, shape)
        result = convolve(images, used[0], count, bias)
    else:
        if ahead or behind:
            pads = [0, 0, 0, 0, ahead, behind]
            x = insert(_aten.constant_pad_nd.default, x, pads)
        result = None
        for tap in used:
            images = frames_from(x, tap * apart, windows, step)
            images = insert(_aten.permute.default, images, in_order)
            shape = [batch * windows, channels, height, width]
            images = insert(_aten.reshape.default, images, shape)
            own = convolve(images, tap, 1, bias if result is None else None)
            if result is not None:
                own = insert(_aten.add.Tensor, result, own)
            result = own
    shape = [batch, windows, *_value(result).shape[1:]]
    result = insert(_aten.reshape.default, result, shape)
    insert.replace(insert(_aten.permute.default, result, in_order))


def rewrite_convolution(node: Node) -> None:
    """Rewrite ``convolution`` ``node`` into ``conv1d`` or ``conv2d``; a
    transposed one, or one of another rank, stays as it is."""
    x, weight, bias, *sizes, transposed, _, groups = node.args
    rank = _value(x).ndim
    if transposed or rank not in _CONVOLUTIONS:
        return
    # A decomposition may write one size for every spatial dim.
    stride, padding, dilation = (
        list(size) * (rank - 2) if len(size) == 1 else list(size)
        for size in sizes
    )
    node.target = _CONVOLUTIONS[rank]
    node.args = (x, weight, bias, stride, padding, dilation, groups)


def name_grouped_gemms(model: GraphModule) -> None:
    """Have each GEMM of the experts of a mixture be one op, whatever its
    dtype: ``transformers`` calls one of its own where ``torch.compile`` does
    not take PyTorch's.  Not ahead of a gradient, which only these two have."""
    for node in model.graph.nodes:
        if str(node.target) == "transformers.grouped_mm_fallback.default":
            node.target = torch.ops.quantized_ops.grouped_mm.default


def rewrite_gemms(model: GraphModule, pads_images: bool = False) -> None:
    """Rewrite every GEMM and convolution of a graph into the ops
    the quantizer and the planners take: ``linear``, ``matmul``,
    ``conv2d`` and, for a depthwise conv over one dim, ``conv1d``.

    An ``einsum`` or a convolution with a padding string is first replaced
    by the ops its decomposition traces into (``lowering_decompositions``).
    Then an ``mm`` or ``bmm`` becomes a ``linear`` when it multiplies by a
    constant matrix transposed (a weight), else a ``matmul``; an ``addmm``
    or ``baddbmm`` becomes that GEMM with its addend added
    (``_rewrite_scaled_sum``); a ``convolution`` that is not transposed
    becomes ``conv2d``, a depthwise one over one dim ``conv1d``
    (``_rewrite_conv1d``), one that also slides over time a sum of
    ``conv2d`` ops (``_rewrite_conv3d``), and a transposed one a ``conv2d``
    too (``transposed_convolution``).  A conv or a pool without a batch gets one
    of one (``_give_batch``), a grouped GEMM its name (``name_grouped_gemms``).
    The permutes and reshapes around a GEMM stay as views on its operands.

    Args:
        model: The graph module, its values recorded (``ShapeProp`` or
            capture); rewritten in place.
        pads_images: The target's ``Backend.pads_images``: whether the zeros
            that a model puts around the frames of a conv, alike on both
            sides, become the conv's own padding.
    """
    graph = model.graph
    table = lowering_decompositions()
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in _COMPOSITE_GEMMS:
            decompose_node(model, node, table)
    for node in list(graph.nodes):
        rank = _BATCHED_RANK.get(node.target)
        if rank is not None and _value(node.args[0]).ndim < rank:
            _give_batch(model, node)
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target in _PRODUCTS:
            node.target, node.args = _product(node, *node.args)
        elif node.target in _SCALED_SUMS:
            _rewrite_scaled_sum(model, node)
        elif node.target is _aten.convolution.default:
            if _value(node.args[0]).ndim == 5 and not node.args[6]:
                _rewrite_conv3d(model, node, pads_images)
            else:
                rewrite_convolution(node)
        if node.target is _aten.conv1d.default:
            _rewrite_conv1d(model, node)
    name_grouped_gemms(model)
    graph.eliminate_dead_code()
    graph.lint()
    model.recompile()


__all__ = [
    "DECOMPOSED_FROM_META",
    "FUSED_ATTENTION",
    "KEPT_OPS",
    "OPTIONAL_OPS",
    "WHOLE_CACHE_OP",
    "convert_scalar_args_to_attrs",
    "create_getattr_from_value",
    "decompose_node",
    "export_model",
    "get_aten_graph_module",
    "get_conv_bn_layers",
    "get_module_stack",
    "get_node_name_to_scope",
    "lowering_decompositions",
    "merge_sibling_linears",
    "name_grouped_gemms",
    "print_node_scope_tabular",
    "rewrite_convolution",
    "rewrite_gemms",
]


# The module of the calls capture records a function transform by, and
# the two that open and close one level of ``vmap``.
_FUNCTION_TRANSFORMS = "torch._functorch.predispatch"
_VMAP_OPEN = torch._functorch.predispatch._vmap_increment_nesting
_VMAP_CLOSE = torch._functorch.predispatch._vmap_decrement_nesting
_AUTOCAST_OPEN = torch.amp.autocast_mode._enter_autocast
_AUTOCAST_CLOSE = torch.amp.autocast_mode._exit_autocast
# The calls that open and close a region whose ops mean something only
# while the region runs: a ``vmap`` level, an autocast.
_OPENS = (_VMAP_OPEN, _AUTOCAST_OPEN)
_CLOSES = (_VMAP_CLOSE, _AUTOCAST_CLOSE)
# The wrappers capture records a region run under a setting in, and the
# position of the region's body among each one's arguments:
# ``torch.autocast`` (device, dtype, enabled, cache, body) and
# ``torch.set_grad_enabled`` (enabled, body).
_AUTOCAST = torch.ops.higher_order.wrap_with_autocast
_SET_GRAD = torch.ops.higher_order.wrap_with_set_grad_enabled
_BODY_ARGUMENT = {_AUTOCAST: 4, _SET_GRAD: 1}
# The provenance capture stamps on a node, which an op a region expands
# into takes from the op it came from, else from the region's results.
_PROVENANCE = ("nn_module_stack", "stack_trace")


def _transform_regions(graph: Graph) -> List[List[Node]]:
    """The nodes of each ``vmap`` and autocast region in ``graph``, in
    graph order: from the first call opening one outside any region to the
    call that closes its outermost level.

    Raises:
        NotImplementedError: A transform the graph opens is never closed
            by a ``vmap`` level (``jvp``, ``grad``).
    """
    regions, region, depth = [], [], 0
    for node in graph.nodes:
        opens_region = node.target in _OPENS or (
            getattr(node.target, "__module__", None) == _FUNCTION_TRANSFORMS
        )
        if not region and not opens_region:
            continue
        region.append(node)
        if node.target in _OPENS:
            depth += 1
        elif node.target in _CLOSES:
            depth -= 1
            if depth == 0:
                regions.append(region)
                region = []
    if region:
        raise NotImplementedError(
            f"export: the function transform {region[0].name} opens is not "
            "a vmap closed in the graph"
        )
    return regions


@contextmanager
def _kept_whole():
    """A context in which a trace records the composite ops of ``KEPT_OPS``
    whole, as capture does, and not the kernels the host runs them with."""
    composite = filter(_is_preservable_cia_op, KEPT_OPS)
    kept = dict.fromkeys(composite, _special_op_to_preserve_cia)
    # Only the Python dispatcher looks up what stands in for a composite op.
    with enable_python_dispatcher(), _override_composite_implicit_decomp(kept):
        yield


def _expand_transform(model: GraphModule, region: List[Node]) -> None:
    """Replace the nodes of one region in ``model`` by the ATen ops
    tracing them gives, in place.

    Capture records a ``vmap`` or an autocast as calls that mean something
    only while they run; ``make_fx`` runs the region on stand-ins of the
    values it reads and records the ops the batching rules or the casts
    emit.  Each op keeps the provenance of the op it came from.
    """
    graph = model.graph
    # A constant the region reads is an input of the trace, as any value.
    region = [node for node in region if node.op != "get_attr"]
    inside = set(region)
    reads = list(
        dict.fromkeys(
            operand
            for node in region
            for operand in node.all_input_nodes
            if operand not in inside
        )
    )
    results = [n for n in region if any(u not in inside for u in n.users)]
    replay = Graph()
    env = {operand: replay.placeholder(operand.name) for operand in reads}
    for node in region:
        env[node] = replay.node_copy(node, env.__getitem__)
    replay.output(tuple(env[node] for node in results))
    stand_ins = [fake_like(_value(operand)) for operand in reads]
    with preserve_node_meta(), torch.no_grad(), _kept_whole():
        traced = make_fx(
            Interpreter(GraphModule(model, replay)).run, tracing_mode="fake"
        )(*stand_ins)
    traced.graph.eliminate_dead_code()
    placeholders = traced.graph.find_nodes(op="placeholder")
    before = set(graph.nodes)
    with graph.inserting_before(region[-1].next):
        expanded = graph.graph_copy(
            traced.graph, dict(zip(placeholders, reads))
        )
    stamped = results[0].meta if results else {}
    for made in set(graph.nodes) - before:
        for key in _PROVENANCE:
            if key in stamped:
                made.meta.setdefault(key, stamped[key])
    for node, value in zip(results, expanded):
        node.replace_all_uses_with(value)
    for node in reversed(region):
        graph.erase_node(node)


def _attribute(model: GraphModule, node: Node):
    """What ``get_attr`` ``node`` reads from ``model``."""
    value = model
    for atom in node.target.split("."):
        value = getattr(value, atom)
    return value


def _free_attribute(model: GraphModule, name: str) -> str:
    """``name``, or ``name_<n>`` for the first ``n`` ``model`` has no
    attribute of."""
    candidate, index = name, 0
    while hasattr(model, candidate):
        index += 1
        candidate = f"{name}_{index}"
    return candidate


def _inline_wrapped(model: GraphModule, wrapper: Node) -> None:
    """Replace ``wrapper`` by its region's body written out in ``model``,
    in place, in the form capture records the region in before wrapping
    it: an autocast's ops between the calls entering and leaving it, which
    ``_expand_transform`` then traces; a ``set_grad_enabled``'s ops as
    they are, as gradients change none of them, and, for a region captured
    with gradients off, each of its tensor results detached, so no
    gradient flows back through the region whatever it reads.  The body's
    own attributes (a nested region's body) move to ``model``."""
    graph = model.graph
    position = _BODY_ARGUMENT[wrapper.target]
    body_node = wrapper.args[position]
    body = _attribute(model, body_node)
    settings = wrapper.args[:position]
    operands = wrapper.args[position + 1 :]
    env = dict(zip(body.graph.find_nodes(op="placeholder"), operands))
    with graph.inserting_before(wrapper):
        for inner in body.graph.find_nodes(op="get_attr"):
            name = _free_attribute(model, inner.target)
            setattr(model, name, _attribute(body, inner))
            env[inner] = graph.get_attr(name)
        if wrapper.target is _AUTOCAST:
            opened = graph.call_function(_AUTOCAST_OPEN, settings)
        for inner in body.graph.nodes:
            if inner.op in ("placeholder", "get_attr"):
                continue
            if inner.op == "output":
                results = map_arg(inner.args[0], env.__getitem__)
                break
            env[inner] = graph.node_copy(inner, env.__getitem__)
        if wrapper.target is _AUTOCAST:
            graph.call_function(_AUTOCAST_CLOSE, (opened,))
        elif not settings[0]:
            results = [
                (
                    graph.call_function(_aten.detach.default, (r,))
                    if isinstance(r, Node)
                    and isinstance(_value(r), torch.Tensor)
                    else r
                )
                for r in results
            ]
    for user in list(wrapper.users):
        # The region's results, read through ``getitem``.
        user.replace_all_uses_with(results[user.args[1]])
        graph.erase_node(user)
    graph.erase_node(wrapper)
    if not body_node.users:
        graph.erase_node(body_node)
        delattr(model, body_node.target)


def _expand_function_transforms(model: GraphModule) -> None:
    """Write each region ``model`` runs under ``torch.autocast`` or
    ``torch.set_grad_enabled`` out in line (``_inline_wrapped``), then
    expand each ``vmap`` and autocast into the ATen ops it stands for: the
    batched ops of a ``vmap``, an autocast's ops with its casts.  Every
    other op stays as captured.

    Raises:
        NotImplementedError: The model applies a function transform other
            than ``vmap``.
    """
    # A region written out may hold a nested one, written out in turn.
    while wrapper := next(
        (n for n in model.graph.nodes if n.target in _BODY_ARGUMENT), None
    ):
        _inline_wrapped(model, wrapper)
    for region in _transform_regions(model.graph):
        _expand_transform(model, region)
    model.graph.lint()
    model.recompile()


def _computed(model: GraphModule, nodes: List[Node], inputs: Dict) -> List:
    """The values of ``nodes``, computed from the constants of ``model`` and
    the example ``inputs``, by placeholder."""
    needed, pending = set(), list(nodes)
    while pending:
        node = pending.pop()
        if node not in needed:
            needed.add(node)
            pending.extend(node.all_input_nodes)
    values = {}
    with torch.no_grad():
        for node in model.graph.nodes:
            if node not in needed:
                continue
            if node.op == "placeholder":
                values[node] = inputs[node]
            elif node.op == "get_attr":
                values[node] = _attribute(model, node)
            else:
                args, kwargs = map_arg(
                    (node.args, node.kwargs), values.__getitem__
                )
                values[node] = node.target(*args, **kwargs)
    return [values[node] for node in nodes]


def _inputs_of(node: Node) -> List[str]:
    """The names of the graph inputs that reach ``node``."""
    seen, pending = set(), [node]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(node.all_input_nodes)
    return sorted(node.name for node in seen if node.op == "placeholder")


def _settle_numbers(model: GraphModule) -> None:
    """Take the numbers that ``model`` reads from its tensors (``item``) out
    of it: one read from constants is written as the number it is, and one
    that a graph input decides, which only selects along a dim, becomes the
    index of an ``index_select``."""
    graph = model.graph
    for item in graph.find_nodes(op="call_function", target=_aten.item.default):
        if not _inputs_of(item):
            (number,) = _computed(model, [item], {})
            item.replace_all_uses_with(number)
            graph.erase_node(item)
            continue
        for select in list(item.users):
            if select.target is not _aten.select.int or select.args[2] != item:
                continue
            source, dim, _ = select.args
            with graph.inserting_before(select):
                index = graph.call_function(
                    _aten.reshape.default, (item.args[0], [1])
                )
                rows = graph.call_function(
                    _aten.index_select.default, (source, dim, index)
                )
                row = graph.call_function(_aten.squeeze.dim, (rows, dim))
            select.replace_all_uses_with(row)
            graph.erase_node(select)
        if not item.users:
            graph.erase_node(item)


def _settle_shapes(model: GraphModule, inputs: Dict) -> None:
    """Give each ``index`` of ``model`` by a boolean mask that a graph input
    decides as many rows as the example ``inputs`` pick: it reads them by
    their places (``nonzero_static``).  Inputs that pick another number need
    a compile of their own, which a warning says."""
    graph = model.graph
    for node in graph.find_nodes(op="call_function", target=_aten.index.Tensor):
        source, indices = node.args
        masks = [
            index
            for index in indices
            if index is not None
            and _value(index).dtype == torch.bool
            and _inputs_of(index)
        ]
        if not masks:
            continue
        settled = []
        for index in indices:
            if index not in masks:
                settled.append(index)
                continue
            (mask,) = _computed(model, [index], inputs)
            count = int(mask.sum())
            logger.warning(
                "%s: the values of %s decide how many rows it picks. The "
                "program holds only for inputs that pick %d, as the example",
                node.name,
                " and ".join(_inputs_of(index)),
                count,
            )
            with graph.inserting_before(node):
                places = graph.call_function(
                    _aten.nonzero_static.default, (index,), {"size": count}
                )
                settled += [
                    graph.call_function(_aten.select.int, (places, 1, dim))
                    for dim in range(mask.ndim)
                ]
        node.update_arg(1, settled)


def _drop_checks(graph: Graph) -> None:
    """Erase the assertions that export puts into ``graph`` where it cannot
    know a size, and what only they read: a compiled program raises
    nothing."""
    unread = graph.find_nodes(
        op="call_function", target=_aten._assert_scalar.default
    )
    while unread:
        node = unread.pop()
        operands = node.all_input_nodes
        graph.erase_node(node)
        unread += [
            operand
            for operand in operands
            if operand.op == "call_function"
            and not operand.users
            and not operand.is_impure()
        ]


def _settle_values(model: GraphModule, args, kwargs) -> None:
    """Make ``model``, exported on ``args`` and ``kwargs``, a graph in which no
    value decides a shape (``_settle_numbers``, ``_settle_shapes``)."""
    graph = model.graph
    placeholders = graph.find_nodes(op="placeholder")
    leaves = tree_flatten((args, kwargs or {}))[0]
    _drop_checks(graph)
    _settle_numbers(model)
    _settle_shapes(model, dict(zip(placeholders, leaves)))
    graph.lint()
    model.recompile()


def export_model(
    model: torch.nn.Module,
    args: Tuple[Any, ...],
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    dynamic_shapes: Optional[Dict[str, Any]] = None,
    strict: bool = False,
    merge_linears: bool = False,
):
    """Export ``model`` to a training-safe ``GraphModule``.

    Suppresses the ``_assert_tensor_metadata`` nodes that each ``.to(dtype)``
    would otherwise pin to the dtype seen at trace time.  A function
    transform the model applies (``torch.vmap``) is expanded into the
    batched ATen ops it stands for, so the graph runs as it is, and each
    ``view`` becomes a ``reshape``, so it runs whatever the memory layout of
    its values.

    Args:
        model: Module to export.
        args: Positional example inputs.
        kwargs: Keyword example inputs.
        dynamic_shapes: Dynamic-shape spec forwarded to ``torch.export``.
        strict: Whether export runs under torchdynamo.
        merge_linears: Merge the bias-free linears that read one input into
            one (``merge_sibling_linears``), their stacked weights held by
            the export alone.

    Returns:
        The exported program's ``GraphModule``.

    Raises:
        NotImplementedError: The model applies a function transform other
            than ``vmap``.
    """
    # Export compiles each ``while_loop`` body through dynamo, whose cache of
    # the loop's wrapper outlives the export.  A later body closing over
    # another set of tensors fails a cached entry's guards, and torch's
    # recompile-reason analysis then evaluates that entry's tensor sources in
    # the new frame and raises; so each export starts from an empty cache.
    torch._dynamo.reset()
    with _disable_aten_to_metadata_assertions():
        exported = torch.export.export(
            model, args, kwargs, dynamic_shapes=dynamic_shapes, strict=strict
        )
    gm = exported.module(check_guards=False)
    _expand_function_transforms(gm)
    _settle_values(gm, args, kwargs)
    for module in gm.modules():
        if isinstance(module, GraphModule):
            _views_as_reshapes(module.graph)
            module.recompile()
    if merge_linears:
        merge_sibling_linears(gm)
    return gm


def merge_sibling_linears(
    export: GraphModule,
    model: Optional[torch.nn.Module] = None,
    mergeable: Optional[Callable[[Node, Node], bool]] = None,
) -> None:
    """Merge the bias-free linears that read one input into one linear over
    their weights stacked, its output sliced back into theirs, in place.

    A linear takes part when no other node reads its weight; those whose
    weights share the first's dtype, device and ``requires_grad``, and for
    which ``mergeable(first, linear)`` holds, merge.  The merged linear takes
    the first's metadata, its module path among them.  Their stacked weight
    is a new parameter of their closest common module, named after them
    joined by ``_`` (``q_proj_k_proj_v_proj_weight``) and registered on
    ``export`` and ``model`` alike; each linear's weight becomes a view of
    its rows, so the two share their values, and a state dict keeps the
    views alone.  ``merged_parameters`` on both maps each stacked weight's
    name to its views' names, in row order.

    Args:
        export: An export of ``model``, rewritten in place.
        model: The exported model, which shares ``export``'s parameters;
            None when only ``export`` holds them.
        mergeable: Whether two linears may share one weight; None merges
            any.
    """
    graph = export.graph
    owners = [export] if model is None else [export, model]
    parameters = dict(export.named_parameters())
    groups = {}
    for linear in graph.find_nodes(
        op="call_function", target=torch.ops.aten.linear.default
    ):
        operand, weight, *bias = linear.args
        if (
            weight.target in parameters
            and len(weight.users) == 1
            and all(b is None for b in bias)
        ):
            groups.setdefault(operand, []).append(linear)

    def kind(linear):
        weight = parameters[linear.args[1].target]
        return weight.dtype, weight.device, weight.requires_grad

    merged = {}
    for linears in groups.values():
        first = linears[0]
        linears = [
            linear
            for linear in linears
            if kind(linear) == kind(first)
            and (mergeable is None or mergeable(first, linear))
        ]
        if len(linears) < 2:
            continue
        names = [linear.args[1].target for linear in linears]
        weights = [parameters[name] for name in names]
        paths = [name.split(".")[:-1] for name in names]
        depth = 0
        while all(
            len(path) > depth + 1 and path[depth] == paths[0][depth]
            for path in paths
        ):
            depth += 1
        parent = ".".join(paths[0][:depth])
        attribute = "_".join("_".join(path[depth:]) for path in paths)
        attribute = f"{attribute}_{names[0].split('.')[-1]}"
        stacked = torch.nn.Parameter(
            torch.cat([weight.detach() for weight in weights]),
            requires_grad=weights[0].requires_grad,
        )
        row = 0
        for weight in weights:
            weight.data = stacked.data[row : row + weight.shape[0]]
            row += weight.shape[0]

        # A state dict saves and loads the views, which hold the values.
        def drop(module, state_dict, prefix, local_metadata, name=attribute):
            del state_dict[prefix + name]

        def keep(module, state_dict, prefix, *unused, name=attribute):
            state_dict[prefix + name] = getattr(module, name)

        for owner in owners:
            module = owner.get_submodule(parent)
            module.register_parameter(attribute, stacked)
            module.register_state_dict_post_hook(drop)
            module.register_load_state_dict_pre_hook(keep)
        target = f"{parent}.{attribute}" if parent else attribute
        merged[target] = names
        with graph.inserting_before(first):
            merged_linear = graph.call_function(
                torch.ops.aten.linear.default,
                (first.args[0], graph.get_attr(target)),
            )
            parts = []
            row = 0
            for weight in weights:
                parts.append(
                    graph.call_function(
                        torch.ops.aten.slice.Tensor,
                        (merged_linear, -1, row, row + weight.shape[0]),
                    )
                )
                row += weight.shape[0]
        merged_linear.meta = {
            key: value for key, value in first.meta.items() if key != "val"
        }
        for linear, part in zip(linears, parts):
            linear.replace_all_uses_with(part)
            weight = linear.args[1]
            graph.erase_node(linear)
            graph.erase_node(weight)
    for owner in owners:
        owner.merged_parameters = merged
    export.recompile()


def get_conv_bn_layers(model: torch.nn.Module) -> List[List[str]]:
    """Name every ``Conv2d`` directly followed by a ``BatchNorm2d``.

    A pair is two consecutive children of one module, the conv registered
    right before the batch norm, named as ``torch.ao.quantization``'s
    ``fuse_modules`` takes them.

    Args:
        model: Module searched recursively.

    Returns:
        ``[conv, bn]`` pairs of qualified module names.
    """
    layers = []
    module_names = list(model._modules)
    for k, name in enumerate(module_names):
        if len(list(model._modules[name]._modules)) > 0:
            conv_bn_pairs = get_conv_bn_layers(model._modules[name])
            layers.extend(
                [
                    [f"{name}.{conv}", f"{name}.{bn}"]
                    for conv, bn in conv_bn_pairs
                ]
            )
        elif isinstance(model._modules[name], torch.nn.BatchNorm2d):
            previous = model._modules[module_names[k - 1]]
            if isinstance(previous, torch.nn.Conv2d):
                layers.append([module_names[k - 1], name])
    return layers


def get_aten_graph_module(
    pattern: Callable,
    example_inputs: Tuple[Any, ...],
    example_kwargs: Dict[str, Any] = None,
    dynamic_shapes: Union[Dict[str, Any], Tuple[Any], None] = None,
    is_cuda: bool = False,
) -> GraphModule:
    """Convert ``pattern`` to an FX graph of decomposed aten ops.

    Args:
        pattern: Callable or module to trace.
        example_inputs: Positional example inputs.
        example_kwargs: Keyword example inputs.
        dynamic_shapes: Dynamic-shape spec forwarded to export.
        is_cuda: Move tensor inputs to CUDA before tracing.

    Returns:
        The traced pattern, dead code eliminated.
    """
    if is_cuda:
        example_inputs = tuple(
            x.cuda() if isinstance(x, torch.Tensor) else x
            for x in example_inputs
        )
    aten_pattern = export_model(
        pattern,
        example_inputs,
        example_kwargs,
        dynamic_shapes=dynamic_shapes,
    )
    aten_pattern.graph.eliminate_dead_code()
    aten_pattern.recompile()
    return aten_pattern


def create_getattr_from_value(
    module: torch.nn.Module,
    graph: Graph,
    prefix: str,
    value: Any,
    producer: Optional[GraphModule] = None,
    copy: bool = True,
) -> Node:
    """Register ``value`` as a buffer and return a ``get_attr`` node for it.

    Args:
        module: Module the buffer is registered on.
        graph: Graph the node is created in.
        prefix: Base attribute name; dots become underscores and a numeric
            suffix is appended until the name is unused (``s``, ``s_1``, …).
        value: Tensor or scalar to store.  A fake tensor stores a shape-only
            stand-in, which a real run replaces by running ``producer``.
        producer: A graph over the module's own buffers that computes the
            real value; kept on the node as ``meta['producer']``.
        copy: Register a copy of a tensor ``value``. False registers
            ``value`` itself, the very object, or a detached view of it when
            it requires grad, sharing its storage either way.

    Returns:
        The ``get_attr`` node referencing the new buffer.
    """
    prefix = prefix.replace(".", "_")
    attr_name, i = prefix, 0
    while hasattr(module, attr_name):
        i += 1
        attr_name = f"{prefix}_{i}"

    if not isinstance(value, torch.Tensor):
        new_value = torch.tensor(value)
    elif copy:
        new_value = value.clone().detach()
    elif value.requires_grad:
        new_value = value.detach()
    else:
        new_value = value
    module.register_buffer(attr_name, new_value)
    node = graph.create_node("get_attr", attr_name)
    if producer is not None:
        node.meta["producer"] = producer
    return node


def convert_scalar_args_to_attrs(model: GraphModule) -> GraphModule:
    """Turn the scalar operands of every ``add``, ``mul`` and ``div`` of
    ``model`` into ``get_attr`` buffers of the op's input dtype, so a pattern
    traced with literals matches a graph that holds them as tensors.

    Args:
        model: The graph module, rewritten in place.

    Returns:
        ``model``.
    """
    device = assert_and_get_unique_device(model)
    for n in model.graph.nodes:
        if n.op != "call_function" or n.target not in [
            torch.ops.aten.add.Tensor,
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.div.Tensor,
        ]:
            continue

        args = list(n.args)
        new_args = []
        for i in range(len(args)):
            if isinstance(args[i], torch.fx.Node):
                new_args.append(args[i])
                continue
            prefix = "_tensor_constant_"
            get_new_attr_name = get_new_attr_name_with_prefix(prefix)
            tensor_constant_name = get_new_attr_name(model)
            dtypes = {arg.meta["val"].dtype for arg in n.all_input_nodes}
            assert len(dtypes) <= 1
            dtype = next(iter(dtypes)) if len(dtypes) > 0 else None
            float_tensor = torch.tensor(
                float(args[i]), dtype=dtype, device=device
            )
            model.register_buffer(tensor_constant_name, float_tensor)
            fake_mode = n.meta["val"].fake_mode
            with model.graph.inserting_before(n):
                get_attr_node = model.graph.create_node(
                    "get_attr", tensor_constant_name, (), {}
                )
                get_attr_node.meta["val"] = fake_mode.from_tensor(
                    float_tensor, static_shapes=True
                )
                new_args.append(get_attr_node)
        n.args = tuple(new_args)
    model.recompile()
    return model


def derived_producer(source: Node, fn, *args, **kwargs) -> GraphModule:
    """A producer for a constant that is ``fn(constant of source, *args)``:
    the derivation from the model's own buffers, which a stand-in is
    computed by and which tells the programs of a set that two constants
    are one (``share_weights``).  The source's producer is copied in, not
    referenced, so the derived constant outlives the source's buffer; a
    source with none is a model buffer, read by a ``get_attr``."""
    src = source.meta.get("producer")
    graph = Graph()
    if src is None:
        root = source.graph.owning_module
        value = graph.get_attr(source.target)
        if OWNER in source.meta:
            value.meta[OWNER] = source.meta[OWNER]
    else:
        root = src
        local = {}
        for n in src.graph.nodes:
            if n.op == "output":
                value = local[n.args[0]]
                break
            local[n] = graph.node_copy(n, lambda x: local[x])
    graph.output(graph.call_function(fn, (value, *args), kwargs))
    return GraphModule(root, graph)


def get_module_stack(node: Node) -> Dict[str, Tuple[str, Any]]:
    """The module stack capture recorded for ``node``.

    A node of an AOTAutograd backward pass has the stack of the forward op
    it differentiates.  A node traced outside any module has none.

    Args:
        node: Node of an exported or AOTAutograd graph.

    Returns:
        The stack, outermost module first; empty if there is none.
    """
    return (
        node.meta.get("nn_module_stack")
        or node.meta.get("fwd_nn_module_stack")
        or {}
    )


def get_node_name_to_scope(
    model: GraphModule,
) -> Dict[str, Tuple[str, type, int]]:
    """Map each node's name to the module scope capture recorded for it.

    Args:
        model: Exported or AOTAutograd graph module.

    Returns:
        ``node.name`` -> ``(module_path, module_type, call_index)`` taken from
        the innermost frame of the node's module stack.
    """
    node_name_to_scope: Dict[str, Tuple[str, type]] = {}
    submodule_to_object_type_to_cur_idx: Dict[str, Dict[Callable, int]] = (
        defaultdict(lambda: defaultdict(int))
    )
    for n in model.graph.nodes:
        if not (nn_module_stack := get_module_stack(n)):
            node_name_to_scope[n.name] = ("", type(None), 0)
            continue

        current_scope = []
        for bt in nn_module_stack.values():
            module_path = bt[0]
            cur_object_type_idx = submodule_to_object_type_to_cur_idx[
                module_path
            ][n.target]
            submodule_to_object_type_to_cur_idx[module_path][n.target] += 1
            current_scope.append((module_path, bt[1], cur_object_type_idx))
        node_name_to_scope[n.name] = current_scope[-1]

    return node_name_to_scope


def print_node_scope_tabular(gm: GraphModule):
    """Print each node alongside the module scope it was traced from."""
    # Deferred: ``tabulate`` is only needed for this debugging printer.
    try:
        from tabulate import tabulate
    except ImportError:
        print(
            "`print_tabular` relies on the library `tabulate`, which could "
            "not be found on this machine. Run `pip install tabulate` to "
            "install the library."
        )
        raise

    node_name_to_scope = get_node_name_to_scope(gm)
    node_specs = [
        [n.op, n.name, n.target, node_name_to_scope[n.name]]
        for n in gm.graph.nodes
        if n.name in node_name_to_scope
    ]
    print(tabulate(node_specs, headers=["opcode", "name", "target", "scope"]))
