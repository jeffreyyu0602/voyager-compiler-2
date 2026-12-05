"""Pass a single-element operand as a scalar where its op takes one.

A single-element constant that an elementwise op combines with full tensors
(an attention mask's ``torch.where(mask, torch.tensor(0.0), min)``) becomes
an immediate of the op's scalar overload.  A single element the model adds
to a constant index vector at run time (a decode step's chunk offsets)
becomes the start of an ``arange`` the control processor writes, on a target
whose control processor holds scalars.  Every other one-element op the model
computes is left as the tensor op it is: the target's routing gives it to
the control processor (``Backend.unit_of``), and the emitter writes its
result as a scalar.
"""

import logging
import operator

import torch
from torch.fx import GraphModule, Node

from voyager_compiler.codegen.node_info import (
    passed_whole,
    quant_param_arg_nodes,
)
from voyager_compiler.shape_prop import (
    constant_value,
    fetch_attr,
    propagate_shape,
    set_node_value,
    state_buffers,
)

logger = logging.getLogger(__name__)

__all__ = ["scalarize_single_elements"]

aten = torch.ops.aten


# The scalar overload of each elementwise op that combines a single-element
# constant with full tensors: op -> {the operand positions passed as
# Python scalars -> the overload taking them so}.
_SCALAR_OVERLOADS = {
    aten.where.self: {
        (1,): aten.where.ScalarSelf,
        (2,): aten.where.ScalarOther,
        (1, 2): aten.where.Scalar,
    },
    aten.where.ScalarSelf: {(2,): aten.where.Scalar},
    aten.where.ScalarOther: {(1,): aten.where.Scalar},
    aten.add.Tensor: {(1,): aten.add.Scalar},
    aten.sub.Tensor: {(1,): aten.sub.Scalar},
    aten.mul.Tensor: {(1,): aten.mul.Scalar},
    aten.div.Tensor: {(1,): aten.div.Scalar},
    aten.eq.Tensor: {(1,): aten.eq.Scalar},
    aten.ne.Tensor: {(1,): aten.ne.Scalar},
    aten.lt.Tensor: {(1,): aten.lt.Scalar},
    aten.le.Tensor: {(1,): aten.le.Scalar},
    aten.gt.Tensor: {(1,): aten.gt.Scalar},
    aten.ge.Tensor: {(1,): aten.ge.Scalar},
}


def _single_element(node) -> bool:
    """Whether ``node`` is a one-element tensor."""
    value = getattr(node, "value", None)
    return isinstance(value, torch.Tensor) and value.numel() == 1


_INTEGER_DTYPES = (torch.int64, torch.int32, torch.bool)
_ADDS = (aten.add.Tensor, aten.add.Scalar)


def _index_vector(model: GraphModule, node):
    """``(first, step, count)`` if ``node`` is a constant 1-D integer tensor
    with a uniform stride (an ``arange``), else ``None``."""
    if not isinstance(node, Node) or node.op != "get_attr":
        return None
    value = fetch_attr(model, node.target)
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 1
        or value.numel() < 2
        or value.dtype not in _INTEGER_DTYPES
    ):
        return None
    value = constant_value(model, node)
    steps = value[1:] - value[:-1]
    if not bool((steps == steps[0]).all()):
        return None
    return int(value[0]), int(steps[0]), value.numel()


def scalarize_single_elements(
    model: GraphModule, cpu_holds_scalars: bool
) -> GraphModule:
    """Pass each single-element operand an op takes as a scalar as one.

    An op in ``_SCALAR_OVERLOADS`` takes each single-element constant (a
    ``get_attr``, lifted constants included) as its Python value through
    the op's scalar overload, e.g. ``where.self`` -> ``where.ScalarSelf``.
    The rewrite is made only where the overload keeps the op's result dtype
    and shape (``where.Scalar`` is float32 whatever its operands).  The
    operands a quantized op takes whole (codebooks, qmaps, scalar scales)
    and the buffers the graph writes in place stay tensors.

    When ``cpu_holds_scalars``, an ``add`` of a single element that is not
    a constant (a buffer's element or a value computed at run time) to a
    constant index vector (the chunk offsets ``c * R + arange(R)``) becomes
    an ``arange`` starting at that element, read as a scalar
    (``_local_scalar_dense``), so the control processor writes the vector.
    Any other single-element tensor stays a tensor.

    Args:
        model: The graph module to rewrite in place, shape-propagated.
        cpu_holds_scalars: Whether the target's control processor holds
            run-time scalars (``Backend.cpu_holds_scalars``).

    Returns:
        ``model``, rewritten in place.
    """
    graph = model.graph

    # The operands a quantized op takes whole stay tensors.
    codebooks = set()
    for node in graph.nodes:
        codebooks |= quant_param_arg_nodes(node)
    whole_operands = set()
    for node in graph.nodes:
        if getattr(node.target, "namespace", None) != "quantized_ops":
            continue
        for operand in node.all_input_nodes:
            if passed_whole(operand, codebooks):
                whole_operands.add(operand)
    written = state_buffers(model)

    def inline_constants(node) -> bool:
        """Pass ``node``'s single-element constant operands as Python values
        of its scalar overload, in place; whether it did."""
        overloads = _SCALAR_OVERLOADS[node.target]
        candidates = set().union(*overloads)
        positions = []
        for index, operand in enumerate(node.args):
            if (
                index in candidates
                and isinstance(operand, Node)
                and operand.op == "get_attr"
                and _single_element(operand)
                and operand not in whole_operands
                and operand.target not in written
            ):
                positions.append(index)
        overload = overloads.get(tuple(positions))
        if overload is None:
            return False

        args = list(node.args)
        for index in positions:
            args[index] = constant_value(model, args[index]).item()
        target, original_args, original = node.target, node.args, node.value
        node.target = overload
        node.args = tuple(args)
        propagate_shape(node, model)
        if (
            node.value.dtype == original.dtype
            and node.value.shape == original.shape
        ):
            return True
        node.target = target
        node.args = original_args
        set_node_value(node, original)
        return False

    def shifted_index_vector(node):
        """``(vector, shift)`` when ``node`` adds ``shift``, a single
        element that is not a constant, to constant index vector
        ``vector`` (either side, ``alpha`` scaling the second); else
        ``None``."""
        if node.target not in _ADDS or len(node.args) != 2:
            return None
        for vector, shift in (node.args, reversed(node.args)):
            if (
                _index_vector(model, vector) is not None
                and isinstance(shift, Node)
                and shift.op != "get_attr"
                and _single_element(shift)
            ):
                return vector, shift
        return None

    def write_shifted_vector(node, vector, shift):
        """Replace ``node``, the add of ``shift`` to index vector
        ``vector`` (``shifted_index_vector``), with the ``arange`` the
        control processor writes from ``shift`` read once as a scalar,
        rather than a unit adding the shift to each index.  ``alpha``
        scales the add's second operand, and the vector takes the add's
        result shape.

        Raises:
            NotImplementedError: The ``arange`` does not come out at the
                add's result dtype and shape (a fractional ``alpha``
                stepping a floating-point vector).
        """
        first, step, size = _index_vector(model, vector)
        alpha = node.kwargs.get("alpha", 1)
        result = node.value
        with graph.inserting_before(node):
            new = [
                graph.call_function(aten._local_scalar_dense.default, (shift,))
            ]
            if vector is node.args[1]:
                first, step = first * alpha, step * alpha
            elif alpha != 1:
                new.append(graph.call_function(operator.mul, (new[-1], alpha)))
            start = graph.call_function(operator.add, (new[-1], first))
            end = graph.call_function(operator.add, (start, step * size))
            new += [start, end]
            new.append(
                graph.call_function(
                    aten.arange.start_step,
                    (start, end, step),
                    {"dtype": result.dtype, "device": result.device},
                )
            )
            if result.shape != (size,):
                new.append(
                    graph.call_function(
                        aten.reshape.default, (new[-1], list(result.shape))
                    )
                )
        for added in new:
            propagate_shape(added, model)
        rewritten = new[-1].value
        if rewritten.dtype != result.dtype or rewritten.shape != result.shape:
            raise NotImplementedError(
                f"{node.name}: {shift.name} + an index vector rewritten as an "
                f"arange gives {rewritten.dtype} {tuple(rewritten.shape)}, not "
                f"the add's {result.dtype} {tuple(result.shape)}"
            )
        node.replace_all_uses_with(new[-1])
        graph.erase_node(node)

    inlined = 0
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        shifted = shifted_index_vector(node) if cpu_holds_scalars else None
        if shifted is not None:
            write_shifted_vector(node, *shifted)
        elif node.target in _SCALAR_OVERLOADS and inline_constants(node):
            inlined += 1
    graph.lint()
    graph.eliminate_dead_code()
    model.recompile()
    logger.info(f"[transform] inlined constants into {inlined} ops")
    return model
