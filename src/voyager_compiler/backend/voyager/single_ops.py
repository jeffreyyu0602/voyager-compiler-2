"""What the planner says of a single op of a graph that ``transform()`` is still
rewriting.

It is asked about the op and the few around it that have a say, not about the
whole graph, which may still hold ops that no compiled program has.
"""

from types import SimpleNamespace

import torch
from torch.fx import Graph
from torch.nn.modules.utils import _pair

from voyager_compiler import _native
from voyager_compiler.codegen.ir.single_op import is_on_list, with_neighbours
from voyager_compiler.codegen.node_info import (
    MATRIX_OPS,
    get_dtype_width,
    is_scalar_work,
    produces_tensor,
)
from voyager_compiler.ops import is_gemm_op
from voyager_compiler.backend.hooks import (
    DEFAULT_LATENCY_WEIGHT,
    HOST_UNIT,
    OpUnit,
)
from voyager_compiler.shape_prop import get_arg_value

from .ops import CONV2D

VECTOR_UNIT = "vector"
MATRIX_VECTOR_UNIT = "matrix_vector"


def unit_of(op, config):
    """Which unit computes ``op``, as it stands in its graph.

    Args:
        op: The node.
        config: The ``AcceleratorConfig``.

    Returns:
        Its ``OpUnit``.
    """
    if is_scalar_work(op):
        reason = f"{op.name} is scalar work: no unit computes one element"
        return OpUnit(HOST_UNIT, reason, scalar_work=True)
    if op.op != "call_function" or not produces_tensor(op):
        return OpUnit(HOST_UNIT)
    unit = None
    if is_on_list(op.target):
        unit = _planner_of(with_neighbours(op), config).unit_of(op.name)
    if unit is None:
        return OpUnit(HOST_UNIT, f"no unit computes {op.name}")
    return OpUnit(unit)


def may_part(op, reader, config):
    """Whether something may stand between ``op`` and ``reader``
    (``Backend.may_part``): not if ``op`` is a matrix op whose result the vector
    unit reads only as it comes from the matrix unit.

    Args:
        op: The node.
        reader: One that reads its result; which one makes no difference.
        config: The ``AcceleratorConfig``.
    """
    dtype = op.meta.get("dtype")
    is_matrix_op = is_gemm_op(op) or op.target in MATRIX_OPS
    if not is_matrix_op or dtype is None:
        return True
    return _native.voyager_fetches(config, dtype)


def least_outputs(op, config):
    """The fewest outputs, in blocks as wide as the array, that matrix op
    ``op`` needs to sum over several steps.

    Args:
        op: The node.
        config: The ``AcceleratorConfig``.
    """
    return _planner_of(with_neighbours(op), config).least_outputs(op.name)


def has_plan_alone(op, config):
    """Whether the planner has a plan for ``op`` as a kernel of its own.

    Args:
        op: The node.
        config: The ``AcceleratorConfig``.
    """
    return _planner_of(with_neighbours(op), config).has_plan_alone(op.name)


def waits_for_stores_alone(op, config):
    """Whether ``op``, as a kernel of its own, waits in each step for the store
    of the step before: its tile of the result is one row, and the scratchpad
    has room for one such tile.

    Args:
        op: The node, which a unit computes.
        config: The ``AcceleratorConfig``.

    Returns:
        That, or ``None`` when it has no plan as a kernel of its own.
    """
    model = with_neighbours(op)
    return _planner_of(model, config).waits_for_stores_alone(op.name)


def price(model, config):
    """What the kernels of a small program cost, in bytes of DRAM traffic, with
    each cycle worth those that the DRAM moves in it.

    Args:
        model: A graph module, its values propagated, with the ops of the
            units (``write_unit_ops``).
        config: The ``AcceleratorConfig``.

    Returns:
        The price.
    """
    fused = _planner_of(model, config).fuse(True, {}, None, [])
    costs = [cost for _, cost in fused.kernels]
    bytes_a_cycle = config.dram_bandwidth / config.frequency
    return sum(cycles * bytes_a_cycle + moved for cycles, moved in costs)


def recorded_shape(node):
    """The shape of a node's value, as the export or a pass behind it has it."""
    return tuple(getattr(node, "value", node.meta.get("val")).shape)


def conv_windows(conv):
    """How conv2d ``conv`` steps over its images: their size, the window's, the
    stride, the padding and the dilation, each of the rows and the columns."""
    sizes = (list(recorded_shape(node)[2:]) for node in conv.args[:2])
    steps = (
        list(_pair(get_arg_value(conv, place, name, default)))
        for place, name, default in (
            (3, "stride", 1),
            (4, "padding", 0),
            (5, "dilation", 1),
        )
    )
    return (*sizes, *steps)


def has_conv_plan(conv, config, channels, dtypes):
    """Whether the array has a plan for a conv, asked of the op that the layout
    pass will write.

    Args:
        conv: The conv2d, its shapes known.
        config: The ``AcceleratorConfig``.
        channels: The input and output channels it has by then.
        dtypes: The dtypes in which its input, weight and result are stored.

    Returns:
        That.
    """
    batch, _, *sides = recorded_shape(conv.args[0])
    *_, height, width = recorded_shape(conv)
    kernel = recorded_shape(conv.args[1])[2:]
    inputs, outputs = channels
    stride = get_arg_value(conv, 3, "stride", [1, 1])
    padding = get_arg_value(conv, 4, "padding", [0, 0])

    graph = Graph()
    image, weight = graph.placeholder("image"), graph.placeholder("weight")
    laid_out = graph.call_function(
        CONV2D, (image, weight, None, stride, padding)
    )
    graph.output(laid_out)
    shapes = (
        (batch, *sides, inputs),
        (*kernel, inputs, outputs),
        (batch, height, width, outputs),
    )
    for node, shape, dtype in zip((image, weight, laid_out), shapes, dtypes):
        node.value = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        node.meta["dtype"] = dtype
    planner = _planner_of(SimpleNamespace(graph=graph, meta={}), config)
    return planner.waits_for_stores_alone(laid_out.name) is not None


def _planner_of(model, config):
    """The planner on a program that holds a ``graph``."""
    module, _, dtypes = _native.import_fx(model)
    return _native.VoyagerProgram(
        module,
        dtypes,
        get_dtype_width,
        config,
        DEFAULT_LATENCY_WEIGHT,
        bool_mask=False,
        contents={},
        outlier_rates={},
        threads=1,
    )
