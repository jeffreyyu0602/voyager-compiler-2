"""What the planner says of a single op of a graph that ``transform()`` is still
rewriting.

It is asked about the op and the few around it that have a say, not about the
whole graph, which may still hold ops that no compiled program has.
"""

from voyager_compiler import _native
from voyager_compiler.codegen.ir.single_op import is_on_list, with_neighbours
from voyager_compiler.codegen.node_info import (
    get_dtype_width,
    is_scalar_work,
    produces_tensor,
)
from voyager_compiler.backend.hooks import (
    DEFAULT_LATENCY_WEIGHT,
    HOST_UNIT,
    OpUnit,
)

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


def least_outputs(op, config):
    """The fewest outputs, in blocks as wide as the array, that matrix op
    ``op`` needs to sum over several steps.

    Args:
        op: The node.
        config: The ``AcceleratorConfig``.
    """
    return _planner_of(with_neighbours(op), config).least_outputs(op.name)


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
