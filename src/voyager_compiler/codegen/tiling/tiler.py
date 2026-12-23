"""The per-compile tile search state and the entry that tiles one kernel.

``Tiler`` holds the backend's runtime model and the run's search state
(``build_tiler``), which op fusion shares across every kernel it tiles;
``search_tiling`` has the backend prepare a kernel and runs the search its
space selects; ``price_tiling`` prices one tiling given to it instead.
"""

from dataclasses import dataclass, field, replace

from voyager_compiler.codegen.tiling.grid_search import (
    grid_lists,
    search_grid_kernel,
)
from voyager_compiler.codegen.tiling.matrix_search import (
    matrix_lists,
    matrix_op_tiling,
)
from voyager_compiler.codegen.tiling.runtime_model import (
    DEFAULT_RUNTIME_TOLERANCE,
    GridSpace,
    MatrixSpace,
    Placement,
    RuntimeModel,
    TileResult,
)
from voyager_compiler.timing import tallied


@dataclass
class Tiler:
    """The runtime model and the run's search state, built once and shared
    by every search op fusion runs.

    Attributes:
        model: The backend's ``RuntimeModel`` (``config.runtime_model``).
        runtime_tolerance: How much slower than the fastest a tiling may be
            and still win on traffic (``pick``), in every search and every
            priced merge; ``None`` when the backend optimizes latency
            alone (``RuntimeModel.bytes_break_ties``).
        cache: Each GEMM / conv search's ``TileResult``, by its
            ``_Search.key``.
        constraints: The ``TileConstraint`` a flash attention pins each of
            its products to, by the product's node: the kernel holds a
            product's operands whole on chip.
    """

    model: RuntimeModel
    runtime_tolerance: float | None
    cache: dict = field(default_factory=dict)
    constraints: dict = field(default_factory=dict)

    @property
    def config(self):
        """The hardware description the model was built from."""
        return self.model.config


def build_tiler(
    config,
    runtime_tolerance=None,
    bool_mask=False,
):
    """A ``Tiler`` for ``config``'s hardware: the runtime model its
    backend describes.

    Args:
        config: The hardware description; ``config.runtime_model`` builds
            its backend's model.
        runtime_tolerance: How much slower than the fastest a tiling may be
            and still win on traffic, as a fraction; ``None`` takes
            ``DEFAULT_RUNTIME_TOLERANCE``.  A backend that optimizes
            latency alone has none.  The model keeps it
            (``RuntimeModel.runtime_tolerance``) for a search it runs itself.
        bool_mask: Store an ``is_causal`` flash attention's mask table as
            int1 codes plus a scale (``RuntimeModel.bool_mask``).
    """
    model = config.runtime_model()
    model.bool_mask = bool_mask
    if not model.bytes_break_ties:
        runtime_tolerance = None
    elif runtime_tolerance is None:
        runtime_tolerance = DEFAULT_RUNTIME_TOLERANCE
    model.runtime_tolerance = runtime_tolerance
    return Tiler(model=model, runtime_tolerance=runtime_tolerance)


def search_tiling(node, tiler, op=None):
    """What is kernel ``node``'s best tiling?

    Has the backend prepare the kernel and runs the search its space
    selects: the matrix search for a ``MatrixSpace``, the grid enumeration
    for a ``GridSpace``.  The winner carries the pass list its placement
    lays out, the one the search priced (``OpModel.passes``).  Nothing is
    stamped on ``node``.

    Args:
        node: A kernel: a bare compute op, or a merged group's
            ``call_module``.
        tiler: The ``Tiler``.
        op: The kernel's ``OpModel`` when the caller prepared it, so it can
            read why no tiling fits (``OpModel.refused``); ``None`` has the
            backend prepare it here.

    Returns:
        The winning ``TileResult``; ``None`` when no tiling fits.

    Raises:
        CannotFuse: ``node`` is a group with no pass list.
        NotImplementedError: The backend has no lowering of ``node``'s
            kind of kernel at all.
    """
    if op is None:
        op = tiler.model.prepare(node)
    if op.solve is not None:
        with tallied("tile search", node.name):
            return op.solve(tiler)
    if isinstance(op.space, MatrixSpace):
        with tallied("tile search", f"matrix {node.name}"):
            result = matrix_op_tiling(node, op, tiler)
    elif isinstance(op.space, GridSpace):
        with tallied("tile search", f"grid {node.name}"):
            result = search_grid_kernel(op, tiler.runtime_tolerance)
    else:
        raise TypeError(f"{node.name}: no search for space {op.space}")
    if result is None:
        return None
    if result.cost is None:
        # An unranked search prices only its winner.
        result = replace(result, cost=op.cost(result.tiling, result.placement))
    return replace(
        result,
        passes=op.passes(result.tiling, result.placement),
        grid=tuple(op.grid(result.tiling)),
    )


def price_tiling(node, tiler, tiling):
    """What ``TileResult`` would kernel ``node`` take had its search picked
    ``tiling``?  The tiling laid out as the cheapest placement the
    backend's ``fit`` gives it, priced exactly, with its pass list and
    grid; ``None`` when it does not fit: the kernel's search does not list
    it (``matrix_lists``, ``grid_lists``: its tiles do not cover the
    kernel, say), or ``fit`` places it nowhere.

    Raises:
        CannotFuse: ``node`` is a group with no pass list, or ``tiling``
            gives it none.
    """
    op = tiler.model.prepare(node)
    if op.solve is not None:
        return op.solve(tiler, tiling)
    listed = (
        matrix_lists(node, op, tiler, tiling)
        if isinstance(op.space, MatrixSpace)
        else grid_lists(op, tiling)
    )
    if not listed:
        return None
    fitted = op.fit(tiling)
    if fitted is None:
        return None
    placements = (fitted,) if isinstance(fitted, Placement) else fitted
    if not placements:
        return None
    cost, placement = min(
        ((op.cost(tiling, p), p) for p in placements),
        key=lambda pair: pair[0].latency,
    )
    return TileResult(
        tiling,
        placement,
        cost,
        passes=op.passes(tiling, placement),
        grid=tuple(op.grid(tiling)),
    )
