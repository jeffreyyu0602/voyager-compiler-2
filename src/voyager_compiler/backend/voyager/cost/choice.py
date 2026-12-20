"""A kernel planned two ways: each tiling laid out and priced under both
pass lists, the faster kept.

A matrix kernel holding a head split behind its matrix op has two ways to
do it: the matrix op's writer stores its pass's value split into heads, or
a later vector pass reads the value permuted
(``MatrixPlanner.writer_splits``).  Neither is faster on every tiling: the
writer's split saves a pass, but puts the vector unit on the matrix pass,
which a vector pass of the step before could otherwise run beside.  Both
lists move the same DRAM bytes, so latency alone decides.

A vector or pool kernel holding a cat has two ways to join it
(``VoyagerModel.prepare``): the ops behind the cat run once per piece
(``split_at_cat``), or the pieces land in their windows of one buffer that
the ops read whole.  The split runs more passes, the join needs a tile
holding the whole joined dim.  Its grid search takes one placement per
tiling, the faster one's.

A kernel whose vector passes write over the value they read has two ways to
run them (``Planner.staged``): each such pass writes a second tile, which
keeps the pass at its lane rate, or the tile it reads, at half that rate
but without the second tile, so a larger tiling may fit.
"""

import math
from collections import Counter
from dataclasses import dataclass

from voyager_compiler.codegen.tiling import (
    CannotFuse,
    GridSpace,
    OpModel,
    Placement,
    ScratchSpec,
    kernel_buffers,
)


@dataclass(frozen=True)
class ChosenPlacement(Placement):
    """A placement of one of a ``PassListChoice``'s pass lists.

    Attributes:
        model: The index, in ``PassListChoice.models``, of the model whose
            pass list it lays out.
    """

    model: int = 0


class PassListChoice(OpModel):
    """A kernel's op models, one per pass list of each tiling, all over one
    space: ``fit`` offers each model's placements of a tiling and the
    search keeps the fastest (``matrix_search._cheapest``); in a grid space,
    whose search takes one placement per tiling, ``fit`` keeps the fastest
    itself, the first model's on a tie.

    Attributes:
        models: The op models; the first's planner is ``make_passes``, and
            they share its space, key, grid limits, constraint and batch
            splits.
        quiet: How many of the last models are lists writing in place
            what the first stages: asked only on a tiling whose first list
            stages a pass, they leave their refusals out of ``refused`` and
            their bounds out of ``bound``.
    """

    def __init__(self, models, quiet=0):
        first = models[0]
        self.models = tuple(models)
        self.quiet = quiet
        self.space = first.space
        self.key = first.key
        self.make_passes = first.make_passes
        self.limits = first.limits
        self.constraint = first.constraint
        self.batch_splits = first.batch_splits
        self._refused = Counter()
        self._not_built = set()

    @property
    def refused(self):
        """The models' refusals and the choice's own, summed, but the
        ``quiet`` models'; ``None`` before the first."""
        total = Counter(self._refused)
        for model in self._heard():
            total.update(model.refused or {})
        return total or None

    @refused.setter
    def refused(self, counts):
        # A search's cached refusals replace every count kept so far.
        self._refused = Counter(counts or {})
        for model in self.models:
            model.refused = None

    @property
    def not_built(self):
        """The limits of ``refused`` that name a kernel the compiler does
        not build yet, the models' and the choice's own; ``None`` before
        the first."""
        found = set(self._not_built)
        for model in self._heard():
            found |= model.not_built or set()
        return found or None

    def _heard(self):
        """The models whose refusals ``refused`` counts."""
        return self.models[: len(self.models) - self.quiet]

    def refuse(self, limit, not_built=False):
        self._refused[limit] += 1
        if not_built:
            self._not_built.add(limit)
        return None

    def bound(self, tiling):
        """The lower of the models' bounds, but the ``quiet`` ones', which
        load, store and run their passes no faster; ``None`` when no model
        has a pass list for ``tiling``.

        Raises:
            RuntimeError: Two pass lists move different DRAM bytes, which
                they cannot: they load and store the same tiles.
        """
        bounds = [
            b for m in self._heard() if (b := m.bound(tiling)) is not None
        ]
        if not bounds:
            return None
        if len({b.dram_bytes for b in bounds}) > 1:
            raise RuntimeError(
                f"{self.make_passes.kernel.node.name}: its pass lists move "
                f"different DRAM bytes: {[b.dram_bytes for b in bounds]}"
            )
        return min(bounds, key=lambda b: b.latency)

    def _active(self, tiling):
        if self.quiet and not self._stages(tiling):
            return self._heard()
        return self.models

    def prefit_pruner(self, tiling):
        # Staging is a property of the pair's pass list. Every active
        # variant must certify both the fit and the price, even a quiet one.
        checks = []
        for model in self._active(tiling):
            check = model.prefit_pruner(tiling)
            if check is None:
                return None
            checks.append(check)
        return lambda mapping, bound: all(
            check(mapping, bound) for check in checks
        )

    def fit(self, tiling):
        """Each model's placements of ``tiling``, as ``ChosenPlacement``s;
        in a grid space only the fastest.  ``None`` when none fits.  The
        ``quiet`` models are asked only when the first model's list stages
        a pass (``ScratchSpec.staging_of``): on any other tiling the list
        writing in place is that list."""
        chosen = []
        for index, model in enumerate(self._active(tiling)):
            fitted = model.fit(tiling)
            if fitted is None:
                continue
            placements = (fitted,) if isinstance(fitted, Placement) else fitted
            for placement in placements:
                chosen.append(
                    ChosenPlacement(
                        placement.groups, placement.slots, placement.tier, index
                    )
                )
        if not chosen:
            return None
        if isinstance(self.space, GridSpace):
            return self._fastest(tiling, chosen)
        return chosen[0] if len(chosen) == 1 else tuple(chosen)

    def _stages(self, tiling):
        """Whether the first model's list of ``tiling`` holds a stage
        buffer; ``False`` when it has none."""
        try:
            passes = self.make_passes(tiling)
        except CannotFuse:
            return False
        return any(
            isinstance(spec, ScratchSpec) and spec.staging_of is not None
            for spec in kernel_buffers(passes)
        )

    def _fastest(self, tiling, placements):
        """Of ``placements``, the one priced fastest under ``tiling``, the
        earliest on a tie; a placement no model prices is left out, and
        the first is kept when none is priced."""
        fastest, latency = placements[0], math.inf
        for placement in placements:
            cost = self.models[placement.model].price(tiling, placement)
            if cost is not None and cost.latency < latency:
                fastest, latency = placement, cost.latency
        return fastest

    def cost(self, tiling, placement, bound=math.inf):
        return self.models[placement.model].cost(tiling, placement, bound)

    def passes(self, tiling, placement):
        return self.models[placement.model].make_passes(tiling)
