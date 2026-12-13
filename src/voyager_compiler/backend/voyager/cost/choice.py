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
"""

import math
from collections import Counter
from dataclasses import dataclass

from voyager_compiler.codegen.tiling import GridSpace, OpModel, Placement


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
            they share its space, key, grid limits and constraint.
    """

    def __init__(self, models):
        first = models[0]
        self.models = tuple(models)
        self.space = first.space
        self.key = first.key
        self.make_passes = first.make_passes
        self.limits = first.limits
        self.constraint = first.constraint
        self._refused = Counter()

    @property
    def refused(self):
        """The models' refusals and the choice's own, summed; ``None``
        before the first."""
        total = Counter(self._refused)
        for model in self.models:
            total.update(model.refused or {})
        return total or None

    @refused.setter
    def refused(self, counts):
        # A search's cached refusals replace every count kept so far.
        self._refused = Counter(counts or {})
        for model in self.models:
            model.refused = None

    def refuse(self, limit):
        self._refused[limit] += 1
        return None

    def bound(self, tiling):
        """The lower of the models' bounds; ``None`` when no model has a
        pass list for ``tiling``.

        Raises:
            RuntimeError: Two pass lists move different DRAM bytes, which
                they cannot: they load and store the same tiles.
        """
        bounds = [b for m in self.models if (b := m.bound(tiling)) is not None]
        if not bounds:
            return None
        if len({b.dram_bytes for b in bounds}) > 1:
            raise RuntimeError(
                f"{self.make_passes.kernel.node.name}: its pass lists move "
                f"different DRAM bytes: {[b.dram_bytes for b in bounds]}"
            )
        return min(bounds, key=lambda b: b.latency)

    def fit(self, tiling):
        """Each model's placements of ``tiling``, as ``ChosenPlacement``s;
        in a grid space only the fastest.  ``None`` when none fits."""
        chosen = []
        for index, model in enumerate(self.models):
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
