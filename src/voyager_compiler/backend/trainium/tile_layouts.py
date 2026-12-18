"""How an on-chip buffer is laid out on the partitions: the layouts the
fit decides per buffer (``hardware.place``, ``KernelPlan.layouts``), the
builders stamp on each buffer's alloc and the NKI writer reads.

A buffer is laid out ``ROWS`` -- its leading dims flattened into rows, row
``r`` on partition ``r % 128`` -- unless the fit decides otherwise:
``Replicated`` for a tile an instruction reads beside tiles of more rows,
``Spread`` for the tiles of a kernel cut across the partitions, ``Split``
for a tile holding its channels, or a block of columns, on the free axis.
"""

from dataclasses import dataclass

ROWS = "rows"
REPLICATED = "replicated"


@dataclass(frozen=True)
class Spread:
    """A tile's elements, in row-major order, cut evenly across ``parts``
    partitions: partition ``p`` holds the ``p``-th run of ``size // parts``
    of them."""

    parts: int


@dataclass(frozen=True)
class Replicated:
    """``REPLICATED`` for a tile of several rows: its rows copied onto the
    first ``parts`` partitions, row ``p % rows`` onto partition ``p`` --
    the partitions of the tiles of more rows reading it."""

    parts: int


@dataclass(frozen=True)
class Split:
    """A tile's first ``lead`` dims flattened into rows, row ``r`` on
    partition ``r % 128``, and its other dims flattened into its columns:
    ``ROWS`` with ``lead`` its rank less one.  A conv's feature maps
    (``[batch, channels, rows, columns]``, ``lead`` 2) and weight
    (``[in, kH, kW, out]``, ``lead`` 1) hold their channels so."""

    lead: int
