"""The outlier CSR's contract: the names its planners and builders share.

A ``quantize_mx_outlier`` kernel (the producer) stores its outliers as a
packed CSR, one block per ``(row block, K slice)``, and a GEMM reading them
(a consumer) gathers a row tile's blocks on chip.  The outlier planner and
the matrix planner (pass 4) declare the buffers below in the kernels' pass
lists; the two CSR builders (pass 5) find them there by these names, and
the bufferizer tags the DRAM table the producer and its consumers share by
the two meta keys.  The consumer's builder and the search's model of its
program both ask ``gather_step`` which steps gather and into which slot.
"""

import math

# The producer's staging tiles for one block, as its pass list names them:
# the values, their column indices and the row pointers.
CSR_DATA_BUFFER = "data"
CSR_INDICES_BUFFER = "indices"
CSR_INDPTR_BUFFER = "indptr"
# The producer's position in its packed stream, which the sweep carries.
STREAM_POSITION = "pos"
# The scratch tile of block positions both ends of a CSR declare:
# ``(*batch, K slices, row blocks)``.
BLOCK_TABLE = "table"
# A consumer's staging tiles a row tile's blocks are gathered into: the
# values and their column indices.
GATHERED_DATA = "csr_data"
GATHERED_INDICES = "csr_indices"

# Stamped on a nest's DRAM base-table alloc: the producer the table belongs
# to, which ``bufferize_graph`` groups the producer's and its consumers'
# allocs by.
BASE_TABLE_TAG = "outlier_base_table"
# Stamped on a producer's results by ``bufferize_graph``: the producer's
# name, which tags the DRAM base table it shares with its consumers.
PRODUCER_META = "outlier_producer"


def _gather_dims(grid, grid_m, grid_k):
    """The grid dims a consumer's gather is reused over (empty when every
    step gathers) and the grid dims that count its staging slot
    (``gather_step``)."""
    inner = tuple(d for d in range(grid_k) if d > grid_m)
    row_steps = math.prod([grid[d] for d in inner])
    if grid[grid_k] == 1 and row_steps > 1:
        return inner, tuple(range(grid_m + 1))
    return (), tuple(range(len(grid)))


def gather_step(index, grid, grid_m, grid_k, slots):
    """Does the step at grid ``index`` gather its row tile's blocks, and
    which of ``slots`` staging slots does it gather into and read?

    A row tile's blocks are the same for every step the sweep nests inside
    its row dim, ahead of the reduction.  A whole-K sweep with such steps
    gathers once per row tile, on the first of them (each of those dims at
    0), and counts its slot by row tiles (the grid dims up to the row dim).
    Any other sweep -- a split reduction, or nothing nested inside the row
    dim -- gathers every step and counts its slot by steps.  The slot is
    the counted dims' mixed-radix index modulo ``slots``, 0 for one.

    Args:
        index: The step's index per grid dim: ints, the builder's
            symbolic ints, or per dim an array of every step's index.
        grid: The kernel's grid.
        grid_m: The grid dim of the rows.
        grid_k: The grid dim of the reduction.
        slots: The staging tiles' slot count.

    Returns:
        ``(gathers, slot)``: ``True`` when every step gathers, else the
        test of ``index`` (a bool, a symbolic bool or an array); and the
        slot.
    """
    reused_over, counted = _gather_dims(grid, grid_m, grid_k)
    ordinal = 0
    for d in counted:
        ordinal = ordinal * grid[d] + index[d]
    slot = ordinal % slots if slots > 1 else 0
    gathers = True
    for d in reused_over:
        first = index[d] == 0
        gathers = first if gathers is True else gathers & first
    return gathers, slot


def gathering_steps(grid, grid_m, grid_k):
    """How many steps of a sweep over ``grid`` gather a row tile's blocks
    (``gather_step``)?"""
    reused_over, _ = _gather_dims(grid, grid_m, grid_k)
    return math.prod(grid) // math.prod([grid[d] for d in reused_over])
