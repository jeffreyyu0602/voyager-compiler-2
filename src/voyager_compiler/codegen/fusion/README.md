# Kernel fusion: which ops share a kernel

`fuse_kernels` (`kernel_fusion.py`) decides which ops run as one kernel: one
`call_module` with one tile loop. `compile()` runs it first, before the tile
search and the builders. `kernel_table.py` writes what was decided to
`kernels.txt` and `kernels.json`.

## Candidates

Every compute op, and every cast between floating-point dtypes, starts as a
kernel of its own, except a node already stamped with a `tile_result` (a graph
grouped before), which is left as it is. An op that no unit of the target
computes runs on the control CPU and joins no kernel. A flash attention joins
no group either: it is tiled on its own by the attention search.

A candidate is a producer and a kernel that reads it, or two kernels that read
one tensor, possibly through connectors (view, reshape, slice, cat, expand,
`getitem`). Candidates go largest DRAM saving first, counted from shapes and
dtypes: a producer and its reader save the tensor's store and load when
nothing else reads it (its load otherwise), two readers one load. A pointwise
producer that may be copied into its readers is held back from merging into
them until its copy is decided (see Special rules).

A merged group stands where its last member stood. A refused pair is tried
again when one of its kernels changes. After the merges, each cat no kernel
holds is offered to the kernels that read it (`take_host_cats`), and the
merges are tried again. Each branch of a `cond` at the graph's top level is
grouped as a module of its own, by the same rules, so no kernel spans a branch
and its parent.

## Checks

No list of patterns decides a merge, and no pattern is refused by name. A pair
merges when every check passes, in this order; the record names the first
check that fails.

1. **Cycle.** No path leaves the group and comes back.
2. **Stored weight.** A weight that an earlier program of the set already
   stores is not stacked again.
3. **Membership.** The backend's `can_fuse` allows the pair. The group holds
   at most one matrix op; stacked linears count as one. A reduction to
   one value is read by nothing inside the group.
4. **Iteration space.** `normalize_group` accepts the group (see below).
5. **Legal passes.** The backend's `select_instructions` raises no
   `CannotFuse`. On Voyager this includes the 31 sync counters.
6. **Fit.** Some tiling's buffers fit the scratchpad, and the cost model
   can price it: a tiling it cannot price is left out of the search
   ("not priced", counted with the tilings turned down).
7. **Cost**, or **DRAM** when nothing is priced (see Merge rule).

## Fusion Pattern

A kernel is one of the shapes below.

### Pointwise chains and siblings

Pointwise ops merge along a chain (`relu(0.5x + y) * z`), and so do siblings
that read one tensor (`relu(x)`, `x * 0.5`): they share its load. Quantize,
`quantize_mx` and dequantize are ordinary pointwise ops. Operands may
broadcast.

### An anchor with a prologue and an epilogue

The **anchor** is the op that sets a kernel's loops: every other value in the
kernel is tiled to follow the anchor's result. It is the kernel's first matrix
op (GEMM, GEMV, conv), else a leading norm, softmax or pool. A kernel of
pointwise ops only has no anchor, and its widest value sets the loops.

- **Prologue:** pointwise ops on the anchor's operands (quantize and
  `quantize_mx` included), computed again for every tile and priced.
- **Epilogue:** pointwise ops on the anchor's result. After a matrix op, a
  norm or a softmax also joins, with the reduced dim whole in the tile. A
  value the group also returns is an extra output of the kernel.
- **GEMV and 1x1 conv** follow the GEMM rules.
- **A k×k conv** takes an epilogue and no prologue: each output tile would
  read a halo of the prologue's tiles.
- **A norm or softmax** is never a matrix op's prologue.
- **One matrix op per kernel.** Chained GEMMs are two kernels.

### Ops beside a matrix op

An op the matrix op's result does not reach makes a result of its own from the
matrix op's inputs: an activation's amax for delayed scaling, a sibling's
`quantize_mx`. Such ops form chains that share a value (`matrix_op_sides`,
both backends).

- A chain that makes or reads a value following the reduction axis runs
  beside the matrix op on the inputs' tiles, once per tile: on the last
  step along each grid dim its values do not follow. Its results are
  stored on those steps only.
- Any other chain runs with the epilogue, on the result's tiles.
- A chain on the activation of a linear, matmul or GEMV merges, for any K
  and N, and so does one on a weight loaded as it is stored, or on a
  conv's input whose tiles cover each element once (along each dim the
  window equals the stride, undilated, unpadded, and the windows reach
  the input's end: a 1x1 or a patch conv). On Voyager a chain on an
  operand whose load is not a plain tile stays apart (not built): a
  transposed, repeated or interleaved load, or a conv's input whose tiles
  overlap (window wider than stride: the halo), skip elements (narrower,
  dilated) or stop short of its end. Trainium builds a chain on the
  weight; it lowers no conv.

Example: `y = x * 2; return linear(y), y * 3` is one kernel. `y * 3` runs once
per input tile, however many steps the grid takes along N.

### Reductions

- **A row reduction** merges with the pointwise ops around it (`exp(x −
  amax(x))`). The reduced dim is whole in the tile, and every op behind
  the reduction reads the reduced value whole.
- **A reduction to one value** runs in the loop of the group that feeds
  it and is finished on the last step. Nothing in its group reads it.

### Layout ops

A view that only regroups elements is not an op of a kernel: the normalizer
moves it to the kernel's boundary, where it is a view in the parent graph.

- A matrix kernel always takes the transposes and repeats on its operands
  and the multi-head permute of its result (`_take_views`), merged or not.
- A slice read only by a kernel that also reads the value whole is a
  window of that value's tile, which is loaded once. The same holds when
  one op reads an input whole and another reads it tile by tile
  (`PassPlanner._window_reads_of_whole_inputs`).
- A cat is not an op of its own. Its reader's kernel DMA-loads each
  outside piece into its window of one scratchpad buffer; a piece computed
  in the kernel is written straight into its window when that window is
  one dense run, and is otherwise stored and loaded too.
- A view or a cat that no kernel takes stays a host op on DRAM. A cat
  stays out when a tile cuts the joined dim, a piece is a slice inside the
  kernel, the reader is a k×k conv or an attention, or no tiling fits.

## Special rules

- **Copying a pointwise producer into its readers.** A pointwise value
  with 2 to `MAX_COPY_READERS` = 4 readers and at most `MAX_COPIED_OPS` =
  30 ops may be copied into each reader, so it never goes to DRAM. While
  its copy is undecided it merges into none of its readers; every other
  merge runs as usual. The copy is tried only when no merge is left. Each
  reader with its copy must pass the checks, and the merge rule is applied
  once to all of them against the producer and the readers apart; one
  failure drops every copy and frees the producer to merge into one
  reader. A reduction is never copied.
- **A copy behind views.** A pointwise op commutes with a permute, a view
  or reshape, a slice and an expand, so a reader's copy is placed behind
  them: `exp(s.t())` with `s = x * 0.5` becomes `exp(x.t() * 0.5)`. No copy
  goes behind a `cat`, an `as_strided` or a `getitem`, and a
  `quantized_ops` op is not copied behind a view (it reads block scales
  and codebooks by position).
- **Sibling stacking.** Linears that read one activation the same way,
  with one weight dtype, scale dtype and codebook, become one GEMM over
  stacked weights, on a backend with an `interleave_block` (Voyager). When
  their results combine elementwise (gate and up), the weights interleave
  in blocks of the backend's block, rounded to whole scale blocks;
  otherwise they stack one after another (q, k, v). Linears on two units
  never stack. The stack is judged by the merge rule as a trial, and the
  graph is rewritten only when it passes.
- **Integer accumulation.** A GEMM that accumulates in an integer dtype
  (INT8's int24) is merged with its dequantize before any other merge,
  without pricing: the hardware cannot write that integer to memory. A
  compile where the two cannot merge raises `NotImplementedError`.
- **`quantize_mx`.** A tile holds whole blocks: one scale per block.
- **`quantize_mx_outlier`.** It never joins a matrix op, and it ends its
  group. Its CSR is cut once, to the tiles of the first GEMM that consumes
  it; later consumers are pinned to those tiles.
- **Pools.** A pool is a later pass on a tile that holds every tap its
  windows read. A pool whose windows cross a cut tile stays apart. On
  Trainium a pool joins no group.
- **Attention.** Eager `QKᵀ` with its scale, mask and softmax is one group
  and `PV` another. A flash attention joins no group.
- **Cache writes.** A `copy_` or `index_copy_` into model state is a host
  store and joins no group. The ops around it merge by the ordinary rules.

## How Inductor does it

The design started from Inductor (`torch/_inductor`, torch 2.13.0), which
groups in two stages. During lowering, a pointwise value that is not given a
buffer is pasted into every op that reads it, so a pointwise chain is one node
before any fusion runs. A value gets a buffer when it is a reduction, when an
extern kernel such as `mm` or a graph output needs one, or when it has several
readers and is large (more than 4 reads or 30 ops).

The scheduler then merges pairs of nodes that touch a common buffer, a
producer with its reader or two readers, most shared bytes first. A pair is
legal when it makes no cycle and the reader's index expressions match the
producer's writes; views are only index rewrites. A matmul template takes a
pointwise prologue that nothing else reads and an epilogue with no reduction.
By default nothing is priced; `benchmark_fusion` compiles both versions and
keeps the faster.

Ours keeps the candidates, the prologue and epilogue shapes, the copy limits
and the two modes. It differs where the hardware does: a tile loop replaces
the index match, so a norm, a softmax, a pool or a full reduction may share
the matrix op's kernel; sibling linears stack; a merge is priced analytically,
so pricing is on by default and replaces Inductor's fixed limits (64 nodes per
kernel, a prologue reading at most 1.1x what it writes).

## One loop per kernel: the normalizer and the loop axes

A kernel runs as one loop over tiles. Each step of a kernel must know which
part of every tensor it holds. If two ops disagree about how one tensor is
cut, the tensor has no single tile, and the kernel must make it twice. Two
stages decide that loop and which part of every tensor each step of it holds:

1. **The normalizer** (`normalize_group`, `codegen/iteration_space.py`)
   runs when fusion merges a group. It picks the group's iteration shape,
   checks that every value of the group fits it, and rewrites the group so
   they do. A group it refuses stays unmerged.
2. **The axes** (`assign_axes`, `codegen/tiling/loop_space.py`) run when a
   backend plans a kernel. They say which loop axis each dim of each
   tensor follows. A tensor's tile at any step then follows by arithmetic.

### The iteration shape (the normalizer)

The iteration shape is the shape of the group's one loop nest. With an anchor
it is the anchor's result shape: `[240, 3072]` for a linear of 240 rows and
3072 output features. Without an anchor it is the shape of the widest value
the group ends in (`loop_anchor`): a result, or the input of a reduction, so
`relu(x).sum(-1)` over `x [8, 16]` iterates over `[8, 16]`.

The normalizer then checks the group and rewrites it:

1. **Track where every element comes from.** Each input carries an
   address map (`AddressMap`) through the group: for each position of a
   value, which element of the input it holds. A permute reorders the
   map, an expand repeats it, and a view or reshape regroups it.
2. **Check the maps.** Every input must reach its ops as a row-major
   broadcast of the iteration shape. A value a matrix op's result does
   not reach is checked at its own shape instead (`[M, K]` for a chain on
   a linear's activation, not the result's `[M, N]`); which of these the
   kernel builds is the planner's call (Ops beside a matrix op).
   Everything behind the anchor must read the anchor's result in order,
   once per position. One input must not reach an op through two
   different maps. `relu(x.flatten(1)) * 2` passes: the flatten only
   regroups. `relu(x) + x.t()` is refused: `x` reaches the add through two
   maps.
3. **Rewrite the group so its ops run at the iteration shape.** Views
   that only regroup move out into the parent graph. Reductions, pools,
   slices and cats stay, restated on the new dims. A permute that moves
   elements (a head split) stays, and the store writes it. A cat with a
   single piece computed from the anchor moves out to the parent.

Nothing changes until every check has passed, so a refused group stays
unmerged and leaves the graph as it was.

### Loop axes of every tensor

The loop axes are the dims of the value that sets the iteration shape: the
anchor's result, or with no anchor the widest value the kernel ends in. A
matrix kernel adds the reduction axis K.

`assign_axes` produces, for a kernel:

- **`axes`:** for each value, one entry per dim: the loop axis the dim
  follows, or none when the dim is held whole (every tile holds all of
  it).
- **`whole_axes`:** the loop axes no tiling may cut.
- **Second copies:** a value an op needs under other axes is made again
  (see One tile map per value).

For a linear with 24 heads of 128 features, with loop axes M, N and K:

| Value | Shape | Axes |
|---|---|---|
| `x` | `[240, 3072]` | (M, K) |
| `W` | `[3072, 3072]` | (N, K) |
| `q = linear(x, W)` | `[240, 3072]` | (M, N) |
| `h = q.view(240, 24, 128)` | `[240, 24, 128]` | (M, N, whole) |
| `cos`, in `h * cos.view(240, 1, 128)` | `[240, 128]` | (M, whole) |

Everything about a tile follows from the axes by arithmetic: each
value's tile shape under a tiling (see Tiles), the bytes a step loads and
stores, and the steps a pass runs on (a value that does not follow N is
computed once per (M, K) tile).

**One walk over the kernel's graph gives every value its axes**
(`assign_axes`). It is the same walk for every kernel and both backends:

1. **Start at one value.** The backend's planner gives axes only to the
   value that sets the iteration shape and, in a matrix kernel, to the
   matrix op's operands. An anchor sets the loop wherever it stands in
   the graph: in `z = c + T; a = linear(x) + T`, the linear sets it; `T`
   takes its axes from `a`, and `z` and `c` from `T`.
2. **Take an op and give its values axes.** The walk takes an op that
   reads or makes a value with axes. The op's rule (below) gives axes to
   each of its values that has none: its result, and its operands. From
   an operand that just got axes, the walk continues backward through the
   ops that compute it, down to the kernel inputs. A value that has axes
   keeps them.
3. **Take the best-linked op first.** An op whose every result dim is
   named by a value that has axes goes before an op linked on some dims
   only. A dim no link names is held whole.
4. **Refuse what no link reaches** (`CannotFuse`). Two parts that share
   only a value passed whole stay two kernels: `a * s + 1` and `b * s`
   with a one-element `s`, or two parameters' AdamW updates that share
   the learning rate.

No value takes axes from its position, that is, from how its shape lines
up with the loop's. A `cos [240, 128]` table multiplied into 24 heads of
128 features would, by position, put its 128 on N beside the loop's 3072
and be cut to a 24th of each tile. Through the links (the multiply, then
the view) its rows follow M and its 128 features are held whole.

Each op links by its own rule:

| Op | Rule | Example |
|---|---|---|
| Elementwise op, cast, quantize | Dims of equal size, lined up from the last, share an axis. A dim of 1 has none. | `[240, 24, 128] * [240, 1, 128]`: the result is (M, N, whole) |
| View, reshape | The dim holding the outermost part of a source dim takes its axis. A dim holding an inner part is held whole. | `[240, 3072]` (M, N) to `[240, 24, 128]`: (M, N, whole) |
| Permute | The axes reorder. | `t()` of (M, N): (N, M) |
| Reduction | Kept dims keep their axes. A reduced dim is held whole. | `sum(-1)` reads (M, whole) |
| Slice | Every dim keeps its source's axis, the cut dim too. | `x[:, :128]` of (M, N): (M, N) |
| Cat | Each piece takes the cat's axes. | four `[240, 32]` pieces of a (M, whole) cat: each (M, whole) |
| Norm, softmax, pool | The dims it works across are held whole. | a softmax over the last dim: (M, whole) |

### Tiles

A tile is a share of every value, in proportion (`tile_shape`). A dim of `n`
elements on an axis of extent `E` cut into tiles of `t` holds `n * t / E`
elements, so the axis's tile is a multiple of `E / gcd(n, E)`. In the example
the 24 heads sit on N, of extent 3072: N's tile is a multiple of 128, whole
heads, and a tile of 768 holds 6 of them.

Paths of unrelated widths share a kernel the same way: two siblings that read
slices `[64, 96]` and `[64, 192]` of one input each take their share of the
shared axis.

What a tile must not cut is held whole:

- a norm's or softmax's dims, and a pool's windows;
- a reduced dim, unless a unit of the target carries the reduction across
  tiles (on Voyager: `sum`, `mean` and `amax`);
- a cat's joined dim, and the dim a slice of a computed value cuts;
- an axis a block quantize covers with one block.

### One tile map per value

A value has one set of axes. An op that needs it under other axes gets a
second copy (`KernelGraph.read_again`): a kernel input is loaded again into a
buffer of its own, and a computed value is computed again.

```
r = (x * x).mean(-1, keepdim=True)   # reads whole rows of x: (M, whole)
y = linear(x * r, W)                 # reads x along K: (M, K)
```

`x` is loaded twice, in whole rows for the mean and in tiles of K for the
linear. A value computed from the matrix op's result is never made again,
since that would compute the matrix op twice: such a kernel is refused.

## Merge rule

A merged group is compared with the two sides of its last merge, the kernels a
refusal leaves. The DRAM copies a stack causes are charged to the group.

One rule decides, the tile search's `pick`, with the one
`--runtime_tolerance`: the merge stands when `pick` chooses the group over its
two sides. Latencies within the tolerance of the fastest count as equal,
because the cost model is no more accurate than that; among equals the fewest
DRAM bytes win, and on equal bytes the faster:

- merged slower than apart by more than the tolerance: refused;
- within the tolerance either way: merged when it moves fewer DRAM bytes,
  or the same bytes no slower;
- merged faster by more than the tolerance: merged.

The group's original kernels cannot come back once an earlier merge stood, so
they are no option. They cap the latency instead: a group slower than its
original kernels by more than the tolerance is refused, so a chain of merges
never adds up one tolerance each. A version one of whose kernels fits no
tiling is left out.

Trainium optimizes latency alone: a merge stands when the group is no slower
than its two sides and no slower than its original kernels.

There are two modes:

- **Default (`--benchmark_fusion`).** Every merge is searched and priced
  as it is tried, and kept by the rule above. An op that could join
  several kernels joins the one `pick` chooses; the record lists each
  option not chosen as a "cost" refusal, with its cycles and DRAM bytes
  beside the chosen one's.
- **`--no-benchmark_fusion`.** Nothing is priced, for tests. A merge, a
  stack or a copy into readers stands when its checks pass, the merged
  kernel has a tiling, and that tiling moves no more DRAM bytes than the
  kernels apart. Candidates go largest DRAM saving first. Only the merges
  tried and the final kernels are searched.

## Replayed decisions (`--replay_decisions`, `replay.py`)

`--replay_decisions <json>` makes fusion take another compile's kernels
instead of choosing its own. The file (`"version": 1`) lists, per program,
each kernel's members and tiling. A member is named by its module scope, its
op and its place among the ops of that scope and op before grouping; a tiling
is a matrix `MappingPoint` or a `GridTiling`. Right after the
integer-accumulation merges, each recorded kernel's members are merged through
the checks every merge passes, and its tiling is pinned (priced as
`price_tiling` does: the cheapest placement `fit` gives). The search then
decides only the ops no recorded kernel took, and pinned kernels take no
further merge. A recorded kernel that cannot be taken (a member the graph does
not hold, a refused merge, a tiling that does not fit, an attention tiling)
leaves its ops to the search. The compile prints
`[replay] kernels=<recorded> replayed=<n> fallback=<m>`, then per recorded
kernel `[replay] <anchor>: replayed` or
`[replay] <anchor>: fell back: <reason>`, and writes the same under `"replay"`
in `kernels.json`.
