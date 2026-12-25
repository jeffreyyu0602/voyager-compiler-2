# Kernel fusion: which ops share a kernel

`fuse_kernels` (`kernel_fusion.py`) decides which ops run as one kernel: one
`call_module` with one tile loop. `compile()` runs it first, before the tile
search and the builders. `kernel_table.py` writes what was decided to
`kernels.txt` and `kernels.json`.

## Candidates

Every compute op, and every cast between floating-point dtypes, starts as a
kernel of its own, except a node already stamped with a `tile_result` (a graph
grouped before), which is left as it is. An op that no unit of the target
computes runs on the control CPU and joins no kernel. A flash attention joins no
group either: its kernel holds only the data moves its loads take (Layout ops),
and it is tiled by the attention search.

A candidate is a producer and a kernel that reads it, or two kernels that read
one tensor, possibly through connectors (view, reshape, slice, cat, expand,
`getitem`, and the data moves a reader's load does). Candidates go largest DRAM
saving first, counted from shapes and dtypes: a producer and its reader save the
reader's load (the slices it reads, or the whole tensor) and, when nothing else
reads it, the tensor's store; two readers save one load. A producer and every
kernel that reads one of its values, when there are several and nothing else
reads it, is one more candidate when each reader pairs with the producer: no
pair of them saves the value's store, this merge does, and it saves the store
and each reader's load. A pointwise producer that may be copied into its readers
has that copy priced as one more option beside the merges (see Special rules).

A merged group stands where its last member stood. A refused candidate is tried
again when one of its kernels changes. After the merges, each cat no kernel
holds is offered to the kernels that read it, then to the kernel that computes
all its pieces (`take_host_cats`), and the merges are tried again. Each chain of
permutes no kernel holds is offered to the store of the kernel that computes its
value (`take_stored_moves`), once the loads have taken their moves and again
after the merges and the cat round. Last, a kernel whose value is read outside
only through alike slices that loads took stores only that window
(`store_loaded_windows`): decided after the merges, so a merge is priced on the
whole value. Each branch of a `cond` at the graph's top
level is grouped as a module of its own, by the same rules, so no kernel spans a
branch and its parent.

## Checks

No list of patterns decides a merge, and no pattern is refused by name. A
candidate merges when every check passes, in this order; the record names the
first check that fails. A candidate of several kernels merges its first kernel
with the others one at a time through these checks.

1. **Cycle.** No path leaves the group and comes back. When one does, the views
   of a value neither side computes (a stored repeat both read) stay outside,
   each side reading them as it did apart, and the check runs again.
2. **Stored weight.** A weight that an earlier program of the set already stores
   is not stacked again. Linears whose weights are windows of a stack an earlier
   program stores stack when the windows form one run of it in the new stack's
   order (a decode's gate and up after the prefill stacked them): the new stack
   reads that run.
3. **Membership.** The backend's `can_fuse` allows the pair. The group holds at
   most one matrix op; stacked linears count as one. A reduction to one value is
   read by nothing inside the group.
4. **Iteration space.** `normalize_group` accepts the group (see below).
5. **Legal passes.** The backend's `select_instructions` raises no `CannotFuse`.
   On Voyager this includes the 31 sync counters.
6. **Fit.** Some tiling's buffers fit the scratchpad, and the cost model can
   price it: a tiling it cannot price is left out of the search ("not priced",
   counted with the tilings turned down).
7. **Cost**, or **DRAM** when nothing is priced (see Merge rule).

## Fusion Pattern

A kernel is one of the shapes below.

### Pointwise chains and siblings

Pointwise ops merge along a chain (`relu(0.5x + y) * z`), and so do siblings
that read one tensor (`relu(x)`, `x * 0.5`): they share its load. A view one
kernel holds is that kernel's result, so the kernels reading it are siblings
too. Siblings that read disjoint slices of a tensor share no load and are no
pair. Quantize, `quantize_mx` and dequantize are ordinary pointwise ops.
Operands may broadcast.

### An anchor with a prologue and an epilogue

The **anchor** is the op that sets a kernel's loops: every other value in the
kernel is tiled to follow the anchor's result. It is the kernel's first matrix
op (GEMM, GEMV, conv), else a leading norm, softmax or pool. A kernel of
pointwise ops only has no anchor, and its widest value sets the loops.

- **Prologue:** pointwise ops on the anchor's operands (quantize and
  `quantize_mx` included), computed again for every tile and priced. A
  prologue value the kernel returns is stored once per tile of it: when an
  outer loop comes back to that tile (the output features' loop, for a
  quantized activation), only the last visit stores it.
- **Epilogue:** pointwise ops on the anchor's result. After a matrix op, a norm
  or a softmax also joins, with the reduced dim whole in the tile. A value the
  group also returns is an extra output of the kernel.
- **GEMV and 1x1 conv** follow the GEMM rules.
- **A k×k conv** takes an epilogue and no prologue: each output tile would read
  a halo of the prologue's tiles.
- **A norm or softmax** is never a matrix op's prologue.
- **One matrix op per kernel.** Chained GEMMs are two kernels.

### Ops beside a matrix op

An op the matrix op's result does not reach makes a result of its own from the
matrix op's inputs: an activation's amax for delayed scaling, a sibling's
`quantize_mx`. Such ops form chains that share a value (`matrix_op_sides`, both
backends).

- A chain that makes or reads a value following the reduction axis runs beside
  the matrix op on the inputs' tiles, once per tile: on the last step along each
  grid dim its values do not follow. Its results are stored on those steps only.
- Any other chain runs with the epilogue, on the result's tiles.
- A chain on the activation of a linear, matmul or GEMV merges, for any K and N,
  and so does one on a weight loaded as it is stored, or on a conv's input whose
  tiles cover each element once (along each dim the window equals the stride,
  undilated, unpadded, and the windows reach the input's end: a 1x1 or a patch
  conv). On Voyager a chain on an operand whose load is not a plain tile stays
  apart (not built): a transposed or repeated load, or a conv's input whose
  tiles overlap (window wider than stride: the halo), skip elements (narrower,
  dilated) or stop short of its end. Trainium builds a chain on the weight; it
  lowers no conv.

Example: `y = x * 2; return linear(y), y * 3` is one kernel. `y * 3` runs once
per input tile, however many steps the grid takes along N.

### Reductions

- **A row reduction** merges with the pointwise ops around it
  (`exp(x − amax(x))`). The reduced dim is whole in the tile, and every op
  behind the reduction reads the reduced value whole. An input read both
  inside the reduction and by ops behind it is loaded once, each reading it
  at its own index (`s + (s[..., None] * k).sum(-2)`).
- **A reduction to one value** runs in the loop of the group that feeds it and
  is finished on the last step. Nothing in its group reads it.

### Layout ops

A view that only regroups elements is not an op of a kernel: the normalizer
moves it to the kernel's boundary, where it is a view in the parent graph. A
data move is a slice (a step per dim included), a permute that moves elements or
a constant pad (`is_data_move`). A piece of a `chunk` or a `split` is the slice
it is (`slice_split_pieces`, in `transform()`). A per-tensor dequantize that
only a split into equal pieces reads is taken onto each piece, so the pieces
may stack; any other dequantize stays whole.

**Loads**

- **A kernel's load does the data moves on the value it loads**, merged or not.
  The kernel takes the longest part of the chain from the value's source to its
  op (moves, views and repeats) that the target's planner has a pass list and a
  fitting tiling with, trying the parts that start at a move or a repeat,
  longest first; the nodes ahead of the part taken stay host ops. The kernel
  keeps what it took only when the merge rule keeps it against the kernel
  without the moves plus their host copies, so a take that slows the kernel
  beyond the tolerance is given back. A take given back on that price is
  offered again to the kernel a merge makes of this one, which prices it anew.
  `relu(x.permute(1, 0, 2).reshape(32, 4096))` is one kernel whose load does the
  permute; `relu(a) + a.t()` is one kernel that loads `a` twice. With
  `pad → GQA repeat → matmul`, where a load cannot do the pad, the matmul still
  reads the repeat by address and only the pad stays a host op.
- **A load reads a repeat by address.** A run of views and broadcasts that only
  repeats one dim (GQA's `unsqueeze → expand → reshape`, a `repeat` of a dim of
  one element) is part of the load: query head `h` reads KV head `h // group`,
  so the moves ahead of the repeat (a head permute, a pad) are loaded once per
  KV head. The tile along a repeated dim is one element; a slice of a
  repeated dim is not built. A pad of a repeated dim of one element (the
  hyper-connection's `x[:, :, None].expand(-1, -1, 4, -1)` padded to the PE
  array) is a load that reads that element with a step of 0, its repeats
  inside the tile, then fills the rest. An `expand` alone stays a broadcast
  the kernel's ops read; a view regrouping its copies (GQA's `reshape`) leaves
  no broadcast, so the run is a load's repeat even with no move around it. Each
  target's GEMM planner reads its operands' repeats from these loads
  (`repeated_loads`).
- **The views after the moves are the load's too,** with a permute behind them
  and the views behind that: the load does the whole chain as one strided read
  (`composed_load`). A view that splits a dim splits the input dim in the read:
  q sliced from a stacked q/k/v output `[1, 4, 3072]`, split by heads and
  transposed to `[1, 8, 4, 128]`, is read from the stack viewed
  `[1, 4, 24, 128]`. A view that merges dims leaves them apart in the read, and
  the kernel names the tile merged: same elements, same order (a GEMM reading
  the head merge `o.transpose(1, 2).reshape(b, s, h * d)`). A split of a padded,
  repeated or stepped dim, or of a window that is no whole number of the inner
  part, lands the dim whole, the parts its digits.
- **A pad behind those views moves ahead of them** when every dim it pads is
  one the views and permutes carry whole (not merged with or split from
  another): the load pads its block and the views regroup the padded tile. A
  GEMM operand padded to the PE array behind a head merge,
  `pad(x.permute(...).reshape(h, n, d * e).mT)` padding `n`, is so loaded. A
  pad of a dim the views merge stays a host op.
- **A crop is a window.** A pad's negative side cuts the dim, as a slice does.
- **A tile is one block of the read**: each of its dims a merged dim's part or
  a dim landed whole holds is a box of it, and the parts of one landed dim the
  tile cuts stay together in order. `pad(b).reshape(1, 4, 4, 64, 128)
  .transpose(-1, -2)` read by a GEMM, the padded rows landed whole, lands each
  chunk of 64 rows transposed; a tiling whose tile holds several chunks is
  refused.
- **The input under a padded load sets no tile multiple.** The load clips each
  block to it; the padded value sets the tiles.
- **A GEMM's activation and weight load every move**, in the order the GEMM
  reads them (a weight's transpose, one linear's window of an interleaved stack,
  a head split). So do the inputs of the prologue and of the ops behind or
  beside the matrix op.
- **A conv's input and its block scales load a permute, a repeat and a pad**
  with the conv's own padding fill (the halo load pads it). A conv steps one
  image per grid step, as its mapping holds one image, so a batch repeat
  (classifier-free guidance's `repeat(2, 1, 1, 1)`) is read by address.
- **A GEMM's block scales load a permute, a repeat and a pad** (the head
  permute an MX quantize ahead of it leaves on its scales, the token pad of a
  key's scales), landed in the scale tile the GEMM reads; a window on them is
  not built.
- **Other operands** (a bias, an alpha, a CSR array) load only a swap of their
  last two dims and a repeat of a dim.
- **A flash attention's query, key and value and their block scales load a
  permute, a window and a pad** on a target whose loads move data: the head
  split `q.view(b, s, h, d).transpose(1, 2)` is read in place, head `h`'s
  block of image `b` loaded at `[b, 0, h, 0]` and landed through the permute.
  The token pad (240 tokens padded to 256) is the load's: a block past the
  240th token reads the tokens it holds and fills the rest. A grouped-query
  attention folds the query heads sharing a KV head into rows; a folded query
  block is addressed in the unfolded query, rows of one head or whole heads,
  so query head `j * g + r // s`, row `r % s` for folded row `r` of KV head
  `j`. Its mask, a split cache's residual, a repeat and a view behind the
  moves are not built: those moves stay host ops.
- **On Voyager** a load (`voyager.async_load`) lands its block with its dims
  permuted, from a window of its source (a step per dim), padded. It is priced
  as a plain load of the bytes it moves (decided: owner).
- **On Trainium** the planner takes what its passes run (a GEMM operand's
  transpose, a repeat, a window) and refuses the rest.
- **A move that depends on data** (a gather, an index by a tensor) is no data
  move: it stays a host op.

**Stores**

- **Each chain of moves goes to its consumer first.** A kernel that reads it
  takes it in its load (Loads). What the consumers leave on the host is
  offered to the kernel that computes the value: a chain read by a write into
  a cache or other state, the program's output, a host op, or a kernel whose
  load refused it. Its store does the slice and the permutes. A chain a cat
  reads waits for the cat round, which may give the cat to a kernel's load;
  the offer runs after the loads' takes and again after the merges and the
  cat round. The kernel keeps the tile it computes, and the store writes each
  tile where the permuted value holds it, so the tile search is as without
  the permute; a slice of the value is a window of that tile the store reads
  (`o_a(x)[..., :80].transpose(0, 1)` stores 80 of the tile's 128 columns,
  transposed). The kernel takes the longest part of the chain of slices,
  views and permutes that ends at a slice or a permute, and keeps it by the
  take rule, as a load's moves. Alike chains on one value (a cache write and
  an output of the same permute) are taken together; a view the chain shares
  with another reader is copied for it.
- **A moved value is stored once.** When other kernels' loads do the same
  moves on the same value (their own copies of the chain, a cache write and
  `P @ V` both reading V's head split), they read the stored moved value as it
  is instead, the moves after the shared ones staying in their loads, so the
  producer stores no unmoved copy for them. Such a part is offered ahead of a
  longer one that no load shares. The take rule judges the producer and those
  readers together, against them with the chain on the host.
- **A value stored more than once is one tile with several stores.** When
  something also reads the value unmoved (another kernel's load with other
  moves, the program's output), each result has its own output
  specification, with its own destination and permutation, and all store the
  one tile the passes write, at the same steps.
- Not taken: a permute another op of the kernel reads (a pass computes it);
  views of a stepped slice, of a slice of a slice or of a kernel input; a
  cat's piece. Pads and repeats behind a result stay host ops. A flash
  attention's store takes no move.
- **On Voyager** a store (`voyager.async_store`) writes its tile, or a window
  of it, through a permutation of its block, priced as a plain store of the
  bytes it moves. **On Trainium** a store's DMA writes its tile through the
  permutes behind it, priced by the copies its access pattern takes.

**Moves read by several kernels**

- Each reader kernel gets its own copy of the move; a reader that is no kernel
  keeps the host op.
- Copies that meet again in one merged kernel are one, so the value is loaded
  once (`relu(a), exp(a)` with `a = x.t()`).
- A view ahead of the copies that both kernels of a merge read only through
  their loads' moves stays outside the merged kernel, so the moves stay in its
  loads (the two halves of a rotary, each loading its half of `q`'s head split
  through `q.view(b, s, h, d).transpose(1, 2)`).
- Views of a value neither side computes that the merged kernel cannot read in
  place stay outside it, each side reading them as it did apart: two rotary
  multiplies that read `cos` repeated over the heads, a repeat no vector fetch
  makes, each loading it repeated by address. Host views and broadcasts alike
  of one value are one input of the merged kernel, loaded once.
- A producer merged with one reader of a move whose other readers each do that
  same move, in their loads or as a host op, stores the moved value once: the
  others read it as it is, and the move lifts to the merged kernel's load
  (Mamba's `silu`, transposed and cut into x, B and C, computed once on the
  transposed load; a router's `sigmoid` crop read by `+ bias` and a gather).
  A reader that later joins the kernel reads the moved value on chip; the
  store stays only while a reader outside needs it (deepseek's `kv_a` with all
  four multiplies of its `k_pe` rotary in one kernel).
- A move whose readers in a kernel are all moves is loaded once per reader: each
  load does the shared moves and its reader's own, so `b * h + c` with
  `b, c, h = x.t().chunk(3, 1)` is one kernel of three transposing loads, each
  of one piece.
- A copy no kernel takes joins its original again, so the copies never add host
  ops. A merge is priced as it will be built: moves that read such copies of
  one value are one, loading it once.

**Moves on the output and inside a merged kernel**

- A chain of moves the kernel returns is not loaded: its permutes are the
  store's (Stores), any other move a pass's.
- A permute behind a reduction or a matrix op that only elementwise ops of one
  operand lead from to a result moves behind them, to the result, where the
  store does it (`silu(layer_norm(x).t())`).
- Any other move behind a reduction or a matrix op stays inside the merged
  kernel, where fetch 0 reads it (`relu(s), exp(s.t())`). A permute holds the
  dims it moves whole in a tile, so the merge fits only when those dims fit
  one tile. It is refused when no legal pass list runs the permute; the
  reader's kernel then loads the stored value through the move.

**Moves after a buffer write** (NOT BUILT, "buffer write")

- A move whose kernel stands after a write into the buffer or input it reads,
  and is its only reader after the write, goes back to the host at the commit:
  the host op copies what it reads ahead of the write, so the write stays in
  place.
- Bufferization keeps a write out of place while anything reads the buffer's old
  contents after it, under any name (an earlier store's result included). A host
  slice or select read past a write stays a copy, never a window of the buffer.

**Slices and cats**

- A slice read only by a kernel that also reads the whole value is a window of
  that value's tile, which is loaded once. The same holds when one op reads an
  input whole and another reads it tile by tile.
- A cat is not an op of its own. Its reader's kernel DMA-loads each outside
  piece into its window of one scratchpad buffer, ahead of the tiles that only
  the pass reading the cat and later passes read. A piece computed in the
  kernel is written straight into its window when that window is one dense
  run; otherwise it is stored and loaded.
- **Moves behind a cat are its pieces' loads'.** When every piece is an outside
  piece and moves and repeats alone read the cat (a GEMM operand's transpose
  and array pad, a GQA repeat), each piece takes the moves and its load lands
  it moved: `pad(cat([k_nope, k_rope], -1), (0, 32)).t()` loads `k_nope`
  transposed into its window and `k_rope` transposed and padded into the
  rest. A pad of the joined dim goes to the first piece (its fill before) and
  the last (its fill after). A piece moved by its load is landed in its window
  too. A move that slices the joined dim, or a view merging or splitting it,
  stays behind the cat, and the pass reading through it loads each piece into
  its place. A piece loads only on a step where its block changes, and the cat
  keeps its buffer across the other steps.
- A cat one reader takes while other kernels read it is stored by that reader's
  kernel for them, in place of the host op: the take is priced so, against the
  host copy of the cat (a UNet skip cat taken by the 1x1 conv shortcut, which
  stores it for the group norm that cannot take it).
- A piece of an input that a cat's split cuts, whose permutes (and the
  elementwise ops after them) match those of a load of the whole input, is a
  window of that load's tile: a rotary's halves of a head-split, dequantized
  query are read from the one load of the query.
- A cat no reader takes is offered to the kernel that computes all its pieces:
  it stores each piece to its run of the cat, so no host op joins them.
- A cat stays out of the kernel when a tile cuts the joined dim, a piece is a
  slice inside the kernel, the reader is a k×k conv or an attention, or no
  tiling fits.
- Any view no kernel takes stays a host op on DRAM. A cat no kernel takes is one
  DRAM buffer: on Voyager each kernel computing a piece stores it straight into
  its place, and the CPU copies in only the other pieces (a stored KV cache), so
  only those are charged. On Trainium only a piece that is one run of the cat is
  stored so, and the whole cat is charged.

## Special rules

- **Copying a pointwise producer into its readers.** A pointwise value with 2 to
  `MAX_COPY_READERS` = 4 readers and at most `MAX_COPIED_OPS` = 30 ops may be
  copied into each reader, so it never goes to DRAM. Each reader with its copy
  must pass the checks, and the merge rule is applied once to all of them
  against the producer and the readers apart; one failure drops every copy. A
  copy that passes is one option wherever a merge near the producer or its
  readers is chosen (Merge rule, default mode): it competes with the merges
  that would end it, such as the producer's own producer joining it, and with
  the producer merging into one reader. With merges unpriced the producer
  instead merges into none of its readers while its copy is undecided, and the
  copy is tried only when no merge is left. A reduction is never copied.
- **Copies that meet again.** Two kernels that each hold a copy of one
  producer, both read through views that keep its element order (a view, a
  reshape, an unsqueeze), are one more merge, tried when no other merge
  passes: one copy's readers read the other copy reshaped, that copy goes,
  and the merge passes the checks and the merge rule of any merge. So a copy
  taken early never keeps two kernels from computing the value once.
- **A copy behind views.** An ATen pointwise op commutes with a permute, a view
  or reshape, a slice and an expand (`commutes_with_views`, which the
  normalizer's lift of moves reads too), so a reader's copy is placed behind
  them: `exp(s.t())` with `s = x * 0.5` becomes `exp(x.t() * 0.5)`. A per-tensor
  quantize or dequantize takes the views onto its input alone. No copy goes
  behind a `cat`, an `as_strided` or a `getitem`: a `cat` on a reader's path
  reads the copy placed ahead of it, and joins that reader's kernel. Any other
  `quantized_ops` op is not copied behind a view (it reads block scales and
  codebooks by position).
- **Sibling stacking.** Linears that read one activation the same way, with one
  weight dtype, scale dtype and codebook, become one GEMM over stacked weights,
  on a backend with an `interleave_block` (Voyager). One activation means one
  value: two copies of one move that the linears' loads took apart count as one.
  When their results combine elementwise (gate and up), the weights interleave
  in blocks of the backend's block, rounded to whole scale blocks, along the
  results' feature dim (the last, or the second last for a result stored
  transposed); otherwise they stack one after another (q, k, v). Linears on two
  units never stack. Weights computed at run time (a training step's) are joined
  by a cat that the stacked kernel holds, its load reading each piece in place,
  when the kernel has a pass list with it; otherwise the cat is a host copy,
  charged to the merge. The stack is judged by the merge rule as a trial, and
  the graph is rewritten only when it passes.
- **A linear read in parts stacks as its parts.** A linear whose result is read
  only through slices of its features, of equal widths one after another, whose
  readers combine them elementwise (`a, b = linear(x).chunk(2, -1)`, GeGLU and
  SwiGLU), is offered to a merge that reads a part as the interleaved stack of
  its parts: its weight-side constants are stored once, interleaved, so a tile
  holds matching features of each part. A later program of the set that reads
  the original weight whole stores it again (not built: no window of the stack
  names the whole weight).
- **Fusion groups.** The backend names the groups of nodes whose ops must share
  a kernel because the hardware cannot pass the value between them through
  memory (`Backend.fusion_groups`): each group's ops with the views and data
  moves between and behind them. On Voyager they are a GEMM that accumulates in
  an integer dtype (INT8's int24) with its readers, and codes the vector unit
  cannot decode (KIVI's 2-bit cache) with the GEMM whose fetch decodes them.
  Each group is built before any other merge and before any load takes a move,
  without pricing: its ops' kernels merge, and the merged kernel takes its views
  and data moves. One that cannot be built, or whose value is read outside its
  kernel, raises `NotImplementedError`.
- **Moves fusion makes.** A data move a rewrite makes (a stacked linear's view
  of one part) is offered to the kernels that read it, as the moves present at
  the start are.
- **`quantize_mx`.** A tile holds whole blocks: one scale per block.
- **`quantize_mx_outlier`.** It never joins a matrix op, and it ends its group:
  only its results leave the group, so no kernel follows it and a kernel ahead
  of it joins only when nothing else reads it. Its CSR is cut once, to the
  tiles of the first GEMM that consumes it; later consumers are pinned to those
  tiles.
- **Pools.** A pool is a later pass on a tile that holds every tap its windows
  read. A pool whose windows cross a cut tile stays apart. On Trainium a pool
  joins no group.
- **Attention.** Eager `QKᵀ` with its scale, mask and softmax is one group and
  `PV` another. A flash attention joins no group; its loads take the moves on
  its operands.
- **Cache writes.** A `copy_` or `index_copy_` into model state is a host store
  and joins no group. The ops around it merge by the ordinary rules.

## How Inductor does it

The design started from Inductor (`torch/_inductor`, torch 2.13.0), which groups
in two stages. During lowering, a pointwise value that is not given a buffer is
pasted into every op that reads it, so a pointwise chain is one node before any
fusion runs. A value gets a buffer when it is a reduction, when an extern kernel
such as `mm` or a graph output needs one, or when it has several readers and is
large (more than 4 reads or 30 ops).

The scheduler then merges pairs of nodes that touch a common buffer, a producer
with its reader or two readers, most shared bytes first. A pair is legal when it
makes no cycle and the reader's index expressions match the producer's writes;
views are only index rewrites. A matmul template takes a pointwise prologue that
nothing else reads and an epilogue with no reduction. By default nothing is
priced; `benchmark_fusion` compiles both versions and keeps the faster.

Ours keeps the candidates, the prologue and epilogue shapes, the copy limits and
the two modes. It differs where the hardware does: a tile loop replaces the
index match, so a norm, a softmax, a pool or a full reduction may share the
matrix op's kernel; sibling linears stack; a merge is priced analytically, so
pricing is on by default and replaces Inductor's fixed limits (64 nodes per
kernel, a prologue reading at most 1.1x what it writes).

## One loop per kernel: the normalizer and the loop axes

A kernel runs as one loop over tiles. Each step of a kernel must know which part
of every tensor it holds. If two ops disagree about how one tensor is cut, the
tensor has no single tile, and the kernel must make it twice. Two stages decide
that loop and which part of every tensor each step of it holds:

1. **The normalizer** (`normalize_group`, `codegen/iteration_space.py`) runs
   when fusion merges a group. It picks the group's iteration shape, checks that
   every value of the group fits it, and rewrites the group so they do. A group
   it refuses stays unmerged.
2. **The axes** (`assign_axes`, `codegen/tiling/loop_space.py`) run when a
   backend plans a kernel. They say which loop axis each dim of each tensor
   follows. A tensor's tile at any step then follows by arithmetic.

### The iteration shape (the normalizer)

The iteration shape is the shape of the group's one loop nest. With an anchor it
is the anchor's result shape: `[240, 3072]` for a linear of 240 rows and 3072
output features. When the group ends in a value that reads the anchor's whole
result broadcast along new dims, it is that value's shape, on a target that
builds such a kernel (`broadcast_epilogues`, Voyager): `post[..., 4, 1] *
out[..., 1, 320]` behind a linear writing `[1, 1024, 320]` iterates over
`[1, 1024, 4, 320]`, each element of `out` computed once. Without an anchor it
is the shape of the widest value the group ends in (`loop_anchor`): a result,
or the input of a reduction, so `relu(x).sum(-1)` over `x [8, 16]` iterates
over `[8, 16]`. That shape is then split wherever an input reads one of its
dims in pieces: a group norm's per-group mean `[N, 32]`, read at
`[N, 1280, H, W]`, steps once every 40 channels, so the group iterates over
`[N, 32, 40, H, W]`, where the mean and a per-channel weight are both plain
broadcasts (step 5). The split is the coarsest that serves every input; when
two inputs cut one dim in pieces that do not nest (neither piece size divides
the other), the dim stays whole and step 5 refuses the group. An anchor's
result shape is never split: a matrix op, a norm or a softmax plans its loops
over its own result's dims.

The normalizer then prepares the group, checks it and rewrites it:

1. **Lift moves to the inputs** (on a target whose load moves data). A slice, or
   a permute that moves elements, behind pointwise ops moves down to the group's
   inputs, where their loads do it. Every tensor operand of the ops it passes
   takes the move, so `exp((x * w).t())` loads `x` and `w` transposed and runs
   one pass; a scalar stays as it is, and an operand of lower rank or of size 1
   along a dim takes the move as it broadcasts. A view between those ops and
   the move goes to the inputs ahead of it, when each operand it is taken onto
   has the op's shape, is a one-element input, or is broadcast along dims the
   view only splits: the head split of a scaled value,
   `(x * s).view(b, t, h, d).transpose(1, 2)`, loads `x` split into heads and
   permuted. A view that merges dims an operand is broadcast along is first
   split into the coarsest shape that refines its input and its output, and
   the move then permutes whole runs of that shape: a group norm's apply
   `(x - mean) * rstd` on `[N, 32, R]`, viewed as `[N, C, H, W]` and permuted
   to channels-last, loads `x` as `[N, 32, C/32, H, W]` permuted to
   `[N, H, W, 32, C/32]`, with `rstd` read as `[N, 1, 1, 32, 1]`. A move passes
   the pointwise ops a view commutes with (as for a copy behind views, Special
   rules), a per-tensor quantize or dequantize (its one-element scale and its
   tables stay as they are), and a block quantize whose scales and codes are
   permuted alike (it then blocks the permuted input along the block axis
   renumbered). A slice also passes an op that computes each position along
   its dim on its own: a layer or RMS norm that normalizes other dims, a
   reduction over other dims, and a view that keeps the dim whole; it cuts
   each operand at the operand's own dim, and an operand broadcast along it
   takes none. So the last token's slice of
   `rms_norm(experts.sum(1).view(1, t, h) + r)` reads only that token's rows
   of `experts` and `r`. A seeded quantize, whose rounding draws per position, a
   per-channel one, and a block quantize with a global scale of more than one
   element keep the move. A move is lifted only when no op it
   passes has another reader and it then reaches the inputs, or the data moves
   and views of one that its load does; slices of an op of one tensor operand
   that read windows of one dim that do not overlap each lift with a copy of
   the op of their own (each copy loads a window of that operand), so
   `gelu(a) * b` of `a, b = dequantize(x).chunk(2)` computes each half from its
   own window of `x`. A pad is never lifted. When the lifted group is refused,
   by the normalizer or for want of a pass list, the group is tried as the
   graph puts it.
2. **Read input moves as loads and move a cat out.** On a target whose load
   moves data, a chain of data moves holding a permute on an input is that
   input's load: the group reads the moved value as an input of its own, so
   `relu(x) + x.t()` reads two inputs and passes, and a view behind the moved
   value only regroups it. A chain the group returns stays. A cat with exactly
   one piece computed from the anchor, and only ops that keep elements in place
   between it and the results, moves out to the parent: the group computes that
   piece, the parent the others and the cat. A cat whose pieces each read a run
   of the anchor's output along the cat's dim, alike but for the run's length
   (a rotary's two rotated halves), stays: it reads the runs joined, one stream
   of the anchor's output, and the kernel stores each piece to its run of it.
3. **Track where every element comes from.** Each input carries an address map
   (`AddressMap`) through the group: for each position of a value, which element
   of the input it holds. A permute reorders the map, an expand repeats it, and
   a view or reshape regroups it.
4. **Order each value the group ends in.** Each such end gets a loop map: which
   loop position each of its positions is computed at. With an anchor it is the
   anchor's address map at the end; without one, the widest end's is the
   identity, and another end takes its map through an input both read whole
   (that end's input map inverted, then its loop map). An end may run its dims
   in another order than the loop: its dims sorted by loop stride must read the
   iteration shape in order, each dim that moves being one digit of the map. In
   `relu(s), exp(s.t())` the exp runs its dims in the order (1, 0).
5. **Check the maps.** With each end's dims in loop order, every input must
   reach its ops as a row-major broadcast of the iteration shape, or be read
   with its own dims in another order, each dim that moves one digit; its
   boundary shape is then stated in that order (`x` of `relu(x).t() + y`), on
   the dims of the coarsest shape that refines the end's shape and the
   iteration shape (the group norm's `x` above: `[N, 32, C/32, H, W]`). Each
   end reads an input at one boundary shape and in one order: `s*y, s.t()*y`
   returned together is refused. One input must not reach an op through two
   different maps. Everything behind the anchor reads the anchor's result once
   per position, in loop order, or all of it broadcast to the iteration shape
   along the dims it adds; a group that also returns the result itself is
   refused. A value the matrix op's result does not reach is checked at its
   own shape instead (`[M, K]` for a chain on a linear's activation, not the
   result's `[M, N]`); which of these the kernel builds is the planner's call
   (Ops beside a matrix op). `relu(x.flatten(1)) * 2` passes: the flatten only
   regroups. A view behind a permute of a computed value that merges dims the
   permute reordered has no address map in order, so
   `r = relu(a); r, r.t().flatten() + b` is refused.
6. **Rewrite the group so its ops run at the iteration shape.** Views that only
   regroup move out into the parent graph. Reductions, slices, pads and cats
   stay, restated on the new dims; an op no restatement fits (a pool, which
   names no dims) runs at its traced shapes behind reshapes of its operands. A
   permute that moves elements and was not lifted stays where the graph puts it:
   behind a result the store writes it (Stores), else a pass reads it (the
   backend's call, Layout ops).

Nothing changes until every check has passed, so a refused group stays unmerged
and leaves the graph as it was.

### Loop axes of every tensor

The loop axes are the dims of the value that sets the iteration shape: the
anchor's result (or the value that reads it broadcast), or with no anchor the
widest value the kernel ends in. A matrix kernel adds the reduction axis K.

`assign_axes` produces, for a kernel:

- **`axes`:** for each value, one entry per dim: the loop axis the dim follows,
  or none when the dim is held whole (every tile holds all of it).
- **`whole_axes`:** the loop axes no tiling may cut.
- **Second copies:** a value an op needs under other axes is made again (see One
  tile map per value).

For a linear with 24 heads of 128 features, with loop axes M, N and K:

| Value | Shape | Axes |
|---|---|---|
| `x` | `[240, 3072]` | (M, K) |
| `W` | `[3072, 3072]` | (N, K) |
| `q = linear(x, W)` | `[240, 3072]` | (M, N) |
| `h = q.view(240, 24, 128)` | `[240, 24, 128]` | (M, N, whole) |
| `cos`, in `h * cos.view(240, 1, 128)` | `[240, 128]` | (M, whole) |

Everything about a tile follows from the axes by arithmetic: each value's tile
shape under a tiling (see Tiles), the bytes a step loads and stores, and the
steps a pass runs on (a value that does not follow N is computed once per (M, K)
tile).

**One walk over the kernel's graph gives every value its axes** (`assign_axes`).
It is the same walk for every kernel and both backends:

1. **Start at one value.** The backend's planner gives axes only to the value
   that sets the iteration shape and, in a matrix kernel, to the matrix op's
   operands. An anchor sets the loop wherever it stands in the graph: in
   `z = c + T; a = linear(x) + T`, the linear sets it; `T` takes its axes from
   `a`, and `z` and `c` from `T`.
2. **Take an op and give its values axes.** The walk takes an op that reads or
   makes a value with axes. The op's rule (below) gives axes to each of its
   values that has none: its result, and its operands. From an operand that just
   got axes, the walk continues backward through the ops that compute it, down
   to the kernel inputs. A value that has axes keeps them.
3. **Take the best-linked op first.** An op whose every result dim is named by a
   value that has axes goes before an op linked on some dims only. A dim no link
   names is held whole.
4. **Refuse what no link reaches** (`CannotFuse`). Two parts that share only a
   value passed whole stay two kernels: `a * s + 1` and `b * s` with a
   one-element `s`, or two parameters' AdamW updates that share the learning
   rate.

No value takes axes from its position, that is, from how its shape lines up with
the loop's. A `cos [240, 128]` table multiplied into 24 heads of 128 features
would, by position, put its 128 on N beside the loop's 3072 and be cut to a 24th
of each tile. Through the links (the multiply, then the view) its rows follow M
and its 128 features are held whole.

Each op links by its own rule:

| Op | Rule | Example |
|---|---|---|
| Elementwise op, cast, quantize | Dims of equal size, lined up from the last, share an axis. A dim of 1 has none. | `[240, 24, 128] * [240, 1, 128]`: the result is (M, N, whole) |
| View, reshape | The dim holding the outermost part of a source dim takes its axis. A dim holding an inner part is held whole, except on a load's or a store's path (see Tiles). | `[240, 3072]` (M, N) to `[240, 24, 128]`: (M, N, whole) |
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

On a load's path, which no pass computes, a view that splits a dim gives each
part the digit of the axis it holds instead (`AxisDigit`). A matmul over a
batch of 40 = 2 images x 20 heads reads Q stored `[2, T, 20, 64]` through a
head permute and a flatten to `[40, T, 64]`: the images hold `g // 20` of the
batch index `g`, the heads `g % 20`. A batch tile of 1 then loads one head of
one image, at `[g // 20, 0, g % 20, 0]` (`InputSpec.repeat` and `wrap`). A
tiling must cut the split dims in boxes: a batch tile of 4 holds 4 heads of one
image, one of 40 both images whole, and one of 8, which would straddle two
images, is refused. A K split into 16 heads x 256 features (a head merge on a
linear's input) is cut alike: a K tile of 128 holds half of one head.

A store's path is cut the same way: a view a result's store copies as it is
(no op reads it). A projection to `[T, 128 x 256]` viewed as
`[T, 128, 256]` and stored head-major takes an N tile of 128, half of one
head, stored at `[n // 2, t, (n % 2) * 128]` (`OutputSpec.repeat` and
`wrap`).

What a tile must not cut is held whole:

- a norm's or softmax's dims, and a pool's windows;
- a reduced dim, unless a unit of the target carries the reduction across tiles
  (on Voyager: `sum`, `mean` and `amax`);
- a cat's joined dim, and the dim a slice of a computed value cuts;
- an axis a block quantize covers with one block.

### One tile map per value

A value has one set of axes. An op that needs it under other axes gets a second
copy (`KernelGraph.read_again`): a kernel input is loaded again, into the first
read's buffer when each step loads the same block of it, else into a buffer of
its own, and a computed value is computed again. When an op's operands disagree,
one the kernel computes sets the axes, so the operand made again is an input.

```
r = (x * x).mean(-1, keepdim=True)   # reads whole rows of x: (M, whole)
y = linear(x * r, W)                 # reads x along K: (M, K)
```

`x` is loaded twice, in whole rows for the mean and in tiles of K for the
linear. A value computed from the matrix op's result is never made again, since
that would compute the matrix op twice: such a kernel is refused.

## Merge rule

A merged group is compared with the kernels its candidate merges, the kernels a
refusal leaves. The DRAM copies a stack causes are charged to the group, and
so is what it changes in the stores: a move behind a part that a store would
take is priced with the parts apart and stacked, and the difference charged.

A merge refused while a side's load holds moves it took is tried and priced
again with part of those moves given back to the host, as a load takes them:
each chain is cut at its next take start (a move, or a repeat with the views
ahead of it), the merged kernel's load keeping the rest, longest first, then
the whole chain given back; the first try that stands is kept. The moves given
back are charged to the group as host copies, except a copy of a move another
reader leaves on the host, which joins it at the commit. The merged kernel's
loads are offered the moves given back again, part by part. Example: an
l2norm (`mul`, `sum`, `add`) of `x[:, :2048].view(1, T, 16, 128)` repeated to
32 heads and transposed, where `mul` took the whole chain: its load lands the
slice, and passes compute the repeat and the transpose, which holds every dim
whole, so `mul + sum` fits no tiling. Given back up to the transpose, the load
reads the repeat by address and lands the transpose, and the merge fits.

One rule decides, the tile search's `pick`, with the one `--runtime_tolerance`:
the merge stands when `pick` chooses the group over those kernels apart.
Latencies within the tolerance of the fastest count as equal, because the cost
model is no more accurate than that; among equals the fewest DRAM bytes win, and
on equal bytes the faster:

- merged slower than apart by more than the tolerance: refused;
- within the tolerance either way: merged when it moves fewer DRAM bytes, or the
  same bytes no slower;
- merged faster by more than the tolerance: merged.

The group's original kernels cannot come back once an earlier merge stood, so
they are no option. They cap the latency instead: a group slower than its
original kernels by more than the tolerance is refused, so a chain of merges
never adds up one tolerance each. A version one of whose kernels fits no tiling
is left out.

Both backends rank this way: latency first, DRAM bytes breaking ties within
the tolerance.

There are two modes:

- **Default (`--benchmark_fusion`).** Every merge is searched and priced as it
  is tried, and kept by the rule above. An op that could join several kernels
  joins the one `pick` chooses: the options are the candidates that share a
  kernel with the candidate being tried, each priced with the other options'
  kernels apart. `pick` compares each option with the fastest over only the
  kernels on which the two differ, so the tolerance is a share of what they
  change. Example: kernels A, B, C of 100 cycles each, A+B merged costs 150 and
  B+C 160; A+B wins (250 against 260, a band of 2.5) whatever other kernels the
  decision prices. Every option prices the same ops: a connector one option's
  kernel holds (a rotary's cat, between its `neg` and the `mul` reading it) is
  charged to each option leaving it outside its kernels at what the cat round
  will make of it: the cost it adds to the first kernel offered it that takes
  it, else its host copy. The choice stands only when every candidate sharing a
  kernel with it was an option, so no merge wins unpriced against a merge it
  rules out; otherwise those candidates join the options and `pick` chooses
  again. Copying a pointwise producer into its readers (Special rules) is one
  more option when the producer or one of those readers is among the kernels
  being decided: the readers with their copies are priced in place of the
  producer and the readers. So `amax + sub` loses to `sub` copied into its two
  readers when the copy is cheaper, and a copy loses to a merge that is cheaper.
  The record lists each option not chosen as a "cost" refusal, with its cycles
  and DRAM bytes beside the chosen one's.
- **`--no-benchmark_fusion`.** Nothing is priced, for tests. A merge, a stack or
  a copy into readers stands when its checks pass, the merged kernel has a
  tiling, and that tiling moves no more DRAM bytes than the kernels apart.
  Candidates go largest DRAM saving first. Only the merges tried and the final
  kernels are searched.

## Replayed decisions (`--replay_decisions`, `replay.py`)

`--replay_decisions <json>` makes fusion take another compile's kernels instead
of choosing its own. The file (`"version": 1`) lists, per program, each kernel's
members and tiling. A member is named by its module scope, its op and its place
among the ops of that scope and op before grouping; a tiling is a matrix
`MappingPoint`, a `GridTiling`, or `search`: the kernel's own search tiles it (a
plan read from an old `kernels.json`, which states no tiling). Every compile
writes its decisions as `decisions.json` beside `kernels.json`, and the driver
gathers a model's programs into one in its output folder. Right after the fusion
groups are built, each recorded kernel's members are merged through the checks
every merge passes, a recorded cat no kernel holds is taken as the cat round
takes it (through the take's checks, not its rule), and its tiling is pinned
(priced as `price_tiling` does: the cheapest placement `fit` gives). The search
then decides only the ops no recorded kernel took, and pinned kernels take no
further merge or take. A recorded kernel that cannot be taken (a member the
graph does not hold, a refused merge, a tiling its kernel's search would not
list, such as tiles that no longer cover a grown shape, an attention tiling)
leaves its ops to the search; one that does not hold a recorded member once
taken (a take the replay does not restore) is left to the search as merged. The
compile prints `[replay] kernels=<recorded> replayed=<n> fallback=<m>`, then per
recorded kernel `[replay] <anchor>: replayed` or `[replay] <anchor>: fell back:
<reason>`, and writes the same under `"replay"` in `kernels.json`.
