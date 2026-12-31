# The Voyager planner

Takes one kernel, a region of the IR chosen by fusion. Gives its best *plan*: tile, loops, passes, buffers, copies and
cost; or the reason why there is none.

**A rule that is not here does not exist.** Change the rule first, then the code. An RTL file named here (below
`generators/voyager/src/`) is the authority on what the hardware does; section 9 says where the planner assumes more.

| Section | |
|---|---|
| 1 | Matrix unit: what it runs, how a tile is split for it |
| 2 | Vector unit: one trip through its pipeline |
| 3 | DMA: what a load or store does on the way |
| 4 | Loops and tiles |
| 5 | Passes: from ops to trips |
| 6 | Buffers |
| 7 | Search: which plan wins |
| 8 | Optional: what only saves time |
| 9 | Assumed hardware |
| [`attention.md`](attention.md), [`outliers.md`](outliers.md) | flash attention; outlier quantize and sparse GEMMs |
| [`experts.md`](experts.md) | the experts of a mixture: GEMMs of rows by the matrix of each |

*Matrix op, view, move, pointwise op, simple quantize* are defined in [fusion's
rules](../../../codegen/fusion/README.md). `R`, `C`: rows and columns of the array. `V`: lanes of the vector unit. All
64 in the examples. A *constant* is what the instruction holds: a table, or a value of one element. The CPU writes one
that only the run knows there ahead of the kernel's loop, so it costs no load, no fetch and no stage more. A matrix op
holds tables alone, and reads a scale of one element from its tile. A *pass* is one dispatch. A *fold* is a sum, mean
or maximum. *Refused* means this tile; a kernel whose tiles are all refused has no plan. A case that is not built is
refused with its reason and never crashes.

## How it plans

```
kernel
  │ once per kernel
  ├─ 1. moves:   chains of moves at inputs and results become loads and stores   (section 3)
  ├─ 2. loops:   each dim of each value gets its loop; which loops may be cut     (4)
  ├─ 3. tiles:   list every tile size that keeps the limits                       (4)
  │ once per tile
  ├─ 4. passes:  put the ops into trips through the units; drop the tile if one has no place   (1, 2, 5)
  ├─ 5. buffers: one for each value between passes, with slots; drop the tile if they do not fit   (6)
  ├─ 6. price:   the cost model times the plan                                    (7)
  └─ 7. pick:    the best of all tiles                                            (7)
```

Example: `x [1, 50, 960] -> linear, 768 features -> dequantize -> [:, :, :720]`.
1. The store takes the slice; the linear and the dequantize are left.
2. Loops: rows 50, features 768, reduction 960.
3. Tiles: any divisor of 50 rows; features and reduction in 64s. One of them: 50 x 128 x 960, so 6 steps.
4. One pass: the linear on the array, the dequantize on the vector unit behind it.
5. `x` stays, 1 slot; the weight and the result change with every step, 2 slots each.
6. and 7. Priced, and compared with all other tiles.

## 1. Matrix unit

- **Where a matrix op runs.**

  | Matrix op | Unit |
  |---|---|
  | more than one row, a conv, or with a sparse part; dtypes of `matrix_input_dtypes` | array |
  | one row of codes | matrix-vector unit, which also decodes a weight's block scales |
  | one row of floats, or floats the matrix units do not take, if the vector unit computes in that dtype | vector unit, as dot products, one row a tile |
  | anything else | CPU |

- **One stride.** The array has one for the rows and the columns of an image. Along a dim of one window any gives the
  same, so a conv gets that of the other dim there, ahead of any row of zeros.
- **Convs the array cannot run:** a dilation, two different strides, or a window whose smallest weight tile
  (window x `R` x `C`) has no room in the scratchpad, or several groups of several channels.
  Ahead of the quantizer such a conv becomes a GEMM with a row for each window (`im2col`), one for each group. So do the
  patches of an image, windows of three channels that do not overlap, as the GEMM sums a whole patch at once. RTL:
  `Params.h`, `matrix_unit/InputController.h`.
- **A conv's gradients** are ops like others, ahead of the quantizer: of the input a conv over the incoming gradient,
  its elements the stride apart and the kernel reversed, as a transposed conv is too; of the weight a GEMM of the
  incoming gradient by the patches of the input (`im2col`), one for each group.
- **A depthwise conv** that the depthwise unit does not take, for its dtype or because the build has none, is a sum over
  the steps of its kernel on the vector unit: `y[t] = w0 * x[t - 3] + w1 * x[t - 2] + ..`, a pass for each step.
- **Operand order.** Each unit's op has one (`ops.py`): the array reads a weight `[reduction, features]` and images with
  the channels last, the matrix-vector unit a weight `[features, reduction]`. A load brings an operand that lies otherwise
  into that order.
- **No gaps.** A matrix op reads its operands without gaps; a part of longer rows is first copied into a tile of its
  own. RTL: `matrix_unit/InputController.h`, `matrix_unit/WeightController.h`.
- **Tile.** Features in whole `C`, reduction in whole `R` and whole blocks of a block scale, rows and columns in any
  size, on the matrix-vector unit the reduction in whole `matrix_vector_lanes`. A tile of several rows has at most
  65,535 features. Batch dims step one by one, outside. A GEMM's tile of one row does not run on the array, but with a
  sparse part.
- **Blocks.** The array works on blocks of a tile that fit its input buffer (rows and columns kept x reduction),
  weight buffer (window x `R` x reduction x features) and accumulation buffer (rows x columns x features), with the
  reduction in `R`s and the features in `C`s. The input buffer keeps the stride for each output and what the window
  reaches past it, `stride - 1` more than the windows read: 8 outputs of a window of 4 with a stride of 4 take 8 x 4 + 3
  = 35 rows, not 32. Every divisor is tried. Loops inside a block, from the inside: columns, rows, window, features,
  reduction; around it: reduction, columns, rows, features. If a conv's window is larger than the weight buffer, its rows
  step outside the block. RTL: `matrix_unit/InputController.h`, `matrix_unit/WeightController.h`.
- **A row is not summed twice in a short time.** The array reads a sum without waiting until the last one into this row is
  written. So where a tile takes more than one step (window x reduction above 1), at least `accumulation_distance` outputs
  lie between two sums into a row: rows x columns x features of a block, or rows x columns under a window, whose loops
  lie inside the features. Example: 4 rows x 1,024 features, reduction 128, on a build with block scales (32): a block of
  4 x 4 `C` gives 16 and is refused, one of 4 x 8 `C` gives 32. A matrix op with fewer outputs in all gets rows of
  zeros ahead of the planner: 4 rows x 2 `C` become 16 (`padding.py`). So does an image with no divisor between that
  number and what the buffers hold: 31 x 31 pixels become 32 x 31. RTL: `matrix_unit/MatrixProcessor.h`.
- **A conv's input tile** is what the windows of its output tile reach; the load fills what lies outside the image with
  0, for codes the code of 0, for scales 1. Of an image that no load brings so, as a cat or a computed one, a tile cuts
  only a side that no two windows share: the rows for a window of 1x3.
- **Images of 3 channels** are packed by their load, several pixels a row, as the input buffer reads them, under one
  window: 7x7 with a stride of 2 and a padding of 3. The toolchain lays out these convs and grouped ones itself, so they
  have no blocks, and it has loops for one image, features in whole 32s and a result of whole 16x16 tiles. Any other
  image is padded to `R` channels. RTL: `matrix_unit/InputController.h`, `toolchain/Tiling.cc`.
- **A cut reduction is summed in rounds:** every step adds its part to a sum on chip, the ops behind run on the last
  one. A `dequantize` right behind the matrix op runs on every round, since integer sums do not leave the pass.
- **Behind the matrix op** the same pass goes on as in section 2, without a fold, softmax, norm, pool or permute. A bias
  is added by the unit itself, for dot products by a stage. A dot product takes fetch 1, a sparse part stage 0.

Example: `relu(a @ b + bias)`, reduction in 3 tiles: matmul and bias; matmul and add; matmul, add, relu.

## 2. Vector unit

One trip: input scale, stages 0 to 3, then the output. A fold, in the reducer or the accumulator, takes its value behind
stage 2. Each at most once, in this order. RTL: `vector_unit/VectorPipeline.h`, `Params.h`.

| Place | Ops |
|---|---|
| input scale | multiply by a constant, `dequantize`. A divide by a constant is a multiply |
| stage 0 | add, subtract, multiply, `dequantize`; an add of a `dequantize` with a constant scale, in one |
| stage 1 | `exp`, `abs`, `relu`, `sqrt` |
| stage 2 | as stage 0, and squares |
| stage 3 | multiply, divide, `quantize`, `quantize_mx` |
| stages 0 to 2 and all fetches of tensors | one activation: gelu, silu, tanh, sigmoid and the like; behind it nothing with a tensor |
| reducer | a fold over the last dims, with a root, a reciprocal and a scale of its own behind it. RTL: `vector_unit/Reducer.h` |
| accumulator | a fold over other dims. RTL: `vector_unit/Accumulator.h` |
| whole trip | softmax, layer norm, RMS norm, a pool, a reciprocal, a divide by the value, a `dequantize` with a tensor scale, a block quantize along another dim than the last. One op of stage 3 that reads no tensor may follow the first three. It reads a tile as it lies: ahead of it only views and casts, and a `relu` for a pool |

- **An op takes the first free place** behind those already used. An op made of several, such as a zero point (an add)
  or `y - x` (a sign and an add), takes the places of its parts.
- **What no place has, `transform()` writes as ops that have one:** `3 - x` as a sign and an add, `x + 3 * y` as a
  multiply and an add, `x ** 5` as multiplies. A log-softmax becomes the maximum and the sum of a softmax and a subtract;
  the CPU takes the logarithm of the one sum of each row.
- **Behind a fold** ops of the stages go on in the same pass, on a second trip with the fetches that are left, only if
  that pass, its stalls included, is shorter than the CPU takes to send one more dispatch (`VECTOR_DISPATCH_CYCLES`);
  else they get a pass of their own. The CPU sends the next pass while this one runs. A second trip stalls the pipeline
  39 cycles for each vector of results (SoC RTL).
- **Three fetches.** Fetch 0 brings the value, fetch 1 a tensor for stage 0, fetch 2 one for stage 2 or 3. A constant
  needs none. RTL: `vector_unit/VectorFetch.h`.
- **What a fetch reads:** the dtypes of `vector_input_dtypes` and a float `accumulation_dtype`; a whole tile, or a
  window, which may start anywhere in the row; one that is permuted starts and ends on a vector. Only fetch 0 reads one
  with gaps between its rows. It repeats whole vectors, or one element along a row of whole vectors; never a shorter
  run. The widths of strides and counters, and how many loops each fetch has, are in `Params.h`; neighbouring dims that
  all operands share count as one.
- **Integer sums** of the matrix unit it does not read. The pass that makes them casts and decodes them, also if several
  ops read them. RTL: `VU_INPUT_TYPES` in `ArchitectureParams.h`, `vector_unit/VectorPipeline.h`.
- **A fold over the last and other dims** is one of each.
- **Only fetch 0 permutes:** any order that keeps the last dim, or a swap of the last two through the transpose buffer.
  Such a permute is a pass of its own.
- **Dtype.** An op runs here if the unit covers its floats (`vector_unit_dtype`, `accumulation_dtype`), else on the CPU.
- **Whole vectors.** Folded and normalized rows, the rows an accumulator adds up, a pool's channels and a block
  quantize's blocks end on a vector boundary; `transform()` pads the model's short rows. Every write is one run
  without gaps, starts on a vector and fills whole ones, so nothing that is still needed may lie behind a short last
  one. RTL: `vector_unit/OutputController.h`.
- **Short rows of an elementwise pass:** the pass goes on behind their end to whole vectors, so its ops have the longer
  shape. Loads and stores move the value's own elements alone: nothing writes the padding, and nothing takes over what is
  made of it.
  - Rows that lie apart (a part of longer rows, or a repeated short row) are held padded in its tiles: 64 rows of 129
    as `[64, 192]`.
  - Rows that lie end to end are one long row: 5 rows of 48 are `[1, 256]`.
  - The last pass of a cut fold takes its table of partial results so: 64 sums of rows of 32 as `[64, 64]`. The
    accumulator folds each lane alone.
  - If an operand has one element for each row, the tiles hold each row padded: 50 rows of 20 as `[50, 64]`. A group norm
    has one for each channel, not for each group: 320 for all pixels of an image, not 32 for rows of 10 channels.
- **A pool's load** brings all that the windows reach, outside the image -inf for a maximum and 0 for a mean. Behind a
  computed value rows and columns stay whole. Windows must all divide by the same number; else it runs on the CPU.
- **Single elements** are computed by the CPU, its only work inside a kernel.

Examples: `x * 2 * b + d`: one pass. `relu(x * y + z)`: two; the add takes stage 2, relu needs stage 1.

## 3. DMA

- **One copy** views, slices, permutes, repeats, pads with one value and views again: in this order, each once. A chain
  counts as the one copy it comes to: two slices of a dim are one, two permutes with a view between them one permute of
  a finer view. A chain of moves behind an input is its load, one in front of a result its store. A store does not pad
  or repeat. A moved value that several ops move further is loaded once for each, with the whole chain.
- **A chain that is not one copy** is cut: what the load cannot do is left to a fetch, else the kernel is refused.
- **Moves go to the edges.** A move between pointwise ops passes them to an input or a result, as in fusion's section 6,
  if a copy can do it there; so does a crop right behind a matrix op.
- **A repeat of a computed value** is priced both ways, ahead of the op that computes it and behind: ahead it can save a
  pass, but the op then computes each element once for each repeat.
- **A value that is read in two orders** is loaded twice. Two equal loads are one.
- **A slice of a value on chip** is a window of its tile and moves nothing.
- **A cat is one buffer** that several loads and passes write, each at its place and in the cat's dtype. As a
  write has no gaps, the tile is 1 along the dims ahead of the joined one if a pass writes a piece. If a piece is
  computed and only elementwise ops and block quantizes stand between the cat and the results, they are computed piece
  by piece and stored to their places.
- **The block** a copy brings must be one box in DRAM, also for a stepped slice.

Example: `pad(cat([a, b], 1).permute(0, 2, 1))`: two loads into one buffer; both permute, the second pads.

## 4. Loops and tiles

- **The loop shape** comes with the kernel (fusion, section 7). A dim of a value follows one loop, a part of one, or
  none. A permute moves it, a fold ends it, a view that merges or splits dims cuts only the outermost, behind a matrix
  op also an inner part in its whole steps.
- **What is reached by two different loops** is made twice: an input is loaded again, a computed value computed again.
- **Ops that share no dim** follow the same loops if their values have as many elements in each dim.
- **A loop stays whole** if an op needs all of it at once: the dim of a softmax, a norm or a swap by the fetch, a cat's
  dim that a pass writes a piece of or whose pieces do not end on a tile's edge, a fold whose result meets the values it
  came from.
- **A tile's size** divides its loop and leaves no element, vector, block or array column cut.
- **A slice, and a piece of a cat, follow the loop** on their own steps only. What is made of them is there on those
  steps too, a cat on the steps of all its pieces. An op of a slice and of a sum over all steps, `y[:1] + y.sum(0)`, is
  refused where no step has both.
- **All tiles** that keep these limits are tried, for the array in every order of the loops.

Example: `softmax(x [4096, 1088])` cuts only the 4,096.

## 5. Passes

- **In program order, an op joins an open pass,** the one opened last of those it can, if the pass ends with a value the
  op reads, has a free place for it, and the op's other operands lie in tiles. Else that value goes to a tile and the op
  opens a new pass. An op that repeats the pass's value does not join. Passes run in the order they end.
- **A value with several readers** goes to a tile; so does a result of the kernel. But if each takes whole tiles of it on
  steps of its own, the pass that makes it is made once for each, with the ops of that reader, and runs on its steps.
  Example: one linear for `q` and `k`, each 256 features, in tiles of 128: the array's pass quantizes `q` on steps 0 and
  1, `k` on 2 and 3. Where a tile has features of both, or the reduction is cut, the value goes to a tile.
- **Views and casts** need no place. A cast runs in the pass that reads the value; one in front of a result, or to fewer
  bits with no other reader, in the pass that makes it; else in one of its own.
- **A pass runs on the steps that bring it something new.** A pass that reads the end of a fold or of a sum in rounds
  runs on the last step of that loop. So it makes nothing whose blocks come with that loop, as `y * (y @ w)` with K cut:
  all blocks but the last would be missing. Such a tile is refused.
- **A fold cut by the loops** writes each step's part into a slot on chip; the last step folds the slots. A fold of more
  vectors than one trip counts is done in several trips the same way.
- **Around a matrix op:** what its operands need runs ahead, all the rest behind it.

Example: `(x * y).sum(0)` over 16 steps: each multiplies and sums, the last also adds the 16 slots.

## 6. Buffers

- **One for each value** that is loaded, stored or handed from pass to pass, of the tile's size, but with little room
  (below); and the tables of a softmax (maximum, sum), RMS norm (mean square) and layer norm (mean, variance, and the
  normalized tile), one vector a row.
- **A tile follows the loops that bring it a new value:** a sum in rounds not the loop of its reduction, the slots of a
  fold not the loops that are cut.
- **Two slots** let a copy, or another unit, work beside the passes: for a tile copied more than once, and for one that
  one unit writes and another reads, a matrix op's operands too. If not all fit, those that change most often come
  first; among equals as few as possible go back to one, and every such choice is priced. Of buffers that are alike in
  size and use, only the first or the last ones go back.
- **The order in a step:** loads for this step, then those for the next, each as the passes need them; for one pass
  tiles with two slots first, then a matrix op's operands, then the largest; stores as the passes make them.
- **A result** is stored on the step that finishes its tile; a slice of a tile is stored from it.
- **Tiles in flight.** With one, a step loads the tile of the next one ahead and stores what it makes. With two, the CPU
  sends a step while the units still work on the one before: a step loads only for itself, and the store of a tile comes
  a step later. A tile that is written again by then always has two slots.
- **A matrix kernel** always has two, so that the matrix ops of two steps overlap. **A vector kernel** is priced with one
  and with two, on every tile; the better one wins (section 7).
- **Little room:** a tile without room for a second slot of every buffer is also tried in two forms that need less, the
  second one if there is still too little:
  1. The result of the last round of a sum takes the place of the PSUM, and a vector sum over a cut K keeps one PSUM for
     all steps, as the toolchain's GEMV mapping does, not one for each. That one needs a fetch, and stalls 39 cycles
     for each vector of results.
  2. The result of a pass takes the place of a tile that nothing reads behind it, nor on a later step. The pass computes
     element by element (stages only) and reads that tile once, all of it; the tile holds no result, no piece of a cat
     and nothing loaded.
     The bank then reads and writes by turns, so the pass takes twice as long.
- **Room.** The cost model places the buffers in banks and says whether they fit, with what a fetch reads and a unit
  writes past the tile. Buffers that share banks are a group, and no groups take fewer banks than two: all buffers with
  two slots, with some of the others in what is left of their last bank; and the rest. If these two do not fit, it
  searches for no others.
- **Counters.** A kernel has 31: one for each unit it uses, each buffer that is loaded and each that is stored.

## 7. Search

- **The planner tells the cost model** each op's place, each pass's tiles and windows, each buffer's slots, and of each
  copy how far apart the elements of each dim lie in DRAM and on chip. The cost model does the rest: from these it sees
  what lies end to end on both sides, which is a request of the DMA, and what a copy swaps.
- **A request** for less than 64 bytes takes one cycle, in a load, a store and a swap. That is what the DMA itself needs.
  How much longer it takes hangs on the DRAM, and the planner does not assume a certain one. In a copy of the CPU, from
  DRAM to DRAM, it takes as long as one of 64 bytes.
- **An op of the CPU** inside a kernel waits for what it reads itself: it can run while a unit still makes what the next
  one reads.
- **The winner:** the plan with the least `bytes of DRAM traffic + bytes_a_cycle x cycles`, then the fastest, then the
  first. `bytes_a_cycle` is what a cycle is worth in this program: `--latency_weight` (5) x its traffic / its cycles,
  with nothing fused. A kernel planned alone takes 5 x the bytes that the DRAM moves in a cycle.
- **Skipping.** A tile that does not fit with one slot each is dropped first. One whose lower bounds, on the cycles (the
  array's rows, its copies, and for a vector kernel the dispatches that the CPU sends, one a step at least) and on the
  bytes, come to a larger sum than the best plan so far is not priced.
- **A given tile** can be asked for: to replay a decision, or to match another kernel's cut.
- **Not built, so on the CPU:** the statistics of a batch norm in training, 1-D and 3-D pools, a dilated pool.

## 8. Optional

Each only saves time or DRAM; a planner without them is right, but fusion then makes smaller kernels. The numbers are
what the programs of the last CI lose without it (cost model, cycles on average; worst program).

| | What | Loses |
|---|---|---|
| a | A cheap value (its pass has no fold, no whole trip and no piece of a cat) is computed again for each reader instead of stored | 0.14 %; resnet50 12 % |
| b | Repeated key heads: their batch dim steps around the rows, so a mask is loaded once | 0.15 %; gpt-oss 6 % |
| c | Permutes on chip, as a pass of their own | 0.11 %; nanowhale training 6 % |

## 9. Assumed hardware

The planner uses the features below as if the hardware had them. Today's hardware does not; it is to be updated. No plan
is refused, padded or priced higher because of one of them. `soc/` lies beside `src/`.

| The compiler assumes | Today's hardware |
|---|---|
| **Broadcast along the last dim.** A vector fetch spreads one element per row over consecutive lanes: a `[rows, 1]` value is read as `[rows, width]`, in whole vectors, with no expanded copy loaded, also where the rows are cut out of longer ones, as 4 of each 64. | A fetch fills the lanes from consecutive elements. |
| **A square root in stage 1.** The vector unit takes the root of each element, as `sqrt(v) + c` in one pass. | Only the reducer has a root, of a fold's results. |
| **Any number of reduction results.** `amax` over the rows of a `[547, 448]` tile gives 547 results, with no row added. A row itself must still be whole vectors of `reducer_lanes`. | The reducer writes only full vectors of results: at 64 lanes it waits for 29 more rows and stalls. |
| **A dot product of any length.** One pass multiplies and sums a row of any number of vectors, such as 129,280 elements (2,020 vectors of 64). | The reducer counts at most 1,023 vectors; a longer pass never ends. |
| **Every loop counter has 16 bits,** so a loop takes up to 65,535 steps, such as a permuted tile of 4,096 rows. | Older RTLs count the loops of a vector fetch with 11 bits: at most 2,047 steps. |
| **One pass of the reducer or the accumulator folds up to 65,535 vectors.** | Their counter, `reduce_count`, has 10 bits: at most 1,023 vectors. |
| **The vector unit fetches every dtype of `--vector_input_dtype`,** for a permute as for any other op. | An MX build's `VU_INPUT_TYPES` holds by default only the vector and the scale dtype, not the matrix unit's input dtypes (int8, FP4). |
| **The vector unit reads and writes `--accumulation_dtype`,** so every cast between it and `--vector_unit_dtype` runs there. | `VU_INPUT_TYPES` and `OUTPUT_DATATYPES` do not hold it when it is not the vector dtype, such as INT8's int24. |
| **`DTYPE_INDEX_WIDTH=2` on the FP8 64x64 build,** so its vector unit reads E4M3 (index 0), E5M2 (1) and BF16 (2). | The width defaults to 1 bit, which cuts BF16's index to 0 and decodes it as E4M3. |
| **A DMA copy swaps rows and columns of every width that the units take** (`--matrix_input_dtype`, `--vector_input_dtype`, the vector and the accumulation dtype). Any other width is priced element by element. | The DMA's transposers hold 4-, 8- and 16-bit elements (`soc/src/main/scala/VoyagerDMA.scala`); others are being added. |
| **A conversion to E4M3 saturates** at the largest finite value (240 for `fp8_e4m3_ieee`). | The vector unit's conversion does not saturate, so the chip differs on values out of range. |
| **A depthwise conv of any window runs on the depthwise unit.** | The unit's window is 3x3 (`DWC_KERNEL_DIM`), and the SoC is built without that unit. |
| **The outlier filter stops at a limit.** A block of the sparse matrix has room for the share of outliers that `max_pct` allows. Outliers beyond it stay in the dense part and are quantized with it. | The filter has no limit: it writes the outliers beyond the room behind the buffer (`vector_unit/OutlierFilter.h`). |
