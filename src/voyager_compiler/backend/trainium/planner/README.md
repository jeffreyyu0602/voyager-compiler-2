# The Trainium planner

Takes one kernel, a region of the IR chosen by fusion. Gives its best *plan*: tile, loops, passes, buffers, copies and
cost; or the reason why there is none.

**A rule that is not here does not exist.** Change the rule first, then the code. What both planners do alike stands in
[Voyager's rules](../../voyager/planner/README.md); section 8 lists those that hold. This file says what differs. AWS's
Trainium2 guide for NKI and the pages of the `nki.isa` instructions are the authority on the hardware.
[`attention.md`](attention.md) is flash attention, [`cost.md`](../cost/cost.md) the price of a plan.

`P` = 128, the partitions. A *row* lies on one partition. A *bank* is 2 KB of PSUM on every partition: 512 float32. A
*pass* is the instructions of one op, or of a matrix op and what rides it. *Refused* means this tile; a kernel whose
tiles are all refused has no plan. A case that is not built is refused with its reason and never crashes.

## How it plans

```
kernel
  │ once per kernel
  ├─ 1. moves:   as on Voyager, but for what a DMA here cannot do                 (section 2)
  ├─ 2. loops:   as on Voyager                                                    (8)
  ├─ 3. tiles:   every tile and order of the loops that keeps the limits          (5)
  │ once per tile
  ├─ 4. passes:  each op's instructions; what rides a matrix op                   (3, 4)
  ├─ 5. layouts: how each tile lies; drop it if an operand is not where it is read   (1)
  ├─ 6. buffers: slots; drop the tile if on-chip memory or PSUM is too small      (5)
  ├─ 7. price:   the busiest engine and the copies                                (cost.md)
  └─ 8. pick:    the best of all tiles                                            (6)
```

Example: `rms_norm(x @ W + res)`, BF16, `x` and `res` `[4096, 2048]`, `W` `[2048, 2048]`.
1. and 2. The load of `x` swaps its dims, as TensorE wants the reduction on the partitions. Three loops.
3. One of the tiles: 128 rows x 2048 features x 1024 of the reduction, so 32 x 2 steps.
4. First step: the matmul, into PSUM. Second: the matmul added to it, `+ res` as it leaves PSUM; then the norm.
5. All tiles in rows; the norm's weight, one row, is copied onto all 128 partitions.
6. Two slots for `x`, `res`, the result, and `W`, which hold both its tiles; four banks for the sums.
7. and 8. 0.494 ms; the three ops apart take 0.645.

## 1. The core

| Engine | Computes |
|---|---|
| TensorE | matrix ops, and *swaps* of a tile's last two dims. Floats only: an integer tile is cast before it is swapped |
| ScalarE | `exp`, `log`, `sqrt`, `rsqrt`, `sigmoid`, `silu`, `gelu`, `tanh`, `relu`, `softplus`. It also issues the stores |
| VectorE | all other arithmetic, compares, selects, copies, reductions along a row |
| GpSimd | numbers made on chip (`iota`) |
| host | what the table in section 4 does not list, with a warning that names it; a cast to an integer or a bool; scalars of the program |

- **One instruction** works on up to 128 rows, one on each partition, and reads every operand on the partition it writes
  to. Only a swap or a DMA brings a value to another partition. It starts on partition 0; up to 64 rows also on 64, up
  to 32 on any multiple of 32.
- **PSUM** has 8 banks. TensorE writes nowhere else: matrix ops in float32, swaps in their own dtype. Every engine but
  GpSimd reads it, but an instruction reads only one operand from it: `a * b` of two GEMM results copies one out first,
  and `y + y` of one that is not stored runs in a pass of its own.
- **Dtypes:** BF16, float32, and FP8 as `fp8_e4m3_ieee`. An int64 is held as int32, a bool as a byte. MX is not built.
  The host computes what is in float64.

**How a tile lies,** decided once for each buffer:

| | Which tile | Partition `p` holds |
|---|---|---|
| *in rows* | any other than those below | rows `p`, `p + 128`, ..; the last dim is one row, the dims before it count rows |
| *channels* | maps `[batch, channels, rows, columns]` of a conv, pool or group norm | channel `p`, `p + 128`, ..: the first two dims count rows, the positions lie along them |
| | a value for each channel, again for each image of a batch; the positions of a gather | one element |
| | a loaded tile that is reduced over its second to last dim | that dim and the last lie along the row |
| *cut* | all tiles of a kernel of pointwise ops, cats and RMS norms of a tile of one row, each as large as the result or of one element | the `p`-th even part of the elements |
| *copied* | a tile of fewer rows than those it is read with | row `p % rows` |

- **Cut** over the most partitions that divide the tile and give each a part of one run in DRAM, or whole runs, in every
  tensor. Windows and pieces of a cat along the last dim are cut too, if each partition has whole rows. A tile that can
  be cut is priced in rows as well, and the cheaper way counts: a cut can take a DMA for each row. No tile is cut if a
  load pads or swaps one of them.
- **Tiles of one shape in a pass** lie alike. A copied tile whose rows are not where they are read is refused. Example:
  `[16, 1, 64] * [16, 128, 64]` runs with one of the 16 a tile, not with two. TensorE writes each row of a GEMM or a
  swap once, so such a tile is never a copied one, nor is that of a group norm; a sum by ones is. Any other copied
  tile is computed on each partition that holds it, as the `topk` of one row that 8 partitions read. A load can bring
  it some of its rows, as those that are no padding.
- **One value a row,** read for a whole row, has a step of 0. Pointwise ops and reductions take it so; a softmax, a norm,
  a pad or a plain copy does not: refused. A sum of rows that are repeated is refused too.
- **A view or permute inside the kernel** is free if every element stays on its partition; a swap is a pass; any other
  is refused. Example: `[8, 128, 64]` seen as `[1024, 64]` is free, permuted to `[128, 8, 64]` it is refused.
- **A window of a tile** takes any columns, also with a step; rows only from a multiple of 128 on.

## 2. Loads and stores

- **A load moves whole runs,** never single elements: of `x[..., ::2]` it loads the whole rows. So it slices, permutes,
  pads and repeats, as long as the last dim stays last. To pad, it sets what lies outside first.
- **A swap of the last two dims** ahead of the first op still belongs to the load: the tile lands as stored in a
  *staging* tile, with as many slots, and TensorE swaps it. Several matrices in one tile must have sizes in whole 128s:
  4 heads of 128 can be swapped, 4 heads of 96 cannot, though a GEMM reads them as 384 features. So are 8 heads of 16
  that are repeated three times: each repeat is a matrix.
  An op that wants more than the last dim of the swapped tile on one partition is refused.
- **A permute that cannot get to a load,** as a layer norm stands ahead of it, stays where the elements have fewest
  bits: behind a `quantize`, not ahead of it. TensorE swaps no integers. Bools it swaps as numbers of BF16, and bools and
  integers it adds up as floats: V to copy them into a tile of their own first.
- **A store** permutes if the last dim stays last; a swap ahead of it is a pass. Rows of the swapped tile that lie
  apart in the result are stored apart.
- **A row in many pieces** is copied, too, as of a weight cut in its features; each piece costs (`cost.md`). A DMA takes
  up to 5 dims on each side: the partitions, the blocks of 128 rows, and up to three along a row, or four if there is
  one block. Else the tile is refused. Example: 14 x 14 pixels stored as 7 x 7 patches of 2 x 2 take four.
- **A tile of more than 128 rows** whose rows do not lie one stride apart takes a copy for each step of its outermost
  dim. That dim's rows divide 128 or are whole 128s, else refused.
- **A copy counts its place** along a dim by the loops of that dim, the outermost first. The loop of the reduction runs
  inside of all others. So a dim whose outer part is the reduction, and whose inner part is cut as well, is refused:
  channels and rows seen as one dim, beside a conv that sums over the channels.
- **A cat** is joined in one buffer, its dim held whole: loaded pieces go anywhere, computed ones to a window as in
  section 1, if their pass has them in the rows of the piece. It is there on the steps on which all its pieces are, and
  refused if they have none together. Only if one buffer is refused, it is computed piece by piece. A piece that its
  load pads is refused in the one buffer: what lies outside is set for the whole tile.
- **A result can lie in a cat in other rows** than its tile has, with a copy for each part of a row: 5 rows of 512 as 2
  of 1,280. Not if the cat's rows are shorter and do not divide the tile's, as 64 of 3 and 6 of 32: the host joins them.
- **Every result is stored.** A plan without a store for one is refused, as of a result that only moves make of an input.
- **A piece of a cat** whose rows lie on partitions apart, as those of `cat(.., 2)` seen as `[1, 3 * 7, ..]`, takes a copy
  for each row.
- **A gather** (`embedding`, an index along the first dim; along another the host does it) is a kernel alone: load up to
  128 positions, one a partition; count negative ones from the end; one copy brings row `positions[p]` of the table to
  partition `p`; store. The table can be a part of a tensor: some of its rows, or of each row some columns, also with a
  step, as a value has that lies in a `stack`. The copy reads it in DRAM, so a table that the kernel moves, repeats or
  makes is refused.
- **One element:** a constant is a number in the instruction; anything else is loaded once, onto every partition. An
  operand of one value a row is read in float32, so any other is copied into an own tile first; but the condition of a
  `where` is read where it lies, again and again.

## 3. GEMMs and convs

- **All GEMMs run on TensorE,** those of one row too. It reads `x` as `[reduction, rows]` and the weight as
  `[reduction, features]`; `transform()` stores the weights so. The result is `[rows, features]` or, if its layout says
  so, `[features, rows]`. A single row of `x` needs no swap: its copy puts one element on each partition.
- **Slices.** One matmul gives 128 rows x 512 columns of the result, in PSUM, and sums over 128. So a tile is worked
  through in slices of 128 x 512, each with a matmul for every 128 of the reduction. In FP8 one matmul takes two of
  these at once, if both are whole; not two taps of a conv, whose elements lie too near. Several matrices in one tile
  have whole 128 rows each. If an op behind views the result split, a slice holds whole blocks of the view. A bias is
  one more matmul of each slice, on the first round.
- **A cut reduction is summed in PSUM:** each slice of the tile keeps its place from the first round to the last, a bank
  of its own, or if there are more than 8 slices one beside others in a bank, as many as fit. Example: 1,408 features
  that count rows, by 256 tokens, are 11 slices in 6 banks. A tile that needs more than 8 is refused. If the reduction
  is not cut, four banks take turns.
- **What rides.** Pointwise ops behind the matrix op run on each slice as it leaves PSUM, on the last round, in the same
  pass, but no `where`, which writes only the dtype that it reads. An op that needs a whole row, a reduction or a swap
  ends the ride: it and all behind it run on the finished tile in passes of their own, on the last round. So does one that
  takes only some rows, as of `y[:, 0]`, needs a row on other partitions, or reads a column several times. If nothing
  rides, each slice is copied out. An op that rides writes straight to the tile that alone takes all of its result. Else
  each tile gets a copy of the slice, or of its part. A cast of what is stored itself copies that tile behind.
  An instruction reads one operand from PSUM: an op that reads the sums twice, as `y + y`, `y * y` or a square, which
  is written as that product, rides only if the sums go to a tile too, where it reads them.
- **If the features count rows,** the slices cut the rows of the GEMM anywhere. A tile with more of these than a bank has
  columns rides only with operands that have all of them, not with one that repeats some.
- **What reads nothing of the matrix op** runs ahead of the last round, so that it does not end the ride. Example:
  `a * cos + (a @ R) * sin`: `a * cos` first; then the matmul, and `* sin`, `+` ride. What the operands need may be any
  op; it runs on their tiles, whose rows are the reduction's.
- **A crop** of padded features rides: the last tile is stored cut.
- **A pad of what the kernel computes** costs nothing: the pass ahead writes straight into the padded tile, whose border
  is set once, ahead of the first step. For that only the pad reads the value, no loop cuts a padded dim, and no pass
  writes over the tile. Example: a softmax over 1,500 keys goes into rows of 1,536. A computed row stays one: 3,136
  elements that a matmul wants as a column go into a row of 3,200, which is swapped then. Else the pad is a pass: V to
  set the tile, V to copy. It is refused if it brings a row to another partition, as three rows ahead do: no
  instruction starts on partition 3.
- **Stacked linears.** An op that reads one part runs on that part of a slice. An op that reads two, also behind others
  that ride, rides only if one slice holds both: with blocks of 128, or if the result is no wider than a slice. Each
  part's share of a tile is loaded by a copy of its own, and starts at a multiple of 128 if the features count rows.
- **A `block_gemm`** (experts) is a kernel alone: the plan of one block, up to 128 rows by one expert's weight, in a
  loop whose end is read at run time. Rows are gathered and scattered by their positions, whole and as they lie: no slice
  or permute shares the kernel. A result that the kernel gives twice is scattered twice.

**A conv** is a GEMM with channels for features and positions for rows; its result is `[channels, positions]`.
- **Dense:** a matmul for each tap of the window and 128 input channels. A slice is 128 channels x as many whole output
  rows as 512 positions hold; a longer row is refused. The weight is stored `[in, height, width, out]`. Channels are not
  padded to 128. Pointwise ops ride; no view, move or cat behind.
- **Only a load pads, repeats or crops an image.** So an op stands ahead of a conv or a pool, in its kernel, only if that
  has no padding and reads the whole image of the op, each element once.
- **Depthwise:** for each 128 channels and tap a matmul by a diagonal matrix of the weights, made on chip; the bias is
  added in the copy out of PSUM. Ops around it are passes. Any other conv of groups runs on the CPU.
- **Pools** are kernels alone: a maximum with a set size that rounds down, or a mean of the whole map. All else runs on
  the host.

## 4. All other ops

The table is one function in the code, `instructions::of`. The planner, the price and the writer read it. For each 128
rows, with `V`, `S`, `T` for the engines. *Own tiles* are 128 rows of float32, two slots, and count as room; those of
pointwise ops have the row's columns, up to 4,096.

| Op | Instructions | Own tiles |
|---|---|---|
| pointwise op, `dequantize`, reduction along the row | 1 V, or 1 S for a function of section 1 | |
| two of `+`, `-`, `*` in a row, of as many elements, each with a number or one value a row beside its tile, the first read by the second alone | 1 V, in one pass; on ScalarE only `*`, then `+`, with numbers | |
| divide | reciprocal V, multiply V | the reciprocal |
| `quantize` to FP8 | V times the reciprocal, V clamp | the quotient |
| `sin`, `cos`; `where` | 5 V to come into one turn, S; 2 V, or 1 V if one side is a number or one value a row, but not for a single column; 1 V more if the side that holds has another dtype | 3 of its size; that side |
| cast, view | none; a copy V if nothing else is in the pass | |
| softmax; `log_softmax` | V maximum, S `exp` with its sum, V scale; S `log` as well | 2 columns, the row |
| layer norm; RMS norm along the row, which has all dims that it normalizes | V moments, S `rsqrt`, V scale, V shift; no shift | 6 columns for each 512, 3 more |
| RMS norm down the partitions, for each 512 columns | S squares, 1,024 rows at once; T sum; V mean; S `rsqrt`; V scale for each 128 rows | the squares, the factor, 128 columns of ones, 4 banks |
| RMS norm of one row, cut | S squares and sums, T sum over the partitions, V, S `rsqrt`, V scale; one after the other | the squares, 3 columns |
| group norm: a tile is whole images, up to 128 channels of them together, in whole groups | V moments of each channel, T mean over its group, V variance, not below 0, S `rsqrt`, V scale | moments, 2 matrices of 128 x 128 |
| sum, mean of all rows into one | T by a column of ones for each 512 columns, V copy | the ones, 2 banks |
| sum, mean, maximum, minimum over the second to last dim, loaded: along a row the folded dims lie ahead of the kept ones | V for each step of that dim | |
| `topk`, `max` with positions | V `max8` and V replace for each 8 values | the row, values and positions |
| a swap | T for each 128 x 128, V copy out for each tile of PSUM | section 5 |
| maximum pool; mean of a map | V for each tap; V sum, V scale | -; 1 column |

- **One op, one pass,** in program order. Its result goes to a tile, unless it rides a matrix op.
- **ScalarE takes the sums out of PSUM** if every op that reads them has only a number beside them (`x * c`, `x + c`,
  `dequantize`; a copy too), VectorE has other work in the pass, and ScalarE has none. It then runs beside VectorE. Llama's
  eager `q @ kᵀ * c + mask`: 388 us by the price, 719 without, 396 on the Trn2.
- **A chain that rides** holds the values between its ops in own tiles, as many as live at once: two to four, else refused.
  Example: a rotary embedding, `a * cos - b * sin` and `b * cos + a * sin`, holds three.
- **A softmax, a norm and `topk`** run along the last dim, a row of their own: `[1, 2048]` seen as `[16, 128]` is refused,
  as its 16 rows lie on one partition. So is one behind a conv, whose row is a whole map.
- **A row longer than its partition holds** is cut by `transform()`: parts of a softmax, a reduction or a `topk` first,
  then their results.
- **A fold along a row** takes its first dims, or all: of `[8, 64]` in a row the 8. With another dim ahead of it, as in the
  `[2, 8, 64]` that a conv reads as one image, it is refused.
- **Ahead of the planner,** `transform()` joins the folded dims, cuts a reduction of a few long rows so that every
  partition has a part, and writes a group norm of more than 128 channels a group, or of images longer than a
  partition holds, as reductions and a scale and shift of each channel.
- **Any other reduction across rows** of a value the kernel computes is refused; fusion then gives it a kernel, where it
  is loaded in an order that fits.

## 5. Tiles, buffers, room

- **A tile's size** divides its loop. The reduction of a matrix op, and the dim that counts its rows, are cut in whole
  128s if the loop has them; anything else as it likes, since the price shows that a few rows cost as much as 128. Of
  folds only the reduction of a matrix op is cut. At most eight dims are cut at once. A gather's tile has up to 128
  positions along their last dim, one along the others, and whole rows of the table.
- **A slice of a dim that the loops cut** is whole tiles or lies in one. Only a store takes parts of several.
- **A tile is written over** by an op that reads it for the last time, if the loads and passes that use it all run on the
  same steps.
- **What a sum of several steps gives** is there on the last one. An op that also reads the blocks of these steps, as
  `x * x.sum()`, is refused.
- **Slots.** Two for a tile that is copied more than once, one for any other: passes run one after the other, and
  Neuron's compiler orders the work. If they do not fit, the tile is refused. If that leaves a kernel without a plan, its
  tiles are tried with one slot each. Example: a layer norm of 8,192 float32 with its weight and bias.
- **On-chip memory** of a partition: for each tile, slots x blocks of 128 rows x bytes of a row; one that no copy moves
  counts from its first write to its last read. There are 224 KB on Trn2. Neuron's compiler takes 16,392 bytes; 48 KB
  stay free for the first loads of the next kernel, else it spills.
- **PSUM:** the sums, what the instructions of section 4 need, and the swaps, which share up to four tiles for each
  dtype, of whole blocks of 128 columns, as large as the rest allows; no room for one block: refused. A tile there lies
  in one bank. An element of 8 bits takes 2 bytes.

## 6. The pick

Voyager's rule picks among the tiles that fit. They are tried from the lowest bound on their cost up, and the search ends
when the best plan beats the next bound.

- **What the bound counts.** Its bytes: each result and each other op's input once, and an operand of the matrix op
  again each time a loop outside of its own goes on, if its own bring more than two blocks. Of a conv's image that is a
  row for each window, less those that are padded. Its time: the first access, and the matmuls of all steps with one copy
  of each tensor beside them, or all copies if these take longer. A GEMM of one row counts all matmuls but the last or
  half of the copies, as two of its copies can run at once.
- **Why no plan costs less.** A tile has at most two slots, so a third block replaces one that is needed again. What
  else a plan does (vector work, copies that wait for each other, halos) only adds to this.

The plan says each pass's ops and tiles, each buffer's slots and layout, each copy's staging tile. The rest follows from
`instructions::of`. Neuron's compiler places buffers and waits, so there is no address, bank or counter.

## 7. Optional

Each only saves time or DRAM; a planner without them is right. The numbers: what the programs lose that need it most.

| | What | Loses |
|---|---|---|
| a | *Cut* tiles; else all lie in rows (section 1) | modernbert 10 %, convnext 1.6 % |
| b | A cat joined in one buffer; else in pieces (2) | modernbert 6 % |
| c | A sum of all rows by TensorE; else a kernel of its own (4) | convnext 1.9 %, and 8 % more DRAM |
| d | A window with a step, or of an input that is also read whole (1) | modernbert 1.2 % |
| e | What reads nothing of a matrix op runs ahead of its last round (3) | Llama 0.8 % |
| f | An attention's constant mask added in PSUM (`attention.md`) | smolvla's vision part 15 % |
| g | The queue of a one-row GEMM (`cost.md`) | Llama's decode 0.7 %, on a Trn2; the others by the cost model |

## 8. What holds of Voyager's rules

Named by their first words. All other rules of that file are Voyager's alone, its section 2 whole.

| Section there | Holds | But for |
|---|---|---|
| 1 | Batch dims step one by one; a conv's input tile; a cut reduction is summed in rounds | codes, scales |
| 3 | all | what section 2 here says of loads, stores and cats |
| 4 | all | a tile's size: section 5 here; a swap holds no dim whole; a matrix op is not computed twice: refused |
| 5 | several readers; views and casts; the steps of a pass; around a matrix op | |
| 6 | one for each value; a tile follows the loops; a result | the tables of a softmax or norm |
| 7 | the winner; a given tile | |
