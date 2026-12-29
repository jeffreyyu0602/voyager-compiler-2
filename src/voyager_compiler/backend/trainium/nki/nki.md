# The program in NKI

What `kernels.py` and `program.py` must hold for a program with its loop nests. All that has a choice was chosen by the
plan: the writer decides nothing. `planner/README.md` says what a slice, an own tile and a bank are. AWS's pages are the authority:
[`nki.isa`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/nki.isa.html), one page an instruction, and the
[Trainium2 guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/arch/trainium2_arch.html).

## Kernels and program

- **One NKI kernel** is a run of neighbouring kernels of the program. An op on tensors in DRAM ends it and is a statement
  of `program.py`, a branch of the model is an `if` there. The end of a layer of the model (`..layers.<n>`) ends it too: a
  trace marks the layers, and neuronx-cc then compiles one for all. Equal kernels are written once: the name is made of
  the text.
- **A kernel makes every tensor that it writes,** `nl.shared_hbm`, and gives it back. Where it writes a window of a tensor
  that is there before, it makes the window, and a statement behind it copies that in. Example: a prefill writes tokens 0
  to 1,023 of a cache of 1,152. A later kernel shares the NKI kernel if all that it reads of the tensor lies inside of the
  window, which it takes from there, or apart from it, which it takes from the tensor. Else the next NKI kernel begins
  with it, and reads the tensor with the window in it.
- **Between the kernels** `program.py` keeps each tensor by its name. A view or part of one is written out where it is
  used, so that it is taken of the tensor as it is then. An op writes a new tensor, or `copy_`s into a part.
  Ops of torchvision, such as `roi_align`, run here too: the file then imports it.
- **The engine** is named where the plan chooses it (`trainium.engine` on the dispatch): `scalar_engine`,
  `gpsimd_engine`; and `vector_engine` with one value a row. A number on any other tile leaves it to neuronx-cc, which
  can take ScalarE.
- **At the border** an int64 is an int32, a bool a byte, FP8 is `float8_e4m3`, for torch `float8_e4m3fn`.
- **A constant** of one element is a number in the instruction, if that takes one: those of pointwise ops and the copy of
  a cat do. Any other value of one element is a tensor.
- **Plain Python:** loops, `if`s and numbers only. A loop is `nl.static_range`; one whose end is read on chip
  `nl.dynamic_range`. A step's index, a slot and an offset are expressions of the loop's variables.
- **For the check** each kernel of an NKI kernel that has several is also written alone. The NKI kernel runs on the values
  of the program's loop nests; if it is over the limit, its kernels run alone, and their grades count: a long chain drifts by
  rounding.

## Tiles and access patterns

- **A tile** is an `nl.ndarray` for each slot, in the shape that the partitions hold: `nl.sbuf`; `nl.psum` one bank each.
  Own tiles of one shape are shared by the passes, but swaps have theirs: neuronx-cc refuses a bank that a swap and a
  matmul write.
- **An operand** is `.ap(pattern=[[step, partitions], [step, elements], ..], offset=..)`, with a few dims along a partition,
  as the instruction's page allows. It takes up to 128 partitions and starts where `planner/README.md` 1 allows. Example: rows 128
  to 255 of a tile whose partitions hold 8 rows of 2,048 start at column 2,048: `pattern=[[16384, 128], [1, 2048]],
  offset=2048`.
- **What is repeated** has a step of 0 along a partition. Along the partitions it is a copied tile, never a step of 0.

## Copies

- **`dma_copy` moves rows:** one instruction for each run of rows with one stride in DRAM, one for the rows behind the
  last whole 128, one for each repeat of a copied tile of several rows; long loads in pieces (`cost.md`, "One copy").
- **A padded load** sets each side that lies outside of the tensor (`memset` on GpSimd), or the whole tile where that is
  faster, then copies what lies inside, for each block of the loop its own; one that lies outside copies nothing.
  Example: a load brings 220 of 256 rows. The other 36 lie on partitions 92 to 127; 64 to 127 are set, since an
  instruction starts on 64, and the copy writes over the first 28. If columns lack, those of all rows are set.
- **Rows by position:** `.ap(.., vector_offset=positions, indirect_dim=0)`, on `src`, or on `dst` for a store, with
  `oob_mode.skip`: a position outside of the tensor moves nothing.
- **A number that only the chip knows** is a loop's end (`register_load` of a tile of one element, then
  `nl.dynamic_range`), or a place along the first dim of a tensor in DRAM: `.ap(.., scalar_offset=.., indirect_dim=0)`,
  with that loop's index or a tile of one element. Nothing else is computed from it: such a loop is traced once, so no
  slot can follow its index.
- **A copy keeps the dtype,** but for positions: uint32 on chip, int32 in DRAM.

## Instructions, for each 128 rows

An engine computes in float32 and rounds to the dtype of the tile that it writes. A number that BF16 is compared with is
rounded to BF16, as in PyTorch; any other stays as it is. Operands of one value a row are float32.

| What | Written as |
|---|---|
| GEMM, for each 128 of the reduction | `nc_matmul(dst, stationary, moving)`: `dst` is `stationaryᵀ @ moving`, so the rows of the result are the columns of `stationary`: `x`, or the weight if the features count rows. The first one overwrites, the others `accumulate` |
| two of these in FP8 | one with `perf_mode=double_row`; both operands have a third dim, the pair |
| conv; bias | one for each tap and 128 input channels, `moving` with the image's rows and the stride as steps; one with a row of ones |
| depthwise conv | `tensor_tensor` of the weights and a diagonal, for all taps at once; a matmul for each tap; `tensor_copy`, or `tensor_scalar` with the bias |
| what rides a slice | the op's own instructions, from the bank, a tile between two ops, or the tile that a value has gone to; one operand from PSUM |
| pad of a tile | a pass of its own: `memset`, then `tensor_copy`; the border of a padded tile that a pass writes into: one `memset` for each slot, ahead of the first load |
| swap | `nc_transpose` of 128 x 128 into PSUM; then `tensor_copy` on VectorE of all blocks there that make whole rows. FP8 lies there with a step of 2. Bools go through a tile of BF16: seen as FP8, TensorE would flush their 1 to 0 |
| pointwise op | two tiles: `tensor_tensor`; a number or one value a row: `tensor_scalar`; a function: `activation`; `reciprocal`; `where`: `select_reduce` if one side is a number or one value a row, else a copy and `tensor_copy_predicated`, which also takes integers and a single column, but no reversed predicate, and neither converts: a side of another dtype is copied first; `abs`: `tensor_scalar` with `operand0=None`; integers divided by a power of 2 and rounded down: `right_shift`, any other rounded division is the host's. No `divide` and no `mod`: neuronx-cc has none |
| two of `+`, `-`, `*` | one `tensor_scalar(data, op0, operand0, op1, operand1)`; in the nest it is one op, `trainium.tensor_scalar`, which says the dtype it gives |
| cast or copy alone | `tensor_copy`; between integers bit by bit, never through float32 |
| fold along the row; a mean | `tensor_reduce`; into float32, then `tensor_scalar` |
| fold over the steps of a dim | `tensor_tensor`, the first one of two steps; a sum in float32 until the last one |
| sum of rows | `nc_matmul` by ones, in the dtype of the rows: float32 goes only with float32 |
| variance of a group | the mean's square less the mean of squares, then `minimum` with 0: for a group of equal values rounding turns the sign, and the root gives NaN |
| moments | `bn_stats` for each 512 columns, then `bn_aggr`: mean and variance. For an RMS norm one more adds the mean's square. The epsilon is the `bias` of the root |
| softmax | `tensor_reduce` for the maximum, negated; `activation(exp, bias)`, which also gives the sum of each row; `reciprocal` of the sum; `tensor_scalar` |
| `topk`, 8 at a time | `max8`, then `nc_match_replace8`, which finds the positions and takes the values out. The scores are float32, the positions uint32; a row has 8 to 16,384 elements: behind fewer stands the lowest number |
| scores of an attention | `tensor_scalar_reduce` with the maximum; with the keys behind a row dropped `range_select`; `activation(exp, scale, bias)` with the sum; `o * alpha + pv` in one `scalar_tensor_tensor` |
| numbers made on chip | `iota`; a diagonal, or the groups of a norm: `memset` and `affine_select`, which compares with `greater_equal` or `equal` only. Set once, ahead of the first load |

Every kernel must pass neuronx-cc: the CPU simulator takes forms that it refuses, such as reading partitions of a bank
that nothing has written. The writer itself stops, with the instruction, if an access pattern leaves its tile or
goes on from one partition to the next.
