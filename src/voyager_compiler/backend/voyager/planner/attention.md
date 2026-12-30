# Flash attention

`scaled_dot_product_attention` and its block-scaled form are a kernel alone. The nest builder owns the passes and
buffers (`backend/voyager/attention.rs`); the planner chooses the tile, the plans of its GEMMs and the banks.

- **Tile:** rows x keys, in whole `R` and `C`. With a causal mask the rows of a tile lie in one head. Batch dims step
  one by one outside, then rows, then keys.
- **Loads** permute, slice and pad query, key and value. Heads are padded to whole `R` and `C`. Those of the value may have
  another size than those of query and key: the context and the output have it too.
- **Passes** of the vector unit take whole vectors: one value for each of 5 rows is held as 64, and 5 rows of a head of
  48 are computed as 5 of 64. The store takes the head's own.
- **Grouped queries** count as more rows: 32 query heads on 8 key heads of 1,024 rows are 8 heads of 4,096.
- **Dtypes.** Scores, running maximum and sum are kept in the accumulation dtype if that is a float; probabilities in
  the dtype their GEMM reads.
- **Quantized probabilities** are `exp(score - running maximum)`, and the output is divided by the row's sum at the
  end, which is known only behind the last block of keys. The op (`sdpa_mx`) quantizes the finished probabilities, so
  the two round different numbers and differ in 64 bits, too. Neither is closer to the unquantized attention in all
  schemes.
- **The running maximum** of a row is the first block's own maximum. A later block writes its own beside that so far,
  into the other half of the same tile, and the accumulator folds the two columns: the larger of both, exactly, as the
  op has it. So a row keeps its maximum through a block that hides all its keys, whatever its scores, and takes that of
  the first block that shows it one. A single row has the larger of two numbers from the CPU.
- **Slots:** two; the running maximum three; the output, a row and the shrink factor one.
- **The keys and values of a head** are priced both ways: two slots that every step loads anew, or a slot for each
  block of keys, loaded once for the first rows of the head that see it. The second moves less and needs room for the
  head; it is not tried where the rows of a head are one block. Kept in one block, they are loaded when their head
  starts, not ahead: the step before still reads the slot.
- **A mask** has the tile's shape, or 1 along a dim it has only once, which the fetch repeats. A causal mask is one bit
  an element or the scores' dtype, as the build says; only a step with a key to hide loads it and adds it. The running
  maximum starts at the lowest finite number, so a row whose keys a mask hides all, with any finite number, gives the
  mean of the values and not 0 / 0.
- **A causal mask on tiles of as many rows as keys** hides keys on the diagonal alone, where its block is the same for
  all steps: it is loaded once.
- **Its GEMMs** (scores with scale and mask, context, and the same for a split cache) are planned as kernels of their
  own, whole.
- **Price:** the estimator's count of the nest. Tiles are counted in the order of a lower bound, until it cannot win.
  Then the winner as for any kernel. The first bound is the busiest unit's work and the bytes of query, key, value and
  output. The second one is asked for only if the first can win: the count with copies that take no time. What the
  loads do, such as a slice, changes nothing in it, so all the kernels that fusion tries for one attention share it.
- **Any number of batch dims,** also none.

## In a training step

The attention is `sdpa_forward` and its backward `sdpa_backward`, each a kernel alone. The nest of the backward is
`backend/voyager/attention/backward.rs`.

- **The forward** is the kernel above. At the end of a block of rows it also stores the largest score `m` of each row
  and its sum `l` of `exp(score - m)`: from where the softmax left them or, kept in another dtype, behind a cast.
- **The backward** walks the same blocks of rows and of keys, and skips the same keys behind a causal row. A step:

  | | Unit | Computes | Tile |
  |---|---|---|---|
  | 1 | array, vector behind | `S = scale * K Qᵀ + mask` | keys x rows |
  | 2 | vector | `P = exp(S - m) / l` | keys x rows |
  | 3 | array | `V Gᵀ`, the gradient of P | keys x rows |
  | 4 | vector | `dS = scale * P * (V Gᵀ - D)`, where S was | keys x rows |
  | 5 | array, then vector | `dV += P G` | keys x head |
  | 6 | array, then vector | `dK += dS Q` | keys x head |
  | 7 | array, then vector | `dQ += Kᵀ dS` | head x rows |

  `G` is the gradient of the result, `D` of each row the sum of `G * result` over the head, computed when a block of
  rows starts.
- **Scores lie as keys x rows.** A row's `m`, `l` and `D` are then one row of the tile, which a fetch repeats for each
  key, and the gradients of key and value come out as they are stored. That of the query comes out swapped, and its
  store swaps it back.
- **Two orders.** Query, key and `G` are each read as the rows of one GEMM and as the weight of another: a load
  brings each in both orders.
- **What stays on chip:** S, P, dS and the gradient of the query for a block; the gradients of key and value for a
  whole head of the key. A block of keys gets its first part straight from the GEMM, later ones through a tile and an
  add. dQ is stored behind the last block of keys of its rows, dK and dV behind the last rows of their head.
- **On codes** (block scales) every GEMM multiplies codes, each operand quantized along what the GEMM sums over.
  Query, key, value and `G` come so from kernels ahead, each in the two quantizations of its two GEMMs, with their
  scales; `G` also as it is, for `D`. Three passes of the vector unit quantize in the kernel: P along the rows for
  step 5, dS along the rows for step 6 and along the keys for step 7. P and dS stay as floats beside their codes.

  | GEMM | Left, blocks along | Right, blocks along |
  |---|---|---|
  | 1 | key, head | query, head |
  | 3 | value, features | `G`, features |
  | 5 | P, rows | `G`, rows |
  | 6 | dS, rows | query, rows |
  | 7 | key, keys | dS, keys |
- **A head whose gradients of key and value have no room on chip** has them summed in DRAM instead: the tiles hold
  one block of keys, a step loads the block that earlier rows have added to (the first rows that see it load
  nothing), adds its part and stores it. Both ways are priced for every tile; in DRAM each step pays the load and the
  store of two blocks.
- **Slots:** two for what a load brings, for dQ and for a block summed in DRAM, one for all else.
- **The keys and values of a head** stay on chip or not, by the price, as in the forward; the key in both orders.
- **Refused,** so that `transform()` writes the attention and its backward as GEMMs and a softmax, with a warning: rows
  that fill no vector; heads that are padded on chip; an operand or a result in another dtype than the scores; a mask
  of the model on a tile of several heads; a GEMM that the array does not take. On codes the CPU runs the op instead,
  and these are refused too: a tile that cuts a block of a scale; codes of a table.
- **Price.** Each pass of the vector unit is priced by itself: the row sum, the probabilities, the gradient of the
  scores, the three quantizes and the three adds. A pass runs at the pace of its vectors unless tiles that it streams
  share a bank, which gives one word a cycle; a value a row counts once for each key, and an add reads and writes its
  gradient. The placement gets the same passes, each with the words it asks of every tile, beside the array's GEMMs,
  so it keeps the tiles of one pass apart where it can. The quantize along the keys is two launches, the scales of
  the blocks and then the codes (RTL: `vector_unit/VectorPipeline.h`, `run_stage_3`, which finds scales along the
  lanes alone). The lower bound is the array's five GEMMs of each step.

Example: Llama 8B, 32 query heads on 8 key heads, 1,024 causal tokens, 128 a head. Per key head 4,096 rows; a tile of
256 rows x 128 keys has 16 x 8 blocks, of which the rows see 640 in all 8 heads. dK and dV of a head are 1,024 x 128
each.
