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
- **Its GEMMs** (scores with scale and mask, context, and the same for a split cache) are planned as kernels of their
  own, whole.
- **Price:** the estimator's count of the nest. Tiles are counted in the order of a lower bound, until it cannot win.
  Then the winner as for any kernel. The first bound is the busiest unit's work and the bytes of query, key, value and
  output. The second one is asked for only if the first can win: the count with copies that take no time. What the
  loads do, such as a slice, changes nothing in it, so all the kernels that fusion tries for one attention share it.
- **Any number of batch dims,** also none.
