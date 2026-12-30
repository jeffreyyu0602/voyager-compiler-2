# Flash attention

`scaled_dot_product_attention` is a kernel alone, with a fixed schedule. One function lists its units; the price adds
them up and the nest builder writes them. Query and key lie as `[head size, tokens]`, the value as
`[tokens, head size]`, so what a GEMM sums over is on the partitions. A load permutes, slices, pads and swaps to get
there.

- **Tile:** query rows x keys, each a divisor in whole 128s, or all of them. With a causal mask, or several tokens a
  head, its rows lie in one head. Key and value of a head are on chip whole. The head is not padded.
- **Grouped queries** count as more rows: 32 query heads on 8 key heads of 1,024 rows are 8 heads of 4,096.
- **A unit** is 128 rows of a query tile and one key tile. With a causal mask it takes only the keys up to its last row,
  in whole 128s. The query tiles of a head, and their units, run in order: for each key tile all blocks of rows.

  | | Engine | Does |
  |---|---|---|
  | 1 | TensorE | `Q Kᵀ` into PSUM: for each 512 keys and 128 of the head a matmul |
  | 2 | VectorE | a bank of scores out, with the maximum of each row; then the maximum of the banks, and of the key tiles so far |
  | 3 | GpSimd | the bias, `-scale * maximum` |
  | 4 | ScalarE | `exp(scale * scores + bias)`, with the sum of each row |
  | 5 | TensorE, VectorE | swap P, 128 keys at a time, into half a bank; copy it out |
  | 6 | TensorE | `P V` into PSUM: for each 128 keys a matmul |
  | 7 | VectorE | first key tile: `o = pv`; later: `o = o * alpha + pv`; last: `o / sum` |

  Behind the first key tile also `alpha = exp(scale * old maximum + bias)` on ScalarE and the running sum on VectorE.
- **Overlap:** step 1 of a unit is issued before step 5 of the unit before it. The next query tile, key and value load
  beside.
- **Masks** count `1 / scale` times ahead of the scaling, so `transform()` raises their values to the lowest that stays
  finite then: with minus infinity a row whose keys are all masked would give NaN. Causal: step 2 drops the keys behind each row
  (`range_select`). Another mask has one row for all, or a row for each query, loaded with its tile: step 2 adds it, and
  takes the maximum in an instruction of its own. If it is a finite constant of BF16 and `1 / scale` is exact in BF16, a
  matmul by the identity adds it in PSUM instead.
- **One token a head** (decode): the queries are loaded as rows and swapped; the output is stored as rows.
- **The nest:** a loop over the heads of the key, in it the units of a head one by one, a dispatch for each step and
  bank. The first matmul of a unit stands ahead of steps 5 to 7 of the one before, across heads too.
- **Refused:** values of other features than the keys have; a mask of its own for each head if a head has one token; a
  pad of heads; a slice of the output; other ops in the kernel; ahead of an operand a repeat, and behind a pad anything
  but a permute.
- **Two GEMMs and a softmax** make up, by `transform()`, an attention with a head of more than 512 elements, which is wider
  than a bank, and the first two of the refused ones, if they are not quantized.
- **An output wanted as `[head size, tokens]`** is swapped before its store.
- **Buffers,** two slots unless noted. Float32: scores, a column each for maximum, bias, sum and alpha (one slot if
  there is one key tile), `o` (1, if there are several). In the value's dtype: P and its swap, and `o / sum` ahead of
  the output's swap (1). Then query, key and value; output; the mask's rows (as many slots as it has tiles, if that is
  one or two and all heads share it: each is then loaded once); a staging tile (1) for a query or key that is swapped.
  PSUM: a bank for each 512 keys, two halves for the swap of P, two tiles of the head's width for `P V`, and one for
  each other swap.
- **Price:** a unit takes as long as its busiest engine, but at least steps 2 to 4 one after the other. Steps 1 to 4 of
  the first unit and 5 to 7 of the last overlap nothing. The copies are those of any kernel (`cost.md`), a padded one sets
  what lies outside too.

Example: 1,024 causal rows, tile 1,024 x 1,024: 8 units a head; unit `i` takes `128 (i + 1)` keys, together 12 matmuls
for `Q Kᵀ` and 36 for `P V`.

## In a training step

The attention is `trainium.sdpa_forward` and its backward `sdpa_backward`, each a kernel alone
(`planner/attention/backward.rs`, `nests/attention/backward.rs`).

- **The forward** is the kernel above. Behind the last key tile of its rows a unit also keeps
  their largest score, scaled as the op has it, and their sum ahead of its reciprocal; both
  are stored with the output, in float32: the numbers that the engines subtracted and divided
  by, which bf16 would not hold.
- **The backward** has the attention's units: 128 rows of a query tile on one key tile, and a
  causal unit takes the keys up to its last row. TensorE sums over the partitions, so each
  matmul wants what it sums over there:

  | Matmul | Sums over | On the partitions x 128 | On the partitions x up to 512 | Gives |
  |---|---|---|---|---|
  | `S = Q Kᵀ` | head | query, `[size, rows]` | key, `[size, keys]` | `[rows, keys]` |
  | `dP = G Vᵀ` | head | `G`, `[size, rows]` | value, `[size, keys]` | `[rows, keys]` |
  | `dV += Pᵀ G` | rows | P, `[rows, 128 keys]` | `G`, `[rows, size]` | `[128 keys, size]` |
  | `dK += dSᵀ Q` | rows | dS, `[rows, 128 keys]` | query, `[rows, size]` | `[128 keys, size]` |
  | `dQ += dS K` | keys | dS swapped, `[keys, rows]` | key, `[keys, size]` | `[rows, size]` |

  `G` is the gradient of the result.
- **A query tile** loads its query, `G`, the result and each row's maximum `m` and sum `l`; a
  head loads its key and value. An operand lands as it is stored, a row on a partition, and
  TensorE swaps it for the two matmuls that sum over the head. Two columns are made once for
  the tile, in float32: the bias `-m - ln(l)` (ScalarE has the logarithm), and
  `D = sum(G * result)`.
- **A unit:** the scores out of PSUM as in the forward; `P = exp(scale * S + bias)`, which is
  normalized by its bias; `dS = scale * P * (dP - D)` in float32 where the scores were, rounded
  to the operands' dtype when whole, as P is; for each 128 keys the two matmuls by rows, added
  to the head's dV and dK; dS swapped, 128 keys at a time, and its matmul with the key, added
  to the tile's dQ.
- **Sums:** dQ of a query tile and dK, dV of a head stay on chip in float32. The first rows
  that reach a block of 128 keys copy their part into it, later ones add. Each is rounded to
  the result's dtype for its store: dQ behind its tile, dK and dV behind the head.
- **Refused,** so that `transform()` writes the pair as GEMMs and a softmax, with a warning: a
  mask of its own (a causal one is none); tokens or keys that are no whole 128s; a head whose
  tiles have no room on a partition; fewer than two banks of PSUM left for the swaps.
- **Price:** as the attention's, from the instructions of its units and its copies.
