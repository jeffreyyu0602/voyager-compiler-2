# The experts of a mixture

`_grouped_mm` multiplies each row by the matrix of its expert. The rows are sorted by expert, and `offsets` says where each
expert's rows end. How many rows an expert gets is known only when the program runs, but a tile has one size.

**Idea.** The rows are cut into blocks of `R` rows, each of one expert. All blocks together are an ordinary batch of GEMMs,
`[B, R, K] @ [B, K, N]`. Only where each block lies is computed at run time.

**Example:** 300 rows, `R = 128`; the four experts have 170, 0, 130 and 0 rows.

| Block | Expert | First row | Rows it computes | Of these right |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 to 127 | all |
| 1 | 0 | 128 | 128 to 255 | 128 to 169 |
| 2 | 2 | 170 | 170 to 297 | all |
| 3 | 2 | 298 | 298 to 425 | 298 and 299 |

Block 1 stores rows 170 to 255 by the wrong expert. Block 2 comes later and stores them again.

## Rules

1. **Number of blocks.** `S` rows, of which `n = min(S, E)` experts have some, make at most `(S - n) // R + n` blocks. Those
   that hold no row come last and start behind the last row. The CPU counts the others in the table, and the kernel's
   outer loop, over the blocks, ends behind them. Prices and the report count the most there can be.
2. **The table.** The CPU computes the expert and the first row of each block from the offsets, once for each block size.
3. **Three moves** take a start from the table:

   | Move | Gives | Where it goes |
   |---|---|---|
   | `gather_blocks(x, first, R)` | `[B, R, K]`, zeros behind the last row | the load of a block, which pads |
   | `index_select(w, 0, expert)` | `[B, K, N]`; the same for block scales | the load of a matrix |
   | `scatter_blocks(y, first, S)` | `[S, N]`, a later block over an earlier one | the store of a block |

4. **Who makes these moves.** A kernel that loads the table on chip starts each copy at the number that the CPU reads there,
   so it takes the blocks one by one. That suits a batch of matrices if only GEMMs read it, and one row that is picked alone,
   in any dims. Any other picked rows the CPU copies ahead, since a kernel takes many of them at once.
5. **Room behind the rows.** The buffer that blocks are stored to has `R` rows more, so it is never a piece of a cat.
6. **Each GEMM gives rows again.** So what stands between two of them, as `silu(gate) * up`, is computed on the rows, not
   on the blocks, which are more. Only the `dequantize` of an integer sum is computed in the blocks, in the GEMM's kernel.
7. **The size `R`** is the power of two with which the GEMM costs the least, as the planner prices it, for as many blocks as
   are likely to hold a row: `S / R + n / 2`, and at least `n`. A larger block loads a matrix less often, but computes more
   rows for nothing. With `R = 1`, a block is a row.

## The gradient of the matrices

It groups the reduction: `[K, S] @ [S, N]`, where each expert adds up its own rows only. It becomes a GEMM for each expert
over all rows, `[E, K, S] @ [S, N]`. A mask of zeros and ones, `[E, S]`, sets the rows of the others to zero in the operand
with fewer features.

- **What it costs:** the work of `E` GEMMs, whatever share of the rows an expert has.
- **On the CPU:** the mask.
- **In 16 bits always:** the quantizer takes the experts alone, and a training step leaves these as they are too.
