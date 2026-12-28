# The price of a plan

What the planner compares, and what fusion is told: a time in ns and the bytes moved in DRAM. The numbers are those of
the configuration (`TrainiumConfig` in `config.py`), measured on a Trn2; change them there.

## One instruction

`n`: elements for each partition.

| Engine | ns |
|---|---|
| TensorE | (columns that move / rate + 6) / 2.4. Rate 1; float32 1/4, its swaps 1/2; a matmul of FP8 that takes 256 of the reduction moves its columns twice at rate 2 |
| VectorE | 145 + `n` / rate / 0.96, + 65 for each operand of one value a row; the next one starts 80 ns before it ends |
| GpSimd | `n` / 0.96 + 160 |
| ScalarE | `n` / 1.2 + 270 |

- **What moves** in a matmul are the columns of the result: the weight, or `x` if the features count rows. A swap moves
  the rows, up to 128.
- **FP8** pairs only tiles that are neither cut nor copied. The two halves of a pair lie a multiple of 16 elements
  apart; what has no partner runs alone at rate 1.

**VectorE,** from profiles of a Trn2 (2.9 million instructions, October 2026; the last column is what the fits have for
512 elements, or as said):

| Form | Rate | ns an element | Profiled |
|---|---|---|---|
| one tile of 16 bits that stays so: a copy, with numbers, a scale | 4 | 0.26 | 0.26 to 0.28 |
| two such tiles; one tile with 32 or 8 bits on a side; 16 bits out of PSUM | 2 | 0.52 | casts 414; PSUM 414 |
| one tile of 16 or 8 bits that becomes float32 | 1.3 | 0.80 | single probes; 32: 171 |
| float32 out of PSUM, with whatever else; two tiles that are not all of 16 bits; `scalar_tensor_tensor` | 1 | 1.04 | 678; 677; 677 |
| a sum or maximum along the row, `bn_stats`; a predicated copy | 1 | 1.04 | 674, 673; 256: 414 |
| `bn_aggr`, for each of the 6 moments of 512 columns | 0.3 | 3.5 | 48: 311 |
| `reciprocal` | 0.16 | 6.5 | 142 + 6.6 `n` |
| `memset`: 58 ns, not 145 | 1.25 | 0.83 | 485 |
| **in no profile:** `select_reduce` | 2, or 1 with 32 bits | | as priced before |
| **in no profile:** `range_select`, `max8`, `nc_match_replace8` | 1 | | as priced before |

- 145 alone, 210 with one operand of one value a row (742 for 512). Two of them, `(x - mean) * factor`: 275, not profiled.
- Two in a row overlap by 80 ns: 677 alone, one each 598; 211 and 131. So a step has 80 ns less for each. Where each
  waits for the one before, as in an RMS norm of one row, none.
- GpSimd and ScalarE are no part of it. ScalarE's 270 + 0.83 `n` is what its profile says; GpSimd's says 95 to 190 ns
  and about 0.83.

**Why these, though some kernels come out further off** than with the constants before (160 ns, 16 bits at rate 2, any
32 bits at 1). An engine cannot need longer than its kernel took. Two kernels of October, whole, against VectorE's time
alone in them:

| Kernel, as it ran | Took | VectorE alone, before | With these |
|---|---|---|---|
| Llama's attention, prefill | 675 us | 904 | 645 |
| eager `q @ kT * c + mask` | 396 us | 420 | 345 |

Llama's prefill step on the plan that ran took 222.8 ms: 230.5 before (+3.4 %), 221.8 with these (-0.4 %). In both sums
the attention counts VectorE's time alone, a lower bound of what the kernel costs. The constants before were too slow
for each instruction, and so hid what no price here has: the start of a kernel timed alone, about 11 us. **Not
explained:** eager `P @ V` (338 us, priced 290) and 256 rows with a softmax (29 us, priced 12).

**Read from the program, not measured.** The price counts what the written kernel runs. Whether each of these costs what the
table says is open:

- one instruction for a `where` with a number;
- `quantize`: its quotient is BF16, so that the clamp reads 16 bits;
- sums over the steps of a dim: one instruction less than steps, float32 in between;
- the `memset` of a padded load, on GpSimd; ScalarE's squares, scale and bias in the norms through PSUM;
- a copy of one value a row that is no float32; a DMA for each run of rows of a cut tile.

## One step

- **Work:** for each engine the sum over the passes of instructions x time x the share of the steps on which the pass
  runs. Swaps of a load count as often as it runs. Each store but the last takes 550 ns of ScalarE.
- **The busiest engine counts,** since they overlap. Only an RMS norm of one row adds its engines up.

## One copy

- **Bytes:** rows x (bytes of a row + 200 for each piece in which it lies in DRAM), at 432 bytes a ns; half that rate on
  64 partitions or fewer. Example: a 3 x 3 weight cut to 128 of its 256 features has rows of 9 pieces of 256 bytes. That
  a piece costs what a row does is assumed, not measured.
- **Time:** at least 650 ns for each DMA instruction; else the bytes, 31 ns, and 80 ns that fade as it gets longer:
  `max(650, t + 31 + 80 * min(1, 650 / t))`.
- **How many instructions:** one for each run of rows with one stride, on chip and in DRAM; one more for the rows behind the last whole 128;
  one for each part of a stack; one for each repeat of a copied tile of several rows. A load of 1 MiB or more, of whole
  blocks of 128 rows, goes in pieces of at least 256 KiB, so that an instruction waits only for its own piece.
- **A padded load** costs what lies inside the tensor, on average over the blocks of its loop: 1,500 of 1,536 rows are two
  instructions, a block outside none. What GpSimd sets of it (`nki.md`, "Copies") counts as that engine's work.
- **DRAM traffic:** the bytes of the rows, without the 200.

## All steps

- **How often:** a tile is copied when a step needs another one than its slots hold. If they hold all that an inner loop
  comes back to, it is loaded once. Example: `W` in 2 tiles, 2 slots, 32 x 2 steps: 2 loads, not 64.
- **A step** with work `w` on which copies of `d` ns are due takes `max(w, d, (w + d + wait) / 2)`, or `w` if none are.
  `wait` is 650 ns; for a matrix op 1,950, as its matmuls read the tiles to the end.
- **With one slot** for the tiles that are copied more than once nothing overlaps: all copies one after the other, and for
  each step its work and once the latency of DRAM.
- **Together,** for `n` steps:
  - all first loads, and 1,300 ns;
  - steps 2 to `n`, each with the copies due on it. A copy made `t` times is due on every `n / t`-th. One of the steps
    on which only the copies of every step are due goes without its stores: the first;
  - one more with only the stores: the last;
  - one store of each result.
- **One step** (`n` = 1): first loads, 1,300 ns, work, stores.
- **A GEMM of one row:** its tiles of one row are copied beside the weight and count only in the total, which is at
  least their sum and 1,300 ns. The last step takes `max(r + 1300, min(w, 2 w - d))`: `d` is the copy of the weight
  tile, `r` the work that is left when its last piece lands.

## Gather, experts, writes into a tensor

- **A gather:** its copies run one after the other: positions, 3 instructions of VectorE for an index, rows, store.
- **`block_gemm`:** one block's price, first loads included, x the blocks that random routing gives; the count,
  positions and expert are loads of their own. A block moves its whole weight, but only the rows that are in it.
- **A result that goes into a tensor the kernel did not make:** if it is one window that the kernel does not read, the
  program's copy of the window; else the tensor copied whole into the kernel and back.

## The host

`host_cost(op)`, for fusion. A view, a slice and a permute are free until something needs their elements in order: then
a copy in DRAM, whose rows are the runs that lie together at both ends. If these are single elements, the faster of that
copy and of a load, swaps by TensorE and a store. A cat copies all its pieces.
