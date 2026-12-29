# Outliers

`quantize_mx_outlier` splits a value into codes with block scales and a sparse matrix (CSR) of its few large elements. A
GEMM reads both.

- **What gets a filter:** one operand of a linear or a matmul that has several rows and meets one matrix. What any other
  op reads is quantized with its outliers, and a warning names it. A batch of activations is joined to one matrix ahead
  of the quantize, as the table counts the rows of a matrix.
- **The kernel that packs** ends in the quantize. It works block by block: rows, and slices of the reduction as the GEMM
  cuts it. The ops ahead compute whole rows once.
- **Room.** A block has room for the largest share of outliers allowed, `max_pct`, but for one at least. The two
  tiles have one vector more: the filter ends with a vector of its own. RTL: `vector_unit/OutlierFilter.h`.
- **Packed end to end.** Blocks hold different numbers of outliers, so the CPU keeps the count and a table says where
  each starts.
- **The GEMM that reads it** gathers the blocks of its tile on chip; its rows are whole blocks. The first GEMM planned
  sets the cut, all others keep it.
- **On the array only.** The scales of a block fit the sparse unit's 32 rows, and at least 16 steps lie between two
  reads of a partial sum. RTL: `spmm_unit/SpMMUnit.h`, `matrix_unit/MatrixProcessor.h`.
- **Price:** copies count the share of outliers expected, not the room.
