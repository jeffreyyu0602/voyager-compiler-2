# The GEMMs of `quantized_ops` that say the dtype of their result

`conv2d`, `linear`, `matmul` and `grouped_mm` in [`layout.py`](./layout.py) are
the ATen ops of the same names (`_grouped_mm`) with one more argument,
`out_dtype`: the dtype in which the product, summed in float32, is returned.
Quantization retargets an ATen GEMM to one of them to set it: a matrix-unit GEMM
whose float32 accumulation widens its 16-bit result (`type_gemm_results`).
`conv2d_mx`, `linear_mx`, `matmul_mx` and `grouped_mm_mx` read codes with a
scale for each block, and take `out_dtype` too.

They read their operands in PyTorch's order. A backend's layout pass then writes
each as an op of its own library, which says the unit and the order
(`backend/voyager/ops.py`).

## Why Target Coverage Matters

A GEMM appears under its ATen target, under its twin here once it is typed, and
under the backend's op behind the layout pass. A lookup keyed by `node.target`
sees only the form present at that stage, and one that misses a form usually
fails because shapes no longer agree; equal-sized dimensions can still hide the
mistake and produce incorrect values. Risky patterns include dictionary
`.get()` calls with defaults, list-membership checks, and `elif` chains, so
list every target that can reach a lookup's stage.

[`is_compute_op`](../codegen/aten_classifier.py) covers the twins through
its `quantized_ops` lists, beside the ATen ones and those that a backend
registers.
