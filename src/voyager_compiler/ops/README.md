# ATen Operator Twins in `quantized_ops`

Some operators in this package are **twins** of ATen operators: they perform
the same logical computation by delegating to the corresponding ATen operator,
but expose a different `node.target`.

The distinct target encodes a contract that the ATen target cannot represent.
This keeps transformed graphs correct and eagerly executable without global
monkey-patching.

## Hardware-Layout Twins

The twins in [`layout.py`](./layout.py) keep the operator names of their ATen
counterparts:

- `max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d` and `_adaptive_avg_pool2d`
  keep the ATen schema and consume NHWC activations.
- `conv2d` takes the ATen operands plus a `layout` argument, `"nchw"` or
  `"nhwc"`. Under `"nhwc"` its activations are NHWC and its weight HWIO when
  `groups == 1`; grouped and depthwise weights remain OIHW.
- `linear` and `matmul` take a `layout` argument naming how each operand and
  the result are stored (`GemmLayout`, e.g. `"xc,ck->xk"` for a weight stored
  with its last two dimensions swapped). Their default is the ATen op's own
  layout, unswapped.
- `conv2d`, `linear` and `matmul` also take `out_dtype`, the dtype the product
  is summed in float32 and returned in. Quantization retargets an ATen GEMM to
  its twin in the default layout only to set it: a matrix-unit GEMM whose
  float32 accumulation widens its 16-bit result (`type_gemm_results`).

The data-layout pass retargets only nodes that operate on tensors placed in a
nonstandard layout. The target therefore records the layout contract carried
by that node.

## Why Target Coverage Matters

Before the data-layout pass an operator appears under its ATen target, after
it under its twin target. A lookup keyed by `node.target` sees only the form
present at that stage, and one that misses the twin usually fails because
shapes or layouts no longer agree; equal-sized dimensions can still hide the
mistake and produce incorrect values. Risky patterns include dictionary
`.get()` calls with defaults, list-membership checks, and `elif` chains, so
list every target that can reach a lookup's stage.

[`is_compute_op`](../codegen/aten_classifier.py) covers the twins through
its `quantized_ops` lists, beside the ATen ones.
