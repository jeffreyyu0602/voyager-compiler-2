# The compiler's IR

FX Graph's structure and PyTorch's op schemas, with regions, buffers and loops
taken from MLIR. After fusion a program is one module of this IR, in Rust, and every
stage behind it takes a module and gives one back. The backends share it: what only
one of them knows, such as the contents of `mapping`, it only
carries.

## 1. Structure

There are only **operations** and **regions**.

| | What it is | In FX | In MLIR |
|---|---|---|---|
| Operation | an op with arguments, results and, for some ops, regions | `Node` | operation |
| Region | an ordered list of operations with its own arguments, closed by a `yield` or `return` | `Graph` | region with one block |
| Value | a result of an operation or an argument of a region; has a name, a type and its users | `Node` used as an argument | SSA value |
| Module | the model's function and its parameters: the types of all that `get_attr` reads, also buffers, scales and code tables | `GraphModule` | `builtin.module` |

- An operation has what an FX node has: `name`, `target`, `args`, `kwargs`,
  `users`. The functions that edit a region are FX's: `create_node`,
  `inserting_before`, `replace_all_uses_with`, `erase_node`,
  `eliminate_dead_code`, `lint`.
- An operation can have **several results**, so there is no `getitem`.
- A region may read values defined outside it. A value defined inside is not
  seen outside; it leaves through the `yield`.
- `placeholder` becomes an argument of the function's region, `output` its
  `return`, `call_module` a `voyager.kernel`, a torch `cond` an `scf.if`, and
  `operator.add` and the like `arith`. `get_attr` stays.

## 2. Types

| Type | Meaning |
|---|---|
| `tensor<64x256xbf16>` | a value without a place in memory |
| `memref<64x256xbf16, scratchpad>` | a reference to a buffer or a part of one, with its memory space. A part also has its layout: strides and offset |
| `index`, `bool` | numbers the CPU computes: loop steps, offsets, conditions |

- There is no buffer type, as in MLIR: a buffer is the memory itself, and a
  `memref` is how the program refers to it. A buffer comes from a
  `voyager.alloc`, an input of the function or a weight; every `memref` leads
  back to one of these through its subviews and views.
- The spaces are those of the protobuf: `dram`, `scratchpad`, `register` (a
  counter) and `immediate` (a scale or code table a unit is set up with; it has
  no address).
- The dtype is the one the chip stores: `int8`, `fp8_e4m3`, `lut4_to_int6`.
  Codes and their scales are separate values. The PyTorch dtype a value is held
  in when we run the program is a table only the interpreter reads.
- A result that an op does not give, as `convolution_backward` gives no gradient
  of an image or of a bias that is not there, has no elements: `tensor<0xbf16>`.
  Nobody reads it, and like any result of several that nobody reads it gets no
  place in memory.
- **Before bufferization** every array is a `tensor`. **After it**, tensors are
  left only inside a `voyager.dispatch`, where results go from unit to unit
  without being stored.
- Shapes are fixed numbers. Offsets and the amount a copy moves may be computed.

## 3. The ops

An op of PyTorch or of a model's library that is not on this list is added when a
graph holds it. No unit has such an op, so the CPU runs it; a warning names it.

**ATen: 227 ops**, core ATen and the ones `transform()` keeps whole
(`aten_classifier.py`; listed at the end). The schema is read from PyTorch.

**`quantized_ops`**, what PyTorch has no op for: `linear_mx`, `matmul_mx`,
`conv2d_mx`, `grouped_mm_mx`, `spmm_csr`, `sdpa_mx`, `sdpa_forward` and
`sdpa_backward` (the attention of a training step), `quantize`, `dequantize`,
`quantize_mx`, `quantize_mx_outlier`, `quantize_affine`, `vmap`; `grouped_mm`, as
PyTorch's `_grouped_mm` takes bfloat16 alone; `gather_blocks` and `scatter_blocks`,
rows in blocks that start where a table says. By the schemas they are registered with,
but without `out_dtype`: the type of the result says its dtype.

**Destinations.** After bufferization every op writes into a buffer it is given;
none makes one of its own. Two places name it:

| | The destination is | Example |
|---|---|---|
| a dispatch | in its `outs`, one per value it yields | `voyager.dispatch ins(...) outs(%yt) {...}` |
| any other op that computes or moves data | its argument `out`, as PyTorch's `.out` overloads have it; `dst` of a load, a store or a fill | `aten.cos.out(%angles, out=%c)` |

- An op inside a dispatch names none: its result is a tensor that goes on to the
  next unit, or leaves through the `yield` into `outs`.
- An op without an `.out` overload in PyTorch gets one in the same form:
  `*, Tensor(a!) out`, one per result, as `topk.values` has.
- An op that only gives a view of its input (`view`, `permute`, `slice`...; the
  schema says which) needs none: it moves nothing. Where the data must move,
  PyTorch's copying form does it: `aten.permute_copy.out`.

**A backend's own matrix ops.** The GEMMs, convs and pools that an accelerator runs
are ops of its backend, one for each unit, which read their operands in the one order
that the unit reads. The backend gives a table of them (`Dialect`): the schema, and a
letter for each dim of an operand. Two operands that share a letter share the dim.

| Op of the Voyager backend | Input | Weight | Result |
|---|---|---|---|
| `voyager.matmul` | `rk` | `kn` | `rn` |
| `voyager.matvec` | `rk` | `nk` | `rn` |
| `voyager.conv2d` | `bhwk` | `hwkn` | `bhwn` |

- `k` is summed over, `r` are the rows and `n` the features. In `voyager.matmul` the
  weight is `[inputs, features]`.
- The stages ask for a dim by its letter, so none of them knows an order.
- The backend's layout pass writes these ops before the import. PyTorch's own GEMMs,
  convs and pools that are left run on the CPU.
- An operand that lies otherwise goes through an `aten.permute`. That moves data: a
  load does it, or a store, or the CPU.

**Our ops**, each after an MLIR op:

| Op | Arguments | Results | After | What differs |
|---|---|---|---|---|
| `voyager.kernel` | a region | the region's tensors before bufferization, none after | `gpu.launch` | only groups |
| `voyager.dispatch` | `ins`, `outs`, `mapping`, `scratch`, `waits`, `post`, a region | none | `linalg.generic` | whole ops in the region; counters |
| `voyager.yield` | values | none | `linalg.yield` | |
| `voyager.alloc` | `size, dtype, space, num_slots=0` | memref | `memref.alloc` | slots, a leading dim |
| `voyager.subview` | `source, offsets, sizes, strides, squeeze_dim=[]` | memref | `memref.subview` | names the dims it drops |
| `voyager.async_load` | `src, dst, offsets, counter=None, permutation=None, padding=None, value=None, count=None` | none | `vector.transfer_read`, `memref.dma_start` | writes into `dst`; raises a counter |
| `voyager.async_store` | `src, dst, offsets, counter=None, count=None, permutation=None` | none | `vector.transfer_write`, `memref.dma_start` | the same |
| `voyager.async_wait` | `counter, threshold` | none | `memref.dma_wait` | waits until the counter reaches a number |
| `voyager.fill` | `dst, value` | none | `linalg.fill` | |
| `voyager.delinearize_index` | `linear, basis` | one index per loop | `affine.delinearize_index` | |

**From MLIR as they are:** `func.func`, `func.return`; `scf.for`, `scf.if`,
`scf.yield`; `arith.addi`, `subi`, `muli`, `divsi`, `remsi`, `cmpi`, `andi`,
`ori`, `select`. A constant is written as the number, as in FX.

**Remainder and division never see a negative number.** Languages disagree
there: `-1 % 2` is 1 in Python and -1 in C, Rust and MLIR. Numbers about the step
before, such as its slot `(i - 1) % 2`, are computed inside the `scf.if` that
makes sure there is one. The checker refuses a negative constant, and the
interpreter stops on a negative operand.

**Where an op runs** follows from the op: a dispatch on the units, a load or
store on the DMA, everything else on the CPU.

**`voyager.kernel`** holds every op whose math runs on the accelerator, also a
single one. Its region reads and writes outer values directly, as a loop's does,
so it needs no `ins` and `outs`. A dispatch does need them: it turns buffers
into tensors (`%a = %x_tile`), and sync reads from them what it reads and writes.
A list on the kernel would say twice what its region already says.

**On `voyager.alloc`** `num_slots` stands beside the size, since the runtime addresses
slots apart from the tensor's dims.

## 4. What is on an op and what is not

**On the op: what that operation needs.** For a dispatch: the array's loop
order and blocks (`mapping`, the `tiling` in Voyager's `model.txt`, which the runtime
reads), scratch buffers, counters.

**Handed from one stage to the next as an argument:** the plan of each kernel
(planner to bufferization), which buffers share banks (bufferization to memory
planning; the planner chose and priced it), the units that run each dispatch
(bufferization to sync) and the address of each buffer (memory planning to
emission). A missing one is an error.

**Labels, in a table beside the module:** a kernel's name and the ops it came
from, predicted time, tile and grid, the expected share of non-zeros of a sparse
operand. Reports and the estimator read them. The passes that build the program
are not given the table, so they cannot decide by it.

## 5. The checker

Always on. A failure stops the compile and names the op and the rule.

| When | What |
|---|---|
| an op is made | it is on the list; every argument fits its schema by name and type; none is missing |
| | every result has a type. An op of the model has the graph's: its shape, and the dtype the chip stores (`node.meta["dtype"]` for a quantized op). An op made for a tile is a copy of the model's op, with the tile's shape from the plan. Only our own ops, such as `subview`, compute theirs |
| | its own rule: a load goes from `dram` to `scratchpad`; `out` has the result's shape and dtype; what a dispatch yields fits its `outs`, and it reads nothing in `dram` but tables; what a loop yields fits what it carries |
| | a view has the shape, strides and offset that its op gives of its operand; only a view gives a memref, any other op writes into its destination |
| when the interpreter runs an op | what it gives has the shape its type says |
| when the interpreter runs a dispatch | what it reads and what it writes lie apart, or are the same elements in the same order |
| after every pass | FX's lint: values defined before use, unique names, right `users`; plus: no value used outside its region |
| after bufferization | no `tensor` outside a dispatch |
| after sync | every load, store and dispatch raises a counter |

## 6. Example

`linear(x)` with FP8 weights, 64 rows, 256 inputs, 1,024 features. The names are
shortened; `%s0`, `%q0`, `%s1`, `%q1` are scales and code tables, read with
`get_attr` like `%w`.

**After fusion:** tensors, one kernel.

```
func.func @model(%x: tensor<64x256xbf16>) -> tensor<64x1024xbf16> {
  %w = get_attr weight : tensor<256x1024xfp8_e4m3>
  %y = voyager.kernel {
    %c = quantized_ops.quantize(%x, %s0, qmap=%q0)         : tensor<64x256xfp8_e4m3>
    %p = voyager.matmul(%c, %w)                            : tensor<64x1024xbf16>
    %r = quantized_ops.dequantize(%p, %s1, input_qmap=%q1) : tensor<64x1024xbf16>
    voyager.yield %r
  }
  func.return %y
}
```

**After bufferization:** the planner cut the features into 2 tiles of 512. Weight
and result have two slots each, so that one is copied while the other is in use.

```
func.func @model(%x: memref<64x256xbf16, dram>) -> memref<64x1024xbf16, dram> {
  %w = get_attr weight : memref<256x1024xfp8_e4m3, dram>
  %y = voyager.alloc([64, 1024], bf16, dram)
  voyager.kernel {
    %xt = voyager.alloc([64, 256], bf16, scratchpad)
    %ct = voyager.alloc([64, 256], fp8_e4m3, scratchpad)
    %wt = voyager.alloc([256, 512], fp8_e4m3, scratchpad, num_slots=2)  : memref<2x256x512x...>
    %yt = voyager.alloc([64, 512], bf16, scratchpad, num_slots=2)       : memref<2x64x512x...>
    voyager.async_load(%x, %xt, [0, 0])
    scf.for %i = 0 to 2 step 1 {
      %wi = voyager.subview(%wt, [%i, 0, 0], [1, 256, 512], [1, 1, 1], squeeze_dim=[0])
      %from = arith.muli(%i, 512)
      voyager.async_load(%w, %wi, [0, %from])
      voyager.dispatch ins(%a = %xt, %s = %s0, %q = %q0) outs(%ct) {
        %c = quantized_ops.quantize(%a, %s, qmap=%q)          : tensor<64x256xfp8_e4m3>
        voyager.yield %c
      }
      %yi = voyager.subview(%yt, [%i, 0, 0], [1, 64, 512], [1, 1, 1], squeeze_dim=[0])
      voyager.dispatch ins(%c = %ct, %b = %wi, %s = %s1, %q = %q1) outs(%yi)
                       mapping={OX 64, OC 2 | IC 4, OC 4} {
        %p = voyager.matmul(%c, %b)                           : tensor<64x512xbf16>
        %r = quantized_ops.dequantize(%p, %s, input_qmap=%q)  : tensor<64x512xbf16>
        voyager.yield %r
      }
      %behind = arith.cmpi(sge, %i, 1)
      scf.if %behind {
        %j = arith.subi(%i, 1)
        %yj = voyager.subview(%yt, [%j, 0, 0], [1, 64, 512], [1, 1, 1], squeeze_dim=[0])
        %to = arith.muli(%j, 512)
        voyager.async_store(%yj, %y, [0, %to])
      }
    }
    %yl = voyager.subview(%yt, [1, 0, 0], [1, 64, 512], [1, 1, 1], squeeze_dim=[0])
    voyager.async_store(%yl, %y, [0, 512])
  }
  func.return %y
}
```

**After sync:** the same program with counters. Every load, store and dispatch
raises one, and a dispatch lists what each of its units waits for.

```
%loaded = voyager.alloc([], int64, register)
voyager.fill(%loaded, 0)
...
voyager.async_load(%w, %wi, [0, %from], counter=%loaded)
voyager.dispatch ins(...) outs(%yi) mapping={...}
    waits=[array: %loaded >= %n, array: %vector_done >= %m, vector: %stored >= 0]
    post=%vector_done { ... }
```

A compile writes these three texts to its output directory: `fused.txt`,
`bufferized.txt` and `synchronized.txt`.

## 7. How the stages use it

| Stage | Takes | Gives |
|---|---|---|
| import | the FX graph after fusion | a module of tensors, the plans, the labels |
| bufferization | the module, the plans | the module with loops and buffers, and its `Metadata` |
| sync | the module, the units of each dispatch | the module with counters and waits |
| memory planning | the module, which buffers share banks | the address of each buffer |
| emission | the module, the addresses | the protobuf, Voyager's `model.txt` |
| estimator, reports | the module, the addresses, the metadata, the labels | the latency and the workbook |
| interpreter | the module at any stage | its outputs, for `--debug` |

## 8. Running a program

The interpreter runs a module at any stage: Rust walks the loops and copies the
tiles, PyTorch computes the ops. `--debug` uses it to compare the program with the
model, kernel by kernel, each on the values that the model has there. What a
kernel gives in an order that only the chip has is compared with its own ops.

## 9. Adding an op

- **An ATen op:** add it to `aten_classifier.py`; the schema comes from PyTorch.
- **A `quantized_ops` op:** register it with PyTorch and name it in
  `aten_classifier.py`, too.
- **One of our own:** its schema stands in `ops.rs`, its rule in `rules.rs`.

## The ATen ops

The list of `accepted_ops` in `aten_classifier.py`.

**Element by element** (98)

```
abs  acos  acosh  add.Scalar  add.Tensor  addcdiv  addcmul  asin  asinh  atan
atan2  atan2.out  atanh  bitwise_and.Scalar  bitwise_and.Tensor  bitwise_not
bitwise_or.Scalar  bitwise_or.Tensor  bitwise_xor.Scalar  bitwise_xor.Tensor
ceil  clamp  clamp.Tensor  cos  cosh  div.Scalar  div.Scalar_mode  div.Tensor
div.Tensor_mode  elu  eq.Scalar  eq.Tensor  erf  exp  expm1  floor  fmod.Scalar
fmod.Tensor  ge.Scalar  ge.Tensor  gelu  gt.Scalar  gt.Tensor  hardsigmoid
hardswish  hardtanh  isinf  isnan  le.Scalar  le.Tensor  leaky_relu  lerp.Scalar
log  log10  log1p  log2  logical_and  logical_not  logical_or  logical_xor
lt.Scalar  lt.Tensor  maximum  minimum  mish  mul.Scalar  mul.Tensor
native_dropout  ne.Scalar  ne.Tensor  neg  pow.Scalar  pow.Tensor_Scalar
pow.Tensor_Tensor  reciprocal  relu  remainder.Scalar  remainder.Tensor  round
rsqrt  rsub.Scalar  rsub.Tensor  sigmoid  sign  silu  sin  sinh  softplus  sqrt
sub.Scalar  sub.Tensor  tan  tanh  trunc  where.Scalar  where.ScalarOther
where.ScalarSelf  where.self
```

**Other math** (66)

```
_adaptive_avg_pool2d  _adaptive_avg_pool2d_backward  _adaptive_avg_pool3d
_cdist_forward  _embedding_bag  _fft_c2r  _fft_r2c  _grouped_mm  _log_softmax
_native_batch_norm_legit  _native_batch_norm_legit.no_stats
_native_batch_norm_legit_no_training  _pdist_forward  _softmax
adaptive_avg_pool1d  adaptive_avg_pool2d  addmm  amax  amin  any  any.dim
any.dims  argmax  argmin  avg_pool1d  avg_pool2d  avg_pool2d_backward
avg_pool3d  batch_norm  bmm  conv1d  conv2d  convolution  convolution_backward
cumsum  embedding_dense_backward  grid_sampler_2d  group_norm  histc  layer_norm
linear  matmul  max.dim  max_pool2d
max_pool2d_with_indices
max_pool3d_with_indices  mean  mean.dim  min  min.dim  mm  native_group_norm
native_group_norm_backward  native_layer_norm  native_layer_norm_backward  prod
prod.dim_int  rms_norm  scaled_dot_product_attention  softmax.int  sort
sum.dim_IntList  topk  upsample_bilinear2d.vec  var.correction  var.dim
```

**Moves, views, new tensors** (63)

```
_assert_scalar  _local_scalar_dense  _to_copy  alias  arange.start_step
as_strided  cat  clone  col2im  constant_pad_nd  copy  copy_  diagonal
embedding  empty.memory_format  empty_like  empty_strided  expand  eye
fill.Scalar  flip  full  full_like  gather  im2col  index.Tensor  index_put
index_select  lift_fresh_copy  masked_scatter  nonzero  permute  rand  randn
randperm  reflection_pad1d  reflection_pad2d  reflection_pad3d  repeat
replication_pad2d  replication_pad3d  reshape  resize_  scalar_tensor
scatter.src  scatter.value  scatter_add  scatter_reduce.two  select.int
select_scatter  slice.Tensor  slice_scatter  split_with_sizes  squeeze.dim
squeeze.dims  sym_is_contiguous  sym_numel  sym_size.int  sym_storage_offset
sym_stride.int  unsqueeze  upsample_nearest2d.vec  view
```
