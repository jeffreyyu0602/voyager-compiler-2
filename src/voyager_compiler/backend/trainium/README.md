# Trainium backend

Runs the shared compiler's schedule on one AWS Trainium NeuronCore. The
shared compiler groups the model's ops into kernels, searches each kernel's
tiling, priced by Trainium's runtime model, and bufferizes each kernel with
Trainium's builders. Trainium's output step (`Backend.emit`) then writes the
bufferized graph as NKI, one statement per node, deciding nothing. Memory
planning, the sync pass and the `voyager` IR are Voyager's output and never
run for Trainium.

## How a model gets there

1. `transform()` / `compile()` with `config=TRN2` (or `TRN3`) and
   `**LAYOUT`. Fusion and the tile search ask `TRN2.runtime_model()`, a
   `TrainiumModel`, what fits SBUF and PSUM and what each tiling costs:
   an analytic model (`cost/`) of the instructions and DMAs the builders
   would write for it, on the core's calibrated engine and DMA rates, with
   no kernel built during the search.
   `bufferize_graph` builds each kernel with Trainium's builder rules, and
   `compile()` hands the bufferized graph to Trainium's `emit`
   (`emit.py`), which writes into the output directory:
   - `kernels.py`, one `@nki.jit` function per distinct kernel;
   - `program.py`, the host program, and `manifest.json`, its steps and
     every HBM tensor's dtype and shape;
   - `predicted.json`, each kernel's predicted time from `kernels.json`;
   - `tensors.pt`, the bufferized graph's values on the real inputs
     (`references.py`; `--no_reference` keeps only the inputs and
     parameters).
2. In the Neuron SDK's Python environment (it cannot import
   `voyager_compiler`, so these scripts run by path):
   - `runtime/check.py <dir>` simulates each kernel on CPU against the
     references (`--program` runs the whole program, `--neff --target trn2`
     compiles each distinct kernel for that target). Each kernel's result,
     computed on its reference inputs, is graded by the compiler's numerics
     metric: an integer or boolean result must be exact, any other's worst
     16 x 16 tile error RMS over the larger of the tile's and the result's
     RMS may reach 0.2. The whole program's outputs are scored for
     information only, as Voyager's CI does: chained through many kernels,
     they measure rounding drift, not a kernel's error;
   - `runtime/trace.py <dir> --phase prefill` traces the program into one
     NEFF;
   - `runtime/run.py <dir>`, on a Trainium host, times it.

`test/models/trainium.py` compiles each inference network of the Voyager CI
for a Trn2 core, in BF16 and in FP8 (linear layers and convs per tensor,
`--no_matmul_quantization`), and runs the checks above on every program.

## Design rules

1. **The writer only writes.** `writer.py` reads the bufferized graph: a
   `while_loop` is a loop over its extent, a `cond` an `if`, a scalar op a
   Python expression, a DMA and a compute op one `nisa` call each, its
   operands' access patterns worked out as it is written. Every on-chip
   buffer's layout
   is the one its builder stated (`bufferize/layouts.py`,
   `LAYOUT_META`), every compute op one instruction form a builder
   recorded or a form the writer reads off the op itself (a copy, a
   transpose, a GEMM). Anything else raises `NotImplementedError`.
2. **Builders decide.** Partition layout, PSUM use, engine and
   instruction form are decided by Trainium's builders, which record them
   on the ops they emit (`layouts.instruction`). A kernel with the shared
   schedule runs the shared `PipelinedKernel` and hands it a
   `KernelExtension`: `runs` for the passes it writes itself (a matmul on
   TensorE, a transpose through PSUM) and `loads` for an operand it loads
   itself (a tile TensorE transposes as it loads, `load_transposed`).
   Attention has its own schedule (`bufferize/attention.py`).
3. **Hooks, not shared switches.** Trainium reaches the shared compiler
   through `Backend` (`builders`, `unit_of`, `emit`, `store_lag`,
   `transform`, `transposing_weight_loads`), `RuntimeModel` / `OpModel`
   and the op registry (`ops.py`). Shared code carries no Trainium field
   or op name. A weight read in the other order would cost TensorE
   transposes on every call, so each GEMM reads a copy stored in its own
   form: a tied embedding is held `[vocab, hidden]` for its gather and
   `[hidden, vocab]` for the LM head.
4. **Its own ops, registered by class.** `sdpa_kmajor` and
   `rms_norm_kmajor` live in the `trainium` op library (`ops.py`) and are
   registered with the shared passes as a flash attention and a norm
   (`node_info.register_flash_attention`, `register_norm`), so fusion and
   tiling group and tile them as they do aten's.
5. **Two levels of fusion.** Kernel fusion runs in `compile()`
   (`fuse_kernels`, by `TrainiumModel.can_fuse` and its prices). Which ops
   share one NKI instruction the planner decides once: it joins the passes
   whose ops make one form's chain in `patterns.py` into one pass, priced
   as one pass of its engine; the builder finds the form again from the
   pass's ops (`patterns.pass_form`).
6. **Operand layouts are an argument, not an op variant.** A GEMM op takes
   one `layout` string, `"<activation>,<weight>-><output>"` (`x` the rows,
   `c` the contraction, `k` the output columns): `"cx,ck->xk"`, or
   `"cx,ck->kx"` for an output stored `[N, M]`.
7. **The op class's fit decides every buffer.** Each kernel's SBUF tiles,
   scratch and PSUM are decided once, by its op class's fit, and returned
   in its placement (`TrainiumPlacement`); the builders allocate what it
   lists.

## Files

- `config.py`: `TrainiumConfig`, `TRN2` / `TRN3`, `LAYOUT` and the
  `Backend` hooks (`TrainiumConfig.backend`).
- `ops.py`: the `trainium` op library and its registration.
- `model.py`: `TrainiumModel`, which picks each kernel's planner and op
  class and prices what they share.
- `hardware.py`: the NeuronCore's facts: the partitions, the engines of an
  op (`unit_of`), the SBUF and PSUM sizes of placed buffers, a kernel's
  placement (`place`) and the loads TensorE transposes (`staged_loads`).
- `patterns.py`: the instruction forms.
- `decompositions.py`: the ops no engine computes as they stand, which
  `transform()` rewrites into ops one does (`Backend.decompositions`): a
  `pow` but a square (which the writer squares) as squares and multiplies
  or a root, a unit-triangular solve as matmuls
  by its inverse, a floating-point `cumsum` as a matmul by a triangle of
  ones, a running product of `exp(w)` (the lowered `cumprod`) as
  `exp(cumsum(w))`, a group norm of rows as a layer norm of its groups.
- `layout.py`: the layouts `transform()` runs through the `Backend` hook
  (`transform_layouts`): a select by a constant condition folded to its
  side, a constant pad moved below the per-tensor quantize reading it (so
  it ends its chain), every reduction keeping its reduced dims, convs restated (a dense
  `conv1d` as one row, a patch conv as a GEMM, no grouped conv but a
  depthwise one, a stem's kernel rows folded onto its channels, the weight
  contraction-major), a mean of a map over its positions as a global
  average pool, and the K-major activation layout
  (`normalize_activation_layout`), a constant whose K-major form only
  moves unit axes read through a reshape of its one stored tensor. A view
  the K-major storage cannot reshape (a batch of `[tokens, hidden]`
  matrices flattened for a GEMM) reads its input through a permute keeping
  the innermost dim, which the GEMM's activation load does: `[2, 640, S]`
  is read as `[640, 2S]` in one access pattern.
- `plan/`: each kernel's pass list (`conv.py` a dense conv's); `cost/`:
  each op class's fit and price.
- `bufferize/`: the builders: `gemm.py` (a GEMM's matmul pass on TensorE,
  `build_gemm`, and the shared kernels of vector ops, `build_vector`),
  `conv.py` (a dense conv's pass, `ConvSteps`),
  `attention.py` (the flash attention's own schedule, `build_attention`),
  `layouts.py` (the layout and instruction records the builders leave).
- `emit.py`: `emit`, the program's output; `writer.py`: `KernelWriter`,
  one kernel as NKI; `host_program.py`: `program.py`; `references.py`:
  `tensors.pt`.
- `runtime/`: simulation, tracing and device runs.

## How the bufferized graph becomes NKI

- **Steps.** The bufferized graph's top-level nodes are cut into steps:
  each run of nodes working on chip is a kernel, each other op on HBM
  tensors a host statement of `program.py` (a window of an HBM tensor a
  view of it, a store into one a copy, an allocation alone an empty
  tensor). An int64 is handed to a kernel as int32 and a boolean as a
  byte. A kernel storing into a tensor it takes (or into a window of one)
  copies the tensor in at its start, returns the copy, and the program
  copies it back into the tensor; later kernels read the returned copy.
- **The kernel is plain NKI.** neuronx-cc's NKI frontend takes a subset
  of Python, so the writer works out every access pattern as it writes
  the kernel: a value known only at run time (a loop's step, a window's
  start) is a Python expression of the kernel's variables, and a rule that
  holds only for some of its values is an `assert` the frontend checks.
- **Buffers.** An on-chip `voyager.alloc` is a `Tile` of its slots, laid
  out as its builder stated: `rows` (its leading dims flattened, row `r` on
  partition `r % 128`), `replicated` (one row held whole on every
  partition, for a one-row operand read beside tiles of many rows;
  `Replicated` for a few rows read beside more, row `p % rows` copied onto
  each partition `p` the readers use, one load per copy), or
  `Spread` (a tile's elements cut evenly across the partitions, for a
  kernel whose fit cut it so), or `Split` (its first dims the rows, the
  others flattened into its columns: a conv's or a pool's tiles, their
  channels on
  the partitions). A PSUM tile is one array per PSUM bank of its free
  dim, and a window of it lies within one bank.
- **Windows** (`voyager.subview`, a view of an on-chip buffer) are `View`s
  of a tile; each instruction takes its operands' access patterns (`ap`),
  cut only by the NeuronCore's fixed limits: 128 rows per instruction,
  128-deep contraction chunks.
- **DMAs** (`voyager.async_load` / `async_store`) are one `dma_copy` each,
  the HBM side's pattern cut as the tile's; a window whose rows are not
  one HBM stride apart, or not whole runs of 128, is several. A padded
  load sets its tile to the fill and copies the part of its block inside
  the tensor, its extents worked out as the kernel runs.
- **Compute** is written where a `voyager.insert` stores it: a recorded
  instruction form, a transpose on TensorE, a GEMM into PSUM, a split
  reduction's GEMM adding into its PSUM sum (`matmul_accumulate`), a
  GEMM's bias as a first matmul of a ones row, a dense conv as one matmul
  per tap of its window and 128 input channels into one PSUM tile, a row
  op beside its scratch regions (a softmax, a layer norm, an RMS norm in
  rows, cut across the partitions or K-major) with a chain of ops before
  or after it, or a chain of elementwise ops (of several results, each
  into its store's destination).
- **Channels on the partitions.** A depthwise `conv1d` or `conv2d`, a
  pool and a group norm compute on feature maps that lie with their
  channels on the partitions and their positions flattened beside them
  (`Split(2)`; a per-channel bias or affine weight is a column,
  `Split(1)`; `hardware.channel_layouts`, which the fit, the cost and the
  builder read).  A depthwise conv runs on TensorE: per 128 channels an
  identity from an `iota`, each tap's diagonal matrix of weights, then per
  PSUM bank of output positions one matmul per tap, the tap's diagonal by
  the input window `tap * dilation + output * stride` of the input tile
  (loaded padded, by the conv's padding and by a constant pad of its
  positions only the conv reads), the bias added as the bank is written
  out.  A max pool
  takes the max of its taps' windows on VectorE; a global average pool
  (also a mean of a map over its positions, restated as one) sums each
  channel with one `tensor_reduce` and scales it.  A group norm takes one
  image of at most 128 channels in whole groups a tile: each channel's
  moments (`bn_stats`, `bn_aggr`), each group's averaged onto its channels
  by a matmul with the block-diagonal matrix of the group membership (made
  from an `iota`), then one `tensor_scalar` per 2048 positions.  Convs are
  not padded to the PE array (`Backend.pads_matrix_op`): a dense conv
  contracts any number of channels a matmul per tap and 128 channels; an
  image stem whose channels times kernel rows fit the partitions has its
  kernel rows folded onto its channels on the host (`fold_kernel_rows`).
- **Flash attention** (`bufferize/attention.py`) runs each 128-row block
  of a query tile against each key tile it attends, as one unit. Under
  `is_causal` a loop iteration walks one query head's tiles, so each
  block computes only the 128-key blocks up to its last row's key, a
  width fixed as the kernel is written. A unit's QKᵀ fills a PSUM bank per
  512 keys, one matmul per 128 rows of the head (a head of up to 512, P·V's
  moving free dim); one VectorE pass per bank copies the scores out with their row
  max, dropping the keys past each row (`range_select`); ScalarE takes the
  exponentials with their row sum in one instruction. An explicit mask is
  added as the scores leave PSUM, the row max then a pass of its own; a
  constant bfloat16 mask, finite, whose scale's reciprocal bfloat16
  holds, is instead added in PSUM by an identity matmul (`mask_on_tensor`;
  a runtime mask may hold -inf, and the matmul's 0 x -inf is NaN). P is
  transposed on TensorE, half a PSUM bank of 128-key blocks per copy out,
  and P·V runs.
  A unit's QKᵀ is issued before the P·V of the unit before, so the engines
  overlap, and each next query tile and key / value head is loaded while
  the one before computes. A batch's heads are walked one after another,
  as one element's. Its op model prices the same walk
  (`cost/attention.py`, `attention_walk`) and places every buffer.
- **Elementwise chains.** An op, a fused op or one beside its scratch
  regions (`with_scratch`) runs a chunk of its result at a time: 128 rows
  and at most 2048 columns. Each op is one instruction read off the op
  (two tiles `tensor_tensor`, a tile and a constant or a column
  `tensor_scalar`, a function `activation`, a copy or cast `tensor_copy`,
  a where a select; a sine and a divide a few), every op but the last
  writing into a slot of the regions its planner declared, held while a
  later op reads it. A view, or a cast that keeps values (between floats,
  or widening), computes nothing: the next instruction reads through it.
  A scalar in HBM is loaded onto every partition, and a column not in
  float32 is copied into one first. A chain whose leading dims would cut
  a run of rows where no engine may start runs over its rows flattened.
- **Reductions** (sum, mean, max, min, product, `any`) over the last dim
  are one VectorE `tensor_reduce` per 128 rows; a reduction dropping its
  dim is restated keeping it (`layout.py`). A sum, mean, max or min of
  a value its kernel computes over groups of its rows (a block of dims
  ending at the second-last, groups dividing 128; a sum of row sums
  regrouped into columns) reduces values of several partitions: each
  128-row run is transposed on TensorE, its groups reduced along the free
  axis by one `tensor_reduce`, and the results transposed back. Any other
  reduction of a computed value across rows is refused by the planner, so
  it runs in a kernel of its own on its operand loaded. An ALU op by a
  constant whose rows are then reduced, both values kept, is one
  `tensor_scalar_reduce`.
- **A row too long for a partition** (more elements than the tiles the
  writer holds it in fit, each in two slots: a reduction's input, a
  softmax's input, result and float32 exponentials; `layout.longest_row`)
  is cut into equal chunks, the largest divisor of
  the row up to that (`layout.split_long_rows`). A sum, mean, max or min
  reduces each chunk, then the chunks' results, a low-precision sum in
  float32. A softmax or log-softmax (a vocabulary-wide row) takes each
  chunk's max `m_c` and sum of `exp(x - m_c)` `l_c`, the row's max `M` and
  sum `L = sum_c l_c exp(m_c - M)`, then writes `exp(x - M) / L` (or `x -
  (M + log L)`), all in float32, rounding once.
- **References.** `tensors.pt` holds each HBM tensor as the bufferized
  graph computes it; a result a kernel allocates and writes only part of
  is graded on the part it writes (the step's `partial`, found by running
  the graph with the allocation starting as a signaling NaN, which no
  arithmetic makes: a NaN the kernel computes is graded, and fails).
- **Kernels of several.** An NKI kernel may hold many of the compiler's
  kernels (resnet50's first holds all its convs). The check grades each
  of them on the reference's own inputs to it, as any kernel: emit also
  writes each alone (`inner_kernels.py`, check only; the step's `inner`),
  cut where the compiler's kernels hand each other only HBM tensors. The
  program check still runs the whole chain.

## Index ops and rewrites

- **Rewrites.** `transform()` rewrites each op no engine runs as it stands
  into ops one does (`decompositions.py`; `rewritten.rewrite_reason` names
  them): a `sort` is a counting sort, a `histc` one-hot sums, a cumsum a
  matmul by a triangle, an unsorted `topk` the sorted one (the select's
  order), a batched matmul contracting at most 8 elements its products
  summed on VectorE (TensorE would pad the contraction to 128 partitions,
  one matmul a batch), and a `_grouped_mm` a `block_gemm` over a block
  schedule.
- **Gathers.** An `embedding` or an `index` no rewrite took is a kernel of
  its own (`Backend.is_kernel_move`): rows moved by positions an on-chip
  tile holds, one indirect DMA each (`gather_load`, `scatter_store`,
  `offset_load`), a position past the rows moving nothing.
- **Block GEMM.** A `block_gemm` runs the product's pipeline in a device
  loop to the block count read at run time, each block loading its rows
  and its expert's weight; it joins no other kernel. The experts' weights
  are not padded: the search tiles the contraction and the output features
  in multiples of their largest divisor up to 128 (gpt-oss's 2880 in runs
  of 120), so the weights, most of the kernel's DRAM traffic, move no
  padding.
- **Selects.** A `topk` (or a `max` keeping its dim) is rounds of `max8`
  and `nc_match_replace8`, largest first, the lowest position among ties.

## Hardware and toolchain facts

FP8 is Trn2's own E4M3, the dtype `fp8_e4m3_ieee`: the IEEE kind, which
keeps its top exponent for inf and NaN and so tops out at 240 (Voyager's
`fp8_e4m3` is OCP's E4M3FN, up to 448). An `fp8_e4m3_ieee` program crosses
into XLA as torch's `float8_e4m3fn`, which has the same bits up to 240.
A tensor stored in FP8 (its `meta["dtype"]`) is FP8 in HBM and on chip:
a quantize is the value times the scale's reciprocal, rounded to bfloat16
as the op rounds it, clamped to 240 and rounded to FP8 as it is written;
a dequantize is a multiply by the scale. TensorE writes an FP8 transpose
into PSUM two bytes apart, and takes two 128-row chunks of FP8 operands
in one `double_row` matmul, its FP8 rate.

The simulator is functional only and lenient: it accepts forms neuronx-cc
rejects (no `mod` or `divide` ALU op, per-row scalar operands in FP32, no
free dim crossing partitions, FP8 transposes at stride 2, a PSUM array
larger than a bank, Python the NKI frontend does not take), so every
kernel is compiled too (`check.py --neff`).

## Not supported yet

The writer covers the kernels of Llama (with or without SDPA), BERT,
MobileBERT, ModernBERT, Whisper and ViT, in BF16 and FP8. A conv whose
windows tile its input (a patch embedding) is a GEMM over its input
regrouped on the host; any other dense conv runs natively, as many whole
output rows a slice as a PSUM bank holds. Every
other form -- a reduction or a relayout inside a chain (but a permute
undone by the next), an elementwise op of an operand laid out unlike its
result, a grouped conv other than a depthwise one, a pool other than an
NCHW max pool or a global average pool, MX -- raises `NotImplementedError`
naming it.
