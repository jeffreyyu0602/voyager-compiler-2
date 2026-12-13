# Kernel-fusion tests: design

The pattern tests of kernel fusion (`fuse_kernels`) on Voyager. Categories 1 to
7 check which ops share a kernel and the DRAM bytes each kernel moves, not its
speed; where a row states a pass list, the kernel must run in it. Category 8
checks the priced merge decision against cycles measured on the Sphinx SoC RTL.

The tests are `test/codegen/fusion/test_fusion_{1..8}_*.py`, 217 tests in eight
categories, one file per category. Each is a small model built from a template,
with ops plugged into its slots.

| Category | File | Tests | What it covers |
|---|---|---|---|
| [1. No anchor](#category-1-no-anchor-pointwise-chains-and-siblings) | `test_fusion_1_no_anchor.py` | 31 | pointwise chains, siblings, readers merged across a transpose |
| [2. One anchor](#category-2-one-anchor-with-a-prologue-andor-an-epilogue) | `test_fusion_2_anchor.py` | 90 | prologues, epilogues and ops beside a GEMM, conv, GEMV, SpMM-corrected GEMM, norm or softmax; a training step's norm statistics; pools in a conv's tail; split K |
| [3. Reductions](#category-3-reductions-inside-a-group) | `test_fusion_3_reductions.py` | 15 | row reductions and reductions to one value inside a group |
| [4. Two anchors](#category-4-two-anchors) | `test_fusion_4_two_anchors.py` | 12 | one matrix op per kernel, flash attention, sibling stacking |
| [5. Layout ops](#category-5-layout-ops) | `test_fusion_5_layout.py` | 45 | views, head splits, transposes and repeats, cats and slices, moves done by a load or lifted to it, reads across an in-place write |
| [6. Special groups](#category-6-special-groups) | `test_fusion_6_special.py` | 5 | outlier quantize, cache writes, `cond` branches |
| [7. Merge machinery](#category-7-merge-machinery) | `test_fusion_7_merge.py` | 11 | host ops, merge order, cycles, group size, fit, the DRAM rule |
| [8. Speed](#category-8-speed) | `test_fusion_8_speed.py` | 8 | the priced merge decision and the predicted cycles against the Sphinx SoC RTL |

The Why column cites two READMEs by section:
`src/voyager_compiler/backend/voyager/README.md` ("Voyager README") and
`src/voyager_compiler/codegen/fusion/README.md` ("fusion README").

## How the tests compile

This section and the three checks below are categories 1 to 7's; category 8
compiles priced (its own section).

Each test builds its model in bf16 as the one stage of a `Program`, quantizes it
under its scheme, lowers it with `Program.transform` (NHWC convs) and compiles
it end to end with `Program.compile`.

**Fusion runs unpriced, `--no-benchmark_fusion`.**
- A merge stands when it is legal, some tiling of the merged kernel fits, and
  the merged kernel moves no more DRAM than its two sides apart: each side's
  searched DRAM against the merged kernel's, all its passes included, plus twice
  each copy a stack causes. A tie keeps the merge. A merge that moves more is
  refused ("DRAM", with both byte counts). A copy into readers is judged the
  same way, the readers with their copies against the producer and the readers.
- When two legal merges compete for one op, the one that saves more DRAM
  traffic, counted from shapes, is tried first.
- Latency is not priced.

**Schemes and geometries:**
- E4 (E4M3), P8 (P8_1), I8 (INT8, int24 bias and accumulation) and MI8 (MXINT8,
  block 16) at 16x16.
- NF4 (MXNF4, block 64) at 64x64, with Sphinx's unit widths (MVM 2x the columns,
  reducer and accumulator 0.5x) and a double-buffered accumulator. A test may
  add the fp8 residual or the im2col stem.
- SPMM: NF4 with the outlier CSR, int6 inliers beside the lookup-table weights,
  at 64x64. The hand-built sparse GEMM's weight is stored as an MXNF4 conversion
  stores it (`MxNf4Weight`): 4-bit indices into the 16-entry int6 table, with
  its block scales.
- BF (bf16) and F8 (FP8 per-tensor) at 64x64.
- MF4 (MXFP4, block 32) at 32x32, training only. Training under F8 uses delayed
  scaling and e5m2 gradients.
- Every scheme gets a 2 MiB scratchpad in 16 banks. A test that must cut a tile
  or split K shrinks it (64, 128 or 256 KiB) and says so.

A row with no scheme runs BF.

## The three checks

Every pattern test checks three things.

### 1. Numerics

The compiled graph's results, and every input and buffer the uncompiled graph
writes in place (a training step's gradients, a delayed scaling's amax history),
match the uncompiled (transformed) graph's by the `--debug` check's rule
(`kernel_check.grade`, the top-level README): each result is read as rows of its
last dim and cut into 16 x 16 tiles, each tile's RMS error is divided by the
larger of its RMS and the result's, and the worst tile stays within 0.2, or 1e-3
when the graph reads and computes no quantized value and computes in float32 or
wider. Integers wider than 16 bits, bool and the outlier matrix must be exact. A
NaN never passes. Each result is graded as its logical dtype, MX codes with
their scales; the same rule grades `fusion_common`'s compiles.

### 2. Grouping

- The ops the test names share one kernel. "One kernel" below means every op of
  the model a kernel may hold: layout ops, cats, host data ops (pad, im2col,
  unfold) and ops on the host aside.
- The refusal it names is on the record, with its check and phrase. "NOT BUILT"
  means it is on the record's not-built list.
- Every candidate pair is either fused or refused for a named reason: fit,
  membership, cycle, stored weight, iteration space, legal passes, buffer write
  or DRAM. Candidate pairs are each producer→consumer pair and each pair of
  readers of one value, looked through the ops that rename elements and compute
  nothing: view, reshape, flatten, squeeze, unsqueeze, permute, transpose,
  as_strided, slice, cat, expand, a `select` of a size-1 dim and a `clone` to
  the contiguous format. A pad, an im2col or an unfold makes a new tensor and is
  read through no pair. A flash attention forms no pair.
- A refusal counts for a pair only when each of its sides is part of the final
  kernel of the op it holds.
- A refusal for "cost" fails the test.
- Where a row says no host copy, no op outside the kernels moves DRAM bytes (the
  estimator's traffic per op), but a move whose value is a result.
- Where a row states a pass list, the kernel runs in it, counted per unit and
  per round of a split reduction (first, middle, last, every step). A toolchain
  op (softmax, layer_norm, rms_norm) is one pass of its own.

### 3. DRAM bytes

Each kernel loads what its grouping gives it, reloads only what its tiling
revisits, and writes each result once.

- **Loads cover the grouping.** The buffers the kernel loads, each read once per
  element order its views read it in, are as many bytes as the inputs the graph
  gives it, from the shapes and stored dtypes of the graph fusion receives
  (`relu(x) + x.t()` in one kernel loads `x` twice). A slice reads its part, a
  broadcast reads its source, a pad a kernel loads through reads its source (its
  padding is filled on chip), a slice lifted onto the operands of the pointwise
  ops ahead of it reads their part, a cat is read piece by piece, and the values
  made inside the kernel (a member's result, its `getitem`s) are not loaded. A
  lookup table (an op's `qmap`, `scale_qmap`, `input_qmap`, `output_qmap`,
  `input_code`, `weight_code` or `output_code` argument) and a one-element
  immediate are not loaded.
- **Reads follow the tiling.** Each buffer is copied once per run of grid steps
  that address one of its tiles, the last grid dim innermost, so a kernel cut
  into row tiles or K rounds reloads what its walk revisits. Each copy reads its
  tile clipped to the tensor: a halo's padding is filled on chip, not read.
- Both are compared with the estimator's per-kernel read and write bytes, which
  count the DMAs the built program issues.
- Not checked: kernels that hold an op fusion created (a copy or a stack), a
  flash attention, an outlier quantize or a sparse GEMM (their sizes are not in
  the graph fusion receives), and kernels in a `cond` branch.

## Category 1: no anchor (pointwise chains and siblings)

`test_fusion_1_no_anchor.py`, 31 tests.

With no matrix op, norm, softmax or pool, the widest stream's shape is the
iteration space. Views move to the kernel boundary, broadcasts are allowed, and
slices are windows on the tile.

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R1.1 one chain per vector-unit row, 20 cases (BF unless noted) | tensor add then mul; stream − tensor; tensor − stream; mac `relu(0.5x + y)*z`; constant add/sub; constant mul/div/neg; div by a tensor; square; exp then relu; silu then qmx (NF4); silu then a tensor mul; `x + dq(r)` (NF4); per-channel dequant + relu (NF4); constant zero point + relu (NF4); broadcast row and column; one-element operand; relu read by a quantize and a qmx (NF4); input-scale dequant + relu + add (NF4); max as `a + relu(b − a)`; int1-mask `where` + add (NF4) | one kernel | Each op is a vector-pipeline stage on a fetch-0 stream (Voyager README, Which stage an op takes; Operands, fetches and the store) |
| R1.1 fetch dtypes | `relu(dq(int8 codes))` under MI8 | no kernel fetches the int8 codes: the dequantize is in no kernel | The MXINT8 vector unit reads bf16 and scales only |
| R1.1b | `relu(x) + x.t()` | one kernel; `x` loaded twice | The transpose is the load of `x.t()`, an input of its own (fusion README, Layout ops; One loop per kernel: The iteration shape) |
| R1.2 | `relu(x), x*0.5` | one kernel | Siblings share one load |
| R1.2a | `relu(x)` and `exp(x.reshape(256,64)*0.5)` | one kernel | The reshape moves to the boundary: one boundary shape |
| R1.2b | `a*s + 1` and `b*s`, `s` one element | two kernels; NOT BUILT, legal passes ("no op links") | The two share only a value passed whole, so nothing links their loops (fusion README, Loop axes of every tensor, step 4) |
| R1.3 | `x*0.5` read by `relu` and by `exp` through a transpose | one kernel | The readers share one loop: the exp runs its dims in the order (1, 0) (fusion README, One loop per kernel: The iteration shape), and fetch 0 reads `x*0.5` transposed (Voyager README, Operands, fetches and the store) |
| R1.3 | the chain `x*0.5 + 1` read by `relu` and by `exp` through a transpose | one kernel; neither `x*0.5` nor the sum written to DRAM | As above, the chain one pass ahead of the readers |
| R1.3 | `x*0.5` read by a qmx and by `exp` through a transpose | one kernel | As above; the qmx blocks run along the last dim, in loop order |
| R1.3a | `s*y, s.t()*y` returned together, `s = relu(x)` | NOT BUILT, iteration space | `y` would reach the two readers at one boundary shape in two orders (fusion README, One loop per kernel: The iteration shape, step 3) |
| R1.3b | `r, r.t().flatten() + b`, `r = relu(x)` | NOT BUILT, iteration space | The flatten merges the dims the transpose reordered: no address map in loop order (as above) |
| R1.4 | `relu(x).sum(-1, keepdim)*x` | one kernel | The reduced row is whole in the tile; a row the scratchpad cannot hold whole splits the group (R7.5) |

## Category 2: one anchor with a prologue and/or an epilogue

`test_fusion_2_anchor.py`, 90 tests.

The first matrix op, else a leading norm, softmax or pool, sets the iteration
space.
- A **prologue** is a vector pass writing scratch that the matrix pass reads
  (Voyager README, What rides a matrix op: Operands).
- An **epilogue** of pointwise ops (quantize and `quantize_mx` included) rides
  the matrix output (Voyager README, What rides a matrix op).
- A **norm, softmax or reduction** after a GEMM takes vector passes of its own
  in the same kernel.
- An op **beside** a GEMM makes a result of its own from the GEMM's inputs,
  reached by nothing the GEMM's result reaches. A chain of such ops that reads a
  value along K runs on the input's tiles, on the last step along each grid dim
  its values do not follow; any other chain runs with the epilogue (fusion
  README, Fusion Pattern: Ops beside a matrix op).

### GEMM

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R2.2 prologues, 4 cases | relu + quantize (I8); `x*g` + qmx (MI8); transposing prologue (F8); silu (BF) | one kernel | Prologue ops are vector passes ahead of the matrix pass; a transpose of an operand folds into its load (Voyager README, What rides a matrix op: Operands) |
| R2.2, training | softmax backward `(dP*P − P*rowsum)*s` into the key gradient `qᵀ @ dS` (BF) | one kernel | Its pointwise ops read kernel inputs and are the GEMM's prologue; the query's transpose folds into the load |
| R2.6 in training, 2 cases | a training step of `mean(rms_norm(r + o(a)) * t)` under F8 (delayed scaling) and MF4 | the projection and the norm's row mean one kernel; the loss and the gradients written in place checked | The norm's statistics are vector passes in the GEMM's kernel (R2.6) |
| R2.3 | `s = x*0.5` read by two sibling linears (BF) | one kernel: the stack, `s` its prologue | The stack is a merge, tried before any copy; `s` then has one reader |
| R2.3 | `s = x*0.5` read by two linears (BF), one through a transpose | copied into each GEMM's kernel | The two read `s` two ways, so they do not stack; no merge is left, and the copy is legal, so `s` never goes to DRAM |
| R2.3 limits, 2 cases | five readers; a 31-op producer | not copied | Cap of 4 readers; limit of 30 ops (fusion README, Special rules) |
| R2.3 | `x / x.sum(-1, keepdim)` read by two sibling linears (BF) | one kernel: the sum and the divide, the stack's prologue | Merges go before copies: the sum joins the divide (its reader), the linears stack, and the divide then has one reader. The reduction itself is never copied |
| R2.4–R2.7 epilogues, 15 cases | add + relu (E4); channel scale (P8); fetch-0 slice operand (MI8); gelu + qmx (MI8); qmx (NF4); extra output `(relu, quantize)` (BF); dequant + relu + quantize (I8); `r − y` and `0.5y + r` (BF); layer_norm after the GEMM (BF); softmax + qmx (NF4); row sum with N = OC and N > OC (BF); `qmx(relu(linear_mx(qmx(x*g)) + r))` (MI8); MX + codebook decode (NF4) | one kernel | Pointwise ops ride the matrix pass on the vector stages it leaves free; a norm, softmax or sum never rides and takes passes of its own (Voyager README, What rides a matrix op; Ops the toolchain expands) |
| R2.6, 2 cases | bert's output block: `layer_norm(y + r)` returned and quantized (NF4); Llama's o_proj: `h = r + y` returned, `rms_norm(h)` + qmx (NF4) | one kernel | A norm after a GEMM takes vector passes of its own in the GEMM's kernel; a returned sum is read from its output tile |
| R2.4b | qmx epilogue (NF4) on a scratchpad that cuts N (64 KiB) | the search cuts N; the GEMM and the qmx one kernel, and the data tile is whole 64-element blocks; the input quantize R DRAM (merged moves more DRAM than apart) | One MX scale per block, so a tile holds whole blocks (fusion README, Special rules: `quantize_mx`) |
| R2.5 | `y − dq(r)` (NF4) | one kernel, correct numbers | The subtract of a scaled side operand is stage 0's mac with the scale negated (Voyager README, Which stage an op takes) |
| R2.5 | NF4 basic, downsample and identity blocks with the fp8 residual | no grouping claimed; numerics and DRAM checked | — |
| R2.5 | NF4 basic block into the next conv, fp8 residual: the sum has one output | the second conv, the residual's dequantize, the add, the relu and the next conv's qmx are one kernel | The fp8 dequantize and add ride the matrix pass when the sum has one output (Voyager README, Placement: dequantize on the input side) |
| R2.6 | eager scores `softmax(q@kᵀ*s + mask)` (BF) | one kernel | The scale and mask ride; the softmax follows |
| R2.11, 2 cases | `y = x*2; return l(y), y*3`, K = 512, N = 512 and 1024 (BF) | one kernel; the search cuts N; passes `V[mul]` every step → `V[mul]` (`y*3`) on the last N step only → `M[linear]` every step; `y*3` written once | `y*3` reads `y` along K and nothing the result reaches, so it runs beside the GEMM on the input's tiles, once per tile: on the last N step, where its tile is stored (fusion README, Fusion Pattern: Ops beside a matrix op; Voyager README, What rides a matrix op: Operands) |
| R2.11 | `matmul(x*2, w), w*3`, x `[128, 512]`, w `[512, 256]` (BF) | one kernel; `w*3` written once | The layout here stores the weight `[K, N]` as `w` is: the matmul loads plain tiles of `w`, which a pass beside it reads (fusion README, Ops beside a matrix op) |
| R2.11 | `matmul(x*2, w.t()), w*3`, x `[128, 512]`, w `[256, 512]` (BF) | two kernels; `w*3` NOT BUILT, legal passes ("its weight, loaded transposed") | The layout here stores the weight `[K, N]`, so the matmul's load transposes `w`: `w*3` would read a transposed tile, not a plain tile of `w`. A chain on a weight loaded as stored (`matmul(x*2, w), w*3` here) merges (fusion README, Ops beside a matrix op) |
| R2.11 | `y = x*2; return l(y), amax(abs(y), -1, keepdim)`, K = N = 512 (BF) | one kernel; the search cuts N; the amax written once | A reduction beside the GEMM runs on the last N step of each row tile |
| R2.11 | `y = x*2; return l(y), amax(abs(y))`, 256 rows, K = N = 512 (BF, 256 KiB: at 128 KiB the amax stays apart) | the GEMM's kernel holds the amax; the search cuts M and N; `mul` R DRAM (merged moves more DRAM than apart) | A full reduction beside the GEMM writes its partials on the last N step of each of its tiles and folds them on the last step (Voyager README, The reducer and the accumulator: Across tiles) |
| R2.11 | `r = mean(x*x, -1, keepdim); return l(x*r), exp(r)*3`, K = 256, N = 512 (BF) | one kernel; passes `V[mul, mean]` → `V[mul]` → `M[linear]` → `V[exp, mul]`, every step | The exp chain reads no value along K, so it runs with the epilogue on the result's tiles and reads `r` as the prologue made it: the mean is computed once |
| Split K, 9 cases (scratchpad 64 KiB, K = 2048) | relu; residual (I8); qmx (NF4); fp32 accumulate; bias; tensor add + relu; silu; double-buffered accumulator (NF4); residual add + layer_norm, bert's output block (NF4) | one kernel, input quantize included; the search must split K. bert's output block: the add and the norm R DRAM (merged moves more DRAM than apart) | The quantize is a prologue, so each K slice is quantized once; the tail rides the last round (Voyager README, What rides a matrix op: Split K) |

### Conv

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R2.8, 1x1 | 1x1 stride-2 downsample (P8); 1x1 with a relu prologue (MI8) | one kernel | A 1x1 conv follows the GEMM rules |
| R2.8, kxk | 3x3 + dequant + relu + quantize (I8); 3x3 stride 2 (E4); 3-channel stem (E4) | conv and its tail are one kernel; the input quantize is refused by membership ("a conv wider than one tap takes no prologue") | Each output tile reads a halo of the prologue's tiles (fusion README, Fusion Pattern: An anchor with a prologue and an epilogue) |
| R2.8 | `conv3x3(relu(x))`, 64 channels (BF) | R membership, same phrase | As above |
| R2.11 | `y = x*2; return conv1x1(y), y*3`, 64 to 32 channels, 16x16 (BF) | one kernel; `y*3` written once | A 1x1 conv's input tiles cover each element once: plain tiles a pass beside the conv reads (fusion README, Ops beside a matrix op) |
| R2.11, 4 cases | `y = x*2; return conv(y), y*3`, 64 channels in (BF): 3x3 padding 1 to 64; 1x1 stride 2 to 32; 1x3 padding (0, 1) to 32; 4x4 stride 4 to 32 on 18x18 (16x16 for the others) | two kernels; `y*3` NOT BUILT, legal passes ("whose tiles do not cover each element once", naming the dim and the reason); the prologue R membership where the window is wider than one tap (R2.8) | A side branch reuses a conv's input tiles only when they cover each input element once: along each dim the window equals the stride, undilated, unpadded, and the windows reach the input's end (a 1x1 or a patch conv). A wider window overlaps the next tile (the halo); a narrower or dilated one skips elements; windows short of the end miss its last rows. The 1x3 is plain along its rows only, so a check of one dim misses it (fusion README, Ops beside a matrix op) |
| R2.8b | stem over 3 channels (E4) | its kernel is one grid step; the R2.8 kxk grouping | A non-MX conv over 3 input channels is built with no mapping: the toolchain tiles it (Voyager README, What rides a matrix op: Operands) |
| R2.8 | im2col stem with `relu_` (NF4); vit patch embedding (NF4) | stem: one kernel; patch embedding: the GEMM and every op after it (the position add) one kernel | The flatten and transpose are views; the add rides the matrix pass |

### GEMV (one output row)

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R2.4 on MVM, 6 cases | qmx prologue + relu (NF4); decode `q@kᵀ*s + m`, head 128 (NF4); `silu(y)*u` + qmx (NF4); head store + qmx (MI8); dequant + relu (F8); split K + residual + rms_norm + qmx (NF4) | one kernel | A quantized GEMV runs on the matrix-vector unit, which feeds the vector unit and leaves it every stage (Voyager README, Placement; What rides a matrix op). The decode key cache is read as the MVM's weight with no transpose |
| R2.4 on a vector GEMV, 4 cases (BF) | relu; split K add + layer_norm (128 KiB: at 64 KiB the double-buffered 256 x 64 weight tile fills the scratchpad); tanh prologue; head store | one kernel. Passes: relu `V[linear, relu]`; split K `V[linear, add(r)]` first → `V[linear, add(psum)]` middle → `V[linear, add(psum)]` + `V[layer_norm]` last; tanh `V[tanh] → V[linear]`; head store `V[linear+b, mul]` | One launch runs the dot product and its epilogue: every stage is left to the tail, but no tensor at stage 0, where the weight holds fetch 1 (Voyager README, What rides a matrix op; Operands, fetches and the store). Split K adds the running sum on every round, so r rides round 1 (Split K). A pass writes one output, so the norm reads the stored sum. tanh is a polynomial over stages 0 to 2, a pass of its own ahead of the dot product (Which stage an op takes). One row in head order is the dense row |

### SpMM-corrected GEMM (SPMM, outlier quantize)

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R2.4 on SpMM, 5 cases | the correction alone; + relu; + tensor add; + silu; GLU `silu(y)*u` | the GEMM and its epilogue are one kernel, apart from the outlier quantize | The SpMM sum takes stage 0, leaving stages 1 to 3 and fetch 2 to the tail (Voyager README, What rides a matrix op). The outlier quantize ends its group (R6.1). The 32-row weight-scale buffer bounds the GEMM's tile, which the GLU leaves free, so it refuses tilings, not the GLU's merge (Voyager README, Outlier GEMMs) |
| R2.4 on SpMM, split K | + residual | one pass per round: `M+S+V[gemm, spmm-add, add(r)]` first, `M+S+V[gemm, spmm-add, add(psum)]` middle and last | The SpMM sum holds stage 0 every round and the running sum's add takes fetch 2, the one tensor stream left, so r rides round 1 (Voyager README, What rides a matrix op: Split K) |

### Norm or softmax as the anchor

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R2.9, 3 cases | `layer_norm(x + r)*g` + qmx (NF4); rms_norm + qmx (NF4); `softmax(s*x + m)` + quantize (I8) | one kernel | The reduced dim is whole in the tile; a softmax or norm opens a pass that reads a buffer, so a prologue is stored first (Voyager README, Which stage an op takes; Ops the toolchain expands) |
| R2.9c | `rms_norm(x)*g`, both `[512, 1024]` (BF) | one kernel | Legal and fits |
| R2.9b | training `batch_norm` | on the host, in no kernel | Its batch statistics have no vector-unit chain (the decomposition is inference-only), so the placement rules put it on the host (Voyager README, Ops no unit computes) |
| R2.9 | `softmax(x*0.5, 0)` | rewritten into vector reductions; one kernel | The toolchain softmax is last-dim only, so a softmax over another dim is rewritten into an amax, an exp-sum and a divide |

### Conv with a pool in its tail

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R2.10, 4 cases | global avg pool after 1x1 + relu (MI8); max pool after 3x3 + relu (BF); avg pool after a split-K 1x1 (NF4); global avg pool after hardtanh (MI8) | one kernel, input quantize included; the pool after split K R DRAM (merged moves more DRAM than apart) | The pool is a later vector pass on the conv's tile (Voyager README, Which stage an op takes; fusion README, Special rules: Pools) |
| R2.10 | 3x3 conv cut into row tiles (128 KiB) + 3x3/2 max pool | the search cuts row tiles; R fit | A pool whose windows cross a cut tile stays apart (fusion README, Special rules: Pools) |

## Category 3: reductions inside a group

`test_fusion_3_reductions.py`, 15 tests.

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R3.1 | `exp(x − amax(x))`; `relu(x) / sum(|x|)` | one kernel | The reduced value is kept in scratch and read back spread over every lane of its vectors (Voyager README, The reducer and the accumulator; Operands, fetches and the store) |
| R3.1b | `x / amax(|x|)` per 16-channel block | R legal passes | No fetch repeats one element over part of a vector beside others; a value per row spread over whole vectors is read (Voyager README, Operands, fetches and the store) |
| R3.1a | `relu(x + v[:,None]).sum(-1) + v` | one kernel | A value after a reduction reads an input the main stream reads: loaded once, each reading it at its own index (fusion README, Reductions) |
| R3.1c | `t = a*b` read by `t*c` and by `t.sum(-1)` | one kernel; passes `V[mul, mul]` → `V[mul, sum]`, every step | `t` stays on the pipeline: the sum's pass computes it again at its head and reads `a` and `b`, so no buffer holds `t` (Voyager README, How passes form) |
| R3.2 | `y = rms_norm(x)`, `amax(|y|)` | one kernel | A full reduction is a running output nothing in the group reads |
| R3.2 | `x / amax(|x|)` | R membership ("read inside the group") | A full reduction may not be read inside its group (fusion README, Checks) |
| R3.2, R3.2a | `amax(relu(x))` and `(x*y).sum(0)` over `[4096, 1024]` | one kernel each; passes `V[relu, amax]` (or `V[mul, sum]`) every step → `V[amax]` (or `V[sum]`) on the last step; no host pass | The reducer and accumulator restart for every value, so each step writes its partials and one vector launch on the last step combines them. Past 1023 reducer vectors of slots the combine of a full reduction takes more launches; a leading-dim combine of more than 1023 rounds has no pass list, so the search takes fewer rounds (Voyager README, The reducer and the accumulator: Across tiles) |
| R3.2b | `(a*b).abs().amax()` and `(a−b).sum()` over `[4096, 1024]` | one kernel; passes `V[mul, abs, amax]` every step → `V[amax]` on the last step, then `V[sub, sum]` every step → `V[sum]` on the last step; no host pass | Each reduction writes one slot of its partials per step and folds them on the last step, so each holds its slot buffer across the steps and the two never share one (Voyager README, The reducer and the accumulator: Across tiles) |
| R3.1 | row `amin(relu(x), -1)`; softmax backward; log_softmax | one kernel | amin is `−amax(−x)` (Voyager README, Ops no unit computes) |
| R3.2 | `min(relu(x))`; a scalar after `sum(...)` | on the CPU, in no kernel | No unit computes a full min; scalar steps run on the host (Voyager README, Which stage an op takes; Units) |

## Category 4: two anchors

`test_fusion_4_two_anchors.py`, 12 tests.

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R4.1 | `l2(relu(l1(x)))` | R membership ("two matrix ops") | One matrix op per kernel (fusion README, Checks) |
| R4.1 | causal `relu(sdpa(q,k,v))`, BF; NF4 with the int1 mask | the attention is a kernel of its own | Flash attention has its own search and builder (fusion README, Candidates) |
| R4.2, 2 cases | `linear(softmax(x))`; `linear(rms_norm(x))`, Llama's input norm (NF4) | R membership ("never the prologue of a matrix op") | Design rule (fusion README, Fusion Pattern: An anchor with a prologue and an epilogue; Voyager README, Grouping) |
| R4.3 | Llama's MLP `down(silu(gate(x)) * up(x))`, 64 rows (MI8) | gate and up stacked (interleaved) into one GEMM, whose kernel runs the silu, the product and down's qmx; down a kernel of its own | Legal stack; the GLU is its epilogue (R2.4); one matrix op per kernel (R4.1) |
| R4.3 | Llama's q, k, v split into heads (4, 2, 2 of 64), one decode token (NF4) | stacked into one GEMM, one kernel with the input's quantize | Same activation, same weight dtype (fusion README, Special rules: Sibling stacking); each head transpose moves dims of one element, so each result is a contiguous run of the stacked tile |
| R4.3 | the same at 64 prefill tokens (NF4) | stacked into one GEMM, one kernel with the input's quantize | Unpriced, a stack stands when it moves no more DRAM than its sides apart: stacked, one kernel reads the input once; apart, each GEMM reads the quantized input from DRAM |
| R4.3, 2 cases | `silu(gate(x)) * up(x)` and a third linear of `x`, 64 rows (I8, E4) | gate and up stacked into one GEMM; the third linear a kernel of its own; the input's per-tensor quantize copied into the stack's kernel, so no kernel writes the quantized input | A stacked part reads its input in the stack's kernel, which holds its own copy of the quantize |
| R4.3c | gate and up, one token, bf16 | stacked into one GEMV, whose kernel runs the silu and the product | Vector-unit GEMVs stack like any legal merge, by the usual rule |
| R4.3 | three siblings, one left in bf16, one token (NF4) | a refusal naming the two units: the bf16 GEMV on the vector unit, the MXNF4 ones on the matrix-vector unit | GEMVs on two units never stack (fusion README, Special rules: Sibling stacking) |

## Category 5: layout ops

`test_fusion_5_layout.py`, 45 tests.

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R5.1 | `relu(x.flatten(1))*2` | one kernel | Views move to the boundary |
| R5.1a | `exp(relu(x).t().reshape(3,8))` | one kernel | The transpose is lifted to `x`, whose load does it; the reshape then regroups the loaded tile (fusion README, One loop per kernel: The iteration shape, step 4) |
| R5.2a | `sum(x.view(64,16,16), 2).t() + y` | two kernels: R legal passes; no host copy | Fetch 0 swaps the last two dims only when both are multiples of the array's columns (16 is not); the add's kernel loads the stored sum through the transpose (fusion README, Layout ops) |
| R5.2b | `relu(matmul(x, w).t())` | one kernel; one pass `M+V` | The transpose moves behind the relu into the store (fusion README, Layout ops) |
| R5.2c, 2 cases | `sum(x.view(r, 64, 4), 2).t() + y`, r = 64 and 128 | one kernel; `V[sum]` → `V[t, add]` at 64 rows, `V[sum]` → `V[t]` → `V[add]` at 128 | Fetch 0 delivers a transposed tile in tile order, fetches 1 and 2 row-major: a side operand shares the pass only at as many rows as the array's columns |
| R5.2d | `relu(layer_norm(x).permute(0, 2, 3, 1))`, x [1, 128, 1, 64] | one kernel; `V[layer_norm]` → `V[permute, relu]` | A vector pass judges and writes a permute on its tile with the dims of one element dropped: a [128, 64] transpose |
| R5.3, 5 cases | head split of a GEMM with heads of 64, 192 and 32; head split + qmx (MI8); Llama prefill's V heads returned (the cache) and quantized (NF4) | one kernel | The writer splits a power-of-two head that keeps the last dim; otherwise a vector permute (fetch 0) or the host (Voyager README, Operands, fetches and the store) |
| R5.3 | head split on a projection cut into tiles of one head and K rounds (NF4, K = 2048, 64 KiB) | the search cuts the heads and K; the GEMM and the split one kernel; the input quantize R DRAM (merged moves more DRAM than apart) | The last round writes each tile in head order |
| R5.3b | GEMM, head split, `+ b` | one kernel; passes `M` → `V` | The add reads the result through the view and the permute, read by fetch 0 (fusion README, The iteration shape) |
| R5.4 | `linear(x.t())`; GQA repeat in `q@repeat(k)ᵀ` | one kernel | A transpose folds into the load, a repeat into the tile address (Voyager README, What rides a matrix op: Operands) |
| R5.5, 3 cases | `cat(relu(a), exp(b))*2`; rotary; rotary + qmx over a head of 128, halves of whole 64-blocks (NF4) | one kernel | Cat pieces are written densely (fusion README, Fusion Pattern: Layout ops) |
| R5.5 | rotary on q_proj's heads (NF4) | NOT BUILT, iteration space; the rotary is a kernel of its own | The heads' halves and the whole-head tables are two loops of different extents |
| R5.5c, 2 cases | two slices on one op; a rotary piece that is not whole 64-blocks before a qmx (NF4) | two slices: one kernel; the rotary piece refused ("a pass writes one dense run") | Each slice of a kernel input is a load of its own run; a cat whose piece cuts a block is joined on chip, where a computed piece's window must be one dense run. The strided window store is R4.3's prefill row |
| R5.5d | `relu(x) + exp(x[:, :128]).sum(-1, keepdim)` | one kernel; `x` loaded once | A slice of an input the kernel also reads whole is a window of that input's tile, loaded once (fusion README, Layout ops) |
| R5.6, 7 cases | `relu(x.t())` at [512, 4096]; `x[:, :128] + x[:, 128:]`; `relu(x.permute(1,0,2))`; `relu(x.permute(2,0,1).reshape(64, 2048))` on [64, 32, 64]; strided slice `relu(x[:, ::2])`; a GEMM over `pad(x, (0, 64))`; `conv3x3(pad(x, 1))`, 64 channels (BF) | one kernel; no host copy | A kernel, vector or matrix, takes every slice, permute and constant pad on a value it loads, and its load does the move (a conv's input pad only of the conv's own fill); a view behind it only regroups. The element-strided `x[:, ::2]` is gathered by the DMA on its load: half of `x` read (Voyager README, Operands, fetches and the store) |
| R5.6a | `x.t() / amax(\|x.t()\|)` | two kernels (R membership, R3.2); no host copy | Each kernel reading through a move loads through it |
| R5.6b | `t = x.t()` read by `relu` and `exp` | one kernel; no host copy; `x` read once | Copies of a move that meet in one kernel load the value once |
| R5.6c | `conv3x3(pad(x, 1, value=1.0))` (BF) | R legal passes ("a fill of"); the pad stays a host op | A conv's input load pads with the conv's own padding fill only (Voyager README, What rides a matrix op: Operands) |
| R5.6d | `linear(x, w, b[::2])` (BF) | NOT BUILT, legal passes ("doing other than the swap of its last two dims"); the slice stays a host op | A GEMM's bias, scales and CSR arrays load a swap of their last two dims or a repeat only (Voyager README, What rides a matrix op: Operands) |
| R5.7, 3 cases | `exp((x*w).t())`, w [64, 256] and [256]; `relu(x).t() + y` | one kernel, one pass; no host copy | A slice or permute behind plain pointwise ops is lifted to the group's input, onto every tensor operand, where the load does it (fusion README, One loop per kernel: The iteration shape, step 4) |
| R5.7d | a window of a window, `exp(relu(x)[:, 16:144][:, 8:72])` | one kernel; no host copy | The slices behind the relu are lifted to its input and compose into one run |
| R5.7a | `qmx(x)`'s scales returned beside `data.t()*0.5` | one kernel; two passes | No lift over an op that names an axis |
| R5.7b | `relu(pad(x + 1, (0, 64)))` | no host copy; the padded columns zero | A pad is never lifted; the relu's kernel loads the add's result through it |
| R5.7c | `relu((e * e).t())`, `e = exp(x)` | one kernel; no host copy | The lift takes an operand read twice through the move once (fusion README, One loop per kernel, step 4) |
| R5.8a | `exp(cache.t())` read before an `index_copy_` into the cache, scaled after it | correct values: the old slot in the result, the new one in the cache | A kernel loading through a move never reads a buffer's contents across its in-place write (fusion README, Layout ops) |
| R5.8b | as R5.8a, the cache a graph input written by slice assignment | correct values; R buffer write | A move on an input written later is not taken into a kernel standing after the write, so the write stays in place |
| R5.8c | `exp(cache[16:48])` read before an `index_copy_`, scaled after it | correct values; no load of the cache after the write in `model.txt` | A host slice read past a write is a copy made ahead of it, never a window of the buffer (fusion README, Layout ops) |
| R5.8d | the cache written, read through a transpose, written again, the read scaled after both | correct values: the first write, not the second | A read between two writes sees the first; its old contents are read under any name, an earlier store's result included |

## Category 6: special groups

`test_fusion_6_special.py`, 5 tests.

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R6.1 | Llama's input norm into its outlier quantize, `linear_mx(qmx_outlier(rms_norm(x)))` (SPMM) | the norm and the outlier quantize one kernel, holding no GEMM; R membership ("an outlier quantize never joins a matrix op") | The outlier quantize ends its group (fusion README, Special rules; Voyager README, Grouping); the norm's merge is legal and fits, so unpriced it stands |
| R6.1a | `qmx_outlier(rms_norm(x.t()))` into its GEMM (SPMM) | NOT BUILT, legal passes ("a data move on an input of an outlier quantize's kernel") | A data move on an input of an outlier quantize's kernel is not built (Voyager README, Grouping) |
| R6.2 | one CSR read by two GEMMs (SPMM) | no grouping claimed | The CSR is cut once; the second consumer is pinned to its tiles (Voyager README, Outlier GEMMs) |
| R6.3 | `relu(x)*0.5` written into a cache by `index_copy_` | the write joins no group | A cache write is a host store (fusion README, Special rules: Cache writes) |
| R6.4 | `cond(sum(x) > 0, softmax(x)*2, exp(x)+1)` | each branch is one kernel of its own; the estimator prices the cond at its slower branch, the softmax's | Each top-level branch is grouped alone (fusion README, Candidates). A predicate on tensor data has no value before the run, so the slower branch is charged; a scalar predicate (a position, a loop index) picks its branch. Numerics and no cost refusal checked |

## Category 7: merge machinery

`test_fusion_7_merge.py`, 11 tests.

| Rule and test | Example | Expected | Why |
|---|---|---|---|
| R7.1, 4 cases | `sin`, a compare's `where`, `floor_divide`, elementwise `sqrt` between pointwise ops | the op is on the CPU, in no kernel | No unit computes it (Voyager README, Which stage an op takes) |
| R7.2 | `l0(a) + l1(b)`, a `[64,256]` and a one-row product | the add joins `l0` | The larger DRAM saving merges first (fusion README, Candidates) |
| R7.3 | `p + l2(l1(p))`, `p = softmax(x)` | R cycle | A path would leave the group and come back (fusion README, Checks) |
| R7.4 | 30 binary ops over 3 inputs | one kernel | No group-size cap (fusion README, How Inductor does it) |
| R7.4 | 31 adds over 32 inputs | R legal passes, naming the counters | The SoC has 32 sync counters, one kept for the SoC emitter (Voyager README, Units: Sync counters) |
| R7.5 | `relu(x).sum(-1)*x` over a 65536 row, 64 KiB scratchpad | the group splits; R fit | A group failing fit splits into its last merge's sides. The sum is spread back over the whole row, and no tiling of a 64 KiB scratchpad holds a 128 KiB row |
| R7.6 | input quantize of an NF4 `[64, 256] @ [256, 512]` on 64 KiB | R DRAM | Unpriced, a merge stands when it moves no more DRAM than its sides apart; merged moves more DRAM than apart |
| R7.7 | `y = x*2; return matmul(y, y.t()), y*3`, `[128, 512]`, priced, on the tiny accelerator (`compile_and_read`), whose GEMM layout reads `y.t()` as `y` | one kernel, correct results | `y` is both operands, each read from a buffer of its own (the second computed again); a tiling whose buffer holds both beside the pass of `y*3` cannot be priced and is left out of the search ("not priced"); another tiling is priced (fusion README, Checks: Fit) |

## Category 8: speed

`test_fusion_8_speed.py`, 8 tests.

These compile with every merge priced (`--benchmark_fusion`, the compiler's
default) at the Sphinx SoC geometry (`SPHINX_SOC`), and check the decision
against the faster mapping the SoC RTL measured (`sims/vcs/run_soc.py`), plus
the numerics. The SoC testbench moves DRAM data at no bus cost, so its cycles
count passes, overlap, tiles and dispatches, not DRAM traffic. A case whose
measured gap is inside the merge rule's margin expects the merge: of the options
within 1 % of the fastest one's latency, the one moving the fewest DRAM bytes
wins (`pick`).

| Test | Example | Expected | Why (SoC cycles) |
|---|---|---|---|
| R2.9c within the margin | `rms_norm(x)*g`, `[256, 1024]` (BF) | one kernel | Merged 51368, apart 51008: 0.7 % slower, inside the margin, and the merge saves the norm output's round trip |
| Equal speed | `relu(exp(x))`, `[256, 1024]` (BF) | one kernel | 34208 merged and apart; the merge saves DRAM |
| R2.3 at Sphinx | `s = x*0.5` read by two NF4 linears sharing one qmx | the mul and the qmx one kernel | The mul inside the qmx pass costs nothing (7303 either way); stored apart it takes a pass of 4456 |
| R7.2 at Sphinx | `l0(a) + l1(b)`, a `[256, 256]` and a one-row product (NF4) | the add joins `l0` | Riding the big GEMM 16195, apart 17243 |
| Split-K prologue | the input qmx of an NF4 GEMM with K = 2048 | the qmx and the GEMM one kernel | Fused 10136, apart 8888 + 3267: each K slice's quantize overlaps the matrix passes |
| Conv kernel prediction | two NF4 identity blocks with the fp8 residual, 64 channels on 8x8, DRAM free | `b2` runs M[conv] then two vector passes; its prediction is at most the fixed latencies the model leaves out below the SoC | SoC 2346; the matrix pass ends the array skew (192) plus its 256-beat store after its last row |
| Riding half | the same blocks: the dequantize and add riding `c1`'s conv | the riding pass takes its 256-beat store plus the 64-cycle launch from its first row | The SoC's riding pass filled and drained the vector pipeline (55 + 4) |
| Priced record | `l1(relu(l0(x)))` (BF, at its default geometry, not the SoC's) | the record lists the option the relu did not take as a cost refusal, with its price | Every merge is priced as it is tried |
