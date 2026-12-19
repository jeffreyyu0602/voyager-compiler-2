# The Voyager backend

This folder tells the shared lowering (`codegen/`) what a Voyager accelerator
can do: which unit runs each op, which ops share one pass, which kernels share
one tile loop, and what each tiling costs.

Paths are relative to this folder, except those starting with `codegen/`,
`quantization/` or naming a top-level module (`hardware_config.py`,
`cli_args.py`), which are relative to `src/voyager_compiler/`. Hardware paths
(`src/`, `toolchain/`, `soc/`, `runtime/`) are in the Voyager accelerator
repository, https://github.com/jeffreyyu0602/voyager-lite. A question about what
the hardware does is settled there, by reading its RTL and running its
simulations; effects that only the whole SoC shows, such as scratchpad bank
sharing, are measured with the Sphinx SoC repository,
https://github.com/jeffreyyu0602/sphinx (its `sims/vcs/run_soc.py`).

## Terms

| Term | Meaning |
|---|---|
| pass | one launch of a hardware unit over one tile |
| kernel | the ops that share one tile loop |
| pass list | the passes a kernel runs on each grid step |
| prologue | the ops of a kernel that compute its matrix op's operands |
| tail | the ops of a kernel behind its matrix op |
| beside | the ops of a kernel on its matrix op's input tiles that feed it nothing (fusion README) |
| host | the control CPU (`HOST_UNIT`) |
| dot product | an unquantized GEMV, run on the vector unit |

## Files

| File | Holds |
|---|---|
| `config.py` | the hooks: `runtime_model` and `backend` |
| `model.py` | `VoyagerModel`: `select_instructions`, `can_fuse`, `prepare` |
| `units.py` | `unit_of`, the dtype checks, the sync counters |
| `stages.py` | the vector stage rule (`classify`, `Pipeline.take`) |
| `decompositions.py` | ops rewritten into vector ops; the softmax split |
| `banks.py` | bank streams, the phase price, the bank grouping |
| `plan/vector.py` | a vector or pool kernel's pass list; reductions |
| `plan/matrix.py` | the pass list around a GEMM, GEMV or conv |
| `plan/outlier.py` | the pass list ending in `quantize_mx_outlier` |
| `cost/gemm.py` | fit and price of a GEMM or conv on the array |
| `cost/grid.py` | fit and price of every other kernel |
| `cost/attention.py` | fit and price of a flash attention |
| `cost/choice.py` | a kernel planned two ways, each tiling priced under both |
| `cost/pricing.py` | the per-pass prices the models share |
| `cost/step_program.py` | a kernel's program, timed by the estimator's rules |
| `bufferize/` | the SpMM unit's two CSR builders |

## The dtype and placement rules

### 1. The hardware never decides model dtypes

- The model has its own dtype. A model-dtype setting defaults to
  `--vector_unit_dtype`.
- A GEMM's activation takes the `--activation` dtype, and its weight the
  `--weight` dtype. Without the flag, each takes the dtype it consumes.
- A GEMM's accumulation is in `--accumulation_dtype`, including a K split's
  explicit adds.
- An integer accumulation (e.g. INT8's int24) is never written to memory: the
  GEMM's dequantize is fused into it.
  - In a K split, the fused dequantize runs on each round's partial, so the
    partial written and the explicit add are in the dequantized dtype.
- Every other op computes in the dtype of what it consumes, by PyTorch's type
  rules and the model's own casts.
- Quantization and autocast can make a model mixed precision.

### 2. The hardware

- **Matrix unit:** accumulates and outputs in `--accumulation_dtype`, through
  its own ports. We assume this for now.
- **Vector unit:** runs, accumulates and outputs in `--vector_unit_dtype`.
- **Vector unit:** can also read and write `--accumulation_dtype` (assumed for
  now), so every cast between the two runs on the vector unit.
- **Vector unit:** a fetch reads a value broadcast along the last dim, one
  element per row spread over consecutive lanes (a `[rows, 1]` value read as
  `[rows, width]`, of any width), with no expanded copy loaded (the owner's
  assumption, 2026-11-29 and 2026-12-15; today's RTL does not do it).
- BF16 and FP16 can run on FP32 hardware, not the reverse.

### 3. Placement

Each op goes to its unit if that unit supports the op's dtype; otherwise it runs
on the host. Matrix ops go to the matrix unit; vector ops and reductions go to
the vector unit.

- **GEMM.** The matrix unit's input dtypes are those `--matrix_input_dtype`
  lists (required; one dtype or a list, e.g. `lut4_to_int6 int6`). A GEMM whose
  inputs are not in those dtypes runs on the vector unit if the vector unit
  supports their dtype (e.g. BF16 inputs on a BF16 or FP32 vector unit), else on
  the host.
- **Per-tensor quantized operand.** Runs on an MX matrix unit when its element
  dtype matches the MX element dtype: int8 per-tensor runs on MXINT8 hardware,
  not on MXNF4 hardware.
- **GEMV** (a one-row GEMM, such as an `fc` head). Unquantized, it runs on the
  vector unit, in the vector unit's dtype; quantized, on the matrix-vector unit.
- **Quantize.** Placed like any op, by its input dtype.
- **Dequantize on a GEMM's output side.** Runs on the vector unit (its stage 0)
  only from `--accumulation_dtype` to `--vector_unit_dtype`; any other
  output-side dequantize runs on the host.
- **Dequantize on the input side**, fused into the op that consumes it. The
  vector unit decodes codes in the dtypes `--vector_input_dtype` lists (every
  dtype when it lists none). Codes it cannot decode are decoded by the fetch of
  the GEMM that reads them, so the dequantize must share that GEMM's kernel;
  when no GEMM reads them, the dequantize runs on the host. Examples:
  - the `--residual` FP8 dequantize, fused with the residual add on the vector
    unit;
  - the 1-bit mask, fetched and dequantized in the vector unit;
  - the KIVI 2-bit cache, dequantized in the matrix-vector unit's fetch in
    decode, and on the host where a quantize reads it (the prefill's stored
    prompt, decode's cache fold).
- **Flash attention.** No special handling.
  - It is built only when the user passes `--attn_implementation sdpa`, which
    the user does only when all of it can run on the accelerator.
  - Each of its steps is placed by these rules. A step no unit runs is not
    built: the compiler raises `NotImplementedError`, as it does for an
    unquantized attention whose scores' dtype is not its value's.
  - Without the flag, attention is separate ops, each placed by these rules.

### 4. Compile any flag combination

Compile any flag combination, even if no Voyager hardware build matches it yet.

### 5. Quantized convolution inputs

Replication supports per-tensor only, and an MX convolution must be padded.

- Replication is used only when the quantization scheme passed in is per-tensor
  and the convolution fits whole (replication is never tiled).
- The scheme is never changed to make replication possible, and replication is
  never chosen because a convolution does not fit.
- An MX convolution is padded to whole MX blocks and tiled like any convolution,
  splitting the kernel window when it does not fit whole.
- A stem converted by `--conv2d_im2col` is an ordinary GEMM and uses the MX
  scheme passed in. A family's per-tensor first layer applies only to a stem
  that is not im2col'd.

### Example: FP32 accumulation, BF16 vector unit, BF16 model

`--accumulation_dtype float32`, `--vector_unit_dtype bfloat16`.

- **GEMM:** inputs per `--activation` and `--weight`, else BF16. It accumulates
  in FP32 on the matrix unit and outputs FP32.
- **Its consumer:** computes in FP32, because it consumes the GEMM's FP32
  output. The BF16 vector unit can't run it, so it runs on the host.
- **K split:** each round's partial is written to the scratchpad in FP32. The
  explicit add is FP32, which the BF16 vector unit can't run, so it runs on the
  host.
- **The rest of the vector ops:** ops downstream of a GEMM's FP32 output stay
  FP32 (until the model casts down) and run on the host; ops on BF16 inputs run
  on the vector unit.
- **An FP32 softmax:** runs on the host.

### Example: FP32 accumulation, FP32 vector unit, FP32 model

`--accumulation_dtype float32`, `--vector_unit_dtype float32`.

- **GEMM:** inputs per `--activation` and `--weight`, else FP32. It accumulates
  in FP32 on the matrix unit and outputs FP32.
- **Its consumer:** computes in the dtype of what it consumes (FP32) and runs on
  the FP32 vector unit.
- **K split:** each round's partial is written to the scratchpad in FP32. The
  explicit add is FP32, so it runs on the FP32 vector unit.
- **The rest of the vector ops:** compute in whatever dtype the model gives them
  (its casts decide: FP32, BF16 or FP16). All run on the FP32 vector unit, since
  BF16 and FP16 compute on FP32 hardware.

### Where the rules live

- Model dtype default: `cli_args.model_dtype`.
- GEMM results typed in the accumulation dtype: `quantization/quantize_pt2e.py`
  `type_gemm_results`.
- The ops that must share a kernel (an integer accumulation and its readers;
  codes the vector unit cannot decode and the GEMM that decodes them):
  `units.fusion_groups`, built before any other merge by
  `codegen/fusion/kernel_fusion.py` `_Grouping.merge_fusion_groups`.
- The unit of each op: `units.unit_of`.
- The vector unit's dtype check, dequantizes and casts included:
  `units._dtype_refusal`.
- 16-bit floats on FP32 hardware: `units.unit_takes`.
- The matrix unit's input dtypes: `units.matrix_unit_takes`,
  `AcceleratorConfig.matrix_input_dtypes` (`hardware_config.py`).
- A K split's add on the vector unit or the host: `plan/matrix.py`
  `MatrixPlanner.drafts`.
- Flash attention's step check: `units.attention_step_refusal`, raised in
  `VoyagerModel.prepare_attention`.
- An MX conv padded to whole blocks: `codegen/transform/padding.py`
  `pad_matrix_op_dimensions`.

## Units

- The units are the systolic array (`MATRIX`), the matrix-vector unit (`MVM`),
  the SpMM unit (`SPMM`) and the vector unit (`VECTOR_UNIT`), constants of
  `units.py`.
- The SpMM unit runs `spmm_csr`; a conv runs on the systolic array.
- A GEMM is one row when `is_fully_connected`: a linear's leading dims fold into
  its rows; a batched matmul's batch dims step one element at a time.
- A grouped or depthwise conv is emitted as a matrix-unit conv, but no unit of
  today's SoC runs it: only the depthwise-conv unit maps it, and that unit is
  not in the SoC (`units.unit_of`).
- The host runs scalar work (an op whose result and tensor operands each hold
  one element), a clone between DRAM buffers, and any op no vector pass computes
  (`units.unit_of`, `units._cpu_reason`).
- Scalar work stays the tensor op it is. The host holds its result in a local
  variable with no buffer (`Backend.cpu_holds_scalars`, set in
  `config.backend`); a vector op reads it as an immediate.
- Flash attention, the outlier quantize and the SpMM each have a planner of
  their own, never a vector pass (`units._OWN_PLANNER_OPS`).

### Sync counters

- The SoC has 32 counters (`units.NUM_COUNTERS`;
  `soc/src/main/scala/Voyager.scala`, `numCounters`).
- Counter 31 is kept for the SoC emitter, which orders the passes inside one op
  on it (`units.INTRA_OP_COUNTER`).
- A kernel needs one counter per DMA stream, one for the vector unit and one
  shared by the matrix-class units; more than 31 has no pass list
  (`VoyagerModel._check_counters`).
- A unit's passes start in dispatch order once their counter waits hold; a unit
  queues at most 16 waits (`units.WAITS_PER_UNIT`).

## The vector pipeline

One fixed pipeline: the input scale, stages 0 to 3, the reducer and the
accumulator. Each stage is on or off, and a value goes through the stages in
this order only (`stages.py` module docstring; RTL `src/Params.h`,
`src/vector_unit/VectorPipeline.h`).

- Stage 3 runs only on the way to the output: a value bound for the reducer or
  the accumulator leaves after stage 2.
- Every vector pass pays 64 launch cycles (`KERNEL_LAUNCH_OVERHEAD`,
  `cost/pricing.py`), a half riding the systolic array included: its pipeline
  still fills before its first store and drains after its last.

### Which stage an op takes

`stages.classify` names each op's rule. `stages.Pipeline.take` puts the op on
the first stage in the table that takes it and lies after every stage already
used. An op with no such stage opens the next pass.

- `x` is the value going down the pipeline; `y` is the op's other operand.
- A constant `y` (a number or a one-element tensor) is an immediate of the
  instruction, never a fetch; a tensor `y` comes through the fetch in the
  stage's row.
- "First op" is the first op that takes a stage: casts and views ahead of it do
  not count.

| Stage | Hardware ops | Tensor `y` | Ops it takes |
|---|---|---|---|
| input scale | multiply the input by one constant | none | `dequantize` with a constant scale, as the pass's first op<br>its nonzero zero point is a subtract at stage 0 or 2: the input scale only multiplies |
| 0 | add, mul, sub, poly, mac | fetch 1 | `add`, `mul`, `x - y`<br>`y - x`: stage 0 only<br>`neg` (`x * -1`), `div` by a constant (`x * (1 / y)`)<br>`dequantize` after the first op: its zero point or its scale |
| 1 | exp, abs, relu | none | `exp`, `abs`, `relu` |
| 2 | add, mul, square, poly, mac | fetch 2 | `add`, `mul`, `x - y`, `neg`, `div` by a constant<br>`x * x`, `pow(x, 2)`: stage 2 only<br>`dequantize` after the first op: its zero point or its scale |
| 3 | mul, div, `quantize_mx`, `quantize_mx_outlier` | fetch 2 | `mul`, `neg`, `div` by a constant<br>`x / y` with a tensor `y`: stage 3 only<br>`dequantize` after the first op: its scale<br>`quantize`, with a constant or a tensor scale<br>`quantize_mx`, with no tensor operand; when its scales group along another axis than the last, it opens a pass that reads a buffer |
| 0 to 2 at once | | none | an activation (`gelu`, `silu`, ...; `stages.ACTIVATION_OPS`): a polynomial over stages 0 to 2; only the input scale may come before it<br>a softmax, log-softmax, layer norm or RMS norm (`stages.EXPANDED_OPS`): opens a pass that reads a buffer, run as several launches (see "Ops the toolchain expands") |
| reducer | sum or max of the last dims | none | `sum`, `mean`, `amax` over the last dims; post-ops in "The reducer and the accumulator" |
| accumulator | sum or max of the other dims | none | `sum`, `mean`, `amax` over the other dims; post-ops in "The reducer and the accumulator" |
| no stage | | | casts, views, `clone`, `expand`<br>a slice, `permute` or constant pad of a kernel input: its DMA load (see Loads)<br>`permute`, `transpose` of a computed value: fetch 0 reads `x` permuted, only ahead of the first op; a permute that moves only dims of size one is a view<br>a `permute` behind a kernel's result: its DMA store (see The store)<br>a slice of a kernel input the kernel also reads whole: fetch 0 reads the window, as the pass's first operand |
| a pass of its own | every stage; reads `x` from a buffer | up to two | `dequantize` with a tensor scale or zero point<br>`y / x`<br>`reciprocal` not right after a reduction<br>a pool |
| host | | | `div` with a rounding mode<br>`min` over dims<br>any op not listed above (`cos`, `where`, `le`, ...)<br>an op rewritten first, such as `amin`, never reaches this rule: see "Ops no unit computes" |

- `mac` is `src0 + immediate * src1`. `poly` is an activation's polynomial.

### Operands, fetches and the store

**Tensor operands beside `x`**

- At most two per pass, and one per op outside a pass of its own.
- Fetch 2 feeds stage 2 or stage 3, not both.
- None at stage 3 behind an activation: the polynomial writes its constant term
  over stage 3's fetched operand.
- None at stage 3 behind a softmax, log-softmax, layer norm or RMS norm.
- None at stage 0 behind a dot product: its weight holds fetch 1.

**Loads**

- **A kernel input's DMA load does the data moves on it.** A chain of permutes,
  slices (a step per dim), constant pads and the views between them lands as
  one tile of the moved value, which a pass reads like any input tile.
  `voyager.async_load` reads a window of the input, viewed with a dim a view
  splits cut in its parts (a step per dim is the window's stride,
  `voyager.subview`), permutes it by `permutation` and pads it by `padding` and
  `value`.
- Not built: a slice of a padded dim, a pad of a sliced dim, a pad that crops,
  pads of two fill values, a pad with a step.
- The load is priced as a plain load of the bytes it moves (decided: owner, the
  DMA is pipelined). Loads alike share one buffer.

**Fetches**

- Fetch 0 carries the pass's input. Only fetch 0 slices or permutes, and only
  one of the two on a read.
- A slice steps along the last dim only by 1.
- A slice of a kernel input the kernel also reads whole is a window of that
  input's tile, which fetch 0 reads.
- Fetch 1 and fetch 2 read a dense block, or repeat whole vectors.
- A pitched window (runs of a row a fixed pitch apart) is fetch 0's alone,
  rows padded to whole vectors (below) excepted:
  fetches 1 and 2 have no slice fields and step their rows by the run, so they
  skip part of a row only when the run is one vector (RTL), and the toolchain
  refuses even that. An op that would move the window off fetch 0 opens a pass
  of its own and reads what the window's pass writes: `gelu(a) * g` over the
  two halves of one GEMM's tile reads `g`'s dequantize, written by a pass that
  streams `g`'s window. A norm, a softmax and a reduction read a pitched
  window through fetch 0 as an elementwise op does; a pool does not.
- Fetch 0 reads each run of a window from its first element, so a run may
  start inside a vector and be other than whole vectors; the lanes past it hold
  the elements behind it (RTL runs). The output writes whole vectors only, so a
  pass reading such a run computes on rows padded to whole vectors: every
  buffer it reads or writes whole holds its rows padded (a loaded tile filled
  by its load, a result stored back cropped), every fetch reads the padded rows
  as dense rows, and the pass must be elementwise on rows of one length. The
  rotary by halves on a 64-wide head reads each 32-element half of the
  projection's tile so, and writes `[.., 32]` results into `[.., 64]` rows. It
  is priced as the whole vectors it walks.
- Fetch 1 and fetch 2 walk an op's result, its dims of 1 dropped, in at most 6
  and 3 dims, and the operand they read in at most 3 (the toolchain's limits).
  An op over them is written with adjacent dims folded where every operand is
  whole or one element along both, only the folds needed, the last dim last:
  `[16, 2, 32, 64]` beside `[32, 64]` on fetch 2 is walked as `[32, 32, 64]`.
  When that op streams fetch 0, its pass writes its result folded alike. An op
  no fold fits does not join the pass; opening one, it has no pass list on that
  tiling.
- A fetch spreads one element over consecutive lanes (a value per row
  broadcast along the last dim, section 2), so an elementwise op reads such an
  expand's source. No fetch repeats a run of elements that is not whole
  vectors. An operand broadcast so is stored first, repeated only as many
  times as make the run whole vectors, the op's dims split to match: `s [32]`
  beside `x [4, 32]` over 64 lanes is stored as `[2, 32]` (128 B) and read
  beside `x` viewed `[2, 2, 32]`; when no split does, the whole broadcast dim
  is stored. The store is a host copy, priced as one; ops reading one value
  repeated alike read one stored repeat. A kernel reading such an expand has
  no pass list. An op reading a whole short row broadcast across rows runs on
  rows padded to whole vectors, where a fetch repeats the broadcast row as a
  whole vector: a tile cutting the stored run, and a group where the op's
  other operand is a window of a value the group computes (a rotary's half of
  the projection's tile, or the router's `sigmoid(gate)[:, :8] + bias`), which
  reads the plain broadcast again, the stored repeat's first copy or the
  repeated value itself when the group holds the repeat. A load fills the
  padded rows from a window of its input, so `gate[:, :8]` reads 8 elements a
  row.

**Permuted reads**

Fetch 0 reads a permuted value in flat or tiled mode. `C` is the build's
`OC_DIMENSION` (`pe_array_size[1]`): the elements of the last dim one fetch
request walks.

- **The permute is the pass's first op**, with no cast ahead of it, on a dense
  buffer. Only stage ops follow it: no reduction, no op the table runs alone, no
  expanded op. A `quantize_mx` whose blocks run along another axis follows it
  too: its scale pass reads the buffer through the same permute.
- **Its dtype is one the build uses**: the vector unit's (`vector_unit_dtype`),
  a matrix input dtype (`matrix_input_dtypes`; a lookup table's by its stored
  indices), or the block scale dtype of an MX quantize in the kernel whose codes
  are of a matrix input dtype (MXFP4's `fp8_e8m0`). Inside a merged kernel, a
  permute of any other dtype refuses the merge; a permute of a kernel input, of
  any dtype, is done by the load.
- **Every dim of the source is at most 2047** (the toolchain's loop limit, the
  same for every build).
- **Dims of 1 are dropped before the permute.** The pass writes the permute as a
  view to the dims longer than 1, the permute of those, and a view back to the
  result tile; the emitter folds both views away.
- **Flat mode** keeps the last dim last, a multiple of `C`, rank at most 6. It
  costs a plain read's.
- **Tiled mode** is exactly a swap of the last two dims, both multiples of `C`,
  rank at most 3. It reads the source in blocks of `C` rows, so its vectors come
  in tile order while fetches 1 and 2 deliver row-major: the pass reads no
  tensor operand beside it unless the source has `C` rows (read from the RTL,
  not simulated).
- **Tiled mode's cost**: it fills a transpose buffer of
  `B = min(vector_lanes, 1024 / C, C)` rows, then drains it. It reads `C` source
  rows of `B` elements, one request each in the scratchpad port beats they take,
  then pushes `B * C / vector_lanes` vectors, one a cycle. On Sphinx (`C` = 64
  lanes, bf16, a 32-byte port) that is 64 reads and 16 drain cycles per 16
  vectors: 5 cycles a vector.
- **A permute fetch 0 cannot read on any tile refuses the merge** (legal
  passes): every tile holds the dims a permute moves whole.

**The store**

- A pass writes one output, densely: a window of a buffer only when the window
  is one contiguous run of it.
- The DMA store writes a tile through any permutation of its block, so a
  permute behind a result costs no pass (fusion README, Stores). It also
  reads a window of the tile (a slice behind the result): one descriptor
  repeats a contiguous run along at most 3 strided dims, each with its own
  source and destination stride (`soc/src/main/scala/VoyagerDMA.scala`).
  When the tiles cut the slice, each tile inside it is stored whole and the
  tile it ends in only up to its end (a padded vocabulary sliced back); a
  slice starting inside a tile is not built.
- A softmax padded to whole vectors is sliced back behind the ops after it
  that compute each element from that element alone (a per-tensor quantize):
  they run on whole vectors, and the store, or the pad of a reader that pads
  the row again, drops the extra columns (`codegen/transform/padding.py`).
- The tile a window is stored from stands in for the result's own tile. In a
  matrix kernel the store trails the compute by a step, so that tile takes
  two slots as an output does: the next step writes one while the store
  reads the other.
- The output controller writes a head split (`[0, 2, 1, 3]` on a 4-D value,
  the head a power of two and a multiple of `C`): a matrix op's pass the
  split behind it, a result or a value a later pass reads (What rides a
  matrix op), and a pass reading a buffer the split of a result the store does
  not take (a stacked linear's part, a slice of its tile), as its first op.
  Another permute is a later pass's permuted read.
- A microscaling quantize blocks exactly `C` elements, one scale per matrix-unit
  output row (`src/vector_unit/VectorPipeline.h`); another block size raises
  `NotImplementedError`.
- A value and its quantized copy are two passes; `quantize_mx`'s codes and
  scales are one op's two results.

### The reducer and the accumulator

**Post-ops** (none takes a tensor operand)

- Behind the reducer, in this order: `sqrt`, `reciprocal`, one constant `mul` or
  `div`.
- `rsqrt` is `sqrt` then `reciprocal`; `mean` is `sum` then a scale.
- The reducer has no add: a constant `add` behind it is a later pass.
- The accumulator has no post-op of its own; its result re-enters the pipeline,
  so a constant `add` or `sub`, then one constant `mul` or `div`, may follow it
  (`stages.Pipeline._place_after_reducer`). It has no square root and no
  reciprocal.
- A row reduction the kernel only divides by is stored as its reciprocal,
  decided as soon as a pass computes it, so a divide placed on another pass
  while that pass is still open is a multiply stage too (`plan/vector.py`
  `Planner._keep_reciprocal`).

**The reduce limit**

- One reduce pass folds at most 1023 vectors (`REDUCE_LIMIT`, `stages.py`; RTL
  `reduce_count` is 10 bits).
- The reducer counts vectors of `reducer_lanes` elements; the accumulator counts
  one vector per reduced element.
- Trailing dims merge into one reduce pass while the row stays within the limit;
  otherwise each group of dims is a pass reading the row values the one before
  wrote.
- A tile's reduced dim over the limit is cut into digits that fit, a view of the
  tile: a row of 65536 at 64 lanes is read as 2 rows of 32768, and a second pass
  folds the 2. A row behind a permuted load, which no tiling cuts, folds so.
- A tiling whose accumulated dims exceed the limit, or whose grid splits a
  reduction one of whose dims needs cutting, is skipped.

**Across tiles**

- A minimum, a variance or a product holds its reduced dims whole in a tile
  (`plan/vector.py` `Planner.hold_reductions_whole`). So does a reduction whose
  result meets a value tiled along a reduced axis, as in an RMS norm's
  `x * rsqrt(mean(x**2))`: a split reduction is finished on its last step only,
  so the earlier steps' tiles would never meet it.
- A reduction the grid splits carries no running value: the reducer and the
  accumulator restart for every value. Each step folds its tile's first group of
  dims and writes the partials to a slot of its own; the last step folds the
  slots (`plan/vector.py`, `_split_reduction`). The slots' buffer is held across
  the steps, so no other value shares it.
- The slots of a reduction to one value per block fold in trailing reduces, more
  than one launch past 1023 reducer vectors. Slots beside kept elements fold in
  the accumulator first: a tiling with more than 1023 rounds of them is skipped.

### How passes form

`Planner.schedule` (`plan/vector.py`) splits a kernel's ops into passes.

- A pass stays open while its result is on the pipeline.
- An op joins the newest open pass that holds its operand and has a stage for
  it, when the value needs no buffer: the op is its only reader and the kernel
  does not return it. An op that fits no open pass starts the next one.
- An op that reads the pipeline's value broadcast, each element at several
  positions (`post[..., 4, 1] * out[..., 1, n]`), joins no pass: each pipeline
  step pops one input vector for one output vector. The value is written and
  the op's pass reads it through a fetch that repeats its vectors. The
  exception is a vector-only pass that reads a buffer as is (no permute, slice
  or reduction) and has so far written nothing and computed only elementwise
  ops with no tensor operand beside the pipeline's value: it runs whole at the
  op's larger tile, its first fetch repeating each element along the broadcast
  dims, and reads no more than the op's own pass would.
- A pass ends when an op reads its result from a buffer, or at once when the
  result needs one.
- A value with several readers takes no buffer when its ops fit the pipeline of
  every reader's pass: each reader's pass computes it again at its head. If one
  reader does not fit, the value is stored once and every reader reads the
  buffer. It is also stored when its pass runs on some steps only, takes its
  operand from another unit, or holds an op the planner added (a round's
  accumulate, a cast, a combine), and when a reader is a cat or reads a slice.
- No pass is a view alone: a relayout goes with the pass that writes its
  operand, or opens its reader's pass. A view that only regroups a value already
  in a buffer (a reshape, a squeeze, a permute of dims of one element) is read
  where the value is kept: each reader, a matrix op included, reads that buffer
  in the view's shape. It holds the same bytes in the same order, and every unit
  reads a dense tile from one base address (RTL
  `src/matrix_unit/InputController.h`, `src/vector_unit/VectorFetch.h`).
- A merge with no pass list is refused.
- A value no fetch or store can read where it is kept makes the merge illegal;
  no pass copies it (`plan/vector.py` `refuse_read_through_copy`).
- A vector pass never writes the tile it reads: an in-place chain alternates
  between the buffer and a staging twin (`Planner.stages_in_place`,
  `plan/vector.py`; `PassPlanner._stage_in_place`,
  `codegen/tiling/pass_planner.py`).
- A matrix pass never writes over the matrix op's operands (`Draft.rereads`):
  each output element reads a whole input row, and the matrix unit fetches its
  input again for each outer step over output channels while the previous step's
  output is written, so in place a later step reads outputs. An op riding the
  pass (a split K's running sum) may write in place: it reads each element
  before the write that lands on it (`MatrixPlanner.drafts`, `plan/matrix.py`;
  RTL `src/matrix_unit/InputController.h`).
- Scalar ops inside a pass are split into passes of their own that the host runs
  (`plan/vector.py` `Planner._split_scalar_work`).

### Ops the toolchain expands

The toolchain runs some ops as several launches, each paying the launch cycles
(`cost/pricing.py` `internal_passes`):

| Op | Launches |
|---|---|
| softmax, log-softmax | max, sum, output (3) |
| layer norm | mean, variance, normalized, output (4) |
| RMS norm | mean square, output (2) |
| `quantize_mx` with scales off the last axis | scale, output (2) |

- The softmax and layer norm mappers recompute `sub` (and `exp`) in their later
  launches instead of storing it.
- A softmax or norm holds its reduced dims whole in a tile.
- A softmax or log-softmax over a dim other than the last, or one no tile holds
  a row of, is rewritten before tiling as `amax`, `sum(exp(x - max))` and the
  normalize, the reductions split across tiles; the log runs on the host. A
  layer norm or RMS norm no tile holds a row of is rewritten the same way, as
  its `mean`s and the normalize
  (`decompositions.split_unfoldable_row_reductions`).
- A `sum`, `mean` or `amax` over one dim that no tiling cuts (a last dim not
  whole lane groups too long to hold whole, or a prime count of rounds or
  vectors over what one pass folds) is rewritten as the same reduction of two
  pieces of the dim, then of the two partials. The first piece is the longest
  run of lanes times a power of two, whose rounds always fold; the rest is
  judged again. Example: a row of 32992 = 1031 x 32 is 32768 + 224.
- The layer norm mapper always multiplies by a weight; a layer norm without one
  is given a weight of ones before tiling, which is exact
  (`decompositions.supply_layer_norm_weights`). The split above judges the norm
  with that weight, and a norm it splits leaves the weight out.

### Ops no unit computes

An op no vector pass computes even alone goes elsewhere, in this order:

1. **Rewritten into vector ops** when `DECOMPOSITIONS` (`decompositions.py`)
   lists it: `rsub`, `addcmul`, `addcdiv`, `lerp` with a scalar weight, a clamp
   at zero, `maximum`, `amin` (as `-amax(-x)`), `var`, `native_layer_norm`, the
   inference batch norms and the group norms.
2. **Read from a constant table** when its producers read only constants and one
   integer of known range, such as a decode step's position
   (`fold_constant_generators`).
3. **Run on the host** otherwise (`OpUnit.cpu_reason` says why). It stays out of
   every group, lives in DRAM and is emitted as `op: "cpu"`. The host prices an
   op at 10 cycles per result element, 100 for a transcendental
   (`cost/pricing.py` `cpu_op_cycles`).

**The rewrites**

- Each follows ATen's own arithmetic in the same order, and applies to
  floating-point values only: integer ops are index arithmetic.
- `maximum` is the one inexact rewrite, `a + relu(b - a)`: it loses `b` beside a
  much larger `a`, and a `-inf` `a` gives NaN.

**Not rewritten, and why**

- Comparisons: the vector unit computes in BF16, exact on integers only up to
  256, so a comparison from subtracts and relus is wrong on positions and
  indices.
- `where`, `masked_fill`, logical ops on a mask: only the MXNF4 build's fetch
  reads a mask (`int1`); the others read no `bool` tensor.
- A clamp at a nonzero bound: a shifted relu rounds the input.
- `hardtanh`'s polynomial turns an infinite input into NaN.

### The widths

| Field | Flag | Default |
|---|---|---|
| `vector_lanes` | `--vector_unit_width` | the array's columns |
| `matrix_vector_lanes` | `--matrix_vector_unit_width` | the array's columns |
| `reducer_lanes` | `--reducer_width` | `vector_lanes` |
| `accumulator_lanes` | `--accumulator_width` | `vector_lanes` |

(`AcceleratorConfig` and its `__post_init__`, `hardware_config.py`)

- `vector_lanes`: elements the pipeline computes per cycle. A tile's last dim is
  whole lane groups; a row statistic is stored one lane group wide.
- `reducer_lanes`: elements of one reducer vector (see "The reduce limit").
- `accumulator_lanes`: channels a pool fetches per request.
- `matrix_vector_lanes`: the chunk the MVM fetches each output's reduction in.
  An MVM GEMV's reduction pads to it (`units.reduction_width`,
  `codegen/transform/padding.py` `pad_matrix_op_dimensions`) and is tiled in
  whole chunks (`MatrixPlanner.grid_limits`, `plan/matrix.py`).

## What rides a matrix op

`MatrixPlanner` (`plan/matrix.py`) plans a kernel around one GEMM, GEMV or conv.
The matrix op's pass is the unit that produces its values; tail ops ride it
through the vector stages the unit leaves free (`MatrixPlanner.producer`).

| Matrix op | Units | Left to the tail |
|---|---|---|
| GEMM, conv | matrix | every stage; fetch 1 and fetch 2 |
| GEMM with outliers | matrix, spmm, vector | stages 1 to 3; fetch 2 only |
| GEMV, quantized | mvm, vector | every stage |
| dot product, no bias | vector | every stage; no tensor at 0 |
| dot product, with bias | vector | stage 3; no tensor operand |

- A tail op that does not fit starts a later vector pass on the output tile.
- A reduction never rides: it is a vector pass of its own in the same kernel.
- Nor does an op that reads the result broadcast along a dim the matrix op
  does not have (How passes form): the matrix pass writes its tile and a
  vector pass reads it repeated along that dim, which no grid axis cuts.
- With nothing riding, the matrix unit writes memory and the vector unit stays
  free. Any op but a renaming view adds the vector unit to the pass
  (`MatrixPlanner._rides`).
- A GEMM with outliers never runs on a one-row tile: the mapper runs it as a
  GEMV, where no SpMM output is added (`MatrixPlanner._unit_pipeline`).

### A head split behind the matrix op

The output controller addresses each beat of `C` outputs from its loop
counters alone, so it can write the matrix pass's value split into heads,
whatever the stages did to it (`transpose_for_scores`,
`src/vector_unit/OutputController.h`). A head split behind the matrix op then
has two homes:

- **The writer**: the split rides the matrix pass and takes no stage
  (`MatrixPlanner.permute_kind`). The tile holds one element of every dim ahead
  of the swapped pair, and a head's rows times the head fit the controller's
  16-bit offset. Behind it ride only ops making one element per element and
  reading no tensor operand: fetches 1 and 2 read an operand in the stream's
  order, not the split one, a reduction's output runs other loops, and a
  microscaling quantize's scales are written unsplit (`stages.Pipeline`). An op
  that cannot ride reads the split tile in a later pass.
- **A vector pass**: the matrix pass writes its value unsplit and fetch 0 reads
  it permuted (Permuted reads).

Neither wins on every tiling: the writer saves a pass but puts the vector unit
on the matrix pass, which a vector pass of the step before could run beside.
Both move the same DRAM bytes, so latency decides: the kernel's model is a
`PassListChoice` (`cost/choice.py`) of two planners, one per home, and the
search prices each tiling under both and keeps the faster.

### Bias and product scale

- The bias is an argument of the matrix op, read on the first K round only.
- On a dot product, or with a product scale, the bias is added at stage 2
  through fetch 2.
- A `linear_mx`'s product scale `alpha` is a one-element multiply at stage 0,
  ahead of the bias; the vector unit then joins the matrix pass
  (`MatrixPlanner.producer`).
- A sparse GEMM's stage 0 adds the sparse correction, so `alpha` is built on
  dense GEMMs only.

### Operands

- A transpose of an operand folds into its load; a repeat folds into its tile
  address. Any data move on a GEMM's activation or weight is its load too
  (Loads), and so is a permute or a pad (of the conv's own padding's fill) on a
  conv's input, whose halo load does them; another move on a conv's input or a
  GEMM's bias, scales or CSR arrays is not built
  (`MatrixPlanner._input_load_moves`). A data move on an input of the prologue
  or of the ops behind or beside the matrix op is that input's load.
- A permute behind the result is its DMA store's.
- Prologue ops are vector passes ahead of the matrix pass, split by the stage
  rule.
- Each chain of ops beside the matrix op is vector passes after the prologue's,
  on the last step along each grid dim its values do not follow; its results are
  stored on those steps only.
- A prologue value the kernel returns is written to its output tile, which the
  matrix pass reads, and stored on the last visit of each tile only.
- A kernel input read with two tile shapes gets one buffer per shape.
- A weight dequantize rides the matrix pass only on an MVM GEMV, on the weight,
  with its scale grouping a block of output features per reduction position
  (`MatrixPlanner._dequantize_rides`). Otherwise it is a vector pass that writes
  the decoded weight tile.
- A riding dequantize whose block is not the vector lanes is logged as a
  warning.
- A GEMM's reduction pads to whole array rows, MX blocks and its unit's
  reduction width; its output features pad to whole array columns
  (`codegen/transform/padding.py` `pad_matrix_op_dimensions`).
- A grouped conv, or a non-MX conv over 3 input channels, is built with no
  mapping: the toolchain tiles it (`VoyagerModel._built_whole`).

### Split K

A tiling that cuts the reduction runs one matrix pass per round, guarded on the
K grid index (`MatrixPlanner.drafts`):

| Round | Steps | Writes |
|---|---|---|
| first | matrix op (with bias), scale | the running sum |
| middle | matrix op, scale, add | the running sum |
| last | matrix op, scale, add, tail | the result |

- "Scale" is a constant `dequantize`, or a renaming view, directly behind the
  matrix op. It runs on every round's partial, ahead of the add.
- The running sum keeps the partial's dtype.
- The add takes a vector stage and a tensor stream. When the matrix pass has
  none left, or the vector unit does not take the dtype, the partial goes to a
  scratch tile and the add is a pass of its own: the vector unit's, else the
  host's.
- The tail rides the last round only. With no tail, the last round's passes
  serve every round after the first.
- An add of an operand to the sum that no stage of the last round is left for
  (the sum's add holds it: an SpMM correction, a vector GEMV) rides round 1
  instead, added to its partial (`plan/matrix.py`, `_adds_on_round_one`).

## Outlier GEMMs

- `quantize_mx_outlier` runs once per row block and K slice
  (`OutlierPlanner.drafts`, `plan/outlier.py`). The ops ahead of it run on a row
  block's first slice into a scratch tile that every slice step reads.
- Its CSR blocks are packed end to end; its builder stores each block at a
  run-time position (`bufferize/quantize_mx_outlier.py`). This is the SpMM
  unit's form, not the op's one CSR of the whole matrix, so a program that
  returns a CSR array raises `NotImplementedError`.
- The consuming GEMM gathers its row tile's blocks on chip before each step
  (`bufferize/sparse_gemm.py`).
- A CSR's row blocks divide its consumer's row tile.
- A CSR is cut once, to the tiles of the first GEMM that consumes it; other
  consumers are pinned to those tiles (`MatrixPlanner.csr_tile`,
  `plan/matrix.py`).
- The SpMM unit drains each column block at no fewer than 9 cycles a row
  (`SPMM_ROW_INPUT_FLOOR`, `cost/gemm.py`); its CSR reads and gathers are
  streams of the array block's phase (`RuntimeCalculator._drain_streams`).
- A tiling must fit the SpMM unit's 32-row weight-scale buffer
  (`SPMM_SCALE_ROWS`, checked in `VoyagerGemm.fit`, `cost/gemm.py`).

## Scratchpad banks and pricing

- A bank serves one beat a cycle to one requester, round robin.
- A requester issues one request a cycle, however many banks its buffer spans.
- A phase costs the largest of its slowest unit's cycles, any stream's beats and
  its busiest bank's beats (`banks.phase_cycles`).
- A read stream loses 8 cycles each time it moves to another bank
  (`BANK_SWITCH_CYCLES`, `cost/pricing.py`).

Where each kernel lists its phases:

| Kernel | Phases |
|---|---|
| GEMM, conv on the array | `RuntimeCalculator.streams` (`cost/gemm.py`) |
| vector pass | one per launch (`vector_pass_phases`, `cost/pricing.py`) |
| GEMV | `gemv_pass_streams` (`cost/pricing.py`) |
| pool | `pool_pass_streams` (`cost/pricing.py`) |
| array pass no mapping tiled | `array_pass_streams` (`cost/pricing.py`) |
| flash attention | one interior step (`interior_phase`, `cost/attention.py`) |

### Bank grouping

One rule for every kernel (`banks.group_buffers`):

- Each buffer starts in a group of its own.
- A group takes its bytes rounded up to whole banks, once per slot of its
  deepest member, as `plan_memory` lays it out.
- A fetch reads a window's runs as whole vectors from each run's first element,
  so a window starting inside a vector reads up to `vector_lanes - 1` elements
  past it (the second half of a 64-wide head's rotary on 64 lanes). Past the
  buffer's last slot such a read lands on the next bytes, and past the
  scratchpad's top it hangs on an SoC with nothing mapped there (SoC RTL). The
  fit counts those bytes (`pricing.window_read_tails`, for the windows of the
  pass list; flash attention's builder windows are not listed): a group takes
  the banks they reach, and without banks they add to the sum. The memory
  planner counts them by the same rule (`node_info.window_read_tail`) and keeps
  every such read below the top.
- Buffers whose slot bytes overflow the banks do not fit.
- A kernel input or output takes two slots, so its copy overlaps the compute
  on the other, or one when its sweep moves a single tile. When the buffers do
  not fit so, the fewest inputs and outputs take one slot instead, each such
  placement priced (`grid.one_slot_placements`): the next tile's load waits for
  the passes reading the current one, and the next tile's writer for the
  current one's store. An output of a kernel whose stores trail its compute
  keeps two slots, since its store follows the next step's writer.
- While the groups need more banks than exist, two merge: of the merges that
  lower the bank count, the one adding the fewest cycles.
- Ties go to fewer banks, then fewer bytes, then buffer order.
- When that order ends above the banks, it runs again with a group joining a
  deeper one only into its spare bytes, then once more by bank count alone.

### Charges beyond one pass

- A vector pass or a riding half running beside a matrix-class pass loses the
  beats on their busiest shared bank beyond their overlap, and so does the
  matrix-class pass (`cost/pricing.py` `beside_lost`). Each lays its buffers in
  the slots its own dispatch names (`dispatch_shares`), so a riding half meets
  the next step's input only when that input's slot shares its banks. A pass's
  own price carries its riding ops' traffic, so a riding half does not meet its
  own pass, and meets another only on buffers it does not stream itself.
- A finished GEMM block's output burst can delay the next block's operand fetch
  on a shared bank (`RuntimeCalculator._tail_stall`).
- The SpMM unit's CSR reads cost the array a cycle each while its input or input
  scales wait on the same bank (`RuntimeCalculator._csr_collision_floor`).

### Prices

- A DMA costs its latency plus its bytes at the DRAM rate
  (`hardware_config.dram_cycles`).
- A GEMV takes its reduction in chunks of the MVM width (`cost/pricing.py`
  `gemv_cycles`).
- A vector pass ending in the reducer writes one value per row; one ending in
  the accumulator writes its result in whole lane groups.
- Each pass's price is stamped on its dispatch for the estimator;
  `cost/step_program.py` times a kernel's program by the estimator's rules.

## Grouping

`fuse_kernels` (`codegen/fusion/kernel_fusion.py`) knows no target. A merge
passes these checks in order: no cycle, membership (`can_fuse`), one iteration
space, a pass list (`select_instructions`), a fit, and the merge rule. Voyager
adds:

| Kernel | Rule | Code |
|---|---|---|
| outlier quantize | never joins a matrix op | `VoyagerModel.can_fuse` |
| outlier quantize | ends its group | `VoyagerModel.can_fuse` |
| softmax or norm | never a matrix op's prologue | `VoyagerModel.can_fuse` |
| conv wider than one tap | takes no prologue | `VoyagerModel.can_fuse` |
| `cat` beside an outlier quantize | not built | `VoyagerModel.select_instructions` |
| expand repeating a run that is not whole vectors | no pass list | `model._check_short_row_repeats` |
| more than 31 counters | no pass list | `VoyagerModel._check_counters` |
| softmax off the last dim + outlier quantize | apart | `OutlierPlanner.__init__` (`plan/outlier.py`) |
| data move on an input of an outlier quantize's kernel | not built | `OutlierPlanner.__init__` (`plan/outlier.py`) |

- A flash attention joins no group; its loads take the moves on its operands
  (fusion README, Layout ops), and it is tiled by the attention search.
- A `cat` in a vector or pool kernel is planned two ways, the faster kept per
  tiling (`PassListChoice`): moved to its results, each piece a buffer of its
  own and the ops behind it run once per piece
  (`codegen/tiling/kernel_graph.py` `split_at_cat`), or joined on chip, its
  pieces loaded into or written to their windows of one buffer.
- Stacked gate and up weights interleave in blocks of one lane group
  (`VoyagerModel.interleave_block`).
- Every REJECTED or NOT BUILT line of the grouping log names its check and why;
  a hardware limit cites its RTL source, a decided rule its README section.

## Open hardware questions

- `toolchain/LayerNorm.h` never adds eps in its variance pass.
