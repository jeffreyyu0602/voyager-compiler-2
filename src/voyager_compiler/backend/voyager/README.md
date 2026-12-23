# The Voyager backend

The Voyager backend tells the shared lowering (`codegen/`) which unit runs
each op, which ops share a dispatch, which kernels share a tile loop and
what each tiling costs.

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
| kernel | the ops that share one tile loop |
| dispatch | one scheduled launch over a tile, possibly using both the matrix and vector units |
| dispatch sequence | the ordered dispatches of a kernel, each guarded by the grid steps on which it runs |
| plan | a tiling, buffer placement and dispatch sequence for one kernel |
| prologue | the ops of a kernel that compute its matrix op's operands |
| tail | the ops of a kernel behind its matrix op |
| beside | the ops of a kernel on its matrix op's input tiles that feed it nothing (fusion README) |
| host | the control CPU (`HOST_UNIT`) |
| dot product | an unquantized GEMV, run on the vector unit |

For example, a matrix multiply and a ReLU can share one dispatch when
the vector unit consumes the matrix result directly. If the ReLU must
read the result from a buffer, it runs in a separate dispatch.

The planner calls a dispatch a pass (`Pass`, `Plan.passes`), as the shared FX
API does (`TileResult.passes`).

## Native planning

The [planner](planner/mod.rs) takes one kernel, a few ops of the
[program](program.rs), and returns its best [plan](plan.rs): the tile, the loop
order, the buffers, the copies between DRAM and the chip, and the passes on the
units. It never calls back into Python and has no fallback there.

Example: one attention output projection of smolvla FP8.
`x [1,15,50,64] -> permute, reshape to [1,50,960] -> linear with 768 features
-> dequantize -> slice 0:720 -> clone`.

| Step | What it does | On the example |
|---|---|---|
| 1. [Rewrite](planner/rewrites.rs) | a short fixed list of rewrites on a private copy, such as storing the pieces of a cat apart | nothing applies |
| 2. [Moves](planner/moves.rs) | a chain of moves behind an input becomes its load; one in front of a result becomes its store | the load of `x` permutes and reshapes, the store takes the slice; the linear and the dequantize are left to compute |
| 3. [Loops](planner/loops.rs) | gives each dim of each value its loop, and each loop what its tile must be a multiple of, or that it stays whole | rows 50, features 768 in multiples of 64, reduction 960 |
| 4. Tiles | lists the tiles that keep those limits | one of them: rows 50, features 128, reduction 960, so 6 steps |
| 5. [Passes](planner/passes.rs) | each op joins the open pass if a [stage](planner/units.rs) is free for it, else it opens the next | one pass: the linear on the array, the dequantize behind it, into a tile `[1,50,128]` |
| 6. [Buffers](planner/buffers.rs) | gives each tile its slots and banks, and drops a tile that does not fit | `x` 1 slot, the weight 2, the result 2; the store writes 128 columns on steps 0 to 4 and the last 80 on step 5 |
| 7. [Price](cost/mod.rs) and [pick](planner/search.rs) | within the tolerance of the fastest plan, the fewest DRAM bytes win | 16,727 cycles, 857,280 bytes |

- Steps 1 to 3 run once per kernel, 5 to 7 once per tile. A tile whose cheap
  lower bound cannot win is not priced.
- A kernel can be planned in up to three ways, for example with a cat stored in
  pieces or built on chip. Every way tries every tile.
- A [matrix op](planner/matrix.rs) adds the array's own loops: the blocks its
  buffers hold at once and the order of its steps
  ([mapping](planner/mapping.rs)). When a loop cuts the reduction, each
  [round](planner/rounds.rs) adds to a partial sum on chip.
- [Flash attention](planner/attention.rs) has a fixed list of passes and
  buffers. Only its tile, the plans of its products and the banks are searched.
- A [sparse kernel](planner/sparse.rs) has a tile list of its own.
- A kernel without a plan gets a refusal: the rule that failed, in words.

### One vector pipeline

A pass goes once through the vector pipeline: an input scale, four stages, then
the output, the reducer or the accumulator. The same table places an op in a
pass of its own or behind a product.

| Chain | Stages behind a product or a loaded input |
|---|---|
| multiply, ReLU | multiply at 0, ReLU at 1 |
| ReLU, add | ReLU at 1, add at 2 |
| ReLU, add of a tensor, multiply by a tensor | the add takes fetch 2; the multiply needs the same fetch and opens another pass |

### Boundary and shared plan

- [The adapter](adapter.py) hands each candidate kernel over as a small program
  and calls `VoyagerBackend.plan(kernel, options)`. The options carry the
  tolerance and, to replay a decision, the one tile to plan.
- The cost model and the loop builder read the same plan, so what both must know
  is decided once: on which steps a copy or a pass runs, how far a store trails
  its pass, and in which order the buffers are allocated.
- The answer holds the winning plan with its cycles and DRAM bytes, and each
  refusal with the number of tiles it was met on.

### After bufferization

The [FX adapter](adapter.py) extracts the bufferized graph once. It passes
regions, operands, tensor views, shared allocations, hardware settings and
output options to `_native.compile_program`. The [entry point](lib.rs)
releases the GIL for the entire native call.

1. [Memory planning](memory.rs) assigns DRAM addresses and scratchpad slots.
   Inputs and weights shared across programs keep their addresses.
2. [Synchronization](sync.rs) inserts counter posts and waits. Transfers
   through shared DRAM views use the overlapping address ranges to decide
   which additional waits are needed.
3. [Code generation](codegen.rs) builds the in-memory Voyager protobuf.
   [The verifier](verify.rs) follows scalar control flow, checks counter
   thresholds and tests overlapping reads and writes. A tensor predicate
   keeps both paths live through the rest of the loop.
4. With `--report`, the [estimator](estimator/mod.rs) schedules that same
   program. It uses the winning dispatch costs and optional measurements
   from `--calib_in`. [Reporting](report/mod.rs) writes the Excel workbook
   and Perfetto trace directly from the schedule.
5. Rust writes `model.txt` and `layers.txt` and returns the serialized model,
   allocation metadata and optional schedule summary.

FX construction, diagnostic graph printing and optional numerical evaluation
remain in Python. Tensor dumps use the materialized FX values. Schedule
verification needs only scalar values and addresses.

### Files

Cargo builds `voyager_compiler._native` from this directory.

```text
backend/voyager/
├── Cargo.toml
├── Cargo.lock
├── build.rs            # Generate Rust bindings from voyager_ir.proto
├── config.py           # Hooks into the shared FX driver
├── adapter.py          # Extract FX inputs and apply the winning plan
├── decompositions.py   # Rewrite FX operations before fusion
├── bufferize/          # Build sparse kernels on FX
├── lib.rs              # PyO3 entry points
├── program.rs          # Ops, values and kernels
├── hardware.rs         # What the build can do: capacities, dtypes, rates
├── plan.rs             # Plan, Buffer, DmaCopy and Pass
├── planner/
│   ├── mod.rs          # Plan one tile of a kernel
│   ├── search.rs       # Try the tiles, price them and pick
│   ├── rewrites.rs     # Put moves where a copy can do them
│   ├── moves.rs        # Turn a chain of moves into one copy
│   ├── loops.rs        # The loops of a kernel and its tiles
│   ├── units.rs        # Which stage runs an op, what a fetch can read
│   ├── passes.rs       # Group the ops of a tile into passes
│   ├── spelling.rs     # Write the passes out on their buffers
│   ├── buffers.rs      # Slots, loads and stores of a tile
│   ├── matrix.rs       # Operands of a product and the ops around it
│   ├── mapping.rs      # The array's own loops
│   ├── rounds.rs       # Partial sums of a cut reduction
│   ├── sparse.rs       # Packed outliers and their products
│   ├── attention.rs    # Flash attention
│   └── answer.rs       # The plan as the adapter takes it
├── cost/
│   ├── mod.rs          # Price a placed plan
│   ├── placement.rs    # Group buffers into banks
│   ├── product.rs      # Requests of a matrix product
│   ├── vector.rs       # Requests of a vector pass
│   ├── bandwidth.rs    # Count SRAM requests and bank switches
│   ├── overlap.rs      # Units that share a bank
│   ├── traffic.rs      # DMA transfers and bytes
│   ├── timing.rs       # The timeline of copies and passes
│   └── attention.rs    # Price flash attention
├── memory.rs           # Assign storage
├── sync.rs             # Insert waits and posts
├── verify.rs           # Verify waits and memory hazards
├── codegen.rs          # Build the Voyager protobuf and layer table
├── estimator/
│   ├── mod.rs          # Replay the bufferized program
│   ├── dispatch.rs     # Compute ideal throughput for reports
│   ├── folding.rs      # Skip verified repetitions of a loop
│   ├── dram.rs         # DMA addresses and optional DRAMSim3 pricing
│   ├── resources.rs    # Track clocks, queues and dependencies
│   └── scalar.rs       # Evaluate scalar control flow
└── report/
    ├── mod.rs          # Summarize kernels and resource usage
    ├── calibration.rs  # Read measured timings and power
    ├── excel.rs        # Write the workbook
    └── perfetto.rs     # Write the event trace
```

The report writer and optional DRAM simulator run after bufferization.
Neither participates in the search.

## Hardware assumptions

The compiler plans and prices the features below as if the hardware had them.
Today's hardware does not; it is to be updated. None of them is a reason to
refuse a plan, pad a tile or charge more for it.

| The compiler assumes | Today's hardware |
|---|---|
| **Broadcast along the last dim.** A vector fetch spreads one element per row over consecutive lanes: a `[rows, 1]` value is read as `[rows, width]`, of any width, with no expanded copy loaded. | A fetch fills the lanes from consecutive elements. |
| **Any number of reduction results.** `amax` over the rows of a `[547, 448]` tile gives 547 results, with no row added. A row itself must still be whole vectors of `reducer_lanes`. | The reducer writes only full vectors of results: at 64 lanes it waits for 29 more rows and stalls. |
| **A dot product of any length.** One pass multiplies and sums a row of any number of vectors, such as 129,280 elements (2,020 vectors of 64). | The reducer counts at most 1,023 vectors; a longer pass never ends. |
| **The vector unit fetches every dtype of `--vector_input_dtype`,** for a permute as for any other op. | An MX build's `VU_INPUT_TYPES` holds by default only the vector and the scale dtype, not the matrix unit's input dtypes (int8, FP4). MXNF4's own list lacks int4 and int6. |
| **The vector unit reads and writes `--accumulation_dtype`,** so every cast between it and `--vector_unit_dtype` runs there. | `VU_INPUT_TYPES` and `OUTPUT_DATATYPES` do not hold it when it is not the vector dtype, such as INT8's int24. |
| **`DTYPE_INDEX_WIDTH=2` on the FP8 64x64 build,** so its vector unit reads E4M3 (index 0), E5M2 (1) and BF16 (2). | The width defaults to 1 bit, which cuts BF16's index to 0 and decodes it as E4M3. |
| **A DMA copy transposes elements of any dtype,** such as the 2-bit KIVI cache or int6 codes. | The DMA's transposers hold 4-, 8- and 16-bit elements (`soc/src/main/scala/VoyagerDMA.scala`). |
| **A conversion to E4M3 saturates** at the largest finite value (240 for `fp8_e4m3_ieee`). | The vector unit's conversion does not saturate, so the chip differs on values out of range. |
| **A grouped or depthwise conv runs on the matrix unit.** | Only the depthwise-conv unit maps it, and the SoC is built without that unit. |

## Hardware notes from the reference compiler

> The remaining sections describe the hardware and the reference compiler
> at `31ee95e`. Paths such as `plan/matrix.py` and `cost/gemm.py` refer to
> that revision. The file list above maps these roles to the current code.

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
- **Vector unit:** can also read and write `--accumulation_dtype`, so every cast
  between the two runs on the vector unit.
- **Vector unit:** `--vector_input_dtype` lists every dtype it can fetch. It
  fetches a value in one of them, casts it to `--vector_unit_dtype`, runs the
  dispatch's ops and writes the result in the output's dtype. So a `permute` of
  int4 codes fetches int4, moves the elements and writes int4 back to the
  scratchpad. A dtype the list lacks cannot be fetched, for a permute or any
  other op. Without the flag, fetches are not checked.
  - The list names the matrix unit's input dtypes (a lookup table's by its
    indices: `int4` for `lut4_to_int6`), an MX scheme's block scale dtype and
    the vector unit's own dtype. The CI lists them for every entry
    (`test/models/voyager.py`), plus what else an entry's model holds: MXNF4's
    FP8 residual and 1-bit mask, a BF16 model on an FP32 vector unit.
- BF16 and FP16 can run on FP32 hardware, not the reverse.

What the compiler assumes beyond today's hardware is listed under
[Hardware assumptions](#hardware-assumptions).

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
  - It is built only when the user selects `--attn_implementation sdpa`, which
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
  one element), a clone between DRAM buffers, and any op no vector dispatch computes
  (`units.unit_of`, `units._cpu_reason`).
- Scalar work stays the tensor op it is. The host holds its result in a local
  variable with no buffer (`Backend.cpu_holds_scalars`, set in
  `config.backend`); a vector op reads it as an immediate.
- Flash attention, the outlier quantize and the SpMM each have a planner of
  their own, never a vector dispatch (`units._OWN_PLANNER_OPS`).

### Sync counters

- The SoC has 32 counters (`units.NUM_COUNTERS`;
  `soc/src/main/scala/Voyager.scala`, `numCounters`).
- Counter 31 is kept for the SoC emitter, which orders the dispatches inside one op
  on it (`units.INTRA_OP_COUNTER`).
- A kernel needs one counter per DMA stream, one for the vector unit and one
  shared by the matrix-class units; more than 31 has no dispatch sequence
  (`VoyagerModel._check_counters`).
- Each unit starts dispatches in order once their counter waits are satisfied.
  It queues at most 16 waits (`units.WAITS_PER_UNIT`).

## The vector pipeline

One fixed pipeline: the input scale, stages 0 to 3, the reducer and the
accumulator. Each stage is on or off, and a value goes through the stages in
this order only (`stages.py` module docstring; RTL `src/Params.h`,
`src/vector_unit/VectorPipeline.h`).

- Stage 3 runs only on the way to the output: a value bound for the reducer or
  the accumulator leaves after stage 2.
- Every vector dispatch pays 64 launch cycles (`KERNEL_LAUNCH_OVERHEAD`,
  `cost/pricing.py`), a half riding the systolic array included: its pipeline
  still fills before its first store and drains after its last.

### Which stage an op takes

`stages.classify` names each op's rule. `stages.Pipeline.take` puts the op on
the first stage in the table that takes it and lies after every stage already
used. An op with no such stage opens the next dispatch.

- `x` is the value going down the pipeline; `y` is the op's other operand.
- A constant `y` (a number or a one-element tensor) is an immediate of the
  instruction, never a fetch; a tensor `y` comes through the fetch in the
  stage's row.
- "First op" is the first op that takes a stage: casts and views ahead of it do
  not count.

| Stage | Hardware ops | Tensor `y` | Ops it takes |
|---|---|---|---|
| input scale | multiply the input by one constant | none | `dequantize` with a constant scale, as the dispatch's first op<br>its nonzero zero point is a subtract at stage 0 or 2: the input scale only multiplies |
| 0 | add, mul, sub, poly, mac | fetch 1 | `add`, `mul`, `x - y`<br>`y - x`: stage 0 only<br>`neg` (`x * -1`), `div` by a constant (`x * (1 / y)`)<br>`dequantize` after the first op: its zero point or its scale |
| 1 | exp, abs, relu | none | `exp`, `abs`, `relu` |
| 2 | add, mul, square, poly, mac | fetch 2 | `add`, `mul`, `x - y`, `neg`, `div` by a constant<br>`x * x`, `pow(x, 2)`: stage 2 only<br>`dequantize` after the first op: its zero point or its scale |
| 3 | mul, div, `quantize_mx`, `quantize_mx_outlier` | fetch 2 | `mul`, `neg`, `div` by a constant<br>`x / y` with a tensor `y`: stage 3 only<br>`dequantize` after the first op: its scale<br>`quantize`, with a constant or a tensor scale<br>`quantize_mx`, with no tensor operand; when its scales group along another axis than the last, it opens a dispatch that reads a buffer |
| 0 to 2 at once | | none | an activation (`gelu`, `silu`, ...; `stages.ACTIVATION_OPS`): a polynomial over stages 0 to 2; only the input scale may come before it<br>a softmax, log-softmax, layer norm or RMS norm (`stages.EXPANDED_OPS`): reads a buffer and expands into several dispatches (see "Ops the toolchain expands") |
| reducer | sum or max of the last dims | none | `sum`, `mean`, `amax` over the last dims; post-ops in "The reducer and the accumulator" |
| accumulator | sum or max of the other dims | none | `sum`, `mean`, `amax` over the other dims; post-ops in "The reducer and the accumulator" |
| no stage | | | casts, views, `clone`, `expand`<br>a slice, `permute` or constant pad of a kernel input: its DMA load (see Loads)<br>`permute`, `transpose` of a computed value: fetch 0 reads `x` permuted, only ahead of the first op; a permute that moves only dims of size one is a view<br>a `permute` behind a kernel's result: its DMA store (see The store)<br>a slice of a kernel input the kernel also reads whole: fetch 0 reads the window, as the dispatch's first operand |
| a dispatch of its own | every stage; reads `x` from a buffer | up to two | `dequantize` with a tensor scale or zero point<br>`y / x`<br>`reciprocal` not right after a reduction<br>a pool |
| host | | | `div` with a rounding mode<br>`min` over dims<br>any op not listed above (`cos`, `where`, `le`, ...)<br>an op rewritten first, such as `amin`, never reaches this rule: see "Ops no unit computes" |

- `mac` is `src0 + immediate * src1`. `poly` is an activation's polynomial.

### Operands, fetches and the store

**Tensor operands beside `x`**

- At most two per dispatch, and one per op outside a dispatch of its own.
- Fetch 2 feeds stage 2 or stage 3, not both.
- None at stage 3 behind an activation: the polynomial writes its constant term
  over stage 3's fetched operand.
- None at stage 3 behind a softmax, log-softmax, layer norm or RMS norm.
- None at stage 0 behind a dot product: its weight holds fetch 1.

**Loads**

- **A kernel input's DMA load does the data moves on it.** A chain of permutes,
  slices (a step per dim), constant pads and the views between them lands as
  one tile of the moved value, which a dispatch reads like any input tile.
  `voyager.async_load` reads a window of the input, viewed with a dim a view
  splits cut in its parts (a step per dim is the window's stride,
  `voyager.subview`), permutes it by `permutation` and pads it by `padding` and
  `value`.
- Not built: a slice of a padded dim, a pad of a sliced dim, a pad that crops,
  pads of two fill values, a pad with a step.
- The load is priced as a plain load of the bytes it moves (decided: owner, the
  DMA is pipelined). Loads alike share one buffer.

**Fetches**

- Fetch 0 carries the dispatch's input. Only fetch 0 slices or permutes, and only
  one of the two on a read.
- A slice steps along the last dim only by 1.
- A slice of a kernel input the kernel also reads whole is a window of that
  input's tile, which fetch 0 reads.
- Fetch 1 and fetch 2 read a dense block, or repeat whole vectors.
- A pitched window (runs of a row a fixed pitch apart) is fetch 0's alone,
  rows padded to whole vectors (below) excepted:
  fetches 1 and 2 have no slice fields and step their rows by the run, so they
  skip part of a row only when the run is one vector (RTL), and the toolchain
  refuses even that. An op that would move the window off fetch 0 opens a dispatch
  of its own and reads what the window's dispatch writes: `gelu(a) * g` over the
  two halves of one GEMM's tile reads `g`'s dequantize, written by a dispatch that
  streams `g`'s window. A norm, a softmax and a reduction read a pitched
  window through fetch 0 as an elementwise op does; a pool does not.
- Fetch 0 reads each run of a window from its first element, so a run may
  start inside a vector and be other than whole vectors; the lanes past it hold
  the elements behind it (RTL runs). The output writes whole vectors only, so a
  dispatch reading such a run computes on rows padded to whole vectors: every
  buffer it reads or writes whole holds its rows padded (a loaded tile filled
  by its load, a result stored back cropped), every fetch reads the padded rows
  as dense rows, and the dispatch must be elementwise on rows of one length. The
  rotary by halves on a 64-wide head reads each 32-element half of the
  projection's tile so, and writes `[.., 32]` results into `[.., 64]` rows. It
  is priced as the whole vectors it walks.
- Fetch 1 and fetch 2 walk an op's result, its dims of 1 dropped, in at most 6
  and 3 dims, and the operand they read in at most 3 (the toolchain's limits).
  An op over them is written with adjacent dims folded where every operand is
  whole or one element along both, only the folds needed, the last dim last:
  `[16, 2, 32, 64]` beside `[32, 64]` on fetch 2 is walked as `[32, 32, 64]`.
  When that op streams fetch 0, its dispatch writes its result folded alike. An op
  no fold fits does not join the dispatch; opening one, it has no dispatch sequence on that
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
  no dispatch sequence. An op reading a whole short row broadcast across rows runs on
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

- **The permute is the dispatch's first op**, with no cast ahead of it, on a dense
  buffer. Only stage ops follow it: no reduction, no op the table runs alone, no
  expanded op. A `quantize_mx` whose blocks run along another axis follows it
  too: its scale dispatch reads the buffer through the same permute.
- **The vector unit fetches its dtype**, as for every other op: the stored dtype
  is in `vector_input_dtypes` or is the accumulation dtype. The unit casts what
  it fetches to `vector_unit_dtype` and writes the output's dtype, so a permute
  of int4 codes reads and writes int4. A build that names no
  `vector_input_dtypes` is not checked. A permute of a kernel input is done by
  the load, in any dtype.
- **Every dim of the source is at most 2047** (the toolchain's loop limit, the
  same for every build).
- **Dims of 1 are dropped before the permute.** The dispatch writes the permute as a
  view to the dims longer than 1, the permute of those, and a view back to the
  result tile; the emitter folds both views away.
- **Flat mode** keeps the last dim last, a multiple of `C`, rank at most 6. It
  costs a plain read's.
- **Tiled mode** is exactly a swap of the last two dims, both multiples of `C`,
  rank at most 3. It reads the source in blocks of `C` rows, so its vectors come
  in tile order while fetches 1 and 2 deliver row-major: the dispatch reads no
  tensor operand beside it unless the source has `C` rows (read from the RTL,
  not simulated).
- **Tiled mode's cost**: it fills a transpose buffer of
  `B = min(vector_lanes, 1024 / C, C)` rows, then drains it. It reads `C` source
  rows of `B` elements, one request each in the scratchpad port beats they take,
  then pushes `B * C / vector_lanes` vectors, one a cycle. On Sphinx (`C` = 64
  lanes, bf16, a 32-byte port) that is 64 reads and 16 drain cycles per 16
  vectors: 5 cycles a vector.
- **A permute fetch 0 cannot read on any tile refuses the merge** (legal
  dispatches): every tile holds the dims a permute moves whole.

**The store**

- A dispatch writes one output, densely: a window of a buffer only when the window
  is one contiguous run of it.
- The DMA store writes a tile through any permutation of its block, so a
  permute behind a result costs no dispatch (fusion README, Stores). It also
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
  the head a power of two and a multiple of `C`): a matrix op's dispatch the
  split behind it, a result or a value a later dispatch reads (What rides a
  matrix op), and a dispatch reading a buffer the split of a result the store does
  not take (a stacked linear's part, a slice of its tile), as its first op.
  Another permute is a later dispatch's permuted read.
- A microscaling quantize blocks exactly `C` elements, one scale per matrix-unit
  output row (`src/vector_unit/VectorPipeline.h`); another block size raises
  `NotImplementedError`.
- A value and its quantized copy are two dispatches; `quantize_mx`'s codes and
  scales are one op's two results.

### The reducer and the accumulator

**Post-ops** (none takes a tensor operand)

- Behind the reducer, in this order: `sqrt`, `reciprocal`, one constant `mul` or
  `div`.
- `rsqrt` is `sqrt` then `reciprocal`; `mean` is `sum` then a scale.
- The reducer has no add: a constant `add` behind it is a later dispatch.
- The accumulator has no post-op of its own; its result re-enters the pipeline,
  so a constant `add` or `sub`, then one constant `mul` or `div`, may follow it
  (`stages.Pipeline._place_after_reducer`). It has no square root and no
  reciprocal.
- A row reduction the kernel only divides by is stored as its reciprocal,
  decided as soon as a dispatch computes it, so a divide placed on another dispatch
  while that dispatch is still open is a multiply stage too (`plan/vector.py`
  `Planner._keep_reciprocal`).

**The reduce limit**

- One reduction dispatch folds at most 1023 vectors (`REDUCE_LIMIT`, `stages.py`; RTL
  `reduce_count` is 10 bits).
- The reducer counts vectors of `reducer_lanes` elements; the accumulator counts
  one vector per reduced element.
- Trailing dims merge into one reduction dispatch while the row stays within the limit;
  otherwise each group of dims is a dispatch reading the row values the one before
  wrote.
- A tile's reduced dim over the limit is cut into digits that fit, a view of the
  tile: a row of 65536 at 64 lanes is read as 2 rows of 32768, and a second dispatch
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

### How dispatches form

`Planner.schedule` (`plan/vector.py`) splits a kernel's ops into dispatches.

- A dispatch stays open while its result is on the pipeline.
- An op joins the newest open dispatch that holds its operand and has a stage for
  it, when the value needs no buffer: the op is its only reader and the kernel
  does not return it. An op that fits no open dispatch starts the next one.
- An op that reads the pipeline's value broadcast, each element at several
  positions (`post[..., 4, 1] * out[..., 1, n]`), joins no dispatch: each pipeline
  step pops one input vector for one output vector. The value is written and
  the op's dispatch reads it through a fetch that repeats its vectors. The
  exception is a vector-only dispatch that reads a buffer as is (no permute, slice
  or reduction) and has so far written nothing and computed only elementwise
  ops with no tensor operand beside the pipeline's value: it runs whole at the
  op's larger tile, its first fetch repeating each element along the broadcast
  dims, and reads no more than the op's own dispatch would.
- A dispatch ends when an op reads its result from a buffer, or at once when the
  result needs one.
- A value with several readers takes no buffer when its ops fit the pipeline of
  every reader's dispatch: each reader's dispatch computes it again at its head. If one
  reader does not fit, the value is stored once and every reader reads the
  buffer. It is also stored when its dispatch runs on some steps only, takes its
  operand from another unit, or holds an op the planner added (a round's
  accumulate, a cast, a combine), and when a reader is a cat or reads a slice.
- No dispatch is a view alone: a relayout goes with the dispatch that writes its
  operand, or opens its reader's dispatch. A view that only regroups a value already
  in a buffer (a reshape, a squeeze, a permute of dims of one element) is read
  where the value is kept: each reader, a matrix op included, reads that buffer
  in the view's shape. It holds the same bytes in the same order, and every unit
  reads a dense tile from one base address (RTL
  `src/matrix_unit/InputController.h`, `src/vector_unit/VectorFetch.h`).
- A merge with no dispatch sequence is refused.
- A value no fetch or store can read where it is kept makes the merge illegal;
  no dispatch copies it (`plan/vector.py` `refuse_read_through_copy`).
- A vector dispatch never writes the tile it reads: an in-place chain alternates
  between the buffer and a staging twin (`Planner.stages_in_place`,
  `plan/vector.py`; `PassPlanner._stage_in_place`,
  `codegen/tiling/pass_planner.py`).
- A matrix dispatch never writes over the matrix op's operands (`Draft.rereads`):
  each output element reads a whole input row, and the matrix unit fetches its
  input again for each outer step over output channels while the previous step's
  output is written, so in place a later step reads outputs. An op riding the
  dispatch (a split K's running sum) may write in place: it reads each element
  before the write that lands on it (`MatrixPlanner.drafts`, `plan/matrix.py`;
  RTL `src/matrix_unit/InputController.h`).
- Scalar ops inside a dispatch are split into dispatches of their own that the host runs
  (`plan/vector.py` `Planner._split_scalar_work`).

### Ops the toolchain expands

The toolchain expands some ops into several dispatches. Each incurs a launch cost
(`cost/pricing.py` `internal_passes`):

| Op | Dispatches |
|---|---|
| softmax, log-softmax | max, sum, output (3) |
| layer norm | mean, variance, normalized, output (4) |
| RMS norm | mean square, output (2) |
| `quantize_mx` with scales off the last axis | scale, output (2) |

- The softmax and layer norm mappers recompute `sub` (and `exp`) in their later
  dispatches instead of storing it.
- A softmax or norm holds its reduced dims whole in a tile.
- A softmax or log-softmax over a dim other than the last, or one no tile holds
  a row of, is rewritten before tiling as `amax`, `sum(exp(x - max))` and the
  normalize, the reductions split across tiles; the log runs on the host. A
  layer norm or RMS norm no tile holds a row of is rewritten the same way, as
  its `mean`s and the normalize
  (`decompositions.split_unfoldable_row_reductions`).
- A `sum`, `mean` or `amax` over one dim that no tiling cuts (a last dim not
  whole lane groups too long to hold whole, or a prime count of rounds or
  vectors over what one dispatch folds) is rewritten as the same reduction of two
  pieces of the dim, then of the two partials. The first piece is the longest
  run of lanes times a power of two, whose rounds always fold; the rest is
  judged again. Example: a row of 32992 = 1031 x 32 is 32768 + 224.
- The layer norm mapper always multiplies by a weight; a layer norm without one
  is given a weight of ones before tiling, which is exact
  (`decompositions.supply_layer_norm_weights`). The split above judges the norm
  with that weight, and a norm it splits leaves the weight out.

### Ops no unit computes

An op no vector dispatch computes even alone goes elsewhere, in this order:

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
The matrix dispatch runs on the unit that produces the matrix result. Tail ops
can share that dispatch when they fit the remaining vector stages
(`MatrixPlanner.producer`).

| Matrix op | Units | Left to the tail |
|---|---|---|
| GEMM, conv | matrix | every stage; fetch 1 and fetch 2 |
| GEMM with outliers | matrix, spmm, vector | stages 1 to 3; fetch 2 only |
| GEMV, quantized | mvm, vector | every stage |
| dot product, no bias | vector | every stage; no tensor at 0 |
| dot product, with bias | vector | stage 3; no tensor operand |

- A tail op that does not fit starts a later vector dispatch on the output tile.
- A reduction never rides: it is a vector dispatch of its own in the same kernel.
- Nor does an op that reads the result broadcast along a dim the matrix op
  does not have (How dispatches form): the matrix dispatch writes its tile and a
  vector dispatch reads it repeated along that dim, which no grid axis cuts.
- With nothing riding, the matrix unit writes memory and the vector unit stays
  free. Any op but a renaming view adds the vector unit to the dispatch
  (`MatrixPlanner._rides`).
- A GEMM with outliers never runs on a one-row tile: the mapper runs it as a
  GEMV, where no SpMM output is added (`MatrixPlanner._unit_pipeline`).

### A head split behind the matrix op

The output controller addresses each beat of `C` outputs from its loop
counters alone, so it can write the matrix dispatch's value split into heads,
whatever the stages did to it (`transpose_for_scores`,
`src/vector_unit/OutputController.h`). A head split behind the matrix op then
has two homes:

- **The writer**: the split rides the matrix dispatch and takes no stage
  (`MatrixPlanner.permute_kind`). The tile holds one element of every dim ahead
  of the swapped pair, and a head's rows times the head fit the controller's
  16-bit offset. Behind it ride only ops making one element per element and
  reading no tensor operand: fetches 1 and 2 read an operand in the stream's
  order, not the split one, a reduction's output runs other loops, and a
  microscaling quantize's scales are written unsplit (`stages.Pipeline`). An op
  that cannot ride reads the split tile in a later dispatch.
- **A vector dispatch**: the matrix dispatch writes its value unsplit and fetch 0 reads
  it permuted (Permuted reads).

Neither wins on every tiling: the writer saves a dispatch but puts the vector unit
on the matrix dispatch, which a vector dispatch of the step before could run beside.
Both move the same DRAM bytes, so latency decides: the kernel's model is a
`PassListChoice` (`cost/choice.py`) of two planners, one per home, and the
search prices each tiling under both and keeps the faster.

### Bias and product scale

- The bias is an argument of the matrix op, read on the first K round only.
- On a dot product, or with a product scale, the bias is added at stage 2
  through fetch 2.
- A `linear_mx`'s product scale `alpha` is a one-element multiply at stage 0,
  ahead of the bias; the vector unit then joins the matrix dispatch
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
- Prologue ops are vector dispatches ahead of the matrix dispatch, split by the stage
  rule.
- Each chain of ops beside the matrix op is vector dispatches after the prologue's,
  on the last step along each grid dim its values do not follow; its results are
  stored on those steps only.
- A prologue value the kernel returns is written to its output tile, which the
  matrix dispatch reads, and stored on the last visit of each tile only.
- A kernel input read with two tile shapes gets one buffer per shape.
- A weight dequantize rides the matrix dispatch only on an MVM GEMV, on the weight,
  with its scale grouping a block of output features per reduction position
  (`MatrixPlanner._dequantize_rides`). Otherwise it is a vector dispatch that writes
  the decoded weight tile.
- A riding dequantize whose block is not the vector lanes is logged as a
  warning.
- A GEMM's reduction pads to whole array rows, MX blocks and its unit's
  reduction width; its output features pad to whole array columns
  (`codegen/transform/padding.py` `pad_matrix_op_dimensions`).
- A grouped conv, or a non-MX conv over 3 input channels, is built with no
  mapping: the toolchain tiles it (`VoyagerModel._built_whole`).

### Split K

A tiling that cuts the reduction runs one matrix dispatch per round, guarded on the
K grid index (`MatrixPlanner.drafts`):

| Round | Steps | Writes |
|---|---|---|
| first | matrix op (with bias), scale | the running sum |
| middle | matrix op, scale, add | the running sum |
| last | matrix op, scale, add, tail | the result |

- "Scale" is a constant `dequantize`, or a renaming view, directly behind the
  matrix op. It runs on every round's partial, ahead of the add.
- The running sum keeps the partial's dtype.
- The add takes a vector stage and a tensor stream. When the matrix dispatch has
  none left, or the vector unit does not take the dtype, the partial goes to a
  scratch tile and the add is a dispatch of its own: the vector unit's, else the
  host's.
- The tail rides the last round only. With no tail, the last round's dispatches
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
| vector dispatch | one per launch (`vector_pass_phases`, `cost/pricing.py`) |
| GEMV | `gemv_pass_streams` (`cost/pricing.py`) |
| pool | `pool_pass_streams` (`cost/pricing.py`) |
| array dispatch no mapping tiled | `array_pass_streams` (`cost/pricing.py`) |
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
  dispatch sequence; flash attention's builder windows are not listed): a group takes
  the banks they reach, and without banks they add to the sum. The memory
  planner counts them by the same rule and keeps every such read below the top.
- Buffers whose slot bytes overflow the banks do not fit.
- A kernel input or output takes two slots, so its copy overlaps the compute
  on the other, or one when its sweep moves a single tile. When the buffers do
  not fit so, the fewest inputs and outputs take one slot instead, each such
  placement priced (`grid.one_slot_placements`): the next tile's load waits for
  the dispatches reading the current one, and the next tile's writer for the
  current one's store. An output of a kernel whose stores trail its compute
  keeps two slots, since its store follows the next step's writer.
- While the groups need more banks than exist, two merge: of the merges that
  lower the bank count, the one adding the fewest cycles.
- Ties go to fewer banks, then fewer bytes, then buffer order.
- When that order ends above the banks, it runs again with a group joining a
  deeper one only into its spare bytes, then once more by bank count alone.

### Costs across dispatches

- When vector and matrix dispatches overlap, both pay for excess beats on
  their busiest shared bank (`cost/pricing.py` `beside_lost`). Each dispatch
  uses its assigned buffer slots (`dispatch_shares`). A vector op riding a
  matrix dispatch competes with the next step's input only when the slots
  share banks. Its own dispatch already accounts for its traffic. Only
  buffers outside its own streams can add contention with another dispatch.
- A finished GEMM block's output burst can delay the next block's operand fetch
  on a shared bank (`RuntimeCalculator._tail_stall`).
- The SpMM unit's CSR reads cost the array a cycle each while its input or input
  scales wait on the same bank (`RuntimeCalculator._csr_collision_floor`).

### Prices

- A DMA costs its latency plus its bytes at the DRAM rate
  (`hardware_config.dram_cycles`).
- A GEMV takes its reduction in chunks of the MVM width (`cost/pricing.py`
  `gemv_cycles`).
- A vector dispatch ending in the reducer writes one value per row; one ending in
  the accumulator writes its result in whole lane groups.
- Each dispatch carries its estimated cost. The reference compiler uses
  `cost/step_program.py` to time the kernel with the estimator's rules.

## Grouping

`fuse_kernels` (`codegen/fusion/kernel_fusion.py`) knows no target. A merge
must satisfy these checks in order: no cycle, membership (`can_fuse`), one iteration
space, a dispatch sequence (`select_instructions`), a fit, and the merge rule. Voyager
adds:

| Kernel | Rule | Code |
|---|---|---|
| outlier quantize | never joins a matrix op | `VoyagerModel.can_fuse` |
| outlier quantize | ends its group | `VoyagerModel.can_fuse` |
| softmax or norm | never a matrix op's prologue | `VoyagerModel.can_fuse` |
| conv wider than one tap | takes no prologue | `VoyagerModel.can_fuse` |
| `cat` beside an outlier quantize | not built | `VoyagerModel.select_instructions` |
| expand repeating a run that is not whole vectors | no dispatch sequence | `model._check_short_row_repeats` |
| more than 31 counters | no dispatch sequence | `VoyagerModel._check_counters` |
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

- `toolchain/LayerNorm.h` never adds eps in its variance dispatch.
