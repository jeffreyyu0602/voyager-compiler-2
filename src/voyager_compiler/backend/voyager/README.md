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
[program](program.rs), and returns its best [plan](../../codegen/plan.rs): the
tile, the loop order, the buffers, the copies between DRAM and the chip, and the
passes on the units. It never calls back into Python and has no fallback there.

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
| 6. [Buffers](planner/buffers.rs) | gives each tile a buffer with its loads and stores, then [slots](planner/search.rs) and [banks](cost/placement.rs); a tile that does not fit is dropped | `x` 1 slot, the weight 2, the result 2; the store writes 128 columns on steps 0 to 4 and the last 80 on step 5 |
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

### After fusion

[`emit`](emit.py) reads the grouped graph into the compiler's IR
([`codegen/ir/`](../../codegen/ir/README.md)): operations with PyTorch's schemas,
in regions, as MLIR has them. Every step below takes one module of it and gives
the next. Their texts are written beside the outputs: `fused.txt`,
`bufferized.txt` and `synchronized.txt`.

1. **Import.** A kernel becomes a `voyager.kernel`, whose region has its ops.
   The planner has planned a rewritten copy of the kernel, which takes their
   place there ([`planned_region.rs`](planned_region.rs)).
2. **[Bufferization](../../codegen/bufferize/mod.rs)** turns every kernel into
   the loop nest its plan asks for: buffers, copies and dispatches. Each other
   tensor gets a place too, its own or a part of another one's, so a view is an
   address and no copy. How the array loops over a tile is
   [Voyager's part](buffers.rs) of it.
3. **[Synchronization](synchronize.rs)** adds the [counters](#sync-counters) and
   the waits. Two copies of a kernel can meet in DRAM, for example in a cache
   that is read and written: the module is run without its tensors to find them.
   [A check](waits.rs) runs the result the same way. It refuses a program in
   which an access does not wait for what it needs.
4. **[Memory planning](addresses.rs)** gives each buffer its place in DRAM and
   in the scratchpad. Inputs and weights shared across programs keep theirs.
5. **[Emission](emit.rs)** writes the module as `model.txt`, and
   [`layers.txt`](layers.rs).
6. With `--report`, the [estimator](estimate/mod.rs) follows the same module on
   the prices of the plans. [Reports](report/mod.rs) are the workbook and the
   Perfetto trace.

**Numerics.** A module runs on tensors after every step: for `--debug`, for a
call of the compiled model and for the tensor dumps.
[Rust](../../codegen/ir/interpret.rs) walks the loops and copies the tiles, and
[PyTorch](../../codegen/ir/interpreter.py) computes the ops. `--debug` runs each
kernel alone on its reference operands, then the whole program.

### Files

Cargo builds `voyager_compiler._native` from `src/voyager_compiler/`.

```text
backend/voyager/
├── config.py           # Hooks into the shared FX driver
├── adapter.py          # Hand kernels to the planner, and its plans back
├── emit.py             # Compile a grouped graph
├── decompositions.py   # Rewrite FX operations before fusion
├── mod.rs              # What Python calls
├── program.rs          # A kernel as the planner reads it
├── hardware.rs         # What the build can do: capacities, dtypes, rates
├── clock.rs            # When each unit is free: the rules of time
├── refusal.rs          # Why a kernel or a tile has no plan
├── planner/
│   ├── mod.rs          # Plan one tile of a kernel
│   ├── search.rs       # Try the tiles and slots, price them and pick
│   ├── rewrites.rs     # Put moves where a copy can do them
│   ├── moves.rs        # Turn a chain of moves into one copy
│   ├── loops.rs        # The loops of a kernel and its tiles
│   ├── units.rs        # Which stage runs an op, what a fetch can read
│   ├── passes.rs       # Group the ops of a tile into passes
│   ├── spelling.rs     # Write the passes out on their buffers
│   ├── buffers.rs      # The buffers of a tile, their loads and stores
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
│   ├── timing.rs       # Time the steps of a plan
│   ├── waits.rs        # How many waits a pass gets
│   └── attention.rs    # Price flash attention
├── planned_region.rs   # Put a kernel into the IR as its plan has it
├── buffers.rs          # The units and the array's loops of a nest
├── accesses.rs         # What an operation touches on chip, and on which unit
├── copies.rs           # What a copy moves in DRAM
├── synchronize.rs      # Add counters and waits
├── waits.rs            # Check that all work waits for what it needs
├── addresses.rs        # Where each buffer lies
├── emit.rs             # Write a module as protobuf messages
├── protobuf.rs         # The messages and their text
├── layers.rs           # Which messages each kernel became
├── estimate/
│   ├── mod.rs          # Follow a module on the prices of its plans
│   ├── folding.rs      # Walk repeated steps of a loop once
│   ├── dispatch.rs     # What the reports say of a dispatch
│   ├── dram.rs         # Price a copy by DRAMSim3
│   ├── resources.rs    # When each counter was raised, and the events
│   ├── recording.rs    # Read and write the times of a kernel
│   └── replay.rs       # Walk a kernel on its recorded times
└── report/
    ├── mod.rs          # Summarize kernels and resource usage
    ├── measurements.rs # Read the measured steady state and power
    ├── compare.rs      # A walk on recorded times beside the own one
    ├── excel.rs        # Write the workbook
    └── perfetto.rs     # Write the event trace
codegen/                # The Rust that every backend shares
├── plan.rs             # Plan, Buffer, DmaCopy and Pass
├── ir/                 # The IR: its ops, checker, text, import and interpreter
├── bufferize/          # The loop nests, and where each tensor lies
├── simplify.rs         # Compute what loops carry from their steps
└── memory.rs           # Pack buffers that live at different times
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
| **Every loop counter has 16 bits,** so a loop takes up to 65,535 steps, such as a permuted tile of 4,096 rows. | Older RTLs count the loops of a vector fetch with 11 bits: at most 2,047 steps. |
| **One pass of the reducer or the accumulator folds up to 65,535 vectors.** | Their counter, `reduce_count`, has 10 bits: at most 1,023 vectors. |
| **The vector unit fetches every dtype of `--vector_input_dtype`,** for a permute as for any other op. | An MX build's `VU_INPUT_TYPES` holds by default only the vector and the scale dtype, not the matrix unit's input dtypes (int8, FP4). MXNF4's own list lacks int4 and int6. |
| **The vector unit reads and writes `--accumulation_dtype`,** so every cast between it and `--vector_unit_dtype` runs there. | `VU_INPUT_TYPES` and `OUTPUT_DATATYPES` do not hold it when it is not the vector dtype, such as INT8's int24. |
| **`DTYPE_INDEX_WIDTH=2` on the FP8 64x64 build,** so its vector unit reads E4M3 (index 0), E5M2 (1) and BF16 (2). | The width defaults to 1 bit, which cuts BF16's index to 0 and decodes it as E4M3. |
| **A DMA copy transposes elements of any dtype,** such as the 2-bit KIVI cache or int6 codes. | The DMA's transposers hold 4-, 8- and 16-bit elements (`soc/src/main/scala/VoyagerDMA.scala`). |
| **A load pads with any value,** such as `-inf` for a max pool. | The DMA's fill writes only zeros (`soc/src/main/scala/VoyagerDMA.scala`), and the toolchain refuses any other value. |
| **A conversion to E4M3 saturates** at the largest finite value (240 for `fp8_e4m3_ieee`). | The vector unit's conversion does not saturate, so the chip differs on values out of range. |
| **A grouped or depthwise conv runs on the matrix unit.** | Only the depthwise-conv unit maps it, and the SoC is built without that unit. |

## Units

| Unit | What it runs |
|---|---|
| systolic array | a conv, or a GEMM of more than one row |
| matrix-vector unit | a quantized GEMM of one row (a GEMV) |
| SpMM unit | the sparse half of a GEMM with outliers, beside the array |
| vector unit | elementwise ops, reductions, softmaxes, norms and pools; a float GEMV, as dot products |
| host | everything else |

### Dtypes

- **The hardware never decides a model's dtypes.** Each op computes in the dtype
  PyTorch gives it. The model dtype defaults to `--vector_unit_dtype`;
  quantization and the model's own casts can mix others in.
- **A GEMM** reads its activation in `--activation` and its weight in
  `--weight`, and sums in `--accumulation_dtype`.
- **An integer sum never reaches memory.** INT8's int24 result is dequantized in
  the pass that makes it, in every round of a split K too.
- **The vector unit** computes in `--vector_unit_dtype` and fetches the dtypes
  of `--vector_input_dtype` and `--accumulation_dtype`. Without the first list,
  fetches are not checked.
- **16-bit floats compute on FP32 hardware,** not the reverse.
- **Any combination of flags compiles,** also one no build has yet.

### Placement

An op runs on its unit if the unit takes its dtypes, else on the host.

- **GEMM.** The matrix units take the dtypes of `--matrix_input_dtype`. A float
  GEMM they do not take runs on the vector unit, one row at a time, if that
  takes the dtype. A conv or a quantized GEMM they do not take runs on the host.
- **Behind a GEMM.** Its consumer computes in the accumulation dtype. With FP32
  sums and a BF16 vector unit, a ReLU on the result is an FP32 op and runs on
  the host, unless the model casts first. An FP32 vector unit runs it.
- **Dequantize on the output side.** On the vector unit only from the
  accumulation dtype to the vector dtype.
- **Dequantize on the input side.** The vector unit decodes the codes it can
  fetch. Other codes are decoded by the GEMM that reads them, so both must share
  a kernel. If no GEMM reads them, the host decodes them. Example: the
  matrix-vector unit decodes the 2-bit KIVI cache in decode.
- **Scalar work.** An op whose operands and result all hold one element runs on
  the host, which keeps the result in a local variable. A vector op reads it as
  a constant.
- **Convs.** An MX conv is padded to whole MX blocks and tiled like any other.
  The quantization scheme is never changed to make a conv fit. With
  `--conv2d_im2col` a stem is an ordinary GEMM.
- **Convs the array cannot run** run on the host, and the compile warns:
  - The array has one stride for both sides of a window, no dilation, and cannot
    step a 1xN window. So: a dilated conv, one of two strides, a 1xN or Nx1 conv
    of a stride above 1.
  - An image conv the toolchain has no layout for, such as a 7x7 window with
    another padding than 3, a 16x16 one off its own patches, a width that is no
    multiple of the pixels in a packed row, or features not in blocks of 32.

### Sync counters

- The SoC has 32 counters. One is kept for the passes inside a single op, so a
  kernel may use 31.
- A kernel needs one per unit, per result and per input of its matrix op. Every
  other input needs one for the ops that read it whole, and one more for each op
  that slices or moves it.
- A kernel that needs more has no plan: 31 adds over 32 inputs take two kernels.
- A unit starts its passes in order, each once its waits are met. It can queue
  16 waits.
- **One wait for each counter.** Each unit of a pass waits once for each counter
  that is raised by work on a buffer it touches, if one of the two writes that
  buffer: work ahead of the pass, or anywhere in the same loop. A counter only
  rises, so of two numbers of one counter the larger is enough.
- Sync makes these waits, and the price counts them by the same rule before
  there is a program. So a pass keeps a wait that is always met, such as one for
  a slot that no step uses twice.

## Loops and tiles

Every dim of every value follows a loop of the kernel (fusion README,
[One loop per kernel](../../codegen/fusion/README.md)). A tile gives each loop a
size; the loops step over what is left.

- **Sizes tried:** the divisors of the loop's length that are a multiple of what
  the ops need, largest first. A last dim needs whole vectors, a GEMM's features
  and reduction whole arrays, a quantize whole MX blocks.
- **Vector kernels** keep whole each dim an op needs whole (a softmax's row, a
  dim that is joined, sliced or permuted) and every dim behind it. Without such
  a dim, a kernel with a reduction may cut every dim. Any other kernel first
  tries tiles with a whole last dim, and cuts it only if none has a plan.
- **Pools.** A max pool cuts every dim, an adaptive pool its batch and channels,
  an average pool none.
- **Matrix kernels** cut rows, features and the reduction (a conv: rows,
  columns, features and channels), and step a batch one element at a time. On
  the array every order of the loops is tried with the reduction innermost, so
  partial sums stay on chip. A tile of one row is refused there: it would not
  run on the array.

Example: `[50, 960] x [960, 768]` on a 64x64 array. Rows can be 2, 5, 10, 25 or
50, features and reduction multiples of 64. The tile of 50 rows, 128 features
and the whole reduction wins. It takes 6 steps, one per 128 features.

## The vector pipeline

A value goes through a fixed pipeline: the input scale, stages 0 to 3, then the
output. A value bound for the reducer or the accumulator leaves after stage 2,
and only its result can return to stage 0. Each stage is on or off, and the
order never changes.

### Which stage an op takes

An op takes the first stage of its row that is free and behind every stage
already used. If there is none, it opens the next pass.

- `x` is the value on the pipeline, `y` the other operand.
- A constant `y` is part of the instruction. A tensor `y` needs the fetch of its
  stage.

| Stage | Ops | Tensor `y` |
|---|---|---|
| input scale | `x * constant`, `-x`, `x / constant` or the scale of a `dequantize`, as the first op | none |
| 0 | `x + y`, `x - y`, `x * y`, `-x`, `x / constant`, `dequantize`<br>`y - x`: here, or, where an input `y` ends the kernel, as `x - y` at 2 and a sign at 3 | fetch 1 |
| 1 | `exp`, `abs`, `relu` | none |
| 2 | `x + y`, `x - y`, `x * y`, `-x`, `x / constant`, `dequantize`<br>`x * x`: only here | fetch 2 |
| 3 | `x * y`, `-x`, `x / constant`, `dequantize`, `quantize`, `quantize_mx`<br>`x / y` by a tensor: only here | fetch 2 |
| 0 to 2 at once | an activation (`gelu`, `silu`, `tanh`, ...), a polynomial over three stages | none |
| reducer | `sum`, `mean`, `amax` over the last dims | none |
| accumulator | `sum`, `mean`, `amax` over dims ahead of the last | none |
| none needed | casts and views | |
| a pass of its own, reading a buffer | softmax, layer norm, RMS norm, pool, `y / x`, `1 / x`, `dequantize` with a tensor scale or zero point | |
| host | a division that rounds, `min` over dims, any op not listed | |

- **Zero points.** A `dequantize` with a constant zero point takes two stages:
  the subtract at 0 or 2, the scale at 2 or 3. A `quantize` with one scales at
  stage 0 or with the input scale and adds the zero point at stage 2, since
  stage 3 only multiplies.
- **Scale and add in one stage.** An add or subtract of a scaled tensor,
  `x - dequantize(r)`, is one multiply-add at stage 0 or 2.
- **`quantize_mx`** makes one scale per block, which has as many elements as the
  array has columns. If the blocks do not run along the last dim, it must open
  its pass.
- **Behind a softmax or a norm** only a quantize without a tensor operand fits.
- **An activation** takes the input scale ahead of it, and behind it a constant
  multiply or divide or a quantize at stage 3, or a reduction.
- **A pool** takes a ReLU ahead of it, or an `exp` for a maximum: they keep the
  fill around its windows as it is.

### Operands, fetches and the store

**The main fetch (fetch 0)** streams the pass's input.

- Only this fetch permutes, and it reads any window of a tile, permuted or not.
- A slice along the last dim has step 1.
- Behind a swap, a window of columns needs one 8-bit stride from the last block
  of a row to the next row.
- It can read a window whose rows lie apart in the tile, such as half of each
  row, if the rows start a whole number of vectors apart. A pool cannot read
  such a window.

**The side fetches (1 and 2)** each bring at most one tensor per pass, and an op
takes at most one.

- They repeat whole vectors, or spread one element per row over the row.
- They have no slice, but their one 8-bit stride skips the gaps of a window
  whose rows are one vector, at most 255 elements apart: `k[:, :64] * k[:, 64:]`
  over rows of 128 is one pass.
- They walk the result in at most 6 dims (fetch 1) or 3 (fetch 2), and their own
  operand in at most 3. Neighbouring dims are taken as one where that helps:
  `[16, 2, 32, 64] + [32, 64]` on fetch 2 is walked as `[32, 32, 64]`.

**Short rows.** Rows that are not whole vectors run padded to whole vectors, if
the pass is elementwise and all its rows have one length. The load fills the
padding and the store leaves it out.

- Example at 64 lanes: a rotary embedding reads each 32-element half of a head
  as a row of 64.
- A short row that repeats *inside* a vector cannot be fetched. For `s [32]`
  beside `x [4, 32]` the host stores `s` twice, as `[2, 32]`, and `x` is seen as
  `[2, 2, 32]`.

**Permuted reads.** `C` is the number of array columns. Dims of one element are
dropped first, and each dim left has at most 65,535 elements, what a 16-bit loop
counter holds (Hardware assumptions).

| Mode | Order | Sizes | Cost |
|---|---|---|---|
| flat | the last dim stays last | last dim a multiple of `C`, at most 6 dims | that of a plain read |
| tiled | the last two dims swap | at most 3 dims; the first a multiple of `C`, the second too, or whole strips of the transpose buffer: 16, 32, 48, 144 or 160 at `C` = 64 | fills, then drains a transpose buffer |

- A permute comes first in its pass. No softmax, norm or pool can follow it
  there. A reduction and `1 / x` follow a flat one only.
- Tiled vectors arrive block by block. The side fetches follow on a tensor `y`
  of the swapped shape, or on one that repeats whole rows of it.
- The transpose buffer holds `min(lanes, 1024 / C, C)` rows. With `C` = 64
  lanes that is 16: 64 reads and 16 drain cycles for 16 vectors, so 5 cycles a
  vector.
- Every tile holds the permuted dims whole, unless a reduction folds what is
  permuted. If no tile can be read, the ops are not merged.

**Loads.** The moves on a kernel's input cost no pass: its DMA load does them.

- One load can view the input, take a window with steps, permute, repeat and
  pad. It is priced as a plain copy of the bytes it moves.
- Not built: a slice of a padded or repeated dim, a pad of a sliced dim, two
  fill values, a pad together with a step.
- Loads that do the same share one buffer. A slice of an input that the kernel
  also reads whole is a window of that tile, which the main fetch reads.

**Stores.** The moves behind a result are its DMA store's.

- A store can permute the tile, or take one slice of step 1 from it. The last
  tile of a slice is stored only up to the slice's end.
- Not built: a slice that starts inside a tile, or a result stored from an
  input's own tile.
- The pass itself writes one dense output. Its output writer can also split
  heads, `[.., R, H, D]` into `[.., H, R, D]`, if `D` is a power of two and a
  multiple of `C`, and `R * D` and `H * D` are at most 65,536.
- The writer counts from row to row with 16 bits: a matrix op's tile of several
  rows has at most 65,535 features, unless it splits heads.

### The reducer and the accumulator

**What can follow in the same pass**

- Behind the reducer, in this order: `sqrt`, `1 / x`, one constant multiply or
  divide. `rsqrt` is the first two. An add opens the next pass.
- Behind the accumulator: constant adds, then one constant multiply or divide.
- `mean` is a sum and a scale, and what is listed above can still follow it.
- **A second trip.** Other elementwise ops can follow in the same pass too: the
  result returns to stage 0, with every stage free and the fetches the first
  trip leaves. The results are whole vectors, and each drains the pipeline once,
  about 32 cycles. The search prices this beside a pass of its own:
  `sum(x, -1) + w` is one pass over 64 rows and two over many.
- A row result the kernel only divides by is stored as its reciprocal, so the
  divides become multiplies, which more stages can do. `x / amax(abs(x))` is
  two passes: `abs`, `amax`, `1 / x`; then the multiply.

**How much one pass folds**

- At most 65,535 vectors (Hardware assumptions): of `reducer_lanes` elements in
  the reducer, one per reduced element in the accumulator.
- A longer row is folded in several passes: it is read as shorter rows, whose
  results a second pass folds.

**Whole rows.** The reducer, a softmax and a norm fold whole vectors, the
accumulator folds vector on vector, and a block quantize makes one scale per
vector. A row that ended inside a vector would be mixed with what lies behind
it, so it is refused, and `transform` pads such rows of the model, also in the
branches of a `cond` (`codegen/transform/padding.py`).

- A sum gets zeros. A maximum gets `-inf`, or zeros if no value is negative. A
  mean becomes the sum times one over the row's length.
- An RMS norm takes the padding into its weight and its eps. A layer norm
  becomes the RMS norm of the centered row. A block quantize gets zeros, and its
  codes are cropped back.
- Rows shorter than a vector are not padded if the batch ahead of them holds
  whole vectors: they lie side by side. `(v[..., None] * b).sum(-2)` over 512
  matrices of 5 x 5 loads `b` as `[5, 5, 512]`, and the accumulator adds 5
  vectors for each column. The elementwise ops, views and reductions next to the
  reduction turn with it; if one that computes cannot, all are padded.
- Several last dims of a loaded value fold as one row: the mean over 14 x 14
  pixels takes four vectors a channel, not 14.
- The pad of a reduction or a norm moves above the elementwise ops that keep it,
  other pads and the views that keep the rows, into the loads: `(a * b).sum(-1)`
  over rows of 96 loads `a` and `b` in rows of 128. What cannot keep it, or the
  CPU computes, is stored, and loaded padded. An op that reads the same cast
  dense keeps its own.
- The pad of a block quantize stays right ahead of it, so the ops that compute
  the row share a kernel, which stores it.
- An op that reads these rows alone, or one value per row with them, reads the
  front of the padded rows, so `x / amax(x)` loads `x` once. A tensor that
  another op still needs dense is loaded twice, as `v` in
  `(a * v[..., None]).sum(-2) + v` over rows of 2.

**A kept dim between the folded ones.** Neither unit folds around it. The tile
is read permuted, by its load or by the fetch of the pass that folds it:
`sum(x [4, 64, 64], [0, 2])` folds `[64, 4, 64]`. Each step folds its own part.

**Across tiles.** Both units start again for every value, so a sum over several
tiles goes through a table on chip:

1. Each step folds its tile and writes the part into a slot of the table. Each
   row of a slot starts a vector.
2. The last step folds the slots.

Example: `(x * y).sum(0)` over `[4096, 1024]` runs 16 steps, 8 along the rows
and 2 along the columns:

| Pass | Runs | Ops |
|---|---|---|
| 1 | on every step | multiply, sum |
| 2 | on the last of the 8 row steps | sum |

- The table lives through all steps and shares its tile with nothing.
- A minimum, a product and a variance keep their dims whole. So does a reduction
  whose result meets the values it came from, as in `x / amax(abs(x))`: a table
  is only folded on the last step, when the earlier tiles are gone.

### How passes form

Ops are taken in order. An op joins the newest open pass that holds its operand
and has a stage for it. Otherwise the operand goes to a tile on chip and the op
opens the next pass.

| Kernel | Passes | Why |
|---|---|---|
| `relu(0.5 * x + y) * z` | multiply, add; then ReLU, multiply | the add takes stage 2, ReLU needs stage 1 |
| `(relu(x) + y) * z` | ReLU, add; then multiply | both need fetch 2 |
| `softmax(0.5 * x + m)` | multiply, add; then softmax | a softmax reads a buffer |

- **Several readers.** `t = a * b` read by `t * c` and `t.sum(-1)` is computed
  again at the head of each reader's pass, if it fits all of them. Otherwise it
  is stored once. It is also stored when it comes from a matrix op or a split
  reduction, when it exists on some steps only, or when a reader joins or slices
  it.
- **A reader that repeats the value** reads it from a tile, since the pipeline
  gives one vector for each it takes. The exception is a pass of elementwise ops
  on a plain tile without tensor operands: its main fetch repeats the elements
  instead.
- **Views** need no pass. Every reader reads the tile in the view's shape.
- **Joining on chip.** Each piece of a cat is written into its place in one
  tile, or loaded there. A pass writes whole vectors, so a piece it writes ahead
  of another is whole vectors.
- **Reading and writing one tile.** Where a pass would overwrite the tile it
  reads, the older value moves to a second tile. The kernel is also priced
  without that second tile. A matrix op never overwrites its operands: it reads
  them again for every block of features.
- **Scalar steps** become passes of their own on the host.

### Ops the toolchain expands

These are one op of a pass, and several launches on the vector unit:

| Op | Launches |
|---|---|
| softmax, log-softmax | 3: max, sum, output |
| layer norm | 4: mean, variance, normalized, output |
| RMS norm | 2: mean square, output |
| `quantize_mx`, blocks not along the last dim | 2: scale, output |

- A tile holds a softmax's or norm's row whole. Along another dim, or for a row
  that fits no tile, the op is first rewritten into reductions and a normalize,
  which can be split.
- A softmax that fits is rewritten too in two cases:
  - The scratchpad has no room for two results. The op claims its result for all
    three launches, so each step would wait for the store of the last one.
  - A microscaling GEMM takes the result in pieces. The normalize then joins
    that GEMM's kernel, and the result is never stored.
- A `sum`, `mean` or `amax` that no tile can cut is rewritten as two pieces:
  65,984 elements in a 64 KiB scratchpad are 65,536 and 448.
- A layer norm without a weight gets one of ones, since the toolchain always
  multiplies by it.

### Ops no unit computes

They are handled in this order:

1. **Rewritten** into ops of the stage table: `rsub`, whole powers, `addcmul`,
   `addcdiv`, `lerp` with a scalar weight, a clamp at zero, `maximum`, `amin`
   (as `-amax(-x)`), `var`, and layer, group and inference batch norms.
2. **Read from a constant table,** if they depend only on constants and one
   integer of known range, such as the position of a decode step.
3. **Run on the host,** in no kernel.

- Each rewrite does PyTorch's own arithmetic in the same order, with two
  exceptions. A power above 3 multiplies step by step, so it rounds more often.
  `maximum` is `a + relu(b - a)`, which rounds `b` away beside a much larger `a`
  and gives NaN for `a = -inf`.
- **Not rewritten:** comparisons (BF16 is exact on integers only up to 256),
  `where` and logical ops on masks (most builds fetch no mask), a clamp at
  another bound (it would round the input) and `hardtanh` (an infinite input
  would give NaN).

### The widths

| Width | Flag | Default | Meaning |
|---|---|---|---|
| `vector_lanes` | `--vector_unit_width` | the array's columns | elements the pipeline takes per cycle |
| `matrix_vector_lanes` | `--matrix_vector_unit_width` | the array's columns | elements of the reduction a GEMV takes at once; a GEMV's reduction is padded and cut in whole multiples |
| `reducer_lanes` | `--reducer_width` | `vector_lanes` | elements of one reducer vector |
| `accumulator_lanes` | `--accumulator_width` | `vector_lanes` | channels a pool fetches per request |

## What rides a matrix op

Ops behind a matrix op ride its pass as long as the vector unit has stages left
for them. The first that does not fit reads the result from its tile, in a later
pass.

| Matrix op | Left for the ops behind it |
|---|---|
| GEMM, conv, quantized GEMV | every stage, both side fetches |
| GEMM with outliers | stages 1 to 3, fetch 2 |
| dot products | every stage, fetch 2 |
| dot products with a bias | stage 3, no tensor |

- Never riding: a reduction, a softmax or norm, a pool, and an op that repeats
  the result along a new dim.
- With nothing riding, the vector unit is free for other passes.
- **Head split.** The output writer can store the split heads in the matrix pass
  itself. Behind the split only elementwise ops without a tensor fit. The other
  way is a later pass that reads the result permuted. Both move the same bytes,
  so both are priced and the faster wins.

### Operands

- **Activation and weight** load every move. A swap of the last two dims and a
  repeat, such as the shared key heads of grouped-query attention, only change
  the addresses.
- **Dot products** read their second operand as dense vectors, one output
  feature after another. Its load swaps each tile into that order,
  `[features, reduction]`, whatever the layout of the model's GEMMs. DRAM keeps
  its own. In a flash attention K lands as it lies and V swapped.
- **A conv's input** loads a permute, a repeat and a pad with the conv's own
  fill. **Block scales** load a permute, a repeat and a pad.
- **A bias and the arrays of a sparse operand** load only a swap of their last
  two dims or a repeat. Other moves there are not built.
- **Ops ahead of the matrix op** are vector passes that write the operand's
  tile. A softmax or norm is never one of them, and only a 1x1 conv without
  padding takes any.
- **Ops beside it,** which read its operands but feed it nothing, run once per
  tile of what they read, on the last step that has it.
- **A weight's dequantize** is done by the matrix-vector unit itself, if one
  scale covers a block of output features. Otherwise it is a vector pass ahead.
- **The bias** is added in the first round only. On dot products it takes stage
  2 and fetch 2.
- **A product scale** (`alpha` of a `linear_mx`) is the input scale. The bias
  then takes stage 0, and a dequantize behind it a stage of its own.
- **Padding.** The reduction is padded to whole array rows and MX blocks, the
  features to whole array columns.

### Split K

When a loop cuts the reduction, each step is a round that adds to a partial sum
on chip.

Example: `relu([128, 2048] x [2048, 256] + bias)` in a 64 KiB scratchpad. The
tile is 64 rows, 64 features and 128 of the reduction, so each of 8 result tiles
takes 16 rounds:

| Round | Pass | Writes |
|---|---|---|
| first | GEMM with bias | the partial sum |
| middle, 14 times | GEMM, add the partial sum | the partial sum |
| last | GEMM, add the partial sum, ReLU | the result |

- A constant scale directly behind the matrix op runs in every round, ahead of
  the add.
- The add needs a stage and a side fetch. If a kernel adds another tensor and
  the last round has no stage left for it, the first round adds it.
- Where the add finds no stage, or the vector unit does not take the sum's
  dtype, a pass of its own adds the product: on the vector unit when it can,
  else on the host.

### The array's own loops

A tile on the array is split once more, into blocks its buffers hold:

- **Input buffer:** the block's rows times its share of the reduction.
- **Weight buffer:** its share of the reduction times its features.
- **Accumulation buffer:** its rows times its features.

Every split whose blocks fit is tried, with every order of the blocks that keeps
the reduction innermost. For the tile of 50 rows, 128 features and 960 of the
reduction above, a block is 50 rows by one 64x64 array. The array walks the 15
blocks of the reduction for the first 64 features, then for the other 64.

**Convs the toolchain lays out.** A grouped conv and a conv over 3 input
channels have no such split. They are tried whole first, then with rows and
columns cut. An ungrouped one is then tried with its features cut too. For a 7x7
or 16x16 window over an image the array holds several copies of the filter,
which needs features in blocks of 32. Such an image lands packed:

- A row of the tile holds the three values of a few neighbouring pixels (8 on 32
  or more array rows, 4 on 16, 2 on 8), and zeros behind them.
- The load lays the dense image of DRAM out so. The conv keeps its own padding,
  whose zeros the array supplies.
- An image under a 7x7 window is held whole.

**A window too large for the weight buffer,** 5x5 on 64 rows, steps its rows in
the scratchpad, inside every other loop. The features then step inside the
outputs, and with a stride above 1 a block holds one output row.

## Outlier GEMMs

An outlier quantize moves the few large values of an activation into a sparse
matrix (a CSR) and quantizes the rest. The GEMM that reads both adds the sparse
product at stage 0.

- **Blocks.** The quantize runs once per block of rows and slice of the
  reduction. The ops ahead of it compute whole rows, on the first slice.
- **Packed.** Blocks hold different numbers of outliers, so they are stored end
  to end. The host keeps the counts. Each block has room for the largest share
  of outliers allowed; its cost counts the share expected.
- **Gathered.** The GEMM joins the blocks of its row tile on chip before it
  runs. So a tile's rows are a whole number of blocks.
- **Cut once.** The sparse matrix is cut to the tiles of the first GEMM that
  reads it. Any other GEMM that reads it is held to that cut.
- **Limits.** The weight scales of a tile fit the SpMM unit's 32-row buffer. A
  row takes at least 12 cycles to leave the SpMM unit, as measured on the
  Sphinx SoC.
- **One row** runs on the array too, the only unit the sparse product is added
  behind. The weight keeps the array's layout.
- **Partial sums.** The array may read a partial sum again before a late one is
  written, and nothing holds it back. So a tile steps at least 16 blocks of rows
  and features between two blocks of the reduction, or holds one such block.
- **Inside the program only.** The sparse matrix is stored in blocks, not as one
  matrix, so a program can neither return it nor take it as an input.

## Flash attention

With `--attn_implementation sdpa` a whole attention is one kernel. Its passes
and buffers are fixed. Searched are:

- the rows of the query and of the key in a tile, in whole arrays and MX blocks,
  and whole heads where a causal mask must know a row's place;
- the plan of its two matmuls, each found as a kernel of its own; that of the
  scores holds the scale and the mask, which run in the same pass;
- the banks.

The pick follows the same rule as for any kernel. The copies and passes of its
nest are timed by the same rules too. The softmax of a step waits for the scores
of that step. A step in a dtype no unit takes is not
built: the compile ends and names it.

## Buffers, slots and banks

**Slots.** A tile that is copied more than once gets two slots, so one is copied
while the passes work on the other. A tile that does not change keeps one.

- If the buffers do not fit, as few of them as possible drop to one slot. Every
  such choice is priced. The next load then waits for the last reader.
- Behind a matrix op the store runs a step later than the pass, so the result
  keeps two slots, unless it is written only on the last of several rounds.
- A tile that is no longer read is used again for the next value of the same
  shape and dtype.

**Banks.** A bank serves one request a cycle, so buffers used together should
lie in different banks.

1. Each buffer starts in banks of its own.
2. While that takes more banks than there are, two groups of buffers merge: of
   the merges that save banks, the one that adds the fewest cycles.
3. If the buffers still do not fit, the tile is dropped.

A fetch takes whole vectors, so the last row of a window can read past its
buffer. Those bytes are kept free too: past the top of the scratchpad such a
read hangs.

## The price and the pick

**A pass** costs the largest of three numbers:

- the cycles of its slowest unit;
- the requests of its busiest buffer, one per cycle, plus 8 cycles each time a
  read moves to another bank;
- the requests of its busiest bank.

**A kernel** is timed by the rules below (`clock.rs`). The estimator follows a
program with the same ones.

- **CPU**
  - It waits until a tile is free before it copies into it.
  - It takes 260 cycles to start a copy.
  - It takes 32 cycles for each wait of a pass, and then sends the pass its
    settings.
  - It stands still while the queue of a unit is full.
  - An op it computes takes 10 cycles per result element, 100 for a function
    such as `sin`.
- **DMA**
  - Loads and stores have a queue each and share the DRAM. Loads go first: a
    store stands still while the data of a load move, and what waits for the
    store waits longer.
  - The data of a copy come the DRAM latency after its start, or right behind
    those of the copy before it in the queue.
- **Array**
  - It starts a pass when it is free, the tiles are there and it is filled.
  - It runs ahead of the vector unit until its two buffers are full, and the rows
    inside it: `pe_latency * rows + columns`. It goes on when the vector unit has
    read one of the buffers.
- **Vector unit**
  - It starts a pass when it is free and the tiles are there. In a pass on both
    units it computes from the first finished row of the array on.
  - It takes the settings of the next pass once the current one has started.
  - Some passes run several times, such as a softmax: its maximum, its sum and
    its results. Each further run also waits for its own settings from the CPU.
  - A pass has a fixed cost of 32 cycles.

**Beside these rules:**

- A pass has [one wait for each counter](#sync-counters) it depends on. The CPU's
  own waits are free.
- When the array and the vector unit use one bank at the same time, both take
  longer by what the bank cannot serve. On the array, results that leave can
  also hold up the inputs of the next block.
- Once the steps repeat, the rest are counted, not walked.

**The pick.** Among the plans within `--runtime_tolerance` of the fastest, the
one that moves the fewest DRAM bytes wins, then the faster one. Without a
tolerance the fastest wins. On the array a tile gets a lower bound first, the
larger of the array's work and the DMA's. Its splits are tried only while that
bound can win.

## Calibration against the RTL

The rules say what waits for what. How long each piece of work takes on the
hardware can come from an RTL simulation of a kernel's first steps:

1. **Compile** with `--report`. Beside the workbook lies
   `schedule.recording.json`: for each kernel the times of its first steps, as the
   estimator has them.
2. **Simulate** the kernel in the RTL and put its times in their place: when the
   CPU starts and ends each copy, wait and pass; when each copy runs; when the
   array and the vector unit take, start and end each pass; while the array stands
   still. All are absolute cycles. The file does not say what waits for what.
3. **Compile again** with `--rtl_recording recording.json`.
4. **The rules are checked.** The estimator walks the recorded steps on the
   recorded times. For each event the rules say when it may start. It must start at
   most 32 cycles later: sooner, the hardware does not wait for something the
   rules have; later, it waits for something they do not know.
5. **The work** of each operation lies between its times:
   - A pass of the array from 3,604 to 5,151 that stood still for 523 cycles has
     1,024 cycles of work.
   - A store has the time from its first data to its end, less that of the loads
     beside it, which go first.
   - How far the array gets ahead of the vector unit is recorded too.
6. **The other steps** run by the rules, on the average work of each operation. An
   operation that no recorded step shows takes its estimate, put right by how far
   off its like were in this kernel. If there is none, the estimate stays and a
   warning names it.
7. **The report** has the estimate, the recorded number and the error in percent
   side by side, for the latency and for each kernel, operation and event. The
   estimate stays as it is. The `Recording` sheet lists every checked event.

**To test the prediction,** `given: 4` in the file gives the walk only the first 4
steps. The `Prediction` sheet has the end of each other step beside the recorded
one.

`--measurements workbook.xlsx` carries the steady state and the power measured of
whole kernels, from the `Calibration` sheet, into the report. It changes no latency.

## Grouping

Which ops may share a kernel is decided by the shared
[fusion](../../codegen/fusion/README.md): it asks this backend for a plan of the
merged kernel and keeps the merge if that pays. The backend adds these rules:

| Case | Rule |
|---|---|
| outlier quantize | never joins a matrix op, and ends its kernel |
| softmax or norm | never ahead of a matrix op |
| conv wider than 1x1 | takes no ops ahead of it |
| an integer GEMM and its readers | always share a kernel |
| codes the vector unit cannot decode, and the GEMM that does | always share a kernel |
| more than 31 counters | no plan |
| a cat beside an outlier quantize | not built |
| a cat of pieces in another dtype than its own, such as bfloat16 into float32 | a copy moves bytes; a pass that casts a piece is not built |
| a softmax off the last dim ahead of an outlier quantize | not built |

- **A cat** without a matrix op is planned two ways, and the faster wins: each
  piece computed and stored apart, or all joined on chip.
- **Stacked linears** that a gate and an up projection make interleave their
  weights in blocks of `vector_lanes`.
- **A refusal** names its rule: a hardware limit with its RTL source, a decision
  with the README section, or a case that is not built.

## Open hardware questions

- `toolchain/LayerNorm.h` never adds eps in its variance pass.
