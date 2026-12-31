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
| pass, dispatch | one launch over a tile, on the matrix unit, the vector unit or both |
| plan | the tile, loops, passes, buffers and copies of one kernel |
| matrix op | a GEMM (`matmul`, `linear`, also of one row) or a conv |
| host | the control CPU |

## Planning a kernel

The [planner](planner/mod.rs) takes one kernel and returns its best
[plan](../../codegen/plan.rs), or the reason why it has none. Every rule it
follows is in [planner/README.md](planner/README.md), with those of
[flash attention](planner/attention.md), [outliers](planner/outliers.md) and
the [experts](planner/experts.md) of a mixture;
this section shows the idea.

Example: `x [1, 15, 50, 64] -> permute, reshape to [1, 50, 960] -> linear with
768 features -> dequantize -> slice 0:720`.

| Step | What it decides | On the example |
|---|---|---|
| 1. [Moves](../../codegen/planning/edges.rs) | moves go to the inputs and results, where a [copy](../../codegen/planning/moves.rs) does them | the load of `x` permutes, the store takes the slice; the linear and the dequantize are left |
| 2. [Loops](../../codegen/planning/kernel.rs) | the loop each dim follows, and what may be cut | rows 50, features 768 in 64s, reduction 960 in 64s |
| 3. Tiles | every size that keeps these limits | one of them: 50 rows, 128 features, all of the reduction: 6 steps |
| 4. [Passes](planner/passes.rs) | which ops go through the units together | one: the linear on the array, the dequantize behind it |
| 5. [Buffers](planner/search.rs) | the tiles on chip, one or two slots each | `x` stays, 1 slot; the weight and the result change, 2 slots |
| 6. [Price](cost/mod.rs) | cycles and DRAM bytes | 28,570 cycles, 1,642,560 bytes |
| 7. [Pick](planner/search.rs) | the best of all tiles: the least DRAM traffic plus the cycles, each worth some bytes | this one |

Steps 1 and 2 run once a kernel, 4 to 6 once a tile. A tile that cannot win is
not priced.

**One trip through the vector unit.** An op joins the pass that makes its
operand if a later [stage](planner/units.rs) is free for it. Else the operand
goes to a tile and the op opens the next pass.

- `x * 2 * b + d` is one pass: input scale, stage 0, stage 2.
- `relu(x * y + z)` is two: the add takes stage 2, and `relu` needs stage 1.

**A second trip behind a fold.** What follows a sum can take its results through
the stages once more, in the same pass. That is slow: the pipeline handles its
work in order, so each vector of results waits until the sum is done, and the
stages run empty, 39 cycles on the RTL. A pass of its own has to be sent, which
takes the CPU about 700 cycles, but it sends the next pass while this one runs.
So the ops go on in the pass of the sum only while that pass, its stalls included,
is shorter than the sending.

Example: `relu` behind the sum of `x * w`, 64 lanes, measured on the SoC from the
first command to the end of the last copy, as all kernels here:

| Vectors of results | In the pass of the sum | A pass of its own |
|---|---|---|
| 1 | 1,594 cycles | 2,122 cycles |
| 31 | 13,844 cycles | 12,775 cycles |

**A sum over several tiles.** `x * w` summed over K, with K in 16 tiles: each tile
gives a partial sum (PSUM) for every row, and the PSUMs have to be added up.

- One PSUM a tile: each step writes its own on chip, and one more pass at the end
  adds up the 16. This is the normal form.
- One PSUM for all: each step reads the PSUM so far and adds its own to it, as in
  the toolchain's GEMV mapping. It needs the room of one, so it is taken where
  the room for 16 is short. But it takes one of the three fetches, and adding the
  old PSUM behind the reducer stalls 39 cycles for each vector of results.

A matrix op always has one for all: `relu(a @ b + bias)` with K in 3 tiles is
matmul and bias; matmul and add; matmul, add, `relu`.

**A copy does what it can.** A load or store views, slices, permutes and pads on
its way, so these cost no pass. `pad(cat([a, b], 1).permute(0, 2, 1))` is two
loads into one tile; both permute, the second pads.

**A command of the DMA has three loops** around a run of elements. A copy that needs
more is several, one for each step of its smallest loops. An image of 32 x 32 pixels
that are repeated both ways has the loops 32, 2, 32 and 2, so it is two loads.
Loops that reach into the padding of a load are not cut. If too many do, the load
stays whole, with a warning.

**Two slots** let a copy fill one while the units work on the other. If not all
fit, the tiles that change most often have them.

**One or two tiles in flight.** With one, the CPU sends the passes of a step, waits
for the last one and has its result stored; the next tile is loaded ahead. With
two, it sends the next step while the unit still works on this one: a step loads
its own tile, and the store comes a step later.

- A matrix kernel always has two: consecutive matrix ops overlap.
- A vector kernel is priced with both, on every tile.
  - Two is good for one long pass a step: the CPU does not wait for its end.
  - One is better for several passes a step. The unit takes the settings of only
    one pass ahead, so with two the CPU stands behind the first pass of a step
    until its tile is loaded, and sends the next load late.

Measured on the SoC, in cycles:

| Kernel | One | Two | Picked |
|---|---|---|---|
| `quantize_mx` of 8 x 256 x 64, one pass a step | 17,426 | 13,796 | two |
| `softmax` of 512 x 512, three passes a step | 39,908 | 49,030 | one |

**Little room.** If not all second slots of a tile fit, it is also tried in two
forms that need less, the second only if the first is still short of room:

1. The last step of a sum writes over the PSUM that it has just read, and a sum
   over several tiles has one PSUM for all.
2. A pass writes its result over a tile that nothing reads behind it. Its values
   stay right if it computes element by element and reads that tile once: each
   vector is read before its result is written. `y * y[:1]` is not such a pass, as
   it needs the first row again for each row.

Example: a gate, `silu(y[:, :n]) * y[:, n:]`. The product takes the place of
`silu`'s tile, so a larger tile fits, and the kernel moves 16 % fewer bytes. The
pass itself takes twice as long, since its bank reads and writes by turns: 20,112
instead of 10,314 cycles for 5,120 x 64 on the SoC. So with enough room each
result has a tile of its own.

The planner runs in Rust, for fusion and for the final kernels alike. The cost
model and the loop builder read the same plan, so what both need is decided
once. Given a tile, it plans that one alone.

## After fusion

[`emit`](emit.py) reads the grouped graph into the compiler's IR
([`codegen/ir/`](../../codegen/ir/README.md)): operations with PyTorch's schemas,
in regions, as MLIR has them. Every step below takes one module of it and gives
the next. Their texts are written beside the outputs: `fused.txt`,
`bufferized.txt` and `synchronized.txt`.

1. **Import.** A kernel becomes a `voyager.kernel`, whose region has its ops.
   The planner gives the region back with its moves at the edges.
2. **[Bufferization](../../codegen/bufferize/mod.rs)** turns every kernel into
   the loop nest its plan asks for: buffers, copies and dispatches. Each other
   tensor gets a place too, its own or a part of another one's, so a view is an
   address and no copy. How the array loops over a tile is
   [Voyager's part](buffers.rs) of it.
   A number that only the run knows, such as a step size, stands in the
   instruction like a constant: the CPU writes it there. It computes the number
   from others, or reads it from DRAM ahead of the first step that uses it: a
   copy to the scratchpad, for all numbers of a small tensor at once, and a
   read. The report counts both.
3. **[Commands](commands.rs).** A copy that one command of the DMA cannot do becomes
   several.
4. **[Synchronization](synchronize.rs)** adds the [counters](#sync-counters) and
   the waits. Two copies of a kernel can meet in DRAM, for example in a cache
   that is read and written: the module is run without its tensors to find them.
   [A check](waits.rs) runs the result the same way. It refuses a program in
   which an access does not wait for what it needs.
5. **[Memory planning](addresses.rs)** gives each buffer its place in DRAM and
   in the scratchpad. Inputs and weights shared across programs keep theirs.
6. **[Emission](emit.rs)** writes the module as `model.txt`, and
   [`layers.txt`](layers.rs).
7. With `--report`, the [estimator](estimate/mod.rs) follows the same module on
   the prices of the plans. [Reports](report/mod.rs) are the workbook and the
   Perfetto trace.

**Numerics.** A module runs on tensors after every step: for `--debug`, for a
call of the compiled model and for the tensor dumps.
[Rust](../../codegen/ir/interpret.rs) walks the loops and copies the tiles, and
[PyTorch](../../codegen/ir/interpreter.py) computes the ops. `--debug` runs each
kernel alone on its reference operands, then the whole program.

## Files

Cargo builds `voyager_compiler._native` from `src/voyager_compiler/`.

```text
backend/voyager/
├── config.py           # Its hooks into the shared compiler
├── emit.py             # Compile a graph
├── decompositions.py   # Rewrite FX operations before fusion
├── grouped_gemms.py    # Rewrite the GEMMs of experts as a batch of blocks
├── layout.py           # Write each GEMM, conv and pool as an op of a unit, in its order
├── ops.py              # Its own ops
├── padding.py          # Pad rows, images and queries to what the array takes
├── single_ops.py       # Which unit runs an op as it stands
├── mod.rs              # What Python calls
├── hardware.rs         # What the build can do: capacities, dtypes, rates
├── clock.rs            # When each unit is free: the rules of time
├── planner/
│   ├── README.md       # What it decides, and why; attention.md, outliers.md and experts.md too
│   ├── mod.rs          # Plan one kernel
│   ├── units.rs        # Which stage runs an op
│   ├── matrix.rs       # The unit of a matrix op and the array's own loops
│   ├── passes.rs       # Group the ops of a tile into passes
│   ├── passes/         # Tiles, copies, folds, matrix ops and sparse parts
│   ├── search.rs       # Try the tiles and slots, price them and pick
│   ├── bound.rs        # The fewest cycles a tile can take
│   └── attention.rs    # Flash attention
├── cost/
│   ├── mod.rs          # Price a placed plan
│   ├── placement.rs    # Group buffers into banks
│   ├── matrix_op.rs    # Requests of a matrix op
│   ├── vector.rs       # Requests of a vector pass
│   ├── bandwidth.rs    # Count SRAM requests and bank switches
│   ├── overlap.rs      # Units that share a bank
│   ├── ends.rs         # The work around the busiest unit
│   ├── traffic.rs      # DMA transfers and bytes
│   ├── timing.rs       # Time the steps of a plan
│   ├── waits.rs        # How many waits a pass gets
│   └── attention.rs    # Price flash attention
├── fusion.rs           # What it decides about the kernels that fusion makes
├── host.rs             # What the CPU computes, and how long it takes
├── dialect.rs          # Its own ops, and which unit runs each
├── buffers.rs          # The units and the array's loops of a nest
├── attention.rs        # The loop nest of flash attention
├── accesses.rs         # What an operation touches on chip, and on which unit
├── copies.rs           # What a copy moves in DRAM
├── commands.rs         # Cut a copy into commands of the DMA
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
├── fusion/             # Which ops share a kernel
├── planning/           # What the planners share: moves, loops, tiles, copies
├── plan.rs             # Plan, Buffer, DmaCopy and Pass
├── axes.rs             # The axes that a tile cuts, and which dims follow them
├── backend.rs          # What fusion asks a backend
├── ir/                 # The IR: its ops, checker, text, import and interpreter
├── bufferize/          # The loop nests, and where each tensor lies
├── simplify.rs         # Compute what loops carry from their steps
└── memory.rs           # Pack buffers that live at different times
```

The report writer and optional DRAM simulator run after bufferization.
Neither participates in the search.

## Hardware assumptions

What the compiler plans as if the hardware had it, and what today's hardware
does instead, is listed in section 9 of [planner/README.md](planner/README.md).
None of it is a reason to refuse a plan, pad a tile or charge more for it.

## Units

| Unit | What it runs | Its ops | Input, weight, result |
|---|---|---|---|
| systolic array | a conv, or a GEMM of more than one row | `matmul`, `matmul_mx` | `[rows, K]`, `[K, N]`, `[rows, N]` |
| | | `conv2d`, `conv2d_mx` | NHWC, HWIO, NHWC |
| array and SpMM unit | a GEMM with outliers: the dense half and, beside it, the sparse one | `matmul_mx_outlier` | as `matmul` |
| matrix-vector unit | a quantized GEMM of one row (a GEMV) | `matvec`, `matvec_mx` | `[1, K]`, `[N, K]`, `[1, N]` |
| depthwise unit | a depthwise conv, on a build that has the unit | `dw_conv2d`, `dw_conv2d_mx` | NHWC, OIHW, NHWC |
| vector unit | elementwise ops, reductions, softmaxes, norms and pools; a GEMM whose dtypes the other units do not take | `max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d`; PyTorch's for all others | NHWC |
| host | everything else | PyTorch's | |

- **An op names its unit** and has its operands in the one order that the unit
  reads. The ops above are of the `voyager` library ([`ops.py`](./ops.py);
  `dialect.rs` tells the Rust side which dim is which). The
  [layout pass](./layout.py), the last of `transform()` that changes ops, asks
  the planner for the unit of each GEMM, conv and pool and writes that unit's op.
- **An operand that lies otherwise** is permuted. A constant is stored in the
  order that its op reads. The permute of a value that is computed or cached is
  taken by a load or a store.
- **A GEMM of the vector unit** is a `mul` of each row with the weights of each
  feature and a `sum` over the last dim, with an `add` for a bias:

  ```
  x [1, 256] * w [1024, 256] -> [1024, 256] -> sum -> [1024] -> view [1, 1024]
  ```

  Both ops always share a kernel, as their values in between are too many to
  store. From there on they are ops like any others: several such GEMMs may stand
  in one kernel, also beside a matrix op.
- **PyTorch's own GEMMs, convs and pools** that are left behind the layout pass
  run on the host.

### Dtypes

- **The hardware never decides a model's dtypes.** Each op computes in the dtype
  PyTorch gives it. The model dtype defaults to `--vector_unit_dtype`;
  quantization and the model's own casts can mix others in.
- **A GEMM** reads its activation in `--activation` and its weight in
  `--weight`, and sums in `--accumulation_dtype`.
- **The vector unit** computes in `--vector_unit_dtype` and fetches the dtypes
  of `--vector_input_dtype` and `--accumulation_dtype`. Without the first list,
  fetches are not checked.
- **16-bit floats compute on FP32 hardware,** not the reverse.
- **Any combination of flags compiles,** also one no build has yet.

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
   `addcdiv`, `lerp` with a scalar weight, `clamp`, `maximum`, `amin`
   (as `-amax(-x)`), `max` and `min` over a dim whose positions nothing reads,
   a max pool whose positions nothing reads, `x[i]` by one position
   (`index_select`, which a kernel can load itself),
   `var`, a `cumsum` (a GEMM by a triangle of ones), a `where` whose mask the
   model holds or that repeats it, a `relu`'s backward, layer, group and
   inference batch norms, and the GEMMs of [experts](planner/experts.md).
2. **Read from a constant table,** if they depend only on constants and one
   integer of known range, such as the position of a decode step.
3. **Run on the host,** in no kernel.

- Each rewrite does PyTorch's own arithmetic in the same order, but for these:
  - A power above 3 multiplies step by step, so it rounds more often.
  - A clamp with one bound gets the largest finite number on the open side, so an
    infinity there becomes that number.
  - `maximum` is `a + relu(b - a)`, which rounds `b` away beside a much larger `a`
    and gives NaN for `a = -inf`.
  - A `relu`'s backward, `where(y <= 0, 0, g)`, is `g` times a mask of 0 and 1:
    `1 - relu(1 - c * relu(y))`, with a `c` that brings every positive number to
    1 or more. It gives NaN for an infinite `g` that the mask drops.
- A `where(mask, x, y)` is `x * m + y * (1 - m)` with an `m` of 0 and 1; beside an
  infinite number `x` is only added to it. An infinite element that the mask drops
  gives NaN, as one does in the sums of a `cumsum` ahead of it.
  - If the model holds the mask, `m` is a constant.
  - A mask that a run makes of others by `and`, `or` and `not` is the arithmetic of
    their numbers, so the CPU turns only the others into 0 and 1: of `causal &
    padding[:, None]`, a mask of n by n, the n elements of `padding`. It is done
    if these are fewer than the elements of the `where`, as in the scores of an
    attention.
  - One whose condition holds a single value takes a whole side. It stays a
    `where` for the passes behind: the fold of a quantized cache makes it a branch
    of the step, and one with a constant condition is replaced by the side.
- The array adds up a `cumsum` in the accumulator's dtype, so in BF16 it rounds at
  each element, which a run in PyTorch does not show.
- **Not rewritten:** other comparisons (BF16 holds integers only up to 256),
  a `where` with a mask of its own size (most builds fetch no mask).

### The widths

| Width | Flag | Default | Meaning |
|---|---|---|---|
| `vector_lanes` | `--vector_unit_width` | the array's columns | elements the pipeline takes per cycle |
| `matrix_vector_lanes` | `--matrix_vector_unit_width` | the array's columns | elements of the reduction a GEMV takes at once; a GEMV's reduction is padded and cut in whole multiples |
| `reducer_lanes` | `--reducer_width` | `vector_lanes` | elements of one reducer vector |
| `accumulator_lanes` | `--accumulator_width` | `vector_lanes` | channels a pool fetches per request |

## The price

**A pass** costs the largest of three numbers:

- the cycles of its slowest unit;
- the requests of its busiest buffer, one per cycle, plus 8 cycles each time a
  read moves to another bank;
- the requests of its busiest bank.

**A kernel** is timed by the rules below (`clock.rs`). The estimator follows a
program with the same ones.

- **CPU**
  - It waits until a tile is free before it copies into it.
  - It takes 189 cycles to start a copy.
  - For a pass it takes 16 cycles for each wait, 13 for the signal at its end and
    25 for each tile whose address changes with the step, and then sends the pass
    its settings: about 650 cycles for a vector pass, 260 for a matrix pass.
  - It stands still while the queue of a unit is full.
  - An op it computes takes 10 cycles for each element that it gives, or that it
    reads if these are more, as those of a sum; of a GEMM or a conv for each
    product, which is assumed and not measured. A function such as `sin` takes
    100.
  - It loads all that such an op reads, but of an op that picks some elements,
    such as `index`, only as many as that gives.
- **DMA**
  - Loads and stores have a queue each and share the DRAM. Loads go first: a
    store stands still while the data of a load move, and what waits for the
    store waits longer.
  - The data of a copy come the DRAM latency after its start, or right behind
    those of the copy before it in the queue.
  - The DMA sends a request for each 64 bytes that lie end to end on both sides, or
    for each shorter stretch, at most one a cycle. So a load of every second
    element is slow: `x[..., ::2]` of 4,096 bfloat16 takes 2,048 cycles, `x`
    itself 128. That is what the DMA itself needs. How much longer a short request
    takes hangs on the DRAM, so it is in no price of a load or a store.
  - It swaps rows and columns in blocks of 64 by 64 bytes, a request for each row of
    a block. So a swap is as fast as a plain copy if both sides have at least 64
    bytes, and slow for pairs. It takes the widths of the units' dtypes; any other
    goes element by element.
  - A copy of the CPU, from DRAM to DRAM, is made of the same requests, to read and
    again to write; a swap reads rows and writes columns. Here a short request takes
    as long as one of 64 bytes. So `x[..., ::2]` of 4,096 bfloat16 takes as long as
    2,048 requests of 64 bytes to read, and as many to write.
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
  - A pass has a fixed cost: 46 cycles, 53 if it ends in a fold, 33 if the results
    of a fold go on in it.
  - Each vector of results on a second trip stalls it for 39 cycles behind the
    reducer, for 32 behind the accumulator.

**Beside these rules:**

- A pass has [one wait for each counter](#sync-counters) it depends on. The CPU's
  own waits are free.
- When the array and the vector unit use one bank at the same time, both take
  longer by what the bank cannot serve. On the array, results that leave can
  also hold up the inputs of the next block.
- Once the steps repeat, the rest are counted, not walked.

**Banks.** A bank serves one request a cycle, so buffers used together should
lie in different ones. Each buffer starts in banks of its own. While that takes
more than there are, the two groups merge that add the fewest cycles. A tile
whose buffers still do not fit is dropped.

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

Which ops share a kernel is decided by the shared
[fusion](../../codegen/fusion/README.md). It asks this backend for a plan of the
merged kernel and keeps the merge if that pays.

These ops always share a kernel, as no fetch reads what lies between them, or it
is too much to store:

- a matrix op with integer sums (INT8) and all ops that read them;
- a `dequantize` of codes that only a matrix unit decodes, and the matrix op
  behind it;
- a `mul` and the `sum` over its last dim that alone reads it: a GEMM of the
  vector unit.

## Open hardware questions

- `toolchain/LayerNorm.h` never adds eps in its variance pass.
