# The Trainium backend

Compiles a model for one NeuronCore of an AWS Trainium chip (`TRN2`, `TRN3`)
and writes it as NKI, AWS's Python for kernels. The shared compiler groups the
ops into kernels, plans each and builds its loop nest; this package holds what
only Trainium knows: what its engines compute, what a plan costs, and how a
nest is written as NKI.

## From a model to a program

Example: `rms_norm(x @ W + res)`, `x` and `res` `[4096, 2048]`, `W`
`[2048, 2048]`, all BF16.

| Step | What it does | On the example |
|---|---|---|
| 1. [Layout](layout.py) | `transform()` rewrites what no engine computes, and gives each matrix op its operands in the order that TensorE reads | `x` is read as `[2048, 4096]`: what is summed over lies on the 128 partitions |
| 2. [Fusion](../../codegen/fusion/README.md) | tries which ops share a kernel; asks this package [which may](fusion.rs) and what each kernel costs | all three ops are one kernel: 0.494 ms, apart 0.645 |
| 3. [Plan](planner/mod.rs) | tile, loops, the instructions of each op, how each tile lies on the partitions | 128 rows x 2048 features x 1024 of the reduction; 64 steps |
| 4. [Price](cost/mod.rs) | the time of the busiest engine and of the copies, and the bytes in DRAM | |
| 5. [Loop nest](nests/mod.rs) | writes the plan as IR, with every tile and copy | `bufferized.txt` |
| 6. [NKI](nki/mod.rs) | writes each kernel and the program around them; decides nothing | `kernels.py`, `program.py` |

Each step follows the rules of its page:
[planner](planner/README.md), [flash attention](planner/attention.md),
[price](cost/cost.md), [NKI](nki/nki.md). A rule that is not there does not
exist: change the page first, then the code.

## What is special about the core

- **128 partitions.** An instruction works on up to 128 rows, one on each
  partition, and reads its operands where it writes. So a plan says how each
  tile lies, and a tile whose rows are elsewhere is refused.
- **What is summed over lies on the partitions.** TensorE multiplies `[K, M]`
  by `[K, N]`. `x @ W` takes `x` permuted, by its load or by TensorE.
- **Four engines run beside each other,** so the busiest one is what a step
  costs: TensorE for matrix ops and swaps, VectorE and ScalarE for the rest,
  GpSimd for numbers made on chip.
- **Pointwise ops ride a matmul.** Its sums lie in PSUM, a small memory of
  float32; what follows runs on each slice of 128 x 512 as it leaves.
- **Neuron's compiler places the tiles** and orders the work. So there are no
  addresses, banks or counters here.

## Which ops share a kernel

- One matrix op a kernel, with anything ahead of it and behind it that has a
  plan. A depthwise conv counts as a vector op.
- **Alone:** a flash attention, a grouped GEMM of experts (`block_gemm`), a
  gather (`embedding`, `index`) and a pool.
- Linears on one input are stacked into one, also those whose results meet
  (`gate(x) * up(x)`), in turns of 128 features.
- An op that no engine computes, or not in this form, runs on the host.

## What `transform()` does for Trainium

- **Layouts** (`layout.py`): each matrix op becomes one of ours (`ops.py`),
  `trainium.matmul`, `conv2d`, `sdpa`, with its operands in TensorE's order and
  its weight stored so. Values between matrix ops stay `[features, tokens]`
  where that saves swaps. A conv's channels are not padded to 128. A row too
  long for a partition is cut, as a softmax over a whole vocabulary.
- **Rewrites** (`decompositions.py`): what no engine computes as it stands
  becomes ops that one does: a `cumsum` a matmul by a triangle of ones, a
  `sort` a counting sort, a grouped matmul a `block_gemm`. One that has no rule,
  such as a sort of floats, runs on the CPU, with a warning.

## Files

| File | Holds |
|---|---|
| `config.py` | the numbers of a core, as measured on a Trn2; the hooks into `transform()` |
| `compile.py` | the rest of the compiler for Trainium, from fusion to the files |
| `hardware.py`, `layout.py`, `decompositions.py`, `rewritten.py`, `attention_form.py`, `ops.py` | which unit runs an op, and `transform()`'s part |
| `mod.rs` | what Python calls |
| `hardware.rs`, `dialect.rs` | the core's numbers; our ops in the IR |
| `fusion.rs` | what fusion asks: may ops share a kernel, its plan and price |
| `instructions.rs`, `instructions/` | the instructions of each op: planner, price and writer read this one table |
| `planner/` | tiles, passes, how tiles lie, what fits; the schedule of an attention and of experts |
| `cost/` | the price of a plan, and of what the host copies |
| `nests/` | the loop nests |
| `nki/` | kernels, instructions, copies and the program as text |
| `runtime/` | checks, tracing and device runs; they run in the Neuron SDK's Python, without this package |

What both backends do alike is shared: the planner's steps
(`codegen/planning/`), the loop nests (`codegen/bufferize/`) and fusion ask a
backend through the traits `Units`, `Lowering` and `Backend`.

## What a compile writes

| File | Holds |
|---|---|
| `kernels.py` | a function for each distinct NKI kernel, each a run of neighbouring kernels of the program |
| `program.py`, `manifest.json` | the program that calls them and gives back the state and the inputs that it writes; its steps, shapes and dtypes |
| `fused.txt`, `bufferized.txt` | the program behind fusion, and with its loop nests |
| `kernels.txt`, `kernels.json` | each kernel's ops, tile, passes, time and traffic, and why it does not merge with the next |
| `decisions.json` | the grouping and the tiles, to be replayed |
| `predicted.json` | the predicted time of each NKI kernel |
| `inner_kernels.py`, `tensors.pt` | for the checks: each kernel alone, and the values of the program |

## Checks

In the Neuron SDK's Python, on the CPU:

- `runtime/check.py <dir> --distinct`: each kernel in NKI's simulator, on the
  values that the loop nests give it. A result may be 0.2 off, by the rule of
  Voyager's CI; integers must be exact.
- `--program`: the whole program. For information: rounding adds up over many
  kernels.
- `--neff --target trn2`: neuronx-cc compiles each kernel. The simulator takes
  forms that this refuses.
  - With `--kept <folder>`, a kernel that was compiled before is taken from
    there. It counts as the same if nothing has changed that the NEFF is made
    from: the kernel's code, the shapes and dtypes of its arguments, the
    target, the settings of the Neuron tools in the environment, such as
    `NEURON_CC_FLAGS`, and the versions of NKI and neuronx-cc.
  - The folder is never cleaned up. The kernels of a whole CI take less than
    300 MB, and a run adds those that have changed. It can be deleted between
    two runs.

`test/models/trainium.py` runs these for every inference network of the CI, in
BF16 and FP8, and keeps the NEFFs in its output folder or in that of
`--neffs`. `runtime/trace.py` and `runtime/run.py` trace a program into one
NEFF and time it on a Trn2.

## Dtypes

BF16, float32 and FP8. An int64 is held as int32, a bool as a byte. FP8 is
Trn2's own E4M3 (`fp8_e4m3_ieee`), whose largest number is 240; Voyager's
`fp8_e4m3` goes to 448. MX is not built.

## Not built yet

Each is refused with its reason, so the ops get kernels of their own. What it
would save is named where it is known.

- **A computed image that a conv pads:** the pass ahead could write into the
  padded tile, as it does ahead of a GEMM. FP8 convs with padding have their
  `quantize` in a kernel of its own.
- **A part of an attention's output,** as of padded tokens: the slice is a copy
  of its own.
- **Some rows of a GEMM** (`y[:, 0]`) and one row read by all partitions do not
  ride; they run behind.
- **Rows of 128 and the rest in one instruction:** a tile of 197 rows takes two.
  Up to 2.3 % of a program.
- **A pool, a gather or an attention with other ops** in its kernel.
- **A pad behind a swap on chip** copies the tile in a pass of its own. So a
  softmax over a number of keys that is no multiple of 128 stays out of the
  kernel of the GEMM behind it: 3 % of whisper's encoder.
- **A piece of a cat that its load pads,** if the cat lies in one tile.
- **A maximum of several runs of one row,** as over the fives of a row of 1,280.
- **One tile in flight beside two:** all tiles that are copied more than once
  have two slots, or, if no plan fits so, all have one.
