# Kernel fusion: which ops share a kernel

A **kernel** is one loop over tiles that loads, computes and stores. An op of its
own loads its operands from DRAM and stores its result there. Two ops in one
kernel hand the tile over on chip, which saves a store and a load.

Fusion decides which ops share a kernel. It runs first in `compile()`: the program
goes in, and comes out with its ops in kernels, each with its plan.

- **The rules** are in [RULES.md](RULES.md), all of them, with numbers that the code
  refers to. This file shows the idea.
- **Fusion is the same for every target.** What a kernel can hold and what it costs
  is the backend's answer ([backend.rs](../backend.rs)).

## How it works

```
program
  ├─ TAKE     each op is a kernel; loads and stores do the moves around it
  ├─ FUSE     list the options, try each, the best one wins, until none is left
  └─ COMMIT   write the kernels into the program
```

Example: `silu(x @ w) * u`, `x [1, 256, 512]`, `w [512, 1024]`, `u [1, 256, 1024]`, bf16
on a 64 x 64 array.

| Kernels | Cycles | DRAM |
|---|---|---|
| `matmul`, `silu`, `mul` | 38,722 + 16,673 + 24,865 = 80,260 | 4.5 MB |
| `matmul silu`, `mul` | 39,362 + 24,865 = 64,227 | 3.4 MB |
| `matmul`, `silu mul` | 38,722 + 24,865 = 63,587 | 3.4 MB |
| `matmul silu mul` | 41,392 | 2.4 MB |

1. **Take:** three kernels. There is no move to take.
2. **Fuse:** a matrix op with its readers comes first, so `silu` joins the `matmul`.
   Then `mul` joins both. Each merge beats the kernels apart.
3. **Commit:** one kernel. If the program also returned `x @ w`, it would be the same
   kernel with one more store.

### Moves

A slice, a permute, a pad, a repeat or a cat computes nothing. A load or a store does it
while it copies, so it should not cost a copy of its own.

- **Loads take first:** the longest chain of moves ahead of a load that the planner
  accepts and that pays. Then stores take what no load took.
- **What nobody takes,** the CPU copies in DRAM.
- **A repeat is never stored,** if a load can do it.

Example: `linear(x.t())[:, 0:64]`. The load of `x` permutes, the store takes the slice,
and the CPU copies nothing.

### Options

| Option | Example |
|---|---|
| a kernel with one that reads its value | `linear`, `relu` behind it |
| a kernel with all that read its value | `s = x * 2` with `s + a` and `s + b` |
| two kernels that read the same elements | `x * 2` and `relu(x)`: one load |
| two linears on one input, as one with both weights | `gate(x)` and `up(x)` |
| a cheap op computed again in each kernel that reads it | `x * 0.5`, read by two linears that do not stack |

**Rivals.** Options that want the same kernel exclude each other. They are compared over
all kernels that they touch, and the best one is done. Then the kernels around it get
new options.

**Stacked linears.** Two linears on the same input become one with both weights, which
loads the input once. The weights are joined at compile time and stored once. If an op reads
both results, as `silu(gate(x)) * up(x)`, their features take turns in blocks of one
vector, so that both are on chip together.

### What may not merge

- **A cycle.** No value may leave a kernel and come back through another one.
- **More than one matrix op** in a kernel.
- **What the backend refuses:** ops that no pass can hold, tiles that do not fit.

There is no list of patterns. Everything else may merge if it can be planned, and does if
it pays.

### Loops

The ops of a kernel run in one loop. The matrix op sets it, else the largest value. Fusion
rewrites all other ops to its shape: a permute between two ops goes to the inputs, where
loads do it, and views move out.

- `relu(x).t() + y` becomes `relu(x.t()) + y`.
- `y + y.t()` behind a linear is refused: its tile would have to be read in two orders.

## The price

Each option is planned, and has the cycles and DRAM bytes of its best plan.

**The least sum wins.** One per cent of a program's cycles is worth `--latency_weight` (5)
per cent of its DRAM traffic. The totals are those of the program with nothing fused, so a
cycle has one price in all of it.

Example: 100 M cycles and 4,000 MB make a cycle worth 200 bytes. A merge that takes
10,000 cycles longer has to save more than 2 MB.

**The kernels beside an option count too,** if it changes what they store, and so do the
CPU's copies.

With `--no-benchmark_fusion` nothing is priced: each merge that runs and does not move
more DRAM is done.

## All at once: `--exact_fusion`

Merging step by step can miss the best set of kernels: `a b` may lose, though
`a b c` would win. The solver takes the whole program at once.

1. **List** kernels that the program could have. The list starts with those after the
   takes. A listed kernel grows by one merge, copy or move at a time.
2. **Choose** the set with the least sum, the CPU's copies included: each op is computed,
   whatever a kernel reads is stored, and no kernels wait for each other. This is a 0/1
   program, solved by HiGHS.
3. **Grow only what can matter.** The same program with parts of kernels allowed is solved
   in a fraction of a second, and tells how far each kernel is from being of use. Those
   within 1 % grow, until it gets no better.
4. **Once more around the choice,** where each chosen kernel is also listed without one of
   its parts.

Example: a Sinkhorn step, `x = softmax(x) + eps; x / (x.sum(-2) + eps)`. Step by step the
`add` joins the softmax, as both keep the rows. The solver starts there too. In step 4 it
finds the `add` in the kernel of the sum and the division, which is 6 % better for
`[1024, 4, 4]`.

**When to use which:** step by step for every compile. The solver for a release build of one
model, and to see how far step by step is from a better set.

By its prices the solver is never worse, but takes longer. It ends when its work is used
up: it plans at most eight times the ops that step by step planned, or 60,000 if that is
more. Then the best set so far stands, and the log says so. A better kernel is missed if
each step towards it costs both cycles and DRAM.

## Several programs of one model

A prefill and a decode share weights. The programs are fused in order, and a later one reads
the weights as an earlier one stored them: the joined weight of a stack through a slice.

## What it writes

Each file's content is in [reports.md](reports.md).

| File | Holds |
|---|---|
| `kernels.txt`, `kernels.json` | the kernels with tile, passes and price, and why each merge that was tried was not done |
| `fused.txt` | the program with its kernels |
| `decisions.json` | the ops of each kernel and its tile |

`--replay_decisions FILE` makes the kernels of an earlier compile instead of searching, for
comparing two states of the compiler on the same kernels.

## Where things are

| Module | Does |
|---|---|
| [mod.rs](mod.rs) | `fuse`: runs the steps |
| [groups.rs](groups.rs), [writes.rs](writes.rs) | which kernel holds which op, and what must run ahead of what |
| [take.rs](take.rs) | moves for loads and stores |
| [merges.rs](merges.rs), [greedy.rs](greedy.rs) | the options, and which wins |
| [exact.rs](exact.rs), [ways.rs](ways.rs), [cover.rs](cover.rs) | the solver: its list and its choice |
| [price.rs](price.rs), [choose.rs](choose.rs) | the cost of a kernel, and the better of two |
| [extract.rs](extract.rs), [lift.rs](lift.rs) | a group as a small module, its slices and pads at the inputs |
| [relations.rs](relations.rs), [loops.rs](loops.rs), [shape.rs](shape.rs) | one loop shape for all its ops |
| [stack.rs](stack.rs), [earlier.rs](earlier.rs) | stacked linears, and weights that an earlier program stored |
| [commit.rs](commit.rs), [names.rs](names.rs), [placed.rs](placed.rs) | the kernels in the program |
| [replay.rs](replay.rs) | the kernels that a record names |
| [report.rs](report.rs), [plan_table.rs](plan_table.rs), [history.rs](history.rs) | the reports |
| [handover.py](handover.py), [replay.py](replay.py) | what Python does around it |

The tests are in [test/codegen/fusion](../../../../test/codegen/fusion/README.md). After a
change, also run `random_programs.py` there: it compiles random small programs and reports
the ones that fail.
