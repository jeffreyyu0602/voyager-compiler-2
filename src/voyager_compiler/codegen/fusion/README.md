# Kernel fusion: which ops share a kernel

A **kernel** is one loop over tiles that loads, computes and stores. Two ops in one kernel hand the tile over on chip,
which saves a store and a load. Fusion decides which ops share a kernel. It runs first in `compile()`: the program goes
in, and comes out with its ops in kernels, each with its plan. It is the same for every target; what a kernel can hold
and what it costs is the backend's answer (section 4).

**A rule that is not here does not exist.** Change the rule first, then the code, which refers to the numbers. The order
is program order wherever none is given, so the same program always gives the same kernels.

## How it works

```
program
  ├─ transform(): slices move up, repeats become views                       (section 0)
  ├─ MOVES:   each op is a kernel; a load, a store or the host does each move   (1)
  ├─ FUSE:    list the options → try each → price rivals → the best one wins → again, until none is left   (2)
  ├─ MOVES:   decided again for the merged kernels   (1.9)
  └─ COMMIT:  write the kernels into the program                             (3)
```

"Can this group run, and at what cost?" is always answered by the planner (4). Prices decide everything else (5).

Example: `silu(x @ w) * u`, `x [1, 256, 512]`, `w [512, 1024]`, `u [1, 256, 1024]`, bf16 on a 64 x 64 array.

| Kernels | Cycles | DRAM |
|---|---|---|
| `matmul`, `silu`, `mul` | 38,722 + 16,673 + 24,865 = 80,260 | 4.5 MB |
| `matmul silu`, `mul` | 39,362 + 24,865 = 64,227 | 3.4 MB |
| `matmul`, `silu mul` | 38,722 + 24,865 = 63,587 | 3.4 MB |
| `matmul silu mul` | 41,392 | 2.4 MB |

1. **Moves:** three kernels, and no move between them.
2. **Fuse:** a matrix op with its readers comes first, so `silu` joins the `matmul`. Then `mul` joins both. Each merge
   beats the kernels apart.
3. **Commit:** one kernel; there is still no move. If the program also returned `x @ w`, it would be the same kernel with one more store.

| Word | Meaning |
|---|---|
| matrix op | a GEMM (`matmul`, `linear`, also of one row) or a conv. A 1x1 conv counts as a GEMM |
| pointwise op | works element by element, with float casts, `quantize` and `dequantize`; not `quantize_mx`, a *block quantize* |
| simple quantize | a `quantize` or `dequantize` with one scale and no random rounding |
| view | moves no element, such as `reshape`, a contiguous `clone`, a permute of dims of one element |
| move | a slice, permute, constant pad, repeat or cat. A slice from a start that is computed is an op of the host |
| moved alike | an op's operands take the op's move. Tables, single elements and dims of size 1 stay. No move passes a `quantize` or `dequantize` that is not simple |
| host | the CPU: runs what no kernel holds and copies in DRAM each move that no load or store takes |
| constant | a stored value no program writes; two are the same if their values are |

## 0. Before: `transform()`

- **0.1 A slice moves up** over pointwise ops, norms, softmaxes and reductions over other dims, and views, if each way
  leads to an input, a constant or a value with several readers; behind a norm, softmax or reduction it may end
  anywhere. So only the rows that are read are computed. Example: `norm(x + r)[:, -1:]` → `norm(x[:, -1:] + r[:, -1:])`.
  One of integer sums ends behind their `dequantize`: they cannot be read back from a tile, so the pass that makes them
  decodes them.
- **0.2 A crop of what padding added** moves down over the ops that keep the rows, nearer to a store. One to less than a
  vector stays right behind its matrix op, or behind the `dequantize` of integer sums. A quantize by blocks keeps the
  rows if its blocks lie along them; a crop of zeros stays ahead of it, where a pad for the next GEMM can undo it.
- **0.3 A `repeat`** becomes an `expand` between views, a `select` a slice and a view.
- **0.4 Rows are padded to the next number that the unit takes well** (`Backend.takes_rows`): those of a GEMM and the
  tokens of a self-attention in whole array sides, those of a norm or softmax one by one. A loop takes equal blocks,
  so with some numbers only blocks remain in which the unit waits. Examples on Voyager, 64 x 64:
  - **GEMM:** a block shorter than the side waits for the next weights, and the sums of more than 1,024 rows do not
    fit. 3,093 = 3 x 1,031 rows get 3,136; 1,500 = 2 x 750 stay.
  - **A GEMM whose rows a softmax reads** can share a kernel with it if whole rows fit on chip, so its blocks have
    few. 4,336 = 16 x 271 rows of 4,336 numbers get 4,352 = 64 x 68. The columns it is padded by get minus infinity
    from a mask that is added: a kernel cannot pad what it computes.
  - **Norm, softmax:** the row is needed whole, so a tile cuts only the rows, and a step with few of them waits for
    the CPU. 281 rows of 2,048 numbers in bf16 get 282, 3 x 94. On Trainium 3,482 = 2 x 1,741 rows of 3,072 do not
    all fit, and get 3,584 = 28 x 128, as in the GEMMs beside them.
  - **Self-attention:** a step needs scores enough to outlast the CPU, too. 8,740 tokens get 8,832 = 23 x 384, not
    8,768 = 137 x 64.
  The pad stands ahead of the first GEMM, the crop behind the last (0.2).
- **0.5 An op on constants alone** is computed at compile time, in the dtype that the model computes it in, and rounded
  once, where an op of the program reads it. Example: between which pixels each pixel of a resized image lies. An
  `expand` is not computed, as its copies would have to be stored, nor what a unit computes behind it; what no unit
  computes is, else the CPU would do it in every run. Example: the cosines of a grid's rotary angles.
- **0.6 An attention with too little work for the array** (`Backend.takes_attention`) is written out as products and
  sums: `(q * k).sum`, softmax, `(p * v).sum`. The array needs a step for each set of keys, however few its queries and
  keys are; the vector unit takes many sets in a tile. Example on Voyager: 100,096 sets of 25 keys, one query each, take
  100,096 steps of the array. One query for each of 4 heads over the 1,024 keys of a decode stays an attention, as does
  one with a causal mask, codebooks or a cache whose newest tokens are kept apart. Voyager compares the time of the
  products with that of the CPU for one step; Trainium asks its planner for the price of both forms.
- **0.7 An additive mask that the model holds** and that hides from each query the keys behind it, and no other, is no
  operand: the attention is causal, so its kernel skips those keys.

## 1. Moves

A move is done by the **loads** of the kernels that read the result, each for itself; by the **store** of the kernel
that computes the value, once for all; or by the **host**, with a copy in DRAM, unless the result can be read where the
value lies (5.2). A store can only slice and permute. At first the host does every move but those of 1.1 and those
between the ops of 1.6. Then loads and stores take over what gets cheaper by it (2.18).

**The start**
- **1.3** Each op that a unit computes is a kernel (4). **1.4** The host runs the others, which never join one.
- **1.5** A flash attention shares its kernel with moves alone. So does the backward of one in a training step.
- **1.6** Ops that have to share a kernel (4) start as one.
- **1.2** Each branch of a `cond` is fused on its own. Around it, the `cond` is an op of the host.
- **1.1** The programs of a model are fused in turn. If a weight lies in an earlier one's stack (2.7), the loads do all
  moves of it, whatever they cost.

**The steps.** Who takes a move, but for a cat, also takes those ahead of it, back to a cat, a store's result or what no
move makes. An option that can run beats one that cannot, whatever it costs.
1. **1.8 Each move but a cat, for all kernels behind it:** by their loads, or by the store if that is cheaper. Either
   way the loads do the moves in between; only if the store wins and a cat is among these, the host keeps them. On a tie
   the store wins if several kernels read the computed value, moved or not, its own kernel included. Slices of one value
   are one move if nothing else reads it outside its kernel. All moves that no store has by then are asked a second
   time, as one answer can change another.
2. **1.13 Each load, for its own kernel:** all that the host still does ahead of it. Else input by input: all moves
   in a row, all but the first, all but the first two, and so on. The first that is cheaper counts; then it starts anew.
3. **1.12 Each cat that kernels read, also moved, and that none stores yet:** all of them load the pieces, or one of
   them does and stores the joined value for the others. Each does the moves behind the cat itself. Each reader is tried
   as the one that stores, the last one first, then all, each option against the best so far.
4. Step 2 again, now also for the moves ahead of the pieces.
5. **1.14 Each store:** the slices and permutes that the host still does behind it, the last one first, each alone.

**1.9 When:** ahead of the merges, and again after them. The kernels of the solver get their moves by 2.22.
- **Ahead,** a load or a store has to be 1 % cheaper than the host, and in step 3 than the best option so far, as merges
  still change the tiles. Between store and loads any gain counts; only if a single kernel reads the value, the store
  also has to move 1 % less DRAM than the load.
- **After,** any gain counts. First the host gets all moves back, but for 1.1's and those between two ops of a kernel. A
  kernel that has no plan then keeps all moves around it. What one kernel keeps, all that have it keep.
- **Without prices** both rounds take the first option that runs and moves no more DRAM (5.3), in this order: the store,
  the loads; all readers of a cat, the first alone, the second alone. No margin and no tie counts.

**What is stored where**
- **1.11** What a load moves is there for its kernel alone. For all other readers the host does it, too. Only a cat is
  stored for them, by the first kernel that has it.
- **1.15** A store writes parts of a value instead of the value only if it does all that is read of it outside. Else it
  writes the value whole, and slices are read there; one with a step is copied by the host. Linears stacked end to end
  are written as one if all their results are stored.
- **1.16** A piece of a cat of the host is stored right into the cat, and the host copies the others. It lies in the
  first cat that can hold it: of one dtype, and with the piece readable there in all its shapes. Only what a kernel or
  the host computes anew lies there: no input, constant or cache, no result of a `cond` or a scatter of blocks, and no
  linear that is written as one with others (1.15).
- **1.10** Equal ops of one kernel are done once, but not random ones: `(x.t() + y) * (x.t() + z)` loads `x` once.

## 2. Fuse

| Option | Example | |
|---|---|---|
| a kernel with one that reads its value | `linear`, `relu` behind it | 2.1 |
| a kernel with all that read its value | `s = x * 2` with `s + a` and `s + b` | 2.1 |
| two kernels that read the same elements | `x * 2` and `relu(x)`: one load | 2.1 |
| two linears on one input, as one with both weights | `gate(x)` and `up(x)` | 2.4 |
| a cheap op computed again in each kernel that reads it | `x * 0.5`, read by two linears that do not stack | 2.8 |

**Which options there are**
- **2.1 Merges.** A kernel with one that reads its value; a kernel with *all* that read one of its values, at once; or
  two that read the same elements of a value that is no constant. What others read too is stored as well. A table and a
  value of one element link nothing.
- **2.2 Views and moves between two kernels** link them and go inside. A CPU op does not link, nor a pad that cannot go
  to the inputs (6.3). A move of the host that several of the kernels read stays outside.
- **2.3 The order:** a matrix op with its readers first, then what saves the most DRAM, then a merge ahead of a copy.
- **2.8 Copies.** A pointwise kernel that several kernels read, and the host does not, may be computed again in each: in
  all or none.
- **2.9 A copy behind a move,** behind a pad only as in 6.3, computes only what its reader needs, on operands moved
  alike. Example: `exp(s.t())` with `s = x * 0.5` → `exp(x.t() * 0.5)`. An op read in slices inside one kernel is tried
  both ways: computed once, and again for each slice.
- **2.10 At the end,** two kernels that hold copies of one value are tried as one.

**Stacking linears**
- **2.4 Two linears on the same input** become one with both weights, if dtypes, layout, unit and arguments are the same
  (a missing bias counts as zeros) and neither reads an outlier matrix.
- **2.5 The weights interleave** in blocks (one vector) if a pointwise op reads both results and the block divides their
  width; else they follow each other. A stack can take a third linear; then all follow each other, if that is
  cheaper. Example: `silu(gate) * up` interleaves; `q`, `k`, `v` do not.
- **2.6 One linear read in equal parts,** as by `chunk`, counts as that many linears; it is also tried as one.
- **2.7 A constant weight is stored once,** with its scale; a joined bias is stored anew. If another reader or an
  earlier program needs it alone or stacked otherwise, it is not stacked. Weights that are written are joined at run
  time.

**What may not merge**
- **2.12 No cycle:** no value may leave the kernel and come back through another kernel, op or move. Outside, a kernel
  is one step: its results wait for all it reads. **No read crosses a write** to its buffer, an update in place
  included. So a `clone` that something reads behind a write to what it copies is a copy, made where it stands; any
  other one is a view.
- **2.14 One matrix op per kernel.** Ahead of it only pointwise ops, reductions and a block quantize; ahead of a conv
  larger than 1x1 nothing.
- **2.15 A reduction to one element** is read by nothing in its kernel: it is ready only on the last tile.
- **2.16 An outlier quantize** ends its kernel and never joins a matrix op.
- **2.11 Everything else may merge,** if the planner can plan it. There is no list of patterns.

**Which option wins**
- **2.17 Rivals,** options that want the same kernel, are compared over all kernels they touch. If the winner takes a
  further kernel, that one's options are compared too.
- **2.18 An option must beat its kernels apart** (5.1), the host's copies included. A kernel beside them counts too if
  it then stores a value in another place.

**With the solver** (`--exact_fusion`)

Merging step by step can miss the best set of kernels: `a b` may lose, though `a b c` would win. The solver takes the
whole program at once. By its prices it is never worse, but takes longer: it is for a release build of one model, and to
see how far step by step is from a better set. Example: a Sinkhorn step, `x = softmax(x) + eps; x / (x.sum(-2) + eps)`.
Step by step the `add` joins the softmax. The solver finds it in the kernel of the sum and the division, which is 6 %
better for `[1024, 4, 4]`.
- **2.21 All kernels at once.** Instead of one option after another (2.3, 2.17) it takes the set of kernels with the
  least sum (5.1), the host's copies included: a 0/1 program, solved by HiGHS. All else is the same: who does the moves
  ahead of it (1.9), what may merge, how linears stack, the prices.
- **2.22 Its list of kernels** starts with those ahead of the merges. Each grows by one merge, copy or move at a time,
  if it is within 1 % of its own cost of the best choice, of the fastest or of the one with the least DRAM; at most 8 at
  once around an op. A step that is worse than its parts in time and in DRAM is dropped. The kernels of 2.17 are in the
  list, as they are after 1.9, so the choice is never worse than theirs; but a better kernel that no such step leads to
  is missed. Around the choice each chosen kernel is also listed without one of its parts: an op of a first kernel, or a
  move of its load or store.
- **2.23 It stops** when no round of growth betters one of these three by 0.01 % and no new choice is better by 0.1 %, or
  when its work is used up or 200,000 kernels are listed; then the best set so far stands. One question holds at most
  12,000 kernels. Its work are the ops of the kernels it plans: 8 times those of greedy, or 60,000 if that is more, half
  of them before the first choice.

## 3. Commit

- **3.1 A kernel stands** where the last op stood that it computes, whatever its store moves; its readers follow.
- **3.2 Views stay outside,** so a value and its view are stored once.
- **3.3 An outlier matrix** has the tiles of the first matrix op that reads it; the others keep that cut, in every trial
  too.
- **3.4 The `cond` that writes a chunk into a cache,** also one whose result is copied back into it, moves behind the
  last reader of the old contents.
- **3.5 The kernel written is the kernel tried.** If a kernel has no plan when all merges are done, the CPU runs its ops,
  and a warning names them. The compile stops only if the CPU cannot run one of them, as an op of a backend's own.
- **3.6 The result:** a `voyager.kernel` for each, its plan beside it, a name and its cost as labels, stacked weights as
  new parameters.
- **3.7 A kernel with a plan that cannot be written** is a case that the compiler has not built. Fusion then starts again
  and makes no kernel that holds its ops, or their like in other layers. A warning names them, and 3.5 holds for what is
  left alone.

## 4. What fusion asks the backend

| Question | Function | |
|---|---|---|
| Does a unit compute this op? | `has_unit(op)` | 1.3, 1.4 |
| Can the CPU run this op, if no kernel of it has a plan? | `cpu_has(op)` | 3.5 |
| Which ops must share a kernel? | `must_share(program)` | 1.6 |
| May these ops share a kernel, by their kind? | `may_share(kernel)` | 2.14, 2.16 |
| Can this kernel run, with which plan, at what cost? | `plan(kernel, options)` | every trial |
| What does the host take for this op? | `host_cost(op)` | 5.2 |
| In which block do weights interleave? | a constant | 2.5 |

- **4.1 The options:** a given tiling or cut; for a part of a larger tensor, how many elements lie together in DRAM and
  how far on the next ones start; what a cycle is worth (5.1); and the share of outliers that calibration saw.
- **4.4 A case that is not built** is not merged, and its reason is recorded ([reports.md](reports.md)). It never crashes.

## 5. Price

- **5.1 The least sum wins.** A cycle has one price in a program: 1 % of the program's cycles is worth
  `--latency_weight` (5) per cent of its DRAM traffic. Both totals are of the program with nothing fused, each op a
  kernel and each move a copy of the host; they are taken once. Of several options the one with the least `price x
  cycles + DRAM bytes` wins, then the faster, then the first. So are tiles, merges and copies chosen; for moves section
  1 says what wins. Example: 100 M cycles and 4,000 MB make a cycle worth 5 x 40 = 200 bytes, so a merge that takes
  10,000 cycles longer has to save over 2 MB. The branches of a `cond` take the price of their program. A kernel outside
  of a program, and the kernels that the totals are taken of, are planned as if the DRAM were always busy.
- **5.2 The host's copies** count for the option that causes them; one that is made anyway counts for none. Each reads
  its parts once and writes them once; what short pieces take is the backend's to say. A view is free, and so is a slice
  whose elements lie next to each other and that is read in place; so is a cat's piece that a kernel stores into its
  place.
- **5.3 Without prices** (`--no-benchmark_fusion`) the first option that runs and moves no more DRAM is taken, copies
  last.

## 6. Moves go to the inputs of a group

Permutes and pads inside a group go to its inputs, where loads do them. An op is passed only if nothing
else reads it, and only if the move gets all the way.
- **6.1 A permute passes** pointwise ops, a block quantize with its axis renamed, and views it can be split around.
- **6.3 A pad passes** views, repeats and pointwise ops of one operand that keep the fill.

Example: `relu(x).t() + y` → `relu(x.t()) + y`.

## 7. One loop shape

- **7.1 The loop is that of** the matrix op, or a norm, softmax or pool that opens the kernel; else of the largest value
  the kernel ends in: a result, or what a reduction or block quantize reads. It grows if a larger value reads it
  repeated, and is split where an input reads it in parts that nest.
- **7.5 An op may read an input** in loop order, broadcast, repeated, or in one other order.
- **7.6 The result that sets the loop** is read whole or in slices. A result of the kernel may lie in
  another order of dims than the loop; its store permutes.
- **7.7 Operands of the matrix op,** ops ahead of or beside it, and what is computed from reduced values have shapes of
  their own.
- **7.8 The ops are rewritten** to the loop shape; views move out of the kernel. An op that cannot be rewritten keeps
  its shape, between two reshapes.
- **7.9 Views of inputs that cut one dim in ways that do not nest** stay outside: 12 rows seen as 3 x 4 by one factor and
  as 4 x 3 by the other are one loop of 12.

Example: with `y = linear(x)`, `y + y.t()` is refused, since its tile would have to be read in two orders; `x + x.t()` is
not, one of two loads of `x` permutes.

## What it writes

Each file's content is in [reports.md](reports.md).

| File | Holds |
|---|---|
| `kernels.txt`, `kernels.json` | the kernels with tile, passes and price, and why each merge that was tried was not done |
| `fused.txt` | the program with its kernels |
| `decisions.json` | the ops of each kernel and its tile |

`--replay_decisions FILE` makes the kernels of an earlier compile instead of searching, for comparing two states of the
compiler on the same kernels.

## Where things are

| Module | Does |
|---|---|
| [mod.rs](mod.rs) | `fuse`: runs the steps |
| [groups.rs](groups.rs), [writes.rs](writes.rs), [check.rs](check.rs) | which kernel holds which op, what must run ahead of what, and what may be one kernel |
| [take.rs](take.rs) | moves for loads and stores |
| [merges.rs](merges.rs), [greedy.rs](greedy.rs) | the options, and which wins |
| [exact.rs](exact.rs), [ways.rs](ways.rs), [cover.rs](cover.rs) | the solver: its list and its choice |
| [price.rs](price.rs), [choose.rs](choose.rs) | the cost of a kernel, and the better of two |
| [extract.rs](extract.rs), [lift.rs](lift.rs) | a group as a small module, its slices and pads at the inputs |
| [relations.rs](relations.rs), [loops.rs](loops.rs), [shape.rs](shape.rs) | one loop shape for all its ops |
| [stack.rs](stack.rs), [earlier.rs](earlier.rs) | stacked linears, and weights that an earlier program stored |
| [commit.rs](commit.rs), [names.rs](names.rs), [placed.rs](placed.rs) | the kernels in the program |
| [replay.rs](replay.rs) | the kernels that a record names |
| [report.rs](report.rs), [report_text.rs](report_text.rs), [plan_table.rs](plan_table.rs), [history.rs](history.rs) | the reports |
| [handover.py](handover.py), [replay.py](replay.py), [python.rs](python.rs) | what Python does around it, and what it holds of the result |

The tests are in [test/codegen](../../../../test/codegen/README.md). After a change, also run `random_programs.py` there:
it compiles random small programs and reports the ones that fail.
