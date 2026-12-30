## 9. Names and reports

**9.1. A kernel's name** comes from its first matrix op or norm, else from its first op that is no view, permute or
leading `dequantize`: the name of its weight without `_weight`, if it has one, else its own; then `_fused` if the kernel
holds more than one op, moves included. A stack is `<first linear>_stacked`, with the constants `<that>_weight`,
`_bias`, `_weight_scale`. A name in use anywhere in the program, its `cond` branches included, gets `_1`, `_2`; trials
use up none. Example: `dequantize`, `add`, `relu` is `add_fused`.

**9.2. `kernels.json`,** and the same as text in `kernels.txt`: `{"kernels": [...]}`, one entry a kernel in program
order, those of a `cond`'s branches where it stands, and `"copies"`: the `count`, `pred_ms` and `dram_mb` of the moves
that the host does. With a replay also `"replay"`: the counts `kernels` and `replayed`, and `fallback`, a list of
`anchor` and `reason`.

| Key | Content |
|---|---|
| `name`, `in_branch`, `ops` | 9.1; whether it is in a branch of a `cond`; the names of its ops, without views and moves |
| `grid`, `steps` | the steps of each loop; the steps of all loops multiplied |
| `tile_sizes`, `slots` | by buffer: the tile's shape; the number of slots |
| `buffers` | by buffer: `kind` (`input`, `output`, `scratch`), `dtype`, `logical_dtype` (the stored one, null if the same) |
| `bank_groups` | lists of the buffers that share banks, or null |
| `passes` | each with `units` (`matrix+vector`, `host`), `runs_when` (`every step`, `last K step of each tile`), `count`, `ops`, `reads`, `writes` |
| `pred_ms`, `dram_mb`, `apart_ms` | predicted time and traffic; the time of the kernels apart its last merge was held against, or null |
| `refusals` | each with one of its ops on a side: `section`, `first`, `second` (op names joined by ` + `), `check`, `detail`. `section` is `rejected` (`cycle`, `buffer write`, `stored weight`, `membership`, `legal passes`, `fit`, `cost`, `DRAM`) or `not_built` (`iteration space`, `copy behind a view`, `CSR tiles`, `legal passes`); the tests hold the phrases |
| `merged_with_next` | `no: <check>: <detail>`, the last refusal between it and the next kernel; `no: never paired`; null for the last |

**9.3. `decisions.json`,** written by every compile, for the main programs without `cond` branches:

```
{"version": 1, "programs": [{"name": "prefill", "kernels": [
  {"anchor": "layers_0_mlp_gate_proj_stacked_fused",
   "members": [{"name": "gate_proj", "scope": "layers.0.mlp.gate_proj", "target": "aten::linear", "index": 0}, ...],
   "stack": {"linears": [0, 1], "block": 64},
   "tiling": {"kind": "matrix", "tile_sizes": [...], "grid": [...],
              "loop_orders": [...], "loop_blockings": [...], "loop_partitionings": [...]}}]}]}
```

- **A member** is an op, move or view of the program as fusion received it: its module (`scope`, or null), its op, and
  its place among the ops of that module and op. `name` is for people. What was copied, also a move that several loads
  do, is a member of every kernel that holds a copy.
- **A stack** is recorded as the linears it was made from: `stack` gives their places in `members`, in the order of the
  stack, and the block, null if they follow each other. One linear with a block is 2.6. No stack, no key.
- **A tiling** is `matrix` as above; `grid` with `tile_sizes` and `grid`; or `attention`, with no more keys. `search` is
  only read: the kernel's own search tiles it.

**9.4. Replay** (`--replay_decisions`) comes right behind the kernels that must share (1.6), ahead of all moves. Each
recorded kernel is built from its members, through the checks but without a price, with exactly the moves on record, and
planned at its tiling: the tile is taken, the steps follow from the kernel's own size; a tile that does not divide a
loop is a fallback. It then takes part in no move, merge or copy. The slices that split a stack are no members: they are
decided as in 1.8. **A kernel counts as replayed only if it holds exactly the recorded ops, moves, stack and tiling;**
views are not compared. Any other, and every flash attention, is left to the normal phases and listed as a fallback with
the reason.

**9.5. What each new op stands for.** Every op that fusion makes names the op or linears it was made from, for tests and
replay. It also names the value it equals, if there is one, for the `--debug` check: a part of a stack equals the old
linear's result, a kernel's result the op's. A copy in another shape (2.9) equals none. Other ops keep theirs.

**9.6. A warning** names each op of the CPU that no backend knows, such as `roi_align` of torchvision. It also names one
whose kind a unit computes, only not in this form, if it takes 1 % of the program's cycles or more. Example: a GEMM in
float32.
