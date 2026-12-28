# Kernel-fusion tests

Pattern tests of kernel fusion and of what is built from its kernels, on Voyager. Each test compiles a small model of model-level ops, close
to a real model's own code, end to end.

**A test's docstring says what it checks:** the rule, the example, the expected
outcome and why. The cases of a parametrized test carry the rule and the
example in their ids. Rule names like `R2.4b` are the tests' own; the first
digit is the file's.

| File | What it covers |
|---|---|
| `test_fusion_1_no_anchor.py` | pointwise chains, readers merged across a transpose |
| `test_fusion_2_anchor.py` | prologues, epilogues and ops beside a GEMM, conv, GEMV, SpMM-corrected GEMM, norm or softmax; a training step's norm statistics; pools in a conv's tail; split K |
| `test_fusion_3_reductions.py` | row reductions and reductions to one value inside a group; siblings sharing a load |
| `test_fusion_4_two_anchors.py` | one matrix op per kernel, flash attention, sibling stacking |
| `test_fusion_5_layout.py` | views, head splits, transposes and repeats, cats and slices, moves done by a load or lifted to it, reads across an in-place write |
| `test_fusion_6_special.py` | outlier quantize, cache writes, `cond` branches |
| `test_fusion_7_merge.py` | host ops, cycles, group size, fit |
| `test_fusion_8_speed.py` | the priced decision and the predicted cycles against the Sphinx SoC RTL |
| `random_programs.py` | no test: compiles random programs and reports the ones that fail |

```
python -m pytest test/codegen/fusion
python -m pytest test/codegen/fusion/test_fusion_2_anchor.py -k <name> -s
```

## Random programs

```
PYTHONPATH=test/models python test/codegen/fusion/random_programs.py OUT \
    --seconds 600 --workers 16
```

A seed gives a program of a few ops, compiled and checked as in the tests. Each
kind of failure is reported once, with the fewest ops that still show it;
`--only SEED` runs one program alone. Run it after a change to fusion, the
planner or a transform, from another `--seed` each time. A bug it finds becomes
a pattern test.

## How the tests compile

This section and the next are about files 1 to 7. The others compile priced, as
the compiler does by default, and say what they check in their docstrings.

Each test builds its model in bf16 as the one stage of a `Program`, quantizes it
under its scheme, lowers it with `Program.transform` (NHWC convs) and compiles
it with `Program.compile`.

**Fusion runs unpriced, `--no-benchmark_fusion`:** a merge stands when the
hardware can run the merged kernel, some tiling fits, and it moves no more DRAM
than its sides apart. One that moves more is refused ("DRAM"). So which ops
share a kernel does not depend on what a cycle is worth in DRAM bytes.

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
- BF (bf16) and F8 (FP8 per-tensor) at 64x64. A test that names no scheme runs
  BF.
- MF4 (MXFP4, block 32) at 32x32, training only. Training under F8 uses delayed
  scaling and e5m2 gradients.
- Every scheme gets a 2 MiB scratchpad in 16 banks. A test that must cut a tile
  or split K shrinks it (64, 128 or 256 KiB) and says so.

## The checks

**1. Numerics.** The compiled graph's results, and every input and buffer the
uncompiled graph writes in place (a training step's gradients, a delayed
scaling's amax history), match the uncompiled graph's by the `--debug` check's
rule (the top-level README): the worst 16 x 16 tile of each result stays within
0.2 of its RMS, or within 1e-3 when the graph computes in float32 or wider and
nothing is quantized. Wide integers, bool and the outlier matrix are exact.

**2. Grouping.**
- The ops the test names share one kernel; "all" means every op but layout ops,
  cats, host data ops (pad, im2col, unfold) and ops on the host.
- The refusal it names is on the record in `kernels.json`, with its check and
  phrase ([the names](../../../src/voyager_compiler/codegen/fusion/reports.md)).
- Every pair of ops that could share a kernel does, or is refused for a named
  reason: a producer and its reader, and two readers of one value, looked at
  through the ops that only rename elements. No refusal is for "cost".
- Where a test states a pass list, the kernel runs in it. Where it says that
  nothing is copied on the host, no op outside the kernels moves DRAM bytes but
  a move whose value is a result.

**3. DRAM bytes.** Each kernel reads the inputs that the graph gives it, each at
least once and, in one step, at most once per order its views read it in; it
writes each result once. A slice reads its part, a broadcast its source, a
padded input its source. Not checked where the sizes are not in the graph:
stacks, flash attentions, outlier quantizes, sparse GEMMs, `cond` branches.

**4. Price.** The estimator counts the cycles and DRAM bytes that the cost model
priced each kernel at, to the last one, but in a `cond` branch. This holds in
all files, as the helper that compiles checks it.

## Speed: `test_fusion_8_speed.py`

These compile priced at the Sphinx SoC's geometry (`SPHINX_SOC`) and compare
the decision with the mapping that the SoC RTL measured as faster
(`sims/vcs/run_soc.py`). Its testbench moves DRAM data at no bus cost, so its
cycles count passes, overlap, tiles and dispatches, not DRAM traffic.
