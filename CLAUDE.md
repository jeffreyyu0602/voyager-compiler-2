# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## What this is

The Voyager Compiler lowers **PyTorch models onto Voyager-generated DNN
accelerators**, and onto Trainium as a second backend. It ingests a model,
extracts a static graph with PyTorch 2 Export (PT2E), applies custom
quantization, then lowers through fusion, tiling and bufferization to each
backend's output: a **Protocol Buffer** IR (`voyager_ir.proto`) for Voyager, NKI
kernels for Trainium. The FX `GraphModule` stays *executable* throughout, so
every stage can be numerically verified against the original.

## Environment

- Python ≥ 3.10, pinned deps in `pyproject.toml` (`torch==2.13.0`,
  `torchao==0.17.0`, `transformers==5.22.2` — versions are load-bearing).
  Install editable: `pip install -e .`
- LLM paths download gated HF checkpoints (e.g. `meta-llama/Llama-3.1-8B`) and
  datasets (`wikitext`) — needs network + HF auth.

## Common commands

**Run the compiler end-to-end:**
```
python scripts/compile_model.py <model> <quant+compile flags> --model_output_dir <dir>
```
`<model>` names a family in `scripts/models/` (registry in its `__init__.py`): a
`torchvision.models` name, `bert`, `vit`, `clm` for a causal LM
(`--stage prefill|decode|training`), or a model built from
`scripts/models/configs` with `--random_weights`. `driver.py` calibrates,
converts, runs `transform()` then `compile()` on each program and writes the
backend's output; `--debug` compares the compiled programs' outputs with the
converted graphs'.
`--target trn2|trn3` compiles for a Trainium core. Known-good flags per scheme
are in `test/models/voyager.py` (`SCHEME_ARGS` / `COMMANDS`).

**Compilation CI** (`--check numerics`, the default, passes an entry when it
compiles, its numerics check holds and its programs form one connected program;
`--check baseline` replays recorded fusion and tiling decisions and compares
`model.txt` and predicted cost):
```
python test/models/voyager.py <output_dir> --jobs 8 --threads 4
python test/models/voyager.py <output_dir> --only llama --only resnet18/INT8
python test/models/voyager.py <output_dir> --check baseline --decisions <dir>
python test/models/voyager.py --list            # print the argv of each command
```
`test/models/trainium.py` is the Trainium CI (see `backend/trainium/README.md`).

**Unit tests** (pytest, CPU only; each compiles end to end through `compile()`):
```
python -m pytest test/codegen
python -m pytest test/codegen/fusion/test_critical_kernels.py -k <name> -s
```

**Benchmark sweep** (37 prefill + 37 decode Llama design points; the measure for
any change to the compiler's models or lowering):
```
python benchmarks/runner.py          # -> results/<time>-<commit>[-dirty]/
python benchmarks/claude/gen_diff.py --out <diff>.md \
    --old <prev>/results.xlsx --new <new>/results.xlsx \
    --old-tag <parent> --new-tag <commit>
```
Each run writes `provenance.txt` before the first compile; check it before
comparing two runs.

**Formatting:** `python -m black --line-length 80 --target-version py312 <file>`

## Architecture

**The spine is `pipeline.py`:** `transform()` then `compile()`, both in place on
an FX `GraphModule`. Read it first. `program.py` runs them over all stages of a
model (prefill, decode, ...) as one connected program.

1. **Quantize** (before `transform`): the PT2E flow, `prepare_pt2e` →
   calibration → `convert_pt2e`, configured by a `Quantizer` built from
   `QuantizationSpec`s.
2. **`transform()`** (Python): the graph passes in strict order (decompose, fold
   quantize/dequantize, pad, the backend's own rewrite with its layouts). No
   fusion and no tiling.
3. **`compile()`** (Rust): `Backend.compile` imports the graph into the IR,
   fusion groups it into kernels and asks the backend's planner for each one's
   best tile and price, and bufferization writes the loop nests. Then Voyager
   adds waits and addresses and writes `model.txt`; Trainium writes NKI.

**Packages.** Each exposes its API from its `__init__.py`; import from the
package, not the module inside it.
- `quantization/`: PT2E flow, fake-quant ops, quantizers.
- `ops/`: the `quantized_ops` torch.library. Importing it registers the ops; the
  root `__init__.py` does that first.
- `codegen/`: what all backends share, by stage: `transform/` (graph passes),
  `ir/` (the IR and its interpreter), `fusion/`, `planning/` (the steps of a
  planner that both backends take), `bufferize/` (the loop nests).
- `backend/`: one folder per target, with its ops, layouts, planner, cost model
  and output. `hooks.py` holds `Backend`, a target's hooks in Python; the Rust
  ones are in `codegen/backend.rs`. Voyager's latency and DRAM report is in
  `voyager/estimate/` and `voyager/report/`. `gpu/` lowers to GPU GEMMs and uses
  neither `transform()` nor `compile()`.

READMEs explain the algorithms. The rules of fusion and of each planner are in
their `README.md`: a rule that is not there does not exist, so change it there
first, then the code.

**Invariants:**
- `codegen/` never imports a backend; a backend's rules reach it through hooks.
- `model.txt` has three rules (read before touching `backend/voyager/emit.rs`):
  storage is declared once and every use is a reference, so an op that only
  names something (`subview`, a view, `get_attr`) is not emitted; compute is
  destination-passing, so an op names the buffer it writes; what the CPU does is
  emitted as `op: "cpu"`, and a loop as a counted `for` loop. Regenerate the
  bindings after editing the schema: `codegen/compile_protos.sh`.
- Quantization specs are comma-separated strings parsed by `qspec.py`, e.g.
  `int8,qs=microscaling,bs=16,ax=-1,scale=fp8_e5m3`: the dtype first, then
  `key=value` (`qs` qscheme, `bs` block size, `ax` axis).

**Voyager hardware facts.** The RTL and its simulation waveforms are the only
source of truth for what Voyager can do. Whenever a hardware fact is uncertain,
read the RTL and run a waveform to settle it, rather than guessing or asking
first; then have the user review it. A pattern the compiler may fuse is one that
runs, with correct numbers, on the unmodified hardware's simulation (SystemC for
function, RTL for cycles). Whether to model a hardware effect in the runtime
model or the estimator is the user's call.

**A hardware bug is never worked around in the compiler.** A bug found in the
RTL or the toolchain goes to the user with the options, and the compiler keeps
writing what is right.

## Design Principles

- **Choosing between designs**, in this order:
  1. Correctness: wrong values are never an option.
  2. Performance: latency and DRAM traffic, measured on the chip when there is
     one (Trainium), by RTL simulation for Voyager (no chip), and by the runtime
     model only as the last resort (a choice made on the model is measured again
     later).
  3. Simplicity and generality. General means not special-cased: a fix serves an
     op or a mechanism, not one model, so no branches keyed to a model, a shape
     or a name.
  4. The smaller output change.
- **Simplicity first.** The minimum code that solves the problem, nothing
  speculative.
  - No features beyond what was asked.
  - No abstractions for single-use code.
  - No "flexibility" or "configurability" that wasn't requested.
  - No error handling for impossible scenarios.
  - If you write 200 lines and it could be 50, rewrite it.

  Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes,
  simplify.
- **A rule needs a reason, not only a measurement.** This holds for every rule
  by which fusion or a planner chooses. How a rule comes about:
  1. Try ideas freely, but measure each on most of the CI's models, if not all;
     a gain on one model says nothing.
  2. If it helps, look at the kernels that got better, and at those that got
     worse, and find out why.
  3. Write the reason as a calculation: what the rule saves. Example: if only a
     slice of a value is read, the kernel that computes the value stores just
     the slice, `B_whole - B_slice` bytes less. If it can also lose, say under
     which circumstances, how often the CI's models have them, and how much it
     costs then; the gain has to be worth that.
  4. Only then it becomes a rule, and the user sees both: the numbers over the
     models and the calculation. Without the calculation it does not go in,
     however good its numbers are.
- **An unbuilt case never crashes.** Code checks every condition it relies
  on. A case it has not built raises a warning naming it, and the merge, take
  or plan that needs it is not made.
- **No build-arounds.** When a new mechanism supersedes an existing one, replace
  the old one rather than adding the new one on top of it. The key test:
  designed from scratch, knowing every need it now serves, would both the old
  and the new mechanism exist?
- **Any Voyager instance.** The compiler targets every Voyager accelerator
  build. A hardware rule is stated in the build's parameters, read from the
  config; a number is written as a literal only when the RTL shows it is the
  same for every build.
- **Lift a compiler limit, never refuse around it.** When a merge, a take or a
  plan fails because the compiler does not build something the hardware can do,
  the fix builds it. A refusal is right only for what the hardware cannot do.
- **The toolchain only translates.** The compiler makes every decision (shapes,
  offsets, data order, units), so each op in `model.txt` says exactly what the
  hardware does. The C toolchain turns it into the hardware instruction, almost
  one to one. This never costs performance.
- **Backend rules stay in the backend.** A target's hardware fact (which ops
  must share a kernel, what a unit's store or fetch can do, which dtypes it
  decodes) lives in that target's backend. Shared code, such as fusion, only
  runs generic mechanisms every backend runs the same way; each backend feeds
  its own rules into them through hooks. The test: can a change made for one
  backend impact another backend's behavior?
- **General changes go in the shared path.** A general behavior, optimization,
  mechanism or fix lives in the shared path and runs on every backend; each
  backend's pricing is updated to match. It is never switched off for one
  backend to keep that backend's output unchanged.
- **Split when sharing gets expensive.** When serving one backend would take
  large edits inside the shared path, give that piece to each backend instead of
  sharing it. Accuracy and performance come before code size or repetition.

## Plans

1. **Explains the core algorithm.** Step by step, how the feature decides and
   computes what it does: what it looks at, what it computes, what it compares.
   The user follows the logic without reading code.
2. **Is concrete and plain.** No "Terms" section: say each thing where it is
   used, in plain words that need no definition; when a term cannot be avoided,
   explain it in the sentence that first uses it. A concept that is hard to
   explain or grasp is shown on a small example with real shapes.
3. **Leave out implementation detail and show modules' public function.** For
   each module the feature touches, name its public functions that are new,
   changed or make a key decision: what each takes, returns and who calls it.
   Leave out implementation detail (private helpers, how a function is coded):
   that is the implementer's.
4. **Fits its structure to the feature.** Examples of the level of detail wanted
   are not a checklist to copy.
5. **Is as short and simple as it can be, after it is clear.** A shorter,
   simpler plan is easier to read: cut what the reader does not need (history,
   repetition, hedges, detail beyond the algorithm). Clarity comes first: never
   cut a definition, a step or an example the reader needs to follow the logic.

## Workflow

```mermaid
flowchart TD
    G[User and Claude discuss the goal] --> P[Plan agent proposes a plan]
    P --> U{User approves the plan?}
    U -- revise --> P
    U -- yes --> I[Implementer implements the design]
    I --> PT[All pattern tests pass]
    PT --> CI[Full CI, all tests and the benchmark, against the targets]
    CI --> E{Regressions or failures?}
    E -- yes --> F[Fix agents reproduce each as a small pattern test, then fix it]
    F --> PT
    E -- no --> S[RTL agent compiles the new tests to SoC C code]
    S --> X[It runs them on RTL at the accelerator level and the SoC level]
    X --> C{Right values, and the cost model's cycles accurate?}
    C -- no --> F
    C -- yes --> D[Done]
```

## Commits and the CI

- **Nothing is committed without the full CI.** Every commit that changes
  compiled programs has passed the whole CI with its checks, on both backends.
  Tests and a comparison of time and DRAM do not replace it.
- **Each full CI is compared with the one before it.** The results of each full
  CI are kept and compared with those of the CI before it.
- **Related changes are one group.** A group is implemented and verified
  together, not one change after the other: all its changes go into one tree,
  which gets one full CI, and it is pushed when that passes. It can be several
  commits, one for each goal. A change that is not ready moves to the next group
  and holds nothing up.
- **Check early.** From its first version on, a change is compiled on all models
  of the CI without `--debug`. That takes minutes and shows crashes and what got
  slower. It comes ahead of the full CI, not in its place.

## How the agent makes decisions

- **Every agent fact-checks its brief and its hardware facts.** A brief is a
  starting point, not the truth: an agent checks each claim in it against the
  source code before relying on it, and reports any claim that is wrong. A
  hardware fact is checked against the RTL, citing the file and line or a
  simulation.
- **The agent decides when one option is clearly the best,** for example better
  on latency and DRAM traffic and also simpler or more general: it picks that
  option.
- **Unsure: several agents vote.** When there are several ways to fix a bug or
  make a choice and the best is unclear, several independent agents each pick
  one. Each reads the source code and works the question out by itself, rather
  than relying on the brief. The majority pick is taken, logged, never blocks
  work, and goes to the user for review.
- **A vote brief is neutral.** It states the problem, the evidence and the
  user's rules, and names the options without anyone's judgment of them. Each
  voter works out every option's effect from the code.
- **Every decision taken without the user is logged** in plain words: the
  problem, the options, the pick, why, and what it changes.
- **Bugs are always fixed.** A bug found inside a task the user ordered is fixed
  without asking, as part of that task. The user is asked only when there is no
  clear winner between the ways to fix it, or the ways trade off against each
  other (e.g. latency against DRAM).
- **A fix's cost is weighed against its gain.** Every fix reports its size
  (lines of code) and its effect on compile time next to its gain in latency or
  DRAM. When the cost is large for a small gain, the agent flags it to the user
  when the fix is done.
- **Explore, then ask with the impact.** A question for the user names the
  reasonable options and, for each, what it does, which outputs it changes
  (`model.txt`, DRAM traffic, latency) and roughly how, on the affected entries.
  Keep the time spent in check: do not implement every option to measure it.

## Test design

- **Tracked tests cover the compiler's rules:** common rules, easy-to-break
  cases, performance-critical kernels and edge cases. Each states what it
  expects, such as which ops share a kernel. A slip that was fixed once or a
  shape that belongs to no rule gets no test.
- **A test runs the whole compilation from model-level ops.** It starts from a
  PyTorch module or a plain callable and goes through quantize, `transform()`
  and `compile()`. Its body is model-level ops, close to the model's own code
  but not necessarily line by line, and never a graph a compiler pass already
  rewrote: the pass would then have nothing to do and its bugs could not show.
  A test of a regression only needs such ops to reproduce it.
- **Tracked tests use standard quantization schemes,** such as INT8, MXINT8,
  FP8, MXFP4 or MXFP6, and a test may run under several of them.
- **Never change a designed test's model to make it pass.** When a decided
  change alters what a designed test compiles to, update only its expectation
  and report it. A designed test that fails for any other reason is a bug in the
  change.
- **A failing tracked test is a bug in the source until proven otherwise.** A
  request to change one gives a verdict (the test is wrong, the test is outdated
  by a decided change, or the source is wrong) with evidence: what the test
  checks, and where in the source each value it compares comes from (file:line).
  Without that, the agent fixes the source.

## Review

- **A finding comes with a test or code example that shows it.** A reviewer
  reports a problem only with something that reproduces it: a small test, or the
  code and the input that give the wrong result. A finding without one is listed
  as unconfirmed and is not brought to the user as a problem.
- **An implementation is reviewed for** correctness, performance, design
  principles and coding style, in that order.
- **Tests are reviewed for** coverage, conformity to the feature's test design
  and duplication, in that order.

## Debugging

Reproduce a problem with the smallest test possible. A small test runs in
seconds and isolates the problem from everything else in a model. Work on that
small test until the problem is fully solved; no long run after an individual
fix.

**Find the root cause before trying solutions.** Ask "why" from the symptom on
until there is no further why: the root cause explains every step up to the
symptom, and changing it alone makes the problem go away. Trying options without
knowing it wastes time and leaves rules that nobody can justify. Example: a
program is 5.5% slower.

1. Why? Two kernels take 38,678 cycles more. That is the symptom.
2. Why? Their store does a permute that needs 5 tiles in place of 1. That is
   where it happens.
3. Why does the store do it? It was priced as one with two other moves that pay.
   Close, but not yet the root.
4. Why were they not split? Fusion never offers a split. That is the root cause,
   and the fix follows from it: offer it.

**A cause is proven by changing it.** Call something the cause only after
changing that one thing alone makes the problem go away on the small test. A log
line, a refusal message or a plausible reading of the code is a lead, not a
cause. Until it is proven, say "not traced yet" and what was checked.

The small test that reproduces a bug fails on the code before the fix and
passes after it. It becomes a tracked test only by the rule in "Test design".
All tracked tests pass before a full CI starts.
