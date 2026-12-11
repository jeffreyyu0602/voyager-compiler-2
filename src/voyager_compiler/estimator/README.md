# Latency estimator: a decoupled-unit schedule

Status: implemented.

**Summary.** The estimator replays a compiled program and places every pass on
its own unit's timeline. A pass starts when the counter waits its commit carries
are satisfied and its unit is free, and it posts its counter at its done. A
matrix pass has four stamps on the array's compute timeline (ready, compute
start, compute end, done) and posts at done, so a pass that waits on it pays its
skew and drain, and the last pass's tail ends the kernel; a model that prices a
pass as one block hides both. The same rules run on the tiler's analytic pass
terms or on terms measured on the RTL. Against the RTL, every run span is within
0.03 % with measured terms and within 0.36 % with the tiler's.

## Context

**What it is for.** The estimator prices the one tiling the compiler chose for
each kernel, in detail, and writes the latency workbook and the perfetto trace
(`report()`). The tile search prices every candidate tiling with the tiler's own
model and reads nothing from the estimator.

**The program it replays.** A compiled program is a sequence of commits. A
commit wraps one op's compute, waits on counters (`counter >= threshold`) that
the sync pass chose, and posts one counter when it is done; a DMA posts its own
counter when it lands. The CPU issues commits and DMAs in program order and
computes the control scalars.

**The pass terms.** Each dispatch carries the price the tile search gave the
pass it runs, stamped on it by its builder (`DispatchStamp.price`, a
`PassTerms`); the estimator times it and prices no pass itself. For a
matrix-class pass the terms come from one grid step's `PassTiming`:

| term | meaning |
|---|---|
| `buffer_fill` | cycles for the first L1 tile's operands to land |
| `steady` | the array's compute span of the step, its bank stalls included: the tail's burst, the CSR reads' collisions and a vector pass beside it (`backend/voyager/README.md`, "Scratchpad banks") |
| `skew` | the systolic skew after the last row into the array: `PE_LATENCY` (2) per array row, then a cycle per column (`pricing.systolic_skew`) |
| `drain` | the drain of the last parked L1 output tile after the skew: its rows at the riding half's pace (`StepStreams.riding` per output row, bank sharing included) when ops ride the pass, at the tail's busiest port's beats per row when none does; 0 on the direct path, where the tile leaves during the pass |

**The 1-slot boundary.** With one slot for the running output, the next output
tile's first round overwrites what this tile's last round reads, so it waits for
that round's done and the array restarts cold. A model that posts at the end of
the compute block makes that wait free.

**The RTL runs.** The design is measured on the q_proj layer: G1 and G2 are two
tilings with steps of about 8,200 and 16,400 cycles; G1p and G2p are the same
tilings with a one-slot running output. G3, B1 and B2 are three more forced
q_proj compiles, seven in all. The testbench stamps each matrix pass's start
handshake, its last row into the array and its done.

## Scope

**Properties the design guarantees**

1. A pass waits only on the counter waits its commit carries and on its own
   unit's free time. Waits are keyed by the commit's dependency dict, never by
   the op's own units, so a fully-connected GEMM waits for its weight.
2. A matrix pass posts at its done, compute end + `skew` + `drain`. A pass
   waiting on it pays the tail, and the last pass's tail ends the kernel.
3. The same rules run on the tiler's terms or on terms measured on the RTL
   (calibration).
4. The estimator reads the compiled program and never changes it.

**Not modelled, and why**

| not modelled | cost of leaving it out | why |
|---|---|---|
| Fixed latencies: 17 cycles from a cold pass's start handshake to its first fetch; the output path after skew and drain (123 cycles to the matrix done and about 30 more to the vector done on G2p) | about 120-200 cycles per 1-slot boundary and per kernel's last tail | the values are specific to the RTL; the calibrated tail includes them |
| The CPU's firmware work other than configuring the units: counter resets, buffer zeroes, copy requests, satisfied counter polls, the done interrupt's handler | on the Sphinx SoC RTL's `b2` kernel: 950 cycles of resets and zeroes, 133-151 per copy request, about 30 per satisfied poll, about 750 per interrupt | not part of a dispatch's configuration; the copy path is the testbench's mailbox, which a DMA build or the chip replaces |
| The testbench's settle window: no copy is served until 1000 cycles after a unit's done | a store waited on right after the last pass waits up to 1000 cycles | the testbench's, not the chip's |
| Buffers and handshakes inside a unit, apart from the accumulator banks between a matrix pass and its riding vector half | — | the banks set how far the array runs ahead of the vector unit (fused ops, below); the rest of the pace is carried by the matrix pass's length |
| The pipeline between the array and the accumulator banks (232 row feeds in flight on the llama QK^T tile) | the array's lead over a busy vector unit is short by those feeds | a fixed latency of the RTL |
| The pass handoff: E-to-E minus `steady`, 21-23 cycles on q_proj | the step is 23 cycles short on G1 | the calibrated compute span includes it |

## Design

### Units and timelines

- The units are the matrix unit (systolic array), MVM, SpMM, vector and DMA,
  each with its own free time (`mma_free`, `mvm_free`, `vector_free`, the DMA
  channel's; an SpMM correction runs beside the array, so the array's free time
  is the SpMM unit's). The CPU is the program clock: it spends the configuration
  time of each dispatch and blocks on a full params path (below).
- Only the ops the datapath runs take unit time: those the sync pass dispatches,
  each its builder stamped (`is_dispatch`). Host work takes none: the
  bookkeeping the runtime runs on the CPU in place of a dispatch (a `clone`, an
  integer `add`: `is_host_bookkeeping`). On the RTL the outlier quantize's three
  1-cell index ops are CPU stores after a wait on the pass, not vector passes.
- An op no unit computes, which the CPU computes itself (`unit_of`'s
  `OpUnit.cpu_reason`: a scalar compute op, in a kernel's nest too, or an op the
  vector pipeline refuses), moves its operands and result through DRAM like any
  host materialization, except a one-element value the CPU keeps in a local
  variable and a scratchpad tile it computes in place (a split-K add of partials
  in a dtype the vector unit does not take), which move nothing that is priced;
  it then holds the CPU (`_block_cpu`) for its result's elements at a rough
  per-element cost (`cpu_op_cycles`, `backend/voyager/cost/pricing.py`, which
  the tile search charges a kernel's CPU pass too): 10 cycles for elementwise
  arithmetic, 100 for a transcendental, estimates for the SoC's single in-order
  Rocket core, not measurements. Every later dispatch and DMA waits behind it.
  The workbook's CPU Ops sheet lists each such op walked, its start and cycles.
- The predicted latency splits in two (`ScheduleResult.cpu_latency`,
  `accelerator_latency`): CPU time is the cycles the CPU spends computing those
  ops itself; accelerator time is the rest of the total, the accelerator's work
  with the CPU's dispatches and waits around it. The Summary sheet, the
  `[report]` line, the Voyager CI and the benchmark workbooks print both beside
  the total.
- Which passes an op has follows the price its builder stamped on it
  (`PassTerms.engine`, `.vector`, `.spmm`): a matrix-class pass on `mma` or
  `mvm`, a vector pass, or both, and the op posts on its last pass. An outlier
  GEMM's matrix pass takes the SpMM unit with the array.
- The vector unit runs one pass at a time: in every RTL run the next vector pass
  starts 2 cycles after the previous one's done.
- An op priced as a whole (a per-op calibration row), or whose terms have no
  fill and no tail (a GEMV), runs one span.

### Dispatch: configuration and the params path

The CPU configures each dispatch in program order, the program clock moving by
the cycles it takes (`ResourceState._configure`). The cycles are measured on the
Sphinx SoC RTL (`backend/voyager/cost/pricing.py`) and hold for Sphinx's record
widths, core and bus; the tile search charges the same.

| rule | estimator |
|---|---|
| sync commands | each wait and post of the dispatch's commit: 32 cycles |
| records | each matrix-class pass's record (420 cycles: a dispatch word and 17 params words), then each vector pass's (1099: a dispatch word, 15 params and 30 instruction words), a wait and a post between two of a vector-only op's records; a pass starts once its own record is in |
| params path | a matrix-class unit holds 2 passes that have not taken their start handshake (one at `send_params`, one in its deserializer); the vector unit holds 1 (at `send_instructions`), and its deserializer then takes the next record's params words |
| stall | past the dispatch word and the words the path still takes (the deserializer's, one in the wrapper's one-word queue, one on the bus: 17 of a vector record, 2 of a matrix-class one), the CPU writes the rest of a record only once the oldest held pass takes its start handshake (`pricing.record_write_cycles`); every later dispatch and DMA waits behind it |
| copies | a copy's request costs the CPU nothing |
| vector handshake | the pass's start |
| matrix-class handshake (array, MVM, SpMM) | the later of its ready and the previous pass's compute start on the unit: `send_params` pops the next pass once every module has taken the previous one, then raises start when its waits hold (`MatrixUnit`, `MatrixVectorUnit`, `SpMMUnit`) |

- On the Sphinx SoC RTL a vector record's 18th word stalls until the held pass
  starts and retires 25 cycles after it. The matrix-class rule is read from the
  RTL, not measured.
- A fused op dispatches to each of its units (the array or the MVU, then the
  vector unit). Each internal pass of a vector op (a layer norm's four, a
  softmax's three, a quantize's scale pass and quantize pass) is a pass of its
  own with a record of its own, starting where the pricing puts it
  (`pricing.internal_pass_starts`), so the CPU stays on such an op until the
  rest of its last record goes in, once its next-to-last internal pass starts.
- A parked commit's passes count as held; a dispatch that would block behind
  them is a deadlock of the emitted schedule and raises.
- On the RTL (llama prefill v_proj) a quantize's second pass's parameter words
  block the CPU until its first pass starts at the matrix done, so the next
  tile's matrix pass is dispatched only then and the array restarts cold: the
  matrix unit idles 2.1-2.4k cycles per tile on the encoders' and Llama's
  v_proj, 9.3-12.2k per output tile on o_proj / output_dense / fc2.

### Matrix-class passes: four stamps

| stamp | estimator | RTL signal |
|---|---|---|
| ready R | the cycle the pass's counter waits are satisfied | the start handshake, `<unit>_start_vld && _start_rdy` (G1p: 176,727, the cycle its `ctr 1 >= 15` wait releases) |
| compute start S | max(R + `buffer_fill`, the previous pass's E) | derived, not stamped |
| compute end E | S + `steady` | the pass's last handshake on `matrix_unit.matrix_processor.input_channel` (the last row into the array) |
| done D, posts the counter | E + `skew` + `drain` | `<unit>_done_vld` |

- **Warm and cold.** A warm pass (its predecessor still computing) starts at the
  previous E, so passes follow at `steady`. A cold pass (after a wait, the array
  empty) starts `buffer_fill` after its ready. In the RTL (G2p), its first fetch
  comes 17 cycles after the start handshake and compute starts 263 cycles after
  that fetch (`buffer_fill` 256); a warm pass starts 15 cycles after the
  previous compute end; compute spans are 16,384-16,390 cold and warm (`steady`
  16,384).
- **The ramp is explicit:** the first pass's fill and the last pass's skew and
  drain, each once. A pass costs `steady`.
- **The tail:** on G2p, done − compute end is 2,297 on every pass against
  `skew` + `drain` = 2,174.

### Vector passes

A vector pass has the same stamps. Its occupancy is the tile search's price of
its pass (`backend/voyager/cost/pricing.py`: `pass_streams`, then
`mean_pass_cycles`): each phase (an internal pass, or a GEMV's or a pool's one)
the largest of the unit's own rate, each stream's beats and its busiest
scratchpad bank's beats (`banks.phase_cycles`), over the bank layouts the
search's placement gives its buffers, plus its launches and the cycles it loses
to banks it shares with a pass beside it. A dot product on the vector unit is
`pricing.gemv_pass_streams`: with a bias or an op behind the GEMM it adds one
launch per output lane-group boundary. A pass on the array that no mapping tiled
(a conv built whole) is priced the same way from `pricing.array_pass_streams`:
its feeds, one input row each, beside every operand's beats. A flash attention's
vector passes take its search's price of each (`cost/attention.py`,
`vector_passes`), plus its share of the bank collisions the search charges each
interior step (`bank_charges`), its products their own searches' prices.

### Fused ops: a vector pass riding a matrix pass

The array writes each finished output block into an accumulator bank, and the
vector unit's riding half reads the bank out; the bank returns to the array only
once it is read. So the array can run ahead of the riding half by one output
block per bank, and then holds until the vector unit accepts the riding half. No
output row reaches the vector unit before it is final -- a parked tile's rows
once the whole L1 tile is, a direct-path row at its last reduction sweep -- so
the riding half holds the vector unit idle from its start until the first row
arrives.

Matrix half (the matrix unit):

| stamp | rule |
|---|---|
| start R (the unit's start signal) | when its counter waits are satisfied |
| compute start S | max(R + `buffer_fill`, the previous pass's E) |
| compute end E | max(S + `steady`, riding start + `steady` − progress), progress = min(`steady`, lead, riding start − S) |
| done D (posts its counter) | E + `skew` + `drain` |

Riding half (the vector unit):

| stamp | rule |
|---|---|
| riding start (the vector unit's start signal) | max(its counter waits, the vector unit's free time); the vector unit is held by the riding pass from here |
| riding compute start | max(riding start, S + `skew` + first-row time): the first output row reaches the vector unit |
| riding done (posts its counter) | max(riding compute start + riding length, D); the riding length includes the vector unit's launch cycles (`KERNEL_LAUNCH_OVERHEAD`), its pipeline fill and drain |

Terms:

| term | rule |
|---|---|
| L1 tile | the block one accumulator bank holds until final (`pricing.accumulator_block`): K reduction sweeps (its L1 and L2 reduction loops) of R row feeds, R its output rows |
| L1 tile time | K × R row feeds × cycles per row feed |
| first-row time | parked tile (`PassTiming.parked`): the L1 tile time, K × R feeds; direct path: (K − 1) × R feeds (K = 1: none) |
| lead | banks × L1 tile time |
| riding length | the search's price of the half (below) |
| drain (inside D) | the last L1 tile read out at the riding half's busiest-bank pace (the `drain` term above) |

- **L1 tile (output block)**: what one accumulator bank holds until it is final
  (`pricing.accumulator_block`). With the whole reduction inside L1 it is the
  mapping's L1 loops inside the L1 output-column loop, or the whole L1 nest when
  that loop is not tiled at L1 or a reduction loop runs outside it (llama QK^T,
  `L1 OX128 IC2; L2 OC16`: 256 row feeds into 128 output rows). With the
  reduction also swept at L2, a block is final only after its last sweep, so it
  is the whole L1 nest over the L2 loops at or inside the outermost L2 reduction
  loop (llama gate_proj, `L1 OX64 OC4; L2 IC64`: the whole step). A block larger
  than a bank (`accum_buffer_size` output rows) raises `NotImplementedError`.
- **Banks**: 2 with `double_buffered_accum_buffer`, else 1.
- **Cycles per row feed**: the pass's span over its row feeds (the product of
  its L1 and L2 blockings), so the lead follows `steady` or a calibrated span.
- **Riding length**: the search's price of the half (`StepStreams.riding`,
  carried in the stamped `PassTerms`): the array's rows reach the vector unit
  one per cycle and touch no bank, so the half takes a cycle per output row, or
  its own scratchpad accesses (operands read, output and MX scales written, a
  split reduction's running sum read back) on its busiest bank when that is
  more. The output codes' buffer streams the codes' words and the scales' buffer
  the scales' (`Role.OUTPUT_SCALE`), so a bank holding both counts each once.
- When the vector unit is free in time the riding half starts at its ready,
  before the matrix pass computes, holds the vector unit idle until S + `skew` +
  the first-row time, and the array never holds. A riding half that fits between
  its first row and the matrix D is done at the D. A late start within the lead
  does not hold the array either.
- On a parked tiling whose L1 tile is the whole pass (llama gate / k / o_proj,
  `L1 OX64 OC4; L2 IC64`), the first row reaches the vector unit only at E +
  `skew`, so the riding half's own work all comes after the pass. On the direct
  path (bert intermediate, `L1 OX128; L2 IC12`: K = 12, R = 128) it comes after
  11 × 128 feeds, during the last sweep.
- Parked or direct is the search's call (`matrix_cycles`' `parked`, the
  toolchain's `should_use_direct_path`: a double-buffered accumulator parks a
  tile whose tail moves more than a bus word per vector on some port); a
  single-buffered accumulator never parks.
- An op with a riding half posts its counter at the riding half's done; one
  without posts at the matrix D.
- A riding half beside an SpMM correction is placed like any other, as the
  search places it (`ProgramTimer._compute`).
- Left out: the fixed latencies of the output path (the array's output latency
  beyond `skew`, the vector unit's first write after its first row) and the
  vector unit's drain after the matrix done.
- Against the RTL (SphinxConfig, the measured passes replayed with their start
  and riding-start stamps): riding done within 1 / 2 / 5 % on 43 / 64 / 89 of
  107 passes, mean 2.84 %; parked GEMMs' last-tile drain (o_proj, down, bert
  output_dense) within −0.5..+1.3 %; direct-path first rows within −161..+159
  cycles (bert intermediate −0.7 % riding done).

### Fused ops on the matrix-vector unit

The same stamps, counted in the unit's output blocks instead of row feeds.

| term | rule |
|---|---|
| output block | `pe_array_size[0]` outputs (the unit's `bs`, `IC_DIMENSION`): `run_accumulation` pushes one per block |
| lead | `MVU_BUFFERED_OUTPUT_BLOCKS` = 3 blocks, at the pass's span spread over its blocks: one block waits at `run_accumulation`'s push into `accumulation_out`, two in `unpack_outputs` (one popped, one at its push into `matrix_out`, a `Combinational` channel with no storage); then the MACs stall (`src/matrix_vector_unit/MatrixVectorUnit.h`) |
| riding length | `pricing.mvm_riding_cycles`: the unit hands the vector unit one output vector a cycle over `matrix_out`, touching no bank, so the half takes a cycle per output vector, or its own accesses on its busiest bank (operands only it reads, the output and MX scales it writes) when that is more |
| first-row time | one output block: the pass's span over its blocks; the unit has no skew |
| hold, matrix E, riding compute start, riding done | as on the array (`_held_end`, `_first_row`); the unit has no skew or drain, so its D is its E |

- A pass of no more blocks than the lead never holds (decode gate, up, lm_head
  and PV: 2 blocks each).
- Against the RTL, given its start and riding-start stamps, the rule holds
  o_proj tile 0 for 768 cycles (RTL 745), down_proj 741 (718), decode QK^T tiles
  0-3 753 / 76 / 416 / 319 (749 / 92 / 432 / 323), KIVI QK^T tiles 0-3 931 / 921
  / 916 / 915 (span − 1,189 unheld: 973 / 903 / 958 / 897). The 23-cycle excess
  at o_proj and down is the weight beats the MAC pipeline takes past the 3
  blocks (405 = 3 × 128 + 21), a fixed latency left out as on the array.

### DMA

One FIFO channel: a transfer starts at max(CPU issue, channel free), lands at
start + latency + bytes / bandwidth, and posts on landing.

### What the tiler supplies

- `matrix_cycles` returns the `PassTiming`, and Voyager's GEMM `cost` stores it
  as `Cost.compute`; for an op not on the array (a GEMV, Trainium)
  `Cost.compute` is one float. Every array op carries it (23 of 23 in
  llama_prefill).
- **Ramps once.** The GEMM cost prices each step at `steady` and adds the ramps
  (`buffer_fill + skew + drain`) once to the latency of the sweep.
- **Attention** charges a mapped product
  `steady + (buffer_fill + skew + drain)`. Each product is one step
  (`steps * batch` = 1), so this is the ramp once per product (it holds on all
  176 products of the sdpa compiles of llama_prefill, llama_decode and
  llama_cache_sdpa).
- **Utilization** in reports is `ideal / steady`, so it shows padding alone and
  agrees with the schedule (1.0 on q_proj, where the RTL's E-to-E span gives
  0.99720 / 0.99872 on G1 / G2).

### Calibration: pass terms measured on the RTL

Calibration derives the pass terms per op from the RTL's R, E and D, and the
estimator runs the same rules with them in place of the tiler's.

| term | derived from the stamps | replaces |
|---|---|---|
| compute span | E(n) − E(n−1) on a warm pass (S = the previous E); includes the pass handoff | `steady` |
| cold fill | E(n) − R(n) − the compute span, on a cold pass | `buffer_fill` |
| tail | D(n) − E(n); includes the output-path latency | `skew` + `drain` |

- A per-pass row overrides a per-op row; both are matched to an op by the same
  shape-and-tiling guard.
- Several ops interleave on one unit (q_proj's first, middle and last K rounds
  are three op slots), so the terms are taken from the unit's pass sequence
  labelled by op, in program order. An op's tail comes from its exposed passes
  (its last, and those a cold pass follows), else from its own passes.
- Calibration runs and compiles use one DRAM setting: 64 GB/s and 100 ns.
- What the CPU's firmware costs on SphinxConfig at 1 GHz, measured on the RTL
  waveforms of all ten Sphinx networks (2026-11-14):

  | Component | Cost |
  |---|---|
  | One parameter word the CPU writes | ~23.5 cycles (~400 per matrix pass, ~1,050 per vector pass) |
  | One DMA copy the CPU issues | 150-330 cycles |
  | One sync (wait / post) register write | ~25 cycles |
  | The done interrupt, whenever the accelerator goes idle | 750-990 cycles |

  On small kernels the CPU's per-tile loop sets the period (25 of 37 encoder
  kernel types, 47 of 93 resnet and KIVI kernels, every vector-only prefill
  kernel); on large GEMMs it hides behind compute.
- With DRAM bandwidth set to infinite, the RTL simulation (which serves
  transfers without DRAM time) and the estimator run the same schedule, so a
  calibrated estimate follows the RTL's overlap and order of passes closely. It
  is not cycle-exact: the estimator approximates (no fixed latencies, one tail
  per round), so small differences remain, and a large one points at a schedule
  rule.

### Reports

- A fused op is two records, the vector one marked `rides`; counts and cycles
  skip the riding pass. A kernel ends at its last done.
- The CPU's configuration is `configure` records on the control lane; a record
  the params path holds back is a `params_wait` record, from the cycle the CPU
  stalls to the oldest held pass's start handshake.
- The Events sheet has Ready and Done columns; the perfetto trace has MVM and
  SpMM tracks and each pass's stamps.
- The perfetto trace draws each part of a pass as a slice of its own, named
  `<op> <part>`, every slice carrying its record's stamps:
  - a matrix-class pass's `fill`, from its R to R + `buffer_fill`, on the unit's
    fill track (`Matrix fill`), where a warm pass's fill shows its overlap with
    the previous pass's compute;
  - its `steady`, one slice from S to E on the unit's track, a hold included;
    the hold is in its args (`hold_from`, `hold_to`, `hold_cycles`, `None` when
    it never held);
  - its `skew` (E to E + `skew`) and `drain` (on to D), on the unit's tail track
    (`Matrix tail`);
  - a riding half's `riding wait`, from its riding start to its riding compute
    start (the vector unit held idle, waiting for the first row; none when they
    coincide), then its `riding` slice to its riding done, both on the Vector
    track with their matrix pass's stamps (`matrix_*` args). The record carries
    the riding compute start as `compute_start` and its matrix pass as
    `rides_on`.

  Parts that overlap on one track (two fills, two tails) open one more track of
  that kind, so no two slices on one track partially overlap.

## Alternatives considered

| alternative | trade-off |
|---|---|
| Price a pass as one block of `matrix_cycles` and post at the block's end | Simplest, but the post lands exactly where the next pass starts, so a wait on it costs 0 and nothing follows the last block: the 1-slot boundary and the last tail vanish (G1 and G1p traces identical; spans 393,408 / 393,456 with 1 and 2 slots). Placing passes on the compute timeline moves totals at 64 GB/s / 100 ns by +0.61 % (llama_prefill) and +0.48 % (llama_decode) |
| Place a matrix pass on the fetch timeline (fetch start, first data into the array, next can start, `last_block`) | Needs fetch stamps the RTL check does not use; it gives the same S, E and D whenever `buffer_fill ≤ last_block`, which held in all seven compiles |
| Price a fused op as the busier of its two parts | Treats the units as independent; they are one pipeline, and the bank term in `matrix_cycles` already carries the back-pressure while the vector unit keeps up |
| A riding half with no length, done at max(the vector unit's free time, the matrix D) | Right while the vector unit is free in time; when it is busy past the matrix D, the array neither holds nor waits, and the riding half's own work vanishes from the vector unit |
| A `last_block` term at the 1-slot boundary | Counts the array's last block twice; `completion + refill` is the boundary's cost |
| Fixed latency constants (a 33-cycle vector tail, a 94-cycle output latency, the 17-cycle start-to-fetch) | Would close the 120-200-cycle boundary and tail gap, but the values are specific to the RTL; the calibrated tail absorbs them, and analytic runs stay short by that much |
| Calibrate full-kernel latency only (slope and intercept) | Fits kernels without explaining passes; measured pass terms reuse the same rules and are checked against the kernel span |
| Spread the ramps over the steps (`steady + ramps / (steps * batch)`) | Inflates every step by a share of a ramp that happens once per sweep. Pricing the ramps once instead re-tiles the RoPE `matmul` in the MXNF4 prefill networks |
| Report utilization from `matrix_cycles` | 0.0004-0.0006 closer to the RTL on q_proj (0.99960 / 0.99942), but disagrees with the schedule, which runs at `steady`; neither includes the pass handoff |

## Accuracy against the RTL

The RTL testbench runs the q_proj compiles and stamps R, E and D per matrix
pass; the measured pass terms come from deep runs with full waveforms. The
testbench's E and D sit 1 cycle after the waveform's, the same origin offset on
every stamp.

| measure | RTL | estimator, tiler terms | estimator, measured terms |
|---|---|---|---|
| step, G1 / G2 | 8,215 / 16,405 | −0.28 % / −0.13 % | — |
| 1-slot boundary done step, G1p / G2p | 10,000 / 18,998 | short by 146 / 184 | short by 35 / 32 |
| last tail, G1 / G2 | 1,783 / 4,126 | short by 114 / 153 | — |
| run span, G1 / G1p / G2 / G2p | 396,079 / 399,635 / 396,289 / 401,465 | −0.308 % / −0.363 % / within 0.3 % / within 0.3 % | all within 0.03 %, G1p and G2 included, whose waveforms were not used to measure the terms |
| G2p kernel span at 64 GB/s / 100 ns, 1 GHz (DMA hidden) | 267,653 | −0.242 % | 267,590 (−0.024 %) |
| G2p pass terms | cold fill 258, compute span 16,405, tails 2,302 / 3,586 / 2,297 | `buffer_fill` 256, `steady` 16,384, `skew` + `drain` 2,174 | — |
| decode GEMV first fetch | after its weight lands | 1,232 of 1,232 | — |
| silu vector pass | 4,150-4,663 | 4,192 | — |

- The step, the 2-slot boundary with no gap, the 1-slot cold restart after the
  finalize, the first pass's fill and the last tail all show the RTL pattern. E
  and D are exact through the first output tile and 33 cycles short after the
  1-slot boundary: the vector done comes about 30 cycles after the matrix done,
  which a fused op's rule leaves out.
- The analytic run span's residual is the short step: 48 × 19 (G1) and 24 × 11
  (G2). The measured compute span removes it.
- The 1-slot boundary shortfall is the fill's start latency (24) plus the output
  latency after skew and drain (123 + 30 on G2p).
- q_proj's compiled program equals the RTL's in all seven compiles.

**Fused ops** (SphinxConfig RTL, llama prefill MXNF4, first four tiles, no DRAM
time; tile period with the tiler's terms):

| kernel | the vector unit | RTL | estimator |
|---|---|---|---|
| `matmul_mx_default_fused` (QK^T, `× scale + mask` riding, then softmax) | busy with the previous softmax past the matrix D | 33,390 (riding 8,506 + softmax 24,885) | 33,024 (riding 8,256 + softmax 24,768), −1.1 % |
| `mlp_gate_proj_fused` (silu riding) | late, within the lead | 16,419 | 16,408 |
| `mlp_down_proj_fused` (partial-sum add riding) | late by a tail, within the lead | 28,697 | 28,672 |
| `matmul_mx_default_1_fused` (add + quantize riding the last round) | late by a tail, within the lead | 34,273 | 34,050 |

- On the QK^T tile the array runs its lead of 1,024 cycles (2 banks × 256 row
  feeds × 2 cycles), holds until the softmax ends, and finishes its 7,168
  remaining cycles under the riding half, as the RTL does (744 row feeds, then
  held; 232 of them are the pipeline left out above).

## Limitations

- **Each K round gets one tail.** `matrix_cycles` gives every round of a split
  reduction the same step and tail, but in the RTL the first round reads no
  partial sum, the last round writes the output and reads fused operands, and
  the middle rounds finish later: D − E is 1,054 against 726 and 719 on G1, and
  3,586 against 2,302 and 2,297 on G2p. Only the next round's vector pass waits
  on that done. Per-op calibration captures it. In 27 searches it moved no
  tiling pick.
- **A tail bound by vector compute is not seen.** The vector pipeline's pace is
  set by bank words alone, about one vector a cycle, so a compute-heavy tail
  does not stretch the matrix pass.
- **A tail heavier than its matrix pass** is untested; no measured layer has
  one.
- **An SpMM correction's pace** reaches the estimate only through the matrix
  pass's `PassTiming` (each block the slower of the array and the SpMM's drain,
  the last block's drain as the drain term,
  `RuntimeCalculator._spmm_drain_cycles`).
- **The bank hand-off is taken from the tiling alone.** Whether the output
  reaches the vector unit through the accumulator banks or on the direct path,
  the lead is banks × one output block.
- **The fold** (the estimator's steady-state loop folding, `folding.py`) never
  folds in llama_prefill or llama_decode: no loop finds a period. Its equality
  with the full walk on nine compiles therefore holds trivially, and the
  snapshot clock for `mvm_free` is not exercised.
- **Not checked against the RTL:** the RoPE `matmul` that ramps once re-tiles,
  and G3, B1 and B2 beyond the inside of one pass (the testbench sets their
  step).
