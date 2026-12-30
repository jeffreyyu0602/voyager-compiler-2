//! The passes of a flash attention: what the vector unit takes for its own, which
//! buffers share banks, and the cycles that a tile takes at least. How the passes run
//! beside each other the estimator counts on the nest.
//!
//! A step computes the scores of its own block of keys on the array, then the context
//! of the block before beside the softmax of the scores on the vector unit.
use super::{placement, record_writes, Phase};
use crate::backend::voyager::dialect;
use crate::backend::voyager::hardware::{
    ceil, Hardware, MATRIX_WRITE_CYCLES, STAGES_PASS_CYCLES, VECTOR_WRITE_CYCLES,
};
use crate::codegen::bufferize::attention::{Gemm, Tile, Walk};
use crate::codegen::ir::module::Result;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{Cost, MatrixOpUnit, Part, Price};
use std::collections::BTreeMap;

/// None for the vector unit.
fn unit_of(gemm: &Gemm) -> Option<MatrixOpUnit> {
    gemm.op.and_then(dialect::unit_of)
}

/// A vector pass by its elements and whether it quantizes, and its price.
pub type Priced = ((i64, bool), Price);

/// A tile of an attention.
pub struct Step<'a> {
    pub walk: Walk<'a>,
    pub hardware: &'a Hardware,
    pub widths: &'a Widths,
}

/// Words that a unit streams from or to a tile. A step works on two slots of
/// most: its own, and that of the step before or after.
struct Stream {
    part: Part,
    other_slot: bool,
    words: i64,
}

/// What a step that starts no block of rows asks of the units and the banks.
struct MiddleStep {
    /// Of the slower unit.
    cycles: f64,
    streams: Vec<Stream>,
}

/// The cycles of the vector passes of a step.
struct VectorPasses {
    /// One over all scores, over one column, and over the output.
    scores: i64,
    column: i64,
    /// The one that folds two columns, the maximum so far and a block's own.
    maxima: i64,
    output: i64,
    /// The one that quantizes the probabilities.
    quantize: i64,
    /// One over the scores of a split cache's residual.
    residual: i64,
}

impl Step<'_> {
    fn bits(&self, part: Part) -> Result<i64> {
        Ok(self.widths.bits(&self.walk.stored_as(part)?))
    }

    /// The bytes of a slot of a tile.
    fn bytes(&self, part: Part) -> Result<i64> {
        let [rows, columns] = self.walk.tile_size(part)?;
        Ok(ceil(rows * columns * self.bits(part)?, 8))
    }

    fn has(&self, part: Part) -> bool {
        self.walk.slots(part) > 0
    }

    /// The buffers that share banks, in groups, by their places among the tiles; none in
    /// a build without banks. None if they do not fit.
    pub fn place(&self) -> Result<Option<Vec<Vec<usize>>>> {
        let tiles = &self.walk.plan.tiles;
        let middle = self.middle()?;
        let words = |tile: &Tile| {
            let own = middle.streams.iter().filter(|s| s.part == tile.part);
            own.map(|stream| stream.words).sum::<i64>() as f64
        };
        let phase = Phase {
            base: middle.cycles,
            floor: middle.alone(),
            runs: self.walk.plan.grid.iter().product(),
            words: tiles.iter().map(words).collect(),
        };
        let sizes = tiles.iter().map(|tile| self.bytes(tile.part));
        let sizes = sizes.collect::<Result<Vec<_>>>()?;
        let slots = tiles.iter().map(|tile| tile.slots);
        let tails = vec![0; sizes.len()];
        let ask = |solved: &mut placement::Solved| solved.tile(&sizes, &tails, &[&phase]);
        Ok(placement::place(
            slots,
            &sizes,
            &tails,
            self.hardware,
            ask,
            &mut placement::Solved::default(),
        ))
    }

    /// The prices of the vector passes, by their elements and whether they quantize,
    /// and what the attention costs at least: the cycles of the busiest unit, and the
    /// bytes of queries, keys, values and outputs.
    pub fn price(&self, groups: &[Vec<usize>]) -> Result<(Vec<Priced>, Cost)> {
        let plan = self.walk.plan;
        let (steps, sweeps) = (self.walk.steps()?, self.walk.sweeps().iter().product());
        let middle = self.middle()?;
        let alone = middle.alone();
        let shared = match self.hardware.bank_bytes {
            0 => alone,
            _ => {
                let on = |slot| -> Result<f64> {
                    Ok(alone.max(self.busiest_bank(groups, &middle.streams, slot)?))
                };
                (on(0)? + on(1)?) / 2.
            }
        };
        let lost = (steps - sweeps) as f64 * (shared - alone);
        let (prices, vector, passes) = self.vector_prices(steps, sweeps, lost)?;
        let on = |unit| -> i64 {
            let own = plan.gemms[..2].iter();
            let own = own.filter(|gemm| unit_of(gemm) == unit);
            own.map(|gemm| steps * self.cycles(gemm)).sum()
        };
        let matrix = [MatrixOpUnit::Array, MatrixOpUnit::MatrixVector].map(|unit| on(Some(unit)));
        // The vector unit takes the results of a matrix op that it scales or masks.
        let rides = |gemm: &&Gemm| gemm.op.is_some() && gemm.run.price.vector;
        let riding = plan.gemms[..2].iter().filter(rides);
        let riding = riding.map(|gemm| self.dispatches(gemm) * gemm.run.price.riding);
        let vector = vector + steps * riding.sum::<i64>() + on(None);
        let units = matrix[0].max(matrix[1]).max(vector);
        let sent = passes * VECTOR_WRITE_CYCLES.iter().sum::<i64>();
        let gemms = plan.gemms[..2].iter().map(|gemm| self.sent(gemm));
        let sent = sent + steps * gemms.sum::<i64>();
        let copied = self.copied(steps, sweeps)?;
        let least = Cost {
            cycles: units.max(sent).max(copied.cycles),
            ..copied
        };
        Ok((prices, least))
    }

    /// How often a GEMM is dispatched in a step.
    fn dispatches(&self, gemm: &Gemm) -> i64 {
        match gemm.by_rows {
            true => self.walk.plan.rows,
            false => 1,
        }
    }

    /// The cycles of a GEMM, of all its rows.
    fn cycles(&self, gemm: &Gemm) -> i64 {
        self.dispatches(gemm) * gemm.run.price.span
    }

    /// The cycles in which the CPU sends the parameters of a GEMM in a step.
    fn sent(&self, gemm: &Gemm) -> i64 {
        let vector = gemm.run.price.vector || gemm.op.is_none();
        let units = [
            (gemm.op.is_some(), MATRIX_WRITE_CYCLES),
            (vector, VECTOR_WRITE_CYCLES),
        ];
        let units = units.iter().filter(|(works, _)| *works);
        let cycles: i64 = units.flat_map(|(_, cycles)| cycles).sum();
        self.dispatches(gemm) * cycles
    }

    /// What the DMA does at least: without masks and scales, and without the blocks of
    /// keys and values that can hold padding.
    fn copied(&self, steps: i64, sweeps: i64) -> Result<Cost> {
        let plan = self.walk.plan;
        let head = [self.walk.head()?, plan.head];
        let columns = [self.walk.columns()?, plan.columns];
        // Keys or values that stay on chip are loaded once for each head.
        let heads: i64 = plan.grid[..self.walk.batch()].iter().product();
        let loads = |held: bool| match held {
            true => heads * self.walk.blocks_of_keys(),
            false => steps,
        };
        let copies = [
            (Part::Query, "query", sweeps, head),
            (Part::Key, "key", loads(plan.holds_keys), head),
            (Part::Value, "value", loads(plan.holds_keys), columns),
        ];
        // A store leaves the padded columns out.
        let output = self.bytes(Part::Output)? * columns[0] / columns[1];
        let mut all = Cost {
            cycles: sweeps * self.hardware.stream_cycles(output, 1),
            dram_bytes: sweeps * output,
        };
        for (part, name, times, [own, padded]) in copies {
            let bytes = self.bytes(part)? * own / padded;
            let (_, moves) = &plan.operands[name];
            let is_padded = moves.is_some_and(|moves| moves.pad.is_some());
            let times = match is_padded {
                true => (times - sweeps).max(0),
                false => times,
            };
            all.cycles += times * self.hardware.stream_cycles(bytes, 1);
            all.dram_bytes += times * bytes;
        }
        Ok(all)
    }

    /// The words of the scratchpad that hold so many elements.
    fn words(&self, elements: i64, bits: i64) -> i64 {
        ceil(elements * bits, self.hardware.vector_port())
    }

    /// The cycles a vector pass streams so many elements. It takes a vector at
    /// the pace of the output's width.
    fn streamed(&self, elements: i64) -> Result<i64> {
        let lanes = self.hardware.lanes;
        Ok(ceil(elements, lanes) * self.words(lanes, self.bits(Part::Output)?))
    }

    fn vector_passes(&self) -> Result<VectorPasses> {
        let (h, plan) = (self.hardware, self.walk.plan);
        let pass = |elements| Ok(self.streamed(elements)? + STAGES_PASS_CYCLES);
        let scores = plan.rows * plan.keys;
        // It writes a vector of codes and the word of a block's scale.
        let quantize = match self.walk.is_quantized() {
            true => {
                let codes = h.lanes * self.bits(Part::Probabilities)?;
                let pace = record_writes(codes, h.vector_port() / 8) + 1.;
                let pace = pace.max(self.streamed(h.lanes)? as f64);
                (ceil(scores, h.lanes) as f64 * pace).ceil() as i64 + STAGES_PASS_CYCLES
            }
            false => 0,
        };
        Ok(VectorPasses {
            scores: pass(scores)?,
            column: pass(self.walk.row_values())?,
            maxima: pass(2 * self.walk.row_values())?,
            output: pass(plan.rows * plan.columns)?,
            quantize,
            residual: pass(plan.rows * self.walk.residual_rows()?)?,
        })
    }

    fn middle(&self) -> Result<MiddleStep> {
        let passes = self.vector_passes()?;
        let [scores, context, ..] = &self.walk.plan.gemms[..] else {
            unreachable!("an attention has two GEMMs");
        };
        let array = Some(MatrixOpUnit::Array);
        let in_turn = [scores, context].iter().any(|gemm| unit_of(gemm) != array);
        let (scores, context) = (self.cycles(scores), self.cycles(context));
        let cycles = if in_turn {
            scores + passes.softmax() + context + passes.output
        } else {
            // The softmax waits for the scores, and the output of the step
            // before runs beside them.
            scores.max(passes.output) + passes.softmax().max(context)
        };
        Ok(MiddleStep {
            cycles: cycles as f64,
            streams: self.streams()?,
        })
    }

    /// All a step streams that starts no block of rows: the scores of the next
    /// step, the context of this one, its softmax and the rescaled context.
    fn streams(&self) -> Result<Vec<Stream>> {
        let (walk, plan) = (self.walk, self.walk.plan);
        let [inputs, outputs] = self.hardware.array;
        // The rows of inputs that a GEMM takes.
        let fed = |reduction, columns| plan.rows * ceil(reduction, inputs) * ceil(columns, outputs);
        let (scores, context) = (fed(plan.head, plan.keys), fed(plan.keys, plan.columns));
        let elements = plan.rows * plan.keys;
        let all_scores = self.streamed(elements)?;
        let output = self.streamed(plan.rows * walk.columns()?)?;
        let probabilities = walk.probabilities();
        let block = walk.block()?;
        // The codes that a GEMM reads, the scales beside them, or a tile.
        let row = |part| Ok(self.words(inputs, self.bits(part)?));
        let tile = |part, size| Ok(self.words(size * plan.keys, self.bits(part)?));

        let mut streams = Vec::with_capacity(24);
        let mut add = |part, other_slot, words| {
            streams.push(Stream {
                part,
                other_slot,
                words,
            })
        };
        add(Part::Query, false, scores * row(Part::Query)?);
        add(Part::Key, true, tile(Part::Key, plan.head)?);
        add(Part::Scores, true, all_scores);
        if self.has(Part::Mask) {
            add(Part::Mask, true, all_scores);
        }
        add(probabilities, true, context * row(probabilities)?);
        add(Part::Value, true, tile(Part::Value, plan.columns)?);
        add(
            Part::Context,
            true,
            self.streamed(plan.rows * plan.columns)?,
        );
        add(Part::Scores, false, 2 * all_scores);
        // What the scores are raised to lies in their place if it is quantized then.
        let exponentials = if block.is_some() {
            Part::Scores
        } else {
            probabilities
        };
        add(exponentials, false, 2 * all_scores);
        if let Some(block) = block {
            let bits = self.bits(Part::QueryScale)?;
            let scales = |size| self.words(size * plan.keys / block, bits);
            add(Part::QueryScale, false, ceil(scores * inputs, block));
            add(Part::KeyScale, true, scales(plan.head));
            add(Part::ProbabilityScale, true, ceil(context * inputs, block));
            add(Part::ValueScale, true, scales(plan.columns));
            add(Part::Scores, false, all_scores);
            add(Part::Probabilities, false, all_scores);
            let vectors = ceil(elements, self.hardware.lanes);
            add(Part::ProbabilityScale, false, vectors);
        }
        add(Part::Context, false, 2 * output);
        add(Part::Context, true, output);
        Ok(streams)
    }

    /// The most words that a middle step asks of one bank, on the steps whose
    /// number leaves this remainder by two.
    fn busiest_bank(&self, groups: &[Vec<usize>], streams: &[Stream], step: i64) -> Result<f64> {
        let (bank, tiles) = (self.hardware.bank_bytes, &self.walk.plan.tiles);
        let mut most: f64 = 0.;
        for group in groups {
            let mut members = vec![];
            for &member in group {
                members.push((tiles[member], self.bytes(tiles[member].part)?));
            }
            let region = ceil(members.iter().map(|(_, bytes)| bytes).sum(), bank);
            let slots = members.iter().map(|(tile, _)| tile.slots).max();
            let mut words = vec![0.; (slots.unwrap_or(1) * region) as usize];
            let mut offset = 0;
            for &(tile, bytes) in members.iter().filter(|(_, bytes)| *bytes > 0) {
                for other_slot in [false, true] {
                    let own = |s: &&Stream| s.part == tile.part && s.other_slot == other_slot;
                    let all: i64 = streams.iter().filter(own).map(|s| s.words).sum();
                    let slot = (step + i64::from(other_slot)) % tile.slots;
                    let start = offset + slot * region * bank;
                    let end = start + bytes;
                    for id in start / bank..ceil(end, bank) {
                        let held = end.min((id + 1) * bank) - start.max(id * bank);
                        words[id as usize] += all as f64 * (held as f64 / bytes as f64);
                    }
                }
                offset += bytes;
            }
            most = words.into_iter().fold(most, f64::max);
        }
        Ok(most)
    }

    /// The prices of the vector passes, the cycles they take together and how many they
    /// are. The cycles that middle steps lose to shared banks are spread over the passes
    /// by the words they stream.
    fn vector_prices(&self, steps: i64, sweeps: i64, lost: f64) -> Result<(Vec<Priced>, i64, i64)> {
        #[derive(Default)]
        struct Row {
            cycles: i64,
            words: i64,
            runs: i64,
        }
        let (walk, passes) = (self.walk, self.vector_passes()?);
        let plan = walk.plan;
        let (scores, output) = (plan.rows * plan.keys, plan.rows * plan.columns);
        let residual = plan.rows * walk.residual_rows()?;
        let mut rows: BTreeMap<(i64, bool), Row> = BTreeMap::new();
        let mut add = |key, cycles, words, runs| {
            let row = rows.entry(key).or_default();
            row.cycles = cycles;
            row.runs += runs;
            // Of passes of one size the last that streams tiles counts.
            if words > 0 {
                row.words = words;
            }
        };
        add((walk.row_values(), false), passes.column, 0, 0);
        // The fold of the maximum so far and a block's own.
        add((2 * walk.row_values(), false), passes.maxima, 0, 0);
        let streamed = self.streamed(scores)?;
        add((scores, false), passes.scores, 4 * streamed, 3 * steps);
        // The sweeps of one block add nothing to a running output.
        let mut single = 0;
        for block in 0..walk.sweeps()[walk.batch()] {
            single += i64::from(walk.last_seen(block)? == 0);
        }
        let batch: i64 = walk.sweeps()[..walk.batch()].iter().product();
        let is_last_single = walk.last_seen(walk.sweeps()[walk.batch()] - 1)? == 0;
        let single = batch * single - i64::from(is_last_single);
        let further = if residual > 0 { sweeps } else { 0 };
        let words = 3 * self.streamed(output)?;
        let runs = steps + sweeps - single + further;
        add((output, false), passes.output, words, runs);
        if walk.is_quantized() {
            let words = 2 * streamed + ceil(scores, self.hardware.lanes);
            add((scores, true), passes.quantize, words, steps);
        }
        if residual > 0 {
            add((residual, false), passes.residual, 0, 3 * sweeps);
        }
        let all: i64 = rows.values().map(|row| row.words).sum();
        let taken = rows.values().map(|row| row.runs * row.cycles).sum();
        let priced = |row: Row| {
            let share = lost * row.words as f64 / all as f64 / row.runs.max(1) as f64;
            Price {
                vector: true,
                span: row.cycles + share.round_ties_even() as i64,
                ..Price::default()
            }
        };
        let passes = rows.values().map(|row| row.runs).sum();
        let prices = rows.into_iter().map(|(key, row)| (key, priced(row)));
        Ok((prices.collect(), taken, passes))
    }
}

impl VectorPasses {
    /// The passes that make probabilities of the scores of a step and keep the
    /// running maximum and sum.
    fn softmax(&self) -> i64 {
        3 * self.scores + 2 * self.column + self.maxima + self.quantize
    }
}

impl MiddleStep {
    /// Its cycles when every stream has a port of its own.
    fn alone(&self) -> f64 {
        let words = self.streams.iter().map(|stream| stream.words as f64);
        words.fold(self.cycles, f64::max)
    }
}
