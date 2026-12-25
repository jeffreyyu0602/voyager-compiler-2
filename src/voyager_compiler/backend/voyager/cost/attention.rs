//! What a tile of a flash attention costs. Its loop nest walks blocks of query
//! rows and, inside, blocks of key rows. In each step the array runs a matmul
//! of this step and one of the next while the vector unit takes the softmax of
//! the scores; the first step of a query block also finishes the block before.
use super::placement;
use super::{record_writes, Phase};
use crate::hardware::{ceil, Hardware, VECTOR_LAUNCH_CYCLES};
use crate::plan::Price;
use crate::program::{Attention, Tensor};
use std::collections::BTreeMap;

/// The tiles a step keeps on chip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Query,
    Key,
    Value,
    QueryScale,
    KeyScale,
    ValueScale,
    Mask,
    Output,
    RunningMax,
    RunningSum,
    Context,
    Scores,
    Probabilities,
    ProbabilityScale,
    RowTemporary,
    Alpha,
    ResidualQuery,
    ResidualKey,
    ResidualValue,
    ResidualMask,
    ResidualScores,
    ResidualProbabilities,
    ResidualContext,
    ResidualMax,
}

impl Part {
    /// Its name in the loop nest.
    pub fn name(self) -> &'static str {
        match self {
            Self::Query => "q",
            Self::Key => "k",
            Self::Value => "v",
            Self::QueryScale => "q_scale",
            Self::KeyScale => "k_scale",
            Self::ValueScale => "v_scale",
            Self::Mask => "mask",
            Self::Output => "out",
            Self::RunningMax => "m",
            Self::RunningSum => "l",
            Self::Context => "opv",
            Self::Scores => "s",
            Self::Probabilities => "p",
            Self::ProbabilityScale => "p_scale",
            Self::RowTemporary => "row_tmp",
            Self::Alpha => "alpha",
            Self::ResidualQuery => "res_q",
            Self::ResidualKey => "res_k",
            Self::ResidualValue => "res_v",
            Self::ResidualMask => "res_mask",
            Self::ResidualScores => "res_s",
            Self::ResidualProbabilities => "res_p",
            Self::ResidualContext => "res_pv",
            Self::ResidualMax => "res_m",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Buffer {
    pub part: Part,
    pub bytes: i64,
    pub slots: i64,
    /// None in a build without banks.
    pub bank_group: Option<usize>,
}

/// A matmul of a step.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    /// Of all its rows, without copies.
    pub cycles: i64,
    /// Each row is a dot product of its own.
    pub by_rows: bool,
}

/// One size of tile of an attention.
pub struct Step<'a> {
    pub kernel: &'a Attention,
    pub hardware: &'a Hardware,
    /// Rows of the query and of the key.
    pub rows: i64,
    pub keys: i64,
    /// The size of a head on chip, padded to whole array units.
    pub head: i64,
}

/// What a tile of an attention costs. Half cycles count.
#[derive(Clone, Debug)]
pub struct Cost {
    pub cycles: f64,
    pub dram_bytes: i64,
    /// Of its vector passes, by their elements and whether they quantize.
    pub prices: Vec<((i64, bool), Price)>,
}

/// Words that a unit streams from or to a tile. A step works on two slots of
/// most: its own, and that of the step before or after.
struct Stream {
    part: Part,
    other_slot: bool,
    words: i64,
}

/// What a step that starts no query block asks of the units and the banks.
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
    output: i64,
    /// The one that quantizes the probabilities.
    quantize: i64,
    /// One over the scores of a split cache's residual.
    residual: i64,
}

/// The tiles a copy moves in one step, and how often it does.
struct Copies {
    bytes: i64,
    cycles: i64,
    times: i64,
}

/// How often the loop nest runs.
struct Counts {
    steps: i64,
    /// Blocks of query rows, and those that end in the step they start in.
    query_blocks: i64,
    single: i64,
}

impl Step<'_> {
    pub fn grid(&self) -> Vec<i64> {
        let kernel = self.kernel;
        let blocks = [kernel.rows / self.rows, kernel.key_rows / self.keys];
        kernel.batch.iter().copied().chain(blocks).collect()
    }

    /// Whether the mask's block is another one in some step.
    pub fn moves_mask(&self, mask: &Tensor) -> bool {
        let batch = &self.kernel.batch;
        let own = &mask.shape[..mask.shape.len().saturating_sub(2)];
        let mut heads = own.iter().rev().zip(batch.iter().rev());
        self.rows != self.kernel.rows
            || self.keys != self.kernel.key_rows
            || heads.any(|(&own, &steps)| own > 1 && steps > 1)
    }

    /// Gives every buffer its banks; false when they do not fit.
    pub fn place(&self, buffers: &mut [Buffer]) -> bool {
        // Products are not planned yet: each takes a cycle per row it feeds.
        let middle = self.middle(
            [
                self.fed(self.head, self.keys),
                self.fed(self.keys, self.head),
            ]
            .map(|cycles| Product {
                cycles,
                by_rows: false,
            }),
        );
        let words = |buffer: &Buffer| {
            let own = middle.streams.iter().filter(|s| s.part == buffer.part);
            own.map(|stream| stream.words).sum::<i64>() as f64
        };
        let phase = Phase {
            base: middle.cycles,
            floor: middle.alone(),
            runs: self.grid().iter().product(),
            words: buffers.iter().map(words).collect(),
            sparse_drain: 0.,
        };
        let sizes: Vec<i64> = buffers.iter().map(|buffer| buffer.bytes).collect();
        let slots = buffers.iter().map(|buffer| buffer.slots);
        let tails = vec![0; sizes.len()];
        let Some(groups) = placement::place(slots, &sizes, &tails, self.hardware, || vec![&phase])
        else {
            return false;
        };
        for (id, group) in groups.iter().enumerate() {
            for &member in group {
                buffers[member].bank_group = Some(id);
            }
        }
        true
    }

    /// Prices the tile: `products` are those of the scores and the context,
    /// then the same two of a split cache's residual.
    pub fn price(&self, buffers: &[Buffer], products: &[Product]) -> Cost {
        let (scores, context) = (products[0], products[1]);
        let counts = self.counts();
        let Counts {
            steps,
            query_blocks,
            single,
        } = counts;
        let passes = self.vector_passes();
        let middle = self.middle([scores, context]);
        let alone = middle.alone();
        let shared = match self.hardware.bank_bytes {
            0 => alone,
            _ => {
                let on = |slot| alone.max(self.busiest_bank(buffers, &middle.streams, slot));
                (on(0) + on(1)) / 2.
            }
        };

        // The first step of a query block runs no pass of the running sum. It
        // finishes the block before with its products done.
        let first = passes.softmax() - passes.column;
        let mut finish = 2 * passes.output;
        if self.kernel.residual_rows() > 0 {
            let residual: i64 = products[2..].iter().map(|product| product.cycles).sum();
            finish += 3 * (passes.residual + passes.column) + passes.output + residual;
        }
        let beside = if self.rows == 1 || context.by_rows {
            context.cycles + first
        } else {
            context.cycles.max(first)
        };
        let boundary = (scores.cycles + beside + finish) as f64;
        let compute = if steps == query_blocks {
            boundary
        } else {
            shared
        };

        let copies = self.copies(&counts);
        let sweep = sweep(&copies, compute, &counts);
        let cycles =
            sweep + query_blocks as f64 * (boundary - compute) - (single * passes.output) as f64;
        let lost = (steps - query_blocks) as f64 * (shared - alone);
        Cost {
            cycles,
            dram_bytes: copies.iter().map(|copy| copy.times * copy.bytes).sum(),
            prices: self.prices(&passes, &counts, lost),
        }
    }

    /// The words of the scratchpad that hold so many elements.
    fn words(&self, elements: i64, bits: i64) -> i64 {
        ceil(elements * bits, self.hardware.vector_port())
    }
    /// The cycles a vector pass streams so many elements. It takes a vector at
    /// the pace of the output's width.
    fn streamed(&self, elements: i64) -> i64 {
        let lanes = self.hardware.lanes;
        ceil(elements, lanes) * self.words(lanes, i64::from(self.kernel.output.bits))
    }
    /// The rows of inputs the array takes for a matmul of the query rows.
    fn fed(&self, reduction: i64, columns: i64) -> i64 {
        let [inputs, outputs] = self.hardware.array;
        self.rows * ceil(reduction, inputs) * ceil(columns, outputs)
    }

    fn vector_passes(&self) -> VectorPasses {
        let (h, kernel) = (self.hardware, self.kernel);
        let pass = |elements| self.streamed(elements) + VECTOR_LAUNCH_CYCLES;
        let scores = self.rows * self.keys;
        // It writes a vector of codes and the word of a block's scale.
        let quantize = kernel.block.map_or(0, |_| {
            let codes = h.lanes * i64::from(kernel.operands.query.stored_as.bits);
            let codes = record_writes(codes, h.vector_port() / 8);
            let pace = codes + 1.;
            let pace = pace.max(self.words(h.lanes, i64::from(kernel.output.bits)) as f64);
            (ceil(scores, h.lanes) as f64 * pace).ceil() as i64 + VECTOR_LAUNCH_CYCLES
        });
        VectorPasses {
            scores: pass(scores),
            column: pass(self.rows),
            output: pass(self.rows * kernel.head),
            quantize,
            residual: pass(self.rows * kernel.residual_rows()),
        }
    }

    fn middle(&self, products: [Product; 2]) -> MiddleStep {
        let passes = self.vector_passes();
        let (mut array, mut vector) = (0, passes.softmax() + passes.output);
        for product in products {
            *(if product.by_rows && self.rows > 1 {
                &mut vector
            } else {
                &mut array
            }) += product.cycles;
        }
        MiddleStep {
            cycles: match self.rows {
                1 => array + vector,
                _ => array.max(vector),
            } as f64,
            streams: self.streams(),
        }
    }

    /// All a step streams that starts no query block: the scores of the next
    /// step, the context of this one, its softmax and the rescaled context.
    fn streams(&self) -> Vec<Stream> {
        let (kernel, h) = (self.kernel, self.hardware);
        let operands = &kernel.operands;
        let bits = |tensor: &Tensor| i64::from(tensor.stored_as.bits);
        let inputs = h.array[0];
        let (scores, context) = (
            self.fed(self.head, self.keys),
            self.fed(self.keys, self.head),
        );
        let elements = self.rows * self.keys;
        let all_scores = self.streamed(elements);
        let weight = self.head * self.keys;
        let output = self.streamed(self.rows * kernel.head);
        let scale_bits = operands.query_scale.as_ref().map_or(0, bits);
        // What the context is computed from, and where the softmax ends.
        let (probabilities, probability_bits) = match kernel.probabilities() {
            Some(dtype) => (Part::Probabilities, i64::from(dtype.bits)),
            None => (Part::Scores, i64::from(kernel.scores.bits)),
        };
        let exponentials = match kernel.block {
            Some(_) => Part::Scores,
            None => probabilities,
        };

        let mut streams = Vec::with_capacity(24);
        let mut add = |part, other_slot, words| {
            streams.push(Stream {
                part,
                other_slot,
                words,
            })
        };
        add(
            Part::Query,
            false,
            scores * self.words(inputs, bits(&operands.query)),
        );
        add(Part::Key, true, self.words(weight, bits(&operands.key)));
        add(Part::Scores, true, all_scores);
        if let Some(block) = kernel.block {
            add(Part::QueryScale, false, ceil(scores * inputs, block));
            add(Part::KeyScale, true, self.words(weight / block, scale_bits));
        }
        if operands.attn_mask.is_some() || kernel.causal_mask.is_some() {
            add(Part::Mask, true, all_scores);
        }
        add(
            probabilities,
            true,
            context * self.words(inputs, probability_bits),
        );
        add(Part::Value, true, self.words(weight, bits(&operands.value)));
        add(Part::Context, true, self.streamed(self.rows * self.head));
        add(Part::Scores, false, 2 * all_scores);
        add(exponentials, false, 2 * all_scores);
        if let Some(block) = kernel.block {
            add(Part::ProbabilityScale, true, ceil(context * inputs, block));
            add(
                Part::ValueScale,
                true,
                self.words(weight / block, scale_bits),
            );
            add(Part::Scores, false, all_scores);
            add(Part::Probabilities, false, all_scores);
            add(Part::ProbabilityScale, false, ceil(elements, h.lanes));
        }
        add(Part::Context, false, 2 * output);
        add(Part::Context, true, output);
        streams
    }

    /// The most words that a middle step asks of one bank, on the steps whose
    /// number leaves this remainder by two.
    fn busiest_bank(&self, buffers: &[Buffer], streams: &[Stream], step: i64) -> f64 {
        let bank = self.hardware.bank_bytes;
        let groups = buffers.iter().filter_map(|b| b.bank_group).max();
        let mut most: f64 = 0.;
        for group in 0..groups.map_or(0, |last| last + 1) {
            let members = || buffers.iter().filter(move |b| b.bank_group == Some(group));
            let region = ceil(members().map(|b| b.bytes).sum(), bank);
            let slots = members().map(|b| b.slots).max().unwrap_or(1);
            let mut words = vec![0.; (slots * region) as usize];
            let mut offset = 0;
            for buffer in members().filter(|buffer| buffer.bytes > 0) {
                for other_slot in [false, true] {
                    let own = |s: &&Stream| s.part == buffer.part && s.other_slot == other_slot;
                    let all: i64 = streams.iter().filter(own).map(|s| s.words).sum();
                    let slot = (step + i64::from(other_slot)) % buffer.slots;
                    let start = offset + slot * region * bank;
                    let end = start + buffer.bytes;
                    for id in start / bank..ceil(end, bank) {
                        let held = end.min((id + 1) * bank) - start.max(id * bank);
                        words[id as usize] += all as f64 * (held as f64 / buffer.bytes as f64);
                    }
                }
                offset += buffer.bytes;
            }
            most = words.into_iter().fold(most, f64::max);
        }
        most
    }

    fn counts(&self) -> Counts {
        let kernel = self.kernel;
        let batch: i64 = kernel.batch.iter().product();
        let query_blocks = kernel.rows / self.rows;
        // Rows of a causal attention see no key behind their own place.
        let last = |block: i64| match kernel.causal_mask {
            Some(_) => (block * self.rows % kernel.query_rows + self.rows - 1) / self.keys,
            None => kernel.key_rows / self.keys - 1,
        };
        let blocks = || (0..query_blocks).map(last);
        let single = batch * blocks().filter(|&last| last == 0).count() as i64;
        Counts {
            steps: batch * blocks().map(|last| last + 1).sum::<i64>(),
            query_blocks: batch * query_blocks,
            // The last block of all ends behind the loops.
            single: single - i64::from(last(query_blocks - 1) == 0),
        }
    }

    /// The store of the output, then all loads.
    fn copies(&self, counts: &Counts) -> Vec<Copies> {
        let (h, kernel, operands) = (self.hardware, self.kernel, &self.kernel.operands);
        let (rows, keys, head) = (self.rows, self.keys, kernel.head);
        let residual = kernel.residual_rows();
        let blocks = |elements| kernel.block.map_or(0, |block| ceil(elements, block));
        let (steps, starts) = (counts.steps, counts.query_blocks);
        let copy = |elements: i64, bits: i64, tensor: Option<&Tensor>, times: i64| {
            let bytes = ceil(elements * bits, 8);
            // Of a padded operand only its own elements are read.
            let bytes = match tensor.and_then(|tensor| Some((tensor.unpadded?, tensor))) {
                Some((own, tensor)) => {
                    let whole: i64 = tensor.shape.iter().product();
                    (bytes as f64 * (own as f64 / whole as f64)).ceil() as i64
                }
                None => bytes,
            };
            Copies {
                bytes,
                cycles: h.transfer(bytes),
                times,
            }
        };
        // One mask for all heads of a group is read again for the rows of each.
        let mask = |tensor: &Tensor, columns: i64, times: i64| {
            let heads = tensor.shape.iter().rev().nth(2).copied().unwrap_or(1);
            let repeats = heads == 1 && kernel.rows > kernel.query_rows;
            let held = match repeats {
                true => rows.min(kernel.query_rows),
                false => rows,
            };
            let bits = i64::from(tensor.stored_as.bits);
            let one = copy(held * columns, bits, Some(tensor), times);
            let pieces = rows / held;
            Copies {
                bytes: pieces * one.bytes,
                cycles: pieces * one.cycles,
                ..one
            }
        };
        let mut copies = vec![copy(
            rows * head,
            i64::from(kernel.output.bits),
            None,
            starts,
        )];
        let plain = [
            (Some(&operands.query), rows * head, starts),
            (Some(&operands.key), head * keys, steps),
            (Some(&operands.value), keys * head, steps),
            (operands.query_scale.as_ref(), rows * blocks(head), starts),
            (operands.key_scale.as_ref(), blocks(head) * keys, steps),
            (operands.value_scale.as_ref(), blocks(keys) * head, steps),
            (operands.query_residual.as_ref(), rows * head, starts),
            (operands.key_residual.as_ref(), head * residual, starts),
            (operands.value_residual.as_ref(), residual * head, starts),
        ];
        for (tensor, elements, times) in plain {
            let Some(tensor) = tensor else { continue };
            let bits = i64::from(tensor.stored_as.bits);
            copies.push(copy(elements, bits, Some(tensor), times));
        }
        if let Some(tensor) = &operands.attn_mask {
            let times = if self.moves_mask(tensor) { steps } else { 1 };
            copies.push(mask(tensor, keys, times));
        }
        if let Some(tensor) = &operands.residual_mask {
            copies.push(mask(tensor, residual, starts));
        }
        if let Some(mask) = kernel.causal_mask {
            // Its table has the output's dtype unless it holds bits.
            let bits = mask.bits.min(kernel.output.bits);
            copies.push(copy(rows * keys, bits.into(), None, steps));
        }
        copies
    }

    /// The prices of the vector passes. The cycles that middle steps lose to
    /// shared banks are spread over the passes by the words they stream.
    fn prices(
        &self,
        passes: &VectorPasses,
        counts: &Counts,
        lost: f64,
    ) -> Vec<((i64, bool), Price)> {
        #[derive(Default)]
        struct Row {
            cycles: i64,
            words: i64,
            runs: i64,
        }
        let kernel = self.kernel;
        let (steps, starts) = (counts.steps, counts.query_blocks);
        let (scores, output) = (self.rows * self.keys, self.rows * kernel.head);
        let residual = self.rows * kernel.residual_rows();
        let split = residual > 0;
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
        add((self.rows, false), passes.column, 0, 0);
        let streamed = self.streamed(scores);
        add((scores, false), passes.scores, 4 * streamed, 3 * steps);
        let finishes = 2 * starts - counts.single + if split { starts } else { 0 };
        let runs = steps - starts + finishes;
        add(
            (output, false),
            passes.output,
            3 * self.streamed(output),
            runs,
        );
        if kernel.block.is_some() {
            let words = 2 * streamed + ceil(scores, self.hardware.lanes);
            add((scores, true), passes.quantize, words, steps);
        }
        if split {
            add((residual, false), passes.residual, 0, 3 * starts);
        }
        let all: i64 = rows.values().map(|row| row.words).sum();
        let priced = |row: Row| {
            let share = lost * row.words as f64 / all as f64 / row.runs.max(1) as f64;
            Price {
                vector: true,
                span: row.cycles + share.round_ties_even() as i64,
                ..Price::default()
            }
        };
        rows.into_iter()
            .map(|(key, row)| (key, priced(row)))
            .collect()
    }
}

impl VectorPasses {
    /// The passes that make probabilities of the scores of a step and keep the
    /// running maximum and sum.
    fn softmax(&self) -> i64 {
        3 * self.scores + 3 * self.column + self.quantize
    }
}

impl MiddleStep {
    /// Its cycles when every stream has a port of its own.
    fn alone(&self) -> f64 {
        let words = self.streams.iter().map(|stream| stream.words as f64);
        words.fold(self.cycles, f64::max)
    }
}

/// The cycles of all steps with their copies, when each computes so long. A
/// copy runs beside the step before the one it is for.
fn sweep(copies: &[Copies], compute: f64, counts: &Counts) -> f64 {
    let steps = counts.steps;
    let store = copies[0].cycles as f64;
    let loads = copies[1..].iter().map(|copy| copy.cycles).sum::<i64>() as f64;
    if steps == 1 {
        return loads + compute + store;
    }
    let period = steps / counts.query_blocks;
    let every = copies[1..].iter().filter(|copy| steps / copy.times == 1);
    let every = every.map(|copy| copy.cycles).sum::<i64>() as f64;
    let each = every + if period == 1 { store } else { 0. };
    let rest = loads + store - each;
    // The steps that also make the copies which not every step makes.
    let full = if period > 1 {
        steps / period
    } else {
        i64::from(rest > 0.)
    };
    let first_two = (loads + store).max(compute) + each.max(compute);
    let ends = loads + every.max(compute) + store.max(compute) + store;
    (steps - full) as f64 * each.max(compute) + full as f64 * (each + rest).max(compute) - first_two
        + ends
}
