//! What a tile of a flash attention costs. Its loop nest walks blocks of query
//! rows and, inside, blocks of key rows. A step computes the scores of its own
//! block on the array, then the context of the block before beside the softmax
//! of the scores on the vector unit. The first step of a query block also ends
//! the block before. The price issues these passes and copies one by one on the
//! timeline of the other kernels.
use super::placement;
use super::timing::Clock;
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

#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub part: Part,
    pub bytes: i64,
    pub slots: i64,
    /// None in a build without banks.
    pub bank_group: Option<usize>,
}

/// A matmul of a step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Product {
    /// Of all its rows, without copies.
    pub cycles: i64,
    /// Each row is a dot product of its own.
    pub by_rows: bool,
    pub price: Price,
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
#[derive(Clone, Debug, PartialEq)]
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
    part: Part,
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
                ..Product::default()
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
        let counts = self.counts();
        let middle = self.middle([products[0], products[1]]);
        let alone = middle.alone();
        let shared = match self.hardware.bank_bytes {
            0 => alone,
            _ => {
                let on = |slot| alone.max(self.busiest_bank(buffers, &middle.streams, slot));
                (on(0) + on(1)) / 2.
            }
        };
        let lost = (counts.steps - counts.query_blocks) as f64 * (shared - alone);
        let prices = self.prices(&self.vector_passes(), &counts, lost);
        let copies = self.copies(&counts);
        let mut nest = Nest::new(self, products, &prices, &copies);
        nest.walk();
        nest.clock.start();
        nest.walk();
        Cost {
            cycles: nest.clock.end() as f64,
            dram_bytes: copies.iter().map(|copy| copy.times * copy.bytes).sum(),
            prices,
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

    fn middle(&self, [scores, context]: [Product; 2]) -> MiddleStep {
        let passes = self.vector_passes();
        let in_turn = |product: Product| product.by_rows || self.rows == 1;
        let cycles = if in_turn(scores) || in_turn(context) {
            scores.cycles + passes.softmax() + context.cycles + passes.output
        } else {
            // The softmax waits for the scores, and the output of the step
            // before runs beside them.
            scores.cycles.max(passes.output) + passes.softmax().max(context.cycles)
        };
        MiddleStep {
            cycles: cycles as f64,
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

    /// The last block of keys that a block of query rows sees: those of a causal
    /// attention see no key behind their own place.
    fn last_seen(&self, block: i64) -> i64 {
        let kernel = self.kernel;
        match kernel.causal_mask {
            Some(_) => (block * self.rows % kernel.query_rows + self.rows - 1) / self.keys,
            None => kernel.key_rows / self.keys - 1,
        }
    }

    fn counts(&self) -> Counts {
        let kernel = self.kernel;
        let batch: i64 = kernel.batch.iter().product();
        let query_blocks = kernel.rows / self.rows;
        let last = |block| self.last_seen(block);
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
        let copy = |part, elements: i64, bits: i64, tensor: Option<&Tensor>, times: i64| {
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
                part,
                bytes,
                cycles: h.transfer(bytes),
                times,
            }
        };
        // One mask for all heads of a group is read again for the rows of each.
        let mask = |part, tensor: &Tensor, columns: i64, times: i64| {
            let heads = tensor.shape.iter().rev().nth(2).copied().unwrap_or(1);
            let repeats = heads == 1 && kernel.rows > kernel.query_rows;
            let held = match repeats {
                true => rows.min(kernel.query_rows),
                false => rows,
            };
            let bits = i64::from(tensor.stored_as.bits);
            let one = copy(part, held * columns, bits, Some(tensor), times);
            let pieces = rows / held;
            Copies {
                bytes: pieces * one.bytes,
                cycles: pieces * one.cycles,
                ..one
            }
        };
        let mut copies = vec![copy(
            Part::Output,
            rows * head,
            i64::from(kernel.output.bits),
            None,
            starts,
        )];
        let plain = [
            (Part::Query, Some(&operands.query), rows * head, starts),
            (Part::Key, Some(&operands.key), head * keys, steps),
            (Part::Value, Some(&operands.value), keys * head, steps),
            (
                Part::QueryScale,
                operands.query_scale.as_ref(),
                rows * blocks(head),
                starts,
            ),
            (
                Part::KeyScale,
                operands.key_scale.as_ref(),
                blocks(head) * keys,
                steps,
            ),
            (
                Part::ValueScale,
                operands.value_scale.as_ref(),
                blocks(keys) * head,
                steps,
            ),
            (
                Part::ResidualQuery,
                operands.query_residual.as_ref(),
                rows * head,
                starts,
            ),
            (
                Part::ResidualKey,
                operands.key_residual.as_ref(),
                head * residual,
                starts,
            ),
            (
                Part::ResidualValue,
                operands.value_residual.as_ref(),
                residual * head,
                starts,
            ),
        ];
        for (part, tensor, elements, times) in plain {
            let Some(tensor) = tensor else { continue };
            let bits = i64::from(tensor.stored_as.bits);
            copies.push(copy(part, elements, bits, Some(tensor), times));
        }
        if let Some(tensor) = &operands.attn_mask {
            let times = if self.moves_mask(tensor) { steps } else { 1 };
            copies.push(mask(Part::Mask, tensor, keys, times));
        }
        if let Some(tensor) = &operands.residual_mask {
            copies.push(mask(Part::ResidualMask, tensor, residual, starts));
        }
        if let Some(mask) = kernel.causal_mask {
            // Its table has the output's dtype unless it holds bits.
            let bits = mask.bits.min(kernel.output.bits);
            copies.push(copy(Part::Mask, rows * keys, bits.into(), None, steps));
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

/// A slot of a tile.
type Tile = (Part, usize);

/// The tiles a softmax reads and writes.
struct Softmax {
    elements: i64,
    scores: Tile,
    /// The running maximum before the block, None ahead of the first one.
    before: Option<Tile>,
    after: Tile,
    sum: Tile,
    /// It starts the running sum and does not add to it.
    starts: bool,
}

/// The loop nest of a tile, issued on a clock in the order the builder has.
struct Nest<'a> {
    step: &'a Step<'a>,
    products: &'a [Product],
    prices: &'a [((i64, bool), Price)],
    copies: &'a [Copies],
    clock: Clock,
    /// The slots that belong to the step and to its block of query rows.
    slot: usize,
    sweep: usize,
    /// The blocks of keys the query rows before saw, 0 ahead of the first.
    before: i64,
}

/// The two slots of the running output: itself, and the last context.
const OUTPUT: Tile = (Part::Context, 0);
const PRODUCT: Tile = (Part::Context, 1);
const ROW: Tile = (Part::RowTemporary, 0);
const ALPHA: Tile = (Part::Alpha, 0);

impl<'a> Nest<'a> {
    fn new(
        step: &'a Step<'a>,
        products: &'a [Product],
        prices: &'a [((i64, bool), Price)],
        copies: &'a [Copies],
    ) -> Self {
        Self {
            step,
            products,
            prices,
            copies,
            clock: Clock::new(Part::ResidualMax as usize + 1),
            slot: 0,
            sweep: 0,
            before: 0,
        }
    }

    fn walk(&mut self) {
        (self.slot, self.sweep, self.before) = (0, 0, 0);
        self.load(&[Part::Query, Part::QueryScale], 0);
        if !self.moves_mask() {
            self.load(&[Part::Mask], 0);
        }
        self.load_key(0);
        let heads: i64 = self.step.kernel.batch.iter().product();
        // Every slot is back in its place after two.
        self.repeat((heads - 1) / 2, |nest| {
            nest.head(false);
            nest.head(false);
        });
        if heads % 2 == 0 {
            self.head(false);
        }
        self.head(true);
        self.attend();
        self.end_sweep(true);
    }

    /// Does one thing so many times. Once two repeats in a row move every time
    /// they move by the same amount, each further one does.
    fn repeat(&mut self, count: i64, once: impl Fn(&mut Self)) {
        let mut last = None;
        for left in (0..count).rev() {
            let before = self.clock.times();
            once(self);
            if self.clock.is_noting() {
                break;
            }
            let advance = self.clock.advance(&before);
            if let Some(cycles) = advance.filter(|_| advance == last) {
                self.clock.skip(&before, left * cycles);
                break;
            }
            last = advance;
        }
    }

    fn moves_mask(&self) -> bool {
        let kernel = self.step.kernel;
        let given = kernel.operands.attn_mask.as_ref();
        kernel.causal_mask.is_some() || given.is_some_and(|mask| self.step.moves_mask(mask))
    }

    /// The blocks of query rows of a head.
    fn head(&mut self, is_last: bool) {
        let blocks = self.step.kernel.rows / self.step.rows;
        let step = self.step;
        let further = blocks - i64::from(is_last);
        if step.kernel.causal_mask.is_some() {
            (0..further).for_each(|block| self.sweep(step.last_seen(block), false));
        } else {
            let pair = |nest: &mut Self| {
                nest.sweep(step.last_seen(0), false);
                nest.sweep(step.last_seen(0), false);
            };
            self.repeat(further / 2, pair);
            if further % 2 == 1 {
                self.sweep(step.last_seen(0), false);
            }
        }
        if is_last {
            self.sweep(step.last_seen(blocks - 1), true);
        }
    }

    /// The blocks of keys that a block of query rows sees.
    fn sweep(&mut self, last: i64, ends_all: bool) {
        let ahead = last.min(2);
        (0..ahead).for_each(|block| self.step(block, last, false));
        let middle = last - ahead;
        self.repeat(middle / 2, |nest| {
            nest.step(2, last, false);
            nest.step(2, last, false);
        });
        if middle % 2 == 1 {
            self.step(2, last, false);
        }
        self.step(last, last, ends_all);
    }

    fn step(&mut self, block: i64, last: i64, ends_all: bool) {
        let (slot, next) = (self.slot, 1 - self.slot);
        let ends = block == last;
        if !ends_all {
            self.load_key(next);
        }
        self.load(&[Part::Value, Part::ValueScale], next);
        if ends && !ends_all {
            self.load(&[Part::Query, Part::QueryScale], 1 - self.sweep);
        }
        if ends {
            let residual = [
                Part::ResidualQuery,
                Part::ResidualKey,
                Part::ResidualValue,
                Part::ResidualMask,
            ];
            self.load(&residual, self.sweep);
        }

        let sweep = self.sweep;
        let mask = if self.moves_mask() { slot } else { 0 };
        let factors = [
            (Part::Query, sweep),
            (Part::QueryScale, sweep),
            (Part::Key, slot),
            (Part::KeyScale, slot),
        ];
        self.multiply(0, &factors, &[(Part::Mask, mask)], (Part::Scores, slot));
        if self.before > 0 || block > 0 {
            self.attend();
        }
        let scores = self.step.rows * self.step.keys;
        self.softmax(&Softmax {
            elements: scores,
            scores: (Part::Scores, slot),
            before: (block > 0).then_some((Part::RunningMax, slot)),
            after: (Part::RunningMax, next),
            sum: (Part::RunningSum, sweep),
            starts: block == 0,
        });
        if self.step.kernel.block.is_some() {
            let made = [(Part::Probabilities, slot), (Part::ProbabilityScale, slot)];
            self.pass((scores, true), &[(Part::Scores, slot)], &made);
        }
        match block {
            0 if self.before > 0 => self.end_sweep(self.before > 1),
            0 => {}
            1 => self.pass(self.output(), &[ALPHA, PRODUCT], &[OUTPUT]),
            _ => self.pass(self.output(), &[OUTPUT, PRODUCT, ALPHA], &[OUTPUT]),
        }
        if ends {
            (self.sweep, self.before) = (1 - sweep, last + 1);
        }
        self.slot = next;
    }

    /// The context of the block of keys of the step before.
    fn attend(&mut self) {
        let before = 1 - self.slot;
        let probabilities = match self.step.kernel.block {
            Some(_) => Part::Probabilities,
            None => Part::Scores,
        };
        let factors = [
            (probabilities, before),
            (Part::ProbabilityScale, before),
            (Part::Value, self.slot),
            (Part::ValueScale, self.slot),
        ];
        self.multiply(1, &factors, &[], PRODUCT);
    }

    fn softmax(&mut self, tiles: &Softmax) {
        let rows = (self.step.rows, false);
        let all = (tiles.elements, false);
        let before: Vec<_> = tiles.before.into_iter().collect();
        self.pass(all, &[tiles.scores], &[ROW]);
        self.pass(rows, &[&before[..], &[ROW]].concat(), &[tiles.after]);
        self.pass(rows, &[&before[..], &[tiles.after]].concat(), &[ALPHA]);
        self.pass(all, &[tiles.scores, tiles.after], &[tiles.scores]);
        if tiles.starts {
            self.pass(all, &[tiles.scores], &[tiles.sum]);
        } else {
            self.pass(all, &[tiles.scores], &[ROW]);
            self.pass(rows, &[ALPHA, tiles.sum, ROW], &[tiles.sum]);
        }
    }

    /// Finishes the output of the query rows before and stores it.
    fn end_sweep(&mut self, adds: bool) {
        let sweep = 1 - self.sweep;
        let sum = (Part::RunningSum, sweep);
        if adds {
            self.pass(self.output(), &[OUTPUT, PRODUCT], &[OUTPUT]);
        }
        let residual = self.step.kernel.residual_rows();
        if residual > 0 {
            let scores = (Part::ResidualScores, 0);
            let factors = [(Part::ResidualQuery, sweep), (Part::ResidualKey, sweep)];
            self.multiply(2, &factors, &[(Part::ResidualMask, sweep)], scores);
            self.softmax(&Softmax {
                elements: self.step.rows * residual,
                scores,
                before: Some((Part::RunningMax, self.slot)),
                after: (Part::ResidualMax, 0),
                sum,
                starts: false,
            });
            let context = (Part::ResidualContext, 0);
            self.multiply(3, &[scores, (Part::ResidualValue, sweep)], &[], context);
            self.pass(self.output(), &[ALPHA, OUTPUT, context], &[OUTPUT]);
        }
        let from = if adds || residual > 0 {
            OUTPUT
        } else {
            PRODUCT
        };
        self.pass(self.output(), &[from, sum], &[(Part::Output, 0)]);
        self.clock
            .copy(place((Part::Output, 0)), false, self.copies[0].cycles);
    }

    fn output(&self) -> (i64, bool) {
        (self.step.rows * self.step.kernel.head, false)
    }

    /// A pass of the vector unit, by its elements and whether it quantizes.
    fn pass(&mut self, size: (i64, bool), read: &[Tile], written: &[Tile]) {
        let found = self.prices.iter().find(|(priced, _)| *priced == size);
        let price = found.map_or_else(Price::default, |&(_, price)| price);
        self.clock
            .issue(&price, &[], &places(read), &places(written));
    }

    /// A product, with what the vector unit reads beside it.
    fn multiply(&mut self, nth: usize, factors: &[Tile], beside: &[Tile], into: Tile) {
        let product = self.products[nth];
        let rows = if product.by_rows { self.step.rows } else { 1 };
        let (factors, beside) = (places(factors), places(beside));
        self.repeat(rows, |nest| {
            nest.clock
                .issue(&product.price, &factors, &beside, &places(&[into]))
        });
    }

    fn load_key(&mut self, slot: usize) {
        self.load(&[Part::Key, Part::KeyScale], slot);
        if self.moves_mask() {
            self.load(&[Part::Mask], slot);
        }
    }

    fn load(&mut self, parts: &[Part], slot: usize) {
        for copy in self.copies.iter().filter(|copy| parts.contains(&copy.part)) {
            self.clock.copy(place((copy.part, slot)), true, copy.cycles);
        }
    }
}

/// The number the clock has for a slot.
fn place((part, slot): Tile) -> usize {
    2 * part as usize + slot
}
fn places(tiles: &[Tile]) -> Vec<usize> {
    tiles.iter().map(|&tile| place(tile)).collect()
}
