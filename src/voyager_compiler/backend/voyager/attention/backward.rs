//! The loop nest of the backward of a flash attention.
//!
//! It walks the blocks of query rows and, for each, the blocks of keys that its
//! rows see, as the attention itself does. A step computes the scores of its
//! block again and, from each row's maximum and sum that the attention kept,
//! their probabilities; then the gradient of the scores; then what the block
//! adds to the gradients of the value, the key and the query. Scores and their
//! gradients lie as `[keys, rows]`.
//!
//! The gradient of the query's block is stored when its last block of keys is
//! done. Those of the key and the value stay on chip for a whole head, and are
//! stored behind its last block of rows.
use super::{slot_of, turn, Nest, Of, Place, Step, TileOp};
use crate::backend::voyager::cost::attention::BackwardPass;
use crate::codegen::bufferize::attention::{
    KEY_GRADIENT, QUERY_GRADIENT, SCORES_AGAIN, SCORE_GRADIENT, VALUE_GRADIENT,
};
use crate::codegen::bufferize::create::ints;
use crate::codegen::bufferize::Metadata;
use crate::codegen::ir::module::{Arg, Module, Result, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::Part;
use Of::{Fixed, Made, Tile as Read};

/// What a load of a block of rows brings: the tile, whether its last two dims are swapped,
/// and whether it holds scales of blocks along the rows. Those of codes come with them.
const BY_ROWS: [(Part, bool, bool); 10] = [
    (Part::Query, false, false),
    (Part::QuerySwapped, true, false),
    (Part::Gradient, false, false),
    (Part::GradientSwapped, true, false),
    (Part::Output, false, false),
    (Part::PlainGradient, false, false),
    (Part::QueryScale, false, true),
    (Part::QuerySwappedScale, true, false),
    (Part::GradientScale, false, true),
    (Part::GradientSwappedScale, true, false),
];
/// The same of a block of keys.
const BY_KEYS: [(Part, bool, bool); 6] = [
    (Part::Key, false, false),
    (Part::KeySwapped, true, false),
    (Part::Value, false, false),
    (Part::KeyScale, false, false),
    (Part::KeySwappedScale, true, true),
    (Part::ValueScale, false, false),
];
/// The maximum and the sum of each row.
const OF_A_ROW: [(Part, &str); 2] = [(Part::RunningMax, "row_max"), (Part::RunningSum, "row_sum")];

impl Nest<'_> {
    /// Writes the nest at the insert point.
    pub fn write_backward(&mut self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.allocate_tiles(m, metadata)?;
        let steps = self.walk.steps()?;
        let zero = Arg::Int(0);
        let place = self.place(m, &zero, &zero)?;
        self.load_rows(m, &zero, &place)?;
        if self.walk.loads_mask_once() {
            self.load_mask(m, &zero, &place)?;
        }
        if self.loads_keys_ahead() {
            self.load_keys(m, &zero, &place)?;
        }
        self.load_changing_mask(m, &zero, &place)?;
        let first = vec![zero.clone(), zero];
        m.repeat((0, steps), first, |m, number, carried| {
            let step = Step {
                number: number.clone(),
                sweep: carried[0].clone(),
                block: carried[1].clone(),
            };
            self.step_back(m, metadata, &step, steps)
        })?;
        Ok(())
    }

    /// A step. Returns the sweep and the block of keys of the next one.
    fn step_back(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        step: &Step,
        steps: i64,
    ) -> Result<Vec<Arg>> {
        let (zero, one) = (Arg::Int(0), Arg::Int(1));
        let rows_of = self.walk.batch();
        let now = self.place(m, &step.sweep, &step.block)?;
        let last = self.last_seen(m, &now[rows_of])?;
        let ends = m.compare("eq", &step.block, &last)?;
        let next_sweep = m.arith(ops::ADDI, &step.sweep, &one)?;
        let next_sweep = m.select(&ends, &next_sweep, &step.sweep)?;
        let next_block = m.arith(ops::ADDI, &step.block, &one)?;
        let next_block = m.select(&ends, &zero, &next_block)?;
        let next_step = m.arith(ops::ADDI, &step.number, &one)?;
        let is_more = m.compare("slt", &next_step, &Arg::Int(steps))?;
        let (sweep, turned) = (turn(m, &step.sweep)?, turn(m, &step.number)?);
        let plan = self.walk.plan;
        let of_keys = slot_of(plan.holds_keys, &turned, &step.block);
        m.when(&is_more, |m| {
            let next = self.place(m, &next_sweep, &next_block)?;
            let next_turned = turn(m, &next_step)?;
            if self.loads_keys_ahead() {
                // What stays on chip is loaded for the first rows that see it.
                let slot = slot_of(plan.holds_keys, &next_turned, &next_block);
                let is_due = self.is_due(m, plan.holds_keys, &next)?;
                m.when(&is_due, |m| self.load_keys(m, &slot, &next))?;
            }
            self.load_changing_mask(m, &next_turned, &next)
        })?;
        let starts_another = m.arith(ops::ANDI, &ends, &is_more)?;
        m.when(&starts_another, |m| {
            let next = self.place(m, &next_sweep, &next_block)?;
            let slot = turn(m, &next_sweep)?;
            self.load_rows(m, &slot, &next)
        })?;
        if !self.loads_keys_ahead() {
            let is_due = self.is_due(m, true, &now)?;
            m.when(&is_due, |m| self.load_keys(m, &step.block, &now))?;
        }
        let starts = m.compare("eq", &step.block, &zero)?;
        m.when(&starts, |m| self.sum_by_row(m, metadata, &sweep))?;

        let hides = self.hides(m, &now)?;
        self.score_again(m, metadata, &sweep, [&of_keys, &turned], &hides)?;
        self.share_again(m, metadata, &sweep)?;
        self.score_gradient(m, metadata, &sweep, &of_keys)?;

        // A block of keys gets its first part from the first block of rows that sees it.
        let is_new = self.is_due(m, true, &now)?;
        let key = m.arith(ops::MULI, &step.block, &Arg::Int(self.walk.plan.keys))?;
        let pick = |m: &mut Module, part, slot: &Arg| self.slot(m, part, slot);
        let (shares, gradient) = (self.tiles[&Part::Probabilities], self.tiles[&Part::Scores]);
        let sums_in_dram = self.walk.plan.sums_in_dram;
        let of_block = |m: &mut Module, part| {
            if sums_in_dram {
                return self.slot(m, part, &turned);
            }
            let whole = self.tiles[&part];
            let rows = m[whole].typ.shape().len() - 2;
            m.along(whole, rows, &key, self.walk.plan.keys)
        };
        // Sums in DRAM: a block that earlier rows have added to is loaded for this step.
        let block_start = match sums_in_dram {
            true => self.start(m, &now, rows_of + 1, self.walk.plan.keys)?,
            false => vec![],
        };
        if sums_in_dram {
            let results = [Part::KeyGradient, Part::ValueGradient];
            m.either(&is_new, |m, is_new| {
                for (part, &from) in results.into_iter().zip(&self.further) {
                    if !is_new {
                        let into = self.slot(m, part, &turned)?;
                        m.load(from, into, block_start.clone(), vec![])?;
                    }
                }
                Ok(())
            })?;
        }
        // Each GEMM on codes reads what it sums over in blocks: those of the probabilities
        // and of the scores' gradient are made for it.
        let made = [Part::ProbabilityScale, Part::ProbabilityCodes];
        let shares = self.codes(
            m,
            metadata,
            shares,
            made,
            ("probs", -1, BackwardPass::ShareCodes),
        )?;
        let factors = [shares, pick(m, Part::Gradient, &sweep)?];
        let scales = [Part::ProbabilityScale, Part::GradientScale];
        let scales = self.scales(m, scales, [&zero, &sweep])?;
        let into = of_block(m, Part::ValueGradient)?;
        let part = Part::ValuePart;
        self.add_part(
            m,
            metadata,
            VALUE_GRADIENT,
            (factors, scales),
            part,
            into,
            &is_new,
        )?;

        let made = [Part::ErrorByRowsScale, Part::ErrorByRows];
        let by_rows = self.codes(
            m,
            metadata,
            gradient,
            made,
            ("error", -1, BackwardPass::ErrorByRows),
        )?;
        let factors = [by_rows, pick(m, Part::Query, &sweep)?];
        let scales = [Part::ErrorByRowsScale, Part::QueryScale];
        let scales = self.scales(m, scales, [&zero, &sweep])?;
        let into = of_block(m, Part::KeyGradient)?;
        let part = Part::KeyPart;
        self.add_part(
            m,
            metadata,
            KEY_GRADIENT,
            (factors, scales),
            part,
            into,
            &is_new,
        )?;

        let made = [Part::ErrorByKeysScale, Part::ErrorByKeys];
        let by_keys = self.codes(
            m,
            metadata,
            gradient,
            made,
            ("error", -2, BackwardPass::ErrorByKeys),
        )?;
        let factors = [pick(m, Part::KeySwapped, &of_keys)?, by_keys];
        let scales = [Part::KeySwappedScale, Part::ErrorByKeysScale];
        let scales = self.scales(m, scales, [&of_keys, &zero])?;
        let into = pick(m, Part::QueryGradient, &sweep)?;
        let part = Part::QueryPart;
        self.add_part(
            m,
            metadata,
            QUERY_GRADIENT,
            (factors, scales),
            part,
            into,
            &starts,
        )?;

        if sums_in_dram {
            let results = [Part::KeyGradient, Part::ValueGradient];
            for (part, &into) in results.into_iter().zip(&self.further) {
                let from = self.slot(m, part, &turned)?;
                m.store(from, into, block_start.clone(), vec![])?;
            }
        }
        m.when(&ends, |m| {
            let from = self.slot(m, Part::QueryGradient, &sweep)?;
            let start = self.start(m, &now, rows_of, self.walk.plan.rows)?;
            let order = swapped(start.len());
            m.store(from, self.output, start, vec![("permutation", order)])
        })?;
        let last_rows = Arg::Int(self.walk.plan.grid[rows_of] - 1);
        let is_last = m.compare("eq", &now[rows_of], &last_rows)?;
        let ends_head = m.arith(ops::ANDI, &ends, &is_last)?;
        let ends_head = match sums_in_dram {
            true => Arg::Bool(false),
            false => ends_head,
        };
        m.when(&ends_head, |m| {
            let mut start = now[..rows_of].to_vec();
            start.extend([zero.clone(), zero.clone()]);
            let results = [Part::KeyGradient, Part::ValueGradient];
            for (part, &into) in results.into_iter().zip(&self.further) {
                m.store(self.tiles[&part], into, start.clone(), vec![])?;
            }
            Ok(())
        })?;
        Ok(vec![next_sweep, next_block])
    }

    /// A tile as the codes that a GEMM reads, with blocks along `axis`: itself, if the
    /// attention is not quantized.
    fn codes(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        from: ValueId,
        [scale, codes]: [Part; 2],
        (kind, axis, pass): (&str, i64, BackwardPass),
    ) -> Result<ValueId> {
        if !self.walk.is_quantized() {
            return Ok(from);
        }
        let into = [self.tiles[&scale], self.tiles[&codes]];
        self.quantize(m, metadata, from, into, kind, axis, Some(pass.key()))?;
        Ok(into[1])
    }

    /// Loads what a block of rows reads: query, gradient and result, and of each row
    /// the maximum and the sum, which lie in one row on chip.
    fn load_rows(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        self.load_blocks(
            m,
            &BY_ROWS,
            slot,
            at,
            self.walk.batch(),
            self.walk.plan.rows,
        )?;
        let start = self.start(m, at, self.walk.batch(), self.walk.plan.rows)?;
        for (part, name) in OF_A_ROW {
            let into = self.slot(m, part, slot)?;
            let mut shape = m[into].typ.shape().to_vec();
            let rank = shape.len();
            shape.swap(rank - 2, rank - 1);
            let into = m.reshaped(into, &shape)?;
            self.load(m, name, into, start.clone(), false, None)?;
        }
        Ok(())
    }

    /// Loads the keys and values of a step.
    fn load_keys(&self, m: &mut Module, slot: &Arg, at: &Place) -> Result<()> {
        let along = self.walk.batch() + 1;
        self.load_blocks(m, &BY_KEYS, slot, at, along, self.walk.plan.keys)
    }

    /// Loads the tiles of a block of so many rows, or keys, that the plan has. `along` is
    /// the dim of the grid that counts the blocks.
    fn load_blocks(
        &self,
        m: &mut Module,
        tiles: &[(Part, bool, bool)],
        slot: &Arg,
        at: &Place,
        along: usize,
        rows: i64,
    ) -> Result<()> {
        let block = self.walk.block()?.unwrap_or(1);
        for &(part, swaps, is_scale_along) in tiles {
            if !self.tiles.contains_key(&part) {
                continue;
            }
            let Some(name) = self.walk.operand_of(part) else {
                continue;
            };
            let rows = if is_scale_along { rows / block } else { rows };
            let start = self.start(m, at, along, rows)?;
            let into = self.slot(m, part, slot)?;
            self.load(m, name, into, start, swaps, None)?;
        }
        Ok(())
    }

    /// Writes a GEMM of a step into a tile, scaled and masked if a mask is given. Codes
    /// are read with the `scales` of their blocks.
    fn product(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        nth: usize,
        [left, right]: [ValueId; 2],
        scales: Option<[ValueId; 2]>,
        mask: Option<Option<ValueId>>,
        into: ValueId,
    ) -> Result<()> {
        let gemm = &self.walk.plan.gemms[nth];
        let mut tile_ops: Vec<TileOp> = vec![];
        let hidden = mask.flatten().map(|mask| self.mask(&mut tile_ops, mask));
        let mut named = vec![];
        if let Some([left, right]) = scales {
            let block = self.walk.block()?.unwrap_or(1);
            named.push(("input_scale", Read(left)));
            named.push(("weight_scale", Read(right)));
            named.push(("block_size", Fixed(Arg::Int(block))));
        }
        let shapes = [left, right].map(|tile| m[tile].typ.shape());
        super::multiply(&mut tile_ops, gemm.op, [left, right], shapes, named);
        if mask.is_some() {
            let made = Made(tile_ops.len() - 1);
            let scale = Fixed(Arg::Float(self.scale()?));
            tile_ops.push((ops::MUL_SCALAR, vec![made, scale], vec![]));
        }
        if let Some(hidden) = hidden {
            let made = Made(tile_ops.len() - 1);
            tile_ops.push((ops::ADD, vec![made, hidden], vec![]));
        }
        self.dispatch(m, metadata, Some(gemm), None, tile_ops, &[into])
    }

    /// Of each row of a block, the sum of gradient times result: what the softmax's
    /// backward subtracts from the gradients of all its probabilities.
    fn sum_by_row(&self, m: &mut Module, metadata: &mut Metadata, sweep: &Arg) -> Result<()> {
        let gradient = match self.walk.is_quantized() {
            true => Part::PlainGradient,
            false => Part::Gradient,
        };
        let gradient = self.slot(m, gradient, sweep)?;
        let output = self.slot(m, Part::Output, sweep)?;
        let into = self.tiles[&Part::RowGradient];
        let mut shape = m[into].typ.shape().to_vec();
        let rank = shape.len();
        shape.swap(rank - 2, rank - 1);
        let into = m.reshaped(into, &shape)?;
        let keep = Fixed(Arg::Bool(true));
        let summed = vec![
            (ops::MUL, vec![Read(gradient), Read(output)]),
            (ops::SUM, vec![Made(0), Fixed(ints(&[-1])), keep]),
        ];
        self.compute_as(m, metadata, Some(BackwardPass::RowSum.key()), summed, into)
    }

    /// Writes the scores of a block, masked where the mask may hide a key.
    fn score_again(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        sweep: &Arg,
        [of_keys, of_mask]: [&Arg; 2],
        hides: &Arg,
    ) -> Result<()> {
        m.either(hides, |m, hides| {
            let factors = [
                self.slot(m, Part::Key, of_keys)?,
                self.slot(m, Part::QuerySwapped, sweep)?,
            ];
            let mask = match hides && self.tiles.contains_key(&Part::Mask) {
                true if self.walk.loads_mask_once() => {
                    Some(self.slot(m, Part::Mask, &Arg::Int(0))?)
                }
                true => Some(self.slot(m, Part::Mask, of_mask)?),
                false => None,
            };
            let scales = [Part::KeyScale, Part::QuerySwappedScale];
            let scales = self.scales(m, scales, [of_keys, sweep])?;
            let into = self.tiles[&Part::Scores];
            self.product(m, metadata, SCORES_AGAIN, factors, scales, Some(mask), into)
        })
    }

    /// Writes the probabilities of a block: `exp(score - maximum) / sum`, with the
    /// maximum and the sum that the attention kept of each row.
    fn share_again(&self, m: &mut Module, metadata: &mut Metadata, sweep: &Arg) -> Result<()> {
        let scores = self.tiles[&Part::Scores];
        let maximum = self.slot(m, Part::RunningMax, sweep)?;
        let sum = self.slot(m, Part::RunningSum, sweep)?;
        let shares = vec![
            (ops::SUB, vec![Read(scores), Read(maximum)]),
            (ops::EXP, vec![Made(0)]),
            (ops::DIV, vec![Made(1), Read(sum)]),
        ];
        let priced = Some(BackwardPass::Shares.key());
        self.compute_as(
            m,
            metadata,
            priced,
            shares,
            self.tiles[&Part::Probabilities],
        )
    }

    /// Writes the gradient of the scores of a block where its scores were:
    /// `scale * probability * (gradient Vᵀ - the row's sum)`.
    fn score_gradient(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        sweep: &Arg,
        slot: &Arg,
    ) -> Result<()> {
        let factors = [
            self.slot(m, Part::Value, slot)?,
            self.slot(m, Part::GradientSwapped, sweep)?,
        ];
        let scales = [Part::ValueScale, Part::GradientSwappedScale];
        let scales = self.scales(m, scales, [slot, sweep])?;
        let by_share = self.tiles[&Part::ScoreGradient];
        self.product(m, metadata, SCORE_GRADIENT, factors, scales, None, by_share)?;
        let by_score = vec![
            (
                ops::SUB,
                vec![Read(by_share), Read(self.tiles[&Part::RowGradient])],
            ),
            (
                ops::MUL,
                vec![Made(0), Read(self.tiles[&Part::Probabilities])],
            ),
            (
                ops::MUL_SCALAR,
                vec![Made(1), Fixed(Arg::Float(self.scale()?))],
            ),
        ];
        let priced = Some(BackwardPass::ScoreGradient.key());
        self.compute_as(m, metadata, priced, by_score, self.tiles[&Part::Scores])
    }

    /// Adds the GEMM `nth` of a step to a gradient: straight into it if it `starts` the
    /// gradient, else through the tile `part`.
    fn add_part(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        nth: usize,
        (factors, scales): ([ValueId; 2], Option<[ValueId; 2]>),
        part: Part,
        into: ValueId,
        starts: &Arg,
    ) -> Result<()> {
        m.either(starts, |m, starts| {
            if starts {
                return self.product(m, metadata, nth, factors, scales, None, into);
            }
            let pass = match part {
                Part::ValuePart => BackwardPass::AddValue,
                Part::KeyPart => BackwardPass::AddKey,
                _ => BackwardPass::AddQuery,
            };
            let part = self.tiles[&part];
            self.product(m, metadata, nth, factors, scales, None, part)?;
            let added = vec![(ops::ADD, vec![Read(into), Read(part)])];
            self.compute_as(m, metadata, Some(pass.key()), added, into)
        })
    }
}

/// The order of a copy that swaps the last two of so many dims.
fn swapped(rank: usize) -> Arg {
    let mut order: Vec<i64> = (0..rank as i64).collect();
    order.swap(rank - 2, rank - 1);
    ints(&order)
}
