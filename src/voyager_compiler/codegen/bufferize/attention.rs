//! The plan of a flash attention that is a schedule of its own, and what its tiles hold.
//! The backend that plans one writes its nest (`Lowering::scheduled`).
use super::dispatch::dtype;
use super::Run;
use crate::codegen::ir::module::{fail, Dtype, Module, OpId, Operation, Result, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::plan::{Mapping, Moves, Part, Price};
use std::collections::BTreeMap;

/// A flash attention with its plan.
#[derive(Clone, Debug)]
pub struct Attention {
    /// It, in the kernel's region.
    pub op: OpId,
    /// Rows of a block of the query, and of the key.
    pub rows: i64,
    pub keys: i64,
    /// Steps over the batch dims, the blocks of rows and those of keys.
    pub grid: Vec<i64>,
    /// The size of a head on chip, padded to whole units of the array, and that of a head of
    /// the value, which the output has.
    pub head: i64,
    pub columns: i64,
    /// The elements that the vector unit computes at once.
    pub lanes: i64,
    pub tiles: Vec<Tile>,
    /// The GEMMs of a step, by `SCORES` and the like.
    pub gemms: Vec<Gemm>,
    /// What the scores and all running values are kept in.
    pub scores: Dtype,
    /// The dtype of a mask that hides the keys behind a row, None without one.
    pub causal_mask: Option<Dtype>,
    /// Whether the keys and the values of a head stay on chip, a slot for each block,
    /// which is then loaded once for all the rows of the head that see it.
    pub holds_keys: bool,
    /// Of a backward: whether the gradients of the key and the value are added up in DRAM, a
    /// block of keys at a time, where a head of them has no room on chip.
    pub sums_in_dram: bool,
    /// What stands for zero in the key.
    pub key_zero: i64,
    /// Of its vector passes, by the elements of the largest tile and whether
    /// they quantize.
    pub prices: Vec<((i64, bool), Price)>,
    /// By the name of the argument: the tensor its loads read, from around the
    /// region, and what they do on the way.
    pub operands: BTreeMap<String, (ValueId, Option<Moves>)>,
}

#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub part: Part,
    pub slots: i64,
    /// Its entry in `Banks`.
    pub bank: Option<(i64, i64)>,
}

/// How a matmul of a step runs.
#[derive(Clone, Debug)]
pub struct Gemm {
    /// The matrix op that computes it; None on the vector unit, which multiplies and adds up.
    pub op: Option<Target>,
    pub mapping: Option<Mapping>,
    pub run: Run,
    /// Row by row.
    pub by_rows: bool,
}

impl Gemm {
    /// Whether the second factor lies with the elements that are added up next to each
    /// other.
    pub fn by_dots(&self) -> bool {
        reads_dots(self.op)
    }
}

/// Whether a matrix op reads its weight so; the vector unit does.
pub fn reads_dots(op: Option<Target>) -> bool {
    let order = op.and_then(|op| op.schema().matrix);
    order.is_none_or(|own| own.weight.1.ends_with('k'))
}

/// The GEMMs of a step.
pub const SCORES: usize = 0;
pub const CONTEXT: usize = 1;
pub const RESIDUAL_SCORES: usize = 2;
pub const RESIDUAL_CONTEXT: usize = 3;

/// The GEMMs of a step of a backward, which has every score and its gradient as
/// `[keys, rows]`: a row's maximum and sum then stand in one row, which a fetch repeats, and
/// the gradients of key and value come out as they are stored.
/// `K Qᵀ`, the scores again.
pub const SCORES_AGAIN: usize = 0;
/// `V Gᵀ`, the gradient of the probabilities.
pub const SCORE_GRADIENT: usize = 1;
/// `Pᵀ G`, `dSᵀ Q` and `Kᵀ dSᵀ`: what a step adds to the gradients of value, key and query.
pub const VALUE_GRADIENT: usize = 2;
pub const KEY_GRADIENT: usize = 3;
pub const QUERY_GRADIENT: usize = 4;

/// A flash attention as the module before has it, and its plan: what its steps are
/// and what its tiles hold.
#[derive(Clone, Copy)]
pub struct Walk<'a> {
    pub from: &'a Module,
    pub plan: &'a Attention,
}

impl<'a> Walk<'a> {
    pub fn attention(&self) -> &'a Operation {
        &self.from[self.plan.op]
    }

    /// The shape of what the attention reads as argument `name`.
    pub fn shape_of(&self, name: &str) -> Result<&'a [i64]> {
        Ok(self.from[self.given(name)?].typ.shape())
    }

    /// What it reads as argument `name`.
    fn given(&self, name: &str) -> Result<ValueId> {
        let given = self.attention().named_values().into_iter();
        match given.filter(|(own, _)| *own == name).next() {
            Some((_, value)) => Ok(value),
            None => fail(format!("an attention without {name}")),
        }
    }

    /// The rows a head of the query has.
    pub fn head_rows(&self) -> Result<i64> {
        let shape = self.shape_of("query")?;
        Ok(shape[shape.len() - 2])
    }

    /// How many heads of the query share one of the key.
    pub fn group(&self) -> Result<i64> {
        Ok(self.plan.grid[self.batch()] * self.plan.rows / self.head_rows()?)
    }

    /// The size of a head in DRAM.
    pub fn head(&self) -> Result<i64> {
        let shape = self.shape_of("query")?;
        Ok(shape[shape.len() - 1])
    }

    /// The size of a head of the value in DRAM, and of the output.
    pub fn columns(&self) -> Result<i64> {
        let shape = self.shape_of("value")?;
        Ok(shape[shape.len() - 1])
    }

    /// The rows of the residual of a split cache, 0 without one.
    pub fn residual_rows(&self) -> Result<i64> {
        if !self.plan.operands.contains_key("key_residual") {
            return Ok(0);
        }
        let shape = self.shape_of("key_residual")?;
        Ok(shape[shape.len() - 2])
    }

    /// The elements that share a scale; None if the operands are not quantized.
    pub fn block(&self) -> Result<Option<i64>> {
        match self.is_quantized() {
            true => self.attention().arg("block_size"),
            false => Ok(None),
        }
    }

    /// Whether it is the backward of an attention.
    pub fn is_backward(&self) -> bool {
        self.attention().target == ops::ATTENTION_BACKWARD
    }

    /// The keys of a head.
    pub fn all_keys(&self) -> Result<i64> {
        let shape = self.shape_of("key")?;
        Ok(shape[shape.len() - 2])
    }

    /// Whether it gives the maximum and the sum of each row beside its result, for
    /// its backward.
    pub fn keeps_statistics(&self) -> bool {
        self.attention().results.len() == 3
    }

    pub fn is_quantized(&self) -> bool {
        self.plan.operands.contains_key("query_scale")
    }

    pub fn batch(&self) -> usize {
        self.plan.grid.len() - 2
    }

    pub fn sweeps(&self) -> &[i64] {
        &self.plan.grid[..self.plan.grid.len() - 1]
    }

    pub fn blocks_of_keys(&self) -> i64 {
        self.plan.grid[self.plan.grid.len() - 1]
    }

    /// The operand that a tile holds a block of, or is quantized or cast as.
    pub fn operand_of(self, part: Part) -> Option<&'static str> {
        if self.is_backward() && self.is_quantized() {
            // Each GEMM reads its operands quantized along what it sums over.
            return Some(match part {
                Part::Query => "query_by_rows",
                Part::QueryScale => "query_by_rows_scale",
                Part::QuerySwapped | Part::ProbabilityCodes => "query",
                Part::QuerySwappedScale | Part::ProbabilityScale => "query_scale",
                Part::Key => "key",
                Part::KeyScale => "key_scale",
                Part::KeySwapped => "key_by_keys",
                Part::KeySwappedScale => "key_by_keys_scale",
                Part::Value => "value_by_features",
                Part::ValueScale => "value_by_features_scale",
                Part::Gradient => "grad_by_rows",
                Part::GradientScale => "grad_by_rows_scale",
                Part::GradientSwapped | Part::ErrorByRows | Part::ErrorByKeys => "grad_by_features",
                Part::GradientSwappedScale | Part::ErrorByRowsScale | Part::ErrorByKeysScale => {
                    "grad_by_features_scale"
                }
                Part::PlainGradient => "grad",
                Part::Output => "output",
                Part::RunningMax => "row_max",
                Part::RunningSum => "row_sum",
                Part::Mask => "attn_mask",
                _ => return None,
            });
        }
        if self.is_backward() {
            return Some(match part {
                Part::Query | Part::QuerySwapped => "query",
                Part::Key | Part::KeySwapped => "key",
                Part::Value => "value",
                Part::Gradient | Part::GradientSwapped => "grad",
                Part::Output => "output",
                Part::RunningMax => "row_max",
                Part::RunningSum => "row_sum",
                Part::Mask => "attn_mask",
                _ => return None,
            });
        }
        Some(match part {
            Part::Probabilities if !self.is_quantized() => "value",
            Part::Query | Part::Probabilities => "query",
            Part::Key => "key",
            Part::Value => "value",
            Part::QueryScale | Part::ProbabilityScale => "query_scale",
            Part::KeyScale => "key_scale",
            Part::ValueScale => "value_scale",
            Part::Mask => "attn_mask",
            Part::ResidualQuery => "query_residual",
            Part::ResidualKey => "key_residual",
            Part::ResidualValue | Part::ResidualProbabilities => "value_residual",
            Part::ResidualMask => "residual_mask",
            _ => return None,
        })
    }

    /// The dtype a tile is stored in.
    pub fn stored_as(&self, part: Part) -> Result<Dtype> {
        let result = match (self.is_backward(), part) {
            (false, Part::Output) | (true, Part::QueryGradient) => Some(0),
            (true, Part::KeyGradient) => Some(1),
            (true, Part::ValueGradient) => Some(2),
            _ => None,
        };
        if let Some(result) = result {
            return Ok(dtype(&self.from[self.attention().results[result]].typ));
        }
        if part == Part::Statistics {
            return Ok(dtype(&self.from[self.attention().results[1]].typ));
        }
        if let (Part::Mask, Some(mask)) = (part, &self.plan.causal_mask) {
            return Ok(mask.clone());
        }
        match self.operand_of(part) {
            Some(name) => Ok(dtype(&self.from[self.given(name)?].typ)),
            None => Ok(self.plan.scores.clone()),
        }
    }

    /// The last block of keys that a block of rows sees.
    pub fn last_seen(&self, block: i64) -> Result<i64> {
        let (rows, keys) = (self.plan.rows, self.plan.keys);
        Ok(match self.plan.causal_mask {
            Some(_) => (block * rows % self.head_rows()? + rows - 1) / keys,
            None => self.blocks_of_keys() - 1,
        })
    }

    /// Rows of a causal attention have no step for the blocks of keys behind
    /// them.
    pub fn steps(&self) -> Result<i64> {
        let (batch, rows) = self.sweeps().split_at(self.batch());
        let mut seen = 0;
        for block in 0..rows[0] {
            seen += self.last_seen(block)? + 1;
        }
        Ok(batch.iter().product::<i64>() * seen)
    }

    /// Whether the mask's tile is another one in some step.
    pub fn moves_mask(&self) -> Result<bool> {
        if self.plan.causal_mask.is_some() {
            return Ok(true);
        }
        let own = self.shape_of("attn_mask")?.iter().rev();
        let mut dims = own.zip(self.plan.grid.iter().rev());
        Ok(dims.any(|(&own, &steps)| own > 1 && steps > 1))
    }

    /// The part of a mask that a tile of so many rows and keys reads: one element
    /// along a dim that the mask has only once, which the fetch repeats.
    pub fn mask_tile(&self, name: &str, tile: [i64; 2]) -> Result<[i64; 2]> {
        let own = self.shape_of(name)?;
        let ahead = own.len() - 2;
        Ok([0, 1].map(|i| if own[ahead + i] == 1 { 1 } else { tile[i] }))
    }

    /// The size of a tile with one value for each row: whole vectors, as a unit computes them.
    /// The CPU computes a single one.
    pub fn row_values(&self) -> i64 {
        match self.plan.rows {
            1 => 1,
            rows => (rows + self.plan.lanes - 1) / self.plan.lanes * self.plan.lanes,
        }
    }

    /// The last two dims of a tile; the others are of one element.
    pub fn tile_size(&self, part: Part) -> Result<[i64; 2]> {
        let (rows, keys, head) = (self.plan.rows, self.plan.keys, self.plan.head);
        let columns = self.plan.columns;
        if self.is_backward() {
            let block = self.block()?.unwrap_or(1);
            return Ok(match part {
                // Scales of blocks along the rows of a tile, or along its columns.
                Part::QueryScale => [rows / block, head],
                Part::GradientScale => [rows / block, columns],
                Part::QuerySwappedScale => [head / block, rows],
                Part::GradientSwappedScale => [columns / block, rows],
                Part::KeyScale => [keys, head / block],
                Part::KeySwappedScale => [head, keys / block],
                Part::ValueScale => [keys, columns / block],
                Part::ProbabilityScale | Part::ErrorByRowsScale => [keys, rows / block],
                Part::ErrorByKeysScale => [keys / block, rows],
                Part::PlainGradient => [rows, columns],
                Part::Query => [rows, head],
                Part::QuerySwapped | Part::QueryPart | Part::QueryGradient => [head, rows],
                Part::Gradient | Part::Output => [rows, columns],
                Part::GradientSwapped => [columns, rows],
                Part::Key | Part::KeyPart => [keys, head],
                Part::KeySwapped => [head, keys],
                Part::Value | Part::ValuePart => [keys, columns],
                Part::KeyGradient if self.plan.sums_in_dram => [keys, head],
                Part::ValueGradient if self.plan.sums_in_dram => [keys, columns],
                Part::KeyGradient => [self.all_keys()?, head],
                Part::ValueGradient => [self.all_keys()?, columns],
                Part::RunningMax | Part::RunningSum | Part::RowGradient => [1, rows],
                Part::Mask if self.plan.causal_mask.is_none() => {
                    let [rows, keys] = self.mask_tile("attn_mask", [rows, keys])?;
                    [keys, rows]
                }
                _ => [keys, rows],
            });
        }
        let residual = self.residual_rows()?;
        let block = self.block()?.unwrap_or(1);
        let blocks = |elements: i64| (elements + block - 1) / block;
        let factor = |nth: usize, [sums, columns]: [i64; 2]| match self.plan.gemms[nth].by_dots() {
            true => [columns, sums],
            false => [sums, columns],
        };
        Ok(match part {
            Part::Query | Part::ResidualQuery => [rows, head],
            Part::Context | Part::ResidualContext | Part::Output => [rows, columns],
            Part::Key => factor(SCORES, [head, keys]),
            Part::Value => factor(CONTEXT, [keys, columns]),
            Part::QueryScale => [rows, blocks(head)],
            Part::KeyScale => factor(SCORES, [blocks(head), keys]),
            Part::ValueScale => factor(CONTEXT, [blocks(keys), columns]),
            Part::Mask if self.plan.causal_mask.is_none() => {
                self.mask_tile("attn_mask", [rows, keys])?
            }
            Part::Mask | Part::Scores | Part::Probabilities => [rows, keys],
            Part::ProbabilityScale => [rows, blocks(keys)],
            // Beside the maximum so far, that of a block: the accumulator folds the two.
            Part::RunningMax if self.row_values() > 1 => [2 * self.row_values(), 1],
            Part::RunningMax
            | Part::RunningSum
            | Part::RowTemporary
            | Part::Alpha
            | Part::ResidualMax
            | Part::Statistics => [self.row_values(), 1],
            Part::ResidualKey => factor(RESIDUAL_SCORES, [head, residual]),
            Part::ResidualValue => factor(RESIDUAL_CONTEXT, [residual, columns]),
            Part::ResidualMask => self.mask_tile("residual_mask", [rows, residual])?,
            Part::ResidualScores | Part::ResidualProbabilities => [rows, residual],
            _ => return fail(format!("{} is no tile of an attention", part.name())),
        })
    }

    pub fn slots(&self, part: Part) -> i64 {
        let mut tiles = self.plan.tiles.iter();
        let tile = tiles.find(|tile| tile.part == part);
        tile.map_or(0, |tile| tile.slots)
    }

    /// Whether the tiles of an operand have a head, or its block scales,
    /// padded.
    pub fn pads(&self, name: &str) -> Result<bool> {
        let block = match name {
            // A value has a scale for each of its columns.
            "query_scale" | "key_scale" => self.block()?.unwrap_or(1),
            _ => 1,
        };
        let blocks = |head: i64| (head + block - 1) / block;
        let [own, padded] = match name.starts_with("value") {
            true => [self.columns()?, self.plan.columns],
            false => [self.head()?, self.plan.head],
        };
        Ok(blocks(own) != blocks(padded))
    }

    /// One block of the mask serves every step.
    pub fn loads_mask_once(&self) -> bool {
        self.slots(Part::Mask) == 1
    }

    /// Whether the queries of a group read one head of the mask.
    pub fn shares_mask(&self) -> Result<bool> {
        let shape = self.shape_of("attn_mask")?;
        let heads = shape.iter().rev().nth(2).copied().unwrap_or(1);
        Ok(self.group()? > 1 && heads == 1)
    }

    /// Where the probabilities of a block are: in place of its scores unless
    /// they have another dtype.
    pub fn probabilities(&self) -> Part {
        match self.slots(Part::Probabilities) > 0 {
            true => Part::Probabilities,
            false => Part::Scores,
        }
    }
}
