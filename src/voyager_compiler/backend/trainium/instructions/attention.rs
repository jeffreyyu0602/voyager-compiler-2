//! The units of a flash attention (`attention.md`): the price adds them up, and the nest is
//! made of them.
use super::{Instruction, Rate, Swap, Work};
use crate::backend::trainium::hardware::Hardware;
use crate::codegen::plan::ceil;
use crate::codegen::planning::refusal::Refusal;

/// What a flash attention computes. Queries that share a head of the key are more rows.
pub struct Shape {
    pub heads: i64,
    /// The query heads of a key head, and the tokens of each.
    pub groups: i64,
    pub tokens: i64,
    pub keys: i64,
    /// The size of a head.
    pub size: i64,
    pub is_causal: bool,
    pub mask: Option<Mask>,
    /// The bits of the value, which the probabilities and the output have too.
    pub value_bits: i64,
    /// Whether the output is stored with the head's elements ahead of the tokens.
    pub is_turned: bool,
    /// Whether each row's largest score and its sum of exponentials are stored too, for
    /// the backward of a training step.
    pub keeps_statistics: bool,
}

pub struct Mask {
    /// One for all queries, or one for each.
    pub rows: i64,
    /// Whether each head has its own.
    pub is_by_head: bool,
    /// Whether a matmul by the identity adds it in PSUM.
    pub is_in_psum: bool,
}

/// 128 query rows on one key tile.
pub struct Unit {
    /// The first of its rows in the query tile, and how many it has.
    pub first: i64,
    pub rows: i64,
    /// The keys that it takes of its tile.
    pub keys: i64,
    /// Whether its rows see no key of the tiles behind.
    pub is_last: bool,
    /// Steps 1 to 4: the scores, their maximum, the bias and the exponential.
    pub front: Work,
    /// Steps 5 to 7: the swap of the probabilities, their matrix op with the value, and the
    /// running output.
    pub back: Work,
}

impl Shape {
    /// The query rows of a key head.
    pub fn rows(&self) -> i64 {
        self.groups * self.tokens
    }

    /// The units of one head in their order, by query tile and key tile, for a tile of so
    /// many rows and keys. A unit whose rows see none of the keys is left out. `room`: the
    /// bytes of PSUM for the swap of the output.
    pub fn units(
        &self,
        [rows, keys]: [i64; 2],
        room: i64,
        hardware: &Hardware,
    ) -> Result<Vec<Vec<Unit>>, Refusal> {
        let block = hardware.partitions;
        let mut steps = vec![];
        for tile in 0..self.rows() / rows {
            let seen = |unit: i64| match self.is_causal {
                true => (tile * rows % self.tokens + (unit + 1) * block).min(self.keys),
                false => self.keys,
            };
            for nth in 0..self.keys / keys {
                let mut units = vec![];
                let count = ceil(rows, block);
                for unit in 0..count {
                    let left = seen(unit) - nth * keys;
                    if left <= 0 {
                        continue;
                    }
                    let is_last = left <= keys;
                    let mut own = Unit {
                        first: unit * block,
                        rows: rows.min(block),
                        keys: left.min(keys),
                        is_last,
                        front: Work::default(),
                        back: Work::default(),
                    };
                    self.fill(&mut own, nth == 0, hardware)?;
                    if is_last && unit + 1 == count && self.is_turned {
                        let swap = Swap::of(&[rows, self.size], self.value_bits);
                        own.back.swap_in(swap, room, hardware)?;
                    }
                    units.push(own);
                }
                steps.push(units);
            }
        }
        Ok(steps)
    }

    /// The units of the backward of one head in their order, as `units` lists those of
    /// the attention: the same rows and keys, with the backward's instructions.
    pub fn backward_units(
        &self,
        tile: [i64; 2],
        hardware: &Hardware,
    ) -> Result<Vec<Vec<Unit>>, Refusal> {
        let mut steps = self.units(tile, hardware.psum_bank_bytes / 2, hardware)?;
        for (step, units) in steps.iter_mut().enumerate() {
            let is_first = step as i64 % (self.keys / tile[1]) == 0;
            for unit in units {
                let starts_tile = is_first && unit.first == 0;
                (unit.front, unit.back) = (Work::default(), Work::default());
                self.fill_backward(unit, [starts_tile, is_first], hardware)?;
            }
        }
        Ok(steps)
    }

    /// The instructions of a unit of the backward. `starts_tile`: the first of a query
    /// tile, which makes the columns of all its rows. `is_first`: of the first key tile.
    fn fill_backward(
        &self,
        unit: &mut Unit,
        [starts_tile, is_first]: [bool; 2],
        hardware: &Hardware,
    ) -> Result<(), Refusal> {
        let (rows, keys) = (unit.rows, unit.keys);
        let (front, back) = (&mut unit.front, &mut unit.back);
        let bank = hardware.bank_columns();
        let blocks = ceil(self.size, hardware.partitions);
        let (whole, rest) = (keys / bank, keys % bank);
        if starts_tile {
            // The bias: a logarithm, an add and a sign. The row's sum of gradient times
            // result: the products and their sum.
            front.scalar(1, 1);
            front.vector(1, 1, Rate::Single);
            front.add(1, Instruction::Simd { elements: 1 });
            front.vector(2, self.size, Rate::Single);
        }
        for (times, columns) in [(whole, bank), (rest.min(1), rest)] {
            // The scores, their copy out of PSUM and the probabilities.
            front.tensor(times * blocks, columns, 1.);
            front.vector_by(i64::from(self.is_causal), times, columns, Rate::Single);
            front.scalar(times, columns);
            // The gradient of the probabilities, less the row's sum; times the
            // probabilities; times the scale.
            front.tensor(times * blocks, columns, 1.);
            front.vector_by(1, times, columns, Rate::Single);
            front.vector(times, columns, Rate::Double);
            front.add(times, Instruction::Simd { elements: columns });
        }
        // For each 128 keys the matrix ops for the gradients of the value and of the key,
        // each added to what the head has.
        let slices = ceil(keys, hardware.partitions);
        back.tensor(2 * slices, self.size, 1.);
        back.vector(2 * slices, self.size, Rate::Double);
        // The gradient of the scores swapped, in halves of a bank, and its matrix op with
        // the key, added to the query's gradient behind the first key tile.
        let swap = Swap::of(&[rows, keys], self.value_bits);
        back.swap_in(swap, hardware.psum_bank_bytes / 2, hardware)?;
        back.tensor(slices, self.size, 1.);
        let rate = if is_first { Rate::Single } else { Rate::Double };
        back.vector(1, self.size, rate);
        Ok(())
    }

    /// The instructions of a unit. `is_first`: of the first key tile.
    fn fill(&self, unit: &mut Unit, is_first: bool, hardware: &Hardware) -> Result<(), Refusal> {
        let (rows, keys) = (unit.rows, unit.keys);
        let (front, back) = (&mut unit.front, &mut unit.back);
        let bank = hardware.bank_columns();
        let blocks = ceil(self.size, hardware.partitions);
        let banks = ceil(keys, bank);
        let (whole, rest) = (keys / bank, keys % bank);
        let adds_mask = self.mask.as_ref().is_some_and(|mask| !mask.is_in_psum);
        for (times, columns) in [(whole, bank), (rest.min(1), rest)] {
            // The matrix op, and the mask by a matmul with the identity.
            let is_added = self.mask.as_ref().is_some_and(|mask| mask.is_in_psum);
            front.tensor(times * (blocks + i64::from(is_added)), columns, 1.);
            // The copy out of PSUM gives the maximum too, or adds the mask.
            let bounds = i64::from(self.is_causal);
            front.vector_by(bounds, times, columns, Rate::Single);
        }
        match adds_mask {
            true => front.vector(1, keys, Rate::Single),
            false if banks > 1 => front.vector(1, banks, Rate::Single),
            false => {}
        }
        if !is_first {
            // With the maximum so far.
            front.vector(1, 1, Rate::Single);
        }
        front.add(1, Instruction::Simd { elements: 1 });
        front.scalar(1, keys);

        // A tile of the probabilities is swapped in halves of a bank.
        let swap = Swap::of(&[rows, keys], self.value_bits);
        back.swap_in(swap, hardware.psum_bank_bytes / 2, hardware)?;
        back.tensor(ceil(keys, hardware.partitions), self.size, 1.);
        // The matrix ops leave PSUM: scaled by the sum if there is one key tile, else added to
        // the output so far, which another maximum has scaled.
        let is_alone = is_first && unit.is_last;
        let columns = i64::from(is_alone || !is_first);
        back.vector_by(columns, 1, self.size, Rate::Single);
        if !is_first {
            // By what the sums so far are scaled, and the sum of the rows.
            back.scalar(1, 1);
            back.vector_by(1, 1, 1, Rate::Single);
        }
        if unit.is_last && self.keeps_statistics {
            // The largest score as the op has it, and the sum ahead of its reciprocal.
            back.add(1, Instruction::Simd { elements: 1 });
            back.vector(1, 1, Rate::Single);
        }
        if unit.is_last {
            back.vector(1, 1, Rate::Reciprocal);
            if !is_first {
                back.vector_by(1, 1, self.size, Rate::Double);
            }
        }
        Ok(())
    }
}
