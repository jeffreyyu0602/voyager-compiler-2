//! What goes through TensorE and PSUM beside the matrix ops: swaps, sums of rows, and the
//! norms that need them.
use super::access::{ap, Access, Dim, Tile};
use super::compute::{all, blocks, Call, Given::Lies};
use super::copies::number;
use super::kernel::Kernel;
use super::rows::{epsilon, square_and_add};
use crate::backend::trainium::dialect::PARTITIONS;
use crate::backend::trainium::instructions::{Swap, SQUARED_BLOCKS};
use crate::codegen::ir::module::{fail, Operation, Result, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::ceil;
use std::collections::HashMap;

/// The elements of a tile from a row and a column on: so many rows with these dims along
/// each.
pub fn part(tile: &Tile, rows: i64, dims: &[Dim], first: i64) -> String {
    let pattern = [&[(tile.width(), rows)], dims].concat();
    ap(&tile.name, &pattern, &(tile.first + first).into())
}

/// A matmul that adds to what its tile holds, but for the first one.
pub fn matmul(into: &str, stationary: &str, moving: &str, nth: i64) -> String {
    let adds = if nth > 0 { "True" } else { "False" };
    format!(
        "nisa.nc_matmul(dst={into}, stationary={stationary}, moving={moving}, \
         accumulate={adds})"
    )
}

/// The root of a mean: of the sum of so many.
fn root_of_mean(into: &str, sum: &str, count: i64, eps: f64) -> String {
    let (share, eps) = (number(1. / count as f64), number(eps));
    format!("nisa.activation(dst={into}, op=nl.rsqrt, data={sum}, scale={share}, bias={eps})")
}

impl Kernel<'_> {
    /// Swaps the last two dims of a tile: its blocks of 128 x 128 into PSUM, and from there
    /// as many as lie there with one instruction.
    pub fn swap(
        &mut self,
        from: ValueId,
        out: ValueId,
        own: &HashMap<&str, ValueId>,
    ) -> Result<()> {
        let sizes = self.module.shape(from).to_vec();
        let [ahead @ .., rows, columns] = &sizes[..] else {
            return fail("a swap of one dim");
        };
        let (rows, columns) = (*rows, *columns);
        let bits = match self.dtype_of(out)? {
            "nl.float32" => 32,
            "nl.bfloat16" | "nl.float16" | "nl.uint8" => 16,
            "nl.float8_e4m3" => 8,
            other => return fail(format!("a swap of {other}")),
        };
        let from = self.access(from, &sizes, columns, 1)?;
        let numbers = match own.contains_key("numbers") {
            true => Some(self.as_numbers(&from, columns, own)?),
            false => None,
        };
        let into = self.access(out, self.module.shape(out), rows, 1)?;
        let row = into.tile.pitch;
        let room = self.own_tile(own["swapped"], 0)?.row * bits / 8;
        let [along, at_once] = Swap::of(&sizes, bits).copied_at_once(room, self.hardware);
        // An element of 8 bits lies on every second place.
        let step = if bits == 8 { 2 } else { 1 };
        let of_matrix = [ceil(rows, PARTITIONS), ceil(columns, PARTITIONS)];
        let all = ahead.iter().product::<i64>() * of_matrix[1];
        let mut turn = 0;
        for first in (0..all).step_by(at_once as usize) {
            let count = at_once.min(all - first);
            for piece in (0..of_matrix[0]).step_by(along as usize) {
                let pieces = along.min(of_matrix[0] - piece);
                let psum = self.own_tile(own["swapped"], turn)?;
                turn += 1;
                for nth in 0..count {
                    let (matrix, column) = (
                        (first + nth) / of_matrix[1],
                        (first + nth) % of_matrix[1] * PARTITIONS,
                    );
                    let taken = (columns - column).min(PARTITIONS);
                    for other in 0..pieces {
                        let block = piece + other;
                        let given = (rows - block * PARTITIONS).min(PARTITIONS);
                        let place = (nth * along + other) * PARTITIONS * step;
                        let nth = matrix * of_matrix[0] + block;
                        let data = match &numbers {
                            None => from.text(nth, Some((column, taken)))?,
                            Some(own) => part(own, given, &[(1, taken)], nth * columns + column),
                        };
                        let into = part(&psum, taken, &[(step, given)], place);
                        self.line(format!("nisa.nc_transpose(dst={into}, data={data})"));
                    }
                }
                // Whole rows of the block, or of the last one what is there.
                let start = piece * PARTITIONS;
                let width = (pieces * PARTITIONS).min(rows - start);
                // Of one block only its rows: nothing has written the other partitions.
                let ahead = first % of_matrix[1] * PARTITIONS;
                let partitions = match count {
                    1 => (columns - ahead).min(PARTITIONS),
                    _ => PARTITIONS,
                };
                let mut there = vec![(step, width)];
                let mut here = vec![(1, width)];
                if count > 1 {
                    there.insert(0, (along * PARTITIONS * step, count));
                    here.insert(0, (row, count));
                }
                let src = part(&psum, partitions, &there, 0);
                let dst = into.on_partitions(first..first + count, partitions, &here, start)?;
                self.line(format!("nisa.tensor_copy(dst={dst}, src={src})"));
            }
        }
        Ok(())
    }

    /// Copies bools or integers to an own tile of floats, which TensorE can read: rows of so
    /// many columns, those of a block of 128 behind those of the one before.
    fn as_numbers(
        &mut self,
        from: &Access,
        columns: i64,
        own: &HashMap<&str, ValueId>,
    ) -> Result<Tile> {
        let numbers = self.own_tile(own["numbers"], 0)?;
        for nth in 0..blocks(from) {
            let rows = (from.count() - nth * PARTITIONS).min(PARTITIONS);
            let dst = part(&numbers, rows, &[(1, columns)], nth * columns);
            let src = from.text(nth, None)?;
            self.line(format!("nisa.tensor_copy(dst={dst}, src={src})"));
        }
        Ok(numbers)
    }

    /// The sum or the mean of all rows of a tile, by a column of ones.
    pub fn sum_rows(&mut self, call: &Call<'_>) -> Result<()> {
        let Lies(data) = &call.given[0] else {
            return fail("a sum of a number");
        };
        let into = &call.into;
        let (columns, copies) = (all(data), into.tile.copies);
        let ones = self.own_of(call, "ones", 0)?;
        let is_mean = call.op.target == ops::MEAN;
        let numbers = match call.own.contains_key("numbers") {
            true => Some(self.as_numbers(data, columns, &call.own)?),
            false => None,
        };
        for (nth, first) in (0..columns)
            .step_by(self.hardware.bank_columns() as usize)
            .enumerate()
        {
            let count = (columns - first).min(self.hardware.bank_columns());
            let sums = self.own_of(call, "sums", nth as i64)?;
            let sums = part(&sums, copies, &[(1, count)], 0);
            for block in 0..blocks(data) {
                let rows = (data.count() - block * PARTITIONS).min(PARTITIONS);
                // The same sum for each partition that needs it.
                let ones = part(&ones, rows, &[(0, copies)], 0);
                let moving = match &numbers {
                    None => data.text(block, Some((first, count)))?,
                    Some(own) => part(own, rows, &[(1, count)], block * columns + first),
                };
                self.line(matmul(&sums, &ones, &moving, block));
            }
            let into = into.text(0, Some((first, count)))?;
            self.line(match is_mean {
                false => format!("nisa.tensor_copy(dst={into}, src={sums})"),
                true => {
                    let share = number(1. / data.count() as f64);
                    format!(
                        "nisa.tensor_scalar(dst={into}, data={sums}, op0=nl.multiply, \
                         operand0={share}, engine=nisa.vector_engine)"
                    )
                }
            });
        }
        Ok(())
    }

    /// An RMS norm whose features count the rows of its tile: for as many columns as a bank
    /// holds the squares, their sum on each partition, and the root of the mean; then the
    /// scale.
    pub fn norm_down(
        &mut self,
        op: &Operation,
        out: ValueId,
        lies: &HashMap<ValueId, ValueId>,
        own: HashMap<&str, ValueId>,
    ) -> Result<()> {
        let mut given = op.all_input_values().into_iter();
        let mut next = || given.next().map(|value| lies[&self.uncast(value)]);
        let Some(data) = next() else {
            return fail("a norm of nothing");
        };
        let sizes = self.module.shape(data).to_vec();
        let features = sizes[sizes.len() - 2];
        let columns = sizes[sizes.len() - 1];
        let matrices = sizes[..sizes.len() - 2].iter().product::<i64>();
        if matrices > 1 && features % PARTITIONS != 0 {
            return fail("matrices of no whole 128 rows in one tile");
        }
        let data = self.access(data, &sizes, columns, 1)?;
        let into = self.access(out, self.module.shape(out), columns, 1)?;
        let weight = match next() {
            Some(weight) => Some(self.access(weight, &[features, 1], 1, 1)?),
            None => None,
        };
        // One value a row is read in float32.
        let weights = match (&weight, own.get("value_1")) {
            (Some(weight), Some(&tile)) => Some(self.take_values(weight, tile, "tensor_copy")?),
            _ => None,
        };
        let row = data.tile.pitch;
        let eps = epsilon(op)?;
        let ones = self.own_tile(own["ones"], 0)?;
        let rows = |block: i64| (features - block * PARTITIONS).min(PARTITIONS);
        let width = columns.min(self.hardware.bank_columns());
        let count = ceil(features, PARTITIONS);
        let starts = (0..matrices).flat_map(|matrix| {
            let starts = (0..columns).step_by(width as usize);
            starts.map(move |first| (matrix * count, first))
        });
        for (piece, (top, first)) in starts.enumerate() {
            let taken = (columns - first).min(width);
            let sums = self.own_tile(own["sums"], piece as i64)?;
            let sums = part(&sums, PARTITIONS, &[(1, taken)], 0);
            for from in (0..count).step_by(SQUARED_BLOCKS as usize) {
                let blocks = (count - from).min(SQUARED_BLOCKS);
                let squares = self.own_tile(own["squares"], from / SQUARED_BLOCKS)?;
                let partitions = if blocks > 1 { PARTITIONS } else { rows(from) };
                let read = data.on_partitions(
                    top + from..top + from + blocks,
                    partitions,
                    &[(row, blocks), (1, taken)],
                    first,
                )?;
                let squared = part(&squares, partitions, &[(width, blocks), (1, taken)], 0);
                self.line(format!(
                    "nisa.activation(dst={squared}, op=nl.square, data={read})"
                ));
                for block in 0..blocks {
                    let rows = rows(from + block);
                    let ones = part(&ones, rows, &[(1, PARTITIONS)], 0);
                    let moving = part(&squares, rows, &[(1, taken)], block * width);
                    self.line(matmul(&sums, &ones, &moving, from + block));
                }
            }
            let factor = self.own_tile(own["factor"], piece as i64)?;
            let whole = part(&factor, PARTITIONS, &[(1, taken)], 0);
            self.line(root_of_mean(&whole, &sums, features, eps));
            for block in 0..count {
                let factor = part(&factor, rows(block), &[(1, taken)], 0);
                let into = into.text(top + block, Some((first, taken)))?;
                let read = data.text(top + block, Some((first, taken)))?;
                let Some(weight) = &weight else {
                    self.line(format!(
                        "nisa.tensor_tensor(dst={into}, data1={read}, data2={factor}, \
                         op=nl.multiply)"
                    ));
                    continue;
                };
                let weight = match &weights {
                    Some(weights) => weights[block as usize].clone(),
                    None => weight.text(block, None)?,
                };
                self.line(format!(
                    "nisa.scalar_tensor_tensor(dst={into}, data={read}, op0=nl.multiply, \
                     operand0={weight}, op1=nl.multiply, operand1={factor})"
                ));
            }
        }
        Ok(())
    }

    /// An RMS norm of one row, of which each partition has a part.
    pub fn norm_one_row(&mut self, call: &Call<'_>) -> Result<()> {
        let Lies(data) = &call.given[0] else {
            return fail("a norm of a number");
        };
        let (parts, columns) = (data.count(), all(data));
        let whole = |name: &str, dims: &[Dim]| -> Result<String> {
            Ok(part(&self.own_of(call, name, 0)?, parts, dims, 0))
        };
        let (squares, sum) = (whole("squares", &[(1, columns)])?, whole("sum", &[(1, 1)])?);
        let (ones, sums) = (whole("ones", &[(1, parts)])?, whole("sums", &[(1, 1)])?);
        let factor = whole("factor", &[(1, 1)])?;
        let (into, data) = (call.into.text(0, None)?, data.text(0, None)?);
        self.line(format!(
            "nisa.activation(dst={squares}, op=nl.square, data={data}, reduce_op=nl.add, \
             reduce_res={sum}, reduce_cmd=nisa.reduce_cmd.reset_reduce)"
        ));
        self.line(matmul(&sums, &ones, &sum, 0));
        self.line(root_of_mean(
            &factor,
            &sums,
            parts * columns,
            epsilon(call.op)?,
        ));
        self.line(match call.given.get(1) {
            None => format!(
                "nisa.tensor_scalar(dst={into}, data={data}, op0=nl.multiply, \
                 operand0={factor}, engine=nisa.vector_engine)"
            ),
            Some(Lies(weight)) => format!(
                "nisa.scalar_tensor_tensor(dst={into}, data={data}, op0=nl.multiply, \
                 operand0={factor}, op1=nl.multiply, operand1={})",
                weight.text(0, None)?
            ),
            Some(_) => return fail("a norm with a number for its weight"),
        });
        Ok(())
    }

    /// A group norm, one channel on each partition: the mean of each channel and that of its
    /// squares, both averaged over its group by a matmul.
    pub fn group_norm(&mut self, call: &Call<'_>) -> Result<()> {
        let mut lies = vec![];
        for own in &call.given {
            let Lies(own) = own else {
                return fail("a norm with a number for its weight");
            };
            lies.push(own);
        }
        let [data, weights @ ..] = &lies[..] else {
            return fail("a norm of nothing");
        };
        let channels = data.count();
        if channels > PARTITIONS {
            return fail("a group norm of more channels than partitions");
        }
        let [mean, square] = self.moments(call, data, 0)?;
        let [both, factor, groups, sums] = [
            ("moments", 2),
            ("factor", 1),
            ("groups", channels),
            ("sums", 2),
        ]
        .map(|(name, columns)| {
            let tile = self.own_of(call, name, 0)?;
            Ok(part(&tile, channels, &[(1, columns)], 0))
        });
        let (both, factor, groups, sums): (_, String, _, _) = (both?, factor?, groups?, sums?);
        self.line(square_and_add(&square, &mean, &square));
        self.line(matmul(&sums, &groups, &both, 0));
        self.line(format!("nisa.tensor_copy(dst={both}, src={sums})"));
        // Less the square of the mean, turned round: the root turns it back.
        self.line(format!(
            "nisa.scalar_tensor_tensor(dst={factor}, data={mean}, op0=nl.multiply, \
             operand0={mean}, op1=nl.subtract, operand1={square})"
        ));
        // The two are nearly the same in a group of equal values, and rounding can turn the sign.
        self.line(format!(
            "nisa.tensor_scalar(dst={factor}, data={factor}, op0=nl.minimum, operand0=0.0)"
        ));
        let eps = number(epsilon(call.op)?);
        self.line(format!(
            "nisa.activation(dst={factor}, op=nl.rsqrt, data={factor}, scale=-1.0, bias={eps})"
        ));
        let (into, data) = (call.into.text(0, None)?, data.text(0, None)?);
        if let Some(weight) = weights.first() {
            let weight = weight.text(0, None)?;
            self.line(format!(
                "nisa.tensor_scalar(dst={factor}, data={weight}, op0=nl.multiply, \
                 operand0={factor}, engine=nisa.vector_engine)"
            ));
        }
        let Some(shift) = weights.get(1) else {
            self.line(format!(
                "nisa.tensor_scalar(dst={into}, data={data}, op0=nl.subtract, \
                 operand0={mean}, op1=nl.multiply, operand1={factor})"
            ));
            return Ok(());
        };
        // One shift: what the mean comes to, less the bias.
        let bias = shift.text(0, None)?;
        self.line(format!(
            "nisa.scalar_tensor_tensor(dst={mean}, data={factor}, op0=nl.multiply, \
             operand0={mean}, op1=nl.subtract, operand1={bias})"
        ));
        self.line(format!(
            "nisa.tensor_scalar(dst={into}, data={data}, op0=nl.multiply, \
             operand0={factor}, op1=nl.subtract, operand1={mean})"
        ));
        Ok(())
    }

    /// Sets an own tile that no instruction of a pass writes: the ones of a sum, or for a
    /// group norm a matrix with the share of each channel in its group.
    pub fn set_once(&mut self, tile: ValueId) -> Result<()> {
        let module = self.module;
        for id in module.walk(module.body) {
            if module[id].target != ops::DISPATCH {
                continue;
            }
            let own: Vec<(&str, ValueId)> = module[id].arg("scratch")?;
            let Some(&(name, _)) = own.iter().find(|own| own.1 == tile) else {
                continue;
            };
            let own = self.own_tile(tile, 0)?;
            match name {
                "ones" => {
                    let whole = part(&own, PARTITIONS, &[(1, own.width())], 0);
                    self.line(format!("nisa.memset(dst={whole}, value=1.0)"));
                }
                "diagonal" => self.set_groups(&own, PARTITIONS, 1, 1.),
                "groups" => {
                    let inside = &module[module[id].regions[0]].operations;
                    let norm = inside.iter().map(|&op| &module[op]);
                    let mut norm = norm.filter(|op| op.target == ops::GROUP_NORM);
                    let Some(norm) = norm.next() else {
                        return fail("groups without a norm");
                    };
                    let count: i64 = norm.arg("num_groups")?;
                    let sizes = module.shape(norm.results[0]);
                    let size = sizes[1] / count;
                    // The images of a batch lie one below another.
                    let channels = sizes[0] * sizes[1];
                    self.set_groups(&own, channels, size, 1. / size as f64);
                }
                _ => {}
            }
            return Ok(());
        }
        Ok(())
    }

    /// `share` where row and column are of one group of so many, else 0.
    pub fn set_groups(&mut self, tile: &Tile, channels: i64, size: i64, share: f64) {
        let whole = part(tile, channels, &[(1, channels)], 0);
        let share = number(share);
        self.line(format!("nisa.memset(dst={whole}, value={share})"));
        // The first channel of the column's group is at most the row, and the last one no less.
        for (sign, offset) in [(-1, 0), (1, size - 1)] {
            self.line(format!(
                "nisa.affine_select(dst={whole}, pattern=[[{}, {}], [0, {size}]], \
                 channel_multiplier={}, on_true_tile={whole}, on_false_value=0.0, \
                 cmp_op=nl.greater_equal, offset={offset})",
                sign * size,
                channels / size,
                -sign
            ));
        }
    }
}
