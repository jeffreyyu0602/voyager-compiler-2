//! Ops along the row of each partition: softmax, norms, reductions, pools, `topk`.
use super::access::{ap, split_alike, Access, Tile};
use super::compute::{all, blocks, Call, Given::Lies, LOWEST};
use super::copies::number;
use super::kernel::Kernel;
use super::matrix::regrouped;
use crate::backend::trainium::dialect::PARTITIONS;
use crate::backend::trainium::instructions::FOUND_AT_ONCE;
use crate::codegen::ir::module::{fail, OpId, Operation, Result, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::ceil;
use crate::codegen::planning::moves::strides;
use std::collections::HashMap;

/// The columns of which one instruction finds the moments.
const MOMENT_COLUMNS: i64 = 512;

impl Kernel<'_> {
    pub fn softmax(&mut self, call: &Call<'_>) -> Result<()> {
        let Lies(data) = &call.given[0] else {
            return fail("a softmax of a number");
        };
        let mut both = [call.into.clone(), data.clone()];
        split_alike(&mut both)?;
        let [into, data] = both;
        let axes = axes_of(&data);
        let data_dims: Vec<i64> = data.columns.iter().map(|dim| dim.0).collect();
        for nth in 0..blocks(&into) {
            let rows = (into.count() - nth * PARTITIONS).min(PARTITIONS);
            let (into, data) = (into.text(nth, None)?, data.text(nth, None)?);
            let least = self.own(call, "maximum", nth, 1)?;
            let sum = self.own(call, "sum", nth, 1)?;
            let exponentials = dense(&self.own_of(call, "exponentials", nth)?, rows, &data_dims);
            // The negative maximum is what the exponential adds.
            self.line(format!(
                "nisa.tensor_reduce(dst={least}, op=nl.maximum, data={data}, axis={axes}, \
                 negate=True, keepdims=True)"
            ));
            self.line(format!(
                "nisa.activation(dst={exponentials}, op=nl.exp, data={data}, bias={least}, \
                 reduce_op=nl.add, reduce_res={sum}, reduce_cmd=nisa.reduce_cmd.reset_reduce)"
            ));
            if call.op.target == ops::LOG_SOFTMAX_ {
                self.line(format!("nisa.activation(dst={sum}, op=nl.log, data={sum})"));
                self.line(format!(
                    "nisa.tensor_scalar(dst={into}, data={data}, op0=nl.add, operand0={least}, \
                     op1=nl.subtract, operand1={sum})"
                ));
                continue;
            }
            self.line(format!("nisa.reciprocal(dst={sum}, data={sum})"));
            self.line(format!(
                "nisa.tensor_scalar(dst={into}, data={exponentials}, op0=nl.multiply, \
                 operand0={sum}, engine=nisa.vector_engine)"
            ));
        }
        Ok(())
    }

    /// A layer norm, or an RMS norm along the rows.
    pub fn norm(&mut self, call: &Call<'_>) -> Result<()> {
        let is_layer = call.op.target == ops::LAYER_NORM;
        let mut all_of = vec![call.into.clone()];
        for own in &call.given {
            let Lies(own) = own else {
                return fail("a norm with a number for its weight");
            };
            all_of.push(own.clone());
        }
        split_alike(&mut all_of)?;
        let [into, data, weights @ ..] = &all_of[..] else {
            return fail("a norm of nothing");
        };
        let eps = number(epsilon(call.op)?);
        for nth in 0..blocks(into) {
            let factor = self.own(call, "factor", nth, 1)?;
            let [mean, variance] = self.moments(call, data, nth)?;
            let square = match is_layer {
                true => variance,
                false => {
                    self.line(square_and_add(&factor, &mean, &variance));
                    factor.clone()
                }
            };
            self.line(format!(
                "nisa.activation(dst={factor}, op=nl.rsqrt, data={square}, bias={eps})"
            ));
            let (into, data) = (into.text(nth, None)?, data.text(nth, None)?);
            let weights = weights.iter().map(|own| own.text(nth, None));
            let weights = weights.collect::<Result<Vec<_>>>()?;
            match (is_layer, &weights[..]) {
                (true, []) => self.line(format!(
                    "nisa.tensor_scalar(dst={into}, data={data}, op0=nl.subtract, \
                     operand0={mean}, op1=nl.multiply, operand1={factor})"
                )),
                (true, [weight]) => {
                    self.line(format!(
                        "nisa.tensor_scalar(dst={into}, data={data}, op0=nl.subtract, \
                         operand0={mean}, op1=nl.multiply, operand1={factor})"
                    ));
                    self.line(format!(
                        "nisa.tensor_tensor(dst={into}, data1={into}, data2={weight}, \
                         op=nl.multiply)"
                    ));
                }
                (true, [weight, shift, ..]) => {
                    self.line(format!(
                        "nisa.scalar_tensor_tensor(dst={into}, data={data}, op0=nl.subtract, \
                         operand0={mean}, op1=nl.multiply, operand1={weight})"
                    ));
                    self.line(format!(
                        "nisa.scalar_tensor_tensor(dst={into}, data={into}, op0=nl.multiply, \
                         operand0={factor}, op1=nl.add, operand1={shift})"
                    ));
                }
                (false, []) => self.line(format!(
                    "nisa.tensor_scalar(dst={into}, data={data}, op0=nl.multiply, \
                     operand0={factor}, engine=nisa.vector_engine)"
                )),
                (false, [weight, ..]) => self.line(format!(
                    "nisa.scalar_tensor_tensor(dst={into}, data={data}, op0=nl.multiply, \
                     operand0={factor}, op1=nl.multiply, operand1={weight})"
                )),
            }
        }
        Ok(())
    }

    /// Finds the mean and the variance of each row of a block.
    pub fn moments(&mut self, call: &Call<'_>, data: &Access, nth: i64) -> Result<[String; 2]> {
        let columns = all(data);
        let statistics = self.own_of(call, "statistics", nth)?;
        let moments = self.own_of(call, "moments", nth)?;
        let pieces = ceil(columns, MOMENT_COLUMNS);
        for piece in 0..pieces {
            let first = piece * MOMENT_COLUMNS;
            let count = (columns - first).min(MOMENT_COLUMNS);
            let own = self.part_of(call, &statistics, nth, 6 * piece, 6)?;
            let data = data.text(nth, Some((first, count)))?;
            self.line(format!("nisa.bn_stats(dst={own}, data={data})"));
        }
        let statistics = self.part_of(call, &statistics, nth, 0, 6 * pieces)?;
        let both = self.part_of(call, &moments, nth, 0, 2)?;
        self.line(format!("nisa.bn_aggr(dst={both}, data={statistics})"));
        Ok([
            self.part_of(call, &moments, nth, 0, 1)?,
            self.part_of(call, &moments, nth, 1, 1)?,
        ])
    }

    /// The largest of each window of a map: the taps of the window one after the other, the
    /// first two at once.
    pub fn max_pool(&mut self, id: OpId, from: ValueId, out: ValueId) -> Result<()> {
        let sizes = self.module.shape(self.module[id].results[0]).to_vec();
        let columns = self.columns(out)?;
        let place = self.place(out)?;
        // The tiles can be views of what the op gives and reads.
        let dims = regrouped(&place.dims, &sizes)?;
        let into = Access::new(self.tile(&place)?, place.offset, &dims, &sizes, columns, 1)?;
        let Some(taps) = self.module.taps(id)? else {
            return fail("a pool without a window");
        };
        let place = self.place(from)?;
        let tile = self.tile(&place)?;
        let read = self.module[id].all_input_values()[0];
        let lies = regrouped(&place.dims, self.module.shape(read))?;
        let map = lies.len() - 2;
        let mut reads = vec![];
        for row in 0..taps.size[0] {
            for column in 0..taps.size[1] {
                let mut offset = place.offset.clone();
                let mut dims = lies.clone();
                for (nth, tap) in [row, column].into_iter().enumerate() {
                    let (count, step) = (&mut dims[map + nth], lies[map + nth].1);
                    offset = offset.plus(tap * taps.dilation[nth] * step);
                    *count = (sizes[map + nth], step * taps.stride[nth]);
                }
                let tile = tile.clone();
                reads.push(Access::new(tile, offset, &dims, &sizes, columns, 1)?);
            }
        }
        let mut lies = vec![into];
        lies.extend(reads);
        split_alike(&mut lies)?;
        let [into, first, others @ ..] = &lies[..] else {
            return fail("a pool of nothing");
        };
        for nth in 0..blocks(into) {
            let into = into.text(nth, None)?;
            let mut so_far = first.text(nth, None)?;
            if others.is_empty() {
                self.line(format!("nisa.tensor_copy(dst={into}, src={so_far})"));
            }
            for other in others {
                let other = other.text(nth, None)?;
                self.line(format!(
                    "nisa.tensor_tensor(dst={into}, data1={so_far}, data2={other}, \
                     op=nl.maximum)"
                ));
                so_far.clone_from(&into);
            }
        }
        Ok(())
    }

    /// The largest values of each row and where they lie, eight at a time: each time they are
    /// taken out of the scores, which go from one slot to the other.
    pub fn topk(
        &mut self,
        op: &Operation,
        from: ValueId,
        into: &[Option<ValueId>],
        own: &HashMap<&str, ValueId>,
    ) -> Result<()> {
        let sizes = self.module.shape(from).to_vec();
        let (last, count): (i64, i64) = (sizes[sizes.len() - 1], op.arg("k")?);
        // Each partition that a result lies on finds it.
        let mut again = 1;
        for &out in into.iter().flatten() {
            again = again.max(self.tile(&self.place(out)?)?.copies);
        }
        let data = self.access(from, &sizes, last, again)?;
        let mut results = vec![];
        for &out in into {
            let found = |out| self.access(out, self.module.shape(out), count, again);
            results.push(out.map(found).transpose()?);
        }
        for nth in 0..blocks(&data) {
            let rows = (data.count() - nth * PARTITIONS).min(PARTITIONS);
            let whole = |tile: Tile, columns| {
                ap(&tile.name, &[(tile.width(), rows), (1, columns)], &0.into())
            };
            let held = last.max(FOUND_AT_ONCE);
            let scores = |slot| Ok(whole(self.own_tile(own["scores"], slot)?, held));
            let mut scores: Vec<String> = (0..2).map(scores).collect::<Result<_>>()?;
            let (tile, from) = (self.own_tile(own["scores"], 0)?, data.text(nth, None)?);
            if held > last {
                let pattern = [(tile.width(), rows), (1, held - last)];
                let behind = ap(&tile.name, &pattern, &last.into());
                self.line(format!("nisa.memset(dst={behind}, value={LOWEST:?})"));
            }
            let first = whole(tile, last);
            self.line(format!(
                "nisa.tensor_scalar(dst={first}, data={from}, op0=nl.maximum, operand0={LOWEST:?}, \
                 engine=nisa.vector_engine)"
            ));
            for first in (0..count).step_by(FOUND_AT_ONCE as usize) {
                let wanted = (count - first).min(FOUND_AT_ONCE);
                let mut found = vec![];
                let mut copies = vec![];
                for (result, name) in results.iter().zip(["values", "positions"]) {
                    let result = result.as_ref();
                    let result = result.map(|own| own.text(nth, Some((first, wanted))));
                    let result = result.transpose()?;
                    let own = own
                        .get(name)
                        .filter(|_| result.is_none() || wanted < FOUND_AT_ONCE);
                    found.push(match own {
                        None => result,
                        Some(&tile) => {
                            let tile = self.own_tile(tile, nth)?;
                            if let Some(result) = result {
                                let some = whole(tile.clone(), wanted);
                                copies.push(format!("nisa.tensor_copy(dst={result}, src={some})"));
                            }
                            Some(whole(tile, FOUND_AT_ONCE))
                        }
                    });
                }
                let [Some(values), positions] = &found[..] else {
                    return fail("a topk whose values have no tile");
                };
                let [from, rest] = &scores[..] else {
                    return fail("scores in one slot");
                };
                let positions = positions.as_ref();
                let positions = positions.map_or(String::new(), |own| format!(", dst_idx={own}"));
                let lines = [
                    format!("nisa.max8(dst={values}, src={from})"),
                    format!(
                        "nisa.nc_match_replace8(dst={rest}, data={from}, vals={values}, \
                         imm=-float('inf'){positions})"
                    ),
                ];
                lines
                    .into_iter()
                    .chain(copies)
                    .for_each(|line| self.line(line));
                scores.reverse();
            }
        }
        Ok(())
    }

    /// A reduction along the row, or for each step of a dim that is folded over all behind it.
    pub fn fold(&mut self, call: &Call<'_>) -> Result<()> {
        let Lies(data) = &call.given[0] else {
            return fail("a fold of a number");
        };
        let (op, is_mean) = match call.op.target {
            ops::SUM => ("nl.add", false),
            ops::MEAN | ops::ADAPTIVE_AVG_POOL2D | ops::ADAPTIVE_AVG_POOL2D_ => ("nl.add", true),
            ops::AMAX | ops::ANY => ("nl.maximum", false),
            _ => ("nl.minimum", false),
        };
        let (kept, read) = (all(&call.into), all(data));
        let folded = read / kept;
        for nth in 0..blocks(&call.into) {
            let into = call.into.text(nth, None)?;
            // A sum in parts, and that of a mean, lies in float32 until it is rounded once.
            let sum = match call.own.contains_key("sum") {
                true => self.own(call, "sum", nth, kept)?,
                false => into.clone(),
            };
            let last = if is_mean { &sum } else { &into };
            match (kept, folded) {
                (1, _) => {
                    let (from, axes) = (data.text(nth, None)?, axes_of(data));
                    self.line(format!(
                        "nisa.tensor_reduce(dst={last}, op={op}, data={from}, axis={axes}, \
                         keepdims=True)"
                    ));
                }
                (_, 1) => {
                    let from = data.text(nth, None)?;
                    self.line(format!("nisa.tensor_copy(dst={last}, src={from})"));
                }
                _ => {
                    let mut so_far = data.text(nth, Some((0, kept)))?;
                    for step in 1..folded {
                        let from = data.text(nth, Some((step * kept, kept)))?;
                        let into = if step + 1 == folded { last } else { &sum };
                        self.line(format!(
                            "nisa.tensor_tensor(dst={into}, data1={so_far}, data2={from}, \
                             op={op})"
                        ));
                        so_far.clone_from(&sum);
                    }
                }
            }
            if is_mean {
                let part = number(1. / folded as f64);
                self.line(format!(
                    "nisa.tensor_scalar(dst={into}, data={sum}, op0=nl.multiply, \
                     operand0={part})"
                ));
            }
        }
        Ok(())
    }
}

/// The mean of the squares, of the mean and the variance.
pub fn square_and_add(into: &str, mean: &str, variance: &str) -> String {
    format!(
        "nisa.scalar_tensor_tensor(dst={into}, data={mean}, op0=nl.multiply, operand0={mean}, \
         op1=nl.add, operand1={variance})"
    )
}

/// What a norm adds under its root.
pub fn epsilon(op: &Operation) -> Result<f64> {
    let eps = match op.target {
        ops::GROUP_NORM | ops::LAYER_NORM => Some(op.arg("eps")?),
        _ => op.arg::<Option<f64>>("eps")?,
    };
    Ok(eps.unwrap_or(f64::from(f32::EPSILON)))
}

/// The rows of a tile from the first on, with these dims along a partition one behind the
/// other.
fn dense(tile: &Tile, rows: i64, dims: &[i64]) -> String {
    let steps = strides(dims);
    let mut pattern = vec![(tile.width(), rows)];
    pattern.extend(steps.zip(dims.iter().copied()));
    if dims.is_empty() {
        pattern.push((1, 1));
    }
    ap(&tile.name, &pattern, &0.into())
}

/// The dims of an operand behind the partitions.
fn axes_of(data: &Access) -> String {
    match data.columns.len().max(1) {
        1 => "1".into(),
        count => {
            let axes: Vec<_> = (1..=count).map(|axis| axis.to_string()).collect();
            format!("({})", axes.join(", "))
        }
    }
}
