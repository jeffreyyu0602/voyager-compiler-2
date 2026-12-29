//! The instructions of a dispatch (`nki.md`, "Instructions, for each 128 rows").
use super::access::{ap, joined, split_alike, Access, Tile};
use super::copies::number;
use super::kernel::Kernel;
use super::matrix::{regrouped, Body};
use super::tensor::part;
use crate::backend::trainium::dialect::{targets, ENGINE, PARTITIONS};
use crate::backend::trainium::instructions::{CHOSEN, SELECTS};
use crate::codegen::bufferize::dispatch::{dtype as dtype_of, width};
use crate::codegen::ir::module::{fail, Arg, OpId, Operation, Result, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::is_view;
use crate::codegen::plan::ceil;
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::iter::repeat;

/// The largest number of FP8.
const FP8_MAX: f64 = 240.;
/// What stands for minus infinity in an instruction: the lowest number that BF16 has too.
pub const LOWEST: f64 = -3.3895313892515355e38;

/// What an op reads.
#[derive(Clone)]
pub enum Given {
    Number(f64),
    Lies(Access),
}
use Given::{Lies, Number};

/// An op of a dispatch with its operands and where its result goes.
pub struct Call<'a> {
    pub op: &'a Operation,
    pub into: Access,
    pub given: Vec<Given>,
    /// The own tiles, by name.
    pub own: HashMap<&'a str, ValueId>,
}

impl Kernel<'_> {
    pub fn dispatch(&mut self, dispatch: &Operation) -> Result<()> {
        let module = self.module;
        let body = &module[dispatch.regions[0]];
        let buffers: Vec<ValueId> = dispatch.arg("ins")?;
        let outs: Vec<ValueId> = dispatch.arg("outs")?;
        let own: Vec<(&str, ValueId)> = dispatch.arg("scratch")?;
        let own: HashMap<&str, ValueId> = own.into_iter().collect();
        let lies: HashMap<ValueId, ValueId> = body.arguments.iter().copied().zip(buffers).collect();
        let Some((&end, inside)) = body.operations.split_last() else {
            return fail("a dispatch without an end");
        };
        // A cast stands where a value goes to its tile, which rounds it.
        let is_named = |op: &OpId| {
            let target = module[*op].target;
            is_view(target) || [ops::CAST, ops::CLONE].contains(&target)
        };
        let computed: Vec<OpId> = inside.iter().copied().filter(|op| !is_named(op)).collect();
        let source = |mut value: ValueId| {
            while let Some(op) = module.maker(value).filter(is_named) {
                value = module[op].all_input_values()[0];
            }
            value
        };
        let given: Vec<&Arg> = module[end].arg("values")?;
        let values = given.into_iter().map(|value| match value {
            Arg::Value(value) => Ok(*value),
            _ => fail("a dispatch that gives a number"),
        });
        let values: Vec<ValueId> = values.collect::<Result<_>>()?;
        let made: Vec<ValueId> = values.iter().map(|&value| source(value)).collect();
        if let [first, ..] = computed[..] {
            if [targets().matmul, targets().conv2d].contains(&module[first].target) {
                return self.matrix(&Body {
                    computed: computed.iter().map(|&op| &module[op]).collect(),
                    taps: module.taps(first)?,
                    lies,
                    given: values.into_iter().zip(outs).collect(),
                    own,
                    leaves_by_scalar: dispatch.arg::<Option<&str>>(ENGINE)?.is_some(),
                });
            }
        }
        match computed[..] {
            [] if own.contains_key("swapped") => self.swap(lies[&made[0]], outs[0], &own),
            [] => self.copy_tile(lies[&made[0]], outs[0]),
            [id] if module[id].target == ops::TOPK => {
                let op = &module[id];
                let into = op.results.iter().map(|result| {
                    let place = made.iter().position(|value| value == result);
                    place.map(|place| outs[place])
                });
                let into: Vec<_> = into.collect();
                self.topk(op, lies[&source(op.all_input_values()[0])], &into, &own)
            }
            [id] if [targets().select_max, targets().exp_sum].contains(&module[id].target) => {
                self.score(&module[id], &outs, &lies)
            }
            [id] if made.len() == 1 && module.maker(made[0]) == Some(id) => {
                let op = &module[id];
                match op.target {
                    ops::MUL_SCALAR if dispatch.arg::<Option<&str>>(ENGINE)?.is_some() => {
                        let call = self.call(op, outs[0], &lies, own)?;
                        self.on_engine(Some("gpsimd"), |own| own.compute(&call))
                    }
                    ops::ARANGE => self.count_rows(op, outs[0]),
                    target if target == targets().diagonal => self.diagonal(op, outs[0]),
                    target if target == targets().rms_norm => {
                        self.norm_down(op, outs[0], &lies, own)
                    }
                    ops::PAD => {
                        let from = lies[&source(op.all_input_values()[0])];
                        self.pad(op, from, outs[0])
                    }
                    ops::CONV1D | ops::CONV2D => self.depthwise(id, outs[0], &lies, own),
                    ops::MAX_POOL2D => {
                        let from = lies[&source(op.all_input_values()[0])];
                        self.max_pool(id, from, outs[0])
                    }
                    _ => {
                        let call = self.call(op, outs[0], &lies, own)?;
                        self.compute(&call)
                    }
                }
            }
            _ => fail("a dispatch of several ops"),
        }
    }

    /// Copies a tile, in its dtype or to that of the other one.
    fn copy_tile(&mut self, from: ValueId, out: ValueId) -> Result<()> {
        let sizes = self.module.shape(out).to_vec();
        let columns = self.columns(out)?;
        let again = self.tile(&self.place(out)?)?.copies;
        let into = self.access(out, &sizes, columns, again)?;
        if let Some(value) = self.constant(from)? {
            for nth in 0..blocks(&into) {
                let dst = into.text(nth, None)?;
                self.line(format!("nisa.memset(dst={dst}, value={})", number(value)));
            }
            return Ok(());
        }
        let mut both = [into, self.access(from, &sizes, columns, again)?];
        split_alike(&mut both)?;
        let [into, from] = both;
        let columns = all(&into);
        for nth in 0..blocks(&into) {
            let src = match from.is_value() && columns > 1 {
                // One value a row is read again and again.
                true => from.pattern(nth, &[(columns, 0)], 0)?,
                false => from.text(nth, None)?,
            };
            self.instruction("tensor_copy", &into.text(nth, None)?, &[("src", src)]);
        }
        Ok(())
    }

    /// Sets a tile, and copies another one into it.
    fn pad(&mut self, op: &Operation, from: ValueId, out: ValueId) -> Result<()> {
        // The tiles can be views of what the op gives and reads.
        let sizes = [op.results[0], op.all_input_values()[0]];
        let sizes = sizes.map(|value| self.module.shape(value).to_vec());
        let row = self.columns(out)?;
        let ends = (1..=sizes[0].len()).map(|along| sizes[0].len() - along);
        let mut ends = ends.filter(|&dim| sizes[0][dim..].iter().product::<i64>() == row);
        let Some(dim) = ends.next() else {
            return fail("a pad of a tile that cuts a dim");
        };
        let place = self.place(out)?;
        let tile = self.tile(&place)?;
        let again = tile.copies;
        let whole = self.access(out, &sizes[0], row, again)?;
        let value = match op.arg::<&Arg>("value")? {
            Arg::Float(value) => number(*value),
            Arg::Int(value) => number(*value as f64),
            _ => return fail("a pad with a value that is computed"),
        };
        for nth in 0..blocks(&whole) {
            let dst = whole.text(nth, None)?;
            self.line(format!("nisa.memset(dst={dst}, value={value})"));
        }
        // How many stand ahead, the last dim first.
        let pad: Vec<i64> = op.arg("pad")?;
        let ahead = pad.chunks(2).map(|both| both[0]).chain(repeat(0));
        let mut offset = place.offset;
        let lies = regrouped(&place.dims, &sizes[0])?;
        for (own, ahead) in lies.iter().rev().zip(ahead) {
            offset.add(&own.1.into(), ahead);
        }
        let dims = lies.iter().zip(&sizes[1]);
        let dims: Vec<_> = dims.map(|(own, &size)| (size, own.1)).collect();
        let row = sizes[1][dim..].iter().product();
        let into = Access::new(tile, offset, &dims, &sizes[1], row, again)?;
        let mut both = [into, self.access(from, &sizes[1], row, again)?];
        split_alike(&mut both)?;
        let [into, from] = both;
        for nth in 0..blocks(&into) {
            let src = from.text(nth, None)?;
            self.instruction("tensor_copy", &into.text(nth, None)?, &[("src", src)]);
        }
        Ok(())
    }

    /// How many elements of a tile that is written lie along a partition.
    pub fn columns(&self, value: ValueId) -> Result<i64> {
        let place = self.place(value)?;
        let row = self.tile(&place)?.row;
        let mut columns = 1;
        for (count, step) in joined(place.dims).into_iter().rev() {
            if step >= row {
                break;
            }
            columns *= count.min(ceil(row, step));
        }
        Ok(columns)
    }

    /// A tile as an operand of an op with these `sizes` (`Access::new`). It can have the same
    /// elements in the dims of a view.
    pub fn access(
        &self,
        value: ValueId,
        sizes: &[i64],
        columns: i64,
        again: i64,
    ) -> Result<Access> {
        let place = self.place(value)?;
        let tile = self.tile(&place)?;
        let own = place.dims.iter().map(|dim| dim.0);
        let is_view = own.clone().ne(sizes.iter().copied())
            && own.product::<i64>() == sizes.iter().product::<i64>();
        let dims = match is_view {
            true => regrouped(&place.dims, sizes)?,
            false => place.dims,
        };
        Access::new(tile, place.offset, &dims, sizes, columns, again)
    }

    /// An op with what it reads, each on the partitions of its result. One that folds the row
    /// reads more columns than it writes.
    fn call<'a>(
        &self,
        op: &'a Operation,
        out: ValueId,
        lies: &HashMap<ValueId, ValueId>,
        own_tiles: HashMap<&'a str, ValueId>,
    ) -> Result<Call<'a>> {
        let sizes = self.module.shape(op.results[0]).to_vec();
        let written = self.columns(out)?;
        let again = self.tile(&self.place(out)?)?.copies;
        let into = self.access(out, &sizes, written, again)?;
        let mut given = vec![];
        // By place: a value can be both. The core computes with no table of codes.
        let operands = op.named_values().into_iter().map(|(_, value)| value);
        let operands = operands.filter(|&value| !op.is_table(value));
        for (place, value) in operands.enumerate() {
            let Some(&buffer) = lies.get(&self.uncast(value)) else {
                return fail(format!("{} of what the dispatch computes", op.target));
            };
            given.push(match self.constant(buffer)? {
                Some(number) => Number(number),
                None => {
                    let own = self.module.shape(value);
                    let is_fold = own.iter().product::<i64>() > sizes.iter().product();
                    Lies(match is_fold && place == 0 {
                        // TensorE sums the rows, the others fold along them.
                        true if own_tiles.contains_key("ones") => {
                            self.access(buffer, own, written, 1)?
                        }
                        true => {
                            let row = own.iter().product::<i64>() * again / into.count();
                            self.access(buffer, own, row, again)?
                        }
                        // One weight for each channel, which every image reads.
                        false if op.target == ops::GROUP_NORM && place > 0 => {
                            self.access(buffer, &sizes[..2], 1, again)?
                        }
                        false => self.access(buffer, &sizes, written, again)?,
                    })
                }
            });
        }
        Ok(Call {
            op,
            into,
            given,
            own: own_tiles,
        })
    }

    /// What a value is before the casts that an engine does as it reads: to a float.
    pub fn uncast(&self, mut value: ValueId) -> ValueId {
        let module = self.module;
        while let Some(op) = module.maker(value) {
            let is_float = |value: ValueId| width(&dtype_of(&module[value].typ).0).is_some();
            if module[op].target != ops::CAST || !is_float(value) {
                break;
            }
            value = module[op].all_input_values()[0];
        }
        value
    }

    fn instruction(&mut self, name: &str, into: &str, args: &[(&str, String)]) {
        let args = args.iter().map(|(name, arg)| format!(", {name}={arg}"));
        let args: String = args.collect();
        self.line(format!("nisa.{name}(dst={into}{args})"));
    }

    fn compute(&mut self, call: &Call<'_>) -> Result<()> {
        match call.op.target {
            ops::SOFTMAX | ops::LOG_SOFTMAX_ => self.softmax(call),
            ops::RMS_NORM if call.own.contains_key("ones") => self.norm_one_row(call),
            ops::LAYER_NORM | ops::RMS_NORM => self.norm(call),
            ops::GROUP_NORM => self.group_norm(call),
            ops::SUM | ops::MEAN if call.own.contains_key("ones") => self.sum_rows(call),
            ops::SUM
            | ops::MEAN
            | ops::AMAX
            | ops::AMIN
            | ops::ANY
            | ops::ADAPTIVE_AVG_POOL2D
            | ops::ADAPTIVE_AVG_POOL2D_ => self.fold(call),
            _ => self.pointwise(call),
        }
    }
}

pub fn blocks(access: &Access) -> i64 {
    ceil(access.count(), PARTITIONS)
}

/// The columns of an operand, all together.
pub fn all(access: &Access) -> i64 {
    access.columns.iter().map(|dim| dim.0).product()
}

/// The own tiles of a call.
impl Kernel<'_> {
    /// An own tile on the rows of a block: all of its columns, or those of one instruction.
    pub fn own(&self, call: &Call<'_>, name: &str, nth: i64, columns: i64) -> Result<String> {
        let tile = self.own_of(call, name, nth)?;
        self.part_of(call, &tile, nth, 0, columns)
    }

    pub fn own_of(&self, call: &Call<'_>, name: &str, nth: i64) -> Result<Tile> {
        match call.own.get(name) {
            Some(&value) => self.own_tile(value, nth),
            None => fail(format!("an op without its own tile {name}")),
        }
    }

    pub fn part_of(
        &self,
        call: &Call<'_>,
        tile: &Tile,
        nth: i64,
        first: i64,
        columns: i64,
    ) -> Result<String> {
        let rows = (call.into.count() - nth * PARTITIONS).min(PARTITIONS);
        let pattern = [(tile.width(), rows), (1, columns)];
        Ok(ap(&tile.name, &pattern, &first.into()))
    }
}

/// An op that computes each element from one of every operand.
impl Kernel<'_> {
    fn pointwise(&mut self, call: &Call<'_>) -> Result<()> {
        let mut lies: Vec<Access> = vec![call.into.clone()];
        lies.extend(call.given.iter().filter_map(|given| match given {
            Lies(own) => Some(own.clone()),
            Number(_) => None,
        }));
        split_alike(&mut lies)?;
        let into = &lies[0];
        let columns = all(into);
        // Of one value a row alone the instruction reads each again and again, and so it does of
        // the condition of a select.
        let is_alone = lies[1..].iter().all(Access::is_value);
        let is_repeated = columns > 1 && (is_alone || SELECTS.contains(&call.op.target));
        let mut values = vec![];
        let mut held = columns;
        let mut parts = call.own.clone();
        // The number of a `where` has one column.
        parts.remove("number");
        // The reciprocal of a divisor with a single row is taken once.
        let divisor = lies.iter_mut().skip(1).nth(1);
        let divisor = divisor.filter(|own| own.tile.rows == 1 && !own.is_value());
        let divisor = divisor.filter(|_| call.op.target == ops::DIV);
        let is_taken = divisor.is_some();
        if let (Some(own), Some(&tile)) = (divisor, call.own.get("reciprocal")) {
            parts.remove("reciprocal");
            let Tile { name, pitch, .. } = self.own_tile(tile, 0)?;
            let into = Tile {
                name,
                pitch,
                ..own.tile.clone()
            };
            let whole = |tile: &Tile| {
                let pattern = [(tile.width(), tile.partitions()), (1, tile.row)];
                ap(&tile.name, &pattern, &0.into())
            };
            let from = whole(&own.tile);
            self.instruction("reciprocal", &whole(&into), &[("data", from)]);
            own.tile = into;
        }
        let into = &lies[0];
        let mut rest = lies[1..].iter();
        for (place, given) in call.given.iter().enumerate() {
            let (Lies(_), Some(own)) = (given, rest.as_slice().first()) else {
                values.push(match given {
                    Number(own) => Err(*own),
                    Lies(_) => return fail("an operand that is not there"),
                });
                continue;
            };
            rest.next();
            // One value a row is read in float32, and of a divisor the reciprocal.
            let is_divisor = call.op.target == ops::DIV && place == 1 && own.is_value();
            let (name, how) = match is_divisor {
                true => ("reciprocal".to_string(), "reciprocal"),
                false => (format!("value_{place}"), "tensor_copy"),
            };
            let taken = match call.own.get(&*name) {
                Some(&tile) if own.is_value() => {
                    parts.remove(&*name);
                    Some(self.take_values(own, tile, how)?)
                }
                _ => None,
            };
            values.push(Ok((own, taken)));
        }
        // As many at once as the other own tiles have.
        for &tile in parts.values() {
            held = held.min(self.own_tile(tile, 0)?.row);
        }
        for nth in 0..blocks(into) {
            let mut operands: Vec<Text> = vec![];
            for piece in 0..ceil(columns, held) {
                let first = piece * held;
                let part = Some((first, held.min(columns - first)));
                operands.clear();
                for value in &values {
                    let is_first = operands.iter().all(|own| matches!(own, Text::Number(_)));
                    operands.push(match value {
                        Err(own) => Text::Number(*own),
                        Ok((own, _)) if is_repeated && own.is_value() && is_first => {
                            let count = part.map_or(1, |part| part.1);
                            Text::Tile(own.pattern(nth, &[(count, 0)], 0)?)
                        }
                        Ok((_, Some(taken))) => Text::Value(taken[nth as usize].clone()),
                        Ok((own, None)) if own.is_value() && columns > 1 => {
                            Text::Value(own.text(nth, None)?)
                        }
                        Ok((own, None)) if is_taken && operands.len() == 1 => {
                            Text::Reciprocal(own.text(nth, part)?)
                        }
                        Ok((own, None)) => Text::Tile(own.text(nth, part)?),
                    });
                }
                let count = part.map_or(1, |part| part.1);
                let into = into.text(nth, part)?;
                self.elementwise(call, nth, count, &into, &operands)?;
            }
        }
        Ok(())
    }

    /// Brings one value for each row into an own tile, as `how` makes it, and gives it for
    /// each 128 rows: with one instruction if they lie there one behind the other.
    pub fn take_values(&mut self, from: &Access, tile: ValueId, how: &str) -> Result<Vec<String>> {
        let tile = self.own_tile(tile, 0)?;
        let (count, blocks) = (from.count(), blocks(from));
        let operand = if how == "tensor_copy" { "src" } else { "data" };
        let column = |rows, first: i64, columns| {
            ap(
                &tile.name,
                &[(tile.width(), rows), (1, columns)],
                &first.into(),
            )
        };
        let rows = |block: i64| (count - block * PARTITIONS).min(PARTITIONS);
        if from.tile.rows == count && from.tile.copies == 1 {
            let from = from.on_partitions(0..blocks, rows(0), &[(from.tile.pitch, blocks)], 0)?;
            self.instruction(how, &column(rows(0), 0, blocks), &[(operand, from)]);
        } else {
            for block in 0..blocks {
                let from = from.text(block, None)?;
                self.instruction(how, &column(rows(block), block, 1), &[(operand, from)]);
            }
        }
        Ok((0..blocks)
            .map(|block| column(rows(block), block, 1))
            .collect())
    }

    /// The side of a `where` in the dtype of its result.
    fn converted(&mut self, call: &Call<'_>, side: &str, nth: i64, columns: i64) -> Result<String> {
        let chosen = self.own(call, CHOSEN, nth, columns)?;
        self.line(format!("nisa.tensor_copy(dst={chosen}, src={side})"));
        Ok(chosen)
    }

    /// The instructions of an op on so many columns of 128 rows.
    pub fn elementwise(
        &mut self,
        call: &Call<'_>,
        nth: i64,
        columns: i64,
        into: &str,
        given: &[Text],
    ) -> Result<()> {
        let op = call.op;
        let own = |name: &str| self.own(call, name, nth, columns);
        let scalar = |name: &str| scalar_of(op, name);
        // neuronx-cc multiplies integers by integers alone.
        let is_whole = self.dtype_of(op.results[0])? == "nl.int32";
        let numeral = |by: f64| match is_whole {
            true => Text::Whole(by as i64),
            false => Text::Number(by),
        };
        let with = |name: &str| -> Result<Vec<Text>> {
            Ok(vec![given[0].clone(), numeral(scalar(name)?)])
        };
        // PyTorch compares with the number as the tensor's dtype has it.
        let is_short = self.dtype_of(op.all_input_values()[0])? == "nl.bfloat16";
        let beside = || -> Result<Vec<Text>> {
            let number = scalar("other")?;
            let number = if is_short {
                to_bfloat16(number)
            } else {
                number
            };
            Ok(vec![given[0].clone(), Text::Number(number)])
        };
        if let Some(function) = function_of(op)? {
            let from = given[0].text();
            self.instruction(
                "activation",
                into,
                &[("op", function.into()), ("data", from)],
            );
            return Ok(());
        }
        match op.target {
            ops::DIV_SCALAR_MODE => {
                let by = scalar("other")?;
                let shift = by.log2();
                if self.dtype_of(op.results[0])? != "nl.int32" || shift.fract() != 0. {
                    return fail("a division of whole numbers by no power of 2");
                }
                let from = given[0].text();
                self.line(format!(
                    "nisa.tensor_scalar(dst={into}, data={from}, op0=nl.right_shift, \
                     operand0={shift:.0}, engine=nisa.vector_engine)"
                ));
                Ok(())
            }
            ops::DIV | ops::DIV_SCALAR => {
                let by = match op.target {
                    ops::DIV => given[1].clone(),
                    _ => Text::Number(scalar("other")?),
                };
                let by = match by {
                    Text::Number(by) => Text::Number(1. / by),
                    Text::Whole(by) => Text::Number(1. / by as f64),
                    // Its reciprocal has been taken.
                    Text::Value(by) => Text::Value(by),
                    Text::Reciprocal(by) => Text::Tile(by),
                    Text::Tile(from) => {
                        let into = own("reciprocal")?;
                        self.line(format!("nisa.reciprocal(dst={into}, data={from})"));
                        Text::Tile(into)
                    }
                };
                self.binary("nl.multiply", into, &[given[0].clone(), by])
            }
            ops::QUANTIZE => {
                let Some(Text::Number(scale)) = given.get(1) else {
                    return fail("a quantize whose scale is no number");
                };
                let scaled = own("scaled")?;
                let by = Text::Number(1. / scale);
                self.binary("nl.multiply", &scaled, &[given[0].clone(), by])?;
                self.clamp(into, &scaled, -FP8_MAX, FP8_MAX);
                Ok(())
            }
            ops::DEQUANTIZE => self.binary("nl.multiply", into, &given[..2]),
            ops::CLAMP | ops::HARDTANH => {
                let bound = |name: &str, none: f64| -> Result<f64> {
                    match op.target {
                        ops::CLAMP => match op.arg::<Option<&Arg>>(name)? {
                            None => Ok(none),
                            Some(_) => match op.arg::<Option<&Arg>>(name)? {
                                Some(Arg::Float(x)) => Ok(*x),
                                Some(Arg::Int(n)) => Ok(*n as f64),
                                _ => fail("a bound that is computed"),
                            },
                        },
                        _ => scalar(name),
                    }
                };
                let names = match op.target {
                    ops::CLAMP => ["min", "max"],
                    _ => ["min_val", "max_val"],
                };
                let (low, high) = (bound(names[0], LOWEST)?, bound(names[1], -LOWEST)?);
                self.clamp(into, &given[0].text(), low, high);
                Ok(())
            }
            ops::SIN | ops::COS => {
                let (angle, turned) = (own("angle")?, own("turned")?);
                let turns = own("turns")?;
                // A cosine is the sine a quarter of a turn on.
                let ahead = if op.target == ops::COS { FRAC_PI_2 } else { 0. };
                let (whole, part, half) = (number(-TAU), number(1. / TAU), number(PI));
                let from = given[0].text();
                for line in [
                    format!("nisa.tensor_scalar(dst={angle}, data={from}, op0=nl.add, operand0={})", number(ahead)),
                    format!("nisa.tensor_scalar(dst={turns}, data={angle}, op0=nl.multiply, operand0={part})"),
                    format!("nisa.scalar_tensor_tensor(dst={turned}, data={turns}, op0=nl.multiply, operand0={whole}, op1=nl.add, operand1={angle})"),
                    format!("nisa.tensor_scalar(dst={angle}, data={turned}, op0=nl.greater, operand0={half})"),
                    format!("nisa.scalar_tensor_tensor(dst={turned}, data={angle}, op0=nl.multiply, operand0={whole}, op1=nl.add, operand1={turned})"),
                    format!("nisa.activation(dst={into}, op=nl.sin, data={turned})"),
                ] {
                    self.line(line);
                }
                Ok(())
            }
            ops::WHERE | ops::WHERE_SCALAR | ops::WHERE_SCALAR_SELF | ops::WHERE_SCALAR_OTHER => {
                let mut sides = given[1..].iter().cloned();
                let mut side = |name: &str, is_number: bool| match is_number {
                    true => Ok(Text::Number(scalar(name)?)),
                    false => match sides.next() {
                        Some(own) => Ok(own),
                        None => fail("a where without a side"),
                    },
                };
                let numbers = |targets: &[Target]| targets.contains(&op.target);
                let yes = side(
                    "self",
                    numbers(&[ops::WHERE_SCALAR, ops::WHERE_SCALAR_SELF]),
                )?;
                let no = side(
                    "other",
                    numbers(&[ops::WHERE_SCALAR, ops::WHERE_SCALAR_OTHER]),
                )?;
                let holds = given[0].text();
                let select = |tile: &str, own: &str, how: &str| {
                    format!(
                        "nisa.select_reduce(dst={into}, predicate={holds}, on_true={tile}, \
                         on_false={own}{how})"
                    )
                };
                let copy = |tile: &str| {
                    format!(
                        "nisa.tensor_copy_predicated(dst={into}, src={tile}, predicate={holds})"
                    )
                };
                // Neither a select nor a predicated copy converts the side that it takes.
                let has_other = call.own.contains_key(CHOSEN);
                let (yes, no) = match (yes, no) {
                    (Text::Tile(yes), no) if has_other => {
                        (Text::Tile(self.converted(call, &yes, nth, columns)?), no)
                    }
                    (yes, Text::Tile(no)) if has_other => {
                        (yes, Text::Tile(self.converted(call, &no, nth, columns)?))
                    }
                    sides => sides,
                };
                const IS_REVERSED: &str = ", reverse_pred=True";
                let is_float = width(&dtype_of(&self.module[op.results[0]].typ).0).is_some();
                let is_copied = !is_float || columns == 1;
                match (yes, no) {
                    // A select takes no integers and no single column, and a predicated copy no
                    // predicate reversed.
                    (Text::Tile(yes), Text::Number(no)) if is_copied => {
                        self.line(format!("nisa.memset(dst={into}, value={})", number(no)));
                        self.line(copy(&yes));
                    }
                    (Text::Number(yes), no) if is_copied => {
                        let tile = self.own_of(call, "number", nth)?;
                        let rows = (call.into.count() - nth * PARTITIONS).min(PARTITIONS);
                        let one = self.part_of(call, &tile, nth, 0, 1)?;
                        let all = [(tile.width(), rows), (0, columns)];
                        let all = ap(&tile.name, &all, &0.into());
                        self.line(format!("nisa.memset(dst={one}, value={})", number(yes)));
                        self.line(match no {
                            Text::Number(no) => {
                                format!("nisa.memset(dst={into}, value={})", number(no))
                            }
                            no => format!("nisa.tensor_copy(dst={into}, src={})", no.text()),
                        });
                        self.line(copy(&all));
                    }
                    (Text::Tile(yes), no @ (Text::Number(_) | Text::Value(_))) => {
                        self.line(select(&yes, &no.text(), ""));
                    }
                    (yes @ (Text::Number(_) | Text::Value(_)), Text::Tile(no)) => {
                        self.line(select(&no, &yes.text(), IS_REVERSED));
                    }
                    (Text::Number(yes), no @ Text::Value(_)) => {
                        self.line(format!("nisa.memset(dst={into}, value={})", number(yes)));
                        self.line(select(into, &no.text(), ""));
                    }
                    (yes @ (Text::Number(_) | Text::Value(_)), Text::Number(no)) => {
                        let no = number(no);
                        self.line(format!("nisa.memset(dst={into}, value={no})"));
                        self.line(select(into, &yes.text(), IS_REVERSED));
                    }
                    (Text::Tile(yes), Text::Tile(no)) => {
                        self.line(format!("nisa.tensor_copy(dst={into}, src={no})"));
                        self.line(copy(&yes));
                    }
                    _ => return fail("a where that the plan has refused"),
                }
                Ok(())
            }
            target if target == targets().tensor_scalar => self.two_ops(op, into, given),
            target if target == targets().scale_add => {
                let (data, by, other) = (given[0].text(), given[1].text(), given[2].text());
                self.line(format!(
                    "nisa.scalar_tensor_tensor(dst={into}, data={data}, op0=nl.multiply, \
                     operand0={by}, op1=nl.add, operand1={other})"
                ));
                Ok(())
            }
            ops::RECIPROCAL => {
                let from = given[0].text();
                self.line(format!("nisa.reciprocal(dst={into}, data={from})"));
                Ok(())
            }
            ops::ABS => {
                let from = given[0].text();
                self.line(format!(
                    "nisa.tensor_scalar(dst={into}, data={from}, op0=nl.abs, operand0=None)"
                ));
                Ok(())
            }
            ops::NEG => self.binary("nl.multiply", into, &[given[0].clone(), numeral(-1.)]),
            ops::LOGICAL_NOT | ops::BITWISE_NOT => {
                if self.dtype_of(op.results[0])? != "nl.uint8" {
                    return fail("the bits of a number turned");
                }
                self.binary("nl.equal", into, &[given[0].clone(), Text::Number(0.)])
            }
            ops::POW_SCALAR if scalar("exponent")? == 2. => {
                self.binary("nl.multiply", into, &[given[0].clone(), given[0].clone()])
            }
            ops::ADD_SCALAR => self.binary("nl.add", into, &with("other")?),
            ops::SUB_SCALAR => self.binary("nl.subtract", into, &with("other")?),
            ops::RSUB_SCALAR => {
                let mut both = with("other")?;
                both.reverse();
                self.binary("nl.subtract", into, &both)
            }
            ops::MUL_SCALAR => self.binary("nl.multiply", into, &with("other")?),
            ops::EQ_SCALAR => self.binary("nl.equal", into, &beside()?),
            ops::NE_SCALAR => self.binary("nl.not_equal", into, &beside()?),
            ops::LT_SCALAR => self.binary("nl.less", into, &beside()?),
            ops::LE_SCALAR => self.binary("nl.less_equal", into, &beside()?),
            ops::GT_SCALAR => self.binary("nl.greater", into, &beside()?),
            ops::GE_SCALAR => self.binary("nl.greater_equal", into, &beside()?),
            target => {
                let is_bool = self.dtype_of(op.results[0])? == "nl.uint8";
                let sign = match target {
                    ops::ADD => "nl.add",
                    ops::SUB => "nl.subtract",
                    ops::MUL if is_bool => "nl.logical_and",
                    ops::MUL => "nl.multiply",
                    ops::MAXIMUM => "nl.maximum",
                    ops::MINIMUM => "nl.minimum",
                    ops::EQ => "nl.equal",
                    ops::NE => "nl.not_equal",
                    ops::LT => "nl.less",
                    ops::LE => "nl.less_equal",
                    ops::GT => "nl.greater",
                    ops::GE => "nl.greater_equal",
                    ops::LOGICAL_AND => "nl.logical_and",
                    ops::LOGICAL_OR => "nl.logical_or",
                    ops::BITWISE_AND if is_bool => "nl.logical_and",
                    ops::BITWISE_OR if is_bool => "nl.logical_or",
                    ops::BITWISE_AND => "nl.bitwise_and",
                    ops::BITWISE_OR => "nl.bitwise_or",
                    _ => return fail(format!("{target} in NKI")),
                };
                let is_sum = [ops::ADD, ops::SUB].contains(&target);
                let factor = if is_sum { scalar("alpha")? } else { 1. };
                if factor == 1. {
                    return self.binary(sign, into, given);
                }
                let [Text::Tile(one), Text::Tile(other)] = given else {
                    return fail("a sum with a factor of one value");
                };
                let factor = number(if target == ops::SUB { -factor } else { factor });
                self.line(format!(
                    "nisa.scalar_tensor_tensor(dst={into}, data={other}, op0=nl.multiply, \
                     operand0={factor}, op1=nl.add, operand1={one})"
                ));
                Ok(())
            }
        }
    }

    /// `(data op0 operand0) op1 operand1`.
    fn two_ops(&mut self, op: &Operation, into: &str, given: &[Text]) -> Result<()> {
        let mut given = given.iter();
        let Some(Text::Tile(data)) = given.next() else {
            return fail("two ops on no tile");
        };
        let mut line = format!("nisa.tensor_scalar(dst={into}, data={data}");
        let mut has_value = false;
        for nth in 0..2 {
            let beside = match op.arg::<Option<ValueId>>(&format!("operand{nth}"))? {
                Some(_) => given.next().cloned(),
                None => Some(Text::Number(op.arg(&format!("number{nth}"))?)),
            };
            let Some(beside) = beside else {
                return fail("two ops without an operand");
            };
            has_value |= matches!(beside, Text::Value(_));
            let sign: &str = op.arg(&format!("op{nth}"))?;
            line += &format!(", op{nth}=nl.{sign}, operand{nth}={}", beside.text());
            if op.arg(&format!("reverse{nth}"))? {
                line += &format!(", reverse{nth}=True");
            }
        }
        // One value a row is read by VectorE.
        let engine = match has_value {
            true => ", engine=nisa.vector_engine".to_string(),
            false => self.engine_text(),
        };
        self.line(format!("{line}{engine})"));
        Ok(())
    }

    fn clamp(&mut self, into: &str, from: &str, low: f64, high: f64) {
        self.line(format!(
            "nisa.tensor_scalar(dst={into}, data={from}, op0=nl.minimum, operand0={}, \
             op1=nl.maximum, operand1={})",
            number(high),
            number(low)
        ));
    }

    /// Writes instructions that `engine` runs, where more than one could.
    pub fn on_engine(
        &mut self,
        engine: Option<&'static str>,
        write: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let before = std::mem::replace(&mut self.engine, engine);
        write(self)?;
        self.engine = before;
        Ok(())
    }

    /// The argument that names it, if it is chosen.
    pub fn engine_text(&self) -> String {
        let named = self.engine.map(|own| format!(", engine=nisa.{own}_engine"));
        named.unwrap_or_default()
    }

    /// One instruction with two operands.
    fn binary(&mut self, op: &str, into: &str, given: &[Text]) -> Result<()> {
        let [one, other] = given else {
            return fail("an op of two operands with others");
        };
        // One value a row is read by VectorE.
        let is_value = given.iter().any(|own| matches!(own, Text::Value(_)));
        let engine = match is_value {
            true => ", engine=nisa.vector_engine".to_string(),
            false => self.engine_text(),
        };
        self.line(match (one, other) {
            (Text::Tile(one), Text::Tile(other)) => {
                format!("nisa.tensor_tensor(dst={into}, data1={one}, data2={other}, op={op})")
            }
            (Text::Tile(tile), by) => format!(
                "nisa.tensor_scalar(dst={into}, data={tile}, op0={op}, operand0={}{engine})",
                by.text()
            ),
            (by, Text::Tile(tile)) => format!(
                "nisa.tensor_scalar(dst={into}, data={tile}, op0={op}, operand0={}, \
                 reverse0=True{engine})",
                by.text()
            ),
            _ => return fail("an op of numbers alone"),
        });
        Ok(())
    }
}

/// The instructions of a flash attention that no other op has.
impl Kernel<'_> {
    /// The scores out of PSUM with the maximum of each row, or the exponential with its sum.
    fn score(
        &mut self,
        op: &Operation,
        outs: &[ValueId],
        lies: &HashMap<ValueId, ValueId>,
    ) -> Result<()> {
        let sizes = self.module.shape(op.results[0]).to_vec();
        let [rows, columns] = sizes[..] else {
            return fail("scores that are no matrix");
        };
        if rows > PARTITIONS {
            return fail("scores of more than 128 rows");
        }
        let named = op.named_values();
        let text = |name: &str, columns| -> Result<Option<String>> {
            let Some(&(_, value)) = named.iter().find(|own| own.0 == name) else {
                return Ok(None);
            };
            let own = self.access(lies[&self.uncast(value)], &[rows, columns], columns, 1)?;
            own.text(0, None).map(Some)
        };
        let into = self.access(outs[0], &sizes, columns, 1)?.text(0, None)?;
        let reduced = match outs.get(1) {
            Some(&out) => Some(self.access(out, &[rows, 1], 1, 1)?.text(0, None)?),
            None => None,
        };
        let Some(scores) = text("scores", columns)? else {
            return fail("scores that are not there");
        };
        if op.target == targets().exp_sum {
            let Some(bias) = text("bias", 1)? else {
                return fail("an exponential without its bias");
            };
            let sum = reduced.map(|sum| {
                format!(
                    ", reduce_op=nl.add, reduce_res={sum}, \
                     reduce_cmd=nisa.reduce_cmd.reset_reduce"
                )
            });
            let (scale, sum) = (number(op.arg("scale")?), sum.unwrap_or_default());
            self.line(format!(
                "nisa.activation(dst={into}, op=nl.exp, data={scores}, bias={bias}, \
                 scale={scale}{sum})"
            ));
            return Ok(());
        }
        let Some(maximum) = reduced else {
            return fail("scores without their maximum");
        };
        let (start, fill): (i64, f64) = (op.arg("start")?, op.arg("fill")?);
        self.line(match text("bound", 1)? {
            Some(bound) => format!(
                "nisa.range_select(dst={into}, on_true_tile={scores}, \
                 comp_op0=nl.less_equal, comp_op1=nl.less_equal, bound0={bound}, \
                 bound1={bound}, reduce_res={maximum}, reduce_op=nl.maximum, \
                 range_start={start}, on_false_value={})",
                number(fill)
            ),
            None => format!(
                "nisa.tensor_scalar_reduce(dst={into}, data={scores}, op0=nl.multiply, \
                 operand0=1.0, reduce_op=nl.maximum, reduce_res={maximum})"
            ),
        });
        Ok(())
    }

    /// The place of each row, one value in each.
    fn count_rows(&mut self, op: &Operation, out: ValueId) -> Result<()> {
        let (first, step) = (scalar_of(op, "start")?, scalar_of(op, "step")?);
        let tile = self.tile(&self.place(out)?)?;
        if (first, step, tile.row) != (0., 1., 1) {
            return fail("numbers that do not count rows");
        }
        let into = part(&tile, tile.partitions(), &[(1, tile.width())], 0);
        self.line(format!(
            "nisa.iota(dst={into}, pattern=[[{PARTITIONS}, {}]], offset=0, channel_multiplier=1)",
            tile.width()
        ));
        Ok(())
    }

    fn diagonal(&mut self, op: &Operation, out: ValueId) -> Result<()> {
        let tile = self.tile(&self.place(out)?)?;
        let size: i64 = op.arg("size")?;
        self.set_groups(&tile, size, 1, op.arg("value")?);
        Ok(())
    }
}

/// An operand as text.
#[derive(Clone)]
pub enum Text {
    Number(f64),
    Whole(i64),
    /// One value for each row.
    Value(String),
    Tile(String),
    /// A divisor's, in a tile.
    Reciprocal(String),
}

impl Text {
    fn text(&self) -> String {
        match self {
            Self::Number(own) => number(*own),
            Self::Whole(own) => own.to_string(),
            Self::Value(own) | Self::Tile(own) | Self::Reciprocal(own) => own.clone(),
        }
    }
}

/// An argument that is a number of any type.
fn scalar_of(op: &Operation, name: &str) -> Result<f64> {
    match op.arg::<&Arg>(name)? {
        Arg::Float(x) => Ok(*x),
        Arg::Int(n) => Ok(*n as f64),
        Arg::Bool(b) => Ok(f64::from(u8::from(*b))),
        _ => fail(format!("{name} is computed")),
    }
}

/// The nearest number of BF16, of two the even one.
fn to_bfloat16(number: f64) -> f64 {
    const LAST_KEPT: u32 = 1 << 16;
    let bits = (number as f32).to_bits();
    let (kept, rest) = (bits / LAST_KEPT * LAST_KEPT, bits % LAST_KEPT);
    let is_odd = kept & LAST_KEPT != 0;
    let goes_up = rest > LAST_KEPT / 2 || rest == LAST_KEPT / 2 && is_odd;
    f64::from(f32::from_bits(kept + if goes_up { LAST_KEPT } else { 0 }))
}

/// The function of ScalarE that an op is.
fn function_of(op: &Operation) -> Result<Option<&'static str>> {
    Ok(Some(match op.target {
        ops::EXP => "nl.exp",
        ops::LOG => "nl.log",
        ops::SQRT => "nl.sqrt",
        ops::RSQRT => "nl.rsqrt",
        ops::SIGMOID => "nl.sigmoid",
        ops::SILU => "nl.silu",
        ops::GELU => match op.arg::<&str>("approximate")? {
            "tanh" => "nl.gelu_apprx_tanh",
            _ => "nl.gelu",
        },
        ops::TANH => "nl.tanh",
        ops::RELU => "nl.relu",
        ops::SOFTPLUS => "nl.softplus",
        _ => return Ok(None),
    }))
}
