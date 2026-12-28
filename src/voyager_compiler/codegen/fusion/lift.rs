//! Takes the slices and pads inside a kernel to its inputs, where loads do them
//! (rules 2.9 and 6.3). `shape` does the same for permutes.
//!
//! One passes an op only if nothing else reads what the op gives, and only if it gets
//! all the way: past a slice only the rows that are read are computed.
//!
//! Example: `pad(silu(x), (0, 64)) * y` becomes `silu(pad(x, (0, 64))) * y`.
use super::extract::{kernel_of, Trial};
use super::shape::{ints, with_shape};
use super::Refusal;
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{Arg, Module, OpId, RegionId, Result, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;
use indexmap::IndexMap;
use std::collections::HashMap;

/// The ops that give 0 for 0, whatever constants they have beside.
const KEEP_ZERO: [Target; 16] = [
    ops::CAST,
    ops::QUANTIZE,
    ops::DEQUANTIZE,
    ops::MUL,
    ops::MUL_SCALAR,
    ops::DIV,
    ops::DIV_SCALAR,
    ops::NEG,
    ops::ABS,
    ops::SQRT,
    ops::RELU,
    ops::LEAKY_RELU,
    ops::GELU,
    ops::SILU,
    ops::TANH,
    ops::HARDSWISH,
];

///
/// * `copies`: whether one also passes an op that others read, which then is computed
///   again for it (2.9).
pub fn lift(trial: &mut Trial, copies: bool) -> std::result::Result<(), Refusal> {
    let body = trial.module[kernel_of(&trial.module)].regions[0];
    let mut lifter = Lifter {
        module: &mut trial.module,
        dtypes: &mut trial.dtypes,
        made_for: &mut trial.made_for,
        body,
        copies,
    };
    while let Some((op, along)) = lifter.next()? {
        lifter.pass(op, &along)?;
    }
    Ok(())
}

/// A slice or a pad along one dim.
#[derive(Clone)]
struct Along {
    what: Move,
    dim: usize,
    /// The elements of the dim behind it, and the arguments behind the operand; those
    /// of a pad are the elements ahead of the others and behind them.
    length: i64,
    args: Vec<Arg>,
}

struct Lifter<'a> {
    module: &'a mut Module,
    dtypes: &'a mut Dtypes,
    made_for: &'a mut HashMap<String, String>,
    /// The kernel's.
    body: RegionId,
    copies: bool,
}

impl Lifter<'_> {
    /// A slice or pad that can go to the inputs.
    fn next(&self) -> Result<Option<(OpId, Along)>> {
        for &op in &self.module[self.body].operations {
            let Some(along) = self.along(op)? else {
                continue;
            };
            let source = self.module[op].all_input_values()[0];
            if self
                .maker(source)
                .is_some_and(|maker| !self.is_loaded(maker))
                && self.rises(source, &along)?
            {
                return Ok(Some((op, along)));
            }
        }
        Ok(None)
    }

    fn along(&self, op: OpId) -> Result<Option<Along>> {
        let module = &*self.module;
        let operation = &module[op];
        let Some(what) = module.move_of(operation)? else {
            return Ok(None);
        };
        let shape = |value| module.shape(value);
        let result = shape(operation.results[0]);
        Ok(match what {
            Move::Slice { dim, start, step } => Some(Along {
                what,
                dim,
                length: result[dim],
                args: [start, start + result[dim] * step, step]
                    .map(Arg::Int)
                    .to_vec(),
            }),
            Move::Pad { ref before, .. } => {
                let from = shape(operation.all_input_values()[0]);
                let mut padded = (0..from.len()).filter(|&dim| from[dim] != result[dim]);
                let (Some(dim), None) = (padded.next(), padded.next()) else {
                    return Ok(None);
                };
                let behind = result[dim] - from[dim] - before[dim];
                Some(Along {
                    dim,
                    length: result[dim],
                    args: [before[dim], behind].map(Arg::Int).to_vec(),
                    what,
                })
            }
            _ => None,
        })
    }

    /// The op of the kernel that makes a value.
    fn maker(&self, value: ValueId) -> Option<OpId> {
        self.module
            .maker(value)
            .filter(|&op| self.module[op].parent == self.body)
    }

    /// Whether an op moves what comes from an input.
    fn is_loaded(&self, op: OpId) -> bool {
        let operation = &self.module[op];
        let moves =
            operation.target == ops::CAT || matches!(self.module.move_of(operation), Ok(Some(_)));
        let mut read = operation.all_input_values().into_iter();
        moves && read.all(|value| self.maker(value).is_none_or(|op| self.is_loaded(op)))
    }

    /// Whether a move of `value` gets to the inputs.
    fn rises(&self, value: ValueId, along: &Along) -> Result<bool> {
        let Some(op) = self.maker(value).filter(|&op| !self.is_loaded(op)) else {
            return Ok(true);
        };
        if self.module[value].users.len() > 1 && !self.copies {
            return Ok(false);
        }
        let Some(operands) = self.behind(op, along)? else {
            return Ok(false);
        };
        for (operand, along) in operands {
            if !self.rises(operand, &along)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The operands of `op` to move, and how, so that what it gives is moved. None if
    /// it does not let the move pass.
    fn behind(&self, op: OpId, along: &Along) -> Result<Option<Vec<(ValueId, Along)>>> {
        let module = &*self.module;
        let operation = &module[op];
        let (result, dim) = (module.shape(operation.results[0]), along.dim);
        let at = |dim| Along {
            dim,
            ..along.clone()
        };
        if let Some(what) = module.move_of(operation)? {
            let source = operation.all_input_values()[0];
            let shape = module.shape(source);
            let place = match what {
                Move::Permute(order) => Some(order[dim]),
                // The same dim, with as many elements behind it.
                Move::View => {
                    let inside: i64 = result[dim + 1..].iter().product();
                    let is_same = |&dim_there: &usize| {
                        shape[dim_there] == result[dim]
                            && shape[dim_there + 1..].iter().product::<i64>() == inside
                    };
                    (0..shape.len()).find(is_same)
                }
                Move::Expand => {
                    let there = (dim + shape.len()).checked_sub(result.len());
                    there.filter(|&there| shape[there] == result[dim])
                }
                _ => None,
            };
            return Ok(place.map(|dim| vec![(source, at(dim))]));
        }
        if !module.is_pointwise(op) || !self.is_simple(op) {
            return Ok(None);
        }
        let mut moved = vec![];
        for value in operation.all_input_values() {
            let shape = module.shape(value);
            let there = (dim + shape.len()).checked_sub(result.len());
            let there = there.filter(|&there| shape[there] != 1);
            if let (Some(there), false) = (there, operation.is_table(value)) {
                moved.push((value, at(there)));
            }
        }
        let passes = match along.what {
            Move::Pad { fill, .. } => fill == 0. && moved.len() == 1 && self.keeps_zero(op)?,
            _ => true,
        };
        Ok(passes.then_some(moved))
    }

    /// Whether an op is no quantize or dequantize with several scales or with random
    /// rounding.
    fn is_simple(&self, op: OpId) -> bool {
        let operation = &self.module[op];
        let has_seed = matches!(operation.arg::<Option<ValueId>>("seed"), Ok(Some(_)));
        let scales = operation.arg::<ValueId>("scale");
        let one_scale = scales.map_or(true, |scale| {
            self.module.shape(scale).iter().product::<i64>() == 1
        });
        !has_seed && one_scale
    }

    fn keeps_zero(&self, op: OpId) -> Result<bool> {
        let operation = &self.module[op];
        // A zero point, or codes, which 0 is one of like any other.
        let shifts = ["zero_point", "output_code"]
            .iter()
            .any(|name| matches!(operation.arg::<Option<ValueId>>(name), Ok(Some(_))));
        let constant = |value: &ValueId| self.module.is_constant(op, *value);
        let varying = operation
            .all_input_values()
            .iter()
            .filter(|value| !constant(value))
            .count();
        let divides =
            operation.target == ops::DIV && self.module.is_constant(op, operation.arg("self")?);
        Ok(KEEP_ZERO.contains(&operation.target) && !shifts && !divides && varying == 1)
    }

    /// Has the move `op` go ahead of the one op it reads.
    fn pass(&mut self, op: OpId, along: &Along) -> Result<()> {
        let (source, given) = (
            self.module[op].all_input_values()[0],
            self.module[op].results[0],
        );
        let passed = self.maker(source).expect("it does not come from outside");
        let operands = self.behind(passed, along)?.expect("it was asked before");
        let typ = self.module[given].typ.clone();
        let outer = self.module.inserting_before(op);
        let mut stands: IndexMap<ValueId, ValueId> = IndexMap::new();
        for (value, along) in operands {
            stands.insert(value, self.create_move(value, &along)?);
        }
        let old = self.module[passed].clone();
        let new = |value: ValueId| Arg::Value(*stands.get(&value).unwrap_or(&value));
        let mut args: Vec<Arg> = old.args.iter().map(|arg| arg.with(&new)).collect();
        let kwargs = old
            .kwargs
            .iter()
            .map(|(name, arg)| (name.clone(), arg.with(&new)));
        if let ops::RESHAPE | ops::VIEW | ops::EXPAND = old.target {
            args[1] = ints(typ.shape());
        }
        let types = vec![typ];
        let made = self.module.create_node(
            old.target,
            args,
            kwargs.collect(),
            vec![],
            types,
            &old.name,
        )?;
        let made = self.module[made].results[0];
        self.note_dtype(given, made);
        if let Some(name) = self.made_for.get(&self.module[source].name).cloned() {
            let own = self.module[made].name.clone();
            self.made_for.insert(own, name);
        }
        self.module.replace_all_uses_with(given, made)?;
        self.module.erase_node(op)?;
        if self.module[source].users.is_empty() {
            self.module.erase_node(passed)?;
        }
        self.module.inserting_at(outer);
        Ok(())
    }

    fn create_move(&mut self, value: ValueId, along: &Along) -> Result<ValueId> {
        let typ = &self.module[value].typ;
        let mut shape = typ.shape().to_vec();
        let rank = shape.len();
        shape[along.dim] = along.length;
        let types = vec![with_shape(typ, shape)];
        let mut args = vec![Arg::Value(value)];
        let target = match along.what {
            Move::Pad { fill, .. } => {
                let mut pads = vec![Arg::Int(0); 2 * rank];
                let last_first = 2 * (rank - 1 - along.dim);
                pads[last_first..last_first + 2].clone_from_slice(&along.args);
                args.extend([Arg::List(pads), Arg::Float(fill)]);
                ops::PAD
            }
            _ => {
                args.push(Arg::Int(along.dim as i64));
                args.extend(along.args.iter().cloned());
                ops::SLICE
            }
        };
        let none = IndexMap::new();
        let made = self
            .module
            .create_node(target, args, none, vec![], types, target.symbol())?;
        let made = self.module[made].results[0];
        self.note_dtype(value, made);
        Ok(made)
    }

    /// Notes that `new` is held in the dtype of `old`.
    fn note_dtype(&mut self, old: ValueId, new: ValueId) {
        if let Some(dtype) = self.dtypes.get(&self.module[old].name).cloned() {
            self.dtypes.insert(self.module[new].name.clone(), dtype);
        }
    }
}
