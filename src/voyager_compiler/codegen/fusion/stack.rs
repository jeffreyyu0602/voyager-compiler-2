//! Linears on the same input as one linear with the weights of all (rules 2.4 to 2.7).
//!
//! Their features follow each other, or they come by turns in blocks of one vector if a
//! pointwise op reads all results: `silu(linear(x, a)) * linear(x, b)` becomes
//! `y = linear(x, ab)`, in which `silu` and `mul` read a half of each `y.view(.., 2 * 64)`.
use super::earlier::ahead;
use super::extract::{Stack, Trial, Writer};
use super::groups::WEIGHTS;
use super::shape::{ints, with_shape};
use super::{Check, Refusal};
use crate::codegen::ir::matrix::place;
use crate::codegen::ir::module::{Arg, Module, OpId, Operation, Result, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// The kernel with one linear instead of several, or one whose features are stored in
/// another order (2.6). None if its linears are no stack; an error if they are, but their
/// weights cannot be joined (2.7).
///
/// * `block`: how many features come by turns.
pub fn stack(trial: &Trial, block: i64) -> std::result::Result<Option<Trial>, Refusal> {
    let module = &trial.module;
    let body = &module[module[trial.kernel()].regions[0]].operations;
    let is_matrix_op = |op: &&OpId| module[**op].target.is_matrix();
    let matrix_ops: Vec<OpId> = body.iter().filter(is_matrix_op).copied().collect();
    let Some(&first) = matrix_ops.first() else {
        return Ok(None);
    };
    if !matrix_ops.iter().all(|&op| is_alike(module, first, op)) {
        return Ok(None);
    }
    let parts = parts_of(module, &matrix_ops);
    let stacker = Stacker {
        trial,
        body,
        matrix_ops: &matrix_ops,
    };
    let whole = matrix_ops.iter().map(|&op| Part::whole(module, op));
    let stacked = match come_by_turns(module, body, &parts, block) {
        true => stacker.write(&parts, Some(block))?,
        false if matrix_ops.len() == 1 => None,
        false => stacker.write(&whole.collect::<Vec<_>>(), None)?,
    };
    if stacked.is_none() && matrix_ops.len() > 1 {
        let detail = "a weight of these linears is also stored in another form";
        return Err(Refusal::new(Check::StoredWeight, detail));
    }
    Ok(stacked)
}

/// Has equal matrix ops of a kernel be one (1.10), ahead of `stack`: of two calls of a linear
/// on one value it would make a stack that holds the weight twice.
pub fn make_equal_once(trial: &mut Trial) -> Result<()> {
    let body = trial.module[trial.kernel()].regions[0];
    let module = &mut trial.module;
    let operations = module[body].operations.iter().copied();
    let matrix_ops = operations.filter(|&op| module[op].target.is_matrix());
    let results: Vec<ValueId> = matrix_ops.map(|op| module[op].results[0]).collect();
    let mut are_equal = false;
    for (nth, &result) in results.iter().enumerate() {
        let mut ahead = results[..nth].iter().copied();
        let first = ahead.find(|&first| is_same(module, &Arg::Value(first), &Arg::Value(result)));
        if let Some(first) = first {
            module.replace_all_uses_with(result, first)?;
            are_equal = true;
        }
    }
    if are_equal {
        module.eliminate_dead_code()?;
    }
    Ok(())
}

/// Whether the results of several linears of one kernel, each of which it stores, are
/// stored as one: the features of one linear behind those of the other.
///
/// * `body`: the ops of the kernel, first to last.
pub fn are_stored_as_one(module: &Module, body: &[OpId], linears: &[OpId], block: i64) -> bool {
    let parts: Vec<Part> = linears.iter().map(|&op| Part::whole(module, op)).collect();
    linears.len() > 1
        && linears.iter().all(|&op| is_alike(module, linears[0], op))
        && !come_by_turns(module, body, &parts, block)
}

/// Whether the features of the parts come by turns (2.5).
fn come_by_turns(module: &Module, body: &[OpId], parts: &[Part], block: i64) -> bool {
    let width = parts[0].features.end;
    let equal = parts.iter().all(|part| part.features.len() == width);
    let is_even = parts.len() > 1 && equal && width as i64 % block == 0;
    is_even && meet(module, body, parts)
}

/// What a linear gives, or a slice of it.
struct Part {
    linear: OpId,
    features: Range<usize>,
    value: ValueId,
}

impl Part {
    fn whole(module: &Module, linear: OpId) -> Self {
        let value = module[linear].results[0];
        let features = 0..module.shape(value)[features_of(module, linear)] as usize;
        Self {
            linear,
            features,
            value,
        }
    }
}

/// The dim of a linear's result that its features are.
fn features_of(module: &Module, linear: OpId) -> usize {
    let rank = module.shape(module[linear].results[0]).len();
    let matrix = module.matrix(linear).ok().flatten();
    let dim = matrix.and_then(|matrix| place(&matrix.orders[2], 'n', rank));
    dim.expect("a linear has features")
}

/// The results of some linears; for one that is only read in equal slices, as by a
/// `chunk`, these (2.6).
fn parts_of(module: &Module, linears: &[OpId]) -> Vec<Part> {
    let mut parts = vec![];
    for &linear in linears {
        let whole = Part::whole(module, linear);
        let along = features_of(module, linear);
        let slices = module[whole.value].users.iter().map(|&op| {
            let Ok(Some(Move::Slice { dim, start, step })) = module.move_of(&module[op]) else {
                return None;
            };
            let value = module[op].results[0];
            let end = start + module.shape(value)[dim];
            let features = start as usize..end as usize;
            (dim == along && step == 1).then_some(Part {
                linear,
                features,
                value,
            })
        });
        let slices = slices.collect::<Option<Vec<Part>>>().unwrap_or_default();
        let mut ends: Vec<_> = slices.iter().map(|part| part.features.clone()).collect();
        ends.sort_by_key(|features| features.start);
        let width = ends.first().map_or(0, |features| features.len());
        let is_split = ends
            .iter()
            .enumerate()
            .all(|(nth, features)| *features == (nth * width..(nth + 1) * width));
        match is_split && ends.len() * width == whole.features.len() && width > 0 {
            true => parts.extend(slices),
            false => parts.push(whole),
        }
    }
    parts
}

/// Whether two matrix ops are linears that differ in nothing but what their weights hold
/// (2.4). None that reads an outlier matrix is.
fn is_alike(module: &Module, some: OpId, other: OpId) -> bool {
    let are_linears = [some, other].iter().all(|&op| module.is_linear(op));
    let (some, other) = (&module[some], &module[other]);
    let dtype = |value: ValueId| module[value].typ.dtype();
    let is_one = some.target == other.target
        && are_linears
        && dtype(some.results[0]) == dtype(other.results[0]);
    let schema = some.target.schema();
    is_one
        && schema.arguments.iter().enumerate().all(|(nth, argument)| {
            let name = &*argument.name;
            let given = |op: &Operation| -> Option<Arg> {
                let given = op.args.get(nth).or_else(|| op.kwargs.get(name));
                given.or(argument.default.as_ref()).cloned()
            };
            match (given(some), given(other)) {
                (Some(Arg::Value(some)), Some(Arg::Value(other))) if WEIGHTS.contains(&name) => {
                    let summed = |value| {
                        let shape = module.shape(value);
                        let order = schema.matrix.map_or("n", |own| own.weight.1);
                        place(order, 'k', shape.len()).map(|dim| shape[dim])
                    };
                    dtype(some) == dtype(other) && (name == "bias" || summed(some) == summed(other))
                }
                // One that has no bias is one with zeros.
                (Some(Arg::Value(_)), _) | (_, Some(Arg::Value(_))) if name == "bias" => true,
                (Some(Arg::Value(_)), _) if name.starts_with("A_") => false,
                (Some(some), Some(other)) => is_same(module, &some, &other),
                (None, None) => true,
                _ => false,
            }
        })
}

/// Whether two arguments are the same or made alike of the same.
fn is_same(module: &Module, some: &Arg, other: &Arg) -> bool {
    let (Arg::Value(some_value), Arg::Value(other_value)) = (some, other) else {
        return match (some, other) {
            (Arg::List(some), Arg::List(other)) => {
                let mut pairs = some.iter().zip(other);
                some.len() == other.len() && pairs.all(|(a, b)| is_same(module, a, b))
            }
            _ => some == other,
        };
    };
    if some_value == other_value {
        return true;
    }
    let (Some(a), Some(b)) = (module.maker(*some_value), module.maker(*other_value)) else {
        return false;
    };
    let nth = |op: OpId, value| module[op].results.iter().position(|given| *given == value);
    let (a_args, b_args) = (&module[a].args, &module[b].args);
    let (a_kwargs, b_kwargs) = (&module[a].kwargs, &module[b].kwargs);
    module[a].target == module[b].target
        && !module[a].target.schema().is_random
        && nth(a, *some_value) == nth(b, *other_value)
        && (a_args.len(), a_kwargs.len()) == (b_args.len(), b_kwargs.len())
        && a_args
            .iter()
            .zip(b_args)
            .all(|(a, b)| is_same(module, a, b))
        && a_kwargs.iter().all(|(name, a)| {
            let b = b_kwargs.get(name);
            b.is_some_and(|b| is_same(module, a, b))
        })
}

/// Whether a pointwise op reads all of the parts, also what pointwise ops and moves make
/// of them (2.5).
fn meet(module: &Module, body: &[OpId], parts: &[Part]) -> bool {
    let mut reached: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    for (nth, part) in parts.iter().enumerate() {
        reached.insert(part.value, HashSet::from([nth]));
    }
    body.iter().any(|&op| {
        let read = module[op].all_input_values().into_iter();
        let read: HashSet<usize> = read
            .filter_map(|value| reached.get(&value))
            .flatten()
            .copied()
            .collect();
        let moves = matches!(module.move_of(&module[op]), Ok(Some(_)));
        let passes = moves || module.is_pointwise(op);
        let is_part = |value: &ValueId| parts.iter().any(|part| part.value == *value);
        for &value in module[op]
            .results
            .iter()
            .filter(|value| passes && !is_part(value))
        {
            reached.insert(value, read.clone());
        }
        module.is_pointwise(op) && read.len() == parts.len()
    })
}

struct Stacker<'a> {
    trial: &'a Trial,
    body: &'a [OpId],
    matrix_ops: &'a [OpId],
}

impl<'a> Stacker<'a> {
    fn module(&self) -> &'a Module {
        &self.trial.module
    }

    /// The kernel with one linear that gives all parts: one behind the other, or by turns
    /// `block` features of each. None if the weights cannot be joined so (2.7).
    fn write(&self, parts: &[Part], block: Option<i64>) -> Result<Option<Trial>> {
        let module = self.module();
        let mut joined = vec![];
        for name in WEIGHTS {
            match self.join(name, parts, block) {
                Some(join) => joined.extend(join.map(|join| (name, join))),
                None => return Ok(None),
            }
        }
        let needed = self.needed(parts);
        let function = module[module[module.body].operations[0]].regions[0];
        let mut inputs = module[function].arguments.clone();
        inputs.retain(|input| {
            let read_later = |(_, join): &(&str, Join)| join.reads(*input);
            let users = &module[*input].users;
            users.iter().any(|op| needed.contains(op)) || joined.iter().any(read_later)
        });
        let mut writer = Writer::new(module, &inputs);
        for &op in &self.body[..self.body.len() - 1] {
            if op == self.matrix_ops[0] {
                let mut operands = vec![];
                for (name, join) in &joined {
                    operands.push((*name, join.write(&mut writer, block)?));
                }
                self.write_linear(&mut writer, parts, block, operands)?;
            } else if needed.contains(&op) && !self.matrix_ops.contains(&op) {
                writer.copy(op)?;
            }
        }
        let end = *self.body.last().expect("a kernel gives something");
        let given = module[end].named_values().into_iter();
        let given: Vec<ValueId> = given.map(|(_, value)| value).collect();
        let is_part = |value: &ValueId| parts.iter().any(|part| part.value == *value);
        let stored_as_one = block.is_none() && parts.iter().all(|part| given.contains(&part.value));
        let mut stored: Vec<ValueId> = vec![];
        if stored_as_one {
            // The parts are read in it (1.15).
            let first = writer.to.maker(writer.stands[&parts[0].value]);
            let slice = first.expect("a part is a slice");
            stored.push(writer.to[slice].all_input_values()[0]);
        }
        let mut kept = vec![None; stored.len()];
        for (nth, value) in given.iter().enumerate() {
            if !(stored_as_one && is_part(value)) {
                stored.push(writer.stands[value]);
                kept.push(Some(nth));
            }
        }
        let mut results = writer.end_kernel(stored)?.into_iter();
        let mut read = HashMap::new();
        if stored_as_one {
            let whole = results.next().expect("it is stored first");
            writer.like.insert(whole, parts[0].value);
            read = self.slices(&mut writer, parts, whole)?;
        }
        let mut returned = vec![];
        for value in given {
            let value = match read.get(&value) {
                Some(&slice) => slice,
                None => {
                    let result = results.next().expect("the others are stored");
                    writer.like.insert(result, value);
                    result
                }
            };
            returned.push(value);
        }
        let mut trial = writer.finish(returned, &self.trial.dtypes, &self.trial.made_for)?;
        let mut linears: Vec<OpId> = parts.iter().map(|part| part.linear).collect();
        linears.dedup();
        let linears = linears.into_iter().filter_map(|op| {
            let result = module[op].results[0];
            self.trial.made_for.get(&module[result].name).cloned()
        });
        trial.stack = Some(Stack {
            linears: linears.collect(),
            block,
            results: kept,
        });
        Ok(Some(trial))
    }

    /// The parts of a value that has them one behind the other, by their old value.
    fn slices(
        &self,
        writer: &mut Writer,
        parts: &[Part],
        whole: ValueId,
    ) -> Result<HashMap<ValueId, ValueId>> {
        let dim = features_of(self.module(), self.matrix_ops[0]);
        let mut slices = HashMap::new();
        let mut start = 0;
        for part in parts {
            let mut shape = writer.to.shape(whole).to_vec();
            shape[dim] = part.features.len() as i64;
            let bounds = [dim as i64, start, start + shape[dim], 1].map(Arg::Int);
            start += shape[dim];
            let args = [&[Arg::Value(whole)][..], &bounds].concat();
            slices.insert(part.value, writer.moved(ops::SLICE, args, shape)?);
        }
        Ok(slices)
    }

    /// The ops that make what the kernel gives, but for the linears, their weights and
    /// the slices that are parts.
    fn needed(&self, parts: &[Part]) -> HashSet<OpId> {
        let module = self.module();
        let mut needed = HashSet::new();
        let end = self.body.last().expect("a kernel gives something");
        let mut open = module[*end].all_input_values();
        while let Some(value) = open.pop() {
            let maker = module.maker(value).filter(|op| self.body.contains(op));
            let Some(op) = maker else {
                continue;
            };
            if self.matrix_ops.contains(&op) || parts.iter().any(|part| part.value == value) {
                let first = module[self.matrix_ops[0]].named_values().into_iter();
                let read = first.filter(|(name, _)| !WEIGHTS.contains(name));
                let read: Vec<ValueId> = read.map(|(_, value)| value).collect();
                if needed.insert(self.matrix_ops[0]) {
                    open.extend(read);
                }
            } else if needed.insert(op) {
                open.extend(module[op].all_input_values());
            }
        }
        needed
    }

    fn write_linear(
        &self,
        writer: &mut Writer,
        parts: &[Part],
        block: Option<i64>,
        operands: Vec<(&str, ValueId)>,
    ) -> Result<()> {
        let module = self.module();
        let linear = &module[self.matrix_ops[0]];
        let result = linear.results[0];
        let stands = |value| match writer.stands.get(&value) {
            Some(&value) => Arg::Value(value),
            None => Arg::None,
        };
        let mut args: Vec<Arg> = linear.args.iter().map(|arg| arg.with(&stands)).collect();
        let kwargs = linear.kwargs.iter();
        let kwargs = kwargs.map(|(name, arg)| (name.clone(), arg.with(&stands)));
        let mut kwargs: IndexMap<String, Arg> = kwargs.collect();
        for (name, value) in operands {
            let place = linear.target.schema().position(name);
            match place.and_then(|nth| args.get_mut(nth)) {
                Some(given) => *given = Arg::Value(value),
                None => drop(kwargs.insert(name.into(), Arg::Value(value))),
            }
        }
        let widths = parts.iter().map(|part| part.features.len() as i64);
        let total: i64 = widths.sum();
        let mut shape = module.shape(result).to_vec();
        let dim = features_of(module, self.matrix_ops[0]);
        shape[dim] = total;
        let typ = with_shape(&module[result].typ, shape.clone());
        let made = writer.create(linear.target, args, kwargs, vec![typ])?[0];
        writer.like.insert(made, result);

        let Some(block) = block else {
            let slices = self.slices(writer, parts, made)?;
            writer.stands.extend(slices);
            return Ok(());
        };
        let turn = block * parts.len() as i64;
        shape.splice(dim..=dim, [total / turn, turn]);
        let args = vec![Arg::Value(made), ints(&shape)];
        let seen = writer.moved(ops::RESHAPE, args, shape.clone())?;
        shape[dim + 1] = block;
        for (part, start) in parts.iter().zip((0..).step_by(block as usize)) {
            let bounds = [dim as i64 + 1, start, start + block, 1].map(Arg::Int);
            let args = [&[Arg::Value(seen)][..], &bounds].concat();
            let slice = writer.moved(ops::SLICE, args, shape.clone())?;
            let own = module.shape(part.value).to_vec();
            let args = vec![Arg::Value(slice), ints(&own)];
            let value = writer.moved(ops::RESHAPE, args, own)?;
            writer.stands.insert(part.value, value);
        }
        Ok(())
    }

    /// How an operand of the linears is joined: None inside if no linear has it, None if
    /// it cannot be.
    fn join(&self, name: &str, parts: &[Part], block: Option<i64>) -> Option<Option<Join>> {
        let module = self.module();
        let operand = |part: &Part| {
            let named = module[part.linear].named_values().into_iter();
            named
                .filter(|&(given, _)| given == name)
                .map(|(_, value)| value)
                .next()
        };
        let mut pieces = vec![];
        for part in parts {
            let Some(mut value) = operand(part) else {
                pieces.push(None);
                continue;
            };
            let own = module[part.linear].target.schema().matrix;
            let order = own
                .filter(|_| name != "bias")
                .map_or("n", |own| own.weight.1);
            let features = place(order, 'n', module.shape(value).len());
            let (mut dim, mut orders) = (features.expect("a linear has features"), vec![]);
            while let Some(op) = module.maker(value) {
                let Ok(Some(Move::Permute(order))) = module.move_of(&module[op]) else {
                    break;
                };
                dim = order[dim];
                orders.insert(0, order.iter().map(|&dim| dim as i64).collect());
                value = module[op].all_input_values()[0];
            }
            let is_whole = Part::whole(module, part.linear).features == part.features;
            let mut slice = (!is_whole).then(|| part.features.clone());
            let piece = slice
                .as_ref()
                .map(|part| piece_of(module, value, dim, part));
            if let Some(piece) = piece.flatten() {
                (value, slice) = (piece, None);
            }
            let window = window_of(module, value);
            if window.is_none() && module.maker(value).is_some() {
                return None;
            }
            pieces.push(Some(Piece {
                source: window.as_ref().map_or(value, |window| window.joined),
                dim,
                orders,
                slice,
                window,
            }));
        }
        let Some(first) = pieces.iter().flatten().next() else {
            return Some(None);
        };
        let form = |piece: &Piece| (piece.dim, piece.orders.clone());
        let widths = parts.iter().map(|part| part.features.len() as i64);
        let widths: Vec<i64> = widths.collect();
        if pieces.iter().flatten().any(|piece| piece.window.is_some()) {
            let alike = pieces
                .iter()
                .flatten()
                .all(|piece| form(piece) == form(first));
            let is_stored = alike && are_all_of_one(module, &pieces, &widths, block);
            return is_stored.then_some(Some(Join {
                pieces,
                kind: Kind::Stored,
                widths,
            }));
        }
        let weights = &self.trial.weights;
        let own = |piece: &Piece| weights.get(&module[piece.source].name).copied();
        let is_own = own(first) == Some(true);
        // Those that are written are joined at run time, but no other can be joined with a
        // constant, nor one that is not there.
        let alike = pieces.iter().flatten().all(|piece| {
            let kind = own(piece);
            form(piece) == form(first) && kind != Some(false) && kind == own(first)
        });
        let complete = is_own || pieces.iter().all(Option::is_some);
        (alike && complete).then_some(Some(Join {
            pieces,
            kind: if is_own { Kind::Own } else { Kind::AtRunTime },
            widths,
        }))
    }
}

/// The piece of a cat along `dim` that has just these features of it.
fn piece_of(
    module: &Module,
    value: ValueId,
    dim: usize,
    features: &Range<usize>,
) -> Option<ValueId> {
    let cat = &module[module.maker(value)?];
    let along: i64 = cat.arg("dim").ok()?;
    let is_joined = cat.target == ops::CAT && along as usize == dim;
    let pieces: Vec<ValueId> = cat.arg("tensors").ok().filter(|_| is_joined)?;
    let mut start = 0;
    pieces.into_iter().find(|&piece| {
        let own = start..start + module.shape(piece)[dim] as usize;
        start = own.end;
        own == *features
    })
}

/// The part of a larger constant that a value is, if an earlier program stores it joined
/// (`earlier`).
struct Window {
    joined: ValueId,
    /// The joined dim, and the elements of one turn of all pieces if they come by turns.
    dim: usize,
    turn: Option<i64>,
    /// Its elements along that dim, or in each turn.
    features: Range<i64>,
}

fn window_of(module: &Module, value: ValueId) -> Option<Window> {
    let slice = ahead(module, value, ops::RESHAPE);
    let maker = module.maker(slice)?;
    let Ok(Some(Move::Slice {
        dim,
        start,
        step: 1,
    })) = module.move_of(&module[maker])
    else {
        return None;
    };
    let source = module[maker].all_input_values()[0];
    let joined = ahead(module, source, ops::RESHAPE);
    let is_by_turns = joined != source;
    Some(Window {
        joined,
        // The turns are a dim of their own ahead of it.
        dim: dim.checked_sub(usize::from(is_by_turns))?,
        turn: is_by_turns.then(|| module.shape(source)[dim]),
        features: start..start + module.shape(slice)[dim],
    })
}

/// One operand of all linears.
struct Join {
    /// By part, None for a bias that is not there.
    pieces: Vec<Option<Piece>>,
    kind: Kind,
    /// The features of each part.
    widths: Vec<i64>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Constants that are stored joined.
    Own,
    /// Constants that an earlier program stores joined, just so.
    Stored,
    /// What is written: its load joins it.
    AtRunTime,
}

/// Whether some pieces are the windows of one constant, all of it and in its order.
fn are_all_of_one(
    module: &Module,
    pieces: &[Option<Piece>],
    widths: &[i64],
    block: Option<i64>,
) -> bool {
    let turn = block.map(|block| block * pieces.len() as i64);
    let mut place = 0;
    let mut in_order = pieces.iter().zip(widths).map(|(piece, &width)| {
        let length = block.unwrap_or(width);
        let features = place..place + length;
        place += length;
        piece.as_ref().is_some_and(|piece| {
            let window = piece.window.as_ref();
            piece.slice.is_none()
                && window.is_some_and(|window| {
                    (window.dim, window.turn) == (piece.dim, turn) && window.features == features
                })
        })
    });
    let first = pieces[0].as_ref().map(|piece| (piece.source, piece.dim));
    in_order.all(|is_next| is_next)
        && pieces
            .iter()
            .flatten()
            .all(|piece| Some(piece.source) == first.map(|(own, _)| own))
        && first.is_some_and(|(own, dim)| turn.is_some() || module.shape(own)[dim] == place)
}

/// What one part has of it: `features` of an input, and the orders it is permuted by on
/// the way to the linear.
struct Piece {
    source: ValueId,
    dim: usize,
    orders: Vec<Vec<i64>>,
    slice: Option<Range<usize>>,
    /// Where it lies in `source`, if that is stored joined.
    window: Option<Window>,
}

impl Join {
    fn reads(&self, input: ValueId) -> bool {
        let mut pieces = self.pieces.iter().flatten();
        pieces.any(|piece| piece.source == input)
    }

    fn write(&self, writer: &mut Writer, block: Option<i64>) -> Result<ValueId> {
        let first = self.pieces.iter().flatten().next().expect("one has it");
        // A constant is stored joined, others are loaded so.
        writer.stand_ahead(self.kind == Kind::Own);
        let mut value = match self.kind {
            Kind::Stored => writer.stands[&first.source],
            Kind::Own | Kind::AtRunTime => self.write_cat(writer, first, block)?,
        };
        writer.stand_ahead(false);
        for order in &first.orders {
            let shape = writer.to.shape(value);
            let shape = order.iter().map(|&dim| shape[dim as usize]).collect();
            let args = vec![Arg::Value(value), ints(order)];
            value = writer.moved(ops::PERMUTE, args, shape)?;
        }
        Ok(value)
    }

    /// The pieces as one value, which lies as `first`.
    fn write_cat(&self, writer: &mut Writer, first: &Piece, block: Option<i64>) -> Result<ValueId> {
        let (source, dim) = (writer.stands[&first.source], first.dim);
        let mut whole = writer.to.shape(source).to_vec();
        let mut pieces = vec![];
        for (piece, &width) in self.pieces.iter().zip(&self.widths) {
            whole[dim] = width;
            let mut value = match piece {
                Some(piece) => writer.stands[&piece.source],
                None => writer.zeros(source, whole.clone())?,
            };
            if let Some(Range { start, .. }) = piece.as_ref().and_then(|piece| piece.slice.clone())
            {
                let start = start as i64;
                let bounds = [dim as i64, start, start + width, 1].map(Arg::Int);
                let args = [&[Arg::Value(value)][..], &bounds].concat();
                value = writer.moved(ops::SLICE, args, whole.clone())?;
            }
            if let Some(block) = block {
                let mut shape = whole.clone();
                shape.splice(dim..=dim, [width / block, block]);
                let args = vec![Arg::Value(value), ints(&shape)];
                value = writer.moved(ops::RESHAPE, args, shape)?;
            }
            pieces.push(value);
        }
        let along = dim + usize::from(block.is_some());
        let mut shape = writer.to.shape(pieces[0]).to_vec();
        shape[along] = pieces
            .iter()
            .map(|&value| writer.to.shape(value)[along])
            .sum();
        let pieces = Arg::List(pieces.into_iter().map(Arg::Value).collect());
        let mut value = writer.moved(ops::CAT, vec![pieces, Arg::Int(along as i64)], shape)?;
        if block.is_some() {
            whole[dim] = self.widths.iter().sum();
            let args = vec![Arg::Value(value), ints(&whole)];
            value = writer.moved(ops::RESHAPE, args, whole)?;
        }
        Ok(value)
    }
}
