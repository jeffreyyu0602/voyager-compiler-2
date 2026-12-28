//! Gives all ops of a kernel one loop shape (rules 6.1 and 7).
//!
//! `relations` tells which dims of its values are the same and `loops` puts them in
//! the order of the value that sets the loop. Here each op is made anew over these
//! loops. The views and permutes between two ops are gone then: an input that lies
//! otherwise is permuted by its load, a result by its store, and views stand outside
//! the kernel. An op that does not work along whole loops keeps its shape, between
//! two reshapes. Equal ops are made once (1.10).
//!
//! Example: `relu(x).t() + y`, `y [64, 256]`, becomes `relu(x.t()) + y`.
use super::extract::{create_function, create_ours, kernel_of, Trial};
use super::loops::Loops;
use super::relations::{Relations, BLOCK_QUANTIZES, NORMS};
use super::Refusal;
use crate::codegen::axes::Dims;
use crate::codegen::backend::Backend;
use crate::codegen::ir::module::{Arg, Module, OpId, RegionId, Type, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

type Result<T> = std::result::Result<T, Refusal>;
/// The arguments an op is given anew, by name.
type Told = Vec<(&'static str, Arg)>;

pub fn shape(trial: &Trial, backend: &dyn Backend) -> Result<Trial> {
    let module = &trial.module;
    let kernel_body = module[kernel_of(module)].regions[0];
    let relations = Relations::read(module, kernel_body)?;
    let loops = relations.loops()?;

    let function = module[module[module.body].operations[0]].regions[0];
    let arguments = &module[function].arguments;
    let types = arguments
        .iter()
        .map(|&value| ("input", module[value].typ.clone()));
    let mut to = Module::default();
    let outside = to.create_region(types.collect());
    let body = to.create_region(vec![]);
    let inputs = arguments.iter().copied().zip(to[outside].arguments.clone());
    let region = &module[kernel_body].operations;
    let mut writer = Writer {
        backend,
        from: trial,
        relations,
        loops,
        whole: repeated_by_loads(module, region)?,
        as_they_were: inputs.collect(),
        to: Trial {
            module: to,
            stack: trial.stack.clone(),
            ..Default::default()
        },
        outside,
        body,
        made: HashMap::new(),
        held: HashMap::new(),
    };
    for old in arguments {
        writer.note_dtype(*old, writer.as_they_were[old]);
        writer.note_made_for(*old, writer.as_they_were[old]);
    }
    let beside = &module[function].operations;
    let own = beside.iter().position(|&op| op == kernel_of(module));
    let (ahead, behind) = beside.split_at(own.expect("the function has the kernel"));
    for &op in ahead {
        let made = writer.copy_beside(op, &writer.as_they_were.clone())?;
        let results = module[op].results.iter().copied();
        writer.as_they_were.extend(results.zip(made));
    }
    let (&end, ops) = region.split_last().expect("a kernel gives something");
    for &op in ops {
        writer.write(op)?;
    }
    writer.finish(end, &behind[1..])?;
    // What others took the place of.
    writer.to.module.eliminate_dead_code()?;
    Ok(writer.to)
}

/// The values that a kernel stores, and on the way to its inputs those that pointwise ops
/// and moves make them of: of several operands the largest, the first of equal ones.
fn repeated_by_loads(module: &Module, region: &[OpId]) -> Result<HashSet<ValueId>> {
    let Some((&end, ops)) = region.split_last() else {
        return Ok(HashSet::new());
    };
    let mut whole: HashSet<ValueId> = module[end].all_input_values().into_iter().collect();
    for &op in ops.iter().rev() {
        let mut results = module[op].results.iter();
        let passes = module.is_pointwise(op) || module.move_of(&module[op])?.is_some();
        if !passes || !results.any(|value| whole.contains(value)) {
            continue;
        }
        let operands = module[op].all_input_values().into_iter();
        let operands = operands.filter(|&value| !module.is_constant(op, value));
        let elements = |value: &ValueId| module.shape(*value).iter().product::<i64>();
        whole.extend(operands.rev().max_by_key(elements));
    }
    Ok(whole)
}

/// A value over the loops has a dim for each of them. One that is repeated can have one
/// element there: the ops that read it repeat it.
struct Writer<'a> {
    backend: &'a dyn Backend,
    from: &'a Trial,
    relations: Relations<'a>,
    loops: Loops,
    /// The values that are made with every element: no store repeats one, so the loads do.
    whole: HashSet<ValueId>,
    to: Trial,
    /// The body of the new function, and that of its kernel.
    outside: RegionId,
    body: RegionId,
    /// By input, and by what only moves make of the inputs, the same in the new
    /// function.
    as_they_were: HashMap<ValueId, ValueId>,
    /// The results of the ops made so far, by what they are told.
    made: HashMap<String, Vec<ValueId>>,
    /// By value that the ops make, the one over the loops.
    held: HashMap<ValueId, ValueId>,
}

/// The ops.
impl<'a> Writer<'a> {
    fn write(&mut self, op: OpId) -> Result<()> {
        let from: &'a Module = &self.from.module;
        let operation = &from[op];
        let result = operation.results[0];
        match from.move_of(operation)? {
            Some(Move::View) if !self.nests(op) => return self.keep(op),
            Some(Move::View | Move::Permute(_) | Move::Expand) if self.follows_loops(op) => {
                let source = self.over_loops(op, 0)?;
                self.held.insert(result, source);
                return Ok(());
            }
            // One element, repeated.
            Some(Move::Expand) if self.relations.operands[&op][0].concat().is_empty() => {
                let one_each = vec![1; self.shape(result, &self.relations.made[&result]).len()];
                let source = self.over_loops(op, 0)?;
                let source = self.reshaped(result, source, one_each)?;
                self.held.insert(result, source);
                return Ok(());
            }
            _ => {}
        }
        if !self.follows_loops(op) {
            return self.keep(op);
        }
        let target = operation.target;
        if from.is_pointwise(op) {
            self.write_pointwise(op)
        } else if from.fold_of(op)?.is_some() {
            self.write_fold(op)
        } else if [ops::SLICE, ops::PAD, ops::CAT].contains(&target)
            || NORMS.contains(&target)
            || target != ops::QUANTIZE_MX_OUTLIER && BLOCK_QUANTIZES.contains(&target)
        {
            self.write_along(op)
        } else {
            self.keep(op)
        }
    }

    /// Whether what an op works on lies along loops, and so do the others of its values
    /// that have more than one element.
    fn follows_loops(&self, op: OpId) -> bool {
        let first = self.relations.operands[&op].first();
        let mut values = self.relations.values_of(op).into_iter();
        first.is_some_and(|dims| self.loops.shape(dims).is_some())
            && values.all(|(dims, _)| dims.concat().is_empty() || self.loops.shape(dims).is_some())
    }

    /// Whether the dims of what a view gives nest with those it is taken of.
    fn nests(&self, op: OpId) -> bool {
        let axes = |dims: &Dims| self.relations.factors.axes(&dims.concat());
        let made = &self.relations.made[&self.from.module[op].results[0]];
        axes(&self.relations.operands[&op][0]) == axes(made)
    }

    fn write_pointwise(&mut self, op: OpId) -> Result<()> {
        let from: &'a Module = &self.from.module;
        let operation = &from[op];
        if let Ok(Some(_)) = operation.arg::<Option<ValueId>>("seed") {
            // A random number belongs to a place in the shape that the op has.
            return self.keep(op);
        }
        let told = match self.relations.dims_told(op)?[..] {
            [] => vec![],
            [dim] => match self.blocks_along(op, dim)? {
                Some(nth) => vec![("axes", places(&[nth]))],
                None => return self.keep(op),
            },
            _ => return self.keep(op),
        };
        let result = operation.results[0];
        let rank = self.shape(result, &self.relations.made[&result]).len();
        let mut shape = vec![1; rank];
        let mut stands = HashMap::new();
        for (nth, (_, value)) in operation.named_values().into_iter().enumerate() {
            if from.is_constant(op, value) {
                stands.insert(value, self.constant(op, nth, rank)?);
                continue;
            }
            let new = match self.whole.contains(&result) && self.whole.contains(&value) {
                true => self.whole(op, nth)?,
                false => self.over_loops(op, nth)?,
            };
            let sizes = shape.iter_mut().zip(self.to.module.shape(new));
            sizes.for_each(|(all, own)| *all = (*all).max(*own));
            stands.insert(value, new);
        }
        let types = vec![with_shape(&from[result].typ, shape)];
        let made = self.create(op, &stands, told, types)?;
        self.held.insert(result, made[0]);
        Ok(())
    }

    fn write_fold(&mut self, op: OpId) -> Result<()> {
        let from: &'a Module = &self.from.module;
        let (source, result) = (from[op].all_input_values()[0], from[op].results[0]);
        let read = self.relations.operands[&op][0].clone();
        let mut shape = self.shape(source, &read);
        let folded = self.relations.dims_told(op)?;
        let mut loops: Vec<usize> = folded
            .iter()
            .flat_map(|&dim| self.loops.of(&read[dim]))
            .collect();
        loops.dedup();
        let elements: i64 = folded.iter().map(|&dim| from.shape(source)[dim]).product();
        if loops.is_empty() || elements != loops.iter().map(|&nth| shape[nth]).product::<i64>() {
            return self.keep(op);
        }
        let dim = match (from[op].arg::<i64>("dim"), &loops[..]) {
            (Ok(_), &[nth]) => Arg::Int(nth as i64),
            // This one takes a single dim.
            (Ok(_), _) => return self.keep(op),
            _ => places(&loops),
        };
        let stands = HashMap::from([(source, self.whole(op, 0)?)]);
        loops.iter().for_each(|&nth| shape[nth] = 1);
        let types = vec![with_shape(&from[result].typ, shape)];
        let told = vec![("dim", dim), ("keepdim", Arg::Bool(true))];
        let made = self.create(op, &stands, told, types)?;
        self.held.insert(result, made[0]);
        Ok(())
    }

    /// Makes an op that works along one dim: its loops are seen as one.
    fn write_along(&mut self, op: OpId) -> Result<()> {
        let from: &'a Module = &self.from.module;
        let operation = &from[op];
        let &[dim] = &self.relations.dims_told(op)?[..] else {
            return self.keep(op);
        };
        let is_cat = operation.target == ops::CAT;
        let is_norm = |target| [ops::LAYER_NORM, ops::RMS_NORM].contains(&target);
        let source = operation.all_input_values()[0];
        let mut along = self.loops_along(op, dim);
        match operation.target {
            target if is_norm(target) || self.backend.runs_along_last(target) => {
                let rank = self.shape(source, &self.relations.operands[&op][0]).len();
                along = along.filter(|loops| loops.end == rank);
            }
            ops::QUANTIZE_MX | ops::QUANTIZE_AFFINE => {
                if let Some(nth) = self.blocks_along(op, dim)? {
                    along = Some(nth..nth + 1);
                }
            }
            _ => {}
        }
        let Some(along) = along else {
            return self.keep(op);
        };
        let values = self.relations.values_of(op).into_iter();
        let data = values
            .filter(|(_, value)| is_cat || *value == source || operation.results.contains(value));
        let data: HashMap<ValueId, Dims> =
            data.map(|(dims, value)| (value, dims.clone())).collect();
        // Such as the scales of blocks that no loop of the elements has room for.
        let own = self.loops.of(&data[&source][dim]);
        let has_own_loop = |dims: &Dims| {
            let mut loops = self.loops.of(&dims[dim]).into_iter();
            loops.any(|nth| !own.contains(&nth) && !along.contains(&nth))
        };
        if !self.loops.is_one_nest(data.values()) || data.values().any(has_own_loop) {
            return self.keep(op);
        }
        let rank = self.shape(source, &self.relations.operands[&op][0]).len();
        let seen = |writer: &Self, value: ValueId| {
            let mut shape = writer.loops.shape(&data[&value]).unwrap_or(vec![1; rank]);
            let elements = shape[along.clone()].iter().product();
            shape[along.clone()].fill(1);
            shape[along.end - 1] = elements;
            shape
        };
        let nth = along.end - 1;
        let told = match operation.target {
            target if is_norm(target) => ("normalized_shape", ints(&[from.shape(source)[dim]])),
            ops::QUANTIZE_MX | ops::QUANTIZE_AFFINE => ("axes", places(&[nth])),
            ops::PAD => {
                // They are given for the last dim first.
                let given: Vec<i64> = operation.arg("pad")?;
                let mut pads = vec![0; 2 * rank];
                let [old, new] = [(from.shape(source).len(), dim), (rank, nth)]
                    .map(|(rank, dim)| 2 * (rank - 1 - dim));
                pads[new..new + 2].copy_from_slice(&given[old..old + 2]);
                ("pad", ints(&pads))
            }
            _ => ("dim", Arg::Int(nth as i64)),
        };
        let mut stands = HashMap::new();
        for (nth, (_, value)) in operation.named_values().into_iter().enumerate() {
            let new = match data.contains_key(&value) {
                true => {
                    let whole = self.whole(op, nth)?;
                    self.reshaped(value, whole, seen(self, value))?
                }
                // The weights of a norm, and tables.
                false => self.as_it_was(op, nth)?,
            };
            stands.insert(value, new);
        }
        let types = operation
            .results
            .iter()
            .map(|&value| with_shape(&from[value].typ, seen(self, value)));
        let types = types.collect();
        let made = self.create(op, &stands, vec![told], types)?;
        for (&old, new) in operation.results.iter().zip(made) {
            let shape = self.shape(old, &data[&old]);
            let held = self.reshaped(old, new, shape)?;
            self.held.insert(old, held);
        }
        Ok(())
    }

    /// Makes an op with the shapes it had, between two reshapes.
    fn keep(&mut self, op: OpId) -> Result<()> {
        let from: &'a Module = &self.from.module;
        let operation = &from[op];
        let mut stands = HashMap::new();
        for (nth, (_, value)) in operation.named_values().into_iter().enumerate() {
            stands.insert(value, self.as_it_was(op, nth)?);
        }
        let made = if from.move_of(operation)? == Some(Move::View) {
            // One of an input stands outside the kernel (3.2).
            let (result, source) = (operation.results[0], operation.all_input_values()[0]);
            let shape = from.shape(result).to_vec();
            vec![self.reshaped(result, stands[&source], shape)?]
        } else {
            let types = operation.results.iter();
            let types = types.map(|&value| from[value].typ.clone());
            self.create(op, &stands, vec![], types.collect())?
        };
        for (&old, new) in operation.results.iter().zip(made) {
            let dims = self.relations.made[&old].clone();
            let held = self.to_loops(old, new, &dims)?;
            self.held.insert(old, held);
        }
        Ok(())
    }

    /// Makes an op that stands beside the kernel again.
    fn copy_beside(
        &mut self,
        op: OpId,
        stands: &HashMap<ValueId, ValueId>,
    ) -> Result<Vec<ValueId>> {
        let from: &'a Module = &self.from.module;
        let operation = &from[op];
        let stands = |value| Arg::Value(stands[&value]);
        let args = operation.args.iter().map(|arg| arg.with(&stands)).collect();
        let kwargs = operation.kwargs.iter();
        let kwargs = kwargs.map(|(name, arg)| (name.clone(), arg.with(&stands)));
        let types = operation.results.iter();
        let types = types.map(|&value| from[value].typ.clone()).collect();
        let module = &mut self.to.module;
        module.inserting_at_end(self.outside);
        let name = operation.target.symbol();
        let made = module.create_node(
            operation.target,
            args,
            kwargs.collect(),
            vec![],
            types,
            name,
        )?;
        let made = module[made].results.clone();
        for (&old, &new) in operation.results.iter().zip(&made) {
            self.note_dtype(old, new);
        }
        Ok(made)
    }

    /// Ends the kernel and the function, whose ops behind the kernel are `behind`.
    fn finish(&mut self, end: OpId, behind: &[OpId]) -> Result<()> {
        let from: &'a Module = &self.from.module;
        let given = from[end].named_values().into_iter().map(|(_, value)| value);
        let given: Vec<ValueId> = given.collect();
        let mut yielded = vec![];
        for (nth, &value) in given.iter().enumerate() {
            let lies = self.as_it_lay(end, nth)?;
            // What only the loads make is given as it was, unless the ops have it already
            // and it lies the same way.
            let order = self.order(value, &self.relations.operands[&end][nth]);
            let is_there = self.held.contains_key(&value) && order.is_sorted();
            let is_as_it_was = self.is_loaded(value)? && !is_there;
            yielded.push(match is_as_it_was {
                true => self.as_it_was(end, nth)?,
                false => self.stored(lies)?,
            });
        }
        let module = &mut self.to.module;
        module.inserting_at_end(self.body);
        create_ours(module, ops::YIELD, yielded, vec![])?;
        module.inserting_at_end(self.outside);
        let kernel = create_ours(module, ops::KERNEL, vec![], vec![self.body])?;
        let results = from[kernel_of(from)].results.iter();
        let mut stands = HashMap::new();
        for ((&old, &result), new) in given
            .iter()
            .zip(results)
            .zip(module[kernel].results.clone())
        {
            self.note_dtype(old, new);
            stands.insert(result, self.reshaped(old, new, from.shape(old).to_vec())?);
        }
        for &op in behind {
            let made = self.copy_beside(op, &stands)?;
            stands.extend(from[op].results.iter().copied().zip(made));
        }
        let module = &mut self.to.module;
        module.inserting_at_end(module.body);
        create_function(module, self.outside)?;
        Ok(())
    }
}

/// The loops of an op.
impl Writer<'_> {
    /// The loops that dim `dim` of an op follows: next to each other, and with nothing
    /// but this dim in all values that have it.
    fn loops_along(&self, op: OpId, dim: usize) -> Option<Range<usize>> {
        let from = &self.from.module;
        let first = from[op].all_input_values()[0];
        let values = self.relations.values_of(op).into_iter();
        let is_data = |value| {
            value == first || from[op].target == ops::CAT || from[op].results.contains(&value)
        };
        let values: Vec<_> = values.filter(|&(_, value)| is_data(value)).collect();
        let loops = values
            .iter()
            .flat_map(|(dims, _)| self.loops.of(&dims[dim]));
        let (first, last) = (loops.clone().min()?, loops.max()?);
        let is_whole = values.iter().all(|&(dims, value)| {
            let shape = self.loops.shape(dims).unwrap_or_default();
            let elements: i64 = shape.iter().take(last + 1).skip(first).product();
            self.loops.of(&dims[dim]).is_sorted() && elements == from.shape(value)[dim]
        });
        (is_whole && self.loops.is_one_nest(values.iter().map(|(dims, _)| *dims)))
            .then_some(first..last + 1)
    }

    /// The loop that the blocks of a quantize or dequantize lie along: the innermost
    /// one that their dim follows. None if it does not hold whole blocks.
    fn blocks_along(&self, op: OpId, dim: usize) -> Result<Option<usize>> {
        let operation = &self.from.module[op];
        let block = match operation.arg::<Option<i64>>("block_size") {
            Ok(block) => block.unwrap_or(1),
            Err(_) => operation.arg("block_size")?,
        };
        let dims = &self.relations.operands[&op][0];
        let size = self.from.module.shape(operation.all_input_values()[0])[dim];
        let (loops, shape) = (
            self.loops.of(&dims[dim]),
            self.loops.shape(dims).unwrap_or_default(),
        );
        let holds_blocks = |&nth: &usize| {
            let is_whole = loops.len() == 1 && shape[nth] == size;
            let fits = shape[nth] % block == 0 && size % block == 0;
            self.loops.is_innermost(dims, dim, nth) && (is_whole || fits)
        };
        Ok(loops.last().copied().filter(holds_blocks))
    }

    /// The shape of a value over its loops; the one it had if it does not lie along
    /// loops.
    fn shape(&self, value: ValueId, dims: &Dims) -> Vec<i64> {
        let natural = || self.from.module.shape(value).to_vec();
        self.loops.shape(dims).unwrap_or_else(natural)
    }

    /// The loops in the order in which the dims of a value follow them as it lies, so
    /// that it need not be seen in another shape if its dims are loops one by one.
    /// Else those that it does not follow keep their places.
    fn order(&self, value: ValueId, dims: &Dims) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.shape(value, dims).len()).collect();
        let followed = self.loops.of(&dims.concat());
        if followed.is_sorted() || self.loops.shape(dims).is_none() {
            return order;
        }
        let by_dim: Vec<_> = dims.iter().map(|dim| self.loops.of(dim)).collect();
        let one_by_one = by_dim.iter().all(|loops| loops.len() < 2);
        if one_by_one && by_dim.concat().len() == followed.len() && dims.len() == order.len() {
            order.retain(|nth| !followed.contains(nth));
            let mut others = order.into_iter();
            let place = |loops: &Vec<usize>| loops.first().copied().or_else(|| others.next());
            return by_dim.iter().filter_map(place).collect();
        }
        let mut places = followed.clone();
        places.sort_unstable();
        places
            .into_iter()
            .zip(followed)
            .for_each(|(place, nth)| order[place] = nth);
        order
    }
}

/// What the ops read.
impl Writer<'_> {
    /// The operand `nth` of an op, which gives a value of the old function.
    fn value(&self, op: OpId, nth: usize) -> ValueId {
        self.from.module[op].named_values()[nth].1
    }

    /// An operand over its loops.
    fn over_loops(&mut self, op: OpId, nth: usize) -> Result<ValueId> {
        let value = self.value(op, nth);
        if let Some(&held) = self.held.get(&value) {
            return Ok(held);
        }
        let dims = self.relations.operands[&op][nth].clone();
        let input = self.as_they_were[&value];
        self.to_loops(value, input, &dims)
    }

    /// The same with all dims and every element.
    fn whole(&mut self, op: OpId, nth: usize) -> Result<ValueId> {
        let value = self.value(op, nth);
        let new = self.over_loops(op, nth)?;
        let shape = self.shape(value, &self.relations.operands[&op][nth]);
        let own = self.to.module.shape(new);
        if own.iter().product::<i64>() == shape.iter().product::<i64>() {
            return self.reshaped(value, new, shape);
        }
        self.moved(self.body, ops::EXPAND, value, new, shape.clone(), shape)
    }

    /// The same in the order it had, if not in the same dims.
    fn as_it_lay(&mut self, op: OpId, nth: usize) -> Result<ValueId> {
        let whole = self.whole(op, nth)?;
        let value = self.value(op, nth);
        let order = self.order(value, &self.relations.operands[&op][nth]);
        self.permuted(value, whole, &order)
    }

    /// The same in the shape it had. What only moves make of the inputs is made as it
    /// was.
    fn as_it_was(&mut self, op: OpId, nth: usize) -> Result<ValueId> {
        let value = self.value(op, nth);
        if let Some(&made) = self.as_they_were.get(&value) {
            return Ok(made);
        }
        let from = &self.from.module;
        let (shape, typ) = (from.shape(value).to_vec(), from[value].typ.clone());
        if !self.is_loaded(value)? {
            let lies = self.as_it_lay(op, nth)?;
            return self.reshaped(value, lies, shape);
        }
        let maker = from.maker(value).expect("what is no input is made");
        let (count, what) = (
            from[maker].named_values().len(),
            from.move_of(&from[maker])?,
        );
        let mut stands = HashMap::new();
        for nth in 0..count {
            stands.insert(self.value(maker, nth), self.as_it_was(maker, nth)?);
        }
        let made = match what {
            Some(Move::View) => self.reshaped(value, stands[&self.value(maker, 0)], shape)?,
            _ => self.create(maker, &stands, vec![], vec![typ])?[0],
        };
        self.as_they_were.insert(value, made);
        Ok(made)
    }

    /// Whether only moves make a value of the inputs.
    fn is_loaded(&self, value: ValueId) -> Result<bool> {
        let from = &self.from.module;
        let Some(op) = from
            .maker(value)
            .filter(|_| !self.as_they_were.contains_key(&value))
        else {
            return Ok(true);
        };
        let mut loaded = from[op].target == ops::CAT || from.move_of(&from[op])?.is_some();
        for value in from[op].all_input_values() {
            loaded = loaded && self.is_loaded(value)?;
        }
        Ok(loaded)
    }

    /// A table, or one element in at most `rank` dims.
    fn constant(&mut self, op: OpId, nth: usize, rank: usize) -> Result<ValueId> {
        let constant = self.as_it_was(op, nth)?;
        match self.to.module.shape(constant).len() > rank {
            true => self.reshaped(self.value(op, nth), constant, vec![1; rank]),
            false => Ok(constant),
        }
    }

    /// Has a value that lies in the shape it had follow the loops.
    fn to_loops(&mut self, old: ValueId, value: ValueId, dims: &Dims) -> Result<ValueId> {
        let (shape, order) = (self.shape(old, dims), self.order(old, dims));
        let seen = order.iter().map(|&nth| shape[nth]).collect();
        let mut back = vec![0; order.len()];
        order
            .iter()
            .enumerate()
            .for_each(|(at, &nth)| back[nth] = at);
        let value = self.reshaped(old, value, seen)?;
        self.permuted(old, value, &back)
    }
}

/// Making operations.
impl Writer<'_> {
    /// Makes `op` anew in the kernel, on what `stands` for its operands, with the
    /// arguments it is `told`.
    fn create(
        &mut self,
        op: OpId,
        stands: &HashMap<ValueId, ValueId>,
        told: Told,
        types: Vec<Type>,
    ) -> Result<Vec<ValueId>> {
        let operation = &self.from.module[op];
        let stands = |value| Arg::Value(stands[&value]);
        let mut args: Vec<Arg> = operation.args.iter().map(|arg| arg.with(&stands)).collect();
        let kwargs = operation.kwargs.iter();
        let kwargs = kwargs.map(|(name, arg)| (name.clone(), arg.with(&stands)));
        let mut kwargs: IndexMap<String, Arg> = kwargs.collect();
        let target = operation.target;
        for (name, arg) in told {
            let place = target.schema().position(name);
            match place.and_then(|nth| args.get_mut(nth)) {
                Some(given) => *given = arg,
                None => drop(kwargs.insert(name.into(), arg)),
            }
        }
        let olds = operation.results.clone();
        let made = self.create_once(self.body, target, args, kwargs, types, &olds)?;
        for (&old, &new) in olds.iter().zip(&made) {
            self.note_made_for(old, new);
        }
        Ok(made)
    }

    /// Makes an op, or finds the equal one, whose results stand for `olds`.
    fn create_once(
        &mut self,
        region: RegionId,
        target: Target,
        args: Vec<Arg>,
        kwargs: IndexMap<String, Arg>,
        types: Vec<Type>,
        olds: &[ValueId],
    ) -> Result<Vec<ValueId>> {
        let key = format!("{target} {args:?} {kwargs:?}");
        if let Some(made) = self.made.get(&key).filter(|_| !target.schema().is_random) {
            return Ok(made.clone());
        }
        let module = &mut self.to.module;
        module.inserting_at_end(region);
        let made = module.create_node(target, args, kwargs, vec![], types, target.symbol())?;
        let made = module[made].results.clone();
        for (&old, &new) in olds.iter().zip(&made) {
            self.note_dtype(old, new);
        }
        self.made.insert(key, made.clone());
        Ok(made)
    }

    /// A value in another shape: a view of what the views ahead of it are taken of,
    /// outside the kernel if that lies there.
    fn reshaped(&mut self, old: ValueId, value: ValueId, shape: Vec<i64>) -> Result<ValueId> {
        let module = &self.to.module;
        let source = self.ahead_of_views(value);
        let known = [value, source]
            .into_iter()
            .find(|&known| module.shape(known) == shape);
        if let Some(known) = known {
            return Ok(known);
        }
        let maker = module.maker(source);
        let is_outside = maker.is_none_or(|op| module[op].parent == self.outside);
        let region = if is_outside { self.outside } else { self.body };
        self.moved(region, ops::RESHAPE, old, source, shape.clone(), shape)
    }

    /// What the kernel gives for a value: views of it stand outside, unless an op of the
    /// kernel reads the view too and the value has a tile of its own.
    fn stored(&self, value: ValueId) -> Result<ValueId> {
        let module = &self.to.module;
        let source = self.ahead_of_views(value);
        let maker = module
            .maker(source)
            .expect("the kernel gives what it makes");
        let is_computed = module.move_of(&module[maker])?.is_none();
        match is_computed && !module[value].users.is_empty() {
            true => Ok(value),
            false => Ok(source),
        }
    }

    fn ahead_of_views(&self, value: ValueId) -> ValueId {
        let module = &self.to.module;
        match module.maker(value) {
            Some(op) if module[op].target == ops::RESHAPE => {
                self.ahead_of_views(module[op].all_input_values()[0])
            }
            _ => value,
        }
    }

    fn permuted(&mut self, old: ValueId, value: ValueId, order: &[usize]) -> Result<ValueId> {
        if order.is_sorted() {
            return Ok(value);
        }
        let own = self.to.module.shape(value);
        let shape = order.iter().map(|&dim| own[dim]).collect();
        let dims = order.iter().map(|&dim| dim as i64).collect();
        self.moved(self.body, ops::PERMUTE, old, value, dims, shape)
    }

    /// What the op `target` with the argument `how` moves `value` to, which stands for
    /// `old`.
    fn moved(
        &mut self,
        region: RegionId,
        target: Target,
        old: ValueId,
        value: ValueId,
        how: Vec<i64>,
        shape: Vec<i64>,
    ) -> Result<ValueId> {
        let types = vec![with_shape(&self.to.module[value].typ, shape)];
        let args = vec![Arg::Value(value), ints(&how)];
        Ok(self.create_once(region, target, args, IndexMap::new(), types, &[old])?[0])
    }

    /// Notes that `new` is made for what `old` is, if nothing else is noted: of equal
    /// ops the first counts.
    fn note_made_for(&mut self, old: ValueId, new: ValueId) {
        if let Some(name) = self.from.made_for.get(&self.from.module[old].name) {
            let own = self.to.module[new].name.clone();
            self.to.made_for.entry(own).or_insert(name.clone());
        }
    }

    /// Notes that `new` is held in the dtype of `old`.
    fn note_dtype(&mut self, old: ValueId, new: ValueId) {
        if let Some(dtype) = self.from.dtypes.get(&self.from.module[old].name) {
            let name = self.to.module[new].name.clone();
            self.to.dtypes.insert(name, dtype.clone());
        }
    }
}

pub fn with_shape(typ: &Type, shape: Vec<i64>) -> Type {
    match typ.as_tensor() {
        Type::Tensor { dtype, .. } => Type::Tensor { shape, dtype },
        other => other,
    }
}

pub fn ints(numbers: &[i64]) -> Arg {
    Arg::List(numbers.iter().map(|&n| Arg::Int(n)).collect())
}
fn places(dims: &[usize]) -> Arg {
    Arg::List(dims.iter().map(|&dim| Arg::Int(dim as i64)).collect())
}
