//! Edits a kernel until its moves stand at its inputs and results.
//!
//! * A permute or a repeat passes the elementwise ops ahead of it:
//!   `exp(x).t()` becomes `exp(x.t())`. A permute that does not get to the loads stays
//!   where there are fewest bits: `quantize(layer_norm(x)).t()`. A repeat can save a pass
//!   so, or have one compute each element several times (`Edits::repeats_ahead`).
//! * A move behind a cat goes to its pieces, and so do the elementwise ops, if
//!   nothing else stands between the cat and the results: a piece is then computed
//!   on its own and stored to its place. `cat([neg(x), y], 1) * u` becomes
//!   `cat([neg(x) * u[:, :n], y * u[:, n:]], 1)`.
use super::Units;
use crate::codegen::bufferize::Dtypes;
use crate::codegen::ir::module::{Arg, Module, OpId, Operation, RegionId, Result, Type, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use crate::codegen::memory::Widths;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};

/// What is known of the values of a kernel, by name.
pub struct Alike {
    /// The dtypes PyTorch holds them in.
    pub dtypes: Dtypes,
    /// Of a new one, the value of the kernel that was asked about that it is made for: the
    /// same in another order, or a part of it.
    pub made_for: HashMap<String, String>,
}

/// How a value is joined: along which dim, and where each piece starts; behind
/// that where the last ends.
struct Joint {
    dim: usize,
    starts: Vec<i64>,
}

/// What a planner can have done in more than one way.
#[derive(Clone, Copy)]
pub struct Edits {
    /// What is computed from a cat is computed from each of its pieces.
    pub cuts_cats: bool,
    /// A repeat goes ahead of the op that makes what it repeats.
    pub repeats_ahead: bool,
}

/// Whether a kernel repeats what an elementwise op of its own gives.
pub fn repeats_computed(module: &Module, kernel: OpId, units: &dyn Units) -> Result<bool> {
    let region = module[kernel].regions[0];
    for &op in &module[region].operations {
        if ![ops::EXPAND, ops::REPEAT].contains(&module[op].target) {
            continue;
        }
        let mut maker = module.maker(module[op].all_input_values()[0]);
        while let Some(own) = maker.filter(|&own| module[own].parent == region) {
            if units.is_elementwise(module[own].target) {
                return Ok(true);
            }
            let is_move = module.move_of(&module[own])?.is_some();
            let source = module[own].all_input_values().first().copied();
            maker = source
                .filter(|_| is_move)
                .and_then(|source| module.maker(source));
        }
    }
    Ok(false)
}

pub fn move_to_edges(
    module: &mut Module,
    alike: &mut Alike,
    widths: &Widths,
    kernel: OpId,
    units: &dyn Units,
    edits: Edits,
) -> Result<()> {
    let region = module[kernel].regions[0];
    for op in module[region].operations.clone() {
        if module[op].target == ops::REPEAT {
            expand_repeat(module, alike, op)?;
        }
    }
    let mut operations = module[region].operations.iter();
    let matrix_op = operations.find(|&&op| units.is_matrix_op(module, op));
    if let Some(&op) = matrix_op {
        pass_crop(module, alike, module[op].results[0], units)?;
    }
    // The last op first, so that a move goes on through the ops ahead.
    for op in module[region].operations.clone().into_iter().rev() {
        if module.has_op(op) && !module[op].results.is_empty() {
            pass_behind(module, alike, op, units)?;
        }
        if module.has_op(op) {
            pass_ahead(module, alike, widths, op, units, edits)?;
        }
    }
    let mut own: HashSet<OpId> = module[region].operations.iter().copied().collect();
    for op in module[region].operations.clone() {
        if [ops::YIELD, ops::CAT].contains(&module[op].target) {
            continue;
        }
        for cat in module[op].all_input_values() {
            let Some((_, joint)) = joined(module, cat)? else {
                continue;
            };
            let what = module.move_of(&module[op])?;
            if let Some(Move::Slice {
                dim,
                start,
                step: 1,
            }) = what
            {
                if dim == joint.dim {
                    let result = module[op].results[0];
                    let end = start + module.shape(result)[dim];
                    let point = module.inserting_before(op);
                    let part = slice(module, alike, cat, dim, [start, end])?;
                    module.inserting_at(point);
                    module.replace_all_uses_with(result, part)?;
                    module.erase_node(op)?;
                    break;
                }
            }
            if !edits.cuts_cats {
                continue;
            }
            let is_loaded = is_loaded(module, cat, region)?;
            let is_apart = is_copied(module, op)?
                || !is_loaded && ends_in_results(module, cat, &joint, units)?;
            if !is_apart {
                continue;
            }
            if let Some(behind) = joints_behind(module, op, cat, &joint)? {
                let moved = compute_apart(module, alike, op, cat, &joint, behind)?;
                if let (true, Some(Move::Permute(order))) = (is_loaded, what) {
                    store_moved(module, alike, cat, moved[0], &order, units)?;
                }
                break;
            }
        }
    }
    let region = module[region].operations.clone();
    for op in region.into_iter().rev() {
        if module[op].target == ops::YIELD {
            continue;
        }
        let results = module[op].results.clone();
        if results
            .iter()
            .all(|&result| module[result].users.is_empty())
        {
            module.erase_node(op)?;
        } else if let [result] = results[..] {
            slice_ahead_of_view(module, alike, op, &mut own, units)?;
            if module[result].users.is_empty() {
                module.erase_node(op)?;
                continue;
            }
            if let Some((dim, slices)) = slices_of(module, result, &own, units)? {
                compute_slices(module, alike, op, dim, slices)?;
            }
        }
    }
    Ok(())
}

/// Adds a permute of a value.
fn permute(
    module: &mut Module,
    alike: &mut Alike,
    value: ValueId,
    order: &[usize],
) -> Result<ValueId> {
    let sizes = order.iter().map(|&dim| module.shape(value)[dim]).collect();
    let typ = reshaped(&module[value].typ, sizes);
    let order = order.iter().map(|&dim| Arg::Int(dim as i64)).collect();
    let args = vec![Arg::Value(value), Arg::List(order)];
    let name = format!("{}_moved", module[value].name);
    let none = IndexMap::new();
    let node = module.create_node(ops::PERMUTE, args, none, vec![], vec![typ], &name)?;
    let result = module[node].results[0];
    hold_alike(module, alike, value, result);
    Ok(result)
}

fn inverse(order: &[usize]) -> Vec<usize> {
    let mut places = vec![0; order.len()];
    for (place, &dim) in order.iter().enumerate() {
        places[dim] = place;
    }
    places
}

/// Makes a repeat of dims of one element an expand.
fn expand_repeat(module: &mut Module, alike: &mut Alike, op: OpId) -> Result<()> {
    let (source, result) = (module[op].all_input_values()[0], module[op].results[0]);
    let (from, to) = (
        module.shape(source).iter().rev(),
        module.shape(result).to_vec(),
    );
    if from
        .zip(to.iter().rev())
        .any(|(&from, &to)| from != to && from != 1)
    {
        return Ok(());
    }
    let sizes = Arg::List(to.into_iter().map(Arg::Int).collect());
    let args = vec![Arg::Value(source), sizes];
    let (typ, name) = (module[result].typ.clone(), module[op].name.clone());
    let point = module.inserting_before(op);
    let node = module.create_node(ops::EXPAND, args, IndexMap::new(), vec![], vec![typ], &name)?;
    module.inserting_at(point);
    let made = module[node].results[0];
    hold_alike(module, alike, result, made);
    module.replace_all_uses_with(result, made)?;
    module.erase_node(op)
}

/// Has a crop behind a matrix op go behind the elementwise ops that read what it leaves:
/// they can run in the matrix op's pass then, and the store or another pass takes the
/// crop. It must leave as many vectors of each row as there were, and the ops may read
/// nothing else that has several elements of a row. Slices of other dims come along.
fn pass_crop(
    module: &mut Module,
    alike: &mut Alike,
    mut made: ValueId,
    units: &dyn Units,
) -> Result<()> {
    let lanes = units.lanes();
    let last = module.shape(made).len().max(1) - 1;
    let crop = loop {
        let [user] = module[made].users[..] else {
            return Ok(());
        };
        match module.move_of(&module[user])? {
            Some(Move::Slice { dim, step: 1, .. }) if dim == last => break user,
            None if units.is_elementwise(module[user].target) => made = module[user].results[0],
            _ => return Ok(()),
        }
    };
    let cropped = module[crop].results[0];
    let vectors = [made, cropped].map(|value| (module.shape(value)[last] + lanes - 1) / lanes);
    if vectors[0] != vectors[1] {
        return Ok(());
    }
    let (mut readers, mut value) = (vec![], cropped);
    while let [reader] = module[value].users[..] {
        let operation = &module[reader];
        let mut others = operation.all_input_values().into_iter();
        let is_single = others.all(|other| {
            let is_one = module.shape(other).last().is_none_or(|&size| size == 1);
            other == value || is_one || operation.is_table(other)
        });
        let result = operation.results.first().copied();
        let is_alike = result.is_some_and(|result| module.shape(result) == module.shape(value));
        let is_pointwise = is_single && is_alike && units.is_elementwise(operation.target);
        let slices_rows = matches!(
            module.move_of(operation)?,
            Some(Move::Slice { dim, .. }) if dim != last
        );
        let Some(result) = result.filter(|_| is_pointwise || slices_rows) else {
            break;
        };
        readers.push(reader);
        value = result;
    }
    let is_pointwise = |&op: &OpId| units.is_elementwise(module[op].target);
    let ops = readers.iter().rposition(is_pointwise);
    readers.truncate(ops.map_or(0, |place| place + 1));
    let Some(&end) = readers.last() else {
        return Ok(());
    };
    let point = module.inserting_before(end);
    let (whole, slice) = (module.shape(made)[last], module[crop].clone());
    let mut computed = made;
    let mut read = cropped;
    for &reader in &readers {
        let mut own = module[reader].clone();
        let args = own.args.iter_mut().chain(own.kwargs.values_mut());
        args.for_each(|arg| arg.replace(read, &Arg::Value(computed)));
        read = own.results[0];
        let mut shape = module.shape(read).to_vec();
        shape[last] = whole;
        let typ = reshaped(&module[read].typ, shape);
        let (target, kwargs) = (own.target, own.kwargs);
        let node = module.create_node(target, own.args, kwargs, vec![], vec![typ], &own.name)?;
        computed = module[node].results[0];
        hold_alike(module, alike, read, computed);
    }
    let mut args = slice.args;
    args[0] = Arg::Value(computed);
    let typ = module[read].typ.clone();
    let node = module.create_node(
        slice.target,
        args,
        slice.kwargs,
        vec![],
        vec![typ],
        &slice.name,
    )?;
    let given = module[node].results[0];
    hold_alike(module, alike, read, given);
    module.replace_all_uses_with(read, given)?;
    module.inserting_at(point);
    for op in readers.into_iter().rev().chain([crop]) {
        module.erase_node(op)?;
    }
    Ok(())
}

/// Has a permute ahead of an elementwise op that makes a result go behind it, where
/// the store does it. All that the permute gives must be read so.
fn pass_behind(module: &mut Module, alike: &mut Alike, op: OpId, units: &dyn Units) -> Result<()> {
    let ends = |&user: &OpId| module[user].target == ops::YIELD;
    let makes_result = |&op: &OpId| {
        let result = module[op].results.first();
        let is_made = result.is_some_and(|&result| module[result].users.iter().all(ends));
        is_made && units.is_elementwise(module[op].target)
    };
    let result = module[op].results[0];
    if !makes_result(&op) {
        return Ok(());
    }
    let long = module[op].all_input_values().into_iter();
    let long: Vec<_> = long
        .filter(|&value| !module.is_constant(op, value))
        .collect();
    let &[moved] = &long[..] else { return Ok(()) };
    let permute = module.maker(moved).filter(|&permute| {
        module[moved].users.iter().all(makes_result) && module[permute].parent == module[op].parent
    });
    let Some(permute) = permute else {
        return Ok(());
    };
    let Some(Move::Permute(order)) = module.move_of(&module[permute])? else {
        return Ok(());
    };
    let source = module[permute].all_input_values()[0];
    // The unit of a conv or a pool writes its channels last.
    let maker = module.maker(source);
    let has_taps = maker
        .map_or(Ok(None), |maker| module.taps(maker))?
        .is_some();
    if has_taps || !units.stores_order(&order) {
        return Ok(());
    }
    let point = module.inserting_before(op);
    let (mut own, mut behind) = (module[op].clone(), module[permute].clone());
    let args = own.args.iter_mut().chain(own.kwargs.values_mut());
    args.for_each(|arg| arg.replace(moved, &Arg::Value(source)));
    let typ = reshaped(&module[result].typ, module.shape(source).to_vec());
    let node = module.create_node(
        own.target,
        own.args,
        own.kwargs,
        vec![],
        vec![typ],
        &own.name,
    )?;
    let made = module[node].results[0];
    hold_alike(module, alike, result, made);
    behind.args[0] = Arg::Value(made);
    let typ = module[result].typ.clone();
    let (target, kwargs) = (behind.target, behind.kwargs);
    let node = module.create_node(target, behind.args, kwargs, vec![], vec![typ], &behind.name)?;
    let made = module[node].results[0];
    hold_alike(module, alike, result, made);
    module.replace_all_uses_with(result, made)?;
    module.inserting_at(point);
    module.erase_node(op)?;
    match module[moved].users.is_empty() {
        true => module.erase_node(permute),
        false => Ok(()),
    }
}

/// The type of an array with another shape.
fn reshaped(typ: &Type, shape: Vec<i64>) -> Type {
    match typ.clone() {
        Type::Tensor { dtype, .. } => Type::Tensor { shape, dtype },
        other => other,
    }
}

/// The shape of an operand that has the repeats of `from` as `to`, and else its own dims.
fn repeated(own: &[i64], from: &[i64], to: &[i64]) -> Vec<i64> {
    let behind = |shape: &[i64], dim: usize| match (dim + shape.len()).checked_sub(to.len()) {
        Some(dim) => shape[dim],
        None => 1,
    };
    let sizes = to.iter().enumerate().map(|(dim, &size)| {
        let is_kept = behind(from, dim) == size;
        if is_kept {
            behind(own, dim)
        } else {
            size
        }
    });
    sizes.collect()
}

/// Has a permute or a repeat go to the operands of the elementwise ops ahead of it
/// that nothing else reads.
fn pass_ahead(
    module: &mut Module,
    alike: &mut Alike,
    widths: &Widths,
    op: OpId,
    units: &dyn Units,
    edits: Edits,
) -> Result<()> {
    let what = module.move_of(&module[op])?;
    let order = match what {
        Some(Move::Permute(order)) => Some(order),
        Some(Move::Expand) if edits.repeats_ahead => None,
        _ => return Ok(()),
    };
    let (source, result) = (module[op].all_input_values()[0], module[op].results[0]);
    let shape = module.shape(source).to_vec();
    // One in front of a result is its store's.
    if is_stored(module, result, units)? {
        return Ok(());
    }
    if let Some(order) = &order {
        if let Some(moved) = pass_move(module, alike, op, order, units)? {
            return pass_ahead(module, alike, widths, moved, units, edits);
        }
        if let Some(moved) = permute_quantized(module, alike, op, order, units)? {
            return pass_ahead(module, alike, widths, moved, units, edits);
        }
    }
    let maker = module.maker(source).filter(|&maker| {
        let is_only = module[source].users == [op] && module[maker].parent == module[op].parent;
        is_only && units.is_elementwise(module[maker].target)
    });
    let Some(maker) = maker else { return Ok(()) };
    if order.is_some() && !gets_to_loads(module, source, units)? {
        // Some unit has to permute it: as few bits as there are.
        let read = module[maker].all_input_values()[0];
        if narrows(module, widths, maker) || !units.permutes(&module[read].typ) {
            return Ok(());
        }
    }
    // Some compute each element once if what reads it is in another pass.
    if order.is_none()
        && units.computes_once(module[maker].target)
        && meets_tensor(module, result, units)
    {
        return Ok(());
    }
    let long = module[maker].all_input_values().into_iter();
    let long: Vec<_> = long
        .filter(|&value| !module.is_constant(maker, value))
        .collect();
    let is_even = |&value: &ValueId| match order {
        // Every operand is permuted alike.
        Some(_) => module.shape(value).len() == shape.len(),
        None => module.shape(value).len() <= shape.len(),
    };
    if long.is_empty() || !long.iter().all(is_even) {
        return Ok(());
    }
    // The op repeats what an operand lacks, but one of them has to have the repeats.
    let has_all = |&value: &ValueId| module.shape(value) == shape;
    let carrier = match long.iter().any(has_all) {
        true => None,
        false => Some(long[0]),
    };
    let point = module.inserting_before(op);
    let mut own = module[maker].clone();
    if let Some(order) = &order {
        permute_axes(&mut own, order);
    }
    let mut moved = vec![];
    for value in long {
        if order.is_none() && module.shape(value) != shape && carrier != Some(value) {
            continue;
        }
        let sizes = match &order {
            Some(order) => order.iter().map(|&dim| module.shape(value)[dim]).collect(),
            None => repeated(module.shape(value), &shape, module.shape(result)),
        };
        let mut what = module[op].clone();
        what.args[0] = Arg::Value(value);
        if order.is_none() {
            what.args[1] = Arg::List(sizes.iter().map(|&size| Arg::Int(size)).collect());
        }
        let typ = reshaped(&module[value].typ, sizes);
        let name = format!("{}_moved", module[value].name);
        let node = module.create_node(
            what.target,
            what.args,
            what.kwargs,
            vec![],
            vec![typ],
            &name,
        )?;
        let part = module[node].results[0];
        hold_alike(module, alike, value, part);
        let args = own.args.iter_mut().chain(own.kwargs.values_mut());
        args.for_each(|arg| arg.replace(value, &Arg::Value(part)));
        moved.push(node);
    }
    let typ = module[result].typ.clone();
    let node = module.create_node(
        own.target,
        own.args,
        own.kwargs,
        vec![],
        vec![typ],
        &own.name,
    )?;
    let made = module[node].results[0];
    hold_alike(module, alike, result, made);
    module.replace_all_uses_with(result, made)?;
    module.inserting_at(point);
    module.erase_node(op)?;
    module.erase_node(maker)?;
    for op in moved {
        pass_ahead(module, alike, widths, op, units, edits)?;
    }
    Ok(())
}

/// Whether a permute behind a value can go ahead of all that computes it: of elementwise ops
/// whose operands all have its dims.
fn gets_to_loads(module: &Module, value: ValueId, units: &dyn Units) -> Result<bool> {
    let Some(maker) = module.maker(value) else {
        return Ok(true);
    };
    let is_given = module[maker].target == ops::GET_ATTR;
    if is_given || module.move_of(&module[maker])?.is_some() {
        return match is_given {
            true => Ok(true),
            false => gets_to_loads(module, module[maker].all_input_values()[0], units),
        };
    }
    if !units.is_elementwise(module[maker].target) {
        return Ok(false);
    }
    let rank = module.shape(value).len();
    for operand in module[maker].all_input_values() {
        if module.is_constant(maker, operand) {
            continue;
        }
        if module.shape(operand).len() != rank || !gets_to_loads(module, operand, units)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether an op gives fewer bits for each element than it reads.
fn narrows(module: &Module, widths: &Widths, op: OpId) -> bool {
    let bits = |value: ValueId| widths.of(&module[value].typ);
    bits(module[op].results[0]) < bits(module[op].all_input_values()[0])
}

/// Whether the elementwise ops behind a value bring it to one that reads a tensor
/// beside it.
fn meets_tensor(module: &Module, value: ValueId, units: &dyn Units) -> bool {
    let &[user] = &module[value].users[..] else {
        return true;
    };
    if !units.is_elementwise(module[user].target) {
        return false;
    }
    let mut others = module[user].all_input_values().into_iter();
    let is_tensor = |other: ValueId| other != value && !module.is_constant(user, other);
    others.any(is_tensor) || meets_tensor(module, module[user].results[0], units)
}

/// Has a permute go ahead of another move of a computed value: of a repeat, or of a view
/// that joins neighbouring dims, where each dim takes along those that it is made of.
/// Gives the new permute.
fn pass_move(
    module: &mut Module,
    alike: &mut Alike,
    op: OpId,
    order: &[usize],
    units: &dyn Units,
) -> Result<Option<OpId>> {
    let maker = |module: &Module, value: ValueId| {
        let maker = module.maker(value);
        maker.filter(|&maker| module[maker].parent == module[op].parent)
    };
    let read = module[op].all_input_values()[0];
    let Some(ahead) = maker(module, read).filter(|_| module[read].users == [op]) else {
        return Ok(None);
    };
    let source = module[ahead].all_input_values()[0];
    let (from, to) = (module.shape(source), module.shape(read));
    let (target, own) = match module.move_of(&module[ahead])? {
        Some(Move::View) => (ops::RESHAPE, order_ahead(from, to, order)),
        Some(Move::Expand) if from.len() == to.len() => (ops::EXPAND, Some(order.to_vec())),
        _ => return Ok(None),
    };
    // The order of the dims of several elements.
    let is_long = |dim: &&usize| from[**dim] != 1;
    let is_loaded = |own: &Vec<usize>| {
        let long: Vec<usize> = own.iter().filter(is_long).copied().collect();
        let place = |dim: &usize| long.iter().filter(|&other| other < dim).count();
        units.loads_order(&long.iter().map(place).collect::<Vec<_>>())
    };
    let own = own.filter(is_loaded);
    let Some(own) = own.filter(|_| maker(module, source).is_some()) else {
        return Ok(None);
    };
    let result = module[op].results[0];
    let sizes = module.shape(result).iter();
    let sizes = Arg::List(sizes.map(|&size| Arg::Int(size)).collect());
    let point = module.inserting_before(op);
    let moved = permute(module, alike, source, &own)?;
    let args = vec![Arg::Value(moved), sizes];
    let (typ, name) = (module[result].typ.clone(), module[ahead].name.clone());
    let node = module.create_node(target, args, IndexMap::new(), vec![], vec![typ], &name)?;
    module.inserting_at(point);
    let made = module[node].results[0];
    hold_alike(module, alike, result, made);
    module.replace_all_uses_with(result, made)?;
    module.erase_node(op)?;
    module.erase_node(ahead)?;
    Ok(module.maker(moved))
}

/// The order of a permute ahead of a view that does what one of this order does behind
/// it. None if the view splits a dim.
fn order_ahead(from: &[i64], to: &[i64], order: &[usize]) -> Option<Vec<usize>> {
    let long: Vec<usize> = (0..from.len()).filter(|&dim| from[dim] != 1).collect();
    let (mut left, mut parts) = (long.iter().copied(), vec![]);
    for &size in to {
        let (mut own, mut elements) = (vec![], 1);
        while elements < size {
            let dim = left.next()?;
            elements *= from[dim];
            own.push(dim);
        }
        if elements != size {
            return None;
        }
        parts.push(own);
    }
    // Dims of one element stay where they are.
    let mut own: Vec<usize> = (0..from.len()).collect();
    for (place, dim) in long
        .into_iter()
        .zip(order.iter().flat_map(|&dim| &parts[dim]))
    {
        own[place] = *dim;
    }
    Some(own)
}

/// Whether a value is only a result, as it is or moved by a store.
fn is_stored(module: &Module, value: ValueId, units: &dyn Units) -> Result<bool> {
    for &user in &module[value].users {
        let what = match module[user].target {
            ops::YIELD => continue,
            _ => module.move_of(&module[user])?,
        };
        let is_moved = match what {
            Some(Move::Permute(order)) => units.stores_order(&order),
            Some(Move::View | Move::Slice { .. }) => true,
            _ => false,
        };
        if !is_moved || !is_stored(module, module[user].results[0], units)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Has a permute of the codes that a block quantize gives permute its input instead,
/// if nothing but elementwise ops stand between that and the loads. Gives the new
/// permute.
fn permute_quantized(
    module: &mut Module,
    alike: &mut Alike,
    op: OpId,
    order: &[usize],
    units: &dyn Units,
) -> Result<Option<OpId>> {
    let codes = module[op].all_input_values()[0];
    let quantize = module.maker(codes).filter(|&maker| {
        let is_only = module[codes].users == [op] && module[maker].parent == module[op].parent;
        is_only && module[maker].target == ops::QUANTIZE_MX
    });
    let Some(quantize) = quantize else {
        return Ok(None);
    };
    let operation = module[quantize].clone();
    let input = operation.all_input_values()[0];
    if operation.results.last() != Some(&codes)
        || !is_from_loads(module, input, operation.parent, units)?
    {
        return Ok(None);
    }
    let point = module.inserting_before(quantize);
    let read = permute(module, alike, input, order)?;
    let mut moved = operation.clone();
    let args = moved.args.iter_mut();
    args.for_each(|arg| arg.replace(input, &Arg::Value(read)));
    permute_axes(&mut moved, order);
    let back = inverse(order);
    let types = operation.results.iter().map(|&result| {
        let shape = module.shape(result);
        reshaped(
            &module[result].typ,
            order.iter().map(|&dim| shape[dim]).collect(),
        )
    });
    let types = types.collect();
    let node = module.create_node(
        moved.target,
        moved.args,
        moved.kwargs,
        vec![],
        types,
        &moved.name,
    )?;
    for (nth, &result) in operation.results.iter().enumerate() {
        let made = module[node].results[nth];
        hold_alike(module, alike, result, made);
        let made = permute(module, alike, made, &back)?;
        module.replace_all_uses_with(result, made)?;
    }
    module.inserting_at(point);
    module.erase_node(quantize)?;
    Ok(module.maker(read))
}

/// Has the dims along which an op has its blocks be those that a permute makes of them.
fn permute_axes(op: &mut Operation, order: &[usize]) {
    let back = inverse(order);
    let place = op.target.schema().position("axes");
    let given = place.filter(|&place| place < op.args.len());
    let axes = match given {
        Some(place) => op.args.get_mut(place),
        None => op.kwargs.get_mut("axes"),
    };
    if let Some(Arg::List(axes)) = axes {
        for axis in axes {
            if let Arg::Int(dim) = axis {
                *dim = back[dim.rem_euclid(back.len() as i64) as usize] as i64;
            }
        }
    }
}

/// Whether only moves and elementwise ops stand between a value and what the kernel
/// is given.
fn is_from_loads(
    module: &Module,
    value: ValueId,
    region: RegionId,
    units: &dyn Units,
) -> Result<bool> {
    let maker = module
        .maker(value)
        .filter(|&maker| module[maker].parent == region);
    let Some(maker) = maker else { return Ok(true) };
    let is_moved = module.move_of(&module[maker])?.is_some();
    if !is_moved && !units.is_elementwise(module[maker].target) {
        return Ok(false);
    }
    for operand in module[maker].all_input_values() {
        if !is_from_loads(module, operand, region, units)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Has the slices of a view of what is computed from loads go ahead of it, along a dim
/// that it leaves as it is. One of the kernel's `own_ops` stays one of them.
fn slice_ahead_of_view(
    module: &mut Module,
    alike: &mut Alike,
    op: OpId,
    own_ops: &mut HashSet<OpId>,
    units: &dyn Units,
) -> Result<()> {
    if module.move_of(&module[op])? != Some(Move::View) {
        return Ok(());
    }
    let (source, view) = (module[op].all_input_values()[0], module[op].results[0]);
    let is_computed = module.maker(source).is_some_and(|maker| {
        module[maker].parent == module[op].parent && units.is_elementwise(module[maker].target)
    });
    if !is_computed || !is_from_loads(module, source, module[op].parent, units)? {
        return Ok(());
    }
    for user in module[view].users.clone() {
        let Some(Move::Slice {
            dim,
            start,
            step: 1,
        }) = module.move_of(&module[user])?
        else {
            continue;
        };
        let (from, to) = (module.shape(source), module.shape(view));
        let behind = |shape: &[i64], dim: usize| shape[dim + 1..].iter().product::<i64>();
        let is_it = |own: &usize| from[*own] == to[dim] && behind(from, *own) == behind(to, dim);
        let Some(own) = (0..from.len()).find(is_it) else {
            continue;
        };
        let result = module[user].results[0];
        let sizes = module.shape(result).to_vec();
        let point = module.inserting_before(user);
        let part = slice(module, alike, source, own, [start, start + sizes[dim]])?;
        let sizes = Arg::List(sizes.into_iter().map(Arg::Int).collect());
        let (typ, name) = (module[result].typ.clone(), module[op].name.clone());
        let args = vec![Arg::Value(part), sizes];
        let node = module.create_node(
            ops::RESHAPE,
            args,
            IndexMap::new(),
            vec![],
            vec![typ],
            &name,
        )?;
        module.inserting_at(point);
        let made = module[node].results[0];
        hold_alike(module, alike, result, made);
        module.replace_all_uses_with(result, made)?;
        module.erase_node(user)?;
        own_ops.extend(module.maker(part).filter(|_| own_ops.contains(&user)));
    }
    Ok(())
}

/// The slices that all readers of an elementwise op take of what it gives, if they are
/// parts of one dim that do not overlap, and an op that is computed piece by piece takes
/// one of them: that is none of the kernel's `own` ops. Or if they leave a part of it out,
/// and the op alone reads what loads bring for it: then less is loaded and computed.
#[allow(clippy::type_complexity)]
fn slices_of(
    module: &Module,
    value: ValueId,
    own: &HashSet<OpId>,
    units: &dyn Units,
) -> Result<Option<(usize, Vec<([i64; 2], OpId)>)>> {
    let maker = module.maker(value).map(|op| module[op].target);
    if !maker.is_some_and(|op| units.is_elementwise(op)) {
        return Ok(None);
    }
    let (mut along, mut slices) = (None, vec![]);
    for &user in &module[value].users {
        let Some(Move::Slice {
            dim,
            start,
            step: 1,
        }) = module.move_of(&module[user])?
        else {
            return Ok(None);
        };
        let bounds = [start, start + module.shape(module[user].results[0])[dim]];
        let is_apart = |&([from, to], _): &([i64; 2], OpId)| {
            bounds == [from, to] || bounds[1] <= from || to <= bounds[0]
        };
        if along.is_some_and(|other| other != dim) || !slices.iter().all(is_apart) {
            return Ok(None);
        }
        along = Some(dim);
        slices.push((bounds, user));
    }
    let Some(dim) = along else { return Ok(None) };
    if module[value].users.iter().all(|user| own.contains(user)) {
        let parts: HashSet<[i64; 2]> = slices.iter().map(|(bounds, _)| *bounds).collect();
        let read: i64 = parts.iter().map(|[start, end]| end - start).sum();
        if read == module.shape(value)[dim] || !is_read_once(module, value, units)? {
            return Ok(None);
        }
    }
    Ok(Some((dim, slices)))
}

/// Whether loads bring all that a value is computed from, each tile for it alone.
fn is_read_once(module: &Module, value: ValueId, units: &dyn Units) -> Result<bool> {
    let Some(maker) = module.maker(value) else {
        return Ok(true);
    };
    let region = module[maker].parent;
    let read = module[maker].all_input_values();
    let is_single = |value: &ValueId| module.shape(*value).iter().all(|&size| size == 1);
    let tiles = read.into_iter().filter(|value| !is_single(value));
    let is_for_it = |value: ValueId| module[value].users.iter().all(|&user| user == maker);
    let mut is_once = true;
    for tile in tiles {
        is_once &= module[maker].is_table(tile)
            || is_for_it(tile) && is_from_loads(module, tile, region, units)?;
    }
    Ok(is_once)
}

/// Has an op compute each slice that is read of its result on its own.
fn compute_slices(
    module: &mut Module,
    alike: &mut Alike,
    op: OpId,
    dim: usize,
    slices: Vec<([i64; 2], OpId)>,
) -> Result<()> {
    let result = module[op].results[0];
    let from_last = module.shape(result).len() - dim;
    let point = module.inserting_before(op);
    let mut made: Vec<([i64; 2], ValueId)> = vec![];
    for (bounds, slice) in slices {
        let known = made.iter().find(|(other, _)| *other == bounds);
        let part = match known {
            Some(&(_, part)) => part,
            None => {
                let typ = resized(&module[result].typ, dim, bounds[1] - bounds[0]);
                let mut own = module[op].clone();
                take_parts(module, alike, &mut own, from_last, bounds)?;
                let name = format!("{}_part", own.name);
                let node = module.create_node(
                    own.target,
                    own.args,
                    own.kwargs,
                    vec![],
                    vec![typ],
                    &name,
                )?;
                let part = module[node].results[0];
                hold_alike(module, alike, result, part);
                made.push((bounds, part));
                part
            }
        };
        module.replace_all_uses_with(module[slice].results[0], part)?;
        module.erase_node(slice)?;
    }
    module.inserting_at(point);
    module.erase_node(op)
}

/// Has a copy of an elementwise op read a part of each operand, along the dim that
/// is so many from the last one.
fn take_parts(
    module: &mut Module,
    alike: &mut Alike,
    op: &mut Operation,
    from_last: usize,
    bounds: [i64; 2],
) -> Result<()> {
    for value in op.all_input_values() {
        let dim = module.shape(value).len().checked_sub(from_last);
        let is_long = |dim: &usize| module.shape(value)[*dim] > 1 && !op.is_table(value);
        if let Some(dim) = dim.filter(is_long) {
            let part = slice(module, alike, value, dim, bounds)?;
            let args = op.args.iter_mut().chain(op.kwargs.values_mut());
            args.for_each(|arg| arg.replace(value, &Arg::Value(part)));
        }
    }
    Ok(())
}

/// The pieces of a value that a cat makes.
fn joined(module: &Module, value: ValueId) -> Result<Option<(Vec<ValueId>, Joint)>> {
    let Some(op) = module
        .maker(value)
        .filter(|&op| module[op].target == ops::CAT)
    else {
        return Ok(None);
    };
    let dim: i64 = module[op].arg("dim")?;
    let dim = dim.rem_euclid(module.shape(value).len() as i64) as usize;
    let pieces: Vec<ValueId> = module[op].arg("tensors")?;
    let mut starts = vec![0];
    for &piece in &pieces {
        starts.push(starts[starts.len() - 1] + module.shape(piece)[dim]);
    }
    Ok(Some((pieces, Joint { dim, starts })))
}

/// Whether an op permutes or pads, which only a copy does, or names the dims anew
/// ahead of one that does.
fn is_copied(module: &Module, op: OpId) -> Result<bool> {
    match module.move_of(&module[op])? {
        Some(Move::Permute(_) | Move::Pad { .. }) => return Ok(true),
        Some(Move::View) => {}
        _ => return Ok(false),
    }
    for &user in &module[module[op].results[0]].users {
        if is_copied(module, user)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether loads bring all of a value.
fn is_loaded(module: &Module, value: ValueId, region: RegionId) -> Result<bool> {
    let mut left = vec![value];
    while let Some(value) = left.pop() {
        let maker = module.maker(value);
        if let Some(op) = maker.filter(|&op| module[op].parent == region) {
            if module[op].target != ops::CAT && module.move_of(&module[op])?.is_none() {
                return Ok(false);
            }
            left.extend(module[op].all_input_values());
        }
    }
    Ok(true)
}

/// Whether only elementwise ops, block quantizes and moves stand between a joined
/// value and the results of the kernel, and leave its pieces apart.
fn ends_in_results(
    module: &Module,
    value: ValueId,
    joint: &Joint,
    units: &dyn Units,
) -> Result<bool> {
    for &user in &module[value].users {
        let op = &module[user];
        if op.target == ops::YIELD {
            continue;
        }
        let computes = op.target == ops::QUANTIZE_MX || units.is_elementwise(op.target);
        if !computes && module.move_of(op)?.is_none() {
            return Ok(false);
        }
        let Some(behind) = joints_behind(module, user, value, joint)? else {
            return Ok(false);
        };
        for (&result, joint) in op.results.iter().zip(&behind) {
            if !ends_in_results(module, result, joint, units)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// How each result of `op` is joined if it is computed from the pieces of a cat;
/// None if a piece of the cat gives no piece of a result.
fn joints_behind(
    module: &Module,
    op: OpId,
    cat: ValueId,
    joint: &Joint,
) -> Result<Option<Vec<Joint>>> {
    let operation = &module[op];
    let (shape, dim) = (module.shape(cat), joint.dim);
    let total = shape[dim];
    let what = module.move_of(operation)?;
    let mut behind = vec![];
    for &result in &operation.results {
        let to = module.shape(result);
        // So many elements of the cat are so many of the result.
        let (place, from, into) = match &what {
            Some(Move::View) => {
                let elements = |shape: &[i64]| shape.iter().product::<i64>();
                let around = elements(&shape[..dim]);
                let mut places = (0..to.len()).rev();
                let place = places.find(|&dim| to[dim] > 1 && elements(&to[..dim]) == around);
                let Some(place) = place else { return Ok(None) };
                let rows = [elements(&shape[dim + 1..]), elements(&to[place + 1..])];
                (place, rows[1], rows[0])
            }
            Some(Move::Permute(order)) => match order.iter().position(|&from| from == dim) {
                Some(place) => (place, 1, 1),
                None => return Ok(None),
            },
            Some(Move::Pad { before, .. }) if to[dim] != total => {
                let last = joint.starts.len() - 1;
                let mut starts: Vec<_> = joint.starts.iter().map(|at| at + before[dim]).collect();
                (starts[0], starts[last]) = (0, to[dim]);
                behind.push(Joint { dim, starts });
                continue;
            }
            Some(Move::Slice { dim: cut, .. }) if *cut == dim => return Ok(None),
            _ => {
                // An element that stands for a block, such as a scale.
                let place = to.len() - (shape.len() - dim);
                (place, total / to[place].max(1), 1)
            }
        };
        let is_even = |start: &i64| start * into % from == 0;
        if !joint.starts.iter().all(is_even) {
            return Ok(None);
        }
        let starts = joint
            .starts
            .iter()
            .map(|start| start * into / from)
            .collect();
        behind.push(Joint { dim: place, starts });
    }
    Ok(Some(behind))
}

/// Has the stores of a loaded cat take it from the tile that has it `moved`, permuted
/// by `order`: so its pieces are loaded once.
fn store_moved(
    module: &mut Module,
    alike: &mut Alike,
    cat: ValueId,
    moved: ValueId,
    order: &[usize],
    units: &dyn Units,
) -> Result<()> {
    let Some(made) = module.maker(moved) else {
        return Ok(());
    };
    // What stands ahead of the permuted one cannot read it.
    let ops = module[module[made].parent].operations.iter();
    let behind: HashSet<OpId> = ops.copied().skip_while(|&op| op != made).collect();
    let mut users = module[cat].users.clone();
    users.retain(|user| behind.contains(user));
    if users.is_empty() || !is_stored(module, cat, units)? {
        return Ok(());
    }
    let point = module.inserting_after(made);
    let whole = permute(module, alike, moved, &inverse(order))?;
    module.inserting_at(point);
    for user in users {
        module.replace_input_with(user, cat, Arg::Value(whole))?;
    }
    Ok(())
}

/// Has an op compute each piece of a cat it reads on its own, and joins what it
/// gives: the values that these are now.
fn compute_apart(
    module: &mut Module,
    alike: &mut Alike,
    op: OpId,
    cat: ValueId,
    joint: &Joint,
    behind: Vec<Joint>,
) -> Result<Vec<ValueId>> {
    let operation = module[op].clone();
    let point = module.inserting_before(op);
    let from_last = module.shape(cat).len() - joint.dim;
    let mut made = vec![vec![]; behind.len()];
    let pieces = joint.starts.len() - 1;
    for nth in 0..pieces {
        let mut own = operation.clone();
        let mut types = vec![];
        for (&result, joint) in operation.results.iter().zip(&behind) {
            let size = joint.starts[nth + 1] - joint.starts[nth];
            types.push(resized(&module[result].typ, joint.dim, size));
        }
        // That of the cat is its piece.
        let bounds = [joint.starts[nth], joint.starts[nth + 1]];
        take_parts(module, alike, &mut own, from_last, bounds)?;
        let sizes = types[0].shape().iter().map(|&size| Arg::Int(size));
        if [ops::VIEW, ops::RESHAPE, ops::EXPAND].contains(&own.target) {
            own.args.splice(1.., [Arg::List(sizes.collect())]);
        } else if let (ops::PAD, Some(Arg::List(pads))) = (own.target, own.args.get_mut(1)) {
            // The first piece has what stands ahead, the last what stands behind.
            let place = 2 * (from_last - 1);
            for (place, is_outer) in [(place, nth == 0), (place + 1, nth + 1 == pieces)] {
                if let Some(pad) = pads.get_mut(place).filter(|_| !is_outer) {
                    *pad = Arg::Int(0);
                }
            }
        }
        let node =
            module.create_node(own.target, own.args, own.kwargs, vec![], types, &own.name)?;
        for (nth, result) in module[node].results.clone().into_iter().enumerate() {
            hold_alike(module, alike, operation.results[nth], result);
            made[nth].push(Arg::Value(result));
        }
    }
    let mut wholes = vec![];
    for ((&result, pieces), joint) in operation.results.iter().zip(made).zip(behind) {
        let args = vec![Arg::List(pieces), Arg::Int(joint.dim as i64)];
        let (typ, name) = (module[result].typ.clone(), module[result].name.clone());
        let node = module.create_node(ops::CAT, args, IndexMap::new(), vec![], vec![typ], &name)?;
        let whole = module[node].results[0];
        hold_alike(module, alike, result, whole);
        module.replace_all_uses_with(result, whole)?;
        wholes.push(whole);
    }
    module.inserting_at(point);
    module.erase_node(op)?;
    Ok(wholes)
}

/// The type of an array with another size of one dim.
fn resized(typ: &Type, dim: usize, size: i64) -> Type {
    let mut shape = typ.shape().to_vec();
    shape[dim] = size;
    reshaped(typ, shape)
}

/// The elements of a value from the first of `bounds` to the second along a dim.
/// Of a cat they are those of its pieces.
fn slice(
    module: &mut Module,
    alike: &mut Alike,
    value: ValueId,
    dim: usize,
    [start, end]: [i64; 2],
) -> Result<ValueId> {
    if [start, end] == [0, module.shape(value)[dim]] {
        return Ok(value);
    }
    let typ = resized(&module[value].typ, dim, end - start);
    let (target, args) = match joined(module, value)?.filter(|(_, joint)| joint.dim == dim) {
        Some((pieces, Joint { starts, .. })) => {
            let mut parts = vec![];
            for (nth, piece) in pieces.into_iter().enumerate() {
                let bounds = [start.max(starts[nth]), end.min(starts[nth + 1])];
                if bounds[0] < bounds[1] {
                    let own = bounds.map(|bound| bound - starts[nth]);
                    parts.push(Arg::Value(slice(module, alike, piece, dim, own)?));
                }
            }
            if let [Arg::Value(part)] = parts[..] {
                return Ok(part);
            }
            (ops::CAT, vec![Arg::List(parts), Arg::Int(dim as i64)])
        }
        None => {
            let bounds = [dim as i64, start, end].map(Arg::Int);
            let args = std::iter::once(Arg::Value(value)).chain(bounds);
            (ops::SLICE, args.collect())
        }
    };
    let name = format!("{}_part", module[value].name);
    let node = module.create_node(target, args, IndexMap::new(), vec![], vec![typ], &name)?;
    let part = module[node].results[0];
    hold_alike(module, alike, value, part);
    Ok(part)
}

/// Has PyTorch hold a new value as it holds the one it is a part of, and notes what it is
/// made for.
fn hold_alike(module: &Module, alike: &mut Alike, whole: ValueId, part: ValueId) {
    let (whole, part) = (&module[whole].name, &module[part].name);
    if let Some(dtype) = alike.dtypes.get(whole).cloned() {
        alike.dtypes.insert(part.clone(), dtype);
    }
    let first = alike.made_for.get(whole).unwrap_or(whole).clone();
    alike.made_for.insert(part.clone(), first);
}
