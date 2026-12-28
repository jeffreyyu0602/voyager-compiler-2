//! What an operation reads and writes in the scratchpad, and on which unit:
//! what sync orders and the check of the waits looks at.
use super::dialect;
use crate::codegen::ir::module::{
    fail, Arg, Module, OpId, Operation, Result, Source, Space, ValueId,
};
use crate::codegen::ir::ops::{self, is_written};
use crate::codegen::ir::views::{is_view, keeps_order};
use crate::codegen::plan::{MatrixOpUnit, Units};

/// What runs on its own, in order: its operations are not ordered against each
/// other, but against those of the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Agent {
    /// The array, the matrix-vector unit and the sparse unit, which start
    /// together.
    Matrix,
    Vector,
    /// The copies into a buffer of the scratchpad, and those out of it.
    Load(ValueId),
    Store(ValueId),
    Cpu,
}

/// A read or a write of one slot of a buffer in the scratchpad.
#[derive(Clone, Debug, PartialEq)]
pub struct Access {
    pub agent: Agent,
    pub buffer: ValueId,
    /// How many slots the buffer has.
    pub slots: i64,
    /// None if the operation is given the buffer with all of them.
    pub slot: Option<Arg>,
    pub writes: bool,
}

/// The unit in the waits of a `voyager.dispatch` that is no matrix unit.
pub const VECTOR: &str = "vector";

/// Whether an op of a dispatch does nothing: it gives its operand another name or shape.
pub fn only_names(module: &Module, op: &Operation) -> Result<bool> {
    Ok(is_view(op.target) && keeps_order(module, op)?)
}

/// Whose counter an operation raises when it is done; None for one of the CPU,
/// which is done before the next one starts.
pub fn posts(module: &Module, op: OpId) -> Result<Option<Agent>> {
    let operation = &module[op];
    let buffer = |name| Ok(module.buffer(operation.arg(name)?));
    Ok(match operation.target {
        ops::ASYNC_LOAD => Some(Agent::Load(buffer("dst")?)),
        ops::ASYNC_STORE => Some(Agent::Store(buffer("src")?)),
        ops::DISPATCH => Some(writer(module, op)?),
        _ => None,
    })
}

/// What an operation reads and then writes: for a dispatch, first on the matrix
/// units. Empty for one that touches no buffer in the scratchpad, or holds
/// others.
pub fn accesses(module: &Module, op: OpId) -> Result<Vec<Access>> {
    let operation = &module[op];
    let agent = match operation.target {
        ops::DISPATCH => return dispatched(module, op),
        ops::FOR | ops::IF | ops::KERNEL | ops::ALLOC | ops::SUBVIEW => return Ok(vec![]),
        target if is_view(target) => return Ok(vec![]),
        _ => posts(module, op)?.unwrap_or(Agent::Cpu),
    };
    let (mut reads, mut writes) = (vec![], vec![]);
    for (i, argument) in operation.target.schema().arguments.iter().enumerate() {
        let given = operation.args.get(i);
        let Some(arg) = given.or_else(|| operation.kwargs.get(&argument.name)) else {
            continue;
        };
        let written = is_written(&argument.alias);
        let into = if written { &mut writes } else { &mut reads };
        for value in arg.values() {
            let access = access(module, agent, value, written)?;
            into.extend(access.filter(|access| !into.contains(access)));
        }
    }
    reads.append(&mut writes);
    Ok(reads)
}

fn dispatched(module: &Module, op: OpId) -> Result<Vec<Access>> {
    let operation = &module[op];
    let ins: Vec<ValueId> = operation.arg("ins")?;
    let region = &module[operation.regions[0]];
    let matrix = matrix_op(module, op);
    let writer = writer(module, op)?;
    let mut found: [Vec<Access>; 2] = Default::default();
    let mut unread = ins.clone();
    for &inner in &region.operations {
        if module[inner].target == ops::YIELD || only_names(module, &module[inner])? {
            continue;
        }
        let (agent, found) = match matrix == Some(inner) {
            true => (Agent::Matrix, &mut found[0]),
            false => (Agent::Vector, &mut found[1]),
        };
        for value in module[inner].all_input_values() {
            let tensor = module.viewed(value);
            let Some(place) = region.arguments.iter().position(|&v| v == tensor) else {
                continue;
            };
            unread.retain(|&v| v != ins[place]);
            let read = access(module, agent, ins[place], false)?;
            found.extend(read.filter(|read| !found.contains(read)));
        }
    }
    if let Some(&unread) = unread.first() {
        let (name, unread) = (&operation.name, &module[unread].name);
        return fail(format!("{name}: none of its ops reads %{unread}"));
    }
    let found_by_writer = &mut found[usize::from(writer == Agent::Vector)];
    for (_, buffer) in operation.arg::<Vec<(&str, ValueId)>>("scratch")? {
        let Some(write) = access(module, writer, buffer, true)? else {
            return fail("scratch memory lies in the scratchpad");
        };
        let read = Access {
            writes: false,
            ..write.clone()
        };
        if !found_by_writer.contains(&read) {
            // Ahead of the writes.
            let reads = found_by_writer.iter().filter(|a| !a.writes).count();
            found_by_writer.insert(reads, read);
        }
        found_by_writer.push(write);
    }
    for out in operation.arg::<Vec<ValueId>>("outs")? {
        let Some(write) = access(module, writer, out, true)? else {
            return fail("a dispatch writes into the scratchpad");
        };
        if !found_by_writer.contains(&write) {
            found_by_writer.push(write);
        }
    }
    let [mut first, second] = found;
    first.extend(second);
    Ok(first)
}

/// The units that run a dispatch: a matrix op names its own, any other op that computes runs
/// on the vector unit, which also ends what the matrix-vector unit and the sparse unit start.
pub fn units_of(module: &Module, op: OpId) -> Result<Units> {
    let matrix = matrix_op(module, op);
    let mut units = Units {
        matrix_op: matrix.and_then(|matrix| dialect::unit_of(module[matrix].target)),
        sparse: matrix.is_some_and(|matrix| dialect::is_sparse(module[matrix].target)),
        vector: false,
    };
    units.vector = units.matrix_op != Some(MatrixOpUnit::Array) || units.sparse;
    for &inner in &module[module[op].regions[0]].operations {
        let inner_op = &module[inner];
        if inner_op.target.is_matrix() && Some(inner) != matrix {
            return fail(format!(
                "{}: no unit runs {}",
                module[op].name, inner_op.name
            ));
        }
        let computes = inner_op.target != ops::YIELD && !only_names(module, inner_op)?;
        units.vector |= computes && Some(inner) != matrix;
    }
    Ok(units)
}

/// The op of a dispatch that a matrix unit runs.
fn matrix_op(module: &Module, op: OpId) -> Option<OpId> {
    let mut inside = module[module[op].regions[0]].operations.iter();
    let found = inside.find(|&&op| dialect::unit_of(module[op].target).is_some());
    found.copied()
}

/// The unit that runs the last op of a dispatch and writes what it gives.
fn writer(module: &Module, op: OpId) -> Result<Agent> {
    let matrix = matrix_op(module, op);
    let mut last = None;
    for &inner in &module[module[op].regions[0]].operations {
        if module[inner].target != ops::YIELD && !only_names(module, &module[inner])? {
            last = Some(inner);
        }
    }
    // The sparse unit gives its part to the vector unit.
    let is_sparse = matrix.is_some_and(|matrix| dialect::is_sparse(module[matrix].target));
    Ok(match matrix.is_some() && matrix == last && !is_sparse {
        true => Agent::Matrix,
        false => Agent::Vector,
    })
}

/// None if `value` does not lie in the scratchpad.
fn access(module: &Module, agent: Agent, value: ValueId, writes: bool) -> Result<Option<Access>> {
    if module[value].typ.space() != Some(Space::Scratchpad) {
        return Ok(None);
    }
    let buffer = module.buffer(value);
    let slots = module.slots(buffer)?;
    let slot = match slots {
        1 => Some(Arg::Int(0)),
        _ => slot(module, value, buffer)?,
    };
    Ok(Some(Access {
        agent,
        buffer,
        slots,
        slot,
        writes,
    }))
}

/// The slot that a part of a buffer lies in: what the subview that leaves out
/// the dim of the slots starts at.
fn slot(module: &Module, part: ValueId, buffer: ValueId) -> Result<Option<Arg>> {
    let mut part = part;
    while part != buffer {
        let Source::Result(maker) = module[part].source else {
            break;
        };
        let maker = &module[maker];
        let source = maker.all_input_values()[0];
        if maker.target == ops::SUBVIEW && source == buffer {
            let (offsets, sizes): (Vec<&Arg>, Vec<i64>) =
                (maker.arg("offsets")?, maker.arg("sizes")?);
            return Ok((sizes[0] == 1).then(|| offsets[0].clone()));
        }
        part = source;
    }
    Ok(None)
}
