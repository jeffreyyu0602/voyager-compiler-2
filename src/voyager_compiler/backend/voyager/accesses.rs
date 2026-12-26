//! What an operation reads and writes in the scratchpad, and on which unit:
//! what sync orders and the check of the waits looks at.
use crate::codegen::bufferize::DispatchUnits;
use crate::codegen::ir::module::{fail, Arg, Module, OpId, Operation, Result, Source, Space};
use crate::codegen::ir::module::{Type, ValueId};
use crate::codegen::ir::ops::{self, is_written, Target};
use crate::codegen::ir::views::{is_view, keeps_order};
use crate::codegen::plan::Units;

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

/// The ops of the matrix units.
const MATRIX_OPS: [Target; 7] = [
    ops::LINEAR,
    ops::MATMUL,
    ops::CONV2D,
    ops::LINEAR_MX,
    ops::MATMUL_MX,
    ops::CONV2D_MX,
    ops::SPMM_CSR,
];

/// The ops whose unit reads and writes the dims in the order in which they are
/// stored, the channels last: a `permute` right ahead of one or behind it says
/// that order, and moves nothing.
const ORDERED: [Target; 6] = [
    ops::CONV2D,
    ops::CONV2D_MX,
    ops::MAX_POOL2D,
    ops::AVG_POOL2D,
    ops::ADAPTIVE_AVG_POOL2D,
    ops::ADAPTIVE_AVG_POOL2D_,
];

/// Whether an op of a dispatch does nothing: it gives its operand another name or
/// shape, or says in which order a unit reads or writes. Ahead of a product, a
/// `permute` says that its operand is stored along the reduction: no unit moves
/// elements between a decode and the product.
pub fn only_names(module: &Module, op: &Operation) -> Result<bool> {
    if !is_view(op.target) {
        return Ok(false);
    }
    let is_read = |user: &OpId| {
        let user = module[*user].target;
        ORDERED.contains(&user) || MATRIX_OPS.contains(&user)
    };
    let users = &module[op.results[0]].users;
    let is_ahead = !users.is_empty() && users.iter().all(is_read);
    let is_order = op.target == ops::PERMUTE && (is_ahead || is_behind_ordered(module, op));
    Ok(is_order || keeps_order(module, op)?)
}

/// Whether an op is given the result of one of `ORDERED`.
pub fn is_behind_ordered(module: &Module, op: &Operation) -> bool {
    match module[op.all_input_values()[0]].source {
        Source::Result(maker) => ORDERED.contains(&module[maker].target),
        Source::Argument(_) => false,
    }
}

/// Whose counter an operation raises when it is done; None for one of the CPU,
/// which is done before the next one starts.
pub fn posts(module: &Module, units: &DispatchUnits, op: OpId) -> Result<Option<Agent>> {
    let operation = &module[op];
    let buffer = |name| Ok(module.buffer(operation.arg(name)?));
    Ok(match operation.target {
        ops::ASYNC_LOAD => Some(Agent::Load(buffer("dst")?)),
        ops::ASYNC_STORE => Some(Agent::Store(buffer("src")?)),
        ops::DISPATCH => Some(writer(module, op, units_of(module, units, op)?)?),
        _ => None,
    })
}

/// What an operation reads and then writes: for a dispatch, first on the matrix
/// units. Empty for one that touches no buffer in the scratchpad, or holds
/// others.
pub fn accesses(module: &Module, units: &DispatchUnits, op: OpId) -> Result<Vec<Access>> {
    let operation = &module[op];
    let agent = match operation.target {
        ops::DISPATCH => return dispatched(module, units, op),
        ops::FOR | ops::IF | ops::KERNEL | ops::ALLOC | ops::SUBVIEW => return Ok(vec![]),
        target if is_view(target) => return Ok(vec![]),
        _ => posts(module, units, op)?.unwrap_or(Agent::Cpu),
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

fn dispatched(module: &Module, units: &DispatchUnits, op: OpId) -> Result<Vec<Access>> {
    let operation = &module[op];
    let ins: Vec<ValueId> = operation.arg("ins")?;
    let region = &module[operation.regions[0]];
    let units = units_of(module, units, op)?;
    let matrix = matrix_op(module, op, units)?;
    let writer = writer(module, op, units)?;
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

/// An error if a dispatch multiplies codes, which only a matrix unit does, and
/// names none. The vector unit would wait for its operands then, but each unit
/// is held back by its own waits alone.
pub fn names_its_matrix_unit(module: &Module, units: &DispatchUnits, op: OpId) -> Result<()> {
    if matrix_op(module, op, units_of(module, units, op)?)?.is_some() {
        return Ok(());
    }
    let is_float = |v: &ValueId| match &module[*v].typ {
        Type::Tensor { dtype, .. } => matches!(&*dtype.0, "bfloat16" | "float32"),
        _ => false,
    };
    for &inner in &module[module[op].regions[0]].operations {
        let product = &module[inner];
        let is_product = MATRIX_OPS.contains(&product.target);
        if is_product && !product.all_input_values()[..2].iter().all(is_float) {
            let (name, product) = (&module[op].name, &product.name);
            return fail(format!(
                "{name}: no matrix unit is named, which multiplies the codes of {product} and \
                 has to wait for them"
            ));
        }
    }
    Ok(())
}

/// The units that run a dispatch.
pub fn units_of(module: &Module, units: &DispatchUnits, op: OpId) -> Result<Units> {
    let name = &module[op].name;
    match units.get(name) {
        Some(&units) if units != Units::default() => Ok(units),
        _ => fail(format!("{name}: no unit is told to run it")),
    }
}

/// The op of a dispatch that a matrix unit runs.
fn matrix_op(module: &Module, op: OpId, units: Units) -> Result<Option<OpId>> {
    if units.product.is_none() && !units.sparse {
        return Ok(None);
    }
    let mut inside = module[module[op].regions[0]].operations.iter();
    match inside.find(|&&op| MATRIX_OPS.contains(&module[op].target)) {
        Some(&found) => Ok(Some(found)),
        None => fail("a matrix unit is given no op of its own"),
    }
}

/// The unit that runs the last op of a dispatch and writes what it gives.
fn writer(module: &Module, op: OpId, units: Units) -> Result<Agent> {
    let matrix = matrix_op(module, op, units)?;
    let mut last = None;
    for &inner in &module[module[op].regions[0]].operations {
        if module[inner].target != ops::YIELD && !only_names(module, &module[inner])? {
            last = Some(inner);
        }
    }
    // The sparse unit gives its part to the vector unit.
    Ok(match matrix.is_some() && matrix == last && !units.sparse {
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
