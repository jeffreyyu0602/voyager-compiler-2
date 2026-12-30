//! Which ops have to stay behind which since one of the two writes a buffer.
use crate::codegen::bufferize::parts::shown;
use crate::codegen::ir::module::{Arg, IdMap, IdSet, Module, OpId, Result, ValueId};
use crate::codegen::ir::ops::{self, is_written};
use crate::codegen::ir::views::Move;
use std::collections::{HashMap, HashSet};

/// By op of a region, those that have to run behind it because one of the two writes
/// a buffer that the other one reads or writes. `moves` has what the ops move. A view
/// reads nothing; those that read it are seen through it.
pub fn crossed(
    program: &Module,
    ops: &[OpId],
    moves: &IdMap<OpId, Move>,
) -> IdMap<OpId, Vec<OpId>> {
    let buffers = Buffers::new(program, ops);
    let mut writes: HashMap<Buffer, Vec<usize>> = HashMap::new();
    for (place, &op) in ops.iter().enumerate() {
        for value in buffers.written_by(op) {
            writes.entry(buffers.of(value)).or_default().push(place);
        }
    }
    let mut crossed: IdMap<OpId, Vec<OpId>> = IdMap::default();
    let runs = |&(_, op): &(usize, &OpId)| moves.get(op) != Some(&Move::View);
    for (place, &op) in ops.iter().enumerate().filter(runs) {
        for value in read_by(program, op) {
            // Those behind the next write wait for it.
            let written = writes.get(&buffers.of(value)).into_iter().flatten();
            let before = written.clone().take_while(|&&write| write < place).last();
            let next = written.clone().find(|&&write| write > place);
            if let Some(&write) = before {
                crossed.entry(ops[write]).or_default().push(op);
            }
            if let Some(&write) = next {
                crossed.entry(op).or_default().push(ops[write]);
            }
        }
    }
    crossed
}

/// Has what reads a `clone` read what it copies, unless something reads the clone behind a
/// write to that. The clones that are left are made where they stand.
pub fn drop_clones(program: &mut Module) -> Result<()> {
    for clone in program.walk(program.body) {
        if program[clone].target != ops::CLONE {
            continue;
        }
        let (copied, copy) = (
            program[clone].all_input_values()[0],
            program[clone].results[0],
        );
        if program[copied].typ != program[copy].typ || is_read_late(program, clone) {
            continue;
        }
        program.replace_all_uses_with(copy, copied)?;
        program.erase_node(clone)?;
    }
    Ok(())
}

/// Whether something reads a clone, or what lies in its memory, behind a write to what it
/// copies.
fn is_read_late(program: &Module, clone: OpId) -> bool {
    let ops = &program[program[clone].parent].operations;
    let buffers = Buffers::new(program, ops);
    let copied = buffers.of(program[clone].all_input_values()[0]);
    let mut seen = HashSet::from([program[clone].results[0]]);
    let mut is_written = false;
    ops.iter().skip_while(|&&op| op != clone).any(|&op| {
        let reads = read_by(program, op)
            .iter()
            .any(|value| seen.contains(value));
        if reads && lies_in_operand(program, op) {
            seen.extend(&program[op].results);
        } else if reads && is_written {
            return true;
        }
        // An op has what it reads before it writes. The copy back of an update is a write too,
        // though it has nothing left to do: a clone can stand between the two.
        let mut written = buffers.written_by(op);
        if program[op].target == ops::COPY_ {
            written.push(program[op].all_input_values()[0]);
        }
        is_written |= written.into_iter().any(|value| buffers.of(value) == copied);
        false
    })
}

/// Whether what an op gives can be read where its operand lies: a view but a clone, a slice or
/// a select.
fn lies_in_operand(program: &Module, op: OpId) -> bool {
    let operation = &program[op];
    let is_view = match program.move_of(operation) {
        Ok(Some(Move::View)) => operation.target != ops::CLONE,
        Ok(Some(Move::Slice { .. })) => true,
        _ => false,
    };
    is_view || matches!(shown(program, operation), Ok(Some(_)))
}

/// What holds elements that are read in place: a parameter, by its path, an input,
/// or what an op gives.
#[derive(PartialEq, Eq, Hash)]
enum Buffer<'a> {
    Parameter(&'a str),
    Value(ValueId),
}

struct Buffers<'a> {
    program: &'a Module,
    /// By result of an update that is copied back into the buffer it is an update of, that
    /// buffer: it is written in place. The update is an op such as an `index_put` into a
    /// cache, or a `cond` with such ones in its branches.
    updates: IdMap<ValueId, ValueId>,
    /// These copies, which have nothing left to do.
    copies: IdSet<OpId>,
}

impl<'a> Buffers<'a> {
    fn new(program: &'a Module, ops: &[OpId]) -> Self {
        let mut buffers = Self {
            program,
            updates: IdMap::default(),
            copies: IdSet::default(),
        };
        for &copy in ops.iter().filter(|&&op| program[op].target == ops::COPY_) {
            let [Arg::Value(target), Arg::Value(source), ..] = program[copy].args[..] else {
                continue;
            };
            let updates = buffers.updates_of(target, source);
            if !updates.is_empty() {
                let written = updates.into_iter().map(|update| (update, target));
                buffers.updates.extend(written);
                buffers.copies.insert(copy);
            }
        }
        buffers
    }

    /// The values between a buffer and what updates have made of it, `source`; none if it is
    /// made otherwise.
    fn updates_of(&self, target: ValueId, source: ValueId) -> Vec<ValueId> {
        let mut updates = vec![];
        let mut value = source;
        while self.of(value) != self.of(target) {
            let Some(op) = self.program.maker(value) else {
                return vec![];
            };
            let operation = &self.program[op];
            updates.push(value);
            if operation.is_update() {
                value = operation.all_input_values()[0];
            } else if operation.target == ops::IF {
                let nth = operation.results.iter().position(|&result| result == value);
                let branches = operation.regions.iter().map(|&region| {
                    let end = self.program[region].operations.last()?;
                    self.program[*end]
                        .named_values()
                        .get(nth?)
                        .map(|&(_, value)| value)
                });
                for given in branches {
                    let Some(given) = given else {
                        return vec![];
                    };
                    let inside = self.updates_of(target, given);
                    if inside.is_empty() && self.of(given) != self.of(target) {
                        return vec![];
                    }
                    updates.extend(inside);
                }
                return updates;
            } else {
                return vec![];
            }
        }
        updates
    }

    /// Where the elements of a value lie, seen through views and slices.
    fn of(&self, value: ValueId) -> Buffer<'a> {
        if let Some(&updated) = self.updates.get(&value) {
            return self.of(updated);
        }
        let Some(op) = self.program.maker(value) else {
            return Buffer::Value(value);
        };
        let operation = &self.program[op];
        if let (ops::GET_ATTR, [Arg::Str(path), ..]) = (operation.target, &operation.args[..]) {
            return Buffer::Parameter(path);
        }
        match lies_in_operand(self.program, op) {
            true => self.of(operation.all_input_values()[0]),
            false => Buffer::Value(value),
        }
    }

    /// The values in whose memory an op writes, also inside its regions.
    fn written_by(&self, op: OpId) -> Vec<ValueId> {
        let operation = &self.program[op];
        if self.copies.contains(&op) {
            return vec![];
        }
        let arguments = operation.target.schema().arguments.iter();
        let written = arguments.filter(|argument| is_written(&argument.alias));
        let written: HashSet<&str> = written.map(|argument| &*argument.name).collect();
        let own = operation.named_values().into_iter();
        let own = own.filter(|(name, _)| written.contains(name));
        let updated = operation.results.iter();
        let updated = updated.filter_map(|value| self.updates.get(value)).copied();
        let mut values: Vec<ValueId> = own.map(|(_, value)| value).chain(updated).collect();
        let inner = operation
            .regions
            .iter()
            .flat_map(|&region| self.program.walk(region));
        for op in inner {
            values.extend(self.written_by(op));
        }
        values
    }
}

/// The values an op reads, also inside its regions.
pub fn read_by(program: &Module, op: OpId) -> Vec<ValueId> {
    let mut values = program[op].all_input_values();
    let regions = program[op].regions.iter();
    let inner = regions.flat_map(|&region| program.walk(region));
    values.extend(inner.flat_map(|op| program[op].all_input_values()));
    values
}
