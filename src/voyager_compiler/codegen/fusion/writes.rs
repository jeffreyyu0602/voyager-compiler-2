//! Which ops have to stay behind which since one of the two writes a buffer.
use crate::codegen::ir::module::{Arg, IdMap, IdSet, Module, OpId, ValueId};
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

/// The clones that something reads behind a write to what they copy: these have to be made
/// where they stand. Any other one is read as a view of what it copies.
pub fn clones_to_make(program: &Module, ops: &[OpId]) -> Vec<OpId> {
    let is_clone = |op: &OpId| program[*op].target == ops::CLONE;
    if !ops.iter().any(is_clone) {
        return vec![];
    }
    let buffers = Buffers::new(program, ops);
    let is_read_late = |clone: usize| {
        let copied = buffers.of(program[ops[clone]].all_input_values()[0]);
        // An update such as an `index_put` leaves what it is made of as it was, up to the copy
        // back into the buffer.
        let writes = |op: &OpId| {
            let operation = &program[*op];
            operation.target == ops::COPY_ && buffers.of(operation.all_input_values()[0]) == copied
        };
        let behind = &ops[clone + 1..];
        let Some(write) = behind.iter().position(writes) else {
            return false;
        };
        // The clone and the views of it.
        let mut names = HashSet::from([program[ops[clone]].results[0]]);
        behind.iter().enumerate().any(|(place, &op)| {
            if !read_by(program, op)
                .iter()
                .any(|value| names.contains(value))
            {
                return false;
            }
            if matches!(program.move_of(&program[op]), Ok(Some(Move::View))) {
                names.extend(&program[op].results);
                return false;
            }
            // The write has what it reads before it writes.
            place > write
        })
    };
    let places = (0..ops.len()).filter(|&place| is_clone(&ops[place]));
    places
        .filter(|&clone| is_read_late(clone))
        .map(|clone| ops[clone])
        .collect()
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
        let what = self.program.move_of(operation);
        let in_place = matches!(what, Ok(Some(Move::View | Move::Slice { .. })));
        match in_place {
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
