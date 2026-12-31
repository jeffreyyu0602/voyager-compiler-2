//! What the programs of the same model that were fused before store (rules 1.1 and 2.7).
//!
//! Weights that one of them stores joined are read as windows of what it stores. Here the
//! later program is rewritten to do so, before anything else: `w` becomes
//! `joined[:, 0:256]`, or for weights that come by turns `joined` seen in turns, sliced
//! and seen as `w` again. That these windows are the same stack again, or that a weight
//! stands alone, follows from the program then (`stack`).
use super::commit::Derived;
use super::shape::{ints, with_shape};
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{fail, Arg, Module, OpId, Result, Type, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub struct Earlier {
    /// The paths of the parameters that they read.
    pub stored: HashSet<String>,
    /// Those of them that are made of others.
    pub joined: Vec<Derived>,
}

/// Has a program read the parameters that are only stored joined as windows of these.
///
/// * `contents`: by path of a constant, what tells its contents from others'.
pub fn read_joined(
    program: &mut Module,
    dtypes: &mut Dtypes,
    earlier: &Earlier,
    contents: &HashMap<String, String>,
) -> Result<()> {
    let is_same = |one: &String, other: &String| {
        let known = contents.get(one);
        one == other || known.is_some() && known == contents.get(other)
    };
    // The programs know a parameter by its name, so no window of another one takes it.
    for joined in &earlier.joined {
        program.reserve_name(&joined.path);
    }
    for joined in &earlier.joined {
        let join = Join::read(&joined.module)?;
        for op in program.walk(program.body) {
            let [Arg::Str(path)] = &program[op].args[..] else {
                continue;
            };
            let is_joined = program[op].target == ops::GET_ATTR && !earlier.stored.contains(path);
            let mut windows: Vec<&Window> = join.windows.iter().collect();
            windows.retain(|window| is_joined && is_same(&window.path, path));
            if !windows.is_empty() {
                windows.sort_by_key(|window| window.start);
                // One that several linears read stands there several times.
                let mut end = 0;
                windows.retain(|window| {
                    let is_next = window.start == end;
                    end += if is_next { join.elements(window) } else { 0 };
                    is_next
                });
                join.replace(program, dtypes, op, &joined.path, &windows)?;
            }
        }
    }
    Ok(())
}

/// A piece of a joined parameter that is one of the model's, or a part of one.
struct Window {
    path: String,
    /// Its first element in that parameter, along the joined dim.
    start: i64,
    /// Its first element in the joined one, of each turn if they come by turns.
    place: i64,
    length: i64,
}

struct Join {
    typ: Type,
    dim: usize,
    /// The elements of one turn of all pieces; None if they follow each other.
    turn: Option<i64>,
    windows: Vec<Window>,
}

impl Join {
    /// Reads what `stack` wrote.
    fn read(module: &Module) -> Result<Self> {
        let function = module[module[module.body].operations[0]].regions[0];
        let end = module[function].operations.last();
        let given = end.map(|&end| module[end].all_input_values());
        let whole = given.and_then(|given| given.first().copied());
        let Some(whole) = whole else {
            return fail("a joined parameter is one value");
        };
        let cat = ahead(module, whole, ops::RESHAPE);
        let maker = module.maker(cat).map(|op| &module[op]);
        let Some(maker) = maker.filter(|op| op.target == ops::CAT) else {
            return fail("a joined parameter is a cat");
        };
        let is_by_turns = cat != whole;
        let along = maker.arg::<i64>("dim")? as usize;
        let turn = is_by_turns.then(|| module.shape(cat)[along]);
        let mut windows = vec![];
        let mut place = 0;
        for piece in maker.arg::<Vec<ValueId>>("tensors")? {
            let own = ahead(module, piece, ops::RESHAPE);
            let source = ahead(module, own, ops::SLICE);
            let start = match module.maker(own).map(|op| module.move_of(&module[op])) {
                Some(Ok(Some(Move::Slice { start, .. }))) => start,
                _ => 0,
            };
            let length = module.shape(piece)[along];
            let read = module.maker(source).map(|op| &module[op].args[..]);
            if let Some([Arg::Str(path)]) = read {
                windows.push(Window {
                    path: path.clone(),
                    start,
                    place,
                    length,
                });
            }
            place += length;
        }
        Ok(Self {
            typ: module[whole].typ.clone(),
            dim: along - usize::from(is_by_turns),
            turn,
            windows,
        })
    }

    /// How many elements of its parameter a window has, along the joined dim: in all turns.
    fn elements(&self, window: &Window) -> i64 {
        let turns = self
            .turn
            .map_or(1, |turn| self.typ.shape()[self.dim] / turn);
        window.length * turns
    }

    /// Has the readers of the parameter that `op` reads get these windows of the joined
    /// one, `path`.
    fn replace(
        &self,
        program: &mut Module,
        dtypes: &mut Dtypes,
        op: OpId,
        path: &str,
        windows: &[&Window],
    ) -> Result<()> {
        let old = program[op].results[0];
        let own_shape = program.shape(old).to_vec();
        let held = dtypes.get(&program[old].name).cloned();
        program.add_parameter(path, self.typ.clone(), None)?;
        program.claim_name(path);
        let outer = program.inserting_before(op);
        let mut create = |target: Target, args: Vec<Arg>, shape: Option<Vec<i64>>| {
            let types = shape.map(|shape| with_shape(&self.typ, shape));
            let types = types.into_iter().collect();
            let made = program.create_node(target, args, IndexMap::new(), vec![], types, path)?;
            let made = program[made].results[0];
            if let Some(held) = &held {
                dtypes.insert(program[made].name.clone(), held.clone());
            }
            Ok(made)
        };
        let mut seen = create(ops::GET_ATTR, vec![Arg::Str(path.into())], None)?;
        let mut shape = self.typ.shape().to_vec();
        let along = self.dim + usize::from(self.turn.is_some());
        if let Some(turn) = self.turn {
            shape.splice(self.dim..=self.dim, [shape[self.dim] / turn, turn]);
            let args = vec![Arg::Value(seen), ints(&shape)];
            seen = create(ops::RESHAPE, args, Some(shape.clone()))?;
        }
        let mut pieces = vec![];
        for window in windows {
            shape[along] = window.length;
            let end = window.place + window.length;
            let bounds = [along as i64, window.place, end, 1].map(Arg::Int);
            let args = [&[Arg::Value(seen)][..], &bounds].concat();
            let mut piece = create(ops::SLICE, args, Some(shape.clone()))?;
            if self.turn.is_some() {
                let mut own = shape.clone();
                own.splice(self.dim..=along, [shape[self.dim] * window.length]);
                let args = vec![Arg::Value(piece), ints(&own)];
                piece = create(ops::RESHAPE, args, Some(own))?;
            }
            pieces.push(Arg::Value(piece));
        }
        let mut whole = pieces[0].values()[0];
        let mut shape = self.typ.shape().to_vec();
        shape[self.dim] = windows.iter().map(|window| self.elements(window)).sum();
        if pieces.len() > 1 {
            let args = vec![Arg::List(pieces), Arg::Int(self.dim as i64)];
            whole = create(ops::CAT, args, Some(shape.clone()))?;
        }
        if shape != own_shape {
            // A constant of another shape can have the same contents, as zeros do.
            let args = vec![Arg::Value(whole), ints(&own_shape)];
            whole = create(ops::RESHAPE, args, Some(own_shape))?;
        }
        program.replace_all_uses_with(old, whole)?;
        program.erase_node(op)?;
        program.inserting_at(outer);
        Ok(())
    }
}

/// What `value` is made of by an op of this kind, or itself.
pub fn ahead(module: &Module, value: ValueId, target: Target) -> ValueId {
    let maker = module
        .maker(value)
        .filter(|&op| module[op].target == target);
    maker.map_or(value, |op| module[op].all_input_values()[0])
}
