//! Writes the ops of a loop nest, each into the innermost body that is open,
//! and the arithmetic the CPU does on its indices.
//!
//! A body holds each number once: asked for again, it is the one already there,
//! by whatever arithmetic it was come to. The numbers of the bodies around are
//! plain operands to a branch, which works out again what it needs of them. One
//! that is always the same is written all the same, and told as a constant where
//! another op takes it. A number, window or view that nothing reads is dropped
//! when its body closes.
use crate::program::{
    Arg, Args, Arithmetic, Bank, Body, BodyId, Dtype, LayerId, Memory, Op, OpId, OpKind, Program,
    Source, Value, ValueId,
};
use crate::refusal::Refusal;
use indexmap::IndexSet;
use std::collections::HashSet;
use std::ops::Range;

/// A number or a condition: known now, or computed by the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    Int(i64),
    Bool(bool),
    Value(ValueId),
}
impl From<Scalar> for Arg {
    fn from(scalar: Scalar) -> Self {
        match scalar {
            Scalar::Int(n) => Self::Int(n),
            Scalar::Bool(b) => Self::Bool(b),
            Scalar::Value(v) => Self::Value(v),
        }
    }
}

/// How a number follows from others, written in one way: equal numbers have
/// equal forms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Form {
    /// One its body is given, or that is no index arithmetic.
    Given(ValueId),
    Truth(bool),
    /// Forms, each with its factor, and a constant.
    Sum(Vec<(FormId, i64)>, i64),
    Quotient(FormId, i64),
    Remainder(FormId, i64),
    /// All of, or any of, some conditions.
    Joined(Arithmetic, Vec<FormId>),
    Other(Arithmetic, Vec<FormId>),
}
type FormId = usize;

/// The value of `alloc`'s argument `space` for a buffer on chip.
const ON_CHIP: i64 = 2;
const IN_DRAM: i64 = 3;

/// The dtypes of a tensor.
#[derive(Clone, Copy)]
pub struct Types {
    pub computed_as: Dtype,
    pub stored_as: Dtype,
}

/// Memory on chip for one tile, or for several in turn.
pub struct Room<'a> {
    pub tile: &'a [i64],
    pub slots: Option<i64>,
    pub types: Types,
    pub bank: Option<Bank>,
    /// Elements behind each tile that a unit writes over.
    pub spare: i64,
}

/// A body being written.
#[derive(Default)]
struct Open {
    order: Vec<OpId>,
    /// The numbers it has, and those it reads from around it.
    numbers: Vec<(FormId, ValueId)>,
}

/// Writes one nest.
pub struct Index<'a> {
    pub program: &'a mut Program,
    /// The innermost last; the first is the program's own.
    open: Vec<Open>,
    forms: IndexSet<Form>,
    /// Of the kernel, for the ops outside its loop.
    layer: Option<LayerId>,
}

impl<'a> Index<'a> {
    pub fn new(program: &'a mut Program, layer: Option<LayerId>) -> Self {
        Self {
            program,
            open: vec![Open::default()],
            forms: IndexSet::new(),
            layer,
        }
    }

    /// The ops of the program's own body, which makes these results.
    pub fn finish(mut self, results: &[ValueId]) -> Vec<OpId> {
        let results: Vec<_> = results.iter().map(|&v| Arg::Value(v)).collect();
        self.close(&results)
    }

    fn body(&mut self) -> &mut Open {
        // One is open until `finish`.
        let last = self.open.len() - 1;
        &mut self.open[last]
    }

    /// Adds an op to no body.
    pub fn add(&mut self, kind: OpKind, target: &str, args: Args, made: Vec<Value>) -> OpId {
        let name = target.split('.').nth(1).unwrap_or(target).to_owned();
        let op = Op {
            kind,
            target: target.to_owned(),
            args,
            results: vec![],
            name,
            of: None,
            outlier_rate: 0.,
            float_cast: false,
            layer: self.layer.filter(|_| self.open.len() == 1),
        };
        self.program.add(op, made)
    }

    /// Puts an op behind the others of the open body.
    pub fn put(&mut self, op: OpId) {
        self.body().order.push(op);
    }

    /// Writes an op whose kind its target and arguments tell.
    pub fn write(&mut self, target: &str, args: Args, made: Vec<Value>) -> Result<OpId, Refusal> {
        let kind = self.program.read_kind(target, &args)?;
        let op = self.add(kind, target, args, made);
        self.put(op);
        Ok(op)
    }

    /// The first op of the open body that computes what `op` would, if none of
    /// the tensors it reads is written since. Ops that run together count as
    /// writing all they read, as in the log.
    pub fn same_work(&self, op: OpId) -> Option<OpId> {
        let program = &*self.program;
        let work = &program[op];
        let read: Vec<_> = work.operands().map(|v| self.viewed(v)).collect();
        let mut same = None;
        for &before in self.open.last()?.order.iter().rev() {
            let other = match &program[before].kind {
                OpKind::Pass(pass) => match program.bodies[pass.body].order[..] {
                    [alone] if pass.scratch.is_empty() => alone,
                    _ => before,
                },
                _ => before,
            };
            if (&program[other].target, &program[other].args) == (&work.target, &work.args) {
                same = Some(before);
            }
            if self.writes(other, &read) {
                break;
            }
        }
        same
    }

    /// Whether an op writes one of some tensors, or holds ops that read one.
    fn writes(&self, op: OpId, tensors: &[ValueId]) -> bool {
        let program = &*self.program;
        let any = |v: ValueId| tensors.contains(&self.viewed(v));
        match program[op].kind {
            OpKind::Insert | OpKind::Load(_) | OpKind::Store(_) => {
                matches!(program[op].args.get("dst"), &Arg::Value(into) if any(into))
            }
            _ => {
                let mut held = program[op]
                    .bodies()
                    .flat_map(|body| &program.bodies[body].order);
                held.any(|&op| program[op].operands().any(any) || self.writes(op, tensors))
            }
        }
    }

    /// The tensor whose elements a value shows.
    pub fn viewed(&self, mut value: ValueId) -> ValueId {
        while let Some(op) = self.program.maker(value) {
            let shows = matches!(self.program[op].kind, OpKind::Window { .. });
            match self.program[op].operands().next() {
                Some(source) if shows || self.program.is_alias(op) => value = source,
                _ => break,
            }
        }
        value
    }

    /// Whether an op of the open body writes this value into a buffer.
    pub fn is_stored(&self, value: ValueId) -> bool {
        let order = self.open.last().map_or(&[][..], |open| &open.order);
        order.iter().any(|&op| {
            let op = &self.program[op];
            op.kind == OpKind::Insert && op.operands().next() == Some(value)
        })
    }

    /// Writes a buffer in DRAM, which from now on holds `value`.
    pub fn allocate(&mut self, value: ValueId, shape: Vec<i64>, types: Types) {
        let Types {
            computed_as,
            stored_as,
        } = types;
        let args = Args::positional([
            ("size", Arg::ints(&shape)),
            ("dtype", Arg::Dtype(computed_as)),
        ])
        .or_default("space", Arg::Int(IN_DRAM))
        .or_default("num_slots", Arg::Int(0));
        let kind = OpKind::Buffer {
            slots: 0,
            bank: None,
            spare: 0,
        };
        let op = self.add(kind, "voyager.alloc.default", args, vec![]);
        self.put(op);
        self.program[op].results = vec![value];
        let value = &mut self.program.values[value];
        *value = Value {
            name: std::mem::take(&mut value.name),
            shape,
            computed_as,
            stored_as,
            source: Source::Op(op),
            memory: Memory::Dram,
        };
    }

    /// Writes a buffer on chip.
    pub fn allocate_tile(&mut self, room: Room) -> ValueId {
        let mut args = vec![
            ("size", Arg::ints(room.tile)),
            ("dtype", Arg::Dtype(room.types.computed_as)),
            ("space", Arg::Int(ON_CHIP)),
        ];
        args.extend(room.slots.map(|slots| ("num_slots", Arg::Int(slots))));
        let mut args = Args::positional(args);
        if room.slots.is_none() {
            args = args.or_default("num_slots", Arg::Int(0));
        }
        let kind = OpKind::Buffer {
            slots: room.slots.unwrap_or(0),
            bank: room.bank,
            spare: room.spare,
        };
        let made = Value {
            name: "alloc".to_owned(),
            shape: room.slots.iter().chain(room.tile).copied().collect(),
            computed_as: room.types.computed_as,
            stored_as: room.types.stored_as,
            source: Source::Input,
            memory: Memory::Chip,
        };
        let op = self.add(kind, "voyager.alloc.default", args, vec![made]);
        self.put(op);
        self.program[op].results[0]
    }

    /// The one element of a tensor as a number.
    pub fn read(&mut self, tensor: ValueId) -> Result<Scalar, Refusal> {
        let args = Args::positional([("self", Arg::Value(tensor))]);
        let made = vec![number("_local_scalar_dense", false)];
        let op = self.write("aten._local_scalar_dense.default", args, made)?;
        Ok(Scalar::Value(self.program[op].results[0]))
    }

    /// Has the CPU compute an op on whole tensors. Its result is as `like`.
    pub fn compute_whole(
        &mut self,
        target: &str,
        args: Args,
        like: ValueId,
    ) -> Result<ValueId, Refusal> {
        let made = Value {
            memory: Memory::Unplaced,
            ..self.program.values[like].clone()
        };
        let kind = self.program.read_kind(target, &args)?;
        let computes = kind.computes();
        let op = self.add(OpKind::Host { computes }, target, args, vec![made]);
        self.put(op);
        Ok(self.program[op].results[0])
    }

    /// Writes a value into a tile.
    pub fn insert(&mut self, value: ValueId, into: ValueId) -> Result<(), Refusal> {
        let args = [("src", Arg::Value(value)), ("dst", Arg::Value(into))];
        self.write("voyager.insert.default", Args::positional(args), vec![])?;
        Ok(())
    }

    /// The result of a window or a view.
    fn seen(&mut self, target: &str, args: Args, shape: &[i64]) -> Result<ValueId, Refusal> {
        let source = args.values().next().map_or(0, |(_, v)| v);
        let made = Value {
            shape: shape.to_vec(),
            ..self.program.values[source].clone()
        };
        let op = self.write(target, args, vec![made])?;
        Ok(self.program[op].results[0])
    }

    /// A part of a tensor. `dropped` is the dim of one element that it leaves out.
    pub fn window(
        &mut self,
        source: ValueId,
        starts: &[Scalar],
        sizes: &[i64],
        steps: &[i64],
        dropped: Option<usize>,
    ) -> Result<ValueId, Refusal> {
        let kept = sizes.iter().enumerate();
        let kept = kept.filter(|&(dim, _)| Some(dim) != dropped);
        let shape: Vec<_> = kept.map(|(_, &size)| size).collect();
        let starts = starts
            .iter()
            .map(|&start| self.told(start).into())
            .collect();
        let mut args = vec![
            ("source", Arg::Value(source)),
            ("offsets", Arg::List(starts)),
            ("sizes", Arg::ints(sizes)),
            ("strides", Arg::ints(steps)),
        ];
        args.extend(dropped.map(|dim| ("squeeze_dim", Arg::ints(&[dim as i64]))));
        let mut args = Args::positional(args);
        if dropped.is_none() {
            args = args.or_default("squeeze_dim", Arg::ints(&[]));
        }
        self.seen("voyager.subview.default", args, &shape)
    }

    /// Has `value` show a tensor in the shape it has.
    pub fn show(&mut self, source: ValueId, value: ValueId) {
        let shape = Arg::ints(self.program.shape(value));
        let args = Args::positional([("self", Arg::Value(source)), ("shape", shape)]);
        let op = self.add(OpKind::View, "aten.reshape.default", args, vec![]);
        self.put(op);
        self.program[op].results = vec![value];
        self.program.values[value].source = Source::Op(op);
        self.program.values[value].memory = self.program.values[source].memory;
    }

    /// A tensor in another shape.
    pub fn view(&mut self, source: ValueId, shape: &[i64]) -> Result<ValueId, Refusal> {
        let args = [("self", Arg::Value(source)), ("shape", Arg::ints(shape))];
        self.seen("aten.reshape.default", Args::positional(args), shape)
    }

    /// Writes in a branch what happens only if a condition holds.
    pub fn when(
        &mut self,
        condition: Scalar,
        act: impl FnOnce(&mut Self) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        self.either(condition, act, |_| Ok(()))
    }

    /// Writes in a branch what happens if a condition holds, and what if not.
    pub fn either(
        &mut self,
        condition: Scalar,
        act: impl FnOnce(&mut Self) -> Result<(), Refusal>,
        otherwise: impl FnOnce(&mut Self) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        let Scalar::Value(_) = condition else {
            return match condition {
                Scalar::Bool(false) => otherwise(self),
                _ => act(self),
            };
        };
        self.open.push(Open::default());
        act(self)?;
        let yes = self.close(&[]);
        let yes = self.add_body(yes, vec![], vec![]);
        self.open.push(Open::default());
        otherwise(self)?;
        let no = self.close(&[]);
        let no = self.add_body(no, vec![], vec![]);
        let args = Args::positional([("predicate", condition.into())]);
        let op = self.add(OpKind::Branch { yes, no }, "cond", args, vec![]);
        self.put(op);
        Ok(())
    }

    /// Writes a loop over these steps. `step` takes the numbers the loop
    /// carries, first the step's own, and gives them to the next step.
    pub fn repeat(
        &mut self,
        steps: Range<i64>,
        carried: Vec<Scalar>,
        step: impl FnOnce(&mut Self, &[Scalar]) -> Result<Vec<Scalar>, Refusal>,
    ) -> Result<Vec<Scalar>, Refusal> {
        let first = self.program.values.len();
        let inputs: Vec<_> = (first..first + carried.len()).collect();
        let given = inputs.iter().map(|_| number("arg", false));
        self.program.values.extend(given);
        self.open.push(Open::default());
        let own: Vec<_> = inputs.iter().map(|&v| Scalar::Value(v)).collect();
        let next: Vec<Arg> = step(self, &own)?.into_iter().map(Arg::from).collect();
        let written = self.close(&next);
        let kind = OpKind::Loop {
            body: self.add_body(written, inputs, next),
            start: steps.start,
            end: steps.end,
            step: 1,
        };
        let made = carried.iter().map(|_| number("getitem", false)).collect();
        let carried = carried.into_iter().map(Arg::from).collect();
        let args = Args::positional([("carried", Arg::List(carried))]);
        let op = self.add(kind, "loop", args, made);
        self.put(op);
        let results = self.program[op].results.iter();
        Ok(results.map(|&v| Scalar::Value(v)).collect())
    }

    /// A body that holds these ops.
    pub fn add_body(
        &mut self,
        order: Vec<OpId>,
        inputs: Vec<ValueId>,
        results: Vec<Arg>,
    ) -> BodyId {
        self.program.bodies.push(Body {
            order,
            inputs,
            results,
        });
        self.program.bodies.len() - 1
    }

    /// The ops of the innermost body, without those whose results nothing reads
    /// though reading them is all there is to do.
    fn close(&mut self, results: &[Arg]) -> Vec<OpId> {
        let Some(Open { mut order, .. }) = self.open.pop() else {
            return vec![];
        };
        let mut read: HashSet<ValueId> = results.iter().filter_map(Arg::id).collect();
        // The log has the indices of the last step, behind a loop, even unread.
        let inner = !self.open.is_empty();
        order.reverse();
        order.retain(|&id| {
            let op = &self.program[id];
            let idle = match op.kind {
                OpKind::Number(_) | OpKind::Window { .. } | OpKind::View => true,
                OpKind::Unravel { .. } => inner,
                _ => false,
            };
            let kept = !idle || op.results.iter().any(|v| read.contains(v));
            if kept {
                read.extend(self.program.reads(id));
            }
            kept
        });
        order.reverse();
        order
    }
}

/// A number of the CPU, or a condition.
pub fn number(name: &str, condition: bool) -> Value {
    let (dtype, bits) = if condition {
        ("bool", 1)
    } else {
        ("int64", 64)
    };
    let dtype = Dtype::new(dtype, bits).unwrap_or_default();
    Value {
        name: name.to_owned(),
        shape: vec![],
        computed_as: dtype,
        stored_as: dtype,
        source: Source::Input,
        memory: Memory::Number,
    }
}

/// The arithmetic.
impl Index<'_> {
    /// `a` and `b` taken together.
    pub fn number(&mut self, how: Arithmetic, a: Scalar, b: Scalar) -> Scalar {
        use Arithmetic::*;
        use Scalar::{Bool, Int};
        match (how, a, b) {
            (_, Int(a), Int(b)) => return compute(how, a, b),
            (Add | Sub, x, Int(0)) | (Add, Int(0), x) => return x,
            (Mul | FloorDiv, x, Int(1)) => return x,
            (Mul, _, Int(0)) | (Mod, _, Int(1)) => return Int(0),
            (And, x, Bool(true)) | (And, Bool(true), x) => return x,
            (Or, x, Bool(false)) | (Or, Bool(false), x) => return x,
            // A comparison names the constant last.
            (Less, Int(_), _) => return self.number(Greater, b, a),
            (Greater, Int(_), _) => return self.number(Less, b, a),
            _ => {}
        }
        self.compute(how, vec![a, b])
    }

    /// Both conditions; known when one never holds.
    pub fn both(&mut self, a: Scalar, b: Scalar) -> Scalar {
        match (a, b) {
            (Scalar::Bool(false), _) | (_, Scalar::Bool(false)) => Scalar::Bool(false),
            _ => self.number(Arithmetic::And, a, b),
        }
    }

    /// `count`, one higher if the condition holds.
    pub fn count_if(&mut self, condition: Scalar, count: Scalar) -> Scalar {
        if condition == Scalar::Bool(false) {
            return count;
        }
        let next = self.number(Arithmetic::Add, count, Scalar::Int(1));
        self.compute(Arithmetic::Select, vec![condition, next, count])
    }

    /// Writes the op, unless the body has its number.
    pub fn compute(&mut self, how: Arithmetic, operands: Vec<Scalar>) -> Scalar {
        let forms = operands.iter().map(|&x| self.form_of(x)).collect();
        let form = self.form(how, forms);
        if let Some(value) = self.known(form) {
            return Scalar::Value(value);
        }
        let names: &[&str] = match how {
            Arithmetic::Select => &["b", "t", "f"],
            _ => &["input", "other"],
        };
        let args = names.iter().zip(operands).map(|(&n, x)| (n, x.into()));
        let made = vec![number(how.function(), how.is_condition())];
        let op = self.add(
            OpKind::Number(how),
            how.function(),
            Args::positional(args),
            made,
        );
        self.put(op);
        let value = self.program[op].results[0];
        self.body().numbers.push((form, value));
        Scalar::Value(value)
    }

    /// One index per loop of these lengths, of the step `step`; the last loop
    /// is the fastest.
    pub fn unravel(&mut self, step: Scalar, lengths: &[i64]) -> Vec<Scalar> {
        let args = [
            ("linear", self.told(step).into()),
            ("basis", Arg::ints(lengths)),
        ];
        let args = Args::positional(args);
        let kind = OpKind::Unravel {
            lengths: lengths.to_vec(),
        };
        let made = lengths.iter().map(|_| number("getitem", false)).collect();
        let op = self.add(kind, "voyager.delinearize_index.default", args, made);
        self.put(op);
        let mut rest = self.form_of(step);
        let mut indices = vec![Scalar::Int(0); lengths.len()];
        for (at, &length) in lengths.iter().enumerate().rev().filter(|(_, &n)| n > 1) {
            let form = self.remainder(rest, length);
            rest = self.quotient(rest, length);
            let value = self.program[op].results[at];
            let known = self.known(form);
            if known.is_none() {
                self.body().numbers.push((form, value));
            }
            indices[at] = Scalar::Value(known.unwrap_or(value));
        }
        indices
    }

    /// A number as the argument of an op that is no arithmetic: a constant where
    /// it always is one. The arithmetic that says so stands as it is.
    pub fn told(&self, number: Scalar) -> Scalar {
        let mut numbers = self.open.iter().rev().flat_map(|body| &body.numbers);
        let form = numbers.find(|(_, value)| Scalar::Value(*value) == number);
        let constant = form.and_then(|&(form, _)| self.constant(form));
        constant.map_or(number, Scalar::Int)
    }

    /// The number of the open body with this form. Each that is a constant is
    /// one of its own.
    fn known(&self, form: FormId) -> Option<ValueId> {
        if self.constant(form).is_some() {
            return None;
        }
        let numbers = &self.open.last()?.numbers;
        let same = numbers.iter().find(|(other, _)| *other == form);
        same.map(|&(_, value)| value)
    }

    /// How an operand is computed, as far as the open body tells.
    fn form_of(&mut self, operand: Scalar) -> FormId {
        let value = match self.told(operand) {
            Scalar::Int(n) => return self.intern(Form::Sum(vec![], n)),
            Scalar::Bool(b) => return self.intern(Form::Truth(b)),
            Scalar::Value(value) => value,
        };
        let own = self.body().numbers.iter().find(|(_, v)| *v == value);
        if let Some(&(form, _)) = own {
            return form;
        }
        let form = self.intern(Form::Given(value));
        self.body().numbers.push((form, value));
        form
    }

    fn intern(&mut self, form: Form) -> FormId {
        self.forms.insert_full(form).0
    }

    fn form(&mut self, how: Arithmetic, operands: Vec<FormId>) -> FormId {
        match (how, &operands[..]) {
            (Arithmetic::Add, &[a, b]) => self.sum(a, 1, b, 1),
            (Arithmetic::Sub, &[a, b]) => self.sum(a, 1, b, -1),
            (Arithmetic::Mul, &[a, b]) => match (self.constant(a), self.constant(b)) {
                (_, Some(factor)) => self.sum(a, factor, b, 0),
                (Some(factor), _) => self.sum(b, factor, a, 0),
                _ => self.intern(Form::Other(how, operands)),
            },
            (Arithmetic::FloorDiv | Arithmetic::Mod, &[a, b]) => match self.constant(b) {
                Some(n) if how == Arithmetic::Mod => self.remainder(a, n),
                Some(n) => self.quotient(a, n),
                None => self.intern(Form::Other(how, operands)),
            },
            (Arithmetic::And | Arithmetic::Or, _) => {
                let mut all = vec![];
                // The condition that changes nothing.
                let idle = self.intern(Form::Truth(how == Arithmetic::And));
                for id in operands {
                    match &self.forms[id] {
                        Form::Joined(same, inner) if *same == how => all.extend(inner),
                        _ => all.push(id),
                    }
                }
                all.retain(|&id| id != idle);
                all.sort_unstable();
                all.dedup();
                match all[..] {
                    [] => idle,
                    [one] => one,
                    _ => self.intern(Form::Joined(how, all)),
                }
            }
            (_, &[a, b]) => match (self.constant(a), self.constant(b)) {
                (Some(a), Some(b)) => match compute(how, a, b) {
                    Scalar::Bool(holds) => self.intern(Form::Truth(holds)),
                    _ => self.intern(Form::Other(how, operands)),
                },
                _ => self.intern(Form::Other(how, operands)),
            },
            _ => self.intern(Form::Other(how, operands)),
        }
    }

    fn constant(&self, id: FormId) -> Option<i64> {
        match &self.forms[id] {
            Form::Sum(terms, n) if terms.is_empty() => Some(*n),
            _ => None,
        }
    }

    /// The terms and the constant a form adds up.
    fn terms(&self, id: FormId) -> (Vec<(FormId, i64)>, i64) {
        match &self.forms[id] {
            Form::Sum(terms, constant) => (terms.clone(), *constant),
            _ => (vec![(id, 1)], 0),
        }
    }

    fn sum(&mut self, a: FormId, times: i64, b: FormId, by: i64) -> FormId {
        let ((mut terms, first), (more, second)) = (self.terms(a), self.terms(b));
        terms.iter_mut().for_each(|(_, factor)| *factor *= times);
        for (id, factor) in more {
            match terms.iter_mut().find(|(other, _)| *other == id) {
                Some((_, own)) => *own += factor * by,
                None => terms.push((id, factor * by)),
            }
        }
        self.added_up(terms, first * times + second * by)
    }

    fn added_up(&mut self, mut terms: Vec<(FormId, i64)>, constant: i64) -> FormId {
        terms.retain(|&(_, factor)| factor != 0);
        terms.sort_unstable();
        match (&terms[..], constant) {
            (&[(id, 1)], 0) => id,
            _ => self.intern(Form::Sum(terms, constant)),
        }
    }

    /// Whole multiples of `n` leave the division.
    fn quotient(&mut self, id: FormId, n: i64) -> FormId {
        if n == 1 {
            return id;
        }
        if let Some(known) = self.constant(id) {
            return self.intern(Form::Sum(vec![], known.div_euclid(n)));
        }
        if let Form::Quotient(inner, m) = self.forms[id] {
            return self.intern(Form::Quotient(inner, m * n));
        }
        let (terms, constant) = self.terms(id);
        let (mut whole, rest): (Vec<_>, Vec<_>) = terms.into_iter().partition(|(_, f)| f % n == 0);
        whole.iter_mut().for_each(|(_, factor)| *factor /= n);
        let (outside, inside) = match constant % n {
            0 => (constant / n, 0),
            _ => (0, constant),
        };
        if !rest.is_empty() || inside != 0 {
            let rest = self.added_up(rest, inside);
            whole.push((self.intern(Form::Quotient(rest, n)), 1));
        }
        self.added_up(whole, outside)
    }

    fn remainder(&mut self, id: FormId, n: i64) -> FormId {
        if let Some(known) = self.constant(id) {
            return self.intern(Form::Sum(vec![], known.rem_euclid(n)));
        }
        let (terms, constant) = self.terms(id);
        if constant % n == 0 && terms.iter().all(|(_, factor)| factor % n == 0) {
            return self.intern(Form::Sum(vec![], 0));
        }
        self.intern(Form::Remainder(id, n))
    }
}

fn compute(how: Arithmetic, a: i64, b: i64) -> Scalar {
    use Arithmetic::*;
    Scalar::Bool(match how {
        Add => return Scalar::Int(a + b),
        Sub => return Scalar::Int(a - b),
        Mul => return Scalar::Int(a * b),
        FloorDiv => return Scalar::Int(a.div_euclid(b)),
        Mod => return Scalar::Int(a.rem_euclid(b)),
        Equal => a == b,
        NotEqual => a != b,
        Less => a < b,
        LessOrEqual => a <= b,
        Greater => a > b,
        GreaterOrEqual => a >= b,
        // Conditions are no integers.
        And | Or | Select => false,
    })
}
