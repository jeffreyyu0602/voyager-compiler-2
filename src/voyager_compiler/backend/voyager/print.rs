//! A program with loop nests as text: `bufferized_pre_sync.log`.
//!
//! A line per op, `result<shape x dtype, memory> = op(arguments)`. A result that
//! is stored right away prints as the window it is stored in. The header of a
//! loop, a branch or a pass lists the outer values its body reads.
use crate::codegen::float_text;
use crate::program::{
    Arg, Body, BodyId, Memory, Op, OpId, OpKind, Pass, Program, Source, Step, ValueId,
};
use std::collections::{HashMap, HashSet};

pub fn text(program: &Program) -> String {
    let mut printer = Printer {
        program,
        readers: readers(program),
        in_group: false,
        depth: 1,
        out: String::from("graph {\n"),
    };
    printer.program();
    printer.out.push('}');
    printer.out
}

/// By value: how many ops and bodies read it by itself. A pass that returns all
/// an op gives does not.
fn readers(program: &Program) -> Vec<usize> {
    let mut readers = program.reader_counts();
    let whole = program
        .bodies
        .iter()
        .filter_map(|b| returned_whole(program, b));
    for &result in whole.flat_map(|op| &op.results) {
        readers[result] -= 1;
    }
    readers
}

/// The op of a pass's body whose several results are those of the pass.
fn returned_whole<'a>(program: &'a Program, body: &Body) -> Option<&'a Op> {
    let results: Vec<_> = body.results.iter().filter_map(Arg::id).collect();
    let op = &program[program.maker(*results.first()?)?];
    let several = results.len() > 1 && !matches!(op.kind, OpKind::Loop { .. });
    (several && op.results == results).then_some(op)
}

struct Printer<'a> {
    program: &'a Program,
    readers: Vec<usize>,
    /// In a group of ops, whose values pass from op to op without memory.
    in_group: bool,
    depth: usize,
    out: String,
}

impl Printer<'_> {
    fn line(&mut self, text: &str) {
        self.out.extend(std::iter::repeat_n("  ", self.depth));
        self.out.push_str(text);
        self.out.push('\n');
    }

    /// The program's own body, with its inputs and weights.
    fn program(&mut self) {
        let program = self.program;
        let stores = self.direct_stores(0);
        for step in program.steps() {
            match step {
                Step::Given(id) => self.given(id),
                Step::Op(op) => self.op(op, &stores),
            }
        }
        let results = self.arg(&Arg::List(program.main().results.clone()));
        self.line(&format!("return {results}"));
    }

    fn given(&mut self, id: ValueId) {
        let name = self.value(id);
        match &self.program.values[id].source {
            Source::Weight { path, .. } => self.line(&format!("{name} = get_attr {path}")),
            _ => self.line(&format!("arg {name}")),
        }
    }

    fn body(&mut self, id: BodyId) {
        let stores = self.direct_stores(id);
        self.depth += 1;
        for &op in &self.program.bodies[id].order {
            self.op(op, &stores);
        }
        self.depth -= 1;
    }

    /// Of each op of a body whose results are all stored by an op of their own
    /// that nothing else sees, in memory that is there before the op: where
    /// they are stored, first to last. Of each such store: nothing.
    fn direct_stores(&self, body: BodyId) -> HashMap<OpId, Vec<ValueId>> {
        let program = self.program;
        let order = &program.bodies[body].order;
        let place: HashMap<_, _> = order.iter().enumerate().map(|(i, &op)| (op, i)).collect();
        let mut stores: HashMap<OpId, Vec<(ValueId, ValueId, OpId)>> = HashMap::new();
        for &id in order {
            let op = &program[id];
            let mut operands = op.operands();
            let (OpKind::Insert, Some(from), Some(into)) =
                (&op.kind, operands.next(), operands.next())
            else {
                continue;
            };
            let maker = program
                .maker(from)
                .filter(|maker| place.contains_key(maker));
            if let Some(maker) = maker.filter(|_| self.readers[from] == 1) {
                stores.entry(maker).or_default().push((from, into, id));
            }
        }
        let mut direct = HashMap::new();
        for (maker, stores) in stores {
            let op = &program[maker];
            let names = matches!(
                op.kind,
                OpKind::Loop { .. } | OpKind::Buffer { .. } | OpKind::Window { .. }
            );
            let is_there = |into: ValueId| {
                let made = program.maker(into).and_then(|op| place.get(&op));
                made.is_none_or(|&made| made <= place[&maker])
            };
            let into = |result: &ValueId| {
                let store = stores.iter().find(|(from, ..)| from == result);
                store.map(|&(_, into, _)| into)
            };
            let stored: Vec<_> = op.results.iter().map_while(into).collect();
            let unread = |result: &ValueId| self.readers[*result] == 0;
            if names
                || program.is_alias(maker)
                || !op.results[stored.len()..].iter().all(unread)
                || !stored.iter().all(|&into| is_there(into))
            {
                continue;
            }
            direct.insert(maker, stored);
            direct.extend(stores.iter().map(|&(.., store)| (store, vec![])));
        }
        direct
    }

    fn op(&mut self, id: OpId, stores: &HashMap<OpId, Vec<ValueId>>) {
        let op = &self.program[id];
        let stored = stores.get(&id);
        if stored.is_some_and(Vec::is_empty) {
            return;
        }
        // A loop and an unraveled index give a list, even of one number.
        let listed = matches!(op.kind, OpKind::Loop { .. } | OpKind::Unravel { .. });
        let one = op.results.len() == 1 && !listed;
        let left = match stored {
            Some(into) => self.values(into),
            None if one => self.value(op.results[0]),
            None => op.name.clone(),
        };
        match &op.kind {
            OpKind::Loop {
                body,
                start,
                end,
                step,
            } => {
                let trip = match (start, step) {
                    (0, 1) => end.to_string(),
                    _ => format!("{start}:{end}:{step}"),
                };
                let inputs = &self.program.bodies[*body].inputs;
                let first = op.args.get("carried").items();
                let carried = inputs.iter().zip(first).map(|(&input, first)| {
                    let name = self.value(input);
                    format!("{name} = {}", self.bare(first))
                });
                let carried = carried.collect::<Vec<_>>().join(", ");
                let mut extra = self.outer(id);
                if !extra.is_empty() {
                    extra = format!(" extra({extra})");
                }
                self.line(&format!(
                    "{left} = loop trip=[{trip}] carried({carried}){extra} {{"
                ));
                self.body(*body);
                self.depth += 1;
                let results = &self.program.bodies[*body].results;
                let results = self.arg(&Arg::List(results.clone()));
                self.line(&format!("return {results}"));
                self.depth -= 1;
                self.line("}");
            }
            OpKind::Branch { yes, no } => {
                let predicate = self.arg(op.args.get("predicate"));
                let outer = self.outer(id);
                self.line(&format!("{left} = if {predicate} ({outer}) {{"));
                self.body(*yes);
                if !self.program.bodies[*no].order.is_empty() {
                    self.line(&format!("}} else ({outer}) {{"));
                    self.body(*no);
                }
                self.line("}");
            }
            OpKind::Pass(pass) => self.pass(id, pass, &left),
            _ => {
                let call = self.call(op);
                self.line(&format!("{left} = {call}"));
            }
        }
        if stored.is_none() && !one {
            for (i, &result) in op.results.iter().enumerate() {
                if self.readers[result] > 0 {
                    let name = self.value(result);
                    self.line(&format!("{name} = getitem({}, {i})", op.name));
                }
            }
        }
    }

    /// A dispatch prints as its one op, or as a group of them.
    fn pass(&mut self, id: OpId, pass: &Pass, left: &str) {
        let program = self.program;
        let (op, body) = (&program[id], &program.bodies[pass.body]);
        let mut works = program.prims(pass.body);
        let first = works.next();
        let group = works.next().is_some();
        if pass.scratch.is_empty() {
            match first {
                Some(only) if !group => {
                    let call = self.call(&program[only]);
                    self.line(&format!("{left} = {call}"));
                }
                _ => self.group(pass.body, left),
            }
            return;
        }
        let scratch = pass.scratch.iter().map(|(name, v)| {
            let value = self.value(*v);
            format!("{name}={value}")
        });
        let scratch = scratch.collect::<Vec<_>>().join(", ");
        let outer = self.outer(id);
        self.line(&format!(
            "{left} = with_scratch scratch={{{scratch}}} ({outer}) {{"
        ));
        let mut results: Vec<_> = body.results.iter().map(|v| self.arg(v)).collect();
        if group {
            let several = results.len() > 1;
            if !several {
                let made = body.results[0].id();
                let kind = made.map(|v| self.kind(v)).unwrap_or_default();
                results = vec![format!("{}{kind}", pass.name)];
            }
            self.depth += 1;
            self.group(pass.body, if several { &pass.name } else { &results[0] });
            for (i, result) in results.iter().enumerate().filter(|_| several) {
                self.line(&format!("{result} = getitem({}, {i})", pass.name));
            }
            self.depth -= 1;
        } else {
            self.body(pass.body);
        }
        if op.results.iter().any(|&v| self.readers[v] > 0) {
            self.depth += 1;
            self.line(&format!("return {}", listed(&results)));
            self.depth -= 1;
        }
        self.line("}");
    }

    fn group(&mut self, body: BodyId, left: &str) {
        self.line(&format!("{left} = fused {{"));
        self.in_group = true;
        self.body(body);
        let body = &self.program.bodies[body];
        let results = match returned_whole(self.program, body) {
            Some(op) => op.name.clone(),
            None => listed(&body.results.iter().map(|v| self.arg(v)).collect::<Vec<_>>()),
        };
        self.depth += 1;
        self.line(&format!("return {results}"));
        self.depth -= 1;
        self.in_group = false;
        self.line("}");
    }

    fn call(&self, op: &Op) -> String {
        let placed = op.args.by_place().iter().map(|(_, arg)| self.arg(arg));
        let named = op.args.by_name().iter();
        let named = named.map(|(name, arg)| format!("{name}={}", self.arg(arg)));
        let args = placed.chain(named).collect::<Vec<_>>().join(", ");
        format!("{}({args})", op.schema_name())
    }

    /// The outer values that the bodies of an op read.
    fn outer(&self, op: OpId) -> String {
        let own = &self.program[op];
        let given: HashSet<_> = own.operands().collect();
        let scratch = match &own.kind {
            OpKind::Pass(pass) => &pass.scratch[..],
            _ => &[],
        };
        let own = |v: &ValueId| given.contains(v) || scratch.iter().any(|(_, s)| s == v);
        let reads = self.program.reads(op).into_iter().filter(|v| !own(v));
        let reads = reads.map(|v| format!("{} = {}", self.value(v), self.program.values[v].name));
        reads.collect::<Vec<_>>().join(", ")
    }

    fn values(&self, values: &[ValueId]) -> String {
        let values = values.iter().map(|&v| self.value(v));
        values.collect::<Vec<_>>().join(", ")
    }

    fn value(&self, id: ValueId) -> String {
        format!("{}{}", self.program.values[id].name, self.kind(id))
    }

    /// The shape, dtype and memory of a tensor.
    fn kind(&self, id: ValueId) -> String {
        let value = &self.program.values[id];
        let memory = match value.memory {
            Memory::Number => return String::new(),
            Memory::Dram if !self.in_group => ", DRAM",
            Memory::Chip if !self.in_group => ", Scratchpad",
            _ => "",
        };
        let mut text = String::from("<");
        for length in &value.shape {
            text += &format!("{length}x");
        }
        if value.stored_as == value.computed_as {
            text += short(value.computed_as.name());
        } else {
            text += value.stored_as.name();
        }
        text + memory + ">"
    }

    fn arg(&self, arg: &Arg) -> String {
        match arg {
            Arg::Value(v) => self.value(*v),
            Arg::List(items) => {
                let items: Vec<_> = items.iter().map(|item| self.arg(item)).collect();
                format!("[{}]", items.join(", "))
            }
            other => self.bare(other),
        }
    }

    /// An argument as Python writes it, a value by its name alone.
    fn bare(&self, arg: &Arg) -> String {
        match arg {
            Arg::Value(v) => self.program.values[*v].name.clone(),
            Arg::None => "None".into(),
            Arg::Bool(true) => "True".into(),
            Arg::Bool(false) => "False".into(),
            Arg::Int(n) => n.to_string(),
            Arg::Float(x) if x.is_nan() => "nan".into(),
            Arg::Float(x) => float_text(*x),
            Arg::Text(text) => format!("'{text}'"),
            Arg::Dtype(dtype) => format!("torch.{}", dtype.name()),
            Arg::Torch { kind, name } if kind == "device" => format!("device(type='{name}')"),
            Arg::Torch { name, .. } => format!("torch.{name}"),
            Arg::Slice(range) => {
                let [start, stop, step] = &**range;
                let [start, stop, step] = [start, stop, step].map(|arg| self.bare(arg));
                format!("slice({start}, {stop}, {step})")
            }
            Arg::List(_) => self.arg(arg),
        }
    }
}

/// One result alone, several as a list.
fn listed(results: &[String]) -> String {
    match results {
        [one] => one.clone(),
        several => format!("[{}]", several.join(", ")),
    }
}

/// The short name of a dtype of PyTorch.
fn short(dtype: &str) -> &str {
    match dtype {
        "float64" => "f64",
        "float32" => "f32",
        "float16" => "f16",
        "bfloat16" => "bf16",
        "int64" => "i64",
        "int32" => "i32",
        "int16" => "i16",
        "int8" => "i8",
        "uint8" => "u8",
        other => other,
    }
}
