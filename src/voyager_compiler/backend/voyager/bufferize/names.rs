//! The names of the ops, as the logs and `model.txt` tell them.
use crate::program::{BodyId, LayerId, Memory, OpId, OpKind, Pass, Program, Source, ValueId};
use std::collections::{HashMap, HashSet};

/// Behind the name of a layer: its main op with the ops fused to it.
const FUSED: &str = "_fused";

/// Gives each op of a nest a name no other op has: one that computes, and a
/// buffer in DRAM, after its layer; any other after what it does, numbered over
/// the whole program. In a branch of the model an op that computes goes without
/// the name of the layer. An op of the model outside the nests, an input and a
/// weight of the module keep their names; only an op of a branch whose name
/// another one has too gets a number, since a branch names its ops by itself.
pub fn name_ops(program: &mut Program) {
    let (mut nests, mut own) = (vec![], [vec![], vec![]]);
    sort_ops(program, 0, &mut nests, &mut own);
    let is_brought = |v: &ValueId| {
        let source = &program.values[*v].source;
        matches!(source, Source::Weight { brought, .. } if brought.is_some())
    };
    let given = (0..program.values.len()).filter(|&v| program.maker(v).is_none());
    let (brought, given): (Vec<_>, Vec<_>) = given.partition(is_brought);
    let own = own.concat();
    let made = own.iter().flat_map(|&op| &program[op].results).copied();
    let names = made.map(|v| &program.values[v].name);
    let names = names.chain(own.iter().map(|&op| &program[op].name));
    let given = given.into_iter().map(|v| &program.values[v].name);
    let mut told: HashSet<_> = given.cloned().collect();
    let mut naming = Naming {
        used: names.chain(&told).cloned().collect(),
        next: HashMap::new(),
        program,
    };
    for v in brought {
        let name = std::mem::take(&mut naming.program.values[v].name);
        naming.program.values[v].name = naming.take(name);
    }
    for (op, layer) in nests {
        naming.name(op, layer);
    }
    for op in own {
        naming.tell_apart(op, &mut told);
    }
}

/// Tells the ops of a body, and of the branches of the model in it, that are in
/// a nest but in no loop of it, with the layer they are named after, from the
/// model's own: those of the program's body, then those of the branches.
fn sort_ops(
    program: &Program,
    body: BodyId,
    nests: &mut Vec<(OpId, Option<LayerId>)>,
    own: &mut [Vec<OpId>; 2],
) {
    for &op in &program.bodies[body].order {
        if let Some(layer) = program.nest_of(op) {
            nests.push((op, Some(layer).filter(|_| body == 0)));
            continue;
        }
        own[usize::from(body != 0)].push(op);
        for side in program[op].bodies() {
            sort_ops(program, side, nests, own);
        }
    }
}

struct Naming<'a> {
    program: &'a mut Program,
    used: HashSet<String>,
    /// By name: the next number behind it.
    next: HashMap<String, usize>,
}

impl Naming<'_> {
    /// Numbers the name of an op of the model's own, and those of its results,
    /// that was told before.
    fn tell_apart(&mut self, op: OpId, told: &mut HashSet<String>) {
        let own = self.program[op].name.clone();
        let name = self.apart(own.clone(), told);
        for v in self.program[op].results.clone() {
            let value = self.program.values[v].name.clone();
            self.program.values[v].name = match value == own {
                true => name.clone(),
                false => self.apart(value, told),
            };
        }
        self.program[op].name = name;
    }
    fn apart(&mut self, name: String, told: &mut HashSet<String>) -> String {
        match told.insert(name.clone()) {
            true => name,
            false => self.number(base(&name)),
        }
    }

    fn name(&mut self, op: OpId, layer: Option<LayerId>) {
        let is = &self.program[op];
        let (kind, own) = (is.kind.clone(), is.name.clone());
        let name = match &kind {
            OpKind::Pass(pass) if pass.scratch.is_empty() => self.take(self.of_pass(pass, layer)),
            OpKind::Host { computes: true } => {
                self.take(self.of_computing(std::iter::once(&*is.target), false, &own, layer))
            }
            OpKind::Buffer { .. } if self.program.values[is.results[0]].memory == Memory::Dram => {
                self.take(match layer {
                    Some(layer) => format!("{}_{own}", self.layer_name(layer)),
                    None => own,
                })
            }
            _ => self.number(base(&own)),
        };
        self.program[op].name.clone_from(&name);
        let OpKind::Pass(pass) = kind else {
            for body in self.program[op].bodies().collect::<Vec<_>>() {
                self.name_body(body, layer);
            }
            return self.name_results(op, &name);
        };
        self.name_results(op, &name);
        // A dispatch that takes memory of its own is another op around it.
        let around = !pass.scratch.is_empty();
        let mut dispatched = name;
        if around {
            dispatched = self.take(self.of_pass(&pass, layer));
        }
        let alone = self.program.dispatched(&pass);
        for inner in self.program.bodies[pass.body].order.clone() {
            let own = &self.program[inner].name;
            let is_dispatched = alone == Some(inner);
            let name = match is_dispatched {
                true => dispatched.clone(),
                false => {
                    let base = base(own).to_owned();
                    self.number(&base)
                }
            };
            self.program[inner].name.clone_from(&name);
            if is_dispatched && !around {
                let results = self.program[inner].results.clone();
                for (v, same) in results.into_iter().zip(self.program[op].results.clone()) {
                    self.program.values[v].name = self.program.values[same].name.clone();
                }
            } else {
                self.name_results(inner, &name);
            }
        }
        if let OpKind::Pass(pass) = &mut self.program[op].kind {
            pass.name = dispatched;
        }
    }

    fn name_body(&mut self, body: BodyId, layer: Option<LayerId>) {
        for input in self.program.bodies[body].inputs.clone() {
            let base = base(&self.program.values[input].name).to_owned();
            self.program.values[input].name = self.number(&base);
        }
        for op in self.program.bodies[body].order.clone() {
            self.name(op, layer);
        }
    }

    /// A single result has the name of its op, those of a list count behind it.
    fn name_results(&mut self, op: OpId, name: &str) {
        let results = self.program[op].results.clone();
        let kind = &self.program[op].kind;
        let listed = matches!(kind, OpKind::Loop { .. } | OpKind::Unravel { .. });
        if let ([one], false) = (&results[..], listed) {
            self.program.values[*one].name = name.to_owned();
            return;
        }
        for (i, v) in results.into_iter().enumerate() {
            self.program.values[v].name = self.take(format!("{name}_{i}"));
        }
    }

    fn of_pass(&self, pass: &Pass, layer: Option<LayerId>) -> String {
        let ops = self.program.bodies[pass.body].order.iter();
        let targets = ops.map(|&op| &*self.program[op].target);
        let is_group = self.program.dispatched(pass).is_none();
        self.of_computing(targets, is_group, &pass.name, layer)
    }
    /// The name of an op, or of a group of them, that computes, `own` by itself.
    fn of_computing<'a>(
        &self,
        mut targets: impl Iterator<Item = &'a str>,
        group: bool,
        own: &str,
        layer: Option<LayerId>,
    ) -> String {
        let Some(layer) = layer else {
            return own.to_owned();
        };
        let main_op = &self.program.layers[layer].main_op;
        let layer = self.layer_name(layer);
        match (
            targets.any(|target| Some(target) == main_op.as_deref()),
            group,
        ) {
            (true, false) => layer.to_owned(),
            (true, true) => format!("{layer}{FUSED}"),
            _ => format!("{layer}_{own}"),
        }
    }
    fn layer_name(&self, layer: LayerId) -> &str {
        let name = &self.program.layers[layer].name;
        name.strip_suffix(FUSED).unwrap_or(name)
    }

    /// The wanted name, with a number behind it when it is taken.
    fn take(&mut self, wanted: String) -> String {
        match self.used.insert(wanted.clone()) {
            true => wanted,
            false => self.number(&wanted),
        }
    }
    /// This name with the next number behind it.
    fn number(&mut self, base: &str) -> String {
        let next = self.next.entry(base.to_owned()).or_insert(1);
        loop {
            let name = format!("{base}_{next}");
            *next += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}

/// A name without the number behind it.
fn base(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((base, number)) if number.parse::<u64>().is_ok() => base,
        _ => name,
    }
}
