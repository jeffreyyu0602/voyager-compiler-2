//! Simplifies what loops carry and conditions give. A number that follows from
//! the step of a loop is computed from it, and what nobody reads is no longer
//! carried. In LLVM: `indvars`; in MLIR: the canonicalization of `scf.for` and
//! `scf.if`.
use super::bufferize::cleanup::clean;
use super::ir::module::{Arg, Module, OpId, RegionId, Result, Source, Type, ValueId};
use super::ir::numbers::{given_at_end, is_arithmetic, Numbers};
use super::ir::ops;
use indexmap::IndexMap;
use std::collections::HashSet;
use std::ops::Range;

pub fn simplify(module: &mut Module) -> Result<()> {
    compute_from_steps(module)?;
    clean(module)?;
    carry_only_what_is_read(module)
}

/// A number that an operation reads in a loop, as it follows from the step:
/// `constant` in the first steps, and from the step `from` on
/// `factor * step + offset`.
#[derive(Clone, Copy, Debug)]
struct Line {
    constant: i64,
    from: Option<i64>,
    factor: i64,
    offset: i64,
}

/// The line through the numbers of all steps so far, which come in order; None
/// once there is none.
struct Fit {
    line: Option<Line>,
    /// The step and the number before.
    last: (i64, i64),
    /// How many there were ahead of `from`, and from there on.
    before: usize,
    behind: usize,
}

impl Fit {
    fn new(step: i64, number: i64) -> Self {
        let line = Line {
            constant: number,
            from: None,
            factor: 0,
            offset: 0,
        };
        Self {
            line: Some(line),
            last: (step, number),
            before: 1,
            behind: 0,
        }
    }

    fn add(&mut self, step: i64, number: i64) {
        let Some(line) = &mut self.line else {
            return;
        };
        let (last_step, last) = std::mem::replace(&mut self.last, (step, number));
        match line.from {
            _ if step <= last_step => self.line = None,
            None if number == line.constant => self.before += 1,
            None => (line.from, line.offset, self.behind) = (Some(step), number, 1),
            Some(_) => {
                let (rise, run) = (number - last, step - last_step);
                if self.behind == 1 && rise % run == 0 {
                    line.factor = rise / run;
                    line.offset = number - line.factor * step;
                }
                if line.factor * step + line.offset != number {
                    self.line = None;
                }
                self.behind += 1;
            }
        }
    }

    fn line(&self, first_step: i64) -> Option<Line> {
        let mut line = self.line?;
        let Some(from) = line.from.filter(|_| self.before == 1) else {
            return Some(line);
        };
        if self.behind == 1 && from == first_step + 1 {
            // Of two steps.
            line.factor = line.offset - line.constant;
            line.offset = line.constant - line.factor * first_step;
        }
        if line.factor * first_step + line.offset == line.constant {
            line.from = Some(first_step);
        }
        Some(line)
    }
}

/// A number that an operation reads, at the steps of the loop it is in.
struct Watched {
    op: OpId,
    value: ValueId,
    step: Arg,
    fit: Steps,
}

enum Steps {
    None,
    /// The first one, and the line so far.
    Known(i64, Fit),
    Unknown,
}

impl Watched {
    fn see(&mut self, numbers: &Numbers) -> Result<()> {
        if matches!(self.fit, Steps::Unknown) {
            return Ok(());
        }
        let number = numbers.get(&Arg::Value(self.value))?;
        let Some(number) = number.map(|number| number.index()).transpose()? else {
            self.fit = Steps::Unknown;
            return Ok(());
        };
        let step = numbers.index(&self.step)?;
        match &mut self.fit {
            Steps::Known(_, fit) => fit.add(step, number),
            first => *first = Steps::Known(step, Fit::new(step, number)),
        }
        Ok(())
    }
}

/// Has a number that a loop carries, a condition gives, or that follows from
/// such ones, be computed from the step where it follows from it. All steps are
/// run to find that, so it holds on each.
fn compute_from_steps(module: &mut Module) -> Result<()> {
    let depend = depend_on_carried(module);
    let mut watched: Vec<Watched> = vec![];
    // By operation, which of these it reads.
    let mut places: Vec<Range<usize>> = vec![];
    for op in module.walk(module.body) {
        let step = loop_around(module, op).map(|body| Arg::Value(module[body].arguments[0]));
        let first = watched.len();
        watched.extend(
            to_compute(module, op, &depend)
                .into_iter()
                .map(|value| Watched {
                    op,
                    value,
                    step: step.clone().unwrap_or(Arg::Int(0)),
                    fit: Steps::None,
                }),
        );
        places.resize(places.len().max(op.index() + 1), 0..0);
        places[op.index()] = first..watched.len();
    }
    Numbers::default().follow(module, module.body, &mut |op, numbers| {
        for watched in &mut watched[places[op.index()].clone()] {
            watched.see(numbers)?;
        }
        Ok(())
    })?;
    for Watched { op, value, fit, .. } in watched {
        let Steps::Known(first_step, fit) = fit else {
            continue;
        };
        let Some(line) = fit.line(first_step) else {
            continue;
        };
        // The type of a part of a buffer says that its place is computed.
        let is_constant = line.from.is_none();
        if !(is_constant && module[op].target == ops::SUBVIEW) {
            let number = write(module, op, line, first_step)?;
            module.replace_input_with(op, value, number)?;
        }
    }
    Ok(())
}

/// The numbers `op` reads that are worth a look: what a loop carries or a
/// condition gives, and all that follows from it where it is put to use.
fn to_compute(module: &Module, op: OpId, depend: &HashSet<ValueId>) -> Vec<ValueId> {
    let operation = &module[op];
    if operation.target == ops::SCF_YIELD {
        return vec![];
    }
    let is_used = operation.results.is_empty();
    let mut read = operation.all_input_values();
    read.retain(|&v| {
        let is_carried = match module[v].source {
            Source::Argument(_) => true,
            Source::Result(op) => matches!(module[op].target, ops::FOR | ops::IF),
        };
        module[v].typ == Type::Index && depend.contains(&v) && (is_used || is_carried)
    });
    read
}

/// Writes the number ahead of `op`.
fn write(module: &mut Module, op: OpId, line: Line, first_step: i64) -> Result<Arg> {
    let Line {
        constant,
        from: Some(from),
        factor,
        offset,
    } = line
    else {
        return Ok(Arg::Int(line.constant));
    };
    let Some(body) = loop_around(module, op) else {
        return Ok(Arg::Int(constant));
    };
    let step = Arg::Value(module[body].arguments[0]);
    let point = module.inserting_before(op);
    let mut create = |target, args, name| -> Result<Arg> {
        let made = module.create_node(target, args, IndexMap::new(), vec![], vec![], name)?;
        Ok(Arg::Value(module[made].results[0]))
    };
    let mut number = match factor {
        0 => Arg::Int(offset),
        1 => step.clone(),
        _ => create(ops::MULI, vec![step.clone(), Arg::Int(factor)], "count")?,
    };
    if factor != 0 && offset != 0 {
        let (target, by) = match offset > 0 {
            true => (ops::ADDI, offset),
            false => (ops::SUBI, -offset),
        };
        number = create(target, vec![number, Arg::Int(by)], "count")?;
    }
    if from != first_step {
        let args = vec![Arg::Str("sge".into()), step, Arg::Int(from)];
        let begun = create(ops::CMPI, args, "begun")?;
        let args = vec![begun, number, Arg::Int(constant)];
        number = create(ops::SELECT, args, "count")?;
    }
    module.inserting_at(point);
    Ok(number)
}

/// The numbers that follow from what a loop carries, or a condition gives.
fn depend_on_carried(module: &Module) -> HashSet<ValueId> {
    let mut depend = HashSet::new();
    for op in module.walk(module.body) {
        let operation = &module[op];
        match operation.target {
            ops::FOR => {
                depend.extend(&module[operation.regions[0]].arguments[1..]);
                depend.extend(&operation.results);
            }
            ops::IF => depend.extend(&operation.results),
            _ => {
                let mut read = operation.all_input_values().into_iter();
                if is_arithmetic(&module[op]) && read.any(|v| depend.contains(&v)) {
                    depend.extend(&operation.results);
                }
            }
        }
    }
    depend
}

/// Drops what loops carry and conditions give for nobody but themselves.
fn carry_only_what_is_read(module: &mut Module) -> Result<()> {
    let read = read_values(module)?;
    let mut changed = vec![];
    // The inner ones first: the one around them is made anew behind them.
    for op in module.walk(module.body).into_iter().rev() {
        let operation = &module[op];
        if !matches!(operation.target, ops::FOR | ops::IF) {
            continue;
        }
        let first = usize::from(operation.target == ops::FOR);
        let is_read = |place: &usize| {
            let carried = module[operation.regions[0]].arguments.get(first + place);
            let carried = carried.filter(|_| operation.target == ops::FOR);
            read.contains(&operation.results[*place]) || carried.is_some_and(|v| read.contains(v))
        };
        let kept: Vec<_> = (0..operation.results.len()).filter(is_read).collect();
        if kept.len() < operation.results.len() {
            changed.push((op, kept));
        }
    }
    for (op, kept) in &changed {
        for region in module[*op].regions.clone() {
            let given = given_at_end(module, region)?;
            let given = kept.iter().map(|&place| given[place].clone()).collect();
            let end = module[region].operations.last().copied();
            let end = end.expect("given_at_end has found it");
            module.update_arg(end, "values", Arg::List(given))?;
        }
    }
    // Among them all that computed what is dropped now.
    clean(module)?;
    for (op, kept) in changed {
        // A condition that gives nothing and does nothing is gone.
        if !module.has_op(op) {
            continue;
        }
        let mut args = module[op].args.clone();
        if module[op].target == ops::FOR {
            let body = module[op].regions[0];
            for place in (0..module[op].results.len()).rev() {
                if !kept.contains(&place) {
                    module.erase_argument(body, 1 + place)?;
                }
            }
            if let Some(Arg::List(carried)) = args.get_mut(3) {
                *carried = kept.iter().map(|&place| carried[place].clone()).collect();
            }
        }
        let mut regions = module[op].regions.clone();
        if let [_, otherwise] = regions[..] {
            if module[otherwise].operations.len() == 1 && kept.is_empty() {
                regions.truncate(1);
            }
        }
        module.replace_node(op, args, regions, &kept)?;
    }
    clean(module)?;
    Ok(())
}

/// The values that an operation needs which does more than compute numbers, and
/// all that they follow from.
fn read_values(module: &Module) -> Result<HashSet<ValueId>> {
    let mut found = vec![];
    for op in module.walk(module.body) {
        let operation = &module[op];
        match operation.target {
            ops::SCF_YIELD => {}
            ops::FOR => {
                for bound in ["lower", "upper", "step"] {
                    found.extend(value(operation.arg(bound)?));
                }
            }
            _ if is_arithmetic(&module[op]) => {}
            _ => found.extend(operation.all_input_values()),
        }
    }
    let mut read = HashSet::new();
    while let Some(next) = found.pop() {
        if !read.insert(next) {
            continue;
        }
        let (op, place) = match module[next].source {
            Source::Argument(region) => match module[region].parent {
                Some(op) if module[op].target == ops::FOR => {
                    let place = module[region].arguments.iter().position(|&v| v == next);
                    (op, place.and_then(|place| place.checked_sub(1)))
                }
                _ => continue,
            },
            Source::Result(op) => {
                let place = module[op].results.iter().position(|&v| v == next);
                (op, place)
            }
        };
        let operation = &module[op];
        match (operation.target, place) {
            (ops::FOR, Some(place)) => {
                let begins: Vec<&Arg> = operation.arg("init_args")?;
                let goes_on = given_at_end(module, operation.regions[0])?;
                found.extend(
                    value(begins[place])
                        .into_iter()
                        .chain(value(goes_on[place])),
                );
            }
            (ops::IF, Some(place)) => {
                for &branch in &operation.regions {
                    found.extend(value(given_at_end(module, branch)?[place]));
                }
            }
            (ops::FOR, None) => {}
            _ => found.extend(operation.all_input_values()),
        }
    }
    Ok(read)
}

fn value(arg: &Arg) -> Option<ValueId> {
    match arg {
        Arg::Value(value) => Some(*value),
        _ => None,
    }
}

/// The body of the innermost loop that `op` is in.
fn loop_around(module: &Module, op: OpId) -> Option<RegionId> {
    let mut region = module[op].parent;
    while let Some(around) = module[region].parent {
        if module[around].target == ops::FOR {
            return Some(region);
        }
        region = module[around].parent;
    }
    None
}
