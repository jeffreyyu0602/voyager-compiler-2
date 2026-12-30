//! Whether some ops may be one kernel, whatever a plan of it costs.
use super::groups::{Groups, KernelId, Step};
use super::history::computed;
use super::{Check, Refusal};
use crate::codegen::ir::module::{Arg, IdSet, Module, OpId, ValueId};
use crate::codegen::ir::ops;

/// Checks one of the kernels beside the others.
///
/// * No value may leave it and come back through another kernel, op or move
///   (2.12). Outside, a kernel is one step: its results wait for all it reads. A
///   cycle through several new kernels is found from one of them at least.
/// * No read of it crosses a write to its buffer: none stands ahead of its last op, a
///   move of the store included.
/// * Ops that have to share a kernel are in it together (1.6).
/// * A flash attention is a kernel alone, but for the moves (1.5).
/// * It does not hold the ops of a kernel that could not be written, or their like (3.7).
/// * What a reduction to one element gives is ready on the last tile only, so
///   nothing in the kernel reads it (2.15).
pub fn check(groups: &Groups, kernel: KernelId) -> Result<(), Refusal> {
    check_way_back(groups, kernel)?;
    check_writes(groups, kernel)?;
    check_together(groups, kernel)?;
    check_attention(groups, kernel)?;
    check_written(groups, kernel)?;
    check_single_elements(groups, kernel)
}

fn check_way_back(groups: &Groups, kernel: KernelId) -> Result<(), Refusal> {
    let own = Step::Kernel(kernel);
    let last = groups.last_ahead(kernel);
    let mut seen = IdSet::default();
    // Each with the first step on the way to it.
    let mut found: Vec<(Step, Step)> = vec![];
    found.extend(groups.behind(own).into_iter().map(|step| (step, step)));
    while let Some((step, first)) = found.pop() {
        if step == own {
            let op = match first {
                Step::Kernel(other) => groups.group(other)[0],
                Step::Host(op) => op,
            };
            let name = &groups.program[op].name;
            return Err(Refusal::new(Check::Cycle, format!("path through {name}")));
        }
        if !groups.is_behind(step, last) && seen.insert(step) {
            found.extend(groups.behind(step).into_iter().map(|step| (step, first)));
        }
    }
    Ok(())
}

fn check_writes(groups: &Groups, kernel: KernelId) -> Result<(), Refusal> {
    let group = groups.group(kernel);
    let stands = group.last().map_or(0, |&op| groups.place(op));
    for &op in group {
        // A `cond` that writes a chunk into a cache moves behind the last reader of
        // the old contents (3.4).
        let mut writes = groups.crossed(op).iter().filter(|&&write| {
            let is_cond = groups.program[write].target == ops::IF;
            !is_cond && !group.contains(&write) && groups.place(write) < stands
        });
        if let Some(&write) = writes.next() {
            let detail = format!(
                "{} reads what {} writes before the kernel runs",
                groups.program[op].name, groups.program[write].name
            );
            return Err(Refusal::new(Check::BufferWrite, detail));
        }
    }
    Ok(())
}

fn check_together(groups: &Groups, kernel: KernelId) -> Result<(), Refusal> {
    let group = groups.group(kernel);
    for ops in groups.together(group) {
        if let Some(&apart) = ops.iter().find(|op| !group.contains(op)) {
            let name = &groups.program[apart].name;
            let detail = format!("{name} has to share a kernel with some of it");
            return Err(Refusal::new(Check::Membership, detail));
        }
    }
    Ok(())
}

fn check_attention(groups: &Groups, kernel: KernelId) -> Result<(), Refusal> {
    let ops = computed(groups, kernel);
    let targets = [
        ops::ATTENTION,
        ops::ATTENTION_MX,
        ops::ATTENTION_FORWARD,
        ops::ATTENTION_BACKWARD,
    ];
    let is_attention = |op: &&OpId| targets.contains(&groups.program[**op].target);
    match ops.iter().find(is_attention).filter(|_| ops.len() > 1) {
        Some(&op) => {
            let detail = format!("{} is a kernel alone", groups.program[op].name);
            Err(Refusal::new(Check::Membership, detail))
        }
        None => Ok(()),
    }
}

fn check_written(groups: &Groups, kernel: KernelId) -> Result<(), Refusal> {
    if groups.unwritten.is_empty() {
        return Ok(());
    }
    let own = groups.group(kernel).iter();
    let own: Vec<_> = own.map(|&op| form_of(groups.program, op)).collect();
    let count = |forms: &[String], form: &String| forms.iter().filter(|own| *own == form).count();
    let mut unwritten = groups.unwritten.iter();
    let held = unwritten.find(|one| {
        let mut forms = one.forms.iter();
        forms.all(|form| count(&own, form) >= count(&one.forms, form))
    });
    match held {
        Some(one) => Err(Refusal::new(Check::NotBuilt, &*one.reason)),
        None => Ok(()),
    }
}

/// An op with types in the place of its values, so that those of equal layers are alike.
pub fn form_of(program: &Module, op: OpId) -> String {
    let own = &program[op];
    let typed = |value: ValueId| Arg::Str(program[value].typ.to_string());
    let args = own.args.iter().chain(own.kwargs.values());
    let args: Vec<_> = args.map(|arg| arg.with(&typed)).collect();
    format!("{} {args:?}", own.target)
}

fn check_single_elements(groups: &Groups, kernel: KernelId) -> Result<(), Refusal> {
    let program = groups.program;
    for &op in groups.group(kernel) {
        let folds = program.fold_of(op)?.is_some();
        let result = program[op].results[0];
        if !folds || elements(program, result) > 1 {
            continue;
        }
        let readers = groups.readers(result).iter().copied();
        let mut inside = readers.filter(|&reader| groups.holders(reader).contains(&kernel));
        if let Some(reader) = inside.next() {
            let detail = format!(
                "the one element of {1} is read inside the group, by {0}, but ready on the last tile only",
                program[reader].name, program[op].name
            );
            return Err(Refusal::new(Check::Membership, detail));
        }
    }
    Ok(())
}

fn elements(program: &Module, value: ValueId) -> i64 {
    program.shape(value).iter().product()
}
