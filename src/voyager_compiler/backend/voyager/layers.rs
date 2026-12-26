//! `layers.txt`: which messages of a program each kernel became.
use super::estimate::Label;
use super::protobuf::pb::{loop_op::LoopType, operation::OpType, scalar_value::Value, Model};
use crate::codegen::ir::module::{Module, OpId};
use crate::codegen::ir::ops;
use std::collections::HashMap;
use std::ops::Range;

/// A kernel, or an op of the model that the CPU computes.
pub struct Layer {
    pub name: String,
    /// Kernels with one nest have the same number.
    pub group: usize,
    /// Its first message and its last.
    pub first: usize,
    pub last: usize,
    /// The steps of its longest loop.
    pub trips: i64,
}

/// The rows of a module. `messages` tells for each operation of its function which
/// ones of `model` it became.
pub fn rows(
    module: &Module,
    labels: &HashMap<String, Label>,
    messages: &[(OpId, Range<usize>)],
    model: &Model,
) -> Vec<Layer> {
    let mut groups = HashMap::new();
    let mut rows = vec![];
    for (op, range) in messages {
        let operation = &module[*op];
        let label = labels.get(&operation.name);
        let is_kernel = operation.target == ops::KERNEL;
        // The fold of a cache has a name of its own and no op it is built around.
        let has_row = |label: &&Label| {
            let is_fold = label.anchor.is_none() && label.key.is_some();
            is_kernel || is_fold || label.computes && label.key.is_some()
        };
        let Some(label) = label.filter(has_row) else {
            continue;
        };
        if range.is_empty() {
            continue;
        }
        let alone = label.group.is_none().then_some(&label.name);
        let next = groups.len();
        rows.push(Layer {
            name: label.name.clone(),
            group: *groups.entry((label.group, alone)).or_insert(next),
            first: range.start,
            last: range.end - 1,
            trips: model.ops[range.clone()]
                .iter()
                .map(trips)
                .max()
                .unwrap_or(1),
        });
    }
    rows
}

/// The steps of a loop, 1 of any other message.
fn trips(message: &super::protobuf::pb::Operation) -> i64 {
    let Some(OpType::Loop(counted)) = &message.op_type else {
        return 1;
    };
    let Some(LoopType::ForLoop(counted)) = &counted.loop_type else {
        return 1;
    };
    let bound = |bound: &Option<super::protobuf::pb::ScalarValue>| match bound {
        Some(bound) => match bound.value {
            Some(Value::IntValue(n)) => n,
            _ => 0,
        },
        None => 0,
    };
    let (start, end, step) = (
        bound(&counted.start),
        bound(&counted.end),
        bound(&counted.step),
    );
    ((end - start + step - 1) / step.max(1)).max(1)
}

/// The rows as text, a line each.
pub fn table(m: &Model, rows: &[Layer]) -> String {
    let mut widths = [0; 5];
    let entries: Vec<_> = rows
        .iter()
        .map(|r| {
            let entry = [
                r.name.clone(),
                m.ops[r.first].name.clone(),
                m.ops[r.last].name.clone(),
                r.group.to_string(),
                r.trips.to_string(),
            ];
            for (w, e) in widths.iter_mut().zip(&entry) {
                *w = (*w).max(e.len())
            }
            entry
        })
        .collect();
    let [a, b, c, d, e] = widths;
    entries
        .into_iter()
        .map(|[n, first, last, k, t]| format!("{n:a$}  {first:b$}  {last:c$}  {k:>d$}  {t:>e$}"))
        .collect::<Vec<_>>()
        .join("\n")
}
