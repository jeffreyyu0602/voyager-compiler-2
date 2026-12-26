//! Clean-up of a module of buffers: MLIR's `cse` and dead code elimination.
use crate::codegen::ir::module::{Module, OpId, RegionId, Result, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views;
use std::collections::HashMap;

/// The operations met so far whose results depend on nothing but their
/// arguments, by their text.
type Known = HashMap<String, Vec<ValueId>>;

/// Returns what stands for each value that gave way to an equal one.
pub fn clean(module: &mut Module) -> Result<HashMap<ValueId, ValueId>> {
    let mut merged = HashMap::new();
    merge_equal(module, module.body, &mut Known::new(), &mut merged)?;
    while module.eliminate_dead_code()? {}
    Ok(merged)
}

/// Has an operation that does what one before it did, in its region or around
/// it, give way to that.
fn merge_equal(
    module: &mut Module,
    region: RegionId,
    known: &mut Known,
    merged: &mut HashMap<ValueId, ValueId>,
) -> Result<()> {
    let mut own = vec![];
    for op in module[region].operations.clone() {
        for inner in module[op].regions.clone() {
            merge_equal(module, inner, known, merged)?;
        }
        if !depends_on_arguments(module, op) {
            continue;
        }
        let operation = &module[op];
        let (target, args) = (operation.target, &operation.args);
        let text = format!("{target} {args:?} {:?}", operation.kwargs);
        let results = operation.results.clone();
        match known.get(&text).cloned() {
            Some(before) => {
                for (&result, before) in results.iter().zip(before) {
                    module.replace_all_uses_with(result, before)?;
                    merged.insert(result, before);
                }
                module.erase_node(op)?;
            }
            None => {
                known.insert(text.clone(), results);
                own.push(text);
            }
        }
    }
    // What a region computes is not known behind it.
    for text in own {
        known.remove(&text);
    }
    Ok(())
}

/// Whether an operation gives the same each time it is given the same: it reads
/// no memory, and makes none.
fn depends_on_arguments(module: &Module, op: OpId) -> bool {
    let target = module[op].target;
    let is_arithmetic = |target: Target| target.to_string().starts_with("arith.");
    target == ops::DELINEARIZE_INDEX || is_arithmetic(target) || views::is_view(target)
}
