//! What the CPU computes: how much of it, and how long that takes.
use super::hardware::host_rate;
use crate::codegen::ir::module::{Module, OpId, Operation, ValueId};

/// The ops of PyTorch that only move elements.
const MOVES: [&str; 12] = [
    "alias",
    "as_strided",
    "cat",
    "clone",
    "constant_pad_nd",
    "copy_",
    "expand",
    "permute",
    "repeat",
    "select",
    "slice",
    "_to_copy",
];

/// The GEMMs and convs of PyTorch, and ours of the same name.
const MATRIX_OPS: [&str; 16] = [
    "_grouped_mm",
    "addmm",
    "baddbmm",
    "bmm",
    "conv1d",
    "conv2d",
    "conv2d_mx",
    "conv3d",
    "convolution",
    "grouped_mm",
    "grouped_mm_mx",
    "linear",
    "linear_mx",
    "matmul",
    "matmul_mx",
    "mm",
];

/// Ops that take only some of the elements that they are given.
const PICKS: [&str; 9] = [
    "embedding",
    "gather",
    "gather_blocks",
    "index",
    "index_select",
    "masked_scatter",
    "roi_align",
    "select",
    "slice",
];

/// The name of an op without its namespace and overload.
pub fn symbol(op: &Operation) -> String {
    let name = op.target.schema().writes_of.clone();
    let name = name.unwrap_or_else(|| op.target.to_string());
    name.split('.').nth(1).unwrap_or(&name).to_string()
}

pub fn moves(op: &Operation) -> bool {
    MOVES.contains(&&*symbol(op))
}
pub fn picks(op: &Operation) -> bool {
    PICKS.contains(&&*symbol(op))
}
pub fn is_matrix_op(op: &Operation) -> bool {
    MATRIX_OPS.contains(&&*symbol(op))
}

/// How long the CPU computes an op that gives so many elements.
pub fn cycles(module: &Module, op: &Operation, given: i64) -> i64 {
    computed(module, op, given) * host_rate(&symbol(op))
}

/// How many elements it computes: each product of a GEMM or a conv, and each element that is
/// read if these are more, as those of a sum.
fn computed(module: &Module, op: &Operation, given: i64) -> i64 {
    // By their places in the call: one value can stand at several.
    let read: Vec<ValueId> = op.named_values().iter().map(|&(_, value)| value).collect();
    let shape = |value: ValueId| module[value].typ.shape();
    let elements = |value: ValueId| shape(value).iter().product::<i64>();
    let name = symbol(op);
    if is_matrix_op(op) {
        // Ahead of the operands of `addmm` stands what is added.
        let ahead = usize::from(name.contains("add"));
        let (input, weight) = (read[ahead], read[ahead + 1]);
        if name.starts_with("conv") {
            let of_each: i64 = shape(weight)[1..].iter().product();
            let is_transposed = op.arg("transposed").unwrap_or(false);
            let count = if is_transposed {
                elements(input)
            } else {
                given
            };
            return of_each * count;
        }
        let reduction = *shape(input).last().unwrap_or(&1);
        // With one matrix the groups share the reduction.
        let is_shared = name.contains("grouped") && shape(weight).len() == 2;
        let groups = if is_shared { elements(read[2]) } else { 1 };
        return given * reduction / groups;
    }
    if picks(op) {
        return given;
    }
    let read = read.into_iter().filter(|&value| !op.is_table(value));
    read.map(elements).fold(given, i64::max)
}

/// How long the CPU runs an op of the program.
pub fn cycles_of(module: &Module, op: OpId) -> i64 {
    let op = &module[op];
    if moves(op) {
        return 0;
    }
    let given = op.results.iter().map(|&value| module.shape(value));
    let given = given.map(|shape| shape.iter().product::<i64>()).max();
    given.map_or(0, |given| cycles(module, op, given))
}
