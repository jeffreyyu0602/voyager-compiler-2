//! What kernels are called (rule 9.1).
use super::groups::{Groups, KernelId, WEIGHTS};
use crate::codegen::ir::module::{Module, OpId, ValueId};
use crate::codegen::ir::ops;

/// The op that a kernel is called after: its first matrix op or norm, else its first op
/// that is no permute or leading `dequantize`.
pub fn main_op(groups: &Groups, kernel: KernelId) -> OpId {
    let program = groups.program;
    let group = groups.group(kernel).iter().copied();
    let others = || {
        group
            .clone()
            .filter(|&op| program[op].target != ops::PERMUTE)
    };
    let is_named = |&op: &OpId| {
        let target = program[op].target;
        target.is_matrix() || [ops::LAYER_NORM, ops::RMS_NORM].contains(&target)
    };
    let mut behind = others().skip_while(|&op| program[op].target == ops::DEQUANTIZE);
    let first = others().find(is_named).or_else(|| behind.next());
    let first = first.or_else(|| group.clone().next());
    first.expect("no kernel is empty")
}

/// The name of a kernel, whoever else may have it: that of its main op, with `_fused` if
/// it holds more than one.
///
/// * `is_told`: whether an op is one of the model, and not what a layout became.
pub fn kernel_name(
    groups: &Groups,
    kernel: KernelId,
    stacks: bool,
    is_told: impl Fn(OpId) -> bool,
) -> String {
    let program = groups.program;
    let group = groups.group(kernel).iter().copied();
    let name = own_name(program, main_op(groups, kernel));
    let is_joined = |&op: &OpId| stacks && program.is_linear(op);
    let others = group.clone().filter(|op| is_told(*op) && !is_joined(op));
    match (stacks, others.count() + usize::from(stacks)) {
        (true, 1) => name + "_stacked",
        (true, _) => name + "_stacked_fused",
        (false, 1) => name,
        (false, _) => name + "_fused",
    }
}

/// The name of the one linear that several are, by the first of them.
pub fn stacked_name(program: &Module, first: OpId) -> String {
    own_name(program, first) + "_stacked"
}

/// The name of the weight of a matrix op or norm without `_weight` and what stands behind
/// that, if it has one, else its own. In a GEMM of the vector unit a mul reads the weight.
pub fn own_name(program: &Module, op: OpId) -> String {
    let weight = match program[op].target {
        ops::MUL => "other",
        _ => WEIGHTS[0],
    };
    let named = program[op].named_values().into_iter();
    let weight = named
        .filter(|(name, _)| *name == weight)
        .find_map(|(_, value)| stored(program, value));
    let layer = weight.and_then(|name| Some(name.rsplit_once("_weight")?.0));
    layer.unwrap_or(&program[op].name).to_string()
}

/// The parameter that only moves make a value of.
fn stored(program: &Module, value: ValueId) -> Option<&str> {
    let op = program.maker(value)?;
    match (program[op].target, program.move_of(&program[op])) {
        (ops::GET_ATTR, _) => Some(&program[op].name),
        (_, Ok(Some(_))) => stored(program, program[op].all_input_values()[0]),
        _ => None,
    }
}
