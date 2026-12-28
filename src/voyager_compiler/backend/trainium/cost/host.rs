//! What the host takes for an op that moves elements and that no kernel does (`cost.md`, "The
//! host"): a copy in DRAM, whose rows are the runs that lie together at both ends.
use super::copies::even;
use super::ns;
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions::{Instruction, Swap};
use crate::codegen::ir::module::{Module, OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{ceil, Cost};

/// The elements of a row, and the banks of PSUM, with which TensorE swaps what lies apart.
const SWAPPED_ROW: i64 = 512;
const SWAPPED_BANKS: i64 = 2;

/// Of a cat, `computed` has the pieces that kernels compute, which they store to their places.
pub fn price(
    program: &Module,
    widths: &Widths,
    op: OpId,
    computed: &[ValueId],
    hardware: &Hardware,
) -> Cost {
    let operation = &program[op];
    let (source, result) = (operation.all_input_values()[0], operation.results[0]);
    let elements = |value: ValueId| program.shape(value).iter().product::<i64>();
    let bits = widths.of(&program[result].typ);
    let shape = program.shape(result);
    let copied = |elements, run| copy(elements, run, bits, hardware);
    if operation.target == ops::CAT {
        let rank = shape.len() as i64;
        let dim = operation.arg::<i64>("dim").unwrap_or(0).rem_euclid(rank) as usize;
        let pieces = operation.named_values().into_iter().map(|(_, value)| value);
        let pieces = pieces.filter(|piece| !computed.contains(piece));
        let run = |piece: ValueId| program.shape(piece)[dim..].iter().product::<i64>();
        return pieces
            .map(|piece| copied(elements(piece), run(piece)))
            .sum();
    }
    match program.move_of(operation) {
        Ok(Some(Move::View)) => Cost::default(),
        Ok(Some(Move::Slice { dim, step, .. })) => {
            let inside = dim + usize::from(step > 1);
            let run: i64 = shape[inside..].iter().product();
            // One that lies in a piece is read in place.
            match run == elements(result) {
                true => Cost::default(),
                false => copied(elements(result), run),
            }
        }
        Ok(Some(Move::Permute(order))) => {
            let stays = |dim: &usize| order[*dim] == *dim;
            let run = (0..shape.len()).rev().take_while(stays);
            copied(elements(result), run.map(|dim| shape[dim]).product())
        }
        Ok(Some(Move::Pad { .. } | Move::Expand)) => {
            let from = program.shape(source);
            let sizes = from.iter().rev().zip(shape.iter().rev());
            let run = sizes.take_while(|(from, to)| from == to);
            copied(elements(result), run.map(|(size, _)| size).product())
        }
        _ => copied(elements(result), elements(result)),
    }
}

/// Of so many elements, which lie together in runs.
fn copy(elements: i64, run: i64, bits: i64, hardware: &Hardware) -> Cost {
    if elements == 0 {
        return Cost::default();
    }
    let bytes = |elements: i64| (elements * bits + 7) / 8;
    let runs = elements / run;
    // The partitions share a long run.
    let shares = (hardware.partitions / runs).clamp(1, run);
    let direct = even(runs * shares, bytes(run / shares), true, hardware).ns;
    let time = match run {
        1 => direct.min(swapped(elements, bits, hardware)),
        _ => direct,
    };
    Cost {
        cycles: hardware.cycles(hardware.dram_access_latency + time),
        dram_bytes: 2 * bytes(elements),
    }
}

/// How long it takes to load the elements in rows, to swap them on TensorE and to store them.
fn swapped(elements: i64, bits: i64, hardware: &Hardware) -> f64 {
    let rows = ceil(elements, SWAPPED_ROW);
    let copies = 2. * even(rows, SWAPPED_ROW * bits / 8, true, hardware).ns;
    let blocks = ceil(rows, hardware.partitions);
    let swap = Swap::of(&[blocks, SWAPPED_ROW, hardware.partitions], bits);
    let room = SWAPPED_BANKS * hardware.psum_bank_bytes;
    let (mut tensor, mut vector) = (0., 0.);
    for (times, own) in swap.instructions(room, hardware) {
        let busy = match own {
            Instruction::Tensor { .. } => &mut tensor,
            _ => &mut vector,
        };
        *busy += times as f64 * ns(own, hardware);
    }
    f64::max(tensor, vector).max(copies)
}
