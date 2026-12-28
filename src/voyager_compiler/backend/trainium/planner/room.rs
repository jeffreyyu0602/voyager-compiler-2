//! Whether the tiles of a plan fit (`planner/README.md`, section 5).
use super::layouts::Readings;
use crate::backend::trainium::cost::{copies, copies_of};
use crate::backend::trainium::hardware::{bits, Hardware};
use crate::backend::trainium::instructions::{self, row_elements, Own, Work};
use crate::codegen::ir::ops::Target;
use crate::codegen::plan::{
    ceil, Buffer, BufferId, Dim, Dtype, Held, Layout, Operand, Pass, Placed, Plan, Read,
};
use crate::codegen::planning::kernel::Kernel;
use crate::codegen::planning::refusal::Refusal;

/// The rows of an FP8 tile take a multiple of so many elements: one matmul reads two rows
/// that lie so far apart.
const PAIRED_ELEMENTS: i64 = 16;

/// Why a tile is refused whose buffers do not fit.
pub const NO_ROOM: &str = "the on-chip memory's room";

/// Gives the banks of PSUM that are free for swaps. An error if the tiles do not fit.
pub fn fit(plan: &Plan, works: &[Work], hardware: &Hardware) -> Result<i64, Refusal> {
    let own: i64 = own_tiles(works).iter().map(Own::bytes).sum();
    if most_held(plan, hardware) + own > hardware.partition_bytes {
        return Err(Refusal::limit(NO_ROOM));
    }
    free_banks(works, hardware)
}

/// The banks of PSUM that are free for swaps. An error if the others are too many.
pub fn free_banks(works: &[Work], hardware: &Hardware) -> Result<i64, Refusal> {
    // The rounds of a matrix op take turns on the same banks, the other passes on theirs.
    let most = |is_matrix_op| {
        let own = works
            .iter()
            .filter(move |work| work.is_matrix_op == is_matrix_op);
        own.map(Work::banks).max().unwrap_or(0)
    };
    let banks = most(true) + most(false);
    match hardware.psum_banks - banks {
        free if free >= 0 => Ok(free),
        _ => Err(Refusal::limit("the banks of PSUM")),
    }
}

/// The most bytes of a partition that the tiles take in a pass. One that no copy moves counts
/// from its first write to its last read, if both run on the same steps.
fn most_held(plan: &Plan, hardware: &Hardware) -> i64 {
    let mut held_in = vec![0; plan.order.len()];
    for home in 0..plan.buffers.len() {
        if plan.buffers[home].over.is_some() {
            continue;
        }
        let all: Vec<_> = (0..plan.buffers.len())
            .filter(|&id| home_of(plan, id) == home)
            .collect();
        let bytes = all.iter().map(|&id| {
            let buffer = &plan.buffers[id];
            // A swap reads a tile of its own; of bools their numbers, of 2 bytes, beside it.
            let more = match buffer.load.is_some_and(|load| load.is_staged) {
                true if buffer.stored_as.name() == "bool" => 3,
                is_staged => i64::from(is_staged),
            };
            held(buffer, hardware) * (1 + more)
        });
        let bytes = bytes.max().unwrap_or(0);
        let users = plan.order.iter().map(|&pass| &plan.passes[pass]);
        let users = users.enumerate();
        let users: Vec<_> = users
            .filter(|(_, pass)| all.iter().any(|&id| uses(pass, id)))
            .collect();
        let is_moved = all.iter().any(|&id| is_moved(plan, id));
        let lives = match &users[..] {
            [(first, one), .., (last, _)]
                if !is_moved && users.iter().all(|(_, pass)| pass.on == one.on) =>
            {
                *first..*last + 1
            }
            _ => 0..held_in.len(),
        };
        held_in[lives].iter_mut().for_each(|sum| *sum += bytes);
    }
    held_in.into_iter().max().unwrap_or(0)
}

/// Has a pass write over a tile of the shape and dtype of its result that nothing reads after
/// it, if its op reads each element there before it writes the one in its place.
pub fn write_over(
    kernel: &Kernel<'_>,
    plan: &mut Plan,
    readings: &Readings,
) -> Result<(), Refusal> {
    for at in 0..plan.order.len() {
        let id = plan.order[at];
        let pass = &plan.passes[id];
        let [write] = pass.writes[..] else {
            continue;
        };
        if pass.ops.iter().any(|op| op.placed == Placed::Transpose) {
            // A swap writes elements in the places of others.
            continue;
        }
        let behind = &plan.order[at + 1..];
        for (nth, read) in pass.reads.iter().enumerate() {
            let Held::Tile(tile, None) = read.held else {
                continue;
            };
            let own = &plan.buffers[tile];
            let row = row_elements(own);
            let is_last = !behind.iter().any(|&other| uses(&plan.passes[other], tile))
                && !is_stored(plan, tile);
            if write.part.is_none()
                && is_last
                && is_alike(plan, tile, write.into)
                && own.border.is_none()
                && readings.is_in_place(id, tile, own.elements(), row)
                && readers(kernel, pass, Operand::Read(nth as u8))
                    .iter()
                    .all(|&op| instructions::writes_over(op))
                && is_made_for(plan, tile, pass)?
                && can_share(plan, tile, write.into)
            {
                plan.buffers[write.into].over = Some(tile);
                break;
            }
        }
    }
    Ok(())
}

/// The ops of a pass that read an operand, as it is or moved.
fn readers(kernel: &Kernel<'_>, pass: &Pass, operand: Operand) -> Vec<Target> {
    let mut found = vec![];
    for (nth, op) in pass.ops.iter().enumerate() {
        if !op.operands.contains(&operand) {
            continue;
        }
        match op
            .what
            .op()
            .filter(|&id| !instructions::is_move(kernel.module, id))
        {
            Some(id) => found.push(kernel.module[id].target),
            None => {
                let made = Operand::Made {
                    op: nth as u8,
                    result: 0,
                };
                found.extend(readers(kernel, pass, made));
            }
        }
    }
    found
}

/// Whether two tiles have the same dtype, and rows of the same size.
fn is_alike(plan: &Plan, one: BufferId, other: BufferId) -> bool {
    let shape = |id: BufferId| {
        let own = &plan.buffers[id];
        (
            own.stored_as,
            own.elements(),
            row_elements(own),
            copies_in(own),
        )
    };
    one != other && shape(one) == shape(other)
}

/// How often the rows of a tile lie on the partitions, or the parts of one that is cut.
fn copies_in(buffer: &Buffer) -> Option<i64> {
    Some(match buffer.layout? {
        Layout::Rows { copies, .. } => copies,
        Layout::Cut { parts } => parts,
        Layout::Sums { .. } => return None,
    })
}

/// Whether a tile is loaded or written anew for each run of a pass, and all other passes use it
/// on the same steps: one that ran on more would find on a later step what this one wrote.
fn is_made_for(plan: &Plan, id: BufferId, pass: &Pass) -> Result<bool, Refusal> {
    let own = &plan.buffers[id];
    let mut users = plan.order.iter().map(|&other| &plan.passes[other]);
    if users.any(|other| uses(other, id) && other.on != pass.on) {
        return Ok(false);
    }
    let is_written = |other: &Pass| other.writes.iter().any(|write| write.into == id);
    let mut writers = plan.passes.iter().filter(|other| is_written(other));
    let parts = plan.passes.iter().flat_map(|pass| &pass.loads);
    let parts = parts
        .filter(|part| part.buffer == id)
        .map(|part| &part.copy);
    for load in own.load.iter().chain(parts) {
        if plan.times(&plan.load_steps(own, load)?) != plan.times(&pass.on) {
            return Ok(false);
        }
    }
    Ok(own.load.is_some() || writers.all(|writer| writer.on == pass.on))
}

/// Whether a tile can be written over another one: while one slot is copied from, the next
/// tile cannot come into it.
fn can_share(plan: &Plan, over: BufferId, id: BufferId) -> bool {
    let home = home_of(plan, over);
    let mut held = (0..plan.buffers.len()).filter(|&other| home_of(plan, other) == home);
    let is_once = |id: BufferId| plan.buffers[id].slots == 1;
    !is_moved(plan, id) || held.all(|other| !is_moved(plan, other) || is_once(other) && is_once(id))
}

/// The first of the tiles that are written over each other up to this one.
fn home_of(plan: &Plan, id: BufferId) -> BufferId {
    plan.buffers[id].over.map_or(id, |over| home_of(plan, over))
}

/// Whether a store reads a tile, which comes behind all passes.
fn is_stored(plan: &Plan, id: BufferId) -> bool {
    let mut parts = plan.passes.iter().flat_map(|pass| &pass.stores);
    plan.buffers[id].store.is_some() || parts.any(|part| part.buffer == id)
}

fn is_moved(plan: &Plan, id: BufferId) -> bool {
    copies::of_buffer(plan, id).next().is_some()
}

fn uses(pass: &Pass, id: BufferId) -> bool {
    let is_it = |read: &Read| matches!(read.held, Held::Tile(tile, _) if tile == id);
    pass.reads.iter().any(is_it) || pass.writes.iter().any(|write| write.into == id)
}

/// The own tiles of all passes. These run one after the other, so tiles that are alike take
/// one place.
pub fn own_tiles(works: &[Work]) -> Vec<Own> {
    let mut all: Vec<Own> = vec![];
    for work in works {
        for (nth, own) in work.own.iter().enumerate() {
            let count = |tiles: &[Own]| tiles.iter().filter(|tile| tile.is_like(own)).count();
            if count(&all) <= count(&work.own[..nth]) {
                all.push(*own);
            }
        }
    }
    all
}

/// The elements that a row of a tile takes on its partition.
pub fn padded_row(dtype: Dtype, row: i64) -> i64 {
    match dtype.name().starts_with("fp8") {
        true => ceil(row, PAIRED_ELEMENTS) * PAIRED_ELEMENTS,
        false => row,
    }
}

/// The bytes of a partition that all slots of a buffer take.
fn held(buffer: &Buffer, hardware: &Hardware) -> i64 {
    let elements = match buffer.layout {
        Some(Layout::Rows { along, .. }) => {
            let (rows, row) = buffer.tile.split_at(buffer.tile.len() - along);
            let count = |dims: &[Dim]| dims.iter().map(|dim| dim.size).product::<i64>();
            let row = padded_row(buffer.stored_as, count(row));
            ceil(count(rows), hardware.partitions) * row
        }
        Some(Layout::Cut { parts }) => buffer.elements() / parts,
        Some(Layout::Sums { .. }) | None => 0,
    };
    buffer.slots * elements * bits(buffer.stored_as) / 8
}

/// Gives a tile that is copied more than once so many slots: with two the next one comes while
/// this one is computed.
pub fn give_slots(plan: &mut Plan, slots: i64) -> Result<(), Refusal> {
    let moved = copies_of(plan)?;
    let often = moved.iter().filter(|moved| plan.times(&moved.on) > 1);
    let often = often.map(|moved| {
        let mut buffers = plan.buffers.iter();
        buffers.position(|own| std::ptr::eq(own, moved.buffer))
    });
    for buffer in often.flatten().collect::<Vec<_>>() {
        plan.buffers[buffer].slots = slots;
    }
    Ok(())
}
