//! Where every buffer lies: in DRAM, in the scratchpad, or a register.
use super::hardware::Hardware;
use crate::codegen::bufferize::Banks;
use crate::codegen::ir::module::{fail, Arg, Module, OpId, Result, Space, ValueId};
use crate::codegen::ir::numbers::{split, steps, Number, Numbers};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::{is_view, layout_of};
use crate::codegen::memory::{
    align, pack, place_in_dram, size_of, Addresses, Allocation, Block, Shared, Widths,
};
use indexmap::IndexMap;

pub struct MemoryPlan {
    pub addresses: Addresses,
    /// The first byte behind all that lies there.
    pub dram_bytes: i64,
    pub chip_bytes: i64,
}

pub fn plan_memory(
    module: &Module,
    banks: &Banks,
    widths: &Widths,
    shared: &Shared,
    hardware: &Hardware,
) -> Result<MemoryPlan> {
    let mut addresses = Addresses::new();
    number_counters(module, &mut addresses);
    let bytes = |buffer: ValueId| {
        let typ = &module[buffer].typ;
        hardware.stored(typ.shape().iter().product(), widths.of(typ))
    };
    let dram_bytes = place_in_dram(module, shared, bytes, &mut addresses)?;
    let chip_bytes = match hardware.scratchpad_size {
        Some(limit) => place_on_chip(module, banks, widths, limit, hardware, &mut addresses)?,
        None => 0,
    };
    Ok(MemoryPlan {
        addresses,
        dram_bytes,
        chip_bytes,
    })
}

/// A counter is known by its place among those of its kernel.
fn number_counters(module: &Module, addresses: &mut Addresses) {
    for kernel in module.walk(module.body) {
        if module[kernel].target != ops::KERNEL {
            continue;
        }
        let made = module[module[kernel].regions[0]].operations.iter();
        let made = made.flat_map(|&op| &module[op].results);
        let counters = made.filter(|&&v| module[v].typ.space() == Some(Space::Register));
        for (start, &counter) in (0..).zip(counters) {
            let (end, stride) = (start + 1, 0);
            addresses.insert(counter, Allocation { start, end, stride });
        }
    }
}

/// A buffer in the scratchpad.
struct Buffer {
    /// The operations, counted through the program, that make it and that name it
    /// last.
    birth: usize,
    death: usize,
    /// The buffers of its kernel that share banks with it, and its place among
    /// them.
    group: Option<(OpId, i64)>,
    place: i64,
    slots: i64,
    tile_bytes: i64,
    /// The bytes that a unit writes behind the last slot.
    tail: i64,
}

fn place_on_chip(
    module: &Module,
    banks: &Banks,
    widths: &Widths,
    limit: i64,
    hardware: &Hardware,
    addresses: &mut Addresses,
) -> Result<i64> {
    let buffers = buffers(module, banks, widths, hardware)?;
    let mut blocks = vec![];
    let mut groups: IndexMap<_, Vec<(ValueId, &Buffer)>> = IndexMap::new();
    // Of each buffer: its block, where it starts there, its bytes, and those from
    // one slot to the next.
    let mut places = vec![];
    for (&id, buffer) in &buffers {
        if let Some(group) = buffer.group {
            groups.entry(group).or_default().push((id, buffer));
            continue;
        }
        let bytes = buffer.slots * buffer.tile_bytes;
        places.push((id, blocks.len(), 0, bytes, buffer.tile_bytes));
        blocks.push(Block {
            padded: bytes + buffer.tail,
            death: buffer.death,
            ..Block::new(bytes, buffer.birth)
        });
    }
    for mut group in groups.into_values() {
        // The first slots of all lie in the first banks, the second ones behind.
        group.sort_by_key(|(_, buffer)| buffer.place);
        let tiles = group.iter().map(|(_, buffer)| buffer.tile_bytes).sum();
        let pitch = align(tiles, hardware.bank_bytes);
        let mut block = Block {
            align: hardware.bank_bytes,
            death: 0,
            ..Block::new(0, usize::MAX)
        };
        let mut offset = 0;
        for (id, buffer) in group {
            let bytes = buffer.tile_bytes + (buffer.slots - 1) * pitch;
            block.birth = block.birth.min(buffer.birth);
            block.death = block.death.max(buffer.death);
            block.bytes = block.bytes.max(buffer.slots * pitch);
            let end = offset + bytes + buffer.tail;
            block.padded = block.padded.max(block.bytes).max(end);
            places.push((id, blocks.len(), offset, bytes, pitch));
            offset += buffer.tile_bytes;
        }
        blocks.push(block);
    }
    let reserved = hardware.scratchpad_offset;
    let mut used = reserved + pack(&mut blocks, false);
    if blocks.iter().any(|b| reserved + b.at + b.padded > limit) {
        used = reserved + pack(&mut blocks, true);
        if used > limit {
            return fail(over_capacity(module, &buffers, used, limit, reserved));
        }
    }
    for (id, block, offset, bytes, stride) in places {
        let start = reserved + blocks[block].at + offset;
        let end = start + bytes;
        addresses.insert(id, Allocation { start, end, stride });
    }
    Ok(used)
}

/// The buffers in the scratchpad, in the order the program makes them.
fn buffers(
    module: &Module,
    banks: &Banks,
    widths: &Widths,
    hardware: &Hardware,
) -> Result<IndexMap<ValueId, Buffer>> {
    let mut buffers: IndexMap<ValueId, Buffer> = IndexMap::new();
    for (place, op) in module.walk(module.body).into_iter().enumerate() {
        let operation = &module[op];
        for value in operation.all_input_values() {
            if let Some(buffer) = buffers.get_mut(&module.buffer(value)) {
                buffer.death = place;
            }
        }
        let Some(&made) = operation.results.first() else {
            continue;
        };
        let is_buffer = operation.target == ops::ALLOC;
        if !is_buffer || module[made].typ.space() != Some(Space::Scratchpad) {
            continue;
        }
        let bank = banks.get(&module[made].name);
        let bank = bank.filter(|_| hardware.bank_bytes > 0);
        let kernel = module[operation.parent].parent.unwrap_or(op);
        let (elements, slots) = size_of(module, made)?;
        let buffer = Buffer {
            birth: place,
            death: place,
            group: bank.map(|&(group, _)| (kernel, group)),
            place: bank.map_or(0, |&(_, place)| place),
            slots,
            tile_bytes: hardware.allocation(elements, widths.of(&module[made].typ)),
            tail: 0,
        };
        buffers.insert(made, buffer);
    }
    measure_tails(module, widths, hardware, &mut buffers)?;
    Ok(buffers)
}

/// Finds how far units write behind the end of each buffer: they store whole
/// vectors, so a last row that is no multiple of one runs over.
fn measure_tails(
    module: &Module,
    widths: &Widths,
    hardware: &Hardware,
    buffers: &mut IndexMap<ValueId, Buffer>,
) -> Result<()> {
    let numbers = first_steps(module)?;
    for op in module.walk(module.body) {
        let operation = &module[op];
        let is_tile = operation.target == ops::SUBVIEW || operation.target == ops::ALLOC;
        let Some(&tile) = operation.results.first().filter(|_| is_tile) else {
            continue;
        };
        if only_copied(module, tile) {
            continue;
        }
        let id = module.buffer(tile);
        let Some(buffer) = buffers.get_mut(&id) else {
            continue;
        };
        let Ok(first) = numbers.offset(module, tile) else {
            continue;
        };
        let strides = layout_of(&module[tile].typ).strides;
        let dims = module[tile].typ.shape().iter().zip(&strides);
        let last = first
            + dims
                .clone()
                .map(|(n, stride)| (n - 1) * stride)
                .sum::<i64>();
        let (elements, slots) = size_of(module, id)?;
        let ahead = elements * (slots - 1);
        if !(ahead..ahead + elements).contains(&last) {
            continue;
        }
        // The elements of the last row, which lie next to each other.
        let mut row = 1;
        for (&n, &stride) in dims.rev() {
            if n != 1 && stride != row {
                break;
            }
            row *= n;
        }
        let end = last + 1 - row + align(row, hardware.lanes) - ahead;
        let bytes = hardware.stored(end, widths.of(&module[id].typ));
        buffer.tail = buffer.tail.max(bytes - buffer.tile_bytes);
    }
    Ok(())
}

/// Whether nothing but copies uses a tile.
fn only_copied(module: &Module, tile: ValueId) -> bool {
    module[tile].users.iter().all(|&user| {
        let user = &module[user];
        match user.target {
            ops::ASYNC_LOAD | ops::ASYNC_STORE => true,
            target if is_view(target) => only_copied(module, user.results[0]),
            _ => false,
        }
    })
}

/// The numbers when each loop is at its first step.
fn first_steps(module: &Module) -> Result<Numbers> {
    let mut numbers = Numbers::default();
    for op in module.walk(module.body) {
        let operation = &module[op];
        if operation.target != ops::FOR {
            // One that counts back from the first step has no such number.
            let _ = numbers.compute(module, op);
            continue;
        }
        let (step, carried) = split(&module[operation.regions[0]].arguments)?;
        let first = steps(operation)?.next().unwrap_or(0);
        numbers.set(step, Some(Number::Index(first)));
        numbers.bind(carried, &operation.arg::<Vec<&Arg>>("init_args")?)?;
    }
    Ok(numbers)
}

/// How many of the buffers alive at the peak an error lists.
const SHOWN_BUFFERS: usize = 12;

/// Says what the buffers need, with the largest of those alive where they hold
/// most.
fn over_capacity(
    module: &Module,
    buffers: &IndexMap<ValueId, Buffer>,
    used: i64,
    limit: i64,
    reserved: i64,
) -> String {
    let bytes = |buffer: &Buffer| buffer.slots * buffer.tile_bytes;
    let alive_with = |new: &Buffer| -> Vec<(ValueId, i64)> {
        let alive = |b: &Buffer| b.birth <= new.birth && new.birth <= b.death;
        let alive = buffers.iter().filter(|(_, b)| alive(b));
        alive.map(|(&v, b)| (v, bytes(b))).collect()
    };
    let held = |alive: &Vec<(ValueId, i64)>| alive.iter().map(|b| b.1).sum::<i64>();
    // From the last on, so that of equal peaks the first is taken.
    let peaks = buffers.values().rev().map(alive_with);
    let mut alive = peaks.max_by_key(held).unwrap_or_default();
    alive.sort_by_key(|&(_, bytes)| -bytes);
    let mut text = format!(
        "the scratchpad plan needs {used} bytes, {reserved} of them reserved by \
         scratchpad_offset; scratchpad_size is {limit}. At the peak {} buffers hold {} bytes:",
        alive.len(),
        held(&alive)
    );
    for &(v, bytes) in alive.iter().take(SHOWN_BUFFERS) {
        text += &format!("\n    %{}: {}  {bytes} B", module[v].name, module[v].typ);
    }
    if alive.len() > SHOWN_BUFFERS {
        text += &format!("\n    ... (+{} more)", alive.len() - SHOWN_BUFFERS);
    }
    text
}
