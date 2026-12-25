//! Where every tensor of a program lies: a buffer in the scratchpad, or DRAM,
//! where a program's inputs and weights stay for the programs behind it.
use crate::estimator::scalar::{digit, Scalar};
use crate::hardware::{ceil, tensor_alloc_bytes, Hardware};
use crate::program::{Arg, BodyId, LayerId, Memory, OpId, OpKind, Program, Source, Value, ValueId};
use indexmap::IndexMap;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    pub start: i64,
    pub end: i64,
    /// From one tile of a buffer with slots to the next.
    pub stride: i64,
}

/// What the programs compiled before this one took of DRAM.
#[derive(Default, FromPyObject)]
pub struct Shared {
    /// By the name of an input or a weight they share with it: its first byte
    /// and the one behind.
    pub held: HashMap<String, (i64, i64)>,
    /// The first byte they leave free.
    pub top: i64,
}

pub struct MemoryPlan {
    /// By value: the one whose memory it lies in, itself when it has its own or
    /// none.
    pub buffer: Vec<ValueId>,
    /// By value: the op that stores it, for one that does not have memory from
    /// the start, and the window it writes.
    pub stores: Vec<Option<(OpId, ValueId)>>,
    /// By value: its memory, for one that has its own.
    pub at: Vec<Option<Allocation>>,
    pub dram_bytes: i64,
    pub chip_bytes: i64,
}

impl MemoryPlan {
    pub fn new(program: &Program, shared: &Shared, hardware: &Hardware) -> Result<Self, String> {
        let mut plan = Self {
            buffer: (0..program.values.len()).collect(),
            stores: vec![None; program.values.len()],
            at: vec![None; program.values.len()],
            dram_bytes: 0,
            chip_bytes: 0,
        };
        let order = program.run_order();
        plan.bind(program, &order)?;
        plan.dram_bytes = plan.place_in_dram(program, &order, shared, hardware)?;
        if let Some(limit) = hardware.scratchpad_size {
            let buffers = plan.buffers(program, &order, hardware)?;
            plan.chip_bytes = plan.place_on_chip(program, &buffers, limit, hardware)?;
        }
        Ok(plan)
    }

    /// Finds the buffer each value lies in, or the window it is stored in.
    fn bind(&mut self, program: &Program, order: &[(BodyId, OpId)]) -> Result<(), String> {
        for &(_, id) in order {
            let op = &program[id];
            for &result in &op.results {
                if let Some(source) = program.lies_in(result) {
                    self.buffer[result] = self.buffer[source];
                }
                let number = program.values[result].memory == Memory::Number;
                if matches!(op.kind, OpKind::Loop { .. }) && !number {
                    return Err(format!("{}: a loop that carries a tensor", op.name));
                }
            }
            let operands = (op.args.get("src").id(), op.args.get("dst").id());
            let (OpKind::Insert, (Some(source), Some(window))) = (&op.kind, operands) else {
                continue;
            };
            let made = self.buffer[source];
            let name = &program.values[made].name;
            let maker = program.maker(made).map(|maker| &program[maker].kind);
            if maker.is_none_or(|kind| matches!(kind, OpKind::Buffer { .. })) {
                return Err(format!("{name} cannot be stored without a copy"));
            }
            if self.stores[made].replace((id, window)).is_some() {
                return Err(format!("{name} has multiple destinations"));
            }
        }
        Ok(())
    }

    /// Places the inputs and weights one after the other, and behind them what
    /// the program needs for a time.
    fn place_in_dram(
        &mut self,
        program: &Program,
        order: &[(BodyId, OpId)],
        shared: &Shared,
        hardware: &Hardware,
    ) -> Result<i64, String> {
        let size = |v: ValueId| {
            let value = &program.values[v];
            stored(hardware, value.elements(), i64::from(value.stored_as.bits))
        };
        let mut written = HashSet::new();
        for &(_, id) in order {
            let op = &program[id];
            let into = match op.kind {
                OpKind::Insert | OpKind::Load(_) | OpKind::Store(_) => op.args.get("dst").id(),
                _ => op.written_in_place(),
            };
            written.extend(into.map(|v| self.buffer[v]));
        }
        let read_whole = program.read_whole();
        let mut top = shared.top;
        for (id, value) in program.values.iter().enumerate() {
            let placed = match value.source {
                Source::Weight { .. } => !read_whole[id] || written.contains(&id),
                Source::Input => program.main().inputs.contains(&id),
                _ => false,
            };
            if !placed || value.memory == Memory::Number {
                continue;
            }
            let bytes = size(id);
            let held = shared.held.get(&value.name);
            let (start, end) = held.copied().unwrap_or((top, top + bytes));
            if end - start != bytes {
                return Err(format!(
                    "{}: shared tensor sizes differ ({} and {bytes})",
                    value.name,
                    end - start
                ));
            }
            if held.is_none() {
                top = end;
            }
            self.at[id] = Some(Allocation {
                start,
                end,
                stride: 0,
            });
        }

        let mut blocks: IndexMap<ValueId, Block> = IndexMap::new();
        let mut step = 0;
        let add = |blocks: &mut IndexMap<_, _>, v: ValueId, step| {
            if program.values[v].memory == Memory::Dram && self.buffer[v] == v {
                blocks.insert(v, Block::new(size(v), step));
            }
        };
        for &id in &program.main().order {
            let op = &program[id];
            for v in program.reads(id) {
                if let Some(block) = blocks.get_mut(&self.buffer[v]) {
                    block.death = step;
                }
            }
            for &result in &op.results {
                // Each of several results counts as made after the op.
                step += usize::from(op.results.len() > 1);
                add(&mut blocks, result, step);
            }
            if let OpKind::Branch { yes, no } = op.kind {
                for &inner in [yes, no].iter().flat_map(|&b| &program.bodies[b].order) {
                    for &result in &program[inner].results {
                        add(&mut blocks, result, step);
                    }
                }
            }
            step += 1;
        }
        for v in program.main().results.iter().filter_map(Arg::id) {
            if let Some(block) = blocks.get_mut(&self.buffer[v]) {
                block.death = step;
            }
        }
        let (ids, mut blocks): (Vec<_>, Vec<_>) = blocks.into_iter().unzip();
        let total = pack(&mut blocks, false);
        for (id, block) in ids.into_iter().zip(blocks) {
            self.at[id] = Some(Allocation {
                start: top + block.at,
                end: top + block.at + block.bytes,
                stride: 0,
            });
        }
        Ok(top + total)
    }

    /// The buffers in the scratchpad, in the order the program makes them.
    fn buffers(
        &self,
        program: &Program,
        order: &[(BodyId, OpId)],
        hardware: &Hardware,
    ) -> Result<IndexMap<ValueId, Buffer>, String> {
        let mut buffers = IndexMap::new();
        for (place, &(_, id)) in order.iter().enumerate() {
            let op = &program[id];
            let scratch = match &op.kind {
                OpKind::Pass(pass) => &pass.scratch[..],
                _ => &[],
            };
            for v in op.operands().chain(scratch.iter().map(|(_, v)| *v)) {
                if let Some(buffer) = buffers.get_mut(&self.buffer[v]) {
                    let buffer: &mut Buffer = buffer;
                    buffer.death = place;
                }
            }
            for &result in &op.results {
                let value = &program.values[result];
                if value.memory != Memory::Chip || self.buffer[result] != result {
                    continue;
                }
                let (slots, bank, spare) = match op.kind {
                    OpKind::Buffer { slots, bank, spare } => (slots.max(1), bank, spare),
                    _ => (1, None, 0),
                };
                let bits = i64::from(value.stored_as.bits);
                let bank = bank.filter(|_| hardware.bank_bytes > 0);
                buffers.insert(
                    result,
                    Buffer {
                        birth: place,
                        death: place,
                        group: bank.map(|bank| (op.layer, bank.group)),
                        place: bank.map_or(0, |bank| bank.place),
                        slots,
                        tile_bytes: hardware.allocation(value.elements() / slots + spare, bits),
                        tail: 0,
                    },
                );
            }
        }
        self.measure_tails(program, order, hardware, &mut buffers)?;
        Ok(buffers)
    }

    /// Finds how far units write behind the end of each buffer: they store
    /// whole vectors, so a last row that is no multiple of one runs over.
    fn measure_tails(
        &self,
        program: &Program,
        order: &[(BodyId, OpId)],
        hardware: &Hardware,
        buffers: &mut IndexMap<ValueId, Buffer>,
    ) -> Result<(), String> {
        let copied = only_copied(program, order);
        let numbers = first_step(program)?;
        for &(_, id) in order {
            let op = &program[id];
            let (OpKind::Window { .. }, &[window]) = (&op.kind, &op.results[..]) else {
                continue;
            };
            let root = self.buffer[window];
            let Some(buffer) = buffers.get_mut(&root).filter(|_| !copied[window]) else {
                continue;
            };
            let view = program.view(window)?;
            let mut first = 0;
            for (start, stride) in &view.starts {
                let start = number(start, &numbers).integer();
                first += start.map_err(|_| format!("{}: a start is no index", op.name))? * stride;
            }
            let shape = program.shape(window);
            let dims = || shape.iter().zip(&view.strides);
            let last = first + dims().map(|(n, stride)| (n - 1) * stride).sum::<i64>();
            let elements = program.values[root].elements();
            let tile = elements / buffer.slots;
            if first < 0 || !(elements - tile..elements).contains(&last) {
                continue;
            }
            // The row of elements that lie next to each other.
            let mut run = 1;
            for (&n, &stride) in dims().rev() {
                if n != 1 && stride != run {
                    break;
                }
                run *= n;
            }
            let end = last + 1 - run + align(run, hardware.lanes) - (elements - tile);
            let bits = i64::from(program.values[root].stored_as.bits);
            let tail = stored(hardware, end, bits) - buffer.tile_bytes;
            buffer.tail = buffer.tail.max(tail);
        }
        Ok(())
    }

    fn place_on_chip(
        &mut self,
        program: &Program,
        buffers: &IndexMap<ValueId, Buffer>,
        limit: i64,
        hardware: &Hardware,
    ) -> Result<i64, String> {
        let mut blocks = vec![];
        let mut groups: IndexMap<_, Vec<(ValueId, &Buffer)>> = IndexMap::new();
        // Of each buffer: its block, where it starts there, its bytes, and those
        // from one tile to the next.
        let mut layout = vec![];
        for (&id, buffer) in buffers {
            if let Some(group) = buffer.group {
                groups.entry(group).or_default().push((id, buffer));
                continue;
            }
            let bytes = buffer.slots * buffer.tile_bytes;
            layout.push((id, blocks.len(), 0, bytes, buffer.tile_bytes));
            blocks.push(Block {
                padded: bytes + buffer.tail,
                death: buffer.death,
                ..Block::new(bytes, buffer.birth)
            });
        }
        for mut group in groups.into_values() {
            group.sort_by_key(|(_, buffer)| buffer.place);
            let tiles = group.iter().map(|(_, buffer)| buffer.tile_bytes).sum();
            let pitch = align(tiles, hardware.bank_bytes);
            let mut block = Block {
                align: hardware.bank_bytes,
                ..Block::new(0, usize::MAX)
            };
            block.death = 0;
            let mut offset = 0;
            for (id, buffer) in group {
                let bytes = buffer.tile_bytes + (buffer.slots - 1) * pitch;
                block.birth = block.birth.min(buffer.birth);
                block.death = block.death.max(buffer.death);
                block.bytes = block.bytes.max(buffer.slots * pitch);
                let end = offset + bytes + buffer.tail;
                block.padded = block.padded.max(block.bytes).max(end);
                layout.push((id, blocks.len(), offset, bytes, pitch));
                offset += buffer.tile_bytes;
            }
            blocks.push(block);
        }
        let reserved = hardware.scratchpad_offset;
        let mut used = reserved + pack(&mut blocks, false);
        if blocks.iter().any(|b| reserved + b.at + b.padded > limit) {
            used = reserved + pack(&mut blocks, true);
            if used > limit {
                return Err(over_capacity(program, buffers, used, limit, reserved));
            }
        }
        for (id, block, offset, bytes, stride) in layout {
            let start = reserved + blocks[block].at + offset;
            self.at[id] = Some(Allocation {
                start,
                end: start + bytes,
                stride,
            });
        }
        Ok(used)
    }
}

/// A buffer in the scratchpad.
struct Buffer {
    /// The places in the run order of the op that makes it and the last one that
    /// names it.
    birth: usize,
    death: usize,
    /// The buffers that share banks with it, and its place among them.
    group: Option<(Option<LayerId>, i64)>,
    place: i64,
    slots: i64,
    tile_bytes: i64,
    /// The bytes a unit writes behind the last tile.
    tail: i64,
}

/// How many of the buffers alive at the peak a capacity error lists.
const SHOWN_BUFFERS: usize = 12;

/// Says what the buffers need, with the largest of those alive where they hold
/// most.
fn over_capacity(
    program: &Program,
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
        let Value {
            name, stored_as, ..
        } = &program.values[v];
        let shape: Vec<_> = program.shape(v).iter().map(i64::to_string).collect();
        text += &format!(
            "\n    {name}<{}x{}>  {bytes} B",
            shape.join("x"),
            stored_as.name()
        );
    }
    if alive.len() > SHOWN_BUFFERS {
        text += &format!("\n    ... (+{} more)", alive.len() - SHOWN_BUFFERS);
    }
    text
}

/// By value: nothing but copies read it, by its own name or another.
fn only_copied(program: &Program, order: &[(BodyId, OpId)]) -> Vec<bool> {
    let mut body_of = vec![0; program.values.len()];
    for &(body, id) in order {
        for &result in &program[id].results {
            body_of[result] = body;
        }
    }
    let mut copied = vec![true; program.values.len()];
    let returned = program.bodies.iter().flat_map(|body| &body.results);
    for v in returned.filter_map(Arg::id) {
        copied[v] = false;
    }
    for &(body, id) in order.iter().rev() {
        let op = &program[id];
        let copies = match op.kind {
            OpKind::Load(_) | OpKind::Store(_) => true,
            OpKind::AsStrided => false,
            _ => program.is_alias(id) && copied[op.results[0]],
        };
        for v in op.operands() {
            copied[v] &= copies && body_of[v] == body;
        }
        if let OpKind::Pass(pass) = &op.kind {
            pass.scratch.iter().for_each(|&(_, v)| copied[v] = false);
        }
    }
    copied
}

/// By value: the number it is when each loop runs its first step.
fn first_step(program: &Program) -> Result<Vec<Scalar>, String> {
    let mut numbers = vec![Scalar::Int(0); program.values.len()];
    run_once(program, 0, &mut numbers)?;
    Ok(numbers)
}

fn run_once(program: &Program, body: BodyId, numbers: &mut Vec<Scalar>) -> Result<(), String> {
    for &id in &program.bodies[body].order {
        let op = &program[id];
        let operands = |numbers: &[Scalar]| {
            let args = op.args.given().iter();
            args.map(|(_, arg)| number(arg, numbers))
                .collect::<Vec<_>>()
        };
        let invalid = |()| format!("{}: arithmetic that has no result", op.name);
        match &op.kind {
            OpKind::Number(operator) => {
                let operands = operands(numbers);
                let last = operands[operands.len() - 1];
                let operand = |i: usize| operands.get(i).copied().unwrap_or(last);
                let result = operator.of([operand(0), operand(1), operand(2)]);
                numbers[op.results[0]] = result.map_err(invalid)?;
            }
            OpKind::Unravel { lengths } => {
                let step = operands(numbers)[0].integer().map_err(invalid)?;
                let mut inner = 1;
                for (&result, &length) in op.results.iter().zip(lengths).rev() {
                    numbers[result] = Scalar::Int(digit(step, inner, length));
                    inner *= length;
                }
            }
            OpKind::Loop { body, .. } => {
                let inner = &program.bodies[*body];
                let carried = op.args.get("carried").items();
                for (&input, arg) in inner.inputs.iter().zip(carried) {
                    numbers[input] = number(arg, numbers);
                }
                run_once(program, *body, numbers)?;
                for (&result, arg) in op.results.iter().zip(&inner.results) {
                    numbers[result] = number(arg, numbers);
                }
            }
            OpKind::Branch { yes, no } => {
                run_once(program, *yes, numbers)?;
                run_once(program, *no, numbers)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn number(arg: &Arg, numbers: &[Scalar]) -> Scalar {
    match arg {
        Arg::Value(v) => numbers[*v],
        Arg::Float(x) => Scalar::Float(*x),
        other => Scalar::Int(other.int().unwrap_or(0)),
    }
}

/// Memory taken for a time, counted in steps.
struct Block {
    bytes: i64,
    birth: usize,
    death: usize,
    align: i64,
    at: i64,
    /// The bytes with what units write behind the end.
    padded: i64,
}

impl Block {
    fn new(bytes: i64, birth: usize) -> Self {
        Self {
            bytes,
            birth,
            death: birth,
            align: 1,
            at: 0,
            padded: bytes,
        }
    }
}

fn align(x: i64, to: i64) -> i64 {
    ceil(x, to) * to
}

/// The bytes of a tensor stored in whole memory words.
fn stored(hardware: &Hardware, elements: i64, bits: i64) -> i64 {
    let word = (hardware.word_bytes > 0).then_some(hardware.word_bytes);
    tensor_alloc_bytes(elements, bits, word, None)
}

/// Gives each block the lowest place free during its life, the largest first,
/// and returns the bytes used. Two lifetimes that meet at a step overlap.
fn pack(blocks: &mut [Block], allow_tail: bool) -> i64 {
    let size = |b: &Block| if allow_tail { b.padded } else { b.bytes };
    let mut order: Vec<_> = (0..blocks.len()).collect();
    order.sort_by_key(|&i| (-size(&blocks[i]), blocks[i].birth));
    let mut placed: Vec<(i64, i64, usize, usize)> = Vec::new();
    for i in order {
        let size = size(&blocks[i]);
        let b = &mut blocks[i];
        for &(start, end, birth, death) in &placed {
            if birth > b.death || death < b.birth {
                continue;
            }
            if b.at + size <= start {
                break;
            }
            b.at = b.at.max(align(end, b.align));
        }
        let place = placed.partition_point(|p| p.0 <= b.at);
        placed.insert(place, (b.at, b.at + size, b.birth, b.death));
    }
    placed.iter().map(|p| p.1).max().unwrap_or(0)
}
