//! Where the buffers of a program lie in DRAM. Its inputs and parameters lie one
//! behind the other and stay for the programs behind it. Behind them lies what it
//! needs for a time.
use super::ir::module::{fail, Dtype, Module, OpId, RegionId, Result, Space, Type, ValueId};
use super::ir::ops::{self, is_written};
use indexmap::IndexMap;
use pyo3::prelude::*;
use std::collections::HashMap;

/// The memory of a buffer, in bytes; of a counter, its number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Allocation {
    pub start: i64,
    pub end: i64,
    /// From one slot to the next, of a buffer with slots.
    pub stride: i64,
}

/// By buffer: an `alloc`, an input of the function, or a parameter.
pub type Addresses = HashMap<ValueId, Allocation>;

/// What the programs compiled before this one took of DRAM.
#[derive(Default, FromPyObject)]
pub struct Shared {
    /// By the name of an input or a parameter they share with it: its first byte
    /// and the one behind.
    pub held: HashMap<String, (i64, i64)>,
    /// The first byte they leave free.
    pub top: i64,
}

/// The bits of an element, by dtype.
#[derive(Clone, Debug, Default)]
pub struct Widths(HashMap<String, i64>);

impl Widths {
    /// Asks `width`, a function of Python, for each dtype of a module.
    pub fn ask(module: &Module, width: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut widths = HashMap::new();
        for typ in module.types() {
            if let Type::Memref { dtype, .. } | Type::Tensor { dtype, .. } = typ {
                if !widths.contains_key(&dtype.0) {
                    widths.insert(dtype.0.clone(), width.call1((&dtype.0,))?.extract()?);
                }
            }
        }
        Ok(Self(widths))
    }

    /// Asks for more dtypes, by their names.
    pub fn with(mut self, dtypes: &[&str], width: &Bound<'_, PyAny>) -> PyResult<Self> {
        for &dtype in dtypes {
            self.0
                .insert(dtype.into(), width.call1((dtype,))?.extract()?);
        }
        Ok(self)
    }

    pub fn bits(&self, dtype: &Dtype) -> i64 {
        self.0[&dtype.0]
    }

    pub fn of(&self, typ: &Type) -> i64 {
        match typ {
            Type::Memref { dtype, .. } | Type::Tensor { dtype, .. } => self.0[&dtype.0],
            Type::Index | Type::Bool => 0,
        }
    }
}

/// Memory taken for a time, counted in steps.
pub struct Block {
    pub bytes: i64,
    /// The steps that make it and that need it last.
    pub birth: usize,
    pub death: usize,
    pub align: i64,
    pub at: i64,
    /// The bytes with what is written behind the end.
    pub padded: i64,
}

impl Block {
    pub fn new(bytes: i64, birth: usize) -> Self {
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

/// Gives each block the lowest place that is free while it lives, the largest one
/// first, and returns the bytes used. Two lives that meet at a step overlap.
/// `is_padded` counts what is written behind the end.
pub fn pack(blocks: &mut [Block], is_padded: bool) -> i64 {
    let size = |block: &Block| match is_padded {
        true => block.padded,
        false => block.bytes,
    };
    let mut order: Vec<_> = (0..blocks.len()).collect();
    order.sort_by_key(|&i| (-size(&blocks[i]), blocks[i].birth));
    // By place: the first byte, the one behind, and the life.
    let mut placed: Vec<(i64, i64, usize, usize)> = vec![];
    for i in order {
        let size = size(&blocks[i]);
        let block = &mut blocks[i];
        for &(start, end, birth, death) in &placed {
            if birth > block.death || death < block.birth {
                continue;
            }
            if block.at + size <= start {
                break;
            }
            block.at = block.at.max(align(end, block.align));
        }
        let place = placed.partition_point(|other| other.0 <= block.at);
        placed.insert(place, (block.at, block.at + size, block.birth, block.death));
    }
    placed.iter().map(|block| block.1).max().unwrap_or(0)
}

pub fn align(n: i64, to: i64) -> i64 {
    (n + to - 1) / to * to
}

/// Places the buffers in DRAM. Returns the first byte behind them.
///
/// * `bytes`: how many a buffer takes.
pub fn place_in_dram(
    module: &Module,
    shared: &Shared,
    bytes: impl Fn(ValueId) -> i64,
    addresses: &mut Addresses,
) -> Result<i64> {
    let function = &module[module[module.body].operations[0]];
    let region = &module[function.regions[0]];
    let mut steps = vec![];
    list_steps(module, function.regions[0], &mut steps);
    let parameters = steps
        .iter()
        .filter(|&&op| module[op].target == ops::GET_ATTR);
    let parameters = parameters.map(|&op| module[op].results[0]);

    let mut top = shared.top;
    for value in region.arguments.iter().copied().chain(parameters) {
        if module[value].typ.space() != Some(Space::Dram) {
            continue;
        }
        let (name, size) = (&module[value].name, bytes(value));
        let held = shared.held.get(name).copied();
        let (start, end) = held.unwrap_or((top, top + size));
        if end - start != size {
            return fail(format!(
                "%{name} has {size} bytes, but {} in a program before",
                end - start
            ));
        }
        if held.is_none() {
            top = end;
        }
        let stride = 0;
        addresses.insert(value, Allocation { start, end, stride });
    }

    let mut blocks: IndexMap<ValueId, Block> = IndexMap::new();
    for (step, &op) in steps.iter().enumerate() {
        let inside = module[op].regions.iter();
        let inside = inside.flat_map(|&region| module.walk(region));
        for op in std::iter::once(op).chain(inside) {
            for value in module[op].all_input_values() {
                if let Some(block) = blocks.get_mut(&module.buffer(value)) {
                    block.death = step;
                }
            }
            for &buffer in &module[op].results {
                let is_made = module[op].target == ops::ALLOC && !is_left_out(module, buffer);
                if is_made && module[buffer].typ.space() == Some(Space::Dram) {
                    blocks.insert(buffer, Block::new(bytes(buffer), step));
                }
            }
        }
    }
    let (buffers, mut blocks): (Vec<_>, Vec<_>) = blocks.into_iter().unzip();
    let total = pack(&mut blocks, false);
    for (buffer, block) in buffers.into_iter().zip(blocks) {
        let start = top + block.at;
        let end = start + block.bytes;
        let stride = 0;
        addresses.insert(buffer, Allocation { start, end, stride });
    }
    Ok(top + total)
}

/// Whether a buffer would take one of several results of an op of PyTorch, and
/// nobody reads it. The op then does not write that result, which has no place.
pub fn is_left_out(module: &Module, buffer: ValueId) -> bool {
    let [user] = module[buffer].users[..] else {
        return false;
    };
    let schema = module[user].target.schema();
    let results = schema.arguments.iter().filter(|a| is_written(&a.alias));
    schema.writes_of.is_some() && results.count() > 1
}

/// The operations of the function one after the other, those of a kernel in its
/// place. A loop or a condition is one step.
fn list_steps(module: &Module, region: RegionId, steps: &mut Vec<OpId>) {
    for &op in &module[region].operations {
        match module[op].target {
            ops::KERNEL => list_steps(module, module[op].regions[0], steps),
            _ => steps.push(op),
        }
    }
}

/// How many elements a buffer has without its slots, and the slots.
pub fn size_of(module: &Module, buffer: ValueId) -> Result<(i64, i64)> {
    let elements: i64 = module[buffer].typ.shape().iter().product();
    let slots = module.slots(buffer)?;
    Ok((elements / slots, slots))
}
