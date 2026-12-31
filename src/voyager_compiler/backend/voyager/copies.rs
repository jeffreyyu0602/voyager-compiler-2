//! What a load, a store or a copy of the CPU moves, and where that lies in DRAM.
use crate::codegen::ir::module::{Arg, Module, OpId, Operation, Result, ValueId};
use crate::codegen::ir::numbers::Numbers;
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::{layout_of, viewed};
use crate::codegen::plan::{Block, Stretch};

/// The part of a buffer in DRAM that a copy moves, and the tile.
pub fn sides(module: &Module, op: OpId) -> Result<(ValueId, ValueId)> {
    let copy = &module[op];
    let (src, dst) = (copy.arg("src")?, copy.arg("dst")?);
    Ok(match copy.target {
        ops::ASYNC_LOAD => (src, dst),
        _ => (dst, src),
    })
}

/// How many elements it moves along each dim of the buffer. A count or a start that follows
/// from what a tensor holds is taken for the whole tile.
pub fn moved(module: &Module, op: OpId, numbers: &Numbers) -> Result<Vec<i64>> {
    let copy = &module[op];
    let (outside, tile) = sides(module, op)?;
    let mut sizes = module[tile].typ.shape().to_vec();
    if let Some(order) = copy.arg::<Option<Vec<i64>>>("permutation")? {
        for (&dim, &size) in order.iter().zip(module[tile].typ.shape()) {
            sizes[dim as usize] = size;
        }
    }
    let offsets: Vec<&Arg> = copy.arg("offsets")?;
    for (dim, pad) in padding(module, op)?.into_iter().enumerate() {
        // Only what lies in the buffer is moved.
        let bound = module[outside].typ.shape()[dim];
        let Some(first) = numbers.get(offsets[dim])? else {
            sizes[dim] = sizes[dim].min(bound);
            continue;
        };
        let first = first.index()? - numbers.index(pad)?;
        sizes[dim] = (first + sizes[dim]).clamp(0, bound) - first.clamp(0, bound);
    }
    for (size, count) in sizes
        .iter_mut()
        .zip(copy.arg::<Option<Vec<&Arg>>>("count")?.iter().flatten())
    {
        if let Some(count) = numbers.get(count)? {
            *size = (*size).min(count.index()?);
        }
    }
    Ok(sizes)
}

fn padding(module: &Module, op: OpId) -> Result<Vec<&Arg>> {
    if module[op].target != ops::ASYNC_LOAD {
        return Ok(vec![]);
    }
    let padding: Option<Vec<&Arg>> = module[op].arg("padding")?;
    Ok(padding.unwrap_or_default())
}

/// The block that a copy moves, so many elements along each dim of the buffer in DRAM.
/// `piece`: how the buffer lies in a larger tensor that its type does not tell of.
pub fn block(module: &Module, op: OpId, sizes: &[i64], piece: Option<Stretch>) -> Result<Block> {
    let (outside, tile) = sides(module, op)?;
    let order: Option<Vec<i64>> = module[op].arg("permutation")?;
    let order = order.unwrap_or_else(|| (0..sizes.len() as i64).collect());
    let order: Vec<usize> = order.into_iter().map(|dim| dim as usize).collect();
    let in_dram = layout_of(&module[outside].typ).strides;
    let on_chip = layout_of(&module[tile].typ).strides;
    let dims = order.iter().zip(on_chip);
    let dims = dims.map(|(&dim, on_chip)| (sizes[dim], [in_dram[dim], on_chip]));
    Ok(Block::new(dims, piece))
}

/// What an op of the CPU that moves elements copies of `value`, and how it lies there and in
/// `into`: a result, or the buffer that the op writes. The DMA goes through a padding as
/// through the rest.
pub fn copied(module: &Module, op: &Operation, value: ValueId, into: ValueId) -> Block {
    let mut op = op.clone();
    let writes_of = op.target.schema().writes_of.as_ref();
    if let Some(Ok(own)) = writes_of.map(|name| Target::find(name)) {
        op.target = own;
    }
    let (value, into) = (&module[value].typ, &module[into].typ);
    let read = match viewed(&op, value, into) {
        Ok(Some((dims, _))) => dims,
        _ => {
            let sizes = match op.target {
                ops::CAT => value.shape(),
                _ => into.shape(),
            };
            let strides = layout_of(value).strides;
            sizes.iter().copied().zip(strides).collect()
        }
    };
    let dims = read.into_iter().zip(layout_of(into).strides);
    let dims = dims.map(|((size, from), to)| (size, [from, to]));
    Block::new(dims, None)
}

/// Elements of a buffer: `length` of them that lie next to each other, again
/// and again at each step of these loops, whose strides are in elements.
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub struct Runs {
    pub first: i64,
    pub length: i64,
    pub outer: Vec<(i64, i64)>,
}

impl Runs {
    /// So many elements along each dim, which lie so far apart, from the first one on.
    pub fn new(first: i64, sizes: &[i64], strides: Vec<i64>) -> Self {
        let dims = sizes.iter().copied().zip(strides);
        let mut outer: Vec<_> = dims.filter(|&(size, _)| size != 1).collect();
        let mut length = 1;
        while let Some(&(size, stride)) = outer.last() {
            if stride != length {
                break;
            }
            length *= size;
            outer.pop();
        }
        Self {
            first,
            length,
            outer,
        }
    }

    /// Those of the elements that a slice takes of a tensor: `sizes`, in steps along `dim`.
    pub fn of_slice(
        first: i64,
        sizes: &[i64],
        mut strides: Vec<i64>,
        dim: usize,
        step: i64,
    ) -> Self {
        strides[dim] *= step;
        Self::new(first, sizes, strides)
    }

    /// Those in which some pieces of a cat of this shape lie in it.
    pub fn of_cat(first: i64, shape: &[i64], dim: usize, pieces: usize, all: usize) -> Self {
        let outer: i64 = shape[..dim].iter().product();
        let row: i64 = shape[dim..].iter().product();
        // As long as they are on average.
        let length = row / all.max(1) as i64;
        let count = match pieces == all && dim == 0 {
            true => 1,
            false => outer * pieces as i64,
        };
        Self {
            first,
            length: outer * length * pieces as i64 / count.max(1),
            outer: vec![(count, length)],
        }
    }

    /// Those that a copy moves, `sizes` of them along each dim. None if they
    /// follow from what a tensor holds.
    pub fn of_copy(
        module: &Module,
        op: OpId,
        numbers: &Numbers,
        sizes: &[i64],
    ) -> Result<Option<Self>> {
        let (outside, _) = sides(module, op)?;
        let strides = layout_of(&module[outside].typ).strides;
        let Ok(mut first) = numbers.offset(module, outside) else {
            return Ok(None);
        };
        let padding = padding(module, op)?;
        let offsets: Vec<&Arg> = module[op].arg("offsets")?;
        for (dim, offset) in offsets.into_iter().enumerate() {
            let Some(mut offset) = numbers.get(offset)?.map(|n| n.index()).transpose()? else {
                return Ok(None);
            };
            if let Some(pad) = padding.get(dim) {
                offset = (offset - numbers.index(pad)?).max(0);
            }
            first += offset * strides[dim];
        }
        Ok(Some(Self::new(first, sizes, strides)))
    }

    pub fn count(&self) -> i64 {
        self.outer.iter().map(|&(count, _)| count).product()
    }

    /// Calls `at` with the first element of each run, and the one behind it.
    pub fn each(&self, mut at: impl FnMut(i64, i64)) {
        for mut nth in 0..self.count() {
            let mut start = self.first;
            for &(count, stride) in self.outer.iter().rev() {
                start += nth % count * stride;
                nth /= count;
            }
            if self.length > 0 {
                at(start, start + self.length);
            }
        }
    }
}
