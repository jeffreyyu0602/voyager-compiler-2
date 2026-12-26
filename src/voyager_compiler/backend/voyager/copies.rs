//! What a load or store moves, and where that lies in its buffer in DRAM.
use crate::codegen::ir::module::{Arg, Module, OpId, Result, ValueId};
use crate::codegen::ir::numbers::Numbers;
use crate::codegen::ir::ops;
use crate::codegen::ir::views::layout_of;

/// The part of a buffer in DRAM that a copy moves, and the tile.
pub fn sides(module: &Module, op: OpId) -> Result<(ValueId, ValueId)> {
    let copy = &module[op];
    let (src, dst) = (copy.arg("src")?, copy.arg("dst")?);
    Ok(match copy.target {
        ops::ASYNC_LOAD => (src, dst),
        _ => (dst, src),
    })
}

/// How many elements it moves along each dim of the buffer. A count that follows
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
        let first = numbers.index(offsets[dim])? - numbers.index(pad)?;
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

/// Elements of a buffer: `length` of them that lie next to each other, again
/// and again at each step of these loops, whose strides are in elements.
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub struct Runs {
    pub first: i64,
    pub length: i64,
    pub outer: Vec<(i64, i64)>,
}

impl Runs {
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
        Ok(Some(Self {
            first,
            length,
            outer,
        }))
    }

    /// Calls `at` with the first element of each run, and the one behind it.
    pub fn each(&self, mut at: impl FnMut(i64, i64)) {
        let count: i64 = self.outer.iter().map(|&(count, _)| count).product();
        for mut nth in 0..count {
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
