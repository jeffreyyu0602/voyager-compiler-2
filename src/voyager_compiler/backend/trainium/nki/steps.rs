//! Cuts a program into NKI kernels and statements of the host program (`nki.md`, "Kernels and
//! program").
//!
//! It asks for the buffers of a kernel only, never for what the kernel computes.
use crate::codegen::bufferize::Dtypes;
use crate::codegen::ir::module::{
    fail, Arg, Layout, Module, OpId, RegionId, Result, Source, Space, Type, ValueId,
};
use crate::codegen::ir::ops::{self, is_written};
use crate::codegen::ir::views::{is_view, layout_of, reshaped};
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};

/// What the host program does one after the other.
pub enum Step {
    /// Kernels that are one NKI kernel.
    Kernels(Vec<OpId>),
    /// An op on tensors in DRAM.
    Statement(OpId),
    /// A branch of the model, with the steps of each side.
    Branch(OpId, Vec<Vec<Step>>),
    /// A layer of the model ends here, or the first one begins.
    Border,
}

/// The layer of the model that an operation of the function belongs to, by its name.
pub type Layers = HashMap<String, String>;

/// The steps of a program. From here on a kernel writes only into tensors that its NKI kernel
/// makes: where it wrote into a part of one that is there before, it makes that part, and a
/// statement behind the NKI kernel copies it in.
pub fn cut(module: &mut Module, dtypes: &mut Dtypes, layers: &Layers) -> Result<Vec<Step>> {
    let function = module[module[module.body].operations[0]].regions[0];
    let borders = borders(module, function, layers);
    let mut cutter = Cutter {
        module,
        dtypes,
        borders,
        there: HashSet::new(),
        made: HashSet::new(),
        kernels: vec![],
        parts: vec![],
    };
    cutter.region(function)
}

/// The operations ahead of which the layer changes. One that is in no layer belongs to the one
/// before it, but for those behind the last.
fn borders(module: &Module, function: RegionId, layers: &Layers) -> HashSet<OpId> {
    let runs = module[function].operations.iter().copied();
    let runs: Vec<_> = runs.filter(|&op| !names_only(module, op)).collect();
    let mut borders = HashSet::new();
    let (mut last, mut behind) = (None, None);
    for (nth, &op) in runs.iter().enumerate() {
        let own = layers.get(&module[op].name);
        if own.is_some() && own != last {
            borders.insert(op);
        }
        if own.is_some() {
            (last, behind) = (own, runs.get(nth + 1));
        }
    }
    borders.extend(behind);
    borders
}

/// Whether an operation only names memory.
fn names_only(module: &Module, op: OpId) -> bool {
    let target = module[op].target;
    [ops::GET_ATTR, ops::ALLOC, ops::SUBVIEW].contains(&target) || is_view(target)
}

struct Cutter<'a> {
    module: &'a mut Module,
    dtypes: &'a mut Dtypes,
    borders: HashSet<OpId>,
    /// The buffers that hold something ahead of the NKI kernel that is being gathered.
    there: HashSet<ValueId>,
    /// Those that it makes.
    made: HashSet<ValueId>,
    kernels: Vec<OpId>,
    /// The parts of others that it makes.
    parts: Vec<Part>,
}

struct Part {
    /// The part as the kernel had it.
    of: ValueId,
    made: ValueId,
}

/// Where a part lies in its buffer: its first element along each dim, and how many.
pub struct Block {
    pub starts: Vec<i64>,
    pub sizes: Vec<i64>,
    /// Whether it has the elements in the order of the buffer.
    is_in_order: bool,
}

/// A tensor in DRAM that a kernel reads or writes: which operation does, and the buffer or
/// part as the function around the kernel has it.
pub struct Access {
    op: OpId,
    /// The argument of the operation that is the tensor.
    argument: String,
    pub value: ValueId,
    pub is_write: bool,
    /// The views in the kernel through which the operation names it, the last one first.
    views: Vec<OpId>,
}

impl Cutter<'_> {
    fn region(&mut self, region: RegionId) -> Result<Vec<Step>> {
        let mut steps = vec![];
        for op in self.module[region].operations.clone() {
            if names_only(self.module, op) {
                continue;
            }
            if self.borders.contains(&op) {
                self.end(op, &mut steps)?;
                steps.push(Step::Border);
            }
            match self.module[op].target {
                ops::KERNEL => self.kernel(op, &mut steps)?,
                ops::IF => {
                    self.end(op, &mut steps)?;
                    let sides = self.module[op].regions.clone();
                    let sides = sides.into_iter().map(|side| self.region(side));
                    steps.push(Step::Branch(op, sides.collect::<Result<_>>()?));
                }
                ops::RETURN | ops::SCF_YIELD => self.end(op, &mut steps)?,
                _ => {
                    self.end(op, &mut steps)?;
                    self.state(op, &mut steps);
                }
            }
        }
        Ok(steps)
    }

    /// Notes a statement.
    fn state(&mut self, op: OpId, steps: &mut Vec<Step>) {
        for value in written_by(self.module, op) {
            self.there.insert(self.module.buffer(value));
        }
        steps.push(Step::Statement(op));
    }

    /// Ends the NKI kernel ahead of `next`: its kernels, and the copies of the parts it made.
    fn end(&mut self, next: OpId, steps: &mut Vec<Step>) -> Result<()> {
        if self.kernels.is_empty() {
            return Ok(());
        }
        steps.push(Step::Kernels(std::mem::take(&mut self.kernels)));
        self.there.extend(self.made.drain());
        for part in std::mem::take(&mut self.parts) {
            let outer = self.module.inserting_before(next);
            let name = format!("{}_copy", self.module[part.of].name);
            let made = vec![Arg::Value(part.made)];
            self.module
                .compute_into(ops::CLONE, made, IndexMap::new(), &[part.of], &name)?;
            self.module.inserting_at(outer);
            let region = &self.module[self.module[next].parent].operations;
            let place = region.iter().position(|&op| op == next).unwrap_or(1);
            let copy = region[place - 1];
            self.state(copy, steps);
        }
        Ok(())
    }

    /// Adds a kernel to the NKI kernel, or begins another with it.
    fn kernel(&mut self, kernel: OpId, steps: &mut Vec<Step>) -> Result<()> {
        let accesses = accesses(self.module, kernel);
        let mut read = vec![];
        for access in &accesses {
            match self.made_part(access) {
                Some(None) => {}
                Some(Some(part)) => read.push((access, part)),
                // It needs the tensor with that part in it.
                None => {
                    self.end(kernel, steps)?;
                    read.clear();
                    break;
                }
            }
        }
        let outer = self.module.inserting_before(kernel);
        for (access, part) in read {
            let inside = Arg::Value(self.part_of(access.value, part)?);
            self.module
                .update_arg(access.op, &access.argument, inside)?;
        }
        for access in accesses.iter().filter(|access| access.is_write) {
            let buffer = self.module.buffer(access.value);
            if !self.is_there(buffer) {
                self.made.insert(buffer);
                continue;
            }
            let known = self.parts.iter().find(|part| part.of == access.value);
            let made = match known.map(|part| part.made) {
                Some(made) => made,
                None => self.make(access.value)?,
            };
            let seen = self.seen_through(made, access)?;
            self.module
                .update_arg(access.op, &access.argument, Arg::Value(seen))?;
        }
        self.module.inserting_at(outer);
        self.kernels.push(kernel);
        Ok(())
    }

    /// Whether a buffer holds something that the NKI kernel has not made.
    fn is_there(&self, buffer: ValueId) -> bool {
        let is_given = match self.module[buffer].source {
            Source::Result(op) => self.module[op].target == ops::GET_ATTR,
            Source::Argument(_) => true,
        };
        is_given || self.there.contains(&buffer)
    }

    /// A buffer in the views through which an operation of a kernel names another one.
    fn seen_through(&mut self, buffer: ValueId, access: &Access) -> Result<ValueId> {
        let outer = self.module.inserting_before(access.op);
        let mut seen = buffer;
        for &view in access.views.iter().rev() {
            let (target, mut arguments) =
                (self.module[view].target, self.module[view].args.clone());
            arguments[0] = Arg::Value(seen);
            seen = self.module.create_view(target, arguments, "seen")?;
        }
        self.module.inserting_at(outer);
        Ok(seen)
    }

    /// A buffer for a part of a tensor that is there.
    fn make(&mut self, of: ValueId) -> Result<ValueId> {
        let Type::Memref { shape, dtype, .. } = self.module[of].typ.clone() else {
            return fail("a store into no buffer");
        };
        let name = format!("{}_made", self.module[of].name);
        let made = self.module.alloc(&shape, &dtype, Space::Dram, 1, &name)?;
        let buffer = &self.module[self.module.buffer(of)].name;
        if let Some(held) = self.dtypes.get(buffer).cloned() {
            self.dtypes.insert(self.module[made].name.clone(), held);
        }
        self.parts.push(Part { of, made });
        self.made.insert(made);
        Ok(made)
    }

    /// Which of the parts made so far has what is read, by its place; Some(None) if none has
    /// anything of it. None if it is in no part whole, or is written.
    fn made_part(&self, access: &Access) -> Option<Option<usize>> {
        let module = &*self.module;
        let buffer = module.buffer(access.value);
        let block = block_of(module, access.value);
        let mut found = None;
        for (nth, part) in self.parts.iter().enumerate() {
            if module.buffer(part.of) != buffer {
                continue;
            }
            let (Some(block), Some(made)) = (&block, block_of(module, part.of)) else {
                return None;
            };
            if block.is_apart(&made) {
                continue;
            }
            let is_inside = block.is_inside(&made) && block.is_in_order && made.is_in_order;
            if access.is_write || !access.views.is_empty() || !is_inside {
                return None;
            }
            found = Some(nth);
        }
        Some(found)
    }

    /// The same elements as `value`, in the part that has them.
    fn part_of(&mut self, value: ValueId, part: usize) -> Result<ValueId> {
        let Part { of, made } = self.parts[part];
        let (Some(own), Some(whole)) = (block_of(self.module, value), block_of(self.module, of))
        else {
            return fail("a part that lies nowhere");
        };
        let starts = own.starts.iter().zip(&whole.starts);
        let starts = starts.map(|(own, whole)| Arg::Int(own - whole)).collect();
        let ones = vec![1; own.sizes.len()];
        let made = self.module.reshaped(made, &whole.sizes)?;
        let inside = self.module.subview(made, starts, &own.sizes, &ones, &[])?;
        let shape = self.module[value].typ.shape().to_vec();
        self.module.reshaped(inside, &shape)
    }
}

impl Block {
    fn is_apart(&self, other: &Self) -> bool {
        self.dims_with(other)
            .any(|([a, m], [b, n])| a + m <= b || b + n <= a)
    }
    fn is_inside(&self, other: &Self) -> bool {
        self.dims_with(other)
            .all(|([a, m], [b, n])| a >= b && a + m <= b + n)
    }
    fn dims_with<'a>(&'a self, other: &'a Self) -> impl Iterator<Item = ([i64; 2], [i64; 2])> + 'a {
        let own = self.starts.iter().zip(&self.sizes);
        let others = other.starts.iter().zip(&other.sizes);
        own.zip(others).map(|((&a, &m), (&b, &n))| ([a, m], [b, n]))
    }
}

/// The smallest block of its buffer that has all elements of a part; None if only the running
/// program knows where it lies.
pub fn block_of(module: &Module, part: ValueId) -> Option<Block> {
    let buffer = &module[module.buffer(part)].typ;
    let steps = layout_of(buffer).strides;
    let place = |offset: i64| -> Vec<i64> {
        let dims = steps.iter().zip(buffer.shape());
        dims.map(|(&step, &size)| offset / step.max(1) % size.max(1))
            .collect()
    };
    let own = layout_of(&module[part].typ);
    let first = own.offset?;
    let shape = module[part].typ.shape();
    let reach: i64 = shape
        .iter()
        .zip(&own.strides)
        .map(|(&size, step)| (size - 1).max(0) * step)
        .sum();
    let starts = place(first);
    let ends = place(first + reach);
    let sizes: Vec<i64> = ends
        .iter()
        .zip(&starts)
        .map(|(end, start)| end - start + 1)
        .collect();
    if sizes.iter().any(|&size| size < 1) {
        return None;
    }
    let mut whole = buffer.clone();
    if let Type::Memref { shape, layout, .. } = &mut whole {
        *shape = sizes.clone();
        *layout = Some(Layout {
            strides: steps,
            offset: Some(first),
        });
    }
    let is_in_order = reshaped(&whole, shape).is_ok_and(|typ| {
        let strides = |typ: &Type| -> Vec<i64> {
            let dims = typ.shape().iter().zip(layout_of(typ).strides);
            dims.filter(|dim| *dim.0 != 1).map(|dim| dim.1).collect()
        };
        strides(&typ) == strides(&module[part].typ)
    });
    Some(Block {
        starts,
        sizes,
        is_in_order,
    })
}

/// The buffers and parts of them that an operation writes.
pub fn written_by(module: &Module, op: OpId) -> Vec<ValueId> {
    let schema = module[op].target.schema();
    let written = |name: &str| {
        let argument = schema.arguments.iter().find(|a| a.name == name);
        argument.is_some_and(|a| is_written(&a.alias))
    };
    let named = module[op].named_values().into_iter();
    named
        .filter(|(name, _)| written(name))
        .map(|(_, value)| value)
        .collect()
}

/// Every tensor in DRAM that a kernel reads or writes, in its order.
pub fn accesses(module: &Module, kernel: OpId) -> Vec<Access> {
    let inside = module.walk(module[kernel].regions[0]);
    let own: HashSet<OpId> = inside.iter().copied().collect();
    let mut accesses = vec![];
    for op in inside {
        if names_only(module, op) {
            continue;
        }
        let written = written_by(module, op);
        for (argument, named) in module[op].named_values() {
            if module[named].typ.space() != Some(Space::Dram) {
                continue;
            }
            let (mut value, mut views) = (named, vec![]);
            while let Some(maker) = module.maker(value).filter(|maker| own.contains(maker)) {
                views.push(maker);
                value = module[maker].all_input_values()[0];
            }
            accesses.push(Access {
                op,
                argument: argument.to_string(),
                value,
                is_write: written.contains(&named),
                views,
            });
        }
    }
    accesses
}
