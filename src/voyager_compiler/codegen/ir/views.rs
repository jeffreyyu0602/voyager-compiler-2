//! The views that ops of PyTorch give of an array: the same memory, with other
//! dims.
//!
//! The type of a view comes with the op, as that of any op of PyTorch. A wrong
//! one on a memref would silently read other elements, so it is checked.
use super::module::{fail, Arg, Layout, Module, OpId, Operation, Result, Source, Type, ValueId};
use super::ops::{self, is_written, Target};
use indexmap::IndexMap;

/// A dim of an array: how many elements it has, and how far apart they lie.
pub type Dim = (i64, i64);

/// Checks `given`, the type of the view that `op` gives of its argument `self`:
/// it has the elements the op says, each where it lies in the operand.
pub fn check(module: &Module, op: &Operation, given: &Type) -> Result<()> {
    let operand = &module[op.arg::<ValueId>("self")?].typ;
    match (type_of(op, operand, given)?, operand) {
        (Some(expected), _) if place(&expected) != place(given) => {
            fail(format!("it is {expected}"))
        }
        (None, Type::Memref { .. }) => fail("this view of a memref is not checked yet"),
        _ => Ok(()),
    }
}

impl Module {
    /// How many dims ahead count the blocks of rows that a value is, and the table of the first
    /// row of each. Rows that are picked have no dim for the rows of a block, and one that is
    /// picked alone has none at all: it lies in one piece, so it can be read in any dims.
    pub fn table_of_blocks(&self, value: ValueId) -> Option<(usize, ValueId)> {
        let blocks = self.first_form(value);
        let op = &self[self.maker(blocks)?];
        let dims = match op.target {
            ops::GATHER_BLOCKS => 2,
            ops::INDEX_SELECT
                if op.arg::<i64>("dim").is_ok_and(|dim| dim == 0) && self.shape(blocks)[0] == 1 =>
            {
                0
            }
            ops::INDEX_SELECT if op.arg::<i64>("dim").is_ok_and(|dim| dim == 0) => 1,
            _ => return None,
        };
        let is_kept = self.shape(value).starts_with(&self.shape(blocks)[..dims]);
        let first = *op.all_input_values().get(1)?;
        is_kept.then_some((dims, first))
    }
    /// The rows that blocks of rows are picked from.
    pub fn rows_of(&self, blocks: ValueId) -> Option<ValueId> {
        let op = self.maker(self.first_form(blocks))?;
        self[op].all_input_values().first().copied()
    }
    /// The value that others only show in other dims, as `value` may.
    pub fn first_form(&self, value: ValueId) -> ValueId {
        match self.maker(value).filter(|&op| self.regroups(op)) {
            Some(op) => self.first_form(self[op].all_input_values()[0]),
            None => value,
        }
    }
    /// The rows that a value gives, if it is blocks that are only written over these, and the
    /// table of the first row of each.
    pub fn rows_given(&self, value: ValueId) -> Option<(ValueId, ValueId)> {
        let mut blocks = value;
        loop {
            let &[user] = &self[blocks].users[..] else {
                return None;
            };
            let op = &self[user];
            if self.regroups(user) {
                blocks = op.results[0];
                continue;
            }
            if op.target != ops::SCATTER_BLOCKS || op.args[0] != Arg::Value(blocks) {
                return None;
            }
            let is_kept = self.shape(value).starts_with(&self.shape(blocks)[..2]);
            let first = op.all_input_values()[1];
            return is_kept.then_some((op.results[0], first));
        }
    }
    /// Whether an op gives its operand in other dims.
    fn regroups(&self, op: OpId) -> bool {
        let op = &self[op];
        !op.results.is_empty() && matches!(self.move_of(op), Ok(Some(Move::View)))
    }

    /// Makes a view of a buffer. Its type follows from that of its operand; an
    /// error if the buffer has no such view.
    pub fn create_view(&mut self, target: Target, args: Vec<Arg>, name: &str) -> Result<ValueId> {
        let view = Operation {
            name: name.to_string(),
            target,
            args,
            kwargs: IndexMap::new(),
            regions: vec![],
            results: vec![],
            parent: self.body,
        };
        let operand = &self[view.arg::<ValueId>("self")?].typ;
        let Some(typ) = type_of(&view, operand, operand)? else {
            return fail(format!("{target} of a buffer is not built"));
        };
        let made = self.create_node(target, view.args, view.kwargs, vec![], vec![typ], name)?;
        Ok(self[made].results[0])
    }

    /// The value in whose memory `value` lies: what a view, or a view of one, is
    /// taken of.
    pub fn viewed(&self, value: ValueId) -> ValueId {
        match self[value].source {
            Source::Result(op) if is_view(self[op].target) => {
                self.viewed(self[op].all_input_values()[0])
            }
            _ => value,
        }
    }
}

impl Module {
    /// The buffer that `part` is, or is a part of: an `alloc`, an input or a
    /// parameter.
    pub fn buffer(&self, part: ValueId) -> ValueId {
        match self[part].source {
            Source::Result(op) if self[op].target == ops::SUBVIEW || is_view(self[op].target) => {
                self.buffer(self[op].all_input_values()[0])
            }
            _ => part,
        }
    }

    /// How many tiles a buffer holds in turn.
    pub fn slots(&self, buffer: ValueId) -> Result<i64> {
        match self[buffer].source {
            Source::Result(op) if self[op].target == ops::ALLOC => {
                Ok(self[op].arg::<i64>("num_slots")?.max(1))
            }
            _ => Ok(1),
        }
    }
}

/// What an op does that moves elements and computes nothing. Its dims count from
/// the front.
#[derive(Clone, Debug, PartialEq)]
pub enum Move {
    /// The same elements in the same order.
    View,
    Permute(Vec<usize>),
    /// Every `step`-th element of a dim from `start` on, as many as the result
    /// has.
    Slice {
        dim: usize,
        start: i64,
        step: i64,
    },
    /// Repeats dims of one element. New dims stand in front.
    Expand,
    /// `fill` around the elements: so many ahead of them, by dim.
    Pad {
        before: Vec<i64>,
        fill: f64,
    },
}

impl Module {
    /// What `op` moves; None for an op that does something else.
    pub fn move_of(&self, op: &Operation) -> Result<Option<Move>> {
        let (Some(&source), 1) = (op.all_input_values().first(), op.results.len()) else {
            return Ok(None);
        };
        let (shape, rank) = (self.shape(source), self.shape(source).len());
        let is_whole = self.shape(op.results[0]) == shape;
        let same_type = self[source].typ == self[op.results[0]].typ;
        Ok(Some(match op.target {
            ops::CAST if same_type => Move::View,
            ops::VIEW | ops::RESHAPE | ops::UNSQUEEZE | ops::SQUEEZE_DIM | ops::SQUEEZE_DIMS => {
                Move::View
            }
            ops::ALIAS | ops::LIFT_FRESH_COPY | ops::CLONE => Move::View,
            ops::SLICE | ops::EXPAND | ops::PAD if is_whole => Move::View,
            ops::PERMUTE => {
                let order = places(op.arg("dims")?, rank)?;
                let long = order.iter().filter(|&&dim| shape[dim] != 1);
                match long.is_sorted() {
                    true => Move::View,
                    false => Move::Permute(order),
                }
            }
            ops::SLICE => {
                let dim = places(vec![op.arg("dim")?], rank)?[0];
                let start: Option<&Arg> = op.arg("start")?;
                let start = start.map_or(Some(0), |start| constant(start, shape[dim]));
                let Some(start) = start else {
                    return Ok(None);
                };
                Move::Slice {
                    dim,
                    start: start.clamp(0, shape[dim]),
                    step: op.arg("step")?,
                }
            }
            ops::EXPAND => Move::Expand,
            ops::PAD => {
                // Given for the last dim first, ahead of it and behind it.
                let pads: Vec<i64> = op.arg("pad")?;
                let ahead = |dim: usize| pads.get(2 * (rank - 1 - dim)).copied().unwrap_or(0);
                if pads.iter().any(|&pad| pad < 0) {
                    let to = self.shape(op.results[0]);
                    let mut changed = (0..rank).filter(|&dim| to[dim] != shape[dim]);
                    let (Some(dim), None) = (changed.next(), changed.next()) else {
                        return Ok(None);
                    };
                    // One that crops both ends is a slice.
                    let is_crop = ahead(dim) <= 0 && to[dim] - ahead(dim) <= shape[dim];
                    return Ok(is_crop.then(|| Move::Slice {
                        dim,
                        start: -ahead(dim),
                        step: 1,
                    }));
                }
                let fill = match op.arg::<&Arg>("value")? {
                    Arg::Int(fill) => *fill as f64,
                    Arg::Float(fill) => *fill,
                    _ => return Ok(None),
                };
                let before = (0..rank).map(ahead).collect();
                Move::Pad { before, fill }
            }
            _ => return Ok(None),
        }))
    }
}

/// Whether an op gives a view of its first operand, and moves nothing.
pub fn is_view(op: Target) -> bool {
    let returns = &op.schema().returns;
    let is_view = |alias: &Option<String>| alias.is_some() && !is_written(alias);
    returns.iter().any(|returned| is_view(&returned.alias))
}

/// The type of the view that `op` gives of `operand`; None for an op that nobody
/// has needed yet. `given` tells how long a slice between computed bounds is.
pub fn type_of(op: &Operation, operand: &Type, given: &Type) -> Result<Option<Type>> {
    let Some((dims, offset)) = viewed(op, operand, given)? else {
        return Ok(None);
    };
    Ok(Some(laid_out(operand, dims, offset)))
}

/// `typ` with other dims and another offset.
fn laid_out(typ: &Type, dims: Vec<Dim>, offset: Option<i64>) -> Type {
    let (sizes, strides) = dims.into_iter().unzip();
    let mut typ = typ.clone();
    match &mut typ {
        Type::Memref { shape, layout, .. } => {
            *shape = sizes;
            *layout = Some(Layout { strides, offset });
        }
        Type::Tensor { shape, .. } => *shape = sizes,
        Type::Index | Type::Bool => {}
    }
    typ
}

/// The dims and the offset of the view that `op` gives of `operand`; None for
/// an op that nobody has needed yet.
pub fn viewed(
    op: &Operation,
    operand: &Type,
    given: &Type,
) -> Result<Option<(Vec<Dim>, Option<i64>)>> {
    let Layout {
        strides,
        mut offset,
    } = layout_of(operand);
    let mut dims: Vec<Dim> = operand.shape().iter().copied().zip(strides).collect();
    let rank = dims.len();
    match op.target {
        ops::PERMUTE => {
            let order = places(op.arg("dims")?, rank)?;
            if order.len() != rank || (0..rank).any(|dim| !order.contains(&dim)) {
                return fail("dims has each dim once");
            }
            dims = order.into_iter().map(|dim| dims[dim]).collect();
        }
        ops::UNSQUEEZE => dims.insert(places(vec![op.arg("dim")?], rank + 1)?[0], (1, 0)),
        ops::SQUEEZE_DIM => {
            let dim = places(vec![op.arg("dim")?], rank)?[0];
            if dims[dim].0 == 1 {
                dims.remove(dim);
            }
        }
        ops::SQUEEZE_DIMS => {
            let named = places(op.arg("dim")?, rank)?;
            let kept = (0..rank).filter(|dim| dims[*dim].0 != 1 || !named.contains(dim));
            dims = kept.map(|dim| dims[dim]).collect();
        }
        ops::EXPAND => {
            let sizes: Vec<i64> = op.arg("size")?;
            // Dims it adds stand in front.
            let added = sizes.len().saturating_sub(rank);
            dims.splice(0..0, vec![(1, 0); added]);
            for (dim, size) in dims.iter_mut().zip(sizes) {
                match dim.0 {
                    _ if size == -1 || size == dim.0 => {}
                    1 => *dim = (size, 0),
                    _ => return fail("it repeats dims of one element"),
                }
            }
        }
        ops::SELECT_INT => {
            let dim = places(vec![op.arg("dim")?], rank)?[0];
            let (size, stride) = dims.remove(dim);
            let index = constant(op.arg("index")?, size);
            if index.is_some_and(|index| !(0..size).contains(&index)) {
                return fail(format!("dim {dim} has {size} elements"));
            }
            offset = offset.zip(index).map(|(at, index)| at + index * stride);
        }
        ops::SLICE => {
            let dim = places(vec![op.arg("dim")?], rank)?[0];
            let (size, stride) = dims[dim];
            let step: i64 = op.arg("step")?;
            if step < 1 {
                return fail("it steps forward");
            }
            let bound = |name, default| -> Result<Option<i64>> {
                let bound: Option<&Arg> = op.arg(name)?;
                let bound = bound.map_or(Some(default), |bound| constant(bound, size));
                Ok(bound.map(|bound| bound.clamp(0, size)))
            };
            let (start, end) = (bound("start", 0)?, bound("end", size)?);
            offset = offset.zip(start).map(|(at, start)| at + start * stride);
            let count = |(start, end): (i64, i64)| ((end - start).max(0) + step - 1) / step;
            // Only the type tells how many lie between computed bounds.
            let count = start.zip(end).map(count);
            let count = count.or(given.shape().get(dim).copied());
            dims[dim] = (count.unwrap_or(size), stride * step);
        }
        ops::VIEW => dims = regrouped(&dims, op.arg("size")?)?,
        ops::RESHAPE => dims = regrouped(&dims, op.arg("shape")?)?,
        _ => return Ok(None),
    }
    Ok(Some((dims, offset)))
}

/// Whether a view has the elements of its operand in the same order, all of
/// them, if those lie one behind the other: it only gives them another shape.
pub fn keeps_order(module: &Module, op: &Operation) -> Result<bool> {
    let operand = module[op.all_input_values()[0]].typ.as_tensor();
    let given = &module[op.results[0]].typ;
    let Some((dims, offset)) = viewed(op, &operand, given)? else {
        return Ok(false);
    };
    let mut behind = 1;
    for (size, stride) in dims.into_iter().rev().filter(|&(size, _)| size != 1) {
        if stride != behind {
            return Ok(false);
        }
        behind *= size;
    }
    Ok(offset == Some(0) && behind == operand.shape().iter().product::<i64>())
}

/// The type of a buffer, or of a part of one, seen in another shape. An error
/// if its elements do not lie so.
pub fn reshaped(typ: &Type, shape: &[i64]) -> Result<Type> {
    let Layout { strides, offset } = layout_of(typ);
    let dims: Vec<Dim> = typ.shape().iter().copied().zip(strides).collect();
    Ok(laid_out(typ, regrouped(&dims, shape.to_vec())?, offset))
}

/// The type of `count` elements of a buffer along a dim.
pub fn part(typ: &Type, dim: usize, count: i64) -> Type {
    let Layout { strides, .. } = layout_of(typ);
    let mut dims: Vec<Dim> = typ.shape().iter().copied().zip(strides).collect();
    dims[dim].0 = count;
    laid_out(typ, dims, None)
}

/// Whether elements that lie so, as many along each dim and so far apart, lie so evenly that
/// they can be seen in this shape.
pub fn has_view(dims: &[Dim], shape: &[i64]) -> bool {
    regrouped(dims, shape.to_vec()).is_ok()
}

/// `dims` in another shape, one size of which can be -1. An error where
/// elements that follow each other in it do not lie evenly.
fn regrouped(dims: &[Dim], mut shape: Vec<i64>) -> Result<Vec<Dim>> {
    let none = |shape: &[i64]| {
        let sizes: Vec<i64> = dims.iter().map(|dim| dim.0).collect();
        fail(format!(
            "elements of {sizes:?} do not lie evenly in {shape:?}"
        ))
    };
    if let Some(open) = shape.iter().position(|&size| size == -1) {
        shape[open] = 1;
        let others: i64 = shape.iter().product();
        shape[open] = dims.iter().map(|dim| dim.0).product::<i64>() / others.max(1);
    }
    // Dims whose elements lie evenly through all of them count as one.
    let mut runs: Vec<Dim> = vec![];
    for &(size, stride) in dims.iter().filter(|dim| dim.0 != 1) {
        match runs.last_mut() {
            Some((count, step)) if *step == size * stride => {
                (*count, *step) = (*count * size, stride);
            }
            _ => runs.push((size, stride)),
        }
    }
    let mut regrouped = vec![];
    let (mut left, mut stride) = (1, 0);
    for &size in shape.iter().rev() {
        if size != 1 && left == 1 {
            (left, stride) = runs.pop().unwrap_or((1, 0));
        }
        if size < 1 || left % size != 0 {
            return none(&shape);
        }
        regrouped.push((size, stride));
        (left, stride) = (left / size, stride * size);
    }
    regrouped.reverse();
    match left == 1 && runs.is_empty() {
        true => Ok(regrouped),
        false => none(&shape),
    }
}

/// Where the elements of an array lie. Those of a whole buffer, and of a
/// tensor, count as one behind the other.
pub fn layout_of(typ: &Type) -> Layout {
    if let Type::Memref {
        layout: Some(layout),
        ..
    } = typ
    {
        return layout.clone();
    }
    let shape = typ.shape();
    let behind = |dim: usize| shape[dim + 1..].iter().product();
    Layout {
        strides: (0..shape.len()).map(behind).collect(),
        offset: Some(0),
    }
}

/// Whether the elements of an array lie one behind the other, in its order.
pub fn is_dense(typ: &Type) -> bool {
    let own = typ.shape().iter().zip(layout_of(typ).strides);
    let (mut own, mut behind) = (own.rev().filter(|dim| *dim.0 != 1), 1);
    own.all(|(size, stride)| {
        let is_next = stride == behind;
        behind *= size;
        is_next
    })
}

/// All that tells an array from another. How far apart the elements of a dim
/// lie means nothing if it has one.
fn place(typ: &Type) -> impl PartialEq {
    let Layout { strides, offset } = layout_of(typ);
    let strides = typ.shape().iter().zip(strides);
    let strides = strides.filter_map(|(&size, stride)| (size != 1).then_some(stride));
    let strides: Vec<_> = strides.collect();
    let space = match typ {
        Type::Memref { space, .. } => Some(*space),
        _ => None,
    };
    (typ.as_tensor(), space, strides, offset)
}

/// Dims as PyTorch counts them, a negative one from the end.
pub(super) fn places(dims: Vec<i64>, rank: usize) -> Result<Vec<usize>> {
    let place = |dim: i64| {
        let place = if dim < 0 { dim + rank as i64 } else { dim };
        match (0..rank as i64).contains(&place) {
            true => Ok(place as usize),
            false => fail(format!("it has no dim {dim}")),
        }
    };
    dims.into_iter().map(place).collect()
}

/// An index into a dim of this size, a negative one from the end; None if it is
/// computed.
fn constant(index: &Arg, size: i64) -> Option<i64> {
    match index {
        Arg::Int(index) if *index < 0 => Some(index + size),
        Arg::Int(index) => Some(*index),
        _ => None,
    }
}
