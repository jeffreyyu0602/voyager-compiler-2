//! What the ops say of the parts of tensors: which one a slice shows, and which
//! one an update replaces.
use super::places::Place;
use crate::codegen::ir::module::{
    fail, Arg, Contents, Module, OpId, Operation, RegionId, Result, Source, Space, Type, ValueId,
};
use crate::codegen::ir::numbers::is_arithmetic;
use crate::codegen::ir::ops;

/// The tensors an operation reads from around it.
pub fn reads_of(module: &Module, op: OpId) -> Vec<ValueId> {
    let mut reads = module[op].all_input_values();
    let inside = module[op].regions.iter();
    let inside: Vec<_> = inside.flat_map(|&region| module.walk(region)).collect();
    for &inner in &inside {
        for value in module[inner].all_input_values() {
            let is_own = match module[value].source {
                Source::Result(maker) => inside.contains(&maker),
                Source::Argument(_) => false,
            };
            if !is_own && !reads.contains(&value) {
                reads.push(value);
            }
        }
    }
    reads.retain(|&v| !matches!(module[v].typ, Type::Index | Type::Bool));
    reads
}

impl Operation {
    /// Whether it gives its first operand with a part of it replaced.
    pub fn is_update(&self) -> bool {
        let updates = [ops::INDEX_PUT, ops::SLICE_SCATTER, ops::SELECT_SCATTER];
        updates.contains(&self.target)
    }

    /// Whether it gives a tensor that can lie in the memory of another one: not one that is held
    /// already, as a parameter, nor what the branches of a `cond` or a scatter of blocks give.
    pub fn makes_anew(&self) -> bool {
        ![ops::GET_ATTR, ops::IF, ops::SCATTER_BLOCKS].contains(&self.target)
    }
}

/// The part of its operand that a slice or select shows, if its elements lie
/// next to each other.
pub fn shown(module: &Module, op: &Operation) -> Result<Option<(usize, Arg)>> {
    let (ops::SLICE | ops::SELECT_INT) = op.target else {
        return Ok(None);
    };
    let shape = module[op.arg::<ValueId>("self")?].typ.shape();
    let dim = place_of(op.arg("dim")?, shape.len());
    let (start, is_run) = if op.target == ops::SELECT_INT {
        (Some(op.arg("index")?), shape[..dim].iter().all(|&n| n == 1))
    } else {
        let end: Option<&Arg> = op.arg("end")?;
        let is_known = !matches!(end, Some(Arg::Value(_)));
        (op.arg("start")?, is_known && op.arg::<i64>("step")? == 1)
    };
    let start = from_first(start, shape[dim]);
    Ok((is_run && matches!(start, Arg::Int(_))).then_some((dim, start)))
}

/// Where a part starts, as an argument of an op tells it: a negative number
/// counts from the end, none is the first element.
fn from_first(start: Option<&Arg>, length: i64) -> Arg {
    match start {
        None => Arg::Int(0),
        Some(Arg::Int(start)) if *start < 0 => Arg::Int((start + length).max(0)),
        Some(Arg::Int(start)) => Arg::Int(*start.min(&length)),
        Some(start) => start.clone(),
    }
}

/// The part of a tensor that an update replaces.
#[derive(Clone)]
pub struct Replaced {
    pub of: ValueId,
    /// What replaces it.
    pub by: ValueId,
    pub dim: usize,
    pub start: Arg,
    /// The shape of the part, with all dims of the tensor.
    pub shape: Vec<i64>,
}

impl Replaced {
    pub fn place(&self) -> Place {
        let part = (self.dim, self.start.clone());
        Place::new(self.of, Some(part), self.shape.clone())
    }
}

/// The part that an update replaces, if its elements lie next to each other
/// along the dim and it is known where before the kernels around it run.
pub fn replaced(module: &Module, op: &Operation) -> Result<Option<Replaced>> {
    let is_run = match op.target {
        ops::INDEX_PUT => !op.arg::<bool>("accumulate")?,
        ops::SLICE_SCATTER => op.arg::<i64>("step")? == 1,
        ops::SELECT_SCATTER => true,
        _ => false,
    };
    if !is_run {
        return Ok(None);
    }
    let of: ValueId = op.arg("self")?;
    let whole = module[of].typ.shape();
    let mut shape = whole.to_vec();
    let (by, dim, start) = if op.target == ops::INDEX_PUT {
        let by: ValueId = op.arg("values")?;
        let Some((dim, start)) = rows_of(module, op, module[by].typ.shape())? else {
            return Ok(None);
        };
        shape[dim] = module[by].typ.shape()[dim];
        (by, dim, start)
    } else {
        let by: ValueId = op.arg("src")?;
        let dim = place_of(op.arg("dim")?, whole.len());
        let start = if op.target == ops::SLICE_SCATTER {
            shape[dim] = module[by].typ.shape()[dim];
            op.arg("start")?
        } else {
            shape[dim] = 1;
            Some(op.arg("index")?)
        };
        (by, dim, from_first(start, whole[dim]))
    };
    let is_known = is_known(module, &start, op.parent);
    Ok(is_known.then_some(Replaced {
        of,
        by,
        dim,
        start,
        shape,
    }))
}

/// Where the `rows` of an `index_put` go: the dim and the first position, if
/// the positions count up one by one. The op that makes the positions tells,
/// never their contents.
fn rows_of(module: &Module, op: &Operation, rows: &[i64]) -> Result<Option<(usize, Arg)>> {
    let kept = module[op.arg::<ValueId>("self")?].typ.shape();
    let indices: Vec<Option<ValueId>> = op.arg("indices")?;
    let named = indices.iter().enumerate();
    let mut named = named.filter_map(|(dim, index)| Some((dim, (*index)?)));
    let (Some((dim, index)), None) = (named.next(), named.next()) else {
        return Ok(None);
    };
    let alike = |other| other == dim || kept[other] == rows[other];
    if kept.len() != rows.len() || !(0..kept.len()).all(alike) {
        return Ok(None);
    }
    let first = first_position(module, index, rows[dim])?;
    // One that counts from the end is no address.
    let first = first.filter(|first| !matches!(first, Arg::Int(n) if *n < 0));
    Ok(first.map(|first| (dim, first)))
}

fn first_position(module: &Module, index: ValueId, length: i64) -> Result<Option<Arg>> {
    let elements: i64 = module[index].typ.shape().iter().product();
    let Source::Result(op) = module[index].source else {
        return Ok(None);
    };
    let op = &module[op];
    if elements != length {
        return Ok(None);
    }
    Ok(match op.target {
        ops::GET_ATTR => match module.parameters()[op.arg::<&str>("target")?].contents {
            Some(Contents::CountsFrom(first)) => Some(Arg::Int(first)),
            _ => None,
        },
        ops::ARANGE => {
            let step: &Arg = op.arg("step")?;
            let start: &Arg = op.arg("start")?;
            (*step == Arg::Int(1)).then(|| start.clone())
        }
        ops::FULL if length == 1 => Some(op.arg::<&Arg>("fill_value")?.clone()),
        _ => None,
    })
}

/// Whether a number is known ahead of the region's kernels: it is from outside
/// the region, or follows from such numbers, and not from an element of a
/// tensor.
fn is_known(module: &Module, number: &Arg, region: RegionId) -> bool {
    let Arg::Value(value) = number else {
        return true;
    };
    match module[*value].source {
        Source::Result(op) if module[op].parent == region => {
            let op = &module[op];
            let operands = op.all_input_values();
            is_arithmetic(op)
                && operands
                    .iter()
                    .all(|&v| is_known(module, &Arg::Value(v), region))
        }
        _ => true,
    }
}

/// What a branch gives for a result of its `scf.if`; None for a number.
pub fn given_by(module: &Module, side: RegionId, nth: usize) -> Result<Option<ValueId>> {
    let Some(&end) = module[side].operations.last() else {
        return fail("a branch without an end");
    };
    let given: Vec<&Arg> = module[end].arg("values")?;
    Ok(match given[nth] {
        Arg::Value(value) => Some(*value),
        _ => None,
    })
}

/// The type of a buffer for a tensor.
pub fn buffer_type(typ: &Type, space: Space) -> Type {
    match typ.clone() {
        Type::Tensor { shape, dtype } => Type::Memref {
            shape,
            dtype,
            space,
            layout: None,
        },
        other => other,
    }
}

/// A dim as PyTorch counts it, a negative one from the end.
pub fn place_of(dim: i64, rank: usize) -> usize {
    let dim = if dim < 0 { dim + rank as i64 } else { dim };
    dim as usize
}
