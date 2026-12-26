//! What the ops of an FX graph mean that have a layout. Here no op has one: it
//! computes on the dims PyTorch gives it, and reads an operand that is stored in
//! another order through an `aten.permute`.
use super::import::Object;
use super::module::{fail, Result, Type};
use pyo3::prelude::*;

/// The copies of PyTorch's ops in `quantized_ops`, which take operands stored in
/// another order. Here PyTorch's own stand for them.
pub const LAYOUT_TWINS: [&str; 7] = [
    "quantized_ops.linear",
    "quantized_ops.matmul",
    "quantized_ops.conv2d",
    "quantized_ops.max_pool2d",
    "quantized_ops.avg_pool2d",
    "quantized_ops.adaptive_avg_pool2d",
    "quantized_ops._adaptive_avg_pool2d",
];

/// The arguments of `quantized_ops` that no op has here: the types of its
/// operands and its result say the same.
pub const TOLD_BY_TYPES: [&str; 3] = ["layout", "weight_layout", "out_dtype"];

/// The arguments stored in the order that a layout names first, and second: an
/// operand and the scales of its blocks.
pub const OPERANDS: [&[&str]; 2] = [
    &["input", "self", "input_scale", "B", "B_scale"],
    &["weight", "other", "weight_scale"],
];

/// How a pool of `quantized_ops` has its operand and result stored, as its name
/// says, and the order it computes in.
pub const POOL_LAYOUTS: [&str; 2] = ["nhwc->nhwc", "nchw->nchw"];

/// The orders in which `node` has its operands and result stored and computes on
/// them; None for an op that has no say in it.
pub fn of(called: &str, node: &Object<'_>) -> PyResult<Option<(String, String)>> {
    if !called.starts_with("quantized_ops.") {
        return Ok(None);
    }
    if called.ends_with("_pool2d") {
        return Ok(Some(POOL_LAYOUTS.map(String::from).into()));
    }
    let layout = match argument(node, "layout")? {
        None => argument(node, "weight_layout")?,
        layout => layout,
    };
    // An op computes in the layout that its schema has by default.
    let Some((stored, computed)) = layout else {
        return Ok(None);
    };
    let (stored, computed): (String, String) = (stored.extract()?, computed.extract()?);
    let Some((groups, _)) = argument(node, "groups")? else {
        return Ok(Some((stored, computed)));
    };
    Ok(Some(conv_layout(&stored, groups.extract::<i64>()? == 1)?))
}

/// The same for a conv, which names the order of its feature maps alone.
pub fn conv_layout(stored: &str, is_dense: bool) -> Result<(String, String)> {
    let stored = match stored {
        "nchw" => "nchw,oihw->nchw",
        "nhwc" if is_dense => "nhwc,hwio->nhwc",
        "nhwc" => "nhwc,oihw->nhwc",
        other => return fail(format!("a conv stored as {other} is not read yet")),
    };
    Ok((stored.into(), "nchw,oihw->nchw".into()))
}

/// What `node` is given as `name`, and what its schema has by default; None if
/// the schema has no such argument.
fn argument<'py>(node: &Object<'py>, name: &str) -> PyResult<Option<(Object<'py>, Object<'py>)>> {
    let arguments = node
        .getattr("target")?
        .getattr("_schema")?
        .getattr("arguments")?;
    for (i, argument) in arguments.try_iter()?.enumerate() {
        let argument = argument?;
        if argument.getattr("name")?.extract::<String>()? != name {
            continue;
        }
        let default = argument.getattr("default_value")?;
        let args = node.getattr("args")?;
        let given = match i < args.len()? {
            true => args.get_item(i)?,
            false => node
                .getattr("kwargs")?
                .call_method1("get", (name, &default))?,
        };
        return Ok(Some((given, default)));
    }
    Ok(None)
}

/// The dims of a tensor stored as `from`, in the order `to`: `[1, 0]` from `ck`
/// to `kc`. Dims ahead of those named stay.
pub fn order(from: &str, to: &str, rank: usize) -> Result<Vec<i64>> {
    let Some(batch) = rank.checked_sub(from.len()) else {
        return fail(format!("{rank} dims are fewer than {from} has"));
    };
    let named = to.chars().filter_map(|dim| from.find(dim));
    let dims = (0..batch).chain(named.map(|dim| batch + dim));
    Ok(dims.map(|dim| dim as i64).collect())
}

pub fn permuted(typ: &Type, dims: &[i64]) -> Type {
    let mut permuted = typ.clone();
    if let Type::Tensor { shape, .. } = &mut permuted {
        *shape = dims.iter().map(|&dim| typ.shape()[dim as usize]).collect();
    }
    permuted
}
