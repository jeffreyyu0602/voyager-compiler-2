//! What the Operations sheet says of a dispatch.
use super::{EstimateInputs, Label};
use crate::backend::voyager::hardware::{packs_pixels, replicated, Hardware};
use crate::backend::voyager::report::Detail;
use crate::codegen::bufferize::Run;
use crate::codegen::ir::matrix::place;
use crate::codegen::ir::module::{fail, Module, OpId, Operation, Result, Type, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::is_view;
use crate::codegen::plan::Engine;
use std::collections::HashMap;

/// The op a dispatch is reported as: its matrix op, or else the first one that does
/// more than view or decode an operand. One with scratch memory for a single op
/// is reported as that.
pub fn main_op(module: &Module, op: OpId) -> Result<OpId> {
    let dispatch = &module[op];
    let inside = module[dispatch.regions[0]].operations.iter().copied();
    let inside: Vec<_> = inside
        .filter(|&op| module[op].target != ops::YIELD)
        .collect();
    let has_scratch = !dispatch.arg::<Vec<(&str, ValueId)>>("scratch")?.is_empty();
    let computes = |op: &&OpId| !is_view(module[**op].target);
    let alone = inside
        .last()
        .filter(|_| has_scratch && inside.iter().filter(computes).count() == 1);
    let found = inside
        .iter()
        .find(|&&op| module[op].target.is_matrix())
        .or(alone)
        .or_else(|| {
            let mut computing = inside.iter().filter(computes);
            computing.find(|&&op| module[op].target != ops::DEQUANTIZE)
        })
        .or(inside.last());
    match found {
        Some(&found) => Ok(found),
        None => fail(format!("{}: it runs nothing", dispatch.name)),
    }
}

/// Behind the name of a kernel: its main op with the ops fused to it.
const FUSED: &str = "_fused";

/// The name the reports have for a dispatch: that of its kernel, where it runs the
/// op this is built around, else that of its own op behind it. In a branch of the
/// model only its own.
pub fn report_name(module: &Module, op: OpId, labels: &HashMap<String, Label>) -> Result<String> {
    let main = &module[main_op(module, op)?];
    let around = |op: OpId| module[module[op].parent].parent;
    let mut kernels = std::iter::successors(Some(op), |&op| around(op));
    let kernel = kernels.find(|&op| module[op].target == ops::KERNEL);
    let label = kernel.and_then(|kernel| Some((kernel, labels.get(&module[kernel].name)?)));
    let Some((kernel, label)) = label else {
        return Ok(main.name.clone());
    };
    // An op on a tile is called as that of the model, perhaps with a number.
    let without_number = main.name.rsplit_once('_').map(|(name, _)| name);
    let mut names = without_number
        .into_iter()
        .filter(|_| !label.ops.contains(&main.name));
    let own = names.find(|name| label.ops.iter().any(|op| op == name));
    let own = own.unwrap_or(&main.name);
    let is_in_branch = around(kernel).is_some_and(|op| module[op].target != ops::FUNC);
    if is_in_branch {
        return Ok(own.to_string());
    }
    let layer = label.name.strip_suffix(FUSED).unwrap_or(&label.name);
    let symbol = |target: &str| target.split('.').nth(1).map(String::from);
    let anchor = label.anchor.as_deref().and_then(symbol);
    let inside = module[module[op].regions[0]].operations.iter();
    let inside: Vec<_> = inside
        .map(|&op| &module[op])
        .filter(|op| op.target != ops::YIELD && !is_view(op.target))
        .collect();
    let runs_anchor = inside
        .iter()
        .any(|op| symbol(&op.target.to_string()) == anchor);
    Ok(match (runs_anchor, inside.len()) {
        (true, 1) => layer.to_string(),
        (true, _) => format!("{layer}{FUSED}"),
        _ => format!("{layer}_{own}"),
    })
}

pub fn detail(
    module: &Module,
    op: OpId,
    run: &Run,
    inputs: &EstimateInputs,
    hw: &Hardware,
) -> Result<Detail> {
    let id = main_op(module, op)?;
    let (main, dispatch) = (&module[id], &module[op]);
    let price = &run.price;
    let matrix = module.matrix(id)?;
    let first = match &matrix {
        Some(matrix) => vec![matrix.input],
        None => main.all_input_values().into_iter().take(1).collect(),
    };
    let is_matrix_op = matrix.is_some();
    let has_scratch = !dispatch.arg::<Vec<(&str, ValueId)>>("scratch")?.is_empty();
    let given = module[dispatch.regions[0]].operations.last();
    let given = given.map(|&end| module[end].all_input_values());
    let (read, made) = match given {
        // One that writes several is told by its last one.
        Some(given) if given.len() > 1 && has_scratch && !is_matrix_op => {
            let last = given[given.len() - 1];
            (given, vec![last])
        }
        _ => (first, main.results.clone()),
    };
    let types = Types { module, inputs };
    let out = largest(module, &made);
    let count: i64 = out.iter().product();
    let input = largest(module, &read);
    let size: i64 = input.iter().product();
    let mut dtypes = types.of(&read);
    let mut weight = String::new();
    let [ic, oc] = hw.array;
    let peak = |work: i64, lanes: i64| (work as u64).div_ceil(lanes.max(1) as u64) as i64;
    let (kind, work, ideal) = if let Some(matrix) = matrix {
        dtypes += &format!(",{}", types.one(matrix.weight));
        let shape = module[matrix.weight].typ.shape();
        weight = dims(shape);
        if let Some(taps) = module.taps(id)? {
            let of = |letter| place(&matrix.orders[1], letter, shape.len()).map(|dim| shape[dim]);
            let c = of('k').unwrap_or(1);
            let [kh, kw] = taps.size;
            let is_stem = matrix.groups(module) == 1 && packs_pixels(c, Some(taps));
            let [n, h, w, f] = out[..] else {
                return fail(format!("{} is no conv over two dims", main.name));
            };
            let work = count * c * kh * kw;
            let ideal = match is_stem {
                true => match replicated(hw, [n, h, w, f]) {
                    Ok(cycles) => cycles,
                    Err(why) => {
                        let name = &main.name;
                        return fail(format!("{name}: unsupported image stem {why}"));
                    }
                },
                false => peak(work, oc * ic.min(c)),
            };
            ("conv", work, ideal)
        } else {
            let k = input.last().copied().unwrap_or(1);
            let is_vector = match shape.len() > 2 && input.len() > 1 {
                true => input[input.len() - 2] == 1,
                false => size == k,
            };
            let lanes = match (is_vector, price.engine) {
                (false, _) => ic * oc,
                (true, Engine::MatrixVector) => hw.matrix_vector_lanes,
                (true, _) => hw.lanes,
            };
            ("gemm", count * k, peak(count * k, lanes))
        }
    } else {
        // A pool reads a vector per tap for each vector it gives, a reduction all
        // of its input.
        let work = match window(main)? {
            Some(window) => count * window,
            None if main.target.to_string().contains("pool") => count * (size / count),
            None => count.max(size),
        };
        ("vector", work, peak(work, hw.lanes))
    };
    let mut units = vec![];
    if price.engine != Engine::None {
        units.push(price.engine.name());
    }
    if price.spmm {
        units.push("spmm");
    }
    if price.vector {
        units.push("vector");
    }
    Ok(Detail {
        kind,
        units: units.join("/"),
        input: dims(largest(module, &read)),
        weight,
        output: dims(largest(module, &made)),
        dtypes: format!("{dtypes}->{}", types.of(&made)),
        // Of another pass its matrix op tells the tile.
        tiling: match is_matrix_op {
            true => tiling(dispatch, run)?,
            false => String::new(),
        },
        work,
        ideal,
        analytic: price.span,
    })
}

/// The taps of a pool with a window of its own.
fn window(op: &Operation) -> Result<Option<i64>> {
    match op.target.schema().position("kernel_size") {
        Some(_) => {
            let sizes: Vec<i64> = op.arg("kernel_size")?;
            let taps: i64 = sizes.iter().product();
            Ok(Some(if sizes.len() == 1 { taps * taps } else { taps }))
        }
        None => Ok(None),
    }
}

fn tiling(dispatch: &Operation, run: &Run) -> Result<String> {
    let mut text = format!("slots {}", run.slots);
    let Some(levels) = dispatch.arg::<Option<Vec<Vec<(&str, i64)>>>>("mapping")? else {
        text += &format!("; tile {} grid {}", dims(&run.tile), dims(&run.grid));
        return Ok(text);
    };
    for (level, loops) in levels.into_iter().enumerate() {
        text += &format!("; L{}", level + 1);
        for (name, blocks) in loops.into_iter().filter(|&(_, blocks)| blocks > 1) {
            text += &format!(" {name}{blocks}");
        }
    }
    Ok(text)
}

/// The dtypes of values, as PyTorch prints them.
struct Types<'a> {
    module: &'a Module,
    inputs: &'a EstimateInputs<'a>,
}

impl Types<'_> {
    /// None for a dtype of PyTorch.
    fn quantized(&self, value: ValueId) -> Option<String> {
        let is_held = self
            .inputs
            .metadata
            .dtypes
            .contains_key(&self.module[value].name);
        is_held.then(|| self.name(value))
    }

    fn name(&self, value: ValueId) -> String {
        match &self.module[value].typ {
            Type::Tensor { dtype, .. } | Type::Memref { dtype, .. } => dtype.0.clone(),
            other => other.to_string(),
        }
    }

    fn one(&self, value: ValueId) -> String {
        let quantized = self.quantized(value);
        quantized.unwrap_or_else(|| format!("torch.{}", self.name(value)))
    }

    /// Several as Python prints them together.
    fn of(&self, values: &[ValueId]) -> String {
        if let [value] = values {
            return self.one(*value);
        }
        let names = values.iter().map(|&v| match self.quantized(v) {
            Some(name) => format!("'{name}'"),
            None => "None".into(),
        });
        format!("({})", names.collect::<Vec<_>>().join(", "))
    }
}

pub fn dims(shape: &[i64]) -> String {
    let shape = shape.iter().map(i64::to_string);
    shape.collect::<Vec<_>>().join("x")
}

/// The shape of the value with the most elements.
fn largest<'a>(module: &'a Module, values: &[ValueId]) -> &'a [i64] {
    let shapes = values.iter().map(|&v| module[v].typ.shape());
    let largest = shapes.max_by_key(|shape| shape.iter().product::<i64>());
    largest.unwrap_or_default()
}
