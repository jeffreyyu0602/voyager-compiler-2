//! The commands of the DMA. One copies a run in a few loops (`DMA_LOOPS`), so a copy that needs
//! more becomes several, one for each step of the smallest loops that are too many.
use super::copies::sides;
use super::hardware::{Hardware, DMA_LOOPS};
use crate::codegen::ir::module::{Arg, Module, OpId, Result};
use crate::codegen::ir::numbers::largest;
use crate::codegen::ir::ops;
use crate::codegen::ir::views::layout_of;
use crate::codegen::memory::Widths;

/// A dim of the tile that a copy moves.
#[derive(Clone, Copy, Debug)]
pub struct Dim {
    pub size: i64,
    /// How far its elements lie apart, in DRAM and on chip.
    pub apart: [i64; 2],
    pub edge: Edge,
}

/// Where a dim of a tile lies in the tensor that a load pads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge {
    /// Inside, on each step.
    Inside,
    /// The tensor has the first element alone, the others are padding.
    FirstAlone,
    /// It can reach outside.
    Open,
}

impl Edge {
    /// Of a tile that has `size` elements of a dim, of which the tensor has `whole`, behind so
    /// many of padding. `starts`: where the first and the last tile start, if that is known.
    pub fn new(starts: Option<[i64; 2]>, [padding, size, whole]: [i64; 3]) -> Self {
        match starts.map(|starts| starts.map(|start| start - padding)) {
            _ if size == 1 && padding == 0 => Self::Inside,
            Some([first, last]) if first >= 0 && last + size <= whole => Self::Inside,
            Some([0, 0]) if whole == 1 => Self::FirstAlone,
            _ => Self::Open,
        }
    }
}

/// Neighbouring dims of a copy that it steps along as one.
struct Loop {
    first: usize,
    last: usize,
    steps: i64,
    apart: [i64; 2],
    /// Whether the tensor has all of its steps.
    is_inside: bool,
}

/// The dims of a tile that are copied step by step, a command for each step: those of the
/// smallest loops that are too many. `swaps`: whether the DMA swaps rows and columns of such
/// elements. None if too many loops reach into the padding: a command starts inside of the tensor.
pub fn stepped(mut dims: Vec<Dim>, swaps: bool) -> Option<Vec<usize>> {
    let mut stepped = vec![];
    while let Some(loops) = too_many(&dims, swaps) {
        let loops = loops.iter().filter(|own| own.is_inside);
        let smallest = loops.min_by_key(|own| own.steps)?;
        for dim in smallest.first..=smallest.last {
            if std::mem::replace(&mut dims[dim].size, 1) != 1 {
                stepped.push(dim);
            }
        }
    }
    stepped.sort();
    Some(stepped)
}

/// The loops around the runs of a copy; None if a command has as many.
fn too_many(dims: &[Dim], swaps: bool) -> Option<Vec<Loop>> {
    let is_padded = dims.iter().any(|dim| dim.edge != Edge::Inside);
    let mut loops: Vec<Loop> = Vec::with_capacity(dims.len());
    for (place, dim) in dims.iter().enumerate() {
        let is_inside = dim.edge == Edge::Inside;
        if dim.size == 1 && is_inside {
            continue;
        }
        // One that goes on where the next one ends is a loop with it, but for a padded load.
        let goes_on =
            |own: &&mut Loop| !is_padded && own.apart == dim.apart.map(|own| own * dim.size);
        if let Some(own) = loops.last_mut().filter(goes_on) {
            (own.last, own.steps, own.apart) = (place, own.steps * dim.size, dim.apart);
            continue;
        }
        loops.push(Loop {
            first: place,
            last: place,
            steps: dim.size,
            apart: dim.apart,
            is_inside,
        });
    }
    let lies = |side: usize| loops.iter().position(|own| own.apart[side] == 1);
    // A swap takes the rows and the columns together, as a run and one loop.
    let runs = match (lies(0), lies(1)) {
        (Some(in_dram), Some(on_chip)) if in_dram == on_chip || swaps => Some([in_dram, on_chip]),
        _ => None,
    };
    let most = DMA_LOOPS + usize::from(runs.is_some());
    // Padding between runs without any is padding behind each of them.
    while loops.len() > most {
        let [.., ahead, run] = &mut loops[..] else {
            break;
        };
        let is_behind = dims[ahead.first].edge == Edge::FirstAlone && ahead.apart[1] == run.steps;
        if !is_behind || run.apart[1] != 1 || !run.is_inside {
            break;
        }
        (ahead.last, ahead.steps, ahead.apart) = (run.last, ahead.steps * run.steps, run.apart);
        loops.pop();
    }
    if loops.len() <= most {
        return None;
    }
    let around = loops.into_iter().enumerate();
    let around = around.filter(|(place, _)| !runs.is_some_and(|runs| runs.contains(place)));
    Some(around.map(|(_, own)| own).collect())
}

/// Makes a copy of each command. The units wait for all of them, as each raises the counter of
/// the tile. Gives a warning for each copy that it leaves whole though that is no command.
pub fn split(
    mut module: Module,
    widths: &Widths,
    hardware: &Hardware,
) -> Result<(Module, Vec<String>)> {
    let mut warnings = vec![];
    for op in module.walk(module.body) {
        if ![ops::ASYNC_LOAD, ops::ASYNC_STORE].contains(&module[op].target) {
            continue;
        }
        let (outside, _) = sides(&module, op)?;
        let (name, tensor) = (module[op].name.clone(), module[outside].name.clone());
        if !split_copy(&mut module, op, widths, hardware)? {
            warnings.push(format!(
                "{name} of %{tensor}: it has more loops than a command of the DMA, and too many \
                 of them reach into the padding to cut it, so the toolchain leaves it to the \
                 simulation"
            ));
        }
    }
    Ok((module, warnings))
}

/// Whether the DMA has commands for it.
fn split_copy(m: &mut Module, op: OpId, widths: &Widths, hardware: &Hardware) -> Result<bool> {
    let (outside, tile) = sides(m, op)?;
    let (whole, sizes) = (m[outside].typ.shape(), m[tile].typ.shape().to_vec());
    let pads: Option<Vec<i64>> = match m[op].target {
        ops::ASYNC_LOAD => m[op].arg("padding")?,
        _ => None,
    };
    let order: Option<Vec<i64>> = m[op].arg("permutation")?;
    let order = order.unwrap_or_else(|| (0..sizes.len() as i64).collect());
    let offsets: Vec<&Arg> = m[op].arg("offsets")?;
    let (in_dram, on_chip) = (layout_of(&m[outside].typ), layout_of(&m[tile].typ));
    let dims = order.iter().zip(&sizes).zip(on_chip.strides);
    let dims = dims.map(|((&dim, &size), on_chip)| {
        let dim = dim as usize;
        let edge = pads.as_ref().map_or(Edge::Inside, |pads| {
            let starts = match offsets[dim] {
                Arg::Int(start) => Some([*start; 2]),
                start => largest(m, start, op).map(|last| [0, last]),
            };
            Edge::new(starts, [pads[dim], size, whole[dim]])
        });
        Dim {
            size,
            apart: [in_dram.strides[dim], on_chip],
            edge,
        }
    });
    let swaps = hardware.swaps(widths.of(&m[outside].typ));
    let Some(stepped) = stepped(dims.collect(), swaps) else {
        return Ok(false);
    };
    if stepped.is_empty() {
        return Ok(true);
    }
    let offsets: Vec<Arg> = offsets.into_iter().cloned().collect();
    let (target, name) = (m[op].target, m[op].name.clone());
    let kwargs = m[op].kwargs.clone();
    let point = m.inserting_before(op);
    let mut block = sizes.clone();
    stepped.iter().for_each(|&dim| block[dim] = 1);
    let steps: i64 = stepped.iter().map(|&dim| sizes[dim]).product();
    for mut nth in 0..steps {
        let (mut there, mut here) = (offsets.clone(), vec![Arg::Int(0); sizes.len()]);
        for &dim in stepped.iter().rev() {
            let (step, own) = (Arg::Int(nth % sizes[dim]), order[dim] as usize);
            nth /= sizes[dim];
            there[own] = m.arith(ops::ADDI, &there[own], &step)?;
            here[dim] = step;
        }
        let part = m.subview(tile, here, &block, &vec![1; sizes.len()], &[])?;
        let [src, dst] = match target {
            ops::ASYNC_LOAD => [outside, part],
            _ => [part, outside],
        };
        let args = vec![Arg::Value(src), Arg::Value(dst), Arg::List(there)];
        m.create_node(target, args, kwargs.clone(), vec![], vec![], &name)?;
    }
    m.inserting_at(point);
    m.erase_node(op)?;
    Ok(true)
}
