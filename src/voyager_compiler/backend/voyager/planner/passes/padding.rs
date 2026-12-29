//! Whole vectors for the passes that compute each element alone, and for those that fold a
//! table of partial results (`planner/README.md`, section 2): they go on behind the end of rows
//! that fill none. A copy moves the elements of a value alone, so nothing takes over what is
//! made of the others.
use super::tiles::Rows;
use crate::backend::voyager::hardware::ceil;
use crate::backend::voyager::planner::units;
use crate::codegen::ir::module::Module;
use crate::codegen::ir::ops;
use crate::codegen::plan::{
    BufferId, Dims, Few, Held, Operand, Padded, Pass, PassId, PassOp, Plan, TileOp, Window,
};
use crate::codegen::planning::refusal::Refusal;
use std::iter::repeat_n;

/// Has each such pass work on whole vectors.
pub fn pad(plan: &mut Plan, module: &Module, lanes: i64) -> Result<(), Refusal> {
    for nth in 0..plan.order.len() {
        let id = plan.order[nth];
        let pass = &plan.passes[id];
        let Some(write) = pass.writes.first() else {
            continue;
        };
        if let Some(row) = table_row(plan, pass).filter(|row| row % lanes != 0) {
            let is_ready = |op: &PassOp| is_reduce(op) || is_pointwise(module, op);
            if !pass.ops.iter().all(is_ready) {
                return Err(Refusal::unbuilt(
                    "an op of whole blocks behind a fold of short rows",
                ));
            }
            let rows = Rows::of(&plan.buffers[write.into].tile, write.part, lanes)?;
            if rows.pitch.is_some() && rows.length != row {
                return Err(Refusal::unbuilt(
                    "one run of sums written into rows that lie apart",
                ));
            }
            pad_pass(plan, id, |plan, pass| pad_rows(plan, pass, row, lanes))?;
            continue;
        }
        if !pass.ops.iter().all(|op| is_pointwise(module, op)) {
            continue;
        }
        let rows = Rows::of(&plan.buffers[write.into].tile, write.part, lanes)?;
        if rows.length == 1 && rows.pitch.is_none() {
            continue;
        }
        if rows.length % lanes == 0 {
            join_rows(plan, id, lanes)?;
            continue;
        }
        pad_pass(plan, id, |plan, pass| match rows.pitch {
            Some(_) => pad_rows(plan, pass, rows.length, lanes),
            None => pad_run(plan, pass, rows.length, lanes),
        })?;
    }
    for buffer in plan.buffers.iter_mut() {
        // The next slot starts on a vector.
        buffer.row = buffer.row.map(|row| ceil(row, lanes) * lanes);
    }
    Ok(())
}

/// Changes a pass of a plan by the tiles of the plan.
fn pad_pass(
    plan: &mut Plan,
    id: PassId,
    change: impl FnOnce(&mut Plan, &mut Pass) -> Result<(), Refusal>,
) -> Result<(), Refusal> {
    let mut pass = std::mem::take(&mut plan.passes[id]);
    let changed = change(plan, &mut pass);
    plan.passes[id] = pass;
    changed
}

/// How long the rows are of the table of partial results that a pass folds; None for any
/// other pass.
fn table_row(plan: &Plan, pass: &Pass) -> Option<i64> {
    let is_table = pass.reads.first()?.value.is_none();
    let folds = is_table && pass.ops.iter().any(is_reduce);
    let sizes = folds.then(|| sizes_of(plan, pass, Operand::Read(0)))?;
    sizes.last().copied()
}

fn is_reduce(op: &PassOp) -> bool {
    matches!(op.what, TileOp::Reduce { .. })
}

/// Names rows that end inside a vector, but lie end to end in whole ones, as the longer
/// rows they are together. A pass that spreads an element along them keeps them.
fn join_rows(plan: &mut Plan, id: PassId, lanes: i64) -> Result<(), Refusal> {
    let pass = &plan.passes[id];
    let ends_inside = |op: &PassOp| {
        let row = op.sizes.iter().rfind(|&&size| size > 1);
        row.is_some_and(|row| row % lanes != 0)
    };
    if !pass.ops.iter().any(ends_inside) {
        return Ok(());
    }
    // As long as all that the pass reads and writes lies end to end.
    let tiles = pass.reads.iter().filter_map(|read| match read.held {
        Held::Tile(buffer, part) => Some((buffer, part)),
        Held::Input(_) => None,
    });
    let mut row = i64::MAX;
    for (buffer, part) in tiles.chain(pass.writes.iter().map(|write| (write.into, write.part))) {
        if elements(&sizes_in(plan, buffer, part.as_ref())) > 1 {
            row = row.min(Rows::of(&plan.buffers[buffer].tile, part, lanes)?.length);
        }
    }
    let mut joined = pass.clone();
    if row % lanes == 0 && pad_rows(plan, &mut joined, row, lanes).is_ok() {
        plan.passes[id] = joined;
    }
    Ok(())
}

/// Whether an op of a pass gives each element from the one at its place in every
/// operand, or only names the elements in another way.
fn is_pointwise(module: &Module, op: &PassOp) -> bool {
    match op.what {
        TileOp::Op(id) | TileOp::Resize(id, _) => {
            let target = module[id].target;
            let is_view = matches!(op.what, TileOp::Resize(..)) || target == ops::CAST;
            is_view || units::is_elementwise(target)
        }
        TileOp::View(_) | TileOp::Scale(_) => true,
        _ => false,
    }
}

/// Has a pass over so many elements end to end, one long row, go on to the end of a vector.
fn pad_run(plan: &mut Plan, pass: &mut Pass, own: i64, lanes: i64) -> Result<(), Refusal> {
    for read in &pass.reads {
        let Held::Tile(buffer, part) = read.held else {
            continue;
        };
        let rows = Rows::of(&plan.buffers[buffer].tile, part, lanes)?;
        if elements(&sizes_in(plan, buffer, part.as_ref())) > 1 && rows.pitch.is_some() {
            return Err(Refusal::unbuilt(
                "rows that lie apart where they are read alone",
            ));
        }
    }
    let padded = ceil(own, lanes) * lanes;
    let longer = |sizes: &[i64]| -> Result<Option<Dims>, Refusal> {
        match elements(sizes) {
            1 => Ok(None),
            count if count == own => {
                let ones = repeat_n(1, sizes.len() - 1);
                Few::collect(ones.chain([padded])).map(Some)
            }
            _ => Err(Refusal::unbuilt("a short run that is regrouped")),
        }
    };
    for op in &mut pass.ops {
        if let Some(sizes) = longer(&op.sizes)? {
            resize(op, sizes);
        }
    }
    go_past(plan, pass, |sizes| {
        let sizes = longer(sizes)?;
        Ok(sizes.map(|sizes| Padded { from: 0, sizes }))
    })
}

/// The same for rows that lie apart: each of them goes on to the end of a vector. Rows
/// of whole vectors are only named as such.
fn pad_rows(plan: &mut Plan, pass: &mut Pass, own: i64, lanes: i64) -> Result<(), Refusal> {
    let padded = ceil(own, lanes) * lanes;
    // Which ops and reads have such rows, from the last op to the first: not an operand
    // that has one element for each row.
    let mut made = vec![false; pass.ops.len()];
    let mut read = vec![false; pass.reads.len()];
    let mut note = |operand: Operand, made: &mut Vec<bool>| match operand {
        Operand::Made { op, .. } => made[usize::from(op)] = true,
        Operand::Read(nth) => read[usize::from(nth)] = true,
        Operand::None => {}
    };
    pass.writes
        .iter()
        .for_each(|write| note(write.what, &mut made));
    for nth in (0..pass.ops.len()).rev() {
        if !made[nth] {
            continue;
        }
        let op = pass.ops[nth];
        if is_reduce(&op) {
            // It keeps the rows of what it folds.
            note(op.operands[0], &mut made);
            continue;
        }
        let row = row_from(&op.sizes, own)?;
        for &operand in op.operands.iter() {
            let sizes = sizes_of(plan, pass, operand);
            // Counted from the last dim, as the op lines them up.
            let along = sizes.len().saturating_sub(op.sizes.len() - row);
            let is_whole = elements(&sizes) == elements(&op.sizes);
            if is_whole || elements(&sizes[along..]) == elements(&op.sizes[row..]) {
                note(operand, &mut made);
            } else if elements(&sizes[along..]) != 1 {
                return Err(Refusal::unbuilt(
                    "several elements spread along a short row",
                ));
            }
        }
    }
    let longer = |sizes: &[i64]| -> Result<Padded, Refusal> {
        let from = row_from(sizes, own)?;
        let row = elements(&sizes[from..]) / own * padded;
        let ones = repeat_n(1, sizes.len() - from - 1);
        let sizes = sizes[..from].iter().copied().chain(ones).chain([row]);
        let sizes = Few::collect(sizes)?;
        Ok(Padded { from, sizes })
    };
    for (op, _) in pass.ops.iter_mut().zip(made).filter(|(_, made)| *made) {
        let sizes = longer(&op.sizes)?.sizes;
        resize(op, sizes);
    }
    let mut reads = read.into_iter();
    // The reads come ahead of the writes.
    go_past(plan, pass, |sizes| {
        if !reads.next().unwrap_or(true) {
            return Ok(None);
        }
        let padded = longer(sizes)?;
        let is_apart = own % lanes == 0 || elements(&sizes[padded.from..]) == own;
        match is_apart {
            true => Ok(Some(padded)),
            false => Err(Refusal::unbuilt("short rows that a tile holds end to end")),
        }
    })
}

/// The first of the dims that such a row is, or that several such rows are.
fn row_from(sizes: &[i64], own: i64) -> Result<usize, Refusal> {
    let is_row = |from: &usize| elements(&sizes[*from..]) % own == 0;
    let last = (0..sizes.len()).rev().find(is_row);
    let mut from = last.ok_or_else(|| Refusal::unbuilt("a view that splits short rows"))?;
    // Dims of one element in front of it can hold where it starts.
    while from > 0 && sizes[from - 1] == 1 {
        from -= 1;
    }
    Ok(from)
}

/// Has a pass read and write its tiles past the end of their rows, each as `longer` gives
/// it from the sizes, and makes the tiles long enough.
fn go_past(
    plan: &mut Plan,
    pass: &mut Pass,
    mut longer: impl FnMut(&[i64]) -> Result<Option<Padded>, Refusal>,
) -> Result<(), Refusal> {
    let mut regions: Vec<(BufferId, Option<Window>, Padded)> = vec![];
    for nth in 0..pass.reads.len() {
        let padded = longer(&sizes_of(plan, pass, Operand::Read(nth as u8)))?;
        if let Held::Tile(buffer, part) = pass.reads[nth].held {
            pass.reads[nth].padded = padded;
            regions.extend(padded.map(|padded| (buffer, part, padded)));
        }
    }
    for write in &mut pass.writes {
        write.padded = longer(&sizes_in(plan, write.into, write.part.as_ref()))?;
        regions.extend(write.padded.map(|padded| (write.into, write.part, padded)));
    }
    for (id, part, padded) in regions {
        let Some(room) = plan.room_past(id, part.as_ref(), &padded) else {
            continue;
        };
        let row = plan.buffers[id].tile[padded.from..]
            .iter()
            .map(|dim| dim.size);
        if padded.from > 0 && padded.taken() > row.product() {
            return Err(Refusal::unbuilt(
                "short rows with others inside their vectors",
            ));
        }
        plan.buffers[id].row = Some(room.max(plan.buffers[id].room()));
    }
    Ok(())
}

fn resize(op: &mut PassOp, sizes: Dims) {
    op.sizes = sizes;
    if let TileOp::View(to) | TileOp::Resize(_, to) = &mut op.what {
        *to = sizes;
    }
}

fn elements(sizes: &[i64]) -> i64 {
    sizes.iter().product()
}

/// The sizes of an operand of an op of a pass; none for a number that it holds.
fn sizes_of(plan: &Plan, pass: &Pass, operand: Operand) -> Vec<i64> {
    match operand {
        Operand::Made { op, .. } => pass.ops[usize::from(op)].sizes.to_vec(),
        Operand::Read(nth) => match &pass.reads[usize::from(nth)].held {
            Held::Tile(buffer, part) => sizes_in(plan, *buffer, part.as_ref()),
            Held::Input(_) => vec![],
        },
        Operand::None => vec![],
    }
}

/// The sizes of a tile, or of a part of it.
fn sizes_in(plan: &Plan, buffer: BufferId, part: Option<&Window>) -> Vec<i64> {
    match part {
        Some(part) => part.count.to_vec(),
        None => {
            let tile = plan.buffers[buffer].tile.iter();
            tile.map(|dim| dim.size).collect()
        }
    }
}
