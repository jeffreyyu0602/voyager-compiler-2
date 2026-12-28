//! The loads that TensorE swaps, as the program has them: into a tile of their own, and a
//! pass that swaps it, on the steps of the load.
use crate::backend::trainium::cost::copies::first_of_run;
use crate::codegen::plan::{
    Buffer, BufferId, Dims, DmaCopy, Few, Held, Layout, Moves, Operand, Order, PassOp, Placed,
    Plan, Read, TileOp, Write,
};
use crate::codegen::planning::refusal::Refusal;

/// The plan with these tiles and passes, the passes ahead of all others.
pub fn staged(plan: &Plan) -> Result<Plan, Refusal> {
    let mut plan = plan.clone();
    let mut swaps = vec![];
    for id in 0..plan.buffers.len() {
        let is_staged = plan.buffers[id].load.is_some_and(|load| load.is_staged);
        if is_staged {
            swaps.push(add_swap(&mut plan, id)?);
        }
    }
    plan.order.splice(0..0, swaps);
    Ok(plan)
}

/// Has a tile come from one in which the runs of DRAM lie along the partitions.
fn add_swap(plan: &mut Plan, id: BufferId) -> Result<usize, Refusal> {
    let own = plan.buffers[id];
    let Some(load) = own.load else {
        return Err(Refusal::invalid("a swap behind no load"));
    };
    let on = plan.load_steps(&own, &load)?;
    let dims = *load.landed(&own);
    let sizes: Vec<i64> = dims.iter().map(|dim| dim.size).collect();
    let (first, last) = (first_of_run(&sizes, &load.strides), sizes.len() - 1);
    // By dim of the new tile, which dim it is of the other one.
    let from: Vec<usize> = (0..first).chain([last]).chain(first..last).collect();
    let (staging, buffer) = plan.buffers.add();
    *buffer = Buffer {
        tile: Few::collect(from.iter().map(|&dim| dims[dim]))?,
        layout: Some(Layout::Rows {
            along: last - first,
            copies: 1,
        }),
        load: Some(DmaCopy {
            moves: moved(&load.moves, &from)?,
            tile: None,
            is_staged: false,
            strides: Few::collect(from.iter().map(|&dim| load.strides[dim]))?,
            ..load
        }),
        store: None,
        over: None,
        ..own
    };
    plan.buffers[id].load = None;

    let run = sizes[first..last].iter().product();
    let rows = |ends: [i64; 2]| -> Result<Dims, Refusal> {
        Few::collect(sizes[..first].iter().copied().chain(ends))
    };
    let turned: Order = Few::collect((0..first).chain([first + 1, first]))?;
    let tile: Dims = Few::collect(own.tile.iter().map(|dim| dim.size))?;
    let (as_loaded, swapped) = (rows([sizes[last], run])?, rows([run, sizes[last]])?);
    let (id_of_pass, pass) = plan.passes.add();
    pass.on = on;
    pass.reads.push(Read::own(Held::Tile(staging, None)));
    let mut last_made = Operand::Read(0);
    for (what, sizes, placed) in [
        (TileOp::View(as_loaded), as_loaded, Placed::None),
        (TileOp::Permute(turned), swapped, Placed::Transpose),
        (TileOp::View(tile), tile, Placed::None),
    ] {
        pass.ops.push(PassOp {
            what,
            operands: Few::collect([last_made])?,
            makes: None,
            sizes,
            placed,
        });
        let op = pass.ops.len() as u8 - 1;
        last_made = Operand::Made { op, result: 0 };
    }
    pass.writes.push(Write::new(last_made, id, None));
    Ok(id_of_pass)
}

/// The moves of a load whose tile has its dims in another order.
fn moved(moves: &Moves, from: &[usize]) -> Result<Moves, Refusal> {
    let own = |dims: &Dims| Few::collect(from.iter().map(|&dim| dims[dim]));
    let order = |dim: &usize| moves.order.map_or(*dim, |order| order[*dim]);
    let mut pad = moves.pad;
    if let Some(pad) = &mut pad {
        pad.before = own(&pad.before)?;
        pad.bounds = own(&pad.bounds)?;
    }
    Ok(Moves {
        order: Some(Few::collect(from.iter().map(order))?),
        pitch: moves.pitch.as_ref().map(own).transpose()?,
        pad,
        landed: None,
        ..*moves
    })
}
