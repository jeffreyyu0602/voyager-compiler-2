//! The price of a flash attention: its units, and the copies of its tiles (`attention.md`).
use super::copies::{Copied, Inside, Rows};
use super::{all_steps, copies, ns, Busy, Due, WAIT};
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions::attention::Unit;
use crate::backend::trainium::instructions::{Instruction, Work};
use crate::codegen::plan::Cost;
use crate::codegen::planning::refusal::Refusal;

/// The copies of one tile, which all lie evenly in DRAM.
pub struct Tile {
    pub rows: i64,
    /// The elements of a row, and the bytes of one.
    pub row: i64,
    pub element: i64,
    /// How often the kernel copies one.
    pub times: i64,
    /// Of its rows and of the elements of a row what lies inside of the tensor, as the share of
    /// the tiles that have it.
    pub inside: Vec<(f64, [Inside; 2])>,
    /// The swap behind its load.
    pub swap: Option<Work>,
    pub is_load: bool,
}

/// One copy of a tile.
pub fn copied(tile: &Tile, hardware: &Hardware) -> Copied {
    let mut all = Copied::default();
    let inside = tile.inside.iter();
    for &(share, [[_, rows], [_, row]]) in inside.filter(|own| own.1[0][1] * own.1[1][1] > 0) {
        let row = row * tile.element;
        let is_long = tile.is_load && copies::is_long(rows * row);
        let own = copies::even(rows, row, is_long, hardware);
        all.ns += share * own.ns;
        all.bytes += share * own.bytes;
        all.instructions += share * own.instructions;
    }
    all
}

/// What GpSimd sets of the tiles that a load does not fill, each with the share of the tiles
/// that it is set of.
pub fn fill_of(tile: &Tile, hardware: &Hardware) -> Vec<(f64, Instruction)> {
    let own = Rows {
        rows: tile.rows,
        row: tile.row,
        copies: 1,
        pitch: tile.row,
    };
    let mut all = vec![];
    for (share, inside) in &tile.inside {
        for set in copies::outside(own, &[tile.rows, tile.row], inside, hardware) {
            let elements = set.elements();
            all.push((*share, Instruction::Simd { elements }));
        }
    }
    all
}

/// `units`: those of one head, by step.
pub fn price(
    units: &[Vec<Unit>],
    heads: i64,
    tiles: &[Tile],
    hardware: &Hardware,
) -> Result<Cost, Refusal> {
    let count = heads * units.len() as i64;
    let all: Vec<&Unit> = units.iter().flatten().collect();
    let (Some(first), Some(last)) = (all.first(), all.last()) else {
        return Err(Refusal::invalid("an attention without rows"));
    };
    // One unit's steps 5 to 7 overlap the next one's 1 to 4, and the swap of what is loaded
    // for a step those of its first unit.
    let mut work = 0.;
    for (step, units) in units.iter().enumerate() {
        for (nth, unit) in units.iter().enumerate() {
            let mut busy = Busy::default();
            busy.add_all(&unit.front, hardware);
            let in_turn = busy.vector + busy.simd + busy.scalar;
            busy.add_all(&unit.back, hardware);
            for tile in tiles.iter().filter(|_| nth == 0) {
                let is_due = step as i64 % (count / tile.times) == 0;
                if let Some(swap) = tile.swap.as_ref().filter(|_| is_due) {
                    busy.add_all(swap, hardware);
                }
                if is_due {
                    for (share, set) in fill_of(tile, hardware) {
                        busy.simd += share * ns(set, hardware);
                    }
                }
            }
            work += busy.longest().max(in_turn) * heads as f64;
        }
    }
    let mut due = vec![];
    let mut bytes = 0.;
    for tile in tiles {
        let copied = copied(tile, hardware);
        bytes += copied.bytes * tile.times as f64;
        due.push(Due {
            times: tile.times,
            ns: copied.ns,
            is_load: tile.is_load,
            pieces: copied.instructions as i64,
        });
    }
    let serial = |work: &Work| -> f64 {
        let own = work.instructions.iter();
        own.map(|&(times, own)| times as f64 * ns(own, hardware))
            .sum()
    };
    let steps = all_steps(&due, work / count as f64, WAIT, count, None, hardware);
    Ok(Cost {
        cycles: hardware.cycles(steps + serial(&first.front) + serial(&last.back)),
        dram_bytes: bytes.round() as i64,
    })
}
