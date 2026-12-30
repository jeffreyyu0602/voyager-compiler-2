//! Plans the backward of a flash attention (`attention.md`): a kernel alone, with a fixed
//! schedule of units like the attention's. A plan is a tile, so many query rows and keys.
use super::{access_of, bits_of, SLOTS, WIDE};
use crate::backend::trainium::cost::attention::{price, Tile};
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions::attention::{Shape, Unit};
use crate::backend::trainium::instructions::{Swap, Work};
use crate::backend::trainium::planner::Options;
use crate::codegen::bufferize::Kernel as Nest;
use crate::codegen::ir::module::{Module, OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{ceil, Cost};
use crate::codegen::planning::kernel::invalid;
use crate::codegen::planning::planned::Refused;
use crate::codegen::planning::refusal::Refusal;
use std::collections::BTreeMap;

/// What a tile of rows by the head's size is loaded for, in the order of their tiles: the
/// query, the gradient of the result, and the result.
pub const BY_ROWS: [&str; 3] = ["query", "grad", "output"];
/// The same for the keys of a head.
pub const BY_KEYS: [&str; 2] = ["key", "value"];
/// One value for each row: its largest score and its sum of exponentials.
pub const OF_A_ROW: [&str; 2] = ["row_max", "row_sum"];

/// The backward of an attention, and the bytes of an element of each operand.
pub struct Backward {
    pub shape: Shape,
    /// By name: of the query, the key, the value, the gradient and the result.
    elements: BTreeMap<&'static str, i64>,
    /// Of an element of each gradient that it gives.
    given: i64,
}

/// What a plan runs and copies.
pub struct Schedule {
    /// The units of one head, by query tile and key tile.
    pub units: Vec<Vec<Unit>>,
    pub tiles: Vec<Tile>,
    /// The bytes of PSUM that the swap of an operand has.
    pub room: i64,
}

/// The best tile of the backward `op`, and what it costs.
pub fn plan(
    module: &Module,
    widths: &Widths,
    hardware: &Hardware,
    options: &Options,
    op: OpId,
) -> Result<(Option<(Nest, Cost)>, Refused), Refusal> {
    let backward = Backward::read(module, widths, op)?;
    let tiles = match options.tile.as_deref() {
        Some(&[rows, keys]) => vec![[rows, keys]],
        _ => backward.tiles(hardware),
    };
    let mut refused: BTreeMap<Refusal, usize> = BTreeMap::new();
    let mut priced = vec![];
    for tile in tiles {
        match backward.price(tile, hardware) {
            Ok(cost) => priced.push((cost, tile)),
            Err(refusal) => *refused.entry(refusal).or_default() += 1,
        }
    }
    // Of equal ones the first.
    let best = priced
        .into_iter()
        .min_by(|(one, _), (other, _)| one.compare(other, options.bytes_a_cycle));
    let best = best.map(|(cost, tile)| {
        let shape = &backward.shape;
        let scheduled = Nest::Scheduled {
            op,
            tile: tile.to_vec(),
            grid: vec![shape.heads, shape.rows() / tile[0], shape.keys / tile[1]],
            block: None,
        };
        (scheduled, cost)
    });
    Ok((best, refused.into_iter().collect()))
}

/// Whether the backward of an attention of this shape, whose operands all have elements
/// of so many bytes, has a tile: `transform()` asks before it keeps the pair as two ops.
pub fn has_plan(shape: Shape, element: i64, hardware: &Hardware) -> bool {
    let wide = OF_A_ROW.into_iter().map(|name| (name, WIDE));
    let plain = BY_ROWS
        .into_iter()
        .chain(BY_KEYS)
        .map(|name| (name, element));
    let backward = Backward {
        shape,
        elements: plain.chain(wide).collect(),
        given: element,
    };
    let mut tiles = backward.tiles(hardware).into_iter();
    tiles.any(|tile| backward.schedule(tile, hardware).is_ok())
}

impl Backward {
    pub fn read(module: &Module, widths: &Widths, op: OpId) -> Result<Self, Refusal> {
        let own = &module[op];
        let unbuilt = |what: &str| Refusal::unbuilt(format!("the backward of an attention {what}"));
        let named = own.named_values();
        let value_of = |name: &str| named.iter().find(|own| own.0 == name).map(|own| own.1);
        if value_of("attn_mask").is_some() {
            return Err(unbuilt("with a mask of its own"));
        }
        let mut elements = BTreeMap::new();
        let mut shapes = BTreeMap::new();
        for name in BY_ROWS.into_iter().chain(BY_KEYS).chain(OF_A_ROW) {
            let Some(value) = value_of(name) else {
                return Err(unbuilt("that does not keep its rows' maximum and sum"));
            };
            // It is loaded as it lies: whole rows of the head's size, one a partition.
            let stored = access_of(module, op, value)?;
            let rank = stored.access.dims.len();
            let along = stored.access.dims[rank - 1].last().map(|run| run.stride);
            let is_column = module.shape(value).last() == Some(&1);
            let is_plain = stored.from == value && (is_column || along == Some(1));
            if !is_plain {
                return Err(unbuilt(&format!("whose {name} a load moves")));
            }
            elements.insert(name, bits_of(module, widths, value) / 8);
            shapes.insert(name, module.shape(value));
        }
        if OF_A_ROW.iter().any(|name| elements[name] != WIDE) {
            return Err(unbuilt("whose maximum and sum are not kept in float32"));
        }
        let (queries, keys) = (shapes["query"], shapes["key"]);
        let (&[ref around @ .., tokens, size], &[ref heads @ .., keys, _]) = (queries, keys) else {
            return Err(Refusal::invalid("an attention without tokens"));
        };
        if shapes["value"].last() != Some(&size) {
            return Err(unbuilt("with values of other features than the keys have"));
        }
        let results = stored_results(module, op).ok_or_else(|| unbuilt("whose stores move"))?;
        let count = |dims: &[i64]| dims.iter().product::<i64>();
        let shape = Shape {
            heads: count(heads),
            groups: count(around) / count(heads),
            tokens,
            keys,
            size,
            is_causal: own.arg("is_causal").map_err(invalid)?,
            mask: None,
            value_bits: 8 * elements["value"],
            is_turned: false,
            keeps_statistics: false,
        };
        Ok(Self {
            shape,
            elements,
            given: bits_of(module, widths, results[0]) / 8,
        })
    }

    /// Every tile, the largest first: rows of one head and keys, each in whole 128s.
    fn tiles(&self, hardware: &Hardware) -> Vec<[i64; 2]> {
        let block = hardware.partitions;
        let sizes = |all: i64| {
            (1..=all)
                .rev()
                .filter(move |size| all % size == 0 && size % block == 0)
        };
        let keys = self.shape.keys;
        let tiles =
            sizes(self.shape.tokens).flat_map(|rows| sizes(keys).map(move |keys| [rows, keys]));
        tiles.collect()
    }

    fn price(&self, tile: [i64; 2], hardware: &Hardware) -> Result<Cost, Refusal> {
        let schedule = self.schedule(tile, hardware)?;
        price(&schedule.units, self.shape.heads, &schedule.tiles, hardware)
    }

    /// What a plan with this tile runs and copies.
    pub fn schedule(&self, tile: [i64; 2], hardware: &Hardware) -> Result<Schedule, Refusal> {
        let shape = &self.shape;
        let [rows, keys] = tile;
        if shape.tokens % rows != 0 || shape.keys % keys != 0 {
            return Err(Refusal::limit("a tile that cuts what stays whole"));
        }
        self.fit(tile, hardware)?;
        let room = self.room(keys, hardware)?;
        let (heads, sweeps) = (shape.heads, shape.heads * shape.rows() / rows);
        // An operand lands as it is stored; a swap gives the other of its two orders.
        let copy = |name: &str, count: i64, row: i64, times: i64, is_load: bool| {
            let element = match is_load {
                true => self.elements[name],
                false => self.given,
            };
            let is_swapped = is_load && !["output"].contains(&name) && row > 1;
            let swap = is_swapped.then(|| {
                let mut work = Work::default();
                let swap = Swap::of(&[count, row], element * 8);
                work.swap_in(swap, room, hardware).map(|()| work)
            });
            Ok(Tile {
                rows: count,
                row,
                element,
                times,
                inside: vec![(1., [[0, count], [0, row]])],
                swap: swap.transpose()?,
                is_load,
            })
        };
        let mut tiles = vec![];
        for name in BY_ROWS {
            tiles.push(copy(name, rows, shape.size, sweeps, true)?);
        }
        for name in OF_A_ROW {
            tiles.push(copy(name, rows, 1, sweeps, true)?);
        }
        for name in BY_KEYS {
            tiles.push(copy(name, shape.keys, shape.size, heads, true)?);
        }
        tiles.push(copy("query", rows, shape.size, sweeps, false)?);
        for name in BY_KEYS {
            tiles.push(copy(name, shape.keys, shape.size, heads, false)?);
        }
        Ok(Schedule {
            units: shape.backward_units(tile, hardware)?,
            tiles,
            room,
        })
    }

    /// The bytes of an element of an operand.
    pub fn element(&self, name: &str) -> i64 {
        self.elements[name]
    }

    /// The bytes of PSUM that the swap of an operand has: half a bank, if the scores, the
    /// gradients of the probabilities and the matrix ops leave two banks for the four swaps.
    fn room(&self, keys: i64, hardware: &Hardware) -> Result<i64, Refusal> {
        let bank = hardware.psum_bank_bytes;
        // The matrix ops of 128 keys, in two slots, and of the query's rows; the swap of the
        // gradient of the scores.
        let matrix_ops = ceil(3 * self.shape.size * WIDE, bank);
        let taken = 2 * ceil(keys, hardware.bank_columns()) + matrix_ops + 1;
        match hardware.psum_banks - taken >= 2 {
            true => Ok(bank / 2),
            false => Err(Refusal::limit("the banks of PSUM")),
        }
    }

    /// Whether the tiles have room on a partition.
    fn fit(&self, [rows, keys]: [i64; 2], hardware: &Hardware) -> Result<(), Refusal> {
        let shape = &self.shape;
        let block = hardware.partitions;
        // The bytes of a partition that a tile takes.
        let held = |rows: i64, columns: i64, element: i64| ceil(rows, block) * columns * element;
        let both = |rows: i64, element: i64| {
            held(rows, shape.size, element) + held(shape.size, rows, element)
        };
        let of = |name: &str| self.elements[name];
        // In both orders: the query and the gradient of a query tile, the key of a head; the
        // value of a head as it lands and swapped; the result.
        let loaded = both(rows, of("query"))
            + both(rows, of("grad"))
            + held(rows, shape.size, of("output"))
            + both(shape.keys, of("key"))
            + both(shape.keys, of("value"));
        // The maximum, the sum, the bias, the row's sum of gradient times result, and one
        // that nothing reads; the products of gradient and result.
        let columns = 5 * held(rows, 1, WIDE) + held(rows, shape.size, WIDE);
        // The gradients of the query tile and of the head's key and value: summed in
        // float32, and as they are stored, each while the next is summed.
        let all = |element: i64| {
            held(rows, shape.size, element) + 2 * held(shape.keys, shape.size, element)
        };
        let summed = all(WIDE) + SLOTS * all(self.given);
        // Of a unit: the scores in float32; as the value is, the probabilities, the gradient
        // of the scores and its swap.
        let stored = of("value");
        let unit =
            held(block, keys, WIDE) + 2 * held(block, keys, stored) + held(keys, block, stored);
        if loaded + columns + summed + unit > hardware.partition_bytes {
            return Err(Refusal::limit("the on-chip memory's room"));
        }
        Ok(())
    }
}

/// The three gradients, if the kernel gives them as its op does and nothing else.
fn stored_results(module: &Module, op: OpId) -> Option<Vec<ValueId>> {
    let region = module[op].parent;
    let mut ends = module[region].operations.iter();
    let end = ends.find(|&&op| module[op].target == ops::YIELD)?;
    let given = module[*end].all_input_values();
    (given == module[op].results).then_some(given)
}
