//! Plans a flash attention, a kernel alone but for the moves of its loads and its store
//! (`attention.md`). Its schedule is fixed: a plan is a tile, so many query rows and keys.
use super::Options;
use crate::backend::trainium::cost::attention::{price, Tile};
use crate::backend::trainium::cost::copies::{inside, Inside};
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions::attention::{Mask, Shape, Unit};
use crate::backend::trainium::instructions::{Swap, Work};
use crate::codegen::axes::Factors;
use crate::codegen::bufferize::Kernel as Nest;
use crate::codegen::ir::module::{Contents, Module, OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use crate::codegen::memory::Widths;
use crate::codegen::plan::{ceil, Cost};
use crate::codegen::planning::kernel::invalid;
use crate::codegen::planning::moves::{strides, Access, Run};
use crate::codegen::planning::planned::Refused;
use crate::codegen::planning::refusal::Refusal;
use std::collections::BTreeMap;

pub mod backward;

/// The bytes of what is kept in float32: the scores and the running values.
const WIDE: i64 = 4;
/// The results of an attention that keeps each row's maximum and sum behind its output.
pub const STATISTICS: usize = 2;
/// Of a tile that the next unit, or the next load, writes while an engine reads it.
pub const SLOTS: i64 = 2;

/// The best tile of the attention `op`, and what it costs.
pub fn plan(
    module: &Module,
    widths: &Widths,
    hardware: &Hardware,
    options: &Options,
    op: OpId,
) -> Result<(Option<(Nest, Cost)>, Refused), Refusal> {
    let attention = Attention::read(module, widths, op)?;
    let tiles = match options.tile.as_deref() {
        Some(&[rows, keys]) => vec![[rows, keys]],
        _ => attention.tiles(hardware),
    };
    let mut refused: BTreeMap<Refusal, usize> = BTreeMap::new();
    let mut priced = vec![];
    for tile in tiles {
        match attention.price(tile, hardware) {
            Ok(cost) => priced.push((cost, tile)),
            Err(refusal) => *refused.entry(refusal).or_default() += 1,
        }
    }
    // Of equal ones the first.
    let best = priced
        .into_iter()
        .min_by(|(one, _), (other, _)| one.compare(other, options.bytes_a_cycle));
    let best = best.map(|(cost, tile)| {
        let scheduled = Nest::Scheduled {
            op,
            tile: tile.to_vec(),
            grid: attention.grid(tile),
            block: None,
        };
        (scheduled, cost)
    });
    Ok((best, refused.into_iter().collect()))
}

/// An attention, and how its tensors lie in DRAM.
pub struct Attention {
    pub shape: Shape,
    query: Operand,
    key: Operand,
    value: Operand,
    mask: Option<Operand>,
    output: Operand,
}

/// What a plan runs and copies.
pub struct Schedule {
    /// The units of one head, by query tile and key tile.
    pub units: Vec<Vec<Unit>>,
    pub tiles: Vec<Tile>,
    /// Whether the query, the key and the value are swapped behind their load.
    pub swaps: [bool; 3],
    /// The bytes of PSUM that each of these swaps has, and that of the output.
    pub room: i64,
}

/// How a load or the store finds the last two dims of an operand, the tokens and the
/// elements of a head, or the rows and keys of a mask.
struct Operand {
    /// The bytes of an element.
    element: i64,
    /// The strides of the two in DRAM; None for one element.
    strides: [Option<i64>; 2],
    /// Of each: how many elements a load pads ahead, how many of the tensor's own there are,
    /// and how many in all.
    padded: [[i64; 3]; 2],
}

impl Operand {
    /// What of so many elements of a dim lies inside of the tensor, as the share of the tiles
    /// that have it.
    fn inside(&self, dim: usize, size: i64) -> Vec<(f64, Inside)> {
        let [before, own, all] = self.padded[dim];
        match all > own && all % size == 0 {
            true => inside(all / size, size, size, [before, own]),
            false => vec![(1., [0, size])],
        }
    }

    /// Whether the elements that stand along a partition do not lie together, but those of
    /// the dim that is to count the partitions do: TensorE swaps them then.
    fn is_swapped(&self, along: usize, count: i64) -> Result<bool, Refusal> {
        match (self.strides[along], self.strides[1 - along]) {
            (Some(1), _) => Ok(false),
            _ if count == 1 => Ok(false),
            (_, Some(1)) => Ok(true),
            _ => Err(Refusal::limit("a load moves whole runs")),
        }
    }
}

impl Attention {
    pub fn read(module: &Module, widths: &Widths, op: OpId) -> Result<Self, Refusal> {
        let own = &module[op];
        let named = own.named_values();
        let value_of = |name| named.iter().find(|&&(own, _)| own == name).map(|own| own.1);
        let read = |name| -> Result<(&[i64], Operand), Refusal> {
            let value = value_of(name).ok_or_else(|| Refusal::invalid("a missing operand"))?;
            let stored = access_of(module, op, value)?;
            let element = bits_of(module, widths, stored.from) / 8;
            let rank = stored.access.dims.len();
            let stride = |dim: usize| stored.access.dims[dim].last().map(|run| run.stride);
            let padded = |dim: usize| match &stored.access.dims[dim][..] {
                [run] => {
                    let before = run.pad.map_or(0, |(before, _)| before);
                    Some([before, run.own(), run.count])
                }
                runs => {
                    let count = runs.iter().map(|run| run.count).product();
                    let is_whole = runs.iter().all(|run| run.own() == run.count);
                    is_whole.then_some([0, count, count])
                }
            };
            let is_whole = |dim| padded(dim).is_some_and(|[_, own, all]| own == all);
            let (Some(one), Some(other), true) = (
                padded(rank - 2),
                padded(rank - 1),
                (0..rank - 2).all(is_whole),
            ) else {
                return Err(Refusal::unbuilt("a pad of heads"));
            };
            let mut strides = [stride(rank - 2), stride(rank - 1)];
            let mut padded = [one, other];
            if ["query", "key"].contains(&name) {
                // `[.., elements of a head, tokens]`.
                strides.reverse();
                padded.reverse();
            }
            Ok((
                module.shape(value),
                Operand {
                    element,
                    strides,
                    padded,
                },
            ))
        };
        let ((queries, query), (keys, key), (values, value)) =
            (read("query")?, read("key")?, read("value")?);
        let (&[ref around @ .., size, tokens], &[ref heads @ .., _, keys]) = (queries, keys) else {
            return Err(Refusal::invalid("an attention without tokens"));
        };
        if values.last() != Some(&size) {
            return Err(Refusal::unbuilt(
                "values of other features than the keys have",
            ));
        }
        let count = |dims: &[i64]| dims.iter().product::<i64>();
        let scale: Option<f64> = own.arg("scale").map_err(invalid)?;
        let scale = scale.unwrap_or(1. / (size as f64).sqrt());
        let mask = value_of("attn_mask")
            .map(|_| read("attn_mask"))
            .transpose()?;
        let is_by_head = |shape: &[i64]| count(&shape[..shape.len() - 2]) > 1;
        if tokens == 1 && mask.as_ref().is_some_and(|(shape, _)| is_by_head(shape)) {
            return Err(Refusal::unbuilt("a mask of its own for each row of a tile"));
        }
        let is_finite =
            value_of("attn_mask").and_then(|mask| module.contents(mask)) == Some(Contents::Finite);
        let own_mask = mask.as_ref().map(|(shape, mask)| Mask {
            rows: shape[shape.len() - 2],
            is_by_head: is_by_head(shape),
            is_in_psum: is_finite && mask.element == 2 && is_exact(1. / scale),
        });
        // By how far apart its tokens lie in the output, and the elements of a head.
        let apart = match own.arg(ops::TRANSPOSE_OUTPUT).map_err(invalid)? {
            true => [1, tokens],
            false => [size, 1],
        };
        let output = stored_output(module, widths, op, apart)?;
        let shape = Shape {
            heads: count(heads),
            groups: count(around) / count(heads),
            tokens,
            keys,
            size,
            is_causal: own.arg("is_causal").map_err(invalid)?,
            mask: own_mask,
            value_bits: value.element * 8,
            is_turned: output.is_swapped(1, 0)?,
            keeps_statistics: own.results.len() == STATISTICS + 1,
        };
        let mask = mask.map(|(_, mask)| mask);
        Ok(Self {
            shape,
            query,
            key,
            value,
            mask,
            output,
        })
    }

    /// Every tile, the largest first: divisors in whole 128s, or all. Of several tokens the
    /// rows lie in one head.
    fn tiles(&self, hardware: &Hardware) -> Vec<[i64; 2]> {
        let sizes = |all: i64| {
            let is_even = move |&size: &i64| {
                all % size == 0 && (size % hardware.partitions == 0 || size == all)
            };
            (1..=all).rev().filter(is_even)
        };
        let rows = match self.shape.tokens {
            1 => self.shape.groups,
            tokens => tokens,
        };
        let tiles =
            sizes(rows).flat_map(|rows| sizes(self.shape.keys).map(move |keys| [rows, keys]));
        tiles.collect()
    }

    /// The heads, and the tiles of queries and of keys of one.
    fn grid(&self, [rows, keys]: [i64; 2]) -> Vec<i64> {
        let shape = &self.shape;
        vec![shape.heads, shape.rows() / rows, shape.keys / keys]
    }

    fn price(&self, tile: [i64; 2], hardware: &Hardware) -> Result<Cost, Refusal> {
        let schedule = self.schedule(tile, hardware)?;
        price(&schedule.units, self.shape.heads, &schedule.tiles, hardware)
    }

    /// What a plan with this tile runs and copies.
    pub fn schedule(&self, tile: [i64; 2], hardware: &Hardware) -> Result<Schedule, Refusal> {
        let shape = &self.shape;
        let [rows, keys] = tile;
        if shape.rows() % rows != 0 || shape.keys % keys != 0 {
            return Err(Refusal::limit("a tile that cuts what stays whole"));
        }
        let swaps = [
            self.query.is_swapped(0, rows)?,
            self.key.is_swapped(0, shape.keys)?,
            self.value.is_swapped(1, shape.size)?,
        ];
        self.fit(tile, swaps, hardware)?;
        let room = self.room_of_swaps(keys, swaps, hardware)?;
        let heads = shape.heads;
        let sweeps = heads * shape.rows() / rows;
        // `dims`: which dims of the operand count the partitions and lie along one.
        let load = |operand: &Operand,
                    dims: [usize; 2],
                    [across, along]: [i64; 2],
                    times,
                    is_swapped: bool| {
            // It lands as it is stored.
            let ([one, other], count, row) = match is_swapped {
                true => ([dims[1], dims[0]], along, across),
                false => (dims, across, along),
            };
            let swap = is_swapped.then(|| {
                let mut work = Work::default();
                let swap = Swap::of(&[count, row], operand.element * 8);
                work.swap_in(swap, room, hardware).map(|()| work)
            });
            Ok(Tile {
                rows: count,
                row,
                element: operand.element,
                times,
                inside: pairs(&operand.inside(one, count), &operand.inside(other, row)),
                swap: swap.transpose()?,
                is_load: true,
            })
        };
        let mut tiles = vec![
            load(&self.query, [1, 0], [shape.size, rows], sweeps, swaps[0])?,
            load(&self.key, [1, 0], [shape.size, shape.keys], heads, swaps[1])?,
            load(
                &self.value,
                [0, 1],
                [shape.keys, shape.size],
                heads,
                swaps[2],
            )?,
        ];
        if let (Some(mask), Some(operand)) = (&shape.mask, &self.mask) {
            // One row for all lies on every partition.
            let count = if mask.rows == 1 {
                hardware.partitions
            } else {
                rows
            };
            let times = self.mask_loads(mask, tile);
            tiles.push(load(operand, [0, 1], [count, keys], times, false)?);
        }
        let (count, row) = match shape.is_turned {
            true => (shape.size, rows),
            false => (rows, shape.size),
        };
        tiles.push(Tile {
            rows: count,
            row,
            element: self.output.element,
            times: sweeps,
            inside: vec![(1., [[0, count], [0, row]])],
            swap: None,
            is_load: false,
        });
        for _ in 0..usize::from(shape.keeps_statistics) * STATISTICS {
            tiles.push(Tile {
                rows,
                row: 1,
                element: WIDE,
                times: sweeps,
                inside: vec![(1., [[0, rows], [0, 1]])],
                swap: None,
                is_load: false,
            });
        }
        Ok(Schedule {
            units: shape.units(tile, room, hardware)?,
            tiles,
            swaps,
            room,
        })
    }

    /// The bits of an element of the query, the key or the value.
    pub fn bits(&self, nth: usize) -> i64 {
        [&self.query, &self.key, &self.value][nth].element * 8
    }

    /// The tiles of a mask that all heads share; None of one that each has for itself.
    pub fn mask_tiles(&self, mask: &Mask, [rows, keys]: [i64; 2]) -> Option<i64> {
        let all = ceil(mask.rows, rows) * (self.shape.keys / keys);
        (!mask.is_by_head).then_some(all)
    }

    /// How often a tile of the mask is loaded: each once if two slots hold all of them.
    fn mask_loads(&self, mask: &Mask, [rows, keys]: [i64; 2]) -> i64 {
        let shape = &self.shape;
        match self.mask_tiles(mask, [rows, keys]) {
            Some(all) if all <= SLOTS => all,
            _ => shape.heads * shape.rows() / rows * (shape.keys / keys),
        }
    }

    /// An error if the tiles do not fit on chip.
    fn fit(
        &self,
        [rows, keys]: [i64; 2],
        swaps: [bool; 3],
        hardware: &Hardware,
    ) -> Result<(), Refusal> {
        let shape = &self.shape;
        let block = hardware.partitions;
        // The bytes of a partition that a tile takes.
        let held = |rows: i64, columns: i64, element: i64| ceil(rows, block) * columns * element;
        let is_one = keys == shape.keys;
        let value = self.value.element;
        let query = held(shape.size, rows, self.query.element);
        let key = held(shape.size, shape.keys, self.key.element);
        let values = held(shape.keys, shape.size, value);
        let output = match shape.is_turned {
            true => held(shape.size, rows, self.output.element),
            false => held(rows, shape.size, self.output.element),
        };
        // The maximum, the bias, the sum and what the sum so far is scaled by; and the
        // maximum and the sum that are stored for a backward.
        let kept = i64::from(shape.keeps_statistics) * STATISTICS as i64 * SLOTS;
        let columns = held(rows, 1, WIDE) * (4 * if is_one { 1 } else { 2 } + kept);
        let doubled = [
            held(block, keys, WIDE),
            held(block, keys, value),
            held(keys, rows.min(block), value),
            query,
            key,
            values,
            output,
        ];
        let staged = swaps.into_iter().zip([query, key, values]);
        let staged = staged
            .filter(|&(is_swapped, _)| is_swapped)
            .map(|(_, tile)| tile);
        let mask = shape
            .mask
            .as_ref()
            .zip(self.mask.as_ref())
            .map_or(0, |(mask, operand)| {
                let all = self.mask_tiles(mask, [rows, keys]).unwrap_or(SLOTS);
                all.min(SLOTS) * held(mask.rows.min(rows), keys, operand.element)
            });
        // The output so far, and ahead of its swap in the dtype that it is stored in.
        let sums = if is_one { 0 } else { WIDE };
        let ahead = if shape.is_turned { value } else { 0 };
        let bytes = SLOTS * doubled.into_iter().sum::<i64>()
            + columns
            + held(rows, shape.size, sums + ahead)
            + staged.sum::<i64>()
            + mask;
        if bytes > hardware.partition_bytes {
            return Err(Refusal::limit("the on-chip memory's room"));
        }
        Ok(())
    }

    /// The bytes of PSUM that each swap of a load or of the output has. Ahead of them come the
    /// scores of two units, the probabilities of two in halves of a bank, and two matrix ops
    /// with the value. An error if no block of 128 columns is left for each.
    fn room_of_swaps(
        &self,
        keys: i64,
        swaps: [bool; 3],
        hardware: &Hardware,
    ) -> Result<i64, Refusal> {
        let refused = || Refusal::limit("the banks of PSUM");
        let bank = hardware.psum_bank_bytes;
        let matrix_op = self.shape.size * WIDE;
        if matrix_op > bank {
            return Err(refused());
        }
        // Two matrix ops share a bank if they can. What they leave of it is free.
        let shared = if 2 * matrix_op <= bank { 2 } else { 1 };
        let left = bank - shared * matrix_op;
        let taken = 2 * ceil(keys, hardware.bank_columns()) + 1 + 2 / shared;
        let whole = hardware.psum_banks - taken;
        if whole < 0 {
            return Err(refused());
        }
        let count = [swaps[0], swaps[1], swaps[2], self.shape.is_turned];
        let count = count.into_iter().filter(|&is_there| is_there).count() as i64;
        let fits = |room: &i64| whole * (bank / room) + 2 / shared * (left / room) >= count;
        let halves = std::iter::successors(Some(bank), |room| Some(room / 2));
        let block = hardware.partitions * (self.shape.value_bits / 8).max(2);
        let mut rooms = halves.take_while(|&room| room >= block);
        rooms.find(fits).ok_or_else(refused)
    }
}

fn pairs(rows: &[(f64, Inside)], columns: &[(f64, Inside)]) -> Vec<(f64, [Inside; 2])> {
    let of_row = |&(share, row): &(f64, Inside)| {
        let own = columns.iter();
        own.map(move |&(other, column)| (share * other, [row, column]))
    };
    rows.iter().flat_map(of_row).collect()
}

/// Whether BF16 holds a number as it is.
fn is_exact(number: f64) -> bool {
    let held = number as f32;
    f64::from(held) == number && held.to_bits() & 0xffff == 0
}

fn bits_of(module: &Module, widths: &Widths, value: ValueId) -> i64 {
    (widths.of(&module[value].typ) as i64).clamp(8, 32)
}

/// A value, and where its elements lie in what it is moved from.
struct Stored {
    from: ValueId,
    access: Access,
}

/// Follows the moves ahead of a value to a tensor around the kernel, or to what `stop`
/// gives.
fn access_of(module: &Module, stop: OpId, value: ValueId) -> Result<Stored, Refusal> {
    let region = module[stop].parent;
    let mut path = vec![];
    let mut from = value;
    while let Some(op) = module
        .maker(from)
        .filter(|&op| op != stop && module[op].parent == region)
    {
        path.push(op);
        from = module[op].all_input_values()[0];
    }
    let mut factors = Factors::default();
    let mut access = Access::whole(module.shape(from), &mut factors);
    let mut is_padded = false;
    for op in path.into_iter().rev() {
        let what = module.move_of(&module[op]).map_err(invalid)?;
        let (read, shape) = (
            module[op].all_input_values()[0],
            module.shape(module[op].results[0]),
        );
        // The tensor is seen as the attention reads it: a repeat is no view, and what is
        // padded is only permuted.
        let is_seen = match what {
            Some(Move::Permute(_)) => true,
            Some(Move::View) => !is_padded || module.shape(read) == shape,
            Some(Move::Slice { .. } | Move::Pad { .. }) => !is_padded,
            _ => false,
        };
        let Some(what) = what.filter(|_| is_seen) else {
            let name = module[op].target;
            return Err(Refusal::unbuilt(format!("{name} beside a flash attention")));
        };
        is_padded |= matches!(what, Move::Pad { .. });
        access = access.then(&what, shape, &mut factors)?;
        if access.dims.iter().any(|dim| !is_one_run(dim)) {
            return Err(Refusal::unbuilt(
                "a view beside a flash attention of dims that lie apart",
            ));
        }
    }
    Ok(Stored { from, access })
}

/// Whether the runs of a dim go on in each other.
fn is_one_run(dim: &[Run]) -> bool {
    dim.windows(2)
        .all(|pair| pair[0].stride == pair[1].stride * pair[1].count)
}

/// How the output lies in the tensor that the kernel gives.
fn stored_output(
    module: &Module,
    widths: &Widths,
    op: OpId,
    apart: [i64; 2],
) -> Result<Operand, Refusal> {
    let region = module[op].parent;
    let given = module[region]
        .operations
        .iter()
        .find(|&&op| module[op].target == ops::YIELD);
    let given = given.map(|&end| module[end].all_input_values());
    // Behind the output, each row's maximum and sum are stored as they are.
    let (Some(&given), Some(0 | STATISTICS)) = (
        given.as_ref().and_then(|all| all.first()),
        given.as_ref().map(|all| all.len() - 1),
    ) else {
        return Err(Refusal::unbuilt("an attention with several results"));
    };
    let elements = |value| module.shape(value).iter().product::<i64>();
    if elements(given) != elements(module[op].results[0]) {
        return Err(Refusal::unbuilt("a part of what an attention gives"));
    }
    let stored = access_of(module, op, given)?;
    // By how far apart elements lie in the output, how far in the tensor.
    let stride_of = |own: i64| {
        let mut dims = stored.access.dims.iter().zip(strides(module.shape(given)));
        dims.find_map(|(runs, stride)| {
            let nth = runs.iter().position(|run| run.stride == own)?;
            Some(runs[nth + 1..].iter().map(|run| run.count).product::<i64>() * stride)
        })
    };
    Ok(Operand {
        element: bits_of(module, widths, given) / 8,
        strides: apart.map(stride_of),
        padded: Default::default(),
    })
}
