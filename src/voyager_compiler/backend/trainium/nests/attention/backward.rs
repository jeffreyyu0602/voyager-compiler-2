//! The loop nest of the backward of a flash attention (`attention.md`): a loop over the
//! heads of the key, and in it the units of one head in their order.
//!
//! A head loads its key and value, a query tile its query, the gradient of the result, the
//! result and each row's maximum and sum. An operand lands as it is stored, rows on the
//! partitions, and TensorE swaps it for the matrix ops that sum over the head's size. A unit
//! computes the scores of its rows again, their probabilities and the gradient of the
//! scores, and adds its part to the three gradients. That of the query is stored behind the
//! last unit of its tile, those of the key and the value behind the head.
use super::{
    copy_in, float32, held, multiply, run, slot, swap, turn, typed, with_dims, FLOAT32, GPSIMD,
    HIDDEN,
};
use crate::backend::trainium::dialect::{targets, ENGINE, PARTITIONS, PSUM};
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions::attention::Unit;
use crate::backend::trainium::planner::attention::backward::{
    Backward, Schedule, BY_KEYS, BY_ROWS, OF_A_ROW,
};
use crate::backend::trainium::planner::attention::SLOTS;
use crate::codegen::bufferize::create::ints;
use crate::codegen::bufferize::Metadata;
use crate::codegen::ir::module::{fail, Arg, Dtype, Module, OpId, Result, Space, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::memory::Widths;
use crate::codegen::plan::ceil;
use crate::codegen::planning::refusal::Refusal;
use std::collections::{HashMap, HashSet};

/// The nest of one backward.
pub struct Nest<'a> {
    from: &'a Module,
    op: OpId,
    backward: Backward,
    /// The query rows and the keys of a tile.
    tile: [i64; 2],
    schedule: Schedule,
    hardware: &'a Hardware,
}

/// The tiles on chip. Those that the partitions' rows count have a twin with the head's
/// size on the partitions, which a swap fills.
struct Tiles {
    /// By operand: as it lands, `[rows, size]`, and swapped; the result has no twin.
    landed: HashMap<&'static str, ValueId>,
    swapped: HashMap<&'static str, ValueId>,
    /// PSUM of each swap of an operand.
    turning: HashMap<&'static str, ValueId>,
    /// One value for each row of a query tile: its maximum, its sum, the bias of the
    /// exponential, the sum of gradient times result, and one that nothing reads.
    columns: HashMap<&'static str, ValueId>,
    /// Gradient times result, of a query tile.
    products: ValueId,
    /// In PSUM: the scores and the gradients of the probabilities, a slot for each bank;
    /// the matrix ops of 128 keys; that of the query's rows; the swap of the scores' gradient.
    scores: ValueId,
    shares: ValueId,
    by_keys: ValueId,
    by_rows: ValueId,
    passing: ValueId,
    /// Of a unit: the scores, the probabilities, the gradient of the scores and its swap.
    kept: ValueId,
    exps: ValueId,
    gradient: ValueId,
    turned: ValueId,
    /// The place of each row in its head, for the keys that a causal row does not see.
    places: Option<ValueId>,
    /// The gradients, summed in float32: of the query tile, and of the key and the value
    /// of a head. And as they are stored, in the dtype of the results.
    of_query: ValueId,
    of_key: ValueId,
    of_value: ValueId,
    leaving: [ValueId; 3],
}

/// Where a unit stands in its head.
struct Place<'u> {
    unit: &'u Unit,
    row_tile: i64,
    key_tile: i64,
}

const BIAS: &str = "bias";
const ROW_SUM: &str = "row_gradient";
const UNREAD: &str = "unread";

impl<'a> Nest<'a> {
    pub fn of(
        from: &'a Module,
        widths: &Widths,
        op: OpId,
        tile: &[i64],
        hardware: &'a Hardware,
    ) -> std::result::Result<Self, Refusal> {
        let backward = Backward::read(from, widths, op)?;
        let &[rows, keys] = tile else {
            return Err(Refusal::invalid("a tile that is no rows and keys"));
        };
        let tile = [rows, keys];
        let schedule = backward.schedule(tile, hardware)?;
        Ok(Self {
            from,
            op,
            backward,
            tile,
            schedule,
            hardware,
        })
    }

    /// Fills the kernel's region. `buffers`: by value around the region, its buffer;
    /// `outputs` are those of the gradients of the query, the key and the value.
    pub fn write(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        buffers: &HashMap<ValueId, ValueId>,
        outputs: &[ValueId],
    ) -> Result<()> {
        let mut sources = HashMap::new();
        for (name, value) in self.from[self.op].named_values() {
            let Some(&buffer) = buffers.get(&value) else {
                return fail(format!("the backward of an attention without {name}"));
            };
            sources.insert(name, buffer);
        }
        let writer = Writer {
            nest: self,
            tiles: self.allocate(m)?,
            sources,
            outputs: outputs.to_vec(),
        };
        writer.write(m, metadata)
    }

    fn scale(&self) -> Result<f64> {
        let scale: Option<f64> = self.from[self.op].arg("scale")?;
        Ok(scale.unwrap_or(1. / (self.backward.shape.size as f64).sqrt()))
    }

    fn row_tiles(&self) -> i64 {
        self.backward.shape.rows() / self.tile[0]
    }

    fn key_tiles(&self) -> i64 {
        self.backward.shape.keys / self.tile[1]
    }

    fn banks(&self) -> i64 {
        ceil(self.tile[1], self.hardware.bank_columns())
    }

    fn places(&self) -> Vec<Place<'_>> {
        let mut all = vec![];
        for (step, units) in self.schedule.units.iter().enumerate() {
            for unit in units {
                all.push(Place {
                    unit,
                    row_tile: step as i64 / self.key_tiles(),
                    key_tile: step as i64 % self.key_tiles(),
                });
            }
        }
        all
    }

    fn allocate(&self, m: &mut Module) -> Result<Tiles> {
        let shape = &self.backward.shape;
        let [rows, keys] = self.tile;
        let float32 = Dtype(FLOAT32.into());
        let named = self.from[self.op].named_values();
        let dtype_of = |name: &str| {
            let own = named
                .iter()
                .find(|own| own.0 == name)
                .expect("a read operand");
            crate::codegen::bufferize::dispatch::dtype(&self.from[own.1].typ)
        };
        let mut own = |name: &str, sizes: [i64; 2], dtype: &Dtype, slots| {
            m.alloc(&sizes, dtype, Space::Scratchpad, slots, name)
        };
        let (mut landed, mut swapped) = (HashMap::new(), HashMap::new());
        let by_rows = BY_ROWS.into_iter().map(|name| (name, rows));
        for (name, count) in by_rows.chain(BY_KEYS.into_iter().map(|name| (name, shape.keys))) {
            let dtype = dtype_of(name);
            landed.insert(name, own(name, [count, shape.size], &dtype, 1)?);
            if name != "output" {
                let twin = format!("{name}_turned");
                swapped.insert(name, own(&twin, [shape.size, count], &dtype, 1)?);
            }
        }
        let mut columns = HashMap::new();
        for name in OF_A_ROW.into_iter().chain([BIAS, ROW_SUM, UNREAD]) {
            columns.insert(name, own(name, [rows, 1], &float32, 1)?);
        }
        let products = own("products", [rows, shape.size], &float32, 1)?;
        let kept = own("scores", [PARTITIONS, keys], &float32, 1)?;
        // As the operands are, so that TensorE multiplies them with those.
        let stored = dtype_of("value");
        let exps = own("exps", [PARTITIONS, keys], &stored, 1)?;
        let gradient = own("score_gradient", [PARTITIONS, keys], &stored, 1)?;
        let turned = own("score_gradient_turned", [keys, PARTITIONS], &stored, 1)?;
        let places = match shape.is_causal {
            true => Some(own("places", [shape.tokens, 1], &float32, 1)?),
            false => None,
        };
        let of_query = own("query_gradient", [rows, shape.size], &float32, 1)?;
        let of_key = own("key_gradient", [shape.keys, shape.size], &float32, 1)?;
        let of_value = own("value_gradient", [shape.keys, shape.size], &float32, 1)?;
        let given = crate::codegen::bufferize::dispatch::dtype(
            &self.from[self.from[self.op].results[0]].typ,
        );
        let leaving = [
            own("query_gradient_out", [rows, shape.size], &given, SLOTS)?,
            own("key_gradient_out", [shape.keys, shape.size], &given, SLOTS)?,
            own(
                "value_gradient_out",
                [shape.keys, shape.size],
                &given,
                SLOTS,
            )?,
        ];

        let mut bank = |name: &str, columns, dtype: &Dtype, slots| {
            m.alloc(&[PARTITIONS, columns], dtype, PSUM, slots, name)
        };
        let width = keys.min(self.hardware.bank_columns());
        let scores = bank("score_sums", width, &float32, self.banks())?;
        let shares = bank("share_gradients", width, &float32, self.banks())?;
        let by_keys = bank("by_keys", shape.size, &float32, SLOTS)?;
        let by_rows = bank("by_rows", shape.size, &float32, 1)?;
        let half = self.hardware.psum_bank_bytes / 2;
        let bits = 8 * self.backward.element("value");
        let passing = bank("gradient_turning", held(half, bits), &stored, 1)?;
        let mut turning = HashMap::new();
        // In the order of the operands, so that a kernel is written the same each time.
        for name in BY_ROWS.into_iter().chain(BY_KEYS) {
            if !swapped.contains_key(name) {
                continue;
            }
            let bits = 8 * self.backward.element(name);
            let columns = held(self.schedule.room, bits);
            turning.insert(name, bank("turning", columns, &dtype_of(name), 1)?);
        }
        Ok(Tiles {
            landed,
            swapped,
            turning,
            columns,
            products,
            scores,
            shares,
            by_keys,
            by_rows,
            passing,
            kept,
            exps,
            gradient,
            turned,
            places,
            of_query,
            of_key,
            of_value,
            leaving,
        })
    }
}

struct Writer<'w> {
    nest: &'w Nest<'w>,
    tiles: Tiles,
    /// By operand, its buffer in DRAM.
    sources: HashMap<&'w str, ValueId>,
    /// The buffers of the gradients of the query, the key and the value.
    outputs: Vec<ValueId>,
}

/// The schedule.
impl Writer<'_> {
    fn write(&self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        let nest = self.nest;
        let heads = nest.backward.shape.heads;
        if let Some(places) = self.tiles.places {
            super::set_places(m, metadata, places)?;
        }
        let units = nest.places();
        m.repeat((0, heads), vec![], |m, head, _| {
            for name in BY_KEYS {
                self.load(m, metadata, name, head, None)?;
            }
            // The blocks of 128 keys that a unit of this head has added to.
            let mut summed = HashSet::new();
            for (nth, place) in units.iter().enumerate() {
                let starts_tile = nth == 0 || units[nth - 1].row_tile != place.row_tile;
                if starts_tile {
                    self.start_rows(m, metadata, head, place.row_tile)?;
                }
                self.score(m, metadata, place)?;
                self.share(m, metadata, place)?;
                self.score_gradient(m, metadata, place)?;
                self.add_by_keys(m, metadata, place, &mut summed)?;
                self.add_by_rows(m, metadata, place)?;
                let ends_tile = units
                    .get(nth + 1)
                    .map_or(true, |next| next.row_tile != place.row_tile);
                if ends_tile {
                    self.store_rows(m, metadata, head, place.row_tile)?;
                }
            }
            self.store_keys(m, metadata, head)
        })?;
        Ok(())
    }
}

/// The copies.
impl Writer<'_> {
    /// Where a tile of a key head starts in a tensor of query heads: by dim ahead of the
    /// last two, and its first row. None for a tensor of key heads.
    fn start(&self, m: &mut Module, head: &Arg, row_tile: Option<i64>) -> Result<Vec<Arg>> {
        let shape = &self.nest.backward.shape;
        let heads = self
            .nest
            .from
            .shape(self.nest.from[self.nest.op].arg::<ValueId>("key")?);
        let mut lead = m.delinearize(head, &heads[..heads.len() - 2])?;
        let mut row = Arg::Int(0);
        if let Some(row_tile) = row_tile {
            let first = row_tile * self.nest.tile[0];
            row = Arg::Int(first % shape.tokens);
            if let Some(last) = lead.last_mut() {
                let own = m.arith(ops::MULI, last, &Arg::Int(shape.groups))?;
                *last = m.arith(ops::ADDI, &own, &Arg::Int(first / shape.tokens))?;
            }
        }
        lead.extend([row, Arg::Int(0)]);
        Ok(lead)
    }

    /// Loads an operand as it lies and, if it has a twin, swaps it into that.
    fn load(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        name: &'static str,
        head: &Arg,
        row_tile: Option<i64>,
    ) -> Result<()> {
        let offsets = self.start(m, head, row_tile)?;
        let into = match self.tiles.landed.get(name) {
            Some(&tile) => tile,
            None => self.tiles.columns[name],
        };
        copy_in(m, self.sources[name], into, offsets, None)?;
        if let Some(&twin) = self.tiles.swapped.get(name) {
            swap(m, metadata, into, twin, self.tiles.turning[name])?;
        }
        Ok(())
    }

    /// Loads what a query tile reads, and makes the two columns of its rows: the bias of
    /// the exponential, `-maximum - ln(sum)`, and the sum of gradient times result.
    fn start_rows(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        head: &Arg,
        row_tile: i64,
    ) -> Result<()> {
        for name in BY_ROWS.into_iter().chain(OF_A_ROW) {
            self.load(m, metadata, name, head, Some(row_tile))?;
        }
        let rows = self.nest.tile[0];
        let column = |name: &str| self.tiles.columns[name];
        let (maximum, sum, bias) = (column(OF_A_ROW[0]), column(OF_A_ROW[1]), column(BIAS));
        run(m, metadata, &[sum], &[bias], &[], |m, given| {
            Ok(vec![float32(m, ops::LOG, given.to_vec(), &[rows, 1])?])
        })?;
        run(m, metadata, &[maximum, bias], &[bias], &[], |m, given| {
            Ok(vec![float32(m, ops::ADD, given.to_vec(), &[rows, 1])?])
        })?;
        let signed = run(m, metadata, &[bias], &[bias], &[], |m, given| {
            let args = vec![given[0].clone(), Arg::Float(-1.)];
            Ok(vec![float32(m, ops::MUL_SCALAR, args, &[rows, 1])?])
        })?;
        m.update_arg(signed, ENGINE, Arg::Str(GPSIMD.into()))?;
        let sizes = [rows, self.nest.backward.shape.size];
        // In float32: the result first, then its products with the gradient.
        let products = self.tiles.products;
        let output = [self.tiles.landed["output"]];
        run(m, metadata, &output, &[products], &[], |_, given| {
            Ok(given.to_vec())
        })?;
        let read = [products, self.tiles.landed["grad"]];
        run(m, metadata, &read, &[products], &[], |m, given| {
            Ok(vec![float32(m, ops::MUL, given.to_vec(), &sizes)?])
        })?;
        let from = [self.tiles.products];
        run(m, metadata, &from, &[column(ROW_SUM)], &[], |m, given| {
            let args = vec![given[0].clone(), ints(&[-1]), Arg::Bool(true)];
            Ok(vec![float32(m, ops::SUM, args, &[rows, 1])?])
        })?;
        Ok(())
    }

    /// Stores the gradient of a query tile, rounded to the dtype of the result.
    fn store_rows(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        head: &Arg,
        row_tile: i64,
    ) -> Result<()> {
        let offsets = self.start(m, head, Some(row_tile))?;
        let turn = turn(m, head, self.nest.row_tiles(), row_tile)?;
        let from = slot(m, Some(self.tiles.leaving[0]), &turn)?;
        run(
            m,
            metadata,
            &[self.tiles.of_query],
            &[from],
            &[],
            |_, given| Ok(given.to_vec()),
        )?;
        let from = with_dims(m, from, offsets.len())?;
        m.store(from, self.outputs[0], offsets, vec![])
    }

    /// Stores the gradients of the key and the value of a head, rounded so too.
    fn store_keys(&self, m: &mut Module, metadata: &mut Metadata, head: &Arg) -> Result<Vec<Arg>> {
        let offsets = self.start(m, head, None)?;
        let turn = turn(m, head, 1, 0)?;
        let summed = [self.tiles.of_key, self.tiles.of_value];
        let tiles = summed.into_iter().zip(&self.tiles.leaving[1..]);
        for ((summed, &tile), &into) in tiles.zip(&self.outputs[1..]) {
            let from = slot(m, Some(tile), &turn)?;
            run(m, metadata, &[summed], &[from], &[], |_, given| {
                Ok(given.to_vec())
            })?;
            let from = with_dims(m, from, offsets.len())?;
            m.store(from, into, offsets.clone(), vec![])?;
        }
        Ok(vec![])
    }
}

/// The steps of a unit.
impl Writer<'_> {
    /// The keys of a unit by bank of PSUM: the first of the bank in the tile, and how many.
    fn banks(&self, place: &Place<'_>) -> Vec<(i64, i64, i64)> {
        let width = self.nest.hardware.bank_columns();
        let count = ceil(place.unit.keys, width);
        let banks =
            (0..count).map(|nth| (nth, nth * width, width.min(place.unit.keys - nth * width)));
        banks.collect()
    }

    /// The first key of a unit's tile in the head.
    fn first_key(&self, place: &Place<'_>) -> i64 {
        place.key_tile * self.nest.tile[1]
    }

    /// A tile of a unit: its rows, and so many of its keys.
    fn of_unit(&self, m: &mut Module, tile: ValueId, place: &Place<'_>) -> Result<ValueId> {
        let own = m.along(tile, 0, &Arg::Int(0), place.unit.rows)?;
        m.along(own, 1, &Arg::Int(0), place.unit.keys)
    }

    /// The rows of a unit in a tile of the query tile's rows.
    fn rows_of(
        &self,
        m: &mut Module,
        tile: ValueId,
        place: &Place<'_>,
        dim: usize,
    ) -> Result<ValueId> {
        m.along(tile, dim, &Arg::Int(place.unit.first), place.unit.rows)
    }

    /// The scores again: TensorE's sums of query and key, out of PSUM without the keys
    /// that a causal row does not see.
    fn score(&self, m: &mut Module, metadata: &mut Metadata, place: &Place<'_>) -> Result<()> {
        let rows = place.unit.rows;
        let query = self.rows_of(m, self.tiles.swapped["query"], place, 1)?;
        let kept = self.of_unit(m, self.tiles.kept, place)?;
        let unread = self.rows_of(m, self.tiles.columns[UNREAD], place, 0)?;
        for (nth, first, keys) in self.banks(place) {
            let start = self.first_key(place) + first;
            let key = m.along(self.tiles.swapped["key"], 1, &Arg::Int(start), keys)?;
            let sums = slot(m, Some(self.tiles.scores), &Arg::Int(nth))?;
            let sums = m.along(sums, 0, &Arg::Int(0), rows)?;
            let sums = m.along(sums, 1, &Arg::Int(0), keys)?;
            let sizes = [rows, keys];
            run(m, metadata, &[query, key], &[sums], &[], |m, given| {
                Ok(vec![multiply(m, given, sizes)?])
            })?;
            let into = m.along(kept, 1, &Arg::Int(first), keys)?;
            let mut read = vec![sums];
            if let Some(places) = self.tiles.places {
                let shape = &self.nest.backward.shape;
                let row = place.row_tile * self.nest.tile[0] % shape.tokens + place.unit.first;
                read.push(m.along(places, 0, &Arg::Int(row), rows)?);
            }
            run(m, metadata, &read, &[into, unread], &[], |m, given| {
                let bound = given.get(1).cloned().unwrap_or(Arg::None);
                let args = vec![given[0].clone(), bound, Arg::Int(start), Arg::Float(HIDDEN)];
                let types = vec![typed(&sizes, FLOAT32), typed(&[rows, 1], FLOAT32)];
                super::both(m, targets().select_max, args, types)
            })?;
        }
        Ok(())
    }

    /// The probabilities: `exp(scale * score + bias)`, normalized by the bias.
    fn share(&self, m: &mut Module, metadata: &mut Metadata, place: &Place<'_>) -> Result<()> {
        let scale = self.nest.scale()?;
        let (rows, keys) = (place.unit.rows, place.unit.keys);
        let kept = self.of_unit(m, self.tiles.kept, place)?;
        let exps = self.of_unit(m, self.tiles.exps, place)?;
        let bias = self.rows_of(m, self.tiles.columns[BIAS], place, 0)?;
        let unread = self.rows_of(m, self.tiles.columns[UNREAD], place, 0)?;
        let stored = crate::codegen::bufferize::dispatch::dtype(&m[exps].typ);
        run(
            m,
            metadata,
            &[kept, bias],
            &[exps, unread],
            &[],
            |m, given| {
                let mut args = given.to_vec();
                args.extend([Arg::Float(scale), Arg::Dtype(stored.clone())]);
                let types = vec![typed(&[rows, keys], &stored.0), typed(&[rows, 1], FLOAT32)];
                super::both(m, targets().exp_sum, args, types)
            },
        )?;
        Ok(())
    }

    /// The gradient of the scores: `scale * probability * (gradient Vᵀ - the row's sum)`.
    fn score_gradient(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        place: &Place<'_>,
    ) -> Result<()> {
        let scale = self.nest.scale()?;
        let rows = place.unit.rows;
        let given = self.rows_of(m, self.tiles.swapped["grad"], place, 1)?;
        let exps = self.of_unit(m, self.tiles.exps, place)?;
        let gradient = self.of_unit(m, self.tiles.gradient, place)?;
        let kept = self.of_unit(m, self.tiles.kept, place)?;
        let row_sum = self.rows_of(m, self.tiles.columns[ROW_SUM], place, 0)?;
        for (nth, first, keys) in self.banks(place) {
            let start = self.first_key(place) + first;
            let value = m.along(self.tiles.swapped["value"], 1, &Arg::Int(start), keys)?;
            let sums = slot(m, Some(self.tiles.shares), &Arg::Int(nth))?;
            let sums = m.along(sums, 0, &Arg::Int(0), rows)?;
            let sums = m.along(sums, 1, &Arg::Int(0), keys)?;
            let sizes = [rows, keys];
            run(m, metadata, &[given, value], &[sums], &[], |m, given| {
                Ok(vec![multiply(m, given, sizes)?])
            })?;
            // In float32, where the scores were, until it is whole.
            let wide = m.along(kept, 1, &Arg::Int(first), keys)?;
            run(m, metadata, &[sums, row_sum], &[wide], &[], |m, given| {
                Ok(vec![float32(m, ops::SUB, given.to_vec(), &sizes)?])
            })?;
            let shares = m.along(exps, 1, &Arg::Int(first), keys)?;
            run(m, metadata, &[wide, shares], &[wide], &[], |m, given| {
                Ok(vec![float32(m, ops::MUL, given.to_vec(), &sizes)?])
            })?;
            let into = m.along(gradient, 1, &Arg::Int(first), keys)?;
            let scaled = run(m, metadata, &[wide], &[into], &[], |m, given| {
                let args = vec![given[0].clone(), Arg::Float(scale)];
                Ok(vec![float32(m, ops::MUL_SCALAR, args, &sizes)?])
            })?;
            m.update_arg(scaled, ENGINE, Arg::Str(GPSIMD.into()))?;
        }
        Ok(())
    }

    /// For each 128 keys of a unit, what its rows add to the gradients of the value,
    /// `Pᵀ G`, and of the key, `dSᵀ Q`. The first rows of a head that see a block copy it.
    fn add_by_keys(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        place: &Place<'_>,
        summed: &mut HashSet<i64>,
    ) -> Result<()> {
        let size = self.nest.backward.shape.size;
        let parts = [
            (self.tiles.exps, "grad", self.tiles.of_value),
            (self.tiles.gradient, "query", self.tiles.of_key),
        ];
        let block = PARTITIONS;
        for first in (0..place.unit.keys).step_by(block as usize) {
            let key = self.first_key(place) + first;
            let is_new = summed.insert(key);
            for (nth, (left, right, into)) in parts.into_iter().enumerate() {
                let left = self.of_unit(m, left, place)?;
                let left = m.along(left, 1, &Arg::Int(first), block)?;
                let right = self.rows_of(m, self.tiles.landed[right], place, 0)?;
                let sums = slot(m, Some(self.tiles.by_keys), &Arg::Int(nth as i64))?;
                let sizes = [block, size];
                run(m, metadata, &[left, right], &[sums], &[], |m, given| {
                    Ok(vec![multiply(m, given, sizes)?])
                })?;
                let into = m.along(into, 0, &Arg::Int(key), block)?;
                add_or_copy(m, metadata, sums, into, is_new, &sizes)?;
            }
        }
        Ok(())
    }

    /// What the keys of a unit add to the gradient of its query rows, `dS K`: the gradient
    /// of the scores is swapped first, so that the keys lie on the partitions.
    fn add_by_rows(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        place: &Place<'_>,
    ) -> Result<()> {
        let (rows, keys) = (place.unit.rows, place.unit.keys);
        let size = self.nest.backward.shape.size;
        let gradient = self.of_unit(m, self.tiles.gradient, place)?;
        let turned = m.along(self.tiles.turned, 0, &Arg::Int(0), keys)?;
        let turned = m.along(turned, 1, &Arg::Int(0), rows)?;
        swap(m, metadata, gradient, turned, self.tiles.passing)?;
        let first = Arg::Int(self.first_key(place));
        let key = m.along(self.tiles.landed["key"], 0, &first, keys)?;
        let sizes = [rows, size];
        let sums = m.along(self.tiles.by_rows, 0, &Arg::Int(0), rows)?;
        run(m, metadata, &[turned, key], &[sums], &[], |m, given| {
            Ok(vec![multiply(m, given, sizes)?])
        })?;
        let into = self.rows_of(m, self.tiles.of_query, place, 0)?;
        add_or_copy(m, metadata, sums, into, place.key_tile == 0, &sizes)
    }
}

/// Takes sums out of PSUM: into a tile that they start, or added to it.
fn add_or_copy(
    m: &mut Module,
    metadata: &mut Metadata,
    sums: ValueId,
    into: ValueId,
    starts: bool,
    sizes: &[i64; 2],
) -> Result<()> {
    if starts {
        run(m, metadata, &[sums], &[into], &[], |_, given| {
            Ok(given.to_vec())
        })?;
        return Ok(());
    }
    run(m, metadata, &[sums, into], &[into], &[], |m, given| {
        Ok(vec![float32(m, ops::ADD, given.to_vec(), sizes)?])
    })?;
    Ok(())
}
