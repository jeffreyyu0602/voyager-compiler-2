//! The loop nest of a flash attention (`attention.md`): a loop over the heads of the key,
//! and in it the units of one head in their order.
//!
//! Each step of a unit is a dispatch, for each bank of PSUM if it has several. The first
//! matmul of a unit stands ahead of the second half of the unit before, so that TensorE goes
//! on while the other engines work. So the last unit of a head ends in the first one of the
//! next head, and that of the last head behind the loop.
use super::{create, rounded};
use crate::backend::trainium::dialect::{targets, COPIES, ENGINE, PARTITIONS, PSUM};
use crate::backend::trainium::hardware::Hardware;
use crate::backend::trainium::instructions::attention::Unit;
use crate::backend::trainium::planner::attention::{Attention, Schedule, SLOTS};
use crate::codegen::bufferize::create::ints;
use crate::codegen::bufferize::dispatch::{dispatch, dtype};
use crate::codegen::bufferize::Metadata;
use crate::codegen::ir::module::{
    fail, Arg, Dtype, Module, OpId, RegionId, Result, Space, Type, ValueId,
};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::Move;
use crate::codegen::memory::Widths;
use crate::codegen::plan::ceil;
use crate::codegen::planning::refusal::Refusal;
use indexmap::IndexMap;
use std::collections::HashMap;

pub mod backward;

/// What the scores of the keys that a row does not see become: the lowest float32.
const HIDDEN: f64 = -3.402_823_466_385_288_6e38;

/// The tiles, by what they hold. Those of a unit have two slots, which units take in turn.
#[derive(Default)]
struct Tiles {
    /// `[elements of a head, tokens]`, and the value the other way round.
    query: Option<ValueId>,
    key: Option<ValueId>,
    value: Option<ValueId>,
    mask: Option<ValueId>,
    /// Where the query, the key and the value land ahead of their swap.
    landed: [Option<ValueId>; 3],
    /// PSUM for the swaps: of the probabilities, of these three, and of the output.
    turning: Option<ValueId>,
    swapped: [Option<ValueId>; 3],
    leaving: Option<ValueId>,
    /// In PSUM: the scores, a slot for each bank, and the matrix ops with the value.
    scores: Option<ValueId>,
    matrix_ops: Option<ValueId>,
    /// Of a unit: the scores, the probabilities, and these swapped.
    kept: Option<ValueId>,
    exps: Option<ValueId>,
    turned: Option<ValueId>,
    /// One value for each row: the maximum of each bank; of all keys so far, and what
    /// follows from it.
    maxima: Option<ValueId>,
    maximum: Option<ValueId>,
    bias: Option<ValueId>,
    sum: Option<ValueId>,
    factor: Option<ValueId>,
    /// For a backward: the largest score of each row, and its sum ahead of the reciprocal.
    largest: Option<ValueId>,
    total: Option<ValueId>,
    /// The output so far, the finished one ahead of its swap, and as it is stored.
    sums: Option<ValueId>,
    ahead: Option<ValueId>,
    output: Option<ValueId>,
    /// The place of each row in its head, and the matrix that adds the mask.
    places: Option<ValueId>,
    diagonal: Option<ValueId>,
}

/// A tensor in DRAM in the order of an operand: a view, and how many elements a load pads
/// ahead of it.
#[derive(Clone)]
struct Source {
    view: ValueId,
    padding: Option<(Vec<i64>, f64)>,
}

/// The nest of one attention.
pub struct Nest<'a> {
    from: &'a Module,
    op: OpId,
    attention: Attention,
    /// The query rows and the keys of a tile.
    tile: [i64; 2],
    schedule: Schedule,
    hardware: &'a Hardware,
}

/// Where a unit stands in its head: its query tile, its key tile and the place among all.
struct Place<'u> {
    unit: &'u Unit,
    row_tile: i64,
    key_tile: i64,
    nth: i64,
}

fn there(tile: Option<ValueId>) -> Result<ValueId> {
    match tile {
        Some(tile) => Ok(tile),
        None => fail("a tile that the attention does not have"),
    }
}

impl<'a> Nest<'a> {
    pub fn of(
        from: &'a Module,
        widths: &Widths,
        op: OpId,
        tile: &[i64],
        hardware: &'a Hardware,
    ) -> std::result::Result<Self, Refusal> {
        let attention = Attention::read(from, widths, op)?;
        let &[rows, keys] = tile else {
            return Err(Refusal::invalid("a tile that is no rows and keys"));
        };
        let tile = [rows, keys];
        let schedule = attention.schedule(tile, hardware)?;
        Ok(Self {
            from,
            op,
            attention,
            tile,
            schedule,
            hardware,
        })
    }

    /// Fills the kernel's region. `buffers`: by value around the region, its buffer;
    /// `outputs` are those of the result and, behind it, of each row's maximum and sum.
    pub fn write(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        buffers: &HashMap<ValueId, ValueId>,
        outputs: &[ValueId],
    ) -> Result<()> {
        let output = outputs[0];
        let tiles = self.allocate(m)?;
        let mut sources = HashMap::new();
        for (name, value) in self.from[self.op].named_values() {
            sources.insert(name, self.source(m, value, buffers)?);
        }
        let mut output = self.destination(m, output)?;
        if self.attention.shape.tokens == 1 {
            // The heads that share a key stand where the tokens do.
            let query = sources.get_mut("query").expect("an attention has a query");
            let rank = m.shape(output).len();
            query.view = exchange(m, query.view, [rank - 3, rank - 1])?;
            if let Some((ahead, _)) = &mut query.padding {
                ahead.swap(rank - 3, rank - 1);
            }
            output = exchange(m, output, [rank - 3, rank - 2])?;
        }
        if self.attention.shape.is_turned {
            let rank = m.shape(output).len();
            output = exchange(m, output, [rank - 2, rank - 1])?;
        }
        let writer = Writer {
            nest: self,
            tiles,
            sources,
            output,
            statistics: outputs[1..].to_vec(),
        };
        writer.write(m, metadata)
    }

    /// The units of a head in their order.
    fn places(&self) -> Vec<Place<'_>> {
        let mut all = vec![];
        for (step, units) in self.schedule.units.iter().enumerate() {
            for unit in units {
                all.push(Place {
                    unit,
                    row_tile: step as i64 / self.key_tiles(),
                    key_tile: step as i64 % self.key_tiles(),
                    nth: all.len() as i64,
                });
            }
        }
        all
    }

    /// How many units a head has.
    fn units(&self) -> i64 {
        self.schedule
            .units
            .iter()
            .map(|units| units.len() as i64)
            .sum()
    }

    fn step_of(&self, place: &Place<'_>) -> i64 {
        place.row_tile * self.key_tiles() + place.key_tile
    }

    fn argument(&self, name: &str) -> Result<ValueId> {
        let named = self.from[self.op].named_values();
        match named.iter().find(|own| own.0 == name) {
            Some(own) => Ok(own.1),
            None => fail(format!("an attention without {name}")),
        }
    }

    fn dtype_of(&self, value: ValueId) -> Dtype {
        dtype(&self.from[value].typ)
    }

    /// What the probabilities and the output are stored in.
    fn stored(&self) -> Result<Dtype> {
        Ok(self.dtype_of(self.argument("value")?))
    }

    fn scale(&self) -> Result<f64> {
        let scale: Option<f64> = self.from[self.op].arg("scale")?;
        Ok(scale.unwrap_or(1. / (self.attention.shape.size as f64).sqrt()))
    }

    /// The query tiles of a head.
    fn row_tiles(&self) -> i64 {
        self.attention.shape.rows() / self.tile[0]
    }

    fn key_tiles(&self) -> i64 {
        self.attention.shape.keys / self.tile[1]
    }

    fn banks(&self) -> i64 {
        ceil(self.tile[1], self.hardware.bank_columns())
    }

    /// The tiles of a mask that stay on chip.
    fn kept_mask_tiles(&self) -> Option<i64> {
        let mask = self.attention.shape.mask.as_ref()?;
        let all = self.attention.mask_tiles(mask, self.tile);
        all.filter(|&all| all <= SLOTS)
    }

    fn allocate(&self, m: &mut Module) -> Result<Tiles> {
        let shape = &self.attention.shape;
        let [rows, keys] = self.tile;
        let (float32, stored) = (Dtype("float32".into()), self.stored()?);
        let [query, key, value] = ["query", "key", "value"].map(|name| self.argument(name));
        let given = [query?, key?, value?].map(|value| self.dtype_of(value));
        let sizes = [
            [shape.size, rows],
            [shape.size, shape.keys],
            [shape.keys, shape.size],
        ];
        let mut tiles = Tiles::default();
        let mut own = |name: &str, sizes: [i64; 2], dtype: &Dtype, slots| {
            let made = m.alloc(&sizes, dtype, Space::Scratchpad, slots, name);
            made.map(Some)
        };
        tiles.query = own("query_tile", sizes[0], &given[0], SLOTS)?;
        tiles.key = own("key_tile", sizes[1], &given[1], SLOTS)?;
        tiles.value = own("value_tile", sizes[2], &given[2], SLOTS)?;
        for (nth, [down, along]) in sizes.into_iter().enumerate() {
            if self.schedule.swaps[nth] {
                tiles.landed[nth] = own("landed", [along, down], &given[nth], 1)?;
            }
        }
        tiles.kept = own("scores", [PARTITIONS, keys], &float32, SLOTS)?;
        tiles.exps = own("exps", [PARTITIONS, keys], &stored, SLOTS)?;
        tiles.turned = own("exps_turned", [keys, PARTITIONS], &stored, SLOTS)?;
        let is_one = self.key_tiles() == 1;
        let slots = if is_one { 1 } else { SLOTS };
        tiles.maximum = own("maximum", [rows, 1], &float32, slots)?;
        tiles.bias = own("bias", [rows, 1], &float32, slots)?;
        tiles.sum = own("sum", [rows, 1], &float32, slots)?;
        if shape.keeps_statistics {
            tiles.largest = own("largest", [rows, 1], &float32, SLOTS)?;
            tiles.total = own("total", [rows, 1], &float32, SLOTS)?;
        }
        if self.banks() > 1 {
            tiles.maxima = own("maxima", [PARTITIONS, self.banks()], &float32, 1)?;
        }
        if !is_one {
            tiles.factor = own("factor", [rows, 1], &float32, slots)?;
            tiles.sums = own("sums", [rows, shape.size], &float32, 1)?;
        }
        tiles.output = match shape.is_turned {
            true => {
                tiles.ahead = own("finished", [rows, shape.size], &stored, 1)?;
                own("output_tile", [shape.size, rows], &stored, SLOTS)?
            }
            false => own("output_tile", [rows, shape.size], &stored, SLOTS)?,
        };
        if shape.is_causal {
            tiles.places = own("places", [shape.tokens, 1], &float32, 1)?;
        }
        if let Some(mask) = &shape.mask {
            let dtype = self.dtype_of(self.argument("attn_mask")?);
            if mask.is_in_psum {
                tiles.diagonal = own("diagonal", [PARTITIONS; 2], &dtype, 1)?;
            }
            let copies = match mask.rows {
                1 => vec![(COPIES, Arg::Int(PARTITIONS))],
                _ => vec![],
            };
            tiles.mask = Some(m.alloc_with(
                &[mask.rows.min(rows), keys],
                &dtype,
                Space::Scratchpad,
                self.kept_mask_tiles().unwrap_or(SLOTS),
                copies,
                "mask_tile",
            )?);
        }

        let mut bank = |name: &str, columns, dtype: &Dtype, slots| {
            let made = m.alloc(&[PARTITIONS, columns], dtype, PSUM, slots, name);
            made.map(Some)
        };
        let width = keys.min(self.hardware.bank_columns());
        tiles.scores = bank("score_sums", width, &float32, SLOTS * self.banks())?;
        tiles.matrix_ops = bank("matrix_ops", shape.size, &float32, SLOTS)?;
        let bits = shape.value_bits;
        let half = self.hardware.psum_bank_bytes / 2;
        tiles.turning = bank("exps_turning", held(half, bits), &stored, SLOTS)?;
        let room = self.schedule.room;
        for (nth, dtype) in given.iter().enumerate() {
            if self.schedule.swaps[nth] {
                let bits = self.attention.bits(nth);
                tiles.swapped[nth] = bank("turning", held(room, bits), dtype, 1)?;
            }
        }
        if shape.is_turned {
            tiles.leaving = bank("output_turning", held(room, bits), &stored, 1)?;
        }
        Ok(tiles)
    }

    /// The tensor that an operand comes from, as the moves ahead of the attention show it.
    fn source(
        &self,
        m: &mut Module,
        value: ValueId,
        buffers: &HashMap<ValueId, ValueId>,
    ) -> Result<Source> {
        let mut path = vec![];
        let mut from = value;
        let mut view = loop {
            if let Some(&buffer) = buffers.get(&from) {
                break buffer;
            }
            let Some(op) = self.from.maker(from) else {
                return fail("an operand of no buffer");
            };
            path.push(op);
            from = self.from[op].all_input_values()[0];
        };
        let mut padding: Option<(Vec<i64>, f64)> = None;
        for op in path.into_iter().rev() {
            let own = &self.from[op];
            let shape = self.from.shape(own.results[0]);
            if own.target == ops::PERMUTE {
                let order = order_of(own.arg("dims")?);
                view =
                    m.create_view(ops::PERMUTE, vec![Arg::Value(view), listed(&order)], "seen")?;
                if let Some((ahead, _)) = &mut padding {
                    *ahead = order.iter().map(|&dim| ahead[dim]).collect();
                }
                continue;
            }
            match (self.from.move_of(own)?, &padding) {
                (Some(Move::View), None) => view = m.reshaped(view, shape)?,
                (Some(Move::View), Some(_))
                    if shape == self.from.shape(own.all_input_values()[0]) => {}
                (Some(Move::Slice { dim, start, step }), None) => {
                    let mut offsets = vec![Arg::Int(0); shape.len()];
                    let mut steps = vec![1; shape.len()];
                    (offsets[dim], steps[dim]) = (Arg::Int(start), step);
                    view = m.subview(view, offsets, shape, &steps, &[])?;
                }
                (Some(Move::Pad { before, fill }), None) => padding = Some((before, fill)),
                _ => return fail(format!("{} ahead of an attention", own.target)),
            }
        }
        Ok(Source { view, padding })
    }

    /// The buffer of the kernel's result, seen as `[.., tokens, elements of a head]`.
    fn destination(&self, m: &mut Module, output: ValueId) -> Result<ValueId> {
        let mut path = vec![];
        let end = *self.from[self.region()]
            .operations
            .last()
            .expect("a kernel ends");
        let mut given = self.from[end].all_input_values()[0];
        while let Some(op) = self.from.maker(given).filter(|&op| op != self.op) {
            path.push(op);
            given = self.from[op].all_input_values()[0];
        }
        let mut view = output;
        for op in path {
            let own = &self.from[op];
            let shape = self.from.shape(own.all_input_values()[0]);
            view = match self.from.move_of(own)? {
                _ if own.target == ops::PERMUTE => {
                    let order = order_of(own.arg("dims")?);
                    let mut back = vec![0; order.len()];
                    for (place, &dim) in order.iter().enumerate() {
                        back[dim] = place;
                    }
                    m.create_view(ops::PERMUTE, vec![Arg::Value(view), listed(&back)], "seen")?
                }
                Some(Move::View) => m.reshaped(view, shape)?,
                _ => return fail(format!("{} behind an attention", own.target)),
            };
        }
        if self.from[self.op].arg(ops::TRANSPOSE_OUTPUT)? {
            let rank = m.shape(view).len();
            view = exchange(m, view, [rank - 2, rank - 1])?;
        }
        Ok(view)
    }

    fn region(&self) -> RegionId {
        self.from[self.op].parent
    }
}

/// The columns of a tile of PSUM of so many bytes; an element of 8 bits takes two places.
fn held(room: i64, bits: i64) -> i64 {
    room / (bits / 8)
}

fn order_of(dims: Vec<i64>) -> Vec<usize> {
    let rank = dims.len() as i64;
    dims.into_iter()
        .map(|dim| dim.rem_euclid(rank) as usize)
        .collect()
}

/// A view with two dims in each other's place.
fn exchange(m: &mut Module, view: ValueId, [one, other]: [usize; 2]) -> Result<ValueId> {
    let mut order: Vec<usize> = (0..m.shape(view).len()).collect();
    order.swap(one, other);
    m.create_view(ops::PERMUTE, vec![Arg::Value(view), listed(&order)], "seen")
}

fn listed(order: &[usize]) -> Arg {
    ints(&order.iter().map(|&dim| dim as i64).collect::<Vec<_>>())
}

/// Writes the nest, its tiles allocated.
struct Writer<'w> {
    nest: &'w Nest<'w>,
    tiles: Tiles,
    sources: HashMap<&'w str, Source>,
    /// The result's buffer, its last two dims as those of the tile that is stored.
    output: ValueId,
    /// The buffers of each row's maximum and sum, if they are stored.
    statistics: Vec<ValueId>,
}

/// The schedule.
impl Writer<'_> {
    fn write(&self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        self.set_once(m, metadata)?;
        let heads = self.nest.attention.shape.heads;
        let units = self.nest.places();
        let Some(last) = units.last() else {
            return fail("an attention without rows");
        };
        let first = Arg::Int(0);
        self.load_head(m, metadata, &first)?;
        self.load_query(m, metadata, &first, 0)?;
        if self.tiles.mask.is_some() {
            for nth in 0..self.nest.kept_mask_tiles().unwrap_or(1) {
                self.load_mask(m, &first, nth)?;
            }
        }
        m.repeat((0, heads), vec![], |m, head, _| {
            for (nth, place) in units.iter().enumerate() {
                self.score(m, metadata, place, head)?;
                match nth {
                    0 => {
                        let is_behind = m.compare("sgt", head, &Arg::Int(0))?;
                        m.when(&is_behind, |m| {
                            let before = m.arith(ops::SUBI, head, &Arg::Int(1))?;
                            self.attend(m, metadata, last, &before)
                        })?;
                    }
                    _ => self.attend(m, metadata, &units[nth - 1], head)?,
                }
                self.load_ahead(m, metadata, place, head)?;
                self.normalize(m, metadata, place, head)?;
            }
            Ok(vec![])
        })?;
        self.attend(m, metadata, last, &Arg::Int(heads - 1))
    }

    /// Loads what the next query tile, the next key tile and the next head read, beside the
    /// first unit of this one.
    fn load_ahead(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        place: &Place<'_>,
        head: &Arg,
    ) -> Result<()> {
        let next = m.arith(ops::ADDI, head, &Arg::Int(1))?;
        let heads = Arg::Int(self.nest.attention.shape.heads);
        let has_next = m.compare("slt", &next, &heads)?;
        if place.nth == 0 {
            m.when(&has_next, |m| self.load_head(m, metadata, &next))?;
        }
        if place.key_tile == 0 && place.unit.first == 0 {
            match place.row_tile + 1 {
                tile if tile < self.nest.row_tiles() => {
                    self.load_query(m, metadata, head, tile)?;
                }
                _ => m.when(&has_next, |m| self.load_query(m, metadata, &next, 0))?,
            }
        }
        let is_loaded = self.tiles.mask.is_some() && self.nest.kept_mask_tiles().is_none();
        if is_loaded && place.unit.first == 0 {
            match self.nest.step_of(place) + 1 {
                step if step < self.nest.row_tiles() * self.nest.key_tiles() => {
                    self.load_mask(m, head, step)?;
                }
                _ => m.when(&has_next, |m| self.load_mask(m, &next, 0))?,
            }
        }
        Ok(())
    }
}

/// The steps of a unit, by their number in `attention.md`.
impl Writer<'_> {
    /// Step 1: the products of the query and the key, a bank for each `width` keys, and the
    /// mask that TensorE adds.
    fn score(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        place: &Place<'_>,
        head: &Arg,
    ) -> Result<()> {
        let rows = place.unit.rows;
        let turn = turn(m, head, self.nest.row_tiles(), place.row_tile)?;
        let query = slot(m, self.tiles.query, &turn)?;
        let query = m.along(query, 1, &Arg::Int(place.unit.first), rows)?;
        let turn = self::turn(m, head, 1, 0)?;
        let key = slot(m, self.tiles.key, &turn)?;
        for bank in self.banks(m, place, head)? {
            let first = place.key_tile * self.nest.tile[1] + bank.first;
            let keys = m.along(key, 1, &Arg::Int(first), bank.keys)?;
            let sizes = [rows, bank.keys];
            run(
                m,
                metadata,
                &[query, keys],
                &[bank.scores],
                &[],
                |m, given| Ok(vec![multiply(m, given, sizes)?]),
            )?;
            if let Some(diagonal) = self.tiles.diagonal {
                let one = m.along(diagonal, 0, &Arg::Int(0), rows)?;
                let one = m.along(one, 1, &Arg::Int(0), rows)?;
                let mask = self.mask_of(m, place, head, &bank)?;
                let given = [one, mask, bank.scores];
                run(m, metadata, &given, &[bank.scores], &[], |m, given| {
                    let mask = multiply(m, &given[..2], sizes)?;
                    let both = vec![mask, given[2].clone()];
                    Ok(vec![float32(m, ops::ADD, both, &sizes)?])
                })?;
            }
        }
        Ok(())
    }

    /// Steps 2 to 4: the scores out of PSUM with the maximum of each row, and the
    /// probabilities with their sum.
    fn normalize(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        place: &Place<'_>,
        head: &Arg,
    ) -> Result<()> {
        let nest = self.nest;
        let Unit { rows, keys, .. } = *place.unit;
        let kept = self.of_unit(m, self.tiles.kept, place, head, [rows, keys])?;
        let maximum = self.column(m, self.tiles.maximum, place, 0)?;
        let banks = self.banks(m, place, head)?;
        let largest = |m: &mut Module, metadata: &mut Metadata, from: ValueId| {
            run(m, metadata, &[from], &[maximum], &[], |m, given| {
                let args = vec![given[0].clone(), ints(&[-1]), Arg::Bool(true)];
                Ok(vec![float32(m, ops::AMAX, args, &[rows, 1])?])
            })
        };
        let adds_mask = self.tiles.mask.is_some() && self.tiles.diagonal.is_none();
        for (nth, bank) in banks.iter().enumerate() {
            let sizes = [rows, bank.keys];
            let into = m.along(kept, 1, &Arg::Int(bank.first), bank.keys)?;
            if adds_mask {
                let mask = self.mask_of(m, place, head, bank)?;
                // What is added behind the scaling counts more ahead of it.
                let factor = 1. / nest.scale()?;
                let given = [bank.scores, mask];
                run(m, metadata, &given, &[into], &[], |m, given| {
                    let how = IndexMap::from([("alpha".into(), Arg::Float(factor))]);
                    let typ = typed(&sizes, FLOAT32);
                    let own = create(m, ops::ADD, given.to_vec(), how, typ, "masked")?;
                    Ok(vec![Arg::Value(own)])
                })?;
                continue;
            }
            let most = match banks.len() {
                1 => maximum,
                _ => {
                    let own = m.along(there(self.tiles.maxima)?, 0, &Arg::Int(0), rows)?;
                    m.along(own, 1, &Arg::Int(nth as i64), 1)?
                }
            };
            let mut read = vec![bank.scores];
            if let Some(places) = self.tiles.places {
                let shape = &nest.attention.shape;
                let first = place.row_tile * nest.tile[0] % shape.tokens + place.unit.first;
                read.push(m.along(places, 0, &Arg::Int(first), rows)?);
            }
            let start = place.key_tile * nest.tile[1] + bank.first;
            run(m, metadata, &read, &[into, most], &[], |m, given| {
                let bound = given.get(1).cloned().unwrap_or(Arg::None);
                let args = vec![given[0].clone(), bound, Arg::Int(start), Arg::Float(HIDDEN)];
                let types = vec![typed(&sizes, FLOAT32), typed(&[rows, 1], FLOAT32)];
                both(m, targets().select_max, args, types)
            })?;
        }
        if adds_mask {
            largest(m, metadata, kept)?;
        } else if banks.len() > 1 {
            let own = m.along(there(self.tiles.maxima)?, 0, &Arg::Int(0), rows)?;
            let own = m.along(own, 1, &Arg::Int(0), banks.len() as i64)?;
            largest(m, metadata, own)?;
        }
        if place.key_tile > 0 {
            let before = self.column(m, self.tiles.maximum, place, 1)?;
            run(
                m,
                metadata,
                &[maximum, before],
                &[maximum],
                &[],
                |m, given| Ok(vec![float32(m, ops::MAXIMUM, given.to_vec(), &[rows, 1])?]),
            )?;
        }
        let scale = nest.scale()?;
        let bias = self.column(m, self.tiles.bias, place, 0)?;
        let scaled = run(m, metadata, &[maximum], &[bias], &[], |m, given| {
            let args = vec![given[0].clone(), Arg::Float(-scale)];
            Ok(vec![float32(m, ops::MUL_SCALAR, args, &[rows, 1])?])
        })?;
        m.update_arg(scaled, ENGINE, Arg::Str(GPSIMD.into()))?;
        let exps = self.of_unit(m, self.tiles.exps, place, head, [rows, keys])?;
        let sum = self.column(m, self.tiles.sum, place, 0)?;
        self.exponential(m, metadata, [kept, bias], &[exps, sum])
    }

    /// Steps 5 to 7: the probabilities swapped, their matrix ops with the value, and what they
    /// add to the output.
    fn attend(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        place: &Place<'_>,
        head: &Arg,
    ) -> Result<()> {
        let (nest, size) = (self.nest, self.nest.attention.shape.size);
        let Unit {
            first, rows, keys, ..
        } = *place.unit;
        let exps = self.of_unit(m, self.tiles.exps, place, head, [rows, keys])?;
        let turned = self.of_unit(m, self.tiles.turned, place, head, [keys, rows])?;
        swap(m, metadata, exps, turned, there(self.tiles.turning)?)?;
        let turn = turn(m, head, 1, 0)?;
        let value = slot(m, self.tiles.value, &turn)?;
        let value = m.along(value, 0, &Arg::Int(place.key_tile * nest.tile[1]), keys)?;
        let sizes = [rows, size];
        let matrix_ops = self.of_unit(m, self.tiles.matrix_ops, place, head, sizes)?;
        run(
            m,
            metadata,
            &[turned, value],
            &[matrix_ops],
            &[],
            |m, given| Ok(vec![multiply(m, given, sizes)?]),
        )?;

        let sum = self.column(m, self.tiles.sum, place, 0)?;
        let mut sums = matrix_ops;
        if place.key_tile > 0 {
            // The rows so far were scaled by another maximum.
            let [before, last] =
                [self.tiles.maximum, self.tiles.sum].map(|tile| self.column(m, tile, place, 1));
            let (before, last) = (before?, last?);
            let bias = self.column(m, self.tiles.bias, place, 0)?;
            let factor = self.column(m, self.tiles.factor, place, 0)?;
            self.exponential(m, metadata, [before, bias], &[factor])?;
            scale_and_add(m, metadata, [last, factor, sum], sum)?;
            sums = m.along(there(self.tiles.sums)?, 0, &Arg::Int(first), rows)?;
            scale_and_add(m, metadata, [sums, factor, matrix_ops], sums)?;
        } else if !place.unit.is_last {
            sums = m.along(there(self.tiles.sums)?, 0, &Arg::Int(first), rows)?;
            run(m, metadata, &[matrix_ops], &[sums], &[], |_, given| {
                Ok(given.to_vec())
            })?;
        }
        if !place.unit.is_last {
            return Ok(());
        }
        let turn = self::turn(m, head, nest.row_tiles(), place.row_tile)?;
        if nest.attention.shape.keeps_statistics {
            // The largest score as the op has it, scaled, and the sum as it is.
            let scale = nest.scale()?;
            let maximum = self.column(m, self.tiles.maximum, place, 0)?;
            let kept = |m: &mut Module, tile| {
                let own = slot(m, tile, &turn)?;
                m.along(own, 0, &Arg::Int(first), rows)
            };
            let largest = kept(m, self.tiles.largest)?;
            let scaled = run(m, metadata, &[maximum], &[largest], &[], |m, given| {
                let args = vec![given[0].clone(), Arg::Float(scale)];
                Ok(vec![float32(m, ops::MUL_SCALAR, args, &[rows, 1])?])
            })?;
            m.update_arg(scaled, ENGINE, Arg::Str(GPSIMD.into()))?;
            let total = kept(m, self.tiles.total)?;
            run(m, metadata, &[sum], &[total], &[], |_, given| {
                Ok(given.to_vec())
            })?;
        }
        let output = slot(m, self.tiles.output, &turn)?;
        let finished = self.tiles.ahead.unwrap_or(output);
        let own = m.along(finished, 0, &Arg::Int(first), rows)?;
        run(m, metadata, &[sum], &[sum], &[], |m, given| {
            Ok(vec![float32(
                m,
                ops::RECIPROCAL,
                given.to_vec(),
                &[rows, 1],
            )?])
        })?;
        run(m, metadata, &[sums, sum], &[own], &[], |m, given| {
            Ok(vec![float32(m, ops::MUL, given.to_vec(), &sizes)?])
        })?;
        if first + rows < nest.tile[0] {
            return Ok(());
        }
        if self.tiles.ahead.is_some() {
            swap(m, metadata, finished, output, there(self.tiles.leaving)?)?;
        }
        let kept = [self.tiles.largest, self.tiles.total];
        for (tile, &into) in kept.into_iter().zip(&self.statistics) {
            let (mut offsets, row) = self.rows_from(m, head, place.row_tile)?;
            offsets.extend([row, Arg::Int(0)]);
            let from = slot(m, tile, &turn)?;
            let from = with_dims(m, from, offsets.len())?;
            m.store(from, into, offsets, vec![])?;
        }
        self.store(m, output, place, head)
    }

    /// `exp(scale * given + bias)`, and the sum of each row if a tile for it is given.
    fn exponential(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        [from, bias]: [ValueId; 2],
        into: &[ValueId],
    ) -> Result<()> {
        let scale = self.nest.scale()?;
        let (sizes, stored) = (m.shape(from).to_vec(), dtype(&m[into[0]].typ));
        run(m, metadata, &[from, bias], into, &[], |m, given| {
            let mut args = given.to_vec();
            args.extend([Arg::Float(scale), Arg::Dtype(stored.clone())]);
            let types = vec![typed(&sizes, &stored.0), typed(&[sizes[0], 1], FLOAT32)];
            both(m, targets().exp_sum, args, types)
        })?;
        Ok(())
    }
}

/// The scores of a unit in one bank of PSUM: which of its keys these are.
struct Bank {
    scores: ValueId,
    first: i64,
    keys: i64,
}

/// Where the values of a unit lie.
impl Writer<'_> {
    fn banks(&self, m: &mut Module, place: &Place<'_>, head: &Arg) -> Result<Vec<Bank>> {
        let (width, count) = (self.nest.hardware.bank_columns(), self.nest.banks());
        let turn = turn(m, head, self.nest.units(), place.nth)?;
        let ahead = m.arith(ops::MULI, &turn, &Arg::Int(count))?;
        let mut banks = vec![];
        for (nth, first) in (0..place.unit.keys).step_by(width as usize).enumerate() {
            let at = m.arith(ops::ADDI, &ahead, &Arg::Int(nth as i64))?;
            let keys = (place.unit.keys - first).min(width);
            let scores = slot(m, self.tiles.scores, &at)?;
            let scores = m.along(scores, 0, &Arg::Int(0), place.unit.rows)?;
            banks.push(Bank {
                scores: m.along(scores, 1, &Arg::Int(0), keys)?,
                first,
                keys,
            });
        }
        Ok(banks)
    }

    /// Its part of a tile that units take in turn.
    fn of_unit(
        &self,
        m: &mut Module,
        tile: Option<ValueId>,
        place: &Place<'_>,
        head: &Arg,
        sizes: [i64; 2],
    ) -> Result<ValueId> {
        let turn = turn(m, head, self.nest.units(), place.nth)?;
        let own = slot(m, tile, &turn)?;
        let own = m.along(own, 0, &Arg::Int(0), sizes[0])?;
        m.along(own, 1, &Arg::Int(0), sizes[1])
    }

    /// The values of its rows as this key tile leaves them, or as the one `before` has.
    fn column(
        &self,
        m: &mut Module,
        tile: Option<ValueId>,
        place: &Place<'_>,
        before: i64,
    ) -> Result<ValueId> {
        let own = slot(m, tile, &Arg::Int((place.key_tile + before) % SLOTS))?;
        m.along(own, 0, &Arg::Int(place.unit.first), place.unit.rows)
    }

    /// The mask of its rows, for the keys of a bank.
    fn mask_of(
        &self,
        m: &mut Module,
        place: &Place<'_>,
        head: &Arg,
        bank: &Bank,
    ) -> Result<ValueId> {
        let (nest, unit) = (self.nest, place.unit);
        let step = nest.step_of(place);
        let turn = match nest.kept_mask_tiles() {
            Some(all) => Arg::Int(step % all),
            None => turn(m, head, nest.row_tiles() * nest.key_tiles(), step)?,
        };
        let own = slot(m, self.tiles.mask, &turn)?;
        let own = m.along(own, 1, &Arg::Int(bank.first), bank.keys)?;
        if m.shape(own)[0] > 1 {
            return m.along(own, 0, &Arg::Int(unit.first), unit.rows);
        }
        let sizes = ints(&[unit.rows, bank.keys]);
        m.create_view(ops::EXPAND, vec![Arg::Value(own), sizes], "mask_rows")
    }
}

/// The copies.
impl Writer<'_> {
    fn load_head(&self, m: &mut Module, metadata: &mut Metadata, head: &Arg) -> Result<()> {
        let turn = turn(m, head, 1, 0)?;
        for (nth, name) in OPERANDS.iter().enumerate().skip(1) {
            let ahead = m.shape(self.sources[name].view).len() - 2;
            let shape = self.nest.from.shape(self.nest.argument("key")?);
            let mut offsets = m.delinearize(head, &shape[..ahead])?;
            offsets.extend([Arg::Int(0), Arg::Int(0)]);
            self.load(m, metadata, nth, &turn, offsets)?;
        }
        Ok(())
    }

    fn load_query(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        head: &Arg,
        row_tile: i64,
    ) -> Result<()> {
        let turn = turn(m, head, self.nest.row_tiles(), row_tile)?;
        let (mut offsets, row) = self.rows_from(m, head, row_tile)?;
        offsets.extend([Arg::Int(0), row]);
        self.load(m, metadata, 0, &turn, offsets)
    }

    /// Loads a tile of the query, the key or the value, and swaps it.
    fn load(
        &self,
        m: &mut Module,
        metadata: &mut Metadata,
        nth: usize,
        turn: &Arg,
        mut offsets: Vec<Arg>,
    ) -> Result<()> {
        let tiles = &self.tiles;
        let into = slot(m, [tiles.query, tiles.key, tiles.value][nth], turn)?;
        let Source {
            mut view,
            mut padding,
        } = self.sources[OPERANDS[nth]].clone();
        let Some(landed) = tiles.landed[nth] else {
            return copy_in(m, view, into, offsets, padding);
        };
        // It lands as it is stored.
        let last = [offsets.len() - 2, offsets.len() - 1];
        offsets.swap(last[0], last[1]);
        if let Some((ahead, _)) = &mut padding {
            ahead.swap(last[0], last[1]);
        }
        view = exchange(m, view, last)?;
        copy_in(m, view, landed, offsets, padding)?;
        swap(m, metadata, landed, into, there(tiles.swapped[nth])?)
    }

    /// Loads tile `nth` of the mask: of all of them, or on that step of a head.
    fn load_mask(&self, m: &mut Module, head: &Arg, nth: i64) -> Result<()> {
        let nest = self.nest;
        let steps = nest.row_tiles() * nest.key_tiles();
        let turn = match nest.kept_mask_tiles() {
            Some(_) => Arg::Int(nth),
            None => turn(m, head, steps, nth)?,
        };
        let into = slot(m, self.tiles.mask, &turn)?;
        let Source { view, padding } = self.sources["attn_mask"].clone();
        let (lead, row) = self.rows_from(m, head, nth / nest.key_tiles())?;
        let shape = m.shape(view).to_vec();
        let ahead = shape.len() - 2;
        // A dim of one element is for all.
        let lead = &lead[lead.len() - ahead..];
        let place = lead.iter().chain([&row]).zip(&shape);
        let place = place.map(|(at, &size)| if size == 1 { Arg::Int(0) } else { at.clone() });
        let mut offsets: Vec<Arg> = place.collect();
        offsets.push(Arg::Int(nth % nest.key_tiles() * nest.tile[1]));
        copy_in(m, view, into, offsets, padding)
    }

    fn store(&self, m: &mut Module, output: ValueId, place: &Place<'_>, head: &Arg) -> Result<()> {
        let (mut offsets, row) = self.rows_from(m, head, place.row_tile)?;
        match self.tiles.ahead {
            Some(_) => offsets.extend([Arg::Int(0), row]),
            None => offsets.extend([row, Arg::Int(0)]),
        }
        let from = with_dims(m, output, offsets.len())?;
        m.store(from, self.output, offsets, vec![])
    }

    /// Where the rows of a query tile start: by dim ahead of the last two, and in the tokens.
    fn rows_from(&self, m: &mut Module, head: &Arg, row_tile: i64) -> Result<(Vec<Arg>, Arg)> {
        let shape = &self.nest.attention.shape;
        let heads = self.nest.from.shape(self.nest.argument("key")?);
        let mut lead = m.delinearize(head, &heads[..heads.len() - 2])?;
        let first = row_tile * self.nest.tile[0];
        let Some(last) = lead.last_mut() else {
            return Ok((lead, Arg::Int(first)));
        };
        let own = m.arith(ops::MULI, last, &Arg::Int(shape.groups))?;
        let start = |m: &mut Module, by| m.arith(ops::ADDI, &own, &Arg::Int(by));
        if shape.tokens == 1 {
            // The heads stand where the tokens do.
            *last = Arg::Int(0);
            let row = start(m, first)?;
            return Ok((lead, row));
        }
        *last = start(m, first / shape.tokens)?;
        Ok((lead, Arg::Int(first % shape.tokens)))
    }

    /// Makes the tiles that stay as they are.
    fn set_once(&self, m: &mut Module, metadata: &mut Metadata) -> Result<()> {
        if let Some(places) = self.tiles.places {
            set_places(m, metadata, places)?;
        }
        if let Some(diagonal) = self.tiles.diagonal {
            let (sizes, dtype) = (m.shape(diagonal).to_vec(), dtype(&m[diagonal].typ));
            let value = 1. / self.nest.scale()?;
            run(m, metadata, &[], &[diagonal], &[], |m, _| {
                let args = vec![
                    Arg::Int(sizes[0]),
                    Arg::Float(value),
                    Arg::Dtype(dtype.clone()),
                ];
                let typ = typed(&sizes, &dtype.0);
                let own = create(
                    m,
                    targets().diagonal,
                    args,
                    IndexMap::new(),
                    typ,
                    "diagonal",
                )?;
                Ok(vec![Arg::Value(own)])
            })?;
        }
        Ok(())
    }
}

/// Fills a column with the place of each row in its head.
fn set_places(m: &mut Module, metadata: &mut Metadata, places: ValueId) -> Result<()> {
    let count = m.shape(places)[0];
    run(m, metadata, &[], &[places], &[], |m, _| {
        let args = [0, count, 1].map(Arg::Int).to_vec();
        let how = IndexMap::from([("dtype".into(), Arg::Dtype(Dtype(FLOAT32.into())))]);
        let own = create(
            m,
            ops::ARANGE,
            args,
            how,
            typed(&[count], FLOAT32),
            "places",
        )?;
        let sizes = ints(&[count, 1]);
        Ok(vec![float32(
            m,
            ops::VIEW,
            vec![Arg::Value(own), sizes],
            &[count, 1],
        )?])
    })?;
    Ok(())
}

/// What tile `nth` of each unit, or of each load, takes: every second one the other slot.
fn turn(m: &mut Module, head: &Arg, in_head: i64, nth: i64) -> Result<Arg> {
    let ahead = m.arith(ops::MULI, head, &Arg::Int(in_head % SLOTS))?;
    let all = m.arith(ops::ADDI, &ahead, &Arg::Int(nth % SLOTS))?;
    m.arith(ops::REMSI, &all, &Arg::Int(SLOTS))
}

/// A slot of a tile, or the tile if it has one only.
fn slot(m: &mut Module, tile: Option<ValueId>, nth: &Arg) -> Result<ValueId> {
    let tile = there(tile)?;
    let mut sizes = m.shape(tile).to_vec();
    if sizes.len() == 2 {
        return Ok(tile);
    }
    sizes[0] = 1;
    let offsets = vec![nth.clone(), Arg::Int(0), Arg::Int(0)];
    m.subview(tile, offsets, &sizes, &[1; 3], &[0])
}

/// A tile with dims of one element ahead, so many in all.
fn with_dims(m: &mut Module, tile: ValueId, rank: usize) -> Result<ValueId> {
    let mut sizes = vec![1; rank - 2];
    sizes.extend(m.shape(tile));
    m.reshaped(tile, &sizes)
}

fn copy_in(
    m: &mut Module,
    from: ValueId,
    into: ValueId,
    offsets: Vec<Arg>,
    padding: Option<(Vec<i64>, f64)>,
) -> Result<()> {
    let into = with_dims(m, into, offsets.len())?;
    let how = match padding {
        Some((ahead, fill)) => vec![("padding", ints(&ahead)), ("value", Arg::Float(fill))],
        None => vec![],
    };
    m.load(from, into, offsets, how)
}

/// One dispatch: `body` is given the tensors of what it reads, and gives what goes into `outs`.
fn run(
    m: &mut Module,
    metadata: &mut Metadata,
    ins: &[ValueId],
    outs: &[ValueId],
    scratch: &[(&'static str, ValueId)],
    body: impl FnOnce(&mut Module, &[Arg]) -> Result<Vec<Arg>>,
) -> Result<OpId> {
    let reads = ins.to_vec();
    dispatch(
        m,
        metadata,
        reads,
        outs,
        None,
        scratch,
        |m, metadata, tensors| {
            let given: Vec<Arg> = ins.iter().map(|own| tensors[own].clone()).collect();
            let made = body(m, &given)?;
            let made = made.into_iter().zip(outs);
            made.map(|(value, &out)| rounded(m, &mut metadata.dtypes, value, out))
                .collect()
        },
    )
}

/// Swaps the rows and columns of a tile, through a tile of PSUM.
fn swap(
    m: &mut Module,
    metadata: &mut Metadata,
    from: ValueId,
    into: ValueId,
    psum: ValueId,
) -> Result<()> {
    let typ = m[into].typ.as_tensor();
    run(
        m,
        metadata,
        &[from],
        &[into],
        &[("swapped", psum)],
        |m, given| {
            let args = vec![given[0].clone(), ints(&[1, 0])];
            let own = create(m, ops::PERMUTE, args, IndexMap::new(), typ, "turned")?;
            Ok(vec![Arg::Value(own)])
        },
    )?;
    Ok(())
}

/// `one * factor + other`, with a factor for each row.
fn scale_and_add(
    m: &mut Module,
    metadata: &mut Metadata,
    given: [ValueId; 3],
    into: ValueId,
) -> Result<()> {
    let sizes = m.shape(into).to_vec();
    run(m, metadata, &given, &[into], &[], |m, given| {
        Ok(vec![float32(
            m,
            targets().scale_add,
            given.to_vec(),
            &sizes,
        )?])
    })?;
    Ok(())
}

fn multiply(m: &mut Module, given: &[Arg], sizes: [i64; 2]) -> Result<Arg> {
    float32(m, targets().matmul, given.to_vec(), &sizes)
}

const FLOAT32: &str = "float32";
const GPSIMD: &str = "gpsimd";
/// What is loaded for each head or query tile, in the order of their tiles.
const OPERANDS: [&str; 3] = ["query", "key", "value"];

fn typed(sizes: &[i64], dtype: &str) -> Type {
    Type::Tensor {
        shape: sizes.to_vec(),
        dtype: Dtype(dtype.into()),
    }
}

/// An op that gives a tensor of float32.
fn float32(m: &mut Module, target: Target, args: Vec<Arg>, sizes: &[i64]) -> Result<Arg> {
    let typ = typed(sizes, FLOAT32);
    let name = target.to_string();
    let name = name.split('.').nth(1).unwrap_or("made").to_string();
    Ok(Arg::Value(create(
        m,
        target,
        args,
        IndexMap::new(),
        typ,
        &name,
    )?))
}

/// An op that gives two tensors.
fn both(m: &mut Module, target: Target, args: Vec<Arg>, types: Vec<Type>) -> Result<Vec<Arg>> {
    let made = m.create_node(target, args, IndexMap::new(), vec![], types, "both")?;
    Ok(m[made]
        .results
        .iter()
        .map(|&value| Arg::Value(value))
        .collect())
}
