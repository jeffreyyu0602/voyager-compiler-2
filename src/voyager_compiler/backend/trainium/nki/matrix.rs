//! A GEMM or a dense conv and what rides it, slice by slice: 128 rows of its result by the columns of a bank
//! of PSUM (`nki.md`, "Instructions, for each 128 rows").
use super::access::{split_alike, Access, Dim, Sum, Tile};
use super::compute::{all, Call, Given, Text};
use super::kernel::Kernel;
use super::tensor::{matmul, part};
use crate::backend::trainium::dialect::{PARTITIONS, PSUM};
use crate::backend::trainium::instructions::BETWEEN;
use crate::codegen::ir::folds::Taps;
use crate::codegen::ir::module::{fail, OpId, Operation, Result, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use crate::codegen::plan::ceil;
use std::collections::{HashMap, HashSet};

/// What a dispatch holds.
pub struct Body<'a> {
    /// The ops that compute, the matrix op first; and the window, if that is a conv.
    pub computed: Vec<&'a Operation>,
    pub taps: Option<Taps>,
    /// By argument, the buffer.
    pub lies: HashMap<ValueId, ValueId>,
    /// What goes into each buffer that it writes.
    pub given: Vec<(ValueId, ValueId)>,
    pub own: HashMap<&'a str, ValueId>,
    /// Whether ScalarE takes the sums out of PSUM.
    pub leaves_by_scalar: bool,
}

/// The rows of a GEMM's result and its columns, and those of a slice.
struct Shape {
    rows: i64,
    columns: i64,
    width: i64,
    is_turned: bool,
}

impl Shape {
    /// The columns of what rides, with so many elements: it has a part of the features, or
    /// repeats them.
    fn columns_of(&self, elements: i64) -> i64 {
        match self.is_turned {
            true => self.columns,
            false => elements / self.rows,
        }
    }
}

/// One slice: its block of 128 rows, how many of them there are, and its columns.
#[derive(Clone, Copy)]
struct Slice {
    nth: i64,
    block: i64,
    rows: i64,
    first: i64,
    count: i64,
}

/// Which of the value's blocks of 128 rows the slice has, and which columns, from one on; and
/// the tile that has them alone, None if they are in the one that the dispatch writes.
struct Held {
    block: i64,
    first: i64,
    count: i64,
    tile: Option<Tile>,
}

/// The GEMM's operands, as TensorE takes them.
struct Factors {
    stationary: Access,
    moving: Access,
    bias: Option<Access>,
    /// Whether it takes two times 128 of the reduction at once.
    has_pairs: bool,
    is_turned: bool,
    /// The reduction, and the rows of the result, of one matrix.
    reduction: i64,
    rows: i64,
    /// Of a conv.
    window: Option<Window>,
}

/// The window of a conv, over an image whose rows have so many elements.
struct Window {
    taps: Taps,
    image_row: i64,
    /// Of the result.
    row: i64,
    features: i64,
}

impl Window {
    /// By tap: where its weights start in a row of theirs, and its elements in the image.
    fn taps(&self) -> Vec<(i64, i64)> {
        let Taps { size, dilation, .. } = self.taps;
        let all = (0..size[0]).flat_map(|down| (0..size[1]).map(move |right| (down, right)));
        let place = |(down, right): (i64, i64)| {
            let element = down * dilation[0] * self.image_row + right * dilation[1];
            ((down * size[1] + right) * self.features, element)
        };
        all.map(place).collect()
    }

    /// The elements of the image under one tap for the positions of a slice, which are whole
    /// rows of the result; and the first one.
    fn under(&self, slice: &Slice) -> ([Dim; 2], i64) {
        let [down, right] = self.taps.stride;
        if slice.count < self.row {
            // A part of the only row.
            return ([(1, 0), (slice.count, right)], slice.first * right);
        }
        let rows = (slice.count / self.row, down * self.image_row);
        ([rows, (self.row, right)], slice.first / self.row * rows.1)
    }
}

/// What an op that rides reads.
enum Source {
    Number(f64),
    /// A tile, and its place among the op's `lies`.
    Tile(usize),
    /// What an op ahead of it gives, or the GEMM.
    Made(usize, ValueId),
}

/// An op that rides.
struct Riding<'a> {
    call: Call<'a>,
    /// Its result, then what it reads.
    lies: Vec<Access>,
    reads: Vec<Source>,
    /// The buffer that its result goes to, if one does.
    out: Option<ValueId>,
}

impl Kernel<'_> {
    pub fn matrix(&mut self, body: &Body<'_>) -> Result<()> {
        let is_psum = |value: ValueId| self.module[value].typ.space() == Some(PSUM);
        let (gemm, mut behind) = match body.computed.split_first() {
            Some((gemm, behind)) => (*gemm, behind),
            None => return fail("a matrix op that is not there"),
        };
        let mut summed = gemm.results[0];
        let mut before = None;
        if let Some((add, others)) = behind.split_first() {
            let mut read = add.all_input_values().into_iter();
            let sums =
                read.find_map(|own| body.lies.get(&own).copied().filter(|&own| is_psum(own)));
            if add.target == ops::ADD && sums.is_some() {
                (before, behind, summed) = (sums, others, add.results[0]);
            }
        }
        let after = body
            .given
            .iter()
            .find(|own| is_psum(own.1))
            .map(|own| own.1);
        let sums = match before.or(after) {
            Some(buffer) => Some(self.tile(&self.place(buffer)?)?),
            None => None,
        };
        let sizes = self.module.shape(gemm.results[0]).to_vec();
        let is_conv = body.taps.is_some();
        let along = if is_conv { 2 } else { 1 };
        if sizes.len() <= along {
            return fail("a matrix op of no rows");
        }
        let (ahead, inside) = sizes.split_at(sizes.len() - along);
        let width = match &sums {
            Some(tile) => tile.pitch,
            None => self.own_tile(body.own["sums"], 0)?.row,
        };
        let shape = Shape {
            rows: ahead.iter().product(),
            columns: inside.iter().product(),
            width,
            is_turned: is_conv || gemm.arg(ops::TRANSPOSE_OUTPUT)?,
        };
        let factors = self.factors(gemm, body, &shape)?;
        let riding = behind.iter().map(|op| self.riding(op, body, &shape));
        let riding: Vec<Riding<'_>> = riding.collect::<Result<_>>()?;
        let mut nth = 0;
        let mut held = HashMap::new();
        for block in 0..ceil(shape.rows, PARTITIONS) {
            for first in (0..shape.columns).step_by(shape.width as usize) {
                let slice = Slice {
                    nth,
                    block,
                    rows: (shape.rows - block * PARTITIONS).min(PARTITIONS),
                    first,
                    count: (shape.columns - first).min(shape.width),
                };
                nth += 1;
                let bank = match &sums {
                    Some(tile) => self.bank_of(tile, slice.nth),
                    None => self.own_tile(body.own["sums"], slice.nth)?,
                };
                self.multiply(&factors, &slice, &bank, before.is_some(), body)?;
                if after.is_none() {
                    self.leave_psum(&riding, summed, &slice, bank, body, &shape, &mut held)?;
                }
            }
        }
        Ok(())
    }

    fn factors(&self, gemm: &Operation, body: &Body<'_>, shape: &Shape) -> Result<Factors> {
        let named = gemm.named_values();
        let value_of = |name| named.iter().find(|own| own.0 == name).map(|own| own.1);
        let taps = body.taps;
        let along = |name| match (name, &taps) {
            // The weight of a conv: `[in, height, width, out]`; its image: `[1, in, ..]`.
            ("weight", Some(_)) => 3,
            ("input", Some(_)) => 2,
            _ => 1,
        };
        let factor = |name| -> Result<(Access, bool)> {
            let value = value_of(name);
            let Some(value) = value else {
                return fail("a matrix op without a factor");
            };
            let sizes = self.module.shape(value);
            let buffer = match body.lies.get(&self.uncast(value)) {
                Some(&buffer) => buffer,
                None => return fail("a factor that the dispatch computes"),
            };
            let columns = sizes[sizes.len() - along(name).min(sizes.len())..]
                .iter()
                .product();
            let is_fp8 = self.dtype_of(buffer)? == "nl.float8_e4m3";
            Ok((self.access(buffer, sizes, columns, 1)?, is_fp8))
        };
        let ((input, one), (weight, other)) = (factor("input")?, factor("weight")?);
        let bias = match value_of("bias") {
            None => None,
            Some(_) => Some(factor("bias")?.0),
        };
        // The last dim of those that count the rows.
        let rows_of = |value: ValueId, along: usize| {
            let sizes = self.module.shape(value);
            sizes[..sizes.len() - along].last().copied().unwrap_or(1)
        };
        let reduction = value_of("weight").map_or(1, |own| rows_of(own, along("weight")));
        let result = gemm.results[0];
        let rows = rows_of(result, along("input"));
        let window = match (taps, value_of("input")) {
            (Some(taps), Some(image)) => {
                let last = |value| self.module.shape(value).last().copied().unwrap_or(1);
                if taps.padding != [0; 2] {
                    return fail("a conv whose load has not padded the image");
                }
                Some(Window {
                    taps,
                    image_row: last(image),
                    row: last(result),
                    features: rows,
                })
            }
            _ => None,
        };
        if rows < shape.rows && (rows % PARTITIONS, reduction % PARTITIONS) != (0, 0) {
            return fail("matrices of no whole 128 rows in one tile");
        }
        let (stationary, moving) = match shape.is_turned {
            true => (weight, input),
            false => (input, weight),
        };
        Ok(Factors {
            stationary,
            moving,
            bias,
            has_pairs: one && other,
            is_turned: shape.is_turned,
            reduction,
            rows,
            window,
        })
    }

    /// The matmuls of a slice: one for each 128 of the reduction, or for two of these, and one
    /// for the bias.
    fn multiply(
        &mut self,
        own: &Factors,
        slice: &Slice,
        bank: &Tile,
        has_sums: bool,
        body: &Body<'_>,
    ) -> Result<()> {
        let into = part(bank, slice.rows, &[(1, slice.count)], 0);
        let mut done = i64::from(has_sums);
        // One of several matrices has its rows behind those of the ones ahead.
        let row = slice.block * PARTITIONS;
        let matrix = row / own.rows;
        let rows = (row % own.rows, slice.rows);
        let columns = (slice.first, slice.count);
        let of_matrix = |factor: &Access| match factor.count() > own.reduction {
            true => matrix * ceil(own.reduction, PARTITIONS),
            false => 0,
        };
        let ahead = [&own.stationary, &own.moving].map(of_matrix);
        let taps = own.window.as_ref().map_or(vec![(0, 0)], Window::taps);
        for (weights, element) in taps {
            let mut block = 0;
            while block * PARTITIONS < own.reduction {
                let is_pair = own.has_pairs && (block + 2) * PARTITIONS <= own.reduction;
                let rows = (weights + rows.0, rows.1);
                let stationary = own.stationary.factor(ahead[0] + block, is_pair, rows)?;
                let moving = match &own.window {
                    Some(window) => {
                        let (dims, first) = window.under(slice);
                        own.moving.tapped(block, is_pair, dims, first + element)?
                    }
                    None => own.moving.factor(ahead[1] + block, is_pair, columns)?,
                };
                let mut line = matmul(&into, &stationary, &moving, done);
                if is_pair {
                    line.pop();
                    line += ", perf_mode=nisa.matmul_perf_mode.double_row)";
                }
                self.line(line);
                block += 1 + i64::from(is_pair);
                done += 1;
            }
        }
        if let Some(bias) = &own.bias {
            let ones = self.own_tile(body.own["ones"], 0)?;
            let ones = |count| part(&ones, 1, &[(1, count)], 0);
            let (stationary, moving) = match own.is_turned {
                true => (bias.factor(0, false, rows)?, ones(slice.count)),
                false => (ones(slice.rows), bias.factor(0, false, columns)?),
            };
            self.line(matmul(&into, &stationary, &moving, done));
        }
        Ok(())
    }

    /// A depthwise conv: for each 128 channels and tap a matmul by a diagonal matrix of the
    /// weights.
    pub fn depthwise(
        &mut self,
        id: OpId,
        out: ValueId,
        lies: &HashMap<ValueId, ValueId>,
        own: HashMap<&str, ValueId>,
    ) -> Result<()> {
        let module = self.module;
        let op = &module[id];
        let values = op.all_input_values();
        let shapes: Vec<_> = values.iter().map(|&value| module.shape(value)).collect();
        // The images of a batch lie one below another, and each reads the same weights.
        let access = |nth: usize| -> Result<Access> {
            let own = match nth {
                0 => shapes[0].to_vec(),
                _ => [&shapes[0][..1], shapes[nth]].concat(),
            };
            let columns = own[2..].iter().product();
            self.access(lies[&self.uncast(values[nth])], &own, columns, 1)
        };
        let (image, weights) = (access(0)?, access(1)?);
        let sizes = module.shape(op.results[0]);
        let (channels, positions) = (sizes[0] * sizes[1], sizes[2..].iter().product::<i64>());
        let into = self.access(out, sizes, positions, 1)?;
        let window = Window {
            taps: match module.taps(id)? {
                Some(taps) => taps,
                None => taps_along(op, shapes[1][2])?,
            },
            image_row: shapes[0][shapes[0].len() - 1],
            row: sizes[sizes.len() - 1],
            features: PARTITIONS,
        };
        if window.taps.padding != [0; 2] {
            return fail("a conv whose load has not padded the image");
        }
        let bias = values.get(2).map(|_| access(2)).transpose()?;
        let bias = match (bias, own.get("value_2")) {
            (Some(bias), Some(&tile)) => Some(self.take_values(&bias, tile, "tensor_copy")?),
            (Some(bias), None) => {
                let texts = (0..ceil(channels, PARTITIONS)).map(|nth| bias.text(nth, None));
                Some(texts.collect::<Result<Vec<_>>>()?)
            }
            (None, _) => None,
        };
        let (matrices, diagonal) = (
            self.own_tile(own["matrices"], 0)?,
            self.own_tile(own["diagonal"], 0)?,
        );
        let width = self.own_tile(own["sums"], 0)?.row;
        let taps = window.taps();
        let count = taps.len() as i64;
        let mut turn = 0;
        for block in 0..ceil(channels, PARTITIONS) {
            let rows = (channels - block * PARTITIONS).min(PARTITIONS);
            let into_all = part(&matrices, rows, &[(PARTITIONS, count), (1, PARTITIONS)], 0);
            let ones = part(&diagonal, rows, &[(0, count), (1, PARTITIONS)], 0);
            let weights = weights.pattern(block, &[(count, 1), (PARTITIONS, 0)], 0)?;
            self.line(format!(
                "nisa.tensor_tensor(dst={into_all}, data1={ones}, data2={weights}, op=nl.multiply)"
            ));
            for first in (0..positions).step_by(width as usize) {
                let slice = Slice {
                    nth: turn,
                    block,
                    rows,
                    first,
                    count: (positions - first).min(width),
                };
                let bank = self.own_tile(own["sums"], turn)?;
                turn += 1;
                let sums = part(&bank, rows, &[(1, slice.count)], 0);
                let (dims, start) = window.under(&slice);
                for (nth, &(place, element)) in taps.iter().enumerate() {
                    let matrix = part(&matrices, rows, &[(1, rows)], place);
                    let moving = image.tapped(block, false, dims, start + element)?;
                    self.line(matmul(&sums, &matrix, &moving, nth as i64));
                }
                let into = into.text(block, Some((first, slice.count)))?;
                self.line(match &bias {
                    None => format!("nisa.tensor_copy(dst={into}, src={sums})"),
                    Some(bias) => format!(
                        "nisa.tensor_scalar(dst={into}, data={sums}, op0=nl.add, operand0={}, \
                         engine=nisa.vector_engine)",
                        bias[block as usize]
                    ),
                });
            }
        }
        Ok(())
    }

    /// The place of a slice in PSUM, of sums that stay over the rounds.
    fn bank_of(&self, sums: &Tile, nth: i64) -> Tile {
        let slices = blocks_of(sums) * ceil(sums.row, sums.pitch);
        let in_one = self.hardware.slices_in_bank(slices, sums.pitch);
        Tile {
            name: match ceil(slices, in_one) {
                1 => sums.name.clone(),
                _ => format!("{}[{}]", sums.name, nth / in_one),
            },
            rows: PARTITIONS,
            row: sums.pitch,
            pitch: in_one * sums.pitch,
            first: nth % in_one * sums.pitch,
            ..sums.clone()
        }
    }

    /// An op that rides, with its operands on the whole tile.
    fn riding<'b>(&self, op: &'b Operation, body: &Body<'b>, shape: &Shape) -> Result<Riding<'b>> {
        let result = op.results[0];
        let sizes = self.module.shape(result).to_vec();
        let elements: i64 = sizes.iter().product();
        let columns = shape.columns_of(elements);
        let rows = elements / columns;
        let own = body.given.iter();
        let own = own.filter(|(value, _)| self.unviewed(*value) == result);
        // It goes straight to a tile that alone takes all of it. Else each gets a copy (`give`).
        let out = match own.collect::<Vec<_>>()[..] {
            [&(value, out)] => {
                let taken: i64 = self.module.shape(value).iter().product();
                (taken == elements).then_some(out)
            }
            _ => None,
        };
        let into = match out {
            Some(out) => {
                let sizes = self.module.shape(out);
                self.access(out, sizes, columns, 1)?
            }
            None => lies_in(rows, columns, &dense(&sizes), &sizes, 0, columns)?,
        };
        let (mut lies, mut reads) = (vec![into.clone()], vec![]);
        for (_, value) in op.named_values() {
            if op.is_table(value) {
                continue;
            }
            if let Some(&buffer) = body.lies.get(&self.uncast(value)) {
                reads.push(match self.constant(buffer)? {
                    Some(number) => Source::Number(number),
                    None => Source::Tile(lies.len()),
                });
                if let Some(Source::Tile(_)) = reads.last() {
                    lies.push(self.access(buffer, &sizes, columns, 1)?);
                }
                continue;
            }
            let (from, offset, dims) = self.moved(value)?;
            let whole: i64 = self.module.shape(from).iter().product();
            reads.push(Source::Made(lies.len(), from));
            let row = shape.columns_of(whole);
            lies.push(lies_in(whole / row, row, &dims, &sizes, offset, columns)?);
        }
        split_alike(&mut lies)?;
        let given: Vec<Given> = vec![];
        let own = body.own.clone();
        let call = Call {
            op,
            into,
            given,
            own,
        };
        Ok(Riding {
            call,
            lies,
            reads,
            out,
        })
    }

    /// The op or argument whose result a value is, behind casts and views.
    fn unviewed(&self, value: ValueId) -> ValueId {
        self.moved(value).map_or(value, |own| own.0)
    }

    /// The value that views inside of the dispatch are of; the first of its elements that they
    /// have, and their dims.
    fn moved(&self, value: ValueId) -> Result<(ValueId, i64, Vec<Dim>)> {
        let module = self.module;
        let mut path = vec![];
        let mut from = value;
        while let Some(op) = module.maker(from) {
            let is_cast = module[op].target == ops::CAST;
            let what = module.move_of(&module[op])?;
            if what.is_none() && !is_cast {
                break;
            }
            path.extend(what.map(|what| (what, module[op].results[0])));
            from = module[op].all_input_values()[0];
        }
        let mut offset = 0;
        let mut dims = dense(module.shape(from));
        for (what, result) in path.into_iter().rev() {
            let sizes = module.shape(result);
            dims = match what {
                Move::View => regrouped(&dims, sizes)?,
                Move::Slice { dim, start, step } => {
                    offset += start * dims[dim].1;
                    dims[dim] = (sizes[dim], dims[dim].1 * step);
                    dims
                }
                Move::Expand => {
                    let lead = sizes.len() - dims.len();
                    let dims = vec![(1, 0); lead].into_iter().chain(dims).zip(sizes);
                    let seen = |((count, step), &size): (Dim, &i64)| match count == size {
                        true => (count, step),
                        false => (size, 0),
                    };
                    dims.map(seen).collect()
                }
                _ => return fail("what rides reads its slice moved"),
            };
        }
        Ok((from, offset, dims))
    }

    /// Copies what the tiles of the dispatch take of a value, a part of it or all, out of the
    /// one that holds a slice of it. Gives whether any does.
    fn give(
        &mut self,
        value: ValueId,
        tile: &Tile,
        slice: &Slice,
        body: &Body<'_>,
        shape: &Shape,
        engine: Option<&'static str>,
    ) -> Result<bool> {
        let whole: i64 = self.module.shape(value).iter().product();
        let row = shape.columns_of(whole);
        let mut is_written = false;
        for &(given, out) in &body.given {
            let (from, offset, dims) = self.moved(given)?;
            if from != value {
                continue;
            }
            let sizes = self.module.shape(out);
            let columns = shape.columns_of(sizes.iter().product());
            let from = lies_in(whole / row, row, &dims, sizes, offset, columns)?;
            let mut both = [self.access(out, sizes, columns, 1)?, from];
            split_alike(&mut both)?;
            let [into, from] = both;
            let Some(part) = from.columns_from(slice.first, slice.count)? else {
                continue;
            };
            let Some((block, rows)) = from.rows_from(slice.block)? else {
                continue;
            };
            let from = from.in_slice(tile, rows, slice.first, part)?;
            let into = into.text(block, Some(part))?;
            self.on_engine(engine, |own| {
                let engine = own.engine_text();
                own.line(format!("nisa.tensor_copy(dst={into}, src={from}{engine})"));
                Ok(())
            })?;
            is_written = true;
        }
        Ok(is_written)
    }

    /// Has the ops that ride run on a slice, or copies it. `held`: what the slice before has
    /// left between ops; an op can read a part from each of the two.
    #[allow(clippy::too_many_arguments)]
    fn leave_psum(
        &mut self,
        riding: &[Riding<'_>],
        summed: ValueId,
        slice: &Slice,
        bank: Tile,
        body: &Body<'_>,
        shape: &Shape,
        held: &mut HashMap<ValueId, Held>,
    ) -> Result<()> {
        let leaving = body.leaves_by_scalar.then_some("scalar");
        let is_written = self.give(summed, &bank, slice, body, shape, leaving)?;
        let own = Held {
            block: slice.block,
            first: slice.first,
            count: slice.count,
            // An instruction reads one operand from PSUM: from its tile it can read two.
            tile: (!is_written).then_some(bank),
        };
        held.insert(summed, own);
        let mut made = HashSet::from([summed]);
        // The value that each of the tiles between two ops has.
        let names = BETWEEN.iter().filter(|name| body.own.contains_key(**name));
        let mut between: Vec<(&str, Option<ValueId>)> = names.map(|name| (*name, None)).collect();
        for (at, own) in riding.iter().enumerate() {
            let mut part = None;
            // A value that an earlier slice has written to its tile says nothing of this one.
            let is_here = |read: &Source| match read {
                Source::Made(_, from) => held.get(from).is_some_and(|own| own.tile.is_some()),
                _ => false,
            };
            let has_slice = own.reads.iter().any(is_here);
            let is_new = |read: &Source| match read {
                Source::Made(_, from) => made.contains(from),
                _ => false,
            };
            if !own.reads.iter().any(is_new) {
                continue;
            }
            let mut waits = false;
            for read in own.reads.iter().filter(|read| !has_slice || is_here(read)) {
                if let Source::Made(at, from) = read {
                    // Nothing of it in this slice, nothing to compute.
                    let lies = &own.lies[*at];
                    let found = held.get(from).map(|from| {
                        let columns = lies.columns_from(from.first, from.count)?;
                        Ok(columns.zip(lies.rows_from(from.block)?))
                    });
                    let found = found.transpose()?.flatten();
                    waits |= found.is_none() || part.is_some_and(|part| Some(part) != found);
                    part = part.or(found);
                }
            }
            // Else a slice to come has what it reads.
            let Some((part, (block, rows))) = part.filter(|_| !waits) else {
                continue;
            };
            let slice = &Slice {
                block,
                rows,
                ..*slice
            };
            let result = own.call.op.results[0];
            let (into, tile) = match own.out {
                Some(_) => (own.lies[0].text(slice.block, Some(part))?, None),
                None => {
                    let is_read = |value: &ValueId| {
                        let mut behind = riding[at + 1..].iter().flat_map(|own| &own.reads);
                        behind.any(|read| matches!(read, Source::Made(_, from) if from == value))
                    };
                    // The one written longest ago, unless an op behind this one reads it.
                    let free = between
                        .iter()
                        .position(|own| !own.1.is_some_and(|own| is_read(&own)));
                    let Some(free) = free else {
                        return fail("more values between ops that ride than tiles");
                    };
                    let (name, _) = between.remove(free);
                    between.push((name, Some(result)));
                    let Some(&tile) = body.own.get(name) else {
                        return fail("a value between two ops that ride without a tile");
                    };
                    let tile = self.own_tile(tile, slice.nth)?;
                    let into = own.lies[0].in_slice(&tile, slice.rows, part.0, part)?;
                    (into, Some(tile))
                }
            };
            let given = self.operands(own, slice, part, held, body)?;
            let is_leaving = |read: &Source| match read {
                Source::Made(_, from) => *from == summed,
                _ => false,
            };
            let engine = leaving.filter(|_| own.reads.iter().any(is_leaving));
            self.on_engine(engine, |kernel| {
                kernel.elementwise(&own.call, slice.block, part.1, &into, &given)
            })?;
            let (first, count) = part;
            if let Some(tile) = &tile {
                let slice = &Slice {
                    first,
                    count,
                    ..*slice
                };
                self.give(result, tile, slice, body, shape, None)?;
            }
            let own = Held {
                block,
                first,
                count,
                tile,
            };
            held.insert(result, own);
            made.insert(result);
        }
        Ok(())
    }

    /// What an op that rides reads for a slice.
    fn operands(
        &mut self,
        own: &Riding<'_>,
        slice: &Slice,
        part: (i64, i64),
        held: &HashMap<ValueId, Held>,
        body: &Body<'_>,
    ) -> Result<Vec<Text>> {
        let mut given = vec![];
        for (place, read) in own.reads.iter().enumerate() {
            given.push(match read {
                Source::Number(number) => Text::Number(*number),
                &Source::Tile(at) => {
                    let lies = &own.lies[at];
                    match lies.is_value() && all(&own.lies[0]) > 1 {
                        true => self.value_of(own, lies, slice, place)?,
                        false => Text::Tile(lies.text(slice.block, Some(part))?),
                    }
                }
                Source::Made(at, from) => {
                    let lies = &own.lies[*at];
                    Text::Tile(match held.get(from) {
                        Some(Held {
                            tile: Some(tile),
                            first,
                            ..
                        }) => lies.in_slice(tile, slice.rows, *first, part)?,
                        _ => {
                            let written = self.as_written(body, *from)?;
                            lies.as_written(written, lies.block_at(slice.block), slice.rows, part)?
                        }
                    })
                }
            });
        }
        Ok(given)
    }

    /// A value in the tile that it goes to.
    fn as_written(&self, body: &Body<'_>, value: ValueId) -> Result<Access> {
        let mut given = body.given.iter();
        let Some(&(_, out)) = given.find(|own| self.unviewed(own.0) == value) else {
            return fail("a value that is in no tile");
        };
        let sizes = self.module.shape(out);
        self.access(out, sizes, self.columns(out)?, 1)
    }

    /// One value for each row of a slice: in float32, and of a divisor the reciprocal.
    fn value_of(
        &mut self,
        own: &Riding<'_>,
        lies: &Access,
        slice: &Slice,
        place: usize,
    ) -> Result<Text> {
        let from = lies.text(slice.block, None)?;
        let is_divisor = own.call.op.target == ops::DIV && place == 1;
        let name = match is_divisor {
            true => "reciprocal".to_string(),
            false => format!("value_{place}"),
        };
        let Some(&tile) = own.call.own.get(&*name) else {
            return Ok(Text::Value(from));
        };
        let tile = self.own_tile(tile, slice.nth)?;
        let into = part(&tile, slice.rows, &[(1, 1)], 0);
        self.line(match is_divisor {
            true => format!("nisa.reciprocal(dst={into}, data={from})"),
            false => format!("nisa.tensor_copy(dst={into}, src={from})"),
        });
        Ok(Text::Value(into))
    }
}

/// The window of a 1-D conv, with so many taps.
fn taps_along(op: &Operation, count: i64) -> Result<Taps> {
    let one = |name: &str| -> Result<i64> {
        let own: Vec<i64> = op.arg(name)?;
        Ok(own.first().copied().unwrap_or(1))
    };
    Ok(Taps {
        size: [1, count],
        stride: [1, one("stride")?],
        padding: [0, one("padding")?],
        dilation: [1, one("dilation")?],
    })
}

fn blocks_of(tile: &Tile) -> i64 {
    ceil(tile.rows, PARTITIONS)
}

/// How an op sees, in these `sizes` and with so many `columns`, a value of so many rows whose
/// elements lie one behind the other: its `dims`, from an element on.
fn lies_in(
    rows: i64,
    row: i64,
    dims: &[Dim],
    sizes: &[i64],
    offset: i64,
    columns: i64,
) -> Result<Access> {
    let tile = Tile {
        name: String::new(),
        rows,
        row,
        copies: 1,
        pitch: row,
        first: 0,
    };
    Access::new(tile, Sum::from(offset), dims, sizes, columns, 1)
}

/// The dims of a tensor whose elements lie one behind the other.
fn dense(sizes: &[i64]) -> Vec<Dim> {
    let mut step = 1;
    let mut dims: Vec<Dim> = vec![];
    for &size in sizes.iter().rev() {
        dims.push((size, step));
        step *= size;
    }
    dims.reverse();
    dims
}

/// The same elements in dims of other sizes.
pub fn regrouped(dims: &[Dim], sizes: &[i64]) -> Result<Vec<Dim>> {
    let mut left = super::access::joined(dims.to_vec());
    let mut seen = vec![];
    for &size in sizes.iter().rev() {
        let mut wanted = size;
        let mut own = None;
        while wanted > 1 {
            let Some((count, step)) = left.pop() else {
                return fail("a view of more elements than there are");
            };
            if own.is_some() || count % wanted != 0 {
                return fail("a view that joins dims which lie apart");
            }
            own = Some(step);
            if count > wanted {
                left.push((count / wanted, step * wanted));
            }
            wanted = 1;
        }
        seen.push((size, own.unwrap_or(0)));
    }
    seen.reverse();
    Ok(seen)
}
