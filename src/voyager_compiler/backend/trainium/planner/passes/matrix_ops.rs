//! The passes of a matrix op: one, or a round for each step of its reduction; and what rides
//! them (`planner/README.md`, section 3).
use super::{count_rows, Given, Walk, APART};
use crate::backend::trainium::instructions::{self, feature_block, slice_columns};
use crate::backend::trainium::planner::layouts::{Reading, Run};
use crate::backend::trainium::planner::units::is_turned;
use crate::codegen::axes::Span;
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::ir::ops;
use crate::codegen::plan::{
    self, BufferId, Dtype, Few, Held, Layout, Loops, Placed, Read, TileOp, Write,
};
use crate::codegen::planning::draft::{Open, Spans};
use crate::codegen::planning::kernel::{From, MatrixOp, Operand, Step};
use crate::codegen::planning::moves::{part_of, strides};
use crate::codegen::planning::refusal::Refusal;
use std::collections::HashMap;

/// Where a part of a matrix op's result starts: each time that one is taken of the one before.
type Part = Vec<Vec<i64>>;

impl<'a> Walk<'a> {
    /// Computes a matrix op. If the loops cut its reduction, each step adds its part to the
    /// sums in PSUM, and what rides it runs on the last one.
    pub(super) fn matrix_op(
        &mut self,
        step: &'a Step,
        matrix_op: &MatrixOp,
    ) -> Result<(), Refusal> {
        let rounds = matrix_op.dims.last().map(|dim| self.draft.tiled.loops(dim));
        let rounds = rounds.unwrap_or_default();
        let count = self.draft.plan.count(rounds);
        let mut sums = None;
        if count > 1 {
            sums = Some(self.add_up(step, rounds, [0, 1], None)?);
        }
        if count > 2 {
            sums = Some(self.add_up(step, rounds, [1, count - 1], sums)?);
        }
        let mut open = self.round(step, sums)?;
        open.ready = open.ready.with(rounds);
        self.see_split(&mut open, step.results[0])?;
        self.ride(open, step, matrix_op)
    }

    /// Has a pass add the rounds from the first of `bounds` to the second to the sums so
    /// far. Gives where these lie.
    fn add_up(
        &mut self,
        step: &Step,
        loops: Loops,
        [first, end]: [i64; 2],
        sums: Option<BufferId>,
    ) -> Result<BufferId, Refusal> {
        let mut open = self.round(step, sums)?;
        let on = Span { loops, first, end };
        open.narrow(&Few::collect([on])?)?;
        let value = self.kernel.module[step.op].results[0];
        let dims = &self.kernel.dims[&value];
        open.follows = open.follows.with(self.draft.tiled.loops(&dims.concat()));
        let into = match sums {
            Some(sums) => sums,
            None => {
                let tile = Few::collect(dims.iter().map(|dim| self.draft.tiled.dim(dim)))?;
                let ready = open.ready.with(loops);
                let own = self
                    .draft
                    .add_buffer(value, tile, ready, Spans::default())?;
                let sums = &mut self.draft.plan.buffers[own];
                let sizes: Vec<i64> = tile.iter().map(|dim| dim.size).collect();
                sums.layout = Some(Layout::Sums {
                    along: if self.has_maps { 2 } else { 1 },
                    columns: slice_columns(self.kernel, &sizes, self.hardware)?,
                });
                sums.stored_as = Dtype::new("float32", 32).unwrap_or_default();
                own
            }
        };
        let (what, part) = (open.last, None);
        let writes = &mut self.draft.plan.passes[open.pass].writes;
        writes.push(Write::new(what, into, part));
        self.draft.end(&open)?;
        Ok(into)
    }

    /// Opens the pass of a round, which adds its part to the `sums` so far. Only the first
    /// one, which has none, adds the bias.
    fn round(&mut self, step: &Step, sums: Option<BufferId>) -> Result<Open, Refusal> {
        let op = &self.kernel.module[step.op];
        let mut open = self.draft.open_pass(op.results[0]);
        let mut operands = Few::default();
        for (operand, (name, _)) in step.operands.iter().zip(op.named_values()) {
            operands.push(match (name, sums) {
                ("bias", Some(_)) => plan::Operand::None,
                _ => self.read_factor(&mut open, step.op, operand, name)?,
            })?;
        }
        let (what, sizes) = (self.on_tile(step)?, self.sizes_of(op.results[0]));
        self.draft
            .push(&mut open, what, operands, &sizes, Placed::None)?;
        if let Some(sums) = sums {
            let pass = &mut self.draft.plan.passes[open.pass];
            let held = Held::Tile(sums, None);
            pass.reads.push(Read::own(held));
            let sum = plan::Operand::Read(pass.reads.len() as u8 - 1);
            let operands = Few::collect([open.last, sum])?;
            self.draft
                .push(&mut open, TileOp::Add, operands, &sizes, Placed::None)?;
        }
        Ok(open)
    }

    /// Reads an operand of a matrix op, whose dims stand as TensorE reads them: what is
    /// summed over is on the partitions, and a bias on the first one.
    fn read_factor(
        &mut self,
        open: &mut Open,
        reader: OpId,
        operand: &Operand,
        name: &str,
    ) -> Result<plan::Operand, Refusal> {
        let row = |sizes: &[i64]| match sizes {
            // Of an image the rows and columns, of the weight of a conv all but the input
            // channels.
            [_, _, map @ ..] if self.has_maps && name == "input" => map.iter().product(),
            [_, taps @ ..] if self.has_maps && name == "weight" => taps.iter().product(),
            _ => sizes.last().copied().unwrap_or(1),
        };
        let From::Load(load) = operand.from else {
            let (sizes, nth) = (self.draft.sizes(&operand.dims), self.readings.reads.len());
            let read = self.read(open, reader, operand, &sizes, row(&sizes))?;
            if self.has_maps && self.readings.reads[nth].is_apart() {
                return Err(Refusal::unbuilt(APART));
            }
            return Ok(read);
        };
        let buffer = self.draft.load(load)?;
        let (tile, own) = (self.tile_sizes(buffer), self.draft.sizes(&operand.dims));
        // A tile can have the elements in other dims, for another reader; one that is padded
        // or that windows reach has more.
        let is_alike = own.iter().product::<i64>() == tile.iter().product::<i64>();
        let sizes = if is_alike { own } else { tile };
        let row = row(&sizes);
        if name != "bias" && !self.has_maps {
            self.stage(load, buffer, row)?;
        }
        let reading = Reading::in_place(open.pass, buffer, &sizes, row);
        self.readings.reads.push(reading);
        let held = self.draft.held(buffer);
        self.draft.read(open, operand, held)
    }

    /// Has the pointwise ops behind a matrix op run on each slice as it leaves PSUM, and ends
    /// the pass. What not only these read goes to a tile.
    fn ride(
        &mut self,
        mut open: Open,
        step: &'a Step,
        matrix_op: &MatrixOp,
    ) -> Result<(), Refusal> {
        let kernel = self.kernel;
        let value = step.results[0];
        let sizes = self.sizes_of(value);
        let is_turned = matrix_op.window.is_some() || is_turned(kernel, matrix_op.op);
        let columns = self.last_dims(&sizes);
        let rows = count_rows(&sizes, columns);
        let row_of = |walk: &Self, value: ValueId| match is_turned {
            true => columns,
            false => walk.sizes_of(value).iter().product::<i64>() / rows,
        };
        let mut made = HashMap::from([(value, open.last)]);
        let mut parts = HashMap::from([(value, vec![])]);
        for own in &kernel.steps {
            if own.op == step.op {
                continue;
            }
            let Some(part) = self.rides(own, &parts, matrix_op, is_turned, row_of)? else {
                continue;
            };
            parts.insert(own.results[0], part);
            let sizes = self.sizes_of(own.results[0]);
            let row = row_of(self, own.results[0]);
            let mut operands = Few::default();
            for operand in &own.operands {
                let riding = operand.from.made().and_then(|value| made.get(&value));
                operands.push(match riding {
                    Some(&what) => self.take_part(&mut open, operand, what)?,
                    None => self.read(&mut open, own.op, operand, &sizes, row)?,
                })?;
            }
            let what = TileOp::Op(own.op);
            self.draft
                .push(&mut open, what, operands, &sizes, Placed::None)?;
            self.see_split(&mut open, own.results[0])?;
            made.insert(own.results[0], open.last);
            self.done.insert(own.op);
        }
        let is_left = |value: &ValueId| {
            let is_it = |operand: &Operand| operand.from == From::Made(*value);
            let mut others = kernel
                .steps
                .iter()
                .filter(|own| !self.done.contains(&own.op));
            others.any(|own| own.operands.iter().any(is_it)) || kernel.results.iter().any(is_it)
        };
        let values = kernel.steps.iter().flat_map(|own| &own.results);
        let given = values.filter(|value| is_left(value));
        let given: Vec<Given> = given
            .filter_map(|value| Some((*value, *made.get(value)?)))
            .collect();
        // An instruction writes what it computes to one tile; a copy of the sums is one each.
        let sources: Vec<ValueId> = given.iter().map(|(value, _)| self.uncast(*value)).collect();
        let is_twice =
            |(nth, own): (usize, &ValueId)| *own != value && sources[..nth].contains(own);
        if sources.iter().enumerate().any(is_twice) {
            return Err(Refusal::unbuilt("a value that leaves in two dtypes"));
        }
        self.close(&mut open, &given, row_of)
    }

    /// Whether an operand has something of each slice of a value that the pass has made, with
    /// so many elements in a `row`: it takes some of the features, but all rows of a GEMM and
    /// all positions of a conv.
    fn takes_features(&self, operand: &Operand, row: i64, is_turned: bool) -> bool {
        let (Some(taken), Some(value)) = (self.draft.taken(operand), operand.from.made()) else {
            return true;
        };
        let sizes = self.draft.sizes(self.kernel.tile_dims(value));
        let dims = taken.iter().zip(strides(&sizes));
        let mut others = dims.filter(|(_, step)| (*step < row) == is_turned);
        others.all(|(taken, _)| taken.is_whole)
    }

    /// What an operand takes of a value that the pass has made, as its op reads it.
    fn take_part(
        &mut self,
        open: &mut Open,
        operand: &Operand,
        what: plan::Operand,
    ) -> Result<plan::Operand, Refusal> {
        open.last = what;
        if let (Some(taken), Some(value)) = (self.draft.taken(operand), operand.from.made()) {
            let sizes = self.draft.sizes(self.kernel.tile_dims(value));
            let part = part_of(&sizes, &taken)?;
            self.draft
                .push_one(open, TileOp::Part(part), &part.count, Placed::None)?;
        }
        self.draft.shape(open, operand)?;
        Ok(open.last)
    }

    fn is_result(&self, from: From) -> bool {
        self.kernel.results.iter().any(|own| own.from == from)
    }

    /// What a value is a cast of, or it itself.
    fn uncast(&self, mut value: ValueId) -> ValueId {
        let module = self.kernel.module;
        let mut maker = module.maker(value);
        while let Some(cast) = maker.filter(|&op| module[op].target == ops::CAST) {
            value = module[cast].all_input_values()[0];
            maker = module.maker(value);
        }
        value
    }

    /// Whether an op rides the pass of a matrix op that has made these values, each of a part of
    /// its result: if it is pointwise, all else that it reads lies in tiles, and each slice has
    /// all that it reads of the matrix op. Gives the part that it is of.
    fn rides(
        &self,
        step: &Step,
        made: &HashMap<ValueId, Part>,
        matrix_op: &MatrixOp,
        is_turned: bool,
        row_of: impl Fn(&Self, ValueId) -> i64,
    ) -> Result<Option<Part>, Refusal> {
        let target = self.kernel.module[step.op].target;
        // A select writes only the dtype that it reads, and PSUM has float32.
        if !instructions::is_pointwise(target) || instructions::SELECTS.contains(&target) {
            return Ok(None);
        }
        // An instruction reads one operand from PSUM. What is stored lies in a tile too.
        let sums = self.kernel.module[matrix_op.op].results[0];
        let is_sums = |own: &&Operand| own.from.made().map(|own| self.uncast(own)) == Some(sums);
        let read = step.operands.iter().filter(is_sums);
        if read.count() > 1 && !self.kernel.results.iter().any(|own| is_sums(&own)) {
            return Ok(None);
        }
        // A cast of what goes to a tile itself is a copy of that tile.
        let is_stored = |own: &&Operand| own.from != From::Made(sums) && self.is_result(own.from);
        if target == ops::CAST && step.operands.iter().any(|own| is_stored(&own)) {
            return Ok(None);
        }
        let mut parts: Vec<Part> = vec![];
        for operand in &step.operands {
            let Some(value) = operand.from.made() else {
                continue;
            };
            let Some(part) = made.get(&value) else {
                if !self.draft.tiles.contains_key(&value) {
                    return Ok(None);
                }
                continue;
            };
            let is_always = self.draft.spans_read(operand)?.is_empty();
            let is_part = self.takes_features(operand, row_of(self, value), is_turned);
            if !is_always || !is_part || !self.draft.keeps_order(operand) {
                return Ok(None);
            }
            // It computes on the partitions that the slice lies on.
            let sizes = self.sizes_of(step.results[0]);
            let rows = [value, step.results[0]].map(|value| row_of(self, value));
            let (runs, start) = self.runs(operand, &sizes, rows[1])?;
            if runs.iter().any(Run::repeats_columns) {
                // The tables of the pass are as wide as a slice.
                return Ok(None);
            }
            let reading = Reading {
                pass: 0,
                buffer: 0,
                rows: count_rows(&sizes, rows[1]),
                runs,
                start,
            };
            let held = count_rows(&self.sizes_of(value), rows[0]);
            if !matches!(
                reading.copies(rows[0], held, 1, self.hardware.partitions),
                Ok(1)
            ) {
                return Ok(None);
            }
            let taken = self.draft.taken(operand);
            let taken = taken.map(|taken| taken.iter().map(|taken| taken.start).collect());
            parts.push(part.iter().cloned().chain(taken).collect());
        }
        let bank = self.hardware.bank_columns();
        let (sizes, row) = (
            self.sizes_of(step.results[0]),
            row_of(self, step.results[0]),
        );
        if is_turned && row > bank {
            // The slices cut the rows of a GEMM anywhere, also what an operand has in blocks.
            for operand in &step.operands {
                let is_number = matches!(operand.from, From::Constant(_));
                if !is_number && self.runs(operand, &sizes, row)?.0.iter().any(Run::is_split) {
                    return Ok(None);
                }
            }
        }
        let features = self.draft.tiled.size(&matrix_op.dims[matrix_op.features]);
        let is_one = parts.windows(2).all(|pair| pair[0] == pair[1]);
        // A slice holds all features, or whole blocks of what a view splits these in.
        let block = feature_block(self.kernel);
        let is_near = !is_turned && (features <= bank || block > 1 && block <= bank);
        let part = parts.into_iter().next();
        Ok(part.filter(|_| is_one || is_near))
    }
}
