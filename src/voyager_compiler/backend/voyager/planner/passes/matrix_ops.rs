//! The passes of a matrix op: one, or a round for each step of its reduction
//! (`planner/README.md`, sections 1 and 5).
use super::{Open, Rounds, Walk};
use crate::backend::voyager::planner::matrix::Matrix;
use crate::backend::voyager::planner::units::{self, Trip};
use crate::codegen::axes::Span;
use crate::codegen::ir::module::ValueId;
use crate::codegen::ir::ops;
use crate::codegen::plan::{self, BufferId, Few, Loops, MatrixOpUnit, Placed, Read, TileOp, Write};
use crate::codegen::planning::draft::Spans;
use crate::codegen::planning::kernel::{From, MatrixOp, Operand, Step};
use crate::codegen::planning::refusal::Refusal;

impl<'a> Walk<'a> {
    /// Computes a matrix op. If the loops cut its reduction, each step adds its part to
    /// a sum on chip; the ops behind run on the last one.
    pub(super) fn matrix_op(
        &mut self,
        step: &'a Step,
        matrix_op: &MatrixOp,
        matrix: &Matrix,
    ) -> Result<(), Refusal> {
        for operand in &step.operands {
            // A weight that the unit decodes never lies in a tile.
            if !matches!(operand.from, From::Constant(_)) && !self.is_decoded(operand) {
                self.settle(operand)?;
                // Its units read rows end to end.
                let has_pitch = |walk: &Self| {
                    let rows = walk.rows(operand, false)?;
                    Ok(rows.is_some_and(|rows| rows.pitch.is_some()))
                };
                if has_pitch(self)? {
                    self.copy_part(operand)?;
                }
                if has_pitch(self)? {
                    return Err(Refusal::limit("a matrix op on rows inside a vector"));
                }
            }
        }
        let rounds = matrix_op.dims.last().map(|dim| self.tiled.loops(dim));
        let rounds = rounds.unwrap_or_default();
        if rounds.is_empty() {
            let open = self.round(step, matrix, None, true)?;
            return self.go_on(open, step);
        }
        let decode = self.decoder(step.results[0]);
        self.summed = decode.map(|decode| decode.op);
        let last = decode.unwrap_or(step);
        let mut open = self.round(step, matrix, decode, true)?;
        let first = Few::collect([Span {
            loops: rounds,
            first: 0,
            end: 1,
        }])?;
        open.narrow(&first)?;
        let value = last.results[0];
        let dims = self.kernel.tile_dims(value);
        let tile = Few::collect(dims.iter().map(|dim| self.tiled.dim(dim)))?;
        let follows = self.tiled.loops(&dims.concat());
        open.follows = open.follows.with(follows);
        let ready = open.ready.with(rounds);
        let sum = self.add_buffer(value, tile, ready, Spans::default())?;
        self.write_sum(&open, sum);
        self.end(&open)?;
        let mut open = self.sum_round(step, matrix, decode, rounds, sum)?;
        open.ready = open.ready.with(rounds);
        self.go_on(open, last)
    }

    fn is_decoded(&self, operand: &Operand) -> bool {
        let decoder = self
            .kernel
            .decoder
            .map(|op| self.kernel.module[op].results[0]);
        decoder.is_some() && operand.from.made() == decoder
    }

    /// Has the matrix-vector unit decode its weight.
    fn decode(&mut self, open: &mut Open, weight: &Operand) -> Result<plan::Operand, Refusal> {
        let mut steps = self.kernel.steps.iter();
        let step = steps.find(|step| Some(step.op) == self.kernel.decoder);
        let step = step.ok_or_else(|| Refusal::invalid("a weight that nothing decodes"))?;
        if !self.keeps_order(weight) {
            return Err(Refusal::limit("no unit permutes a weight that it decodes"));
        }
        let mut operands = Few::default();
        for operand in &step.operands {
            operands.push(self.read(open, operand)?)?;
        }
        let before = open.last;
        let sizes = self.sizes(&self.kernel.dims[&step.results[0]]);
        self.push(open, TileOp::Op(step.op), operands, &sizes, Placed::None)?;
        self.shape(open, weight)?;
        Ok(std::mem::replace(&mut open.last, before))
    }

    /// The step that decodes what a matrix op gives, if nothing else reads that: codes
    /// that are summed up do not leave the pass.
    fn decoder(&self, value: ValueId) -> Option<&'a Step> {
        let reads = |step: &&Step| {
            let mut operands = step.operands.iter();
            operands.any(|operand| operand.from == From::Made(value))
        };
        let step = self.kernel.steps.iter().find(reads)?;
        let is_only =
            self.kernel.reads.get(&value) == Some(&1) && self.is_in_place(&step.operands[0]);
        let is_decode = self.kernel.module[step.op].target == ops::DEQUANTIZE;
        let has_number = matches!(step.operands.get(1)?.from, From::Constant(_));
        (is_only && is_decode && has_number).then_some(step)
    }

    /// Opens the pass of a round: the matrix op, and what decodes it. Only the first
    /// one adds the bias.
    fn round(
        &mut self,
        step: &Step,
        matrix: &Matrix,
        decode: Option<&Step>,
        is_first: bool,
    ) -> Result<Open, Refusal> {
        let module = self.kernel.module;
        let op = &module[step.op];
        let trip = Trip::behind_matrix_op(matrix.is_sparse);
        let mut open = self.open_pass(trip, step.results[0]);
        let units = &mut self.plan.passes[open.pass].units;
        units.matrix_op = Some(matrix.unit);
        units.sparse = matrix.is_sparse;
        units.vector = matrix.unit != MatrixOpUnit::Array || matrix.is_sparse;
        let mut operands = Few::default();
        let names = op.named_values();
        for (operand, (name, _)) in step.operands.iter().zip(&names) {
            let is_bias = *name == "bias";
            operands.push(match operand.from {
                _ if is_bias && !is_first => plan::Operand::None,
                From::Outliers(_) => self.read_outliers(&mut open, operand, name)?,
                From::Made(_) if self.is_decoded(operand) => self.decode(&mut open, operand)?,
                _ => self.read(&mut open, operand)?,
            })?;
        }
        let reach = self.reach(&step.operands[0]);
        let what = match reach.is_some_and(|reach| reach.taps.padding != [0; 2]) {
            true => TileOp::Unpadded(step.op),
            false => TileOp::Op(step.op),
        };
        let sizes = self.sizes(&self.kernel.dims[&op.results[0]]);
        self.push(&mut open, what, operands, &sizes, Placed::None)?;
        open.trip = trip;
        let mut value = step.results[0];
        if let Some(decode) = decode {
            let op = &module[decode.op];
            let work = units::work(module, decode, &decode.operands[0])?;
            let placed = work.and_then(|work| open.trip.take(op, &work));
            let placed = placed.ok_or_else(|| Refusal::limit("no stage decodes a sum"))?;
            let sizes = self.sizes(&decode.operands[0].dims);
            self.view(&mut open, &sizes)?;
            let mut operands = Few::collect([open.last])?;
            for operand in &decode.operands[1..] {
                operands.push(self.read(&mut open, operand)?)?;
            }
            let sizes = self.sizes(&self.kernel.dims[&decode.results[0]]);
            self.push(&mut open, TileOp::Op(decode.op), operands, &sizes, placed)?;
            self.plan.passes[open.pass].units.vector = true;
            value = decode.results[0];
        }
        open.value = value;
        if self.kernel.split.contains_key(&value) {
            let sizes = self.sizes(self.kernel.tile_dims(value));
            self.view(&mut open, &sizes)?;
        }
        Ok(open)
    }

    /// Opens the pass of a round that adds its part to the sum of those before.
    fn sum_round(
        &mut self,
        step: &Step,
        matrix: &Matrix,
        decode: Option<&Step>,
        rounds: Loops,
        sum: BufferId,
    ) -> Result<Open, Refusal> {
        let mut open = self.round(step, matrix, decode, false)?;
        self.add_sum(&mut open, sum)?;
        open.sum = Some(self.rounds_of(&open, rounds, sum));
        Ok(open)
    }

    /// Has a pass add the sum of the rounds before to what it ends with.
    pub(super) fn add_sum(&mut self, open: &mut Open, sum: BufferId) -> Result<(), Refusal> {
        let place = open.trip.add_tile();
        let place = place.ok_or_else(|| Refusal::limit("a sum has no stage"))?;
        let sizes = self.sizes(self.kernel.tile_dims(open.value));
        let pass = &mut self.plan.passes[open.pass];
        let held = plan::Held::Tile(sum, None);
        pass.reads.push(Read::own(held));
        let operands = Few::collect([open.last, plan::Operand::Read(pass.reads.len() as u8 - 1)])?;
        pass.units.vector = true;
        self.push(open, TileOp::Add, operands, &sizes, place)
    }

    pub(super) fn rounds_of(&self, open: &Open, loops: Loops, tile: BufferId) -> Rounds {
        let pass = &self.plan.passes[open.pass];
        Rounds {
            loops,
            tile,
            ops: pass.ops.len(),
            reads: pass.reads.len(),
        }
    }

    pub(super) fn write_sum(&mut self, open: &Open, sum: BufferId) {
        self.plan.passes[open.pass]
            .writes
            .push(Write::new(open.last, sum, None));
    }

    /// A round between the first and the last: the last one without the ops behind it.
    fn middle_round(&mut self, last: &Open, rounds: Rounds) -> Result<Open, Refusal> {
        let own = (&self.kernel.matrix_op, &self.kernel.matrix);
        let has_unit = self.plan.passes[last.pass].units.matrix_op.is_some();
        if let ((Some(matrix_op), Some(matrix)), true) = (own, has_unit) {
            let mut steps = self.kernel.steps.iter();
            let step = steps.find(|step| step.op == matrix_op.op);
            let step = step.ok_or_else(|| Refusal::invalid("a matrix op without a step"))?;
            let decode = self.decoder(step.results[0]);
            return self.sum_round(step, matrix, decode, rounds.loops, rounds.tile);
        }
        let mut middle = self.copy_of(last)?;
        let pass = &mut self.plan.passes[middle.pass];
        pass.ops.truncate(rounds.ops);
        pass.reads.truncate(rounds.reads);
        middle.last = plan::Operand::Made {
            op: rounds.ops as u8 - 1,
            result: 0,
        };
        middle.ready = without(middle.ready, rounds.loops);
        Ok(middle)
    }

    /// A pass that does the same.
    pub(super) fn copy_of(&mut self, open: &Open) -> Result<Open, Refusal> {
        let own = self.plan.passes[open.pass].clone();
        if !own.loads.is_empty() || !own.scratch.is_empty() {
            return Err(Refusal::unbuilt(
                "a running sum of tiles that a pass copies",
            ));
        }
        let (pass, made) = self.plan.passes.add();
        *made = own;
        let mut copy = *open;
        copy.pass = pass;
        Ok(copy)
    }

    /// Ends the rounds of a sum when its last one does. True if nothing came
    /// behind them: the sum is what the pass ends with then.
    pub(super) fn end_sum(&mut self, open: &mut Open, values: &[ValueId]) -> Result<bool, Refusal> {
        let Some(rounds) = open.sum.take() else {
            return Ok(false);
        };
        let (loops, sum) = (rounds.loops, rounds.tile);
        let steps = self.steps(loops);
        let is_all = self.plan.passes[open.pass].ops.len() == rounds.ops && values.len() == 1;
        if !is_all && steps == 2 {
            return Ok(false);
        }
        let end = if is_all { steps } else { steps - 1 };
        let behind_first = Few::collect([Span {
            loops,
            first: 1,
            end,
        }])?;
        if !is_all {
            let mut middle = self.middle_round(open, rounds)?;
            middle.narrow(&behind_first)?;
            self.write_sum(&middle, sum);
            self.end(&middle)?;
            return Ok(false);
        }
        open.ready = without(open.ready, loops);
        open.narrow(&behind_first)?;
        self.write_sum(open, sum);
        self.end(open)?;
        self.tiles.insert(values[0], sum);
        self.store(values[0], Some(open.pass))?;
        Ok(true)
    }
}

fn without(all: Loops, some: Loops) -> Loops {
    let kept = all.iter().filter(|&position| !some.contains(position));
    kept.map(Loops::one).fold(Loops::default(), Loops::with)
}
