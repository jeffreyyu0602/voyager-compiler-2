//! The runs that compute a product: one or, where the loops cut the reduction,
//! one on each round, which adds to a sum on chip.
use super::matrix::{Matrix, Role};
use super::passes::{Assembler, Fit, Item, RunId, Takes};
use super::sparse::{self, SparseTiles};
use super::units::{Kind, Pipeline};
use crate::plan::*;
use crate::program::{OpId, OpKind, ValueId};
use crate::refusal::Refusal;

/// The runs of the rounds behind the first.
#[derive(Clone, Copy, Debug)]
pub struct Rounds {
    first: RunId,
    /// It adds to the sum on every one of them.
    rest: RunId,
    /// The same on the last round alone, whose pipeline takes the ops behind
    /// the product.
    pub last: RunId,
    /// How many ops both have.
    items: usize,
    count: i64,
}

impl<'a> Assembler<'a> {
    /// Opens the run of the product. The ops behind it that are left to place.
    pub fn multiply(&mut self, matrix: &'a Matrix) -> Result<&'a [OpId], Refusal> {
        let draft = self.draft();
        let product = self.results(matrix.op)[0];
        for operand in &matrix.operands {
            let value = operand.value;
            let own = operand.load.is_some() || self.links.loaded[value];
            let name = match operand.role {
                Role::Entries => Stem::Word("csr_data"),
                Role::Columns => Stem::Word("csr_indices"),
                _ => Stem::Value(value),
            };
            let kept = match own {
                true => self.part(name, matrix.tile(draft, operand, self.plan)?, value),
                false => value,
            };
            self.at.operands.push(kept);
        }
        self.gather(matrix)?;
        let reduction = self.plan.loops_of(matrix.reduction(draft));
        let rounds = self.plan.count(reduction);
        if rounds == 1 {
            let id = self.at.runs.add().0;
            self.start(id, matrix, true)?;
            self.at.open.push(id);
            self.end_returned(id)?;
            return Ok(&matrix.behind);
        }
        let on = |test| Condition {
            loops: reduction,
            test,
        };
        let (first, rest, last) = (
            self.at.runs.add().0,
            self.at.runs.add().0,
            self.at.runs.add().0,
        );
        self.start(first, matrix, true)?;
        self.start(rest, matrix, false)?;
        let mut behind = &matrix.behind[..];
        let mut sum = product;
        // What scales or renames each round alike runs on each.
        while let Some((&op, left)) = behind.split_first() {
            let kind = self.kind(op, Some(sum));
            if !matches!(kind, Some(Kind::Rename | Kind::Dequantize))
                || self.only_reader(sum) != Some(op)
                || self.draft().streams(op, Some(sum)) > 0
            {
                break;
            }
            for id in [first, rest] {
                let fit = self.fit(&self.at.runs[id], op, Some(sum));
                let fit = fit.map_err(|misfit| self.refuse(op, misfit))?;
                self.add(id, op, fit)?;
            }
            (sum, behind) = (self.results(op)[0], left);
            if kind == Some(Kind::Rename) {
                self.sizes(sum);
            }
        }
        for id in [first, rest] {
            for item in &mut self.at.runs[id].items {
                item.named = false;
            }
        }
        let Some(placed) = self.at.runs[rest].pipeline.take(Kind::Add, 1) else {
            return Err(Refusal::unbuilt(format!(
                "{}: no stage is left to add its product to the sum of the rounds before; a pass that adds it by itself is not built",
                draft.program[matrix.op].name
            )));
        };
        if let Some((&op, left)) = behind.split_first() {
            if let Some(fit) = self.fits_first(first, rest, op, sum) {
                self.add(first, op, fit)?;
                if let Some(item) = self.at.runs[first].items.last_mut() {
                    item.named = false;
                }
                (sum, behind) = (self.results(op)[0], left);
            }
        }
        let run = &mut self.at.runs[rest];
        run.read(sum);
        run.items.push(Item {
            what: TileOp::Add,
            takes: Takes::Sum(sum),
            gives: Some(sum),
            placed,
            streams: 1,
            groups: None,
            named: false,
        });
        run.end_with(sum);
        let items = run.items.len();
        self.at.runs[first].end_with(sum);
        let (before, after) = self.at.runs.split_at_mut(last);
        after[0].copy(&before[rest]);
        for (id, test) in [
            (first, Test::Is(0)),
            (rest, Test::Above(0)),
            (last, Test::Is(rounds - 1)),
        ] {
            self.at.runs[id].on.push(on(test))?;
        }
        self.at.on = self.at.runs[last].on;
        self.at.rounds = Some(Rounds {
            first,
            rest,
            last,
            items,
            count: rounds,
        });
        self.write(first)?;
        self.at.open.push(last);
        self.end_returned(last)?;
        Ok(behind)
    }

    /// Finds the blocks of the product's sparse input.
    fn gather(&mut self, matrix: &Matrix) -> Result<(), Refusal> {
        let (draft, plan) = (self.draft(), self.plan);
        let (Some(input), Some(blocks)) = (&matrix.sparse, matrix.blocks(draft, plan)?) else {
            return Ok(());
        };
        let held = |role: Role| {
            let mut operands = matrix.operands.iter().zip(&self.at.operands);
            let found = operands.find(|(operand, _)| operand.role == role);
            found.map(|(operand, &kept)| (operand.value, kept))
        };
        let arrays = [Role::Entries, Role::Columns, Role::Pointers].map(held);
        let [Some((_, data)), Some((_, indices)), Some((starts, pointers))] = arrays else {
            return Err(Refusal::invalid("a sparse input that misses an array"));
        };
        // Where every block of the matrix starts, by slice.
        let reduction = matrix.reduction(draft);
        let slices = plan.count(plan.loops_of(reduction));
        let tiles = plan.count(plan.loops_of(reduction - 2));
        let shape = draft.program.shape(starts);
        let sizes = shape[..shape.len() - 1].iter().copied();
        let sizes = sizes.chain([slices, tiles * blocks.count]);
        let table = Few::collect(sizes.map(Dim::whole))?;
        self.at.sparse = Some(SparseTiles {
            blocks,
            fill: input.fill(&blocks, plan.tile[reduction]),
            on: sparse::gathers(plan, reduction - 2, reduction)?,
            data,
            indices,
            pointers,
            table: self.part(Stem::Word("table"), table, starts),
            counts: None,
        });
        Ok(())
    }

    /// Lets the last round, which ends, run by itself if ops joined it. False
    /// when it does no more than the others.
    pub fn end_rounds(&mut self, rounds: Rounds) -> Result<bool, Refusal> {
        let Rounds {
            first,
            rest,
            last,
            items,
            count,
        } = rounds;
        let joined = self.at.runs[last].items.len() > items;
        if joined && count == 2 {
            return Ok(true);
        }
        self.write(rest)?;
        if !joined {
            return Ok(false);
        }
        // It comes right behind the first round, whatever has ended since.
        let done = &mut self.at.done;
        let place = done.iter().position(|&id| id == first);
        done[place.map_or(0, |place| place + 1)..].rotate_right(1);
        let on = &mut self.at.runs[rest].on;
        let loops = on[0].loops;
        on.push(Condition {
            loops,
            test: Test::Below(count - 1),
        })?;
        Ok(true)
    }

    /// The steps on which ops beside the product run: once for each tile of
    /// what they read and make.
    pub fn steps_beside(&self, group: &[OpId]) -> Result<Steps, Refusal> {
        let program = &self.draft().program;
        let mut follows = Loops::default();
        for &op in group {
            for value in self.operands(op).chain(self.results(op).iter().copied()) {
                let tile = self.tiles[value].iter().flat_map(|tile| tile.iter());
                let dims = tile.zip(program.shape(value));
                for (dim, _) in dims.filter(|(_, &length)| length > 1) {
                    follows = follows.with(dim.loops);
                }
            }
        }
        let still = |&p: &usize| self.plan.loops[p].steps > 1 && !follows.contains(p);
        let still = (0..self.plan.loops.len()).filter(still).map(Loops::one);
        let still = still.fold(Loops::default(), Loops::with);
        let last = Condition {
            loops: still,
            test: Test::Is(self.plan.count(still) - 1),
        };
        Few::collect((!still.is_empty()).then_some(last))
    }

    /// The unit that computes the product of this tile.
    fn unit(&self, matrix: &Matrix) -> Option<ProductUnit> {
        let rows = matrix.reduction(self.draft()).saturating_sub(2);
        matrix.unit(self.draft(), self.plan.tile[rows])
    }
    /// Tells which runs of the product keep the vector unit busy too: those
    /// with an op that is more than a view.
    pub fn count_units(&mut self, matrix: &Matrix) {
        for place in 0..self.at.done.len() {
            let id = self.at.done[place];
            if !self.at.runs[id].multiplies {
                continue;
            }
            let works = |item: &Item| match item.takes {
                Takes::Op(op) => {
                    op != matrix.op
                        && Some(op) != matrix.decode
                        && self.kind(op, None) != Some(Kind::Rename)
                }
                Takes::Sum(_) => true,
                _ => false,
            };
            let vector = self.at.runs[id].items.iter().any(works);
            self.at.runs[id].units.vector |= vector;
        }
    }

    /// Whether an add behind the sum of the rounds has no stage on the last
    /// one but has one on the first, which may as well do it.
    fn fits_first(&self, first: RunId, rest: RunId, op: OpId, sum: ValueId) -> Option<Fit> {
        let program = &self.draft().program;
        let types = |v: ValueId| (program.values[v].computed_as, program.values[v].stored_as);
        let result = self.results(op)[0];
        let once = program[op].operands().filter(|&v| v == sum).count() == 1;
        let plain = program[op].kind == OpKind::Add
            && once
            && self.only_reader(sum) == Some(op)
            && types(result) == types(sum)
            && program.shape(result) == program.shape(sum);
        let run = &self.at.runs[rest];
        (plain && self.fit(run, op, Some(sum)).is_err())
            .then(|| self.fit(&self.at.runs[first], op, Some(sum)).ok())
            .flatten()
    }

    /// Fills a run with the product of the operands' tiles.
    fn start(&mut self, id: RunId, matrix: &Matrix, with_bias: bool) -> Result<(), Refusal> {
        let draft = self.draft();
        let op = matrix.op;
        let product = self.results(op)[0];
        let unit = self.unit(matrix);
        let biased = with_bias && matrix.operand(Role::Bias).is_some();
        let table = self.at.sparse.map(|sparse| sparse.table);
        if table.is_some() && unit != Some(ProductUnit::Array) {
            return Err(Refusal::limit("a sparse GEMM tile of one row runs as a GEMV, and the SpMM unit corrects only the systolic array's GEMM (toolchain: is_fc_layer, runtime/GraphUtils.h; map_matrix_operation, toolchain/MatrixOps.h, connects the SpMM output only there)"));
        }
        let run = &mut self.at.runs[id];
        run.multiplies = true;
        run.units = Units {
            product: unit,
            sparse: table.is_some(),
            vector: unit != Some(ProductUnit::Array) || table.is_some(),
        };
        run.tables.extend(table.map(|kept| (Table::Blocks, kept)));
        run.pipeline = Pipeline::behind_product(&run.units, biased).ok_or_else(|| {
            Refusal::invalid(format!(
                "{}: no vector stage is left for the bias",
                draft.program[op].name
            ))
        })?;
        for (operand, &kept) in matrix.operands.iter().zip(&self.at.operands) {
            if operand.role != Role::Bias || with_bias {
                run.read(kept);
            }
        }
        let item = |what, takes, gives| Item {
            what,
            takes,
            gives: Some(gives),
            placed: Placed::None,
            streams: 0,
            groups: None,
            named: false,
        };
        for (operand, &kept) in matrix.operands.iter().zip(&self.at.operands) {
            if operand.role == Role::Pointers {
                // The unit takes the array of one slice.
                let sizes = matrix.tile(draft, operand, self.plan)?;
                let slice = sizes.len() - 2;
                let sizes = sizes.iter().enumerate().filter(|&(dim, _)| dim != slice);
                let view = TileOp::View(Few::collect(sizes.map(|(_, dim)| dim.size))?);
                run.items.push(item(view, Takes::Kept(kept), operand.value));
            }
        }
        if let Some(decode) = matrix.decode {
            let value = draft.program[decode].results[0];
            run.items
                .push(item(TileOp::Op(decode), Takes::Op(decode), value));
        }
        if let OpKind::Conv(_) = draft.program[op].kind {
            run.items
                .push(item(TileOp::Unpadded(op), Takes::Op(op), product));
            let sizes = self.sizes(product);
            let run = &mut self.at.runs[id];
            run.items
                .push(item(TileOp::Dense(sizes), Takes::Last, product));
        } else {
            run.items.push(item(TileOp::Op(op), Takes::Op(op), product));
        }
        self.at.runs[id].end_with(product);
        Ok(())
    }
}
