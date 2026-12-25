//! The runs that compute a product: one or, where the loops cut the reduction,
//! one on each round, which adds to a sum on chip.
use super::matrix::{Matrix, Role};
use super::passes::{sizes_of, Assembler, Fit, Item, Kept, RunId, Takes};
use super::sparse::{self, SparseTiles};
use super::units::{Kind, Pipeline};
use crate::plan::*;
use crate::program::{Arg, OpId, OpKind, ValueId};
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
    /// Where these two only add: the runs right in front of them, which leave
    /// the product in a tile.
    products: Option<[RunId; 2]>,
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
        let first = self.at.runs.add().0;
        let mut rest = self.at.runs.add().0;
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
        let dtype = draft.program.values[sum].computed_as;
        let on_unit = self.hardware.vector_takes(dtype.name());
        let run = &mut self.at.runs[rest];
        let mut placed = on_unit.then(|| run.pipeline.take(Kind::Add, 1)).flatten();
        let mut products = None;
        let mut parts = [sum; 2];
        if placed.is_none() {
            // A run of its own adds the product from a tile: on the host where
            // the vector unit does not take the dtype.
            let made = [rest, self.copy_run(rest)];
            for (id, part) in made.into_iter().zip(&mut parts) {
                *part = self.leave_product(id, sum)?;
            }
            let (id, run) = self.at.runs.add();
            run.units.vector = on_unit;
            run.read(parts[0]);
            placed = run.pipeline.take(Kind::Add, 1);
            (rest, products) = (id, Some(made));
        }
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
            placed: placed.unwrap_or_default(),
            streams: 1,
            groups: None,
            named: false,
        });
        run.end_with(sum);
        let items = run.items.len();
        self.at.runs[first].end_with(sum);
        let last = self.copy_run(rest);
        if products.is_some() {
            self.at.runs[last].reads[0].0 = parts[1];
        }
        self.at.runs[first].on.push(on(Test::Is(0)))?;
        for [rest, last] in products.into_iter().chain([[rest, last]]) {
            self.at.runs[rest].on.push(on(Test::Above(0)))?;
            self.at.runs[last].on.push(on(Test::Is(rounds - 1)))?;
        }
        self.at.on = self.at.runs[last].on;
        let sums = Rounds {
            first,
            rest,
            last,
            products,
            items,
            count: rounds,
        };
        self.write(first, true)?;
        if !on_unit {
            // No op joins what the host runs.
            self.end_rounds(sums)?;
            return Ok(behind);
        }
        self.at.rounds = Some(sums);
        self.at.open.push(last);
        self.end_returned(last)?;
        Ok(behind)
    }

    fn copy_run(&mut self, from: RunId) -> RunId {
        let to = self.at.runs.add().0;
        let (before, after) = self.at.runs.split_at_mut(to);
        after[0].copy(&before[from]);
        to
    }

    /// Lets a run leave what it adds to `sum` in a tile, new on every step.
    fn leave_product(&mut self, id: RunId, sum: ValueId) -> Result<Kept, Refusal> {
        let mut tile: Tile = Few::collect(self.sizes(sum).iter().map(|&n| Dim::whole(n)))?;
        if let Some(first) = tile.first_mut() {
            let all = (0..self.plan.loops.len()).map(Loops::one);
            first.loops = all.fold(Loops::default(), Loops::with);
        }
        let part = self.part(Stem::Word("partial"), tile, sum);
        let run = &mut self.at.runs[id];
        run.end_with(part);
        run.writes.push((part, part, None));
        Ok(part)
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

    /// Lets the last round, which ends, run by itself if ops joined it or it
    /// alone writes the sum where it goes. False when it does no more than the
    /// others.
    pub fn end_rounds(&mut self, rounds: Rounds) -> Result<bool, Refusal> {
        let Rounds {
            first,
            rest,
            last,
            products,
            items,
            count,
        } = rounds;
        // Each round but the last also keeps the sum in a tile of its own where
        // the last one writes it elsewhere, into its run of a cat.
        let sum = self.at.runs[rest].gives[0];
        let moves = count > 2 && self.goes_to(sum)?.0 != sum;
        let joined = moves || self.at.runs[last].items.len() > items;
        let ended = self.at.done.len();
        if !joined || count > 2 {
            self.at.done.extend(products.map(|made| made[0]));
            self.write(rest, joined)?;
        }
        if !joined {
            return Ok(false);
        }
        self.at.done.extend(products.map(|made| made[1]));
        // They come right behind the first round, whatever has ended since.
        let done = &mut self.at.done;
        let added = done.len() - ended;
        let place = done.iter().position(|&id| id == first);
        done[place.map_or(0, |place| place + 1)..].rotate_right(added);
        for id in products.map(|made| made[0]).into_iter().chain([rest]) {
            let on = &mut self.at.runs[id].on;
            let loops = on[0].loops;
            on.push(Condition {
                loops,
                test: Test::Below(count - 1),
            })?;
        }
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
    /// Refuses a tile whose rows lie too far apart for the output writer; one
    /// it stores split into heads steps from head to head instead.
    pub fn check_rows_apart(&self, matrix: &Matrix) -> Result<(), Refusal> {
        const MOST: i64 = (1 << 16) - 1;
        let product = self.results(matrix.op)[0];
        let features = self.sizes(product)[matrix.features(self.draft())];
        let rows = self.elements(product) / features;
        let mut runs = self.at.done.iter().map(|&id| &self.at.runs[id]);
        let plain = runs.any(|run| run.multiplies && !run.pipeline.stores_split());
        if plain && rows > 1 && features > MOST {
            return Err(Refusal::limit(format!(
                "a tile of {rows} rows of {features} features: the output writer counts from row to row with 16 bits (RTL src/vector_unit/OutputController.h)"
            )));
        }
        Ok(())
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
        let scaled = *draft.program[op].args.get("alpha") != Arg::None;
        let table = self.at.sparse.map(|sparse| sparse.table);
        if table.is_some() && unit != Some(ProductUnit::Array) {
            return Err(Refusal::limit("a sparse GEMM tile of one row runs as a GEMV, and the SpMM unit corrects only the systolic array's GEMM (toolchain: is_fc_layer, runtime/GraphUtils.h; map_matrix_operation, toolchain/MatrixOps.h, connects the SpMM output only there)"));
        }
        let run = &mut self.at.runs[id];
        run.multiplies = true;
        run.units = Units {
            product: unit,
            sparse: table.is_some(),
            vector: unit != Some(ProductUnit::Array) || table.is_some() || scaled,
        };
        run.tables.extend(table.map(|kept| (Table::Blocks, kept)));
        run.pipeline = Pipeline::behind_product(&run.units, scaled, biased).ok_or_else(|| {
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
        if matrix.pixels.is_some() {
            // The unit reads the packed rows of the image and pads it itself.
            let image = &matrix.operands[0];
            let view = TileOp::View(sizes_of(&matrix.tile(draft, image, self.plan)?));
            let kept = self.at.operands[0];
            run.items.push(item(view, Takes::Kept(kept), image.value));
            run.items.push(item(TileOp::Op(op), Takes::Op(op), product));
        } else if let OpKind::Conv(_) = draft.program[op].kind {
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
