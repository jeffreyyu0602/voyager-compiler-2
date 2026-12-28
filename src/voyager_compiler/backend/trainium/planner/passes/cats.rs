//! Cats: their pieces are stored to their places in a result, or land in one buffer
//! (`planner/README.md`, section 2).
use super::{Given, Walk, ONE_VALUE};
use crate::backend::trainium::planner::layouts::Reading;
use crate::codegen::ir::module::OpId;
use crate::codegen::ir::ops;
use crate::codegen::plan::{BufferId, Loops, Placed, TileOp, Window};
use crate::codegen::planning::copies::Cat;
use crate::codegen::planning::draft::Open;
use crate::codegen::planning::kernel::{From, Operand, Step};
use crate::codegen::planning::refusal::Refusal;

/// The buffer of a cat, and which part of it each piece is.
pub struct Joined {
    cat: Cat,
    buffer: BufferId,
    parts: Vec<Window>,
}

impl<'a> Walk<'a> {
    pub(super) fn join(&mut self, step: &'a Step) -> Result<(), Refusal> {
        let cat = self.draft.cat(step)?;
        if !cat.results.is_empty() {
            for (nth, piece) in step.operands.iter().enumerate() {
                if let From::Load(load) = piece.from {
                    let buffer = self.draft.load(load)?;
                    let row = self.last_dims(&self.draft.sizes(&piece.dims));
                    self.stage(load, buffer, row)?;
                }
                self.draft.store_piece(piece, &cat, nth)?;
            }
            return Ok(());
        }
        self.open_cat(step)?;
        for (nth, piece) in step.operands.iter().enumerate() {
            let Joined { cat, buffer, parts } = &self.joined[&step.op];
            let Some(value) = piece.from.made() else {
                let is_padded = matches!(piece.from, From::Load(load)
                    if self.kernel.loads[load].copy.moves.pad.is_some());
                if is_padded {
                    // What a load pads sets the whole tile, the other pieces too.
                    return Err(Refusal::unbuilt("a piece of a cat that its load pads"));
                }
                self.draft.load_piece(piece, cat, *buffer, parts[nth])?;
                continue;
            };
            if self.draft.tiles.contains_key(&value) {
                // A pass copies it from its tile.
                self.settle(piece, false)?;
                let mut open = self.draft.open_pass(piece.value);
                let sizes = self.draft.sizes(&piece.dims);
                let row = self.last_dims(&sizes);
                open.last = self.read(&mut open, step.op, piece, &sizes, row)?;
                if self.readings.reads.last().is_some_and(Reading::is_value) {
                    return Err(Refusal::unbuilt(ONE_VALUE));
                }
                self.draft
                    .push_one(&mut open, TileOp::Clone, &sizes, Placed::None)?;
                self.write_piece(&mut open, step.op, nth)?;
            }
        }
        let Joined { cat, buffer, .. } = &self.joined[&step.op];
        self.draft.hold_cat(cat, *buffer)
    }

    /// Ends a pass whose value, with so many elements in a `row`, is a piece of a cat that lies
    /// in a buffer: writes it there. False if it goes to a tile of its own.
    pub(super) fn close_piece(
        &mut self,
        open: &mut Open,
        (value, what): Given,
        row: i64,
    ) -> Result<bool, Refusal> {
        let kernel = self.kernel;
        for step in &kernel.steps {
            let mut pieces = step.operands.iter();
            let nth = pieces.position(|piece| piece.from == From::Made(value));
            let is_cat = kernel.module[step.op].target == ops::CAT;
            let Some(nth) = nth.filter(|_| is_cat) else {
                continue;
            };
            let piece = &step.operands[nth];
            let sizes = self.draft.sizes(&piece.dims);
            if row != self.last_dims(&sizes)
                || !self.is_written_there(step, piece)
                || !self.draft.cat(step)?.results.is_empty()
            {
                continue;
            }
            self.open_cat(step)?;
            open.last = what;
            self.draft.view(open, &sizes)?;
            self.write_piece(open, step.op, nth)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Makes the buffer of a cat, when the first pass writes into it.
    fn open_cat(&mut self, step: &Step) -> Result<(), Refusal> {
        if !self.joined.contains_key(&step.op) {
            let cat = self.draft.cat(step)?;
            let (buffer, parts) = self.draft.cat_buffer(&cat, step)?;
            let row = self.last_dims(&self.sizes_of(cat.value));
            self.rows.insert(buffer, row);
            self.joined.insert(step.op, Joined { cat, buffer, parts });
        }
        Ok(())
    }

    /// Whether the pass that makes a piece writes it into the buffer of its `cat`: if nothing
    /// else reads it, and the cat has it once and as it lies.
    fn is_written_there(&self, cat: &Step, piece: &Operand) -> bool {
        let shape = |value| self.kernel.module.shape(value);
        let is_whole = piece.from.made().is_some_and(|value| {
            let same = cat.operands.iter().filter(|own| own.from == piece.from);
            let is_only = self.kernel.reads.get(&value) == Some(&1) && same.count() == 1;
            is_only && shape(value) == shape(piece.value)
        });
        is_whole && piece.casts.is_empty() && self.draft.is_in_place(piece)
    }

    /// Ends a pass with what it gives written into its part of the buffer of a cat.
    fn write_piece(&mut self, open: &mut Open, cat: OpId, nth: usize) -> Result<(), Refusal> {
        let Joined { buffer, parts, .. } = &self.joined[&cat];
        let (into, part) = (*buffer, parts[nth]);
        let (sizes, row) = (self.tile_sizes(into), self.last_dims(&part.count));
        // Its rows have to be those of the buffer.
        let own = Reading::of_part(open.pass, into, &sizes, &part, row);
        self.readings.reads.push(own);
        let write = (open.pass, into, self.rows[&into]);
        self.readings.writes.push(write);
        let tile = self.draft.plan.buffers[into].tile;
        let loops = |all: Loops, dim: &crate::codegen::plan::Dim| all.with(dim.loops);
        open.follows = tile.iter().fold(open.follows, loops);
        let cat = &self.joined[&cat].cat;
        self.draft.write_piece(open, cat, into, part)
    }
}
