//! What goes between DRAM and the tiles: images, and the pieces of cats
//! (`planner/README.md`, sections 3 and 6).
use super::{Open, Walk};
use crate::backend::voyager::planner::units::Trip;
use crate::codegen::plan::{BufferId, Few, Moves, Pad, Placed, TileOp, Window};
use crate::codegen::planning::copies::Cat;
use crate::codegen::planning::draft::whole;
use crate::codegen::planning::kernel::{From, Operand, Step};
use crate::codegen::planning::moves::strides;
use crate::codegen::planning::refusal::Refusal;

impl Walk<'_> {
    /// The buffer of a loaded tile, made when it is first read.
    pub(super) fn load(&mut self, nth: usize) -> Result<BufferId, Refusal> {
        let is_new = !self.loads.contains_key(&nth);
        let buffer = self.draft.load(nth)?;
        let pixels = self.kernel.matrix.as_ref().and_then(|matrix| matrix.pixels);
        let is_image = |step: &Step| {
            let own = self.kernel.matrix_op.as_ref().map(|matrix_op| matrix_op.op);
            Some(step.op) == own && step.operands[0].from == From::Load(nth)
        };
        if let Some(pixels) = pixels.filter(|_| is_new && self.kernel.steps.iter().any(is_image)) {
            self.pack_pixels(buffer, pixels)?;
        }
        Ok(buffer)
    }

    /// Has the rows of the tile of an image hold several pixels each, with padding behind
    /// them.
    fn pack_pixels(&mut self, buffer: BufferId, pixels: i64) -> Result<(), Refusal> {
        let own = &mut self.draft.plan.buffers[buffer];
        let mut sizes: Few<i64> = Few::collect(own.tile.iter().map(|dim| dim.size))?;
        let last = sizes.len() - 1;
        if sizes[last - 1] % pixels != 0 {
            return Err(Refusal::limit(
                "an image whose rows are no whole packs of pixels",
            ));
        }
        (sizes[last - 1], sizes[last]) = (sizes[last - 1] / pixels, sizes[last] * pixels);
        own.tile[last - 1].size = sizes[last - 1];
        own.tile[last].size = self.hardware.array[0];
        let mut held = whole(&own.tile)?;
        held.count = sizes;
        let is_plain = own
            .load
            .as_ref()
            .is_some_and(|load| load.moves == Moves::default());
        let (Some(load), true) = (&mut own.load, is_plain) else {
            return Err(Refusal::unbuilt(
                "an image of three channels that a load moves",
            ));
        };
        load.moves.seen_as = Some(sizes);
        load.moves.pad = Some(Pad {
            bounds: sizes,
            before: Few::collect(sizes.iter().map(|_| 0))?,
            fill: 0.,
        });
        load.strides = Few::collect(strides(&sizes))?;
        self.own.insert(buffer, held);
        Ok(())
    }

    /// Puts the pieces of a cat together: each is stored to its place in a
    /// result, or lands in one buffer.
    pub(super) fn join(&mut self, step: &Step) -> Result<(), Refusal> {
        let cat = self.cat(step)?;
        if !cat.results.is_empty() {
            for (nth, piece) in step.operands.iter().enumerate() {
                self.settle_made(piece)?;
                self.store_piece(piece, &cat, nth)?;
            }
            return Ok(());
        }
        let (into, parts) = self.cat_buffer(&cat, step)?;
        for (nth, (piece, part)) in step.operands.iter().zip(parts).enumerate() {
            if piece.from.made().is_none() {
                self.load_piece(piece, &cat, into, part)?;
                continue;
            }
            // A pass writes whole vectors in one run. Behind the last piece there is
            // nothing that it could write over.
            let sizes = self.sizes(&self.kernel.dims[&cat.value]);
            let lanes = self.hardware.lanes;
            let ahead: i64 = sizes[..cat.joined].iter().product();
            let behind: i64 = sizes[cat.joined + 1..].iter().product();
            let is_last = nth + 1 == step.operands.len();
            let is_dense = ahead == 1 && cat.starts[nth] * behind % lanes == 0;
            if !is_dense || !is_last && cat.starts[nth + 1] * behind % lanes != 0 {
                return Err(Refusal::limit(
                    "a pass writes a piece of a cat as whole vectors in one run",
                ));
            }
            self.compute_piece(piece, &cat, into, part)?;
        }
        self.hold_cat(&cat, into)
    }

    /// Has a pass write a computed piece into its part of the tile of a cat: the one
    /// that makes it, or one that copies it from its own tile.
    fn compute_piece(
        &mut self,
        piece: &Operand,
        cat: &Cat,
        into: BufferId,
        part: Window,
    ) -> Result<(), Refusal> {
        let is_it = |open: &Open| Some(open.value) == piece.from.made();
        let open = self.open.iter().position(is_it);
        let mut open = match open.filter(|_| self.is_in_place(piece)) {
            Some(at) => {
                let mut open = self.fork(at);
                self.shape(&mut open, piece)?;
                open
            }
            None => {
                self.settle(piece)?;
                let mut open = self.open_pass(Trip::new(), piece.value);
                open.last = self.read(&mut open, piece)?;
                let once = TileOp::Scale(1.);
                self.push_one(&mut open, once, &part.count, Placed::InputScale)?;
                open
            }
        };
        // The rounds of a sum that this pass is the last one of.
        self.end_sum(&mut open, &[])?;
        self.write_piece(&mut open, cat, into, part)
    }
}
