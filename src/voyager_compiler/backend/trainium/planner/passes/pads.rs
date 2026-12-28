//! Pads of what the kernel computes: the pass ahead writes into the padded tile, whose border is
//! set once (`planner/README.md`, section 4).
use super::{Given, Walk};
use crate::backend::trainium::planner::layouts::Reading;
use crate::codegen::ir::module::ValueId;
use crate::codegen::ir::ops;
use crate::codegen::ir::views::Move;
use crate::codegen::plan::{Dim, Loops, Write};
use crate::codegen::planning::draft::Open;
use crate::codegen::planning::kernel::{invalid, From, Step};
use crate::codegen::planning::moves::{window, Taken};
use crate::codegen::planning::refusal::Refusal;

impl<'a> Walk<'a> {
    /// Ends a pass whose value, with so many elements in a `row`, a pad alone reads: writes it
    /// into the tile of that. False if it goes to a tile of its own.
    pub(super) fn close_padded(
        &mut self,
        open: &mut Open,
        (value, what): Given,
        row: i64,
    ) -> Result<bool, Refusal> {
        let module = self.kernel.module;
        let Some(step) = self.pad_of(value) else {
            return Ok(false);
        };
        let Some(Move::Pad { before, fill }) = module.move_of(&module[step.op]).map_err(invalid)?
        else {
            return Ok(false);
        };
        let result = step.results[0];
        let dims = &self.kernel.dims[&result];
        let inside = self.draft.sizes(&step.operands[0].dims);
        let (tile, own) = self.draft.tile_of(dims, |_| None)?;
        let all: Vec<i64> = tile.iter().map(|dim| dim.size).collect();
        // Every block has the same border.
        let is_cut =
            (0..all.len()).any(|dim| all[dim] != inside[dim] && !tile[dim].loops.is_empty());
        // A row of the tile has the same dims.
        let inner = |sizes: &[i64], dim: usize| sizes[dim..].iter().product::<i64>();
        let first = (0..all.len()).rev().find(|&dim| inner(&inside, dim) == row);
        let Some(first) = first.filter(|_| !is_cut && own.is_none()) else {
            return Ok(false);
        };
        let part = window(before.iter().zip(&inside).map(|(&start, &count)| Taken {
            start,
            count,
            step: 1,
            is_whole: false,
        }))?;
        let into = self
            .draft
            .add_buffer(result, tile, open.ready, open.spans)?;
        self.draft.plan.buffers[into].border = Some(fill);
        self.rows.insert(into, inner(&all, first));
        open.last = what;
        self.draft.view(open, &inside)?;
        let own = Reading::of_part(open.pass, into, &all, &part, row);
        self.readings.reads.push(own);
        self.readings
            .writes
            .push((open.pass, into, inner(&all, first)));
        let loops = |all: Loops, dim: &Dim| all.with(dim.loops);
        open.follows = tile.iter().fold(open.follows, loops);
        self.draft.plan.passes[open.pass]
            .writes
            .push(Write::new(open.last, into, Some(part)));
        self.draft.tiles.insert(result, into);
        self.draft.end(open)?;
        self.draft.store(result, Some(open.pass))?;
        self.done.insert(step.op);
        Ok(true)
    }

    /// The pad that alone reads a value, as it lies.
    fn pad_of(&self, value: ValueId) -> Option<&'a Step> {
        let kernel = self.kernel;
        let mut steps = kernel.steps.iter();
        let step = steps.find(|step| {
            let is_pad = kernel.module[step.op].target == ops::PAD;
            is_pad
                && step
                    .operands
                    .iter()
                    .any(|own| own.from == From::Made(value))
        })?;
        let own = &step.operands[0];
        let shape = |value| kernel.module.shape(value);
        let is_whole = own.casts.is_empty() && shape(value) == shape(own.value);
        let is_only = kernel.reads.get(&value) == Some(&1);
        (is_only && is_whole && self.draft.is_in_place(own)).then_some(step)
    }
}
