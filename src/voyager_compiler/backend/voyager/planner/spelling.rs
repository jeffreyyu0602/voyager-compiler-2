//! Step 5, the end: the runs written out as passes on their buffers, with the
//! work on single elements given to the host and short rows padded to whole
//! vectors; and which of a pass's reads the main fetch streams.
use super::answer::{built, op_names};
use super::buffers::Keeper;
use super::passes::{
    gaps, main_stream, repeats_padded, sizes_of, Item, Kept, Role, RunId, Source, Step, Takes,
};
use super::units::{tuple, Groups};
use crate::hardware::{ceil, Hardware};
use crate::plan::*;
use crate::program::{reorders, Arg, OpId, OpKind, Program, ValueId};
use crate::refusal::Refusal;

/// The sizes of what each op of a pass makes.
#[derive(Clone, Debug, Default)]
pub struct Sizes(Vec<Dims>);
impl Reset for Sizes {
    fn reset(&mut self) {
        self.0.clear();
    }
}

const ROWS: &str = "a vector pass walks a row of other than whole vectors of OC_DIMENSION lanes as whole vectors: the lanes past the row hold the elements behind it, and the output writes whole vectors (Voyager runs half_probe2 and half_rotary_padded, compiler-hw-ws/README.md), so such a pass computes elementwise on rows of one length and writes rows padded to whole vectors";

/// A pass on its way to the plan.
struct Draft<'a> {
    program: &'a Program,
    pass: &'a mut Pass,
    sizes: &'a mut Vec<Dims>,
    /// What the pass has so far, the newest last.
    known: Vec<(Kept, Operand)>,
}

impl Draft<'_> {
    fn find(&self, kept: Kept) -> Operand {
        let known = self.known.iter().rev().find(|(of, _)| *of == kept);
        known.map_or(Operand::None, |&(_, operand)| operand)
    }
    /// What the pass reads of a value, which it may also make.
    fn read(&self, kept: Kept) -> Operand {
        let mut known = self.known.iter();
        let first = known.find(|(of, _)| *of == kept);
        first.map_or(Operand::None, |&(_, operand)| operand)
    }
    fn push(
        &mut self,
        what: TileOp,
        operands: impl IntoIterator<Item = Operand>,
        makes: Option<ValueId>,
        sizes: Dims,
    ) -> Result<Operand, Refusal> {
        self.pass.ops.push(PassOp {
            what,
            operands: Few::collect(operands)?,
            makes,
            placed: Placed::None,
        });
        self.sizes.push(sizes);
        Ok(self.last())
    }
    fn last(&self) -> Operand {
        Operand::Made {
            op: (self.pass.ops.len() - 1) as u8,
            result: 0,
        }
    }
    /// Where the last op of the pass runs.
    fn place(&mut self, placed: Placed) {
        if let Some(last) = self.pass.ops.last_mut() {
            last.placed = placed;
        }
    }
}

/// The sizes of a tile whose dims are taken together in groups.
fn joined(sizes: &Dims, groups: &Groups, rank: usize) -> Result<Dims, Refusal> {
    let missing = rank - sizes.len();
    let mut start = 0;
    Few::collect(groups.iter().map(|&end| {
        let dims = std::mem::replace(&mut start, end)..end;
        dims.filter_map(|dim| sizes.get(dim.checked_sub(missing)?))
            .product()
    }))
}

impl Keeper<'_> {
    /// Writes the runs into the plan.
    pub fn write_passes(&mut self, hardware: &Hardware) -> Result<(), Refusal> {
        self.at.sizes.clear();
        for place in 0..self.runs.done.len() {
            self.write_pass(place, self.runs.done[place])?;
        }
        self.split_host_work()?;
        self.plan.number_buffers();
        self.check_fetches(hardware)?;
        self.pad_rows(hardware)?;
        self.check_gaps(hardware)?;
        self.pack_image(hardware)
    }

    /// Lays the image of three channels that the array reads packed into rows
    /// of a few neighbouring pixels each, with zeros behind them.
    fn pack_image(&mut self, hardware: &Hardware) -> Result<(), Refusal> {
        let Some(matrix) = self.way.matrix.as_ref() else {
            return Ok(());
        };
        let Some(pixels) = matrix.pixels else {
            return Ok(());
        };
        let unbuilt = |why: &str| {
            Refusal::unbuilt(format!(
                "{}: {why} the image the array reads packed is not built",
                self.way.draft.name
            ))
        };
        // The conv reads a view of the tile.
        let read = |pass: &Pass| {
            let conv = pass
                .ops
                .iter()
                .find(|op| op.what == TileOp::Op(matrix.op))?;
            let Operand::Made { op: view, .. } = conv.operands[0] else {
                return None;
            };
            let Operand::Read(read) = pass.ops[usize::from(view)].operands[0] else {
                return None;
            };
            match pass.reads[usize::from(read)].held {
                Held::Tile(buffer, None) => Some(buffer),
                _ => None,
            }
        };
        let Some(image) = self.plan.passes.iter().find_map(read) else {
            return Err(unbuilt("reading a part of"));
        };
        let packed = |sizes: &Dims| {
            let mut sizes = *sizes;
            sizes[2] /= pixels;
            sizes[3] *= pixels;
            sizes
        };
        let program = &self.way.draft.program;
        let buffer = &mut self.plan.buffers[image];
        let count = packed(&sizes_of(&buffer.tile));
        buffer.tile[2].size = count[2];
        buffer.tile[3].size = hardware.array[0];
        let Some(load) = &mut buffer.load else {
            return Err(unbuilt("computing"));
        };
        let moves = &mut load.moves;
        let padded = moves
            .pad
            .is_some_and(|pad| pad.before.iter().any(|&n| n != 0));
        if padded || moves.window.is_some() || moves.landed.is_some() || moves.order.is_some() {
            return Err(unbuilt("moving"));
        }
        let shape = program.shape(program.inputs[load.tensor]);
        let seen = packed(&Few::collect(shape.iter().copied())?);
        moves.seen_as = Some(seen);
        moves.pitch = moves.pitch.map(|pitch| packed(&pitch));
        moves.pad = Some(Pad {
            before: Few::collect((0..seen.len()).map(|_| 0))?,
            bounds: seen,
            fill: 0.,
        });
        for pass in self.plan.passes.iter_mut() {
            for (at, read) in pass.reads.iter_mut().enumerate() {
                let Held::Tile(buffer, part) = &mut read.held else {
                    continue;
                };
                if *buffer != image {
                    continue;
                }
                let reads = |op: &&PassOp| op.operands.contains(&Operand::Read(at as u8));
                let views = |op: &PassOp| matches!(op.what, TileOp::View(_));
                if !pass.ops.iter().filter(reads).all(views) {
                    return Err(unbuilt("another op on"));
                }
                *part = Some(Window::along(0, 0, &count));
            }
        }
        Ok(())
    }

    fn write_pass(&mut self, pass_id: PassId, id: RunId) -> Result<(), Refusal> {
        let run = &self.runs.runs[id];
        let program = &self.way.draft.program;
        let mut pass = std::mem::take(&mut self.plan.passes[pass_id]);
        let (_, sizes) = self.at.sizes.add();
        let mut sizes = std::mem::take(sizes);
        let mut draft = Draft {
            program,
            pass: &mut pass,
            sizes: &mut sizes.0,
            known: vec![],
        };
        self.write_reads(&mut draft, id)?;
        self.write_ops(&mut draft, id)?;
        self.write_results(&mut draft, id)?;
        for &(table, kept) in &run.tables {
            if let Some(buffer) = self.buffer_of(kept) {
                draft.pass.scratch.push((table, buffer));
            }
        }
        self.plan.passes[pass_id] = pass;
        self.at.sizes[pass_id] = sizes;
        Ok(())
    }

    /// The tiles a run reads, each with the views it is read through, then the
    /// inputs it reads whole.
    fn write_reads(&self, draft: &mut Draft, id: RunId) -> Result<(), Refusal> {
        let run = &self.runs.runs[id];
        let program = draft.program;
        let mut views: Vec<(Kept, Kept, Operand)> = vec![];
        let adds_to = |kept| run.items.iter().any(|item| item.takes == Takes::Sum(kept));
        for &(kept, part) in &run.reads {
            let reading = self.reading(kept, part)?;
            let value = reading.value.unwrap_or(kept);
            if draft.find(value) == Operand::None {
                let held = Held::Tile(reading.buffer, reading.window);
                let mut reads = draft.pass.reads.iter();
                let place = reads.position(|read| read.held == held);
                let read = Operand::Read(place.unwrap_or(draft.pass.reads.len()) as u8);
                if place.is_none() {
                    draft.pass.reads.push(Read {
                        value: reading.value.filter(|_| !adds_to(kept)),
                        held,
                    });
                }
                draft.known.push((value, read));
            }
            views.push((kept, value, draft.find(value)));
        }
        for (kept, value, _) in views {
            // From the tile up to the value the run asks for.
            let mut chain: Few<OpId> = Few::default();
            let mut at = kept;
            while at != value {
                let Some(view) = self.runs.renames[at] else {
                    break;
                };
                chain.push(view)?;
                at = program.source(view).unwrap_or(value);
            }
            for &view in chain.iter().rev() {
                let made = program[view].results[0];
                if draft.find(made) != Operand::None {
                    continue;
                }
                let source = draft.find(program.source(view).unwrap_or(value));
                let sizes = self.sizes(made);
                let what = match program[view].kind {
                    OpKind::Clone { .. } => TileOp::Op(view),
                    _ => TileOp::Resize(view, sizes),
                };
                let operand = draft.push(what, [source], Some(made), sizes)?;
                draft.known.push((made, operand));
            }
        }
        let product = self.way.matrix.iter().filter(|_| run.multiplies);
        let operands = product.flat_map(|matrix| &matrix.operands);
        for (operand, &kept) in operands.zip(&self.runs.operands) {
            let read = draft.find(kept);
            if kept != operand.value && read != Operand::None {
                draft.known.push((operand.value, read));
            }
        }
        for item in &run.items {
            let Takes::Op(op) = item.takes else { continue };
            for value in program[op].operands() {
                if self.way.draft.is_whole(value) && draft.find(value) == Operand::None {
                    let place = program.inputs.iter().position(|&v| v == value);
                    let read = Operand::Read(draft.pass.reads.len() as u8);
                    draft.pass.reads.push(Read {
                        value: Some(value),
                        held: Held::Input(place.unwrap_or_default()),
                    });
                    draft.known.push((value, read));
                }
            }
        }
        Ok(())
    }

    fn write_ops(&self, draft: &mut Draft, id: RunId) -> Result<(), Refusal> {
        let run = &self.runs.runs[id];
        for item in &run.items {
            let made = match (item.takes, &item.groups) {
                (Takes::Op(op), Some(groups)) => self.write_joined(draft, item, op, groups)?,
                (Takes::Op(op), None) => self.write_op(draft, item, op, run.multiplies)?,
                (takes, _) => {
                    let source = match takes {
                        Takes::Kept(kept) => draft.find(kept),
                        // A run that only adds its product reads it first.
                        _ if draft.pass.ops.is_empty() => Operand::Read(0),
                        _ => draft.last(),
                    };
                    let sum = match takes {
                        Takes::Sum(sum) => Some(draft.read(sum)),
                        _ => None,
                    };
                    let from = self.sizes_in(draft, source);
                    let sizes = made_by(&item.what, &from)?;
                    let operands = std::iter::once(source).chain(sum);
                    let made = draft.push(item.what, operands, None, sizes)?;
                    draft.place(item.placed);
                    made
                }
            };
            match (item.gives, item.takes) {
                (Some(kept), _) => draft.known.push((kept, made)),
                (None, Takes::Op(op)) => {
                    let Operand::Made { op: at, .. } = made else {
                        continue;
                    };
                    for (i, &value) in draft.program[op].results.iter().enumerate() {
                        let part = Operand::Made {
                            op: at,
                            result: i as u8,
                        };
                        draft.known.push((value, part));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// An op of the kernel. A fetch permutes a tile without its dims of one
    /// element; `writer` tells that the output writer permutes instead.
    fn write_op(
        &self,
        draft: &mut Draft,
        item: &Item,
        op: OpId,
        writer: bool,
    ) -> Result<Operand, Refusal> {
        let program = draft.program;
        let result = program[op].results[0];
        if let TileOp::Resize(..) = item.what {
            self.tile(result)?;
        }
        let sizes = self.sizes(result);
        let source = program.source(op).unwrap_or(result);
        let mut operands: Few<Operand, 12> = Few::default();
        for value in program[op].operands() {
            operands.push(draft.find(value))?;
        }
        if let TileOp::Pack(_) = item.what {
            // The count of the entries so far, which the op before asks for.
            operands.push(draft.last())?;
        }
        let from = match program[op].operands().next() {
            Some(_) => self.sizes(source),
            None => Dims::default(),
        };
        if let (OpKind::Permute { order }, TileOp::Op(_)) = (&program[op].kind, item.what) {
            if !writer && from.contains(&1) && reorders(order, &from) {
                let long = |dim: &usize| from[*dim] > 1;
                let kept: Few<usize> = Few::collect((0..from.len()).filter(long))?;
                let at = |dim: usize| kept.iter().position(|&d| d == dim);
                let moved = Few::collect(order.iter().filter_map(|&dim| at(dim)))?;
                let short = Few::collect(kept.iter().map(|&dim| from[dim]))?;
                let viewed =
                    draft.push(TileOp::View(short), operands.iter().copied(), None, short)?;
                let permuted = Few::collect(moved.iter().map(|&dim: &usize| short[dim]))?;
                let made = draft.push(TileOp::Permute(moved), [viewed], None, permuted)?;
                draft.place(item.placed);
                return draft.push(TileOp::View(sizes), [made], None, sizes);
            }
        }
        let several = program[op].results.len() > 1;
        let makes = Some(result).filter(|_| item.named && !several);
        let sizes = match several {
            true => from,
            false => sizes,
        };
        let made = draft.push(item.what, operands.iter().copied(), makes, sizes)?;
        draft.place(item.placed);
        Ok(made)
    }

    /// An op whose dims its side fetch takes together: the operands viewed
    /// with the joined dims, the op, and its result viewed back.
    fn write_joined(
        &self,
        draft: &mut Draft,
        item: &Item,
        op: OpId,
        groups: &Groups,
    ) -> Result<Operand, Refusal> {
        let program = draft.program;
        let result = self.sizes(program[op].results[0]);
        let mut operands: Few<Operand, 12> = Few::default();
        for value in program[op].operands() {
            let mut operand = draft.find(value);
            if !self.way.draft.is_whole(value) {
                let sizes = joined(&self.sizes(value), groups, result.len())?;
                operand = draft.push(TileOp::View(sizes), [operand], None, sizes)?;
            }
            operands.push(operand)?;
        }
        let sizes = joined(&result, groups, result.len())?;
        let made = draft.push(item.what, operands.iter().copied(), None, sizes)?;
        draft.place(item.placed);
        draft.push(TileOp::View(result), [made], None, result)
    }

    fn write_results(&self, draft: &mut Draft, id: RunId) -> Result<(), Refusal> {
        let run = &self.runs.runs[id];
        for &(what, into, part) in &run.writes {
            let Some(buffer) = self.buffer_of(into) else {
                return Err(Refusal::invalid("a pass writes a value that has no tile"));
            };
            draft.pass.writes.push(Write {
                what: draft.find(what),
                into: buffer,
                part,
            });
        }
        // The fetch of an op that heads the pass sets how all of it is walked.
        let program = draft.program;
        let head = run.items.iter().find(|item| {
            let renames = match item.what {
                TileOp::Resize(op, _) => program[op].kind != OpKind::Expand,
                TileOp::Op(op) => {
                    matches!(
                        program[op].kind,
                        OpKind::Clone { .. } | OpKind::Dequantize(_)
                    ) && item.placed == Placed::None
                }
                _ => false,
            };
            !renames
        });
        let Some(Item {
            takes: Takes::Op(op),
            groups: Some(groups),
            ..
        }) = head
        else {
            return Ok(());
        };
        let reduces = |item: &Item| matches!(item.placed, Placed::Reducer | Placed::Accumulator);
        if run.items.iter().any(reduces) {
            return Ok(());
        }
        let result = self.sizes(program[*op].results[0]);
        let whole = match draft.pass.writes[..] {
            [Write {
                what, part: None, ..
            }] => self.sizes_in(draft, what) == result,
            _ => false,
        };
        if !whole {
            return Err(Refusal::limit(format!(
                "{} streams the first fetch of its pass folded for its side fetch, and the pass writes other than one dense tile of its {:?}; {}",
                program[*op].name,
                &*result,
                super::passes::WALKS
            )));
        }
        let sizes = joined(&result, groups, result.len())?;
        let what = draft.pass.writes[0].what;
        draft.pass.writes[0].what = draft.push(TileOp::View(sizes), [what], None, sizes)?;
        Ok(())
    }

    fn sizes_in(&self, draft: &Draft, operand: Operand) -> Dims {
        self.sizes_at(draft.pass, draft.sizes, operand)
    }
    fn sizes_at(&self, pass: &Pass, made: &[Dims], operand: Operand) -> Dims {
        match operand {
            Operand::Made { op, .. } => made[usize::from(op)],
            Operand::Read(read) => match pass.reads[usize::from(read)].held {
                Held::Tile(_, Some(window)) => window.count,
                Held::Tile(buffer, None) => sizes_of(&self.plan.buffers[buffer].tile),
                Held::Input(input) => {
                    let program = &self.way.draft.program;
                    let shape = program.shape(program.inputs[input]);
                    Few::collect(shape.iter().copied()).unwrap_or_default()
                }
            },
            Operand::None => Dims::default(),
        }
    }

    /// Gives the ops that work on single elements to the host. A pass that
    /// holds some is cut into passes, host and unit in turn.
    ///
    /// It takes the finished pass: the tiles are shared out among whole
    /// passes, and a view goes with an op that may stand behind it.
    fn split_host_work(&mut self) -> Result<(), Refusal> {
        let passes = std::mem::take(&mut self.plan.order);
        for id in passes {
            let run = &self.runs.runs[self.runs.done[id]];
            if run.multiplies || run.units == Units::default() {
                self.plan.order.push(id);
                continue;
            }
            let hosts = self.host_ops(id);
            if hosts.contains(&true) && hosts.contains(&false) {
                self.cut_pass(id, &hosts)?;
                continue;
            }
            self.plan.passes[id].units.vector = !hosts.contains(&true);
            self.plan.order.push(id);
        }
        Ok(())
    }

    /// By op of a pass, whether it works on one element only. A view goes with
    /// what it views, one of a read with the op that reads it.
    fn host_ops(&self, id: PassId) -> Vec<bool> {
        let pass = &self.plan.passes[id];
        let made = &self.at.sizes[id].0;
        let one =
            |operand: &Operand| self.sizes_at(pass, made, *operand).iter().product::<i64>() == 1;
        let mut hosts: Vec<Option<bool>> = vec![];
        for (at, op) in pass.ops.iter().enumerate() {
            // An expand that repeats is work of its own, whatever its tile.
            let views = match op.what {
                TileOp::Resize(id, _) => !self.way.draft.program.is_broadcast(id),
                TileOp::View(_) => true,
                _ => false,
            };
            // A pass asks for the count of the entries it goes on from.
            if op.what == TileOp::Scalar {
                hosts.push(Some(false));
                continue;
            }
            hosts.push(match (views, op.operands.first()) {
                (true, Some(&Operand::Made { op, .. })) => hosts[usize::from(op)],
                (true, _) => None,
                _ => Some(op.operands.iter().all(one) && made_one(&made[at])),
            });
        }
        for at in (0..hosts.len()).rev() {
            if hosts[at].is_none() {
                let made = Operand::Made {
                    op: at as u8,
                    result: 0,
                };
                let reader = pass.ops.iter().position(|op| op.operands.contains(&made));
                hosts[at] = Some(reader.and_then(|reader| hosts[reader]) == Some(true));
            }
        }
        hosts.into_iter().map(|host| host == Some(true)).collect()
    }

    /// Cuts a pass where the host takes over or hands back. The first part
    /// keeps its loads, the last its stores.
    fn cut_pass(&mut self, id: PassId, hosts: &[bool]) -> Result<(), Refusal> {
        let whole = std::mem::take(&mut self.plan.passes[id]);
        let made = std::mem::take(&mut self.at.sizes[id].0);
        // By op: the pass it goes to and its place there, and the tile in
        // which it hands its value to a later one.
        let mut homes: Vec<(PassId, u8)> = vec![];
        let mut handed: Vec<Option<BufferId>> = vec![None; hosts.len()];
        let mut start = 0;
        for part in hosts.chunk_by(|a, b| a == b) {
            let ops = start..start + part.len();
            start = ops.end;
            let id = match ops.start {
                0 => id,
                _ => {
                    self.at.sizes.add();
                    self.plan.passes.add().0
                }
            };
            self.plan.order.push(id);
            homes.extend((0..ops.len()).map(|at| (id, at as u8)));
            let inside = |what: Operand| matches!(what, Operand::Made { op, .. } if ops.contains(&op.into()));
            // Its tiles stand in front of what earlier parts made.
            let mut reads: Vec<Operand> = vec![];
            for operand in whole.ops[ops.clone()]
                .iter()
                .flat_map(|op| op.operands.iter())
            {
                if *operand != Operand::None && !inside(*operand) && !reads.contains(operand) {
                    reads.push(*operand);
                }
            }
            reads.sort_by_key(|read| match read {
                Operand::Read(read) => (false, *read),
                _ => (true, 0),
            });
            let mut pass = Pass {
                on: whole.on,
                ..Pass::default()
            };
            pass.units.vector = !part[0];
            for read in &reads {
                pass.reads.push(match *read {
                    Operand::Made { op, .. } => {
                        let at = usize::from(op);
                        let tile = match handed[at] {
                            Some(tile) => tile,
                            None => self.hand_over(&whole, at, &made[at], homes[at])?,
                        };
                        handed[at] = Some(tile);
                        Read {
                            value: whole.ops[at].makes,
                            held: Held::Tile(tile, None),
                        }
                    }
                    Operand::Read(read) => whole.reads[usize::from(read)],
                    Operand::None => continue,
                });
            }
            let here = |what: Operand| match (reads.iter().position(|&read| read == what), what) {
                (Some(read), _) => Operand::Read(read as u8),
                (None, Operand::Made { op, result }) => Operand::Made {
                    op: homes[usize::from(op)].1,
                    result,
                },
                (None, what) => what,
            };
            for mut op in whole.ops[ops.clone()].iter().copied() {
                op.operands.iter_mut().for_each(|what| *what = here(*what));
                pass.ops.push(op);
            }
            for mut write in whole
                .writes
                .iter()
                .copied()
                .filter(|write| inside(write.what))
            {
                write.what = here(write.what);
                pass.writes.push(write);
            }
            if pass.units.vector {
                pass.scratch.extend_from_slice(&whole.scratch);
            }
            self.plan.passes[id] = pass;
            self.at.sizes[id].0.extend_from_slice(&made[ops]);
        }
        let last = self.plan.order[self.plan.order.len() - 1];
        self.plan.passes[id].loads = whole.loads;
        self.plan.passes[last].stores = whole.stores;
        Ok(())
    }

    /// A tile for what an op of a cut pass makes, which the part of the pass
    /// that holds the op writes.
    fn hand_over(
        &mut self,
        whole: &Pass,
        at: usize,
        sizes: &Dims,
        (pass, op): (PassId, u8),
    ) -> Result<BufferId, Refusal> {
        let program = &self.way.draft.program;
        // A built op computes in the types of what it reads.
        let mut from = Operand::Made {
            op: at as u8,
            result: 0,
        };
        let mut made = None;
        while let (None, Operand::Made { op, .. }) = (made, from) {
            let op = &whole.ops[usize::from(op)];
            (made, from) = (op.makes, op.operands[0]);
        }
        let types = match (made, from) {
            (None, Operand::Read(read)) => match whole.reads[usize::from(read)].held {
                Held::Tile(buffer, _) => {
                    let from = &self.plan.buffers[buffer];
                    (from.computed_as, from.stored_as)
                }
                Held::Input(input) => {
                    let typed = &program.values[program.inputs[input]];
                    (typed.computed_as, typed.stored_as)
                }
            },
            (made, _) => {
                let typed = &program.values[made.unwrap_or_default()];
                (typed.computed_as, typed.stored_as)
            }
        };
        let name = Name {
            stem: match (whole.ops[at].makes, built(&whole.ops[at].what)) {
                (Some(value), _) => Stem::Value(value),
                (None, Some((_, name))) => Stem::Word(name),
                (None, None) => Stem::Word("value"),
            },
            ..Name::default()
        };
        let name = name.until(|name| self.is_free_name(name));
        let every = (0..self.plan.loops.len()).map(Loops::one);
        let every = every.fold(Loops::default(), Loops::with);
        let (id, buffer) = self.plan.buffers.add();
        self.at.scratch.push(id);
        buffer.name = name;
        (buffer.computed_as, buffer.stored_as) = types;
        buffer.tile = Few::collect(sizes.iter().map(|&size| Dim::whole(size)))?;
        if let Some(first) = buffer.tile.first_mut() {
            first.loops = every;
        }
        self.plan.passes[pass].writes.push(Write {
            what: Operand::Made { op, result: 0 },
            into: id,
            part: None,
        });
        Ok(id)
    }

    /// Pads the rows of the tiles of a pass that walks rows of other than whole
    /// vectors, and of all passes that share them.
    fn pad_rows(&mut self, hardware: &Hardware) -> Result<(), Refusal> {
        let columns = hardware.array[1];
        let short = |sizes: &Dims| sizes.last().is_some_and(|row| row % columns != 0);
        let mut walks = vec![false; self.plan.passes.len()];
        let mut padded = vec![false; self.plan.buffers.len()];
        for &id in &self.plan.order {
            walks[id] = self.starts_short_rows(id, hardware);
        }
        if !walks.contains(&true) {
            return Ok(());
        }
        loop {
            let mut grown = false;
            for &id in &self.plan.order {
                let pass = &self.plan.passes[id];
                let touched = || tiles(pass).map(|(buffer, _)| buffer);
                // The host reads and writes its element whatever follows it.
                let works = pass.units != Units::default();
                if works && !walks[id] && touched().any(|buffer| padded[buffer]) {
                    if let Some(unit) = pass.units.product {
                        return Err(Refusal::unbuilt(format!(
                            "{}: a pass of {} computes on a buffer held in rows padded to whole vectors; such a pass is not built",
                            self.way.draft.name,
                            unit_names(unit, pass.units.vector)
                        )));
                    }
                    walks[id] = true;
                    grown = true;
                }
                if !walks[id] {
                    continue;
                }
                let made = self.at.sizes[id].0.iter();
                let longest = made.filter_map(|sizes| sizes.last()).max();
                for (buffer, part) in tiles(pass) {
                    let sizes = sizes_of(&self.plan.buffers[buffer].tile);
                    // A fetch spreads the one value of a row over the lanes.
                    let spread = sizes.last() == Some(&1) && longest > Some(&1);
                    if part.is_none() && short(&sizes) && !spread && !padded[buffer] {
                        padded[buffer] = true;
                        grown = true;
                    }
                }
            }
            if !grown {
                break;
            }
        }
        for at in 0..self.plan.order.len() {
            let id = self.plan.order[at];
            if walks[id] {
                self.check_rows(id, &padded)?;
            }
        }
        let before: Vec<Dims> = self
            .plan
            .buffers
            .iter()
            .map(|b| sizes_of(&b.tile))
            .collect();
        for buffer in (0..padded.len()).filter(|&buffer| padded[buffer]) {
            self.pad_buffer(buffer, columns)?;
        }
        for id in self.plan.order.iter().copied() {
            let pass = &mut self.plan.passes[id];
            let whole = |buffer: BufferId, part: &mut Option<Window>| {
                if padded[buffer] && part.is_none() {
                    *part = Some(Window::along(0, 0, &before[buffer]));
                }
            };
            for read in &mut pass.reads {
                if let Held::Tile(buffer, part) = &mut read.held {
                    whole(*buffer, part);
                }
            }
            for write in &mut pass.writes {
                whole(write.into, &mut write.part);
            }
        }
        Ok(())
    }

    /// Whether a pass reads a window of rows that are no whole vectors, or
    /// repeats such rows.
    fn starts_short_rows(&self, id: PassId, hardware: &Hardware) -> bool {
        let pass = &self.plan.passes[id];
        let made = &self.at.sizes[id].0;
        let cut = |(buffer, window): (BufferId, Option<Window>)| {
            let Some(window) = &window else {
                return false;
            };
            let row = window.count.last().copied().unwrap_or(1);
            let gaps = gaps(&sizes_of(&self.plan.buffers[buffer].tile), window);
            gaps.is_some_and(|(_, run)| run == row) && row % hardware.array[1] != 0
        };
        // The accumulator folds lane by lane, whatever lies in the others.
        let folds = |op: &PassOp| op.placed == Placed::Accumulator;
        if pass.ops.iter().any(folds) {
            return false;
        }
        let repeats = |(at, op): (usize, &PassOp)| {
            let TileOp::Op(id) = op.what else {
                return false;
            };
            let kind = &self.way.draft.program[id].kind;
            let short = |&operand: &Operand| {
                repeats_padded(&self.sizes_at(pass, made, operand), &made[at], hardware)
            };
            kind.elementwise() && op.operands.iter().any(short)
        };
        pass.units.vector
            && pass.units.product.is_none()
            && (tiles(pass).any(cut) || pass.ops.iter().enumerate().any(repeats))
    }

    /// Refuses a pass on padded rows that does more than compute elementwise on
    /// rows of one length.
    fn check_rows(&self, id: PassId, padded: &[bool]) -> Result<(), Refusal> {
        let program = &self.way.draft.program;
        let pass = &self.plan.passes[id];
        let made = &self.at.sizes[id].0;
        let mut rows: Vec<i64> = vec![];
        let mut note = |sizes: &Dims| {
            let row = sizes.last().copied().unwrap_or(1);
            let long = sizes.iter().product::<i64>() > 1;
            if long && !rows.contains(&row) {
                rows.push(row);
            }
            long
        };
        for (at, read) in pass.reads.iter().enumerate() {
            if matches!(read.held, Held::Tile(..)) {
                note(&self.sizes_at(pass, made, Operand::Read(at as u8)));
            }
        }
        for (at, op) in pass.ops.iter().enumerate() {
            if !note(&made[at]) {
                continue;
            }
            let walks = match op.what {
                TileOp::Op(op) => match &program[op].kind {
                    OpKind::Clone { .. } => {
                        let format = program[op].args.get("memory_format");
                        matches!(format, Arg::Torch { name, .. } if name.ends_with("contiguous_format"))
                    }
                    kind => kind.elementwise() || *kind == OpKind::Cast,
                },
                TileOp::Resize(op, _) => program[op].kind != OpKind::Expand,
                TileOp::View(_)
                | TileOp::Add
                | TileOp::Multiply
                | TileOp::Scale(_)
                | TileOp::Reciprocal => true,
                _ => false,
            };
            if !walks {
                // An op with several results goes by the first of more elements.
                let part = op.what.op().and_then(|id| {
                    let results = program[id].results.iter();
                    let long = |&&v: &&ValueId| self.sizes(v).iter().product::<i64>() > 1;
                    results.filter(|_| program[id].results.len() > 1).find(long)
                });
                let name = match part {
                    Some(&value) => program.values[value].name.to_string(),
                    None => op_names(program, self.plan, pass).swap_remove(at),
                };
                return Err(Refusal::limit(format!(
                    "{name} computes on rows of other than whole vectors, not elementwise; {ROWS}"
                )));
            }
        }
        if rows.iter().any(|&row| row > 1) {
            // One value per row is spread over the lanes.
            rows.retain(|&row| row > 1);
        }
        if rows.len() > 1 {
            rows.sort();
            return Err(Refusal::limit(format!(
                "a pass computes on rows of {rows:?} elements, not whole vectors; {ROWS}"
            )));
        }
        for write in &pass.writes {
            if let Some(window) = write.part.filter(|_| !padded[write.into]) {
                let buffer = &self.plan.buffers[write.into];
                return Err(Refusal::limit(format!(
                    "a pass writes {} into {}'s {}; {ROWS}",
                    tuple(&window.count),
                    buffer.name.text(program),
                    tuple(&sizes_of(&buffer.tile))
                )));
            }
        }
        Ok(())
    }

    /// Whether the product of a pass is computed from this read.
    fn feeds_product(&self, pass: &Pass, read: usize) -> bool {
        let read = Operand::Read(read as u8);
        let product = self.way.matrix.as_ref().and_then(|matrix| {
            let mut ops = pass.ops.iter();
            ops.position(|op| op.what.op() == Some(matrix.op))
        });
        // Only views and what the unit decodes stand in front of it.
        product.is_some_and(|at| pass.ops[..=at].iter().any(|op| op.operands.contains(&read)))
    }

    /// Refuses a pass that fetches a tile of a dtype the unit does not decode.
    fn check_fetches(&self, hardware: &Hardware) -> Result<(), Refusal> {
        let values = &self.way.draft.program.values;
        // A number the host reads.
        let counts = self.plan.sparse.and_then(|sparse| sparse.counts);
        for &id in &self.plan.order {
            let pass = &self.plan.passes[id];
            for (at, read) in pass.reads.iter().enumerate() {
                // The other units decode what they read by themselves.
                let own = pass.units.product.is_some() && self.feeds_product(pass, at);
                if !pass.units.vector || own {
                    continue;
                }
                if let Held::Tile(buffer, _) = read.held {
                    if Some(buffer) == counts {
                        continue;
                    }
                    let (name, stored) = match read.value {
                        Some(value) => (&*values[value].name, values[value].stored_as),
                        None => ("a running sum", self.plan.buffers[buffer].stored_as),
                    };
                    hardware.check_fetch("a pass", name, stored.name())?;
                }
            }
        }
        Ok(())
    }

    /// Lengthens the rows of a tile to whole vectors: a load fills them up, and
    /// a store leaves the rest out.
    fn pad_buffer(&mut self, id: BufferId, columns: i64) -> Result<(), Refusal> {
        let program = &self.way.draft.program;
        let writer = |plan: &Plan| {
            let writes = |&&pass: &&PassId| plan.passes[pass].writes.iter().any(|w| w.into == id);
            plan.order.iter().rev().find(writes).copied()
        };
        let writer = writer(self.plan);
        let buffer = &mut self.plan.buffers[id];
        let whole = Window::along(0, 0, &sizes_of(&buffer.tile));
        let row = whole.count.last().copied().unwrap_or(1);
        let width = ceil(row, columns) * columns;
        let old = buffer.tile;
        if let Some(last) = buffer.tile.last_mut() {
            last.size = width;
        }
        if let (Some(store), Some(writer)) = (buffer.store.take(), writer) {
            buffer.name.suffix = Some("rows");
            self.plan.passes[writer].stores.push(PartCopy {
                buffer: id,
                part: whole,
                copy: DmaCopy {
                    tile: Some(old),
                    ..store
                },
            });
        }
        let Some(load) = &mut self.plan.buffers[id].load else {
            return Ok(());
        };
        let refusal = || {
            Refusal::unbuilt(format!(
                "{}: a load of part of its input's rows into rows padded to whole vectors is not built",
                load.name.text(program)
            ))
        };
        let moves = &load.moves;
        let shape = program.shape(program.inputs[load.tensor]);
        let shape: Dims = Few::collect(shape.iter().copied())?;
        let seen = moves
            .window
            .map_or(moves.seen_as.unwrap_or(shape), |window| window.count);
        let landed = moves.landed.unwrap_or(old);
        let from = |dim: usize| moves.order.map_or(dim, |order| order[dim]);
        // Dims of one element behind the last long one are no rows.
        let last = landed.iter().rposition(|dim| dim.size > 1);
        let last = match moves.landed {
            Some(_) if row > 1 => last,
            _ => landed.len().checked_sub(1),
        };
        let Some(last) = last.filter(|&last| {
            moves.pad.is_none()
                && landed[last].size == row
                && from(last) + 1 == seen.len()
                && seen[from(last)] == row
        }) else {
            return Err(refusal());
        };
        let bounds = Few::collect((0..landed.len()).map(|dim| seen[from(dim)]))?;
        load.moves.pad = Some(Pad {
            before: Few::collect((0..landed.len()).map(|_| 0))?,
            bounds,
            fill: 0.,
        });
        if let Some(landed) = &mut load.moves.landed {
            landed[last].size = width;
        }
        Ok(())
    }

    /// Refuses a pass that reads a window with gaps between its rows in a way
    /// that only the main fetch can, or it neither.
    fn check_gaps(&self, hardware: &Hardware) -> Result<(), Refusal> {
        const UNITS: &str = "only fetch 0 of a vector pass that pools nothing reads a pitched window. Hardware limit: fetches 1 and 2 have no slice fields and walk dense rows whose strides are running products of one 8-bit vector_fetch_1/2_stride, so they skip part of a row only when its run is one vector (RTL src/vector_unit/VectorFetch.h:170-171, 256-266, 480-516; src/Params.h vector_fetch_1/2_stride); the toolchain refuses even that one (toolchain/VectorOps.h:52-56, 99-103). Toolchain limit: a pool reads its input as dense rows (toolchain/Pooling.h sets no fetch 0 window), and fetch 0 streams the first op's first operand, or an add's or a mul's second when only that one is pitched (toolchain/Common.h:972-990)";
        const PITCH: &str = "hardware limit: fetch 0 steps its rows in whole vectors of OC_DIMENSION lanes, so a pitched window's pitch is whole vectors (RTL src/vector_unit/VectorFetch.h:170-171, 256-266)";
        const RUN: &str = "toolchain limit: fetch 0 reads a pitched window as a run within each of its rows (toolchain/Common.h, set_fetch_0_window)";
        let program = &self.way.draft.program;
        for &id in self.plan.order.iter() {
            let pass = &self.plan.passes[id];
            if !pass.units.vector {
                continue;
            }
            for (at, read) in pass.reads.iter().enumerate() {
                let Held::Tile(buffer, Some(window)) = &read.held else {
                    continue;
                };
                if self.feeds_product(pass, at) {
                    continue;
                }
                let tile = sizes_of(&self.plan.buffers[*buffer].tile);
                let found = gaps(&tile, window);
                let Some((pitch, run)) = found.filter(|_| !fills_rows(&tile, window, hardware))
                else {
                    continue;
                };
                let steps = steps(program, pass);
                let read = |step: &Step| {
                    step.operands
                        .iter()
                        .filter(|&&s| s == Source::Read(at))
                        .count()
                };
                let reader = steps.iter().find(|step| read(step) > 0);
                let once = steps.iter().map(read).sum::<usize>() == 1;
                let refuse = |why: &str| {
                    let names = op_names(program, self.plan, pass);
                    let name = reader.map_or("", |step| &names[step.place]);
                    Err(Refusal::limit(format!(
                        "{name} reads a pitched window of {} ({} of {}); {why}",
                        self.plan.buffers[*buffer].name.text(program),
                        tuple(&window.count),
                        tuple(&tile)
                    )))
                };
                let product = pass.ops.iter().any(|op| match op.what.op() {
                    Some(op) => self.way.matrix.as_ref().is_some_and(|m| m.op == op),
                    None => false,
                });
                if !once
                    || product
                    || main_stream(&steps, |read| self.has_gaps(pass, read)) != Some(at)
                {
                    return refuse(UNITS);
                }
                if pitch % hardware.array[1] != 0 {
                    return refuse(PITCH);
                }
                if Some(&run) != window.count.last() {
                    return refuse(RUN);
                }
            }
        }
        Ok(())
    }
    fn has_gaps(&self, pass: &Pass, read: usize) -> bool {
        match &pass.reads[read].held {
            Held::Tile(buffer, Some(window)) => {
                gaps(&sizes_of(&self.plan.buffers[*buffer].tile), window).is_some()
            }
            _ => false,
        }
    }
}

/// Whether a window is a whole tile but for what fills its rows up to whole
/// vectors, which every fetch may read along.
fn fills_rows(tile: &Dims, window: &Window, hardware: &Hardware) -> bool {
    let columns = hardware.array[1];
    let Some((&row, others)) = window.count.split_last() else {
        return false;
    };
    window.start.iter().all(|start| *start == Start::default())
        && window.step.iter().all(|&step| step == 1)
        && tile[..others.len()] == *others
        && tile.last() == Some(&(ceil(row, columns) * columns))
}

fn made_one(sizes: &Dims) -> bool {
    sizes.iter().product::<i64>() == 1
}

/// The sizes of what a built op makes of a tile.
fn made_by(what: &TileOp, from: &Dims) -> Result<Dims, Refusal> {
    match what {
        TileOp::View(sizes) | TileOp::Dense(sizes) => Ok(*sizes),
        TileOp::Reduce { dims, keep, .. } => {
            let sizes = from.iter().enumerate().filter_map(|(dim, &size)| {
                match (dims.contains(&dim), keep) {
                    (false, _) => Some(size),
                    (true, true) => Some(1),
                    (true, false) => None,
                }
            });
            Few::collect(sizes)
        }
        _ => Ok(*from),
    }
}

/// The units of a pass on a product, as a refusal lists them.
fn unit_names(product: ProductUnit, vector: bool) -> String {
    let product = match product {
        ProductUnit::Array => "matrix",
        ProductUnit::MatrixVector => "mvm",
    };
    match vector {
        true => format!("('{product}', 'vector')"),
        false => format!("('{product}',)"),
    }
}

/// The buffers a pass reads and writes, with the part it takes.
fn tiles(pass: &Pass) -> impl Iterator<Item = (BufferId, Option<Window>)> + '_ {
    let reads = pass.reads.iter().filter_map(|read| match read.held {
        Held::Tile(buffer, part) => Some((buffer, part)),
        Held::Input(_) => None,
    });
    let tables = pass.scratch.iter().map(|&(_, buffer)| (buffer, None));
    reads
        .chain(pass.writes.iter().map(|w| (w.into, w.part)))
        .chain(tables)
}

/// The ops of a pass as the main fetch sees them, views left out.
fn steps(program: &Program, pass: &Pass) -> Vec<Step> {
    let mut steps: Vec<Step> = vec![];
    let mut makes: Vec<Source> = vec![];
    for (place, op) in pass.ops.iter().enumerate() {
        let from = |operand: &Operand| match *operand {
            Operand::Read(read) => Source::Read(read.into()),
            Operand::Made { op, .. } => makes[usize::from(op)],
            Operand::None => Source::None,
        };
        let role = match op.what {
            TileOp::View(_) | TileOp::Resize(..) => {
                makes.push(op.operands.first().map_or(Source::None, from));
                continue;
            }
            TileOp::Add | TileOp::Multiply => Role::Sums,
            TileOp::Op(id) => Role::of(&program[id].kind),
            _ => Role::Other,
        };
        let operands = op.operands.iter().map(from).collect();
        makes.push(Source::Made(steps.len()));
        steps.push(Step {
            place,
            role,
            operands,
        });
    }
    steps
}
