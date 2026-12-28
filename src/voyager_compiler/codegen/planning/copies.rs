//! What goes between DRAM and the tiles: loads, stores, and the pieces of cats.
use super::draft::{whole, Draft, Open, Spans};
use super::kernel::{invalid, From, Operand, Step};
use super::moves::{strides, window, Copy, Run, Taken};
use super::refusal::Refusal;
use crate::codegen::axes::{Dims, Factor};
use crate::codegen::ir::module::ValueId;
use crate::codegen::ir::views::has_view;
use crate::codegen::plan::{
    ceil, BufferId, Condition, Dim, DmaCopy, Few, Held, Loops, Moves, PartCopy, PassId, Place,
    Steps, Test, Tile, Window, Write,
};

/// A cat, whose pieces lie one behind the other along a dim.
pub struct Cat {
    pub value: ValueId,
    pub joined: usize,
    /// Where each piece starts, and behind that where the last ends.
    pub starts: Vec<i64>,
    /// The results of the kernel that it is; none if it lies in a buffer.
    pub results: Vec<usize>,
}

impl Draft<'_> {
    /// The buffer of a loaded tile, made when it is first read.
    pub fn load(&mut self, nth: usize) -> Result<BufferId, Refusal> {
        if let Some(&buffer) = self.loads.get(&nth) {
            return Ok(buffer);
        }
        let load = &self.kernel.loads[nth];
        let mut dims = load.access.dims.iter();
        let is_stack = |dim: &Vec<Run>| {
            let factors: Vec<_> = dim.iter().map(|run| run.factor).collect();
            self.tiled.stack(&factors).is_some()
        };
        if let Some(dim) = dims.position(is_stack) {
            return self.load_stack(nth, dim);
        }
        let input = self.kernel.inputs[load.input];
        let (mut tile, own) = self.tile_loaded(load)?;
        let ahead = self
            .short_row(&load.access.factors())
            .map_or(0, |(ahead, _)| ahead);
        let apart = load
            .apart
            .get(ahead.wrapping_sub(1))
            .and_then(Option::as_ref);
        let copy = match apart {
            Some(access) => &access.load(self.kernel.module.shape(input))?,
            None => &load.copy,
        };
        let mut moves = Moves {
            landed: copy.block(self.tiled)?,
            ..copy.moves
        };
        if own.is_some() && moves.landed.is_some() {
            return Err(Refusal::unbuilt("short rows that a load regroups"));
        }
        if let Some(reach) = &load.reach {
            let mut pad = copy.pad;
            let mut pitch = Few::collect(tile.iter().map(|dim| dim.size))?;
            for (side, &dim) in reach.dims.iter().enumerate() {
                let made = self.tiled.dim(&reach.made[side]);
                pitch[dim] = made.size * reach.taps.stride[side];
                pad.before[dim] += reach.taps.padding[side];
                tile[dim] = Dim {
                    size: reach.size(side, self.tiled),
                    ..made
                };
            }
            pad.fill = reach.fill;
            (moves.pitch, moves.pad) = (Some(pitch), Some(pad));
        }
        // The load leaves the padding as it is: nothing takes over what is made of it.
        let landed = own.map(|own| {
            let mut landed = tile;
            let sizes = landed.iter_mut().zip(own.count.iter());
            sizes.for_each(|(dim, &count)| dim.size = count);
            landed
        });
        let dims = load.access.factors();
        self.start_at_first(copy.regrouped.as_ref().unwrap_or(&dims), &mut moves)?;
        let spans = self.spans_of(&dims)?;
        let mut on = Steps::default();
        self.within(&spans, &mut on)?;
        let copy = DmaCopy {
            tensor: load.input,
            tile: landed,
            longest_run: self.kernel.input_runs.get(load.input).copied().flatten(),
            strides: copy.strides,
            moves,
            on,
            ..DmaCopy::default()
        };
        // Both operands of `y @ y` can be the same block on every step.
        let mut known = (0..nth).filter_map(|other| self.loads.get(&other));
        let known = known.find(|&&buffer| {
            let held = &self.plan.buffers[buffer];
            let own = held.load.map(|own| DmaCopy {
                is_staged: false,
                ..own
            });
            load.reach.is_none() && held.tile == tile && own == Some(copy)
        });
        if let Some(&buffer) = known {
            self.loads.insert(nth, buffer);
            return Ok(buffer);
        }
        let buffer = self.add_buffer(input, tile, Loops::default(), spans)?;
        self.plan.buffers[buffer].load = Some(copy);
        self.own.extend(own.map(|own| (buffer, own)));
        self.loads.insert(nth, buffer);
        Ok(buffer)
    }

    /// Stores a result from a tile that has it as the tensor does.
    pub fn store_as_it_lies(
        &mut self,
        tensor: usize,
        buffer: BufferId,
        pass: PassId,
    ) -> Result<(), Refusal> {
        let result = &self.kernel.results[tensor];
        let shape = self.kernel.module.shape(result.value);
        let copy = Copy {
            strides: Few::collect(strides(shape))?,
            ..Copy::default()
        };
        let mut copy = DmaCopy {
            tensor,
            ..self.stored(buffer, copy)?
        };
        self.start_at_first(&result.dims, &mut copy.moves)?;
        self.add_store(buffer, Some(pass), copy, None)
    }

    /// Brings a tile that has a share of each part of a stack: each by a copy of its own.
    fn load_stack(&mut self, nth: usize, dim: usize) -> Result<BufferId, Refusal> {
        let load = &self.kernel.loads[nth];
        let dims = load.access.factors();
        let is_plain = load.copy.regrouped.is_none() && load.reach.is_none();
        let (Some(axis), true) = (self.tiled.stack(&dims[dim]), is_plain) else {
            return Err(Refusal::unbuilt("a stack that a load regroups"));
        };
        let tile: Tile = Few::collect(dims.iter().map(|dim| self.tiled.dim(dim)))?;
        let input = self.kernel.inputs[load.input];
        let buffer = self.add_buffer(input, tile, Loops::default(), Spans::default())?;
        let steps = self.plan.count(self.tiled.loops(&dims[dim]));
        // The elements that lie inside of the axis.
        let whole: i64 = load.access.dims[dim].iter().map(|run| run.count).product();
        let inner = whole / self.tiled.axes.axes[axis].length;
        let mut seen = load.copy.moves.seen_as;
        let shape = self.kernel.module.shape(input);
        let sizes = seen.get_or_insert(Few::collect(shape.iter().copied())?);
        let into = load.copy.moves.order.map_or(dim, |order| order[dim]);
        for (part, start) in self.tiled.axes.parts(axis) {
            let (start, count) = (start * inner, self.tiled.axes.axes[part].length * inner);
            let mut own = tile;
            own[dim].size = count / steps;
            let mut held = window(own.iter().map(|dim| Taken {
                start: 0,
                count: dim.size,
                step: 1,
                is_whole: false,
            }))?;
            held.start[dim].at = start / steps;
            let mut moves = load.copy.moves;
            let taken = moves
                .window
                .get_or_insert(window(sizes.iter().map(|&count| Taken {
                    start: 0,
                    count,
                    step: 1,
                    is_whole: true,
                }))?);
            taken.start[into].at += start;
            taken.count[into] = count;
            let copy = DmaCopy {
                tensor: load.input,
                strides: load.copy.strides,
                moves,
                tile: Some(own),
                on: self.first(&own, &Spans::default())?,
                ..DmaCopy::default()
            };
            let part = held;
            self.parts.push(PartCopy { buffer, part, copy });
        }
        self.loads.insert(nth, buffer);
        Ok(buffer)
    }

    /// Refuses a copy of a block of these dims whose loops go another way than its places.
    fn check_way(&self, block: &Dims) -> Result<(), Refusal> {
        match block.iter().all(|dim| self.tiled.goes_along(dim)) {
            true => Ok(()),
            false => Err(Refusal::unbuilt("loops that go another way than a copy")),
        }
    }

    /// Has the first step that has a block of these dims copy the first one: the
    /// index of a loop that has steps of other parts too counts those ahead of it.
    pub fn start_at_first(&self, block: &Dims, moves: &mut Moves) -> Result<(), Refusal> {
        self.check_way(block)?;
        let ahead: Vec<i64> = block.iter().map(|dim| self.tiled.ahead(dim)).collect();
        if ahead.iter().all(|&ahead| ahead == 0) {
            return Ok(());
        }
        if moves.pad.is_some() {
            return Err(Refusal::unbuilt("a padded copy of a part of a loop"));
        }
        let none = || Few::collect(ahead.iter().map(|_| 0));
        let mut place = match moves.place {
            Some(place) => place,
            None => Place {
                start: none()?,
                whole: none()?,
            },
        };
        for (dim, ahead) in ahead.into_iter().enumerate() {
            place.start[moves.order.map_or(dim, |order| order[dim])] -= ahead;
        }
        moves.place = Some(place);
        Ok(())
    }

    /// Stores a value from its tile as each result it is; `pass` has made it.
    pub fn store(&mut self, value: ValueId, pass: Option<PassId>) -> Result<(), Refusal> {
        let buffer = self.tile(value)?;
        let results = self.kernel.results.iter().enumerate();
        for (tensor, result) in results.filter(|(_, result)| result.from == From::Made(value)) {
            let (_, order) = result.access.here(self.tiled).permuted();
            if let (false, Some(pass)) = (self.units.stores_order(&order), pass) {
                self.permuted.push((tensor, pass));
                continue;
            }
            let ahead = self
                .short_row(self.kernel.tile_dims(value))
                .map_or(0, |(ahead, _)| ahead);
            let access = match ahead.checked_sub(1) {
                None => &result.access,
                Some(nth) => {
                    let apart = self.kernel.stored_apart[tensor].get(nth);
                    let apart = apart.and_then(Option::as_ref);
                    apart.ok_or_else(|| Refusal::unbuilt("a result with its rows apart"))?
                }
            };
            let copy = access.store(self.kernel.module.shape(result.value), None)?;
            let block = copy.regrouped.clone();
            self.check_way(block.as_ref().unwrap_or(self.kernel.tile_dims(value)))?;
            let copy = DmaCopy {
                tensor,
                longest_run: self.kernel.longest_runs.get(tensor).copied().flatten(),
                ..self.stored(buffer, copy)?
            };
            self.store_taken(buffer, pass, copy, block.as_ref(), result)?;
        }
        Ok(())
    }

    /// Stores what an operand takes of a buffer's tile, by a copy that does the moves
    /// behind it, of a block of these dims.
    pub fn store_taken(
        &mut self,
        buffer: BufferId,
        pass: Option<PassId>,
        copy: DmaCopy,
        block: Option<&Dims>,
        operand: &Operand,
    ) -> Result<(), Refusal> {
        let dims = operand
            .from
            .made()
            .map(|value| self.kernel.tile_dims(value));
        let taken = operand
            .taken
            .iter()
            .flatten()
            .zip(dims.into_iter().flatten());
        let is_cut = |(taken, dim): &(&Taken, &Vec<Factor>)| self.is_on_some_steps(taken, dim);
        let mut cut = taken.enumerate().filter(|(_, own)| is_cut(own));
        match (cut.next(), cut.next()) {
            (None, _) => self.add_store(buffer, pass, copy, self.taken(operand).as_deref()),
            (Some((dim, _)), None) => self.store_slice(buffer, pass, copy, block, operand, dim),
            _ => Err(Refusal::unbuilt("a store of a slice of two cut dims")),
        }
    }

    /// The store of a buffer's tile, by a copy that does the moves behind it.
    pub fn stored(&self, buffer: BufferId, copy: Copy) -> Result<DmaCopy, Refusal> {
        let own = self.plan.buffers[buffer].tile;
        let block = copy.block(self.tiled)?;
        let mut moves = copy.moves;
        if let Some(dims) = &copy.regrouped {
            self.start_at_first(dims, &mut moves)?;
        }
        let mut on = self.last(self.ready[buffer])?;
        self.within(&self.spans[buffer], &mut on)?;
        Ok(DmaCopy {
            strides: copy.strides,
            moves,
            tile: block.filter(|block| *block != own),
            on,
            ..DmaCopy::default()
        })
    }

    /// Stores a slice of a value along a dim that the loops cut: each step what its
    /// tile has of it. That is all of the tile, but on the first and the last step.
    pub fn store_slice(
        &mut self,
        buffer: BufferId,
        pass: Option<PassId>,
        copy: DmaCopy,
        block: Option<&Dims>,
        result: &Operand,
        dim: usize,
    ) -> Result<(), Refusal> {
        let uneven = || Refusal::unbuilt("a store of such a slice of a cut dim");
        let From::Made(value) = result.from else {
            return Err(uneven());
        };
        let own = &self.kernel.tile_dims(value)[dim];
        let taken = result.taken.as_deref().unwrap_or_default();
        let Taken {
            start, count, step, ..
        } = taken[dim];
        let shape = self.kernel.tile_shape(value);
        let mut place = result.access.place_of(shape, dim);
        // One dim of the result can hold the slice and the dims inside of it.
        let mut around = None;
        // A single element has no dim there.
        if place.is_none() && count > 1 {
            let size = self.tiled.size(own);
            let (at, inside) = result.access.place_around(shape, dim).ok_or_else(uneven)?;
            if start % size != 0 || count % size != 0 {
                return Err(uneven());
            }
            let dims = &self.kernel.tile_dims(value)[dim..=dim + inside];
            let elements: i64 = shape[dim + 1..=dim + inside].iter().product();
            around = Some((self.tiled.dim(&dims.concat()), elements));
            place = Some(at);
        }
        let is_even = step == 1 && self.tiled.span(own).is_none();
        if !is_even || self.own.contains_key(&buffer) {
            return Err(uneven());
        }
        let (loops, size, end) = (self.tiled.loops(own), self.tiled.size(own), start + count);
        let (first, last) = (start / size, (end - 1) / size);
        // The elements of the tile, and the first and the last step that stores so many.
        let mut parts = vec![];
        if first == last {
            parts.push((start - first * size, count, first, last));
        } else {
            let (whole, behind) = (ceil(start, size), end / size);
            if whole > first {
                parts.push((start % size, size - start % size, first, first));
            }
            if behind > whole {
                parts.push((0, size, whole, behind - 1));
            }
            if behind * size < end {
                parts.push((0, end % size, last, last));
            }
        }
        for (from, count, first, last) in parts {
            let mut part = self.part(buffer, taken)?;
            (part.start[dim].at, part.count[dim]) = (from, count);
            let (mut tile, mut moves) = (copy.tile, copy.moves);
            if let Some(place) = place {
                let own = tile.get_or_insert(self.plan.buffers[buffer].tile);
                let mut at = first * size + from - start - first * count;
                match around {
                    Some((all, elements)) => (own[place], at) = (all, -start * elements),
                    None => (own[place].size, own[place].loops) = (count, loops),
                }
                let none = || Few::collect(own.iter().map(|_| 0));
                // A piece of a cat has a place already.
                let mut lies = match moves.place {
                    Some(place) => place,
                    None => Place {
                        start: none()?,
                        whole: none()?,
                    },
                };
                // `start_at_first` can have counted the steps ahead of the slice.
                at += block.map_or(0, |dims| self.tiled.ahead(&dims[place]));
                // The block of a step starts so many blocks into the tensor.
                let into = copy.moves.order.map_or(place, |order| order[place]);
                lies.start[into] += at;
                moves.place = Some(lies);
            }
            let mut on = copy.on;
            for test in match first == last {
                true => vec![Test::Is(first)],
                false => vec![Test::Above(first - 1), Test::Below(last + 1)],
            } {
                on.push(Condition { loops, test })?;
            }
            let copy = DmaCopy {
                moves,
                tile,
                on,
                ..copy
            };
            self.stores.push((pass, PartCopy { buffer, part, copy }));
        }
        Ok(())
    }

    /// Has a tile stored, or a part of it. A buffer has one store of its own.
    pub fn add_store(
        &mut self,
        buffer: BufferId,
        pass: Option<PassId>,
        mut copy: DmaCopy,
        taken: Option<&[Taken]>,
    ) -> Result<(), Refusal> {
        let held = &self.plan.buffers[buffer];
        let own = self.own.get(&buffer).copied();
        let is_free = held.store.is_none() && held.load.is_none() && own.is_none();
        if taken.is_none() && is_free {
            self.plan.buffers[buffer].store = Some(copy);
            return Ok(());
        }
        let part = match (taken, own) {
            (Some(taken), _) => self.part(buffer, taken)?,
            (None, Some(own)) => own,
            (None, None) => whole(&held.tile)?,
        };
        if let (Some(own), None) = (own, &copy.tile) {
            if own.count.len() != copy.strides.len() {
                return Err(Refusal::unbuilt("short rows that a store joins"));
            }
            let mut tile = held.tile;
            for (dim, &size) in tile.iter_mut().zip(own.count.iter()) {
                dim.size = size;
            }
            copy.tile = Some(tile);
        }
        // The padding behind short rows is not the result's: a copy cannot join them.
        let sizes = |tile: &Tile| -> Vec<i64> { tile.iter().map(|dim| dim.size).collect() };
        let held = sizes(&self.plan.buffers[buffer].tile);
        let moved = copy.tile.as_ref().map_or(held.clone(), sizes);
        let own = part.count.iter().zip(part.step.iter());
        let own = own.zip(strides(&held));
        let own: Vec<_> = own.map(|((&n, step), apart)| (n, step * apart)).collect();
        if !has_view(&own, &moved) {
            return Err(Refusal::unbuilt("short rows that a store joins"));
        }
        self.stores.push((pass, PartCopy { buffer, part, copy }));
        Ok(())
    }

    /// How the pieces of a cat come together: in the results that it is, or, if anything
    /// else reads it, in a buffer.
    pub fn cat(&self, step: &Step) -> Result<Cat, Refusal> {
        let module = self.kernel.module;
        let op = &module[step.op];
        let value = op.results[0];
        let shape = module.shape(value);
        let dim: i64 = op.arg("dim").map_err(invalid)?;
        let joined = dim.rem_euclid(shape.len() as i64) as usize;
        let mut starts = vec![0];
        for (_, piece) in op.named_values() {
            starts.push(starts[starts.len() - 1] + module.shape(piece)[joined]);
        }
        let is_whole = |result: &Operand| {
            let access = &result.access;
            let is_all = result.taken.is_none() && access.repeats_nothing();
            is_all && access.keeps_order() && module.shape(result.value) == shape
        };
        let results = self.kernel.results.iter().enumerate();
        let own = results.filter(|(_, result)| result.from == From::Made(value));
        let mut results: Vec<usize> = vec![];
        let mut are_whole = true;
        for (tensor, result) in own {
            are_whole &= is_whole(result);
            results.push(tensor);
        }
        if !are_whole || Some(&results.len()) < self.kernel.reads.get(&value) {
            results.clear();
        }
        Ok(Cat {
            value,
            joined,
            starts,
            results,
        })
    }

    /// The buffer of a cat, and the part of its tile that each piece is.
    pub fn cat_buffer(
        &mut self,
        cat: &Cat,
        step: &Step,
    ) -> Result<(BufferId, Vec<Window>), Refusal> {
        let is_made = |piece: &&Operand| piece.from.made().is_some();
        if self.kernel.split.contains_key(&cat.value) {
            return Err(Refusal::unbuilt("such a slice of a cat on chip"));
        }
        let dims = &self.kernel.dims[&cat.value];
        let (tile, own) = self.tile_for(cat.value, dims)?;
        let is_apart = own.is_some_and(|own| own.count.len() != dims.len());
        let mut made = step.operands.iter().filter(is_made);
        let mut repeated = step.operands.iter();
        let is_cut = !self.tiled.loops(&dims[cat.joined]).is_empty();
        if is_apart || own.is_some() && made.next().is_some() {
            return Err(Refusal::unbuilt("short rows of a cat"));
        }
        if repeated.any(|piece| match piece.from {
            From::Load(_) => !piece.access.repeats_nothing(),
            From::Made(_) => is_cut,
            _ => true,
        }) {
            return Err(Refusal::unbuilt("a piece of a cat that is repeated"));
        }
        let sizes = self.sizes(dims);
        // A tile that cuts the joined dim is a part of one piece, on the steps of that. Else
        // all pieces are there on the steps of the cat.
        let spans = match is_cut {
            true => Spans::default(),
            false => self.spans_of(dims)?,
        };
        let into = self.add_buffer(cat.value, tile, Loops::default(), spans)?;
        self.own.extend(own.map(|own| (into, own)));
        let parts = cat.starts.windows(2).map(|ends| {
            window(sizes.iter().enumerate().map(|(dim, &size)| {
                let is_part = dim == cat.joined && !is_cut;
                let (start, count) = match is_part {
                    true => (ends[0], ends[1] - ends[0]),
                    false => (0, size),
                };
                Taken {
                    start,
                    count,
                    step: 1,
                    is_whole: false,
                }
            }))
        });
        Ok((into, parts.collect::<Result<_, _>>()?))
    }

    /// Ends a pass that writes a computed piece into its part of the tile of a cat, which is
    /// there on the steps of all its pieces. A tile that cuts the joined dim is a part of one
    /// piece, so the steps along that dim do not count.
    pub fn write_piece(
        &mut self,
        open: &mut Open,
        cat: &Cat,
        into: BufferId,
        part: Window,
    ) -> Result<(), Refusal> {
        let tile = self.plan.buffers[into].tile;
        // Also a piece that is the same on every step goes to another place.
        let loops = |all: Loops, dim: &Dim| all.with(dim.loops);
        open.follows = tile.iter().fold(open.follows, loops);
        open.narrow(&self.spans[into])?;
        let joined = tile[cat.joined].loops;
        let others = open.spans.iter().filter(|span| !span.loops.meets(joined));
        self.spans[into] = Few::collect(others.copied())?;
        self.plan.passes[open.pass]
            .writes
            .push(Write::new(open.last, into, Some(part)));
        self.ready[into] = self.ready[into].with(open.ready);
        self.end(open)
    }

    /// Has a cat lie in its buffer from here on.
    pub fn hold_cat(&mut self, cat: &Cat, buffer: BufferId) -> Result<(), Refusal> {
        self.tiles.insert(cat.value, buffer);
        let mut results = self.kernel.results.iter();
        if results.any(|result| result.from == From::Made(cat.value)) {
            let pass = self.plan.order.last().copied();
            self.store(cat.value, pass)?;
        }
        Ok(())
    }

    /// Stores a piece of a cat to its place in the results that the cat is.
    pub fn store_piece(&mut self, piece: &Operand, cat: &Cat, nth: usize) -> Result<(), Refusal> {
        let shape = self.kernel.module.shape(cat.value);
        let mut place = Place {
            start: Few::collect(shape.iter().map(|_| 0))?,
            whole: Few::collect(shape.iter().copied())?,
        };
        place.start[cat.joined] = cat.starts[nth];
        let (buffer, copy) = match piece.from {
            From::Made(own) => {
                let short = self.short_row(self.kernel.tile_dims(own));
                if short.is_some_and(|(ahead, _)| ahead > 0) {
                    return Err(Refusal::unbuilt("a piece of a result with its rows apart"));
                }
                let shape = self.kernel.module.shape(piece.value);
                (
                    self.tile(own)?,
                    piece.access.store(shape, Some(&place.whole))?,
                )
            }
            // Its load has done the moves.
            From::Load(load) if piece.access.repeats_nothing() => {
                let strides = Few::collect(strides(&place.whole))?;
                (
                    self.load(load)?,
                    Copy {
                        strides,
                        ..Copy::default()
                    },
                )
            }
            _ => return Err(Refusal::unbuilt("a repeated piece of a result")),
        };
        if copy.moves.seen_as.is_some() {
            return Err(Refusal::unbuilt("a piece of a result in another shape"));
        }
        let copy = Copy {
            moves: Moves {
                place: Some(place),
                ..copy.moves
            },
            regrouped: Some(copy.regrouped.unwrap_or(piece.dims.clone())),
            ..copy
        };
        let block = copy.regrouped.clone();
        let copy = self.stored(buffer, copy)?;
        let pass = self.plan.order.last().copied();
        for &tensor in &cat.results {
            let copy = DmaCopy {
                tensor,
                longest_run: self.kernel.longest_runs.get(tensor).copied().flatten(),
                ..copy
            };
            self.store_taken(buffer, pass, copy, block.as_ref(), piece)?;
        }
        Ok(())
    }

    /// Loads a piece into its part of the tile of a cat: on the steps of the cat, if that is
    /// all there, else on those that have a block of the piece.
    pub fn load_piece(
        &mut self,
        piece: &Operand,
        cat: &Cat,
        buffer: BufferId,
        part: Window,
    ) -> Result<(), Refusal> {
        let From::Load(load) = piece.from else {
            return Err(Refusal::unbuilt("a piece of a cat that no load brings"));
        };
        let load = &self.kernel.loads[load];
        let input = self.kernel.inputs[load.input];
        if self.kernel.stored(input)? != self.kernel.stored(cat.value)? {
            return Err(Refusal::limit("a load does not convert a piece of a cat"));
        }
        let dims = load.access.factors();
        let joined = &self.kernel.dims[&cat.value][cat.joined];
        let spans = match self.tiled.loops(joined).is_empty() {
            true => self.spans[buffer],
            false => self.spans_of(&dims)?,
        };
        let tile = Few::collect(dims.iter().map(|dim| self.tiled.dim(dim)))?;
        let mut moves = Moves {
            landed: load.copy.block(self.tiled)?,
            ..load.copy.moves
        };
        self.start_at_first(load.copy.regrouped.as_ref().unwrap_or(&dims), &mut moves)?;
        let copy = DmaCopy {
            tensor: load.input,
            strides: load.copy.strides,
            longest_run: self.kernel.input_runs.get(load.input).copied().flatten(),
            moves,
            tile: Some(tile),
            on: self.first(&tile, &spans)?,
            ..DmaCopy::default()
        };
        self.parts.push(PartCopy { buffer, part, copy });
        Ok(())
    }

    /// The steps on which a loaded piece is another one.
    pub fn first(&self, tile: &Tile, spans: &Spans) -> Result<Steps, Refusal> {
        let mut follows = Loops::default();
        tile.iter()
            .for_each(|dim| follows = follows.with(dim.loops));
        for span in spans.iter() {
            follows = follows.with(span.loops);
        }
        self.on(follows, Loops::default(), spans)
    }

    /// Has a tile that only the last step of some loops reads made or loaded there.
    pub fn time_tiles(&mut self) -> Result<(), Refusal> {
        for &id in self.plan.order.iter().rev() {
            let made: Vec<BufferId> = self.plan.passes[id].writes.iter().map(|w| w.into).collect();
            let ready = self.last_read(&made);
            if ready.is_empty() {
                continue;
            }
            let pass = &self.plan.passes[id];
            let read = pass.reads.iter().filter_map(|read| match read.held {
                Held::Tile(buffer, _) => Some(buffer),
                Held::Input(_) => None,
            });
            let mut tiles = read.chain(made.iter().copied());
            let follows = |buffer: BufferId| {
                let mut dims = self.plan.buffers[buffer].tile.iter();
                dims.any(|dim| dim.loops.meets(ready)) || !self.spans[buffer].is_empty()
            };
            // The parts of a fold are of several steps.
            let adds_up = pass
                .writes
                .iter()
                .flat_map(|write| &write.part)
                .any(|part| {
                    let mut starts = part.start.iter().filter_map(|start| start.moves);
                    starts.any(|(position, _)| ready.contains(position))
                });
            if adds_up || !self.waits[&id].is_empty() || tiles.any(follows) {
                continue;
            }
            let others = pass.on.iter().filter(|c| !c.loops.meets(ready));
            let last = self.last(ready)?;
            let on = Few::collect(last.iter().chain(others).copied())?;
            self.plan.passes[id].on = on;
            self.waits.insert(id, ready);
        }
        for buffer in 0..self.plan.buffers.len() {
            let on = self.last(self.last_read(&[buffer]))?;
            let is_free = self.spans[buffer].is_empty();
            if let Some(load) = &mut self.plan.buffers[buffer].load.as_mut().filter(|_| is_free) {
                load.on = on;
            }
        }
        Ok(())
    }

    /// The loops on whose last step alone all passes run that read one of these
    /// tiles.
    pub fn last_read(&self, tiles: &[BufferId]) -> Loops {
        let reads = |pass: &&PassId| {
            let mut reads = self.plan.passes[**pass].reads.iter();
            reads.any(|read| matches!(read.held, Held::Tile(tile, _) if tiles.contains(&tile)))
        };
        let mut readers = self.plan.order.iter().filter(reads);
        let first = readers.next().map(|pass| self.waits[pass]);
        let loops = first.unwrap_or_default();
        match readers.all(|pass| self.waits[pass] == loops) {
            true => loops,
            false => Loops::default(),
        }
    }
}
