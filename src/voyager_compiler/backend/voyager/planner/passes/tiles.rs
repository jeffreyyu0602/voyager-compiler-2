//! The buffers that hold a tile each, and how fetches read them (`planner/README.md`,
//! sections 2 and 6).
use super::{Open, Walk};
use crate::backend::voyager::hardware::{
    ceil, FLAT_RANK, MAX_FETCH_GROUPS, MAX_FETCH_STRIDE, TILED_RANK,
};
use crate::backend::voyager::planner::units::Trip;
use crate::codegen::axes::Dims;
use crate::codegen::ir::module::ValueId;
use crate::codegen::plan::{self, Buffer, Few, Held, Placed, Read, Tile, TileOp, Window};
use crate::codegen::planning::draft::{innermost, whole};
use crate::codegen::planning::kernel::{From, Operand, Step};
use crate::codegen::planning::moves::Taken;
use crate::codegen::planning::refusal::Refusal;

impl Walk<'_> {
    /// Permutes what an operand takes of the tile of a value on chip, in a pass of its own.
    pub(super) fn permute(&mut self, value: ValueId, operand: &Operand) -> Result<(), Refusal> {
        if self.permuted(operand).is_some() {
            return Ok(());
        }
        let access = &operand.access;
        if !access.repeats_nothing() || !operand.casts.is_empty() {
            return Err(Refusal::unbuilt("such a permute of a tile on chip"));
        }
        let lanes = self.hardware.lanes;
        let taken = self.taken(operand);
        // A fetch that permutes starts on a vector.
        let is_even = |taken: &Taken| taken.is_whole || taken.start % lanes == 0 && taken.step == 1;
        let is_even = taken.iter().flatten().all(is_even);
        let (dims, order) = access.permuted();
        let (sizes, order) = as_few(&self.sizes(&dims), &order);
        // One more dim for the rows between which there are gaps.
        let buffer = self.tile(value)?;
        let part = taken.map(|taken| self.part(buffer, &taken)).transpose()?;
        let held = self.plan.buffers[buffer].tile;
        let gaps = Rows::of(&held, part, self.hardware.lanes)?.has_gaps;
        let read = order.len() + usize::from(gaps);
        let fits = is_even && self.can_permute(&sizes, &order, read, part.is_some());
        if !fits {
            let from = unpermuted(&sizes, &order);
            return Err(Refusal::limit(format!(
                "no fetch permutes a tile of {from:?} by {order:?}"
            )));
        }
        let open = self.open_permute(value, part, &sizes, order)?;
        self.keep_moved(open, operand)
    }

    /// Copies what an operand takes of the tile of a value into a tile of its own.
    pub(super) fn copy_part(&mut self, operand: &Operand) -> Result<(), Refusal> {
        let is_plain = operand.access.repeats_nothing() && operand.casts.is_empty();
        let Some(value) = operand.from.made().filter(|_| is_plain) else {
            return Err(Refusal::unbuilt("such a part of a tile on chip"));
        };
        self.note_parts(operand, &operand.dims)?;
        let mut open = self.open_pass(Trip::new(), value);
        open.last = self.read(&mut open, operand)?;
        let sizes = self.sizes(&operand.dims);
        self.push_one(&mut open, TileOp::Scale(1.), &sizes, Placed::InputScale)?;
        self.keep_moved(open, operand)
    }

    /// Writes what a pass has moved for an operand into a tile that others can read too.
    fn keep_moved(&mut self, mut open: Open, operand: &Operand) -> Result<(), Refusal> {
        let dims = operand.dims.clone();
        let sizes = self.sizes(&dims);
        self.view(&mut open, &sizes)?;
        if let Some(op) = self.plan.passes[open.pass].ops.last_mut() {
            op.makes = Some(operand.value);
        }
        let own = self.tiles.get(&operand.value).copied();
        let what = open.last;
        self.write_tile(&mut open, operand.value, &dims, what, None)?;
        // The value itself can have a tile too.
        let made = self.tiles.remove(&operand.value);
        self.tiles.extend(own.map(|own| (operand.value, own)));
        let key = (operand.from, operand.access.clone());
        self.permuted.extend(made.map(|made| (key, made)));
        self.end(&open)
    }

    /// Whether a fetch permutes so: sizes and order as `as_few` gives them, and how many
    /// dims it reads.
    fn can_permute(&self, sizes: &[i64], order: &[usize], read: usize, is_part: bool) -> bool {
        let (rank, lanes) = (order.len(), self.hardware.lanes);
        if sizes[rank - 1] % lanes != 0 {
            return false;
        }
        if order[rank - 1] == rank - 1 {
            return read <= FLAT_RANK;
        }
        let swapped = (0..rank - 2).chain([rank - 1, rank - 2]);
        // A part of longer rows has to end on a vector too.
        let strips = match is_part {
            true => lanes,
            false => self.hardware.transpose_rows(),
        };
        let is_swap = order.iter().copied().eq(swapped);
        read <= TILED_RANK && is_swap && sizes[rank - 2] % strips == 0
    }

    /// Opens a pass that permutes a tile or a part of it.
    fn open_permute(
        &mut self,
        value: ValueId,
        part: Option<Window>,
        sizes: &[i64],
        order: Vec<usize>,
    ) -> Result<Open, Refusal> {
        let mut open = self.open_pass(Trip::new(), value);
        let buffer = self.tile(value)?;
        let Buffer {
            tile, stored_as, ..
        } = self.plan.buffers[buffer];
        let name = &self.kernel.module[value].name;
        self.hardware
            .check_fetch(name, "a tile", stored_as.name())?;
        open.follows = tile
            .iter()
            .fold(open.follows, |all, dim| all.with(dim.loops));
        open.ready = self.ready[buffer];
        open.narrow(&self.spans[buffer])?;
        let held = match part {
            Some(part) => Held::Tile(buffer, Some(part)),
            None => self.held(buffer),
        };
        self.load_parts(open.pass, buffer);
        let value = Some(value);
        self.plan.passes[open.pass].reads.push(Read {
            value,
            held,
            padded: None,
        });
        open.last = plan::Operand::Read(0);
        self.view(&mut open, &unpermuted(sizes, &order))?;
        let place = match order.last() == Some(&(order.len() - 1)) {
            true => Placed::None,
            false => Placed::Transpose,
        };
        let permute = TileOp::Permute(Few::collect(order)?);
        self.push_one(&mut open, permute, sizes, place)?;
        Ok(open)
    }

    /// What an on-chip permute has made for an operand.
    pub(super) fn permuted(&self, operand: &Operand) -> Option<Held> {
        let mut known = self.permuted.iter();
        let own =
            known.find(|((from, access), _)| *from == operand.from && *access == operand.access);
        own.map(|&(_, buffer)| self.held(buffer))
    }

    /// What an operand is read from: the tile of a computed value, or the part of it that
    /// the operand takes, or what a permute has made of it.
    pub(super) fn held_of(&self, value: ValueId, operand: &Operand) -> Result<Held, Refusal> {
        if let Some(held) = self.permuted(operand) {
            return Ok(held);
        }
        if !self.keeps_order(operand) {
            return Err(Refusal::unbuilt("a permuted tile that no pass has made"));
        }
        let buffer = self.tile(value)?;
        Ok(match self.taken(operand) {
            None => self.held(buffer),
            Some(taken) => Held::Tile(buffer, Some(self.part(buffer, &taken)?)),
        })
    }

    /// How the elements lie that an operand takes of its tile. None if that is all of one
    /// without padding, or the pass that makes them is still open. `is_spread`: whether the
    /// op repeats each along its rows.
    pub(super) fn rows(&self, operand: &Operand, is_spread: bool) -> Result<Option<Rows>, Refusal> {
        if operand.taken.is_none() && self.short.is_empty() {
            return Ok(None);
        }
        let (tile, part) = match operand.from {
            From::Load(nth) => match self.loads.get(&nth) {
                Some(&buffer) => (
                    self.plan.buffers[buffer].tile,
                    self.own.get(&buffer).copied(),
                ),
                None => self.tile_loaded(&self.kernel.loads[nth])?,
            },
            From::Made(value) if self.tiles.contains_key(&value) => {
                match self.held_of(value, operand)? {
                    Held::Tile(buffer, part) => (self.plan.buffers[buffer].tile, part),
                    Held::Input(_) => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        let lanes = if is_spread { 1 } else { self.hardware.lanes };
        Rows::of(&tile, part, lanes).map(Some)
    }

    /// The dims that an op computes in, ahead of a fold.
    pub(super) fn computed<'s>(&'s self, step: &'s Step) -> &'s Dims {
        let op = &self.kernel.module[step.op];
        let is_fold = matches!(self.kernel.module.fold_of(step.op), Ok(Some(_)));
        match step.operands.first() {
            Some(first) if is_fold || op.results.len() > 1 => &first.dims,
            _ => &self.kernel.dims[&op.results[0]],
        }
    }

    /// Whether only the first fetch reads an operand of an op.
    pub(super) fn has_gaps(&self, step: &Step, operand: &Operand) -> Result<bool, Refusal> {
        if operand.taken.is_none() && self.short.is_empty() {
            return Ok(false);
        }
        let groups = self.groups(operand, &self.sizes(self.computed(step)));
        let is_spread = groups.first().is_some_and(|&(has, _)| !has);
        let rows = self.rows(operand, is_spread)?;
        Ok(rows.is_some_and(|rows| rows.has_gaps))
    }

    /// The dims of an op in groups of neighbours that an operand has, or that a fetch
    /// repeats: whether it has them and how many elements they are, the innermost
    /// first.
    fn groups(&self, operand: &Operand, sizes: &[i64]) -> Vec<(bool, i64)> {
        let mut groups: Vec<(bool, i64)> = vec![];
        let mut add = |has: bool, size: i64| match groups.last_mut() {
            _ if size == 1 => {}
            Some((known, width)) if *known == has => *width *= size,
            _ => groups.push((has, size)),
        };
        let mut own = operand.access.dims.iter().rev();
        for &size in sizes.iter().rev() {
            match own.next().filter(|dim| !dim.is_empty()) {
                None => add(false, size),
                Some(dim) => {
                    for run in dim.iter().rev() {
                        add(!run.is_repeated(), self.tiled.size(&[run.factor]));
                    }
                }
            }
        }
        groups
    }

    /// Notes the rows that no fetch gives an elementwise op end to end: parts of
    /// longer ones, or short ones that are repeated. One element fills a row of any
    /// width (README, Hardware assumptions).
    pub(super) fn note_rows(&mut self, step: &Step) -> Result<(), Refusal> {
        let op = &self.kernel.module[step.op];
        if op.target.is_pool() {
            return Ok(());
        }
        let sizes = self.sizes(self.computed(step));
        let is_constant = |operand: &&Operand| matches!(operand.from, From::Constant(_));
        for operand in step.operands.iter().filter(|operand| !is_constant(operand)) {
            let groups = self.groups(operand, &sizes);
            if groups.len() > MAX_FETCH_GROUPS {
                return Err(Refusal::limit("no fetch repeats so many dims of a tile"));
            }
            // What lies inside a repeated dim, as far as the first of them.
            let around = (1..groups.len()).find(|&nth| !groups[nth].0);
            let repeated = around.map(|nth| groups[..nth].iter().map(|group| group.1).product());
            if let Some(width) = repeated.filter(|width: &i64| width % self.hardware.lanes != 0) {
                self.note_short(&self.computed(step).clone(), width);
            }
            match groups.first() {
                Some(&(false, width)) => {
                    // Rows that lie apart and fill no vector: each element gets its own.
                    let rows = self
                        .rows(operand, true)?
                        .filter(|rows| rows.pitch.is_some());
                    let is_short = |rows: &Rows| rows.length * width % self.hardware.lanes != 0;
                    if rows.as_ref().is_some_and(is_short) {
                        self.note_short(&self.computed(step).clone(), width);
                    }
                }
                _ => self.note_parts(operand, &self.computed(step).clone())?,
            }
        }
        Ok(())
    }

    /// Notes that rows of so many elements are to be padded: the innermost axes of
    /// these dims that are such a row, or that such rows are made of.
    fn note_short(&mut self, dims: &Dims, length: i64) {
        let Some(dim) = innermost(dims) else { return };
        let axes: Vec<usize> = self.tiled.axes.of(dim).collect();
        let (mut row, mut inside) = (None, 1);
        for axis in axes.into_iter().rev() {
            inside *= self.tiled.size_of(axis);
            if length % inside != 0 {
                break;
            }
            row = Some(axis);
            if inside == length {
                break;
            }
        }
        self.found.extend(row);
    }

    /// The same for the rows that a tile holds of an operand, which is read in these dims:
    /// if they do not lie end to end, each has to fill whole vectors.
    fn note_parts(&mut self, operand: &Operand, dims: &Dims) -> Result<(), Refusal> {
        let Some(rows) = self.rows(operand, false)? else {
            return Ok(());
        };
        let last = innermost(dims).and_then(|dim| self.tiled.axes.of(dim).last());
        let row = last.map_or(1, |axis| self.tiled.size_of(axis));
        if rows.length % row != 0 {
            return Err(Refusal::limit("no fetch gathers single elements"));
        }
        if self
            .short_row(dims)
            .is_some_and(|(_, own)| own != rows.length)
        {
            return Err(Refusal::limit("rows that start inside a vector"));
        }
        self.pad_source(operand, &rows)?;
        if rows.pitch.is_some() && rows.length % self.hardware.lanes != 0 {
            self.note_short(dims, rows.length);
        }
        Ok(())
    }

    /// Notes the rows of a computed value to be padded, if the next one of those that are
    /// read of them starts inside the last vector of the one before, or, where they are
    /// longer than a vector or further apart than a stride can say, not on one: no fetch
    /// steps so.
    fn pad_source(&mut self, operand: &Operand, rows: &Rows) -> Result<(), Refusal> {
        let lanes = self.hardware.lanes;
        let whole = ceil(rows.length, lanes) * lanes;
        let has_stride = |pitch| whole == lanes && pitch <= MAX_FETCH_STRIDE;
        let steps_to = |pitch| pitch >= whole && (has_stride(pitch) || pitch % lanes == 0);
        let is_even = rows.pitch.is_none_or(steps_to);
        let Some(value) = operand.from.made().filter(|_| !is_even) else {
            return Ok(());
        };
        let dims = self.kernel.tile_dims(value).clone();
        if self.short_row(&dims).is_some() {
            return Err(Refusal::limit("no fetch steps to rows inside a vector"));
        }
        let row = innermost(&dims).map_or(1, |dim| self.tiled.size(dim));
        self.note_short(&dims, row);
        Ok(())
    }
}

/// How the elements lie that are read of a tile.
pub(super) struct Rows {
    /// So many, one behind the other.
    pub length: i64,
    /// How far one such row is from the next, if there are several.
    pub pitch: Option<i64>,
    /// Whether more than the end of a vector lies between them, or between groups of
    /// them. Only the first fetch reads those.
    pub has_gaps: bool,
}

impl Rows {
    /// Those of a part of a tile, or of all of it, that a fetch reads so many elements
    /// at once.
    pub fn of(tile: &Tile, part: Option<Window>, lanes: i64) -> Result<Self, Refusal> {
        let part = match part {
            Some(part) => part,
            None => whole(tile)?,
        };
        let mut rows = Self {
            length: 1,
            pitch: None,
            has_gaps: false,
        };
        // From one element to the next, and where the next one would lie without a gap.
        let (mut stride, mut next) = (1, 1);
        for (nth, dim) in tile.iter().enumerate().rev() {
            let (count, apart) = (part.count[nth], stride * part.step[nth]);
            stride *= dim.size;
            if count == 1 {
                continue;
            }
            if rows.pitch.is_none() && apart == next {
                rows.length *= count;
            } else if rows.pitch.is_none() {
                rows.pitch = Some(apart);
                let is_next = apart == ceil(next, lanes) * lanes;
                rows.has_gaps = !is_next && (next > lanes || apart > MAX_FETCH_STRIDE);
            } else {
                rows.has_gaps |= apart != next;
            }
            next = apart * count;
        }
        Ok(rows)
    }
}

/// The sizes ahead of a permute.
fn unpermuted(sizes: &[i64], order: &[usize]) -> Vec<i64> {
    let mut from = vec![0; order.len()];
    for (&dim, &size) in order.iter().zip(sizes) {
        from[dim] = size;
    }
    from
}

/// The sizes behind a permute and its order, without dims of one element and with
/// those joined that stay neighbours.
fn as_few(sizes: &[i64], order: &[usize]) -> (Vec<i64>, Vec<usize>) {
    let mut kept: Vec<(i64, usize)> = vec![];
    let long = sizes.iter().copied().zip(order.iter().copied());
    let mut long: Vec<(i64, usize)> = long.filter(|&(size, _)| size > 1).collect();
    if long.is_empty() {
        return (vec![1], vec![0]);
    }
    // The places among those that are left.
    let mut places: Vec<usize> = long.iter().map(|&(_, from)| from).collect();
    places.sort_unstable();
    for (_, from) in &mut long {
        *from = places.partition_point(|place| place < from);
    }
    let mut last = None;
    for (size, from) in long {
        match kept.last_mut().filter(|_| from.checked_sub(1) == last) {
            Some((joined, _)) => *joined *= size,
            None => kept.push((size, from)),
        }
        last = Some(from);
    }
    let mut starts: Vec<usize> = kept.iter().map(|&(_, from)| from).collect();
    starts.sort_unstable();
    let place = |from: usize| starts.partition_point(|&start| start < from);
    kept.into_iter()
        .map(|(size, from)| (size, place(from)))
        .unzip()
}
