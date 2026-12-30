//! Chains of moves: where the elements of a value lie in the one they are moved
//! from, and how one copy of the DMA, or one fetch, brings them.
use super::refusal::Refusal;
use crate::codegen::axes::{Axes, Dims, Factor, Factors, Tiled};
use crate::codegen::ir::views::Move;
use crate::codegen::plan::{self, Few, Moves, Pad, Start, Tile, Window};

/// Elements of a dim that lie evenly in the source, or one that is repeated.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub count: i64,
    /// How far apart they lie; 0 for one that is repeated.
    pub stride: i64,
    /// Elements in front of the source's own, and how many of those there are.
    pub pad: Option<(i64, i64)>,
    pub factor: Factor,
}

impl Run {
    /// How many elements the source has of it.
    pub fn own(&self) -> i64 {
        self.pad.map_or(self.count, |(_, own)| own)
    }

    /// Whether a fetch repeats it. A load repeats what it pads.
    pub fn is_repeated(&self) -> bool {
        self.stride == 0 && self.pad.is_none()
    }
}

/// Where the elements of a value lie in its source, whose elements count one by
/// one. A dim is one run, or several, the outermost first; none for one element.
#[derive(Clone, Debug)]
pub struct Access {
    pub dims: Vec<Vec<Run>>,
    offset: i64,
    fill: f64,
}

impl PartialEq for Access {
    /// Whether both bring the same elements to the same places.
    fn eq(&self, other: &Self) -> bool {
        let runs = |access: &Self| {
            let dims = access.dims.iter();
            let dims = dims.map(|dim| dim.iter().map(|r| (r.count, r.stride, r.pad)).collect());
            dims.collect::<Vec<Vec<_>>>()
        };
        (self.offset, self.fill) == (other.offset, other.fill) && runs(self) == runs(other)
    }
}

impl Access {
    /// Whether both bring the same elements in the same order, maybe in other dims.
    pub fn brings(&self, other: &Self) -> bool {
        let runs = |access: &Self| {
            let mut runs: Vec<(i64, i64, Option<(i64, i64)>)> = vec![];
            for run in access.dims.iter().flatten() {
                match runs.last_mut() {
                    Some((count, stride, pad))
                        if *stride == run.count * run.stride && run.pad.is_none() =>
                    {
                        (*count, *stride) = (*count * run.count, run.stride);
                        *pad = pad.map(|(before, own)| (before * run.count, own * run.count));
                    }
                    _ => runs.push((run.count, run.stride, run.pad)),
                }
            }
            runs
        };
        (self.offset, self.fill) == (other.offset, other.fill) && runs(self) == runs(other)
    }

    /// All of a value of this shape.
    pub fn whole(shape: &[i64], factors: &mut Factors) -> Self {
        let run = |(dim, &count): (usize, &i64)| match count {
            1 => vec![],
            _ => vec![Run {
                count,
                stride: shape[dim + 1..].iter().product(),
                pad: None,
                factor: factors.add(count),
            }],
        };
        Self {
            dims: shape.iter().enumerate().map(run).collect(),
            offset: 0,
            fill: 0.,
        }
    }

    /// The same behind one more move, which gives a value of this shape.
    pub fn then(
        mut self,
        what: &Move,
        shape: &[i64],
        factors: &mut Factors,
    ) -> Result<Self, Refusal> {
        match what {
            Move::View => self.dims = regrouped(self.dims.concat(), shape, factors)?,
            Move::Permute(order) => {
                self.dims = order.iter().map(|&dim| self.dims[dim].clone()).collect();
            }
            Move::Expand => {
                let added = shape.len() - self.dims.len();
                self.dims.splice(0..0, vec![vec![]; added]);
                for (dim, &count) in self.dims.iter_mut().zip(shape) {
                    if dim.is_empty() && count > 1 {
                        let factor = factors.add(count);
                        dim.push(Run {
                            count,
                            stride: 0,
                            pad: None,
                            factor,
                        });
                    }
                }
            }
            &Move::Slice { dim, start, step } => {
                let runs = &mut self.dims[dim];
                let Some((outer, inner)) = runs.split_first_mut() else {
                    return Ok(self);
                };
                let inner: i64 = inner.iter().map(|run| run.count).product();
                let (first, count) = (start / inner, shape[dim] / inner);
                let is_even = inner == 1 || (start % inner, shape[dim] % inner, step) == (0, 0, 1);
                let is_cut = outer.pad.is_none() || inner == 1 && step == 1;
                if !is_even || !is_cut {
                    return Err(Refusal::unbuilt(
                        "a slice of a padded dim with a step, or across joined ones, is not built",
                    ));
                }
                let (ahead, own) = outer.pad.unwrap_or((0, outer.count));
                // Of a padded dim, what is left of the elements ahead and of the source's own.
                let (left, skipped) = ((ahead - first).max(0), (first - ahead).max(0));
                let own = match outer.pad {
                    Some(_) => (own - skipped).min(count - left),
                    None => count,
                };
                if own <= 0 {
                    return Err(Refusal::unbuilt(
                        "a slice of nothing but a pad is not built",
                    ));
                }
                self.offset += skipped * outer.stride;
                outer.pad = Some((left, own)).filter(|_| (left, own) != (0, count));
                outer.count = count;
                outer.stride *= step;
                outer.factor = factors.add(count);
                if count == 1 {
                    runs.remove(0);
                }
            }
            Move::Pad { before, fill } => {
                let padded = |dim: &Vec<Run>| dim.iter().any(|run| run.pad.is_some());
                if self.dims.iter().any(padded) && *fill != self.fill {
                    return Err(Refusal::unbuilt("a copy pads with one value"));
                }
                self.fill = *fill;
                for ((dim, &before), &count) in self.dims.iter_mut().zip(before).zip(shape) {
                    let own: i64 = dim.iter().map(|run| run.count).product();
                    if own == count {
                        continue;
                    }
                    let (stride, pad) = match dim[..] {
                        [] => (0, (before, 1)),
                        [Run { stride, pad, .. }] => {
                            let (ahead, own) = pad.unwrap_or((0, own));
                            (stride, (ahead + before, own))
                        }
                        _ => {
                            return Err(Refusal::unbuilt("a pad of joined dims is not built"));
                        }
                    };
                    let factor = factors.add(count);
                    *dim = vec![Run {
                        count,
                        stride,
                        pad: Some(pad),
                        factor,
                    }];
                }
            }
        }
        Ok(self)
    }

    /// The factors its dims are made of.
    pub fn factors(&self) -> Dims {
        let dims = self.dims.iter();
        dims.map(|dim| dim.iter().map(|run| run.factor).collect())
            .collect()
    }
}

/// Runs in a row as dims of another shape. An error where a run would have to
/// be split unevenly.
fn regrouped(
    runs: Vec<Run>,
    shape: &[i64],
    factors: &mut Factors,
) -> Result<Vec<Vec<Run>>, Refusal> {
    // Runs whose elements lie evenly through both are one.
    let mut left: Vec<Run> = vec![];
    for run in runs {
        match left.last_mut() {
            Some(outer) if outer.stride == run.count * run.stride && run.pad.is_none() => {
                *outer = Run {
                    count: outer.count * run.count,
                    stride: run.stride,
                    pad: outer
                        .pad
                        .map(|(before, own)| (before * run.count, own * run.count)),
                    factor: factors.add(outer.count * run.count),
                };
            }
            _ => left.push(run),
        }
    }
    let mut dims = vec![];
    for &size in shape.iter().rev() {
        let (mut dim, mut wanted) = (vec![], size);
        while wanted > 1 {
            let uneven = || Refusal::unbuilt("a view that cuts across a moved dim is not built");
            let run = left.pop().ok_or_else(uneven)?;
            if wanted % run.count == 0 {
                dim.push(run);
                wanted /= run.count;
                continue;
            }
            let pad = run.pad.unwrap_or((0, run.count));
            if run.count % wanted != 0 || pad.0 % wanted != 0 || pad.1 % wanted != 0 {
                return Err(uneven());
            }
            left.push(Run {
                count: run.count / wanted,
                stride: run.stride * wanted,
                pad: run.pad.map(|(before, own)| (before / wanted, own / wanted)),
                factor: factors.add(run.count / wanted),
            });
            dim.push(Run {
                count: wanted,
                stride: run.stride,
                pad: None,
                factor: factors.add(wanted),
            });
            wanted = 1;
        }
        dim.reverse();
        dims.push(dim);
    }
    dims.reverse();
    Ok(dims)
}

/// How a copy goes between a tensor in DRAM and a tile of a value that lies
/// there in some order.
#[derive(Clone, Debug, Default)]
pub struct Copy {
    pub moves: Moves,
    /// How many elements of each dim are the tensor's own, also of a load that
    /// pads nothing.
    pub pad: Pad,
    /// The dims of the block as the copy moves it, if these are not the tile's own.
    pub regrouped: Option<Dims>,
    /// How far apart in the tensor the elements of each dim of the block lie.
    pub strides: plan::Dims,
    /// Two dims of the tile that are one of the tensor, the outer one first, and
    /// whether they are neighbours. The block is one box if a tile has one element
    /// of the outer one, or all of an inner neighbour.
    pub joined: Vec<(Factor, Factor, bool)>,
}

impl Copy {
    /// The block for one size of tile.
    pub fn block(&self, tiled: &Tiled<'_>) -> Result<Option<Tile>, Refusal> {
        let is_apart = |&(outer, inner, is_next): &(Factor, Factor, bool)| {
            tiled.size(&[outer]) > 1 && !(is_next && tiled.loops(&[inner]).is_empty())
        };
        let mut dims = self.regrouped.iter().flatten();
        // One run, as of a slice, can be several axes.
        if self.joined.iter().any(is_apart) || !dims.all(|dim| tiled.is_box(dim)) {
            return Err(Refusal::unbuilt("a copy moves one box of DRAM"));
        }
        let dims = self.regrouped.iter().flatten();
        let tile = Few::collect(dims.map(|dim| tiled.dim(dim)))?;
        Ok(self.regrouped.is_some().then_some(tile))
    }
}

/// The elements that a copy or a fetch takes of a dim: the first one, how many
/// and how far apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Taken {
    pub start: i64,
    pub count: i64,
    pub step: i64,
    /// All of the dim.
    pub is_whole: bool,
}

impl Access {
    /// One run for each dim of the block that is moved.
    fn block(&self) -> Vec<Option<&Run>> {
        let dims = self.dims.iter().map(|dim| match dim.is_empty() {
            true => vec![None],
            false => dim.iter().map(Some).collect(),
        });
        dims.flatten().collect()
    }

    /// The places in a block of the runs that move elements, those that lie
    /// farthest apart in the source first.
    fn sorted(block: &[Option<&Run>]) -> Vec<usize> {
        let stride = |place: &usize| block[*place].map_or(0, |run| run.stride);
        let mut places: Vec<_> = (0..block.len()).filter(|place| stride(place) > 0).collect();
        places.sort_by_key(|place| -stride(place));
        places
    }

    /// The same for a tile, which can have one element of what is moved or repeated.
    pub fn here(&self, tiled: &Tiled<'_>) -> Self {
        let mut here = self.clone();
        for dim in &mut here.dims {
            dim.retain(|run| run.pad.is_some() || tiled.size(&[run.factor]) > 1);
        }
        here
    }

    pub fn pads(&self) -> bool {
        self.dims.iter().flatten().any(|run| run.pad.is_some())
    }

    pub fn repeats_nothing(&self) -> bool {
        !self.dims.iter().flatten().any(Run::is_repeated)
    }

    /// Whether a fetch would have to repeat runs that are no whole vectors, or to spread
    /// each of several elements along rows of none.
    pub fn repeats_short_runs(&self, lanes: i64) -> bool {
        let runs: Vec<&Run> = self.dims.iter().flatten().rev().collect();
        let mut ends =
            (1..runs.len()).filter(|&nth| runs[nth].is_repeated() != runs[nth - 1].is_repeated());
        let is_short = |nth| runs[..nth].iter().map(|run| run.count).product::<i64>() % lanes != 0;
        ends.next().is_some_and(is_short)
    }

    /// The same elements, as they lie in a tile that holds them all.
    pub fn in_tile(&self) -> Self {
        let mut held = self.clone();
        let mut stride = 1;
        for run in held.dims.iter_mut().flatten().rev() {
            (run.stride, run.pad) = (stride, None);
            stride *= run.count;
        }
        held.offset = 0;
        held
    }

    /// The same without what it repeats.
    pub fn once(&self) -> Self {
        self.once_ahead_of(self.dims.len())
    }

    /// The same without what it repeats of the first `count` dims.
    pub fn once_ahead_of(&self, count: usize) -> Self {
        let mut once = self.clone();
        for dim in &mut once.dims[..count] {
            dim.retain(|run| !run.is_repeated());
        }
        once
    }

    /// The same with the innermost dim split in two, as `Axes::with_rows_apart` does
    /// it; None where that splits padded elements.
    pub fn with_rows_apart(&self, axes: &mut Axes) -> Vec<Option<Self>> {
        let mut apart = vec![];
        let Some(row) = self.dims.iter().rposition(|dim| !dim.is_empty()) else {
            return apart;
        };
        let with = |outer: Vec<Run>, inner: Vec<Run>| {
            let mut access = self.clone();
            access.dims.splice(row..=row, [outer, inner]);
            Some(access)
        };
        let runs = &self.dims[row];
        for (nth, run) in runs.iter().enumerate() {
            if nth > 0 {
                apart.push(with(runs[..nth].to_vec(), runs[nth..].to_vec()));
            }
            let own: Vec<usize> = axes.of(&[run.factor]).collect();
            for ahead in 1..own.len() {
                let [around, inside] = axes.split_at(&own, ahead);
                let lengths = own[ahead..].iter().map(|&axis| axes.axes[axis].length);
                let count: i64 = lengths.product();
                let outer = Run {
                    count: run.count / count,
                    stride: run.stride * count,
                    factor: around,
                    ..*run
                };
                let inner = Run {
                    count,
                    factor: inside,
                    ..*run
                };
                let outer = [&runs[..nth], &[outer]].concat();
                let inner = [&[inner], &runs[nth + 1..]].concat();
                apart.push(with(outer, inner).filter(|_| run.pad.is_none()));
            }
        }
        apart
    }

    /// Which dim of the block of `store` has what the value takes of a dim of its
    /// source, of this shape; None if that is no dim of its own.
    pub fn place_of(&self, shape: &[i64], dim: usize) -> Option<usize> {
        let unit: i64 = shape[dim + 1..].iter().product();
        let block = self.block();
        let is_own = |place: usize| {
            block[place].is_some_and(|run| (unit..unit * shape[dim]).contains(&run.stride))
        };
        let order = Self::by_source(&block);
        let mut own = (0..order.len()).filter(|&place| is_own(order[place]));
        own.next().filter(|_| own.next().is_none())
    }

    /// Which dim of the block of `store` has a part of this dim of its source and all of
    /// some dims inside of it, and how many of these.
    pub fn place_around(&self, shape: &[i64], dim: usize) -> Option<(usize, usize)> {
        let unit: i64 = shape[dim + 1..].iter().product();
        let block = self.block();
        let order = Self::by_source(&block);
        let is_around = |place: &usize| {
            block[order[*place]]
                .is_some_and(|run| run.stride < unit && run.stride * run.count > unit)
        };
        let place = (0..order.len()).find(is_around)?;
        let mut inside = block[order[place]].map_or(1, |run| unit / run.stride);
        let mut dims = 0;
        for &size in &shape[dim + 1..] {
            if inside > 1 {
                inside /= size;
                dims += 1;
            }
        }
        (inside == 1).then_some((place, dims))
    }

    /// The dims of a block as the source has them, if they stand in another order.
    fn by_source(block: &[Option<&Run>]) -> Vec<usize> {
        let sorted = Self::sorted(block);
        let ones = (0..block.len()).filter(|place| !sorted.contains(place));
        match sorted.is_sorted() {
            true => (0..block.len()).collect(),
            false => sorted.iter().copied().chain(ones).collect(),
        }
    }

    /// Whether the elements stand in the order they have in the source.
    pub fn keeps_order(&self) -> bool {
        Self::sorted(&self.block()).is_sorted()
    }

    /// The dims a permute of all of the source works on, as they stand behind it,
    /// and which dim of the source each is.
    pub fn permuted(&self) -> (Dims, Vec<usize>) {
        let block = self.block();
        let sorted = Self::sorted(&block);
        let mut order: Vec<(usize, usize)> = sorted.iter().copied().zip(0..).collect();
        order.sort_unstable();
        let runs = order.iter().map(|&(place, _)| factors_of(block[place]));
        (
            runs.collect(),
            order.iter().map(|&(_, source)| source).collect(),
        )
    }

    /// Where each dim of a block stands in the tensor, whose dims stand as the
    /// block's do if they can.
    fn order(block: &[Option<&Run>], sorted: &[usize]) -> Vec<usize> {
        if sorted.is_sorted() {
            return (0..block.len()).collect();
        }
        let ones = (0..block.len()).filter(|place| !sorted.contains(place));
        let mut order = vec![0; block.len()];
        for (nth, place) in sorted.iter().copied().chain(ones).enumerate() {
            order[place] = nth;
        }
        order
    }

    /// The one load that brings the value from a tensor of this shape.
    pub fn load(&self, shape: &[i64]) -> Result<Copy, Refusal> {
        let block = self.block();
        let sorted = Self::sorted(&block);
        let order = Self::order(&block, &sorted);
        // The tensor as the copy sees it: a dim for each run.
        let one = Taken {
            start: 0,
            count: 1,
            step: 1,
            is_whole: true,
        };
        let mut dims = vec![(1, one); block.len()];
        for (&place, run) in order.iter().zip(&block) {
            if let Some(run) = run.filter(|run| run.stride == 0) {
                dims[place].1 = Taken {
                    count: run.own(),
                    step: 0,
                    ..one
                };
            }
        }
        let (mut around, mut offset) = (shape.iter().product::<i64>(), self.offset);
        let mut factors: Dims = block.iter().map(|run| factors_of(*run)).collect();
        let pads = block.iter().map(|run| match run {
            Some(run) => run.pad.unwrap_or((0, run.count)),
            None => (0, 1),
        });
        let mut pads: Vec<(i64, i64)> = pads.collect();
        let (mut joined, mut ahead) = (vec![], None::<(usize, i64)>);
        for (nth, &place) in sorted.iter().enumerate() {
            let Some(run) = block[place] else { continue };
            let mut count = run.own();
            if let Some((outer, elements)) = ahead.take() {
                // It goes on where the run ahead steps.
                let own = std::mem::take(&mut factors[outer]);
                let is_next = outer < place && block[outer + 1..place].iter().all(Option::is_none);
                joined.extend(own.iter().map(|&own| (own, run.factor, is_next)));
                factors[place].splice(0..0, own);
                count *= elements;
                (pads[outer], pads[place]) = ((0, 1), (0, count));
            }
            // The runs behind it lie in one element of its dim.
            let next = sorted.get(nth + 1).and_then(|&next| block[next]);
            let behind = next.map_or(0, |next| (next.own() - 1) * next.stride);
            let fits = |&unit: &i64| {
                let (step, start) = (run.stride / unit, offset / unit);
                let even = run.stride % unit == 0 && around % unit == 0;
                even && behind < unit && (start + (count - 1) * step) * unit < around
            };
            let own = strides(shape).filter(|stride| run.stride % stride == 0);
            // The last run steps over dims of the tensor, if the block has a dim for them:
            // a tensor that is a part of a longer one has no view that joins them.
            let is_last = nth + 1 == sorted.len();
            let mut ones = (order[place] + 1..dims.len()).filter(|dim| {
                let own = order.iter().position(|other| other == dim);
                own.is_some_and(|own| block[own].is_none())
            });
            let is_own = strides(shape).any(|stride| stride == run.stride);
            let inside = ones.next().filter(|_| is_last && is_own && run.stride > 1);
            let own = own.max().unwrap_or(1);
            let units = match (is_last, inside) {
                (true, None) => [1; 3],
                (true, Some(_)) => [run.stride, own, 1],
                (false, _) => [run.stride, own, own],
            };
            let Some(unit) = units.into_iter().find(fits) else {
                let goes_on = |next: &&Run| next.count * next.stride == run.stride;
                if run.pad.is_none() && next.filter(goes_on).is_some_and(|n| n.pad.is_none()) {
                    ahead = Some((place, count));
                    continue;
                }
                return Err(Refusal::unbuilt("a copy moves one box of DRAM"));
            };
            let size = around / unit;
            let taken = Taken {
                start: offset / unit,
                count,
                step: run.stride / unit,
                is_whole: count == size,
            };
            dims[order[place]] = (size, taken);
            (around, offset) = (unit, offset % unit);
            if let Some(inside) = inside {
                // One element of each dim that lies inside of a step.
                let own = Taken {
                    start: offset,
                    is_whole: false,
                    ..one
                };
                dims[inside] = (around, own);
            }
        }
        if sorted.is_empty() && around > 1 {
            // One element of several, along a dim that is not repeated.
            let Some(first) = dims.iter_mut().find(|(_, taken)| taken.count == 1) else {
                return Err(Refusal::unbuilt(
                    "a load of one element without a dim of its own",
                ));
            };
            let first_one = Taken {
                start: offset,
                is_whole: false,
                ..one
            };
            *first = (around, first_one);
        }
        let sizes = Few::collect(dims.iter().map(|dim| dim.0))?;
        let is_all = dims
            .iter()
            .all(|(_, taken)| taken.is_whole && taken.step == 1);
        let pad = Pad {
            before: Few::collect(pads.iter().map(|&(before, _)| before))?,
            bounds: Few::collect(pads.iter().map(|&(_, own)| own))?,
            fill: self.fill,
        };
        let is_padded = block.iter().flatten().any(|run| run.pad.is_some());
        let window = window(dims.iter().map(|dim| dim.1))?;
        let is_regrouped = block.len() != self.dims.len() || !joined.is_empty();
        Ok(Copy {
            moves: Moves {
                seen_as: (sizes[..] != *shape).then_some(sizes),
                window: (!is_all).then_some(window),
                order: (!order.is_sorted()).then_some(Few::collect(order)?),
                pad: is_padded.then_some(pad),
                ..Moves::default()
            },
            pad,
            regrouped: is_regrouped.then_some(factors),
            strides: Few::collect(block.iter().map(|run| run.map_or(0, |run| run.stride)))?,
            joined,
        })
    }

    /// The one store that puts the value into a tensor of its `shape`, or into its
    /// place in a `whole` one, from a tile of its source, or from the part of it
    /// that `taken` tells.
    pub fn store(&self, shape: &[i64], whole: Option<&[i64]>) -> Result<Copy, Refusal> {
        let block = self.block();
        let is_moved = |run: &&&Run| run.pad.is_some() || run.stride == 0;
        if block.iter().flatten().any(|run| is_moved(&run)) {
            return Err(Refusal::unbuilt("a store does not pad or repeat"));
        }
        // By dim of the tile, that of the tensor.
        let order = Self::by_source(&block);
        let sizes = block.iter().map(|run| run.map_or(1, |run| run.count));
        let sizes: Vec<i64> = sizes.collect();
        let is_seen_anew = sizes != shape;
        let tensor = match is_seen_anew {
            true => &sizes[..],
            false => whole.unwrap_or(shape),
        };
        let apart: Vec<i64> = strides(tensor).collect();
        let moves = Moves {
            seen_as: is_seen_anew.then_some(Few::collect(sizes.iter().copied())?),
            order: (!order.is_sorted()).then_some(Few::collect(order.iter().copied())?),
            ..Moves::default()
        };
        Ok(Copy {
            moves,
            pad: Pad::default(),
            regrouped: Some(order.iter().map(|&dim| factors_of(block[dim])).collect()),
            strides: Few::collect(order.iter().map(|&dim| apart[dim]))?,
            joined: vec![],
        })
    }

    /// What the value takes of each dim of its source, of this shape. An error
    /// where that is no box.
    pub fn taken(&self, shape: &[i64]) -> Result<Vec<Taken>, Refusal> {
        let block = self.block();
        if block.iter().flatten().any(|run| run.pad.is_some()) {
            return Err(Refusal::unbuilt("a pad of a computed value is not built"));
        }
        let mut runs: Vec<(i64, i64)> = vec![];
        for place in Self::sorted(&block) {
            runs.extend(block[place].map(|run| (run.count, run.stride)));
        }
        let mut taken = vec![];
        for (&size, unit) in shape.iter().zip(strides(shape)).rev() {
            let one = Taken {
                start: self.offset / unit % size,
                count: 1,
                step: 1,
                is_whole: false,
            };
            let mut own = one;
            while let Some(&(count, stride)) = runs.last().filter(|run| run.1 < size * unit) {
                runs.pop();
                let step = stride / unit;
                let is_inside = stride % unit == 0 && (count - 1) * step < size;
                let goes_on = step == own.count * own.step && stride % unit == 0;
                let elements = own.count * count;
                if is_inside && own.count == 1 {
                    (own.count, own.step) = (count, step);
                } else if is_inside && goes_on {
                    own.count = elements;
                } else if goes_on && own.start == 0 && own.step == 1 && elements % size == 0 {
                    // They fill the dim some times.
                    own.count = size;
                    runs.push((elements / size, size * unit));
                } else {
                    return Err(Refusal::unbuilt("a fetch reads one box of a tile"));
                }
            }
            if own.start + (own.count - 1) * own.step >= size {
                return Err(Refusal::unbuilt("a fetch reads one box of a tile"));
            }
            own.is_whole = own.count == size;
            taken.push(own);
        }
        taken.reverse();
        Ok(taken)
    }
}

/// The part of a tile of these sizes that takes these elements.
pub fn part_of(sizes: &[i64], taken: &[Taken]) -> Result<Window, Refusal> {
    if sizes.len() != taken.len() {
        return Err(Refusal::unbuilt("a slice of short rows that are joined"));
    }
    let taken = taken.iter().zip(sizes);
    window(taken.map(|(&taken, &count)| match taken.is_whole {
        // The loops can have cut it.
        true => Taken { count, ..taken },
        false => taken,
    }))
}

/// A box that takes these elements of each dim.
pub fn window(dims: impl Iterator<Item = Taken>) -> Result<Window, Refusal> {
    let mut window = Window::default();
    for Taken {
        start, count, step, ..
    } in dims
    {
        window.start.push(Start {
            at: start,
            moves: None,
        })?;
        window.count.push(count)?;
        window.step.push(step)?;
    }
    Ok(window)
}

fn factors_of(run: Option<&Run>) -> Vec<Factor> {
    run.map(|run| run.factor).into_iter().collect()
}

/// How far apart the elements of each dim of a whole tensor lie.
pub fn strides(shape: &[i64]) -> impl DoubleEndedIterator<Item = i64> + ExactSizeIterator + '_ {
    (0..shape.len()).map(|dim| shape[dim + 1..].iter().product())
}
