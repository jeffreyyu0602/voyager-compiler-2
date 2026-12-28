//! The loop shape of a kernel: one list of loops, in whose order all its ops work.
//!
//! `axes` tells which dims of the values are the same. Here these axes get an order
//! and are joined to loops, as few as the ops allow. Values that no op relates, such
//! as an operand of a matrix op and what is made of its result, have a list each.
//!
//! Example: `linear(x).view(512, 16, 64) * c`, `c [512, 1, 64]`. The linear gives
//! `[512, 1024]`, and the 1024 is two loops, since `c` has only the inner one: 512,
//! 16, 64. With `c [512, 16, 64]` it stays one.
use crate::codegen::axes::{Dims, Factor, Factors};

/// Axes joined to one, the outermost first.
type Joined = Vec<Factor>;

/// A loop. A slice of it, or what a pad or a cat makes of it, stands in its place in
/// other values: each has axes of its own.
type Loop = Vec<Joined>;

pub struct Loops {
    factors: Factors,
    /// Each for values that are related, with its loops, outermost first. One without
    /// axes has one element in all of them.
    nests: Vec<Vec<Loop>>,
}

impl Loops {
    /// * `values`: the dims of all values. The first ones set the order.
    /// * `parts`: pairs of dims of which one is a part of the other.
    pub fn new(factors: Factors, values: &[Dims], parts: &[(Joined, Joined)]) -> Self {
        let mut loops = Self {
            factors,
            nests: vec![],
        };
        let both = |(one, other): &(Joined, Joined)| {
            let [one, other] = [one, other].map(|dim| loops.factors.axes(dim));
            [(one.clone(), other.clone()), (other, one)]
        };
        let mut parts: Vec<_> = parts.iter().flat_map(both).collect();
        parts.retain(|(whole, part)| !whole.is_empty() && !part.is_empty() && whole != part);
        for dims in values {
            loops.place(dims);
            while let Some((place, whole, part)) = parts.iter().find_map(|(whole, part)| {
                let is_new = part.iter().all(|&axis| loops.find(axis).is_none());
                let place = loops.run(whole).filter(|_| is_new)?;
                Some((place, whole, part))
            }) {
                loops.stand_in(place, whole, part);
            }
        }
        loops
    }

    /// Leaves out the loops in which every value has one element.
    pub fn drop_single(&mut self) {
        let nests = self.nests.iter_mut();
        nests.for_each(|nest| nest.retain(|one| !one.concat().is_empty()));
    }

    /// The nest and the loop of an axis.
    fn find(&self, axis: Factor) -> Option<(usize, usize)> {
        let holds = |one: &Loop| one.iter().any(|joined| joined.contains(&axis));
        self.nests.iter().enumerate().find_map(|(nest, loops)| {
            let nth = loops.iter().position(holds);
            nth.map(|nth| (nest, nth))
        })
    }

    /// The loop of an axis in one nest.
    fn find_in(&self, nest: usize, axis: Factor) -> Option<usize> {
        self.find(axis)
            .filter(|&(own, _)| own == nest)
            .map(|(_, nth)| nth)
    }

    /// Gives the axes of a value that have no loop yet one next to its others. Of a value
    /// over two nests, such as what a GEMM multiplies ahead of its sum, all lie in the first.
    fn place(&mut self, dims: &Dims) {
        let dims: Vec<Joined> = dims.iter().map(|dim| self.factors.axes(dim)).collect();
        let Some((nest, _)) = dims.iter().flatten().find_map(|&axis| self.find(axis)) else {
            if dims.iter().any(|dim| !dim.is_empty()) {
                self.nests
                    .push(dims.into_iter().map(|dim| vec![dim]).collect());
            }
            return;
        };
        for (nth, dim) in dims.iter().enumerate() {
            let new: Joined = dim
                .iter()
                .copied()
                .filter(|&axis| self.find(axis).is_none())
                .collect();
            if new.is_empty() {
                continue;
            }
            self.part_behind(nest, &dims[..=nth].concat());
            let known = |axis: &Factor| self.find_in(nest, *axis);
            let ahead = dims[..=nth].iter().flatten().rev().find_map(known);
            let behind = || dims[nth..].iter().flatten().find_map(known);
            let place = ahead.map(|nth| nth + 1).or_else(behind).unwrap_or(0);
            let loops = &mut self.nests[nest];
            match loops.get_mut(place) {
                Some(free) if free.concat().is_empty() => *free = vec![new],
                _ => loops.insert(place, vec![new]),
            }
        }
    }

    /// Parts a loop of a nest behind the last one of some axes that lies there, so that
    /// others can follow it.
    fn part_behind(&mut self, nest: usize, axes: &[Factor]) {
        let known = |&axis: &Factor| Some((axis, self.find_in(nest, axis)?));
        let Some((last, nth)) = axes.iter().rev().find_map(known) else {
            return;
        };
        let own = &mut self.nests[nest][nth];
        let joined = own
            .iter_mut()
            .find(|joined| joined.contains(&last))
            .expect("it was found");
        let end = joined.iter().take_while(|&&axis| axis != last).count() + 1;
        if end < joined.len() {
            // The innermost ones stay with what takes the place of all.
            let outer = joined.drain(..end).collect();
            self.nests[nest].insert(nth, vec![outer]);
        }
    }

    /// Where some axes follow each other in one loop: the nest, the loop, which of the
    /// values' axes that take its place, and the first one's place among these.
    fn run(&self, axes: &[Factor]) -> Option<[usize; 4]> {
        let (nest, nth) = self.find(axes[0])?;
        let mut found = self.nests[nest][nth]
            .iter()
            .enumerate()
            .filter_map(|(which, joined)| {
                let start = joined.windows(axes.len()).position(|run| run == axes)?;
                Some([nest, nth, which, start])
            });
        found.next()
    }

    /// Has `part` stand in the place of the axes `whole`, which become a loop of their
    /// own.
    fn stand_in(&mut self, place: [usize; 4], whole: &[Factor], part: &[Factor]) {
        let [nest, nth, which, start] = place;
        let mut own = std::mem::take(&mut self.nests[nest][nth]);
        let joined = std::mem::replace(&mut own[which], whole.to_vec());
        own.push(part.to_vec());
        let ahead = vec![joined[..start].to_vec()];
        let behind = vec![joined[start + whole.len()..].to_vec()];
        let loops = [ahead, own, behind]
            .into_iter()
            .filter(|one| !one.concat().is_empty());
        self.nests[nest].splice(nth..=nth, loops);
    }

    /// Cuts a loop of several axes wherever `apart` tells that some op needs two
    /// neighbours apart.
    pub fn cut(&mut self, apart: impl Fn(Factor, Factor) -> bool) {
        let cut = |joined: Joined| {
            let mut parts: Vec<Joined> = vec![vec![]];
            for axis in joined {
                let last = parts.last_mut().expect("it starts with one");
                match last.last() {
                    Some(&outer) if apart(outer, axis) => parts.push(vec![axis]),
                    _ => last.push(axis),
                }
            }
            parts
        };
        for nest in &mut self.nests {
            let loops = std::mem::take(nest);
            for one in loops {
                let mut cut: Vec<Vec<Joined>> = one.into_iter().map(&cut).collect();
                let count = cut.iter().map(Vec::len).max().unwrap_or(0);
                // The innermost parts stand in each other's place.
                let start = nest.len();
                nest.resize_with(start + count, Loop::new);
                for parts in &mut cut {
                    let places = nest[start..].iter_mut().rev();
                    parts
                        .drain(..)
                        .rev()
                        .zip(places)
                        .for_each(|(part, one)| one.push(part));
                }
            }
        }
    }

    /// Whether the loops that these values follow are those of one nest.
    pub fn is_one_nest<'a>(&self, values: impl Iterator<Item = &'a Dims>) -> bool {
        let axes = values.flat_map(|dims| self.factors.axes(&dims.concat()));
        let mut nests: Vec<_> = axes
            .filter_map(|axis| self.find(axis))
            .map(|(nest, _)| nest)
            .collect();
        nests.dedup();
        nests.len() < 2
    }

    /// The loops that some dims follow, by place in the nest, each once where they
    /// follow each other.
    pub fn of(&self, dim: &[Factor]) -> Vec<usize> {
        let axes = self.factors.axes(dim).into_iter();
        let mut places: Vec<_> = axes.filter_map(|axis| self.find(axis)).collect();
        places.dedup();
        places.into_iter().map(|(_, nth)| nth).collect()
    }

    /// How many elements a value has in each loop of its nest. None if it follows no
    /// loop or those of two nests, has an axis without one, lies in another order than
    /// a loop, or has both a dim and a part of it in one loop.
    pub fn shape(&self, dims: &Dims) -> Option<Vec<i64>> {
        let axes = self.factors.axes(&dims.concat());
        let (nest, _) = self.find(*axes.first()?)?;
        let mut shape = vec![1; self.nests[nest].len()];
        for &axis in &axes {
            let (own, nth) = self.find(axis)?;
            if own != nest {
                return None;
            }
            shape[nth] *= self.factors.length(axis);
        }
        let mut loops = self.of(&dims.concat());
        loops.sort_unstable();
        let is_once = loops.windows(2).all(|pair| pair[0] != pair[1]);
        let in_order = axes.windows(2).all(|pair| {
            let places = [&pair[..1], &pair[1..]].map(|axis| self.run(axis));
            let [Some([.., outer_loop, one, outer]), Some([.., inner_loop, other, inner])] = places
            else {
                return false;
            };
            outer_loop != inner_loop || one == other && outer < inner
        });
        (is_once && in_order).then_some(shape)
    }

    /// Whether no other dim of a value lies between one of its dims and the end of a
    /// loop.
    pub fn is_innermost(&self, dims: &Dims, dim: usize, nth: usize) -> bool {
        let last = |dims: &[Vec<Factor>]| {
            let axes = self.factors.axes(&dims.concat()).into_iter();
            axes.filter(|&axis| self.find(axis).is_some_and(|(_, of)| of == nth))
                .last()
        };
        last(dims) == last(&dims[dim..=dim])
    }
}
