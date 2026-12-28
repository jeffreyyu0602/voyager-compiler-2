//! Every tile of a kernel with every order of its loops, and which plan wins.
use super::kernel::Kernel;
use super::refusal::Refusal;
use crate::codegen::axes::Axis;
use crate::codegen::plan::{Cost, Plan};
use std::cmp::Ordering;
use std::ops::Range;

/// The elements of each axis in every tile, or in the given one alone, which has so many
/// of each dim of the loop.
pub fn tiles(kernel: &Kernel<'_>, given: Option<&[i64]>) -> Result<Vec<Vec<i64>>, Refusal> {
    let axes = &kernel.axes;
    let sizes = (0..axes.loops).map(|axis| {
        let parts = axes.parts(axis).into_iter();
        let parts: Vec<_> = parts.map(|(part, _)| &axes.axes[part]).collect();
        axes.axes[axis].sizes(&parts)
    });
    let mut sizes: Vec<Vec<i64>> = sizes.collect();
    if let Some(tile) = given {
        let own = axes_of(kernel, tile);
        let mut own_sizes = own.iter().zip(&sizes);
        if own_sizes.any(|(size, sizes)| !sizes.contains(size)) {
            return Err(Refusal::limit("a tile that cuts what stays whole"));
        }
        sizes = own.into_iter().map(|size| vec![size]).collect();
    }
    let mut tiles = vec![vec![]];
    // The last axis fastest.
    for own in &sizes {
        let longer = tiles
            .iter()
            .flat_map(|tile| own.iter().map(move |&size| [&tile[..], &[size]].concat()));
        tiles = longer.collect();
    }
    tiles.retain(|tile| is_block(kernel, tile));
    Ok(tiles)
}

/// The elements of each axis of a tile that has so many of each dim of the loop.
fn axes_of(kernel: &Kernel<'_>, tile: &[i64]) -> Vec<i64> {
    let mut sizes: Vec<i64> = vec![1; kernel.axes.loops];
    for (dim, &size) in kernel.shape.iter().zip(tile) {
        let mut left = size;
        for &axis in dim.iter().rev() {
            sizes[axis] = left.min(kernel.axes.axes[axis].length);
            left /= sizes[axis];
        }
    }
    sizes
}

/// Whether a tile has one block of each dim: it cuts no axis inside another one of
/// which it has several elements.
fn is_block(kernel: &Kernel<'_>, tile: &[i64]) -> bool {
    let is_apart = |(&size, axis): (&i64, &Axis)| {
        let mut outside = axis.outside.iter();
        size == axis.length || outside.all(|&outer| tile.get(outer).is_none_or(|&n| n == 1))
    };
    tile.iter().zip(&kernel.axes.axes).all(is_apart)
}

/// An order of the loops of a tile, by axis, the outermost first.
pub struct Order {
    /// The batch steps outside of all others.
    pub batch: Vec<usize>,
    pub between: Vec<usize>,
    /// The reduction steps inside.
    pub reduction: Vec<usize>,
}

impl Order {
    pub fn all(&self) -> Vec<usize> {
        [&self.batch[..], &self.between, &self.reduction].concat()
    }
}

/// Every order of the loops of a tile. The axes of one dim keep theirs, and so do all
/// those of a kernel without a matrix op.
pub fn orders(kernel: &Kernel<'_>, tile: &[i64]) -> Vec<Order> {
    let Some(matrix_op) = &kernel.matrix_op else {
        return vec![Order {
            batch: vec![],
            between: (0..tile.len()).collect(),
            reduction: vec![],
        }];
    };
    let is_cut = |axis: &usize| tile[*axis] < kernel.axes.axes[*axis].length;
    let cut = |dims: Range<usize>| -> Vec<Vec<usize>> {
        let dims = kernel.shape[dims].iter();
        let dims = dims.map(|dim| dim.iter().copied().filter(is_cut).collect());
        dims.filter(|dim: &Vec<usize>| !dim.is_empty()).collect()
    };
    let last = kernel.shape.len() - 1;
    let orders = interleaved(cut(matrix_op.batch..last)).into_iter();
    let orders = orders.map(|between| Order {
        batch: cut(0..matrix_op.batch).concat(),
        between,
        reduction: cut(last..last + 1).concat(),
    });
    orders.collect()
}

/// Every order of all items in which those of one list keep theirs.
fn interleaved(lists: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    if lists.iter().all(|list| list.is_empty()) {
        return vec![vec![]];
    }
    let mut orders = vec![];
    for nth in 0..lists.len() {
        let mut left = lists.clone();
        if left[nth].is_empty() {
            continue;
        }
        let first = left[nth].remove(0);
        for order in interleaved(left) {
            orders.push([&[first], &order[..]].concat());
        }
    }
    orders
}

/// The best plan so far, and the place of its tile among all.
pub struct Best {
    /// How many bytes of DRAM traffic a cycle is worth (`Cost::compare`).
    bytes_a_cycle: f64,
    best: Option<(usize, Plan)>,
}

impl Best {
    pub fn new(bytes_a_cycle: f64) -> Self {
        Self {
            bytes_a_cycle,
            best: None,
        }
    }

    /// Which of two costs is the better one.
    pub fn compare(&self, one: &Cost, other: &Cost) -> Ordering {
        one.compare(other, self.bytes_a_cycle)
    }

    /// Whether the best one so far beats all that cost at least so much.
    pub fn beats(&self, least: &Cost) -> bool {
        let mut best = self.best.iter();
        best.any(|(_, best)| self.compare(least, &best.cost).is_gt())
    }

    /// The most cycles with which the plan of the tile at this place can still win if it
    /// moves so many bytes.
    pub fn limit(&self, place: usize, bytes: i64) -> i64 {
        let Some((own, best)) = &self.best else {
            return i64::MAX;
        };
        let Cost { cycles, dram_bytes } = best.cost;
        if bytes == dram_bytes {
            // Of two alike the one that comes first.
            return cycles - i64::from(*own <= place);
        }
        let saved = (dram_bytes - bytes) as f64;
        cycles.saturating_add((saved / self.bytes_a_cycle).floor() as i64)
    }

    pub fn add(&mut self, place: usize, plan: &Plan) {
        let is_better = |(own, best): &(usize, Plan)| {
            let order = self.compare(&plan.cost, &best.cost);
            order.then(place.cmp(own)).is_lt()
        };
        if self.best.as_ref().is_none_or(is_better) {
            self.best = Some((place, plan.clone()));
        }
    }

    pub fn winner(self) -> Option<Plan> {
        self.best.map(|(_, plan)| plan)
    }
}
