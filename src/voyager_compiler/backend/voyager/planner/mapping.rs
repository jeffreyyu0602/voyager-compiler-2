//! The array's own loops: the blocks of a tile its buffers hold at once, and
//! the order of the steps that bring them from the scratchpad.
use super::loops::Tiling;
use super::matrix::{permutations, Matrix, CHANNELS, COLUMNS, FEATURES, ROWS};
use super::rewrites::Draft;
use crate::hardware::Hardware;
use crate::plan::{Dims, Loop, Mapping};
use crate::program::OpKind;
use crate::refusal::Refusal;
use std::sync::LazyLock;

/// The loops of a mapping: the window's columns and rows, those of the result
/// (a matmul's rows are its columns X), its features N and the reduction K.
/// The last, the batch, takes no step.
const LOOPS: usize = 7;
const WINDOW: [usize; 2] = [0, 1];
const X: usize = 2;
const Y: usize = 3;
const N: usize = 4;
const K: usize = 5;
/// The place of a loop that takes no step at a level.
const NO_PLACE: i64 = LOOPS as i64 - 1;
/// The levels a loop is split over.
const ARRAY: usize = 0;
const BUFFERS: usize = 1;
const SCRATCHPAD: usize = 2;
const DRAM: usize = 3;

/// One split of a tile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Split {
    /// What the array's buffers hold: X, Y, and N and K in whole arrays.
    pub inner: [i64; 4],
    /// The places of the loops in the buffers.
    places: [i64; LOOPS],
    /// The orders of X, Y, N and K in the scratchpad.
    pub orders: &'static [[i64; 4]],
}
impl Split {
    /// The only one of a tile without a mapping.
    pub const WHOLE: Self = Self {
        inner: [1; 4],
        places: [NO_PLACE; LOOPS],
        orders: &[[NO_PLACE; 4]],
    };
    /// This split with one of its orders alone.
    pub fn one_by_one(&self) -> impl Iterator<Item = Self> + '_ {
        self.orders.chunks(1).map(|orders| Self { orders, ..*self })
    }
}

/// By which of X, Y, N and K step in the scratchpad, one bit each: their
/// places, 0 innermost, in every order that has the reduction innermost.
static SCRATCHPAD_ORDERS: LazyLock<[Vec<[i64; 4]>; 16]> = LazyLock::new(|| {
    std::array::from_fn(|stepping| {
        let stepping: Vec<usize> = (0..4).filter(|at| stepping >> at & 1 == 1).collect();
        let reduction = stepping.iter().position(|&at| at == 3);
        let orders = permutations(stepping.len()).into_iter();
        orders
            .filter(|places| reduction.is_none_or(|at| places[at] == 0))
            .map(|places| {
                let mut order = [NO_PLACE; 4];
                for (&at, place) in stepping.iter().zip(places) {
                    order[at] = place as i64;
                }
                order
            })
            .collect()
    })
});

/// The places of the loops the array's buffers step: the controllers walk X,
/// Y and the window from the inside in this order, with the reduction around
/// them; the features take the place that is left. The rows of a tile one
/// column wide step innermost: with the features inside them the array keeps
/// the weights of the wrong features. None when these leave a gap or meet.
fn buffer_places(steps: [i64; LOOPS], one_column: bool) -> Option<[i64; LOOPS]> {
    const FIXED: [usize; 4] = [X, Y, WINDOW[0], WINDOW[1]];
    let count = steps.iter().filter(|&&steps| steps > 1).count();
    let mut places = [NO_PLACE; LOOPS];
    let mut free: u32 = (1 << count) - 1;
    let mut take = |axis: usize, place: usize| {
        let left = free >> place & 1 == 1;
        free &= !(1 << place);
        places[axis] = place as i64;
        left
    };
    for (place, axis) in FIXED.into_iter().enumerate() {
        let place = if one_column && axis == Y { 0 } else { place };
        if steps[axis] > 1 && !take(axis, place) {
            return None;
        }
    }
    if steps[K] > 1 && !take(K, count - 1) {
        return None;
    }
    if steps[N] > 1 {
        places[N] = i64::from(free.trailing_zeros());
    }
    Some(places)
}

fn divisors(length: i64) -> impl Iterator<Item = i64> + Clone {
    (1..=length).rev().filter(move |size| length % size == 0)
}

impl Matrix {
    /// A tile as the array counts it: X, Y, and N and K in whole arrays. None
    /// when it does not fill them.
    fn in_arrays(&self, draft: &Draft, tile: &[i64], h: &Hardware) -> Option<[i64; 4]> {
        let [rows, columns] = h.array;
        let [x, y, n, k] = match draft.program[self.op].kind {
            OpKind::Conv(_) => [COLUMNS, ROWS, FEATURES, CHANNELS].map(|axis| tile[axis]),
            _ => {
                let last = tile.len() - 1;
                [tile[last - 2], 1, tile[last - 1], tile[last]]
            }
        };
        (n % columns == 0 && k % rows == 0).then_some([x, y, n / columns, k / rows])
    }
    /// The columns and rows of the window, and their strides.
    fn window(&self, draft: &Draft) -> [[i64; 2]; 2] {
        match draft.program[self.op].kind {
            OpKind::Conv(conv) => [conv.window.size, conv.window.stride].map(|[y, x]| [x, y]),
            _ => [[1; 2]; 2],
        }
    }

    /// The splits of a tile whose blocks the array's buffers hold and may
    /// step, the largest blocks first.
    pub fn splits<'a>(
        &self,
        draft: &Draft,
        tile: &[i64],
        hardware: &'a Hardware,
    ) -> impl Iterator<Item = Split> + 'a {
        let whole = self.in_arrays(draft, tile, hardware);
        // Of a tile that does not fill the arrays there are none.
        let sizes = whole.into_iter().flat_map(|whole| {
            let [xs, ys, ns, ks] = whole.map(divisors);
            let sizes = xs.flat_map(move |x| ys.clone().map(move |y| [x, y]));
            let sizes = sizes.flat_map(move |[x, y]| ns.clone().map(move |n| [x, y, n]));
            sizes.flat_map(move |[x, y, n]| ks.clone().map(move |k| (whole, [x, y, n, k])))
        });
        let [window, stride] = self.window(draft);
        sizes.filter_map(move |(whole, inner)| {
            if !hardware.holds(inner, window, stride) {
                return None;
            }
            let [x, y, n, k] = inner;
            let places = buffer_places([window[0], window[1], x, y, n, k, 1], whole[0] == 1)?;
            let steps = |at: usize| usize::from(whole[at] > inner[at]) << at;
            let stepping = (0..4).map(steps).sum::<usize>();
            Some(Split {
                inner,
                places,
                orders: &SCRATCHPAD_ORDERS[stepping],
            })
        })
    }

    /// The mapping of a tile that the array's buffers hold whole.
    pub fn mapping(&self, draft: &Draft, tiling: &Tiling, h: &Hardware) -> Option<Mapping> {
        let whole = self.in_arrays(draft, &tiling.tile, h)?;
        let mut mapping = Mapping {
            blocks: [[1; 4]; LOOPS],
            orders: [[NO_PLACE; 4]; LOOPS],
            arrays: [[1; 4]; LOOPS],
            split_batch: tiling.nest.len() > tiling.tile.len(),
        };
        let [rows, columns] = h.array;
        for (place, (axis, size)) in [(N, columns), (K, rows)].into_iter().enumerate() {
            mapping.arrays[axis][ARRAY] = size;
            mapping.orders[axis][ARRAY] = place as i64;
        }
        for (axis, size) in [X, Y, N, K].into_iter().zip(whole) {
            mapping.blocks[axis][SCRATCHPAD] = size;
        }
        let window = self.window(draft)[0];
        for (axis, size) in WINDOW.into_iter().zip(window) {
            mapping.blocks[axis][BUFFERS] = size;
        }
        let mut place = 0;
        for &Loop { axis, steps } in tiling.nest.iter().rev() {
            if let Some(axis) = self.mapped_loop(draft, axis).filter(|_| steps > 1) {
                mapping.blocks[axis][DRAM] = steps;
                mapping.orders[axis][DRAM] = place;
                place += 1;
            }
        }
        Some(mapping)
    }
    /// The loop of a mapping that steps an axis; None for a batch.
    fn mapped_loop(&self, draft: &Draft, axis: usize) -> Option<usize> {
        let axes = match draft.program[self.op].kind {
            OpKind::Conv(_) => [Some(COLUMNS), Some(ROWS), Some(FEATURES), Some(CHANNELS)],
            _ => {
                let last = self.reduction(draft);
                [Some(last - 2), None, Some(last - 1), Some(last)]
            }
        };
        let at = axes.iter().position(|&own| own == Some(axis))?;
        Some([X, Y, N, K][at])
    }
    /// The tile a mapping is of.
    pub fn tile_of(&self, draft: &Draft, mapping: &Mapping) -> Result<Dims, Refusal> {
        let mut tile = Dims::collect((0..=self.reduction(draft)).map(|_| 1))?;
        for (axis, size) in tile.iter_mut().enumerate() {
            if let Some(axis) = self.mapped_loop(draft, axis) {
                let levels = ARRAY..DRAM;
                *size = levels
                    .map(|level| mapping.blocks[axis][level] * mapping.arrays[axis][level])
                    .product();
            }
        }
        Ok(tile)
    }
}

impl Mapping {
    /// This mapping with the tile split so, its steps in the scratchpad in the
    /// first of the orders.
    pub fn split(mut self, split: &Split) -> Self {
        let order = split.orders[0];
        for (at, axis) in [X, Y, N, K].into_iter().enumerate() {
            self.blocks[axis][BUFFERS] = split.inner[at];
            self.blocks[axis][SCRATCHPAD] /= split.inner[at];
            self.orders[axis][SCRATCHPAD] = order[at];
        }
        for (places, place) in self.orders.iter_mut().zip(split.places) {
            places[BUFFERS] = place;
        }
        self
    }
}

impl Hardware {
    /// Whether the array's buffers have room for a block of a matmul or conv:
    /// the inputs its windows reach, the weights and the running sums.
    fn holds(&self, [x, y, n, k]: [i64; 4], window: [i64; 2], stride: [i64; 2]) -> bool {
        let side = |length: i64, at: usize| match window[at] {
            1 => length,
            size => length * stride[at] + size - 1,
        };
        let taps = window[0] * window[1];
        side(x, 0) * side(y, 1) * k <= self.input_rows
            && taps * k * self.array[0] * n <= self.weight_rows
            && x * y * n <= self.accum_rows
    }
}
