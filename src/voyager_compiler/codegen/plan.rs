//! One plan of a kernel: its loops, its buffers with their copies, its passes
//! and what they cost.
//!
//! The price and the loop builder read the same plan, so everything both must
//! know is decided here once: on which steps a copy or a pass runs, how far a
//! store trails its pass and in which order the buffers are allocated.
//!
//! A search fills the same two plans again and again, the one it tries and
//! the best so far. Lists of a tile's rank are held in place and the others
//! keep their memory when a plan is emptied, so a tile allocates nothing.
use crate::codegen::ir::module::{OpId, ValueId};
use crate::codegen::planning::refusal::Refusal;
use std::cmp::{Ordering, Reverse};
use std::fmt::{self, Debug, Formatter};
use std::ops::{Deref, DerefMut};

/// More loops than any plan needs; a kernel with more is refused.
pub const MAX_LOOPS: usize = 8;
/// The same for the dims of a tile: one for each loop, and one more for the rows
/// that lie apart in a dim.
pub const MAX_RANK: usize = MAX_LOOPS + 1;
/// The most operands a pass's op has: those of a sparse block-scaled matmul.
const MAX_OPERANDS: usize = 12;
/// The most runs of the pipeline one pass has: those of a layer norm.
const MAX_PHASES: usize = 4;

pub fn ceil(n: i64, d: i64) -> i64 {
    (n + d - 1) / d
}
pub fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
pub fn lcm(a: i64, b: i64) -> i64 {
    a / gcd(a, b) * b
}

pub type BufferId = usize;
pub type PassId = usize;
/// The index of each loop on one step, outermost first.
pub type Position = [i64; MAX_LOOPS];

/// A dtype's name and width. Held inline: a search compares and copies many.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Dtype {
    name: [u8; Self::LONGEST],
    length: u8,
    pub bits: u8,
}
impl Dtype {
    const LONGEST: usize = 30;

    /// None for a name that is too long.
    pub const fn new(name: &str, bits: u8) -> Option<Self> {
        let (mut held, name) = ([0; Self::LONGEST], name.as_bytes());
        if name.len() > held.len() {
            return None;
        }
        let mut nth = 0;
        while nth < name.len() {
            held[nth] = name[nth];
            nth += 1;
        }
        Some(Self {
            name: held,
            length: name.len() as u8,
            bits,
        })
    }
    /// Those that so many elements fill.
    pub fn bytes(&self, elements: i64) -> i64 {
        ceil(elements * i64::from(self.bits), 8)
    }
    pub fn name(&self) -> &str {
        std::str::from_utf8(&self.name[..usize::from(self.length)]).unwrap_or_default()
    }
}
impl Debug for Dtype {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.name(), self.bits)
    }
}

/// A short list held in place.
#[derive(Clone, Copy)]
pub struct Few<T, const N: usize = MAX_RANK> {
    items: [T; N],
    length: usize,
}
pub type Dims = Few<i64>;
/// One number for each run of the vector unit that a pass takes.
pub type Runs = Few<i64, MAX_PHASES>;
/// Which dim of the source each dim of the result is.
pub type Order = Few<usize>;

impl<T: Copy + Default, const N: usize> Few<T, N> {
    pub fn push(&mut self, item: T) -> Result<(), Refusal> {
        let slot = self.items.get_mut(self.length).ok_or_else(|| {
            let kind = std::any::type_name::<T>();
            Refusal::unbuilt(format!(
                "a plan with more than {N} of a kind ({kind}) is not built"
            ))
        })?;
        *slot = item;
        self.length += 1;
        Ok(())
    }
    pub fn truncate(&mut self, length: usize) {
        self.length = self.length.min(length);
    }
    pub fn collect(items: impl IntoIterator<Item = T>) -> Result<Self, Refusal> {
        let mut list = Self::default();
        for item in items {
            list.push(item)?;
        }
        Ok(list)
    }
}
impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Self {
            items: [T::default(); N],
            length: 0,
        }
    }
}
impl<T: Debug, const N: usize> Debug for Few<T, N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self[..].fmt(f)
    }
}
impl<T, const N: usize> Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.items[..self.length]
    }
}
impl<T, const N: usize> DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.items[..self.length]
    }
}
impl<T: PartialEq, const N: usize> PartialEq for Few<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
/// An item of a [`Recycled`] list, which is emptied for its next use.
pub trait Reset {
    fn reset(&mut self);
}

/// A list that keeps its items' memory when it is emptied.
#[derive(Clone, Debug)]
pub struct Recycled<T> {
    items: Vec<T>,
    used: usize,
}
impl<T: Reset + Default> Recycled<T> {
    pub fn add(&mut self) -> (usize, &mut T) {
        let id = self.used;
        self.used += 1;
        if id == self.items.len() {
            self.items.push(T::default());
        }
        self.items[id].reset();
        (id, &mut self.items[id])
    }
    pub fn clear(&mut self) {
        self.used = 0;
    }
    pub fn truncate(&mut self, count: usize) {
        self.used = self.used.min(count);
    }
}
impl<T> Default for Recycled<T> {
    fn default() -> Self {
        Self {
            items: vec![],
            used: 0,
        }
    }
}
impl<T: PartialEq> PartialEq for Recycled<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl<T> Deref for Recycled<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.items[..self.used]
    }
}
impl<T> DerefMut for Recycled<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.items[..self.used]
    }
}

/// One plan of a vector, matrix or sparse kernel. Its ids point into the
/// module that was planned.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// Elements per axis of the kernel's iteration space.
    pub tile: Dims,
    /// Outermost first.
    pub loops: Few<Loop, MAX_LOOPS>,
    pub mapping: Option<Mapping>,
    pub buffers: Recycled<Buffer>,
    pub passes: Recycled<Pass>,
    /// The passes in the order they run.
    pub order: Vec<PassId>,
    pub sparse: Option<Sparse>,
    /// Of the inputs and results that are blocks of rows of a tensor, where these start.
    pub tables: Vec<RowTable>,
    /// Two tiles are in flight, not one: a store comes a step after the passes that made its
    /// tile.
    pub has_two_in_flight: bool,
    pub cost: Cost,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Loop {
    /// The axis of the iteration space it steps. A batch axis split around
    /// the rows has two loops.
    pub axis: usize,
    pub steps: i64,
}

/// How the array runs a tile: for each of its loops (FX, FY, OX, OY, OC, IC,
/// ON), at the array, L1, scratchpad and DRAM, the blocks it steps, its place
/// in the order and its share of the array.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mapping {
    pub blocks: [[i64; 4]; 7],
    pub orders: [[i64; 4]; 7],
    pub arrays: [[i64; 4]; 7],
}

/// A set of loops, by position. Their steps count as one index, the inner
/// loops fastest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loops(u8);

impl Loops {
    pub fn one(position: usize) -> Self {
        Self(1 << position)
    }
    pub fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    pub fn contains(self, position: usize) -> bool {
        self.0 >> position & 1 == 1
    }
    pub fn meets(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
    /// Those inside the loop at this position.
    fn inside(self, position: usize) -> Self {
        Self(self.0 & !(u8::MAX >> (MAX_LOOPS - 1 - position)))
    }
    /// Outermost first.
    pub fn iter(self) -> impl DoubleEndedIterator<Item = usize> {
        (0..MAX_LOOPS).filter(move |&position| self.contains(position))
    }
}

/// One dim of a tile, and the blocks of the tensor it holds one after another:
/// on index `i` of its loops, block `i / hold`, counted modulo `wrap`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dim {
    pub size: i64,
    pub loops: Loops,
    pub hold: i64,
    pub wrap: Option<i64>,
    /// The tensor has one element here, which the op repeats.
    pub stretched: bool,
}
impl Default for Dim {
    fn default() -> Self {
        Self {
            size: 1,
            loops: Loops::default(),
            hold: 1,
            wrap: None,
            stretched: false,
        }
    }
}
impl Dim {
    /// A dim that no loop steps.
    pub fn whole(size: i64) -> Self {
        Self {
            size,
            ..Self::default()
        }
    }
}
pub type Tile = Few<Dim>;

/// The steps on which something happens: those that meet every condition.
pub type Steps = Few<Condition>;

/// A test of the index of some loops.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Condition {
    pub loops: Loops,
    pub test: Test,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Test {
    Is(i64),
    Above(i64),
    Below(i64),
    /// A multiple of this.
    Starts(i64),
}
impl Default for Test {
    fn default() -> Self {
        Self::Starts(1)
    }
}
impl Test {
    pub fn holds(self, index: i64) -> bool {
        match self {
            Self::Is(n) => index == n,
            Self::Above(n) => index > n,
            Self::Below(n) => index < n,
            Self::Starts(n) => index % n == 0,
        }
    }
}

/// A box of a tile or of a tensor: per dim, where it starts, how many elements
/// it takes and how far apart they are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Window {
    pub start: Few<Start>,
    pub count: Dims,
    pub step: Dims,
}
impl Window {
    /// So many elements from `start` on of one dim, and from the first on of
    /// the others.
    pub fn along(dim: usize, start: i64, count: &Dims) -> Self {
        let mut window = Self {
            count: *count,
            step: *count,
            ..Self::default()
        };
        window.step.fill(1);
        for d in 0..count.len() {
            let at = if d == dim { start } else { 0 };
            // As many as `count` has.
            let _ = window.start.push(Start { at, moves: None });
        }
        window
    }
}
/// `at`, moved by `by` for every step of a loop.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Start {
    pub at: i64,
    pub moves: Option<(usize, i64)>,
}

/// How a copy moves data between a tensor in DRAM and a tile. Everything it
/// lists by dim counts the dims of the tile it lands or stores.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moves {
    /// The tensor's shape as the copy sees it, when that is another one.
    pub seen_as: Option<Dims>,
    /// The part of the tensor it covers.
    pub window: Option<Window>,
    pub order: Option<Order>,
    /// The distance between two blocks, when it is not the block.
    pub pitch: Option<Dims>,
    pub pad: Option<Pad>,
    /// The tile as the copy lands it, when the buffer holds it regrouped.
    pub landed: Option<Tile>,
    /// Where the first block lies: of a store in the whole result, of a load in what
    /// the copy takes.
    pub place: Option<Place>,
}
/// Elements in front of the tensor's own, how many of those there are, and
/// what stands outside them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pad {
    pub before: Dims,
    pub bounds: Dims,
    pub fill: f64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Place {
    /// Below zero for a tensor that starts on a later step, or inside of one.
    pub start: Dims,
    pub whole: Dims,
}

/// How a tile lies on the partitions of a Trainium core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// The innermost dims, so many of them, lie along a partition. Those ahead count rows:
    /// row `r` lies on partition `r % 128`, and a tile of `copies` all of them again and
    /// again.
    Rows { along: usize, copies: i64 },
    /// Partition `p` has the `p`-th of so many equal parts of the elements.
    Cut { parts: i64 },
    /// In PSUM, where the rounds of a matrix op add up: in rows, each block of 128 by so
    /// many columns in a bank.
    Sums { along: usize, columns: i64 },
}

/// One copy between DRAM and a buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DmaCopy {
    /// The kernel's input a load reads, or the result a store writes, by
    /// position.
    pub tensor: usize,
    pub moves: Moves,
    /// Its own tile, when that is not the buffer's.
    pub tile: Option<Tile>,
    /// The dtypes, computed as and stored as, of a cat's piece whose tile has
    /// others. The copy converts nothing.
    pub other_types: Option<(Dtype, Dtype)>,
    /// Whether the last two dims of the tile are swapped on chip behind the load, which
    /// lands in a staging tile with as many slots.
    pub is_staged: bool,
    /// How far apart in DRAM the elements of each dim of the tile it moves lie.
    pub strides: Dims,
    /// Of a piece of a larger tensor, how it lies there.
    pub longest_run: Option<Stretch>,
    /// The steps the kernel's values ask for. `Plan::load_steps` and
    /// `store_steps` add those the loops ask for.
    pub on: Steps,
}

impl DmaCopy {
    /// Whether it moves one block of a tensor, whose first dim counts blocks, and all of its
    /// moves stay within that. `ahead`: the dims that a view of the blocks keeps.
    pub fn takes_one_block(&self, buffer: &Buffer, ahead: &[i64]) -> bool {
        if ahead.is_empty() {
            return true;
        }
        let moves = &self.moves;
        let tile = moves.landed.as_ref().unwrap_or(self.tile(buffer));
        let first = |order: Order| order.iter().position(|&dim| dim == 0);
        let Some(place) = moves.order.map_or(Some(0), first) else {
            return false;
        };
        let seen = moves.seen_as;
        let keeps_dims = seen.is_none_or(|seen| seen.starts_with(ahead));
        let is_uncut = moves.window.is_none_or(|window| {
            let start = window.start.first();
            let from_front = start.is_some_and(|start| *start == Start::default());
            from_front && window.step.iter().all(|&step| step == 1)
        });
        let is_unpadded = moves.pad.is_none_or(|pad| pad.before[place] == 0);
        let is_whole = moves.place.is_none_or(|own| own.start[0] == 0);
        tile[place].size == 1 && keeps_dims && is_uncut && is_unpadded && is_whole
    }

    pub fn tile<'a>(&'a self, buffer: &'a Buffer) -> &'a Tile {
        self.tile.as_ref().unwrap_or(&buffer.tile)
    }
    /// A block of these sizes of the tile, or of the part of its buffer that it fills.
    pub fn block(&self, buffer: &Buffer, part: Option<&Window>, sizes: &[i64]) -> Block {
        if sizes.contains(&0) {
            // Nothing but padding.
            return Block::new([(0, [1, 1])], None);
        }
        let several = |sizes: &[i64]| -> Vec<usize> {
            let dims = 0..sizes.len();
            dims.filter(|&dim| sizes[dim] != 1).collect()
        };
        let behind = |sizes: &[i64], dim: usize| sizes[dim + 1..].iter().product::<i64>();
        let landed = self.moves.landed.as_ref().filter(|_| part.is_none());
        let held = landed.unwrap_or(&buffer.tile).iter().map(|dim| dim.size);
        let held: Vec<i64> = held.collect();
        let filled = part.map_or(sizes, |part| &part.count[..]);
        let is_all = sizes.iter().product::<i64>() == buffer.elements();
        // A padded piece can have one element of a dim that the part has several of.
        let has_its_dims =
            sizes.len() == filled.len() && sizes.iter().zip(filled).all(|(own, all)| own <= all);
        // The tile keeps the room of the padding and of what the last step leaves out.
        let tile = self.landed(buffer).iter().map(|dim| dim.size);
        let tile: Vec<i64> = tile.collect();
        let room = if tile.len() == sizes.len() {
            &tile[..]
        } else {
            sizes
        };
        let (own, dims) = (several(room), several(filled));
        let is_within = |(&own, &dim): (&usize, &usize)| room[own] <= filled[dim];
        let is_alike = own.len() == dims.len() && own.iter().zip(&dims).all(is_within);
        let apart = |dim: usize| behind(&held, dim) * part.map_or(1, |part| part.step[dim]);
        let on_chip = |nth: usize| {
            let inside = behind(room, own[nth]);
            if is_all || filled.len() != held.len() {
                return inside;
            }
            // Rows that a part does not fill, or that are padded, lie apart.
            if has_its_dims {
                return apart(own[nth]);
            }
            if is_alike {
                return apart(dims[nth]);
            }
            // In another shape, a step goes along the dim of the tile that has as many
            // elements inside.
            let mut along = dims.iter().rev();
            let along = along.find(|&&dim| inside < behind(filled, dim) * filled[dim]);
            along.map_or(inside, |&dim| inside / behind(filled, dim) * apart(dim))
        };
        let dims = own.iter().enumerate();
        let dims = dims.map(|(nth, &dim)| (sizes[dim], [self.strides[dim], on_chip(nth)]));
        Block::new(dims, self.longest_run)
    }
    /// The tile as the copy itself moves it.
    pub fn landed<'a>(&'a self, buffer: &'a Buffer) -> &'a Tile {
        self.moves.landed.as_ref().unwrap_or(self.tile(buffer))
    }
}

/// How a piece of a larger tensor lies in it: so many of its elements next to each other,
/// and the first of the next ones so far behind the first of these.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stretch {
    pub length: i64,
    pub pitch: i64,
}

impl Stretch {
    /// How far apart two elements of the piece lie that are so far apart in its own order.
    pub fn apart(&self, own: i64) -> i64 {
        own / self.length * self.pitch + own % self.length
    }
    /// How a piece lies that lies as `own` in a tensor, which lies as `around` in a larger one.
    pub fn nested(own: Option<Self>, around: Option<Self>) -> Option<Self> {
        let (Some(own), Some(around)) = (own, around) else {
            return own.or(around);
        };
        if around.length < own.length {
            return Some(around);
        }
        let pitch = around.apart(own.pitch);
        Some(Self { pitch, ..own })
    }
}

/// The elements that a copy moves at once: how many there are of each dim, and how far apart
/// they lie in DRAM and on chip.
#[derive(Clone, Debug)]
pub struct Block {
    dims: Vec<(i64, [i64; 2])>,
    /// Of a piece of a larger tensor, how many of them lie together in DRAM.
    longest_run: Option<i64>,
}

/// What the DMA makes of a block: a request for each stretch that lies end to end on both
/// sides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cut {
    /// Stretches of so many elements.
    Stretches(i64),
    /// Rows and columns change places: so many columns lie end to end in DRAM, and so many
    /// rows on chip. `pitch` is how far one row starts from the next in DRAM, and one column
    /// on chip.
    Swap {
        columns: i64,
        rows: i64,
        pitch: [i64; 2],
    },
}

const IN_DRAM: usize = 0;
const ON_CHIP: usize = 1;

impl Block {
    /// `piece`: how the tensor lies in a larger one, in whose own order the dims are given.
    pub fn new(dims: impl IntoIterator<Item = (i64, [i64; 2])>, piece: Option<Stretch>) -> Self {
        let dims = dims.into_iter().filter(|&(size, _)| size != 1);
        let in_place = |own| piece.map_or(own, |piece| piece.apart(own));
        let dims = dims.map(|(size, [in_dram, on_chip])| (size, [in_place(in_dram), on_chip]));
        Self {
            dims: dims.collect(),
            longest_run: piece.map(|piece| piece.length),
        }
    }
    pub fn elements(&self) -> i64 {
        self.dims.iter().map(|&(size, _)| size).product()
    }
    /// By each dim with several elements, how far these lie apart in DRAM and on chip.
    pub fn apart(&self) -> impl Iterator<Item = [i64; 2]> + '_ {
        self.dims.iter().map(|&(_, apart)| apart)
    }
    pub fn cut(&self) -> Cut {
        let first = |side: usize| self.dims.iter().position(|(_, apart)| apart[side] == 1);
        let (in_dram, on_chip) = (first(IN_DRAM), first(ON_CHIP));
        let length = match in_dram {
            Some(_) => self.end_to_end(IN_DRAM),
            None => 1,
        };
        let length = self.longest_run.map_or(length, |run| length.min(run));
        if let (Some(column), Some(row)) = (in_dram, on_chip) {
            if column != row {
                return Cut::Swap {
                    columns: length,
                    rows: self.end_to_end(ON_CHIP),
                    pitch: [self.dims[row].1[IN_DRAM], self.dims[column].1[ON_CHIP]],
                };
            }
        }
        Cut::Stretches(if on_chip.is_some() { length } else { 1 })
    }
    /// How many elements lie end to end on one side, as long as they do on the other one too,
    /// or at least as evenly.
    fn end_to_end(&self, side: usize) -> i64 {
        let mut dims = self.dims.clone();
        // A dim that repeats the same elements stands outside of all.
        dims.sort_by_key(|(_, apart)| (apart[side] == 0, apart[side]));
        let (mut length, mut other) = (1, None);
        for (size, apart) in dims {
            let first = *other.get_or_insert(apart[1 - side]);
            if apart[side] != length || apart[1 - side] != first * length {
                break;
            }
            length *= size;
        }
        length
    }
}

/// A copy that fills or reads a part of a buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartCopy {
    pub buffer: BufferId,
    pub part: Window,
    pub copy: DmaCopy,
}

/// A tile on chip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Buffer {
    pub stored_as: Dtype,
    pub tile: Tile,
    /// Of a tile that a pass goes past the end of: it lies end to end in a row of so
    /// many elements.
    pub row: Option<i64>,
    pub slots: i64,
    /// Buffers of one group share banks, in the order of the buffers. None in a
    /// build without banks.
    pub bank_group: Option<usize>,
    /// None in a backend whose tiles lie in one piece.
    pub layout: Option<Layout>,
    /// The tile it is written over. None in a backend with addresses.
    pub over: Option<BufferId>,
    /// What the elements are that no pass writes: they are set once, ahead of the first step.
    pub border: Option<f64>,
    /// The copies of all of it.
    pub load: Option<DmaCopy>,
    pub store: Option<DmaCopy>,
}
impl Default for Buffer {
    fn default() -> Self {
        Self {
            stored_as: Dtype::default(),
            tile: Tile::default(),
            row: None,
            slots: 1,
            bank_group: None,
            layout: None,
            over: None,
            border: None,
            load: None,
            store: None,
        }
    }
}
impl Reset for Buffer {
    fn reset(&mut self) {
        // Not the whole of it, which is mostly room for copies.
        self.tile.truncate(0);
        self.row = None;
        self.slots = 1;
        self.bank_group = None;
        self.layout = None;
        self.over = None;
        self.border = None;
        self.load = None;
        self.store = None;
    }
}
impl Buffer {
    pub fn elements(&self) -> i64 {
        self.tile.iter().map(|dim| dim.size).product()
    }
    /// How many elements it has room for.
    pub fn room(&self) -> i64 {
        self.row.unwrap_or_else(|| self.elements())
    }
}

/// One run of one unit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pass {
    pub units: Units,
    pub on: Steps,
    pub reads: Vec<Read>,
    /// In order; an op reads what `reads` or ops before it give.
    pub ops: Vec<PassOp>,
    pub writes: Vec<Write>,
    /// Tiles the unit uses itself.
    pub scratch: Vec<(Table, BufferId)>,
    /// The copies of parts of tiles that run before it, and those behind it.
    pub loads: Vec<PartCopy>,
    pub stores: Vec<PartCopy>,
    pub price: Price,
}
impl Pass {
    /// The tiles its unit is handed. The tables of a sparse matrix are the
    /// loop nest's own.
    pub fn regions(&self) -> impl Iterator<Item = (Table, BufferId)> + '_ {
        let own = |table| matches!(table, Table::Blocks | Table::Position);
        let scratch = self.scratch.iter().copied();
        scratch.filter(move |&(table, _)| !own(table))
    }
}
impl Reset for Pass {
    fn reset(&mut self) {
        self.units = Units::default();
        self.on = Steps::default();
        self.reads.clear();
        self.ops.clear();
        self.writes.clear();
        self.scratch.clear();
        self.loads.clear();
        self.stores.clear();
        self.price = Price::default();
    }
}

/// The units a pass keeps busy; none is a pass the host runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Units {
    pub matrix_op: Option<MatrixOpUnit>,
    /// The sparse unit, which corrects the array's result.
    pub sparse: bool,
    pub vector: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixOpUnit {
    Array,
    MatrixVector,
}

/// What a pass reads: `value` of the program, or without one the buffer
/// itself, such as the partial results of a reduction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Read {
    pub value: Option<ValueId>,
    pub held: Held,
    pub padded: Option<Padded>,
}
/// How a pass takes whole vectors of rows that fill none: it goes on behind the end of
/// each, whatever lies there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Padded {
    /// The dims of the tile from this one on are a row.
    pub from: usize,
    /// What the pass sees: as many of each dim in front of it as it takes of the tile,
    /// then the longer row, regrouped.
    pub sizes: Dims,
}
impl Padded {
    /// How many elements it takes of a row.
    pub fn taken(&self) -> i64 {
        self.sizes[self.from..].iter().product()
    }
}
impl Read {
    /// Of a buffer that holds no value of the program.
    pub fn own(held: Held) -> Self {
        Self {
            value: None,
            held,
            padded: None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Held {
    /// The kernel's input of this position, passed whole from DRAM.
    Input(usize),
    Tile(BufferId, Option<Window>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Write {
    pub what: Operand,
    pub into: BufferId,
    pub part: Option<Window>,
    pub padded: Option<Padded>,
}
impl Write {
    pub fn new(what: Operand, into: BufferId, part: Option<Window>) -> Self {
        Self {
            what,
            into,
            part,
            padded: None,
        }
    }
}

/// A value inside a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Operand {
    /// The op does without it: the bias on all rounds but the first.
    #[default]
    None,
    Read(u8),
    /// A result of an op of the pass.
    Made {
        op: u8,
        result: u8,
    },
}

/// One op of a pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassOp {
    pub what: TileOp,
    /// For an op of the kernel, one per value the op reads, in that order.
    pub operands: Few<Operand, MAX_OPERANDS>,
    /// The value of the program it makes. An op that makes a part of one has
    /// none.
    pub makes: Option<ValueId>,
    /// Of what it makes; of what it reads, for an op with several results.
    pub sizes: Dims,
    pub placed: Placed,
}

/// How a reduction joins two elements. A mean is a sum and a scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Max,
}

/// What an op of a pass computes on the tile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TileOp {
    /// An op of the kernel with its own arguments.
    Op(OpId),
    /// A view or expand of the kernel, to the tile's sizes.
    Resize(OpId, Dims),
    /// A conv or pool whose padding its load did.
    Unpadded(OpId),
    /// A quantize that packs the outliers of the tile. Its last operand counts
    /// the entries of the rows before.
    Pack(OpId),
    View(Dims),
    Permute(Order),
    /// The result of a conv, named dense.
    Dense(Dims),
    Reduce {
        how: Reduction,
        dims: Order,
        keep: bool,
    },
    /// So many elements of each dim from some on.
    Part(Window),
    Add,
    Multiply,
    Scale(f64),
    Reciprocal,
    /// Reads the one element of a tile.
    Scalar,
    /// A copy between two tiles by the host.
    Clone,
}

impl TileOp {
    /// The op of the kernel it computes.
    pub fn op(&self) -> Option<OpId> {
        match *self {
            Self::Op(id) | Self::Resize(id, _) | Self::Unpadded(id) | Self::Pack(id) => Some(id),
            _ => None,
        }
    }
}

/// The part of the vector pipeline an op takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Placed {
    /// None: a view, an op of another unit, or one that the reducer does behind
    /// its fold.
    #[default]
    None,
    /// The transpose buffer behind the first fetch.
    Transpose,
    /// The scale in front of the stages.
    InputScale,
    /// A stage, and the fetch that streams its second operand.
    Stage {
        fetch: Option<u8>,
    },
    /// The reducer or the accumulator.
    Reducer,
    Accumulator,
    /// The whole pipeline, for as many runs as the op needs.
    Whole,
}

/// The tiles a unit keeps for itself, by the name its driver asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    Max,
    Sum,
    Mean,
    Variance,
    Normalized,
    MeanSquare,
    /// Where each block of a sparse matrix starts.
    Blocks,
    /// How many entries the blocks before this one hold.
    Position,
}
impl Table {
    pub fn name(self) -> &'static str {
        match self {
            Self::Max => "max",
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Variance => "variance",
            Self::Normalized => "normalized",
            Self::MeanSquare => "mean_square",
            Self::Blocks => "table",
            Self::Position => "pos",
        }
    }
}

/// The sparse matrix a kernel makes or reads, packed by blocks of rows. Its
/// arrays are buffers, whose tiles tell their sizes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sparse {
    pub rows_per_block: i64,
    /// The elements of each row that a block has.
    pub columns_per_block: i64,
    /// The entries one block has room for.
    pub entries_per_block: i64,
    pub blocks_per_tile: i64,
    /// The share of that room the entries are expected to fill.
    pub fill: f64,
    /// The share of the whole matrix's elements that are entries.
    pub outlier_rate: f64,
    pub data: BufferId,
    pub indices: BufferId,
    pub pointers: BufferId,
    pub table: BufferId,
    /// The entries each slice holds so far, in the kernel that makes it.
    pub counts: Option<BufferId>,
    /// The steps that move blocks: not again while the row tile stays.
    pub on: Steps,
}

/// An input or a result that is blocks of rows of a tensor, one a step, and the tile with the first
/// row of each. The tile is loaded once, ahead of all others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowTable {
    pub end: End,
    pub buffer: BufferId,
}

/// An input or a result of a kernel, by position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Input(usize),
    Result(usize),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cost {
    pub cycles: i64,
    pub dram_bytes: i64,
}

impl Cost {
    /// Which of two is better, the less: the one with the smaller sum of its traffic and its
    /// cycles, each worth `bytes_a_cycle` (rule 5.1 of fusion). Of equal sums the faster.
    pub fn compare(&self, other: &Self, bytes_a_cycle: f64) -> Ordering {
        let sum = |cost: &Self| cost.cycles as f64 * bytes_a_cycle + cost.dram_bytes as f64;
        let order = sum(self).total_cmp(&sum(other));
        order.then(self.cycles.cmp(&other.cycles))
    }
}

/// The time of one pass, as the estimator replays it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Price {
    pub engine: Engine,
    pub vector: bool,
    pub spmm: bool,
    pub fill: i64,
    pub span: i64,
    pub tail: i64,
    pub skew: i64,
    pub riding: i64,
    pub lead_steps: i64,
    pub first_row_steps: i64,
    pub steps: i64,
    /// The cycles in which the vector unit reads one of the buffers behind the array.
    pub resume: i64,
    /// The cycles of each run of the vector unit, for a pass that takes several.
    pub runs: Runs,
    /// How many tiles it reads or writes at an address that changes with the step.
    pub moving: i64,
}
impl Default for Price {
    /// A pass of one step that takes no time.
    fn default() -> Self {
        Self {
            engine: Engine::None,
            vector: false,
            spmm: false,
            fill: 0,
            span: 0,
            tail: 0,
            skew: 0,
            riding: 0,
            lead_steps: 0,
            first_row_steps: 0,
            steps: 1,
            resume: 0,
            runs: Runs::default(),
            moving: 0,
        }
    }
}

impl Price {
    /// The units it has times for.
    pub fn units(&self) -> Units {
        Units {
            matrix_op: match self.engine {
                Engine::None => None,
                Engine::Array => Some(MatrixOpUnit::Array),
                Engine::MatrixVector => Some(MatrixOpUnit::MatrixVector),
            },
            sparse: self.spmm,
            vector: self.vector,
        }
    }
}

/// The unit whose lane a matrix op takes in a schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Engine {
    #[default]
    None,
    Array,
    MatrixVector,
}
impl Engine {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Array => "mma",
            Self::MatrixVector => "mvm",
        }
    }
}
impl Plan {
    /// How many elements a tile has to have room for, where a pass goes past the end of
    /// its last row; None where it does not.
    pub fn room_past(&self, id: BufferId, part: Option<&Window>, padded: &Padded) -> Option<i64> {
        let buffer = &self.buffers[id];
        // Where the first row starts in its dims, at most.
        let (mut first, mut row) = (0, 1);
        for (nth, dim) in buffer.tile.iter().enumerate().skip(padded.from).rev() {
            let start = part.map(|part| part.start[nth]).unwrap_or_default();
            let moved = |(at, by): (usize, i64)| (self.loops[at].steps - 1) * by;
            first += (start.at + start.moves.map_or(0, moved)) * row;
            row *= dim.size;
        }
        let taken = padded.taken();
        let last = if padded.from == 0 {
            taken
        } else {
            buffer.elements()
        };
        (first + taken > row).then_some(first + last)
    }
    pub fn clear(&mut self) {
        self.tile = Dims::default();
        self.loops = Few::default();
        self.mapping = None;
        self.buffers.clear();
        self.passes.clear();
        self.order.clear();
        self.sparse = None;
        self.tables.clear();
        self.has_two_in_flight = false;
        self.cost = Cost::default();
    }

    /// The tile that says where the blocks of an input or a result start, if it is blocks of rows.
    pub fn table_of(&self, end: End) -> Option<BufferId> {
        let table = self.tables.iter().find(|table| table.end == end)?;
        Some(table.buffer)
    }

    /// Forgets what was chosen for the plan since its passes and buffers were made: the slots,
    /// the banks, the split of the tile and the prices.
    pub fn forget_choices(&mut self) {
        for buffer in self.buffers.iter_mut() {
            (buffer.slots, buffer.bank_group) = (1, None);
        }
        for pass in self.passes.iter_mut() {
            pass.price = Price::default();
        }
        (self.mapping, self.cost) = (None, Cost::default());
    }

    /// The loops that step an axis.
    pub fn loops_of(&self, axis: usize) -> Loops {
        let loops = self.loops.iter().enumerate();
        let steps = loops.filter(|(_, l)| l.axis == axis);
        steps.fold(Loops::default(), |all, (p, _)| all.with(Loops::one(p)))
    }
    /// The steps of these loops together.
    pub fn count(&self, loops: Loops) -> i64 {
        loops.iter().map(|p| self.loops[p].steps).product()
    }
    pub fn index(&self, loops: Loops, position: &Position) -> i64 {
        loops
            .iter()
            .fold(0, |index, p| index * self.loops[p].steps + position[p])
    }
    pub fn runs(&self, steps: &Steps, position: &Position) -> bool {
        steps
            .iter()
            .all(|c| c.test.holds(self.index(c.loops, position)))
    }
    /// The steps of the whole nest.
    pub fn steps(&self) -> i64 {
        self.loops.iter().map(|l| l.steps).product()
    }
    /// The position of the next step, None behind the last.
    pub fn next(&self, mut position: Position) -> Option<Position> {
        for (at, l) in position.iter_mut().zip(self.loops.iter()).rev() {
            *at += 1;
            if *at < l.steps {
                return Some(position);
            }
            *at = 0;
        }
        None
    }
    pub fn positions(&self) -> impl Iterator<Item = Position> + '_ {
        std::iter::successors(Some(Position::default()), |&at| self.next(at))
    }

    /// On how many steps all conditions hold.
    pub fn times(&self, steps: &Steps) -> i64 {
        let mut total = self.steps();
        let mut tested = Loops::default();
        for (i, first) in steps.iter().enumerate() {
            if steps[..i].iter().any(|c| c.loops == first.loops) {
                continue;
            }
            if tested.meets(first.loops) {
                return self.positions().filter(|at| self.runs(steps, at)).count() as i64;
            }
            tested = tested.with(first.loops);
            total = total / self.count(first.loops) * self.times_of(first.loops, steps);
        }
        total
    }
    /// On how many indices of these loops the conditions on them hold.
    pub fn times_of(&self, loops: Loops, steps: &Steps) -> i64 {
        let (mut low, mut high, mut every) = (0, self.count(loops), 1);
        for condition in steps.iter().filter(|c| c.loops == loops) {
            match condition.test {
                Test::Is(n) => (low, high) = (low.max(n), high.min(n + 1)),
                Test::Above(n) => low = low.max(n + 1),
                Test::Below(n) => high = high.min(n),
                Test::Starts(n) => every = lcm(every, n),
            }
        }
        (ceil(high, every) - ceil(low, every)).max(0)
    }

    /// How many blocks of its tensor a dim comes to, and the one it holds.
    pub fn blocks(&self, dim: &Dim) -> i64 {
        if dim.stretched {
            return 1;
        }
        let blocks = ceil(self.count(dim.loops), dim.hold);
        dim.wrap.map_or(blocks, |wrap| wrap.min(blocks))
    }
    pub fn block(&self, dim: &Dim, position: &Position) -> i64 {
        self.index(dim.loops, position) / dim.hold % self.blocks(dim)
    }

    /// How many blocks ahead of its pass an input is loaded: one slot holds
    /// the block in use, and one more the block of a pass still running.
    pub fn loads_ahead(&self, buffer: &Buffer) -> i64 {
        (buffer.slots - 1 - i64::from(self.has_two_in_flight)).max(0)
    }

    /// Whether the loads of a buffer are those of the step behind it.
    pub fn is_loaded_ahead(&self, buffer: BufferId) -> bool {
        let own = &self.buffers[buffer];
        self.loads_ahead(own) > 0 && own.tile.iter().any(|dim| self.blocks(dim) > 1)
    }

    /// Where a step issues the load of a buffer among all: first what it loads for
    /// itself, then what the first step finds loaded, each as the passes need them. For
    /// one pass the tiles with two slots come first, since a load into the only slot waits
    /// until the step before has read it. Then come the operands of its matrix op ahead of
    /// what the stages behind it read, the largest first.
    pub fn load_rank(&self, buffer: BufferId) -> (bool, usize, bool, bool, Reverse<i64>) {
        let own = &self.buffers[buffer];
        let is_once = own.tile.iter().all(|dim| self.blocks(dim) == 1);
        let mut reads = self.order.iter().enumerate().filter_map(|(nth, &id)| {
            let pass = &self.passes[id];
            let is_own = |read: &Read| matches!(read.held, Held::Tile(tile, _) if tile == buffer);
            let read = pass.reads.iter().position(is_own)?;
            let mut ops = pass
                .ops
                .iter()
                .filter(|op| matches!(op.placed, Placed::Stage { fetch: Some(_) }));
            let is_beside = |op: &PassOp| op.operands.contains(&Operand::Read(read as u8));
            Some((nth, pass.units.matrix_op.is_some() && ops.any(is_beside)))
        });
        let (needed, is_beside) = reads.next().unwrap_or((self.order.len(), false));
        (
            is_once || self.loads_ahead(own) > 0,
            needed,
            own.slots == 1,
            is_beside,
            Reverse(own.stored_as.bytes(own.elements())),
        )
    }

    /// The place in the order of the last pass that writes a buffer; the first
    /// one for a buffer that a load fills.
    pub fn made_at(&self, buffer: BufferId) -> usize {
        let writes = |&id: &PassId| {
            let mut writes = self.passes[id].writes.iter();
            writes.any(|write| write.into == buffer)
        };
        self.order.iter().rposition(writes).unwrap_or(0)
    }

    /// Puts the buffers in the order the passes first name them: what a pass
    /// reads, writes, then its scratch tables. A buffer none names is dropped. Gives where
    /// each one went.
    pub fn number_buffers(&mut self) -> Vec<Option<BufferId>> {
        let mut places: Vec<Option<BufferId>> = vec![None; self.buffers.len()];
        let mut count = 0;
        for &id in &self.order {
            let pass = &mut self.passes[id];
            let reads = pass
                .reads
                .iter_mut()
                .filter_map(|read| match &mut read.held {
                    Held::Tile(buffer, _) => Some(buffer),
                    Held::Input(_) => None,
                });
            let writes = pass.writes.iter_mut().map(|write| &mut write.into);
            let scratch = pass.scratch.iter_mut().map(|(_, buffer)| buffer);
            let copies = pass.loads.iter_mut().chain(&mut pass.stores);
            let copied = copies.map(|copy| &mut copy.buffer);
            for buffer in reads.chain(writes).chain(scratch).chain(copied) {
                *buffer = *places[*buffer].get_or_insert_with(|| {
                    count += 1;
                    count - 1
                });
            }
        }
        if let Some(sparse) = &mut self.sparse {
            let arrays = [
                &mut sparse.data,
                &mut sparse.indices,
                &mut sparse.pointers,
                &mut sparse.table,
            ];
            for buffer in arrays.into_iter().chain(&mut sparse.counts) {
                *buffer = places[*buffer].unwrap_or(*buffer);
            }
        }
        for table in &mut self.tables {
            table.buffer = *places[table.buffer].get_or_insert_with(|| {
                count += 1;
                count - 1
            });
        }
        let went = places.clone();
        for at in 0..places.len() {
            while let Some(place) = places[at].filter(|&place| place != at) {
                self.buffers.swap(at, place);
                places.swap(at, place);
            }
        }
        self.buffers.truncate(count);
        went
    }

    /// After how many steps of a loop, all others standing still, a tile
    /// holds another block; None when it keeps its block all along.
    pub fn advance(&self, tile: &Tile, position: usize) -> Option<i64> {
        let moves = |dim: &&Dim| dim.loops.contains(position) && !dim.stretched;
        let dims = tile.iter().filter(moves);
        dims.map(|dim| self.stays(dim, position))
            .filter(|&every| every < self.loops[position].steps)
            .min()
    }
    /// For how many steps of one of its loops, all others standing still, a dim
    /// keeps its block.
    pub fn stays(&self, dim: &Dim, position: usize) -> i64 {
        (dim.hold / self.count(dim.loops.inside(position))).max(1)
    }

    /// The steps on which a load brings a block: those its values ask for,
    /// and of these the first of every run on one block. An input whose slots
    /// hold all the blocks its inner loops come back to loads each of them
    /// once per sweep of these loops.
    pub fn load_steps(&self, buffer: &Buffer, load: &DmaCopy) -> Result<Steps, Refusal> {
        let mut steps = load.on;
        let dims = || buffer.tile.iter().filter(|dim| !dim.loops.is_empty());
        let one_way = |dim: &Dim| {
            dim.wrap.is_none() && dims().filter(|d| d.loops.meets(dim.loops)).count() == 1
        };
        let slots = if load.on.is_empty() && dims().all(one_way) {
            buffer.slots
        } else {
            1
        };
        let mut blocks = 1;
        for (position, l) in self.loops.iter().enumerate().rev() {
            // On a single step of a loop the tile stays on one block.
            let is_single =
                |on: &Condition| matches!(on.test, Test::Is(_)) && on.loops.contains(position);
            if load.on.iter().any(is_single) || self.times_of(Loops::one(position), &load.on) == 1 {
                continue;
            }
            let advance = self.advance(&buffer.tile, position);
            let test = advance.map_or(Test::Is(0), Test::Starts);
            if test != Test::Starts(1) {
                steps.push(Condition {
                    loops: Loops::one(position),
                    test,
                })?;
            }
            if let Some(every) = advance {
                blocks *= ceil(l.steps, every);
                if blocks > slots {
                    break;
                }
            }
        }
        Ok(steps)
    }

    /// The steps on which a store sends a tile: those its values ask for, and
    /// of these the last visit to the tile.
    pub fn store_steps(&self, buffer: &Buffer, store: &DmaCopy) -> Result<Steps, Refusal> {
        let mut steps = store.on;
        for (position, l) in self.loops.iter().enumerate() {
            match self.advance(store.tile(buffer), position) {
                Some(1) => {}
                Some(every) => {
                    return Err(Refusal::unbuilt(format!(
                        "a result's tile stays for {every} steps of a loop; its store is not built"
                    )))
                }
                None if l.steps == 1 || store.on.iter().any(|c| c.loops.contains(position)) => {}
                None => steps.push(Condition {
                    loops: Loops::one(position),
                    test: Test::Is(l.steps - 1),
                })?,
            }
        }
        Ok(steps)
    }
}

/// The tiles a step of a flash attention keeps on chip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    Query,
    Key,
    Value,
    QueryScale,
    KeyScale,
    ValueScale,
    Mask,
    Output,
    RunningMax,
    RunningSum,
    Context,
    Scores,
    Probabilities,
    ProbabilityScale,
    RowTemporary,
    Alpha,
    ResidualQuery,
    ResidualKey,
    ResidualValue,
    ResidualMask,
    ResidualScores,
    ResidualProbabilities,
    ResidualContext,
    ResidualMax,
    /// The maximum and the sum of each row as they are stored, if not as the scores are.
    Statistics,
    // Of the backward of an attention alone.
    /// The query as a GEMM's weight: `[head, rows]`.
    QuerySwapped,
    /// The key as rows of features: `[head, keys]`.
    KeySwapped,
    /// The gradient of the result, and the same as a GEMM's rows.
    Gradient,
    GradientSwapped,
    /// Of each row, the sum of gradient times result.
    RowGradient,
    /// The gradient of the probabilities.
    ScoreGradient,
    /// What a step adds to a gradient.
    QueryPart,
    KeyPart,
    ValuePart,
    /// The gradient of the query's block, and of a whole head of key and value.
    QueryGradient,
    KeyGradient,
    ValueGradient,
    /// Of a backward on codes: the scales of the swapped query and key, of the gradient's
    /// codes, and the gradient itself beside them.
    QuerySwappedScale,
    KeySwappedScale,
    GradientScale,
    GradientSwappedScale,
    PlainGradient,
    /// What it quantizes itself: the probabilities, and the gradient of the scores along
    /// the rows and along the keys.
    ProbabilityCodes,
    ErrorByRows,
    ErrorByRowsScale,
    ErrorByKeys,
    ErrorByKeysScale,
}

impl Part {
    pub const ALL: [Self; 47] = [
        Self::Query,
        Self::Key,
        Self::Value,
        Self::QueryScale,
        Self::KeyScale,
        Self::ValueScale,
        Self::Mask,
        Self::Output,
        Self::RunningMax,
        Self::RunningSum,
        Self::Context,
        Self::Scores,
        Self::Probabilities,
        Self::ProbabilityScale,
        Self::RowTemporary,
        Self::Alpha,
        Self::ResidualQuery,
        Self::ResidualKey,
        Self::ResidualValue,
        Self::ResidualMask,
        Self::ResidualScores,
        Self::ResidualProbabilities,
        Self::ResidualContext,
        Self::ResidualMax,
        Self::Statistics,
        Self::QuerySwapped,
        Self::KeySwapped,
        Self::Gradient,
        Self::GradientSwapped,
        Self::RowGradient,
        Self::ScoreGradient,
        Self::QueryPart,
        Self::KeyPart,
        Self::ValuePart,
        Self::QueryGradient,
        Self::KeyGradient,
        Self::ValueGradient,
        Self::QuerySwappedScale,
        Self::KeySwappedScale,
        Self::GradientScale,
        Self::GradientSwappedScale,
        Self::PlainGradient,
        Self::ProbabilityCodes,
        Self::ErrorByRows,
        Self::ErrorByRowsScale,
        Self::ErrorByKeys,
        Self::ErrorByKeysScale,
    ];

    /// Its name in the loop nest.
    pub fn name(self) -> &'static str {
        match self {
            Self::Query => "q",
            Self::Key => "k",
            Self::Value => "v",
            Self::QueryScale => "q_scale",
            Self::KeyScale => "k_scale",
            Self::ValueScale => "v_scale",
            Self::Mask => "mask",
            Self::Output => "out",
            Self::RunningMax => "m",
            Self::RunningSum => "l",
            Self::Context => "opv",
            Self::Scores => "s",
            Self::Probabilities => "p",
            Self::ProbabilityScale => "p_scale",
            Self::RowTemporary => "row_tmp",
            Self::Alpha => "alpha",
            Self::ResidualQuery => "res_q",
            Self::ResidualKey => "res_k",
            Self::ResidualValue => "res_v",
            Self::ResidualMask => "res_mask",
            Self::ResidualScores => "res_s",
            Self::ResidualProbabilities => "res_p",
            Self::ResidualContext => "res_pv",
            Self::ResidualMax => "res_m",
            Self::Statistics => "kept",
            Self::QuerySwapped => "q_t",
            Self::KeySwapped => "k_t",
            Self::Gradient => "g",
            Self::GradientSwapped => "g_t",
            Self::RowGradient => "d",
            Self::ScoreGradient => "dp",
            Self::QueryPart => "dq_part",
            Self::KeyPart => "dk_part",
            Self::ValuePart => "dv_part",
            Self::QueryGradient => "dq",
            Self::KeyGradient => "dk",
            Self::ValueGradient => "dv",
            Self::QuerySwappedScale => "q_t_scale",
            Self::KeySwappedScale => "k_t_scale",
            Self::GradientScale => "g_scale",
            Self::GradientSwappedScale => "g_t_scale",
            Self::PlainGradient => "g_plain",
            Self::ProbabilityCodes => "p_codes",
            Self::ErrorByRows => "ds_r",
            Self::ErrorByRowsScale => "ds_r_scale",
            Self::ErrorByKeys => "ds_k",
            Self::ErrorByKeysScale => "ds_k_scale",
        }
    }
}
