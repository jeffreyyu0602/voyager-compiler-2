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
use crate::backend::voyager::hardware::{ceil, lcm};
pub use crate::backend::voyager::program::{Dtype, OpId, Program, Reduction, ValueId};
use crate::backend::voyager::refusal::Refusal;
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};
use std::convert::Infallible;
use std::fmt::{self, Debug, Formatter};
use std::ops::{Deref, DerefMut};

/// More dims or loops than any plan needs; a kernel with more is refused.
pub const MAX_RANK: usize = 8;
/// The most operands a pass's op has: those of a sparse block-scaled matmul.
const MAX_OPERANDS: usize = 12;
/// The most runs of the pipeline one pass has: those of a layer norm.
const MAX_PHASES: usize = 4;

pub type BufferId = usize;
pub type PassId = usize;
/// The index of each loop on one step, outermost first.
pub type Position = [i64; MAX_RANK];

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
            Refusal::unbuilt(format!("a plan with more than {N} of a kind is not built"))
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
impl<'a, 'py, const N: usize> FromPyObject<'a, 'py> for Few<i64, N> {
    type Error = PyErr;
    fn extract(x: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Self::collect(x.extract::<Vec<i64>>()?)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.reason))
    }
}

impl<'py, T: Copy, const N: usize> IntoPyObject<'py> for Few<T, N>
where
    T: IntoPyObject<'py>,
{
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        PyTuple::new(py, self.items[..self.length].iter().copied())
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
/// kernel's rewritten program.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// Elements per axis of the kernel's iteration space.
    pub tile: Dims,
    /// Outermost first.
    pub loops: Few<Loop>,
    pub mapping: Option<Mapping>,
    pub buffers: Recycled<Buffer>,
    pub passes: Recycled<Pass>,
    /// The passes in the order they run.
    pub order: Vec<PassId>,
    pub sparse: Option<Sparse>,
    /// How many steps a store trails the pass that made its tile: one in a
    /// kernel with a product, whose passes overlap.
    pub store_lag: i64,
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
    pub split_batch: bool,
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
        Self(self.0 & !(u8::MAX >> (MAX_RANK - 1 - position)))
    }
    /// Outermost first.
    pub fn iter(self) -> impl DoubleEndedIterator<Item = usize> {
        (0..MAX_RANK).filter(move |&position| self.contains(position))
    }
}

impl<'py> IntoPyObject<'py> for Loops {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        PyTuple::new(py, self.iter().collect::<Vec<_>>())
    }
}

/// One dim of a tile, and the blocks of the tensor it holds one after another:
/// on index `i` of its loops, block `i / hold`, counted modulo `wrap`.
#[derive(Clone, Copy, Debug, PartialEq, IntoPyObject)]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, IntoPyObject)]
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
impl<'py> IntoPyObject<'py> for Test {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            Self::Is(n) => ("==", n),
            Self::Above(n) => (">", n),
            Self::Below(n) => ("<", n),
            Self::Starts(n) => ("starts", n),
        }
        .into_pyobject(py)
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
#[derive(Clone, Copy, Debug, Default, PartialEq, IntoPyObject)]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, IntoPyObject)]
pub struct Start {
    pub at: i64,
    pub moves: Option<(usize, i64)>,
}

/// How a copy moves data between a tensor in DRAM and a tile. Everything it
/// lists by dim counts the dims of the tile it lands or stores.
#[derive(Clone, Copy, Debug, Default, PartialEq, IntoPyObject)]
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
    /// Where a store's first block lies in the whole result.
    pub place: Option<Place>,
}
/// Elements in front of the tensor's own, how many of those there are, and
/// what stands outside them.
#[derive(Clone, Copy, Debug, Default, PartialEq, IntoPyObject)]
pub struct Pad {
    pub before: Dims,
    pub bounds: Dims,
    pub fill: f64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, IntoPyObject)]
pub struct Place {
    /// Below zero for a result that starts inside its first block.
    pub start: Dims,
    pub whole: Dims,
}

/// One copy between DRAM and a buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DmaCopy {
    /// The kernel's input a load reads, or the result a store writes, by
    /// position.
    pub tensor: usize,
    pub name: Name,
    pub moves: Moves,
    /// Its own tile, when that is not the buffer's.
    pub tile: Option<Tile>,
    /// The dtypes, computed as and stored as, of a cat's piece whose tile has
    /// others. The copy converts nothing.
    pub other_types: Option<(Dtype, Dtype)>,
    /// The steps the kernel's values ask for. `Plan::load_steps` and
    /// `store_steps` add those the loops ask for.
    pub on: Steps,
}

impl DmaCopy {
    pub fn tile<'a>(&'a self, buffer: &'a Buffer) -> &'a Tile {
        self.tile.as_ref().unwrap_or(&buffer.tile)
    }
    /// The tile as the copy itself moves it.
    pub fn landed<'a>(&'a self, buffer: &'a Buffer) -> &'a Tile {
        self.moves.landed.as_ref().unwrap_or(self.tile(buffer))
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
    pub name: Name,
    pub computed_as: Dtype,
    pub stored_as: Dtype,
    pub tile: Tile,
    pub slots: i64,
    /// Buffers of one group share banks, in the order of the buffers. None in a
    /// build without banks.
    pub bank_group: Option<usize>,
    /// The tile a running value alternates with.
    pub twin_of: Option<BufferId>,
    /// The copies of all of it.
    pub load: Option<DmaCopy>,
    pub store: Option<DmaCopy>,
}
impl Default for Buffer {
    fn default() -> Self {
        Self {
            name: Name::default(),
            computed_as: Dtype::default(),
            stored_as: Dtype::default(),
            tile: Tile::default(),
            slots: 1,
            bank_group: None,
            twin_of: None,
            load: None,
            store: None,
        }
    }
}
impl Reset for Buffer {
    fn reset(&mut self) {
        // Not the whole of it, which is mostly room for copies.
        self.tile.truncate(0);
        self.slots = 1;
        self.bank_group = None;
        self.twin_of = None;
        self.load = None;
        self.store = None;
    }
}
impl Buffer {
    pub fn elements(&self) -> i64 {
        self.tile.iter().map(|dim| dim.size).product()
    }
}

/// The name of a buffer or a copy, written out only for the plan that wins.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Name {
    pub stem: Stem,
    pub suffix: Option<&'static str>,
    /// Underscores behind a name that was taken without them.
    pub marks: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stem {
    Value(ValueId),
    /// A second tile of an input, for this value.
    For(ValueId, ValueId),
    Word(&'static str),
    Numbered(&'static str, usize),
}
impl Default for Stem {
    fn default() -> Self {
        Self::Word("")
    }
}
impl Name {
    /// This name, or the first free one with underscores behind it.
    pub fn until(mut self, free: impl Fn(&Self) -> bool) -> Self {
        while !free(&self) {
            self.marks += 1;
        }
        self
    }
    /// Whether this is how the name is written.
    pub fn is(&self, program: &Program, text: &str) -> bool {
        let starts = match self.stem {
            Stem::Value(v) | Stem::For(v, _) => text.starts_with(&*program.values[v].name),
            Stem::Word(word) | Stem::Numbered(word, _) => text.starts_with(word),
        };
        starts && self.text(program) == text
    }
    pub fn text(&self, program: &Program) -> String {
        let name = |v: ValueId| &*program.values[v].name;
        let mut text = match self.stem {
            Stem::Value(v) => name(v).to_owned(),
            Stem::For(input, v) => format!("{}_{}", name(input), name(v)),
            Stem::Word(word) => word.to_owned(),
            Stem::Numbered(word, n) => format!("{word}{n}"),
        };
        if let Some(suffix) = self.suffix {
            text.push('_');
            text.push_str(suffix);
        }
        text.extend(std::iter::repeat_n('_', self.marks));
        text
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
    pub product: Option<ProductUnit>,
    /// The sparse unit, which corrects the array's product.
    pub sparse: bool,
    pub vector: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProductUnit {
    Array,
    MatrixVector,
}

/// What a pass reads: `value` of the program, or without one the buffer
/// itself, such as the partial results of a reduction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Read {
    pub value: Option<ValueId>,
    pub held: Held,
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
    /// None: a view, an op of another unit, or one behind the reducer or the
    /// accumulator, which computes on its few results.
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
    /// The entries one block has room for.
    pub entries_per_block: i64,
    pub blocks_per_tile: i64,
    /// The share of that room the entries are expected to fill.
    pub fill: f64,
    pub data: BufferId,
    pub indices: BufferId,
    pub pointers: BufferId,
    pub table: BufferId,
    /// The entries each slice holds so far, in the kernel that makes it.
    pub counts: Option<BufferId>,
    /// The steps that move blocks: not again while the row tile stays.
    pub on: Steps,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cost {
    pub cycles: i64,
    pub dram_bytes: i64,
}

/// The time of one pass, as the estimator replays it.
#[derive(Clone, Copy, Debug, PartialEq, FromPyObject, IntoPyObject)]
#[pyo3(from_item_all)]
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
        }
    }
}

impl Price {
    /// The units it has times for.
    pub fn units(&self) -> Units {
        Units {
            product: match self.engine {
                Engine::None => None,
                Engine::Array => Some(ProductUnit::Array),
                Engine::MatrixVector => Some(ProductUnit::MatrixVector),
            },
            sparse: self.spmm,
            vector: self.vector,
        }
    }
}

/// The unit whose lane a product takes in a schedule.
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
impl<'py> IntoPyObject<'py> for Engine {
    type Target = PyString;
    type Output = Bound<'py, PyString>;
    type Error = Infallible;
    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Infallible> {
        self.name().into_pyobject(py)
    }
}
impl<'a, 'py> FromPyObject<'a, 'py> for Engine {
    type Error = PyErr;
    fn extract(x: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let name: String = x.extract()?;
        [Self::None, Self::Array, Self::MatrixVector]
            .into_iter()
            .find(|engine| engine.name() == name)
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("no engine is named {name}"))
            })
    }
}

impl Plan {
    pub fn clear(&mut self) {
        self.tile = Dims::default();
        self.loops = Few::default();
        self.mapping = None;
        self.buffers.clear();
        self.passes.clear();
        self.order.clear();
        self.sparse = None;
        self.store_lag = 0;
        self.cost = Cost::default();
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
        (buffer.slots - 1 - self.store_lag).max(0)
    }

    /// Puts the buffers in the order the passes first name them: what a pass
    /// reads, writes, then its scratch tables. A buffer none names is dropped.
    pub fn number_buffers(&mut self) {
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
        for buffer in self.buffers.iter_mut() {
            buffer.twin_of = buffer.twin_of.and_then(|twin| places[twin]);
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
        for at in 0..places.len() {
            while let Some(place) = places[at].filter(|&place| place != at) {
                self.buffers.swap(at, place);
                places.swap(at, place);
            }
        }
        self.buffers.truncate(count);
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
            if self.times_of(Loops::one(position), &load.on) == 1 {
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
}

impl Part {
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
        }
    }
}
