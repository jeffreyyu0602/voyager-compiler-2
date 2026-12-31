//! Bufferization: a module of tensors becomes one of buffers, in which every
//! kernel is the loop nest its plan asks for.
//!
//! * `places`: decides in which buffer each tensor of the function lies. `walk`
//!   tells whether a place is right, `parts` which part of a tensor an op means.
//! * `function`: writes the function.
//! * `kernel`, `dispatch`: the nest of a kernel.
//! * `numbers`: the numbers that only the run knows, which the CPU keeps.
//! * `attention`: the plan of a flash attention.
//! * `sparse`: what the nest of one with a sparse matrix has beside.
//! * `create`: short functions that make one operation each.
//! * `cleanup`: equal operations merged, dead ones erased.
use super::ir::check::{check, Stage};
use super::ir::module::{fail, Arg, Module, OpId, Result, Space, Type, ValueId};
use super::plan::{Buffer, DmaCopy, Mapping, PassId, Plan, Price};
use attention::Attention;
use function::Writer;
pub use kernel::{sizes, At, Nest};
use places::Places;
use std::collections::{HashMap, HashSet};
pub use walk::{loads_of, stores_of};

pub mod attention;
pub mod cleanup;
pub mod create;
pub mod dispatch;
mod function;
mod kernel;
mod numbers;
pub(crate) mod parts;
mod places;
mod sparse;
mod walk;

/// The dtype in which PyTorch holds a value, by the value's name, where it is
/// not the one the chip stores.
pub type Dtypes = HashMap<String, String>;

/// Of each buffer that shares banks: its group, whose buffers share theirs, and its
/// place among them. By the name of the buffer.
pub type Banks = HashMap<String, (i64, i64)>;

/// What is known of a module of buffers and is no argument of its operations, by
/// the names it has. Bufferization fills it, and nothing changes it after. `banks`
/// decides how the program comes out; the others serve the estimator and the check of
/// the numbers. A pass is given only the table it needs.
#[derive(Default)]
pub struct Metadata {
    pub dtypes: Dtypes,
    /// What memory planning follows: the planner chose and priced it.
    pub banks: Banks,
    pub runs: HashMap<String, Run>,
    /// Of a copy that moves the entries of a sparse matrix: the share of the
    /// tile they are expected to fill.
    pub filled: HashMap<String, f64>,
    /// By the name of a value of the module of tensors, that of the buffer it
    /// lies in or of its number.
    pub stands: HashMap<String, String>,
    /// The names of those that have no place of their own: blocks of rows, which lie in these.
    pub blocks: HashSet<String>,
}

/// What reports say of a dispatch.
#[derive(Clone, Debug)]
pub struct Run {
    pub price: Price,
    /// The most slots a buffer of its kernel has.
    pub slots: i64,
    /// The elements of a tile and the steps, by the loops a tile may cut.
    pub tile: Vec<i64>,
    pub grid: Vec<i64>,
}

/// How each kernel of a module runs.
pub type Kernels = HashMap<OpId, Kernel>;
/// The pieces that lie in the memory of their cat: the cat, and which piece of it.
pub type Pieces = HashSet<(OpId, usize)>;

#[derive(Clone, Debug)]
pub enum Kernel {
    Nest(Planned),
    Attention(Attention),
    /// The op `op` with this tile and so many steps along each axis, in a schedule that its
    /// backend writes. `block`: the kernel that it runs again and again, if it does.
    Scheduled {
        op: OpId,
        tile: Vec<i64>,
        grid: Vec<i64>,
        block: Option<Box<Block>>,
    },
}

/// A kernel in a module of its own, and its plan.
#[derive(Clone, Debug)]
pub struct Block {
    pub module: Module,
    pub dtypes: Dtypes,
    pub kernel: OpId,
    pub planned: Planned,
}

/// A kernel's plan. Its ids are those of the kernel's region.
#[derive(Clone, Debug)]
pub struct Planned {
    pub plan: Plan,
    /// The values the region reads from outside, by the numbers the plan gives
    /// them.
    pub inputs: Vec<ValueId>,
    /// The axes a tile may cut.
    pub axes: Vec<usize>,
}

/// The elements of a tile along the axes it may cut, and the steps.
pub fn tile_and_grid(plan: &Plan, axes: &[usize]) -> (Vec<i64>, Vec<i64>) {
    let tile = axes.iter().map(|&axis| plan.tile[axis]);
    let grid = axes.iter().map(|&axis| plan.count(plan.loops_of(axis)));
    (tile.collect(), grid.collect())
}

/// What a backend decides of a loop nest.
pub trait Lowering {
    /// How the tile of a buffer lies in memory.
    fn allocation(&self, buffer: &Buffer) -> Allocation;
    /// Whether a load or a store can move a tile if the tensor lies so in DRAM, as in a part
    /// of a larger buffer. The plan knows the tensor alone.
    fn reaches(&self, _buffer: &Buffer, _copy: &DmaCopy, _there: &Type) -> bool {
        true
    }
    /// Allocates what the passes need beside the tiles of the plan: `Nest::own`.
    fn own_tiles(
        &self,
        _nest: &Nest<'_>,
        _m: &mut Module,
        _metadata: &mut Metadata,
    ) -> Result<Vec<ValueId>> {
        Ok(vec![])
    }
    /// Writes a pass at the indices of a step.
    fn pass(
        &self,
        nest: &Nest<'_>,
        m: &mut Module,
        metadata: &mut Metadata,
        pass: PassId,
        at: &At,
    ) -> Result<()>;
    /// Loads the block of `from` that starts at `starts` into a tile.
    fn load(
        &self,
        m: &mut Module,
        from: ValueId,
        into: ValueId,
        starts: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        m.load(from, into, starts, how)
    }
    /// Stores a tile as the block of `into` that starts at `starts`.
    fn store(
        &self,
        m: &mut Module,
        from: ValueId,
        into: ValueId,
        starts: Vec<Arg>,
        how: Vec<(&str, Arg)>,
    ) -> Result<()> {
        m.store(from, into, starts, how)
    }
    /// Whether a unit streams the first operand of an op: a single number that it adds or
    /// multiplies then has to stand second.
    fn streams_first(&self) -> bool {
        false
    }
    /// Fills the region of a kernel with a schedule of the backend's own.
    /// `buffers`: by value around the kernel that it reads, its buffer; `outputs`: those of its
    /// results.
    fn scheduled(
        &self,
        _kernel: OpId,
        _m: &mut Module,
        _metadata: &mut Metadata,
        _buffers: &HashMap<ValueId, ValueId>,
        _outputs: &[ValueId],
    ) -> Result<()> {
        fail("a schedule of its own")
    }
    /// Whether the CPU itself keeps a result of one element that it computes from others,
    /// and no buffer in DRAM holds it.
    fn keeps_numbers(&self) -> bool;
    /// How an array runs a tile: the `mapping` of a `voyager.dispatch`.
    fn mapping(&self, mapping: &Mapping) -> Arg;
}

/// What a `voyager.alloc` is given for one slot of a tile.
pub struct Allocation {
    /// The ops see the tile in the dims of the plan, through a view of this shape.
    pub shape: Vec<i64>,
    pub space: Space,
    /// The arguments that a `Dialect` adds.
    pub attributes: Vec<(&'static str, Arg)>,
}

/// The module with loops and buffers, and its metadata.
pub fn bufferize(
    module: &Module,
    dtypes: &Dtypes,
    kernels: &Kernels,
    pieces: &Pieces,
    lowering: &dyn Lowering,
) -> Result<(Module, Metadata)> {
    let function = module[module[module.body].operations[0]].regions[0];
    let mut writer = Writer {
        from: module,
        held: dtypes,
        kernels,
        lowering,
        places: Places::decide(module, dtypes, kernels, pieces, lowering, function)?,
        to: Module::default(),
        metadata: Metadata::default(),
        stands: HashMap::new(),
        slices: HashMap::new(),
        tables: HashMap::new(),
        wider: HashMap::new(),
        numbers: HashMap::new(),
    };
    writer.write_function()?;
    let Writer {
        mut to,
        mut metadata,
        stands,
        places,
        ..
    } = writer;
    let merged = cleanup::clean(&mut to)?;
    let in_blocks = places.in_blocks();
    for (old, new) in stands {
        if let Arg::Value(new) = new {
            let new = *merged.get(&new).unwrap_or(&new);
            // A part that nobody reads is gone.
            if to.has(new) && !in_blocks.contains(&old) {
                metadata
                    .stands
                    .insert(module[old].name.clone(), to[new].name.clone());
            }
        }
    }
    let names = in_blocks.iter().map(|&value| module[value].name.clone());
    metadata.blocks = names.collect();
    check(&to, Stage::Bufferized)?;
    Ok((to, metadata))
}
