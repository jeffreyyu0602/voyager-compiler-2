//! What the planners of all backends do alike.
//!
//! | Module | What it does |
//! |---|---|
//! | `planned` | the steps ahead of a search, and what a planner gives |
//! | `edges` | moves go to the edges, a cat in front of the results is computed piece by piece |
//! | `moves` | chains of moves become loads and stores |
//! | `kernel` | what each op reads and which loops the dims follow |
//! | `tiles` | every tile and every order of the loops, which is tried next, and which plan wins |
//! | `bound` | the fewest bytes that a tile moves |
//! | `draft`, `copies` | the plan of one tile while it is made: buffers, steps, loads and stores |
//! | `refusal` | why a kernel or a tile has no plan |
use super::ir::module::{Module, OpId, Type};
use super::ir::ops::Target;
use refusal::Refusal;

pub mod bound;
pub mod copies;
pub mod draft;
pub mod edges;
pub mod kernel;
pub mod moves;
pub mod planned;
pub mod refusal;
pub mod tiles;

/// What the units of a backend do, as far as the shared steps ask.
pub trait Units {
    /// The elements of a vector. A fetch repeats whole ones, and the rows of a tile are
    /// whole ones.
    fn lanes(&self) -> i64;

    /// An error if no unit computes an op.
    fn check(&self, module: &Module, op: OpId) -> Result<(), Refusal>;

    /// Whether an op computes each element from one of every operand.
    fn is_elementwise(&self, op: Target) -> bool;

    /// Whether an elementwise op whose result is repeated computes each element once, and
    /// its reader repeats the tile. Else it computes on the repeated operand.
    fn computes_once(&self, op: Target) -> bool;

    /// Whether an op is the matrix op of its kernel: the ops around it follow its loops.
    fn is_matrix_op(&self, module: &Module, op: OpId) -> bool;

    /// Whether the unit of a matrix op reads the operands of an op: the matrix op itself, or
    /// one that it computes ahead of it.
    fn feeds_matrix_op(&self, module: &Module, op: OpId) -> bool;

    /// Whether the unit of a conv or a pool fills in itself what lies outside of the image,
    /// which it takes whole then.
    fn pads_image(&self, module: &Module, op: OpId) -> bool;

    /// Whether a tile can be loaded in this order, by the copy or a unit behind it.
    fn loads_order(&self, order: &[usize]) -> bool;

    /// Whether a store permutes a tile so.
    fn stores_order(&self, order: &[usize]) -> bool;

    /// Whether a unit permutes a tile of this type.
    fn permutes(&self, typ: &Type) -> bool;

    /// Whether a unit pads a value that the kernel computes.
    fn pads_on_chip(&self) -> bool;

    /// Whether several chains of ops in one kernel follow the same loops.
    fn joins_chains(&self) -> bool;
}
