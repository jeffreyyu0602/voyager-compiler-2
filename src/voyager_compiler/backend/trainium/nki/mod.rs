//! The program with its loop nests as NKI (`nki.md`). It decides nothing: what runs, where
//! it lies and in which order the nests say, and which instructions an op becomes the table
//! that also priced it.
//!
//! * `steps`: cuts the program into NKI kernels and statements.
//! * `program`: the files: `program.py`, the manifest and the kernels.
//! * `kernel`: one NKI kernel: its loops, conditions and tiles.
//! * `copies`: the DMAs of a load or a store.
//! * `compute`: the instructions of a dispatch, and those of the pointwise ops.
//! * `rows`: those of the ops along a row.
//! * `tensor`: those that go through TensorE.
//! * `access`: where an operand lies.
mod access;
mod compute;
mod copies;
mod kernel;
mod matrix;
mod program;
mod rows;
mod steps;
mod tensor;

pub use kernel::dtype;
pub use program::{write, Program};
pub use steps::Layers;
