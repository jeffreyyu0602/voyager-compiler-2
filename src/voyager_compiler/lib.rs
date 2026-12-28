//! The Rust part of the compiler, as Python's module `_native`. Shared code and
//! each backend lie beside the Python they belong to.
use pyo3::prelude::*;

mod backend {
    pub mod trainium;
    pub mod voyager;
}
mod codegen {
    pub mod axes;
    pub mod backend;
    pub mod bufferize;
    pub mod fusion;
    pub mod ir;
    pub mod memory;
    pub mod plan;
    pub mod planning;
    pub mod simplify;
}

/// What each backend adds to the IR.
const DIALECTS: &[codegen::ir::ops::Dialect] =
    &[backend::trainium::DIALECT, backend::voyager::DIALECT];

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    backend::trainium::add_to(m)?;
    backend::voyager::add_to(m)?;
    codegen::ir::add_to(m)
}
