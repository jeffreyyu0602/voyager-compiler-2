//! The Rust part of the compiler, as Python's module `_native`. Shared code and
//! each backend lie beside the Python they belong to.
use pyo3::prelude::*;

mod backend {
    pub mod voyager;
}
mod codegen {
    pub mod bufferize;
    pub mod ir;
    pub mod memory;
    pub mod plan;
    pub mod simplify;
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    backend::voyager::add_to(m)?;
    codegen::ir::add_to(m)
}
