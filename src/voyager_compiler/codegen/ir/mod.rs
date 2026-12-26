//! The IR of the compiler: FX's graph and PyTorch's op schemas, with regions,
//! buffers and loops as in MLIR.
//!
//! * `module`: operations, regions, values, types, and the functions that edit
//!   them.
//! * `ops`: the list of ops, with their schemas.
//! * `rules`: what must hold of each op of ours, and the types of its results.
//! * `views`: where the elements lie that a view of PyTorch gives.
//! * `check`: the checker.
//! * `numbers`: the indices and conditions the CPU computes.
//! * `interpret`: runs a module on tensors.
//! * `print`: the text.
//! * `import`: from an FX graph; `layouts`: what its ops with a layout become.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

mod array;
pub mod check;
mod import;
pub mod interpret;
pub mod layouts;
pub mod module;
pub mod numbers;
pub mod ops;
pub mod print;
mod rules;
pub mod views;

/// Adds what Python calls to its module.
pub fn add_to(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("LAYOUT_TWINS", layouts::LAYOUT_TWINS)?;
    m.add("TOLD_BY_TYPES", layouts::TOLD_BY_TYPES)?;
    m.add_function(wrap_pyfunction!(load_ops, m)?)?;
    m.add_function(wrap_pyfunction!(import_fx, m)?)?;
    m.add_function(wrap_pyfunction!(run_module, m)?)?;
    m.add_function(wrap_pyfunction!(run_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(block_tables, m)?)
}

impl From<module::Error> for PyErr {
    fn from(error: module::Error) -> Self {
        PyValueError::new_err(error.0)
    }
}

/// A module, as Python hands it from pass to pass.
#[pyclass(frozen, name = "Module")]
pub struct PyIr(pub module::Module);

#[pymethods]
impl PyIr {
    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

/// Takes PyTorch's part of the op list, as `ops::load` does.
#[pyfunction]
fn load_ops(torch: Vec<(String, Option<String>, bool)>) -> PyResult<()> {
    Ok(ops::load(torch)?)
}

/// The FX graph `model` as a module, with the node of each kernel and the dtypes
/// PyTorch holds its values in.
#[pyfunction]
fn import_fx<'py>(
    model: &Bound<'py, PyAny>,
) -> PyResult<(PyIr, import::Kernels<'py>, interpret::Dtypes)> {
    let (module, kernels, dtypes) = import::import_fx(model)?;
    check::check(&module, check::Stage::Fused)?;
    Ok((PyIr(module), kernels, dtypes))
}

/// Runs `module` on `inputs`: `interpret` of the Python package.
#[pyfunction]
fn run_module<'py>(
    module: &PyIr,
    inputs: Vec<Bound<'py, PyAny>>,
    parameter: Bound<'py, PyAny>,
    dtypes: interpret::Dtypes,
    seen: Option<Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    interpret::Interpreter::new(&module.0, &dtypes, parameter, seen)?.run(inputs)
}

/// The block tables that a kernel reads, and those it writes, by name.
#[pyfunction]
fn block_tables(
    module: &PyIr,
    kernel: &str,
    known: Vec<String>,
) -> PyResult<(Vec<String>, Vec<String>)> {
    Ok(interpret::block_tables(&module.0, kernel, &known)?)
}

/// Runs one kernel of `module` alone: `interpret_kernel` of the Python package.
#[pyfunction]
fn run_kernel<'py>(
    module: &PyIr,
    kernel: &str,
    given: &Bound<'py, PyDict>,
    wanted: Vec<String>,
    parameter: Bound<'py, PyAny>,
    dtypes: interpret::Dtypes,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let mut interpreter = interpret::Interpreter::new(&module.0, &dtypes, parameter, None)?;
    interpreter.run_kernel(kernel, given, wanted)
}
