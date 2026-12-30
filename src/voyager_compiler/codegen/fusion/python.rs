//! What Python holds of a fused program, whichever backend it is for.
use super::commit::{Derived, Fused, FusedKernel};
use super::earlier::Earlier;
use super::report::Decision;
use super::{fuse, report_text, Options, Refusal};
use crate::codegen::backend::Backend;
use crate::codegen::bufferize::{Kernels, Pieces};
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{Arg, Module};
use crate::codegen::ir::{ops, PyIr};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use std::collections::HashMap;

/// A program with its kernels.
#[pyclass(frozen, name = "Fused")]
pub struct PyFused {
    /// What it stores, for the programs behind it.
    #[pyo3(get)]
    stored: Vec<String>,
    joined: Vec<Derived>,
    #[pyo3(get)]
    pub module: Py<PyIr>,
    /// Those PyTorch holds its values in.
    #[pyo3(get)]
    pub dtypes: Dtypes,
    pub kernels: Vec<FusedKernel>,
    /// What `kernels.json` lists, `decisions.json` of a program, and what a replay came to,
    /// as JSON.
    #[pyo3(get)]
    report: String,
    /// The moves that the host does, as JSON.
    #[pyo3(get)]
    copies: String,
    /// `kernels.txt`.
    #[pyo3(get)]
    text: String,
    /// What the user has to know, to be told with the program's name.
    #[pyo3(get)]
    warnings: Vec<String>,
    #[pyo3(get)]
    decisions: String,
    #[pyo3(get)]
    replay: String,
    /// By path of a new parameter, the module that makes it of others.
    #[pyo3(get)]
    parameters: Vec<(String, Py<PyIr>, Dtypes)>,
    /// By name of a value that is a parameter, the path of that.
    #[pyo3(get)]
    paths: HashMap<String, String>,
    pub origins: HashMap<String, String>,
    /// The pieces that lie in the cat they belong to.
    pub pieces: Pieces,
}

#[pymethods]
impl PyFused {
    /// The name of each kernel, its cycles and the bytes it moves.
    #[getter]
    fn kernels(&self) -> Vec<(String, (i64, i64))> {
        let named = self.kernels.iter().map(|kernel| {
            let cost = kernel.made.planned.cost;
            (kernel.name.clone(), (cost.cycles, cost.dram_bytes))
        });
        named.collect()
    }

    /// The ops of a kernel with its moves, as the program before fusion calls them.
    fn ops_of(&self, kernel: &str) -> Option<Vec<String>> {
        let own = self.kernels.iter().find(|own| own.name == kernel)?;
        Some(own.group.clone())
    }
}

impl PyFused {
    /// Groups a program into kernels.
    pub fn new(
        py: Python<'_>,
        module: &Module,
        dtypes: &Dtypes,
        backend: &dyn Backend,
        options: &Options,
    ) -> PyResult<Self> {
        let fused: Fused = py
            .detach(|| fuse(module, dtypes, backend, options))
            .map_err(raise)?;
        Ok(Self {
            report: serde_json::to_string(&fused.report).map_err(json_error)?,
            copies: serde_json::to_string(&fused.copies).map_err(json_error)?,
            text: report_text::text(&fused.report, &fused.copies),
            warnings: fused.warnings,
            decisions: serde_json::to_string(&fused.decisions).map_err(json_error)?,
            replay: serde_json::to_string(&fused.replay).map_err(json_error)?,
            kernels: fused.kernels,
            stored: fused.module.parameters().keys().cloned().collect(),
            paths: paths(&fused.module),
            origins: fused.origins,
            pieces: fused.pieces,
            joined: fused.parameters.clone(),
            module: Py::new(py, PyIr(fused.module))?,
            dtypes: fused.dtypes,
            parameters: fused
                .parameters
                .into_iter()
                .map(|made| Ok((made.path, Py::new(py, PyIr(made.module))?, made.dtypes)))
                .collect::<PyResult<_>>()?,
        })
    }

    /// The plan of each kernel.
    pub fn nests(&self) -> Kernels {
        let kernels = self.kernels.iter();
        kernels
            .map(|kernel| (kernel.op, kernel.nest.clone()))
            .collect()
    }
}

/// What the programs that were fused before store.
pub fn stored_by(earlier: &[PyRef<'_, PyFused>]) -> Earlier {
    let stored = earlier.iter().flat_map(|fused| fused.stored.clone());
    let joined = earlier.iter().flat_map(|fused| fused.joined.clone());
    Earlier {
        stored: stored.collect(),
        joined: joined.collect(),
    }
}

/// The kernels of `decisions.json` to make again.
pub fn replayed(decisions: Option<&str>) -> PyResult<Option<Vec<Decision>>> {
    decisions
        .map(serde_json::from_str)
        .transpose()
        .map_err(json_error)
}

fn json_error(error: serde_json::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

pub fn raise(why: Refusal) -> PyErr {
    PyNotImplementedError::new_err(format!("{}: {}", why.check, why.detail))
}

fn paths(module: &Module) -> HashMap<String, String> {
    let ops = module.walk(module.body).into_iter();
    let paths = ops.filter_map(|op| match (module[op].target, &module[op].args[..]) {
        (ops::GET_ATTR, [Arg::Str(path)]) => Some((module[op].name.clone(), path.clone())),
        _ => None,
    });
    paths.collect()
}
