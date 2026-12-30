//! What Python calls of the Trainium backend: it hands over a program, and is given its
//! kernels, their loop nests and the NKI program.
use crate::codegen::bufferize::Dtypes;
use crate::codegen::fusion::choose::Rule;
use crate::codegen::fusion::commit::{boundaries, Boundary};
use crate::codegen::fusion::python::{replayed, stored_by, PyFused};
use crate::codegen::fusion::{Options, Unwritable};
use crate::codegen::ir::PyIr;
use crate::codegen::memory::Widths;
use fusion::Trainium;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

mod cost;
mod dialect;
mod fusion;
mod hardware;
mod instructions;
mod nests;
mod nki;
mod planner;

pub use dialect::DIALECT;

/// Adds what Python calls to its module.
pub fn add_to(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<nki::Program>()?;
    m.add_class::<TrainiumBackend>()
}

/// What fusion is asked for (`codegen::fusion::Options`). `priced`: whether prices decide;
/// `replay`: the kernels of `decisions.json` to make again.
#[derive(FromPyObject)]
struct Asked {
    priced: bool,
    exact: bool,
    latency_weight: f64,
    threads: usize,
    contents: HashMap<String, String>,
    scopes: HashMap<String, Option<String>>,
    replay: Option<String>,
    unwritable: Vec<Unwritable>,
}

#[pyclass(frozen)]
struct TrainiumBackend {
    hardware: hardware::Hardware,
}

#[pymethods]
impl TrainiumBackend {
    #[new]
    fn new(config: hardware::Hardware) -> Self {
        Self { hardware: config }
    }

    /// Whether an engine computes the op of this name. Else the host does.
    fn has_unit(&self, module: &PyIr, op: &str) -> PyResult<bool> {
        let module = &module.0;
        let mut ops = module.walk(module.body).into_iter();
        let own = ops.find(|&own| module[own].name == op);
        let own = own.ok_or_else(|| PyValueError::new_err(format!("no op is named {op}")))?;
        fusion::has_engine(module, own, &self.hardware)
            .map_err(|refusal| PyValueError::new_err(refusal.reason))
    }

    /// Whether the backward of an attention has a kernel: of so many heads of the key,
    /// query heads for each, tokens and keys, with heads of `size` elements of `element`
    /// bytes each.
    #[pyo3(signature = (heads, groups, tokens, keys, size, is_causal, element))]
    #[allow(clippy::too_many_arguments)]
    fn attention_backward_has_plan(
        &self,
        heads: i64,
        groups: i64,
        tokens: i64,
        keys: i64,
        size: i64,
        is_causal: bool,
        element: i64,
    ) -> bool {
        let shape = instructions::attention::Shape {
            heads,
            groups,
            tokens,
            keys,
            size,
            is_causal,
            mask: None,
            value_bits: 8 * element,
            is_turned: false,
            keeps_statistics: false,
        };
        planner::attention::backward::has_plan(shape, element, &self.hardware)
    }

    /// The program with its kernels, each with its plan.
    ///
    /// * `width`: as `plan` takes it.
    /// * `earlier`: the programs of the model that were fused before it.
    fn fuse(
        &self,
        py: Python<'_>,
        module: &PyIr,
        dtypes: Dtypes,
        width: &Bound<'_, PyAny>,
        asked: Asked,
        earlier: Vec<PyRef<'_, PyFused>>,
    ) -> PyResult<PyFused> {
        let hardware = &self.hardware;
        let options = Options {
            rule: match asked.priced {
                true => Rule::Price,
                false => Rule::First,
            },
            latency_weight: asked.latency_weight,
            bandwidth: hardware.dram_bandwidth / hardware.frequency,
            exact: asked.exact,
            threads: asked.threads,
            contents: asked.contents,
            scopes: asked.scopes,
            frequency: hardware.frequency,
            outlier_rates: HashMap::new(),
            replay: replayed(asked.replay.as_deref())?,
            earlier: stored_by(&earlier),
            unwritable: asked.unwritable,
        };
        let backend = Trainium {
            hardware,
            widths: Widths::ask(&module.0, width)?,
        };
        PyFused::new(py, &module.0, &dtypes, &backend, &options)
    }

    /// The program with buffers and loop nests, as `Compiled` runs it: the module, the dtypes
    /// PyTorch holds its values in, the boundary of each kernel, and the names of all places
    /// that a value of the program has.
    fn bufferize(
        &self,
        fused: &PyFused,
        width: &Bound<'_, PyAny>,
    ) -> PyResult<(PyIr, Dtypes, Vec<Boundary>, Vec<String>)> {
        let module = &fused.module.get().0;
        let widths = Widths::ask(module, width)?;
        let (nests, hardware) = (fused.nests(), &self.hardware);
        let (nested, metadata) = nests::bufferize(
            module,
            &fused.dtypes,
            &widths,
            &nests,
            &fused.pieces,
            hardware,
        )?;
        let boundaries = boundaries(module, &fused.origins, &metadata.stands, &metadata.blocks);
        let places = metadata.stands.into_values().collect();
        Ok((PyIr(nested), metadata.dtypes, boundaries, places))
    }

    /// A program with its loop nests in NKI.
    ///
    /// * `layers`: the layer of the model that an operation of the function belongs to, by its
    ///   name.
    fn write(
        &self,
        py: Python<'_>,
        module: &PyIr,
        dtypes: Dtypes,
        layers: nki::Layers,
    ) -> PyResult<nki::Program> {
        let written = nki::write(py, &module.0, &dtypes, &layers, &self.hardware);
        Ok(written?)
    }
}
