//! Voyager's part of bufferization: how its array runs a tile. And the names of
//! its units.
use super::planned_region;
use super::program::{self, Planned, PlannedAttention};
use crate::codegen::bufferize::{self, Dtypes, Hooks, Kernel, Kernels, Metadata};
use crate::codegen::ir::module::{fail, Arg, Error};
use crate::codegen::ir::PyIr;
use crate::codegen::plan::{Mapping, ProductUnit, Units};
use pyo3::prelude::*;
use std::collections::HashMap;

const HOOKS: Hooks = Hooks { mapping };

/// The loops of the array, as `Mapping` lists them.
const LOOPS: [&str; 7] = ["FX", "FY", "OX", "OY", "OC", "IC", "ON"];
/// Its levels that the runtime is told of: L1 and the scratchpad.
const LEVELS: [usize; 2] = [1, 2];

/// The plan of a kernel. An attention comes with its kernel as `extract_kernel`
/// (`adapter.py`) gives it.
#[derive(FromPyObject)]
pub enum Given<'py> {
    Nest(Planned),
    Attention(PlannedAttention, Bound<'py, PyAny>),
}

/// `Metadata`, as Python hands it on.
#[pyclass(frozen, name = "Metadata")]
pub struct PyMetadata(pub Metadata);

/// The module with the loop nests its plans ask for, the dtypes PyTorch holds its
/// values in, what stands for each value of the module before, and all its
/// metadata. By kernel: its name, its plan, and the names of
/// the values it takes.
#[pyfunction(name = "bufferize")]
pub fn bufferize_module(
    module: &PyIr,
    mut dtypes: Dtypes,
    plans: Vec<(String, Given<'_>, Vec<String>)>,
) -> PyResult<(PyIr, Dtypes, HashMap<String, String>, PyMetadata)> {
    let mut module = module.0.clone();
    let mut kernels = Kernels::new();
    let (mut names, mut values) = (HashMap::new(), HashMap::new());
    for op in module.walk(module.body) {
        names.insert(module[op].name.clone(), op);
        let regions = module[op].regions.iter();
        let given = regions.flat_map(|&region| &module[region].arguments);
        for &value in given.chain(&module[op].results) {
            values.insert(module[value].name.clone(), value);
        }
    }
    for (name, planned, operands) in plans {
        let Some(&kernel) = names.get(&name) else {
            return fail(format!("no kernel is called {name}"))?;
        };
        let operands: Vec<_> = operands.iter().map(|name| values[name]).collect();
        let placed = match planned {
            Given::Nest(plan) => {
                planned_region::place(&mut module, &mut dtypes, kernel, &plan, &operands)
                    .map(Kernel::Nest)
            }
            Given::Attention(plan, body) => {
                let body = program::Kernel::from_fx(&body);
                let body = body.map_err(|why| Error(why.reason))?;
                planned_region::attention(&module, kernel, &body, &plan, &operands)
                    .map(Kernel::Attention)
            }
        };
        let placed = placed.map_err(|why| Error(format!("{name}: {}", why.0)))?;
        kernels.insert(kernel, placed);
    }
    let (module, metadata) = bufferize::bufferize(&module, &dtypes, &kernels, &HOOKS)?;
    let (dtypes, stands) = (metadata.dtypes.clone(), metadata.stands.clone());
    Ok((PyIr(module), dtypes, stands, PyMetadata(metadata)))
}

/// As the program names them.
pub fn units(units: &Units) -> Vec<&'static str> {
    let product = units.product.map(|unit| match unit {
        ProductUnit::Array => "array",
        ProductUnit::MatrixVector => "matrix_vector",
    });
    let sparse = units.sparse.then_some("sparse");
    let vector = units.vector.then_some("vector");
    [product, sparse, vector].into_iter().flatten().collect()
}

/// At each level, the loops that have a place there, in their order, with the
/// blocks each steps.
fn mapping(mapping: &Mapping) -> Arg {
    let levels = LEVELS.map(|level| {
        let at = |place| {
            mapping
                .orders
                .iter()
                .position(|order| order[level] == place)
        };
        let loops = (0..).map_while(at).map(|l| {
            let blocks = Arg::Int(mapping.blocks[l][level]);
            Arg::List(vec![Arg::Str(LOOPS[l].into()), blocks])
        });
        Arg::List(loops.collect())
    });
    Arg::List(levels.to_vec())
}
