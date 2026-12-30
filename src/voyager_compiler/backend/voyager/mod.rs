//! What Python calls of the Voyager backend: it hands over a program. The kernels, their
//! plans and prices, the loop nests, and all that is written of the program are made here.
use crate::backend::voyager::estimate::recording::Recordings;
use crate::codegen::ir::module::{Error, Module, Source, ValueId};
use crate::codegen::ir::{ops, PyIr};
use crate::codegen::memory::{Shared, Widths};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::path::PathBuf;

mod accesses;
mod addresses;
mod attention;
mod buffers;
mod clock;
mod commands;
mod copies;
mod cost;
mod dialect;
mod emit;
mod estimate;
mod fusion;
pub mod hardware;
mod host;
mod layers;
mod planner;
mod protobuf;
mod report;
mod synchronize;
mod waits;

pub use dialect::DIALECT;

/// Adds what Python calls to its module.
pub fn add_to(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<fusion::VoyagerProgram>()?;
    m.add_function(wrap_pyfunction!(planner::matrix::array_stride, m)?)?;
    m.add_function(wrap_pyfunction!(planner::matrix::buffered_rows, m)?)?;
    m.add_function(wrap_pyfunction!(fusion::voyager_fetches, m)?)?;
    Ok(())
}

/// What a compile writes, and where.
struct Files {
    directory: PathBuf,
    /// Whether to check the waits of the units first.
    check_sync: bool,
    /// Of the report, which is left out without them.
    options: Option<report::Options>,
}

impl Files {
    fn write(&self, name: &str, text: String) -> Result<(), Error> {
        let path = self.directory.join(name);
        std::fs::write(&path, text).map_err(|e| Error::new(format!("{}: {e}", path.display())))
    }
}

/// Compiles a module with a loop nest for each kernel to `files`. Gives it back as it runs,
/// with its counters.
///
/// * `inputs`: what bufferization tells of it, and what only the reports say of its operations.
/// * `width`: tells the bits of an element, by the name of its dtype.
fn compile_nests(
    py: Python<'_>,
    bufferized: Module,
    inputs: estimate::EstimateInputs,
    width: &Bound<'_, PyAny>,
    earlier: &Shared,
    config: &hardware::Hardware,
    files: Files,
) -> PyResult<(PyIr, Compiled)> {
    config
        .validate()
        .map_err(|refusal| PyValueError::new_err(refusal.reason))?;
    let widths = Widths::ask(&bufferized, width)?;
    let metadata = inputs.metadata;
    let compiled = py.detach(|| -> Result<_, Error> {
        let (module, warnings) = commands::split(bufferized, &widths, config)?;
        let module = synchronize::synchronize(module)?;
        if files.check_sync {
            waits::check(&module)?;
        }
        let memory = addresses::plan_memory(&module, &metadata.banks, &widths, earlier, config)?;
        let (model, messages) = emit::emit(&module, &memory.addresses)?;
        files.write("synchronized.txt", module.to_string())?;
        let rows = layers::rows(&module, &inputs.labels, &messages, &model);
        files.write("layers.txt", layers::table(&model, &rows))?;
        files.write("model.txt", protobuf::text(&model).map_err(Error::new)?)?;
        let schedule = files.options.map(|options| {
            let places = &memory.addresses;
            let walk = |options: &report::Options, recorded: Option<&estimate::Recorded>| {
                estimate::estimate(&module, places, &widths, &inputs, config, options, recorded)
            };
            let schedule = walk(&options, None)?;
            let recordings = options.recording.as_deref().map(|path| {
                let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
                let recordings = Recordings::read(&text)?;
                Ok::<_, String>(recordings.of_program(&schedule.state.recorder.recordings))
            });
            let recordings = recordings.transpose().map_err(Error::new)?;
            let (recorded, mut warnings) = recordings.unwrap_or_default();
            // A recording that does not fit takes no part, but fails no compile.
            let replay = match recorded.is_empty() {
                true => None,
                false => walk(&options, Some(&recorded))
                    .map_err(|error| warnings.push(error.to_string()))
                    .ok(),
            };
            let mut summary =
                report::finish(&schedule, replay.as_ref(), &options).map_err(Error::new)?;
            summary.warnings.extend(warnings);
            drop(replay);
            if schedule.dram.is_some() && options.compare_analytic {
                drop(schedule);
                let analytic = report::Options {
                    full_walk: options.full_walk,
                    ..Default::default()
                };
                let schedule = walk(&analytic, None)?;
                summary.analytic_latency = schedule.state.clock[clock::CPU];
            }
            Ok(summary)
        });
        Ok((module, memory, model, schedule.transpose()?, warnings))
    });
    let (module, memory, model, schedule, warnings) = compiled?;
    let is_given = |v: &ValueId| match module[*v].source {
        Source::Result(op) => module[op].target == ops::GET_ATTR,
        Source::Argument(_) => true,
    };
    let given = memory.addresses.iter().filter(|(v, _)| is_given(v));
    let allocations = given.map(|(&v, at)| (module[v].name.clone(), (at.start, at.end)));
    let compiled = Compiled {
        dram_bytes: memory.dram_bytes,
        scratchpad_bytes: memory.chip_bytes,
        allocations: allocations.collect(),
        model: prost::Message::encode_to_vec(&model),
        schedule,
        warnings,
    };
    Ok((PyIr(module), compiled))
}

#[pyclass(frozen, get_all)]
struct Compiled {
    dram_bytes: i64,
    scratchpad_bytes: i64,
    /// Where the inputs and parameters lie in DRAM: the first byte and the one
    /// behind.
    allocations: BTreeMap<String, (i64, i64)>,
    model: Vec<u8>,
    schedule: Option<report::Summary>,
    /// What is not built, by its operation.
    warnings: Vec<String>,
}
