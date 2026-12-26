//! What Python calls of the Voyager backend: it hands over each kernel, and
//! later the graph with the plan of each. The search, the prices, the loop
//! nests, and all that is written of a program are made here.
use crate::backend::voyager::estimate::recording::Recordings;
use crate::backend::voyager::planner::units::{
    attention_refusal, matrix_unit, vector_unit, MatrixOp, MatrixOperand, Unit, VectorOp,
};
use crate::backend::voyager::program::{Attention, Kernel};
use crate::codegen::ir::module::{Error, Source, ValueId};
use crate::codegen::ir::{ops, PyIr};
use crate::codegen::memory::{Shared, Widths};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};

mod accesses;
mod addresses;
mod buffers;
mod clock;
mod copies;
mod cost;
mod emit;
mod estimate;
pub mod hardware;
mod layers;
mod planned_region;
mod planner;
pub mod program;
mod protobuf;
pub mod refusal;
mod report;
mod synchronize;
mod waits;

/// Adds what Python calls to its module.
pub fn add_to(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(buffers::bufferize_module, m)?)?;
    m.add_function(wrap_pyfunction!(compile_module, m)?)?;
    m.add_function(wrap_pyfunction!(hardware::dram_cycles, m)?)?;
    m.add_function(wrap_pyfunction!(planner::units::stored_repeat, m)?)?;
    m.add_function(wrap_pyfunction!(planner::fusion_refusal, m)?)?;
    m.add("EXPANDED_OPS", planner::EXPANDED_OPS)?;
    m.add("REDUCER_OPS", planner::REDUCER_OPS)?;
    m.add_class::<VoyagerBackend>()?;
    Ok(())
}

#[pyclass(frozen)]
struct VoyagerBackend {
    hardware: hardware::Hardware,
}

#[pymethods]
impl VoyagerBackend {
    #[new]
    fn new(config: hardware::Hardware) -> PyResult<Self> {
        let checked = config.validate();
        checked.map_err(|refusal| PyValueError::new_err(refusal.reason))?;
        Ok(Self { hardware: config })
    }

    fn fetches(&self, stored: &str) -> bool {
        self.hardware.check_fetch("", "", stored).is_ok()
    }
    /// The unit of a linear, matmul or conv, and of any other op.
    fn matrix_unit(&self, op: MatrixOp) -> Unit {
        matrix_unit(&op, &self.hardware)
    }
    fn vector_unit(&self, op: VectorOp) -> Unit {
        vector_unit(&op, &self.hardware)
    }
    /// Why no unit computes a step of a flash attention.
    fn attention_refusal(
        &self,
        name: &str,
        scores: &str,
        operands: [Option<MatrixOperand>; 6],
        scaled: bool,
    ) -> Option<String> {
        attention_refusal(name, scores, &operands, scaled, &self.hardware)
    }
    /// The plan of a flash attention. `products` are the matmuls of a step,
    /// of any size.
    fn attention(
        &self,
        py: Python<'_>,
        kernel: Attention,
        products: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<planner::answer::AttentionData> {
        let products: Result<Vec<_>, _> = products.iter().map(Kernel::from_fx).collect();
        let planned = products.and_then(|products| {
            py.detach(|| planner::attention::plan(&kernel, &products, &self.hardware))
        });
        let plan = planned.map_err(|refusal| PyValueError::new_err(refusal.reason))?;
        Ok(planner::answer::AttentionData::new(kernel, plan))
    }

    fn host_copy(&self, output: i64, inputs: Vec<i64>) -> (i64, i64) {
        std::iter::once(output)
            .chain(inputs)
            .map(|n| n.min(output))
            .filter(|n| *n > 0)
            .fold((0, 0), |(time, bytes), n| {
                let hw = &self.hardware;
                let copy = hw.latency_cycles() + hw.stream_cycles(n);
                let cycles = hardware::CPU_COPY_CYCLES + copy;
                (time + cycles, bytes + n)
            })
    }

    /// The kernel's plan, or why it has none.
    fn plan(
        &self,
        py: Python<'_>,
        kernel: &Bound<'_, PyAny>,
        options: planner::Options,
    ) -> planner::answer::Found {
        let planned = Kernel::from_fx(kernel)
            .and_then(|kernel| py.detach(|| planner::search(&kernel, &self.hardware, &options)));
        planner::answer::Found::new(planned)
    }
}

/// Compiles a module with buffers to the files of `directory`. Gives it back as
/// it runs, with its counters.
///
/// * `metadata`: what bufferization tells of it. Sync follows its `units`, memory
///   planning its `banks`; the estimator reads its `runs` and `filled`.
/// * `labels`, `caches`: what only the reports say of its operations
///   (`estimate::EstimateInputs`).
/// * `width`: tells the bits of an element, by the name of its dtype.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn compile_module(
    py: Python<'_>,
    module: &PyIr,
    metadata: &buffers::PyMetadata,
    labels: HashMap<String, estimate::Label>,
    caches: HashSet<String>,
    width: &Bound<'_, PyAny>,
    earlier: Shared,
    config: hardware::Hardware,
    directory: std::path::PathBuf,
    check_sync: bool,
    options: Option<report::Options>,
) -> PyResult<(PyIr, Compiled)> {
    config
        .validate()
        .map_err(|refusal| PyValueError::new_err(refusal.reason))?;
    let widths = Widths::ask(&module.0, width)?;
    let bufferized = module.0.clone();
    let inputs = estimate::EstimateInputs {
        labels,
        caches,
        metadata: &metadata.0,
    };
    let compiled = py.detach(|| -> Result<_, Error> {
        let module = synchronize::synchronize(bufferized, &metadata.0.units)?;
        if check_sync {
            waits::check(&module, &metadata.0.units)?;
        }
        let memory =
            addresses::plan_memory(&module, &metadata.0.banks, &widths, &earlier, &config)?;
        let (model, messages) = emit::emit(&module, &memory.addresses)?;
        let write = |name: &str, text: String| {
            let path = directory.join(name);
            std::fs::write(&path, text).map_err(|e| Error(format!("{}: {e}", path.display())))
        };
        let rows = layers::rows(&module, &inputs.labels, &messages, &model);
        write("layers.txt", layers::table(&model, &rows))?;
        write("model.txt", protobuf::text(&model).map_err(Error)?)?;
        let schedule = options.map(|options| {
            let places = &memory.addresses;
            let walk = |options: &report::Options, recorded: Option<&estimate::Recorded>| {
                estimate::estimate(
                    &module, places, &widths, &inputs, &config, options, recorded,
                )
            };
            let schedule = walk(&options, None)?;
            let recordings = options.recording.as_deref().map(|path| {
                let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
                let recordings = Recordings::read(&text)?;
                Ok(recordings.of_program(&schedule.state.recorder.recordings))
            });
            let recordings = recordings.transpose().map_err(Error)?;
            let (recorded, mut warnings) = recordings.unwrap_or_default();
            // A recording that does not fit takes no part, but fails no compile.
            let replay = match recorded.is_empty() {
                true => None,
                false => walk(&options, Some(&recorded))
                    .map_err(|error| warnings.push(error.to_string()))
                    .ok(),
            };
            let mut summary =
                report::finish(&schedule, replay.as_ref(), &options).map_err(Error)?;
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
        Ok((module, memory, model, schedule.transpose()?))
    });
    let (module, memory, model, schedule) = compiled?;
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
}
