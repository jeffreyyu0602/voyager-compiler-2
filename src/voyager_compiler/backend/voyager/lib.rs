//! What Python calls of the Voyager backend: it hands over each kernel and
//! later the bufferized program, and keeps the FX graphs. The search, the
//! prices, and all that is written of a program are made here.
use crate::planner::units::{
    attention_refusal, matrix_unit, vector_unit, MatrixOp, MatrixOperand, Unit, VectorOp,
};
use crate::program::{Attention, Program};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod codegen;
mod cost;
mod estimator;
mod hardware;
mod memory;
mod plan;
mod planner;
mod program;
mod refusal;
mod report;
mod sync;
mod verify;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile_program, m)?)?;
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
        let programs: Result<Vec<_>, _> = products.iter().map(Program::from_fx).collect();
        let planned = programs.and_then(|products| {
            py.detach(|| planner::attention::plan(&kernel, &products, &self.hardware))
        });
        let plan = planned.map_err(|refusal| PyValueError::new_err(refusal.reason))?;
        Ok(plan.into())
    }

    fn host_copy(&self, output: i64, inputs: Vec<i64>) -> (i64, i64) {
        std::iter::once(output)
            .chain(inputs)
            .map(|n| n.min(output))
            .filter(|n| *n > 0)
            .fold((0, 0), |(time, bytes), n| {
                (time + self.hardware.transfer(n), bytes + n)
            })
    }

    /// The kernel's plan, or why it has none.
    fn plan(
        &self,
        py: Python<'_>,
        kernel: &Bound<'_, PyAny>,
        options: planner::Options,
    ) -> planner::answer::Found {
        let planned = Program::from_fx(kernel).and_then(|(program, kernel)| {
            py.detach(|| planner::search(&program, &kernel, &self.hardware, &options))
        });
        planner::answer::Found::new(planned)
    }
}

#[pyclass(frozen, get_all)]
struct Artifacts {
    dram_bytes: i64,
    scratchpad_bytes: i64,
    /// Of the units and copies, and the hardware counters that order them.
    dispatches: usize,
    counters: usize,
    /// Where the tensors of the program lie in DRAM: first byte and end.
    allocations: std::collections::BTreeMap<String, (i64, i64)>,
    model: Vec<u8>,
    schedule: Option<report::Summary>,
}

#[pyfunction(signature=(program,config,directory,check_sync=true,options=None))]
fn compile_program(
    py: Python<'_>,
    program: codegen::Input,
    config: hardware::Hardware,
    directory: std::path::PathBuf,
    check_sync: bool,
    options: Option<report::Options>,
) -> PyResult<Artifacts> {
    py.detach(move || compile(program, &config, directory, check_sync, options))
        .map_err(PyValueError::new_err)
}
fn compile(
    program: codegen::Input,
    config: &hardware::Hardware,
    directory: std::path::PathBuf,
    check_sync: bool,
    options: Option<report::Options>,
) -> Result<Artifacts, String> {
    config.validate().map_err(|e| e.reason)?;
    let mut graph = codegen::Graph::new(program)?;
    let (dram_bytes, scratchpad_bytes) = graph.allocate(config)?;
    let simulate_dram = options.as_ref().is_some_and(|o| o.dram_library.is_some());
    let lower = |extra: &[(usize, usize)]| -> Result<_, String> {
        let schedule = graph.synchronize(extra)?;
        let model = graph.emit(&schedule)?;
        let program = graph.program(&model, &schedule, simulate_dram)?;
        Ok((schedule, model, program))
    };
    let (mut schedule, mut model, mut program) = lower(&[])?;
    if !schedule.shared.is_empty() {
        let extra = verify::dram_waits(&program)?;
        if !extra.is_empty() {
            (schedule, model, program) = lower(&extra)?;
        }
    }
    if check_sync {
        verify::check(&program)?;
    }
    // Written first: the report can fail on the files it is given.
    let rows = graph.layers(&model, &schedule)?;
    std::fs::write(directory.join("layers.txt"), codegen::table(&model, &rows))
        .map_err(|e| e.to_string())?;
    std::fs::write(directory.join("model.txt"), codegen::text(&model)?)
        .map_err(|e| e.to_string())?;
    let result = if let Some(settings) = options {
        let walk = estimator::Walk::run(&program, config, &graph, &settings)?;
        let mut summary = report::finish(&walk, &settings)?;
        if walk.dram.is_some() && settings.compare_analytic {
            drop(walk);
            let analytic = report::Options {
                full_walk: settings.full_walk,
                calibration: settings.calibration,
                ..Default::default()
            };
            summary.analytic_latency = estimator::Walk::run(&program, config, &graph, &analytic)?
                .state
                .clocks[0];
        }
        Some(summary)
    } else {
        None
    };
    let allocations = graph.regions[0]
        .iter()
        .filter(|&&i| graph.nodes[i].space != "Scratchpad")
        .filter_map(|&i| graph.memory[i].map(|m| (graph.nodes[i].name.clone(), (m.start, m.end))))
        .collect();
    Ok(Artifacts {
        schedule: result,
        dram_bytes,
        scratchpad_bytes,
        dispatches: schedule.commits.len(),
        counters: schedule.counters.len(),
        allocations,
        model: prost::Message::encode_to_vec(&model),
    })
}
