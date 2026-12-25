//! What Python calls of the Voyager backend: it hands over each kernel, and
//! later the graph with the plan of each. The search, the prices, the loop
//! nests, and all that is written of a program are made here.
use crate::planner::units::{
    attention_refusal, matrix_unit, vector_unit, MatrixOp, MatrixOperand, Unit, VectorOp,
};
use crate::program::{Attention, Kernel, OpId, Program};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod bufferize;
mod codegen;
mod cost;
mod estimator;
mod hardware;
mod memory;
mod plan;
mod planner;
mod print;
mod program;
mod refusal;
mod report;
mod run;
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
    m.add_class::<run::Compiled>()?;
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
        let programs: Result<Vec<_>, _> = products.iter().map(Kernel::from_fx).collect();
        let planned = programs.and_then(|products| {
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
        let planned = Kernel::from_fx(kernel).and_then(|(program, kernel)| {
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
    /// Where its inputs and weights lie in DRAM: first byte and end.
    allocations: std::collections::BTreeMap<String, (i64, i64)>,
    model: Vec<u8>,
    schedule: Option<report::Summary>,
}

/// Builds the loop nests of a program and compiles it to the files of
/// `directory`. Gives the program back to run.
#[pyfunction(signature=(graph,earlier,config,directory,check_sync=true,options=None))]
fn compile_program(
    py: Python<'_>,
    graph: &Bound<'_, PyAny>,
    earlier: memory::Shared,
    config: hardware::Hardware,
    directory: std::path::PathBuf,
    check_sync: bool,
    options: Option<report::Options>,
) -> PyResult<(Artifacts, run::Compiled)> {
    let program = Program::from_fx(graph);
    let compiled = py.detach(|| {
        let mut program = program.map_err(|e| e.reason)?;
        let nests = bufferize::build_nests(&mut program).map_err(|e| e.reason)?;
        let built = program.clone();
        bufferize::finish(&mut program).map_err(|e| e.reason)?;
        let artifacts = compile(&program, &earlier, &config, directory, check_sync, options)?;
        Ok((artifacts, run::Compiled::new(program, built, nests)))
    });
    compiled.map_err(PyValueError::new_err::<String>)
}
fn compile(
    program: &Program,
    earlier: &memory::Shared,
    config: &hardware::Hardware,
    directory: std::path::PathBuf,
    check_sync: bool,
    options: Option<report::Options>,
) -> Result<Artifacts, String> {
    config.validate().map_err(|e| e.reason)?;
    let write = |name: &str, text: String| {
        let path = directory.join(name);
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
    };
    write("bufferized_pre_sync.log", print::text(program))?;
    let memory = memory::MemoryPlan::new(program, earlier, config)?;
    let simulate_dram = options.as_ref().is_some_and(|o| o.dram_library.is_some());
    let lower = |extra: &[(OpId, OpId)]| -> Result<_, String> {
        let schedule = sync::Schedule::new(program, &memory, extra)?;
        let model = codegen::emit(program, &memory, &schedule)?;
        let linked = estimator::Program::new(program, &memory, &model, &schedule, simulate_dram)?;
        Ok((schedule, model, linked))
    };
    let (mut schedule, mut model, mut linked) = lower(&[])?;
    if !schedule.shared.is_empty() {
        let extra = verify::dram_waits(&linked)?;
        if !extra.is_empty() {
            (schedule, model, linked) = lower(&extra)?;
        }
    }
    if check_sync {
        verify::check(&linked)?;
    }
    // Written first: the report can fail on the files it is given.
    let rows = codegen::Layer::all(program, &model, &schedule)?;
    write("layers.txt", codegen::table(&model, &rows))?;
    write("model.txt", codegen::text(&model)?)?;
    let result = if let Some(settings) = options {
        let walk = estimator::Walk::run(&linked, config, program, &memory, &settings)?;
        let mut summary = report::finish(&walk, &settings)?;
        if walk.dram.is_some() && settings.compare_analytic {
            drop(walk);
            let analytic = report::Options {
                full_walk: settings.full_walk,
                calibration: settings.calibration,
                ..Default::default()
            };
            let walk = estimator::Walk::run(&linked, config, program, &memory, &analytic)?;
            summary.analytic_latency = walk.state.clocks[0];
        }
        Some(summary)
    } else {
        None
    };
    let given = (0..program.values.len()).filter(|&v| program.maker(v).is_none());
    let allocations = given.filter_map(|v| {
        let at = memory.at[v]?;
        Some((program.values[v].name.clone(), (at.start, at.end)))
    });
    Ok(Artifacts {
        schedule: result,
        dram_bytes: memory.dram_bytes,
        scratchpad_bytes: memory.chip_bytes,
        dispatches: schedule.commits.len(),
        counters: schedule.counters.len(),
        allocations: allocations.collect(),
        model: prost::Message::encode_to_vec(&model),
    })
}
