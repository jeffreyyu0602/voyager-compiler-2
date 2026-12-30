//! What Voyager decides about the kernels that fusion makes.
use super::buffers::Array;
use super::copies::Runs;
use super::dialect;
use super::estimate::{EstimateInputs, Label};
use super::hardware::{Hardware, CPU_COPY_CYCLES};
use super::host;
use super::planner::matrix::choose_gemm_unit;
use super::planner::units::{choose_unit, gives_single_elements, unit_for, unit_of, Unit};
use super::planner::{self, attention};
use super::{compile_nests, report, Compiled, Files};
use crate::codegen::backend::{Backend, PlanOptions, Planned};
use crate::codegen::bufferize;
use crate::codegen::fusion::choose::Rule;
use crate::codegen::fusion::commit::{boundaries, Boundary};
use crate::codegen::fusion::price::Prices;
use crate::codegen::fusion::python::{raise, replayed, stored_by, PyFused};
use crate::codegen::fusion::{plan_alone, Options, Unwritable};
use crate::codegen::ir::interpret::Dtypes;
use crate::codegen::ir::module::{Contents, Module, OpId, ValueId};
use crate::codegen::ir::ops::{self, Target};
use crate::codegen::ir::views::{layout_of, Move};
use crate::codegen::ir::PyIr;
use crate::codegen::memory::{Shared, Widths};
use crate::codegen::plan::{Buffer, Cost, MatrixOpUnit};
use crate::codegen::planning::refusal::Refusal;
use indexmap::IndexSet;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;

pub struct Voyager {
    hardware: Hardware,
    widths: Widths,
    /// How many per cent of a program's DRAM traffic one per cent of its latency is worth.
    latency_weight: f64,
    /// Whether the mask of a causal attention holds bits (`--bool_mask`).
    bool_mask: bool,
    /// What the planner knows of the program's attentions so far.
    unit_cycles: attention::UnitCycles,
}

impl Voyager {
    /// Why matrix ops are no kernel: also linears of one input are not one, if they run on
    /// two units (2.4).
    fn two_matrix_ops(&self, trial: &Module, matrix_ops: &[OpId]) -> Refusal {
        let mut units = BTreeSet::new();
        let mut runs = vec![];
        for &op in matrix_ops {
            let unit = match dialect::unit_of(trial[op].target) {
                Some(MatrixOpUnit::MatrixVector) => "mvm",
                _ => "matrix",
            };
            units.insert(unit);
            runs.push(format!("{} on the {unit} unit", trial[op].name));
        }
        match units.len() {
            1 => Refusal::limit("two matrix ops"),
            _ => Refusal::limit(format!("two matrix ops on two units: {}", runs.join(", "))),
        }
    }
}

impl Backend for Voyager {
    fn has_unit(&self, program: &Module, dtypes: &Dtypes, op: OpId) -> Result<bool, Refusal> {
        Ok(unit_of(program, dtypes, op, &self.hardware)?.is_some())
    }

    fn must_share(&self, program: &Module, dtypes: &Dtypes) -> Vec<Vec<OpId>> {
        let is_matrix_op = |op: OpId| program[op].target.is_matrix();
        let is_computed = |op: OpId| matches!(self.has_unit(program, dtypes, op), Ok(true));
        let mut groups = vec![];
        for op in program.walk(program.body) {
            let operation = &program[op];
            let [result] = operation.results[..] else {
                continue;
            };
            let dtype = program[result].typ.dtype().map(|dtype| &dtype.0);
            let sum = program.summed_by(op).ok().flatten();
            let sum = sum.filter(|&sum| is_computed(op) && is_computed(sum));
            groups.extend(sum.map(|sum| vec![op, sum]));
            if is_matrix_op(op) && dtype.is_some_and(|dtype| !self.hardware.fetches(dtype)) {
                let mut group = vec![op];
                group.extend(behind_moves(program, result));
                groups.push(group);
            }
            // The matrix units decode what no fetch of the vector unit does, and codes that
            // stay codes.
            if operation.target == ops::DEQUANTIZE {
                let codes = program[operation.all_input_values()[0]].typ.dtype();
                let codes = codes.map_or("", |dtype| &dtype.0);
                let unit = unit_of(program, dtypes, op, &self.hardware);
                let reads = self.hardware.check_fetch("", "", codes).is_ok()
                    && !matches!(unit, Ok(Some(Unit::Matrix)));
                let behind = behind_moves(program, result);
                let matrix_op = behind.iter().position(|&op| is_matrix_op(op));
                if let (false, Some(matrix_op)) = (reads, matrix_op) {
                    groups.push([&[op], &behind[..=matrix_op]].concat());
                }
            }
        }
        groups
    }

    fn runs_along_last(&self, _: Target) -> bool {
        false
    }

    /// One matrix op a kernel, and ahead of it only pointwise ops, reductions and a
    /// block quantize; ahead of a conv larger than 1x1 nothing (2.14). An outlier
    /// quantize ends its kernel and joins no matrix op (2.16).
    fn may_share(&self, trial: &Module, kernel: OpId) -> Result<(), Refusal> {
        let body = &trial[trial[kernel].regions[0]].operations;
        let is_matrix_op = |op: &OpId| trial[*op].target.is_matrix();
        let matrix_ops: Vec<OpId> = body.iter().copied().filter(is_matrix_op).collect();
        let name = |op: OpId| &trial[op].name;
        for &op in body
            .iter()
            .filter(|&&op| trial[op].target == ops::QUANTIZE_MX_OUTLIER)
        {
            if !matrix_ops.is_empty() {
                return Err(Refusal::limit(
                    "an outlier quantize never joins a matrix op",
                ));
            }
            let results = trial[op].results.iter();
            let mut readers = results.flat_map(|&value| behind_moves(trial, value));
            if readers.any(|op| trial[op].target != ops::YIELD) {
                return Err(Refusal::limit("an outlier quantize ends its kernel"));
            }
        }
        let &[matrix_op] = &matrix_ops[..] else {
            return match matrix_ops.is_empty() {
                true => Ok(()),
                false => Err(self.two_matrix_ops(trial, &matrix_ops)),
            };
        };
        let window = trial
            .taps(matrix_op)
            .map_err(|error| Refusal::invalid(error.reason))?;
        let is_wide = window.is_some_and(|window| window.size != [1, 1]);
        let ahead = ahead(trial, body, matrix_op);
        for &op in body.iter().filter(|op| ahead.contains(op)) {
            let moves = is_move(trial, op);
            let is_reduction = matches!(trial.fold_of(op), Ok(Some(_)));
            let may =
                trial.is_pointwise(op) || is_reduction || trial[op].target == ops::QUANTIZE_MX;
            if !moves && is_wide {
                return Err(Refusal::limit(format!(
                    "a conv wider than one tap takes no prologue, as {}",
                    name(op)
                )));
            }
            if !moves && !may {
                return Err(Refusal::limit(format!(
                    "{} is never the prologue of a matrix op",
                    name(op)
                )));
            }
        }
        Ok(())
    }

    /// Where a table of codes has its zero.
    fn known_of(&self, program: &Module, op: OpId, value: ValueId) -> Option<Contents> {
        let known = program.contents(value);
        known.filter(|own| matches!(own, Contents::ZeroAt(_)) && program[op].is_table(value))
    }

    fn plan(
        &self,
        trial: &Module,
        dtypes: &Dtypes,
        options: &PlanOptions,
    ) -> Result<Planned, Refusal> {
        let options = planner::Options {
            bytes_a_cycle: options.bytes_a_cycle,
            tile: options.tile.clone(),
            outliers: options.outliers.as_ref().map(|known| planner::Outliers {
                rate: known.rate,
                block: known.block,
            }),
            bool_mask: self.bool_mask,
            longest_runs: options.longest_runs.clone(),
            input_runs: options.input_runs.clone(),
            result_tables: options.result_tables.clone(),
            input_tables: options.input_tables.clone(),
            known: self.unit_cycles.clone(),
        };
        let (found, reasons) = planner::plan(trial, dtypes, &self.widths, &self.hardware, &options);
        let most_met = reasons.into_iter().max_by_key(|&(_, times)| times);
        let why = most_met.map(|(refusal, _)| refusal);
        let found = found.ok_or_else(|| why.unwrap_or(Refusal::limit("no tile has a plan")))?;
        Ok(Planned {
            module: found.module,
            dtypes: found.dtypes,
            made_for: found.made_for,
            nest: found.nest,
            cost: found.cost,
        })
    }

    /// One vector.
    fn block(&self) -> i64 {
        self.hardware.lanes
    }

    fn on_host(&self, program: &Module, op: OpId) -> (i64, bool) {
        let is_kind = matches!(unit_for(program, op), Ok(Some(_)));
        let is_kind = is_kind || host::is_matrix_op(&program[op]);
        let is_single = matches!(gives_single_elements(program, op), Ok(true));
        (host::cycles_of(program, op), is_kind && !is_single)
    }

    /// The CPU has the DMA read and write each part once, as `estimate` counts it. A slice is
    /// read in place if its elements lie next to each other.
    fn host_cost(&self, program: &Module, op: OpId, computed: &[ValueId]) -> Cost {
        let operation = &program[op];
        let shape = program[operation.results[0]].typ.shape();
        let runs_read = match program.move_of(operation) {
            Ok(Some(Move::View)) => return Cost::default(),
            Ok(Some(Move::Slice { dim, step, .. })) => {
                let source = &program[operation.all_input_values()[0]].typ;
                let strides = layout_of(source).strides;
                Runs::of_slice(0, shape, strides, dim, step).count()
            }
            _ => 1,
        };
        if runs_read == 1 && operation.target == ops::SLICE {
            return Cost::default();
        }
        let bytes = |value: ValueId| {
            let typ = &program[value].typ;
            (typ.shape().iter().product::<i64>() * self.widths.of(typ) + 7) / 8
        };
        let result = bytes(operation.results[0]);
        let read: Vec<i64> = match operation.target {
            ops::CAT => {
                let pieces = operation.named_values().into_iter().map(|(_, value)| value);
                pieces
                    .filter(|value| !computed.contains(value))
                    .map(bytes)
                    .collect()
            }
            _ => vec![bytes(operation.all_input_values()[0]).min(result)],
        };
        let (written, runs_written) = match operation.target {
            ops::CAT => {
                let all = operation.named_values().len();
                let dim = operation.arg::<i64>("dim").unwrap_or(0);
                let dim = dim.rem_euclid(shape.len() as i64) as usize;
                let runs = Runs::of_cat(0, shape, dim, read.len(), all);
                (read.iter().sum(), runs.count())
            }
            _ => (result, 1),
        };
        let copy = |bytes: i64, runs: i64| {
            let hw = &self.hardware;
            CPU_COPY_CYCLES + hw.latency_cycles() + hw.stream_cycles(bytes, runs)
        };
        let reads = read.iter().map(|&bytes| copy(bytes, runs_read));
        Cost {
            cycles: reads.sum::<i64>() + copy(written, runs_written),
            dram_bytes: read.iter().sum::<i64>() + written,
        }
    }
}

fn is_move(program: &Module, op: OpId) -> bool {
    let what = program.move_of(&program[op]);
    program[op].target == ops::CAT || matches!(what, Ok(Some(_)))
}

/// The ops that read a value, and the moves on the way to them.
fn behind_moves(program: &Module, value: ValueId) -> Vec<OpId> {
    let mut found = vec![];
    for &op in &program[value].users {
        found.push(op);
        if is_move(program, op) {
            found.extend(behind_moves(program, program[op].results[0]));
        }
    }
    found
}

/// The ops of a kernel that `op` waits for.
fn ahead(module: &Module, body: &[OpId], op: OpId) -> HashSet<OpId> {
    let mut found = HashSet::new();
    let mut open = vec![op];
    while let Some(op) = open.pop() {
        let read = module[op].all_input_values().into_iter();
        let makers = read.filter_map(|value| module.maker(value));
        open.extend(makers.filter(|op| body.contains(op) && found.insert(*op)));
    }
    found
}

/// What the reports say of the kernels and of the ops that the CPU runs, by name. Kernels
/// with the same plan of the same ops are one group.
fn labels(fused: &PyFused) -> HashMap<String, Label> {
    let module = &fused.module.get().0;
    let mut labels = HashMap::new();
    for op in module.walk(module.body) {
        let around = module[module[op].parent].parent;
        if around.is_none_or(|op| module[op].target != ops::KERNEL) {
            labels.insert(module[op].name.clone(), Label::of_cpu(module, op));
        }
    }
    let mut keys = IndexSet::new();
    for kernel in &fused.kernels {
        let planned = &kernel.made.planned;
        let mut digits = DefaultHasher::new();
        format!("{}{:?}", planned.module, planned.nest).hash(&mut digits);
        let key = format!("{:012x}", digits.finish() >> 16);
        let label = Label {
            name: kernel.name.clone(),
            anchor: Some(kernel.main.to_string()),
            group: Some(keys.insert_full(key.clone()).0),
            key: Some(key),
            computes: true,
            casts: false,
            ops: kernel.ops.clone(),
        };
        labels.insert(kernel.name.clone(), label);
    }
    labels
}

/// A program that is compiled for Voyager, with what Python tells of it.
///
/// * `width`: tells the bits of an element, by the name of its dtype.
/// * `contents`, `outlier_rates`: as `codegen::fusion::Options` has them.
#[pyclass]
pub struct VoyagerProgram {
    module: Module,
    dtypes: Dtypes,
    backend: Voyager,
    contents: HashMap<String, String>,
    outlier_rates: HashMap<String, f64>,
    threads: usize,
}

/// `Hardware::fetches`, for `transform()`.
#[pyfunction]
pub fn voyager_fetches(config: Hardware, stored: &str) -> bool {
    config.fetches(stored)
}

#[pymethods]
impl VoyagerProgram {
    #[new]
    fn new(
        module: &PyIr,
        dtypes: Dtypes,
        width: &Bound<'_, PyAny>,
        config: Hardware,
        latency_weight: f64,
        bool_mask: bool,
        contents: HashMap<String, String>,
        outlier_rates: HashMap<String, f64>,
        threads: usize,
    ) -> PyResult<Self> {
        // An attention brings dtypes of its own.
        let own = [
            &*config.accumulation_dtype,
            &config.vector_dtype,
            attention::BITS,
        ];
        let widths = Widths::ask(&module.0, width)?.with(&own, width)?;
        let backend = Voyager {
            hardware: config,
            widths,
            latency_weight,
            bool_mask,
            unit_cycles: attention::UnitCycles::default(),
        };
        Ok(Self {
            module: module.0.clone(),
            dtypes,
            backend,
            contents,
            outlier_rates,
            threads,
        })
    }

    /// The unit that does an op, None if none does; for a GEMM, a conv or a pool of PyTorch
    /// the one that `layout.py` gives it to. The DMA does the moves.
    fn unit_of(&self, op: &str) -> PyResult<Option<&'static str>> {
        let (module, hardware) = (&self.module, &self.backend.hardware);
        let op = self.named(op)?;
        if is_move(module, op) {
            return Ok(Some("dma"));
        }
        let target = module[op].target;
        let own = dialect::unit_of(target);
        let is_plain =
            target.is_matrix() && own.is_none() || target.is_pool() && !dialect::has_pool(target);
        let unit = match is_plain {
            true => return choose_unit(module, op, hardware).map_err(|why| raise(why.into())),
            false => unit_of(module, &self.dtypes, op, hardware),
        };
        let unit = unit.map_err(|why| raise(why.into()))?;
        Ok(unit.map(|unit| match unit {
            Unit::Matrix if own == Some(MatrixOpUnit::MatrixVector) => "matrix_vector",
            Unit::Matrix => "matrix",
            Unit::Vector => "vector",
        }))
    }

    /// The fewest outputs, in blocks as wide as the array, that a matrix op needs if its
    /// tiles take several steps of the reduction.
    fn least_outputs(&self, op: &str) -> PyResult<i64> {
        let hardware = &self.backend.hardware;
        let node = &self.module[self.named(op)?];
        let is_attention = attention::TARGETS.contains(&node.target);
        let is_on_array = match (is_attention, &node.all_input_values()[..]) {
            // Other units compute the GEMMs of one row, or of dtypes that the array does
            // not take. Heads that share a key are rows of one GEMM.
            (true, &[query, key, ..]) => {
                let dtype = |value: ValueId| self.module[value].typ.dtype();
                let dtypes = [query, key].map(|value| dtype(value).map_or("", |dtype| &dtype.0));
                let shape = |value| self.module.shape(value);
                let ahead = |shape: &[i64]| shape[..shape.len() - 2].iter().product::<i64>();
                let [query, key] = [shape(query), shape(key)];
                let rows = query[query.len() - 2] * ahead(query) / ahead(key).max(1);
                choose_gemm_unit(dtypes, rows, false, hardware) == Some(Some(MatrixOpUnit::Array))
            }
            _ => self.unit_of(op)? == Some("matrix"),
        };
        Ok(match is_on_array {
            true => hardware.sum_distance(),
            false => 1,
        })
    }

    /// Whether an op has a plan as a kernel of its own.
    fn has_plan_alone(&self, op: &str) -> PyResult<bool> {
        Ok(plan_alone(&self.module, self.named(op)?, &self.prices()).is_ok())
    }

    /// Whether an op that is a kernel of its own waits, in each step, for the store of
    /// the step before: its tile of the result is one row and stands in the scratchpad
    /// once. None if it has no plan so.
    fn waits_for_stores_alone(&self, op: &str) -> PyResult<Option<bool>> {
        let Ok(planned) = plan_alone(&self.module, self.named(op)?, &self.prices()) else {
            return Ok(None);
        };
        let bufferize::Kernel::Nest(nest) = &planned.nest else {
            return Ok(Some(false));
        };
        let mut results = nest.plan.buffers.iter().filter(|tile| tile.store.is_some());
        let is_held = |result: &Buffer| {
            let (_, rows) = result.tile.split_last().expect("no result is a number");
            result.slots == 1 && rows.iter().all(|dim| dim.size == 1)
        };
        Ok(Some(nest.plan.steps() > 1 && results.any(is_held)))
    }

    /// The program with its kernels.
    ///
    /// * `priced`: whether prices decide (`--benchmark_fusion`).
    /// * `scopes`: as `codegen::fusion::Options` has them.
    /// * `replay`: the kernels of `decisions.json` to make again.
    /// * `earlier`: the programs of the model that were fused before it.
    /// * `exact`, `unwritable`: as `codegen::fusion::Options` has them.
    #[pyo3(signature = (priced, scopes, replay, earlier, exact=false, unwritable=vec![]))]
    fn fuse(
        &self,
        py: Python<'_>,
        priced: bool,
        scopes: HashMap<String, Option<String>>,
        replay: Option<&str>,
        earlier: Vec<PyRef<'_, PyFused>>,
        exact: bool,
        unwritable: Vec<Unwritable>,
    ) -> PyResult<PyFused> {
        let hardware = &self.backend.hardware;
        let options = Options {
            rule: match priced {
                true => Rule::Price,
                false => Rule::First,
            },
            latency_weight: self.backend.latency_weight,
            bandwidth: hardware.dram_bytes_a_cycle(),
            exact,
            threads: self.threads,
            contents: self.contents.clone(),
            scopes,
            frequency: hardware.frequency,
            outlier_rates: self.outlier_rates.clone(),
            replay: replayed(replay)?,
            earlier: stored_by(&earlier),
            unwritable,
        };
        PyFused::new(py, &self.module, &self.dtypes, &self.backend, &options)
    }

    /// Compiles the program to the files of `directory`: a loop nest for each kernel, the
    /// waits of the units, memory, `model.txt` and the reports. Gives it back as it runs,
    /// the dtypes PyTorch holds its values in, the boundary of each kernel, and the names
    /// of all places that a value of the program has. The arguments are those of
    /// `compile_nests`.
    #[allow(clippy::too_many_arguments)]
    fn compile(
        &self,
        py: Python<'_>,
        fused: &PyFused,
        caches: HashSet<String>,
        width: &Bound<'_, PyAny>,
        earlier: Shared,
        config: Hardware,
        directory: PathBuf,
        check_sync: bool,
        options: Option<report::Options>,
    ) -> PyResult<(PyIr, Dtypes, Vec<Boundary>, Vec<String>, Compiled)> {
        let files = Files {
            directory,
            check_sync,
            options,
        };
        let module = &fused.module.get().0;
        files.write("fused.txt", module.to_string())?;
        let kernels = fused.nests();
        let array = Array {
            module,
            kernels: &kernels,
        };
        let (dtypes, pieces) = (&fused.dtypes, &fused.pieces);
        let nests = py.detach(|| bufferize::bufferize(module, dtypes, &kernels, pieces, &array));
        let (nested, metadata) = nests?;
        files.write("bufferized.txt", nested.to_string())?;
        let inputs = EstimateInputs {
            labels: labels(fused),
            caches,
            metadata: &metadata,
        };
        let (compiled_module, compiled) =
            compile_nests(py, nested, inputs, width, &earlier, &config, files)?;
        let boundaries = boundaries(module, &fused.origins, &metadata.stands, &metadata.blocks);
        let places = metadata.stands.into_values().collect();
        Ok((
            compiled_module,
            metadata.dtypes,
            boundaries,
            places,
            compiled,
        ))
    }
}

impl VoyagerProgram {
    fn named(&self, name: &str) -> PyResult<OpId> {
        let mut ops = self.module.walk(self.module.body).into_iter();
        let op = ops.find(|&op| self.module[op].name == name);
        op.ok_or_else(|| PyValueError::new_err(format!("no op is named {name}")))
    }

    /// For kernels outside of a program, as if it kept the DRAM busy all the time.
    fn prices(&self) -> Prices<'_> {
        let bandwidth = self.backend.hardware.dram_bytes_a_cycle();
        Prices::new(
            &self.backend,
            &self.dtypes,
            Rule::Price,
            self.backend.latency_weight * bandwidth,
            self.threads,
            &self.outlier_rates,
        )
    }
}
