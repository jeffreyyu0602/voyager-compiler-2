//! Kernel fusion: which ops of a program share a kernel.
//!
//! * `groups`: which ops each kernel holds, and what follows from it.
//! * `check`: whether some ops may be one kernel; `writes`: what may not cross a write.
//! * `price`: what it costs, kept by its text; `choose`: which of several options wins.
//! * `take`: who does each move, a load, a store or the CPU, ahead of the merges and after them.
//! * `merges`: which kernels may become one; `greedy`: in which order they do.
//! * `exact` instead of `greedy`: `ways` lists all kernels there could be, `cover` takes the
//!   best of them together.
//! * `commit`: writes the kernels into the program; `names`: what they are called;
//!   `placed`: their plans, for the program.
//! * `earlier`: reads weights as the programs before this one store them.
//! * `replay`: makes recorded kernels again.
//! * `report`, `report_text`: what the reports say of it, from the `history` of what was
//!   tried and the `plan_table` of each kernel.
//! * `extract`: a group as a module of its own, on which `lift` and `shape` work.
//! * `stack`: linears on one input as one linear.
//! * `lift`: pads and slices inside it go to its inputs.
//! * `shape`: its ops get one loop shape. `relations` tells which dims are the same,
//!   `loops` puts them in order.
use super::backend::{Backend, Planned};
use super::ir::interpret::Dtypes;
use super::ir::module::{Error, Module, OpId};
use super::ir::ops;
use super::planning::refusal::{self, RefusalKind};
use choose::Rule;
use commit::Fused;
use earlier::Earlier;
use greedy::merge_all;
use groups::Groups;
use history::History;
use price::Prices;
use pyo3::FromPyObject;
use replay::replay;
use report::{decisions, host_copies, kernel_entries, members, Decision};
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Display, Formatter};
use take::Stage;

mod check;
pub mod choose;
pub mod commit;
mod cover;
pub mod earlier;
mod exact;
mod extract;
mod greedy;
mod groups;
mod history;
mod lift;
mod loops;
mod merges;
mod names;
mod placed;
mod plan_table;
pub mod price;
pub mod python;
mod relations;
pub mod replay;
pub mod report;
pub mod report_text;
mod shape;
mod stack;
mod take;
mod ways;
mod writes;

/// The share of a program's cycles from which on an op of the CPU is named.
const SLOW_SHARE: f64 = 0.01;

pub struct Options {
    pub rule: Rule,
    /// How many per cent of the program's DRAM traffic one per cent of its latency is worth.
    pub latency_weight: f64,
    /// The most bytes that the DRAM moves in a cycle.
    pub bandwidth: f64,
    /// Whether a solver chooses the kernels, not one merge after another (`exact`).
    pub exact: bool,
    /// How many kernels are planned at once.
    pub threads: usize,
    /// By path of a constant that no program writes, what tells its contents from others'.
    pub contents: HashMap<String, String>,
    /// By name of an op of the model, the module it is of. An op that a layout became has
    /// none.
    pub scopes: HashMap<String, Option<String>>,
    /// In cycles a nanosecond.
    pub frequency: f64,
    /// By name of an outlier quantize, the share of outliers that calibration saw.
    pub outlier_rates: HashMap<String, f64>,
    /// The kernels of the main program to make as they were recorded.
    pub replay: Option<Vec<Decision>>,
    /// What the programs of the model that were fused before store (1.1).
    pub earlier: Earlier,
    pub unwritable: Vec<Unwritable>,
}

/// The ops, by name, of a kernel that has a plan but could not be written, and why.
#[derive(FromPyObject)]
pub struct Unwritable {
    ops: Vec<String>,
    reason: String,
}

/// The forms of such ops (`check::form_of`): no kernel holds as many of each (3.7).
pub struct Unwritten {
    forms: Vec<String>,
    reason: String,
}

/// The program with its kernels: each op a unit computes starts as one, with the moves
/// around it, and kernels merge as long as that pays. The branches of a `cond` are fused
/// each on its own (1.2).
///
/// * `dtypes`: those PyTorch holds its values in.
pub fn fuse(
    program: &Module,
    dtypes: &Dtypes,
    backend: &dyn Backend,
    options: &Options,
) -> Result<Fused, Refusal> {
    let (mut program, mut dtypes) = (program.clone(), dtypes.clone());
    let earlier = &options.earlier;
    earlier::read_joined(&mut program, &mut dtypes, earlier, &options.contents)?;
    writes::drop_clones(&mut program)?;
    let (program, dtypes) = (&program, &dtypes);
    let mut contents = options.contents.clone();
    let joined = options.earlier.joined.iter().map(|joined| &joined.path);
    contents.extend(joined.map(|path| (path.clone(), path.clone())));
    let unwritten = unwritten(program, &options.unwritable);
    let main = program[program[program.body].operations[0]].regions[0];
    let groups_of = |region| {
        Groups::new(
            program,
            region,
            dtypes,
            backend,
            &contents,
            &options.earlier,
            &unwritten,
        )
    };
    let prices = Prices::new(
        backend,
        dtypes,
        options.rule,
        options.latency_weight * options.bandwidth,
        options.threads,
        &options.outlier_rates,
    );
    let prices = prices.of_program(&groups_of(main)?, options.latency_weight);
    let (mut regions, mut replayed) = (HashMap::new(), None);
    let mut warnings: Vec<String> = options.unwritable.iter().map(told).collect();
    let mut named = HashSet::new();
    for op in program.walk(program.body) {
        if let ops::FUNC | ops::IF = program[op].target {
            for &region in &program[op].regions {
                let mut single = groups_of(region)?;
                if let Some(decisions) = options.replay.as_ref().filter(|_| region == main) {
                    let members = members(program, region, &options.scopes);
                    let (groups, own) = replay(single, decisions, &members, &prices);
                    (single, replayed) = (groups, Some(own));
                }
                let placed = take::decide(single, &prices, Stage::AheadOfMerges);
                let (groups, mut history) = merged(placed, &prices, options.exact);
                let groups = planned(groups, &prices, &mut history.warnings, &mut named);
                history.note_moves(&groups, &prices);
                warnings.append(&mut history.warnings);
                regions.insert(region, (groups, history));
            }
        }
    }
    let is_told = |op: OpId| options.scopes.contains_key(&program[op].name);
    let mut fused = commit::commit(
        program,
        &regions,
        &prices,
        &is_told,
        &options.earlier.stored,
    )?;
    fused.report = kernel_entries(program, &regions, &fused, options.frequency)?;
    fused.copies = host_copies(&regions, &prices, options.frequency);
    let (groups, _) = &regions[&main];
    fused.decisions = decisions(program, main, groups, &fused, &options.scopes);
    fused.replay = replayed;
    warnings.extend(slow_ops(&fused, backend, &named));
    fused.warnings = warnings;
    Ok(fused)
}

fn unwritten(program: &Module, unwritable: &[Unwritable]) -> Vec<Unwritten> {
    let ops = program.walk(program.body).into_iter();
    let named: HashMap<_, _> = ops.map(|op| (&*program[op].name, op)).collect();
    let forms = |one: &Unwritable| {
        let ops = one.ops.iter().map(|name| named[&**name]);
        ops.map(|op| check::form_of(program, op)).collect()
    };
    let unwritten = unwritable.iter().map(|one| Unwritten {
        forms: forms(one),
        reason: one.reason.clone(),
    });
    unwritten.collect()
}

fn told(one: &Unwritable) -> String {
    let (ops, reason) = (one.ops.join(", "), &one.reason);
    format!("{ops}: this kernel cannot be written, so its ops are fused otherwise: {reason}")
}

/// The kernels that some become, and what was not done.
///
/// * `exact`: whether a solver chooses them all at once; without prices it cannot.
fn merged<'a>(groups: Groups<'a>, prices: &Prices, exact: bool) -> (Groups<'a>, History) {
    match prices.rule {
        Rule::Price if exact => exact::choose(groups, prices),
        _ => {
            let (groups, history) = merge_all(groups, prices);
            (take::decide(groups, prices, Stage::AfterMerges), history)
        }
    }
}

/// The groups without the kernels that have no plan: the CPU runs their ops, if it can. A warning
/// names these ops, and `named` holds them.
fn planned<'a>(
    mut groups: Groups<'a>,
    prices: &Prices,
    warnings: &mut Vec<String>,
    named: &mut HashSet<String>,
) -> Groups<'a> {
    for kernel in groups.kernels() {
        let Err(why) = prices.of(&groups, kernel) else {
            continue;
        };
        let computed = groups.group(kernel).iter().map(|&op| &groups.program[op]);
        if computed
            .clone()
            .any(|op| !prices.backend.cpu_has(op.target))
        {
            continue;
        }
        let names: Vec<_> = computed.map(|op| &*op.name).collect();
        named.extend(names.iter().map(|name| name.to_string()));
        let (names, why) = (names.join(", "), why.detail);
        warnings.push(format!(
            "{names}: no kernel has a plan, so the CPU runs it: {why}"
        ));
        groups = groups.with(&[kernel], vec![]).0;
    }
    groups
}

/// The ops that the CPU computes although a unit does so with their kind, only not in this
/// form, and that take a real share of the program: a unit would be faster by far. Not those
/// that a warning has `named`.
fn slow_ops(fused: &Fused, backend: &dyn Backend, named: &HashSet<String>) -> Vec<String> {
    let module = &fused.module;
    let is_inside = |op: OpId| {
        let around = module[module[op].parent].parent;
        around.is_some_and(|around| module[around].target == ops::KERNEL)
    };
    let outside = module.walk(module.body).into_iter();
    let outside = outside.filter(|&op| module[op].regions.is_empty() && !is_inside(op));
    let on_host: Vec<_> = outside
        .map(|op| (op, backend.on_host(module, op)))
        .collect();
    let kernels = fused.kernels.iter();
    let kernels: i64 = kernels.map(|kernel| kernel.made.planned.cost.cycles).sum();
    let all = kernels + on_host.iter().map(|(_, (cycles, _))| cycles).sum::<i64>();
    let slow = on_host.iter().filter_map(|&(op, (cycles, is_kind))| {
        let share = cycles as f64 / all as f64;
        let is_named = named.contains(&*module[op].name);
        (is_kind && !is_named && share >= SLOW_SHARE).then(|| {
            let (name, target) = (&module[op].name, module[op].target);
            let percent = 100. * share;
            format!(
                "{name}: no unit has this op in its form, so the CPU runs it: {target}, about \
                 {cycles} cycles, {percent:.0} % of the program"
            )
        })
    });
    slow.collect()
}

/// The plan of an op as a kernel of its own, without the moves around it.
pub fn plan_alone(program: &Module, op: OpId, prices: &Prices) -> Result<Planned, Refusal> {
    let function = program[program[program.body].operations[0]].regions[0];
    let groups = Groups::new(
        program,
        function,
        prices.dtypes,
        prices.backend,
        &HashMap::new(),
        &Earlier::default(),
        &[],
    )?;
    let Some(&kernel) = groups.holders(op).first() else {
        let why = format!("no unit computes {}", program[op].name);
        return Err(Refusal::new(Check::Membership, why));
    };
    let (trial, _) = extract::extract(&groups, kernel, prices.dtypes, prices.backend)?;
    let made = prices.make(&trial, &prices.options(&groups, kernel))?;
    Ok(made.planned)
}

/// Why some ops are no kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Refusal {
    pub check: Check,
    pub detail: String,
}

/// What refused them, as the reports name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Check {
    Cycle,
    BufferWrite,
    /// A weight would be stored in two forms (2.7).
    StoredWeight,
    Membership,
    LegalPasses,
    /// No tile has room.
    Fit,
    Cost,
    Dram,
    /// The ops of a kernel have no one loop shape (7).
    IterationSpace,
    /// The planner has no passes for it yet.
    NotBuilt,
}

impl Refusal {
    pub fn new(check: Check, detail: impl Into<String>) -> Self {
        let detail = detail.into();
        Self { check, detail }
    }
}

/// An op that cannot be made or read is a case that is not built.
impl From<Error> for Refusal {
    fn from(error: Error) -> Self {
        Self::new(Check::NotBuilt, error.reason)
    }
}

/// The planner's.
impl From<refusal::Refusal> for Refusal {
    fn from(refusal: refusal::Refusal) -> Self {
        let check = match refusal.kind {
            RefusalKind::Limit => Check::LegalPasses,
            RefusalKind::Room => Check::Fit,
            RefusalKind::Unbuilt | RefusalKind::Invalid => Check::NotBuilt,
        };
        Self::new(check, refusal.reason)
    }
}

impl Display for Check {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cycle => "cycle",
            Self::BufferWrite => "buffer write",
            Self::StoredWeight => "stored weight",
            Self::Membership => "membership",
            Self::LegalPasses | Self::NotBuilt => "legal passes",
            Self::Fit => "fit",
            Self::Cost => "cost",
            Self::Dram => "DRAM",
            Self::IterationSpace => "iteration space",
        })
    }
}
