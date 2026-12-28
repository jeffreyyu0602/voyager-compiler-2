//! Kernel fusion: which ops of a program share a kernel.
//!
//! * `groups`: which ops each kernel holds, and what follows from it.
//! * `check`: whether some ops may be one kernel; `writes`: what may not cross a write.
//! * `price`: what it costs, kept by its text; `choose`: which of several options wins.
//! * `take`: the moves that loads and stores do.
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
use replay::replay;
use report::{decisions, kernel_entries, members, Decision};
use std::collections::HashMap;
use std::fmt::{self, Display, Formatter};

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
    let (program, dtypes) = (&program, &dtypes);
    let mut contents = options.contents.clone();
    let joined = options.earlier.joined.iter().map(|joined| &joined.path);
    contents.extend(joined.map(|path| (path.clone(), path.clone())));
    let main = program[program[program.body].operations[0]].regions[0];
    let groups_of = |region| {
        Groups::new(
            program,
            region,
            dtypes,
            backend,
            &contents,
            &options.earlier,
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
    let (mut regions, mut replayed, mut warnings) = (HashMap::new(), None, vec![]);
    for op in program.walk(program.body) {
        if let ops::FUNC | ops::IF = program[op].target {
            for &region in &program[op].regions {
                let mut single = groups_of(region)?;
                if let Some(decisions) = options.replay.as_ref().filter(|_| region == main) {
                    let members = members(program, region, &options.scopes);
                    let (groups, own) = replay(single, decisions, &members, &prices);
                    (single, replayed) = (groups, Some(own));
                }
                let taken = taken(single, &prices);
                let (groups, mut history) = merged(taken, &prices, options.exact);
                let groups = planned(groups, &prices, &mut history.warnings);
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
    let (groups, _) = &regions[&main];
    fused.decisions = decisions(program, main, groups, &fused, &options.scopes);
    fused.replay = replayed;
    fused.warnings = warnings;
    Ok(fused)
}

/// The kernels that some become, and what was not done.
///
/// * `exact`: whether a solver chooses them all at once; without prices it cannot.
fn merged<'a>(groups: Groups<'a>, prices: &Prices, exact: bool) -> (Groups<'a>, History) {
    match prices.rule {
        Rule::Price if exact => exact::choose(groups, prices),
        _ => merge_all(groups, prices),
    }
}

/// The groups without the kernels that have no plan: the CPU runs their ops, if it can.
fn planned<'a>(mut groups: Groups<'a>, prices: &Prices, warnings: &mut Vec<String>) -> Groups<'a> {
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
        let (names, why) = (names.join(", "), why.detail);
        warnings.push(format!(
            "{names}: no kernel has a plan, so the CPU runs it: {why}"
        ));
        groups = groups.with(&[kernel], vec![]).0;
    }
    groups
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
    )?;
    let Some(&kernel) = groups.holders(op).first() else {
        let why = format!("no unit computes {}", program[op].name);
        return Err(Refusal::new(Check::Membership, why));
    };
    let (trial, _) = extract::extract(&groups, kernel, prices.dtypes, prices.backend)?;
    let made = prices.make(&trial, &prices.options(&groups, kernel))?;
    Ok(made.planned)
}

/// Kernels with the moves around them.
fn taken<'a>(mut groups: Groups<'a>, prices: &Prices) -> Groups<'a> {
    groups.put_in_order();
    let kernels = groups.kernels();
    take::take(groups, &kernels, prices).0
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
        Self::new(Check::NotBuilt, error.0)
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
